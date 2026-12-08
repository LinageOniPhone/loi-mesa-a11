/*
 * Copyright 2026 Orchard Linux Contributors
 * SPDX-License-Identifier: MIT
 *
 * PowerVR DRM backend for Apple A11 (T8015 / G10P) GPUs.
 *
 * Bridges Mesa's Asahi (AGX G11) command submission and memory management onto
 * the Linux drm/imagination (powervr) UAPI with the A11 G10P stream extensions.
 */

#include "agx_device_pvr.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_mman.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"

/* Apple A11 (T8015, G10P) BVNC reported by powervr: 14.10.6.2 */
#define AGX_PVR_G10P_BVNC ((14ull << 48) | (10ull << 32) | (6ull << 16) | 2ull)

/* Stream extension headers (drivers/gpu/drm/imagination/pvr_rogue_fwif_stream.h) */
#define PVR_STREAM_EXTHDR_GEOM_G10P ((3u << 29) | 1u)
#define PVR_STREAM_EXTHDR_FRAG_G10P ((3u << 29) | 1u)

#define PVR_G10P_PAGE_SIZE 16384u

/*
 * Internal VA region inside powervr's HEAP_GENERAL (0x08_0000_0000..0x28_0000_0000),
 * disjoint from:
 *   - AGX_ZERO_PAGE_ADDRESS / AGX_SCRATCH_PAGE_ADDRESS at 0x08_0000_0000
 *   - LIBAGX_PRINTF_BUFFER_ADDRESS                     at 0x10_0000_0000
 *   - main_heap RW + RO shadow                         at 0x18_0000_0000..0x20_0000_0000
 */
#define PVR_G10P_USER_START   0x1800000000ull
#define PVR_G10P_USER_SIZE    0x0400000000ull /* 16 GiB RW + 16 GiB RO shadow */
#define PVR_G10P_INTERNAL_VA  0x2400000000ull

/* Internal PM / HWRT / scratch BO layout relative to PVR_G10P_INTERNAL_VA */
#define PVR_G10P_FL_PAGES     1024u /* 4 MiB of PM pages */
#define PVR_G10P_FL_VA_OFF    0x000000ull
#define PVR_G10P_FL_BO_SIZE   0x004000ull /* 16 KiB (>= 1024 * 4 B) */

#define PVR_G10P_MLIST_VA_OFF  0x100000ull
#define PVR_G10P_MLIST_BO_SIZE 0x040000ull /* 256 KiB PM-protected MList */

#define PVR_G10P_WORK_VA_OFF  0x200000ull
#define PVR_G10P_WORK_BO_SIZE 0x200000ull /* 2 MiB general work buffer */

/* Sub-allocations inside work_bo */
#define WORK_OFF_MTILE        0x000000ull /* 64 KiB */
#define WORK_OFF_VHEAP        0x010000ull /* 64 KiB */
#define WORK_OFF_UNITS        0x020000ull /* 3 * 32 KiB = 96 KiB */
#define WORK_UNIT_STRIDE      0x008000ull
#define WORK_UNIT_SIZE_ENC    1ull
#define WORK_OFF_RGN          0x050000ull /* 256 KiB */
#define WORK_OFF_TAIL         0x090000ull /* 128 KiB */
#define WORK_TAIL_SIZE        0x020000u
#define WORK_OFF_FL38         0x0b0000ull /* 16 KiB */
#define WORK_OFF_FL58         0x0b4000ull /* 16 KiB */
#define WORK_OFF_CSTACK       0x0b8000ull /* 64 KiB */
#define WORK_OFF_COMP_STATE   0x0c8000ull /* 16 KiB */
#define WORK_OFF_DUMMY_SCISSOR 0x0cc000ull /* 16 KiB */

#define PVR_G10P_HWRT_CACHE_SIZE 16
#define PVR_G10P_MAX_QUEUES      64

struct __attribute__((packed)) pvr_g10p_compute_stream {
   uint32_t main_len;    /* 36 */
   uint32_t pad;         /* 0 */
   uint64_t tpu_border;  /* 0 */
   uint64_t cdm_base;
   uint64_t ctx_state;
   uint32_t resume_pds1; /* 0 */
};
static_assert(sizeof(struct pvr_g10p_compute_stream) == 36,
              "G10P compute stream size mismatch");

struct __attribute__((packed)) pvr_g10p_geom_stream {
   /* Main Rogue geometry stream (40 bytes) */
   uint32_t main_len;    /* 40 */
   uint32_t pad;         /* 0 */
   uint64_t vdm_base;
   uint64_t tpu_border;  /* 0 */
   uint32_t ppp_ctrl;
   uint32_t te_psg;
   uint32_t vdm_resume0; /* 0 */
   uint32_t view_idx;    /* 0 */
   /* Extension PVR_STREAM_EXTHDR_TYPE_GEOM_G10P (116 bytes) */
   uint32_t ext_hdr;
   uint32_t ext_pad;     /* 0 */
   uint64_t wclamp;
   uint64_t tile_mode;
   uint64_t sample_pos;
   uint64_t ctx_state[2];
   uint64_t vdm_call_stack;
   uint64_t units[3];
   uint64_t fl_buf[2];
   uint64_t r64_0;
   uint64_t r64_8;
   uint32_t r_10130;
};
static_assert(sizeof(struct pvr_g10p_geom_stream) == 156,
              "G10P geometry stream size mismatch");

struct __attribute__((packed)) pvr_g10p_frag_stream {
   /* Main Rogue fragment stream (376 bytes) */
   uint32_t main_len; /* 376 */
   uint32_t pad;      /* 0 */
   uint64_t isp_scissor_base;
   uint64_t isp_dbias_base;
   uint64_t isp_oclqry_base;
   uint64_t isp_zlsctl;
   uint64_t isp_zload_store_base;
   uint64_t isp_stencil_load_store_base;
   uint64_t pbe_word[8][3];
   uint64_t tpu_border_colour_table;
   uint64_t pds_bgnd[3];
   uint64_t pds_pr_bgnd[3];
   uint32_t usc_clear_register[8];
   uint32_t usc_pixel_output_ctrl;
   uint32_t isp_bgobjdepth;
   uint32_t isp_bgobjvals;
   uint32_t isp_aa;
   uint32_t isp_ctl;
   uint32_t event_pixel_pds_info;
   uint32_t view_idx;
   uint32_t event_pixel_pds_data;
   uint32_t zls_stride;
   uint32_t sls_stride;
   /* Extension PVR_STREAM_EXTHDR_TYPE_FRAG_G10P (160 bytes) */
   uint32_t ext_hdr;
   uint32_t ext_pad;
   uint64_t tile_mode;
   uint64_t bg[2];
   uint64_t sample_pos;
   uint64_t r_15048;
   uint64_t r_15328[4];
   uint64_t isp_rgn;
   uint64_t r_10038;
   uint64_t units[3];
   uint32_t eot[2];
   uint32_t line[6];
   uint32_t tib;
   uint32_t r_15358;
};
static_assert(offsetof(struct pvr_g10p_frag_stream, isp_bgobjvals) == 0x158,
              "G10P frag isp_bgobjvals offset mismatch");
static_assert(offsetof(struct pvr_g10p_frag_stream, ext_hdr) == 376,
              "G10P frag main stream size mismatch");
static_assert(sizeof(struct pvr_g10p_frag_stream) == 536,
              "G10P frag stream size mismatch");

struct agx_pvr_hwrt_entry {
   bool valid;
   uint16_t width;
   uint16_t height;
   uint8_t samples;
   uint16_t layers;
   uint32_t handle;
   uint64_t last_used;
};

struct agx_pvr_queue {
   bool active;
   uint32_t render_ctx;
   uint32_t compute_ctx;
};

struct agx_pvr_device {
   uint64_t gen_heap_base;
   uint64_t gen_heap_size;
   uint64_t usc_heap_base;
   uint64_t usc_heap_size;

   uint32_t fl_bo_handle;
   uint32_t mlist_bo_handle;
   uint32_t work_bo_handle;
   void *work_bo_map;

   uint64_t fl_va;
   uint64_t mlist_va;
   uint64_t work_va;

   uint32_t free_list_handle;

   simple_mtx_t lock;
   simple_mtx_t submit_lock;
   uint32_t timeline_syncobj;
   uint64_t timeline_seq;
   struct agx_pvr_hwrt_entry hwrt_cache[PVR_G10P_HWRT_CACHE_SIZE];
   uint64_t hwrt_lru_seq;
   struct agx_pvr_queue queues[PVR_G10P_MAX_QUEUES];
};

bool
agx_pvr_is_g10p(int fd)
{
   struct drm_pvr_dev_query_gpu_info gpu_info = {0};
   struct drm_pvr_ioctl_dev_query_args query = {
      .type = DRM_PVR_DEV_QUERY_GPU_INFO_GET,
      .size = sizeof(gpu_info),
      .pointer = (uintptr_t)&gpu_info,
   };

   if (drmIoctl(fd, DRM_IOCTL_PVR_DEV_QUERY, &query) != 0)
      return false;

   return gpu_info.gpu_id == AGX_PVR_G10P_BVNC;
}

static int
pvr_create_and_map_bo(int fd, uint32_t vm_handle, uint64_t va, uint64_t size,
                      uint64_t flags, uint32_t *handle_out, void **map_out)
{
   struct drm_pvr_ioctl_create_bo_args create = {
      .size = size,
      .flags = flags,
   };

   int ret = drmIoctl(fd, DRM_IOCTL_PVR_CREATE_BO, &create);
   if (ret)
      return ret;

   if (map_out) {
      struct drm_pvr_ioctl_get_bo_mmap_offset_args mmap_off = {
         .handle = create.handle,
      };
      ret = drmIoctl(fd, DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET, &mmap_off);
      if (ret)
         goto err_close;

      void *ptr = os_mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                          mmap_off.offset);
      if (ptr == MAP_FAILED) {
         ret = -errno;
         goto err_close;
      }
      memset(ptr, 0, size);
      *map_out = ptr;
   }

   struct drm_pvr_ioctl_vm_map_args map = {
      .vm_context_handle = vm_handle,
      .device_addr = va,
      .handle = create.handle,
      .offset = 0,
      .size = size,
   };
   ret = drmIoctl(fd, DRM_IOCTL_PVR_VM_MAP, &map);
   if (ret) {
      if (map_out && *map_out) {
         munmap(*map_out, size);
         *map_out = NULL;
      }
      goto err_close;
   }

   *handle_out = create.handle;
   return 0;

err_close: {
   struct drm_gem_close close_args = {.handle = create.handle};
   drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &close_args);
   return ret;
}
}

static void
pvr_unmap_and_close_bo(int fd, uint32_t vm_handle, uint64_t va, uint64_t size,
                       uint32_t handle, void *map)
{
   if (map)
      munmap(map, size);

   if (handle) {
      struct drm_pvr_ioctl_vm_unmap_args unmap = {
         .vm_context_handle = vm_handle,
         .device_addr = va,
         .size = size,
      };
      drmIoctl(fd, DRM_IOCTL_PVR_VM_UNMAP, &unmap);

      struct drm_gem_close close_args = {.handle = handle};
      drmIoctl(fd, DRM_IOCTL_GEM_CLOSE, &close_args);
   }
}

bool
agx_pvr_open_device(struct agx_device *dev)
{
   if (!agx_pvr_is_g10p(dev->fd))
      return false;

   struct drm_pvr_heap heaps[DRM_PVR_HEAP_COUNT] = {0};
   struct drm_pvr_dev_query_heap_info heap_info = {
      .heaps = DRM_PVR_OBJ_ARRAY(DRM_PVR_HEAP_COUNT, heaps),
   };
   struct drm_pvr_ioctl_dev_query_args query = {
      .type = DRM_PVR_DEV_QUERY_HEAP_INFO_GET,
      .size = sizeof(heap_info),
      .pointer = (uintptr_t)&heap_info,
   };

   if (drmIoctl(dev->fd, DRM_IOCTL_PVR_DEV_QUERY, &query) != 0) {
      fprintf(stderr, "agx_pvr: DRM_IOCTL_PVR_DEV_QUERY(HEAP_INFO) failed: %m\n");
      return false;
   }

   if (!heaps[DRM_PVR_HEAP_GENERAL].size || !heaps[DRM_PVR_HEAP_USC_CODE].size) {
      fprintf(stderr, "agx_pvr: missing GENERAL or USC_CODE heap\n");
      return false;
   }

   struct agx_pvr_device *pvr = calloc(1, sizeof(*pvr));
   if (!pvr)
      return false;

   simple_mtx_init(&pvr->lock, mtx_plain);
   simple_mtx_init(&pvr->submit_lock, mtx_plain);
   pvr->gen_heap_base = heaps[DRM_PVR_HEAP_GENERAL].base;
   pvr->gen_heap_size = heaps[DRM_PVR_HEAP_GENERAL].size;
   pvr->usc_heap_base = heaps[DRM_PVR_HEAP_USC_CODE].base;
   pvr->usc_heap_size = heaps[DRM_PVR_HEAP_USC_CODE].size;

   struct drm_pvr_ioctl_create_vm_context_args vm_args = {0};
   if (drmIoctl(dev->fd, DRM_IOCTL_PVR_CREATE_VM_CONTEXT, &vm_args) != 0) {
      fprintf(stderr, "agx_pvr: CREATE_VM_CONTEXT failed: %m\n");
      goto err_free;
   }
   dev->vm_id = vm_args.handle;

   if (drmSyncobjCreate(dev->fd, 0, &pvr->timeline_syncobj) != 0) {
      mesa_loge("agx_pvr: failed to create timeline syncobj: %m");
      struct drm_pvr_ioctl_destroy_vm_context_args dvm = {.handle = dev->vm_id};
      drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_VM_CONTEXT, &dvm);
      dev->vm_id = 0;
      goto err_free;
   }
   pvr->timeline_seq = 0;

   pvr->fl_va = PVR_G10P_INTERNAL_VA + PVR_G10P_FL_VA_OFF;
   pvr->mlist_va = PVR_G10P_INTERNAL_VA + PVR_G10P_MLIST_VA_OFF;
   pvr->work_va = PVR_G10P_INTERNAL_VA + PVR_G10P_WORK_VA_OFF;

   dev->pvr = pvr;
   dev->is_pvr = true;
   dev->ops = agx_pvr_device_ops;
   return true;

err_free:
   simple_mtx_destroy(&pvr->submit_lock);
   simple_mtx_destroy(&pvr->lock);
   free(pvr);
   return false;
}

static bool
agx_pvr_ensure_render_state(struct agx_device *dev)
{
   struct agx_pvr_device *pvr = dev->pvr;

   simple_mtx_lock(&pvr->lock);
   if (pvr->free_list_handle) {
      simple_mtx_unlock(&pvr->lock);
      return true;
   }

   if (pvr_create_and_map_bo(dev->fd, dev->vm_id, pvr->fl_va,
                             PVR_G10P_FL_BO_SIZE, DRM_PVR_BO_PM_FW_PROTECT,
                             &pvr->fl_bo_handle, NULL) != 0) {
      fprintf(stderr, "agx_pvr: failed to allocate free-list BO: %m\n");
      goto err_unlock;
   }

   if (pvr_create_and_map_bo(dev->fd, dev->vm_id, pvr->mlist_va,
                             PVR_G10P_MLIST_BO_SIZE, DRM_PVR_BO_PM_FW_PROTECT,
                             &pvr->mlist_bo_handle, NULL) != 0) {
      fprintf(stderr, "agx_pvr: failed to allocate MList BO: %m\n");
      goto err_fl_bo;
   }

   if (pvr_create_and_map_bo(dev->fd, dev->vm_id, pvr->work_va,
                             PVR_G10P_WORK_BO_SIZE,
                             DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS |
                                DRM_PVR_BO_BYPASS_DEVICE_CACHE,
                             &pvr->work_bo_handle, &pvr->work_bo_map) != 0) {
      fprintf(stderr, "agx_pvr: failed to allocate work BO: %m\n");
      goto err_mlist_bo;
   }

   /* Pre-populate full-target dummy scissor entry 0: {max_x, min_x, max_y, min_y} */
   uint16_t *sc = (uint16_t *)((uint8_t *)pvr->work_bo_map +
                               WORK_OFF_DUMMY_SCISSOR);
   sc[0] = 0x7fff;
   sc[1] = 0;
   sc[2] = 0x7fff;
   sc[3] = 0;

   struct drm_pvr_ioctl_create_free_list_args fl_args = {
      .free_list_gpu_addr = pvr->fl_va,
      .initial_num_pages = PVR_G10P_FL_PAGES,
      .max_num_pages = PVR_G10P_FL_PAGES,
      .grow_num_pages = 0,
      .grow_threshold = 0,
      .vm_context_handle = dev->vm_id,
   };
   if (drmIoctl(dev->fd, DRM_IOCTL_PVR_CREATE_FREE_LIST, &fl_args) != 0) {
      fprintf(stderr, "agx_pvr: CREATE_FREE_LIST failed: %m\n");
      goto err_work_bo;
   }
   pvr->free_list_handle = fl_args.handle;
   simple_mtx_unlock(&pvr->lock);
   return true;

err_work_bo:
   pvr_unmap_and_close_bo(dev->fd, dev->vm_id, pvr->work_va,
                          PVR_G10P_WORK_BO_SIZE, pvr->work_bo_handle,
                          pvr->work_bo_map);
   pvr->work_bo_handle = 0;
   pvr->work_bo_map = NULL;
err_mlist_bo:
   pvr_unmap_and_close_bo(dev->fd, dev->vm_id, pvr->mlist_va,
                          PVR_G10P_MLIST_BO_SIZE, pvr->mlist_bo_handle, NULL);
   pvr->mlist_bo_handle = 0;
err_fl_bo:
   pvr_unmap_and_close_bo(dev->fd, dev->vm_id, pvr->fl_va, PVR_G10P_FL_BO_SIZE,
                          pvr->fl_bo_handle, NULL);
   pvr->fl_bo_handle = 0;
err_unlock:
   simple_mtx_unlock(&pvr->lock);
   return false;
}

void
agx_pvr_close_device(struct agx_device *dev)
{
   struct agx_pvr_device *pvr = dev->pvr;
   if (!pvr)
      return;

   for (unsigned i = 0; i < PVR_G10P_MAX_QUEUES; i++) {
      if (pvr->queues[i].active)
         agx_pvr_destroy_command_queue(dev, i + 1);
   }

   for (unsigned i = 0; i < PVR_G10P_HWRT_CACHE_SIZE; i++) {
      if (pvr->hwrt_cache[i].valid) {
         struct drm_pvr_ioctl_destroy_hwrt_dataset_args dhwrt = {
            .handle = pvr->hwrt_cache[i].handle,
         };
         drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_HWRT_DATASET, &dhwrt);
         pvr->hwrt_cache[i].valid = false;
      }
   }

   if (pvr->free_list_handle) {
      struct drm_pvr_ioctl_destroy_free_list_args dfl = {
         .handle = pvr->free_list_handle,
      };
      drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_FREE_LIST, &dfl);
   }

   if (pvr->work_bo_handle)
      pvr_unmap_and_close_bo(dev->fd, dev->vm_id, pvr->work_va,
                             PVR_G10P_WORK_BO_SIZE, pvr->work_bo_handle,
                             pvr->work_bo_map);
   if (pvr->mlist_bo_handle)
      pvr_unmap_and_close_bo(dev->fd, dev->vm_id, pvr->mlist_va,
                             PVR_G10P_MLIST_BO_SIZE, pvr->mlist_bo_handle, NULL);
   if (pvr->fl_bo_handle)
      pvr_unmap_and_close_bo(dev->fd, dev->vm_id, pvr->fl_va, PVR_G10P_FL_BO_SIZE,
                             pvr->fl_bo_handle, NULL);

   if (pvr->timeline_syncobj) {
      if (pvr->timeline_seq > 0) {
         uint64_t seq = pvr->timeline_seq;
         drmSyncobjTimelineWait(dev->fd, &pvr->timeline_syncobj, &seq, 1,
                                INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                NULL);
      }
      drmSyncobjDestroy(dev->fd, pvr->timeline_syncobj);
      pvr->timeline_syncobj = 0;
   }

   if (dev->vm_id) {
      struct drm_pvr_ioctl_destroy_vm_context_args dvm = {.handle = dev->vm_id};
      drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_VM_CONTEXT, &dvm);
      dev->vm_id = 0;
   }

   simple_mtx_destroy(&pvr->submit_lock);
   simple_mtx_destroy(&pvr->lock);
   free(pvr);
   dev->pvr = NULL;
}

void
agx_pvr_get_va_layout(const struct agx_device *dev, uint64_t *shader_base,
                      uint64_t *shader_size, uint64_t *user_start,
                      uint64_t *user_size)
{
   const struct agx_pvr_device *pvr = dev->pvr;
   *shader_base = pvr->usc_heap_base;
   *shader_size = pvr->usc_heap_size;
   *user_start = PVR_G10P_USER_START;
   *user_size = PVR_G10P_USER_SIZE;
}

uint32_t
agx_pvr_create_command_queue(struct agx_device *dev,
                             enum drm_asahi_priority priority)
{
   struct agx_pvr_device *pvr = dev->pvr;
   int32_t pvr_prio = DRM_PVR_CTX_PRIORITY_NORMAL;

   if (priority == DRM_ASAHI_PRIORITY_LOW)
      pvr_prio = DRM_PVR_CTX_PRIORITY_LOW;

   if (!agx_pvr_ensure_render_state(dev))
      return 0;

   struct drm_pvr_ioctl_create_context_args rctx = {
      .type = DRM_PVR_CTX_TYPE_RENDER,
      .priority = pvr_prio,
      .vm_context_handle = dev->vm_id,
      .callstack_addr = pvr->work_va + WORK_OFF_CSTACK,
   };
   if (drmIoctl(dev->fd, DRM_IOCTL_PVR_CREATE_CONTEXT, &rctx) != 0) {
      fprintf(stderr, "agx_pvr: CREATE_CONTEXT(RENDER) failed: %m\n");
      return 0;
   }

   struct drm_pvr_ioctl_create_context_args cctx = {
      .type = DRM_PVR_CTX_TYPE_COMPUTE,
      .priority = pvr_prio,
      .vm_context_handle = dev->vm_id,
      .callstack_addr = 0,
   };
   if (drmIoctl(dev->fd, DRM_IOCTL_PVR_CREATE_CONTEXT, &cctx) != 0) {
      fprintf(stderr, "agx_pvr: CREATE_CONTEXT(COMPUTE) failed: %m\n");
      struct drm_pvr_ioctl_destroy_context_args d = {.handle = rctx.handle};
      drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_CONTEXT, &d);
      return 0;
   }

   simple_mtx_lock(&pvr->lock);
   uint32_t queue_id = 0;
   for (unsigned i = 0; i < PVR_G10P_MAX_QUEUES; i++) {
      if (!pvr->queues[i].active) {
         pvr->queues[i].active = true;
         pvr->queues[i].render_ctx = rctx.handle;
         pvr->queues[i].compute_ctx = cctx.handle;
         queue_id = i + 1;
         break;
      }
   }
   simple_mtx_unlock(&pvr->lock);

   if (!queue_id) {
      struct drm_pvr_ioctl_destroy_context_args dr = {.handle = rctx.handle};
      struct drm_pvr_ioctl_destroy_context_args dc = {.handle = cctx.handle};
      drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_CONTEXT, &dr);
      drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_CONTEXT, &dc);
   }

   return queue_id;
}

int
agx_pvr_destroy_command_queue(struct agx_device *dev, uint32_t queue_id)
{
   struct agx_pvr_device *pvr = dev->pvr;
   if (!queue_id || queue_id > PVR_G10P_MAX_QUEUES)
      return -EINVAL;

   simple_mtx_lock(&pvr->lock);
   struct agx_pvr_queue q = pvr->queues[queue_id - 1];
   pvr->queues[queue_id - 1] = (struct agx_pvr_queue){0};
   simple_mtx_unlock(&pvr->lock);

   if (!q.active)
      return 0;

   struct drm_pvr_ioctl_destroy_context_args dr = {.handle = q.render_ctx};
   struct drm_pvr_ioctl_destroy_context_args dc = {.handle = q.compute_ctx};
   drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_CONTEXT, &dr);
   drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_CONTEXT, &dc);
   return 0;
}

uint64_t
agx_pvr_get_gpu_timestamp(struct agx_device *dev)
{
   /* Convert monotonic nanoseconds to 24 MHz Apple timebase ticks */
   return (uint64_t)((__uint128_t)os_time_get_nano() * 24000000ull /
                     1000000000ull);
}

static ssize_t
agx_pvr_get_params(struct agx_device *dev, void *buf, size_t size)
{
   struct agx_pvr_device *pvr = dev->pvr;
   struct drm_asahi_params_global params = {
      .features = 0,
      .gpu_generation = 10,
      .gpu_variant = 'P',
      .gpu_revision = 0x10,
      .chip_id = 0x8015,
      .num_dies = 1,
      .num_clusters_total = 1,
      .num_cores_per_cluster = 3,
      .max_frequency_khz = 1066000,
      .core_masks = {0x7},
      .vm_start = pvr->gen_heap_base,
      .vm_end = pvr->gen_heap_base + pvr->gen_heap_size,
      .vm_kernel_min_size = 0,
      .max_commands_per_submission = 64,
      .max_attachments = 16,
      .command_timestamp_frequency_hz = 24000000,
   };

   memset(buf, 0, size);
   size_t copy = MIN2(size, sizeof(params));
   memcpy(buf, &params, copy);
   return (ssize_t)copy;
}

static int
agx_pvr_bo_bind(struct agx_device *dev, struct drm_asahi_gem_bind_op *ops,
                uint32_t count)
{
   struct agx_pvr_device *pvr = dev->pvr;
   bool waited_for_unmap = false;

   for (uint32_t i = 0; i < count; i++) {
      const struct drm_asahi_gem_bind_op *op = &ops[i];

      if ((op->flags & DRM_ASAHI_BIND_UNBIND) || op->handle == 0) {
         /* Ensure no in-flight GPU job in this VM is still reading this VA
          * before removing the page table mapping.
          */
         if (!waited_for_unmap && pvr->timeline_syncobj) {
            simple_mtx_lock(&pvr->lock);
            uint64_t seq = pvr->timeline_seq;
            simple_mtx_unlock(&pvr->lock);
            if (seq > 0) {
               drmSyncobjTimelineWait(dev->fd, &pvr->timeline_syncobj, &seq, 1,
                                      INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                      NULL);
            }
            waited_for_unmap = true;
         }

         struct drm_pvr_ioctl_vm_unmap_args unmap = {
            .vm_context_handle = dev->vm_id,
            .device_addr = op->addr,
            .size = op->range,
         };
         int ret = drmIoctl(dev->fd, DRM_IOCTL_PVR_VM_UNMAP, &unmap);
         if (ret) {
            mesa_loge("agx_pvr: VM_UNMAP failed addr=0x%" PRIx64
                      " size=0x%" PRIx64 ": %m",
                      (uint64_t)op->addr, (uint64_t)op->range);
            return ret;
         }
      } else if (op->flags & DRM_ASAHI_BIND_SINGLE_PAGE) {
         for (uint64_t off = 0; off < op->range; off += PVR_G10P_PAGE_SIZE) {
            struct drm_pvr_ioctl_vm_map_args map = {
               .vm_context_handle = dev->vm_id,
               .device_addr = op->addr + off,
               .handle = op->handle,
               .offset = op->offset,
               .size = PVR_G10P_PAGE_SIZE,
            };
            int ret = drmIoctl(dev->fd, DRM_IOCTL_PVR_VM_MAP, &map);
            if (ret) {
               mesa_loge("agx_pvr: VM_MAP(single_page) failed addr=0x%" PRIx64
                         ": %m",
                         (uint64_t)(op->addr + off));
               return ret;
            }
         }
      } else {
         struct drm_pvr_ioctl_vm_map_args map = {
            .vm_context_handle = dev->vm_id,
            .device_addr = op->addr,
            .handle = op->handle,
            .offset = op->offset,
            .size = op->range,
         };
         int ret = drmIoctl(dev->fd, DRM_IOCTL_PVR_VM_MAP, &map);
         if (ret) {
            mesa_loge("agx_pvr: VM_MAP failed handle=%u addr=0x%" PRIx64
                      " size=0x%" PRIx64 " off=0x%" PRIx64 ": %m",
                      op->handle, (uint64_t)op->addr, (uint64_t)op->range,
                      (uint64_t)op->offset);
            return ret;
         }
      }
   }

   return 0;
}

static struct agx_bo *
agx_pvr_bo_alloc(struct agx_device *dev, size_t size, size_t align,
                 enum agx_bo_flags flags)
{
   assert(!(flags & AGX_BO_EXEC) || (flags & AGX_BO_LOW_VA));

   size = ALIGN_POT(size, PVR_G10P_PAGE_SIZE);

   struct drm_pvr_ioctl_create_bo_args create = {
      .size = size,
      .flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS |
               DRM_PVR_BO_BYPASS_DEVICE_CACHE,
   };

   int ret = drmIoctl(dev->fd, DRM_IOCTL_PVR_CREATE_BO, &create);
   if (ret) {
      fprintf(stderr, "agx_pvr: CREATE_BO(0x%zx) failed: %m\n", size);
      return NULL;
   }

   uint32_t handle = create.handle;

   pthread_mutex_lock(&dev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(dev, handle);
   dev->max_handle = MAX2(dev->max_handle, handle);
   pthread_mutex_unlock(&dev->bo_map_lock);

   assert(!memcmp(bo, &((struct agx_bo){}), sizeof(*bo)));

   bo->dev = dev;
   bo->size = size;
   bo->align = align;
   bo->flags = flags;
   bo->handle = bo->uapi_handle = handle;
   bo->prime_fd = -1;

   enum agx_va_flags va_flags = (flags & AGX_BO_LOW_VA) ? AGX_VA_USC : 0;
   bo->va = agx_va_alloc(dev, size, bo->align, va_flags, 0);
   if (!bo->va) {
      fprintf(stderr, "agx_pvr: failed to allocate VMA for BO (0x%zx)\n", size);
      agx_bo_free(dev, bo);
      return NULL;
   }

   uint32_t bind = DRM_ASAHI_BIND_READ;
   if (!(flags & AGX_BO_READONLY))
      bind |= DRM_ASAHI_BIND_WRITE;

   ret = agx_bo_bind(dev, bo, bo->va->addr, bo->size, 0, bind);
   if (ret) {
      /* VA wasn't mapped, clear va before agx_bo_free so it won't VM_UNMAP */
      agx_va_free(dev, bo->va, false);
      bo->va = NULL;
      agx_bo_free(dev, bo);
      return NULL;
   }

   return bo;
}

static void
agx_pvr_bo_mmap(struct agx_device *dev, struct agx_bo *bo, void *fixed_addr)
{
   assert(bo->_map == NULL && "not double mapped");

   int flags = MAP_SHARED | (fixed_addr ? MAP_FIXED : 0);
   if (bo->prime_fd >= 0) {
      bo->_map = os_mmap(fixed_addr, bo->size, PROT_READ | PROT_WRITE, flags,
                         bo->prime_fd, 0);
      if (bo->_map != MAP_FAILED)
         return;
      bo->_map = NULL;
   }

   struct drm_pvr_ioctl_get_bo_mmap_offset_args args = {
      .handle = bo->uapi_handle,
   };

   int ret = drmIoctl(dev->fd, DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET, &args);
   if (ret) {
      fprintf(stderr, "agx_pvr: GET_BO_MMAP_OFFSET failed: %m\n");
      return;
   }

   bo->_map = os_mmap(fixed_addr, bo->size, PROT_READ | PROT_WRITE, flags,
                      dev->fd, args.offset);
   if (bo->_map == MAP_FAILED) {
      bo->_map = NULL;
      fprintf(stderr,
              "agx_pvr: mmap failed: size=0x%zx fd=%d offset=0x%" PRIx64
              ": %m\n",
              bo->size, dev->fd, (uint64_t)args.offset);
   }
}

static int
agx_pvr_bo_bind_object(struct agx_device *dev,
                       struct drm_asahi_gem_bind_object *bind)
{
   /* Timestamp objects are not backed by kernel objects on powervr. */
   bind->object_handle = 1;
   return 0;
}

static int
agx_pvr_bo_unbind_object(struct agx_device *dev, uint32_t object_handle)
{
   return 0;
}

static uint32_t
agx_pvr_get_hwrt(struct agx_device *dev, uint16_t width, uint16_t height,
                 uint8_t samples, uint16_t layers)
{
   struct agx_pvr_device *pvr = dev->pvr;

   if (!width)
      width = 1;
   if (!height)
      height = 1;
   if (!samples)
      samples = 1;
   if (!layers)
      layers = 1;

   simple_mtx_lock(&pvr->lock);

   int lru_idx = 0;
   uint64_t lru_min = UINT64_MAX;
   for (int i = 0; i < PVR_G10P_HWRT_CACHE_SIZE; i++) {
      struct agx_pvr_hwrt_entry *e = &pvr->hwrt_cache[i];
      if (e->valid && e->width == width && e->height == height &&
          e->samples == samples && e->layers == layers) {
         e->last_used = ++pvr->hwrt_lru_seq;
         uint32_t handle = e->handle;
         simple_mtx_unlock(&pvr->lock);
         return handle;
      }
      if (!e->valid) {
         lru_idx = i;
         lru_min = 0;
      } else if (e->last_used < lru_min) {
         lru_min = e->last_used;
         lru_idx = i;
      }
   }

   if (pvr->hwrt_cache[lru_idx].valid) {
      struct drm_pvr_ioctl_destroy_hwrt_dataset_args dhwrt = {
         .handle = pvr->hwrt_cache[lru_idx].handle,
      };
      drmIoctl(dev->fd, DRM_IOCTL_PVR_DESTROY_HWRT_DATASET, &dhwrt);
      pvr->hwrt_cache[lru_idx].valid = false;
   }

   uint64_t base = pvr->work_va;
   struct drm_pvr_ioctl_create_hwrt_dataset_args args = {
      .geom_data_args = {
         .tpc_dev_addr = base + WORK_OFF_TAIL,
         .tpc_size = WORK_TAIL_SIZE,
         .tpc_stride = 1,
         .vheap_table_dev_addr = base + WORK_OFF_VHEAP,
         .rtc_dev_addr = 0,
      },
      .rt_data_args = {
         {
            .pm_mlist_dev_addr = pvr->mlist_va,
            .macrotile_array_dev_addr = base + WORK_OFF_MTILE,
            .region_header_dev_addr = base + WORK_OFF_RGN,
         },
         {
            .pm_mlist_dev_addr = pvr->mlist_va,
            .macrotile_array_dev_addr = base + WORK_OFF_MTILE,
            .region_header_dev_addr = base + WORK_OFF_RGN,
         },
      },
      .free_list_handles = {pvr->free_list_handle, pvr->free_list_handle},
      .width = width,
      .height = height,
      .samples = samples,
      .layers = layers,
   };

   int ret = drmIoctl(dev->fd, DRM_IOCTL_PVR_CREATE_HWRT_DATASET, &args);
   if (ret) {
      fprintf(stderr,
              "agx_pvr: CREATE_HWRT_DATASET(%ux%u s=%u l=%u) failed: %m\n",
              width, height, samples, layers);
      simple_mtx_unlock(&pvr->lock);
      return 0;
   }

   pvr->hwrt_cache[lru_idx] = (struct agx_pvr_hwrt_entry){
      .valid = true,
      .width = width,
      .height = height,
      .samples = samples,
      .layers = layers,
      .handle = args.handle,
      .last_used = ++pvr->hwrt_lru_seq,
   };

   simple_mtx_unlock(&pvr->lock);
   return args.handle;
}

static uint32_t
f32_to_u32(float v)
{
   uint32_t u;
   memcpy(&u, &v, sizeof(u));
   return u;
}

static uint32_t
f32_div_bits(uint32_t num_bits, float denom)
{
   float num;
   memcpy(&num, &num_bits, sizeof(num));
   return f32_to_u32((float)((double)num / (double)denom));
}

static void
fill_g10p_render_streams(struct agx_device *dev,
                         const struct drm_asahi_cmd_render *c,
                         struct pvr_g10p_geom_stream *g,
                         struct pvr_g10p_frag_stream *f)
{
   struct agx_pvr_device *pvr = dev->pvr;
   uint64_t base = pvr->work_va;

   unsigned w = MAX2(c->width_px, 1u);
   unsigned h = MAX2(c->height_px, 1u);
   unsigned tile_w = c->utile_width_px ? c->utile_width_px : 32u;
   unsigned tile_h = c->utile_height_px ? c->utile_height_px : 32u;
   unsigned samples = MAX2(c->samples, 1u);

   unsigned tx = DIV_ROUND_UP(w, tile_w);
   unsigned ty = DIV_ROUND_UP(h, tile_h);
   unsigned mx = ALIGN_POT(DIV_ROUND_UP(tx, 4), 4);
   unsigned my = ALIGN_POT(DIV_ROUND_UP(ty, 4), 4);
   uint64_t isp_rgn = (5ull * mx * my) >> 2;

   /* G10P tile_mode (0x10008): tile_w/h (32->0x2000/0x8000, 16->0x1000/0x4000)
    * | sample count log2 (1->0, 2->1, 4->2).
    */
   uint64_t tile_mode = ((tile_w >= 32) ? 0x2000ull : 0x1000ull) |
                        ((tile_h >= 32) ? 0x8000ull : 0x4000ull) |
                        ((samples >= 4) ? 2ull : (samples >= 2) ? 1ull : 0ull);
   uint64_t sample_pos = c->ppp_multisamplectl ? c->ppp_multisamplectl : 0x88ull;

   /* Tilebuffer size in 2 KiB units (0 when render targets live in memory only) */
   uint32_t tib = 0;
   if (c->sample_size_B > 0) {
      uint32_t tile_bytes = tile_w * tile_h * samples * c->sample_size_B;
      tib = DIV_ROUND_UP(tile_bytes, 2048u);
   }

   memset(g, 0, sizeof(*g));
   g->main_len = 40;
   g->vdm_base = c->vdm_ctrl_stream_base;
   g->ppp_ctrl = (c->ppp_ctrl & 0x1ffu) | 2u;
   g->te_psg = 0x20000u;
   g->ext_hdr = PVR_STREAM_EXTHDR_GEOM_G10P;
   g->wclamp = 0x1e3ce5081e3ce508ull;
   g->tile_mode = tile_mode;
   g->sample_pos = sample_pos;
   g->vdm_call_stack = base + WORK_OFF_CSTACK;
   for (unsigned i = 0; i < 3; i++) {
      g->units[i] = (base + WORK_OFF_UNITS + i * WORK_UNIT_STRIDE) |
                    (WORK_UNIT_SIZE_ENC << 1) | 1ull;
   }
   g->fl_buf[0] = base + WORK_OFF_FL38;
   g->fl_buf[1] = base + WORK_OFF_FL58;
   g->r64_0 = 0;
   g->r64_8 = 1;
   g->r_10130 = (uint32_t)sample_pos;

   memset(f, 0, sizeof(*f));
   f->main_len = 376;
   f->isp_scissor_base = c->isp_scissor_base ? c->isp_scissor_base
                                             : (base + WORK_OFF_DUMMY_SCISSOR);
   f->isp_dbias_base = c->isp_dbias_base;
   f->isp_oclqry_base = 0;
   /* Note: in G10P Start3D, regs64[7/9/11] are 0x15020/0x15320/0x15318
    * (isp_ctl and auxiliary words), not ZLS load/store. Leave them 0 so
    * single-pass on-chip depth testing via isp_bgobjdepth/isp_bgobjvals works
    * without clobbering unrelated registers. Since on-chip depth stays 32F
    * when ZLS is off, convert Z16 clear values (Z Format == 2) to float32.
    */
   f->isp_zlsctl = 0;
   f->isp_zload_store_base = 0;
   f->isp_stencil_load_store_base = 0;
   if (((c->zls_ctrl >> 25) & 3u) == 2u) {
      f->isp_bgobjdepth =
         f32_to_u32((float)(c->isp_bgobjdepth & 0xffffu) / 65535.0f);
   } else {
      f->isp_bgobjdepth = c->isp_bgobjdepth;
   }
   f->isp_bgobjvals = c->isp_bgobjvals ? c->isp_bgobjvals : 0x300u;

   f->ext_hdr = PVR_STREAM_EXTHDR_FRAG_G10P;
   f->tile_mode = tile_mode;

   /* G10P LoadShader word (0x15368): bits 0..7 USC counts, bit 8 imageblock
    * non-empty, bits 17..21 ceil(imageblock_bytes/2048) (32->0), bits 22..23
    * log2(samples), bits 32..35 pixel_bytes/8 (16->0).
    */
   uint64_t bg0 = c->bg.rsrc_spec & 0x7fffull;
   if (tib > 0) {
      unsigned log2_s = (samples >= 4) ? 2u : (samples >= 2) ? 1u : 0u;
      unsigned pbytes8 = (c->sample_size_B / 8u) & 0xfu;
      bg0 |= BITFIELD64_BIT(8) | ((uint64_t)(tib & 0x1fu) << 17) |
             ((uint64_t)log2_s << 22) | ((uint64_t)pbytes8 << 32);
   }
   f->bg[0] = bg0;
   f->bg[1] = c->bg.usc;
   f->sample_pos = sample_pos;
   f->r_15048 = 0;
   f->isp_rgn = isp_rgn;
   f->eot[0] = c->eot.rsrc_spec;
   f->eot[1] = c->eot.usc;
   f->line[0] = f32_div_bits(0x3e89309cu, (float)w);
   f->line[1] = f32_div_bits(0x3e89309cu, (float)h);
   f->line[2] = f32_div_bits(0x3fddb3d9u, (float)w);
   f->line[3] = f32_div_bits(0x3fddb3d9u, (float)h);
   f->line[4] = f32_to_u32((float)w * 16.0f);
   f->line[5] = f32_to_u32((float)h * 16.0f);
   f->tib = tib;
   f->r_15358 = 0x1fu;
   f->r_10038 =
      (c->flags & DRM_ASAHI_RENDER_PROCESS_EMPTY_TILES) ? 0x10000ull : 0ull;
}

static struct drm_pvr_sync_op
translate_sync_op(const struct drm_asahi_sync *s, bool signal)
{
   uint32_t flags = signal ? DRM_PVR_SYNC_OP_FLAG_SIGNAL
                           : DRM_PVR_SYNC_OP_FLAG_WAIT;
   uint64_t val = 0;

   if (s->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ) {
      flags |= DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ;
      val = s->timeline_value;
   } else {
      flags |= DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ;
   }

   return (struct drm_pvr_sync_op){
      .handle = s->handle,
      .flags = flags,
      .value = val,
   };
}

struct pvr_job_storage {
   union {
      struct pvr_g10p_compute_stream comp;
      struct pvr_g10p_geom_stream geom;
      struct pvr_g10p_frag_stream frag;
   } stream;
};

static int
agx_pvr_submit(struct agx_device *dev, struct drm_asahi_submit *submit,
               struct agx_submit_virt *virt)
{
   struct agx_pvr_device *pvr = dev->pvr;

   if (!submit->queue_id || submit->queue_id > PVR_G10P_MAX_QUEUES)
      return -EINVAL;

   simple_mtx_lock(&pvr->lock);
   struct agx_pvr_queue q = pvr->queues[submit->queue_id - 1];
   simple_mtx_unlock(&pvr->lock);

   if (!q.active)
      return -EINVAL;

   /* First pass: count hardware jobs */
   const uint8_t *cmd_ptr = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   const uint8_t *cmd_end = cmd_ptr + submit->cmdbuf_size;
   unsigned num_jobs = 0;

   while (cmd_ptr + sizeof(struct drm_asahi_cmd_header) <= cmd_end) {
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cmd_ptr, sizeof(hdr));
      cmd_ptr += sizeof(hdr);
      if (cmd_ptr + hdr.size > cmd_end)
         return -EINVAL;

      if (hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE)
         num_jobs += 1;
      else if (hdr.cmd_type == DRM_ASAHI_CMD_RENDER)
         num_jobs += 2; /* geometry + fragment */

      cmd_ptr += hdr.size;
   }

   if (num_jobs == 0) {
      /* Nothing to submit; signal out syncs immediately if any */
      const struct drm_asahi_sync *syncs =
         (const struct drm_asahi_sync *)(uintptr_t)submit->syncs;
      for (uint32_t i = 0; i < submit->out_sync_count; i++) {
         const struct drm_asahi_sync *s = &syncs[submit->in_sync_count + i];
         uint32_t handle = s->handle;
         uint64_t val = s->timeline_value;
         if (s->sync_type == DRM_ASAHI_SYNC_TIMELINE_SYNCOBJ)
            drmSyncobjTimelineSignal(dev->fd, &handle, &val, 1);
         else
            drmSyncobjSignal(dev->fd, &handle, 1);
      }
      return 0;
   }

   struct drm_pvr_job *jobs = calloc(num_jobs, sizeof(*jobs));
   struct pvr_job_storage *storage = calloc(num_jobs, sizeof(*storage));
   uint32_t *chain_syncs =
      num_jobs > 1 ? calloc(num_jobs - 1, sizeof(*chain_syncs)) : NULL;
   struct drm_pvr_sync_op **job_syncs = calloc(num_jobs, sizeof(*job_syncs));

   int ret = 0;
   unsigned created_chains = 0;
   if (!jobs || !storage || (num_jobs > 1 && !chain_syncs) || !job_syncs) {
      ret = -ENOMEM;
      goto out;
   }

   for (unsigned i = 0; i + 1 < num_jobs; i++) {
      ret = drmSyncobjCreate(dev->fd, 0, &chain_syncs[i]);
      if (ret)
         goto out;
      created_chains++;
   }

   /* Second pass: build PowerVR jobs */
   cmd_ptr = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   unsigned j = 0;

   while (cmd_ptr + sizeof(struct drm_asahi_cmd_header) <= cmd_end) {
      struct drm_asahi_cmd_header hdr;
      memcpy(&hdr, cmd_ptr, sizeof(hdr));
      cmd_ptr += sizeof(hdr);

      if (hdr.cmd_type == DRM_ASAHI_CMD_COMPUTE) {
         struct drm_asahi_cmd_compute c = {0};
         memcpy(&c, cmd_ptr, MIN2(hdr.size, sizeof(c)));

         struct pvr_g10p_compute_stream *cs = &storage[j].stream.comp;
         cs->main_len = sizeof(*cs);
         cs->cdm_base = c.cdm_ctrl_stream_base;
         cs->ctx_state = pvr->work_va + WORK_OFF_COMP_STATE;

         jobs[j] = (struct drm_pvr_job){
            .type = DRM_PVR_JOB_TYPE_COMPUTE,
            .context_handle = q.compute_ctx,
            .flags = 0,
            .cmd_stream_len = sizeof(*cs),
            .cmd_stream = (uintptr_t)cs,
         };
         j++;
      } else if (hdr.cmd_type == DRM_ASAHI_CMD_RENDER) {
         struct drm_asahi_cmd_render c = {0};
         memcpy(&c, cmd_ptr, MIN2(hdr.size, sizeof(c)));

         uint32_t hwrt = agx_pvr_get_hwrt(dev, c.width_px, c.height_px,
                                          c.samples, c.layers);
         if (!hwrt) {
            ret = -ENOMEM;
            goto out;
         }

         struct pvr_g10p_geom_stream *gs = &storage[j].stream.geom;
         struct pvr_g10p_frag_stream *fs = &storage[j + 1].stream.frag;
         fill_g10p_render_streams(dev, &c, gs, fs);

         jobs[j] = (struct drm_pvr_job){
            .type = DRM_PVR_JOB_TYPE_GEOMETRY,
            .context_handle = q.render_ctx,
            .flags = DRM_PVR_SUBMIT_JOB_GEOM_CMD_FIRST |
                     DRM_PVR_SUBMIT_JOB_GEOM_CMD_LAST,
            .cmd_stream_len = sizeof(*gs),
            .cmd_stream = (uintptr_t)gs,
            .hwrt = {.set_handle = hwrt, .data_index = 0},
         };
         jobs[j + 1] = (struct drm_pvr_job){
            .type = DRM_PVR_JOB_TYPE_FRAGMENT,
            .context_handle = q.render_ctx,
            .flags = 0,
            .cmd_stream_len = sizeof(*fs),
            .cmd_stream = (uintptr_t)fs,
            .hwrt = {.set_handle = hwrt, .data_index = 0},
         };
         j += 2;
      }

      cmd_ptr += hdr.size;
   }

   /* Wire sync ops: first job waits on in_syncs + prior VM submit (to protect
    * shared work_bo/free_list/hwrt), chain between jobs, last signals out_syncs
    * + timeline_syncobj (so agx_pvr_bo_bind can safely wait before VM_UNMAP).
    */
   const struct drm_asahi_sync *asahi_syncs =
      (const struct drm_asahi_sync *)(uintptr_t)submit->syncs;

   simple_mtx_lock(&pvr->submit_lock);
   simple_mtx_lock(&pvr->lock);
   uint64_t prev_seq = pvr->timeline_seq;
   uint64_t cur_seq = ++pvr->timeline_seq;
   simple_mtx_unlock(&pvr->lock);

   for (unsigned i = 0; i < num_jobs; i++) {
      uint32_t n_in = (i == 0) ? (submit->in_sync_count + (prev_seq > 0 ? 1 : 0)) : 1;
      uint32_t n_out = (i + 1 == num_jobs) ? (submit->out_sync_count + 1) : 1;
      uint32_t total = n_in + n_out;

      if (!total)
         continue;

      job_syncs[i] = calloc(total, sizeof(struct drm_pvr_sync_op));
      if (!job_syncs[i]) {
         drmSyncobjTimelineSignal(dev->fd, &pvr->timeline_syncobj, &cur_seq, 1);
         simple_mtx_unlock(&pvr->submit_lock);
         ret = -ENOMEM;
         goto out;
      }

      unsigned k = 0;
      if (i == 0) {
         for (uint32_t s = 0; s < submit->in_sync_count; s++)
            job_syncs[i][k++] = translate_sync_op(&asahi_syncs[s], false);
         if (prev_seq > 0) {
            job_syncs[i][k++] = (struct drm_pvr_sync_op){
               .handle = pvr->timeline_syncobj,
               .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                        DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
               .value = prev_seq,
            };
         }
      } else {
         job_syncs[i][k++] = (struct drm_pvr_sync_op){
            .handle = chain_syncs[i - 1],
            .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
                     DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
         };
      }

      if (i + 1 == num_jobs) {
         for (uint32_t s = 0; s < submit->out_sync_count; s++) {
            job_syncs[i][k++] =
               translate_sync_op(&asahi_syncs[submit->in_sync_count + s], true);
         }
         job_syncs[i][k++] = (struct drm_pvr_sync_op){
            .handle = pvr->timeline_syncobj,
            .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
                     DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ,
            .value = cur_seq,
         };
      } else {
         job_syncs[i][k++] = (struct drm_pvr_sync_op){
            .handle = chain_syncs[i],
            .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
                     DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
         };
      }

      jobs[i].sync_ops = (struct drm_pvr_obj_array){
         .stride = sizeof(struct drm_pvr_sync_op),
         .count = total,
         .array = (uintptr_t)job_syncs[i],
      };
   }

   /* Submit each render pair (GEOM+FRAG) and each compute job in its own
    * SUBMIT_JOBS ioctl, draining between batches so G10P firmware does not
    * run a compute job concurrently with an in-flight render pass.
    */
   for (unsigned b = 0; b < num_jobs; ) {
      unsigned count =
         (jobs[b].type == DRM_PVR_JOB_TYPE_GEOMETRY && b + 1 < num_jobs &&
          jobs[b + 1].type == DRM_PVR_JOB_TYPE_FRAGMENT)
            ? 2
            : 1;

      struct drm_pvr_ioctl_submit_jobs_args submit_args = {
         .jobs = DRM_PVR_OBJ_ARRAY(count, &jobs[b]),
      };

      ret = drmIoctl(dev->fd, DRM_IOCTL_PVR_SUBMIT_JOBS, &submit_args);
      if (ret) {
         mesa_loge("agx_pvr: SUBMIT_JOBS failed (at job %u/%u): %m",
                   b + submit_args.jobs.count, num_jobs);
         /* Signal timeline_syncobj on failure so future waits do not deadlock */
         drmSyncobjTimelineSignal(dev->fd, &pvr->timeline_syncobj, &cur_seq, 1);
         break;
      }

      if (b + count < num_jobs) {
         uint32_t wait_handle = chain_syncs[b + count - 1];
         drmSyncobjWait(dev->fd, &wait_handle, 1, INT64_MAX,
                        DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      }

      b += count;
   }
   simple_mtx_unlock(&pvr->submit_lock);

out:
   for (unsigned i = 0; i < num_jobs; i++)
      free(job_syncs ? job_syncs[i] : NULL);
   free(job_syncs);
   for (unsigned i = 0; i < created_chains; i++)
      drmSyncobjDestroy(dev->fd, chain_syncs[i]);
   free(chain_syncs);
   free(storage);
   free(jobs);
   return ret;
}

const agx_device_ops_t agx_pvr_device_ops = {
   .bo_alloc = agx_pvr_bo_alloc,
   .bo_bind = agx_pvr_bo_bind,
   .bo_mmap = agx_pvr_bo_mmap,
   .get_params = agx_pvr_get_params,
   .submit = agx_pvr_submit,
   .bo_bind_object = agx_pvr_bo_bind_object,
   .bo_unbind_object = agx_pvr_bo_unbind_object,
};
