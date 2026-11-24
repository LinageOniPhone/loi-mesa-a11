/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#include "xd_device.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>

#include "drm-uapi/pvr_drm.h"
#include "util/macros.h"
#include "util/log.h"
#include "util/u_math.h"

static int
xd_ioctl(struct xd_device *dev, unsigned long req, void *arg)
{
   int ret;

   do {
      ret = ioctl(dev->fd, req, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret == -1 ? -errno : 0;
}

/*
 * The heaps from DEV_QUERY: general (0), PDS code/data (1, the A11's state
 * data heap at XD_STATE_BASE), USC code (2).
 */
static bool
xd_query_heaps(struct xd_device *dev)
{
   struct drm_pvr_heap heaps[8] = {0};
   struct drm_pvr_dev_query_heap_info info = {
      .heaps = {
         .stride = sizeof(heaps[0]),
         .count = ARRAY_SIZE(heaps),
         .array = (uintptr_t)heaps,
      },
   };
   struct drm_pvr_ioctl_dev_query_args q = {
      .type = DRM_PVR_DEV_QUERY_HEAP_INFO_GET,
      .pointer = (uintptr_t)&info,
      .size = sizeof(info),
   };

   if (xd_ioctl(dev, DRM_IOCTL_PVR_DEV_QUERY, &q) || info.heaps.count < 3)
      return false;
   dev->heap_base[XD_HEAP_GENERAL] = heaps[DRM_PVR_HEAP_GENERAL].base;
   dev->heap_size[XD_HEAP_GENERAL] = heaps[DRM_PVR_HEAP_GENERAL].size;
   dev->heap_base[XD_HEAP_STATE] = heaps[DRM_PVR_HEAP_PDS_CODE_DATA].base;
   dev->heap_size[XD_HEAP_STATE] = heaps[DRM_PVR_HEAP_PDS_CODE_DATA].size;
   dev->heap_base[XD_HEAP_USC] = heaps[DRM_PVR_HEAP_USC_CODE].base;
   dev->heap_size[XD_HEAP_USC] = heaps[DRM_PVR_HEAP_USC_CODE].size;
   /* the A11's layout (x-droid kernel patch 0033): anything else is not ours */
   if (dev->heap_base[XD_HEAP_STATE] != XD_STATE_BASE ||
       dev->heap_base[XD_HEAP_USC] < XD_USC_BASE ||
       dev->heap_base[XD_HEAP_USC] + dev->heap_size[XD_HEAP_USC] > XD_USC_BASE + (1ull << 32))
      return false;
   return true;
}

bool
xd_device_init(struct xd_device *dev, int fd)
{
   struct drm_pvr_ioctl_create_vm_context_args vm = {0};

   memset(dev, 0, sizeof(*dev));
   dev->fd = fd;
   if (!xd_query_heaps(dev)) {
      mesa_loge("xdroid: not an A11 with x-droid's kernel interface");
      return false;
   }
   if (xd_ioctl(dev, DRM_IOCTL_PVR_CREATE_VM_CONTEXT, &vm)) {
      mesa_loge("xdroid: CREATE_VM_CONTEXT failed");
      return false;
   }
   dev->vm = vm.handle;
   dev->fresh_va = getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "fresh-va");
   simple_mtx_init(&dev->lock, mtx_plain);
   for (unsigned h = 0; h < XD_HEAP_COUNT; ++h)
      util_vma_heap_init(&dev->heap[h], dev->heap_base[h], dev->heap_size[h]);
   return true;
}

void
xd_device_fini(struct xd_device *dev)
{
   struct drm_pvr_ioctl_destroy_vm_context_args vm = { .handle = dev->vm };

   xd_ioctl(dev, DRM_IOCTL_PVR_DESTROY_VM_CONTEXT, &vm);
   for (unsigned h = 0; h < XD_HEAP_COUNT; ++h)
      util_vma_heap_finish(&dev->heap[h]);
   simple_mtx_destroy(&dev->lock);
}

struct xd_bo *
xd_bo_create(struct xd_device *dev, uint64_t size, enum xd_heap heap)
{
   struct xd_bo *bo = calloc(1, sizeof(*bo));
   struct drm_pvr_ioctl_create_bo_args c = {
      .size = align64(MAX2(size, 1), XD_PAGE),
      .flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
   };
   struct drm_pvr_ioctl_get_bo_mmap_offset_args mo = {0};
   struct drm_pvr_ioctl_vm_map_args m = {0};

   if (!bo)
      return NULL;
   bo->heap = heap;
   bo->size = c.size;
   if (xd_ioctl(dev, DRM_IOCTL_PVR_CREATE_BO, &c))
      goto fail_free;
   bo->handle = c.handle;
   mo.handle = bo->handle;
   if (xd_ioctl(dev, DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET, &mo))
      goto fail_close;
   bo->map = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, mo.offset);
   if (bo->map == MAP_FAILED)
      goto fail_close;

   simple_mtx_lock(&dev->lock);
   bo->va = util_vma_heap_alloc(&dev->heap[heap], bo->size, XD_PAGE);
   simple_mtx_unlock(&dev->lock);
   if (!bo->va)
      goto fail_unmap;
   m.vm_context_handle = dev->vm;
   m.device_addr = bo->va;
   m.handle = bo->handle;
   m.size = bo->size;
   if (xd_ioctl(dev, DRM_IOCTL_PVR_VM_MAP, &m))
      goto fail_va;
   return bo;

fail_va:
   simple_mtx_lock(&dev->lock);
   util_vma_heap_free(&dev->heap[heap], bo->va, bo->size);
   simple_mtx_unlock(&dev->lock);
fail_unmap:
   munmap(bo->map, bo->size);
fail_close: {
   struct drm_gem_close cl = { .handle = bo->handle };
   xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &cl);
}
fail_free:
   free(bo);
   return NULL;
}

struct xd_bo *
xd_bo_import(struct xd_device *dev, int fd, uint64_t size, enum xd_heap heap)
{
   struct xd_bo *bo = calloc(1, sizeof(*bo));
   struct drm_prime_handle ph = { .fd = fd };
   struct drm_pvr_ioctl_vm_map_args m = {0};

   if (!bo)
      return NULL;
   if (xd_ioctl(dev, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph)) {
      free(bo);
      return NULL;
   }
   bo->handle = ph.handle;
   bo->heap = heap;
   bo->size = align64(size, XD_PAGE);
   simple_mtx_lock(&dev->lock);
   bo->va = util_vma_heap_alloc(&dev->heap[heap], bo->size, XD_PAGE);
   simple_mtx_unlock(&dev->lock);
   m.vm_context_handle = dev->vm;
   m.device_addr = bo->va;
   m.handle = bo->handle;
   m.size = bo->size;
   if (!bo->va || xd_ioctl(dev, DRM_IOCTL_PVR_VM_MAP, &m)) {
      struct drm_gem_close cl = { .handle = bo->handle };

      if (bo->va) {
         simple_mtx_lock(&dev->lock);
         util_vma_heap_free(&dev->heap[heap], bo->va, bo->size);
         simple_mtx_unlock(&dev->lock);
      }
      xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &cl);
      free(bo);
      return NULL;
   }
   return bo;
}

/* Morton index, the y bit first (the render job's tile order) */
static uint64_t
morton_y(unsigned x, unsigned y)
{
   uint64_t m = 0;

   for (unsigned b = 0; b < 16; b++)
      m |= (uint64_t)((y >> b) & 1) << (2 * b) | (uint64_t)((x >> b) & 1) << (2 * b + 1);
   return m;
}

uint64_t
xd_zs_depth_page(unsigned x, unsigned y, bool depth16)
{
   /* the tile's Morton index, its low bits (y, x, y for 16-bit: 2x4 tiles;
    * y, x for 32-bit: 2x2) inside the page */
   return (morton_y(x / 32, y / 32) >> (depth16 ? 3 : 2)) * XD_PAGE;
}

/*
 * The render job stores depth as 32x32 tiles of 4 KiB in Morton order (y
 * bit first) over a power of two square, the stencil plane likewise at
 * 1 KiB per tile (x-droid kernel patches 0036, 0037), 16-bit depth at
 * 2 KiB (patch 0038). A 16 KiB GPU page then holds a 2x2 group of depth
 * tiles (2 wide, 4 high for 16-bit; a 4x4 group of stencil tiles). iOS maps only the pages its image
 * touches (its Depth32Float textures hold whole page groups row by row,
 * 0xaf8000 bytes at 1125x2436, inside a GPU span of the Morton square):
 * so does this, the pages in row order in one buffer, each mapped at its
 * Morton place in a reserved span; the rest of the span stays unmapped.
 */
struct xd_bo *
xd_bo_create_zs(struct xd_device *dev, unsigned w, unsigned h, bool stencil, bool depth16)
{
   const unsigned tx = (w + 31) / 32, ty = (h + 31) / 32;
   const unsigned dgw = (tx + 1) / 2, dgh = depth16 ? (ty + 3) / 4 : (ty + 1) / 2;
   const unsigned sgw = (tx + 3) / 4, sgh = (ty + 3) / 4;   /* stencil pages */
   const uint64_t dspan = xd_zs_depth_page(32 * tx - 1, 32 * ty - 1, depth16) + XD_PAGE;
   const uint64_t sspan = stencil ? (morton_y(sgw - 1, sgh - 1) + 1) * XD_PAGE : 0;
   const unsigned n = dgw * dgh + (stencil ? sgw * sgh : 0);
   struct xd_bo *bo = calloc(1, sizeof(*bo));
   struct drm_pvr_ioctl_create_bo_args c = {
      .size = (uint64_t)n * XD_PAGE,
      .flags = DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
   };
   struct drm_pvr_ioctl_get_bo_mmap_offset_args mo = {0};

   assert(dspan == (((depth16 ? XD_DEPTH16_SIZE(w, h) : XD_DEPTH_SIZE(w, h)) + XD_PAGE - 1) &
                    ~(uint64_t)(XD_PAGE - 1)));
   if (!bo)
      return NULL;
   bo->heap = XD_HEAP_GENERAL;
   bo->size = c.size;
   bo->va_size = dspan + sspan;
   bo->pages = calloc(n, sizeof(uint64_t));
   if (!bo->pages || xd_ioctl(dev, DRM_IOCTL_PVR_CREATE_BO, &c)) {
      free(bo->pages);
      free(bo);
      return NULL;
   }
   bo->handle = c.handle;
   mo.handle = bo->handle;
   if (!xd_ioctl(dev, DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET, &mo))
      bo->map = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, mo.offset);
   if (bo->map == MAP_FAILED)
      bo->map = NULL;
   simple_mtx_lock(&dev->lock);
   bo->va = util_vma_heap_alloc(&dev->heap[bo->heap], bo->va_size, XD_PAGE);
   simple_mtx_unlock(&dev->lock);
   if (!bo->va) {
      xd_bo_destroy(dev, bo);
      return NULL;
   }
   for (unsigned i = 0; i < n; ++i) {
      bool s = i >= dgw * dgh;
      unsigned k = s ? i - dgw * dgh : i, gw = s ? sgw : dgw;
      struct drm_pvr_ioctl_vm_map_args m = {
         .vm_context_handle = dev->vm,
         .device_addr = bo->va + (s ? dspan + morton_y(k % gw, k / gw) * XD_PAGE
                                    : xd_zs_depth_page(k % gw * 64, k / gw * (depth16 ? 128 : 64),
                                                       depth16)),
         .handle = bo->handle,
         .offset = (uint64_t)i * XD_PAGE,
         .size = XD_PAGE,
      };

      if (xd_ioctl(dev, DRM_IOCTL_PVR_VM_MAP, &m)) {
         xd_bo_destroy(dev, bo);
         return NULL;
      }
      bo->pages[bo->npages++] = m.device_addr;
   }
   return bo;
}

void
xd_bo_destroy(struct xd_device *dev, struct xd_bo *bo)
{
   if (!bo)
      return;
   if (bo->va_size) {   /* mapped page by page */
      for (unsigned i = 0; i < bo->npages; ++i) {
         struct drm_pvr_ioctl_vm_unmap_args pu = {
            .vm_context_handle = dev->vm, .device_addr = bo->pages[i], .size = XD_PAGE,
         };
         xd_ioctl(dev, DRM_IOCTL_PVR_VM_UNMAP, &pu);
      }
      if (bo->va && !dev->fresh_va) {
         simple_mtx_lock(&dev->lock);
         util_vma_heap_free(&dev->heap[bo->heap], bo->va, bo->va_size);
         simple_mtx_unlock(&dev->lock);
      }
      if (bo->map)
         munmap(bo->map, bo->size);
      struct drm_gem_close pcl = { .handle = bo->handle };
      xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &pcl);
      free(bo->pages);
      free(bo);
      return;
   }

   struct drm_pvr_ioctl_vm_unmap_args u = {
      .vm_context_handle = dev->vm,
      .device_addr = bo->va,
      .size = bo->size,
   };
   struct drm_gem_close cl = { .handle = bo->handle };

   xd_ioctl(dev, DRM_IOCTL_PVR_VM_UNMAP, &u);
   if (!dev->fresh_va) {
      simple_mtx_lock(&dev->lock);
      util_vma_heap_free(&dev->heap[bo->heap], bo->va, bo->size);
      simple_mtx_unlock(&dev->lock);
   }
   if (bo->map)
      munmap(bo->map, bo->size);
   xd_ioctl(dev, DRM_IOCTL_GEM_CLOSE, &cl);
   free(bo);
}

int
xd_submit_compute(struct xd_device *dev, uint64_t stream_va)
{
   struct xd_apple_compute cmd = {
      .magic = XD_APPLE_COMPUTE_MAGIC,
      .vm_context_handle = dev->vm,
      .stream_va = stream_va,
   };
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_COMPUTE,
      .sync_ops = { .stride = sizeof(struct drm_pvr_sync_op) },
      .cmd_stream = (uintptr_t)&cmd,
      .cmd_stream_len = sizeof(cmd),
   };
   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = { .stride = sizeof(job), .count = 1, .array = (uintptr_t)&job },
   };

   return xd_ioctl(dev, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
}

int
xd_submit_render(struct xd_device *dev, const struct xd_apple_render *r)
{
   struct xd_apple_render cmd = *r;
   struct drm_pvr_job job = {
      .type = DRM_PVR_JOB_TYPE_GEOMETRY,
      .sync_ops = { .stride = sizeof(struct drm_pvr_sync_op) },
      .cmd_stream = (uintptr_t)&cmd,
      /* the 64-byte command unless there is a depth buffer (kernels before
       * patch 0036 take only that) */
      .cmd_stream_len = r->flags & (XD_RENDER_SCISSOR | XD_RENDER_DEPTH_BIAS)
                           ? sizeof(cmd)
                           : r->flags & (XD_RENDER_DEPTH_LOAD | XD_RENDER_DEPTH_STORE |
                                         XD_RENDER_STENCIL_LOAD | XD_RENDER_STENCIL_STORE)
                           ? offsetof(struct xd_apple_render, scissor_va)
                           : offsetof(struct xd_apple_render, depth_va),
   };
   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = { .stride = sizeof(job), .count = 1, .array = (uintptr_t)&job },
   };

   cmd.magic = XD_APPLE_RENDER_MAGIC;
   cmd.vm_context_handle = dev->vm;
   return xd_ioctl(dev, DRM_IOCTL_PVR_SUBMIT_JOBS, &args);
}
