/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_DEVICE_H
#define PVR_DEVICE_H

#include <xf86drm.h>

#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_meta.h"
#include "vk_physical_device.h"

#include "wsi_common.h"

#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

#include "ds/pvr_driver_ds.h"
#include "g9p_formats.h"
#include "pvr_bo.h"
#include "pvr_common.h"
#include "pvr_macros.h"
#include "pvr_pds.h"
#include "pvr_spm.h"
#include "pvr_usc.h"
#include "pvr_winsys.h"

typedef struct _pco_ctx pco_ctx;
typedef struct _pdsc_program pdsc_program;

struct pvr_border_color_table;
struct pvr_device_static_clear_state;
struct pvr_instance;
struct pvr_queue;
struct pvr_render_target;

struct pvr_compute_query_shader {
   struct pvr_suballoc_bo *usc_bo;

   /* The A9 uses native, open NIR query kernels rather than Rogue's common
    * precompiled programs. The bindings name raw addresses supplied by the
    * query recorder; G9P_PUSH_CONSTANTS names its small parameter block. */
   unsigned g5p_num_regs;
   unsigned g5p_local_dwords;
   unsigned g5p_num_buffers;
   struct {
      unsigned set;
      unsigned binding;
   } g5p_buffers[4];

   struct pvr_pds_upload pds_prim_code;
   uint32_t primary_data_size_dw;
   uint32_t primary_num_temps;

   struct pvr_pds_info info;
   struct pvr_pds_upload pds_sec_code;
};

struct pvr_device {
   struct vk_device vk;
   struct vk_device_dispatch_table *errlog_orig;
   struct pvr_instance *instance;
   struct pvr_physical_device *pdevice;

   /* G9P: image blits and copies drawn by the GPU (vk_meta), see g9p_meta_blit() */
   struct vk_meta_device meta;
   bool meta_ready;

   struct pvr_winsys *ws;
   struct pvr_winsys_heaps heaps;

   struct pvr_free_list *global_free_list;

   struct pvr_queue *queues;
   uint32_t queue_count;

   /*
    * Apple G9P: the bound buffer/image ranges, to find device addresses'
    * memory for transfers done on the CPU (pvr_arch_g9p_transfer.c)
    */
   struct {
      simple_mtx_t lock;
      struct util_dynarray vmas; /* struct pvr_winsys_vma * */
      /* set by g9p_device_init(): driver BOs (pvr_bo_alloc()) are added from then on */
      bool ready;
   } g9p_vmas;

   /* G5P memory cuts, read once at device creation (pvr_arch_g5p.c). Each is
    * on by default; its PVR_MEM_<NAME>=0 switch turns it off.
    */
   struct {
      /* PVR_MEM_LAZY_ZLS: depth/stencil memory gets its GPU mapping (and
       * so its pages) at the first use that touches it (pvr_image.c) */
      bool lazy_zls;
      simple_mtx_t lazy_lock;
      /* bo_log: bytes bound lazily, and of those, bytes backed since */
      uint64_t lazy_bound_bytes;
      uint64_t lazy_backed_bytes;
      /* PVR_MEM_RT_TRIM: cached render-target datasets idle for longer than
       * rt_trim_ms are freed (pvr_rt_dataset.c) */
      bool rt_trim;
      uint32_t rt_trim_ms;
      /* PVR_RT_CACHE_MAX: released datasets the cache keeps (G5P default
       * 256; 0: the built-in 64, pvr_rt_dataset.c) */
      uint32_t rt_cache_max;
   } mem_cut;

   /* Running count of the number of job submissions across all queue. */
   uint32_t global_cmd_buffer_submit_count;

   /* Running count of the number of presentations across all queues. */
   uint32_t global_queue_present_count;

   uint32_t pixel_event_data_size_in_dwords;

   uint64_t input_attachment_sampler;

   struct pvr_pds_upload pds_compute_fence_program;
   struct pvr_pds_upload pds_compute_empty_program;

   /* Apple G9P: the programs every compute pass ends with (pvr_arch_g9p.c) */
   struct {
      struct pvr_suballoc_bo *empty_kernel;
      struct pvr_pds_upload kick;
      struct pvr_pds_upload fence;
      /* and the device-level graphics programs (pvr_arch_g9p_gfx.c) */
      struct pvr_g9p_gfx_programs {
         struct pvr_suballoc_bo *clear_usc, *eot_usc[2], *eot_ms_usc[2], *vdm_end_usc;
         /* load op: the old target sampled at the pixel position, and its kick */
         struct pvr_suballoc_bo *load_usc[G9P_OUTPUT_COUNT];
         struct pvr_pds_upload load_kick[G9P_OUTPUT_COUNT];
         /* the same at 2, 4 and 8 samples, each sample its own (g9p_ms_load_coords()) */
         struct pvr_suballoc_bo *load_ms_usc[3][G9P_OUTPUT_COUNT];
         struct pvr_pds_upload load_ms_kick[3][G9P_OUTPUT_COUNT];
         /* depth/stencil clear draws: the tile's colour unchanged, and its kick */
         struct pvr_suballoc_bo *keep_usc[G9P_OUTPUT_COUNT];
         struct pvr_pds_upload keep_kick[G9P_OUTPUT_COUNT];
         /* vkCmdClearAttachments: a vertex shader of (x, y) pairs and its kick */
         struct pvr_suballoc_bo *clear_vs_usc;
         struct pvr_pds_upload clear_vs_kick;
         /* clears of other outputs: the words from the common store, packed by the CPU */
         struct pvr_suballoc_bo *clear_raw_usc[G9P_OUTPUT_COUNT];
         struct pvr_pds_upload clear_raw_kick[G9P_OUTPUT_COUNT];
         /* several targets: end of tile by their count, others made when first used */
         /* by target count, and a mask of the targets of 32-bit channels */
         struct pvr_suballoc_bo *eot_mrt_usc[5][16];
         struct pvr_suballoc_bo *eot_mrt_ms_usc[5][16];
         simple_mtx_t cached_lock;
         struct g9p_cached_program {
            uint64_t key;
            struct pvr_suballoc_bo *usc;
            struct pvr_pds_upload kick;
         } cached[128];
         unsigned num_cached;
         /* kick bundles (data, code at +0x20) */
         struct pvr_pds_upload clear_kick, vdm_end;
         /* code only: HALT, one DMA (data per use), the end of tile */
         struct pvr_pds_upload halt, dma, eot;
         /* stream out: 16 bytes of data, HALT after it */
         struct pvr_pds_upload stream_out;
         /* two VDM context state buffers */
         struct pvr_suballoc_bo *ctx_state;
         /* zeros (texture state dwords 4-7) */
         struct pvr_suballoc_bo *zeros;
      } gfx;
      /*
       * The parameter buffer every render-target dataset shares as its local
       * free list (pvr_arch_render_target_dataset_create())
       */
      struct pvr_free_list *free_list;
      /*
       * A stencil level under a tile's 32 pixels renders here, in whole tiles
       * (g9p_ds_scratch()): allocated at its first use, CPU-mapped, its vma in
       * g9p_vmas for the CPU transfers in and out
       */
      struct {
         simple_mtx_t lock;
         struct pvr_bo *bo;
      } zls_scratch;
      /*
       * The counters of compute barriers across tasks (G9P_BARRIER_COUNTERS):
       * allocated zeroed at the first such pipeline, each count back at 0
       * after its barrier
       */
      struct {
         simple_mtx_t lock;
         struct pvr_bo *bo;
      } barriers;
   } g9p;

   /* Compute shaders for queries. */
   struct pvr_compute_query_shader availability_shader;
   struct pvr_compute_query_shader reset_queries_shader;
   struct pvr_compute_query_shader copy_results_shader;

   struct pvr_suballocator suballoc_general;
   struct pvr_suballocator suballoc_pds;
   struct pvr_suballocator suballoc_transfer;
   struct pvr_suballocator suballoc_usc;
   struct pvr_suballocator suballoc_vis_test;

   /* Command buffer uploads (general, PDS and USC heaps). They live until
    * their command buffer is reset, so they are kept apart from pipelines,
    * descriptor pools and queries, which live much longer: mixing the two
    * lets one long-lived allocation keep a whole buffer of freed uploads.
    * PVR_CMD_SUBALLOC=0 shares the allocators above instead.
    */
   bool cmd_suballoc;
   struct pvr_suballocator suballoc_cmd_general;
   struct pvr_suballocator suballoc_cmd_pds;
   struct pvr_suballocator suballoc_cmd_usc;

   /* G5P submit reuse (pvr_g5p_reuse.h); NULL when off */
   struct pvr_g5p_reuse *g5p_reuse;

   struct {
      struct pvr_pds_upload pds;
      struct pvr_suballoc_bo *usc;
   } nop_program;

   struct pvr_pds_view_index_init_program
      view_index_init_info[PVR_MAX_MULTIVIEW];
   struct pvr_pds_upload view_index_init_programs[PVR_MAX_MULTIVIEW];

   /* Issue Data Fence, Wait for Data Fence state. */
   struct {
      uint32_t usc_shareds;
      struct pvr_suballoc_bo *usc;

      /* Buffer in which the IDF/WDF program performs store ops. */
      struct pvr_bo *store_bo;
      /* Contains the initialization values for the shared registers. */
      struct pvr_bo *shareds_bo;

      struct pvr_pds_upload pds;
      struct pvr_pds_upload sw_compute_barrier_pds;
   } idfwdf_state;

   struct pvr_device_static_clear_state *static_clear_state;

   struct {
      struct pvr_suballoc_bo *usc_programs;
      struct pvr_suballoc_bo *pds_programs;

      struct pvr_spm_per_load_program_state {
         pvr_dev_addr_t pds_pixel_program_offset;
         pvr_dev_addr_t pds_uniform_program_offset;

         uint32_t pds_texture_program_data_size;
         uint32_t pds_texture_program_temps_count;
      } load_program[PVR_NUM_SPM_LOAD_SHADERS];
   } spm_load_state;

   struct pvr_device_tile_buffer_state {
      simple_mtx_t mtx;

#define PVR_MAX_TILE_BUFFER_COUNT 7U
      struct pvr_bo *buffers[PVR_MAX_TILE_BUFFER_COUNT];
      uint32_t buffer_count;
   } tile_buffer_state;

   struct pvr_spm_scratch_buffer_store spm_scratch_buffer_store;

   struct pvr_bo_store *bo_store;
   struct pvr_bo_log *bo_log;

   /* Freed control stream BOs kept mapped for reuse (pvr_bo.c,
    * pvr_bo_cache_alloc()).
    */
   struct {
      simple_mtx_t mtx;
      struct list_head bos; /* struct pvr_bo, through link */
      uint32_t count;
      bool enabled;
   } bo_cache;

   struct pvr_bo *robustness_buffer;

   struct vk_sync *presignaled_sync;

   struct {
      struct pvr_bo *zero_bo;
      struct pvr_bo *null_bo;
   } null_state;

   struct pvr_border_color_table *border_color_table;

   /* Render target state for geometry-only kicks outside a render pass. */
   struct {
      struct pvr_rt_dataset *rt_dataset;
      struct pvr_suballoc_bo *ppp_state_bo;
      size_t ppp_state_size;
   } dummy_rt;

   struct {
      pdsc_program *xfb_init;
      pdsc_program *xfb_main;
      pdsc_program *xfb_end;
      pdsc_program *xfb_vertex_count;
      pdsc_program *xfb_query_begin;
      pdsc_program *xfb_query_end;
   } pdsc_precomp_programs;

   simple_mtx_t rs_mtx;
   struct list_head render_states;

   /* Render target datasets no longer in use, kept for the next render of
    * the same size (pvr_render_target_dataset_release()). Dynamic rendering
    * sets up a new render state per vkCmdBeginRendering, so without this
    * every frame created and destroyed a dataset: several GPU buffers and a
    * kernel HWRT dataset.
    */
   simple_mtx_t rt_cache_mtx;
   struct list_head rt_dataset_cache;
   uint32_t rt_dataset_cache_count;
   uint64_t rt_dataset_cache_bytes;
   /* PVR_MEM_RT_TRIM: datasets freed for age (bo_log) */
   uint64_t rt_dataset_trimmed;
   /* bo_log: datasets built anew (cache misses), and released datasets
    * destroyed because the cache was full (count or bytes) */
   uint64_t rt_dataset_created;
   uint64_t rt_dataset_cap_evicted;

   /* Data Source for GPU tracing */
   struct pvr_ds_device ds;

   /* Apple A9 (G5P, has_apple_g5p): pvr_g5p.h */
   struct pvr_g5p_device *g5p;
};

struct pvr_device_memory {
   struct vk_device_memory vk;
   struct pvr_winsys_bo *bo;
   bool map_placed;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_device_memory,
                               vk.base,
                               VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

VK_DEFINE_HANDLE_CASTS(pvr_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline struct pvr_device *vk_to_pvr_device(struct vk_device *device)
{
   return container_of(device, struct pvr_device, vk);
}

VkResult pvr_sync_wait_many(struct vk_device *vk, uint32_t count,
                            const struct vk_sync_wait *waits,
                            enum vk_sync_wait_flags flags, uint64_t timeout);

VkResult pvr_device_tile_buffer_ensure_cap(struct pvr_device *device,
                                           uint32_t capacity);

/* The allocator a command buffer upload takes in place of a device-lifetime
 * one: general, PDS and USC uploads go to the command buffer allocators while
 * they are enabled; every other heap keeps its allocator.
 */
static inline struct pvr_suballocator *
pvr_cmd_suballocator(struct pvr_device *device,
                     struct pvr_suballocator *shared)
{
   if (!device->cmd_suballoc)
      return shared;
   if (shared == &device->suballoc_general)
      return &device->suballoc_cmd_general;
   if (shared == &device->suballoc_pds)
      return &device->suballoc_cmd_pds;
   if (shared == &device->suballoc_usc)
      return &device->suballoc_cmd_usc;
   return shared;
}

static inline void pvr_device_free_tile_buffer_state(struct pvr_device *device)
{
   for (uint32_t i = 0; i < device->tile_buffer_state.buffer_count; i++)
      pvr_bo_free(device, device->tile_buffer_state.buffers[i]);
}

VkResult pvr_bind_memory(struct pvr_device *device,
                         struct pvr_device_memory *mem,
                         VkDeviceSize offset,
                         VkDeviceSize size,
                         VkDeviceSize alignment,
                         struct pvr_winsys_vma **const vma_out,
                         pvr_dev_addr_t *const dev_addr_out);
void pvr_unbind_memory(struct pvr_device *device, struct pvr_winsys_vma *vma);

VkResult pvr_gpu_upload(struct pvr_device *device,
                        struct pvr_winsys_heap *heap,
                        const void *data,
                        size_t size,
                        uint64_t alignment,
                        struct pvr_suballoc_bo **const pvr_bo_out);
VkResult pvr_gpu_upload_pds(struct pvr_device *device,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            uint32_t data_alignment,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t code_alignment,
                            uint64_t min_alignment,
                            struct pvr_pds_upload *const pds_upload_out);
VkResult pvr_gpu_upload_usc(struct pvr_device *device,
                            const void *code,
                            size_t code_size,
                            uint64_t code_alignment,
                            struct pvr_suballoc_bo **const pvr_bo_out);

void pvr_rstate_entry_add(struct pvr_device *device,
                          struct pvr_render_state *rstate);

void pvr_rstate_entry_remove(struct pvr_device *device,
                             const struct pvr_render_state *rstate);

void pvr_render_targets_fini(struct pvr_render_target *render_targets,
                             uint32_t render_targets_count);

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(create_device)(struct pvr_physical_device *pdevice,
                                     const VkDeviceCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkDevice *pDevice);

void PVR_PER_ARCH(destroy_device)(struct pvr_device *device,
                                  const VkAllocationCallbacks *pAllocator);

uint32_t PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)(
   const struct pvr_device_info *dev_info,
   const struct pvr_device_runtime_info *dev_runtime_info,
   uint32_t fs_common_size,
   uint32_t min_tiles_in_flight);

#   define pvr_arch_calc_fscommon_size_and_tiles_in_flight \
      PVR_PER_ARCH(calc_fscommon_size_and_tiles_in_flight)

VkResult PVR_PER_ARCH(pds_compute_shader_create_and_upload)(
   struct pvr_device *device,
   struct pvr_pds_compute_shader_program *program,
   struct pvr_pds_upload *const pds_upload_out);

#   define pvr_arch_pds_compute_shader_create_and_upload \
      PVR_PER_ARCH(pds_compute_shader_create_and_upload)

#endif /* PVR_PER_ARCH */

#endif /* PVR_DEVICE_H */
