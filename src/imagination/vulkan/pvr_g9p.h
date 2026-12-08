/* SPDX-License-Identifier: MIT */
/*
 * Apple Rogue-derived GPUs (G9P, has_apple_g9p): compute pipelines,
 * dispatches and the end of a compute pass (pvr_arch_g9p.c); graphics
 * pipelines, draws and render jobs (pvr_arch_g9p_gfx.c).
 */
#ifndef PVR_G9P_H
#define PVR_G9P_H

#include <stdbool.h>
#include <stdint.h>

#include <vulkan/vulkan_core.h>

#include "pvr_limits.h"
#include "pvr_macros.h"
#include "util/log.h"
#include "vk_log.h"

struct pvr_buffer;
struct pvr_cmd_buffer;
struct pvr_compute_pipeline;
struct pvr_device;
struct pvr_graphics_pipeline;
struct pvr_render_job;
struct pvr_renderpass_hwsetup_render;
struct pvr_sub_cmd_compute;
/* A vertex binding copied to a dword-aligned stride when its job is submitted (pvr_arch_g9p_gfx.c; G5P's draws
 * queue them too, pvr_arch_g5p_gfx.c): src's count elements of stride bytes to dst at new_stride */
struct g9p_realign {
   const uint8_t *src;
   uint8_t *dst;
   uint64_t size, count;
   uint32_t stride, new_stride;
   bool gpu_written; /* the source may be written by an earlier GPU job, known when the draw was recorded */
   /* the source's buffer: its g9p_gpu_written is read again at submission (g9p_realign_needs_wait()), as a
    * GPU writer recorded after the draw may be submitted before it. A command buffer is only submitted while
    * every buffer it uses is alive (destroying one makes it invalid), so the pointer is valid there. */
   const struct pvr_buffer *buffer;
   uint64_t dst_addr; /* the copy's device address (G5P reuses a copy across the sub-command's draws) */
   uint32_t extra;    /* G5P: zero bytes after the copy's last element, for its fetches' overread */
};

struct pvr_sub_cmd_gfx;
struct vk_graphics_pipeline_state;

/*
 * The parameter buffer of a render (its local free list, bytes): the Apple
 * firmware does not grow it (pvr_arch_render_target_dataset_create()), and a
 * geometry job that runs out of pages hangs. At 32 MiB comet-night-7 hung a
 * geometry job in 2 of 4 runs after ~30 s of play; at 64 MiB 0 of 3 (and 0 of 3
 * at 128 MiB), with >500 MiB of RAM still available.
 */
#define G9P_FREE_LIST_SIZE (64U * 1024U * 1024U)

/* One draw: vertices (or indices) from @offset (vertexOffset when indexed) */
struct pvr_g9p_draw {
   bool indexed;
   uint64_t index_addr;
   unsigned index_size;
   uint32_t count, instances, offset;
   /* an indirect draw: its arguments (CPU), from @indirect_buffer; the index buffer's end */
   const uint8_t *indirect;
   struct pvr_buffer *indirect_buffer;
   uint64_t index_end;
};

/*
 * An indirect draw's INDEX_LIST, filled from its arguments when its job is
 * submitted (pvr_arch_g9p_gfx.c): the A10's VDM is given the counts in its
 * words
 */
struct g9p_indirect {
   uint32_t *words;          /* INDEX_LIST's first word */
   uint32_t *first_instance; /* the vertex shader's G9P_DRAW_PARAMS slot, or NULL */
   const uint8_t *args;
   struct pvr_buffer *buffer; /* where the arguments are, if the GPU may write them */
   uint64_t index_addr, index_end;
   unsigned index_size;
   bool indexed;
};

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(g9p_clear_attachments)(struct pvr_cmd_buffer *cmd_buffer,
                                             uint32_t attachment_count,
                                             const VkClearAttachment *attachments,
                                             uint32_t rect_count, const VkClearRect *rects);

VkResult PVR_PER_ARCH(g9p_device_init)(struct pvr_device *device);

/* The ZLS scratch plane's device address (pvr_arch_g9p.c), 0 if none */
#define G9P_ZLS_SCRATCH_SIZE (16384u * 32u * 5u)
uint64_t PVR_PER_ARCH(g9p_zls_scratch)(struct pvr_device *device);

/*
 * The end of the scratch plane: a slot per colour target, for a level the end
 * of tile can't store to (g9p_job_init()). The levels past a chain's first
 * level under 64 bytes, each under 64 bytes (four samples: 256).
 */
#define G9P_COLOUR_SCRATCH_SLOT 256u
static inline uint64_t
g9p_colour_scratch_slot(uint64_t scratch, unsigned t)
{
   return scratch + G9P_ZLS_SCRATCH_SIZE - G9P_COLOUR_SCRATCH_SLOT * (t + 1);
}

/* The CPU address of a device address in a bound buffer or image, or NULL */
uint8_t *PVR_PER_ARCH(g9p_cpu_addr)(struct pvr_device *device, uint64_t addr);
struct pvr_sub_cmd_gfx;
void PVR_PER_ARCH(g9p_run_fills)(struct pvr_device *device, struct pvr_sub_cmd_gfx *sub_cmd);
void PVR_PER_ARCH(g9p_device_finish)(struct pvr_device *device);

/* Fill a render's indirect draws from their arguments; before its job is submitted */
void PVR_PER_ARCH(g9p_patch_indirect_draws)(struct pvr_sub_cmd_gfx *sub_cmd);
bool PVR_PER_ARCH(g9p_indirect_needs_wait)(const struct pvr_sub_cmd_gfx *sub_cmd);

/* Copy a render's unaligned vertex bindings; before its job is submitted */
void PVR_PER_ARCH(g9p_realign_vertex_bindings)(struct pvr_sub_cmd_gfx *sub_cmd);
bool PVR_PER_ARCH(g9p_realign_needs_wait)(const struct pvr_sub_cmd_gfx *sub_cmd);

VkResult PVR_PER_ARCH(g9p_compute_pipeline_compile)(
   struct pvr_device *device,
   const VkComputePipelineCreateInfo *create_info,
   struct pvr_compute_pipeline *pipeline);

/* Whether a pipeline's shaders bound their buffer accesses (VK_EXT_pipeline_robustness) */
bool PVR_PER_ARCH(g9p_buffers_robust)(const struct pvr_device *device, const void *pipeline_pnext,
                                      const void *stage_pnext);

VkResult PVR_PER_ARCH(g9p_cmd_dispatch)(struct pvr_cmd_buffer *cmd_buffer,
                                        struct pvr_sub_cmd_compute *sub_cmd,
                                        const uint32_t group_count[static 3],
                                        uint64_t indirect);
/* The group counts of a compute job's indirect dispatches, from their arguments */
void PVR_PER_ARCH(g9p_patch_indirect_dispatches)(struct pvr_sub_cmd_compute *sub_cmd);
bool PVR_PER_ARCH(g9p_dispatch_indirect_needs_wait)(const struct pvr_sub_cmd_compute *sub_cmd);

void PVR_PER_ARCH(g9p_end_pass)(struct pvr_cmd_buffer *cmd_buffer,
                                struct pvr_sub_cmd_compute *sub_cmd);

VkResult PVR_PER_ARCH(g9p_gfx_device_init)(struct pvr_device *device);
void PVR_PER_ARCH(g9p_gfx_device_finish)(struct pvr_device *device);

VkResult PVR_PER_ARCH(g9p_graphics_pipeline_compile)(
   struct pvr_device *device,
   const VkGraphicsPipelineCreateInfo *create_info,
   struct pvr_graphics_pipeline *pipeline,
   const struct vk_graphics_pipeline_state *vk_state);
void PVR_PER_ARCH(g9p_graphics_pipeline_destroy)(struct pvr_graphics_pipeline *pipeline);

VkResult PVR_PER_ARCH(g9p_cmd_draw)(struct pvr_cmd_buffer *cmd_buffer,
                                    const struct pvr_g9p_draw *draw);

struct pvr_sub_cmd_gfx;

VkResult PVR_PER_ARCH(g9p_job_init)(struct pvr_cmd_buffer *cmd_buffer,
                                    const struct pvr_renderpass_hwsetup_render *hw_render,
                                    struct pvr_render_job *job);

/* A draw's vertex kick words (data, code) in the control stream, and each view's kick (multiview) */
struct g9p_view_kick {
   struct pvr_bo *bo;
   uint32_t dword, code_dword;
   uint32_t data_offset[PVR_MAX_MULTIVIEW], code_offset[PVR_MAX_MULTIVIEW];
};

struct pvr_sub_cmd_gfx;
VkResult PVR_PER_ARCH(g9p_build_view_streams)(struct pvr_cmd_buffer *cmd_buffer,
                                              struct pvr_sub_cmd_gfx *sub_cmd);

/*
 * A draw in a render of target groups: where its state-word pointers are in the
 * control stream (each PPP_STATE's address word), and per group its state words
 */
#define G9P_DRAW_PPP_BLOCKS 12
struct g9p_group_ppp {
   struct pvr_bo *bo;
   unsigned n;
   uint32_t dword[G9P_DRAW_PPP_BLOCKS], offset[G9P_DRAW_PPP_BLOCKS], words[G9P_DRAW_PPP_BLOCKS];
   uint64_t addr[4];
};

VkResult PVR_PER_ARCH(g9p_build_group_streams)(struct pvr_cmd_buffer *cmd_buffer,
                                               struct pvr_sub_cmd_gfx *sub_cmd);

/* The job streams with the Apple register block; return their length */
uint32_t PVR_PER_ARCH(g9p_geom_stream)(const struct pvr_device *device,
                                       const struct pvr_render_job *job, uint8_t *buf,
                                       uint32_t size);
uint32_t PVR_PER_ARCH(g9p_frag_stream)(const struct pvr_device *device,
                                       const struct pvr_render_job *job, uint8_t *buf,
                                       uint32_t size);

/* Transform feedback (pvr_arch_g9p_xfb.c) */
struct g9p_xfb_layout;
struct pvr_query_pool;
struct pvr_queue;
struct pvr_sub_cmd_gfx;
void PVR_PER_ARCH(g9p_xfb_bind)(struct pvr_cmd_buffer *cmd_buffer, uint32_t first, uint32_t count,
                                const VkBuffer *buffers, const VkDeviceSize *offsets,
                                const VkDeviceSize *sizes);
void PVR_PER_ARCH(g9p_xfb_begin)(struct pvr_cmd_buffer *cmd_buffer, uint32_t first, uint32_t count,
                                 const VkBuffer *counters, const VkDeviceSize *offsets);
void PVR_PER_ARCH(g9p_xfb_end)(struct pvr_cmd_buffer *cmd_buffer, uint32_t first, uint32_t count,
                               const VkBuffer *counters, const VkDeviceSize *offsets);
bool PVR_PER_ARCH(g9p_xfb_capturing)(const struct pvr_cmd_buffer *cmd_buffer);
VkResult PVR_PER_ARCH(g9p_xfb_draw_check)(struct pvr_cmd_buffer *cmd_buffer,
                                          VkPrimitiveTopology topology);
VkResult PVR_PER_ARCH(g9p_xfb_draw)(struct pvr_cmd_buffer *cmd_buffer,
                                    const struct g9p_xfb_layout *layout, uint8_t *block,
                                    uint32_t vertices, uint32_t instances, uint32_t first,
                                    VkPrimitiveTopology topology);
void PVR_PER_ARCH(g9p_xfb_query_begin)(struct pvr_cmd_buffer *cmd_buffer,
                                       const struct pvr_query_pool *pool, uint32_t query,
                                       uint32_t index);
void PVR_PER_ARCH(g9p_xfb_query_end)(struct pvr_cmd_buffer *cmd_buffer,
                                     const struct pvr_query_pool *pool, uint32_t query);
void PVR_PER_ARCH(g9p_xfb_query_reset)(struct pvr_cmd_buffer *cmd_buffer,
                                       const struct pvr_query_pool *pool, uint32_t first,
                                       uint32_t count);
void PVR_PER_ARCH(g9p_xfb_query_copy)(struct pvr_cmd_buffer *cmd_buffer,
                                      const struct pvr_query_pool *pool, uint32_t first,
                                      uint32_t count, VkBuffer dst, VkDeviceSize offset,
                                      VkDeviceSize stride, VkQueryResultFlags flags);
VkResult PVR_PER_ARCH(g9p_xfb_before_job)(struct pvr_device *device,
                                          struct pvr_cmd_buffer *cmd_buffer,
                                          const struct pvr_sub_cmd_gfx *sub_cmd);
VkResult PVR_PER_ARCH(g9p_xfb_after_job)(struct pvr_device *device, struct pvr_queue *queue,
                                         struct pvr_cmd_buffer *cmd_buffer,
                                         const struct pvr_sub_cmd_gfx *sub_cmd);
VkResult PVR_PER_ARCH(g9p_xfb_end_cmd_buffer)(struct pvr_device *device,
                                              struct pvr_cmd_buffer *cmd_buffer);
void PVR_PER_ARCH(g9p_xfb_free)(struct pvr_cmd_buffer *cmd_buffer);

struct pvr_image_view;
void PVR_PER_ARCH(g9p_pack_image_view)(const struct pvr_image_view *iview, uint64_t words[2]);
struct g9p_storage_image;
void PVR_PER_ARCH(g9p_storage_image_record)(const struct pvr_image_view *iview,
                                            struct g9p_storage_image *rec);
void PVR_PER_ARCH(g9p_pack_image_view_plane)(const struct pvr_image_view *iview, unsigned p,
                                             uint64_t words[2]);
uint64_t PVR_PER_ARCH(g9p_pack_sampler)(const VkSamplerCreateInfo *info);
struct pvr_descriptor_state;
void PVR_PER_ARCH(g9p_texture_words)(const struct pvr_descriptor_state *desc, unsigned set_idx,
                                     unsigned binding, unsigned index, int sampler_set,
                                     int sampler_binding, unsigned sampler_index,
                                     uint32_t state[4], uint32_t sampler[2]);

struct pvr_sub_cmd_transfer;
struct vk_sync;
VkResult PVR_PER_ARCH(g9p_transfer_submit)(struct pvr_device *device,
                                           struct pvr_sub_cmd_transfer *sub_cmd,
                                           struct vk_sync *wait_sync,
                                           struct vk_sync *signal_sync);

VkResult PVR_PER_ARCH(g9p_meta_init)(struct pvr_device *device);
void PVR_PER_ARCH(g9p_meta_finish)(struct pvr_device *device);
struct pvr_cmd_buffer;
struct pvr_image;
bool PVR_PER_ARCH(g9p_meta_blit)(struct pvr_cmd_buffer *cmd_buffer, const VkBlitImageInfo2 *info);
bool PVR_PER_ARCH(g9p_meta_copy)(struct pvr_cmd_buffer *cmd_buffer, const VkCopyImageInfo2 *info);
bool PVR_PER_ARCH(g9p_meta_clear_color)(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *image,
                                        VkImageLayout layout, const VkClearColorValue *color,
                                        uint32_t range_count, const VkImageSubresourceRange *ranges);
bool PVR_PER_ARCH(g9p_meta_upload)(struct pvr_cmd_buffer *cmd_buffer, const VkCopyBufferToImageInfo2 *info);
bool PVR_PER_ARCH(g9p_meta_resolve)(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *src,
                                    VkFormat src_format, VkImageLayout src_layout,
                                    struct pvr_image *dst, VkFormat dst_format,
                                    VkImageLayout dst_layout, const VkImageResolve2 *region,
                                    bool check_only);

#   define pvr_arch_g9p_transfer_submit PVR_PER_ARCH(g9p_transfer_submit)
#   define pvr_arch_g9p_meta_init PVR_PER_ARCH(g9p_meta_init)
#   define pvr_arch_g9p_meta_finish PVR_PER_ARCH(g9p_meta_finish)
#   define pvr_arch_g9p_meta_blit PVR_PER_ARCH(g9p_meta_blit)
#   define pvr_arch_g9p_meta_copy PVR_PER_ARCH(g9p_meta_copy)
#   define pvr_arch_g9p_meta_clear_color PVR_PER_ARCH(g9p_meta_clear_color)
#   define pvr_arch_g9p_meta_upload PVR_PER_ARCH(g9p_meta_upload)
#   define pvr_arch_g9p_meta_resolve PVR_PER_ARCH(g9p_meta_resolve)
#   define pvr_arch_g9p_pack_image_view PVR_PER_ARCH(g9p_pack_image_view)
#   define pvr_arch_g9p_pack_image_view_plane PVR_PER_ARCH(g9p_pack_image_view_plane)
#   define pvr_arch_g9p_pack_sampler PVR_PER_ARCH(g9p_pack_sampler)
#   define pvr_arch_g9p_gfx_device_init PVR_PER_ARCH(g9p_gfx_device_init)
#   define pvr_arch_g9p_gfx_device_finish PVR_PER_ARCH(g9p_gfx_device_finish)
#   define pvr_arch_g9p_graphics_pipeline_compile \
      PVR_PER_ARCH(g9p_graphics_pipeline_compile)
#   define pvr_arch_g9p_graphics_pipeline_destroy \
      PVR_PER_ARCH(g9p_graphics_pipeline_destroy)
#   define pvr_arch_g9p_cmd_draw PVR_PER_ARCH(g9p_cmd_draw)
#   define pvr_arch_g9p_job_init PVR_PER_ARCH(g9p_job_init)
#   define pvr_arch_g9p_build_view_streams PVR_PER_ARCH(g9p_build_view_streams)
#   define pvr_arch_g9p_build_group_streams PVR_PER_ARCH(g9p_build_group_streams)
#   define pvr_arch_g9p_geom_stream PVR_PER_ARCH(g9p_geom_stream)
#   define pvr_arch_g9p_frag_stream PVR_PER_ARCH(g9p_frag_stream)
#   define pvr_arch_g9p_device_init PVR_PER_ARCH(g9p_device_init)
#   define pvr_arch_g9p_device_finish PVR_PER_ARCH(g9p_device_finish)
#   define pvr_arch_g9p_compute_pipeline_compile \
      PVR_PER_ARCH(g9p_compute_pipeline_compile)
#   define pvr_arch_g9p_cmd_dispatch PVR_PER_ARCH(g9p_cmd_dispatch)
#   define pvr_arch_g9p_patch_indirect_dispatches PVR_PER_ARCH(g9p_patch_indirect_dispatches)
#   define pvr_arch_g9p_dispatch_indirect_needs_wait PVR_PER_ARCH(g9p_dispatch_indirect_needs_wait)
#   define pvr_arch_g9p_end_pass PVR_PER_ARCH(g9p_end_pass)

#endif /* PVR_PER_ARCH */

/*
 * Something a command buffer asks for that G9P does not do yet: said on stderr too, where
 * vk_errorf() is quiet outside debug builds (an application sees only the failed
 * vkEndCommandBuffer)
 */
#define g9p_feature_error(obj, ...)                                                      \
   (mesa_loge(__VA_ARGS__), vk_errorf((obj), VK_ERROR_FEATURE_NOT_PRESENT, __VA_ARGS__))

#endif /* PVR_G9P_H */
