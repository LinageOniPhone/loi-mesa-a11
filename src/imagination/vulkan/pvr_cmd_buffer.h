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

#ifndef PVR_CMD_BUFFER_H
#define PVR_CMD_BUFFER_H

#include "vk_command_buffer.h"

#include "pvr_clear_fold.h"
#include "pvr_common.h"
#include "util/ralloc.h"
#include "pvr_framebuffer.h"
#include "pvr_geom_hazard.h"
#include "pvr_job_render.h"
#include "pvr_hw_pass.h"
#include "pvr_pass_log.h"
#include "pvr_types.h"

#include "util/perf/u_trace.h"

struct pvr_pds_upload;
struct pvr_private_compute_pipeline;
struct pvr_query_info;

struct pvr_vertex_binding {
   struct pvr_buffer *buffer;
   VkDeviceSize offset;
   VkDeviceSize size;
};

#define PVR_TRANSFER_MAX_SOURCES 10U
#define PVR_TRANSFER_MAX_CUSTOM_MAPPINGS 6U

/** A surface describes a source or destination for a transfer operation. */
struct pvr_transfer_cmd_surface {
   pvr_dev_addr_t dev_addr;

   /* Memory address for extra U/V planes. */
   pvr_dev_addr_t uv_address[2];

   /* Surface width in texels. */
   uint32_t width;

   /* Surface height in texels. */
   uint32_t height;

   uint32_t depth;

   /* G9P: from this surface's depth to its stencil (D32F_S8), 0 when unknown */
   uint64_t g9p_stencil_offset;

   /* Z position in a 3D tecture. 0.0f <= z_position <= depth. */
   float z_position;

   /* Stride in texels. */
   uint32_t stride;

   VkFormat vk_format;

   enum pvr_memlayout mem_layout;

   uint32_t sample_count;
   const struct pvr_image *g5p_image;
   VkImageAspectFlags g5p_aspect;
};

struct pvr_rect_mapping {
   VkRect2D src_rect;
   VkRect2D dst_rect;
   bool flip_x;
   bool flip_y;
};

struct pvr_transfer_cmd_source {
   struct pvr_transfer_cmd_surface surface;

   uint32_t mapping_count;
   struct pvr_rect_mapping mappings[PVR_TRANSFER_MAX_CUSTOM_MAPPINGS];

   /* In the case of a simple 1:1 copy, this setting does not affect the output
    * but will affect performance. Use clamp to edge when possible.
    */
   /* This is of type enum ROGUE_TEXSTATE_ADDRMODE. */
   int addr_mode;

   /* Source filtering method. */
   enum pvr_filter filter;

   /* MSAA resolve operation. */
   enum pvr_resolve_op resolve_op;
};

struct pvr_transfer_cmd {
   /* Node to link this cmd into the transfer_cmds list in
    * pvr_sub_cmd::transfer structure.
    */
   struct list_head link;

   uint32_t flags;

   uint32_t source_count;

   struct pvr_transfer_cmd_source sources[PVR_TRANSFER_MAX_SOURCES];

   union fi clear_color[4];

   struct pvr_transfer_cmd_surface dst;

   VkRect2D scissor;

   /* Pointer to cmd buffer this transfer cmd belongs to. This is mainly used
    * to link buffer objects allocated during job submission into
    * cmd_buffer::bo_list head.
    */
   struct pvr_cmd_buffer *cmd_buffer;
};

struct pvr_unbound_deferred_clear {
   union fi clear_color[4];
   VkOffset3D offset;
   VkExtent3D extent;
   uint32_t array_layer;
   VkImageAspectFlags aspect_mask;
   uint32_t attachment_index;
};

struct pvr_color_attachment_output_map {
   uint32_t index_color;
   uint32_t index_resolve;
};

struct pvr_dynamic_render_info {
   /* Inputs */
   struct pvr_render_pass_attachment *attachments;
   uint32_t attachment_count;

   /* Outputs */
   struct pvr_color_attachment_output_map *color_attachments;
   uint32_t color_attachment_count;

   struct usc_mrt_setup *mrt_setup;

   struct pvr_renderpass_hwsetup_render hw_render;
};

struct g9p_timestamp_write {
   VkQueryPool query_pool;
   uint32_t query;
   bool at_begin;
};

struct pvr_sub_cmd_gfx {
   /* PVR_DEBUG=pass_log (pvr_pass_log.h): its draws, and its serial once recorded (0: none) */
   struct pvr_pass_log_stats pass_log;
   uint32_t pass_log_serial;
   /* barrier precision (pvr_geom_hazard.h): what its geometry stage reads and its fragment job writes */
   struct pvr_geom_hazard geom_hz;
   /* a vk_meta blit's render pass: transfer work for barriers (pvr_arch_g5p_meta.c) */
   bool g5p_transfer;
   /* a render pass G5P refuses (pvr_arch_g5p_job_init(): a shape it cannot run yet, named on stderr):
    * not submitted, its draws lost, the command buffer valid (pvr_arch_queue.c) */
   bool g5p_refused;
   struct pvr_dynamic_render_info *dr_info;
   struct pvr_renderpass_hwsetup_render *hw_render;
   uint32_t attachment_count;

   const struct pvr_render_state *rstate;

   struct pvr_render_job job;

   struct pvr_suballoc_bo *depth_bias_bo;
   struct pvr_suballoc_bo *scissor_bo;

   /* Tracking how the loaded depth/stencil values are being used. */
   enum pvr_depth_stencil_usage depth_usage;
   enum pvr_depth_stencil_usage stencil_usage;

   /* Tracking whether the subcommand modifies depth/stencil. */
   bool modifies_depth;
   bool modifies_stencil;

   /* Store the render to a scratch buffer. */
   bool barrier_store;
   /* Load the render (stored with a `barrier_store`) as a background to the
    * current render.
    */
   bool barrier_load;

   const struct pvr_query_pool *query_pool;
   struct util_dynarray sec_query_indices;

   /* G9P: vertex bindings to copy when the job is submitted */
   struct util_dynarray g9p_realigns;
   /* G9P: clears of targets the fragment program writes to memory (struct g9p_fill) */
   struct util_dynarray g9p_fills;
   /* G9P: indirect draws' words to fill in when the job is submitted (struct g9p_indirect) */
   struct util_dynarray g9p_indirects;
   /* G9P: timestamp writes recorded inside a render pass (struct g9p_timestamp_write) */
   struct util_dynarray g9p_timestamps;
   /*
    * G9P multiview: where each draw that reads the view index names its vertex kick
    * (struct g9p_view_kick), and per view a copy of the control stream with those words
    * naming that view's kick and program (pvr_arch_g9p_build_view_streams()); its buffers
    */
   struct util_dynarray g9p_view_kicks;
   uint64_t g9p_view_stream[PVR_MAX_MULTIVIEW];
   struct util_dynarray g9p_view_bos;
   /*
    * G9P: a render of target groups (more colour words than a pixel holds): each
    * draw's state words per group (struct g9p_group_ppp), and per group past the first
    * a copy of the control stream naming them (pvr_arch_g9p_build_group_streams()), its
    * buffers in g9p_view_bos
    */
   struct util_dynarray g9p_group_ppps;
   uint64_t g9p_group_stream[4];

   /* Control stream builder object */
   struct pvr_csb control_stream;

   struct pvr_bo *multiview_ctrl_stream;
   uint32_t multiview_ctrl_stream_stride;

   /* Required iff pvr_sub_cmd_gfx_requires_split_submit() returns true. */
   struct pvr_bo *terminate_ctrl_stream;

   uint32_t hw_render_idx;

   uint32_t max_tiles_in_flight;

   bool empty_cmd;

   /* True if any fragment shader used in this sub command uses atomic
    * operations.
    */
   bool frag_uses_atomic_ops;

   bool disable_compute_overlap;

   /* True if any fragment shader used in this sub command has side
    * effects.
    */
   bool frag_has_side_effects;

   /* True if any vertex shader used in this sub command contains both
    * texture reads and texture writes.
    */
   bool vertex_uses_texture_rw;

   /* True if any fragment shader used in this sub command contains
    * both texture reads and texture writes.
    */
   bool frag_uses_texture_rw;

   bool has_query;

   /* True if this is a geometry-only kick (e.g., for XFB queries outside render
    * pass).
    */
   bool geom_only;

   bool wait_on_previous_transfer;

   bool has_depth_feedback;

   uint32_t view_mask;
   bool multiview_enabled;
   bool view_index_wanted;

   /* Recorded deferred RTA clears for secondary command buffers */
   struct util_dynarray unbound_deferred_clears;
};

struct pvr_sub_cmd_compute {
   /* G5P submit reuse: what its job signals (pvr_g5p_reuse.h) */
   struct pvr_winsys_stamp g5p_stamp;

   /* Control stream builder object. */
   struct pvr_csb control_stream;

   uint32_t num_shared_regs;

   /* True if any shader used in this sub command uses atomic
    * operations.
    */
   bool uses_atomic_ops;

   bool uses_barrier;

   bool pds_sw_barrier_requires_clearing;

   /* G9P: a query's reset, availability write or copy, which the CPU runs in
    * queue order (no compute shaders for them here)
    */
   struct pvr_query_info *g9p_query;
   /* PIPELOG assigns the first dispatch's trace ordinal to its subcommand. */
   uint32_t g9p_trace_id;
   uint32_t g9p_trace_dispatch_count;
   /* G9P_PIPELOG: distinct shader hashes dispatched, for a timed-out job */
   uint32_t g9p_trace_hashes[16];
   uint32_t g9p_trace_num_hashes;
   /* A kernel record was emitted since the last end of pass: the next one
    * starts with iOS's barrier task (pvr_arch_g5p_compute.c). */
   bool g5p_kernel_since_end;
   struct pvr_g5p_dispatch_log *g5p_log_first, *g5p_log_last;
   unsigned g5p_log_count;
   /*
    * G9P: indirect dispatches, their kernel records' group counts filled from
    * the arguments when the job is submitted (struct g9p_dispatch_indirect)
    */
   struct util_dynarray g9p_indirects;
};

/* An indirect dispatch's words to fill at submission (g9p_patch_indirect_dispatches()) */
struct g9p_dispatch_indirect {
   /* the kernel record's words 3-5: groups - 1 */
   uint32_t *groups;
   /* the kernel's PDS data: its USC program, the empty kernel for no groups */
   uint32_t *kick;
   uint32_t empty_kernel;
   /* VkDispatchIndirectCommand, CPU-mapped */
   const uint32_t *args;
   /* the arguments' buffer can be written by the GPU: wait for the jobs before */
   bool gpu_written;
};

struct pvr_sub_cmd_transfer {
   bool serialize_with_frag;

   /* Pointer to the actual transfer command list, allowing primary and
    * secondary sub-commands to share the same list.
    */
   struct list_head *transfer_cmds;

   /* List of pvr_transfer_cmd type structures. Do not access the list
    * directly, but always use the transfer_cmds pointer above.
    */
   struct list_head transfer_cmds_priv;
};

struct pvr_sub_cmd_event {
   enum pvr_event_type type;

   union {
      struct pvr_sub_cmd_event_set_reset {
         struct pvr_event *event;
         /* Stages to wait for until the event is set or reset. */
         uint32_t wait_for_stage_mask;
      } set_reset;

      struct pvr_sub_cmd_event_wait {
         uint32_t count;
         /* Events to wait for before resuming. */
         struct pvr_event **events;
         /* Stages to wait at. */
         uint32_t *wait_at_stage_masks;
      } wait;

      struct pvr_sub_cmd_event_barrier {
         /* Stages to wait for. */
         uint32_t wait_for_stage_mask;
         /* Stages to wait at. */
         uint32_t wait_at_stage_mask;
         /* An application barrier (vkCmdPipelineBarrier2) whose geometry
          * wait may be narrowed (pvr_geom_hazard.h): the stages the
          * barriers with a geometry destination wait for. Internal barriers
          * (split renders, stencil store/load, queries) leave it false and
          * keep their full wait.
          */
         bool geom_precise;
         uint32_t geom_wait_for_stage_mask;
      } barrier;
   };
};

struct pvr_sub_cmd {
   /* This links the subcommand in pvr_cmd_buffer:sub_cmds list. */
   struct list_head link;

   enum pvr_sub_cmd_type type;

   struct {
      /* True if the sub_cmd is owned by this command buffer. False if taken
       * from a secondary command buffer, in that case we are not supposed to
       * free any resources associated with the sub_cmd.
       */
      bool owned : 1;
      bool is_dynamic_render : 1;
      bool is_suspend : 1;
      bool is_resume : 1;
   };

   union {
      struct pvr_sub_cmd_gfx gfx;
      struct pvr_sub_cmd_compute compute;
      struct pvr_sub_cmd_transfer transfer;
      struct pvr_sub_cmd_event event;
   };
};

struct pvr_render_pass_info {
   const struct pvr_render_pass *pass;
   struct pvr_framebuffer *framebuffer;

   struct pvr_dynamic_render_info *dr_info;
   struct pvr_renderpass_hwsetup_render *hw_render;
   struct pvr_render_state *rstate;

   uint32_t attachment_count;
   struct pvr_image_view **attachments;

   uint32_t subpass_idx;
   uint32_t current_hw_subpass;
   uint32_t sample_count;

   VkRect2D render_area;

   uint32_t clear_value_count;
   VkClearValue *clear_values;

   VkPipelineBindPoint pipeline_bind_point;

   bool process_empty_tiles;
   bool enable_bg_tag;
   uint32_t isp_userpass;

   bool dynamic_render;
   bool suspend;
   bool resume;
   /* G9P: a stencil load op clear drawn (pvr_arch_g9p_gfx.c) */
   bool g9p_stencil_cleared;
};

struct pvr_ppp_state {
   uint32_t header;

   struct {
      /* TODO: Can we get rid of the "control" field? */
      struct ROGUE_TA_STATE_ISPCTL control_struct;
      uint32_t control;

      uint32_t front_a;
      uint32_t front_b;
      uint32_t back_a;
      uint32_t back_b;
   } isp;

   struct pvr_ppp_dbsc {
      uint16_t scissor_index;
      uint16_t depthbias_index;
   } depthbias_scissor_indices;

   struct {
      uint32_t pixel_shader_base;
      uint32_t texture_uniform_code_base;
      uint32_t size_info1;
      uint32_t size_info2;
      uint32_t varying_base;
      uint32_t texture_state_data_base;
      uint32_t uniform_state_data_base;
   } pds;

   struct {
      uint32_t word0;
      uint32_t word1;
   } region_clipping;

   struct {
      uint32_t a0;
      uint32_t m0;
      uint32_t a1;
      uint32_t m1;
      uint32_t a2;
      uint32_t m2;
   } viewports[PVR_MAX_VIEWPORTS];

   uint32_t viewport_count;

   uint32_t output_selects;

   uint32_t varying_word[2];

   uint32_t ppp_control;

   struct {
      uint32_t so0;
      uint32_t so1;
      uint32_t so2;
   } stream_out;
};

/* Represents a control stream related command that is deferred for execution in
 * a secondary command buffer.
 */
struct pvr_deferred_cs_command {
   enum pvr_deferred_cs_command_type type;
   union {
      struct {
         struct pvr_ppp_dbsc state;

         uint32_t *vdm_state;
      } dbsc;

      struct {
         struct pvr_ppp_dbsc state;

         struct pvr_suballoc_bo *ppp_cs_bo;
         uint32_t patch_offset;
      } dbsc2;
   };
};

struct pvr_cmd_buffer_draw_state {
   uint32_t base_instance;
   uint32_t base_vertex;
   bool draw_indirect;
   bool draw_indexed;
};

struct pvr_push_constants {
   uint8_t data[PVR_MAX_PUSH_CONSTANTS_SIZE];
   unsigned bytes_updated;
   pvr_dev_addr_t dev_addr;
   bool dirty;
};

struct pvr_xfb_binding {
   pvr_dev_addr_t buffer_addr;
   pvr_dev_addr_t buffer_limit;
   pvr_dev_addr_t counter_buffer_addr;
   pvr_dev_addr_t last_counter_buffer_addr;
   VkDeviceSize buffer_size;
};

struct pvr_program_info {
   uint32_t temp_size;
   struct pvr_pds_upload pds_program;
};

struct pvr_cmd_buffer_xfb_state {
   /* Whether transform feedback is currently active for the cmd_buffer. */
   bool is_active;

   struct pvr_xfb_binding bindings[PVR_XFB_MAX_BUFFERS];

   uint32_t counter_buffer_count;

   /* XFB programs */
   struct pvr_program_info pds_streamout_program;
   struct pvr_program_info pds_init_program;
   struct pvr_program_info pds_end_program;
   struct pvr_program_info pds_draw_program;
   struct pvr_program_info pds_query_begin_program;
   struct pvr_program_info pds_query_end_program;

   struct pvr_query_pool *pool;
};

struct pvr_cmd_buffer_state {
   /* PVR_DEBUG=pass_log: the previous render's first colour target (address) in this command buffer */
   uint64_t pass_log_prev_target;
   /* Pipeline binding. */
   const struct pvr_graphics_pipeline *gfx_pipeline;

   const struct pvr_compute_pipeline *compute_pipeline;

   struct pvr_render_pass_info render_pass_info;

   struct pvr_sub_cmd *current_sub_cmd;

   /*
    * G9P: a dynamic render ended but kept open (pvr_g9p_merge_*()): the next
    * one may continue it if it only loads the same attachments
    */
   struct {
      bool pending;
      bool has_resolve;
      uint32_t color_count;
      struct { const struct vk_image *image; uint32_t level, layer; } color[8], depth;
      VkRect2D area;
      uint32_t layers, view_mask;
      /* a global barrier held back while the render is open, replayed if it ends */
      bool barrier_held;
      VkPipelineStageFlags2 src_stages, dst_stages;
      VkAccessFlags2 src_access, dst_access;
      /*
       * Continued past a held barrier: the continuation's rendering and the
       * barrier, to split there if a draw samples an open attachment
       * (pvr_arch_g9p_merge_check_draw())
       */
      bool continued;
      VkRenderingInfo next;
      VkRenderingAttachmentInfo next_color[8], next_depth, next_stencil;
      VkMemoryBarrier2 next_barrier;
   } g9p_merge;

   struct pvr_ppp_state ppp_state;

   struct ROGUE_TA_STATE_HEADER emit_header;

   struct pvr_vertex_binding vertex_bindings[PVR_MAX_VERTEX_INPUT_BINDINGS];

   struct {
      struct pvr_buffer *buffer;
      VkDeviceSize offset;
      VkIndexType type;
   } index_buffer_binding;

   /* Array size of barriers_needed is based on number of sync pipeline
    * stages.
    */
   uint32_t barriers_needed[PVR_NUM_SYNC_PIPELINE_STAGES];

   struct pvr_descriptor_state gfx_desc_state;
   /* The push set of a meta operation, kept for the next one (g9p_meta_begin()) */
   struct pvr_push_descriptor_set *g9p_meta_push_set;
   struct pvr_descriptor_state compute_desc_state;

   struct pvr_push_constants push_consts[PVR_STAGE_ALLOCATION_COUNT];

   VkFormat depth_format;

   struct {
      bool compute_pipeline_binding : 1;
      bool compute_desc_dirty : 1;

      bool gfx_pipeline_binding : 1;
      bool gfx_desc_dirty : 1;

      bool vertex_bindings : 1;
      bool index_buffer_binding : 1;
      bool vertex_descriptors : 1;
      bool fragment_descriptors : 1;

      bool isp_userpass : 1;

      /* Some draw state needs to be tracked for changes between draw calls
       * i.e. if we get a draw with baseInstance=0, followed by a call with
       * baseInstance=1 that needs to cause us to select a different PDS
       * attrib program and update the BASE_INSTANCE PDS const. If only
       * baseInstance changes then we just have to update the data section.
       */
      bool draw_base_instance : 1;
      bool draw_variant : 1;

      bool vis_test;
   } dirty;

   struct pvr_cmd_buffer_draw_state draw_state;

   struct {
      uint32_t code_offset;
      const struct pvr_pds_info *info;
   } pds_shader;

   const struct pvr_query_pool *query_pool;
   struct pvr_cmd_buffer_xfb_state xfb_state;
   /* G9P's transform feedback events (pvr_arch_g9p_xfb.c) */
   struct pvr_g9p_xfb_cmd *g9p_xfb;

   /* Query pool pointers indexed by query type */
   const struct pvr_query_pool *query_pools[PVR_QUERY_POOL_INDEX_COUNT];
   uint32_t query_pool_indices[PVR_QUERY_POOL_INDEX_COUNT];
   bool vis_test_enabled;
   uint32_t vis_reg;

   struct util_dynarray query_indices;

   uint32_t max_shared_regs;

   /* Address of data segment for vertex attrib upload program. */
   uint32_t pds_vertex_attrib_offset;

   uint32_t pds_fragment_descriptor_data_offset;
   uint32_t pds_compute_descriptor_data_offset;

   /* G5P transform feedback (pvr_arch_g5p_xfb.c): bindings and events, NULL
    * until the command buffer uses any */
   struct pvr_g5p_xfb_cmd *g5p_xfb;
};

/* Do not change this. This is the format used for the depth_bias_array
 * elements uploaded to the device.
 */
struct pvr_depth_bias_state {
   /* Saved information from pCreateInfo. */
   float constant_factor;
   float slope_factor;
   float clamp;
};

/* Do not change this. This is the format used for the scissor_array
 * elements uploaded to the device.
 */
struct pvr_scissor_words {
   /* Contains a packed IPF_SCISSOR_WORD_0. */
   uint32_t w0;
   /* Contains a packed IPF_SCISSOR_WORD_1. */
   uint32_t w1;
};

struct pvr_cmd_buffer {
   struct vk_command_buffer vk;

   struct pvr_device *device;

   /* G9P_TIME: CPU time spent recording draws, and how many */
   uint64_t g9p_draw_ns;
   uint32_t g9p_draw_count;

   /* Buffer usage flags */
   VkCommandBufferUsageFlags usage_flags;

   /* Array of struct pvr_depth_bias_state. */
   struct util_dynarray depth_bias_array;

   /* Array of struct pvr_scissor_words. */
   struct util_dynarray scissor_array;
   struct pvr_scissor_words scissor_words;

   struct pvr_cmd_buffer_state state;

   /* List of struct pvr_deferred_cs_command control stream related commands to
    * execute in secondary command buffer.
    */
   struct util_dynarray deferred_csb_commands;
   /* List of struct pvr_transfer_cmd used to emulate RTA clears on non RTA
    * capable cores.
    */
   struct list_head deferred_clears;

   /* List of pvr_bo structs associated with this cmd buffer. */
   struct list_head bo_list;
   /* G5P: per-draw uploads (pvr_arch_cmd_buffer_upload_general(), data-only
    * pvr_arch_cmd_buffer_upload_pds()) are carved from blocks this command
    * buffer owns: one pvr_bo_suballoc() per block, not per upload.
    * [0] general heap, [1] PDS heap. A block is on bo_list; the views
    * handed out live in g5p_views and are never freed one by one. */
   struct {
      struct pvr_suballoc_bo *block;
      uint32_t used;
   } g5p_upload[2];
   /* G5P submit reuse: per queue, the stamp point after which this buffer's
    * last submission there has completed; 0: not submitted there since its
    * last reset (pvr_g5p_reuse.h) */
   uint64_t g5p_retire[PVR_MAX_QUEUES];
   struct linear_ctx *g5p_views;
   /* G9P: the upload blocks of this recording (not on bo_list), per heap as
    * g5p_upload[], and those kept from earlier recordings for the next ones:
    * a reset command buffer reuses them instead of allocating (and mapping)
    * new memory. Freed when the command buffer is destroyed.
    */
   struct list_head g9p_blocks[2];
   struct list_head g9p_spare_blocks[2];
   unsigned g9p_spare_count[2];

   struct list_head sub_cmds;

   /* Clear fold (pvr_clear_fold.h): struct pvr_clear_fold_ev in record order; untracked: an event could
    * not be recorded (out of memory), so the batch scan treats the whole buffer as a blocker */
   struct util_dynarray clear_fold;
   bool clear_fold_untracked;

   /* U-trace integration */
   struct u_trace trace;
};

VK_DEFINE_HANDLE_CASTS(pvr_cmd_buffer,
                       vk.base,
                       VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

/* This function is intended to be used when the error being set has been
 * returned from a function call, i.e. the error happened further down the
 * stack. `vk_command_buffer_set_error()` should be used at the point an error
 * occurs, i.e. VK_ERROR_* is being passed in.
 * This ensures we only ever get the error printed once.
 */
static inline VkResult
pvr_cmd_buffer_set_error_unwarned(struct pvr_cmd_buffer *cmd_buffer,
                                  VkResult error)
{
   assert(error != VK_SUCCESS);

   if (cmd_buffer->vk.record_result == VK_SUCCESS)
      cmd_buffer->vk.record_result = error;

   return error;
}

static inline bool pvr_sub_cmd_gfx_requires_split_submit(
   const struct pvr_sub_cmd_gfx *const sub_cmd)
{
   return sub_cmd->job.run_frag && sub_cmd->rstate->layers > 1;
}

VkResult
pvr_cmd_buffer_insert_mid_frag_barrier_event(struct pvr_cmd_buffer *cmd_buffer,
                                             uint32_t src_stage_mask,
                                             uint32_t dst_stage_mask);

#define PVR_CHECK_COMMAND_BUFFER_BUILDING_STATE(cmd_buffer)                  \
   do {                                                                      \
      struct pvr_cmd_buffer *const _cmd_buffer = (cmd_buffer);               \
      const VkResult _record_result =                                        \
         vk_command_buffer_get_record_result(&_cmd_buffer->vk);              \
                                                                             \
      if (_cmd_buffer->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING) { \
         vk_errorf(_cmd_buffer,                                              \
                   VK_ERROR_OUT_OF_DEVICE_MEMORY,                            \
                   "Command buffer is not in recording state");              \
         return;                                                             \
      } else if (_record_result < VK_SUCCESS) {                              \
         vk_errorf(_cmd_buffer,                                              \
                   _record_result,                                           \
                   "Skipping function as command buffer has "                \
                   "previous build error");                                  \
         return;                                                             \
      }                                                                      \
   } while (0)

static inline
struct pvr_descriptor_state *
pvr_get_descriptors_state(struct pvr_cmd_buffer *cmd_buffer,
                         VkPipelineBindPoint bind_point)
{
   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE)
      return &cmd_buffer->state.compute_desc_state;
   return &cmd_buffer->state.gfx_desc_state;
}

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(cmd_buffer_add_transfer_cmd)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_transfer_cmd *transfer_cmd);

#   define pvr_arch_cmd_buffer_add_transfer_cmd \
      PVR_PER_ARCH(cmd_buffer_add_transfer_cmd)

VkResult PVR_PER_ARCH(cmd_buffer_alloc_mem)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_winsys_heap *heap,
   uint64_t size,
   struct pvr_suballoc_bo **const pvr_bo_out);

#   define pvr_arch_cmd_buffer_alloc_mem PVR_PER_ARCH(cmd_buffer_alloc_mem)

VkResult PVR_PER_ARCH(cmd_buffer_upload_general)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const void *const data,
   const size_t size,
   struct pvr_suballoc_bo **const pvr_bo_out);

#   define pvr_arch_cmd_buffer_upload_general \
      PVR_PER_ARCH(cmd_buffer_upload_general)

VkResult PVR_PER_ARCH(cmd_buffer_upload_pds)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const uint32_t *data,
   uint32_t data_size_dwords,
   uint32_t data_alignment,
   const uint32_t *code,
   uint32_t code_size_dwords,
   uint32_t code_alignment,
   uint64_t min_alignment,
   struct pvr_pds_upload *const pds_upload_out);

#   define pvr_arch_cmd_buffer_upload_pds PVR_PER_ARCH(cmd_buffer_upload_pds)

VkResult
   PVR_PER_ARCH(cmd_buffer_start_sub_cmd)(struct pvr_cmd_buffer *cmd_buffer,
                                          enum pvr_sub_cmd_type type);

#   define pvr_arch_cmd_buffer_start_sub_cmd \
      PVR_PER_ARCH(cmd_buffer_start_sub_cmd)

VkResult
   PVR_PER_ARCH(cmd_buffer_end_sub_cmd)(struct pvr_cmd_buffer *cmd_buffer);

#   define pvr_arch_cmd_buffer_end_sub_cmd PVR_PER_ARCH(cmd_buffer_end_sub_cmd)

void PVR_PER_ARCH(g9p_merge_flush)(struct pvr_cmd_buffer *cmd_buffer);
struct pvr_g9p_graphics_state;
void PVR_PER_ARCH(g9p_merge_check_draw)(struct pvr_cmd_buffer *cmd_buffer,
                                        const struct pvr_g9p_graphics_state *state);

#   define pvr_arch_g9p_merge_check_draw PVR_PER_ARCH(g9p_merge_check_draw)

#   define pvr_arch_g9p_merge_flush PVR_PER_ARCH(g9p_merge_flush)

void PVR_PER_ARCH(compute_generate_fence)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   bool deallocate_shareds);

#   define pvr_arch_compute_generate_fence PVR_PER_ARCH(compute_generate_fence)

void PVR_PER_ARCH(compute_update_shared_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline);

#   define pvr_arch_compute_update_shared_private \
      PVR_PER_ARCH(compute_update_shared_private)

void PVR_PER_ARCH(compute_update_kernel_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS]);

#   define pvr_arch_compute_update_kernel_private \
      PVR_PER_ARCH(compute_update_kernel_private)

VkResult
   PVR_PER_ARCH(add_query_program)(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_query_info *query_info);

#   define pvr_arch_add_query_program PVR_PER_ARCH(add_query_program)

void PVR_PER_ARCH(reset_graphics_dirty_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   bool start_geom);

#   define pvr_arch_reset_graphics_dirty_state \
      PVR_PER_ARCH(reset_graphics_dirty_state)

void PVR_PER_ARCH(calculate_vertex_cam_size)(
   const struct pvr_device_info *dev_info,
   const uint32_t vs_output_size,
   const bool raster_enable,
   uint32_t *const cam_size_out,
   uint32_t *const vs_max_instances_out);

#   define pvr_arch_cmd_buffer_end_sub_cmd PVR_PER_ARCH(cmd_buffer_end_sub_cmd)

void PVR_PER_ARCH(compute_generate_fence)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   bool deallocate_shareds);

#   define pvr_arch_compute_generate_fence PVR_PER_ARCH(compute_generate_fence)

void PVR_PER_ARCH(compute_update_shared_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline);

#   define pvr_arch_compute_update_shared_private \
      PVR_PER_ARCH(compute_update_shared_private)

void PVR_PER_ARCH(compute_update_kernel_private)(
   struct pvr_cmd_buffer *cmd_buffer,
   struct pvr_sub_cmd_compute *const sub_cmd,
   struct pvr_private_compute_pipeline *pipeline,
   const uint32_t global_workgroup_size[static const PVR_WORKGROUP_DIMENSIONS]);

#   define pvr_arch_compute_update_kernel_private \
      PVR_PER_ARCH(compute_update_kernel_private)

VkResult
   PVR_PER_ARCH(add_query_program)(struct pvr_cmd_buffer *cmd_buffer,
                                   const struct pvr_query_info *query_info);

#   define pvr_arch_add_query_program PVR_PER_ARCH(add_query_program)

void PVR_PER_ARCH(reset_graphics_dirty_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   bool start_geom);

#   define pvr_arch_reset_graphics_dirty_state \
      PVR_PER_ARCH(reset_graphics_dirty_state)

void PVR_PER_ARCH(calculate_vertex_cam_size)(
   const struct pvr_device_info *dev_info,
   const uint32_t vs_output_size,
   const bool raster_enable,
   uint32_t *const cam_size_out,
   uint32_t *const vs_max_instances_out);

#   define pvr_arch_calculate_vertex_cam_size \
      PVR_PER_ARCH(calculate_vertex_cam_size)

const struct pvr_renderpass_hwsetup_subpass *
   PVR_PER_ARCH(get_hw_subpass)(const struct pvr_render_pass *pass,
                                const uint32_t subpass);

#   define pvr_arch_get_hw_subpass PVR_PER_ARCH(get_hw_subpass)

struct pvr_renderpass_hwsetup_render *PVR_PER_ARCH(pass_info_get_hw_render)(
   const struct pvr_render_pass_info *render_pass_info,
   uint32_t idx);

#   define pvr_arch_pass_info_get_hw_render \
      PVR_PER_ARCH(pass_info_get_hw_render)

void PVR_PER_ARCH(set_xfb_main_program_ppp_state)(
   struct pvr_cmd_buffer *cmd_buffer);

#   define pvr_arch_set_xfb_main_program_ppp_state \
      PVR_PER_ARCH(set_xfb_main_program_ppp_state)

VkResult PVR_PER_ARCH(emit_xfb_sync_state)(
   struct pvr_cmd_buffer *const cmd_buffer,
   const struct pvr_program_info *pds_program_info);

#   define pvr_arch_emit_xfb_sync_state PVR_PER_ARCH(emit_xfb_sync_state)

#endif /* PVR_PER_ARCH */

#endif /* PVR_CMD_BUFFER_H */
