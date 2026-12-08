/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): the shape of a 4x render, checked against the
 * render pass before any word is written (the words: pvr_g5p_msaa.c). What
 * the captures show is built; the rest is refused by name.
 */

#include <stdio.h>
#include <string.h>

#include "util/log.h"
#include "g5p_mrt_programs.h"
#include "pvr_g5p.h"
#include "vk_format.h"
#include "vk_log.h"

#include "pvr_cmd_buffer.h"
#include "pvr_g5p_msaa.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"


bool
PVR_PER_ARCH(g5p_msaa_build_plan)(const struct pvr_renderpass_hwsetup_render *hw_render,
                                  struct pvr_g5p_msaa_plan *plan)
{
   memset(plan, 0, sizeof(*plan));
   for (unsigned i = 0; i < PVR_G5P_MSAA_MAX_TARGETS; i++) {
      plan->color_att[i] = VK_ATTACHMENT_UNUSED;
      plan->store_idx[i] = -1;
      plan->resolve_idx[i] = -1;
   }
   if (hw_render->sample_count != 4 || !hw_render->eot_surface_count ||
       hw_render->eot_surface_count > G5P_MRT_MAX)
      return false;

   unsigned max_mrt = 0;
   for (unsigned i = 0; i < hw_render->eot_surface_count; i++) {
      const struct pvr_renderpass_hwsetup_eot_surface *s = &hw_render->eot_surfaces[i];
      const unsigned t = s->mrt_idx;
      if (t >= PVR_G5P_MSAA_MAX_TARGETS)
         return false;
      const uint32_t color_att = s->need_resolve ? s->src_attachment_idx : s->attachment_idx;
      if (color_att == VK_ATTACHMENT_UNUSED)
         return false;
      if (plan->color_att[t] != VK_ATTACHMENT_UNUSED && plan->color_att[t] != color_att)
         return false;
      plan->color_att[t] = color_att;
      if (s->need_resolve) {
         if (plan->resolve_idx[t] >= 0)
            return false;
         plan->resolve_idx[t] = (int8_t)i;
      } else {
         if (plan->store_idx[t] >= 0)
            return false;
         plan->store_idx[t] = (int8_t)i;
      }
      if (t + 1 > max_mrt)
         max_mrt = t + 1;
   }
   for (unsigned t = 0; t < max_mrt; t++) {
      if (plan->color_att[t] == VK_ATTACHMENT_UNUSED)
         return false;
   }
   plan->outputs = max_mrt;
   plan->emits = hw_render->eot_surface_count;
   return true;
}

unsigned
PVR_PER_ARCH(g5p_colour_outputs)(const struct pvr_renderpass_hwsetup_render *hw_render)
{
   if (hw_render->sample_count == 4 && hw_render->eot_surface_count) {
      struct pvr_g5p_msaa_plan plan;
      if (pvr_arch_g5p_msaa_build_plan(hw_render, &plan))
         return plan.outputs;
   }
   return hw_render->eot_surface_count;
}

/*
 * 4x multisampled pass: 1 to 4 colour targets of 4-byte non-integer samples,
 * each stored with its samples, resolved by the PBE into a one-sample target
 * (linear mip 0 or twiddled 2D single-layer, matching Apple's msaa4-resolve),
 * or both stored and resolved in one end of tile (AGXMetalA9
 * MTLStoreActionStoreAndMultisampleResolve: store slot t and resolve slot
 * 8 + t read the same draw buffer).
 */
VkResult
PVR_PER_ARCH(g5p_msaa_admit)(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_renderpass_hwsetup_render *hw_render)
{
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;

   if (hw_render->sample_count <= 1)
      return VK_SUCCESS;
   if (hw_render->sample_count != 4)
      return G5P_REFUSE(cmd_buffer, "%u samples (1 and 4 are built)", hw_render->sample_count);
   /* 4x depth/stencil-only (or no-store) pass: resolved into the 16x16 null
    * colour target in g5p_job_init(), matching the 1x null_target path. */
   if (!hw_render->eot_surface_count)
      return VK_SUCCESS;

   struct pvr_g5p_msaa_plan plan;
   if (!pvr_arch_g5p_msaa_build_plan(hw_render, &plan))
      return G5P_REFUSE(cmd_buffer, "4x with %u end-of-tile surfaces (1 to 4 colour targets, stored and/or PBE "
                        "resolved, at most 8 emits)", hw_render->eot_surface_count);

   for (unsigned t = 0; t < plan.outputs; t++) {
      if (plan.color_att[t] >= info->attachment_count || !info->attachments[plan.color_att[t]])
         return G5P_REFUSE(cmd_buffer, "4x colour target %u of %u has no image view", t, plan.outputs);
      const struct pvr_image_view *iview = info->attachments[plan.color_att[t]];
      const struct pvr_image *image = pvr_image_view_get_image(iview);
      if (image->vk.samples != VK_SAMPLE_COUNT_4_BIT || vk_format_get_blocksize(iview->vk.format) != 4 ||
          vk_format_is_int(iview->vk.format) || vk_format_is_compressed(iview->vk.format) ||
          vk_format_is_depth_or_stencil(iview->vk.format))
         return G5P_REFUSE(cmd_buffer, "a 4x colour target %s of %u samples (4-byte non-integer samples are built)",
                           vk_Format_to_str(iview->vk.format), image->vk.samples);
      if (iview->vk.base_mip_level || iview->vk.base_array_layer || iview->vk.layer_count != 1)
         return G5P_REFUSE(cmd_buffer, "a 4-sample view of level %u layer %u (%u layers)", iview->vk.base_mip_level,
                           iview->vk.base_array_layer, iview->vk.layer_count);
      if (plan.resolve_idx[t] >= 0) {
         const struct pvr_renderpass_hwsetup_eot_surface *resolve = &hw_render->eot_surfaces[plan.resolve_idx[t]];
         if (resolve->attachment_idx >= info->attachment_count || !info->attachments[resolve->attachment_idx])
            return G5P_REFUSE(cmd_buffer, "4x resolve target %u has no image view", t);
         const struct pvr_image_view *r = info->attachments[resolve->attachment_idx];
         const struct pvr_image *ri = pvr_image_view_get_image(r);
         if (resolve->resolve_type != PVR_RESOLVE_TYPE_PBE)
            return G5P_REFUSE(cmd_buffer, "a 4x resolve outside the PBE (transfer resolves are not built)");
         const bool twiddled_ok = ri->memlayout == PVR_MEMLAYOUT_TWIDDLED &&
                                  ri->vk.image_type == VK_IMAGE_TYPE_2D && r->vk.layer_count == 1;
         if (ri->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
             !((ri->memlayout == PVR_MEMLAYOUT_LINEAR && !r->vk.base_mip_level) || twiddled_ok) ||
             r->vk.format != iview->vk.format || r->vk.extent.width != iview->vk.extent.width ||
             r->vk.extent.height != iview->vk.extent.height)
            return G5P_REFUSE(cmd_buffer, "a resolve view that is not a %ux%u one-sample linear mip-0 or "
                              "twiddled 2D %s view", iview->vk.extent.width, iview->vk.extent.height,
                              vk_Format_to_str(iview->vk.format));
      }
   }
   return VK_SUCCESS;
}
