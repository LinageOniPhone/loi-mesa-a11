/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): the rules for several colour targets (pvr_g5p_mrt.h).
 *
 * Ported from our A9 driver (pipeline creation, the pass and the draw of a
 * 2- or 4-target render), which ran these shapes on the device: Apple's own
 * pass for 2 and 4 targets, whose programs and words pvr_arch_g5p.c builds
 * for every target count. Anything outside that shape is refused by name
 * rather than guessed.
 */

#include <inttypes.h>
#include <stdio.h>

#include "util/log.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_log.h"

#include "g5p_mrt_out.h"
#include "pco_g5p_general.h"
#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_g5p.h"
#include "pvr_g5p_formats.h"
#include "pvr_g5p_mrt.h"
#include "pvr_g5p_msaa.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_pass.h"
#include "pvr_g5p_shader_dump.h"


/* Colour formats rendered by the two-word packed-f16 fragment output (four
 * f16 halves in o(2t)..o(2t+1), packed per target by its own PBE state).
 * Apple's A9 compiler uses this uniform two-word per-target layout for BGRA8,
 * RGBA8, sRGB, RGB10A2, RGBA16F, R8, RG8, R16F, RG16F and RG11B10F
 * (gles3-tex.md §1.2; gles3-continued107.md §0.3 mixed-format MRT witness). */
static bool
g5p_mrt_f16_format_ok(VkFormat format)
{
   uint32_t key;
   bool srgb;

   return format != VK_FORMAT_R32_SFLOAT &&
          pvr_g5p_format_pbe(format, &key, &srgb) &&
          !pvr_g5p_raw32_kind(format) &&
          !vk_format_is_int(format);
}

/* Two 32-bit integer targets of one format (dEQP's ShaderExecutor: a mat2xN
 * output's columns, modf's two results): the raw32 output's four words each,
 * eight in one emitpix, the width of Apple's 4-target pass; each target's PBE
 * reads its four words from output half 8t (pvr_arch_g5p.c). Both halves are
 * device-proven apart (raw32 from half 0, 8-bit RGBA from half 8), and the
 * pair ran on the device too (docs/gpu/DEVICE-READY-int-mrt.md): rendered by
 * default. 0: not such a pair, 1: a pair. */
static int
g5p_mrt_raw32_pair(unsigned n, VkFormat f0, VkFormat ft)
{
   return n == 2 && pvr_g5p_raw32_kind(f0) && ft == f0;
}

/* Four 32-bit integer targets: 16 output words, twice what one emitpix carries */
#define G5P_MRT_RAW32_WIDE "32-bit integer targets take four output words each and one emitpix carries at most eight " \
                           "(two targets)"

#define G5P_MRT_RAW32_PROBE "two 32-bit integer targets are not rendered (not yet run on " \
                            "the device)"

VkResult
PVR_PER_ARCH(g5p_mrt_pipeline_check)(struct pvr_device *device, unsigned n, const VkFormat *formats)
{
   struct g5p_mrt_out_plan plan;

   if (n <= 1)
      return VK_SUCCESS;
   /* 1, 2 or 4: the counts with Apple's pass and a kernel pixel output width; 3 runs as Apple's 4-target pass
    * whose fourth target stores to the null target (pvr_arch_g5p.c, pvr_g5p_nir.c) */
   enum g5p_mrt_refusal r = g5p_mrt_out_plan_make(n == 3 ? 4 : n, &plan);
   if (r != G5P_MRT_OK)
      return G5P_REFUSE(device, "%u colour attachments: %s", n, g5p_mrt_refusal_str(r));
   for (unsigned i = 0; i < n; i++) {
      const int pair = g5p_mrt_raw32_pair(n, formats[0], formats[i]);
      if (pair < 0)
         return G5P_REFUSE(device, "colour attachment %u of %u is %s: %s", i, n, vk_Format_to_str(formats[i]),
                               G5P_MRT_RAW32_PROBE);
      if (pair)
         continue;
      if (n > 2 && pvr_g5p_raw32_kind(formats[i]))
         return G5P_REFUSE(device, "%u colour attachments of %s: %s", n, vk_Format_to_str(formats[i]),
                               G5P_MRT_RAW32_WIDE);
      if (n > 4) {
         /* 5..8 compact UNORM8 targets: shader packs one homogeneous byte order */
         if (!pvr_g5p_mrt_format_ok(formats[i]) || formats[i] != formats[0])
            return G5P_REFUSE(device, "colour attachment %u of %u is %s, attachment 0 %s: %s", i, n,
                              vk_Format_to_str(formats[i]), vk_Format_to_str(formats[0]),
                              g5p_mrt_refusal_str(G5P_MRT_MIXED_FORMATS));
      } else if (!g5p_mrt_f16_format_ok(formats[i])) {
         return G5P_REFUSE(device, "colour attachment %u of %u is %s: not a two-word f16 MRT format", i, n,
                           vk_Format_to_str(formats[i]));
      }
   }
   return VK_SUCCESS;
}

static uint64_t
g5p_mrt_target_va(const struct pvr_image_view *iview, uint64_t *bytes)
{
   const struct pvr_image *image = pvr_image_view_get_image(iview);
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   const struct pvr_mip_level *level = &plane->mip_levels[iview->vk.base_mip_level];

   if (image->vk.samples == VK_SAMPLE_COUNT_4_BIT)
      *bytes = pvr_g5p_msaa_layout(iview->vk.extent.width, iview->vk.extent.height,
                                   vk_format_get_blocksize(iview->vk.format));
   else if (image->memlayout != PVR_MEMLAYOUT_LINEAR)
      *bytes = level->size;
   else
      *bytes = (uint64_t)level->pitch * iview->vk.extent.height;
   return pvr_image_addr(image).addr + plane->offset + level->offset + iview->vk.base_array_layer * plane->layer_size;
}

VkResult
PVR_PER_ARCH(g5p_mrt_pass_check)(struct pvr_cmd_buffer *cmd_buffer,
                                 const struct pvr_renderpass_hwsetup_render *hw_render)
{
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const bool ms4 = hw_render->sample_count == 4;
   struct pvr_g5p_msaa_plan ms_plan;
   unsigned n = hw_render->eot_surface_count;
   const struct pvr_image_view *iview[G5P_MRT_MAX_TARGETS];
   uint64_t va[G5P_MRT_MAX_TARGETS], bytes[G5P_MRT_MAX_TARGETS];
   unsigned va_count = 0;

   if (ms4) {
      /* Defer malformed 4x surface shapes to pvr_arch_g5p_msaa_admit(). */
      if (!pvr_arch_g5p_msaa_build_plan(hw_render, &ms_plan))
         return VK_SUCCESS;
      n = ms_plan.outputs;
   }

   if (n <= 1)
      return VK_SUCCESS;
   /* three: Apple's 4-target pass with a padding fourth target (pvr_arch_g5p.c) */
   if (n > G5P_MRT_MAX_TARGETS)
      return G5P_REFUSE(cmd_buffer, "%u colour targets: %s", n, g5p_mrt_refusal_str(G5P_MRT_TOO_MANY_TARGETS));

   for (unsigned t = 0; t < n; t++) {
      const uint32_t idx = ms4 ? ms_plan.color_att[t] : hw_render->eot_surfaces[t].attachment_idx;
      if (idx >= info->attachment_count || !info->attachments[idx])
         return G5P_REFUSE(cmd_buffer, "colour target %u of %u has no image view", t, n);
      iview[t] = info->attachments[idx];
      const struct pvr_image *image = pvr_image_view_get_image(iview[t]);

      const int pair = ms4 ? 0 : g5p_mrt_raw32_pair(n, iview[0]->vk.format, iview[t]->vk.format);
      if (pair < 0)
         return G5P_REFUSE(cmd_buffer, "colour target %u of %u is %s: %s", t, n,
                               vk_Format_to_str(iview[t]->vk.format), G5P_MRT_RAW32_PROBE);
      if (!pair && n > 2 && pvr_g5p_raw32_kind(iview[t]->vk.format))
         return G5P_REFUSE(cmd_buffer, "%u colour targets of %s: %s", n, vk_Format_to_str(iview[t]->vk.format),
                               G5P_MRT_RAW32_WIDE);
      if (!pair) {
         if (n > 4) {
            if (!pvr_g5p_mrt_format_ok(iview[t]->vk.format) || iview[t]->vk.format != iview[0]->vk.format)
               return G5P_REFUSE(cmd_buffer, "colour target %u of %u is %s, target 0 %s: %s", t, n,
                                 vk_Format_to_str(iview[t]->vk.format), vk_Format_to_str(iview[0]->vk.format),
                                 g5p_mrt_refusal_str(G5P_MRT_MIXED_FORMATS));
         } else if (!g5p_mrt_f16_format_ok(iview[t]->vk.format)) {
            return G5P_REFUSE(cmd_buffer, "colour target %u of %u is %s: not a two-word f16 MRT format", t, n,
                              vk_Format_to_str(iview[t]->vk.format));
         }
      }
      const VkSampleCountFlagBits expected_samples = ms4 ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
      if (iview[t]->vk.base_mip_level || iview[t]->vk.layer_count != 1 || image->vk.samples != expected_samples)
         return G5P_REFUSE(cmd_buffer, "colour target %u of %u: mip %u, %u layers, %u samples (one level, one layer, "
                               "%u sample%s)", t, n, iview[t]->vk.base_mip_level, iview[t]->vk.layer_count,
                               image->vk.samples, expected_samples, ms4 ? "s" : "");
      if (iview[t]->vk.extent.width != iview[0]->vk.extent.width ||
          iview[t]->vk.extent.height != iview[0]->vk.extent.height)
         return G5P_REFUSE(cmd_buffer, "colour target %u is %ux%u, target 0 %ux%u (one size per pass)", t,
                               iview[t]->vk.extent.width, iview[t]->vk.extent.height, iview[0]->vk.extent.width,
                               iview[0]->vk.extent.height);
      if (!ms4) {
         va[va_count] = g5p_mrt_target_va(iview[t], &bytes[va_count]);
         va_count++;
      }
   }

   if (ms4) {
      /* Check overlap across every stored and resolved EOT destination surface. */
      for (unsigned i = 0; i < hw_render->eot_surface_count; i++) {
         const uint32_t idx = hw_render->eot_surfaces[i].attachment_idx;
         if (idx >= info->attachment_count || !info->attachments[idx])
            return G5P_REFUSE(cmd_buffer, "4x end-of-tile surface %u has no image view", i);
         va[va_count] = g5p_mrt_target_va(info->attachments[idx], &bytes[va_count]);
         va_count++;
      }
   }

   /* 5..8 compact targets: the compact LOAD background loads every target, so a pass mixing CLEAR and LOAD
    * would load the cleared ones */
   if (n > 4) {
      bool has_clear = false, has_load = false;
      for (unsigned i = 0; i < hw_render->color_init_count; i++) {
         has_clear |= hw_render->color_init[i].op == VK_ATTACHMENT_LOAD_OP_CLEAR;
         has_load |= hw_render->color_init[i].op == VK_ATTACHMENT_LOAD_OP_LOAD;
      }
      if (has_clear && has_load)
         return G5P_REFUSE(cmd_buffer, "%u colour targets mixing CLEAR and LOAD (the compact background loads or "
                               "clears every target)", n);
   }
   /* The background programs clear or leave every target; a LOAD of 2..4 targets would need an N-target LOAD
    * background (none exists; 5..8 have the compact one) */
   for (unsigned i = 0; i < hw_render->color_init_count; i++)
      if (n <= 4 && hw_render->color_init[i].op == VK_ATTACHMENT_LOAD_OP_LOAD)
         return G5P_REFUSE(cmd_buffer, "LOAD of a colour attachment with %u colour targets (no N-target LOAD "
                               "background)", n);

   /* The clear and end-of-tile programs cover whole tiles of every target: a
    * partial render area would need that LOAD background too */
   const VkRect2D *area = &info->render_area;
   if (area->offset.x || area->offset.y || area->extent.width != iview[0]->vk.extent.width ||
       area->extent.height != iview[0]->vk.extent.height)
      return G5P_REFUSE(cmd_buffer, "%u colour targets in a partial render area (%d,%d %ux%u of %ux%u)", n,
                            area->offset.x, area->offset.y, area->extent.width, area->extent.height,
                            iview[0]->vk.extent.width, iview[0]->vk.extent.height);

   /* One end-of-tile store per surface: aliased destinations would be written twice */
   for (unsigned a = 0; a < va_count; a++)
      for (unsigned c = a + 1; c < va_count; c++)
         if (va[a] < va[c] + bytes[c] && va[c] < va[a] + bytes[a])
            return G5P_REFUSE(cmd_buffer, "colour targets %u and %u overlap in memory", a, c);

   return VK_SUCCESS;
}

VkResult
PVR_PER_ARCH(g5p_mrt_draw_check)(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g5p_pipeline *g)
{
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const unsigned pn = MAX2(g->color_targets, 1);

   if (!info->pass && !info->dr_info)
      return G5P_REFUSE(cmd_buffer, "a draw outside a render pass");
   /* the render of the current subpass (dynamic rendering has one) */
   const struct pvr_renderpass_hwsetup_render *hw_render =
      pvr_arch_pass_info_get_hw_render(info, info->current_hw_subpass);
   /* a 3-target pass runs, and its pipelines compile, as four targets */
   const unsigned outputs = pvr_arch_g5p_colour_outputs(hw_render);
   const unsigned rn = outputs == 3 ? 4 : outputs;
   if ((rn > 1 || pn > 1) && pn != rn)
      return G5P_REFUSE(cmd_buffer, "the pipeline writes %u colour targets, the pass has %u", pn, rn);

   /* Without an end-of-tile target the pass accepts colour writes only in the null target's two-word f16 layout. */
   if (!hw_render->eot_surface_count && g->fs_write_mask && g->fs_color_output != PCO_G5P_COLOR_F16)
      return G5P_REFUSE(cmd_buffer, "a draw writing a 32-bit or integer colour format into a render "
                                    "with no stored colour target");

   /* The pipeline's outputs go to the render's end-of-tile targets, so each colour attachment of the
    * subpass has to be one (or resolve into one). An attachment that is not stored (store op DONT_CARE)
    * is not: the draw would write it through another attachment's end-of-tile setup, and with a 32-bit
    * channel format (R32, R32G32) the fragment job never finishes. The driver's own clear quads
    * (vkCmdClearAttachments) are left alone here: they write a constant and have not hung. */
   if (info->pass && !info->dr_info && !pvr_g5p_internal_pipeline && hw_render->eot_surface_count) {
      const struct pvr_render_subpass *sp = &info->pass->subpasses[info->subpass_idx];

      for (unsigned c = 0; c < sp->color_count; c++) {
         const uint32_t a = sp->color_attachments[c];
         const uint32_t r = sp->resolve_attachments ? sp->resolve_attachments[c] : VK_ATTACHMENT_UNUSED;
         bool eot = false;

         if (a == VK_ATTACHMENT_UNUSED)
            continue;
         for (unsigned t = 0; t < hw_render->eot_surface_count && !eot; t++)
            eot = hw_render->eot_surfaces[t].attachment_idx == a ||
                  (r != VK_ATTACHMENT_UNUSED && hw_render->eot_surfaces[t].attachment_idx == r);
         if (!eot)
            return G5P_REFUSE(cmd_buffer, "colour attachment %u of subpass %u is not stored (no end-of-tile "
                                  "target)", c, info->subpass_idx);
      }
   }
   return VK_SUCCESS;
}
