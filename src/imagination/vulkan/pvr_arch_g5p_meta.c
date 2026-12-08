/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): image blits as fragment work through the common
 * Vulkan runtime's vk_meta, in the shape of Asahi's hk_cmd_meta.c.
 *
 * G5P's transfer sub-commands run on the CPU (pvr_arch_g5p_layout.c). A blit
 * between colour images the A9 can sample and render is instead a render
 * pass of one rectangle: vk_meta_blit_image2() draws it with its own
 * pipeline, push descriptors and push constants, and the application's
 * graphics state is put back afterwards. The render sub-commands it creates
 * are marked as transfer work (pvr_sub_cmd_gfx::g5p_transfer), so barriers
 * naming the transfer stages order them (pvr_arch_queue.c).
 */

#include <stdlib.h>
#include <string.h>

#include "vk_format.h"
#include "vk_meta.h"
#include "vk_util.h"
#include "vk_enum_to_str.h"
#include "util/u_debug.h"
#include "util/u_math.h"

#include "pvr_buffer.h"
#include "pvr_cmd_buffer.h"
#include "pvr_g5p_shader_dump.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_g5p.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_g5p_meta.h"



static VkResult
g5p_meta_bind_map_buffer(struct vk_command_buffer *vk_cmd, struct vk_meta_device *meta, VkBuffer _buffer,
                         void **map_out)
{
   struct pvr_cmd_buffer *cmd_buffer = container_of(vk_cmd, struct pvr_cmd_buffer, vk);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);
   struct pvr_suballoc_bo *bo;

   VkResult result = pvr_arch_cmd_buffer_alloc_mem(cmd_buffer, cmd_buffer->device->heaps.general_heap,
                                                   buffer->vk.size, &bo);
   if (result != VK_SUCCESS)
      return result;
   buffer->dev_addr = bo->dev_addr;
   *map_out = pvr_bo_suballoc_get_map_addr(bo);
   return VK_SUCCESS;
}

VkResult
PVR_PER_ARCH(g5p_meta_init)(struct pvr_device *device)
{
   struct vk_meta_device *meta = &device->g5p->meta;
   VkResult result = vk_meta_device_init(&device->vk, meta);

   if (result != VK_SUCCESS)
      return result;
   /* One layer per draw: G5P renders layer 0 of a single-layer view and
    * lowers the rectangle shader's gl_Layer away (pvr_g5p_nir.c). */
   meta->use_layered_rendering = false;
   meta->use_gs_for_layer = false;
   meta->use_stencil_export = false;
   meta->use_rect_list_pipeline = true;
   meta->cmd_bind_map_buffer = g5p_meta_bind_map_buffer;
   meta->max_bind_map_buffer_size_B = 64 * 1024;
   device->g5p->meta_ready = true;
   return VK_SUCCESS;
}

void
PVR_PER_ARCH(g5p_meta_finish)(struct pvr_device *device)
{
   if (device->g5p->meta_ready)
      vk_meta_device_finish(&device->vk, &device->g5p->meta);
   device->g5p->meta_ready = false;
}

/* The colour formats a meta blit reads and writes: the 8-bit RGBA orders the
 * compositor and WebGL exchange, which G5P samples and renders natively. */
static bool
g5p_meta_format(VkFormat f)
{
   switch (f) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return true;
   default:
      return false;
   }
}

static bool
g5p_meta_image(const struct pvr_image *image, VkImageUsageFlags needed)
{
   /* twiddled or linear (Firefox's WebGL buffer and compositor texture are
    * linear, shareable images): both are sampled and rendered by G5P. A
    * twiddled mip chain too (glGenerateMipmap through Zink's per-level
    * vkCmdBlitImage): G5P samples a one-level view of it and stores one
    * level per render (twiddled PBE, pvr_arch_g5p.c); linear images have no
    * mip views (pvr_arch_g5p_tex.c). */
   const bool mips = image->vk.mip_levels > 1;
   return image->vk.image_type == VK_IMAGE_TYPE_2D && image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
          image->vk.array_layers == 1 &&
          (mips ? image->memlayout == PVR_MEMLAYOUT_TWIDDLED :
                  image->memlayout == PVR_MEMLAYOUT_TWIDDLED || image->memlayout == PVR_MEMLAYOUT_LINEAR) &&
          (image->vk.usage & needed) && g5p_meta_format(image->vk.format);
}

/* The smallest destination level drawn: the PBE captures are 64x64 and up,
 * and below one 32-pixel tile a level is cheaper on the CPU than a render
 * job. */
#define G5P_META_MIN_MIP_SIDE 32

/* Whether the render of destination level `level` passes g5p_job_init()'s
 * colour target guard (64-byte base, same address expression) and is big
 * enough to be worth a render. Single-level images keep their old rule. */
static bool
g5p_meta_dst_level(const struct pvr_image *dst, const VkImageSubresourceLayers *sub)
{
   if (dst->vk.mip_levels == 1)
      return true;

   const struct pvr_image_plane *plane = pvr_single_plane_const(dst);
   const struct pvr_mip_level *level = &plane->mip_levels[sub->mipLevel];
   const uint64_t addr = pvr_image_addr(dst).addr + plane->offset + level->offset +
                         sub->baseArrayLayer * plane->layer_size;

   return !(addr % 64) && u_minify(dst->vk.extent.width, sub->mipLevel) >= G5P_META_MIN_MIP_SIDE &&
          u_minify(dst->vk.extent.height, sub->mipLevel) >= G5P_META_MIN_MIP_SIDE;
}

static bool
g5p_meta_blit_eligible(const struct pvr_cmd_buffer *cmd_buffer, const VkBlitImageInfo2 *info)
{
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);

   if (!cmd_buffer->device->g5p || !cmd_buffer->device->g5p->meta_ready)
      return false;
   /* a meta draw inside an active occlusion query would be counted */
   if (cmd_buffer->state.vis_test_enabled || cmd_buffer->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return false;
   if (!g5p_meta_image(src, VK_IMAGE_USAGE_SAMPLED_BIT) || !g5p_meta_image(dst, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
      return false;
   /* The A8 keeps every blit a CPU transfer: vk_meta's blit shader samples with an explicit LOD, a form the A8
    * compiler refuses (the LOD operand is not decoded), so the
    * command buffer failed (Zink's glGenerateMipmap lost the GL context). The A8 renders no sRGB target either. */
   /* The A7 (apple_g3, which carries apple_g4p too) compiles it through pco, which takes the explicit LOD */
   if (PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info, apple_g4p) &&
       !PVR_HAS_FEATURE(&cmd_buffer->device->pdevice->dev_info, apple_g3))
      return false;
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageBlit2 *r = &info->pRegions[i];

      if (r->srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          r->dstSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          vk_image_subresource_layer_count(&src->vk, &r->srcSubresource) != 1 ||
          vk_image_subresource_layer_count(&dst->vk, &r->dstSubresource) != 1 ||
          r->srcOffsets[0].z != 0 || r->srcOffsets[1].z != 1 || r->dstOffsets[0].z != 0 ||
          r->dstOffsets[1].z != 1 || !g5p_meta_dst_level(dst, &r->dstSubresource))
         return false;
   }
   return true;
}

/*
 * vkCmdClearColorImage on the GPU, or false to keep it a CPU transfer: a render pass per level and range whose
 * colour attachment is cleared by its background object and stored (vk_meta_clear_color_image(); Metal clears the
 * same way, with a load action). The CPU path writes every texel through the GPU's mapping after the GPU drains:
 * vkmark's clear scene at 750x1334 took 12.8 ms a frame on the A8. A8 only for now (the A9 keeps the CPU path it
 * was qualified with); the image must be one the meta blits render (g5p_meta_image(), g5p_meta_dst_level()).
 */
bool
PVR_PER_ARCH(g5p_meta_clear_color)(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *image,
                                   VkImageLayout layout, const VkClearColorValue *color, uint32_t range_count,
                                   const VkImageSubresourceRange *ranges)
{
   struct pvr_device *device = cmd_buffer->device;

   if (!PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g4p) || !device->g5p || !device->g5p->meta_ready ||
       cmd_buffer->state.vis_test_enabled || cmd_buffer->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       !g5p_meta_image(image, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || getenv("PVR_G5P_CPU_CLEAR"))
      return false;
   /* the A8 renders no sRGB target yet (pvr_arch_g5p.c refuses it by name): an sRGB image keeps the CPU clear */
   if (vk_format_is_srgb(image->vk.format))
      return false;
   for (uint32_t i = 0; i < range_count; i++) {
      if (ranges[i].aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          vk_image_subresource_layer_count(&image->vk, &ranges[i]) != 1)
         return false;
      const uint32_t levels = vk_image_subresource_level_count(&image->vk, &ranges[i]);
      for (uint32_t l = 0; l < levels; l++) {
         const VkImageSubresourceLayers sub = { VK_IMAGE_ASPECT_COLOR_BIT, ranges[i].baseMipLevel + l,
                                                ranges[i].baseArrayLayer, 1 };
         if (!g5p_meta_dst_level(image, &sub))
            return false;
      }
   }

   struct g5p_meta_save *save = malloc(sizeof(*save));
   if (!save) {
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }
   VkResult result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS) {
      free(save);
      return true;
   }
   struct list_head *mark = cmd_buffer->sub_cmds.prev;

   g5p_meta_begin(cmd_buffer, save);
   pvr_g5p_internal_pipeline++;
   vk_meta_clear_color_image(&cmd_buffer->vk, &device->g5p->meta, &image->vk, layout, image->vk.format, color,
                             range_count, ranges);
   pvr_g5p_internal_pipeline--;
   g5p_meta_end(cmd_buffer, save);
   free(save);

   bool rendered = false;
   for (struct list_head *l = mark->next; l != &cmd_buffer->sub_cmds; l = l->next) {
      struct pvr_sub_cmd *sub_cmd = list_entry(l, struct pvr_sub_cmd, link);

      if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
         sub_cmd->gfx.g5p_transfer = true;
         rendered = true;
      }
   }
   /* later transfer-stage barriers wait for these renders as well */
   if (rendered) {
      for (uint32_t i = 0; i < ARRAY_SIZE(cmd_buffer->state.barriers_needed); i++)
         cmd_buffer->state.barriers_needed[i] |= PVR_PIPELINE_STAGE_TRANSFER_BIT;
   }
   return true;
}

/* vkCmdBlitImage2 on the GPU, or false to keep it a CPU transfer */
bool
PVR_PER_ARCH(g5p_meta_blit)(struct pvr_cmd_buffer *cmd_buffer, const VkBlitImageInfo2 *info)
{
   if (!g5p_meta_blit_eligible(cmd_buffer, info))
      return false;

   struct g5p_meta_save *save = malloc(sizeof(*save));
   if (!save) {
      vk_command_buffer_set_error(&cmd_buffer->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }

   /* End whatever sub-command is open, so that every sub-command after the
    * mark is one of the blit's render passes. */
   VkResult result = pvr_arch_cmd_buffer_end_sub_cmd(cmd_buffer);
   if (result != VK_SUCCESS) {
      free(save);
      return true;
   }
   struct list_head *mark = cmd_buffer->sub_cmds.prev;

   g5p_meta_begin(cmd_buffer, save);
   pvr_g5p_internal_pipeline++;
   vk_meta_blit_image2(&cmd_buffer->vk, &cmd_buffer->device->g5p->meta, info);
   pvr_g5p_internal_pipeline--;
   g5p_meta_end(cmd_buffer, save);
   free(save);

   bool rendered = false;
   for (struct list_head *l = mark->next; l != &cmd_buffer->sub_cmds; l = l->next) {
      struct pvr_sub_cmd *sub_cmd = list_entry(l, struct pvr_sub_cmd, link);

      if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
         sub_cmd->gfx.g5p_transfer = true;
         rendered = true;
      }
   }
   /* Later transfer-stage barriers wait for these renders as well. */
   if (rendered) {
      for (uint32_t i = 0; i < ARRAY_SIZE(cmd_buffer->state.barriers_needed); i++)
         cmd_buffer->state.barriers_needed[i] |= PVR_PIPELINE_STAGE_TRANSFER_BIT;
   }
   return true;
}
