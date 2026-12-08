/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): the texture state of image views and the words of
 * samplers, written into upstream's pvr_* descriptors (pvr_g5p_tex.h).
 *
 * In the shape of G9P's image and sampler states (the G9P driver,
 * pvr_arch_g9p_gfx.c "Image and sampler states"): upstream's objects, the
 * hardware words from a G5P function at the call site.
 */

#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#include "vk_sampler.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "pvr_g5p_shader_dump.h"
#include "vk_internal_exts.h"
#include "vk_log.h"
#include "vk_util.h"

#include "util/log.h"

#include "pvr_common.h"
#include "pvr_g5p_tex.h" /* pvr_macros.h: PVR_PER_ARCH, before pvr_g5p_ds.h */
#include "pvr_g5p_ds.h"
#include "pvr_g5p_formats.h"
#include "pvr_g5p_tex_encode.h"
#include "pvr_image.h"
#include "pvr_g5p.h"
#include "util/u_math.h"

/* A view format's texture key and sRGB bit: the A9 format table's
 * (pvr_g5p_formats.h, lane f) */
static const struct pvr_g5p_tex_format *
g5p_tex_format(VkFormat format, struct pvr_g5p_tex_format *out)
{
   out->format = format;
   return pvr_g5p_format_tex(format, &out->key, &out->srgb) ? out : NULL;
}

/* The three qwords of a view, or the reason it has none */
static const char *
g5p_view_state(const struct pvr_image_view *iview, bool storage, uint64_t q[3])
{
   const struct pvr_image *image = pvr_image_view_get_image(iview);
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   struct pvr_g5p_tex_format tf;
   const struct pvr_g5p_tex_format *f = g5p_tex_format(iview->vk.format, &tf);

   if (vk_format_is_depth_or_stencil(iview->vk.format))
      return pvr_arch_g5p_ds_view_state(iview, q); /* its ZLS plane in place (pvr_arch_g5p_ds.c) */
   if (!f)
      return "format without a texture key";

   const uint32_t key = pvr_g5p_tex_swizzle_key(f->key, &iview->vk.swizzle);
   /* vk_meta's single-layer array views are sampled as 2D: its blit shader is
    * lowered to 2D sampling (pvr_g5p_nir.c), and linear images have no array
    * state */
   const bool meta_2d = (iview->vk.create_flags & VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA) &&
                        iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY && iview->vk.layer_count == 1 &&
                        image->vk.image_type == VK_IMAGE_TYPE_2D;
   const bool storage_cube = storage && (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
                                          iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
   /* a 1D image is a 2D one of height 1: its views are 2D ones, and the compiler
    * samples it so (g9p_compile.c: lower_1d, lower_image_1d()) */
   const VkImageViewType view_type = storage_cube ? VK_IMAGE_VIEW_TYPE_2D_ARRAY :
                                       meta_2d ? VK_IMAGE_VIEW_TYPE_2D :
                                       iview->vk.view_type == VK_IMAGE_VIEW_TYPE_1D ? VK_IMAGE_VIEW_TYPE_2D :
                                       iview->vk.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ? VK_IMAGE_VIEW_TYPE_2D_ARRAY :
                                       iview->vk.view_type;

   if (image->memlayout == PVR_MEMLAYOUT_LINEAR) {
      const struct pvr_mip_level *level = &plane->mip_levels[0];
      const uint64_t va = pvr_image_addr_peek(image).addr + plane->offset + level->offset +
                          iview->vk.base_array_layer * plane->layer_size;

      if (view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
          image->vk.image_type == VK_IMAGE_TYPE_2D && image->vk.samples == 1 &&
          image->vk.extent.width == 1 && image->vk.extent.height == 1 &&
          image->vk.array_layers == 1 && image->vk.mip_levels == 1 &&
          !iview->vk.base_mip_level && !iview->vk.base_array_layer &&
          iview->vk.layer_count == 1 && !(va % 64)) {
         /* A singleton has only texel (0,0,0), at the same address in
          * linear and twiddled storage. The array sample instruction still
          * requires the real array descriptor, even with just one layer. */
         const struct pvr_g5p_tex_twiddled_view v = {
            .key = key, .layout = PVR_G5P_TEX_LAYOUT_2D_ARRAY,
            .width = 1, .height = 1, .depth = 1, .level_count = 1,
            .srgb = f->srgb, .va = va,
         };
         pvr_g5p_tex_twiddled(q, &v);
         return NULL;
      }
      /* A single-layer array view (PPSSPP binds every texture so) gets the
       * image's 2D state: the compiler draws its layer-0 samples as 2D
       * (PCO_G5P_UPLOAD_IMAGE_AS_2D); an array sample at another layer is
       * refused at its draw, which is skipped (pvr_g5p_tex_state_for()). */
      const bool one_layer_array = view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
                                   image->vk.image_type == VK_IMAGE_TYPE_2D && iview->vk.layer_count == 1;
      if ((view_type != VK_IMAGE_VIEW_TYPE_2D && !one_layer_array) || iview->vk.base_mip_level)
         return "array/3D/cube or mip view of a linear image (Apple samples those twiddled only)";
      if (va % 16 || level->pitch % 16)
         return "linear texture off a 16-byte base or 16-byte rows";
      pvr_g5p_tex_linear(q, key, f->srgb, va, iview->vk.extent.width, iview->vk.extent.height,
                         level->pitch);
      return NULL;
   }

   /* A 4-sample colour image: each pixel's four samples are 16 consecutive bytes over the
    * twiddled power-of-two surface (pvr_g5p_msaa_layout(), the PBE's multisample store), which is
    * the 2W x 2H twiddled 2D texture whose texel (2x + (s >> 1), 2y + (s & 1)) is sample s of
    * pixel (x, y) (Morton order, y in bit 0). The compiler reads sample s there (txf_ms lowered
    * to txf, layer0/txs halved: pco_g5p_general.c ms_as_2d()). */
   if (image->vk.samples == VK_SAMPLE_COUNT_4_BIT) {
      if (image->vk.image_type != VK_IMAGE_TYPE_2D || iview->vk.base_mip_level || iview->vk.layer_count != 1 ||
          (view_type != VK_IMAGE_VIEW_TYPE_2D && view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
          vk_format_get_blocksize(iview->vk.format) != 4)
         return "a 4-sample view other than one layer of a 2D 4-byte colour image";
      const struct pvr_g5p_tex_twiddled_view v = {
         .key = key, .layout = PVR_G5P_TEX_LAYOUT_2D,
         .width = 2 * image->vk.extent.width, .height = 2 * image->vk.extent.height, .depth = 1,
         .level_count = 1, .srgb = f->srgb,
         .va = pvr_image_addr_peek(image).addr + plane->offset + iview->vk.base_array_layer * plane->layer_size,
      };
      if (v.va % 64)
         return "a 4-sample view off a 64-byte base";
      pvr_g5p_tex_twiddled(q, &v);
      return NULL;
   }
   /* A 3D image is stored as a 2D array of its slices, each slice its own 2D-twiddled chain one layer pitch on
    * (pvr_g5p_image.c; the transfers already take a slice so: PVR_G5P_HOOK_transfer_slice). So a 2D or 2D-array
    * view of its slices (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT; base_array_layer is the first slice) is the
    * array state at that slice, as for an array layer. */
   if (image->vk.image_type == VK_IMAGE_TYPE_3D && iview->vk.view_type != VK_IMAGE_VIEW_TYPE_3D &&
       (image->memlayout != PVR_MEMLAYOUT_3DTWIDDLED ||
        (view_type != VK_IMAGE_VIEW_TYPE_2D && view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY)))
      return "2D view of a 3D image that is not stored as slices, or not a 2D / 2D-array view";

   struct pvr_g5p_tex_twiddled_view v = {
      .key = key,
      .width = image->vk.extent.width,
      .height = image->vk.extent.height,
      .depth = 1,
      .base_level = iview->vk.base_mip_level,
      .level_count = iview->vk.level_count,
      .image_has_mips = image->vk.mip_levels > 1,
      .srgb = f->srgb,
      .va = pvr_image_addr_peek(image).addr + plane->offset + iview->vk.base_array_layer * plane->layer_size,
   };
   const bool layered = image->vk.array_layers > 1 || image->vk.image_type == VK_IMAGE_TYPE_3D;

   v.big_layer = layered && plane->layer_size >= PVR_G5P_TEX_BIG_LAYER;
   switch (view_type) {
   case VK_IMAGE_VIEW_TYPE_2D:
      v.layout = PVR_G5P_TEX_LAYOUT_2D;
      break;
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      v.layout = PVR_G5P_TEX_LAYOUT_2D_ARRAY;
      v.depth = iview->vk.layer_count;
      break;
   case VK_IMAGE_VIEW_TYPE_3D:
      v.layout = PVR_G5P_TEX_LAYOUT_3D;
      v.depth = image->vk.extent.depth;
      break;
   case VK_IMAGE_VIEW_TYPE_CUBE:
      if (iview->vk.layer_count != 6)
         return "cube view without six faces";
      v.layout = PVR_G5P_TEX_LAYOUT_CUBE;
      break;
   default:
      return "cube-array view (A9 has no cube arrays)";
   }
   if (v.va % 64)
      return "twiddled view of a layer that is not 64-byte aligned";
   pvr_g5p_tex_twiddled(q, &v);
   return NULL;
}

/*
 * The sampled state of a view: q0, q1 in words[], q2 in meta[0..1],
 * meta[2..3] diagnostic view pointer when logging, otherwise zero.
 */
static const char *
g5p_pack_view(const struct pvr_image_view *iview, bool storage, struct pvr_image_descriptor *desc)
{
   uint64_t q[3];
   const char *why = g5p_view_state(iview, storage, q);

   static_assert(sizeof(desc->words) + sizeof(desc->meta) == 32, "G5P image state is 32 bytes");
   memset(desc, 0, sizeof(*desc));
   if (why) {
      /* A view with both depth and stencil aspects is an attachment view, never sampled: a sampled descriptor
       * takes one of the two aspects (VUID-VkDescriptorImageInfo-imageView-01976), whose own view has its
       * state. No warning for it: Zink's depth/stencil surfaces are such views of sampled-usage images, and
       * the warning, last in many logs that end in an unrelated crash, read as that crash's cause. */
      const VkImageAspectFlags ds = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
      if ((iview->vk.aspects & ds) != ds &&
          (pvr_image_view_get_image(iview)->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT))
         mesa_logw("G5P: no texture state for a %s view of %s: %s",
                   vk_ImageViewType_to_str(iview->vk.view_type), vk_Format_to_str(iview->vk.format), why);
      return why;
   }
   desc->words[0] = q[0];
   desc->words[1] = q[1];
   desc->meta[0] = (uint32_t)q[2];
   desc->meta[1] = (uint32_t)(q[2] >> 32);
   /* q3 is CPU metadata, not one of the three A9 texture-state qwords.
    * Descriptor copies/templates preserve it. Dispatch logging snapshots the
    * view immediately, never retaining this pointer in a recorded command. */
   if (pvr_g5p_compute_log()) {
      const uintptr_t ptr = (uintptr_t)iview;
      static_assert(sizeof(ptr) == 8, "A9 userspace pointers");
      memcpy(&desc->meta[2], &ptr, sizeof(ptr));
   }
   return NULL;
}

const char *
PVR_PER_ARCH(g5p_pack_image_view)(const struct pvr_image_view *iview, struct pvr_image_descriptor *desc)
{
   return g5p_pack_view(iview, false, desc);
}

/* Vulkan layer_count already counts faces (six for each cube). Storage
 * descriptors use that same face order as a 2D array; sampled state stays cube. */
const char *
PVR_PER_ARCH(g5p_pack_storage_image_view)(const struct pvr_image_view *iview,
                                        struct pvr_image_descriptor *desc)
{
   return g5p_pack_view(iview, true, desc);
}

/*
 * Both forms of a sampler's word: the general one (Vulkan NEAREST
 * mipmapping as Apple's mip-nearest) in words[0], for standalone samplers
 * and views with mips; the single-level one in meta[RSVD0..1], which
 * g5p_combine_sampler() takes for one-level views.
 */
const char *
PVR_PER_ARCH(g5p_pack_sampler)(const VkSamplerCreateInfo *info, struct pvr_sampler_descriptor *desc)
{
   const bool extension = vk_find_struct_const(info->pNext, SAMPLER_YCBCR_CONVERSION_INFO) ||
                          vk_find_struct_const(info->pNext, SAMPLER_REDUCTION_MODE_CREATE_INFO);
   /* The A9's sampler word clamps to a transparent black border only. A custom border colour, or a standard
    * one other than transparent black, is sampled with that border instead: a wrong colour where the border
    * is read, rather than no sampler (Zink aborts on one, GLES3.1 texture.border_clamp). As the A8's
    * clamp-to-border, which samples like clamp-to-edge. */
   VkSamplerCreateInfo approx;
   const bool custom = vk_find_struct_const(info->pNext, SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT) ||
                       (info->borderColor != VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK &&
                        info->borderColor != VK_BORDER_COLOR_INT_TRANSPARENT_BLACK);
   if (custom && !extension) {
      static bool warned;
      approx = *info;
      approx.pNext = NULL;
      approx.borderColor = vk_border_color_is_int(info->borderColor) ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK
                                                                    : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      if (!warned) {
         warned = true;
         mesa_logw("G5P: border colour %u sampled as transparent black (the A9's only border)",
                   info->borderColor);
      }
      info = &approx;
   }
   uint64_t general, single;
   const char *why;

   memset(desc, 0, sizeof(*desc));
   why = pvr_g5p_sampler_encode(info, extension, true, &general);
   if (why) {
      mesa_logw("G5P: sampler (filter %u/%u, mip %u, address %u/%u/%u) not encodable: %s", info->magFilter,
                info->minFilter, info->mipmapMode, info->addressModeU, info->addressModeV,
                info->addressModeW, why);
      return why;
   }
   pvr_g5p_sampler_encode(info, extension, false, &single);
   desc->words[0] = general;
   desc->meta[PCO_SAMPLER_META_RSVD0] = (uint32_t)single;
   desc->meta[PCO_SAMPLER_META_RSVD1] = (uint32_t)(single >> 32);
   /* the LOD bias the shader adds (the LOD-bias variant), clamped to maxSamplerLodBias as Vulkan's LOD
    * operation does; -0.0 is no bias */
   const float bias = CLAMP(info->mipLodBias, -PVR_G5P_MAX_SAMPLER_LOD_BIAS, PVR_G5P_MAX_SAMPLER_LOD_BIAS);
   desc->meta[PVR_G5P_SAMPLER_META_LOD_BIAS] = bias == 0.0f ? 0u : fui(bias);
   return NULL;
}

/* A combined image/sampler descriptor: the single-level form for a view
 * with one level (the form the r4e desktop ran on), the general one else. */
void
PVR_PER_ARCH(g5p_combine_sampler)(struct pvr_combined_image_sampler_descriptor *desc,
                                  const struct pvr_image_view *iview)
{
   if (iview && iview->vk.level_count == 1) {
      desc->sampler.words[0] = desc->sampler.meta[PCO_SAMPLER_META_RSVD0] |
                               (uint64_t)desc->sampler.meta[PCO_SAMPLER_META_RSVD1] << 32;
   }
}
