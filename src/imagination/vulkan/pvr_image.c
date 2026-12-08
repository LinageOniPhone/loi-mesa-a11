/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "pvr_bo_log.h"
#ifdef VK_USE_PLATFORM_ANDROID_KHR
#include "pvr_android.h"
#endif
#include "pvr_image.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "pvr_g5p_ds_hooks.h"
#include "pvr_g5p_tex.h"
#include "drm-uapi/drm_fourcc.h"
#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_device_info.h"
#include "pvr_entrypoints.h"
#include "pvr_formats.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_tex_state.h"
#include "util/macros.h"
#include "util/u_math.h"
#include "vk_enum_to_str.h"
#include "vk_format.h"
#include "vk_image.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_util.h"
#include "wsi_common.h"

static void pvr_image_init_memlayout(const struct pvr_device *device,
                                     struct pvr_image *image)
{
   switch (image->vk.tiling) {
   default:
      UNREACHABLE("bad VkImageTiling");
   case VK_IMAGE_TILING_OPTIMAL:
      if (image->vk.wsi_legacy_scanout ||
          vk_format_get_ycbcr_info(image->vk.format))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      /* the A7: every image linear. Its transfers are compute copies of rows (pvr_arch_g3_compute.c), and the PBE
       * stores linear targets right (J71: gclear, gtri). */
      else if (PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g3))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      /*
       * G9P: single-level 2D colour images linear. Their uploads (a
       * compositor's window contents through Zink) are then row copies
       * instead of texel-by-texel twiddling on the CPU, which took a
       * quarter of Labwc's time on a scrolling Firefox window (A10 notes,
       * MESA.md "The GPU desktop against pixman"); the GPU samples and
       * renders linear images as well.
       */
      /* G9P: arrays and cube maps twiddled, the only way they are sampled (A9, PR #5) */
      else if (PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g9p) &&
               (image->vk.array_layers > 1 ||
                (image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)))
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      else if (PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g9p) &&
               image->vk.image_type == VK_IMAGE_TYPE_2D && image->vk.mip_levels == 1 &&
               image->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
               !vk_format_is_depth_or_stencil(image->vk.format) &&
               !vk_format_is_compressed(image->vk.format))
         image->memlayout = PVR_MEMLAYOUT_LINEAR;
      else if (image->vk.image_type == VK_IMAGE_TYPE_3D)
         image->memlayout = PVR_MEMLAYOUT_3DTWIDDLED;
      else
         image->memlayout = PVR_MEMLAYOUT_TWIDDLED;
      break;
   case VK_IMAGE_TILING_LINEAR:
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   case VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT:
      /* Support only LINEAR now */
      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      break;
   }
}

static void pvr_image_plane_init_physical_extent(
   struct pvr_image *image,
   const VkImageCreateInfo *pCreateInfo,
   unsigned pbe_stride_align,
   const struct vk_format_ycbcr_info *ycbcr_info,
   uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   /* clang-format off */
   if (image->vk.mip_levels > 1 ||
      image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
      image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /* clang-format on */
      plane->physical_extent.width =
         util_next_power_of_two(image->vk.extent.width);
      plane->physical_extent.height =
         util_next_power_of_two(image->vk.extent.height);
      plane->physical_extent.depth =
         util_next_power_of_two(image->vk.extent.depth);
   } else {
      assert(image->memlayout == PVR_MEMLAYOUT_LINEAR);
      plane->physical_extent = image->vk.extent;

      /* Align the image for being rendered to (written by the PBE). */
      plane->physical_extent.width =
         align(plane->physical_extent.width, pbe_stride_align);

      if (image->vk.tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
            vk_find_struct_const(
               pCreateInfo->pNext,
               IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
         if (explicit_mod) {
            /* the plane's own texels (NV12: R8, then R8G8 at half width) */
            const uint32_t bpp = vk_format_get_blocksize(
               vk_format_get_plane_format(image->vk.format, i));
            plane->physical_extent.width =
              explicit_mod->pPlaneLayouts[i].rowPitch / bpp;
            if (ycbcr_info) {
               plane->physical_extent.height /=
                  ycbcr_info->planes[i].denominator_scales[1];
               return;
            }
         }
      }
   }

   if (ycbcr_info) {
      plane->physical_extent.width /=
         ycbcr_info->planes[i].denominator_scales[0];
      plane->physical_extent.height /=
         ycbcr_info->planes[i].denominator_scales[1];
   }
}

static void pvr_image_init_physical_extent(struct pvr_image *image,
                                           const VkImageCreateInfo *pCreateInfo,
                                           unsigned pbe_stride_align)
{
   assert(image->memlayout != PVR_MEMLAYOUT_UNDEFINED);

   const struct vk_format_ycbcr_info *ycbcr_info =
      vk_format_get_ycbcr_info(image->vk.format);

   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_init_physical_extent(image,
                                           pCreateInfo,
                                           pbe_stride_align,
                                           ycbcr_info,
                                           plane);
   }
}

static void pvr_image_plane_setup_mip_levels(struct pvr_image *image, uint8_t i)
{
   struct pvr_image_plane *plane = &image->planes[i];
   VkFormat plane_format = vk_format_get_plane_format(image->vk.format, i);

   /*
    * G9P: a 3D image is a 2D array of its slices (A9, PR #6: Apple's
    * getLevelOffset has no depth term): one slice's twiddled 2D levels, slice z
    * of every level z layer pitches on. A layer holds the whole 2D chain when
    * the image has levels, rounded as an array's layer.
    */
   {
      const struct pvr_device *g9p_device =
         container_of(image->vk.base.device, struct pvr_device, vk);

      if (PVR_HAS_FEATURE(&g9p_device->pdevice->dev_info, apple_g9p) &&
          vk_format_is_compressed(plane_format) &&
          image->memlayout == PVR_MEMLAYOUT_TWIDDLED) {
         const unsigned cpp_c = vk_format_get_blocksize(plane_format);
         const unsigned bw = vk_format_get_blockwidth(plane_format);
         const unsigned bh = vk_format_get_blockheight(plane_format);
         const bool pow2_blocks = bw != 4 || bh != 4;
         const uint32_t pw = plane->physical_extent.width, ph = plane->physical_extent.height;
         const uint32_t chain = image->vk.mip_levels > 1 ? util_logbase2(MAX2(pw, ph)) + 1 : 1;
         VkDeviceSize size = 0, own = 0;

         for (uint32_t l = 0; l < MAX2(chain, image->vk.mip_levels); l++) {
            uint32_t ew = DIV_ROUND_UP(u_minify(pw, l), bw);
            uint32_t eh = DIV_ROUND_UP(u_minify(ph, l), bh);
            if (pow2_blocks) {
               ew = util_next_power_of_two(ew);
               eh = util_next_power_of_two(eh);
            }
            const VkDeviceSize level_size = (VkDeviceSize)cpp_c * ew * eh;

            if (l < image->vk.mip_levels) {
               plane->mip_levels[l].pitch = cpp_c * ew;
               plane->mip_levels[l].height_pitch = eh;
               plane->mip_levels[l].size = level_size;
               plane->mip_levels[l].offset = own;
            }
            if (l < chain)
               size += level_size;
            if (l < image->vk.mip_levels)
               own += level_size;
         }
         plane->layer_size = image->vk.array_layers > 1
                                ? align64(size, size >= 16384 ? 16384 : 64)
                                : own;
         plane->size = plane->layer_size * image->vk.array_layers;
         return;
      }

      if (PVR_HAS_FEATURE(&g9p_device->pdevice->dev_info, apple_g9p) &&
          image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
         const unsigned cpp3d = vk_format_get_blocksize(plane_format);
         const uint32_t pw = plane->physical_extent.width, ph = plane->physical_extent.height;
         const uint32_t chain = image->vk.mip_levels > 1 ? util_logbase2(MAX2(pw, ph)) + 1 : 1;
         VkDeviceSize size = 0;

         for (uint32_t l = 0; l < MAX2(chain, image->vk.mip_levels); l++) {
            const uint32_t ew = u_minify(pw, l), eh = u_minify(ph, l);
            const VkDeviceSize level_size = (VkDeviceSize)cpp3d * ew * eh;

            if (l < image->vk.mip_levels) {
               plane->mip_levels[l].pitch = cpp3d * ew;
               plane->mip_levels[l].height_pitch = eh;
               plane->mip_levels[l].size = level_size;
               plane->mip_levels[l].offset = size;
            }
            size += level_size;
         }
         plane->layer_size = align64(size, size >= 16384 ? 16384 : 64);
         plane->size = plane->layer_size * image->vk.extent.depth;
         return;
      }
   }

   const uint32_t extent_alignment =
      image->vk.image_type == VK_IMAGE_TYPE_3D ? 4 : 1;
   /*
    * G9P: D32F_S8 has its depth levels and layers as D32F's, for the sampler
    * and the ZLS; the stencil plane follows (doubled in the image's size)
    */
   const struct pvr_device *cpp_device = container_of(image->vk.base.device, struct pvr_device, vk);
   const unsigned int cpp =
      PVR_HAS_FEATURE(&cpp_device->pdevice->dev_info, apple_g9p) &&
            plane_format == VK_FORMAT_D32_SFLOAT_S8_UINT
         ? 4
         : vk_format_get_blocksize(plane_format);
   VkExtent3D extent =
      vk_image_extent_to_elements(&image->vk, plane->physical_extent);

   assert(image->vk.mip_levels <= ARRAY_SIZE(plane->mip_levels));

   plane->layer_size = 0;

   for (uint32_t i = 0; i < image->vk.mip_levels; i++) {
      struct pvr_mip_level *mip_level = &plane->mip_levels[i];

      mip_level->pitch = cpp * align(extent.width, extent_alignment);
      mip_level->height_pitch = align(extent.height, extent_alignment);
      mip_level->size = image->vk.samples * mip_level->pitch *
                        mip_level->height_pitch *
                        align(extent.depth, extent_alignment);
      mip_level->offset = plane->layer_size;

      plane->layer_size += mip_level->size;
      /* the format's pitch, in texels the same */
      mip_level->pitch = mip_level->pitch / cpp * vk_format_get_blocksize(plane_format);

      extent.height = u_minify(extent.height, 1);
      extent.width = u_minify(extent.width, 1);
      extent.depth = u_minify(extent.depth, 1);
   }

   if (image->vk.mip_levels > 1) {
      /* The hw calculates layer strides as if a full mip chain up until 1x1x1
       * were present so we need to account for that in the `layer_size`.
       */
      while (extent.height != 1 || extent.width != 1 || extent.depth != 1) {
         const uint32_t height_pitch = align(extent.height, extent_alignment);
         const uint32_t pitch = cpp * align(extent.width, extent_alignment);

         plane->layer_size += image->vk.samples * pitch * height_pitch *
                              align(extent.depth, extent_alignment);

         extent.height = u_minify(extent.height, 1);
         extent.width = u_minify(extent.width, 1);
         extent.depth = u_minify(extent.depth, 1);
      }
   }

   /* TODO: It might be useful to store the alignment in the image so it can be
    * checked (via an assert?) when setting
    * RGX_CR_TPU_TAG_CEM_4K_FACE_PACKING_EN, assuming this is where the
    * requirement comes from.
    */
   /*
    * G9P: an array's layer stride is the chain's size rounded to 64 bytes, to
    * 16 KiB past 16 KiB; the texture state's bit 125 says which (A9, PR #5)
    */
   {
      const struct pvr_device *g9p_device =
         container_of(image->vk.base.device, struct pvr_device, vk);

      if (PVR_HAS_FEATURE(&g9p_device->pdevice->dev_info, apple_g9p) &&
          image->vk.array_layers > 1 && image->memlayout == PVR_MEMLAYOUT_TWIDDLED) {
         plane->layer_size = align64(plane->layer_size, plane->layer_size >= 16384 ? 16384 : 64);
         plane->size = plane->layer_size * image->vk.array_layers;
         return;
      }
   }
   /*
    * G9P: the ZLS loads and stores whole 32x32 tiles, ISP_ZLS_PIXELS aligned to
    * 32 (g9p_zls_pixels()). A depth/stencil image with a side under 32 pixels
    * holds those whole tiles, or the store writes past it.
    */
   if (PVR_HAS_FEATURE(&cpp_device->pdevice->dev_info, apple_g9p) &&
       vk_format_is_depth_or_stencil(image->vk.format) && image->vk.mip_levels == 1) {
      const VkDeviceSize tiles = (VkDeviceSize)image->vk.samples * cpp *
                                 align(plane->physical_extent.width, 32) *
                                 align(plane->physical_extent.height, 32);

      plane->mip_levels[0].size = MAX2(plane->mip_levels[0].size, tiles);
      plane->layer_size = MAX2(plane->layer_size, tiles);
   }

   if (image->vk.array_layers > 1)
      plane->layer_size = align64(plane->layer_size, image->alignment);

   plane->size = plane->layer_size * image->vk.array_layers;
}

static void pvr_image_setup_mip_levels(struct pvr_image *image)
{
   VkDeviceSize offset = 0;
   for (uint8_t plane = 0; plane < image->plane_count; plane++) {
      pvr_image_plane_setup_mip_levels(image, plane);

      offset = align(offset, image->alignment);
      image->planes[plane].offset = offset;
      offset += image->planes[plane].size;
   }

   image->total_size = offset;
   /*
    * G9P: the stencil plane of D32F_S8 (pvr_image_plane_setup_mip_levels()),
    * at an aligned offset: the ZLS's stencil base is 16-byte aligned, and a
    * chain of levels ends at a 4-byte one (its stencil stored over the depth
    * plane's 1x1 level)
    */
   if (PVR_HAS_FEATURE(&container_of(image->vk.base.device, struct pvr_device, vk)
                           ->pdevice->dev_info,
                       apple_g9p) &&
       image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
      image->total_size = align64(image->total_size, 64) * 2;
}

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info);

static VkResult pvr_pick_modifier(const VkImageCreateInfo *pCreateInfo,
                                  unsigned pbe_stride_align,
                                  unsigned pitch_align,
                                  uint64_t *modifier,
                                  VkDeviceSize *offset)
{
   const VkImageDrmFormatModifierListCreateInfoEXT *mod_list =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT);

   const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
      vk_find_struct_const(
         pCreateInfo->pNext,
         IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);

   /* Only support LINEAR now */
   *modifier = DRM_FORMAT_MOD_INVALID;

   if (mod_list)
      for (unsigned i = 0; i < mod_list->drmFormatModifierCount; i++)
         if (mod_list->pDrmFormatModifiers[i] == DRM_FORMAT_MOD_LINEAR)
            *modifier = DRM_FORMAT_MOD_LINEAR;

   if (explicit_mod) {
      const uint32_t plane_count = vk_format_get_plane_count(pCreateInfo->format);
      const VkDeviceSize row_pitch = explicit_mod->pPlaneLayouts[0].rowPitch;

      if (explicit_mod->drmFormatModifier != DRM_FORMAT_MOD_LINEAR ||
          explicit_mod->drmFormatModifierPlaneCount != plane_count)
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
      /* every plane's rows must suit its texel size (NV12: R8, R8G8) */
      for (uint32_t p = 1; p < plane_count; p++) {
         const uint32_t pbpp = vk_format_get_blocksize(
            vk_format_get_plane_format(pCreateInfo->format, p));
         if (explicit_mod->pPlaneLayouts[p].rowPitch % (pbpp * pbe_stride_align) != 0 ||
             explicit_mod->pPlaneLayouts[p].offset < explicit_mod->pPlaneLayouts[0].offset)
            return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
      }
      const uint32_t bpp = vk_format_get_blocksize(
         vk_format_get_plane_format(pCreateInfo->format, 0));
      *modifier = explicit_mod->drmFormatModifier;

      /* A plane that starts inside the memory, such as a client's buffer
       * in a shared-memory pool: pvr_BindImageMemory2() maps from it.
       */
      *offset = explicit_mod->pPlaneLayouts[0].offset;

      /* The physical width is taken from the row pitch, in whole texels. */
      if (row_pitch % pitch_align != 0 || row_pitch % bpp != 0)
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;

      if (row_pitch < pCreateInfo->extent.width * bpp) {
         return VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT;
      }
   }

   return VK_SUCCESS;
}

VkResult pvr_CreateImage(VkDevice _device,
                         const VkImageCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;

#ifdef VK_USE_PLATFORM_ANDROID_KHR
   if (pvr_android_is_gralloc_image(pCreateInfo))
      return pvr_android_create_gralloc_image(_device,
                                              pCreateInfo,
                                              pAllocator,
                                              pImage);
#endif

   if (wsi_common_is_swapchain_image(pCreateInfo)) {
      return wsi_common_create_swapchain_image(&device->pdevice->wsi_device,
                                               pCreateInfo,
                                               pImage);
   }

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = pvr_image_init(device, pCreateInfo, image);
   if (result != VK_SUCCESS) {
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return vk_error(device, result);
   }

   *pImage = pvr_image_to_handle(image);

   return VK_SUCCESS;
}

void pvr_DestroyImage(VkDevice _device,
                      VkImage _image,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, _image);

   if (!image)
      return;

   pvr_image_fini(device, image);
   vk_image_destroy(&device->vk, pAllocator, &image->vk);
}

VkResult pvr_image_init(struct pvr_device *device,
                        const VkImageCreateInfo *pCreateInfo,
                        struct pvr_image *image)
{
   unsigned pbe_stride_align = get_pbe_stride_align(&device->pdevice->dev_info);
   PVR_G5P_HOOK(stride_align, device, pCreateInfo, pbe_stride_align)
   image->plane_count = vk_format_get_plane_count(image->vk.format);
   image->alignment = device->pdevice->ws->page_size;

   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      unsigned pitch_align =
         vk_format_get_blocksize(
            vk_format_get_plane_format(pCreateInfo->format, 0)) *
         pbe_stride_align;

      /* G9P: a linear colour image's row pitch is in 64-byte units, whatever
       * the texel size, so e.g. 8-byte texels need no 128-byte pitch.
       * Multi-planar imports keep the per-plane texel-size rule.
       */
      if (PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g9p) &&
          vk_format_get_plane_count(pCreateInfo->format) == 1 &&
          !vk_format_is_depth_or_stencil(pCreateInfo->format) &&
          !vk_format_is_compressed(pCreateInfo->format))
         pitch_align = 64;

      VkResult res = pvr_pick_modifier(pCreateInfo,
                                       pbe_stride_align,
                                       pitch_align,
                                       &image->vk.drm_format_mod,
                                       &image->import_offset);
      if (res != VK_SUCCESS)
         return res;

      assert(image->vk.drm_format_mod == DRM_FORMAT_MOD_LINEAR);
   }

   pvr_image_init_memlayout(device, image);
   /* G9P: a linear image's row pitch is in units of 64 bytes, whatever the texel size */
   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g9p) &&
       !vk_format_is_depth_or_stencil(image->vk.format) &&
       !vk_format_is_compressed(image->vk.format))
      pbe_stride_align = MAX2(pbe_stride_align, 64 / vk_format_get_blocksize(image->vk.format));
   pvr_image_init_physical_extent(image, pCreateInfo, pbe_stride_align);
   pvr_image_setup_mip_levels(image);
   /*
    * Imported multi-planar images (NV12 video frames): the planes sit where the
    * exporter put them, relative to plane 0 (bound at import_offset).
    */
   if (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT &&
       image->plane_count > 1) {
      const VkImageDrmFormatModifierExplicitCreateInfoEXT *explicit_mod =
         vk_find_struct_const(pCreateInfo->pNext,
                              IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT);
      if (explicit_mod) {
         VkDeviceSize end = 0;
         for (uint8_t p = 0; p < image->plane_count; p++) {
            image->planes[p].offset = explicit_mod->pPlaneLayouts[p].offset -
                                      explicit_mod->pPlaneLayouts[0].offset;
            end = MAX2(end, image->planes[p].offset + image->planes[p].size);
         }
         image->total_size = end;
      }
   }
   /* G5P: the A9's colour layouts (pvr_g5p_image.c) */
   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g5p))
      pvr_g5p_image_layout(image, pbe_stride_align);
   PVR_G5P_HOOK(ds_image, device, image)
   /* the A8: linear colour images run to whole tiles (pvr_g5p_tex.h) */
   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, apple_g4p))
      pvr_g5p_image_a8_tile_pad_image(image, pCreateInfo);
   return VK_SUCCESS;
}

/*
 * G9P: a four-sample image's memory as a one-sample image of twice its size.
 * Four samples are stored as a twiddled surface of twice the width and height,
 * each pixel's samples its 2x2 block (pvr_image_plane_setup_mip_levels() gives
 * the level samples * pitch * height bytes; g9p_pack_view_plane() samples it as
 * that 2Wx2H texture). @alias was made by pvr_image_init() from a one-sample
 * create info of twice @src's width and height, the format of the view, one
 * level and one layer; it is laid out again here as twiddled (pvr_image_init()
 * makes such an image linear on G9P) and pointed at layer @layer of @src. It
 * takes no vma of its own: @src's memory must outlive it. False when the
 * layouts would not match, the alias then unusable.
 */
bool pvr_image_g9p_alias_samples(struct pvr_image *alias,
                                 const struct pvr_image *src,
                                 uint32_t layer)
{
   if (src->vk.samples != VK_SAMPLE_COUNT_4_BIT || src->vk.mip_levels != 1 ||
       src->memlayout != PVR_MEMLAYOUT_TWIDDLED || src->plane_count != 1 ||
       alias->plane_count != 1 || alias->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       alias->vk.mip_levels != 1 || alias->vk.array_layers != 1 ||
       alias->vk.extent.width != 2 * src->vk.extent.width ||
       alias->vk.extent.height != 2 * src->vk.extent.height ||
       layer >= src->vk.array_layers || !pvr_image_addr_peek(src).addr)
      return false;

   alias->memlayout = PVR_MEMLAYOUT_TWIDDLED;
   /* the twiddled path reads no create info (only a linear DRM modifier image's does) */
   pvr_image_init_physical_extent(alias, NULL, 1);
   pvr_image_setup_mip_levels(alias);

   const struct pvr_image_plane *a = &alias->planes[0], *s = &src->planes[0];

   if (a->physical_extent.width != 2 * s->physical_extent.width ||
       a->physical_extent.height != 2 * s->physical_extent.height ||
       a->mip_levels[0].size != s->mip_levels[0].size ||
       a->mip_levels[0].offset != 0 || s->mip_levels[0].offset != 0 ||
       a->offset != 0 || s->offset != 0)
      return false;

   alias->vma = NULL;
   alias->import_offset = 0;
   /* the alias reads @src's memory: back @src now if it is lazily backed */
   alias->dev_addr_ = PVR_DEV_ADDR_OFFSET(pvr_image_addr(src), (uint64_t)layer * s->layer_size);
   return true;
}

void pvr_image_fini(struct pvr_device *device, struct pvr_image *image)
{
   if (unlikely(device->bo_log))
      pvr_bo_log_unbind(device, image);

   if (image->vma && image->lazy_device && !p_atomic_read(&image->lazy_backed)) {
      /* PVR_MEM_LAZY_ZLS: only the address range was reserved */
      p_atomic_add(&device->mem_cut.lazy_bound_bytes, -(int64_t)image->lazy_size);
      device->ws->ops->heap_free(image->vma);
   } else if (image->vma) {
      if (image->lazy_device) {
         p_atomic_add(&device->mem_cut.lazy_bound_bytes, -(int64_t)image->lazy_size);
         p_atomic_add(&device->mem_cut.lazy_backed_bytes, -(int64_t)image->lazy_size);
      }
      pvr_unbind_memory(device, image->vma);
   }
   image->vma = NULL;
   image->lazy_device = NULL;
}

/* PVR_MEM_LAZY_ZLS. The kernel gives a BO its pages at its first VM_MAP (or
 * CPU fault), not at CREATE_BO. A depth/stencil attachment that every render
 * clears and discards (WebRender's 1024x512 picture-cache tile depth: 4 MiB
 * each with the ZLS square pad) never needs memory: the ZLS neither loads
 * nor stores it (ZLSCTL zloaden/zstoreen/sloaden/sstoreen 0). Its address
 * range is reserved at bind so the address never changes; the VM_MAP waits
 * for the first use that reads or writes the memory:
 *  - a render whose ZLS loads or stores it (pvr_arch_render_job_submit());
 *  - a descriptor of a view of it (pvr_arch_descriptor_set.c);
 *  - an internal texture state of a view of it (pvr_setup_texture_state_words());
 *  - every other reader of the address (pvr_image_addr()): transfers, clears,
 *    copies, resolves and the CPU transfer path.
 * Vulkan's VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT is the app-visible form of
 * the same idea; this needs no app opt-in because nothing observable changes:
 * the memory is the same BO, CPU maps see the same pages.
 */
static bool pvr_image_lazy_qualifies(const struct pvr_device *device,
                                     const struct pvr_image *image,
                                     const struct pvr_device_memory *mem,
                                     bool swapchain)
{
   return device->mem_cut.lazy_zls && !swapchain &&
          !mem->vk.import_handle_type && !mem->vk.export_handle_types &&
          !image->vk.external_handle_types &&
          image->vk.tiling == VK_IMAGE_TILING_OPTIMAL &&
          image->import_offset == 0 && image->plane_count == 1 &&
          vk_format_is_depth_or_stencil(image->vk.format);
}

static VkResult pvr_image_bind_lazy(struct pvr_device *device,
                                    struct pvr_image *image,
                                    struct pvr_device_memory *mem,
                                    VkDeviceSize offset)
{
   const uint64_t page = device->heaps.general_heap->page_size;
   const VkDeviceSize size = image->total_size;
   struct pvr_winsys_vma *vma;
   VkResult result;

   assert(offset % image->alignment == 0);
   assert(offset < mem->bo->size);
   result = device->ws->ops->heap_alloc(device->heaps.general_heap,
                                        size + (offset & (page - 1)),
                                        image->alignment,
                                        &vma);
   if (result != VK_SUCCESS)
      return result;

   image->vma = vma;
   image->dev_addr_ = PVR_DEV_ADDR_OFFSET(vma->dev_addr, offset & (page - 1));
   image->lazy_bo = mem->bo;
   image->lazy_offset = offset;
   image->lazy_size = size;
   image->lazy_backed = 0;
   image->lazy_device = device;
   p_atomic_add(&device->mem_cut.lazy_bound_bytes, (int64_t)size);
   return VK_SUCCESS;
}

VkResult pvr_image_ensure_backed(const struct pvr_image *cimage)
{
   struct pvr_image *image = (struct pvr_image *)cimage;
   struct pvr_device *device = image->lazy_device;
   VkResult result = VK_SUCCESS;

   if (!device || p_atomic_read(&image->lazy_backed))
      return VK_SUCCESS;

   simple_mtx_lock(&device->mem_cut.lazy_lock);
   if (!image->lazy_backed) {
      pvr_dev_addr_t addr;

      result = device->ws->ops->vma_map(image->vma,
                                        image->lazy_bo,
                                        image->lazy_offset,
                                        image->lazy_size,
                                        &addr);
      if (result == VK_SUCCESS) {
         assert(addr.addr == image->dev_addr_.addr);
         /* the CPU transfers find the memory by device address */
         simple_mtx_lock(&device->g9p_vmas.lock);
         util_dynarray_append_typed(&device->g9p_vmas.vmas,
                                    struct pvr_winsys_vma *,
                                    image->vma);
         simple_mtx_unlock(&device->g9p_vmas.lock);
         p_atomic_add(&device->mem_cut.lazy_backed_bytes,
                      (int64_t)image->lazy_size);
         p_atomic_set(&image->lazy_backed, 1);
      } else {
         mesa_loge("pvr: mapping a lazily backed %ux%u %s image "
                   "(%" PRIu64 " bytes) into the GPU failed (%d)",
                   image->vk.extent.width, image->vk.extent.height,
                   vk_Format_to_str(image->vk.format),
                   (uint64_t)image->lazy_size, result);
      }
   }
   simple_mtx_unlock(&device->mem_cut.lazy_lock);

   return result;
}

void pvr_image_back_or_lose(const struct pvr_image *image)
{
   if (pvr_image_ensure_backed(image) != VK_SUCCESS)
      vk_device_set_lost(&image->lazy_device->vk,
                         "no GPU mapping for a lazily backed image");
}

/* clang-format off */
/* Consider a 4 page buffer object.
 *   _________________________________________
 *  |         |          |         |          |
 *  |_________|__________|_________|__________|
 *                  |
 *                  \__ offset (0.5 page size)
 *
 *                  |___size(2 pages)____|
 *
 *            |__VMA size required (3 pages)__|
 *
 *                  |
 *                  \__ returned dev_addr = vma + offset % page_size
 *
 *   VMA size = align(size + offset % page_size, page_size);
 *
 *   Note: the above handling is currently divided between generic
 *   driver code and winsys layer. Given are the details of how this is
 *   being handled.
 *   * As winsys vma allocation interface does not have offset information,
 *     it can not calculate the extra size needed to adjust for the unaligned
 *     offset. So generic code is responsible for allocating a VMA that has
 *     extra space to deal with the above scenario.
 *   * Remaining work of mapping the vma to bo is done by vma_map interface,
 *     as it contains offset information, we don't need to do any adjustments
 *     in the generic code for this part.
 *
 *  TODO: Look into merging heap_alloc and vma_map into single interface.
 */
/* clang-format on */

VkResult pvr_BindImageMemory2(VkDevice _device,
                              uint32_t bindInfoCount,
                              const VkBindImageMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   uint32_t i;

   for (i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(pvr_device_memory, mem, pBindInfos[i].memory);
      VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);
      VkDeviceSize offset = pBindInfos[i].memoryOffset;
      VkResult result;

/* Android swapchains come from the platform loader, not Mesa WSI. */
#if defined(PVR_USE_WSI_PLATFORM) && !defined(VK_USE_PLATFORM_ANDROID_KHR)
      const VkBindImageMemorySwapchainInfoKHR *swapchain_info =
         vk_find_struct_const(pBindInfos[i].pNext,
                              BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR);

      if (swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE) {
         VkDeviceMemory _swapchain_memory =
            wsi_common_get_memory(swapchain_info->swapchain,
                                  swapchain_info->imageIndex);
         VK_FROM_HANDLE(pvr_device_memory, swapchain_memory, _swapchain_memory);

         mem = swapchain_memory;
         offset = 0;
      }
#endif

#ifdef VK_USE_PLATFORM_ANDROID_KHR
      if (!mem && image->vk.android_deferred_create_info) {
         VkDeviceMemory anb_memory;

         result =
            pvr_android_get_wsi_memory(device, &pBindInfos[i], &anb_memory);
         if (result != VK_SUCCESS)
            return result;

         mem = pvr_device_memory_from_handle(anb_memory);
         offset = 0;
      }
#endif

      bool swapchain_bound = false;
#if defined(PVR_USE_WSI_PLATFORM) && !defined(VK_USE_PLATFORM_ANDROID_KHR)
      swapchain_bound = swapchain_info && swapchain_info->swapchain != VK_NULL_HANDLE;
#endif
      if (pvr_image_lazy_qualifies(device, image, mem, swapchain_bound)) {
         result = pvr_image_bind_lazy(device, image, mem, offset);
      } else {
         result = pvr_bind_memory(device,
                                  mem,
                                  offset,
                                  image->import_offset + image->total_size,
                                  image->alignment,
                                  &image->vma,
                                  &image->dev_addr_);
         if (result == VK_SUCCESS)
            image->dev_addr_ =
               PVR_DEV_ADDR_OFFSET(image->dev_addr_, image->import_offset);
      }
      if (result != VK_SUCCESS) {
         while (i--) {
            VK_FROM_HANDLE(pvr_image, image, pBindInfos[i].image);

            pvr_image_fini(device, image);
         }

         return result;
      }
      if (unlikely(device->bo_log))
         pvr_bo_log_image(device, image, mem, offset);
   }

   return VK_SUCCESS;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout)
{
   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, subresource->aspectMask);
   const struct pvr_mip_level *mip_level =
      &plane->mip_levels[subresource->mipLevel];

   layout->offset = plane->offset +
                    subresource->arrayLayer * plane->layer_size +
                    mip_level->offset;
   layout->rowPitch = mip_level->pitch;
   layout->depthPitch = mip_level->pitch * mip_level->height_pitch;
   /* G9P: slices are layers (pvr_image_plane_setup_mip_levels()) */
   if (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED &&
       PVR_HAS_FEATURE(&container_of(image->vk.base.device, struct pvr_device, vk)
                           ->pdevice->dev_info,
                       apple_g9p))
      layout->depthPitch = plane->layer_size;
   layout->arrayPitch = plane->layer_size;
   layout->size = mip_level->size;
   PVR_G5P_HOOK(slice_pitch, image, layout)
}

void pvr_GetImageSubresourceLayout2(VkDevice device,
                                    VkImage _image,
                                    const VkImageSubresource2 *pSubresource,
                                    VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_image, image, _image);
   PVR_G5P_HOOK(shm_layout_public, image, pSubresource, pLayout)
   pvr_get_image_subresource_layout(image,
                                    &pSubresource->imageSubresource,
                                    &pLayout->subresourceLayout);
}

void pvr_GetDeviceImageSubresourceLayout(
   VkDevice _device,
   const VkDeviceImageSubresourceInfo *pInfo,
   VkSubresourceLayout2 *pLayout)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image image = { 0 };

   vk_image_init(&device->vk, &image.vk, pInfo->pCreateInfo);
   (void)pvr_image_init(device, pInfo->pCreateInfo, &image);

   pvr_GetImageSubresourceLayout2(_device,
                                  pvr_image_to_handle(&image),
                                  pInfo->pSubresource,
                                  pLayout);

   pvr_image_fini(device, &image);
   vk_image_finish(&image.vk);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_csb.h"

static unsigned get_pbe_stride_align(const struct pvr_device_info *dev_info)
{
   /*
    * G9P: the image state holds the row pitch in 64-byte units (orchard
    * the A10 notes' RENDER.md "Render target captures"): 16 pixels at 4 bytes
    */
   if (PVR_HAS_FEATURE(dev_info, apple_g9p))
      return 16;
   return PVR_HAS_FEATURE(dev_info, pbe_stride_align_1pixel)
             ? 1
             : ROGUE_PBESTATE_REG_WORD0_LINESTRIDE_UNIT_SIZE;
}
