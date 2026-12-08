/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P): image memory and the sample counts the device
 * reports.
 *
 * Colour images (lane b; the A9 ICD's image_layout()/twiddled_layout()):
 * Apple's image state takes a linear layout for plain 2D only, so the A9
 * twiddles exactly the images that need it:
 *  - mip chains, cube-compatible images, sampled arrays, compressed
 *    formats and 3D images are twiddled: Morton order with y in bit 0 over
 *    each level's own extent padded to powers of two, levels back to back
 *    from the image base, each the power-of-two level-0 extent shifted
 *    (upstream's twiddled levels, unchanged);
 *  - a layer of an array or cube is, when the image has levels, the whole 2D
 *    chain down to 1x1, rounded to 64 bytes, or to 16 KiB from 16 KiB up:
 *    the A9 derives the layer pitch from the level-0 size, the has-levels bit
 *    and the big-layer bit of the image state alone (device 2026-11-04,
 *    formats l-arr-npot: a 12x10 3-level array reads layer 1 at 1408 =
 *    the 5-level chain's 1364 rounded, not 1344; Apple's getMipmapSize);
 *  - a 3D image is a 2D array of its slices (the same device run: 8x8x8
 *    reads (4,0,0) at element 32 of slice 0, and level 1 at 64 elements, one
 *    slice's 2D chain; Apple's getLevelOffset has no depth term and
 *    agxsTwiddle3DAddressCommon steps slice z by the layer pitch): one
 *    slice's 2D levels, slice z of every level z layer pitches on. It keeps
 *    memlayout 3DTWIDDLED (upstream's view setup wants it); the transfers
 *    take each slice as a 2D-twiddled surface one layer pitch on
 *    (PVR_G5P_HOOK_slice_pitch, PVR_G5P_HOOK_transfer_slice);
 *  - every other optimal 2D colour image is linear, its rows a multiple of
 *    64 bytes (pvr_image_init()'s stride alignment on G5P). The G5P render
 *    path writes only linear colour targets, as the ICD's desktop did.
 *
 * Depth/stencil and 4-sample images (lane c): the ZLS stores each
 * depth/stencil plane in its twiddled order over a power-of-two square of
 * 32-pixel tiles, and the stencil plane after the depth plane
 * (pvr_g5p_ds_layout()), so a depth/stencil image takes exactly that; a
 * 4-sample colour image is the PBE's 2D-multisample surface, 16 bytes a pixel
 * over power-of-two sides (pvr_g5p_msaa_layout()). pvr_image_init()'s G5P hook
 * calls pvr_g5p_ds_image_layout() after upstream's own layout.
 */

#include "util/u_math.h"
#include "vk_format.h"
#include "vk_physical_device.h"

#include "pvr_g5p_ds.h"
#include "pvr_g5p_msaa.h"
#include "pvr_g5p_tex.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "g5p/g5p_usc.h"
#include "vk_util.h"

bool pvr_g5p_image_a8_linear;
bool pvr_g5p_image_a9_pot_twiddle;
bool pvr_g5p_image_a8_tile_pad;

/*
 * The A8: a linear colour image's memory runs to whole 32-row tiles, and to the end of the last tile's columns.
 * Its rows, pitch and layout stay as they are; only the size grows. Apple sizes a one-level 800x600 texture this
 * way (a8-passcap tex_npot1: allocatedSize 1945600 = 3200 bytes x 608 rows, 600 rounded up to 32 [or 16]). A
 * 640x1136 swapchain image (1136 = 35.5 tiles) was exactly 640 x 1136 x 4 bytes, and vkmark on Wayland at that
 * size faulted on a fragment write just past a BO; a store of the whole last tile row would write 16 rows past
 * the image. Images bound to imported memory (an explicit modifier, or an external image without a modifier)
 * keep their exact size: the exporter sized the memory.
 */
void
pvr_g5p_image_a8_tile_pad_image(struct pvr_image *image, const VkImageCreateInfo *create_info)
{
   const struct pvr_image_plane *plane = &image->planes[0];
   const struct pvr_mip_level *level = &plane->mip_levels[0];

   if (!pvr_g5p_image_a8_tile_pad || image->memlayout != PVR_MEMLAYOUT_LINEAR || image->plane_count != 1 ||
       image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.mip_levels != 1 || image->vk.array_layers != 1 ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT || !vk_format_is_color(image->vk.format) ||
       vk_format_is_compressed(image->vk.format) || !level->pitch ||
       vk_find_struct_const(create_info->pNext, IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT) ||
       (image->vk.external_handle_types && image->vk.tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT))
      return;

   const unsigned cpp = vk_format_get_blocksize(image->vk.format);
   const uint32_t row_px = level->pitch / cpp;
   const VkDeviceSize start = plane->offset + level->offset;
   const VkDeviceSize natural = start + (VkDeviceSize)level->pitch * image->vk.extent.height;
   const VkDeviceSize end = start + (VkDeviceSize)level->pitch * align(image->vk.extent.height, 32) +
                            (VkDeviceSize)(align(row_px, 32) - row_px) * cpp;

   if (end <= natural)
      return;
   image->total_size = MAX2(image->total_size, align64(end, image->alignment));
}

void
pvr_g5p_image_layout(struct pvr_image *image, unsigned stride_align)
{
   struct pvr_image_plane *plane = &image->planes[0];
   const VkDeviceSize alignment = image->alignment;

   const bool is3d = image->vk.image_type == VK_IMAGE_TYPE_3D && image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED;

   if (image->plane_count != 1 || (image->vk.image_type != VK_IMAGE_TYPE_2D && !is3d) ||
       image->vk.samples != VK_SAMPLE_COUNT_1_BIT || vk_format_is_depth_or_stencil(image->vk.format) ||
       (!is3d && image->memlayout != PVR_MEMLAYOUT_TWIDDLED))
      return;

   const bool twiddled = is3d || image->vk.mip_levels > 1 ||
                         (image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
                         (image->vk.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) ||
                         (image->vk.array_layers > 1 && (image->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) ||
                         vk_format_is_compressed(image->vk.format) ||
                         /* The A8 twiddles single-level colour images as Metal does: every A8 colour target
                          * Apple's captures show is twiddled (a8-passcap base, load, mrt2: PBE memlayout 1), and
                          * the A8's LOAD background is captured for a twiddled target only, so a linear one-level
                          * target (Zink's GL textures and renderbuffers) could not be drawn twice. Images shared
                          * outside the driver stay linear. */
                         (g5p_usc_g4p && !image->vk.external_handle_types &&
                          /* a single-level image whose sides are not both powers of two
                           * stays linear, as on the A9, instead of padding each side to a power of two (the A8
                           * renders, LOADs and samples linear colour images: shared buffers take that path) */
                          !(pvr_g5p_image_a8_linear && (!util_is_power_of_two_nonzero(image->vk.extent.width) ||
                                                        !util_is_power_of_two_nonzero(image->vk.extent.height)))) ||
                         /* The A9 twiddles a single-level colour image whose sides are both powers of two, as
                          * Metal does (Apple's 64x64 targets are twiddled) and as the A8 does above: the padded
                          * size is the image's own, so it costs no memory. Other sizes stay linear, as Apple
                          * keeps a one-level non-power-of-two texture, and so do images shared outside the
                          * driver. */
                         (pvr_g5p_image_a9_pot_twiddle && !image->vk.external_handle_types &&
                          util_is_power_of_two_nonzero(image->vk.extent.width) &&
                          util_is_power_of_two_nonzero(image->vk.extent.height));

   if (!twiddled) {
      const unsigned cpp = vk_format_get_blocksize(image->vk.format);
      struct pvr_mip_level *level = &plane->mip_levels[0];

      image->memlayout = PVR_MEMLAYOUT_LINEAR;
      plane->physical_extent = image->vk.extent;
      plane->physical_extent.width = align(plane->physical_extent.width, stride_align);
      level->pitch = cpp * plane->physical_extent.width;
      level->height_pitch = plane->physical_extent.height;
      level->size = (VkDeviceSize)level->pitch * level->height_pitch;
      level->offset = 0;
      plane->layer_size = level->size;
      if (image->vk.array_layers > 1)
         plane->layer_size = align64(plane->layer_size, alignment);
   } else {
      const unsigned cpp = vk_format_get_blocksize(image->vk.format);
      const unsigned bw = vk_format_get_blockwidth(image->vk.format), bh = vk_format_get_blockheight(image->vk.format);
      const uint32_t pw = util_next_power_of_two(image->vk.extent.width);
      const uint32_t ph = util_next_power_of_two(image->vk.extent.height);
      /* the levels a layer holds: the whole chain when the image has levels */
      uint32_t chain = image->vk.mip_levels > 1 ? util_logbase2(MAX2(pw, ph)) + 1 : 1;
      /* a compressed image's chain counts the levels of its own size, not of the power-of-two size: the
       * layer stride of an ASTC 10x10 130x130 array is eight levels (one more single-block level put layer 1
       * past where the A9 reads it) */
      if (image->vk.mip_levels > 1 && vk_format_is_compressed(image->vk.format))
         chain = util_logbase2(MAX2(image->vk.extent.width, image->vk.extent.height)) + 1;
      VkDeviceSize size = 0, own = 0;

      /* Blocks other than 4x4 (ASTC 5x4..12x12): each level's block grid is a
       * power of two per side, pow2(ceil(level / block)), as AGXMetalA9's
       * TextureGen2 lays them out (0x207dbfe4c: ceil(width / bw), then the
       * next power of two, per plane level) and as the Morton order needs (a
       * 7-block side is addressed as 8: g5p_twiddle2d()). Upstream's level
       * offsets minify the block count instead, so these images take their
       * offsets from here. 4x4 grids are already powers of two (or one block):
       * ETC2/EAC and ASTC 4x4 keep upstream's offsets, which are the same. */
      const bool pow2_blocks = vk_format_is_compressed(image->vk.format) && (bw != 4 || bh != 4);
      for (uint32_t l = 0; l < MAX2(chain, image->vk.mip_levels); l++) {
         uint32_t ew = DIV_ROUND_UP(u_minify(pw, l), bw), eh = DIV_ROUND_UP(u_minify(ph, l), bh);
         if (pow2_blocks) {
            /* Per side: a power-of-two block side (4, 8) divides the power-of-two texel side; any other
             * block side (5, 6, 10, 12) takes the next power of two of ceil(level side / block side), the
             * level side minified from the image's own size. Found on the device: ASTC 5x4..8x6 sRGB copies
             * and samples at levels >= 1 matched only this (152 GLES3.1 cases), and no linear case changed. */
            ew = util_is_power_of_two_nonzero(bw) ? DIV_ROUND_UP(u_minify(pw, l), bw)
                                                  : util_next_power_of_two(DIV_ROUND_UP(u_minify(image->vk.extent.width, l), bw));
            eh = util_is_power_of_two_nonzero(bh) ? DIV_ROUND_UP(u_minify(ph, l), bh)
                                                  : util_next_power_of_two(DIV_ROUND_UP(u_minify(image->vk.extent.height, l), bh));
         }
         const VkDeviceSize level_size = (VkDeviceSize)cpp * ew * eh;

         if (pow2_blocks && l < image->vk.mip_levels) {
            struct pvr_mip_level *level = &plane->mip_levels[l];

            level->pitch = cpp * ew;
            level->height_pitch = eh;
            level->size = level_size;
            level->offset = own;
         }
         if (is3d && l < image->vk.mip_levels) {
            /* a 3D image's levels are one slice's: upstream's 3DTWIDDLED levels hold every slice */
            struct pvr_mip_level *level = &plane->mip_levels[l];

            level->pitch = cpp * ew;
            level->height_pitch = eh;
            level->size = level_size;
            level->offset = own;
         }
         if (l < chain)
            size += level_size;
         if (l < image->vk.mip_levels)
            own += level_size;
      }
      plane->layer_size = image->vk.array_layers > 1 || is3d
                             ? align64(size, size >= PVR_G5P_IMAGE_BIG_LAYER ? PVR_G5P_IMAGE_BIG_LAYER : 64)
                             : own;
      /* The A8 (a Rogue TPU) steps a 2D array's layers and a cube's faces by the chain's size rounded up to 4 KiB:
       * AGXMetalA8's texture size (iOS 12.4, sub_1a13cfb68) rounds one face's or layer's chain to 0x1000 and
       * multiplies by 6 for a cube (by the layer count for an array of two or more), Rogue's CEM 4K face packing */
      if (g5p_usc_g4p && image->vk.array_layers > 1 && !is3d)
         plane->layer_size = align64(size, 4096);
   }
   plane->size = plane->layer_size * (is3d ? image->vk.extent.depth : image->vk.array_layers);
   plane->offset = 0;
   image->total_size = plane->size;
}

bool
pvr_g5p_ds_sampled_chain(const struct pvr_image *image, struct pvr_g5p_ds_chain *chain)
{
   const struct pvr_g5p_ds_format *f = pvr_g5p_ds_format(image->vk.format);
   return f && f->depth && image->vk.image_type == VK_IMAGE_TYPE_2D && image->vk.tiling == VK_IMAGE_TILING_OPTIMAL &&
      image->vk.samples == 1 && (image->vk.usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
      (image->vk.mip_levels > 1 || image->vk.array_layers > 1) &&
      pvr_g5p_ds_chain_plan(image->vk.extent.width, image->vk.extent.height,
         image->vk.mip_levels, image->vk.array_layers, f->depth_bytes, f->stencil, chain);
}

void
pvr_g5p_ds_image_layout(struct pvr_image *image)
{
   struct pvr_g5p_ds_plane zls;
   uint64_t layer = 0;
   struct pvr_g5p_ds_chain chain;
   if (pvr_g5p_ds_sampled_chain(image, &chain)) {
      struct pvr_image_plane *plane = &image->planes[0];
      const struct pvr_g5p_ds_format *f = pvr_g5p_ds_format(image->vk.format);
      for (unsigned l=0;l<image->vk.mip_levels;l++) {
         unsigned w=u_minify(util_next_power_of_two(image->vk.extent.width),l);
         unsigned h=u_minify(util_next_power_of_two(image->vk.extent.height),l);
         plane->mip_levels[l].offset=chain.level[l];
         plane->mip_levels[l].pitch=w*f->depth_bytes;
         plane->mip_levels[l].height_pitch=h;
         plane->mip_levels[l].size=(uint64_t)w*h*f->depth_bytes;
      }
      plane->layer_size=chain.layer;
      plane->size=chain.size;
      image->total_size=align64(plane->offset+chain.size,image->alignment);
      return;
   }

   if (image->vk.tiling != VK_IMAGE_TILING_OPTIMAL || image->plane_count != 1 || image->vk.mip_levels != 1)
      return;
   struct pvr_image_plane *plane = &image->planes[0];
   if (pvr_g5p_ds_layout(image->vk.format, image->vk.extent.width, image->vk.extent.height, image->vk.samples,
                         &zls)) {
      /* The ZLS planes are the image's whole memory: the ZLS loads and
       * stores them, the texture state samples them in place
       * (pvr_g5p_ds_texture_plane()), and the formats have no transfer
       * features (pvr_g5p_ds_format_features()), so nothing addresses
       * upstream's layout. That layout takes D32F_S8 as 8 bytes a texel
       * over each side's power of two: 32 MiB for a 2048x1536 panel, where
       * the depth and stencil planes take 16 + 4 MiB (Hyprland's per-monitor
       * GL DEPTH24_STENCIL8 texture, which Zink makes D32F_S8). */
      plane->layer_size = zls.size;
      plane->size = zls.size * image->vk.array_layers;
      image->total_size = align64(plane->offset + plane->size, image->alignment);
      return;
   }
   if (image->vk.samples == VK_SAMPLE_COUNT_4_BIT && vk_format_is_color(image->vk.format))
      layer = pvr_g5p_msaa_layout(image->vk.extent.width, image->vk.extent.height,
                                  vk_format_get_blocksize(image->vk.format));
   if (!layer)
      return;
   plane->layer_size = MAX2(plane->layer_size, layer);
   plane->size = MAX2(plane->size, plane->layer_size * image->vk.array_layers);
   image->total_size = MAX2(image->total_size, align64(plane->offset + plane->size, image->alignment));
}

/*
 * The device's sample counts: 1 and 4 for every framebuffer kind; sampled and storage images keep one sample
 * (sampling a 4-sample image is not built: no 2D-multisample texture state
 * was captured). Upstream's Rogue limits offer 4 everywhere.
 */
void
pvr_g5p_msaa_limits(struct pvr_physical_device *pdevice, struct vk_properties *p)
{
   /* the A7 (G3): no multisampled renders yet (they are refused and skipped), so one sample:
    * GL then exposes no MSAA and no client asks for samples it would lose */
   const VkSampleCountFlags fb = PVR_HAS_FEATURE(&pdevice->dev_info, apple_g3) ? VK_SAMPLE_COUNT_1_BIT
                                                                               : pvr_g5p_msaa_sample_counts();

   p->framebufferColorSampleCounts = fb;
   p->framebufferDepthSampleCounts = fb;
   p->framebufferStencilSampleCounts = fb;
   p->framebufferNoAttachmentsSampleCounts = fb;
   p->framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   /* 4-sample colour images are sampled (texelFetch of a 2D multisample texture,
    * pvr_arch_g5p_tex.c's 2Wx2H view state and the compiler's txf_ms lowering) */
   p->sampledImageColorSampleCounts = fb;
   p->sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   p->sampledImageDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   p->sampledImageStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT;
   p->storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT;
}

/*
 * An image format's sample counts: 4 as well only for what a 4x pass
 * renders (our ICD's rule): a 2D optimal colour attachment of 4-byte
 * samples, or one of the depth/stencil formats the ZLS keeps on chip, not
 * used as a storage image, nor as a sampled depth/stencil image. Upstream's Rogue answer is every count up to 8.
 */
void
pvr_g5p_msaa_image_samples(struct pvr_physical_device *pdevice, const VkPhysicalDeviceImageFormatInfo2 *info,
                           VkImageTiling tiling, VkImageFormatProperties *props)
{
   const VkImageUsageFlags attach = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
   /* Vulkan bounds sampleCounts by the framebuffer, sampled and storage limits of the usage; input
    * attachments have no limit of their own and do not change the 4x layout. Multisample subpass
    * reads stay refused by the compiler (tex_shape_refusal()). */
   const VkImageUsageFlags read = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
   const bool format_ok = pvr_g5p_ds_format(info->format) ||
                          (vk_format_is_color(info->format) && !vk_format_is_compressed(info->format) &&
                           !vk_format_is_int(info->format) && vk_format_get_blocksize(info->format) == 4);
   /* a 4-sample colour attachment may also be sampled (its view is the 2Wx2H twiddled texture of
    * its samples, pvr_arch_g5p_tex.c); sampled depth/stencil and storage images stay 1x */
   const VkImageUsageFlags colour_read = vk_format_is_color(info->format) ? VK_IMAGE_USAGE_SAMPLED_BIT : 0;
   const bool four = tiling == VK_IMAGE_TILING_OPTIMAL &&
                     info->type == VK_IMAGE_TYPE_2D && !(info->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
                     (info->usage & attach) && !(info->usage & read & ~colour_read) && format_ok;

   props->sampleCounts &= four && !PVR_HAS_FEATURE(&pdevice->dev_info, apple_g3)
                             ? VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT
                             : VK_SAMPLE_COUNT_1_BIT;
}

/*
 * Whether the PBE resolves a colour attachment at the end of each tile:
 * 4 samples of a 4-byte, non-integer colour format, averaged (Apple's
 * msaa4-resolve, exact on the A9 with our ICD: (sum + 2) / 4 per byte).
 * Upstream decides this with gs_rta_support, which the A9 lacks, and would
 * store every 4x attachment for a transfer resolve instead.
 */
bool
pvr_g5p_msaa_pbe_resolvable(VkFormat format, uint32_t samples, VkResolveModeFlagBits mode)
{
   return samples == VK_SAMPLE_COUNT_4_BIT && mode == VK_RESOLVE_MODE_AVERAGE_BIT && vk_format_is_color(format) &&
          !vk_format_is_int(format) && !vk_format_is_compressed(format) && vk_format_get_blocksize(format) == 4;
}
