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

#ifndef PVR_IMAGE_H
#define PVR_IMAGE_H

#include <stdint.h>

#include "util/macros.h"
#include "util/u_atomic.h"
#include "vk_image.h"

#include "pvr_common.h"
#include "pvr_geom_hazard.h"
#include "pvr_types.h"

#define PVR_MAX_PLANE_COUNT 3

struct pvr_device;

struct pvr_mip_level {
   /* Offset of the mip level in bytes */
   uint32_t offset;

   /* Aligned mip level size in bytes */
   uint32_t size;

   /* Aligned row length in bytes */
   uint32_t pitch;

   /* Aligned height in bytes */
   uint32_t height_pitch;
};

struct pvr_image_plane {
   /* Derived and other state */
   VkExtent3D physical_extent;

   VkDeviceSize layer_size;
   VkDeviceSize size;
   VkDeviceSize offset;

   struct pvr_mip_level mip_levels[14];
};

struct pvr_image {
   struct vk_image vk;

   /* vma this image is bound to */
   struct pvr_winsys_vma *vma;

   /* Device address the image is mapped to in device virtual address space.
    * Read it with pvr_image_addr(), which gives a lazily backed image its
    * pages first, or with pvr_image_addr_peek() where the address is only
    * compared, logged or baked into state whose GPU use backs it elsewhere.
    */
   pvr_dev_addr_t dev_addr_;

   /* PVR_MEM_LAZY_ZLS (G5P): a depth/stencil image whose memory is not yet
    * mapped into the GPU. Its address range is reserved (vma, dev_addr_), its
    * memory gets VM_MAPped, and so its pages, at the first use that reads or
    * writes it: a ZLS load or store, a descriptor, a transfer or any other
    * pvr_image_addr() reader. A render that neither loads nor stores it never
    * touches its memory.
    */
   struct pvr_device *lazy_device;
   struct pvr_winsys_bo *lazy_bo;
   VkDeviceSize lazy_offset;
   VkDeviceSize lazy_size;
   uint32_t lazy_backed;

   enum pvr_memlayout memlayout;

   VkDeviceSize alignment;
   VkDeviceSize total_size;

   /* Imported with an explicit DRM format modifier layout: where the image
    * starts in the memory it is bound to, past the bind offset.
    */
   VkDeviceSize import_offset;

   uint8_t plane_count;
   struct pvr_image_plane planes[PVR_MAX_PLANE_COUNT];
};

/* Gets the first plane and asserts we only have one plane. For use in areas
 * where we never want to deal with multiplanar images.
 */
static inline struct pvr_image_plane *pvr_single_plane(struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline const struct pvr_image_plane *
pvr_single_plane_const(const struct pvr_image *image)
{
   assert(image->plane_count == 1);
   return &image->planes[0];
}

static inline struct pvr_image_plane *
pvr_plane_from_aspect(struct pvr_image *image, VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

static inline const struct pvr_image_plane *
pvr_plane_from_aspect_const(const struct pvr_image *image,
                            VkImageAspectFlags aspect)
{
   switch (aspect) {
   case VK_IMAGE_ASPECT_COLOR_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT:
   case VK_IMAGE_ASPECT_STENCIL_BIT:
   case VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT:
      return pvr_single_plane_const(image);
   case VK_IMAGE_ASPECT_PLANE_0_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT:
      return &image->planes[0];
   case VK_IMAGE_ASPECT_PLANE_1_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_1_BIT_EXT:
      return &image->planes[1];
   case VK_IMAGE_ASPECT_PLANE_2_BIT:
   case VK_IMAGE_ASPECT_MEMORY_PLANE_2_BIT_EXT:
      return &image->planes[2];
   default:
      UNREACHABLE("invalid image aspect");
   }
}

struct pvr_image_view {
   struct vk_image_view vk;

   /* Prepacked Texture Image dword 0 and 1. It will be copied to the
    * descriptor info during pvr_UpdateDescriptorSets().
    *
    * We create separate texture states for sampling, storage and input
    * attachment cases.
    */
   struct pvr_image_descriptor image_state[PVR_TEXTURE_STATE_MAX_ENUM];

   /* Prepacked Sampler Words with YCbCr plane addresses */
   uint64_t sampler_words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];
   /* G9P, a two-plane YCbCr view: the chroma plane's texture state (g9p_plane_state_offset()) */
   bool g9p_has_plane1;
   uint64_t g9p_plane1[2];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image, vk.base, VkImage, VK_OBJECT_TYPE_IMAGE)

VK_DEFINE_NONDISP_HANDLE_CASTS(pvr_image_view,
                               vk.base,
                               VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)

static inline const struct pvr_image *
vk_to_pvr_image(const struct vk_image *image)
{
   return container_of(image, const struct pvr_image, vk);
}

static inline const struct pvr_image *
pvr_image_view_get_image(const struct pvr_image_view *const iview)
{
   return vk_to_pvr_image(iview->vk.image);
}

/* PVR_MEM_LAZY_ZLS: map a lazily backed image's memory into the GPU now.
 * VK_SUCCESS when it is backed (or never was lazy). */
VkResult pvr_image_ensure_backed(const struct pvr_image *image);
/* The same where no error can be returned: on failure the device is lost,
 * so nothing reaches the GPU with an unmapped address. */
void pvr_image_back_or_lose(const struct pvr_image *image);

/* The image's device address, for a use that may read or write its memory. */
static inline pvr_dev_addr_t pvr_image_addr(const struct pvr_image *image)
{
   if (unlikely(image->lazy_device) && !p_atomic_read(&image->lazy_backed))
      pvr_image_back_or_lose(image);
   return image->dev_addr_;
}

/* The image's device address where it is only compared, logged, or baked
 * into state whose GPU use backs the image itself (image view creation, the
 * ZLS words: pvr_arch_render_job_submit() and the descriptor writes back it). */
static inline pvr_dev_addr_t pvr_image_addr_peek(const struct pvr_image *image)
{
   return image->dev_addr_;
}

/* Barrier precision (pvr_geom_hazard.h): the device addresses an image may
 * occupy, from its bound address over its import offset and size (wider than
 * the image is harmless: it only keeps a wait). Empty when unbound.
 */
static inline struct pvr_geom_range
pvr_geom_image_range(const struct pvr_image *image)
{
   const uint64_t start = pvr_image_addr_peek(image).addr;
   const uint64_t size = image->import_offset + MAX2(image->total_size, 1);

   if (!start)
      return (struct pvr_geom_range){ 0, 0 };
   return (struct pvr_geom_range){ start, start + size };
}

/* An attachment a buffer may alias with a defined layout (Vulkan "Memory
 * Aliasing": linear subresources are host-accessible), so its fragment writes
 * may reach a vertex, index or uniform buffer: opaque for barrier precision.
 */
static inline bool
pvr_geom_image_buffer_visible(const struct pvr_image *image)
{
   return image->vk.tiling != VK_IMAGE_TILING_OPTIMAL;
}

void pvr_get_image_subresource_layout(const struct pvr_image *image,
                                      const VkImageSubresource *subresource,
                                      VkSubresourceLayout *layout);

VkResult pvr_image_init(struct pvr_device *device,
                        const VkImageCreateInfo *pCreateInfo,
                        struct pvr_image *image);
void pvr_image_fini(struct pvr_device *device, struct pvr_image *image);

bool pvr_image_g9p_alias_samples(struct pvr_image *alias,
                                 const struct pvr_image *src,
                                 uint32_t layer);

#endif /* PVR_IMAGE_H */
