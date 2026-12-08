/*
 * Copyright 2025 Google LLC
 * Copyright 2026 Lunia
 * SPDX-License-Identifier: MIT
 *
 * Android swapchain images (VK_ANDROID_native_buffer) and AHardwareBuffer
 * memory (VK_ANDROID_external_memory_android_hardware_buffer), after
 * panvk_android.c.
 * A gralloc buffer is imported as a dma-buf with its explicit DRM format
 * modifier layout; Android's Vulkan loader builds VK_KHR_swapchain on top.
 */

#include "pvr_android.h"

#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_image.h"

#include <errno.h>
#include <unistd.h>

#include "util/os_file.h"
#include "vndk/hardware_buffer.h"
#include "vulkan/vk_android_native_buffer.h"

#include "vk_android.h"
#include "vk_device_memory.h"
#include "vk_image.h"
#include "vk_log.h"
#include "vk_util.h"

/* Layouts vk_android_get_anb_layout() may return */
#define PVR_ANDROID_MAX_PLANES 4

bool pvr_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo)
{
   vk_foreach_struct_const (sType, ext, pCreateInfo->pNext) {
      switch ((uint32_t)sType) {
      case VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID:
         return true;
      case VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: {
         const VkExternalMemoryImageCreateInfo *external_info = ext;
         if (external_info->handleTypes &
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
            return true;
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR: {
         const VkImageSwapchainCreateInfoKHR *swapchain_info = ext;
         if (swapchain_info->swapchain != VK_NULL_HANDLE)
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static VkResult pvr_android_anb_init(struct pvr_device *device,
                                     const VkImageCreateInfo *create_info,
                                     struct pvr_image *image)
{
   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[PVR_ANDROID_MAX_PLANES];
   VkResult result;

   assert(vk_find_struct_const(create_info->pNext, NATIVE_BUFFER_ANDROID));
   result = vk_android_get_anb_layout(create_info,
                                      &mod_info,
                                      layouts,
                                      PVR_ANDROID_MAX_PLANES);
   if (result != VK_SUCCESS)
      return result;

   mod_info.pNext = create_info->pNext;
   const VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = &mod_info,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };

   VkImageCreateInfo local_create = *create_info;
   local_create.pNext = &external_info;
   local_create.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   return pvr_image_init(device, &local_create, image);
}

VkResult pvr_android_create_gralloc_image(VkDevice _device,
                                          const VkImageCreateInfo *pCreateInfo,
                                          const VkAllocationCallbacks *pAllocator,
                                          VkImage *pImage)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_image *image;
   VkResult result;

   image =
      vk_image_create(&device->vk, pCreateInfo, pAllocator, sizeof(*image));
   if (!image)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Swapchain image without its buffer yet: it comes at bind time. */
   if (!vk_image_is_android_native_buffer(&image->vk)) {
      result = vk_android_init_deferred_image(&device->vk,
                                              &image->vk,
                                              pCreateInfo,
                                              pAllocator);
      if (result != VK_SUCCESS) {
         vk_image_destroy(&device->vk, pAllocator, &image->vk);
         return vk_error(device, result);
      }

      *pImage = pvr_image_to_handle(image);
      return VK_SUCCESS;
   }

   VkImageCreateInfo create_info = *pCreateInfo;
   create_info.tiling = image->vk.tiling =
      VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;

   result = pvr_android_anb_init(device, &create_info, image);
   if (result != VK_SUCCESS) {
      vk_image_destroy(&device->vk, pAllocator, &image->vk);
      return vk_error(device, result);
   }

   VkImage image_handle = pvr_image_to_handle(image);
   result =
      vk_android_import_anb(&device->vk, &create_info, pAllocator, &image->vk);
   if (result != VK_SUCCESS) {
      device->vk.dispatch_table.DestroyImage(_device, image_handle, pAllocator);
      return vk_error(device, result);
   }

   *pImage = image_handle;
   return VK_SUCCESS;
}

VkResult pvr_android_get_wsi_memory(struct pvr_device *device,
                                    const VkBindImageMemoryInfo *bind_info,
                                    VkDeviceMemory *out_mem_handle)
{
   VK_FROM_HANDLE(pvr_image, image, bind_info->image);
   VkImageCreateInfo *create_info = image->vk.android_deferred_create_info;
   VkResult result;

   assert(create_info);

   const VkNativeBufferANDROID *anb =
      vk_find_struct_const(bind_info->pNext, NATIVE_BUFFER_ANDROID);
   if (!anb)
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   /* vk_android_get_anb_layout() reads the buffer from the create info. */
   VkNativeBufferANDROID local_anb = *anb;
   local_anb.pNext = create_info->pNext;
   create_info->pNext = &local_anb;
   result = pvr_android_anb_init(device, create_info, image);
   create_info->pNext = local_anb.pNext;
   if (result != VK_SUCCESS)
      return result;

   result = vk_android_import_anb_memory(&device->vk,
                                         &image->vk,
                                         anb,
                                         &device->vk.alloc);
   if (result != VK_SUCCESS)
      return result;

   *out_mem_handle = image->vk.anb_memory;
   return VK_SUCCESS;
}

static uint32_t pvr_android_get_fd_mem_type_bits(VkDevice _device, int dma_buf_fd)
{
   VK_FROM_HANDLE(vk_device, device, _device);
   VkMemoryFdPropertiesKHR fd_props = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
   };

   VkResult result = device->dispatch_table.GetMemoryFdPropertiesKHR(
      _device,
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      dma_buf_fd,
      &fd_props);
   return result == VK_SUCCESS ? fd_props.memoryTypeBits : 0;
}

/* An AHardwareBuffer image gets its layout once its buffer is known. */
static VkResult pvr_android_ahb_image_init(struct pvr_device *device,
                                          struct AHardwareBuffer *ahb,
                                          struct pvr_image *image)
{
   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[PVR_ANDROID_MAX_PLANES];
   VkResult result;

   assert(image->vk.android_deferred_create_info);

   result = vk_android_get_ahb_layout(ahb,
                                      &mod_info,
                                      layouts,
                                      PVR_ANDROID_MAX_PLANES);
   if (result != VK_SUCCESS)
      return result;
   __vk_append_struct(image->vk.android_deferred_create_info, &mod_info);

   VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   __vk_append_struct(image->vk.android_deferred_create_info, &external_info);

   image->vk.android_deferred_create_info->tiling =
      VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
   return pvr_image_init(device, image->vk.android_deferred_create_info, image);
}

static VkResult
pvr_android_import_ahb_memory(VkDevice _device,
                              const VkMemoryAllocateInfo *pAllocateInfo,
                              struct AHardwareBuffer *ahb,
                              const VkAllocationCallbacks *pAllocator,
                              VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   const native_handle_t *handle = AHardwareBuffer_getNativeHandle(ahb);
   VkImage image_handle = VK_NULL_HANDLE;
   VkBuffer buffer_handle = VK_NULL_HANDLE;
   VkMemoryRequirements mem_reqs;
   VkResult result = VK_SUCCESS;

   if (!handle || handle->numFds < 1)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   const int dma_buf_fd = handle->data[0];
   const uint32_t fd_mem_type_bits =
      pvr_android_get_fd_mem_type_bits(_device, dma_buf_fd);

   const VkMemoryDedicatedAllocateInfo *dedicated_info =
      vk_find_struct_const(pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   if (dedicated_info && dedicated_info->image != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(pvr_image, image, dedicated_info->image);

      image_handle = dedicated_info->image;
      result = pvr_android_ahb_image_init(device, ahb, image);
      if (result != VK_SUCCESS)
         return result;
      device->vk.dispatch_table.GetImageMemoryRequirements(_device,
                                                           image_handle,
                                                           &mem_reqs);
   } else if (dedicated_info && dedicated_info->buffer != VK_NULL_HANDLE) {
      buffer_handle = dedicated_info->buffer;
      device->vk.dispatch_table.GetBufferMemoryRequirements(_device,
                                                            buffer_handle,
                                                            &mem_reqs);
      /* An AHB buffer import keeps the whole AHB size, so it can be mapped
       * whole; the spec then wants no dedicated buffer.
       */
      if (pAllocateInfo->allocationSize > mem_reqs.size) {
         mem_reqs.size = pAllocateInfo->allocationSize;
         buffer_handle = VK_NULL_HANDLE;
      }
   } else {
      mem_reqs.size = pAllocateInfo->allocationSize;
      mem_reqs.memoryTypeBits = fd_mem_type_bits;
   }

   mem_reqs.memoryTypeBits &= fd_mem_type_bits;
   if (!mem_reqs.memoryTypeBits)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;

   uint32_t mem_type_index = pAllocateInfo->memoryTypeIndex;
   if (!((1u << mem_type_index) & mem_reqs.memoryTypeBits))
      mem_type_index = ffs(mem_reqs.memoryTypeBits) - 1;

   int dup_fd = os_dupfd_cloexec(dma_buf_fd);
   if (dup_fd < 0) {
      return errno == EMFILE ? VK_ERROR_TOO_MANY_OBJECTS
                             : VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   const VkMemoryDedicatedAllocateInfo local_dedicated_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = image_handle,
      .buffer = buffer_handle,
   };
   const VkImportMemoryFdInfoKHR fd_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .pNext = &local_dedicated_info,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = dup_fd,
   };
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &fd_info,
      .allocationSize = mem_reqs.size,
      .memoryTypeIndex = mem_type_index,
   };
   result = device->vk.dispatch_table.AllocateMemory(_device,
                                                     &alloc_info,
                                                     pAllocator,
                                                     pMemory);
   if (result != VK_SUCCESS)
      close(dup_fd);

   return result;
}

bool pvr_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo)
{
   vk_foreach_struct_const (sType, ext, pAllocateInfo->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID:
         return true;
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
         return ((const VkExportMemoryAllocateInfo *)ext)->handleTypes ==
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
      default:
         break;
      }
   }
   return false;
}

VkResult
pvr_android_allocate_ahb_memory(VkDevice _device,
                                const VkMemoryAllocateInfo *pAllocateInfo,
                                const VkAllocationCallbacks *pAllocator,
                                VkDeviceMemory *pMemory)
{
   struct AHardwareBuffer *ahb;
   VkResult result;

   const VkImportAndroidHardwareBufferInfoANDROID *ahb_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID);
   if (ahb_info) {
      ahb = ahb_info->buffer;
      AHardwareBuffer_acquire(ahb);
   } else {
      ahb = vk_alloc_ahardware_buffer(pAllocateInfo);
      if (!ahb)
         return vk_error(_device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   result = pvr_android_import_ahb_memory(_device,
                                          pAllocateInfo,
                                          ahb,
                                          pAllocator,
                                          pMemory);
   if (result != VK_SUCCESS) {
      AHardwareBuffer_release(ahb);
      return vk_error(_device, result);
   }

   VK_FROM_HANDLE(vk_device_memory, mem, *pMemory);
   assert(!mem->ahardware_buffer);
   mem->ahardware_buffer = ahb;

   return VK_SUCCESS;
}
