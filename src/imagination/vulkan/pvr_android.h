/*
 * Copyright 2026 Lunia
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_ANDROID_H
#define PVR_ANDROID_H

#include <stdbool.h>
#include <vulkan/vulkan_core.h>

struct pvr_device;

bool pvr_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo);

VkResult pvr_android_create_gralloc_image(VkDevice device,
                                          const VkImageCreateInfo *pCreateInfo,
                                          const VkAllocationCallbacks *pAllocator,
                                          VkImage *pImage);

VkResult pvr_android_get_wsi_memory(struct pvr_device *device,
                                    const VkBindImageMemoryInfo *bind_info,
                                    VkDeviceMemory *out_mem_handle);

bool pvr_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo);

VkResult
pvr_android_allocate_ahb_memory(VkDevice device,
                                const VkMemoryAllocateInfo *pAllocateInfo,
                                const VkAllocationCallbacks *pAllocator,
                                VkDeviceMemory *pMemory);

#endif /* PVR_ANDROID_H */
