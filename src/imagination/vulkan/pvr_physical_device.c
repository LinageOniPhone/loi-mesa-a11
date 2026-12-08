/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on v3dv driver which is:
 * Copyright © 2019 Raspberry Pi
 *
 * SPDX-License-Identifier: MIT
 */

#include "g5p_usc.h"
#include "pvr_physical_device.h"
#ifdef VK_USE_PLATFORM_ANDROID_KHR
#include "vk_android.h"
#endif

#include <sys/sysmacros.h>

#include "git_sha1.h"

#include "util/disk_cache.h"
#include "util/ralloc.h"
#include "util/detect_os.h"
#include "util/os_misc.h"
#include "util/u_debug.h"

#include "vk_util.h"
#include "vk_log.h"

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"

#include "pco/pco.h"
#include "pco_uscgen_programs.h"
#include "pvr_g5p_ds_hooks.h"
#include "pvr_g5p_ds.h"
#include "pvr_g5p_tex.h"
#include "pvr_device.h"
#include "pvr_dump_info.h"
#include "pvr_entrypoints.h"
#include "pvr_instance.h"
#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "pvr_wsi.h"

#define VK_VENDOR_ID_IMAGINATION 0x1010

void pvr_physical_device_dump_info(const struct pvr_physical_device *pdevice,
                                   char *const *comp_display,
                                   char *const *comp_render)
{
   drmVersionPtr version_display = NULL, version_render;
   struct pvr_device_dump_info info = { 0 };

   if (pdevice->ws->display_fd >= 0)
      version_display = drmGetVersion(pdevice->ws->display_fd);

   version_render = drmGetVersion(pdevice->ws->render_fd);
   if (!version_render) {
      drmFreeVersion(version_display);
      return;
   }

   info.device_info = &pdevice->dev_info;
   info.device_runtime_info = &pdevice->dev_runtime_info;
   if (version_display) {
      info.drm_display.patchlevel = version_display->version_patchlevel;
      info.drm_display.major = version_display->version_major;
      info.drm_display.minor = version_display->version_minor;
      info.drm_display.name = version_display->name;
      info.drm_display.date = version_display->date;
      info.drm_display.comp = comp_display;
   }
   info.drm_render.patchlevel = version_render->version_patchlevel;
   info.drm_render.major = version_render->version_major;
   info.drm_render.minor = version_render->version_minor;
   info.drm_render.name = version_render->name;
   info.drm_render.date = version_render->date;
   info.drm_render.comp = comp_render;

   pvr_dump_physical_device_info(&info);

   drmFreeVersion(version_display);
   drmFreeVersion(version_render);
}

void pvr_physical_device_destroy(struct vk_physical_device *vk_pdevice)
{
   struct pvr_physical_device *pdevice =
      container_of(vk_pdevice, struct pvr_physical_device, vk);

   /* Be careful here. The device might not have been initialized. This can
    * happen since initialization is done in vkEnumeratePhysicalDevices() but
    * finish is done in vkDestroyInstance(). Make sure that you check for NULL
    * before freeing or that the freeing functions accept NULL pointers.
    */

   ralloc_free(pdevice->pco_ctx);

   pvr_wsi_finish(pdevice);

   pvr_physical_device_free_pipeline_cache(pdevice);

   if (pdevice->ws)
      pvr_winsys_destroy(pdevice->ws);

   vk_free(&pdevice->vk.instance->alloc, pdevice->render_path);
   vk_free(&pdevice->vk.instance->alloc, pdevice->display_path);

   vk_physical_device_finish(&pdevice->vk);

   vk_free(&pdevice->vk.instance->alloc, pdevice);
}

void pvr_physical_device_free_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   if (!pdevice->vk.disk_cache)
      return;

   disk_cache_destroy(pdevice->vk.disk_cache);
   pdevice->vk.disk_cache = NULL;
#else
   assert(pdevice->vk.disk_cache);
#endif /* ENABLE_SHADER_CACHE */
}

static void pvr_physical_device_get_supported_extensions(
   struct vk_device_extension_table *extensions, struct pvr_instance* instance)
{
   *extensions = (struct vk_device_extension_table){
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = false,
      .KHR_copy_commands2 = true,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_driver_properties = true,
      .KHR_dynamic_rendering = true,
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      .KHR_format_feature_flags2 = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_global_priority = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      .KHR_incremental_present = PVR_USE_WSI_PLATFORM,
      .KHR_index_type_uint8 = true,
      .KHR_internally_synchronized_queues = true,
      .KHR_line_rasterization = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_maintenance4 = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance7 = true,
      .KHR_map_memory2 = true,
      .KHR_multiview = true,
      .KHR_pipeline_executable_properties = true,
      .KHR_present_id = PVR_USE_WSI_PLATFORM,
      .KHR_present_id2 = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait = PVR_USE_WSI_PLATFORM,
      .KHR_present_wait2 = PVR_USE_WSI_PLATFORM,
      .KHR_push_descriptor = true,
      .KHR_relaxed_block_layout = true,
      .KHR_robustness2 = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_draw_parameters = true,
      .KHR_shader_expect_assume = true,
      .KHR_shader_float_controls = true,
      .KHR_shader_float_controls2 = true,
      .KHR_shader_fma = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_relaxed_extended_instruction = true,
      .KHR_shader_subgroup_extended_types = true,
      .KHR_shader_subgroup_rotate = true,
      .KHR_shader_subgroup_uniform_control_flow = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
      .ANDROID_external_memory_android_hardware_buffer =
         vk_android_get_ugralloc() != NULL,
      .ANDROID_native_buffer = vk_android_get_ugralloc() != NULL,
#endif
      .KHR_swapchain = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_maintenance1 = PVR_USE_WSI_PLATFORM,
      .KHR_swapchain_mutable_format = PVR_USE_WSI_PLATFORM,
      .KHR_synchronization2 = true,
      .KHR_timeline_semaphore = true,
      .KHR_unified_image_layouts = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_vertex_attribute_divisor = true,
      .KHR_workgroup_memory_explicit_layout = true,
      .EXT_border_color_swizzle = true,
      .EXT_color_write_enable = true,
      .EXT_custom_border_color = true,
      .EXT_debug_marker = true,
      .EXT_depth_clamp_zero_one = true,
      .EXT_depth_clip_enable = true,
      .EXT_device_memory_report = true,
      .EXT_display_control = PVR_USE_WSI_PLATFORM_DISPLAY,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_extended_dynamic_state3 = true,
      .EXT_external_memory_dma_buf = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      .EXT_host_query_reset = true,
      .EXT_image_2d_view_of_3d = true,
      .EXT_image_drm_format_modifier = true,
      .EXT_image_sliced_view_of_3d = true,
      .EXT_index_type_uint8 = true,
      .EXT_inline_uniform_block = true,
      .EXT_line_rasterization = true,
      .EXT_map_memory_placed = true,
      .EXT_non_seamless_cube_map = true,
      .EXT_physical_device_drm = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_private_data = true,
      .EXT_provoking_vertex = true,
      .EXT_queue_family_foreign = true,
      .EXT_robustness2 = true,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_shader_replicated_composites = true,
      .EXT_shader_subgroup_ballot = true,
      .EXT_shader_subgroup_vote = true,
      .EXT_subgroup_size_control = true,
      .EXT_swapchain_maintenance1 = PVR_USE_WSI_PLATFORM,
      .EXT_texel_buffer_alignment = true,
      .EXT_tooling_info = true,
      .EXT_transform_feedback = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_zero_initialize_device_memory = true,
#ifdef PVR_USE_WSI_PLATFORM
      .GOOGLE_display_timing =
         wsi_instance_supports_google_display_timing(&instance->vk,
                                                     &instance->drirc.options),
#endif
      .IMG_filter_linear_2d = true,
   };
}

static void pvr_physical_device_get_supported_features(
   const struct pvr_device_info *const dev_info,
   struct vk_features *const features)
{
   *features = (struct vk_features){
      /* Vulkan 1.0 */
      .robustBufferAccess = true,
      .fullDrawIndexUint32 = true,
      .imageCubeArray = true,
      .independentBlend = true,
      .geometryShader = false,
      .tessellationShader = false,
      .sampleRateShading = true,
      .dualSrcBlend = false,
      .logicOp = true,
      /* the A8: no indirect draw in Apple's driver; vkCmdDraw*Indirect is refused by name (pvr_arch_g5p_gfx.c) */
      .multiDrawIndirect = !PVR_HAS_FEATURE(dev_info, apple_g4p),
      .drawIndirectFirstInstance = !PVR_HAS_FEATURE(dev_info, apple_g4p),
      .depthClamp = false,
      .depthBiasClamp = true,
      .fillModeNonSolid = false,
      .depthBounds = false,
      .wideLines = true,
      .largePoints = true,
      .alphaToOne = true,
      .multiViewport = false,
      .samplerAnisotropy = true,
      .textureCompressionETC2 = true,
      /* G5P: all 28 ASTC LDR formats sampled, filtered and blit sources (pvr_g5p_format_table.h) */
      .textureCompressionASTC_LDR = PVR_HAS_FEATURE(dev_info, apple_g5p) || PVR_HAS_FEATURE(dev_info, apple_g9p),
      .textureCompressionBC = false,
      .occlusionQueryPrecise = true,
      .pipelineStatisticsQuery = false,
      .vertexPipelineStoresAndAtomics = false,
      .fragmentStoresAndAtomics = true,
      .shaderTessellationAndGeometryPointSize = false,
      .shaderImageGatherExtended = true,
      .shaderStorageImageExtendedFormats = true,
      .shaderStorageImageMultisample = false,
      .shaderStorageImageReadWithoutFormat = true,
      .shaderStorageImageWriteWithoutFormat = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderClipDistance = true,
      /* G5P: the A9 TA's user planes clip; Apple's A9 driver sets no cull plane, and a cull
       * distance is no clip distance (it drops whole primitives): not supported, so applications
       * (PPSSPP) do not write gl_CullDistance */
      .shaderCullDistance = !PVR_HAS_FEATURE(dev_info, apple_g5p),
      .shaderFloat64 = false,
      .shaderInt64 = false,
      .shaderInt16 = false,
      .shaderResourceResidency = false,
      .shaderResourceMinLod = false,
      .sparseBinding = false,
      .sparseResidencyBuffer = false,
      .sparseResidencyImage2D = false,
      .sparseResidencyImage3D = false,
      .sparseResidency2Samples = false,
      .sparseResidency4Samples = false,
      .sparseResidency8Samples = false,
      .sparseResidency16Samples = false,
      .sparseResidencyAliased = false,
      .variableMultisampleRate = false,
      .inheritedQueries = false,

      /* Vulkan 1.1 */
      .storageBuffer16BitAccess = false,
      .uniformAndStorageBuffer16BitAccess = false,
      .storagePushConstant16 = false,
      .storageInputOutput16 = false,
      .variablePointers = false,
      .protectedMemory = false,
      .samplerYcbcrConversion = true,

      /* Vulkan 1.2 */
      .samplerMirrorClampToEdge = true,
      .drawIndirectCount = false,
      .storageBuffer8BitAccess = false,
      .uniformAndStorageBuffer8BitAccess = false,
      .storagePushConstant8 = false,
      .shaderBufferInt64Atomics = false,
      .shaderSharedInt64Atomics = false,
      .shaderFloat16 = false,
      .shaderInt8 = false,
      .descriptorIndexing = false,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = false,
      .shaderSampledImageArrayNonUniformIndexing = false,
      .shaderStorageBufferArrayNonUniformIndexing = false,
      .shaderStorageImageArrayNonUniformIndexing = false,
      .shaderInputAttachmentArrayNonUniformIndexing = false,
      .shaderUniformTexelBufferArrayNonUniformIndexing = false,
      .shaderStorageTexelBufferArrayNonUniformIndexing = false,
      .descriptorBindingUniformBufferUpdateAfterBind = false,
      .descriptorBindingSampledImageUpdateAfterBind = false,
      .descriptorBindingStorageImageUpdateAfterBind = false,
      .descriptorBindingStorageBufferUpdateAfterBind = false,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = false,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = false,
      .descriptorBindingUpdateUnusedWhilePending = false,
      .descriptorBindingPartiallyBound = false,
      .descriptorBindingVariableDescriptorCount = false,
      .runtimeDescriptorArray = false,
      .samplerFilterMinmax = false,
      .vulkanMemoryModel = false,
      .vulkanMemoryModelDeviceScope = false,
      .vulkanMemoryModelAvailabilityVisibilityChains = false,
      .shaderOutputViewportIndex = false,
      .shaderOutputLayer = false,
      .subgroupBroadcastDynamicId = true,

      /* VK_EXT_depth_clamp_zero_one */
      .depthClampZeroOne = true,

      /* VK_KHR_index_type_uint8 */
      .indexTypeUint8 = true,

      /* Vulkan 1.2 / VK_KHR_imageless_framebuffer */
      .imagelessFramebuffer = true,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .multiview = true,
      .multiviewGeometryShader = false,
      .multiviewTessellationShader = false,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maintenance4 = true,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .maintenance5 = true,

      /* VK_KHR_maintenance7 */
      .maintenance7 = true,

      /* Vulkan 1.1 / VK_KHR_shader_draw_parameters */
      .shaderDrawParameters = true,

      /* VK_KHR_shader_fma */
      .shaderFmaFloat16 = false,
      .shaderFmaFloat32 = true,
      .shaderFmaFloat64 = false,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .shaderIntegerDotProduct = true,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .timelineSemaphore = true,

      /* Vulkan 1.2 / VK_KHR_separate_depth_stencil_layouts */
      .separateDepthStencilLayouts = true,

      /* Vulkan 1.4 / VK_KHR_shader_float_controls2 */
      .shaderFloatControls2 = true,

      /* VK_KHR_shader_relaxed_extended_instruction */
      .shaderRelaxedExtendedInstruction = true,

      /* Vulkan 1.2 / VK_KHR_shader_subgroup_extended_types */
      .shaderSubgroupExtendedTypes = true,

      /* Vulkan 1.4 / VK_KHR_shader_subgroup_rotate */
      .shaderSubgroupRotate = true,
      .shaderSubgroupRotateClustered = true,

      /* VK_KHR_shader_subgroup_uniform_control_flow */
      .shaderSubgroupUniformControlFlow = true,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      .robustBufferAccess2 = false,
      .robustImageAccess2 = false,
      .nullDescriptor = true,

      /* Vulkan 1.2 / VK_KHR_uniform_buffer_standard_layout */
      .uniformBufferStandardLayout = true,

      /* VK_EXT_color_write_enable */
      .colorWriteEnable = !PVR_HAS_FEATURE(dev_info, apple_g9p),

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state */
      .extendedDynamicState = true,

      /* Vulkan 1.3 / VK_EXT_extended_dynamic_state2 */
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = false,
      .extendedDynamicState2PatchControlPoints = false,

      /* VK_EXT_extended_dynamic_state3 */
      .extendedDynamicState3TessellationDomainOrigin = false,
      .extendedDynamicState3DepthClampEnable = false,
      .extendedDynamicState3PolygonMode = false,
      /* G9P: whether the fragment program writes its coverage is the pipeline's */
      .extendedDynamicState3RasterizationSamples = !PVR_HAS_FEATURE(dev_info, apple_g9p),
      .extendedDynamicState3SampleMask = !PVR_HAS_FEATURE(dev_info, apple_g9p),
      .extendedDynamicState3AlphaToCoverageEnable = !PVR_HAS_FEATURE(dev_info, apple_g9p),
      .extendedDynamicState3AlphaToOneEnable = true,
      .extendedDynamicState3LogicOpEnable = false,
      .extendedDynamicState3ColorBlendEnable = false,
      .extendedDynamicState3ColorBlendEquation = false,
      .extendedDynamicState3ColorWriteMask = false,
      .extendedDynamicState3RasterizationStream = false,
      .extendedDynamicState3ConservativeRasterizationMode = false,
      .extendedDynamicState3ExtraPrimitiveOverestimationSize = false,
      .extendedDynamicState3DepthClipEnable = false,
      .extendedDynamicState3SampleLocationsEnable = false,
      .extendedDynamicState3ColorBlendAdvanced = false,
      .extendedDynamicState3ProvokingVertexMode = false,
      .extendedDynamicState3LineRasterizationMode = false,
      .extendedDynamicState3LineStippleEnable = false,
      .extendedDynamicState3DepthClipNegativeOneToOne = false,
      .extendedDynamicState3ViewportWScalingEnable = false,
      .extendedDynamicState3ViewportSwizzle = false,
      .extendedDynamicState3CoverageToColorEnable = false,
      .extendedDynamicState3CoverageToColorLocation = false,
      .extendedDynamicState3CoverageModulationMode = false,
      .extendedDynamicState3CoverageModulationTableEnable = false,
      .extendedDynamicState3CoverageModulationTable = false,
      .extendedDynamicState3CoverageReductionMode = false,
      .extendedDynamicState3RepresentativeFragmentTestEnable = false,
      .extendedDynamicState3ShadingRateImageEnable = false,

      /* Vulkan 1.4 / VK_KHR_global_priority / VK_EXT_global_priority_query */
      .globalPriorityQuery = true,

      /* Vulkan 1.2 / VK_EXT_host_query_reset */
      .hostQueryReset = true,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .inlineUniformBlock = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,

      /* VK_EXT_image_2d_view_of_3d */
      .image2DViewOf3D = true,
      .sampler2DViewOf3D = true,

      /* VK_EXT_image_sliced_view_of_3d */
      .imageSlicedViewOf3D = true,

      /* VK_EXT_map_memory_placed */
      .memoryMapPlaced = true,
      .memoryMapRangePlaced = false,
      .memoryUnmapReserve = true,

      /* VK_EXT_non_seamless_cube_map */
      .nonSeamlessCubeMap = true,

      /* Vulkan 1.3 / VK_EXT_private_data */
      .privateData = true,

      /* VK_EXT_provoking_vertex */
      .provokingVertexLast = true,
      .transformFeedbackPreservesProvokingVertex = false,

      /* Vulkan 1.4 / VK_KHR_push_descriptor */
      .pushDescriptor = true,

      /* Vulkan 1.2 / VK_EXT_scalar_block_layout */
      .scalarBlockLayout = true,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .texelBufferAlignment = true,

      /* VK_EXT_transform_feedback */
      .transformFeedback = true,

      /* Vulkan 1.2 / VK_KHR_buffer_device_address */
      .bufferDeviceAddress = false,
      .bufferDeviceAddressCaptureReplay = false,
      .bufferDeviceAddressMultiDevice = false,

      /* VK_KHR_shader_expect_assume */
      .shaderExpectAssume = true,

      /* VK_EXT_shader_demote_to_helper_invocation */
      .shaderDemoteToHelperInvocation = true,

      /* VK_EXT_shader_replicated_composites */
      .shaderReplicatedComposites = true,

      /* VK_KHR_shader_terminate_invocation */
      .shaderTerminateInvocation = true,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .subgroupSizeControl = true,
      .computeFullSubgroups = true,

      /* VK_KHR_present_id */
      .presentId = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait */
      .presentWait = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_id2 */
      .presentId2 = PVR_USE_WSI_PLATFORM,

      /* VK_KHR_present_wait2 */
      .presentWait2 = PVR_USE_WSI_PLATFORM,

      /* Vulkan 1.3 / VK_KHR_synchronization2 */
      .synchronization2 = true,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor /
         VK_KHR_vertex_attribute_divisor */
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,

      /* VK_KHR_workgroup_memory_explicit_layout */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = false,
      .workgroupMemoryExplicitLayout16BitAccess = false,

      /* Vulkan 1.3 / VK_KHR_zero_initialize_workgroup_memory */
      .shaderZeroInitializeWorkgroupMemory = false,

      /* VK_EXT_border_color_swizzle */
      .borderColorSwizzle = true,
      .borderColorSwizzleFromImage = true,

      /* VK_EXT_primitive_topology_list_restart */
      .primitiveTopologyListRestart = true,

      /* VK_EXT_custom_border_color */
      .customBorderColors = true,

      /* VK_EXT_depth_clip_enable */
      .depthClipEnable = true,

      /* VK_EXT_device_memory_report */
      .deviceMemoryReport = true,

      /* VK_KHR_line_rasterization */
      .bresenhamLines = true,

      /* VK_EXT_zero_initialize_device_memory */
      .zeroInitializeDeviceMemory = true,

      /* Vulkan 1.2 / VK_KHR_dynamic_rendering */
      .dynamicRendering = true,

      /* VK_KHR_pipeline_executable_properties */
      .pipelineExecutableInfo = true,

      /* VK_EXT_swapchain_maintenance1 / VK_KHR_swapchain_maintenance1 */
      .swapchainMaintenance1 = PVR_USE_WSI_PLATFORM,

      /* KHR_unifiedImageLayouts */
      .unifiedImageLayouts = true,

      /* VK_KHR_internally_synchronized_queues */
      .internallySynchronizedQueues = true,
   };
}

static uint32_t get_api_version(void)
{
   const uint32_t version_override = vk_get_version_override();
   if (version_override)
      return version_override;

   return VK_MAKE_API_VERSION(0, 1, 2, VK_HEADER_VERSION);
}

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info);

/* Minimum required by the Vulkan spec Limits (maxMemoryAllocationSize) */
#define PVR_MAX_MEMORY_ALLOCATION_SIZE (1ull << 30)

static bool pvr_physical_device_get_properties(
   const struct pvr_physical_device *const pdevice,
   struct vk_properties *const properties)
{
   const struct pvr_device_info *const dev_info = &pdevice->dev_info;
   const struct pvr_device_runtime_info *dev_runtime_info =
      &pdevice->dev_runtime_info;

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t max_multisample =
      PVR_GET_FEATURE_VALUE(dev_info, max_multisample, 4);

   UNUSED const uint32_t sub_pixel_precision =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   UNUSED const uint32_t max_render_size = rogue_get_render_size_max(dev_info);
   /*
    * 8192 images, framebuffers and viewports: G5P (A9) and G9P (A10). G9P's texture and
    * render target states hold width - 1 and height - 1 in 14-bit fields (bits 27 and 41,
    * pvr_arch_g9p_gfx.c g9p_pack_view_plane(), pack_image_state(); 16383 for a sampled
    * four-sample image of twice the size), the ZLS surface 15 bits each
    * (g9p_zls_pixels()), the region clip and ISP_RGN count tiles, and the kernel's HWRT
    * dataset takes the Rogue screen registers, which reach 8192 (rogue_get_render_size_max(),
    * also what pvr_formats.c reports as maxExtent). Twiddled 8192 chains have 14 levels
    * (pvr_image.h mip_levels[14]).
    */
   const bool apple_8k = PVR_HAS_FEATURE(dev_info, apple_g5p) ||
                         PVR_HAS_FEATURE(dev_info, apple_g9p);

   UNUSED const uint32_t max_sample_bits = ((max_multisample << 1) - 1);

   /* the A10 renders 2, 4 and 8 samples a pixel (its kernel's TE_AA 1, 5, 7), the others 4 */
   const VkSampleCountFlags sample_counts =
      PVR_HAS_FEATURE(dev_info, apple_g9p) ? max_sample_bits : VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;

   UNUSED const uint32_t max_user_vertex_components =
      pvr_get_max_user_vertex_output_components(dev_info);

   const bool usc_alu_roundingmode_rne =
      PVR_HAS_FEATURE(dev_info, usc_alu_roundingmode_rne);

   /* The workgroup invocations are limited by the case where we have a compute
    * barrier - each slot has a fixed number of invocations, the whole workgroup
    * may need to span multiple slots. As each slot will WAIT at the barrier
    * until the last invocation completes, all have to be schedulable at the
    * same time.
    *
    * Typically all Rogue cores have 16 slots. Some of the smallest cores are
    * reduced to 14.
    *
    * The compute barrier slot exhaustion scenario can be tested with:
    * dEQP-VK.memory_model.message_passing*u32.coherent.fence_fence
    *    .atomicwrite*guard*comp
    */

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 14);

   /* Default value based on the minimum value found in all existing cores. */
   const uint32_t max_instances_per_pds_task =
      PVR_GET_FEATURE_VALUE(dev_info, max_instances_per_pds_task, 32U);

   UNUSED const uint32_t max_compute_work_group_invocations =
      (usc_slots * max_instances_per_pds_task >= 512U) ? 512U : 384U;

   assert(pdevice->memory.memoryHeapCount == 1);
   const VkDeviceSize max_memory_alloc_size =
      MAX2(pdevice->memory.memoryHeaps[0].size, PVR_MAX_MEMORY_ALLOCATION_SIZE);

   const uint32_t line_sub_pixel_precision_bits =
      PVR_HAS_FEATURE(dev_info, simple_internal_parameter_format) ? 4U : 8U;

   *properties = (struct vk_properties){
      /* Vulkan 1.0 */
      .apiVersion = get_api_version(),
      .driverVersion = vk_get_driver_version(),
      .vendorID = pdevice->instance->drirc.debug.force_vk_vendor ?
                  pdevice->instance->drirc.debug.force_vk_vendor : VK_VENDOR_ID_IMAGINATION,
      .deviceID = dev_info->ident.device_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
      /* VK_ANDROID_native_buffer */
      .sharedImage = vk_android_get_front_buffer_usage() != 0,
#endif
      /* deviceName and pipelineCacheUUID are filled below .*/

      /* G5P: 8192, the Orchard kernel's render-target bound (G5P_RU_MAX_DIM) and inside the A9's
       * 14-bit width/height fields of the texture and PBE states (pvr_g5p_tex_encode.h, g5p_pbe.h) */
      .maxImageDimension1D = apple_8k ? 8192U : 4096U,
      .maxImageDimension2D = apple_8k ? 8192U : 4096U,
      .maxImageDimension3D = pvr_get_texture_extent_max_z(dev_info),
      .maxImageDimensionCube = apple_8k ? 8192U : 4096U,
      .maxImageArrayLayers = rogue_get_render_size_max_z(dev_info),
      .maxTexelBufferElements = 64U * 1024U,
      /*
       * G9P: uniform buffers are loaded like storage buffers, through the binding's 64-bit
       * address plus a 32-bit byte offset (g9p_compile.c emit_mem()); only the first dwords
       * read at constant offsets are copied into the common store (G9P_VS_BUF_DWORDS,
       * G9P_FS_BUF_DWORDS), the rest are memory loads, so no 16 KiB window applies
       */
      .maxUniformBufferRange = (PVR_HAS_FEATURE(dev_info, apple_g5p) ||
                                PVR_HAS_FEATURE(dev_info, apple_g9p)) ? 64U * 1024U : 16U * 1024U,
      .maxStorageBufferRange = 128U * 1024U * 1024U,
      .maxPushConstantsSize = 128U,
      .maxMemoryAllocationCount = 4096U,
      .maxSamplerAllocationCount = 4000U,
      .bufferImageGranularity = 1U,
      .sparseAddressSpaceSize = 0U, /* Requires sparseBinding */
      .maxBoundDescriptorSets = 4U,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = 13,
      .maxPerStageDescriptorStorageBuffers = 16,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = 4,
      .maxPerStageDescriptorInputAttachments = 4,
      .maxPerStageResources = 57,
      .maxDescriptorSetSamplers = 3U * 16U,
      .maxDescriptorSetUniformBuffers = 3U * 12U,
      .maxDescriptorSetUniformBuffersDynamic = 8U,
      .maxDescriptorSetStorageBuffers = (PVR_HAS_FEATURE(dev_info, apple_g5p) || PVR_HAS_FEATURE(dev_info, apple_g9p)) ? 16U : 3U * 4U,
      .maxDescriptorSetStorageBuffersDynamic = 4U,
      .maxDescriptorSetSampledImages = 3U * 16U,
      .maxDescriptorSetStorageImages = 3U * 4U,
      .maxDescriptorSetInputAttachments = 4U,

      /* Vertex Shader Limits */
      .maxVertexInputAttributes = 16U,
      .maxVertexInputBindings = 16U,
      .maxVertexInputAttributeOffset = 2048U - 1U,
      .maxVertexInputBindingStride = 2048U,
      /* G9P: its 30 varyings (Zink exposes an eighth of this as GL varyings) */
      .maxVertexOutputComponents = PVR_HAS_FEATURE(dev_info, apple_g9p) ? 120U :
         PVR_HAS_FEATURE(dev_info, apple_g5p) ? 112U : 64U, /* G5P: 4 * PCO_G5P_MAX_FS_VARYINGS */

      /* Tessellation Limits */
      /* Requires tessellationShader */
      .maxTessellationGenerationLevel = 0U,
      .maxTessellationPatchSize = 0U,
      .maxTessellationControlPerVertexInputComponents = 0U,
      .maxTessellationControlPerVertexOutputComponents = 0U,
      .maxTessellationControlPerPatchOutputComponents = 0U,
      .maxTessellationControlTotalOutputComponents = 0U,
      .maxTessellationEvaluationInputComponents = 0U,
      .maxTessellationEvaluationOutputComponents = 0U,

      /* Geometry Shader Limits */
      /* Requires geometryShader */
      .maxGeometryShaderInvocations = 0U,
      .maxGeometryInputComponents = 0U,
      .maxGeometryOutputComponents = 0U,
      .maxGeometryOutputVertices = 0U,
      .maxGeometryTotalOutputComponents = 0U,

      /* Fragment Shader Limits */
      .maxFragmentInputComponents = PVR_HAS_FEATURE(dev_info, apple_g9p) ? 120U :
         PVR_HAS_FEATURE(dev_info, apple_g5p) ? 112U : 64U, /* G5P: 4 * PCO_G5P_MAX_FS_VARYINGS */
      .maxFragmentOutputAttachments = (PVR_HAS_FEATURE(dev_info, apple_g5p) || PVR_HAS_FEATURE(dev_info, apple_g9p)) ? 8U : 4U, /* G5P: compact UNORM8; G9P: overflow >4 */
      .maxFragmentDualSrcAttachments = 0U, /* Requires dualSrcBlend */
      .maxFragmentCombinedOutputResources = (PVR_HAS_FEATURE(dev_info, apple_g5p) || PVR_HAS_FEATURE(dev_info, apple_g9p)) ? 8U : 4U,

      /* Compute Shader Limits */
      .maxComputeSharedMemorySize = 16U * 1024U,
      .maxComputeWorkGroupCount = {
         [0] = (64U * 1024U) - 1,
         [1] = (64U * 1024U) - 1,
         [2] = (64U * 1024U) - 1,
      },
      /* G5P: 256 (AGXMetalA9: 512 per threadgroup, maxThreadsPerThreadgroup; Rogue's CDM: 32 lanes x 16
       * tasks per USC). Barriers above 32 lanes are Apple's software barrier (g5p_barrier.h); a pipeline whose
       * temporaries cannot keep every task of a barriered workgroup resident is refused at creation
       * (pvr_arch_g5p_compute.c). G9P: 512, 16 tasks with 16 registers each in bank 1 and the rest
       * in bank 0 (pvr_arch_g9p.c). */
      .maxComputeWorkGroupInvocations =
         PVR_HAS_FEATURE(dev_info, apple_g9p) ? 512U :
         PVR_HAS_FEATURE(dev_info, apple_g5p) ? 256U : 128U,
      .maxComputeWorkGroupSize = {
        [0] = PVR_HAS_FEATURE(dev_info, apple_g9p) ? 512U :
              PVR_HAS_FEATURE(dev_info, apple_g5p) ? 256U : 128U,
        [1] = PVR_HAS_FEATURE(dev_info, apple_g9p) ? 512U :
              PVR_HAS_FEATURE(dev_info, apple_g5p) ? 256U : 128U,
        [2] = 64U,
      },

      /* Rasterization Limits */
      .subPixelPrecisionBits = 4U,
      .subTexelPrecisionBits = 8U,
      .mipmapPrecisionBits = 8U,

      .maxDrawIndexedIndexValue = UINT32_MAX,
      .maxDrawIndirectCount = 2U * 1024U * 1024U * 1024U,
      .maxSamplerLodBias = 16.0f,
      .maxSamplerAnisotropy = 16.0f, /* Requires samplerAnisotropy */
      .maxViewports = 1U, /* Requires multiViewport */

      .maxViewportDimensions[0] = apple_8k ? 8192U : 4096U,
      .maxViewportDimensions[1] = apple_8k ? 8192U : 4096U,
      /* at least [-2 * maxViewportDimensions, 2 * maxViewportDimensions - 1] */
      .viewportBoundsRange[0] = apple_8k ? -16384.0f : -8192.0f,
      .viewportBoundsRange[1] = apple_8k ? 16383.0f : 8191.0f,

      .viewportSubPixelBits = 0U,
      .minMemoryMapAlignment = pdevice->ws->page_size,
      .minTexelBufferOffsetAlignment = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .minUniformBufferOffsetAlignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
      .minStorageBufferOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      .minTexelOffset = -8,
      .maxTexelOffset = 7U,

      /* Requires shaderImageGatherExtended */
      .minTexelGatherOffset = -8,
      .maxTexelGatherOffset = 7U,

      /* Requires sampleRateShading */
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.5f,
      .subPixelInterpolationOffsetBits = 4U,

      .maxFramebufferWidth = apple_8k ? 8192U : 4096U,
      .maxFramebufferHeight = apple_8k ? 8192U : 4096U,
      .maxFramebufferLayers = 256U,

      /* Note: update nir_shader_compiler_options.max_samples when changing this. */
      .framebufferColorSampleCounts = sample_counts,
      .framebufferDepthSampleCounts = sample_counts,
      .framebufferStencilSampleCounts = sample_counts,
      .framebufferNoAttachmentsSampleCounts = sample_counts,
      .maxColorAttachments = (PVR_HAS_FEATURE(dev_info, apple_g5p) || PVR_HAS_FEATURE(dev_info, apple_g9p)) ? 8U : 4U, /* G5P: 5..8 compact UNORM8 targets (pvr_g5p_mrt.h); G9P: targets past 4 in memory */
      .sampledImageColorSampleCounts = sample_counts,
      .sampledImageIntegerSampleCounts = sample_counts,
      .sampledImageDepthSampleCounts = sample_counts,
      .sampledImageStencilSampleCounts = sample_counts,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT, /* Requires shaderStorageImageMultisample */
      .maxSampleMaskWords = 1U,
      .timestampComputeAndGraphics = PVR_HAS_FEATURE(dev_info, apple_g9p),
      .timestampPeriod = PVR_HAS_FEATURE(dev_info, apple_g9p) ? 1.0f : 0.0f,

      .maxClipDistances = PVR_MAX_USER_PLANES,
      .maxCullDistances = PVR_HAS_FEATURE(dev_info, apple_g5p) ? 0U : PVR_MAX_USER_PLANES, /* no shaderCullDistance */
      .maxCombinedClipAndCullDistances = PVR_MAX_USER_PLANES,

      .discreteQueuePriorities = 2U,

      .pointSizeRange[0] = PVR_POINT_SIZE_RANGE_MIN,
      .pointSizeRange[1] = PVR_POINT_SIZE_RANGE_MAX,
      .pointSizeGranularity = PVR_POINT_SIZE_GRANULARITY,

      .lineWidthRange[0] = PVR_LINE_WIDTH_MIN,
      .lineWidthRange[1] = PVR_LINE_WIDTH_MAX,
      .lineWidthGranularity = PVR_LINE_WIDTH_GRANULARITY,

      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .optimalBufferCopyRowPitchAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .nonCoherentAtomSize = 1U,

      /* Vulkan 1.1 */
      .subgroupSize = PVR_HAS_FEATURE(dev_info, apple_g5p) ? 1U : ROGUE_MAX_INSTANCES_PER_TASK,
      .subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                     VK_SUBGROUP_FEATURE_VOTE_BIT |
                                     VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                     VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                     VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
                                     VK_SUBGROUP_FEATURE_CLUSTERED_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_BIT |
                                     VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT,
      .subgroupQuadOperationsInAllStages = false,
      .protectedNoFault = false,

      /* Vulkan 1.2 */
      .maxUpdateAfterBindDescriptorsInAllPools = 0,
      .shaderUniformBufferArrayNonUniformIndexingNative = false,
      .shaderSampledImageArrayNonUniformIndexingNative = false,
      .shaderStorageBufferArrayNonUniformIndexingNative = false,
      .shaderStorageImageArrayNonUniformIndexingNative = false,
      .shaderInputAttachmentArrayNonUniformIndexingNative = false,
      .robustBufferAccessUpdateAfterBind = false,
      .quadDivergentImplicitLod = false,
      .maxPerStageDescriptorUpdateAfterBindSamplers = 0,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = 0,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = 0,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = 0,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = 0,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments = 0,
      .maxPerStageUpdateAfterBindResources = 0,
      .maxDescriptorSetUpdateAfterBindSamplers = 0,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = 0,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 0,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = 0,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 0,
      .maxDescriptorSetUpdateAfterBindSampledImages = 0,
      .maxDescriptorSetUpdateAfterBindStorageImages = 0,
      .maxDescriptorSetUpdateAfterBindInputAttachments = 0,
      .filterMinmaxSingleComponentFormats = false,
      .filterMinmaxImageComponentMapping = false,
      .framebufferIntegerColorSampleCounts = sample_counts,

      /* Vulkan 1.0 / VK_KHR_maintenance2 */
      .pointClippingBehavior =
         VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY,

      /* Vulkan 1.1 / VK_KHR_maintenance3 */
      .maxPerSetDescriptors = PVR_MAX_DESCRIPTORS_PER_SET,
      .maxMemoryAllocationSize = max_memory_alloc_size,

      /* Vulkan 1.1 / VK_KHR_multiview */
      .maxMultiviewViewCount = PVR_MAX_MULTIVIEW,
      .maxMultiviewInstanceIndex = (1 << 27) - 1,

      /* Vulkan 1.2 / VK_KHR_driver_properties */
      .driverID = VK_DRIVER_ID_IMAGINATION_OPEN_SOURCE_MESA,
      .driverName = "Imagination open-source Mesa driver",
      .driverInfo = "Mesa " PACKAGE_VERSION MESA_GIT_SHA1,
      .conformanceVersion = {
         .major = 1,
         .minor = 4,
         .subminor = 3,
         .patch = 3,
      },

      /* VK_EXT_extended_dynamic_state3 */
      .dynamicPrimitiveTopologyUnrestricted = false,

      /* Vulkan 1.3 / VK_EXT_inline_uniform_block */
      .maxInlineUniformBlockSize = 256U,
      .maxPerStageDescriptorInlineUniformBlocks = 4U,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4U,
      .maxDescriptorSetInlineUniformBlocks = 4U,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4U,

      /* VK_EXT_map_memory_placed */
      .minPlacedMemoryMapAlignment = pdevice->ws->page_size,

      /* VK_EXT_provoking_vertex */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = false,

      /* Vulkan 1.1 / VK_KHR_robustness2 */
      .robustStorageBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
      .robustUniformBufferAccessSizeAlignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,

      /* Vulkan 1.2 / VK_KHR_shader_float_controls */
      .denormBehaviorIndependence =
         VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY,
      .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
      .shaderSignedZeroInfNanPreserveFloat16 = true,
      .shaderSignedZeroInfNanPreserveFloat32 = true,
      .shaderSignedZeroInfNanPreserveFloat64 = true,
      .shaderDenormPreserveFloat16 = true,
      .shaderDenormPreserveFloat32 = false,
      .shaderDenormPreserveFloat64 = true,
      .shaderDenormFlushToZeroFloat16 = false,
      .shaderDenormFlushToZeroFloat32 = false,
      .shaderDenormFlushToZeroFloat64 = false,
      .shaderRoundingModeRTEFloat16 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTEFloat32 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTEFloat64 = usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat16 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat32 = !usc_alu_roundingmode_rne,
      .shaderRoundingModeRTZFloat64 = !usc_alu_roundingmode_rne,

      /* Vulkan 1.3 / VK_KHR_shader_integer_dot_product */
      .integerDotProduct8BitUnsignedAccelerated = false,
      .integerDotProduct8BitSignedAccelerated = false,
      .integerDotProduct8BitMixedSignednessAccelerated = false,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = false,
      .integerDotProduct4x8BitPackedSignedAccelerated = false,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProduct16BitUnsignedAccelerated = false,
      .integerDotProduct16BitSignedAccelerated = false,
      .integerDotProduct16BitMixedSignednessAccelerated = false,
      .integerDotProduct32BitUnsignedAccelerated = false,
      .integerDotProduct32BitSignedAccelerated = false,
      .integerDotProduct32BitMixedSignednessAccelerated = false,
      .integerDotProduct64BitUnsignedAccelerated = false,
      .integerDotProduct64BitSignedAccelerated = false,
      .integerDotProduct64BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating16BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating32BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating64BitMixedSignednessAccelerated = false,

      /* Vulkan 1.3 / VK_EXT_subgroup_size_control */
      .minSubgroupSize = PVR_HAS_FEATURE(dev_info, apple_g5p) ? 1U : ROGUE_MAX_INSTANCES_PER_TASK,
      .maxSubgroupSize = PVR_HAS_FEATURE(dev_info, apple_g5p) ? 1U : ROGUE_MAX_INSTANCES_PER_TASK,
      .maxComputeWorkgroupSubgroups = PVR_HAS_FEATURE(dev_info, apple_g5p) ?
                                       256U : (PVR_HAS_FEATURE(dev_info, apple_g9p) ? 256U : 128U) / ROGUE_MAX_INSTANCES_PER_TASK,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,

      /* Vulkan 1.2 / VK_KHR_timeline_semaphore */
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,

      /* Vulkan 1.3 / VK_EXT_texel_buffer_alignment */
      .storageTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = PVR_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      .uniformTexelBufferOffsetSingleTexelAlignment = false,

      /* Vulkan 1.3 / VK_KHR_maintenance4 */
      .maxBufferSize = max_memory_alloc_size,

      /* Vulkan 1.4 / VK_KHR_maintenance5 */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = true,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = false,
      .depthStencilSwizzleOneSupport = false,
      .polygonModePointSize = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = true,

      /* Vulkan 1.4 / VK_EXT_vertex_attribute_divisor / VK_KHR_vertex_attribute_divisor */
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,

      /* VK_EXT_custom_border_color */
      .maxCustomBorderColorSamplers =
         get_custom_border_color_samplers(&pdevice->dev_info),

      /* EXT_transform_feedback */
      .maxTransformFeedbackStreams = PVR_XFB_MAX_STREAMS,
      .maxTransformFeedbackBuffers = PVR_XFB_MAX_BUFFERS,
      .maxTransformFeedbackBufferSize = UINT32_MAX,
      .maxTransformFeedbackStreamDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataSize = PVR_XFB_MAX_DATA_SIZE,
      .maxTransformFeedbackBufferDataStride = PVR_XFB_MAX_DATA_STRIDE,
      .transformFeedbackQueries = PVR_HAS_FEATURE(dev_info, apple_g9p),
      .transformFeedbackStreamsLinesTriangles = false,
      .transformFeedbackRasterizationStreamSelect = false,
      .transformFeedbackDraw = true,

      /* VK_EXT_physical_device_drm */
      .drmHasPrimary = pdevice->has_primary,
      .drmPrimaryMajor = (int64_t) major(pdevice->primary_devid),
      .drmPrimaryMinor = (int64_t) minor(pdevice->primary_devid),
      .drmHasRender = true,
      .drmRenderMajor = (int64_t) major(pdevice->render_devid),
      .drmRenderMinor = (int64_t) minor(pdevice->render_devid),

      /* Vulkan 1.2 / VK_KHR_depth_stencil_resolve */
      .supportedDepthResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .supportedStencilResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
      .independentResolveNone = true,
      .independentResolve = true,

      /* VK_KHR_push_descriptor */
      .maxPushDescriptors = PVR_MAX_PUSH_DESCRIPTORS,

      /* VK_KHR_line_rasterization */
      .lineSubPixelPrecisionBits = line_sub_pixel_precision_bits,

      /* VK_KHR_maintenance7 */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = false,
      .maxDescriptorSetTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_UNIFORM_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = PVR_MAX_DESCRIPTOR_SET_STORAGE_DYNAMIC_BUFFERS,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = PVR_MAX_DYNAMIC_BUFFERS,
   };

   if (PVR_HAS_FEATURE(dev_info, apple_g5p))
      snprintf(properties->driverName, sizeof(properties->driverName), "Mesa PowerVR G5P");
   /* the A7: compute only, one task (32 lanes) per workgroup, Nx1x1 (g3/g3_compute.h) */
   if (PVR_HAS_FEATURE(dev_info, apple_g3)) {
      snprintf(properties->driverName, sizeof(properties->driverName), "Mesa PowerVR G3 (A7, compute only)");
      properties->maxComputeWorkGroupInvocations = 32U;
      properties->maxComputeWorkGroupSize[0] = 32U;
      properties->maxComputeWorkGroupSize[1] = 1U;
      properties->maxComputeWorkGroupSize[2] = 1U;
   }

   if (strlen(pdevice->instance->drirc.debug.force_vk_devicename) > 0) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "%s",
               pdevice->instance->drirc.debug.force_vk_devicename);
   } else if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support)) {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s MC%u",
               dev_info->ident.series_name,
               dev_info->ident.public_name,
               dev_runtime_info->core_count);
   } else {
      snprintf(properties->deviceName,
               sizeof(properties->deviceName),
               "PowerVR %s %s",
               dev_info->ident.series_name,
               dev_info->ident.public_name);
   }

   return true;
}

static bool pvr_physical_device_setup_pipeline_cache(
   struct pvr_physical_device *const pdevice)
{
#ifdef ENABLE_SHADER_CACHE
   const struct pvr_instance *instance = pdevice->instance;
   char device_id[BLAKE3_KEY_LEN * 2 + 1];
   char driver_id[BLAKE3_KEY_LEN * 2 + 1];

   _mesa_blake3_format(device_id, pdevice->device_uuid);
   _mesa_blake3_format(driver_id, instance->driver_build_sha);

   pdevice->vk.disk_cache = disk_cache_create(device_id, driver_id, 0U);
   return !!pdevice->vk.disk_cache;
#else
   return true;
#endif /* ENABLE_SHADER_CACHE */
}

static void
pvr_get_device_uuid(const struct pvr_device_info *dev_info,
                    uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   uint64_t bvnc = pvr_get_packed_bvnc(dev_info);
   static const char *device_str = "pvr";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, device_str, strlen(device_str));
   _mesa_blake3_update(&blake3_ctx, &bvnc, sizeof(bvnc));
   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_get_cache_uuid(const struct pvr_physical_device *const pdevice,
                   uint8_t uuid_out[const static BLAKE3_KEY_LEN])
{
   const struct pvr_instance *instance = pdevice->instance;
   static const char *cache_str = "cache";
   blake3_hasher blake3_ctx;

   _mesa_blake3_init(&blake3_ctx);
   _mesa_blake3_update(&blake3_ctx, cache_str, strlen(cache_str));
   _mesa_blake3_update(&blake3_ctx,
                     pdevice->device_uuid,
                     sizeof(pdevice->device_uuid));
   _mesa_blake3_update(&blake3_ctx,
                     instance->driver_build_sha,
                     sizeof(instance->driver_build_sha));
   _mesa_blake3_final(&blake3_ctx, uuid_out);
}

static void
pvr_physical_device_setup_uuids(struct pvr_physical_device *const pdevice)
{
   const struct pvr_instance *instance = pdevice->instance;

   pvr_get_device_uuid(&pdevice->dev_info, pdevice->device_uuid);
   pvr_get_cache_uuid(pdevice, pdevice->cache_uuid);

   memcpy(pdevice->vk.properties.driverUUID,
          instance->driver_build_sha,
          sizeof(pdevice->vk.properties.driverUUID));

   memcpy(pdevice->vk.properties.deviceUUID,
          pdevice->device_uuid,
          sizeof(pdevice->vk.properties.deviceUUID));

   memcpy(pdevice->vk.properties.pipelineCacheUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.pipelineCacheUUID));

   memcpy(pdevice->vk.properties.shaderBinaryUUID,
          pdevice->cache_uuid,
          sizeof(pdevice->vk.properties.shaderBinaryUUID));
}

static bool pvr_device_is_conformant(const struct pvr_device_info *info)
{
   const uint64_t bvnc = pvr_get_packed_bvnc(info);
   switch (bvnc) {
   case PVR_BVNC_PACK(36, 52, 104, 182):
   case PVR_BVNC_PACK(36, 53, 104, 796):
      return true;

   default:
      break;
   }

   return false;
}



static inline uint64_t
pvr_compute_heap_size(const struct pvr_physical_device *pdevice,
                      struct pvr_instance *instance)
{
   uint64_t total;
   if (!os_get_total_physical_memory(&total))
      return PVR_MAX_MEMORY_ALLOCATION_SIZE;
   const float percent = instance->drirc.misc.heap_memory_percent;
   if (percent == OS_GPU_HEAP_SIZE_HEURISTIC &&
       PVR_HAS_FEATURE(&pdevice->dev_info, apple_g5p)) {
      uint64_t page_size;
      if (!os_get_page_size(&page_size))
         return PVR_MAX_MEMORY_ALLOCATION_SIZE;
      /* This device class limits the GPU working set to two thirds of RAM. */
      return ALIGN_POT(total * 2 / 3, page_size);
   }
   return os_gpu_heap_size_calculate(total, percent, NULL);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice);

VkResult pvr_physical_device_init(struct pvr_physical_device *pdevice,
                                  struct pvr_instance *instance,
                                  drmDevicePtr drm_render_device,
                                  drmDevicePtr drm_display_device)
{
   struct vk_physical_device_dispatch_table dispatch_table;
   struct vk_device_extension_table supported_extensions;
   struct vk_properties supported_properties;
   struct vk_features supported_features;
   struct pvr_winsys *ws;
   struct stat primary_stat = { 0 }, render_stat = { 0 };
   char *primary_path;
   char *display_path;
   char *render_path;
   VkResult result;

   render_path = vk_strdup(&instance->vk.alloc,
                           drm_render_device->nodes[DRM_NODE_RENDER],
                           VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!render_path) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto err_out;
   }

   if (instance->vk.enabled_extensions.KHR_display && drm_display_device) {
      display_path = vk_strdup(&instance->vk.alloc,
                               drm_display_device->nodes[DRM_NODE_PRIMARY],
                               VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!display_path) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto err_vk_free_render_path;
      }
   } else {
      display_path = NULL;
   }

   primary_path = drm_render_device->nodes[DRM_NODE_PRIMARY];
   pdevice->has_primary = false;
   pdevice->primary_devid = 0;
   if (!stat(primary_path, &primary_stat)) {
      pdevice->has_primary = true;
      pdevice->primary_devid = primary_stat.st_rdev;
   }

   if (stat(render_path, &render_stat) != 0) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "failed to stat DRM render node %s",
                         render_path);
      goto err_vk_free_display_path;
   }
   pdevice->render_devid = render_stat.st_rdev;

   result =
      pvr_winsys_create(render_path, display_path, true, true,
                        &instance->vk.alloc, &ws);
   if (result != VK_SUCCESS)
      goto err_vk_free_display_path;

   pdevice->instance = instance;
   pdevice->render_path = render_path;
   pdevice->display_path = display_path;
   pdevice->ws = ws;

   result = ws->ops->device_info_init(ws,
                                      &pdevice->dev_info,
                                      &pdevice->dev_runtime_info);
   if (result != VK_SUCCESS)
      goto err_pvr_winsys_destroy;

   if (!pvr_device_is_conformant(&pdevice->dev_info)) {
      /* Android HAL clients have no environment to opt in with, and its
       * Android.mk only builds this driver into an image for such a device.
       */
      if (!DETECT_OS_ANDROID &&
          !os_get_option("PVR_I_WANT_A_BROKEN_VULKAN_DRIVER")) {
         result = vk_errorf(instance,
                            VK_ERROR_INCOMPATIBLE_DRIVER,
                            "WARNING: powervr is not a conformant Vulkan "
                            "implementation for %s. Pass "
                            "PVR_I_WANT_A_BROKEN_VULKAN_DRIVER=1 if you know "
                            "what you're doing.",
                            pdevice->dev_info.ident.public_name);
         goto err_pvr_winsys_destroy;
      }

      vk_warn_non_conformant_implementation("powervr");
   }

   /* Setup available memory heaps and types */
   pdevice->memory.memoryHeapCount = 1;
   pdevice->memory.memoryHeaps[0].size = pvr_compute_heap_size(pdevice, instance);
   pdevice->memory.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;

   pdevice->memory.memoryTypeCount = 1;
   pdevice->memory.memoryTypes[0].propertyFlags =
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pdevice->memory.memoryTypes[0].heapIndex = 0;

   pvr_physical_device_get_supported_extensions(&supported_extensions, instance);
   /*
    * G9P draws do not apply the dynamic color write enables (the targets' masks are in the
    * pipeline's fragment program): Zink switched targets off on a pipeline it reused and they
    * were written all the same (dEQP draw_buffers_indexed.random after other tests)
    */
   if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g9p))
      supported_extensions.EXT_color_write_enable = false;
   pvr_physical_device_get_supported_features(&pdevice->dev_info,
                                              &supported_features);
   /*
    * G9P: a texel fetch outside its level reads 0 (lower_txf()), and a
    * storage image access outside the view reads 0 or is dropped
    * (lower_storage_image()), so image accesses are robust. With robust
    * buffer access, Zink then offers GL_KHR_robustness.
    */
   if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g9p)) {
      supported_extensions.EXT_image_robustness = true;
      supported_features.robustImageAccess = true;
      /*
       * G9P: a subpass load reads the colour attachment from the tile, as
       * blending does (lower_subpass_load()), in the order the draws were
       * given, so Zink offers framebuffer fetch and advanced blending
       */
      supported_extensions.KHR_dynamic_rendering_local_read = true;
      supported_features.dynamicRenderingLocalRead = true;
   }
   if (!pvr_physical_device_get_properties(pdevice, &supported_properties)) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to collect physical device properties");
      goto err_pvr_winsys_destroy;
   }
   PVR_G5P_HOOK(msaa_limits, pdevice, &supported_properties)
   /* G5P: transform feedback is the vertex program's own stores and a CPU
    * resolve (pvr_g5p_xfb.h): stream 0, no byte-count draws; its stream
    * queries count on the CPU too. No dynamic colour-write enables: G5P compiles the write
    * mask into the fragment program, and Zink makes them dynamic whenever
    * they exist. */
   if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g5p)) {
      supported_features.geometryStreams = false;
      supported_properties.transformFeedbackDraw = false;
      supported_properties.transformFeedbackQueries = true;
      supported_extensions.EXT_color_write_enable = false;
      /* G5P samples every cube seamlessly and ignores VkSamplerCreateFlags' non-seamless bit; not advertising
       * the extension leaves GL's non-seamless cubes to Zink (G9P's 82abaf9be98 ("pvr/g9p: non-seamless cube maps") builds them natively
       * on the A10) */
      supported_extensions.EXT_non_seamless_cube_map = false;
      supported_features.nonSeamlessCubeMap = false;
      /* Dual-source blending (source 1 in output halves 8..11): on the A7 a draw with a second colour output
       * writes nothing (tools dual test: ONE, ONE_MINUS_SRC1_COLOR and SRC1_COLOR, ZERO both leave the
       * destination as it was), so it is not advertised there. */
      supported_features.dualSrcBlend = !PVR_HAS_FEATURE(&pdevice->dev_info, apple_g3);
      supported_properties.maxFragmentDualSrcAttachments = supported_features.dualSrcBlend ? 1 : 0;
      supported_features.colorWriteEnable = false; PVR_G5P_HOOK(release9_features, supported_features)
   }
   /*
    * G9P: host image copies through the driver's CPU copies (all its memory
    * is CPU-visible; pvr_arch_g9p_transfer.c)
    */
   if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g9p)) {
      static const VkImageLayout g9p_host_copy_layouts[] = {
         VK_IMAGE_LAYOUT_GENERAL,
         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         VK_IMAGE_LAYOUT_PREINITIALIZED,
         VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
         VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
      };

      supported_extensions.EXT_host_image_copy = true;
      supported_features.hostImageCopy = true;
      supported_properties.copySrcLayoutCount = ARRAY_SIZE(g9p_host_copy_layouts);
      supported_properties.pCopySrcLayouts = (VkImageLayout *)g9p_host_copy_layouts;

      /*
       * Per-pipeline buffer robustness: the compiler bounds every buffer access
       * by default and skips the bounds where a pipeline disables them
       * (pvr_arch_g9p.c, g9p_buffers_robust()). Zink disables them for every GL
       * context that is not a robust one.
       */
      supported_extensions.EXT_pipeline_robustness = true;
      supported_features.pipelineRobustness = true;
      supported_properties.defaultRobustnessStorageBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
      supported_properties.defaultRobustnessUniformBuffers =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
      supported_properties.defaultRobustnessVertexInputs =
         VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS;
      supported_properties.defaultRobustnessImages =
         VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS;
      supported_properties.copyDstLayoutCount = ARRAY_SIZE(g9p_host_copy_layouts);
      supported_properties.pCopyDstLayouts = (VkImageLayout *)g9p_host_copy_layouts;
      /* names the image layouts (pvr_image.c); change it when they change */
      memcpy(supported_properties.optimalTilingLayoutUUID, "G9P layout 1\0\0\0\0", VK_UUID_SIZE);
      supported_properties.identicalMemoryTypeRequirements = true;
   }
   PVR_G5P_HOOK(texel_limits, pdevice, &supported_properties)
   /* The A7 takes the A8's buffer views (pvr_arch_image.c: a linear image PVR_G5P_TBO_WIDTH wide) but reads them
    * through pco, which folds the index by PVR_BUFFER_VIEW_WIDTH: only the first row's elements are addressed.
    * Advertise that many, so that Mesa's PBO uploads by texel buffer, which stopped after 4096 texels, take
    * another path for anything larger. */
   if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g3))
      supported_properties.maxTexelBufferElements = PVR_G5P_TBO_WIDTH;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &pvr_physical_device_entrypoints,
      true);

   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table,
      &wsi_physical_device_entrypoints,
      false);

   result = vk_physical_device_init(&pdevice->vk,
                                    &instance->vk,
                                    &supported_extensions,
                                    &supported_features,
                                    &supported_properties,
                                    &dispatch_table);
   if (result != VK_SUCCESS)
      goto err_pvr_winsys_destroy;

   pvr_physical_device_setup_formats(pdevice);

   pvr_physical_device_setup_uuids(pdevice);

   if (!pvr_physical_device_setup_pipeline_cache(pdevice)) {
      result = vk_errorf(NULL,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to get driver build sha.");
      goto err_vk_physical_device_finish;
   }

   /* The A8's USC forms (g5p_usc.h); one process drives one Apple GPU */
   if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g4p)) {
      g5p_usc_g4p = true;
      /* the A9's instructions where the A8's captured forms cannot express the operands (g5p_usc.h) */
      g5p_usc_g4p_a9_forms = debug_get_bool_option("PVR_A8_A9_FORMS", true);
      /* The A8's depth/stencil layout (pvr_g5p_ds.h): ZLS extents rounded up to powers of two and planes over the
       * ZLS's rectangle. On the iPod every depth and stencil buffer stored by one render and loaded by the next
       * read back right with them, at seven sizes from 640x1136 to 37x29. */
      pvr_g5p_ds_pot_extents = true;
      pvr_g5p_ds_rect_planes = true;
      /* single-level non-power-of-two colour images stay linear (pvr_g5p_tex.h) */
      pvr_g5p_image_a8_linear = true;
      /* linear colour images' memory to whole 32-row tiles (pvr_g5p_image_a8_tile_pad_image()); PVR_A8_TILE_PAD=0
       * gives the exact sizes back */
      pvr_g5p_image_a8_tile_pad = debug_get_bool_option("PVR_A8_TILE_PAD", true);
      /* texelFetch (g5p_usc.h): Apple's read form, which reads every texel right on the iPod touch 6 at level 0
       * (RGBA8, RGBA32F, RGBA32I); a level above 0 with PVR_A8_TEXFETCH_LEVEL=level|scale|apple */
      g5p_usc_g4p_texfetch = 2;
      const char *level = getenv("PVR_A8_TEXFETCH_LEVEL");
      g5p_usc_g4p_texfetch_level = !level ? 0 : !strcmp(level, "level") ? 1 : !strcmp(level, "scale") ? 2 :
                                   !strcmp(level, "apple") ? 3 : 0;
      /* vertex textures in Apple's form, on by default: on the iPod (through Zink) its vertex read passed through a
       * smooth varying and through the position. PVR_A8_VTEX_APPLE=0 turns them off (refused, as before); with it,
       * PVR_A8_VTEX=1 takes the A9's recipe, which read zeros for a vertex texelFetch and whose textureLod locked the
       * TA (g5p_usc.h) */
      g5p_usc_g4p_vtex_apple = debug_get_bool_option("PVR_A8_VTEX_APPLE", true);
      g5p_usc_g4p_vtex = debug_get_bool_option("PVR_A8_VTEX", false) || g5p_usc_g4p_vtex_apple;
      /* fragment texel-buffer reads (g5p_usc.h) */
      g5p_usc_g4p_tbo = debug_get_bool_option("PVR_A8_TBO", true);
      /* float ge selects without the ge relation extension (g5p_usc.h) */
      g5p_usc_g4p_fge_swap = debug_get_bool_option("PVR_A8_FGE_SWAP", true);
      /* gl_FragCoord.z/w by the A8's varying iterator (g5p_usc.h) */
      g5p_usc_g4p_pos_iter = debug_get_bool_option("PVR_A8_POS_ITER", true);
      /* an R8 target's LOAD and a cube sample read by ALU, both in Apple's form from an iOS capture (g5p_usc.h) */
      g5p_usc_g4p_r8_load = debug_get_bool_option("PVR_A8_R8_LOAD", true);
      g5p_usc_g4p_cube_alu = debug_get_bool_option("PVR_A8_CUBE_ALU", true);
      /* and that cube sample with 2D samples, one shared sampler or one each (Apple's multi-image layout, iOS captures) */
      g5p_usc_g4p_cube_slots = g5p_usc_g4p_cube_alu && debug_get_bool_option("PVR_A8_CUBE_SLOTS", true);
   } else if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g5p)) {
      /* the A9: single-level power-of-two colour images twiddled (pvr_g5p_tex.h) */
      pvr_g5p_image_a9_pot_twiddle = debug_get_bool_option("PVR_A9_POT_TWIDDLE", true);
   }

   /* G5P skips refused work by default: a refused program, pass, or draw is
    * named on stderr and skipped instead of failing the command buffer, which
    * Zink and wgpu turn into a lost context or device. PVR_G5P_STRICT_DRAWS=1
    * (or PVR_A8_STRICT=1 on A8) restores the failure unless driconf enables
    * pvr_skip_refused_work. */
   const bool strict = debug_get_bool_option("PVR_G5P_STRICT_DRAWS", false) ||
                       (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g4p) &&
                        debug_get_bool_option("PVR_A8_STRICT", false));
   pdevice->skip_refused_work = PVR_HAS_FEATURE(&pdevice->dev_info, apple_g5p) &&
                                (instance->drirc.misc.pvr_skip_refused_work || !strict);

   pdevice->sync_type = ws->syncobj_type;
   if (ws->job_sync_size) {
      pdevice->sync_type.size = MAX2(pdevice->sync_type.size, ws->job_sync_size);
      pdevice->native_wait_many = pdevice->sync_type.wait_many;
      pdevice->sync_type.wait_many = pvr_sync_wait_many;
   }
   pdevice->sync_types[0] = &pdevice->sync_type;
   pdevice->sync_types[1] = NULL;
   pdevice->sync_types[2] = NULL;
   if (ws->sync_types[1]) {
      pdevice->timeline_sync_type = vk_sync_timeline_get_type(&pdevice->sync_type);
      pdevice->sync_types[1] = &pdevice->timeline_sync_type.sync;
   }
   pdevice->vk.supported_sync_types = pdevice->sync_types;

   pdevice->pco_ctx =
      pco_ctx_create(&pdevice->dev_info, &pdevice->dev_runtime_info, NULL);
   if (!pdevice->pco_ctx) {
      result = vk_errorf(instance,
                         VK_ERROR_INITIALIZATION_FAILED,
                         "Failed to initialize PCO compiler context");
      goto err_free_pipeline_cache;
   }
   pco_ctx_setup_usclib(pdevice->pco_ctx,
                        pco_usclib_0_nir,
                        sizeof(pco_usclib_0_nir));

   result = pvr_wsi_init(pdevice);
   if (result != VK_SUCCESS) {
      vk_error(instance, result);
      goto err_free_pco_ctx;
   }

   return VK_SUCCESS;

err_free_pco_ctx:
   ralloc_free(pdevice->pco_ctx);

err_free_pipeline_cache:
   pvr_physical_device_free_pipeline_cache(pdevice);

err_vk_physical_device_finish:
   vk_physical_device_finish(&pdevice->vk);

err_pvr_winsys_destroy:
   pvr_winsys_destroy(ws);

err_vk_free_display_path:
   vk_free(&instance->vk.alloc, display_path);

err_vk_free_render_path:
   vk_free(&instance->vk.alloc, render_path);

err_out:
   return result;
}

const static VkQueueFamilyProperties pvr_queue_family_properties = {
   .queueFlags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT |
                 VK_QUEUE_TRANSFER_BIT,
   .queueCount = PVR_MAX_QUEUES,
   .timestampValidBits = 0,
   .minImageTransferGranularity = { 1, 1, 1 },
};

void pvr_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice,
   uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2,
                          out,
                          pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   vk_outarray_append_typed (VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = pvr_queue_family_properties;
      if (PVR_HAS_FEATURE(&pdevice->dev_info, apple_g9p))
         p->queueFamilyProperties.timestampValidBits = 64;

      vk_foreach_struct (sType, ext, p->pNext) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES: {
            VkQueueFamilyGlobalPriorityProperties
               *pvr_queue_global_family_properties =
                  (VkQueueFamilyGlobalPriorityProperties *)ext;
            uint32_t priority_index = 0;

            pvr_queue_global_family_properties->priorities[priority_index++] =
               VK_QUEUE_GLOBAL_PRIORITY_LOW;
            pvr_queue_global_family_properties->priorities[priority_index++] =
               VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
            pvr_queue_global_family_properties->priorityCount = priority_index;
            break;
         }
         default:
            vk_debug_ignored_stype(sType);
            break;
         }
      }
   }
}

void pvr_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   pMemoryProperties->memoryProperties = pdevice->memory;

   vk_foreach_struct (sType, ext, pMemoryProperties->pNext) {
      vk_debug_ignored_stype(sType);
   }
}

#define PER_ARCH_FUNCS(arch)                                                  \
   VkResult pvr_##arch##_create_device(                                       \
      struct pvr_physical_device *physical_device,                            \
      const VkDeviceCreateInfo *pCreateInfo,                                  \
      const VkAllocationCallbacks *pAllocator,                                \
      VkDevice *pDevice);                                                     \
                                                                              \
   void pvr_##arch##_destroy_device(struct pvr_device *device,                \
                                    const VkAllocationCallbacks *pAllocator); \
                                                                              \
   struct pvr_format_table pvr_##arch##_get_format_table(void)

PER_ARCH_FUNCS(rogue);

VkResult pvr_CreateDevice(VkPhysicalDevice physicalDevice,
                          const VkDeviceCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkDevice *pDevice)
{
   VK_FROM_HANDLE(pvr_physical_device, pdevice, physicalDevice);

   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   VkResult result = VK_ERROR_INITIALIZATION_FAILED;
   PVR_ARCH_DISPATCH_RET(create_device,
                         arch,
                         result,
                         pdevice,
                         pCreateInfo,
                         pAllocator,
                         pDevice);

   return result;
}

void pvr_DestroyDevice(VkDevice _device,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);

   /* vkDestroyDevice(VK_NULL_HANDLE) is valid and does nothing */
   if (!device)
      return;

   enum pvr_device_arch arch = device->pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH(destroy_device, arch, device, pAllocator);
}

static void
pvr_physical_device_setup_formats(struct pvr_physical_device *const pdevice)
{
   enum pvr_device_arch arch = pdevice->dev_info.ident.arch;
   PVR_ARCH_DISPATCH_RET(get_format_table, arch, pdevice->formats);
}

/* Leave this at the very end, to avoid leakage of HW-defs here */
#define PVR_BUILD_ARCH_ROGUE
#include "pvr_border.h"

static unsigned
get_custom_border_color_samplers(const struct pvr_device_info *dev_info)
{
   assert(dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE);
   return PVR_BORDER_COLOR_TABLE_NR_CUSTOM_ENTRIES;
}
