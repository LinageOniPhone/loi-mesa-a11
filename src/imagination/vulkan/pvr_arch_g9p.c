/* SPDX-License-Identifier: MIT */
/*
 * Compute on Apple's Rogue-derived GPUs (G9P, the A10): pipelines compiled
 * by the G9P backend, dispatches and the end of a compute pass in Apple's
 * CDM record format (g9p_cdm.h). Used on devices with has_apple_g9p in place
 * of the pco/Rogue paths.
 */

#include <inttypes.h>
#include <string.h>

#include "vk_pipeline.h"

#include "hwdef/pvr_hw_utils.h"

#include "util/ralloc.h"
#include "util/blob.h"
#include "util/u_atomic.h"
#include "util/os_time.h"
#include "util/hash_table.h"
#include "nir_serialize.h"

#include "g9p_cdm.h"
#include "g9p_compile.h"

#include "pvr_bo.h"
#include "pvr_cmd_buffer.h"
#include "pvr_csb.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_free_list.h"
#include "pvr_g9p.h"
#include "pvr_image.h"
#include "pvr_g9p_cache.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"

static_assert(ARRAY_SIZE(((struct pvr_g9p_compute_state *)0)->buffers) == G9P_MAX_BUFFERS,
              "pvr_pipeline.h sizes the shader's buffer slots by G9P_MAX_BUFFERS");

/* A single PDS task can address 128 data registers. */
#define G9P_CS_MAX_DMAS (128 / 3)
static_assert(G9P_CS_TEX_BASE + 10 * G9P_MAX_TEXTURES <= 256,
              "the sample encodes 8-bit common-store dwords");

/* Kernel task data: DOUTU source, local-ID and workgroup-ID control words */
#define G9P_KERNEL_DATA_DWORDS 8

static uint32_t
usc_offset(const struct pvr_device *device, const struct pvr_suballoc_bo *bo)
{
   return bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr;
}

VkResult
PVR_PER_ARCH(g9p_device_init)(struct pvr_device *device)
{
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   uint16_t empty[64];
   uint32_t data[4] = { 0 }, code[4];
   VkResult result;

   simple_mtx_init(&device->g9p_vmas.lock, mtx_plain);
   simple_mtx_init(&device->g9p.zls_scratch.lock, mtx_plain);
   simple_mtx_init(&device->g9p.barriers.lock, mtx_plain);
   util_dynarray_init(&device->g9p_vmas.vmas, NULL);
   device->g9p_vmas.ready = true;

   for (unsigned i = 0; i < ARRAY_SIZE(empty); i++)
      empty[i] = 0xc000;
   g9p_usc_empty_kernel(empty);
   result = pvr_gpu_upload_usc(device, empty, sizeof(empty), 64,
                               &device->g9p.empty_kernel);
   if (result != VK_SUCCESS)
      return result;

   g9p_pds_kick_data(data, usc_offset(device, device->g9p.empty_kernel));
   g9p_pds_kick_program(code);
   result = pvr_gpu_upload_pds(device, data, ARRAY_SIZE(data),
                               ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT, code,
                               ARRAY_SIZE(code),
                               ROGUE_CDMCTRL_KERNEL2_CODE_ADDR_ALIGNMENT,
                               cache_line_size, &device->g9p.kick);
   if (result != VK_SUCCESS)
      goto err_free_empty;

   /* The fence blocks read zeroed data, as on iPadOS */
   memset(data, 0, sizeof(data));
   g9p_pds_fence_program(code);
   result = pvr_gpu_upload_pds(device, data, ARRAY_SIZE(data),
                               ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT, code,
                               ARRAY_SIZE(code),
                               ROGUE_CDMCTRL_KERNEL2_CODE_ADDR_ALIGNMENT,
                               cache_line_size, &device->g9p.fence);
   if (result != VK_SUCCESS)
      goto err_free_kick;

   /* G9P_FREE_LIST_MB: another parameter buffer size, for scenes that run out */
   const uint32_t fl_size = getenv("G9P_FREE_LIST_MB")
                               ? (uint32_t)atoi(getenv("G9P_FREE_LIST_MB")) * 1024u * 1024u
                               : G9P_FREE_LIST_SIZE;

   result = pvr_free_list_create(device, fl_size, fl_size, 0, 0,
                                 device->global_free_list, &device->g9p.free_list);
   if (result != VK_SUCCESS)
      goto err_free_fence;

   return VK_SUCCESS;

err_free_fence:
   pvr_bo_suballoc_free(device->g9p.fence.pvr_bo);
err_free_kick:
   pvr_bo_suballoc_free(device->g9p.kick.pvr_bo);
err_free_empty:
   pvr_bo_suballoc_free(device->g9p.empty_kernel);
   return result;
}

void
PVR_PER_ARCH(g9p_device_finish)(struct pvr_device *device)
{
   PVR_PER_ARCH(g9p_meta_finish)(device);
   pvr_free_list_destroy(device->g9p.free_list);
   pvr_bo_suballoc_free(device->g9p.fence.pvr_bo);
   pvr_bo_suballoc_free(device->g9p.kick.pvr_bo);
   pvr_bo_suballoc_free(device->g9p.empty_kernel);
   device->g9p_vmas.ready = false;
   if (device->g9p.zls_scratch.bo) {
      util_dynarray_delete_unordered(&device->g9p_vmas.vmas, struct pvr_winsys_vma *,
                                     device->g9p.zls_scratch.bo->vma);
      pvr_bo_free(device, device->g9p.zls_scratch.bo);
   }
   simple_mtx_destroy(&device->g9p.zls_scratch.lock);
   if (device->g9p.barriers.bo)
      pvr_bo_free(device, device->g9p.barriers.bo);
   simple_mtx_destroy(&device->g9p.barriers.lock);
   util_dynarray_fini(&device->g9p_vmas.vmas);
   simple_mtx_destroy(&device->g9p_vmas.lock);
}

/*
 * The ZLS scratch plane (device->g9p.zls_scratch): its device address, 0 if
 * it cannot be had. Whole tiles of a level with a side under 32 pixels: 32
 * on that side, at most 16384 on the other, 4 bytes of depth and 1 of
 * stencil a pixel.
 */
uint64_t
PVR_PER_ARCH(g9p_zls_scratch)(struct pvr_device *device)
{
   uint64_t addr = 0;

   simple_mtx_lock(&device->g9p.zls_scratch.lock);
   if (!device->g9p.zls_scratch.bo) {
      struct pvr_bo *bo;

      if (pvr_bo_alloc(device, device->heaps.general_heap, G9P_ZLS_SCRATCH_SIZE, 16384,
                       PVR_BO_ALLOC_FLAG_CPU_MAPPED, &bo) == VK_SUCCESS) {
         device->g9p.zls_scratch.bo = bo;
         simple_mtx_lock(&device->g9p_vmas.lock);
         util_dynarray_append_typed(&device->g9p_vmas.vmas, struct pvr_winsys_vma *, bo->vma);
         simple_mtx_unlock(&device->g9p_vmas.lock);
      }
   }
   if (device->g9p.zls_scratch.bo)
      addr = device->g9p.zls_scratch.bo->vma->dev_addr.addr;
   simple_mtx_unlock(&device->g9p.zls_scratch.lock);
   return addr;
}

/* The barrier counters (device->g9p.barriers, G9P_BARRIER_COUNTERS): their device address, 0 if none */
static uint64_t
g9p_barrier_counters(struct pvr_device *device)
{
   uint64_t addr = 0;

   simple_mtx_lock(&device->g9p.barriers.lock);
   if (!device->g9p.barriers.bo) {
      struct pvr_bo *bo;

      if (pvr_bo_alloc(device, device->heaps.general_heap, 8 * G9P_BARRIER_SLOTS, 64,
                       PVR_BO_ALLOC_FLAG_CPU_MAPPED, &bo) == VK_SUCCESS) {
         memset(bo->bo->map, 0, 8 * G9P_BARRIER_SLOTS);
         device->g9p.barriers.bo = bo;
      }
   }
   if (device->g9p.barriers.bo)
      addr = device->g9p.barriers.bo->vma->dev_addr.addr;
   simple_mtx_unlock(&device->g9p.barriers.lock);
   return addr;
}

/*
 * The A10 bounds every buffer access a shader makes unless the pipeline asks
 * otherwise: robust buffer access is the device default (the properties report it),
 * and only VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED for both storage and
 * uniform buffers turns the bounds off. Zink asks for that for every GL context
 * that is not a robust one.
 */
bool
PVR_PER_ARCH(g9p_buffers_robust)(const struct pvr_device *device, const void *pipeline_pnext,
                                 const void *stage_pnext)
{
   const struct vk_pipeline_robustness_state robust_default = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS,
   };
   struct vk_pipeline_robustness_state rs;

   (void)device;
   vk_pipeline_robustness_state_fill(&robust_default, &rs, pipeline_pnext, stage_pnext);
   return rs.storage_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED ||
          rs.uniform_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED;
}

VkResult
PVR_PER_ARCH(g9p_compute_pipeline_compile)(
   struct pvr_device *device,
   const VkComputePipelineCreateInfo *create_info,
   struct pvr_compute_pipeline *pipeline)
{
   struct pvr_g9p_compute_state *state = &pipeline->g9p;
   void *mem_ctx = ralloc_context(NULL);
   struct g9p_shader shader;
   nir_shader *nir;
   VkResult result;
   const bool robust = PVR_PER_ARCH(g9p_buffers_robust)(device, create_info->pNext,
                                                        create_info->stage.pNext);

   result = vk_pipeline_shader_stage_to_nir(&device->vk,
                                            pipeline->base.pipeline_flags,
                                            &create_info->stage,
                                            g9p_spirv_options(),
                                            g9p_nir_options(), mem_ctx, &nir);
   if (result != VK_SUCCESS)
      goto out;

   nir_shader *capture = getenv("G9P_CAPTURE") ? nir_shader_clone(mem_ctx, nir) : NULL;
   nir_shader *again = nir_shader_clone(mem_ctx, nir);

   const int64_t g9p_t0 = os_time_get_nano();

   if (getenv("G9P_PIPELOG"))
      fprintf(stderr, "g9p: compute start %p\n", (void *)state);
   /* the disk cache (pvr_g9p_cache.c) */
   struct disk_cache *dcache = device->pdevice->vk.disk_cache;
   cache_key key;
   const bool keyed = !capture && g9p_cache_key(dcache, nir, NULL, robust, key);
   const int cached = keyed ? g9p_cache_get(dcache, key, &shader, mem_ctx) : 0;
   const bool compiled = cached ? cached > 0 : g9p_compile_compute(nir, &shader, robust, mem_ctx);

   if (keyed && !cached) {
      if (compiled)
         g9p_cache_put(dcache, key, &shader);
      else
         g9p_cache_put_refusal(dcache, key);
   }
   if (getenv("G9P_PIPELOG"))
      fprintf(stderr, "g9p: compute %p compile %" PRId64 " us%s\n", (void *)state,
              (os_time_get_nano() - g9p_t0) / 1000, compiled ? "" : " FAILED");
   if (!compiled) {
      mesa_loge("G9P: compute shader not supported by the backend yet");
      if (capture)
         g9p_capture_failure(capture, &(struct g9p_capture_args){ .stage = MESA_SHADER_COMPUTE });
      result = vk_errorf(device, VK_ERROR_UNKNOWN,
                         "G9P: shader not supported by the backend yet");
      goto out;
   }

   /*
    * A workgroup's tasks are resident together, and too many registers for
    * them hang the GPU (g9p_compute_max_tasks()). 512 invocations, the device
    * limit, take at most 16 in bank 1.
    */
   const uint32_t threads =
      shader.local_size[0] * shader.local_size[1] * shader.local_size[2];
   /*
    * Too many for bank 1: again with the values past what the workgroup's tasks may hold
    * there in bank 0, as A9 compute keeps them (g9p_compile_compute_bank0()); the kick's
    * DOUTU temps allocate bank 0
    */
   state->bank1_regs = 0;
   if (DIV_ROUND_UP(threads, 32) > g9p_compute_max_tasks(shader.num_regs) && !getenv("G9P_NO_BANK0")) {
      const unsigned tasks = DIV_ROUND_UP(threads, 32);
      const unsigned bank1 = tasks <= 2 ? 96 : tasks <= 4 ? 64 : tasks <= 5 ? 40 : tasks <= 6 ? 32 :
                             tasks <= 8 ? 24 : 16;
      struct g9p_shader capped;

      if (g9p_compile_compute_bank0(again, &capped, robust, mem_ctx, bank1) &&
          DIV_ROUND_UP(threads, 32) <= g9p_compute_max_tasks(capped.a9_bank1_regs)) {
         shader = capped;
         state->bank1_regs = capped.a9_bank1_regs;
      }
   }
   if (DIV_ROUND_UP(threads, 32) > g9p_compute_max_tasks(state->bank1_regs ? state->bank1_regs : shader.num_regs)) {
      mesa_loge("G9P: %u invocations of %u registers each do not fit the USC", threads,
                shader.num_regs);
      result = vk_errorf(device, VK_ERROR_UNKNOWN,
                         "G9P: %u invocations of %u registers each do not fit the USC",
                         threads, shader.num_regs);
      goto out;
   }
   /* G9P_CAPTURE_REGS (any value): compiled compute shaders too; G9P_PIPELOG: their hash */
   if (capture && getenv("G9P_CAPTURE_REGS"))
      g9p_capture_failure(capture, &(struct g9p_capture_args){ .stage = MESA_SHADER_COMPUTE });
   if (getenv("G9P_PIPELOG")) {
      struct blob blob;

      blob_init(&blob);
      nir_serialize(&blob, capture ? capture : nir, false);
      state->g9p_hash = blob.out_of_memory ? 0 : _mesa_hash_data(blob.data, blob.size);
      fprintf(stderr, "g9p: compute pipeline %p cs %08x%s regs %u buffers %u shared %u local %ux%ux%u\n",
              (void *)state, state->g9p_hash,
              capture ? "" : " (compiled nir)", shader.num_regs, shader.num_buffers,
              shader.shared_size, shader.local_size[0], shader.local_size[1], shader.local_size[2]);
      blob_finish(&blob);
   }

   result = pvr_gpu_upload_usc(device, shader.code, shader.code_size, 64,
                               &state->shader_bo);
   if (result != VK_SUCCESS)
      goto out;

   state->num_textures = shader.num_textures;
   memcpy(state->textures, shader.textures, shader.num_textures * sizeof(shader.textures[0]));
   state->num_buffers = shader.num_buffers;
   for (unsigned i = 0; i < shader.num_buffers; i++) {
      state->buffers[i].set = shader.buffers[i].set;
      state->buffers[i].binding = shader.buffers[i].binding;
   }
   state->num_regs = shader.num_regs;
   state->uses_workgroup_id = shader.uses_workgroup_id;
   memcpy(state->local_size, shader.local_size, sizeof(state->local_size));
   state->shared_size = shader.shared_size;
   state->shared_spill_stride = shader.shared_spill_stride;

out:
   ralloc_free(mem_ctx);
   return result;
}

static void
emit_record(struct pvr_csb *csb, const struct g9p_cdm_record *rec)
{
   uint32_t *w = pvr_arch_csb_alloc_dwords(csb, 8);

   if (w)
      memcpy(w, rec->w, sizeof(rec->w));
}

/*
 * One dispatch: a DMA task loading the buffer addresses (from the bound
 * descriptor sets) and the thread count into the common store, then the
 * kernel, whose PDS program writes the workgroup ID into threadgroup words
 * 0-1 and kicks the USC.
 */
/*
 * A storage image view's record (struct g9p_storage_image): its level's
 * texels from its first layer, the layer stride (a 3D image's slices are
 * layers, pvr_image.c), and the twiddle box's shorter side, which the
 * level's power-of-two physical extent gives (as the sampler and the
 * transfers lay the texels out)
 */
void
PVR_PER_ARCH(g9p_storage_image_record)(const struct pvr_image_view *iview,
                                       struct g9p_storage_image *rec)
{
   const struct pvr_image *image = pvr_image_view_get_image(iview);
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   const unsigned level = iview->vk.base_mip_level;
   const bool is3d = iview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;

   memset(rec, 0, sizeof(*rec));
   rec->base = pvr_image_addr(image).addr + plane->offset + plane->mip_levels[level].offset +
               (is3d ? 0 : iview->vk.base_array_layer * plane->layer_size);
   rec->layer_stride = plane->layer_size;
   rec->width = iview->vk.extent.width;
   rec->height = iview->vk.extent.height;
   rec->layers = is3d ? iview->vk.extent.depth : iview->vk.layer_count;
   if (image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
       image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      const uint32_t pw = u_minify(plane->physical_extent.width, level);
      const uint32_t ph = u_minify(plane->physical_extent.height, level);

      rec->bits = util_logbase2(util_next_power_of_two(MAX2(MIN2(pw, ph), 1)));
      rec->row_bytes = vk_format_get_blocksize(iview->vk.format);
   } else {
      rec->row_bytes = plane->mip_levels[level].pitch;
   }
}

VkResult
PVR_PER_ARCH(g9p_cmd_dispatch)(struct pvr_cmd_buffer *cmd_buffer,
                               struct pvr_sub_cmd_compute *sub_cmd,
                               const uint32_t group_count[static 3],
                               uint64_t indirect)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_compute_pipeline *pipeline = cmd_buffer->state.compute_pipeline;
   const struct pvr_g9p_compute_state *state = &pipeline->g9p;
   const struct pvr_descriptor_state *desc = &cmd_buffer->state.compute_desc_state;
   const unsigned n = state->num_buffers;
   const uint32_t threads =
      state->local_size[0] * state->local_size[1] * state->local_size[2];
   const uint32_t count = threads | threads << 16;
   struct pvr_suballoc_bo *uniforms_bo;
   uint32_t uniforms[2 * G9P_MAX_BUFFERS + 4] = { 0 };
   uint32_t bind_data[4 * (G9P_MAX_BUFFERS + 2) + 4] = { 0 };
   uint32_t bind_code[G9P_MAX_BUFFERS + 3];
   const unsigned common_dwords = state->num_textures
      ? g9p_tex_sampler(G9P_CS_TEX_BASE, state->num_textures, state->num_textures)
      : 2 * n + 1;
   uint32_t kernel_data[G9P_KERNEL_DATA_DWORDS] = { 0 }, kernel_code[8];
   bool from_uniforms[G9P_MAX_BUFFERS] = { false };
   struct pvr_pds_upload bind, kernel;
   unsigned bind_dwords, ctrl0, nc = 0;
   VkResult result;

   /*
    * Shared variables in memory (a9_spill_shared(): a shader with atomics on them):
    * a region of the pipeline's stride per workgroup, for this dispatch
    */
   struct pvr_bo *shared_spill = NULL;

   if (state->shared_spill_stride && indirect)
      return vk_errorf(cmd_buffer, VK_ERROR_FEATURE_NOT_PRESENT,
                       "G9P: an indirect dispatch of shared variables in memory");
   if (state->shared_spill_stride) {
      const uint64_t groups = (uint64_t)group_count[0] * group_count[1] * group_count[2];
      struct pvr_suballoc_bo *owner;

      if (groups > (64u << 20) / state->shared_spill_stride)
         return vk_errorf(cmd_buffer, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                          "G9P: %" PRIu64 " workgroups of %u bytes of shared variables in memory",
                          groups, state->shared_spill_stride);
      owner = vk_zalloc(&cmd_buffer->device->vk.alloc, sizeof(*owner), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!owner)
         return vk_error(cmd_buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
      result = pvr_bo_alloc(cmd_buffer->device, cmd_buffer->device->heaps.general_heap,
                            groups * state->shared_spill_stride, 64, PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                            &shared_spill);
      if (result != VK_SUCCESS) {
         vk_free(&cmd_buffer->device->vk.alloc, owner);
         return result;
      }
      /* freed with the command buffer's uploads (pvr_arch_g5p_compute.c does the same) */
      owner->allocator = pvr_cmd_suballocator(cmd_buffer->device, &cmd_buffer->device->suballoc_general);
      owner->bo = shared_spill;
      owner->dev_addr = shared_spill->vma->dev_addr;
      owner->size = groups * state->shared_spill_stride;
      list_add(&owner->link, &cmd_buffer->bo_list);
   }

   /*
    * Values the DMA copies that are not in descriptor memory: the
    * push-constant buffer's address and the thread count.
    */
   for (unsigned k = 0; k < n; k++) {
      if (state->buffers[k].set == G9P_SHARED_SPILL) {
         uniforms[2 * k] = shared_spill ? shared_spill->vma->dev_addr.addr : 0;
         uniforms[2 * k + 1] = shared_spill ? shared_spill->vma->dev_addr.addr >> 32 : 0;
         from_uniforms[k] = true;
      }
      if (state->buffers[k].set == G9P_NUM_WORKGROUPS) {
         /* gl_NumWorkGroups: x and y in binding 0's slot, z in binding 1's */
         uniforms[2 * k] = group_count[state->buffers[k].binding ? 2 : 0];
         uniforms[2 * k + 1] = state->buffers[k].binding ? 0 : group_count[1];
      }
      if (state->buffers[k].set == G9P_BARRIER_COUNTERS) {
         const uint64_t addr = g9p_barrier_counters(cmd_buffer->device);

         if (!addr)
            return vk_error(cmd_buffer, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         uniforms[2 * k] = addr;
         uniforms[2 * k + 1] = addr >> 32;
         from_uniforms[k] = true;
      }
      if (state->buffers[k].set == G9P_PUSH_CONSTANTS) {
         const struct pvr_push_constants *pc =
            &cmd_buffer->state.push_consts[PVR_STAGE_ALLOCATION_COMPUTE];

         uniforms[2 * k] = pc->dev_addr.addr;
         uniforms[2 * k + 1] = pc->dev_addr.addr >> 32;
      }
      if (state->buffers[k].set < PVR_MAX_DESCRIPTOR_SETS &&
          (state->buffers[k].binding & G9P_BINDING_DESCRIPTOR)) {
         /* a storage image's record: the descriptor's own address */
         const struct pvr_descriptor_set *set = desc->sets[state->buffers[k].set];
         const unsigned element =
            (state->buffers[k].binding & ~G9P_BINDING_FLAGS) >> G9P_BINDING_ELEMENT_SHIFT;
         const unsigned b = state->buffers[k].binding & BITFIELD_MASK(G9P_BINDING_ELEMENT_SHIFT);
         uint64_t addr;

         if (!set || !set->layout || b >= set->layout->binding_count)
            return vk_error(cmd_buffer, VK_ERROR_UNKNOWN);
         addr = set->dev_addr.addr + set->layout->bindings[b].offset +
                element * set->layout->bindings[b].stride;
         uniforms[2 * k] = addr;
         uniforms[2 * k + 1] = addr >> 32;
         from_uniforms[k] = true;
      } else if (state->buffers[k].set < PVR_MAX_DESCRIPTOR_SETS) {
         /* a dynamic buffer has no descriptor in set memory (binding offset ~0) */
         const unsigned element =
            (state->buffers[k].binding & ~G9P_BINDING_FLAGS) >> G9P_BINDING_ELEMENT_SHIFT;
         const unsigned b = state->buffers[k].binding & BITFIELD_MASK(G9P_BINDING_ELEMENT_SHIFT);

         if (!pvr_descriptor_set_dynamic_slot(desc->sets[state->buffers[k].set], b, element,
                                              state->buffers[k].binding & G9P_BINDING_SIZE,
                                              &uniforms[2 * k], &from_uniforms[k]))
            return vk_error(cmd_buffer, VK_ERROR_UNKNOWN);
      }
   }
   uniforms[2 * n] = count;
   const unsigned fetch_sampler_dword = 2 * n + 2;
   unsigned upload_dwords = 2 * n + 1;
   if (state->num_textures) {
      const VkSamplerCreateInfo fetch_info = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
         .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
         .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         .maxLod = VK_LOD_CLAMP_NONE,
      };
      const uint64_t fetch_sampler = pvr_arch_g9p_pack_sampler(&fetch_info);
      memcpy(&uniforms[fetch_sampler_dword], &fetch_sampler, sizeof(fetch_sampler));
      upload_dwords = fetch_sampler_dword + 2;
   }
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, uniforms,
                                               sizeof(uint32_t) * upload_dwords,
                                               &uniforms_bo);
   if (result != VK_SUCCESS)
      return result;

   /*
    * The textures' states and sampler words, as the shader finds them from
    * G9P_CS_TEX_BASE (g9p_tex_state(), g9p_tex_sampler())
    */
   const unsigned nt = state->num_textures;
   uint64_t tex_src = 0;

   if (nt) {
      uint32_t block[10 * G9P_MAX_TEXTURES] = { 0 };
      struct pvr_suballoc_bo *tex_bo;

      for (unsigned t = 0; t < nt; t++)
         PVR_PER_ARCH(g9p_texture_words)(desc, state->textures[t].set, state->textures[t].binding,
                                         state->textures[t].index, state->textures[t].sampler_set,
                                         state->textures[t].sampler_binding,
                                         state->textures[t].sampler_index,
                                         &block[g9p_tex_state(0, t)], &block[g9p_tex_sampler(0, nt, t)]);
      /* texel fetches (G9P_FETCH_SAMPLER): nearest, clamped, whatever the descriptor holds */
      for (unsigned t = 0; t < nt; t++) {
         if (state->textures[t].sampler_binding == G9P_FETCH_SAMPLER)
            memcpy(&block[g9p_tex_sampler(0, nt, t)], &uniforms[fetch_sampler_dword], 8);
      }
      result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, block, 40 * nt, &tex_bo);
      if (result != VK_SUCCESS)
         return result;
      tex_src = tex_bo->dev_addr.addr;
   }

   /*
    * Binding task data: the source addresses (64-bit each), then one DOUTD
    * control word per transfer: Rogue DOUTD src1, last (bit 31), common
    * store (bit 28), destination dword << 13, dwords. The textures' block,
    * if any, is the last transfer.
    */
   const unsigned transfers = n + 1 + !!nt;

   ctrl0 = 2 * transfers;
   for (unsigned k = 0; k < transfers; k++) {
      uint64_t src;
      uint32_t dest = 2 * k, dwords = 2;

      if (k < n && !from_uniforms[k] && state->buffers[k].set != G9P_PUSH_CONSTANTS &&
          state->buffers[k].set != G9P_NUM_WORKGROUPS) {
         const struct pvr_descriptor_set *set = desc->sets[state->buffers[k].set];
         /* an array's element (Zink keeps all storage buffers in one array) */
         const unsigned element =
            (state->buffers[k].binding & ~G9P_BINDING_FLAGS) >> G9P_BINDING_ELEMENT_SHIFT;
         const struct pvr_descriptor_set_layout_binding *binding;

         if (!set)
            return vk_error(cmd_buffer, VK_ERROR_UNKNOWN);
         binding = &set->layout->bindings[state->buffers[k].binding &
                                          BITFIELD_MASK(G9P_BINDING_ELEMENT_SHIFT)];
         /* pvr_buffer_descriptor: the address comes first, the size at byte 8 */
         src = set->dev_addr.addr + binding->offset + element * binding->stride +
               (state->buffers[k].binding & G9P_BINDING_SIZE ? 8 : 0);
      } else if (k > n) {
         src = tex_src;
         dest = G9P_CS_TEX_BASE;
         dwords = 10 * nt;
      } else if (k < n && indirect && state->buffers[k].set == G9P_NUM_WORKGROUPS) {
         /* an indirect dispatch's x and y, or z, straight from its arguments */
         src = indirect + (state->buffers[k].binding ? 8 : 0);
      } else {
         src = uniforms_bo->dev_addr.addr + 8 * k;
         if (k == n)
            dwords = 1;
      }
      bind_data[2 * k] = src;
      bind_data[2 * k + 1] = src >> 32;
      const bool last = k + 1 == transfers;
      bind_data[ctrl0 + k] =
         (k == transfers - 1 ? BITFIELD_BIT(31) : 0) | BITFIELD_BIT(28) | dest << 13 | dwords;
      bind_code[nc++] = g9p_pds_dout(G9P_DOUTD, k, G9P_PDS_DATA, ctrl0 + k,
                                     k == transfers - 1 ? G9P_PDS_END : 0);
   }
   bind_code[nc++] = g9p_pds_halt();
   /*
    * Reserve at least two 16-byte blocks for a DMA-only binding task. This
    * avoids a zero data-size field without changing its DOUTD operands;
    * bind_data is zero-initialized, including the unused second block.
    */
   bind_dwords = MAX2(ALIGN_POT(ctrl0 + transfers, 4), 8);

   result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, bind_data, bind_dwords,
                                           ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT,
                                           bind_code, nc,
                                           ROGUE_CDMCTRL_KERNEL2_CODE_ADDR_ALIGNMENT,
                                           ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT,
                                           &bind);
   if (result != VK_SUCCESS)
      return result;

   /*
    * Kernel task: DOUTU source (USC offset, 0x10), the local-ID control
    * word (temps q0 -> r0) and in the coefficient task the workgroup IDs:
    * temps q0, 64 bits -> threadgroup words 0-1 (x, y), then q1's upper half
    * -> word 2 (z; COMPUTE.md "y and z", Apple's EncodeComputePDSProgram)
    */
   g9p_pds_kick_data(kernel_data, usc_offset(device, state->shader_bo));
   /* values in bank 0 too: the DOUTU temps hold them all (A9 compute's form) */
   if (state->bank1_regs)
      kernel_data[1] = DIV_ROUND_UP(MAX2(state->num_regs, 8), 4) << 3;
   kernel_data[2] = 0x80000000;
   kernel_data[4] = 0x10000002;
   kernel_data[5] = 0x90004001;
   kernel_code[0] = g9p_pds_bra_not_if1(4);
   kernel_code[1] = g9p_pds_dout(G9P_DOUTW, 0, G9P_PDS_TEMPS, 4, 0);
   kernel_code[2] = g9p_pds_dout(G9P_DOUTW, 1, G9P_PDS_TEMPS, 5, G9P_PDS_END);
   kernel_code[3] = g9p_pds_halt();
   kernel_code[4] = g9p_pds_dout(G9P_DOUTW, 0, G9P_PDS_TEMPS, 2, 0);
   kernel_code[5] = g9p_pds_dout(G9P_DOUTU, 0, G9P_PDS_DATA, 0,
                                 G9P_PDS_END | G9P_PDS_CC);
   kernel_code[6] = g9p_pds_halt();
   kernel_code[7] = g9p_pds_halt();

   result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, kernel_data,
                                           ARRAY_SIZE(kernel_data),
                                           ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT,
                                           kernel_code, ARRAY_SIZE(kernel_code),
                                           ROGUE_CDMCTRL_KERNEL2_CODE_ADDR_ALIGNMENT,
                                           ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT,
                                           &kernel);
   if (result != VK_SUCCESS)
      return result;

   /*
    * Threadgroup memory: the workgroup IDs (G9P_SHARED_BASE bytes), then the shared
    * variables; kernel record word 6's allocation, G9P_CDM_TG_ALLOC_UNIT-byte units in 9 bits
    * (g9p_cdm_kernel()). Accesses past it are dropped (a load leaves its register as it was).
    */
   const uint32_t tg_alloc =
      MAX2(DIV_ROUND_UP(G9P_SHARED_BASE + state->shared_size, G9P_CDM_TG_ALLOC_UNIT), 1);

   if (tg_alloc > G9P_CDM_TG_ALLOC_MAX)
      return vk_errorf(cmd_buffer, VK_ERROR_UNKNOWN,
                       "G9P: %u bytes of threadgroup memory, more than the allocation field holds",
                       G9P_SHARED_BASE + state->shared_size);
   {
      struct pvr_csb *csb = &sub_cmd->control_stream;
      /* the buffers' addresses, the thread count after them and the textures' words */
      const struct g9p_cdm_record bind_rec = g9p_cdm_dma_task(
         G9P_CDM_DATA_BLOCKS(bind_dwords / 4), bind.data_offset, bind.code_offset,
         nt ? g9p_tex_sampler(G9P_CS_TEX_BASE, nt, nt) : 2 * n + 1);
      const struct g9p_cdm_record kernel_rec = g9p_cdm_kernel(
         G9P_CDM_KERNEL_REGS(state->bank1_regs ? state->bank1_regs : state->num_regs) |
            G9P_CDM_ANY_CLUSTER | G9P_CDM_FENCE |
            G9P_CDM_DATA_BLOCKS(G9P_KERNEL_DATA_DWORDS / 4),
         kernel.data_offset, kernel.code_offset, group_count[0], group_count[1],
         group_count[2], g9p_compute_hw_threads(threads), tg_alloc);

      /* Bounded trace: shader identity above, exact first dispatch resources here. */
      static uint32_t trace_dispatches;
      if (getenv("G9P_PIPELOG")) {
         uint32_t ordinal = p_atomic_inc_return(&trace_dispatches);
         if (!sub_cmd->g9p_trace_dispatch_count)
            sub_cmd->g9p_trace_id = ordinal;
         sub_cmd->g9p_trace_dispatch_count++;
         unsigned h = 0;
         while (h < sub_cmd->g9p_trace_num_hashes && sub_cmd->g9p_trace_hashes[h] != state->g9p_hash)
            h++;
         if (h == sub_cmd->g9p_trace_num_hashes && h < ARRAY_SIZE(sub_cmd->g9p_trace_hashes))
            sub_cmd->g9p_trace_hashes[sub_cmd->g9p_trace_num_hashes++] = state->g9p_hash;
         if (ordinal <= 32)
            fprintf(stderr,
                    "g9p: compute dispatch device %p pipeline %p groups %ux%ux%u "
                    "local %ux%ux%u regs %u bank1 %u buffers %u common_dwords %u "
                    "shared %u tg_alloc %u bind_pds_dwords %u bind_k0 %08x "
                    "kernel_k0 %08x kernel_temps %08x batch %u dispatch %u\n",
                    (void *)device, (void *)state, group_count[0], group_count[1],
                    group_count[2], state->local_size[0], state->local_size[1],
                    state->local_size[2], state->num_regs, state->bank1_regs, n,
                    common_dwords, state->shared_size, tg_alloc, bind_dwords,
                    bind_rec.w[0], kernel_rec.w[0], kernel_data[1],
                    sub_cmd->g9p_trace_id, sub_cmd->g9p_trace_dispatch_count);
      }

      pvr_csb_set_relocation_mark(csb);
      emit_record(csb, &bind_rec);
      uint32_t *const kernel_words = pvr_arch_csb_alloc_dwords(csb, 8);

      if (kernel_words)
         memcpy(kernel_words, kernel_rec.w, sizeof(kernel_rec.w));
      pvr_csb_clear_relocation_mark(csb);
      if (indirect) {
         /* the arguments may come from a job before: always waited for */
         const struct g9p_dispatch_indirect patch = {
            .groups = kernel_words ? kernel_words + 3 : NULL,
            .kick = pvr_bo_suballoc_get_map_addr(kernel.pvr_bo),
            .empty_kernel = usc_offset(device, device->g9p.empty_kernel),
            .args = (const uint32_t *)PVR_PER_ARCH(g9p_cpu_addr)(device, indirect),
            .gpu_written = true,
         };

         if (!patch.groups || !patch.args)
            return vk_errorf(cmd_buffer, VK_ERROR_FEATURE_NOT_PRESENT,
                             "G9P: an indirect dispatch's arguments without a CPU mapping");
         util_dynarray_append_typed(&sub_cmd->g9p_indirects, struct g9p_dispatch_indirect, patch);
      }
   }

   return VK_SUCCESS;
}

/*
 * The end of a compute pass, before the terminate: iPadOS's four records
 * (g9p_cdm_end_pass() without its terminate, which the caller emits).
 */
void
PVR_PER_ARCH(g9p_end_pass)(struct pvr_cmd_buffer *cmd_buffer,
                           struct pvr_sub_cmd_compute *sub_cmd)
{
   const struct pvr_device *device = cmd_buffer->device;
   const struct g9p_pass_end_programs programs = {
      .kick_code = device->g9p.kick.code_offset,
      .kick_data = device->g9p.kick.data_offset,
      .fence_code = device->g9p.fence.code_offset,
      .fence_data = device->g9p.fence.data_offset,
   };
   struct pvr_csb *csb = &sub_cmd->control_stream;
   uint32_t words[33];
   uint32_t *w;

   g9p_cdm_end_pass(words, &programs);
   pvr_csb_set_relocation_mark(csb);
   w = pvr_arch_csb_alloc_dwords(csb, 32);
   if (w)
      memcpy(w, words, 32 * sizeof(uint32_t));
   pvr_csb_clear_relocation_mark(csb);
}

/*
 * An indirect dispatch's group counts from its arguments, when the job is
 * submitted: the kernel record's words 3-5. A dispatch of no groups runs the
 * empty kernel once instead (its record has no count of 0).
 */
void
PVR_PER_ARCH(g9p_patch_indirect_dispatches)(struct pvr_sub_cmd_compute *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->g9p_indirects, struct g9p_dispatch_indirect, p) {
      const uint32_t x = p->args[0], y = p->args[1], z = p->args[2];

      if (!x || !y || !z) {
         p->groups[0] = p->groups[1] = p->groups[2] = 0;
         p->kick[0] = p->empty_kernel;
      } else {
         p->groups[0] = x - 1;
         p->groups[1] = y - 1;
         p->groups[2] = z - 1;
      }
   }
}

/* Arguments a GPU job before may have written */
bool
PVR_PER_ARCH(g9p_dispatch_indirect_needs_wait)(const struct pvr_sub_cmd_compute *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->g9p_indirects, struct g9p_dispatch_indirect, p) {
      if (p->gpu_written)
         return true;
   }
   return false;
}
