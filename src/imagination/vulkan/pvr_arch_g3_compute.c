/* SPDX-License-Identifier: MIT */
/*
 * The Apple A7's (G3) compute: pipelines compiled by g3/g3_compute.c and
 * dispatches in the A7's measured forms (compute/A7-ISA.md of the A7 bring-up):
 *
 *  - one CDM kernel record per workgroup: KERNEL0 = unified units << 12 |
 *    PDS temps 1 | data units << 2 | any cluster, no fence; KERNEL3-5 = 0
 *    (one workgroup); KERNEL8 = size_x - 1 << 18. Its PDS data carries the
 *    workgroup's buffer addresses and value addends (g3_pds_data()), so no
 *    workgroup ID, coefficient register or common store is needed;
 *  - the PDS program: branch past the (empty) IF1 part, DOUTWs of PDS data
 *    and of the lane (temps q0) into the unified store, DOUTU.END.CC, HALT;
 *  - the end of pass and the job stream are the A8's
 *    (g5p_compute_end_pass_g4p() with the A7's nop.end, g5p_compute_stream()).
 *
 * PVR_G3_DUMP=1 logs each pipeline's USC and PDS code and each record.
 */
#include <inttypes.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "g3_compute.h"
#include "nir.h"
#include "pvr_bo.h"
#include "pvr_cmd_buffer.h"
#include "pvr_csb.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_g3_compute.h"
#include "pvr_g5p.h"
#include "pvr_buffer.h"
#include "pvr_image.h"
#include "vk_format.h"
#include "vk_log.h"
#include "util/format/u_format.h"
#include "util/u_math.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "g9p_compile.h"
#include "util/log.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"

static uint32_t
pipeline_usc_offset(const struct pvr_device *d, const struct pvr_suballoc_bo *bo)
{
   return bo->dev_addr.addr - PVR_G5P_USC_EXEC_BASE(d);
}

static bool
g3_dump(void)
{
   static int on = -1;
   if (on < 0)
      on = debug_get_bool_option("PVR_G3_DUMP", false);
   return on;
}

static void
g3_dump_bytes(const char *what, const uint8_t *b, unsigned n)
{
   char line[3 * G3_MAX_USC_BYTES + 1];
   unsigned at = 0;
   for (unsigned i = 0; i < n && at + 3 < sizeof(line); i++)
      at += snprintf(line + at, sizeof(line) - at, "%02x", b[i]);
   line[at] = 0;
   mesa_logi("pvr/g3: %s %s", what, line);
}

static void
g3_dump_words(const char *what, const uint32_t *w, unsigned n)
{
   char line[9 * (G3_MAX_PDS_DATA + 8) + 1];
   unsigned at = 0;
   for (unsigned i = 0; i < n && at + 10 < sizeof(line); i++)
      at += snprintf(line + at, sizeof(line) - at, "%s%08x", i ? " " : "", w[i]);
   line[at] = 0;
   mesa_logi("pvr/g3: %s %s", what, line);
}

VkResult
PVR_PER_ARCH(g3_compute_pipeline_compile)(struct pvr_device *device,
                                          const VkComputePipelineCreateInfo *create_info,
                                          struct pvr_compute_pipeline *pipeline)
{
   void *mem_ctx = ralloc_context(NULL);
   struct g3_program *p = NULL;
   nir_shader *nir;
   VkResult result;

   /* PVR_G3_PATH=narrow|pco|auto (default auto): the narrow path first, whose forms all ran on the A7, then
    * pco's pipeline (g3_pco.c) for what it refuses */
   const char *path = getenv("PVR_G3_PATH") ? getenv("PVR_G3_PATH") : "auto";
   const bool try_narrow = strcmp(path, "pco"), try_pco = strcmp(path, "narrow");
   char narrow_refusal[sizeof(p->refusal)] = "not tried";
   bool compiled = false;

   p = vk_zalloc(&device->vk.alloc, sizeof(*p), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!p) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }
   if (try_narrow) {
      result = vk_pipeline_shader_stage_to_nir(&device->vk, pipeline->base.pipeline_flags, &create_info->stage,
                                               g9p_spirv_options(), g9p_nir_options(), mem_ctx, &nir);
      if (result != VK_SUCCESS)
         goto out;
      compiled = g3_compile_compute(nir, p);
      if (!compiled)
         snprintf(narrow_refusal, sizeof(narrow_refusal), "%s", p->refusal);
   }
   if (!compiled && try_pco) {
      result = vk_pipeline_shader_stage_to_nir(&device->vk, pipeline->base.pipeline_flags, &create_info->stage,
                                               g3_pco_spirv_options(), g3_pco_nir_options(), mem_ctx, &nir);
      if (result != VK_SUCCESS)
         goto out;
      compiled = g3_compile_pco(device->pdevice->pco_ctx, nir, p);
   }
   if (!compiled) {
      mesa_logw("pvr/g3: compute pipeline refused: narrow path: %s; %s", narrow_refusal,
                try_pco ? p->refusal : "pco: not tried");
      result = vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: %s", p->refusal);
      goto out;
   }
   if (g3_dump()) {
      char d[512];
      uint32_t code[G3_MAX_PDS_CODE];
      g3_describe(p, d, sizeof(d));
      if (p->pco)
         mesa_logi("pvr/g3: pipeline (pco) local %u, %u buffer(s), %u temps, entry %#x; registers %u",
                   p->local_size, p->num_buffers, p->usc_temps, p->entry_offset, p->unified_regs);
      else
         mesa_logi("pvr/g3: pipeline %s; registers %u", d, p->unified_regs);
      g3_dump_bytes("usc", p->code, p->code_size);
      g3_dump_words("pds", code, g3_pds_code(p, code));
   }
   result = pvr_gpu_upload_usc(device, p->code, p->code_size, 64, &pipeline->g9p.shader_bo);
   if (result != VK_SUCCESS)
      goto out;
   memcpy(pipeline->g9p.local_size, (uint32_t[3]){ p->local_size, 1, 1 }, sizeof(pipeline->g9p.local_size));
   pipeline->g3 = p;
   p = NULL;

out:
   if (p)
      vk_free(&device->vk.alloc, p);
   ralloc_free(mem_ctx);
   return pvr_refusal_to_api(result);
}

/* The address of store i's buffer, from the bound descriptor set */
static VkResult
g3_buffer_address(struct pvr_cmd_buffer *cmd, unsigned set_index, unsigned binding, uint64_t *addr)
{
   const struct { unsigned set, binding; } st = { set_index, binding }, *s = &st;
   const struct pvr_descriptor_state *desc = &cmd->state.compute_desc_state;
   const struct pvr_descriptor_set *set = s->set < PVR_MAX_DESCRIPTOR_SETS ? desc->sets[s->set] : NULL;

   if (!set || !set->layout || s->binding >= set->layout->binding_count)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u is not bound", s->set, s->binding);
   const struct pvr_descriptor_set_layout_binding *b = &set->layout->bindings[s->binding];
   if (b->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && b->type != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u is not a storage buffer", s->set,
                       s->binding);
   if (pvr_descriptor_set_binding_is_dynamic(b)) {
      uint32_t range;
      if (!pvr_descriptor_set_dynamic_buffer(set, b, 0, addr, &range))
         return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u holds no buffer", s->set,
                          s->binding);
      return VK_SUCCESS;
   }
   if (!set->mapping)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u has no descriptor memory", s->set);
   struct pvr_buffer_descriptor d;
   memcpy(&d, (const uint8_t *)set->mapping + b->offset, sizeof(d));
   if (!d.addr)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: set %u binding %u holds no buffer", s->set, s->binding);
   *addr = d.addr + d.offset;
   return VK_SUCCESS;
}

VkResult
PVR_PER_ARCH(g3_cmd_dispatch)(struct pvr_cmd_buffer *cmd, struct pvr_sub_cmd_compute *sub, uint64_t indirect_va,
                              const uint32_t base_group[3], const uint32_t group_count[3])
{
   struct pvr_device *device = cmd->device;
   const struct g3_program *p = cmd->state.compute_pipeline->g3;
   if (getenv("PVR_G3_LOG_COPY")) {
      fprintf(stderr, "pvr/g3 dispatch: groups %ux%ux%u base %u,%u,%u indirect 0x%" PRIx64 " code %u bytes\n",
              group_count[0], group_count[1], group_count[2], base_group[0], base_group[1], base_group[2],
              indirect_va, p ? p->code_size : 0);
      fflush(stderr);
   }
   uint64_t buffer[MAX2(G3_MAX_STORES, G3_MAX_BUFFERS)];
   uint32_t code[G3_MAX_PDS_CODE], data[G3_MAX_PDS_DATA];
   struct pvr_pds_upload first = { 0 };
   VkResult result;

   if (!p)
      return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 compute: the pipeline has no A7 program");
   if (indirect_va)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: an indirect dispatch");
   /* vkCmdDispatchBase along x: the workgroup IDs the CPU folds into each record start at the base */
   if (base_group[1] || base_group[2])
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: a base workgroup along y or z");
   if (!group_count[0] || !group_count[1] || !group_count[2])
      return VK_SUCCESS;
   if (group_count[1] != 1 || group_count[2] != 1)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: %ux%ux%u workgroups (Nx1x1 only)",
                       group_count[0], group_count[1], group_count[2]);
   if (group_count[0] > G3_MAX_WORKGROUPS)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT,
                       "A7 compute: %u workgroups (at most %u: one CDM record each, one control stream block)",
                       group_count[0], G3_MAX_WORKGROUPS);
   /* no store: no observable invocation (the A8 omits such a dispatch too) */
   if (!p->pco && !p->num_stores)
      return VK_SUCCESS;
   for (unsigned j = 0; j < p->num_stores; j++) {
      result = g3_buffer_address(cmd, p->stores[j].set, p->stores[j].binding, &buffer[j]);
      if (result != VK_SUCCESS)
         return result;
   }
   for (unsigned k = 0; p->pco && k < p->num_buffers; k++) {
      if (p->buffers[k].set == G3_SHMEM_SET) {
         /* threadgroup memory: shmem_size bytes for each workgroup ID up to the last (g3_pco.c lower_shmem()) */
         const uint64_t size = (uint64_t)p->shmem_size * (base_group[0] + group_count[0]);
         if (size > (1u << 20))
            return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 compute: %" PRIu64 " bytes of threadgroup "
                             "memory in one dispatch (at most 1 MiB)", size);
         void *zero = calloc(1, size);
         struct pvr_suballoc_bo *bo;
         if (!zero)
            return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
         result = pvr_arch_cmd_buffer_upload_general(cmd, zero, size, &bo);
         free(zero);
         if (result != VK_SUCCESS)
            return result;
         buffer[k] = bo->dev_addr.addr;
         continue;
      }
      result = g3_buffer_address(cmd, p->buffers[k].set, p->buffers[k].binding, &buffer[k]);
      if (result != VK_SUCCESS)
         return result;
   }

   const uint32_t usc = pipeline_usc_offset(device, cmd->state.compute_pipeline->g9p.shader_bo);
   const unsigned ncode = g3_pds_code(p, code);
   const uint32_t k8 = g3_cdm_kernel8(p);
   struct pvr_csb *csb = &sub->control_stream;

   /* a banded transfer: each workgroup's own rows (pvr_arch_g3_compute.c g3_cmd_copy2d()) */
   struct g3_program *band = NULL;
   if (p->band_rows) {
      band = malloc(sizeof(*band));
      if (!band)
         return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
      memcpy(band, p, sizeof(*band));
   }

   for (uint32_t g = 0; g < group_count[0]; g++) {
      const struct g3_program *pg = p;
      if (band) {
         const uint32_t y0 = g * p->band_rows, height = p->pool[G3_COPY_HEIGHT];
         const uint64_t src = (p->pool[G3_COPY_SRC_LO] | (uint64_t)p->pool[G3_COPY_SRC_HI] << 32) +
                              (uint64_t)y0 * p->pool[G3_COPY_SRC_PITCH];
         const uint64_t dst = (p->pool[G3_COPY_DST_LO] | (uint64_t)p->pool[G3_COPY_DST_HI] << 32) +
                              (uint64_t)y0 * p->pool[G3_COPY_DST_PITCH];
         band->pool[G3_COPY_SRC_LO] = (uint32_t)src;
         band->pool[G3_COPY_SRC_HI] = (uint32_t)(src >> 32);
         band->pool[G3_COPY_DST_LO] = (uint32_t)dst;
         band->pool[G3_COPY_DST_HI] = (uint32_t)(dst >> 32);
         band->pool[G3_COPY_HEIGHT] = y0 < height ? MIN2(p->band_rows, height - y0) : 0;
         pg = band;
      }
      const unsigned ndata = g3_pds_data(pg, usc, buffer, base_group[0] + g, group_count[0], data);
      struct pvr_pds_upload up;

      /* the code once, with workgroup 0's data; the other workgroups' data alone */
      result = pvr_arch_cmd_buffer_upload_pds(cmd, data, ndata, ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT,
                                              g ? NULL : code, g ? 0 : ncode,
                                              ROGUE_CDMCTRL_KERNEL2_CODE_ADDR_ALIGNMENT,
                                              ROGUE_CDMCTRL_KERNEL1_DATA_ADDR_ALIGNMENT, &up);
      if (result != VK_SUCCESS) {
         free(band);
         return result;
      }
      if (!g)
         first = up;
      const uint32_t rec[7] = {
         g3_cdm_kernel0(p, ndata), up.data_offset, first.code_offset, 0, 0, 0, k8,
      };
      if (g3_dump()) {
         char what[32];
         snprintf(what, sizeof(what), "wg %u data", base_group[0] + g);
         g3_dump_words(what, data, ndata);
         g3_dump_words("record", rec, 7);
      }
      pvr_csb_set_relocation_mark(csb);
      uint32_t *w = pvr_arch_csb_alloc_dwords(csb, 7);
      if (w)
         memcpy(w, rec, sizeof(rec));
      pvr_csb_clear_relocation_mark(csb);
      result = pvr_csb_get_status(csb);
      if (result != VK_SUCCESS) {
         free(band);
         return result;
      }
   }
   free(band);
   sub->g5p_kernel_since_end = true;
   return VK_SUCCESS;
}

/* ---- transfers on the A7 (vkCmdCopy*, vkCmdFillBuffer, vkCmdUpdateBuffer, vkCmdClearColorImage, 1:1 blits) ----
 *
 * The A8's transfer programs are Apple-agx1 code, so on the A7 every transfer is a compute job of the A7's copy
 * kernel (g3/g3_pco.c g3_build_copy(): 32 lanes copy or fill a 2D region of dwords). Images are linear on the A7
 * (pvr_image.c), so a region is rows of bytes at the image's pitch. Regions whose rows are not whole dwords are
 * refused. An event barrier before the job waits for every earlier job, and one after it makes every later job
 * wait for it (Zink's transfer-stage barriers name the transfer stage, which no A7 job has).
 */
static VkResult
g3_copy_program(struct pvr_device *device, bool fill, bool bytes, const struct g3_program **out,
                struct pvr_suballoc_bo **bo)
{
   const unsigned i = fill + 2 * bytes;
   struct pvr_g5p_device *g = device->g5p;
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&g->clear_lock);
   if (!g->a7_copy[i]) {
      struct g3_program *p = vk_zalloc(&device->vk.alloc, sizeof(*p), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!p) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else if (bytes ? !g3_build_copy_bytes(device->pdevice->pco_ctx, p, fill)
                       : !g3_build_copy(device->pdevice->pco_ctx, p, NULL, getenv("PVR_G3_COPY_BYPASS") != NULL, fill)) {
         mesa_logw("pvr/g3: the A7 %s kernel: %s", bytes ? "byte copy" : "copy", p->refusal);
         result = vk_errorf(device, VK_ERROR_UNKNOWN, "A7 copy kernel: %s", p->refusal);
         vk_free(&device->vk.alloc, p);
      } else {
         result = pvr_gpu_upload_usc(device, p->code, p->code_size, 64, &g->a7_copy_bo[i]);
         if (result == VK_SUCCESS) {
            g->a7_copy[i] = p;
            if (g3_dump())
               g3_dump_bytes("copy usc", p->code, p->code_size);
         } else {
            vk_free(&device->vk.alloc, p);
         }
      }
   }
   *out = g->a7_copy[i];
   *bo = g->a7_copy_bo[i];
   simple_mtx_unlock(&g->clear_lock);
   return result;
}

static VkResult
g3_barrier(struct pvr_cmd_buffer *cmd, uint32_t wait_for, uint32_t wait_at)
{
   VkResult result = pvr_arch_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_EVENT);
   if (result != VK_SUCCESS)
      return result;
   cmd->state.current_sub_cmd->event = (struct pvr_sub_cmd_event){
      .type = PVR_EVENT_TYPE_BARRIER,
      .barrier = { .wait_for_stage_mask = wait_for, .wait_at_stage_mask = wait_at },
   };
   return pvr_arch_cmd_buffer_end_sub_cmd(cmd);
}

#define G3_ALL_STAGES (PVR_PIPELINE_STAGE_ALL_GRAPHICS_BITS | PVR_PIPELINE_STAGE_TRANSFER_BIT | \
                       PVR_PIPELINE_STAGE_COMPUTE_BIT)

/* one 2D dword copy (fill: mode 1) as its own compute job */
static VkResult
g3_cmd_copy2d(struct pvr_cmd_buffer *cmd, uint64_t src, uint64_t dst, uint32_t width_bytes, uint32_t height,
              uint32_t src_pitch, uint32_t dst_pitch, bool fill, uint32_t value)
{
   if (!width_bytes || !height)
      return VK_SUCCESS;
   /* diagnostics: PVR_G3_LOG_COPY=1 logs every A7 copy/fill job as it is recorded (which one hangs) */
   if (getenv("PVR_G3_LOG_COPY")) {
      fprintf(stderr, "pvr/g3 copy: %s src 0x%" PRIx64 " dst 0x%" PRIx64 " %ux%u pitch %u/%u value 0x%x\n",
              fill ? "fill" : "copy", src, dst, width_bytes, height, src_pitch, dst_pitch, value);
      fflush(stderr);
   }
   /* rows that are not whole aligned dwords (8/16-bit texels, sub-rectangles): the byte-granular kernel */
   const bool bytes = width_bytes % 4 || (!fill && src % 4) || dst % 4 || (!fill && src_pitch % 4) || dst_pitch % 4;
   /* rows whose edge dwords the kernel writes with a read-modify-write must not share a dword with a row it runs
    * at the same time (tight 8/16-bit rows): every k-th row per dispatch, k rows apart by at least a dword */
   if (bytes && height > 1 && dst_pitch < width_bytes + 3) {
      const uint32_t k = dst_pitch ? DIV_ROUND_UP(width_bytes + 3, dst_pitch) : height;
      VkResult result = VK_SUCCESS;
      for (uint32_t r = 0; r < k && r < height && result == VK_SUCCESS; r++)
         result = g3_cmd_copy2d(cmd, src + (uint64_t)r * src_pitch, dst + (uint64_t)r * dst_pitch, width_bytes,
                                DIV_ROUND_UP(height - r, k), k * src_pitch, k * dst_pitch, fill, value);
      return result;
   }
   /* the kernel adds offsets to the lower words only */
   const uint64_t span = (uint64_t)(height - 1) * MAX2(src_pitch, dst_pitch) + width_bytes;
   if ((!fill && (src >> 32) != ((src + span) >> 32)) || (dst >> 32) != ((dst + span) >> 32))
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 transfer: a region across a 4 GiB boundary");

   const struct g3_program *proto;
   struct pvr_suballoc_bo *bo;
   VkResult result = g3_copy_program(cmd->device, fill, bytes, &proto, &bo);
   if (result != VK_SUCCESS)
      return result;
   struct g3_program *p = malloc(sizeof(*p));
   if (!p)
      return vk_error(cmd, VK_ERROR_OUT_OF_HOST_MEMORY);
   memcpy(p, proto, sizeof(*p));
   p->pool[G3_COPY_SRC_LO] = (uint32_t)src;
   p->pool[G3_COPY_SRC_HI] = (uint32_t)(src >> 32);
   p->pool[G3_COPY_DST_LO] = (uint32_t)dst;
   p->pool[G3_COPY_DST_HI] = (uint32_t)(dst >> 32);
   p->pool[G3_COPY_WIDTH] = bytes ? width_bytes : width_bytes / 4;
   p->pool[G3_COPY_HEIGHT] = height;
   p->pool[G3_COPY_SRC_PITCH] = src_pitch;
   p->pool[G3_COPY_DST_PITCH] = dst_pitch;
   p->pool[G3_COPY_FILL] = value;
   p->pool[G3_COPY_MODE] = fill;
   if (fill) {
      /* the kernel still loads (and discards) the source: let it read the destination */
      p->pool[G3_COPY_SRC_LO] = (uint32_t)dst;
      p->pool[G3_COPY_SRC_HI] = (uint32_t)(dst >> 32);
      p->pool[G3_COPY_SRC_PITCH] = dst_pitch;
   }

   /* diagnostics (overlay 13): PVR_G3_COPY_IMM=1 compiles the kernel with this copy's parameters as constants
    * and uploads it (no parameter registers); PVR_G3_COPY_NOBARRIER=1 leaves out the event barriers */
   const bool nobarrier = getenv("PVR_G3_COPY_NOBARRIER") != NULL;
   if (getenv("PVR_G3_COPY_IMM") && !bytes) {
      uint32_t imm[G3_COPY_PARAMS];
      memcpy(imm, p->pool, sizeof(imm));
      if (!g3_build_copy(cmd->device->pdevice->pco_ctx, p, imm, getenv("PVR_G3_COPY_BYPASS") != NULL, fill)) {
         mesa_logw("pvr/g3: the copy kernel with constants: %s", p->refusal);
         free(p);
         return vk_errorf(cmd, VK_ERROR_UNKNOWN, "A7 copy kernel (constants)");
      }
      struct pvr_suballoc_bo *ibo;
      result = pvr_gpu_upload_usc(cmd->device, p->code, p->code_size, 64, &ibo);
      if (result != VK_SUCCESS) {
         free(p);
         return result;
      }
      list_add(&ibo->link, &cmd->bo_list);
      bo = ibo;
      if (g3_dump())
         g3_dump_bytes("copy (constants) usc", p->code, p->code_size);
   }

   result = nobarrier ? VK_SUCCESS : g3_barrier(cmd, G3_ALL_STAGES, PVR_PIPELINE_STAGE_COMPUTE_BIT);
   if (result == VK_SUCCESS)
      result = pvr_arch_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_COMPUTE);
   if (result == VK_SUCCESS) {
      struct pvr_compute_pipeline fake = { 0 };
      const struct pvr_compute_pipeline *saved = cmd->state.compute_pipeline;
      fake.g3 = p;
      fake.g9p.shader_bo = bo;
      cmd->state.compute_pipeline = &fake;
      /* Dword rows share no dword, so workgroups can take bands of rows at the same time: one workgroup copied
       * a 1536x2048 surface in ~350 ms. The byte kernel's edge read-modify-writes stay in one workgroup.
       * PVR_G3_COPY_WGS: the most workgroups (1 = one, as before; default G3_MAX_WORKGROUPS) */
      uint32_t wgs = 1;
      if (!bytes && !getenv("PVR_G3_COPY_IMM")) {
         const uint32_t max_wgs = CLAMP(debug_get_num_option("PVR_G3_COPY_WGS", G3_MAX_WORKGROUPS), 1,
                                        G3_MAX_WORKGROUPS);
         /* at least 4 rows a workgroup: a workgroup's PDS data costs about what a few rows do */
         wgs = MIN2(max_wgs, DIV_ROUND_UP(height, 4));
         if (wgs > 1) {
            p->band_rows = DIV_ROUND_UP(height, wgs);
            wgs = DIV_ROUND_UP(height, p->band_rows);
         }
         if (wgs <= 1) {
            wgs = 1;
            p->band_rows = 0;
         }
      }
      result = PVR_PER_ARCH(g3_cmd_dispatch)(cmd, &cmd->state.current_sub_cmd->compute, 0,
                                             (const uint32_t[3]){ 0, 0, 0 }, (const uint32_t[3]){ wgs, 1, 1 });
      cmd->state.compute_pipeline = saved;
      if (result == VK_SUCCESS)
         result = pvr_arch_cmd_buffer_end_sub_cmd(cmd);
   }
   free(p);
   if (result == VK_SUCCESS && !nobarrier)
      result = g3_barrier(cmd, PVR_PIPELINE_STAGE_COMPUTE_BIT, G3_ALL_STAGES);
   if (result == VK_SUCCESS)
      for (uint32_t i = 0; i < ARRAY_SIZE(cmd->state.barriers_needed); i++)
         cmd->state.barriers_needed[i] |= PVR_PIPELINE_STAGE_TRANSFER_BIT | PVR_PIPELINE_STAGE_COMPUTE_BIT;
   return result;
}

/* a linear image's subresource: the address of texel (x, y) of layer `layer` and its row pitch in bytes */
static VkResult
g3_image_texel(struct pvr_cmd_buffer *cmd, const struct pvr_image *image, VkImageAspectFlags aspect,
               uint32_t level, uint32_t layer, VkOffset3D o, uint64_t *addr, uint32_t *pitch, uint32_t *bpp)
{
   if (image->memlayout != PVR_MEMLAYOUT_LINEAR || o.z || vk_format_is_compressed(image->vk.format) ||
       vk_format_is_depth_or_stencil(image->vk.format) || image->plane_count != 1)
      return vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT,
                       "A7 transfer: a %s image (linear single-plane 2D colour images only)",
                       vk_Format_to_str(image->vk.format));
   const struct pvr_image_plane *plane = pvr_single_plane_const(image);
   const struct pvr_mip_level *l = &plane->mip_levels[level];
   *bpp = vk_format_get_blocksize(image->vk.format);
   *pitch = l->pitch;
   *addr = pvr_image_addr(image).addr + plane->offset + l->offset + (uint64_t)layer * plane->layer_size +
           (uint64_t)o.y * l->pitch + (uint64_t)o.x * *bpp;
   return VK_SUCCESS;
}

static void
g3_transfer_error(struct pvr_cmd_buffer *cmd, const char *what, VkResult result)
{
   if (result == VK_SUCCESS)
      return;
   mesa_logw("pvr/g3: %s refused or failed (%d)", what, result);
   vk_command_buffer_set_error(&cmd->vk, result);
}

void
PVR_PER_ARCH(g3_copy_buffer_image)(struct pvr_cmd_buffer *cmd, const struct pvr_buffer *buffer,
                                   const struct pvr_image *image, bool to_image, uint32_t count,
                                   const VkBufferImageCopy2 *r)
{
   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < count && result == VK_SUCCESS; i++) {
      for (uint32_t l = 0; l < vk_image_subresource_layer_count(&image->vk, &r[i].imageSubresource) &&
                           result == VK_SUCCESS; l++) {
         uint64_t ia;
         uint32_t pitch, bpp;
         result = g3_image_texel(cmd, image, r[i].imageSubresource.aspectMask, r[i].imageSubresource.mipLevel,
                                 r[i].imageSubresource.baseArrayLayer + l, r[i].imageOffset, &ia, &pitch, &bpp);
         if (result != VK_SUCCESS)
            break;
         const uint32_t rl = r[i].bufferRowLength ? r[i].bufferRowLength : r[i].imageExtent.width;
         const uint32_t ih = r[i].bufferImageHeight ? r[i].bufferImageHeight : r[i].imageExtent.height;
         const uint64_t ba = buffer->dev_addr.addr + r[i].bufferOffset + (uint64_t)l * rl * ih * bpp;
         const uint32_t w = r[i].imageExtent.width * bpp, h = r[i].imageExtent.height * r[i].imageExtent.depth;
         result = to_image ? g3_cmd_copy2d(cmd, ba, ia, w, h, rl * bpp, pitch, false, 0)
                           : g3_cmd_copy2d(cmd, ia, ba, w, h, pitch, rl * bpp, false, 0);
      }
   }
   if (result != VK_SUCCESS && count)
      mesa_logw("pvr/g3: the copy: %s, %ux%u at (%d, %d), buffer offset %" PRIu64 " row length %u",
                vk_Format_to_str(image->vk.format), r[0].imageExtent.width, r[0].imageExtent.height,
                r[0].imageOffset.x, r[0].imageOffset.y, (uint64_t)r[0].bufferOffset, r[0].bufferRowLength);
   g3_transfer_error(cmd, to_image ? "vkCmdCopyBufferToImage2" : "vkCmdCopyImageToBuffer2", result);
}

void
PVR_PER_ARCH(g3_copy_image)(struct pvr_cmd_buffer *cmd, const struct pvr_image *src, const struct pvr_image *dst,
                            uint32_t count, const VkImageCopy2 *r)
{
   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < count && result == VK_SUCCESS; i++) {
      const uint32_t layers = vk_image_subresource_layer_count(&src->vk, &r[i].srcSubresource);
      for (uint32_t l = 0; l < layers && result == VK_SUCCESS; l++) {
         uint64_t sa, da;
         uint32_t sp, dp, sb, db;
         result = g3_image_texel(cmd, src, r[i].srcSubresource.aspectMask, r[i].srcSubresource.mipLevel,
                                 r[i].srcSubresource.baseArrayLayer + l, r[i].srcOffset, &sa, &sp, &sb);
         if (result == VK_SUCCESS)
            result = g3_image_texel(cmd, dst, r[i].dstSubresource.aspectMask, r[i].dstSubresource.mipLevel,
                                    r[i].dstSubresource.baseArrayLayer + l, r[i].dstOffset, &da, &dp, &db);
         if (result == VK_SUCCESS && sb != db)
            result = vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 image copy between %u and %u bytes a texel",
                               sb, db);
         if (result == VK_SUCCESS)
            result = g3_cmd_copy2d(cmd, sa, da, r[i].extent.width * sb, r[i].extent.height, sp, dp, false, 0);
      }
   }
   g3_transfer_error(cmd, "vkCmdCopyImage2", result);
}

void
PVR_PER_ARCH(g3_copy_buffer)(struct pvr_cmd_buffer *cmd, uint64_t src, uint64_t dst, uint64_t size)
{
   VkResult result = VK_SUCCESS;
   /* rows of at most 64 KiB, so that a row's offsets stay small */
   const uint64_t row = 65536;
   if (size >= row)
      result = g3_cmd_copy2d(cmd, src, dst, row, size / row, row, row, false, 0);
   if (result == VK_SUCCESS && size % row)
      result = g3_cmd_copy2d(cmd, src + size / row * row, dst + size / row * row, size % row, 1, 0, 0, false, 0);
   g3_transfer_error(cmd, "a buffer copy", result);
}

void
PVR_PER_ARCH(g3_fill_buffer)(struct pvr_cmd_buffer *cmd, uint64_t dst, uint64_t size, uint32_t value)
{
   VkResult result = VK_SUCCESS;
   const uint64_t row = 65536;
   if (size >= row)
      result = g3_cmd_copy2d(cmd, dst, dst, row, size / row, row, row, true, value);
   if (result == VK_SUCCESS && size % row)
      result = g3_cmd_copy2d(cmd, dst, dst + size / row * row, size % row, 1, 0, 0, true, value);
   g3_transfer_error(cmd, "vkCmdFillBuffer", result);
}

void
PVR_PER_ARCH(g3_clear_color_image)(struct pvr_cmd_buffer *cmd, const struct pvr_image *image,
                                   const VkClearColorValue *color, uint32_t count,
                                   const VkImageSubresourceRange *ranges)
{
   VkResult result = VK_SUCCESS;
   const enum pipe_format pf = vk_format_to_pipe_format(image->vk.format);
   uint32_t word = 0;
   const unsigned bs = util_format_get_blocksize(pf);
   if (bs != 1 && bs != 2 && bs != 4)
      result = vk_errorf(cmd, VK_ERROR_FEATURE_NOT_PRESENT, "A7 clear of %s (8-, 16- and 32-bit formats only)",
                         vk_Format_to_str(image->vk.format));
   else
      util_format_pack_rgba(pf, &word, color, 1);
   /* the fill pattern: the texel replicated over the dword */
   if (bs == 1)
      word = (word & 0xff) * 0x01010101u;
   else if (bs == 2)
      word = (word & 0xffff) * 0x00010001u;
   for (uint32_t i = 0; i < count && result == VK_SUCCESS; i++) {
      const uint32_t levels = vk_image_subresource_level_count(&image->vk, &ranges[i]);
      const uint32_t layers = vk_image_subresource_layer_count(&image->vk, &ranges[i]);
      for (uint32_t m = 0; m < levels && result == VK_SUCCESS; m++) {
         const uint32_t level = ranges[i].baseMipLevel + m;
         const uint32_t w = u_minify(image->vk.extent.width, level), h = u_minify(image->vk.extent.height, level);
         for (uint32_t l = 0; l < layers && result == VK_SUCCESS; l++) {
            uint64_t a;
            uint32_t pitch, bpp;
            result = g3_image_texel(cmd, image, ranges[i].aspectMask, level, ranges[i].baseArrayLayer + l,
                                    (VkOffset3D){ 0, 0, 0 }, &a, &pitch, &bpp);
            if (result == VK_SUCCESS)
               result = g3_cmd_copy2d(cmd, a, a, w * bs, h, pitch, pitch, true, word);
         }
      }
   }
   g3_transfer_error(cmd, "vkCmdClearColorImage", result);
}
