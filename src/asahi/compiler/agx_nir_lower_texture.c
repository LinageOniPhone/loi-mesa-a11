/*
 * Copyright 2023 Valve Corporation
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * Copyright 2016 Broadcom
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "asahi/genxml/agx_g11.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "glsl_types.h"
#include "libagx.h"
#include "nir_builder_opcodes.h"
#include "nir_builtin_builder.h"
#include "nir_intrinsics.h"
#include "nir_intrinsics_indices.h"
#include "shader_enums.h"

/* Residency flags are inverted from NIR */
#define AGX_RESIDENT (0)

/*
 * As for buffers (agx_nir_lower_address.c), G11 image loads and stores are not
 * seen by other cores after a barrier, but atomics are. Coherent accesses to
 * single 32-bit integer channels become image atomics, while images are still
 * derefs so the drivers lower them like any other atomic.
 *
 * ponytail: other formats stay plain, they have no atomics
 */
static bool
g11_coherent_image_atomic(struct nir_builder *b, nir_intrinsic_instr *intr,
                          void *data)
{
   bool store = intr->intrinsic == nir_intrinsic_image_deref_store;
   if (!store && intr->intrinsic != nir_intrinsic_image_deref_load)
      return false;

   /* The GLSL coherent qualifier sits on the variable. SPIR-V texel
    * availability (devicecoherent) leaves a barrier just before the store or
    * after the load, which nir_lower_memory_model drops without marking the
    * access, so look for those first.
    */
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   enum gl_access_qualifier access =
      nir_intrinsic_access(intr) | (var ? var->data.access : 0);

   nir_instr *next = &intr->instr;
   do {
      next = store ? nir_instr_prev(next) : nir_instr_next(next);
   } while (next && next->type != nir_instr_type_intrinsic &&
            next->type != nir_instr_type_tex &&
            next->type != nir_instr_type_call);

   if (next && next->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *bar = nir_instr_as_intrinsic(next);
      if (bar->intrinsic == nir_intrinsic_barrier &&
          (nir_intrinsic_memory_modes(bar) & nir_var_image) &&
          (nir_intrinsic_memory_semantics(bar) &
           (store ? NIR_MEMORY_MAKE_AVAILABLE : NIR_MEMORY_MAKE_VISIBLE)))
         access |= ACCESS_COHERENT;
   }

   enum pipe_format format = nir_intrinsic_format(intr);
   if (!(access & ACCESS_COHERENT) ||
       (format != PIPE_FORMAT_R32_UINT && format != PIPE_FORMAT_R32_SINT))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *data_in =
      store ? nir_channel(b, intr->src[3].ssa, 0) : nir_imm_int(b, 0);
   nir_def *res = nir_image_deref_atomic(
      b, 32, intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa, data_in,
      .image_dim = nir_intrinsic_image_dim(intr),
      .image_array = nir_intrinsic_image_array(intr), .format = format,
      .access = access,
      .atomic_op = store ? nir_atomic_op_xchg : nir_atomic_op_iadd);

   if (store) {
      nir_instr_remove(&intr->instr);
   } else {
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *v[4] = {res, zero, zero, nir_imm_int(b, 1)};
      nir_def_replace(&intr->def, nir_vec(b, v, intr->def.num_components));
   }

   return true;
}

bool
agx_nir_g11_coherent_image_atomics(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, g11_coherent_image_atomic,
                                     nir_metadata_control_flow, NULL);
}

static bool
fence_image(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_after_instr(&intr->instr);

   /* If the image is write-only, there is no fencing needed */
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) & ACCESS_NON_READABLE)) {
      return false;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
      nir_fence_pbe_to_tex_agx(b);
      return true;

   case nir_intrinsic_image_atomic:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic_swap:
      nir_fence_mem_to_tex_agx(b);
      return true;

   default:
      return false;
   }
}

/*
 * G11 has no bindless texture state, so its textures stay in state registers
 * and descriptors are found from the index (see agx_nir_lower_bindings).
 */
static nir_def *
descriptor_for_index(nir_builder *b, nir_def *index)
{
   return nir_load_from_texture_handle_agx(
      b, nir_load_texture_handle_agx(b, nir_u2u32(b, index)));
}

static nir_def *
texture_descriptor_ptr(nir_builder *b, nir_tex_instr *tex)
{
   int handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);

   if (AGX_G11 && handle_idx < 0) {
      int offs_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
      return descriptor_for_index(b, offs_idx >= 0
                                        ? tex->src[offs_idx].src.ssa
                                        : nir_imm_int(b, tex->texture_index));
   }

   assert(handle_idx >= 0 && "must be bindless");
   return nir_load_from_texture_handle_agx(b, tex->src[handle_idx].src.ssa);
}

static bool
has_nonzero_lod(nir_tex_instr *tex)
{
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (idx < 0)
      return false;

   nir_src src = tex->src[idx].src;
   return !(nir_src_is_const(src) && nir_src_as_uint(src) == 0);
}

static bool
lower_tex_crawl(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   b->cursor = nir_before_instr(instr);

   if (tex->op != nir_texop_txs && tex->op != nir_texop_texture_samples &&
       tex->op != nir_texop_query_levels)
      return false;

   nir_def *ptr = texture_descriptor_ptr(b, tex);
   unsigned nr_comps = tex->def.num_components;
   assert(nr_comps <= 3);

   int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod = lod_idx >= 0 ? nir_u2u16(b, tex->src[lod_idx].src.ssa)
                               : nir_imm_intN_t(b, 0, 16);

   nir_def *res;
   if (tex->op == nir_texop_txs) {
      res =
         libagx_txs(b, ptr, lod, nir_imm_int(b, nr_comps),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_BUF),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_1D),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
                                       tex->sampler_dim == GLSL_SAMPLER_DIM_MS),
                    nir_imm_bool(b, tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE),
                    nir_imm_bool(b, tex->is_array));
   } else if (tex->op == nir_texop_query_levels) {
      res = libagx_texture_levels(b, ptr);
   } else {
      res = libagx_texture_samples(b, ptr);
   }

   nir_def_rewrite_uses(&tex->def, nir_trim_vector(b, res, nr_comps));
   nir_instr_remove(instr);
   return true;
}

/*
 * Given a 1D buffer texture coordinate, calculate the 2D coordinate vector that
 * will be used to access the linear 2D texture bound to the buffer.
 */
static nir_def *
coords_for_buffer_texture(nir_builder *b, nir_def *coord)
{
   return nir_vec2(b, nir_umod_imm(b, coord, AGX_TEXTURE_BUFFER_WIDTH),
                   nir_udiv_imm(b, coord, AGX_TEXTURE_BUFFER_WIDTH));
}

/*
 * Buffer textures are lowered to 2D (1024xN) textures in the driver to access
 * more storage. When lowering, we need to fix up the coordinate accordingly.
 *
 * Furthermore, RGB32 formats are emulated by lowering to global memory access,
 * so to read a buffer texture we generate code that looks like:
 *
 *    if (descriptor->format == RGB32)
 *       return ((uint32_t *) descriptor->address)[x];
 *    else
 *       return txf(texture_as_2d, vec2(x % 1024, x / 1024));
 */
static bool
lower_buffer_texture(nir_builder *b, nir_tex_instr *tex)
{
   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *size = nir_get_texture_size(b, tex);
   nir_def *oob = nir_uge(b, coord, size);

   /* Apply the buffer offset after calculating oob but before remapping */
   nir_def *desc = texture_descriptor_ptr(b, tex);
   coord = libagx_buffer_texture_offset(b, desc, coord);

   /* Map out-of-bounds indices to out-of-bounds coordinates for robustness2
    * semantics from the hardware.
    */
   coord = nir_bcsel(b, oob, nir_imm_int(b, -1), coord);

   bool is_float = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;

   /* Lower RGB32 reads if the format requires. If we are out-of-bounds, we use
    * the hardware path so we get a zero texel.
    */
   nir_if *nif = nir_push_if(
      b, nir_iand(b, libagx_texture_is_rgb32(b, desc), nir_inot(b, oob)));

   nir_def *rgb32 = nir_trim_vector(
      b, libagx_texture_load_rgb32(b, desc, coord, nir_imm_bool(b, is_float)),
      nir_tex_instr_result_size(tex));

   /* Raw loads do not return residency information, but residency queries are
    * supported on buffer textures. Fortunately, we do not need to support
    * sparse RGB32 buffers, so we simply claim all RGB32 loads were resident.
    * Nothing should hit this in practice, but if we don't do *something* here
    * we'll get vector size mismatches which blow up in vkd3d-proton.
    */
   if (tex->is_sparse) {
      rgb32 = nir_pad_vector_imm_int(b, rgb32, AGX_RESIDENT,
                                     rgb32->num_components + 1);
   }

   nir_push_else(b, nif);

   /* Otherwise, lower the texture instruction to read from 2D */
   assert(coord->num_components == 1 && "buffer textures are 1D");
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;

   nir_def *coord2d = coords_for_buffer_texture(b, coord);
   nir_instr_remove(&tex->instr);
   nir_builder_instr_insert(b, &tex->instr);
   nir_tex_instr_add_src(tex, nir_tex_src_backend1, coord2d);
   nir_steal_tex_src(tex, nir_tex_src_sampler_handle);
   nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
   nir_block *else_block = nir_cursor_current_block(b->cursor);
   nir_pop_if(b, nif);

   /* Put it together with a phi */
   nir_def *phi = nir_if_phi(b, rgb32, &tex->def);
   nir_def_rewrite_uses(&tex->def, phi);
   nir_phi_instr *phi_instr = nir_def_as_phi(phi);
   nir_phi_src *else_src = nir_phi_get_src_from_block(phi_instr, else_block);
   nir_src_rewrite(&else_src->src, &tex->def);
   return true;
}

/*
 * NIR indexes into array textures with unclamped floats (integer for txf). AGX
 * requires the index to be a clamped integer. Lower tex_src_coord into
 * tex_src_backend1 for array textures by type-converting and clamping.
 */
/*
 * G11 loads sample in pixel coordinates, which ignore mip levels, so a txf
 * above level 0 becomes a txl at the texel centre in normalized coordinates,
 * through AGX_G11_TXF_LOD_SAMPLER (mip nearest, normalized).
 */
static void
g11_txf_to_txl(nir_builder *b, nir_tex_instr *tex)
{
   int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod = nir_u2u32(b, tex->src[lod_idx].src.ssa);
   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs,
                                           tex->coord_components,
                                           nir_type_int32, false, true);
   unsigned spatial = tex->coord_components - (tex->is_array ? 1 : 0);
   nir_def *c[4];

   for (unsigned i = 0; i < tex->coord_components; ++i) {
      nir_def *x = nir_i2i32(b, nir_channel(b, coord, i));

      if (i < spatial) {
         if (offset)
            x = nir_iadd(b, x, nir_i2i32(b, nir_channel(b, offset, i)));

         nir_def *n = nir_imax(b, nir_ushr(b, nir_channel(b, size, i), lod),
                               nir_imm_int(b, 1));
         c[i] = nir_fdiv(b, nir_fadd_imm(b, nir_i2f32(b, x), 0.5f),
                         nir_i2f32(b, n));
      } else {
         c[i] = nir_i2f32(b, x);
      }
   }

   /* The sampler clamps the level and the layer: a level or layer out of
    * bounds moves the texel out of bounds instead, to read the zero border
    */
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                             nir_type_int32, false, false);
   nir_def *valid = nir_ult(b, lod, levels);

   if (tex->is_array) {
      unsigned l = tex->coord_components - 1;
      valid = nir_iand(b, valid, nir_ult(b, nir_i2i32(b, nir_channel(b, coord, l)),
                                         nir_channel(b, size, l)));
   }

   c[0] = nir_bcsel(b, valid, c[0], nir_imm_float(b, -1.0f));

   tex->op = nir_texop_txl;
   tex->sampler_index = AGX_G11_TXF_LOD_SAMPLER - 1; /* +1 below for txf */
   lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_src_rewrite(&tex->src[lod_idx].src, nir_i2f16(b, lod)); /* 16-bit, as legalized */
   nir_tex_instr_add_src(tex, nir_tex_src_coord,
                         nir_vec(b, c, tex->coord_components));
}

/*
 * G11 has 16 sampler slots: the txf sampler takes 0 and API samplers follow.
 * A shader using API sampler 15 (GLES needs 16) cannot fit that, so it gets
 * slots 0 to 15 for API samplers 0 to 15 and no txf sampler. The GL driver
 * uploads such shaders' samplers 1:1 (agx_upload_samplers).
 *
 * ponytail: texel fetches and image loads in such a shader sample through API
 * sampler 0; give them the txf state if a 16-sampler shader ever needs them
 */
bool
agx_g11_samplers_from_0(const nir_shader *s)
{
   if (!AGX_G11)
      return false;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex &&
                nir_tex_instr_need_sampler(nir_instr_as_tex(instr)) &&
                nir_instr_as_tex(instr)->sampler_index >= 15)
               return true;
         }
      }
   }

   return false;
}

static bool
lower_regular_texture(nir_builder *b, nir_instr *instr, void *data)
{
   bool samplers_from_0 = *(bool *)data;

   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   b->cursor = nir_before_instr(instr);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod)
      return false;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return lower_buffer_texture(b, tex);

   /* Don't lower twice */
   if (nir_tex_instr_src_index(tex, nir_tex_src_backend1) >= 0)
      return false;

   /* Layer * samples + sample for colour, a channel per sample of a
    * one-layer array for depth and stencil: see agx_g11_ms_layers
    */
   if (AGX_G11 && tex->op == nir_texop_txf_ms) {
      nir_def *xy = nir_steal_tex_src(tex, nir_tex_src_coord);
      nir_def *s = nir_u2u32(b, nir_steal_tex_src(tex, nir_tex_src_ms_index));
      nir_def *l = tex->is_array ? nir_u2u32(b, nir_channel(b, xy, 2))
                                 : nir_imm_int(b, 0);

      nir_def *k = libagx_g11_samples_log2(b, texture_descriptor_ptr(b, tex));
      nir_def *per_layer = nir_ine_imm(b, k, 0);
      nir_def *layer =
         nir_bcsel(b, per_layer, nir_iadd(b, nir_ishl(b, l, k), s), l);

      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = true;
      tex->coord_components = 3;

      nir_tex_instr_add_src(
         tex, nir_tex_src_coord,
         nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                  nir_u2uN(b, layer, xy->bit_size)));

      b->cursor = nir_after_instr(&tex->instr);
      nir_def *res = nir_bcsel(
         b, per_layer, &tex->def,
         nir_replicate(b, nir_vector_extract(b, &tex->def, s),
                       tex->def.num_components));
      nir_def_rewrite_uses_after(&tex->def, res);
      b->cursor = nir_before_instr(&tex->instr);
   }

   if (AGX_G11 && tex->op == nir_texop_txf && has_nonzero_lod(tex))
      g11_txf_to_txl(b, tex);

   /* Get the coordinates */
   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *ms_idx = nir_steal_tex_src(tex, nir_tex_src_ms_index);

   /* Apply txf workaround, see libagx_lower_txf_robustness */
   bool is_txf = ((tex->op == nir_texop_txf) || (tex->op == nir_texop_txf_ms));

   if (is_txf &&
       (has_nonzero_lod(tex) || tex->is_array ||
        nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) &&
       !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP)) {

      int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod =
         lod_idx >= 0 ? tex->src[lod_idx].src.ssa : nir_undef(b, 1, 16);

      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);

      unsigned lidx = coord->num_components - 1;
      nir_def *layer = nir_channel(b, coord, lidx);

      nir_def *replaced = libagx_lower_txf_robustness(
         b, texture_descriptor_ptr(b, tex),
         nir_imm_bool(b, has_nonzero_lod(tex)), lod,
         nir_imm_bool(b, min_lod != NULL), min_lod ?: nir_undef(b, 1, 16),
         nir_imm_bool(b, tex->is_array), layer, nir_channel(b, coord, 0));

      coord = nir_vector_insert_imm(b, coord, replaced, 0);
   }

   /* The layer is always the last component of the NIR coordinate, split it off
    * because we'll need to swizzle.
    */
   nir_def *layer = NULL;

   if (tex->is_array && tex->op != nir_texop_lod) {
      unsigned lidx = coord->num_components - 1;
      nir_def *unclamped_layer = nir_channel(b, coord, lidx);
      coord = nir_trim_vector(b, coord, lidx);

      /* Round layer to nearest even */
      if (!is_txf) {
         unclamped_layer = nir_fround_even(b, unclamped_layer);

         /* Explicitly round negative to avoid undefined behaviour when constant
          * folding. This is load bearing on x86 builds.
          */
         unclamped_layer =
            nir_f2u32(b, nir_fmax(b, unclamped_layer, nir_imm_float(b, 0.0f)));
      }

      /* For a cube array, the layer is zero-indexed component 3 of the
       * coordinate but the number of layers is component 2 of the txs result.
       */
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE) {
         assert(lidx == 3 && "4 components");
         lidx = 2;
      }

      /* Clamp to max layer = (# of layers - 1) for out-of-bounds handling.
       * Layer must be 16-bits for the hardware, drop top bits after clamping.
       *
       * For txf, we drop out-of-bounds components rather than clamp, see the
       * above txf robustness workaround.
       */
      if (!(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP) && !is_txf) {
         nir_def *txs = nir_get_texture_size(b, tex);
         nir_def *nr_layers = nir_channel(b, txs, lidx);
         nir_def *max_layer = nir_iadd_imm(b, nr_layers, -1);
         layer = nir_umin(b, unclamped_layer, max_layer);
      } else {
         layer = unclamped_layer;
      }

      layer = nir_u2u16(b, layer);
   }

   /* Combine layer and multisample index into 32-bit so we don't need a vec5 or
    * vec6 16-bit coordinate tuple, which would be inconvenient in NIR for
    * little benefit (a minor optimization, I guess).
    */
   nir_def *sample_array = (ms_idx && layer)
                              ? nir_pack_32_2x16_split(b, ms_idx, layer)
                           : ms_idx ? nir_u2u32(b, ms_idx)
                           : layer  ? nir_u2u32(b, layer)
                                    : NULL;

   /* Combine into the final 32-bit tuple */
   if (sample_array != NULL) {
      unsigned end = coord->num_components;
      coord = nir_pad_vector(b, coord, end + 1);
      coord = nir_vector_insert_imm(b, coord, sample_array, end);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_backend1, coord);

   /* Furthermore, if there is an offset vector, it must be packed */
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);

   if (offset != NULL) {
      nir_def *packed = NULL;

      for (unsigned c = 0; c < offset->num_components; ++c) {
         nir_def *nibble = nir_iand_imm(b, nir_channel(b, offset, c), 0xF);
         nir_def *shifted = nir_ishl_imm(b, nibble, 4 * c);

         /* We pack with iadd instead of ior to let us fuse in the shift with an
          * iadd-lsl instruction.
          */
         if (packed != NULL)
            packed = nir_iadd(b, packed, shifted);
         else
            packed = shifted;
      }

      nir_tex_instr_add_src(tex, nir_tex_src_backend2, packed);
   }

   if (nir_tex_instr_src_index(tex, nir_tex_src_bias) >= 0 &&
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) >= 0) {

      nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
      nir_def *min_lod = nir_steal_tex_src(tex, nir_tex_src_min_lod);
      nir_def *packed = nir_pack_32_2x16_split(b, bias, min_lod);
      nir_tex_instr_add_src(tex, nir_tex_src_lod_bias_min_agx, packed);
   }

   /* We reserve bound sampler #0, so we offset bound samplers by 1 and
    * otherwise map bound samplers as-is.
    */
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_offset);
   if (!sampler)
      sampler = nir_imm_intN_t(b, tex->sampler_index, 16);

   if (!is_txf &&
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle) < 0) {

      nir_tex_instr_add_src(
         tex, nir_tex_src_sampler_handle,
         nir_iadd_imm(b, nir_u2u16(b, sampler), samplers_from_0 ? 0 : 1));
   }

   return true;
}

static bool
legalize_image_lod(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   nir_src *src;

#define CASE(op, idx)                                                          \
   case nir_intrinsic_##op:                                                    \
   case nir_intrinsic_bindless_##op:                                           \
      src = &intr->src[idx];                                                   \
      break;

   switch (intr->intrinsic) {
      CASE(image_load, 3)
      CASE(image_sparse_load, 3)
      CASE(image_store, 4)
      CASE(image_size, 1)
   default:
      return false;
   }

#undef CASE

   if (src->ssa->bit_size == 16)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(src, nir_i2i16(b, src->ssa));
   return true;
}

static nir_def *
txs_for_image(nir_builder *b, nir_intrinsic_instr *intr,
              unsigned num_components, unsigned bit_size, bool query_samples)
{
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   nir_def *lod = query_samples ? NULL : intr->src[1].ssa;
   nir_texop op = query_samples ? nir_texop_texture_samples : nir_texop_txs;

   nir_def *res =
      nir_build_tex(b, op, .texture_handle = intr->src[0].ssa, .lod = lod,
                    .dim = dim, .is_array = nir_intrinsic_image_array(intr),
                    .can_speculate = nir_instr_can_speculate(&intr->instr));

   /* Cube images are implemented as 2D arrays, so we need to divide here. */
   if (dim == GLSL_SAMPLER_DIM_CUBE && res->num_components > 2 &&
       !query_samples) {
      nir_def *divided = nir_udiv_imm(b, nir_channel(b, res, 2), 6);
      res = nir_vector_insert_imm(b, res, divided, 2);
   }

   return res;
}

/* See lower_g11_layered_store */
static bool
agx_g11_layered_store(enum glsl_sampler_dim dim, bool array)
{
   return array || dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE;
}

static nir_def *
image_texel_address(nir_builder *b, nir_intrinsic_instr *intr,
                    bool return_index)
{
   /* First, calculate the address of the PBE descriptor */
   nir_def *desc_address =
      nir_load_from_texture_handle_agx(b, intr->src[0].ssa);

   nir_def *coord = intr->src[1].ssa;

   /* For atomics, we always infer the format. We only go down this path with
    * formatless intrinsics when lowering multisampled image stores, but that
    * uses the return_index path that ignores the block size.
    */
   enum pipe_format format = nir_intrinsic_format(intr);
   assert(return_index || format != PIPE_FORMAT_NONE);

   nir_def *blocksize_B = nir_imm_int(b, util_format_get_blocksize(format));

   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool layered = nir_intrinsic_image_array(intr) ||
                  (dim == GLSL_SAMPLER_DIM_CUBE) ||
                  (dim == GLSL_SAMPLER_DIM_3D);

   /* G11 layered images have a buffer-like PBE, see lower_g11_layered_store */
   if (AGX_G11 && !return_index &&
       agx_g11_layered_store(dim, nir_intrinsic_image_array(intr))) {
      return libagx_g11_layered_address(
         b, desc_address, nir_pad_vec4(b, nir_u2u32(b, coord)),
         nir_imm_bool(b, dim == GLSL_SAMPLER_DIM_1D));
   }

   if (dim == GLSL_SAMPLER_DIM_BUF && return_index) {
      return nir_channel(b, coord, 0);
   } else if (dim == GLSL_SAMPLER_DIM_BUF) {
      return libagx_buffer_texel_address(b, desc_address, coord, blocksize_B);
   } else {
      return libagx_image_texel_address(
         b, desc_address, coord, nir_u2u32(b, intr->src[2].ssa), blocksize_B,
         nir_imm_bool(b, dim == GLSL_SAMPLER_DIM_1D),
         nir_imm_bool(b, dim == GLSL_SAMPLER_DIM_MS), nir_imm_bool(b, layered),
         nir_imm_bool(b, return_index));
   }
}

static void
lower_buffer_image(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *coord_vector = intr->src[1].ssa;
   nir_def *coord = nir_channel(b, coord_vector, 0);

   /* If we're not bindless, assume we don't need an offset (GL driver) */
   if (intr->intrinsic == nir_intrinsic_bindless_image_load ||
       intr->intrinsic == nir_intrinsic_bindless_image_sparse_load) {

      nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      coord = libagx_buffer_texture_offset(b, desc, coord);
   } else if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
      nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
      coord = libagx_buffer_image_offset(b, desc, coord);
   }

   /* Lower the buffer load/store to a 2D image load/store, matching the 2D
    * texture/PBE descriptor the driver supplies for buffer images.
    */
   nir_def *coord2d = coords_for_buffer_texture(b, coord);
   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord2d, 4));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
}

static void
lower_1d_image(nir_builder *b, nir_intrinsic_instr *intr)
{
   nir_def *coord = intr->src[1].ssa;
   bool is_array = nir_intrinsic_image_array(intr);
   nir_def *zero = nir_imm_intN_t(b, 0, coord->bit_size);

   if (is_array) {
      assert(coord->num_components >= 2);
      coord =
         nir_vec3(b, nir_channel(b, coord, 0), zero, nir_channel(b, coord, 1));
   } else {
      assert(coord->num_components >= 1);
      coord = nir_vec2(b, coord, zero);
   }

   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord, 4));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
}

/*
 * Just like for txf, we need special handling around layers (and LODs, but we
 * don't support mipmapped images yet) for robust image_loads. See
 * libagx_lower_txf_robustness for more info.
 */
static bool
lower_image_load_robustness(nir_builder *b, nir_intrinsic_instr *intr)
{
   if (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS)
      return false;

   /* We only need to worry about array-like loads */
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (!nir_intrinsic_image_array(intr) && dim != GLSL_SAMPLER_DIM_CUBE)
      return false;

   /* Determine the coordinate component of the layer. Cubes and cube arrays
    * keep their array in their last non-array coordinate component, other
    * arrays are immediately after.
    */
   unsigned lidx = glsl_get_sampler_dim_coordinate_components(dim);
   if (dim == GLSL_SAMPLER_DIM_CUBE)
      lidx--;

   nir_def *coord = intr->src[1].ssa;
   nir_def *lod = nir_undef(b, 1, 16);
   nir_def *layer = nir_channel(b, coord, lidx);

   /* image_load is effectively the same as txf, reuse the txf lower */
   nir_def *desc = intr->intrinsic == nir_intrinsic_image_load
                      ? descriptor_for_index(b, intr->src[0].ssa)
                      : nir_load_from_texture_handle_agx(b, intr->src[0].ssa);

   nir_def *replaced = libagx_lower_txf_robustness(
      b, desc,
      nir_imm_bool(b, false /* lower LOD */), lod,
      nir_imm_bool(b, false /* lower min LOD */), lod,
      nir_imm_bool(b, true /* lower layer */), layer, nir_channel(b, coord, 0));

   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, replaced, 0));
   return true;
}

static bool
lower_images(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store: {
      /* Legalize MSAA index */
      nir_src_rewrite(&intr->src[2], nir_u2u16(b, intr->src[2].ssa));

      if (intr->intrinsic == nir_intrinsic_image_load ||
          intr->intrinsic == nir_intrinsic_bindless_image_load ||
          intr->intrinsic == nir_intrinsic_bindless_image_sparse_load) {
         lower_image_load_robustness(b, intr);
      }

      switch (nir_intrinsic_image_dim(intr)) {
      case GLSL_SAMPLER_DIM_1D:
         lower_1d_image(b, intr);
         return true;

      case GLSL_SAMPLER_DIM_BUF:
         lower_buffer_image(b, intr);
         return true;

      default:
         return true;
      }
   }

   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
      nir_def_rewrite_uses(
         &intr->def,
         txs_for_image(
            b, intr, intr->def.num_components, intr->def.bit_size,
            intr->intrinsic == nir_intrinsic_bindless_image_samples));
      return true;

   case nir_intrinsic_bindless_image_texel_address:
      nir_def_rewrite_uses(&intr->def, image_texel_address(b, intr, false));
      return true;

   case nir_intrinsic_is_sparse_texels_resident:
      /* Residency information is in bit 0, so we need to mask. Unclear what's
       * in the upper bits. For now, let's match the blob.
       */
      nir_def_replace(
         &intr->def,
         nir_ieq_imm(b, nir_iand_imm(b, intr->src[0].ssa, 1), AGX_RESIDENT));
      return true;

   case nir_intrinsic_sparse_residency_code_and:
      /* ior because residency codes are inverted from NIR */
      nir_def_replace(&intr->def,
                      nir_ior(b, intr->src[0].ssa, intr->src[1].ssa));
      return true;

   case nir_intrinsic_image_size:
   case nir_intrinsic_image_texel_address:
      UNREACHABLE("should've been lowered");

   default:
      return false;
   }
}

/*
 * Map out-of-bounds storage texel buffer accesses and multisampled image stores
 * to -1 indices, which will become an out-of-bounds hardware access. This gives
 * cheap robustness2.
 */
static bool
lower_robustness(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
      break;
   default:
      return false;
   }

   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   bool array = nir_intrinsic_image_array(intr);
   unsigned size_components = nir_image_intrinsic_coord_components(intr);

   nir_def *deref = intr->src[0].ssa;
   nir_def *coord = intr->src[1].ssa;

   bool store = intr->intrinsic == nir_intrinsic_image_deref_store;
   bool g11_layered = AGX_G11 && store && agx_g11_layered_store(dim, array);

   if (dim != GLSL_SAMPLER_DIM_BUF &&
       !(dim == GLSL_SAMPLER_DIM_MS && store) && !g11_layered)
      return false;

   /* Bounds check the coordinate */
   nir_def *size =
      nir_image_deref_size(b, size_components - (dim == GLSL_SAMPLER_DIM_CUBE && !array),
                           32, deref, nir_imm_int(b, 0),
                           .image_dim = dim, .image_array = array);
   /* Cube sizes count cubes, not faces */
   if (dim == GLSL_SAMPLER_DIM_CUBE && !array)
      size = nir_vec3(b, nir_channel(b, size, 0), nir_channel(b, size, 1),
                      nir_imm_int(b, 6));
   else if (dim == GLSL_SAMPLER_DIM_CUBE)
      size = nir_vector_insert_imm(b, size, nir_imul_imm(b, nir_channel(b, size, 2), 6), 2);

   nir_def *oob = nir_bany(b, nir_uge(b, nir_trim_vector(b, coord, size_components), size));

   /* Bounds check the sample */
   if (dim == GLSL_SAMPLER_DIM_MS) {
      nir_def *samples = nir_image_deref_samples(b, 32, deref, .image_dim = dim,
                                                 .image_array = array);

      oob = nir_ior(b, oob, nir_uge(b, intr->src[2].ssa, samples));
   }

   /* Replace the last coordinate component with a large coordinate for
    * out-of-bounds. We pick 0xFFF0 as it fits in 16-bit, and it is not signed
    * as 32-bit so we won't get in-bounds coordinates for arrays due to two's
    * complement wraparound. Additionally it still meets this requirement after
    * adding 0xF, the maximum tail offset.
    *
    * This ensures the resulting hardware coordinate is definitely
    * out-of-bounds, giving hardware-level robustness2 behaviour.
    */
   unsigned c = g11_layered ? 0 : size_components - 1;
   nir_def *r =
      nir_bcsel(b, oob, nir_imm_int(b, 0xFFF0), nir_channel(b, coord, c));

   nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, coord, r, c));
   return true;
}

/*
 * Early texture lowering passes, called by the driver before lowering
 * descriptor bindings. That means these passes operate on texture derefs. The
 * purpose is to make descriptor crawls explicit in the NIR, so that the driver
 * can accurately lower descriptors after this pass but before calling
 * the full agx_nir_lower_texture.
 */
bool
agx_nir_lower_texture_early(nir_shader *s, bool support_lod_bias)
{
   bool progress = false;

   if (AGX_G11)
      NIR_PASS(progress, s, nir_shader_intrinsics_pass,
               g11_coherent_image_atomic, nir_metadata_control_flow, NULL);

   NIR_PASS(progress, s, nir_shader_intrinsics_pass, lower_robustness,
            nir_metadata_control_flow, NULL);

   nir_lower_tex_options lower_tex_options = {
      .lower_txp = ~0,
      .lower_invalid_implicit_lod = true,
      .lower_tg4_offsets = true,
      .lower_index_to_offset = true,
      .lower_sampler_lod_bias = support_lod_bias,

      /* Unclear if/how mipmapped 1D textures work in the hardware. */
      .lower_1d = true,

      /* XXX: Metal seems to handle just like 3D txd, so why doesn't it work?
       * TODO: Stop using this lowering
       */
      .lower_txd_cube_map = true,
   };

   NIR_PASS(progress, s, nir_lower_tex, &lower_tex_options);
   return progress;
}

/*
 * G11 has no LOD query: compute the LOD from coordinate derivatives. The
 * sampler's LOD bias is not applied; Vulkan applies its clamps and mip filter
 * after this (g11_clamp_lod_query in hk_shader.c).
 */
static bool
g11_lower_lod_query(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (tex->op != nir_texop_lod)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   unsigned n = tex->coord_components; /* no layer for LOD queries */
   int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *p = nir_trim_vector(b, tex->src[c].src.ssa, n);

   nir_def *size = nir_i2f32(
      b, nir_build_texture_query(b, tex, nir_texop_txs,
                                 (cube ? 2 : n) + tex->is_array,
                                 nir_type_int32, false, true));

   if (cube) {
      /* Face coordinates span [-1, 1] over the face width */
      nir_def *m = nir_fmax(b, nir_fabs(b, nir_channel(b, p, 0)),
                            nir_fmax(b, nir_fabs(b, nir_channel(b, p, 1)),
                                     nir_fabs(b, nir_channel(b, p, 2))));
      p = nir_fmul(b, p, nir_frcp(b, m));
      size = nir_fmul_imm(b, nir_replicate(b, nir_channel(b, size, 0), 3), 0.5);
   } else {
      size = nir_trim_vector(b, size, n);
   }

   nir_def *dx = nir_fmul(b, nir_ddx(b, p), size);
   nir_def *dy = nir_fmul(b, nir_ddy(b, p), size);
   nir_def *rho2 = nir_fmax(b, nir_fdot(b, dx, dx), nir_fdot(b, dy, dy));
   nir_def *lod = nir_fmul_imm(b, nir_flog2(b, rho2), 0.5);

   nir_def *levels = nir_i2f32(
      b, nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                 nir_type_int32, false, false));
   nir_def *level =
      nir_fmin(b, nir_fmax(b, lod, nir_imm_float(b, 0.0)),
               nir_fadd_imm(b, levels, -1.0));

   /* Null descriptors have no size and query zero */
   nir_def *res = nir_vec2(b, level, lod);
   res = nir_bcsel(b, nir_feq_imm(b, nir_channel(b, size, 0), 0.0),
                   nir_imm_vec2(b, 0.0, 0.0), res);

   nir_def_replace(&tex->def, nir_f2fN(b, res, tex->def.bit_size));
   return true;
}

/*
 * G11 has no gather: sample each of the four texels at its centre. The sampler
 * still applies the wrap mode, the border and the depth compare, and linear
 * filtering at a texel centre returns that texel. Cube gathers move the
 * direction across the face, so edge texels come from the next face.
 *
 * ponytail: no rectangle gathers (GL only), cube corners are whatever the
 * direction lands on
 */
static bool
g11_lower_gather(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if (tex->op != nir_texop_tg4)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   nir_def *coord = nir_f2f32(b, tex->src[c].src.ssa);
   nir_def *offset = nir_steal_tex_src(tex, nir_tex_src_offset);
   nir_def *size = nir_i2f32(
      b, nir_trim_vector(b,
                         nir_build_texture_query(b, tex, nir_texop_txs,
                                                 2 + tex->is_array,
                                                 nir_type_int32, false, true),
                         2));

   /* Face coordinates in [0, 1] (Vulkan 16.5.4), m is the major axis */
   nir_def *x = nir_channel(b, coord, 0), *y = nir_channel(b, coord, 1);
   nir_def *uv = nir_vec2(b, x, y);
   nir_def *z = NULL, *m = NULL, *isx = NULL, *isy = NULL;
   if (cube) {
      z = nir_channel(b, coord, 2);
      nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
      isx = nir_iand(b, nir_fge(b, ax, ay), nir_fge(b, ax, az));
      isy = nir_iand(b, nir_inot(b, isx), nir_fge(b, ay, az));
      m = nir_bcsel(b, isx, ax, nir_bcsel(b, isy, ay, az));
      nir_def *sc =
         nir_bcsel(b, isx, nir_fneg(b, nir_fmul(b, nir_fsign(b, x), z)),
                   nir_bcsel(b, isy, x, nir_fmul(b, nir_fsign(b, z), x)));
      nir_def *tc = nir_bcsel(b, isy, nir_fmul(b, nir_fsign(b, y), z),
                              nir_fneg(b, y));
      uv = nir_fmul_imm(
         b, nir_fadd_imm(b, nir_fdiv(b, nir_vec2(b, sc, tc), m), 1.0), 0.5);
   }

   nir_def *t = nir_fadd_imm(b, nir_fmul(b, uv, size), -0.5);
   if (offset)
      t = nir_fadd(b, t, nir_i2f32(b, offset));
   nir_def *i0 = nir_fadd_imm(b, nir_ffloor(b, t), 0.5);
   nir_def *centre[2] = {nir_fdiv(b, i0, size),
                         nir_fdiv(b, nir_fadd_imm(b, i0, 1.0), size)};

   /* Gather order: (i0, j1), (i1, j1), (i1, j0), (i0, j0) */
   static const unsigned ij[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
   nir_def *out[4];
   for (unsigned k = 0; k < 4; ++k) {
      nir_def *s = nir_channel(b, centre[ij[k][0]], 0);
      nir_def *u = nir_channel(b, centre[ij[k][1]], 1);
      nir_def *p;
      if (cube) {
         /* A texel off the face is the next face's edge texel: put it at
          * k = size / (size - 1), which projects to that texel's centre
          */
         s = nir_fadd_imm(b, nir_fmul_imm(b, s, 2.0), -1.0);
         u = nir_fadd_imm(b, nir_fmul_imm(b, u, 2.0), -1.0);
         nir_def *out_s = nir_fgt_imm(b, nir_fabs(b, s), 1.0);
         nir_def *out_u = nir_fgt_imm(b, nir_fabs(b, u), 1.0);
         nir_def *w = nir_channel(b, size, 0);
         nir_def *k = nir_fdiv(b, w, nir_fmax_imm(b, nir_fadd_imm(b, w, -1.0), 1.0));
         nir_def *s2 = nir_bcsel(b, out_s, nir_fmul(b, nir_fsign(b, s), k),
                                 nir_bcsel(b, out_u, nir_fmul(b, s, k), s));
         u = nir_bcsel(b, out_u, nir_fmul(b, nir_fsign(b, u), k),
                       nir_bcsel(b, out_s, nir_fmul(b, u, k), u));
         s = nir_fmul(b, s2, m);
         u = nir_fmul(b, u, m);
         p = nir_vec3(
            b,
            nir_bcsel(b, isx, x,
                      nir_bcsel(b, isy, s, nir_fmul(b, nir_fsign(b, z), s))),
            nir_bcsel(b, isy, y, nir_fneg(b, u)),
            nir_bcsel(b, isx, nir_fneg(b, nir_fmul(b, nir_fsign(b, x), s)),
                      nir_bcsel(b, isy, nir_fmul(b, nir_fsign(b, y), u), z)));
      } else {
         p = nir_vec2(b, s, u);
      }

      if (tex->is_array) {
         p = nir_vector_insert_imm(
            b, nir_pad_vector(b, p, p->num_components + 1),
            nir_channel(b, coord, tex->coord_components - 1),
            p->num_components);
      }
      p = nir_f2fN(b, p, tex->src[c].src.ssa->bit_size);

      nir_def *zero = nir_imm_float(b, 0.0);

      /* Clones get their uses on insertion, so edit them after */
      nir_tex_instr *smp =
         nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
      smp->op = nir_texop_txl;
      smp->def.num_components = tex->is_shadow ? 1 : 4;
      smp->is_new_style_shadow = true;
      smp->component = 0;
      nir_builder_instr_insert(b, &smp->instr);
      nir_src_rewrite(&smp->src[c].src, p);
      nir_tex_instr_add_src(smp, nir_tex_src_lod, zero);
      out[k] = nir_channel(b, &smp->def, tex->is_shadow ? 0 : tex->component);
   }

   nir_def_replace(&tex->def, nir_vec(b, out, 4));
   return true;
}

/*
 * G11 has no LOD modes with a minimum. Compute the LOD from derivatives
 * (gradients go through nir_lower_tex) and sample at max(LOD, min_lod).
 */
static bool
g11_lower_min_lod(nir_builder *b, nir_tex_instr *tex, UNUSED void *data)
{
   if ((tex->op != nir_texop_tex && tex->op != nir_texop_txb) ||
       nir_tex_instr_src_index(tex, nir_tex_src_min_lod) < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   /* LOD queries take no layer */
   unsigned n = tex->coord_components - tex->is_array;
   nir_def *coord =
      nir_trim_vector(b, nir_get_tex_src(tex, nir_tex_src_coord), n);

   /* Clones get their uses on insertion, so edit them after */
   nir_tex_instr *q = nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   q->op = nir_texop_lod;
   q->is_shadow = false;
   q->dest_type = nir_type_float32;
   q->coord_components = n;
   q->def.num_components = 2;
   q->def.bit_size = 32;
   nir_builder_instr_insert(b, &q->instr);
   for (int i = q->num_srcs - 1; i >= 0; --i) {
      nir_tex_src_type t = q->src[i].src_type;
      if (t == nir_tex_src_coord)
         nir_src_rewrite(&q->src[i].src, coord);
      else if (t != nir_tex_src_texture_handle &&
               t != nir_tex_src_sampler_handle &&
               t != nir_tex_src_texture_offset &&
               t != nir_tex_src_sampler_offset)
         nir_tex_instr_remove_src(q, i);
   }

   nir_def *lod = nir_channel(b, &q->def, 1);
   nir_def *bias = nir_steal_tex_src(tex, nir_tex_src_bias);
   if (bias)
      lod = nir_fadd(b, lod, nir_f2f32(b, bias));
   lod = nir_fmax(b, lod,
                  nir_f2f32(b, nir_steal_tex_src(tex, nir_tex_src_min_lod)));

   tex->op = nir_texop_txl;
   nir_tex_instr_add_src(tex, nir_tex_src_lod, lod);
   return true;
}

bool
agx_nir_lower_texture(nir_shader *s)
{
   bool progress = false;
   bool samplers_from_0 = agx_g11_samplers_from_0(s);

   nir_tex_src_type_constraints tex_constraints = {
      [nir_tex_src_lod] = {true, 16},
      [nir_tex_src_bias] = {true, 16},
      [nir_tex_src_ms_index] = {true, 16},
      [nir_tex_src_min_lod] = {true, 16},
      [nir_tex_src_texture_offset] = {true, 16},
      [nir_tex_src_sampler_offset] = {true, 16},
   };

   /* Insert fences before lowering image atomics, since image atomics need
    * different fencing than other image operations.
    */
   NIR_PASS(progress, s, nir_shader_intrinsics_pass, fence_image,
            nir_metadata_control_flow, NULL);

   NIR_PASS(progress, s, nir_lower_image_atomics_to_global, NULL, NULL);

   if (AGX_G11) {
      nir_lower_tex_options txd_clamp = {.lower_txd_clamp = true};
      NIR_PASS(progress, s, nir_lower_tex, &txd_clamp);
      NIR_PASS(progress, s, nir_shader_tex_pass, g11_lower_min_lod,
               nir_metadata_control_flow, NULL);
      NIR_PASS(progress, s, nir_shader_tex_pass, g11_lower_gather,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(progress, s, nir_shader_intrinsics_pass, legalize_image_lod,
            nir_metadata_control_flow, NULL);
   NIR_PASS(progress, s, nir_shader_intrinsics_pass, lower_images,
            nir_metadata_control_flow, NULL);
   NIR_PASS(progress, s, nir_legalize_16bit_sampler_srcs, tex_constraints);

   /* Fold constants after nir_legalize_16bit_sampler_srcs so we can detect 0 in
    * lower_regular_texture. This is required for correctness.
    */
   NIR_PASS(progress, s, nir_opt_constant_folding);

   /* Lower texture sources after legalizing types (as the lowering depends on
    * 16-bit multisample indices) but before lowering queries (as the lowering
    * generates txs for array textures).
    */
   if (AGX_G11)
      NIR_PASS(progress, s, nir_shader_tex_pass, g11_lower_lod_query,
               nir_metadata_control_flow, NULL);

   NIR_PASS(progress, s, nir_shader_instructions_pass, lower_regular_texture,
            nir_metadata_none, &samplers_from_0);
   NIR_PASS(progress, s, nir_shader_instructions_pass, lower_tex_crawl,
            nir_metadata_control_flow, NULL);

   return progress;
}

static bool
lower_multisampled_store(nir_builder *b, nir_intrinsic_instr *intr,
                         UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_bindless_image_store)
      return false;

   if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_MS)
      return false;

   nir_def *index_px = nir_u2u32(b, image_texel_address(b, intr, true));
   nir_def *coord2d = coords_for_buffer_texture(b, index_px);

   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord2d, 4));
   nir_src_rewrite(&intr->src[2], nir_imm_int(b, 0));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
   nir_intrinsic_set_image_array(intr, false);
   return true;
}

/*
 * G11's image write to arrays, 3D and cubes ends the thread. Write them as 2D
 * through a buffer-like PBE (hk_image_view.c) at the texel's index. An
 * out-of-bounds write has x = 0xFFF0 from lower_robustness.
 */
static bool
lower_g11_layered_store(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic != nir_intrinsic_bindless_image_store ||
       !agx_g11_layered_store(nir_intrinsic_image_dim(intr),
                              nir_intrinsic_image_array(intr)))
      return false;

   nir_def *coord = nir_u2u32(b, intr->src[1].ssa);
   nir_def *desc = nir_load_from_texture_handle_agx(b, intr->src[0].ssa);
   bool is_1d = nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_1D;
   nir_def *index = libagx_g11_layered_index(b, desc, nir_pad_vec4(b, coord),
                                             nir_imm_bool(b, is_1d));
   nir_def *coord2d = coords_for_buffer_texture(b, index);

   nir_src_rewrite(&intr->src[1], nir_pad_vector(b, coord2d, 4));
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
   nir_intrinsic_set_image_array(intr, false);

   /* The 2D write is not clipped to the image, skip it */
   nir_instr_remove(&intr->instr);
   nir_push_if(b, nir_ult_imm(b, nir_channel(b, coord, 0), 0x4000));
   nir_builder_instr_insert(b, &intr->instr);
   nir_pop_if(b, NULL);
   return true;
}

bool
agx_nir_lower_g11_layered_image_store(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, lower_g11_layered_store,
                                     nir_metadata_none, NULL);
}

bool
agx_nir_lower_multisampled_image_store(nir_shader *s)
{
   return nir_shader_intrinsics_pass(s, lower_multisampled_store,
                                     nir_metadata_control_flow, NULL);
}

/*
 * Given a non-bindless instruction, return whether agx_nir_lower_texture will
 * lower it to something involving a descriptor crawl. This requires the driver
 * to lower the instruction to bindless before calling agx_nir_lower_texture.
 * The implementation just enumerates the cases handled in this file.
 */
bool
agx_nir_needs_texture_crawl(nir_instr *instr)
{
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      /* Queries, atomics always become a crawl */
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_samples:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_image_atomic:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_atomic_swap:
      case nir_intrinsic_image_deref_atomic_swap:
         return true;

      /* Multisampled stores need a crawl, others do not */
      case nir_intrinsic_image_store:
      case nir_intrinsic_image_deref_store:
         return nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_MS;

      /* Array loads need a crawl, other load do not */
      case nir_intrinsic_image_load:
         return nir_intrinsic_image_array(intr) ||
                nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_CUBE;

      default:
         return false;
      }
   } else if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);

      /* Array textures get clamped to their size via txs */
      if (tex->is_array && !(tex->backend_flags & AGX_TEXTURE_FLAG_NO_CLAMP))
         return true;

      switch (tex->op) {
      /* Queries always become a crawl */
      case nir_texop_txs:
      case nir_texop_texture_samples:
      case nir_texop_query_levels:
         return true;

      /* Buffer textures need their format read and txf needs its LOD/layer
       * clamped.  Buffer textures are only read through txf.
       */
      case nir_texop_txf:
      case nir_texop_txf_ms:
         return has_nonzero_lod(tex) || tex->is_array ||
                tex->sampler_dim == GLSL_SAMPLER_DIM_BUF;

      default:
         return false;
      }
   }

   return false;
}
