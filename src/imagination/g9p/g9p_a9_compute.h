/* SPDX-License-Identifier: MIT */
/* One invocation is the whole subgroup on G5P. */
static bool
a9_lower_subgroups_size1(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   b->cursor = nir_before_instr(&in->instr);
   nir_def *v, *bit, *parts[NIR_MAX_VEC_COMPONENTS];
   unsigned n = in->def.num_components, bits = in->def.bit_size;
   switch (in->intrinsic) {
   case nir_intrinsic_load_subgroup_size:
      v = nir_imm_int(b, 1); break;
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_first_invocation:
   case nir_intrinsic_last_invocation:
      v = nir_imm_int(b, 0); break;
   case nir_intrinsic_load_num_subgroups:
      v = nir_imm_int(b, b->shader->info.workgroup_size[0] *
                        b->shader->info.workgroup_size[1] *
                        b->shader->info.workgroup_size[2]); break;
   case nir_intrinsic_load_subgroup_id:
      v = nir_load_local_invocation_index(b); break;
   case nir_intrinsic_load_subgroup_eq_mask:
   case nir_intrinsic_load_subgroup_ge_mask:
   case nir_intrinsic_load_subgroup_le_mask:
   case nir_intrinsic_ballot:
      parts[0] = in->intrinsic == nir_intrinsic_ballot ?
                    nir_b2iN(b, in->src[0].ssa, bits) : nir_imm_intN_t(b, 1, bits);
      for (unsigned j = 1; j < n; j++) parts[j] = nir_imm_intN_t(b, 0, bits);
      v = nir_vec(b, parts, n); break;
   case nir_intrinsic_load_subgroup_gt_mask:
   case nir_intrinsic_load_subgroup_lt_mask:
   case nir_intrinsic_ballot_bit_count_exclusive:
      v = nir_imm_zero(b, n, bits); break;
   case nir_intrinsic_vote_ieq:
   case nir_intrinsic_vote_feq:
   case nir_intrinsic_elect:
      v = nir_imm_true(b); break;
   case nir_intrinsic_vote_any:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_rotate:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_quad_vote_any:
   case nir_intrinsic_quad_vote_all:
   case nir_intrinsic_reduce:
   case nir_intrinsic_inclusive_scan:
      v = in->src[0].ssa; break;
   case nir_intrinsic_inverse_ballot:
   case nir_intrinsic_ballot_bitfield_extract:
   case nir_intrinsic_ballot_bit_count_reduce:
   case nir_intrinsic_ballot_bit_count_inclusive:
   case nir_intrinsic_ballot_find_lsb:
   case nir_intrinsic_ballot_find_msb:
      bit = nir_iand_imm(b, nir_channel(b, in->src[0].ssa, 0), 1);
      if (in->intrinsic == nir_intrinsic_inverse_ballot)
         v = nir_ine_imm(b, bit, 0);
      else if (in->intrinsic == nir_intrinsic_ballot_bitfield_extract)
         v = nir_iand(b, nir_ieq_imm(b, in->src[1].ssa, 0), nir_ine_imm(b, bit, 0));
      else if (in->intrinsic == nir_intrinsic_ballot_find_lsb ||
               in->intrinsic == nir_intrinsic_ballot_find_msb)
         v = nir_bcsel(b, nir_ine_imm(b, bit, 0), nir_imm_int(b, 0), nir_imm_int(b, -1));
      else
         v = nir_u2uN(b, bit, bits);
      break;
   case nir_intrinsic_exclusive_scan: {
      nir_const_value identity = nir_alu_binop_identity(nir_intrinsic_reduction_op(in), bits);
      nir_def *scalar = nir_build_imm(b, 1, bits, &identity);
      for (unsigned j = 0; j < n; j++) parts[j] = scalar;
      v = nir_vec(b, parts, n); break;
   }
   default: return false;
   }
   nir_def_replace(&in->def, v);
   return true;
}

/* Apple's shared-memory size codes require size-aligned 1/2/4-dword runs. */
static nir_mem_access_size_align
a9_shared_size_align(nir_intrinsic_op op, uint8_t bytes, uint8_t bit_size,
                     uint32_t align_mul, uint32_t align_offset,
                     bool offset_is_const, enum gl_access_qualifier access,
                     const void *data)
{
   unsigned align = nir_combined_align(align_mul, align_offset);
   if (bit_size != 32 || align < 4)
      return (nir_mem_access_size_align) { 1, bit_size, bit_size / 8 };
   unsigned comps = bytes / 4;
   unsigned n = comps >= 4 && align >= 16 ? 4 : comps >= 2 && align >= 8 ? 2 : 1;
   return (nir_mem_access_size_align) { n, 32, 4 * n, nir_mem_access_shift_method_scalar };
}

/* Specialise storage writes before ALU lowering. Two data components mark
 * Apple's packed 0x18 form; raw 0x1a always has four dwords. Cube image
 * coordinates are already x,y,face (or 6*cube+face) in SPIR-V/NIR. */
static bool
a9_pack_image_store(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_image_deref_store)
      return false;
   nir_variable *v = nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]));
   if (!v || nir_src_bit_size(in->src[3]) != 32)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def *value = in->src[3].ssa, *lo, *hi = nir_imm_int(b, 0);
   switch (v->data.image.format) {
   case PIPE_FORMAT_R32_UINT: case PIPE_FORMAT_R32_SINT: case PIPE_FORMAT_R32_FLOAT:
      value = nir_vec4(b, nir_channel(b, value, 0), hi, hi, hi);
      break;
   case PIPE_FORMAT_R32G32B32A32_UINT: case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      return false;
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      lo = nir_pack_unorm_4x8(b, value);
      value = nir_vec2(b, lo, hi);
      break;
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      hi = nir_pack_half_2x16(b, nir_channels(b, value, 0xc));
      FALLTHROUGH;
   case PIPE_FORMAT_R16G16_FLOAT:
      lo = nir_pack_half_2x16(b, nir_channels(b, value, 0x3));
      value = nir_vec2(b, lo, hi);
      break;
   case PIPE_FORMAT_R16_FLOAT:
      lo = nir_pack_half_2x16(b, nir_vec2(b, nir_channel(b, value, 0), nir_imm_float(b, 0)));
      value = nir_vec2(b, lo, hi);
      break;
   /* integer channels of 8 and 16 bits: four 16-bit lanes in the two words, as the f16 formats above (the
    * store converts a lane to the format's channel) */
   case PIPE_FORMAT_R8G8B8A8_UINT: case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT: case PIPE_FORMAT_R16G16B16A16_SINT:
      hi = nir_ior(b, nir_iand_imm(b, nir_channel(b, value, 2), 0xffff),
                   nir_ishl_imm(b, nir_channel(b, value, 3), 16));
      FALLTHROUGH;
   case PIPE_FORMAT_R8G8_UINT: case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R16G16_UINT: case PIPE_FORMAT_R16G16_SINT:
      lo = nir_ior(b, nir_iand_imm(b, nir_channel(b, value, 0), 0xffff),
                   nir_ishl_imm(b, nir_channel(b, value, 1), 16));
      value = nir_vec2(b, lo, hi);
      break;
   case PIPE_FORMAT_R8_UINT: case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R16_UINT: case PIPE_FORMAT_R16_SINT:
      lo = nir_iand_imm(b, nir_channel(b, value, 0), 0xffff);
      value = nir_vec2(b, lo, hi);
      break;
   default:
      return false; /* a9_image() records the format by name */
   }
   nir_src_rewrite(&in->src[3], value);
   in->num_components = value->num_components;
   return true;
}

/* The texture unit takes an integer array layer even for filtered samples. */
static bool
a9_lower_array_layer(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_txl || tex->sampler_dim != GLSL_SAMPLER_DIM_2D || !tex->is_array)
      return false;
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (ci < 0) return false;
   b->cursor = nir_before_instr(&tex->instr);
   nir_def *co = tex->src[ci].src.ssa;
   nir_def *layer = nir_f2u32(b, nir_fround_even(b, nir_fmax(b, nir_channel(b, co, 2),
                                                             nir_imm_float(b, 0))));
   nir_src_rewrite(&tex->src[ci].src,
                  nir_vec3(b, nir_channel(b, co, 0), nir_channel(b, co, 1), layer));
   return true;
}

/* The grid owns disjoint stride-sized regions. Keep this before shared
 * vectorisation: the ordinary SSBO lowering handles vectors and atomics. */
static bool
a9_spill_shared(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic == nir_intrinsic_barrier) {
      nir_variable_mode modes = nir_intrinsic_memory_modes(in);
      if (!(modes & nir_var_mem_shared)) return false;
      nir_intrinsic_set_memory_modes(in, modes | nir_var_mem_ssbo);
      return true;
   }
   nir_intrinsic_op op;
   unsigned off_src = 0;
   switch (in->intrinsic) {
   case nir_intrinsic_load_shared: op = nir_intrinsic_load_ssbo; break;
   case nir_intrinsic_store_shared: op = nir_intrinsic_store_ssbo; off_src = 1; break;
   case nir_intrinsic_shared_atomic: op = nir_intrinsic_ssbo_atomic; break;
   case nir_intrinsic_shared_atomic_swap: op = nir_intrinsic_ssbo_atomic_swap; break;
   default: return false;
   }
   b->cursor = nir_before_instr(&in->instr);
   nir_def *wg = nir_load_workgroup_id(b), *nwg = nir_load_num_workgroups(b);
   nir_def *linear = nir_iadd(b, nir_channel(b, wg, 0),
      nir_imul(b, nir_channel(b, nwg, 0), nir_iadd(b, nir_channel(b, wg, 1),
         nir_imul(b, nir_channel(b, nwg, 1), nir_channel(b, wg, 2)))));
   nir_def *offset = nir_iadd(b, nir_imul_imm(b, linear, *(unsigned *)data),
      nir_iadd_imm(b, in->src[off_src].ssa, nir_intrinsic_base(in)));
   nir_def *index = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0),
      .desc_set = G9P_SHARED_SPILL, .binding = 0,
      .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_intrinsic_instr *spill = nir_intrinsic_instr_create(b->shader, op);
   spill->num_components = in->num_components;
   nir_intrinsic_set_access(spill, nir_intrinsic_access(in));
   if (op == nir_intrinsic_store_ssbo) {
      spill->src[0] = nir_src_for_ssa(in->src[0].ssa);
      spill->src[1] = nir_src_for_ssa(index);
      spill->src[2] = nir_src_for_ssa(offset);
      nir_intrinsic_set_write_mask(spill, nir_intrinsic_write_mask(in));
   } else {
      spill->src[0] = nir_src_for_ssa(index);
      spill->src[1] = nir_src_for_ssa(offset);
      if (op != nir_intrinsic_load_ssbo) {
         nir_intrinsic_set_atomic_op(spill, nir_intrinsic_atomic_op(in));
         spill->src[2] = nir_src_for_ssa(in->src[1].ssa);
         if (op == nir_intrinsic_ssbo_atomic_swap)
            spill->src[3] = nir_src_for_ssa(in->src[2].ssa);
      }
      nir_def_init(&spill->instr, &spill->def, in->def.num_components, in->def.bit_size);
   }
   if (op == nir_intrinsic_load_ssbo || op == nir_intrinsic_store_ssbo) {
      nir_intrinsic_set_align_mul(spill, nir_intrinsic_align_mul(in));
      nir_intrinsic_set_align_offset(spill,
         (nir_intrinsic_align_offset(in) + nir_intrinsic_base(in)) % nir_intrinsic_align_mul(in));
   }
   nir_builder_instr_insert(b, &spill->instr);
   if (op != nir_intrinsic_store_ssbo)
      nir_def_rewrite_uses(&in->def, &spill->def);
   nir_instr_remove(&in->instr);
   return true;
}


/* spread the low 16 bits of v to the even bit positions (pvr_arch_g5p_layout.c g5p_spread()) */
static nir_def *
a9_spread(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 8)), 0x00ff00ff);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 4)), 0x0f0f0f0f);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33333333);
   return nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55555555);
}

/* An image atomic on a 32-bit 2D, 2D-array or cube storage image: no A9 image atomic is known, so it is a
 * device atomic on the texel's address, the image's base (G9P_IMAGE_BASE) + layer * layer stride + its
 * rectangular Morton index * 4 (pvr_arch_g5p_layout.c g5p_twiddle2d(): y in bit 0 for the shorter side's
 * bits, the rest of the longer side above), the Morton bits and the stride from G9P_IMAGE_INFO. */
static bool
a9_lower_image_atomic(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_image_deref_atomic && in->intrinsic != nir_intrinsic_image_deref_atomic_swap)
      return false;
   if (getenv("G5P_NO_IMAGE_ATOMIC"))
      return false;
   nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
   nir_variable *v = deref ? nir_deref_instr_get_variable(deref) : NULL;
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   if (!v || deref->deref_type != nir_deref_type_var || v->data.binding >= 256 || v->data.descriptor_set >= 4 ||
       in->def.bit_size != 32 || (dim != GLSL_SAMPLER_DIM_2D && dim != GLSL_SAMPLER_DIM_CUBE))
      return false;
   const enum pipe_format f = v->data.image.format;
   if (f != PIPE_FORMAT_R32_UINT && f != PIPE_FORMAT_R32_SINT && f != PIPE_FORMAT_NONE)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   const unsigned binding = v->data.descriptor_set << 16 | v->data.binding;
   nir_def *c = in->src[1].ssa;
   nir_def *x = nir_channel(b, c, 0), *y = nir_channel(b, c, 1);
   nir_def *layer = (nir_intrinsic_image_array(in) || dim == GLSL_SAMPLER_DIM_CUBE) ? nir_channel(b, c, 2)
                                                                                    : nir_imm_int(b, 0);
   nir_def *info_idx = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0), .desc_set = G9P_IMAGE_INFO,
                                                 .binding = binding, .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_def *info = nir_load_ssbo(b, 2, 32, info_idx, nir_imm_int(b, 0), .align_mul = 8, .align_offset = 0);
   nir_def *bits = nir_channel(b, info, 0), *stride = nir_channel(b, info, 1);
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), bits), -1);
   nir_def *morton = nir_ior(b, nir_ior(b, nir_ishl_imm(b, a9_spread(b, nir_iand(b, x, mask)), 1),
                                        a9_spread(b, nir_iand(b, y, mask))),
                             nir_ishl(b, nir_iand(b, nir_ior(b, x, y), nir_inot(b, mask)), bits));
   nir_def *offset = nir_iadd(b, nir_imul(b, layer, stride), nir_ishl_imm(b, morton, 2));
   nir_def *base_idx = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0), .desc_set = G9P_IMAGE_BASE,
                                                 .binding = binding, .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_def *r;
   if (in->intrinsic == nir_intrinsic_image_deref_atomic_swap)
      r = nir_ssbo_atomic_swap(b, 32, base_idx, offset, in->src[3].ssa, in->src[4].ssa,
                               .atomic_op = nir_intrinsic_atomic_op(in));
   else
      r = nir_ssbo_atomic(b, 32, base_idx, offset, in->src[3].ssa, .atomic_op = nir_intrinsic_atomic_op(in));
   nir_def_replace(&in->def, r);
   return true;
}

bool g9p_a9_compile_compute(nir_shader *nir, struct g9p_shader *out, void *mem_ctx)
{
   nir->options = &nir_options_a9;
   const nir_lower_compute_system_values_options csv = {
      .lower_cs_local_id_to_index = true, .global_id_is_32bit = true,
   };
   memset(out, 0, sizeof(*out));
   out->a9 = true;
   a9_last_refusal[0] = 0;
   lower_front(nir, false);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, a9_lower_subgroups_size1,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, a9_pack_image_store,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, a9_lower_image_atomic, nir_metadata_none, NULL);
   NIR_PASS(_, nir, nir_lower_alu);
   /* lower_front() already allocated and lowered shared variables. Doing
    * it again double-counts the allocation after addresses became explicit. */
   /* Shared-memory atomics in threadgroup memory (g5p_shared_atomic()'s LL/SC loop) hang the GPU; in device
    * memory they are the storage buffer atomics that work: such a kernel takes the spill path too. */
   bool shared_atomics = false;
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            if (instr->type == nir_instr_type_intrinsic &&
                (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_shared_atomic ||
                 nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_shared_atomic_swap))
               shared_atomics = true;
   if (nir->info.shared_size > 16384 || (shared_atomics && nir->info.shared_size && !getenv("G5P_TG_ATOMICS"))) {
      out->shared_spill_stride = ALIGN_POT(nir->info.shared_size, 64);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, a9_spill_shared,
               nir_metadata_control_flow, &out->shared_spill_stride);
      nir->info.shared_size = 0;
   }
   const nir_lower_mem_access_bit_sizes_options shared_opts = {
      .modes = nir_var_mem_shared, .callback = a9_shared_size_align,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &shared_opts);
   out->a9_local_dwords = 4 + DIV_ROUND_UP(nir->info.shared_size, 4);
   NIR_PASS(_, nir, nir_shader_tex_pass, a9_lower_array_layer, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   /* A kernel that ran out of registers is compiled again in pressure mode
    * (g9p_compile.c "pressure"). Clone before compile_back mutates nir. */
   nir_shader *again = nir_shader_clone(mem_ctx, nir);
   const struct g9p_shader saved = *out;
   /* The first attempt is provisional: an admitted retry is not a refusal. */

   const bool compiled = compile_back(nir, out, MESA_SHADER_COMPUTE, NULL, 0,
                                      false, false, mem_ctx, false, false);

   if (!compiled) {
      if (!again || strncmp(out->a9_refusal, "out of registers", 16)) {

         return false;
      }
      /* Preserve the existing pressure retry and its 64-home ceiling. Only a second
       * register refusal gets Apple's larger budget, using the same pressure
       * mode on a fresh clone of the prepared NIR. */
      nir_shader *budget = nir_shader_clone(mem_ctx, again);
      *out = saved;

      const bool retried = compile_back(again, out, MESA_SHADER_COMPUTE, NULL, 0,
                                        false, false, mem_ctx, true, false);

      if (!retried) {
         if (strncmp(out->a9_refusal, "out of registers", 16)) {

            return false;
         }
         *out = saved;
         if (!compile_back(budget, out, MESA_SHADER_COMPUTE, NULL, 0,
                           false, false, mem_ctx, true, true))
            return false;
      }
   }
   /* the fixed common-store places of texture words (g9p_a9_tex.h) */
   bool lods = false;
   for (unsigned i = 0; i < out->a9_num_uploads; i++)
      lods |= out->a9_uploads[i].kind == G9P_A9_UP_LOD;
   if (lods && out->num_buffers > 13) {
      if (!out->a9_refusal[0])
         snprintf(out->a9_refusal, sizeof(out->a9_refusal),
               "more than 13 buffers with shared texture levels (common 28-30)");
      return backend_failure(out, &(struct g9p_ctx){0});
   }
   if (out->a9_num_uploads && out->num_buffers > 15) {
      if (!out->a9_refusal[0])
         snprintf(out->a9_refusal, sizeof(out->a9_refusal),
               "%u buffers with sampled textures (buffer words reach the texture words at common 32)",
               out->num_buffers);
      return backend_failure(out, &(struct g9p_ctx){0});
   }
   for (unsigned i = 0; i < out->a9_num_uploads && out->num_textures; i++) {
      const struct g9p_a9_upload *u = &out->a9_uploads[i];
      if (u->common < 40 + 8 * out->num_textures && u->common + u->dwords > 40) {
         if (!out->a9_refusal[0])
            snprintf(out->a9_refusal, sizeof(out->a9_refusal),
                     "compute texture upload at common %u..%u overlaps storage image slots 40..%u",
                     u->common, u->common + u->dwords - 1, 40 + 8 * out->num_textures - 1);
         return backend_failure(out, &(struct g9p_ctx){0});
      }
   }
   return true;
}
