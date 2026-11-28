/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * NIR preparation and the compiler's pipeline: selection, waits, register
 * allocation, packing.
 */

#include <math.h>

#include "xd_compiler.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_schedule.h"
#include "compiler/glsl_types.h"

const nir_shader_compiler_options xd_nir_options = {
   /* st/mesa hands lowered IO; x-droid's gallium driver unlowers it (xd_gl.c) */
   .io_options = nir_io_has_intrinsics,
   .fuse_ffma32 = true,
   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_fpow = true,
   .lower_flrp16 = true,
   .lower_flrp32 = true,
   .lower_fceil = true,  /* -floor(-x) */
   .lower_ftrunc = true, /* floor(|x|) with x's sign */
   .lower_fmod = true,
   .lower_isign = true,
   .lower_iabs = true, /* keeps imax(x, -x) from turning back into iabs */
   .lower_fsign = true,
   .lower_uadd_carry = true,
   .lower_usub_borrow = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .lower_fsqrt = true,
   .lower_hadd = true,
   .max_unroll_iterations = 32,
};

static void
optimize(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_peephole_select, &(nir_opt_peephole_select_options){
                  .limit = 8, .indirect_load_ok = false, .expensive_alu_ok = true});
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

/* I/O sizes in vec4 slots (locations) for nir_lower_io */
int
xd_io_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/* Texture size and level queries read what the driver puts in the push
 * constants (Apple's driver too gives the sizes in uniforms): per texture
 * T, at byte XD_TEXINFO + 16 T, width, height, depth or layers, levels
 * (32 bits each). The size at a level is max(1, size >> level). */
static bool
lower_tex_queries(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txs && tex->op != nir_texop_query_levels)
      return false;
   int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (ti < 0)
      return false;
   nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(tex->src[ti].src));
   if (var->data.binding >= 16)
      return false; /* left to fail in selection */
   unsigned base = XD_TEXINFO + 16 * var->data.binding;
   b->cursor = nir_before_instr(instr);
   nir_def *res;
   if (tex->op == nir_texop_query_levels) {
      res = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = base + 12, .range = 4);
   } else {
      int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod = li >= 0 ? tex->src[li].src.ssa : nir_imm_int(b, 0);
      nir_def *c[4];
      unsigned n = tex->def.num_components;
      for (unsigned i = 0; i < n; ++i) {
         c[i] = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = base + 4 * i,
                                       .range = 4);
         if (!(tex->is_array && i == n - 1))
            c[i] = nir_umax(b, nir_ushr(b, c[i], lod), nir_imm_int(b, 1));
      }
      res = nir_vec(b, c, n);
   }
   nir_def_replace(&tex->def, res);
   return true;
}

/* A 32-bit fragment input used only as fp16 (f2f16 of each read, e.g.
 * half4(in.col)) is read into halves directly, as Apple's code does
 * (`51 00 01 80`): the interpolator rounds to fp16 itself, and on the GPU its
 * rounding differs from a convert after a 32-bit read in borderline cases
 * (13 of 124 pixels of the lab's colour triangle, one unit each). Not for
 * flat inputs, which are copied, nor f2f16_rtz. */
static bool
fold_input_f2f16(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input || intr->def.bit_size != 32 ||
       intr->def.num_components != 1)
      return false;
   nir_shader *nir = b->shader;
   unsigned loc = nir_intrinsic_io_semantics(intr).location;
   nir_foreach_shader_in_variable(var, nir) {
      if (var->data.location == (int)loc && var->data.interpolation == INTERP_MODE_FLAT)
         return false;
   }
   if (nir_def_is_unused(&intr->def))
      return false;
   nir_foreach_use_including_if(src, &intr->def) {
      if (nir_src_is_if(src) || nir_src_parent_instr(src)->type != nir_instr_type_alu)
         return false;
      nir_op op = nir_instr_as_alu(nir_src_parent_instr(src))->op;
      if (op != nir_op_f2f16 && op != nir_op_f2f16_rtne && op != nir_op_f2fmp)
         return false;
   }
   nir_intrinsic_instr *h = nir_instr_as_intrinsic(nir_instr_clone(nir, &intr->instr));
   h->def.bit_size = 16;
   nir_intrinsic_set_dest_type(h, nir_type_float16);
   b->cursor = nir_after_instr(&intr->instr);
   nir_builder_instr_insert(b, &h->instr);
   /* the converts' uses only: removing them here (often the next
    * instruction) cut the pass's walk short, and later inputs were read as
    * 32 bits and converted, rounding differently from the halves read
    * before them (dEQP's mediump compares of equal values); DCE follows */
   nir_foreach_use_safe(src, &intr->def)
      nir_def_rewrite_uses(&nir_instr_as_alu(nir_src_parent_instr(src))->def, &h->def);
   return true;
}

/*
 * Conversions from 8- and 16-bit integers through 32 bits: the instruction
 * selection zero-extends (0 + x, as Apple's compiler does) and converts
 * 32-bit integers to floats; sign-extension is a shift pair. Run after the
 * last optimisation, which would fold them back (vertex attributes of
 * normalized and scaled formats, xdroid's gallium driver).
 */
/* sin and cos: the angle in quadrants, 4 * fract(x / tau) (+ a quarter
 * turn for cos), into fsin_agx (sin_pt_1, sin_pt_2: xd_isel.c), as Apple's
 * compiler reduces it */
static bool
lower_sincos(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_fsin && alu->op != nir_op_fcos) || alu->def.bit_size == 64)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   const unsigned bits = alu->def.bit_size;
   nir_def *x = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0));
   /* cos: x / tau + 1/4 in one fma, as Apple's (one rounding: the turn
    * count is up to 16 for |x| <= 100, one of its ulps a visible error) */
   b->exact = true;   /* NIR's algebraic pass would split an inexact ffma */
   nir_def *turns = alu->op == nir_op_fcos
                       ? nir_ffma(b, x, nir_imm_float(b, 0.5 / M_PI), nir_imm_float(b, 0.25f))
                       : nir_fmul_imm(b, x, 0.5 / M_PI);
   b->exact = false;
   nir_def *s = nir_fsin_agx(b, nir_fmul_imm(b, nir_ffract(b, turns), 4.0));
   nir_def_replace(&alu->def, bits == 32 ? s : nir_f2fN(b, s, bits));
   return true;
}

/*
 * 16-bit selects: the hardware's 16-bit compare-selects take fp
 * comparisons only (fcmpsel16), so a 16-bit bcsel on any other condition
 * (gl_FrontFacing, a bool from elsewhere) selects the values widened to 32
 * bits and narrows the result, bit-exact for floats and integers alike;
 * b2f16 / b2i16 come from their 32-bit forms.
 */
static bool
fp_compare(nir_def *d)
{
   if (d->parent_instr->type != nir_instr_type_alu)
      return false;
   switch (nir_instr_as_alu(d->parent_instr)->op) {
   case nir_op_flt: case nir_op_fge: case nir_op_feq: case nir_op_fneu:
      return true;
   default:
      return false;
   }
}

static bool
widen_select16(nir_builder *b, nir_alu_instr *alu, void *data)
{
   b->cursor = nir_before_instr(&alu->instr);
   if ((alu->op == nir_op_b2f16 || alu->op == nir_op_b2i16) && alu->def.bit_size == 16) {
      nir_def *c = nir_ssa_for_alu_src(b, alu, 0);
      nir_def_replace(&alu->def, alu->op == nir_op_b2f16 ? nir_f2f16(b, nir_b2f32(b, c))
                                                         : nir_u2u16(b, nir_b2i32(b, c)));
      return true;
   }
   if (alu->op != nir_op_bcsel || alu->def.bit_size != 16 || fp_compare(alu->src[0].src.ssa))
      return false;
   nir_def *c = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *x = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 1));
   nir_def *y = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 2));
   nir_def_replace(&alu->def, nir_u2u16(b, nir_bcsel(b, c, x, y)));
   return true;
}

/* iabs as imax(x, -x) (nir_lower_idiv's signed division uses it; NIR's
 * own rule for lower_iabs is in the late algebraic pass) */
static bool
lower_iabs(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_iabs)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   nir_def_replace(&alu->def, nir_imax(b, x, nir_ineg(b, x)));
   return true;
}

static bool
lower_small_int_convert(nir_builder *b, nir_alu_instr *alu, void *data)
{
   unsigned n = alu->src[0].src.ssa->bit_size;
   bool sign = alu->op == nir_op_i2f32 || alu->op == nir_op_i2i32;

   if ((alu->op != nir_op_i2f32 && alu->op != nir_op_u2f32 && alu->op != nir_op_i2i32 &&
        alu->op != nir_op_u2u32) || (n != 8 && n != 16) || alu->def.bit_size != 32)
      return false;
   if (alu->op == nir_op_u2u32 && n == 16)
      return false; /* selected directly */
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_u2u32(b, nir_ssa_for_alu_src(b, alu, 0));
   if (n == 8)
      x = nir_iand_imm(b, x, 0xff);
   if (sign)
      x = nir_ishr_imm(b, nir_ishl_imm(b, x, 32 - n), 32 - n);
   if (alu->op == nir_op_i2f32)
      x = nir_i2f32(b, x);
   else if (alu->op == nir_op_u2f32)
      x = nir_u2f32(b, x);
   nir_def_replace(&alu->def, x);
   return true;
}

/*
 * Conversions between sizes the instruction selection takes only through
 * fp32 or 32-bit integers (dEQP-GLES2's integer and boolean shaders, at
 * mediump precision): fp16 to integers, integers to fp16, floats to 16-bit
 * integers; and b2b1 (a 32-bit boolean, from a bool uniform, to a 0/1
 * condition) as x != 0. Before lower_small_int_convert, which widens the
 * small integers these make.
 */
static bool
lower_mixed_convert(nir_builder *b, nir_alu_instr *alu, void *data)
{
   unsigned sb = alu->src[0].src.ssa->bit_size;
   bool sign;
   nir_def *x, *r;

   switch (alu->op) {
   case nir_op_f2i32:
   case nir_op_f2u32:
      if (sb != 16)
         return false;
      b->cursor = nir_before_instr(&alu->instr);
      x = nir_f2f32(b, nir_ssa_for_alu_src(b, alu, 0));
      r = alu->op == nir_op_f2i32 ? nir_f2i32(b, x) : nir_f2u32(b, x);
      break;
   case nir_op_i2f16:
   case nir_op_i2fmp:
   case nir_op_u2f16:
   case nir_op_u2fmp:
      sign = alu->op == nir_op_i2f16 || alu->op == nir_op_i2fmp;
      b->cursor = nir_before_instr(&alu->instr);
      x = nir_ssa_for_alu_src(b, alu, 0);
      if (sb != 32)
         x = sign ? nir_i2i32(b, x) : nir_u2u32(b, x);
      r = nir_f2f16(b, sign ? nir_i2f32(b, x) : nir_u2f32(b, x));
      break;
   case nir_op_f2i16:
   case nir_op_f2imp:
   case nir_op_f2u16:
   case nir_op_f2ump:
      sign = alu->op == nir_op_f2i16 || alu->op == nir_op_f2imp;
      b->cursor = nir_before_instr(&alu->instr);
      x = nir_ssa_for_alu_src(b, alu, 0);
      if (sb == 16)
         x = nir_f2f32(b, x);
      r = nir_i2i16(b, sign ? nir_f2i32(b, x) : nir_f2u32(b, x));
      break;
   case nir_op_fround_even: {
      /* |x| + 2^m - 2^m rounds to the nearest even integer in IEEE
       * arithmetic (m = 23, fp16: 10) below 2^m; larger values are
       * integers already. The sign put back keeps -0.3 at -0. Exact,
       * so NIR does not fold the two adds away */
      if (sb != 32 && sb != 16)
         return false;
      b->cursor = nir_before_instr(&alu->instr);
      x = nir_ssa_for_alu_src(b, alu, 0);
      const double m = sb == 16 ? 1024.0 : 8388608.0;
      const bool exact = b->exact;
      b->exact = true;
      nir_def *a = nir_fabs(b, x);
      nir_def *big = nir_imm_floatN_t(b, m, sb);
      nir_def *t = nir_fadd(b, nir_fadd(b, a, big), nir_imm_floatN_t(b, -m, sb));
      b->exact = exact;
      t = nir_bcsel(b, nir_flt(b, a, big), t, a);
      r = nir_bcsel(b, nir_flt(b, x, nir_imm_floatN_t(b, 0.0, sb)), nir_fneg(b, t), t);
      break;
   }
   case nir_op_b2b1:
      b->cursor = nir_before_instr(&alu->instr);
      x = nir_ssa_for_alu_src(b, alu, 0);
      if (sb != 32)
         x = nir_u2u32(b, x);
      r = nir_ine_imm(b, x, 0);
      break;
   default:
      return false;
   }
   nir_def_replace(&alu->def, r);
   return true;
}

/* OpenCL's global offset: not supported by this driver, always 0 */
static bool
lower_base_global_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_base_global_invocation_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components,
                                            intr->def.bit_size));
   return true;
}

/*
 * GLSL ES 3.00's packing builtins (st/mesa lowers them only with
 * ARB_shading_language_packing): unorm/snorm through the float scale and
 * round-to-even, halves through f2f16/f2f32, the 16- and 8-bit fields
 * with shifts and masks.
 */
static nir_def *
pack_fields(nir_builder *b, nir_def *v, unsigned bits)
{
   const unsigned n = v->num_components;
   const uint32_t m = (1u << bits) - 1;
   nir_def *r = nir_iand_imm(b, nir_channel(b, v, 0), m);
   for (unsigned i = 1; i < n; ++i) {
      nir_def *c = nir_channel(b, v, i);
      if (i < n - 1)
         c = nir_iand_imm(b, c, m);
      r = nir_ior(b, r, nir_ishl_imm(b, c, i * bits));
   }
   return r;
}

static nir_def *
unpack_fields(nir_builder *b, nir_def *u, unsigned n, unsigned bits, bool sign)
{
   nir_def *c[4];
   for (unsigned i = 0; i < n; ++i) {
      /* the field at the top, then shifted down (arithmetic for signed) */
      nir_def *t = i == n - 1 ? u : nir_ishl_imm(b, u, 32 - (i + 1) * bits);
      c[i] = sign ? nir_ishr_imm(b, t, 32 - bits) : nir_ushr_imm(b, t, 32 - bits);
   }
   return nir_vec(b, c, n);
}

static bool
lower_packing(nir_builder *b, nir_alu_instr *alu, void *data)
{
   nir_def *r;
   b->cursor = nir_before_instr(&alu->instr);
   switch (alu->op) {
   case nir_op_pack_unorm_2x16:
   case nir_op_pack_unorm_4x8: {
      const unsigned bits = alu->op == nir_op_pack_unorm_2x16 ? 16 : 8;
      nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
      v = nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, v), (1u << bits) - 1));
      r = pack_fields(b, nir_f2u32(b, v), bits);
      break;
   }
   case nir_op_pack_snorm_2x16:
   case nir_op_pack_snorm_4x8: {
      const unsigned bits = alu->op == nir_op_pack_snorm_2x16 ? 16 : 8;
      nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
      v = nir_fmin(b, nir_fmax(b, v, nir_imm_float(b, -1.0f)), nir_imm_float(b, 1.0f));
      v = nir_fround_even(b, nir_fmul_imm(b, v, (1u << (bits - 1)) - 1));
      r = pack_fields(b, nir_f2i32(b, v), bits);
      break;
   }
   case nir_op_unpack_unorm_2x16:
   case nir_op_unpack_unorm_4x8: {
      const unsigned bits = alu->op == nir_op_unpack_unorm_2x16 ? 16 : 8;
      nir_def *u = unpack_fields(b, nir_ssa_for_alu_src(b, alu, 0), 32 / bits, bits, false);
      r = nir_fdiv(b, nir_u2f32(b, u), nir_imm_float(b, (float)((1u << bits) - 1)));
      break;
   }
   case nir_op_unpack_snorm_2x16:
   case nir_op_unpack_snorm_4x8: {
      const unsigned bits = alu->op == nir_op_unpack_snorm_2x16 ? 16 : 8;
      nir_def *u = unpack_fields(b, nir_ssa_for_alu_src(b, alu, 0), 32 / bits, bits, true);
      r = nir_fdiv(b, nir_i2f32(b, u), nir_imm_float(b, (float)((1u << (bits - 1)) - 1)));
      r = nir_fmin(b, nir_fmax(b, r, nir_imm_float(b, -1.0f)), nir_imm_float(b, 1.0f));
      break;
   }
   case nir_op_pack_half_2x16: {
      nir_def *v = nir_ssa_for_alu_src(b, alu, 0);
      nir_def *h = nir_u2u32(b, nir_f2f16(b, v));
      r = nir_ior(b, nir_channel(b, h, 0), nir_ishl_imm(b, nir_channel(b, h, 1), 16));
      break;
   }
   case nir_op_unpack_half_2x16: {
      nir_def *u = unpack_fields(b, nir_ssa_for_alu_src(b, alu, 0), 2, 16, false);
      r = nir_f2f32(b, nir_u2u16(b, u));
      break;
   }
   default:
      return false;
   }
   nir_def_replace(&alu->def, r);
   return true;
}

/* From spirv_to_nir's OpenCL kernel to the scalar, explicit-address NIR the
 * instruction selection takes: kernel arguments are load_kernel_input (byte
 * offsets), global memory 64-bit addresses. */
void
xd_preprocess_nir(nir_shader *nir)
{
   xd_preprocess_nir_hook(nir, NULL, NULL);
}

void
xd_preprocess_nir_hook(nir_shader *nir, void (*after_io)(nir_shader *, void *), void *data)
{
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, nir, nir_lower_system_values);
   /* texture2DProj: the projector divided out in the shader (the selection
    * took no projector, and sampled the undivided coordinates) */
   NIR_PASS(_, nir, nir_lower_tex, &(nir_lower_tex_options){ .lower_txp = ~0u });
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_base_global_id,
            nir_metadata_control_flow, NULL);

   bool kernel = nir->info.stage == MESA_SHADER_KERNEL;
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
            (kernel ? nir_var_uniform : 0) | nir_var_function_temp | nir_var_shader_temp |
               nir_var_mem_shared | nir_var_mem_global,
            glsl_get_cl_type_size_align);
   if (kernel)
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_uniform,
               nir_address_format_32bit_offset_as_64bit);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);

   if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* push constants: load_push_constant (byte offsets, uniforms); outputs
       * written once at the end (vertex outputs, the fragment colour);
       * inputs and outputs as scalar load_input/store_output by location */
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
               nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir),
               true, false);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      nir_assign_io_var_locations(nir, nir_var_shader_in, &nir->num_inputs, nir->info.stage);
      nir_assign_io_var_locations(nir, nir_var_shader_out, &nir->num_outputs, nir->info.stage);
      NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
               xd_io_type_size, (nir_lower_io_options)0);
      if (after_io)
         after_io(nir, data);
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in | nir_var_shader_out, NULL,
               NULL);
      NIR_PASS(_, nir, nir_shader_instructions_pass, lower_tex_queries,
               nir_metadata_control_flow, NULL);
   }

   NIR_PASS(_, nir, nir_shader_alu_pass, lower_packing, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   optimize(nir);
   /* integer division and remainder: NIR's reciprocal method (frcp and
    * umul_high, which is imadd's 64-bit product) */
   NIR_PASS(_, nir, nir_lower_idiv, &(nir_lower_idiv_options){ 0 });
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_sincos, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_iabs, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, NULL, NULL);
   optimize(nir);
   /* after the last optimization, which would fold it back */
   NIR_PASS(_, nir, nir_shader_alu_pass, widen_select16, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_mixed_convert, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_small_int_convert, nir_metadata_control_flow, NULL);
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, fold_input_f2f16,
               nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   /* undefined values as 0: a phi of one (a vector written component by
    * component in a loop, dEQP's dynamic subscript writes) became a
    * register read before any write */
   NIR_PASS(_, nir, nir_lower_undef_to_zero);
   /* phis to registers (copied in and out by the instruction selection) */
   /* all of them: a vector phi of texture results (an if choosing between
    * two samples) became a vector register the selection does not take */
   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   /* scheduled in xd_compile_nir */
}

static bool
compile_scheduled(nir_shader *nir, struct xd_binary *out, FILE *debug)
{
   struct xd_shader s = {.debug = debug, .frag_z_in = out->frag_z, .frag_w_in = out->frag_w,
                         .rt_count = MIN2(out->rt_count, 8), .rt_nowait = out->rt_nowait,
                         .rt_per_sample = out->rt_per_sample};
   memcpy(s.rt_format, out->rt_format, sizeof(s.rt_format));
   memcpy(s.rt_offset, out->rt_offset, sizeof(s.rt_offset));
   memcpy(s.rt_comps, out->rt_comps, sizeof(s.rt_comps));
   memcpy(s.rt_int, out->rt_int, sizeof(s.rt_int));
   util_dynarray_init(&s.ins, NULL);
   bool ok = xd_select(nir, &s);

   if (ok) {
      xd_coalesce(&s);
      xd_insert_waits(&s);
      if (debug) {
         fprintf(debug, "-- selected\n");
         xd_print(&s, debug);
      }
      ok = xd_allocate(&s);
   }
   if (ok && debug) {
      fprintf(debug, "-- allocated (%u halves)\n", s.max_half);
      xd_print(&s, debug);
   }

   struct util_dynarray code;
   util_dynarray_init(&code, NULL);
   if (ok)
      ok = xd_pack(&s, &code);

   if (ok) {
      out->size = code.size;
      out->code = malloc(code.size);
      memcpy(out->code, code.data, code.size);
      out->nr_halves = s.max_half;
      out->scratch_bytes = 2 * s.scratch_halves;
   }

   util_dynarray_fini(&code);
   util_dynarray_fini(&s.ins);
   free(s.ssa_bits);
   free(s.ssa_reg);
   return ok;
}

/* the instructions of a block numbered in order */
static void
number_block(nir_block *block)
{
   unsigned i = 0;

   nir_foreach_instr(instr, block)
      instr->index = i++;
}

/*
 * Loads marked free to reorder (ACCESS_CAN_REORDER: memory nothing writes
 * meanwhile) moved down to their first use in the block. nir_schedule keeps
 * every load_global and store_global in program order, so a vertex shader
 * that pulls its attributes at the top and stores transform feedback at
 * the bottom held every attribute live until the first store (two mat4
 * captured: 72 halves, spilled); in use order the loads and stores
 * interleave.
 */
static void
sink_reorderable_loads(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         number_block(block);
         nir_foreach_instr_reverse_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
            if ((load->intrinsic != nir_intrinsic_load_global &&
                 load->intrinsic != nir_intrinsic_load_global_constant) ||
                !(nir_intrinsic_access(load) & ACCESS_CAN_REORDER))
               continue;
            nir_instr *first = NULL;
            bool local = true;
            nir_foreach_use_including_if(src, &load->def) {
               nir_instr *use = nir_src_is_if(src) ? NULL : nir_src_parent_instr(src);
               if (!use || use->block != block || use->type == nir_instr_type_phi) {
                  local = false;
                  break;
               }
               if (!first || use->index < first->index)
                  first = use;
            }
            if (!local || !first || nir_instr_next(instr) == first)
               continue;
            nir_instr_move(nir_before_instr(first), instr);
            number_block(block);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
}

bool
xd_compile_nir(nir_shader *nir, struct xd_binary *out, FILE *debug)
{
   const struct xd_binary in = *out;

   sink_reorderable_loads(nir);
   nir_shader *plain = nir_shader_clone(NULL, nir);

   /* schedule within blocks to keep register pressure down (loads close to
    * their uses), as Apple's code is: fewer registers and spills (a
    * threshold of 24 measured best on the register-heavy tests). After
    * leaving SSA, as nir_schedule requires. */
   const nir_schedule_options sched = {.threshold = 24};
   NIR_PASS(_, nir, nir_schedule, &sched);
   bool ok = compile_scheduled(nir, out, debug);

   /* It spills: try the program's own order. The schedule can strand
    * values: Skia's perlin noise computed all 32 sample coordinates, then
    * sampled 32 times, then used the results (250 halves live), where the
    * source samples and uses each result in turn. */
   /* The same when allocation failed outright (values it cannot spill:
    * dEQP's 8-unit texture.units shader had its 30 uniform loads hoisted
    * to the top by the schedule, 240 halves live at once). */
   if (!ok || out->scratch_bytes) {
      struct xd_binary again = in;

      again.code = NULL;
      if (debug)
         fprintf(debug, "-- it %s: the unscheduled order\n", ok ? "spills" : "does not fit");
      if (compile_scheduled(plain, &again, debug) &&
          (!ok || again.scratch_bytes < out->scratch_bytes)) {
         if (ok)
            free(out->code);
         *out = again;
         ok = true;
      } else {
         free(again.code);
      }
   }
   ralloc_free(plain);
   return ok;
}

/*
 * A background (clear or load) program for a render pass's attachments
 * (bin's rt_*, the driver's xd_rt.c): attachment i stores its clear value,
 * uniforms 4i..4i+3 (floats, or integers for integer formats), or with
 * load_mask bit i the target's pixel, texture i read at the pixel clamped
 * to uniforms 4i, 4i+1 (the last column and row: tiles reach past the
 * image). Sets bin's inputs for it (no pixel waits, no z or w).
 */
nir_shader *
xd_background_nir(struct xd_binary *bin, unsigned load_mask)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &xd_nir_options,
                                                  "xd_background");
   nir_def *px = NULL;

   bin->frag_z = bin->frag_w = -1;
   bin->rt_nowait = true;
   for (unsigned i = 0; i < bin->rt_count && i < 8; ++i) {
      if (!bin->rt_comps[i])
         continue;
      const unsigned in = bin->rt_int[i];
      const struct glsl_type *type = in == 1 ? glsl_uvec4_type()
                                     : in == 2 ? glsl_ivec4_type() : glsl_vec4_type();
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, type, "colour");
      out->data.location = FRAG_RESULT_DATA0 + i;
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
      nir_def *v;
      if (!(load_mask >> i & 1)) {
         v = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0), .base = 16 * i, .range = 16);
      } else {
         if (!px)
            px = nir_f2u32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
         nir_def *last = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 0), .base = 16 * i,
                                                .range = 8);
         v = nir_txf(&b, nir_umin(&b, px, last), .texture_index = i, .sampler_index = i,
                     .dim = GLSL_SAMPLER_DIM_2D,
                     .dest_type = in == 1 ? nir_type_uint32 : in == 2 ? nir_type_int32
                                                                      : nir_type_float32);
      }
      nir_store_var(&b, out, v, 0xf);
   }
   return b.shader;
}
