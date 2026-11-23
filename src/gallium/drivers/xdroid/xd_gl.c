/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * OpenGL's shaders (st/mesa's NIR) in the form x-droid's compiler takes,
 * the one its Vulkan-style test shaders have:
 *
 * - uniforms: st/mesa packs them (caps.packed_uniforms) and uploads them as
 *   constant buffer 0; load_uniform (32-bit slots) becomes
 *   load_push_constant (bytes), so they land in uniform registers as push
 *   constants do, after the vertex attributes' block in a vertex shader;
 * - vertex attributes: the A11's vertex shaders pull their vertices (as
 *   iOS's do): attribute i's buffer address (u64) and stride (u32) sit in
 *   the push constants at 16 * i, and each load_input becomes global loads
 *   at address + vertex_id * stride; 32-bit float formats so far, missing
 *   components (0, 0, 0, 1) as GL defines them. The shader then depends on
 *   the formats' component counts: one compiled variant per layout;
 * - inputs and outputs: st/mesa hands them lowered (nir_io_has_intrinsics);
 *   the rest are turned back into variables (nir_unlower_io_to_vars), which
 *   is what x-droid's compiler's preprocessing starts from.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "xd_gl.h"

struct uniform_lower {
   unsigned base_bytes;
};

static bool
lower_uniform(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct uniform_lower *ul = data;

   if (intr->intrinsic != nir_intrinsic_load_uniform)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   /* packed storage: base and offset count 32-bit slots */
   nir_def *off = nir_imul_imm(b, intr->src[0].ssa, 4);
   nir_def *v = nir_load_push_constant(b, intr->def.num_components, intr->def.bit_size, off,
                                       .base = ul->base_bytes + 4 * nir_intrinsic_base(intr),
                                       .range = 4 * MAX2(nir_intrinsic_range(intr), 1));
   nir_def_replace(&intr->def, v);
   return true;
}

static bool
lower_vertex_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct xd_vertex_layout *vl = data;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   unsigned a = nir_intrinsic_base(intr), comp = nir_intrinsic_component(intr);
   unsigned have = a < vl->count ? vl->comps[a] : 0;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0), .base = 16 * a, .range = 8);
   nir_def *stride = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 16 * a + 8,
                                            .range = 4);
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, nir_imul(b, nir_load_vertex_id(b), stride)));
   nir_def *c[4];

   assert(intr->def.bit_size == 32 && nir_src_as_uint(intr->src[0]) == 0);
   for (unsigned i = 0; i < intr->def.num_components; ++i) {
      unsigned k = comp + i;

      if (k < have)
         c[i] = nir_load_global(b, nir_iadd_imm(b, addr, 4 * k), 4, 1, 32);
      else
         c[i] = nir_imm_float(b, k == 3 ? 1.0f : 0.0f);
   }
   nir_def_replace(&intr->def, nir_vec(b, c, intr->def.num_components));
   return true;
}

/* outputs the driver has no slot for yet: point size, clip vertex, layer... */
static bool
drop_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT || loc == VARYING_SLOT_POS ||
       loc >= VARYING_SLOT_VAR0)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
io_deref(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref && intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   if (nir_deref_mode_is_one_of(nir_src_as_deref(intr->src[0]),
                                nir_var_shader_in | nir_var_shader_out))
      *(bool *)data = true;
   return false;
}

static int
vec4_slots(const struct glsl_type *type, bool bindless)
{
   return glsl_count_vec4_slots(type, false, bindless);
}

/*
 * Everything as lowered IO intrinsics: some of st/mesa's internal shaders
 * (the fixed-function vertex shader) still reach their inputs and outputs
 * through variables
 */
void
xd_gl_normalize(nir_shader *nir)
{
   bool derefs = false;

   nir_shader_intrinsics_pass(nir, io_deref, nir_metadata_all, &derefs);
   if (getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "trace"))
      fprintf(stderr, "xdroid: %s (%s): IO through variables: %s, io_lowered %d\n",
              nir->info.name ? nir->info.name : "?",
              nir->info.stage == MESA_SHADER_VERTEX ? "vertex" : "fragment",
              derefs ? "yes" : "no", nir->info.io_lowered);
   if (!derefs)
      return;
   nir_assign_io_var_locations(nir, nir_var_shader_in, &nir->num_inputs, nir->info.stage);
   nir_assign_io_var_locations(nir, nir_var_shader_out, &nir->num_outputs, nir->info.stage);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, vec4_slots,
            (nir_lower_io_options)0);
}

unsigned
xd_gl_vertex_inputs(const nir_shader *nir)
{
   unsigned n = 0;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_input)
               n = MAX2(n, nir_intrinsic_base(nir_instr_as_intrinsic(instr)) + 1);
         }
      }
   }
   return n;
}

bool
xd_gl_layout_supported(enum pipe_format f, unsigned *comps)
{
   const struct util_format_description *d = util_format_description(f);

   if (!d || !util_format_is_float(f) || d->block.bits != 32 * d->nr_channels)
      return false;
   *comps = d->nr_channels;
   return true;
}

void
xd_gl_prepare(nir_shader *nir, const struct xd_vertex_layout *vl)
{
   struct uniform_lower ul = { 0 };

   xd_gl_normalize(nir);
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      ul.base_bytes = 16 * xd_gl_vertex_inputs(nir);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_vertex_input, nir_metadata_control_flow,
               (void *)vl);
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_uniform, nir_metadata_control_flow, &ul);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, drop_output, nir_metadata_control_flow, NULL);
   /* nir_lower_io leaves the variables' deref_var instructions behind, dead */
   NIR_PASS(_, nir, nir_opt_dce);
   /* some of st/mesa's shaders keep their IO variables next to the lowered
    * intrinsics; the intrinsics are complete, the variables are made anew */
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_shader_out)
      exec_node_remove(&var->node);
   if (getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "prep"))
      nir_print_shader(nir, stderr);
   NIR_PASS(_, nir, nir_unlower_io_to_vars, false);
   nir->info.io_lowered = false;
}
