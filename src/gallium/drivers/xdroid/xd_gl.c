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
 *   iOS's do). Push constants: a draw block (the index buffer's address,
 *   the first vertex or index, the base vertex), then attribute i's buffer
 *   address (u64) and stride (u32) at 16 + 16 * i. The vertex is vertex_id
 *   plus the first vertex, or for an indexed draw the index the shader
 *   reads from the index buffer plus the base vertex (no vertex reuse yet);
 *   each channel is loaded at its size and converted (floats 16/32,
 *   integers 8/16/32 normalized, scaled or pure, any channel order),
 *   missing components (0, 0, 0, 1) as GL defines them. The shader then
 *   depends on the formats and the index size: one variant per layout;
 * - inputs and outputs: st/mesa hands them lowered (nir_io_has_intrinsics);
 *   the rest are turned back into variables (nir_unlower_io_to_vars), which
 *   is what x-droid's compiler's preprocessing starts from.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "compiler/nir/nir_lower_blend.h"
#include "compiler/nir/nir_xfb_info.h"
#include "util/format/u_format.h"
#include "util/format_srgb.h"
#include "util/log.h"
#include "util/rounding.h"
#include "util/u_math.h"
#include "xd_gl.h"

struct uniform_lower {
   struct xd_uniform_layout l;
   unsigned size;     /* the uniforms' bytes */
   bool hw_inst;      /* gl_InstanceID: the hardware's index plus the pushed first instance */
};

/* the bytes a uniform load reaches (packed storage: base and offset count
 * 32-bit slots), and whether its offset is known */
static unsigned
uniform_end(nir_intrinsic_instr *intr, bool *direct)
{
   *direct = nir_src_is_const(intr->src[0]);
   if (*direct)
      return 4 * (nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0])) +
             intr->def.num_components * intr->def.bit_size / 8;
   return 4 * (nir_intrinsic_base(intr) + MAX2(nir_intrinsic_range(intr), 1));
}

/*
 * A load of memory no draw writes while it runs (vertex and index buffers,
 * the uniforms' copy: GL forbids capturing into a buffer the draw reads):
 * free to move past stores, so the compiler can take it to its use
 * (xd_compile.c) instead of keeping every load ahead of transform
 * feedback's stores.
 */
static nir_def *
read_only(nir_def *load)
{
   nir_intrinsic_set_access(nir_def_as_intrinsic(load), ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
   return load;
}

static bool
scan_uniform(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct uniform_lower *ul = data;
   bool direct;

   if (intr->intrinsic == nir_intrinsic_load_front_face)
      ul->l.face = 1;   /* marked */
   if (intr->intrinsic == nir_intrinsic_load_ubo)
      ul->l.ubo_ptr = 1;   /* marked */
   if (intr->intrinsic == nir_intrinsic_load_instance_id)
      ul->l.inst = 1;      /* marked */
   if (intr->intrinsic != nir_intrinsic_load_uniform)
      return false;
   ul->size = MAX2(ul->size, uniform_end(intr, &direct));
   if (!direct)
      ul->l.mem_ptr = 1;   /* marked: an indexed array */
   return false;
}

/*
 * The uniforms' place: push constants after the shader's own block
 * (the vertex shader's draw block and attributes), in the 512 bytes of
 * uniform registers. Uniforms past those and dynamically indexed arrays
 * come from a copy in memory, its address pushed first (mem_ptr), the
 * uniforms after it. The same for every variant of a shader.
 */
/* the texture unit a texture instruction reads */
static int
tex_unit(const nir_tex_instr *tex)
{
   int ti = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (ti >= 0) {
      nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(tex->src[ti].src));
      return var ? (int)var->data.binding : -1;
   }
   return (int)tex->texture_index;
}

/* the texture units whose size the shader asks for: 1 + the highest */
static unsigned
tex_query_units(nir_shader *nir)
{
   unsigned n = 0;
   nir_foreach_function_impl(impl, nir)
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels) {
               int u = tex_unit(tex);
               if (u >= 0)
                  n = MAX2(n, (unsigned)u + 1);
            }
         }
   return n;
}

/* textureSize and textureQueryLevels: from the block the draw fills
 * (xd_uniform_layout's texq: the view's sizes at its base level) */
static bool
lower_tex_query(nir_builder *b, nir_instr *instr, void *data)
{
   const struct xd_uniform_layout *l = data;

   if (instr->type != nir_instr_type_tex || l->texq < 0)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->op != nir_texop_txs && tex->op != nir_texop_query_levels)
      return false;
   int u = tex_unit(tex);
   if (u < 0 || (unsigned)u >= l->ntexq)
      return false;
   const unsigned base = l->texq + 16 * u;
   b->cursor = nir_before_instr(instr);
   nir_def *res;
   if (tex->op == nir_texop_query_levels) {
      res = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = base + 12, .range = 4);
   } else {
      int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod = li >= 0 ? tex->src[li].src.ssa : nir_imm_int(b, 0);
      nir_def *c[4];
      const unsigned n = tex->def.num_components;
      for (unsigned i = 0; i < n; ++i) {
         c[i] = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = base + 4 * i,
                                       .range = 4);
         if (!(tex->is_array && i == n - 1))   /* layers do not shrink */
            c[i] = nir_umax(b, nir_ushr(b, c[i], lod), nir_imm_int(b, 1));
      }
      res = nir_vec(b, c, n);
   }
   nir_def_replace(&tex->def, res);
   return true;
}

struct xd_uniform_layout
xd_gl_uniform_layout(nir_shader *nir)
{
   struct uniform_lower ul = { .l = { .mem_ptr = -1 } };

   ul.l.base = nir->info.stage == MESA_SHADER_VERTEX ? 16 + 16 * xd_gl_vertex_inputs(nir) : 0;
   ul.l.mem_ptr = 0;
   ul.l.face = 0;
   ul.l.ubo_ptr = 0;
   ul.l.inst = 0;
   nir_shader_intrinsics_pass(nir, scan_uniform, nir_metadata_all, &ul);
   /* transform feedback: its block (outputs it captures) */
   if (xd_gl_xfb_strides(nir, NULL)) {
      ul.l.xfb = ul.l.base;
      ul.l.base += XD_XFB_BLOCK;
   } else {
      ul.l.xfb = -1;
   }
   /* texture sizes (textureSize), 16 bytes per unit */
   ul.l.ntexq = tex_query_units(nir);
   if (ul.l.ntexq) {
      ul.l.texq = ul.l.base;
      ul.l.base += 16 * ul.l.ntexq;
   } else {
      ul.l.texq = -1;
   }
   /* gl_InstanceID: a word (the draw's instance, or its first instance
    * with the hardware's index added, xd_draw.c); per-instance attributes
    * read it too */
   if (nir->info.stage == MESA_SHADER_VERTEX && xd_gl_vertex_inputs(nir))
      ul.l.inst = 1;
   if (ul.l.inst) {
      ul.l.inst = ul.l.base;
      ul.l.base += 16;
   } else {
      ul.l.inst = -1;
   }
   /* gl_FrontFacing: a word first */
   if (ul.l.face) {
      ul.l.face = ul.l.base;
      ul.l.base += 16;
   } else {
      ul.l.face = -1;
   }
   /* uniform buffers: their table's address */
   if (ul.l.ubo_ptr) {
      ul.l.ubo_ptr = ul.l.base;
      ul.l.base += 16;
   } else {
      ul.l.ubo_ptr = -1;
   }
   if (!ul.l.mem_ptr && ul.l.base + ul.size <= XD_PUSH_MAX) {
      ul.l.mem_ptr = -1;
   } else {
      ul.l.mem_ptr = ul.l.base;
      ul.l.base += 16;
   }
   return ul.l;
}

static bool
lower_uniform(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct uniform_lower *ul = data;
   bool direct;

   /* gl_FrontFacing: the compiler's (sr62 clear), swapped or forced by the
    * draw's front-face word */
   if (intr->intrinsic == nir_intrinsic_load_front_face && ul->l.face >= 0) {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *w = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = ul->l.face,
                                          .range = 4);
      /* (front ^ swap) | always, as 0/1 integers */
      nir_def *x = nir_ixor(b, nir_b2i32(b, &intr->def), nir_iand_imm(b, w, XD_FACE_SWAP));
      nir_def *f = nir_ine_imm(b, nir_ior(b, x, nir_ushr_imm(b, w, 1)), 0);
      nir_def_rewrite_uses_after(&intr->def, f);
      return true;
   }
   /* gl_InstanceID: the hardware's instance index (r6, counting from 0
    * in each draw command) plus the draw's first instance (an instanced
    * draw split over passes); without hw_inst the draw's own (each
    * instance a draw of its own) */
   if (intr->intrinsic == nir_intrinsic_load_instance_id && ul->l.inst >= 0) {
      if (ul->hw_inst) {
         b->cursor = nir_after_instr(&intr->instr);
         nir_def *first = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = ul->l.inst,
                                                 .range = 4);
         nir_def *id = nir_iadd(b, &intr->def, first);
         nir_def_rewrite_uses_after(&intr->def, id);
         return true;
      }
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
                                                         .base = ul->l.inst, .range = 4));
      return true;
   }
   /* a uniform buffer: its address and size from the table, the offset
    * kept inside the buffer; an unbound or too small buffer (size 0)
    * reads the table itself, so the GPU never faults */
   if (intr->intrinsic == nir_intrinsic_load_ubo && ul->l.ubo_ptr >= 0) {
      b->cursor = nir_before_instr(&intr->instr);
      const unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;
      nir_def *tbl = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0), .base = ul->l.ubo_ptr,
                                            .range = 8);
      /* block i is constant buffer 1 + i (st/mesa: cb0 holds the uniforms) */
      nir_def *idx = nir_umin(b, nir_iadd_imm(b, intr->src[0].ssa, 1),
                              nir_imm_int(b, XD_MAX_UBOS - 1));
      nir_def *e = nir_iadd(b, tbl, nir_u2u64(b, nir_imul_imm(b, idx, XD_UBO_ENTRY)));
      /* the address as two words (the compiler loads 32 bits at most);
       * read-only memory: constant loads, which NIR may merge and move
       * (plain global loads kept every block access's table reads apart:
       * 123 loads ran a vertex shader out of registers) */
      nir_def *w = nir_load_global_constant(b, e, 8, 2, 32);
      nir_def *va = nir_pack_64_2x32_split(b, nir_channel(b, w, 0), nir_channel(b, w, 1));
      nir_def *size = nir_load_global_constant(b, nir_iadd_imm(b, e, 8), 4, 1, 32);
      nir_def *ok = nir_uge_imm(b, size, bytes);
      nir_def *last = nir_bcsel(b, ok, nir_iadd_imm(b, size, -(int)bytes), nir_imm_int(b, 0));
      nir_def *at = nir_umin(b, intr->src[1].ssa, last);
      /* the 64-bit base per buffer (shared by its loads), the offset 32-bit
       * (spillable) and added at each load: per-load 64-bit addresses
       * cannot be spilled and filled the registers */
      nir_def *base = nir_bcsel(b, ok, va, tbl);
      /* one load per component: scalars the register allocator can spill
       * (it spills values up to 64 bits read whole; dEQP's struct block
       * arrays kept 32 vec3 loads live and ran out of registers), and
       * components nothing reads are not loaded */
      nir_def *c[NIR_MAX_VEC_COMPONENTS];
      const unsigned cb = intr->def.bit_size / 8;
      for (unsigned i = 0; i < intr->def.num_components; ++i)
         c[i] = nir_load_global_constant(b, nir_iadd(b, base, nir_u2u64(b, nir_iadd_imm(b, at, i * cb))),
                                         MIN2(cb, 4), 1, intr->def.bit_size);
      nir_def_replace(&intr->def, nir_vec(b, c, intr->def.num_components));
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_load_uniform)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *off = nir_imul_imm(b, intr->src[0].ssa, 4);
   nir_def *v;
   const unsigned end = uniform_end(intr, &direct);
   if (direct && ul->l.base + end <= XD_PUSH_MAX) {
      v = nir_load_push_constant(b, intr->def.num_components, intr->def.bit_size, off,
                                 .base = ul->l.base + 4 * nir_intrinsic_base(intr),
                                 .range = 4 * MAX2(nir_intrinsic_range(intr), 1));
   } else {
      /* from memory: the offset kept inside the uniforms (GL leaves an
       * index past the array undefined, the GPU must not fault) */
      const unsigned bytes = intr->def.num_components * intr->def.bit_size / 8;
      nir_def *ptr = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0), .base = ul->l.mem_ptr,
                                            .range = 8);
      nir_def *at = nir_iadd_imm(b, off, 4 * nir_intrinsic_base(intr));
      at = nir_umin(b, at, nir_imm_int(b, ul->size > bytes ? ul->size - bytes : 0));
      v = read_only(nir_load_global(b, nir_iadd(b, ptr, nir_u2u64(b, at)), 4,
                                    intr->def.num_components, intr->def.bit_size));
   }
   nir_def_replace(&intr->def, v);
   return true;
}

/* one channel of a vertex attribute, converted to 32 bits as the format says */
static nir_def *
load_channel(nir_builder *b, nir_def *addr, const struct util_format_channel_description *ch,
             bool unaligned)
{
   nir_def *raw;

   /* a channel packed with others in a 32-bit word (GL's 2_10_10_10
    * formats): the word, then the channel's bits, sign-extended for the
    * signed formats; then converted as a channel of its own */
   if (ch->shift % 8 || (ch->size != 8 && ch->size != 16 && ch->size != 32)) {
      struct util_format_channel_description w32 = {
         .type = UTIL_FORMAT_TYPE_UNSIGNED, .size = 32, .pure_integer = true,
      };
      nir_def *w = load_channel(b, addr, &w32, unaligned);
      /* (shifts rather than bitfield_extract, which the compiler lacks) */
      nir_def *v = ch->type == UTIL_FORMAT_TYPE_SIGNED
                      ? nir_ishr_imm(b, nir_ishl_imm(b, w, 32 - ch->shift - ch->size),
                                     32 - ch->size)
                      : nir_iand_imm(b, nir_ushr_imm(b, w, ch->shift),
                                     (1ull << ch->size) - 1);
      const double max = ch->type == UTIL_FORMAT_TYPE_SIGNED
                            ? (double)((1ull << (ch->size - 1)) - 1)
                            : (double)((1ull << ch->size) - 1);
      if (ch->pure_integer)
         return v;
      nir_def *f = ch->type == UTIL_FORMAT_TYPE_SIGNED ? nir_i2f32(b, v) : nir_u2f32(b, v);
      if (!ch->normalized)
         return f;
      f = nir_fmul_imm(b, f, 1.0 / max);
      /* ES 3.0's signed rule: max(c / (2^(b-1) - 1), -1) */
      return ch->type == UTIL_FORMAT_TYPE_SIGNED ? nir_fmax(b, f, nir_imm_float(b, -1.0f)) : f;
   }

   if (unaligned && ch->size > 8) {
      /* GLES allows any stride and offset; the GPU's wider loads need
       * alignment (dEQP's 17-byte strides read garbage): bytes, put
       * together */
      nir_def *v = NULL;
      for (unsigned i = 0; i < ch->size / 8; ++i) {
         nir_def *byte = nir_u2u32(b, read_only(nir_load_global(
                                         b, nir_iadd_imm(b, addr, ch->shift / 8 + i), 1, 1, 8)));
         byte = i ? nir_ishl_imm(b, byte, 8 * i) : byte;
         v = v ? nir_ior(b, v, byte) : byte;
      }
      raw = ch->size == 32 ? v : nir_u2u16(b, v);
   } else {
      raw = read_only(nir_load_global(b, nir_iadd_imm(b, addr, ch->shift / 8), ch->size / 8, 1,
                                      ch->size));
   }

   switch (ch->type) {
   case UTIL_FORMAT_TYPE_FLOAT:
      return ch->size == 32 ? raw : nir_f2f32(b, raw);
   case UTIL_FORMAT_TYPE_UNSIGNED: {
      nir_def *v = nir_u2u32(b, raw);
      if (ch->normalized)
         return nir_fmul_imm(b, nir_u2f32(b, v), 1.0 / (double)((1ull << ch->size) - 1));
      return ch->pure_integer ? v : nir_u2f32(b, v);
   }
   case UTIL_FORMAT_TYPE_SIGNED: {
      nir_def *v = nir_i2i32(b, raw);
      if (ch->normalized)
         return nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, v),
                                         1.0 / (double)((1ull << (ch->size - 1)) - 1)),
                         nir_imm_float(b, -1.0f));
      return ch->pure_integer ? v : nir_i2f32(b, v);
   }
   default:
      UNREACHABLE("vertex format checked by xd_gl_vertex_format_supported");
   }
}

/*
 * The vertex this invocation stands for: vertex_id from the first vertex
 * (push constants +8), or the index read from the index buffer (+0) at
 * vertex_id from the first index, plus the base vertex (+12).
 */
static nir_def *
pulled_vertex(nir_builder *b, unsigned index_size)
{
   nir_def *n = nir_iadd(b, nir_load_vertex_id(b),
                         nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 8, .range = 4));

   if (!index_size)
      return n;
   nir_def *ib = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0), .base = 0, .range = 8);
   nir_def *idx = read_only(nir_load_global(b, nir_iadd(b, ib, nir_u2u64(b, nir_imul_imm(b, n, index_size))),
                                            index_size, 1, 8 * index_size));
   return nir_iadd(b, nir_u2u32(b, idx),
                   nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 12, .range = 4));
}

static bool
lower_vertex_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct xd_vertex_layout *vl = data;

   /* gl_VertexID: the vertex's index (the index buffer's value, or the
    * first vertex + the invocation), not the hardware's invocation index
    * (the load_vertex_id pulled_vertex adds comes before, unvisited) */
   if (intr->intrinsic == nir_intrinsic_load_vertex_id) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, pulled_vertex(b, vl->index_size));
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   unsigned a = nir_intrinsic_base(intr), comp = nir_intrinsic_component(intr);
   enum pipe_format f = a < vl->count ? vl->format[a] : PIPE_FORMAT_NONE;
   const struct util_format_description *d = util_format_description(f);
   bool integer = f != PIPE_FORMAT_NONE && util_format_is_pure_integer(f);
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0), .base = 16 + 16 * a,
                                          .range = 8);
   nir_def *stride = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0), .base = 16 + 16 * a + 8,
                                            .range = 4);
   /* a per-instance attribute: the row the draw sets (instance / divisor);
    * with the hardware's instances the first instance's row plus
    * gl_InstanceID / divisor (lower_uniform adds the draw's first
    * instance to the index) */
   nir_def *row = vl->per_instance >> a & 1
                     ? nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
                                              .base = 16 + 16 * a + 12, .range = 4)
                     : pulled_vertex(b, vl->index_size);
   if ((vl->per_instance >> a & 1) && vl->hw_inst)
      row = nir_iadd(b, row, nir_udiv_imm(b, nir_load_instance_id(b), MAX2(vl->divisor[a], 1)));
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, nir_imul(b, row, stride)));
   nir_def *c[4];

   assert(intr->def.bit_size == 32 && nir_src_as_uint(intr->src[0]) == 0);
   for (unsigned i = 0; i < intr->def.num_components; ++i) {
      unsigned k = comp + i, sw = d ? d->swizzle[k] : PIPE_SWIZZLE_0;

      if (sw <= PIPE_SWIZZLE_W)
         c[i] = load_channel(b, addr, &d->channel[sw], vl->unaligned >> a & 1);
      else if (sw == PIPE_SWIZZLE_1 || (!d && k == 3))
         c[i] = integer ? nir_imm_int(b, 1) : nir_imm_float(b, 1.0f);
      else
         c[i] = nir_imm_int(b, 0);
   }
   nir_def_replace(&intr->def, nir_vec(b, c, intr->def.num_components));
   return true;
}

/*
 * The buffers a vertex shader captures into and their strides in bytes
 * (st/mesa's xfb info: the strides, and on each store_output the buffer
 * and dword offset of the components it captures). Returns a mask of the
 * buffers.
 */
unsigned
xd_gl_xfb_strides(const nir_shader *nir, unsigned stride[XD_XFB_BUFFERS])
{
   unsigned mask = 0;

   if (nir->info.stage != MESA_SHADER_VERTEX || !nir->xfb_info || !nir->xfb_info->output_count)
      return 0;
   for (unsigned b = 0; b < XD_XFB_BUFFERS; ++b) {
      if (stride)
         stride[b] = 4 * nir->info.xfb_stride[b];
      if ((nir->xfb_info->buffers_written >> b & 1) && nir->info.xfb_stride[b])
         mask |= 1u << b;
   }
   return mask;
}

/*
 * A captured output: its components also stored to their buffer at the
 * vertex's place (the block's address + vertex_id * stride + offset),
 * for vertices of the primitives that fit (vertex_id < the block's count);
 * the others store to the spare buffer (XD_XFB_SPARE).
 */
static bool
lower_xfb(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct xd_uniform_layout *l = data;

   if (intr->intrinsic != nir_intrinsic_store_output || l->xfb < 0 ||
       !nir_intrinsic_has_io_xfb(intr))
      return false;
   nir_io_xfb x[2] = { nir_intrinsic_io_xfb(intr), nir_intrinsic_io_xfb2(intr) };
   const unsigned comp = nir_intrinsic_component(intr), wrmask = nir_intrinsic_write_mask(intr);
   nir_def *v = intr->src[0].ssa;
   bool any = false;

   for (unsigned a = 0; a < 4; ++a)
      any |= x[a / 2].out[a % 2].num_components != 0;
   if (!any)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   /* 16-bit outputs (mediump) are captured as 32-bit values */
   if (v->bit_size == 16) {
      const nir_alu_type t = nir_alu_type_get_base_type(nir_intrinsic_src_type(intr));
      v = t == nir_type_float ? nir_f2f32(b, v) : t == nir_type_int ? nir_i2i32(b, v)
                                                                    : nir_u2u32(b, v);
   }
   nir_def *vid = nir_load_vertex_id(b);
   nir_def *limit = nir_load_push_constant(b, 1, 32, nir_imm_int(b, 0),
                                           .base = l->xfb + XD_XFB_LIMIT, .range = 4);
   nir_def *capture = nir_ult(b, vid, limit);
   nir_def *spare = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0),
                                           .base = l->xfb + XD_XFB_SPARE, .range = 8);
   for (unsigned a = 0; a < 4; ++a) {
      const unsigned n = x[a / 2].out[a % 2].num_components;
      const unsigned buf = x[a / 2].out[a % 2].buffer, off = x[a / 2].out[a % 2].offset;
      if (!n || buf >= XD_XFB_BUFFERS)
         continue;
      nir_def *base = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0),
                                             .base = l->xfb + 8 * buf, .range = 8);
      nir_def *stride = nir_imm_int(b, 4 * b->shader->info.xfb_stride[buf]);
      nir_def *addr = nir_iadd_imm(b, nir_bcsel(b, capture,
                                                nir_iadd(b, base, nir_u2u64(b, nir_imul(b, vid, stride))),
                                                spare),
                                   4 * off);
      /* component a + k of the slot is the stored value's a + k - comp */
      for (unsigned k = 0; k < n; ++k) {
         const unsigned c = a + k - comp;
         if (a + k < comp || c >= v->num_components || !(wrmask >> c & 1))
            continue;
         nir_store_global(b, nir_iadd_imm(b, addr, 4 * k), 4, nir_channel(b, v, c), 0x1);
      }
   }
   return true;
}

/* outputs the driver has no slot for yet: point size, clip vertex, layer... */
struct drop_output_state {
   bool point_size[2];   /* a point draw: keep the size; set when kept */
   uint64_t fs_locs;     /* the varyings the fragment shader reads */
};

static bool
drop_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct drop_output_state *st = data;
   bool *point_size = st->point_size;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT || loc == VARYING_SLOT_POS)
      return false;
   /* written for transform feedback only (lower_xfb has stored it), not a
    * varying: dropped, or the fragment shader's varyings would not match */
   if (nir_intrinsic_io_semantics(intr).no_varying) {
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (loc >= VARYING_SLOT_VAR0) {
      /* a varying the fragment shader does not read (GLSL allows it; dEQP's
       * gl_FragData[int(v_index)] with one draw buffer leaves v_index unread):
       * dropped, so both sides' lists match */
      if (loc - VARYING_SLOT_VAR0 >= 64 || (st->fs_locs >> (loc - VARYING_SLOT_VAR0) & 1))
         return false;
      nir_instr_remove(&intr->instr);
      return true;
   }
   /* gl_PointSize, clamped to the sizes the screen advertises (as Mesa's
    * PowerVR driver: 1 to 511) */
   if (loc == VARYING_SLOT_PSIZ && point_size[0]) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *s = nir_fmin(b, nir_fmax(b, nir_channel(b, intr->src[0].ssa, 0),
                                        nir_imm_float(b, 1.0f)),
                            nir_imm_float(b, XD_POINT_SIZE_MAX));
      nir_src_rewrite(&intr->src[0], s);
      intr->num_components = 1;
      nir_intrinsic_set_write_mask(intr, 1);
      point_size[1] = true;
      return true;
   }
   nir_instr_remove(&intr->instr);
   return true;
}

/*
 * GL's clip volume has z from -w to w, the hardware's (as Vulkan's) from 0
 * to w: the vertex shader's position z becomes (z + w) / 2, the draw's
 * viewport z scale doubles and its offset loses the old scale (xd_draw.c),
 * the same depths. Under EXT_clip_control's GL_ZERO_TO_ONE (the
 * rasterizer's clip_halfz) z is left alone and the viewport kept.
 */
static bool
clip_minus_one(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
      return false;
   if (nir_intrinsic_write_mask(intr) != 0xf || nir_intrinsic_component(intr) ||
       intr->src[0].ssa->num_components != 4) {
      mesa_loge("xdroid: the position written in parts: z not moved into the clip volume");
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *pos = intr->src[0].ssa;
   nir_def *z = nir_fmul_imm(b, nir_fadd(b, nir_channel(b, pos, 2), nir_channel(b, pos, 3)), 0.5);
   nir_src_rewrite(&intr->src[0], nir_vector_insert_imm(b, pos, z, 2));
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
xd_gl_vertex_format_supported(enum pipe_format f)
{
   const struct util_format_description *d = util_format_description(f);

   if (!d || d->layout != UTIL_FORMAT_LAYOUT_PLAIN || d->block.width != 1 ||
       d->block.bits > 128 || d->nr_channels > 4)
      return false;
   for (unsigned c = 0; c < d->nr_channels; ++c) {
      const struct util_format_channel_description *ch = &d->channel[c];

      if (ch->type == UTIL_FORMAT_TYPE_VOID)
         continue;
      /* packed channels: within one 32-bit word, integers (2_10_10_10) */
      const bool packed = ch->shift % 8 || (ch->size != 8 && ch->size != 16 && ch->size != 32);
      if (packed && (d->block.bits != 32 || ch->type == UTIL_FORMAT_TYPE_FLOAT))
         return false;
      if ((ch->type == UTIL_FORMAT_TYPE_FLOAT && ch->size == 8) ||
          (ch->type != UTIL_FORMAT_TYPE_FLOAT && ch->type != UTIL_FORMAT_TYPE_UNSIGNED &&
           ch->type != UTIL_FORMAT_TYPE_SIGNED))
         return false;
   }
   return true;
}

/* gl_FragColor is colour buffer 0 (one buffer): nir_lower_blend wants DATA0 */
static bool
color_to_data0(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != FRAG_RESULT_COLOR)
      return false;
   sem.location = FRAG_RESULT_DATA0;
   nir_intrinsic_set_io_semantics(intr, sem);
   return true;
}

/* the blend constant, part of the variant's key */
static bool
blend_constant(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct xd_blend_key *bk = data;

   if (intr->intrinsic != nir_intrinsic_load_blend_const_color_rgba)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_vec4(b, bk->color[0], bk->color[1], bk->color[2],
                                            bk->color[3]));
   return true;
}

/*
 * Blending is fragment code on the A11, as on Orchard's A10 (no blender:
 * Apple's compiler appends the blend, reading the tile's colour): Mesa's
 * nir_lower_blend, its framebuffer read becoming the tile read
 */
static bool
is_colour_store(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const unsigned l = nir_intrinsic_io_semantics(intr).location;
   return l == FRAG_RESULT_COLOR || l == FRAG_RESULT_DATA0;
}

/*
 * The client's tile programs (bk->rt_count): each attachment's own blend
 * state and format (nir_lower_blend per render target); an attachment
 * without blending or colour mask is left alone. The compiler stores only
 * what the program writes, so a program without colour writes needs no
 * store of its own here.
 */
/*
 * Multisampled blending (bk->samples > 1), run from the compiler's
 * preprocessing once outputs are intrinsics again (xd_gl_msaa_blend;
 * nir_unlower_io_to_vars would merge the samples' stores): each colour
 * store becomes one per sample, tagged with the sample in io_semantics'
 * per_view and _pad bits (xd_binary.rt_per_sample), which nir_lower_blend
 * copies onto its framebuffer read; the compiler reads and stores each
 * sample with its own mask (the store keeps to the covered samples). The
 * stores move to the program's end (where the preprocessing put them),
 * after colour 0's alpha for alpha to coverage.
 */
static nir_def *
split_samples(nir_shader *nir, const struct xd_blend_key *bk)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_def *alpha = NULL;
   nir_intrinsic_instr *stores[64];
   unsigned ns = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
         if (st->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_io_semantics sem = nir_intrinsic_io_semantics(st);
         const int a = (int)sem.location - FRAG_RESULT_DATA0;
         if (a < 0 || a >= (int)bk->rt_count || !bk->rt_comps[a] || ns == ARRAY_SIZE(stores))
            continue;
         stores[ns++] = st;
      }
   }
   for (unsigned i = 0; i < ns; ++i) {
      nir_intrinsic_instr *st = stores[i];
      nir_io_semantics sem = nir_intrinsic_io_semantics(st);
      nir_def *v = st->src[0].ssa;
      const unsigned c0 = nir_intrinsic_component(st);
      b.cursor = nir_after_impl(impl);
      if (sem.location == FRAG_RESULT_DATA0 && c0 <= 3 && 3 < c0 + v->num_components)
         alpha = nir_f2f32(&b, nir_channel(&b, v, 3 - c0));
      for (unsigned smp = 0; smp < bk->samples; ++smp) {
         sem.per_view = smp & 1;
         sem._pad = smp >> 1;
         nir_store_output(&b, v, st->src[1].ssa, .base = nir_intrinsic_base(st),
                          .component = c0, .write_mask = nir_intrinsic_write_mask(st),
                          .src_type = nir_intrinsic_src_type(st), .io_semantics = sem);
      }
      nir_instr_remove(&st->instr);
   }
   nir_progress(true, impl, nir_metadata_none);
   return alpha;
}

/* after the blend: samples outside the sample mask not stored; alpha to
 * coverage keeps a sample's tile value unless round(alpha * samples) > the
 * sample's index */
static void
mask_samples(nir_shader *nir, const struct xd_blend_key *bk, nir_def *alpha)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *st = nir_instr_as_intrinsic(instr);
         if (st->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_io_semantics sem = nir_intrinsic_io_semantics(st);
         const int a = (int)sem.location - FRAG_RESULT_DATA0;
         if (a < 0 || a >= (int)bk->rt_count || !bk->rt_comps[a])
            continue;
         const unsigned smp = sem.per_view | sem._pad << 1;
         if (!(bk->smask >> smp & 1)) {
            nir_instr_remove(instr);
            continue;
         }
         if (!bk->a2c || !alpha)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *v = st->src[0].ssa;
         sem.fb_fetch_output = true;
         nir_def *dst = nir_load_output(&b, v->num_components, v->bit_size, nir_imm_int(&b, 0),
                                        .component = nir_intrinsic_component(st),
                                        .dest_type = nir_intrinsic_src_type(st),
                                        .io_semantics = sem);
         nir_def *cov = nir_fge_imm(&b, nir_fmul_imm(&b, alpha, bk->samples), smp + 0.5);
         nir_src_rewrite(&st->src[0], nir_bcsel(&b, cov, v, dst));
         nir->info.outputs_read |= BITFIELD64_BIT(sem.location);
         nir->info.fs.uses_fbfetch_output = true;
      }
   }
   nir_progress(true, impl, nir_metadata_none);
}

static void
lower_blend_rt(nir_shader *nir, const struct xd_blend_key *bk)
{
   nir_lower_blend_options o;

   memset(&o, 0, sizeof(o));
   for (unsigned i = 0; i < bk->rt_count && i < 8; ++i) {
      if (!bk->rt_comps[i] || !bk->rt[i].on)
         continue;
      o.format[i] = bk->rt_pformat[i];
      o.rt[i].rgb = (nir_lower_blend_channel){bk->rt[i].rgb_func, bk->rt[i].rgb_src,
                                              bk->rt[i].rgb_dst};
      o.rt[i].alpha = (nir_lower_blend_channel){bk->rt[i].alpha_func, bk->rt[i].alpha_src,
                                                bk->rt[i].alpha_dst};
      o.rt[i].colormask = bk->rt[i].colormask;
      /* (integer formats never blend: their store is dropped instead,
       * which leaves the tile as it is) */
      if (!bk->rt[i].colormask && !util_format_is_pure_integer(bk->rt_pformat[i])) {
         /* keep the tile, as below (nir_lower_blend would drop the store) */
         o.rt[i].rgb = (nir_lower_blend_channel){PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO,
                                                 PIPE_BLENDFACTOR_ONE};
         o.rt[i].alpha = o.rt[i].rgb;
         o.rt[i].colormask = 0xf;
      }
   }
   NIR_PASS(_, nir, nir_lower_blend, &o);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, blend_constant, nir_metadata_control_flow,
            (void *)bk);
}

/* multisampled blending from the compiler's preprocessing (above) */
void
xd_gl_msaa_blend(nir_shader *nir, void *data)
{
   const struct xd_blend_key *bk = data;
   nir_def *alpha = split_samples(nir, bk);
   lower_blend_rt(nir, bk);
   mask_samples(nir, bk, alpha);
}

/*
 * gl_FragColor with several colour buffers: written to every one
 * (EXT_draw_buffers; OpenGL's broadcast), as stores to DATA0..n-1; with
 * one, DATA0 (the compiler takes FRAG_RESULT_COLOR as attachment 0 too).
 */
static bool
broadcast_color(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct xd_blend_key *bk = data;

   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_COLOR)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   bool first = true;
   for (unsigned i = 0; i < bk->rt_count && i < 8; ++i) {
      if (!bk->rt_comps[i])
         continue;
      sem.location = FRAG_RESULT_DATA0 + i;
      if (first) {
         nir_intrinsic_set_io_semantics(intr, sem);
         b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
         first = false;
         continue;
      }
      nir_store_output(b, intr->src[0].ssa, intr->src[1].ssa, .base = nir_intrinsic_base(intr),
                       .component = nir_intrinsic_component(intr),
                       .write_mask = nir_intrinsic_write_mask(intr),
                       .src_type = nir_intrinsic_src_type(intr), .io_semantics = sem);
      b->shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
   }
   if (first) {   /* no colour buffer: dropped */
      nir_instr_remove(&intr->instr);
   }
   return true;
}

static void
lower_blend(nir_shader *nir, const struct xd_blend_key *bk)
{
   nir_lower_blend_options o;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool stores = false;

   if (bk->rt_count) {
      lower_blend_rt(nir, bk);
      return;
   }

   /* A program that writes no colour (Skia's stencil passes) under a
    * blend or colour mask: nir_lower_blend finds no store to blend, and
    * the program's tail would store zeros into the tile. It gets a store
    * of 0, which the blend then applies (with a colour mask of 0: keeps
    * the tile). */
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         stores |= is_colour_store(instr);
   if (!stores) {
      nir_builder b = nir_builder_at(nir_after_impl(impl));
      nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
                       .io_semantics = (nir_io_semantics){ .location = FRAG_RESULT_DATA0,
                                                           .num_slots = 1 },
                       .src_type = nir_type_float32, .write_mask = 0xf);
      nir->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);
      nir_progress(true, impl, nir_metadata_control_flow);
   }

   memset(&o, 0, sizeof(o));
   o.format[0] = bk->format;
   o.rt[0].rgb = (nir_lower_blend_channel){bk->rgb_func, bk->rgb_src, bk->rgb_dst};
   o.rt[0].alpha = (nir_lower_blend_channel){bk->alpha_func, bk->alpha_src, bk->alpha_dst};
   o.rt[0].colormask = bk->colormask;
   if (!bk->colormask) {
      /* no colour written (st/mesa's masked depth or stencil clear, a
       * colour mask of 0): nir_lower_blend drops the store, and the
       * program's tail would store zeros into the tile. The same as
       * keeping the tile: source * 0 + tile * 1, all channels. */
      o.rt[0].rgb = (nir_lower_blend_channel){PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO,
                                              PIPE_BLENDFACTOR_ONE};
      o.rt[0].alpha = o.rt[0].rgb;
      o.rt[0].colormask = 0xf;
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, color_to_data0, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_blend, &o);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, blend_constant, nir_metadata_control_flow,
            (void *)bk);
}

/*
 * A discard in a blending shader (translucent pass): on the A10 the
 * hardware discard dropped pixels it should keep when other objects shared
 * the tile (Orchard, MESA.md "Discard in blending shaders keeps the tile's
 * colour"; not reproduced on the A11, the same design assumed). So the
 * shader stores the tile's own colour where it discards: each discard sets
 * a flag (a local variable, so discards inside control flow too: there the
 * hardware discard did nothing at all, a translucent pass ignores it) and
 * carries on, the colour's store selects the tile's colour where the flag
 * is set. Needs the colour's stores in the program's last block (they are,
 * after the outputs' lowering); otherwise the hardware discard stays.
 */
static void
discard_to_select(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *last = nir_impl_last_block(impl);
   nir_intrinsic_instr *stores[32];
   unsigned ns = 0;
   bool discards = false, movable = true;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_terminate_if:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_terminate:
         case nir_intrinsic_demote:
            discards = true;
            break;
         case nir_intrinsic_store_output:
            /* colour buffer 0, or any with the client's tile programs */
            if (nir_intrinsic_io_semantics(intr).location < FRAG_RESULT_DATA0 ||
                nir_intrinsic_io_semantics(intr).location > FRAG_RESULT_DATA7)
               break;
            if (block == last && ns < ARRAY_SIZE(stores))
               stores[ns++] = intr;
            else
               movable = false;
            break;
         default:
            break;
         }
      }
   }
   if (!discards || !movable)
      return;

   nir_variable *flag = nir_local_variable_create(impl, glsl_bool_type(), "xd_discarded");
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_var(&b, flag, nir_imm_false(&b), 1);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_def *c;
         b.cursor = nir_before_instr(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_terminate_if:
         case nir_intrinsic_demote_if:
            c = intr->src[0].ssa;
            break;
         case nir_intrinsic_terminate:
         case nir_intrinsic_demote:
            c = nir_imm_true(&b);
            break;
         default:
            continue;
         }
         nir_store_var(&b, flag, nir_ior(&b, nir_load_var(&b, flag), c), 1);
         nir_instr_remove(instr);
      }
   }
   b.cursor = nir_after_block(last);
   nir_def *off = nir_load_var(&b, flag);
   for (unsigned i = 0; i < ns; ++i) {
      nir_intrinsic_instr *st = stores[i];
      nir_def *v = st->src[0].ssa, *ch[4];
      nir_io_semantics sem = nir_intrinsic_io_semantics(st);

      nir_instr_remove(&st->instr);
      b.cursor = nir_after_block(last);
      sem.fb_fetch_output = true;
      nir_def *tile = nir_load_output(&b, 4, v->bit_size, nir_imm_int(&b, 0),
                                      .dest_type = nir_intrinsic_src_type(st),
                                      .io_semantics = sem);
      for (unsigned c = 0; c < v->num_components; ++c)
         ch[c] = nir_bcsel(&b, off, nir_channel(&b, tile, nir_intrinsic_component(st) + c),
                           nir_channel(&b, v, c));
      nir_def *sel = nir_vec(&b, ch, v->num_components);
      nir_builder_instr_insert(&b, &st->instr);
      nir_src_rewrite(&st->src[0], sel);
   }
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
}

/*
 * Colour buffers the shader packs (xd_format_rt16): the render job's
 * end-of-tile store copies tile bytes (the PBE's selects pick bytes; it
 * converts nothing), so the shader packs the pixel itself and stores its
 * bytes as unorm8 values k / 255 through the ordinary 8-bit tile store
 * (exact); a read of the tile (blending, colour masks) unpacks them. The
 * 16-bit packed formats (565, 4444, 5551), and those OpenGL ES 3.0 adds
 * that fit four bytes: RGB10A2 (unorm, uint), sRGB (encoded here),
 * integer formats (their low bits) of one, two and four bytes.
 */
struct pack_layout {
   unsigned bytes;
   unsigned shift[4], bits[4];
   bool integer, sint, srgb;
};

static void
pack_layout(enum pipe_format f, struct pack_layout *l)
{
   const struct util_format_description *d = util_format_description(f);

   l->bytes = d->block.bits / 8;
   l->integer = util_format_is_pure_integer(f);
   l->sint = util_format_is_pure_sint(f);
   l->srgb = d->colorspace == UTIL_FORMAT_COLORSPACE_SRGB;
   for (unsigned c = 0; c < 4; ++c) {
      unsigned s = d->swizzle[c];
      l->bits[c] = s <= PIPE_SWIZZLE_W ? d->channel[s].size : 0;
      l->shift[c] = s <= PIPE_SWIZZLE_W ? d->channel[s].shift : 0;
   }
}

/* the packed format of each colour buffer (PIPE_FORMAT_NONE: not packed) */
static enum pipe_format
pack_format(const enum pipe_format *fmt, unsigned location)
{
   if (location == FRAG_RESULT_COLOR)
      return fmt[0];
   if (location >= FRAG_RESULT_DATA0 && location <= FRAG_RESULT_DATA7)
      return fmt[location - FRAG_RESULT_DATA0];
   return PIPE_FORMAT_NONE;
}

static bool
lower_pack16(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const enum pipe_format *fmt = data;
   struct pack_layout l;

   if ((intr->intrinsic != nir_intrinsic_store_output &&
        intr->intrinsic != nir_intrinsic_load_output) ||
       pack_format(fmt, nir_intrinsic_io_semantics(intr).location) == PIPE_FORMAT_NONE)
      return false;
   const enum pipe_format f = pack_format(fmt, nir_intrinsic_io_semantics(intr).location);
   pack_layout(f, &l);
   if (intr->intrinsic == nir_intrinsic_store_output) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *v = intr->src[0].ssa;
      const unsigned bs = l.integer ? 32 : v->bit_size;
      nir_def *c = l.integer ? nir_u2u32(b, nir_pad_vector_imm_int(b, v, 0, 4))
                             : nir_f2f32(b, nir_pad_vector_imm_int(b, v, 0, 4));
      nir_def *p = nir_imm_int(b, 0);
      for (unsigned k = 0; k < 4; ++k) {
         if (!l.bits[k] || k < nir_intrinsic_component(intr) ||
             k >= nir_intrinsic_component(intr) + v->num_components)
            continue;
         nir_def *ch = nir_channel(b, c, k - nir_intrinsic_component(intr));
         nir_def *u;
         if (l.integer) {
            /* an integer target keeps the value's low bits */
            u = l.bits[k] < 32 ? nir_iand_imm(b, ch, (1u << l.bits[k]) - 1) : ch;
         } else {
            ch = nir_fsat(b, ch);
            if (l.srgb && k < 3)
               ch = nir_format_linear_to_srgb(b, ch);
            /* rounded: + 0.5, truncated (the compiler has no fround_even) */
            u = nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, ch, (1u << l.bits[k]) - 1), 0.5));
         }
         p = nir_ior(b, p, l.shift[k] ? nir_ishl_imm(b, u, l.shift[k]) : u);
      }
      nir_def *byte[4];
      for (unsigned k = 0; k < 4; ++k)
         byte[k] = k < l.bytes ? nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, p, 8 * k), 0xff)),
                                              1.0 / 255.0)
                               : nir_imm_float(b, 0);
      nir_def *out = nir_vec(b, byte, 4);
      if (bs != 32)
         out = nir_f2fN(b, out, bs);
      nir_src_rewrite(&intr->src[0], out);
      nir_intrinsic_set_component(intr, 0);
      nir_intrinsic_set_write_mask(intr, 0xf);
      nir_intrinsic_set_src_type(intr, bs == 16 ? nir_type_float16 : nir_type_float32);
      intr->num_components = 4;
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_output &&
       nir_intrinsic_io_semantics(intr).fb_fetch_output) {
      if (intr->def.num_components != 4 || nir_intrinsic_component(intr)) {
         mesa_loge("xdroid: a partial colour read of a packed target is not supported yet");
         return false;
      }
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *x = nir_f2f32(b, &intr->def);
      nir_def *p = nir_imm_int(b, 0);
      for (unsigned k = 0; k < l.bytes; ++k) {
         nir_def *byte = nir_f2u32(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_channel(b, x, k), 255), 0.5));
         p = nir_ior(b, p, k ? nir_ishl_imm(b, byte, 8 * k) : byte);
      }
      nir_def *ch[4];
      for (unsigned k = 0; k < 4; ++k) {
         if (!l.bits[k]) {
            ch[k] = l.integer ? nir_imm_int(b, k == 3 ? 1 : 0)
                              : nir_imm_float(b, k == 3 ? 1.0f : 0.0f);
            continue;
         }
         nir_def *u = l.bits[k] < 32 ? nir_iand_imm(b, nir_ushr_imm(b, p, l.shift[k]),
                                                    (1u << l.bits[k]) - 1)
                                     : p;
         if (l.integer) {
            /* signed: the value's low bits sign-extended */
            ch[k] = l.sint && l.bits[k] < 32
                       ? nir_ishr_imm(b, nir_ishl_imm(b, u, 32 - l.bits[k]), 32 - l.bits[k])
                       : u;
         } else {
            const unsigned m = (1u << l.bits[k]) - 1;
            ch[k] = nir_fmul_imm(b, nir_u2f32(b, u), 1.0 / m);
            if (l.srgb && k < 3)
               ch[k] = nir_format_srgb_to_linear(b, ch[k]);
         }
      }
      nir_def *v = nir_vec(b, ch, 4);
      if (!l.integer && intr->def.bit_size != 32)
         v = nir_f2fN(b, v, intr->def.bit_size);
      nir_def_rewrite_uses_after(&intr->def, v);
      return true;
   }
   return false;
}

/* the clear colour as the packed pixel's bytes in the tile (raw words:
 * floats, or integers for an integer target) */
void
xd_gl_pack16_clear(enum pipe_format f, const uint32_t raw[4], uint32_t out[4])
{
   struct pack_layout l;
   uint32_t p = 0;

   pack_layout(f, &l);
   for (unsigned k = 0; k < 4; ++k) {
      if (!l.bits[k])
         continue;
      uint32_t u;
      if (l.integer) {
         u = l.bits[k] < 32 ? raw[k] & ((1u << l.bits[k]) - 1) : raw[k];
      } else {
         float v = CLAMP(uif(raw[k]), 0.0f, 1.0f);
         if (l.srgb && k < 3)
            v = util_format_linear_to_srgb_float(v);
         u = (uint32_t)_mesa_roundevenf(v * ((1u << l.bits[k]) - 1));
      }
      p |= u << l.shift[k];
   }
   for (unsigned k = 0; k < 4; ++k)
      out[k] = fui(k < l.bytes ? ((p >> (8 * k)) & 0xff) / 255.0f : 0.0f);
}

void
xd_gl_prepare(nir_shader *nir, const struct xd_vertex_layout *vl, const struct xd_blend_key *bk)
{
   struct uniform_lower ul = { 0 };

   xd_gl_normalize(nir);
   ul.l = xd_gl_uniform_layout(nir);
   ul.hw_inst = nir->info.stage == MESA_SHADER_VERTEX && vl && vl->hw_inst;
   {
      struct uniform_lower scan = { 0 };
      nir_shader_intrinsics_pass(nir, scan_uniform, nir_metadata_all, &scan);
      ul.size = scan.size;
   }
   /* the client's tile programs: gl_FragColor to every colour buffer */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && bk && bk->rt_count)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, broadcast_color, nir_metadata_control_flow,
               (void *)bk);
   /* (multisampled blending later: xd_gl_msaa_blend) */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && bk && bk->on && bk->samples <= 1) {
      lower_blend(nir, bk);
      discard_to_select(nir);
   }
   {
      enum pipe_format pf[8];
      bool pack = false;
      for (unsigned i = 0; i < 8; ++i) {
         pf[i] = PIPE_FORMAT_NONE;
         if (bk && bk->rt_count && i < bk->rt_count && bk->rt_comps[i] && bk->rt_pack[i])
            pf[i] = bk->rt_pformat[i];
      }
      if (bk && !bk->rt_count && bk->tile == XD_TILE_PACK16)
         pf[0] = bk->format;
      for (unsigned i = 0; i < 8; ++i)
         pack |= pf[i] != PIPE_FORMAT_NONE;
      if (nir->info.stage == MESA_SHADER_FRAGMENT && pack)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_pack16, nir_metadata_control_flow,
                  pf);
   }
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_vertex_input, nir_metadata_control_flow,
               (void *)vl);
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_uniform, nir_metadata_control_flow, &ul);
   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_tex_query, nir_metadata_control_flow,
            &ul.l);
   /* transform feedback: before outputs are dropped and z moves */
   if (nir->info.stage == MESA_SHADER_VERTEX && vl && vl->xfb)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_xfb, nir_metadata_control_flow, &ul.l);
   struct drop_output_state dos = { { vl && vl->points, false }, vl ? vl->fs_locs : ~0ull };
   bool *point_size = dos.point_size;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, drop_output, nir_metadata_control_flow, &dos);
   if (nir->info.stage == MESA_SHADER_VERTEX && vl) {
      /* and their variables: the compiler lays the outputs out from them */
      nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_out) {
         const int l = var->data.location - VARYING_SLOT_VAR0;
         if (l >= 0 && l < 64 && !(vl->fs_locs >> l & 1))
            exec_node_remove(&var->node);
      }
   }
   if (nir->info.stage == MESA_SHADER_VERTEX && !(vl && vl->halfz))
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, clip_minus_one, nir_metadata_control_flow,
               NULL);
   /* a point draw: the size after the varyings (as Mesa's PowerVR driver
    * places it; the PPP reads it with OUTPUT_SEL bit 18), the shader's
    * gl_PointSize or 1.0 (GLES leaves it undefined unwritten) */
   if (nir->info.stage == MESA_SHADER_VERTEX && vl && vl->points && !point_size[1]) {
      nir_builder b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));
      nir_store_output(&b, nir_imm_float(&b, 1.0f), nir_imm_int(&b, 0),
                       .io_semantics = (nir_io_semantics){ .location = VARYING_SLOT_PSIZ,
                                                           .num_slots = 1 },
                       .src_type = nir_type_float32, .write_mask = 1);
   }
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

   /* vertex outputs: the fragment shader's interpolation (the compiler
    * groups the outputs by it) */
   if (nir->info.stage == MESA_SHADER_VERTEX && vl) {
      unsigned i = 0;

      for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; ++loc) {
         nir_foreach_variable_with_modes(var, nir, nir_var_shader_out) {
            if (var->data.location != (int)loc)
               continue;
            if (i < XD_GL_MAX_VARYINGS)
               var->data.interpolation = vl->vary_kind[i] == 1 ? INTERP_MODE_FLAT
                                         : vl->vary_kind[i] == 2 ? INTERP_MODE_NOPERSPECTIVE
                                         : INTERP_MODE_SMOOTH;
            ++i;
         }
      }
   }
}
