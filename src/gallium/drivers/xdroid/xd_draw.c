/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Rendering, first slice: a pass (a clear, then draws into colour buffer 0)
 * becomes one kernel render job (x-droid's docs/GPU-DRIVER.md K2c-3: the
 * kernel's tiler and 3D commands clear the target and store it; the client
 * supplies the VDM stream). The stream, its PPP state and the state
 * programs are built as x-droid's lab builds them (scripts/host/gpu-lab.py
 * ta_draw_stream / draw_programs, iOS's words for these shader pairs) and
 * as the kernel's gfx_cube_draw() does; the lab drew this way with our
 * compiler's shaders, pixel-identical to Apple's.
 *
 * Per draw:
 *   VDM   barrier (first draw), vertex state {0x48004000, 2, the vertex
 *         state program, output count}, seven PPP state pointers, an index
 *         list without index buffer {0x6e440600, count, 0, 0, 0xaa}; after
 *         the last: the PPP terminate pointer, the stream terminate
 *   PPP   varyings (f32 components), the fragment state program and the
 *         varying block, OUTPUT_SEL, ISP words, region clip and viewport,
 *         PPP_CTRL (cull mode), {0x20, 0}
 *   USC   vertex state program (push constants: uniform load 0x03, the
 *         launch), fragment state program (push constants: 0x17, the
 *         launch, 58 f3 02 00, stop), the varying block
 *
 * Shaders are Vulkan-style (buffer references and push constants, vertex
 * pulling through gl_VertexIndex), as x-droid's lab shaders. Supported so
 * far: non-indexed triangle lists from vertex 0, no varyings or one
 * varying of 2 or 4 floats (the layouts captured from iOS), every pass
 * starts cleared (the kernel's render job has no load), BGRA8 targets.
 *
 * Textures (the lab's texture mode, iOS's words): one texture and one
 * sampler for the fragment shader. Its state program first loads the
 * texture state (0x17 to destination 0x800: 24 bytes, format word
 * 0x0344050a for twiddled RGBA8 with width - 1 from bit 27 and height - 1
 * from bit 41, then the texels' address >> 2, 0, 0) and the sampler (0x13
 * to 0x800: nearest and clamp, 000e0000 00c00780, the only words known);
 * the PDS word counts uniforms, textures and samplers (0xffff8212 for one
 * of each, as iOS's).
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "util/box.h"

#include "compiler/nir/nir.h"
#include "util/log.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_prim.h"
#include "util/u_prim_restart.h"
#include "indices/u_primconvert.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_framebuffer.h"
#include "util/u_sampler.h"
#include "util/u_upload_mgr.h"
#include "compiler/nir/nir_builder.h"
#include "util/format/u_format.h"
#include "xd_compiler.h"
#include "xd_context.h"
#include "xd_gl.h"
#include "xd_texture.h"

struct xd_variant {
   struct xd_vertex_layout key;
   struct xd_bo *code;
   unsigned chunks;
};

struct xd_gfx_shader {
   mesa_shader_stage stage;
   struct xd_bo *code;
   unsigned size, chunks;
   unsigned nvary; /* f32 varying components written (vertex) or read (fragment) */
   unsigned nvarys;              /* varyings, in location order ... */
   uint8_t vary_comps[XD_MAX_VARYINGS]; /* ... and their components */
   uint8_t vary_loc[XD_MAX_VARYINGS];   /* ... their locations (- VARYING_SLOT_VAR0) */
   uint8_t vary_kind[XD_MAX_VARYINGS];  /* ... and interpolation: 0 perspective, 1 flat,
                                         * 2 noperspective (unknown: GL vertex shaders) */
   unsigned ntex;  /* textures sampled (fragment) */
   unsigned xfb_mask;          /* transform feedback: the buffers it captures into ... */
   unsigned xfb_stride[4];     /* ... and their strides in bytes (OpenGL vertex shaders) */
   bool frag_z;    /* a fragment shader reads gl_FragCoord.z (z's entry) */
   bool reads_z;   /* a fragment shader reads gl_FragCoord.z (unoptimized: the
                    * compiler takes this for every variant) */
   bool reads_w;   /* ... and gl_FragCoord.w (w's slot, 0) */
   bool pntc;      /* a fragment shader reads gl_PointCoord (a sprite entry) */
   bool discards;  /* a fragment shader that discards */
   bool reads_fb;  /* ... that reads the framebuffer (EXT_shader_framebuffer_fetch,
                    * KHR_blend_equation_advanced): its draws translucent */
   bool writes_z;  /* ... that writes gl_FragDepth */
   struct xd_uniform_layout ul;  /* where its uniforms are pushed (OpenGL shaders) */
   /* an OpenGL vertex shader (xd_gl.c): compiled per vertex layout */
   nir_shader *gl_nir;
   unsigned gl_attribs;
   struct xd_variant variants[32];
   unsigned nvariants;
   /* an OpenGL fragment shader: compiled per blend state (blending is
    * fragment code) */
   nir_shader *gl_fs;
   struct {
      struct xd_blend_key key;
      struct xd_bo *code;
      unsigned chunks;
      uint8_t fs58;   /* its fragment state program's 58 MM 02 00 (xd_rt_fs58) */
   } fs_variants[32];
   unsigned nfs_variants;
};

struct xd_draw {
   struct xd_gfx_shader *vs, *fs;
   uint64_t vs_code_va;
   unsigned vs_chunks;
   struct {                   /* push constants: the uniform registers' contents */
      uint32_t data;          /* at this offset in ctx->draw_data */
      unsigned size;
      int mem_ptr;            /* where the uniforms' memory address goes, or -1 */
      uint32_t mem_off;       /* the uniforms' copy in the pass's uniform memory */
      int ubo_ptr;            /* where the uniform buffers' table address goes, or -1 */
      uint32_t ubo_off;       /* that table in the pass's uniform memory */
   } vcb, fcb;
   unsigned count, cull;
   unsigned instances;        /* the draw command's instance count (hardware instancing) */
   /* a hardware index list (16- or 32-bit indices): the indices' address,
    * size and the cut (primitive restart) index; else index_size 0 (the
    * vertex shader reads 8-bit indices itself) */
   uint64_t ib_va;
   uint8_t index_size;
   bool restart;
   uint32_t restart_index;
   unsigned topo;             /* the VDM's primitive topology (Rogue's) */
   bool psize;                /* points: the vertex's size after its varyings */
   bool scissor;              /* the scissor test, sc its rectangle */
   uint16_t sc[4];            /* xmin, ymin, xmax, ymax (maxima exclusive) */
   bool dbias;                /* the polygon offset, db its table entry */
   float db[3];               /* constant, slope factor, clamp (Rogue's) */
   bool flat_last;            /* flat varyings from the triangle's last vertex */
   uint64_t fs_code_va;
   unsigned fs_chunks;
   uint8_t fs58;              /* the fragment state program's 58 MM 02 00 */
   uint32_t ispa[2];          /* ISP words A, B and control (front, back): depth and */
   uint32_t ispb[2];          /* stencil tests, pass type */
   uint32_t ispctl;
   float depth[2];            /* the viewport's z: translate, scale */
   unsigned ntex;             /* fragment textures and samplers (slots 0-15) */
   unsigned vntex;            /* vertex ones (slots 16-31) */
   /* in ctx->draw_data at this offset: the fragment textures' states (24
    * bytes each), their samplers (8 bytes), then the vertex textures'
    * likewise; the textures and index buffers are in the pass's buffers */
   uint32_t tex;
   bool has_viewport;
   float vp[4];               /* GL's viewport: translate x, scale x, translate y, scale y */
};

/* iOS's sampler for the lab's textures (nearest, clamp) */
/* vertex output words per render pass (xd_draw_vbo; a vertex counts at
 * least 16, the 64 bytes of parameter memory the budget was set for with
 * their tile lists): 256 Ki such vertices, well inside the tiler's 48 MiB */
#define XD_PASS_WORDS (256 * 1024 * 16)

#define XD_SAMPLER_NEAREST_CLAMP 0x00c00780000e0000ull

/* the passes' numbers (xd_context.pass_id), unique across contexts */
static uint64_t xd_pass_ids;

/*
 * The varying table (USC memory; G10's counterpart of the A10's DOUTI
 * program), as iOS's ProgramVaryingTable::updateVaryingTable
 * (0x209ef3e3c) builds it: a header, then one word per fragment iteration:
 *
 *   header   bits 0-6: 1 + the varyings' components; bits 8-14: the same
 *            without the 1, plus 1 for the w entry
 *   w        0x0c (slot 0: the position's w, for perspective division),
 *            only with perspective varyings
 *   varying  components - 1 (bits 0-1) | shade model (bits 2-3: 3 =
 *            interpolated; flat: the provoking vertex 0-2) | perspective
 *            (bit 4) | source (bits 8-14: 1 + its offset in the vertex's
 *            varyings) | fragment slot (bits 16-22)
 *
 * The vertex's varyings are grouped (perspective, flat, noperspective, as
 * Apple's compiler and ours lay them out); the fragment slots follow the
 * locations, after w (Apple's iterations: w 0, then each varying). Three
 * copies, one per provoking vertex (fillVITBuffer). iOS's one-vec4 block
 * {0x0505, 0x0c, 0x1011f} x 3 and one-vec2 block {0x0303, 0x0c, 0x1011d} x 3
 * come out of it. The PDS-state chunk points at the copy for the
 * provoking vertex and gives the entries (words after the header). Returns
 * the words per copy.
 */
static unsigned
put_varying_table(uint8_t *out, const struct xd_gfx_shader *fs)
{
   unsigned n = 0, total = fs->nvary, src[XD_MAX_VARYINGS], off = 0;
   bool w = fs->reads_w, z = fs->frag_z, p = fs->pntc;

   for (unsigned i = 0; i < fs->nvarys; ++i)
      w |= fs->vary_kind[i] == 0;
   /* coefficient registers: w's, z's (iOS's updateVaryingTable: a z input
    * moves the varyings' sources up by one), then the varyings */
   for (unsigned k = 0; k < 3; ++k) {
      for (unsigned i = 0; i < fs->nvarys; ++i) {
         if (fs->vary_kind[i] == k) {
            src[i] = 1 + z + off;
            off += fs->vary_comps[i];
         }
      }
   }
   for (unsigned c = 0; c < 3; ++c) {
      uint32_t *t = (uint32_t *)out + c * (1 + w + z + fs->nvarys + p);
      unsigned slot = w + z;

      n = 0;
      t[n++] = (1 + z + total) | (w + z + total + 2 * p) << 8;
      if (w)
         t[n++] = 0x0c;
      /* z, after w (its slot the compiler's z_slot): 0x10c, iOS's word
       * for GPUs before G13 (0x12c from there on), coefficient 1 */
      if (z)
         t[n++] = 0x10c | (unsigned)w << 16;
      for (unsigned i = 0; i < fs->nvarys; ++i) {
         unsigned kind = fs->vary_kind[i];

         t[n++] = (fs->vary_comps[i] - 1) | (kind == 1 ? c : 3) << 2 | (kind == 0 ? 0x10 : 0) |
                  src[i] << 8 | slot << 16;
         slot += fs->vary_comps[i];
      }
      /* gl_PointCoord: the sprite's coordinate (iOS's 0x4d word: two
       * components, smooth, the point-sprite bit 6, no coefficient), two
       * slots after the varyings, the compiler's */
      if (p)
         t[n++] = 0x4d | slot << 16;
   }
   return n;
}

/* the PPP varying words' counts (iOS's vertex variant: 32-bit perspective,
 * flat and noperspective components in bits 0-7, 8-15 and 16-23) */
static uint32_t
varying_counts(const struct xd_gfx_shader *fs)
{
   unsigned n[3] = {0};

   for (unsigned i = 0; i < fs->nvarys; ++i)
      n[fs->vary_kind[i]] += fs->vary_comps[i];
   return n[0] | n[1] << 8 | n[2] << 16;
}

static const uint8_t FS58[4] = { 0x58, 0xf3, 0x02, 0x00 };

/* ---- shaders ---- */

/*
 * The varyings in location order (the compiler packs them so on both
 * sides): 32-bit scalars and vectors, perspective, flat or noperspective,
 * at most XD_MAX_VARYINGS. False (logged) for anything else. Centroid
 * is taken (the compiler marks the read as Apple's code does): with one
 * sample per pixel, the only kind of target the driver makes, it is the
 * pixel's centre.
 */
static bool
collect_varyings(nir_shader *nir, nir_variable_mode mode, struct xd_gfx_shader *sh)
{
   sh->nvary = sh->nvarys = 0;
   for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; ++loc) {
      nir_foreach_variable_with_modes(var, nir, mode) {
         if (var->data.location != (int)loc)
            continue;
         if (!glsl_type_is_vector_or_scalar(var->type) || sh->nvarys == XD_MAX_VARYINGS ||
             var->data.interpolation == INTERP_MODE_EXPLICIT ||
             var->data.sample) {
            mesa_loge("xdroid: varying %s: only up to %u scalars and vectors (perspective, "
                      "flat or noperspective, centroid or not) so far", var->name ? var->name : "?",
                      XD_MAX_VARYINGS);
            return false;
         }
         sh->vary_kind[sh->nvarys] = var->data.interpolation == INTERP_MODE_FLAT ? 1
                                     : var->data.interpolation == INTERP_MODE_NOPERSPECTIVE ? 2
                                     : 0;
         sh->vary_loc[sh->nvarys] = loc - VARYING_SLOT_VAR0;
         sh->vary_comps[sh->nvarys++] = glsl_get_components(var->type);
         sh->nvary += glsl_get_components(var->type);
      }
   }
   /* a fragment shader that reads gl_PointCoord gets the sprite's entry
    * in the varying table, one that reads z (with a table) z's entry */
   bool z = false, w = false;
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               z |= intr->intrinsic == nir_intrinsic_load_frag_coord &&
                    (nir_def_components_read(&intr->def) & 4);
               w |= intr->intrinsic == nir_intrinsic_load_frag_coord &&
                    (nir_def_components_read(&intr->def) & 8);
               sh->pntc |= intr->intrinsic == nir_intrinsic_load_point_coord ||
                           intr->intrinsic == nir_intrinsic_load_point_coord_maybe_flipped;
            }
         }
      }
   }
   sh->reads_z = z;
   sh->reads_w = w;
   /* their entries (put_varying_table), with varyings or without (Apple's
    * position.z/w alone: slot 0) */
   sh->frag_z = z;
   return true;
}

static unsigned
count_textures(nir_shader *nir)
{
   unsigned n = 0;

   /* the texture slots used: up to the last binding (compiler: the
    * variable's binding is the texture and sampler index) */
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image) {
      const struct glsl_type *t = glsl_without_array(var->type);

      if (glsl_type_is_sampler(t) || glsl_type_is_texture(t))
         n = MAX2(n, var->data.binding +
                        (glsl_type_is_array(var->type) ? glsl_get_length(var->type) : 1));
   }
   /* OpenGL: the instructions' texture units */
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_tex) {
               nir_tex_instr *tex = nir_instr_as_tex(instr);
               n = MAX3(n, tex->texture_index + 1, tex->sampler_index + 1);
            }
         }
      }
   }
   return n;
}

/* compile into a USC buffer (consumes nir) */
static bool
xd_trace(void)
{
   return xd_debug("trace");
}

/* a colour buffer's tile format (XD_TILE_*) */
static unsigned
xd_target_tile(enum pipe_format f)
{
   return xd_format_rt16(f) ? XD_TILE_PACK16 : XD_TILE_8;
}

static bool
xd_compile_gfx(struct pipe_context *pctx, nir_shader *nir, bool reads_z, bool reads_w,
               const struct xd_blend_key *bk, struct xd_bo **code,
               unsigned *size, unsigned *chunks)
{
   struct xd_binary bin = {.frag_z = nir->info.stage == MESA_SHADER_FRAGMENT ?
                                     (reads_z ? 1 : -1) : 0,
                           .frag_w = nir->info.stage == MESA_SHADER_FRAGMENT ?
                                     (reads_w ? 1 : -1) : 0};
   bool vertex = nir->info.stage == MESA_SHADER_VERTEX;

   /* the client's tile programs: the pass's attachments (xd_rt.c) */
   if (!vertex && bk && bk->rt_count) {
      bin.rt_count = bk->rt_count;
      memcpy(bin.rt_format, bk->rt_format, sizeof(bin.rt_format));
      memcpy(bin.rt_offset, bk->rt_offset, sizeof(bin.rt_offset));
      memcpy(bin.rt_comps, bk->rt_comps, sizeof(bin.rt_comps));
      memcpy(bin.rt_int, bk->rt_int, sizeof(bin.rt_int));
      bin.rt_per_sample = bk->samples > 1;
   }

   if (xd_trace())
      fprintf(stderr, "xdroid: compiling the %s shader %s\n", vertex ? "vertex" : "fragment",
              nir->info.name ? nir->info.name : "");

   xd_preprocess_nir_hook(nir, !vertex && bk && bk->samples > 1 ? xd_gl_msaa_blend : NULL,
                          (void *)bk);
   if (xd_debug("isa"))
      nir_print_shader(nir, stderr);
   if (!xd_compile_nir(nir, &bin, xd_debug("isa") ?
                                     stderr : NULL) || bin.scratch_bytes) {
      mesa_loge("xdroid: %s shader cannot be compiled%s", vertex ? "vertex" : "fragment",
                bin.scratch_bytes ? " (it spills)" : "");
      ralloc_free(nir);
      free(bin.code);
      return false;
   }
   ralloc_free(nir);
   if (xd_debug("isa")) {
      fprintf(stderr, "-- code (%u bytes):", bin.size);
      for (unsigned i = 0; i < bin.size; ++i)
         fprintf(stderr, " %02x", bin.code[i]);
      fprintf(stderr, "\n");
   }
   if (xd_trace())
      fprintf(stderr, "xdroid: compiled: %u bytes, %u register halves\n", bin.size, bin.nr_halves);
   *code = xd_bo_create(xd_dev(pctx), bin.size, XD_HEAP_USC);
   if (!*code) {
      free(bin.code);
      return false;
   }
   memcpy((*code)->map, bin.code, bin.size);
   *size = bin.size;
   *chunks = CLAMP(DIV_ROUND_UP(bin.nr_halves, 16), 1, 16);
   free(bin.code);
   return true;
}

/* an OpenGL vertex shader's variant for a vertex layout (NULL: refused) */
static struct xd_variant *
xd_gl_variant(struct pipe_context *pctx, struct xd_gfx_shader *sh, const struct xd_vertex_layout *vl)
{
   unsigned size;

   for (unsigned i = 0; i < sh->nvariants; ++i)
      if (!memcmp(&sh->variants[i].key, vl, sizeof(*vl)))
         return &sh->variants[i];
   if (sh->nvariants == ARRAY_SIZE(sh->variants)) {
      /* full: start over; the recorded draws keep the old code until the
       * pass is submitted (retired buffers) */
      for (unsigned i = 0; i < sh->nvariants; ++i)
         xd_draw_retire(xd_context(pctx), sh->variants[i].code);
      sh->nvariants = 0;
   }
   struct xd_variant *v = &sh->variants[sh->nvariants];
   nir_shader *nir = nir_shader_clone(NULL, sh->gl_nir);

   xd_gl_prepare(nir, vl, NULL);
   if (!xd_compile_gfx(pctx, nir, false, false, NULL, &v->code, &size, &v->chunks))
      return NULL;
   v->key = *vl;
   sh->nvariants++;
   return v;
}

/*
 * A stage's push constants for a draw: the uniforms at the shader's
 * layout (xd_gl.c), the room before them left to the caller (the vertex
 * shader's draw block and attributes); uniforms the registers cannot hold
 * or that are indexed come from a copy in the pass's uniform memory,
 * whose address the flush puts at mem_ptr.
 */
static void pass_buffer(struct xd_context *ctx, struct pipe_resource *pres);

/* the uniform buffers' table for a draw (xd_gl.c: XD_UBO_ENTRY), in the
 * pass's uniform memory; the buffers are kept for the pass */
static void
push_ubos(struct xd_context *ctx, const struct xd_gfx_shader *sh, mesa_shader_stage stage,
          int *ubo_ptr, uint32_t *ubo_off, unsigned *size)
{
   *ubo_ptr = sh->ul.ubo_ptr;
   *ubo_off = 0;
   if (sh->ul.ubo_ptr < 0)
      return;
   *size = MAX2(*size, (unsigned)sh->ul.ubo_ptr + 8);
   *ubo_off = align(util_dynarray_num_elements(&ctx->uniforms, uint8_t), 16);
   util_dynarray_resize(&ctx->uniforms, uint8_t, *ubo_off + XD_MAX_UBOS * XD_UBO_ENTRY);
   uint8_t *t = (uint8_t *)ctx->uniforms.data + *ubo_off;
   memset(t, 0, XD_MAX_UBOS * XD_UBO_ENTRY);
   for (unsigned i = 1; i < XD_MAX_UBOS; ++i) {
      const struct xd_ubo *u = &ctx->ubo[stage][i];
      if (!u->res || !u->size)
         continue;
      const uint64_t va = xd_resource(u->res)->bo->va + u->offset;
      const uint32_t sz = u->size;
      memcpy(t + i * XD_UBO_ENTRY, &va, 8);
      memcpy(t + i * XD_UBO_ENTRY + 8, &sz, 4);
      pass_buffer(ctx, u->res);
   }
}

static void
push_uniforms(struct xd_context *ctx, const struct xd_gfx_shader *sh, const struct xd_cb *cb,
              uint8_t *data, unsigned *size, int *mem_ptr, uint32_t *mem_off)
{
   const unsigned base = sh->ul.base;
   const unsigned n = MIN2(cb->size, base < XD_PUSH_MAX ? XD_PUSH_MAX - base : 0);

   memset(data, 0, base);
   memcpy(data + base, cb->data, n);
   *size = MAX2(base + n, sh->gl_nir ? 16 + 16 * sh->gl_attribs : 0);
   *mem_ptr = sh->ul.mem_ptr;
   *mem_off = 0;
   if (sh->ul.mem_ptr >= 0) {
      *size = MAX2(*size, (unsigned)sh->ul.mem_ptr + 8);
      *mem_off = align(util_dynarray_num_elements(&ctx->uniforms, uint8_t), 16);
      util_dynarray_resize(&ctx->uniforms, uint8_t, *mem_off + MAX2(cb->size, 16));
      memcpy((uint8_t *)ctx->uniforms.data + *mem_off, cb->data, cb->size);
   }
}

/* the pass reads this buffer at the address recorded now (a write to it
 * before the pass runs gets new storage: xd_buffer_map) */
static void
pass_buffer(struct xd_context *ctx, struct pipe_resource *pres)
{
   /* already listed: the pass's number on it (a resource two contexts
    * record at once may be listed twice, each holding a reference) */
   if (xd_resource(pres)->pass_id == ctx->pass_id)
      return;
   xd_resource(pres)->pass_id = ctx->pass_id;
   struct pipe_resource *ref = NULL;
   pipe_resource_reference(&ref, pres);
   util_dynarray_append(&ctx->pass_bufs, struct pipe_resource *, ref);
}

/* bytes for a draw in the pass's draw data (8-byte aligned): their offset */
static uint32_t
draw_data_put(struct xd_context *ctx, const void *data, unsigned size)
{
   const uint32_t off = align(util_dynarray_num_elements(&ctx->draw_data, uint8_t), 8);
   util_dynarray_resize(&ctx->draw_data, uint8_t, off + align(MAX2(size, 1), 8));
   memcpy((uint8_t *)ctx->draw_data.data + off, data, size);
   return off;
}

static inline const uint8_t *
draw_data(const struct xd_context *ctx, uint32_t off)
{
   return (const uint8_t *)ctx->draw_data.data + off;
}

/* the attachments a prepared fragment shader stores (its colour outputs
 * the layout has) */
static unsigned
stored_attachments(nir_shader *nir, const struct xd_blend_key *bk)
{
   unsigned m = 0;

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_out) {
      const int l = var->data.location;
      if (l == FRAG_RESULT_COLOR)
         m |= 1;
      else if (l >= FRAG_RESULT_DATA0 && l <= FRAG_RESULT_DATA7)
         m |= 1u << (l - FRAG_RESULT_DATA0);
   }
   for (unsigned i = 0; i < 8; ++i)
      if (i >= bk->rt_count || !bk->rt_comps[i])
         m &= ~(1u << i);
   return m;
}

/* an OpenGL fragment shader's code for a blend state (false: refused) */
static bool
xd_gl_fs_variant(struct pipe_context *pctx, struct xd_gfx_shader *sh,
                 const struct xd_blend_key *bk, uint64_t *va, unsigned *chunks, uint8_t *fs58)
{
   unsigned size, i;

   for (i = 0; i < sh->nfs_variants; ++i)
      if (!memcmp(&sh->fs_variants[i].key, bk, sizeof(*bk)))
         break;
   if (i == sh->nfs_variants) {
      if (i == ARRAY_SIZE(sh->fs_variants)) {
         /* full (every colour mask of st/mesa's clear shader, blend
          * constants folded in): start over, as for vertex layouts. Before,
          * the draw was dropped (dEQP color_clear.masked_*). */
         for (unsigned j = 0; j < sh->nfs_variants; ++j)
            xd_draw_retire(xd_context(pctx), sh->fs_variants[j].code);
         sh->nfs_variants = i = 0;
      }
      nir_shader *nir = nir_shader_clone(NULL, sh->gl_fs);

      xd_gl_prepare(nir, NULL, bk);
      /* the start-of-program signal for the attachments it does not store
       * (the kernel's programs: one target, f3) */
      sh->fs_variants[i].fs58 = bk->rt_count ? xd_rt_fs58(stored_attachments(nir, bk)) : FS58[1];
      if (!xd_compile_gfx(pctx, nir, sh->reads_z, sh->reads_w, bk, &sh->fs_variants[i].code,
                          &size, &sh->fs_variants[i].chunks))
         return false;
      sh->fs_variants[i].key = *bk;
      sh->nfs_variants++;
   }
   *va = sh->fs_variants[i].code->va;
   *chunks = sh->fs_variants[i].chunks;
   *fs58 = sh->fs_variants[i].fs58;
   return true;
}

static void *
xd_create_gfx_state(struct pipe_context *pctx, const struct pipe_shader_state *cso)
{
   struct xd_gfx_shader *sh;
   struct xd_gfx_shader vary = {0};
   nir_shader *nir, *gl_fs = NULL;

   if (cso->type != PIPE_SHADER_IR_NIR)
      return NULL;
   nir = cso->ir.nir;

   if (xd_debug("nir")) {
      fprintf(stderr, "xdroid: %s shader from the frontend:\n",
              nir->info.stage == MESA_SHADER_VERTEX ? "vertex" : "fragment");
      nir_print_shader(nir, stderr);
   }
   /* OpenGL (st/mesa): lowered IO, packed uniforms (xd_gl.c) */
   if (nir->info.io_lowered) {
      /* textureGrad on a cube map: NIR computes the level from the 3D
       * gradients (an explicit-LOD sample), before the uniform layout
       * reserves the size its query reads */
      NIR_PASS(_, nir, nir_lower_tex, &(nir_lower_tex_options){ .lower_txd_cube_map = true });
      if (nir->info.stage == MESA_SHADER_VERTEX) {
         struct xd_vertex_layout all4;
         nir_shader *probe;

         sh = CALLOC_STRUCT(xd_gfx_shader);
         sh->stage = MESA_SHADER_VERTEX;
         xd_gl_normalize(nir);
         sh->gl_nir = nir;
         sh->gl_attribs = xd_gl_vertex_inputs(nir);
         sh->ul = xd_gl_uniform_layout(nir);
         sh->xfb_mask = xd_gl_xfb_strides(nir, sh->xfb_stride);
         /* its textures (vertex texturing: the draw loads their states in
          * the vertex state program) */
         sh->ntex = count_textures(nir);
         if (sh->ntex > XD_MAX_TEXTURES) {
            mesa_loge("xdroid: %u textures in a vertex shader: up to 16", sh->ntex);
            ralloc_free(nir);
            FREE(sh);
            return NULL;
         }
         /* 16 (OpenGL ES 3.0's minimum): the draw block and attributes take
          * 272 of the 512 push bytes; uniforms that no longer fit come from
          * memory (xd_gl.c, mem_ptr) */
         if (sh->gl_attribs > 16) {
            mesa_loge("xdroid: %u vertex attributes: at most 16", sh->gl_attribs);
            ralloc_free(nir);
            FREE(sh);
            return NULL;
         }
         /* the varyings, from a variant with every attribute complete */
         memset(&all4, 0, sizeof(all4));
         all4.count = sh->gl_attribs;
         all4.fs_locs = ~0ull;   /* every varying kept */
         for (unsigned a = 0; a < all4.count; ++a)
            all4.format[a] = PIPE_FORMAT_R32G32B32A32_FLOAT;
         probe = nir_shader_clone(NULL, nir);
         xd_gl_prepare(probe, &all4, NULL);
         bool vary_ok = collect_varyings(probe, nir_var_shader_out, sh);
         ralloc_free(probe);
         if (!vary_ok) {
            ralloc_free(nir);
            FREE(sh);
            return NULL;
         }
         if (!xd_gl_variant(pctx, sh, &all4)) {
            ralloc_free(nir);
            FREE(sh);
            return NULL;
         }
         return sh;
      }
      gl_fs = nir_shader_clone(NULL, nir);
      xd_gl_prepare(nir, NULL, NULL);
   }
   if (!collect_varyings(nir, nir->info.stage == MESA_SHADER_VERTEX ? nir_var_shader_out
                                                                    : nir_var_shader_in, &vary)) {
      ralloc_free(nir);
      ralloc_free(gl_fs);
      return NULL;
   }
   unsigned ntex = count_textures(nir);
   if (ntex > XD_MAX_TEXTURES) {
      mesa_loge("xdroid: %u textures in a %s shader: up to 16", ntex,
                nir->info.stage == MESA_SHADER_VERTEX ? "vertex" : "fragment");
      ralloc_free(nir);
      ralloc_free(gl_fs);
      return NULL;
   }
   sh = CALLOC_STRUCT(xd_gfx_shader);
   sh->stage = nir->info.stage;
   sh->nvary = vary.nvary;
   sh->nvarys = vary.nvarys;
   memcpy(sh->vary_comps, vary.vary_comps, sizeof(vary.vary_comps));
   memcpy(sh->vary_kind, vary.vary_kind, sizeof(vary.vary_kind));
   memcpy(sh->vary_loc, vary.vary_loc, sizeof(vary.vary_loc));
   sh->frag_z = vary.frag_z;
   sh->reads_z = vary.reads_z;
   sh->reads_w = vary.reads_w;
   sh->pntc = vary.pntc;
   sh->discards = nir->info.stage == MESA_SHADER_FRAGMENT &&
                  (gl_fs ? gl_fs : nir)->info.fs.uses_discard;
   sh->reads_fb = nir->info.stage == MESA_SHADER_FRAGMENT &&
                  ((gl_fs ? gl_fs : nir)->info.fs.uses_fbfetch_output ||
                   (gl_fs ? gl_fs : nir)->info.outputs_read);
   sh->writes_z = nir->info.stage == MESA_SHADER_FRAGMENT &&
                  ((gl_fs ? gl_fs : nir)->info.outputs_written &
                   BITFIELD64_BIT(FRAG_RESULT_DEPTH));
   sh->ntex = ntex;
   sh->gl_fs = gl_fs;
   sh->ul = gl_fs ? xd_gl_uniform_layout(gl_fs) : (struct xd_uniform_layout){ 0, -1, -1, -1, -1, -1, -1, 0 };
   if (!xd_compile_gfx(pctx, nir, sh->reads_z, sh->reads_w, NULL, &sh->code, &sh->size,
                       &sh->chunks)) {
      ralloc_free(gl_fs);
      FREE(sh);
      return NULL;
   }
   return sh;
}

static void
xd_delete_gfx_state(struct pipe_context *pctx, void *cso)
{
   struct xd_context *ctx = xd_context(pctx);
   struct xd_gfx_shader *sh = cso;

   /* recorded draws may still use it */
   xd_draw_flush(ctx);
   if (ctx->vs == sh)
      ctx->vs = NULL;
   if (ctx->fs == sh)
      ctx->fs = NULL;
   xd_bo_destroy(xd_dev(pctx), sh->code);
   for (unsigned i = 0; i < sh->nvariants; ++i)
      xd_bo_destroy(xd_dev(pctx), sh->variants[i].code);
   for (unsigned i = 0; i < sh->nfs_variants; ++i)
      xd_bo_destroy(xd_dev(pctx), sh->fs_variants[i].code);
   ralloc_free(sh->gl_nir);
   ralloc_free(sh->gl_fs);
   FREE(sh);
}

static void
xd_bind_vs_state(struct pipe_context *pctx, void *cso)
{
   xd_context(pctx)->vs = cso;
}

static void
xd_bind_fs_state(struct pipe_context *pctx, void *cso)
{
   xd_context(pctx)->fs = cso;
}

/* ---- fixed-function state ---- */

/* the rasterizer state: the bits first (cull, provoking vertex,
 * scissor), then the polygon offset */
struct xd_rasterizer {
   unsigned bits;
   uint8_t line_width; /* ISPA's point/line width: 4.4 fixed point minus one */
   bool offset_tri;
   float offset[3];
};

/*
 * PPP_CTRL bits 0-1, the cull mode (Orchard's A10 notes): the lab culled
 * the back faces of a cube with counter-clockwise fronts with 1, so 1 culls
 * clockwise triangles; 2 (counter-clockwise) and 3 (both) by analogy, not
 * checked on the GPU yet.
 */
static void *
xd_create_rasterizer_state(struct pipe_context *pctx, const struct pipe_rasterizer_state *rs)
{
   struct xd_rasterizer *r = CALLOC_STRUCT(xd_rasterizer);
   unsigned *cull = &r->bits;
   bool cw_is_back = rs->front_ccw;

   if (rs->cull_face == PIPE_FACE_NONE)
      *cull = 0;
   else if (rs->cull_face == PIPE_FACE_FRONT_AND_BACK)
      *cull = 3;
   else
      *cull = (rs->cull_face == PIPE_FACE_BACK) == cw_is_back ? 1 : 2;
   /* the provoking vertex for flat varyings: GL's last unless asked */
   *cull |= rs->flatshade_first ? 0 : 1 << 8;
   *cull |= rs->scissor ? 1 << 9 : 0;
   *cull |= rs->front_ccw ? 1 << 10 : 0;
   *cull |= rs->sprite_coord_mode == PIPE_SPRITE_COORD_UPPER_LEFT ? 1 << 11 : 0;
   *cull |= rs->rasterizer_discard ? 1 << 12 : 0;
   *cull |= rs->clip_halfz ? 1 << 13 : 0;
   r->offset_tri = rs->offset_tri && (rs->offset_units != 0.0f || rs->offset_scale != 0.0f);
   /* lines: their width in ISPA bits 8-15 (iOS's 0x0f: one pixel), up to
    * 16 pixels */
   r->line_width = (uint8_t)CLAMP((int)(rs->line_width * 16.0f + 0.5f) - 1, 0, 255);
   r->offset[0] = rs->offset_units;
   r->offset[1] = rs->offset_scale;
   r->offset[2] = rs->offset_clamp;
   return r;
}

static void
xd_bind_rasterizer_state(struct pipe_context *pctx, void *cso)
{
   const struct xd_rasterizer *r = cso;
   unsigned v = r ? r->bits : 0;

   xd_context(pctx)->cull = v & 3;
   xd_context(pctx)->flat_last = v >> 8 & 1;
   xd_context(pctx)->scissor_enable = v >> 9 & 1;
   xd_context(pctx)->front_ccw = v >> 10 & 1;
   xd_context(pctx)->sprite_upper_left = v >> 11 & 1;
   xd_context(pctx)->rast_discard = v >> 12 & 1;
   xd_context(pctx)->clip_halfz = v >> 13 & 1;
   xd_context(pctx)->offset_tri = r && r->offset_tri;
   xd_context(pctx)->line_width = r ? r->line_width : 0x0f;
   if (r)
      memcpy(xd_context(pctx)->offset, r->offset, sizeof(r->offset));
}

static void
xd_delete_state(struct pipe_context *pctx, void *cso)
{
   FREE(cso);
}

/* ---- textures and samplers (xd_texture.c) ---- */

static struct pipe_sampler_view *
xd_create_sampler_view(struct pipe_context *pctx, struct pipe_resource *tex,
                       const struct pipe_sampler_view *templ)
{
   struct xd_resource *res = xd_resource(tex);
   const bool zs = tex->target == PIPE_TEXTURE_2D && xd_format_depth(tex->format) && !res->twiddled;
   const struct xd_tex_format *f = zs ? xd_tex_format_zs(res) : xd_tex_format(templ->format);
   struct xd_sampler_view *v;

   if (!f || tex->target != templ->target ||
       (tex->target != PIPE_TEXTURE_2D && tex->target != PIPE_TEXTURE_CUBE &&
        tex->target != PIPE_TEXTURE_2D_ARRAY && tex->target != PIPE_TEXTURE_3D) ||
       (!zs && f->bpp != util_format_get_blocksize(tex->format) &&
        !(xd_format_depth(tex->format) && res->twiddled)) ||
       (!zs && !res->twiddled && (res->stride & 15))) {
      mesa_loge("xdroid: a view of %s as %s (target %u) is not supported yet",
                util_format_name(tex->format), util_format_name(templ->format), templ->target);
      return NULL;
   }
   v = CALLOC_STRUCT(xd_sampler_view);
   if (!v)
      return NULL;
   v->base = *templ;
   v->base.reference.count = 1;
   v->base.texture = NULL;
   pipe_resource_reference(&v->base.texture, tex);
   v->base.context = pctx;
   /* a layered texture from a base level above 0 or to a max level below
    * its last: its own copy of those levels (xd_sampler_view.shadow; the
    * sampler's lod clamp left 17 pixels of texture.mipmap.cube.max_level
    * on another level) */
   const unsigned b = MIN2(templ->u.tex.first_level, tex->last_level);
   if (res->twiddled && tex->target != PIPE_TEXTURE_2D &&
       (b > 0 || templ->u.tex.last_level < tex->last_level)) {
      struct pipe_resource t = *tex;
      t.width0 = u_minify(tex->width0, b);
      t.height0 = u_minify(tex->height0, b);
      if (tex->target == PIPE_TEXTURE_3D)
         t.depth0 = u_minify(tex->depth0, b);
      t.last_level = MAX2(MIN2(templ->u.tex.last_level, tex->last_level), b) - b;
      t.bind = PIPE_BIND_SAMPLER_VIEW;
      v->shadow = pctx->screen->resource_create(pctx->screen, &t);
      v->shadow_seq = res->seq - 1;
   }
   /* the view's swizzle over the format's (the components' order in memory) */
   const struct util_format_description *desc = util_format_description(templ->format);
   const unsigned char vs[4] = { templ->swizzle_r, templ->swizzle_g, templ->swizzle_b,
                                 templ->swizzle_a };
   for (unsigned c = 0; c < 4; ++c) {
      unsigned s = vs[c] <= PIPE_SWIZZLE_W ? desc->swizzle[vs[c]] : vs[c];
      if (zs) /* the depth plane's channel 0; nothing else to read (stencil: 0) */
         s = vs[c] == PIPE_SWIZZLE_X ? 0 : vs[c] == PIPE_SWIZZLE_W || vs[c] == PIPE_SWIZZLE_1
                                               ? PIPE_SWIZZLE_1 : PIPE_SWIZZLE_0;
      v->swizzle[c] = s == PIPE_SWIZZLE_0 ? 5 : s == PIPE_SWIZZLE_1 ? 4 : s;
   }
   return &v->base;
}

static void
xd_sampler_view_destroy(struct pipe_context *pctx, struct pipe_sampler_view *v)
{
   pipe_resource_reference(&((struct xd_sampler_view *)v)->shadow, NULL);
   pipe_resource_reference(&v->texture, NULL);
   FREE(v);
}

/* a view's levels copied again where its texture changed (before a draw
 * records anything: the maps may run the pass) */
static void
xd_refresh_shadow(struct pipe_context *pctx, struct pipe_sampler_view *pv)
{
   struct xd_sampler_view *v = (struct xd_sampler_view *)pv;
   struct pipe_resource *src = pv ? pv->texture : NULL;
   if (!v || !v->shadow || v->shadow_seq == xd_resource(src)->seq)
      return;
   const unsigned b = MIN2(pv->u.tex.first_level, src->last_level);
   struct pipe_resource *dst = v->shadow;
   const unsigned bpp = util_format_get_blocksize(dst->format);
   for (unsigned l = 0; l <= dst->last_level; ++l) {
      const unsigned w = u_minify(dst->width0, l), h = u_minify(dst->height0, l);
      const unsigned layers = dst->target == PIPE_TEXTURE_3D ? u_minify(dst->depth0, l)
                              : dst->target == PIPE_TEXTURE_CUBE ? 6 : MAX2(dst->array_size, 1);
      for (unsigned z = 0; z < layers; ++z) {
         struct pipe_box box;
         struct pipe_transfer *st, *dt;
         u_box_2d_zslice(0, 0, z, w, h, &box);
         const uint8_t *s = pctx->texture_map(pctx, src, b + l, PIPE_MAP_READ, &box, &st);
         uint8_t *d = s ? pctx->texture_map(pctx, dst, l, PIPE_MAP_WRITE, &box, &dt) : NULL;
         for (unsigned y = 0; d && y < h; ++y)
            memcpy(d + (size_t)y * dt->stride, s + (size_t)y * st->stride, (size_t)w * bpp);
         if (d)
            pctx->texture_unmap(pctx, dt);
         if (s)
            pctx->texture_unmap(pctx, st);
      }
   }
   v->shadow_seq = xd_resource(src)->seq;
}

/* the view a draw samples: the copy's, from its level 0 */
static const struct xd_sampler_view *
xd_draw_view(struct pipe_sampler_view *pv, struct xd_sampler_view *tmp)
{
   struct xd_sampler_view *v = (struct xd_sampler_view *)pv;
   if (!v->shadow)
      return v;
   *tmp = *v;
   tmp->base.texture = v->shadow;
   tmp->base.u.tex.first_level = 0;
   tmp->base.u.tex.last_level = v->shadow->last_level;
   tmp->shadow = NULL;
   return tmp;
}

static void
xd_set_sampler_views(struct pipe_context *pctx, mesa_shader_stage shader, unsigned start,
                     unsigned num, unsigned unbind_trailing, struct pipe_sampler_view **views)
{
   struct xd_context *ctx = xd_context(pctx);

   /* fragment and vertex textures (iOS loads a vertex texture's state in
    * the vertex state program as the fragment one does) */
   struct pipe_sampler_view **v = shader == MESA_SHADER_FRAGMENT ? ctx->fs_views
                                  : shader == MESA_SHADER_VERTEX ? ctx->vs_views : NULL;
   if (!v)
      return;
   for (unsigned i = 0; i < num + unbind_trailing && start + i < XD_MAX_TEXTURES; ++i)
      pipe_sampler_view_reference(&v[start + i], i < num && views ? views[i] : NULL);
}

static void *
xd_create_sampler_state(struct pipe_context *pctx, const struct pipe_sampler_state *ss)
{
   uint64_t *w = MALLOC(sizeof(uint64_t));

   if (w)
      *w = xd_sampler_word(ss);
   return w;
}

static void
xd_bind_sampler_states(struct pipe_context *pctx, mesa_shader_stage shader, unsigned start,
                       unsigned num, void **samplers)
{
   uint64_t *w = shader == MESA_SHADER_FRAGMENT ? xd_context(pctx)->fs_samplers
                 : shader == MESA_SHADER_VERTEX ? xd_context(pctx)->vs_samplers : NULL;
   if (!w)
      return;
   for (unsigned i = 0; i < num && start + i < XD_MAX_TEXTURES; ++i)
      w[start + i] = samplers && samplers[i] ? *(uint64_t *)samplers[i] : 0;
}

/*
 * Whether the colour buffers need the client's tile programs (x-droid
 * kernel patch 0057, xd_rt.c): several of them, a gap before the first,
 * samples, or a format or layout the kernel's own programs do not store.
 * XD_DEBUG=allclient takes them for every pass the kernel's could do too.
 */
static bool
xd_needs_client(const struct xd_context *ctx, unsigned nbound, unsigned samples)
{
   const struct pipe_resource *t = ctx->cbuf[0].tex;

   if (xd_debug("allclient"))
      return true;
   return nbound > 1 || !t || samples > 1 || ctx->cbuf[0].format != t->format ||
          !xd_format_renderable(t->format) ||
          (xd_resource((struct pipe_resource *)t)->twiddled && !xd_format_rt_twiddled(t->format));
}

static void
xd_set_framebuffer_state(struct pipe_context *pctx, const struct pipe_framebuffer_state *fb)
{
   struct xd_context *ctx = xd_context(pctx);
   const unsigned nr = MIN2(fb->nr_cbufs, XD_MAX_RTS);
   bool changed = nr != ctx->nr_cbufs || fb->zsbuf.texture != ctx->zs;

   for (unsigned i = 0; i < XD_MAX_RTS && !changed; ++i) {
      const bool b = i < nr && fb->cbufs[i].texture;
      changed = (b ? fb->cbufs[i].texture : NULL) != ctx->cbuf[i].tex ||
                (b && (fb->cbufs[i].level != ctx->cbuf[i].level ||
                       fb->cbufs[i].first_layer != ctx->cbuf[i].layer ||
                       fb->cbufs[i].nr_samples != ctx->cbuf[i].samples ||
                       fb->cbufs[i].format != ctx->cbuf[i].format));
   }
   if (changed)
      xd_draw_flush(ctx);

   unsigned nbound = 0, samples = 1, last = 0;
   enum pipe_format fmt[XD_MAX_RTS];
   for (unsigned i = 0; i < XD_MAX_RTS; ++i) {
      const bool b = i < nr && fb->cbufs[i].texture;
      pipe_resource_reference(&ctx->cbuf[i].tex, b ? fb->cbufs[i].texture : NULL);
      ctx->cbuf[i].level = b ? fb->cbufs[i].level : 0;
      ctx->cbuf[i].layer = b ? fb->cbufs[i].first_layer : 0;
      ctx->cbuf[i].samples = b ? fb->cbufs[i].nr_samples : 0;
      ctx->cbuf[i].format = b ? fb->cbufs[i].format : PIPE_FORMAT_NONE;
      fmt[i] = ctx->cbuf[i].format;
      if (b) {
         nbound++;
         last = i + 1;
         /* EXT_multisampled_render_to_texture: the surface's samples on a
          * single-sampled texture; a pass keeps only the resolved image
          * anyway, which is that extension's rule */
         samples = MAX2(samples, MAX2(fb->cbufs[i].texture->nr_samples, fb->cbufs[i].nr_samples));
      }
   }
   ctx->nr_cbufs = nr;
   /* a depth-stencil texture rendered multisampled (the extension's second
    * version) has one sample stored per pixel: such passes run at that
    * count (correct, without antialiasing) */
   if (fb->zsbuf.texture && fb->zsbuf.nr_samples > MAX2(fb->zsbuf.texture->nr_samples, 1) &&
       samples > MAX2(fb->zsbuf.texture->nr_samples, 1)) {
      static bool once;
      if (!once)
         mesa_logw("xdroid: multisampled rendering into a single-sampled depth texture runs "
                   "at %u sample(s)", MAX2(fb->zsbuf.texture->nr_samples, 1));
      once = true;
      samples = MAX2(fb->zsbuf.texture->nr_samples, 1);
   }

   /* the client's tile programs: the layout, with fewer samples if the
    * tile buffer would not fit (the kernel's 32 KiB) */
   struct pipe_resource *t = NULL;
   unsigned level = 0, layer = 0;
   ctx->rt_client = false;
   ctx->rt_nofit = false;
   if (xd_dev(pctx)->client_programs && nbound && xd_needs_client(ctx, nbound, samples)) {
      const unsigned W = fb->width ? fb->width : 1, H = fb->height ? fb->height : 1;
      for (unsigned s = samples; s >= 1 && !ctx->rt_client; s /= 2)
         ctx->rt_client = xd_rt_layout_make(&ctx->rt, fmt, last, s, W, H);
      if (ctx->rt_client && ctx->rt.samples != samples)
         mesa_logw("xdroid: %u colour buffers at %u samples do not fit the tile buffer: %u "
                   "samples", nbound, samples, ctx->rt.samples);
      if (!ctx->rt_client) {
         mesa_loge("xdroid: these %u colour buffers do not fit the tile pixel (64 bytes) or "
                   "the kernel's tiles: their draws are dropped", nbound);
         ctx->rt_nofit = true;
      }
      for (unsigned i = 0; i < XD_MAX_RTS && ctx->rt_client && !t; ++i) {
         t = ctx->cbuf[i].tex;
         level = ctx->cbuf[i].level;
         layer = ctx->cbuf[i].layer;
      }
   } else if (nbound) {
      /* the kernel's programs: colour buffer 0 only */
      t = ctx->cbuf[0].tex;
      level = ctx->cbuf[0].level;
      layer = ctx->cbuf[0].layer;
      if (nbound > 1 || !t)
         mesa_loge("xdroid: %u colour buffers: the kernel stores colour buffer 0 only (patch "
                   "0057 for more)", nbound);
      /* a twiddled texture: a level (and cube face) the render job stores
       * into twiddled (kernel patch 0039), in its 8-bit RGBA formats */
      if (t && ((xd_resource(t)->twiddled && !xd_format_rt_twiddled(t->format)) ||
                !xd_format_renderable(t->format) || t->nr_samples > 1)) {
         mesa_loge("xdroid: rendering into a %s%s texture is not supported yet: its draws are "
                   "dropped", util_format_name(t->format), t->nr_samples > 1 ? " multisample" : "");
         t = NULL;
      }
   }
   util_copy_framebuffer_state(&ctx->fb_state, fb);
   pipe_resource_reference(&ctx->target, t);
   ctx->target_level = level;
   ctx->target_layer = layer;
   /* a twiddled depth texture (mipmapped, cube, array) has no depth plane
    * the render job could use: drawn without depth */
   if (fb->zsbuf.texture && xd_resource(fb->zsbuf.texture)->twiddled) {
      mesa_logw("xdroid: a mipmapped or layered depth texture as depth buffer: not supported");
      pipe_resource_reference(&ctx->zs, NULL);
   } else {
      pipe_resource_reference(&ctx->zs, fb->zsbuf.texture);
   }
   /* the depth test needs depth (a stencil-only buffer has none) */
   ctx->has_zs = ctx->zs && util_format_has_depth(util_format_description(ctx->zs->format));
}

static void
xd_clear(struct pipe_context *pctx, unsigned buffers, const struct pipe_scissor_state *scissor,
         const union pipe_color_union *color, double depth, unsigned stencil)
{
   struct xd_context *ctx = xd_context(pctx);

   if (xd_trace())
      fprintf(stderr, "xdroid: clear %#x: colour %g %g %g %g, depth %g, stencil %u%s\n", buffers,
              color->f[0], color->f[1], color->f[2], color->f[3], depth, stencil,
              ctx->draws.size ? " (after draws)" : "");
   if (!(buffers & (PIPE_CLEAR_COLOR | PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL)))
      return;
   for (unsigned i = 0; i < XD_MAX_RTS; ++i)   /* (views copying levels: xd_refresh_shadow) */
      if ((buffers & (PIPE_CLEAR_COLOR0 << i)) && ctx->cbuf[i].tex)
         xd_resource(ctx->cbuf[i].tex)->seq++;
   /* without the clear_scissored cap st/mesa draws scissored clears as
    * quads (the scissor test, GL's clip volume); none reach this */
   if (scissor)
      mesa_logw("xdroid: a scissored pipe clear: clearing everything");
   /* a clear starts a pass (the render job clears before its draws): the
    * pass so far runs first; the other buffer carries over (loaded) */
   if (ctx->draws.size)
      xd_draw_flush(ctx);
   ctx->zs_discard = false;
   if ((buffers & PIPE_CLEAR_DEPTH) && ctx->zs) {
      struct xd_resource *z = xd_resource(ctx->zs);

      z->depth_valid = false;     /* the next pass starts at this depth */
      z->depth_clear = z->depth16 ? (uint32_t)(CLAMP(depth, 0.0, 1.0) * 65535.0 + 0.5)
                                  : fui(depth);
   }
   if ((buffers & PIPE_CLEAR_STENCIL) && ctx->zs && xd_resource(ctx->zs)->stencil) {
      xd_resource(ctx->zs)->stencil_valid = false;
      xd_resource(ctx->zs)->stencil_clear = stencil & 0xff;
   }
   /* colour buffers that do not fit one pass's tile pixel together (GL's
    * eight attached, fewer drawn): each cleared on the CPU */
   if (ctx->rt_nofit && (buffers & PIPE_CLEAR_COLOR)) {
      for (unsigned i = 0; i < XD_MAX_RTS; ++i) {
         struct pipe_resource *t = ctx->cbuf[i].tex;
         if (!(buffers & (PIPE_CLEAR_COLOR0 << i)) || !t)
            continue;
         const enum pipe_format f = ctx->cbuf[i].format;
         const unsigned w = u_minify(t->width0, ctx->cbuf[i].level);
         const unsigned h = u_minify(t->height0, ctx->cbuf[i].level);
         const unsigned bpp = util_format_get_blocksize(f);
         struct pipe_box box;
         struct pipe_transfer *tr;
         uint8_t px[16];
         u_box_2d_zslice(0, 0, ctx->cbuf[i].layer, w, h, &box);
         util_format_pack_rgba(f, px, color->ui, 1);
         uint8_t *m = pctx->texture_map(pctx, t, ctx->cbuf[i].level, PIPE_MAP_WRITE, &box, &tr);
         if (!m)
            continue;
         for (unsigned y = 0; y < h; ++y)
            for (unsigned x = 0; x < w; ++x)
               memcpy(m + (size_t)y * tr->stride + x * bpp, px, bpp);
         pctx->texture_unmap(pctx, tr);
      }
      buffers &= ~PIPE_CLEAR_COLOR;
      if (!buffers)
         return;
   }
   /* the client's tile programs: each colour buffer cleared to the value
    * (floats, or integers for integer formats: the union's raw bits) */
   for (unsigned i = 0; i < XD_MAX_RTS; ++i) {
      if (buffers & (PIPE_CLEAR_COLOR0 << i)) {
         ctx->clear_mask |= 1u << i;
         memcpy(ctx->clear_color[i], color->ui, sizeof(ctx->clear_color[i]));
      }
   }
   if (!(buffers & PIPE_CLEAR_COLOR0))
      return;
   ctx->clear = true;
   for (unsigned i = 0; i < 4; ++i)
      ctx->clear_rgba[i] = fui(color->f[i]);
}

/* a query (the queries' code is at the end of this file) */
struct xd_query {
   unsigned type;
   uint64_t begin, result;
   /* occlusion: its result slot, draws recorded since begin, the pass
    * count (ctx->flush_seq) when the last of them was recorded */
   unsigned slot;
   bool used;
   uint64_t used_seq;
};

static bool
is_occlusion(unsigned type)
{
   return type == PIPE_QUERY_OCCLUSION_COUNTER || type == PIPE_QUERY_OCCLUSION_PREDICATE ||
          type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE;
}

static uint32_t
xd_query_ispctl(const struct xd_query *q)
{
   return 1u << 15 | (q->type != PIPE_QUERY_OCCLUSION_COUNTER ? 1u << 14 : 0) | q->slot;
}

static void
xd_query_mark_used(struct xd_context *ctx, struct xd_query *q)
{
   q->used = true;
   q->used_seq = ctx->flush_seq;
}

/* the pass writes this buffer (transform feedback): maps and later draws
 * that read it wait for the pass (xd_draw_writes) */
static void
pass_write(struct xd_context *ctx, struct pipe_resource *pres)
{
   util_dynarray_foreach(&ctx->pass_writes, struct pipe_resource *, r) {
      if (*r == pres)
         return;
   }
   struct pipe_resource *ref = NULL;
   pipe_resource_reference(&ref, pres);
   util_dynarray_append(&ctx->pass_writes, struct pipe_resource *, ref);
}

struct xd_so_target {
   struct pipe_stream_output_target base;
   unsigned filled;   /* bytes written from buffer_offset (resumed from here) */
};

/*
 * A draw's (one instance's) transform feedback block (xd_gl.h): each
 * buffer's address at its fill, and the vertices of the primitives that
 * fit in every buffer (GLES's draw validation refuses draws that do not
 * fit; the count keeps the buffers safe anyway). Advances the fills and
 * counts the primitives written. vpp 0: not capturing (count 0).
 */
static void
xfb_block(struct xd_context *ctx, uint8_t *blk, unsigned count, unsigned vpp)
{
   const struct xd_gfx_shader *vs = ctx->vs;
   unsigned prims = vpp ? count / vpp : 0;

   memset(blk, 0, XD_XFB_BLOCK);
   for (unsigned b = 0; b < XD_XFB_BUFFERS && prims; ++b) {
      if (!(vs->xfb_mask >> b & 1))
         continue;
      struct xd_so_target *t = b < ctx->num_so ? (struct xd_so_target *)ctx->so[b] : NULL;
      if (!t || !t->base.buffer) {
         prims = 0;
         break;
      }
      const unsigned room = t->base.buffer_size > t->filled ? t->base.buffer_size - t->filled : 0;
      prims = MIN2(prims, room / (vs->xfb_stride[b] * vpp));
   }
   for (unsigned b = 0; b < XD_XFB_BUFFERS && prims; ++b) {
      if (!(vs->xfb_mask >> b & 1))
         continue;
      struct xd_so_target *t = (struct xd_so_target *)ctx->so[b];
      const uint64_t va = xd_resource(t->base.buffer)->bo->va + t->base.buffer_offset + t->filled;
      memcpy(blk + 8 * b, &va, 8);
      t->filled += prims * vpp * vs->xfb_stride[b];
   }
   const uint32_t limit = prims * vpp;
   memcpy(blk + XD_XFB_LIMIT, &limit, 4);
   const uint64_t spare = ctx->xfb_spare ? xd_resource(ctx->xfb_spare)->bo->va : 0;
   memcpy(blk + XD_XFB_SPARE, &spare, 8);
   ctx->prims_emitted += prims;
}

static void
xd_draw_vbo(struct pipe_context *pctx, const struct pipe_draw_info *info, unsigned drawid_offset,
            const struct pipe_draw_indirect_info *indirect,
            const struct pipe_draw_start_count_bias *draws, unsigned num_draws)
{
   struct xd_context *ctx = xd_context(pctx);

   if (xd_trace())
      fprintf(stderr, "xdroid: draw_vbo: vs %p fs %p target %p, mode %u, %u draws, count %u\n",
              (void *)ctx->vs, (void *)ctx->fs, (void *)ctx->target, info->mode, num_draws,
              num_draws ? draws[0].count : 0);
   if (!ctx->vs || !ctx->fs || !ctx->target)
      return;
   ctx->zs_discard = false;   /* (this draw's depth and stencil are kept) */
   /* views with their own copy of a texture's levels: refreshed first;
    * then the draw counts as a write of its colour buffers */
   for (unsigned t = 0; t < XD_MAX_TEXTURES; ++t) {
      xd_refresh_shadow(pctx, ctx->fs_views[t]);
      xd_refresh_shadow(pctx, ctx->vs_views[t]);
   }
   for (unsigned i = 0; i < XD_MAX_RTS; ++i)
      if (ctx->cbuf[i].tex)
         xd_resource(ctx->cbuf[i].tex)->seq++;
   /* a buffer an earlier draw of the pass captured into (transform
    * feedback) and this one reads: that pass runs first */
   if (util_dynarray_num_elements(&ctx->pass_writes, struct pipe_resource *)) {
      bool reads = info->index_size && !info->has_user_indices &&
                   xd_draw_writes(ctx, info->index.resource);
      for (unsigned i = 0; i < ctx->num_vb && !reads; ++i)
         reads = !ctx->vb[i].is_user_buffer && xd_draw_writes(ctx, ctx->vb[i].buffer.resource);
      for (unsigned s = MESA_SHADER_VERTEX; s <= MESA_SHADER_FRAGMENT && !reads; ++s)
         for (unsigned i = 1; i < XD_MAX_UBOS && !reads; ++i)
            reads = xd_draw_writes(ctx, ctx->ubo[s][i].res);
      if (reads)
         xd_draw_flush(ctx);
   }
   /* a triangle strip with flat varyings from the last vertex (GL's): the
    * hardware orders a strip's odd triangles so that the varying table's
    * third copy is not GL's last vertex there (rasterization.flatshading.
    * triangle_strip); as a triangle list with the provoking vertex kept
    * (u_primconvert), each triangle's third vertex is */
   if (info->mode == MESA_PRIM_TRIANGLE_STRIP && ctx->flat_last && ctx->primconvert && !indirect) {
      bool flat = false;
      for (unsigned i = 0; i < ctx->fs->nvarys; ++i)
         flat |= ctx->fs->vary_kind[i] == 1;
      if (flat) {
         util_primconvert_save_flatshade_first(ctx->primconvert, false);
         util_primconvert_draw_vbo(ctx->primconvert, info, drawid_offset, NULL, draws, num_draws);
         return;
      }
   }
   /*
    * Primitive restart in strips with 16- and 32-bit indices: a hardware
    * index list (docs/G10-GLES3-FACTS.md section 5: Rogue's INDEX_LIST0
    * with the index address and size; the vertex shader's r5 is the
    * index) with VDM_STATE0's cut index, as iOS sets it before every
    * indexed draw (Metal restarts only strips). Restart in other
    * primitives is split on the CPU, 8-bit indices too (Rogue's B8, not
    * seen from iOS).
    *
    * Other indexed draws keep the vertex shader reading its index: index
    * lists also reuse shaded vertices, but pixels exactly on the edge two
    * triangles share then belong to the other triangle (dEQP's
    * texture.mipmap.*.projected, 25 pixels on a quad's diagonal where the
    * level changes; nothing else of 6761 cases differed). XD_DEBUG=hwidx
    * takes index lists for every 16- and 32-bit indexed draw, nohwidx for
    * none.
    */
   const bool strip_restart = info->primitive_restart && (info->mode == MESA_PRIM_LINE_STRIP ||
                                                          info->mode == MESA_PRIM_TRIANGLE_STRIP);
   const bool hw_index = info->index_size >= 2 && ctx->vs->gl_nir && !xd_debug("nohwidx") &&
                         (strip_restart || xd_debug("hwidx"));
   const bool hw_restart = hw_index && strip_restart;
   if (info->primitive_restart && info->index_size && !indirect && !hw_restart) {
      for (unsigned i = 0; i < num_draws; ++i)
         util_draw_vbo_without_prim_restart(pctx, info, drawid_offset + i, NULL, &draws[i]);
      return;
   }
   /*
    * The tiler's parameter memory (48 MiB) holds a pass's vertices and tile
    * lists; past it the tiler stalls (the render job sets up no partial
    * renders): Skia's longpathdash GM, 1025 draws and 4.7 million vertices
    * in one pass, hung the GPU. A pass ends before a draw would take it past
    * XD_PASS_WORDS of vertex outputs (position, the varyings, a point
    * size: 16 vec4 varyings make a vertex 69 words); the next one loads the
    * target, depth and stencil.
    */
   uint64_t nwords = 0;
   for (unsigned i = 0; i < num_draws; ++i)
      nwords += draws[i].count;
   nwords *= MAX2(16, 5 + (ctx->fs ? ctx->fs->nvary : 0));
   /* the hardware's instances (docs/G10-GLES3-FACTS.md section 5: the
    * index list's instance count, gl_InstanceID in r6): every instance's
    * vertices count; an instanced draw past the budget goes in parts of
    * whole instances, each part's first instance pushed (ul.inst) */
   const bool hw_inst = ctx->vs->gl_nir && !xd_debug("noinst");
   if (hw_inst && info->instance_count > 1 && !indirect) {
      const uint64_t per = MAX2(nwords, 1);
      if (per * info->instance_count > XD_PASS_WORDS) {
         const unsigned part = MAX2(XD_PASS_WORDS / per, 1);
         struct pipe_draw_info pi = *info;
         const unsigned base = ctx->inst_base;
         for (unsigned first = 0; first < info->instance_count; first += part) {
            pi.instance_count = MIN2(part, info->instance_count - first);
            ctx->inst_base = base + first;
            xd_draw_vbo(pctx, &pi, drawid_offset, NULL, draws, num_draws);
         }
         ctx->inst_base = base;
         return;
      }
      nwords *= info->instance_count;
   }
   if (ctx->draws.size && ctx->pass_vertices + nwords > XD_PASS_WORDS)
      xd_draw_flush(ctx);
   ctx->pass_vertices += nwords;
   /*
    * The primitive (Rogue's VDM topology in the index list, bits 8-11, and
    * ISPA's object type, bits 28-31, as Mesa's PowerVR driver sets them:
    * points are 01UV sprites, lines lines), one pixel wide (ISPA's 0x0f, 4.4
    * fixed point minus one: GLES 2's aliased minimum). OpenGL shaders only:
    * the lab's vertex shaders count triangles.
    */
   static const struct { int8_t topo; uint8_t obj, min; } prims[MESA_PRIM_COUNT] = {
      [MESA_PRIM_POINTS] = { 0, 4, 1 },        [MESA_PRIM_LINES] = { 1, 1, 2 },
      [MESA_PRIM_LINE_LOOP] = { 5, 1, 2 },     [MESA_PRIM_LINE_STRIP] = { 3, 1, 2 },
      [MESA_PRIM_TRIANGLES] = { 6, 0, 3 },     [MESA_PRIM_TRIANGLE_STRIP] = { 9, 0, 3 },
      [MESA_PRIM_TRIANGLE_FAN] = { 11, 0, 3 },
   };
   const bool prim_ok = info->mode < MESA_PRIM_COUNT &&
                        (info->mode == MESA_PRIM_TRIANGLES ||
                         (ctx->vs->gl_nir && (prims[info->mode].min != 0)));
   if (indirect || !prim_ok || (info->instance_count > 1 && !ctx->vs->gl_nir) ||
       (info->primitive_restart && !hw_restart) || (info->index_size && !ctx->vs->gl_nir)) {
      mesa_loge("xdroid: draw not supported yet: indirect %d, mode %u, instances %u, restart %d, "
                "indexed %u (indexed draws: OpenGL vertex shaders only)", indirect != NULL,
                info->mode, info->instance_count, info->primitive_restart, info->index_size);
      return;
   }
   /* OpenGL vertex shaders: every fragment varying from a vertex output of
    * the same location and size; outputs the fragment shader does not
    * read are dropped from the vertex variant (fs_locs). Others: equal. */
   bool vary_ok = true;
   if (ctx->vs->gl_nir) {
      for (unsigned i = 0; i < ctx->fs->nvarys && vary_ok; ++i) {
         unsigned j = 0;
         while (j < ctx->vs->nvarys && ctx->vs->vary_loc[j] != ctx->fs->vary_loc[i])
            ++j;
         vary_ok = j < ctx->vs->nvarys && ctx->vs->vary_comps[j] == ctx->fs->vary_comps[i];
      }
   } else {
      vary_ok = ctx->vs->nvarys == ctx->fs->nvarys &&
                !memcmp(ctx->vs->vary_comps, ctx->fs->vary_comps, ctx->vs->nvarys) &&
                !memcmp(ctx->vs->vary_kind, ctx->fs->vary_kind, ctx->vs->nvarys);
   }
   if (!vary_ok) {
      mesa_loge("xdroid: the vertex shader's %u varyings (%u components) differ from the "
                "fragment shader's %u (%u)", ctx->vs->nvarys, ctx->vs->nvary, ctx->fs->nvarys,
                ctx->fs->nvary);
      return;
   }
   for (unsigned t = 0; t < ctx->fs->ntex; ++t) {
      if (!ctx->fs_views[t]) {
         mesa_loge("xdroid: the fragment shader samples texture %u, but none is bound", t);
         return;
      }
   }
   for (unsigned t = 0; t < ctx->vs->ntex; ++t) {
      if (!ctx->vs_views[t]) {
         mesa_loge("xdroid: the vertex shader samples texture %u, but none is bound", t);
         return;
      }
   }

   /*
    * An OpenGL vertex shader: its variant for the bound vertex layout and
    * index size; push constants = the draw block (index buffer, first
    * vertex or index, base vertex), the attributes' addresses and strides,
    * then the uniforms (xd_gl.c)
    */
   /*
    * Transform feedback (docs/MESA-G10.md "OpenGL ES 3.0"): the vertex
    * shader stores what it captures (xd_gl.c), vertex k of the draw at the
    * buffers' vertex k. OpenGL ES 3.0 captures DrawArrays of points, lines
    * and triangles only; others are drawn without capturing.
    */
   unsigned xfb_vpp = 0;   /* vertices per captured primitive, 0: not capturing */
   if (ctx->num_so && ctx->vs->gl_nir && ctx->vs->xfb_mask && ctx->vs->ul.xfb >= 0) {
      xfb_vpp = info->index_size ? 0 : info->mode == MESA_PRIM_POINTS ? 1
                : info->mode == MESA_PRIM_LINES ? 2 : info->mode == MESA_PRIM_TRIANGLES ? 3 : 0;
      if (!xfb_vpp)
         mesa_loge("xdroid: transform feedback of mode %u%s not supported: not captured",
                   info->mode, info->index_size ? ", indexed" : "");
      if (xfb_vpp && !ctx->xfb_spare)
         ctx->xfb_spare = pipe_buffer_create(pctx->screen, PIPE_BIND_STREAM_OUTPUT,
                                             PIPE_USAGE_DEFAULT, XD_XFB_SPARE_SIZE);
      if (!ctx->xfb_spare)
         xfb_vpp = 0;
      else if (xfb_vpp)
         pass_buffer(ctx, ctx->xfb_spare);
      for (unsigned b = 0; b < XD_XFB_BUFFERS && xfb_vpp; ++b) {
         if ((ctx->vs->xfb_mask >> b & 1) && b < ctx->num_so && ctx->so[b]) {
            pass_buffer(ctx, ctx->so[b]->buffer);
            pass_write(ctx, ctx->so[b]->buffer);
         }
      }
   }
   for (unsigned i = 0; i < num_draws; ++i)
      ctx->prims_generated += (uint64_t)u_decomposed_prims_for_vertices(info->mode, draws[i].count) *
                              info->instance_count;

   uint64_t vs_code_va = ctx->vs->code ? ctx->vs->code->va : 0;
   unsigned vs_chunks = ctx->vs->chunks;
   uint8_t attrs[16 * 16] = {0};
   unsigned divisor[16] = {0};   /* per-instance attributes' divisors */
   unsigned n = ctx->vs->gl_attribs;
   if (ctx->vs->gl_nir) {
      struct xd_vertex_layout vl;

      memset(&vl, 0, sizeof(vl));
      vl.count = n;
      vl.index_size = hw_index ? 0 : info->index_size;
      vl.points = info->mode == MESA_PRIM_POINTS;
      vl.xfb = xfb_vpp != 0;
      vl.halfz = ctx->clip_halfz;
      vl.hw_inst = hw_inst;
      for (unsigned i = 0; i < ctx->fs->nvarys && i < XD_GL_MAX_VARYINGS; ++i) {
         vl.vary_kind[i] = ctx->fs->vary_kind[i];
         vl.fs_locs |= 1ull << (ctx->fs->vary_loc[i] & 63);
      }
      if (!ctx->ve || ctx->ve->count < n) {
         mesa_loge("xdroid: vertex layout missing (elements %u, attributes %u)",
                   ctx->ve ? ctx->ve->count : 0, n);
         return;
      }
      for (unsigned a = 0; a < n; ++a) {
         const struct pipe_vertex_element *e = &ctx->ve->e[a];
         const struct pipe_vertex_buffer *b = &ctx->vb[e->vertex_buffer_index];
         uint64_t addr;
         uint32_t stride = e->src_stride;

         vl.format[a] = (enum pipe_format)e->src_format;
         if (!xd_gl_vertex_format_supported(vl.format[a]) ||
             e->vertex_buffer_index >= ctx->num_vb || b->is_user_buffer || !b->buffer.resource) {
            mesa_loge("xdroid: vertex attribute %u (%s) not supported yet", a,
                      util_format_name(vl.format[a]));
            return;
         }
         addr = xd_resource(b->buffer.resource)->bo->va + b->buffer_offset + e->src_offset;
         if ((addr | stride) & 3)
            vl.unaligned |= 1u << a;
         if (e->instance_divisor) {
            vl.per_instance |= 1u << a;
            divisor[a] = e->instance_divisor;
            if (hw_inst)
               vl.divisor[a] = e->instance_divisor;
         }
         if (xd_trace() && xd_resource(b->buffer.resource)->bo->map) {
            /* the first two vertices' (or instances') words as floats */
            const float *f = (const float *)((const uint8_t *)xd_resource(b->buffer.resource)->bo->map +
                                             b->buffer_offset + e->src_offset +
                                             (uint64_t)(e->instance_divisor ? info->start_instance
                                                                            : draws[0].start) *
                                                stride);
            fprintf(stderr, "xdroid: attribute %u at %#" PRIx64 " (stride %u, %s%s): %g %g %g %g | "
                    "%g %g %g %g\n", a, addr, stride, util_format_short_name(e->src_format),
                    e->instance_divisor ? ", per instance" : "", f[0], f[1], f[2], f[3],
                    f[stride / 4], f[stride / 4 + 1], f[stride / 4 + 2], f[stride / 4 + 3]);
         }
         pass_buffer(ctx, b->buffer.resource);
         memcpy(attrs + 16 * a, &addr, 8);
         memcpy(attrs + 16 * a + 8, &stride, 4);
      }
      struct xd_variant *v = xd_gl_variant(pctx, ctx->vs, &vl);
      if (!v)
         return;
      vs_code_va = v->code->va;
      vs_chunks = v->chunks;
   }

   /*
    * Blending is fragment code (xd_gl.c): a GL fragment shader's variant
    * for colour buffer 0's blend state, its draws translucent (ISPA pass
    * type 1, as Orchard found on the A10: they read the tile)
    */
   uint64_t fs_code_va = ctx->fs->code->va;
   unsigned fs_chunks = ctx->fs->chunks;
   uint8_t fs58 = FS58[1];
   struct xd_blend_key bk;
   const struct pipe_rt_blend_state *rb = ctx->blend ? &ctx->blend->rt[0] : NULL;
   bool translucent = ctx->fs && ctx->fs->reads_fb;

   memset(&bk, 0, sizeof(bk));
   if (ctx->rt_client) {
      /*
       * The client's tile programs: a variant for the pass's attachments
       * (formats, tile offsets) and each one's blend state (gallium's rt[i]
       * with independent blending, else rt[0] for all)
       */
      const struct xd_rt_layout *l = &ctx->rt;
      bk.rt_count = l->nr;
      for (unsigned i = 0; i < l->nr; ++i) {
         bk.rt_format[i] = l->F[i];
         bk.rt_offset[i] = l->offset[i];
         bk.rt_comps[i] = l->comps[i];
         bk.rt_int[i] = l->integer[i];
         bk.rt_pack[i] = l->pack[i];
         bk.rt_pformat[i] = l->format[i];
         const struct pipe_rt_blend_state *b =
            !ctx->blend ? NULL : ctx->blend->independent_blend_enable ? &ctx->blend->rt[i]
                                                                       : &ctx->blend->rt[0];
         if (!l->comps[i] || !b || (!b->blend_enable && b->colormask == 0xf))
            continue;
         bk.on = bk.rt[i].on = true;
         bk.rt[i].rgb_func = b->blend_enable ? b->rgb_func : PIPE_BLEND_ADD;
         bk.rt[i].rgb_src = b->blend_enable ? b->rgb_src_factor : PIPE_BLENDFACTOR_ONE;
         bk.rt[i].rgb_dst = b->blend_enable ? b->rgb_dst_factor : PIPE_BLENDFACTOR_ZERO;
         bk.rt[i].alpha_func = b->blend_enable ? b->alpha_func : PIPE_BLEND_ADD;
         bk.rt[i].alpha_src = b->blend_enable ? b->alpha_src_factor : PIPE_BLENDFACTOR_ONE;
         bk.rt[i].alpha_dst = b->blend_enable ? b->alpha_dst_factor : PIPE_BLENDFACTOR_ZERO;
         bk.rt[i].colormask = b->colormask;
         unsigned f[4] = { bk.rt[i].rgb_src, bk.rt[i].rgb_dst, bk.rt[i].alpha_src,
                           bk.rt[i].alpha_dst };
         for (unsigned k = 0; k < 4; ++k)
            if (f[k] == PIPE_BLENDFACTOR_CONST_COLOR || f[k] == PIPE_BLENDFACTOR_CONST_ALPHA ||
                f[k] == PIPE_BLENDFACTOR_INV_CONST_COLOR || f[k] == PIPE_BLENDFACTOR_INV_CONST_ALPHA)
               memcpy(bk.color, ctx->blend_color, sizeof(bk.color));
      }
      if (ctx->blend && ctx->blend->logicop_enable)
         mesa_logw("xdroid: logic ops not supported yet: ignored");
      /* multisampled: blending, colour masks, alpha to coverage and the
       * sample mask per sample (xd_gl.c lower_blend_rt), translucent */
      if (l->samples > 1) {
         const unsigned all = (1u << l->samples) - 1;
         const bool a2c = ctx->blend && ctx->blend->alpha_to_coverage;
         if (bk.on || a2c || (ctx->sample_mask & all) != all) {
            bk.samples = l->samples;
            bk.smask = ctx->sample_mask & all;
            bk.a2c = a2c;
            translucent = true;
         }
      }
      if (ctx->fs->gl_fs) {
         if (!xd_gl_fs_variant(pctx, ctx->fs, &bk, &fs_code_va, &fs_chunks, &fs58))
            return;
         translucent |= bk.on;
      } else if (l->nr != 1 || l->F[0] != 4 || l->offset[0]) {
         mesa_loge("xdroid: these colour buffers: OpenGL fragment shaders only so far");
         return;
      }
   } else if (rb && (rb->blend_enable || rb->colormask != 0xf)) {
      bk.on = true;
      bk.rgb_func = rb->blend_enable ? rb->rgb_func : PIPE_BLEND_ADD;
      bk.rgb_src = rb->blend_enable ? rb->rgb_src_factor : PIPE_BLENDFACTOR_ONE;
      bk.rgb_dst = rb->blend_enable ? rb->rgb_dst_factor : PIPE_BLENDFACTOR_ZERO;
      bk.alpha_func = rb->blend_enable ? rb->alpha_func : PIPE_BLEND_ADD;
      bk.alpha_src = rb->blend_enable ? rb->alpha_src_factor : PIPE_BLENDFACTOR_ONE;
      bk.alpha_dst = rb->blend_enable ? rb->alpha_dst_factor : PIPE_BLENDFACTOR_ZERO;
      bk.colormask = rb->colormask;
      bk.format = ctx->target->format;
      unsigned f[4] = { bk.rgb_src, bk.rgb_dst, bk.alpha_src, bk.alpha_dst };
      for (unsigned k = 0; k < 4; ++k)
         if (f[k] == PIPE_BLENDFACTOR_CONST_COLOR || f[k] == PIPE_BLENDFACTOR_CONST_ALPHA ||
             f[k] == PIPE_BLENDFACTOR_INV_CONST_COLOR || f[k] == PIPE_BLENDFACTOR_INV_CONST_ALPHA)
            memcpy(bk.color, ctx->blend_color, sizeof(bk.color));
      if (ctx->blend->logicop_enable)
         mesa_logw("xdroid: logic ops not supported yet: ignored");
   }
   /* a 16-bit packed target: the shader packs its pixel (xd_gl.c), a
    * variant even without blending */
   if (!ctx->rt_client)
      bk.tile = xd_target_tile(ctx->target->format);
   if (bk.tile != XD_TILE_8)
      bk.format = ctx->target->format;
   if (ctx->rt_client) {
      /* (above) */
   } else if ((bk.on || bk.tile != XD_TILE_8) && ctx->fs->gl_fs) {
      if (!xd_gl_fs_variant(pctx, ctx->fs, &bk, &fs_code_va, &fs_chunks, &fs58))
         return;
      translucent |= bk.on;
   } else if (bk.tile != XD_TILE_8) {
      mesa_loge("xdroid: a 16-bit colour buffer: OpenGL fragment shaders only so far");
      return;
   } else if (bk.on) {
      mesa_logw("xdroid: blending: OpenGL fragment shaders only so far");
   }

   /* the depth test, in the tile (ISPA: compare mode bits 17-19 in
    * gallium's PIPE_FUNC order, which is Rogue's; depth write disable
    * bit 21; point/line width 0x0f as iOS's) */
   const struct pipe_depth_stencil_alpha_state *dsa = ctx->dsa;
   bool dtest = ctx->has_zs && dsa && dsa->depth_enabled;
   const bool lines = prims[info->mode].obj == 1;
   uint32_t ispa = (lines ? ctx->line_width : 0x0f) << 8 |
                   (dtest ? dsa->depth_func : PIPE_FUNC_ALWAYS) << 17 |
                   (dtest && dsa->depth_writemask ? 0 : 1u << 21) |
                   /* the pass type (bits 24-26): translucent for blending
                    * (a discard there selects the tile's colour, xd_gl.c);
                    * punch-through for an opaque shader that discards, as
                    * the PowerVR driver (measured: opaque, 0, and fast
                    * punch-through, 4, ignore the discard). A shader that
                    * writes the depth: punch-through with Rogue's
                    * dfbztestenable (bit 20), which tests the shader's
                    * depth, as iOS draws a [[depth(any)]] pipeline (capture
                    * z-hi, 2026-11-28: ISPA 02120f00) */
                   (ctx->fs->writes_z ? 2u << 24 | 1u << 20 : translucent ? 1u << 24
                    : ctx->fs->discards ? 2u << 24 : 0) |
                   /* points: sprites, gl_PointCoord (0, 0) at the top
                    * left (01UV, as the PowerVR driver for Vulkan's origin)
                    * or bottom left (10UV) as st/mesa asks */
                   (uint32_t)(prims[info->mode].obj == 4 && !ctx->sprite_upper_left
                                 ? 2 : prims[info->mode].obj) << 28;

   /*
    * The stencil test (Rogue's ISPB, as iOS's: compare bits 25-27 in
    * PIPE_FUNC order, ops on stencil fail / depth fail / pass at 22, 19, 16,
    * read mask 8-15, write mask 0-7; the reference in ISPA's low byte;
    * ISPCTL's two-sided bit 19 with it). Gallium's ops in Rogue's order:
    * the wrapping ones and invert differ.
    */
   static const uint8_t sop[8] = { 0, 1, 2, 3, 4, 6, 7, 5 };
   uint32_t ispas[2] = { ispa, ispa }, ispbs[2] = { 0x0e000000, 0x0e000000 }, ispctl = 0x40000;
   /* ... and ISPCTL's validid (bits 26-31) 1 with it (iOS: 04000000) */
   if (ctx->fs->writes_z)
      ispctl |= 1u << 26;
   if (ctx->zs && xd_resource(ctx->zs)->stencil && dsa && dsa->stencil[0].enabled) {
      for (unsigned f = 0; f < 2; ++f) {
         /* the hardware's front words are for clockwise triangles (as
          * PPP_CTRL's cull mode and gl_FrontFacing see them): GL's front
          * state goes to the back words with counter-clockwise fronts, as
          * Mesa's PowerVR driver swaps them */
         const unsigned gf = ctx->front_ccw ? !f : f;
         const unsigned i = gf && dsa->stencil[1].enabled ? 1 : 0;
         const struct pipe_stencil_state *st = &dsa->stencil[i];
         unsigned ref = ctx->stencil_ref.ref_value[i];

         ispas[f] |= ref & 0xff;
         ispbs[f] = st->func << 25 | sop[st->fail_op] << 22 | sop[st->zfail_op] << 19 |
                    sop[st->zpass_op] << 16 | st->valuemask << 8 | st->writemask;
      }
      ispctl |= 1u << 19;
   }

   /* the rasterizer's discard (transform feedback without drawing): the
    * vertex shader runs, the depth test rejects every fragment, nothing
    * written (no depth or stencil update, opaque) */
   if (ctx->rast_discard) {
      for (unsigned f = 0; f < 2; ++f) {
         ispas[f] = (ispas[f] & ~(7u << 17 | 7u << 24 | 0xffu)) | PIPE_FUNC_NEVER << 17 | 1u << 21;
         ispbs[f] = 0x0e000000;
      }
      ispctl &= ~(1u << 19);
   }

   /* an active occlusion query: the visibility test into its slot (ISPCTL
    * visreg 0-13, visbool 14 for the Boolean kinds, vistest 15: iOS's
    * setVisibilityResultMode, docs/G10-GLES3-FACTS.md); the pass gives
    * the kernel the result buffer */
   if (ctx->oq && !ctx->oq_paused) {
      ispctl |= xd_query_ispctl(ctx->oq);
      xd_query_mark_used(ctx, ctx->oq);
      ctx->pass_oq = true;
      pass_write(ctx, ctx->oq_buf);
   }

   /*
    * The polygon offset (triangles only, GLES's GL_POLYGON_OFFSET_FILL):
    * Rogue's depth-bias entry, as Mesa's PowerVR driver and Orchard on the
    * A10 use it. The hardware adds constant * 2^(e - 23) (e: the
    * triangle's largest depth exponent, as for 32-bit float depth) plus
    * slope factor * the depth's slope. 16-bit depth is stored as unorm but
    * tested as floats in the tile: PowerVR's scale of 512, and at least 1,
    * so one unit still moves past a 16-bit step.
    */
   const struct xd_resource *zsr = ctx->zs ? xd_resource(ctx->zs) : NULL;
   const bool dbias = ctx->offset_tri && ctx->has_zs && zsr && prims[info->mode].obj == 0;
   float db_units = ctx->offset[0];
   if (dbias && zsr->depth16) {
      db_units *= 512.0f;
      if (db_units < 0.0f && db_units > -1.0f)
         db_units -= 1.0f;
      else if (db_units > 0.0f && db_units < 1.0f)
         db_units += 1.0f;
   }

   for (unsigned i = 0; i < num_draws; ++i) {
      struct xd_draw d = {
         .vs = ctx->vs, .fs = ctx->fs,
         .fs_code_va = fs_code_va, .fs_chunks = fs_chunks, .fs58 = fs58,
         .ispa = { ispas[0], ispas[1] }, .ispb = { ispbs[0], ispbs[1] }, .ispctl = ispctl,
         /* the viewport's z; for an OpenGL vertex shader, which moves z
          * from GL's -w..w to the hardware's 0..w (xd_gl.c), offset - scale
          * and twice the scale; under clip_halfz z stays and so does the
          * viewport */
         .depth = { ctx->has_viewport ? ctx->viewport.translate[2] -
                                           (ctx->vs->gl_nir && !ctx->clip_halfz
                                               ? ctx->viewport.scale[2] : 0.0f)
                                      : 0.0f,
                    ctx->has_viewport ? ctx->viewport.scale[2] *
                                           (ctx->vs->gl_nir && !ctx->clip_halfz ? 2.0f : 1.0f)
                                      : 1.0f },
         .vs_code_va = vs_code_va, .vs_chunks = vs_chunks,
         .count = draws[i].count, .flat_last = ctx->flat_last,
         .topo = prims[info->mode].topo,
         .psize = info->mode == MESA_PRIM_POINTS && ctx->vs->gl_nir,
         .scissor = ctx->scissor_enable,
         .dbias = dbias,
         .db = { db_units, ctx->offset[1], ctx->offset[2] },
         .sc = { ctx->scissor.minx, ctx->scissor.miny, ctx->scissor.maxx, ctx->scissor.maxy },
         .cull = prims[info->mode].obj ? 0 : ctx->cull, /* GL culls polygons only */
         .ntex = ctx->fs->ntex, .vntex = ctx->vs->ntex,
         .has_viewport = ctx->has_viewport,
         .vp = { ctx->viewport.translate[0], ctx->viewport.scale[0],
                 ctx->viewport.translate[1], ctx->viewport.scale[1] },
      };

      if (draws[i].count < prims[info->mode].min)
         continue;
      /* GL clips primitives to the viewport, the hardware to its guard
       * band only: the viewport's rectangle is the draw's scissor (with
       * GL's scissor, their intersection). Wide points too: dEQP's
       * reference clips their squares at the viewport. */
      if (ctx->has_viewport) {
         const float *t = ctx->viewport.translate, *sc = ctx->viewport.scale;
         unsigned v[4] = {
            (unsigned)CLAMP(floorf(t[0] - fabsf(sc[0])), 0.0f, 65535.0f),
            (unsigned)CLAMP(floorf(t[1] - fabsf(sc[1])), 0.0f, 65535.0f),
            (unsigned)CLAMP(ceilf(t[0] + fabsf(sc[0])), 0.0f, 65535.0f),
            (unsigned)CLAMP(ceilf(t[1] + fabsf(sc[1])), 0.0f, 65535.0f),
         };
         if (d.scissor) {
            v[0] = MAX2(v[0], d.sc[0]);
            v[1] = MAX2(v[1], d.sc[1]);
            v[2] = MAX2(MIN2(v[2], d.sc[2]), v[0]);
            v[3] = MAX2(MIN2(v[3], d.sc[3]), v[1]);
         }
         d.scissor = true;
         for (unsigned k = 0; k < 4; ++k)
            d.sc[k] = v[k];
      }
      /* the push constants are put together here, then kept in the
       * pass's draw data */
      uint8_t vdata[XD_PUSH_MAX], fdata[XD_PUSH_MAX];
      push_uniforms(ctx, ctx->vs, &ctx->cb[MESA_SHADER_VERTEX], vdata, &d.vcb.size,
                    &d.vcb.mem_ptr, &d.vcb.mem_off);
      push_uniforms(ctx, ctx->fs, &ctx->cb[MESA_SHADER_FRAGMENT], fdata, &d.fcb.size,
                    &d.fcb.mem_ptr, &d.fcb.mem_off);
      push_ubos(ctx, ctx->vs, MESA_SHADER_VERTEX, &d.vcb.ubo_ptr, &d.vcb.ubo_off, &d.vcb.size);
      push_ubos(ctx, ctx->fs, MESA_SHADER_FRAGMENT, &d.fcb.ubo_ptr, &d.fcb.ubo_off, &d.fcb.size);
      /* gl_FrontFacing: the hardware's front (sr62 clear) is a clockwise
       * triangle as PPP_CTRL's cull mode 1 sees it, the one GL calls back
       * with counter-clockwise fronts (xd_create_rasterizer_state);
       * points and lines are front */
      /* textureSize: the views' sizes from their base levels (vertex too) */
      for (unsigned t = 0; t < ctx->vs->ul.ntexq && ctx->vs->ul.texq >= 0; ++t) {
         uint32_t sz[4] = { 0 };
         if (t < XD_MAX_TEXTURES && ctx->vs_views[t])
            xd_view_size((struct xd_sampler_view *)ctx->vs_views[t], sz);
         memcpy(vdata + ctx->vs->ul.texq + 16 * t, sz, 16);
         d.vcb.size = MAX2(d.vcb.size, (unsigned)ctx->vs->ul.texq + 16 * (t + 1));
      }
      for (unsigned t = 0; t < ctx->fs->ul.ntexq && ctx->fs->ul.texq >= 0; ++t) {
         uint32_t sz[4] = { 0 };
         if (t < XD_MAX_TEXTURES && ctx->fs_views[t])
            xd_view_size((struct xd_sampler_view *)ctx->fs_views[t], sz);
         memcpy(fdata + ctx->fs->ul.texq + 16 * t, sz, 16);
         d.fcb.size = MAX2(d.fcb.size, (unsigned)ctx->fs->ul.texq + 16 * (t + 1));
      }
      if (ctx->fs->ul.face >= 0) {
         const uint32_t w = prims[info->mode].obj ? XD_FACE_ALWAYS
                                                  : ctx->front_ccw ? XD_FACE_SWAP : 0;
         memcpy(fdata + ctx->fs->ul.face, &w, 4);
         d.fcb.size = MAX2(d.fcb.size, (unsigned)ctx->fs->ul.face + 4);
      }
      if (ctx->vs->gl_nir) {
         uint8_t blk[16 + 16 * 16];
         uint64_t ib_va = 0;
         uint32_t first = draws[i].start;
         int32_t base = info->index_size ? draws[i].index_bias : 0;

         if (info->index_size) {
            struct pipe_resource *ib = NULL;
            unsigned off = 0;

            if (info->has_user_indices) {
               if (!util_upload_index_buffer(pctx, info, &draws[i], &ib, &off, 4))
                  continue;
            } else {
               pipe_resource_reference(&ib, info->index.resource);
            }
            ib_va = xd_resource(ib)->bo->va + off;
            pass_buffer(ctx, ib);
            pipe_resource_reference(&ib, NULL);
         }
         /* a hardware index list: from the first index; the shader's
          * vertex is r5 (the index) plus the base vertex (pushed as the
          * "first vertex") */
         if (hw_index) {
            d.ib_va = ib_va + (uint64_t)draws[i].start * info->index_size;
            d.index_size = info->index_size;
            d.restart = hw_restart;
            d.restart_index = info->index_size == 2 ? MIN2(info->restart_index, 0xffff)
                                                    : info->restart_index;
            if (!hw_restart)
               d.restart_index = info->index_size == 2 ? 0xffff : 0xffffffff;
            first = base;
            base = 0;
            ib_va = 0;
         }
         memcpy(blk, &ib_va, 8);
         memcpy(blk + 8, &first, 4);
         memcpy(blk + 12, &base, 4);
         memcpy(blk + 16, attrs, 16 * n);
         memcpy(vdata, blk, 16 + 16 * n); /* before the uniforms (push_uniforms) */
      } else if (draws[i].start) {
         continue; /* the hardware's index list counts from vertex 0 */
      }
      /* the textures' states and samplers into the draw data: fragment
       * ones, then the vertex shader's (slots 16 on) */
      uint64_t ts[2 * XD_MAX_TEXTURES * 4];
      unsigned nts = 0;
      for (unsigned stage = 0; stage < 2; ++stage) {
         const unsigned nt = stage ? d.vntex : d.ntex;
         struct pipe_sampler_view **views = stage ? ctx->vs_views : ctx->fs_views;
         const uint64_t *samplers = stage ? ctx->vs_samplers : ctx->fs_samplers;
         for (unsigned t = 0; t < nt; ++t) {
            struct xd_sampler_view tmp;
            const struct xd_sampler_view *v = xd_draw_view(views[t], &tmp);
            struct pipe_resource *tex = v->base.texture;
            /* a depth texture that was only cleared: its values into memory */
            if (tex->target == PIPE_TEXTURE_2D && xd_format_depth(tex->format) &&
                tex != ctx->zs && !xd_resource(tex)->twiddled)
               xd_zs_materialize(xd_resource(tex));
            pass_buffer(ctx, tex);
            xd_image_state(v, &ts[nts + 3 * t]);
            ts[nts + 3 * nt + t] =
               xd_sampler_levels(v, samplers[t] ? samplers[t] : XD_SAMPLER_NEAREST_CLAMP);
         }
         nts += 4 * nt;
      }
      if (nts)
         d.tex = draw_data_put(ctx, ts, 8 * nts);
      d.fcb.data = draw_data_put(ctx, fdata, d.fcb.size);
      /*
       * Instances: in the draw command (hw_inst: one draw, its instance
       * count; the shader adds the hardware's index to the first instance
       * pushed, and the first instance's rows); a draw each while
       * capturing (transform feedback stores vertex k of each instance at
       * the buffers' next place), and with XD_DEBUG=noinst, with
       * gl_InstanceID and the per-instance attributes' rows pushed.
       */
      const bool one_draw = hw_inst && !xfb_vpp;
      for (unsigned k = 0; k < info->instance_count; k += one_draw ? info->instance_count : 1) {
         const unsigned inst = ctx->inst_base + k;
         d.instances = one_draw ? info->instance_count : 1;
         if (ctx->vs->gl_nir) {
            for (unsigned a = 0; a < n; ++a) {
               if (!divisor[a])
                  continue;
               const uint32_t row = info->start_instance + (hw_inst ? 0 : inst / divisor[a]);
               memcpy(vdata + 16 + 16 * a + 12, &row, 4);
            }
            if (ctx->vs->ul.inst >= 0)
               memcpy(vdata + ctx->vs->ul.inst, &inst, 4);
            if (ctx->vs->ul.xfb >= 0) {
               xfb_block(ctx, vdata + ctx->vs->ul.xfb, draws[i].count, xfb_vpp);
               d.vcb.size = MAX2(d.vcb.size, (unsigned)ctx->vs->ul.xfb + XD_XFB_BLOCK);
            }
         }
         d.vcb.data = draw_data_put(ctx, vdata, d.vcb.size);
         util_dynarray_append(&ctx->draws, struct xd_draw, d);
      }
   }
}

/* ---- the pass: one render job ---- */

static void
put32(uint8_t *p, uint32_t v)
{
   memcpy(p, &v, 4);
}

static void
put64(uint8_t *p, uint64_t v)
{
   memcpy(p, &v, 8);
}

#define USC_PER_DRAW   0x180 /* vertex state program, fragment state program, varying block
                               * (3 copies of up to 1 + w + z + 16 + sprite words) */

/*
 * A draw's block in the stream after the VDM words: its PPP chunks (120
 * bytes), then what its state programs load, each part 64-byte aligned:
 * the vertex and fragment constants, the fragment textures' states (24
 * bytes each) and samplers (8 bytes each), the vertex textures' likewise.
 * (Fixed 0xa00-byte blocks made a pass of 4096 small draws a 10 MiB stream.)
 */
enum { PPP_VCB, PPP_FCB, PPP_TEX, PPP_SAMPLER, PPP_VTEX, PPP_VSAMPLER, PPP_PARTS };

static unsigned
ppp_layout(const struct xd_draw *dr, unsigned off[PPP_PARTS])
{
   const unsigned size[PPP_PARTS] = { dr->vcb.size, dr->fcb.size, 24 * dr->ntex, 8 * dr->ntex,
                                      24 * dr->vntex, 8 * dr->vntex };
   unsigned o = 128;
   for (unsigned i = 0; i < PPP_PARTS; ++i) {
      off[i] = o;
      o += align(size[i], 64);
   }
   return o;
}

/*
 * A stage's constants into uniform registers: one load per 32 words
 * (0x03 | destination uniform << 9 | count << 21 | address >> 2 << 26,
 * count 32 = 0). 0x03 is the uniform load in every stage, as iOS's vertex
 * programs and its end-of-tile program (the clear colour) use it; 0x17
 * fills texture state and 0x13 sampler state (the end-of-tile program's
 * image descriptor), never uniforms. The destination counts 32-bit uniforms, as iOS's
 * addIndirectUniformDMA advances it by each chunk's count while the address
 * moves 128 bytes; 4 loads of 32 reach destination 96 (bit 5 of the opcode,
 * destination bit 7, stays clear).
 */
static unsigned
put_uniform_loads(uint8_t *u, unsigned off, uint64_t opcode, uint64_t va, unsigned size)
{
   unsigned words = DIV_ROUND_UP(size, 4);

   for (unsigned d = 0; d < words; d += XD_ULOAD_WORDS) {
      unsigned n = MIN2(words - d, XD_ULOAD_WORDS);

      put64(u + off, opcode | (uint64_t)d << 9 | (uint64_t)(n & 0x1f) << 21 |
                     ((va + 4 * d) >> 2) << 26);
      off += 8;
   }
   return off;
}

/* the resource-count word's uniform field: 32-bit uniforms / 32, at least 1 */
static uint32_t
uniform_chunks(unsigned size)
{
   return MAX2(DIV_ROUND_UP(size, 4 * XD_ULOAD_WORDS), 1) << 1;
}

/* the code buffer of sh that holds va: busy until point */
static void
mark_code(struct xd_gfx_shader *sh, uint64_t va, uint64_t point)
{
#define XD_MARK(b) \
   if ((b) && (b)->va <= va && va < (b)->va + (b)->size) xd_bo_use((b), point)
   if (!sh)
      return;
   XD_MARK(sh->code);
   for (unsigned i = 0; i < sh->nvariants; ++i)
      XD_MARK(sh->variants[i].code);
   for (unsigned i = 0; i < sh->nfs_variants; ++i)
      XD_MARK(sh->fs_variants[i].code);
#undef XD_MARK
}

/*
 * A queued render's buffers (xd_device.h): the CPU waits for point before
 * it touches one, and a freed one lives until then. Everything the pass
 * reads or writes: its own stream and USC memory, the target, depth and
 * stencil, the draws' textures, index buffers, vertex and uniform
 * buffers, shader code, and storage a write replaced meanwhile (retired).
 */
static void
mark_pass(struct xd_context *ctx, uint64_t point, struct xd_bo *usc, struct xd_bo *stream)
{
   xd_bo_use(usc, point);
   xd_bo_use(stream, point);
   if (ctx->target)
      xd_bo_use(xd_resource(ctx->target)->bo, point);
   for (unsigned i = 0; ctx->rt_client && i < XD_MAX_RTS; ++i)
      if (ctx->cbuf[i].tex)
         xd_bo_use(xd_resource(ctx->cbuf[i].tex)->bo, point);
   if (ctx->zs) {
      xd_bo_use(xd_resource(ctx->zs)->bo, point);
      xd_bo_use(xd_resource(ctx->zs)->sbo, point);
   }
   util_dynarray_foreach(&ctx->draws, struct xd_draw, dr) {
      mark_code(dr->vs, dr->vs_code_va, point);
      mark_code(dr->fs, dr->fs_code_va, point);
   }
   util_dynarray_foreach(&ctx->pass_bufs, struct pipe_resource *, r)
      xd_bo_use(xd_resource(*r)->bo, point);
   util_dynarray_foreach(&ctx->retired, struct xd_bo *, b)
      xd_bo_use(*b, point);
}

void
xd_draw_flush(struct xd_context *ctx)
{
   struct xd_device *dev = xd_dev(&ctx->base);
   unsigned ndraws = util_dynarray_num_elements(&ctx->draws, struct xd_draw);
   struct xd_resource *rt;
   struct xd_bo *usc = NULL, *stream = NULL;
   unsigned W, H, tx, ty, nw = 0;
   uint64_t vdm_size, ppp_base, term_va, sc_off, db_off;
   uint32_t *vdm, *sc_table;
   float *db_table;
   unsigned nsc = 0, ndb = 0;
   bool any_scissor = false, any_dbias = false;
   uint64_t point = 0;
   int err;

   if (!ndraws && !ctx->clear && !(ctx->rt_client && ctx->clear_mask))
      return;
   if (!ctx->target)
      goto out;
   rt = xd_resource(ctx->target);
   W = u_minify(ctx->target->width0, ctx->target_level);
   H = u_minify(ctx->target->height0, ctx->target_level);
   /* the client's tile programs: the area every colour buffer has */
   for (unsigned i = 0; ctx->rt_client && i < XD_MAX_RTS; ++i) {
      if (ctx->cbuf[i].tex) {
         W = MIN2(W, u_minify(ctx->cbuf[i].tex->width0, ctx->cbuf[i].level));
         H = MIN2(H, u_minify(ctx->cbuf[i].tex->height0, ctx->cbuf[i].level));
      }
   }
   if (W > XD_RENDER_MAX_W || H > XD_RENDER_MAX_H) {
      mesa_loge("xdroid: render target %ux%u larger than the kernel's %ux%u", W, H,
                XD_RENDER_MAX_W, XD_RENDER_MAX_H);
      goto out;
   }
   tx = DIV_ROUND_UP(W, 32);
   ty = DIV_ROUND_UP(H, 32);

   /* VDM words: barrier, per draw 5 + 14 + 5 (indexed: 5 + 14 + 2 + 6),
    * then the terminate pointer and stream end */
   vdm_size = align64(4 * (1 + 27 * ndraws + 3), 0x100);
   /* the draws' blocks (ppp_layout) */
   uint64_t ppp_total = 0;
   util_dynarray_foreach(&ctx->draws, struct xd_draw, dr) {
      unsigned o[PPP_PARTS];
      ppp_total += ppp_layout(dr, o);
   }
   ppp_base = vdm_size + 0x100;        /* the PPP terminate chunk sits in between */
   /* the client's tile programs after the draws' (xd_rt.c) */
   const unsigned rt_usc = MAX2(ndraws, 1) * USC_PER_DRAW;
   usc = xd_bo_create(dev, rt_usc + (ctx->rt_client ? XD_RT_USC_SIZE : 0), XD_HEAP_USC);
   /* the stream's tail: the scissor and depth-bias tables, then the
    * uniforms read from memory */
   const unsigned nuni = util_dynarray_num_elements(&ctx->uniforms, uint8_t);
   stream = xd_bo_create(dev, ppp_base + ppp_total + 2 * XD_RENDER_TABLE_SIZE +
                                 align(nuni, 16) + 0x10000 +
                                 (ctx->rt_client ? XD_RT_DATA_SIZE + 64 : 0), XD_HEAP_GENERAL);
   if (!usc || !stream) {
      mesa_loge("xdroid: no memory for the render pass");
      goto out;
   }
   vdm = stream->map;
   term_va = stream->va + vdm_size;
   /* the scissor table in the stream's tail: XD_RENDER_TABLE_SIZE bytes,
    * 8 per rectangle (Rogue's IPF scissor words) */
   sc_off = ppp_base + ppp_total;
   sc_table = (uint32_t *)((uint8_t *)stream->map + sc_off);
   /* the depth-bias table after it: 12 bytes per entry (constant, slope
    * factor, clamp as floats, Rogue's) */
   db_off = sc_off + XD_RENDER_TABLE_SIZE;
   db_table = (float *)((uint8_t *)stream->map + db_off);
   const uint64_t uni_off = db_off + XD_RENDER_TABLE_SIZE;
   if (nuni)
      memcpy((uint8_t *)stream->map + uni_off, ctx->uniforms.data, nuni);
   {
      uint32_t term[3] = { 0x02000000, (tx - 1) << 18 | (ty - 1), 0 };
      memcpy((uint8_t *)stream->map + vdm_size, term, sizeof(term));
   }

   const uint64_t launch_bits = ctx->rt_client ? xd_rt_launch_bits(&ctx->rt, true)
                                               : 1u << 19 | 1ull << 32;
   vdm[nw++] = 0x20000160; /* barrier */
   uint64_t pnext = ppp_base;
   for (unsigned d = 0; d < ndraws; ++d) {
      struct xd_draw *dr = util_dynarray_element(&ctx->draws, struct xd_draw, d);
      uint8_t *u = (uint8_t *)usc->map + d * USC_PER_DRAW;
      uint32_t usc_off = (uint32_t)(usc->va - XD_USC_BASE) + d * USC_PER_DRAW;
      uint32_t vs_prog = usc_off, fs_prog = usc_off + 0x40, varying = usc_off + 0x80;
      uint32_t vmain = (uint32_t)(dr->vs_code_va - XD_USC_BASE);
      uint32_t fmain = (uint32_t)(dr->fs_code_va - XD_USC_BASE);
      unsigned po[PPP_PARTS];
      const uint64_t pbase = pnext;
      pnext += ppp_layout(dr, po);
      uint8_t *pp = (uint8_t *)stream->map + pbase;
      uint64_t vcb_va = stream->va + pbase + po[PPP_VCB], fcb_va = stream->va + pbase + po[PPP_FCB];
      const uint64_t *ts = dr->ntex || dr->vntex ? (const uint64_t *)draw_data(ctx, dr->tex) : NULL;
      const uint64_t *vts = ts ? ts + 4 * dr->ntex : NULL;
      /* the vertex outputs: the fragment shader's varyings (an OpenGL
       * vertex variant drops the others) */
      unsigned nv = dr->vs->gl_nir ? dr->fs->nvary : dr->vs->nvary, off = 0, scindex = 0,
               dbindex = 0;
      uint32_t ispctl = dr->ispctl;

      /* the scissor test: the draw's rectangle in the table (ISPDBSC picks
       * it, ISPCTL's bit 16 enables it), maxima exclusive as the PowerVR
       * driver's, inside the target */
      if (dr->scissor) {
         const uint32_t w0 = MIN2(dr->sc[0], W) << 16 | MIN2(dr->sc[2], W);
         const uint32_t w1 = MIN2(dr->sc[1], H) << 16 | MIN2(dr->sc[3], H);
         const unsigned cap = XD_RENDER_TABLE_SIZE / 8;

         for (scindex = nsc; scindex > 0; --scindex)
            if (sc_table[2 * (scindex - 1)] == w0 && sc_table[2 * (scindex - 1) + 1] == w1)
               break;
         if (scindex)
            --scindex;
         else if (nsc < cap) {
            sc_table[2 * nsc] = w0;
            sc_table[2 * nsc + 1] = w1;
            scindex = nsc++;
         } else {
            mesa_loge("xdroid: more than %u scissor rectangles in one pass", cap);
            scindex = cap - 1;
         }
         ispctl |= 1u << 16;
         any_scissor = true;
      }
      /* the polygon offset: its entry (ISPDBSC's high half), ISPCTL bit 17 */
      if (dr->dbias) {
         const unsigned cap = XD_RENDER_TABLE_SIZE / 12;

         for (dbindex = ndb; dbindex > 0; --dbindex)
            if (!memcmp(&db_table[3 * (dbindex - 1)], dr->db, sizeof(dr->db)))
               break;
         if (dbindex)
            --dbindex;
         else if (ndb < cap) {
            memcpy(&db_table[3 * ndb], dr->db, sizeof(dr->db));
            dbindex = ndb++;
         } else {
            mesa_loge("xdroid: more than %u polygon offsets in one pass", cap);
            dbindex = cap - 1;
         }
         ispctl |= 1u << 17;
         any_dbias = true;
      }

      /* the vertex state program: texture states and samplers first, as
       * the fragment one (iOS's vertex-stage loads, capture vstex) */
      if (dr->vntex) {
         uint64_t ts_va = stream->va + pbase + po[PPP_VTEX];
         uint64_t ss_va = stream->va + pbase + po[PPP_VSAMPLER];

         memcpy(pp + po[PPP_VTEX], vts, 24 * dr->vntex);
         memcpy(pp + po[PPP_VSAMPLER], vts + 3 * dr->vntex, 8 * dr->vntex);
         put64(u + off, 0x17 | (uint64_t)dr->vntex << 20 | (ts_va >> 2) << 26);
         off += 8;
         put64(u + off, 0x13 | (uint64_t)dr->vntex << 20 | (ss_va >> 2) << 26);
         off += 8;
      }
      memcpy(pp + po[PPP_VCB], draw_data(ctx, dr->vcb.data), dr->vcb.size);
      if (dr->vcb.mem_ptr >= 0)
         put64(pp + po[PPP_VCB] + dr->vcb.mem_ptr, stream->va + uni_off + dr->vcb.mem_off);
      if (dr->vcb.ubo_ptr >= 0)
         put64(pp + po[PPP_VCB] + dr->vcb.ubo_ptr, stream->va + uni_off + dr->vcb.ubo_off);
      off = put_uniform_loads(u, off, 0x03, vcb_va, dr->vcb.size);
      /* launch bit 36: set by iOS for its vec4-varying pairs, clear otherwise */
      put64(u + off, 0x1000f | (uint64_t)(dr->vs_chunks & 0xf) << 4 |
                     (nv == 4 ? 1ull << 36 : 0) | (uint64_t)(vmain >> 6) << 38);
      off += 8;
      u[off++] = 0x08; u[off++] = 0x01;
      assert(off <= 0x40); /* textures 16 + uniforms 32 + launch 8 + stop */
      if (xd_trace()) {
         fprintf(stderr, "xdroid: draw %u: vertex state program:", d);
         for (unsigned i = 0; i < off; ++i)
            fprintf(stderr, " %02x", u[i]);
         fprintf(stderr, "\n");
         for (unsigned t = 0; t < dr->vntex; ++t)
            fprintf(stderr, "xdroid: draw %u: vertex texture %u state %016" PRIx64 " %016" PRIx64
                    " %016" PRIx64 ", sampler %016" PRIx64 "\n", d, t, vts[3 * t],
                    vts[3 * t + 1], vts[3 * t + 2], vts[3 * dr->vntex + t]);
      }

      /* the fragment state program: texture state and sampler first */
      off = 0x40;
      /* iOS's loads (ESLStateLoadEncoder::addImageStateDMA and its sampler
       * counterpart, whose count iOS derives from the size in 32-bit words
       * halved): opcode | first << 8 | count << 20 | address >> 2 << 26,
       * image states 24 bytes apart, samplers 8 (measured: with 16 the
       * second sampler read the gap) */
      if (dr->ntex) {
         uint64_t ts_va = stream->va + pbase + po[PPP_TEX];
         uint64_t ss_va = stream->va + pbase + po[PPP_SAMPLER];

         memcpy(pp + po[PPP_TEX], ts, 24 * dr->ntex);
         memcpy(pp + po[PPP_SAMPLER], ts + 3 * dr->ntex, 8 * dr->ntex);
         put64(u + off, 0x17 | (uint64_t)dr->ntex << 20 | (ts_va >> 2) << 26);
         off += 8;
         put64(u + off, 0x13 | (uint64_t)dr->ntex << 20 | (ss_va >> 2) << 26);
         off += 8;
         if (xd_trace())
            for (unsigned t = 0; t < dr->ntex; ++t)
               fprintf(stderr, "xdroid: draw %u: texture %u state %016" PRIx64 " %016" PRIx64
                       " %016" PRIx64 ", sampler %016" PRIx64 "\n", d, t, ts[3 * t],
                       ts[3 * t + 1], ts[3 * t + 2], ts[3 * dr->ntex + t]);
      }
      memcpy(pp + po[PPP_FCB], draw_data(ctx, dr->fcb.data), dr->fcb.size);
      if (dr->fcb.mem_ptr >= 0)
         put64(pp + po[PPP_FCB] + dr->fcb.mem_ptr, stream->va + uni_off + dr->fcb.mem_off);
      if (dr->fcb.ubo_ptr >= 0)
         put64(pp + po[PPP_FCB] + dr->fcb.ubo_ptr, stream->va + uni_off + dr->fcb.ubo_off);
      off = put_uniform_loads(u, off, 0x03, fcb_va, dr->fcb.size);
      /* the tile buffer's size, samples and pixel size (iOS's: bit 19 and
       * 8 bytes with the kernel's programs; the layout's with the client's) */
      put64(u + off, (0x9050f & ~(1u << 19)) | (uint64_t)(dr->fs_chunks & 0xf) << 4 |
                     (nv ? 0x8000 : 0) | launch_bits | (uint64_t)(fmain >> 6) << 38);
      off += 8;
      memcpy(u + off, FS58, 4);
      u[off + 1] = dr->fs58;
      off += 4;
      u[off++] = 0x08; u[off++] = 0x01;
      assert(off <= 0x80); /* texture 16 + uniforms 32 + launch 8 + 6 bytes */
      if (xd_trace())
         fprintf(stderr, "xdroid: draw %u: ISP ctl %08x, front %08x %08x, back %08x %08x; "
                 "scissor %d (%u,%u)-(%u,%u), viewport x %g%+g y %g%+g\n", d,
                 ispctl, dr->ispa[0], dr->ispb[0], dr->ispa[1], dr->ispb[1],
                 dr->scissor ? (int)scindex : -1, dr->sc[0], dr->sc[1], dr->sc[2], dr->sc[3],
                 dr->vp[0], dr->vp[1], dr->vp[2], dr->vp[3]);
      if (xd_trace()) {
         fprintf(stderr, "xdroid: draw %u: vertex constants %u bytes, fragment %u bytes; "
                 "fragment state program:", d, dr->vcb.size, dr->fcb.size);
         for (unsigned i = 0x40; i < off; ++i)
            fprintf(stderr, " %02x", u[i]);
         fprintf(stderr, "\n");
      }
      /* the varying table; the PDS-state chunk's last word counts its
       * entries (iOS's 2 with one varying; a fixed 2 fails with eight) */
      const bool table = nv || dr->fs->pntc || dr->fs->frag_z || dr->fs->reads_w;
      unsigned vt_words = table ? put_varying_table(u + 0x80, dr->fs) : 0;
      assert(0x80 + 3 * 4 * vt_words <= USC_PER_DRAW);
      uint32_t vt = varying + (dr->flat_last ? 2 * 4 * vt_words : 0);
      if (xd_trace() && nv) {
         fprintf(stderr, "xdroid: varying table at %#x (copy at %#x), %u words, counts %#x:",
                 varying, vt, vt_words, varying_counts(dr->fs));
         for (unsigned i = 0; i < 3 * vt_words; ++i)
            fprintf(stderr, " %08x", ((uint32_t *)(u + 0x80))[i]);
         fprintf(stderr, "\n");
      }

      /* the PPP chunks */
      const uint32_t chunks[7][9] = {
         { 0x000c0000, varying_counts(dr->fs), 0 },
         /* resource counts: uniform registers / 32 (at least 1), textures / 8, samplers / 4 */
         { 0x000000c0, 0xffff8000 | uniform_chunks(dr->fcb.size) |
                          DIV_ROUND_UP(dr->ntex, 8) << 4 | DIV_ROUND_UP(dr->ntex, 4) << 9,
           fs_prog | 1 << 2, table ? vt : 0, table ? vt_words - 1 : 0 },
         /* OUTPUT_SEL: the vertex's size, w (bit 16), a point size (bit 18),
          * z for the fragment shader (Rogue's tsp_unclamped_z_pres, bit 21:
          * the TSP's data becomes w, z, the varyings, as the PowerVR
          * driver's coefficient program and iOS's varying table count) */
         { 0x00020000, (4 + nv + dr->psize) << 24 | 0x010000 | (dr->psize ? 1u << 18 : 0) |
                          (dr->fs->frag_z ? 1u << 21 : 0) },
         /* ISPCTL (back words present), ISPA/ISPB front, ISPA/ISPB back */
         { 0x0000001f, ispctl, dr->ispa[0], dr->ispb[0], dr->ispa[1], dr->ispb[1] },
         /* the viewport (a0, m0 per axis): GL's, else the whole target y-down, as the lab */
         { 0x00000c00, 0x80000000 | (tx - 1), ty - 1,
           fui(dr->has_viewport ? dr->vp[0] : W / 2.0f), fui(dr->has_viewport ? dr->vp[1] : W / 2.0f),
           fui(dr->has_viewport ? dr->vp[2] : H / 2.0f),
           fui(dr->has_viewport ? dr->vp[3] : -(H / 2.0f)), fui(dr->depth[0]), fui(dr->depth[1]) },
         { 0x00210000, 0x1e3ce508, 0x4a0 | (dr->cull & 3) },
         /* ISPDBSC: the depth bias and scissor indices */
         { 0x00000020, dbindex << 16 | scindex },
      };
      static const unsigned chunk_len[7] = { 3, 5, 2, 6, 9, 3, 2 };
      uint64_t ptr[7];
      unsigned coff = 0;

      for (unsigned c = 0; c < 7; ++c) {
         ptr[c] = stream->va + pbase + coff;
         memcpy(pp + coff, chunks[c], 4 * chunk_len[c]);
         coff += 4 * chunk_len[c];
      }

      /* the VDM words */
      vdm[nw++] = 0x48004000;
      /* the vertex program's resource counts: uniform registers, textures
       * / 8 << 4, samplers / 4 << 9 (iOS's vstex: 0x212) */
      vdm[nw++] = uniform_chunks(dr->vcb.size) | DIV_ROUND_UP(dr->vntex, 8) << 4 |
                  DIV_ROUND_UP(dr->vntex, 4) << 9;
      vdm[nw++] = vs_prog | 1 << 2;
      vdm[nw++] = 4 + nv + dr->psize; /* vertex outputs: position, the varyings, a point size */
      for (unsigned c = 0; c < 7; ++c) {
         vdm[nw++] = chunk_len[c] << 8 | (uint32_t)(ptr[c] >> 32);
         vdm[nw++] = (uint32_t)ptr[c];
      }
      if (dr->index_size) {
         /* VDM_STATE0 with the cut index (cut_index_present, bit 28; enable,
          * bit 5; the vertex state word's low bits), then INDEX_LIST0 with
          * the address (bits 32-39 in the low byte), index size (17-18:
          * B16 1, B32 2: iOS's 0x7e42.... words are B16's), count, instances - 1, index offset 0 and the
          * topology's split count (iOS's 0x209f0316c, 0x209f750c8) */
         static const uint16_t split[16] = { [0] = 0x200, [1] = 0x100, [3] = 0x1ff, [5] = 0x1ff,
                                             [6] = 0xaa, [9] = 0x1fe, [11] = 0x1fe };
         vdm[nw++] = 0x50004000 | (dr->restart ? 0x20 : 0);
         vdm[nw++] = dr->restart_index;
         vdm[nw++] = 0x7e400000 | dr->topo << 8 | (dr->index_size == 2 ? 1u : 2u) << 17 |
                     (uint32_t)(dr->ib_va >> 32 & 0xff);
         vdm[nw++] = (uint32_t)dr->ib_va;
         vdm[nw++] = dr->count;
         vdm[nw++] = MAX2(dr->instances, 1) - 1;
         vdm[nw++] = 0;
         vdm[nw++] = split[dr->topo & 15] ? split[dr->topo & 15] : 0xaa;
      } else {
         vdm[nw++] = 0x6e440000 | dr->topo << 8;
         vdm[nw++] = dr->count;
         vdm[nw++] = MAX2(dr->instances, 1) - 1;   /* instance count - 1 (iOS's word 2) */
         vdm[nw++] = 0;
         vdm[nw++] = 0xaa;
      }
   }
   vdm[nw++] = 3 << 8 | (uint32_t)(term_va >> 32);
   vdm[nw++] = (uint32_t)term_va;
   vdm[nw++] = 0xc0000000;
   assert(4 * nw <= vdm_size);

   {
      struct xd_apple_render r = {
         .stream_va = stream->va,
         .target_va = rt->bo->va,
         .width = W,
         .height = H,
         .stride_px = rt->stride / util_format_get_blocksize(ctx->target->format),
         .format = 1,
      };

      /* a pass that does not start with a clear continues the target's
       * image (several passes per frame, readbacks between draws) */
      if (ctx->clear)
         memcpy(r.clear_rgba, ctx->clear_rgba, sizeof(r.clear_rgba));
      else
         r.flags = XD_RENDER_LOAD;
      /* a 16-bit packed target: the clear colour as the pixel's two bytes
       * in the tile (xd_gl.c) */
      if (ctx->clear && xd_format_rt16(ctx->target->format)) {
         const uint32_t c[4] = { ctx->clear_rgba[0], ctx->clear_rgba[1], ctx->clear_rgba[2],
                                 ctx->clear_rgba[3] };
         xd_gl_pack16_clear(ctx->target->format, c, r.clear_rgba);
      }
      /* a twiddled texture: its level (and cube face), RGBA8 or BGRA8 */
      if (rt->twiddled) {
         r.target_va = rt->bo->va + rt->level_offset[ctx->target_level] +
                       (uint64_t)ctx->target_layer * rt->layer_stride;
         r.stride_px = 0;
         r.flags |= XD_RENDER_TWIDDLED;
      }
      /* the byte order: RGBA8 (kernel patch 0039) or BGRA8; the 16-bit
       * packed formats (patch 0040) */
      if (ctx->target->format == PIPE_FORMAT_R8G8B8A8_UNORM ||
          ctx->target->format == PIPE_FORMAT_R8G8B8X8_UNORM)
         r.format = 2;
      if (xd_format_rt16(ctx->target->format))
         r.format = xd_format_rt16(ctx->target->format);
      /* the depth buffer: loaded unless cleared since, stored for the next
       * pass */
      if (any_scissor) {
         r.scissor_va = stream->va + sc_off;
         r.flags |= XD_RENDER_SCISSOR;
      }
      if (any_dbias) {
         r.dbias_va = stream->va + db_off;
         r.flags |= XD_RENDER_DEPTH_BIAS;
      }
      if (ctx->pass_oq) {
         r.oclqry_va = xd_resource(ctx->oq_buf)->bo->va;
         r.flags |= XD_RENDER_OCCLUSION;
      }
      struct xd_resource *zs = ctx->zs ? xd_resource(ctx->zs) : NULL;
      if (zs) {
         /* a stencil-only buffer: its depth plane is a placeholder the
          * kernel wants (patch 0057), neither loaded nor stored */
         if (!zs->no_depth)
            r.flags |= (ctx->zs_discard ? 0 : XD_RENDER_DEPTH_STORE) |
                       (zs->depth_valid ? XD_RENDER_DEPTH_LOAD : 0);
         r.depth_va = zs->bo->va;
         r.depth_clear = zs->depth_clear;
         if (zs->depth16)
            r.flags |= XD_RENDER_DEPTH_16;
         if (zs->stencil) {
            r.flags |= (ctx->zs_discard ? 0 : XD_RENDER_STENCIL_STORE) |
                       (zs->stencil_valid ? XD_RENDER_STENCIL_LOAD : 0);
            r.stencil_clear = zs->stencil_clear;
         }
         /* a stencil plane in its own buffer (patch 0057) */
         if (zs->stencil && zs->sbo) {
            r.flags |= XD_RENDER_STENCIL_SEPARATE;
            r.stencil_va = zs->sbo->va;
         }
      }
      /*
       * The client's tile programs (xd_rt.c): every colour buffer cleared
       * or loaded by the background program and stored by the end of
       * tile; the target the kernel checks is the first colour buffer, as a
       * format of at most its bytes per pixel and rows (the kernel's own
       * clear, load and store go unused)
       */
      struct xd_bo *bg_code = NULL;
      if (ctx->rt_client) {
         struct xd_rt_target t[XD_MAX_RTS];
         const unsigned bpp = util_format_get_blocksize(ctx->target->format);
         const uint64_t rt_data = align64(uni_off + align(nuni, 16) + 0x10000, 64);

         memset(t, 0, sizeof(t));
         for (unsigned i = 0; i < XD_MAX_RTS; ++i) {
            if (!ctx->cbuf[i].tex)
               continue;
            t[i].res = xd_resource(ctx->cbuf[i].tex);
            t[i].level = ctx->cbuf[i].level;
            t[i].layer = ctx->cbuf[i].layer;
            t[i].format = ctx->cbuf[i].format;
            t[i].clear = ctx->clear_mask >> i & 1;
            memcpy(t[i].clear_raw, ctx->clear_color[i], sizeof(t[i].clear_raw));
         }
         r.flags &= ~XD_RENDER_LOAD;
         r.flags |= XD_RENDER_CLIENT_PROGRAMS;
         memset(r.clear_rgba, 0, sizeof(r.clear_rgba));
         r.format = bpp == 1 ? 7 : bpp == 2 ? 3 : 1;
         r.stride_px = rt->twiddled ? 0 : align(W, bpp == 1 ? 16 : bpp == 2 ? 8 : 4);
         if (!xd_rt_build(ctx, &ctx->rt, t, W, H, (uint8_t *)usc->map + rt_usc, usc->va + rt_usc,
                          (uint8_t *)stream->map + rt_data, stream->va + rt_data, &r, &bg_code)) {
            mesa_loge("xdroid: the pass's tile programs could not be made: dropped");
            goto out;
         }
      }
      if (xd_debug("trace"))
         fprintf(stderr, "xdroid: render pass: %u draws into %ux%u at %#" PRIx64
                 ", stream %#" PRIx64 ", USC %#" PRIx64 "%s\n",
                 ndraws, W, H, rt->bo->va, stream->va, usc->va,
                 r.flags & XD_RENDER_LOAD ? ", loading the target" : ", cleared");
      if (xd_debug("trace") && zs)
         fprintf(stderr, "xdroid: depth buffer %#" PRIx64 ": %s, stored\n", zs->bo->va,
                 r.flags & XD_RENDER_DEPTH_LOAD ? "loaded" : "cleared");
      err = xd_submit_render(dev, &r, &point);
      /* (never without the query buffer: the draws' counts would go to
       * address 0, nor without the client's programs) */
      if (err == -EINVAL && r.flags &&
          !(r.flags & (XD_RENDER_OCCLUSION | XD_RENDER_CLIENT_PROGRAMS |
                       XD_RENDER_STENCIL_SEPARATE))) {
         static bool warned;
         if (!warned)
            mesa_logw("xdroid: the kernel cannot load the target or keep depth (patches "
                      "0035, 0036): clearing instead");
         warned = true;
         r.flags = 0;
         err = xd_submit_render(dev, &r, &point);
      }
      if (!err && zs && (r.flags & XD_RENDER_DEPTH_STORE))
         zs->depth_valid = true;
      if (!err && zs && (r.flags & XD_RENDER_STENCIL_STORE))
         zs->stencil_valid = true;
      if (!err && zs && ctx->zs_discard)   /* invalidated: the next pass starts anew */
         zs->depth_valid = zs->stencil_valid = false;
      if (!err && point) {
         mark_pass(ctx, point, usc, stream);
         xd_bo_use(bg_code, point);
         util_dynarray_foreach(&ctx->pass_writes, struct pipe_resource *, r)
            xd_resource(*r)->write_point = point;
      }
      /* the debugging readbacks below read what the render wrote */
      if (point && (xd_env.depth_pad || xd_env.dump_passes || xd_env.dump_zs))
         xd_wait_point(dev, point, -1);
      /* XD_DUMP_ZS=DIR: the depth-stencil buffer's bytes as the CPU sees
       * them after each pass, DIR/zs-N-WxH-Ss.bin (finding layouts) */
      if (zs && xd_env.dump_zs && !err && zs->bo->map) {
         static unsigned nzs;
         char path[512];
         snprintf(path, sizeof(path), "%s/zs-%04u-%ux%u-%us.bin", xd_env.dump_zs, nzs++, W, H,
                  MAX2(zs->base.nr_samples, 1));
         FILE *f = fopen(path, "wb");
         if (f) {
            fwrite(zs->bo->map, 1, zs->bo->size, f);
            fclose(f);
         }
      }
      if (zs && xd_env.depth_pad) {   /* how far the store wrote */
         const uint32_t *m = zs->bo->map;
         const uint64_t dsize = zs->depth16 ? XD_DEPTH16_SIZE(W, H) : XD_DEPTH_SIZE(W, H);
         uint64_t n = dsize * atoi(xd_env.depth_pad) / 4, last = 0, count = 0;
         uint64_t stray = 0, missed = 0;
         uint32_t lo = ~0u, hi = 0;
         for (uint64_t i = 0; i < n; ++i)
            if (m[i] != 0xabababab) {
               last = i;
               count++;
               if (zs->depth16) {   /* the 16-bit values' range */
                  lo = MIN3(lo, m[i] & 0xffff, m[i] >> 16);
                  hi = MAX3(hi, m[i] & 0xffff, m[i] >> 16);
               }
            }
         /* the pages written against the pages xd_bo_create_zs maps */
         uint8_t *want = calloc(n * 4 / XD_PAGE + 1, 1);
         for (unsigned y = 0; want && y < H; y += 32)
            for (unsigned x = 0; x < W; x += 32)
               want[xd_zs_depth_page(x, y, W, H, zs->depth16) / XD_PAGE] = 1;
         for (uint64_t p = 0; want && p < n * 4 / XD_PAGE; ++p) {
            bool any = false;
            for (uint64_t i = p * XD_PAGE / 4; i < (p + 1) * XD_PAGE / 4 && !any; ++i)
               any = m[i] != 0xabababab;
            stray += any && !want[p];
            missed += !any && want[p];
         }
         free(want);
         fprintf(stderr, "xdroid: depth store: %" PRIu64 " words written, the last at byte %#"
                 PRIx64 " (expected size %#" PRIx64 ", buffer %#" PRIx64 "); pages written "
                 "outside the mapped set %" PRIu64 ", mapped but not written %" PRIu64 "\n",
                 count, 4 * last + 4, dsize, zs->bo->size, stray, missed);
         if (zs->depth16)
            fprintf(stderr, "xdroid: depth16 values %#x to %#x\n", lo, hi);
         if (zs->stencil) {   /* the stencil plane's bytes */
            const uint8_t *b = (const uint8_t *)zs->bo->map;
            uint64_t s0 = XD_STENCIL_OFFSET(W, H), s1 = n * 4, sl = 0, sc = 0;
            uint64_t hist[256] = {0};
            for (uint64_t i = s0; i < s1; ++i)
               if (b[i] != 0xab) {
                  sl = i;
                  sc++;
                  hist[b[i]]++;
               }
            fprintf(stderr, "xdroid: stencil values:");
            for (unsigned v = 0; v < 256; ++v)
               if (hist[v])
                  fprintf(stderr, " %#x x%" PRIu64, v, hist[v]);
            fprintf(stderr, "\n");
            fprintf(stderr, "xdroid: stencil store: %" PRIu64 " bytes written from %#" PRIx64
                    ", the last at %#" PRIx64 " (expected end %#" PRIx64 ")\n", sc, s0, sl + 1,
                    s0 + XD_STENCIL_SIZE(W, H));
         }
      }
      if (err)
         mesa_loge("xdroid: render job failed: %d", err);
      /* XD_DUMP_PASSES=DIR: each pass's colour target as DIR/pass-N-WxH.pam
       * (RGBA, top row first), for finding which pass went wrong */
      const char *dump = xd_env.dump_passes;
      const unsigned bpp = util_format_get_blocksize(ctx->target->format);
      if (dump && !err && (bpp == 4 || bpp == 1)) {
         static unsigned npass;
         uint8_t *px = malloc((size_t)W * H * 4);
         char path[512];
         /* one-byte targets (Skia's R8 masks) as grey */
         snprintf(path, sizeof(path), "%s/pass-%04u-%ux%u%s.pam", dump, npass++, W, H,
                  bpp == 1 ? "-r8" : "");
         FILE *f = px ? fopen(path, "wb") : NULL;
         if (f) {
            if (rt->twiddled) {
               const struct pipe_box box = { .z = ctx->target_layer, .width = W, .height = H,
                                             .depth = 1 };
               xd_tex_copy_box(rt, ctx->target_level, &box, px, W * bpp, false);
            } else {
               for (unsigned y = 0; y < H; ++y)
                  memcpy(px + (size_t)y * W * bpp, (uint8_t *)rt->bo->map + (size_t)y * rt->stride,
                         W * bpp);
            }
            for (size_t i = (size_t)W * H; bpp == 1 && i-- > 0;) {
               px[4 * i] = px[4 * i + 1] = px[4 * i + 2] = px[i];
               px[4 * i + 3] = 255;
            }
            const bool bgra = ctx->target->format == PIPE_FORMAT_B8G8R8A8_UNORM ||
                              ctx->target->format == PIPE_FORMAT_B8G8R8X8_UNORM;
            for (size_t i = 0; bgra && i < (size_t)W * H; ++i) {
               const uint8_t t = px[4 * i];
               px[4 * i] = px[4 * i + 2];
               px[4 * i + 2] = t;
            }
            fprintf(f, "P7\nWIDTH %u\nHEIGHT %u\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n",
                    W, H);
            fwrite(px, 4, (size_t)W * H, f);
            fclose(f);
         }
         free(px);
      }
   }

out:
   xd_bo_destroy(dev, usc);
   xd_bo_destroy(dev, stream);
   util_dynarray_clear(&ctx->draws);
   util_dynarray_clear(&ctx->draw_data);
   ctx->pass_id = p_atomic_inc_return(&xd_pass_ids);
   ctx->pass_vertices = 0;
   ctx->pass_oq = false;
   ctx->zs_discard = false;
   ctx->clear_mask = 0;
   ctx->flush_seq++;
   util_dynarray_foreach(&ctx->pass_bufs, struct pipe_resource *, r)
      pipe_resource_reference(r, NULL);
   util_dynarray_clear(&ctx->pass_bufs);
   util_dynarray_foreach(&ctx->pass_writes, struct pipe_resource *, r)
      pipe_resource_reference(r, NULL);
   util_dynarray_clear(&ctx->pass_writes);
   util_dynarray_clear(&ctx->uniforms);
   util_dynarray_foreach(&ctx->retired, struct xd_bo *, b)
      xd_bo_destroy(dev, *b);
   util_dynarray_clear(&ctx->retired);
   ctx->clear = false;
}

void
xd_draw_retire(struct xd_context *ctx, struct xd_bo *bo)
{
   util_dynarray_append(&ctx->retired, struct xd_bo *, bo);
}

/* whether the recorded pass uses a texture or index buffer, or renders into it */
bool
xd_draw_uses(struct xd_context *ctx, struct pipe_resource *pres)
{
   const bool pending = ctx->draws.size || ctx->clear || (ctx->rt_client && ctx->clear_mask);
   if ((pres == ctx->target || (pres && pres == ctx->zs)) && pending)
      return true;
   for (unsigned i = 0; i < XD_MAX_RTS && pres && pending; ++i)
      if (ctx->cbuf[i].tex == pres)
         return true;
   /* (the draws' textures and index buffers are among the pass's buffers) */
   util_dynarray_foreach(&ctx->pass_bufs, struct pipe_resource *, r) {
      if (*r == pres)
         return true;
   }
   return false;
}

bool
xd_draw_writes(struct xd_context *ctx, struct pipe_resource *pres)
{
   if (!pres)
      return false;
   util_dynarray_foreach(&ctx->pass_writes, struct pipe_resource *, r) {
      if (*r == pres)
         return true;
   }
   return false;
}

/* ---- transform feedback targets ---- */

static struct pipe_stream_output_target *
xd_create_so_target(struct pipe_context *pctx, struct pipe_resource *res, unsigned offset,
                    unsigned size)
{
   struct xd_so_target *t = CALLOC_STRUCT(xd_so_target);

   if (!t)
      return NULL;
   pipe_reference_init(&t->base.reference, 1);
   pipe_resource_reference(&t->base.buffer, res);
   t->base.context = pctx;
   t->base.buffer_offset = offset;
   t->base.buffer_size = size;
   return &t->base;
}

static void
xd_so_target_destroy(struct pipe_context *pctx, struct pipe_stream_output_target *t)
{
   pipe_resource_reference(&t->buffer, NULL);
   FREE(t);
}

/* offsets: where each target's writing starts, (unsigned)-1 to go on
 * where it stopped (glResumeTransformFeedback) */
static void
xd_set_so_targets(struct pipe_context *pctx, unsigned num, struct pipe_stream_output_target **targets,
                  const unsigned *offsets, enum mesa_prim output_prim)
{
   struct xd_context *ctx = xd_context(pctx);

   for (unsigned i = 0; i < ARRAY_SIZE(ctx->so); ++i) {
      struct pipe_stream_output_target *t = i < num ? targets[i] : NULL;
      pipe_so_target_reference(&ctx->so[i], t);
      if (t && offsets[i] != (unsigned)-1)
         ((struct xd_so_target *)t)->filled = offsets[i];
   }
   ctx->num_so = MIN2(num, ARRAY_SIZE(ctx->so));
}

/*
 * ---- queries ----
 *
 * Primitives generated and written (GLES 3.0's
 * TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN), counted on the CPU as the draws
 * are recorded, so results are ready at once.
 *
 * Occlusion queries count in the hardware (x-droid kernel patch 0056):
 * each query owns a 32-bit slot of the context's result buffer, zeroed by
 * the CPU at begin; the draws between begin and end set the visibility
 * test into it (xd_draw_vbo), the passes give the kernel the buffer. A
 * slot is reused only after the passes that wrote it are done. Timer
 * queries: refused.
 */

static uint64_t
query_counter(struct xd_context *ctx, unsigned type)
{
   return type == PIPE_QUERY_PRIMITIVES_GENERATED ? ctx->prims_generated : ctx->prims_emitted;
}

/* the occlusion query's slot is no longer written by any pass: its
 * recorded draws flushed, the passes done (wait: else false if not yet) */
static bool
oq_settle(struct xd_context *ctx, struct xd_query *q, bool wait)
{
   if (!q->used)
      return true;
   if (q->used_seq >= ctx->flush_seq)
      xd_draw_flush(ctx);
   return xd_wait_point(xd_dev(&ctx->base), xd_resource(ctx->oq_buf)->write_point,
                        wait ? -1 : 0);
}

static struct pipe_query *
xd_create_query(struct pipe_context *pctx, unsigned type, unsigned index)
{
   struct xd_context *ctx = xd_context(pctx);

   if (is_occlusion(type)) {
      if (!xd_dev(pctx)->occlusion)
         return NULL;
      if (!ctx->oq_buf) {
         ctx->oq_buf = pipe_buffer_create(pctx->screen, PIPE_BIND_CUSTOM, PIPE_USAGE_STAGING,
                                          XD_OCCLUSION_SIZE);
         if (!ctx->oq_buf)
            return NULL;
      }
      for (unsigned w = 0; w < ARRAY_SIZE(ctx->oq_taken); ++w) {
         if (ctx->oq_taken[w] == ~0u)
            continue;
         struct xd_query *q = CALLOC_STRUCT(xd_query);
         if (!q)
            return NULL;
         const unsigned b = ffs(~ctx->oq_taken[w]) - 1;
         ctx->oq_taken[w] |= 1u << b;
         q->type = type;
         q->slot = 32 * w + b;
         return (struct pipe_query *)q;
      }
      mesa_loge("xdroid: more than %u occlusion queries", XD_OCCLUSION_SLOTS);
      return NULL;
   }
   if (type != PIPE_QUERY_PRIMITIVES_GENERATED && type != PIPE_QUERY_PRIMITIVES_EMITTED) {
      mesa_logw("xdroid: query type %u not supported yet", type);
      return NULL;
   }
   struct xd_query *q = CALLOC_STRUCT(xd_query);
   if (q)
      q->type = type;
   return (struct pipe_query *)q;
}

static void
xd_destroy_query(struct pipe_context *pctx, struct pipe_query *pq)
{
   struct xd_context *ctx = xd_context(pctx);
   struct xd_query *q = (struct xd_query *)pq;

   if (is_occlusion(q->type)) {
      if (ctx->oq == q)
         ctx->oq = NULL;
      oq_settle(ctx, q, true);   /* before another query takes the slot */
      ctx->oq_taken[q->slot / 32] &= ~(1u << (q->slot % 32));
   }
   FREE(q);
}

static bool
xd_begin_query(struct pipe_context *pctx, struct pipe_query *pq)
{
   struct xd_context *ctx = xd_context(pctx);
   struct xd_query *q = (struct xd_query *)pq;

   if (is_occlusion(q->type)) {
      oq_settle(ctx, q, true);   /* earlier passes may still add to the slot */
      ((uint32_t *)xd_resource(ctx->oq_buf)->bo->map)[q->slot] = 0;
      q->used = false;
      ctx->oq = q;
      return true;
   }
   q->begin = query_counter(ctx, q->type);
   q->result = 0;
   return true;
}

static bool
xd_end_query(struct pipe_context *pctx, struct pipe_query *pq)
{
   struct xd_context *ctx = xd_context(pctx);
   struct xd_query *q = (struct xd_query *)pq;

   if (is_occlusion(q->type)) {
      if (ctx->oq == q)
         ctx->oq = NULL;
      return true;
   }
   q->result = query_counter(ctx, q->type) - q->begin;
   return true;
}

static bool
xd_get_query_result(struct pipe_context *pctx, struct pipe_query *pq, bool wait,
                    union pipe_query_result *result)
{
   struct xd_context *ctx = xd_context(pctx);
   struct xd_query *q = (struct xd_query *)pq;

   if (is_occlusion(q->type)) {
      if (!oq_settle(ctx, q, wait))
         return false;
      const uint32_t n = q->used ? ((uint32_t *)xd_resource(ctx->oq_buf)->bo->map)[q->slot] : 0;
      if (q->type == PIPE_QUERY_OCCLUSION_COUNTER)
         result->u64 = n;
      else
         result->b = n != 0;
      return true;
   }
   result->u64 = q->result;
   return true;
}

/* st/mesa's own draws (blits, clears through draws) stay out of the
 * active query */
static void
xd_set_active_query_state(struct pipe_context *pctx, bool enable)
{
   xd_context(pctx)->oq_paused = !enable;
}

void
xd_draw_init(struct xd_context *ctx)
{
   struct pipe_context *p = &ctx->base;

   util_dynarray_init(&ctx->draws, NULL);
   util_dynarray_init(&ctx->draw_data, NULL);
   ctx->pass_id = p_atomic_inc_return(&xd_pass_ids);
   ctx->line_width = 0x0f;
   /* triangle strips as lists (xd_draw_vbo, only for those): the list
    * types the index generator produces */
   const uint32_t lists = BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINES) |
                          BITFIELD_BIT(MESA_PRIM_TRIANGLES);
   struct primconvert_config pcc = {
      .primtypes_mask = lists, .restart_primtypes_mask = lists, .fixed_prim_restart = true,
   };
   ctx->primconvert = util_primconvert_create_config(&ctx->base, &pcc);   /* one pixel until a rasterizer state says */
   util_dynarray_init(&ctx->pass_bufs, NULL);
   util_dynarray_init(&ctx->pass_writes, NULL);
   util_dynarray_init(&ctx->uniforms, NULL);
   util_dynarray_init(&ctx->retired, NULL);
   p->create_vs_state = xd_create_gfx_state;
   p->create_fs_state = xd_create_gfx_state;
   p->bind_vs_state = xd_bind_vs_state;
   p->bind_fs_state = xd_bind_fs_state;
   p->delete_vs_state = xd_delete_gfx_state;
   p->delete_fs_state = xd_delete_gfx_state;
   p->create_rasterizer_state = xd_create_rasterizer_state;
   p->bind_rasterizer_state = xd_bind_rasterizer_state;
   p->delete_rasterizer_state = xd_delete_state;
   p->set_framebuffer_state = xd_set_framebuffer_state;
   p->create_sampler_view = xd_create_sampler_view;
   p->sampler_view_destroy = xd_sampler_view_destroy;
   p->sampler_view_release = u_default_sampler_view_release;
   p->set_sampler_views = xd_set_sampler_views;
   p->create_sampler_state = xd_create_sampler_state;
   p->bind_sampler_states = xd_bind_sampler_states;
   p->delete_sampler_state = xd_delete_state;
   p->clear = xd_clear;
   p->draw_vbo = xd_draw_vbo;
   p->create_stream_output_target = xd_create_so_target;
   p->stream_output_target_destroy = xd_so_target_destroy;
   p->set_stream_output_targets = xd_set_so_targets;
   p->create_query = xd_create_query;
   p->destroy_query = xd_destroy_query;
   p->begin_query = xd_begin_query;
   p->end_query = xd_end_query;
   p->get_query_result = xd_get_query_result;
   p->set_active_query_state = xd_set_active_query_state;
}

/* ---- GPU blits ---- */

/*
 * The blit's shaders, in st/mesa's form (lowered IO, texture unit 0): the
 * vertex shader passes attribute 0 (the position, NDC) and attribute 1
 * (the source coordinate) on; the fragment shader samples level 0 of its
 * view (lod 0, no derivatives) into colour buffer 0.
 */
static bool
xd_blit_shaders(struct xd_context *ctx)
{
   struct pipe_context *pctx = &ctx->base;
   const nir_shader_compiler_options *o = pctx->screen->nir_options[MESA_SHADER_VERTEX];

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, o, "xd blit vs");
   nir_def *pos = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 0, .component = 0,
                                 .dest_type = nir_type_float32,
                                 .io_semantics = { .location = VERT_ATTRIB_GENERIC0, .num_slots = 1 });
   nir_def *uv = nir_load_input(&b, 2, 32, nir_imm_int(&b, 0), .base = 1, .component = 0,
                                .dest_type = nir_type_float32,
                                .io_semantics = { .location = VERT_ATTRIB_GENERIC1, .num_slots = 1 });
   nir_store_output(&b, nir_vec4(&b, nir_channel(&b, pos, 0), nir_channel(&b, pos, 1),
                                 nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                    nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf, .component = 0,
                    .src_type = nir_type_float32,
                    .io_semantics = { .location = VARYING_SLOT_POS, .num_slots = 1 });
   nir_store_output(&b, uv, nir_imm_int(&b, 0), .base = 1, .write_mask = 0x3, .component = 0,
                    .src_type = nir_type_float32,
                    .io_semantics = { .location = VARYING_SLOT_VAR0, .num_slots = 1 });
   b.shader->info.io_lowered = true;
   b.shader->info.inputs_read = BITFIELD64_BIT(VERT_ATTRIB_GENERIC0) | BITFIELD64_BIT(VERT_ATTRIB_GENERIC1);
   b.shader->info.outputs_written = BITFIELD64_BIT(VARYING_SLOT_POS) | BITFIELD64_BIT(VARYING_SLOT_VAR0);
   struct pipe_shader_state vs = { .type = PIPE_SHADER_IR_NIR, .ir.nir = b.shader };
   ctx->blit_vs = pctx->create_vs_state(pctx, &vs);

   o = pctx->screen->nir_options[MESA_SHADER_FRAGMENT];
   b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, o, "xd blit fs");
   nir_def *bary = nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_def *tc = nir_load_interpolated_input(&b, 2, 32, bary, nir_imm_int(&b, 0), .base = 0,
                                             .component = 0, .dest_type = nir_type_float32,
                                             .io_semantics = { .location = VARYING_SLOT_VAR0,
                                                               .num_slots = 1 });
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = 0;
   tex->sampler_index = 0;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, tc);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);
   nir_store_output(&b, &tex->def, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .component = 0, .src_type = nir_type_float32,
                    .io_semantics = { .location = FRAG_RESULT_DATA0, .num_slots = 1 });
   b.shader->info.io_lowered = true;
   b.shader->info.inputs_read = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   BITSET_SET(b.shader->info.textures_used, 0);
   BITSET_SET(b.shader->info.samplers_used, 0);
   struct pipe_shader_state fs = { .type = PIPE_SHADER_IR_NIR, .ir.nir = b.shader };
   ctx->blit_fs = pctx->create_fs_state(pctx, &fs);

   ctx->blit_ve = CALLOC_STRUCT(xd_vertex_elements);
   if (ctx->blit_ve) {
      ctx->blit_ve->count = 2;
      for (unsigned i = 0; i < 2; ++i) {
         ctx->blit_ve->e[i].src_offset = 8 * i;
         ctx->blit_ve->e[i].src_stride = 16;
         ctx->blit_ve->e[i].src_format = PIPE_FORMAT_R32G32_FLOAT;
      }
   }
   return ctx->blit_vs && ctx->blit_fs && ctx->blit_ve;
}

/*
 * A colour blit as a draw: the destination level (or layer) bound as the
 * only colour buffer, the source level sampled (GL's pixel centres map
 * onto the source box; nearest or linear, edges clamped; flips by the
 * coordinates; a multisampled source holds its resolved image, sampled
 * as a 2D one), the scissor st/mesa gives, no blending; the context's
 * state swapped for the draw's and put back, the pass submitted. For what
 * the CPU copy does not do fast (scaled or converting blits of larger
 * areas): 30 ms on the CPU for a 1024x1024 linear blit.
 */
bool
xd_draw_blit(struct xd_context *ctx, const struct pipe_blit_info *info)
{
   struct pipe_context *pctx = &ctx->base;
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   const struct pipe_box *sb = &info->src.box, *db = &info->dst.box;

   if (ctx->blit_failed || xd_debug("cpublit") || info->mask != PIPE_MASK_RGBA ||
       info->swizzle_enable || info->render_condition_enable || info->alpha_blend ||
       (src == dst && info->src.level == info->dst.level) ||
       src->target != PIPE_TEXTURE_2D || dst->target != PIPE_TEXTURE_2D ||
       dst->nr_samples > 1 || sb->depth != 1 || db->depth != 1 ||
       util_format_is_depth_or_stencil(info->src.format) ||
       util_format_is_depth_or_stencil(info->dst.format) ||
       util_format_is_pure_integer(info->src.format) ||
       util_format_is_pure_integer(info->dst.format) ||
       util_format_is_compressed(info->src.format) || !xd_tex_format(info->src.format) ||
       !xd_format_renderable(info->dst.format) ||
       ((uint64_t)db->width * db->height < 128 * 128 && src != dst) || ctx->num_so)
      return false;
   if (!ctx->blit_vs && !xd_blit_shaders(ctx)) {
      ctx->blit_failed = true;
      return false;
   }
   const unsigned SW = u_minify(src->width0, info->src.level);
   const unsigned SH = u_minify(src->height0, info->src.level);
   const unsigned DW = u_minify(dst->width0, info->dst.level);
   const unsigned DH = u_minify(dst->height0, info->dst.level);

   struct pipe_sampler_view tmpl;
   u_sampler_view_default_template(&tmpl, src, info->src.format);
   tmpl.u.tex.first_level = tmpl.u.tex.last_level = info->src.level;
   struct pipe_sampler_view *view = pctx->create_sampler_view(pctx, src, &tmpl);
   if (!view)
      return false;
   const struct pipe_sampler_state ss = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = info->filter == PIPE_TEX_FILTER_LINEAR ? PIPE_TEX_FILTER_LINEAR
                                                               : PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = info->filter == PIPE_TEX_FILTER_LINEAR ? PIPE_TEX_FILTER_LINEAR
                                                               : PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
   };

   /* the rectangle: NDC positions of the destination box, source
    * coordinates of the source box (a triangle strip) */
   const float x0 = 2.0f * db->x / DW - 1, x1 = 2.0f * (db->x + db->width) / DW - 1;
   const float y0 = 2.0f * db->y / DH - 1, y1 = 2.0f * (db->y + db->height) / DH - 1;
   const float u0 = (float)sb->x / SW, u1 = (float)(sb->x + sb->width) / SW;
   const float v0 = (float)sb->y / SH, v1 = (float)(sb->y + sb->height) / SH;
   const float verts[16] = { x0, y0, u0, v0, x1, y0, u1, v0, x0, y1, u0, v1, x1, y1, u1, v1 };
   struct pipe_resource *vbuf = NULL;
   unsigned voff = 0;
   u_upload_data_ref(pctx->stream_uploader, 0, sizeof(verts), 16, verts, &voff, &vbuf);
   u_upload_unmap(pctx->stream_uploader);
   if (!vbuf) {
      pipe_sampler_view_reference(&view, NULL);
      return false;
   }

   /* the bound state, kept */
   struct pipe_framebuffer_state saved_fb = { 0 };
   util_copy_framebuffer_state(&saved_fb, &ctx->fb_state);
   struct xd_gfx_shader *vs = ctx->vs, *fs = ctx->fs;
   struct xd_vertex_elements *ve = ctx->ve;
   struct pipe_vertex_buffer vb0 = ctx->vb[0];
   const unsigned num_vb = ctx->num_vb;
   const struct pipe_viewport_state viewport = ctx->viewport;
   const bool has_viewport = ctx->has_viewport;
   const struct pipe_scissor_state scissor = ctx->scissor;
   const unsigned cull = ctx->cull;
   const bool flat_last = ctx->flat_last, scissor_enable = ctx->scissor_enable;
   const bool front_ccw = ctx->front_ccw, rast_discard = ctx->rast_discard;
   const bool clip_halfz = ctx->clip_halfz, offset_tri = ctx->offset_tri;
   struct pipe_blend_state *blend = ctx->blend;
   struct pipe_depth_stencil_alpha_state *dsa = ctx->dsa;
   const unsigned sample_mask = ctx->sample_mask;
   const bool oq_paused = ctx->oq_paused;
   struct pipe_sampler_view *fview = ctx->fs_views[0];
   const uint64_t fsampler = ctx->fs_samplers[0];

   struct pipe_framebuffer_state fb = { .width = DW, .height = DH, .nr_cbufs = 1 };
   fb.cbufs[0].texture = dst;
   fb.cbufs[0].format = info->dst.format;
   fb.cbufs[0].level = info->dst.level;
   fb.cbufs[0].first_layer = fb.cbufs[0].last_layer = db->z;
   xd_set_framebuffer_state(pctx, &fb);
   bool drawn = false;
   if (ctx->target && !ctx->rt_nofit) {
      ctx->vs = ctx->blit_vs;
      ctx->fs = ctx->blit_fs;
      ctx->ve = ctx->blit_ve;
      ctx->vb[0] = (struct pipe_vertex_buffer){ .buffer.resource = vbuf, .buffer_offset = voff };
      ctx->num_vb = 1;
      ctx->viewport = (struct pipe_viewport_state){
         .scale = { DW / 2.0f, DH / 2.0f, 0.5f }, .translate = { DW / 2.0f, DH / 2.0f, 0.5f },
      };
      ctx->has_viewport = true;
      ctx->scissor_enable = info->scissor_enable;
      ctx->scissor = info->scissor;
      ctx->cull = 0;
      ctx->flat_last = ctx->front_ccw = ctx->rast_discard = ctx->clip_halfz = false;
      ctx->offset_tri = false;
      ctx->blend = NULL;
      ctx->dsa = NULL;
      ctx->sample_mask = ~0u;
      ctx->oq_paused = true;
      ctx->fs_views[0] = view;
      ctx->fs_samplers[0] = xd_sampler_word(&ss);
      const struct pipe_draw_info di = { .mode = MESA_PRIM_TRIANGLE_STRIP, .instance_count = 1 };
      const struct pipe_draw_start_count_bias dc = { .start = 0, .count = 4 };
      const unsigned before = util_dynarray_num_elements(&ctx->draws, struct xd_draw);
      xd_draw_vbo(pctx, &di, 0, NULL, &dc, 1);
      drawn = util_dynarray_num_elements(&ctx->draws, struct xd_draw) > before;

      ctx->vs = vs;
      ctx->fs = fs;
      ctx->ve = ve;
      ctx->vb[0] = vb0;
      ctx->num_vb = num_vb;
      ctx->viewport = viewport;
      ctx->has_viewport = has_viewport;
      ctx->scissor = scissor;
      ctx->cull = cull;
      ctx->flat_last = flat_last;
      ctx->scissor_enable = scissor_enable;
      ctx->front_ccw = front_ccw;
      ctx->rast_discard = rast_discard;
      ctx->clip_halfz = clip_halfz;
      ctx->offset_tri = offset_tri;
      ctx->blend = blend;
      ctx->dsa = dsa;
      ctx->sample_mask = sample_mask;
      ctx->oq_paused = oq_paused;
      ctx->fs_views[0] = fview;
      ctx->fs_samplers[0] = fsampler;
   }
   /* the blit's pass runs (the framebuffer changes back) */
   xd_draw_flush(ctx);
   xd_set_framebuffer_state(pctx, &saved_fb);
   util_unreference_framebuffer_state(&saved_fb);
   pipe_resource_reference(&vbuf, NULL);
   pipe_sampler_view_reference(&view, NULL);
   if (!drawn && xd_trace())
      fprintf(stderr, "xdroid: GPU blit %s -> %s not drawn: on the CPU\n",
              util_format_name(info->src.format), util_format_name(info->dst.format));
   return drawn;
}

void
xd_draw_fini(struct xd_context *ctx)
{
   xd_draw_flush(ctx);
   if (ctx->blit_vs)
      xd_delete_gfx_state(&ctx->base, ctx->blit_vs);
   if (ctx->blit_fs)
      xd_delete_gfx_state(&ctx->base, ctx->blit_fs);
   FREE(ctx->blit_ve);
   util_unreference_framebuffer_state(&ctx->fb_state);
   pipe_resource_reference(&ctx->target, NULL);
   for (unsigned i = 0; i < XD_MAX_RTS; ++i)
      pipe_resource_reference(&ctx->cbuf[i].tex, NULL);
   xd_rt_fini(ctx);
   pipe_resource_reference(&ctx->zs, NULL);
   for (unsigned t = 0; t < XD_MAX_TEXTURES; ++t) {
      pipe_sampler_view_reference(&ctx->fs_views[t], NULL);
      pipe_sampler_view_reference(&ctx->vs_views[t], NULL);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->so); ++i)
      pipe_so_target_reference(&ctx->so[i], NULL);
   pipe_resource_reference(&ctx->xfb_spare, NULL);
   pipe_resource_reference(&ctx->oq_buf, NULL);
   if (ctx->primconvert)
      util_primconvert_destroy(ctx->primconvert);
   util_dynarray_fini(&ctx->draws);
   util_dynarray_fini(&ctx->draw_data);
   util_dynarray_fini(&ctx->pass_bufs);
   util_dynarray_fini(&ctx->pass_writes);
   util_dynarray_fini(&ctx->uniforms);
   util_dynarray_fini(&ctx->retired);
}
