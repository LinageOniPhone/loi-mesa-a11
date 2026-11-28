/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Colour attachments through the client's tile programs (x-droid kernel
 * patch 0057). Per render pass:
 *
 *   tile pixel  attachments in index order, each at the next offset
 *               aligned to its component size, 8-bit formats 1 byte per
 *               component, 16-bit 2, 32-bit 4, RGB10A2 4 packed,
 *               RGB10A2UI four uint16 (iOS's buildDrawBufferState); the
 *               total rounded up to 8, 8..64 bytes (G10-CAPTURES-SET4 4)
 *   tile        32x32, or 32x16 for 4 samples or a tile buffer over 32 KiB
 *               (iOS's mrtu4, msaa4); the kernel derives its registers
 *   end of tile a state program loading the PBE descriptors (17, 24 bytes
 *               each: slot i = attachment i, 8 + i its resolve), one
 *               sampler and the tile offsets as uniforms; its main moves
 *               each offset into a register and emits the tile through
 *               the PBE: 71 R (I << 4) (K << 4 | 1) 00 74, I = the slot, K
 *               = 1 for 16-bit tile lanes, 2 for 32-bit ones, 4 for
 *               the rest (measured; XD_EOT_K overrides)
 *   background  a fragment program compiled by x-droid's compiler: each
 *               cleared attachment stores its clear value (uniforms) with
 *               its format's tile store, each loaded one reads its
 *               target's pixel through an image state (texelFetch at the
 *               pixel, clamped to the image: tiles reach past it) and
 *               stores it; no pixel waits (Apple's background programs
 *               have none)
 *   launch      the state programs' launch words carry the tile buffer
 *               size, samples and pixel size (iOS's, every program alike)
 *
 * Multisampling: the tile holds the samples; the end of tile stores only
 * the resolve (slot 8 + i, a single-sample descriptor of the target), as
 * iOS's MultisampleResolve store action does. The multisample resource
 * itself holds that single-sample image: a later pass loads it into every
 * sample (an approximation: the samples' own values are lost between
 * passes; edges drawn in an earlier pass stay resolved, not re-resolved).
 */

#include "xd_rt.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "util/log.h"
#include "util/u_math.h"
#include "util/format/u_format.h"
#include "xd_compiler.h"
#include "xd_context.h"
#include "xd_gl.h"
#include "xd_texture.h"

/* PBE channel selects (2 bits each from bit 15: R, G, B, A) */
#define SEL_R    0x00
#define SEL_RG   0x04
#define SEL_RGBA 0xe4
#define SEL_BGRA 0xc6

#define F8(fmt, F, n, i, ch, sel)     { PIPE_FORMAT_##fmt, F, n, n, 1, i, ch, 0, sel, false, false }
#define F16(fmt, n, i, ty, ch, sel)   { PIPE_FORMAT_##fmt, 1, n, 2 * n, 2, i, ch, ty, sel, false, false }
#define F32(fmt, n, i, ty, ch, sel)   { PIPE_FORMAT_##fmt, 2, n, 4 * n, 4, i, ch, ty, sel, false, false }

static const struct xd_rt_format rt_formats[] = {
   /* unorm8 (F 4), BGRA by the PBE's selects only */
   F8(R8G8B8A8_UNORM, 4, 4, 0, 0x28, SEL_RGBA),
   F8(R8G8B8X8_UNORM, 4, 4, 0, 0x28, SEL_RGBA),
   F8(B8G8R8A8_UNORM, 4, 4, 0, 0x28, SEL_BGRA),
   F8(B8G8R8X8_UNORM, 4, 4, 0, 0x28, SEL_BGRA),
   F8(R8G8_UNORM, 4, 2, 0, 0x0a, SEL_RG),
   F8(R8_UNORM, 4, 1, 0, 0x00, SEL_R),
   /* sRGB (F 10, the PBE's word 1 bit 42) */
   { PIPE_FORMAT_R8G8B8A8_SRGB, 10, 4, 4, 1, 0, 0x28, 0, SEL_RGBA, true, false },
   { PIPE_FORMAT_R8G8B8X8_SRGB, 10, 4, 4, 1, 0, 0x28, 0, SEL_RGBA, true, false },
   { PIPE_FORMAT_B8G8R8A8_SRGB, 10, 4, 4, 1, 0, 0x28, 0, SEL_BGRA, true, false },
   { PIPE_FORMAT_B8G8R8X8_SRGB, 10, 4, 4, 1, 0, 0x28, 0, SEL_BGRA, true, false },
   /* 8-bit integers (F 0, PBE type 0: the bytes copied) */
   F8(R8G8B8A8_UINT, 0, 4, 1, 0x28, SEL_RGBA),
   F8(R8G8B8A8_SINT, 0, 4, 2, 0x28, SEL_RGBA),
   F8(R8G8_UINT, 0, 2, 1, 0x0a, SEL_RG),
   F8(R8G8_SINT, 0, 2, 2, 0x0a, SEL_RG),
   F8(R8_UINT, 0, 1, 1, 0x00, SEL_R),
   F8(R8_SINT, 0, 1, 2, 0x00, SEL_R),
   /* 16-bit integers and floats (F 1, halves) */
   F16(R16G16B16A16_UINT, 4, 1, 2, 0x32, SEL_RGBA),
   F16(R16G16B16A16_SINT, 4, 2, 3, 0x32, SEL_RGBA),
   F16(R16G16B16A16_FLOAT, 4, 0, 4, 0x32, SEL_RGBA),
   F16(R16G16_UINT, 2, 1, 2, 0x23, SEL_RG),
   F16(R16G16_SINT, 2, 2, 3, 0x23, SEL_RG),
   F16(R16G16_FLOAT, 2, 0, 4, 0x23, SEL_RG),
   F16(R16_UINT, 1, 1, 2, 0x09, SEL_R),
   F16(R16_SINT, 1, 2, 3, 0x09, SEL_R),
   F16(R16_FLOAT, 1, 0, 4, 0x09, SEL_R),
   /* 32-bit (F 2) */
   F32(R32G32B32A32_UINT, 4, 1, 2, 0x38, SEL_RGBA),
   F32(R32G32B32A32_SINT, 4, 2, 3, 0x38, SEL_RGBA),
   F32(R32G32B32A32_FLOAT, 4, 0, 4, 0x38, SEL_RGBA),
   F32(R32G32_UINT, 2, 1, 2, 0x31, SEL_RG),
   F32(R32G32_SINT, 2, 2, 3, 0x31, SEL_RG),
   F32(R32G32_FLOAT, 2, 0, 4, 0x31, SEL_RG),
   F32(R32_UINT, 1, 1, 2, 0x21, SEL_R),
   F32(R32_SINT, 1, 2, 3, 0x21, SEL_R),
   F32(R32_FLOAT, 1, 0, 4, 0x21, SEL_R),
   /* RGB10A2: 4 packed bytes (F 8); RGB10A2UI: four uint16 (F 1) */
   { PIPE_FORMAT_R10G10B10A2_UNORM, 8, 4, 4, 4, 0, 0x26, 0, SEL_RGBA, false, false },
   { PIPE_FORMAT_R10G10B10X2_UNORM, 8, 4, 4, 4, 0, 0x26, 0, SEL_RGBA, false, false },
   { PIPE_FORMAT_B10G10R10A2_UNORM, 8, 4, 4, 4, 0, 0x26, 0, SEL_BGRA, false, false },
   { PIPE_FORMAT_R10G10B10A2_UINT, 1, 4, 8, 2, 1, 0x26, 2, SEL_RGBA, false, false },
   /* RG11B10F: 4 packed bytes from halves (F 12) */
   { PIPE_FORMAT_R11G11B10_FLOAT, 12, 3, 4, 4, 0, 0x25, 4, SEL_RGBA, false, false },
   /* packed by the shader into bytes (xd_gl.c), copied by the PBE as RG8
    * or R8 (the kernel's formats 3-7) */
   { PIPE_FORMAT_B5G6R5_UNORM, 4, 2, 2, 1, 0, 0x0a, 0, SEL_RGBA, false, true },
   { PIPE_FORMAT_A4B4G4R4_UNORM, 4, 2, 2, 1, 0, 0x0a, 0, SEL_RGBA, false, true },
   { PIPE_FORMAT_A1B5G5R5_UNORM, 4, 2, 2, 1, 0, 0x0a, 0, SEL_RGBA, false, true },
   { PIPE_FORMAT_B5G5R5A1_UNORM, 4, 2, 2, 1, 0, 0x0a, 0, SEL_RGBA, false, true },
   { PIPE_FORMAT_A8_UNORM, 4, 1, 1, 1, 0, 0x00, 0, SEL_RGBA, false, true },
};

const struct xd_rt_format *
xd_rt_format(enum pipe_format f)
{
   for (unsigned i = 0; i < ARRAY_SIZE(rt_formats); ++i)
      if (rt_formats[i].format == f)
         return &rt_formats[i];
   return NULL;
}

/* the kernel's gfx_mtile_tiles(): tiles of a macrotile */
static unsigned
mtile_tiles(unsigned w, unsigned h)
{
   unsigned tx = (w + 31) / 32, ty = (h + 31) / 32;

   return ((tx + 3) / 4 + 3) / 4 * 4 * (((ty + 3) / 4 + 3) / 4 * 4);
}

bool
xd_rt_layout_make(struct xd_rt_layout *l, const enum pipe_format fmt[XD_MAX_RTS], unsigned nr,
                  unsigned samples, unsigned w, unsigned h)
{
   unsigned off = 0;

   memset(l, 0, sizeof(*l));
   l->nr = MIN2(nr, XD_MAX_RTS);
   for (unsigned i = 0; i < l->nr; ++i) {
      l->format[i] = fmt[i];
      if (fmt[i] == PIPE_FORMAT_NONE)
         continue;
      const struct xd_rt_format *rf = xd_rt_format(fmt[i]);
      if (!rf)
         return false;
      off = align(off, rf->align);
      l->F[i] = rf->F;
      l->offset[i] = off;
      l->comps[i] = rf->comps;
      l->integer[i] = rf->integer;
      l->pack[i] = rf->pack;
      off += rf->bytes;
   }
   l->samples = samples;
   l->pixel_bytes = MAX2(align(off, 8), 8);
   if (l->pixel_bytes > 64)
      return false;
   l->tile_h = samples == 4 || 32 * 32 * samples * l->pixel_bytes > XD_RENDER_MAX_TILE_BYTES ? 16 : 32;
   if (32 * l->tile_h * samples * l->pixel_bytes > XD_RENDER_MAX_TILE_BYTES ||
       mtile_tiles(w, h) * (32 / l->tile_h) > XD_RENDER_MAX_MTILE_UTILES)
      return false;
   return true;
}

uint64_t
xd_rt_launch_bits(const struct xd_rt_layout *l, bool draw)
{
   const unsigned tb = 32 * l->tile_h * l->samples * l->pixel_bytes;
   const uint64_t onehot = tb <= 8192 ? 1u << 19 : tb <= 16384 ? 1u << 20 : 1u << 21;
   const uint64_t sc = l->samples == 4 ? 2 : l->samples == 2 ? 1 : 0;

   return onehot | sc << 22 | (uint64_t)(l->pixel_bytes / 8) << 32 |
          (draw && l->samples > 1 ? 1u << 9 : 0);
}

uint8_t
xd_rt_fs58(unsigned stored)
{
   static const uint8_t pair[3] = { 0x0c, 0x30, 0xc0 };
   unsigned p = 0;

   for (unsigned a = 0; a < XD_MAX_RTS; ++a)
      if (stored >> a & 1)
         p |= a < 3 ? pair[a] : 0x03;
   return ~p & 0xff;
}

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

/* a state program's launch of main (64-byte aligned USC offset) */
static uint64_t
launch(uint32_t main, unsigned chunks, uint64_t bits)
{
   return 0xf | (uint64_t)(chunks & 0xf) << 4 | 1u << 8 | 1u << 16 | bits | 3ull << 36 |
          (uint64_t)(main >> 6) << 38;
}

/* a state-program load: opcode | count << 20 (17, 13: 24-byte image
 * states, 8-byte samplers) or count << 21 (03: 32-bit uniforms, 32 = 0) */
static uint64_t
ld(unsigned op, unsigned count, uint64_t va)
{
   return op | (op == 0x03 ? (uint64_t)(count & 0x1f) << 21 : (uint64_t)count << 20) |
          (va >> 2) << 26;
}

/* the address of a target's level (and cube face, array layer, 3D slice) */
static uint64_t
target_va(const struct xd_rt_target *t)
{
   const struct xd_resource *res = t->res;

   if (!res->twiddled)
      return res->bo->va;
   return res->bo->va + res->level_offset[t->level] + (uint64_t)t->layer * res->layer_stride;
}

/* the PBE descriptor of a target (always 2D, its level's size; as the
 * kernel's: linear rows / 16 - 1 at word 1 bit 44, twiddled 0) */
static void
pbe_desc(uint8_t *p, const struct xd_rt_target *t, const struct xd_rt_format *rf)
{
   const struct xd_resource *res = t->res;
   const uint64_t w = u_minify(res->base.width0, t->level), h = u_minify(res->base.height0, t->level);
   const uint64_t va = target_va(t);

   put64(p, (res->twiddled ? 0x0a : 0x02) | (uint64_t)rf->channels << 5 |
               (uint64_t)rf->type << 12 | (uint64_t)rf->sel << 15 | (w - 1) << 23 | (h - 1) << 37);
   put64(p + 8, (va >> 4 & ((1ull << 36) - 1)) | (rf->srgb ? 1ull << 42 : 0) |
                   (res->twiddled ? 0 : (uint64_t)(res->stride / 16 - 1) << 44));
   put64(p + 16, 0);
}

/* the image state that loads a target's pixels (a 2D level of one level;
 * the format's own swizzle into R, G, B, A; packed formats as their bytes) */
static void
load_state(uint8_t *p, const struct xd_rt_target *t, const struct xd_rt_format *rf)
{
   const struct xd_resource *res = t->res;
   const uint64_t w = u_minify(res->base.width0, t->level), h = u_minify(res->base.height0, t->level);
   const uint64_t va = target_va(t);
   unsigned ch, type, gamma = 0, swz[4] = { 0, 1, 2, 3 };

   if (rf->pack) {
      ch = rf->bytes == 2 ? 0x0a : 0x00;
      type = 0;
   } else {
      const struct xd_tex_format *tf = xd_tex_format(t->format);
      const struct util_format_description *d = util_format_description(t->format);
      ch = tf ? tf->channels : rf->channels;
      type = tf ? tf->type : rf->type;
      gamma = tf ? tf->gamma : 0;
      for (unsigned c = 0; c < 4; ++c)
         swz[c] = d->swizzle[c] <= PIPE_SWIZZLE_W ? d->swizzle[c]
                  : d->swizzle[c] == PIPE_SWIZZLE_1 ? 4 : 5;
   }
   uint64_t w0 = 2 | (res->twiddled ? 1 << 3 : 0) | ch << 5 | type << 12 | (uint64_t)swz[0] << 15 |
                 (uint64_t)swz[1] << 18 | (uint64_t)swz[2] << 21 | (uint64_t)swz[3] << 24 |
                 (w - 1) << 27 | (h - 1) << 41;
   uint64_t w1 = (va >> 2) & 0x3ffffffffcull, w2 = 0;
   if (gamma)
      w1 |= (uint64_t)(gamma == 3 ? 1 : 3) << 44;
   if (!res->twiddled) {
      w1 |= (((uint64_t)res->stride << 42) + 0x3ffffc0000000000ull) & 0x3fffc00000000000ull;
      w1 |= 1ull << 63;
      w2 = ((uint64_t)res->stride * h) >> 4;
   }
   put64(p, w0);
   put64(p + 8, w1);
   put64(p + 16, w2);
}

/* ---- the background program (x-droid's compiler) ---- */

struct bg_key {
   uint8_t nr, load;
   uint8_t F[XD_MAX_RTS], offset[XD_MAX_RTS], comps[XD_MAX_RTS], integer[XD_MAX_RTS];
};

/*
 * Attachment i: cleared, its value in uniforms 4i..4i+3 (floats, or
 * integers for integer formats); loaded, texture i at the pixel, clamped
 * to uniforms 4i, 4i+1 (the last column and row).
 */
static struct xd_bo *
bg_compile(struct xd_context *ctx, const struct bg_key *k, unsigned *chunks)
{
   struct xd_binary bin = { .rt_count = k->nr };

   for (unsigned i = 0; i < k->nr; ++i) {
      bin.rt_format[i] = k->F[i];
      bin.rt_offset[i] = k->offset[i];
      bin.rt_comps[i] = k->comps[i];
      bin.rt_int[i] = k->integer[i];
   }
   nir_shader *nir = xd_background_nir(&bin, k->load);
   const bool isa = getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "isa");
   xd_preprocess_nir(nir);
   if (isa)
      nir_print_shader(nir, stderr);
   bool ok = xd_compile_nir(nir, &bin, isa ? stderr : NULL) && !bin.scratch_bytes;
   ralloc_free(nir);
   if (!ok) {
      mesa_loge("xdroid: the background program cannot be compiled");
      free(bin.code);
      return NULL;
   }
   if (isa) {
      fprintf(stderr, "-- background program (%u bytes):", bin.size);
      for (unsigned i = 0; i < bin.size; ++i)
         fprintf(stderr, " %02x", bin.code[i]);
      fprintf(stderr, "\n");
   }
   struct xd_bo *bo = xd_bo_create(xd_dev(&ctx->base), bin.size, XD_HEAP_USC);
   if (bo)
      memcpy(bo->map, bin.code, bin.size);
   *chunks = CLAMP(DIV_ROUND_UP(bin.nr_halves, 16), 1, 16);
   free(bin.code);
   return bo;
}

static struct xd_rt_bg *
bg_program(struct xd_context *ctx, const struct bg_key *k)
{
   STATIC_ASSERT(sizeof(struct bg_key) <= sizeof(((struct xd_rt_bg *)0)->key));
   uint8_t key[sizeof(((struct xd_rt_bg *)0)->key)] = { 0 };

   memcpy(key, k, sizeof(*k));
   for (unsigned i = 0; i < XD_RT_BG_CACHE; ++i)
      if (ctx->rt_bg[i].code && !memcmp(ctx->rt_bg[i].key, key, sizeof(key)))
         return &ctx->rt_bg[i];
   struct xd_rt_bg *e = &ctx->rt_bg[ctx->rt_bg_next];
   ctx->rt_bg_next = (ctx->rt_bg_next + 1) % XD_RT_BG_CACHE;
   /* (busy until the passes that used it have run: xd_bo_destroy waits) */
   xd_bo_destroy(xd_dev(&ctx->base), e->code);
   e->code = bg_compile(ctx, k, &e->chunks);
   memcpy(e->key, key, sizeof(key));
   return e->code ? e : NULL;
}

void
xd_rt_fini(struct xd_context *ctx)
{
   for (unsigned i = 0; i < XD_RT_BG_CACHE; ++i) {
      xd_bo_destroy(xd_dev(&ctx->base), ctx->rt_bg[i].code);
      ctx->rt_bg[i].code = NULL;
   }
}

/* ---- the pass ---- */

/* data block offsets */
#define D_PBE      0x000 /* 16 PBE descriptors */
#define D_SAMPLER  0x180 /* the end of tile's sampler */
#define D_EOT_UNI  0x190 /* the end of tile's tile offsets, a word per store */
#define D_BG_TEX   0x200 /* the background's image states (8) */
#define D_BG_SAMP  0x2c0 /* ... samplers (8) */
#define D_BG_UNI   0x300 /* ... uniforms: 16 bytes per attachment */
/* USC offsets */
#define U_BG_STATE  0x000
#define U_EOT_STATE 0x040
#define U_EOT_MAIN  0x080

#define XD_SAMPLER_NEAREST_CLAMP 0x00c00780000e0000ull
#define XD_SAMPLER_EOT           0x00000340000e0000ull /* iOS's and the kernel's */

static unsigned
env_k(const char *name, unsigned def)
{
   const char *v = getenv(name);
   return v ? (unsigned)strtoul(v, NULL, 0) & 0xf : def;
}

bool
xd_rt_build(struct xd_context *ctx, const struct xd_rt_layout *l,
            const struct xd_rt_target t[XD_MAX_RTS], unsigned W, unsigned H, uint8_t *usc,
            uint64_t usc_va, uint8_t *data, uint64_t data_va, struct xd_apple_render *r,
            struct xd_bo **bg_code)
{
   const bool trace = getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "trace");
   const bool shared_r0 = getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "eot-r0");
   /* K: the tile's lane size, 1 for 16-bit lanes (F 1; RGB10A2UI's
    * packing needs it, RGBA16 takes 4 too), 2 for 32-bit ones (F 2: 4
    * stores zeros), 4 otherwise; measured on the phone (gles-test
    * rtformats, fragment_out) */
   const char *ek = getenv("XD_EOT_K"), *ekr = getenv("XD_EOT_RESOLVE_K");
   const uint64_t bits = xd_rt_launch_bits(l, false);
   const uint32_t uoff = (uint32_t)(usc_va - XD_USC_BASE);
   struct bg_key k;
   unsigned nload = 0, nstore = 0, off;

   memset(data, 0, XD_RT_DATA_SIZE);
   memset(usc, 0, XD_RT_USC_SIZE);
   memset(&k, 0, sizeof(k));
   k.nr = l->nr;

   /* end of tile: descriptors, the offsets of the slots stored, main */
   uint8_t *m = usc + U_EOT_MAIN;
   for (unsigned i = 0; i < l->nr; ++i) {
      if (!l->comps[i] || !t[i].res)
         continue;
      const struct xd_rt_format *rf = xd_rt_format(l->format[i]);
      const unsigned slot = l->samples > 1 ? 8 + i : i;
      pbe_desc(data + D_PBE + 24 * slot, &t[i], rf);
      put32(data + D_EOT_UNI + 4 * nstore, l->offset[i]);
      /* mov r(j)l, u(j)l; 71 R (slot << 4) (K << 4 | 1) 00 74 (R: the
       * register as a half index << 2 | 1, agc.eot's 01 = r0l) */
      const unsigned reg = shared_r0 ? 0 : 2 * nstore;
      *m++ = 0x02; *m++ = reg; *m++ = 2 * nstore; *m++ = 0x00;
      *m++ = 0x71; *m++ = reg << 2 | 1; *m++ = slot << 4;
      unsigned K = l->F[i] == 2 ? 2 : l->F[i] == 1 ? 1 : 4;
      if (ek)
         K = env_k("XD_EOT_K", K);
      if (l->samples > 1 && ekr)
         K = env_k("XD_EOT_RESOLVE_K", K);
      *m++ = K << 4 | 1; *m++ = 0x00; *m++ = 0x74;
      nstore++;

      k.F[i] = l->F[i];
      k.offset[i] = l->offset[i];
      k.comps[i] = l->comps[i];
      k.integer[i] = l->integer[i];
      if (!t[i].clear) {
         k.load |= 1 << i;
         load_state(data + D_BG_TEX + 24 * i, &t[i], rf);
         put64(data + D_BG_SAMP + 8 * i, XD_SAMPLER_NEAREST_CLAMP);
         const uint32_t last[2] = { u_minify(t[i].res->base.width0, t[i].level) - 1,
                                    u_minify(t[i].res->base.height0, t[i].level) - 1 };
         memcpy(data + D_BG_UNI + 16 * i, last, 8);
         nload = i + 1;
      } else if (rf->pack) {
         uint32_t c[4];
         xd_gl_pack16_clear(l->format[i], t[i].clear_raw, c);
         memcpy(data + D_BG_UNI + 16 * i, c, 16);
      } else {
         memcpy(data + D_BG_UNI + 16 * i, t[i].clear_raw, 16);
      }
   }
   *m++ = 0x08; *m++ = 0x01;
   assert(m <= usc + XD_RT_USC_SIZE);
   if (!nstore) {
      mesa_loge("xdroid: a pass without colour attachments is not supported yet");
      return false;
   }
   const unsigned nslots = l->samples > 1 ? 16 : 8;
   put64(data + D_SAMPLER, XD_SAMPLER_EOT);
   off = U_EOT_STATE;
   put64(usc + off, ld(0x17, nslots, data_va + D_PBE)); off += 8;
   put64(usc + off, ld(0x13, 1, data_va + D_SAMPLER)); off += 8;
   put64(usc + off, ld(0x03, nstore, data_va + D_EOT_UNI)); off += 8;
   put64(usc + off, launch(uoff + U_EOT_MAIN, 3, bits)); off += 8;
   usc[off++] = 0x08; usc[off++] = 0x01;
   r->eot_prog[0] = 0xffff8000 | 2 | nslots / 8 << 4 | 1 << 9;
   r->eot_prog[1] = (uoff + U_EOT_STATE) | 1 << 2;

   /* background: image states and samplers of the loaded targets, the
    * uniforms, the compiled program */
   struct xd_rt_bg *bg = bg_program(ctx, &k);
   if (!bg)
      return false;
   off = U_BG_STATE;
   if (nload) {
      put64(usc + off, ld(0x17, nload, data_va + D_BG_TEX)); off += 8;
      put64(usc + off, ld(0x13, nload, data_va + D_BG_SAMP)); off += 8;
   }
   put64(usc + off, ld(0x03, 4 * l->nr, data_va + D_BG_UNI)); off += 8;
   put64(usc + off, launch((uint32_t)(bg->code->va - XD_USC_BASE), bg->chunks, bits)); off += 8;
   usc[off++] = 0x08; usc[off++] = 0x01;
   r->bg_prog[0] = 2 | DIV_ROUND_UP(nload, 8) << 4 | DIV_ROUND_UP(nload, 4) << 9;
   r->bg_prog[1] = (uoff + U_BG_STATE) | 1 << 2;
   *bg_code = bg->code;

   r->samples = l->samples;
   r->pixel_bytes = l->pixel_bytes;
   r->tile_h = l->tile_h;

   if (trace) {
      fprintf(stderr, "xdroid: tile programs: %u attachments, %u samples, %u-byte pixel, 32x%u "
              "tiles, loads %#x:", l->nr, l->samples, l->pixel_bytes, l->tile_h, k.load);
      for (unsigned i = 0; i < l->nr; ++i)
         if (l->comps[i])
            fprintf(stderr, " [%u] %s F%u +%u", i, util_format_short_name(l->format[i]), l->F[i],
                    l->offset[i]);
      fprintf(stderr, "\n");
      for (unsigned s = 0; s < 16; ++s) {
         const uint8_t *p = data + D_PBE + 24 * s;
         uint64_t w0, w1;
         memcpy(&w0, p, 8);
         memcpy(&w1, p + 8, 8);
         if (w0)
            fprintf(stderr, "xdroid:   PBE slot %u: %016" PRIx64 " %016" PRIx64 "\n", s, w0, w1);
      }
   }
   (void)W;
   (void)H;
   return true;
}
