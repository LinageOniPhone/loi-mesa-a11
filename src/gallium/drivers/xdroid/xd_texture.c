/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * Textures and samplers, as iOS's A11 Metal driver (AGXMetalA11) builds
 * them (docs/MESA-G10.md "Textures"):
 *
 * - formats: AGX::G10::TextureFormatTable records hold Asahi's channel
 *   codes (R8G8B8A8 0x28, R5G6B5 0x0b, ...), channel 0 in the lowest bits,
 *   and a type (unorm 0, snorm 1, float 4); the order of the components is
 *   the image state's swizzle, here the format's composed with the view's;
 * - the image state (ImageStateEncoderGen3<G10>): word 0 = dimension (2D 2)
 *   | twiddled << 3 | channels << 5 | type << 12 | swizzle R, G, B, A << 15,
 *   18, 21, 24 (0-3 a channel, 4 one, 5 zero) | width - 1 << 27 | height -
 *   1 << 41 | levels - 1 << 59 | mipmapped << 63; word 1 = address >> 2 |
 *   (linear: row pitch / 16 - 1 << 46, bit 63); word 2 (linear) = the layer
 *   stride / 16;
 * - twiddled levels (getLevelOffset): each the level-0 size padded to powers
 *   of two and halved per level (at least 1), back to back at 128-byte
 *   alignment; inside a level, the y and x address bits interleave, y
 *   first, as long as both have bits, then the longer side's go on top
 *   (agxsTwiddleAddressCommon's masks); a cube map's six faces each hold
 *   the levels, a face aligned to 16 KiB from 16 KiB up (image state word 1
 *   bit 62), else to 128 bytes (the layer size iOS's getPlaneSize
 *   multiplies by 6); its image state has dimension 6;
 * - the sampler (SamplerStateEncoderGen3<G10>): min and max LOD in 1/64
 *   (bits 0-9, 10-19, up to 14), mag linear 23, min linear 25, mip nearest
 *   27 / linear 28, wrap S, T, R at 29, 32, 35 (0 clamp to edge, 1 repeat,
 *   2 mirrored repeat, 3 clamp to border), pixel coordinates 38, compare
 *   function 39-41 (6 when unused) and enable 42.
 */

#include "xd_texture.h"

#include <stdlib.h>
#include <string.h>

#include "util/format/u_format.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "xd_context.h"

static const struct xd_tex_format formats[] = {
   { PIPE_FORMAT_R8G8B8A8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_R8G8B8X8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_B8G8R8A8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_B8G8R8X8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_A8B8G8R8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_X8B8G8R8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_A8R8G8B8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_X8R8G8B8_UNORM, 0x28, 0, 4 },
   { PIPE_FORMAT_B5G6R5_UNORM, 0x0b, 0, 2 },
   { PIPE_FORMAT_R5G6B5_UNORM, 0x0b, 0, 2 },
   { PIPE_FORMAT_R4G4B4A4_UNORM, 0x0c, 0, 2 },
   { PIPE_FORMAT_B4G4R4A4_UNORM, 0x0c, 0, 2 },
   { PIPE_FORMAT_A4B4G4R4_UNORM, 0x0c, 0, 2 },
   { PIPE_FORMAT_A4R4G4B4_UNORM, 0x0c, 0, 2 },
   { PIPE_FORMAT_B4G4R4X4_UNORM, 0x0c, 0, 2 },
   { PIPE_FORMAT_R5G5B5A1_UNORM, 0x0e, 0, 2 },
   { PIPE_FORMAT_B5G5R5A1_UNORM, 0x0e, 0, 2 },
   { PIPE_FORMAT_B5G5R5X1_UNORM, 0x0e, 0, 2 },
   { PIPE_FORMAT_A1B5G5R5_UNORM, 0x0d, 0, 2 }, /* A1R5G5B5: alpha in bit 0 */
   { PIPE_FORMAT_R8_UNORM, 0x00, 0, 1 },
   { PIPE_FORMAT_A8_UNORM, 0x00, 0, 1 },
   { PIPE_FORMAT_L8_UNORM, 0x00, 0, 1 },
   { PIPE_FORMAT_I8_UNORM, 0x00, 0, 1 },
   { PIPE_FORMAT_R8G8_UNORM, 0x0a, 0, 2 },
   { PIPE_FORMAT_L8A8_UNORM, 0x0a, 0, 2 },
   /* OpenGL ES 3.0's formats (docs/G10-GLES3-FACTS.md: AGXMetalA11's
    * TextureFormatTable, type 0 unorm, 1 snorm, 2 uint, 3 sint, 4 float) */
   { PIPE_FORMAT_R8_SNORM, 0x00, 1, 1 },
   { PIPE_FORMAT_R8G8_SNORM, 0x0a, 1, 2 },
   { PIPE_FORMAT_R8G8B8A8_SNORM, 0x28, 1, 4 },
   { PIPE_FORMAT_R8G8B8X8_SNORM, 0x28, 1, 4 },
   { PIPE_FORMAT_R8_UINT, 0x00, 2, 1 },
   { PIPE_FORMAT_R8_SINT, 0x00, 3, 1 },
   { PIPE_FORMAT_R8G8_UINT, 0x0a, 2, 2 },
   { PIPE_FORMAT_R8G8_SINT, 0x0a, 3, 2 },
   { PIPE_FORMAT_R8G8B8A8_UINT, 0x28, 2, 4 },
   { PIPE_FORMAT_R8G8B8A8_SINT, 0x28, 3, 4 },
   { PIPE_FORMAT_R8G8B8X8_UINT, 0x28, 2, 4 },
   { PIPE_FORMAT_R8G8B8X8_SINT, 0x28, 3, 4 },
   { PIPE_FORMAT_R16_UNORM, 0x09, 0, 2 },
   { PIPE_FORMAT_R16_SNORM, 0x09, 1, 2 },
   { PIPE_FORMAT_R16_UINT, 0x09, 2, 2 },
   { PIPE_FORMAT_R16_SINT, 0x09, 3, 2 },
   { PIPE_FORMAT_R16_FLOAT, 0x09, 4, 2 },
   { PIPE_FORMAT_A16_FLOAT, 0x09, 4, 2 },
   { PIPE_FORMAT_L16_FLOAT, 0x09, 4, 2 },
   { PIPE_FORMAT_I16_FLOAT, 0x09, 4, 2 },
   { PIPE_FORMAT_R16G16_UNORM, 0x23, 0, 4 },
   { PIPE_FORMAT_R16G16_SNORM, 0x23, 1, 4 },
   { PIPE_FORMAT_R16G16_UINT, 0x23, 2, 4 },
   { PIPE_FORMAT_R16G16_SINT, 0x23, 3, 4 },
   { PIPE_FORMAT_R16G16_FLOAT, 0x23, 4, 4 },
   { PIPE_FORMAT_L16A16_FLOAT, 0x23, 4, 4 },
   { PIPE_FORMAT_R16G16B16A16_UNORM, 0x32, 0, 8 },
   { PIPE_FORMAT_R16G16B16A16_SNORM, 0x32, 1, 8 },
   { PIPE_FORMAT_R16G16B16A16_UINT, 0x32, 2, 8 },
   { PIPE_FORMAT_R16G16B16A16_SINT, 0x32, 3, 8 },
   { PIPE_FORMAT_R16G16B16A16_FLOAT, 0x32, 4, 8 },
   { PIPE_FORMAT_R16G16B16X16_FLOAT, 0x32, 4, 8 },
   { PIPE_FORMAT_R16G16B16X16_UINT, 0x32, 2, 8 },
   { PIPE_FORMAT_R16G16B16X16_SINT, 0x32, 3, 8 },
   { PIPE_FORMAT_R32_UINT, 0x21, 2, 4 },
   { PIPE_FORMAT_R32_SINT, 0x21, 3, 4 },
   { PIPE_FORMAT_R32_FLOAT, 0x21, 4, 4 },
   { PIPE_FORMAT_A32_FLOAT, 0x21, 4, 4 },
   { PIPE_FORMAT_L32_FLOAT, 0x21, 4, 4 },
   { PIPE_FORMAT_I32_FLOAT, 0x21, 4, 4 },
   { PIPE_FORMAT_R32G32_UINT, 0x31, 2, 8 },
   { PIPE_FORMAT_R32G32_SINT, 0x31, 3, 8 },
   { PIPE_FORMAT_R32G32_FLOAT, 0x31, 4, 8 },
   { PIPE_FORMAT_L32A32_FLOAT, 0x31, 4, 8 },
   { PIPE_FORMAT_R32G32B32A32_UINT, 0x38, 2, 16 },
   { PIPE_FORMAT_R32G32B32A32_SINT, 0x38, 3, 16 },
   { PIPE_FORMAT_R32G32B32A32_FLOAT, 0x38, 4, 16 },
   { PIPE_FORMAT_R32G32B32X32_FLOAT, 0x38, 4, 16 },
   { PIPE_FORMAT_R32G32B32X32_UINT, 0x38, 2, 16 },
   { PIPE_FORMAT_R32G32B32X32_SINT, 0x38, 3, 16 },
   { PIPE_FORMAT_R10G10B10A2_UNORM, 0x26, 0, 4 },
   { PIPE_FORMAT_R10G10B10X2_UNORM, 0x26, 0, 4 },
   { PIPE_FORMAT_B10G10R10A2_UNORM, 0x26, 0, 4 },
   { PIPE_FORMAT_R10G10B10A2_UINT, 0x26, 2, 4 },
   { PIPE_FORMAT_R11G11B10_FLOAT, 0x25, 4, 4 },
   { PIPE_FORMAT_R9G9B9E5_FLOAT, 0x27, 4, 4 },
   /* depth cube maps and 2D arrays (sampled, not drawn into): twiddled like
    * colour textures, 16-bit unorm or 32-bit float (Z24 converted to float
    * on upload: xd_depth_convert), AGXMetalA11's Depth16Unorm and
    * Depth32Float codes; 2D depth textures are the depth plane instead */
   { PIPE_FORMAT_Z16_UNORM, 0x09, 0, 2 },
   { PIPE_FORMAT_Z32_FLOAT, 0x21, 4, 4 },
   { PIPE_FORMAT_Z24X8_UNORM, 0x21, 4, 4 },
   { PIPE_FORMAT_Z24_UNORM_S8_UINT, 0x21, 4, 4 },
   { PIPE_FORMAT_X8Z24_UNORM, 0x21, 4, 4 },
   { PIPE_FORMAT_S8_UINT_Z24_UNORM, 0x21, 4, 4 },
   { PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, 0x21, 4, 4 },
   /* sRGB: the linear format's code and the image state's gamma bits */
   { PIPE_FORMAT_R8G8B8A8_SRGB, 0x28, 0, 4, 3 },
   { PIPE_FORMAT_R8G8B8X8_SRGB, 0x28, 0, 4, 3 },
   { PIPE_FORMAT_B8G8R8A8_SRGB, 0x28, 0, 4, 3 },
   { PIPE_FORMAT_B8G8R8X8_SRGB, 0x28, 0, 4, 3 },
   { PIPE_FORMAT_R8_SRGB, 0x00, 0, 1, 1 },
   { PIPE_FORMAT_R8G8_SRGB, 0x0a, 0, 2, 2 },
};

const struct xd_tex_format *
xd_tex_format(enum pipe_format f)
{
   for (unsigned i = 0; i < ARRAY_SIZE(formats); ++i)
      if (formats[i].format == f)
         return &formats[i];
   return NULL;
}

static const struct xd_tex_format zs_r32 = { PIPE_FORMAT_R32_FLOAT, 0x21, 4, 4 };
static const struct xd_tex_format zs_r16 = { PIPE_FORMAT_R16_UNORM, 0x09, 0, 2 };

const struct xd_tex_format *
xd_tex_format_zs(const struct xd_resource *res)
{
   return res->depth16 ? &zs_r16 : &zs_r32;
}

/*
 * A depth-stencil buffer's bytes as the CPU sees them: pixel x, y at its
 * 32x32 tile's place (xd_zs_tile) times the tile's bytes plus its place in
 * the tile (the texture twiddle of 32x32), the depth plane from 0, the
 * stencil plane after it at the next 16 KiB (or in the separate stencil
 * buffer), through the buffer's page table (xd_bo_span_ptr: only the
 * pages tiles land in are backed, one after another).
 */
static uint64_t
xd_zs_index(unsigned x, unsigned y, unsigned w, unsigned h)
{
   static uint32_t mx, my;
   if (!mx)
      xd_twiddle_masks(32, 32, &mx, &my);
   return xd_zs_tile(x / 32, y / 32, (w + 31) / 32, (h + 31) / 32) * 1024 +
          (xd_pdep(x % 32, mx) | xd_pdep(y % 32, my));
}

/* (multisampled: each pixel's samples one after another, the stencil
 * plane after every sample's depth at the next 16 KiB: the msaazs dumps,
 * kernel patch 0057) */
static unsigned
xd_zs_samples(const struct xd_resource *res)
{
   return MAX2(res->base.nr_samples, 1);
}

static uint64_t
xd_zs_stencil_offset(const struct xd_resource *res)
{
   return (xd_zs_samples(res) * XD_DEPTH_SIZE(res->base.width0, res->base.height0) + 16383) &
          ~16383ull;
}

static uint8_t *
xd_zs_depth_ptr(struct xd_resource *res, uint64_t i, unsigned s)
{
   return xd_bo_span_ptr(res->bo, (i * xd_zs_samples(res) + s) * (res->depth16 ? 2 : 4));
}

static uint8_t *
xd_zs_stencil_ptr(struct xd_resource *res, uint64_t i, unsigned s)
{
   i = i * xd_zs_samples(res) + s;
   if (res->sbo)
      return i < res->sbo->size ? (uint8_t *)res->sbo->map + i : NULL;
   return xd_bo_span_ptr(res->bo, xd_zs_stencil_offset(res) + i);
}

void
xd_zs_materialize(struct xd_resource *res)
{
   const unsigned w = res->base.width0, h = res->base.height0;

   if (!res->bo->map)
      return;
   if (!res->depth_valid || (res->stencil && !res->stencil_valid))
      xd_bo_wait(&xd_screen(res->base.screen)->dev, res->bo);
   /* page by page: every backed page of the plane */
   if (!res->depth_valid) {
      const uint64_t n = xd_zs_samples(res) *
                         (res->depth16 ? XD_DEPTH16_SIZE(w, h) : XD_DEPTH_SIZE(w, h));
      for (uint64_t off = 0; off < n; off += XD_PAGE) {
         uint8_t *p = xd_bo_span_ptr(res->bo, off);
         const uint64_t len = MIN2(XD_PAGE, n - off);
         if (!p || res->no_depth)
            continue;
         if (res->depth16) {
            for (uint64_t k = 0; k < len / 2; ++k)
               ((uint16_t *)p)[k] = res->depth_clear;
         } else {
            for (uint64_t k = 0; k < len / 4; ++k)
               ((uint32_t *)p)[k] = res->depth_clear;
         }
      }
      res->depth_valid = true;
   }
   if (res->stencil && !res->stencil_valid) {
      const uint64_t n = xd_zs_samples(res) * XD_STENCIL_SIZE(w, h);
      if (res->sbo) {
         memset(res->sbo->map, res->stencil_clear, MIN2(n, res->sbo->size));
      } else {
         const uint64_t s0 = xd_zs_stencil_offset(res);
         for (uint64_t off = 0; off < n; off += XD_PAGE) {
            uint8_t *p = xd_bo_span_ptr(res->bo, s0 + off);
            if (p)
               memset(p, res->stencil_clear, MIN2(XD_PAGE, n - off));
         }
      }
      res->stencil_valid = true;
   }
}

void
xd_zs_copy_box(struct xd_resource *res, const struct pipe_box *box, uint8_t *lin,
               unsigned lin_stride, bool to_texture)
{
   const enum pipe_format f = res->base.format;
   const unsigned w = res->base.width0, h = res->base.height0;
   const unsigned bpp = util_format_get_blocksize(f);

   for (int y = 0; y < box->height; ++y) {
      uint8_t *l = lin + (size_t)y * lin_stride;

      for (int x = 0; x < box->width; ++x, l += bpp) {
         const uint64_t i = xd_zs_index(box->x + x, box->y + y, w, h);
         /* reads take sample 0 (a resolve may take any), writes go to
          * every sample (dp/sp: sample 0; the loop at the end copies) */
         uint8_t *dp = res->no_depth ? NULL : xd_zs_depth_ptr(res, i, 0);
         uint8_t *sp = res->stencil ? xd_zs_stencil_ptr(res, i, 0) : NULL;
         uint32_t v = 0, s = 0;
         float d = 1.0f;

         const unsigned ns = to_texture ? xd_zs_samples(res) : 1;
         if (f == PIPE_FORMAT_S8_UINT) {
            for (unsigned k = 0; k < ns && to_texture; ++k)
               if ((sp = xd_zs_stencil_ptr(res, i, k)))
                  *sp = l[0];
            if (!to_texture)
               l[0] = sp ? *sp : 0;
            continue;
         }
         if (f == PIPE_FORMAT_Z16_UNORM) {
            for (unsigned k = 0; k < ns && to_texture; ++k)
               if ((dp = xd_zs_depth_ptr(res, i, k)))
                  memcpy(dp, l, 2);
            if (!to_texture)
               memcpy(l, dp ? dp : (uint8_t *)&res->depth_clear, 2);
            continue;
         }
         if (to_texture) {
            memcpy(&v, l, 4);
            switch (f) {
            case PIPE_FORMAT_Z32_FLOAT: memcpy(&d, &v, 4); break;
            case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: memcpy(&d, &v, 4); s = l[4]; break;
            case PIPE_FORMAT_X8Z24_UNORM:
            case PIPE_FORMAT_S8_UINT_Z24_UNORM: d = (v >> 8) / 16777215.0f; s = v & 0xff; break;
            default: d = (v & 0xffffff) / 16777215.0f; s = v >> 24; break; /* Z24X8, Z24S8 */
            }
            /* a 24-bit depth the staging copy did not change keeps the
             * plane's float (the round trip through 24 bits would move it:
             * a stencil-only write, then a depth test) */
            const bool d24 = f != PIPE_FORMAT_Z32_FLOAT && f != PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
            float d0;
            if (d24 && dp) {
               memcpy(&d0, dp, 4);
               if (xd_unorm24(d0) == xd_unorm24(d))
                  d = d0;
            }
            for (unsigned k = 0; k < ns; ++k) {
               if (dp && (dp = xd_zs_depth_ptr(res, i, k)))
                  memcpy(dp, &d, 4);
               if (sp && (sp = xd_zs_stencil_ptr(res, i, k)))
                  *sp = s;
            }
         } else {
            if (dp)
               memcpy(&d, dp, 4);
            const uint32_t z = xd_unorm24(d);
            s = sp ? *sp : 0;
            if (f == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
               memcpy(l, &d, 4);
               l[4] = s;
               l[5] = l[6] = l[7] = 0;
               continue;
            }
            switch (f) {
            case PIPE_FORMAT_Z32_FLOAT: memcpy(&v, &d, 4); break;
            case PIPE_FORMAT_X8Z24_UNORM:
            case PIPE_FORMAT_S8_UINT_Z24_UNORM: v = z << 8 | s; break;
            default: v = z | s << 24; break;
            }
            memcpy(l, &v, 4);
         }
      }
   }
}

uint64_t
xd_tex_layout(struct xd_resource *res)
{
   const unsigned bpp = xd_tex_format(res->base.format)->bpp;
   uint64_t off = 0;

   for (unsigned l = 0; l <= res->base.last_level; ++l) {
      res->level_offset[l] = off;
      off += ALIGN_POT((uint64_t)bpp * xd_tex_level_pw(res, l) * xd_tex_level_ph(res, l), 128);
   }
   /* a mipmapped texture's layer stride as if the chain went down to 1x1,
    * as the sampler reads it (texstorage3d with fewer levels than the full
    * chain); one level: that level only (XD_LAYER_PARTIAL=1: the levels
    * allocated only) */
   uint64_t full = off;
   /* (a 3D texture's chain counts its depth too) */
   /* GL's full chain: floor(log2(the largest side)) + 1 levels (of the
    * real size, not the padded one) */
   const unsigned top = util_logbase2(MAX3(res->base.width0, res->base.height0,
                                           res->base.target == PIPE_TEXTURE_3D ? res->base.depth0 : 1));
   if (res->base.last_level && !getenv("XD_LAYER_PARTIAL"))
      for (unsigned l = res->base.last_level + 1; l <= top; ++l)
         full += ALIGN_POT((uint64_t)bpp * xd_tex_level_pw(res, l) * xd_tex_level_ph(res, l), 128);
   res->layer_stride = ALIGN_POT(full, full >= 16384 ? 16384 : 128);
   off = full;
   return xd_tex_layers(res) > 1 ? res->layer_stride * xd_tex_layers(res) : off;
}

void
xd_twiddle_masks(unsigned pw, unsigned ph, uint32_t *mx, uint32_t *my)
{
   const unsigned wl = util_logbase2(pw), hl = util_logbase2(ph);
   unsigned pos = 0;

   *mx = *my = 0;
   for (unsigned i = 0; i < wl || i < hl; ++i) {
      if (i < hl)
         *my |= 1u << pos++;
      if (i < wl)
         *mx |= 1u << pos++;
   }
}

uint32_t
xd_pdep(uint32_t v, uint32_t m)
{
   uint32_t r = 0;

   for (uint32_t b = 1; m; b <<= 1, m &= m - 1)
      if (v & b)
         r |= m & -m;
   return r;
}

void
xd_tex_copy_box(struct xd_resource *res, unsigned level, const struct pipe_box *box,
                uint8_t *lin, unsigned lin_stride, bool to_texture)
{
   const unsigned bpp = xd_tex_format(res->base.format)->bpp;
   uint8_t *base = (uint8_t *)res->bo->map + res->level_offset[level] +
                   (uint64_t)box->z * res->layer_stride;
   uint32_t mx, my, *col = malloc(sizeof(uint32_t) * box->width);

   if (!col)
      return;
   /* the level's own size padded (iOS hands the twiddle and the PBE the
    * level's size); the offsets pad level 0 and halve it */
   xd_twiddle_masks(util_next_power_of_two(u_minify(res->base.width0, level)),
                    util_next_power_of_two(u_minify(res->base.height0, level)), &mx, &my);
   for (int x = 0; x < box->width; ++x)
      col[x] = xd_pdep(box->x + x, mx) * bpp;
   /* a texel at a time as one load and store of its size (memcpy with a
    * size known only at run time was a call per texel: a 1024x1024 upload
    * took 5 ms); the row's twiddled offset steps by the masked increment */
#define XD_TWIDDLE_ROWS(T)                                                              \
   for (int y = 0; y < box->height; ++y) {                                              \
      uint8_t *row = base + (size_t)xd_pdep(box->y + y, my) * bpp;                      \
      uint8_t *l = lin + (size_t)y * lin_stride;                                        \
      if (to_texture)                                                                   \
         for (int x = 0; x < box->width; ++x) {                                         \
            T v;                                                                        \
            memcpy(&v, l + x * sizeof(T), sizeof(T));                                   \
            memcpy(row + col[x], &v, sizeof(T));                                        \
         }                                                                              \
      else                                                                              \
         for (int x = 0; x < box->width; ++x) {                                         \
            T v;                                                                        \
            memcpy(&v, row + col[x], sizeof(T));                                        \
            memcpy(l + x * sizeof(T), &v, sizeof(T));                                   \
         }                                                                              \
   }
   typedef struct { uint64_t a, b; } xd_u128;
   switch (bpp) {
   case 1: XD_TWIDDLE_ROWS(uint8_t) break;
   case 2: XD_TWIDDLE_ROWS(uint16_t) break;
   case 4: XD_TWIDDLE_ROWS(uint32_t) break;
   case 8: XD_TWIDDLE_ROWS(uint64_t) break;
   case 16: XD_TWIDDLE_ROWS(xd_u128) break;
   default:
      for (int y = 0; y < box->height; ++y) {
         uint8_t *row = base + (size_t)xd_pdep(box->y + y, my) * bpp;
         uint8_t *l = lin + (size_t)y * lin_stride;

         for (int x = 0; x < box->width; ++x) {
            if (to_texture)
               memcpy(row + col[x], l + x * bpp, bpp);
            else
               memcpy(l + x * bpp, row + col[x], bpp);
         }
      }
   }
#undef XD_TWIDDLE_ROWS
   free(col);
}

/* gallium's swizzle (X-W, 0, 1) to the image state's (0-3, 4 one, 5 zero) */
static uint8_t
hw_swizzle(unsigned s)
{
   return s == PIPE_SWIZZLE_0 ? 5 : s == PIPE_SWIZZLE_1 ? 4 : s;
}

void
xd_image_state(const struct xd_sampler_view *v, uint64_t w[3])
{
   const struct xd_resource *res = xd_resource(v->base.texture);
   /* the depth plane: 2D depth textures (layered ones are twiddled) */
   const bool zs = xd_format_depth(res->base.format) && !res->twiddled;
   const struct xd_tex_format *f = zs ? xd_tex_format_zs(res) : xd_tex_format(v->base.format);
   /* 2D textures from the view's base level (GL's TEXTURE_BASE_LEVEL) to
    * its last (MAX_LEVEL): that level's address and size, the levels after
    * it (a level's place follows from the sizes before it). Layered ones
    * keep the whole chain (the hardware finds the layers from it): their
    * levels are clamped in the sampler word instead (xd_sampler_levels) */
   const bool layered_tex = res->base.target != PIPE_TEXTURE_2D;
   const unsigned bl = res->twiddled && !layered_tex
                          ? MIN2(v->base.u.tex.first_level, res->base.last_level) : 0;
   const unsigned ll = layered_tex ? res->base.last_level
                                   : MAX2(MIN2(v->base.u.tex.last_level, res->base.last_level), bl);
   const uint64_t levels = res->twiddled ? ll - bl + 1 : 1;
   const uint64_t width = u_minify(res->base.width0, bl), height = u_minify(res->base.height0, bl);

   const bool cube = res->base.target == PIPE_TEXTURE_CUBE;
   const bool layered = cube || res->base.target == PIPE_TEXTURE_2D_ARRAY ||
                        res->base.target == PIPE_TEXTURE_3D;
   /* the dimension (ImageStateEncoderGen3<G10>): 2 2D, 3 2D array, 5 3D,
    * 6 cube */
   const uint64_t dim = cube ? 6 : res->base.target == PIPE_TEXTURE_2D_ARRAY ? 3 :
                        res->base.target == PIPE_TEXTURE_3D ? 5 : 2;

   w[0] = dim | (res->twiddled || zs ? 1 << 3 : 0) | f->channels << 5 | f->type << 12 |
          (uint64_t)v->swizzle[0] << 15 | (uint64_t)v->swizzle[1] << 18 |
          (uint64_t)v->swizzle[2] << 21 | (uint64_t)v->swizzle[3] << 24 | (width - 1) << 27 |
          (height - 1) << 41 | (levels - 1) << 59 | (uint64_t)(levels > 1) << 63;
   w[1] = ((res->bo->va + (bl ? res->level_offset[bl] : 0)) >> 2) & 0x3ffffffffcull;
   /* sRGB decode (ImageStateEncoderGen3<G10>): bits 44-45 = 1 for RGBA8 and
    * BGRA8, 3 for R8 and RG8 (whose last channel is a colour too) */
   if (f->gamma)
      w[1] |= (uint64_t)(f->gamma == 3 ? 1 : 3) << 44;
   if (layered && res->layer_stride >= 16384)
      w[1] |= 1ull << 62; /* faces, layers, slices 16 KiB aligned */
   /* 2D arrays and 3D textures: slices - 1 (twiddled) */
   if (!cube && layered)
      w[1] |= (uint64_t)((xd_tex_layers(res) - 1) & 0xffff) << 46;
   w[2] = 0;
   if (!res->twiddled && !zs) {
      w[1] |= (((uint64_t)res->stride << 42) + 0x3ffffc0000000000ull) & 0x3fffc00000000000ull;
      w[1] |= 1ull << 63;
      w[2] = ((uint64_t)res->stride * height) >> 4;
   }
}

/* A layered view's levels (its image state has the whole chain): GL's
 * lod clamp, relative to the base level, made absolute and limited to the
 * view's levels in the sampler word's min/max lod (bits 0-9, 10-19, in
 * 64ths). Only with a mip filter (without, the hardware samples level 0). */
uint64_t
xd_sampler_levels(const struct xd_sampler_view *v, uint64_t w)
{
   const struct xd_resource *res = xd_resource(v->base.texture);
   const unsigned b = MIN2(v->base.u.tex.first_level, res->base.last_level);
   const unsigned l = MAX2(MIN2(v->base.u.tex.last_level, res->base.last_level), b);

   if (res->base.target == PIPE_TEXTURE_2D || !res->twiddled || !(w & (3ull << 27)) ||
       (b == 0 && l == res->base.last_level))
      return w;
   const uint64_t lo = MIN2((w & 0x3ff) + 64 * b, 64 * l), hi = MIN2((w >> 10 & 0x3ff) + 64 * b, 64 * l);
   return (w & ~0xfffffull) | lo | MAX2(hi, lo) << 10;
}

/* textureSize's block for the view (xd_uniform_layout's texq): width,
 * height, depth or layers at the base level, the levels from it */
void
xd_view_size(const struct xd_sampler_view *v, uint32_t out[4])
{
   const struct xd_resource *res = xd_resource(v->base.texture);
   const unsigned bl = res->twiddled ? MIN2(v->base.u.tex.first_level, res->base.last_level) : 0;
   const unsigned ll = MAX2(MIN2(v->base.u.tex.last_level, res->base.last_level), bl);

   out[0] = u_minify(res->base.width0, bl);
   out[1] = u_minify(res->base.height0, bl);
   out[2] = res->base.target == PIPE_TEXTURE_3D ? u_minify(res->base.depth0, bl)
                                                : res->base.array_size;
   out[3] = ll - bl + 1;
}

static uint64_t
lod(float f)
{
   return f > 0 ? (uint64_t)MIN2(f * 64.0f, 896.0f) : 0;
}

static uint64_t
wrap(unsigned m)
{
   switch (m) {
   case PIPE_TEX_WRAP_REPEAT: return 1;
   case PIPE_TEX_WRAP_MIRROR_REPEAT: return 2;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER: return 3;
   default: return 0; /* clamp to edge (GL's CLAMP and the mirror clamps too, so far) */
   }
}

uint64_t
xd_sampler_word(const struct pipe_sampler_state *ss)
{
   const bool mip = ss->min_mip_filter != PIPE_TEX_MIPFILTER_NONE;
   /* without mipmaps the hardware samples level 0 whatever the LOD (as
    * Metal's notMipmapped), which then only picks min or mag: iOS's 0-14 */
   uint64_t w = lod(mip ? ss->min_lod : 0) | lod(mip ? ss->max_lod : 14) << 10;

   /* anisotropic filtering: log2 of the maximum at bits 20-22 (iOS's
    * maxAnisotropy 16: 4, capture aniso16) */
   if (ss->max_anisotropy > 1)
      w |= (uint64_t)MIN2(util_logbase2(ss->max_anisotropy), 4) << 20;
   if (ss->mag_img_filter == PIPE_TEX_FILTER_LINEAR)
      w |= 1 << 23;
   if (ss->min_img_filter == PIPE_TEX_FILTER_LINEAR)
      w |= 1 << 25;
   if (ss->min_mip_filter == PIPE_TEX_MIPFILTER_NEAREST)
      w |= 1 << 27;
   else if (ss->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR)
      w |= 1 << 28;
   w |= wrap(ss->wrap_s) << 29 | wrap(ss->wrap_t) << 32 | wrap(ss->wrap_r) << 35;
   if (ss->unnormalized_coords)
      w |= 1ull << 38;
   /* depth compare (shadow samplers): enable bit 42, the function at bits
    * 39-41 in the hardware's order, found on the phone with dEQP-GLES3's
    * texture.shadow cases (each code tried per function): less 0, greater
    * 1, lequal 2, gequal 3, equal 4, notequal 5, always 6, never 7 (dEQP
    * cannot tell less from lequal: its references never equal the depth).
    * Otherwise function 6 (always), not enabled: iOS's default. */
   if (ss->compare_mode == PIPE_TEX_COMPARE_R_TO_TEXTURE) {
      static const uint8_t fn[8] = {
         [PIPE_FUNC_NEVER] = 7, [PIPE_FUNC_LESS] = 0, [PIPE_FUNC_EQUAL] = 4,
         [PIPE_FUNC_LEQUAL] = 2, [PIPE_FUNC_GREATER] = 1, [PIPE_FUNC_NOTEQUAL] = 5,
         [PIPE_FUNC_GEQUAL] = 3, [PIPE_FUNC_ALWAYS] = 6,
      };
      return w | (uint64_t)fn[ss->compare_func & 7] << 39 | 1ull << 42;
   }
   return w | 0x300ull << 32;
}

/*
 * glGenerateMipmap: a box filter on the CPU (the textures are mapped
 * coherently; iOS's driver has CPU downsamplers too), each level from the
 * one above it.
 */
bool
xd_generate_mipmap(struct pipe_context *pctx, struct pipe_resource *pres, enum pipe_format format,
                   unsigned base_level, unsigned last_level, unsigned first_layer,
                   unsigned last_layer)
{
   struct xd_resource *res = xd_resource(pres);

   if (!res->twiddled || !res->bo->map || format != pres->format ||
       pres->target == PIPE_TEXTURE_3D ||
       last_layer >= xd_tex_layers(res))
      return false;
   /*
    * Formats of 8-bit unorm channels only (not sRGB, which filters in
    * linear light): each byte the rounded average of its 2x2 block (as the
    * float path rounds, half to even), read and written in the twiddled
    * order. A level padded to powers of two whose half is the next level's
    * padding holds each 2x2 block as four consecutive texels at the next
    * level's texel index times 4 (the twiddle interleaves y and x bits
    * from the lowest), so a level is one pass over memory.
    */
   const struct util_format_description *desc = util_format_description(format);
   bool bytes = desc->layout == UTIL_FORMAT_LAYOUT_PLAIN && !desc->is_mixed &&
                desc->colorspace == UTIL_FORMAT_COLORSPACE_RGB && desc->nr_channels >= 1 &&
                desc->block.bits == 8 * desc->nr_channels &&
                xd_tex_format(format)->bpp == desc->nr_channels;
   for (unsigned c = 0; c < desc->nr_channels && bytes; ++c)
      bytes = desc->channel[c].type == UTIL_FORMAT_TYPE_UNSIGNED && desc->channel[c].normalized &&
              desc->channel[c].size == 8;
   /* a 2D texture with power-of-two sides whose base level a render is
    * still writing (or of another format): st/mesa's util_gen_mipmap, a
    * linear blit per level drawn by the GPU (xd_draw_blit; 2:1 at the pixel
    * centres is the 2x2 average), with no wait for the render */
   const bool busy = xd_draw_uses(xd_context(pctx), pres) ||
                     (res->bo->busy && !xd_wait_point(xd_dev(pctx), res->bo->busy, 0));
   if ((!bytes || busy) && pres->target == PIPE_TEXTURE_2D && util_is_power_of_two_nonzero(pres->width0) &&
       util_is_power_of_two_nonzero(pres->height0) && xd_format_renderable(format) &&
       !util_format_is_pure_integer(format) && !util_format_is_depth_or_stencil(format) &&
       !xd_debug("cpublit"))
      return false;
   /* the pass that renders the base level, or samples the levels about to
    * be replaced, runs first, and the CPU waits for it: a queued render
    * would still be writing the base level (tiles of an older image in the
    * mipmaps) or reading the old levels */
   if (xd_draw_uses(xd_context(pctx), pres))
      xd_draw_flush(xd_context(pctx));
   xd_bo_wait(xd_dev(pctx), res->bo);
   res->seq++;   /* shadow views copy the new levels */
   for (unsigned z = first_layer; z <= last_layer; ++z)
   for (unsigned l = base_level + 1; l <= last_level; ++l) {
      const unsigned spw = util_next_power_of_two(u_minify(pres->width0, l - 1));
      const unsigned sph = util_next_power_of_two(u_minify(pres->height0, l - 1));
      const unsigned dpw = util_next_power_of_two(u_minify(pres->width0, l));
      const unsigned dph = util_next_power_of_two(u_minify(pres->height0, l));
      if (bytes && spw >= 2 && sph >= 2 && dpw * 2 == spw && dph * 2 == sph) {
         const unsigned bpp = desc->nr_channels;
         const uint8_t *s = (const uint8_t *)res->bo->map + res->level_offset[l - 1] +
                            (uint64_t)z * res->layer_stride;
         uint8_t *d = (uint8_t *)res->bo->map + res->level_offset[l] +
                      (uint64_t)z * res->layer_stride;
         const size_t n = (size_t)dpw * dph;
         for (size_t k = 0; k < n; ++k, s += 4 * bpp, d += bpp)
            for (unsigned c = 0; c < bpp; ++c) {
               const unsigned sum = s[c] + s[bpp + c] + s[2 * bpp + c] + s[3 * bpp + c];
               d[c] = (sum + 1 + ((sum >> 2) & 1)) >> 2;
            }
         continue;
      }
      const unsigned sw = u_minify(pres->width0, l - 1), sh = u_minify(pres->height0, l - 1);
      const unsigned dw = u_minify(pres->width0, l), dh = u_minify(pres->height0, l);
      const unsigned bpp = xd_tex_format(format)->bpp;
      uint8_t *src = malloc((size_t)sw * sh * bpp), *dst = malloc((size_t)dw * dh * bpp);
      float *sf = malloc(sizeof(float) * 4 * sw * sh), *df = malloc(sizeof(float) * 4 * dw * dh);
      struct pipe_box sbox = { .z = z, .width = sw, .height = sh, .depth = 1 };
      struct pipe_box dbox = { .z = z, .width = dw, .height = dh, .depth = 1 };

      if (!src || !dst || !sf || !df) {
         free(src); free(dst); free(sf); free(df);
         return false;
      }
      xd_tex_copy_box(res, l - 1, &sbox, src, sw * bpp, false);
      util_format_unpack_rgba_rect(format, sf, sw * 16, src, sw * bpp, sw, sh);
      for (unsigned y = 0; y < dh; ++y) {
         const unsigned y0 = MIN2(2 * y, sh - 1), y1 = MIN2(2 * y + 1, sh - 1);
         for (unsigned x = 0; x < dw; ++x) {
            const unsigned x0 = MIN2(2 * x, sw - 1), x1 = MIN2(2 * x + 1, sw - 1);
            for (unsigned c = 0; c < 4; ++c)
               df[4 * (y * dw + x) + c] =
                  (sf[4 * (y0 * sw + x0) + c] + sf[4 * (y0 * sw + x1) + c] +
                   sf[4 * (y1 * sw + x0) + c] + sf[4 * (y1 * sw + x1) + c]) * 0.25f;
         }
         util_format_pack_rgba(format, dst + (size_t)y * dw * bpp, df + 4 * y * dw, dw);
      }
      xd_tex_copy_box(res, l, &dbox, dst, dw * bpp, true);
      free(src); free(dst); free(sf); free(df);
   }
   return true;
}
