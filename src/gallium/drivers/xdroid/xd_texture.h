/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef XD_TEXTURE_H
#define XD_TEXTURE_H

#include "pipe/p_state.h"
#include "util/format/u_format.h"
#include "xd_screen.h"

#define XD_MAX_TEXTURES 16 /* per fragment shader */

/* a sampled format: the image state's channels (bits 5-11, Asahi's codes)
 * and type (bits 12-14), bytes per texel */
#define XD_MAX_LAYERS   256   /* 2D array layers */
#define XD_MAX_3D_SIZE  256   /* 3D textures' width, height and depth */

struct xd_tex_format {
   enum pipe_format format;
   uint8_t channels, type, bpp;
   uint8_t gamma;   /* sRGB: AGXMetalA11's gamma code (1 R8, 2 RG8, 3 RGBA8/BGRA8), else 0 */
};

const struct xd_tex_format *xd_tex_format(enum pipe_format f);

/* colour formats sampled as such (depth formats have entries for layered
 * depth textures only) */
static inline bool
xd_format_sampled(enum pipe_format f)
{
   return xd_tex_format(f) != NULL && !util_format_is_depth_or_stencil(f);
}

/* a depth texture stored as a twiddled colour-like texture: cube maps and
 * 2D arrays of a depth format */
static inline bool
xd_layered_depth(enum pipe_format f, enum pipe_texture_target t)
{
   return util_format_is_depth_or_stencil(f) && xd_tex_format(f) &&
          (t == PIPE_TEXTURE_CUBE || t == PIPE_TEXTURE_2D_ARRAY);
}

/*
 * Depth textures (GL_OES_depth_texture, always on in ES 2): the sampler
 * reads the depth plane the render job stores. That plane's 32x32 tiles,
 * Morton inside and in the texture twiddle's order over the tile grid
 * (K4j), are a twiddled R32 float image (R16 unorm for Z16) wherever both
 * sides are 32 pixels or more; uploads use the texture twiddle. The view's
 * format (Asahi's channel codes: R32 0x21 float, R16 0x09 unorm).
 */
const struct xd_tex_format *xd_tex_format_zs(const struct xd_resource *res);
/* a depth plane that was only ever cleared, filled with its clear values
 * (the pass clears in the tile; memory holds nothing yet) */
void xd_zs_materialize(struct xd_resource *res);
/* a stored float depth as 24-bit unorm, rounded to nearest; in double, as
 * 16777215.0f + 0.5f rounds up to 2^24 in float and 1.0 would carry into
 * the stencil byte */
static inline uint32_t
xd_unorm24(float d)
{
   return (uint32_t)(CLAMP((double)d, 0.0, 1.0) * 16777215.0 + 0.5);
}

/* copy a box between a depth (and stencil) resource and linear memory in
 * the resource's own format */
void xd_zs_copy_box(struct xd_resource *res, const struct pipe_box *box, uint8_t *lin,
                    unsigned lin_stride, bool to_texture);

/* a twiddled texture's levels (iOS's getLevelOffset): fills
 * res->level_offset, returns the size */
uint64_t xd_tex_layout(struct xd_resource *res);

/* level l's padded (power of two) size */
static inline unsigned
xd_tex_level_pw(const struct xd_resource *res, unsigned l)
{
   unsigned p = util_next_power_of_two(res->base.width0) >> l;
   return p ? p : 1;
}

static inline unsigned
xd_tex_level_ph(const struct xd_resource *res, unsigned l)
{
   unsigned p = util_next_power_of_two(res->base.height0) >> l;
   return p ? p : 1;
}

/* the address bits of x and y in a pw x ph twiddled level */
void xd_twiddle_masks(unsigned pw, unsigned ph, uint32_t *mx, uint32_t *my);
uint32_t xd_pdep(uint32_t v, uint32_t m);

/* copy a box of level `level` between the texture and linear memory */
void xd_tex_copy_box(struct xd_resource *res, unsigned level, const struct pipe_box *box,
                     uint8_t *lin, unsigned lin_stride, bool to_texture);

/* a twiddled texture's layers, each holding all its levels: one per cube
 * face, 2D array layer, or 3D slice (docs/G10-GLES3-FACTS.md: the image
 * state has no layer stride, slices are 128 bytes or 16 KiB aligned; for
 * a mipmapped 3D texture this layout is a guess) */
static inline unsigned
xd_tex_layers(const struct xd_resource *res)
{
   switch (res->base.target) {
   case PIPE_TEXTURE_CUBE: return 6;
   case PIPE_TEXTURE_2D_ARRAY: return MAX2(res->base.array_size, 1);
   case PIPE_TEXTURE_3D: return MAX2(res->base.depth0, 1);
   default: return 1;
   }
}

/* the twiddled textures the render job can draw into (kernel patch 0039) */
static inline bool
xd_format_rt_twiddled(enum pipe_format f)
{
   return f == PIPE_FORMAT_R8G8B8A8_UNORM || f == PIPE_FORMAT_R8G8B8X8_UNORM ||
          f == PIPE_FORMAT_B8G8R8A8_UNORM || f == PIPE_FORMAT_B8G8R8X8_UNORM ||
          xd_format_rt16(f);
}

struct xd_sampler_view {
   struct pipe_sampler_view base;
   uint8_t swizzle[4]; /* the image state's: 0-3 a channel, 4 one, 5 zero */
   /* a layered texture's view of part of its levels (base level above 0,
    * max level below the last): those levels copied into a texture of their own (the hardware finds a
    * slice from the chain's size, so the image state cannot start at the
    * base level, and a lod clamp leaves the min/mag choice at level 0's
    * scale), refreshed when the texture's seq moved */
   struct pipe_resource *shadow;
   unsigned shadow_seq;
};

/* the image state (24 bytes) of a view */
void xd_image_state(const struct xd_sampler_view *v, uint64_t w[3]);
void xd_view_size(const struct xd_sampler_view *v, uint32_t out[4]);
uint64_t xd_sampler_levels(const struct xd_sampler_view *v, uint64_t w);

/* the sampler word */
uint64_t xd_sampler_word(const struct pipe_sampler_state *ss);

bool xd_generate_mipmap(struct pipe_context *pctx, struct pipe_resource *pres,
                        enum pipe_format format, unsigned base_level, unsigned last_level,
                        unsigned first_layer, unsigned last_layer);

#endif
