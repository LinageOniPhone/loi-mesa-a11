/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * x-droid's gallium driver for the Apple A11 GPU (G10): x-droid's
 * docs/MESA-G10.md. First slice: buffers and compute.
 */

#ifndef XD_SCREEN_H
#define XD_SCREEN_H

#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/u_math.h"

#include "xd_device.h"

struct xd_screen {
   struct pipe_screen base;
   struct xd_device dev;
   struct disk_cache *disk_cache; /* st/mesa's shader cache and program binaries */
};

struct xd_resource {
   struct pipe_resource base;
   struct xd_bo *bo;
   unsigned stride; /* linear images: bytes per row (render targets: rows of a multiple of
                     * 4 pixels) */
   bool twiddled;   /* sampled textures: twiddled levels (xd_texture.c) */
   uint64_t level_offset[16];
   uint64_t layer_stride; /* twiddled cube maps: one face's levels */
   /* depth buffers (32-bit float, 32x32 tiles, whatever the format): */
   bool depth_valid;     /* the memory holds depth a pass stored */
   uint32_t depth_clear; /* else the depth a pass starts at (IEEE single; depth16: 0-0xffff) */
   bool depth16;         /* Z16: 16-bit unorm tiles (half the size) */
   bool stencil;         /* a stencil plane follows (Z24S8 and the like) */
   bool stencil_valid;
   uint8_t stencil_clear;
   /* the stencil plane in a buffer of its own (x-droid kernel patch 0057's
    * separate stencil: GL's STENCIL_INDEX8), NULL: after the depth plane */
   struct xd_bo *sbo;
   bool no_depth;        /* a stencil-only buffer: bo is the depth plane the kernel
                          * wants, never loaded or stored */
   /* buffers: the last submitted pass that writes it (transform feedback;
    * a map waits for it), 0 when none */
   uint64_t write_point;
   /* textures: counts writes (maps for writing, draws into it), for the
    * views that copy levels (xd_sampler_view.shadow) */
   unsigned seq;
   /* the recorded pass (xd_context.pass_id) that holds it in its buffers */
   uint64_t pass_id;
};

/*
 * Depth buffers: the depth test runs in the tile; the render job loads it
 * from and stores it to the depth resource (32-bit float tiles, x-droid
 * kernel patch 0036; Z16 as 16-bit unorm, patch 0038), so depth survives
 * from one pass to the next. Depth textures sample the same plane
 * (xd_texture.h).
 */
static inline bool
xd_format_depth(enum pipe_format f)
{
   return f == PIPE_FORMAT_Z16_UNORM || f == PIPE_FORMAT_Z24X8_UNORM ||
          f == PIPE_FORMAT_Z24_UNORM_S8_UINT || f == PIPE_FORMAT_X8Z24_UNORM ||
          f == PIPE_FORMAT_S8_UINT_Z24_UNORM || f == PIPE_FORMAT_Z32_FLOAT ||
          f == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
}

/* depth and stencil buffers: the depth formats, and with x-droid kernel
 * patch 0057 a stencil-only one (S8, its plane separate) */
static inline bool
xd_format_zs(enum pipe_format f)
{
   return xd_format_depth(f) || f == PIPE_FORMAT_S8_UINT;
}

/* the colour buffers the shader packs into the tile's first bytes, which
 * the end of tile copies: the 16-bit packed ones (kernel patch 0040), and
 * one and two bytes per pixel (patch 0049: format 7 copies one byte; RG8
 * is a 16-bit copy like 565's). The kernel's format code (0: none). */
static inline unsigned
xd_format_rt16(enum pipe_format f)
{
   switch (f) {
   case PIPE_FORMAT_B5G6R5_UNORM: return 3;
   case PIPE_FORMAT_R8G8_UNORM: return 3;
   case PIPE_FORMAT_A4B4G4R4_UNORM: return 4;
   case PIPE_FORMAT_A1B5G5R5_UNORM: return 5;
   case PIPE_FORMAT_B5G5R5A1_UNORM: return 6;
   case PIPE_FORMAT_R8_UNORM: return 7;
   case PIPE_FORMAT_A8_UNORM: return 7;
   /* OpenGL ES 3.0's that fit four bytes (Mesa 0076): one byte (format 7),
    * two (3, a 16-bit copy), four (2, RGBA8's byte order: bytes as they are) */
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT: return 7;
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT: return 3;
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_R8G8B8X8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_B8G8R8X8_SRGB:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_R10G10B10X2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT: return 2;
   default: return 0;
   }
}

/* the render-target formats the kernel's render job stores (formats 1 BGRA8,
 * 2 RGBA8, 3-7 the packed ones above) */
static inline bool
xd_format_renderable(enum pipe_format f)
{
   return f == PIPE_FORMAT_B8G8R8A8_UNORM || f == PIPE_FORMAT_B8G8R8X8_UNORM ||
          f == PIPE_FORMAT_R8G8B8A8_UNORM || f == PIPE_FORMAT_R8G8B8X8_UNORM ||
          xd_format_rt16(f);
}

/* every submission is synchronous so far: a fence is always signalled */
struct pipe_fence_handle {
   struct pipe_reference reference;
   uint64_t point;   /* the queued jobs up to this timeline point (0: none) */
   int fd;           /* or another's fence: a sync_file (-1: none) */
};

struct pipe_fence_handle *xd_fence_create(uint64_t point, int fd);

static inline struct xd_screen *
xd_screen(struct pipe_screen *s)
{
   return (struct xd_screen *)s;
}

static inline struct xd_resource *
xd_resource(struct pipe_resource *r)
{
   return (struct xd_resource *)r;
}

struct pipe_context *xd_context_create(struct pipe_screen *screen, void *priv, unsigned flags);

#endif
