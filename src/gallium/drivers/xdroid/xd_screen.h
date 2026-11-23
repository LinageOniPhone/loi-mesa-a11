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
};

struct xd_resource {
   struct pipe_resource base;
   struct xd_bo *bo;
   unsigned stride; /* render targets: bytes per row, rows of a multiple of 4 pixels */
   bool twiddled;   /* sampled textures: RGBA8 texels in Morton order, y bit first */
   /* depth buffers (32-bit float, 32x32 tiles, whatever the format): */
   bool depth_valid;     /* the memory holds depth a pass stored */
   uint32_t depth_clear; /* else the depth a pass starts at (IEEE single; depth16: 0-0xffff) */
   bool depth16;         /* Z16: 16-bit unorm tiles (half the size) */
   bool stencil;         /* a stencil plane follows (Z24S8 and the like) */
   bool stencil_valid;
   uint8_t stencil_clear;
};

/*
 * Sampled textures: square, power of two, stored as RGBA8 (iOS's 0x44050a
 * texture state; other 8-bit RGBA orders are converted on upload). The
 * twiddling of other sizes and other texel formats is not known yet.
 */
static inline bool
xd_format_sampled(enum pipe_format f)
{
   return f == PIPE_FORMAT_R8G8B8A8_UNORM || f == PIPE_FORMAT_R8G8B8X8_UNORM ||
          f == PIPE_FORMAT_B8G8R8A8_UNORM || f == PIPE_FORMAT_B8G8R8X8_UNORM;
}

static inline bool
xd_size_sampled(unsigned w, unsigned h)
{
   return w == h && util_is_power_of_two_nonzero(w) && w <= 4096;
}

/* Morton order, y bit first (iOS's texture upload, the lab's twiddled target) */
static inline unsigned
xd_twiddle(unsigned x, unsigned y)
{
   unsigned i = 0;

   for (unsigned b = 0; b < 12; ++b)
      i |= ((y >> b) & 1) << (2 * b) | ((x >> b) & 1) << (2 * b + 1);
   return i;
}

/* the render-target formats the kernel's render job stores (its format 1: BGRA8) */
static inline bool
xd_format_renderable(enum pipe_format f)
{
   return f == PIPE_FORMAT_B8G8R8A8_UNORM || f == PIPE_FORMAT_B8G8R8X8_UNORM;
}

/* every submission is synchronous so far: a fence is always signalled */
struct pipe_fence_handle {
   struct pipe_reference reference;
};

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
