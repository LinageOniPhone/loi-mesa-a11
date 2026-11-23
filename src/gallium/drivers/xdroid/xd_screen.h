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

#include "xd_device.h"

struct xd_screen {
   struct pipe_screen base;
   struct xd_device dev;
};

struct xd_resource {
   struct pipe_resource base;
   struct xd_bo *bo;
   unsigned stride; /* bytes per row: textures are linear, rows of a multiple of 4 pixels */
};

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
