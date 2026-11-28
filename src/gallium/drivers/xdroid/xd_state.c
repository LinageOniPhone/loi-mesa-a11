/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * The pipe state OpenGL (st/mesa) sets: kept for the draw path (vertex
 * buffers and elements, the viewport, blending, the depth and stencil
 * tests, the scissor) or accepted. Sample masks and clip planes have no
 * hardware words in the driver so far (x-droid's docs/MESA-G10.md).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/log.h"
#include "util/u_helpers.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "xd_context.h"

static void
xd_delete_cso(struct pipe_context *pctx, void *cso)
{
   FREE(cso);
}

/* blend and depth-stencil-alpha state: copies, used per draw (xd_draw.c) */
static void *
xd_create_blend(struct pipe_context *pctx, const struct pipe_blend_state *s)
{
   return mem_dup(s, sizeof(*s));
}

static void
xd_bind_blend(struct pipe_context *pctx, void *cso)
{
   xd_context(pctx)->blend = cso;
}

static void *
xd_create_dsa(struct pipe_context *pctx, const struct pipe_depth_stencil_alpha_state *s)
{
   return mem_dup(s, sizeof(*s));
}

static void
xd_bind_dsa(struct pipe_context *pctx, void *cso)
{
   xd_context(pctx)->dsa = cso;
}

static void *
xd_create_vertex_elements(struct pipe_context *pctx, unsigned count,
                          const struct pipe_vertex_element *e)
{
   struct xd_vertex_elements *ve = CALLOC_STRUCT(xd_vertex_elements);

   ve->count = MIN2(count, PIPE_MAX_ATTRIBS);
   memcpy(ve->e, e, ve->count * sizeof(*e));
   return ve;
}

static bool
xd_trace(void)
{
   return getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "trace");
}

static void
xd_bind_vertex_elements(struct pipe_context *pctx, void *cso)
{
   if (xd_trace())
      fprintf(stderr, "xdroid: bind vertex elements %p (%u)\n", cso,
              cso ? ((struct xd_vertex_elements *)cso)->count : 0);
   xd_context(pctx)->ve = cso;
}

static void
xd_set_vertex_buffers(struct pipe_context *pctx, unsigned count,
                      const struct pipe_vertex_buffer *buffers)
{
   struct xd_context *ctx = xd_context(pctx);

   if (xd_trace())
      fprintf(stderr, "xdroid: set %u vertex buffers\n", count);
   util_set_vertex_buffers_count(ctx->vb, &ctx->num_vb, buffers, count);
}

static void
xd_set_viewport_states(struct pipe_context *pctx, unsigned start, unsigned num,
                       const struct pipe_viewport_state *vp)
{
   if (start == 0 && num) {
      xd_context(pctx)->viewport = vp[0];
      xd_context(pctx)->has_viewport = true;
   }
}

static void
xd_set_scissor_states(struct pipe_context *pctx, unsigned start, unsigned num,
                      const struct pipe_scissor_state *s)
{
   if (start == 0 && num)
      xd_context(pctx)->scissor = s[0];
}

static void
xd_set_blend_color(struct pipe_context *pctx, const struct pipe_blend_color *c)
{
   memcpy(xd_context(pctx)->blend_color, c->color, sizeof(c->color));
}

static void
xd_set_stencil_ref(struct pipe_context *pctx, const struct pipe_stencil_ref ref)
{
   xd_context(pctx)->stencil_ref = ref;
}

static void
xd_set_sample_mask(struct pipe_context *pctx, unsigned mask)
{
   xd_context(pctx)->sample_mask = mask;
}

static void
xd_set_min_samples(struct pipe_context *pctx, unsigned n)
{
}

static void
xd_set_clip_state(struct pipe_context *pctx, const struct pipe_clip_state *c)
{
}

static void
xd_set_polygon_stipple(struct pipe_context *pctx, const struct pipe_poly_stipple *s)
{
}

static void
xd_texture_barrier(struct pipe_context *pctx, unsigned flags)
{
}

void
xd_state_init(struct xd_context *ctx)
{
   struct pipe_context *p = &ctx->base;

   p->create_blend_state = xd_create_blend;
   p->bind_blend_state = xd_bind_blend;
   p->delete_blend_state = xd_delete_cso;
   p->create_depth_stencil_alpha_state = xd_create_dsa;
   p->bind_depth_stencil_alpha_state = xd_bind_dsa;
   p->delete_depth_stencil_alpha_state = xd_delete_cso;
   p->create_vertex_elements_state = xd_create_vertex_elements;
   p->bind_vertex_elements_state = xd_bind_vertex_elements;
   p->delete_vertex_elements_state = xd_delete_cso;
   p->set_vertex_buffers = xd_set_vertex_buffers;
   p->set_viewport_states = xd_set_viewport_states;
   p->set_scissor_states = xd_set_scissor_states;
   p->set_blend_color = xd_set_blend_color;
   p->set_stencil_ref = xd_set_stencil_ref;
   p->set_sample_mask = xd_set_sample_mask;
   p->set_min_samples = xd_set_min_samples;
   p->set_clip_state = xd_set_clip_state;
   p->set_polygon_stipple = xd_set_polygon_stipple;
   p->texture_barrier = xd_texture_barrier;
}

void
xd_state_fini(struct xd_context *ctx)
{
   util_set_vertex_buffers_count(ctx->vb, &ctx->num_vb, NULL, 0);
}
