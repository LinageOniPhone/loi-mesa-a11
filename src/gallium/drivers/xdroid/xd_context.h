/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef XD_CONTEXT_H
#define XD_CONTEXT_H

#include "util/u_dynarray.h"
#include "xd_gl.h"
#include "xd_rt.h"
#include "xd_screen.h"

struct xd_query;

#define XD_MAX_GLOBALS 32
/* constant buffer 0 per stage: up to four uniform loads of 32 words (the
 * compiler's uniform operands reach half 255) */
#define XD_CB0_MAX     8192 /* a stage's uniforms (xd_screen.c: 8 KiB) */
#define XD_ULOAD_WORDS 32  /* one uniform load (count 32 = 0) */
#define XD_RENAME_COPY_MAX (8 << 20) /* larger buffers rewritten mid-pass end the pass */
#define XD_MAX_VARYINGS 16 /* the varying table: 3 copies of 4 + 16 words (xd_draw.c USC_PER_DRAW) */

struct xd_cb {
   uint8_t data[XD_CB0_MAX];
   unsigned size;
};

struct xd_gfx_shader;

/* a uniform buffer: constant buffer 1-12 of a stage */
struct xd_ubo {
   struct pipe_resource *res;
   unsigned offset, size;
};

struct xd_context {
   struct pipe_context base;

   /* constant buffer 0 per stage (MESA_SHADER_VERTEX .. COMPUTE) */
   struct xd_cb cb[MESA_SHADER_COMPUTE + 1];
   /* uniform buffers of the vertex and fragment stages (index 0 unused) */
   struct xd_ubo ubo[MESA_SHADER_FRAGMENT + 1][XD_MAX_UBOS];

   /* compute */
   struct xd_compute *cs;
   struct pipe_resource *globals[XD_MAX_GLOBALS];
   struct xd_bo *usc, *state, *stream; /* the launch's state program, uniforms, stream */

   /* rendering (xd_draw.c): bound state, and the pass being recorded */
   struct xd_gfx_shader *vs, *fs;
   unsigned cull;                   /* PPP_CTRL cull mode */
   bool flat_last;                  /* flat varyings from the last vertex (GL's convention) */
   bool scissor_enable;             /* the rasterizer's scissor test */
   bool front_ccw;                  /* GL's front faces wind counter-clockwise (st's view) */
   bool clip_halfz;                 /* EXT_clip_control's zero-to-one depth */
   bool sprite_upper_left;          /* gl_PointCoord's origin at the top (st's view) */
   uint8_t line_width;              /* ISPA's line width (xd_draw.c) */
   struct primconvert_context *primconvert; /* strips with flat varyings as lists */
   struct pipe_scissor_state scissor; /* its rectangle (framebuffer pixels) */
   bool offset_tri;                 /* GL_POLYGON_OFFSET_FILL */
   float offset[3];                 /* glPolygonOffset's units, factor, then the clamp */
   struct pipe_sampler_view *fs_views[16]; /* fragment textures */
   uint64_t fs_samplers[16];        /* fragment samplers' words (0: none bound) */
   struct pipe_sampler_view *vs_views[16]; /* vertex textures */
   uint64_t vs_samplers[16];        /* vertex samplers' words (0: none bound) */

   /* GL state (xd_state.c): kept for the draw path, much of it not used yet */
   struct pipe_vertex_buffer vb[PIPE_MAX_ATTRIBS];
   unsigned num_vb;
   struct xd_vertex_elements *ve;
   struct pipe_viewport_state viewport;
   bool has_viewport;               /* set by the frontend (GL); else the whole target */
   struct pipe_blend_state *blend;  /* colour buffer 0's blending (fragment code) */
   float blend_color[4];
   struct pipe_depth_stencil_alpha_state *dsa; /* the depth and stencil tests (ISP words) */
   struct pipe_stencil_ref stencil_ref;
   unsigned sample_mask;   /* glSampleCoverage's (pipe set_sample_mask) */
   bool has_zs;                     /* a depth buffer is bound */
   struct pipe_resource *zs;        /* it (loaded and stored by each pass) */
   struct pipe_resource *target;    /* colour buffer 0 (the client's tile programs: the
                                     * first bound one) */
   unsigned target_level, target_layer; /* a texture's level and cube face */
   bool clear;
   uint32_t clear_rgba[4];
   /* the colour buffers (x-droid kernel patch 0057: up to 8, any OpenGL ES
    * 3.0 colour format, 2 or 4 samples, through the client's tile programs,
    * xd_rt.c); before it, colour buffer 0 only (target) */
   struct {
      struct pipe_resource *tex;
      unsigned level, layer;
      unsigned samples;             /* the surface's (multisampled render to texture) */
      enum pipe_format format;
   } cbuf[XD_MAX_RTS];
   unsigned nr_cbufs;
   bool rt_client;                  /* the pass runs the client's tile programs ... */
   /* the colour buffers need the client's programs but do not fit them
    * (their draws are dropped; clears go through the CPU) */
   bool rt_nofit;
   struct xd_rt_layout rt;          /* ... with this tile layout */
   unsigned clear_mask;             /* colour buffers cleared at the pass's start */
   uint32_t clear_color[XD_MAX_RTS][4]; /* ... their values (floats or integers) */
   struct xd_rt_bg rt_bg[XD_RT_BG_CACHE]; /* compiled background programs */
   unsigned rt_bg_next;
   struct util_dynarray draws;      /* struct xd_draw */
   /* the draws' push constants, texture states and samplers (offsets in
    * struct xd_draw) */
   struct util_dynarray draw_data;
   uint64_t pass_id;                /* this pass's unique number (xd_resource.pass_id) */
   struct pipe_framebuffer_state fb_state; /* the bound framebuffer (a copy, for the blits) */
   /* GPU blits (xd_draw_blit): their shaders and vertex layout; failed: the
    * shaders could not be made, blits stay on the CPU */
   void *blit_vs, *blit_fs;
   struct xd_vertex_elements *blit_ve;
   bool blit_failed;
   bool zs_discard;                 /* the depth-stencil buffer was invalidated after the
                                     * pass's last draw: not stored */
   unsigned inst_base;              /* an instanced draw split over passes: the part's
                                     * first instance (xd_draw_vbo) */
   uint64_t pass_vertices;          /* the recorded draws' vertex output words (XD_PASS_WORDS) */
   struct util_dynarray pass_bufs;  /* struct pipe_resource *: buffers the draws read */
   struct util_dynarray pass_writes; /* struct pipe_resource *: buffers they write
                                      * (transform feedback), also in pass_bufs */
   /* transform feedback: the bound targets, the rasterizer's discard, and
    * the primitive counts the queries read (counted on the CPU) */
   struct pipe_stream_output_target *so[4];
   unsigned num_so;
   struct pipe_resource *xfb_spare;   /* stores of vertices not captured (xd_gl.h) */
   bool rast_discard;
   uint64_t prims_generated, prims_emitted;
   /* occlusion queries (xd_draw.c): the result slots, which are taken, the
    * active query (draws then set the visibility test), paused for
    * st/mesa's own draws, a pass's draws use it; passes flushed */
   struct pipe_resource *oq_buf;
   uint32_t oq_taken[XD_OCCLUSION_SLOTS / 32];
   struct xd_query *oq;
   bool oq_paused, pass_oq;
   uint64_t flush_seq;
   struct util_dynarray retired;
   struct util_dynarray uniforms;   /* the pass's uniform copies read from memory (xd_gl.c) */    /* struct xd_bo *: buffers' old storage the draws read */
};

static inline struct xd_context *
xd_context(struct pipe_context *p)
{
   return (struct xd_context *)p;
}

static inline struct xd_device *
xd_dev(struct pipe_context *pctx)
{
   return &xd_screen(pctx->screen)->dev;
}

struct xd_vertex_elements {
   unsigned count;
   struct pipe_vertex_element e[PIPE_MAX_ATTRIBS];
};

void xd_state_init(struct xd_context *ctx);
void xd_state_fini(struct xd_context *ctx);
void xd_draw_init(struct xd_context *ctx);
void xd_draw_fini(struct xd_context *ctx);
/* submit the recorded pass (draws and clear) as one render job */
void xd_draw_flush(struct xd_context *ctx);
/* whether the recorded pass reads or renders into a resource */
bool xd_draw_uses(struct xd_context *ctx, struct pipe_resource *pres);
/* whether the pass renders into a resource (a colour buffer) */
static inline bool
xd_draw_renders_into(const struct xd_context *ctx, const struct pipe_resource *pres)
{
   for (unsigned i = 0; i < XD_MAX_RTS; ++i)
      if (pres && ctx->cbuf[i].tex == pres)
         return true;
   return pres && pres == ctx->target;
}
/* a colour blit drawn by the GPU (a textured rectangle into the
 * destination); false: not one it draws, nothing done */
bool xd_draw_blit(struct xd_context *ctx, const struct pipe_blit_info *info);
/* whether the recorded pass writes a buffer (transform feedback) */
bool xd_draw_writes(struct xd_context *ctx, struct pipe_resource *pres);
/* a buffer's storage the recorded pass reads, kept until the pass ran */
void xd_draw_retire(struct xd_context *ctx, struct xd_bo *bo);

#endif
