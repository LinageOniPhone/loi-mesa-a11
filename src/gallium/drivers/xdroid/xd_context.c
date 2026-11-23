/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * The context: buffer transfers and compute dispatches.
 *
 * A dispatch is laid out as x-droid's pvr-compute ran every test kernel on
 * the phone (x-droid's tools/regread/pvr-compute.c, docs/GPU-DRIVER.md K4a):
 *
 *   state data heap  constant buffer 0 (the kernel arguments, global buffer
 *                    addresses patched in by set_global_binding): our
 *                    compiler reads argument byte B from uniform half B / 2
 *   USC code heap    the state program: mov r0, the block's word offset
 *                    from XD_STATE_BASE; mov r1, 0; the indirect uniform
 *                    load (u0.., one 32-bit uniform per word); the start
 *                    word (main shader offset, register chunks); stop.
 *                    The kernel itself in a buffer of its own
 *   general heap     the CDM control stream: the launch (header 3, the
 *                    state program with 2 register chunks, total threads,
 *                    thread group size), 0xc0000160, the terminate
 *
 * Submissions are synchronous, so the launch's buffers are reused.
 */

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "util/log.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_transfer.h"
#include "util/u_upload_mgr.h"
#include "xd_compiler.h"
#include "xd_screen.h"

#include "xd_context.h"

#define XD_STREAM_SIZE 0x10000 /* the CDM may read past the stream: keep mapped memory */

struct xd_compute {
   struct xd_bo *code;
   unsigned size, chunks;
};

/* ---- transfers: buffers are CPU-mapped and coherent, jobs synchronous ---- */

static void *
xd_buffer_map(struct pipe_context *pctx, struct pipe_resource *pres, unsigned level,
              unsigned usage, const struct pipe_box *box, struct pipe_transfer **out)
{
   struct pipe_transfer *t;

   /*
    * The recorded pass reads buffers when it runs, at the addresses of
    * their storage when the draws were recorded: a write before then gets
    * new storage (the old contents copied unless all of it is discarded),
    * the old kept until the pass ran. Ending the pass instead would lose
    * the tile's depth. Very large copies end the pass.
    */
   if ((usage & PIPE_MAP_WRITE) && !(usage & PIPE_MAP_UNSYNCHRONIZED) &&
       xd_draw_uses(xd_context(pctx), pres)) {
      struct xd_resource *res = xd_resource(pres);
      bool discard = usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE;
      struct xd_bo *bo = discard || pres->width0 <= XD_RENAME_COPY_MAX
                            ? xd_bo_create(xd_dev(pctx), res->bo->size, res->bo->heap) : NULL;

      if (bo) {
         if (!discard)
            memcpy(bo->map, res->bo->map, pres->width0);
         xd_draw_retire(xd_context(pctx), res->bo);
         res->bo = bo;
      } else {
         xd_draw_flush(xd_context(pctx));
      }
   }
   t = CALLOC_STRUCT(pipe_transfer);
   if (!t)
      return NULL;
   pipe_resource_reference(&t->resource, pres);
   t->usage = usage;
   t->level = level;
   t->box = *box;
   *out = t;
   return (uint8_t *)xd_resource(pres)->bo->map + box->x;
}

/*
 * Twiddled textures go through a linear staging copy in the resource's own
 * format: read untwiddles (and converts from RGBA8), write converts and
 * twiddles at unmap.
 */
struct xd_transfer {
   struct pipe_transfer base;
   uint8_t *staging;
};

static void
xd_texel_convert(enum pipe_format f, uint8_t *dst, const uint8_t *src, bool to_storage)
{
   bool bgr = f == PIPE_FORMAT_B8G8R8A8_UNORM || f == PIPE_FORMAT_B8G8R8X8_UNORM;
   bool x = f == PIPE_FORMAT_R8G8B8X8_UNORM || f == PIPE_FORMAT_B8G8R8X8_UNORM;

   dst[0] = src[bgr ? 2 : 0];
   dst[1] = src[1];
   dst[2] = src[bgr ? 0 : 2];
   dst[3] = x && to_storage ? 0xff : src[3];
}

static void *
xd_twiddled_map(struct xd_resource *res, unsigned usage, const struct pipe_box *box,
                struct pipe_transfer **out)
{
   struct xd_transfer *t = CALLOC_STRUCT(xd_transfer);
   const uint8_t *bo = res->bo->map;

   if (!t)
      return NULL;
   t->staging = malloc((size_t)box->width * box->height * 4);
   pipe_resource_reference(&t->base.resource, &res->base);
   t->base.usage = usage;
   t->base.box = *box;
   t->base.stride = box->width * 4;
   t->base.layer_stride = (uintptr_t)t->base.stride * box->height;
   if (usage & PIPE_MAP_READ) {
      for (int y = 0; y < box->height; ++y)
         for (int x = 0; x < box->width; ++x)
            xd_texel_convert(res->base.format, t->staging + 4 * (y * box->width + x),
                             bo + 4 * xd_twiddle(box->x + x, box->y + y), false);
   }
   *out = &t->base;
   return t->staging;
}

static void
xd_twiddled_unmap(struct xd_transfer *t)
{
   struct xd_resource *res = xd_resource(t->base.resource);
   const struct pipe_box *box = &t->base.box;
   uint8_t *bo = res->bo->map;

   if (t->base.usage & PIPE_MAP_WRITE) {
      for (int y = 0; y < box->height; ++y)
         for (int x = 0; x < box->width; ++x)
            xd_texel_convert(res->base.format, bo + 4 * xd_twiddle(box->x + x, box->y + y),
                             t->staging + 4 * (y * box->width + x), true);
   }
   free(t->staging);
}

/* 2D textures: linear render targets, twiddled sampled textures */
static void *
xd_texture_map(struct pipe_context *pctx, struct pipe_resource *pres, unsigned level,
               unsigned usage, const struct pipe_box *box, struct pipe_transfer **out)
{
   struct xd_resource *res = xd_resource(pres);
   struct pipe_transfer *t;

   if (level || box->z || box->depth > 1 || !res->bo->map)
      return NULL; /* imported buffers are not CPU-mapped */
   /* a recorded pass that samples a texture, or renders into a target,
    * runs first; other uploads leave the pass (and its tile depth) alone */
   if (res->twiddled) {
      if ((usage & PIPE_MAP_WRITE) && xd_draw_uses(xd_context(pctx), pres))
         xd_draw_flush(xd_context(pctx));
      return xd_twiddled_map(res, usage, box, out);
   }
   if (xd_draw_uses(xd_context(pctx), pres))
      xd_draw_flush(xd_context(pctx));
   t = CALLOC_STRUCT(pipe_transfer);
   if (!t)
      return NULL;
   pipe_resource_reference(&t->resource, pres);
   t->usage = usage;
   t->box = *box;
   t->stride = res->stride;
   t->layer_stride = (uintptr_t)res->stride * pres->height0;
   *out = t;
   return (uint8_t *)res->bo->map + box->y * res->stride + box->x * 4;
}

/* glBufferData on a buffer the pass reads: new storage, nothing to keep */
static void
xd_invalidate_resource(struct pipe_context *pctx, struct pipe_resource *pres)
{
   struct xd_resource *res = xd_resource(pres);
   struct xd_bo *bo;

   if (pres->target != PIPE_BUFFER || !xd_draw_uses(xd_context(pctx), pres))
      return;
   bo = xd_bo_create(xd_dev(pctx), res->bo->size, res->bo->heap);
   if (!bo) {
      xd_draw_flush(xd_context(pctx));
      return;
   }
   xd_draw_retire(xd_context(pctx), res->bo);
   res->bo = bo;
}

static void
xd_buffer_unmap(struct pipe_context *pctx, struct pipe_transfer *t)
{
   pipe_resource_reference(&t->resource, NULL);
   FREE(t);
}

static void
xd_texture_unmap(struct pipe_context *pctx, struct pipe_transfer *t)
{
   if (xd_resource(t->resource)->twiddled)
      xd_twiddled_unmap((struct xd_transfer *)t);
   xd_buffer_unmap(pctx, t);
}

static void
xd_flush(struct pipe_context *pctx, struct pipe_fence_handle **fence, unsigned flags)
{
   xd_draw_flush(xd_context(pctx));
   if (fence) {
      struct pipe_fence_handle *f = CALLOC_STRUCT(pipe_fence_handle);

      pipe_reference_init(&f->reference, 1);
      pctx->screen->fence_reference(pctx->screen, fence, NULL);
      *fence = f;
   }
}

static void
xd_memory_barrier(struct pipe_context *pctx, unsigned flags)
{
   /* jobs complete before launch_grid returns */
}

/* ---- compute ---- */

static void *
xd_create_compute_state(struct pipe_context *pctx, const struct pipe_compute_state *cso)
{
   struct xd_binary bin = {0};
   struct xd_compute *cs;
   nir_shader *nir;

   if (cso->ir_type != PIPE_SHADER_IR_NIR || cso->static_shared_mem)
      return NULL;
   /*
    * NIR as spirv_to_nir gives it for an OpenCL kernel (x-droid's test
    * frontend); the driver owns it from here.
    */
   nir = (nir_shader *)cso->prog;
   xd_preprocess_nir(nir);
   if (!xd_compile_nir(nir, &bin, NULL) || bin.scratch_bytes) {
      /* spilling needs scratch memory, which compute jobs do not set up yet */
      mesa_loge("xdroid: %s cannot be compiled%s", nir->info.name ? nir->info.name : "kernel",
                bin.scratch_bytes ? " (it spills)" : "");
      ralloc_free(nir);
      free(bin.code);
      return NULL;
   }
   ralloc_free(nir);

   cs = CALLOC_STRUCT(xd_compute);
   cs->code = xd_bo_create(xd_dev(pctx), bin.size, XD_HEAP_USC);
   if (!cs->code) {
      free(bin.code);
      FREE(cs);
      return NULL;
   }
   memcpy(cs->code->map, bin.code, bin.size);
   cs->size = bin.size;
   /* register chunks of 16 halves; 16 chunks (all 256 halves) encode as 0 */
   cs->chunks = CLAMP(DIV_ROUND_UP(bin.nr_halves, 16), 1, 16);
   free(bin.code);
   return cs;
}

static void
xd_bind_compute_state(struct pipe_context *pctx, void *cso)
{
   xd_context(pctx)->cs = cso;
}

static void
xd_delete_compute_state(struct pipe_context *pctx, void *cso)
{
   struct xd_compute *cs = cso;

   if (xd_context(pctx)->cs == cs)
      xd_context(pctx)->cs = NULL;
   xd_bo_destroy(xd_dev(pctx), cs->code);
   FREE(cs);
}

static void
xd_get_compute_state_info(struct pipe_context *pctx, void *cso,
                          struct pipe_compute_state_object_info *info)
{
   info->max_threads = 512;
   info->preferred_simd_size = 32;
   info->simd_sizes = 32;
   info->private_memory = 0;
}

/*
 * Constant buffer 0 of each stage, copied: a compute kernel's arguments, a
 * vertex or fragment shader's push constants (our compiler reads byte B
 * from uniform half B / 2 in every stage).
 */
static void
xd_set_constant_buffer(struct pipe_context *pctx, mesa_shader_stage shader, uint index,
                       const struct pipe_constant_buffer *cb)
{
   struct xd_context *ctx = xd_context(pctx);
   const void *src = NULL;

   if (shader >= ARRAY_SIZE(ctx->cb) || index != 0)
      return;
   ctx->cb[shader].size = 0;
   if (!cb)
      return;
   if (cb->user_buffer)
      src = cb->user_buffer;
   else if (cb->buffer)
      src = (uint8_t *)xd_resource(cb->buffer)->bo->map + cb->buffer_offset;
   if (!src || cb->buffer_size > XD_CB0_MAX) {
      mesa_loge("xdroid: constant buffer 0 larger than %u bytes", XD_CB0_MAX);
      return;
   }
   memcpy(ctx->cb[shader].data, src, cb->buffer_size);
   ctx->cb[shader].size = cb->buffer_size;
}

/* the buffers' GPU addresses, added to what the handles point at */
static void
xd_set_global_binding(struct pipe_context *pctx, unsigned first, unsigned count,
                      struct pipe_resource **resources, uint32_t **handles)
{
   struct xd_context *ctx = xd_context(pctx);

   for (unsigned i = 0; i < count && first + i < XD_MAX_GLOBALS; ++i) {
      pipe_resource_reference(&ctx->globals[first + i], resources ? resources[i] : NULL);
      if (resources && resources[i]) {
         uint64_t addr;

         memcpy(&addr, handles[i], sizeof(addr));
         addr += xd_resource(resources[i])->bo->va;
         memcpy(handles[i], &addr, sizeof(addr));
      }
   }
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

static void
xd_launch_grid(struct pipe_context *pctx, const struct pipe_grid_info *info)
{
   struct xd_context *ctx = xd_context(pctx);
   struct xd_device *dev = xd_dev(pctx);
   struct xd_compute *cs = ctx->cs;
   uint8_t *p;
   unsigned off = 0, words;
   uint32_t prog_off, main_off, total[3];
   int err;

   if (!cs || info->indirect || info->variable_shared_mem) {
      mesa_loge("xdroid: dispatch not supported yet (%s)",
                !cs ? "no kernel" : info->indirect ? "indirect" : "shared memory");
      return;
   }
   if (dev->fresh_va && ctx->usc) {
      xd_bo_destroy(dev, ctx->usc);
      xd_bo_destroy(dev, ctx->state);
      xd_bo_destroy(dev, ctx->stream);
      ctx->usc = ctx->state = ctx->stream = NULL;
   }
   if (!ctx->usc) {
      ctx->usc = xd_bo_create(dev, XD_PAGE, XD_HEAP_USC);
      ctx->state = xd_bo_create(dev, XD_PAGE, XD_HEAP_STATE);
      ctx->stream = xd_bo_create(dev, XD_STREAM_SIZE, XD_HEAP_GENERAL);
      if (!ctx->usc || !ctx->state || !ctx->stream) {
         mesa_loge("xdroid: no memory for the dispatch");
         return;
      }
   }

   /* the uniform block: one load (compute's caps say 128 bytes) */
   if (ctx->cb[MESA_SHADER_COMPUTE].size > 4 * XD_ULOAD_WORDS) {
      mesa_loge("xdroid: compute arguments over %u bytes", 4 * XD_ULOAD_WORDS);
      return;
   }
   memcpy(ctx->state->map, ctx->cb[MESA_SHADER_COMPUTE].data, ctx->cb[MESA_SHADER_COMPUTE].size);
   words = DIV_ROUND_UP(ctx->cb[MESA_SHADER_COMPUTE].size, 4);

   /* the state program */
   prog_off = (uint32_t)(ctx->usc->va - XD_USC_BASE);
   main_off = (uint32_t)(cs->code->va - XD_USC_BASE);
   p = ctx->usc->map;
   p[off++] = 0x52; p[off++] = 0x00;                          /* mov r0, imm32 */
   put32(p + off, (uint32_t)((ctx->state->va - XD_STATE_BASE) / 4)); off += 4;
   p[off++] = 0x52; p[off++] = 0x02;                          /* mov r1, 0 */
   put32(p + off, 0); off += 4;
   if (words) {                                               /* u0.. <- STATE_BASE + r0 * 4 */
      put64(p + off, 0x1b | (uint64_t)(words & 0x1f) << 21);
      off += 8;
   }
   put64(p + off, 0x1000f | (uint64_t)(cs->chunks & 0xf) << 4 |   /* start the kernel */
                  (uint64_t)(main_off >> 6) << 38);
   off += 8;
   p[off++] = 0x08; p[off++] = 0x01;                          /* stop */

   /* the CDM stream: one launch */
   for (unsigned i = 0; i < 3; ++i)
      total[i] = info->grid[i] * info->block[i];
   p = ctx->stream->map;
   put32(p + 0x00, 3);                  /* header: no shared memory, uniforms or textures */
   put32(p + 0x04, prog_off | 2 << 2);  /* the state program, 2 register chunks */
   put32(p + 0x08, total[0]);
   put32(p + 0x0c, total[1]);
   put32(p + 0x10, total[2]);
   put32(p + 0x14, info->block[0]);
   put32(p + 0x18, info->block[1]);
   put32(p + 0x1c, info->block[2]);
   put32(p + 0x20, 0xc0000160);
   put32(p + 0x24, 0x80000000);

   if (getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "trace")) {
      fprintf(stderr, "xdroid: launch: stream %#" PRIx64 ", state program %#" PRIx64
              " (r0 %#x), uniforms %u words at %#" PRIx64 ", kernel %#" PRIx64
              " (%u bytes, %u chunks), %u x %u threads:",
              ctx->stream->va, ctx->usc->va, (uint32_t)((ctx->state->va - XD_STATE_BASE) / 4),
              words, ctx->state->va, cs->code->va, cs->size, cs->chunks, total[0], info->block[0]);
      for (unsigned i = 0; i < off; ++i)
         fprintf(stderr, " %02x", ((uint8_t *)ctx->usc->map)[i]);
      fprintf(stderr, "\n");
   }
   err = xd_submit_compute(dev, ctx->stream->va);
   if (err)
      mesa_loge("xdroid: compute job failed: %d", err);
}

/* ---- the context ---- */

static void
xd_context_destroy(struct pipe_context *pctx)
{
   struct xd_context *ctx = xd_context(pctx);
   struct xd_device *dev = xd_dev(pctx);

   xd_draw_fini(ctx);
   xd_state_fini(ctx);
   if (pctx->stream_uploader)
      u_upload_destroy(pctx->stream_uploader);
   for (unsigned i = 0; i < XD_MAX_GLOBALS; ++i)
      pipe_resource_reference(&ctx->globals[i], NULL);
   xd_bo_destroy(dev, ctx->usc);
   xd_bo_destroy(dev, ctx->state);
   xd_bo_destroy(dev, ctx->stream);
   FREE(ctx);
}

struct pipe_context *
xd_context_create(struct pipe_screen *screen, void *priv, unsigned flags)
{
   struct xd_context *ctx = CALLOC_STRUCT(xd_context);

   if (!ctx)
      return NULL;
   struct pipe_context *p = &ctx->base;
   p->screen = screen;
   p->priv = priv;
   p->destroy = xd_context_destroy;
   p->flush = xd_flush;
   p->buffer_map = xd_buffer_map;
   p->invalidate_resource = xd_invalidate_resource;
   p->buffer_unmap = xd_buffer_unmap;
   p->texture_map = xd_texture_map;
   p->texture_unmap = xd_texture_unmap;
   p->texture_subdata = u_default_texture_subdata;
   p->resource_release = u_default_resource_release;
   p->buffer_subdata = u_default_buffer_subdata;
   p->transfer_flush_region = u_default_transfer_flush_region;
   p->memory_barrier = xd_memory_barrier;
   p->set_constant_buffer = xd_set_constant_buffer;
   p->create_compute_state = xd_create_compute_state;
   p->bind_compute_state = xd_bind_compute_state;
   p->delete_compute_state = xd_delete_compute_state;
   p->get_compute_state_info = xd_get_compute_state_info;
   p->set_global_binding = xd_set_global_binding;
   p->launch_grid = xd_launch_grid;
   xd_draw_init(ctx);
   xd_state_init(ctx);
   /* frontends and u_vbuf upload vertices and constants through these */
   p->stream_uploader = u_upload_create_default(p);
   p->const_uploader = p->stream_uploader;
   return p;
}
