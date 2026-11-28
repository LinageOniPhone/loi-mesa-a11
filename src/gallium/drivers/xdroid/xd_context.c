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
#include "util/libsync.h"
#include "util/log.h"
#include "util/os_file.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_surface.h"
#include "util/u_transfer.h"
#include "util/u_upload_mgr.h"
#include "xd_compiler.h"
#include "util/format/u_format.h"
#include "xd_screen.h"
#include "xd_texture.h"

#include "xd_context.h"

#define XD_STREAM_SIZE 0x10000 /* the CDM may read past the stream: keep mapped memory */

struct xd_compute {
   struct xd_bo *code;
   unsigned size, chunks;
};

/* ---- transfers: buffers are CPU-mapped and coherent; renders may be queued ---- */

static void *
xd_buffer_map(struct pipe_context *pctx, struct pipe_resource *pres, unsigned level,
              unsigned usage, const struct pipe_box *box, struct pipe_transfer **out)
{
   struct pipe_transfer *t;

   /*
    * Transform feedback: a pass writes this buffer. It runs first (a
    * recorded one) and is waited for, read or write: new storage would
    * lose what it writes.
    */
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED)) {
      struct xd_resource *res = xd_resource(pres);

      if (xd_draw_writes(xd_context(pctx), pres))
         xd_draw_flush(xd_context(pctx));
      if (res->write_point) {
         xd_wait_point(xd_dev(pctx), res->write_point, -1);
         res->write_point = 0;
      }
   }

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
   /*
    * Queued renders only read buffers (compute jobs, which write them, run
    * synchronously after the queue): a read needs no wait, and a write
    * while one still reads gets new storage the same way, the old freed
    * once that render ran. Too large to copy: wait for it.
    */
   if ((usage & PIPE_MAP_WRITE) && !(usage & PIPE_MAP_UNSYNCHRONIZED) &&
       xd_resource(pres)->bo->busy) {
      struct xd_device *dev = xd_dev(pctx);
      struct xd_resource *res = xd_resource(pres);

      if (!xd_wait_point(dev, res->bo->busy, 0)) {
         bool discard = usage & PIPE_MAP_DISCARD_WHOLE_RESOURCE;
         struct xd_bo *bo = discard || pres->width0 <= XD_RENAME_COPY_MAX
                               ? xd_bo_create(dev, res->bo->size, res->bo->heap) : NULL;

         if (bo) {
            if (!discard)
               memcpy(bo->map, res->bo->map, pres->width0);
            xd_bo_destroy(dev, res->bo);
            res->bo = bo;
         } else {
            xd_bo_wait(dev, res->bo);
         }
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
 * format: read untwiddles it, write twiddles it back at unmap.
 */
struct xd_transfer {
   struct pipe_transfer base;
   uint8_t *staging;
};

/* a layered depth texture's pixels: GL's format in staging memory, 32-bit
 * floats in the texture for the Z24 formats and Z32F_S8X24 (16-bit and
 * 32-bit float depth are stored as they are) */
static bool
xd_depth_converts(enum pipe_format f)
{
   return util_format_is_depth_or_stencil(f) && f != PIPE_FORMAT_Z16_UNORM &&
          f != PIPE_FORMAT_Z32_FLOAT;
}

static void
xd_depth_convert(enum pipe_format f, uint8_t *gl, float *tex, unsigned n, bool to_texture)
{
   const unsigned bpp = util_format_get_blocksize(f);

   for (unsigned i = 0; i < n; ++i, gl += bpp) {
      uint32_t v;
      memcpy(&v, gl, 4);
      if (to_texture) {
         switch (f) {
         case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: memcpy(&tex[i], &v, 4); break;
         case PIPE_FORMAT_X8Z24_UNORM:
         case PIPE_FORMAT_S8_UINT_Z24_UNORM: tex[i] = (v >> 8) / 16777215.0f; break;
         default: tex[i] = (v & 0xffffff) / 16777215.0f; break; /* Z24X8, Z24S8 */
         }
      } else {
         const uint32_t z = xd_unorm24(tex[i]);
         memset(gl, 0, bpp);
         switch (f) {
         case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT: memcpy(gl, &tex[i], 4); break;
         case PIPE_FORMAT_X8Z24_UNORM:
         case PIPE_FORMAT_S8_UINT_Z24_UNORM: v = z << 8; memcpy(gl, &v, 4); break;
         default: memcpy(gl, &z, 4); break;
         }
      }
   }
}

/* a box of layers between the texture and staging memory, layer by layer */
static void
xd_twiddled_copy_layers(struct xd_resource *res, unsigned level, const struct pipe_box *box,
                        uint8_t *lin, unsigned stride, uintptr_t layer_stride, bool to_texture)
{
   const enum pipe_format f = res->base.format;
   const bool conv = xd_depth_converts(f);
   const unsigned n = box->width * box->height;
   float *tmp = conv ? malloc(sizeof(float) * MAX2(n, 1)) : NULL;

   if (conv && !tmp)
      return;
   for (int z = 0; z < MAX2(box->depth, 1); ++z) {
      struct pipe_box b = *box;
      b.z = box->z + z;
      b.depth = 1;
      if (!conv) {
         xd_tex_copy_box(res, level, &b, lin + z * layer_stride, stride, to_texture);
         continue;
      }
      /* rows of the staging image are `stride` apart, the floats packed */
      if (to_texture) {
         for (int y = 0; y < box->height; ++y)
            xd_depth_convert(f, lin + z * layer_stride + (size_t)y * stride, tmp + y * box->width,
                             box->width, true);
         xd_tex_copy_box(res, level, &b, (uint8_t *)tmp, box->width * 4, true);
      } else {
         xd_tex_copy_box(res, level, &b, (uint8_t *)tmp, box->width * 4, false);
         for (int y = 0; y < box->height; ++y)
            xd_depth_convert(f, lin + z * layer_stride + (size_t)y * stride, tmp + y * box->width,
                             box->width, false);
      }
   }
   free(tmp);
}

static void *
xd_twiddled_map(struct xd_resource *res, unsigned level, unsigned usage,
                const struct pipe_box *box, struct pipe_transfer **out)
{
   struct xd_transfer *t = CALLOC_STRUCT(xd_transfer);
   /* the staging image in the resource's own format (a layered depth
    * texture's differs from what it stores: xd_depth_convert) */
   const unsigned bpp = util_format_get_blocksize(res->base.format);

   if (!t)
      return NULL;
   /* several layers (a 2D array's, a 3D texture's slices) at once: one
    * staging image per layer, layer_stride apart */
   t->staging = malloc((size_t)box->width * box->height * bpp * MAX2(box->depth, 1));
   if (!t->staging) {
      FREE(t);
      return NULL;
   }
   pipe_resource_reference(&t->base.resource, &res->base);
   t->base.level = level;
   t->base.usage = usage;
   t->base.box = *box;
   t->base.stride = box->width * bpp;
   t->base.layer_stride = (uintptr_t)t->base.stride * box->height;
   if (usage & PIPE_MAP_READ)
      xd_twiddled_copy_layers(res, level, box, t->staging, t->base.stride,
                              t->base.layer_stride, false);
   *out = &t->base;
   return t->staging;
}

static void
xd_twiddled_unmap(struct xd_transfer *t)
{
   if (t->base.usage & PIPE_MAP_WRITE)
      xd_twiddled_copy_layers(xd_resource(t->base.resource), t->base.level, &t->base.box,
                              t->staging, t->base.stride, t->base.layer_stride, true);
   free(t->staging);
}

/* 2D textures: linear render targets, twiddled sampled textures */
static void *
xd_texture_map(struct pipe_context *pctx, struct pipe_resource *pres, unsigned level,
               unsigned usage, const struct pipe_box *box, struct pipe_transfer **out)
{
   struct xd_resource *res = xd_resource(pres);
   struct pipe_transfer *t;

   if (!res->bo->map)
      return NULL; /* an imported buffer its exporter would not map */
   /* several layers at once: twiddled textures only */
   if (box->depth > 1 && !res->twiddled)
      return NULL;
   /* queued renders that write it (a target) or read it run first */
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED) && xd_draw_uses(xd_context(pctx), pres))
      xd_draw_flush(xd_context(pctx));
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED))
      xd_bo_wait(xd_dev(pctx), res->bo);
   /* a recorded pass that samples a texture, or renders into a target,
    * runs first; other uploads leave the pass (and its tile depth) alone */
   if (res->twiddled) {
      if (level > pres->last_level || box->z + MAX2(box->depth, 1) > (int)xd_tex_layers(res))
         return NULL;
      /* a pass that samples it runs before a write; one that renders into
       * it before any access */
      if (((usage & PIPE_MAP_WRITE) || pres == xd_context(pctx)->target ||
           xd_draw_renders_into(xd_context(pctx), pres)) &&
          xd_draw_uses(xd_context(pctx), pres))
         xd_draw_flush(xd_context(pctx));
      return xd_twiddled_map(res, level, usage, box, out);
   }
   if (level || box->z)
      return NULL;
   if (xd_draw_uses(xd_context(pctx), pres))
      xd_draw_flush(xd_context(pctx));
   if (xd_format_depth(pres->format)) {
      /* depth textures: a staging copy in the format, the plane's tiles
       * converted (xd_zs_copy_box) */
      struct xd_transfer *zt = CALLOC_STRUCT(xd_transfer);
      const unsigned bpp = util_format_get_blocksize(pres->format);

      if (!zt)
         return NULL;
      zt->staging = malloc((size_t)box->width * box->height * bpp);
      if (!zt->staging) {
         FREE(zt);
         return NULL;
      }
      xd_zs_materialize(res);
      pipe_resource_reference(&zt->base.resource, pres);
      zt->base.usage = usage;
      zt->base.box = *box;
      zt->base.stride = box->width * bpp;
      zt->base.layer_stride = (uintptr_t)zt->base.stride * box->height;
      if (usage & PIPE_MAP_READ)
         xd_zs_copy_box(res, box, zt->staging, zt->base.stride, false);
      *out = &zt->base;
      return zt->staging;
   }
   t = CALLOC_STRUCT(pipe_transfer);
   if (!t)
      return NULL;
   pipe_resource_reference(&t->resource, pres);
   t->usage = usage;
   t->box = *box;
   t->stride = res->stride;
   t->layer_stride = (uintptr_t)res->stride * pres->height0;
   *out = t;
   return (uint8_t *)res->bo->map + box->y * res->stride +
          box->x * util_format_get_blocksize(pres->format);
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
   if (xd_resource(t->resource)->twiddled) {
      xd_twiddled_unmap((struct xd_transfer *)t);
   } else if (t->resource->target != PIPE_BUFFER && xd_format_depth(t->resource->format)) {
      struct xd_transfer *zt = (struct xd_transfer *)t;
      if (t->usage & PIPE_MAP_WRITE)
         xd_zs_copy_box(xd_resource(t->resource), &t->box, zt->staging, t->stride, true);
      free(zt->staging);
   }
   xd_buffer_unmap(pctx, t);
}

/*
 * pipe->blit on the CPU (glCopyTexImage2D, glCopyTexSubImage2D, st/mesa's
 * format conversions): the pass runs first, then each destination pixel
 * takes the nearest source pixel (scaling and flips), unpacked to floats
 * and packed again (any colour format the maps give); channels outside
 * the mask keep the destination's. Colour only, no scissor or alpha
 * blend; a box per call.
 */
static void
xd_blit(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   struct pipe_box sb = info->src.box, db = info->dst.box;
   struct pipe_transfer *st = NULL, *dt = NULL;
   bool fx = false, fy = false;
   uint8_t *s, *d;

   if (!(info->mask & PIPE_MASK_RGBA) || info->scissor_enable || info->alpha_blend ||
       util_format_is_depth_or_stencil(info->src.format) ||
       util_format_is_depth_or_stencil(info->dst.format) || sb.depth != 1 || db.depth != 1) {
      mesa_logw("xdroid: blit %s -> %s (mask %#x) not supported yet",
                util_format_name(info->src.format), util_format_name(info->dst.format),
                info->mask);
      return;
   }
   if (sb.width < 0) { sb.x += sb.width; sb.width = -sb.width; fx = !fx; }
   if (sb.height < 0) { sb.y += sb.height; sb.height = -sb.height; fy = !fy; }
   if (db.width < 0) { db.x += db.width; db.width = -db.width; fx = !fx; }
   if (db.height < 0) { db.y += db.height; db.height = -db.height; fy = !fy; }
   if (!sb.width || !sb.height || !db.width || !db.height)
      return;
   xd_draw_flush(xd_context(pctx));
   s = pctx->texture_map(pctx, info->src.resource, info->src.level, PIPE_MAP_READ, &sb, &st);
   const bool partial = (info->mask & PIPE_MASK_RGBA) != PIPE_MASK_RGBA;
   d = s ? pctx->texture_map(pctx, info->dst.resource, info->dst.level,
                             PIPE_MAP_WRITE | (partial ? PIPE_MAP_READ : 0), &db, &dt)
         : NULL;
   float *srow = malloc(sizeof(float) * 4 * sb.width), *drow = malloc(sizeof(float) * 4 * db.width);
   if (s && d && srow && drow) {
      for (int y = 0; y < db.height; ++y) {
         int sy = (int)(((int64_t)y * 2 + 1) * sb.height / (2 * db.height));
         if (fy)
            sy = sb.height - 1 - sy;
         util_format_unpack_rgba(info->src.format, srow, s + (size_t)sy * st->stride, sb.width);
         if (partial) /* channels left out keep the destination's */
            util_format_unpack_rgba(info->dst.format, drow, d + (size_t)y * dt->stride, db.width);
         for (int x = 0; x < db.width; ++x) {
            int sx = (int)(((int64_t)x * 2 + 1) * sb.width / (2 * db.width));
            if (fx)
               sx = sb.width - 1 - sx;
            for (unsigned c = 0; c < 4; ++c)
               if (info->mask & (PIPE_MASK_R << c))
                  drow[4 * x + c] = srow[4 * sx + c];
         }
         util_format_pack_rgba(info->dst.format, d + (size_t)y * dt->stride, drow, db.width);
      }
   }
   free(srow);
   free(drow);
   if (dt)
      pctx->texture_unmap(pctx, dt);
   if (st)
      pctx->texture_unmap(pctx, st);
}

static void
xd_flush(struct pipe_context *pctx, struct pipe_fence_handle **fence, unsigned flags)
{
   struct xd_device *dev = xd_dev(pctx);

   xd_draw_flush(xd_context(pctx));
   const uint64_t point = xd_last_point(dev);
   /*
    * The end of a frame for the display (eglSwapBuffers): another process
    * (SurfaceFlinger) or the display reads the buffer once it is queued.
    * With native fences (Android) the buffer goes with a fence for the
    * render (ST_FLUSH_FENCE_FD next); without, the render runs to the end
    * here. Other flushes return with their renders queued.
    */
   if ((flags & PIPE_FLUSH_END_OF_FRAME) && !pctx->screen->caps.native_fence_fd)
      xd_wait_point(dev, point, -1);
   if (fence) {
      pctx->screen->fence_reference(pctx->screen, fence, NULL);
      *fence = xd_fence_create(point, -1);
   }
}

/* another's fence (a sync_file): EGL_ANDROID_native_fence_sync, the buffer
 * queue's fences */
static void
xd_create_fence_fd(struct pipe_context *pctx, struct pipe_fence_handle **fence, int fd,
                   enum pipe_fd_type type)
{
   *fence = type == PIPE_FD_TYPE_NATIVE_SYNC ? xd_fence_create(0, os_dupfd_cloexec(fd)) : NULL;
}

/*
 * The GPU should wait for a fence before the next job: another's is
 * waited for here (renders queued meanwhile run in order anyway); ours
 * are on the same queue, in order.
 */
static void
xd_fence_server_sync(struct pipe_context *pctx, struct pipe_fence_handle *fence,
                     uint64_t value)
{
   if (fence->fd >= 0)
      sync_wait(fence->fd, -1);
}

/* Called on a window surface's back buffer before it goes to the display
 * (eglSwapBuffers, dri_flush) and on an EGL image's texture: the pending
 * draws are flushed right after, and a render is in memory when its job
 * returns, so there is nothing to resolve or write back. */
static void
xd_flush_resource(struct pipe_context *pctx, struct pipe_resource *pres)
{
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

   /* uniform buffers: the buffer itself, read where it is (a user buffer
    * gets one) */
   if (index > 0) {
      if (shader > MESA_SHADER_FRAGMENT || index >= XD_MAX_UBOS)
         return;
      struct xd_ubo *u = &ctx->ubo[shader][index];
      pipe_resource_reference(&u->res, NULL);
      u->offset = u->size = 0;
      if (!cb)
         return;
      if (cb->buffer) {
         pipe_resource_reference(&u->res, cb->buffer);
         u->offset = cb->buffer_offset;
      } else if (cb->user_buffer) {
         u->res = pipe_buffer_create_with_data(pctx, 0, PIPE_USAGE_STREAM, cb->buffer_size,
                                               cb->user_buffer);
      }
      if (u->res)
         u->size = MIN2(cb->buffer_size, u->res->width0 - MIN2(u->offset, u->res->width0));
      return;
   }
   if (shader >= ARRAY_SIZE(ctx->cb))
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
   for (unsigned s = 0; s < ARRAY_SIZE(ctx->ubo); ++s)
      for (unsigned i = 0; i < XD_MAX_UBOS; ++i)
         pipe_resource_reference(&ctx->ubo[s][i].res, NULL);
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
   p->create_fence_fd = xd_create_fence_fd;
   p->fence_server_sync = xd_fence_server_sync;
   p->flush_resource = xd_flush_resource;
   p->buffer_map = xd_buffer_map;
   p->invalidate_resource = xd_invalidate_resource;
   p->buffer_unmap = xd_buffer_unmap;
   p->texture_map = xd_texture_map;
   p->texture_unmap = xd_texture_unmap;
   p->generate_mipmap = xd_generate_mipmap;
   /* st/mesa gathers a texture's levels with it: on the CPU, through the
    * maps (twiddled levels untwiddled and twiddled again) */
   p->resource_copy_region = util_resource_copy_region;
   p->blit = xd_blit;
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
