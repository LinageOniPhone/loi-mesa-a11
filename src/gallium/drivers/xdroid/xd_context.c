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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "util/box.h"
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
   if (usage & PIPE_MAP_WRITE)
      res->seq++;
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
   if (xd_format_zs(pres->format)) {
      /* depth and stencil buffers: a staging copy in the format, the plane's tiles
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

/*
 * glTex(Sub)Image into a twiddled texture: the client's pixels twiddled
 * straight into it (u_default_texture_subdata copied them into a linear
 * staging image first, then twiddled that), with texture_map's ordering:
 * a recorded pass that uses the texture runs first, and queued ones that
 * read it finish.
 */
static void
xd_texture_subdata(struct pipe_context *pctx, struct pipe_resource *pres, unsigned level,
                   unsigned usage, const struct pipe_box *box, const void *data, unsigned stride,
                   uintptr_t layer_stride)
{
   struct xd_resource *res = xd_resource(pres);
   const enum pipe_format f = pres->format;

   if (!res->twiddled || !res->bo->map || util_format_is_compressed(f) ||
       util_format_is_depth_or_stencil(f) ||
       !xd_tex_format(f) || util_format_get_blocksize(f) != xd_tex_format(f)->bpp ||
       level > pres->last_level ||
       box->z + MAX2(box->depth, 1) > (int)xd_tex_layers(res)) {
      u_default_texture_subdata(pctx, pres, level, usage, box, data, stride, layer_stride);
      return;
   }
   res->seq++;
   if (xd_draw_uses(xd_context(pctx), pres))
      xd_draw_flush(xd_context(pctx));
   xd_bo_wait(xd_dev(pctx), res->bo);
   for (int z = 0; z < MAX2(box->depth, 1); ++z) {
      struct pipe_box b = *box;
      b.z = box->z + z;
      b.depth = 1;
      xd_tex_copy_box(res, level, &b, (uint8_t *)data + z * layer_stride, stride, true);
   }
}

/*
 * glBufferData on a buffer the pass reads: new storage, nothing to keep.
 * A depth-stencil buffer (glInvalidateFramebuffer, glDiscardFramebufferEXT,
 * a window's ancillary buffers at a swap): the recorded pass does not
 * store it (the next draw or clear takes that back), and the next pass
 * does not load it (13.7 MB a frame for a panel-sized Z24S8 buffer).
 */
static void
xd_invalidate_resource(struct pipe_context *pctx, struct pipe_resource *pres)
{
   struct xd_resource *res = xd_resource(pres);
   struct xd_context *ctx = xd_context(pctx);
   struct xd_bo *bo;

   if (pres->target != PIPE_BUFFER && xd_format_zs(pres->format)) {
      if (pres == ctx->zs && (ctx->draws.size || ctx->clear || ctx->clear_mask)) {
         ctx->zs_discard = true;
      } else if (!xd_draw_uses(ctx, pres)) {
         res->depth_valid = false;
         res->stencil_valid = false;
      }
      return;
   }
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
   } else if (t->resource->target != PIPE_BUFFER && xd_format_zs(t->resource->format)) {
      struct xd_transfer *zt = (struct xd_transfer *)t;
      if (t->usage & PIPE_MAP_WRITE)
         xd_zs_copy_box(xd_resource(t->resource), &t->box, zt->staging, t->stride, true);
      free(zt->staging);
   }
   xd_buffer_unmap(pctx, t);
}

/*
 * pipe->blit on the CPU (glBlitFramebuffer, glCopyTexImage2D,
 * glCopyTexSubImage2D, st/mesa's format conversions): the pass runs
 * first, then each destination pixel (inside the scissor st/mesa clips
 * with) samples the source at its centre mapped into the source box, as
 * GL defines it: nearest, or linear with the edges clamped; colour through
 * floats (or the integers as they are), depth and stencil through their
 * own unpack/pack (nearest only, the other aspect of a combined format
 * kept). Channels outside the mask keep the destination's.
 */
struct blit_rows {
   enum pipe_format format;
   const uint8_t *map;
   unsigned stride, width;
   int cached[2];
   float *row[2];
};

static const float *
blit_row(struct blit_rows *r, int y)
{
   /* by parity: a linear sample's two rows (y, y + 1) never evict each
    * other */
   const unsigned i = y & 1;
   if (r->cached[i] != y) {
      util_format_unpack_rgba(r->format, r->row[i], r->map + (size_t)y * r->stride, r->width);
      r->cached[i] = y;
   }
   return r->row[i];
}

static inline int
blit_clampi(int v, int hi)
{
   return v < 0 ? 0 : v > hi ? hi : v;
}

static void
xd_blit(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   const struct pipe_box *sb = &info->src.box, *db = &info->dst.box;
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   const bool zs = util_format_is_depth_or_stencil(info->dst.format);
   const unsigned mask = info->mask & (zs ? PIPE_MASK_ZS : PIPE_MASK_RGBA);
   struct pipe_transfer *st = NULL, *dt = NULL;

   if (!mask || !db->width || !db->height || !sb->width || !sb->height ||
       sb->depth != 1 || db->depth != 1 || db->width < 0 || db->height < 0)
      return;
   if (zs != util_format_is_depth_or_stencil(info->src.format)) {
      mesa_logw("xdroid: blit %s -> %s not supported", util_format_name(info->src.format),
                util_format_name(info->dst.format));
      return;
   }
   const int SW = u_minify(src->width0, info->src.level), SH = u_minify(src->height0, info->src.level);
   const int DW = u_minify(dst->width0, info->dst.level), DH = u_minify(dst->height0, info->dst.level);
   /* the destination pixels written: the box inside the scissor and the
    * level */
   int x0 = db->x, y0 = db->y, x1 = db->x + db->width, y1 = db->y + db->height;
   if (info->scissor_enable) {
      x0 = MAX2(x0, (int)info->scissor.minx); y0 = MAX2(y0, (int)info->scissor.miny);
      x1 = MIN2(x1, (int)info->scissor.maxx); y1 = MIN2(y1, (int)info->scissor.maxy);
   }
   x0 = MAX2(x0, 0); y0 = MAX2(y0, 0); x1 = MIN2(x1, DW); y1 = MIN2(y1, DH);
   if (x0 >= x1 || y0 >= y1 || SW <= 0 || SH <= 0)
      return;

   /* drawn by the GPU where it can (no wait for the source's render) */
   if (!zs && xd_draw_blit(xd_context(pctx), info))
      return;
   xd_draw_flush(xd_context(pctx));
   struct pipe_box sbox, dbox;

   /*
    * A copy (glBlitFramebuffer at 1:1, glCopyTex(Sub)Image, a multisampled
    * target's resolve, which holds its resolved image): the same format on
    * both sides, no scaling, flip, swizzle or partial mask, and the source
    * rows inside the image. Rows copied as they are, only the box mapped
    * (unpacking every pixel to floats and back took 30 ms for 1024x1024).
    */
   {
      const struct util_format_description *fd = util_format_description(info->dst.format);
      const unsigned full = !zs ? PIPE_MASK_RGBA
                                : (util_format_has_depth(fd) ? PIPE_MASK_Z : 0) |
                                     (util_format_has_stencil(fd) ? PIPE_MASK_S : 0);
      const int w = x1 - x0, h = y1 - y0;
      const int sx0 = sb->x + (x0 - db->x), sy0 = sb->y + (y0 - db->y);
      const unsigned bpp = util_format_get_blocksize(info->dst.format);
      if (info->src.format == info->dst.format && sb->width == db->width &&
          sb->height == db->height && !info->swizzle_enable && mask == full &&
          util_format_get_blocksize(src->format) == bpp &&
          util_format_get_blocksize(dst->format) == bpp && !util_format_is_compressed(src->format) &&
          sx0 >= 0 && sy0 >= 0 && sx0 + w <= SW && sy0 + h <= SH &&
          !(src == dst && info->src.level == info->dst.level && sb->z == db->z)) {
         u_box_2d_zslice(sx0, sy0, sb->z, w, h, &sbox);
         u_box_2d_zslice(x0, y0, db->z, w, h, &dbox);
         const uint8_t *s = pctx->texture_map(pctx, src, info->src.level, PIPE_MAP_READ, &sbox, &st);
         uint8_t *d = s ? pctx->texture_map(pctx, dst, info->dst.level, PIPE_MAP_WRITE, &dbox, &dt)
                        : NULL;
         if (d) {
            for (int y = 0; y < h; ++y)
               memcpy(d + (size_t)y * dt->stride, s + (size_t)y * st->stride, (size_t)w * bpp);
            pctx->texture_unmap(pctx, dt);
         }
         if (s)
            pctx->texture_unmap(pctx, st);
         if (d)
            return;
         mesa_logw("xdroid: blit %s not mappable", util_format_name(info->dst.format));
         return;
      }
   }
   u_box_2d_zslice(0, 0, sb->z, SW, SH, &sbox);
   u_box_2d_zslice(x0, y0, db->z, x1 - x0, y1 - y0, &dbox);
   const uint8_t *s = pctx->texture_map(pctx, src, info->src.level, PIPE_MAP_READ, &sbox, &st);
   if (!s) {
      mesa_logw("xdroid: blit source %s not mappable", util_format_name(info->src.format));
      return;
   }
   /* the same image as the destination: read from a copy */
   uint8_t *copy = NULL;
   if (src == dst && info->src.level == info->dst.level && sb->z == db->z) {
      copy = malloc((size_t)st->stride * SH);
      if (!copy) {
         pctx->texture_unmap(pctx, st);
         return;
      }
      memcpy(copy, s, (size_t)st->stride * SH);
      pctx->texture_unmap(pctx, st);
      st = NULL;
      s = copy;
   }
   const unsigned sstride = st ? st->stride : util_format_get_stride(info->src.format, SW);
   const bool keep = zs || mask != PIPE_MASK_RGBA;
   uint8_t *d = pctx->texture_map(pctx, dst, info->dst.level,
                                  PIPE_MAP_WRITE | (keep ? PIPE_MAP_READ : 0), &dbox, &dt);
   const int w = x1 - x0;
   /* source coordinate of a destination pixel: box start + (pixel centre
    * - destination start) * source size / destination size (negative
    * sizes flip) */
   const double scx = (double)sb->width / db->width, scy = (double)sb->height / db->height;
   const bool linear = info->filter == PIPE_TEX_FILTER_LINEAR && !zs &&
                       !util_format_is_pure_integer(info->src.format);
   const unsigned sbpp = util_format_get_blocksize(info->src.format);

   if (d && zs) {
      float *zrow = malloc(sizeof(float) * w);
      uint8_t *srow = malloc(w);
      int *sx = malloc(sizeof(int) * w);
      if (zrow && srow && sx) {
         for (int x = 0; x < w; ++x)
            sx[x] = blit_clampi((int)floor(sb->x + (x0 + x - db->x + 0.5) * scx), SW - 1);
         for (int y = 0; y < y1 - y0; ++y) {
            const int sy = blit_clampi((int)floor(sb->y + (y0 + y - db->y + 0.5) * scy), SH - 1);
            const uint8_t *sr = s + (size_t)sy * sstride;
            uint8_t *dr = d + (size_t)y * dt->stride;
            if ((mask & PIPE_MASK_Z) && util_format_has_depth(util_format_description(info->dst.format)) &&
                util_format_has_depth(util_format_description(info->src.format))) {
               for (int x = 0; x < w; ++x)
                  util_format_unpack_z_float(info->src.format, &zrow[x], sr + sx[x] * sbpp, 1);
               util_format_pack_z_float(info->dst.format, dr, zrow, w);
            }
            if ((mask & PIPE_MASK_S) && util_format_has_stencil(util_format_description(info->dst.format)) &&
                util_format_has_stencil(util_format_description(info->src.format))) {
               for (int x = 0; x < w; ++x)
                  util_format_unpack_s_8uint(info->src.format, &srow[x], sr + sx[x] * sbpp, 1);
               util_format_pack_s_8uint(info->dst.format, dr, srow, w);
            }
         }
      }
      free(zrow);
      free(srow);
      free(sx);
   } else if (d) {
      struct blit_rows rows = { info->src.format, s, sstride, SW, { -1, -1 },
                                { malloc(sizeof(float) * 4 * SW), malloc(sizeof(float) * 4 * SW) } };
      float *drow = malloc(sizeof(float) * 4 * w);
      int *sx0 = malloc(sizeof(int) * w * 2);
      float *fx = malloc(sizeof(float) * w);
      const bool dint = util_format_is_pure_integer(info->dst.format);
      union { float f; uint32_t u; } one = { .u = 1 };
      if (!dint)
         one.f = 1.0f;
      if (rows.row[0] && rows.row[1] && drow && sx0 && fx) {
         for (int x = 0; x < w; ++x) {
            const double u = sb->x + (x0 + x - db->x + 0.5) * scx;
            if (linear) {
               const double t = u - 0.5, f0 = floor(t);
               sx0[2 * x] = blit_clampi((int)f0, SW - 1);
               sx0[2 * x + 1] = blit_clampi((int)f0 + 1, SW - 1);
               fx[x] = (float)(t - f0);
            } else {
               sx0[2 * x] = sx0[2 * x + 1] = blit_clampi((int)floor(u), SW - 1);
               fx[x] = 0;
            }
         }
         for (int y = 0; y < y1 - y0; ++y) {
            const double v = sb->y + (y0 + y - db->y + 0.5) * scy;
            int ya, yb;
            float fy = 0;
            if (linear) {
               const double t = v - 0.5, f0 = floor(t);
               ya = blit_clampi((int)f0, SH - 1);
               yb = blit_clampi((int)f0 + 1, SH - 1);
               fy = (float)(t - f0);
            } else {
               ya = yb = blit_clampi((int)floor(v), SH - 1);
            }
            uint8_t *dr = d + (size_t)y * dt->stride;
            if (keep)
               util_format_unpack_rgba(info->dst.format, drow, dr, w);
            const float *ra = blit_row(&rows, ya);
            const float *rb = linear ? blit_row(&rows, yb) : ra;
            for (int x = 0; x < w; ++x) {
               float px[4];
               const int a = sx0[2 * x], b = sx0[2 * x + 1];
               if (linear) {
                  for (unsigned c = 0; c < 4; ++c) {
                     const float top = ra[4 * a + c] + (ra[4 * b + c] - ra[4 * a + c]) * fx[x];
                     const float bot = rb[4 * a + c] + (rb[4 * b + c] - rb[4 * a + c]) * fx[x];
                     px[c] = top + (bot - top) * fy;
                  }
               } else {
                  memcpy(px, &ra[4 * a], sizeof(px));
               }
               for (unsigned c = 0; c < 4; ++c) {
                  if (!(mask & (PIPE_MASK_R << c)))
                     continue;
                  float val = px[c];
                  if (info->swizzle_enable) {
                     const unsigned sw = info->swizzle[c];
                     val = sw == PIPE_SWIZZLE_0 ? 0.0f : sw == PIPE_SWIZZLE_1 ? one.f :
                           sw <= PIPE_SWIZZLE_W ? px[sw] : px[c];
                  }
                  drow[4 * x + c] = val;
               }
            }
            util_format_pack_rgba(info->dst.format, dr, drow, w);
         }
      }
      free(rows.row[0]);
      free(rows.row[1]);
      free(drow);
      free(sx0);
      free(fx);
   } else {
      mesa_logw("xdroid: blit destination %s not mappable", util_format_name(info->dst.format));
   }
   if (dt)
      pctx->texture_unmap(pctx, dt);
   if (st)
      pctx->texture_unmap(pctx, st);
   free(copy);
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
   if (xd_debug("cb")) {
      fprintf(stderr, "xdroid: constants %u (%u bytes):", shader, cb->buffer_size);
      for (unsigned i = 0; i < cb->buffer_size / 4 && i < 64; ++i)
         fprintf(stderr, " %08x", ((const uint32_t *)src)[i]);
      fprintf(stderr, "\n");
   }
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

   if (xd_debug("trace")) {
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
   ctx->sample_mask = ~0u;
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
   p->texture_subdata = xd_texture_subdata;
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
