/* SPDX-License-Identifier: MIT */
/*
 * Transfers (copies, blits, fills, buffer updates) on Apple's G9P, done by
 * the CPU: the A10's memory is all CPU-visible, and its GPU transfer path
 * (the TQ, Rogue USC shaders) does not exist here yet. A transfer sub-command
 * waits for its dependencies, runs its commands on the mapped memory and
 * signals its sync from the CPU.
 *
 * Surfaces are linear (row stride in texels) or twiddled: Morton order with
 * the y bit first over the power-of-two padded size, interleaving while both
 * dimensions have bits (the A10 notes' RENDER.md "Textures with our
 * encodings"). Copies convert formats through util_format when they differ
 * and scale with nearest or linear sampling; YUV is not handled. MSAA colour
 * resolves are drawn by the GPU where they can be (g9p_meta_resolve()).
 *
 * The same copies serve VK_EXT_host_image_copy: an upload goes straight from
 * the application's memory into the image, without a staging buffer and a
 * second copy (Zink's glTexSubImage, a compositor's window contents).
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "vk_command_pool.h"
#include "vk_format.h"
#include "vk_enum_to_str.h"
#include "vk_sync.h"
#include "vk_meta.h"
#include "vk_internal_exts.h"
#include "util/ralloc.h"
#include "compiler/nir/nir_builder.h"
#include "util/bitset.h"

#include "util/format/u_format.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/os_time.h"

#include "pvr_buffer.h"
#include "pvr_cmd_buffer.h"
#include "pvr_physical_device.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_g9p.h"
#include "pvr_image.h"
#include "pvr_job_transfer.h"
#include "pvr_winsys.h"

/* The CPU address of a device address in a bound buffer or image, or NULL */
uint8_t *
PVR_PER_ARCH(g9p_cpu_addr)(struct pvr_device *device, uint64_t addr)
{
   uint8_t *ptr = NULL;

   simple_mtx_lock(&device->g9p_vmas.lock);
   util_dynarray_foreach (&device->g9p_vmas.vmas, struct pvr_winsys_vma *, v) {
      struct pvr_winsys_vma *vma = *v;

      if (addr < vma->dev_addr.addr || addr >= vma->dev_addr.addr + vma->size)
         continue;
      if (!vma->bo->map && device->ws->ops->buffer_map(vma->bo, NULL) != VK_SUCCESS)
         break;
      ptr = (uint8_t *)vma->bo->map + vma->bo_offset + (addr - vma->dev_addr.addr);
      break;
   }
   simple_mtx_unlock(&device->g9p_vmas.lock);
   return ptr;
}

struct surface {
   uint8_t *base;
   enum pipe_format format;
   unsigned bpp, stride, width, height;
   /*
    * 1, 2, 4 or 8. A multisampled surface is twiddled by pixel, each pixel's
    * samples one after another; its texels here are the samples, sx x sy of
    * them a pixel (ms_shape()), and width and height count them.
    */
   unsigned samples, sx, sy;
   /* the pixels' width and height */
   unsigned pw, ph;
   /* D32F_S8: from the depth to the stencil, 0 when unknown */
   uint64_t stencil_offset;
   bool twiddled;
};

/* A surface's samples, with its width and height in pixels: then counted in samples */
static void
surface_samples(struct surface *out, unsigned samples)
{
   out->samples = samples == 2 || samples == 4 || samples == 8 ? samples : 1;
   out->sx = out->samples >= 4 ? 2 : 1;
   out->sy = out->samples / out->sx;
   out->pw = out->width;
   out->ph = out->height;
   out->width *= out->sx;
   out->height *= out->sy;
}

static bool
surface_init(struct pvr_device *device, const struct pvr_transfer_cmd_surface *s,
             struct surface *out)
{
   out->base = PVR_PER_ARCH(g9p_cpu_addr)(device, s->dev_addr.addr);
   out->format = vk_format_to_pipe_format(s->vk_format);
   out->bpp = vk_format_get_blocksize(s->vk_format);
   out->stride = s->stride ? s->stride : s->width;
   out->width = s->width;
   out->height = s->height;
   out->twiddled = s->mem_layout == PVR_MEMLAYOUT_TWIDDLED;
   out->stencil_offset = s->g9p_stencil_offset;
   surface_samples(out, s->sample_count);
   if (!out->base)
      mesa_loge("G9P transfer: no CPU mapping for %#" PRIx64, s->dev_addr.addr);
   return out->base != NULL;
}

static unsigned
twiddle(unsigned x, unsigned y, unsigned w, unsigned h)
{
   const unsigned pw = util_next_power_of_two(MAX2(w, 1));
   const unsigned ph = util_next_power_of_two(MAX2(h, 1));
   unsigned m = 0, bit = 0;

   for (unsigned i = 0; (1u << i) < pw || (1u << i) < ph; i++) {
      if ((1u << i) < ph)
         m |= ((y >> i) & 1) << bit++;
      if ((1u << i) < pw)
         m |= ((x >> i) & 1) << bit++;
   }
   return m;
}

/*
 * Sample k's place in its pixel's block of sx x sy texels, and back: 2x
 * one above the other, 4x 2x2 with y in bit 0 (the twiddled order of a
 * surface of twice the size), 8x 2x4 with y in bits 0 and 2
 */
static void
ms_sample_xy(const struct surface *s, unsigned k, unsigned *dx, unsigned *dy)
{
   *dx = s->samples >= 4 ? (k >> 1) & 1 : 0;
   *dy = s->samples == 2 ? k : s->samples == 8 ? (k & 1) | ((k >> 2) & 1) << 1 : k & 1;
}

static unsigned
ms_sample_bits(const struct surface *s, unsigned dx, unsigned dy)
{
   return (s->samples >= 4 ? dx << 1 : 0) | (s->samples == 8 ? (dy & 1) | (dy >> 1) << 2 : dy);
}

/*
 * A texel's byte offset is a column part plus a row part: in twiddled
 * surfaces the x and y bits of the index are interleaved, disjoint, and
 * a multisampled one's pixel index (times the samples) and sample index too
 */
static size_t
column_offset(const struct surface *s, unsigned x)
{
   if (s->twiddled && s->samples > 1)
      return ((size_t)twiddle(x / s->sx, 0, s->pw, s->ph) * s->samples +
              ms_sample_bits(s, x % s->sx, 0)) * s->bpp;
   if (s->twiddled)
      return (size_t)twiddle(x, 0, s->width, s->height) * s->bpp;
   return (size_t)x * s->bpp;
}

static size_t
row_offset(const struct surface *s, unsigned y)
{
   if (s->twiddled && s->samples > 1)
      return ((size_t)twiddle(0, y / s->sy, s->pw, s->ph) * s->samples +
              ms_sample_bits(s, 0, y % s->sy)) * s->bpp;
   if (s->twiddled)
      return (size_t)twiddle(0, y, s->width, s->height) * s->bpp;
   return (size_t)y * s->stride * s->bpp;
}

/*
 * Block access to the GPU's memory. The CPU maps it write-combined, i.e.
 * uncached: every load is a bus transaction of its own, so texel-sized loads
 * scattered over a twiddled surface crawl (a 1024x1024 four-sample resolve
 * took about 300 ms). The bytes a block of texels spans are copied out with
 * one memcpy instead, which streams them in wide sequential loads, and the
 * texels are gathered from that cached copy; writes go out the same way.
 */
#define G9P_BLOCK_BYTES 16384

/*
 * The side of the aligned squares of texels that a twiddled surface keeps
 * contiguous (their x and y bits are the index's lowest ones while both
 * dimensions have bits): a power of two no larger than either padded
 * dimension, and at most G9P_BLOCK_BYTES of texel_bytes each.
 */
static unsigned
twiddled_block_side(const struct surface *s, unsigned texel_bytes)
{
   unsigned side = MIN2(util_next_power_of_two(MAX2(s->width, 1)),
                        util_next_power_of_two(MAX2(s->height, 1)));

   while (side > 1 && (size_t)side * side * texel_bytes > G9P_BLOCK_BYTES)
      side /= 2;
   return side;
}

/* The offsets of the columns x0 + i * step, i < n */
static void
column_offsets(const struct surface *s, unsigned x0, unsigned step, unsigned n, size_t *out)
{
   for (unsigned i = 0; i < n; i++)
      out[i] = column_offset(s, x0 + i * step);
}

/* The offsets of the rows y0 + i * step, i < n */
static void
row_offsets(const struct surface *s, unsigned y0, unsigned step, unsigned n, size_t *out)
{
   for (unsigned i = 0; i < n; i++)
      out[i] = row_offset(s, y0 + i * step);
}

static inline void
copy_texel(uint8_t *restrict to, const uint8_t *restrict from, unsigned bytes)
{
   switch (bytes) {
   case 1:
      *to = *from;
      break;
   case 2:
      memcpy(to, from, 2);
      break;
   case 4:
      memcpy(to, from, 4);
      break;
   case 8:
      memcpy(to, from, 8);
      break;
   case 16:
      memcpy(to, from, 16);
      break;
   default:
      memcpy(to, from, bytes);
      break;
   }
}

/*
 * The texels [x0, x1) x [y0, y1) of a mapping (rows[] and cols[] are the
 * offsets of its rows and columns) into out, row after row, bpp bytes each:
 * a linear surface a row at a time; a twiddled one through scratch
 * (G9P_BLOCK_BYTES) when the bytes the block spans fit it, as a block within
 * an aligned twiddled_block_side() square does, else a texel at a time.
 */
static void
read_block(const struct surface *s, const size_t *rows, const size_t *cols, unsigned x0,
           unsigned x1, unsigned y0, unsigned y1, unsigned bpp, uint8_t *scratch, uint8_t *out)
{
   const size_t lo = rows[y0] + cols[x0];
   const size_t span = rows[y1 - 1] + cols[x1 - 1] + bpp - lo;
   const size_t row_bytes = (size_t)(x1 - x0) * bpp;

   if (!s->twiddled) {
      for (unsigned y = y0; y < y1; y++, out += row_bytes)
         memcpy(out, s->base + rows[y] + cols[x0], row_bytes);
   } else if (span <= G9P_BLOCK_BYTES) {
      memcpy(scratch, s->base + lo, span);
      for (unsigned y = y0; y < y1; y++, out += row_bytes) {
         const size_t row = rows[y] - lo;

         for (unsigned x = x0; x < x1; x++)
            copy_texel(out + (size_t)(x - x0) * bpp, scratch + (row + cols[x]), bpp);
      }
   } else {
      for (unsigned y = y0; y < y1; y++, out += row_bytes)
         for (unsigned x = x0; x < x1; x++)
            copy_texel(out + (size_t)(x - x0) * bpp, s->base + rows[y] + cols[x], bpp);
   }
}

/*
 * read_block() the other way: in (row after row) into the texels
 * [x0, x1) x [y0, y1) of a mapping, a linear surface a row at a time. A
 * twiddled block that is all the bytes it spans is scattered in scratch and
 * written in one piece; the other texels between a block's first and last
 * must not be written, so a partial block goes a texel at a time.
 */
static void
write_block(const struct surface *s, const size_t *rows, const size_t *cols, unsigned x0,
            unsigned x1, unsigned y0, unsigned y1, unsigned bpp, uint8_t *scratch,
            const uint8_t *in)
{
   const size_t lo = rows[y0] + cols[x0];
   const size_t span = rows[y1 - 1] + cols[x1 - 1] + bpp - lo;
   const size_t row_bytes = (size_t)(x1 - x0) * bpp;

   if (!s->twiddled) {
      for (unsigned y = y0; y < y1; y++, in += row_bytes)
         memcpy(s->base + rows[y] + cols[x0], in, row_bytes);
   } else if (span == row_bytes * (y1 - y0) && span <= G9P_BLOCK_BYTES) {
      for (unsigned y = y0; y < y1; y++, in += row_bytes) {
         const size_t row = rows[y] - lo;

         for (unsigned x = x0; x < x1; x++)
            copy_texel(scratch + (row + cols[x]), in + (size_t)(x - x0) * bpp, bpp);
      }
      memcpy(s->base + lo, scratch, span);
   } else {
      for (unsigned y = y0; y < y1; y++, in += row_bytes)
         for (unsigned x = x0; x < x1; x++)
            copy_texel(s->base + rows[y] + cols[x], in + (size_t)(x - x0) * bpp, bpp);
   }
}

/* The end of the block of side texels (aligned in the surface) that holds start + i, relative to start, at most n */
static unsigned
block_end(unsigned start, unsigned i, unsigned side, unsigned n)
{
   return MIN2(n, (start + i) / side * side + side - start);
}

/*
 * D32_SFLOAT_S8_UINT is two planes in one allocation, as the ZLS has it
 * (g9p_ds_stencil_offset()): D32 first, S8 after it. A surface's view of one
 * plane, unchanged for a surface that holds only that aspect.
 */
static struct surface
ds_plane(const struct surface *s, bool depth)
{
   struct surface p = *s;

   if (s->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
      p.bpp = depth ? 4 : 1;
      if (!depth && s->stencil_offset)
         p.base += s->stencil_offset;
      else if (!depth)
         p.base += (size_t)(s->twiddled ? util_next_power_of_two(s->width) : s->stride) *
                   (s->twiddled ? util_next_power_of_two(s->height) : s->height) * 4;
   }
   return p;
}

static void
fill(const struct pvr_transfer_cmd *cmd, const struct surface *dst)
{
   const VkRect2D scaled = { { cmd->scissor.offset.x * dst->sx, cmd->scissor.offset.y * dst->sy },
                             { cmd->scissor.extent.width * dst->sx, cmd->scissor.extent.height * dst->sy } };
   const VkRect2D *r = &scaled;
   uint8_t packed[16] = { 0 };

   /*
    * Depth/stencil: the formats have no RGBA pack function (a NULL call, which
    * crashed Chromium's GPU process on ANGLE's depth clears). The value is
    * clear_color[0].f for depth and clear_color[1].ui for stencil; with
    * DSMERGE only the aspect PICKD names is written. D32F_S8 is two planes
    * (ds_plane()); packed formats keep the other aspect, the zs pack
    * functions merge into the texel.
    */
   if (util_format_is_depth_or_stencil(dst->format)) {
      const bool merge = cmd->flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE;
      const bool do_depth = util_format_has_depth(util_format_description(dst->format)) &&
                            (!merge || (cmd->flags & PVR_TRANSFER_CMD_FLAGS_PICKD));
      const bool do_stencil = util_format_has_stencil(util_format_description(dst->format)) &&
                              (!merge || !(cmd->flags & PVR_TRANSFER_CMD_FLAGS_PICKD));
      const float z = CLAMP(cmd->clear_color[0].f, 0.0f, 1.0f);
      const uint8_t s = cmd->clear_color[1].ui;

      for (unsigned aspect = 0; aspect < 2; aspect++) {
         const bool depth = aspect == 0;
         struct surface p = *dst;

         if (depth ? !do_depth : !do_stencil)
            continue;
         if (dst->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT) {
            p = ds_plane(dst, depth);
            p.format = depth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_S8_UINT;
         }
         for (unsigned y = 0; y < r->extent.height; y++) {
            uint8_t *row = p.base + row_offset(&p, r->offset.y + y);

            for (unsigned x = 0; x < r->extent.width; x++) {
               uint8_t *t = row + column_offset(&p, r->offset.x + x);

               if (depth)
                  util_format_pack_z_float(p.format, t, &z, 1);
               else
                  util_format_pack_s_8uint(p.format, t, &s, 1);
            }
         }
      }
      return;
   }

   if (util_format_is_pure_integer(dst->format))
      util_format_pack_rgba(dst->format, packed, (const uint32_t[4]){ cmd->clear_color[0].ui,
                                                                       cmd->clear_color[1].ui,
                                                                       cmd->clear_color[2].ui,
                                                                       cmd->clear_color[3].ui },
                            1);
   else
      util_format_pack_rgba(dst->format, packed, (const float[4]){ cmd->clear_color[0].f,
                                                                    cmd->clear_color[1].f,
                                                                    cmd->clear_color[2].f,
                                                                    cmd->clear_color[3].f },
                            1);
   size_t *cols = malloc(r->extent.width * sizeof(*cols));

   if (!cols)
      return;
   for (unsigned x = 0; x < r->extent.width; x++)
      cols[x] = column_offset(dst, r->offset.x + x);
   for (unsigned y = 0; y < r->extent.height; y++) {
      uint8_t *row = dst->base + row_offset(dst, r->offset.y + y);

      for (unsigned x = 0; x < r->extent.width; x++)
         memcpy(row + cols[x], packed, dst->bpp);
   }
   free(cols);
}


/* One aspect: the format pack functions have no depth/stencil conversions */
static void copy_samples(const struct pvr_rect_mapping *m, const struct surface *src, const struct surface *dst);

static void
copy_ds_aspect(const struct pvr_rect_mapping *m, const struct surface *src,
               const struct surface *dst, bool depth)
{
   const struct surface sp = ds_plane(src, depth), dp = ds_plane(dst, depth);

   /* samples to resolve or scale: the plane's own format through copy_samples() */
   if (src->samples != 1 || dst->samples != 1) {
      struct surface a = sp, b = dp;

      if (src->format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         a.format = b.format = depth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_S8_UINT;
      copy_samples(m, &a, &b);
      return;
   }
   for (unsigned y = 0; y < m->dst_rect.extent.height; y++) {
      uint8_t *d = dp.base + row_offset(&dp, m->dst_rect.offset.y + y);
      const uint8_t *s = sp.base + row_offset(&sp, m->src_rect.offset.y + y);

      for (unsigned x = 0; x < m->dst_rect.extent.width; x++)
         memcpy(d + column_offset(&dp, m->dst_rect.offset.x + x),
                s + column_offset(&sp, m->src_rect.offset.x + x), dp.bpp);
   }
}

/*
 * copy() of a format into itself, unscaled and unflipped, from or to a
 * twiddled surface: a block at a time, the blocks aligned to the source's
 * contiguous squares when it is twiddled (reading the mapping is the slow
 * part), else to the destination's. Chromium reads its frame back from a
 * twiddled image every frame (vkCmdCopyImageToBuffer), a texel-sized
 * uncached load per texel before. False when out of memory.
 */
static bool
copy_blocks(const struct pvr_rect_mapping *m, const struct surface *src, const struct surface *dst)
{
   const unsigned w = m->dst_rect.extent.width, h = m->dst_rect.extent.height, bpp = dst->bpp;
   const struct surface *t = src->twiddled ? src : dst;
   const VkOffset2D origin = src->twiddled ? m->src_rect.offset : m->dst_rect.offset;
   const unsigned side = twiddled_block_side(t, bpp);

   if (!w || !h)
      return true;

   size_t *tables = malloc(sizeof(size_t) * 2 * (w + h));
   /* the source span, the block, the destination's scatter */
   uint8_t *bytes = malloc(3 * G9P_BLOCK_BYTES);

   if (!tables || !bytes) {
      free(bytes);
      free(tables);
      return false;
   }

   size_t *scols = tables, *dcols = tables + w, *srows = tables + 2 * w, *drows = srows + h;
   uint8_t *block = bytes + G9P_BLOCK_BYTES, *wscratch = block + G9P_BLOCK_BYTES;

   column_offsets(src, m->src_rect.offset.x, 1, w, scols);
   row_offsets(src, m->src_rect.offset.y, 1, h, srows);
   column_offsets(dst, m->dst_rect.offset.x, 1, w, dcols);
   row_offsets(dst, m->dst_rect.offset.y, 1, h, drows);

   for (unsigned y0 = 0, y1; y0 < h; y0 = y1) {
      y1 = block_end(origin.y, y0, side, h);
      for (unsigned x0 = 0, x1; x0 < w; x0 = x1) {
         x1 = block_end(origin.x, x0, side, w);
         read_block(src, srows, scols, x0, x1, y0, y1, bpp, bytes, block);
         write_block(dst, drows, dcols, x0, x1, y0, y1, bpp, wscratch, block);
      }
   }
   free(bytes);
   free(tables);
   return true;
}

static void
copy(const struct pvr_rect_mapping *m, const struct surface *src, const struct surface *dst)
{
   const bool same = src->format == dst->format ||
                     (src->bpp == dst->bpp && util_format_is_compressed(src->format));
   const bool integer = util_format_is_pure_integer(src->format);
   const unsigned dw = m->dst_rect.extent.width, dh = m->dst_rect.extent.height;
   const unsigned sw = m->src_rect.extent.width, sh = m->src_rect.extent.height;

   /* linear to linear, unscaled and unflipped: whole rows */
   if (same && !src->twiddled && !dst->twiddled && sw == dw && sh == dh && !m->flip_x &&
       !m->flip_y) {
      for (unsigned y = 0; y < dh; y++)
         memcpy(dst->base + row_offset(dst, m->dst_rect.offset.y + y) +
                   column_offset(dst, m->dst_rect.offset.x),
                src->base + row_offset(src, m->src_rect.offset.y + y) +
                   column_offset(src, m->src_rect.offset.x),
                (size_t)dw * dst->bpp);
      return;
   }

   /*
    * RGBA8 <-> BGRA8 (unorm or both sRGB), linear to linear, unscaled: whole rows through a
    * cached buffer with red and blue swapped. Firefox copies its 1024x1024 WebGL frame into a
    * BGRA image every frame: through the unpack/pack below that took 28 ms.
    */
   {
      const enum pipe_format a = src->format, b = dst->format;
      const bool swap = (a == PIPE_FORMAT_R8G8B8A8_UNORM && b == PIPE_FORMAT_B8G8R8A8_UNORM) ||
                        (a == PIPE_FORMAT_B8G8R8A8_UNORM && b == PIPE_FORMAT_R8G8B8A8_UNORM) ||
                        (a == PIPE_FORMAT_R8G8B8A8_SRGB && b == PIPE_FORMAT_B8G8R8A8_SRGB) ||
                        (a == PIPE_FORMAT_B8G8R8A8_SRGB && b == PIPE_FORMAT_R8G8B8A8_SRGB) ||
                        (a == PIPE_FORMAT_R8G8B8X8_UNORM && b == PIPE_FORMAT_B8G8R8X8_UNORM) ||
                        (a == PIPE_FORMAT_B8G8R8X8_UNORM && b == PIPE_FORMAT_R8G8B8X8_UNORM) ||
                        (a == PIPE_FORMAT_R8G8B8A8_UNORM && b == PIPE_FORMAT_B8G8R8X8_UNORM) ||
                        (a == PIPE_FORMAT_B8G8R8A8_UNORM && b == PIPE_FORMAT_R8G8B8X8_UNORM);

      if (swap && !src->twiddled && !dst->twiddled && sw == dw && sh == dh && !m->flip_x &&
          !m->flip_y && src->samples == 1 && dst->samples == 1) {
         uint32_t *tmp = malloc((size_t)dw * 4);

         if (tmp) {
            for (unsigned y = 0; y < dh; y++) {
               memcpy(tmp, src->base + row_offset(src, m->src_rect.offset.y + y) +
                              column_offset(src, m->src_rect.offset.x),
                      (size_t)dw * 4);
               for (unsigned x = 0; x < dw; x++) {
                  const uint32_t v = tmp[x];

                  tmp[x] = (v & 0xff00ff00u) | ((v & 0xffu) << 16) | ((v >> 16) & 0xffu);
               }
               memcpy(dst->base + row_offset(dst, m->dst_rect.offset.y + y) +
                         column_offset(dst, m->dst_rect.offset.x),
                      tmp, (size_t)dw * 4);
            }
            free(tmp);
            return;
         }
      }
   }

   if (same && sw == dw && sh == dh && !m->flip_x && !m->flip_y &&
       (src->twiddled || dst->twiddled) && copy_blocks(m, src, dst))
      return;

   /* each destination column's source and destination offsets */
   size_t *cols = malloc(2 * dw * sizeof(*cols));

   if (!cols)
      return;
   for (unsigned x = 0; x < dw; x++) {
      /* nearest: the source texel under the destination texel's centre */
      unsigned sx = sw == dw ? x : (2 * x + 1) * sw / (2 * dw);

      if (m->flip_x)
         sx = sw - 1 - sx;
      cols[2 * x] = column_offset(src, m->src_rect.offset.x + sx);
      cols[2 * x + 1] = column_offset(dst, m->dst_rect.offset.x + x);
   }
   for (unsigned y = 0; y < dh; y++) {
      unsigned sy = sh == dh ? y : (2 * y + 1) * sh / (2 * dh);

      if (m->flip_y)
         sy = sh - 1 - sy;

      const uint8_t *src_row = src->base + row_offset(src, m->src_rect.offset.y + sy);
      uint8_t *dst_row = dst->base + row_offset(dst, m->dst_rect.offset.y + y);

      if (same && dst->bpp == 4) {
         for (unsigned x = 0; x < dw; x++)
            *(uint32_t *)(dst_row + cols[2 * x + 1]) = *(const uint32_t *)(src_row + cols[2 * x]);
         continue;
      }
      for (unsigned x = 0; x < dw; x++) {
         const uint8_t *from = src_row + cols[2 * x];
         uint8_t *to = dst_row + cols[2 * x + 1];

         if (same) {
            memcpy(to, from, dst->bpp);
         } else if (integer) {
            uint32_t v[4];

            util_format_unpack_rgba(src->format, v, from, 1);
            util_format_pack_rgba(dst->format, to, v, 1);
         } else {
            float v[4];

            util_format_unpack_rgba(src->format, v, from, 1);
            util_format_pack_rgba(dst->format, to, v, 1);
         }
      }
   }
   free(cols);
}

/* A scaled blit with linear filtering; texels past the source's edges clamp */
static void
copy_linear_texels(const struct pvr_rect_mapping *m, const struct surface *src, const struct surface *dst)
{
   const unsigned dw = m->dst_rect.extent.width, dh = m->dst_rect.extent.height;
   const unsigned sw = m->src_rect.extent.width, sh = m->src_rect.extent.height;

   for (unsigned y = 0; y < dh; y++) {
      float v = (y + 0.5f) * sh / dh;

      if (m->flip_y)
         v = sh - v;
      v += m->src_rect.offset.y - 0.5f;

      const int y0 = floorf(v);
      const float fy = v - y0;
      const unsigned rows[2] = { CLAMP(y0, 0, (int)src->height - 1),
                                 CLAMP(y0 + 1, 0, (int)src->height - 1) };
      uint8_t *dst_row = dst->base + row_offset(dst, m->dst_rect.offset.y + y);

      for (unsigned x = 0; x < dw; x++) {
         float u = (x + 0.5f) * sw / dw;

         if (m->flip_x)
            u = sw - u;
         u += m->src_rect.offset.x - 0.5f;

         const int x0 = floorf(u);
         const float fx = u - x0;
         const unsigned cols[2] = { CLAMP(x0, 0, (int)src->width - 1),
                                    CLAMP(x0 + 1, 0, (int)src->width - 1) };
         float sum[4] = { 0 };

         for (unsigned j = 0; j < 2; j++) {
            for (unsigned i = 0; i < 2; i++) {
               const float weight = (j ? fy : 1 - fy) * (i ? fx : 1 - fx);
               float texel[4];

               util_format_unpack_rgba(src->format, texel,
                                       src->base + row_offset(src, rows[j]) +
                                          column_offset(src, cols[i]),
                                       1);
               for (unsigned c = 0; c < 4; c++)
                  sum[c] += weight * texel[c];
            }
         }
         util_format_pack_rgba(dst->format, dst_row + column_offset(dst, m->dst_rect.offset.x + x),
                               sum, 1);
      }
   }
}

/*
 * copy_linear_texels() a row at a time, with its arithmetic unchanged. Texel by texel it
 * read four source texels per output texel from the GPU's mapping (slow to read) and
 * recomputed each twiddled offset: an 800x600 level's mipmap took 33 ms, and glmark2's
 * terrain and refract spent most of their frames there. Here the source the mapping reads
 * is copied out once, the offsets are computed once per column and row, and the formats
 * are converted a row at a time.
 */
static void
copy_linear(const struct pvr_rect_mapping *m, const struct surface *src, const struct surface *dst)
{
   const unsigned dw = m->dst_rect.extent.width, dh = m->dst_rect.extent.height;
   const unsigned sw = m->src_rect.extent.width, sh = m->src_rect.extent.height;
   const unsigned sbpp = src->bpp, dbpp = dst->bpp;
   size_t *src_cols = malloc(sizeof(size_t) * 2 * dw);
   size_t *dst_cols = malloc(sizeof(size_t) * dw);
   float *fxs = malloc(sizeof(float) * dw);
   uint8_t *gathered = malloc((size_t)sbpp * dw);
   uint8_t *packed = malloc((size_t)dbpp * dw);
   float *texels = malloc(sizeof(float) * 4 * dw);
   float *sums = malloc(sizeof(float) * 4 * dw);
   uint8_t *copy = NULL;

   if (!dw || !dh || !src_cols || !dst_cols || !fxs || !gathered || !packed || !texels || !sums)
      goto fallback;

   size_t col_lo = SIZE_MAX, col_hi = 0, row_lo = SIZE_MAX, row_hi = 0;

   for (unsigned x = 0; x < dw; x++) {
      float u = (x + 0.5f) * sw / dw;

      if (m->flip_x)
         u = sw - u;
      u += m->src_rect.offset.x - 0.5f;

      const int x0 = floorf(u);

      fxs[x] = u - x0;
      for (unsigned i = 0; i < 2; i++) {
         const size_t o = column_offset(src, CLAMP(x0 + (int)i, 0, (int)src->width - 1));

         src_cols[2 * x + i] = o;
         col_lo = MIN2(col_lo, o);
         col_hi = MAX2(col_hi, o);
      }
      dst_cols[x] = column_offset(dst, m->dst_rect.offset.x + x);
   }
   for (unsigned y = 0; y < dh; y++) {
      float v = (y + 0.5f) * sh / dh;

      if (m->flip_y)
         v = sh - v;
      v += m->src_rect.offset.y - 0.5f;

      const int y0 = floorf(v);

      for (unsigned j = 0; j < 2; j++) {
         const size_t o = row_offset(src, CLAMP(y0 + (int)j, 0, (int)src->height - 1));

         row_lo = MIN2(row_lo, o);
         row_hi = MAX2(row_hi, o);
      }
   }

   /* the bytes the reads span (row and column offsets add: disjoint bits when twiddled) */
   const size_t lo = row_lo + col_lo, span = row_hi + col_hi + sbpp - lo;

   copy = malloc(span);
   if (!copy)
      goto fallback;
   memcpy(copy, src->base + lo, span);

   /* a linear destination row in one piece */
   const bool dst_contiguous = !dst->twiddled && dw > 0 && dst_cols[dw - 1] == dst_cols[0] + (size_t)(dw - 1) * dbpp;

   for (unsigned y = 0; y < dh; y++) {
      float v = (y + 0.5f) * sh / dh;

      if (m->flip_y)
         v = sh - v;
      v += m->src_rect.offset.y - 0.5f;

      const int y0 = floorf(v);
      const float fy = v - y0;
      const size_t rows[2] = { row_offset(src, CLAMP(y0, 0, (int)src->height - 1)) - lo,
                               row_offset(src, CLAMP(y0 + 1, 0, (int)src->height - 1)) - lo };

      memset(sums, 0, sizeof(float) * 4 * dw);
      for (unsigned j = 0; j < 2; j++) {
         for (unsigned i = 0; i < 2; i++) {
            for (unsigned x = 0; x < dw; x++)
               memcpy(gathered + (size_t)x * sbpp, copy + rows[j] + src_cols[2 * x + i], sbpp);
            util_format_unpack_rgba(src->format, texels, gathered, dw);
            for (unsigned x = 0; x < dw; x++) {
               const float fx = fxs[x];
               const float weight = (j ? fy : 1 - fy) * (i ? fx : 1 - fx);

               for (unsigned c = 0; c < 4; c++)
                  sums[4 * x + c] += weight * texels[4 * x + c];
            }
         }
      }
      util_format_pack_rgba(dst->format, packed, sums, dw);

      uint8_t *dst_row = dst->base + row_offset(dst, m->dst_rect.offset.y + y);

      if (dst_contiguous) {
         memcpy(dst_row + dst_cols[0], packed, (size_t)dw * dbpp);
      } else {
         for (unsigned x = 0; x < dw; x++)
            memcpy(dst_row + dst_cols[x], packed + (size_t)x * dbpp, dbpp);
      }
   }
   goto done;

fallback:
   copy_linear_texels(m, src, dst);
done:
   free(copy);
   free(sums);
   free(texels);
   free(packed);
   free(gathered);
   free(fxs);
   free(dst_cols);
   free(src_cols);
}

/* A rectangle in a multisampled surface's texels (sx x sy per pixel) */
static VkRect2D
ms_rect(const VkRect2D *r, const struct surface *s)
{
   return (VkRect2D){ { r->offset.x * s->sx, r->offset.y * s->sy },
                      { r->extent.width * s->sx, r->extent.height * s->sy } };
}

/*
 * The average of four RGBA8/BGRA8 unorm samples (or RGBX8/BGRX8) as resolve() computes it, a
 * byte at a time: resolve() unpacks with ubyte_to_float(), sums the samples in double, divides
 * by 4 and packs with float_to_ubyte(). The integer (a + b + c + d + 2) >> 2 differs from that
 * in the last bit for some channels (where the mean lands near a half), so the same operations
 * are kept: q[] is the unpacked byte (from the format's own unpack), a double sum (exact for
 * four floats, so in any order) / 4, and float_to_ubyte() inline. Its multiply-add
 * (f * 255/256 + 32768) rounds differently fused or not, as the compiler chose for the format
 * table (clang fuses it on aarch64), so unorm8_check() compares both with util_format on a set
 * of samples once per format and uses the one that matches, or none.
 */
union g9p_fi {
   float f;
   uint32_t i;
};

static ALWAYS_INLINE uint8_t
unorm8_pack(float f, bool fused)
{
   if (!(f > 0.0f))
      return 0;
   if (f >= 1.0f)
      return 255;

   union g9p_fi t;

   if (fused) {
      t.f = fmaf(f, 255.0f / 256.0f, 32768.0f);
   } else {
      const float scaled = f * (255.0f / 256.0f);

      t.f = scaled + 32768.0f;
   }
   return (uint8_t)t.i;
}

/* A pixel's four samples (16 bytes, sample after sample) into one; X formats write 0 in byte 3 */
static ALWAYS_INLINE void
unorm8_resolve(const uint8_t *samples, uint8_t *out, const float *q, bool x, bool fused)
{
   for (unsigned c = 0; c < 4; c++) {
      double sum = 0;

      for (unsigned s = 0; s < 4; s++)
         sum += q[samples[4 * s + c]];
      out[c] = unorm8_pack((float)(sum / 4), fused);
   }
   if (x)
      out[3] = 0;
}

enum unorm8_mode {
   UNORM8_UNKNOWN,
   UNORM8_FUSED,
   UNORM8_SPLIT,
   UNORM8_NONE,
};

/* unorm8_resolve() against resolve()'s arithmetic through util_format, on pseudo-random samples */
static enum unorm8_mode
unorm8_check(enum pipe_format format, const float *q, bool x)
{
   enum { N = 1024 };
   uint8_t *samples = malloc(16 * N + 3 * 4 * N);
   float *texels = malloc(sizeof(float) * 4 * 5 * N);
   enum unorm8_mode mode = UNORM8_NONE;

   if (samples && texels) {
      uint8_t *want = samples + 16 * N, *fused = want + 4 * N, *split = fused + 4 * N;
      float *sums = texels + 16 * N;
      uint32_t r = 0x12345678;

      for (unsigned i = 0; i < 16 * N; i++) {
         r = r * 1664525u + 1013904223u;
         samples[i] = r >> 24;
      }
      util_format_unpack_rgba(format, texels, samples, 4 * N);
      for (unsigned p = 0; p < N; p++) {
         for (unsigned c = 0; c < 4; c++) {
            double sum = 0;

            for (unsigned s = 0; s < 4; s++)
               sum += texels[16 * p + 4 * s + c];
            sums[4 * p + c] = sum / 4;
         }
         unorm8_resolve(samples + 16 * p, fused + 4 * p, q, x, true);
         unorm8_resolve(samples + 16 * p, split + 4 * p, q, x, false);
      }
      util_format_pack_rgba(format, want, sums, N);
      if (!memcmp(want, fused, 4 * N))
         mode = UNORM8_FUSED;
      else if (!memcmp(want, split, 4 * N))
         mode = UNORM8_SPLIT;
   }
   free(texels);
   free(samples);
   return mode;
}

/*
 * The mode of a resolve from format into dst_format, UNORM8_NONE unless they are the same
 * 8-bit unorm RGBA/BGRA/RGBX/BGRX format whose float arithmetic unorm8_resolve() reproduces;
 * q[] gets the unpacked bytes.
 */
static enum unorm8_mode
unorm8_mode(enum pipe_format format, enum pipe_format dst_format, float *q, bool *x)
{
   static int modes[4];
   unsigned i;

   if (format != dst_format)
      return UNORM8_NONE;
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      i = 0;
      break;
   case PIPE_FORMAT_B8G8R8A8_UNORM:
      i = 1;
      break;
   case PIPE_FORMAT_R8G8B8X8_UNORM:
      i = 2;
      break;
   case PIPE_FORMAT_B8G8R8X8_UNORM:
      i = 3;
      break;
   default:
      return UNORM8_NONE;
   }
   *x = i >= 2;
   for (unsigned b = 0; b < 256; b++) {
      const uint8_t texel[4] = { b, b, b, b };
      float rgba[4];

      util_format_unpack_rgba(format, rgba, texel, 1);
      q[b] = rgba[0];
   }

   int mode = p_atomic_read(&modes[i]);

   if (mode == UNORM8_UNKNOWN) {
      mode = unorm8_check(format, q, *x);
      p_atomic_set(&modes[i], mode);
   }
   return mode;
}

/*
 * resolve() of a twiddled four-sample surface, unscaled, a block at a time
 * (other sample counts take resolve()'s loop).
 * A pixel's samples are four consecutive texels there: x and y bit 0 are the
 * index's lowest bits (y first), so sample s, at (2x + (s >> 1), 2y + (s & 1)),
 * is the pixel's first texel + s. Blocks of pixels within the source's
 * contiguous squares are copied out of the mapping in one piece; the samples
 * of a row of pixels are unpacked, averaged and packed together, with
 * resolve()'s arithmetic unchanged (the same functions, the same order of
 * operations, a double sum), so the results are the same bits. False when the
 * mapping is not one this handles.
 */
static bool
resolve_blocks(const struct pvr_rect_mapping *m, const struct surface *src,
               const struct surface *dst, bool first)
{
   const unsigned w = m->dst_rect.extent.width, h = m->dst_rect.extent.height;
   const unsigned sbpp = src->bpp, dbpp = dst->bpp, pixel = 4 * sbpp;
   const unsigned sx0 = m->src_rect.offset.x, sy0 = m->src_rect.offset.y;
   const unsigned side = twiddled_block_side(src, sbpp), pside = side / 2;

   if (!src->twiddled || src->samples != 4 || src->sx != 2 || src->sy != 2 ||
       w != m->src_rect.extent.width || h != m->src_rect.extent.height ||
       column_offset(src, 1) != 2 * sbpp || row_offset(src, 1) != sbpp || dbpp > pixel ||
       side < 2)
      return false;
   if (!w || !h)
      return true;

   size_t *tables = malloc(sizeof(size_t) * 2 * (w + h));
   /* source span, its rows' samples, the destination block, its scatter */
   const size_t gather_bytes = (size_t)pside * pixel, out_bytes = (size_t)pside * pside * dbpp;
   uint8_t *bytes = malloc(2 * G9P_BLOCK_BYTES + gather_bytes + out_bytes);
   /* the samples' channels, the pixels' sums */
   float *texels = malloc(sizeof(float) * 4 * 5 * pside);

   if (!tables || !bytes || !texels) {
      free(texels);
      free(bytes);
      free(tables);
      return false;
   }

   size_t *scols = tables, *dcols = tables + w, *srows = tables + 2 * w, *drows = srows + h;
   uint8_t *scratch = bytes, *wscratch = bytes + G9P_BLOCK_BYTES;
   uint8_t *gather = wscratch + G9P_BLOCK_BYTES, *out = gather + gather_bytes;
   float *sums = texels + 16 * pside;

   float q[256];
   bool xpad = false;
   const enum unorm8_mode unorm8 =
      first ? UNORM8_NONE : unorm8_mode(src->format, dst->format, q, &xpad);

   column_offsets(src, 2 * sx0, 2, w, scols);
   row_offsets(src, 2 * sy0, 2, h, srows);
   column_offsets(dst, m->dst_rect.offset.x, 1, w, dcols);
   row_offsets(dst, m->dst_rect.offset.y, 1, h, drows);

   for (unsigned y0 = 0, y1; y0 < h; y0 = y1) {
      y1 = block_end(sy0, y0, pside, h);
      for (unsigned x0 = 0, x1; x0 < w; x0 = x1) {
         x1 = block_end(sx0, x0, pside, w);

         const unsigned n = x1 - x0;
         const size_t lo = srows[y0] + scols[x0];
         const size_t span = srows[y1 - 1] + scols[x1 - 1] + pixel - lo;
         uint8_t *o = out;

         assert(span <= G9P_BLOCK_BYTES);
         memcpy(scratch, src->base + lo, span);
         for (unsigned y = y0; y < y1; y++, o += (size_t)n * dbpp) {
            const size_t row = srows[y] - lo;

            if (first) {
               /* sample 0 */
               for (unsigned x = x0; x < x1; x++)
                  copy_texel(o + (size_t)(x - x0) * dbpp, scratch + (row + scols[x]), dbpp);
               continue;
            }
            if (unorm8 == UNORM8_FUSED) {
               for (unsigned x = x0; x < x1; x++)
                  unorm8_resolve(scratch + (row + scols[x]), o + (size_t)(x - x0) * 4, q, xpad, true);
               continue;
            }
            if (unorm8 == UNORM8_SPLIT) {
               for (unsigned x = x0; x < x1; x++)
                  unorm8_resolve(scratch + (row + scols[x]), o + (size_t)(x - x0) * 4, q, xpad, false);
               continue;
            }
            for (unsigned x = x0; x < x1; x++)
               memcpy(gather + (size_t)(x - x0) * pixel, scratch + (row + scols[x]), pixel);
            util_format_unpack_rgba(src->format, texels, gather, 4 * n);
            for (unsigned x = 0; x < n; x++) {
               for (unsigned c = 0; c < 4; c++) {
                  double sum = 0;

                  for (unsigned s = 0; s < 4; s++)
                     sum += texels[16 * x + 4 * s + c];
                  sums[4 * x + c] = sum / 4;
               }
            }
            util_format_pack_rgba(dst->format, o, sums, n);
         }
         write_block(dst, drows, dcols, x0, x1, y0, y1, dbpp, wscratch, out);
      }
   }
   free(texels);
   free(bytes);
   free(tables);
   return true;
}

/*
 * Several samples into one: the average, or sample 0 for integers and depth/stencil. Nearest
 * for a scaled mapping, as a resolve has none in Vulkan.
 */
static void
resolve(const struct pvr_rect_mapping *m, const struct surface *src, const struct surface *dst)
{
   const bool first = util_format_is_pure_integer(src->format) || util_format_is_depth_or_stencil(src->format);

   if (resolve_blocks(m, src, dst, first))
      return;

   for (unsigned y = 0; y < m->dst_rect.extent.height; y++) {
      const unsigned sy = m->src_rect.offset.y + y * m->src_rect.extent.height / m->dst_rect.extent.height;
      uint8_t *row = dst->base + row_offset(dst, m->dst_rect.offset.y + y);

      for (unsigned x = 0; x < m->dst_rect.extent.width; x++) {
         const unsigned sx = m->src_rect.offset.x + x * m->src_rect.extent.width / m->dst_rect.extent.width;
         uint8_t *d = row + column_offset(dst, m->dst_rect.offset.x + x);

         if (first) {
            memcpy(d, src->base + row_offset(src, src->sy * sy) + column_offset(src, src->sx * sx),
                   dst->bpp);
            continue;
         }

         /* in double, divided once: eight float sums of a value / 8 lost its last bit */
         double sum[4] = { 0 };
         float mean[4];

         for (unsigned s = 0; s < src->samples; s++) {
            float texel[4];
            unsigned dx, dy;

            ms_sample_xy(src, s, &dx, &dy);
            util_format_unpack_rgba(src->format, texel,
                                    src->base + row_offset(src, src->sy * sy + dy) +
                                       column_offset(src, src->sx * sx + dx),
                                    1);
            for (unsigned c = 0; c < 4; c++)
               sum[c] += texel[c];
         }
         for (unsigned c = 0; c < 4; c++)
            mean[c] = sum[c] / src->samples;
         util_format_pack_rgba(dst->format, d, mean, 1);
      }
   }
}

/* A mapping between surfaces whichever their sample counts */
static void
copy_samples(const struct pvr_rect_mapping *m, const struct surface *src, const struct surface *dst)
{
   if (src->samples > 1 && dst->samples == 1) {
      resolve(m, src, dst);
   } else if (src->samples == dst->samples && src->samples > 1) {
      struct pvr_rect_mapping scaled = *m;

      scaled.src_rect = ms_rect(&m->src_rect, src);
      scaled.dst_rect = ms_rect(&m->dst_rect, dst);
      copy(&scaled, src, dst);
   } else if (dst->samples > 1) {
      /* one sample into all of them */
      struct pvr_rect_mapping scaled = *m;

      scaled.dst_rect = ms_rect(&m->dst_rect, dst);
      copy(&scaled, src, dst);
   } else {
      copy(m, src, dst);
   }
}

static void
run(struct pvr_device *device, const struct pvr_transfer_cmd *cmd)
{
   struct surface dst;

   if (!surface_init(device, &cmd->dst, &dst))
      return;
   if (cmd->flags & PVR_TRANSFER_CMD_FLAGS_FILL) {
      fill(cmd, &dst);
      return;
   }
   for (unsigned i = 0; i < cmd->source_count; i++) {
      const struct pvr_transfer_cmd_source *source = &cmd->sources[i];
      struct surface src;

      if (!surface_init(device, &source->surface, &src))
         continue;
      if (cmd->flags & PVR_TRANSFER_CMD_FLAGS_DSMERGE) {
         for (unsigned k = 0; k < source->mapping_count; k++)
            copy_ds_aspect(&source->mappings[k], &src, &dst,
                           cmd->flags & PVR_TRANSFER_CMD_FLAGS_PICKD);
         continue;
      }
      /* Both aspects of D32F_S8: each plane by itself */
      if (src.format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT &&
          dst.format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT && source->mapping_count) {
         for (unsigned k = 0; k < source->mapping_count; k++) {
            for (unsigned depth = 0; depth < 2; depth++) {
               struct surface sp = ds_plane(&src, depth), dp = ds_plane(&dst, depth);

               sp.format = dp.format = depth ? PIPE_FORMAT_Z32_FLOAT : PIPE_FORMAT_S8_UINT;
               copy_samples(&source->mappings[k], &sp, &dp);
            }
         }
         continue;
      }
      if (!source->mapping_count) {
         /* the whole destination scissor, 1:1 */
         const struct pvr_rect_mapping m = { .src_rect = cmd->scissor,
                                             .dst_rect = cmd->scissor };

         copy_samples(&m, &src, &dst);
      }
      for (unsigned k = 0; k < source->mapping_count; k++) {
         const struct pvr_rect_mapping *m = &source->mappings[k];

         if (source->filter == PVR_FILTER_LINEAR && !util_format_is_pure_integer(src.format) &&
             (m->src_rect.extent.width != m->dst_rect.extent.width ||
              m->src_rect.extent.height != m->dst_rect.extent.height))
            copy_linear(m, &src, &dst);
         else
            copy_samples(m, &src, &dst);
      }
   }
}

VkResult
PVR_PER_ARCH(g9p_transfer_submit)(struct pvr_device *device,
                                  struct pvr_sub_cmd_transfer *sub_cmd,
                                  struct vk_sync *wait_sync, struct vk_sync *signal_sync)
{
   VkResult result;
   /* G9P_TIME: how long each CPU transfer waited for the GPU and copied, and how much */
   const bool timing = getenv("G9P_TIME") != NULL;
   const int64_t t0 = timing ? os_time_get_nano() : 0;

   if (wait_sync) {
      result = vk_sync_wait(&device->vk, wait_sync, 0, VK_SYNC_WAIT_COMPLETE, UINT64_MAX);
      if (result != VK_SUCCESS)
         return result;
   }
   const int64_t t1 = timing ? os_time_get_nano() : 0;
   uint64_t texels = 0;
   unsigned n = 0;

   list_for_each_entry (struct pvr_transfer_cmd, cmd, sub_cmd->transfer_cmds, link) {
      run(device, cmd);
      if (timing) {
         n++;
         unsigned mapped = 0;

         for (unsigned i = 0; i < cmd->source_count; i++)
            for (unsigned m = 0; m < cmd->sources[i].mapping_count; m++, mapped++)
               texels += (uint64_t)cmd->sources[i].mappings[m].dst_rect.extent.width *
                         cmd->sources[i].mappings[m].dst_rect.extent.height;
         if (!mapped)
            texels += (uint64_t)cmd->scissor.extent.width * cmd->scissor.extent.height;
      }
   }
   if (timing) {
      const struct pvr_transfer_cmd *c0 =
         list_first_entry(sub_cmd->transfer_cmds, struct pvr_transfer_cmd, link);

      fprintf(stderr, "g9p: transfer %u cmds, %" PRIu64 " texels: waited %" PRId64 " us, copied %" PRId64 " us;"
              " dst %s %ux%u layout %d, src %s layout %d stride %u\n",
              n, texels, (t1 - t0) / 1000, (os_time_get_nano() - t1) / 1000,
              vk_Format_to_str(c0->dst.vk_format), c0->dst.width, c0->dst.height, c0->dst.mem_layout,
              c0->source_count ? vk_Format_to_str(c0->sources[0].surface.vk_format) : "-",
              c0->source_count ? c0->sources[0].surface.mem_layout : -1,
              c0->source_count ? c0->sources[0].surface.stride : 0);
   }
   return vk_sync_signal(&device->vk, signal_sync, 0);
}

/* --- VK_EXT_host_image_copy -------------------------------------------- */

/* Layer @layer of the subresource @sub of @image, at its mip level's size */
static bool
host_image_surface(struct pvr_device *device, const struct pvr_image *image,
                   const VkImageSubresourceLayers *sub, uint32_t layer, struct surface *out)
{
   const VkImageSubresource s = { sub->aspectMask, sub->mipLevel, sub->baseArrayLayer + layer };
   VkSubresourceLayout info;

   if (image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
      return false;
   pvr_get_image_subresource_layout(image, &s, &info);
   out->base = PVR_PER_ARCH(g9p_cpu_addr)(device, pvr_image_addr(image).addr + info.offset);
   out->format = vk_format_to_pipe_format(image->vk.format);
   out->bpp = vk_format_get_blocksize(image->vk.format);
   out->stride = info.rowPitch / out->bpp;
   out->width = MAX2(image->vk.extent.width >> sub->mipLevel, 1);
   out->height = MAX2(image->vk.extent.height >> sub->mipLevel, 1);
   out->twiddled = image->memlayout == PVR_MEMLAYOUT_TWIDDLED;
   out->stencil_offset = 0;
   surface_samples(out, image->vk.samples);
   return out->base != NULL;
}

/* Host memory holding @extent texels of @image's format at @row_length/@image_height */
static void
host_memory_surface(const struct pvr_image *image, const void *ptr, uint32_t row_length,
                    uint32_t image_height, const VkExtent3D *extent, struct surface *out)
{
   out->base = (uint8_t *)ptr;
   out->format = vk_format_to_pipe_format(image->vk.format);
   out->bpp = vk_format_get_blocksize(image->vk.format);
   out->stride = row_length ? row_length : extent->width;
   out->width = out->stride;
   out->height = image_height ? image_height : extent->height;
   out->twiddled = false;
   out->stencil_offset = 0;
   surface_samples(out, 1);
}

static VkResult
host_copy(struct pvr_device *device, const struct pvr_image *image, bool to_image,
          VkHostImageCopyFlags flags, const void *ptr, uint32_t row_length,
          uint32_t image_height, const VkImageSubresourceLayers *sub, const VkOffset3D *offset,
          const VkExtent3D *extent)
{
   const uint32_t layers = vk_image_subresource_layer_count(&image->vk, sub);

   for (uint32_t l = 0; l < layers; l++) {
      struct surface img, mem;

      if (!host_image_surface(device, image, sub, l, &img))
         return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);
      if (flags & VK_HOST_IMAGE_COPY_MEMCPY_BIT) {
         /* the subresource as it is laid out, back to back per layer */
         const size_t size = (size_t)img.stride * (img.twiddled ? util_next_power_of_two(img.ph)
                                                                : img.ph) * img.bpp * img.samples;
         uint8_t *host = (uint8_t *)ptr + l * size;

         if (to_image)
            memcpy(img.base, host, size);
         else
            memcpy(host, img.base, size);
         continue;
      }
      /* The memory holds one aspect, packed */
      if (image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         const bool depth = sub->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT;
         const unsigned size = depth ? 4 : 1;

         if (!depth && (image->vk.mip_levels > 1 || image->vk.array_layers > 1))
            continue; /* stencil planes only of single level images */

         const size_t row = (size_t)(row_length ? row_length : extent->width) * size;
         const size_t slice = row * (image_height ? image_height : extent->height);
         const struct surface plane = ds_plane(&img, depth);
         uint8_t *host = (uint8_t *)ptr + l * slice;

         for (uint32_t y = 0; y < extent->height; y++) {
            const size_t ro = row_offset(&plane, offset->y + y);

            for (uint32_t x = 0; x < extent->width; x++) {
               uint8_t *texel = plane.base + ro + column_offset(&plane, offset->x + x);
               uint8_t *m = host + y * row + (size_t)x * size;

               memcpy(to_image ? texel : m, to_image ? m : texel, size);
            }
         }
         continue;
      }
      host_memory_surface(image, ptr, row_length, image_height, extent, &mem);
      mem.base += (size_t)l * mem.stride * mem.height * mem.bpp;

      const VkRect2D at_image = { { offset->x, offset->y }, { extent->width, extent->height } };
      const VkRect2D at_memory = { { 0, 0 }, { extent->width, extent->height } };
      const struct pvr_rect_mapping m = { .src_rect = to_image ? at_memory : at_image,
                                          .dst_rect = to_image ? at_image : at_memory };

      copy_samples(&m, to_image ? &mem : &img, to_image ? &img : &mem);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(CopyMemoryToImage)(VkDevice _device, const VkCopyMemoryToImageInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, info->dstImage);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkMemoryToImageCopy *r = &info->pRegions[i];
      VkResult result = host_copy(device, image, true, info->flags, r->pHostPointer,
                                  r->memoryRowLength, r->memoryImageHeight, &r->imageSubresource,
                                  &r->imageOffset, &r->imageExtent);

      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(CopyImageToMemory)(VkDevice _device, const VkCopyImageToMemoryInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, image, info->srcImage);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageToMemoryCopy *r = &info->pRegions[i];
      VkResult result = host_copy(device, image, false, info->flags, r->pHostPointer,
                                  r->memoryRowLength, r->memoryImageHeight, &r->imageSubresource,
                                  &r->imageOffset, &r->imageExtent);

      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(CopyImageToImage)(VkDevice _device, const VkCopyImageToImageInfo *info)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_image, src_image, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst_image, info->dstImage);

   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];
      const uint32_t layers = vk_image_subresource_layer_count(&src_image->vk, &r->srcSubresource);

      for (uint32_t l = 0; l < layers; l++) {
         struct surface src, dst;

         if (!host_image_surface(device, src_image, &r->srcSubresource, l, &src) ||
             !host_image_surface(device, dst_image, &r->dstSubresource, l, &dst))
            return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

         const struct pvr_rect_mapping m = {
            .src_rect = { { r->srcOffset.x, r->srcOffset.y }, { r->extent.width, r->extent.height } },
            .dst_rect = { { r->dstOffset.x, r->dstOffset.y }, { r->extent.width, r->extent.height } },
         };

         copy_samples(&m, &src, &dst);
      }
   }
   return VK_SUCCESS;
}

/* Layouts change nothing in G9P memory */
VKAPI_ATTR VkResult VKAPI_CALL
PVR_PER_ARCH(TransitionImageLayout)(VkDevice device, uint32_t transitionCount,
                                    const VkHostImageLayoutTransitionInfo *pTransitions)
{
   return VK_SUCCESS;
}

/* --- GPU blits and copies (vk_meta) -------------------------------------- */

/*
 * Image to image blits and same-format copies drawn by the GPU: Mesa's vk_meta draws a
 * rectangle sampling the source into the destination, through this driver's own
 * pipelines. The CPU path above reads the source through an uncached mapping: a
 * 1024x1024 copy (Firefox's WebGL frame, every frame) took 25-75 ms there, and waited
 * for the GPU before it. Depth/stencil, compressed and multisampled images, 3D and
 * array images stay on the CPU path.
 */

static VkResult
g9p_meta_bind_map_buffer(struct vk_command_buffer *cmd, struct vk_meta_device *meta,
                         VkBuffer _buffer, void **map_out)
{
   struct pvr_cmd_buffer *cmd_buffer = container_of(cmd, struct pvr_cmd_buffer, vk);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);
   struct pvr_suballoc_bo *bo;
   void *zeros = calloc(1, buffer->vk.size);
   VkResult result;

   if (!zeros)
      return vk_error(cmd_buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, zeros, buffer->vk.size, &bo);
   free(zeros);
   if (result != VK_SUCCESS)
      return result;
   buffer->dev_addr = bo->dev_addr;
   *map_out = pvr_bo_suballoc_get_map_addr(bo);
   return VK_SUCCESS;
}

VkResult
PVR_PER_ARCH(g9p_meta_init)(struct pvr_device *device)
{
   VkResult result = vk_meta_device_init(&device->vk, &device->meta);

   if (result != VK_SUCCESS)
      return result;
   device->meta.cmd_bind_map_buffer = g9p_meta_bind_map_buffer;
   /* the rectangle vertex shader comes with the topology (vk_meta_create_graphics_pipeline()) */
   device->meta.use_rect_list_pipeline = true;
   device->meta.max_bind_map_buffer_size_B = 64 * 1024;
   device->meta_ready = true;
   return VK_SUCCESS;
}

void
PVR_PER_ARCH(g9p_meta_finish)(struct pvr_device *device)
{
   if (device->meta_ready)
      vk_meta_device_finish(&device->vk, &device->meta);
   device->meta_ready = false;
}

struct g9p_meta_save {
   struct vk_dynamic_graphics_state dyn;
   const struct pvr_graphics_pipeline *pipeline;
   struct pvr_vertex_binding vertex_binding0;
   struct pvr_descriptor_state desc;
   struct pvr_push_constants push[2];
};

static void
g9p_meta_begin(struct pvr_cmd_buffer *cmd_buffer, struct g9p_meta_save *save)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   save->dyn = cmd_buffer->vk.dynamic_graphics_state;
   save->pipeline = state->gfx_pipeline;
   save->vertex_binding0 = state->vertex_bindings[0];
   save->desc = state->gfx_desc_state;
   /*
    * A meta operation pushes its own descriptors (vk_meta's blit: a sampler and
    * the source's images). The command buffer has one push set per bind point,
    * and saving the state above saves only its pointer: pushing into it would
    * replace the application's layout and descriptors, which g9p_meta_end()
    * cannot put back. The application's next draw then read a uniform buffer
    * binding the blit's layout does not have (Firefox on YouTube: a wild
    * address, or a crash). So the meta operation pushes into a set of its own.
    */
   state->gfx_desc_state.push_set = state->g9p_meta_push_set;
   state->g9p_meta_push_set = NULL;
   save->push[0] = state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY];
   save->push[1] = state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT];
}

static void
g9p_meta_end(struct pvr_cmd_buffer *cmd_buffer, const struct g9p_meta_save *save)
{
   struct pvr_cmd_buffer_state *state = &cmd_buffer->state;

   cmd_buffer->vk.dynamic_graphics_state = save->dyn;
   BITSET_SET_RANGE(cmd_buffer->vk.dynamic_graphics_state.dirty, 0, MESA_VK_DYNAMIC_GRAPHICS_STATE_ENUM_MAX - 1);
   state->gfx_pipeline = save->pipeline;
   state->vertex_bindings[0] = save->vertex_binding0;
   /* Keep the meta operation's push set for the next one; a nested one made its own */
   if (!state->g9p_meta_push_set)
      state->g9p_meta_push_set = state->gfx_desc_state.push_set;
   else
      vk_free(&cmd_buffer->vk.pool->alloc, state->gfx_desc_state.push_set);
   state->gfx_desc_state = save->desc;
   state->gfx_desc_state.dirty_sets = ~0u;
   state->gfx_desc_state.push_set_dirty = state->gfx_desc_state.push_set != NULL;
   state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY] = save->push[0];
   state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT] = save->push[1];
   state->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY].dirty = true;
   state->push_consts[PVR_STAGE_ALLOCATION_FRAGMENT].dirty = true;
   state->dirty.gfx_pipeline_binding = true;
   state->dirty.gfx_desc_dirty = true;
   state->dirty.vertex_bindings = true;
   state->dirty.vertex_descriptors = true;
   state->dirty.fragment_descriptors = true;
}

/* A colour image the GPU can sample (src) or draw into (dst), one layer, one sample */
static bool
g9p_meta_image_ok(struct pvr_device *device, const struct pvr_image *image, VkFormat format,
                  bool dst)
{
   VkFormatProperties3 props3 = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
   VkFormatProperties2 props = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &props3 };
   const VkFormatFeatureFlags2 need = dst ? VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT
                                          : VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;

   /*
    * On by default: the hang with Firefox's blits was the kernel's interleaving of two
    * processes' submissions (fixed there); the aquarium went from 34 to 37-40 fps.
    * G9P_NO_GPU_BLIT: the CPU path.
    */
   if (getenv("G9P_NO_GPU_BLIT"))
      return false;
   if (image->vk.image_type != VK_IMAGE_TYPE_2D || image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       image->vk.array_layers != 1 || vk_format_is_depth_or_stencil(format) ||
       vk_format_is_compressed(format) || image->vk.format != format)
      return false;
   if (!(image->vk.usage & (dst ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_SAMPLED_BIT)))
      return false;
   device->pdevice->vk.dispatch_table.GetPhysicalDeviceFormatProperties2(
      vk_physical_device_to_handle(&device->pdevice->vk), format, &props);
   return (image->memlayout == PVR_MEMLAYOUT_LINEAR ? props3.linearTilingFeatures
                                                    : props3.optimalTilingFeatures) & need;
}

bool
PVR_PER_ARCH(g9p_meta_blit)(struct pvr_cmd_buffer *cmd_buffer, const VkBlitImageInfo2 *info)
{
   struct pvr_device *device = cmd_buffer->device;
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);
   struct g9p_meta_save save;

   if (!device->meta_ready || !g9p_meta_image_ok(device, src, src->vk.format, false) ||
       !g9p_meta_image_ok(device, dst, dst->vk.format, true) ||
       (info->filter == VK_FILTER_LINEAR && util_format_is_pure_integer(vk_format_to_pipe_format(src->vk.format))))
      return false;
   /*
    * Destinations under 4x4 stay on the CPU: the GPU's mipmap levels of 2x2, 4x1, 2x4 and
    * smaller came out wrong (the end of tile writing past such a small level, probably),
    * and the CPU does them in microseconds. Scaled linear blits and blits into levels above
    * 0 used to stay there too: their samplers came from the wrong place, their loads read
    * the chain and their render target dataset was level 0's, fixed in the render state,
    * upload_textures() and g9p_job_init().
    */
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageBlit2 *r = &info->pRegions[i];

      if (abs(r->dstOffsets[1].x - r->dstOffsets[0].x) < 4 ||
          abs(r->dstOffsets[1].y - r->dstOffsets[0].y) < 4)
         return false;
   }
   g9p_meta_begin(cmd_buffer, &save);
   vk_meta_blit_image2(&cmd_buffer->vk, &device->meta, info);
   g9p_meta_end(cmd_buffer, &save);
   return true;
}

/*
 * vkCmdClearColorImage drawn by the GPU: a render pass per level whose background is the
 * colour. The CPU filled every texel through the GPU's mapping after waiting for the GPU:
 * an 800x600 swapchain image took 1.1 ms (vkmark's clear scene, 856 fps against 2062 for
 * its cube). Levels under 4x4 stay on the CPU, as for blits.
 */
bool
PVR_PER_ARCH(g9p_meta_clear_color)(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *image,
                                   VkImageLayout layout, const VkClearColorValue *color,
                                   uint32_t range_count, const VkImageSubresourceRange *ranges)
{
   struct pvr_device *device = cmd_buffer->device;
   struct g9p_meta_save save;

   if (!device->meta_ready || !g9p_meta_image_ok(device, image, image->vk.format, true))
      return false;
   for (uint32_t i = 0; i < range_count; i++) {
      const uint32_t levels = vk_image_subresource_level_count(&image->vk, &ranges[i]);
      const uint32_t last = ranges[i].baseMipLevel + levels - 1;

      if (ranges[i].aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
          u_minify(image->vk.extent.width, last) < 4 || u_minify(image->vk.extent.height, last) < 4)
         return false;
   }
   g9p_meta_begin(cmd_buffer, &save);
   vk_meta_clear_color_image(&cmd_buffer->vk, &device->meta, &image->vk, layout, image->vk.format,
                             color, range_count, ranges);
   g9p_meta_end(cmd_buffer, &save);
   return true;
}

bool
PVR_PER_ARCH(g9p_meta_copy)(struct pvr_cmd_buffer *cmd_buffer, const VkCopyImageInfo2 *info)
{
   struct pvr_device *device = cmd_buffer->device;
   VK_FROM_HANDLE(pvr_image, src, info->srcImage);
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);
   VkImageBlit2 regions[16];

   /* a same-format copy is an unscaled blit; nearest keeps the texels as they are */
   /* unorm and float formats only: their texels come through sampling unchanged */
   if (src->vk.format != dst->vk.format || info->regionCount > ARRAY_SIZE(regions) ||
       (!util_format_is_float(vk_format_to_pipe_format(src->vk.format)) &&
        !vk_format_is_unorm(src->vk.format)))
      return false;
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkImageCopy2 *r = &info->pRegions[i];

      regions[i] = (VkImageBlit2){
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = r->srcSubresource,
         .srcOffsets = { r->srcOffset, { r->srcOffset.x + (int32_t)r->extent.width,
                                         r->srcOffset.y + (int32_t)r->extent.height, 1 } },
         .dstSubresource = r->dstSubresource,
         .dstOffsets = { r->dstOffset, { r->dstOffset.x + (int32_t)r->extent.width,
                                         r->dstOffset.y + (int32_t)r->extent.height, 1 } },
      };
   }
   const VkBlitImageInfo2 blit = {
      .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage = info->srcImage,
      .srcImageLayout = info->srcImageLayout,
      .dstImage = info->dstImage,
      .dstImageLayout = info->dstImageLayout,
      .regionCount = info->regionCount,
      .pRegions = regions,
      .filter = VK_FILTER_NEAREST,
   };

   return PVR_PER_ARCH(g9p_meta_blit)(cmd_buffer, &blit);
}

/*
 * MSAA colour resolves drawn by the GPU. G9P has no PBE resolve: every resolve (a render
 * pass's resolve attachments, vkCmdResolveImage) was a CPU transfer after the render,
 * which waited for the GPU and read the four samples of every pixel through the uncached
 * mapping. Chromium's WebGL canvases are 4x MSAA: a 1024x1024 canvas resolved on the CPU
 * every frame held the field and blob demos at 3-6 fps with a core busy.
 *
 * Four samples are stored as a twiddled surface of twice the width and height, pixel
 * (x, y)'s samples its 2x2 block at (2x, 2y): sample s at (2x + (s >> 1), 2y + (s & 1)),
 * the index in Morton order with y in bit 0 (surface_init(), resolve(), g9p_compile.c's
 * txf_ms lowering, iOS msaa4-store). A one-sample image of that size over the same memory
 * (pvr_image_g9p_alias_samples()) is an ordinary texture, and a linear blit of its
 * (2x0, 2y0, 2w, 2h) rectangle into the destination's (x0, y0, w, h) samples each
 * destination pixel at the centre of its 2x2 block, (2x + 1, 2y + 1) in source texels:
 * the bilinear tap weighs the four samples 1/4 each, their average, as resolve() takes.
 * vk_meta's blit computes that centre as gl_FragCoord * 1/W + offset in normalized
 * coordinates, a few 1e-4 texels off at most at 4096 texels, far under the sampler's
 * sub-texel steps.
 *
 * sRGB: the views have the format of the resolve (the render pass's view format, as the
 * CPU path swaps in), so the sampler decodes each sample to linear before it filters
 * (the order Vulkan requires of sRGB filtering) and the render target encodes the
 * average: the average in linear space, as resolve() does through util_format's unpack
 * and pack. Integer formats stay on the CPU (sample 0 there: a nearest tap at a block
 * centre lands on a texel edge, any of the four samples), as do depth/stencil, other
 * sample counts, formats the sampler cannot filter, sizes over the 2D limit at twice the
 * size, and what g9p_meta_blit() leaves on the CPU (destinations under 4x4, arrays).
 * G9P_NO_GPU_BLIT: every resolve on the CPU, as before.
 *
 * The blit records a render into the command buffer after the one that stored the
 * samples: fragment jobs run in order on G9P (CmdPipelineBarrier2() needs no barrier
 * between them either), so the resolve reads what the render stored without a CPU wait.
 */
bool
PVR_PER_ARCH(g9p_meta_resolve)(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *src,
                               VkFormat src_format, VkImageLayout src_layout,
                               struct pvr_image *dst, VkFormat dst_format,
                               VkImageLayout dst_layout, const VkImageResolve2 *region,
                               bool check_only)
{
   struct pvr_device *device = cmd_buffer->device;
   const uint32_t max_dim = device->pdevice->vk.properties.maxImageDimension2D;
   const enum pipe_format pformat = vk_format_to_pipe_format(src_format);
   const VkImageSubresourceLayers *ss = &region->srcSubresource, *ds = &region->dstSubresource;
   VkFormatProperties3 props3 = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
   VkFormatProperties2 props = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &props3 };

   if (!device->meta_ready || getenv("G9P_NO_GPU_BLIT"))
      return false;
   if (src->vk.image_type != VK_IMAGE_TYPE_2D || src->vk.samples != VK_SAMPLE_COUNT_4_BIT ||
       src->vk.mip_levels != 1 || src->memlayout != PVR_MEMLAYOUT_TWIDDLED ||
       src->plane_count != 1 || dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       src_format != dst_format || pformat == PIPE_FORMAT_NONE ||
       util_format_is_pure_integer(pformat) || util_format_is_depth_or_stencil(pformat) ||
       util_format_is_compressed(pformat) || util_format_is_yuv(pformat) ||
       vk_format_get_plane_count(src_format) != 1 ||
       vk_format_get_blocksize(src_format) != vk_format_get_blocksize(src->vk.format))
      return false;
   if (ss->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || ds->aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
       ss->mipLevel != 0 || vk_image_subresource_layer_count(&src->vk, ss) != 1 ||
       vk_image_subresource_layer_count(&dst->vk, ds) != 1 || region->extent.depth > 1 ||
       region->srcOffset.z != 0 || region->dstOffset.z != 0)
      return false;
   /* g9p_meta_blit()'s smallest destination; the CPU does those in microseconds */
   if (region->extent.width < 4 || region->extent.height < 4 ||
       region->srcOffset.x < 0 || region->srcOffset.y < 0 ||
       region->srcOffset.x + region->extent.width > src->vk.extent.width ||
       region->srcOffset.y + region->extent.height > src->vk.extent.height)
      return false;
   if (2 * src->vk.extent.width > max_dim || 2 * src->vk.extent.height > max_dim)
      return false;
   /* one bilinear tap per pixel: the format must filter */
   device->pdevice->vk.dispatch_table.GetPhysicalDeviceFormatProperties2(
      vk_physical_device_to_handle(&device->pdevice->vk), src_format, &props);
   if (!(props3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT))
      return false;

   /* the destination in the resolve's format (a render pass view's), as the CPU path */
   const VkFormat dst_image_format = dst->vk.format;
   bool ok;

   if (vk_format_get_blocksize(dst_format) != vk_format_get_blocksize(dst_image_format))
      return false;
   /* (swapped only when they differ: another thread may be recording with the image) */
   if (dst_format != dst_image_format)
      dst->vk.format = dst_format;
   ok = g9p_meta_image_ok(device, dst, dst_format, true);
   if (dst_format != dst_image_format)
      dst->vk.format = dst_image_format;
   if (!ok || check_only)
      return ok;

   const VkImageCreateInfo alias_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = src_format,
      .extent = { 2 * src->vk.extent.width, 2 * src->vk.extent.height, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage alias_handle;

   /* destroyed with the command buffer's other meta objects, when it is reset or freed */
   if (vk_meta_create_image(&cmd_buffer->vk, &device->meta, &alias_info, &alias_handle) != VK_SUCCESS)
      return false;
   if (!pvr_image_g9p_alias_samples(pvr_image_from_handle(alias_handle), src, ss->baseArrayLayer)) {
      mesa_logw_once("G9P: MSAA resolve alias layout mismatch (%s %ux%u), CPU resolve",
                     vk_Format_to_str(src_format), src->vk.extent.width, src->vk.extent.height);
      return false;
   }

   const VkImageBlit2 blit_region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .srcOffsets = { { 2 * region->srcOffset.x, 2 * region->srcOffset.y, 0 },
                      { 2 * (region->srcOffset.x + (int32_t)region->extent.width),
                        2 * (region->srcOffset.y + (int32_t)region->extent.height), 1 } },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, ds->mipLevel, ds->baseArrayLayer, 1 },
      .dstOffsets = { { region->dstOffset.x, region->dstOffset.y, 0 },
                      { region->dstOffset.x + (int32_t)region->extent.width,
                        region->dstOffset.y + (int32_t)region->extent.height, 1 } },
   };
   const VkBlitImageInfo2 blit = {
      .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage = alias_handle,
      .srcImageLayout = src_layout,
      .dstImage = pvr_image_to_handle(dst),
      .dstImageLayout = dst_layout,
      .regionCount = 1,
      .pRegions = &blit_region,
      .filter = VK_FILTER_LINEAR,
   };

   if (dst_format != dst_image_format)
      dst->vk.format = dst_format;
   ok = PVR_PER_ARCH(g9p_meta_blit)(cmd_buffer, &blit);
   if (dst_format != dst_image_format)
      dst->vk.format = dst_image_format;
   return ok;
}

/*
 * Buffer to image uploads drawn by the GPU: one point per texel, the vertex shader fetching
 * the texel as its attribute and handing it to the fragment shader unchanged (flat, raw
 * bits through a same-size uint view). The CPU path writes the image in place, so it waits
 * for every GPU job before it: Firefox's per-frame data uploads (2048x32 RGBA32UI and the
 * like) waited 23 s of a 45 s aquarium run. vk_meta's own upload reads the buffer in the
 * fragment shader, which G9P cannot do yet.
 */

static VkFormat
g9p_upload_format(unsigned bpp)
{
   return bpp == 4 ? VK_FORMAT_R32_UINT : bpp == 8 ? VK_FORMAT_R32G32_UINT
          : bpp == 16 ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_UNDEFINED;
}

struct g9p_upload_key {
   char name[16];
   uint32_t bpp;
};

struct g9p_upload_push {
   float x_scale, y_scale;
   uint32_t x0, y;
};

static nir_shader *
g9p_upload_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, NULL, "g9p-upload-vs");
   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in, glsl_uvec4_type(), "texel");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   nir_variable *psz = nir_variable_create(b.shader, nir_var_shader_out, glsl_float_type(), "gl_PointSize");
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_uvec4_type(), "texel_out");

   in->data.location = VERT_ATTRIB_GENERIC0;
   pos->data.location = VARYING_SLOT_POS;
   psz->data.location = VARYING_SLOT_PSIZ;
   out->data.location = VARYING_SLOT_VAR0;
   out->data.interpolation = INTERP_MODE_FLAT;

   nir_def *pc = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0), .base = 0, .range = 16);
   nir_def *x = nir_iadd(&b, nir_channel(&b, pc, 2), nir_load_vertex_id(&b));
   nir_def *fx = nir_fadd_imm(&b, nir_fmul(&b, nir_fadd_imm(&b, nir_u2f32(&b, x), 0.5f),
                                           nir_channel(&b, pc, 0)), -1.0f);
   nir_def *fy = nir_fadd_imm(&b, nir_fmul(&b, nir_fadd_imm(&b, nir_u2f32(&b, nir_channel(&b, pc, 3)), 0.5f),
                                           nir_channel(&b, pc, 1)), -1.0f);

   nir_store_var(&b, pos, nir_vec4(&b, fx, fy, nir_imm_float(&b, 0), nir_imm_float(&b, 1)), 0xf);
   nir_store_var(&b, psz, nir_imm_float(&b, 1.0f), 0x1);
   nir_store_var(&b, out, nir_load_var(&b, in), 0xf);
   return b.shader;
}

static nir_shader *
g9p_upload_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, NULL, "g9p-upload-fs");
   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in, glsl_uvec4_type(), "texel_in");
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out, glsl_uvec4_type(), "color");

   in->data.location = VARYING_SLOT_VAR0;
   in->data.interpolation = INTERP_MODE_FLAT;
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_load_var(&b, in), 0xf);
   return b.shader;
}

static VkResult
g9p_upload_pipeline(struct pvr_device *device, unsigned bpp, VkPipelineLayout *layout_out,
                    VkPipeline *pipeline_out)
{
   struct g9p_upload_key key = { .name = "g9p-upload", .bpp = bpp };
   const VkPushConstantRange push = { VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(struct g9p_upload_push) };
   VkResult result = vk_meta_get_pipeline_layout(&device->vk, &device->meta, NULL, &push, &key,
                                                 sizeof(key), layout_out);

   if (result != VK_SUCCESS)
      return result;
   *pipeline_out = vk_meta_lookup_pipeline(&device->meta, &key, sizeof(key));
   if (*pipeline_out)
      return VK_SUCCESS;

   VkPipelineShaderStageNirCreateInfoMESA vs_nir = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA, .nir = g9p_upload_vs() };
   VkPipelineShaderStageNirCreateInfoMESA fs_nir = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA, .nir = g9p_upload_fs() };
   const VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &vs_nir,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &fs_nir,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .pName = "main" },
   };
   const VkVertexInputBindingDescription vb = { 0, bpp, VK_VERTEX_INPUT_RATE_VERTEX };
   const VkVertexInputAttributeDescription va = { 0, 0, g9p_upload_format(bpp), 0 };
   const VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
      .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &va,
   };
   const VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
   };
   const VkPipelineViewportStateCreateInfo vp = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .scissorCount = 1,
   };
   const VkDynamicState dyn_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
   const VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = ARRAY_SIZE(dyn_states), .pDynamicStates = dyn_states,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp,
      .pDynamicState = &dyn, .layout = *layout_out,
   };
   const struct vk_meta_rendering_info render = {
      .samples = 1, .color_attachment_count = 1,
      .color_attachment_formats = { g9p_upload_format(bpp) },
      .color_attachment_write_masks = { 0xf },
   };

   result = vk_meta_create_graphics_pipeline(&device->vk, &device->meta, &info, &render, &key,
                                             sizeof(key), pipeline_out);
   ralloc_free(vs_nir.nir);
   ralloc_free(fs_nir.nir);
   return result;
}

bool
PVR_PER_ARCH(g9p_meta_upload)(struct pvr_cmd_buffer *cmd_buffer, const VkCopyBufferToImageInfo2 *info)
{
   struct pvr_device *device = cmd_buffer->device;
   VK_FROM_HANDLE(pvr_image, dst, info->dstImage);
   const struct vk_device_dispatch_table *disp = &device->vk.dispatch_table;
   VkCommandBuffer cmd = pvr_cmd_buffer_to_handle(cmd_buffer);
   const unsigned bpp = vk_format_get_blocksize(dst->vk.format);
   VkPipelineLayout layout;
   VkPipeline pipeline;
   struct g9p_meta_save save;

   /*
    * Formats of 32-bit channels only: their texels go through the uint view unchanged.
    * Packed and narrower ones (RGBA4, RGB5A1, RGBA8 snorm) failed dEQP basic_teximage2d.
    */
   const struct util_format_description *desc =
      util_format_description(vk_format_to_pipe_format(dst->vk.format));

   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN || desc->channel[0].size != 32 ||
       (desc->nr_channels > 1 && desc->channel[desc->nr_channels - 1].size != 32))
      return false;
   if (!device->meta_ready || !getenv("G9P_GPU_UPLOAD") || !g9p_upload_format(bpp) ||
       dst->vk.image_type != VK_IMAGE_TYPE_2D || dst->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       vk_format_is_depth_or_stencil(dst->vk.format) || vk_format_is_compressed(dst->vk.format) ||
       !(dst->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
      return false;
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkBufferImageCopy2 *r = &info->pRegions[i];

      /* mip levels above 0: dEQP basic_teximage2d rgb32* wrong there (as the blits) */
      if (r->imageSubresource.mipLevel ||
          vk_image_subresource_layer_count(&dst->vk, &r->imageSubresource) != 1 ||
          r->imageSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || r->imageExtent.depth != 1 ||
          (r->bufferOffset % bpp))
         return false;
   }
   if (g9p_upload_pipeline(device, bpp, &layout, &pipeline) != VK_SUCCESS)
      return false;
   if (getenv("G9P_UPLOAD_LOG"))
      fprintf(stderr, "g9p: GPU upload into %s, %u regions, first %ux%u row %u offset %" PRIu64 "\n",
              vk_Format_to_str(dst->vk.format), info->regionCount, info->pRegions[0].imageExtent.width,
              info->pRegions[0].imageExtent.height, info->pRegions[0].bufferRowLength,
              (uint64_t)info->pRegions[0].bufferOffset);

   g9p_meta_begin(cmd_buffer, &save);
   for (uint32_t i = 0; i < info->regionCount; i++) {
      const VkBufferImageCopy2 *r = &info->pRegions[i];
      const uint32_t mip = r->imageSubresource.mipLevel;
      const uint32_t w = u_minify(dst->vk.extent.width, mip), h = u_minify(dst->vk.extent.height, mip);
      const uint32_t row = r->bufferRowLength ? r->bufferRowLength : r->imageExtent.width;
      const VkImageViewUsageCreateInfo view_usage = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      };
      const VkImageViewCreateInfo view_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .pNext = &view_usage,
         .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
         .image = info->dstImage,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = g9p_upload_format(bpp),
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, r->imageSubresource.baseArrayLayer, 1 },
      };
      VkImageView view;

      if (vk_meta_create_image_view(&cmd_buffer->vk, &device->meta, &view_info, &view) != VK_SUCCESS)
         break;

      const VkRenderingAttachmentInfo att = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .imageView = view,
         .imageLayout = info->dstImageLayout,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      };
      const VkRect2D area = { { r->imageOffset.x, r->imageOffset.y },
                              { r->imageExtent.width, r->imageExtent.height } };
      const VkRenderingInfo rendering = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = area, .layerCount = 1,
         .colorAttachmentCount = 1, .pColorAttachments = &att,
      };
      const VkViewport viewport = { 0, 0, (float)w, (float)h, 0, 1 };

      disp->CmdBeginRendering(cmd, &rendering);
      disp->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
      disp->CmdSetViewport(cmd, 0, 1, &viewport);
      disp->CmdSetScissor(cmd, 0, 1, &area);
      for (uint32_t y = 0; y < r->imageExtent.height; y++) {
         const struct g9p_upload_push pc = { 2.0f / w, 2.0f / h, (uint32_t)r->imageOffset.x,
                                             (uint32_t)r->imageOffset.y + y };
         const VkDeviceSize offset = r->bufferOffset + (VkDeviceSize)y * row * bpp;

         disp->CmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
         disp->CmdBindVertexBuffers(cmd, 0, 1, &info->srcBuffer, &offset);
         disp->CmdDraw(cmd, r->imageExtent.width, 1, 0, 0);
      }
      disp->CmdEndRendering(cmd);
   }
   g9p_meta_end(cmd_buffer, &save);
   return true;
}
