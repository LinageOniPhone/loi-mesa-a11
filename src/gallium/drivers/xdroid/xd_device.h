/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * The A11's kernel interface: powervr's UAPI with x-droid's Apple jobs
 * (x-droid's docs/GPU-DRIVER.md, K2c and K4a). One GPU VM per device;
 * buffer objects mapped into it at addresses from the A11's heaps.
 */

#ifndef XD_DEVICE_H
#define XD_DEVICE_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "util/vma.h"

/* the heaps the kernel reports for the A11 (drivers/gpu/drm/imagination/pvr_apple.h) */
enum xd_heap {
   XD_HEAP_GENERAL,  /* buffers, streams */
   XD_HEAP_USC,      /* shader code: within 4 GiB of XD_USC_BASE */
   XD_HEAP_STATE,    /* uniform data for state programs' indirect loads */
   XD_HEAP_COUNT,
};

#define XD_USC_BASE    0x1100000000ull  /* shader addresses are 32-bit offsets from it */
#define XD_STATE_BASE  0x1700000000ull  /* indirect uniform loads: word offsets from it */
#define XD_PAGE        0x4000ull        /* GPU page */

/*
 * x-droid's Apple compute job (version 1), the command stream of a compute
 * job: pvr_apple.h's struct pvr_apple_compute.
 */
#define XD_APPLE_COMPUTE_MAGIC 0x31434458 /* "XDC1" */

struct xd_apple_compute {
   uint32_t magic;
   uint32_t vm_context_handle;
   uint64_t stream_va;
   uint32_t flags;
   uint32_t _reserved0;
   uint64_t _reserved1;
};

/*
 * x-droid's Apple render job (version 1), the command stream of a geometry
 * job: pvr_apple.h's struct pvr_apple_render. The kernel runs its tiler and
 * 3D commands around the client's VDM stream: the target is cleared to
 * clear_rgba first, then the stream's draws, then stored.
 */
#define XD_APPLE_RENDER_MAGIC 0x31524458 /* "XDR1" */
#define XD_RENDER_MAX_W       4096 /* the kernel's render targets (patch 0044): */
#define XD_RENDER_MAX_H       4096 /* GL's 4096-pixel textures and renderbuffers */

struct xd_apple_render {
   uint32_t magic;
   uint32_t vm_context_handle;
   uint64_t stream_va;
   uint64_t target_va;
   uint32_t width, height;
   uint32_t stride_px;     /* a multiple of 4 */
   uint32_t format;        /* 0: x2r10g10b10, 1: BGRA8 */
   uint32_t clear_rgba[4]; /* IEEE single bits */
   uint32_t flags;         /* XD_RENDER_* */
   uint32_t _reserved;
   /* x-droid kernel patch 0036: sent only with the depth flags */
   uint64_t depth_va;      /* 32-bit float depth, 32x32 tiles */
   uint32_t depth_clear;   /* IEEE single bits (XD_RENDER_DEPTH_16: 0-0xffff) */
   uint32_t stencil_clear; /* 0-255 (patch 0037) */
   /* x-droid kernel patch 0041: sent only with these flags (96 bytes) */
   uint64_t scissor_va;    /* XD_RENDER_SCISSOR: the scissor table */
   uint64_t dbias_va;      /* XD_RENDER_DEPTH_BIAS: the depth-bias table */
   /* x-droid kernel patch 0056: sent only with this flag (104 bytes) */
   uint64_t oclqry_va;     /* XD_RENDER_OCCLUSION: the occlusion query results */
   /* x-droid kernel patch 0057 (DRM patch level 2): sent only with
    * XD_RENDER_CLIENT_PROGRAMS or XD_RENDER_STENCIL_SEPARATE (152 bytes) */
   uint64_t bg_prog[2];    /* 0x15368/0x15370: the background program's resource
                            * counts, its state program's USC offset | 1 << 2 */
   uint32_t eot_prog[2];   /* 0x15378/0x15380: the end-of-tile program's, likewise */
   uint32_t samples;       /* 1, 2 or 4 */
   uint32_t pixel_bytes;   /* the tile pixel: 8..64, a multiple of 8 */
   uint32_t tile_h;        /* 32, or 16 (the tile buffer at most 32 KiB) */
   uint32_t _reserved2;    /* 0 */
   uint64_t stencil_va;    /* XD_RENDER_STENCIL_SEPARATE: the stencil plane */
};

/* the depth buffer: tiles load their depth from it (else depth_clear) and
 * store it back */
#define XD_RENDER_DEPTH_LOAD  (1u << 1)
#define XD_RENDER_DEPTH_STORE (1u << 2)
/* the stencil plane after the depth plane (x-droid kernel patch 0037) */
#define XD_RENDER_STENCIL_LOAD  (1u << 3)
#define XD_RENDER_STENCIL_STORE (1u << 4)
/* the depth buffer holds 16-bit unorm depth, no stencil plane (x-droid
 * kernel patch 0038): the same tiles at 2 KiB, XD_DEPTH16_SIZE */
#define XD_RENDER_DEPTH_16 (1u << 5)
/* the target is a twiddled texture level, stride_px 0 (x-droid kernel
 * patch 0039); format 2: RGBA8 */
#define XD_RENDER_TWIDDLED (1u << 6)
/* the draws' scissor rectangles (Rogue's IPF scissor words: xmin << 16 |
 * xmax, ymin << 16 | ymax, maxima exclusive; a draw's ISPDBSC word picks
 * one) and depth biases, in tables of XD_RENDER_TABLE_SIZE bytes (x-droid
 * kernel patch 0041) */
#define XD_RENDER_SCISSOR    (1u << 7)
#define XD_RENDER_DEPTH_BIAS (1u << 8)
#define XD_RENDER_TABLE_SIZE 8192
/* the occlusion query results (x-droid kernel patch 0056: ISP_OCLQRY_BASE):
 * a draw whose ISPCTL has vistest (bit 15) adds its passing samples to the
 * 32-bit slot visreg (bits 0-13), or sets it with visbool (bit 14) */
#define XD_RENDER_OCCLUSION (1u << 9)
#define XD_OCCLUSION_SIZE   65536
#define XD_OCCLUSION_SLOTS  (XD_OCCLUSION_SIZE / 4)
/*
 * The client's own tile programs (x-droid kernel patch 0057, xd_rt.c):
 * bg_prog and eot_prog are the background and end-of-tile program
 * registers, whose programs clear or load and store every colour
 * attachment (several targets, any format, a resolve); target_va, width,
 * height, stride_px and format still name a target the kernel checks.
 * The kernel then refuses XD_RENDER_LOAD (the background program loads),
 * and takes samples, pixel_bytes and tile_h for the tile buffer (32 x
 * tile_h x samples x pixel_bytes at most 32 KiB). With samples > 1 the
 * depth and stencil planes hold every sample (samples times larger).
 */
#define XD_RENDER_CLIENT_PROGRAMS (1u << 10)
#define XD_RENDER_MAX_TILE_BYTES  32768
#define XD_RENDER_MAX_MTILE_UTILES 1024 /* tiles per macrotile x (32 / tile_h) */
/* the stencil plane at stencil_va (256-byte aligned; with a stencil load or
 * store), depth_va then the depth plane alone (patch 0057) */
#define XD_RENDER_STENCIL_SEPARATE (1u << 11)
/*
 * A depth tile's place among the 32x32 tiles: the texture twiddle over the
 * tile grid (tx by ty tiles; Asahi's "twiddled" layout): Morton order, the
 * y bit first, while both sides' powers of two have bits, then the longer
 * side's remaining bits. For the panel's portrait sizes and for squares it
 * is the plain Morton index (measured at 1125x2436); wide targets differ
 * (x-droid kernel patch 0044's pvr_apple_zs_tile, the same).
 */
static inline uint64_t
xd_zs_tile(unsigned x, unsigned y, unsigned tx, unsigned ty)
{
   unsigned lx = 0, ly = 0, m;
   uint64_t r = 0;

   while ((1u << lx) < tx)
      lx++;
   while ((1u << ly) < ty)
      ly++;
   m = lx < ly ? lx : ly;
   for (unsigned b = 0; b < m; b++)
      r |= (uint64_t)((y >> b) & 1) << (2 * b) | (uint64_t)((x >> b) & 1) << (2 * b + 1);
   return r | (uint64_t)((lx > ly ? x : y) >> m) << (2 * m);
}

/* its size: 32x32 tiles of 4 KiB in that order (as the render job stores
 * them), up to the last tile's place */
static inline uint64_t
XD_DEPTH_SIZE(unsigned w, unsigned h)
{
   unsigned tx = (w + 31) / 32, ty = (h + 31) / 32;

   return (xd_zs_tile(tx - 1, ty - 1, tx, ty) + 1) * 4096;
}

static inline uint64_t
XD_DEPTH16_SIZE(unsigned w, unsigned h)
{
   return XD_DEPTH_SIZE(w, h) / 2;
}

/* the stencil plane: after the depth plane at the next 16 KiB, a byte per
 * pixel (the depth tiles at 1 KiB) */
static inline uint64_t
XD_STENCIL_OFFSET(unsigned w, unsigned h)
{
   return (XD_DEPTH_SIZE(w, h) + 16383) & ~16383ull;
}

static inline uint64_t
XD_STENCIL_SIZE(unsigned w, unsigned h)
{
   return XD_DEPTH_SIZE(w, h) / 4;
}

/* tiles start as the target's pixels instead of the clear colour (BGRA8;
 * x-droid kernel patch 0035) */
#define XD_RENDER_LOAD (1u << 0)

/* renders queued at most (xd_submit_render waits for the oldest) */
#define XD_MAX_QUEUED 16

struct xd_device {
   int fd;
   uint32_t vm;
   simple_mtx_t lock; /* the VA heaps */
   struct util_vma_heap heap[XD_HEAP_COUNT];
   uint64_t heap_base[XD_HEAP_COUNT], heap_size[XD_HEAP_COUNT];
   bool fresh_va; /* XD_DEBUG=fresh-va: never reuse a GPU address (cache experiments) */
   /*
    * Queued jobs (x-droid kernel K2c-4): renders go to a render context,
    * which the kernel's scheduler runs while the submitting thread goes
    * on; job n signals point n of the timeline syncobj. rctx 0: every job
    * runs in its ioctl, as before (an older kernel, or XD_DEBUG=sync).
    */
   uint32_t rctx, timeline;
   bool occlusion; /* the kernel takes occlusion query buffers (patch level 1, patch 0056) */
   bool client_programs; /* ... the client's tile programs, several targets, MSAA,
                          * separate stencil (patch level 2, patch 0057) */
   simple_mtx_t sync_lock;        /* submitted, done, zombies */
   uint64_t submitted, done;      /* the last point queued, the last known reached */
   struct util_dynarray zombies;  /* struct xd_zombie: buffers freed while jobs used them */
   /* idle buffers kept for reuse (struct xd_bo_cached, oldest first; under
    * lock): creating a buffer object maps, faults in and zeroes fresh
    * pages, which took half a frame's CPU time with a stream and USC
    * buffer per render pass */
   struct util_dynarray bo_cache;
   uint64_t bo_cache_bytes;
};

struct xd_bo {
   uint32_t handle;
   enum xd_heap heap;
   uint64_t size; /* a multiple of XD_PAGE */
   uint64_t va;   /* GPU address in the device's VM */
   void *map;     /* CPU mapping (coherent) */
   /* a depth buffer mapped page by page (xd_bo_create_zs): its GPU span
    * and the addresses of the pages mapped in it */
   uint64_t va_size;
   uint64_t *pages;
   unsigned npages;
   /* the CPU view of such a buffer: the mapped pages one after another;
    * span[p] = 1 + its page holding span page p (0: not mapped) */
   uint32_t *span;
   unsigned nspan;
   uint64_t busy;  /* the last queued job that uses it (0: none) */
   bool cacheable; /* back into the device's cache when freed (not zeroed when reused) */
};

/* the CPU address of byte `off` of a buffer's GPU span (NULL: a page not
 * mapped) */
static inline uint8_t *
xd_bo_span_ptr(const struct xd_bo *bo, uint64_t off)
{
   if (!bo->span)
      return off < bo->size ? (uint8_t *)bo->map + off : NULL;
   const uint64_t p = off / XD_PAGE;
   if (p >= bo->nspan || !bo->span[p])
      return NULL;
   return (uint8_t *)bo->map + (uint64_t)(bo->span[p] - 1) * XD_PAGE + off % XD_PAGE;
}

/*
 * The debugging switches, read once (getenv on every draw took a tenth of
 * the CPU time of a frame of small draws)
 */
struct xd_env {
   bool init;
   const char *debug;        /* XD_DEBUG */
   const char *dump_passes;  /* XD_DUMP_PASSES */
   const char *dump_zs;      /* XD_DUMP_ZS */
   const char *depth_pad;    /* XD_DEPTH_PAD */
};
extern struct xd_env xd_env;
void xd_env_init(void);

/* XD_DEBUG holds this word */
static inline bool
xd_debug(const char *flag)
{
   if (!xd_env.init)
      xd_env_init();
   return xd_env.debug && strstr(xd_env.debug, flag);
}

bool xd_device_init(struct xd_device *dev, int fd);
void xd_device_fini(struct xd_device *dev);

/* A buffer of at least size bytes (its size rounded up to a bucket, from the
 * device's cache when an idle one of that size is there: then not zeroed). */
struct xd_bo *xd_bo_create(struct xd_device *dev, uint64_t size, enum xd_heap heap);
void xd_bo_destroy(struct xd_device *dev, struct xd_bo *bo);

/*
 * A dma-buf (e.g. the display's scanout buffer) mapped into the GPU VM,
 * and for the CPU through the dma-buf where the exporter allows it.
 */
struct xd_bo *xd_bo_import(struct xd_device *dev, int fd, uint64_t size, enum xd_heap heap);

/* Run a CDM control stream at stream_va to completion (synchronous; queued
 * renders finish first). 0 or -errno. */
int xd_submit_compute(struct xd_device *dev, uint64_t stream_va);

/* Submit a render (VDM stream, target). With queued jobs it runs later:
 * *point is its timeline point, which the caller marks on every buffer the
 * render uses (xd_bo_use); without, it has run and *point is 0. 0 or -errno
 * (the kernel refused it, or a hung job ended the context's jobs). */
int xd_submit_render(struct xd_device *dev, const struct xd_apple_render *r, uint64_t *point);

/* The job at point (0: none) has run, waiting at most timeout_ns (negative:
 * no limit). */
bool xd_wait_point(struct xd_device *dev, uint64_t point, int64_t timeout_ns);
/* the last point queued (what a fence for "everything so far" waits for) */
uint64_t xd_last_point(struct xd_device *dev);
/* a sync_file that signals when the job at point has run (-1: it has; or
 * the export failed, after waiting for it) */
int xd_export_point(struct xd_device *dev, uint64_t point);

static inline void
xd_bo_use(struct xd_bo *bo, uint64_t point)
{
   if (bo && point > bo->busy)
      bo->busy = point;
}

/* The CPU is about to access bo: the queued jobs using it have run. */
static inline void
xd_bo_wait(struct xd_device *dev, struct xd_bo *bo)
{
   if (bo && bo->busy)
      xd_wait_point(dev, bo->busy, -1);
}
/* a depth (and stencil) buffer for a w x h render: the render job's tile
 * layout, with only the pages the image touches backed (as iOS's) */
struct xd_bo *xd_bo_create_zs(struct xd_device *dev, unsigned w, unsigned h, bool stencil,
                             bool depth16);
/* the offset in the depth plane of the 16 KiB page holding pixel (x, y) */
uint64_t xd_zs_depth_page(unsigned x, unsigned y, unsigned w, unsigned h, bool depth16);

#endif
