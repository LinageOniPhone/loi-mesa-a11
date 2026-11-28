/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Colour attachments through the client's own tile programs (x-droid
 * kernel patch 0057, DRM patch level 2; x-droid's docs/G10-CAPTURES-SET4.md
 * and docs/G10-TILE-STORES.md): up to 8 targets of OpenGL ES 3.0's colour
 * formats in one tile pixel, 2 and 4 samples with a resolve, the
 * background (clear or load) and end-of-tile programs built here.
 */

#ifndef XD_RT_H
#define XD_RT_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"

struct xd_context;
struct xd_resource;
struct xd_bo;
struct xd_apple_render;

#define XD_MAX_RTS 8

/*
 * A colour format as a tile attachment: its tile store format F (4 bits,
 * docs/G10-TILE-STORES.md section 1), the components and bytes it takes in
 * the tile pixel and their alignment, integer class (0 float/normalized, 1
 * unsigned, 2 signed); the PBE descriptor's channels, type and channel
 * selects (docs/G10-GLES3-FACTS.md section 1/3), sRGB encode; pack: the
 * shader packs the pixel into bytes stored as unorm8 (the 16-bit packed
 * formats and A8, whose PBE copies bytes: x-droid's K4h/K4l).
 */
struct xd_rt_format {
   enum pipe_format format;
   uint8_t F, comps, bytes, align, integer;
   uint8_t channels, type, sel;
   bool srgb, pack;
};

const struct xd_rt_format *xd_rt_format(enum pipe_format f);

/* a pass's tile pixel: attachment i (< nr; comps 0: none) at offset[i] */
struct xd_rt_layout {
   unsigned nr;
   unsigned samples, pixel_bytes, tile_h;
   uint8_t F[XD_MAX_RTS], offset[XD_MAX_RTS], comps[XD_MAX_RTS], integer[XD_MAX_RTS];
   uint8_t pack[XD_MAX_RTS];
   enum pipe_format format[XD_MAX_RTS];
};

/*
 * The layout for these formats (PIPE_FORMAT_NONE: no attachment) at this
 * sample count and render size: attachments in index order, each aligned
 * to its component size, the total rounded up to 8 (at most 64); the tile
 * 32x32, or 32x16 for 4 samples or when the tile buffer would pass 32 KiB.
 * False when it does not fit (the kernel's limits).
 */
bool xd_rt_layout_make(struct xd_rt_layout *l, const enum pipe_format fmt[XD_MAX_RTS],
                       unsigned nr, unsigned samples, unsigned w, unsigned h);

/* the USC launch word's fields for the layout: tile buffer size one-hot
 * (bits 19-21), samples (22-23), pixel size / 8 (32-35); draw: a draw's
 * fragment state program (bit 9 with samples, as iOS's msaa captures) */
uint64_t xd_rt_launch_bits(const struct xd_rt_layout *l, bool draw);

/* the fragment state program's 58 MM 02 00 for the attachments a shader
 * stores (iOS: f3 one, c3 two, 00 four or more): the pairs it does not */
uint8_t xd_rt_fs58(unsigned stored_mask);

/* a compiled background program, cached per layout and clear/load mask */
struct xd_rt_bg {
   uint8_t key[48];
   struct xd_bo *code;
   unsigned chunks;
};
#define XD_RT_BG_CACHE 16

/* one attachment of a pass */
struct xd_rt_target {
   struct xd_resource *res; /* NULL: none */
   unsigned level, layer;
   enum pipe_format format;  /* the surface's */
   bool clear;               /* else loaded from res */
   uint32_t clear_raw[4];    /* floats, or integers for integer formats */
};

/* room a pass needs for the tile programs and their data */
#define XD_RT_USC_SIZE  0x180 /* 64-byte aligned */
#define XD_RT_DATA_SIZE 0x400 /* 16-byte aligned */

/*
 * The pass's background and end-of-tile programs: state programs and the
 * end-of-tile code into usc (at usc_va), descriptors, uniforms and image
 * states into data (at data_va), the compiled background program from the
 * context's cache (*bg_code: the pass uses it); the render command's
 * bg_prog, eot_prog, samples, pixel_bytes and tile_h. W x H: the render
 * size. False (logged) if a program cannot be made.
 */
bool xd_rt_build(struct xd_context *ctx, const struct xd_rt_layout *l,
                 const struct xd_rt_target t[XD_MAX_RTS], unsigned W, unsigned H, uint8_t *usc,
                 uint64_t usc_va, uint8_t *data, uint64_t data_va, struct xd_apple_render *r,
                 struct xd_bo **bg_code);

void xd_rt_fini(struct xd_context *ctx);

#endif
