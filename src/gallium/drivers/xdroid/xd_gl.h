/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef XD_GL_H
#define XD_GL_H

#include <stdbool.h>

#include "util/format/u_formats.h"

struct nir_shader;

#define XD_GL_MAX_VARYINGS 16
/* constant buffers per stage: 0 the default uniform block, 1-12 uniform
 * buffers (OpenGL ES 3.0's minimum of 12 blocks per stage) */
#define XD_MAX_UBOS 13

/* the vertex layout a vertex shader variant is compiled for (compared whole) */
struct xd_vertex_layout {
   unsigned count;                /* attributes */
   enum pipe_format format[16];   /* per attribute */
   unsigned index_size;           /* 0 (not indexed), 1, 2 or 4 bytes */
   /* the varyings' interpolation, in location order (0 perspective, 1 flat,
    * 2 noperspective): the fragment shader's, which GL vertex outputs lack */
   unsigned char vary_kind[XD_GL_MAX_VARYINGS];
   bool points;                   /* a point draw: the vertex writes its size (1.0) */
   uint16_t unaligned;            /* attributes whose address or stride is not 4-byte
                                   * aligned: read byte by byte */
   uint16_t per_instance;         /* attributes read per instance (a divisor): their row
                                   * is the u32 at push 16 + 16 * i + 12, set per draw;
                                   * with hw_inst that u32 is the first instance's row
                                   * and the shader adds gl_InstanceID / divisor[i] */
   bool hw_inst;                  /* instances in the draw command (its instance count):
                                   * gl_InstanceID is the hardware's index (r6) plus the
                                   * u32 at ul.inst (the draw's first instance) */
   uint32_t divisor[16];          /* with hw_inst: the per-instance attributes' divisors */
   uint64_t fs_locs;              /* the fragment shader's varyings (bit = location -
                                   * VARYING_SLOT_VAR0): the vertex shader's others are
                                   * dropped */
   bool halfz;                    /* glClipControl's zero-to-one depth: z already in the
                                   * hardware's 0..w, not moved (xd_gl.c clip_minus_one) */
   bool xfb;                      /* transform feedback: the outputs it captures stored
                                   * to its buffers (the push block at ul.xfb) */
};

/* the blend state a fragment shader variant is compiled for (compared
 * whole; zeroed when blending and the colour mask are off) */
struct xd_blend_key {
   bool on;
   unsigned rgb_func, rgb_src, rgb_dst;       /* enum pipe_blend_func / pipe_blendfactor */
   unsigned alpha_func, alpha_src, alpha_dst;
   unsigned colormask;                         /* 4 bits, R first */
   enum pipe_format format;                    /* colour buffer 0 */
   float color[4];                             /* the blend constant */
   unsigned tile;                              /* XD_TILE_*: its tile format */
   /*
    * The client's tile programs (xd_rt.c; rt_count 0: the kernel's, colour
    * buffer 0 as above): the pass's attachments, as the compiler's
    * xd_binary.rt_* take them (comps 0: none), whether the shader packs
    * the pixel (rt_pack), their formats, and per attachment its blend
    * state (blend.on: blending or a colour mask; the fields above unused)
    */
   unsigned rt_count;
   uint8_t rt_format[8], rt_offset[8], rt_comps[8], rt_int[8], rt_pack[8];
   enum pipe_format rt_pformat[8];
   struct {
      bool on;
      unsigned rgb_func, rgb_src, rgb_dst, alpha_func, alpha_src, alpha_dst, colormask;
   } rt[8];
   /* multisampled colour buffers (client programs) with blending, a colour
    * mask, alpha to coverage or a sample mask: each sample blended and
    * stored on its own (samples > 1), the samples smask keeps, alpha to
    * coverage from colour 0's alpha */
   unsigned samples, smask;
   bool a2c;
};

/* a colour buffer's tile: 8-bit (and 10-bit), or the 16-bit packed formats'
 * pixel as two unorm8 bytes the shader packs (xd_gl.c) */
#define XD_TILE_8      0
#define XD_TILE_PACK16 3

/* a 16-bit packed format's clear colour as the two bytes in the tile */
void xd_gl_pack16_clear(enum pipe_format f, const uint32_t raw[4], uint32_t out[4]);

/* multisampled blending (xd_blend_key.samples > 1), from the compiler's
 * preprocessing (xd_preprocess_nir_hook; data: the key) */
void xd_gl_msaa_blend(struct nir_shader *nir, void *data);
/* every input and output as lowered IO intrinsics (some st/mesa shaders keep variables) */
void xd_gl_normalize(struct nir_shader *nir);
/* attributes a (lowered-IO) vertex shader reads: push-constant bytes 16 + 16 * n */
unsigned xd_gl_vertex_inputs(const struct nir_shader *nir);
/* vertex formats the pulling converts (others: u_vbuf translates them first) */
bool xd_gl_vertex_format_supported(enum pipe_format f);
/* st/mesa's NIR (io_lowered) into the form x-droid's compiler takes */
/* where a shader's uniforms are pushed (xd_gl.c) */
#define XD_PUSH_MAX 512   /* the uniform registers: 256 halves */
#define XD_POINT_SIZE_MAX 511.0f /* gl_PointSize's clamp (Mesa's PowerVR driver's range) */
struct xd_uniform_layout {
   unsigned base;   /* push offset of the first uniform */
   int mem_ptr;     /* push offset of the uniforms' memory address, or -1: all pushed */
   int face;        /* push offset of the front-face word (XD_FACE_*), or -1 */
   int ubo_ptr;     /* push offset of the uniform buffers' table address, or -1 */
   int inst;        /* push offset of gl_InstanceID (u32, set per draw; with a
                     * vertex layout's hw_inst the first instance, added to the
                     * hardware's index), or -1: vertex shaders that read it or
                     * have attributes (which may be per instance) */
   int xfb;         /* push offset of the transform feedback block, or -1: a shader
                     * that captures outputs (XD_XFB_*) */
   int texq;        /* push offset of the texture sizes, or -1: per texture unit t at
                     * texq + 16 t, the view's width, height, depth or layers, levels
                     * from its base level (textureSize) */
   unsigned ntexq;  /* ... how many units */
};

/*
 * Transform feedback in the vertex shader (OpenGL ES 3.0 captures from
 * DrawArrays of points, lines or triangles only, so vertex k of a draw is
 * the buffers' vertex k): the block holds each buffer's address for the
 * draw's first vertex (u64, 0 for a buffer it does not write), the
 * vertices to capture (u32: those of whole primitives that fit) and a
 * spare buffer's address (u64) that the other vertices store to: a select
 * of the address, not a branch, so the stores leave the shader one block
 * (nir_schedule works within blocks; with branches every captured value
 * was computed first, all live at once, and big captures spilled).
 */
#define XD_XFB_BUFFERS 4
#define XD_XFB_LIMIT   32      /* the vertex count's offset in the block */
#define XD_XFB_SPARE   40      /* the spare buffer's address */
#define XD_XFB_BLOCK   48
#define XD_XFB_SPARE_SIZE 1024 /* NIR's xfb offsets reach 1020 bytes */
/* the uniform buffers' table in the pass's uniform memory: per constant
 * buffer index, its GPU address (u64) and size in bytes (u32), 16 bytes */
#define XD_UBO_ENTRY 16
/* the front-face word: the hardware's front (sr62 clear) is GL's back, or
 * the primitive has no face (points, lines: always front) */
#define XD_FACE_SWAP   1u
#define XD_FACE_ALWAYS 2u
struct xd_uniform_layout xd_gl_uniform_layout(struct nir_shader *nir);
unsigned xd_gl_xfb_strides(const struct nir_shader *nir, unsigned stride[XD_XFB_BUFFERS]);

void xd_gl_prepare(struct nir_shader *nir, const struct xd_vertex_layout *vl,
                   const struct xd_blend_key *bk);

#endif
