/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * x-droid's compiler for the Apple A11 GPU (G10): NIR in, A11 machine code
 * out. The instruction set is documented in x-droid's docs/G10-ISA.md; the
 * driver's design in docs/MESA-G10.md.
 */

#ifndef XD_COMPILER_H
#define XD_COMPILER_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "compiler/nir/nir.h"
#include "util/u_dynarray.h"

/* Registers are counted in 16-bit halves. A source field addresses halves
 * 0-63 (32 full registers) without the long forms' extension bits, which
 * this compiler does not use yet. */
/* 256 halves = 128 registers, the launch word's maximum (16 chunks of 16).
 * Operands reach r32 and up through 2 extension bits per operand, which
 * only some forms have (xd_ra.c: xd_high_ok). */
#define XD_NUM_HALVES 256
#define XD_LOW_HALVES 64

/* Byte offset of the texture size/level block in the push constants
 * (xd_compile.c lower_tex_queries; the driver fills it): bytes 256-511, 16
 * bytes for each of 16 textures (uniform halves 128-255) */
#define XD_TEXINFO 256

enum xd_ref_kind {
   XD_REF_NONE = 0,
   XD_REF_SSA,     /* virtual register, before allocation */
   XD_REF_REG,     /* physical register: index = half */
   XD_REF_IMM,     /* immediate: imm */
   XD_REF_UNIFORM, /* uniform register: index = half */
};

typedef struct {
   uint8_t kind;
   uint8_t bits;   /* 16, 32 or 64 (a vector's component: its own size) */
   uint8_t offset; /* SSA: halves into a vector value (component i of a
                    * 32-bit vector = 2i) */
   bool neg, abs;
   uint32_t index;
   uint32_t imm;
} xd_ref;

enum xd_op {
   XD_OP_FADD,
   XD_OP_FMUL,
   XD_OP_FFMA,
   XD_OP_FOP,      /* single-operand fp; fop = operation number */
   XD_OP_IADD,     /* D = A + (B << shift), sizes from the operands */
   XD_OP_IMUL,     /* D = A * B (32-bit) */
   XD_OP_BITOP,    /* D = tt(A, B) */
   XD_OP_FCMPSEL,  /* D = cc(A, B) ? X : Y, fp; cc = the opcode's selector */
   XD_OP_ICMPSEL,  /* D = cc(A, B) ? X : Y, integer; cc = M1 condition */
   XD_OP_BFI,      /* D = A with B's low `width` bits inserted at C */
   XD_OP_BFEIL,    /* D = A with (B >> C)'s low `width` bits in the low bits */
   XD_OP_ASR,      /* D = A >> B, arithmetic */
   XD_OP_CONVERT,  /* D = convert(A), mode = f->u32 8, f->s32 9, u32->f a, s32->f b */
   XD_OP_MOV,      /* D = A (register or immediate) */
   XD_OP_MOV_IMM,  /* D = imm */
   XD_OP_MOV_U,    /* D = uniform (32-bit) */
   XD_OP_GET_SR,   /* D = special register sr */
   XD_OP_LOAD,     /* D = memory[A + O] (device) */
   XD_OP_STORE,    /* memory[A + O] = src 0 (device) */
   XD_OP_WAIT,
   XD_OP_STOP,

   /* control flow: the execution-mask stack in r0 (one counter per
    * thread, active = 0), as on the M1 (applegpu) */
   XD_OP_MASK,     /* if/else/while: compare A, B (fp or int, cc, inv), push n;
                    * pop: n */
   XD_OP_JMP_ANY,  /* to label if any thread is active */
   XD_OP_JMP_NONE, /* to label if no thread is active */
   XD_OP_LABEL,    /* a jump target (no code) */
   /* graphics I/O (docs/G10-ISA.md "Graphics I/O") */
   XD_OP_PRELOAD,  /* dst arrives in its (fixed) register: vertex_id r5 (no code) */
   XD_OP_ST_VAR,   /* vertex output: src[0] (32-bit) to slot; last */
   XD_OP_ST_VAR_FENCE, /* 08 00, before the first output to slot 32 and to 64
                        * (Apple's, between the outputs sorted by slot) */
   XD_OP_LD_VAR,   /* varying slots slot..slot+count-1 -> dst (32- or 16-bit
                    * components: format); mode 0 perspective (51), 1 linear
                    * (11, z), 2 flat (91); tt = centroid 02 / sample 01 */
   XD_OP_WAIT_PIX, /* raw 4 bytes in label */
   XD_OP_ST_TILE,  /* src[0] (the masked components packed, r0-r31) to the tile:
                    * format = tile format F, slot = byte offset in the tile
                    * pixel, mask = components, count = attachment (listing
                    * only); 32-bit registers when src[0].bits / components
                    * is 32 (docs/G10-TILE-STORES.md section 1) */
   XD_OP_LD_TILE,  /* the tile into dst, the store's fields and layout (for
                    * blending) */
   XD_OP_SAMPLE_MASK, /* discard: src[0] (r0l, 16-bit) = keep (1) or not (0) */
   XD_OP_DEPTH_OUT, /* the fragment's depth: src[0] (32-bit float, r0-r31) */
   XD_OP_IMAD,     /* dst (32/64-bit) = src[0] (32-bit) * src[1] + src[2] (none: imm
                    * 0 of 0 bits, or 32/64-bit) - the 8-byte multiply-add */
   XD_OP_TEX,      /* texture sample/read: dst = the masked components packed,
                    * src[0] coordinates (consecutive 32-bit), src[1] the LOD
                    * (16-bit) for modes 5/6; slot = texture, count = sampler,
                    * format = dimension (1D 0, 2D 1, 3D 2, cube 3) | layered
                    * << 2 | integer coordinates << 3, mode = LOD mode, mask,
                    * tt = gather bits, cc = extra operand kind (src[2]), inv =
                    * coordinates shared (no last-use hint), last = the
                    * program's last (kill helper invocations) */
};

enum xd_mask_kind {
   XD_MASK_IF = 0,
   XD_MASK_ELSE = 1,
   XD_MASK_WHILE = 2,
   XD_MASK_POP = 3,
};

/* Memory formats (G13 numbering, which the A11 shares) */
enum xd_format {
   XD_FORMAT_I8 = 0,
   XD_FORMAT_I16 = 1,
   XD_FORMAT_I32 = 2,
};

struct xd_ins {
   enum xd_op op;
   xd_ref dst;
   xd_ref src[4];
   unsigned nr_srcs;

   bool sat;
   uint8_t fop, sr, tt, shift;
   uint8_t cc, mode, width; /* cmpsel condition, convert mode, bitfield width (0 = all) */

   /* MASK: kind, fp or integer compare, inverted, push/pop count n; with
    * nr_srcs = 0 an unconditional (always true) form. Jumps and labels:
    * label. */
   uint8_t mask_kind, n;
   bool mask_fp, inv;
   unsigned label;
   bool b_sext; /* iadd: B sign-extended to the destination's size */

   /* memory: base = src[mem_base], offset = src[mem_base + 1] (scaled by
    * the format's size << shift), data = dst (load) or src[0] (store) */
   uint8_t format, mask;

   /* graphics I/O: varying slot, components, the last vertex output */
   uint8_t slot, count;
   uint8_t smask; /* tile accesses: the samples (0: all, b7 ff) */
   bool last;
   bool keep;      /* MOV: a copy the coalescer leaves alone (xd_opt.c) */
};

struct xd_shader {
   struct util_dynarray ins; /* struct xd_ins */
   unsigned nr_ssa;
   uint8_t *ssa_bits;  /* size of each SSA value */
   int16_t *ssa_fixed; /* its register (first half) if fixed, else -1 */
   uint8_t *ssa_min;   /* its lowest allowed half (flat varying reads: 4) */
   uint32_t *ssa_reg;  /* after allocation: its first half */
   unsigned max_half;  /* registers used, in halves */
   unsigned reserved;  /* halves 0..reserved-1 not allocated (r0: the
                        * execution-mask counter in shaders with control
                        * flow) */
   unsigned nr_labels;
   unsigned scratch_halves; /* thread-private scratch for spills, in halves */
   int frag_z_in;      /* fragment: xd_binary.frag_z */
   int frag_w_in;      /* fragment: xd_binary.frag_w */
   bool frag_w;        /* fragment: slot 0 is w (perspective varyings) */
   bool frag_vary;     /* fragment: there are varyings (the first read is
                        * marked) */
   /* fragment: the colour attachments (xd_binary.rt_*; rt_count 0: one
    * RGBA8 attachment at offset 0, the original tail) */
   unsigned rt_count;
   uint8_t rt_format[8], rt_offset[8], rt_comps[8], rt_int[8];
   bool rt_nowait;     /* fragment: no pixel waits or signals (xd_binary) */
   bool rt_per_sample; /* fragment: colour per sample (xd_binary) */
   FILE *debug;
};

#define xd_foreach_ins(s, I) util_dynarray_foreach(&(s)->ins, struct xd_ins, I)

/* xd_compile.c */
struct xd_binary {
   uint8_t *code;
   unsigned size;
   unsigned nr_halves;
   unsigned scratch_bytes; /* per thread, for spills (0: none) */
   /* in, fragment shaders: whether the program reads gl_FragCoord.z, as
    * the driver's varying table has it (z's slot); 1 yes, -1 no, 0 decide
    * from the program. A driver decides once per shader, the compiler sees
    * each variant optimized: they disagreed (the unoptimized program
    * builds a vec4 of all four components for the y flip). */
   int frag_z;
   /* in, fragment shaders: whether the program reads gl_FragCoord.w (the
    * varying table then has w's slot, 0, without perspective varyings
    * too); 1 yes, -1 no, 0 decide from the program */
   int frag_w;
   /* in, fragment shaders: the colour attachments the program stores to
    * and reads from (docs/G10-TILE-STORES.md). rt_count 0 keeps the
    * original single attachment, RGBA8 at offset 0 (gl_FragColor or
    * location 0, its components stored as fp32 or fp16, unwritten ones as
    * 0). Otherwise attachment i < rt_count (FRAG_RESULT_DATA0 + i;
    * FRAG_RESULT_COLOR is 0) has, if rt_comps[i] is not 0: rt_format[i],
    * the tile format F (4 unorm8, 10 sRGB8, 8 RGB10A2, 1 16-bit float or
    * integer, 2 32-bit float or integer, 0 8-bit integer), rt_offset[i],
    * its byte offset in the tile pixel, rt_comps[i], the components the
    * format has (1-4), rt_int[i], 0 float or normalized, 1 unsigned and 2
    * signed integer. Only the components written are stored (GL leaves
    * the others undefined: the tile keeps them); attachments not written
    * get no store. */
   unsigned rt_count;
   uint8_t rt_format[8];
   uint8_t rt_offset[8];
   uint8_t rt_comps[8];
   uint8_t rt_int[8];
   /* in, fragment shaders: a background (clear or load) program, which
    * gets no pixel-ordering waits or signals (48/58): Apple's background
    * programs have none, and the kernel's own clear and load programs run
    * without them */
   bool rt_nowait;
   /* in, fragment shaders: multisampled blending, every colour store and
    * framebuffer read is one sample's: the sample in its io_semantics'
    * per_view (bit 0) and _pad (bit 1) bits (NIR's validator refuses
    * gs_streams outside geometry shaders) */
   bool rt_per_sample;
};

void xd_preprocess_nir(nir_shader *nir);
/* the same, calling after_io(nir, data) once inputs and outputs are
 * intrinsics again (vectors, before they become scalar): the driver's
 * multisampled blending */
void xd_preprocess_nir_hook(nir_shader *nir, void (*after_io)(nir_shader *, void *), void *data);
/* a render pass's background program (clear or load per attachment) */
nir_shader *xd_background_nir(struct xd_binary *bin, unsigned load_mask);
bool xd_compile_nir(nir_shader *nir, struct xd_binary *out, FILE *debug);
extern const nir_shader_compiler_options xd_nir_options;

/* xd_isel.c */
bool xd_select(nir_shader *nir, struct xd_shader *s);

/* xd_ra.c */
bool xd_allocate(struct xd_shader *s);
void xd_insert_waits(struct xd_shader *s);

int xd_io_type_size(const struct glsl_type *type, bool bindless);

/* xd_opt.c */
void xd_coalesce(struct xd_shader *s);

/* xd_pack.c */
bool xd_pack(struct xd_shader *s, struct util_dynarray *out);

/* xd_print.c */
void xd_print(struct xd_shader *s, FILE *fp);
const char *xd_op_name(enum xd_op op);

static inline xd_ref
xd_ssa(unsigned index, unsigned bits)
{
   return (xd_ref){.kind = XD_REF_SSA, .bits = bits, .index = index};
}

static inline xd_ref
xd_ssa_part(unsigned index, unsigned bits, unsigned offset)
{
   return (xd_ref){.kind = XD_REF_SSA, .bits = bits, .index = index, .offset = offset};
}

static inline xd_ref
xd_imm(uint32_t v, unsigned bits)
{
   return (xd_ref){.kind = XD_REF_IMM, .bits = bits, .imm = v};
}

static inline xd_ref
xd_uniform(unsigned half, unsigned bits)
{
   return (xd_ref){.kind = XD_REF_UNIFORM, .bits = bits, .index = half};
}

#endif
