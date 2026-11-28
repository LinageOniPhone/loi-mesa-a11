/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Packing xd_ins (after register allocation) into A11 machine code. Field
 * layouts: x-droid's docs/G10-ISA.md (reference implementation:
 * tools/re/g10enc.py). Bit 0 is the first byte's lowest bit.
 */

#include "xd_compiler.h"

static void
put(struct util_dynarray *out, uint64_t raw, unsigned bytes)
{
   memcpy(util_dynarray_grow_bytes(out, 1, bytes), &raw, bytes);
}

static bool ok;

#define check(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "xd: cannot pack (%s)\n", #cond);                     \
         ok = false;                                                           \
      }                                                                        \
   } while (0)

/* One-byte source: register (halves) in 5:0 with the hint "register" (1) in
 * 7:6, or an 8-bit immediate's low 6 bits with hint 0. *hi gets the other
 * two bits: an immediate's bits 7:6, or a register's half index bits 7:6
 * (r32 and up). Instructions keep them apart from the operand byte, in the
 * same place for both (docs/G10-ISA.md "Registers above r31"). */
static unsigned
src_byte(xd_ref r, unsigned *hi)
{
   *hi = 0;
   if (r.kind == XD_REF_IMM) {
      check(r.imm < 0x100);
      *hi = (r.imm >> 6) & 3;
      return r.imm & 0x3f;
   }
   check(r.kind == XD_REF_REG && r.index < XD_NUM_HALVES);
   *hi = (r.index >> 6) & 3;
   return (r.index & 0x3f) | (1 << 6);
}

/* A source whose operand has no extension field: below r32 and no
 * immediate above 63 */
static unsigned
src_low(xd_ref r)
{
   unsigned hi;
   unsigned b = src_byte(r, &hi);
   check(hi == 0);
   return b;
}

/* A register-only extension (2 bits) of a destination or source */
static unsigned
reg_ext(xd_ref r)
{
   return r.kind == XD_REF_REG ? (r.index >> 6) & 3 : 0;
}

#define src_small src_low

static bool
reg32(xd_ref r)
{
   return r.kind == XD_REF_REG && r.bits >= 32;
}

/* The fp class: fp16 (x6) when the result and every register source are
 * 16-bit, as Apple's half code (fadd16 86 02 c1 c0 00 00); otherwise fp32
 * (xa), which also takes 16-bit sources and writes 16-bit results with
 * conversion (f2h: fadd32 r0l, r0, -0 = 8a 02 c0 00 04 20). */
static unsigned
fp_class(const struct xd_ins *I, bool has_dst)
{
   if (has_dst && I->dst.bits != 16)
      return 0xa;
   for (unsigned i = 0; i < I->nr_srcs; ++i)
      if (I->src[i].kind == XD_REF_REG && I->src[i].bits != 16)
         return 0xa;
   return 0x6;
}

/* fp modifier bits for one source: abs, neg, 32-bit register */
static unsigned
fmods(xd_ref r)
{
   return (r.abs ? 1 : 0) | (r.neg ? 2 : 0) | (reg32(r) ? 4 : 0);
}

static unsigned
isize(xd_ref r)
{
   if (r.kind == XD_REF_IMM)
      return 0;
   return r.bits == 64 ? 2 : r.bits == 32 ? 1 : 0;
}

/* ALU header: class/operation byte, bit 8 = 32-bit result (fp), the
 * destination in bits 15:10 */
static uint64_t
header_ext(unsigned op, xd_ref d, bool size_bit)
{
   check(d.kind == XD_REF_REG && d.index < XD_NUM_HALVES);
   return op | ((size_bit && d.bits >= 32) ? 0x100 : 0) | ((d.index & 0x3f) << 10);
}

/* header for instructions without a destination extension: below r32 */
static uint64_t
header(unsigned op, xd_ref d, bool size_bit)
{
   check(d.kind != XD_REF_REG || d.index < 64);
   return header_ext(op, d, size_bit);
}

static void
pack_mem(struct util_dynarray *out, struct xd_ins *I)
{
   bool store = I->op == XD_OP_STORE;
   xd_ref data = store ? I->src[0] : I->dst;
   xd_ref base = store ? I->src[1] : I->src[0];
   xd_ref off = store ? I->src[2] : I->src[1];

   /* mode 1: thread-private scratch (spills), bit 28 and no base, as
    * Apple's (c5 60 00 11 00 c0 30 00; its scratch loads lack bit 26 too) */
   bool scratch = I->mode == 1;
   check(data.kind == XD_REF_REG);
   check(scratch ||
         (base.bits == 64 && (base.kind == XD_REF_REG || base.kind == XD_REF_UNIFORM)));
   check(off.kind == XD_REF_IMM && off.imm < 0x10000);

   uint64_t R = data.index, A = scratch ? 0 : base.index, O = off.imm, F = I->format;
   uint64_t raw = (store ? 0x45 : 0x05) | ((F & 7) << 7) | ((R & 0x3f) << 10) |
                  ((A & 0xf) << 16) | ((O & 0xf) << 20) |
                  (1ull << 24) |                     /* offset: immediate */
                  ((store || scratch ? 0ull : 1ull) << 26) | /* set on loads */
                  ((uint64_t)scratch << 28) |
                  ((!scratch && base.kind == XD_REF_UNIFORM ? 1ull : 0ull) << 27) |
                  (((O >> 4) & 0xf) << 32) | (((A >> 4) & 0xf) << 36) |
                  (((R >> 6) & 3) << 40) | ((uint64_t)I->shift << 42) |
                  (4ull << 44) | (1ull << 47) |      /* as Apple's A11 code */
                  ((F >> 3) << 48) | ((data.bits >= 32 ? 1ull : 0ull) << 49) |
                  ((uint64_t)(I->mask & 0xf) << 52) | ((O >> 8) << 56);
   put(out, raw, 8);
}

/* iadd/isub D = A + (B << shift): 6 bytes when every operand is below r32
 * and an immediate B below 64; otherwise the long form (bit 47) with the
 * extensions in byte 7: D 57:56, A 59:58, B 61:60 (B: also an immediate's
 * bits 7:6). The short form has no such bits: bit 44 sign-extends a
 * register B, and the GPU reads a short-form immediate 64 as 0. Apple: 0e
 * 10 c4 3a 05 82 00 30 = + 250 << 2; iadd r4, r18, r27 with byte 7 = 01
 * writes r36. */
static void
pack_iadd(struct util_dynarray *out, bool sub, xd_ref D, xd_ref A, xd_ref B, unsigned shift,
          bool b_sext)
{
   unsigned ahi, bhi;
   unsigned a = src_byte(A, &ahi);
   unsigned b = src_byte(B, &bhi);
   unsigned dhi = reg_ext(D);
   check(shift <= 4);
   uint64_t raw = header_ext(sub ? 0x4e : 0x0e, D, false) | ((uint64_t)a << 16) |
                  ((uint64_t)b << 24);
   raw |= (uint64_t)(isize(D) | (isize(A) << 2) | (isize(B) << 4)) << 32;
   raw |= ((uint64_t)shift << 40) | ((uint64_t)(b_sext ? 1 : 0) << 44);
   if (dhi | ahi | bhi) {
      check(!b_sext); /* not seen in the long form */
      raw |= (1ull << 47) | ((uint64_t)dhi << 56) | ((uint64_t)ahi << 58) |
             ((uint64_t)bhi << 60);
      put(out, raw, 8);
   } else {
      put(out, raw, 6);
   }
}

/* Execution-mask instructions (6 bytes), docs/G10-ISA.md "Control flow":
 *  integer (if 1e, while 9e, pop de): A byte 2, B byte 3, byte 4 = sizes
 *  (A 32-bit 1, B 32-bit 2) | condition << 3 | n << 6;
 *  fp (fp32 xa, fp16 x6, selector (M1 condition << 2) | 2): byte 4 = the A/B
 *  modifiers | operation << 6 (if 0, else 1, while 2), byte 5 = B's
 *  immediate bits 7:6 << 4 | n << 6;
 *  header bit 10 inverts the condition. Unconditional forms are Apple's
 *  fp16 "eq 0.0, 0.0" (push_exec 26 00 00 00 00 80, else 26 .. 40 40). */
static void
pack_mask(struct util_dynarray *out, struct xd_ins *I)
{
   uint64_t raw;
   check(I->n <= 3);
   if (I->mask_kind == XD_MASK_POP) {
      raw = 0xde | ((uint64_t)I->n << 38);
   } else if (I->nr_srcs == 0) {
      raw = 0x26 | ((uint64_t)I->mask_kind << 38) | ((uint64_t)I->n << 46);
   } else if (I->mask_fp) {
      unsigned bhi;
      unsigned a = src_small(I->src[0]);
      unsigned b = src_byte(I->src[1], &bhi);
      check(reg_ext(I->src[1]) == 0); /* not verified for masks */
      raw = ((((I->cc & 3) << 2) | 2) << 4) | fp_class(I, false) | (I->inv ? 0x400 : 0) |
            ((uint64_t)a << 16) | ((uint64_t)b << 24) |
            ((uint64_t)(fmods(I->src[0]) | (fmods(I->src[1]) << 3) | (I->mask_kind << 6))
             << 32) |
            ((uint64_t)((bhi << 4) | (I->n << 6)) << 40);
   } else {
      check(I->mask_kind != XD_MASK_ELSE);
      unsigned a = src_small(I->src[0]);
      unsigned b = src_small(I->src[1]);
      raw = (I->mask_kind == XD_MASK_WHILE ? 0x9e : 0x1e) | (I->inv ? 0x400 : 0) |
            ((uint64_t)a << 16) | ((uint64_t)b << 24) |
            ((uint64_t)((reg32(I->src[0]) ? 2 : 0) | (reg32(I->src[1]) ? 4 : 0) |
                        ((I->cc & 7) << 3) | (I->n << 6))
             << 32);
   }
   put(out, raw, 6);
}

/* Tile store (09/89) and tile read (79/f9), 8 bytes, docs/G10-TILE-STORES.md
 * section 6:
 *    op | F0 << 7 | F12 << 8 | reg << 10 | (off & 15) << 20 | (off >> 4) << 32
 *    | F3 << 48 | size32 << 49 | load << 51 | mask << 52 | 0xff << 56
 * reg the first register as a half index (r0-r31 only: the field has 6
 * bits, and Apple's compiler kept every tile register there), the enabled
 * components packed from it; all samples (b7 ff). Format 4 at offset 0,
 * all four components, is Apple's single BGRA8Unorm attachment: 09 02 00 00
 * 00 00 f2 ff from r0-r3 fp32 (f0: fp16 halves), and its [[color(0)]] read
 * 79 02 .. fa ff (f8: halves); with control flow, where r0 is the mask
 * counter, Apple reads into r5 (79 2a) and stores from there. */
static void
pack_tile(struct util_dynarray *out, struct xd_ins *I)
{
   const bool load = I->op == XD_OP_LD_TILE;
   xd_ref r = load ? I->dst : I->src[0];
   const unsigned n = util_bitcount(I->mask);
   check(r.kind == XD_REF_REG && r.index < 64 && I->mask && I->mask < 16 && I->format < 16 &&
         I->slot < 64);
   const bool size32 = n && r.bits / n == 32;
   check(!size32 || !(r.index & 1));
   const uint64_t F = I->format, off = I->slot;
   put(out, (load ? 0x79 : 0x09) | (F & 1) << 7 | ((F >> 1) & 3) << 8 |
               (uint64_t)(r.index & 0x3f) << 10 | (off & 15) << 20 | (off >> 4) << 32 |
               (F >> 3) << 48 | (uint64_t)size32 << 49 | (uint64_t)load << 51 |
               (uint64_t)I->mask << 52 | (uint64_t)(I->smask ? I->smask : 0xff) << 56, 8);
}

bool
xd_pack(struct xd_shader *s, struct util_dynarray *out)
{
   ok = true;
   unsigned *label_off = calloc(s->nr_labels + 1, sizeof(unsigned));
   struct util_dynarray jumps; /* (byte offset, label) */
   util_dynarray_init(&jumps, NULL);

   bool first_var = true;
   /* the first read's 10: Apple sets it in programs without texture
    * samples only (fs_col: 51 02 01 80 00 00 10 00; a cube or 2D sample's
    * program: 51 03 c1 00): it lets helper invocations stop there, and
    * a coordinate computed after it came out wrong in them (the level
    * along triangle edges: dEQP's cube specification cases) */
   bool samples = false;
   xd_foreach_ins(s, I)
      /* derivatives need the quad's helper invocations too (Apple's
       * dfdx/dfdy programs read their first varying without 10) */
      samples |= I->op == XD_OP_TEX || (I->op == XD_OP_FOP && (I->fop == 0x4 || I->fop == 0x6));
   xd_foreach_ins(s, I) {
      unsigned hi;
      switch (I->op) {
      case XD_OP_MASK:
         pack_mask(out, I);
         break;

      case XD_OP_LABEL:
         label_off[I->label] = out->size;
         break;

      case XD_OP_PRELOAD:
         break;

      case XD_OP_ST_VAR: {
         /* 01 RR SS 80: the register (32-bit), slot | 0x40, bit 7 of byte 0
          * on the last output (Apple: 81 09 45 80); byte 3: the register's
          * bits 7:6 (bits 24-25) and the slot's bit 6 (bit 26), as Apple's
          * 20 vec4 outputs: the position from r80 is 01 81 40 82, slot 64
          * 01 81 40 84 */
         xd_ref r = I->src[0];
         check(r.kind == XD_REF_REG && r.index < XD_NUM_HALVES && r.bits == 32 && I->slot < 128);
         put(out, (I->last ? 0x81 : 0x01) | 0x100 | ((uint64_t)(r.index & 0x3f) << 10) |
                     ((uint64_t)(0x40 | (I->slot & 0x3f)) << 16) | (0x80ull << 24) |
                     ((uint64_t)(r.index >> 6) << 24) | ((uint64_t)(I->slot >> 6) << 26), 4);
         break;
      }

      case XD_OP_LD_VAR: {
         /* 51 (perspective) / 11 (linear: z) DD SS FF: destination (bit 9 =
          * 32-bit components), byte 2 = count << 6 (4 = 0) | slot; with a w
          * slot the first read in the program is the 8-byte form, as
          * Apple's (51 02 01 80 00 00 10 00; without w: 11 12 40 00) */
         /* the first read of a pipeline with varyings, and centroid or
          * per-sample reads, in the long form: byte 6 = 10 (first) | 02
          * centroid | 01 sample (Apple: 51 02 01 80 00 00 12 00) */
         check(I->dst.kind == XD_REF_REG && I->dst.index < XD_NUM_HALVES && I->slot < 128 &&
               I->count >= 1 && I->count <= 4);
         static const uint8_t ops[] = {0x51, 0x11, 0x91};
         /* a flat read (91) writes three 32-bit registers from its
          * destination, the value in the third (Apple's flatfirst: 91 1a 41
          * 00, its value in r5): its definition is all three */
         unsigned dh = I->dst.index;
         check(I->mode != 2 || I->dst.bits == 96);
         uint64_t raw = ops[I->mode] | (I->format == 16 ? 0 : 0x200) |
                        ((uint64_t)(dh & 0x3f) << 10) |
                        ((uint64_t)(((I->count & 3) << 6) | (I->slot & 0x3f)) << 16);
         unsigned flags = I->tt | (first_var && s->frag_vary && !samples ? 0x10 : 0);
         first_var = false;
         /* registers from r32 and slots from 64: the long form, byte 7 =
          * the destination's bits 7:6 (bits 56-57) and the slot's bit 6
          * (bit 58), as Apple's 20 vec4 varyings: r72 from slot 1 is 51 42
          * 01 80 00 00 10 02, r38 from slot 65 51 62 01 80 00 00 00 04 */
         if (flags || I->slot >= 64 || dh >= 64) {
            raw |= (0x80ull << 24) | ((uint64_t)flags << 48) | ((uint64_t)(dh >> 6) << 56) |
                   ((uint64_t)(I->slot >> 6) << 58);
            put(out, raw, 8);
         } else {
            put(out, raw, 4);
         }
         break;
      }

      case XD_OP_WAIT_PIX:
         put(out, I->label, 4);
         break;

      case XD_OP_LD_TILE:
      case XD_OP_ST_TILE:
         pack_tile(out, I);
         break;

      case XD_OP_TEX: {
         /* docs/G10-ISA.md "Textures": 21 (sample) / 61 (integer
          * coordinates) | 80 (3D, 2D array); D << 2 | dimension; T | S << 4;
          * coordinates' register << 1 | 32-bit result, 40 = last use of
          * the coordinates (not when they are shared: inv); gather (40 | component << 4) | mask; LOD mode |
          * 08 kill helpers | 40, 80 = long form: LOD register (half), 80,
          * extra operand (half | 1; compare and offset: the reference then
          * the offset), kind (offset 40, compare 80 | LOD: fp16 or
          * gradients 10, integer 30, none 20, none with compare 0). The
          * long form for 2D, explicit LODs and extra operands, as Apple. */
         xd_ref D = I->dst, C = I->src[0], L = I->src[1], X = I->src[2];
         unsigned dim = I->format & 3, flag = (I->format >> 2) & 1, icoord = (I->format >> 3) & 1;
         /* the destination up to r63: its bit 6 in byte 9 bit 0 (the long
          * form; Apple's 12-texture program samples into r44, r40, ...) */
         check(D.kind == XD_REF_REG && D.index < 128);
         check(C.kind == XD_REF_REG && C.index < 64 && !(C.index & 1));
         check(I->slot < 16 && I->count < 16 && I->mask && I->mask < 16);
         bool lod_reg = L.kind == XD_REF_REG, extra = X.kind == XD_REF_REG;
         bool longf = (dim == 1 && !flag) || I->mode != 0 || extra || D.index >= 64;
         uint64_t raw = (0x21 | (icoord ? 0x40 : 0) | (flag ? 0x80 : 0)) |
                        ((uint64_t)(((D.index & 0x3f) << 2) | dim) << 8) |
                        ((uint64_t)(I->slot | (I->count << 4)) << 16) |
                        ((uint64_t)((I->inv ? 0 : 0x40) | ((C.index / 2) << 1) |
                                    (D.bits >= 32 ? 1 : 0)) << 24) |
                        ((uint64_t)(I->mask | I->tt) << 32) |
                        ((uint64_t)(I->mode | (I->last ? 0x08 : 0) | 0x40 | (longf ? 0x80 : 0))
                         << 40);
         if (longf) {
            unsigned lod = lod_reg ? L.index : 0, kind;
            check(lod < 256);
            if (I->mode == 4 || (lod_reg && !icoord))
               kind = 0x10;
            else if (lod_reg)
               kind = 0x30;
            else
               kind = I->cc & 0x80 ? 0 : 0x20; /* none: 0 with compare */
            check(!extra || (X.index < 255 && !(X.index & 1)));
            raw |= ((uint64_t)lod << 48) | (0x80ull << 56);
            put(out, raw, 8);
            put(out, (extra ? (X.index | 1) : 0) | ((uint64_t)(kind | I->cc | (D.index >> 6)) << 8), 2);
         } else {
            put(out, raw, 6);
         }
         break;
      }

      case XD_OP_SAMPLE_MASK:
         /* discard: c1 fe RR 23, the keep flag (16-bit, non-zero = keep) in
          * byte 2 as a header's destination (Apple: c1 fe 10 23 = r2l) */
         check(I->src[0].kind == XD_REF_REG && I->src[0].index < 64 && I->src[0].bits == 16);
         put(out, 0x230000c1 | (0xfe << 8) | ((I->src[0].index & 0x3f) << 18), 4);
         break;

      case XD_OP_JMP_ANY:
      case XD_OP_JMP_NONE:
         /* as on the A12: 00 c0 / 20 c0, then the offset from this
          * instruction (32-bit, signed) */
         util_dynarray_append(&jumps, unsigned, out->size);
         util_dynarray_append(&jumps, unsigned, I->label);
         put(out, I->op == XD_OP_JMP_ANY ? 0xc000 : 0xc020, 6);
         break;

      case XD_OP_FADD:
      case XD_OP_FMUL:
      case XD_OP_FFMA: {
         /* extensions (r32 and up; B: also an immediate's bits 7:6): 6 bytes
          * D 41:40, A 43:42, B 45:44; fmadd D 57:56, A 59:58, B 61:60, C 63:62 */
         unsigned sel = I->op == XD_OP_FADD ? 0x8 : I->op == XD_OP_FMUL ? 0x4 : 0xc;
         unsigned ahi, dhi = reg_ext(I->dst);
         unsigned a = src_byte(I->src[0], &ahi);
         unsigned b = src_byte(I->src[1], &hi);
         uint64_t raw = header_ext((sel << 4) | fp_class(I, true), I->dst, true) |
                        ((uint64_t)a << 16) | ((uint64_t)b << 24);
         raw |= (uint64_t)(fmods(I->src[0]) | (fmods(I->src[1]) << 3) |
                           (I->sat ? 0x40 : 0))
                << 32;
         if (I->op == XD_OP_FFMA) {
            /* C at byte 5, its modifiers at byte 6; an immediate B keeps its
             * bits 7:6 in 61:60 (Apple: ca 11 c4 0c 04 c6 04 10 = 3.5) */
            unsigned chi;
            raw |= (uint64_t)src_byte(I->src[2], &chi) << 40;
            raw |= (uint64_t)fmods(I->src[2]) << 48;
            raw |= ((uint64_t)hi << 60) | ((uint64_t)chi << 62); /* C: 7:6 in 63:62 */
            raw |= ((uint64_t)dhi << 56) | ((uint64_t)ahi << 58);
            put(out, raw, 8);
         } else {
            raw |= ((uint64_t)dhi << 40) | ((uint64_t)ahi << 42) | ((uint64_t)hi << 44);
            put(out, raw, 6);
         }
         break;
      }

      case XD_OP_FOP: {
         check(!I->src[0].abs && !I->src[0].neg);
         uint64_t raw = header(0x0a, I->dst, true) |
                        ((uint64_t)src_small(I->src[0]) << 16) |
                        ((reg32(I->src[0]) ? 1ull : 0ull) << 26) |
                        ((uint64_t)(I->fop & 0xf) << 27);
         put(out, raw, 4);
         break;
      }

      case XD_OP_IADD:
         pack_iadd(out, I->src[1].neg, I->dst, I->src[0], I->src[1], I->shift, I->b_sext);
         break;

      case XD_OP_IMAD: {
         /* 8 bytes: A byte 2, B byte 3, sizes byte 4 (D bits 1:0: 1 32-bit,
          * 2 64-bit; A 32-bit 2, B 32-bit 3; C bits 5:4: 0 none, 1 32-bit, 2
          * 64-bit), long flag 47, C byte 6, extensions byte 7 (D, A, B, C).
          * Apple: r4_r5 = r5 * #24 + r0_r1 = 8e 20 ca 18 26 80 c0 00 */
         unsigned ahi, bhi, chi;
         unsigned a = src_byte(I->src[0], &ahi), b = src_byte(I->src[1], &bhi);
         unsigned cc = src_byte(I->src[2], &chi);
         xd_ref C = I->src[2];
         unsigned csz = C.kind == XD_REF_IMM ? 0 : C.bits >= 64 ? 2 : 1;
         check(I->src[0].kind == XD_REF_REG && I->src[0].bits == 32);
         uint64_t raw = header_ext(0x8e, I->dst, false) | ((uint64_t)a << 16) |
                        ((uint64_t)b << 24);
         raw |= (uint64_t)((I->dst.bits >= 64 ? 2 : 1) | 4 | (reg32(I->src[1]) ? 8 : 0) |
                           (csz << 4))
                << 32;
         raw |= (1ull << 47) | ((uint64_t)cc << 48) |
                ((uint64_t)(reg_ext(I->dst) | (ahi << 2) | (bhi << 4) | (chi << 6)) << 56);
         put(out, raw, 8);
         break;
      }

      case XD_OP_IMUL: {
         /* 6 bytes, or with an operand above r31 the 8-byte multiply-add
          * with C = #0 and the extensions in byte 7 (D 1:0, A 3:2, B 5:4;
          * Apple: 8e 1a 4c 58 0d 80 00 04) */
         check(I->dst.bits == 32);
         unsigned ahi, bhi;
         unsigned a = src_byte(I->src[0], &ahi), b = src_byte(I->src[1], &bhi);
         unsigned dhi = reg_ext(I->dst);
         uint64_t raw = header_ext(0x8e, I->dst, false) | ((uint64_t)a << 16) |
                        ((uint64_t)b << 24) |
                        (0x0dull << 32); /* 32-bit, as Apple's compiler emits */
         if (ahi | bhi | dhi) {
            raw |= (1ull << 47) | ((uint64_t)(dhi | (ahi << 2) | (bhi << 4)) << 56);
            put(out, raw, 8);
         } else {
            put(out, raw, 6);
         }
         break;
      }

      case XD_OP_BITOP: {
         /* extensions (r32 and up; B: also an immediate's bits 7:6): D 41:40,
          * A 43:42, B 45:44, as Apple's code above r31 */
         unsigned ahi;
         unsigned a = src_byte(I->src[0], &ahi);
         unsigned b = src_byte(I->src[1], &hi);
         uint64_t raw = header_ext(0x7e, I->dst, false) | ((uint64_t)a << 16) |
                        ((uint64_t)b << 24);
         raw |= (uint64_t)((I->dst.bits >= 32 ? 1 : 0) | (reg32(I->src[0]) ? 2 : 0) |
                           (reg32(I->src[1]) ? 4 : 0) | ((I->tt & 0xf) << 4))
                << 32;
         raw |= ((uint64_t)reg_ext(I->dst) << 40) | ((uint64_t)ahi << 42) | ((uint64_t)hi << 44);
         put(out, raw, 6);
         break;
      }

      case XD_OP_FCMPSEL:
      case XD_OP_ICMPSEL: {
         /* D = cc(A, B) ? X : Y (8 bytes): A byte 2, B byte 3, X byte 5, Y
          * byte 6. The two extra bits of each operand (a register's half
          * index bits 7:6, an immediate's bits 7:6): D 57:56, A 59:58, B
          * 61:60, X 63:62, Y 39:38 (Apple: 1e 11 c4 24 4b 08 0d d0 =
          * r2 < 100 ? 200 : 77; the only assignment that reproduces Apple's
          * register-heavy kernels). fp: the condition is the opcode's
          * selector, byte 4 the modifiers; integer: byte 4 = sizes (X/Y
          * 32-bit 0, A 1, B 2) and the condition in 5:3. Header bit 8:
          * 32-bit result. */
         bool fp = I->op == XD_OP_FCMPSEL;
         unsigned ahi, bhi, xhi, yhi;
         unsigned a = src_byte(I->src[0], &ahi);
         unsigned b = src_byte(I->src[1], &bhi);
         unsigned x = src_byte(I->src[2], &xhi);
         unsigned y = src_byte(I->src[3], &yhi);
         /* header bit 8: 32-bit result and X/Y; fp16 when all are 16-bit */
         check(I->dst.bits == 32 || (fp && I->dst.bits == 16));
         uint64_t raw = header_ext(fp ? ((I->cc & 0xf) << 4) | fp_class(I, true) : 0x1e,
                                   I->dst, true) |
                        ((uint64_t)a << 16) | ((uint64_t)b << 24);
         unsigned b4 = fp ? fmods(I->src[0]) | (fmods(I->src[1]) << 3)
                          : 1 | (reg32(I->src[0]) ? 2 : 0) | (reg32(I->src[1]) ? 4 : 0) |
                               ((I->cc & 7) << 3);
         raw |= (uint64_t)(b4 | (yhi << 6)) << 32;
         raw |= ((uint64_t)x << 40) | ((uint64_t)y << 48) |
                ((uint64_t)(reg_ext(I->dst) | (ahi << 2) | (bhi << 4) | (xhi << 6)) << 56);
         put(out, raw, 8);
         break;
      }

      case XD_OP_BFI:
      case XD_OP_BFEIL: {
         /* 8 bytes: A byte 2, B byte 3, sizes byte 4 (D 32-bit 0, A 1, B 2,
          * C 3), width 44:40 (0 = all), long flag 47, C byte 6; the operands'
          * extension bits in byte 7: D 1:0, A 3:2, B 5:4, C 7:6 (as fmadd
          * and the long iadd; Apple's register-heavy bf40) */
         unsigned ahi, bhi, chi;
         unsigned a = src_byte(I->src[0], &ahi), b = src_byte(I->src[1], &bhi);
         unsigned cc = src_byte(I->src[2], &chi);
         uint64_t raw = header_ext(I->op == XD_OP_BFI ? 0x2e : 0x6e, I->dst, false) |
                        ((uint64_t)a << 16) | ((uint64_t)b << 24);
         raw |= (uint64_t)((I->dst.bits >= 32 ? 1 : 0) | (reg32(I->src[0]) ? 2 : 0) |
                           (reg32(I->src[1]) ? 4 : 0) | (reg32(I->src[2]) ? 8 : 0))
                << 32;
         raw |= ((uint64_t)(I->width & 0x1f) << 40) | (1ull << 47) | ((uint64_t)cc << 48) |
                ((uint64_t)(reg_ext(I->dst) | (ahi << 2) | (bhi << 4) | (chi << 6)) << 56);
         put(out, raw, 8);
         break;
      }

      case XD_OP_ASR: {
         uint64_t raw = header(0xee, I->dst, false) |
                        ((uint64_t)src_small(I->src[0]) << 16) |
                        ((uint64_t)src_small(I->src[1]) << 24);
         raw |= (uint64_t)((I->dst.bits >= 32 ? 1 : 0) | (reg32(I->src[0]) ? 2 : 0) |
                           (reg32(I->src[1]) ? 4 : 0))
                << 32;
         put(out, raw, 6);
         break;
      }

      case XD_OP_CONVERT: {
         /* mode byte 2, source byte 3, byte 4: D 32-bit 0, source 32-bit
          * 5, round to nearest even 6 (int -> float, as Apple's code) */
         /* extensions as the other 6-byte forms: D 41:40, the source 45:44
          * (Apple's cvt40: be 02 0b d8 61 10) */
         bool to_float = I->mode >= 0xa;
         unsigned shi;
         unsigned sb = src_byte(I->src[0], &shi);
         uint64_t raw = header_ext(0xbe, I->dst, false) | ((uint64_t)(I->mode & 0xf) << 16) |
                        ((uint64_t)sb << 24);
         raw |= (uint64_t)((I->dst.bits >= 32 ? 1 : 0) | (reg32(I->src[0]) ? 0x20 : 0) |
                           (to_float ? 0x40 : 0))
                << 32;
         raw |= ((uint64_t)reg_ext(I->dst) << 40) | ((uint64_t)shi << 44);
         put(out, raw, 6);
         break;
      }

      /* the 4/6-byte x2 class: opcode bit 6 = 32-bit destination, the
       * destination in byte 1 */
      case XD_OP_MOV:
         /* A register copy is iadd d, s, #0 (any size up to 64 bits in one
          * instruction, bit-exact). The x2 class's register-source form
          * (42 dd 4s 00) is not a copy on the GPU (the phone, 2026-11-23):
          * Apple's code only uses it with byte 3 bit 4, a register ->
          * uniform store, and never copies registers. */
         check(I->src[0].kind == XD_REF_REG && !I->src[0].neg && !I->src[0].abs);
         pack_iadd(out, false, I->dst, I->src[0], xd_imm(0, I->dst.bits), 0, false);
         break;

      case XD_OP_MOV_IMM: {
         check(I->dst.kind == XD_REF_REG && I->dst.index < XD_NUM_HALVES);
         bool wide = I->dst.bits >= 32;
         uint64_t raw = (wide ? 0x52 : 0x12) | ((uint64_t)I->dst.index << 8) |
                        ((uint64_t)(wide ? I->src[0].imm : (I->src[0].imm & 0xffff)) << 16);
         put(out, raw, wide ? 6 : 4);
         break;
      }

      case XD_OP_MOV_U: {
         /* mov r, u: source type 0 = uniform; 64-bit as two moves */
         unsigned parts = I->dst.bits == 64 ? 2 : 1;
         check(I->src[0].kind == XD_REF_UNIFORM);
         for (unsigned p = 0; p < parts; ++p) {
            unsigned d = I->dst.index + 2 * p, u = I->src[0].index + 2 * p;
            /* the uniform's half index bits 7:6 in byte 3 bits 3:2 (Apple:
             * c2 00 00 04 = u64, buffers past the 16th) */
            /* the destination: byte 1's 7 bits, r0-r63 */
            check(d < 128 && u < 256);
            put(out, 0x42 | (d << 8) | ((u & 0x3f) << 16) | ((uint64_t)(u >> 6) << 26), 4);
         }
         break;
      }

      case XD_OP_GET_SR: {
         check(I->dst.index < XD_NUM_HALVES);
         uint64_t raw = 0x62 | ((uint64_t)I->dst.index << 8) |
                        ((uint64_t)(I->sr & 0x3f) << 16) | ((uint64_t)(I->sr >> 6) << 26);
         put(out, raw, 4);
         break;
      }

      case XD_OP_LOAD:
      case XD_OP_STORE:
         pack_mem(out, I);
         break;

      case XD_OP_WAIT:
         put(out, 0x0038, 2);
         break;

      case XD_OP_STOP:
         put(out, 0x0108, 2);
         break;

      case XD_OP_DEPTH_OUT: {
         /* 41 fe RR 23: Apple's [[depth(any)]], the float's register as a
          * header's destination (41 fe 20 23 = r4), all samples (fe); the
          * discard's sample mask is c1 fe RR 23 */
         xd_ref r = I->src[0];
         check(r.kind == XD_REF_REG && r.index < 64 && r.bits == 32);
         put(out, 0x41 | 0xfe << 8 | (uint64_t)((r.index & 0x3f) << 2) << 16 | 0x23ull << 24, 4);
         break;
      }

      case XD_OP_ST_VAR_FENCE:
         put(out, 0x0008, 2);
         break;
      }
   }

   unsigned *j = jumps.data;
   for (unsigned i = 0; i + 1 < util_dynarray_num_elements(&jumps, unsigned); i += 2) {
      int32_t off = (int32_t)label_off[j[i + 1]] - (int32_t)j[i];
      memcpy((uint8_t *)out->data + j[i] + 2, &off, 4);
   }
   util_dynarray_fini(&jumps);
   free(label_off);
   return ok;
}
