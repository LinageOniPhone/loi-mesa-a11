/*
 * Copyright 2026 OrchardLinux / iPhOmarchy Contributors
 * SPDX-License-Identifier: MIT
 */

#include "agx_compiler.h"
#include "agx_opcodes.h"

/*
 * Apple G10P (A11 / T8015) USC instruction packer.
 *
 * G10P shares the AGX2 memory, pixel, varying, texture, wait, stop and jump
 * encodings with G11, but uses an earlier ALU, move, compare/select, control-
 * flow and barrier layout. Uniform sources for ALU instructions are lowered to
 * AGX_OPCODE_MOV (which becomes a 4-byte 0x42/0x02 uniform move here) by
 * agx_lower_uniform_sources().
 */

static void
g10p_assert_fail(const agx_instr *I, const char *msg)
{
   fprintf(stderr, "G10P packing assertion failed for instruction:\n\n");
   agx_print_instr(I, stderr);
   fprintf(stderr, "\n%s\n", msg);
   abort();
}

#define g10p_assert(I, cond)                                                   \
   do {                                                                        \
      if (unlikely(!(cond)))                                                   \
         g10p_assert_fail(I, #cond);                                           \
   } while (0)

static inline unsigned
g10p_src_type(const agx_instr *I, agx_index s)
{
   if (s.type == AGX_INDEX_IMMEDIATE) {
      g10p_assert(I, s.value < 0x100);
      return 0;
   }

   g10p_assert(I, s.type == AGX_INDEX_REGISTER);
   g10p_assert(I, s.value < 0x100);
   g10p_assert(I, !(s.cache && s.discard));
   /* Plain GPR operand (type 1); G10P discard/cache hint bits on CF/ALU
    * sources caused if_icmp to mis-evaluate on A11 hardware.
    */
   return 1;
}

static inline unsigned
g10p_fmod(agx_index s)
{
   return (s.abs ? 1u : 0u) | (s.neg ? 2u : 0u);
}

static inline unsigned
g10p_int_size_bits(agx_index s)
{
   if (s.type == AGX_INDEX_IMMEDIATE)
      return 0;

   switch (s.size) {
   case AGX_SIZE_16:
      return 0;
   case AGX_SIZE_32:
      return 1;
   case AGX_SIZE_64:
      return 2;
   default:
      UNREACHABLE("invalid integer size");
   }
}

static inline bool
g10p_is_reg32(agx_index s)
{
   return s.type == AGX_INDEX_REGISTER && s.size == AGX_SIZE_32;
}

static inline void
g10p_emit(struct util_dynarray *emission, uint64_t raw, unsigned size)
{
   memcpy(util_dynarray_grow_bytes(emission, 1, size), &raw, size);
}

/* Kind-1 8-byte instructions shorten to 6 bytes by clearing bit 47 when bytes
 * 6..7 are zero.
 */
static inline void
g10p_emit_kind1_8(struct util_dynarray *emission, uint64_t raw)
{
   if ((raw >> 48) == 0) {
      raw &= ~BITFIELD64_BIT(47);
      g10p_emit(emission, raw, 6);
   } else {
      raw |= BITFIELD64_BIT(47);
      g10p_emit(emission, raw, 8);
   }
}

static uint32_t
g10p_pack_uniform_or_sr(unsigned val)
{
   return ((val & 0x3fu) << 16) | (((val >> 6) & 0x3u) << 26) |
          (((val >> 8) & 0x1u) << 29);
}

static void
g10p_pack_bitop_raw(struct util_dynarray *emission, unsigned dst, bool dst_32,
                    bool dst_cache, unsigned tt, unsigned s0, unsigned s0_t,
                    bool s0_32, unsigned s1, unsigned s1_t, bool s1_32)
{
   uint64_t b4 = ((uint64_t)(tt & 0xf) << 4) | ((uint64_t)s1_32 << 2) |
                 ((uint64_t)s0_32 << 1) | (uint64_t)dst_32;

   uint64_t raw =
      0x7eull | (dst_cache ? BITFIELD64_BIT(9) : 0) |
      ((uint64_t)(dst & 0x3f) << 10) | ((uint64_t)(s0 & 0x3f) << 16) |
      ((uint64_t)s0_t << 22) | ((uint64_t)(s1 & 0x3f) << 24) |
      ((uint64_t)s1_t << 30) | (b4 << 32) | ((uint64_t)(dst >> 6) << 40) |
      ((uint64_t)(s0 >> 6) << 42) | ((uint64_t)(s1 >> 6) << 44);

   g10p_emit(emission, raw, 6);
}

static void
g10p_pack_float_alu(struct util_dynarray *emission, const agx_instr *I,
                    uint8_t base_op, bool is_h, bool is_fma)
{
   agx_index d = I->dest[0];
   agx_index s0 = I->src[0];
   agx_index s1 = I->src[1];
   g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

   unsigned s0_t = g10p_src_type(I, s0);
   unsigned s1_t = g10p_src_type(I, s1);

   bool d32 = !is_h && (d.size == AGX_SIZE_32);
   bool s0_32 = !is_h && g10p_is_reg32(s0);
   bool s1_32 = !is_h && g10p_is_reg32(s1);

   uint64_t raw =
      (uint64_t)base_op | (d32 ? BITFIELD64_BIT(8) : 0) |
      (d.cache ? BITFIELD64_BIT(9) : 0) | ((uint64_t)(d.value & 0x3f) << 10) |
      ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
      ((uint64_t)(s1.value & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
      ((uint64_t)g10p_fmod(s0) << 32) | (s0_32 ? BITFIELD64_BIT(34) : 0) |
      ((uint64_t)g10p_fmod(s1) << 35) | (s1_32 ? BITFIELD64_BIT(37) : 0) |
      (I->saturate ? BITFIELD64_BIT(38) : 0);

   if (!is_fma) {
      raw |= ((uint64_t)(d.value >> 6) << 40) |
             ((uint64_t)(s0.value >> 6) << 42) |
             ((uint64_t)(s1.value >> 6) << 44);
      g10p_emit(emission, raw, 6);
   } else {
      agx_index s2 = I->src[2];
      unsigned s2_t = g10p_src_type(I, s2);
      bool s2_32 = !is_h && g10p_is_reg32(s2);

      raw |= ((uint64_t)(s2.value & 0x3f) << 40) | ((uint64_t)s2_t << 46) |
             ((uint64_t)g10p_fmod(s2) << 48) |
             (s2_32 ? BITFIELD64_BIT(50) : 0) |
             ((uint64_t)(d.value >> 6) << 56) |
             ((uint64_t)(s0.value >> 6) << 58) |
             ((uint64_t)(s1.value >> 6) << 60) |
             ((uint64_t)(s2.value >> 6) << 62);
      g10p_emit(emission, raw, 8);
   }
}

static const uint8_t g10p_tex_dims[] = {
   [AGX_DIM_1D] = 0,       [AGX_DIM_1D_ARRAY] = 0, [AGX_DIM_2D] = 1,
   [AGX_DIM_2D_ARRAY] = 1, [AGX_DIM_2D_MS] = 1,    [AGX_DIM_3D] = 2,
   [AGX_DIM_CUBE] = 3,     [AGX_DIM_CUBE_ARRAY] = 3,
   [AGX_DIM_2D_MS_ARRAY] = 1,
};

static bool
g10p_dim_is_array(enum agx_dim dim)
{
   return dim == AGX_DIM_1D_ARRAY || dim == AGX_DIM_2D_ARRAY ||
          dim == AGX_DIM_CUBE_ARRAY;
}

bool
agx_pack_instr_g10p(struct util_dynarray *emission, const agx_instr *I,
                    mesa_shader_stage stage)
{
   switch (I->op) {
   case AGX_OPCODE_MOV_IMM: {
      agx_index d = I->dest[0];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

      if (d.size == AGX_SIZE_16) {
         uint32_t raw = 0x12u | (d.cache ? 0x80u : 0u) |
                        ((uint32_t)d.value << 8) |
                        ((uint32_t)(uint16_t)I->imm << 16);
         g10p_emit(emission, raw, 4);
      } else {
         g10p_assert(I, d.size == AGX_SIZE_32 && (d.value & 1) == 0);
         uint64_t raw = 0x52ull | (d.cache ? 0x80ull : 0ull) |
                        ((uint64_t)d.value << 8) |
                        ((uint64_t)(uint32_t)I->imm << 16);
         g10p_emit(emission, raw, 6);
      }
      return true;
   }

   case AGX_OPCODE_GET_SR:
   case AGX_OPCODE_GET_SR_COVERAGE:
   case AGX_OPCODE_GET_SR_BARRIER: {
      agx_index d = I->dest[0];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);
      uint32_t op = (d.size == AGX_SIZE_32) ? 0x62u : 0x22u;
      if (d.size == AGX_SIZE_32)
         g10p_assert(I, (d.value & 1) == 0);

      uint32_t raw = op | (d.cache ? 0x80u : 0u) | ((uint32_t)d.value << 8) |
                     g10p_pack_uniform_or_sr(I->sr);
      g10p_emit(emission, raw, 4);
      return true;
   }

   case AGX_OPCODE_BITOP: {
      agx_index d = I->dest[0];
      agx_index s0 = I->src[0];
      agx_index s1 = I->src[1];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

      /* Uniform moves lowered from AGX_OPCODE_MOV */
      if (s0.type == AGX_INDEX_UNIFORM) {
         g10p_assert(I, I->truth_table == 0xa);
         g10p_assert(I, s1.type == AGX_INDEX_IMMEDIATE && s1.value == 0);
         g10p_assert(I, s0.value < 512);

         uint32_t u_bits = g10p_pack_uniform_or_sr(s0.value);
         if (d.size == AGX_SIZE_32 && s0.size == AGX_SIZE_32) {
            g10p_assert(I, (d.value & 1) == 0);
            uint32_t raw = 0x42u | (d.cache ? 0x80u : 0u) |
                           ((uint32_t)d.value << 8) | u_bits;
            g10p_emit(emission, raw, 4);
         } else if (d.size == AGX_SIZE_16 && s0.size == AGX_SIZE_16) {
            uint32_t raw = 0x02u | (d.cache ? 0x80u : 0u) |
                           ((uint32_t)d.value << 8) | u_bits;
            g10p_emit(emission, raw, 4);
         } else if (d.size == AGX_SIZE_16 && s0.size == AGX_SIZE_32) {
            uint32_t raw = 0x00800002u | (d.cache ? 0x80u : 0u) |
                           ((uint32_t)d.value << 8) | u_bits;
            g10p_emit(emission, raw, 4);
         } else {
            /* 32-bit dest from 16-bit uniform: load low 16 bits, zero-extend */
            g10p_assert(I, d.size == AGX_SIZE_32 && s0.size == AGX_SIZE_16 &&
                              (d.value & 1) == 0);
            uint32_t raw = 0x02u | ((uint32_t)d.value << 8) | u_bits;
            g10p_emit(emission, raw, 4);
            g10p_pack_bitop_raw(emission, d.value, true, d.cache, 0xa, d.value,
                                1, false, 0, 0, false);
         }
         return true;
      }

      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_t = g10p_src_type(I, s1);
      g10p_pack_bitop_raw(emission, d.value, d.size == AGX_SIZE_32, d.cache,
                          I->truth_table, s0.value, s0_t, g10p_is_reg32(s0),
                          s1.value, s1_t, g10p_is_reg32(s1));
      return true;
   }

   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD: {
      bool is_imad = (I->op == AGX_OPCODE_IMAD);
      agx_index d = I->dest[0];
      agx_index s0 = I->src[0];
      agx_index s1 = I->src[1];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);
      g10p_assert(I, I->shift <= 4);

      bool is_sub = is_imad ? I->src[2].neg : s1.neg;
      uint8_t op = (is_imad ? 0x8eu : 0x0eu) | (is_sub ? 0x40u : 0u);

      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_t = g10p_src_type(I, s1);

      bool s0_sx =
         !s0.abs && s0.type != AGX_INDEX_IMMEDIATE && s0.size < AGX_SIZE_64;
      bool s1_sx =
         !s1.abs && s1.type != AGX_INDEX_IMMEDIATE && s1.size < AGX_SIZE_64;

      uint64_t b4;
      uint64_t s2_bits = 0;
      if (!is_imad) {
         b4 = ((uint64_t)g10p_int_size_bits(s1) << 4) |
              ((uint64_t)g10p_int_size_bits(s0) << 2) |
              (uint64_t)g10p_int_size_bits(d);
      } else {
         agx_index s2 = I->src[2];
         unsigned s2_t = g10p_src_type(I, s2);
         bool s2_sx =
            !s2.abs && s2.type != AGX_INDEX_IMMEDIATE && s2.size < AGX_SIZE_64;

         b4 = ((uint64_t)g10p_int_size_bits(s2) << 4) |
              ((uint64_t)g10p_is_reg32(s1) << 3) |
              ((uint64_t)g10p_is_reg32(s0) << 2) |
              (uint64_t)g10p_int_size_bits(d);

         s2_bits = (s2_sx ? BITFIELD64_BIT(45) : 0) |
                   ((uint64_t)(s2.value & 0x3f) << 48) |
                   ((uint64_t)s2_t << 54) | ((uint64_t)(s2.value >> 6) << 62);
      }

      uint64_t raw =
         (uint64_t)op | ((d.size != AGX_SIZE_16) ? BITFIELD64_BIT(8) : 0) |
         (d.cache ? BITFIELD64_BIT(9) : 0) |
         ((uint64_t)(d.value & 0x3f) << 10) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         ((uint64_t)(s1.value & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
         (b4 << 32) | ((uint64_t)(I->shift & 7) << 40) |
         (s0_sx ? BITFIELD64_BIT(43) : 0) | (s1_sx ? BITFIELD64_BIT(44) : 0) |
         ((uint64_t)(d.value >> 6) << 56) | ((uint64_t)(s0.value >> 6) << 58) |
         ((uint64_t)(s1.value >> 6) << 60) | s2_bits;

      g10p_emit_kind1_8(emission, raw);
      return true;
   }

   case AGX_OPCODE_FADD:
      g10p_pack_float_alu(emission, I, 0x8a, false, false);
      return true;
   case AGX_OPCODE_FMUL:
      g10p_pack_float_alu(emission, I, 0x4a, false, false);
      return true;
   case AGX_OPCODE_FFMA:
      g10p_pack_float_alu(emission, I, 0xca, false, true);
      return true;
   case AGX_OPCODE_HADD:
      g10p_pack_float_alu(emission, I, 0x86, true, false);
      return true;
   case AGX_OPCODE_HMUL:
      g10p_pack_float_alu(emission, I, 0x46, true, false);
      return true;
   case AGX_OPCODE_HFMA:
      g10p_pack_float_alu(emission, I, 0xc6, true, true);
      return true;

   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_DFDX:
   case AGX_OPCODE_DFDY:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SIN_PT_1:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_2: {
      agx_index d = I->dest[0];
      agx_index s0 = I->src[0];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);
      unsigned s0_t = g10p_src_type(I, s0);
      unsigned subop = (agx_opcodes_info[I->op].encoding.exact >> 28) & 0xfu;
      bool s0_32 = g10p_is_reg32(s0);

      uint64_t b3 =
         0x80ull | ((uint64_t)subop << 3) | (s0_32 ? 4ull : 0ull) | g10p_fmod(s0);
      uint64_t raw =
         0x0aull | ((d.size == AGX_SIZE_32) ? BITFIELD64_BIT(8) : 0) |
         (d.cache ? BITFIELD64_BIT(9) : 0) |
         ((uint64_t)(d.value & 0x3f) << 10) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         (b3 << 24) | (I->saturate ? BITFIELD64_BIT(38) : 0) |
         ((uint64_t)(d.value >> 6) << 40) | ((uint64_t)(s0.value >> 6) << 42);

      if ((raw >> 32) == 0) {
         raw &= ~BITFIELD64_BIT(31);
         g10p_emit(emission, raw, 4);
      } else {
         g10p_emit(emission, raw, 6);
      }
      return true;
   }

   case AGX_OPCODE_ICMPSEL: {
      agx_index d = I->dest[0];
      agx_index s0 = I->src[0];
      agx_index s1 = I->src[1];
      agx_index s2 = I->src[2];
      agx_index s3 = I->src[3];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_t = g10p_src_type(I, s1);
      unsigned s2_t = g10p_src_type(I, s2);
      unsigned s3_t = g10p_src_type(I, s3);

      uint64_t b4 = ((uint64_t)(d.size == AGX_SIZE_32) << 0) |
                    ((uint64_t)g10p_is_reg32(s0) << 1) |
                    ((uint64_t)g10p_is_reg32(s1) << 2) |
                    ((uint64_t)(I->icond & 7) << 3) |
                    ((uint64_t)(s3.value >> 6) << 6);

      uint64_t raw =
         0x011eull | (d.cache ? BITFIELD64_BIT(9) : 0) |
         ((uint64_t)(d.value & 0x3f) << 10) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         ((uint64_t)(s1.value & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
         (b4 << 32) | ((uint64_t)(s2.value & 0x3f) << 40) |
         ((uint64_t)s2_t << 46) | ((uint64_t)(s3.value & 0x3f) << 48) |
         ((uint64_t)s3_t << 54) | ((uint64_t)(d.value >> 6) << 56) |
         ((uint64_t)(s0.value >> 6) << 58) | ((uint64_t)(s1.value >> 6) << 60) |
         ((uint64_t)(s2.value >> 6) << 62);

      g10p_emit(emission, raw, 8);
      return true;
   }

   case AGX_OPCODE_FCMPSEL: {
      agx_index d = I->dest[0];
      agx_index s0 = I->src[0];
      agx_index s1 = I->src[1];
      agx_index s2 = I->src[2];
      agx_index s3 = I->src[3];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_t = g10p_src_type(I, s1);
      unsigned s2_t = g10p_src_type(I, s2);
      unsigned s3_t = g10p_src_type(I, s3);

      bool all16 = (d.size == AGX_SIZE_16) && !g10p_is_reg32(s0) &&
                   !g10p_is_reg32(s1);
      uint64_t op = all16 ? 0x16ull : 0x1aull;
      bool d32 = !all16 && (d.size == AGX_SIZE_32);
      bool s0_32 = !all16 && g10p_is_reg32(s0);
      bool s1_32 = !all16 && g10p_is_reg32(s1);

      uint64_t b4 = ((uint64_t)g10p_fmod(s0) << 0) |
                    ((uint64_t)s0_32 << 2) | ((uint64_t)g10p_fmod(s1) << 3) |
                    ((uint64_t)s1_32 << 5) | ((uint64_t)(s3.value >> 6) << 6);

      uint64_t raw =
         op | ((uint64_t)(I->fcond & 7) << 5) | (d32 ? BITFIELD64_BIT(8) : 0) |
         (d.cache ? BITFIELD64_BIT(9) : 0) |
         ((uint64_t)(d.value & 0x3f) << 10) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         ((uint64_t)(s1.value & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
         (b4 << 32) | ((uint64_t)(s2.value & 0x3f) << 40) |
         ((uint64_t)s2_t << 46) | ((uint64_t)(s3.value & 0x3f) << 48) |
         ((uint64_t)s3_t << 54) | ((uint64_t)(d.value >> 6) << 56) |
         ((uint64_t)(s0.value >> 6) << 58) | ((uint64_t)(s1.value >> 6) << 60) |
         ((uint64_t)(s2.value >> 6) << 62);

      g10p_emit(emission, raw, 8);
      return true;
   }

   case AGX_OPCODE_POP_EXEC: {
      uint64_t raw = 0xdeull | ((uint64_t)(I->nest & 3) << 38);
      g10p_emit(emission, raw, 6);
      return true;
   }

   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_WHILE_ICMP: {
      agx_index s0 = I->src[0];
      agx_index s1 = I->src[1];
      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_t = g10p_src_type(I, s1);

      uint8_t op = (I->op == AGX_OPCODE_IF_ICMP)     ? 0x1eu
                   : (I->op == AGX_OPCODE_ELSE_ICMP) ? 0x5eu
                                                     : 0x9eu;
      uint64_t b4 = ((uint64_t)g10p_is_reg32(s0) << 1) |
                    ((uint64_t)g10p_is_reg32(s1) << 2) |
                    ((uint64_t)(I->icond & 7) << 3) |
                    ((uint64_t)(I->nest & 3) << 6);

      uint64_t raw =
         (uint64_t)op | (I->invert_cond ? BITFIELD64_BIT(10) : 0) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         ((uint64_t)(s1.value & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
         (b4 << 32) | ((uint64_t)(s0.value >> 6) << 42) |
         ((uint64_t)(s1.value >> 6) << 44);

      g10p_emit(emission, raw, 6);
      return true;
   }

   case AGX_OPCODE_IF_FCMP:
   case AGX_OPCODE_ELSE_FCMP:
   case AGX_OPCODE_WHILE_FCMP: {
      agx_index s0 = I->src[0];
      agx_index s1 = I->src[1];
      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_t = g10p_src_type(I, s1);

      bool all16 = !g10p_is_reg32(s0) && !g10p_is_reg32(s1);
      uint64_t op = all16 ? 0x26ull : 0x2aull;
      unsigned cf = (I->op == AGX_OPCODE_IF_FCMP)     ? 0u
                    : (I->op == AGX_OPCODE_ELSE_FCMP) ? 1u
                                                      : 2u;

      uint64_t b4 = ((uint64_t)g10p_fmod(s0) << 0) |
                    ((uint64_t)(!all16 && g10p_is_reg32(s0)) << 2) |
                    ((uint64_t)g10p_fmod(s1) << 3) |
                    ((uint64_t)(!all16 && g10p_is_reg32(s1)) << 5) |
                    ((uint64_t)cf << 6);

      uint64_t raw =
         op | ((uint64_t)(I->fcond & 7) << 6) |
         (I->invert_cond ? BITFIELD64_BIT(10) : 0) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         ((uint64_t)(s1.value & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
         (b4 << 32) | ((uint64_t)(s0.value >> 6) << 42) |
         ((uint64_t)(s1.value >> 6) << 44) | ((uint64_t)(I->nest & 3) << 46);

      g10p_emit(emission, raw, 6);
      return true;
   }

   case AGX_OPCODE_CONVERT: {
      agx_index d = I->dest[0];
      agx_index mode = I->src[0];
      agx_index val = I->src[1];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

      unsigned mode_t = g10p_src_type(I, mode);
      unsigned val_t = g10p_src_type(I, val);

      uint64_t b4 = ((uint64_t)(d.size == AGX_SIZE_32) << 0) |
                    ((uint64_t)g10p_is_reg32(val) << 5) |
                    ((uint64_t)(I->round & 3) << 6);

      uint64_t raw =
         0xbeull | (d.cache ? BITFIELD64_BIT(9) : 0) |
         ((uint64_t)(d.value & 0x3f) << 10) |
         ((uint64_t)(mode.value & 0x3f) << 16) | ((uint64_t)mode_t << 22) |
         ((uint64_t)(val.value & 0x3f) << 24) | ((uint64_t)val_t << 30) |
         (b4 << 32) | ((uint64_t)(d.value >> 6) << 40) |
         ((uint64_t)(mode.value >> 6) << 42) |
         ((uint64_t)(val.value >> 6) << 44);

      g10p_emit(emission, raw, 6);
      return true;
   }

   case AGX_OPCODE_INTL:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS: {
      agx_index d = I->dest[0];
      agx_index s0 = I->src[0];
      bool is_intl = (I->op == AGX_OPCODE_INTL);
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

      unsigned sub = is_intl                        ? 0u
                     : (I->op == AGX_OPCODE_BITREV) ? 1u
                     : (I->op == AGX_OPCODE_POPCOUNT) ? 2u
                                                      : 3u;
      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_v = 0, s1_t = 0;
      bool s1_32 = false;
      if (is_intl) {
         s1_v = I->src[1].value;
         s1_t = g10p_src_type(I, I->src[1]);
         s1_32 = g10p_is_reg32(I->src[1]);
      }

      uint64_t b4 = ((uint64_t)(d.size == AGX_SIZE_32) << 0) |
                    ((uint64_t)g10p_is_reg32(s0) << 1) |
                    ((uint64_t)s1_32 << 2) | ((uint64_t)sub << 6);

      uint64_t raw =
         0x3eull | (d.cache ? BITFIELD64_BIT(9) : 0) |
         ((uint64_t)(d.value & 0x3f) << 10) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         ((uint64_t)(s1_v & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
         (b4 << 32) | ((uint64_t)(d.value >> 6) << 40) |
         ((uint64_t)(s0.value >> 6) << 42) | ((uint64_t)(s1_v >> 6) << 44);

      g10p_emit(emission, raw, 6);
      return true;
   }

   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR: {
      bool is_asr = (I->op == AGX_OPCODE_ASR);
      agx_index d = I->dest[0];
      agx_index s0 = I->src[0];
      agx_index s1 = I->src[1];
      g10p_assert(I, d.type == AGX_INDEX_REGISTER && d.value < 0x100);

      uint8_t op = (I->op == AGX_OPCODE_BFI)     ? 0x2eu
                   : (I->op == AGX_OPCODE_BFEIL) ? 0x6eu
                   : (I->op == AGX_OPCODE_EXTR)  ? 0xaeu
                                                 : 0xeeu;
      unsigned s0_t = g10p_src_type(I, s0);
      unsigned s1_t = g10p_src_type(I, s1);

      uint64_t s2_bits = 0;
      bool s2_32 = false;
      unsigned mask = 0;
      if (!is_asr) {
         agx_index s2 = I->src[2];
         unsigned s2_t = g10p_src_type(I, s2);
         s2_32 = g10p_is_reg32(s2);
         mask = I->bfi_mask & 0x1fu;
         s2_bits = ((uint64_t)(s2.value & 0x3f) << 48) |
                   ((uint64_t)s2_t << 54) | ((uint64_t)(s2.value >> 6) << 62);
      }

      uint64_t b4 = ((uint64_t)(d.size == AGX_SIZE_32) << 0) |
                    ((uint64_t)g10p_is_reg32(s0) << 1) |
                    ((uint64_t)g10p_is_reg32(s1) << 2) |
                    ((uint64_t)s2_32 << 3);

      uint64_t raw =
         (uint64_t)op | (d.cache ? BITFIELD64_BIT(9) : 0) |
         ((uint64_t)(d.value & 0x3f) << 10) |
         ((uint64_t)(s0.value & 0x3f) << 16) | ((uint64_t)s0_t << 22) |
         ((uint64_t)(s1.value & 0x3f) << 24) | ((uint64_t)s1_t << 30) |
         (b4 << 32) | ((uint64_t)mask << 40) |
         ((uint64_t)(d.value >> 6) << 56) | ((uint64_t)(s0.value >> 6) << 58) |
         ((uint64_t)(s1.value >> 6) << 60) | s2_bits;

      g10p_emit_kind1_8(emission, raw);
      return true;
   }

   case AGX_OPCODE_MEMORY_BARRIER:
   case AGX_OPCODE_MEMORY_BARRIER_2:
   case AGX_OPCODE_MEMORY_BARRIER_3:
   case AGX_OPCODE_DEVICE_BARRIER_1:
   case AGX_OPCODE_DEVICE_BARRIER_2:
   case AGX_OPCODE_UNKNOWN_BARRIER_1:
   case AGX_OPCODE_UNKNOWN_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_1:
   case AGX_OPCODE_IMAGE_BARRIER_2:
   case AGX_OPCODE_IMAGE_BARRIER_3:
   case AGX_OPCODE_IMAGE_BARRIER_4:
   case AGX_OPCODE_FLUSH_MEMORY_TO_TEXTURE: {
      uint64_t exact = agx_opcodes_info[I->op].encoding.exact;
      unsigned a = (exact >> 10) & 3u;
      unsigned b = (exact >> 8) & 3u;
      unsigned c = (exact >> 12) & 0xfu;
      unsigned c_g10p = (c == 10 || c == 4) ? 2u : 1u;

      uint16_t raw = 0x75u | (b << 8) | (a << 10) | (c_g10p << 12);
      g10p_emit(emission, raw, 2);
      return true;
   }

   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_ST_TILE: {
      bool load = (I->op == AGX_OPCODE_LD_TILE);
      agx_index reg = load ? I->dest[0] : I->src[0];
      agx_index sample_index = load ? I->src[0] : I->src[1];
      agx_index coords = load ? I->src[1] : I->src[2];

      /* On G10P, the tile register field is 6 bits (r0-r31 halves only) and
       * byte 5 (bits 40-47) is always 0 (docs/G10-TILE-STORES.md section 1/6).
       */
      g10p_assert(I, reg.type == AGX_INDEX_REGISTER && reg.value < 64);
      g10p_assert(I, reg.size != AGX_SIZE_32 || (reg.value & 1) == 0);
      g10p_assert(I, I->format < 16 && I->format != AGX_FORMAT_F16);
      g10p_assert(I, I->mask < 0x10 && I->pixel_offset < 64);
      g10p_assert(I, sample_index.type == AGX_INDEX_IMMEDIATE &&
                        sample_index.value < 0x100);
      g10p_assert(I, I->explicit_coords == (coords.type == AGX_INDEX_REGISTER));

      unsigned C = I->explicit_coords ? coords.value : 0;
      uint64_t raw =
         (load ? 0x79ull : 0x09ull) | ((uint64_t)(I->format & 7) << 7) |
         ((uint64_t)(reg.value & 0x3f) << 10) |
         ((uint64_t)(C & 0xf) << 16) |
         ((uint64_t)(I->pixel_offset & 0xf) << 20) |
         ((uint64_t)(I->pixel_offset >> 4) << 32) |
         ((uint64_t)(C >> 4) << 36) |
         ((uint64_t)(I->format >> 3) << 48) |
         ((reg.size == AGX_SIZE_32) ? BITFIELD64_BIT(49) : 0) |
         (I->explicit_coords ? BITFIELD64_BIT(50) : 0) |
         (load ? BITFIELD64_BIT(51) : 0) | ((uint64_t)I->mask << 52) |
         ((uint64_t)sample_index.value << 56);

      g10p_emit(emission, raw, 8);
      return true;
   }

   case AGX_OPCODE_IMAGE_WRITE: {
      agx_index data = I->src[0];
      agx_index coords = I->src[1];
      agx_index lod = I->src[2];
      agx_index tex_base = I->src[3];
      agx_index tex_idx = I->src[4];

      g10p_assert(I, data.type == AGX_INDEX_REGISTER &&
                        data.size == AGX_SIZE_32 && data.value < 0x100);
      g10p_assert(I, coords.type == AGX_INDEX_REGISTER &&
                        coords.size == AGX_SIZE_32 && coords.value < 0x100);
      g10p_assert(I, lod.type == AGX_INDEX_IMMEDIATE && lod.value == 0);
      g10p_assert(I, tex_base.type == AGX_INDEX_IMMEDIATE &&
                        tex_base.value == 0);
      g10p_assert(I, tex_idx.type == AGX_INDEX_IMMEDIATE &&
                        tex_idx.value < 0x80);

      unsigned coherency = I->coherent ? 0xfu : 0x9u;
      bool three = I->dim == AGX_DIM_3D || g10p_dim_is_array(I->dim);
      unsigned R = data.value;
      unsigned C = coords.value;
      unsigned T = tex_idx.value;

      uint64_t raw =
         0x31ull | (three ? 0x80ull : 0ull) |
         ((uint64_t)g10p_tex_dims[I->dim] << 8) |
         ((uint64_t)(R & 0x3f) << 10) | ((uint64_t)(C & 0xf) << 16) |
         ((uint64_t)(T & 0xf) << 20) | (0x09ull << 24) |
         ((uint64_t)(T >> 4) << 32) | ((uint64_t)(C >> 4) << 36) |
         ((uint64_t)(R >> 6) << 40) | ((uint64_t)coherency << 44) |
         ((uint64_t)I->dim << 48);

      if (three) {
         uint16_t raw2 = (R >> 6) | ((C >> 6) << 2) | (3u << 4);
         raw |= BITFIELD64_BIT(63);
         g10p_emit(emission, raw, 8);
         g10p_emit(emission, raw2, 2);
      } else {
         g10p_emit(emission, raw, 8);
      }
      return true;
   }

   case AGX_OPCODE_STOP: {
      /* On G10P compute/kernel shaders, emit Apple's 4-byte no_var terminator
       * (0x80000141) before stop (0x0108); without it, a preceding pop_exec
       * lets execution fall past stop into the guard page.
       */
      if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_KERNEL)
         g10p_emit(emission, 0x80000141u, 4);

      g10p_emit(emission, 0x0108u, 2);
      return true;
   }

   default:
      return false;
   }
}
