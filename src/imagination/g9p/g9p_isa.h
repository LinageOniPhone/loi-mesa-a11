/* SPDX-License-Identifier: MIT */
/*
 * USC instruction encoders for the Apple A10 GPU's shader ISA
 * (applegpu_g9p). Each instruction is a run of 16-bit words; bit 8 of a word
 * means another word follows. The encodings are the ones decoded and tested
 * on hardware in the A10 notes' ISA.md (g9p/README.md; its tools/isa/g9p.py is the
 * reference assembler these mirror).
 *
 * Registers are 32-bit; how many a thread has is set by the CDM kernel
 * record (G9P_CDM_KERNEL_REGS). At entry r0 holds the thread's index in its
 * workgroup.
 */
#ifndef G9P_ISA_H
#define G9P_ISA_H

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include "util/ralloc.h"

#define G9P_INITIAL_CODE_WORDS 65536

struct g9p_code {
   uint16_t *w;
   unsigned capacity;
   void *alloc_ctx;
   const char *error;
   /* Small generated graphics helpers are calloc/free objects, not ralloc
    * objects. Preserve their inline storage and lifetime. Compiler programs
    * grow beyond this initial storage under alloc_ctx. */
   uint16_t initial_w[G9P_INITIAL_CODE_WORDS];
   uint16_t failed_patch;
   unsigned n;
   /* a fragment shader: registers in the other bank, see g9p_w0() */
   bool fragment;
   /* registers above r31 ("homes") in the fragment bank (bank 0) while the code's own stay in bank 1: A9 compute
    * (g9p_mov_to_high()) */
   bool high_bank0;
   /* A9 compute: Apple's A9 mask-stack rule, the stack register's last-read bit only on the program's
    * last stack operation (g9p_pop()), not on every pop (g9p_pop_levels()) */
   bool a9_stack;
   /* the code pushes onto the mask stack (needs g9p_push_init()) */
   bool uses_stack;
};

/*
 * Register bank. Compute and vertex code (Apple's too) names its registers
 * with W0 bits 11-13 and W1 bit 9 set (3199 03dd, 1199 03dd, 399e 03dd);
 * fragment code, whose iterates, immediates and colour output live in the
 * other bank, with them clear (0199 01dd, 019e 01dd). Mixing the two in a
 * fragment shader reads and writes registers nothing else sees (ISA.md
 * "Fragment register bank"). The mask stack follows (g9p_st_dst()).
 */
static inline uint16_t
g9p_w0(const struct g9p_code *c, uint16_t w0)
{
   return c->fragment ? w0 & ~0x3800 : w0;
}

static inline uint16_t
g9p_dst(const struct g9p_code *c, unsigned r)
{
   return (c->fragment ? 0x0100 : 0x0300) | 2 * r;
}

static inline void
g9p_emit(struct g9p_code *c, const uint16_t *w, unsigned count)
{
   if (c->error) return;
   if (!c->w) {
      c->w = c->initial_w;
      c->capacity = G9P_INITIAL_CODE_WORDS;
   }
   /* Signed 32-bit byte-relative jumps and unsigned byte code_size. */
   if (count > INT_MAX / 2u - c->n) {
      c->error = "program exceeds the 32-bit jump-offset range";
      return;
   }
   if (count > c->capacity - c->n) {
      unsigned capacity = c->capacity;
      while (capacity < c->n + count)
         capacity = capacity > INT_MAX / 4u ? INT_MAX / 2u : capacity * 2;
      if (!c->alloc_ctx) {
         c->error = "generated helper exceeds inline code storage";
         return;
      }
      uint16_t *w = reralloc(c->alloc_ctx, c->w == c->initial_w ? NULL : c->w,
                            uint16_t, capacity);
      if (!w) {
         c->error = "allocation failure growing program code";
         return;
      }
      if (c->w == c->initial_w)
         memcpy(w, c->w, c->n * sizeof(*w));
      c->w = w;
      c->capacity = capacity;
   }
   memcpy(c->w + c->n, w, count * sizeof(*w));
   c->n += count;
}

/* Patches retain word indices, never pointers across an emit/reallocation.
 * A failed append must not turn its following patch into an out-of-bounds
 * write. The compile reports error before exporting code. */
static inline uint16_t *
g9p_code_word(struct g9p_code *c, unsigned at)
{
   if (c->error) return &c->failed_patch;
   if (at >= c->n) {
      c->error = "program back-patch outside emitted code";
      return &c->failed_patch;
   }
   return &c->w[at];
}

#define G9P_EMIT(c, ...)                                     \
   do {                                                      \
      const uint16_t _w[] = { __VA_ARGS__ };                 \
      g9p_emit((c), _w, sizeof(_w) / sizeof(_w[0]));         \
   } while (0)

/* Two-source ALU opcodes (ISA.md "Loads and two-source ALU") */
#define G9P_IADD 0xa1
#define G9P_IMUL 0xa2
#define G9P_ISUB 0xa5
#define G9P_AND  0xc8
#define G9P_OR   0xce
#define G9P_XOR  0xc6

/* Memory access sizes: W0 bits 11-15 of loads and stores */
#define G9P_SIZE_U8  1
#define G9P_SIZE_U16 2
#define G9P_SIZE_U32 4
#define G9P_SIZE_2X32 5

/*
 * Program entry: compares the thread count in the common store (uniform
 * half @count_half, i.e. dword @count_half / 2, both halves = threads per
 * group) with r0 and disables the lanes past it.
 */
extern bool g5p_usc_g4p;

/*
 * @common: the kernel's record has a common store (threadgroup words: it reads the workgroup ID or threadgroup
 * memory). The A8 clears bit 15 of the second word then: AGXMetalA8's 25 kernels have 8189 (+8 per buffer)
 * under common size 0 (k_store_one, k_atomic) and 0189.. under common size 1 or more (the other 23)
 */
static inline void
g9p_prologue(struct g9p_code *c, unsigned count_half, bool common)
{
   const unsigned low = count_half & 63;
   const unsigned group = count_half >> 6;
   G9P_EMIT(c, 0x1181, ((g5p_usc_g4p && common) ? 0x0181 : 0x8181) | 2 * low,
            0x4100 | group << 1, 0xacb7);
}

/*
 * The execution-mask stack register @st as destination (W1) and source
 * (W2): in compute and vertex code r@st; in fragment code, like Apple's
 * (01c8 010d 011a 86d0), the upper half of r@st in the fragment bank
 */
static inline uint16_t
g9p_st_dst(const struct g9p_code *c, unsigned st)
{
   return c->fragment ? 0x0100 | (2 * st + 1) : 0x0300 | 2 * st;
}

static inline uint16_t
g9p_st_src(const struct g9p_code *c, unsigned st)
{
   return c->fragment ? 0x0100 | (2 * st + 1) << 1 : 0x0100 | st << 2;
}

/* Start the execution-mask stack in register @st (first one after ours) */
static inline void
g9p_push_init(struct g9p_code *c, unsigned st)
{
   G9P_EMIT(c, 0x01c8, g9p_st_dst(c, st), 0x0101, 0x0120, 0x46d1);
}

/* Pop the mask stack before the end */
static inline void
g9p_pop(struct g9p_code *c, unsigned st)
{
   G9P_EMIT(c, g9p_w0(c, 0x21c8), g9p_st_dst(c, st), 0x0080 | g9p_st_src(c, st), 0x46d2);
}

/*
 * End of program: a jump to the end word, which must start the next 64-byte
 * block after `c000` padding (an `8000` right after the jump hangs the GPU
 * intermittently).
 */
static inline void
g9p_end(struct g9p_code *c)
{
   unsigned jump = 2 * c->n;
   unsigned end = (jump + 6 + 63) / 64 * 64;

   G9P_EMIT(c, 0x0100, 0x0100 | (end - jump), 0x0000);
   while (!c->error && 2 * c->n < end)
      G9P_EMIT(c, 0xc000);
   G9P_EMIT(c, 0x8000);
   while (!c->error && c->n % 32)
      G9P_EMIT(c, 0xc000);
}

/* dst = imm (32-bit) */
static inline void
g9p_mov_imm(struct g9p_code *c, unsigned dst, uint32_t imm)
{
   uint16_t w0 = 0x0198 | ((imm >> 9) & 1) << 13;
   uint16_t w2 = 0x0101 | (imm & 0x3f) << 1;
   uint16_t w3 = 0x0120 | ((imm >> 6) & 7) << 1 | ((imm >> 10) & 1) << 4 |
                 ((imm >> 14) & 1) << 6 | ((imm >> 15) & 1) << 7 |
                 ((imm >> 11) & 7) << 12;

   if (imm >> 16) {
      w3 |= 1 | ((imm >> 24) & 1) << 15;
      G9P_EMIT(c, w0, g9p_dst(c, dst), w2, w3,
               0x0100 | ((imm >> 16) & 0xff) | ((imm >> 25) & 0x7f) << 9,
               0x0154, 0x0038);
   } else {
      G9P_EMIT(c, w0, g9p_dst(c, dst), w2, w3, 0x0154,
               0x0038);
   }
}

/*
 * Word fields, named for the encoders below: W0 holds the class byte, the continuation bit 8 and, outside fragment
 * code (g9p_w0()), the register-bank bits of sources B (bit 12) and A (bit 13); a destination word (g9p_dst())
 * the half index, the continuation and the bank bit 9; a source word (g9p_srcs()) source A's register at bit 2
 * and B's at bit 10, each with its last-read bit (7 and 15). A register source above r31 sets the source word's
 * bit 0 and puts r >> 5 in an extension word (A at bit 1, B at bit 9).
 */
#define G9P_CONT           0x0100
#define G9P_W0_SRC_B_BANK1 0x1000
#define G9P_W0_SRC_A_BANK1 0x2000
#define G9P_W1_BANK1       0x0200
#define G9P_CLASS_ALU2     0x99 /* g9p_alu2()'s class: two register sources */
#define G9P_W0_ALU2        (G9P_CLASS_ALU2 | G9P_CONT | G9P_W0_SRC_A_BANK1 | G9P_W0_SRC_B_BANK1)
#define G9P_SRC_A_SHIFT    2
#define G9P_SRC_B_SHIFT    10
#define G9P_SRCS_EXT       0x0001
#define G9P_EXT_A_SHIFT    1
#define G9P_EXT_B_SHIFT    9

/* Two register sources; @kill marks both as last use */
static inline uint16_t
g9p_srcs(unsigned a, unsigned b, bool kill)
{
   return 0x0100 | a << 2 | b << 10 | (kill ? 0x8080 : 0);
}

/* dst = a OP b */
static inline void
g9p_alu2(struct g9p_code *c, unsigned op, unsigned dst, unsigned a, unsigned b,
         bool kill)
{
   G9P_EMIT(c, g9p_w0(c, 0x3199), g9p_dst(c, dst), g9p_srcs(a, b, kill), op);
}

/*
 * Fragment registers above r31 (Apple's compiler uses up to r101 in fragment
 * code): as a destination the usual 0x0100 | 2r; as a source the operand
 * word's 5-bit fields hold r & 31, bit 0 is set, and an extension word after
 * it holds r >> 5 (first operand at bit 1, second at bit 9), as for uniform
 * operands. Tested with pvr-tri (r40, r77, r100: ISA.md "Registers above
 * r31"). The compiler parks NIR registers there ("homes") and moves them
 * with OR, which copies any bit pattern.
 */
/*
 * A9 compute (c->high_bank0): its registers r0-r31 are in bank 1 (W0 bits 11-13, W1 bit 9), but the
 * registers above r31 are bank 0's, as in Apple's A9 kernels:
 * examined kernels write bank 0 up to r60 and bank 1 up to r2 or r7, and declare 64
 * registers (__GPU_METADATA r.0.0), so the count covers bank 0. The kernel's register allocation comes
 * from it (CDM K0 bits 12+ = ceil(regs / 4), AGXMetalA9 ComputeProgramVariant 0x207d2c4b0 -> +0x9b8;
 * DOUTU temps (regs & ~3) << 1, EncodeComputePDSProgram 0x207d1ea4c). Homes in bank 1 above r31
 * read wrong values on every lane of a 69-register kernel and lost the GPU; that bank 1
 * holds only 32, as in vertex code, is inferred. A home move keeps its low side in the code's bank and
 * its high side in bank 0, the fragment form above (validated at r40/r77/r100 on the A9): an operand's
 * header bit and the destination's W1 bit 9 name each side's bank.
 */
/* A9 compute (high_bank0): bank-0 homes up to r239. Above r127 the destination's half-index bit 8 is W0 bit 9
 * (header bit 1), as in Apple's A9 code (moves to r127 and r128 differ in that bit and the half index; a
 * move to r218 with bank-1 sources sets it too). */
#define G9P_W0_DST_HALF_BIT8 0x0200 /* the destination half index's bit 8 */
static inline void
g9p_mov_to_high(struct g9p_code *c, unsigned hi, unsigned src)
{
   assert(src < 32 && hi < (c->high_bank0 ? 240u : 128u));
   G9P_EMIT(c, g9p_w0(c, G9P_W0_ALU2) | (c->high_bank0 && hi >= 128 ? G9P_W0_DST_HALF_BIT8 : 0),
            c->high_bank0 ? G9P_CONT | ((2 * hi) & 0xff) : g9p_dst(c, hi),
            g9p_srcs(src, src, false), G9P_OR);
}

static inline void
g9p_mov_from_high(struct g9p_code *c, unsigned dst, unsigned hi)
{
   assert(dst < 32 && hi < (c->high_bank0 ? 240u : 128u));
   /* Three-bit source extensions (hi >> 5 in the fourth word), as Apple's A9 compute reads r182;
    * on A9 compute (high_bank0) both sources are bank 0's. */
   G9P_EMIT(c, g9p_w0(c, G9P_W0_ALU2) & ~(c->high_bank0 ? G9P_W0_SRC_A_BANK1 | G9P_W0_SRC_B_BANK1 : 0),
            g9p_dst(c, dst), g9p_srcs(hi & 31, hi & 31, false) | G9P_SRCS_EXT,
            G9P_CONT | (hi >> 5) << G9P_EXT_A_SHIFT | (hi >> 5) << G9P_EXT_B_SHIFT, G9P_OR);
}

/* dst = src + imm, 0 <= imm < 64 */
static inline void
g9p_add_imm(struct g9p_code *c, unsigned dst, unsigned src, unsigned imm)
{
   assert(imm < 0x40);
   /* this form's source reaches r15 outside fragment code: a move, then */
   if (src >= 16 && !c->fragment) {
      assert(imm == 0);
      G9P_EMIT(c, g9p_w0(c, 0x3199), g9p_dst(c, dst), g9p_srcs(src, src, false), G9P_OR);
      return;
   }
   G9P_EMIT(c, g9p_w0(c, 0x1199), g9p_dst(c, dst), 0x0101 | imm << 1 | src << 10, 0x0120,
            0x09a1, 0x0070);
}

/*
 * dst = threadgroup memory word @word (the workgroup ID is in words 0-2,
 * written by the kernel task's PDS program); follow with g9p_wait().
 */
static inline void
g9p_tg_load(struct g9p_code *c, unsigned dst, unsigned word)
{
   if (g5p_usc_g4p && !c->fragment) {
      /*
       * The A8's load of threadgroup word 0, where the kernel task's PDS writes the workgroup ID: AGXMetalA8's
       * every ID-reading kernel starts with it (k_store_const/tid 1516 0004 into r2, k_threadgroup 1516 0002
       * into r1; then 004d). Only offset 0 has a captured form; a read of y or z is refused by name.
       */
      if (word) {
         if (!c->error)
            c->error = "A8: a workgroup-ID y/z read (only the threadgroup word-0 load is captured)";
         return;
      }
      G9P_EMIT(c, 0x1516, 2 * dst);
      return;
   }
   G9P_EMIT(c, 0x2314, 0x0100 | 2 * dst, 0x8100 | (word & 0xff),
            0x0200 | (word >> 8));
}

/*
 * Threadgroup-memory access (g9p_tg_load()'s class), Apple's A9 compiler's forms: W0 the class byte, the load's
 * bank bits (g9p_mem_at()) and the access size at bit 11 (G9P_SIZE_*); W1 the data register's half, the store
 * bit and the index register's half at bit 9; then the word offset. With no index it takes two words, W2 with
 * G9P_SHARED_OFFSET and the offset's low byte, W3 with G9P_SHARED_OFFSET_HIGH and its high bits; after an index,
 * W2 adds G9P_SHARED_INDEXED and holds an offset below 256 alone, a larger one in the same two-word layout without
 * G9P_SHARED_OFFSET_HIGH. Those three bits are named by their observed roles.
 */
#define G9P_CLASS_SHARED       0x14
#define G9P_MEM_W0_BANKS       0x0300
#define G9P_SIZE_SHIFT         11
#define G9P_SIZE_4X32          7
#define G9P_MEM_STORE          0x0080
#define G9P_MEM_INDEX_SHIFT    9
#define G9P_SHARED_OFFSET      0x8000
#define G9P_SHARED_INDEXED     0x0800
#define G9P_SHARED_OFFSET_HIGH 0x0200
static inline void
g9p_shared_access(struct g9p_code *c, unsigned size, bool store, unsigned reg, unsigned word, int index_half)
{
   const uint16_t w0 = size << G9P_SIZE_SHIFT | G9P_MEM_W0_BANKS | G9P_CLASS_SHARED;
   uint16_t w1 = G9P_CONT | (store ? G9P_MEM_STORE : 0) | 2 * reg;

   if (index_half < 0) {
      G9P_EMIT(c, w0, w1, G9P_SHARED_OFFSET | G9P_CONT | (word & 255), G9P_SHARED_OFFSET_HIGH | (word >> 8));
      return;
   }
   w1 |= (unsigned)index_half << G9P_MEM_INDEX_SHIFT;
   if (word < 256)
      G9P_EMIT(c, w0, w1, G9P_SHARED_OFFSET | G9P_SHARED_INDEXED | word);
   else
      G9P_EMIT(c, w0, w1, G9P_SHARED_OFFSET | G9P_SHARED_INDEXED | G9P_CONT | (word & 255), word >> 8);
}

/*
 * A shared-memory index after its shift, as Apple's A9 compiler emits it: r[@dst] = 0 + r[@src], an integer add
 * of the literal 0 (g9p_add_imm()'s literal form) in g9p_addr()'s class, with @shift in g9p_addr()'s shift field.
 * G9P_INDEX_SHIFT_CTL is named by its observed role (seen in this form only).
 */
#define G9P_CLASS_ADDR      0x89 /* g9p_addr()'s class */
#define G9P_SRC_A_IMM       0x0001 /* source A is a literal, its value from bit 1 (g9p_add_imm()) */
#define G9P_IMM_SHORT       0x0020 /* g9p_add_imm()'s short-literal word */
#define G9P_INDEX_SHIFT_CTL 0x0e00
#define G9P_ADDR_SHIFT_BIT  13 /* g9p_addr()'s shift field */
static inline void
g9p_shared_index(struct g9p_code *c, unsigned dst, unsigned src, unsigned shift)
{
   G9P_EMIT(c, G9P_CLASS_ADDR | G9P_CONT | G9P_W0_SRC_B_BANK1, G9P_CONT | G9P_W1_BANK1 | 2 * dst,
            G9P_SRC_A_IMM | G9P_CONT | src << G9P_SRC_B_SHIFT, G9P_CONT | G9P_IMM_SHORT,
            G9P_CONT | G9P_INDEX_SHIFT_CTL | G9P_IADD, shift << G9P_ADDR_SHIFT_BIT);
}

/*
 * dst = flat varying component @comp (4 per varying in the DOUTI program's
 * order), the provoking vertex's value bit for bit; follow with g9p_wait().
 */
static inline void
g9p_flat_load(struct g9p_code *c, unsigned dst, unsigned comp)
{
   const unsigned at = 4 * comp + 2;

   G9P_EMIT(c, 0x2314, 0x0100 | 2 * dst, 0x0100 | (at & 0xff), 0x0200 | (at >> 8));
}

/* Wait for outstanding loads */
static inline void
g9p_wait(struct g9p_code *c)
{
   G9P_EMIT(c, 0x004d);
}

/*
 * r[dst]:r[dst+1] = buffer base + (r[idx] << shift); the base is the
 * uniform at common-store dword @base_dword. @shift 0 takes @idx as a byte
 * offset.
 */
static inline void
g9p_addr(struct g9p_code *c, unsigned dst, unsigned base_dword, unsigned idx,
         unsigned shift, bool kill)
{
   if (g5p_usc_g4p && !c->fragment && !shift) {
      /*
       * The A8 has no 64-bit add of a uniform pair: AGXMetalA8 (k_store_tid, iPod touch 6 capture, USC heap 0x1ec0;
       * also 0x1700) forms base + offset from 32-bit adds:
       *   9911 0203 8585 4100 00a1   r1 = s1 + r1            (the offset's high word; ours is 32-bit: s1 alone)
       *   9d11 0403 0101 4100 00a5   r2 = carry(s0 + r0)     the carry is the result's HIGH half, r2.hi
       *   9931 0203 8b84 08a1        r1 = r1 + r2.hi         register A and B (header 0x31), B = half 2t + 1
       *   9911 0003 8181 4100 00a1   r0 = s0 + r0
       * Our offset is a 32-bit byte offset, so the high word starts as s1 alone, moved with Apple's common-store
       * move (98 01 DD 03 85 01 00 41 54 01 38 00, the base-only address of the same capture). Order: the carry
       * into r[dst + 1], s1 into r[dst], r[dst + 1] = r[dst] + r[dst + 1].hi, then the low add, which reads the
       * offset last. Adding the carry's low half (half 2t, the previous form) put s0[31:16] into the high word: on
       * the device, stores landed at 0x11_00100000 for 0x1_00100000. The A9 form below
       * (1189 .. 01a1 0600) faults on the A8.
       */
      const unsigned u = base_dword, hi = dst + 1;
      const uint16_t u_ext = 0x4100 | ((u >> 5) & 7) << 1, u1_ext = 0x4100 | (((u + 1) >> 5) & 7) << 1;
      if (idx == dst || idx == hi) {
         c->error = "A8 address build: the offset register is in the destination pair";
         return;
      }
      G9P_EMIT(c, 0x119d, g9p_dst(c, hi), 0x0101 | (u & 31) << 2 | idx << 10, u_ext, 0x00a5);
      G9P_EMIT(c, 0x0198, g9p_dst(c, dst), 0x0181 | ((u + 1) & 31) << 2, u1_ext, 0x0154, 0x0038);
      G9P_EMIT(c, 0x3199, g9p_dst(c, hi), (0x81 | (2 * hi + 1) << 1) << 8 | 0x80 | (2 * dst) << 1, 0x08a1);
      G9P_EMIT(c, 0x1199, g9p_dst(c, dst), 0x0181 | (u & 31) << 2 | idx << 10 | (kill ? 0x8000 : 0), u_ext,
               G9P_IADD);
      return;
   }
   /* fragment shaders: W0 bit 13 is U(256) up and the 3-bit extension wraps, as in g9p_mov_uniform() */
   G9P_EMIT(c, g9p_w0(c, 0x1189) | (c->fragment ? (base_dword >> 8) << 13 : 0), g9p_dst(c, dst),
            (kill ? 0x8000 : 0) | (1 | idx << 2) << 8 | 0x81 | 4 * (base_dword & 31),
            0x4100 | ((base_dword >> 5) & 7) << 1, 0x01a1, 0x0600 | shift << 13);
}

/*
 * Load (store) @size bytes at address pair r[pair] into (from) r[reg]. W0
 * bits 8-9 are the load's bank bits: fragment code clears them (Apple's
 * fragment loads are 2012/3812 where compute has 2312, probes/fsload.metal)
 */
/* the A8 (set by the device for the A8's G5P path, g5p_usc.c) */
extern bool g5p_usc_g4p;

static inline void
g9p_mem_at(struct g9p_code *c, bool store, unsigned size, unsigned reg,
           unsigned pair)
{
   if (g5p_usc_g4p && !c->fragment) {
      /*
       * The A8's compute load/store (AGXMetalA8's output, iPod touch 6 capture, every load and store of the
       * 25 kernels): W0 size << 11 | 0x0510; W1 0x0500 | data register << 1; W2 the address pair's first
       * register << 1 | 0x0100, with 0x8000 for a store; W3 0x0020, 0x4000 for a store. k_store_one's store
       * of r2 to [r0:r1] is 2510 0504 8100 4020. The A9 form (2310, store bit 7 in W1, 8800) stores nothing
       * on the A8 (Mesa's k_store_lid completes inside Apple's job without a store).
       */
      G9P_EMIT(c, size << 11 | 0x0510, 0x0500 | reg << 1, (store ? 0x8100 : 0x0100) | pair << 1,
               store ? 0x4020 : 0x0020);
      return;
   }
   G9P_EMIT(c, size << 11 | (c->fragment ? 0x0010 : 0x0310),
            (1 | pair << 2) << 8 | (store ? 0x80 : 0) | reg << 1, 0x8800);
}

/*
 * A fragment shader's load of @size bytes at address pair r[pair] into r[reg]: the A9's fragment
 * storage-buffer load (g5p_usc_address_load(), class 0x10 with the bank bits, two words, the pair
 * without the low bit and no 8800 word, as the fragment store g9p_compile.c emit_mem() uses). The
 * three-word compute form read zeros in fragment code and 0x0010 hung (ISA.md "Fragment uniforms
 * and loads"). Follow with g9p_wait().
 */
static inline void
g9p_fs_load(struct g9p_code *c, unsigned size, unsigned reg, unsigned pair)
{
   G9P_EMIT(c, size << 11 | 0x0310, pair << 10 | reg << 1);
}

/* Float ops of the two-source form; bit 14 negates the second source */
#define G9P_FADD 0x44
#define G9P_FMUL 0x48
#define G9P_NEG_B 0x4000
/* Arithmetic shift right, two-source form */
#define G9P_ISHR 0xfc

/* Compare conditions (integer: ISA.md "Control flow"; float: "fops") */
#define G9P_ULT 0xb6
#define G9P_UGT 0xb7
#define G9P_EQ  0xbd
#define G9P_SLT 0xbe
#define G9P_SGT 0xbf
#define G9P_FLT 0x59
#define G9P_FGT 0x5d
#define G9P_FEQ 0x55

/*
 * dst = common-store dword @u (a uniform operand, Apple's 0x81 | u << 2 with
 * the high bits in the extension word 0x4100 | (u >> 5) << 1) + r[zero]: a
 * move from the common store (probes/fsuni*.metal)
 */
/*
 * dst = common-store dword @u OP r[b], the uniform as the first operand (Apple's vertex
 * code: 1199 dst 81uu 41xx op, e.g. FADD 0x44)
 */
static inline void
g9p_alu2_uniform(struct g9p_code *c, unsigned op, unsigned dst, unsigned u, unsigned b)
{
   G9P_EMIT(c, c->fragment ? g9p_w0(c, 0x3199) | (u >> 8) << 13 : 0x1199, g9p_dst(c, dst),
            0x0181 | (u & 31) << 2 | b << 10, 0x4100 | ((u >> 5) & 7) << 1, op);
}

static inline void
g9p_mov_uniform(struct g9p_code *c, unsigned dst, unsigned u, unsigned zero)
{
   /* vertex shaders: 1199, the shared operand form of Apple's vertex iadd (PR #6, v_iadd_k) */
   /* fragment shaders: W0 bit 13 is U(256) up (Apple's 2199; its extension wraps) */
   G9P_EMIT(c, c->fragment ? g9p_w0(c, 0x3199) | (u >> 8) << 13 : 0x1199, g9p_dst(c, dst),
            0x0181 | (u & 31) << 2 | zero << 10, 0x4100 | ((u >> 5) & 7) << 1, G9P_IADD);
}

/*
 * dst = a * b + c. The third operand word is 0x0100 | c << 2; bit 7 is its
 * last-use (kill) flag, as in g9p_srcs(), and must stay clear while c is
 * read again later
 */
static inline void
g9p_ffma(struct g9p_code *c, unsigned dst, unsigned a, unsigned b, unsigned cc)
{
   G9P_EMIT(c, g9p_w0(c, 0x399e), g9p_dst(c, dst), g9p_srcs(a, b, false), 0x0100 | cc << 2,
            0x004c);
}

/*
 * Float unary ops (2198 03dd 01ss 00op, W0 219c without last-use bit):
 * floor 0x40, rcp 0x80, rsqrt 0x81, log2 0x84, exp2 0x85; 0x82 and 0x86
 * are the two steps of sin/cos (see g9p_compile.c). Checked on hardware
 * against the host's math (ISA.md "Transcendentals").
 */
#define G9P_FFLOOR 0x40
#define G9P_FRCP   0x80
#define G9P_FRSQ   0x81
#define G9P_FSIN1  0x82
#define G9P_FLOG2  0x84
#define G9P_FEXP2  0x85
#define G9P_FSIN2  0x86

static inline void
g9p_funary(struct g9p_code *c, unsigned op, unsigned dst, unsigned src)
{
   G9P_EMIT(c, g9p_w0(c, 0x219c), g9p_dst(c, dst), 0x0100 | src << 2, op);
}

/*
 * Unary conversions: u2f 0x14, i2f 0x16 (to float, W4 0x0468), f2u 0x10,
 * f2i 0x12 (to integer, W4 0x0460).
 */
#define G9P_U2F 0x14
#define G9P_I2F 0x16
#define G9P_F2U 0x10
#define G9P_F2I 0x12

static inline void
g9p_convert(struct g9p_code *c, unsigned dst, unsigned src, unsigned op)
{
   G9P_EMIT(c, g9p_w0(c, 0x1199), g9p_dst(c, dst), 0x0101 | op | src << 10, 0x0120,
            (op & 4) ? 0x0468 : 0x0460);
}

/*
 * dst = a << n (left) or a >> n (logical), n a literal: the A8's shifts (AGXMetalA8 k_store_const/tid,
 * k_threadgroup, k_iadd: 119a 8300 8101 0120 0105 0120 14f0 is r0 = r0 << 2, 519e 0302 0101 0120 013d 0120
 * 14f4 is r1 = r0 >> 30). Apple never shifts by a register on the A8; its left shift sets W1 bit 15.
 */
static inline void
g9p_shift_imm(struct g9p_code *c, unsigned dst, unsigned a, unsigned n, bool right)
{
   G9P_EMIT(c, right ? 0x519e : 0x119a, (right ? 0 : 0x8000) | g9p_dst(c, dst), 0x0101 | a << 10, 0x0120,
            0x0101 | (n & 31) << 1, 0x0120, right ? 0x14f4 : 0x14f0);
}

/* dst = a << b (left) or a >> b (logical), b a register */
static inline void
g9p_shift(struct g9p_code *c, unsigned dst, unsigned a, unsigned b, bool right)
{
   G9P_EMIT(c, g9p_w0(c, 0x199e), g9p_dst(c, dst), 0x0101 | a << 10, 0x0120, 0x0100 | b << 2,
            right ? 0x04f4 : 0x04f0);
}

/*
 * Select: dst = cc where (a COND b); g9p_movf() then sets the other lanes.
 * Without last-use bits W0 is 399e.
 */
static inline void
g9p_sel(struct g9p_code *c, unsigned cond, unsigned dst, unsigned a, unsigned b,
        unsigned cc)
{
   G9P_EMIT(c, g9p_w0(c, 0x399e), g9p_dst(c, dst), g9p_srcs(a, b, false), 0x0180 | cc << 2,
            0x6000 | cond);
}

static inline void
g9p_movf(struct g9p_code *c, unsigned dst, unsigned d)
{
   G9P_EMIT(c, g9p_w0(c, 0x21f8), g9p_dst(c, dst), 0x0180 | d << 2, 0x0154, 0x0038);
}

/* The low half of r[@dst] = f16 of f32 r[@src] (Apple's 1189 ... 0b44; src < r16 outside fragments) */
static inline void
g9p_f16_of(struct g9p_code *c, unsigned dst, unsigned src)
{
   G9P_EMIT(c, g9p_w0(c, 0x1189), g9p_dst(c, dst), 0x0101 | src << 10, 0x01a0, 0x0b44, 0x0070);
}

/* Compare a register with an immediate (< 1024), for a following push */
static inline void
g9p_cmp_imm(struct g9p_code *c, unsigned cond, unsigned reg, unsigned imm)
{
   G9P_EMIT(c, g9p_w0(c, 0x1181) | ((imm >> 9) & 1) << 13, 0x0101 | (imm & 0x3f) << 1 | reg << 10,
            0x0120 | ((imm >> 6) & 7) << 1, 0xa100 | cond, 0x0070);
}

/*
 * Compare two registers, for a following push or break: integer conditions
 * (W2 a0cc) or float ones (60cc; Apple's compiler adds a word 0x1000 that
 * negates, for NaN handling).
 */
static inline void
g9p_cmp_reg(struct g9p_code *c, unsigned cond, unsigned a, unsigned b, bool is_float)
{
   G9P_EMIT(c, g9p_w0(c, 0x3181), g9p_srcs(a, b, false), (is_float ? 0x6000 : 0xa000) | cond);
}

/* Mask stack: push (disable the lanes whose compare failed, or passed) */
static inline void
g9p_push_if(struct g9p_code *c, unsigned st, bool invert)
{
   c->uses_stack = true;
   G9P_EMIT(c, g9p_w0(c, 0x21c8), g9p_st_dst(c, st), g9p_st_src(c, st), 0x46d1 | invert << 13);
}

static inline void
g9p_else(struct g9p_code *c, unsigned st)
{
   G9P_EMIT(c, g9p_w0(c, 0x21c8), g9p_st_dst(c, st), g9p_st_src(c, st), 0x46d4);
}

/*
 * Pop @levels. Bit 7 of the source word is the stack register's last-read bit. G9P (A10) sets it on every
 * pop; Apple's A9 compiler sets it only on the program's last stack operation (G5P's fragment port
 * g5p_usc_stack() does the same, and so does Apple's captured divergent loop: the loop's pop leaves
 * the bit clear, the last pop sets it). An intermediate pop that marks the register read for the last time
 * lets the counter go while lanes still wait on it: on A9 compute a loop whose lanes leave at different
 * iterations ((g & 3) + 2 rounds) lost the GPU before any store, while uniform loops ran.
 */
#define G9P_SRC_A_LAST_READ    0x0080
#define G9P_CLASS_STACK        0xc8 /* the mask stack: its register as destination and as source A */
#define G9P_W0_STACK           (G9P_CLASS_STACK | G9P_CONT | G9P_W0_SRC_A_BANK1)
#define G9P_STACK_PUSH         0xd1
#define G9P_STACK_POP          0xd2
#define G9P_STACK_CTL          0x0600 /* set in every stack operation's last word (observed role) */
#define G9P_STACK_LEVELS_SHIFT 14
static inline void
g9p_pop_levels(struct g9p_code *c, unsigned st, unsigned levels)
{
   G9P_EMIT(c, g9p_w0(c, G9P_W0_STACK), g9p_st_dst(c, st),
            (c->a9_stack ? 0 : G9P_SRC_A_LAST_READ) | g9p_st_src(c, st),
            G9P_STACK_CTL | G9P_STACK_POP | levels << G9P_STACK_LEVELS_SHIFT);
}

/* Loops: start (two levels), break the lanes whose compare passed/failed */
static inline void
g9p_loop_begin(struct g9p_code *c, unsigned st)
{
   c->uses_stack = true;
   G9P_EMIT(c, g9p_w0(c, 0x21c8), g9p_st_dst(c, st), g9p_st_src(c, st), 0x86d0);
}

static inline void
g9p_loop_break(struct g9p_code *c, unsigned st, bool when_true)
{
   G9P_EMIT(c, g9p_w0(c, 0x21c8), g9p_st_dst(c, st), g9p_st_src(c, st), 0x86d7 | when_true << 13);
}

/*
 * Jumps: byte offset from the jump instruction, two words of 16 offset bits
 * each. Bit 8 of a word is its continuation flag, so offset bit 8 sits in
 * bit 0 of the first word, which even offsets leave free (ISA.md "Jump
 * offsets": e.g. 968 -> 03c9, -72 -> ffb9 feff). The second word has no free
 * bit: its bit 0 is offset bit 16 (moving bit 24 there made jumps of 64 KB or
 * more land 64 KB off and hang a 185 KB fragment shader), and bit 24 is not
 * stored (offsets stay far below 16 MB).
 */
#define G9P_JMP_ANY  0x0101 /* back to a loop body while any lane is active */
#define G9P_JMP_NONE 0x0900 /* forward when no lane is active */

static inline void
g9p_jump_patch(struct g9p_code *c, unsigned at, int offset)
{
   uint32_t off = (uint32_t)offset;

   *g9p_code_word(c, at + 1) = (off & 0xfefe) | 0x0100 | ((off >> 8) & 1);
   *g9p_code_word(c, at + 2) = (off >> 16) & 0xfeff;
}

static inline unsigned
g9p_jump(struct g9p_code *c, uint16_t op, int offset)
{
   unsigned at = c->n;

   G9P_EMIT(c, op, 0, 0);
   g9p_jump_patch(c, at, offset);
   return at;
}

/* --- Graphics (RENDER.md "Own programs", "Varyings ...") */

/*
 * Vertex output: slot @slot (0-3 the position, then the varyings'
 * components) = r[@reg]. The last output write of a vertex shader takes the
 * end word's place, at the start of a 64-byte block: g9p_end_vertex().
 */
static inline void
g9p_vs_output(struct g9p_code *c, unsigned reg, unsigned slot)
{
   G9P_EMIT(c, 0x151e, 0x0100 | 2 * reg, slot);
}

static inline void
g9p_end_vertex(struct g9p_code *c, unsigned reg, unsigned slot)
{
   unsigned jump = 2 * c->n;
   unsigned end = (jump + 6 + 63) / 64 * 64;

   G9P_EMIT(c, 0x0100, 0x0100 | (end - jump), 0x0000);
   while (!c->error && 2 * c->n < end)
      G9P_EMIT(c, 0xc000);
   G9P_EMIT(c, 0x155e, 0xc100 | 2 * reg, slot);
   while (!c->error && c->n % 32)
      G9P_EMIT(c, 0x0000);
}

/* The end alone: a vertex shader that stores to memory (Apple's, xfb1.metal) */
static inline void
g9p_end_vertex_stores(struct g9p_code *c)
{
   unsigned jump = 2 * c->n;
   unsigned end = (jump + 6 + 63) / 64 * 64;

   G9P_EMIT(c, 0x0100, 0x0100 | (end - jump), 0x0000);
   while (!c->error && 2 * c->n < end)
      G9P_EMIT(c, 0xc000);
   G9P_EMIT(c, 0x015e, 0xa000);
   while (!c->error && c->n % 32)
      G9P_EMIT(c, 0x0000);
}

/*
 * Fragment iterate: @comps (1-4) components of the varyings, from component
 * index @first (each varying's components in order; the DOUTI program
 * places them), as f32 into r[@dst]...; perspective-correct or not (W0 bit
 * 9). W0 bits 11-12 are the count modulo 4 (Apple: 0b08 one, 1308 two,
 * 0308 four). A perspective iterate's index counts the W the DOUTI program
 * places first (1 + @first); a non-perspective one's does not (@first).
 * Follow with g9p_wait().
 */
static inline void
g9p_iterate(struct g9p_code *c, unsigned dst, unsigned first, unsigned comps,
            bool perspective)
{
   /* Apple's iterate before a wait: no third word, W1 without its continuation bit */
   G9P_EMIT(c, (comps & 3) << 11 | (perspective ? 0x0308 : 0x0108),
            (perspective + first) << 9 | 2 * dst);
}

/* A sample's W1: the f32 result's registers, the state's common-store dword / 2 at bit 9 */
static inline uint16_t
g9p_sample_w1(unsigned dst, unsigned state)
{
   return 0x0100 | 2 * dst | (state / 2) << 9;
}

/*
 * Texture sample, its coordinates straight from the varyings: an iterate of
 * @comps components from component @first whose result goes to the sampler
 * (W2 0x8000), then the sample with the texture state at common-store dword
 * @state and the sampler at @sampler into f32 r[@dst]..r[@dst + 3] (W0
 * f51a; f518 writes the colour halves). Follow with g9p_wait(). Computed
 * coordinates: g9p_sample_regs().
 */
static inline void
g9p_sample_varying(struct g9p_code *c, unsigned dst, unsigned first, unsigned comps,
                   unsigned state, unsigned sampler)
{
   G9P_EMIT(c, (comps & 3) << 11 | 0x0308, (1 + first) << 9 | 0x0100, 0x8000);
   G9P_EMIT(c, 0xf51a, g9p_sample_w1(dst, state), 0x8100 | sampler, 0x0700, 0x0200);
}

/*
 * Texture sample with the coordinates in f32 r0-r1 (Apple's code for
 * computed coordinates: the same sample word after an iterate into r0-r1
 * and arithmetic on them); otherwise as g9p_sample_varying()
 */
static inline void
g9p_sample_regs(struct g9p_code *c, unsigned dst, unsigned state, unsigned sampler)
{
   G9P_EMIT(c, 0xf51a, g9p_sample_w1(dst, state), 0x8100 | sampler, 0x0700, 0x0200);
}

/*
 * Vertex shaders: coordinates in f32 r[@coord].., the level an f16 in r[@lod]'s
 * low half (Apple's code for t.sample(s, uv, level(l)) in a vertex function,
 * W2 bits 9-14 the coordinates' register)
 */
static inline void
g9p_sample_vertex(struct g9p_code *c, unsigned dst, unsigned state, unsigned sampler,
                  unsigned coord, unsigned lod)
{
   G9P_EMIT(c, 0xf51a, g9p_sample_w1(dst, state), 0x0100 | coord << 9 | sampler, 0x07c0 | lod,
            0x8180, 0x0108, 0x0010);
}

/*
 * Half @h of r0-r1 (the colour output) = f16 of f32 r[@src]: a multiply by
 * an f16 1.0 immediate writing a half register
 */
static inline void
g9p_to_half(struct g9p_code *c, unsigned h, unsigned src)
{
   G9P_EMIT(c, 0x0189, 0x0100 | h, 0x0101 | src << 10, 0x7130, 0x0b48, 0x0070);
}

/*
 * Read the tile's colour (framebuffer fetch) as four halves into r[dst] and
 * r[dst + 1]; follow with g9p_wait(). The operand is the first half's index
 * (`2804`: halves 4-7, r2-r3, in Apple's source-over blend; offline probes
 * with Metal's [[color(0)]] input).
 */
static inline void
g9p_tile_read(struct g9p_code *c, unsigned dst, unsigned words)
{
   /* As at the end of a fragment: five or seven words hang the job */
   if (words > 4)
      words = (words + 1) & ~1u;
   G9P_EMIT(c, (words & 7) << 12 | 0x011c, 0x2800 | 2 * dst);
}

/*
 * Discard the active lanes (`6804`; Apple's compiler emits it alone for an
 * unconditional discard and `6004` after a compare for a conditional one)
 */
static inline void
g9p_discard(struct g9p_code *c)
{
   G9P_EMIT(c, 0x6804);
}

/*
 * Conditional discard: Apple's compare form `0189 0100 SSSS W3 [1000]`, then
 * `6004`. W3: integer a2b9 a != b, e2b9 a == b, e2b2 unsigned <, e2b3
 * unsigned >, e2ba signed <; float 435a a < b, 435e a > b, 4356 a == b, and
 * with bit 8 clear (and no fifth word) their negations, e.g. 425a a >= b
 * (probes/discard2.metal, discard3.metal)
 */
#define G9P_DISCARD_INE 0xa2b9

static inline void
g9p_discard_cmp(struct g9p_code *c, unsigned w3, unsigned a, unsigned b)
{
   if (w3 & 0x0100)
      G9P_EMIT(c, 0x0189, 0x0100, g9p_srcs(a, b, false), w3, 0x1000);
   else
      G9P_EMIT(c, 0x0189, 0x0100, g9p_srcs(a, b, false), w3);
   G9P_EMIT(c, 0x6004);
}

/* Output the colour in r0-r1 (4 halves) and end the fragment shader */
/*
 * Premultiplied source-over on the colour in halves 0-3 (r0-r1), as Apple's
 * compiler appends it (`blend.metal` with One / OneMinusSourceAlpha, ISA.md
 * "Tile read and blending"): the tile into halves 4-7 (r2-r3), half 10 (r5)
 * = 1 - half 3, then half i = half (4 + i) x half 10 + half i
 */
static inline void
g9p_blend_src_over(struct g9p_code *c)
{
   G9P_EMIT(c, 0x211c, 0x2804);
   G9P_EMIT(c, 0x004d);
   G9P_EMIT(c, 0x418d, 0x810a, 0x0701, 0x7130, 0x8104, 0x0070);
   G9P_EMIT(c, 0x418e, 0x0100, 0x1588, 0x0180, 0x010c, 0x8000);
   G9P_EMIT(c, 0x418e, 0x0101, 0x158a, 0x0182, 0x010c, 0x8000);
   G9P_EMIT(c, 0x418e, 0x0102, 0x158c, 0x0184, 0x010c, 0x8000);
   G9P_EMIT(c, 0x018a, 0x0103, 0x958e, 0x0186, 0x010c, 0x8000);
}

/*
 * Other blends Apple's compiler appends the same way (the colour in halves
 * 0-3, the tile read into halves 4-7; tools/isa/explore-blend.py with the
 * same factors on colour and alpha), after `211c 2804` `004d`
 */
enum g9p_blend {
   G9P_BLEND_NONE,
   G9P_BLEND_SRC_OVER, /* One, OneMinusSourceAlpha: g9p_blend_src_over() */
   G9P_BLEND_ALPHA,    /* SourceAlpha, OneMinusSourceAlpha */
   G9P_BLEND_ADD,      /* One, One */
   G9P_BLEND_ADD_ALPHA, /* SourceAlpha, One */
   G9P_BLEND_REPLACE,  /* One, Zero: only with the alpha kept */
};

/*
 * @keep_alpha: a write mask without alpha (Zink's for an RGB surface): after
 * the blend, half 3 (r1's high half) cleared and the tile's alpha, half 7,
 * added to it with the half add of the One / One sequence
 */
static inline void
g9p_blend_keep_alpha(struct g9p_code *c)
{
   g9p_mov_imm(c, 6, 0x0000ffff);
   g9p_alu2(c, G9P_AND, 1, 1, 6, false);
   G9P_EMIT(c, 0x0189, 0x0103, 0x878e, 0x0104, 0x8000);
}

static inline void
g9p_blend(struct g9p_code *c, enum g9p_blend kind, bool keep_alpha)
{
   if (kind == G9P_BLEND_SRC_OVER) {
      g9p_blend_src_over(c);
      if (keep_alpha)
         g9p_blend_keep_alpha(c);
      return;
   }
   G9P_EMIT(c, 0x211c, 0x2804);
   G9P_EMIT(c, 0x004d);
   switch (kind) {
   case G9P_BLEND_ALPHA:
      G9P_EMIT(c, 0x418e, 0x0100, 0x0788, 0x0180, 0x0114, 0x8000);
      G9P_EMIT(c, 0x418e, 0x0101, 0x078a, 0x0182, 0x0114, 0x8000);
      G9P_EMIT(c, 0x418e, 0x0102, 0x078c, 0x0184, 0x0114, 0x8000);
      G9P_EMIT(c, 0x0189, 0x0103, 0x878e, 0x0114, 0x800c);
      break;
   case G9P_BLEND_ADD:
      G9P_EMIT(c, 0x0189, 0x0100, 0x8188, 0x0104, 0x8000);
      G9P_EMIT(c, 0x0189, 0x0101, 0x838a, 0x0104, 0x8000);
      G9P_EMIT(c, 0x0189, 0x0102, 0x858c, 0x0104, 0x8000);
      G9P_EMIT(c, 0x0189, 0x0103, 0x878e, 0x0104, 0x8000);
      break;
   case G9P_BLEND_ADD_ALPHA:
      G9P_EMIT(c, 0x018e, 0x0100, 0x8106, 0x0188, 0x010c, 0x2000);
      G9P_EMIT(c, 0x018e, 0x0101, 0x8306, 0x018a, 0x010c, 0x2000);
      G9P_EMIT(c, 0x018e, 0x0102, 0x8506, 0x018c, 0x010c, 0x2000);
      G9P_EMIT(c, 0x0189, 0x0103, 0x8f86, 0x010c, 0x203c);
      break;
   default:
      break;
   }
   if (keep_alpha)
      g9p_blend_keep_alpha(c);
}

static inline void
g9p_end_fragment(struct g9p_code *c, unsigned words)
{
   /* Five or seven output words: even, as the tile read's */
   if (words > 4)
      words = (words + 1) & ~1u;
   if (words)
      G9P_EMIT(c, (words & 7) << 12 | 0x011c, 0x0800);
   G9P_EMIT(c, 0x8000);
   while (!c->error && c->n % 32)
      G9P_EMIT(c, 0x0000);
}

/*
 * Texture dimensions of the sample instruction: W0 bits 8-11 (2D 5, as
 * g9p_sample_regs()'s f51a; 2D array 7, cube d). From the A9 (PR #5). A 2D
 * multisample fetch takes 9 (the f91a of emit_txf_ms()).
 */
#define G9P_TEX_2D_MS    0x9
#define G9P_TEX_2D_ARRAY 0x7
#define G9P_TEX_3D       0xb
#define G9P_TEX_CUBE     0xd

/*
 * The cube op: the direction in halves @src_half.. (f32 x, y, z) becomes the
 * cube sample's coordinates in halves @dst_half.. (Apple's A9 fragment code
 * 087d dst (src << 1 | 1) 0080 before a cube sample of a computed direction)
 */
static inline void
g9p_cube_coords(struct g9p_code *c, unsigned dst_half, unsigned src_half)
{
   G9P_EMIT(c, 0x7d08, (uint16_t)(((src_half << 1) | 1) << 8 | dst_half),
            c->fragment ? 0x8000 : 0x8400);
}

#endif /* G9P_ISA_H */
