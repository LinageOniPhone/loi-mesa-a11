/* SPDX-License-Identifier: MIT */
/*
 * NIR -> G9P compiler for compute, vertex and fragment shaders (see
 * g9p_compile.h).
 *
 * Code layout follows Apple's compiler: prologue (mask lanes past the thread
 * count), execution-mask stack in the register after the program's own,
 * body, epilogue, jump to the end word. r0 holds the thread's index in its
 * workgroup at entry.
 *
 * Control flow is structured on the mask stack: an if pushes a level, else
 * flips it, the end pops it; a loop pushes two levels (loop, break), breaks
 * disable lanes, and the back jump repeats while any lane is active. NIR is
 * taken out of SSA; its registers get fixed hardware registers, SSA values
 * are allocated by liveness, extended over the loops they are used in.
 */

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include "c11/threads.h"
#include <stdarg.h>
#include "util/log.h"
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/bitset.h"
#include "util/ralloc.h"
#include "pvr_limits.h"
#include "util/u_math.h"

#include <vulkan/vulkan_core.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_schedule.h"
#include "compiler/nir/nir_xfb_info.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_format_convert.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/hash_table.h"
#include "util/format/u_format.h"
#include "g9p_compile.h"
#include "g9p_home_recolor.h"
#include "g9p_isa.h"
#include "util/u_debug.h"
#include "util/log.h"

DEBUG_GET_ONCE_BOOL_OPTION(g9p_pressure, "G9P_PRESSURE", false)

/* Pipeline compilation may run on several threads. Keep the fallback for
 * the current compile, never a different pipeline's last diagnostic. */
static thread_local char a9_last_refusal[192];
const char *g9p_a9_last_refusal(void)
{
   return a9_last_refusal[0] ? a9_last_refusal : "A9 backend failed without a diagnostic";
}

static bool
g9p_fail(struct g9p_shader *out, const char *fmt, ...)
{
   char why[192];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(why, sizeof(why), fmt, ap);
   va_end(ap);
   if (out->a9) {
      if (!out->a9_refusal[0])
         snprintf(out->a9_refusal, sizeof(out->a9_refusal), "%s", why);
      snprintf(a9_last_refusal, sizeof(a9_last_refusal), "%s", out->a9_refusal);
   }
   if (!out->a9) {
      /* Preserve main's non-A9 diagnostics. */
      if (!strcmp(why, "shader has no entry point"))
         return false;
      if (!strncmp(why, "too many loops", 14))
         snprintf(why, sizeof(why), "too many loops");
      char *suffix = strstr(why, " (no parking victim)");
      if (!suffix) suffix = strstr(why, " (bank-0 homes exhausted)");
      if (suffix) *suffix = 0;
      fprintf(stderr, "g9p: %s\n", why);
   }
   return false;
}

/* r0-r29 for values, the mask stack after them (G9P_REGS: debug override) */
static unsigned
g9p_num_regs(void)
{
   const char *e = getenv("G9P_REGS");

   return e ? MIN2(atoi(e), 63) : 30;
}
#define G9P_NUM_REGS g9p_num_regs()

/*
 * A9 compute: the bank-1 registers per lane (values and the mask stack: the kernel record's register field)
 * that a workgroup of @threads lanes may use. Apple's limit for a bank-1 allocation of f registers is
 * 393216 / ((64f + 448) & ~511) lanes (AGXMetalA9 ComputeProgramVariant 0x207d2c4b0 -> +0xb08; its bank-0
 * term reserves one task's allocation). Apple's kernels always ask for 8 there, and put the rest in bank 0.
 * Ours took up to 32: at 256 lanes and 24 (field 6), one group fills the whole bank-1 capacity, and 64 such
 * groups lost the GPU before their stores; one group alone, or 16 registers, ran successfully.
 * So a group keeps one task (32 lanes) of that capacity free, as Apple's bank-0
 * term does: 16 at 256 lanes, 24 up to 224, 32 up to 160. What does not fit goes to bank 0 (homes).
 */
/*
 * A9 compute: the homes (bank-0 registers above r31) a workgroup of @threads lanes may use. Apple's bank-0
 * limit for t DOUTU temps is 32 * floor((3329 - a) / a) lanes, a = (4t + 28) & ~31 (the same +0xb08 value);
 * the temps are 32 + homes rounded up to 8. Apple's A9 allocator declares up to 240 temps at 64 lanes without
 * spilling (loop144 240, p120 reads r238). Homes run r32..r239, fewer as the workgroup grows (256 lanes: 56).
 * A kernel that needs more is refused by name here, instead of at pipeline creation.
 */
static unsigned
g9p_a9_max_homes(unsigned threads)
{
   unsigned homes = 208;
   while (homes > 0) {
      const unsigned t = 8 * DIV_ROUND_UP(32 + homes, 8), a = (4 * t + 28) & ~31u;
      if (32 * ((3329 - a) / a) >= threads)
         break;
      homes -= 8;
   }
   return homes;
}

static unsigned
g9p_a9_bank1_limit(unsigned threads)
{
   for (unsigned f = 32; f > 8; f -= 8) {
      if (393216 / ((64 * f + 448) & ~511u) >= threads + 32)
         return f;
   }
   return 8;
}
/*
 * Registers for values: vertex shaders keep the mask stack in r15 (compile_back()), so
 * r30-r31 hold values too there (G9P_REGS still overrides, for tests)
 */
#define VALUE_REGS(ctx) ((ctx)->stage == MESA_SHADER_VERTEX && (ctx)->st == 15 && !getenv("G9P_REGS") \
                            ? 32u : (ctx)->value_cap ? MIN2(G9P_NUM_REGS, (ctx)->value_cap) : G9P_NUM_REGS)
#define LOW_REGS(ctx) MIN2(16u, VALUE_REGS(ctx))
/* The immediate source of a break's stack word is six bits (W2[6:1]);
 * bit 7 is last-read, bit 8 continuation. It encodes if_depth + 3. */
#define G9P_MAX_IF_DEPTH (63 - 3)
/* nir_tex_instr.backend_flags: a seamful cube's gradients, for the hardware */
#define G9P_TEX_NATIVE_GRADIENTS 1
#define G9P_TEX_COMPUTE_FETCH 2

static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,
   .ubo_addr_format = nir_address_format_32bit_index_offset,
   .ssbo_addr_format = nir_address_format_32bit_index_offset,
   .phys_ssbo_addr_format = nir_address_format_64bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,
   .min_ubo_alignment = 16,
   .min_ssbo_alignment = 4,
};

static const nir_shader_compiler_options nir_options = {
   /* multiply-adds as one instruction (g9p_ffma()), not a mul and an add */
   .float_mul_add32 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_fuse,
   .lower_int64_options = ~0U,
   .lower_fdiv = true,
   .lower_iabs = true,
   .lower_mul_high = true,
   .lower_isign = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_ffract = true,
   .lower_fceil = true,
   .lower_ftrunc = true,
   .lower_fround_even = true,
   .lower_flrp32 = true,
   .lower_fsat = true,
   .lower_bit_count = true,
   .lower_bitfield_reverse = true,
   .lower_find_lsb = true,
   .lower_ifind_msb = true,
   .lower_iadd_sat = true,
   /* WebGPU (Tint robustness clamps): no saturating add/sub instruction */
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_mul_2x32_64 = true,
   .lower_device_index_to_zero = true,
   .lower_bitfield_insert = true,
   .lower_bitfield_extract = true,
   .lower_pack_unorm_4x8 = true,
   .lower_unpack_unorm_4x8 = true,
   .lower_pack_snorm_4x8 = true,
   .lower_unpack_snorm_4x8 = true,
   .lower_pack_snorm_2x16 = true,
   .lower_unpack_snorm_2x16 = true,
   .lower_pack_unorm_2x16 = true,
   .lower_unpack_unorm_2x16 = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .max_unroll_iterations = 0,
};

/* A9 compute options. */
static const nir_shader_compiler_options nir_options_a9 = {
   /* multiply-adds as one instruction (g9p_ffma()), not a mul and an add */
   .float_mul_add32 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_fuse,
   .lower_int64_options = ~0U,
   .lower_fdiv = true,
   .lower_iabs = true,
   .lower_mul_high = true,
   .lower_isign = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsqrt = true,
   .lower_ffract = true,
   .lower_fceil = true,
   .lower_ftrunc = true,
   .lower_fround_even = true,
   .lower_flrp32 = true,
   .lower_fsat = true,
   .lower_bit_count = true,
   .lower_bitfield_reverse = true,
   .lower_find_lsb = true,
   .lower_ifind_msb = true,
   .lower_iadd_sat = true,
   /* WebGPU (Tint robustness clamps): no saturating add/sub instruction */
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_mul_2x32_64 = true,
   .lower_device_index_to_zero = true,
   .lower_bitfield_insert = true,
   .lower_bitfield_extract = true,
   .lower_pack_unorm_4x8 = true,
   .lower_unpack_unorm_4x8 = true,
   .lower_pack_snorm_4x8 = true,
   .lower_unpack_snorm_4x8 = true,
   .lower_pack_snorm_2x16 = true,
   .lower_unpack_snorm_2x16 = true,
   .lower_pack_unorm_2x16 = true,
   .lower_unpack_unorm_2x16 = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .max_unroll_iterations = 0,
};

const struct spirv_to_nir_options *
g9p_spirv_options(void)
{
   return &spirv_options;
}

const nir_shader_compiler_options *
g9p_nir_options(void)
{
   return &nir_options;
}

/* A vertex shader's store, emitted after its outputs */
struct g9p_vs_store {
   int slot, off, data;
   unsigned dword;
};

struct g9p_ctx {
   /* A9 compute: at most this many value registers in bank 1 (0: no cap; g9p_a9_bank1_limit()) */
   unsigned value_cap;
   /*
    * Fragment samples (each one's first word): W3 bit 8
    * of a sample lets helper pixels go after it, Apple's on the program's last sample only
    * (helper_samples_end())
    */
   unsigned frag_samples[64], num_frag_samples;
   /* ifs open inside the current loop */
   unsigned if_depth;
   int frag_depth;
   int frag_mask; /* its coverage word's register, or -1 */
   /* a shader writing its depth: the discard's condition, kept for the end (or -1) */
   int disc_reg;
   bool defer_discard;
   struct g9p_vs_store vs_stores[4 * 64];
   unsigned num_vs_high;
   unsigned num_vs_stores;
   unsigned num_keys; G9P_A9_CTX_FIELDS
   struct g9p_code *c;
   struct g9p_shader *out;
   mesa_shader_stage stage;
   /* Fragment: gl_FragCoord's varying */
   unsigned frag_coord_slot;

   /* Vertex: the attribute layout */
   const struct g9p_vertex_attrib *attribs;
   /*
    * Outputs, written at the end (nir_lower_io_to_temporaries keeps their
    * stores there): vertex slots, fragment colour components; their
    * registers stay pinned from the store on
    */
   struct {
      int reg;
      unsigned slot;
   } outputs[4 + 4 * G9P_MAX_VARYINGS];
   unsigned num_outputs;
   int colour[4 * G9P_MAX_TARGETS];

   /* Per SSA scalar (def index * 4 + component) */
   int8_t *reg;
   /*
    * Vertex shaders: per SSA scalar, the common-store dword holding it, or -1: a uniform
    * read from the common store takes no register; ALU ops take it as an operand,
    * anything else a temporary copy (src_reg())
    */
   int16_t *uni;
   unsigned *last_use;
   /* Per SSA def: the instruction defining it */
   unsigned *def_ip;
   /* Per decl_reg def: its first use (live range start) */
   unsigned *reg_first;
   /* The decl_reg defs */
   nir_def **decls;
   unsigned num_decls;
   /* Decls by reg_first, in decl order: those starting at ip are
    * decl_starts[decl_start_at[ip]..decl_start_at[ip + 1]) for ip <= decl_start_max */
   unsigned *decl_start_at, *decl_starts, decl_start_max;
   /* The defs by SSA index, built before emission (evict_low()) */
   nir_def **def_by_index;
   unsigned num_def_by_index;
   bool pressure;
   /* Keys grouped by last use, and ownership released in this generation. */
   unsigned *dies_at, *dies_keys;
   uint8_t *released, *is_decl;
   unsigned emit_loop_index;

   /*
    * Fragment NIR registers parked above r31 (per decl_reg key, -1: none),
    * chosen across generate() attempts when registers run out
    */
   int16_t *home;
   unsigned num_homes;
   /*
    * A10 compute past r239: homes from G9P_SPILL_HOME are per-lane threadgroup-memory slots
    * (SSA values only). Slot s of lane i at spill_base + 4 * (s * spill_lanes + i); the
    * lane's byte address waits in home spill_addr_home (set up at entry, generate()).
    */
   unsigned num_spill_slots, spill_lanes, spill_base;
   int spill_addr_home;
   bool oom_low;      /* the failed allocation needs r0-r15 */
   bool oom;          /* the last generate() ran out of registers */
   unsigned oom_ip;

   nir_instr *cur_instr; /* the instruction being emitted (evict_low()) */
   /*
    * Attribute loads in flight: their data registers and address pairs, until one wait
    * (flush_loads()) before the first read of any of them, a non-ALU instruction or control
    * flow. A wait after each load kept every vertex's loads one after another.
    */
   uint64_t pending_regs, pending_pairs;
   uint64_t busy;   /* registers in use */
   uint64_t pinned; /* NIR registers: never released */
   uint64_t temps;  /* released after the current instruction */
   /* emit_alu(): the zero register its uniform operands' copies share (src_reg()) */
   bool share_zero;
   int zero_temp;
   unsigned max_reg;
   unsigned st;     /* mask stack register */
   unsigned tex_total;  /* textures the shader samples (count_textures()) */
   /* fragment shaders: each buffer's dwords in the previous pass: its place in the common store */
   unsigned prev_dwords[G9P_MAX_BUFFERS];
   BITSET_DECLARE(fs_used[G9P_MAX_BUFFERS], G9P_FS_BUF_DWORDS);
   uint16_t *fs_map;
   bool flush_outputs;  /* vertex outputs written as they come */
   bool fragment_pressure_retry;
   bool repeat_loads;   /* an attempt after running out of registers */
   bool point_size;     /* a point pipeline's vertex shader: the size is the last output */
   int psize_reg;
   /* vertex shaders: r0-r1, or copies of them; compute: the local index's copy, or r0 */
   int vertex_reg, instance_reg;
   unsigned vertex_id_last_use, instance_id_last_use;
   bool vertex_id_freed, instance_id_freed;
   bool reserve_st_low; /* the mask stack is r15, reserved (compile_back()) */
   unsigned reserve_low;    /* r11-r14 for address work, after running out (compile_back()) */
   unsigned ip;

   struct {
      unsigned start, end;
   } *loops;
   unsigned num_loops, loop_index;

   /* Jumps to the innermost loop's exit (after a break), patched at its end */
   unsigned *exit_jumps;
   unsigned num_exit_jumps, max_exit_jumps;
};

/* Every compile_back failure reaches this helper, including control flow
 * failures outside emit_instr(). An instruction's precise reason wins. */
static bool
backend_failure(struct g9p_shader *out, const struct g9p_ctx *ctx)
{
   if (ctx->c && debug_get_option_g9p_pressure())
      mesa_logi("g9p: failed attempt reached %u bytes of code, %u loop records, instruction %u\n",
              2 * ctx->c->n, ctx->num_loops, ctx->ip);
   if (ctx->c && ctx->c->error)
      return g9p_fail(out, "%s", ctx->c->error);
   if (out->a9) {
      if (out->a9_refusal[0]) {
         char why[sizeof(out->a9_refusal)];
         memcpy(why, out->a9_refusal, sizeof(why));
         return g9p_fail(out, "%s", why);
      }
      return ctx->oom ? g9p_fail(out, "out of registers at instruction %u", ctx->oom_ip) :
                        g9p_fail(out, "backend control flow or register allocation failed at instruction %u", ctx->ip);
   }
   return false;
}

static unsigned
key(const nir_def *def, unsigned comp)
{
   return def->index * 4 + comp;
}

/* A fragment sample at word @at, for helper_samples_end() */
static void
note_sample(struct g9p_ctx *ctx, const nir_tex_instr *tex, unsigned at)
{
   if (ctx->stage != MESA_SHADER_FRAGMENT)
      return;
   if (ctx->num_frag_samples < ARRAY_SIZE(ctx->frag_samples))
      ctx->frag_samples[ctx->num_frag_samples++] = at;
}

/*
 * Helper pixels stay through every sample but the program's last: Apple's code ends a sample
 * before the last with W3 0600 and W4 044d, the last with 0700 and 0200. With 0700 on every
 * sample a second one took its level from helper pixels already gone, at random where a
 * quad leaves the primitive (dEQP samplers.multi_cubemap); W3 0600 without W4 044d hung.
 * The last keeps its words, also before a derivative; so do samples whose W4 names an
 * extra operand (compare reference, offset).
 */
static void
helper_samples_end(struct g9p_ctx *ctx)
{
   if (!ctx->num_frag_samples)
      return;
   const unsigned last = ctx->frag_samples[ctx->num_frag_samples - 1];

   for (unsigned i = 0; i < ctx->num_frag_samples; i++) {
      const unsigned at = ctx->frag_samples[i];

      /* Apple's word pair for a sample before the last: W3 0600, W4 044d */
      if (at != last && (*g9p_code_word(ctx->c, at + 4)) == 0x0200) {
         (*g9p_code_word(ctx->c, at + 3)) &= ~0x0100;
         (*g9p_code_word(ctx->c, at + 4)) = 0x044d;
      }
   }
}

static void
dump_busy(struct g9p_ctx *ctx)
{
   ctx->oom = true;
   ctx->oom_ip = ctx->ip;
   if (getenv("G9P_DEBUG"))
      fprintf(stderr, "g9p: out of registers at instruction %u\n", ctx->ip);
   if (!getenv("G9P_DEBUG"))
      return;
   /* NIR registers are pinned: the busy ones not listed below */
   fprintf(stderr, "  busy %#" PRIx64 " pinned %#" PRIx64 " temps %#" PRIx64 "\n", ctx->busy,
           ctx->pinned, ctx->temps);
   for (unsigned k = 0; k < ctx->num_keys; k++) {
      if (ctx->reg[k] >= 0 && (ctx->busy & BITFIELD64_BIT(ctx->reg[k])) &&
          !(ctx->pinned & BITFIELD64_BIT(ctx->reg[k])) && ctx->last_use[k] >= ctx->ip)
         fprintf(stderr, "  r%d: value %u.%u, last use %u\n", ctx->reg[k], k / 4, k % 4,
                 ctx->last_use[k]);
   }
   for (unsigned d = 0; d < ctx->num_decls; d++) {
      const unsigned k = key(ctx->decls[d], 0);

      if (ctx->reg[k] >= 0 && ctx->reg[k] < 32)
         fprintf(stderr, "  r%d: NIR register %u, first %u last use %u home %d\n", ctx->reg[k],
                 ctx->decls[d]->index, ctx->reg_first[ctx->decls[d]->index], ctx->last_use[k],
                 ctx->home ? ctx->home[k] : -2);
   }
   /* what else pins: outputs kept for the end, store offsets, NIR registers (the rest) */
   for (unsigned i = 0; i < ctx->num_outputs; i++)
      fprintf(stderr, "  r%d: output slot %u\n", ctx->outputs[i].reg, ctx->outputs[i].slot);
   for (unsigned i = 0; i < ctx->num_vs_stores; i++)
      fprintf(stderr, "  r%d: store offset, data r%d\n", ctx->vs_stores[i].off, ctx->vs_stores[i].data);
}

static void
flush_loads(struct g9p_ctx *ctx)
{
   if (!ctx->pending_regs && !ctx->pending_pairs)
      return;
   g9p_wait(ctx->c);
   ctx->busy &= ~ctx->pending_pairs;
   ctx->pending_regs = ctx->pending_pairs = 0;
}

/*
 * Vertex shaders' first attempt: only r12-r14 kept free for what must lie below r16 (an
 * address pair and a one-source operand's copy), values packed from r0 up. The retries
 * after running out put values above r15 first and keep r11-r14 or r7-r14 free, which
 * made small shaders use up to r29: a vertex task holds about 256 registers' worth of
 * vertices, so every register halves throughput sooner (dEQP-like loop: 30 registers,
 * 8 vertices a task)
 */
#define G9P_RESERVE_LOW_PAIR 3

static int
alloc_reg(struct g9p_ctx *ctx)
{
   /*
    * A vertex shader that ran out: values above r15 first, and r11-r14, then
    * r7-r14, stay free for what reaches r15 only (one_src(), alloc_pair()).
    */
   if (ctx->reserve_low && ctx->reserve_low != G9P_RESERVE_LOW_PAIR) {
      for (unsigned r = 16; r < VALUE_REGS(ctx); r++) {
         if (!(ctx->busy & BITFIELD64_BIT(r))) {
            ctx->busy |= BITFIELD64_BIT(r);
            ctx->max_reg = MAX2(ctx->max_reg, r);
            return r;
         }
      }
   }
   for (unsigned r = 0; r < VALUE_REGS(ctx); r++) {
      if (ctx->reserve_low == G9P_RESERVE_LOW_PAIR ? (r >= 12 && r <= 14)
          : ctx->reserve_low && r >= (ctx->reserve_low > 1 ? 7 : 11) && r <= 14)
         continue;
      if (!(ctx->busy & BITFIELD64_BIT(r))) {
         ctx->busy |= BITFIELD64_BIT(r);
         ctx->max_reg = MAX2(ctx->max_reg, r);
         return r;
      }
   }
   if (ctx->pending_pairs) {
      flush_loads(ctx);
      return alloc_reg(ctx);
   }
   /*
    * Last resort before running out: the low registers kept for what must reach r15
    * (reserve_low), when they are free right now. Scalar ALU temps fit there as well as
    * anywhere; evict_low() moves them out again for an address pair or a one-source
    * operand (VS-f389e5e2: r11-r14 free with bank 0's homes exhausted, 64 -> 85 registers)
    */
   if (ctx->reserve_low) {
      for (unsigned r = 7; r <= 14 && r < VALUE_REGS(ctx); r++) {
         if (!(ctx->busy & BITFIELD64_BIT(r))) {
            ctx->busy |= BITFIELD64_BIT(r);
            ctx->max_reg = MAX2(ctx->max_reg, r);
            return r;
         }
      }
   }
   ctx->oom_low = false;
   dump_busy(ctx);
   return -1;
}

static bool
src_not_pending(nir_src *src, void *data)
{
   struct g9p_ctx *ctx = data;

   for (unsigned c = 0; c < src->ssa->num_components; c++) {
      const int r = ctx->reg[key(src->ssa, c)];

      if (r >= 0 && (ctx->pending_regs & BITFIELD64_BIT(r)))
         return false;
   }
   return true;
}

static bool
reads_def(nir_src *src, void *data)
{
   return src->ssa != data;
}

/*
 * Make r@lo..r@lo+@n-1 free for something that must lie below r16 by moving the values
 * there to free registers above r15 (OR reaches every register). Only values needed later,
 * not read by the instruction being emitted, not pinned (a NIR register keeps its register
 * across loops) and not temporaries. Instead of reserving low registers for the whole
 * shader, which pushed small vertex shaders' values up to r29 (vertex tasks hold fewer
 * vertices the more registers a shader uses).
 */
static bool
evict_low(struct g9p_ctx *ctx, unsigned lo, unsigned n)
{
   uint64_t high_free = VALUE_REGS(ctx) > 16 ? ~ctx->busy & BITFIELD64_RANGE(16, VALUE_REGS(ctx) - 16) : 0;
   int keys[16];

   if (ctx->c->fragment || lo + n > 16 || getenv("G9P_NO_EVICT"))
      return false;
   if (ctx->pending_regs & BITFIELD64_RANGE(lo, n))
      flush_loads(ctx);
   /* every register in the window: free, or one live value that can move */
   for (unsigned r = lo; r < lo + n; r++) {
      keys[r - lo] = -1;
      if (!(ctx->busy & BITFIELD64_BIT(r)))
         continue;
      if ((ctx->pinned | ctx->temps) & BITFIELD64_BIT(r))
         return false;
      for (unsigned k = 0; k < ctx->num_keys; k++) {
         if (ctx->reg[k] == (int)r && ctx->last_use[k] > ctx->ip) {
            keys[r - lo] = k;
            break;
         }
      }
      if (keys[r - lo] < 0)
         return false;
      /* the value's def: a source of the current instruction stays */
      const unsigned def_index = (unsigned)keys[r - lo] / 4;
      nir_def *def = NULL;
      if (ctx->def_by_index && def_index < ctx->num_def_by_index) {
         def = ctx->def_by_index[def_index];
      } else {
         nir_foreach_block(block, nir_cf_node_get_function(&ctx->cur_instr->block->cf_node)) {
            nir_foreach_instr(instr, block) {
               nir_def *d = nir_instr_def(instr);

               if (d && d->index == def_index)
                  def = d;
            }
         }
      }
      /*
       * Only a value of the current block: code already emitted for a loop's next round
       * or an if's other branch expects one defined outside in its old register (dEQP
       * indexing.tmp_array vertex cases failed and hung). A block at the top level (in no
       * if or loop) runs on every path before all the code still to come, so an earlier
       * block's value moves there too: the aquarium's fish shader keeps its world matrix,
       * computed in its first block, in r2-r14 until its last outputs, and its attribute
       * loads after an if found no address pair below r16. Vertex shaders only, for now.
       */
      if (!def || (nir_def_instr(def)->block != ctx->cur_instr->block &&
                   (ctx->stage != MESA_SHADER_VERTEX ||
                    ctx->cur_instr->block->cf_node.parent->type != nir_cf_node_function)) ||
          !nir_foreach_src(ctx->cur_instr, reads_def, def))
         return false;
      if (!high_free)
         return false;
      high_free &= high_free - 1;
   }
   high_free = VALUE_REGS(ctx) > 16 ? ~ctx->busy & BITFIELD64_RANGE(16, VALUE_REGS(ctx) - 16) : 0;
   for (unsigned r = lo; r < lo + n; r++) {
      if (keys[r - lo] < 0)
         continue;
      const unsigned h = ffsll(high_free) - 1;

      high_free &= ~BITFIELD64_BIT(h);
      g9p_alu2(ctx->c, G9P_OR, h, r, r, false);
      for (unsigned k = 0; k < ctx->num_keys; k++) {
         if (ctx->reg[k] == (int)r && ctx->last_use[k] > ctx->ip)
            ctx->reg[k] = h;
      }
      ctx->busy = (ctx->busy & ~BITFIELD64_BIT(r)) | BITFIELD64_BIT(h);
      ctx->max_reg = MAX2(ctx->max_reg, h);
   }
   return true;
}

/* A window of @n registers below r16 made free by evict_low(), or -1 */
static int
evict_low_window(struct g9p_ctx *ctx, unsigned n)
{
   if (n > LOW_REGS(ctx))
      return -1;
   for (int r = LOW_REGS(ctx) - n; r >= 0; r--) {
      if (evict_low(ctx, r, n))
         return r;
   }
   return -1;
}

/* A scratch register for an address index: its operand reaches r15 only too */
static int
alloc_low_temp(struct g9p_ctx *ctx)
{
   for (unsigned r = 0; r < LOW_REGS(ctx); r++) {
      if (!(ctx->busy & BITFIELD64_BIT(r))) {
         ctx->busy |= BITFIELD64_BIT(r);
         ctx->temps |= BITFIELD64_BIT(r);
         ctx->max_reg = MAX2(ctx->max_reg, r);
         return r;
      }
   }
   if (ctx->pending_pairs) {
      flush_loads(ctx);
      return alloc_low_temp(ctx);
   }
   {
      const int r = evict_low_window(ctx, 1);

      if (r >= 0) {
         ctx->busy |= BITFIELD64_BIT(r);
         ctx->temps |= BITFIELD64_BIT(r);
         ctx->max_reg = MAX2(ctx->max_reg, r);
         return r;
      }
   }
   ctx->oom_low = true;
   dump_busy(ctx);
   return -1;
}

/* @n consecutive registers below r16, for a vertex shader's sample */
static int
alloc_low_range(struct g9p_ctx *ctx, unsigned n)
{
   for (unsigned r = 0; r + n <= LOW_REGS(ctx); r++) {
      if (!(ctx->busy & BITFIELD64_RANGE(r, n))) {
         ctx->busy |= BITFIELD64_RANGE(r, n);
         ctx->max_reg = MAX2(ctx->max_reg, r + n - 1);
         return r;
      }
   }
   if (ctx->pending_pairs) {
      flush_loads(ctx);
      return alloc_low_range(ctx, n);
   }
   {
      const int r = evict_low_window(ctx, n);

      if (r >= 0) {
         ctx->busy |= BITFIELD64_RANGE(r, n);
         ctx->max_reg = MAX2(ctx->max_reg, r + n - 1);
         return r;
      }
   }
   ctx->oom_low = true;
   dump_busy(ctx);
   return -1;
}

/* @r, or a copy of it below r16 for an operand that reaches r15 only */
static int
low_reg(struct g9p_ctx *ctx, int r)
{
   int low;

   if (r < 16)
      return r;
   low = alloc_low_temp(ctx);
   if (low >= 0)
      g9p_alu2(ctx->c, G9P_OR, low, r, r, false);
   return low;
}

/*
 * Forms with one source and an immediate (1189, 1199, 1181, 199e) reach r15
 * only outside fragment code: read r16 they gave wrong values (dEQP vertex
 * shaders of 17 registers and more). Two-source forms reach all registers.
 */
static int
one_src(struct g9p_ctx *ctx, int r)
{
   return ctx->c->fragment ? r : low_reg(ctx, r);
}

/*
 * A pair for a memory address: its operand reaches r15 only (a pair across r16
 * read the wrong memory: dEQP vertex shaders of 17 registers and more)
 */
static int
alloc_pair(struct g9p_ctx *ctx)
{
   for (unsigned r = 0; r + 1 < LOW_REGS(ctx); r++) {
      if (!(ctx->busy & BITFIELD64_RANGE(r, 2))) {
         ctx->busy |= BITFIELD64_RANGE(r, 2);
         ctx->max_reg = MAX2(ctx->max_reg, r + 1);
         return r;
      }
   }
   if (ctx->pending_pairs) {
      flush_loads(ctx);
      return alloc_pair(ctx);
   }
   {
      const int r = evict_low_window(ctx, 2);

      if (r >= 0) {
         ctx->busy |= BITFIELD64_RANGE(r, 2);
         ctx->max_reg = MAX2(ctx->max_reg, r + 1);
         return r;
      }
   }
   ctx->oom_low = true;
   dump_busy(ctx);
   return -1;
}

/* @n consecutive registers */
static int
alloc_range(struct g9p_ctx *ctx, unsigned n)
{
   for (unsigned r = 0; r + n <= VALUE_REGS(ctx); r++) {
      if (!(ctx->busy & BITFIELD64_RANGE(r, n))) {
         ctx->busy |= BITFIELD64_RANGE(r, n);
         ctx->max_reg = MAX2(ctx->max_reg, r + n - 1);
         return r;
      }
   }
   ctx->oom_low = false;
   dump_busy(ctx);
   return -1;
}

static int
alloc_temp(struct g9p_ctx *ctx)
{
   int r = alloc_reg(ctx);

   if (r >= 0)
      ctx->temps |= BITFIELD64_BIT(r);
   return r;
}

static bool
is_const(nir_scalar s, uint32_t *value)
{
   if (nir_scalar_is_undef(s)) {
      *value = 0;
      return true;
   }
   if (nir_scalar_is_const(s)) {
      *value = nir_scalar_as_uint(s);
      return true;
   }
   /*
    * A storage buffer address is vec2(binding index, offset); the offset of
    * a plain binding is 0 (the descriptor address already includes the
    * buffer offset).
    */
   if (nir_scalar_is_intrinsic(s) && s.comp == 1) {
      nir_intrinsic_op op = nir_def_as_intrinsic(s.def)->intrinsic;

      if (op == nir_intrinsic_load_vulkan_descriptor ||
          op == nir_intrinsic_vulkan_resource_index) {
         *value = 0;
         return true;
      }
   }
   return false;
}

/* A temporary holding @value */
static int
const_reg(struct g9p_ctx *ctx, uint32_t value)
{
   int r = alloc_temp(ctx);

   if (r >= 0)
      g9p_mov_imm(ctx->c, r, value);
   return r;
}

#define G9P_SPILL_HOME 1024

/*
 * A spill slot's threadgroup-memory access: the store of @data or the load into @data (the
 * shared-variable form, emit_intrinsic()): base register the lane's address, the index the
 * slot's first lane, times 4. Its temporaries are freed again.
 */
static bool
spill_access(struct g9p_ctx *ctx, unsigned slot, int data, bool store)
{
   const uint64_t temps = ctx->temps;
   int t = alloc_low_temp(ctx);
   int z = t < 0 ? -1 : const_reg(ctx, slot * ctx->spill_lanes);

   z = z < 0 ? z : low_reg(ctx, z);
   if (t < 0 || z < 0 || data < 0 || data >= 32)
      return false;
   g9p_mov_from_high(ctx->c, t, ctx->spill_addr_home);
   G9P_EMIT(ctx->c, 0x2114, (1 | t << 2) << 8 | (store ? 0x80 : 0) | data << 1, 0x8900 | z << 1, 0x0002);
   g9p_wait(ctx->c);
   ctx->busy &= ~(ctx->temps & ~temps);
   ctx->temps = temps;
   return true;
}

/* The register holding @s, materializing a constant into a temporary */
static int
src_reg(struct g9p_ctx *ctx, nir_scalar s)
{
   uint32_t value;
   int r;

   if (is_const(s, &value))
      return const_reg(ctx, value);
   r = ctx->reg[key(s.def, s.comp)];
   if (r < 0 && ctx->home && ctx->home[key(s.def, s.comp)] >= 0) {
      /* parked above r31: back into a temporary for this instruction */
      const int home = ctx->home[key(s.def, s.comp)];

      r = alloc_temp(ctx);
      if (r >= 0 && home >= G9P_SPILL_HOME)
         return spill_access(ctx, home - G9P_SPILL_HOME, r, false) ? r : -1;
      if (r >= 0)
         g9p_mov_from_high(ctx->c, r, home);
      return r;
   }
   if (r < 0 && ctx->uni && ctx->uni[key(s.def, s.comp)] >= 0) {
      /*
       * a uniform in the common store: a temporary copy for this instruction. The ALU
       * operands of one instruction share one zero (emit_alu()): an ffma of three uniforms
       * took six temporaries.
       */
      const int zero = ctx->share_zero && ctx->zero_temp >= 0 ? ctx->zero_temp : const_reg(ctx, 0);

      if (ctx->share_zero)
         ctx->zero_temp = zero;

      r = alloc_temp(ctx);
      if (r >= 0 && zero >= 0)
         g9p_mov_uniform(ctx->c, r, ctx->uni[key(s.def, s.comp)], zero);
      return zero >= 0 ? r : -1;
   }
   if (r < 0)
      fprintf(stderr, "g9p: value %u has no register\n", s.def->index);
   return r;
}

/* The common-store dword of @s when it is a vertex shader's uniform without a register, or -1 */
static int
uni_of(struct g9p_ctx *ctx, nir_scalar s)
{
   uint32_t value;

   if (!ctx->uni || is_const(s, &value) || ctx->reg[key(s.def, s.comp)] >= 0)
      return -1;
   return ctx->uni[key(s.def, s.comp)];
}

static void
release_scalar(struct g9p_ctx *ctx, nir_def *def, unsigned comp)
{
   unsigned k = key(def, comp);

   if (ctx->last_use[k] > ctx->ip || ctx->reg[k] < 0)
      return;
   if (ctx->released)
      ctx->released[k] = 1;
   /* a NIR register's last use: unpinned and free */
   if (nir_def_is_intrinsic(def) &&
       nir_def_as_intrinsic(def)->intrinsic == nir_intrinsic_decl_reg) {
      ctx->pinned &= ~BITFIELD64_BIT(ctx->reg[k]);
      ctx->busy &= ~BITFIELD64_BIT(ctx->reg[k]);
      return;
   }
   if (!(ctx->pinned & BITFIELD64_BIT(ctx->reg[k])))
      ctx->busy &= ~BITFIELD64_BIT(ctx->reg[k]);
}

/* A result with a home above r31: copied there, its register freed */
static bool
park_def(nir_def *def, void *data)
{
   struct g9p_ctx *ctx = data;

   if (!ctx->home)
      return true;
   for (unsigned c = 0; c < def->num_components; c++) {
      const unsigned k = key(def, c);
      const int r = ctx->reg[k];

      if (ctx->home[k] < 0 || r < 0 || (ctx->pinned & BITFIELD64_BIT(r)))
         continue;
      if (ctx->pending_regs & BITFIELD64_BIT(r))
         flush_loads(ctx);
      if (ctx->home[k] >= G9P_SPILL_HOME) {
         if (!spill_access(ctx, ctx->home[k] - G9P_SPILL_HOME, r, true)) {
            ctx->oom = true;
            ctx->oom_ip = ctx->ip;
            return false;
         }
      } else {
         g9p_mov_to_high(ctx->c, ctx->home[k], r);
      }
      ctx->busy &= ~BITFIELD64_BIT(r);
      ctx->reg[k] = -1;
   }
   return true;
}

/* A NIR register's hardware register, taken at its first use */
static int
nir_reg(struct g9p_ctx *ctx, nir_def *decl)
{
   int r = ctx->reg[key(decl, 0)];

   if (ctx->home && ctx->home[key(decl, 0)] >= 0)
      return ctx->home[key(decl, 0)];

   if (r < 0) {
      r = alloc_reg(ctx);
      if (r < 0)
         return -1;
      ctx->pinned |= BITFIELD64_BIT(r);
      ctx->reg[key(decl, 0)] = r;
   }
   return r;
}

static bool
release_src(nir_src *src, void *data)
{
   struct g9p_ctx *ctx = data;

   for (unsigned i = 0; i < nir_src_num_components(*src); i++)
      release_scalar(ctx, src->ssa, i);
   return true;
}

/* Release the sources whose last use is this instruction, and the temporaries */
static void
release(struct g9p_ctx *ctx, nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
         release_scalar(ctx, alu->src[i].src.ssa, alu->src[i].swizzle[0]);
   } else {
      nir_foreach_src(instr, release_src, ctx);
   }
   ctx->busy &= ~ctx->temps;
   ctx->temps = 0;
}


/*
 * A comparison whose only uses are if conditions: the if compares directly
 * (emit_branch_cmp()) and the 0/~0 value is never built. Building it takes
 * a select/move pair, and two of those in a loop after lanes have left it
 * hang the GPU.
 */
static nir_alu_instr *
branch_compare(nir_def *def)
{
   nir_alu_instr *alu;

   if (!nir_def_is_alu(def))
      return NULL;
   alu = nir_def_as_alu(def);
   switch (alu->op) {
   case nir_op_flt32: case nir_op_fge32: case nir_op_feq32: case nir_op_fneu32:
   case nir_op_ilt32: case nir_op_ige32: case nir_op_ult32: case nir_op_uge32:
   case nir_op_ieq32: case nir_op_ine32:
      break;
   default:
      return NULL;
   }
   nir_foreach_use_including_if(src, def) {
      if (!nir_src_is_if(src))
         return NULL;
   }
   return alu;
}

/*
 * branch_compare() runs the compare at the if, but a load_reg names the
 * register, not its value: a store between the compare and the if (a loop's
 * "i++ < n") or in a branch (compared again for a break, emit_if()) would
 * change what is compared. Such operands get a copy at the compare.
 */
static bool
copy_branch_compare_operands(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);

      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         nir_alu_instr *cmp = nif ? branch_compare(nif->condition.ssa) : NULL;

         if (!cmp)
            continue;
         for (unsigned i = 0; i < 2; i++) {
            nir_def *def = cmp->src[i].src.ssa;

            if (!nir_def_is_intrinsic(def) ||
                nir_def_as_intrinsic(def)->intrinsic != nir_intrinsic_load_reg)
               continue;
            b.cursor = nir_before_instr(&cmp->instr);
            nir_src_rewrite(&cmp->src[i].src, nir_mov(&b, def));
            cmp->src[i].swizzle[0] = 0;
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   return true;
}

/* --- Liveness ------------------------------------------------------------ */

static void
use_scalar(struct g9p_ctx *ctx, nir_def *def, unsigned comp)
{
   unsigned end = ctx->ip;

   /* Used in a loop it is defined outside of: live until the loop's end */
   for (unsigned l = 0; l < ctx->num_loops; l++) {
      if (ctx->loops[l].start <= ctx->ip && ctx->ip <= ctx->loops[l].end &&
          ctx->def_ip[def->index] < ctx->loops[l].start)
         end = MAX2(end, ctx->loops[l].end);
   }
   ctx->last_use[key(def, comp)] = MAX2(ctx->last_use[key(def, comp)], end);

   /*
    * NIR registers (decl_reg, all at the start) take a hardware register
    * only from their first use (from the start of a loop using them) to
    * their last; a load_reg's value keeps its register alive too.
    */
   if (nir_def_is_intrinsic(def)) {
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(def);

      if (intr->intrinsic == nir_intrinsic_decl_reg) {
         unsigned start = ctx->ip;

         for (unsigned l = 0; l < ctx->num_loops; l++) {
            if (ctx->loops[l].start <= ctx->ip && ctx->ip <= ctx->loops[l].end)
               start = MIN2(start, ctx->loops[l].start);
         }
         ctx->reg_first[def->index] = MIN2(ctx->reg_first[def->index], start);
      } else if (intr->intrinsic == nir_intrinsic_load_reg) {
         nir_def *decl = intr->src[0].ssa;

         ctx->last_use[key(decl, 0)] = MAX2(ctx->last_use[key(decl, 0)], end);
      }
   }
}

static bool
use_src(nir_src *src, void *data)
{
   struct g9p_ctx *ctx = data;

   for (unsigned i = 0; i < nir_src_num_components(*src); i++)
      use_scalar(ctx, src->ssa, i);
   return true;
}

/* An if's condition: its value, or the operands of its compare */
static void
use_condition(struct g9p_ctx *ctx, nir_if *nif)
{
   nir_alu_instr *cmp = branch_compare(nif->condition.ssa);

   if (!cmp) {
      use_src(&nif->condition, ctx);
      return;
   }
   for (unsigned i = 0; i < 2; i++)
      use_scalar(ctx, cmp->src[i].src.ssa, cmp->src[i].swizzle[0]);
}

static bool
record_def(nir_def *def, void *data)
{
   struct g9p_ctx *ctx = data;

   ctx->def_ip[def->index] = ctx->ip;
   if (nir_def_is_intrinsic(def) &&
       nir_def_as_intrinsic(def)->intrinsic == nir_intrinsic_decl_reg)
      ctx->decls[ctx->num_decls++] = def;
   return true;
}

/* Numbering (@uses false) and uses (@uses true) in code order */
static void
walk_liveness(struct g9p_ctx *ctx, struct exec_list *list, bool uses)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            ctx->ip++;
            if (!uses) {
               nir_foreach_def(instr, record_def, ctx);
            } else if (instr->type == nir_instr_type_alu) {
               /* ALU sources read only their swizzled components */
               nir_alu_instr *alu = nir_instr_as_alu(instr);

               for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
                  for (unsigned c = 0; c < alu->def.num_components; c++)
                     use_scalar(ctx, alu->src[i].src.ssa, alu->src[i].swizzle[c]);
               }
            } else {
               nir_foreach_src(instr, use_src, ctx);
               if (ctx->stage == MESA_SHADER_VERTEX &&
                   instr->type == nir_instr_type_intrinsic) {
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_input) {
                     const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
                     const unsigned loc = sem.location - VERT_ATTRIB_GENERIC0;
                     if (loc < G9P_MAX_ATTRIBS && ctx->attribs[loc].present) {
                        unsigned end = ctx->ip;
                        for (unsigned l = 0; l < ctx->num_loops; l++)
                           if (ctx->loops[l].start <= ctx->ip && ctx->ip <= ctx->loops[l].end)
                              end = MAX2(end, ctx->loops[l].end);
                        if (ctx->attribs[loc].per_instance)
                           ctx->instance_id_last_use = MAX2(ctx->instance_id_last_use, end);
                        else
                           ctx->vertex_id_last_use = MAX2(ctx->vertex_id_last_use, end);
                     }
                  }
               }
            }
         }
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);

         ctx->ip++;
         if (uses)
            use_condition(ctx, nif);
         walk_liveness(ctx, &nif->then_list, uses);
         /* compared again before a break that ends a branch (emit_if()) */
         if (uses)
            use_condition(ctx, nif);
         walk_liveness(ctx, &nif->else_list, uses);
         if (uses)
            use_condition(ctx, nif);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         unsigned l = ctx->loop_index++;

         if (!uses && l < ctx->num_loops) {
            ctx->loops[l].start = ctx->ip + 1;
         }
         walk_liveness(ctx, &loop->body, uses);
         if (!uses && l < ctx->num_loops)
            ctx->loops[l].end = ctx->ip;
         break;
      }
      default:
         break;
      }
   }
}

/* Register ranges from CFG liveness, intersected with reaching writes. SSA
 * ranges stay as recorded by walk_liveness(). */
struct reg_block_range { unsigned first, last; };

static void
number_reg_blocks(struct exec_list *list, unsigned *ip, struct reg_block_range *blk, unsigned *instr_ip)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *b = nir_cf_node_as_block(node);
         blk[b->index].first = *ip + 1;
         nir_foreach_instr(instr, b) {
            (*ip)++;
            instr_ip[instr->index] = *ip;
         }
         blk[b->index].last = *ip;
         if (blk[b->index].first > blk[b->index].last)
            blk[b->index].first = blk[b->index].last; /* empty block */
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         (*ip)++;
         number_reg_blocks(&nif->then_list, ip, blk, instr_ip);
         number_reg_blocks(&nif->else_list, ip, blk, instr_ip);
         break;
      }
      case nir_cf_node_loop:
         number_reg_blocks(&nir_cf_node_as_loop(node)->body, ip, blk, instr_ip);
         break;
      default:
         break;
      }
   }
}

static void
reg_liveness(struct g9p_ctx *ctx, nir_function_impl *impl, void *mem_ctx)
{
   const unsigned nd = ctx->num_decls, words = BITSET_WORDS(MAX2(nd, 1));
   unsigned *decl_of = rzalloc_array(mem_ctx, unsigned, impl->ssa_alloc); /* decl def index -> d + 1 */

   for (unsigned d = 0; d < nd; d++)
      decl_of[ctx->decls[d]->index] = d + 1;
   nir_metadata_require(impl, nir_metadata_block_index);
   const unsigned ni = nir_index_instrs(impl);
   const unsigned nb = impl->num_blocks;
   struct reg_block_range *blk = rzalloc_array(mem_ctx, struct reg_block_range, nb);
   unsigned *instr_ip = rzalloc_array(mem_ctx, unsigned, MAX2(ni, 1)); /* by instr index */
   BITSET_WORD *gen = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *kill = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *in = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *out = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   unsigned ip = 0;

   number_reg_blocks(&impl->body, &ip, blk, instr_ip);
   nir_foreach_block(b, impl) {
      BITSET_WORD *g = gen + b->index * words, *k = kill + b->index * words;
      nir_foreach_instr(instr, b) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_reg) {
            const unsigned d = decl_of[intr->src[0].ssa->index] - 1;
            if (!BITSET_TEST(k, d))
               BITSET_SET(g, d);
         } else if (intr->intrinsic == nir_intrinsic_store_reg) {
            BITSET_SET(k, decl_of[intr->src[1].ssa->index] - 1);
         }
      }
   }
   for (bool progress = true; progress;) {
      progress = false;
      nir_foreach_block_reverse(b, impl) {
         BITSET_WORD *o = out + b->index * words, *i = in + b->index * words;
         for (unsigned s = 0; s < 2; s++) {
            if (!b->successors[s] || b->successors[s] == impl->end_block)
               continue;
            const BITSET_WORD *si = in + b->successors[s]->index * words;
            for (unsigned w = 0; w < words; w++)
               o[w] |= si[w];
         }
         for (unsigned w = 0; w < words; w++) {
            const BITSET_WORD n = gen[b->index * words + w] | (o[w] & ~kill[b->index * words + w]);
            if (n != i[w]) {
               i[w] = n;
               progress = true;
            }
         }
      }
   }
   /* forward: a write reaches the block (an undefined value needs no register: uninitialised paths) */
   BITSET_WORD *din = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   BITSET_WORD *dout = rzalloc_array(mem_ctx, BITSET_WORD, nb * words);
   for (bool progress = true; progress;) {
      progress = false;
      nir_foreach_block(b, impl) {
         BITSET_WORD *di = din + b->index * words, *dd = dout + b->index * words;
         nir_foreach_pred(p, b) {
            if (p->index >= nb)
               continue;
            for (unsigned w = 0; w < words; w++)
               di[w] |= dout[p->index * words + w];
         }
         for (unsigned w = 0; w < words; w++) {
            const BITSET_WORD n = di[w] | kill[b->index * words + w];
            if (n != dd[w]) {
               dd[w] = n;
               progress = true;
            }
         }
      }
   }
   for (unsigned i = 0; i < nb * words; i++) {
      in[i] &= din[i];
      out[i] &= dout[i];
   }
   unsigned *lo = ralloc_array(mem_ctx, unsigned, MAX2(nd, 1)), *hi = rzalloc_array(mem_ctx, unsigned, MAX2(nd, 1));
   memset(lo, 0xff, MAX2(nd, 1) * sizeof(unsigned));
#define REG_SPAN(d, a, z) do { lo[d] = MIN2(lo[d], (a)); hi[d] = MAX2(hi[d], (z)); } while (0)
   nir_foreach_block(b, impl) {
      for (unsigned d = 0; d < nd; d++) {
         if (BITSET_TEST(in + b->index * words, d))
            REG_SPAN(d, blk[b->index].first, blk[b->index].first);
         if (BITSET_TEST(out + b->index * words, d))
            REG_SPAN(d, blk[b->index].last, blk[b->index].last);
      }
      nir_foreach_instr(instr, b) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         const unsigned at = instr_ip[instr->index];
         if (intr->intrinsic == nir_intrinsic_load_reg) {
            const unsigned d = decl_of[intr->src[0].ssa->index] - 1;
            REG_SPAN(d, at, MAX2(at, ctx->last_use[key(&intr->def, 0)]));
         } else if (intr->intrinsic == nir_intrinsic_store_reg) {
            const unsigned d = decl_of[intr->src[1].ssa->index] - 1;
            REG_SPAN(d, at, at);
         }
      }
   }
   /* in+out over a loop: a register live into a block of a loop is live over the whole block range
    * between; the hull covers it. Replace the walk's stretched ranges. */
   for (unsigned d = 0; d < nd; d++) {
      const unsigned k = key(ctx->decls[d], 0);
      if (lo[d] == UINT_MAX)
         continue;
      ctx->reg_first[ctx->decls[d]->index] = lo[d];
      ctx->last_use[k] = hi[d];
   }
}
#undef REG_SPAN

/* Exactly the loop records visited by walk_liveness(), including nested
 * loops in either arm. Allocate before its two traversals. */
static unsigned
count_loop_records(struct exec_list *list)
{
   unsigned count = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         count += 1 + count_loop_records(&nir_cf_node_as_loop(node)->body);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count += count_loop_records(&nif->then_list) + count_loop_records(&nif->else_list);
      }
   }
   return count;
}

/* --- Code ---------------------------------------------------------------- */

/* The common-store slot of the storage buffer @index refers to (@flags on the binding) */
static int
buffer_slot_flags(struct g9p_ctx *ctx, nir_src index, unsigned flags)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(index.ssa, 0));
   nir_intrinsic_instr *intr;

   if (!nir_scalar_is_intrinsic(s))
      return -1;
   intr = nir_def_as_intrinsic(s.def);
   if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
      s = nir_scalar_chase_movs(nir_get_scalar(intr->src[0].ssa, 0));
      if (!nir_scalar_is_intrinsic(s))
         return -1;
      intr = nir_def_as_intrinsic(s.def);
   }
   /* an array's element by a constant index (Zink keeps all uniform blocks in one array) */
   if (intr->intrinsic != nir_intrinsic_vulkan_resource_index ||
       !nir_src_is_const(intr->src[0]))
      return -1;

   return g9p_buffer_slot(ctx->out, nir_intrinsic_desc_set(intr),
                          nir_intrinsic_binding(intr) |
                             nir_src_as_uint(intr->src[0]) << G9P_BINDING_ELEMENT_SHIFT | flags);
}

static int
buffer_slot(struct g9p_ctx *ctx, nir_src index)
{
   return buffer_slot_flags(ctx, index, 0);
}

/*
 * dst = (a COND b) ? x : y as a predicated copy: y, then x under a mask
 * level for the lanes whose compare passed. Apple's select/move pair
 * (g9p_sel()/g9p_movf()) misbehaves while lanes are masked off: two of them
 * in a branch or after a loop break hang the GPU.
 */
static void
emit_select(struct g9p_ctx *ctx, unsigned cond, bool is_float, int a, int b, int x, int y,
            int dst)
{
   g9p_add_imm(ctx->c, dst, y, 0);
   g9p_cmp_reg(ctx->c, cond, a, b, is_float);
   g9p_push_if(ctx->c, ctx->st, false);
   g9p_add_imm(ctx->c, dst, x, 0);
   g9p_pop_levels(ctx->c, ctx->st, 1);
}

/* dst = (a COND b) ? x : y, with constant x and y (no temp registers needed) */
static bool
emit_select_const(struct g9p_ctx *ctx, unsigned cond, bool is_float, int a, int b,
                  uint32_t x, uint32_t y, int dst)
{
   g9p_mov_imm(ctx->c, dst, y);
   g9p_cmp_reg(ctx->c, cond, a, b, is_float);
   g9p_push_if(ctx->c, ctx->st, false);
   g9p_mov_imm(ctx->c, dst, x);
   g9p_pop_levels(ctx->c, ctx->st, 1);
   return true;
}

static bool emit_alu_op(struct g9p_ctx *ctx, nir_alu_instr *alu, const int *r,
                        int dst);

static bool
only_tex_uses(nir_def *def)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_tex)
         return false;

      /* arrays and cubes take their coordinates in registers (emit_tex_layered()) */
      const nir_tex_instr *tex = nir_instr_as_tex(nir_src_use_instr(src));

      if (tex->is_array || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
          tex->sampler_dim == GLSL_SAMPLER_DIM_3D || tex->op == nir_texop_txf_ms ||
          tex->op == nir_texop_txl || tex->op == nir_texop_txb)
         return false;
   }
   return true;
}

static int varying_component(const struct g9p_ctx *ctx, nir_scalar s);

/* @def (a vector of varyings) is only the coordinates of samples */
static bool
only_coord_uses(nir_def *def)
{
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_tex)
         return false;

      const nir_tex_instr *tex = nir_instr_as_tex(nir_src_use_instr(src));
      const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);

      if (ci < 0 || &tex->src[ci].src != src)
         return false;
   }
   return true;
}

/*
 * vecN: no code when only texture coordinates read straight from two
 * consecutive varying components use it (emit_tex() iterates them itself),
 * else each component copied into its own register
 */
static bool
emit_vec(struct g9p_ctx *ctx, nir_alu_instr *alu)
{
   nir_scalar s0 = nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa,
                                                         alu->src[0].swizzle[0]));

   /* a buffer descriptor with its offset zeroed: resolved where it is used */
   if (nir_scalar_is_intrinsic(s0) &&
       (nir_def_as_intrinsic(s0.def)->intrinsic == nir_intrinsic_load_vulkan_descriptor ||
        nir_def_as_intrinsic(s0.def)->intrinsic == nir_intrinsic_vulkan_resource_index))
      return true;
   if (only_tex_uses(&alu->def) && alu->def.num_components >= 2 &&
       varying_component(ctx, nir_get_scalar(&alu->def, 0)) >= 0 &&
       varying_component(ctx, nir_get_scalar(&alu->def, 1)) ==
          varying_component(ctx, nir_get_scalar(&alu->def, 0)) + 1) {
      release(ctx, &alu->instr);
      return true;
   }
   for (unsigned c = 0; c < alu->def.num_components; c++) {
      nir_scalar v = nir_get_scalar(alu->src[c].src.ssa, alu->src[c].swizzle[0]);
      uint32_t imm;
      int src, dst;

      if (!ctx->last_use[key(&alu->def, c)])
         continue;
      if (is_const(v, &imm)) {
         dst = alloc_reg(ctx);
         if (dst < 0)
            return false;
         g9p_mov_imm(ctx->c, dst, imm);
      } else {
         src = src_reg(ctx, v);
         dst = alloc_reg(ctx);
         if (src < 0 || dst < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, dst, src, src, false);
      }
      ctx->reg[key(&alu->def, c)] = dst;
   }
   release(ctx, &alu->instr);
   return true;
}
#include "g9p_a9_alu.h"
static int shift_amount(struct g9p_ctx *ctx, nir_alu_instr *alu, int amount);

static bool
emit_alu(struct g9p_ctx *ctx, nir_alu_instr *alu)
{
   const unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
   nir_scalar s[3] = { 0 };
   int r[3] = { -1, -1, -1 };
   uint32_t imm;
   int dst;

   if (nir_op_is_vec(alu->op) && alu->def.bit_size == 32)
      return emit_vec(ctx, alu);
   if (alu->def.num_components != 1 || alu->def.bit_size != 32) {
      fprintf(stderr, "g9p: %s: only 32-bit scalar ALU\n", nir_op_infos[alu->op].name);
      return false;
   }
   for (unsigned i = 0; i < num_inputs; i++)
      s[i] = nir_get_scalar(alu->src[i].src.ssa, alu->src[i].swizzle[0]);
   G9P_A9_ALU_PACK_HALF();
   G9P_A9_ALU_LITERAL_FMA();
   /* compared where it is used (emit_branch_cmp()) */
   if (branch_compare(&alu->def))
      return true;

   if (alu->op == nir_op_mov && nir_scalar_is_intrinsic(s[0]) && s[0].comp == 0) {
      nir_intrinsic_op iop = nir_def_as_intrinsic(s[0].def)->intrinsic;

      /* a binding index: resolved where it is used (buffer_slot()) */
      if (iop == nir_intrinsic_load_vulkan_descriptor ||
          iop == nir_intrinsic_vulkan_resource_index)
         return true;
   }

   /* a vertex shader's uniform as an operand, no register for it (g9p_alu2_uniform()) */
   if (num_inputs == 2 && ctx->uni) {
      unsigned op = 0;

      switch (alu->op) {
      case nir_op_fadd: op = G9P_FADD; break;
      case nir_op_fmul: op = G9P_FMUL; break;
      case nir_op_iadd: op = G9P_IADD; break;
      case nir_op_imul: op = G9P_IMUL; break;
      case nir_op_iand: op = G9P_AND; break;
      case nir_op_ior: op = G9P_OR; break;
      case nir_op_ixor: op = G9P_XOR; break;
      default: break;
      }
      const int u0 = op ? uni_of(ctx, s[0]) : -1, u1 = op ? uni_of(ctx, s[1]) : -1;

      if (u0 >= 0 || u1 >= 0) {
         const int u = u0 >= 0 ? u0 : u1;
         const int rb = src_reg(ctx, u0 >= 0 ? s[1] : s[0]);

         if (rb < 0)
            return false;
         release(ctx, &alu->instr);
         dst = alloc_reg(ctx);
         if (dst < 0)
            return false;
         g9p_alu2_uniform(ctx->c, op, dst, u, rb);
         ctx->reg[key(&alu->def, 0)] = dst;
         return true;
      }
   }

   /* dst = src + small immediate */
   if (alu->op == nir_op_iadd) {
      if (is_const(s[0], &imm) && imm < 0x40) {
         nir_scalar t = s[0];

         s[0] = s[1];
         s[1] = t;
      }
      if (is_const(s[1], &imm) && imm < 0x40) {
         r[0] = src_reg(ctx, s[0]);
         if (r[0] >= 0)
            r[0] = one_src(ctx, r[0]);
         if (r[0] < 0)
            return false;
         release(ctx, &alu->instr);
         dst = G9P_A9_ALU_SINGLE_DEST();
         if (dst < 0)
            return false;
         g9p_add_imm(ctx->c, dst, r[0], imm);
         ctx->reg[key(&alu->def, 0)] = dst;
         return true;
      }
   }
   if (alu->op == nir_op_mov && is_const(s[0], &imm)) {
      release(ctx, &alu->instr);
      dst = G9P_A9_ALU_SINGLE_DEST();
      if (dst < 0)
         return false;
      g9p_mov_imm(ctx->c, dst, imm);
      ctx->reg[key(&alu->def, 0)] = dst;
      return true;
   }

   /* b32csel with constant true/false value(s): write immediates directly to dst
    * instead of holding up to two extra const_reg temporaries across the compare. */
   if (alu->op == nir_op_b32csel) {
      uint32_t imm1 = 0, imm2 = 0;
      const bool c1 = is_const(s[1], &imm1), c2 = is_const(s[2], &imm2);

      if (c1 || c2) {
         ctx->zero_temp = -1;
         ctx->share_zero = true;
         r[0] = src_reg(ctx, s[0]);
         if (r[0] >= 0 && !c1)
            r[1] = src_reg(ctx, s[1]);
         if (r[0] >= 0 && (c1 || r[1] >= 0) && !c2)
            r[2] = src_reg(ctx, s[2]);
         const int zero = (r[0] >= 0 && (c1 || r[1] >= 0) && (c2 || r[2] >= 0))
            ? (ctx->zero_temp >= 0 ? ctx->zero_temp : const_reg(ctx, 0))
            : -1;
         ctx->share_zero = false;
         if (zero < 0)
            return false;
         dst = alloc_reg(ctx);
         if (dst < 0)
            return false;
         ctx->reg[key(&alu->def, 0)] = dst;
         /* cond == 0 ? y : x */
         if (c1)
            g9p_mov_imm(ctx->c, dst, imm1);
         else
            g9p_add_imm(ctx->c, dst, r[1], 0);
         g9p_cmp_reg(ctx->c, G9P_EQ, r[0], zero, false);
         g9p_push_if(ctx->c, ctx->st, false);
         if (c2)
            g9p_mov_imm(ctx->c, dst, imm2);
         else
            g9p_add_imm(ctx->c, dst, r[2], 0);
         g9p_pop_levels(ctx->c, ctx->st, 1);
         release(ctx, &alu->instr);
         return true;
      }
   }

   /* nothing is released between these: one zero serves every uniform operand's copy */
   ctx->zero_temp = -1;
   ctx->share_zero = true;
   for (unsigned i = 0; i < num_inputs; i++) {
      r[i] = src_reg(ctx, s[i]);
      if (r[i] < 0) {
         ctx->share_zero = false;
         return false;
      }
   }
   ctx->share_zero = false;

   /*
    * The destination may reuse a dying source (the hardware reads sources
    * first), except in multi-instruction sequences: they read their sources
    * (and temporaries) after the first wrote the destination, so they
    * release only afterwards.
    */
   switch (alu->op) {
   case nir_op_flt32: case nir_op_fge32: case nir_op_feq32: case nir_op_fneu32:
   case nir_op_ilt32: case nir_op_ige32: case nir_op_ult32: case nir_op_uge32:
   case nir_op_ieq32: case nir_op_ine32: case nir_op_b32csel:
   case nir_op_fmin: case nir_op_fmax: case nir_op_imin: case nir_op_imax:
   case nir_op_umin: case nir_op_umax:
   case nir_op_fneg: case nir_op_fabs: case nir_op_inot: case nir_op_ineg:
   case nir_op_fsin: case nir_op_fcos: case nir_op_fsign: case nir_op_b2f32:
   case nir_op_b2i32: case nir_op_slt: case nir_op_sge: case nir_op_seq: case nir_op_sne:
   case nir_op_flrp: {
      bool ok;

      dst = alloc_reg(ctx);
      if (dst < 0)
         return false;
      ctx->reg[key(&alu->def, 0)] = dst;
      ok = emit_alu_op(ctx, alu, r, dst);
      release(ctx, &alu->instr);
      return ok;
   }
   default:
      /*
       * Before the release: a copy must not land on the other source, whose
       * register the release may free
       */
      if (alu->op == nir_op_ishl || alu->op == nir_op_ushr || alu->op == nir_op_u2f32 ||
          alu->op == nir_op_i2f32 || alu->op == nir_op_f2u32 || alu->op == nir_op_f2i32) {
         r[0] = one_src(ctx, r[0]);
         if (r[0] < 0)
            return false;
      }
      if (alu->op == nir_op_ishl || alu->op == nir_op_ushr || alu->op == nir_op_ishr) {
         r[1] = shift_amount(ctx, alu, r[1]);
         if (r[1] < 0)
            return false;
      }
      release(ctx, &alu->instr);
      dst = alloc_reg(ctx);
      if (dst < 0)
         return false;
      ctx->reg[key(&alu->def, 0)] = dst;
      return emit_alu_op(ctx, alu, r, dst);
   }
}

/*
 * A fragment shader buffer's first dword in the common store: after the
 * textures and the buffers before it, as used in the previous compile pass. The
 * first pass only sizes them (the code has the same length).
 */
static unsigned
fs_buffer_base(const struct g9p_ctx *ctx, unsigned slot)
{
   assert(!ctx->fs_map);
   unsigned u = g9p_fs_buf_base(ctx->tex_total);

   for (unsigned k = 0; k < slot; k++)
      u += ctx->prev_dwords[k];
   return u;
}

/*
 * The common-store dword of a fragment shader's buffer dword, as a uniform operand.
 * Operands stop at 511 (Apple's 099a and 410e): a shader over that takes only
 * the dwords it reads (fs_map, as Apple's compiler packs them).
 */
static unsigned
fs_dword(struct g9p_ctx *ctx, unsigned slot, unsigned dword)
{
   BITSET_SET(ctx->fs_used[slot], dword);
   return ctx->fs_map ? ctx->fs_map[slot * G9P_FS_BUF_DWORDS + dword]
                      : fs_buffer_base(ctx, slot) + dword;
}

/*
 * A shift's amount, masked to 0-31 as NIR's shifts are: the hardware's shifts
 * by 32 or more give 0 (measured: 1 << 0xfffffffe read 0, not 1 << 30).
 * Called before the sources are released: its temporaries must not land on
 * the value being shifted (textureSize's size >> lod read 1 for 40 >> 0).
 */
static int
shift_amount(struct g9p_ctx *ctx, nir_alu_instr *alu, int amount)
{
   int mask, t;

   if (nir_src_is_const(alu->src[1].src))
      return amount;
   mask = const_reg(ctx, 31);
   t = alloc_temp(ctx);
   if (mask < 0 || t < 0)
      return -1;
   g9p_alu2(ctx->c, G9P_AND, t, amount, mask, false);
   return t;
}

/* The op itself, sources in @r, destination @dst */
static bool
emit_alu_op(struct g9p_ctx *ctx, nir_alu_instr *alu, const int *r, int dst)
{
   switch (alu->op) {
   case nir_op_mov:
      g9p_add_imm(ctx->c, dst, r[0], 0);
      return true;
   case nir_op_iadd:
      g9p_alu2(ctx->c, G9P_IADD, dst, r[0], r[1], false);
      return true;
   case nir_op_isub:
      g9p_alu2(ctx->c, G9P_ISUB, dst, r[0], r[1], false);
      return true;
   case nir_op_imul:
      g9p_alu2(ctx->c, G9P_IMUL, dst, r[0], r[1], false);
      return true;
   case nir_op_iand:
      g9p_alu2(ctx->c, G9P_AND, dst, r[0], r[1], false);
      return true;
   case nir_op_ior:
      g9p_alu2(ctx->c, G9P_OR, dst, r[0], r[1], false);
      return true;
   case nir_op_ixor:
      g9p_alu2(ctx->c, G9P_XOR, dst, r[0], r[1], false);
      return true;
   case nir_op_ishl: {
      const int a = one_src(ctx, r[0]);

      if (a < 0)
         return false;
      /* the A8: a constant amount in Apple's literal form (g9p_shift_imm()) */
      if (g5p_usc_g4p && !ctx->c->fragment && nir_src_is_const(alu->src[1].src)) {
         g9p_shift_imm(ctx->c, dst, a, nir_alu_src_as_uint(alu->src[1]) & 31, false);
      } else {
         g9p_shift(ctx->c, dst, a, r[1], false);
      }
      return true;
   }
   case nir_op_ushr: {
      const int a = one_src(ctx, r[0]);

      if (a < 0)
         return false;
      /* the A8: a constant amount in Apple's literal form (g9p_shift_imm()) */
      if (g5p_usc_g4p && !ctx->c->fragment && nir_src_is_const(alu->src[1].src)) {
         g9p_shift_imm(ctx->c, dst, a, nir_alu_src_as_uint(alu->src[1]) & 31, true);
      } else {
         g9p_shift(ctx->c, dst, a, r[1], true);
      }
      return true;
   }
   case nir_op_ishr:
      g9p_alu2(ctx->c, G9P_ISHR, dst, r[0], r[1], false);
      return true;
   case nir_op_fadd:
      g9p_alu2(ctx->c, G9P_FADD, dst, r[0], r[1], false);
      return true;
   case nir_op_fmul:
      g9p_alu2(ctx->c, G9P_FMUL, dst, r[0], r[1], false);
      return true;
   case nir_op_ffma:
      g9p_ffma(ctx->c, dst, r[0], r[1], r[2]);
      return true;
   case nir_op_u2f32: {
      const int a = one_src(ctx, r[0]);

      if (a < 0)
         return false;
      g9p_convert(ctx->c, dst, a, G9P_U2F);
      return true;
   }
   case nir_op_i2f32: {
      const int a = one_src(ctx, r[0]);

      if (a < 0)
         return false;
      g9p_convert(ctx->c, dst, a, G9P_I2F);
      return true;
   }
   case nir_op_f2u32: {
      const int a = one_src(ctx, r[0]);

      if (a < 0)
         return false;
      g9p_convert(ctx->c, dst, a, G9P_F2U);
      return true;
   }
   case nir_op_f2i32: {
      const int a = one_src(ctx, r[0]);

      if (a < 0)
         return false;
      g9p_convert(ctx->c, dst, a, G9P_F2I);
      return true;
   }

   case nir_op_ffloor:
      g9p_funary(ctx->c, G9P_FFLOOR, dst, r[0]);
      return true;
   case nir_op_frcp:
      g9p_funary(ctx->c, G9P_FRCP, dst, r[0]);
      return true;
   case nir_op_frsq:
      g9p_funary(ctx->c, G9P_FRSQ, dst, r[0]);
      return true;
   case nir_op_flog2:
      g9p_funary(ctx->c, G9P_FLOG2, dst, r[0]);
      return true;
   case nir_op_fexp2:
      g9p_funary(ctx->c, G9P_FEXP2, dst, r[0]);
      return true;

   case nir_op_fsin:
   case nir_op_fcos: {
      /*
       * As Apple's compiler: turns = x / 2pi (+ 1/4 for cos), its fraction
       * times 4, then the two hardware steps, multiplied.
       */
      int k = const_reg(ctx, fui(0.15915494309189535f));
      int q = const_reg(ctx, fui(alu->op == nir_op_fcos ? 0.25f : 0.0f));
      int t = alloc_temp(ctx);

      if (k < 0 || q < 0 || t < 0)
         return false;
      g9p_ffma(ctx->c, dst, r[0], k, q);
      g9p_funary(ctx->c, G9P_FFLOOR, t, dst);
      g9p_alu2(ctx->c, G9P_FADD | G9P_NEG_B, dst, dst, t, false);
      g9p_mov_imm(ctx->c, k, fui(4.0f));
      g9p_alu2(ctx->c, G9P_FMUL, dst, dst, k, false);
      g9p_funary(ctx->c, G9P_FSIN1, t, dst);
      g9p_funary(ctx->c, G9P_FSIN2, k, t);
      g9p_alu2(ctx->c, G9P_FMUL, dst, t, k, false);
      return true;
   }
   case nir_op_fsign: {
      /* 0, then 1 where x > 0, -1 where x < 0 */
      int zero = const_reg(ctx, 0), one = const_reg(ctx, fui(1.0f)),
          minus = const_reg(ctx, fui(-1.0f));

      if (zero < 0 || one < 0 || minus < 0)
         return false;
      emit_select(ctx, G9P_FLT, true, zero, r[0], one, zero, dst);
      g9p_cmp_reg(ctx->c, G9P_FLT, r[0], zero, true);
      g9p_push_if(ctx->c, ctx->st, false);
      g9p_add_imm(ctx->c, dst, minus, 0);
      g9p_pop_levels(ctx->c, ctx->st, 1);
      return true;
   }
   case nir_op_b2f32:
   case nir_op_b2i32: {
      /* booleans are 0 / ~0 */
      int one = const_reg(ctx, alu->op == nir_op_b2f32 ? fui(1.0f) : 1);

      if (one < 0)
         return false;
      g9p_alu2(ctx->c, G9P_AND, dst, r[0], one, false);
      return true;
   }

   case nir_op_flrp: {
      /* a + (b - a) * t */
      int t = alloc_temp(ctx);

      if (t < 0)
         return false;
      g9p_alu2(ctx->c, G9P_FADD | G9P_NEG_B, t, r[1], r[0], false);
      g9p_ffma(ctx->c, dst, t, r[2], r[0]);
      return true;
   }

   /* float results 1.0 / 0.0 (step()) */
   case nir_op_slt:
      return emit_select_const(ctx, G9P_FLT, true, r[0], r[1], fui(1.0f), 0, dst);
   case nir_op_sge:
      return emit_select_const(ctx, G9P_FLT, true, r[0], r[1], 0, fui(1.0f), dst);
   case nir_op_seq:
      return emit_select_const(ctx, G9P_FEQ, true, r[0], r[1], fui(1.0f), 0, dst);
   case nir_op_sne:
      return emit_select_const(ctx, G9P_FEQ, true, r[0], r[1], 0, fui(1.0f), dst);

   case nir_op_flt32:
      return emit_select_const(ctx, G9P_FLT, true, r[0], r[1], ~0u, 0, dst);
   case nir_op_fge32:
      return emit_select_const(ctx, G9P_FLT, true, r[0], r[1], 0, ~0u, dst);
   case nir_op_feq32:
      return emit_select_const(ctx, G9P_FEQ, true, r[0], r[1], ~0u, 0, dst);
   case nir_op_fneu32:
      return emit_select_const(ctx, G9P_FEQ, true, r[0], r[1], 0, ~0u, dst);
   case nir_op_ilt32:
      return emit_select_const(ctx, G9P_SLT, false, r[0], r[1], ~0u, 0, dst);
   case nir_op_ige32:
      return emit_select_const(ctx, G9P_SLT, false, r[0], r[1], 0, ~0u, dst);
   case nir_op_ult32:
      return emit_select_const(ctx, G9P_ULT, false, r[0], r[1], ~0u, 0, dst);
   case nir_op_uge32:
      return emit_select_const(ctx, G9P_ULT, false, r[0], r[1], 0, ~0u, dst);
   case nir_op_ieq32:
      return emit_select_const(ctx, G9P_EQ, false, r[0], r[1], ~0u, 0, dst);
   case nir_op_ine32:
      return emit_select_const(ctx, G9P_EQ, false, r[0], r[1], 0, ~0u, dst);

   case nir_op_b32csel: {
      int zero = const_reg(ctx, 0);

      if (zero < 0)
         return false;
      /* cond == 0 ? y : x */
      emit_select(ctx, G9P_EQ, false, r[0], zero, r[2], r[1], dst);
      return true;
   }
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax: {
      const unsigned cond =
         (alu->op == nir_op_fmin || alu->op == nir_op_fmax) ? G9P_FLT :
         (alu->op == nir_op_imin || alu->op == nir_op_imax) ? G9P_SLT : G9P_ULT;
      const bool is_min =
         alu->op == nir_op_fmin || alu->op == nir_op_imin || alu->op == nir_op_umin;

      emit_select(ctx, cond, cond == G9P_FLT, r[0], r[1], is_min ? r[0] : r[1],
                  is_min ? r[1] : r[0], dst);
      return true;
   }

   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_inot:
   case nir_op_ineg: {
      const uint32_t k = alu->op == nir_op_fneg ? 0x80000000u :
                         alu->op == nir_op_fabs ? 0x7fffffffu :
                         alu->op == nir_op_inot ? ~0u : 0;
      int rk = const_reg(ctx, k);

      if (rk < 0)
         return false;
      if (alu->op == nir_op_fabs)
         g9p_alu2(ctx->c, G9P_AND, dst, r[0], rk, false);
      else if (alu->op == nir_op_ineg)
         g9p_alu2(ctx->c, G9P_ISUB, dst, rk, r[0], false);
      else
         g9p_alu2(ctx->c, G9P_XOR, dst, r[0], rk, false);
      return true;
   }
   default:
      fprintf(stderr, "g9p: ALU op %s not supported yet\n", nir_op_infos[alu->op].name);
      return false;
   }
}

/* Keep r[@r] (a store's value) until the end of the program */
static void
pin(struct g9p_ctx *ctx, int r)
{
   ctx->pinned |= BITFIELD64_BIT(r);
   ctx->temps &= ~BITFIELD64_BIT(r);
   ctx->busy |= BITFIELD64_BIT(r);
}

/*
 * A fragment shader's storage buffer to write: the slot holding its address. Common store
 * slots hold a fragment shader's buffer contents, so a real binding's address is a slot of
 * its own (G9P_BINDING_ADDR); the overflow targets' "buffers" hold their address already.
 */
static int
fs_addr_slot(struct g9p_ctx *ctx, int slot)
{
   if (slot < 0 || ctx->out->buffers[slot].set == G9P_OVERFLOW_TARGETS)
      return slot;
   return g9p_buffer_slot(ctx->out, ctx->out->buffers[slot].set,
                          ctx->out->buffers[slot].binding | G9P_BINDING_ADDR);
}

/*
 * Loads/stores through a slot address in the common store: storage buffers
 * and push constants. @base is added to the register offset.
 */
static bool
emit_mem(struct g9p_ctx *ctx, nir_intrinsic_instr *intr, int slot, nir_scalar offset,
         unsigned base, nir_src *value)
{
   unsigned bits = value ? nir_src_bit_size(*value) : intr->def.bit_size;
   unsigned comps = value ? nir_src_num_components(*value) : intr->def.num_components;
   int off, pair, data;

   if (slot < 0 || bits != 32 || comps != 1) {
      fprintf(stderr, "g9p: %s: only one 32-bit value through a plain binding\n",
              nir_intrinsic_infos[intr->intrinsic].name);
      return false;
   }

   /* A target past what a pixel holds: to memory, the address from the common store */
   if (value && ctx->stage == MESA_SHADER_FRAGMENT) {
      slot = fs_addr_slot(ctx, slot);
      if (slot < 0)
         return false;
      off = src_reg(ctx, offset);
      data = src_reg(ctx, nir_get_scalar(value->ssa, 0));
      if (off < 0 || data < 0)
         return false;
      off = low_reg(ctx, off);
      if (off < 0)
         return false;
      pair = alloc_pair(ctx);
      if (pair < 0)
         return false;
      ctx->temps |= BITFIELD64_RANGE(pair, 2);
      ctx->out->buffers[slot].dwords = MAX2(ctx->out->buffers[slot].dwords, 2);
      BITSET_SET(ctx->fs_used[slot], 1);
      g9p_addr(ctx->c, pair, fs_dword(ctx, slot, 0), off, 0, false);
      /*
       * Apple's fragment store (metal-tt): its compare first, without which the store
       * writes nothing, then two words with the pair without the low bit
       */
      G9P_EMIT(ctx->c, 0x0182, 0x0101, 0x0120, 0x0129, 0x0110, 0xa1bd, 0x00b0);
      G9P_EMIT(ctx->c, 0x2371, pair << 10 | 0x80 | data << 1);
      ctx->out->uses_discard = true; /* no opaque pass with side effects */
      /* nothing rewrites a store's registers before a wait (a10/MESA.md, vertex stores) */
      g9p_wait(ctx->c);
      release(ctx, &intr->instr);
      return true;
   }

   /* fragment shaders: the buffer's contents in the common store */
   if (ctx->stage == MESA_SHADER_FRAGMENT) {
      const unsigned byte = base + (nir_scalar_is_const(offset) ? nir_scalar_as_uint(offset) : 0);
      int zero;

      if (!value && (!nir_scalar_is_const(offset) || byte / 4 >= G9P_FS_BUF_DWORDS) &&
          !(byte % 4)) {
         /*
          * A dynamic offset (WebGPU/Tint's clamped array indexing): a memory load through the
          * buffer's address, which a slot of its own holds (G9P_BINDING_ADDR); Apple's fragment
          * load form (g9p_mem_at())
          */
         const int aslot = g9p_buffer_slot(ctx->out, ctx->out->buffers[slot].set,
                                           ctx->out->buffers[slot].binding | G9P_BINDING_ADDR);
         uint64_t pair_bits;

         if (aslot < 0)
            return false;
         off = src_reg(ctx, offset);
         if (off < 0)
            return false;
         if (base) {
            int rb = const_reg(ctx, base);
            int t = alloc_temp(ctx);

            if (t < 0 || rb < 0)
               return false;
            g9p_alu2(ctx->c, G9P_IADD, t, off, rb, false);
            off = t;
         }
         off = low_reg(ctx, off);
         if (off < 0)
            return false;
         pair = alloc_pair(ctx);
         if (pair < 0)
            return false;
         pair_bits = BITFIELD64_RANGE(pair, 2);
         ctx->temps |= pair_bits;
         ctx->out->buffers[aslot].dwords = MAX2(ctx->out->buffers[aslot].dwords, 2);
         BITSET_SET(ctx->fs_used[aslot], 1);
         g9p_addr(ctx->c, pair, fs_dword(ctx, aslot, 0), off, 0, false);
         ctx->temps &= ~pair_bits;
         release(ctx, &intr->instr);
         data = alloc_reg(ctx);
         if (data < 0)
            return false;
         g9p_fs_load(ctx->c, G9P_SIZE_U32, data, pair);
         g9p_wait(ctx->c);
         ctx->busy &= ~pair_bits;
         ctx->busy |= BITFIELD64_BIT(data);
         ctx->reg[key(&intr->def, 0)] = data;
         return true;
      }
      if (value || !nir_scalar_is_const(offset) || byte % 4 ||
          byte / 4 >= G9P_FS_BUF_DWORDS) {
         fprintf(stderr, "g9p: %s in a fragment shader: only constant offsets below %u\n",
                 nir_intrinsic_infos[intr->intrinsic].name, 4 * G9P_FS_BUF_DWORDS);
         return false;
      }
      ctx->out->buffers[slot].dwords = MAX2(ctx->out->buffers[slot].dwords, byte / 4 + 1);
      zero = const_reg(ctx, 0);
      release(ctx, &intr->instr);
      data = alloc_reg(ctx);
      if (zero < 0 || data < 0)
         return false;
      g9p_mov_uniform(ctx->c, data, fs_dword(ctx, slot, byte / 4), zero);
      ctx->reg[key(&intr->def, 0)] = data;
      return true;
   }

   /*
    * Vertex shaders store after their outputs, as Apple's (xfb1, xfb5.metal),
    * with the registers kept until then; the constant part of the offset is
    * the store's dword offset, so one record needs one address
    */
   if (value && ctx->stage == MESA_SHADER_VERTEX) {
      nir_scalar at = offset;
      unsigned dword = 0;

      if (nir_scalar_is_alu(offset) && nir_scalar_alu_op(offset) == nir_op_iadd) {
         nir_scalar k = nir_scalar_chase_alu_src(offset, 1);

         if (nir_scalar_is_const(k) && !(nir_scalar_as_uint(k) & 3) &&
             nir_scalar_as_uint(k) < 4 * 64) {
            at = nir_scalar_chase_alu_src(offset, 0);
            dword = nir_scalar_as_uint(k) / 4;
         }
      }
      off = src_reg(ctx, at);
      data = src_reg(ctx, nir_get_scalar(value->ssa, 0));
      if (off < 0 || data < 0 || ctx->num_vs_stores == ARRAY_SIZE(ctx->vs_stores))
         return false;
      pin(ctx, off);
      if (ctx->repeat_loads) {
         /* out of registers before: the value waits above r31, out of everyone's way */
         const int high = 32 + ctx->num_homes + ctx->num_vs_high;

         if (high >= 124)
            return false;
         ctx->num_vs_high++;
         g9p_alu2(ctx->c, G9P_OR, high, data, data, false);
         data = high;
      } else {
         pin(ctx, data);
      }
      ctx->vs_stores[ctx->num_vs_stores++] =
         (struct g9p_vs_store){ .slot = slot, .off = off, .data = data, .dword = dword };
      release(ctx, &intr->instr);
      return true;
   }

   /*
    * Vertex shaders: a buffer dword at a constant offset from the common store
    * (g9p_vs_buf_base()): the draw copies it there. A memory load waits for its data, and the
    * aquarium's fish shader made 265 of them per vertex.
    */
   if (ctx->stage == MESA_SHADER_VERTEX && !value && nir_scalar_is_const(offset) &&
       !getenv("G9P_NO_VS_UNIFORMS")) {
      const unsigned byte = base + nir_scalar_as_uint(offset);
      unsigned before = 0;

      for (int k = 0; k < slot; k++)
         before += ctx->prev_dwords[k];
      const unsigned vs_base = g9p_vs_buf_base(ctx->tex_total);

      if (!(byte % 4) && before + byte / 4 < G9P_VS_BUF_DWORDS &&
          vs_base + before + byte / 4 < G9P_VS_UNIFORM_LIMIT) {
         ctx->out->buffers[slot].dwords = MAX2(ctx->out->buffers[slot].dwords, byte / 4 + 1);
         release(ctx, &intr->instr);
         if (!getenv("G9P_NO_UNIFORM_OPERANDS")) {
            /* no register: ALU ops take the dword as an operand (emit_alu(), src_reg()) */
            ctx->uni[key(&intr->def, 0)] = vs_base + before + byte / 4;
            return true;
         }
         const int zero = const_reg(ctx, 0);

         data = alloc_reg(ctx);
         if (zero < 0 || data < 0)
            return false;
         g9p_mov_uniform(ctx->c, data, vs_base + before + byte / 4, zero);
         ctx->reg[key(&intr->def, 0)] = data;
         return true;
      }
   }

   off = src_reg(ctx, offset);
   if (off < 0)
      return false;
   if (base) {
      int rb = const_reg(ctx, base);
      int t = alloc_temp(ctx);

      if (t < 0 || rb < 0)
         return false;
      g9p_alu2(ctx->c, G9P_IADD, t, off, rb, false);
      off = t;
   }
   off = low_reg(ctx, off);
   if (off < 0)
      return false;
   pair = alloc_pair(ctx);
   if (pair < 0)
      return false;
   ctx->temps |= BITFIELD64_RANGE(pair, 2);
   /* byte offset: shift 0 */
   g9p_addr(ctx->c, pair, 2 * slot, off, 0, false);

   if (value) {
      data = src_reg(ctx, nir_get_scalar(value->ssa, 0));
      if (data < 0)
         return false;
      g9p_mem_at(ctx->c, true, G9P_SIZE_U32, data, pair);
      release(ctx, &intr->instr);
   } else {
      /* the address pair stays busy until the load has read it */
      uint64_t pair_bits = BITFIELD64_RANGE(pair, 2);

      ctx->temps &= ~pair_bits;
      release(ctx, &intr->instr);
      data = alloc_reg(ctx);
      if (data < 0)
         return false;
      g9p_mem_at(ctx->c, false, G9P_SIZE_U32, data, pair);
      g9p_wait(ctx->c);
      ctx->busy &= ~pair_bits;
      ctx->busy |= BITFIELD64_BIT(data);
      ctx->reg[key(&intr->def, 0)] = data;
   }
   return true;
}

/*
 * Vertex attribute component: base address of its vertex buffer (common
 * store) + vertex index (r0, or the instance index r1 for per-instance
 * bindings) x stride + offset + 4 x component.
 */
static bool
emit_attrib_load(struct g9p_ctx *ctx, nir_intrinsic_instr *intr)
{
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned loc = sem.location - VERT_ATTRIB_GENERIC0;
   const struct g9p_vertex_attrib *a;
   int slot, stride_slot, zero, rs, t, pair, data;
   uint32_t offset;

   if (loc >= G9P_MAX_ATTRIBS || !ctx->attribs[loc].present ||
       intr->def.num_components != 1 || intr->def.bit_size != 32 ||
       !nir_src_is_const(*nir_get_io_offset_src(intr))) {
      fprintf(stderr, "g9p: vertex input %u: not a 32-bit attribute component\n", loc);
      return false;
   }
   a = &ctx->attribs[loc];
   /* an instance divisor: the element is in the first source (lower_attrib_divisor()) */
   const bool divided = intr->intrinsic == nir_intrinsic_load_per_vertex_input;
   nir_src *offset_src = nir_get_io_offset_src(intr);

   slot = g9p_buffer_slot(ctx->out, G9P_VERTEX_BUFFERS, a->binding);
   stride_slot = g9p_buffer_slot(ctx->out, G9P_VERTEX_STRIDES, a->binding);
   if (slot < 0 || stride_slot < 0)
      return false;
   offset = (a->offset & ~3u) + 4 * nir_intrinsic_component(intr) +
            16 * nir_src_as_uint(*offset_src);

   /*
    * The stride from its slot, the address form with 0 added: the stride in
    * rs and the binding's last whole element in rs + 1 (buffer_addrs()). The
    * element is clamped to that, since robust buffer access is advertised
    * and a fetch far past the buffer faults the GPU.
    */
   zero = const_reg(ctx, 0);
   zero = zero < 0 ? zero : low_reg(ctx, zero);
   rs = alloc_pair(ctx);
   t = alloc_low_temp(ctx);
   if (zero < 0 || rs < 0 || t < 0)
      return false;
   g9p_addr(ctx->c, rs, 2 * stride_slot, zero, 0, false);
   {
      int element = divided ? src_reg(ctx, nir_get_scalar(intr->src[0].ssa, 0))
                            : a->per_instance ? ctx->instance_reg : ctx->vertex_reg;

      /* clamped into t itself and multiplied in place: a temporary of its own cost the
       * WebGL Aquarium's vertex shaders a register each (24 -> 25, 25 -> 26), which put them
       * past 24 registers into fewer vertex instances a task
       */
      element = element < 0 ? element : low_reg(ctx, element);
      if (element < 0)
         return false;
      emit_select(ctx, G9P_ULT, false, element, rs + 1, element, rs + 1, t);
      g9p_alu2(ctx->c, G9P_IMUL, t, t, rs, false);
   }
   ctx->busy &= ~BITFIELD64_RANGE(rs, 2);
   release(ctx, &intr->instr);
   if (offset) {
      if (offset < 64) {
         g9p_add_imm(ctx->c, t, t, offset);
      } else {
         int ro = const_reg(ctx, offset);

         ro = ro < 0 ? ro : low_reg(ctx, ro);
         if (ro < 0)
            return false;
         g9p_alu2(ctx->c, G9P_IADD, t, t, ro, false);
      }
   }
   pair = alloc_pair(ctx);
   if (pair < 0)
      return false;
   g9p_addr(ctx->c, pair, 2 * slot, t, 0, false);
   ctx->busy &= ~ctx->temps;
   ctx->temps = 0;
   data = alloc_reg(ctx);
   if (data < 0)
      return false;
   g9p_mem_at(ctx->c, false, G9P_SIZE_U32, data, pair);
   ctx->busy |= BITFIELD64_BIT(data);
   ctx->reg[key(&intr->def, 0)] = data;
   if (!getenv("G9P_NO_DEFER_LOADS")) {
      /* waited for before its first read (flush_loads()); the pair stays busy until then */
      ctx->pending_regs |= BITFIELD64_BIT(data);
      ctx->pending_pairs |= BITFIELD64_RANGE(pair, 2);
      return true;
   }
   g9p_wait(ctx->c);
   ctx->busy &= ~BITFIELD64_RANGE(pair, 2);
   return true;
}

static bool
perspective(nir_intrinsic_instr *intr)
{
   nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);

   return !bary || nir_intrinsic_interp_mode(bary) != INTERP_MODE_NOPERSPECTIVE;
}

/*
 * Fragment input component: varying VARn component c is component 4n + c
 * of the varyings (each padded to a vec4; the pipeline's DOUTI program
 * places them so), one f32 iterate per component.
 */
static bool
emit_varying_load(struct g9p_ctx *ctx, nir_intrinsic_instr *intr, bool persp)
{
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_src *offset = nir_get_io_offset_src(intr);
   unsigned n = sem.location - VARYING_SLOT_VAR0;
   int r;

   if (sem.location < VARYING_SLOT_VAR0 || n >= G9P_MAX_VARYINGS ||
       intr->def.num_components != 1 || intr->def.bit_size != 32 ||
       !nir_src_is_const(*offset) || nir_src_as_uint(*offset)) {
      fprintf(stderr, "g9p: fragment input %s not supported yet\n",
              gl_varying_slot_name_for_stage(sem.location, MESA_SHADER_FRAGMENT));
      return false;
   }

   persp = persp && !ctx->out->varying_flat[n];
   ctx->out->num_varyings = MAX2(ctx->out->num_varyings, n + 1);
   ctx->out->varying_perspective[n] = persp;
   /* read only as a sample's coordinates: those are iterated straight to the sampler */
   {
      bool straight = !nir_def_is_unused(&intr->def) && !ctx->out->varying_flat[n];

      nir_foreach_use_including_if(src, &intr->def) {
         nir_alu_instr *alu;

         if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_alu) {
            straight = false;
            break;
         }
         alu = nir_instr_as_alu(nir_src_use_instr(src));
         if (!nir_op_is_vec(alu->op) || alu->def.num_components < 2 ||
             !only_tex_uses(&alu->def) || varying_component(ctx, nir_get_scalar(&alu->def, 0)) < 0 ||
             varying_component(ctx, nir_get_scalar(&alu->def, 1)) !=
                varying_component(ctx, nir_get_scalar(&alu->def, 0)) + 1) {
            straight = false;
            break;
         }
      }
      if (straight) {
         ctx->out->straight_samples = true;
         return true;
      }
   }
   /* a varying read only as coordinates, through registers (arrays, 3D, cubes) */
   {
      bool coords = !nir_def_is_unused(&intr->def) && !ctx->out->varying_flat[n];

      nir_foreach_use_including_if(src, &intr->def) {
         if (nir_src_is_if(src) || nir_src_use_instr(src)->type != nir_instr_type_alu ||
             !nir_op_is_vec(nir_instr_as_alu(nir_src_use_instr(src))->op) ||
             !only_coord_uses(&nir_instr_as_alu(nir_src_use_instr(src))->def)) {
            coords = false;
            break;
         }
      }
      if (coords)
         ctx->out->straight_samples = true;
   }
   r = alloc_reg(ctx);
   if (r < 0)
      return false;
   if (ctx->out->varying_flat[n]) {
      g9p_flat_load(ctx->c, r, 4 * n + nir_intrinsic_component(intr));
   }
   else
      g9p_iterate(ctx->c, r, 4 * n + nir_intrinsic_component(intr), 1, persp);
   g9p_wait(ctx->c);
   ctx->reg[key(&intr->def, 0)] = r;
   return true;
}

/* gl_FragCoord: the frag_coord_slot varying, iterated without perspective */
static bool
emit_frag_coord(struct g9p_ctx *ctx, nir_intrinsic_instr *intr)
{
   const unsigned n = ctx->frag_coord_slot;

   for (unsigned c = 0; c < intr->def.num_components; c++) {
      int r;

      if (!ctx->last_use[key(&intr->def, c)])
         continue;
      r = alloc_reg(ctx);
      if (r < 0)
         return false;
      g9p_iterate(ctx->c, r, 4 * n + c, 1, false);
      ctx->reg[key(&intr->def, c)] = r;
   }
   g9p_wait(ctx->c);
   ctx->out->num_varyings = MAX2(ctx->out->num_varyings, n + 1);
   ctx->out->varying_perspective[n] = false;
   ctx->out->uses_frag_coord = true;
   return true;
}

/*
 * gl_PointCoord: the varying after gl_FragCoord's, which the DOUTI's pointsprite
 * bit fills with the sprite's coordinates (Rogue's fragment coefficient program)
 */
static bool
emit_point_coord(struct g9p_ctx *ctx, nir_intrinsic_instr *intr)
{
   const unsigned n = ctx->frag_coord_slot + 1;

   for (unsigned c = 0; c < 2; c++) {
      int r;

      if (!ctx->last_use[key(&intr->def, c)])
         continue;
      r = alloc_reg(ctx);
      if (r < 0)
         return false;
      g9p_iterate(ctx->c, r, 4 * n + c, 1, false);
      ctx->reg[key(&intr->def, c)] = r;
   }
   g9p_wait(ctx->c);
   ctx->out->num_varyings = MAX2(ctx->out->num_varyings, n + 1);
   ctx->out->varying_perspective[n - 1] = false;
   ctx->out->varying_perspective[n] = false;
   ctx->out->uses_frag_coord = true;
   ctx->out->uses_point_coord = true;
   ctx->out->point_coord_slot = n;
   return true;
}

/* A register above the outputs that nothing uses */
static int
free_high(struct g9p_ctx *ctx, uint64_t *taken, unsigned words)
{
   for (unsigned r = MAX2(words, 2); r < 32; r++) {
      if (!(*taken & BITFIELD64_BIT(r))) {
         *taken |= BITFIELD64_BIT(r);
         ctx->max_reg = MAX2(ctx->max_reg, r);
         return r;
      }
   }
   return -1;
}

/*
 * The colour components, f32 or integers in their registers, into what the
 * render targets take from r0 on, target after target: g9p_formats.h, enum
 * g9p_output. Components in the outputs' registers move out of the way first
 * (r0-r1 stay free until here).
 */
static bool
emit_colour(struct g9p_ctx *ctx)
{
   unsigned words = 0, base = 0;
   uint64_t taken = ctx->busy;
   int shift = -1;

   for (unsigned t = 0; t < G9P_MAX_TARGETS; t++)
      words += ctx->out->targets[t].present ? g9p_output_words(ctx->out->targets[t].output) : 0;
   if (words > 8) {
      fprintf(stderr, "g9p: %u output words\n", words);
      return false;
   }
   for (unsigned i = 0; i < 4 * G9P_MAX_TARGETS; i++) {
      if (ctx->colour[i] >= 0 && ctx->colour[i] < (int)words) {
         const int r = free_high(ctx, &taken, words);

         if (r < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, r, ctx->colour[i], ctx->colour[i], false);
         ctx->colour[i] = r;
      }
   }
   for (unsigned t = 0; t < G9P_MAX_TARGETS; t++) {
      const struct g9p_target *target = &ctx->out->targets[t];
      const int *colour = &ctx->colour[4 * t];

      if (!target->present)
         continue;
      const unsigned n = g9p_output_words(target->output);

      if (target->output >= G9P_OUTPUT_RAW1) {
         for (unsigned i = 0; i < n; i++)
            g9p_alu2(ctx->c, G9P_OR, base + i, colour[i], colour[i], false);
      } else if (!target->integer) {
         for (unsigned i = 0; i < 2 * n; i++)
            g9p_to_half(ctx->c, 2 * base + i, colour[i]);
      } else {
         /* (a << 16 >> 16) | b << 16; the output register written once, last */
         const int a = free_high(ctx, &taken, words), b = free_high(ctx, &taken, words);

         if (shift < 0) {
            shift = free_high(ctx, &taken, words);
            if (shift >= 0)
               g9p_mov_imm(ctx->c, shift, 16);
         }
         if (a < 0 || b < 0 || shift < 0)
            return false;
         for (unsigned w = 0; w < n; w++) {
            g9p_shift(ctx->c, a, colour[2 * w], shift, false);
            g9p_shift(ctx->c, b, a, shift, true);
            g9p_shift(ctx->c, a, colour[2 * w + 1], shift, false);
            g9p_alu2(ctx->c, G9P_OR, base + w, b, a, false);
         }
      }
      base += n;
   }
   ctx->max_reg = MAX2(ctx->max_reg, (int)words - 1);
   return true;
}

/* An output component: kept in its register until the end */
static bool
emit_output(struct g9p_ctx *ctx, nir_intrinsic_instr *intr)
{
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   nir_src *offset = nir_get_io_offset_src(intr);
   unsigned comp = nir_intrinsic_component(intr);
   nir_scalar v = nir_get_scalar(intr->src[0].ssa, 0);
   int slot = -1, r;
   unsigned target = 0;

   if (nir_src_num_components(intr->src[0]) != 1 || nir_src_bit_size(intr->src[0]) != 32 ||
       !nir_src_is_const(*offset) || nir_src_as_uint(*offset)) {
      fprintf(stderr, "g9p: output: one 32-bit component at a time\n");
      return false;
   }
   if (ctx->stage == MESA_SHADER_VERTEX) {
      if (sem.location == VARYING_SLOT_POS) {
         slot = comp;
      } else if (sem.location >= VARYING_SLOT_VAR0 &&
                 sem.location < VARYING_SLOT_VAR0 + G9P_MAX_VARYINGS) {
         unsigned n = sem.location - VARYING_SLOT_VAR0;

         slot = 4 + 4 * n + comp;
         ctx->out->num_varyings = MAX2(ctx->out->num_varyings, n + 1);
      } else if (sem.location == VARYING_SLOT_PSIZ && ctx->point_size) {
         r = src_reg(ctx, v);
         if (r < 0)
            return false;
         if (ctx->temps & BITFIELD64_BIT(r)) {
            int own = alloc_reg(ctx);

            if (own < 0)
               return false;
            g9p_alu2(ctx->c, G9P_OR, own, r, r, false);
            r = own;
         }
         pin(ctx, r);
         ctx->psize_reg = r;
         release(ctx, &intr->instr);
         return true;
      } else {
         /* clip distances: not passed on yet */
         release(ctx, &intr->instr);
         return true;
      }
   } else if (sem.location == FRAG_RESULT_SAMPLE_MASK) {
      /* The mask's word, read once at the end (`6104 half`, Apple's coverage) */
      r = src_reg(ctx, v);
      if (r < 0)
         return false;
      if (ctx->temps & BITFIELD64_BIT(r)) {
         int own = alloc_reg(ctx);

         if (own < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, own, r, r, false);
         r = own;
      }
      pin(ctx, r);
      ctx->frag_mask = r;
      ctx->out->uses_discard = true;
      ctx->out->writes_coverage = true;
      release(ctx, &intr->instr);
      return true;
   } else if (sem.location == FRAG_RESULT_DEPTH) {
      /* gl_FragDepth: read once at the end (`2104 half`, Apple's depth(any)) */
      r = src_reg(ctx, v);
      if (r < 0)
         return false;
      if (ctx->temps & BITFIELD64_BIT(r)) {
         int own = alloc_reg(ctx);

         if (own < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, own, r, r, false);
         r = own;
      }
      if (ctx->frag_depth >= 0 && ctx->frag_depth != r) {
         /* written again, as in a loop: the value's register stays the same one */
         g9p_alu2(ctx->c, G9P_OR, ctx->frag_depth, r, r, false);
      } else {
         pin(ctx, r);
         ctx->frag_depth = r;
      }
      ctx->out->writes_depth = true;
      release(ctx, &intr->instr);
      return true;
   } else if (sem.location >= FRAG_RESULT_DATA0 && sem.location < FRAG_RESULT_DATA0 + 8) {
      /* locations without an attachment are dropped */
      target = sem.location - FRAG_RESULT_DATA0;
      if (target >= G9P_MAX_TARGETS || !ctx->out->targets[target].present) {
         release(ctx, &intr->instr);
         return true;
      }
   } else if (sem.location != FRAG_RESULT_COLOR) {
      fprintf(stderr, "g9p: fragment output %u not supported yet\n", sem.location);
      return false;
   }

   if (ctx->stage == MESA_SHADER_VERTEX && ctx->flush_outputs &&
       intr->instr.block->cf_node.parent->type != nir_cf_node_function) {
      r = src_reg(ctx, v);
      if (r < 0)
         return false;
      /*
       * A top-level store of the same component still waiting (written when the
       * next comes, or at the end): out now, before this one, or it would be written
       * after and win (lower_output_decl_regs: a value set before an if, replaced in
       * one of its branches).
       */
      for (unsigned i = 0; i < ctx->num_outputs; i++) {
         if (ctx->outputs[i].slot != slot)
            continue;
         const int prev = ctx->outputs[i].reg;
         bool live = prev == r;

         g9p_vs_output(ctx->c, prev, slot);
         for (unsigned j = i + 1; j < ctx->num_outputs; j++)
            ctx->outputs[j - 1] = ctx->outputs[j];
         ctx->num_outputs--;
         for (unsigned j = 0; j < ctx->num_outputs && !live; j++)
            live = ctx->outputs[j].reg == prev;
         for (unsigned k = 0; k < ctx->num_keys && !live; k++)
            live = ctx->reg[k] == prev && ctx->last_use[k] > ctx->ip;
         if (!live) {
            ctx->pinned &= ~BITFIELD64_BIT(prev);
            ctx->busy &= ~BITFIELD64_BIT(prev);
         }
         i--;
      }
      g9p_vs_output(ctx->c, r, slot);
      release(ctx, &intr->instr);
      return true;
   }

   r = src_reg(ctx, v);
   if (r < 0)
      return false;
   /*
    * Reloaded from above r31 into a temporary, or a NIR register's (its
    * register is freed when the register dies, the output's pin with it, while
    * the output waits for the next one: comet's VS lost a varying to the next
    * compare): an output keeps its own
    */
   if ((ctx->temps & BITFIELD64_BIT(r)) ||
       (ctx->stage == MESA_SHADER_VERTEX && nir_def_instr(v.def)->type == nir_instr_type_intrinsic &&
        nir_instr_as_intrinsic(nir_def_instr(v.def))->intrinsic == nir_intrinsic_load_reg)) {
      int own = alloc_reg(ctx);

      if (own < 0)
         return false;
      g9p_alu2(ctx->c, G9P_OR, own, r, r, false);
      r = own;
   }
   pin(ctx, r);
   if (ctx->stage == MESA_SHADER_VERTEX) {
      /*
       * The previous output now, which frees its register: the last one has to
       * stay for the end of the program.
       */
      if (ctx->flush_outputs && ctx->num_outputs &&
          intr->instr.block->cf_node.parent->type == nir_cf_node_function) {
         const int prev = ctx->outputs[ctx->num_outputs - 1].reg;
         bool live = prev == r;

         g9p_vs_output(ctx->c, prev, ctx->outputs[ctx->num_outputs - 1].slot);
         ctx->num_outputs--;
         for (unsigned k = 0; k < ctx->num_keys && !live; k++)
            live = ctx->reg[k] == prev && ctx->last_use[k] > ctx->ip;
         if (!live) {
            ctx->pinned &= ~BITFIELD64_BIT(prev);
            ctx->busy &= ~BITFIELD64_BIT(prev);
         }
      }
      ctx->outputs[ctx->num_outputs].reg = r;
      ctx->outputs[ctx->num_outputs].slot = slot;
      ctx->num_outputs++;
   } else {
      ctx->colour[4 * target + comp] = r;
   }
   release(ctx, &intr->instr);
   return true;
}

/*
 * One 32-bit word of the colour attachment's current value (two halves;
 * lower_fb_fetch() makes the f32 components from it): the tile's four
 * halves into an even register pair, the word's register kept. Apple's
 * half-to-f32 conversion (0189 81dd 8hh1 01a0 0304 0070) only writes r0-r2,
 * so the conversion is integer code instead.
 */
static bool
emit_fb_fetch(struct g9p_ctx *ctx, nir_intrinsic_instr *intr)
{
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned word = nir_intrinsic_component(intr);
   const unsigned target = sem.location == FRAG_RESULT_COLOR ? 0 : sem.location - FRAG_RESULT_DATA0;
   unsigned before = 0, total = 0;
   int pair = -1;

   if (ctx->stage != MESA_SHADER_FRAGMENT || target >= G9P_MAX_TARGETS || word > 3) {
      fprintf(stderr, "g9p: only colour attachments can be read\n");
      return false;
   }
   for (unsigned t = 0; t <= target; t++) {
      const unsigned w = ctx->out->targets[t].present ? g9p_output_words(ctx->out->targets[t].output) : 0;

      if (t < target)
         before += w;
      total += w;
   }
   /* g9p_tile_read() reads an even number above four */
   if (total > 4)
      total = (total + 1) & ~1u;
   release(ctx, &intr->instr);
   for (unsigned r = 0; r + total <= VALUE_REGS(ctx); r += 2) {
      if (!(ctx->busy & BITFIELD64_RANGE(r, total))) {
         pair = r;
         break;
      }
   }
   if (pair < 0) {
      ctx->oom_low = false;
      dump_busy(ctx);
      return false;
   }
   ctx->max_reg = MAX2(ctx->max_reg, pair + total - 1);
   ctx->out->output_words = MAX2(ctx->out->output_words, total);
   g9p_tile_read(ctx->c, pair, total);
   g9p_wait(ctx->c);
   word += before;
   if (ctx->last_use[key(&intr->def, 0)]) {
      ctx->reg[key(&intr->def, 0)] = pair + word;
      ctx->busy |= BITFIELD64_BIT(pair + word);
   }
   return true;
}

/* A separate sampler's binding (a sampler deref of another variable than the texture's), or false */
static bool
sampler_key(nir_tex_instr *tex, int *set, int *binding, unsigned *index)
{
   const int t = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int s = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);

   *set = *binding = -1;
   *index = 0;
   if (tex->backend_flags & G9P_TEX_COMPUTE_FETCH) {
      *binding = G9P_FETCH_SAMPLER;
      return false;
   }
   if (s < 0 || t < 0)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(tex->src[s].src);
   nir_variable *var = nir_deref_instr_get_variable(deref);

   if (!var || var == nir_deref_instr_get_variable(nir_src_as_deref(tex->src[t].src)))
      return false;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false;
      *index = nir_src_as_uint(deref->arr.index);
   }
   *set = var->data.descriptor_set;
   *binding = var->data.binding;
   return true;
}

/* The texture slot of a combined image sampler deref, added if new */
static bool
texture_key(nir_tex_instr *tex, unsigned *set, unsigned *binding, unsigned *index,
            unsigned *plane)
{
   int i = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   const int pi = nir_tex_instr_src_index(tex, nir_tex_src_plane);
   nir_deref_instr *deref;
   nir_variable *var;

   if (i < 0)
      return false;
   /* a YCbCr image's plane (nir_vk_lower_ycbcr_tex()): its own state in the descriptor */
   *plane = pi >= 0 && nir_src_is_const(tex->src[pi].src) ? nir_src_as_uint(tex->src[pi].src) : 0;
   deref = nir_src_as_deref(tex->src[i].src);
   var = nir_deref_instr_get_variable(deref);
   if (!var)
      return false;
   *set = var->data.descriptor_set;
   *binding = var->data.binding;
   *index = 0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false;
      *index = nir_src_as_uint(deref->arr.index);
   }
   return true;
}

static int
texture_slot(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   unsigned set, binding, index, sindex, k, plane;
   int sset, sbinding;

   if (!texture_key(tex, &set, &binding, &index, &plane))
      return -1;
   sampler_key(tex, &sset, &sbinding, &sindex);
   for (k = 0; k < ctx->out->num_textures; k++) {
      if (ctx->out->textures[k].set == set && ctx->out->textures[k].binding == binding &&
          ctx->out->textures[k].index == index && ctx->out->textures[k].plane == plane &&
          ctx->out->textures[k].sampler_set == sset &&
          ctx->out->textures[k].sampler_binding == sbinding &&
          ctx->out->textures[k].sampler_index == sindex)
         return k;
   }
   if (k == G9P_MAX_TEXTURES) {
      fprintf(stderr, "g9p: more than %u textures in a shader\n", G9P_MAX_TEXTURES);
      return -1;
   }
   ctx->out->textures[k].set = set;
   ctx->out->textures[k].binding = binding;
   ctx->out->textures[k].index = index;
   ctx->out->textures[k].sampler_set = sset;
   ctx->out->textures[k].sampler_binding = sbinding;
   ctx->out->textures[k].sampler_index = sindex;
   ctx->out->textures[k].plane = plane;
   ctx->out->num_textures++;
   return k;
}

/* How many textures the shader samples: the layout of their common store */
static unsigned
count_textures(nir_function_impl *impl)
{
   struct { unsigned set, binding, index, sindex, plane; int sset, sbinding; } seen[G9P_MAX_TEXTURES];
   unsigned n = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         unsigned set, binding, index, sindex, k, plane;
         int sset, sbinding;

         if (instr->type != nir_instr_type_tex ||
             !texture_key(nir_instr_as_tex(instr), &set, &binding, &index, &plane))
            continue;
         sampler_key(nir_instr_as_tex(instr), &sset, &sbinding, &sindex);
         for (k = 0; k < n; k++) {
            if (seen[k].set == set && seen[k].binding == binding && seen[k].index == index &&
                seen[k].plane == plane &&
                seen[k].sset == sset && seen[k].sbinding == sbinding && seen[k].sindex == sindex)
               break;
         }
         if (k == n && n < G9P_MAX_TEXTURES) {
            seen[n].set = set, seen[n].binding = binding, seen[n].index = index, seen[n].plane = plane;
            seen[n].sset = sset, seen[n].sbinding = sbinding, seen[n].sindex = sindex;
            n++;
         }
      }
   }
   return n;
}

/* Where the textures' words start in the common store (g9p_tex_state()) */
static unsigned
tex_base(const struct g9p_ctx *ctx)
{
   return ctx->stage == MESA_SHADER_VERTEX ? G9P_VS_TEX_BASE
          : ctx->stage == MESA_SHADER_COMPUTE ? G9P_CS_TEX_BASE
                                              : 0;
}

static unsigned
tex_state_dword(const struct g9p_ctx *ctx, unsigned slot)
{
   return g9p_tex_state(tex_base(ctx), slot);
}

static unsigned
tex_sampler_dword(const struct g9p_ctx *ctx, unsigned slot)
{
   return g9p_tex_sampler(tex_base(ctx), ctx->tex_total, slot);
}

/* The varying component an SSA scalar is a plain load of, or -1 */
static int
varying_component(const struct g9p_ctx *ctx, nir_scalar s)
{
   nir_intrinsic_instr *intr;
   nir_io_semantics sem;

   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_intrinsic(s))
      return -1;
   intr = nir_def_as_intrinsic(s.def);
   if (intr->intrinsic != nir_intrinsic_load_interpolated_input &&
       intr->intrinsic != nir_intrinsic_load_input)
      return -1;
   sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < VARYING_SLOT_VAR0 || sem.location >= VARYING_SLOT_VAR0 + G9P_MAX_VARYINGS ||
       ctx->out->varying_flat[sem.location - VARYING_SLOT_VAR0])
      return -1;
   return 4 * (sem.location - VARYING_SLOT_VAR0) + nir_intrinsic_component(intr) + s.comp;
}

/*
 * The size of a 2D texture's base level (txs), from its texture state in
 * the common store (dwords 0-1 of its slot): width - 1 at bit 27, height - 1
 * at bit 41
 */
static bool
emit_txs(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   const int slot = texture_slot(ctx, tex);
   const unsigned u = tex_state_dword(ctx, MAX2(slot, 0));
   int w, h, d0, d1, t, zero;

   /* layers and depth: bits 15-28 of the state's last word, minus one */
   const bool third = tex->is_array || tex->sampler_dim == GLSL_SAMPLER_DIM_3D;
   int z = -1;

   if (slot < 0) {
      fprintf(stderr, "g9p: sizes of combined image samplers only\n");
      return false;
   }
   release(ctx, &tex->instr);
   w = alloc_reg(ctx);
   h = alloc_reg(ctx);
   if (third) {
      z = alloc_reg(ctx);
      if (z < 0)
         return false;
   }
   zero = const_reg(ctx, 0);
   d0 = alloc_temp(ctx);
   d1 = alloc_temp(ctx);
   t = alloc_temp(ctx);
   if (w < 0 || h < 0 || zero < 0 || d0 < 0 || d1 < 0 || t < 0)
      return false;
   g9p_mov_uniform(ctx->c, d0, u, zero);
   g9p_mov_uniform(ctx->c, d1, u + 1, zero);
   /* width: (d1 & 0x1ff) << 5 | d0 >> 27, plus one */
   g9p_mov_imm(ctx->c, t, 0x1ff);
   g9p_alu2(ctx->c, G9P_AND, w, d1, t, false);
   g9p_mov_imm(ctx->c, t, 5);
   g9p_shift(ctx->c, w, w, t, false);
   g9p_mov_imm(ctx->c, t, 27);
   g9p_shift(ctx->c, d0, d0, t, true);
   g9p_alu2(ctx->c, G9P_OR, w, w, d0, false);
   /* height: (d1 >> 9) & 0x3fff, plus one */
   g9p_mov_imm(ctx->c, t, 9);
   g9p_shift(ctx->c, h, d1, t, true);
   g9p_mov_imm(ctx->c, t, 0x3fff);
   g9p_alu2(ctx->c, G9P_AND, h, h, t, false);
   g9p_mov_imm(ctx->c, t, 1);
   g9p_alu2(ctx->c, G9P_IADD, w, w, t, false);
   g9p_alu2(ctx->c, G9P_IADD, h, h, t, false);
   /* the view's base level is the state's: bits 25-28 of d1 */
   {
      const int one = alloc_temp(ctx), base = alloc_temp(ctx);

      if (one < 0 || base < 0)
         return false;
      g9p_mov_imm(ctx->c, one, 1);
      g9p_mov_imm(ctx->c, t, 25);
      g9p_shift(ctx->c, base, d1, t, true);
      g9p_mov_imm(ctx->c, t, 15);
      g9p_alu2(ctx->c, G9P_AND, base, base, t, false);
      g9p_shift(ctx->c, w, w, base, true);
      g9p_shift(ctx->c, h, h, base, true);
      emit_select(ctx, G9P_ULT, false, w, one, one, w, w);
      emit_select(ctx, G9P_ULT, false, h, one, one, h, h);
      if (third && tex->sampler_dim == GLSL_SAMPLER_DIM_3D) {
         g9p_mov_uniform(ctx->c, d0, u + 3, zero);
         g9p_mov_imm(ctx->c, t, 15);
         g9p_shift(ctx->c, z, d0, t, true);
         g9p_mov_imm(ctx->c, t, 0x3fff);
         g9p_alu2(ctx->c, G9P_AND, z, z, t, false);
         g9p_alu2(ctx->c, G9P_IADD, z, z, one, false);
         g9p_shift(ctx->c, z, z, base, true);
         emit_select(ctx, G9P_ULT, false, z, one, one, z, z);
         ctx->reg[key(&tex->def, 2)] = z;
      }
   }
   if (third && tex->sampler_dim != GLSL_SAMPLER_DIM_3D) {
      g9p_mov_uniform(ctx->c, d0, u + 3, zero);
      g9p_mov_imm(ctx->c, t, 15);
      g9p_shift(ctx->c, z, d0, t, true);
      g9p_mov_imm(ctx->c, t, 0x3fff);
      g9p_alu2(ctx->c, G9P_AND, z, z, t, false);
      g9p_mov_imm(ctx->c, t, 1);
      g9p_alu2(ctx->c, G9P_IADD, z, z, t, false);
      /*
       * A linear image viewed as an array has one layer, and those bits are its pitch
       * (g9p_pack_image_view()): the state's layout 2 says so.
       */
      {
         const int mask = alloc_temp(ctx), two = alloc_temp(ctx);

         if (mask < 0 || two < 0)
            return false;
         g9p_mov_uniform(ctx->c, d0, u, zero);
         g9p_mov_imm(ctx->c, mask, 7);
         g9p_alu2(ctx->c, G9P_AND, d0, d0, mask, false);
         g9p_mov_imm(ctx->c, two, 2);
         emit_select(ctx, G9P_EQ, false, d0, two, t, z, z);
      }
      ctx->reg[key(&tex->def, 2)] = z;
   }
   ctx->busy &= ~ctx->temps;
   ctx->temps = 0;
   ctx->reg[key(&tex->def, 0)] = w;
   ctx->reg[key(&tex->def, 1)] = h;
   /*
    * sizes never read (WebGPU's layer count of a 2D array, or its width and height for
    * textureNumLayers): their registers free, or each held one to the end of the shader
    */
   for (unsigned c = 0; c < (third ? 3u : 2u); c++) {
      if (!ctx->last_use[key(&tex->def, c)])
         ctx->busy &= ~BITFIELD64_BIT(ctx->reg[key(&tex->def, c)]);
   }
   return true;
}

/*
 * Mip level count of a texture view (query_levels), from its texture state in
 * the common store: twiddled views store base_mip_level in bits 25-28 of d1
 * and last_mip_level (= base + count - 1) in bits 0-3 of d2; linear views have
 * both fields zero (1 level), so (last - base) + 1 holds for both.
 */
static bool
emit_query_levels(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   const int slot = texture_slot(ctx, tex);
   const unsigned u = tex_state_dword(ctx, MAX2(slot, 0));
   int dst, d1, d2, t, zero;

   if (slot < 0) {
      fprintf(stderr, "g9p: query_levels of bound textures only\n");
      return false;
   }
   release(ctx, &tex->instr);
   dst = alloc_reg(ctx);
   zero = const_reg(ctx, 0);
   d1 = alloc_temp(ctx);
   d2 = alloc_temp(ctx);
   t = alloc_temp(ctx);
   if (dst < 0 || zero < 0 || d1 < 0 || d2 < 0 || t < 0)
      return false;
   g9p_mov_uniform(ctx->c, d1, u + 1, zero);
   g9p_mov_uniform(ctx->c, d2, u + 2, zero);
   /* base = (d1 >> 25) & 15 */
   g9p_mov_imm(ctx->c, t, 25);
   g9p_shift(ctx->c, d1, d1, t, true);
   g9p_mov_imm(ctx->c, t, 15);
   g9p_alu2(ctx->c, G9P_AND, d1, d1, t, false);
   /* last = d2 & 15 */
   g9p_alu2(ctx->c, G9P_AND, d2, d2, t, false);
   /* levels = (last - base) + 1 */
   g9p_alu2(ctx->c, G9P_ISUB, dst, d2, d1, false);
   g9p_mov_imm(ctx->c, t, 1);
   g9p_alu2(ctx->c, G9P_IADD, dst, dst, t, false);
   ctx->busy &= ~ctx->temps;
   ctx->temps = 0;
   ctx->reg[key(&tex->def, 0)] = dst;
   if (!ctx->last_use[key(&tex->def, 0)])
      ctx->busy &= ~BITFIELD64_BIT(dst);
   return true;
}

/*
 * A sample's explicit level (txl) or bias (txb): an f16 in the low half of a
 * register (Apple's code: 0b0a into a half, or 1189 converting), which
 * lod_source() makes. -1: the sample has none; -2: failed.
 */
static int
lod_source(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   const nir_tex_src_type type = tex->op == nir_texop_txl ? nir_tex_src_lod : nir_tex_src_bias;
   const int i = nir_tex_instr_src_index(tex, type);
   int r, t;

   if (i < 0)
      return tex->op != nir_texop_txl && tex->op != nir_texop_txb ? -1 : -2;
   r = src_reg(ctx, nir_get_scalar(tex->src[i].src.ssa, 0));
   r = r < 0 ? r : one_src(ctx, r);
   t = r < 0 ? r : alloc_low_temp(ctx);
   if (t < 0)
      return -2;
   g9p_f16_of(ctx->c, t, r);
   return t;
}

/*
 * The source in the words of a sample at @at (PR #4's g5p_usc_sample_ext():
 * byte 6 = 0x80 temp | 0x40 level or 0x20 bias | register, byte 8 = 0x80 LOD
 * source present)
 */
static void
sample_lod(struct g9p_ctx *ctx, nir_tex_instr *tex, unsigned at, int lod)
{
   if (lod < 0)
      return;
   (*g9p_code_word(ctx->c, at + 3)) = ((*g9p_code_word(ctx->c, at + 3)) & 0xff00) | 0x80 |
                       (tex->op == nir_texop_txl ? 0x40 : 0x20) | lod;
   (*g9p_code_word(ctx->c, at + 4)) = ((*g9p_code_word(ctx->c, at + 4)) & 0xff00) | 0x80;
}

/*
 * The fragment shader samples a 2D array or a cube, or fetches from a
 * multisampled texture, whose coordinates take r0-r3 (emit_tex_layered(),
 * emit_txf_ms())
 */
static bool
uses_layered_tex(nir_function_impl *impl)
{
   const bool fragment = impl->function->shader->info.stage == MESA_SHADER_FRAGMENT;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex &&
             (nir_instr_as_tex(instr)->is_array ||
              (fragment && nir_instr_as_tex(instr)->op == nir_texop_txf_ms) ||
              nir_instr_as_tex(instr)->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
              nir_instr_as_tex(instr)->sampler_dim == GLSL_SAMPLER_DIM_3D))
            return true;
      }
   }
   return false;
}

/*
 * A 2D array sample with explicit gradients (Apple's code for gradient2d():
 * f718 W1 8100 | coord << 9 | sampler, 07e0 0080): the gradients in f32 r0-r3,
 * x then y, s then t; the coordinates and the layer as an integer in r[coord]...
 */
static bool
emit_tex_grad(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int dxi = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   const int dyi = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   const int slot = texture_slot(ctx, tex);
   int coord, dst, half;

   if (ctx->stage != MESA_SHADER_FRAGMENT || ci < 0 || dxi < 0 || dyi < 0 || slot < 0 ||
       !tex->is_array || tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_shadow) {
      fprintf(stderr, "g9p: only gradients of 2D arrays\n");
      return false;
   }
   coord = alloc_range(ctx, 3);
   half = const_reg(ctx, 0x3f000000);
   if (coord < 0 || half < 0)
      return false;
   ctx->temps |= BITFIELD64_RANGE(coord, 3);
   for (unsigned c = 0; c < 2; c++) {
      const int dx = src_reg(ctx, nir_get_scalar(tex->src[dxi].src.ssa, c));
      const int dy = src_reg(ctx, nir_get_scalar(tex->src[dyi].src.ssa, c));
      const int r = src_reg(ctx, nir_get_scalar(tex->src[ci].src.ssa, c));

      if (dx < 0 || dy < 0 || r < 0)
         return false;
      g9p_alu2(ctx->c, G9P_OR, c, dx, dx, false);
      g9p_alu2(ctx->c, G9P_OR, 2 + c, dy, dy, false);
      g9p_alu2(ctx->c, G9P_OR, coord + c, r, r, false);
   }
   {
      const int r = src_reg(ctx, nir_get_scalar(tex->src[ci].src.ssa, 2));

      if (r < 0)
         return false;
      g9p_alu2(ctx->c, G9P_FADD, coord + 2, r, half, false);
      g9p_convert(ctx->c, coord + 2, coord + 2, G9P_F2U);
   }
   release(ctx, &tex->instr);
   dst = alloc_range(ctx, 4);
   if (dst < 0)
      return false;
   G9P_EMIT(ctx->c, 0xf71a, g9p_sample_w1(dst, tex_state_dword(ctx, slot)),
            0x8100 | coord << 9 | tex_sampler_dword(ctx, slot), 0x07e0, 0x0080);
   note_sample(ctx, tex, ctx->c->n - 5);
   g9p_wait(ctx->c);
   ctx->busy &= ~ctx->temps;
   ctx->temps = 0;
   for (unsigned c = 0; c < 4; c++) {
      ctx->reg[key(&tex->def, c)] = dst + c;
      if (c >= tex->def.num_components || !ctx->last_use[key(&tex->def, c)])
         ctx->busy &= ~BITFIELD64_BIT(dst + c);
   }
   return true;
}

/*
 * What a sample reads besides its coordinates (Apple's sample_compare and
 * offset forms, sc1-sc7, off*.metal): W4 names a half; a compare reference in
 * its register, then the packed offset (x | y << 4, z in W0 of the move) in
 * the next register's low half, or at that half alone without a reference.
 * Bit 15 of W3 is the compare, bit 14 of W2 the offset.
 */
struct tex_extras {
   int half; /* -1: none */
   bool compare, offset;
};

static bool
tex_extras(struct g9p_ctx *ctx, nir_tex_instr *tex, struct tex_extras *out)
{
   const int ri = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   int t;

   *out = (struct tex_extras){ .half = -1 };
   if (tex->is_shadow && ri < 0)
      return false;
   if (oi >= 0 && !nir_src_is_const(tex->src[oi].src))
      return false;
   if (!tex->is_shadow && oi < 0)
      return true;
   t = alloc_low_range(ctx, 2);
   if (t < 0)
      return false;
   ctx->temps |= BITFIELD64_RANGE(t, 2);
   out->half = 2 * t;
   if (tex->is_shadow) {
      const int r = src_reg(ctx, nir_get_scalar(tex->src[ri].src.ssa, 0));

      if (r < 0)
         return false;
      g9p_alu2(ctx->c, G9P_OR, t, r, r, false);
      out->compare = true;
   }
   if (oi >= 0) {
      const nir_src *o = &tex->src[oi].src;
      const unsigned n = o->ssa->num_components;
      /* z's bits are apart (Apple's code for int3 offsets): bit 0, 2 above y, 1 and 3 elsewhere */
      const unsigned z = n > 2 ? nir_src_comp_as_int(*o, 2) & 15 : 0;
      const unsigned v = (nir_src_comp_as_int(*o, 0) & 15) |
                         (n > 1 ? (nir_src_comp_as_int(*o, 1) & 15) << 4 : 0) |
                         (z & 1) << 8 | (z >> 2 & 1) << 9;
      const unsigned half = out->compare ? 2 * (t + 1) : 2 * t;

      G9P_EMIT(ctx->c, 0x0188 | (z >> 1 & 1) << 13, 0x0100 | half, 0x0101 | (v & 0x3f) << 1,
               0x0120 | (v >> 6) << 1 | (z >> 3) << 12, 0x0128, 0x0039);
      out->offset = true;
   }
   return true;
}

static void
extras_patch(struct g9p_ctx *ctx, unsigned at, const struct tex_extras *e)
{
   if (e->half < 0)
      return;
   (*g9p_code_word(ctx->c, at + 4)) |= 0x40 | e->half;
   if (e->compare)
      (*g9p_code_word(ctx->c, at + 3)) |= 0x8000;
   if (e->offset)
      (*g9p_code_word(ctx->c, at + 2)) |= 0x4000;
}

/*
 * A 2D array or cube sample, ported from the A9 (G5P) backend (OrchardLinux/mesa
 * PR #5, Berkay Kösebay; Apple's operand layout): the coordinates in r0-r2, where
 * the sample reads them (as g9p_sample_regs() reads r0-r1); an array's layer
 * as an integer in r2's low half, uint(z + 0.5); a cube's direction turned
 * into face coordinates in place by the cube op; then the sample with the
 * dimension in W0. r0-r3 are reserved in such shaders (generate()).
 */
static bool
emit_tex_layered(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   const bool is3d = tex->sampler_dim == GLSL_SAMPLER_DIM_3D;
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int slot = texture_slot(ctx, tex);
   unsigned at;
   int dst, lod;

   if (tex->op == nir_texop_txd)
      return emit_tex_grad(ctx, tex);
   const bool gather = tex->op == nir_texop_tg4 && tex->is_array &&
      tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_shadow &&
      !tex->is_sparse && !tex->array_is_lowered_cube && !tex->is_gather_implicit_lod &&
      tex->component == 0 && !nir_tex_instr_has_explicit_tg4_offsets(tex);
   if (ctx->stage != MESA_SHADER_FRAGMENT || ci < 0 || slot < 0 || (cube && tex->is_array) ||
       (!cube && !is3d && tex->sampler_dim != GLSL_SAMPLER_DIM_2D) ||
       (!gather && tex->op != nir_texop_tex && tex->op != nir_texop_txl && tex->op != nir_texop_txb)) {
      fprintf(stderr, "g9p: only plain samples of 2D arrays, cubes and 3D textures\n");
      return false;
   }
   lod = lod_source(ctx, tex);
   struct tex_extras extras;

   if (lod == -2 || !tex_extras(ctx, tex, &extras))
      return false;
   for (unsigned c = 0; c < 3; c++) {
      const int r = src_reg(ctx, nir_get_scalar(tex->src[ci].src.ssa, c));

      if (r < 0)
         return false;
      if (c == 2 && !cube && !is3d) {
         const int half = const_reg(ctx, 0x3f000000);

         if (half < 0)
            return false;
         g9p_alu2(ctx->c, G9P_FADD, 2, r, half, false);
         g9p_convert(ctx->c, 2, 2, G9P_F2U);
      } else {
         g9p_alu2(ctx->c, G9P_OR, c, r, r, false);
      }
   }
   if (cube)
      g9p_cube_coords(ctx->c, 0, 0);
   release(ctx, &tex->instr);
   dst = alloc_range(ctx, 4);
   if (dst < 0)
      return false;
   at = ctx->c->n;
   g9p_sample_regs(ctx->c, dst, tex_state_dword(ctx, slot), tex_sampler_dword(ctx, slot));
   (*g9p_code_word(ctx->c, at)) = ((*g9p_code_word(ctx->c, at)) & ~0x0f00) |
                   (cube ? G9P_TEX_CUBE : is3d ? G9P_TEX_3D : G9P_TEX_2D_ARRAY) << 8;
   if (gather)
      *g9p_code_word(ctx->c, at + 3) |= 0x4000;
   sample_lod(ctx, tex, at, lod);
   extras_patch(ctx, at, &extras);
   note_sample(ctx, tex, at);
   g9p_wait(ctx->c);
   /*
    * A one-layer, one-level 2D image is linear (pvr_image.c), and the sampler reads no
    * linear arrays (the pitch takes the layer field): when the state's layout is 2, the
    * result is a 2D sample of the same coordinates (dEQP texstorage3d 2d_array_1x1x1)
    */
   if (tex->is_array && !cube && !is3d) {
      const int alt = alloc_range(ctx, 4);
      const int zero = const_reg(ctx, 0);
      const int d0 = alloc_temp(ctx), mask = alloc_temp(ctx), two = alloc_temp(ctx);

      if (alt < 0 || zero < 0 || d0 < 0 || mask < 0 || two < 0)
         return false;
      at = ctx->c->n;
      g9p_sample_regs(ctx->c, alt, tex_state_dword(ctx, slot), tex_sampler_dword(ctx, slot));
      sample_lod(ctx, tex, at, lod);
      extras_patch(ctx, at, &extras);
      note_sample(ctx, tex, at);
      g9p_wait(ctx->c);
      g9p_mov_uniform(ctx->c, d0, tex_state_dword(ctx, slot), zero);
      g9p_mov_imm(ctx->c, mask, 7);
      g9p_alu2(ctx->c, G9P_AND, d0, d0, mask, false);
      g9p_mov_imm(ctx->c, two, 2);
      for (unsigned c = 0; c < tex->def.num_components; c++)
         emit_select(ctx, G9P_EQ, false, d0, two, alt + c, dst + c, dst + c);
      ctx->busy &= ~(BITFIELD64_RANGE(alt, 4) | ctx->temps);
      ctx->temps = 0;
   }
   for (unsigned c = 0; c < 4; c++) {
      ctx->reg[key(&tex->def, c)] = dst + c;
      if (c >= tex->def.num_components || !ctx->last_use[key(&tex->def, c)])
         ctx->busy &= ~BITFIELD64_BIT(dst + c);
   }
   return true;
}

/*
 * texelFetch of a multisampled texture: the texture unit's multisample form
 * (g9p_pack_image_view()), dimension 4 in W0 and integer coordinates (W1 bit
 * 6), the pixel in r0-r1 and the sample index in r2, as the background reads
 * a multisampled target. r0-r3 are reserved in such shaders (generate()).
 */
static bool
emit_txf_ms(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int si = nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
   const int slot = texture_slot(ctx, tex);
   unsigned at;
   int dst;

   if (ci < 0 || slot < 0 || tex->is_array) {
      fprintf(stderr, "g9p: multisample fetches of 2D textures only\n");
      return false;
   }
   /*
    * Vertex and compute shaders: the vertex form (g9p_sample_vertex()) at level 0, with
    * dimension 4 and integer coordinates as above, the pixel in r[coord]-r[coord + 1] and
    * the sample index in r[coord + 2]. Measured: the level operand is not read for these,
    * a level of the sample index read the same values.
    */
   if (ctx->stage != MESA_SHADER_FRAGMENT) {
      int coord, lod;

      coord = alloc_low_range(ctx, 4);
      if (coord < 0)
         return false;
      ctx->temps |= BITFIELD64_RANGE(coord, 4);
      for (unsigned c = 0; c < 3; c++) {
         const int r = c < 2 ? src_reg(ctx, nir_get_scalar(tex->src[ci].src.ssa, c))
                       : si >= 0 ? src_reg(ctx, nir_get_scalar(tex->src[si].src.ssa, 0))
                                 : const_reg(ctx, 0);

         if (r < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, coord + c, r, r, false);
      }
      lod = const_reg(ctx, 0);
      lod = lod < 0 ? lod : low_reg(ctx, lod);
      if (lod < 0)
         return false;
      dst = alloc_range(ctx, 4);
      if (dst < 0)
         return false;
      at = ctx->c->n;
      g9p_sample_vertex(ctx->c, dst, tex_state_dword(ctx, slot), tex_sampler_dword(ctx, slot),
                        coord, lod);
      (*g9p_code_word(ctx->c, at)) = ((*g9p_code_word(ctx->c, at)) & ~0x0f00) | G9P_TEX_2D_MS << 8;
      (*g9p_code_word(ctx->c, at + 1)) |= 0x40;
      g9p_wait(ctx->c);
      release(ctx, &tex->instr);
      ctx->temps &= ~BITFIELD64_RANGE(coord, 4);
      ctx->busy &= ~BITFIELD64_RANGE(coord, 4);
      for (unsigned c = 0; c < 4; c++) {
         ctx->reg[key(&tex->def, c)] = dst + c;
         if (c >= tex->def.num_components || !ctx->last_use[key(&tex->def, c)])
            ctx->busy &= ~BITFIELD64_BIT(dst + c);
      }
      return true;
   }
   for (unsigned c = 0; c < 3; c++) {
      const int r = c < 2 ? src_reg(ctx, nir_get_scalar(tex->src[ci].src.ssa, c))
                    : si >= 0 ? src_reg(ctx, nir_get_scalar(tex->src[si].src.ssa, 0))
                              : const_reg(ctx, 0);

      if (r < 0)
         return false;
      g9p_alu2(ctx->c, G9P_OR, c, r, r, false);
   }
   release(ctx, &tex->instr);
   dst = alloc_range(ctx, 4);
   if (dst < 0)
      return false;
   at = ctx->c->n;
   G9P_EMIT(ctx->c, 0xf91a, g9p_sample_w1(dst, tex_state_dword(ctx, slot)) | 0x40,
            0x8100 | tex_sampler_dword(ctx, slot), 0x0700, 0x0200);
   note_sample(ctx, tex, at);
   g9p_wait(ctx->c);
   for (unsigned c = 0; c < 4; c++) {
      ctx->reg[key(&tex->def, c)] = dst + c;
      if (c >= tex->def.num_components || !ctx->last_use[key(&tex->def, c)])
         ctx->busy &= ~BITFIELD64_BIT(dst + c);
   }
   return true;
}

/*
 * A vertex shader's sample: explicit level (level 0 without one), the
 * coordinates in registers of their own, as r0-r1 hold the vertex and instance
 * index here.
 */
static bool
emit_tex_explicit_regs(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   const bool is3d = tex->sampler_dim == GLSL_SAMPLER_DIM_3D;
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int slot = texture_slot(ctx, tex);
   int lod = -1, coord, dst;
   unsigned at;

   if (ci < 0 || slot < 0 || (tex->is_array && cube) ||
       (!cube && !is3d && tex->sampler_dim != GLSL_SAMPLER_DIM_2D) ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txl)) {
      fprintf(stderr, "g9p: only 2D and cube samples with a level in vertex shaders\n");
      return false;
   }
   if (tex->op == nir_texop_txl) {
      lod = lod_source(ctx, tex);
      if (lod < 0)
         return false;
   } else {
      lod = const_reg(ctx, 0);
      lod = lod < 0 ? lod : low_reg(ctx, lod);
      if (lod < 0)
         return false;
   }
   struct tex_extras extras;

   if (!tex_extras(ctx, tex, &extras))
      return false;
   coord = alloc_low_range(ctx, 4);
   if (coord < 0)
      return false;
   ctx->temps |= BITFIELD64_RANGE(coord, 4);
   for (unsigned c = 0; c < (cube || is3d || tex->is_array ? 3 : 2); c++) {
      const int r = src_reg(ctx, nir_get_scalar(tex->src[ci].src.ssa, c));

      if (r < 0)
         return false;
      if (c == 2 && tex->is_array) {
         /* the layer as an integer, uint(z + 0.5), as in fragment shaders */
         const int half = const_reg(ctx, 0x3f000000);

         if (half < 0)
            return false;
         g9p_alu2(ctx->c, G9P_FADD, coord + 2, r, half, false);
         g9p_convert(ctx->c, coord + 2, coord + 2, G9P_F2U);
      } else {
         g9p_alu2(ctx->c, G9P_OR, coord + c, r, r, false);
      }
   }
   /* The cube op reads r0-r2 (no other source in Apple's code), reserved in such a shader */
   if (cube) {
      for (unsigned c = 3; c-- > 0;)
         G9P_EMIT(ctx->c, 0x2198, 0x0100 | 2 * c, 0x0100 | (coord + c) << 2, 0x0154, 0x0038);
      g9p_cube_coords(ctx->c, 2 * coord, 0);
   }
   /* a cube's result over its coordinates, as in Apple's code */
   if (cube) {
      dst = coord;
      ctx->temps &= ~BITFIELD64_RANGE(coord, 4);
   } else {
      dst = alloc_range(ctx, 4);
      if (dst < 0)
         return false;
   }
   at = ctx->c->n;
   g9p_sample_vertex(ctx->c, dst, tex_state_dword(ctx, slot), tex_sampler_dword(ctx, slot), coord,
                     lod);
   if (cube) {
      (*g9p_code_word(ctx->c, at)) = ((*g9p_code_word(ctx->c, at)) & ~0x0f00) | G9P_TEX_CUBE << 8;
      (*g9p_code_word(ctx->c, at + 2)) |= 0x8000;
   } else if (is3d) {
      (*g9p_code_word(ctx->c, at)) = ((*g9p_code_word(ctx->c, at)) & ~0x0f00) | G9P_TEX_3D << 8;
   } else if (tex->is_array) {
      (*g9p_code_word(ctx->c, at)) = ((*g9p_code_word(ctx->c, at)) & ~0x0f00) | G9P_TEX_2D_ARRAY << 8;
      (*g9p_code_word(ctx->c, at + 2)) |= 0x8000;
   }
   extras_patch(ctx, at, &extras);
   /* the vertex form's compare also sets bit 15 of W6 (Apple's sample_compare at a level) */
   if (extras.compare)
      (*g9p_code_word(ctx->c, at + 6)) |= 0x8000;
   g9p_wait(ctx->c);
   release(ctx, &tex->instr);
   for (unsigned c = 0; c < 4; c++) {
      ctx->reg[key(&tex->def, c)] = dst + c;
      if (c >= tex->def.num_components || !ctx->last_use[key(&tex->def, c)])
         ctx->busy &= ~BITFIELD64_BIT(dst + c);
   }
   return true;
}

/*
 * A 2D sample, the f32 result in four consecutive registers. Coordinates
 * that are two consecutive varying components (texture(t, v_uv)) are
 * iterated straight to the sampler; computed ones are copied to r0-r1,
 * where the sample reads them (as Apple's code for t.sample(s, uv * 2.0 +
 * 0.25) does; r0-r1 are free until the colour output).
 */
#include "g9p_a9_tex.h"
static bool
emit_tex(struct g9p_ctx *ctx, nir_tex_instr *tex)
{
   G9P_A9_TEX(ctx, tex);
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int slot = texture_slot(ctx, tex);
   int first, second, dst;

   if (tex->op == nir_texop_txs)
      return emit_txs(ctx, tex);
   if (tex->op == nir_texop_txf_ms)
      return emit_txf_ms(ctx, tex);
   if (tex->op == nir_texop_query_levels)
      return emit_query_levels(ctx, tex);
   /* compute samples as vertex shaders do: explicit levels, no derivatives */
   if (ctx->stage == MESA_SHADER_VERTEX || ctx->stage == MESA_SHADER_COMPUTE)
      return emit_tex_explicit_regs(ctx, tex);
   if (tex->is_array || tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_3D)
      return emit_tex_layered(ctx, tex);
   const bool gather = tex->op == nir_texop_tg4 && !tex->is_shadow &&
      !tex->is_sparse && !tex->array_is_lowered_cube && !tex->is_gather_implicit_lod &&
      tex->component == 0 && !nir_tex_instr_has_explicit_tg4_offsets(tex);
   if (ctx->stage != MESA_SHADER_FRAGMENT || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->is_array || ci < 0 || slot < 0 ||
       (!gather && tex->op != nir_texop_tex && tex->op != nir_texop_txl && tex->op != nir_texop_txb)) {
      fprintf(stderr, "g9p: only plain 2D samples of combined image samplers so far\n");
      return false;
   }
   first = varying_component(ctx, nir_get_scalar(tex->src[ci].src.ssa, 0));
   second = varying_component(ctx, nir_get_scalar(tex->src[ci].src.ssa, 1));
   if (tex->op == nir_texop_tex && first >= 0 && second == first + 1) {
      struct tex_extras extras;

      if (!tex_extras(ctx, tex, &extras))
         return false;
      release(ctx, &tex->instr);
      dst = alloc_range(ctx, 4);
      if (dst < 0)
         return false;
      /*
       * Only a program's first sample iterates to the sampler: helper pixels have no
       * coordinates in a second one, and its level is wrong where a quad leaves the
       * primitive (dEQP samplers.multi_tex_2d). Later ones iterate into r0-r1.
       */
      if (ctx->num_frag_samples) {
         g9p_iterate(ctx->c, 0, first, 2, true);
         g9p_wait(ctx->c);
         g9p_sample_regs(ctx->c, dst, tex_state_dword(ctx, slot), tex_sampler_dword(ctx, slot));
      } else {
         g9p_sample_varying(ctx->c, dst, first, 2, tex_state_dword(ctx, slot),
                            tex_sampler_dword(ctx, slot));
         ctx->out->straight_samples = true;
      }
      /* the sample is its last five words */
      extras_patch(ctx, ctx->c->n - 5, &extras);
      note_sample(ctx, tex, ctx->c->n - 5);
      ctx->out->num_varyings = MAX2(ctx->out->num_varyings, first / 4 + 1);
   } else {
      const int lod = lod_source(ctx, tex);
      struct tex_extras extras;

      if (lod == -2 || !tex_extras(ctx, tex, &extras))
         return false;
      for (unsigned c = 0; c < 2; c++) {
         const int r = src_reg(ctx, nir_get_scalar(tex->src[ci].src.ssa, c));

         if (r < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, c, r, r, false);
      }
      release(ctx, &tex->instr);
      dst = alloc_range(ctx, 4);
      if (dst < 0)
         return false;
      {
         const unsigned at = ctx->c->n;

         g9p_sample_regs(ctx->c, dst, tex_state_dword(ctx, slot), tex_sampler_dword(ctx, slot));
         if (gather)
            *g9p_code_word(ctx->c, at + 3) |= 0x4000;
         sample_lod(ctx, tex, at, lod);
         extras_patch(ctx, at, &extras);
         note_sample(ctx, tex, at);
      }
   }
   g9p_wait(ctx->c);
   for (unsigned c = 0; c < 4; c++) {
      ctx->reg[key(&tex->def, c)] = dst + c;
      if (c >= tex->def.num_components || !ctx->last_use[key(&tex->def, c)])
         ctx->busy &= ~BITFIELD64_BIT(dst + c);
   }
   return true;
}
#include "g9p_a9_intrinsics.h"
static bool
emit_intrinsic(struct g9p_ctx *ctx, nir_intrinsic_instr *intr)
{
   G9P_A9_INTRINSICS
   switch (intr->intrinsic) {
   case nir_intrinsic_load_local_invocation_index:
      /* r0 at entry; reserved from the start when used, or its copy (generate()) */
      ctx->reg[key(&intr->def, 0)] = ctx->stage == MESA_SHADER_COMPUTE ? ctx->vertex_reg : 0;
      return true;

   case nir_intrinsic_load_workgroup_id:
      for (unsigned c = 0; c < intr->def.num_components; c++) {
         int r;

         if (!ctx->last_use[key(&intr->def, c)])
            continue;
         r = alloc_reg(ctx);
         if (r < 0)
            return false;
         /* A9: z is in its own word after the barrier counter (g9p_a9.h G9P_A9_TG_WGID_Z) */
         const bool a9_z = ctx->out->a9 && c == 2;
         g9p_tg_load(ctx->c, r, a9_z ? G9P_A9_TG_WGID_Z : c);
         if (a9_z)
            ctx->out->a9_wgid_z = true;
         ctx->reg[key(&intr->def, c)] = r;
      }
      g9p_wait(ctx->c);
      ctx->out->uses_workgroup_id = true;
      return true;

   case nir_intrinsic_ssbo_atomic: {
      /*
       * Apple's device atomic (metal-tt, atomic_fetch_*_explicit): W0 8110 (add, sub, exchange),
       * a110 (and, or, xor), 9110 (umin, imin, umax, imax), the variant in W1 bits 6-7; W1 the
       * address pair (1 | pair << 2) << 8 and the result << 1, W2 8900 | a zero register << 1,
       * W3 1102, W4 8000 | the data << 1; a wait after it
       */
      static const struct { nir_atomic_op op; uint16_t w0, v; } ops[] = {
         { nir_atomic_op_iadd, 0x8110, 0 }, { nir_atomic_op_xchg, 0x8110, 2 },
         { nir_atomic_op_iand, 0xa110, 0 }, { nir_atomic_op_ior, 0xa110, 1 },
         { nir_atomic_op_ixor, 0xa110, 2 }, { nir_atomic_op_umin, 0x9110, 0 },
         { nir_atomic_op_imin, 0x9110, 1 }, { nir_atomic_op_umax, 0x9110, 2 },
         { nir_atomic_op_imax, 0x9110, 3 },
      };
      const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
      unsigned k = 0;

      while (k < ARRAY_SIZE(ops) && ops[k].op != op)
         k++;
      if (ctx->stage != MESA_SHADER_COMPUTE || k == ARRAY_SIZE(ops) || intr->def.bit_size != 32) {
         fprintf(stderr, "g9p: ssbo atomic %d in stage %d not supported yet\n", op, ctx->stage);
         return false;
      }
      const int slot = buffer_slot(ctx, intr->src[0]);
      int off = src_reg(ctx, nir_get_scalar(intr->src[1].ssa, 0));
      int data = src_reg(ctx, nir_get_scalar(intr->src[2].ssa, 0));
      int zero = const_reg(ctx, 0);

      if (slot < 0 || off < 0 || data < 0 || zero < 0)
         return false;
      off = low_reg(ctx, off);
      data = low_reg(ctx, data);
      zero = low_reg(ctx, zero);
      const int pair = alloc_pair(ctx);

      if (off < 0 || data < 0 || zero < 0 || pair < 0)
         return false;
      ctx->temps |= BITFIELD64_RANGE(pair, 2);
      g9p_addr(ctx->c, pair, 2 * slot, off, 0, false);
      const int dst = alloc_low_temp(ctx);

      if (dst < 0)
         return false;
      G9P_EMIT(ctx->c, ops[k].w0, (1 | pair << 2) << 8 | ops[k].v << 6 | dst << 1, 0x8900 | zero << 1,
               0x1102, 0x8000 | data << 1);
      g9p_wait(ctx->c);
      release(ctx, &intr->instr);
      /* The packet always executes. Only an SSA consumer needs the old
       * value after its mandatory wait and instruction temporaries.
       */
      if (ctx->last_use[key(&intr->def, 0)]) {
         const int r = alloc_reg(ctx);

         if (r < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, r, dst, dst, false);
         ctx->reg[key(&intr->def, 0)] = r;
      }
      ctx->busy &= ~ctx->temps;
      ctx->temps = 0;
      return true;
   }

   case nir_intrinsic_ssbo_atomic_swap: {
      /*
       * Compare-and-swap, which has no device atomic of its own: the A9's
       * loop (g5p_device_cas()), each lane in turn loading the word,
       * comparing it and storing the new value
       */
      if (ctx->stage != MESA_SHADER_COMPUTE || intr->def.bit_size != 32 ||
          nir_intrinsic_atomic_op(intr) != nir_atomic_op_cmpxchg) {
         fprintf(stderr, "g9p: ssbo compare-and-swap in stage %d not supported yet\n", ctx->stage);
         return false;
      }
      const int slot = buffer_slot(ctx, intr->src[0]);
      const int off = src_reg(ctx, nir_get_scalar(intr->src[1].ssa, 0));
      const int cmp = src_reg(ctx, nir_get_scalar(intr->src[2].ssa, 0));
      const int val = src_reg(ctx, nir_get_scalar(intr->src[3].ssa, 0));
      const int pair = alloc_pair(ctx), i = alloc_temp(ctx), dst = alloc_reg(ctx);

      if (slot < 0 || off < 0 || cmp < 0 || val < 0 || pair < 0 || i < 0 || dst < 0 ||
          pair > 30 || dst > 31 || i > 31)
         return false;
      ctx->temps |= BITFIELD64_RANGE(pair, 2);
      g9p_addr(ctx->c, pair, 2 * slot, off, 0, false);
      g5p_device_cas(ctx->c, pair, dst, cmp, val, i, ctx->st);
      release(ctx, &intr->instr);
      ctx->reg[key(&intr->def, 0)] = dst;
      ctx->busy &= ~ctx->temps;
      ctx->temps = 0;
      return true;
   }

   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_get_ubo_size: {
      /*
       * The size from the descriptor: compute's binding DMA copies it
       * (pvr_arch_g9p.c). Vertex and fragment: a slot whose "buffer" is the
       * descriptor's size dword (buffer_addrs() in pvr_arch_g9p_gfx.c), read
       * as its dword 0 like any constant-offset buffer load (WebGPU
       * arrayLength(), Tint's bounds clamps)
       */
      const int slot = buffer_slot_flags(ctx, intr->src[0], G9P_BINDING_SIZE);
      int zero = const_reg(ctx, 0), r;

      if (slot >= 0 && ctx->stage == MESA_SHADER_FRAGMENT) {
         if (zero < 0)
            return false;
         ctx->out->buffers[slot].dwords = MAX2(ctx->out->buffers[slot].dwords, 1);
         release(ctx, &intr->instr);
         r = alloc_reg(ctx);
         if (r < 0)
            return false;
         g9p_mov_uniform(ctx->c, r, fs_dword(ctx, slot, 0), zero);
         ctx->reg[key(&intr->def, 0)] = r;
         return true;
      }
      if (slot >= 0 && ctx->stage == MESA_SHADER_VERTEX) {
         unsigned before = 0;

         for (int k = 0; k < slot; k++)
            before += ctx->prev_dwords[k];
         const unsigned vs_base = g9p_vs_buf_base(ctx->tex_total);

         if (before < G9P_VS_BUF_DWORDS && vs_base + before < G9P_VS_UNIFORM_LIMIT) {
            /* the draw copies dword 0 of the slot's buffer into the common store */
            ctx->out->buffers[slot].dwords = MAX2(ctx->out->buffers[slot].dwords, 1);
            release(ctx, &intr->instr);
            if (zero < 0)
               return false;
            r = alloc_reg(ctx);
            if (r < 0)
               return false;
            g9p_mov_uniform(ctx->c, r, vs_base + before, zero);
            ctx->reg[key(&intr->def, 0)] = r;
            return true;
         }
         /* else a memory load through the slot's address (offset 0) */
         int off = zero < 0 ? zero : low_reg(ctx, zero), pair;
         if (off < 0)
            return false;
         pair = alloc_pair(ctx);
         if (pair < 0)
            return false;
         ctx->temps |= BITFIELD64_RANGE(pair, 2);
         g9p_addr(ctx->c, pair, 2 * slot, off, 0, false);
         uint64_t pair_bits = BITFIELD64_RANGE(pair, 2);
         ctx->temps &= ~pair_bits;
         release(ctx, &intr->instr);
         r = alloc_reg(ctx);
         if (r < 0)
            return false;
         g9p_mem_at(ctx->c, false, G9P_SIZE_U32, r, pair);
         g9p_wait(ctx->c);
         ctx->busy &= ~pair_bits;
         ctx->busy |= BITFIELD64_BIT(r);
         ctx->reg[key(&intr->def, 0)] = r;
         return true;
      }
      if (ctx->stage != MESA_SHADER_COMPUTE)
         return false;

      zero = zero < 0 ? zero : low_reg(ctx, zero);
      if (slot < 0 || zero < 0)
         return false;
      r = alloc_reg(ctx);
      if (r < 0)
         return false;
      g9p_mov_uniform(ctx->c, r, 2 * slot, zero);
      ctx->reg[key(&intr->def, 0)] = r;
      ctx->busy &= ~ctx->temps;
      ctx->temps = 0;
      return true;
   }

   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared: {
      /*
       * Threadgroup memory with registers (metal-tt, threadgroup arrays): 2114, W1 a base
       * register (1 | base << 2) << 8, store 0x80 and the value << 1, W2 0x8100 | the index
       * << 1 (0x0800: times 4), W3 0002; a wait after a load. Bytes: base 0, the index the
       * offset. The workgroup IDs hold words 0-2 (the PDS program's), so shared data starts
       * 16 bytes in.
       */
      const bool store = intr->intrinsic == nir_intrinsic_store_shared;
      nir_def *v = store ? intr->src[0].ssa : &intr->def;
      const unsigned base = nir_intrinsic_base(intr) + G9P_SHARED_BASE;
      int off = src_reg(ctx, nir_get_scalar(intr->src[store ? 1 : 0].ssa, 0));
      int t, kb;

      if (v->bit_size != 32 || v->num_components != 1 || off < 0) {
         fprintf(stderr, "g9p: shared memory: one 32-bit value at a time so far\n");
         return false;
      }
      kb = const_reg(ctx, base);
      t = alloc_low_temp(ctx);
      /* Apple's: the byte address in the base register, a zero index (times 4) in W2 */
      int z = const_reg(ctx, 0);

      z = z < 0 ? z : low_reg(ctx, z);
      if (kb < 0 || t < 0 || z < 0)
         return false;
      g9p_alu2(ctx->c, G9P_IADD, t, off, kb, false);
      if (store) {
         int data = src_reg(ctx, nir_get_scalar(v, 0));

         data = data < 0 ? data : low_reg(ctx, data);
         if (data < 0)
            return false;
         G9P_EMIT(ctx->c, 0x2114, (1 | t << 2) << 8 | 0x80 | data << 1, 0x8900 | z << 1, 0x0002);
         g9p_wait(ctx->c);
         release(ctx, &intr->instr);
      } else {
         const int dst = alloc_low_temp(ctx);
         int r;

         if (dst < 0)
            return false;
         G9P_EMIT(ctx->c, 0x2114, (1 | t << 2) << 8 | dst << 1, 0x8900 | z << 1, 0x0002);
         g9p_wait(ctx->c);
         release(ctx, &intr->instr);
         r = alloc_reg(ctx);
         if (r < 0)
            return false;
         g9p_alu2(ctx->c, G9P_OR, r, dst, dst, false);
         ctx->reg[key(&intr->def, 0)] = r;
      }
      ctx->busy &= ~ctx->temps;
      ctx->temps = 0;
      return true;
   }

   case nir_intrinsic_barrier:
      /*
       * Workgroups within one task run in step: the barrier is the memory's: the wait, and for
       * device memory Apple's fence (c330 1100 0900 1000, threadgroup_barrier(mem_device))
       */
      if (nir_intrinsic_memory_modes(intr) & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image))
         G9P_EMIT(ctx->c, 0xc330, 0x1100, 0x0900, 0x1000);
      g9p_wait(ctx->c);
      return true;

   case nir_intrinsic_load_num_workgroups: {
      /* common-store dwords the dispatch fills (pvr_arch_g9p.c): x, y in one slot, z in another */
      const int xy = g9p_buffer_slot(ctx->out, G9P_NUM_WORKGROUPS, 0);
      const int z = g9p_buffer_slot(ctx->out, G9P_NUM_WORKGROUPS, 1);
      int zero = const_reg(ctx, 0);

      zero = zero < 0 ? zero : low_reg(ctx, zero);
      if (xy < 0 || z < 0 || zero < 0)
         return false;
      for (unsigned c = 0; c < intr->def.num_components; c++) {
         int r;

         if (!ctx->last_use[key(&intr->def, c)])
            continue;
         r = alloc_reg(ctx);
         if (r < 0)
            return false;
         g9p_mov_uniform(ctx->c, r, c < 2 ? 2 * xy + c : 2 * z, zero);
         ctx->reg[key(&intr->def, c)] = r;
      }
      ctx->busy &= ~ctx->temps;
      ctx->temps = 0;
      return true;
   }

   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_load_vulkan_descriptor:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
      /* resolved where they are used */
      return true;

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse: {
      /*
       * Apple's dfdx(), dfdy(): 0198 dst src 0144 0200, 0144 0400. Bit 0 of W3 (0145) marks
       * the program's last derivative, after which helper pixels are gone: left off, as
       * samples after it want them too.
       */
      const bool y = intr->intrinsic == nir_intrinsic_ddy ||
                     intr->intrinsic == nir_intrinsic_ddy_fine ||
                     intr->intrinsic == nir_intrinsic_ddy_coarse;
      int regs[4], dst[4];

      ctx->out->uses_derivatives = true;
      for (unsigned c = 0; c < intr->def.num_components; c++) {
         regs[c] = src_reg(ctx, nir_get_scalar(intr->src[0].ssa, c));
         /* the operand's register field stops at r31 */
         if (regs[c] >= 32)
            regs[c] = low_reg(ctx, regs[c]);
         if (regs[c] < 0)
            return false;
      }
      /* each result over no source still to come */
      for (unsigned c = 0; c < intr->def.num_components; c++) {
         dst[c] = alloc_temp(ctx);
         if (dst[c] < 0)
            return false;
         G9P_EMIT(ctx->c, g9p_w0(ctx->c, 0x0198), g9p_dst(ctx->c, dst[c]),
                  0x0100 | regs[c] << 2, 0x0144, y ? 0x0400 : 0x0200);
      }
      for (unsigned c = 0; c < intr->def.num_components; c++)
         ctx->temps &= ~BITFIELD64_BIT(dst[c]);
      release(ctx, &intr->instr);
      for (unsigned c = 0; c < intr->def.num_components; c++) {
         ctx->reg[key(&intr->def, c)] = dst[c];
         if (!ctx->last_use[key(&intr->def, c)])
            ctx->busy &= ~BITFIELD64_BIT(dst[c]);
      }
      return true;
   }
   case nir_intrinsic_load_front_face: {
      /* Apple's read of the face register, then 0/~0 */
      int r, zero, dst, flag, slot;

      if (ctx->stage != MESA_SHADER_FRAGMENT)
         return false;
      /* the register is the winding: the state says which one is front */
      slot = g9p_buffer_slot(ctx->out, G9P_FRONT_FACE, 0);
      r = alloc_temp(ctx);
      zero = const_reg(ctx, 0);
      flag = alloc_temp(ctx);
      dst = alloc_reg(ctx);
      if (slot < 0 || r < 0 || zero < 0 || flag < 0 || dst < 0)
         return false;
      ctx->out->buffers[slot].dwords = MAX2(ctx->out->buffers[slot].dwords, 1);
      G9P_EMIT(ctx->c, 0x0198, g9p_dst(ctx->c, r), 0x0131, 0x0110, 0x0154, 0x0038);
      if (!emit_select_const(ctx, G9P_EQ, false, r, zero, 0, ~0u, dst))
         return false;
      g9p_mov_uniform(ctx->c, flag, fs_dword(ctx, slot, 0), zero);
      g9p_alu2(ctx->c, G9P_XOR, dst, dst, flag, false);
      ctx->reg[key(&intr->def, 0)] = dst;
      release(ctx, &intr->instr);
      return true;
   }
   case nir_intrinsic_load_vertex_id:
      /* r0 at entry (the vertex kick's DOUTW), pinned in vertex shaders */
      ctx->reg[key(&intr->def, 0)] = ctx->vertex_reg;
      return true;
   case nir_intrinsic_load_instance_id:
      /* r1 at entry (the vertex kick's second DOUTW), pinned likewise */
      ctx->reg[key(&intr->def, 0)] = ctx->instance_reg;
      return true;
   case nir_intrinsic_load_base_instance: {
      /* firstInstance: the draw's parameter slot holds it (g9p_cmd_draw()) */
      const int slot = g9p_buffer_slot(ctx->out, G9P_DRAW_PARAMS, 0);
      const int zero = const_reg(ctx, 0);
      int r;

      if (ctx->stage != MESA_SHADER_VERTEX)
         return false;
      release(ctx, &intr->instr);
      r = alloc_reg(ctx);
      if (slot < 0 || zero < 0 || r < 0)
         return false;
      g9p_mov_uniform(ctx->c, r, 2 * slot, zero);
      ctx->reg[key(&intr->def, 0)] = r;
      return true;
   }
   case nir_intrinsic_load_xfb_address: {
      const int slot = g9p_buffer_slot(ctx->out, G9P_XFB, nir_intrinsic_base(intr));
      const int zero = const_reg(ctx, 0);
      int r;

      release(ctx, &intr->instr);
      r = alloc_reg(ctx);
      if (slot < 0 || zero < 0 || r < 0)
         return false;
      g9p_mov_uniform(ctx->c, r, 2 * slot, zero);
      ctx->reg[key(&intr->def, 0)] = r;
      return true;
   }
   case nir_intrinsic_load_per_vertex_input:
      return emit_attrib_load(ctx, intr);
   case nir_intrinsic_load_input:
      if (ctx->stage == MESA_SHADER_VERTEX)
         return emit_attrib_load(ctx, intr);
      {
         const unsigned n = nir_intrinsic_io_semantics(intr).location - VARYING_SLOT_VAR0;

         return emit_varying_load(ctx, intr, n >= G9P_MAX_VARYINGS || !ctx->out->varying_linear[n]);
      }
   case nir_intrinsic_load_frag_coord:
      return emit_frag_coord(ctx, intr);
   case nir_intrinsic_load_point_coord:
      return emit_point_coord(ctx, intr);
   case nir_intrinsic_demote:
   case nir_intrinsic_terminate:
      /*
       * `6804` discards every lane, the mask stack notwithstanding: only
       * outside control flow (conditional ones are discard_if, see
       * discards_to_if())
       */
      if (intr->instr.block->cf_node.parent->type != nir_cf_node_function) {
         fprintf(stderr, "g9p: discard inside control flow not supported yet\n");
         return false;
      }
      g9p_discard(ctx->c);
      ctx->out->uses_discard = true;
      return true;
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate_if: {
      /* discard where the condition (0 or ~0) is not 0 */
      int r = src_reg(ctx, nir_get_scalar(intr->src[0].ssa, 0)), zero = const_reg(ctx, 0);

      if (r < 0 || zero < 0)
         return false;
      if (ctx->defer_discard) {
         /* its condition in its own register, for the depth's mask level at the end */
         if (ctx->disc_reg >= 0)
            return g9p_fail(ctx->out, "two discards in a shader writing its depth");
         if (ctx->temps & BITFIELD64_BIT(r)) {
            int own = alloc_reg(ctx);

            if (own < 0)
               return false;
            g9p_alu2(ctx->c, G9P_OR, own, r, r, false);
            r = own;
         }
         pin(ctx, r);
         ctx->disc_reg = r;
         ctx->c->uses_stack = true; /* the epilogue's push */
         release(ctx, &intr->instr);
         ctx->out->uses_discard = true;
         return true;
      }
      g9p_discard_cmp(ctx->c, G9P_DISCARD_INE, r, zero);
      release(ctx, &intr->instr);
      ctx->out->uses_discard = true;
      return true;
   }
   case nir_intrinsic_load_interpolated_input:
      return emit_varying_load(ctx, intr, perspective(intr));
   case nir_intrinsic_store_output:
      return emit_output(ctx, intr);
   case nir_intrinsic_load_output:
      return emit_fb_fetch(ctx, intr);

   case nir_intrinsic_store_ssbo:
      return emit_mem(ctx, intr, buffer_slot(ctx, intr->src[1]),
                      nir_get_scalar(intr->src[2].ssa, 0), 0, &intr->src[0]);
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:
      /* uniform buffers: the same descriptor (address first) and loads */
      return emit_mem(ctx, intr, buffer_slot(ctx, intr->src[0]),
                      nir_get_scalar(intr->src[1].ssa, 0), 0, NULL);
   case nir_intrinsic_load_push_constant:
      return emit_mem(ctx, intr, g9p_buffer_slot(ctx->out, G9P_PUSH_CONSTANTS, 0),
                      nir_get_scalar(intr->src[0].ssa, 0), nir_intrinsic_base(intr),
                      NULL);

   case nir_intrinsic_decl_reg: {
      int r;

      if (nir_intrinsic_num_components(intr) != 1 || nir_intrinsic_bit_size(intr) != 32 ||
          nir_intrinsic_num_array_elems(intr)) {
         fprintf(stderr, "g9p: only scalar 32-bit NIR registers\n");
         return false;
      }
      /* allocated at its first use (nir_reg()) */
      (void)r;
      return true;
   }
   case nir_intrinsic_load_reg: {
      /* nir_trivialize_registers: read right before its uses */
      int r = nir_reg(ctx, intr->src[0].ssa);

      if (r < 0)
         return false;
      if (r >= 32) {
         /* parked above r31: into a register of the load's own */
         int low = alloc_reg(ctx);

         if (low < 0)
            return false;
         g9p_mov_from_high(ctx->c, low, r);
         r = low;
      }
      ctx->reg[key(&intr->def, 0)] = r;
      release(ctx, &intr->instr);
      return true;
   }
   case nir_intrinsic_store_reg: {
      int dst = nir_reg(ctx, intr->src[1].ssa);
      nir_scalar v = nir_get_scalar(intr->src[0].ssa, 0);
      uint32_t imm;
      int src;

      if (is_const(v, &imm) && dst >= 32) {
         /* above r31 through the OR form only (vertex code: "Registers above r31") */
         src = const_reg(ctx, imm);
         if (src < 0)
            return false;
         g9p_mov_to_high(ctx->c, dst, src);
      } else if (is_const(v, &imm)) {
         g9p_mov_imm(ctx->c, dst, imm);
      } else {
         src = src_reg(ctx, v);
         if (src < 0)
            return false;
         if (dst >= 32)
            g9p_mov_to_high(ctx->c, dst, src);
         else if (src != dst)
            g9p_add_imm(ctx->c, dst, src, 0);
      }
      release(ctx, &intr->instr);
      return true;
   }
   default:
      fprintf(stderr, "g9p: intrinsic %s not supported yet\n",
              nir_intrinsic_infos[intr->intrinsic].name);
      return false;
   }
}

static bool
emit_instr(struct g9p_ctx *ctx, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_alu:
      return emit_alu(ctx, nir_instr_as_alu(instr));
   case nir_instr_type_intrinsic:
      return emit_intrinsic(ctx, nir_instr_as_intrinsic(instr));
   case nir_instr_type_tex:
      return emit_tex(ctx, nir_instr_as_tex(instr));
   case nir_instr_type_deref:
      /* texture derefs: resolved by emit_tex() */
      return true;
   case nir_instr_type_jump:
      /* a break is emitted by the if whose branch it ends (emit_if()) */
      return nir_instr_as_jump(instr)->type == nir_jump_return ||
             (nir_instr_as_jump(instr)->type == nir_jump_break &&
              instr == nir_block_last_instr(instr->block) &&
              instr->block->cf_node.parent->type == nir_cf_node_if);
   default:
      return false;
   }
}

static nir_block *
only_block(struct exec_list *list)
{
   if (exec_list_length(list) != 1)
      return NULL;
   return nir_cf_node_as_block(exec_node_data(nir_cf_node, exec_list_get_head(list), node));
}

/* A branch that ends by breaking out of the innermost loop */
static bool
ends_with_break(struct exec_list *list)
{
   nir_block *block = only_block(list);
   nir_instr *instr = block ? nir_block_last_instr(block) : NULL;

   return instr && instr->type == nir_instr_type_jump &&
          nir_instr_as_jump(instr)->type == nir_jump_break;
}

static bool
is_empty(struct exec_list *list)
{
   nir_block *block = only_block(list);

   return block && exec_list_is_empty(&block->instr_list);
}

static bool emit_cf_list(struct g9p_ctx *ctx, struct exec_list *list);

/*
 * Compare for an if; *@sense is true when "compare passed" means the
 * condition holds.
 */
static bool
emit_branch_cmp(struct g9p_ctx *ctx, nir_if *nif, bool *sense)
{
   nir_alu_instr *cmp = branch_compare(nif->condition.ssa);
   unsigned cond;
   bool is_float = false;
   int a, b;

   if (!cmp) {
      int r = src_reg(ctx, nir_get_scalar(nif->condition.ssa, 0));

      if (r >= 0)
         r = one_src(ctx, r);
      if (r < 0)
         return false;
      /* condition true: != 0, as unsigned > 0 */
      g9p_cmp_imm(ctx->c, G9P_UGT, r, 0);
      *sense = true;
      return true;
   }

   switch (cmp->op) {
   case nir_op_flt32:  cond = G9P_FLT; *sense = true;  is_float = true; break;
   case nir_op_fge32:  cond = G9P_FLT; *sense = false; is_float = true; break;
   case nir_op_feq32:  cond = G9P_FEQ; *sense = true;  is_float = true; break;
   case nir_op_fneu32: cond = G9P_FEQ; *sense = false; is_float = true; break;
   case nir_op_ilt32:  cond = G9P_SLT; *sense = true;  break;
   case nir_op_ige32:  cond = G9P_SLT; *sense = false; break;
   case nir_op_ult32:  cond = G9P_ULT; *sense = true;  break;
   case nir_op_uge32:  cond = G9P_ULT; *sense = false; break;
   case nir_op_ieq32:  cond = G9P_EQ;  *sense = true;  break;
   default:            cond = G9P_EQ;  *sense = false; break; /* ine32 */
   }
   a = src_reg(ctx, nir_get_scalar(cmp->src[0].src.ssa, cmp->src[0].swizzle[0])); G9P_A9_BRANCH_IMMEDIATE();
   b = src_reg(ctx, nir_get_scalar(cmp->src[1].src.ssa, cmp->src[1].swizzle[0]));
   if (a < 0 || b < 0)
      return false;
   g9p_cmp_reg(ctx->c, cond, a, b, is_float);
   ctx->busy &= ~ctx->temps;
   ctx->temps = 0;
   return true;
}

/* After the if: its condition's registers whose last use it was */
static void
release_condition(struct g9p_ctx *ctx, nir_if *nif)
{
   nir_alu_instr *cmp = branch_compare(nif->condition.ssa);

   if (!cmp) {
      release_src(&nif->condition, ctx);
      return;
   }
   for (unsigned i = 0; i < 2; i++)
      release_scalar(ctx, cmp->src[i].src.ssa, cmp->src[i].swizzle[0]);
}

/*
 * Break, then skip to the loop's exit when no lane is left, as Apple's
 * compiler does: the instructions after a break must not run with every
 * lane inactive (a second break then hangs the GPU).
 */
static bool
emit_break(struct g9p_ctx *ctx, bool when_true)
{
   /*
    * The stack is each lane's count of levels to come back up. A break at the top of the
    * loop's body leaves it at the loop's two; under ifs it must also outlast their pops, or
    * the lane wakes up at their end: Apple's push, 86d6 setting the count, pop.
    */
   if (ctx->if_depth) {
      ctx->c->uses_stack = true;
      g9p_push_if(ctx->c, ctx->st, !when_true);
      G9P_EMIT(ctx->c, g9p_w0(ctx->c, 0x0188), g9p_st_dst(ctx->c, ctx->st),
               0x0101 | (2 + ctx->if_depth + 1) << 1, 0x0120, 0x86d6);
      g9p_pop_levels(ctx->c, ctx->st, 1);
      return true;
   }
   g9p_loop_break(ctx->c, ctx->st, when_true);
   if (ctx->num_exit_jumps == ctx->max_exit_jumps) {
      unsigned capacity = ctx->max_exit_jumps * 2;
      unsigned *jumps = capacity > ctx->max_exit_jumps ?
         reralloc(ctx->c, ctx->exit_jumps, unsigned, capacity) : NULL;
      if (!jumps)
         return g9p_fail(ctx->out, "allocation failure growing loop exits");
      ctx->exit_jumps = jumps;
      ctx->max_exit_jumps = capacity;
   }
   ctx->exit_jumps[ctx->num_exit_jumps++] = g9p_jump(ctx->c, G9P_JMP_NONE, 0);
   return true;
}

/*
 * Push, then branch, else, else branch, pop; each branch is skipped when no
 * lane takes it (jumps to the else and to the pop, as Apple's compiler
 * emits them).
 */
static bool
emit_if_else(struct g9p_ctx *ctx, nir_if *nif, bool sense)
{
   unsigned to_else, to_pop;

   if (ctx->if_depth >= G9P_MAX_IF_DEPTH)
      return g9p_fail(ctx->out, "control flow nested deeper than %u", G9P_MAX_IF_DEPTH);
   /* keep the lanes for which the condition holds */
   g9p_push_if(ctx->c, ctx->st, !sense);
   ctx->if_depth++;
   to_else = g9p_jump(ctx->c, G9P_JMP_NONE, 0);
   if (!emit_cf_list(ctx, &nif->then_list))
      return false;
   g9p_jump_patch(ctx->c, to_else, 2 * (int)(ctx->c->n - to_else));
   g9p_else(ctx->c, ctx->st);
   to_pop = g9p_jump(ctx->c, G9P_JMP_NONE, 0);
   if (!emit_cf_list(ctx, &nif->else_list))
      return false;
   g9p_jump_patch(ctx->c, to_pop, 2 * (int)(ctx->c->n - to_pop));
   g9p_pop_levels(ctx->c, ctx->st, 1);
   ctx->if_depth--;
   return true;
}

static bool
emit_if(struct g9p_ctx *ctx, nir_if *nif)
{
   bool sense;

   if (!emit_branch_cmp(ctx, nif, &sense))
      return false;

   /*
    * A branch ending with a break (side 0: then, 1: else):
    * - nothing before the break: those lanes leave the loop at once, and
    *   every lane still active took the other branch, which runs inline;
    * - otherwise both branches run under their mask level, and after the
    *   pop the lanes that took the breaking branch leave (compared again;
    *   the operands stay live, see walk_liveness()).
    */
   for (unsigned side = 0; side < 2; side++) {
      struct exec_list *taken = side ? &nif->else_list : &nif->then_list;
      struct exec_list *other = side ? &nif->then_list : &nif->else_list;
      nir_block *block = only_block(taken);
      /* break the lanes whose compare passed (or failed) */
      bool when_passed = side ? !sense : sense;

      if (!ends_with_break(taken))
         continue;
      if (nir_block_first_instr(block) == nir_block_last_instr(block)) {
         if (!emit_break(ctx, when_passed))
            return false;
         G9P_A9_EMPTY_BREAK_BEFORE(ctx, side);
         if (!emit_cf_list(ctx, other))
            return false;
         G9P_A9_EMPTY_BREAK_AFTER(ctx, side);
         release_condition(ctx, nif);
         return true;
      }

      if (!emit_if_else(ctx, nif, sense))
         return false;
      if (!emit_branch_cmp(ctx, nif, &sense) || !emit_break(ctx, when_passed))
         return false;
      release_condition(ctx, nif);
      return true;
   }

   if (!emit_if_else(ctx, nif, sense))
      return false;
   release_condition(ctx, nif);
   return true;
}

/* A stretched range may end without an instruction reading its key. */
static void
expire_keys(struct g9p_ctx *ctx, unsigned end, bool decls_only, unsigned outer)
{
   if (!ctx->pressure && !ctx->fragment_pressure_retry)
      return;
   for (unsigned i = ctx->dies_at[end]; i < ctx->dies_at[end + 1]; i++) {
      const unsigned k = ctx->dies_keys[i];
      const int r = ctx->reg[k];
      if (r < 0 || ctx->released[k] ||
          (decls_only && (!ctx->is_decl[k] || r >= 32)))
         continue;
      if (outer != UINT_MAX) {
         const unsigned birth = ctx->is_decl[k] ? ctx->reg_first[k / 4] : ctx->def_ip[k / 4];
         if (birth < outer)
            continue;
      }
      ctx->released[k] = 1;
      if (ctx->is_decl[k]) {
         ctx->pinned &= ~BITFIELD64_BIT(r);
         ctx->busy &= ~BITFIELD64_BIT(r);
      } else if (!(ctx->pinned & BITFIELD64_BIT(r))) {
         ctx->busy &= ~BITFIELD64_BIT(r);
      }
   }
}

/*
 * A value used in a loop it is defined outside of lives to the loop's end (use_scalar()),
 * where nothing reads it, so release_scalar() never frees it: freed here once the loop is
 * out, or it held its register to the end of the shader (a fragment shader of 17 loops ran
 * out of r0-r15 with no live value in them). NIR registers keep their own rule.
 */
static void
release_loop_end(struct g9p_ctx *ctx, unsigned lidx)
{
   const unsigned end = ctx->loops[lidx].end;
   /*
    * A loop that ends its parent's body shares the parent's end: a value from before the
    * parent is still read on the parent's next pass, so it waits for the parent's exit.
    */
   unsigned outer = UINT_MAX;

   for (unsigned l = 0; l < ctx->num_loops; l++)
      if (l != lidx && ctx->loops[l].end == end && ctx->loops[l].start < ctx->loops[lidx].start)
         outer = MIN2(outer, ctx->loops[l].start);
   if (outer != UINT_MAX && getenv("G9P_DEBUG"))
      fprintf(stderr, "g9p: loop %u ends its parent's body (end %u)\n", lidx, end);
   for (unsigned k = 0; k < ctx->num_keys; k++) {
      const int r = ctx->reg[k];

      if (r < 0 || r >= 64 || ctx->last_use[k] != end || ctx->released[k] || ctx->is_decl[k])
         continue;
      if (outer != UINT_MAX && ctx->def_ip[k / 4] < outer)
         continue;
      ctx->released[k] = 1;
      if (!(ctx->pinned & BITFIELD64_BIT(r)))
         ctx->busy &= ~BITFIELD64_BIT(r);
   }
}

static bool
emit_loop(struct g9p_ctx *ctx, nir_loop *loop)
{
   unsigned body;
   const unsigned lidx = ctx->emit_loop_index++;

   unsigned first_exit = ctx->num_exit_jumps;
   const unsigned outer_depth = ctx->if_depth;

   ctx->if_depth = 0;
   g9p_loop_begin(ctx->c, ctx->st);
   body = ctx->c->n;
   if (!emit_cf_list(ctx, &loop->body))
      return false;
   ctx->if_depth = outer_depth;
   g9p_jump(ctx->c, G9P_JMP_ANY, -2 * (int)(ctx->c->n - body));
   /* this loop's breaks skip to here when no lane is left */
   for (unsigned j = first_exit; j < ctx->num_exit_jumps; j++)
      g9p_jump_patch(ctx->c, ctx->exit_jumps[j],
                     2 * (int)(ctx->c->n - ctx->exit_jumps[j]));
   ctx->num_exit_jumps = first_exit;
   g9p_pop_levels(ctx->c, ctx->st, 2);
   if (ctx->pressure || ctx->fragment_pressure_retry) {
      unsigned outer = UINT_MAX;
      for (unsigned l = 0; l < ctx->num_loops; l++)
         if (l != lidx && ctx->loops[l].end == ctx->loops[lidx].end &&
             ctx->loops[l].start < ctx->loops[lidx].start)
            outer = MIN2(outer, ctx->loops[l].start);
      expire_keys(ctx, ctx->loops[lidx].end, false, outer);
   }
   else
      release_loop_end(ctx, lidx);
   if (ctx->stage == MESA_SHADER_VERTEX && ctx->vertex_reg == 0) {
      if (!ctx->vertex_id_freed && ctx->ip >= ctx->vertex_id_last_use) {
         ctx->pinned &= ~BITFIELD64_BIT(0);
         ctx->busy &= ~BITFIELD64_BIT(0);
         ctx->vertex_id_freed = true;
      }
      if (!ctx->instance_id_freed && ctx->ip >= ctx->instance_id_last_use) {
         ctx->pinned &= ~BITFIELD64_BIT(1);
         ctx->busy &= ~BITFIELD64_BIT(1);
         ctx->instance_id_freed = true;
      }
   }
   return true;
}

static bool
emit_cf_list(struct g9p_ctx *ctx, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (ctx->c->error) return false;
            ctx->ip++;
            /* NIR registers whose live range starts here (a loop's start) */
            if (ctx->ip <= ctx->decl_start_max) {
               for (unsigned i = ctx->decl_start_at[ctx->ip]; i < ctx->decl_start_at[ctx->ip + 1]; i++) {
                  if (nir_reg(ctx, ctx->decls[ctx->decl_starts[i]]) < 0)
                     return false;
               }
            }
            ctx->cur_instr = instr;
            /*
             * Attribute loads in flight: waited for before an instruction reading one, and
             * before anything but ALU ops and more attribute loads
             */
            if (ctx->pending_regs) {
               const bool attrib = instr->type == nir_instr_type_intrinsic &&
                  (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_input ||
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_per_vertex_input);

               if ((instr->type != nir_instr_type_alu && !attrib) ||
                   !nir_foreach_src(instr, src_not_pending, ctx))
                  flush_loads(ctx);
            }
            if (!emit_instr(ctx, instr)) {
               if (getenv("G9P_DEBUG") || !ctx->oom) {
                  fprintf(stderr, "g9p: cannot compile: ");
                  nir_print_instr(instr, stderr);
                  fprintf(stderr, "\n");
               }
               /* the refusal for the shader dump (pvr_g5p_shader_dump.h): the backend's own reason
                * if it gave one, then the instruction */
               if (ctx->out->a9) {
                  const size_t used = strnlen(ctx->out->a9_refusal, sizeof(ctx->out->a9_refusal));
                  FILE *f = fmemopen(ctx->out->a9_refusal + used, sizeof(ctx->out->a9_refusal) - used, "w");
                  if (f) {
                     fprintf(f, "%s%s", used ? ": " : "", ctx->oom ? "out of registers at " : "cannot compile ");
                     nir_print_instr(instr, f);
                     fclose(f);
                  }
               }
               return false;
            }
            if (!nir_foreach_def(instr, park_def, ctx))
               return false; /* a spill store out of temporaries (ctx->oom) */
            expire_keys(ctx, ctx->ip, true, UINT_MAX);
            if (ctx->stage == MESA_SHADER_VERTEX && ctx->vertex_reg == 0) {
               if (!ctx->vertex_id_freed && ctx->ip >= ctx->vertex_id_last_use) {
                  ctx->pinned &= ~BITFIELD64_BIT(0);
                  ctx->busy &= ~BITFIELD64_BIT(0);
                  ctx->vertex_id_freed = true;
               }
               if (!ctx->instance_id_freed && ctx->ip >= ctx->instance_id_last_use) {
                  ctx->pinned &= ~BITFIELD64_BIT(1);
                  ctx->busy &= ~BITFIELD64_BIT(1);
                  ctx->instance_id_freed = true;
               }
            }
         }
         break;
      case nir_cf_node_if:
         ctx->ip++;
         flush_loads(ctx);
         if (!emit_if(ctx, nir_cf_node_as_if(node)))
            return false;
         break;
      case nir_cf_node_loop:
         flush_loads(ctx);
         if (!emit_loop(ctx, nir_cf_node_as_loop(node)))
            return false;
         break;
      default:
         return false;
      }
   }
   return true;
}

/* The fragment shader writes gl_FragDepth (an output variable, or its store after lower_io) */
static bool
writes_frag_depth(nir_shader *nir)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_out) {
      if (var->data.location == FRAG_RESULT_DEPTH)
         return true;
   }
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(nir_instr_as_intrinsic(instr)).location == FRAG_RESULT_DEPTH)
               return true;
         }
      }
   }
   return false;
}

/* One code generation with the mask stack in @st */
static bool
generate(struct g9p_ctx *ctx, nir_function_impl *impl, unsigned st)
{
   if (ctx->out->a9) {
      ctx->out->a9_refusal[0] = a9_last_refusal[0] = 0;
      ctx->out->a9_num_uploads = 0;
   }
   uint16_t *body;
   unsigned body_n;

   bool stack;

   memset(ctx->reg, -1, impl->ssa_alloc * 4);
   memset(ctx->uni, -1, impl->ssa_alloc * 4 * sizeof(*ctx->uni));
   if (ctx->released)
      memset(ctx->released, 0, ctx->num_keys);
   ctx->emit_loop_index = 0;
   ctx->c->n = 0;
   ctx->c->uses_stack = false;
   ctx->busy = ctx->pinned = ctx->temps = 0;
   /* a retry starts over: the stores of the attempt that ran out of registers are gone */
   ctx->num_vs_stores = 0;
   ctx->frag_depth = -1;
   ctx->if_depth = 0;
   ctx->frag_mask = -1;
   ctx->disc_reg = -1;
   ctx->defer_discard = ctx->stage == MESA_SHADER_FRAGMENT &&
                        writes_frag_depth(impl->function->shader);
   ctx->num_vs_high = 0;
   ctx->max_reg = 0;
   ctx->st = st;
   for (unsigned k = 0; k < G9P_MAX_BUFFERS; k++)
      ctx->prev_dwords[k] = k < ctx->out->num_buffers ? ctx->out->buffers[k].dwords : 0;
   ctx->out->num_buffers = 0;
   ctx->out->uses_workgroup_id = false;
   ctx->out->num_varyings = 0;
   /* varyings the shader does not read are iterated with perspective */
   for (unsigned i = 0; i < G9P_MAX_VARYINGS; i++)
      ctx->out->varying_perspective[i] = true;
   ctx->out->num_textures = 0;
   ctx->out->uses_discard = false;
   ctx->num_exit_jumps = 0;
   ctx->num_outputs = 0;
   ctx->pending_regs = ctx->pending_pairs = 0;
   ctx->psize_reg = -1;
   for (unsigned i = 0; i < 4 * G9P_MAX_TARGETS; i++)
      ctx->colour[i] = -1;

   /*
    * Vertex shaders: r0 is the vertex index and r1 the instance index
    * throughout (attribute loads). Fragment shaders: r0-r1 take the colour
    * output's halves at the end.
    */
   if (ctx->stage == MESA_SHADER_FRAGMENT)
      ctx->busy = ctx->pinned = BITFIELD64_RANGE(0, 2);
   else if (ctx->stage == MESA_SHADER_VERTEX) {
      ctx->busy = ctx->pinned = 0;
      if (ctx->vertex_id_last_use)
         ctx->busy |= BITFIELD64_BIT(0), ctx->pinned |= BITFIELD64_BIT(0);
      if (ctx->instance_id_last_use)
         ctx->busy |= BITFIELD64_BIT(1), ctx->pinned |= BITFIELD64_BIT(1);
      ctx->vertex_id_freed = !ctx->vertex_id_last_use;
      ctx->instance_id_freed = !ctx->instance_id_last_use;
   }
   if (ctx->reserve_st_low)
      ctx->busy |= BITFIELD64_BIT(15), ctx->pinned |= BITFIELD64_BIT(15);
   /* 2D array and cube samples: their coordinates in r0-r3 (emit_tex_layered()) */
   if (ctx->stage == MESA_SHADER_FRAGMENT && uses_layered_tex(impl))
      ctx->busy |= BITFIELD64_RANGE(0, 4), ctx->pinned |= BITFIELD64_RANGE(0, 4);
   /* a vertex shader's cube samples use r0-r3 too: the indices kept elsewhere */
   ctx->vertex_reg = 0;
   ctx->instance_reg = 1;
   if (ctx->stage == MESA_SHADER_VERTEX && uses_layered_tex(impl)) {
      ctx->busy |= BITFIELD64_RANGE(0, 4), ctx->pinned |= BITFIELD64_RANGE(0, 4);
      ctx->vertex_id_freed = ctx->instance_id_freed = true;
      ctx->vertex_reg = alloc_pair(ctx);
      if (ctx->vertex_reg < 0)
         return false;
      ctx->instance_reg = ctx->vertex_reg + 1;
      ctx->pinned |= BITFIELD64_RANGE(ctx->vertex_reg, 2);
      g9p_alu2(ctx->c, G9P_OR, ctx->vertex_reg, 0, 0, false);
      g9p_alu2(ctx->c, G9P_OR, ctx->instance_reg, 1, 1, false);
   }
   /*
    * A10 compute takes the vertex form's samples (emit_tex_explicit_regs()), whose cubes use r0-r3
    * too: the local index, r0 at entry, then in a copy
    */
   if (ctx->stage == MESA_SHADER_COMPUTE && !ctx->out->a9 && uses_layered_tex(impl)) {
      bool local_index = false;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block)
            local_index |= instr->type == nir_instr_type_intrinsic &&
                           nir_instr_as_intrinsic(instr)->intrinsic ==
                              nir_intrinsic_load_local_invocation_index;
      }
      ctx->busy |= BITFIELD64_RANGE(0, 4), ctx->pinned |= BITFIELD64_RANGE(0, 4);
      if (local_index) {
         ctx->vertex_reg = alloc_reg(ctx);
         if (ctx->vertex_reg < 0)
            return false;
         ctx->pinned |= BITFIELD64_BIT(ctx->vertex_reg);
         g9p_alu2(ctx->c, G9P_OR, ctx->vertex_reg, 0, 0, false);
      }
   }

   /* compute: r0 holds the local index from the start when it is used. Pinned: every
    * load_local_invocation_index reads r0 without code, so r0 must not be reallocated after
    * the last use of one of them while another (e.g. after a loop) is still to come. */
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_local_invocation_index)
            ctx->busy |= ctx->pinned |= BITFIELD64_BIT(0);
      }
   }

   /* bucket the decls by live range start for emit_cf_list() (reg_first is final here) */
   ctx->decl_start_max = 0;
   for (unsigned d = 0; d < ctx->num_decls; d++) {
      const unsigned first = ctx->reg_first[ctx->decls[d]->index];
      if (first != UINT_MAX)
         ctx->decl_start_max = MAX2(ctx->decl_start_max, first);
   }
   ctx->decl_start_at = rzalloc_array(ctx->c, unsigned, ctx->decl_start_max + 2);
   ctx->decl_starts = ralloc_array(ctx->c, unsigned, MAX2(ctx->num_decls, 1));
   if (!ctx->decl_start_at || !ctx->decl_starts)
      return g9p_fail(ctx->out, "allocation failure bucketing register live ranges");
   for (unsigned d = 0; d < ctx->num_decls; d++) {
      const unsigned first = ctx->reg_first[ctx->decls[d]->index];
      if (first != UINT_MAX)
         ctx->decl_start_at[first + 1]++;
   }
   for (unsigned i = 1; i <= ctx->decl_start_max + 1; i++)
      ctx->decl_start_at[i] += ctx->decl_start_at[i - 1];
   {
      unsigned *fill = ralloc_array(ctx->c, unsigned, ctx->decl_start_max + 1);
      if (!fill)
         return g9p_fail(ctx->out, "allocation failure bucketing register live ranges");
      memcpy(fill, ctx->decl_start_at, (ctx->decl_start_max + 1) * sizeof(unsigned));
      for (unsigned d = 0; d < ctx->num_decls; d++) {
         const unsigned first = ctx->reg_first[ctx->decls[d]->index];
         if (first != UINT_MAX)
            ctx->decl_starts[fill[first]++] = d;
      }
      ralloc_free(fill);
   }

   ctx->num_def_by_index = impl->ssa_alloc;
   ctx->def_by_index = rzalloc_array(ctx->c, nir_def *, MAX2(impl->ssa_alloc, 1));
   if (!ctx->def_by_index)
      return g9p_fail(ctx->out, "allocation failure indexing defs");
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *d = nir_instr_def(instr);

         if (d && d->index < impl->ssa_alloc)
            ctx->def_by_index[d->index] = d;
      }
   }

   ctx->ip = 0; G9P_A9_GENERATE_INIT;
   ctx->num_frag_samples = 0;
   if (!emit_cf_list(ctx, &impl->body))
      return false;
   flush_loads(ctx);
   if (ctx->c->fragment)
      helper_samples_end(ctx);

   /*
    * Frame. Compute: prologue (thread count), mask stack, body, epilogue,
    * end. Vertex and fragment: the mask stack only when the body pushes
    * (control flow, selects), then the outputs; the last vertex output
    * write is the end.
    */
   stack = ctx->stage == MESA_SHADER_COMPUTE || ctx->c->uses_stack;
   if (ctx->c->error) return g9p_fail(ctx->out, "%s", ctx->c->error);
   body_n = ctx->c->n;
   G9P_A9_SET_BODYLESS(ctx, body_n);
   /*
    * An instruction-free A10 compute entrypoint needs no lane mask or stack.
    * Emit the canonical jump to an aligned END used by Apple's empty kernel
    * and g9p_usc_empty_kernel(). Require both empty NIR and empty emitted code:
    * no-resource shaders may still contain barriers or other side effects.
    * The command encoder still emits the dispatch and its ordinary fences.
    * Keep the A9's separately established bodyless launch policy unchanged.
    */
   if (ctx->stage == MESA_SHADER_COMPUTE && !ctx->out->a9 &&
       !body_n && is_empty(&impl->body)) {
      if (getenv("G9P_PIPELOG"))
         fprintf(stderr, "g9p: compute selected canonical empty-entrypoint frame\n");
      g9p_end(ctx->c);
      return !ctx->c->error || g9p_fail(ctx->out, "%s", ctx->c->error);
   }
   body = malloc(body_n * sizeof(uint16_t) + 1);
   if (!body)
      return g9p_fail(ctx->out, "allocation failure framing program code");
   memcpy(body, ctx->c->w, body_n * sizeof(uint16_t));
   ctx->c->n = 0;
   if (ctx->stage == MESA_SHADER_COMPUTE)
      g9p_prologue(ctx->c, 4 * ctx->out->num_buffers,
                   ctx->out->uses_workgroup_id || ctx->out->shared_size || ctx->num_spill_slots);
   if (stack) {
      /*
       * Fragment code: the stack at level 0, all lanes on, as Apple's first level starts
       * from. A pushed level here would leave helper pixels off, and derivatives wrong at
       * primitive edges.
       */
      if (ctx->c->fragment)
         G9P_EMIT(ctx->c, 0x0198, g9p_st_dst(ctx->c, st), 0x0101, 0x0120, 0x0154, 0x0038);
      else
         g9p_push_init(ctx->c, st);
   }
   if (ctx->num_spill_slots) {
      /* the lane's spill address, spill_base + 4 * r0 (r0 the local invocation index at entry), in its home;
       * r1-r2 are free before the body (the stack is in r@st) */
      if (ctx->stage != MESA_SHADER_COMPUTE || st <= 2) {
         free(body);
         return g9p_fail(ctx->out, "spill slots without a compute frame");
      }
      g9p_alu2(ctx->c, G9P_IADD, 1, 0, 0, false);
      g9p_alu2(ctx->c, G9P_IADD, 1, 1, 1, false);
      g9p_mov_imm(ctx->c, 2, ctx->spill_base);
      g9p_alu2(ctx->c, G9P_IADD, 1, 1, 2, false);
      g9p_mov_to_high(ctx->c, ctx->spill_addr_home, 1);
   }
   g9p_emit(ctx->c, body, body_n);
   if (stack)
      g9p_pop(ctx->c, st);
   free(body);

   switch (ctx->stage) {
   case MESA_SHADER_VERTEX:
      if (!ctx->num_outputs && !ctx->point_size) {
         fprintf(stderr, "g9p: vertex shader without outputs\n");
         return false;
      }
      /* points: the size is the last output dword (Apple's vertex code) */
      if (ctx->point_size) {
         if (ctx->psize_reg < 0) {
            ctx->psize_reg = alloc_reg(ctx);
            if (ctx->psize_reg < 0)
               return false;
            g9p_mov_imm(ctx->c, ctx->psize_reg, 0x3f800000);
         }
         ctx->outputs[ctx->num_outputs].reg = ctx->psize_reg;
         ctx->outputs[ctx->num_outputs].slot = 4 + 4 * ctx->out->num_varyings;
         ctx->num_outputs++;
      }
      /*
       * Stores as Apple's: their addresses ahead of the outputs, the stores after
       * them, and nothing rewrites either (xfb1, xfb4.metal, iOS `store`; PR #6's notes)
       */
      struct { int slot, off, pair; } addrs[16];
      unsigned num_addrs = 0;

      /* what the outputs and stores still read: not for the address registers */
      for (unsigned i = 0; i < ctx->num_vs_stores; i++) {
         ctx->busy |= BITFIELD64_BIT(ctx->vs_stores[i].off);
         if (ctx->vs_stores[i].data < 32)
            ctx->busy |= BITFIELD64_BIT(ctx->vs_stores[i].data);
      }
      for (unsigned i = 0; i < ctx->num_outputs; i++)
         ctx->busy |= BITFIELD64_BIT(ctx->outputs[i].reg);

      for (unsigned i = 0; i < ctx->num_vs_stores; i++) {
         const struct g9p_vs_store *st = &ctx->vs_stores[i];
         unsigned k;

         for (k = 0; k < num_addrs; k++) {
            if (addrs[k].slot == st->slot && addrs[k].off == st->off)
               break;
         }
         if (k < num_addrs)
            continue;
         if (num_addrs == ARRAY_SIZE(addrs))
            return false;

         const int low = low_reg(ctx, st->off);
         const int pair = low < 0 ? -1 : alloc_pair(ctx);

         if (pair < 0)
            return false;
         g9p_addr(ctx->c, pair, 2 * st->slot, low, 0, false);
         ctx->busy &= ~ctx->temps;
         ctx->temps = 0;
         addrs[num_addrs].slot = st->slot;
         addrs[num_addrs].off = st->off;
         addrs[num_addrs++].pair = pair;
      }
      for (unsigned i = 0; i + (ctx->num_vs_stores ? 0 : 1) < ctx->num_outputs; i++)
         g9p_vs_output(ctx->c, ctx->outputs[i].reg, ctx->outputs[i].slot);
      if (ctx->num_vs_stores) {
         /*
          * Values above r31 come back into free registers for their store; a wait
          * after each batch lets the next batch reuse them (Apple's, 8 stores and 004d)
          */
         unsigned batch = 0;

         for (unsigned i = 0; i < ctx->num_vs_stores; i++) {
            const struct g9p_vs_store *st = &ctx->vs_stores[i];
            unsigned k = 0;
            int data = st->data;

            while (addrs[k].slot != st->slot || addrs[k].off != st->off)
               k++;
            if (data >= 32) {
               data = alloc_temp(ctx);
               if (data < 0 || data >= 32) {
                  /* no room left in this batch: finish it and take the first free one */
                  if (data >= 32)
                     ctx->busy &= ~BITFIELD64_BIT(data);
                  g9p_wait(ctx->c);
                  batch = 0;
                  ctx->busy &= ~ctx->temps;
                  ctx->temps = 0;
                  data = alloc_temp(ctx);
                  if (data < 0 || data >= 32)
                     return false;
               }
               g9p_mov_from_high(ctx->c, data, st->data);
            }
            g9p_mem_at(ctx->c, true, G9P_SIZE_U32, data, addrs[k].pair);
            (*g9p_code_word(ctx->c, ctx->c->n - 1)) |= st->dword;
            if (++batch == 8 && i + 1 < ctx->num_vs_stores) {
               g9p_wait(ctx->c);
               batch = 0;
               ctx->busy &= ~ctx->temps;
               ctx->temps = 0;
            }
         }
         ctx->busy &= ~ctx->temps;
         ctx->temps = 0;
         g9p_end_vertex_stores(ctx->c);
      } else
         g9p_end_vertex(ctx->c, ctx->outputs[ctx->num_outputs - 1].reg,
                        ctx->outputs[ctx->num_outputs - 1].slot);
      ctx->out->num_outputs = 4 + 4 * ctx->out->num_varyings + ctx->point_size;
      break;
   case MESA_SHADER_FRAGMENT: {
      bool colour = false;

      unsigned words = 0;

      for (unsigned i = 0; i < 4 * G9P_MAX_TARGETS; i++)
         colour |= ctx->colour[i] >= 0;
      for (unsigned t = 0; t < G9P_MAX_TARGETS; t++)
         words += ctx->out->targets[t].present ? g9p_output_words(ctx->out->targets[t].output) : 0;
      /*
       * Before the colour moves, which may take these registers (as Apple's order).
       * A shader writing its depth and discarding: the depth only from the lanes kept, under
       * a mask level, and no discard instruction (Rogue's form, a predicated `depthf`).
       * The ISP keeps the depth buffer where no depth came. A `6004` anywhere in such a
       * shader made whole 8x8 groups or tiles take the rasterized depth instead, at
       * random, even when no lane discarded (comet's depth rebuild, cs/gen_deepvar.mjs).
       */
      if (ctx->disc_reg >= 0 && ctx->frag_depth >= 0) {
         g9p_cmp_imm(ctx->c, G9P_UGT, ctx->disc_reg, 0);
         g9p_push_if(ctx->c, ctx->st, true);
         G9P_EMIT(ctx->c, 0x2104, 2 * ctx->frag_depth);
         g9p_pop_levels(ctx->c, ctx->st, 1);
      } else if (ctx->frag_depth >= 0) {
         G9P_EMIT(ctx->c, 0x2104, 2 * ctx->frag_depth);
      }
      if (ctx->frag_mask >= 0)
         G9P_EMIT(ctx->c, 0x6104, 2 * ctx->frag_mask);
      if (colour) {
         /* unwritten components: 0 */
         for (unsigned i = 0; i < 4 * G9P_MAX_TARGETS; i++) {
            if (ctx->out->targets[i / 4].present && ctx->colour[i] < 0) {
               ctx->colour[i] = alloc_reg(ctx);
               if (ctx->colour[i] < 0)
                  return false;
               g9p_mov_imm(ctx->c, ctx->colour[i], 0);
            }
         }
         if (!emit_colour(ctx))
            return false;
         if (ctx->out->native_blend)
            g9p_blend(ctx->c, ctx->out->native_blend_kind, ctx->out->native_keep_alpha);
      }
      ctx->out->output_words = MAX2(ctx->out->output_words, colour ? words : 0);
      g9p_end_fragment(ctx->c, colour ? words : 0);
      break;
   }
   default:
      G9P_A9_END_PAD(ctx); g9p_end(ctx->c);
      break;
   }
   return !ctx->c->error || g9p_fail(ctx->out, "%s", ctx->c->error);
}

int
g9p_buffer_slot(struct g9p_shader *out, unsigned set, unsigned binding)
{
   unsigned k;

   for (k = 0; k < out->num_buffers; k++) {
      if (out->buffers[k].set == set && out->buffers[k].binding == binding)
         return k;
   }
   if (k == G9P_MAX_BUFFERS)
      return -1;
   out->buffers[k].set = set;
   out->buffers[k].binding = binding;
   out->buffers[k].dwords = 0;
   out->num_buffers++;
   return k;
}



/* every phi: a vector phi would become a vector NIR register (dEQP random.all_features) */
static uint8_t
phis_scalar(const nir_instr *instr, const void *data)
{
   return 1;
}

/* The A10 USC shifts saturate for an out-of-range count (0 for a count of 32 or
 * more, in every stage). NIR's 32-bit shifts use the low five bits. Do this after algebraic optimization,
 * which is allowed to remove an explicit count mask for NIR shifts.
 */
static bool
mask_shift_count(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_ishl && alu->op != nir_op_ushr && alu->op != nir_op_ishr) ||
       alu->def.bit_size != 32 || alu->def.num_components != 1)
      return false;

   nir_scalar count = nir_scalar_chase_movs(nir_get_scalar(alu->src[1].src.ssa,
                                                           alu->src[1].swizzle[0]));
   if (nir_scalar_is_const(count) && nir_scalar_as_uint(count) < 32)
      return false;
   /* a count already below 32 ((v & 1) << 4): no mask */
   if (!nir_scalar_is_const(count) &&
       nir_unsigned_upper_bound(b->shader, data, count) < 32)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *masked = nir_scalar_is_const(count) ?
      nir_imm_int(b, nir_scalar_as_uint(count) & 31) :
      nir_iand_imm(b, nir_ssa_for_alu_src(b, alu, 1), 31);
   nir_src_rewrite(&alu->src[1].src, masked);
   alu->src[1].swizzle[0] = 0;
   return true;
}

/* No native find-MSB emitter yet: branchless binary search, including zero
 * and GLSL's signed negative-input convention. */
static bool
lower_find_msb(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_ufind_msb && alu->op != nir_op_ifind_msb)
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   if (alu->op == nir_op_ifind_msb)
      x = nir_bcsel(b, nir_ilt_imm(b, x, 0), nir_inot(b, x), x);
   nir_def *t = x, *r = nir_imm_int(b, 0);
   for (unsigned shift = x->bit_size / 2; shift; shift /= 2) {
      nir_def *upper = nir_ugt_imm(b, t, (1ull << shift) - 1);
      t = nir_bcsel(b, upper, nir_ushr_imm(b, t, shift), t);
      r = nir_iadd(b, r, nir_bcsel(b, upper, nir_imm_int(b, shift), nir_imm_int(b, 0)));
   }
   nir_def_replace(&alu->def, nir_bcsel(b, nir_ieq_imm(b, x, 0), nir_imm_int(b, -1), r));
   return true;
}

static void
optimize(nir_shader *nir)
{
   bool progress;

   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_lower_phis_to_scalar, phis_scalar, NULL);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      /* Algebraic lowering of find_lsb/ifind_msb introduces ufind_msb. */
      NIR_PASS(progress, nir, nir_shader_alu_pass, lower_find_msb,
               nir_metadata_control_flow, NULL);
      /* Algebraic lowering of extended multiplies can introduce mul_high. */
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
   } while (progress);
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/*
 * A buffer descriptor's second component (the offset of the
 * 32bit_index_offset address format) is always 0 here: the descriptor
 * address already includes the buffer offset. A literal 0 lets the
 * offsets of every buffer load fold to constants.
 */
static bool
zero_descriptor_offset(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_def *v;

   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor &&
       intr->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;
   if (intr->def.num_components != 2)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   v = nir_vec2(b, nir_channel(b, &intr->def, 0), nir_imm_int(b, 0));
   nir_def_rewrite_uses_after(&intr->def, v);
   return true;
}

/*
 * Framebuffer fetch (nir_lower_blend's load_output): each f32 component
 * from a raw 32-bit word of the tile (emit_fb_fetch(), dest_type uint32),
 * f16 to f32 in integer code: (h & 0x7fff) << 13 + 0x38000000, clamped to
 * [0, 1] as the attachment's unorm format would. The tile holds what the last
 * shader wrote, unclamped until it is written to memory: a blend that went
 * negative read back positive (dEQP fragment_ops).
 */
/*
 * Colour mask 0 on an integer target, which nir_lower_blend passes through as written
 * (it doesn't blend integers): store the tile's value. A float one blends it instead.
 */
static bool
lower_keep_target(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct g9p_shader *out = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   if (sem.location < FRAG_RESULT_DATA0 || sem.location >= FRAG_RESULT_DATA0 + G9P_MAX_TARGETS ||
       !out->targets[sem.location - FRAG_RESULT_DATA0].keep)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   sem.fb_fetch_output = true;
   nir_src_rewrite(&intr->src[0],
                   nir_load_output(b, intr->src[0].ssa->num_components, 32, nir_imm_int(b, 0),
                                   .base = nir_intrinsic_base(intr), .component = nir_intrinsic_component(intr),
                                   .dest_type = nir_intrinsic_src_type(intr), .io_semantics = sem));
   b->shader->info.fs.uses_fbfetch_output = true;
   return true;
}

/*
 * A target past what a pixel holds: each written channel straight to its pixel in the
 * (linear) image, at the address and pitch of the draw's block (g9p_overflow_targets()).
 */
static bool
lower_overflow_target(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct g9p_target *targets = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);

   if (sem.location < FRAG_RESULT_DATA0 || sem.location >= FRAG_RESULT_DATA0 + G9P_MAX_TARGETS)
      return false;
   const struct g9p_target *target = &targets[sem.location - FRAG_RESULT_DATA0];

   if (!target->overflow)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *index = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0), .desc_set = G9P_OVERFLOW_TARGETS,
                                              .binding = sem.location - FRAG_RESULT_DATA0,
                                              .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_def *pitch = nir_load_ubo(b, 1, 32, index, nir_imm_int(b, 8), .align_mul = 4, .range = 12);
   nir_def *coord = nir_load_frag_coord(b);
   nir_def *x = nir_f2u32(b, nir_channel(b, coord, 0)), *y = nir_f2u32(b, nir_channel(b, coord, 1));
   nir_def *pixel = nir_iadd(b, nir_imul(b, y, pitch),
                             nir_imul_imm(b, x, 4 * g9p_output_words(target->output)));
   nir_def *value = intr->src[0].ssa;
   const unsigned first = nir_intrinsic_component(intr);

   for (unsigned c = 0; c < value->num_components; c++) {
      const unsigned channel = first + c;

      if (!(nir_intrinsic_write_mask(intr) >> c & 1) || !(target->write_mask >> channel & 1) ||
          channel >= g9p_output_words(target->output))
         continue;
      nir_store_ssbo(b, nir_channel(b, value, c), index, nir_iadd_imm(b, pixel, 4 * channel), .align_mul = 4,
                     .write_mask = 1);
   }
   nir_instr_remove(&intr->instr);
   return true;
}

#define G9P_RAW_TILE_READ 0x7f

static bool
lower_fb_fetch_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct g9p_shader *out = data;
   nir_def *comps[4];

   /* range G9P_RAW_TILE_READ marks the raw word reads made here */
   if (intr->intrinsic != nir_intrinsic_load_output || nir_intrinsic_range(intr) == G9P_RAW_TILE_READ)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   const nir_io_semantics raw_sem = nir_intrinsic_io_semantics(intr);
   const unsigned read_target = raw_sem.location == FRAG_RESULT_COLOR ? 0 : raw_sem.location - FRAG_RESULT_DATA0;

   /*
    * An output without an attachment reads undefined values in GL: zero (WebGL shaders
    * declare gl_FragData[0..7] and read them back with one attachment, the aquarium sample)
    */
   if (read_target >= G9P_MAX_TARGETS || !out->targets[read_target].present) {
      nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
      return true;
   }
   const enum g9p_output read_output = out->targets[read_target].output;
   const bool whole_words = read_output >= G9P_OUTPUT_RAW1;
   const bool sint = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) == nir_type_int;

   for (unsigned i = 0; i < intr->def.num_components; i++) {
      const unsigned k = nir_intrinsic_component(intr) + i;
      nir_def *word = nir_load_output(b, 1, 32, nir_imm_int(b, 0),
                                      .base = nir_intrinsic_base(intr), .component = whole_words ? k : k / 2,
                                      .range = G9P_RAW_TILE_READ, .dest_type = nir_type_uint32,
                                      .io_semantics = raw_sem);

      /* 32-bit channels are their own words */
      if (whole_words) {
         comps[i] = word;
         continue;
      }
      nir_def *h = k & 1 ? nir_ushr_imm(b, word, 16) : nir_iand_imm(b, word, 0xffff);

      /* integers: the tile's half is the value */
      if (out->targets[read_target].integer) {
         comps[i] = sint ? nir_ishr_imm(b, nir_ishl_imm(b, h, 16), 16) : h;
         continue;
      }
      nir_def *bits = nir_iadd_imm(b, nir_ishl_imm(b, nir_iand_imm(b, h, 0x7fff), 13),
                                   0x38000000);

      /* h - 1 >= 0x7fff: zero or negative */
      nir_def *low = nir_uge_imm(b, nir_iand_imm(b, nir_iadd_imm(b, h, -1), 0xffff), 0x7fff);

      /* a float target's tile value is its value: with its sign, not clamped */
      const gl_frag_result location = nir_intrinsic_io_semantics(intr).location;
      const unsigned target = location == FRAG_RESULT_COLOR ? 0 : location - FRAG_RESULT_DATA0;

      if (out->targets[target].is_float) {
         nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, h, 0x8000), 16);
         nir_def *zero = nir_ieq_imm(b, nir_iand_imm(b, h, 0x7fff), 0);

         comps[i] = nir_bcsel(b, zero, sign, nir_ior(b, sign, bits));
         continue;
      }
      comps[i] = nir_bcsel(b, low, nir_imm_int(b, 0),
                           nir_bcsel(b, nir_uge_imm(b, h, 0x3c00),
                                     nir_imm_int(b, 0x3f800000), bits));
      /* R5G6B5: the level lower_rgb565_output() wrote, as the stored value */
      if (out->targets[read_target].rgb565 && k < 3) {
         const unsigned scale = k == 1 ? 64 : 32;

         comps[i] = nir_fmul_imm(b, nir_fmin(b, nir_ffloor(b, nir_fmul_imm(b, comps[i], scale)),
                                             nir_imm_float(b, scale - 1)),
                                 1.0 / (scale - 1));
      }
   }
   nir_def_replace(&intr->def, nir_vec(b, comps, intr->def.num_components));
   return true;
}

/*
 * R5G6B5 targets: the PBE stores floor(v * 2^bits) of each channel (measured: a
 * 0-255 ramp blitted from RGBA8 took the top bits, a level low for 52 of 256
 * values in 5 bits and 42 in 6). The shader writes the middle of the level
 * nearest to v instead, (round(v * m) + 0.5) / 2^bits, which that keeps.
 */
static bool
lower_rgb565_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct g9p_target *targets = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const unsigned t = sem.location == FRAG_RESULT_COLOR ? 0 : sem.location - FRAG_RESULT_DATA0;

   if ((sem.location != FRAG_RESULT_COLOR && sem.location < FRAG_RESULT_DATA0) ||
       t >= G9P_MAX_TARGETS || !targets[t].rgb565 || intr->src[0].ssa->bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = intr->src[0].ssa;
   nir_def *comps[4];

   for (unsigned i = 0; i < v->num_components; i++) {
      const unsigned k = nir_intrinsic_component(intr) + i;
      const unsigned scale = k == 1 ? 64 : 32;

      comps[i] = nir_channel(b, v, i);
      if (k < 3) {
         nir_def *level = nir_ffloor(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fsat(b, comps[i]), scale - 1), 0.5));

         comps[i] = nir_fmul_imm(b, nir_fadd_imm(b, level, 0.5), 1.0 / scale);
      }
   }
   nir_src_rewrite(&intr->src[0], nir_vec(b, comps, v->num_components));
   return true;
}

/*
 * @s computes a constant: through movs, vecs and ALU operations of constants
 * (an offset explicit_io built as the descriptor's zeroed offset, taken out
 * of its vec2, plus a member's constant offset), which later passes fold
 */
static bool
g9p_scalar_is_const(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return true;
   if (!depth || !nir_scalar_is_alu(s))
      return false;
   for (unsigned i = 0; i < nir_op_infos[nir_scalar_alu_op(s)].num_inputs; i++) {
      if (!g9p_scalar_is_const(nir_scalar_chase_alu_src(s, i), depth - 1))
         return false;
   }
   return true;
}

/*
 * The buffer accesses robust access bounds: every storage buffer access,
 * and the uniform buffer loads at an offset only known when the shader runs.
 * Bounding the constant ones too cost the WebGL Aquarium vertex shader 31
 * registers instead of 16 and halved its geometry rate.
 */
static bool
robust_access_filter(const nir_intrinsic_instr *intr, const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return true;
   case nir_intrinsic_load_ubo:
      return !g9p_scalar_is_const(nir_get_scalar(intr->src[1].ssa, 0), 8);
   default:
      return false;
   }
}

/*
 * A fragment shader's storage-buffer atomics: the device atomic's fragment form is not
 * known (the compute form does nothing in fragment code), so a load, the operation and a
 * store through the fragment forms (emit_mem()). Not atomic between pixels that hit the
 * same word at once; WebGPU content (bakes taking a maximum) runs, its races aside.
 */
static bool
lower_fs_atomic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_ssbo_atomic && intr->intrinsic != nir_intrinsic_ssbo_atomic_swap)
      return false;
   if (intr->def.bit_size != 32 || intr->def.num_components != 1)
      return false;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   nir_def *index = intr->src[0].ssa, *offset = intr->src[1].ssa, *value = intr->src[2].ssa;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *old = nir_load_ssbo(b, 1, 32, index, offset, .align_mul = 4, .access = ACCESS_COHERENT);
   nir_def *now;

   switch (op) {
   case nir_atomic_op_xchg:
      now = value;
      break;
   case nir_atomic_op_cmpxchg:
      now = nir_bcsel(b, nir_ieq(b, old, value), intr->src[3].ssa, old);
      break;
   case nir_atomic_op_iadd: now = nir_iadd(b, old, value); break;
   case nir_atomic_op_imin: now = nir_imin(b, old, value); break;
   case nir_atomic_op_umin: now = nir_umin(b, old, value); break;
   case nir_atomic_op_imax: now = nir_imax(b, old, value); break;
   case nir_atomic_op_umax: now = nir_umax(b, old, value); break;
   case nir_atomic_op_iand: now = nir_iand(b, old, value); break;
   case nir_atomic_op_ior: now = nir_ior(b, old, value); break;
   case nir_atomic_op_ixor: now = nir_ixor(b, old, value); break;
   default:
      return false;
   }
   nir_store_ssbo(b, now, index, offset, .align_mul = 4, .write_mask = 1, .access = ACCESS_COHERENT);
   nir_def_replace(&intr->def, old);
   return true;
}

/* The first spill slot (G9P_SPILL_HOME) no parked range overlapping [@start, @end] holds, or -1 */
static int
spill_slot(const struct g9p_home_range *homed, unsigned num_homed, unsigned start, unsigned end,
           unsigned max_slots)
{
   for (unsigned s = 0; s < max_slots; s++) {
      bool free = true;

      for (unsigned i = 0; free && i < num_homed; i++)
         free = homed[i].home != G9P_SPILL_HOME + (int)s || homed[i].end < start || end < homed[i].start;
      if (free)
         return s;
   }
   return -1;
}

/*
 * One function, globals as locals; buffers and push constants lowered,
 * bounded with @robust: unless the pipeline disabled buffer robustness
 * (VK_EXT_pipeline_robustness), whose bounds checks cost a vertex shader
 * registers and time (Phong through Zink: 16 -> 20 registers, half the frame rate)
 */
static void
lower_front(nir_shader *nir, bool robust)
{
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   /* local arrays indexed dynamically: if-ladders, then SSA */
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out, UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo | nir_var_mem_ubo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_fs_atomic, nir_metadata_control_flow, NULL);
   /* shared variables: byte offsets into threadgroup memory (emit_shared()) */
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
   }
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_find_msb,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, zero_descriptor_offset,
            nir_metadata_control_flow, NULL);
   /*
    * Robust buffer access: the memory accesses of A10 compute and vertex
    * shaders stay inside their buffers (loads past the end read its start,
    * stores and atomics there are dropped), since far past a buffer they
    * fault the GPU. Fragment shaders read their uniform buffers from the
    * common store.
    */
   if (robust) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_robust_access, robust_access_filter, NULL);
   }
}

/*
 * Inputs and outputs: outputs through temporaries (their stores at the
 * end), lowered to scalar load/store intrinsics with the location as base
 */
/* gl_FragDepth reaches the depth test as it is: GL clamps it to [0, 1] */
static bool
clamp_frag_depth(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_DEPTH)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], nir_fsat(b, intr->src[0].ssa));
   return true;
}

static void
lower_io(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, impl, nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out)
      var->data.driver_location = var->data.location;
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4, 0);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, clamp_frag_depth, nir_metadata_control_flow, NULL);
}

/*
 * A discard at four samples keeps only sample 0 of the pixels it lets through
 * (measured: a conditional discard never taken left a quarter of every pixel,
 * at either sample rate, also with the full mask written). So a multisampled
 * shader's discards become its coverage: a mask of 0 where one is taken, and
 * the shader runs on. Not a shader that writes memory, whose stores and
 * atomics a discarded pixel must not make.
 */
bool
g9p_folds_discards(const nir_shader *nir)
{
   bool discards = false;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
               discards = true;
               break;
            case nir_intrinsic_store_ssbo:
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
            case nir_intrinsic_store_global:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
            case nir_intrinsic_image_deref_store:
            case nir_intrinsic_image_deref_atomic:
            case nir_intrinsic_image_deref_atomic_swap:
            case nir_intrinsic_image_store:
            case nir_intrinsic_image_atomic:
            case nir_intrinsic_image_atomic_swap:
               return false;
            default:
               break;
            }
         }
      }
   }
   return discards;
}

/*
 * Sample coverage and alpha to coverage: what the fragment writes as its mask, the word
 * `6104 half` reads (metal-tt: Apple's alpha to coverage is this mask computed in the
 * program). The alpha is the colour's before blending; 0, 1, 3, 7 or 15 samples by it.
 */
static void
lower_coverage(nir_shader *nir, const struct g9p_coverage *coverage)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *alpha = NULL;
   nir_variable *kept = NULL;

   if (g9p_folds_discards(nir)) {
      kept = nir_local_variable_create(impl, glsl_bool_type(), "kept");
      nir_store_var(&b, kept, nir_imm_true(&b), 1);
      nir_foreach_block_safe (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            b.cursor = nir_before_instr(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_terminate:
               nir_store_var(&b, kept, nir_imm_false(&b), 1);
               break;
            case nir_intrinsic_demote_if:
            case nir_intrinsic_terminate_if:
               nir_store_var(&b, kept, nir_iand(&b, nir_load_var(&b, kept), nir_inot(&b, intr->src[0].ssa)), 1);
               break;
            default:
               continue;
            }
            nir_instr_remove(instr);
         }
      }
   }
   b.cursor = nir_after_impl(impl);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

         /* the alpha, as a vec4's or by itself (Zink stores components one by one) */
         if (intr->intrinsic == nir_intrinsic_store_output &&
             (nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_DATA0 ||
              nir_intrinsic_io_semantics(intr).location == FRAG_RESULT_COLOR)) {
            const unsigned first = nir_intrinsic_component(intr);
            const unsigned n = intr->src[0].ssa->num_components;

            if (first <= 3 && 3 < first + n && (nir_intrinsic_write_mask(intr) >> (3 - first) & 1))
               alpha = nir_channel(&b, intr->src[0].ssa, 3 - first);
         }
      }
   }

   nir_def *index = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0), .desc_set = G9P_COVERAGE,
                                              .binding = 0, .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   nir_def *mask = nir_load_ubo(&b, 1, 32, index, nir_imm_int(&b, 0), .align_mul = 4, .range = 8);

   if (alpha) {
      nir_def *enabled = nir_load_ubo(&b, 1, 32, index, nir_imm_int(&b, 4), .align_mul = 4, .range = 8);
      const float count = coverage->samples == 2 || coverage->samples == 8 ? coverage->samples : 4;
      nir_def *n = nir_f2u32(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, nir_fsat(&b, alpha), count), 0.5f));
      /*
       * a nested set by the count kept. 4x: samples 0, 3, 1 and 2 in turn, so two
       * kept are a diagonal pair, as the GLES driver kept them. 8x: the centre
       * ones first, samples 0, 1, 5, 2, 3, 6, 7 and 4 (Vulkan's positions). 2x:
       * sample 0, then 1.
       */
      static const uint32_t nested2[] = { 0x0, 0x1, 0x3 };
      static const uint32_t nested4[] = { 0x0, 0x1, 0x9, 0xb, 0xf };
      static const uint32_t nested8[] = { 0x00, 0x01, 0x03, 0x23, 0x27, 0x2f, 0x6f, 0xef, 0xff };
      const unsigned samples = coverage->samples == 2 || coverage->samples == 8 ? coverage->samples : 4;
      const uint32_t *nested = samples == 2 ? nested2 : samples == 8 ? nested8 : nested4;
      nir_def *by_alpha = nir_imm_int(&b, nested[samples]);

      for (int k = samples - 1; k >= 0; k--)
         by_alpha = nir_bcsel(&b, nir_ieq_imm(&b, n, k), nir_imm_int(&b, nested[k]), by_alpha);

      mask = nir_iand(&b, mask, nir_bcsel(&b, nir_ine_imm(&b, enabled, 0), by_alpha, nir_imm_int(&b, ~0)));
   }
   if (kept)
      mask = nir_bcsel(&b, nir_load_var(&b, kept), mask, nir_imm_int(&b, 0));
   nir_store_output(&b, mask, nir_imm_int(&b, 0), .base = FRAG_RESULT_SAMPLE_MASK,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_SAMPLE_MASK, .io_semantics.num_slots = 1);
   nir->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
}

/* The last attempt at a vertex shader: in program order, every load at its use */
static thread_local bool g9p_no_schedule;
/*
 * Registers above r31 only once every attempt without them failed: a shader that fits
 * reloading its values runs far more instances at once (the aquarium's fish vertex shader:
 * 100 registers with homes on the first attempt, 4 instances, geometry 10x slower)
 */
static thread_local bool g9p_no_homes;
/*
 * A10 compute whose registers are too many for its workgroup in bank 1: values in bank 1
 * below this many (the mask stack after them), the rest parked in bank 0 as A9 compute
 * does (g9p_compile_compute_bank0()); 0: everything in bank 1
 */
static thread_local unsigned g9p_bank1_cap;
/* vertex shaders: attribute loads moved next to their uses (g9p_compile_vertex() tries both) */
static thread_local bool g9p_move_inputs;

/*
 * Vertex outputs right after their values, with emit_output() writing each
 * one out when the next comes (flush_outputs): a value stored early frees its
 * register, where stores gathered at the end (as Zink's shaders have them)
 * kept every output live at once (the aquarium's fish: 28 registers, 8
 * vertices per batch). Only stores of top-level blocks, after their sources.
 */
static bool
hoist_vertex_outputs(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_index_instrs(impl);
      nir_foreach_block (block, impl) {
         if (block->cf_node.parent->type != nir_cf_node_function)
            continue;
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;
            /* after the latest of its sources' definitions in this block */
            nir_instr *after = NULL;
            bool ok = true;

            for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; i++) {
               nir_instr *def = nir_def_instr(intr->src[i].ssa);

               if (def->block == block && (!after || after->index < def->index))
                  after = def;
            }
            if (!after)
               continue;
            /* phis stay first in their block */
            while (nir_instr_next(after) && nir_instr_next(after)->type == nir_instr_type_phi)
               after = nir_instr_next(after);
            if (nir_instr_next(after) == instr)
               continue;
            /* not past another store of the same output component */
            for (nir_instr *it = nir_instr_next(after); it && it != instr; it = nir_instr_next(it)) {
               if (it->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(it)->intrinsic == nir_intrinsic_store_output &&
                   nir_intrinsic_base(nir_instr_as_intrinsic(it)) == nir_intrinsic_base(intr) &&
                   nir_intrinsic_component(nir_instr_as_intrinsic(it)) == nir_intrinsic_component(intr))
                  ok = false;
            }
            if (!ok)
               continue;
            nir_instr_remove(instr);
            nir_instr_insert_after(after, instr);
            progress = true;
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
   return progress;
}
/*
 * Vertex shaders: an output store in a later top-level block than the values it stores
 * (nir_lower_io_to_temporaries puts every store at the end, after ANGLE's depth and flip
 * ifs) moved up to the end of the latest top-level block that defines one of them, for
 * hoist_vertex_outputs() to place right after its value. Otherwise every output computed
 * before such an if stayed live across it (the aquarium's fish shader: 20 output
 * components live at the end of its main block). Not past a store of the same output
 * component, a load of an output or a return.
 */
static bool
hoist_outputs_across_cf(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   if (!impl)
      return false;
   nir_index_blocks(impl);
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *block = nir_cf_node_as_block(node);

      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_store_output)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         nir_block *target = NULL;
         bool ok = true;

         for (unsigned i = 0; ok && i < nir_intrinsic_infos[intr->intrinsic].num_srcs; i++) {
            nir_block *b = nir_def_instr(intr->src[i].ssa)->block;

            /* a top-level block's values dominate all the code after it */
            ok = b->cf_node.parent->type == nir_cf_node_function;
            if (ok && (!target || b->index > target->index))
               target = b;
         }
         if (!ok || !target || target == block)
            continue;
         /* what lies between: the blocks after the target, then this block up to the store */
         nir_foreach_block(b, impl) {
            if (!ok || b->index <= target->index || b->index > block->index)
               continue;
            nir_foreach_instr(it, b) {
               if (it == instr)
                  break;
               if (it->type == nir_instr_type_jump &&
                   nir_instr_as_jump(it)->type != nir_jump_break &&
                   nir_instr_as_jump(it)->type != nir_jump_continue)
                  ok = false;
               if (it->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *other = nir_instr_as_intrinsic(it);

               if (other->intrinsic == nir_intrinsic_load_output ||
                   other->intrinsic == nir_intrinsic_load_per_vertex_output ||
                   (other->intrinsic == nir_intrinsic_store_output &&
                    nir_intrinsic_base(other) == nir_intrinsic_base(intr) &&
                    nir_intrinsic_component(other) == nir_intrinsic_component(intr)))
                  ok = false;
            }
         }
         if (!ok)
            continue;
         nir_instr_remove(instr);
         nir_instr_insert(nir_after_block_before_jump(target), instr);
         progress = true;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/*
 * Vertex shaders with flush_outputs: a scalar decl_reg created by
 * nir_convert_from_ssa (e.g. from nested if/else phis) whose sole read feeds a
 * single top-level store_output keeps a register pinned across the entire
 * shader. Rewriting each store_reg directly into a store_output lets
 * emit_store_output() emit g9p_vs_output() inline in each branch and eliminates
 * the decl_reg completely. VARYING_SLOT_POS.x stays top-level so
 * g9p_end_vertex() always has a final output.
 */
static bool
lower_output_decl_regs(nir_shader *nir, struct set *divergent_ifs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   if (!impl)
      return false;

   nir_metadata_require(impl, nir_metadata_block_index);

   unsigned slot_stores[NUM_TOTAL_VARYING_SLOTS][4] = { 0 };
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_output ||
             intr->intrinsic == nir_intrinsic_load_per_vertex_output)
            return false;
         if (intr->intrinsic == nir_intrinsic_store_output) {
            const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            const unsigned comp = nir_intrinsic_component(intr);
            if (sem.location < NUM_TOTAL_VARYING_SLOTS && comp < 4)
               slot_stores[sem.location][comp]++;
         }
      }
   }

   nir_builder b = nir_builder_create(impl);
   nir_block *start = nir_start_block(impl);
   nir_foreach_instr_safe(instr, start) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *decl = nir_instr_as_intrinsic(instr);
      if (decl->intrinsic != nir_intrinsic_decl_reg)
         continue;
      if (nir_intrinsic_num_components(decl) != 1 ||
          nir_intrinsic_bit_size(decl) != 32 ||
          nir_intrinsic_num_array_elems(decl) != 0)
         continue;

      nir_intrinsic_instr *load = NULL;
      unsigned num_stores = 0;
      bool ok = true;
      nir_foreach_use(use, &decl->def) {
         nir_instr *parent = nir_src_use_instr(use);
         if (parent->type != nir_instr_type_intrinsic) {
            ok = false;
            break;
         }
         nir_intrinsic_instr *u = nir_instr_as_intrinsic(parent);
         if (u->intrinsic == nir_intrinsic_load_reg &&
             use == &u->src[0] && nir_intrinsic_base(u) == 0) {
            if (load) {
               ok = false;
               break;
            }
            load = u;
         } else if (u->intrinsic == nir_intrinsic_store_reg &&
                    use == &u->src[1] && nir_intrinsic_base(u) == 0 &&
                    nir_intrinsic_write_mask(u) == 1) {
            num_stores++;
         } else {
            ok = false;
            break;
         }
      }
      if (!ok || !load || !num_stores)
         continue;

      if (!list_is_singular(&load->def.uses))
         continue;
      nir_src *load_use = list_first_entry(&load->def.uses, nir_src, use_link);
      if (nir_src_is_if(load_use))
         continue;
      nir_instr *out_parent = nir_src_use_instr(load_use);
      if (out_parent->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *out_intr = nir_instr_as_intrinsic(out_parent);
      if (out_intr->intrinsic != nir_intrinsic_store_output ||
          load_use != &out_intr->src[0] ||
          out_intr->num_components != 1 ||
          !nir_src_is_const(out_intr->src[1]) ||
          nir_src_as_uint(out_intr->src[1]) != 0 ||
          out_intr->instr.block->cf_node.parent->type != nir_cf_node_function ||
          load->instr.block->cf_node.parent->type != nir_cf_node_function)
         continue;

      const nir_io_semantics sem = nir_intrinsic_io_semantics(out_intr);
      const unsigned comp = nir_intrinsic_component(out_intr);
      if (sem.location >= NUM_TOTAL_VARYING_SLOTS || comp >= 4 ||
          slot_stores[sem.location][comp] != 1)
         continue;
      /*
       * Position and the varyings only. Not VARYING_SLOT_PSIZ: point pipelines
       * hold psize_reg until g9p_end_vertex()
       */
      if (sem.location == VARYING_SLOT_PSIZ ||
          !(sem.location == VARYING_SLOT_POS ||
            (sem.location >= VARYING_SLOT_VAR0 &&
             sem.location < VARYING_SLOT_VAR0 + G9P_MAX_VARYINGS)))
         continue;
      if (sem.location == VARYING_SLOT_POS && comp == 0)
         continue;

      /* Ensure every store_reg precedes the final load_reg in block order. */
      nir_foreach_use(use, &decl->def) {
         nir_instr *parent = nir_src_use_instr(use);
         if (parent == &load->instr)
            continue;
         if (parent->block->index > load->instr.block->index) {
            ok = false;
            break;
         }
      }
      if (!ok)
         continue;

      /*
       * An output write ignores the execution mask: the lanes that skip a branch would
       * be written as well. Only branches of ifs all the lanes take the same way
       * (divergence analysis before nir_convert_from_ssa, whose load_regs carry
       * none), and no loops.
       */
      nir_foreach_use(use, &decl->def) {
         nir_instr *parent = nir_src_use_instr(use);
         if (parent == &load->instr)
            continue;
         for (nir_cf_node *n = parent->block->cf_node.parent;
              ok && n->type != nir_cf_node_function; n = n->parent) {
            if (n->type == nir_cf_node_loop)
               ok = false;
            else if (n->type == nir_cf_node_if &&
                     _mesa_set_search(divergent_ifs, nir_cf_node_as_if(n)))
               ok = false;
         }
      }
      if (!ok)
         continue;

      /* Rewrite every store_reg into a direct store_output at its exact site. */
      nir_foreach_use_safe(use, &decl->def) {
         nir_instr *parent = nir_src_use_instr(use);
         if (parent == &load->instr)
            continue;
         nir_intrinsic_instr *st = nir_instr_as_intrinsic(parent);
         b.cursor = nir_before_instr(&st->instr);
         nir_intrinsic_instr *no = nir_intrinsic_instr_create(nir, nir_intrinsic_store_output);
         no->num_components = 1;
         no->src[0] = nir_src_for_ssa(st->src[0].ssa);
         no->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
         nir_intrinsic_set_base(no, nir_intrinsic_base(out_intr));
         nir_intrinsic_set_range(no, nir_intrinsic_range(out_intr));
         nir_intrinsic_set_write_mask(no, 1);
         nir_intrinsic_set_component(no, comp);
         nir_intrinsic_set_src_type(no, nir_intrinsic_src_type(out_intr));
         nir_intrinsic_set_io_semantics(no, sem);
         nir_builder_instr_insert(&b, &no->instr);
         nir_instr_remove(&st->instr);
      }

      nir_instr_remove(&out_intr->instr);
      nir_instr_remove(&load->instr);
      nir_instr_remove(&decl->instr);
      progress = true;
   }

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* A vertex shader value that holds no register: a constant, or a common-store dword (emit_mem()) */
static bool
g9p_free_value(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (instr->type == nir_instr_type_load_const || instr->type == nir_instr_type_undef)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   return (intr->intrinsic == nir_intrinsic_load_ubo && nir_src_is_const(intr->src[1])) ||
          (intr->intrinsic == nir_intrinsic_load_push_constant && nir_src_is_const(intr->src[0]));
}

struct sink_state {
   const uint32_t *key;
   nir_instr *instr;
   nir_def *seen[8];
   unsigned num_seen, dying;
   bool unknown;
};

/* Counts the sources holding a register whose last use is @st->instr */
static bool
sink_count_dying(nir_src *src, void *data)
{
   struct sink_state *st = data;
   nir_def *def = src->ssa;

   if (g9p_free_value(def))
      return true;
   for (unsigned i = 0; i < st->num_seen; i++) {
      if (st->seen[i] == def)
         return true;
   }
   if (st->num_seen == ARRAY_SIZE(st->seen)) {
      st->unknown = true;
      return true;
   }
   st->seen[st->num_seen++] = def;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return true;
      nir_instr *user = nir_src_use_instr(use);

      if (user->block != st->instr->block || user->type == nir_instr_type_phi ||
          (user != st->instr && st->key[user->index] > st->key[st->instr->index]))
         return true;
   }
   st->dying++;
   return true;
}

static void
sink_number(nir_block *block, uint32_t *key)
{
   uint32_t k = 1024;

   nir_foreach_instr(instr, block) {
      key[instr->index] = k;
      k += 1024;
   }
}

/*
 * Vertex shaders: ALU results (and, with the attribute loads moved, those loads) computed
 * right before their first use in their block, bottom up, so that a whole expression follows
 * its root. Only where that lengthens no more live ranges than it shortens: at most one of
 * the instruction's sources that hold a register ends there. nir_opt_move moves an ALU op
 * only when all but one of its sources are constants, which left matrix products computed
 * long before their uses: the aquarium's fish shader (viewProjection * world * position)
 * had 43 scalars live at once, and 47 registers with values parked above r31. Not in loops,
 * whose code runs again with the values of the round before.
 */
/*
 * Readonly SSBO loads in shaders without SSBO/global writes can be freely
 * reordered and sunk to their uses to cut register pressure.
 */
static bool
mark_readonly_ssbos_reorderable(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_store_ssbo:
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap:
         case nir_intrinsic_store_global:
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_global_atomic_swap:
            return false;
         default:
            break;
         }
      }
   }

   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_ssbo)
            continue;
         enum gl_access_qualifier access = nir_intrinsic_access(intr);
         if ((access & ACCESS_NON_WRITEABLE) && !(access & ACCESS_CAN_REORDER)) {
            nir_intrinsic_set_access(intr, access | ACCESS_CAN_REORDER);
            progress = true;
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_all);
}

static bool
sink_vertex_values(nir_shader *nir, bool move_inputs, bool move_ssbos)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   if (!impl)
      return false;
   const unsigned n = nir_index_instrs(impl);
   uint32_t *key = calloc(MAX2(n, 1), sizeof(*key));
   nir_instr **order = malloc(MAX2(n, 1) * sizeof(*order));

   if (!key || !order) {
      free(key);
      free(order);
      return false;
   }
   nir_foreach_block(block, impl) {
      bool in_loop = false;

      for (nir_cf_node *p = block->cf_node.parent; p && p->type != nir_cf_node_function; p = p->parent)
         in_loop |= p->type == nir_cf_node_loop;
      if (in_loop)
         continue;
      unsigned count = 0;

      nir_foreach_instr(instr, block)
         order[count++] = instr;
      if (count < 3 || count > 8192)
         continue;
      sink_number(block, key);
      for (unsigned i = count; i-- > 0;) {
         nir_instr *instr = order[i];

         if (instr->type != nir_instr_type_alu &&
             !(instr->type == nir_instr_type_intrinsic &&
               ((move_inputs && nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_input) ||
                (move_ssbos && nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_ssbo &&
                 (nir_intrinsic_access(nir_instr_as_intrinsic(instr)) & ACCESS_CAN_REORDER)))))
            continue;
         nir_def *def = nir_instr_def(instr);
         nir_instr *first = NULL;
         bool used = false;

         if (!def)
            continue;
         nir_foreach_use_including_if(use, def) {
            used = true;
            if (nir_src_is_if(use))
               continue;
            nir_instr *user = nir_src_use_instr(use);

            if (user->block == block && user->type != nir_instr_type_phi &&
                (!first || key[user->index] < key[first->index]))
               first = user;
         }
         if (!used)
            continue;
         /* no use in this block: its end, before the jump */
         nir_instr *next = nir_instr_next(instr);

         if (first ? next == first
                   : !next || (next->type == nir_instr_type_jump && !nir_instr_next(next)))
            continue;
         struct sink_state st = { .key = key, .instr = instr };

         nir_foreach_src(instr, sink_count_dying, &st);
         if (st.unknown || st.dying > 1)
            continue;
         nir_instr_remove(instr);
         if (first)
            nir_instr_insert_before(first, instr);
         else
            nir_instr_insert(nir_after_block_before_jump(block), instr);
         nir_instr *prev = nir_instr_prev(instr), *after = nir_instr_next(instr);
         const uint32_t lo = prev ? key[prev->index] : 0;
         const uint32_t hi = after ? key[after->index] : lo + 2048;

         if (hi - lo < 2)
            sink_number(block, key);
         else
            key[instr->index] = lo + (hi - lo) / 2;
         progress = true;
      }
   }
   free(key);
   free(order);
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* the homes an attempt may use: few first (r32-r63), all of them last */
static thread_local unsigned g9p_max_homes = G9P_GRAPHICS_HOMES;

static int
recolor_graphics_homes(struct g9p_ctx *ctx, struct g9p_home_range *homed,
                       unsigned count, struct g9p_home_range candidate,
                       unsigned limit)
{
   struct g9p_home_range *plan = ralloc_array(ctx->c, struct g9p_home_range, count + 1);
   if (!plan)
      return -1;
   memcpy(plan, homed, count * sizeof(*plan));
   plan[count] = candidate;
   unsigned used = g9p_recolor_graphics_homes(plan, count + 1, limit);
   if (used) {
      for (unsigned i = 0; i <= count; i++)
         ctx->home[plan[i].key] = plan[i].home;
      for (unsigned i = 0; i < count; i++)
         homed[i].home = ctx->home[homed[i].key];
      ctx->num_homes = used;
   }
   ralloc_free(plan);
   return used ? ctx->home[candidate.key] : -1;
}

/*
 * Loads that are cheap to repeat (uniform buffers, push constants,
 * varyings, the fragment position): a copy right before each use in another
 * block, instead of one value live across branches (graphics shaders have
 * 32 registers; Hyprland's rounded-rectangle shader kept dozens of uniforms
 * live from its first block). @every_use: for a vertex shader that ran out
 * of registers, a copy before each use after the first, attributes too.
 */
static bool
rematerialize_loads(nir_shader *nir, bool every_use)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         nir_intrinsic_instr *intr;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_ubo &&
             intr->intrinsic != nir_intrinsic_load_push_constant &&
             intr->intrinsic != nir_intrinsic_load_interpolated_input &&
             intr->intrinsic != nir_intrinsic_load_frag_coord &&
             intr->intrinsic != nir_intrinsic_load_point_coord &&
             /* compute: the dispatch's words, read again where used (lower_task_barrier()) */
             intr->intrinsic != nir_intrinsic_load_workgroup_id &&
             intr->intrinsic != nir_intrinsic_load_num_workgroups &&
             intr->intrinsic != nir_intrinsic_get_ssbo_size &&
             !(intr->intrinsic == nir_intrinsic_load_input &&
               (nir->info.stage == MESA_SHADER_FRAGMENT || every_use)))
            continue;
         bool first = true;

         nir_foreach_use_safe(src, &intr->def) {
            nir_instr *user = nir_src_use_instr(src);
            nir_instr *copy;

            if (nir_src_is_if(src) || user->type == nir_instr_type_phi)
               continue;
            /*
             * A load used once, in its block, stays: copying it (in program order every use
             * is copied) gave a copy used once, and so on until memory ran out (dEQP
             * vector_subscript vertex shaders)
             */
            if (user->block == instr->block &&
                (!every_use || (first && !g9p_no_schedule) || list_is_singular(&intr->def.uses))) {
               first = false;
               continue;
            }
            copy = nir_instr_clone(nir, instr);
            nir_instr_insert_before(user, copy);
            nir_src_rewrite(src, &nir_instr_as_intrinsic(copy)->def);
            progress = true;
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/*
 * Under vertex/compute register pressure, rematerialize cheap 1-source + const
 * address ALU (e.g. base + 4, base + 8) into the blocks where they are used so
 * derived offsets do not stay live alongside their base across hundreds of
 * instructions. Only clones when the non-const source has another use (so we
 * do not keep a dead base alive) and the user is in a different block.
 */
static bool
rematerialize_const_alu(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->def.num_components != 1 || alu->def.bit_size != 32)
            continue;
         if (alu->op != nir_op_iadd && alu->op != nir_op_ishl &&
             alu->op != nir_op_ushr && alu->op != nir_op_iand &&
             alu->op != nir_op_ior)
            continue;
         bool c0 = nir_src_is_const(alu->src[0].src);
         bool c1 = nir_src_is_const(alu->src[1].src);
         if (c0 == c1)
            continue;
         nir_def *base = c0 ? alu->src[1].src.ssa : alu->src[0].src.ssa;
         if (list_is_singular(&base->uses))
            continue;

         nir_foreach_use_safe(src, &alu->def) {
            if (nir_src_is_if(src))
               continue;
            nir_instr *user = nir_src_use_instr(src);
            if (user->type == nir_instr_type_phi || user->block == instr->block)
               continue;
            nir_instr *copy = nir_instr_clone(nir, instr);
            nir_instr_insert_before(user, copy);
            nir_src_rewrite(src, &nir_instr_as_alu(copy)->def);
            progress = true;
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
is_cheap_uniform_tree(nir_def *def, unsigned depth)
{
   if (depth > 4)
      return false;
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const || instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_get_ssbo_size)
         return true;
      if (intr->intrinsic == nir_intrinsic_load_ubo && nir_src_is_const(intr->src[1]))
         return true;
      if (intr->intrinsic == nir_intrinsic_load_push_constant && nir_src_is_const(intr->src[0]))
         return true;
      return false;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32)
         return false;
      unsigned n = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < n; i++) {
         if (!is_cheap_uniform_tree(alu->src[i].src.ssa, depth + 1))
            return false;
      }
      return true;
   }
   return false;
}

static nir_def *
clone_uniform_tree(nir_shader *nir, nir_def *def, nir_instr *before)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const || instr->type == nir_instr_type_undef)
      return def;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_instr *copy = nir_instr_clone(nir, instr);
      nir_instr_insert_before(before, copy);
      return nir_instr_def(copy);
   }
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned n = nir_op_infos[alu->op].num_inputs;
   nir_def *new_srcs[4] = { 0 };
   for (unsigned i = 0; i < n; i++)
      new_srcs[i] = clone_uniform_tree(nir, alu->src[i].src.ssa, before);
   nir_instr *copy = nir_instr_clone(nir, instr);
   nir_alu_instr *calu = nir_instr_as_alu(copy);
   for (unsigned i = 0; i < n; i++)
      calu->src[i].src = nir_src_for_ssa(new_srcs[i]);
   nir_instr_insert_before(before, copy);
   return &calu->def;
}

/*
 * Under register pressure, rematerialize small ALU trees rooted strictly in
 * constants, UBOs, push constants, and get_ssbo_size (e.g. WebGPU/Tint bounds
 * checks `(arrayLength(&buf) >> shift) - 1`) before each cross-block use.
 */
static bool
rematerialize_uniform_exprs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return false;

   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!is_cheap_uniform_tree(&alu->def, 0))
            continue;
         nir_foreach_use_safe(src, &alu->def) {
            if (nir_src_is_if(src))
               continue;
            nir_instr *user = nir_src_use_instr(src);
            if (user->type == nir_instr_type_phi || user->block == instr->block)
               continue;
            nir_def *repl = clone_uniform_tree(nir, &alu->def, user);
            nir_src_rewrite(src, repl);
            progress = true;
         }
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}


static nir_loop *
sink_innermost_loop(nir_cf_node *node)
{
   for (node = node->parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_back_edge(loop))
            return loop;
      }
   }
   return NULL;
}

static bool
sink_loop_contains(nir_loop *loop, nir_block *block)
{
   nir_block *before = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *after = nir_cf_node_as_block(nir_cf_node_next(&loop->cf_node));
   return block->index > before->index && block->index < after->index;
}

/*
 * The block where @use reads its value: a phi source is read at the end of its
 * predecessor, not in the phi's block (nir_src_get_block() gives the latter; a def
 * moved there would follow the phi that reads it)
 */
static nir_block *
sink_use_block(nir_src *use)
{
   if (!nir_src_is_if(use) && nir_src_use_instr(use)->type == nir_instr_type_phi)
      return container_of(use, nir_phi_src, src)->pred;
   return nir_src_get_block(use);
}

static nir_block *
sink_preferred_block(nir_def *def, bool allow_into_loop)
{
   nir_block *def_block = nir_def_block(def);
   nir_block *lca = NULL;

   nir_foreach_use_including_if(use, def)
      lca = nir_dominance_lca(lca, sink_use_block(use));
   if (!lca || lca == def_block || !nir_block_dominates(def_block, lca))
      return NULL;

   nir_loop *def_loop = sink_innermost_loop(&def_block->cf_node);
   for (nir_block *cur = lca; cur && cur != def_block->imm_dom; cur = cur->imm_dom) {
      if (def_loop && !sink_loop_contains(def_loop, lca)) {
         lca = cur;
         continue;
      }
      if (!allow_into_loop) {
         nir_cf_node *next = nir_cf_node_next(&cur->cf_node);
         if (next && next->type == nir_cf_node_loop) {
            nir_loop *fl = nir_cf_node_as_loop(next);
            if (nir_loop_has_back_edge(fl) && sink_loop_contains(fl, lca)) {
               lca = cur;
               continue;
            }
         }
      }
      if (cur == def_block)
         break;
   }
   return lca == def_block ? NULL : lca;
}

static bool
is_sink_cheap_alu(nir_instr *instr)
{
   if (!nir_instr_def(instr))
      return false;
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type != nir_instr_type_alu)
      return false;
   switch (nir_instr_as_alu(instr)->op) {
   case nir_op_fdiv:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_fsqrt:
   case nir_op_flog2:
   case nir_op_fexp2:
   case nir_op_fsin:
   case nir_op_fcos:
   case nir_op_fpow:
   case nir_op_idiv:
   case nir_op_udiv:
   case nir_op_imod:
   case nir_op_umod:
   case nir_op_irem:
      return false;
   default:
      return true;
   }
}

static bool
is_sink_pure_instr(nir_instr *instr)
{
   if (!nir_instr_def(instr))
      return false;
   if (instr->type == nir_instr_type_alu ||
       instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_get_ssbo_size:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_load_vulkan_descriptor:
         return true;
      case nir_intrinsic_load_ssbo:
         return nir_intrinsic_can_reorder(intr);
      default:
         return false;
      }
   }
   return false;
}

static bool
is_sink_zero_reg(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const ||
       instr->type == nir_instr_type_undef)
      return true;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
      return op == nir_intrinsic_vulkan_resource_index ||
             op == nir_intrinsic_load_vulkan_descriptor;
   }
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov || alu->op == nir_op_vec2) {
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
            if (!is_sink_zero_reg(alu->src[i].src.ssa))
               return false;
         return true;
      }
   }
   return false;
}

struct sink_tree_state {
   nir_instr *tree[32];
   unsigned ntree;
   nir_block *target;
   nir_loop *def_loop;
   bool alu_only;
   bool added;
};

static bool
in_sink_tree(const struct sink_tree_state *st, nir_instr *instr)
{
   for (unsigned i = 0; i < st->ntree; i++)
      if (st->tree[i] == instr)
         return true;
   return false;
}

static bool
collect_tree_src(nir_src *src, void *data)
{
   struct sink_tree_state *st = data;
   nir_instr *p = nir_def_instr(src->ssa);

   if (in_sink_tree(st, p) || st->ntree >= ARRAY_SIZE(st->tree) ||
       !(st->alu_only ? is_sink_cheap_alu(p) : is_sink_pure_instr(p)))
      return true;
   if (!nir_block_dominates(p->block, st->target) ||
       sink_innermost_loop(&p->block->cf_node) != st->def_loop)
      return true;
   nir_foreach_use_including_if(u, src->ssa) {
      if (nir_src_is_if(u) || !in_sink_tree(st, nir_src_use_instr(u)))
         return true;
   }
   st->tree[st->ntree++] = p;
   st->added = true;
   return true;
}

struct sink_ext_state {
   const struct sink_tree_state *st;
   nir_def *ext[64];
   unsigned next;
   bool overflow;
};

static bool
collect_ext_src(nir_src *src, void *data)
{
   struct sink_ext_state *es = data;
   nir_def *d = src->ssa;

   if (in_sink_tree(es->st, nir_def_instr(d)) || is_sink_zero_reg(d))
      return true;
   for (unsigned i = 0; i < es->next; i++)
      if (es->ext[i] == d)
         return true;
   if (es->next >= ARRAY_SIZE(es->ext)) {
      es->overflow = true;
      return false;
   }
   es->ext[es->next++] = d;
   return true;
}

/*
 * Sink closed pure expression trees (multi-source ALU + reorderable readonly
 * SSBO/UBO loads) across control flow to the LCA of their uses whenever all
 * external inputs are already live at or after the target block (strictly
 * reducing live registers by 1 across the intervening blocks).
 */
/*
 * Reassociate same-block 32-bit exact associative+commutative integer trees
 * (ior, iand, ixor, iadd) in ascending leaf definition order so chains such as
 * Tint's countTrailingZeros (b16 | (b8 | (b4 | (b2 | b1)))) accumulate eagerly
 * in 1 register instead of keeping every partial result live until the end.
 */
static bool
is_reassoc_int_op(nir_op op)
{
   return op == nir_op_ior || op == nir_op_iand ||
          op == nir_op_ixor || op == nir_op_iadd;
}

static bool
collect_int_chain(nir_block *block, nir_op op, nir_scalar s,
                  nir_scalar *leaves, unsigned *nleaves, unsigned max_leaves)
{
   if (nir_scalar_is_alu(s) && !nir_scalar_is_const(s)) {
      nir_alu_instr *a = nir_def_as_alu(s.def);

      if (a->op == op && a->instr.block == block &&
          a->def.num_components == 1 && a->def.bit_size == 32 &&
          list_is_singular(&a->def.uses) &&
          !nir_src_is_if(list_first_entry(&a->def.uses, nir_src, use_link))) {
         nir_scalar s0 = nir_get_scalar(a->src[0].src.ssa, a->src[0].swizzle[0]);
         nir_scalar s1 = nir_get_scalar(a->src[1].src.ssa, a->src[1].swizzle[0]);

         return collect_int_chain(block, op, s0, leaves, nleaves, max_leaves) &&
                collect_int_chain(block, op, s1, leaves, nleaves, max_leaves);
      }
   }
   if (*nleaves >= max_leaves)
      return false;
   leaves[(*nleaves)++] = s;
   return true;
}

static nir_cursor
cursor_after_skip_phis(nir_instr *after)
{
   while (nir_instr_next(after) && nir_instr_next(after)->type == nir_instr_type_phi)
      after = nir_instr_next(after);
   return nir_after_instr(after);
}

static bool
reassociate_int_chains(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   if (!impl)
      return false;
   nir_index_instrs(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block)
         instr->pass_flags = 0;

      nir_foreach_instr_safe(instr, block) {
         if (instr->pass_flags || instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *root = nir_instr_as_alu(instr);

         if (!is_reassoc_int_op(root->op) ||
             root->def.num_components != 1 || root->def.bit_size != 32)
            continue;
         /* Only process the topmost node of a same-op tree in this block. */
         if (list_is_singular(&root->def.uses)) {
            nir_src *u = list_first_entry(&root->def.uses, nir_src, use_link);
            nir_instr *ui = nir_src_is_if(u) ? NULL : nir_src_use_instr(u);

            if (ui) {

            if (ui->block == block && ui->type == nir_instr_type_alu) {
               nir_alu_instr *ua = nir_instr_as_alu(ui);

               if (ua->op == root->op && ua->def.num_components == 1 && ua->def.bit_size == 32)
                  continue;
            }
            }
         }

         nir_scalar leaves[32];
         unsigned nleaves = 0;
         nir_scalar s0 = nir_get_scalar(root->src[0].src.ssa, root->src[0].swizzle[0]);
         nir_scalar s1 = nir_get_scalar(root->src[1].src.ssa, root->src[1].swizzle[0]);

         if (!collect_int_chain(block, root->op, s0, leaves, &nleaves, 32) ||
             !collect_int_chain(block, root->op, s1, leaves, &nleaves, 32) ||
             nleaves < 3)
            continue;

         int pos[32];
         unsigned in_block = 0;
         nir_instr *first_in_block = NULL;

         for (unsigned i = 0; i < nleaves; i++) {
            if (nir_scalar_is_const(leaves[i])) {
               pos[i] = INT_MAX;
            } else if (nir_def_instr(leaves[i].def)->block != block) {
               pos[i] = -1;
            } else {
               pos[i] = (int)nir_def_instr(leaves[i].def)->index;
               in_block++;
            }
         }
         if (in_block < 2)
            continue;

         /* Stable insertion sort by definition position ascending. */
         for (unsigned i = 1; i < nleaves; i++) {
            nir_scalar ls = leaves[i];
            int lp = pos[i];
            unsigned j = i;

            while (j > 0 && pos[j - 1] > lp) {
               leaves[j] = leaves[j - 1];
               pos[j] = pos[j - 1];
               j--;
            }
            leaves[j] = ls;
            pos[j] = lp;
         }
         int first_in_block_pos = -1;
         for (unsigned i = 0; i < nleaves; i++) {
            if (pos[i] >= 0 && pos[i] < INT_MAX) {
               first_in_block = nir_def_instr(leaves[i].def);
               first_in_block_pos = pos[i];
               break;
            }
         }
         if (!first_in_block)
            continue;

         nir_builder b = nir_builder_create(impl);
         nir_instr *anchor = (pos[0] >= 0 && pos[0] < INT_MAX) ? nir_def_instr(leaves[0].def) : NULL;
         int anchor_pos = (pos[0] >= 0 && pos[0] < INT_MAX) ? pos[0] : -1;
         nir_scalar acc_s = leaves[0];

         for (unsigned i = 1; i < nleaves; i++) {
            if (pos[i] >= 0 && pos[i] < INT_MAX && pos[i] > anchor_pos) {
               anchor = nir_def_instr(leaves[i].def);
               anchor_pos = pos[i];
            } else if (!anchor) {
               anchor = first_in_block;
               anchor_pos = first_in_block_pos;
            }
            /*
             * After a phi leaf: past every phi of the block. Raise anchor_pos to the
             * last of them so that a later phi leaf never moves the anchor back to
             * before the ops already inserted there (res2 ahead of res1)
             */
            if (anchor->type == nir_instr_type_phi) {
               nir_instr *last_phi = anchor;
               while (nir_instr_next(last_phi) &&
                      nir_instr_next(last_phi)->type == nir_instr_type_phi)
                  last_phi = nir_instr_next(last_phi);
               anchor_pos = MAX2(anchor_pos, (int)last_phi->index);
            }
            b.cursor = cursor_after_skip_phis(anchor);
            nir_def *a0 = nir_scalar_is_const(acc_s)
               ? nir_imm_int(&b, nir_scalar_as_uint(acc_s))
               : ((acc_s.def->num_components == 1) ? acc_s.def : nir_channel(&b, acc_s.def, acc_s.comp));
            nir_def *a1 = nir_scalar_is_const(leaves[i])
               ? nir_imm_int(&b, nir_scalar_as_uint(leaves[i]))
               : ((leaves[i].def->num_components == 1) ? leaves[i].def : nir_channel(&b, leaves[i].def, leaves[i].comp));
            nir_def *res = nir_build_alu2(&b, root->op, a0, a1);

            nir_def_instr(res)->pass_flags = 1;
            if (a0 != acc_s.def)
               nir_def_instr(a0)->pass_flags = 1;
            if (a1 != leaves[i].def)
               nir_def_instr(a1)->pass_flags = 1;
            anchor = nir_def_instr(res);
            acc_s = nir_get_scalar(res, 0);
         }
         nir_def_replace(&root->def, acc_s.def);
         /*
          * The new ops have index 0: number the block again, or a later chain here
          * reading this one's result would sort it first and insert before it
          */
         unsigned idx = 0;
         nir_foreach_instr(it, block)
            it->index = idx++;
         progress = true;
      }
   }
   if (progress) {
      nir_progress(true, impl, nir_metadata_control_flow);
      nir_opt_dce(nir);
   }
   return progress;
}

static bool
sink_pure_trees(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool any_progress = false;

   if (!impl)
      return false;

   for (unsigned iter = 0; iter < 6; iter++) {
      bool progress = false;
      nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_dominance |
                                 nir_metadata_dominance_lca);
      nir_index_instrs(impl);

      bool moved_any;
      do {
         moved_any = false;
         nir_foreach_block_reverse(block, impl) {
            nir_foreach_instr_reverse_safe(instr, block) {
               if (!is_sink_pure_instr(instr))
                  continue;
               nir_def *def = nir_instr_def(instr);
               if (is_sink_zero_reg(def))
                  continue;
               bool into_loop = false;
               nir_block *target = sink_preferred_block(def, false);
               if (!target && is_sink_cheap_alu(instr)) {
                  target = sink_preferred_block(def, true);
                  into_loop = target != NULL;
               }
               if (!target)
                  continue;

               struct sink_tree_state st = {
                  .tree = { instr },
                  .ntree = 1,
                  .target = target,
                  .def_loop = sink_innermost_loop(&block->cf_node),
                  .alu_only = into_loop,
               };
               do {
                  st.added = false;
                  for (unsigned i = 0; i < st.ntree; i++)
                     nir_foreach_src(st.tree[i], collect_tree_src, &st);
               } while (st.added);

               if (into_loop) {
                  unsigned nalu = 0;
                  for (unsigned i = 0; i < st.ntree; i++)
                     if (st.tree[i]->type == nir_instr_type_alu)
                        nalu++;
                  if (nalu > 4)
                     continue;
               }

               struct sink_ext_state es = { .st = &st };
               for (unsigned i = 0; i < st.ntree && !es.overflow; i++)
                  nir_foreach_src(st.tree[i], collect_ext_src, &es);
               if (es.overflow)
                  continue;

               nir_loop *target_loop = sink_innermost_loop(&target->cf_node);
               unsigned new_live = 0;
               for (unsigned i = 0; i < es.next; i++) {
                  bool already_live = false;
                  nir_block *ext_block = nir_def_block(es.ext[i]);
                  nir_foreach_use_including_if(u, es.ext[i]) {
                     if (!nir_src_is_if(u) && in_sink_tree(&st, nir_src_use_instr(u)))
                        continue;
                     nir_block *ub = sink_use_block(u);
                     if (ub->index >= target->index) {
                        already_live = true;
                        break;
                     }
                     for (nir_loop *lp = target_loop; lp;
                          lp = sink_innermost_loop(&lp->cf_node)) {
                        if (!sink_loop_contains(lp, ext_block) &&
                            sink_loop_contains(lp, ub)) {
                           already_live = true;
                           break;
                        }
                     }
                     if (already_live)
                        break;
                  }
                  if (!already_live)
                     new_live++;
               }
               if (new_live > 0)
                  continue;

               /* Sort tree in ascending (block->index, instr->index) order */
               for (unsigned i = 1; i < st.ntree; i++) {
                  nir_instr *key_i = st.tree[i];
                  unsigned j = i;
                  while (j > 0 &&
                         (st.tree[j - 1]->block->index > key_i->block->index ||
                          (st.tree[j - 1]->block->index == key_i->block->index &&
                           st.tree[j - 1]->index > key_i->index))) {
                     st.tree[j] = st.tree[j - 1];
                     j--;
                  }
                  st.tree[j] = key_i;
               }

               nir_cursor cur = nir_after_phis(target);
               for (unsigned i = 0; i < st.ntree; i++) {
                  nir_instr_remove(st.tree[i]);
                  nir_instr_insert(cur, st.tree[i]);
                  cur = nir_after_instr(st.tree[i]);
               }
               progress = any_progress = true;
               if (st.ntree > 1) {
                  moved_any = true;
                  break;
               }
            }
            if (moved_any)
               break;
         }
         if (moved_any)
            nir_index_instrs(impl);
      } while (moved_any);

      if (!progress)
         break;
   }

   return nir_progress(any_progress, impl, nir_metadata_control_flow);
}

/* A dword of a fragment shader's buffer at a constant offset (the common store) */
static nir_def *
ubo_dword(nir_builder *b, nir_intrinsic_instr *intr, unsigned at)
{
   return nir_load_ubo(b, 1, 32, intr->src[0].ssa, nir_imm_int(b, at), .align_mul = 4,
                       .align_offset = 0, .range_base = nir_intrinsic_range_base(intr),
                       .range = nir_intrinsic_range(intr));
}

/*
 * Entries @lo .. @lo + @size - 1 of @count, at @first + @step x entry,
 * chosen by the bits of @j below @size: a binary tree built depth first, so
 * a few partial results are live at once. Entries past @count read entry 0.
 */
static nir_def *
ubo_select_tree(nir_builder *b, nir_intrinsic_instr *intr, nir_def *j, unsigned lo,
                unsigned size, unsigned count, unsigned first, unsigned step)
{
   if (size == 1)
      return ubo_dword(b, intr, first + step * (lo < count ? lo : 0));

   nir_def *low = ubo_select_tree(b, intr, j, lo, size / 2, count, first, step);
   nir_def *high = ubo_select_tree(b, intr, j, lo + size / 2, size / 2, count, first, step);

   return nir_bcsel(b, nir_ine_imm(b, nir_iand_imm(b, j, size / 2), 0), high, low);
}

/*
 * A fragment shader reads its buffers from the common store, as uniform
 * operands with a fixed index: a load at a computed offset becomes a
 * selection among the dwords it can reach, those its alignment allows
 * (one component of a vec4 array: every fourth), by the bits of its entry
 * number. An offset past them reads the same component of the buffer's
 * first vec4, as robust access gives the vector loads of other stages.
 */
static bool
lower_dynamic_ubo_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo || nir_src_is_const(intr->src[1]) ||
       intr->def.num_components != 1 || intr->def.bit_size != 32)
      return false;
   /*
    * Past a few dwords: a memory load through the binding's address (emit_mem()). A
    * ladder over all of a 5 KB buffer made a WebGPU game's fragment shader 35000
    * instructions with 500 loads live, which no attempt fit (and missed what lay past
    * G9P_FS_BUF_DWORDS).
    */
   if (nir_intrinsic_range(intr) / 4 > 16)
      return false;

   const unsigned end = nir_intrinsic_range_base(intr) +
                        4 * MIN2(nir_intrinsic_range(intr) / 4, G9P_FS_BUF_DWORDS);
   const unsigned step = MAX2(nir_intrinsic_align_mul(intr), 4);
   const unsigned phase = nir_intrinsic_align_offset(intr) % step;
   /* the first reachable dword at or after the range's start */
   const unsigned first = phase + ALIGN_POT(MAX2(nir_intrinsic_range_base(intr), phase) - phase, step);
   const unsigned count = end > first ? DIV_ROUND_UP(end - first, step) : 1;

   b->cursor = nir_before_instr(&intr->instr);
   /* the entry: an offset below the first wraps past count */
   nir_def *j = nir_udiv_imm(b, nir_iadd_imm(b, intr->src[1].ssa, -(int)first), step);
   nir_def *value = ubo_select_tree(b, intr, j, 0, util_next_power_of_two(count), count, first, step);

   /* past them: the same component of the first vec4, whatever the alignment says */
   nir_def *oob = ubo_dword(b, intr, nir_intrinsic_range_base(intr));

   for (unsigned c = 1; c < 4; c++)
      oob = nir_bcsel(b, nir_ieq_imm(b, nir_iand_imm(b, intr->src[1].ssa, 12), 4 * c),
                      ubo_dword(b, intr, nir_intrinsic_range_base(intr) + 4 * c), oob);
   value = nir_bcsel(b, nir_ult_imm(b, j, count), value, oob);
   nir_def_replace(&intr->def, value);
   return true;
}

/* A cube direction's major axis and signs */
struct cube_axes {
   nir_def *is_z, *is_y, *px, *py, *pz;
};

/*
 * GL's face coordinates sc, tc and major axis ma of (x, y, z) on the face @a
 * chose; linear, so also of the direction's derivatives
 */
static void
cube_select(nir_builder *b, const struct cube_axes *a, nir_def *x, nir_def *y, nir_def *z,
            nir_def **sc, nir_def **tc, nir_def **ma)
{
   nir_def *sx = nir_bcsel(b, a->px, x, nir_fneg(b, x));
   nir_def *sy = nir_bcsel(b, a->py, y, nir_fneg(b, y));
   nir_def *sz = nir_bcsel(b, a->pz, z, nir_fneg(b, z));

   *sc = nir_bcsel(b, a->is_z, nir_bcsel(b, a->pz, x, nir_fneg(b, x)),
                   nir_bcsel(b, a->is_y, x, nir_bcsel(b, a->px, nir_fneg(b, z), z)));
   *tc = nir_bcsel(b, a->is_z, nir_fneg(b, y),
                   nir_bcsel(b, a->is_y, nir_bcsel(b, a->py, z, nir_fneg(b, z)), nir_fneg(b, y)));
   *ma = nir_bcsel(b, a->is_z, sz, nir_bcsel(b, a->is_y, sy, sx));
}

/*
 * Seamful cube sampling for samplers with
 * VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT: this hardware filters across
 * faces with no mode to turn that off, so such a draw samples a 2D array per
 * face instead (GL's cube map equations; the draw's texture state says 2D array).
 */
static bool
lower_cube_seamful(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || tex->is_array || tex->is_shadow || ci < 0)
      return false;
   b->cursor = nir_before_instr(&tex->instr);

   nir_def *c = tex->src[ci].src.ssa;
   nir_def *x = nir_channel(b, c, 0), *y = nir_channel(b, c, 1), *z = nir_channel(b, c, 2);
   nir_def *ax = nir_fabs(b, x), *ay = nir_fabs(b, y), *az = nir_fabs(b, z);
   struct cube_axes a = {
      .is_z = nir_fge(b, az, nir_fmax(b, ax, ay)),
      .is_y = nir_fge(b, ay, ax),
      .px = nir_fge_imm(b, x, 0),
      .py = nir_fge_imm(b, y, 0),
      .pz = nir_fge_imm(b, z, 0),
   };
   nir_def *sc, *tc, *ma;
   nir_def *face = nir_bcsel(b, a.is_z, nir_bcsel(b, a.pz, nir_imm_float(b, 4), nir_imm_float(b, 5)),
                             nir_bcsel(b, a.is_y, nir_bcsel(b, a.py, nir_imm_float(b, 2), nir_imm_float(b, 3)),
                                       nir_bcsel(b, a.px, nir_imm_float(b, 0), nir_imm_float(b, 1))));

   cube_select(b, &a, x, y, z, &sc, &tc, &ma);

   nir_def *rcp = nir_frcp(b, ma), *half_rcp = nir_fmul_imm(b, rcp, 0.5);

   /*
    * An implicit level as exact gradients of the face coordinates, from the
    * direction's derivatives with this pixel's face: past a face's edge a helper
    * pixel's face coordinates jump (dEQP mipmap.cube).
    */
   if ((b->shader->info.stage == MESA_SHADER_FRAGMENT &&
        (tex->op == nir_texop_tex || tex->op == nir_texop_txb)) ||
       tex->op == nir_texop_txd) {
      nir_def *grad[2];
      /* textureGrad(): the direction's derivatives are given */
      const int gi[2] = { nir_tex_instr_src_index(tex, nir_tex_src_ddx),
                          nir_tex_instr_src_index(tex, nir_tex_src_ddy) };
      nir_def *given[2] = { gi[0] >= 0 ? tex->src[gi[0]].src.ssa : NULL,
                            gi[1] >= 0 ? tex->src[gi[1]].src.ssa : NULL };
      const int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
      /* a bias of b scales the gradients by 2^b */
      nir_def *scale = bi >= 0 ? nir_fpow(b, nir_imm_float(b, 2.0), tex->src[bi].src.ssa) : NULL;

      for (unsigned d = 0; d < 2; d++) {
         nir_def *dsc, *dtc, *dma;
         nir_def *dx = given[d] ? nir_channel(b, given[d], 0) : d ? nir_ddy(b, x) : nir_ddx(b, x);
         nir_def *dy = given[d] ? nir_channel(b, given[d], 1) : d ? nir_ddy(b, y) : nir_ddx(b, y);
         nir_def *dz = given[d] ? nir_channel(b, given[d], 2) : d ? nir_ddy(b, z) : nir_ddx(b, z);

         cube_select(b, &a, dx, dy, dz, &dsc, &dtc, &dma);

         /* d(sc / ma) = (dsc - (sc / ma) dma) / ma, halved for the face's 0..1 */
         nir_def *s_ = nir_fmul(b, nir_fsub(b, dsc, nir_fmul(b, nir_fmul(b, sc, rcp), dma)), half_rcp);
         nir_def *t_ = nir_fmul(b, nir_fsub(b, dtc, nir_fmul(b, nir_fmul(b, tc, rcp), dma)), half_rcp);

         if (scale) {
            s_ = nir_fmul(b, s_, scale);
            t_ = nir_fmul(b, t_, scale);
         }
         grad[d] = nir_vec2(b, s_, t_);
      }
      if (bi >= 0)
         nir_tex_instr_remove_src(tex, bi);
      for (unsigned d = 0; d < 2; d++) {
         const int at = nir_tex_instr_src_index(tex, d ? nir_tex_src_ddy : nir_tex_src_ddx);

         if (at >= 0)
            nir_tex_instr_remove_src(tex, at);
      }
      nir_tex_instr_add_src(tex, nir_tex_src_ddx, grad[0]);
      nir_tex_instr_add_src(tex, nir_tex_src_ddy, grad[1]);
      tex->op = nir_texop_txd;
      tex->backend_flags = G9P_TEX_NATIVE_GRADIENTS;
   }

   nir_src_rewrite(&tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src,
                   nir_vec3(b, nir_fadd_imm(b, nir_fmul(b, sc, half_rcp), 0.5),
                            nir_fadd_imm(b, nir_fmul(b, tc, half_rcp), 0.5), face));
   /*
    * GL's switch to magnification at a level of 0.5 when magnification is linear
    * and minification a nearest mipmap (the hardware's is at 0)
    */
   if (*(const bool *)data && tex->op == nir_texop_txl) {
      const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *lod = tex->src[li].src.ssa;

      nir_src_rewrite(&tex->src[li].src,
                      nir_bcsel(b, nir_fge_imm(b, nir_fneg(b, lod), -0.5), nir_imm_float(b, 0), lod));
   }
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->coord_components = 3;
   return true;
}

bool
g9p_lower_cubes_seamful(nir_shader *nir, bool mag_at_half)
{
   bool progress = false;

   NIR_PASS(progress, nir, nir_shader_tex_pass, lower_cube_seamful, nir_metadata_control_flow,
            &mag_at_half);
   return progress;
}

/* Optimization, out of SSA, then code for @ctx->stage */
/*
 * texelFetch as a sample of the texel's centre at its level (in float
 * coordinates; the layer of an array stays a layer index)
 */
/*
 * A9: a 1D image is a 2D one of height 1 (pvr_arch_g5p_tex.c: a 1D view is a
 * 2D view, a 1D array view a 2D array view), so a 1D load or store takes
 * y = 0, and a 1D array's layer moves from y to z.
 */
static bool
lower_image_1d(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   switch (in->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;
   default:
      return false;
   }
   if (nir_intrinsic_image_dim(in) != GLSL_SAMPLER_DIM_1D)
      return false;
   b->cursor = nir_before_instr(&in->instr);
   nir_def *c = in->src[1].ssa;
   nir_def *zero = nir_imm_intN_t(b, 0, c->bit_size);
   nir_def *comps[4] = { nir_channel(b, c, 0), zero, zero, zero };

   if (nir_intrinsic_image_array(in))
      comps[2] = nir_channel(b, c, 1);
   nir_src_rewrite(&in->src[1], nir_vec(b, comps, c->num_components));
   nir_intrinsic_set_image_dim(in, GLSL_SAMPLER_DIM_2D);
   return true;
}

static nir_def *half_to_f32(nir_builder *b, nir_def *h);

/*
 * A9 compute: a storage image load of a format with 16-bit float channels reads through the narrow sample
 * class, which returns the four channels as f16 in two dwords (g5p_image_access(), packed): load those two
 * dwords, then unpack each half (missing channels 0, 0, 0, 1 as a load gives).
 */
static bool
lower_image_packed_load(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   if (in->intrinsic != nir_intrinsic_image_deref_load)
      return false;
   nir_variable *v = nir_deref_instr_get_variable(nir_src_as_deref(in->src[0]));
   if (!v)
      return false;
   unsigned comps;
   int integer = 0; /* 1: unsigned lanes, -1: signed lanes (the integer formats' packed load) */
   switch (v->data.image.format) {
   case PIPE_FORMAT_R16G16B16A16_FLOAT: comps = 4; break;
   case PIPE_FORMAT_R16G16_FLOAT: comps = 2; break;
   case PIPE_FORMAT_R16_FLOAT: comps = 1; break;
   case PIPE_FORMAT_R16G16B16A16_UINT: case PIPE_FORMAT_R8G8B8A8_UINT: comps = 4; integer = 1; break;
   case PIPE_FORMAT_R16G16_UINT: case PIPE_FORMAT_R8G8_UINT: comps = 2; integer = 1; break;
   case PIPE_FORMAT_R16_UINT: case PIPE_FORMAT_R8_UINT: comps = 1; integer = 1; break;
   case PIPE_FORMAT_R16G16B16A16_SINT: case PIPE_FORMAT_R8G8B8A8_SINT: comps = 4; integer = -1; break;
   case PIPE_FORMAT_R16G16_SINT: case PIPE_FORMAT_R8G8_SINT: comps = 2; integer = -1; break;
   case PIPE_FORMAT_R16_SINT: case PIPE_FORMAT_R8_SINT: comps = 1; integer = -1; break;
   default: return false;
   }
   if (integer && getenv("G5P_NO_INT_PACK"))
      return false;
   if (in->def.bit_size != 32 || in->def.num_components == 2 && (in->instr.pass_flags & 1))
      return false;
   b->cursor = nir_after_instr(&in->instr);
   const unsigned n = in->def.num_components;
   in->def.num_components = 2;
   in->num_components = 2;
   in->instr.pass_flags |= 1; /* lowered: two raw dwords */
   nir_intrinsic_set_dest_type(in, nir_type_uint32);
   nir_def *lane[4] = {
      nir_iand_imm(b, nir_channel(b, &in->def, 0), 0xffff), nir_ushr_imm(b, nir_channel(b, &in->def, 0), 16),
      nir_iand_imm(b, nir_channel(b, &in->def, 1), 0xffff), nir_ushr_imm(b, nir_channel(b, &in->def, 1), 16),
   };
   nir_def *rgba[4];
   for (unsigned i = 0; i < 4; i++) {
      if (!integer)
         rgba[i] = i < comps ? half_to_f32(b, lane[i]) : nir_imm_float(b, i == 3 ? 1.0f : 0.0f);
      else if (i >= comps)
         rgba[i] = nir_imm_int(b, i == 3 ? 1 : 0);
      else
         rgba[i] = integer < 0 ? nir_ishr_imm(b, nir_ishl_imm(b, lane[i], 16), 16) : lane[i];
   }
   nir_def *res = nir_vec(b, rgba, n);
   nir_def_rewrite_uses_after(&in->def, res);
   return true;
}

/*
 * Framebuffer fetch through input attachments (VK_KHR_dynamic_rendering_local_read,
 * Zink's fbfetch): a subpass load of input attachment i reads colour attachment
 * i from the tile, as blending does (lower_fb_fetch_instr()); @data: the outputs'
 * bases by colour attachment
 */
static bool
lower_subpass_load(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const int *base = data;

   if (intr->intrinsic != nir_intrinsic_image_deref_input_attachment_load ||
       nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_SUBPASS)
      return false;
   /* the input attachment index; the identity map to colour attachments */
   const unsigned i = nir_intrinsic_base(intr);

   b->cursor = nir_before_instr(&intr->instr);
   if (i >= G9P_MAX_TARGETS || base[i] < 0) {
      nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
      return true;
   }
   nir_def *v = nir_load_output(b, 4, 32, nir_imm_int(b, 0), .base = base[i], .component = 0,
                                .dest_type = nir_intrinsic_dest_type(intr),
                                .io_semantics.location = FRAG_RESULT_DATA0 + i,
                                .io_semantics.num_slots = 1);

   nir_def_replace(&intr->def, nir_trim_vector(b, v, intr->def.num_components));
   b->shader->info.fs.uses_fbfetch_output = true;
   return true;
}

/*
 * textureGather (tg4) of 2D textures and arrays: the four texels of the
 * bilinear footprint, each sampled at its centre at level 0, in the order
 * (i0, j1), (i1, j1), (i1, j0), (i0, j0). The sampler's wrap applies to
 * texels outside the level, a linear filter at a texel's centre reads that
 * texel alone, and a shadow sampler compares each one.
 */
static bool
lower_tg4(nir_builder *b, nir_tex_instr *tex, void *data)
{
   static const int corner[4][2] = { { 0, 1 }, { 1, 1 }, { 1, 0 }, { 0, 0 } };
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);

   if (tex->op != nir_texop_tg4 || tex->sampler_dim != GLSL_SAMPLER_DIM_2D || ci < 0)
      return false;
   b->cursor = nir_before_instr(&tex->instr);

   nir_def *coord = tex->src[ci].src.ssa;
   nir_def *size = nir_i2f32(b, nir_get_texture_size(b, tex));
   nir_def *x = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, coord, 0), nir_channel(b, size, 0)), -0.5);
   nir_def *y = nir_fadd_imm(b, nir_fmul(b, nir_channel(b, coord, 1), nir_channel(b, size, 1)), -0.5);
   nir_def *i0 = nir_ffloor(b, x), *j0 = nir_ffloor(b, y);
   nir_def *texel[4];

   if (oi >= 0) {
      nir_def *off = nir_i2f32(b, tex->src[oi].src.ssa);

      i0 = nir_fadd(b, i0, nir_channel(b, off, 0));
      j0 = nir_fadd(b, j0, nir_channel(b, off, 1));
   }
   for (unsigned k = 0; k < 4; k++) {
      int di = corner[k][0], dj = corner[k][1];
      unsigned n = 0;

      if (nir_tex_instr_has_explicit_tg4_offsets(tex)) {
         /* textureGatherOffsets: each texel's own footprint, its (i0, j0) */
         di = tex->tg4_offsets[k][0];
         dj = tex->tg4_offsets[k][1];
      }

      nir_def *cx = nir_fdiv(b, nir_fadd_imm(b, i0, di + 0.5), nir_channel(b, size, 0));
      nir_def *cy = nir_fdiv(b, nir_fadd_imm(b, j0, dj + 0.5), nir_channel(b, size, 1));
      nir_def *comps[3] = { cx, cy, tex->is_array ? nir_channel(b, coord, 2) : NULL };
      nir_tex_instr *s = nir_tex_instr_create(b->shader, tex->num_srcs + 1);

      for (unsigned i = 0; i < tex->num_srcs; i++) {
         if (tex->src[i].src_type == nir_tex_src_coord || tex->src[i].src_type == nir_tex_src_offset)
            continue;
         s->src[n].src_type = tex->src[i].src_type;
         s->src[n++].src = nir_src_for_ssa(tex->src[i].src.ssa);
      }
      s->src[n].src_type = nir_tex_src_coord;
      s->src[n++].src = nir_src_for_ssa(nir_vec(b, comps, tex->is_array ? 3 : 2));
      s->src[n].src_type = nir_tex_src_lod;
      s->src[n++].src = nir_src_for_ssa(nir_imm_float(b, 0.0f));
      s->num_srcs = n;
      s->op = nir_texop_txl;
      s->sampler_dim = tex->sampler_dim;
      s->is_array = tex->is_array;
      s->is_shadow = tex->is_shadow;
      s->coord_components = tex->is_array ? 3 : 2;
      s->dest_type = tex->dest_type;
      s->texture_index = tex->texture_index;
      s->sampler_index = tex->sampler_index;
      nir_def_init(&s->instr, &s->def, 4, tex->def.bit_size);
      nir_builder_instr_insert(b, &s->instr);
      texel[k] = nir_channel(b, &s->def, tex->is_shadow ? 0 : tex->component);
   }
   nir_def_replace(&tex->def, nir_vec(b, texel, 4));
   return true;
}

static bool
lower_txf(nir_builder *b, nir_tex_instr *tex, void *data)
{
   /* a multisampled texture's fetch and size: emit_txf_ms() and its state's own size */
   const int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const unsigned n = tex->coord_components - tex->is_array;
   nir_def *lod, *size, *coord, *comps[4];

   if (tex->op != nir_texop_txf || tex->sampler_dim == GLSL_SAMPLER_DIM_MS || ci < 0)
      return false;
   b->cursor = nir_before_instr(&tex->instr);
   lod = li >= 0 ? tex->src[li].src.ssa : nir_imm_int(b, 0);
   size = nir_get_texture_size(b, tex);
   /*
    * Robust image access: a texel outside the level reads 0, where the
    * sample would wrap or clamp to one inside (Zink bounds the level itself)
    */
   nir_def *icoord = tex->src[ci].src.ssa, *inside = nir_imm_true(b);
   coord = nir_i2f32(b, icoord);
   for (unsigned c = 0; c < n; c++) {
      nir_def *level_size = nir_imax_imm(b, nir_ishr(b, nir_channel(b, size, c), lod), 1);

      inside = nir_iand(b, inside, nir_ult(b, nir_channel(b, icoord, c), level_size));
      comps[c] = nir_fdiv(b, nir_fadd_imm(b, nir_channel(b, coord, c), 0.5),
                          nir_i2f32(b, level_size));
   }
   if (tex->is_array) {
      inside = nir_iand(b, inside, nir_ult(b, nir_channel(b, icoord, n), nir_channel(b, size, n)));
      comps[n] = nir_channel(b, coord, n);
   }
   nir_src_rewrite(&tex->src[ci].src, nir_vec(b, comps, tex->coord_components));
   if (li >= 0)
      nir_src_rewrite(&tex->src[li].src, nir_i2f32(b, lod));
   else
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(b, 0.0f));
   tex->op = nir_texop_txl;
   if (data)
      tex->backend_flags |= G9P_TEX_COMPUTE_FETCH;
   b->cursor = nir_after_instr(&tex->instr);
   nir_def *robust = nir_bcsel(b, inside, &tex->def, nir_imm_zero(b, tex->def.num_components,
                                                                   tex->def.bit_size));
   nir_def_rewrite_uses_after(&tex->def, robust);
   return true;
}

/*
 * Explicit gradients as an explicit level, with GL's isotropic formula (no anisotropy
 * here): offsets and compares stay the sample's own. A seamful cube's exact gradients,
 * which sample a 2D array face by face, go to the hardware (emit_tex_grad()).
 */
static bool
lower_txd_to_level(const nir_tex_instr *tex, const void *data)
{
   return !(tex->backend_flags & G9P_TEX_NATIVE_GRADIENTS);
}

/*
 * A break at the end of a loop's body, as a switch's last case becomes (dEQP
 * shaders.switch): emit_if() emits breaks, so it goes in an if. After SSA: this
 * adds a back edge, which phis would have to name.
 */
static bool
wrap_loop_breaks(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   nir_foreach_block_safe (block, impl) {
      nir_instr *last = nir_block_last_instr(block);
      nir_builder b;

      if (!last || last->type != nir_instr_type_jump ||
          nir_instr_as_jump(last)->type != nir_jump_break ||
          block->cf_node.parent->type != nir_cf_node_loop)
         continue;
      nir_instr_remove(last);
      b = nir_builder_at(nir_after_block(block));
      nir_push_if(&b, nir_imm_int(&b, ~0));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      progress = true;
   }
   return nir_progress(progress, impl, nir_metadata_none);
}

static bool lower_half_packing(nir_builder *b, nir_instr *instr, void *data);

/*
 * Vertex compare samples with an offset: the hardware applies the offset (W2 bit 14, the
 * forms Apple's compiler emits) but rounds differently from GL where a coordinate lands
 * on a texel edge (dEQP's vertex grids put every vertex there). The offset goes into the
 * coordinates instead, in texels of the level a nearest-mipmap sample takes,
 * ceil(lod + 0.5) - 1 and none below 0: exact for nearest and nearest-mipmap filtering, an
 * approximation for linear-mipmap's second level.
 */
static bool
vertex_compare_offset(const nir_instr *instr, const void *data)
{
   const nir_tex_instr *tex = nir_instr_as_tex(instr);

   return tex->is_shadow && nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0;
}

static nir_def *
size_of_sampled_level(nir_builder *b, nir_tex_instr *tex, void *data)
{
   const int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   nir_def *lod = li >= 0 ? tex->src[li].src.ssa : nir_imm_float(b, 0.0f);
   nir_def *level = nir_f2i32(b, nir_fmax(b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5f)), -1.0f),
                                          nir_imm_float(b, 0.0f)));
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, nir_tex_instr_dest_size(tex),
                                           nir_type_int32, false, true);
   nir_tex_instr *txs = nir_def_as_tex(size);

   nir_src_rewrite(&txs->src[nir_tex_instr_src_index(txs, nir_tex_src_lod)].src, level);
   return size;
}

static bool
compile_back(nir_shader *nir, struct g9p_shader *out, mesa_shader_stage stage,
             const struct g9p_vertex_attrib *attribs, unsigned frag_coord_slot,
             bool repeat_loads, bool point_size, void *mem_ctx, bool pressure, bool apple_budget)
{
   /* G9P_LATE_OUTPUTS: outputs held to the end unless out of registers, as before */
   /* not with transform feedback: its capture reads the outputs at the end */
   apple_budget &= stage == MESA_SHADER_COMPUTE;
   const bool xfb = nir->xfb_info && nir->xfb_info->buffers_written;
   struct g9p_ctx ctx = { .pressure = pressure && stage == MESA_SHADER_COMPUTE,
                          .fragment_pressure_retry = pressure && stage != MESA_SHADER_COMPUTE,
                          .point_size = point_size, .repeat_loads = repeat_loads,
                          .flush_outputs = repeat_loads ||
                                           (!xfb && !getenv("G9P_LATE_OUTPUTS")) };
   nir_function_impl *impl;
   unsigned st;

   /* texture2DProj */
   {
      if (!out->a9)
         NIR_PASS(_, nir, nir_shader_tex_pass, lower_tg4, nir_metadata_control_flow, NULL);
      const nir_lower_tex_options tex = {
         .lower_txp = ~0u,
         .lower_txs_lod = true,
         .lower_txd = stage == MESA_SHADER_VERTEX || (stage == MESA_SHADER_COMPUTE && !out->a9),
         .lower_txd_cb = lower_txd_to_level,
         /* A9: 1D textures are 2D ones of height 1 (lower_image_1d()) */
         .lower_1d = out->a9,
      };

      NIR_PASS(_, nir, nir_lower_tex, &tex);
      if (out->a9)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_image_1d, nir_metadata_control_flow, NULL);
      if (stage == MESA_SHADER_VERTEX || (stage == MESA_SHADER_COMPUTE && !out->a9)) {
         /* after the gradients became levels above */
         const nir_lower_tex_options offsets = {
            .lower_offset_filter = vertex_compare_offset,
            .build_txs_lod0 = size_of_sampled_level,
         };
         const nir_lower_tex_options levels = { .lower_txs_lod = true };

         NIR_PASS(_, nir, nir_lower_tex, &offsets);
         NIR_PASS(_, nir, nir_lower_tex, &levels);
      }
      /* A9 compute reads texels with the sampler's read form and the fetch sampler (g9p_a9_tex.h) */
      if (!(out->a9 && stage == MESA_SHADER_COMPUTE))
      NIR_PASS(_, nir, nir_shader_tex_pass, lower_txf, nir_metadata_control_flow,
               stage == MESA_SHADER_COMPUTE && !out->a9 ? nir : NULL);
      if (out->a9 && stage == MESA_SHADER_COMPUTE) {
         nir_shader_clear_pass_flags(nir);
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_image_packed_load, nir_metadata_control_flow, NULL);
      }
      NIR_PASS(_, nir, nir_shader_instructions_pass, lower_half_packing, nir_metadata_control_flow,
               (void *)(uintptr_t)(out->a9 && stage == MESA_SHADER_COMPUTE));
   }
   /*
    * gl_PointSize in the advertised range: the hardware's size field is 9
    * bits (measured: 512 drew nothing and 1000 drew 488 pixels wide)
    */
   if (stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, nir_lower_point_size, PVR_POINT_SIZE_RANGE_MIN, PVR_POINT_SIZE_RANGE_MAX);
   /* integer division through floats: no such instruction (GLSL ES 1.00 int and ivec /) */
   {
      const nir_lower_idiv_options idiv = { .allow_fp16 = false };

      NIR_PASS(_, nir, nir_lower_idiv, &idiv);
      /* its umul_high (nir_shader_compiler_options.lower_mul_high) */
      NIR_PASS(_, nir, nir_lower_alu);
   }
   optimize(nir);
   NIR_PASS(_, nir, nir_lower_io_to_scalar,
            nir_var_mem_ssbo | nir_var_mem_ubo | nir_var_mem_push_const |
               nir_var_mem_shared | nir_var_shader_in | nir_var_shader_out,
            NULL, NULL);
   NIR_PASS(_, nir, nir_opt_algebraic_late);
   optimize(nir);
   if (ctx.pressure) {
      /* Fold constant shared addresses into a9_shared()'s word immediate;
       * CSE otherwise keeps an iadd per inlined copy live. */
      const nir_opt_offsets_options off = { .shared_max = 16336 };
      NIR_PASS(_, nir, nir_opt_offsets, &off);
      optimize(nir);
   }
   if (stage == MESA_SHADER_FRAGMENT) {
      /* the alignments the offsets prove: the dwords a computed offset can reach */
      NIR_PASS(_, nir, nir_opt_load_store_update_alignments);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_dynamic_ubo_instr,
               nir_metadata_control_flow, NULL);
      optimize(nir);
   }
   /*
    * Every stage: Comet Night 7's vertex shaders lost their meshes to `w >> (v & 31u)`
    * with v >= 32 (the mask gone after algebraic optimization, the count saturating)
    */
   if (!out->a9) {
      struct hash_table *range_ht = _mesa_pointer_hash_table_create(NULL);
      NIR_PASS(_, nir, nir_shader_alu_pass, mask_shift_count,
               nir_metadata_control_flow, range_ht);
      _mesa_hash_table_destroy(range_ht, NULL);
   }
   /* registers hold one component: vec4 phis of loops and ifs too */
   NIR_PASS(_, nir, nir_lower_phis_to_scalar, phis_scalar, NULL);
   NIR_PASS(_, nir, nir_lower_bool_to_int32);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   if (pressure)
      NIR_PASS(_, nir, mark_readonly_ssbos_reorderable);
   NIR_PASS(_, nir, rematerialize_loads, repeat_loads);
   if (pressure && repeat_loads) {
      NIR_PASS(_, nir, rematerialize_uniform_exprs);
      NIR_PASS(_, nir, rematerialize_const_alu);
   }
   NIR_PASS(_, nir, nir_opt_dce);
   /* Under register pressure, sink across control flow (if/else) into the
    * lowest common dominator of uses so values do not stay live across large
    * conditional blocks. */
   if (pressure)
      NIR_PASS(_, nir, nir_opt_sink, nir_move_const_undef | nir_move_copies |
               nir_move_comparisons | nir_move_alu | nir_move_load_ubo |
               nir_move_load_ssbo);
   if (pressure) {
      NIR_PASS(_, nir, sink_pure_trees);
      NIR_PASS(_, nir, reassociate_int_chains);
   }
   /* values computed early for late uses: compute them right before */
   if (!g9p_no_schedule || pressure)
      NIR_PASS(_, nir, nir_opt_move, nir_move_alu | nir_move_const_undef |
               nir_move_comparisons | nir_move_copies | nir_move_load_ubo |
               (pressure ? nir_move_load_ssbo : 0) |
               /*
                * vertex attribute loads stay together, so that one wait covers them
                * (flush_loads()); G9P_MOVE_INPUTS: next to their uses as before
                */
               (stage != MESA_SHADER_VERTEX || g9p_move_inputs ? nir_move_load_input : 0));
   if (ctx.flush_outputs && stage == MESA_SHADER_VERTEX &&
       !(nir->xfb_info && nir->xfb_info->buffers_written)) {
      const bool reorder = !g9p_no_schedule || pressure;

      if (reorder)
         NIR_PASS(_, nir, hoist_outputs_across_cf);
      NIR_PASS(_, nir, hoist_vertex_outputs);
      if (reorder)
         NIR_PASS(_, nir, sink_vertex_values, g9p_move_inputs, pressure);
   }
   /* lower_output_decl_regs(): which ifs every lane takes the same way */
   struct set *divergent_ifs = _mesa_pointer_set_create(NULL);
   if (ctx.flush_outputs && stage == MESA_SHADER_VERTEX) {
      nir_divergence_analysis(nir);
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_if *nif = nir_block_get_following_if(block);
         if (nif && nir_src_is_divergent(&nif->condition))
            _mesa_set_add(divergent_ifs, nif);
      }
   }
   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   if (ctx.flush_outputs && stage == MESA_SHADER_VERTEX &&
       !(nir->xfb_info && nir->xfb_info->buffers_written))
      NIR_PASS(_, nir, lower_output_decl_regs, divergent_ifs);
   _mesa_set_destroy(divergent_ifs, NULL);
   NIR_PASS(_, nir, wrap_loop_breaks);
   /*
    * a shader that ran out of registers: order by register pressure. Not one that
    * captures: its values leave the low registers right after their load and store, in
    * program order, and the scheduler kept them live for late outputs.
    */
   if (repeat_loads && !g9p_no_schedule && !(nir->xfb_info && nir->xfb_info->buffers_written)) {
      const nir_schedule_options sched = { .threshold = pressure ? 1 : 16, .fallback = true };

      nir_schedule(nir, &sched);
   }
   NIR_PASS(_, nir, nir_trivialize_registers);
   copy_branch_compare_operands(nir);

   impl = nir_shader_get_entrypoint(nir);
   if (!impl)
      return g9p_fail(out, "shader has no entry point");
   nir_index_ssa_defs(impl);
   ctx.tex_total = count_textures(impl);
   if (getenv("G9P_DEBUG"))
      nir_print_shader(nir, stderr);

   if (stage == MESA_SHADER_COMPUTE) {
      for (unsigned i = 0; i < 3; i++)
         out->local_size[i] = nir->info.workgroup_size[i];
      out->shared_size = nir->info.shared_size;
   }

   out->stage = stage;
   ctx.out = out;
   ctx.stage = stage;
   ctx.attribs = attribs;
   ctx.frag_coord_slot = frag_coord_slot;
   ctx.c = rzalloc(mem_ctx, struct g9p_code);
   if (!ctx.c) return g9p_fail(out, "allocation failure allocating program code");
   ctx.c->alloc_ctx = ctx.c;
   ctx.c->w = ctx.c->initial_w;
   ctx.c->capacity = G9P_INITIAL_CODE_WORDS;
   ctx.c->fragment = stage == MESA_SHADER_FRAGMENT;
   ctx.c->high_bank0 = stage == MESA_SHADER_COMPUTE && (out->a9 || g9p_bank1_cap);
   ctx.c->a9_stack = stage == MESA_SHADER_COMPUTE && out->a9;
   /* A9 compute: values in bank 1 up to the workgroup's limit, the mask stack after them; the rest in
    * bank-0 homes (g9p_a9_bank1_limit()) */
   if (stage == MESA_SHADER_COMPUTE && out->a9)
      ctx.value_cap = g9p_a9_bank1_limit(MAX2(out->local_size[0], 1) * MAX2(out->local_size[1], 1) *
                                         MAX2(out->local_size[2], 1)) - 1;
   else if (stage == MESA_SHADER_COMPUTE && g9p_bank1_cap)
      ctx.value_cap = g9p_bank1_cap - 1;
   ctx.reg = ralloc_array(mem_ctx, int8_t, impl->ssa_alloc * 4);
   ctx.uni = ralloc_array(mem_ctx, int16_t, impl->ssa_alloc * 4);
   memset(ctx.uni, -1, impl->ssa_alloc * 4 * sizeof(*ctx.uni));
   ctx.num_keys = impl->ssa_alloc * 4;
   ctx.last_use = rzalloc_array(mem_ctx, unsigned, impl->ssa_alloc * 4);
   ctx.def_ip = rzalloc_array(mem_ctx, unsigned, impl->ssa_alloc);
   ctx.reg_first = ralloc_array(mem_ctx, unsigned, impl->ssa_alloc);
   memset(ctx.reg_first, 0xff, impl->ssa_alloc * sizeof(unsigned));
   ctx.decls = ralloc_array(mem_ctx, nir_def *, impl->ssa_alloc);
   ctx.max_exit_jumps = 256;
   ctx.exit_jumps = ralloc_array(ctx.c, unsigned, ctx.max_exit_jumps);
   ctx.num_loops = count_loop_records(&impl->body);
   ctx.loops = ralloc_array(ctx.c, __typeof__(*ctx.loops), MAX2(ctx.num_loops, 1));
   if (!ctx.loops || !ctx.exit_jumps)
      return g9p_fail(out, "allocation failure allocating loop records or exits");

   ctx.ip = 0;
   walk_liveness(&ctx, &impl->body, false);
   ctx.ip = 0;
   ctx.loop_index = 0;
   walk_liveness(&ctx, &impl->body, true);
   if (stage == MESA_SHADER_VERTEX) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_vertex_id &&
                intr->intrinsic != nir_intrinsic_load_instance_id)
               continue;
            /*
             * r0/r1 stay pinned to the end of every loop the value is live in, as for
             * load_input in walk_liveness(): unpinned mid-loop on the first iteration,
             * they could be overwritten before the next one reads them. walk_liveness()
             * numbers from 1 (ctx->ip++ before each instruction), so 0 means unused.
             */
            unsigned end = MAX2(ctx.def_ip[intr->def.index], ctx.last_use[key(&intr->def, 0)]);
            for (unsigned l = 0; l < ctx.num_loops; l++)
               if (ctx.loops[l].start <= end && end <= ctx.loops[l].end)
                  end = MAX2(end, ctx.loops[l].end);
            assert(end > 0);
            if (intr->intrinsic == nir_intrinsic_load_vertex_id)
               ctx.vertex_id_last_use = MAX2(ctx.vertex_id_last_use, end);
            else
               ctx.instance_id_last_use = MAX2(ctx.instance_id_last_use, end);
         }
      }
   }

   /* every stage: values live to a loop's end are released there (emit_loop()) */
   ctx.released = rzalloc_array(mem_ctx, uint8_t, ctx.num_keys);
   ctx.is_decl = rzalloc_array(mem_ctx, uint8_t, ctx.num_keys);
   if (!ctx.released || !ctx.is_decl)
      return g9p_fail(out, "allocation failure allocating release flags");
   for (unsigned d = 0; d < ctx.num_decls; d++)
      ctx.is_decl[key(ctx.decls[d], 0)] = 1;

   if (ctx.pressure || ctx.fragment_pressure_retry) {
      reg_liveness(&ctx, impl, mem_ctx);
      const unsigned nip = ctx.ip + 2;
      unsigned total = 0;
      ctx.dies_at = rzalloc_array(mem_ctx, unsigned, nip + 1);
      for (unsigned k = 0; k < ctx.num_keys; k++)
         if (ctx.last_use[k] && ctx.last_use[k] < nip)
            ctx.dies_at[ctx.last_use[k] + 1]++, total++;
      for (unsigned i = 1; i <= nip; i++)
         ctx.dies_at[i] += ctx.dies_at[i - 1];
      ctx.dies_keys = ralloc_array(mem_ctx, unsigned, MAX2(total, 1));
      unsigned *fill = ralloc_array(mem_ctx, unsigned, nip);
      memcpy(fill, ctx.dies_at, nip * sizeof(unsigned));
      for (unsigned k = 0; k < ctx.num_keys; k++)
         if (ctx.last_use[k] && ctx.last_use[k] < nip)
            ctx.dies_keys[fill[ctx.last_use[k]]++] = k;
   }


   /* G9P_PRESSURE: the most scalars live at once, from the liveness above */
   if (debug_get_option_g9p_pressure()) {
      unsigned *delta = rzalloc_array(mem_ctx, unsigned, ctx.ip + 2), *dec = rzalloc_array(mem_ctx, unsigned, ctx.ip + 2);
      unsigned live = 0, peak = 0, peak_ip = 0, decls = 0;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);

            if (!def || instr->type == nir_instr_type_load_const || instr->type == nir_instr_type_undef)
               continue;
            const bool is_decl = nir_def_is_intrinsic(def) &&
                                 nir_def_as_intrinsic(def)->intrinsic == nir_intrinsic_decl_reg;

            for (unsigned c = 0; c < def->num_components; c++) {
               const unsigned k = key(def, c);
               const unsigned start = is_decl ? ctx.reg_first[def->index] : ctx.def_ip[def->index];

               if (!ctx.last_use[k] || start == UINT_MAX || ctx.last_use[k] < start || ctx.last_use[k] > ctx.ip)
                  continue;
               delta[start]++;
               dec[ctx.last_use[k] + 1]++;
               decls += is_decl;
            }
         }
      }
      for (unsigned i = 0; i <= ctx.ip; i++) {
         live += delta[i];
         live -= MIN2(live, dec[i]);
         if (live > peak)
            peak = live, peak_ip = i;
      }
      mesa_logi( "g9p: pressure peak %u at instruction %u of %u (%u NIR register scalars)\n",
              peak, peak_ip, ctx.ip, decls);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def *def = nir_instr_def(instr);
            if (def && ctx.def_ip[def->index] == peak_ip) {
               mesa_logi( "g9p: pressure peak instruction: ");
               nir_print_instr(instr, stderr);
               fputc('\n', stderr);
            }
         }
      }
   }

   /*
    * Twice: to find the register count, then with the mask stack after it.
    * Fragment shaders that run out of registers park the NIR register live
    * at that point with the furthest last use above r31 and try again.
    */
   ctx.home = ralloc_array(mem_ctx, int16_t, impl->ssa_alloc * 4);
   memset(ctx.home, -1, impl->ssa_alloc * 4 * sizeof(*ctx.home));
   ctx.spill_addr_home = -1;
   /*
    * Homes are shared: a value parks in the first one no other parked value is live in.
    * One home each ran out at 96 in Firefox's shaders.
    */
   unsigned num_homed = 0, homed_capacity = 1024;
   struct g9p_home_range *homed = ralloc_array(mem_ctx, struct g9p_home_range, homed_capacity);
   if (!homed) return g9p_fail(out, "allocation failure allocating parked live ranges");
   unsigned recolors = 0;
   /* retries that ran out at the same instruction: parking more does not help there */
   unsigned stuck = 0, last_oom_ip = UINT_MAX;

   if (stage == MESA_SHADER_VERTEX && !getenv("G9P_OLD_VS_ALLOC")) {
      ctx.reserve_low = getenv("G9P_NO_EVICT") ? G9P_RESERVE_LOW_PAIR : 0;
      ctx.reserve_st_low = true;
   }

   for (;;) {
      unsigned best = 0;
      int victim = -1;
      bool victim_decl = false;

      ctx.oom = false;
      if (generate(&ctx, impl, ctx.reserve_st_low ? 15 : out->a9 ? VALUE_REGS(&ctx) : G9P_NUM_REGS))
         break;
      if (ctx.oom && stage == MESA_SHADER_VERTEX &&
          (ctx.oom_low || g9p_no_homes) &&
          (ctx.reserve_low < 2 || ctx.reserve_low == G9P_RESERVE_LOW_PAIR)) {
         if (ctx.pressure && ctx.reserve_low == 0)
            ctx.reserve_low = G9P_RESERVE_LOW_PAIR;
         else
            ctx.reserve_low = ctx.reserve_low == G9P_RESERVE_LOW_PAIR ? 1 : ctx.reserve_low + 1;
         ctx.reserve_st_low = true;
         continue;
      }
      /*
       * A10 compute out of r0-r15 (address pairs, one-source operands) with registers above r15
       * free (WebGPU/Tint kernels): values above r15 first, as the vertex retries do; the mask
       * stack stays where it is
       */
      if (ctx.oom && stage == MESA_SHADER_COMPUTE && !out->a9 && ctx.reserve_low < 2) {
         ctx.reserve_low++;
         continue;
      }
      /*
       * A9 compute parks values above its bank-1 limit in bank 0. A10 compute parks them
       * above r31 as graphics code does: measured up to r95 (93 registers) at 64
       * invocations. The pipeline refuses workgroups too large for the registers
       * (g9p_compute_max_tasks()).
       */
      if (!ctx.oom || g9p_no_homes)
         return backend_failure(out, &ctx);
      stuck = ctx.oom_ip == last_oom_ip ? stuck + 1 : 0;
      last_oom_ip = ctx.oom_ip;
      /* each retry parks one more value; 40 live scalars need more than 16 (drawbench fs 2) */
      if (stuck >= (apple_budget ? 208 : 64)) {
         g9p_fail(out, "out of registers at instruction %u (parking does not help)", ctx.oom_ip);
         return backend_failure(out, &ctx);
      }
      for (unsigned batch = 0; batch < (ctx.pressure && stage != MESA_SHADER_VERTEX ? 4 : 1); batch++) {
         best = 0;
         victim = -1;
         victim_decl = false;
         if (ctx.pressure || ctx.fragment_pressure_retry) {
            const int lim = ctx.oom_low ? 16 : 32;
            for (unsigned d = 0; d < ctx.num_decls; d++) {
               const unsigned k = key(ctx.decls[d], 0);
               const int r = ctx.reg[k];
               if (ctx.home[k] < 0 && r >= 0 && r < lim &&
                   (ctx.pinned & BITFIELD64_BIT(r)) &&
                   ctx.reg_first[ctx.decls[d]->index] <= ctx.oom_ip &&
                   ctx.last_use[k] >= ctx.oom_ip && ctx.last_use[k] > best) {
                  best = ctx.last_use[k];
                  victim = k;
                  victim_decl = true;
               }
            }
            if (victim < 0) {
               for (unsigned k = 0; k < ctx.num_keys; k++) {
                  const int r = ctx.reg[k];
                  if (!ctx.is_decl[k] && r >= 0 && r < lim && ctx.home[k] < 0 &&
                      ctx.last_use[k] > ctx.oom_ip && ctx.last_use[k] > best &&
                      !((ctx.pinned | ctx.temps) & BITFIELD64_BIT(r))) {
                     best = ctx.last_use[k];
                     victim = k;
                  }
               }
            }
         }
         if (victim < 0) {
            for (unsigned d = 0; d < ctx.num_decls; d++) {
               const unsigned k = key(ctx.decls[d], 0);

               if (ctx.home[k] < 0 && ctx.reg_first[ctx.decls[d]->index] <= ctx.oom_ip &&
                   ctx.last_use[k] >= ctx.oom_ip && ctx.last_use[k] > best) {
                  best = ctx.last_use[k];
                  victim = k;
                  victim_decl = true;
               }
            }
            /* else any NIR register, even past its last use: they stay pinned (dEQP tmp_array) */
            for (unsigned d = 0; victim < 0 && d < ctx.num_decls; d++) {
               const unsigned k = key(ctx.decls[d], 0);

               if (ctx.home[k] < 0 && ctx.reg_first[ctx.decls[d]->index] <= ctx.oom_ip) {
                  victim = k;
                  victim_decl = true;
               }
            }
            /* else the live value (not a NIR register's) with the furthest last use */
            for (unsigned k = 0, ssa_best = 0; victim < 0 && k < ctx.num_keys; k++) {
               const int r = ctx.reg[k];

               if (r < 0 || r >= 32 || ctx.home[k] >= 0 || ctx.last_use[k] <= ctx.oom_ip ||
                   (ctx.pinned | ctx.temps) & BITFIELD64_BIT(r) || ctx.last_use[k] <= ssa_best)
                  continue;
               ssa_best = ctx.last_use[k];
               best = k + 1;
            }
            if (victim < 0 && best && best <= ctx.num_keys && ctx.home[best - 1] < 0 &&
                ctx.reg[best - 1] >= 0)
               victim = best - 1;
         }
         if (victim < 0 && batch)
            break;
         if (victim < 0) {
            g9p_fail(out, "out of registers at instruction %u (no parking victim)", ctx.oom_ip);
            return backend_failure(out, &ctx);
         }
         {
            const unsigned start = victim_decl ? ctx.reg_first[victim / 4] : ctx.def_ip[victim / 4];
            /* a NIR register's range takes in the loops it is used in (use_scalar()) */
            const unsigned end = ctx.last_use[victim];
            /* Only the third A9 compute attempt gets Apple's full per-lane budget. */
            const unsigned max_homes =
               stage != MESA_SHADER_COMPUTE ? g9p_max_homes
               : out->a9 ? MIN2(apple_budget ? 208 : 64,
                                g9p_a9_max_homes(MAX2(out->local_size[0], 1) *
                                                 MAX2(out->local_size[1], 1) *
                                                 MAX2(out->local_size[2], 1)))
                         /* A10 compute: bank-0 homes too, the A9's per-workgroup budget */
                         : MIN2(g9p_a9_max_homes(MAX2(out->local_size[0], 1) *
                                                 MAX2(out->local_size[1], 1) *
                                                 MAX2(out->local_size[2], 1)),
                                208);
            int home = -1;

            for (unsigned h = 0; home < 0 && h < max_homes; h++) {
               bool free = !(stage == MESA_SHADER_COMPUTE && 32 + (int)h > 239) &&
                           32 + (int)h != ctx.spill_addr_home;

               for (unsigned i = 0; free && i < num_homed; i++)
                  free = homed[i].home != 32 + (int)h || homed[i].end < start || end < homed[i].start;
               if (free)
                  home = 32 + h;
            }
            if (home < 0 && stage != MESA_SHADER_COMPUTE && !out->a9 &&
                recolors < (stage == MESA_SHADER_VERTEX ? 16 : 4)) {
               home = recolor_graphics_homes(&ctx, homed, num_homed,
                                             (struct g9p_home_range){ start, end, victim, -1 },
                                             max_homes);
               if (home >= 0) {
                  recolors++;
                  if (getenv("G9P_PIPELOG"))
                     fprintf(stderr, "g9p: %s recolored %u parked ranges into %u/%u homes at instruction %u\n",
                             _mesa_shader_stage_to_abbrev(stage), num_homed + 1,
                             ctx.num_homes, max_homes, ctx.oom_ip);
               }
            }
            /*
             * A10 compute past its homes: an SSA value goes to a threadgroup-memory slot of its
             * lane (spill_access()). The lane's address takes a home of its own: the highest one
             * without a NIR register, whose values move to slots first.
             */
            if (home < 0 && stage == MESA_SHADER_COMPUTE && !out->a9 && max_homes) {
               const unsigned lanes = MAX2(out->local_size[0], 1) * MAX2(out->local_size[1], 1) *
                                      MAX2(out->local_size[2], 1);
               const unsigned base = G9P_SHARED_BASE + align(out->shared_size, 16);
               const unsigned limit = 16384; /* maxComputeSharedMemorySize, bytes after the IDs too */
               const unsigned max_slots = limit > base ? (limit - base) / (4 * lanes) : 0;
               bool ok = max_slots > 0;

               if (ok && ctx.spill_addr_home < 0) {
                  int h = -1;

                  for (int c = 32 + (int)MIN2(max_homes, 208) - 1; h < 0 && c >= 32; c--) {
                     bool decl = false;

                     for (unsigned i = 0; !decl && i < num_homed; i++)
                        decl = homed[i].home == c && ctx.is_decl[homed[i].key];
                     if (!decl)
                        h = c;
                  }
                  ok = h >= 0;
                  for (unsigned i = 0; ok && i < num_homed; i++) {
                     if (homed[i].home != h)
                        continue;
                     const int sl = spill_slot(homed, num_homed, homed[i].start, homed[i].end, max_slots);

                     ok = sl >= 0;
                     if (ok) {
                        homed[i].home = G9P_SPILL_HOME + sl;
                        ctx.home[homed[i].key] = homed[i].home;
                        ctx.num_spill_slots = MAX2(ctx.num_spill_slots, (unsigned)sl + 1);
                     }
                  }
                  if (ok) {
                     ctx.spill_addr_home = h;
                     ctx.spill_lanes = lanes;
                     ctx.spill_base = base;
                     ctx.num_homes = MAX2(ctx.num_homes, (unsigned)h - 31);
                  }
               }
               if (ok && !victim_decl) {
                  const int sl = spill_slot(homed, num_homed, start, end, max_slots);

                  if (sl >= 0) {
                     home = G9P_SPILL_HOME + sl;
                     ctx.num_spill_slots = MAX2(ctx.num_spill_slots, (unsigned)sl + 1);
                  }
               }
               /* a NIR register (read in place, nir_reg()): a home whose values in its range move to slots */
               for (int h = 32; ok && victim_decl && home < 0 && h < 32 + (int)max_homes && h <= 239; h++) {
                  bool movable = h != ctx.spill_addr_home;

                  for (unsigned i = 0; movable && i < num_homed; i++)
                     movable = homed[i].home != h || homed[i].end < start || end < homed[i].start ||
                               !ctx.is_decl[homed[i].key];
                  if (!movable)
                     continue;
                  for (unsigned i = 0; movable && i < num_homed; i++) {
                     if (homed[i].home != h || homed[i].end < start || end < homed[i].start)
                        continue;
                     const int sl = spill_slot(homed, num_homed, homed[i].start, homed[i].end, max_slots);

                     movable = sl >= 0;
                     if (movable) {
                        homed[i].home = G9P_SPILL_HOME + sl;
                        ctx.home[homed[i].key] = homed[i].home;
                        ctx.num_spill_slots = MAX2(ctx.num_spill_slots, (unsigned)sl + 1);
                     }
                  }
                  if (movable)
                     home = h;
               }
               if (home < 0 && getenv("G9P_PIPELOG"))
                  fprintf(stderr, "g9p: spill failed at instruction %u: %s, %u slots of %u, address home %d\n",
                          ctx.oom_ip, victim_decl ? "NIR register" : "value", ctx.num_spill_slots, max_slots,
                          ctx.spill_addr_home);
            }
            if (home < 0) {
               if (batch)
                  break;
               g9p_fail(out, "out of registers above r31 at instruction %u (bank-0 homes exhausted)", ctx.oom_ip);
               return backend_failure(out, &ctx);
            }
            if (num_homed == homed_capacity) {
               unsigned capacity = homed_capacity * 2;
               __typeof__(homed) ranges = capacity > homed_capacity ?
                  reralloc(mem_ctx, homed, __typeof__(*homed), capacity) : NULL;
               if (!ranges)
                  return g9p_fail(out, "allocation failure growing parked live ranges");
               homed = ranges;
               homed_capacity = capacity;
            }
            homed[num_homed++] = (struct g9p_home_range){ start, end, victim, (int16_t)home };
            ctx.home[victim] = home;
            if (home < G9P_SPILL_HOME)
               ctx.num_homes = MAX2(ctx.num_homes, (unsigned)home - 31);
         }
      }
   }
   st = ctx.max_reg + 1;
   if (ctx.c->high_bank0 && ctx.value_cap && st + 1 > ctx.value_cap + 1) {
      g9p_fail(out, "bank-1 cap exceeded");
      return backend_failure(out, &ctx);
   }
   /*
    * Vertex shaders: the mask stack below r16, selects use it too (dEQP vertex
    * shaders of 17 registers and more drew wrong values or hung the geometry
    * job). Reserved in the second pass.
    */
   if (stage == MESA_SHADER_VERTEX && ctx.reserve_st_low) {
      st = MAX2(ctx.max_reg, 15);
      /*
       * Uniform dwords placed by the buffers' sizes of the pass before
       * (g9p_vs_buf_base()): once more when this pass changed them
       */
      bool changed = false;

      for (unsigned k = 0; k < ctx.out->num_buffers; k++)
         changed |= ctx.out->buffers[k].dwords != ctx.prev_dwords[k];
      if (changed && !generate(&ctx, impl, 15))
         return backend_failure(out, &ctx);
      st = MAX2(ctx.max_reg, 15);
   } else if (stage == MESA_SHADER_VERTEX && st > 15) {
      ctx.reserve_st_low = true;
      if (!generate(&ctx, impl, 15)) {
         /* without r15, address work can run out of low registers */
         if (!ctx.oom || ctx.reserve_low)
            return backend_failure(out, &ctx);
         ctx.reserve_low = true;
         ctx.oom = false;
         if (!generate(&ctx, impl, 15))
            return backend_failure(out, &ctx);
      }
      st = MAX2(ctx.max_reg, 15);
   } else if (!generate(&ctx, impl, st))
      return backend_failure(out, &ctx);

   /*
    * Buffers over the uniform operands' 512 dwords: only the dwords it reads, in as few runs
    * as fit: one for each buffer's reads, split at its widest gaps until they fit. Each run
    * is a DMA of the texture and uniform program. Its operands address only 128 constant
    * dwords (3 dwords a DMA; G9P_FS_TEXTURE_DMAS() for the textures), even though the
    * PDS allocation field can describe more data. Larger operands select temporary
    * registers and can hang the fragment job.
    */
   if (stage == MESA_SHADER_FRAGMENT) {
      const unsigned max_runs = MIN2(G9P_MAX_FS_RUNS, G9P_FS_MAX_DMAS - G9P_FS_TEXTURE_DMAS(out->num_textures));
      unsigned total = g9p_fs_buf_base(out->num_textures);

      for (unsigned k = 0; k < out->num_buffers; k++)
         total += out->buffers[k].dwords;
      if (total > 512) {
         struct { uint16_t slot, at, size; } gaps[G9P_FS_BUF_DWORDS];
         unsigned num_gaps = 0, span = g9p_fs_buf_base(out->num_textures), runs = 0;
         BITSET_DECLARE(split, G9P_MAX_BUFFERS * G9P_FS_BUF_DWORDS) = { 0 };

         for (unsigned k = 0; k < out->num_buffers; k++) {
            unsigned d, last = ~0u;

            BITSET_FOREACH_SET (d, ctx.fs_used[k], G9P_FS_BUF_DWORDS) {
               if (last == ~0u) {
                  runs++;
               } else if (d != last + 1 && num_gaps < ARRAY_SIZE(gaps)) {
                  gaps[num_gaps].slot = k;
                  gaps[num_gaps].at = d;
                  gaps[num_gaps++].size = d - last - 1;
               }
               span += last == ~0u ? 1 : d - last;
               last = d;
            }
         }
         /* the widest gaps first */
         while (span > 512 && runs < max_runs) {
            unsigned widest = ~0u;

            for (unsigned g = 0; g < num_gaps; g++) {
               if (gaps[g].size && (widest == ~0u || gaps[g].size > gaps[widest].size))
                  widest = g;
            }
            if (widest == ~0u)
               break;
            BITSET_SET(split, gaps[widest].slot * G9P_FS_BUF_DWORDS + gaps[widest].at);
            span -= gaps[widest].size;
            gaps[widest].size = 0;
            runs++;
         }
         if (span > 512) {
            g9p_fail(out, "fragment shader reads %u dwords of buffers in %u runs", span, runs);
            return backend_failure(out, &ctx);
         }

         unsigned next = g9p_fs_buf_base(out->num_textures);

         ctx.fs_map = rzalloc_array(mem_ctx, uint16_t, G9P_MAX_BUFFERS * G9P_FS_BUF_DWORDS);
         out->num_fs_runs = 0;
         for (unsigned k = 0; k < out->num_buffers; k++) {
            unsigned d;
            bool first = true;

            BITSET_FOREACH_SET (d, ctx.fs_used[k], G9P_FS_BUF_DWORDS) {
               if (first || BITSET_TEST(split, k * G9P_FS_BUF_DWORDS + d)) {
                  out->fs_runs[out->num_fs_runs].slot = k;
                  out->fs_runs[out->num_fs_runs].first = d;
                  out->fs_runs[out->num_fs_runs].count = 1;
                  out->fs_runs[out->num_fs_runs++].dest = next;
               } else {
                  const unsigned end = out->fs_runs[out->num_fs_runs - 1].first +
                                       out->fs_runs[out->num_fs_runs - 1].count;

                  out->fs_runs[out->num_fs_runs - 1].count += d - end + 1;
                  next += d - end;
               }
               first = false;
               ctx.fs_map[k * G9P_FS_BUF_DWORDS + d] = next++;
            }
         }
         if (!generate(&ctx, impl, st))
            return backend_failure(out, &ctx);
      }
   }

   if (ctx.num_spill_slots) {
      out->shared_size = ctx.spill_base - G9P_SHARED_BASE + 4 * ctx.num_spill_slots * ctx.spill_lanes;
      if (getenv("G9P_PIPELOG"))
         fprintf(stderr, "g9p: compute spills %u slots of %u lanes to threadgroup memory at %u (address in r%d)\n",
                 ctx.num_spill_slots, ctx.spill_lanes, ctx.spill_base, ctx.spill_addr_home);
   }
   out->num_regs = MAX2(st + 1, ctx.num_homes || ctx.num_vs_high
                                   ? 32 + ctx.num_homes + ctx.num_vs_high
                                   : 0);
   /* A9 compute: the code's own registers (bank 1, r0..r@st) are what the CDM record's register field
    * allocates; its homes are bank 0's, which the DOUTU temps (num_regs) allocate (g9p_mov_to_high()) */
   if (ctx.c->high_bank0) {
      assert(st + 1 <= 32);
      out->a9_bank1_regs = st + 1;
   }
   out->code = ctx.c->w;
   out->code_size = 2 * ctx.c->n;
   if (stage != MESA_SHADER_COMPUTE && st + 1 > 32) {
      g9p_fail(out, "%u registers, a graphics task has 32", out->num_regs);
      return backend_failure(out, &ctx);
   }
   if (getenv("G9P_DEBUG")) {
      fprintf(stderr, "g9p: %u registers, %u bytes of code\n", out->num_regs,
              out->code_size);
      for (unsigned i = 0; i < ctx.c->n; i++)
         fprintf(stderr, "%04x%c", ctx.c->w[i], (ctx.c->w[i] & 0x100) ? ' ' : '\n');
   }
   return true;
}

static nir_def *f32_to_half(nir_builder *b, nir_def *f);

/*
 * A storage image format whose channels are R, G, B, A in order, each
 * 8, 16 or 32 bits wide: what the texel words of lower_storage_image() hold
 */
static const struct util_format_description *
storage_format(enum pipe_format fmt)
{
   const struct util_format_description *desc = util_format_description(fmt);
   const unsigned bits = desc ? util_format_get_blocksizebits(fmt) : 0;

   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN || (bits != 32 && bits != 64 && bits != 128))
      return NULL;
   for (unsigned i = 0; i < desc->nr_channels; i++) {
      const struct util_format_channel_description *ch = &desc->channel[i];

      if (desc->swizzle[i] != i || (ch->size != 8 && ch->size != 16 && ch->size != 32) ||
          (ch->type == UTIL_FORMAT_TYPE_FLOAT && ch->size == 8))
         return NULL;
   }
   return desc;
}

/*
 * A texel's words from the shader's value, in 32-bit integer code (the
 * backend has no 16-bit values, which nir_format_pack_rgba() would give):
 * normalized channels rounded, integer channels clamped to their range
 */
static nir_def *
storage_pack(nir_builder *b, const struct util_format_description *desc, nir_def *value)
{
   nir_def *word[4] = { NULL };

   for (unsigned i = 0; i < desc->nr_channels; i++) {
      const struct util_format_channel_description *ch = &desc->channel[i];
      nir_def *v = nir_channel(b, value, i), *bits;
      const unsigned n = ch->size;

      if (ch->type == UTIL_FORMAT_TYPE_FLOAT) {
         bits = n == 32 ? v : f32_to_half(b, v);
      } else if (ch->normalized && ch->type == UTIL_FORMAT_TYPE_UNSIGNED) {
         const float m = (float)BITFIELD_MASK(n);

         bits = nir_f2u32(b, nir_ffloor(b, nir_fadd_imm(b, nir_fmul_imm(b, nir_fsat(b, v), m), 0.5)));
      } else if (ch->normalized) {
         const float m = (float)BITFIELD_MASK(n - 1);
         nir_def *c = nir_fmin(b, nir_fmax(b, v, nir_imm_float(b, -1.0f)), nir_imm_float(b, 1.0f));

         bits = nir_f2i32(b, nir_fround_even(b, nir_fmul_imm(b, c, m)));
      } else if (ch->type == UTIL_FORMAT_TYPE_UNSIGNED) {
         bits = n == 32 ? v : nir_umin(b, v, nir_imm_int(b, BITFIELD_MASK(n)));
      } else {
         bits = n == 32 ? v
                        : nir_imin(b, nir_imax(b, v, nir_imm_int(b, -(1 << (n - 1)))),
                                   nir_imm_int(b, BITFIELD_MASK(n - 1)));
      }
      if (n < 32)
         bits = nir_ishl_imm(b, nir_iand_imm(b, bits, BITFIELD_MASK(n)), ch->shift % 32);
      word[ch->shift / 32] = word[ch->shift / 32] ? nir_ior(b, word[ch->shift / 32], bits) : bits;
   }
   for (unsigned i = 0; i < util_format_get_blocksizebits(desc->format) / 32; i++) {
      if (!word[i])
         word[i] = nir_imm_int(b, 0);
   }
   return nir_vec(b, word, util_format_get_blocksizebits(desc->format) / 32);
}

/* The shader's value of a texel's words: storage_pack() backwards, 0, 0, 0, 1 where missing */
static nir_def *
storage_unpack(nir_builder *b, const struct util_format_description *desc, nir_def *words)
{
   const bool is_int = desc->channel[0].type != UTIL_FORMAT_TYPE_FLOAT && !desc->channel[0].normalized;
   nir_def *rgba[4];

   for (unsigned i = 0; i < 4; i++) {
      const struct util_format_channel_description *ch = &desc->channel[i];

      if (i >= desc->nr_channels) {
         rgba[i] = i == 3 ? (is_int ? nir_imm_int(b, 1) : nir_imm_float(b, 1.0f)) : nir_imm_int(b, 0);
         continue;
      }

      const unsigned n = ch->size;
      nir_def *w = nir_channel(b, words, ch->shift / 32);
      nir_def *u = n == 32 ? w : nir_ubitfield_extract_imm(b, w, ch->shift % 32, n);
      nir_def *sx = n == 32 ? w : nir_ibitfield_extract_imm(b, w, ch->shift % 32, n);

      if (ch->type == UTIL_FORMAT_TYPE_FLOAT)
         rgba[i] = n == 32 ? w : half_to_f32(b, u);
      else if (ch->normalized && ch->type == UTIL_FORMAT_TYPE_UNSIGNED)
         rgba[i] = nir_fmul_imm(b, nir_u2f32(b, u), 1.0f / BITFIELD_MASK(n));
      else if (ch->normalized)
         rgba[i] = nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, sx), 1.0f / BITFIELD_MASK(n - 1)),
                            nir_imm_float(b, -1.0f));
      else
         rgba[i] = ch->type == UTIL_FORMAT_TYPE_UNSIGNED ? u : sx;
   }
   return nir_vec(b, rgba, 4);
}

/* The low 16 bits of @v spread to the even bits */
static nir_def *
spread_bits(nir_builder *b, nir_def *v)
{
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 8)), 0x00ff00ff);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 4)), 0x0f0f0f0f);
   v = nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 2)), 0x33333333);
   return nir_iand_imm(b, nir_ior(b, v, nir_ishl_imm(b, v, 1)), 0x55555555);
}

/*
 * A10 compute storage images, as memory: each access reads the view's
 * record from its descriptor (struct g9p_storage_image, at the slot of
 * G9P_BINDING_DESCRIPTOR), then loads, stores or an atomic on the texel's
 * raw words in the format the shader declares (storage_pack()).
 * Outside the view a store or atomic is dropped and a load reads 0, as
 * robust image access asks. @data: set when an access cannot be lowered.
 */
static bool
lower_storage_image(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
   bool *failed = data;

   switch (in->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      break;
   default:
      return false;
   }
   nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
   unsigned element = 0;

   if (deref && deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index)) {
         *failed = true;
         return false;
      }
      element = nir_src_as_uint(deref->arr.index);
      deref = nir_deref_instr_parent(deref);
   }
   nir_variable *var = deref && deref->deref_type == nir_deref_type_var ? deref->var : NULL;

   if (!var || var->data.binding >= BITFIELD_BIT(G9P_BINDING_ELEMENT_SHIFT)) {
      *failed = true;
      return false;
   }
   b->cursor = nir_before_instr(&in->instr);
   if (in->intrinsic == nir_intrinsic_image_deref_samples) {
      nir_def_replace(&in->def, nir_imm_int(b, 1));
      return true;
   }

   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   const bool array = nir_intrinsic_image_array(in);
   nir_def *rec = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, element),
                                            .desc_set = var->data.descriptor_set,
                                            .binding = var->data.binding | G9P_BINDING_DESCRIPTOR,
                                            .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_def *word[8];

   /* as uniform loads, which rematerialize_loads() repeats where they are used */
   for (unsigned i = 2; i < 8; i++)
      word[i] = nir_load_ubo(b, 1, 32, rec, nir_imm_int(b, 4 * i), .align_mul = 4,
                             .align_offset = 0, .range_base = 0,
                             .range = sizeof(struct g9p_storage_image));

   nir_def *tbits = word[2], *row_bytes = word[3], *stride = word[4];
   nir_def *w = word[5], *h = word[6], *n = word[7];

   if (in->intrinsic == nir_intrinsic_image_deref_size) {
      nir_def *size[3];
      unsigned k = 0;

      size[k++] = w;
      if (dim != GLSL_SAMPLER_DIM_1D)
         size[k++] = h;
      if (dim == GLSL_SAMPLER_DIM_3D || array)
         size[k++] = dim == GLSL_SAMPLER_DIM_CUBE ? nir_udiv_imm(b, n, 6) : n;
      while (k < in->def.num_components)
         size[k++] = nir_imm_int(b, 1);
      nir_def_replace(&in->def, nir_u2uN(b, nir_vec(b, size, in->def.num_components),
                                         in->def.bit_size));
      return true;
   }

   enum pipe_format fmt = nir_intrinsic_format(in);

   if (fmt == PIPE_FORMAT_NONE)
      fmt = var->data.image.format;
   const struct util_format_description *desc =
      fmt == PIPE_FORMAT_NONE ? NULL : storage_format(fmt);

   if (!desc) {
      *failed = true;
      return false;
   }
   const unsigned bits = util_format_get_blocksizebits(fmt), words = bits / 32;

   nir_def *c = in->src[1].ssa;
   nir_def *x = nir_channel(b, c, 0);
   nir_def *y = dim == GLSL_SAMPLER_DIM_1D ? nir_imm_int(b, 0) : nir_channel(b, c, 1);
   /* layers (3D slices, cube faces): only when there are any, for fewer live values */
   const bool layered = array || dim == GLSL_SAMPLER_DIM_3D || dim == GLSL_SAMPLER_DIM_CUBE;
   nir_def *z = dim == GLSL_SAMPLER_DIM_1D && array ? nir_channel(b, c, 1) : nir_channel(b, c, 2);
   nir_def *inside = nir_iand(b, nir_ult(b, x, w), nir_ult(b, y, h));

   if (layered)
      inside = nir_iand(b, inside, nir_ult(b, z, n));
   nir_def *mask = nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), tbits), -1);
   nir_def *col = nir_ior(b, nir_ishl_imm(b, spread_bits(b, nir_iand(b, x, mask)), 1),
                          nir_ishl(b, nir_iand(b, x, nir_inot(b, mask)), tbits));
   nir_def *row = nir_ior(b, spread_bits(b, nir_iand(b, y, mask)),
                          nir_ishl(b, nir_iand(b, y, nir_inot(b, mask)), tbits));
   nir_def *off = nir_iadd(b, nir_imul_imm(b, col, bits / 8), nir_imul(b, row, row_bytes));
   nir_def *texels = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, element),
                                               .desc_set = var->data.descriptor_set,
                                               .binding = var->data.binding,
                                               .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

   if (layered)
      off = nir_iadd(b, off, nir_imul(b, z, stride));
   /* before the ifs: a phi must come first in the block after one */
   nir_def *zero = nir_imm_int(b, 0);

   if (in->intrinsic == nir_intrinsic_image_deref_atomic ||
       in->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_def *r;

      if (bits != 32 || in->def.bit_size != 32) {
         *failed = true;
         return false;
      }
      /*
       * Outside the view, the first texel with an operand that changes
       * nothing (the result is undefined there): no branch, whose phi would
       * hold a register for the whole program. Exchange has none.
       */
      const nir_atomic_op op = nir_intrinsic_atomic_op(in);
      nir_def *data = in->src[3].ssa, *keep;

      switch (op) {
      case nir_atomic_op_iadd: case nir_atomic_op_ior: case nir_atomic_op_ixor:
      case nir_atomic_op_umax:
         keep = nir_imm_int(b, 0);
         break;
      case nir_atomic_op_iand: case nir_atomic_op_umin:
         keep = nir_imm_int(b, ~0);
         break;
      case nir_atomic_op_imin:
         keep = nir_imm_int(b, INT32_MAX);
         break;
      case nir_atomic_op_imax:
         keep = nir_imm_int(b, INT32_MIN);
         break;
      default:
         keep = NULL;
         break;
      }
      if (in->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         /* storing the compared value back changes nothing */
         r = nir_ssbo_atomic_swap(b, 32, texels, nir_bcsel(b, inside, off, zero), data,
                                  nir_bcsel(b, inside, in->src[4].ssa, data), .atomic_op = op);
      } else if (keep) {
         r = nir_ssbo_atomic(b, 32, texels, nir_bcsel(b, inside, off, zero),
                             nir_bcsel(b, inside, data, keep), .atomic_op = op);
      } else {
         nir_push_if(b, inside);
         r = nir_ssbo_atomic(b, 32, texels, off, data, .atomic_op = op);
         nir_pop_if(b, NULL);
         r = nir_if_phi(b, r, zero);
      }
      nir_def_replace(&in->def, r);
      return true;
   }
   if (in->intrinsic == nir_intrinsic_image_deref_store) {
      nir_def *raw = storage_pack(b, desc, in->src[3].ssa);

      nir_push_if(b, inside);
      for (unsigned i = 0; i < words; i++)
         nir_store_ssbo(b, nir_channel(b, raw, i), texels, nir_iadd_imm(b, off, 4 * i),
                        .write_mask = 1, .align_mul = 4, .align_offset = 0);
      nir_pop_if(b, NULL);
      nir_instr_remove(&in->instr);
      return true;
   }

   /*
    * A load outside reads the first texel and gives 0: no branch, whose phis
    * would hold registers for the whole program
    */
   nir_def *raw[4];

   off = nir_bcsel(b, inside, off, zero);
   for (unsigned i = 0; i < words; i++)
      raw[i] = nir_bcsel(b, inside,
                         nir_load_ssbo(b, 1, 32, texels, nir_iadd_imm(b, off, 4 * i),
                                       .align_mul = 4, .align_offset = 0),
                         zero);

   nir_def *rgba = storage_unpack(b, desc, nir_vec(b, raw, words));

   if (rgba->bit_size != in->def.bit_size)
      rgba = nir_u2uN(b, rgba, in->def.bit_size);
   nir_def_replace(&in->def, nir_trim_vector(b, rgba, in->def.num_components));
   return true;
}

static bool a9_spill_shared(nir_builder *b, nir_intrinsic_instr *in, void *data);

/*
 * A workgroup barrier of a group of more than one task. The tasks of a group
 * run apart, so the barrier the hardware does (a wait for memory) left
 * eglcompute's sums through shared memory wrong from 128 invocations up. As
 * the GLES driver did it, with coherent atomics on a word of the device's
 * counters (G9P_BARRIER_COUNTERS): lane 0 of each task adds 1, whose low byte
 * counts the tasks in. The last one adds 256 - tasks, which sets the count
 * back to 0 and advances the generation above it, and the others wait for the
 * generation to change. A task's lanes run in step, so they wait with their
 * lane 0. One word, so that the barrier keeps few registers. Words by
 * workgroup modulo G9P_BARRIER_SLOTS: so many groups are never resident at
 * once.
 */
static bool
lower_task_barrier(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned *tasks = data;

   if (intr->intrinsic != nir_intrinsic_barrier ||
       nir_intrinsic_execution_scope(intr) != SCOPE_WORKGROUP)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *index = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0),
                                              .desc_set = G9P_BARRIER_COUNTERS, .binding = 0,
                                              .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_def *lane0 = nir_ieq_imm(b, nir_iand_imm(b, nir_load_local_invocation_index(b), 31), 0);

   nir_push_if(b, lane0);
   {
      nir_def *id = nir_load_workgroup_id(b);
      nir_def *groups = nir_load_num_workgroups(b);
      nir_def *flat = nir_iadd(b, nir_channel(b, id, 0),
                               nir_imul(b, nir_channel(b, groups, 0),
                                        nir_iadd(b, nir_channel(b, id, 1),
                                                 nir_imul(b, nir_channel(b, groups, 1),
                                                          nir_channel(b, id, 2)))));
      nir_def *word = nir_ishl_imm(b, nir_iand_imm(b, flat, G9P_BARRIER_SLOTS - 1), 2);
      nir_def *old = nir_ssbo_atomic(b, 32, index, word, nir_imm_int(b, 1),
                                     .atomic_op = nir_atomic_op_iadd);

      nir_push_if(b, nir_ieq_imm(b, nir_iand_imm(b, old, 0xff), *tasks - 1));
      {
         nir_ssbo_atomic(b, 32, index, word, nir_imm_int(b, 256 - *tasks),
                         .atomic_op = nir_atomic_op_iadd);
      }
      nir_push_else(b, NULL);
      {
         nir_def *generation = nir_ushr_imm(b, old, 8);
         nir_loop *loop = nir_push_loop(b);
         {
            nir_def *now = nir_ssbo_atomic(b, 32, index, word, nir_imm_int(b, 0),
                                           .atomic_op = nir_atomic_op_iadd);

            nir_break_if(b, nir_ine(b, nir_ushr_imm(b, now, 8), generation));
         }
         nir_pop_loop(b, loop);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
   /* the memory the other tasks wrote before the barrier, after it */
   nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_intrinsic_memory_modes(intr));
   return true;
}

/*
 * A10: the same with at most @bank1 registers in bank 1, the kernel record's register field;
 * the values past them in bank 0, which the kick's DOUTU temps (out->num_regs) allocate.
 * out->a9_bank1_regs: the bank-1 count.
 */
bool
g9p_compile_compute_bank0(nir_shader *nir, struct g9p_shader *out, bool robust, void *mem_ctx,
                          unsigned bank1)
{
   bool ok;

   g9p_bank1_cap = bank1;
   ok = g9p_compile_compute(nir, out, robust, mem_ctx);
   g9p_bank1_cap = 0;
   return ok;
}

bool
g9p_compile_compute(nir_shader *nir, struct g9p_shader *out, bool robust, void *mem_ctx)
{
   const nir_lower_compute_system_values_options csv = {
      .lower_cs_local_id_to_index = true,
      .global_id_is_32bit = true,
   };

   memset(out, 0, sizeof(*out));
   lower_front(nir, robust);
   {
      bool failed = false;

      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_storage_image, nir_metadata_none,
               &failed);
      if (failed)
         return g9p_fail(out, "a storage image access without a format of RGBA channels of 8, 16 "
                              "or 32 bits, or of an image array by a computed index");
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_image, NULL);
   }
   /*
    * Atomics on shared variables: the A10 has none for its shared memory, so such a
    * shader keeps its shared variables in memory, a region per workgroup, where the
    * storage-buffer atomics work (a9_spill_shared(), as the A9's go past its size)
    */
   {
      bool shared_atomics = false;

      nir_foreach_function_impl (impl, nir)
         nir_foreach_block (block, impl)
            nir_foreach_instr (instr, block)
               if (instr->type == nir_instr_type_intrinsic &&
                   (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_shared_atomic ||
                    nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_shared_atomic_swap))
                  shared_atomics = true;
      if (shared_atomics && nir->info.shared_size) {
         out->shared_spill_stride = ALIGN_POT(nir->info.shared_size, 64);
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, a9_spill_shared, nir_metadata_control_flow,
                  &out->shared_spill_stride);
         nir->info.shared_size = 0;
      }
   }
   {
      const unsigned threads = nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                               nir->info.workgroup_size[2];
      unsigned tasks = DIV_ROUND_UP(threads, 32);

      if (tasks > 1 && !getenv("G9P_NO_TASK_BARRIER"))
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_task_barrier, nir_metadata_none, &tasks);
   }
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv);

   nir_shader *saved_nir = nir_shader_clone(mem_ctx, nir);
   const struct g9p_shader saved = *out;

   if (compile_back(nir, out, MESA_SHADER_COMPUTE, NULL, 0, false, false, mem_ctx, false, false))
      return true;
   if (!saved_nir)
      return false;

   /* Retry high-pressure A10 compute shaders using CFG liveness, targeted
    * low-register parking, full retry budget, load rematerialization, and
    * unscheduled emission order. */
   static const struct {
      bool repeat_loads;
      bool pressure;
      bool apple_budget;
      bool no_schedule;
   } retries[] = {
      { false, true, false, false },
      { false, true, true, false },
      { true, true, true, false },
      { true, true, true, true },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(retries); i++) {
      nir_shader *n = (i + 1 < ARRAY_SIZE(retries)) ? nir_shader_clone(mem_ctx, saved_nir) : saved_nir;
      if (!n)
         return false;
      *out = saved;
      g9p_no_schedule = retries[i].no_schedule;
      const bool ok = compile_back(n, out, MESA_SHADER_COMPUTE, NULL, 0,
                                   retries[i].repeat_loads, false, mem_ctx,
                                   retries[i].pressure, retries[i].apple_budget);
      g9p_no_schedule = false;
      if (ok)
         return true;
   }
   return false;
}
#include "g9p_a9_compute.h"
/*
 * The fragment position as a varying: window coordinates from gl_Position
 * and the viewport (G9P_VIEWPORT buffer), written to varying @slot
 */
static void
add_frag_coord_output(nir_shader *nir, unsigned slot, bool point_coord)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *pos = nir_find_variable_with_location(nir, nir_var_shader_out,
                                                       VARYING_SLOT_POS);
   nir_variable *out;
   nir_builder b;
   nir_def *p, *vp[6], *inv_w, *index;

   if (!pos)
      return;
   out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "g9p_frag_coord");
   out->data.location = VARYING_SLOT_VAR0 + slot;
   out->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

   b = nir_builder_at(nir_after_impl(impl));
   p = nir_load_var(&b, pos);
   index = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                     .desc_set = G9P_VIEWPORT, .binding = 0,
                                     .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   for (unsigned i = 0; i < 6; i++)
      vp[i] = nir_load_ubo(&b, 1, 32, index, nir_imm_int(&b, 4 * i), .align_mul = 4,
                           .range = ~0);
   inv_w = nir_frcp(&b, nir_channel(&b, p, 3));
   nir_store_var(&b, out,
                 nir_vec4(&b,
                          nir_ffma(&b, nir_fmul(&b, nir_channel(&b, p, 0), inv_w), vp[0], vp[1]),
                          nir_ffma(&b, nir_fmul(&b, nir_channel(&b, p, 1), inv_w), vp[2], vp[3]),
                          nir_ffma(&b, nir_fmul(&b, nir_channel(&b, p, 2), inv_w), vp[4], vp[5]),
                          inv_w),
                 0xf);
   /* the varying gl_PointCoord takes (emit_point_coord()): any value */
   if (point_coord) {
      nir_variable *pc = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(),
                                             "g9p_point_coord");

      pc->data.location = VARYING_SLOT_VAR0 + slot + 1;
      pc->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      nir_store_var(&b, pc, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
   }
}

unsigned
g9p_frag_coord_slot(const nir_shader *vs)
{
   unsigned slot = 0;

   nir_foreach_variable_with_modes(var, vs, nir_var_shader_out) {
      if (var->data.location >= VARYING_SLOT_VAR0)
         slot = MAX2(slot, var->data.location - VARYING_SLOT_VAR0 +
                              glsl_count_attribute_slots(var->type, false));
   }
   return MIN2(slot, G9P_MAX_VARYINGS - 1);
}

/* A half float's bits (in a 32-bit value) as a 32-bit float, in integer code */
static nir_def *
half_to_f32(nir_builder *b, nir_def *h)
{
   nir_def *magnitude = nir_iand_imm(b, h, 0x7fff);
   nir_def *shifted = nir_ishl_imm(b, magnitude, 13);
   /* exponent 31: inf and NaN; exponent 0: zero and subnormals */
   nir_def *bits = nir_bcsel(b, nir_uge_imm(b, magnitude, 0x7c00), nir_ior_imm(b, shifted, 0x7f800000),
                             nir_iadd_imm(b, shifted, 0x38000000));

   bits = nir_bcsel(b, nir_ult_imm(b, magnitude, 0x400),
                    nir_fmul_imm(b, nir_u2f32(b, magnitude), 1.0f / (1 << 24)), bits);
   return nir_ior(b, bits, nir_ishl_imm(b, nir_iand_imm(b, h, 0x8000), 16));
}

/* A 32-bit float as a half float's bits, rounded to nearest, in integer code */
static nir_def *
f32_to_half(nir_builder *b, nir_def *f)
{
   nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, f, 16), 0x8000);
   nir_def *abs = nir_iand_imm(b, f, 0x7fffffff);
   nir_def *normal = nir_ushr_imm(b, nir_iadd_imm(b, abs, 0x1000 - 0x38000000), 13);
   nir_def *shift = nir_isub(b, nir_imm_int(b, 126), nir_ushr_imm(b, abs, 23));
   nir_def *mantissa = nir_ior_imm(b, nir_iand_imm(b, abs, 0x7fffff), 0x800000);
   nir_def *rounded = nir_iadd(b, mantissa, nir_ishl(b, nir_imm_int(b, 1), nir_iadd_imm(b, shift, -1)));
   nir_def *subnormal = nir_ushr(b, rounded, shift);
   nir_def *v = nir_bcsel(b, nir_uge_imm(b, abs, 0x38800000), normal,
                          nir_bcsel(b, nir_uge_imm(b, abs, 0x33000000), subnormal, nir_imm_int(b, 0)));

   v = nir_bcsel(b, nir_uge_imm(b, abs, 0x47800000), nir_imm_int(b, 0x7c00), v);
   v = nir_bcsel(b, nir_ult(b, nir_imm_int(b, 0x7f800000), abs), nir_imm_int(b, 0x7e00), v);
   return nir_ior(b, sign, nir_iand_imm(b, v, 0x7fff));
}

/* packHalf2x16(), unpackHalf2x16(): no 16-bit values here */
static bool
lower_half_packing(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);

   if (alu->op != nir_op_pack_half_2x16 && alu->op != nir_op_unpack_half_2x16)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);

   if (alu->op == nir_op_pack_half_2x16) {
      if (data) {
         nir_def_replace(&alu->def, nir_pack_half_2x16_split(b, nir_channel(b, src, 0),
                                                            nir_channel(b, src, 1)));
         return true;
      }
      nir_def_replace(&alu->def, nir_ior(b, f32_to_half(b, nir_channel(b, src, 0)),
                                         nir_ishl_imm(b, f32_to_half(b, nir_channel(b, src, 1)), 16)));
   } else {
      nir_def_replace(&alu->def, nir_vec2(b, half_to_f32(b, nir_iand_imm(b, src, 0xffff)),
                                          half_to_f32(b, nir_ushr_imm(b, src, 16))));
   }
   return true;
}

/*
 * Attributes of formats with channels other than 32 bits: their packed
 * words (a 32-bit load each), unpacked to the components the shader reads
 * (nir_format_unpack_rgba() fills missing ones with 0, 0, 0, 1). Attributes without a buffer read 0, 0, 0, 1,
 * GL's value for a disabled array (Zink binds none for Qt Quick's _qt_order).
 */
static bool
lower_attrib_format(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct g9p_vertex_attrib *attribs = data;
   const struct util_format_description *desc;
   nir_def *packed, *rgba, *comps[4];
   nir_io_semantics sem;
   unsigned loc;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   sem = nir_intrinsic_io_semantics(intr);
   loc = sem.location - VERT_ATTRIB_GENERIC0;
   if (loc >= G9P_MAX_ATTRIBS)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   if (!attribs[loc].present) {
      for (unsigned i = 0; i < intr->def.num_components; i++) {
         const bool w = nir_intrinsic_component(intr) + i == 3;
         const bool is_int = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) !=
                             nir_type_float;

         comps[i] = w ? (is_int ? nir_imm_int(b, 1) : nir_imm_float(b, 1.0f)) : nir_imm_int(b, 0);
      }
      nir_def_replace(&intr->def, nir_vec(b, comps, intr->def.num_components));
      return true;
   }
   desc = util_format_description(attribs[loc].format);
   if (!desc)
      return false;
   if (desc->channel[0].size == 32) {
      /* fewer channels than the shader reads (a vec3 position): GL's 0, 0, 0, 1 */
      const unsigned first = nir_intrinsic_component(intr);
      const unsigned wanted = intr->def.num_components;
      const bool is_int = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) !=
                          nir_type_float;
      nir_def *load;

      if (first + wanted <= desc->nr_channels)
         return false;
      load = first < desc->nr_channels
                ? nir_load_input(b, desc->nr_channels - first, 32, intr->src[0].ssa,
                                 .base = nir_intrinsic_base(intr),
                                 .range = nir_intrinsic_range(intr), .component = first,
                                 .dest_type = nir_intrinsic_dest_type(intr), .io_semantics = sem)
                : NULL;
      for (unsigned i = 0; i < wanted; i++) {
         const unsigned k = first + i;

         comps[i] = k < desc->nr_channels ? nir_channel(b, load, i)
                    : k == 3 ? (is_int ? nir_imm_int(b, 1) : nir_imm_float(b, 1.0f))
                             : nir_imm_int(b, 0);
      }
      nir_def_replace(&intr->def, nir_vec(b, comps, wanted));
      return true;
   }

   /* an attribute off a word boundary: the words around it (emit_input aligns) */
   const unsigned shift = (attribs[loc].offset % 4) * 8;
   const unsigned words = DIV_ROUND_UP(desc->block.bits, 32);

   packed = nir_load_input(b, DIV_ROUND_UP(desc->block.bits + shift, 32), 32, intr->src[0].ssa,
                           .base = nir_intrinsic_base(intr),
                           .range = nir_intrinsic_range(intr), .component = 0,
                           .dest_type = nir_type_uint32, .io_semantics = sem);
   if (shift) {
      for (unsigned i = 0; i < words; i++) {
         comps[i] = nir_ushr_imm(b, nir_channel(b, packed, i), shift);
         if (i + 1 < packed->num_components)
            comps[i] = nir_ior(b, comps[i],
                               nir_ishl_imm(b, nir_channel(b, packed, i + 1), 32 - shift));
      }
      packed = nir_vec(b, comps, words);
   }
   if (desc->channel[0].type == UTIL_FORMAT_TYPE_FLOAT && desc->channel[0].size == 16) {
      /* half floats, in 32-bit code: no 16-bit values here */
      nir_def *value[4] = { nir_imm_float(b, 0), nir_imm_float(b, 0), nir_imm_float(b, 0), nir_imm_float(b, 1) };

      for (unsigned c = 0; c < desc->nr_channels; c++) {
         nir_def *word = nir_channel(b, packed, c / 2);
         nir_def *h = c & 1 ? nir_ushr_imm(b, word, 16) : nir_iand_imm(b, word, 0xffff);
         value[c] = half_to_f32(b, h);
      }
      rgba = nir_vec(b, value, 4);
   } else {
      rgba = nir_format_unpack_rgba(b, packed, attribs[loc].format);
   }
   nir_def_replace(&intr->def, nir_channels(b, rgba, nir_component_mask(intr->def.num_components)
                                                        << nir_intrinsic_component(intr)));
   return true;
}

/*
 * Transform feedback: each captured output is also stored, one word at a
 * time (PR #6's A9 form; Apple's vertex stores are ours, offline
 * xfb1/xfb2.metal), at the slot's address + (instance x vertices + vertex
 * index) x stride + offset.
 */
struct lower_xfb_state {
   nir_def *index, *mask;
};

static bool
lower_xfb_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct lower_xfb_state *st = data;
   nir_io_xfb xfb;
   bool progress = false;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   xfb = nir_intrinsic_io_xfb(intr);
   b->cursor = nir_before_instr(&intr->instr);
   for (unsigned i = 0; i < 4; i++) {
      for (unsigned c = 0; c < xfb.out[i].num_components; c++) {
         const unsigned buffer = xfb.out[i].buffer;
         nir_def *record = nir_iand(
            b, nir_imul_imm(b, st->index, b->shader->xfb_info->buffers[buffer].stride), st->mask);

         nir_store_ssbo(b, nir_channel(b, intr->src[0].ssa, i + c - nir_intrinsic_component(intr)),
                        nir_vulkan_resource_index(b, 1, 32, nir_imm_int(b, 0), .desc_set = G9P_XFB,
                                                  .binding = buffer),
                        nir_iadd_imm(b, record, 4 * (xfb.out[i].offset + c)), .write_mask = 1,
                        .align_mul = 4);
         progress = true;
      }
   }
   return progress;
}

static void
lower_xfb(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   struct lower_xfb_state st = { 0 };

   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_io_add_intrinsic_xfb_info);
   st.index = nir_iadd(&b, nir_imul(&b, nir_load_instance_id(&b),
                                    nir_load_xfb_address(&b, 32, .base = G9P_XFB_NUM_VERTICES)),
                       nir_load_vertex_id(&b));
   st.mask = nir_load_xfb_address(&b, 32, .base = G9P_XFB_MASK);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_xfb_store, nir_metadata_control_flow, &st);
}

/*
 * A per-instance attribute: its element computed in the shader, firstInstance +
 * instance / divisor (Vulkan's; divisor 0: firstInstance's for every instance)
 */
static bool
lower_attrib_divisor(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct g9p_vertex_attrib *attribs = data;
   nir_io_semantics sem;
   unsigned loc;

   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;
   sem = nir_intrinsic_io_semantics(intr);
   loc = sem.location - VERT_ATTRIB_GENERIC0;
   if (loc >= G9P_MAX_ATTRIBS || !attribs[loc].present || !attribs[loc].per_instance ||
       (getenv("G9P_OLD_INSTANCE_ATTRIB") && attribs[loc].divisor < 2))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *element = nir_load_base_instance(b);

   if (attribs[loc].divisor)
      element = nir_iadd(b, element, nir_udiv_imm(b, nir_load_instance_id(b),
                                                  attribs[loc].divisor));
   nir_def_replace(&intr->def,
                   nir_load_per_vertex_input(b, intr->def.num_components, intr->def.bit_size,
                                             element,
                                             intr->src[0].ssa, .base = nir_intrinsic_base(intr),
                                             .component = nir_intrinsic_component(intr),
                                             .dest_type = nir_intrinsic_dest_type(intr),
                                             .io_semantics = sem));
   return true;
}

static bool g9p_compile_vertex_attempts(nir_shader *nir, const struct g9p_vertex_attrib *attribs,
                                        bool point_size, struct g9p_shader *out, void *mem_ctx);

bool
g9p_compile_vertex(nir_shader *nir, const struct g9p_vertex_attrib *attribs,
                   int frag_coord_slot, bool point_coord, struct g9p_shader *out,
                   bool point_size, bool robust, void *mem_ctx)
{
   memset(out, 0, sizeof(*out));
   /*
    * gl_Layer and gl_ViewportIndex: one layer and one viewport only, so the writes go
    * (vk_meta's rectangle shader writes layer 0)
    */
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == VARYING_SLOT_LAYER ||
          var->data.location == VARYING_SLOT_VIEWPORT)
         var->data.mode = nir_var_shader_temp;
   }
   NIR_PASS(_, nir, nir_fixup_deref_modes);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   lower_front(nir, robust);
   if (frag_coord_slot >= 0)
      add_frag_coord_output(nir, frag_coord_slot, point_coord);
   lower_io(nir);
   if (nir->xfb_info && nir->xfb_info->buffers_written)
      lower_xfb(nir);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_attrib_format,
            nir_metadata_control_flow, (void *)attribs);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_attrib_divisor,
            nir_metadata_control_flow, (void *)attribs);
   /*
    * Twice: attribute loads kept together (one wait for them, flush_loads()) and moved to
    * their uses; the one in fewer registers, together on a tie (the aquarium's fish shader:
    * 32 registers moved, 59 together; others the other way round)
    */
   /*
    * One scalar attribute component or none (SSBO-driven meshes): moving them changes
    * nothing, compile once. Counted in components: before scalarization a vec4
    * load_input is four registers, which moving can still spread out.
    */
   unsigned num_input_comps = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_input)
               num_input_comps += nir_instr_as_intrinsic(instr)->num_components;
         }
      }
   }
   if (!getenv("G9P_MOVE_INPUTS") && num_input_comps <= 1) {
      const bool saved_move_inputs = g9p_move_inputs;
      g9p_move_inputs = false;
      const bool ok = g9p_compile_vertex_attempts(nir, attribs, point_size, out, mem_ctx);
      g9p_move_inputs = saved_move_inputs;
      return ok;
   }
   if (!getenv("G9P_MOVE_INPUTS")) {
      nir_shader *moved = nir_shader_clone(mem_ctx, nir);
      struct g9p_shader together_out = *out;
      bool together_ok;

      g9p_move_inputs = false;
      together_ok = g9p_compile_vertex_attempts(nir, attribs, point_size, &together_out, mem_ctx);
      g9p_move_inputs = true;
      const bool moved_ok = g9p_compile_vertex_attempts(moved, attribs, point_size, out, mem_ctx);

      g9p_move_inputs = false;
      if (together_ok && (!moved_ok || together_out.num_regs <= out->num_regs))
         *out = together_out;
      return together_ok || moved_ok;
   }
   g9p_move_inputs = true;
   const bool ok = g9p_compile_vertex_attempts(nir, attribs, point_size, out, mem_ctx);

   g9p_move_inputs = false;
   return ok;
}

static bool
g9p_compile_vertex_attempts(nir_shader *nir, const struct g9p_vertex_attrib *attribs,
                            bool point_size, struct g9p_shader *out, void *mem_ctx)
{
   /* out of registers: again with a value's loads repeated, not kept live */
   nir_shader *attempt[3];

   for (unsigned i = 0; i < 3; i++)
      attempt[i] = nir_shader_clone(mem_ctx, nir);
   /*
    * every attempt within r0-r31 first, then the same with values parked in r32-r63, then
    * above: the fewer registers, the more instances run at once
    */
   for (unsigned homes = 0; homes < 3; homes++) {
      g9p_no_homes = !homes;
      g9p_max_homes = homes == 1 ? 32 : 92;
      /*
       * On A10, vertex shaders above 64 registers force 4 * allocated > 256
       * register-instances (since VDM MAX_INSTANCES < 4 hangs), which stalls
       * and hangs the geometry pipeline. Before spilling into r64..r123
       * (homes == 2), retry within r0..r63 (homes == 1) using CFG liveness,
       * dead decl_reg expiration, and home recoloring (pressure = true).
       */
      const unsigned max_pass = homes >= 1 ? 2 : 1;
      for (unsigned pass = 0; pass < max_pass; pass++) {
         const bool pressure = pass > 0;
         for (unsigned i = 0; i < 3; i++) {
            nir_shader *n = nir_shader_clone(mem_ctx, attempt[i]);

            g9p_no_schedule = i == 2;
            if (compile_back(n, out, MESA_SHADER_VERTEX, attribs, 0, i > 0, point_size, mem_ctx, pressure, false)) {
               g9p_no_schedule = g9p_no_homes = false;
               g9p_max_homes = 92;
               return true;
            }
         }
      }
   }
   g9p_no_schedule = g9p_no_homes = false;
   g9p_max_homes = 92;
   return false;
}

/*
 * A shader that writes its depth: its discards at the top level as one
 * demote_if at the end, whose condition masks the depth write in the
 * epilogue instead of a discard instruction (see generate())
 */
static bool
discards_to_end(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_def *cond = NULL;
   nir_builder b;

   if (!writes_frag_depth(nir))
      return nir_no_progress(impl);
   b = nir_builder_at(nir_after_impl(impl));
   nir_foreach_block_safe(block, impl) {
      if (block->cf_node.parent->type != nir_cf_node_function)
         continue;
      nir_foreach_instr_safe(instr, block) {
         nir_intrinsic_instr *intr;
         nir_def *c;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_demote && intr->intrinsic != nir_intrinsic_terminate &&
             intr->intrinsic != nir_intrinsic_demote_if && intr->intrinsic != nir_intrinsic_terminate_if)
            continue;
         c = intr->intrinsic == nir_intrinsic_demote_if || intr->intrinsic == nir_intrinsic_terminate_if
                ? intr->src[0].ssa
                : nir_imm_true(&b);
         cond = cond ? nir_ior(&b, cond, c) : c;
         nir_instr_remove(instr);
      }
   }
   if (!cond)
      return nir_no_progress(impl);
   nir_demote_if(&b, cond);
   return nir_progress(true, impl, nir_metadata_none);
}

/*
 * `if (c) discard;` (an if with only a demote/terminate in its then-branch
 * and an empty else) to demote_if(c)/terminate_if(c), which compile to a
 * compare and `6004`
 */
static bool
discards_to_if(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool progress = false;

   nir_foreach_block_safe(block, impl) {
      nir_if *nif = nir_block_get_following_if(block);
      nir_block *then_block;
      nir_intrinsic_instr *intr;
      nir_builder b;

      if (!nif || !exec_list_is_singular(&nif->then_list) ||
          !nir_cf_list_is_empty_block(&nif->else_list))
         continue;
      then_block = nir_if_first_then_block(nif);
      if (exec_list_length(&then_block->instr_list) != 1)
         continue;
      if (nir_block_first_instr(then_block)->type != nir_instr_type_intrinsic)
         continue;
      intr = nir_instr_as_intrinsic(nir_block_first_instr(then_block));
      if (intr->intrinsic != nir_intrinsic_demote && intr->intrinsic != nir_intrinsic_terminate)
         continue;
      b = nir_builder_at(nir_before_cf_node(&nif->cf_node));
      if (intr->intrinsic == nir_intrinsic_demote)
         nir_demote_if(&b, nif->condition.ssa);
      else
         nir_terminate_if(&b, nif->condition.ssa);
      nir_cf_node_remove(&nif->cf_node);
      progress = true;
   }
   return nir_progress(progress, impl, nir_metadata_none);
}

/*
 * Discards left inside control flow (nested, or with more around them):
 * each sets a flag instead, and one discard_if on it ends the shader. The
 * shader runs on for such pixels, which only matters for side effects
 * (none in the shaders seen so far). A shader with more than one discard
 * folds every one of them into the flag: two hardware discards in a shader
 * kill pixels where neither condition holds (measured: an opaque,
 * depth-tested draw whose shader had a uniform's discard and a texture's,
 * neither taken, lost about 90% of its pixels in random tiles; either one
 * alone drew every pixel).
 */
static bool
discards_to_flag(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *flag = NULL;
   unsigned num_discards = 0;
   nir_builder b;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_demote ||
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_terminate ||
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_demote_if ||
              nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_terminate_if))
            num_discards++;
      }
   }
   nir_foreach_block_safe(block, impl) {
      if (block->cf_node.parent->type == nir_cf_node_function && num_discards < 2)
         continue;
      nir_foreach_instr_safe(instr, block) {
         nir_intrinsic_instr *intr;
         nir_def *cond;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_demote &&
             intr->intrinsic != nir_intrinsic_terminate &&
             intr->intrinsic != nir_intrinsic_demote_if &&
             intr->intrinsic != nir_intrinsic_terminate_if)
            continue;
         if (!flag) {
            flag = nir_local_variable_create(impl, glsl_bool_type(), "discarded");
            b = nir_builder_at(nir_before_impl(impl));
            nir_store_var(&b, flag, nir_imm_false(&b), 1);
         }
         b = nir_builder_at(nir_before_instr(instr));
         cond = intr->intrinsic == nir_intrinsic_demote ||
                      intr->intrinsic == nir_intrinsic_terminate
                   ? nir_imm_true(&b)
                   : nir_ior(&b, nir_load_var(&b, flag), intr->src[0].ssa);
         nir_store_var(&b, flag, cond, 1);
         nir_instr_remove(instr);
      }
   }
   if (!flag)
      return nir_no_progress(impl);
   b = nir_builder_at(nir_after_impl(impl));
   nir_demote_if(&b, nir_load_var(&b, flag));
   return nir_progress(true, impl, nir_metadata_none);
}

/*
 * Discards of a shader that reads the tile (blending): each colour output
 * keeps the tile's value where the pixel is discarded, instead of a
 * hardware discard. Hyprland's border shader (blending, discarding inside
 * the window) lost its border in random 32x32 tiles with the hardware
 * discard in the translucent pass, while the same draw alone (vk-tri) was
 * right. A discarded pixel writes nothing wherever the discard is, so
 * the outputs are stored at the end, selected on all discard conditions.
 * Needs every discard and colour store outside control flow (after
 * discards_to_if and discards_to_flag); otherwise the hardware discard
 * stays.
 */
static bool
discards_to_select(nir_shader *nir, bool zero)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_intrinsic_instr *discards[16], *stores[32], *writes[32];
   unsigned num_discards = 0, num_stores = 0, num_writes = 0;
   nir_def *cond = NULL;
   nir_builder b;

   nir_foreach_block(block, impl) {
      const bool top = block->cf_node.parent->type == nir_cf_node_function;

      nir_foreach_instr(instr, block) {
         nir_intrinsic_instr *intr;

         if (instr->type != nir_instr_type_intrinsic)
            continue;
         intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_demote:
         case nir_intrinsic_terminate:
         case nir_intrinsic_demote_if:
         case nir_intrinsic_terminate_if:
            if (!top || num_discards == ARRAY_SIZE(discards))
               return nir_no_progress(impl);
            discards[num_discards++] = intr;
            break;
         case nir_intrinsic_store_output:
            if (!top || num_stores == ARRAY_SIZE(stores) ||
                nir_intrinsic_io_semantics(intr).location < FRAG_RESULT_DATA0 ||
                intr->src[0].ssa->bit_size != 32)
               return nir_no_progress(impl);
            stores[num_stores++] = intr;
            break;
         case nir_intrinsic_store_ssbo:
            /* a target past what a pixel holds (lower_overflow_target()) */
            if (!top || num_writes == ARRAY_SIZE(writes))
               return nir_no_progress(impl);
            writes[num_writes++] = intr;
            break;
         default:
            break;
         }
      }
   }
   if (!num_discards || !num_stores)
      return nir_no_progress(impl);

   b = nir_builder_at(nir_after_impl(impl));
   for (unsigned i = 0; i < num_discards; i++) {
      nir_intrinsic_instr *intr = discards[i];
      nir_def *c = intr->intrinsic == nir_intrinsic_demote_if ||
                         intr->intrinsic == nir_intrinsic_terminate_if
                      ? intr->src[0].ssa
                      : nir_imm_true(&b);

      cond = cond ? nir_ior(&b, cond, c) : c;
      nir_instr_remove(&intr->instr);
   }
   for (unsigned i = 0; i < num_stores; i++) {
      nir_intrinsic_instr *st = stores[i];
      nir_io_semantics sem = nir_intrinsic_io_semantics(st);
      nir_def *value = st->src[0].ssa;
      nir_def *fb;

      sem.fb_fetch_output = 1;
      /* native source-over: transparent black keeps the tile's colour */
      fb = zero ? nir_imm_zero(&b, value->num_components, 32)
                : nir_load_output(&b, value->num_components, 32, nir_imm_int(&b, 0),
                                  .base = nir_intrinsic_base(st),
                                  .component = nir_intrinsic_component(st),
                                  .dest_type = nir_type_float32, .io_semantics = sem);
      nir_store_output(&b, nir_bcsel(&b, cond, fb, value), nir_imm_int(&b, 0),
                       .base = nir_intrinsic_base(st),
                       .write_mask = nir_intrinsic_write_mask(st),
                       .component = nir_intrinsic_component(st),
                       .src_type = nir_intrinsic_src_type(st),
                       .io_semantics = nir_intrinsic_io_semantics(st));
      nir_instr_remove(&st->instr);
   }
   /* a discarded pixel writes no memory either: those stores at the end, where it is kept */
   if (num_writes) {
      nir_push_if(&b, nir_inot(&b, cond));
      for (unsigned i = 0; i < num_writes; i++) {
         nir_instr_remove(&writes[i]->instr);
         nir_builder_instr_insert(&b, &writes[i]->instr);
      }
      nir_pop_if(&b, NULL);
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/*
 * Premultiplied source-over on all four channels of a colour attachment
 * (Hyprland's and Zink's usual blend): done natively at the end
 */
/* The dynamic blend constants of nir_lower_blend: a buffer the draw uploads */
static bool
lower_blend_constant(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned c;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_blend_const_color_r_float: c = 0; break;
   case nir_intrinsic_load_blend_const_color_g_float: c = 1; break;
   case nir_intrinsic_load_blend_const_color_b_float: c = 2; break;
   case nir_intrinsic_load_blend_const_color_a_float: c = 3; break;
   default: return false;
   }
   b->cursor = nir_before_instr(&intr->instr);

   nir_def *index = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0),
                                              .desc_set = G9P_BLEND_CONSTANTS, .binding = 0,
                                              .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);

   nir_def_replace(&intr->def,
                   nir_load_ubo(b, 1, 32, index, nir_imm_int(b, 4 * c), .align_mul = 4,
                                .range = ~0));
   return true;
}

/*
 * A blend Apple's appended sequences do (g9p_blend()): the same on colour and
 * alpha with every channel written, or any alpha with a mask of R, G and B
 * (@keep_alpha), as Zink's for an RGB surface
 */
static enum g9p_blend
native_blend_kind(const nir_lower_blend_options *blend, bool *keep_alpha)
{
   const nir_lower_blend_rt *rt = &blend->rt[0];
   const nir_lower_blend_channel *c = &rt->rgb, *a = &rt->alpha;
   static const struct {
      enum pipe_blendfactor src, dst;
      enum g9p_blend kind;
   } table[] = {
      { PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_INV_SRC_ALPHA, G9P_BLEND_SRC_OVER },
      { PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_INV_SRC_ALPHA, G9P_BLEND_ALPHA },
      { PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ONE, G9P_BLEND_ADD },
      { PIPE_BLENDFACTOR_SRC_ALPHA, PIPE_BLENDFACTOR_ONE, G9P_BLEND_ADD_ALPHA },
      { PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO, G9P_BLEND_REPLACE },
   };

   *keep_alpha = rt->colormask == 0x7 && !getenv("G9P_NO_NATIVE_MASK");
   if (blend->logicop_enable || (rt->colormask != 0xf && !*keep_alpha) ||
       c->func != PIPE_BLEND_ADD ||
       (!*keep_alpha && (a->func != PIPE_BLEND_ADD || c->src_factor != a->src_factor ||
                         c->dst_factor != a->dst_factor)))
      return G9P_BLEND_NONE;
   for (unsigned i = 0; i < ARRAY_SIZE(table); i++) {
      if (c->src_factor == table[i].src && c->dst_factor == table[i].dst &&
          (table[i].kind != G9P_BLEND_REPLACE || *keep_alpha) &&
          (table[i].kind == G9P_BLEND_SRC_OVER || !getenv("G9P_NO_NATIVE_ADD")))
         return table[i].kind;
   }
   return G9P_BLEND_NONE;
}

/*
 * texelFetch of a 2D texture (Zink's blits): an explicit-level sample at
 * the texel's centre, (i + 0.5) / size, which reads that texel alone with
 * nearest and linear filtering. The size is the base level's (txs), right
 * for the single-level views blits read.
 */
/* Centroid: renders have one sample, at the pixel's centre */
static bool
lower_centroid(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_interp_deref_at_centroid)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_deref(b, nir_src_as_deref(intr->src[0])));
   return true;
}

/*
 * Flat and noperspective inputs, by varying: NIR's loads do not say (they are
 * load_input, without a barycentric whose mode perspective() could read)
 */
static void
find_flat_varyings(nir_shader *nir, struct g9p_shader *out)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in) {
      if ((var->data.interpolation != INTERP_MODE_FLAT &&
           var->data.interpolation != INTERP_MODE_NOPERSPECTIVE) ||
          var->data.location < VARYING_SLOT_VAR0)
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      const unsigned slots = glsl_count_attribute_slots(var->type, false);

      for (unsigned i = first; i < MIN2(first + slots, G9P_MAX_VARYINGS); i++) {
         if (var->data.interpolation == INTERP_MODE_FLAT)
            out->varying_flat[i] = true;
         else
            out->varying_linear[i] = true;
      }
   }
}

static bool
layer_id_zero(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_layer_id)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int(b, 0));
   return true;
}

bool
g9p_compile_fragment(nir_shader *nir, unsigned frag_coord_slot,
                     const nir_lower_blend_options *blend, const struct g9p_coverage *coverage,
                     const struct g9p_target targets[G9P_MAX_TARGETS], bool zs_attachment,
                     struct g9p_shader *out, void *mem_ctx)
{
   /* Targets past what a pixel holds are no part of its output */
   struct g9p_target live[G9P_MAX_TARGETS];
   {
      enum g9p_output outputs[8] = { 0 };
      unsigned present = 0;

      for (unsigned t = 0; t < G9P_MAX_TARGETS; t++) {
         live[t] = targets[t];
         outputs[t] = targets[t].output;
         present |= targets[t].present ? BITFIELD_BIT(t) : 0;
      }
      const unsigned overflow = g9p_overflow_targets(outputs, present);

      u_foreach_bit (t, overflow) {
         live[t].present = false;
         live[t].overflow = true;
      }
      targets = live;
   }
   memset(out, 0, sizeof(*out));
   memcpy(out->targets, targets, sizeof(out->targets));
   /* one layer only: gl_Layer reads 0 (vk_meta's blit shaders read it) */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, layer_id_zero, nir_metadata_control_flow, NULL);
   out->output = targets[0].output;
   out->output_int = targets[0].integer;
   out->output_float = targets[0].is_float;
   lower_front(nir, false);
   NIR_PASS(_, nir, discards_to_if);
   NIR_PASS(_, nir, discards_to_flag);
   NIR_PASS(_, nir, discards_to_end);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_centroid, nir_metadata_control_flow, NULL);
   find_flat_varyings(nir, out);
   {
      /* the colour outputs present: lower_io() makes a location the base */
      int base[G9P_MAX_TARGETS];

      for (unsigned t = 0; t < G9P_MAX_TARGETS; t++)
         base[t] = -1;

      nir_foreach_shader_out_variable(var, nir) {
         if (var->data.location >= FRAG_RESULT_DATA0 &&
             var->data.location < FRAG_RESULT_DATA0 + G9P_MAX_TARGETS)
            base[var->data.location - FRAG_RESULT_DATA0] = var->data.location;
      }
      lower_io(nir);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_subpass_load, nir_metadata_control_flow,
               base);
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_overflow_target, nir_metadata_control_flow, (void *)targets);
   if (coverage)
      lower_coverage(nir, coverage);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_keep_target, nir_metadata_control_flow, out);
   out->native_blend_kind = blend ? native_blend_kind(blend, &out->native_keep_alpha)
                                  : G9P_BLEND_NONE;
   out->native_blend = out->native_blend_kind != G9P_BLEND_NONE &&
                       out->output == G9P_OUTPUT_HALF2 &&
                       !out->output_float && !targets[1].present && !targets[2].present &&
                       !targets[3].present && !targets[0].rgb565 && !getenv("G9P_NO_NATIVE_BLEND");
   if (blend && !out->native_blend && getenv("G9P_PASSLOG")) {
      const nir_lower_blend_rt *rt = &blend->rt[0];

      fprintf(stderr, "g9p: blend in the shader: rgb %d %d %d alpha %d %d %d mask %#x logicop %d output %d float %d targets %d%d%d\n",
              rt->rgb.func, rt->rgb.src_factor, rt->rgb.dst_factor, rt->alpha.func,
              rt->alpha.src_factor, rt->alpha.dst_factor, rt->colormask, blend->logicop_enable,
              out->output, out->output_float, targets[1].present, targets[2].present,
              targets[3].present);
   }
   if (blend && !out->native_blend) {
      NIR_PASS(_, nir, nir_lower_blend, blend);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_blend_constant,
               nir_metadata_control_flow, NULL);
   }
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_rgb565_output, nir_metadata_control_flow,
            (void *)targets);
   out->uses_fbfetch = nir->info.fs.uses_fbfetch_output || out->native_blend;
   /*
    * With a depth/stencil attachment the discards stay: a select keeps the
    * tile's colour, but the pixel would still write its depth and stencil
    * (our GLES 3 multi-target test: a blended draw's discarded pixels hid
    * the later draws behind them). Such a shader runs as punch-through
    * (punch_fbfetch), where the hardware discard works with tile reads.
    */
   if (out->uses_fbfetch && !zs_attachment)
      NIR_PASS(_, nir, discards_to_select, out->native_blend);
   out->punch_fbfetch = out->uses_fbfetch && zs_attachment;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_fb_fetch_instr, nir_metadata_control_flow,
            out);
   nir_shader *copy = nir_shader_clone(mem_ctx, nir);

   /* more than a pixel holds: no attempt can do it, and attempts of large shaders add up */
   {
      unsigned words = 0;

      for (unsigned t = 0; t < G9P_MAX_TARGETS; t++)
         words += targets[t].present ? g9p_output_words(targets[t].output) : 0;
      if (words > 8) {
         fprintf(stderr, "g9p: %u output words\n", words);
         return false;
      }
   }

   nir_shader *copy2 = nir_shader_clone(mem_ctx, nir);
   nir_shader *copy3 = nir_shader_clone(mem_ctx, nir);

   nir_shader *attempt[3] = { nir, copy, copy2 };

   /*
    * every attempt within r0-r31 first, then the same with values parked in r32-r63, then
    * above: the fewer registers, the more instances run at once
    */
   for (unsigned homes = 0; homes < 3; homes++) {
      g9p_no_homes = !homes;
      g9p_max_homes = homes == 1 ? 32 : 92;
      for (unsigned i = 0; i < 3; i++) {
         nir_shader *n = nir_shader_clone(mem_ctx, attempt[i]);

         g9p_no_schedule = i == 2;
         if (compile_back(n, out, MESA_SHADER_FRAGMENT, NULL, frag_coord_slot, i > 0, false, mem_ctx, false, false)) {
            g9p_no_schedule = g9p_no_homes = false;
            g9p_max_homes = 92;
            return true;
         }
      }
   }
   g9p_no_schedule = g9p_no_homes = false;
   g9p_max_homes = 92;
   if (!nir->info.writes_memory) {
      if (compile_back(copy3, out, MESA_SHADER_FRAGMENT, NULL, frag_coord_slot,
                       false, false, mem_ctx, true, false) &&
          out->num_regs <= 124)
         return true;
      out->code = NULL;
   }
   return false;
}

void
g9p_capture_failure(const nir_shader *nir, const struct g9p_capture_args *args)
{
   const char *dir = getenv("G9P_CAPTURE");
   struct blob blob;

   if (!dir)
      return;
   blob_init(&blob);
   nir_serialize(&blob, nir, false);
   if (!blob.out_of_memory) {
      char path[512];
      const uint32_t hash = _mesa_hash_data(blob.data, blob.size);

      snprintf(path, sizeof(path), "%s/%s-%08x.g9pc", dir,
               _mesa_shader_stage_to_abbrev(args->stage), hash);
      FILE *f = fopen(path, "wb");

      if (f) {
         const uint32_t head[2] = { G9P_CAPTURE_MAGIC, (uint32_t)sizeof(*args) };
         const uint64_t size = blob.size;

         fwrite(head, sizeof(head), 1, f);
         fwrite(args, sizeof(*args), 1, f);
         fwrite(&size, sizeof(size), 1, f);
         fwrite(blob.data, blob.size, 1, f);
         fclose(f);
         fprintf(stderr, "g9p: captured %s\n", path);
      } else {
         fprintf(stderr, "g9p: cannot write %s\n", path);
      }
   }
   blob_finish(&blob);
}
