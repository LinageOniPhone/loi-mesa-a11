/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Instruction selection: NIR (scalar, structured control flow, phis as
 * NIR registers after nir_convert_from_ssa) to xd_ins.
 *
 * Values that need no instruction of their own are remembered per NIR def
 * and folded into their users:
 *  - kernel inputs: uniform registers (byte offset B = half B / 2), as the
 *    A11's Metal kernels keep buffer addresses (buffer 1 at u2_u3);
 *  - constants: immediates, materialised with mov_imm where an operand
 *    cannot take them;
 *  - 32-bit values extended to 64 bits, optionally shifted left: the B
 *    operand of the A11's 64-bit add (sign extension bit, shift 0-4).
 * The A11's ALU takes no uniform sources: they are moved into registers.
 */

#include "xd_compiler.h"
#include "util/half_float.h"
#include "util/detect_os.h"
#include "util/log.h"

enum val_kind {
   VAL_NONE,
   VAL_SSA,      /* in a virtual register (index, offset into a vector) */
   VAL_UNIFORM,  /* a uniform register */
   VAL_CONST,    /* a constant */
   VAL_EXTENDED, /* (ssa 32-bit) extended to 64, << shift */
   VAL_SR,       /* a special register, read with get_sr on first use */
   VAL_FMOD,     /* fneg/fabs of an SSA value: a source modifier of its fp
                  * users, an instruction only for other users */
   VAL_CMP,      /* a comparison (neg: inverted): folded into the compare-
                  * select or if that uses it, 0/1 in a register for other
                  * users */
   VAL_FRAGC,    /* a component (sr) of the fragment position, computed on
                  * first use in a region */
   VAL_MUL64,    /* (ssa 32-bit, extended) * constant as 64 bits: folded into
                  * the 64-bit add that uses it (an array address: Apple's
                  * imad D64 = index * stride + base), an imad otherwise */
};

struct val {
   enum val_kind kind;
   uint8_t bits;
   uint8_t offset;   /* VAL_SSA/VAL_FMOD: halves into a vector value */
   uint32_t index;   /* SSA index or uniform half */
   uint64_t value;   /* constant */
   bool sext, neg, abs;
   uint8_t shift;
   uint8_t sr;
   int32_t moved;    /* SSA of its copy in registers, or -1 */
   uint32_t moved_region; /* the region the copy was made in */
   nir_alu_instr *cmp;
};

/* Control-flow regions: the top level, and each then/else list and loop
 * body. A copy made in a region is valid in it and in the regions nested in
 * it, which run on a subset of its threads; elsewhere it is made again. */
struct isel {
   struct xd_shader *s;
   struct val *vals;  /* per NIR def: scalars, and component 0..3 of vectors */
   bool failed;

   uint32_t region, nr_regions;
   uint32_t *parent;  /* per region */
   unsigned depth;    /* ifs between here and the innermost loop */
   bool in_loop;
   bool continued;    /* a continue so far in the innermost loop's body */
   struct val scratch[32];
   unsigned next_scratch;

   /* graphics: the first varying slot of each location (vertex outputs:
    * position 0-3, then the varyings packed in location order; fragment
    * inputs: 1 + the same packing, docs/G10-ISA.md "Graphics I/O"), the
    * fragment colours' components (per attachment: FRAG_RESULT_COLOR and
    * DATA0 are 0, DATA0 + i is i; only 0 without xd_binary.rt_count),
    * vertex_id */
   mesa_shader_stage stage;
   uint8_t io_slot[VARYING_SLOT_MAX], io_count[VARYING_SLOT_MAX];
   uint8_t io_mode[VARYING_SLOT_MAX], io_flags[VARYING_SLOT_MAX]; /* LD_VAR mode, tt */
   /* a fragment input read into registers: whole (32/16-bit components), or
    * per component (flat) */
   struct val vary[VARYING_SLOT_MAX][2], vary_c[VARYING_SLOT_MAX][4];
   struct val *color[8][4];
   struct val *frag_depth;   /* gl_FragDepth, emitted at the end (emit_zs) */
   int tile;          /* the tile's colour read for blending (r0), or -1 */
   unsigned tile_bits; /* its components' size (32: r0-r3, 16: r0l-r1h) */
   /* with xd_binary.rt_count: per attachment, its tile read (-1 none) and
    * the read's component size; whether wait_pix 00c2 was issued (before
    * the first tile access or discard) and whether an attachment >= 3 was
    * read (they share one pair of ordering bits) */
   int rt_tile[8];
   uint8_t rt_tile_bits[8];
   /* per-sample colour (xd_binary.rt_per_sample: multisampled blending):
    * values, reads, the samples stored, whether the attachment was read */
   struct val *color_s[8][4][4];
   int rt_tile_s[8][4];
   uint8_t rt_tile_s_bits[8][4];
   uint8_t ps_mask[8];
   bool rt_read[8];
   bool w00, group_read;
   bool has_cf;       /* the program has control flow */
   unsigned ntex;     /* texture instructions in the program */
   int vertex_id;
   int instance_id; /* the hardware's instance index (r6), or -1 */
   int keep; /* discard: the keep variable (a sample mask: 0 or 0xffff), -1 without */
   unsigned z_slot;
};

static bool
cached(struct isel *c, struct val *v)
{
   if (v->moved < 0)
      return false;
   for (uint32_t r = c->region;; r = c->parent[r]) {
      if (r == v->moved_region)
         return true;
      if (r == 0)
         return false;
   }
}

static void
set_cached(struct isel *c, struct val *v, unsigned ssa)
{
   v->moved = ssa;
   v->moved_region = c->region;
}

static void
enter_region(struct isel *c)
{
   c->parent = realloc(c->parent, (c->nr_regions + 1) * sizeof(uint32_t));
   c->parent[c->nr_regions] = c->region;
   c->region = c->nr_regions++;
}

static void
leave_region(struct isel *c)
{
   c->region = c->parent[c->region];
}

/* The value of component `comp` of a NIR def */
static struct val *
val_of(struct isel *c, nir_def *def, unsigned comp)
{
   return &c->vals[def->index * 4 + comp];
}

static void
fail(struct isel *c, nir_instr *instr, const char *why)
{
   fprintf(stderr, "xd: unsupported (%s): ", why);
   if (instr)
      nir_print_instr(instr, stderr);
   fprintf(stderr, "\n");
#if DETECT_OS_ANDROID
   /* an Android process's stderr goes nowhere; logcat gets the reason */
   mesa_loge("xd: unsupported (%s)", why);
#endif
   c->failed = true;
}

/* 8-bit values live in 16-bit halves */
static unsigned
reg_bits(unsigned bits)
{
   return bits < 16 ? 16 : bits;
}

/* a colour store's or read's sample + 1 (xd_binary.rt_per_sample), 0 */
static unsigned
rt_sample_tag(const struct isel *c, nir_io_semantics sem)
{
   return c->s->rt_per_sample ? 1 + (sem.per_view | sem._pad << 1) : 0;
}

/* The colour attachment a fragment output or framebuffer read is for:
 * gl_FragColor and location 0 are attachment 0, location i attachment i */
static int
frag_rt(unsigned loc)
{
   if (loc == FRAG_RESULT_COLOR)
      return 0;
   if (loc >= FRAG_RESULT_DATA0 && loc < FRAG_RESULT_DATA0 + 8)
      return loc - FRAG_RESULT_DATA0;
   return -1;
}

static unsigned
new_ssa(struct isel *c, unsigned bits)
{
   struct xd_shader *s = c->s;
   unsigned i = s->nr_ssa++;
   s->ssa_bits = realloc(s->ssa_bits, s->nr_ssa);
   s->ssa_bits[i] = reg_bits(bits);
   s->ssa_fixed = realloc(s->ssa_fixed, s->nr_ssa * sizeof(int16_t));
   s->ssa_fixed[i] = -1;
   s->ssa_min = realloc(s->ssa_min, s->nr_ssa);
   s->ssa_min[i] = 0;
   return i;
}

/* Append an instruction. The pointer is only valid until the next emit:
 * collect sources (which may emit moves) before emitting their user, or
 * build it in a local and push() it. */
static struct xd_ins *
emit(struct isel *c, enum xd_op op)
{
   struct xd_ins *I = util_dynarray_grow(&c->s->ins, struct xd_ins, 1);
   memset(I, 0, sizeof(*I));
   I->op = op;
   return I;
}

static void
push(struct isel *c, const struct xd_ins *t)
{
   util_dynarray_append(&c->s->ins, struct xd_ins, *t);
}

static struct val
ssa_val(unsigned index, unsigned bits)
{
   return (struct val){.kind = VAL_SSA, .bits = reg_bits(bits), .index = index, .moved = -1};
}

static void
set_ssa(struct isel *c, nir_def *def, unsigned index)
{
   /* booleans are 0/1 in 32-bit registers */
   *val_of(c, def, 0) = ssa_val(index, def->bit_size == 1 ? 32 : def->bit_size);
}

/* Push t with a new destination of `bits`; returns its SSA */
static unsigned
push_def(struct isel *c, struct xd_ins *t, unsigned bits)
{
   unsigned d = new_ssa(c, bits);
   t->dst = xd_ssa(d, reg_bits(bits));
   push(c, t);
   return d;
}

static unsigned
mov_imm(struct isel *c, uint32_t v, unsigned bits)
{
   struct xd_ins t = {.op = XD_OP_MOV_IMM, .nr_srcs = 1};
   t.src[0] = xd_imm(v, bits);
   return push_def(c, &t, bits);
}

static xd_ref reg_of(struct isel *c, struct val *v, nir_instr *user);
static void select_tex(struct isel *c, nir_tex_instr *tex);
static void emit_discard(struct isel *c, bool pin_r0, bool group);
static void select_rt_read(struct isel *c, nir_intrinsic_instr *intr, unsigned a);
static unsigned emit_select(struct isel *c, struct val *cond, struct val *x, struct val *y,
                            unsigned bits, nir_instr *user);

static int
fp8_of(struct val *v)
{
   if (v->kind != VAL_CONST || (v->bits != 32 && v->bits != 16))
      return -1;
   union { float f; uint32_t u; } x = {.u = (uint32_t)v->value};
   if (v->bits == 16) /* the same 8-bit immediates in fp16 (fmul16 x, 0.5) */
      x.f = _mesa_half_to_float((uint16_t)v->value);
   for (unsigned e8 = 0; e8 < 256; ++e8) {
      unsigned e = (e8 >> 4) & 7, m = e8 & 0xf;
      float y = e == 0 ? (m / 16.0f) * 0.25f : (1.0f + m / 16.0f) * (float)(1 << e) / 8.0f;
      if (e8 & 0x80)
         y = -y;
      if (y == x.f && (y != 0.0f || (x.u >> 31) == (e8 >> 7)))
         return e8;
   }
   return -1;
}

/* A register holding a value (moving uniforms and constants in) */
static xd_ref
reg_of(struct isel *c, struct val *v, nir_instr *user)
{
   switch (v->kind) {
   case VAL_SSA:
      return xd_ssa_part(v->index, v->bits, v->offset);
   case VAL_SR: {
      if (!cached(c, v)) {
         struct xd_ins t = {.op = XD_OP_GET_SR, .sr = v->sr};
         set_cached(c, v, push_def(c, &t, 32));
      }
      if (v->bits == 64)
         fail(c, user, "64-bit special register used directly");
      return xd_ssa(v->moved, 32);
   }
   case VAL_UNIFORM: {
      if (!cached(c, v)) {
         struct xd_ins t = {.op = XD_OP_MOV_U, .nr_srcs = 1};
         t.src[0] = xd_uniform(v->index, v->bits);
         set_cached(c, v, push_def(c, &t, v->bits));
      }
      return xd_ssa(v->moved, v->bits);
   }
   case VAL_CONST: {
      if (v->bits > 32 && (v->value >> 32)) {
         fail(c, user, "64-bit constant");
         return xd_imm(0, 32);
      }
      unsigned bits = v->bits == 64 ? 32 : reg_bits(v->bits);
      return xd_ssa(mov_imm(c, (uint32_t)v->value, bits), bits);
   }
   case VAL_FMOD: {
      if (!cached(c, v)) {
         struct xd_ins t = {.op = XD_OP_FADD, .nr_srcs = 2};
         t.src[0] = xd_ssa_part(v->index, v->bits, v->offset);
         t.src[0].neg = v->neg;
         t.src[0].abs = v->abs;
         t.src[1] = xd_imm(0x80, 32); /* -0.0 */
         set_cached(c, v, push_def(c, &t, v->bits));
      }
      return xd_ssa(v->moved, v->bits);
   }
   case VAL_EXTENDED: {
      /* (x extended to 64 bits) << shift: 0 + that, with the 64-bit add
       * (D and A 64-bit, B 32-bit) */
      if (!cached(c, v)) {
         unsigned z = new_ssa(c, 64);
         for (unsigned h = 0; h < 2; ++h) {
            struct xd_ins m = {.op = XD_OP_MOV_IMM, .nr_srcs = 1};
            m.src[0] = xd_imm(0, 32);
            m.dst = xd_ssa_part(z, 32, 2 * h);
            push(c, &m);
         }
         struct xd_ins t = {.op = XD_OP_IADD, .nr_srcs = 2, .shift = v->shift,
                            .b_sext = v->sext};
         t.src[0] = xd_ssa(z, 64);
         t.src[1] = xd_ssa_part(v->index, 32, v->offset);
         set_cached(c, v, push_def(c, &t, 64));
      }
      return xd_ssa(v->moved, 64);
   }
   case VAL_FRAGC: {
      /* x, y: the pixel (sr80/81) + 0.5, as Apple's fs_fragcoord; z, w: 11 */
      if (!cached(c, v)) {
         if (v->sr == 2) {
            /* z: a varying slot of its own, read without perspective */
            struct xd_ins t = {.op = XD_OP_LD_VAR, .count = 1, .slot = c->z_slot, .mode = 1,
                               .format = 32};
            set_cached(c, v, push_def(c, &t, 32));
         } else if (v->sr < 2) {
            struct xd_ins g = {.op = XD_OP_GET_SR, .sr = 80 + v->sr};
            unsigned p = push_def(c, &g, 32);
            struct xd_ins cv = {.op = XD_OP_CONVERT, .nr_srcs = 1, .mode = 0xa};
            cv.src[0] = xd_ssa(p, 32);
            unsigned f = push_def(c, &cv, 32);
            struct xd_ins a = {.op = XD_OP_FADD, .nr_srcs = 2};
            a.src[0] = xd_ssa(f, 32);
            a.src[1] = xd_imm(0x20, 32); /* 0.5 */
            set_cached(c, v, push_def(c, &a, 32));
         } else {
            /* w: slot 0, read without perspective, as z */
            if (!c->s->frag_w) {
               fail(c, user, "fragment position w");
               return xd_imm(0, 32);
            }
            struct xd_ins t = {.op = XD_OP_LD_VAR, .count = 1, .slot = 0, .mode = 1,
                               .format = 32};
            set_cached(c, v, push_def(c, &t, 32));
         }
      }
      return xd_ssa(v->moved, 32);
   }
   case VAL_MUL64: {
      if (!cached(c, v)) {
         struct xd_ins t = {.op = XD_OP_IMAD, .nr_srcs = 3};
         t.src[0] = xd_ssa_part(v->index, 32, v->offset);
         t.src[1] = v->value < 0x100 ? xd_imm((uint32_t)v->value, 32)
                                     : xd_ssa(mov_imm(c, (uint32_t)v->value, 32), 32);
         t.src[2] = xd_imm(0, 0);
         set_cached(c, v, push_def(c, &t, 64));
      }
      return xd_ssa(v->moved, 64);
   }
   case VAL_CMP: {
      if (!cached(c, v)) {
         struct val one = {.kind = VAL_CONST, .bits = 32, .value = 1, .moved = -1};
         struct val zero = {.kind = VAL_CONST, .bits = 32, .value = 0, .moved = -1};
         unsigned d = emit_select(c, v, &one, &zero, 32, user);
         set_cached(c, v, d);
      }
      return xd_ssa(v->moved, 32);
   }
   default:
      fail(c, user, "operand kind");
      return xd_imm(0, 32);
   }
}

/* A source's value, special registers read into registers (the copy is
 * per region, so the result is a scratch value, valid until 32 more) */
static struct val *
get_val(struct isel *c, struct val *v, nir_instr *user)
{
   if (v->kind == VAL_SR) {
      unsigned bits = v->bits;
      v->bits = 32;
      xd_ref r = reg_of(c, v, user);
      v->bits = bits;
      struct val *t = &c->scratch[c->next_scratch++ % ARRAY_SIZE(c->scratch)];
      *t = (struct val){.kind = bits == 64 ? VAL_EXTENDED : VAL_SSA, .bits = bits,
                        .index = r.index, .moved = -1};
      return t;
   }
   return v;
}

static struct val *
get(struct isel *c, nir_alu_src *src, nir_instr *user)
{
   return get_val(c, val_of(c, src->src.ssa, src->swizzle[0]), user);
}

static xd_ref
as_reg(struct isel *c, nir_def *def, unsigned comp, nir_instr *user)
{
   return reg_of(c, val_of(c, def, comp), user);
}

/* An integer operand: a register, or an 8-bit immediate where allowed */
static xd_ref
int_operand(struct isel *c, struct val *v, bool imm8, nir_instr *user)
{
   if (imm8 && v->kind == VAL_CONST && v->value < 0x100)
      return xd_imm((uint32_t)v->value, reg_bits(v->bits));
   return reg_of(c, v, user);
}

/* An fp operand: a register with modifiers, or an 8-bit float immediate */
static xd_ref
fp_operand(struct isel *c, struct val *v, bool imm8, nir_instr *user)
{
   if (imm8) {
      int e8 = fp8_of(v);
      if (e8 >= 0)
         return xd_imm(e8, 32);
   }
   if (v->kind == VAL_FMOD) {
      xd_ref r = xd_ssa_part(v->index, v->bits, v->offset);
      r.neg = v->neg;
      r.abs = v->abs;
      return r;
   }
   return reg_of(c, v, user);
}

static bool
is_fp_cmp(nir_op op)
{
   return op == nir_op_flt || op == nir_op_fge || op == nir_op_feq || op == nir_op_fneu;
}

static bool
is_int_cmp(nir_op op)
{
   return op == nir_op_ilt || op == nir_op_ige || op == nir_op_ult || op == nir_op_uge ||
          op == nir_op_ieq || op == nir_op_ine;
}

/* The condition with A and B swapped: integer ult 1 / ugt 2, slt 5 / sgt
 * 6 (eq stays); fp compare-select selectors lt 3 / gt 5, ge b / le d (as
 * Apple's fc_gt and fc_le kernels), fp mask conditions lt 1 / gt 2. A
 * constant on the left becomes an immediate on the right, as Apple's
 * compiler does. */
static unsigned
mirror_icc(unsigned cc)
{
   switch (cc) {
   case 1: return 2;
   case 2: return 1;
   case 5: return 6;
   case 6: return 5;
   default: return cc;
   }
}

static unsigned
mirror_fsel(unsigned sel)
{
   switch (sel) {
   case 0x3: return 0x5;
   case 0x5: return 0x3;
   case 0xb: return 0xd;
   case 0xd: return 0xb;
   default: return sel;
   }
}

static bool
swap_operands(struct val **a, struct val **b)
{
   if ((*a)->kind != VAL_CONST || (*b)->kind == VAL_CONST)
      return false;
   struct val *t = *a;
   *a = *b;
   *b = t;
   return true;
}

/* D = cc(A, B) ? X : Y */
static unsigned
emit_cmpsel(struct isel *c, bool fp, unsigned cc, xd_ref A, xd_ref B, struct val *x,
            struct val *y, unsigned bits, nir_instr *user)
{
   struct xd_ins t = {.op = fp ? XD_OP_FCMPSEL : XD_OP_ICMPSEL, .nr_srcs = 4, .cc = cc};
   t.src[0] = A;
   t.src[1] = B;
   /* fp compare-selects: X and Y in registers, as Apple's compiler does */
   t.src[2] = fp ? reg_of(c, x, user) : int_operand(c, x, true, user);
   t.src[3] = fp ? reg_of(c, y, user) : int_operand(c, y, true, user);
   return push_def(c, &t, bits);
}

/* cond ? x : y, the condition a comparison (folded) or a 0/1 value */
static unsigned
emit_select(struct isel *c, struct val *cond, struct val *x, struct val *y, unsigned bits,
            nir_instr *user)
{
   if (bits == 1)
      bits = 32; /* booleans as 0/1 in registers */
   /* 16-bit results only from fp compare-selects (fcmpsel16) */
   bool fp_cmp = cond->kind == VAL_CMP && !cached(c, cond) && is_fp_cmp(cond->cmp->op);
   if (bits != 32 && !(bits == 16 && fp_cmp)) {
      fail(c, user, "select size");
      return 0;
   }
   if (cond->kind == VAL_CMP && !cached(c, cond)) {
      nir_alu_instr *cmp = cond->cmp;
      unsigned sbits = nir_src_bit_size(cmp->src[0].src);
      struct val *a = get(c, &cmp->src[0], user), *b = get(c, &cmp->src[1], user);
      bool swap = cond->neg;
      if (sbits == 1)
         sbits = 32; /* booleans compared: 0/1 in registers */
      if (sbits != 32 && !(sbits == 16 && is_fp_cmp(cmp->op))) {
         fail(c, &cmp->instr, "comparison size");
         return 0;
      }
      if (is_fp_cmp(cmp->op)) {
         /* selector = (M1 condition << 1) | 1: eq 1, lt 3, ge b */
         unsigned sel = cmp->op == nir_op_flt ? 0x3 : cmp->op == nir_op_fge ? 0xb : 0x1;
         swap ^= cmp->op == nir_op_fneu;
         if (swap_operands(&a, &b))
            sel = mirror_fsel(sel);
         xd_ref A = fp_operand(c, a, false, user), B = fp_operand(c, b, true, user);
         return emit_cmpsel(c, true, sel, A, B, swap ? y : x, swap ? x : y, bits, user);
      }
      /* M1 integer conditions: ult 1, seq 4, slt 5 */
      unsigned cc;
      switch (cmp->op) {
      case nir_op_ilt: cc = 5; break;
      case nir_op_ige: cc = 5; swap = !swap; break;
      case nir_op_ult: cc = 1; break;
      case nir_op_uge: cc = 1; swap = !swap; break;
      case nir_op_ieq: cc = 4; break;
      default: cc = 4; swap = !swap; break; /* ine */
      }
      if (swap_operands(&a, &b))
         cc = mirror_icc(cc);
      xd_ref A = reg_of(c, a, user), B = int_operand(c, b, true, user);
      return emit_cmpsel(c, false, cc, A, B, swap ? y : x, swap ? x : y, bits, user);
   }
   /* a 0/1 value: cond == 0 ? y : x */
   xd_ref A = reg_of(c, cond, user);
   return emit_cmpsel(c, false, 4, A, xd_imm(0, 32), y, x, bits, user);
}

static void
select_shift(struct isel *c, nir_alu_instr *alu)
{
   nir_instr *user = &alu->instr;
   struct val *x = get(c, &alu->src[0], user), *k = get(c, &alu->src[1], user);
   xd_ref amount;
   if (k->kind == VAL_CONST) {
      amount = xd_imm(k->value & 31, 32);
   } else {
      /* NIR's shifts use the amount's low 5 bits: mask it, as Apple's
       * compiler does */
      struct xd_ins m = {.op = XD_OP_BITOP, .nr_srcs = 2, .tt = 0x8};
      m.src[0] = reg_of(c, k, user);
      m.src[1] = xd_imm(31, 32);
      amount = xd_ssa(push_def(c, &m, 32), 32);
   }
   struct xd_ins t = {.nr_srcs = 3};
   if (alu->op == nir_op_ishr) {
      t.op = XD_OP_ASR;
      t.nr_srcs = 2;
      t.src[0] = reg_of(c, x, user);
      t.src[1] = amount;
   } else {
      /* x << k = bfi(0, x, k); x >> k = bfeil(0, x, k), full width */
      t.op = alu->op == nir_op_ishl ? XD_OP_BFI : XD_OP_BFEIL;
      t.src[0] = xd_imm(0, 32);
      t.src[1] = reg_of(c, x, user);
      t.src[2] = amount;
   }
   set_ssa(c, &alu->def, push_def(c, &t, 32));
}

static void
select_alu(struct isel *c, nir_alu_instr *alu)
{
   nir_def *def = &alu->def;
   nir_instr *user = &alu->instr;
   unsigned bits = def->bit_size;
   struct val *dstv = val_of(c, def, 0);

   /* vectors: only gathering components */
   if (alu->op == nir_op_vec2 || alu->op == nir_op_vec3 || alu->op == nir_op_vec4 ||
       (alu->op == nir_op_mov && def->num_components > 1)) {
      for (unsigned i = 0; i < def->num_components; ++i) {
         unsigned s = alu->op == nir_op_mov ? 0 : i;
         unsigned comp = alu->op == nir_op_mov ? alu->src[0].swizzle[i]
                                               : alu->src[s].swizzle[0];
         *val_of(c, def, i) = *val_of(c, alu->src[s].src.ssa, comp);
      }
      return;
   }
   if (def->num_components != 1) {
      fail(c, user, "vector ALU");
      return;
   }

   unsigned sbits = nir_src_bit_size(alu->src[0].src);
   struct val *srcv = get(c, &alu->src[0], user);

   if (is_fp_cmp(alu->op) || is_int_cmp(alu->op)) {
      *dstv = (struct val){.kind = VAL_CMP, .bits = 1, .cmp = alu, .moved = -1};
      return;
   }

   switch (alu->op) {
   case nir_op_bcsel: {
      struct val *x = get(c, &alu->src[1], user), *y = get(c, &alu->src[2], user);
      if (bits == 64 && x->kind == VAL_EXTENDED && y->kind == VAL_EXTENDED &&
          x->sext == y->sext && x->shift == y->shift) {
         /* select(c, ext(a) << s, ext(b) << s) = ext(select(c, a, b)) << s */
         struct val a = ssa_val(x->index, 32), b = ssa_val(y->index, 32);
         a.offset = x->offset;
         b.offset = y->offset;
         unsigned d = emit_select(c, srcv, &a, &b, 32, user);
         *dstv = (struct val){.kind = VAL_EXTENDED, .bits = 64, .index = d,
                              .sext = x->sext, .shift = x->shift, .moved = -1};
         return;
      }
      if (bits == 64) {
         /* two 32-bit selects into the halves of a 64-bit value */
         xd_ref rx = reg_of(c, x, user), ry = reg_of(c, y, user);
         unsigned d = new_ssa(c, 64);
         for (unsigned h = 0; h < 2; ++h) {
            struct val px = ssa_val(rx.index, 32), py = ssa_val(ry.index, 32);
            px.offset = rx.offset + 2 * h;
            py.offset = ry.offset + 2 * h;
            unsigned t = emit_select(c, srcv, &px, &py, 32, user);
            struct xd_ins m = {.op = XD_OP_MOV, .nr_srcs = 1};
            m.src[0] = xd_ssa(t, 32);
            m.dst = xd_ssa_part(d, 32, 2 * h);
            push(c, &m);
         }
         set_ssa(c, def, d);
         return;
      }
      set_ssa(c, def, emit_select(c, srcv, x, y, bits, user));
      return;
   }
   case nir_op_b2f32:
   case nir_op_b2i32:
   case nir_op_b2b32: { /* a 32-bit boolean: 0 or ~0 (a bool in a struct varying) */
      bool f = alu->op == nir_op_b2f32;
      struct val one = {.kind = VAL_CONST, .bits = 32,
                        .value = f ? 0x3f800000 : alu->op == nir_op_b2b32 ? 0xffffffff : 1,
                        .moved = -1};
      struct val zero = {.kind = VAL_CONST, .bits = 32, .value = 0, .moved = -1};
      set_ssa(c, def, emit_select(c, srcv, &one, &zero, 32, user));
      return;
   }

   case nir_op_u2u32:
   case nir_op_i2i32:
      if (srcv->kind == VAL_EXTENDED && srcv->shift == 0) { /* truncation */
         *dstv = ssa_val(srcv->index, 32);
         return;
      }
      if (sbits == 32) {
         *dstv = *srcv;
         return;
      }
      if (sbits <= 16 && alu->op == nir_op_u2u32) {
         /* zero-extension: 0 + x (16-bit B), as Apple's compiler does */
         struct xd_ins t = {.op = XD_OP_IADD, .nr_srcs = 2};
         t.src[0] = xd_imm(0, 32);
         t.src[1] = reg_of(c, srcv, user);
         set_ssa(c, def, push_def(c, &t, 32));
         return;
      }
      break;

   case nir_op_u2u16:
   case nir_op_u2u8:
   case nir_op_i2i16:
   case nir_op_i2imp: /* GL's mediump integers: the low half */
   case nir_op_i2i8:
      /* truncation: the low half (8-bit values live in 16-bit halves) */
      if (srcv->kind == VAL_SSA && srcv->bits >= 16) {
         *dstv = *srcv;
         dstv->bits = 16;
         return;
      }
      if (srcv->kind == VAL_CONST) {
         *dstv = *srcv;
         dstv->bits = bits;
         dstv->value &= (1ull << bits) - 1;
         return;
      }
      break;

   case nir_op_unpack_64_2x32_split_x:
      /* the low half of a zero-extended 32-bit value is the value */
      if (srcv->kind == VAL_EXTENDED && srcv->shift == 0) {
         *dstv = ssa_val(srcv->index, 32);
         return;
      }
      break;

   case nir_op_pack_64_2x32_split: {
      /* (x, 0): x zero-extended to 64 bits */
      struct val *hi = val_of(c, alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (srcv->kind == VAL_SSA && srcv->bits == 32 && srcv->offset == 0 &&
          hi->kind == VAL_CONST && hi->value == 0) {
         *dstv = (struct val){.kind = VAL_EXTENDED, .bits = 64, .index = srcv->index,
                              .moved = -1};
         return;
      }
      /* (v.x, v.y) of one 32-bit vector: its two registers as a 64-bit
       * pair (vectors start at a full register, as 64-bit values do) */
      if (srcv->kind == VAL_SSA && srcv->bits == 32 && hi->kind == VAL_SSA &&
          hi->bits == 32 && hi->index == srcv->index && hi->offset == srcv->offset + 2 &&
          srcv->offset % 2 == 0) {
         *dstv = (struct val){.kind = VAL_SSA, .bits = 64, .index = srcv->index,
                              .offset = srcv->offset, .moved = -1};
         return;
      }
      break;
   }

   case nir_op_u2u64:
   case nir_op_i2i64:
      if (srcv->kind == VAL_SSA && srcv->bits == 32 && srcv->offset == 0) {
         *dstv = (struct val){
            .kind = VAL_EXTENDED, .bits = 64, .index = srcv->index,
            .sext = alu->op == nir_op_i2i64, .moved = -1};
         return;
      }
      break;

   case nir_op_ishl:
      if (bits == 64 && srcv->kind == VAL_EXTENDED &&
          nir_src_is_const(alu->src[1].src)) {
         unsigned k = nir_src_as_uint(alu->src[1].src) + srcv->shift;
         if (k <= 4) {
            *dstv = *srcv;
            dstv->shift = k;
            return;
         }
         if (k < 31) { /* index << k = index * 2^k: the deferred imad */
            *dstv = (struct val){.kind = VAL_MUL64, .bits = 64, .index = srcv->index,
                                 .offset = srcv->offset, .value = 1u << k, .moved = -1};
            return;
         }
      }
      if (bits == 64 && nir_src_is_const(alu->src[1].src) &&
          (srcv->kind == VAL_SSA || srcv->kind == VAL_UNIFORM)) {
         /* (hi, lo) << k = (hi << k | lo >> (32 - k), lo << k) */
         unsigned k = nir_src_as_uint(alu->src[1].src) & 63;
         xd_ref x = reg_of(c, srcv, user);
         xd_ref lo = x, hi = x;
         lo.bits = hi.bits = 32;
         hi.offset += 2;
         if (k == 0 || k >= 32) {
            fail(c, user, "64-bit shift amount");
            return;
         }
         struct xd_ins e = {.op = XD_OP_BFEIL, .nr_srcs = 3};
         e.src[0] = xd_imm(0, 32);
         e.src[1] = lo;
         e.src[2] = xd_imm(32 - k, 32);
         unsigned carry = push_def(c, &e, 32);
         unsigned d = new_ssa(c, 64);
         struct xd_ins l = {.op = XD_OP_BFI, .nr_srcs = 3};
         l.src[0] = xd_imm(0, 32);
         l.src[1] = lo;
         l.src[2] = xd_imm(k, 32);
         l.dst = xd_ssa_part(d, 32, 0);
         push(c, &l);
         struct xd_ins h = {.op = XD_OP_BFI, .nr_srcs = 3};
         h.src[0] = xd_ssa(carry, 32);
         h.src[1] = hi;
         h.src[2] = xd_imm(k, 32);
         h.dst = xd_ssa_part(d, 32, 2);
         push(c, &h);
         set_ssa(c, def, d);
         return;
      }
      FALLTHROUGH;
   case nir_op_ushr:
   case nir_op_ishr:
      if (bits == 32) {
         select_shift(c, alu);
         return;
      }
      break;

   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_ineg: {
      struct val zero = {.kind = VAL_CONST, .bits = bits, .value = 0, .moved = -1};
      struct val *va = alu->op == nir_op_ineg ? &zero : srcv;
      struct val *vb = alu->op == nir_op_ineg ? srcv : get(c, &alu->src[1], user);
      bool sub = alu->op != nir_op_iadd;
      if (!sub && (va->kind == VAL_EXTENDED || va->kind == VAL_CONST || va->kind == VAL_MUL64)) {
         struct val *tv = va; va = vb; vb = tv; /* commute */
      }
      if (!sub && bits == 64 && vb->kind == VAL_MUL64 && !cached(c, vb)) {
         /* base + index * stride: one imad, as Apple's code */
         struct xd_ins t = {.op = XD_OP_IMAD, .nr_srcs = 3};
         t.src[0] = xd_ssa_part(vb->index, 32, vb->offset);
         t.src[1] = vb->value < 0x100 ? xd_imm((uint32_t)vb->value, 32)
                                      : xd_ssa(mov_imm(c, (uint32_t)vb->value, 32), 32);
         t.src[2] = reg_of(c, va, user);
         set_ssa(c, def, push_def(c, &t, 64));
         return;
      }
      xd_ref A = va->kind == VAL_CONST && va->value == 0 ? xd_imm(0, reg_bits(bits))
                                                         : reg_of(c, va, user);
      xd_ref B;
      bool b_sext = false;
      unsigned shift = 0;
      int64_t k = vb->kind == VAL_CONST ? util_sign_extend(vb->value, vb->bits) : 0;
      if (vb->kind == VAL_EXTENDED) {
         B = xd_ssa(vb->index, 32);
         b_sext = vb->sext;
         shift = vb->shift;
      } else if (vb->kind == VAL_CONST && k > -0x100 && k < 0x100) {
         if (k < 0) {
            sub = !sub;
            k = -k;
         }
         B = xd_imm((uint32_t)k, reg_bits(bits));
      } else {
         B = reg_of(c, vb, user);
      }
      B.neg = sub;
      struct xd_ins t = {.op = XD_OP_IADD, .nr_srcs = 2, .shift = shift, .b_sext = b_sext};
      t.src[0] = A;
      t.src[1] = B;
      set_ssa(c, def, push_def(c, &t, bits));
      return;
   }

   case nir_op_umul_high: {
      /* the 64-bit product's high half: imadd with a 64-bit destination
       * (byte 4 0e) and unsigned sources, Apple's mulhi(uint, uint):
       * 8e 00 c0 ca 0e 00 (signed: byte 5 18) */
      if (bits != 32)
         break;
      struct xd_ins t = {.op = XD_OP_IMAD, .nr_srcs = 3};
      t.src[0] = reg_of(c, srcv, user);
      t.src[1] = reg_of(c, get(c, &alu->src[1], user), user);
      t.src[2] = xd_imm(0, 0);
      unsigned p = push_def(c, &t, 64);
      *dstv = ssa_val(p, 32);
      dstv->offset = 2;
      return;
   }

   case nir_op_imul:
      if (bits == 64) {
         /* an index (32 bits extended) times a stride: deferred */
         struct val *a = srcv, *b = get(c, &alu->src[1], user);
         if (a->kind == VAL_CONST) {
            struct val *t = a;
            a = b;
            b = t;
         }
         if (a->kind == VAL_EXTENDED && a->shift == 0 && b->kind == VAL_CONST &&
             b->value < (1ull << 31)) {
            *dstv = (struct val){.kind = VAL_MUL64, .bits = 64, .index = a->index,
                                 .offset = a->offset, .value = b->value, .moved = -1};
            return;
         }
         break;
      }
      if (bits == 32) {
         /* x * (2^k + 1) = x + (x << k), k <= 4: one add, as Apple's
          * compiler does for x * 3 */
         struct val *a = srcv, *b = get(c, &alu->src[1], user);
         swap_operands(&a, &b);
         if (b->kind == VAL_CONST && a->kind != VAL_CONST) {
            uint32_t m = (uint32_t)b->value - 1;
            if (m >= 2 && m <= 16 && util_is_power_of_two_nonzero(m)) {
               xd_ref x = reg_of(c, a, user);
               struct xd_ins t = {.op = XD_OP_IADD, .nr_srcs = 2, .shift = util_logbase2(m)};
               t.src[0] = x;
               t.src[1] = x;
               set_ssa(c, def, push_def(c, &t, 32));
               return;
            }
         }
         struct xd_ins t = {.op = XD_OP_IMUL, .nr_srcs = 2};
         t.src[0] = reg_of(c, srcv, user);
         t.src[1] = reg_of(c, get(c, &alu->src[1], user), user);
         set_ssa(c, def, push_def(c, &t, 32));
         return;
      }
      break;

   case nir_op_inot:
      if (bits == 1 && srcv->kind == VAL_CMP) { /* an inverted comparison */
         *dstv = *srcv;
         dstv->neg = !dstv->neg;
         dstv->moved = -1;
         return;
      }
      if (bits == 1) { /* 0/1: x ^ 1 */
         struct xd_ins t = {.op = XD_OP_BITOP, .nr_srcs = 2, .tt = 0x6};
         t.src[0] = reg_of(c, srcv, user);
         t.src[1] = xd_imm(1, 32);
         set_ssa(c, def, push_def(c, &t, 32));
         return;
      }
      FALLTHROUGH;
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      if (bits == 1 && alu->op != nir_op_inot) {
         /* booleans as 0/1 in registers */
         struct xd_ins t = {.op = XD_OP_BITOP, .nr_srcs = 2};
         t.tt = alu->op == nir_op_iand ? 0x8 : alu->op == nir_op_ior ? 0xe : 0x6;
         t.src[0] = reg_of(c, srcv, user);
         t.src[1] = reg_of(c, get(c, &alu->src[1], user), user);
         set_ssa(c, def, push_def(c, &t, 32));
         return;
      }
      if (bits == 32 || bits == 16) {
         struct xd_ins t = {.op = XD_OP_BITOP, .nr_srcs = 2};
         /* truth table over (A | B << 1): and 8, xor 6, or e, not A 5 */
         t.tt = alu->op == nir_op_iand ? 0x8 : alu->op == nir_op_ior ? 0xe
                : alu->op == nir_op_ixor ? 0x6 : 0x5;
         t.src[0] = reg_of(c, srcv, user);
         t.src[1] = alu->op == nir_op_inot ? xd_imm(0, bits)
                    : int_operand(c, get(c, &alu->src[1], user), true, user);
         set_ssa(c, def, push_def(c, &t, bits));
         return;
      }
      break;

   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_fmin:
   case nir_op_fmax: {
      bool fp = alu->op == nir_op_fmin || alu->op == nir_op_fmax;
      if (bits != 32 && !(fp && bits == 16))
         break;
      struct val *b = get(c, &alu->src[1], user);
      /* fp: ltn 7 / gtn f selectors; integer: slt 5, sgt 6, ult 1, ugt 2 */
      static const uint8_t ccs[] = {
         [nir_op_imin] = 5, [nir_op_imax] = 6, [nir_op_umin] = 1,
         [nir_op_umax] = 2, [nir_op_fmin] = 0x7, [nir_op_fmax] = 0xf,
      };
      xd_ref A = reg_of(c, srcv, user);
      xd_ref B = reg_of(c, b, user);
      struct val va = ssa_val(0, bits), vb = va;
      va.index = A.index; va.offset = A.offset;
      vb.index = B.index; vb.offset = B.offset;
      set_ssa(c, def, emit_cmpsel(c, fp, ccs[alu->op], A, B, &va, &vb, bits, user));
      return;
   }

   case nir_op_i2f32:
   case nir_op_u2f32:
   case nir_op_f2i32:
   case nir_op_f2u32: {
      if (sbits != 32)
         break;
      static const uint8_t modes[] = {
         [nir_op_f2u32] = 8, [nir_op_f2i32] = 9, [nir_op_u2f32] = 0xa, [nir_op_i2f32] = 0xb,
      };
      struct xd_ins t = {.op = XD_OP_CONVERT, .nr_srcs = 1, .mode = modes[alu->op]};
      t.src[0] = reg_of(c, srcv, user);
      set_ssa(c, def, push_def(c, &t, 32));
      return;
   }

   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fsat: {
      if (bits != 32 && bits != 16)
         break;
      enum xd_op op = alu->op == nir_op_fmul ? XD_OP_FMUL
                      : alu->op == nir_op_ffma ? XD_OP_FFMA : XD_OP_FADD;
      struct xd_ins t = {.op = op};
      if (alu->op == nir_op_fsat) { /* fsat(x) = x + -0, saturated */
         t.src[0] = fp_operand(c, srcv, false, user);
         t.src[1] = xd_imm(0x80, 32);
         t.sat = true;
         t.nr_srcs = 2;
      } else {
         unsigned n = nir_op_infos[alu->op].num_inputs;
         /* fadd/fmul: B takes an immediate, A does not */
         unsigned order[3] = {0, 1, 2};
         if (n == 2 && fp8_of(get(c, &alu->src[0], user)) >= 0 &&
             get(c, &alu->src[1], user)->kind != VAL_CONST) {
            order[0] = 1;
            order[1] = 0;
         }
         for (unsigned i = 0; i < n; ++i)
            t.src[i] = fp_operand(c, get(c, &alu->src[order[i]], user), i >= 1, user);
         t.nr_srcs = n;
      }
      set_ssa(c, def, push_def(c, &t, bits));
      return;
   }

   /* fp32 <-> fp16: an fp32 add of -0.0 with the sizes of each side, as
    * Apple's compiler does (f2h: fadd32 r0l, r0, -0); rounding to nearest
    * even */
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2fmp: /* GL's mediump: any rounding */
   case nir_op_f2f32: {
      unsigned to = alu->op == nir_op_f2f32 ? 32 : 16;
      if (sbits != (to == 32 ? 16 : 32))
         break;
      struct xd_ins t = {.op = XD_OP_FADD, .nr_srcs = 2};
      t.src[0] = fp_operand(c, srcv, false, user);
      t.src[1] = xd_imm(0x80, 32); /* -0.0 */
      set_ssa(c, def, push_def(c, &t, to));
      return;
   }

   case nir_op_fneg:
   case nir_op_fabs:
      if (bits != 32 && bits != 16)
         break;
      if (srcv->kind == VAL_SSA || srcv->kind == VAL_FMOD) {
         *dstv = *srcv;
         dstv->kind = VAL_FMOD;
         dstv->moved = -1;
         if (alu->op == nir_op_fabs) {
            dstv->abs = true;
            dstv->neg = false;
         } else {
            dstv->neg = !dstv->neg;
         }
         return;
      }
      {
         struct xd_ins t = {.op = XD_OP_FADD, .nr_srcs = 2};
         t.src[0] = reg_of(c, srcv, user);
         t.src[0].neg = alu->op == nir_op_fneg;
         t.src[0].abs = alu->op == nir_op_fabs;
         t.src[1] = xd_imm(0x80, 32); /* -0.0 */
         set_ssa(c, def, push_def(c, &t, bits));
      }
      return;

   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_ffloor:
   case nir_op_flog2:
   case nir_op_fexp2: {
      if (bits != 32 && bits != 16)
         break;
      static const uint8_t fops[] = {
         [nir_op_ffloor] = 0x0, [nir_op_frcp] = 0x8, [nir_op_frsq] = 0x9,
         [nir_op_flog2] = 0xc, [nir_op_fexp2] = 0xd,
      };
      struct xd_ins t = {.op = XD_OP_FOP, .nr_srcs = 1, .fop = fops[alu->op]};
      t.src[0] = reg_of(c, srcv, user);
      set_ssa(c, def, push_def(c, &t, bits));
      return;
   }

   case nir_op_fsin_agx: {
      /* sine of a quadrant angle in [0, 4) (xd_compile.c reduces x):
       * sin_pt_1 (fop a) folds it to [-1, 1], sin_pt_2 (fop e) gives the
       * sinc there, their product the sine, as Apple's compiler emits
       * sin() (0a .. .. 54, 0a .. .. 74, fmul) and Asahi on the M1 */
      if (bits != 32)
         break;
      struct xd_ins p1 = {.op = XD_OP_FOP, .nr_srcs = 1, .fop = 0xa};
      p1.src[0] = reg_of(c, srcv, user);
      unsigned f = push_def(c, &p1, 32);
      struct xd_ins p2 = {.op = XD_OP_FOP, .nr_srcs = 1, .fop = 0xe};
      p2.src[0] = xd_ssa(f, 32);
      unsigned sinc = push_def(c, &p2, 32);
      struct xd_ins m = {.op = XD_OP_FMUL, .nr_srcs = 2};
      m.src[0] = xd_ssa(sinc, 32);
      m.src[1] = xd_ssa(f, 32);
      set_ssa(c, def, push_def(c, &m, 32));
      return;
   }

   case nir_op_mov:
      *dstv = *srcv;
      return;

   default:
      break;
   }
   fail(c, user, "ALU");
}

/* Memory address: (base, offset) */
static void
address(struct isel *c, nir_def *addr, nir_instr *user, xd_ref *base, xd_ref *off)
{
   struct val *v = val_of(c, addr, 0);
   *off = xd_imm(0, 32);
   if (v->kind == VAL_UNIFORM && v->bits == 64)
      *base = xd_uniform(v->index, 64); /* memory takes a uniform base */
   else
      *base = as_reg(c, addr, 0, user);
}

static bool
mem_format(unsigned bits, unsigned n, uint8_t *format)
{
   *format = bits == 8 ? XD_FORMAT_I8 : bits == 16 ? XD_FORMAT_I16 : XD_FORMAT_I32;
   return (bits == 32 && n >= 1 && n <= 4) || ((bits == 8 || bits == 16) && n == 1);
}

static void
select_intrinsic(struct isel *c, nir_intrinsic_instr *intr)
{
   nir_instr *user = &intr->instr;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant: {
      /* push constants (buffer addresses, ...) are uniforms: byte offset B
       * = half B / 2, buffer 0's address in u0_u1 as Apple's vertex code */
      if (!nir_src_is_const(intr->src[0]) || intr->def.bit_size < 32) {
         fail(c, user, "push constant layout");
         return;
      }
      unsigned off = nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]);
      if (off % 4) {
         fail(c, user, "push constant alignment");
         return;
      }
      /* vectors (a matrix column): one uniform per component */
      for (unsigned i = 0; i < intr->def.num_components; ++i)
         *val_of(c, &intr->def, i) = (struct val){
            .kind = VAL_UNIFORM, .bits = intr->def.bit_size,
            .index = off / 2 + i * intr->def.bit_size / 16, .moved = -1};
      return;
   }

   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_point_coord_maybe_flipped: {
      /* both components in one read, as a two-component varying */
      const unsigned loc = VARYING_SLOT_PNTC;
      if (c->stage != MESA_SHADER_FRAGMENT || c->io_count[loc] != 2 ||
          intr->def.bit_size != 32) {
         fail(c, user, "point coordinate");
         return;
      }
      struct val *v = &c->vary[loc][0];
      if (!cached(c, v)) {
         struct xd_ins t = {.op = XD_OP_LD_VAR, .count = 2, .slot = c->io_slot[loc], .mode = 1,
                            .format = 32};
         set_cached(c, v, push_def(c, &t, 64));
      }
      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         struct val r = ssa_val(v->moved, 32);
         r.offset = 2 * i;
         *val_of(c, &intr->def, i) = r;
      }
      return;
   }

   case nir_intrinsic_load_front_face: {
      /* sr62 is 1 for a back-facing triangle, 0 otherwise (Apple's
       * front_facing: get_sr 62, then u[sr62] for ff ? u[0] : u[1]); the
       * GL driver corrects it per draw for glFrontFace and points/lines */
      struct val back = {.kind = VAL_SR, .bits = 32, .sr = 62, .moved = -1};
      struct val one = {.kind = VAL_CONST, .bits = 32, .value = 1, .moved = -1};
      struct val zero = {.kind = VAL_CONST, .bits = 32, .value = 0, .moved = -1};
      set_ssa(c, &intr->def, emit_select(c, &back, &zero, &one, 32, &intr->instr));
      return;
   }

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddy_coarse: {
      /* across the 2x2 quad, per component: Apple's dfdx (0a DD AA 24,
       * fop 4) and dfdy (34, fop 6), the M1's numbers; fine and coarse
       * alike, as Apple has one of each (2026-11-28, g10-compile.py) */
      const unsigned bits = intr->def.bit_size;
      if (bits != 32 && bits != 16) {
         fail(c, &intr->instr, "derivative size");
         return;
      }
      const bool x = intr->intrinsic == nir_intrinsic_ddx ||
                     intr->intrinsic == nir_intrinsic_ddx_fine ||
                     intr->intrinsic == nir_intrinsic_ddx_coarse;
      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         struct val *sv = get_val(c, val_of(c, intr->src[0].ssa, i), &intr->instr);
         struct xd_ins t = {.op = XD_OP_FOP, .nr_srcs = 1, .fop = x ? 0x4 : 0x6};
         t.src[0] = reg_of(c, sv, &intr->instr);
         *val_of(c, &intr->def, i) = ssa_val(push_def(c, &t, bits), bits);
      }
      return;
   }

   case nir_intrinsic_load_frag_coord:
      for (unsigned i = 0; i < 4; ++i)
         *val_of(c, &intr->def, i) =
            (struct val){.kind = VAL_FRAGC, .bits = 32, .sr = i, .moved = -1};
      return;

   case nir_intrinsic_terminate:
   case nir_intrinsic_demote:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote_if: {
      /* keep = 0 on the threads that get here (and meet the condition);
       * the hardware discards with the keep flag at the end */
      if (c->keep < 0) {
         fail(c, user, "discard outside a fragment shader");
         return;
      }
      bool cond = intr->intrinsic == nir_intrinsic_terminate_if ||
                  intr->intrinsic == nir_intrinsic_demote_if;
      struct xd_ins t = {.nr_srcs = 1};
      if (cond) {
         struct val zero = {.kind = VAL_CONST, .bits = 32, .value = 0, .moved = -1};
         struct val keep = ssa_val(c->keep, 32);
         unsigned d = emit_select(c, get_val(c, val_of(c, intr->src[0].ssa, 0), user), &zero,
                                  &keep, 32, user);
         t.op = XD_OP_MOV;
         t.src[0] = xd_ssa(d, 32);
      } else {
         t.op = XD_OP_MOV_IMM;
         t.src[0] = xd_imm(0, 32);
      }
      t.dst = xd_ssa(c->keep, 32);
      push(c, &t);
      return;
   }

   case nir_intrinsic_load_vertex_id:
      if (c->vertex_id < 0) {
         fail(c, user, "vertex_id outside a vertex shader");
         return;
      }
      set_ssa(c, &intr->def, c->vertex_id);
      return;

   case nir_intrinsic_load_instance_id:
      if (c->instance_id < 0) {
         fail(c, user, "instance_id outside a vertex shader");
         return;
      }
      set_ssa(c, &intr->def, c->instance_id);
      return;

   case nir_intrinsic_load_output: {
      /* the framebuffer read nir_lower_blend makes: Apple's [[color(0)]]
       * sequence, wait_pix 00c2 and 08, then the tile read into r0-r3
       * (fp32); the colour store then waits with 04 only */
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      if (c->s->rt_count && c->stage == MESA_SHADER_FRAGMENT && sem.fb_fetch_output &&
          frag_rt(sem.location) >= 0 && nir_src_is_const(intr->src[0]) &&
          !nir_src_as_uint(intr->src[0])) {
         select_rt_read(c, intr, frag_rt(sem.location));
         return;
      }
      if (c->stage != MESA_SHADER_FRAGMENT || !sem.fb_fetch_output ||
          (sem.location != FRAG_RESULT_DATA0 && sem.location != FRAG_RESULT_COLOR) ||
          (intr->def.bit_size != 32 && intr->def.bit_size != 16) ||
          nir_src_as_uint(intr->src[0])) {
         fail(c, user, "output read");
         return;
      }
      if (c->tile >= 0 && c->tile_bits != intr->def.bit_size) {
         fail(c, user, "tile read in two sizes");
         return;
      }
      if (c->tile < 0) {
         struct xd_ins w00 = {.op = XD_OP_WAIT_PIX, .label = 0x00c20048};
         struct xd_ins w08 = {.op = XD_OP_WAIT_PIX, .label = 0x00000848};
         push(c, &w00);
         push(c, &w08);
         struct xd_ins t = {.op = XD_OP_LD_TILE, .format = 4, .mask = 0xf};
         c->tile_bits = intr->def.bit_size;
         c->tile = push_def(c, &t, 4 * c->tile_bits);
         /* r0-r3 as Apple's; with control flow r0 is the mask counter,
          * and the read goes where the allocator puts it (Apple: r5) */
         if (!c->has_cf)
            c->s->ssa_fixed[c->tile] = 0;
      }
      for (unsigned i = 0; i < intr->def.num_components; ++i) {
         struct val r = ssa_val(c->tile, c->tile_bits);
         r.offset = c->tile_bits / 16 * (nir_intrinsic_component(intr) + i);
         *val_of(c, &intr->def, i) = r;
      }
      return;
   }

   case nir_intrinsic_store_output: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      unsigned comp = nir_intrinsic_component(intr);
      struct val *v = get_val(c, val_of(c, intr->src[0].ssa, 0), user);
      unsigned obits = nir_src_bit_size(intr->src[0]);
      if ((obits != 32 && obits != 16) ||
          !nir_src_is_const(intr->src[1]) || nir_src_as_uint(intr->src[1])) {
         fail(c, user, "output layout");
         return;
      }
      if (c->stage == MESA_SHADER_FRAGMENT) {
         if (sem.location == FRAG_RESULT_DEPTH && comp == 0) {
            c->frag_depth = v; /* emitted at the end */
            return;
         }
         const int a = frag_rt(sem.location);
         if (a < 0 || comp >= 4) {
            fail(c, user, "fragment output");
            return;
         }
         /* an output without an attachment (only DATA0 without
          * xd_binary.rt_count, or past the pass's attachments): GL drops
          * it */
         if (a > 0 && a >= (int)c->s->rt_count)
            return;
         /* a sample's own value (multisampled blending) */
         const unsigned tag = rt_sample_tag(c, sem);
         if (tag) {
            c->color_s[a][tag - 1][comp] = v;
            c->ps_mask[a] |= 1 << (tag - 1);
            return;
         }
         c->color[a][comp] = v; /* stored at the end */
         return;
      }
      struct xd_ins t = {.op = XD_OP_ST_VAR, .nr_srcs = 1,
                         .slot = c->io_slot[sem.location] + comp};
      if (obits == 16) {
         /* half varyings travel as 32-bit floats, as Apple's (rounded to
          * fp16 and widened) */
         struct xd_ins w = {.op = XD_OP_FADD, .nr_srcs = 2};
         w.src[0] = fp_operand(c, v, false, user);
         w.src[1] = xd_imm(0x80, 32);
         t.src[0] = xd_ssa(push_def(c, &w, 32), 32);
      } else {
         t.src[0] = reg_of(c, v, user);
      }
      push(c, &t);
      return;
   }

   case nir_intrinsic_load_input: {
      nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      unsigned bits = intr->def.bit_size;
      if (c->stage != MESA_SHADER_FRAGMENT || (bits != 32 && bits != 16) ||
          intr->def.num_components != 1 || !nir_src_is_const(intr->src[0]) ||
          nir_src_as_uint(intr->src[0])) {
         fail(c, user, "input");
         return;
      }
      unsigned loc = sem.location, n = c->io_count[loc], comp = nir_intrinsic_component(intr);
      if (n < 1 || n > 4) {
         fail(c, user, "input size");
         return;
      }
      unsigned mode = c->io_mode[loc];
      if (mode == 2) {
         /* flat: one component per read, as Apple's code (91). A read
          * writes three 32-bit registers from its destination, the value in
          * the third (the first two zero: plane gradients, presumably), so
          * Apple reads the components into descending registers; ascending
          * ones lost all but the last on the GPU. 16-bit flat varyings
          * travel as 32-bit (fp16 values widened): read 32, take 16 */
         struct val *v = &c->vary_c[loc][comp];
         if (!cached(c, v)) {
            struct xd_ins t = {.op = XD_OP_LD_VAR, .count = 1, .slot = c->io_slot[loc] + comp,
                               .mode = 2, .format = 32};
            set_cached(c, v, push_def(c, &t, 96));
         }
         struct val r = ssa_val(v->moved, 32);
         r.offset = 4;
         if (bits == 16) {
            if (nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) == nir_type_float) {
               struct xd_ins t = {.op = XD_OP_FADD, .nr_srcs = 2};
               t.src[0] = xd_ssa_part(v->moved, 32, 4);
               t.src[1] = xd_imm(0x80, 32); /* -0.0: fp32 to fp16, exact here */
               r = ssa_val(push_def(c, &t, 16), 16);
            } else {
               r.bits = 16; /* the low half */
            }
         }
         *val_of(c, &intr->def, 0) = r;
         return;
      }
      /* the whole varying in one instruction (up to 4 components), as
       * Apple's code; 16-bit components (half varyings) are read converted;
       * reused in this region and the ones nested in it */
      struct val *v = &c->vary[loc][bits == 16];
      if (!cached(c, v)) {
         struct xd_ins t = {.op = XD_OP_LD_VAR, .count = n, .slot = c->io_slot[loc],
                            .mode = mode, .tt = c->io_flags[loc], .format = bits};
         set_cached(c, v, push_def(c, &t, bits * n));
      }
      struct val r = ssa_val(v->moved, bits);
      r.offset = (bits / 16) * comp;
      *val_of(c, &intr->def, 0) = r;
      return;
   }

   case nir_intrinsic_load_kernel_input: {
      if (!nir_src_is_const(intr->src[0])) {
         fail(c, user, "indirect kernel input");
         return;
      }
      unsigned off = nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]);
      if (intr->def.num_components != 1 || off % 4) {
         fail(c, user, "kernel input layout");
         return;
      }
      *val_of(c, &intr->def, 0) = (struct val){
         .kind = VAL_UNIFORM, .bits = intr->def.bit_size, .index = off / 2, .moved = -1};
      return;
   }

   /* NIR registers (phi webs after nir_convert_from_ssa): one variable each,
    * copied in and out */
   case nir_intrinsic_decl_reg: {
      unsigned bits = nir_intrinsic_bit_size(intr);
      if (nir_intrinsic_num_components(intr) != 1 || nir_intrinsic_num_array_elems(intr)) {
         fail(c, user, "register layout");
         return;
      }
      bits = bits == 1 ? 32 : bits; /* booleans as 0/1 */
      *val_of(c, &intr->def, 0) = ssa_val(new_ssa(c, bits), bits);
      return;
   }

   case nir_intrinsic_load_reg: {
      struct val *r = val_of(c, intr->src[0].ssa, 0);
      if (nir_intrinsic_base(intr)) {
         fail(c, user, "register array");
         return;
      }
      struct xd_ins m = {.op = XD_OP_MOV, .nr_srcs = 1};
      m.src[0] = xd_ssa(r->index, r->bits);
      set_ssa(c, &intr->def, push_def(c, &m, r->bits));
      val_of(c, &intr->def, 0)->bits = r->bits;
      return;
   }

   case nir_intrinsic_store_reg: {
      struct val *r = val_of(c, intr->src[1].ssa, 0);
      struct val *v = get_val(c, val_of(c, intr->src[0].ssa, 0), user);
      if (nir_intrinsic_base(intr) || nir_intrinsic_write_mask(intr) != 1) {
         fail(c, user, "register array");
         return;
      }
      struct xd_ins m = {.nr_srcs = 1};
      if (v->kind == VAL_CONST && v->bits <= 32) {
         m.op = XD_OP_MOV_IMM;
         m.src[0] = xd_imm((uint32_t)v->value, r->bits);
      } else {
         m.op = XD_OP_MOV;
         m.src[0] = reg_of(c, v, user);
      }
      m.dst = xd_ssa(r->index, r->bits);
      push(c, &m);
      return;
   }

   case nir_intrinsic_load_global_invocation_id:
      /* thread_position_in_grid: sr80 + component, read on first use */
      for (unsigned i = 0; i < intr->def.num_components; ++i)
         *val_of(c, &intr->def, i) = (struct val){
            .kind = VAL_SR, .bits = intr->def.bit_size, .sr = 80 + i, .moved = -1};
      return;

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      unsigned bits = intr->def.bit_size, n = intr->def.num_components;
      struct xd_ins t = {.op = XD_OP_LOAD, .nr_srcs = 2, .mask = (1 << n) - 1};
      if (!mem_format(bits, n, &t.format)) {
         fail(c, user, "load size");
         return;
      }
      /* vector accesses: lsl 2, as in Apple's code */
      t.shift = n > 1 ? 2 : 0;
      address(c, intr->src[0].ssa, user, &t.src[0], &t.src[1]);
      unsigned d = push_def(c, &t, reg_bits(bits) * n);
      for (unsigned i = 0; i < n; ++i) {
         struct val *v = val_of(c, &intr->def, i);
         *v = ssa_val(d, bits);
         v->offset = i * reg_bits(bits) / 16;
      }
      return;
   }

   case nir_intrinsic_store_global: {
      nir_def *val = intr->src[0].ssa;
      unsigned bits = val->bit_size, n = val->num_components;
      struct xd_ins t = {.op = XD_OP_STORE, .nr_srcs = 3, .mask = (1 << n) - 1};
      if (!mem_format(bits, n, &t.format) ||
          nir_intrinsic_write_mask(intr) != (1u << n) - 1) {
         fail(c, user, "store size");
         return;
      }
      t.shift = n > 1 ? 2 : 0;
      if (n == 1) {
         t.src[0] = as_reg(c, val, 0, user);
      } else {
         /* the components in consecutive registers: as they are, or moved
          * into a new vector */
         struct val *v0 = val_of(c, val, 0);
         bool consecutive = v0->kind == VAL_SSA;
         for (unsigned i = 1; i < n && consecutive; ++i) {
            struct val *v = val_of(c, val, i);
            consecutive = v->kind == VAL_SSA && v->index == v0->index &&
                          v->offset == v0->offset + 2 * i;
         }
         if (consecutive) {
            t.src[0] = xd_ssa_part(v0->index, 32 * n, v0->offset);
         } else {
            unsigned d = new_ssa(c, 32 * n);
            for (unsigned i = 0; i < n; ++i) {
               struct val *v = val_of(c, val, i);
               struct xd_ins m = {.nr_srcs = 1};
               if (v->kind == VAL_CONST) {
                  m.op = XD_OP_MOV_IMM;
                  m.src[0] = xd_imm((uint32_t)v->value, 32);
               } else {
                  m.op = XD_OP_MOV;
                  m.src[0] = reg_of(c, v, user);
               }
               m.dst = xd_ssa_part(d, 32, 2 * i);
               push(c, &m);
            }
            t.src[0] = xd_ssa(d, 32 * n);
         }
      }
      address(c, intr->src[1].ssa, user, &t.src[1], &t.src[2]);
      push(c, &t);
      return;
   }

   default:
      fail(c, user, "intrinsic");
   }
}

static void
emit_mask(struct isel *c, enum xd_mask_kind kind, unsigned n)
{
   struct xd_ins t = {.op = XD_OP_MASK, .mask_kind = kind, .n = n};
   push(c, &t);
}

/* if/while (cond) pushing n: a comparison (fp or integer, 32-bit) or a 0/1
 * value, inverted with inv */
static void
emit_cond_mask(struct isel *c, struct val *cond, enum xd_mask_kind kind, unsigned n, bool inv,
               nir_instr *user)
{
   struct xd_ins t = {.op = XD_OP_MASK, .mask_kind = kind, .n = n, .nr_srcs = 2};
   if (cond->kind == VAL_CMP && !cached(c, cond) &&
       (nir_src_bit_size(cond->cmp->src[0].src) == 32 ||
        (nir_src_bit_size(cond->cmp->src[0].src) == 16 && is_fp_cmp(cond->cmp->op)))) {
      nir_alu_instr *cmp = cond->cmp;
      struct val *a = get(c, &cmp->src[0], user), *b = get(c, &cmp->src[1], user);
      if (is_fp_cmp(cmp->op)) {
         /* M1 conditions eq 0, lt 1; ge = !lt, ne = !eq */
         t.mask_fp = true;
         t.cc = cmp->op == nir_op_flt || cmp->op == nir_op_fge ? 1 : 0;
         t.inv = cmp->op == nir_op_fge || cmp->op == nir_op_fneu;
         if (swap_operands(&a, &b) && t.cc == 1)
            t.cc = 2;
         t.src[0] = fp_operand(c, a, false, user);
         t.src[1] = fp_operand(c, b, true, user);
      } else {
         switch (cmp->op) {
         case nir_op_ilt: t.cc = 5; break;
         case nir_op_ige: t.cc = 5; t.inv = true; break;
         case nir_op_ult: t.cc = 1; break;
         case nir_op_uge: t.cc = 1; t.inv = true; break;
         case nir_op_ieq: t.cc = 4; break;
         default: t.cc = 4; t.inv = true; break; /* ine */
         }
         if (swap_operands(&a, &b))
            t.cc = mirror_icc(t.cc);
         t.src[0] = reg_of(c, a, user);
         t.src[1] = b->kind == VAL_CONST && b->value < 0x40 ? xd_imm(b->value, 32)
                                                            : reg_of(c, b, user);
      }
      t.inv ^= cond->neg;
   } else {
      /* a 0/1 value: if (v != 0) */
      t.cc = 4;
      t.inv = true;
      t.src[0] = reg_of(c, cond, user);
      t.src[1] = xd_imm(0, 32);
   }
   t.inv ^= inv;
   push(c, &t);
}

static void
emit_if(struct isel *c, struct val *cond, nir_instr *user)
{
   emit_cond_mask(c, cond, XD_MASK_IF, 1, false, user);
}

/* then = only a break */
static bool
only_break(struct exec_list *list)
{
   if (exec_list_length(list) != 1)
      return false;
   nir_block *b = nir_cf_node_as_block(exec_node_data(nir_cf_node, exec_list_get_head(list), node));
   if (exec_list_length(&b->instr_list) != 1)
      return false;
   nir_instr *i = nir_block_first_instr(b);
   return i->type == nir_instr_type_jump && nir_instr_as_jump(i)->type == nir_jump_break;
}

static void select_cf_list(struct isel *c, struct exec_list *list);

static void
select_block(struct isel *c, nir_block *block)
{
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_load_const: {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         for (unsigned i = 0; i < lc->def.num_components; ++i)
            *val_of(c, &lc->def, i) = (struct val){
               .kind = VAL_CONST, .bits = lc->def.bit_size,
               .value = nir_const_value_as_uint(lc->value[i], lc->def.bit_size),
               .moved = -1};
         break;
      }
      case nir_instr_type_alu:
         select_alu(c, nir_instr_as_alu(instr));
         break;
      case nir_instr_type_intrinsic:
         select_intrinsic(c, nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_undef: {
         nir_undef_instr *u = nir_instr_as_undef(instr);
         for (unsigned i = 0; i < u->def.num_components; ++i)
            *val_of(c, &u->def, i) = (struct val){
               .kind = VAL_CONST, .bits = u->def.bit_size, .value = 0, .moved = -1};
         break;
      }
      case nir_instr_type_deref:
         break; /* textures and samplers: their bindings, read by select_tex */
      case nir_instr_type_tex:
         select_tex(c, nir_instr_as_tex(instr));
         break;
      case nir_instr_type_jump: {
         nir_jump_instr *j = nir_instr_as_jump(instr);
         if (j->type == nir_jump_return && !c->in_loop && c->region == 0)
            break;
         if ((j->type != nir_jump_break && j->type != nir_jump_continue) || !c->in_loop) {
            fail(c, instr, "jump");
            break;
         }
         /* the active threads leave: their counter = the ifs to pop until
          * the loop's end, + 2 (break: stays off until the loop's pop 2) or
          * + 1 (continue: back on at the loop's while), then the mask is
          * recomputed (pop 0) */
         struct xd_ins t = {.op = XD_OP_MOV_IMM, .nr_srcs = 1};
         t.dst = (xd_ref){.kind = XD_REF_REG, .bits = 16, .index = 0};
         t.src[0] = xd_imm(c->depth + (j->type == nir_jump_break ? 2 : 1), 16);
         c->continued |= j->type == nir_jump_continue;
         push(c, &t);
         emit_mask(c, XD_MASK_POP, 0);
         break;
      }
      default:
         fail(c, instr, "instruction type");
      }
      if (c->failed)
         return;
   }
}

static void
select_if(struct isel *c, nir_if *nif)
{
   struct val *cond = get_val(c, val_of(c, nif->condition.ssa, 0), NULL);
   if (c->in_loop && c->depth == 0 && !c->continued) {
      /* if (cond) break; at the loop's top level (either side): while
       * (staying) pushing 2, as Apple's compiler does. The threads that
       * leave get 2 and stay off until the loop's pop 2; no thread is at 1
       * unless a continue came before. The other side follows as it is. */
      bool then_breaks = only_break(&nif->then_list);
      if (then_breaks || only_break(&nif->else_list)) {
         emit_cond_mask(c, cond, XD_MASK_WHILE, 2, then_breaks, NULL);
         select_cf_list(c, then_breaks ? &nif->else_list : &nif->then_list);
         return;
      }
   }
   /* the condition as a value: a comparison that is used elsewhere too is
    * still folded here */
   emit_if(c, cond, NULL);
   c->depth++;
   enter_region(c);
   select_cf_list(c, &nif->then_list);
   leave_region(c);
   if (!nir_cf_list_is_empty_block(&nif->else_list)) {
      /* else: unconditional, pushing 1 (Apple: 26 00 00 00 40 40) */
      emit_mask(c, XD_MASK_ELSE, 1);
      enter_region(c);
      select_cf_list(c, &nif->else_list);
      leave_region(c);
   }
   c->depth--;
   emit_mask(c, XD_MASK_POP, 1);
}

/*
 * The discard (Apple's fs_discard): the keep flag's low half to the
 * hardware, between wait_pix 01 and 58 01, before the colour's store.
 * With a tile read it comes after the read, as Apple's compiler orders a
 * discard with [[color(0)]] (wait 00c2, wait 08, the read, wait 01,
 * c1 fe RR 23, 58 01, the blend, wait 04, the store), the flag in any
 * register (r4l there), the tile in r0-r3.
 */
/*
 * With an attachment >= 3 stored (group), Apple's compiler leaves out the
 * 58 01 after the discard and has 08 00 instead of it after a depth output
 * (its 4- to 8-attachment pipelines, 2026-11-28: 48 01, c1 fe 00 23, 48 c0
 * ...; 48 01, 41 fe 38 23, 08 00, 48 c0 ...): bit 0 is the low bit of the
 * attachments >= 3's pair, and their store then waits 02 only.
 */
static void
emit_discard(struct isel *c, bool pin_r0, bool group)
{
   unsigned k = new_ssa(c, 16);
   if (pin_r0)
      c->s->ssa_fixed[k] = 0;
   struct xd_ins m = {.op = XD_OP_MOV, .nr_srcs = 1};
   m.src[0] = xd_ssa_part(c->keep, 16, 0);
   m.dst = xd_ssa(k, 16);
   push(c, &m);
   struct xd_ins w01 = {.op = XD_OP_WAIT_PIX, .label = 0x00000148};
   push(c, &w01);
   struct xd_ins sm = {.op = XD_OP_SAMPLE_MASK, .nr_srcs = 1};
   sm.src[0] = xd_ssa(k, 16);
   push(c, &sm);
   if (group)
      return;
   struct xd_ins w58 = {.op = XD_OP_WAIT_PIX, .label = 0x00000158};
   push(c, &w58);
}

/*
 * The discard's sample mask and the depth output (Apple's [[depth(any)]],
 * 2026-11-27): wait_pix 01, 41 fe RR 23, 58 01, where a discard alone has
 * its c1; a discard with them goes first, right after wait_pix 00c2 or the
 * tile read (Apple's fs_disc, fs_tiledisc). The depth is clamped to [0, 1]
 * as ES 3.0 asks (Apple's code leaves it to Metal).
 */
static void
emit_zs(struct isel *c, bool pin_r0, bool group)
{
   if (!c->frag_depth) {
      emit_discard(c, pin_r0, group);
      return;
   }
   if (c->keep >= 0) {
      unsigned k = new_ssa(c, 16);
      if (pin_r0)
         c->s->ssa_fixed[k] = 0;
      struct xd_ins m = {.op = XD_OP_MOV, .nr_srcs = 1};
      m.src[0] = xd_ssa_part(c->keep, 16, 0);
      m.dst = xd_ssa(k, 16);
      push(c, &m);
      struct xd_ins sm = {.op = XD_OP_SAMPLE_MASK, .nr_srcs = 1};
      sm.src[0] = xd_ssa(k, 16);
      push(c, &sm);
   }
   struct xd_ins t = {.op = XD_OP_FADD, .nr_srcs = 2, .sat = true};
   t.src[0] = fp_operand(c, c->frag_depth, false, NULL);
   t.src[1] = xd_imm(0x80, 32); /* -0.0 */
   unsigned d = push_def(c, &t, 32);
   struct xd_ins w01 = {.op = XD_OP_WAIT_PIX, .label = 0x00000148};
   push(c, &w01);
   struct xd_ins z = {.op = XD_OP_DEPTH_OUT, .nr_srcs = 1};
   z.src[0] = xd_ssa(d, 32);
   push(c, &z);
   if (group) {
      struct xd_ins f = {.op = XD_OP_ST_VAR_FENCE}; /* 08 00 */
      push(c, &f);
      return;
   }
   struct xd_ins w58 = {.op = XD_OP_WAIT_PIX, .label = 0x00000158};
   push(c, &w58);
}

static void
select_loop(struct isel *c, nir_loop *loop)
{
   if (nir_loop_has_continue_construct(loop)) {
      fprintf(stderr, "xd: loop continue constructs are not supported\n");
      c->failed = true;
      return;
   }
   /* push 2 (threads off at the loop's start stay off), the body, an
    * unconditional while pushing 2 (threads that continued come back,
    * threads that broke stay off), back while any thread is on, pop 2 */
   emit_mask(c, XD_MASK_IF, 2);
   unsigned label = c->s->nr_labels++;
   struct xd_ins l = {.op = XD_OP_LABEL, .label = label};
   push(c, &l);

   unsigned depth = c->depth;
   bool in_loop = c->in_loop, continued = c->continued;
   c->depth = 0;
   c->in_loop = true;
   c->continued = false;
   enter_region(c);
   select_cf_list(c, &loop->body);
   leave_region(c);
   c->depth = depth;
   c->in_loop = in_loop;
   c->continued = continued;

   emit_mask(c, XD_MASK_WHILE, 2);
   struct xd_ins j = {.op = XD_OP_JMP_ANY, .label = label};
   push(c, &j);
   emit_mask(c, XD_MASK_POP, 2);
}

/* A texture or sampler deref's binding */
static int
tex_binding(nir_tex_instr *tex, nir_tex_src_type type)
{
   int i = nir_tex_instr_src_index(tex, type);
   if (i < 0)
      return -1;
   nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(tex->src[i].src));
   return var ? (int)var->data.binding : -1;
}

/* A 16-bit register holding v (an fp16 LOD, an integer LOD, an offset): the
 * low half of a 32-bit value, so that it starts at an even half (the extra
 * operand's field is half | 1; Apple's LOD registers are even too) */
static unsigned
tex_reg16(struct isel *c, struct val *v, bool to_fp16, nir_instr *user)
{
   unsigned r = new_ssa(c, 32);
   struct xd_ins m = {.nr_srcs = 1};
   if (v->kind == VAL_CONST) {
      m.op = XD_OP_MOV_IMM;
      m.src[0] = xd_imm(to_fp16 ? _mesa_float_to_half(uif((uint32_t)v->value))
                                : (uint32_t)v->value & 0xffff, 16);
   } else if (to_fp16) {
      m.op = XD_OP_FADD; /* fp32 -> fp16 */
      m.nr_srcs = 2;
      m.src[0] = fp_operand(c, v, false, user);
      m.src[1] = xd_imm(0x80, 32);
   } else {
      m.op = XD_OP_MOV;
      xd_ref x = reg_of(c, v, user);
      x.bits = 16;
      m.src[0] = x;
      m.keep = c->ntex > 4;
   }
   m.dst = xd_ssa_part(r, 16, 0);
   push(c, &m);
   return r;
}

/* copy v into part `part` (halves) of vector `vec` */
static void
tex_put(struct isel *c, unsigned vec, unsigned part, unsigned bits, struct val *v,
        nir_instr *user)
{
   struct xd_ins m = {.nr_srcs = 1};
   if (v->kind == VAL_CONST) {
      m.op = XD_OP_MOV_IMM;
      m.src[0] = xd_imm((uint32_t)v->value, bits);
   } else {
      m.op = XD_OP_MOV;
      m.src[0] = reg_of(c, v, user);
   }
   /* many samples: the coordinates' copies stay right before the sample
    * (the coalescer otherwise had the computation write the low-register
    * vector, which then lived from there on: dEQP and Skia spilled) */
   m.keep = c->ntex > 4;
   m.dst = xd_ssa_part(vec, bits, part);
   push(c, &m);
}

/* Texture sample/read/gather (docs/G10-ISA.md "Textures"): the coordinates
 * (and a 2D array's 16-bit layer) in a vector of their own; LOD, offset and
 * compare reference in registers; only the components read come back,
 * packed. Levels are always given in a register (mode 6), never mode 2,
 * whose argument is a uniform the driver would have to provide. */
static void
select_tex(struct isel *c, nir_tex_instr *tex)
{
   nir_instr *user = &tex->instr;
   int T = tex_binding(tex, nir_tex_src_texture_deref);
   int S = tex_binding(tex, nir_tex_src_sampler_deref);
   /* OpenGL (st/mesa): the texture unit as the instruction's own index */
   if (T < 0 && nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) < 0)
      T = tex->texture_index;
   if (S < 0 && nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) < 0 &&
       nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) < 0)
      S = tex->sampler_index;
   if (S < 0)
      S = T;
   if (T < 0 || T > 15 || S > 15) {
      fail(c, user, "texture binding");
      return;
   }
   unsigned dim, flag = 0;
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D: dim = 0; break;
   /* an EGL image (samplerExternalOES) in an RGB format: st/mesa binds it
    * as a 2D view and leaves only the dimension external */
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_EXTERNAL: dim = 1; break;
   case GLSL_SAMPLER_DIM_3D: dim = 2; flag = 1; break; /* Apple: a1 02 */
   case GLSL_SAMPLER_DIM_CUBE: dim = 3; break;
   default: fail(c, user, "texture dimension"); return;
   }
   if (tex->is_array) {
      if (dim != 1) {
         fail(c, user, "texture array dimension");
         return;
      }
      flag = 1; /* 2D array: a1 01 */
   }
   bool icoord = tex->op == nir_texop_txf;
   bool gather = tex->op == nir_texop_tg4;
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txl && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txd && !icoord && !gather) {
      fail(c, user, "texture operation");
      return;
   }
   int ci = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   int li = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   int bi = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   int oi = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   int ri = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   int dxi = nir_tex_instr_src_index(tex, nir_tex_src_ddx);
   int dyi = nir_tex_instr_src_index(tex, nir_tex_src_ddy);
   if (ci < 0 || nir_src_bit_size(tex->src[ci].src) != 32) {
      fail(c, user, "texture coordinates");
      return;
   }

   unsigned mask = nir_def_components_read(&tex->def) & 0xf;
   if (!mask)
      return;
   if (gather)
      mask = 0xf;
   unsigned rbits = tex->def.bit_size == 16 ? 16 : 32;
   if (tex->def.bit_size != rbits) {
      fail(c, user, "texture result size");
      return;
   }

   /* coordinates: 32-bit each; a 2D array's layer as a 16-bit integer
    * after them (rounded for samples: floor(layer + 0.5), convert mode 4,
    * as Apple's code) */
   unsigned nc = nir_src_num_components(tex->src[ci].src) - (tex->is_array ? 1 : 0);
   /* coordinates already in consecutive registers (a varying read whole,
    * a vector load): used in place, without the last-use hint */
   bool shared = !tex->is_array;
   struct val *c0 = get_val(c, val_of(c, tex->src[ci].src.ssa, 0), user);
   shared &= c0->kind == VAL_SSA && c0->bits == 32 && !(c0->offset & 1);
   for (unsigned i = 1; i < nc && shared; ++i) {
      struct val *v = val_of(c, tex->src[ci].src.ssa, i);
      shared = v->kind == VAL_SSA && v->bits == 32 && v->index == c0->index &&
               v->offset == c0->offset + 2 * i;
   }
   unsigned cv = 0, cvoff = 0;
   if (c->ntex > 4)
      shared = false; /* a vector of its own, short-lived in r0-r31 (tex_put) */
   if (shared) {
      cv = c0->index;
      cvoff = c0->offset;
   } else {
      cv = new_ssa(c, 32 * nc + (tex->is_array ? 16 : 0));
      for (unsigned i = 0; i < nc; ++i)
         tex_put(c, cv, 2 * i, 32, get_val(c, val_of(c, tex->src[ci].src.ssa, i), user), user);
   }
   if (tex->is_array) {
      struct val *l = get_val(c, val_of(c, tex->src[ci].src.ssa, nc), user);
      if (icoord) {
         xd_ref x = reg_of(c, l, user);
         x.bits = 16;
         struct xd_ins m = {.op = XD_OP_MOV, .nr_srcs = 1};
         m.src[0] = x;
         m.dst = xd_ssa_part(cv, 16, 2 * nc);
         push(c, &m);
      } else {
         struct xd_ins a = {.op = XD_OP_FADD, .nr_srcs = 2};
         a.src[0] = fp_operand(c, l, false, user);
         a.src[1] = xd_imm(0x20, 32); /* 0.5 */
         unsigned h = push_def(c, &a, 32);
         struct xd_ins cvt = {.op = XD_OP_CONVERT, .nr_srcs = 1, .mode = 4};
         cvt.src[0] = xd_ssa(h, 32);
         cvt.dst = xd_ssa_part(cv, 16, 2 * nc);
         push(c, &cvt);
      }
   }

   /* LOD: implicit (0, fragment only), bias (5), level (6), gradients (4) */
   unsigned mode = 0;
   int lodv = -1;
   unsigned ngrad = 0;
   if (dxi >= 0 || dyi >= 0) {
      ngrad = 2 * nir_src_num_components(tex->src[dxi].src);
      /* 2D arrays alike: Apple's gradient2d on a texture2d_array is the
       * array sample (a1) with the same x and y gradients */
      if (dxi < 0 || dyi < 0 || dim == 0 || ngrad != 2 * nc) {
         fail(c, user, "texture gradients");
         return;
      }
      /* interleaved as Apple's: dx.x, dy.x, dx.y, dy.y (, dx.z, dy.z) */
      mode = 4;
      lodv = new_ssa(c, 32 * ngrad);
      for (unsigned i = 0; i < ngrad; ++i) {
         int src = (i & 1) ? dyi : dxi;
         tex_put(c, lodv, 2 * i, 32, get_val(c, val_of(c, tex->src[src].src.ssa, i >> 1), user),
                 user);
      }
   } else if (bi >= 0) {
      mode = 5;
      lodv = tex_reg16(c, get_val(c, val_of(c, tex->src[bi].src.ssa, 0), user), true, user);
   } else if (li >= 0) {
      mode = 6;
      lodv = tex_reg16(c, get_val(c, val_of(c, tex->src[li].src.ssa, 0), user), !icoord, user);
   } else if (icoord || c->stage != MESA_SHADER_FRAGMENT) {
      struct val zero = {.kind = VAL_CONST, .bits = 32, .value = 0, .moved = -1};
      mode = 6;
      lodv = tex_reg16(c, &zero, false, user);
   }

   /* the extra operand: a constant offset (4 bits per coordinate, packed)
    * or the compare reference */
   unsigned extra_kind = 0;
   int extra = -1;
   if (oi >= 0) {
      if (!nir_src_is_const(tex->src[oi].src)) {
         fail(c, user, "texture offset not constant");
         return;
      }
      uint32_t packed = 0;
      for (unsigned i = 0; i < nir_src_num_components(tex->src[oi].src); ++i)
         packed |= (nir_src_comp_as_int(tex->src[oi].src, i) & 0xf) << (4 * i);
      struct val pv = {.kind = VAL_CONST, .bits = 16, .value = packed, .moved = -1};
      extra = tex_reg16(c, &pv, false, user);
      extra_kind = 0x40;
   }
   if (ri >= 0) {
      /* the reference (32-bit), then the offset (16-bit) if any: one group */
      struct val *r = get_val(c, val_of(c, tex->src[ri].src.ssa, 0), user);
      unsigned g = new_ssa(c, extra >= 0 ? 48 : 32);
      tex_put(c, g, 0, 32, r, user);
      if (extra >= 0) {
         struct xd_ins m = {.op = XD_OP_MOV, .nr_srcs = 1};
         m.src[0] = xd_ssa_part(extra, 16, 0);
         m.dst = xd_ssa_part(g, 16, 2);
         push(c, &m);
      }
      extra = g;
      extra_kind |= 0x80;
   }

   struct xd_ins t = {.op = XD_OP_TEX, .nr_srcs = 3, .slot = T, .count = S,
                      .format = dim | (flag << 2) | (icoord << 3), .mode = mode, .mask = mask,
                      .tt = gather ? 0x40 | (tex->component << 4) : 0, .cc = extra_kind,
                      .inv = shared};
   t.src[0] = xd_ssa_part(cv, 32 * nc + (tex->is_array ? 16 : 0), cvoff);
   t.src[1] = lodv >= 0 ? xd_ssa_part(lodv, mode == 4 ? 32 * ngrad : 16, 0) : xd_imm(0, 16);
   t.src[2] = extra >= 0 ? xd_ssa_part(extra, extra_kind == 0xc0 ? 48
                                              : extra_kind == 0x80 ? 32 : 16, 0)
                         : xd_imm(0, 16);
   unsigned d = push_def(c, &t, rbits * util_bitcount(mask));
   unsigned k = 0;
   for (unsigned i = 0; i < 4; ++i) {
      if (!(mask >> i & 1))
         continue;
      struct val r = ssa_val(d, rbits);
      r.offset = (rbits / 16) * k++;
      if (c->ntex > 4) {
         /* a texture's result lands in r0-r31 (the instruction's 6-bit
          * field) and nothing there spills: with many samples live at
          * once (dEQP's eight samplers in one struct) they filled the low
          * registers. Copied out at once, the components live anywhere. */
         struct xd_ins m = {.op = XD_OP_MOV, .nr_srcs = 1, .keep = true};
         m.src[0] = xd_ssa_part(d, rbits, r.offset);
         r = ssa_val(push_def(c, &m, rbits), rbits);
      }
      *val_of(c, &tex->def, i) = r;
   }
}

static void
select_cf_list(struct isel *c, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         select_block(c, nir_cf_node_as_block(node));
         break;
      case nir_cf_node_if:
         select_if(c, nir_cf_node_as_if(node));
         break;
      case nir_cf_node_loop:
         select_loop(c, nir_cf_node_as_loop(node));
         break;
      default:
         fprintf(stderr, "xd: control-flow node\n");
         c->failed = true;
      }
      if (c->failed)
         return;
   }
}

/*
 * Several colour attachments of any format (xd_binary.rt_*), as Apple's
 * compiler for the A11 does it (docs/G10-TILE-STORES.md, sections 2, 3 and
 * 6). Each attachment has a pair of ordering bits in wait_pix/signal_pix
 * (48/58 MM): attachment 0 0c, 1 30, 2 c0, 3-7 share 03; the high bit
 * orders reads, the low bit writes.
 */
static unsigned
rt_pair(unsigned a)
{
   return a == 0 ? 0x0c : a == 1 ? 0x30 : a == 2 ? 0xc0 : 0x03;
}

static void
push_pix(struct isel *c, unsigned op, unsigned mask)
{
   struct xd_ins w = {.op = XD_OP_WAIT_PIX, .label = op | mask << 8};
   if (c->s->rt_nowait)
      return;
   push(c, &w);
}

/* the formats whose tile holds raw 16-bit values (0: 8-bit integers, 1:
 * 16-bit floats and integers, 12/13: RG11B10F, RGB9E5, which Apple stores
 * from halves) and the 32-bit ones (2); the normalised formats take either */
static unsigned
rt_raw_bits(unsigned F)
{
   return F == 0 || F == 1 || F == 12 || F == 13 ? 16 : F == 2 ? 32 : 0;
}

/* x (16-bit) extended to 32 bits from its low `from` bits into dst: 0 + x
 * (Apple's zero-extension), & 0xff, or (x << (32 - from)) >> (32 - from)
 * (Apple's 8-bit tile reads: 2e .. 18 bfi, ee .. 18 asr) */
static void
rt_extend(struct isel *c, xd_ref x, unsigned from, bool sign, xd_ref dst)
{
   struct xd_ins z = {.op = XD_OP_IADD, .nr_srcs = 2};
   z.src[0] = xd_imm(0, 32);
   z.src[1] = x;
   if (from == 16 && !sign) {
      z.dst = dst;
      push(c, &z);
      return;
   }
   unsigned u = push_def(c, &z, 32);
   if (!sign) {
      struct xd_ins m = {.op = XD_OP_BITOP, .nr_srcs = 2, .tt = 0x8};
      m.src[0] = xd_ssa(u, 32);
      m.src[1] = xd_imm(0xff, 32);
      m.dst = dst;
      push(c, &m);
      return;
   }
   struct xd_ins l = {.op = XD_OP_BFI, .nr_srcs = 3};
   l.src[0] = xd_imm(0, 32);
   l.src[1] = xd_ssa(u, 32);
   l.src[2] = xd_imm(32 - from, 32);
   unsigned h = push_def(c, &l, 32);
   struct xd_ins r = {.op = XD_OP_ASR, .nr_srcs = 2};
   r.src[0] = xd_ssa(h, 32);
   r.src[1] = xd_imm(32 - from, 32);
   r.dst = dst;
   push(c, &r);
}

/*
 * A value converted between register sizes for attachment a, into dst (a
 * part of a vector, or a new value); load: from a tile read, otherwise to
 * a store. Floats: fp32 <-> fp16 (the fp32 add of -0.0 with each side's
 * size, Apple's f2h; Apple also saturates finite values to +-65504 first,
 * GL leaves the overflow undefined). Integers to the tile: 16-bit
 * formats the low half (Apple clamps to the format's range first, which
 * GL leaves undefined), 8-bit formats the low byte (Apple's sint8 store
 * masks with & 0xff: 7e .. 3f 80 30); to 32 bits extended. Integers from
 * the tile: 16-bit values zero- or sign-extended, 8-bit ones from their low
 * byte (Apple's reads: & 0xff, or << 24 then >> 24: only those bits are
 * the value).
 */
static void
rt_convert(struct isel *c, unsigned a, struct val *v, unsigned bits, xd_ref dst, bool load)
{
   const bool integer = c->s->rt_int[a] != 0, sign = c->s->rt_int[a] == 2;
   const bool byte = c->s->rt_format[a] == 0;
   const unsigned vb = reg_bits(v->bits);
   struct xd_ins t = {.nr_srcs = 1};
   t.dst = dst;
   if (v->kind == VAL_CONST) {
      uint32_t k = (uint32_t)v->value;
      if (integer && vb == 16 && bits == 32)
         k = sign ? (uint32_t)(int32_t)(int16_t)k : k & 0xffff;
      else if (integer && bits == 16 && byte)
         k &= 0xff;
      else if (!integer && vb == 32 && bits == 16)
         k = _mesa_float_to_half(uif(k));
      else if (!integer && vb == 16 && bits == 32)
         k = fui(_mesa_half_to_float(k));
      t.op = XD_OP_MOV_IMM;
      t.src[0] = xd_imm(bits == 16 ? k & 0xffff : k, bits);
      push(c, &t);
      return;
   }
   if (integer) {
      xd_ref x = reg_of(c, v, NULL);
      if (!load && bits == 16 && byte) {
         x.bits = 16;
         t.op = XD_OP_BITOP;
         t.tt = 0x8;
         t.nr_srcs = 2;
         t.src[0] = x;
         t.src[1] = xd_imm(0xff, 16);
         push(c, &t);
         return;
      }
      if (load && vb == 16 && byte) {
         /* from the low byte, to 32 bits, or 16 (its low half) */
         if (bits == 32) {
            rt_extend(c, x, 8, sign, dst);
            return;
         }
         unsigned w = new_ssa(c, 32);
         rt_extend(c, x, 8, sign, xd_ssa(w, 32));
         t.op = XD_OP_MOV;
         t.src[0] = xd_ssa(w, 16);
         push(c, &t);
         return;
      }
      if (vb == 16 && bits == 32) {
         rt_extend(c, x, 16, sign, dst);
         return;
      }
      x.bits = bits; /* the same size, or the low half */
      t.op = XD_OP_MOV;
      t.src[0] = x;
      push(c, &t);
      return;
   }
   if (vb == bits) {
      t.op = XD_OP_MOV;
      t.src[0] = reg_of(c, v, NULL);
      push(c, &t);
      return;
   }
   t.op = XD_OP_FADD;
   t.nr_srcs = 2;
   t.src[0] = fp_operand(c, v, false, NULL);
   t.src[1] = xd_imm(0x80, 32); /* -0.0 */
   push(c, &t);
}

/*
 * The framebuffer read nir_lower_blend makes, attachment a (section 3):
 * wait_pix 00c2 before the program's first tile access, wait_pix with the
 * pair's read bit (08, 20, 80; 02 for 3-7, once: they share it), then one
 * read of every component the format has, in the store's layout and
 * register size (16-bit formats into halves, then widened as the
 * program wants them, as Apple's: f9 38 .. f8 ff then fp16 -> fp32; 79 18
 * .. f8 ff (RGBA8Uint/Sint) then extended from the low byte, rt_convert).
 * Components the format lacks are 0
 * (nir_lower_blend does not use them: it puts 0 or 1 in their place).
 */
static void
select_rt_read(struct isel *c, nir_intrinsic_instr *intr, unsigned a)
{
   struct xd_shader *s = c->s;
   const unsigned bits = intr->def.bit_size;
   if (a >= s->rt_count || !s->rt_comps[a] || s->rt_comps[a] > 4 || (bits != 32 && bits != 16)) {
      fail(c, &intr->instr, "output read");
      return;
   }
   const unsigned F = s->rt_format[a], n = s->rt_comps[a];
   /* (a sample's read: io_semantics.gs_streams = sample + 1) */
   const unsigned tag = rt_sample_tag(c, nir_intrinsic_io_semantics(intr));
   int *tile = tag ? &c->rt_tile_s[a][tag - 1] : &c->rt_tile[a];
   uint8_t *tile_bits = tag ? &c->rt_tile_s_bits[a][tag - 1] : &c->rt_tile_bits[a];
   if (*tile < 0) {
      const unsigned rb = rt_raw_bits(F) ? rt_raw_bits(F) : bits;
      if (!c->w00) {
         push_pix(c, 0x48, 0xc200);
         c->w00 = true;
      }
      /* the attachment's waits before its first read (its samples' reads
       * follow one another, as Apple's per-sample programs) */
      if (!c->rt_read[a] && (a < 3 || !c->group_read))
         push_pix(c, 0x48, rt_pair(a) & 0xaa);
      c->group_read |= a >= 3;
      c->rt_read[a] = true;
      struct xd_ins t = {.op = XD_OP_LD_TILE, .format = F, .slot = s->rt_offset[a],
                         .mask = (1 << n) - 1, .count = a,
                         .smask = tag ? 1 << (tag - 1) : 0};
      /* at least a whole register (a 16-bit vector starts at one) */
      unsigned d = new_ssa(c, MAX2(32, rb * n));
      t.dst = xd_ssa(d, rb * n);
      push(c, &t);
      *tile = d;
      *tile_bits = rb;
   }
   const unsigned rb = *tile_bits;
   for (unsigned i = 0; i < intr->def.num_components; ++i) {
      const unsigned k = nir_intrinsic_component(intr) + i;
      struct val r = ssa_val(*tile, rb);
      r.offset = rb / 16 * k;
      if (k >= n) {
         r = (struct val){.kind = VAL_CONST, .bits = bits, .value = 0, .moved = -1};
      } else if (rb != bits && s->rt_int[a] && bits == 16) {
         r.bits = 16; /* the low half */
      } else if (rb != bits || (s->rt_int[a] && F == 0)) {
         unsigned d = new_ssa(c, bits);
         rt_convert(c, a, &r, bits, xd_ssa(d, bits), true);
         r = ssa_val(d, bits);
      }
      *val_of(c, &intr->def, i) = r;
   }
}

/*
 * The fragment tail with colour attachments (xd_binary.rt_count, sections
 * 2 and 6): each attachment written gets one store of the components it
 * has that the program wrote (the write mask, packed in consecutive
 * registers anywhere in r0-r31), with its format and byte offset, in
 * registers of the size the format takes: 16-bit halves for the raw 16-bit
 * formats, 32-bit for format 2, fp32 or fp16 as the values are for the
 * normalised ones (as the single attachment always was). Then Apple's
 * order and waits, its 4 x RGBA8 tail:
 *
 *    48 00 c2 00 | 48 c0 | 09 62 80 .. | 58 c0 | 48 30 | 09 42 40 .. | 58 30
 *    | 48 0c | 09 22 00 .. | 58 0c | 48 03 | 09 02 c0 .. | 08 01
 *
 * wait_pix 00c2 once (unless a read issued it), the discard and depth
 * output, then attachments 2, 1, 0 each after its pair (the low bit only
 * if it was read: 04, 10, 40), then 7 to 3 after one wait 03 (minus 02 if
 * one of them was read, minus 01 after a discard or depth output, which
 * then has no 58 01: Apple's disc4, dep4, r3d). A store is followed by its
 * pair's signal when another wait follows (Apple's r3d, reading attachment
 * 3 and discarding: its attachment 0 store has no 58 0c, attachment 3's
 * store no wait at all); the last store by the stop.
 */
/* one attachment's tile store of the given colour components (NULL: not
 * written), for the samples in smask (0: all); false without components */
static bool
rt_store(struct isel *c, unsigned a, struct val *const col[4], unsigned smask, struct xd_ins *out)
{
   struct xd_shader *s = c->s;
   const unsigned F = s->rt_format[a], n = MIN2(s->rt_comps[a], 4);
   unsigned mask = 0, bits = rt_raw_bits(F);
   for (unsigned k = 0; k < n; ++k) {
      if (!col[k])
         continue;
      mask |= 1 << k;
      if (!bits && col[k]->bits == 16)
         bits = 16;
   }
   if (!mask)
      return false;
   if (!bits)
      bits = 32;
   const unsigned m = util_bitcount(mask);
   /* the components already consecutive in one vector of that size (a
    * varying read whole, a texture result): stored from it, as Apple's
    * (09 .. from the varying's registers), not copied; not for 8-bit
    * integers, which are masked */
   struct val *v0 = NULL;
   bool inplace = !(s->rt_int[a] && F == 0);
   for (unsigned k = 0, j = 0; k < n && inplace; ++k) {
      if (!(mask >> k & 1))
         continue;
      struct val *v = col[k];
      if (!v0)
         v0 = v;
      inplace = v->kind == VAL_SSA && v->bits == bits && v->index == v0->index &&
                v->offset == v0->offset + bits / 16 * j++ && !(v0->offset & 1);
   }
   /* (a lone 16-bit value may sit in an odd half: the store starts at a
    * register, as every Apple tile access does) */
   /* (&& rather than &=: a constant component has no SSA index to look
    * at; fbo.render's float clears crashed here) */
   inplace = inplace && v0 && v0->kind == VAL_SSA &&
             (bits == 32 || s->ssa_bits[v0->index] >= 32);
   *out = (struct xd_ins){.op = XD_OP_ST_TILE, .nr_srcs = 1, .format = F,
                          .slot = s->rt_offset[a], .mask = mask, .count = a, .smask = smask};
   if (inplace) {
      out->src[0] = xd_ssa_part(v0->index, bits * m, v0->offset);
      return true;
   }
   unsigned vec = new_ssa(c, MAX2(32, bits * m)), j = 0;
   for (unsigned k = 0; k < n; ++k) {
      if (mask >> k & 1) {
         rt_convert(c, a, get_val(c, col[k], NULL), bits,
                    xd_ssa_part(vec, bits, bits / 16 * j), false);
         j++;
      }
   }
   out->src[0] = xd_ssa(vec, bits * m);
   return true;
}

static void
emit_rt_tail(struct isel *c)
{
   struct xd_shader *s = c->s;
   struct xd_ins st[8][4];
   unsigned nst[8] = {0};
   bool group = false, any = false;

   for (unsigned a = 0; a < s->rt_count; ++a) {
      if (c->ps_mask[a]) {
         /* multisampled blending: each sample's value with its own mask */
         for (unsigned smp = 0; smp < 4; ++smp)
            if ((c->ps_mask[a] >> smp & 1) &&
                rt_store(c, a, c->color_s[a][smp], 1 << smp, &st[a][nst[a]]))
               nst[a]++;
      } else if (rt_store(c, a, c->color[a], 0, &st[a][0])) {
         nst[a] = 1;
      }
      if (nst[a]) {
         group |= a >= 3;
         any = true;
      }
   }

   const bool zs = c->keep >= 0 || c->frag_depth;
   if (!c->w00 && (any || zs))
      push_pix(c, 0x48, 0xc200);
   c->w00 = true;
   if (zs)
      emit_zs(c, false, group);

   static const uint8_t order[8] = {2, 1, 0, 7, 6, 5, 4, 3};
   int prev = -1;
   bool group_waited = false;
   for (unsigned o = 0; o < 8; ++o) {
      const unsigned a = order[o];
      if (!nst[a])
         continue;
      unsigned w;
      if (a < 3) {
         w = rt_pair(a) & (c->rt_read[a] ? 0x55 : 0xff);
      } else {
         w = group_waited ? 0 : 0x03 & ~(c->group_read ? 0x02 : 0) & ~(zs ? 0x01 : 0);
         group_waited = true;
      }
      if (w) {
         if (prev >= 0)
            push_pix(c, 0x58, rt_pair(prev));
         push_pix(c, 0x48, w);
      }
      for (unsigned k = 0; k < nst[a]; ++k)
         push(c, &st[a][k]);
      prev = a;
   }
}

bool
xd_select(nir_shader *nir, struct xd_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);

   struct isel c = {.s = s, .nr_regions = 1, .stage = nir->info.stage, .vertex_id = -1,
                    .instance_id = -1,
                    .keep = -1, .tile = -1, .rt_tile = {-1, -1, -1, -1, -1, -1, -1, -1},
                    .has_cf = exec_list_length(&impl->body) != 1};
   memset(c.rt_tile_s, 0xff, sizeof(c.rt_tile_s)); /* -1: not read */
   nir_foreach_block(block, impl)
      nir_foreach_instr(instr, block)
         c.ntex += instr->type == nir_instr_type_tex;
   c.vals = calloc(impl->ssa_alloc * 4, sizeof(struct val));
   c.parent = calloc(1, sizeof(uint32_t));

   if (c.stage == MESA_SHADER_VERTEX || c.stage == MESA_SHADER_FRAGMENT) {
      /* varyings packed, as Apple's pipelines: vertex slot = 4 + offset
       * (position 0-3), fragment slot = 1 + offset (slot 0 is the vertex's
       * slot 3, the position's w) */
      nir_variable_mode mode =
         c.stage == MESA_SHADER_VERTEX ? nir_var_shader_out : nir_var_shader_in;
      unsigned next = 4;
      if (c.stage == MESA_SHADER_FRAGMENT) {
         /* Apple's fragment layout: slot 0 = w if there are varyings, then
          * z if the program reads it, then the varyings */
         bool z = false, w = false;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_frag_coord) {
                  const unsigned r = nir_def_components_read(&nir_instr_as_intrinsic(instr)->def);
                  z |= r & 4;
                  w |= r & 8;
               }
            }
         }
         /* w: only with perspective varyings (flat or noperspective alone:
          * the varyings start at slot 0, Apple's flatonly/noperonly) */
         s->frag_w = s->frag_vary = false;
         nir_foreach_variable_with_modes(var, nir, nir_var_shader_in) {
            if (var->data.location < VARYING_SLOT_VAR0)
               continue;
            s->frag_vary = true;
            s->frag_w |= var->data.interpolation != INTERP_MODE_FLAT &&
                         var->data.interpolation != INTERP_MODE_NOPERSPECTIVE;
         }
         /* gl_FragCoord.w: w's slot even without perspective varyings (as
          * Apple's position.w: 11 .. 40 80 from slot 0) */
         if (s->frag_w_in)
            w = s->frag_w_in > 0;
         s->frag_w |= w;
         next = s->frag_w ? 1 : 0;
         if (s->frag_z_in)
            z = s->frag_z_in > 0;   /* the driver's varying table */
         if (z)
            c.z_slot = next++;
      }
      /* vertex outputs grouped as Apple's compiler groups them (and the
       * PPP varying words count them): perspective, then flat, then
       * noperspective, each in location order; fragment inputs in location
       * order (the varying table maps one onto the other) */
      for (unsigned pass = 0; pass < (c.stage == MESA_SHADER_VERTEX ? 3 : 1); ++pass)
      for (unsigned loc = VARYING_SLOT_VAR0; loc < VARYING_SLOT_MAX; ++loc) {
         nir_foreach_variable_with_modes(var, nir, mode) {
            unsigned kind = var->data.interpolation == INTERP_MODE_FLAT ? 1
                            : var->data.interpolation == INTERP_MODE_NOPERSPECTIVE ? 2 : 0;
            if (c.stage == MESA_SHADER_VERTEX && kind != pass)
               continue;
            if (var->data.location == (int)loc) {
               c.io_slot[loc] = next;
               c.io_count[loc] = glsl_get_components(var->type);
               c.io_mode[loc] = var->data.interpolation == INTERP_MODE_FLAT ? 2
                                : var->data.interpolation == INTERP_MODE_NOPERSPECTIVE ? 1 : 0;
               c.io_flags[loc] = var->data.sample ? 0x01 : var->data.centroid ? 0x02 : 0;
               for (unsigned k = 0; k < 2; ++k)
                  c.vary[loc][k] = (struct val){.kind = VAL_NONE, .moved = -1};
               for (unsigned k = 0; k < 4; ++k)
                  c.vary_c[loc][k] = (struct val){.kind = VAL_NONE, .moved = -1};
               next += c.io_count[loc];
            }
         }
      }
      c.io_slot[VARYING_SLOT_POS] = 0;
      /* gl_PointCoord: the sprite's coordinate after the varyings, two
       * components read without perspective (the varying table's
       * point-sprite entry, xd_draw.c) */
      if (c.stage == MESA_SHADER_FRAGMENT) {
         bool pntc = false;
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   (nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_point_coord ||
                    nir_instr_as_intrinsic(instr)->intrinsic ==
                       nir_intrinsic_load_point_coord_maybe_flipped))
                  pntc = true;
            }
         }
         if (pntc) {
            c.io_slot[VARYING_SLOT_PNTC] = next;
            c.io_count[VARYING_SLOT_PNTC] = 2;
            c.io_mode[VARYING_SLOT_PNTC] = 1;
            c.io_flags[VARYING_SLOT_PNTC] = 0;
            for (unsigned k = 0; k < 2; ++k)
               c.vary[VARYING_SLOT_PNTC][k] = (struct val){.kind = VAL_NONE, .moved = -1};
            next += 2;
            s->frag_vary = true;   /* the pipeline has a varying table */
         }
      }
      /* a point size: after the varyings (as Mesa's PowerVR driver places
       * it; the driver's OUTPUT_SEL bit 18 points the PPP at it) */
      if (c.stage == MESA_SHADER_VERTEX) {
         nir_foreach_variable_with_modes(var, nir, nir_var_shader_out) {
            if (var->data.location == VARYING_SLOT_PSIZ) {
               c.io_slot[VARYING_SLOT_PSIZ] = next;
               c.io_count[VARYING_SLOT_PSIZ] = 1;
               next++;
            }
         }
      }
   }
   if (c.stage == MESA_SHADER_VERTEX) {
      /* vertex_id arrives in r5 */
      struct xd_ins t = {.op = XD_OP_PRELOAD};
      c.vertex_id = push_def(&c, &t, 32);
      s->ssa_fixed[c.vertex_id] = 10;
      /* instance_id in r6 (docs/G10-ISA.md "Graphics I/O"; the draw
       * command's instance index, from 0), for shaders that read it */
      bool inst = false;
      nir_foreach_block(block, impl)
         nir_foreach_instr(instr, block)
            inst |= instr->type == nir_instr_type_intrinsic &&
                    nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_instance_id;
      if (inst) {
         struct xd_ins ti = {.op = XD_OP_PRELOAD};
         c.instance_id = push_def(&c, &ti, 32);
         s->ssa_fixed[c.instance_id] = 12;
      }
   }

   if (exec_list_length(&impl->body) != 1) {
      /* control flow: r0 is the execution-mask counter, 0 = on. Zeroed as
       * 32 bits, as Apple's compiler does: the hardware reads all of r0,
       * and with only r0l zeroed the junk in r0h leaves every thread off
       * after the first mask instruction (the job never ends). */
      s->reserved = 2;
      struct xd_ins t = {.op = XD_OP_MOV_IMM, .nr_srcs = 1};
      t.dst = (xd_ref){.kind = XD_REF_REG, .bits = 32, .index = 0};
      t.src[0] = xd_imm(0, 32);
      push(&c, &t);
   }

   if (c.stage == MESA_SHADER_FRAGMENT) {
      /* discard: a keep variable, 1 until a discard clears it */
      bool discards = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            discards |= op == nir_intrinsic_terminate || op == nir_intrinsic_terminate_if ||
                        op == nir_intrinsic_demote || op == nir_intrinsic_demote_if;
         }
      }
      if (discards) {
         /* the keep flag is the pixel's sample mask (bit 0 the one
          * sample; measured on the GPU 2026-11-24: 0x2400, the fp16 reading
          * of Apple's immediate 01, discarded every pixel), 0 to discard */
         c.keep = new_ssa(&c, 32);
         struct xd_ins t = {.op = XD_OP_MOV_IMM, .nr_srcs = 1};
         t.src[0] = xd_imm(0xffff, 32);
         t.dst = xd_ssa(c.keep, 32);
         push(&c, &t);
      }
   }

   select_cf_list(&c, &impl->body);

   if (c.stage == MESA_SHADER_FRAGMENT && s->rt_count) {
      emit_rt_tail(&c);
   } else if (c.stage == MESA_SHADER_FRAGMENT) {
      /* Apple's fragment tail: [discard: the keep flag in r0l, wait_pix
       * 00c2, wait_pix 01, c1 fe 00 23, 58 01 00 00 (fs_discard)], the
       * colour from r0 (fixed), wait_pix [00c2 without discard] 0c, the
       * tile store (BGRA8Unorm; fp32 colour 09 02 .. f2 ff, fp16 .. f0 ff) */
      struct xd_ins w00 = {.op = XD_OP_WAIT_PIX, .label = 0x00c20048};
      if ((c.keep >= 0 || c.frag_depth) && c.tile < 0) {
         push(&c, &w00);
         emit_zs(&c, true, false);
      }
      unsigned cbits = 32;
      for (unsigned i = 0; i < 4; ++i)
         if (c.color[0][i] && c.color[0][i]->bits == 16)
            cbits = 16;
      unsigned step = cbits / 16;
      /* the colour already one whole vector (a texture result) in a program
       * without control flow or discard (nothing else needs r0 meanwhile):
       * pin that vector to r0 instead of copying it there */
      bool whole = exec_list_length(&impl->body) == 1 && c.keep < 0 && !c.frag_depth;
      for (unsigned i = 0; i < 4 && whole; ++i) {
         struct val *v = c.color[0][i];
         whole = v && v->kind == VAL_SSA && v->bits == cbits && v->offset == step * i &&
                 v->index == c.color[0][0]->index && s->ssa_bits[v->index] == 4 * cbits &&
                 s->ssa_fixed[v->index] < 0;
      }
      unsigned col;
      if (whole) {
         col = c.color[0][0]->index;
         s->ssa_fixed[col] = 0;
      } else {
         col = new_ssa(&c, 4 * cbits);
         /* from r0 as Apple's, except under control flow (r0 is the mask
          * counter: Apple stores from r5 there) */
         if (!c.has_cf)
            s->ssa_fixed[col] = 0;
      }
      for (unsigned i = 0; i < 4 && !whole; ++i) {
         struct val *v = c.color[0][i];
         struct xd_ins t = {.nr_srcs = 1};
         if (!v || v->kind == VAL_CONST) {
            uint32_t k = v ? (uint32_t)v->value : 0;
            if (v && v->bits == 32 && cbits == 16)
               k = _mesa_float_to_half(uif(k));
            t.op = XD_OP_MOV_IMM;
            t.src[0] = xd_imm(k, cbits);
         } else if (v->bits == 32 && cbits == 16) {
            t.op = XD_OP_FADD; /* an fp32 component among halves: converted */
            t.nr_srcs = 2;
            t.src[0] = fp_operand(&c, v, false, NULL);
            t.src[1] = xd_imm(0x80, 32);
         } else {
            t.op = XD_OP_MOV;
            t.src[0] = reg_of(&c, v, NULL);
            /* with a tile read the tile and the colour share r0-r3: the
             * coalescer moved a component's computation onto the colour's
             * register, ahead of the tile's last read (alpha 0.25 read back
             * as the destination's alpha, dEQP's DST_ALPHA cases) */
            t.keep = c.tile >= 0;
         }
         t.dst = xd_ssa_part(col, cbits, step * i);
         push(&c, &t);
      }
      if (c.tile >= 0) {
         /* a discard with a tile read: between the read and the store, as
          * Apple's (only ALU work moves across it) */
         if (c.keep >= 0 || c.frag_depth)
            emit_zs(&c, false, false);
         struct xd_ins w04 = {.op = XD_OP_WAIT_PIX, .label = 0x00000448};
         push(&c, &w04);
      } else {
         if (c.keep < 0 && !c.frag_depth)
            push(&c, &w00);   /* (with a discard or depth: issued before it) */
         struct xd_ins w1 = {.op = XD_OP_WAIT_PIX, .label = 0x00000c48};
         push(&c, &w1);
      }
      struct xd_ins st = {.op = XD_OP_ST_TILE, .nr_srcs = 1, .format = 4, .mask = 0xf};
      st.src[0] = xd_ssa(col, 4 * cbits);
      push(&c, &st);
   }
   {
      /* the last texture instruction kills helper invocations (Apple's
       * byte 5 bit 3) */
      struct xd_ins *last = NULL;
      bool derivs = false;
      xd_foreach_ins(s, I) {
         if (I->op == XD_OP_TEX)
            last = I;
         derivs |= I->op == XD_OP_FOP && (I->fop == 0x4 || I->fop == 0x6);
      }
      /* derivatives read the helpers' values (the scheduler may move an
       * independent sample past them): keep the helpers throughout */
      if (derivs)
         last = NULL;
      /* fragment programs only: a vertex program has no helper
       * invocations (Apple's vertex sample: byte 5 = 04, no 08) */
      if (last && c.stage == MESA_SHADER_FRAGMENT)
         last->last = true;
   }
   if (c.stage == MESA_SHADER_VERTEX && !c.failed) {
      /* past 32 output slots, Apple's programs store the outputs in slot
       * order and put 08 00 before the first store to slot 32 and to 64
       * (its compiler's output for 8 to 20 vec4 varyings, 2026-11-27). The
       * stores are the program's last instructions (outputs lowered to
       * temporaries): sorted, they move after the rest, before allocation */
      struct xd_ins *ins = util_dynarray_begin(&s->ins);
      const unsigned n = util_dynarray_num_elements(&s->ins, struct xd_ins);
      unsigned nst = 0, last_cf = 0, first_st = n;
      bool past32 = false;
      for (unsigned i = 0; i < n; ++i) {
         if (ins[i].op == XD_OP_MASK || ins[i].op == XD_OP_JMP_ANY ||
             ins[i].op == XD_OP_JMP_NONE || ins[i].op == XD_OP_LABEL)
            last_cf = i + 1;
         if (ins[i].op == XD_OP_ST_VAR) {
            first_st = MIN2(first_st, i);
            past32 |= ins[i].slot >= 32;
            nst++;
         }
      }
      if (past32 && first_st < last_cf) {
         fail(&c, NULL, "vertex outputs past slot 31 inside control flow");
      } else if (past32) {
         struct xd_ins *st = malloc(nst * sizeof(*st));
         unsigned j = 0, k = 0;
         for (unsigned i = 0; i < n; ++i) {
            if (ins[i].op == XD_OP_ST_VAR)
               st[k++] = ins[i];
            else
               ins[j++] = ins[i];
         }
         for (unsigned a = 1; a < nst; ++a)        /* insertion sort by slot */
            for (unsigned b = a; b > 0 && st[b - 1].slot > st[b].slot; --b) {
               struct xd_ins t = st[b];
               st[b] = st[b - 1];
               st[b - 1] = t;
            }
         s->ins.size = j * sizeof(struct xd_ins);
         for (unsigned a = 0; a < nst; ++a) {
            if (a && st[a - 1].slot / 32 != st[a].slot / 32) {
               struct xd_ins f = {.op = XD_OP_ST_VAR_FENCE};
               util_dynarray_append(&s->ins, struct xd_ins, f);
            }
            util_dynarray_append(&s->ins, struct xd_ins, st[a]);
         }
         free(st);
      }
   }
   if (c.stage == MESA_SHADER_VERTEX) {
      /* bit 7 on the last output */
      struct xd_ins *last = NULL;
      xd_foreach_ins(s, I)
         if (I->op == XD_OP_ST_VAR)
            last = I;
      if (last)
         last->last = true;
   }

   emit(&c, XD_OP_STOP);
   free(c.vals);
   free(c.parent);
   return !c.failed;
}
