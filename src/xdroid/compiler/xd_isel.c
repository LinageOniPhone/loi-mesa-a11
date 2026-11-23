/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Instruction selection: NIR (scalar, one block for now) to xd_ins.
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

enum val_kind {
   VAL_NONE,
   VAL_SSA,      /* in a virtual register */
   VAL_UNIFORM,  /* a uniform register */
   VAL_CONST,    /* a constant */
   VAL_EXTENDED, /* (ssa 32-bit) extended to 64, << shift */
   VAL_SR,       /* a special register, read with get_sr on first use */
};

struct val {
   enum val_kind kind;
   uint8_t bits;
   uint32_t index; /* SSA index or uniform half */
   uint64_t value; /* constant */
   bool sext;
   uint8_t shift;
   uint8_t sr;
   int32_t moved;  /* VAL_UNIFORM/VAL_SR: SSA of its copy in registers, or -1 */
};

struct isel {
   struct xd_shader *s;
   struct val *vals;  /* per NIR def: scalars, and component 0..3 of vectors */
   bool failed;
};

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
   nir_print_instr(instr, stderr);
   fprintf(stderr, "\n");
   c->failed = true;
}

static unsigned
new_ssa(struct isel *c, unsigned bits)
{
   struct xd_shader *s = c->s;
   unsigned i = s->nr_ssa++;
   s->ssa_bits = realloc(s->ssa_bits, s->nr_ssa);
   s->ssa_bits[i] = bits;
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

static unsigned new_ssa(struct isel *c, unsigned bits);
static struct xd_ins *emit(struct isel *c, enum xd_op op);

/* A register holding a value (moving uniforms and constants in) */
static xd_ref
reg_of(struct isel *c, struct val *v, nir_instr *user)
{
   switch (v->kind) {
   case VAL_SSA:
      return xd_ssa(v->index, v->bits);
   case VAL_SR: {
      if (v->moved < 0) {
         unsigned d = new_ssa(c, 32);
         struct xd_ins *I = emit(c, XD_OP_GET_SR);
         I->dst = xd_ssa(d, 32);
         I->sr = v->sr;
         v->moved = d;
      }
      if (v->bits == 64) { /* a 64-bit special register: zero-extended */
         v->kind = VAL_EXTENDED;
         v->index = v->moved;
         fail(c, user, "64-bit special register used directly");
      }
      return xd_ssa(v->moved, 32);
   }
   case VAL_UNIFORM: {
      if (v->moved < 0) {
         unsigned d = new_ssa(c, v->bits);
         struct xd_ins *I = emit(c, XD_OP_MOV_U);
         I->dst = xd_ssa(d, v->bits);
         I->src[0] = xd_uniform(v->index, v->bits);
         I->nr_srcs = 1;
         v->moved = d;
      }
      return xd_ssa(v->moved, v->bits);
   }
   case VAL_CONST: {
      if (v->bits > 32 && (v->value >> 32)) {
         fail(c, user, "64-bit constant");
         return xd_imm(0, 32);
      }
      unsigned bits = v->bits == 64 ? 32 : v->bits;
      unsigned d = new_ssa(c, bits);
      struct xd_ins *I = emit(c, XD_OP_MOV_IMM);
      I->dst = xd_ssa(d, bits);
      I->src[0] = xd_imm((uint32_t)v->value, bits);
      I->nr_srcs = 1;
      return xd_ssa(d, bits);
   }
   default:
      fail(c, user, "operand kind");
      return xd_imm(0, 32);
   }
}

static xd_ref
as_reg(struct isel *c, nir_def *def, nir_instr *user)
{
   return reg_of(c, val_of(c, def, 0), user);
}

/* A special register's value as a 32-bit SSA (reading it now if needed) */
static struct val *
sr_as_ssa(struct isel *c, struct val *v, nir_instr *user)
{
   if (v->kind == VAL_SR) {
      unsigned bits = v->bits;
      v->bits = 32;
      xd_ref r = reg_of(c, v, user);
      *v = (struct val){.kind = bits == 64 ? VAL_EXTENDED : VAL_SSA,
                        .bits = bits, .index = r.index, .moved = -1};
   }
   return v;
}

/* An ALU operand: a register, or an 8-bit immediate where allowed */
static xd_ref
alu_src(struct isel *c, nir_alu_src *src, bool imm8, bool fp, nir_instr *user)
{
   nir_def *def = src->src.ssa;
   struct val *v = sr_as_ssa(c, val_of(c, def, src->swizzle[0]), user);
   if (v->kind == VAL_CONST && imm8) {
      if (!fp && v->value < 0x100)
         return xd_imm((uint32_t)v->value, v->bits);
      /* fp: Apple's 8-bit float (sign, exponent bias 3, 4-bit mantissa) */
      if (fp && v->bits == 32) {
         union { float f; uint32_t u; } x = {.u = (uint32_t)v->value};
         for (unsigned e8 = 0; e8 < 256; ++e8) {
            unsigned e = (e8 >> 4) & 7, m = e8 & 0xf;
            float y = e == 0 ? (m / 16.0f) * 0.25f
                             : (1.0f + m / 16.0f) * (float)(1 << e) / 8.0f;
            if (e8 & 0x80)
               y = -y;
            if (y == x.f)
               return xd_imm(e8, 32);
         }
      }
   }
   return reg_of(c, v, user);
}

static void
set_ssa(struct isel *c, nir_def *def, unsigned index)
{
   *val_of(c, def, 0) = (struct val){.kind = VAL_SSA, .bits = def->bit_size,
                                     .index = index, .moved = -1};
}

static void
select_alu(struct isel *c, nir_alu_instr *alu)
{
   nir_def *def = &alu->def;
   unsigned bits = def->bit_size;
   struct val *srcv = sr_as_ssa(c, val_of(c, alu->src[0].src.ssa, alu->src[0].swizzle[0]),
                                &alu->instr);
   struct val *dstv = val_of(c, def, 0);

   if (def->num_components != 1) {
      fail(c, &alu->instr, "vector ALU");
      return;
   }

   switch (alu->op) {
   case nir_op_u2u32:
      if (srcv->kind == VAL_EXTENDED && srcv->shift == 0) { /* truncation */
         *dstv = (struct val){.kind = VAL_SSA, .bits = 32, .index = srcv->index,
                              .moved = -1};
         return;
      }
      if (srcv->bits == 32) {
         *dstv = *srcv;
         return;
      }
      break;

   case nir_op_unpack_64_2x32_split_x:
      /* the low half of a zero-extended 32-bit value is the value */
      if (srcv->kind == VAL_EXTENDED && srcv->shift == 0) {
         *dstv = (struct val){.kind = VAL_SSA, .bits = 32, .index = srcv->index,
                              .moved = -1};
         return;
      }
      break;

   case nir_op_pack_64_2x32_split: {
      /* (x, 0): x zero-extended to 64 bits */
      struct val *hi = val_of(c, alu->src[1].src.ssa, alu->src[1].swizzle[0]);
      if (srcv->kind == VAL_SSA && srcv->bits == 32 && hi->kind == VAL_CONST &&
          hi->value == 0) {
         *dstv = (struct val){.kind = VAL_EXTENDED, .bits = 64, .index = srcv->index,
                              .moved = -1};
         return;
      }
      break;
   }

   case nir_op_u2u64:
   case nir_op_i2i64:
      if (srcv->kind == VAL_SSA && srcv->bits == 32) {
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
      }
      break;

   case nir_op_iadd: {
      struct val *va = sr_as_ssa(c, val_of(c, alu->src[0].src.ssa, alu->src[0].swizzle[0]),
                                 &alu->instr);
      struct val *vb = sr_as_ssa(c, val_of(c, alu->src[1].src.ssa, alu->src[1].swizzle[0]),
                                 &alu->instr);
      if (va->kind == VAL_EXTENDED || va->kind == VAL_CONST) { /* commute */
         struct val *tv = va; va = vb; vb = tv;
      }
      struct xd_ins *I;
      xd_ref A = reg_of(c, va, &alu->instr), B;
      bool b_sext = false;
      unsigned shift = 0;
      if (vb->kind == VAL_EXTENDED) {
         B = xd_ssa(vb->index, 32);
         b_sext = vb->sext;
         shift = vb->shift;
      } else if (vb->kind == VAL_CONST && vb->value < 0x100) {
         B = xd_imm((uint32_t)vb->value, bits);
      } else {
         B = reg_of(c, vb, &alu->instr);
      }
      unsigned d = new_ssa(c, bits);
      I = emit(c, XD_OP_IADD);
      I->dst = xd_ssa(d, bits);
      I->src[0] = A;
      I->src[1] = B;
      I->nr_srcs = 2;
      I->shift = shift;
      I->b_sext = b_sext;
      set_ssa(c, def, d);
      return;
   }

   case nir_op_imul:
      if (bits == 32) {
         struct xd_ins t = {.op = XD_OP_IMUL, .nr_srcs = 2};
         t.src[0] = alu_src(c, &alu->src[0], false, false, &alu->instr);
         t.src[1] = alu_src(c, &alu->src[1], false, false, &alu->instr);
         unsigned d = new_ssa(c, 32);
         t.dst = xd_ssa(d, 32);
         push(c, &t);
         set_ssa(c, def, d);
         return;
      }
      break;

   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      if (bits == 32 || bits == 16) {
         struct xd_ins t = {.op = XD_OP_BITOP, .nr_srcs = 2};
         t.src[0] = alu_src(c, &alu->src[0], false, false, &alu->instr);
         t.src[1] = alu_src(c, &alu->src[1], true, false, &alu->instr);
         t.tt = alu->op == nir_op_iand ? 0x8 : alu->op == nir_op_ior ? 0xe : 0x6;
         unsigned d = new_ssa(c, bits);
         t.dst = xd_ssa(d, bits);
         push(c, &t);
         set_ssa(c, def, d);
         return;
      }
      break;

   case nir_op_fadd:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_fsat: {
      if (bits != 32)
         break;
      enum xd_op op = alu->op == nir_op_fmul ? XD_OP_FMUL
                      : alu->op == nir_op_ffma ? XD_OP_FFMA : XD_OP_FADD;
      struct xd_ins t = {.op = op};
      if (alu->op == nir_op_fsat) { /* fsat(x) = x + -0, saturated */
         t.src[0] = alu_src(c, &alu->src[0], false, true, &alu->instr);
         t.src[1] = xd_imm(0x80, 32);
         t.sat = true;
         t.nr_srcs = 2;
      } else {
         unsigned n = nir_op_infos[alu->op].num_inputs;
         for (unsigned i = 0; i < n; ++i)
            t.src[i] = alu_src(c, &alu->src[i], i == 1, true, &alu->instr);
         t.nr_srcs = n;
      }
      unsigned d = new_ssa(c, 32);
      t.dst = xd_ssa(d, 32);
      push(c, &t);
      set_ssa(c, def, d);
      return;
   }

   case nir_op_fneg:
   case nir_op_fabs: {
      if (bits != 32)
         break;
      /* x * -1 / |x| + -0: a plain fp op with the modifier on A */
      struct xd_ins t = {.op = XD_OP_FADD, .nr_srcs = 2};
      t.src[0] = alu_src(c, &alu->src[0], false, true, &alu->instr);
      t.src[0].neg = alu->op == nir_op_fneg;
      t.src[0].abs = alu->op == nir_op_fabs;
      t.src[1] = xd_imm(0x80, 32); /* -0.0 */
      unsigned d = new_ssa(c, 32);
      t.dst = xd_ssa(d, 32);
      push(c, &t);
      set_ssa(c, def, d);
      return;
   }

   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_ffloor:
   case nir_op_flog2:
   case nir_op_fexp2: {
      if (bits != 32)
         break;
      static const uint8_t fops[] = {
         [nir_op_ffloor] = 0x0, [nir_op_frcp] = 0x8, [nir_op_frsq] = 0x9,
         [nir_op_flog2] = 0xc, [nir_op_fexp2] = 0xd,
      };
      struct xd_ins t = {.op = XD_OP_FOP, .nr_srcs = 1, .fop = fops[alu->op]};
      t.src[0] = alu_src(c, &alu->src[0], false, true, &alu->instr);
      unsigned d = new_ssa(c, 32);
      t.dst = xd_ssa(d, 32);
      push(c, &t);
      set_ssa(c, def, d);
      return;
   }

   case nir_op_mov:
      *dstv = *srcv;
      return;

   default:
      break;
   }
   fail(c, &alu->instr, "ALU");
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
      *base = as_reg(c, addr, user);
}

static void
select_intrinsic(struct isel *c, nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_kernel_input: {
      if (!nir_src_is_const(intr->src[0])) {
         fail(c, &intr->instr, "indirect kernel input");
         return;
      }
      unsigned off = nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0]);
      if (intr->def.num_components != 1 || off % 4) {
         fail(c, &intr->instr, "kernel input layout");
         return;
      }
      *val_of(c, &intr->def, 0) = (struct val){
         .kind = VAL_UNIFORM, .bits = intr->def.bit_size, .index = off / 2,
         .moved = -1};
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
      if (bits != 32 || n != 1) {
         fail(c, &intr->instr, "load size");
         return;
      }
      struct xd_ins t = {.op = XD_OP_LOAD, .nr_srcs = 2, .format = XD_FORMAT_I32,
                         .mask = 1};
      address(c, intr->src[0].ssa, &intr->instr, &t.src[0], &t.src[1]);
      unsigned d = new_ssa(c, 32);
      t.dst = xd_ssa(d, 32);
      push(c, &t);
      set_ssa(c, &intr->def, d);
      return;
   }

   case nir_intrinsic_store_global: {
      nir_def *val = intr->src[0].ssa;
      if (val->bit_size != 32 || val->num_components != 1 ||
          nir_intrinsic_write_mask(intr) != 1) {
         fail(c, &intr->instr, "store size");
         return;
      }
      struct xd_ins t = {.op = XD_OP_STORE, .nr_srcs = 3, .format = XD_FORMAT_I32,
                         .mask = 1};
      t.src[0] = as_reg(c, val, &intr->instr);
      address(c, intr->src[1].ssa, &intr->instr, &t.src[1], &t.src[2]);
      push(c, &t);
      return;
   }

   default:
      fail(c, &intr->instr, "intrinsic");
   }
}

bool
xd_select(nir_shader *nir, struct xd_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);

   struct isel c = {.s = s};
   c.vals = calloc(impl->ssa_alloc * 4, sizeof(struct val));

   if (exec_list_length(&impl->body) != 1) {
      fprintf(stderr, "xd: control flow is not supported yet\n");
      free(c.vals);
      return false;
   }

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.num_components != 1) {
               fail(&c, instr, "vector constant");
               break;
            }
            *val_of(&c, &lc->def, 0) = (struct val){
               .kind = VAL_CONST, .bits = lc->def.bit_size,
               .value = nir_const_value_as_uint(lc->value[0], lc->def.bit_size),
               .moved = -1};
            break;
         }
         case nir_instr_type_alu:
            select_alu(&c, nir_instr_as_alu(instr));
            break;
         case nir_instr_type_intrinsic:
            select_intrinsic(&c, nir_instr_as_intrinsic(instr));
            break;
         case nir_instr_type_undef:
            break;
         case nir_instr_type_jump:
            if (nir_instr_as_jump(instr)->type == nir_jump_return)
               break;
            FALLTHROUGH;
         default:
            fail(&c, instr, "instruction type");
         }
         if (c.failed)
            break;
      }
   }

   emit(&c, XD_OP_STOP);
   free(c.vals);
   return !c.failed;
}
