/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Text listing of xd_ins, for debugging.
 */

#include "xd_compiler.h"

static const char *const names[] = {
   [XD_OP_FADD] = "fadd",     [XD_OP_FMUL] = "fmul",       [XD_OP_FFMA] = "ffma",
   [XD_OP_FOP] = "fop",       [XD_OP_IADD] = "iadd",       [XD_OP_IMUL] = "imul",
   [XD_OP_BITOP] = "bitop",   [XD_OP_MOV_IMM] = "mov_imm", [XD_OP_MOV_U] = "mov_u",
   [XD_OP_GET_SR] = "get_sr", [XD_OP_LOAD] = "load",       [XD_OP_STORE] = "store",
   [XD_OP_WAIT] = "wait",     [XD_OP_STOP] = "stop",
};

static void
ref(FILE *fp, xd_ref r)
{
   if (r.neg)
      fprintf(fp, "-");
   if (r.abs)
      fprintf(fp, "|");
   switch (r.kind) {
   case XD_REF_SSA:
      fprintf(fp, "%%%u", r.index);
      break;
   case XD_REF_REG:
      if (r.bits == 16)
         fprintf(fp, "r%u%c", r.index / 2, r.index & 1 ? 'h' : 'l');
      else if (r.bits == 64)
         fprintf(fp, "r%u_r%u", r.index / 2, r.index / 2 + 1);
      else
         fprintf(fp, "r%u", r.index / 2);
      break;
   case XD_REF_IMM:
      fprintf(fp, "#%#x", r.imm);
      break;
   case XD_REF_UNIFORM:
      if (r.bits == 64)
         fprintf(fp, "u%u_u%u", r.index / 2, r.index / 2 + 1);
      else
         fprintf(fp, "u%u", r.index / 2);
      break;
   default:
      fprintf(fp, "_");
   }
   if (r.abs)
      fprintf(fp, "|");
   if (r.kind == XD_REF_SSA || r.kind == XD_REF_REG)
      fprintf(fp, ":%u", r.bits);
}

void
xd_print(struct xd_shader *s, FILE *fp)
{
   xd_foreach_ins(s, I) {
      fprintf(fp, "   %-8s", names[I->op]);
      if (I->dst.kind) {
         ref(fp, I->dst);
         fprintf(fp, " =");
      }
      for (unsigned i = 0; i < I->nr_srcs; ++i) {
         fprintf(fp, " ");
         ref(fp, I->src[i]);
      }
      if (I->op == XD_OP_GET_SR)
         fprintf(fp, " sr%u", I->sr);
      if (I->op == XD_OP_FOP)
         fprintf(fp, " op%x", I->fop);
      if (I->shift)
         fprintf(fp, " << %u", I->shift);
      if (I->b_sext)
         fprintf(fp, " (B sext)");
      if (I->sat)
         fprintf(fp, " .sat");
      fprintf(fp, "\n");
   }
}
