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
   [XD_OP_FCMPSEL] = "fcmpsel", [XD_OP_ICMPSEL] = "icmpsel", [XD_OP_BFI] = "bfi",
   [XD_OP_BFEIL] = "bfeil",   [XD_OP_ASR] = "asr",         [XD_OP_CONVERT] = "convert",
   [XD_OP_MOV] = "mov",       [XD_OP_MASK] = "mask",       [XD_OP_JMP_ANY] = "jmp_any",
   [XD_OP_JMP_NONE] = "jmp_none", [XD_OP_LABEL] = "label",
   [XD_OP_PRELOAD] = "preload", [XD_OP_ST_VAR] = "st_var", [XD_OP_DEPTH_OUT] = "depth_out", [XD_OP_ST_VAR_FENCE] = "st_var_fence", [XD_OP_LD_VAR] = "ld_var",
   [XD_OP_WAIT_PIX] = "wait_pix", [XD_OP_ST_TILE] = "st_tile", [XD_OP_LD_TILE] = "ld_tile",
   [XD_OP_SAMPLE_MASK] = "sample_mask", [XD_OP_TEX] = "tex", [XD_OP_IMAD] = "imad",
   [XD_OP_GET_SR] = "get_sr", [XD_OP_LOAD] = "load",       [XD_OP_STORE] = "store",
   [XD_OP_WAIT] = "wait",     [XD_OP_STOP] = "stop",
};

const char *
xd_op_name(enum xd_op op)
{
   return op < sizeof(names) / sizeof(names[0]) && names[op] ? names[op] : "?";
}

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
      if (r.offset)
         fprintf(fp, "+%u", r.offset);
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
      if (I->op == XD_OP_FCMPSEL || I->op == XD_OP_ICMPSEL)
         fprintf(fp, " cc%x", I->cc);
      if (I->op == XD_OP_CONVERT)
         fprintf(fp, " mode%x", I->mode);
      if (I->op == XD_OP_BITOP)
         fprintf(fp, " tt%x", I->tt);
      if (I->op == XD_OP_MASK)
         fprintf(fp, " %s%s%s n=%u cc%x", (const char *[]){"if", "else", "while", "pop"}[I->mask_kind],
                 I->mask_fp ? "_f" : "_i", I->inv ? " inv" : "", I->n, I->cc);
      if (I->op == XD_OP_JMP_ANY || I->op == XD_OP_JMP_NONE || I->op == XD_OP_LABEL)
         fprintf(fp, " L%u", I->label);
      if (I->width)
         fprintf(fp, " width %u", I->width);
      if (I->op == XD_OP_LOAD || I->op == XD_OP_STORE)
         fprintf(fp, " format %u mask %x", I->format, I->mask);
      if (I->op == XD_OP_ST_TILE || I->op == XD_OP_LD_TILE)
         fprintf(fp, " rt%u F%u offset %u mask %x", I->count, I->format, I->slot, I->mask);
      if (I->op == XD_OP_WAIT_PIX)
         fprintf(fp, " %08x", I->label);
      if (I->shift)
         fprintf(fp, " << %u", I->shift);
      if (I->b_sext)
         fprintf(fp, " (B sext)");
      if (I->sat)
         fprintf(fp, " .sat");
      fprintf(fp, "\n");
   }
}
