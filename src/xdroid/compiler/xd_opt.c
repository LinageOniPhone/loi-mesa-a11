/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Copy coalescing on the selected code, before waits and register
 * allocation. NIR's phi webs become variables (nir_convert_from_ssa) that
 * selection reads and writes through moves: t = mov x for every read,
 * x = mov v for every write. Most of these moves are not needed:
 *
 *  - read copy t = mov x: x itself can stand for t when t is written only
 *    here and nothing between the move and t's last use writes x;
 *  - write copy x = mov v: v's instruction can write x directly when v is
 *    written once, read only by the move, and nothing between v's
 *    instruction and the move reads or writes x.
 *
 * "Between" is a straight stretch of code: no label, jump or mask
 * instruction in it. Then the order in the program is the order of
 * execution for every thread, and every thread that runs one end runs the
 * other.
 */

#include "xd_compiler.h"

static bool
is_cf(const struct xd_ins *I)
{
   /* also the fragment tail (waits, discard, tile store): a pinned value
    * must not start before it */
   return I->op == XD_OP_MASK || I->op == XD_OP_JMP_ANY || I->op == XD_OP_JMP_NONE ||
          I->op == XD_OP_LABEL || I->op == XD_OP_WAIT_PIX || I->op == XD_OP_SAMPLE_MASK ||
          I->op == XD_OP_ST_TILE || I->op == XD_OP_LD_TILE || I->op == XD_OP_ST_VAR_FENCE ||
          I->op == XD_OP_DEPTH_OUT;
}

static bool
reads(const struct xd_ins *I, unsigned v)
{
   for (unsigned i = 0; i < I->nr_srcs; ++i)
      if (I->src[i].kind == XD_REF_SSA && I->src[i].index == v)
         return true;
   return false;
}

static bool
writes(const struct xd_ins *I, unsigned v)
{
   return I->dst.kind == XD_REF_SSA && I->dst.index == v;
}

/* does a reference touch halves [off, off + n) of value v? */
static bool
touches(const xd_ref *r, unsigned v, unsigned off, unsigned n)
{
   if (r->kind != XD_REF_SSA || r->index != v)
      return false;
   unsigned rn = r->bits <= 16 ? 1 : r->bits / 16;
   return r->offset < off + n && off < r->offset + rn;
}

static bool
reads_part(const struct xd_ins *I, unsigned v, unsigned off, unsigned n)
{
   for (unsigned i = 0; i < I->nr_srcs; ++i)
      if (touches(&I->src[i], v, off, n))
         return true;
   return false;
}

/* a plain copy of a whole value into another of the same size */
static bool
whole_copy(const struct xd_ins *I)
{
   return I->op == XD_OP_MOV && !I->keep && I->nr_srcs == 1 && I->dst.kind == XD_REF_SSA &&
          I->src[0].kind == XD_REF_SSA && I->dst.offset == 0 && I->src[0].offset == 0 &&
          !I->src[0].neg && !I->src[0].abs && I->dst.bits == I->src[0].bits &&
          I->dst.index != I->src[0].index;
}

/* a copy of a whole value into a value or one part of a vector */
static bool
part_copy(const struct xd_ins *I, const struct xd_shader *s)
{
   return I->op == XD_OP_MOV && !I->keep && I->nr_srcs == 1 && I->dst.kind == XD_REF_SSA &&
          I->src[0].kind == XD_REF_SSA && I->src[0].offset == 0 && !I->src[0].neg &&
          !I->src[0].abs && I->dst.bits == I->src[0].bits &&
          s->ssa_bits[I->src[0].index] == I->src[0].bits && I->dst.index != I->src[0].index;
}

static void
rename_reads(struct xd_ins *ins, unsigned from, unsigned to, unsigned n, unsigned start)
{
   for (unsigned k = start; k < n; ++k)
      for (unsigned i = 0; i < ins[k].nr_srcs; ++i)
         if (ins[k].src[i].kind == XD_REF_SSA && ins[k].src[i].index == from)
            ins[k].src[i].index = to;
}

void
xd_coalesce(struct xd_shader *s)
{
   unsigned n = util_dynarray_num_elements(&s->ins, struct xd_ins);
   struct xd_ins *ins = util_dynarray_begin(&s->ins);
   unsigned *defs = calloc(s->nr_ssa, sizeof(unsigned));
   unsigned *uses = calloc(s->nr_ssa, sizeof(unsigned));
   int *last_use = malloc(s->nr_ssa * sizeof(int));
   bool *dead = calloc(n, sizeof(bool));

   for (unsigned v = 0; v < s->nr_ssa; ++v)
      last_use[v] = -1;
   for (unsigned k = 0; k < n; ++k) {
      if (ins[k].dst.kind == XD_REF_SSA)
         defs[ins[k].dst.index]++;
      for (unsigned i = 0; i < ins[k].nr_srcs; ++i)
         if (ins[k].src[i].kind == XD_REF_SSA) {
            uses[ins[k].src[i].index]++;
            last_use[ins[k].src[i].index] = k;
         }
   }

   /* read copies: t = mov x, t stands in for x until its last use */
   for (unsigned k = 0; k < n; ++k) {
      struct xd_ins *I = &ins[k];
      if (!whole_copy(I))
         continue;
      unsigned t = I->dst.index, x = I->src[0].index;
      if (defs[t] != 1 || last_use[t] < 0)
         continue;
      bool ok = true;
      /* x may be written by t's last user itself: sources are read before
       * the destination is written */
      for (int j = k + 1; j <= last_use[t] && ok; ++j)
         ok = !is_cf(&ins[j]) && (!writes(&ins[j], x) || j == last_use[t]);
      if (!ok)
         continue;
      rename_reads(ins, t, x, last_use[t] + 1, k + 1);
      uses[x] += uses[t];
      last_use[x] = MAX2(last_use[x], last_use[t]);
      uses[t] = 0;
      defs[t] = 0;
      dead[k] = true;
      uses[x]--; /* the move's own read */
   }

   /* write copies: x = mov v (or one component of a vector x: the fragment
    * colour), v's instruction writes x */
   for (unsigned k = 0; k < n; ++k) {
      struct xd_ins *I = &ins[k];
      if (dead[k] || !part_copy(I, s))
         continue;
      unsigned x = I->dst.index, v = I->src[0].index;
      unsigned xo = I->dst.offset, xn = I->dst.bits <= 16 ? 1 : I->dst.bits / 16;
      if (defs[v] != 1 || uses[v] != 1)
         continue;
      int d = -1;
      bool ok = true;
      for (int j = k - 1; j >= 0 && ok; --j) {
         if (dead[j])
            continue;
         if (writes(&ins[j], v)) {
            d = j;
            break;
         }
         ok = !is_cf(&ins[j]) && !reads_part(&ins[j], x, xo, xn) &&
              !touches(&ins[j].dst, x, xo, xn);
      }
      /* the defining instruction must write all of v (not one component of
       * a vector); it may read x itself */
      if (!ok || d < 0 || ins[d].dst.offset != 0 || ins[d].dst.bits != I->dst.bits)
         continue;
      /* a value with a lowest allowed half (flat varying reads) keeps it */
      if (s->ssa_min[v])
         continue;
      ins[d].dst.index = x;
      ins[d].dst.offset = xo;
      defs[x]++;
      defs[v] = 0;
      uses[v] = 0;
      dead[k] = true;
   }

   /* drop the coalesced moves */
   unsigned w = 0;
   for (unsigned k = 0; k < n; ++k)
      if (!dead[k])
         ins[w++] = ins[k];
   s->ins.size = w * sizeof(struct xd_ins);

   free(defs);
   free(uses);
   free(last_use);
   free(dead);
}
