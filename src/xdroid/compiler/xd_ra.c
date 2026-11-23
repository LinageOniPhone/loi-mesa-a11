/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Waits for loads, and register allocation: linear scan over live
 * intervals in program order. A value may be written more than once
 * (variables from NIR's phi webs, vectors built component by component);
 * its interval runs from its first write to its last read, and over a whole
 * loop when it is live around the loop's back edge. Registers are 16-bit
 * halves; 32-bit and larger values start at an even half (Apple's code uses
 * odd register pairs too, r5_r6), and everything stays below XD_NUM_HALVES.
 */

#include "xd_compiler.h"

static bool
reads(struct xd_ins *I, unsigned ssa)
{
   for (unsigned i = 0; i < I->nr_srcs; ++i)
      if (I->src[i].kind == XD_REF_SSA && I->src[i].index == ssa)
         return true;
   return false;
}

static bool
is_cf(struct xd_ins *I)
{
   return I->op == XD_OP_MASK || I->op == XD_OP_JMP_ANY || I->op == XD_OP_JMP_NONE ||
          I->op == XD_OP_LABEL;
}

/* A load's result arrives asynchronously: wait before its first reader, and
 * at every control-flow point while a load is outstanding (its reader may
 * be across a branch or a loop's back edge). */
void
xd_insert_waits(struct xd_shader *s)
{
   struct util_dynarray out;
   util_dynarray_init(&out, NULL);
   bool *pending = calloc(s->nr_ssa, sizeof(bool));

   xd_foreach_ins(s, I) {
      bool need = false, any = false;
      for (unsigned i = 0; i < I->nr_srcs; ++i)
         if (I->src[i].kind == XD_REF_SSA && pending[I->src[i].index])
            need = true;
      /* a write to a value with an outstanding load (a variable) too */
      if (I->dst.kind == XD_REF_SSA && pending[I->dst.index])
         need = true;
      for (unsigned i = 0; i < s->nr_ssa && !need && is_cf(I); ++i)
         any |= pending[i];
      need |= any;
      if (need) {
         struct xd_ins w = {.op = XD_OP_WAIT};
         util_dynarray_append(&out, struct xd_ins, w);
         memset(pending, 0, s->nr_ssa * sizeof(bool));
      }
      util_dynarray_append(&out, struct xd_ins, *I);
      if (I->op == XD_OP_LOAD)
         pending[I->dst.index] = true;
   }

   util_dynarray_fini(&s->ins);
   s->ins = out;
   free(pending);
}

static unsigned
halves(unsigned bits)
{
   return bits <= 16 ? 1 : bits / 16;
}

struct interval {
   int start, end;
   bool multi; /* written more than once */
};

bool
xd_allocate(struct xd_shader *s)
{
   unsigned n = util_dynarray_num_elements(&s->ins, struct xd_ins);
   struct interval *iv = malloc(s->nr_ssa * sizeof(*iv));
   s->ssa_reg = malloc(s->nr_ssa * sizeof(uint32_t));
   for (unsigned i = 0; i < s->nr_ssa; ++i) {
      iv[i] = (struct interval){.start = -1, .end = -1};
      s->ssa_reg[i] = ~0u;
   }

   /* loops: [label, back jump] */
   int *loop_start = calloc(n + 1, sizeof(int)), *loop_end = calloc(n + 1, sizeof(int));
   int *label_at = malloc((s->nr_labels + 1) * sizeof(int));
   unsigned nr_loops = 0;

   int idx = 0;
   xd_foreach_ins(s, I) {
      if (I->op == XD_OP_LABEL)
         label_at[I->label] = idx;
      if (I->op == XD_OP_JMP_ANY && label_at[I->label] < idx) {
         loop_start[nr_loops] = label_at[I->label];
         loop_end[nr_loops++] = idx;
      }
      for (unsigned i = 0; i < I->nr_srcs; ++i)
         if (I->src[i].kind == XD_REF_SSA)
            iv[I->src[i].index].end = idx;
      if (I->dst.kind == XD_REF_SSA) {
         struct interval *v = &iv[I->dst.index];
         if (v->start < 0)
            v->start = idx;
         else
            v->multi = true;
         if (v->end < idx)
            v->end = idx;
      }
      idx++;
   }

   bool ok = true;
   for (unsigned i = 0; i < s->nr_ssa; ++i)
      if (iv[i].end >= 0 && iv[i].start < 0) {
         fprintf(stderr, "xd: value %u used but never written\n", i);
         ok = false;
      }

   /* live around a loop: values from before the loop used in or after it,
    * values from inside used after it, and variables accessed inside */
   bool changed = true;
   while (changed) {
      changed = false;
      for (unsigned l = 0; l < nr_loops; ++l) {
         int ls = loop_start[l], le = loop_end[l];
         for (unsigned i = 0; i < s->nr_ssa; ++i) {
            struct interval *v = &iv[i];
            if (v->start < 0)
               continue;
            bool inside = v->start <= le && v->end >= ls;
            if (!inside)
               continue;
            int st = v->start, en = v->end;
            if (v->start < ls || v->multi || v->end > le) {
               st = MIN2(st, ls);
               en = MAX2(en, le);
            }
            if (st != v->start || en != v->end) {
               v->start = st;
               v->end = en;
               changed = true;
            }
         }
      }
   }

   /* linear scan in order of start */
   unsigned *order = malloc(s->nr_ssa * sizeof(unsigned));
   unsigned nr = 0;
   for (unsigned i = 0; i < s->nr_ssa; ++i)
      if (iv[i].start >= 0)
         order[nr++] = i;
   for (unsigned a = 1; a < nr; ++a) { /* insertion sort: stable by index */
      unsigned v = order[a], b = a;
      while (b > 0 && iv[order[b - 1]].start > iv[v].start) {
         order[b] = order[b - 1];
         b--;
      }
      order[b] = v;
   }

   unsigned max_half = s->reserved;
   int owner_end[XD_NUM_HALVES];
   bool owner_multi[XD_NUM_HALVES];
   for (unsigned h = 0; h < XD_NUM_HALVES; ++h)
      owner_end[h] = -2;

   for (unsigned k = 0; k < nr && ok; ++k) {
      unsigned v = order[k], need = halves(s->ssa_bits[v]);
      unsigned align = need >= 2 ? 2 : 1;
      unsigned found = ~0u;
      /* a half is free if its owner's interval ended before this one
       * starts, or ends where it starts (read before the write, as the
       * hardware does) unless either is a variable */
      for (unsigned h = ALIGN_POT(s->reserved, align); h + need <= XD_NUM_HALVES; h += align) {
         bool free_ = true;
         for (unsigned j = 0; j < need && free_; ++j)
            free_ = owner_end[h + j] < iv[v].start ||
                    (owner_end[h + j] == iv[v].start && !owner_multi[h + j] && !iv[v].multi);
         if (free_) {
            found = h;
            break;
         }
      }
      if (found == ~0u) {
         fprintf(stderr, "xd: out of registers (spilling not implemented)\n");
         ok = false;
         break;
      }
      s->ssa_reg[v] = found;
      for (unsigned j = 0; j < need; ++j) {
         owner_end[found + j] = iv[v].end;
         owner_multi[found + j] = iv[v].multi;
      }
      max_half = MAX2(max_half, found + need);
   }

   /* rewrite SSA references to registers */
   xd_foreach_ins(s, I) {
      xd_ref *refs[5] = {&I->dst, &I->src[0], &I->src[1], &I->src[2], &I->src[3]};
      for (unsigned i = 0; i < 5; ++i)
         if (refs[i]->kind == XD_REF_SSA) {
            refs[i]->index = s->ssa_reg[refs[i]->index] + refs[i]->offset;
            refs[i]->offset = 0;
            refs[i]->kind = XD_REF_REG;
         }
   }

   s->max_half = max_half;
   free(iv);
   free(order);
   free(loop_start);
   free(loop_end);
   free(label_at);
   return ok;
}
