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
 * Registers r32 and up (halves 64-255) are reachable only through operand
 * extension bits, which some forms have and others do not: a value goes
 * there only if every instruction that touches it can encode that, and only
 * when the low registers do not suffice.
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
      if (I->op == XD_OP_LOAD || I->op == XD_OP_TEX)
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

/* Instructions whose operands (all of them) can be r32 and up:
 * docs/G10-ISA.md "Registers above r31" */
static bool
high_ok(const struct xd_ins *I)
{
   switch (I->op) {
   case XD_OP_FADD:
   case XD_OP_FMUL:
   case XD_OP_FFMA:
   case XD_OP_BITOP:
   case XD_OP_FCMPSEL:
   case XD_OP_ICMPSEL:
   case XD_OP_BFI:
   case XD_OP_BFEIL:
   case XD_OP_CONVERT:
   case XD_OP_IMUL:
   case XD_OP_MOV:
   case XD_OP_LOAD:
   case XD_OP_STORE:
      return true;
   case XD_OP_IADD:
      return !I->b_sext;
   default:
      return false;
   }
}

struct interval {
   int start, end;
   bool multi; /* written more than once */
   bool low;   /* touched by an instruction without extension bits */
};

/* Does putting v at halves h..h+need-1 collide with a pinned value whose
 * interval overlaps v's (touching ends allowed, as for other values)? */
static bool
pinned_conflict(struct xd_shader *s, const struct interval *iv, unsigned v, unsigned h,
                unsigned need)
{
   for (unsigned w = 0; w < s->nr_ssa; ++w) {
      if (w == v || s->ssa_fixed[w] < 0 || iv[w].start < 0)
         continue;
      unsigned f = s->ssa_fixed[w], fn = halves(s->ssa_bits[w]);
      if (f + fn <= h || h + need <= f)
         continue;
      bool simple = !iv[w].multi && !iv[v].multi;
      bool apart = iv[w].end < iv[v].start || iv[v].end < iv[w].start ||
                   (simple && (iv[w].end == iv[v].start || iv[v].end == iv[w].start));
      if (!apart)
         return true;
   }
   return false;
}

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
      bool hi = high_ok(I);
      for (unsigned i = 0; i < I->nr_srcs; ++i)
         if (I->src[i].kind == XD_REF_SSA) {
            iv[I->src[i].index].end = idx;
            iv[I->src[i].index].low |= !hi;
         }
      if (I->dst.kind == XD_REF_SSA) {
         struct interval *v = &iv[I->dst.index];
         v->low |= !hi;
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

   /* Pass 0: everything in the low registers. Pass 1, if that runs out:
    * values that may live high search r32 and up first. */
   unsigned max_half = s->reserved;
   int owner_end[XD_NUM_HALVES];
   bool owner_multi[XD_NUM_HALVES];
   for (unsigned pass = 0; pass < 2 && ok; ++pass) {
      bool done = true;
      max_half = s->reserved;
      for (unsigned h = 0; h < XD_NUM_HALVES; ++h)
         owner_end[h] = -2;

      for (unsigned k = 0; k < nr; ++k) {
         unsigned v = order[k], need = halves(s->ssa_bits[v]);
         unsigned align = need >= 2 ? 2 : 1;
         if (s->ssa_fixed[v] >= 0) {
            /* pinned (vertex_id in r5, the fragment colour in r0-r3) */
            unsigned f = s->ssa_fixed[v];
            s->ssa_reg[v] = f;
            for (unsigned j = 0; j < need; ++j) {
               owner_end[f + j] = MAX2(owner_end[f + j], iv[v].end);
               owner_multi[f + j] = iv[v].multi;
            }
            max_half = MAX2(max_half, f + need);
            continue;
         }
         unsigned limit = iv[v].low ? XD_LOW_HALVES : XD_NUM_HALVES;
         unsigned first = ALIGN_POT(MAX2(s->reserved, s->ssa_min[v]), align);
         unsigned start = pass == 1 && !iv[v].low ? XD_LOW_HALVES : first;
         unsigned found = ~0u;
         /* a half is free if its owner's interval ended before this one
          * starts, or ends where it starts (read before the write, as the
          * hardware does) unless either is a variable */
         for (unsigned n = 0, h = start; n < 2 && found == ~0u; ++n, h = first) {
            unsigned end = n == 0 ? limit : start;
            for (; h + need <= end; h += align) {
               bool free_ = !pinned_conflict(s, iv, v, h, need);
               for (unsigned j = 0; j < need && free_; ++j)
                  free_ = owner_end[h + j] < iv[v].start ||
                          (owner_end[h + j] == iv[v].start && !owner_multi[h + j] &&
                           !iv[v].multi);
               if (free_) {
                  found = h;
                  break;
               }
            }
            if (start == first)
               break;
         }
         if (found == ~0u) {
            done = false;
            break;
         }
         s->ssa_reg[v] = found;
         for (unsigned j = 0; j < need; ++j) {
            owner_end[found + j] = iv[v].end;
            owner_multi[found + j] = iv[v].multi;
         }
         max_half = MAX2(max_half, found + need);
      }
      if (done)
         break;
      if (pass == 1) {
         fprintf(stderr, "xd: out of registers (spilling not implemented)\n");
         ok = false;
      }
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
