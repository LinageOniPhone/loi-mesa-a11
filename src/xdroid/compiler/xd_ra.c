/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * Waits for loads, and register allocation (linear scan over the SSA values
 * of straight-line code). Registers are 16-bit halves; 32- and 64-bit values
 * start at an even half (Apple's code uses odd register pairs too, r5_r6),
 * and everything stays below XD_NUM_HALVES.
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

/* A load's result arrives asynchronously: wait before its first reader. */
void
xd_insert_waits(struct xd_shader *s)
{
   struct util_dynarray out;
   util_dynarray_init(&out, NULL);
   bool *pending = calloc(s->nr_ssa, sizeof(bool));

   xd_foreach_ins(s, I) {
      bool need = false;
      for (unsigned i = 0; i < I->nr_srcs; ++i)
         if (I->src[i].kind == XD_REF_SSA && pending[I->src[i].index])
            need = true;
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

bool
xd_allocate(struct xd_shader *s)
{
   unsigned n = util_dynarray_num_elements(&s->ins, struct xd_ins);
   int *last = malloc(s->nr_ssa * sizeof(int));
   s->ssa_reg = malloc(s->nr_ssa * sizeof(uint32_t));
   for (unsigned i = 0; i < s->nr_ssa; ++i) {
      last[i] = -1;
      s->ssa_reg[i] = ~0u;
   }

   unsigned idx = 0;
   xd_foreach_ins(s, I) {
      for (unsigned i = 0; i < I->nr_srcs; ++i)
         if (I->src[i].kind == XD_REF_SSA)
            last[I->src[i].index] = idx;
      idx++;
   }

   bool used[XD_NUM_HALVES] = {false};
   unsigned max_half = 0;
   idx = 0;
   bool ok = true;

   xd_foreach_ins(s, I) {
      /* sources that die here free their registers first */
      for (unsigned i = 0; i < I->nr_srcs; ++i) {
         xd_ref *r = &I->src[i];
         if (r->kind != XD_REF_SSA)
            continue;
         unsigned v = r->index;
         if (s->ssa_reg[v] == ~0u) {
            fprintf(stderr, "xd: value %u used before it is defined\n", v);
            ok = false;
            continue;
         }
         if (last[v] == (int)idx)
            for (unsigned h = 0; h < halves(s->ssa_bits[v]); ++h)
               used[s->ssa_reg[v] + h] = false;
      }

      /* a vector built by moves into its components is allocated at the
       * first move */
      if (I->dst.kind == XD_REF_SSA && s->ssa_reg[I->dst.index] == ~0u) {
         unsigned v = I->dst.index, need = halves(s->ssa_bits[v]);
         unsigned align = need >= 2 ? 2 : 1;
         unsigned found = ~0u;
         for (unsigned h = 0; h + need <= XD_NUM_HALVES; h += align) {
            bool free_ = true;
            for (unsigned k = 0; k < need; ++k)
               free_ &= !used[h + k];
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
         /* a value nobody reads still occupies its register for this
          * instruction only */
         if (last[v] >= 0)
            for (unsigned k = 0; k < need; ++k)
               used[found + k] = true;
         if (found + need > max_half)
            max_half = found + need;
      }
      idx++;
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
   free(last);
   return ok;
}
