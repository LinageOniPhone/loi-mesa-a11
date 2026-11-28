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
   case XD_OP_IMAD:
   case XD_OP_MOV:
   case XD_OP_LOAD:
   case XD_OP_STORE:
   case XD_OP_ST_VAR:   /* their extension bits: register bits 7:6 */
   case XD_OP_LD_VAR:
      return true;
   case XD_OP_IADD:
      return !I->b_sext;
   default:
      return false;
   }
}

struct interval {
   int start, end;
   bool multi; /* written more than once (a part written again, or after a read) */
   bool low;   /* touched by an instruction without extension bits */
   bool mid;   /* a texture result or uniform move: r0-r63 (the sample's
                * destination bit 6, mov_u's 7-bit destination) */
   bool read;  /* read so far (building the intervals) */
   uint32_t written; /* halves written so far (building the intervals) */
};

/* Does putting v at halves h..h+need-1 collide with a pinned value whose
 * interval overlaps v's (touching ends allowed, as for other values)? */
static bool
pinned_conflict(struct xd_shader *s, const struct interval *iv, const unsigned *pinned,
                unsigned npinned, unsigned v, unsigned h, unsigned need)
{
   /* the pinned values, listed once per attempt: a handful, where scanning
    * every value for each candidate half made large shaders take minutes */
   for (unsigned i = 0; i < npinned; ++i) {
      unsigned w = pinned[i];
      if (w == v)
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

/* One allocation attempt: -1 on success (s->ssa_reg filled, *max_half_out
 * set), the value that found no register otherwise (*ivp: the intervals,
 * for choosing what to spill; the caller frees them), -2 on an error. */
static int
try_allocate(struct xd_shader *s, struct interval **ivp, unsigned *max_half_out)
{
   unsigned n = util_dynarray_num_elements(&s->ins, struct xd_ins);
   struct interval *iv = malloc(s->nr_ssa * sizeof(*iv));
   free(s->ssa_reg);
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
            iv[I->src[i].index].read = true;
         }
      if (I->dst.kind == XD_REF_SSA) {
         struct interval *v = &iv[I->dst.index];
         /* the halves this write covers: a vector put together part by part
          * before its first read is one definition (texture coordinates; a
          * loop extended each to the whole loop, and they filled r0-r31) */
         const unsigned h0 = I->dst.offset, hn = halves(I->dst.bits);
         const uint32_t parts = h0 + hn >= 32 ? ~0u : ((1u << hn) - 1) << h0;
         /* a sample's destination may be r32-r63 (Apple's 12-texture
          * fragment program: byte 9 bit 0 = the destination's bit 6), its
          * sources stay in r0-r31 */
         if (I->op == XD_OP_TEX || I->op == XD_OP_MOV_U) /* mov_u: 7-bit destination */
            v->mid = true;
         else
            v->low |= !hi;
         if (v->start < 0)
            v->start = idx;
         else if (v->read || (v->written & parts))
            v->multi = true;
         v->written |= parts;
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

   /* Pass 0: everything in the low registers. Pass 1: values that may live
    * high take low halves only where enough stay free for the values that
    * must live low (a budget per instruction), r32 and up elsewhere. Pass 2:
    * values that may live high search r32 and up first. */
   int *lowonly = calloc(n + 1, sizeof(int)), *highlow = calloc(n + 1, sizeof(int));
   for (unsigned i = 0; i < s->nr_ssa; ++i)
      if (iv[i].start >= 0 && iv[i].low)
         for (int p = iv[i].start; p <= iv[i].end; ++p)
            lowonly[p] += halves(s->ssa_bits[i]);
   unsigned max_half = s->reserved;
   int owner_end[XD_NUM_HALVES];
   bool owner_multi[XD_NUM_HALVES];
   int failed = ok ? -1 : -2;
   unsigned *pinned = malloc((s->nr_ssa + 1) * sizeof(unsigned)), npinned = 0;
   for (unsigned w = 0; w < s->nr_ssa; ++w)
      if (s->ssa_fixed[w] >= 0 && iv[w].start >= 0)
         pinned[npinned++] = w;
   for (unsigned pass = 0; pass < 3 && ok; ++pass) {
      memset(highlow, 0, (n + 1) * sizeof(int));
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
         unsigned limit = iv[v].low ? XD_LOW_HALVES : iv[v].mid ? 2 * XD_LOW_HALVES : XD_NUM_HALVES;
         unsigned first = ALIGN_POT(MAX2(s->reserved, s->ssa_min[v]), align);
         bool go_high = !iv[v].low && pass == 2;
         if (!iv[v].low && pass == 1) {
            for (int p = iv[v].start; p <= iv[v].end && !go_high; ++p)
               go_high = lowonly[p] + highlow[p] + (int)need + (int)s->reserved > XD_LOW_HALVES;
            if (!go_high)
               for (int p = iv[v].start; p <= iv[v].end; ++p)
                  highlow[p] += need;
         }
         unsigned start = go_high ? XD_LOW_HALVES : first;
         unsigned found = ~0u;
         /* a half is free if its owner's interval ended before this one
          * starts, or ends where it starts (read before the write, as the
          * hardware does) unless either is a variable */
         for (unsigned n = 0, h = start; n < 2 && found == ~0u; ++n, h = first) {
            unsigned end = n == 0 ? limit : start;
            for (; h + need <= end; h += align) {
               bool free_ = true;
               for (unsigned j = 0; j < need && free_; ++j)
                  free_ = owner_end[h + j] < iv[v].start ||
                          (owner_end[h + j] == iv[v].start && !owner_multi[h + j] &&
                           !iv[v].multi);
               if (free_)
                  free_ = !pinned_conflict(s, iv, pinned, npinned, v, h, need);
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
            failed = v;
            break;
         }
         s->ssa_reg[v] = found;
         for (unsigned j = 0; j < need; ++j) {
            owner_end[found + j] = iv[v].end;
            owner_multi[found + j] = iv[v].multi;
         }
         max_half = MAX2(max_half, found + need);
      }
      if (done) {
         failed = -1;
         break;
      }
   }

   *ivp = iv;
   *max_half_out = max_half;
   free(pinned);
   free(lowonly);
   free(highlow);
   free(order);
   free(loop_start);
   free(loop_end);
   free(label_at);
   return failed;
}

static unsigned
ra_new_ssa(struct xd_shader *s, unsigned bits)
{
   unsigned i = s->nr_ssa++;
   s->ssa_bits = realloc(s->ssa_bits, s->nr_ssa);
   s->ssa_bits[i] = bits;
   s->ssa_fixed = realloc(s->ssa_fixed, s->nr_ssa * sizeof(int16_t));
   s->ssa_fixed[i] = -1;
   s->ssa_min = realloc(s->ssa_min, s->nr_ssa);
   s->ssa_min[i] = 0;
   return i;
}

/* Can v live in scratch memory? Values up to 64 bits, never touched in
 * parts (vectors built or read component by component stay), not pinned,
 * not a spill's own temporary. */
static bool
spillable(struct xd_shader *s, unsigned v, const bool *temp)
{
   if (temp[v] || s->ssa_fixed[v] >= 0 || s->ssa_min[v] || s->ssa_bits[v] > 64)
      return false;
   xd_foreach_ins(s, I) {
      xd_ref *refs[5] = {&I->dst, &I->src[0], &I->src[1], &I->src[2], &I->src[3]};
      for (unsigned i = 0; i < 5; ++i)
         if (refs[i]->kind == XD_REF_SSA && refs[i]->index == v &&
             (refs[i]->offset || refs[i]->bits != s->ssa_bits[v]))
            return false;
      /* TEX/LD_VAR results are vectors in practice; MASK reads in place */
      if (I->dst.kind == XD_REF_SSA && I->dst.index == v &&
          (I->op == XD_OP_TEX || I->op == XD_OP_LD_VAR || I->op == XD_OP_PRELOAD))
         return false;
   }
   return true;
}

/* A thread-private scratch access (Apple's spills: c5 60 00 11 00 c0 30 00):
 * the value as 16-bit elements at slot (halves) */
static struct xd_ins
scratch_op(bool store, unsigned v, unsigned bits, unsigned slot)
{
   unsigned nh = bits <= 16 ? 1 : bits / 16;
   struct xd_ins t = {.op = store ? XD_OP_STORE : XD_OP_LOAD, .format = 1,
                      .mask = (1 << nh) - 1, .mode = 1 /* scratch */};
   xd_ref data = xd_ssa(v, 16);
   if (store) {
      t.nr_srcs = 3;
      t.src[0] = data;
      t.src[1] = xd_imm(0, 64);
      t.src[2] = xd_imm(slot, 32);
   } else {
      t.nr_srcs = 2;
      t.dst = data;
      t.src[0] = xd_imm(0, 64);
      t.src[1] = xd_imm(slot, 32);
   }
   return t;
}

/* Spill v to slot: each definition writes a fresh temporary stored right
 * after it; each use loads a fresh temporary right before it (and waits) */
static void
spill(struct xd_shader *s, unsigned v, unsigned slot, bool **temp)
{
   struct util_dynarray out;
   util_dynarray_init(&out, NULL);
   unsigned n = util_dynarray_num_elements(&s->ins, struct xd_ins);
   unsigned bits = s->ssa_bits[v];
   for (unsigned k = 0; k < n; ++k) {
      struct xd_ins I = *util_dynarray_element(&s->ins, struct xd_ins, k);
      bool reads = false;
      for (unsigned i = 0; i < I.nr_srcs; ++i)
         reads |= I.src[i].kind == XD_REF_SSA && I.src[i].index == v;
      if (reads) {
         unsigned u = ra_new_ssa(s, bits);
         struct xd_ins ld = scratch_op(false, u, bits, slot);
         struct xd_ins w = {.op = XD_OP_WAIT};
         util_dynarray_append(&out, struct xd_ins, ld);
         util_dynarray_append(&out, struct xd_ins, w);
         for (unsigned i = 0; i < I.nr_srcs; ++i)
            if (I.src[i].kind == XD_REF_SSA && I.src[i].index == v)
               I.src[i].index = u;
         *temp = realloc(*temp, s->nr_ssa);
         (*temp)[u] = true;
      }
      bool writes = I.dst.kind == XD_REF_SSA && I.dst.index == v;
      unsigned t = 0;
      if (writes) {
         t = ra_new_ssa(s, bits);
         I.dst.index = t;
         *temp = realloc(*temp, s->nr_ssa);
         (*temp)[t] = true;
      }
      util_dynarray_append(&out, struct xd_ins, I);
      if (writes) {
         if (I.op == XD_OP_LOAD || I.op == XD_OP_TEX) {
            struct xd_ins w = {.op = XD_OP_WAIT};
            util_dynarray_append(&out, struct xd_ins, w);
         }
         struct xd_ins st = scratch_op(true, t, bits, slot);
         util_dynarray_append(&out, struct xd_ins, st);
      }
   }
   util_dynarray_fini(&s->ins);
   s->ins = out;
}

bool
xd_allocate(struct xd_shader *s)
{
   bool *temp = calloc(s->nr_ssa, 1);
   unsigned max_half = 0;
   bool ok = false;
   for (unsigned round = 0; round < 4096; ++round) {
      struct interval *iv = NULL;
      int failed = try_allocate(s, &iv, &max_half);
      if (failed == -1) {
         ok = true;
         free(iv);
         break;
      }
      if (failed == -2) {
         free(iv);
         break;
      }
      /* spill the value live where allocation failed that lives longest */
      int p = iv[failed].start, best = -1;
      if (round == 0 && getenv("XD_RA_DEBUG")) {
         /* what is live where the first allocation failed (finding pressure) */
         unsigned tot = 0, low = 0, n = 0;
         for (unsigned w = 0; w < s->nr_ssa; ++w) {
            if (iv[w].start < 0 || iv[w].start > p || iv[w].end < p)
               continue;
            const struct xd_ins *def = NULL;
            xd_foreach_ins(s, I)
               if (I->dst.kind == XD_REF_SSA && I->dst.index == w) {
                  def = I;
                  break;
               }
            const struct xd_ins *lowuse = NULL;
            if (iv[w].low)
               xd_foreach_ins(s, I) {
                  bool touches = I->dst.kind == XD_REF_SSA && I->dst.index == w;
                  for (unsigned i = 0; i < I->nr_srcs; ++i)
                     touches |= I->src[i].kind == XD_REF_SSA && I->src[i].index == w;
                  if (touches && !high_ok(I)) {
                     lowuse = I;
                     break;
                  }
               }
            if (lowuse && n < 400)
               fprintf(stderr, "xd-ra: %%%u low because of %s\n", w, xd_op_name(lowuse->op));
            tot += halves(s->ssa_bits[w]);
            low += iv[w].low ? halves(s->ssa_bits[w]) : 0;
            if (n++ < 400)
               fprintf(stderr, "xd-ra: %%%u %u bits%s%s [%d, %d] def %s\n", w, s->ssa_bits[w],
                       iv[w].low ? " low" : "", spillable(s, w, temp) ? "" : " fixed",
                       iv[w].start, iv[w].end, def ? xd_op_name(def->op) : "?");
         }
         fprintf(stderr, "xd-ra: at %d: %u values, %u halves live (%u must be low)\n", p, n,
                 tot, low);
      }
      temp = realloc(temp, s->nr_ssa);
      for (unsigned w = 0; w < s->nr_ssa; ++w) {
         if (iv[w].start < 0 || iv[w].start > p || iv[w].end < p || !spillable(s, w, temp))
            continue;
         if (best < 0 || iv[w].end > iv[best].end)
            best = w;
      }
      free(iv);
      if (best < 0) {
         fprintf(stderr, "xd: out of registers (nothing left to spill)\n");
         break;
      }
      unsigned slot = s->scratch_halves;
      s->scratch_halves += ALIGN_POT(halves(s->ssa_bits[best]), 2);
      spill(s, best, slot, &temp);
   }
   free(temp);
   if (!ok)
      return false;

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
   return true;
}
