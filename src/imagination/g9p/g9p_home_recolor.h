/* SPDX-License-Identifier: MIT */
#ifndef G9P_HOME_RECOLOR_H
#define G9P_HOME_RECOLOR_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/* Graphics homes are scalar bank-0 registers r32..r123. */
#define G9P_GRAPHICS_HOMES 92u

struct g9p_home_range {
   unsigned start, end, key;
   int16_t home;
};

static inline int
g9p_home_start_order(const void *left, const void *right)
{
   const struct g9p_home_range *a = left, *b = right;
   if (a->start != b->start)
      return a->start < b->start ? -1 : 1;
   return (a->key > b->key) - (a->key < b->key);
}

/* For scalar intervals in start order, every occupied home at the start
 * of the next interval is simultaneously live. A new home is necessary
 * precisely when all the previous ones overlap this point. Both interval
 * endpoints are inclusive, matching the ordinary parking allocator.
 * The caller owns this tentative array and commits it only on success.
 */
static inline unsigned
g9p_recolor_graphics_homes(struct g9p_home_range *plan, unsigned count,
                           unsigned limit)
{
   if (!limit || limit > G9P_GRAPHICS_HOMES)
      return 0;

   unsigned last_end[G9P_GRAPHICS_HOMES], used = 0;
   qsort(plan, count, sizeof(*plan), g9p_home_start_order);
   for (unsigned i = 0; i < count; i++) {
      if (plan[i].start > plan[i].end)
         return 0;

      unsigned slot = 0;
      while (slot < used && last_end[slot] >= plan[i].start)
         slot++;
      if (slot == limit)
         return 0;
      if (slot == used)
         used++;
      plan[i].home = 32 + slot;
      last_end[slot] = plan[i].end;
   }
   return used;
}

#endif
