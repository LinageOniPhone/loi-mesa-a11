/*
 * Copyright © 2026 OrchardLinux contributors
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Barrier precision on G5P (A7/A8/A9): a render's geometry job waits for an
 * earlier fragment job only when its geometry stage can observe that job's
 * writes. The Vulkan stage mapping (pvr_stage_mask()) is faithful; what is wide
 * is the clients' masks: a fragment-written image that the next render samples
 * in its fragment shader comes with VERTEX_SHADER (and COMPUTE_SHADER) in the
 * barrier's destination too, so every render's geometry job waited for the
 * previous render's fragment job (TA -> 3D -> TA, one handoff each way).
 *
 * The rule (per resource, as Metal tracks hazards):
 *  - a fragment job writes its render's attachments (device-address ranges),
 *    or memory it cannot name (a fragment program with stores or atomics, a
 *    non-optimal attachment that a buffer may alias, too many attachments):
 *    then it is "opaque";
 *  - a render's geometry stage reads the images its vertex program uploads
 *    (G5P vertex uploads name each (set, binding, element)), vertex, index and
 *    indirect buffers, and buffers through descriptors. A fragment job can
 *    write buffers only when it is opaque, so only image ranges are kept;
 *  - a geometry stage that writes memory (vertex stores, transform feedback)
 *    or reads a descriptor whose image cannot be named is opaque too;
 *  - an application barrier's FRAG -> GEOM wait is deferred to the queue
 *    (pvr_queue::geom_defer). The next render's geometry job takes it when it
 *    reads a range a covered fragment job wrote, or either side is opaque;
 *    otherwise it is carried to the render after. It is dropped only once
 *    taken or seen signalled.
 *
 * PVR_GEOM_PRECISE: 0 = the old behaviour, 1 = per-barrier src/dst pairing
 * only, 2 (default) = pairing and the deferred FRAG -> GEOM wait.
 * See docs/gpu/barrier-precision-20261203.md in the linux-a9 workspace.
 */

#ifndef PVR_GEOM_HAZARD_H
#define PVR_GEOM_HAZARD_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "pvr_device_info.h"
#include "util/macros.h"
#include "util/u_math.h"

struct vk_sync;

#define PVR_GEOM_HAZARD_MAX_READS 16
#define PVR_GEOM_HAZARD_MAX_WRITES 12
#define PVR_GEOM_HAZARD_MAX_SETS 8
#define PVR_GEOM_DEFER_MAX_WRITES 32
/* pre-raster image descriptors tracked per descriptor set */
#define PVR_GEOM_SET_MAX_IMAGES 16

/* why a render's geometry stage is opaque (pass log 'G' lines) */
enum pvr_geom_opaque {
   PVR_GEOM_OPAQUE_NONE = 0,
   PVR_GEOM_OPAQUE_VS_WRITES, /* vertex stores or transform feedback */
   PVR_GEOM_OPAQUE_DESC,      /* a vertex image the driver cannot name (push, update-after-bind, overflow) */
   PVR_GEOM_OPAQUE_READS,     /* more image ranges than PVR_GEOM_HAZARD_MAX_READS */
};

struct pvr_geom_range {
   uint64_t start, end; /* [start, end) device addresses */
};

/* Recorded per graphics sub-command (pvr_sub_cmd_gfx::geom_hz) */
struct pvr_geom_hazard {
   /* consumer side: the geometry stage */
   uint32_t draws;
   uint8_t reads_opaque; /* enum pvr_geom_opaque */
   uint8_t read_count;
   struct pvr_geom_range reads[PVR_GEOM_HAZARD_MAX_READS];
   /* descriptor sets already folded in (their contents are fixed while the command buffer is recorded) */
   uint8_t set_count;
   const void *sets[PVR_GEOM_HAZARD_MAX_SETS];
   const void *last_pipeline;

   /* source side: the fragment job */
   bool writes_opaque;
   uint8_t write_count;
   struct pvr_geom_range writes[PVR_GEOM_HAZARD_MAX_WRITES];
};

/* Per descriptor set: the images of its pre-raster-visible image descriptors */
struct pvr_geom_set_image {
   uint16_t binding, element;
   struct pvr_geom_range range; /* start == end: no image */
};

struct pvr_geom_set_images {
   bool overflow;
   uint8_t count;
   struct pvr_geom_set_image img[PVR_GEOM_SET_MAX_IMAGES];
};

/* Per queue: the deferred FRAG -> GEOM wait and the fragment writes it covers */
struct pvr_geom_defer_write {
   struct pvr_geom_range range;
   uint64_t lo, hi; /* the first and last FRAG job (sequence) that wrote it since synced */
};

struct pvr_geom_defer {
   struct vk_sync *sync; /* NULL: nothing deferred */
   uint64_t frag_seq;    /* FRAG jobs submitted */
   uint64_t armed_seq;   /* FRAG jobs <= this are covered by sync */
   uint64_t synced_seq;  /* FRAG jobs <= this are ordered before every later geometry job */
   uint64_t opaque_min;  /* 0, or the first FRAG job > synced_seq whose writes are opaque */
   uint64_t opaque_max;  /* the last FRAG job whose writes are opaque */
   /* last_job_signal_sync[FRAG] is a noop render's (already signalled) sync, not a submitted job's: its being
    * signalled says nothing about earlier fragment jobs */
   bool frag_last_noop;
   uint32_t write_count;
   struct pvr_geom_defer_write w[PVR_GEOM_DEFER_MAX_WRITES];
   /* PVR_DEBUG=pass_log counters (B and G lines) */
   uint32_t n_defer, n_drop, n_keep, n_done;
   uint32_t keep_hit, keep_vs, keep_fs;
};

static inline unsigned
pvr_geom_precise_level(const struct pvr_device_info *dev_info)
{
   static int level = -1;

   /* G5P draws only (pvr_arch_g5p_gfx.c records each draw's reads); the A7's
    * renders take another draw path (pvr_g3_tri()), the A10 (G9P) and Rogue
    * keep the old waits */
   if (!PVR_HAS_FEATURE(dev_info, apple_g5p) || PVR_HAS_FEATURE(dev_info, apple_g3))
      return 0;
   if (level < 0) {
      const char *e = getenv("PVR_GEOM_PRECISE");
      level = e ? CLAMP(atoi(e), 0, 2) : 2;
   }
   return level;
}

static inline bool
pvr_geom_ranges_overlap(const struct pvr_geom_range *a, const struct pvr_geom_range *b)
{
   return a->start < b->end && b->start < a->end;
}

static inline void
pvr_geom_hazard_add_read(struct pvr_geom_hazard *hz, struct pvr_geom_range r)
{
   if (r.start >= r.end || hz->reads_opaque)
      return;
   for (unsigned i = 0; i < hz->read_count; i++) {
      if (hz->reads[i].start == r.start && hz->reads[i].end == r.end)
         return;
   }
   if (hz->read_count >= PVR_GEOM_HAZARD_MAX_READS) {
      hz->reads_opaque = PVR_GEOM_OPAQUE_READS;
      return;
   }
   hz->reads[hz->read_count++] = r;
}

static inline void
pvr_geom_hazard_add_write(struct pvr_geom_hazard *hz, struct pvr_geom_range r)
{
   if (r.start >= r.end || hz->writes_opaque)
      return;
   for (unsigned i = 0; i < hz->write_count; i++) {
      if (hz->writes[i].start == r.start && hz->writes[i].end == r.end)
         return;
   }
   if (hz->write_count >= PVR_GEOM_HAZARD_MAX_WRITES) {
      hz->writes_opaque = true;
      return;
   }
   hz->writes[hz->write_count++] = r;
}

/* A secondary command buffer's render merged into the primary's */
static inline void
pvr_geom_hazard_merge(struct pvr_geom_hazard *dst, const struct pvr_geom_hazard *src)
{
   dst->draws += src->draws;
   if (src->reads_opaque && !dst->reads_opaque)
      dst->reads_opaque = src->reads_opaque;
   for (unsigned i = 0; i < src->read_count; i++)
      pvr_geom_hazard_add_read(dst, src->reads[i]);
   dst->writes_opaque |= src->writes_opaque;
   for (unsigned i = 0; i < src->write_count; i++)
      pvr_geom_hazard_add_write(dst, src->writes[i]);
}

/* Descriptor-set side (pvr_arch_descriptor_set.c) */
static inline struct pvr_geom_set_image *
pvr_geom_set_find(struct pvr_geom_set_images *s, uint32_t binding, uint32_t element)
{
   for (unsigned i = 0; i < s->count; i++) {
      if (s->img[i].binding == binding && s->img[i].element == element)
         return &s->img[i];
   }
   return NULL;
}

static inline void
pvr_geom_set_store(struct pvr_geom_set_images *s, uint32_t binding, uint32_t element,
                   struct pvr_geom_range range)
{
   struct pvr_geom_set_image *e;

   if (binding > UINT16_MAX || element > UINT16_MAX) {
      s->overflow = true;
      return;
   }
   e = pvr_geom_set_find(s, binding, element);
   if (!e) {
      if (range.start >= range.end)
         return; /* no image, nothing recorded */
      if (s->count >= PVR_GEOM_SET_MAX_IMAGES) {
         s->overflow = true;
         return;
      }
      e = &s->img[s->count++];
      e->binding = binding;
      e->element = element;
   }
   e->range = range;
}

/* Queue side (pvr_arch_queue.c) */

/* FRAG jobs <= seq are now ordered before every later geometry job */
static inline void
pvr_geom_defer_advance(struct pvr_geom_defer *d, uint64_t seq)
{
   uint32_t n = 0;

   if (seq <= d->synced_seq)
      return;
   d->synced_seq = seq;
   for (uint32_t i = 0; i < d->write_count; i++) {
      struct pvr_geom_defer_write w = d->w[i];

      if (w.hi <= seq)
         continue;
      w.lo = MAX2(w.lo, seq + 1);
      d->w[n++] = w;
   }
   d->write_count = n;
   /* opaque jobs between the two are not enumerated: assume the first is the next one */
   if (d->opaque_min && d->opaque_min <= seq)
      d->opaque_min = d->opaque_max > seq ? seq + 1 : 0;
}

/* A FRAG job was submitted with these writes */
static inline void
pvr_geom_defer_note_frag(struct pvr_geom_defer *d, const struct pvr_geom_hazard *hz)
{
   const uint64_t seq = ++d->frag_seq;

   d->frag_last_noop = false;

   if (hz->writes_opaque) {
      if (!d->opaque_min)
         d->opaque_min = seq;
      d->opaque_max = seq;
      return;
   }
   for (unsigned i = 0; i < hz->write_count; i++) {
      const struct pvr_geom_range r = hz->writes[i];
      bool found = false;

      for (uint32_t j = 0; j < d->write_count; j++) {
         if (d->w[j].range.start == r.start && d->w[j].range.end == r.end) {
            d->w[j].hi = seq;
            found = true;
            break;
         }
      }
      if (found)
         continue;
      if (d->write_count >= PVR_GEOM_DEFER_MAX_WRITES) {
         if (!d->opaque_min)
            d->opaque_min = seq;
         d->opaque_max = seq;
         continue;
      }
      d->w[d->write_count++] = (struct pvr_geom_defer_write){ .range = r, .lo = seq, .hi = seq };
   }
}

enum pvr_geom_need {
   PVR_GEOM_NEED_NONE = 0,
   PVR_GEOM_NEED_HIT, /* reads a range a covered FRAG job wrote */
   PVR_GEOM_NEED_VS,  /* the geometry stage is opaque */
   PVR_GEOM_NEED_FS,  /* a covered FRAG job's writes are opaque */
};

/* Does a render with this record need the deferred wait (FRAG jobs in (synced, armed])? */
static inline enum pvr_geom_need
pvr_geom_defer_need(const struct pvr_geom_defer *d, const struct pvr_geom_hazard *hz)
{
   if (!hz->draws)
      return PVR_GEOM_NEED_NONE; /* a geometry job without draws reads nothing */
   if (hz->reads_opaque)
      return PVR_GEOM_NEED_VS;
   if (d->opaque_min && d->opaque_min > d->synced_seq && d->opaque_min <= d->armed_seq)
      return PVR_GEOM_NEED_FS;
   for (uint32_t i = 0; i < d->write_count; i++) {
      const struct pvr_geom_defer_write *w = &d->w[i];

      if (w->lo > d->armed_seq || w->hi <= d->synced_seq)
         continue;
      for (unsigned j = 0; j < hz->read_count; j++) {
         if (pvr_geom_ranges_overlap(&w->range, &hz->reads[j]))
            return PVR_GEOM_NEED_HIT;
      }
   }
   return PVR_GEOM_NEED_NONE;
}

#endif /* PVR_GEOM_HAZARD_H */
