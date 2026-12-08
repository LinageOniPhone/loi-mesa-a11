/*
 * Copyright © 2026 OrchardLinux contributors
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Clear fold (A8/A9, G5P; not the A7's apple_g3 path): a render that draws nothing is not submitted
 * when a later render in the same vkQueueSubmit batch re-initialises (load
 * op CLEAR or DONT_CARE) everything it stores, over the same subresources
 * and at least its render area, and nothing in between can read what it
 * stored. Every render job costs a firmware round trip (TA -> 3D, ~0.6-1 ms
 * on the A9) even when it only clears; a game that clears a target in one
 * render pass and clears it again in the next (Firefox WebGPU's Carbon:
 * one 1024x656 colour + D32S8 clear-only pass per frame) pays it for
 * nothing.
 *
 * Why the skipped render's contents cannot be observed:
 *  - it draws nothing, records no vkCmdClearAttachments, no query, no
 *    resolve, and is one whole render (no suspend/resume, no split): its
 *    only effects are its stores;
 *  - every stored attachment is left in an attachment-only layout
 *    (COLOR/DEPTH/STENCIL/DEPTH_STENCIL_ATTACHMENT_OPTIMAL, ATTACHMENT_OPTIMAL).
 *    A shader read (sampled, storage, input attachment outside a render
 *    pass), a transfer and a present all need another layout, so the image
 *    must go through a layout transition first: an image barrier naming it
 *    (recorded below as a "taint"), or a render pass naming it (a render
 *    event). Either stops the fold;
 *  - images are compared by device-address range, so an alias is caught
 *    too; linear-tiling images (whose contents a buffer alias may read with
 *    a defined layout) and external images are never folded;
 *  - the decision is made per submit batch, never at record time: command
 *    buffers are recorded independently and may be submitted in any order
 *    or several times. Nothing is carried past the batch, so other queues,
 *    semaphores, fences, host access and exports only ever see the batch's
 *    end state, which the overwriting render defines;
 *  - events (host-visible mid-batch) and secondary command buffers stop it.
 *
 * The skipped render submits no job, but its syncs are kept exact
 * (pvr_arch_queue.c): when barriers before it left waits for the next
 * geometry or fragment job, null jobs (syncobj transfers, no CPU wait)
 * stand in for its two jobs, signalling after those waits and after the
 * jobs before it, as its jobs would have. A later barrier whose source is
 * the fragment stage then still covers what the skipped render waited for
 * (Vulkan chains dependencies through stages, not through commands).
 * Without pending waits nothing is submitted at all.
 *
 * PVR_CLEAR_FOLD=0 turns it off (default on). PVR_DEBUG=pass_log prints a K
 * line per clear-only render with the decision (pvr_pass_log.h).
 * See docs/gpu/clear-fold-20261203.md in the linux-a9 workspace.
 */

#ifndef PVR_CLEAR_FOLD_H
#define PVR_CLEAR_FOLD_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <vulkan/vulkan_core.h>

#include "pvr_device_info.h"

struct pvr_image;
struct pvr_sub_cmd;

/* attachments listed per render; a render with more is "opaque" (stops a fold, is never folded) */
#define PVR_CLEAR_FOLD_MAX_ATT 10
/* events looked at after a candidate before giving up */
#define PVR_CLEAR_FOLD_LOOKAHEAD 1024

enum pvr_clear_fold_kind {
   PVR_CLEAR_FOLD_RENDER = 0, /* a graphics sub-command and the attachments it names */
   PVR_CLEAR_FOLD_TAINT,      /* an image barrier to a layout something may read (or a queue transfer) */
   PVR_CLEAR_FOLD_BLOCK,      /* an event command or vkCmdExecuteCommands */
};

/* the decision on a clear-only render (pass log K lines) */
enum pvr_clear_fold_why {
   PVR_CLEAR_FOLD_OK = 0,      /* a candidate (record time) / folded (submit time) */
   PVR_CLEAR_FOLD_WHY_DRAWS,   /* it draws or clears with vkCmdClearAttachments: not a clear-only render */
   PVR_CLEAR_FOLD_WHY_SPLIT,   /* suspend/resume, a split render, several subpasses or layers, multiview */
   PVR_CLEAR_FOLD_WHY_QUERY,   /* a query is active */
   PVR_CLEAR_FOLD_WHY_RESOLVE, /* it resolves */
   PVR_CLEAR_FOLD_WHY_IMAGE,   /* it stores a linear-tiling or external image */
   PVR_CLEAR_FOLD_WHY_LAYOUT,  /* it leaves a stored attachment in a layout a shader or transfer may read */
   PVR_CLEAR_FOLD_WHY_ATTS,    /* more than PVR_CLEAR_FOLD_MAX_ATT attachments */
   PVR_CLEAR_FOLD_WHY_REFUSED, /* refused by the chip (not run anyway) */
   PVR_CLEAR_FOLD_WHY_END,     /* nothing later in the batch re-initialises it */
   PVR_CLEAR_FOLD_WHY_BARRIER, /* an image barrier makes it readable first */
   PVR_CLEAR_FOLD_WHY_BLOCK,   /* an event, a secondary command buffer, or a command buffer not tracked */
   PVR_CLEAR_FOLD_WHY_READER,  /* a later render uses it without re-initialising all of it */
   PVR_CLEAR_FOLD_WHY_COUNT,
};

static inline const char *
pvr_clear_fold_why_str(unsigned why)
{
   static const char *const s[PVR_CLEAR_FOLD_WHY_COUNT] = {
      "ok", "draws", "split", "query", "resolve", "image", "layout", "atts", "refused",
      "end", "barrier", "block", "reader",
   };
   return why < PVR_CLEAR_FOLD_WHY_COUNT ? s[why] : "?";
}

struct pvr_clear_fold_att {
   const struct pvr_image *image;
   uint64_t start, end; /* the image's device-address range [start, end) */
   uint16_t mip, layer, layers;
   uint8_t init;  /* aspects this render re-initialises (load op CLEAR or DONT_CARE, attached and used) */
   uint8_t store; /* aspects this render stores */
};

struct pvr_clear_fold_ev {
   uint8_t kind;    /* enum pvr_clear_fold_kind */
   uint8_t why;     /* RENDER: PVR_CLEAR_FOLD_OK if it may be folded, else why not */
   bool overwriter; /* RENDER: one whole render whose load ops apply (may re-initialise attachments) */
   bool opaque;     /* RENDER: names more attachments than listed */
   uint8_t natt;
   uint16_t layers;         /* RENDER: layers rendered (framebuffer layers / layerCount; 0: unknown) */
   struct pvr_sub_cmd *sub; /* RENDER */
   VkRect2D area;           /* RENDER: the render area */
   uint64_t start, end;     /* TAINT: the image's range */
   struct pvr_clear_fold_att att[PVR_CLEAR_FOLD_MAX_ATT];
};

/* the A7, A8 and A9 (G5P); the A10 (G9P) merges renders instead and keeps its jobs */
static inline bool
pvr_clear_fold_enabled(const struct pvr_device_info *dev_info)
{
   static int on = -1;

   if (!PVR_HAS_FEATURE(dev_info, apple_g5p) || PVR_HAS_FEATURE(dev_info, apple_g3))
      return false;
   if (on < 0) {
      const char *e = getenv("PVR_CLEAR_FOLD");
      on = e ? atoi(e) != 0 : 1;
   }
   return on;
}

/* a layout only attachment accesses may use: nothing reads the image in it outside a render pass */
static inline bool
pvr_clear_fold_layout_attachment_only(VkImageLayout layout)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      return true;
   default:
      return false;
   }
}

static inline bool
pvr_clear_fold_load_reinits(VkAttachmentLoadOp op)
{
   return op == VK_ATTACHMENT_LOAD_OP_CLEAR || op == VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}

static inline bool
pvr_clear_fold_rect_contains(const VkRect2D *outer, const VkRect2D *inner)
{
   const int64_t ox1 = (int64_t)outer->offset.x + outer->extent.width;
   const int64_t oy1 = (int64_t)outer->offset.y + outer->extent.height;
   const int64_t ix1 = (int64_t)inner->offset.x + inner->extent.width;
   const int64_t iy1 = (int64_t)inner->offset.y + inner->extent.height;

   return outer->offset.x <= inner->offset.x && outer->offset.y <= inner->offset.y && ox1 >= ix1 && oy1 >= iy1;
}

#endif /* PVR_CLEAR_FOLD_H */
