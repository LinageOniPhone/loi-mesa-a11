/*
 * Copyright © 2026 Orchard contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * PVR_DEBUG=pass_log: one line per hardware render (graphics sub-command)
 * when it is recorded, one line per job-submit ioctl, one line per new
 * graphics pipeline. Chip-agnostic: the same records on every PowerVR chip;
 * the chip's own effective choices (background, empty tiles, ...) are added
 * where that chip's job init made them.
 *
 * Output: the file PVR_PASS_LOG names, suffixed ".<pid>" (one file per
 * process), else stderr. Every line is written with one write() so lines
 * never interleave, and none are dropped or sampled: a later join with the
 * kernel's ftrace (trace_clock mono) matches submit lines by CLOCK_MONOTONIC
 * time and thread id.
 *
 * Line formats (fields are key=value, space separated):
 *   F pipe=<fs id> vs=<vs id> samplers=<n> ycbcr=<n> blend=<0/1> ztest=<0/1>
 *     zwrite=<0/1> cwm=<hex>                        a new graphics pipeline
 *   P pass=<serial> ...                             a recorded render
 *   S t0=<ns> t1=<ns> tid=<tid> type=<render|compute|transfer> jobs=<types>
 *     pass=<serial or 0> res=<VkResult>             a job-submit ioctl
 *   Q t=<ns> cmdbufs=<n> waits=<n> signals=<n>     a vkQueueSubmit batch
 *   R pass=<serial> refused                         a render the chip refused (not submitted)
 *   V img=@<addr> fmt=<format> <w>x<h> planes=<n> ext=<0/1> aspect=<hex>
 *                                                   a view of an imported or multi-planar image
 *   T img=@<addr> fmt=<format> <w>x<h> levels=<n> layers=<n> layout=<lin|twd> usage=<hex> ext=<0/1>
 *                                                   first sampled-image descriptor naming an image
 *   B t=<ns> src=<hex> dst=<hex> waits=<n>          a pipeline barrier event
 *   K pass=<serial> fold=1 by=<serial or 0> | fold=0 why=<reason>
 *                                                   a render with no draws and no vkCmdClearAttachments,
 *                                                   at submit: not submitted (folded into the later render
 *                                                   "by", 0: it stores nothing) or why it runs
 *                                                   (pvr_clear_fold.h)
 * P lines end with crect=<x>,<y>,<w>x<h>|- cfirst=<0/1>: the vkCmdClearAttachments rectangles' union
 * (bbox merges it with the draws' scissors) and whether the first clear preceded every draw.
 */

#ifndef PVR_PASS_LOG_H
#define PVR_PASS_LOG_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "pvr_debug.h"
#include "util/macros.h"

#define PVR_PASS_LOG_MAX_PIPES 8

/* what a render's draws did, counted while it is recorded */
struct pvr_pass_log_stats {
   uint32_t draws;     /* every draw call */
   uint32_t indexed;   /* of them indexed */
   uint32_t indirect;  /* of them indirect */
   uint32_t clears;    /* vkCmdClearAttachments calls */
   uint32_t ycbcr;     /* draws whose pipeline samples through a YCbCr conversion */
   uint32_t no_pipe;   /* draws with no graphics pipeline bound */
   uint32_t ext;       /* draws with a bound set that holds an imported (dma-buf) or multi-planar image */
   /* the union of the draws' scissors and the clears' rectangles (bbox_valid: any) */
   bool bbox_valid;
   int32_t bx0, by0, bx1, by1;
   uint32_t npipes;    /* distinct fragment programs */
   bool pipes_overflow;
   uint32_t pipes[PVR_PASS_LOG_MAX_PIPES];
   uint64_t verts;           /* Σ vertexCount|indexCount × instanceCount of direct draws */
   uint32_t nsets;           /* distinct descriptor sets bound at draws (≤ 16) */
   bool sets_overflow;
   const void *sets[16];
   uint32_t tex, tex_lin, tex_lin_pot, tex_lin_big; /* sampled-image bindings in those sets */
   /* the vkCmdClearAttachments rectangles alone (crect_valid: any), and whether the first one came
    * before any draw (a clear that a load op could do instead) */
   bool crect_valid, clear_first;
   int32_t cx0, cy0, cx1, cy1;
};

/* what the pipeline log needs of a graphics pipeline (struct pvr_graphics_pipeline) */
struct pvr_pass_log_pipe {
   uint32_t fs_id; /* first 32 bits of the fragment SPIR-V's BLAKE3; 0 = driver-internal */
   uint32_t vs_id;
   uint16_t samplers; /* sampled-image bindings in the layout */
   uint16_t ycbcr;    /* of them with an immutable YCbCr-conversion sampler */
};

static inline bool
pvr_pass_log_enabled(void)
{
   return PVR_IS_DEBUG_SET(PASS_LOG);
}

void pvr_pass_log_printf(const char *fmt, ...) PRINTFLIKE(1, 2);

uint64_t pvr_pass_log_now_ns(void);
uint32_t pvr_pass_log_next_serial(void);

uint32_t pvr_pass_log_stage_id(const VkPipelineShaderStageCreateInfo *info);

void pvr_pass_log_draw(struct pvr_pass_log_stats *s, const struct pvr_pass_log_pipe *pipe, bool indexed,
                       bool indirect, uint64_t verts);

/* returns true once per distinct image pointer in the process (for T lines) */
bool pvr_pass_log_image_first(const void *img);

/* add a rectangle to the render's drawn area */
void pvr_pass_log_rect(struct pvr_pass_log_stats *s, int32_t x, int32_t y, uint32_t w, uint32_t h);

/* the render whose job the calling thread submits next (0: none); read by the winsys' submit line */
void pvr_pass_log_set_current(uint32_t serial);

/* the winsys' job-submit ioctl: @jobs is a string of job-type letters (g f c t) */
void pvr_pass_log_submit(const char *type, const char *jobs, uint64_t t0, uint64_t t1, int result);

/* "B8G8R8A8_UNORM" for VK_FORMAT_B8G8R8A8_UNORM */
const char *pvr_pass_log_format(VkFormat format);

#endif /* PVR_PASS_LOG_H */
