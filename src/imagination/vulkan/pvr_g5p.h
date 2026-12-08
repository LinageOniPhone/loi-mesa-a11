/* SPDX-License-Identifier: MIT */
/*
 * Apple's A9 GPU (G5P, has_apple_g5p): the G5P paths of the PowerVR driver.
 *
 * G5P follows G9P's shape (pvr_g9p.h, the G9P driver): it keeps the pvr_*
 * object model (devices, command buffers, render passes, descriptors,
 * images, the queue, WSI, pdsc and csbgen) and replaces the pieces that
 * face the hardware through hooks, each in a
 * PVR_HAS_FEATURE(dev_info, apple_g5p) branch of its own. The programs it
 * uploads come from pdsc (PDS) and from the G5P backend in
 * src/imagination/g5p (USC); none is a captured Apple binary.
 */

#ifndef PVR_G5P_H
#define PVR_G5P_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

/* Zink retries device-memory errors; wgpu survives only OOM failures.
 * Keep refusal internal and map it at creation/recording API boundaries. */
static inline VkResult pvr_refusal_to_api(VkResult result)
{
   return result == VK_ERROR_FEATURE_NOT_PRESENT ? VK_ERROR_OUT_OF_HOST_MEMORY : result;
}

#include <stdio.h>
#include "util/log.h"
#include "util/u_atomic.h"
#include "vk_log.h"

/* Whether a refusal's text is new at its call site: a small table of text hashes (racing threads can at worst
 * print one twice); a full table leaves only the count rule below. */
static inline bool pvr_g5p_refusal_new(uint32_t *seen, unsigned n, const char *text)
{
   uint32_t h = 2166136261u;
   for (const char *p = text; *p; p++)
      h = (h ^ (uint8_t)*p) * 16777619u;
   h |= !h;
   for (unsigned i = 0; i < n; i++) {
      const uint32_t v = p_atomic_read(&seen[i]);
      if (v == h)
         return false;
      if (!v && p_atomic_cmpxchg(&seen[i], 0, h) == 0)
         return true;
   }
   return false;
}

/* Refusal kinds are keyed by their call site (pipeline validation or pass/draw
 * validation). Every distinct reason is printed once; a repeated one on
 * occurrences 1, 2, 4, ... of its call site, so tolerant workloads cannot emit
 * one warning per draw (a pipeline refused again for the same program is such
 * a repeat). Keep vk_errorf for debug callbacks and preserve the internal
 * refusal result. */
#define G5P_REFUSE(obj, ...)                                                  \
   ({                                                                        \
      static uint32_t refusal_count, refusal_seen[32];                       \
      char refusal_text[768];                                                \
      snprintf(refusal_text, sizeof(refusal_text), __VA_ARGS__);             \
      uint32_t occurrence = p_atomic_inc_return(&refusal_count);              \
      if (pvr_g5p_refusal_new(refusal_seen, 32, refusal_text) ||             \
          (occurrence && !(occurrence & (occurrence - 1))))                   \
         mesa_logw("G5P refuses: %s", refusal_text);                          \
      vk_errorf((obj), VK_ERROR_FEATURE_NOT_PRESENT, "G5P: %s", refusal_text); \
   })

#include "pvr_common.h"
#include "pvr_limits.h"

/* The pdsc features of a PDS program: the A9 encodes DOUT in Apple's extended
 * form (src0 at bits 3-9, src1 at 10-17), as the A10 does; the A8 in Rogue's
 * (src0 at 8-14, src1 at 16-23). The A8's form is decoded from Metal's PDS
 * programs on an A8 (OrchardLinux/gpu a8/M2-IOS-CAPTURE.md): DOUTW of temps q0
 * with the control in data dword 2 is 0xf0024001 there, 0xf0000a01 on the A10.
 * Data words (DOUTU/DOUTD/DOUTW sources and controls) are the same in both.
 * For files that include pdsc.h. */
/* The base DOUTU's USC offsets count from. The A9's firmware has a PDS and a USC execution base (PLATFORM
 * +0x10/+0x18, powervr's two heap bases). The A8's has one: Apple writes 0x3_00000000 to both of its pair
 * (PLATFORM +0x20/+0x28; Apple's code runs there and faults at 0x1_ on the device), so its USC code
 * counts from the PDS heap's base: the kernel puts the PDS heap at that base and the USC heap above it in the
 * same 4 GiB window. For files that include pvr_device.h. */
#define PVR_G5P_USC_EXEC_BASE(device) \
   (PVR_HAS_FEATURE(&(device)->pdevice->dev_info, apple_g4p) ? (device)->heaps.pds_heap->base_addr.addr \
                                                             : (device)->heaps.usc_heap->base_addr.addr)

#define PVR_G5P_PDS_FEATURES(dev_info) \
   (PVR_HAS_FEATURE(dev_info, apple_g4p) ? (enum pdsc_feature)0 : PDSC_FEATURE_DOUT_EXT)

/* A sampler's mipLodBias, clamped to +-maxSamplerLodBias, as an f32 in its descriptor's metadata
 * (pvr_sampler_descriptor::meta): the A9 sampler word has no bias field, so the LOD-bias program variant adds
 * it in the shader (pvr_g5p_nir.c lod_bias_lower()). */
#define PVR_G5P_SAMPLER_META_LOD_BIAS PCO_SAMPLER_META_RSVD2
#define PVR_G5P_MAX_SAMPLER_LOD_BIAS 16.0f
#define PVR_G5P_MAX_LOD_SAMPLERS 16 /* PCO_G5P_MAX_LOD_SAMPLERS */
struct pvr_g5p_lod_bias_src;

/* User clip distances are written to the A9 TA user planes. */
static inline bool
pvr_g5p_clip_distance_probe(void)
{
   return true;
}
#include "pvr_macros.h"
#include "util/simple_mtx.h"
#include "vk_meta.h"
#include "pvr_g5p_xfb_core.h"

struct pvr_cmd_buffer;
struct pvr_device;
struct pvr_descriptor_set;
struct pvr_render_job;
struct pvr_renderpass_hwsetup_render;
struct pvr_sub_cmd_gfx;
struct pvr_suballoc_bo;

/* Colour-target counts with programs: 1, 2 and 4 (Apple's packed-f16 pass), then 5..8 compact UNORM8
 * with a BGRA8 clear (variants 3..6) and an RGBA8 clear (7..10). 3 runs as 4. */
#define PVR_G5P_MRT_VARIANTS 11

/*
 * The device-level programs every G5P render uses, uploaded once per
 * device. PDS programs are built with pdsc, USC programs by the G5P
 * backend's generators (src/imagination/g5p/g5p_mrt_programs.h,
 * g5p_usc.h). A kick is the shape the hardware's program registers take: 16
 * bytes of data (the USC program's DOUTU word) and, at +0x20, DOUTU + HALT.
 */
struct pvr_g5p_programs {
   /* PDS: a lone HALT with 16 zero data bytes (the context store and resume
    * tasks, as on G9P, and the TA context program, ta_pds; route (b) on
    * hardware) */
   struct pvr_pds_upload halt;
   /* USC: background clear and end of tile, per target-count variant */
   struct pvr_suballoc_bo *clear_usc[PVR_G5P_MRT_VARIANTS];
   struct pvr_suballoc_bo *eot_usc[PVR_G5P_MRT_VARIANTS];
   /* PDS kicks of the clear programs (PDS_BGRND0's shader) */
   struct pvr_pds_upload clear_kick[PVR_G5P_MRT_VARIANTS];
   /* the A8's background programs for one R8 [0] or RG8 [1] target (g5p_mrt_clear_usc_g4p_narrow()) */
   struct pvr_suballoc_bo *clear_usc_narrow[2];
   struct pvr_pds_upload clear_kick_narrow[2];
   /* the A8's background program for one RGBA8UI target (g5p_mrt_clear_usc_g4p_rgba8ui()) */
   struct pvr_suballoc_bo *clear_usc_rgba8ui;
   struct pvr_pds_upload clear_kick_rgba8ui;
   /* the A8's background program for one R32F target (g5p_mrt_clear_usc_g4p_r32f()) */
   struct pvr_suballoc_bo *clear_usc_r32f;
   struct pvr_pds_upload clear_kick_r32f;
   /* PDS code: the clear colour's DOUTD (PDS_BGRND0's texunicode; its data,
    * {floats, control}, is per render) and the end of tile, DOUTD of the PBE
    * words then DOUTU of the end-of-tile program (data per render) */
   struct pvr_pds_upload clear_dma, eot;
   /* the TA's end-of-stream program (the render's TA program slot): a
    * branch to the next 64-byte block, padding, end of task; and its kick */
   struct pvr_suballoc_bo *ta_usc;
   struct pvr_pds_upload ta_kick;
   /* the TA scratch the kernel's records point into, and the V2 tables of
    * a render that has none of its own (the template's sizes) */
   struct pvr_suballoc_bo *scratch, *scissor_pool, *dbias_pool;
   /* a render without colour attachments: the PBE target of its end of tile, a 16x16 R8 surface the PBE cuts
    * every pixel past to (pvr_arch_g5p.c g5p_job_init()) */
   struct pvr_suballoc_bo *null_rt;
   /* 4x (pvr_g5p_msaa.c): per-(emits, store_mask) end-of-tile USC programs
    * (cached lazily under clear_lock), and sample-rate kicks of clear_usc[0..2]
    * (1, 2, 4 targets; DOUTU src0[34:33] 2) */
   struct {
      uint8_t emits;
      uint8_t store_mask;
      struct pvr_suballoc_bo *usc;
   } eot_ms[32];
   unsigned eot_ms_count;
   struct pvr_pds_upload clear_kick_ms[3];
   /* the background of a loaded colour attachment (loadOp LOAD): the
    * compiled load program (pvr_g5p_compile_load()), its kick, and the PDS
    * code of its uploads, one DOUTD each (data per render: the sources,
    * then the controls). NULL load_usc: the backend refused it, and a LOAD
    * render is refused with load_refusal. */
   struct pvr_suballoc_bo *load_usc;
   struct pvr_pds_upload load_kick, load_dma;
   unsigned load_temps, load_common_dwords, load_uploads;
   struct {
      unsigned kind; /* PCO_G5P_UPLOAD_IMAGE, _SAMPLER or _IMAGE_SIZE */
      unsigned dwords, common, binding; /* binding: the target an IMAGE upload reads (5..8 targets) */
   } load_upload[32];
   char load_refusal[128];
   /* Lazy integer variants: float device allocation order remains identical. */
   struct pvr_g5p_programs *raw_load[11]; /* scalar R8 uses10/11, separate fromRGBA8 */
   /* Lazy compact LOAD programs: 5..8 targets, BGRA8 [0..3] and RGBA8 [4..7] */
   struct pvr_g5p_programs *mrt_load[8];
   /* Lazy 4x LOAD (one UNORM/float target, pvr_g5p_compile_load_ms()), kicked at sample rate */
   struct pvr_g5p_programs *ms_load;
   /* the A8's colour LOAD background (g5p_mrt_load_usc_g4p()): its USC, kick and the three-DOUTD loader */
   struct pvr_suballoc_bo *a8_load_usc;
   struct pvr_pds_upload a8_load_kick, a8_load_dma;
   /* its one-target R8 form (g5p_mrt_load_usc_g4p_r8(), lazy: the device's other allocations keep their order) */
   struct pvr_suballoc_bo *a8_load_r8_usc;
   struct pvr_pds_upload a8_load_r8_kick;
   /* raw clear programs by total output words: 2, 4, 8 (two 32-bit integer targets) */
   struct pvr_suballoc_bo *raw_clear_usc[4]; /*2/4/8 words, then scalar1 */
   /* raw end-of-tile programs by target count: 1, 2 */
   struct pvr_suballoc_bo *raw_eot_usc[2];
   struct pvr_suballoc_bo *narrow_eot_usc; /* native16-bit source layout */
   struct pvr_pds_upload raw_clear_kick[4];
};

/*
 * The parameter buffer of a render (bytes): what the device's free list asks
 * the kernel for. On the A9 the list holds no pages; its size is the smallest
 * parameter manager pool the kernel builds for the render, which it raises to
 * what the render target's tiles need, at most 128 blocks of 128 KiB.
 *
 * The pool does not grow during a scene, and the kernel has no partial
 * render: a scene whose geometry needs more parameter memory than the pool
 * stops the geometry job without a fault, and the job times out. A pool sized
 * from a small target's tiles (4 MiB, 32 blocks, below 974 tiles) can be too
 * small for a 3D scene drawn into it. Ask for the largest pool the kernel
 * builds, 16 MiB. PVR_G5P_FREE_LIST_MB overrides it.
 */
#define PVR_G5P_FREE_LIST_SIZE (16U * 1024U * 1024U)

/* G5P's per-device state (pvr_device::g5p), allocated by g5p_device_init() */
struct g3_program;
struct pvr_g5p_device {
   struct pvr_g5p_programs programs;
   /* the A7's transfer kernel (pvr_arch_g3_compute.c), made at first use under clear_lock */
   struct g3_program *a7_copy[4];       /* copy, fill; then the byte-granular copy, fill */
   struct pvr_suballoc_bo *a7_copy_bo[4];
   /* every render target dataset's local free list (pvr_arch_job_render.c) */
   struct pvr_free_list *free_list;
   /* vkCmdClearAttachments' clear quad (pvr_arch_g5p_gfx.c): its pipeline
    * layout (fragment push constants 0..15) and a pipeline per colour
    * format and colour write mask (0xf, or 0 for a depth/stencil-only
    * clear), made at first use */
   simple_mtx_t clear_lock;
   VkPipelineLayout clear_layout;
   struct {
      VkFormat format;
      uint8_t write_mask;
      uint8_t samples;
      VkPipeline pipeline;
   } clear[16];
   unsigned clear_count;
   /* vk_meta: image blits as fragment work (pvr_arch_g5p_meta.c) */
   struct vk_meta_device meta;
   bool meta_ready;
};

/* What a G5P render job hands its geometry and fragment streams (pvr_render_job::g5p) */
struct pvr_g5p_job {
   uint64_t vdm_va;             /* the control stream, one block */
   uint32_t background[8];      /* PDS_BGRND0..3 (64-bit registers: 8-byte aligned) */
   uint32_t eot[4];             /* EVENT_PIXEL_PDS data, code, info */
   uint64_t a8_pbe[2];          /* the A8: target 0's PBESTATE_REG_WORD0/1 (g5p_pbe_a8_reg_words()) */
   uint32_t a8_eot_format;      /* the A8: the EOT state's format word, PBE packmode << 16 | conversion */
   uint8_t a8_narrow_halves;    /* the A8: one R8 (1) or RG8 (2) target: one-word output (Apple's 111c) */
   /* the A8's second colour target (MRT2): its PBE words, address and EOT format word */
   uint64_t a8_pbe_t1[2];
   uint64_t a8_t1_addr;
   uint32_t a8_eot_format_t1;
   uint32_t vdm_bytes;          /* through STREAM_TERMINATE */
   uint32_t width, height;
   unsigned targets;            /* colour targets, 1, 2 or 4 */
   unsigned raw_words;          /* integer tile storage: two or four words, eight for two raw32 targets */
   unsigned raw_pixel_width;    /* native R8 has one source word, two tile words */
   uint32_t dbias_count;        /* entries of upstream's depth-bias table, 0 without one */
   uint32_t scissor_count;      /* entries of upstream's scissor table, 0 without one */
   uint32_t samples;            /* 1 or 4 (hw_render->sample_count) */
   bool msaa_resolve;           /* 4x: the PBE resolves target 0 into a one-sample view */
   bool skip_empty_tiles;
   bool enabled;
   bool a7_ta_only;             /* the A7, PVR_G3_GFX=ta: the geometry job alone (pvr_g3_gfx()) */
   /* Colour targets below the PBE's 64-byte base (small twiddled mip levels sit back to back): the render
    * stores into an aligned scratch copy, which the queue copies into the level once the fragments finish
    * (pvr_arch_g5p_small_level_copy()). A lone twiddled level's bytes do not depend on its base address. */
   /* A render that changes nothing (no draws, every attachment loaded, none cleared) with a target G5P cannot
    * render, a layered one (Zink ends render passes so): not submitted; the queue waits for what it waited for
    * and signals its syncs (pvr_arch_queue.c) */
   bool noop;
   unsigned small_fix_count;
   struct {
      uint64_t dst_va;
      void *scratch;
      uint32_t size;               /* the level's bytes */
      uint16_t width, height;      /* the level's extent (its twiddle order) */
      uint16_t x0, y0, x1, y1;     /* the render area within it: only those texels are copied */
      uint8_t cpp;
   } small_fix[4];
   bool a7_clear;               /* the A7, PVR_G3_GFX=clear: Rogue background and end of tile (g5p_a7_clear()) */
   bool a7_pbe_a8;              /* the A7, PVR_G3_A7_PBE=a8: the A8's PBE register words (diagnostics) */
   bool a7_load;                /* the A7: a LOADed target, upstream's load-op background */
   uint64_t a7_bgnd1;           /* the A7's load op: PDS_BGRND1_BASE, its texture state's data */
   /* what the background does, for PVR_DEBUG=pass_log: loads the targets (else clears them), and why */
   bool load_background;
   bool partial_area;
};

/*
 * The A7 (apple_g3): PVR_G3_GFX picks the render path (default tri; off: no render jobs). It began as rung g0:
 * "ta" admits a render pass and submits its geometry job alone, with the TA state program a Rogue nop.end
 * (pvr_arch_g5p.c); no background, end of tile or fragment job, no graphics pipeline. NULL when unset.
 */
static inline const char *pvr_g3_gfx(void)
{
   /* default "tri": the full path ran on the J71 (clears, draws, textures, depth, LOAD, blending, Zink and an
    * on-screen demo, a7test overlays 8-19); PVR_G3_GFX=off makes the A7 compute only again */
   const char *v = getenv("PVR_G3_GFX");
   if (!v || !*v)
      return "tri";
   return strcmp(v, "off") ? v : NULL;
}

/* The A7, PVR_G3_GFX=tri (rung g2): graphics pipelines and draws take upstream's Rogue path (pco vertex and
 * fragment shaders, Rogue PDS programs, PPP state) instead of G5P's agx1 one; the job, streams, background and
 * end of tile stay the A7's (g5p_a7_clear()). has_g3 is PVR_HAS_FEATURE(dev_info, apple_g3). */
static inline bool pvr_g3_tri(bool has_g3)
{
   const char *v = pvr_g3_gfx();
   return has_g3 && v && !strcmp(v, "tri");
}

/* ---- graphics (pvr_arch_g5p_gfx.c, pvr_g5p_nir.c) ---- */

struct pco_g5p_fs_key;
struct pco_g5p_program;
struct pco_g5p_vs_link;
struct pvr_graphics_pipeline;
struct vk_graphics_pipeline_state;

/* The most vertex attributes and fetches of a G5P pipeline (PCO_G5P_MAX_ATTRIBS) */
#define PVR_G5P_MAX_FETCH 16

/* The index a vertex fetch's DDMAD multiplies the stride by: the vertex
 * (t0), the instance (t1: per-instance rate, divisor 1; the base instance
 * is added to t1 first), none (divisor 0: the first instance's element,
 * the draw folds it into the base and fetches with stride 0), or the
 * instance divided by `divisor` (> 1) in a temp pair, plus the base */
enum pvr_g5p_fetch_rate {
   PVR_G5P_FETCH_VERTEX,
   PVR_G5P_FETCH_INSTANCE,
   PVR_G5P_FETCH_INSTANCE_DIVISOR0,
   PVR_G5P_FETCH_INSTANCE_DIVISOR,
};

/* Distinct divisors > 1 a pipeline's fetch divides by (PDS temps t2..t7) */
#define PVR_G5P_MAX_DIVISORS 3

/* One vertex fetch: a DDMAD of `dwords` from binding `binding` at `offset`
 * into the unified store at dword `ao` (the A9 ICD's g5p_fetch), by `rate`
 * (enum pvr_g5p_fetch_rate) */
struct pvr_g5p_fetch {
   uint8_t binding, dwords, ao, rate;
   uint32_t offset, divisor;
   /* bytes the fetch reads past the end of its binding's last attribute in the element (the fetch reads whole
    * dwords, the ICD layout 16 bytes a location): the draw keeps that inside the buffer's GPU mapping */
   uint16_t overread;
};

/* One common-store upload of the fragment program (the backend's
 * pco_g5p_upload): `kind` a pco_g5p_upload_kind, read at each draw from the
 * bound descriptor (set, binding) + offset bytes (the level of an image-size
 * upload), `dwords` into common-store dword `common` */
#define PVR_G5P_MAX_FS_UPLOADS 40
struct pvr_g5p_upload {
   uint8_t kind, set, binding, dwords;
   uint16_t element, offset, common;
};

/*
 * A G5P graphics pipeline (pvr_graphics_pipeline::g5p): the programs of its
 * draws, uploaded once, and what each draw's words derive from. The PDS
 * programs are pdsc's, the USC programs the G5P backend's.
 */
/* Line and point polygon modes (plan row R8, hardware-proven: polygon-mode-1
 * 13/13 on 2026-11-05) are on, with fillModeNonSolid. */
static inline bool
pvr_g5p_polygon_mode_enabled(void)
{
   return true;
}

struct pvr_g5p_pipeline {
   struct pvr_suballoc_bo *vs_usc, *fs_usc;
   uint32_t vs_usc_size, fs_usc_size;
   /* PDS: the vertex fetch code (VDM_STATE3), the fragment launch (data
    * {DOUTU}, DOUTU.end at +0x20: the PPP shader base), the coefficient
    * program (data, then its code; none without varyings) */
   struct pvr_pds_upload fetch, fs_launch, varying;
   /* the vertex fetch code that adds the base instance to t1 first (Apple's
    * g3b-basevertex), for draws with a first instance: only when the
    * program reads the instance index or a fetch is per instance */
   struct pvr_pds_upload fetch_base;
   struct pvr_pds_upload fetch_indirect;
   /* static PPP blocks: the varying format (4 words) and the fragment
    * pointers and sizes (6 words) */
   struct pvr_suballoc_bo *static_vary, *static_frag;
   uint32_t static_vary_words[4], static_frag_words[6];
   /* flat varyings from the provoking vertex 1 and 2 (pvr_arch_g5p_gfx.c, PVR_G5P_FLATSHADE_CONTROL()): the
    * coefficient program with FLAT_VERTEX1/2 and the fragment pointers naming it; [0] is varying/static_frag */
   struct pvr_pds_upload varying_pv[2];
   struct pvr_suballoc_bo *static_frag_pv[2];
   uint32_t static_frag_pv_words[2][6];
   /* the vertex program: DOUTU temps, output dwords, unified-store size,
    * system values the fetch writes (bit 0 vertex index, 1 instance index)
    * and their registers */
   unsigned vs_temps, vs_outputs, vs_unified, vs_written_temps;
   uint8_t vs_id_mask, vs_id_reg[2];
   unsigned fs_temps;
   unsigned fetch_count;
   struct pvr_g5p_fetch fetch_list[PVR_G5P_MAX_FETCH];
   /* the fragment program discards (punch-through, no triangle merging);
    * it reads a flat varying */
   bool fs_discard, fs_flat;
   /* it reads gl_FragCoord.z (TA_OUTPUT_SEL tsp_unclamped_z_pres) */
   bool fs_position_z;
   unsigned fs_discard_tokens;
   bool fs_discard_select;
   /* Full linked variant: its uploads/varyings may differ after retaining a kill.
    * Original colour-only programs remain byte-identical. */
   struct pvr_g5p_pipeline *punch;
   bool punch_variant;
   const char *punch_why; /* no punch variant: why (static string; g5p_pipeline_build_punch()) */
   bool fs_mask_upass; /* Apple's masked form: OPAQUE / FAST_PUNCH_THROUGH, upass 7 (pco_g5p_fs_key::mask_upass) */
   /* the program writes memory (pco_g5p_program::side_effects): a fragment
    * program's draws bound the shaded pixels with the ISP scissor; a vertex
    * program's draws run even when no pixel is left (pvr_arch_g5p_gfx.c) */
   bool fs_side_effects, vs_side_effects;
   bool fs_depth_feedback;
   bool bresenham_line_probe;
   /* a point pipeline: the vertex program writes the point size after the
    * position (pco_g5p_vs_link::point_size) */
   bool vs_point_size;
   /* polygon mode of a triangle pipeline: the
    * ISP object type, as AGXMetalA9 encodeISPPrimitiveType picks it from
    * its triangle fill mode (desktop-gl-polygon-mode.md) */
   VkPolygonMode polygon_mode;
   unsigned vs_clip_count; /* user clip distances: TA user planes 0..n-1 (Apple's VertexProgramVariant) */
   /* the fragment program's tile read (pco_g5p_program::blend_mode: 0 none)
    * and colour write mask, for the ISP pass type (pvr_g5p_blend.h) */
   unsigned fs_blend_mode;
   uint8_t fs_write_mask;
   uint8_t fs_color_output; /* pco_g5p_fs_key::color_output */
   /* the fragment program's colour targets (pco_g5p_fs_key::color_targets:
    * 0 for one, else 2 or 4), checked against the pass per draw
    * (pvr_g5p_mrt.h) */
   unsigned color_targets;
   /* the vertex program's common-store uploads and their loader, NULL
    * without any (pvr_g5p_upload.h) */
   struct pvr_g5p_stage_uploads *vs_uploads;
   /* the fragment program's uploads (descriptor state, image sizes, blend
    * constants) and their loader, DOUTD per upload from the per-draw data
    * behind UNIFORMDATABASE (no uploads: the device HALT) */
   unsigned fs_num_uploads, fs_common_dwords;
   struct pvr_g5p_upload fs_uploads[PVR_G5P_MAX_FS_UPLOADS];
   unsigned fs_num_dmas;
   struct { unsigned common, dwords; int upload; } fs_dma[32];
   struct pvr_pds_upload fs_loader;
   /* rasterization samples, 1 or 4: the fragment launch's sample rate and the draws' ISP user pass */
   uint32_t samples;
   /* transform feedback (pvr_g5p_xfb.h): the same pipeline with the vertex
    * program's capturing variant, used by draws while capturing (NULL: the
    * vertex shader captures nothing); in that variant, xfb_variant is set and
    * xfb_layout is what it stores */
   struct pvr_g5p_pipeline *xfb;
   bool xfb_variant;
   struct g5p_xfb_layout xfb_layout;
   /* The one-layer variant (pvr_g5p_nir.c one_layer_as_2d()): the same pipeline with its array samples drawn
    * as 2D samples of a one-layer view, a full linked variant with its own punch child. Draws use it when an
    * array sample's view has no array state (a one-layer view of a linear image). array_tex: the
    * (set, binding, element) of every array-sampled image (PCO_G5P_UPLOAD_IMAGE_ARRAY), vertex and
    * fragment, that the draw classifies; NULL one_layer: none, or its compile was refused (one_layer_why). */
   struct pvr_g5p_pipeline *one_layer;
   bool one_layer_variant;
   const char *one_layer_why;
   unsigned num_array_tex;
   struct { uint8_t set, binding; uint16_t element; } array_tex[16];
   /* The LOD-bias variant (pvr_g5p_nir.c lod_bias_lower()): the samplers whose LOD the programs use
    * (pco_g5p_program::lod_samplers, [0] fragment, [1] vertex); a draw with a non-zero mipLodBias on one the
    * program does not bias selects the variant, built at that first draw from the retained stages
    * (lod_bias_src, owned by the pipeline node, NULL for a node without one) and kept. The variant has its
    * own punch child. lod_bias_variant: this node is one. */
   unsigned num_lod_samplers[2];
   bool lod_samplers_overflow[2];
   struct pvr_g5p_lod_sampler { uint8_t set, binding; uint16_t element; bool biased; }
      lod_samplers[2][PVR_G5P_MAX_LOD_SAMPLERS];
   struct pvr_g5p_lod_bias_src *lod_bias_src;
   bool lod_bias_src_owner; /* the top-level node frees it; its xfb and one-layer nodes borrow it */
   bool lod_bias_variant;
   simple_mtx_t lod_bias_lock; /* the draw-time build of lod_bias */
   struct pvr_g5p_pipeline *lod_bias;
   const char *lod_bias_why; /* no variant: why (no retained stages, or its compile was refused) */
};

struct pvr_buffer;
struct pvr_csb;

/* A draw (CmdDraw, CmdDrawIndexed): `first` is the first vertex, or the
 * first index of an indexed draw, whose indices are offset by vertex_offset */
struct pvr_g5p_draw {
   uint32_t count, instances, first, first_instance;
   bool indexed;
   int32_t vertex_offset;
   /* Native VDM argument address; zero selects the ordinary direct packet. */
   uint64_t indirect_addr;
};

/* SPIR-V of one stage -> the G5P backend's program (pvr_g5p_nir.c), for a
 * pipeline of `samples` rasterization samples. The vertex stage takes its
 * vertex input layout (pvr_g5p_vertex.h; NULL for the fragment stage),
 * which also gives the backend its attribute components. false with
 * out->refusal set. */
struct pvr_g5p_vertex_layout;
bool pvr_g5p_compile_stage(const VkPipelineShaderStageCreateInfo *stage_info, bool half_output, uint32_t samples,
                           struct pvr_g5p_vertex_layout *vertex, const struct pco_g5p_fs_key *key,
                           const struct pco_g5p_vs_link *link, struct pco_g5p_program *out);
/* The background program of a loaded colour attachment (pvr_g5p_nir.c):
 * texture() of the attachment, bound as set 0 binding 0, at the fragment's
 * pixel centre. false with out->refusal set. */
bool pvr_g5p_compile_load(struct pco_g5p_program *out);
bool pvr_g5p_compile_load_packed_sint(struct pco_g5p_program *out, unsigned bits);
bool pvr_g5p_compile_load_scalar8(struct pco_g5p_program *out, bool is_signed);
bool pvr_g5p_compile_load_rgb10a2ui(struct pco_g5p_program *out);
bool pvr_g5p_compile_load_rgba8ui(struct pco_g5p_program *out);
bool pvr_g5p_compile_load_rgba16ui(struct pco_g5p_program *out);
bool pvr_g5p_compile_load_raw(struct pco_g5p_program *out, bool is_signed);
/* the 4x LOAD background (Apple's loader at sample rate, pvr_g5p_nir.c) */
#define PVR_G5P_HAVE_LOAD_MS 1
bool pvr_g5p_compile_load_ms(struct pco_g5p_program *out);
/* The compact LOAD background of 5..8 UNORM8 targets: texelFetch of every
 * target (set 0, binding t), packed as the compact output. */
bool pvr_g5p_compile_load_mrt(struct pco_g5p_program *out, unsigned targets, bool bgra);
/* The clear quad's stages, built with nir_builder (pvr_g5p_nir.c): the
 * vertex stage passes its vec4 position at location 0 through, the
 * fragment stage writes the push constant's colour (bytes 0..15) to colour
 * target 0. A pipeline takes them as internal NIR modules
 * (vk_shader_module_handle_from_nir()); pvr_g5p_clear_nir_free() frees
 * one. */
struct nir_shader;
struct nir_shader *pvr_g5p_clear_nir(bool vertex);
struct nir_shader *pvr_g5p_clear_nir_raw(bool vertex, bool is_signed);

/* Byte-equivalent physical unsigned32 stores, gated by FORMATS=probe.
 * RG16UI/RGBA8UI are one payload word, RGBA16UI two. Width2 padding
 * avoids introducing the one-word clear/fragment ABI at the same time. */
static inline unsigned pvr_g5p_packed_uint_bits(VkFormat format)
{
   return format == VK_FORMAT_A2B10G10R10_UINT_PACK32 ? 10 :
          (format == VK_FORMAT_R8_UINT || format == VK_FORMAT_R8_SINT ||
           format == VK_FORMAT_R8G8B8A8_UINT || format == VK_FORMAT_R8G8B8A8_SINT ||
           format == VK_FORMAT_R8G8_UINT || format == VK_FORMAT_R8G8_SINT) ? 8 :
          (format == VK_FORMAT_R16_UINT || format == VK_FORMAT_R16_SINT ||
           format == VK_FORMAT_R16G16_UINT || format == VK_FORMAT_R16G16B16A16_UINT ||
           format == VK_FORMAT_R16G16_SINT || format == VK_FORMAT_R16G16B16A16_SINT) ? 16 : 0;
}

static inline bool pvr_g5p_packed_is_signed(VkFormat format)
{
   return format == VK_FORMAT_R8_SINT || format == VK_FORMAT_R8G8B8A8_SINT || format == VK_FORMAT_R8G8_SINT ||
          format == VK_FORMAT_R16_SINT || format == VK_FORMAT_R16G16_SINT ||
          format == VK_FORMAT_R16G16B16A16_SINT;
}

/* The 32-bit integer colour targets the raw32 output renders (pco_g5p's PCO_G5P_COLOR_UINT32/SINT32: four raw
 * output words, no f16 conversion): 1 unsigned, 2 signed, 0 any other format. The PBE stores the target's own
 * channels (one, two or four 32-bit words of a pixel) from the first output words. */
extern bool g5p_usc_g4p; /* g5p_usc.h */
static inline unsigned
pvr_g5p_raw32_kind(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32B32A32_UINT:
      return 1;
   /* 32-bit float targets: the same raw words, stored as the UINT format's bits (pvr_g5p_format_pbe()) */
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      return g5p_usc_g4p ? 0 : 1; /* the A8 renders R32F as a float pass */
   case VK_FORMAT_R32_SINT:
   case VK_FORMAT_R32G32_SINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      return 2;
   default:
      return 0;
   }
}
void pvr_g5p_clear_nir_free(struct nir_shader *nir);
/* A vertex stage whose SPIR-V declares ExecutionMode Xfb */
bool pvr_g5p_stage_has_xfb(const VkPipelineShaderStageCreateInfo *stage_info);
/* The vertex shader's transform feedback variant (pvr_g5p_nir.c): true with
 * layout->buffers == 0 when it captures nothing (no variant); false with
 * out->refusal set. */
bool pvr_g5p_compile_vs_xfb(const VkPipelineShaderStageCreateInfo *stage_info, struct pvr_g5p_vertex_layout *vertex,
                            const struct pco_g5p_vs_link *link, struct g5p_xfb_layout *layout,
                            struct pco_g5p_program *out);

#ifdef PVR_PER_ARCH

VkResult PVR_PER_ARCH(g5p_graphics_pipeline_compile)(struct pvr_device *device,
                                                     const VkGraphicsPipelineCreateInfo *create_info,
                                                     struct pvr_graphics_pipeline *pipeline,
                                                     const struct vk_graphics_pipeline_state *vk_state);
void PVR_PER_ARCH(g5p_graphics_pipeline_destroy)(struct pvr_device *device,
                                                 struct pvr_graphics_pipeline *pipeline);
VkResult PVR_PER_ARCH(g5p_cmd_draw)(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g5p_draw *draw);
VkResult PVR_PER_ARCH(g5p_cmd_draw_indirect)(struct pvr_cmd_buffer *cmd_buffer, struct pvr_buffer *buffer,
                                             VkDeviceSize offset, uint32_t count, uint32_t stride, bool indexed);
VkResult PVR_PER_ARCH(g5p_vertex_indirect)(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g5p_draw *draw,
                                           uint32_t topology, uint32_t split, struct pvr_csb *csb);
VkResult PVR_PER_ARCH(g5p_cmd_draw_indexed)(struct pvr_cmd_buffer *cmd_buffer, uint32_t index_count,
                                            uint32_t instances, uint32_t first_index, int32_t vertex_offset,
                                            uint32_t first_instance);

#   define pvr_arch_g5p_graphics_pipeline_compile PVR_PER_ARCH(g5p_graphics_pipeline_compile)
#   define pvr_arch_g5p_graphics_pipeline_destroy PVR_PER_ARCH(g5p_graphics_pipeline_destroy)
#   define pvr_arch_g5p_cmd_draw PVR_PER_ARCH(g5p_cmd_draw)
#   define pvr_arch_g5p_cmd_draw_indirect PVR_PER_ARCH(g5p_cmd_draw_indirect)
#   define pvr_arch_g5p_vertex_indirect PVR_PER_ARCH(g5p_vertex_indirect)
#   define pvr_arch_g5p_cmd_draw_indexed PVR_PER_ARCH(g5p_cmd_draw_indexed)

VkResult PVR_PER_ARCH(g5p_device_init)(struct pvr_device *device);
VkResult PVR_PER_ARCH(g5p_meta_init)(struct pvr_device *device);
void PVR_PER_ARCH(g5p_meta_finish)(struct pvr_device *device);
bool PVR_PER_ARCH(g5p_meta_blit)(struct pvr_cmd_buffer *cmd_buffer, const VkBlitImageInfo2 *info);
bool PVR_PER_ARCH(g5p_meta_clear_color)(struct pvr_cmd_buffer *cmd_buffer, struct pvr_image *image,
                                        VkImageLayout layout, const VkClearColorValue *color, uint32_t range_count,
                                        const VkImageSubresourceRange *ranges);
void PVR_PER_ARCH(g5p_device_finish)(struct pvr_device *device);
VkResult PVR_PER_ARCH(g5p_job_init)(struct pvr_cmd_buffer *cmd_buffer,
                                    struct pvr_sub_cmd_gfx *sub_cmd,
                                    const struct pvr_renderpass_hwsetup_render *hw_render,
                                    struct pvr_render_job *job);
struct pvr_pds_upload;
struct pvr_suballoc_bo;
void PVR_PER_ARCH(g5p_a7_dump)(const char *what, const void *code, unsigned size, unsigned temps);
#   define pvr_g5p_a7_dump PVR_PER_ARCH(g5p_a7_dump)
VkResult PVR_PER_ARCH(g5p_a7_kick)(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_suballoc_bo *usc,
                                   unsigned temps, struct pvr_pds_upload *out);
uint32_t PVR_PER_ARCH(g5p_geom_stream)(const struct pvr_device *device,
                                       const struct pvr_render_job *job, uint8_t *buf,
                                       uint32_t size);
uint32_t PVR_PER_ARCH(g5p_frag_stream)(const struct pvr_device *device,
                                       const struct pvr_render_job *job, uint8_t *buf,
                                       uint32_t size);
uint32_t PVR_PER_ARCH(g5p_compute_stream)(const struct pvr_device *device, uint64_t cdm_va,
                                          uint32_t cdm_end, uint64_t state_va, uint8_t *buf,
                                          uint32_t size);

#   define pvr_arch_g5p_device_init PVR_PER_ARCH(g5p_device_init)
#   define pvr_arch_g5p_meta_blit PVR_PER_ARCH(g5p_meta_blit)
#   define pvr_arch_g5p_meta_clear_color PVR_PER_ARCH(g5p_meta_clear_color)
#   define pvr_arch_g5p_device_finish PVR_PER_ARCH(g5p_device_finish)
#   define pvr_arch_g5p_job_init PVR_PER_ARCH(g5p_job_init)
#   define pvr_arch_g5p_geom_stream PVR_PER_ARCH(g5p_geom_stream)
#   define pvr_arch_g5p_frag_stream PVR_PER_ARCH(g5p_frag_stream)
#   define pvr_arch_g5p_compute_stream PVR_PER_ARCH(g5p_compute_stream)

#endif /* PVR_PER_ARCH */

/* VDM_STATE0 flatshade_control (Rogue's field, bits 1-2): the vertex of a strip's or fan's triangle whose flat
 * varyings the triangle takes. 2 for the last provoking vertex, 1 for fans, 0 otherwise (G9P's 5a7204430d1 ("pvr/g9p: the flat colour's vertex in VDM_STATE0"): without it odd strip triangles took another vertex's colour, dEQP
 * rasterization.flatshading.triangle_strip). @dyn: a vk_dynamic_graphics_state. */
#define PVR_G5P_FLATSHADE_CONTROL(dyn)                                                                          \
   ((dyn)->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT       ? 2u                          \
    : (dyn)->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ? 1u                                  \
                                                                         : 0u)

#endif /* PVR_G5P_H */
