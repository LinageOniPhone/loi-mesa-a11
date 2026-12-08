/* SPDX-License-Identifier: MIT */
/*
 * Graphics on Apple's G9P (the A10): pipelines compiled by the G9P backend,
 * draws as Rogue VDM/PPP words with G9P PDS programs, the end-of-tile and
 * background programs of a render, and the Apple register block of the
 * render job streams. Each piece follows a layout tested on hardware without
 * Mesa (the A10 notes, see g9p/README.md: tools/pvr-tri.c, RENDER.md "A
 * triangle from scratch", "Varyings and textures with our encodings").
 *
 * What this does not do yet: the rest of the
 * pipeline, MSAA, multiple colour attachments, more than one texture per
 * fragment shader, non-32-bit vertex formats, indirect draws.
 */

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "vk_blend.h"
#include "vk_format.h"
#include "vk_pipeline.h"

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_utils.h"

#include "util/u_atomic.h"
#include "util/format/u_format.h"
#include "util/ralloc.h"
#include "util/blob.h"
#include "util/os_time.h"
#include "util/hash_table.h"
#include "nir_serialize.h"

#include "g9p_cdm.h"
#include "g9p_compile.h"
#include "g9p_formats.h"
#include "util/half_float.h"
#include "util/u_call_once.h"
#include "g9p_isa.h"

#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_cmd_buffer.h"
#include "pvr_csb.h"
#include "pvr_descriptor_set.h"
#include "pvr_sampler.h"
#include "pvr_device.h"
#include "pvr_g9p.h"
#include "pvr_hw_pass.h"
#include "pvr_image.h"
#include "pvr_job_render.h"
#include "pvr_pass.h"
#include "pvr_g9p_cache.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"
#include "pvr_descriptor_set.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline_layout.h"
#include "vk_ycbcr_conversion.h"

static_assert(ARRAY_SIZE(((struct pvr_g9p_graphics_state *)0)->buffers) == G9P_MAX_BUFFERS &&
                 ARRAY_SIZE(((struct pvr_g9p_graphics_state *)0)->fs_buffers) == G9P_MAX_BUFFERS,
              "pvr_pipeline.h sizes the shaders' buffer slots by G9P_MAX_BUFFERS");

/* A pipeline the G9P backend cannot build yet: said on stderr too */
#define g9p_error(device, ...)                                                \
   (fprintf(stderr, "g9p: " __VA_ARGS__), fprintf(stderr, "\n"),              \
    vk_errorf(device, VK_ERROR_UNKNOWN, __VA_ARGS__))

/* DOUT type 4: iterator issue (DOUTI) */
#define G9P_DOUTI 4u

/* G9P_DUMP=1: print what is built (programs, stream words, job streams) */
static bool
dumping(void)
{
   static int on = -1;

   if (on < 0)
      on = getenv("G9P_DUMP") != NULL;
   return on;
}

/*
 * Debug variables the draw path reads: looked up once per process, not per
 * draw (getenv() walks the whole environment; a few per draw were a sixth of
 * the aquarium's 5000-draw recording)
 */
struct g9p_draw_env {
   bool has_vs_maxinst;    /* G9P_VS_MAXINST */
   unsigned vs_maxinst;
   bool vs_reglog;         /* G9P_VS_REGLOG */
   bool has_vs_dma_units;  /* G9P_VS_DMA_UNITS */
   int vs_dma_units;
   unsigned vs_dma_chunk;  /* G9P_VS_DMA_CHUNK, 64 without it */
   bool vsu_log;           /* G9P_VSU_LOG */
   bool dump_full;         /* G9P_DUMP_FULL */
   bool waitlog;           /* G9P_WAITLOG */
   bool realign_wait;      /* G9P_REALIGN_WAIT */
};

static struct g9p_draw_env g9p_env_values;

static void
g9p_draw_env_init(void)
{
   struct g9p_draw_env *e = &g9p_env_values;

   e->has_vs_maxinst = getenv("G9P_VS_MAXINST") != NULL;
   e->vs_maxinst = e->has_vs_maxinst ? (unsigned)atoi(getenv("G9P_VS_MAXINST")) : 0;
   e->vs_reglog = getenv("G9P_VS_REGLOG") != NULL;
   e->has_vs_dma_units = getenv("G9P_VS_DMA_UNITS") != NULL;
   e->vs_dma_units = e->has_vs_dma_units ? atoi(getenv("G9P_VS_DMA_UNITS")) : 0;
   e->vs_dma_chunk = getenv("G9P_VS_DMA_CHUNK") ? atoi(getenv("G9P_VS_DMA_CHUNK")) : 64;
   e->vsu_log = getenv("G9P_VSU_LOG") != NULL;
   e->dump_full = getenv("G9P_DUMP_FULL") != NULL;
   e->waitlog = getenv("G9P_WAITLOG") != NULL;
   e->realign_wait = getenv("G9P_REALIGN_WAIT") != NULL;
}

static const struct g9p_draw_env *
g9p_env(void)
{
   static util_once_flag once = UTIL_ONCE_FLAG_INIT;

   util_call_once(&once, g9p_draw_env_init);
   return &g9p_env_values;
}

static void
dump32(const char *what, uint64_t addr, const uint32_t *w, unsigned n)
{
   if (!dumping())
      return;
   fprintf(stderr, "g9p: %s @%#" PRIx64 ":", what, addr);
   for (unsigned i = 0; i < n; i++)
      fprintf(stderr, " %08x", w[i]);
   fprintf(stderr, "\n");
}

static void
dump16(const char *what, uint64_t addr, const uint16_t *w, unsigned n)
{
   if (!dumping())
      return;
   fprintf(stderr, "g9p: %s @%#" PRIx64 ":", what, addr);
   for (unsigned i = 0; i < n; i++)
      fprintf(stderr, " %04x", w[i]);
   fprintf(stderr, "\n");
}

static void
dump_pds(const char *what, const struct pvr_pds_upload *up)
{
   const uint32_t *map;

   if (!dumping() || !up->pvr_bo)
      return;
   map = pvr_bo_suballoc_get_map_addr(up->pvr_bo);
   fprintf(stderr, "g9p: %s: data @%#x (%u dw), code @%#x (%u dw):", what, up->data_offset,
           up->data_size, up->code_offset, up->code_size);
   for (unsigned i = 0; i < up->data_size + up->code_size + 8 && i < 64; i++)
      fprintf(stderr, " %08x", map[i]);
   fprintf(stderr, "\n");
}

static uint32_t
usc_offset(const struct pvr_device *device, const struct pvr_suballoc_bo *bo)
{
   return bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr;
}

/* Kick data word 1: the USC temp count, units of 4 registers (ISA.md) */
static uint32_t
usc_temps(unsigned regs)
{
   return DIV_ROUND_UP(MAX2(regs, 8), 4) << 3;
}

/*
 * Vulkan's standard sample positions, x | y << 4 per sample in 1/16 pixel (4x: iOS
 * msaa4, PR #6), the same words the kernel gives the TA (its multisample control)
 */
static uint64_t
g9p_positions(unsigned samples)
{
   switch (samples) {
   case 2:
      return 0x44ccull;
   case 4:
      return 0xeaa26e26ull;
   case 8:
      return 0x1ffb71d3359db759ull;
   default:
      return 0x88ull;
   }
}

/* DOUTD control word: last, common store, destination dword, dwords */
static uint32_t
doutd_ctrl(unsigned dest, unsigned dwords, bool last)
{
   return (last ? BITFIELD_BIT(31) : 0) | BITFIELD_BIT(28) | dest << 13 | dwords;
}

static VkResult
upload_usc(struct pvr_device *device, struct g9p_code *c,
           struct pvr_suballoc_bo **bo_out)
{
   return pvr_gpu_upload_usc(device, c->w, 2 * c->n, 64, bo_out);
}

/*
 * A kick bundle: data {USC offset, temps} at the start, DOUTU + HALT at
 * +0x20 (what PPP's shader base and PDS_BGRND0 point at)
 */
static VkResult
upload_kick(struct pvr_device *device, const struct pvr_suballoc_bo *usc,
            unsigned regs, uint32_t flags, struct pvr_pds_upload *out)
{
   const uint32_t data[2] = { usc_offset(device, usc), usc_temps(regs) };
   const uint32_t code[2] = {
      g9p_pds_dout(G9P_DOUTU, 0, G9P_PDS_DATA, 0, G9P_PDS_END | flags),
      g9p_pds_halt(),
   };

   return pvr_gpu_upload_pds(device, data, ARRAY_SIZE(data), 16, code,
                             ARRAY_SIZE(code), 32, 64, out);
}

/*
 * Clear colours: the f32 clear program does the two-word f16 formats. For the
 * others the CPU packs the words of enum g9p_output, into dwords 0-3.
 */
static bool
g9p_clear_is_raw(VkFormat format)
{
   return g9p_format_output(format) != G9P_OUTPUT_HALF2 || vk_format_is_int(format);
}

static void
g9p_pack_clear(VkFormat format, const float colour[4], uint32_t *words)
{
   const enum g9p_output output = g9p_format_output(format);
   uint32_t c[4];

   memcpy(c, colour, sizeof(c));
   if (output == G9P_OUTPUT_HALF2 || output == G9P_OUTPUT_HALF1) {
      for (unsigned w = 0; w < 2; w++) {
         const uint32_t lo = vk_format_is_int(format) ? c[2 * w] & 0xffff
                                                      : _mesa_float_to_half(colour[2 * w]);
         const uint32_t hi = vk_format_is_int(format) ? c[2 * w + 1] & 0xffff
                                                      : _mesa_float_to_half(colour[2 * w + 1]);

         words[w] = lo | hi << 16;
      }
   } else {
      memcpy(words, c, sizeof(c));
   }
}

/*
 * A fragment-side kick at several samples: DOUTU's sample rate 2, data word 1 bits 1-2
 * (src0[34:33]; iOS 0x10 -> 0x14, PR #6), for the same program. Only the kick differs.
 */
static VkResult
g9p_kick_ms(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_pds_upload *kick, struct pvr_pds_upload *out)
{
   const uint32_t *old = pvr_bo_suballoc_get_map_addr(kick->pvr_bo);
   const uint32_t data[2] = { old[0], old[1] | 2 << 1 };
   const uint32_t code[2] = {
      g9p_pds_dout(G9P_DOUTU, 0, G9P_PDS_DATA, 0, G9P_PDS_END),
      g9p_pds_halt(),
   };

   return pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, code, ARRAY_SIZE(code), 32, 64, out);
}

/* dst = a << n or a >> n (logical) in fragment code: the amount in register @tmp */
static void
g9p_shift_by(struct g9p_code *c, unsigned dst, unsigned a, unsigned n, bool right, unsigned tmp)
{
   g9p_mov_imm(c, tmp, n);
   g9p_shift(c, dst, a, tmp, right);
}

/*
 * A load at several samples, in its task per sample (g9p_kick_ms()): the pixel in
 * r0-r1 and the sample's index in r2, for g9p_ms_sample(). 111c 0006 is the
 * sample's y (measured: the samples of a pixel differ, where 0002 is the
 * centre's), and 211c 6800 the pixel centre, both in 1/16 pixel. Each sample
 * of a pixel has a y of its own (g9p_positions()), which gives the index: 4x
 * (y >> 2) & 3, 2x (y 12 and 4) ((y >> 3) & 1) ^ 1, and 8x (y 5, 11, 9, 3, 13,
 * 7, 15 and 1) a table of nibbles by y >> 1. Uses r6 and r8.
 */
static void
g9p_ms_load_coords(struct g9p_code *c, unsigned samples)
{
   G9P_EMIT(c, 0x111c, 0x6900 | 2 * 6, 0x0006);
   g9p_wait(c);
   G9P_EMIT(c, 0x211c, 0x6800);
   g9p_wait(c);
   g9p_shift_by(c, 0, 0, 4, true, 8);
   g9p_shift_by(c, 1, 1, 4, true, 8);
   switch (samples) {
   case 2:
      g9p_shift_by(c, 2, 6, 3, true, 8);
      g9p_mov_imm(c, 8, 1);
      g9p_alu2(c, G9P_AND, 2, 2, 8, false);
      g9p_alu2(c, G9P_XOR, 2, 2, 8, false);
      break;
   case 8:
      g9p_shift_by(c, 2, 6, 1, true, 8);
      g9p_mov_imm(c, 8, 7);
      g9p_alu2(c, G9P_AND, 2, 2, 8, false);
      g9p_shift_by(c, 2, 2, 2, false, 8);
      g9p_mov_imm(c, 8, 0x64125037);
      g9p_shift(c, 2, 8, 2, true);
      g9p_mov_imm(c, 8, 7);
      g9p_alu2(c, G9P_AND, 2, 2, 8, false);
      break;
   default:
      g9p_shift_by(c, 2, 6, 2, true, 8);
      g9p_mov_imm(c, 8, 3);
      g9p_alu2(c, G9P_AND, 2, 2, 8, false);
      break;
   }
}

/*
 * A sample of a multisampled texture into @dst: dimension 4 (W0 bits 9-11),
 * integer coordinates (W1 bit 6) in r0-r1 and the sample index in r2, as the
 * GLES driver read them, with the state at common-store dword @state and the
 * sampler at @sampler. Its state is g9p_pack_image_view()'s. Read as a 2D texture
 * of twice the size instead, one sample of each task of 32 lanes in a block of
 * 8 x 4 pixels came from another (measured over whole renders).
 */
static void
g9p_ms_sample(struct g9p_code *c, bool half, unsigned dst, unsigned state, unsigned sampler)
{
   G9P_EMIT(c, half ? 0xf918 : 0xf91a, g9p_sample_w1(dst, state) | 0x40, 0x8100 | sampler, 0x0700,
            0x0200);
}

/* --- Device programs ------------------------------------------------------ */

VkResult
PVR_PER_ARCH(g9p_gfx_device_init)(struct pvr_device *device)
{
   struct pvr_g9p_gfx_programs *p = &device->g9p.gfx;
   struct g9p_code *c = calloc(1, sizeof(*c));
   const uint32_t halt = g9p_pds_halt();
   const uint32_t dma[2] = {
      g9p_pds_dout(G9P_DOUTD, 0, G9P_PDS_DATA, 2, G9P_PDS_END),
      g9p_pds_halt(),
   };
   const uint32_t eot[3] = {
      g9p_pds_dout(G9P_DOUTD, 0, G9P_PDS_DATA, 2, 0), /* image state */
      g9p_pds_dout(G9P_DOUTU, 2, G9P_PDS_DATA, 0, G9P_PDS_END),
      g9p_pds_halt(),
   };
   const uint32_t stream_out_data[4] = { 0 };
   uint8_t zeros[0x400] = { 0 };
   VkResult result;

   if (!c)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   simple_mtx_init(&p->cached_lock, mtx_plain);

   /* Clear: half h of the output = f16 of the f32 uniform h */
   c->fragment = true;
   for (unsigned h = 0; h < 4; h++)
      G9P_EMIT(c, 0x018a, 0x0100 | h, 0x0101, 0x01a0, 0x0101 | 4 * h, 0x4140, 0x0104,
               0x00b0);
   g9p_end_fragment(c, 2);
   result = upload_usc(device, c, &p->clear_usc);
   if (result != VK_SUCCESS)
      goto out;

   /*
    * End of tile: r0 = 0, the PBE emit with the image state in the common store.
    * Bit 12 of the emit: a target of 32-bit channels (Apple's 151c for RG32F and
    * RGBA32F, 051c for RGBA16F and RGBA8, iOS capture).
    */
   for (unsigned raw = 0; raw < 2; raw++) {
      /* A store of every sample: the emit's sample field 2 (iOS msaa4-store, PR #6) */
      for (unsigned ms = 0; ms < 2; ms++) {
         c->n = 0;
         g9p_mov_imm(c, 0, 0);
         G9P_EMIT(c, (raw ? 0x151c : 0x051c) ^ (ms ? 0x0c00 : 0), 0x5100, 0x0800);
         g9p_end(c);
         result = upload_usc(device, c, ms ? &p->eot_ms_usc[raw] : &p->eot_usc[raw]);
         if (result != VK_SUCCESS)
            goto out;
      }
   }

   /*
    * Clears the CPU packs: common-store dword k to r[k], Apple's move for a
    * uniform into a 32-bit target. Depth/stencil clear draws: the tile's own
    * colour back, the same as a colour mask of 0.
    */
   for (unsigned o = 0; o < G9P_OUTPUT_COUNT; o++) {
      const unsigned words = g9p_output_words(o);

      c->n = 0;
      c->fragment = true;
      for (unsigned k = 0; k < words; k++)
         G9P_EMIT(c, 0x0198, 0x0100 | 2 * k, 0x0181 | k << 2, 0x4100, 0x0154, 0x0038);
      g9p_end_fragment(c, words);
      result = upload_usc(device, c, &p->clear_raw_usc[o]);
      if (result != VK_SUCCESS)
         goto out;
      c->n = 0;
      g9p_tile_read(c, 0, words);
      g9p_wait(c);
      g9p_end_fragment(c, words);
      result = upload_usc(device, c, &p->keep_usc[o]);
      if (result != VK_SUCCESS)
         goto out;
   }

   /*
    * End of tile with several targets (PR #6's g5p_mrt_programs.h, Apple's own passes):
    * each target's output-half offset from its block in the common store, then one PBE
    * emit per target, a branch to the next 64-byte boundary and the end
    */
   for (unsigned n = 2; n <= G9P_MAX_HW_TARGETS; n++) {
      for (unsigned raw_ms = 0; raw_ms < 2 * BITFIELD_BIT(n); raw_ms++) {
         const unsigned raw = raw_ms & BITFIELD_MASK(n);
         const bool ms = raw_ms >> n;

         c->n = 0;
         c->fragment = false;
         for (unsigned k = 0; k < n; k++)
            G9P_EMIT(c, 0x0188, 0x0100 | 2 * (n - 1 - k), 0x0100 | (0x99 + 0x20 * k), 0x4100, 0x0128,
                     0x0039);
         for (unsigned k = 0; k < n; k++) {
            const bool last = k + 1 == n;

            G9P_EMIT(c, (raw & BITFIELD_BIT(k) ? 0x151c : 0x051c) ^ (ms ? 0x0c00 : 0),
                     (last ? 0x5100 : 0x7100) | 2 * (n - 1 - k), 0x0800 | 2 * k);
            if (!last)
               G9P_EMIT(c, 0x044c);
         }
         const unsigned end = ALIGN_POT(2 * c->n + 6, 64);

         G9P_EMIT(c, 0x0100, 0x0100 | (end - 2 * c->n), 0x0000);
         while (2 * c->n < end)
            G9P_EMIT(c, 0xc000);
         G9P_EMIT(c, 0x8000);
         while (c->n % 32)
            G9P_EMIT(c, 0x0000);
         result = upload_usc(device, c, ms ? &p->eot_mrt_ms_usc[n][raw] : &p->eot_mrt_usc[n][raw]);
         if (result != VK_SUCCESS)
            goto out;
      }
   }

   /* Register 0x470's program: a jump to `015e a000` (as captured) */
   c->n = 0;
   {
      unsigned jump = 0, end = 64;

      G9P_EMIT(c, 0x0100, 0x0100 | (end - jump), 0x0000);
      while (2 * c->n < end)
         G9P_EMIT(c, 0xc000);
      G9P_EMIT(c, 0x015e, 0xa000);
      while (c->n % 32)
         G9P_EMIT(c, 0x0000);
   }
   result = upload_usc(device, c, &p->vdm_end_usc);
   if (result != VK_SUCCESS)
      goto out;

   /*
    * Load op (iPadOS's `load` capture): the pixel position (211c 6800, x
    * and y as u16 halves in 1/16 pixels, the sample centre), u2f each,
    * times 1/(16 width) and 1/(16 height) (common-store dwords 12-13) into
    * r0-r1, the texture sample with the state at dword 0 and the sampler at
    * 8 into the colour halves, output
    */
   for (unsigned o = 0; o < G9P_OUTPUT_COUNT; o++) {
      const bool half = o == G9P_OUTPUT_HALF2 || o == G9P_OUTPUT_HALF1;

      c->n = 0;
      c->fragment = true;
      G9P_EMIT(c, 0x211c, 0x6800);
      g9p_wait(c);
      g9p_convert(c, 2, 0, G9P_U2F);
      g9p_convert(c, 3, 1, G9P_U2F);
      G9P_EMIT(c, 0x0199, g9p_dst(c, 0), 0x0181 | 12 << 2 | 2 << 10, 0x4100, G9P_FMUL);
      G9P_EMIT(c, 0x0199, g9p_dst(c, 1), 0x0181 | 13 << 2 | 3 << 10, 0x4100, G9P_FMUL);
      /* f518: into halves; f51a: 32-bit channels */
      G9P_EMIT(c, half ? 0xf518 : 0xf51a, 0x0100, 0x8108, 0x0700, 0x0200);
      g9p_wait(c);
      g9p_end_fragment(c, g9p_output_words(o));
      result = upload_usc(device, c, &p->load_usc[o]);
      if (result != VK_SUCCESS)
         goto out;

      /* at 2, 4 and 8 samples: each sample its own, the state in the multisample form */
      for (unsigned m = 0; m < 3; m++) {
         c->n = 0;
         g9p_ms_load_coords(c, 2u << m);
         g9p_ms_sample(c, half, 0, 0, 8);
         g9p_wait(c);
         g9p_end_fragment(c, g9p_output_words(o));
         result = upload_usc(device, c, &p->load_ms_usc[m][o]);
         if (result != VK_SUCCESS)
            goto out;
      }
   }

   /*
    * Clear rectangles' vertex shader (pvr-tri's): (x, y) at common-store
    * dwords 0-1's address + 8 x the vertex index, z 0, w 1
    */
   c->n = 0;
   c->fragment = false;
   g9p_addr(c, 2, 0, 0, 3, false);
   g9p_mem_at(c, false, G9P_SIZE_2X32, 4, 2);
   g9p_wait(c);
   g9p_mov_imm(c, 6, 0);
   g9p_mov_imm(c, 7, fui(1.0f));
   for (unsigned i = 0; i < 3; i++)
      g9p_vs_output(c, 4 + i, i);
   g9p_end_vertex(c, 7, 3);
   result = upload_usc(device, c, &p->clear_vs_usc);
   if (result != VK_SUCCESS)
      goto out;
   {
      const uint32_t data[4] = { usc_offset(device, p->clear_vs_usc), usc_temps(8),
                                 0x80000000u, 0 };
      const uint32_t code[3] = {
         g9p_pds_dout(G9P_DOUTW, 0, G9P_PDS_TEMPS, 2, 0),
         g9p_pds_dout(G9P_DOUTU, 0, G9P_PDS_DATA, 0, G9P_PDS_END | G9P_PDS_CC),
         g9p_pds_halt(),
      };

      result = pvr_gpu_upload_pds(device, data, ARRAY_SIZE(data), 16, code, ARRAY_SIZE(code),
                                  16, 64, &p->clear_vs_kick);
      if (result != VK_SUCCESS)
         goto out;
   }

   result = upload_kick(device, p->clear_usc, 8, 0, &p->clear_kick);
   for (unsigned o = 0; o < G9P_OUTPUT_COUNT && result == VK_SUCCESS; o++) {
      result = upload_kick(device, p->keep_usc[o], 8, 0, &p->keep_kick[o]);
      if (result == VK_SUCCESS)
         result = upload_kick(device, p->load_usc[o], 8, 0, &p->load_kick[o]);
      for (unsigned m = 0; m < 3 && result == VK_SUCCESS; m++)
         result = upload_kick(device, p->load_ms_usc[m][o], 9, 0, &p->load_ms_kick[m][o]);
      if (result == VK_SUCCESS)
         result = upload_kick(device, p->clear_raw_usc[o], 8, 0, &p->clear_raw_kick[o]);
   }
   if (result == VK_SUCCESS)
      result = upload_kick(device, p->vdm_end_usc, 8, 0, &p->vdm_end);
   if (result == VK_SUCCESS)
      result = pvr_gpu_upload_pds(device, NULL, 0, 0, &halt, 1, 16, 64, &p->halt);
   if (result == VK_SUCCESS)
      result = pvr_gpu_upload_pds(device, NULL, 0, 0, dma, ARRAY_SIZE(dma), 16, 64,
                                  &p->dma);
   if (result == VK_SUCCESS)
      result = pvr_gpu_upload_pds(device, NULL, 0, 0, eot, ARRAY_SIZE(eot), 16, 64,
                                  &p->eot);
   /* Stream-out program: 16 bytes of data, HALT right after */
   if (result == VK_SUCCESS)
      result = pvr_gpu_upload_pds(device, stream_out_data, ARRAY_SIZE(stream_out_data), 16,
                                  &halt, 1, 16, 64, &p->stream_out);
   /* Two VDM context state buffers */
   if (result == VK_SUCCESS)
      result = pvr_gpu_upload(device, device->heaps.general_heap, zeros, sizeof(zeros),
                              64, &p->ctx_state);
   if (result == VK_SUCCESS)
      result = pvr_gpu_upload(device, device->heaps.general_heap, zeros, 64, 64, &p->zeros);

out:
   free(c);
   return result;
}

void
PVR_PER_ARCH(g9p_gfx_device_finish)(struct pvr_device *device)
{
   struct pvr_g9p_gfx_programs *p = &device->g9p.gfx;

   pvr_bo_suballoc_free(p->zeros);
   pvr_bo_suballoc_free(p->ctx_state);
   if (p->stream_out.pvr_bo)
      pvr_bo_suballoc_free(p->stream_out.pvr_bo);
   if (p->eot.pvr_bo)
      pvr_bo_suballoc_free(p->eot.pvr_bo);
   if (p->dma.pvr_bo)
      pvr_bo_suballoc_free(p->dma.pvr_bo);
   if (p->halt.pvr_bo)
      pvr_bo_suballoc_free(p->halt.pvr_bo);
   if (p->vdm_end.pvr_bo)
      pvr_bo_suballoc_free(p->vdm_end.pvr_bo);
   if (p->clear_kick.pvr_bo)
      pvr_bo_suballoc_free(p->clear_kick.pvr_bo);
   pvr_bo_suballoc_free(p->vdm_end_usc);
   for (unsigned raw = 0; raw < 2; raw++) {
      pvr_bo_suballoc_free(p->eot_usc[raw]);
      pvr_bo_suballoc_free(p->eot_ms_usc[raw]);
   }
   pvr_bo_suballoc_free(p->clear_usc);
   pvr_bo_suballoc_free(p->clear_vs_usc);
   for (unsigned n = 2; n <= G9P_MAX_HW_TARGETS; n++) {
      for (unsigned raw = 0; raw < BITFIELD_BIT(n); raw++)
      {
         pvr_bo_suballoc_free(p->eot_mrt_usc[n][raw]);
         pvr_bo_suballoc_free(p->eot_mrt_ms_usc[n][raw]);
      }
   }
   for (unsigned i = 0; i < p->num_cached; i++) {
      pvr_bo_suballoc_free(p->cached[i].usc);
      pvr_bo_suballoc_free(p->cached[i].kick.pvr_bo);
   }
   simple_mtx_destroy(&p->cached_lock);
   for (unsigned o = 0; o < G9P_OUTPUT_COUNT; o++) {
      pvr_bo_suballoc_free(p->load_usc[o]);
      for (unsigned m = 0; m < 3; m++)
         pvr_bo_suballoc_free(p->load_ms_usc[m][o]);
      pvr_bo_suballoc_free(p->keep_usc[o]);
      pvr_bo_suballoc_free(p->clear_raw_usc[o]);
      pvr_bo_suballoc_free(p->load_kick[o].pvr_bo);
      for (unsigned m = 0; m < 3; m++)
         pvr_bo_suballoc_free(p->load_ms_kick[m][o].pvr_bo);
      pvr_bo_suballoc_free(p->keep_kick[o].pvr_bo);
      pvr_bo_suballoc_free(p->clear_raw_kick[o].pvr_bo);
   }
   pvr_bo_suballoc_free(p->clear_vs_kick.pvr_bo);
}

/*
 * Programs for several render targets, made when first used: one per combination
 * of outputs and load ops. The build function writes its code into @c.
 */
enum g9p_cached_kind { G9P_CACHED_KEEP = 1, G9P_CACHED_CLEAR_ONE, G9P_CACHED_BACKGROUND };

static VkResult
g9p_cached_kick(struct pvr_device *device, uint64_t key, struct g9p_code *c, unsigned regs,
                struct pvr_pds_upload *out)
{
   struct pvr_g9p_gfx_programs *p = &device->g9p.gfx;
   struct g9p_cached_program *e;
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&p->cached_lock);
   for (unsigned i = 0; i < p->num_cached; i++) {
      if (p->cached[i].key == key) {
         *out = p->cached[i].kick;
         simple_mtx_unlock(&p->cached_lock);
         return VK_SUCCESS;
      }
   }
   if (p->num_cached == ARRAY_SIZE(p->cached)) {
      simple_mtx_unlock(&p->cached_lock);
      return vk_errorf(device, VK_ERROR_OUT_OF_DEVICE_MEMORY, "G9P: too many multi-target programs");
   }
   e = &p->cached[p->num_cached];
   e->key = key;
   result = upload_usc(device, c, &e->usc);
   if (result == VK_SUCCESS)
      result = upload_kick(device, e->usc, regs, 0, &e->kick);
   if (result == VK_SUCCESS) {
      *out = e->kick;
      p->num_cached++;
   }
   simple_mtx_unlock(&p->cached_lock);
   return result;
}

/* The tile's colour back, all its words: a colour mask of 0 */
static VkResult
g9p_keep_kick(struct pvr_device *device, unsigned words, struct pvr_pds_upload *out)
{
   struct g9p_code *c = calloc(1, sizeof(*c));
   VkResult result;

   if (!c)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   c->fragment = true;
   g9p_tile_read(c, 0, words);
   g9p_wait(c);
   g9p_end_fragment(c, words);
   result = g9p_cached_kick(device, (uint64_t)G9P_CACHED_KEEP << 60 | words, c, 16, out);
   free(c);
   return result;
}

static const struct pvr_renderpass_hwsetup_render *
g9p_current_hw_render(const struct pvr_render_pass_info *info);

static unsigned g9p_render_groups(const struct pvr_render_pass_info *info,
                                  const struct pvr_renderpass_hwsetup_render *hw,
                                  unsigned masks[G9P_MAX_GROUPS]);

/*
 * The targets of a render the fragment program writes to memory (g9p_overflow_targets()),
 * none when the render runs once per group of them
 */
static unsigned
g9p_hw_overflow(const struct pvr_render_pass_info *info, const struct pvr_renderpass_hwsetup_render *hw)
{
   enum g9p_output outputs[8] = { 0 };
   unsigned present = 0, masks[G9P_MAX_GROUPS];

   if (g9p_render_groups(info, hw, masks) > 1)
      return 0;

   for (unsigned t = 0; hw && t < MIN2(hw->eot_surface_count, 8); t++) {
      outputs[t] = g9p_format_output(info->attachments[hw->eot_surfaces[t].attachment_idx]->vk.format);
      present |= hw->eot_surfaces[t].need_resolve ? 0 : BITFIELD_BIT(t);
   }
   return g9p_overflow_targets(outputs, present);
}

/* A clear of such a target, by the CPU before the job */
struct g9p_fill {
   uint64_t addr;
   uint32_t pitch, width, height, words;
   uint32_t value[4];
};

static void
g9p_fill_target(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_image_view *v, const uint32_t *value)
{
   const struct pvr_image *im = pvr_image_view_get_image(v);
   const struct pvr_image_plane *pl = pvr_single_plane_const(im);
   struct g9p_fill fill = {
      .addr = pvr_image_addr(im).addr + pl->offset + pl->mip_levels[v->vk.base_mip_level].offset +
              v->vk.base_array_layer * pl->layer_size,
      .pitch = pl->mip_levels[v->vk.base_mip_level].pitch,
      .width = v->vk.extent.width,
      .height = v->vk.extent.height,
      .words = g9p_output_words(g9p_format_output(v->vk.format)),
   };

   memcpy(fill.value, value, sizeof(fill.value));
   util_dynarray_append_typed(&cmd_buffer->state.current_sub_cmd->gfx.g9p_fills, struct g9p_fill, fill);
}

void
PVR_PER_ARCH(g9p_run_fills)(struct pvr_device *device, struct pvr_sub_cmd_gfx *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->g9p_fills, struct g9p_fill, f) {
      uint8_t *map = PVR_PER_ARCH(g9p_cpu_addr)(device, f->addr);

      for (unsigned y = 0; map && y < f->height; y++) {
         uint32_t *row = (uint32_t *)(map + (size_t)y * f->pitch);

         for (unsigned x = 0; x < f->width; x++)
            memcpy(row + x * f->words, f->value, 4 * f->words);
      }
   }
}

/* The words before a render's target @first, and all of its targets' words */
static unsigned
g9p_render_words(const struct pvr_render_pass_info *info,
                 const struct pvr_renderpass_hwsetup_render *hw, unsigned first)
{
   const unsigned overflow = g9p_hw_overflow(info, hw);
   unsigned words = 0;

   for (unsigned t = 0; hw && t < MIN2(hw->eot_surface_count, first); t++) {
      if (!(overflow >> t & 1) && !hw->eot_surfaces[t].need_resolve)
         words += g9p_output_words(g9p_format_output(info->attachments[hw->eot_surfaces[t].attachment_idx]->vk.format));
   }
   return words;
}

/*
 * A resolve's end-of-tile surface (a multisampled target stored once more,
 * resolved): no words of its own in the tile, its source's. The surface whose
 * words surface @t stores.
 */
static unsigned
g9p_words_surface(const struct pvr_renderpass_hwsetup_render *hw, unsigned t)
{
   if (!hw->eot_surfaces[t].need_resolve)
      return t;
   for (unsigned s = 0; s < hw->eot_surface_count; s++) {
      if (!hw->eot_surfaces[s].need_resolve &&
          hw->eot_surfaces[s].attachment_idx == hw->eot_surfaces[t].src_attachment_idx)
         return s;
   }
   return t;
}

/* Colour attachment @j's end-of-tile surface: the j-th that is not a resolve, or -1 */
static int
g9p_colour_surface(const struct pvr_renderpass_hwsetup_render *hw, unsigned j)
{
   for (unsigned t = 0; hw && t < hw->eot_surface_count; t++) {
      if (!hw->eot_surfaces[t].need_resolve && j-- == 0)
         return t;
   }
   return -1;
}

/*
 * A render's target groups (g9p_target_groups()) over its colour targets, numbered as a
 * pipeline's: with more words than a pixel holds, the draws run once per group. Not
 * with multiview; G9P_NO_GROUPS: never (the targets past a pixel go to memory then).
 */
static unsigned
g9p_render_groups(const struct pvr_render_pass_info *info, const struct pvr_renderpass_hwsetup_render *hw,
                  unsigned masks[G9P_MAX_GROUPS])
{
   enum g9p_output outputs[8] = { 0 };
   unsigned present = 0;

   for (unsigned j = 0; hw && j < G9P_MAX_TARGETS; j++) {
      const int t = g9p_colour_surface(hw, j);

      if (t < 0)
         break;
      /* past four targets: one group, the ones past four go to memory (g9p_overflow_targets()) */
      if (j >= G9P_MAX_HW_TARGETS) {
         for (unsigned g = 0; g < G9P_MAX_GROUPS; g++)
            masks[g] = g ? 0 : BITFIELD_MASK(G9P_MAX_TARGETS);
         return 1;
      }
      outputs[j] = g9p_format_output(info->attachments[hw->eot_surfaces[t].attachment_idx]->vk.format);
      present |= BITFIELD_BIT(j);
   }
   const unsigned n = g9p_target_groups(outputs, present, masks);

   return n > 1 && util_bitcount(hw->view_mask) <= 1 && !getenv("G9P_NO_GROUPS") ? n : 1;
}

/* The words of colour targets @mask before colour target @upto */
static unsigned
g9p_group_words(const struct pvr_render_pass_info *info, const struct pvr_renderpass_hwsetup_render *hw,
                unsigned mask, unsigned upto)
{
   unsigned words = 0;

   for (unsigned j = 0; hw && j < MIN2(upto, G9P_MAX_TARGETS); j++) {
      const int t = g9p_colour_surface(hw, j);

      if (t < 0)
         break;
      if (mask >> j & 1)
         words += g9p_output_words(g9p_format_output(info->attachments[hw->eot_surfaces[t].attachment_idx]->vk.format));
   }
   return words;
}

/* Target @t's words from the common store, the others as they are in the tile */
static VkResult
g9p_clear_one_kick(struct pvr_device *device, unsigned words, unsigned base, unsigned n,
                   struct pvr_pds_upload *out)
{
   struct g9p_code *c = calloc(1, sizeof(*c));
   VkResult result;

   if (!c)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   c->fragment = true;
   g9p_tile_read(c, 0, words);
   g9p_wait(c);
   for (unsigned k = 0; k < n; k++)
      G9P_EMIT(c, 0x0198, 0x0100 | 2 * (base + k), 0x0181 | k << 2, 0x4100, 0x0154, 0x0038);
   g9p_end_fragment(c, words);
   result = g9p_cached_kick(device,
                            (uint64_t)G9P_CACHED_CLEAR_ONE << 60 | words << 8 | base << 4 | n, c, 16,
                            out);
   free(c);
   return result;
}

/* --- Pipelines ------------------------------------------------------------ */

/*
 * Vertex attribute formats the shader loads: word-aligned, and either
 * 32-bit channels or channels the vertex shader unpacks from its words
 * (g9p_compile_vertex())
 */
static bool
attrib_format_ok(VkFormat format, unsigned offset)
{
   const struct util_format_description *desc =
      util_format_description(vk_format_to_pipe_format(format));
   bool all32 = true;

   if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN)
      return false;
   for (unsigned i = 0; i < desc->nr_channels; i++) {
      /* fixed point, and half floats (16-bit ALU work), not yet */
      if (desc->channel[i].type == UTIL_FORMAT_TYPE_FIXED ||
          (desc->channel[i].type == UTIL_FORMAT_TYPE_FLOAT && desc->channel[i].size != 32 &&
           desc->channel[i].size != 16))
         return false;
      all32 &= desc->channel[i].size == 32;
   }
   /* attributes off a word boundary: small channels only (lower_attrib_format) */
   if (all32 && offset % 4)
      return false;
   return all32 || desc->block.bits <= 32 || desc->is_array;
}

static VkResult
stage_nir(struct pvr_device *device, struct pvr_graphics_pipeline *pipeline,
          const VkPipelineShaderStageCreateInfo *stage, void *mem_ctx, nir_shader **nir)
{
   VkResult result =
      vk_pipeline_shader_stage_to_nir(&device->vk, pipeline->base.pipeline_flags, stage,
                                      g9p_spirv_options(), g9p_nir_options(), mem_ctx, nir);

   if (result == VK_SUCCESS && stage->stage == VK_SHADER_STAGE_VERTEX_BIT)
      nir_shader_gather_xfb_info(*nir);
   return result;
}

/*
 * Blending of the colour attachments, done in the fragment shader as
 * Apple's compiler does (it reads the tile's colour, `blend` capture and
 * offline probes); false when the attachment is written as is
 */
static bool
blend_options(const struct vk_graphics_pipeline_state *vk_state, nir_lower_blend_options *opts)
{
   const struct vk_color_blend_state *cb = vk_state->cb;
   bool any = false;

   if (!cb || !cb->attachment_count || !vk_state->rp ||
       !vk_state->rp->color_attachment_count)
      return false;

   memset(opts, 0, sizeof(*opts));
   opts->scalar_blend_const = true;
   opts->logicop_enable = cb->logic_op_enable;
   opts->logicop_func = vk_logic_op_to_pipe(cb->logic_op);
   for (unsigned t = 0; t < MIN3(cb->attachment_count, vk_state->rp->color_attachment_count, G9P_MAX_TARGETS); t++) {
      const struct vk_color_blend_attachment_state *rt = &cb->attachments[t];
      const VkFormat format = vk_state->rp->color_attachment_formats[t];

      if (format == VK_FORMAT_UNDEFINED)
         continue;
      /* integers don't blend */
      const bool blends = rt->blend_enable && !vk_format_is_int(format);

      any |= blends || cb->logic_op_enable || (rt->write_mask & 0xf) != 0xf;
      opts->rt[t].format = vk_format_to_pipe_format(format);
      opts->rt[t].colormask = rt->write_mask;
      if (!(rt->write_mask & 0xf) && vk_format_is_int(format)) {
         /* lower_keep_target() has written the tile's value */
         opts->rt[t].colormask = 0xf;
         opts->rt[t].rgb.func = opts->rt[t].alpha.func = PIPE_BLEND_ADD;
         opts->rt[t].rgb.src_factor = opts->rt[t].alpha.src_factor = PIPE_BLENDFACTOR_ONE;
         opts->rt[t].rgb.dst_factor = opts->rt[t].alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
      } else if (!(rt->write_mask & 0xf)) {
         /*
          * No colour written: the attachment's own value through the shader. With
          * a colour mask of 0 nir_lower_blend leaves no read of the tile, and the
          * draw would run opaque, over what is there (dEQP fragment_ops).
          */
         opts->rt[t].colormask = 0xf;
         opts->rt[t].rgb.func = opts->rt[t].alpha.func = PIPE_BLEND_ADD;
         opts->rt[t].rgb.src_factor = opts->rt[t].alpha.src_factor = PIPE_BLENDFACTOR_ZERO;
         opts->rt[t].rgb.dst_factor = opts->rt[t].alpha.dst_factor = PIPE_BLENDFACTOR_ONE;
      } else if (blends && !cb->logic_op_enable) {
         opts->rt[t].rgb.func = vk_blend_op_to_pipe(rt->color_blend_op);
         opts->rt[t].rgb.src_factor = vk_blend_factor_to_pipe(rt->src_color_blend_factor);
         opts->rt[t].rgb.dst_factor = vk_blend_factor_to_pipe(rt->dst_color_blend_factor);
         opts->rt[t].alpha.func = vk_blend_op_to_pipe(rt->alpha_blend_op);
         opts->rt[t].alpha.src_factor = vk_blend_factor_to_pipe(rt->src_alpha_blend_factor);
         opts->rt[t].alpha.dst_factor = vk_blend_factor_to_pipe(rt->dst_alpha_blend_factor);
      } else {
         opts->rt[t].rgb.func = opts->rt[t].alpha.func = PIPE_BLEND_ADD;
         opts->rt[t].rgb.src_factor = opts->rt[t].alpha.src_factor = PIPE_BLENDFACTOR_ONE;
         opts->rt[t].rgb.dst_factor = opts->rt[t].alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
      }
   }
   return any;
}

/* Multiview: the view index as the constant of one view's program */
static bool
view_index_constant(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_view_index)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_int(b, *(const unsigned *)data));
   return true;
}

static bool
reads_view_index(nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir)
      nir_foreach_block (block, impl)
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_view_index)
               return true;
         }
   return false;
}

/*
 * Input attachments (subpassLoad) that are colour attachments of the same subpass: that
 * target's value in the tile, a framebuffer fetch as nir_lower_blend's (lower_fb_fetch_instr()
 * reads and converts it). Skia's dst reads (uDstTextureInput, a render pass whose one
 * attachment is input 0 and colour 0) and ANGLE's framebuffer fetch are of this kind; without
 * it their pipelines failed and Chromium's GPU process went down (the omnibox popup's blends).
 * Other input attachments (another subpass's output, depth/stencil) stay unsupported.
 * data: the colour target of each input attachment index, -1 for none.
 */
#define G9P_MAX_INPUT_ATTACHMENTS 8

static bool
lower_input_attachment_fetch(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const int8_t *target = data;

   if (intr->intrinsic != nir_intrinsic_image_deref_input_attachment_load ||
       nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_SUBPASS)
      return false;
   /* not folded yet: the offset is a vector of the coordinate's channels */
   const nir_scalar ia = nir_scalar_resolved(intr->src[3].ssa, 0);
   const nir_scalar dx = nir_scalar_resolved(intr->src[1].ssa, 0);
   const nir_scalar dy = nir_scalar_resolved(intr->src[1].ssa, 1);

   /* subpassLoad's offset is a constant zero; a load at an offset reads another pixel */
   if (!nir_scalar_is_const(ia) || !nir_scalar_is_const(dx) || !nir_scalar_is_const(dy) ||
       nir_scalar_as_int(dx) || nir_scalar_as_int(dy))
      return false;
   const unsigned index = nir_intrinsic_base(intr) + nir_scalar_as_uint(ia);

   if (index >= G9P_MAX_INPUT_ATTACHMENTS || target[index] < 0)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_io_semantics sem = {
      .location = FRAG_RESULT_DATA0 + target[index],
      .num_slots = 1,
      .fb_fetch_output = true,
      .fb_fetch_output_coherent = true,
   };
   nir_def *v = nir_load_output(b, intr->def.num_components, 32, nir_imm_int(b, 0), .base = 0,
                                .component = 0, .dest_type = nir_intrinsic_dest_type(intr),
                                .io_semantics = sem);

   nir_def_replace(&intr->def, v);
   b->shader->info.fs.uses_fbfetch_output = true;
   return true;
}

static void
lower_input_attachments(const VkGraphicsPipelineCreateInfo *create_info, nir_shader *fs)
{
   int8_t target[G9P_MAX_INPUT_ATTACHMENTS];

   if (!create_info->renderPass)
      return;
   VK_FROM_HANDLE(pvr_render_pass, pass, create_info->renderPass);

   if (create_info->subpass >= pass->subpass_count)
      return;
   const struct pvr_render_subpass *subpass = &pass->subpasses[create_info->subpass];

   memset(target, -1, sizeof(target));
   for (unsigned i = 0; i < MIN2(subpass->input_count, G9P_MAX_INPUT_ATTACHMENTS); i++) {
      const uint32_t a = subpass->input_attachments[i].attachment_idx;

      if (a == VK_ATTACHMENT_UNUSED)
         continue;
      for (unsigned c = 0; c < MIN2(subpass->color_count, G9P_MAX_TARGETS); c++) {
         if (subpass->color_attachments[c] == a) {
            target[i] = c;
            break;
         }
      }
   }
   NIR_PASS(_, fs, nir_shader_intrinsics_pass, lower_input_attachment_fetch,
            nir_metadata_control_flow, target);
}

/* G9P_PIPELOG: hashes of the last fragment [0] and vertex [1] shader compiled by this thread */
static __thread uint32_t g9p_pipelog_hash[2];
/* G9P_PIPELOG: their backend compile times (us) */
static __thread int64_t g9p_pipelog_us[2];

static VkResult
compile_stage(struct pvr_device *device, nir_shader *nir,
              const VkPipelineShaderStageCreateInfo *stage,
              const struct g9p_vertex_attrib *attribs, int frag_coord_slot, bool point_coord,
              const nir_lower_blend_options *blend, const struct g9p_coverage *coverage,
              const struct g9p_target *targets, bool zs_attachment, struct g9p_shader *out,
              bool point_size, bool robust, void *mem_ctx)
{
   bool ok, capture_ok = false;
   /* G9P_CAPTURE: the shader as the backend got it, kept for a refusal (g9p_replay) */
   nir_shader *capture = getenv("G9P_CAPTURE") ? nir_shader_clone(mem_ctx, nir) : NULL;

   /* G9P_PIPELOG: the hash G9P_CAPTURE names this shader's file with */
   if (getenv("G9P_PIPELOG")) {
      struct blob blob;

      blob_init(&blob);
      nir_serialize(&blob, nir, false);
      g9p_pipelog_hash[stage->stage == VK_SHADER_STAGE_VERTEX_BIT] =
         blob.out_of_memory ? 0 : _mesa_hash_data(blob.data, blob.size);
      blob_finish(&blob);
      fprintf(stderr, "g9p: stage %s %08x start\n", stage->stage == VK_SHADER_STAGE_VERTEX_BIT ? "vs" : "fs",
              g9p_pipelog_hash[stage->stage == VK_SHADER_STAGE_VERTEX_BIT]);
   }

   const int64_t t0 = os_time_get_nano();
   struct g9p_capture_args args = {
      .stage = nir->info.stage,
      .frag_coord_slot = frag_coord_slot,
      .point_coord = point_coord,
      .point_size = point_size,
      .has_blend = blend != NULL,
      .has_coverage = coverage != NULL,
      .zs_attachment = zs_attachment,
   };

   if (attribs)
      memcpy(args.attribs, attribs, sizeof(args.attribs));
   if (blend)
      args.blend = *blend;
   if (coverage)
      args.coverage = *coverage;
   if (targets)
      memcpy(args.targets, targets, sizeof(args.targets));
   /* the disk cache (pvr_g9p_cache.c): args fully zeroed for a stable key */
   struct g9p_capture_args key_args;
   cache_key key;

   memset(&key_args, 0, sizeof(key_args));
   key_args.stage = args.stage;
   key_args.frag_coord_slot = args.frag_coord_slot;
   key_args.point_coord = args.point_coord;
   key_args.point_size = args.point_size;
   key_args.has_blend = args.has_blend;
   key_args.has_coverage = args.has_coverage;
   key_args.zs_attachment = args.zs_attachment;
   if (attribs)
      memcpy(key_args.attribs, attribs, sizeof(key_args.attribs));
   if (blend)
      memcpy(&key_args.blend, blend, sizeof(key_args.blend));
   if (coverage)
      memcpy(&key_args.coverage, coverage, sizeof(key_args.coverage));
   if (targets)
      memcpy(key_args.targets, targets, sizeof(key_args.targets));
   struct disk_cache *dcache = device->pdevice->vk.disk_cache;
   const bool keyed = !capture && g9p_cache_key(dcache, nir, &key_args,
                                                /* fragment shaders: no buffer bounds to drop */
                                                stage->stage != VK_SHADER_STAGE_VERTEX_BIT || robust,
                                                key);
   const int cached = keyed ? g9p_cache_get(dcache, key, out, mem_ctx) : 0;

   if (cached)
      ok = cached > 0;
   else if (stage->stage == VK_SHADER_STAGE_VERTEX_BIT)
      ok = g9p_compile_vertex(nir, attribs, frag_coord_slot, point_coord, out, point_size,
                              robust, mem_ctx);
   else
      ok = g9p_compile_fragment(nir, frag_coord_slot, blend, coverage, targets, zs_attachment, out,
                                mem_ctx);
   if (keyed && !cached) {
      if (ok)
         g9p_cache_put(dcache, key, out);
      else
         g9p_cache_put_refusal(dcache, key);
   }
   g9p_pipelog_us[stage->stage == VK_SHADER_STAGE_VERTEX_BIT] = (os_time_get_nano() - t0) / 1000;
   /* G9P_CAPTURE_REGS=N: also the shaders that compiled to N registers or more */
   if (ok && capture && getenv("G9P_CAPTURE_REGS") &&
       out->num_regs >= (unsigned)atoi(getenv("G9P_CAPTURE_REGS")))
      ok = false, capture_ok = true;
   if (!ok && capture) {
      g9p_capture_failure(capture, &args);
      ok = capture_ok;
   }
   if (!ok)
      return g9p_error(device,
                       "G9P: %s shader not supported by the backend yet",
                       stage->stage == VK_SHADER_STAGE_VERTEX_BIT ? "vertex" : "fragment");
   return VK_SUCCESS;
}

/*
 * The varyings by the TA's classes (TA_STATE_VARYING0: perspective, flat and
 * screen-linear dwords, in that order in the vertex): perspective ones first
 * (and those only the vertex shader writes), then flat ones (flat or
 * integer), then noperspective ones, gl_FragCoord's after them all. With one
 * count for all of them the TA took every varying as perspective, which it
 * is not where it clips: a clipped triangle's flat values came from a new
 * vertex, and noperspective ones were wrong (our flat varying clipping test).
 * Sets the slots of the first two classes. Not with transform feedback,
 * whose layout names the locations: everything is perspective then.
 *
 * A varying without W (flat or noperspective) right after one with W loses that one's last
 * component: its first iterate lands there (dEQP fragment_out). An unused slot between
 * them, in both stages' locations, counted with the perspective ones. Returns whether the
 * last varying has W, which wants the same gap before gl_FragCoord's.
 */
static bool
g9p_gap_varyings(nir_shader *vs, nir_shader *fs, unsigned *persp_slots, unsigned *flat_slots)
{
   bool with_w[G9P_MAX_VARYINGS], used[G9P_MAX_VARYINGS] = { 0 };
   uint8_t cls[G9P_MAX_VARYINGS] = { 0 }; /* 0 perspective, 1 flat, 2 screen-linear */
   unsigned shift[G9P_MAX_VARYINGS], order[G9P_MAX_VARYINGS], num = 0;
   bool prev = false;

   *persp_slots = G9P_MAX_VARYINGS;
   *flat_slots = 0;
   for (unsigned s = 0; s < G9P_MAX_VARYINGS; s++)
      with_w[s] = true;
   nir_foreach_variable_with_modes(var, fs, nir_var_shader_in) {
      if (var->data.location < VARYING_SLOT_VAR0)
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      const unsigned n = glsl_count_attribute_slots(var->type, false);
      const bool flat = var->data.interpolation == INTERP_MODE_FLAT ||
                        glsl_type_is_integer(glsl_without_array(var->type));
      const bool w = !flat && var->data.interpolation != INTERP_MODE_NOPERSPECTIVE;

      for (unsigned s = first; s < MIN2(first + n, G9P_MAX_VARYINGS); s++) {
         with_w[s] = w;
         used[s] = true;
         cls[s] = w ? 0 : flat ? 1 : 2;
      }
   }
   nir_foreach_variable_with_modes(var, vs, nir_var_shader_out) {
      if (var->data.location < VARYING_SLOT_VAR0)
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      const unsigned n = glsl_count_attribute_slots(var->type, false);

      for (unsigned s = first; s < MIN2(first + n, G9P_MAX_VARYINGS); s++)
         used[s] = true;
   }
   if (vs->xfb_info)
      return false;
   /* the used slots by class, each class in its slots' order */
   for (unsigned c = 0; c < 3; c++) {
      for (unsigned s = 0; s < G9P_MAX_VARYINGS; s++) {
         if (used[s] && cls[s] == c)
            order[num++] = s;
      }
   }
   /* new locations: in that order, with the gap where W ends */
   unsigned next = 0;

   for (unsigned i = 0; i < num; i++) {
      const unsigned s = order[i];

      if (prev && !with_w[s])
         next++;
      if (cls[s] == 1 && *persp_slots == G9P_MAX_VARYINGS)
         *persp_slots = next;
      if (cls[s] == 2 && *persp_slots == G9P_MAX_VARYINGS)
         *persp_slots = next;
      if (cls[s] == 1)
         (*flat_slots)++;
      prev = with_w[s];
      shift[s] = next++;
   }
   if (*persp_slots == G9P_MAX_VARYINGS)
      *persp_slots = next;
   /* past the last slot: no room for the gap, every varying stays where it is, as perspective */
   if (next > G9P_MAX_VARYINGS) {
      *persp_slots = G9P_MAX_VARYINGS;
      *flat_slots = 0;
      return false;
   }
   nir_foreach_variable_with_modes(var, vs, nir_var_shader_out) {
      if (var->data.location >= VARYING_SLOT_VAR0 && var->data.location - VARYING_SLOT_VAR0 < G9P_MAX_VARYINGS)
         var->data.location = VARYING_SLOT_VAR0 + shift[var->data.location - VARYING_SLOT_VAR0];
   }
   nir_foreach_variable_with_modes(var, fs, nir_var_shader_in) {
      if (var->data.location >= VARYING_SLOT_VAR0 && var->data.location - VARYING_SLOT_VAR0 < G9P_MAX_VARYINGS)
         var->data.location = VARYING_SLOT_VAR0 + shift[var->data.location - VARYING_SLOT_VAR0];
   }
   return prev;
}

/*
 * The DOUTI program (RENDER.md "Varyings and textures with our encodings"):
 * the W iterate, then per varying n (a vec4 at component 4n, location 2 +
 * 8n in halves, destination 2n in units of two components), the data padded
 * to 16 bytes and the code after it.
 */
static VkResult
upload_varyings(struct pvr_device *device, struct pvr_g9p_graphics_state *state,
                const struct g9p_shader *fs)
{
   const unsigned n = state->num_varyings;
   uint32_t data[2 * (G9P_MAX_VARYINGS + 1)] = { 0x03000000, 0 };
   uint32_t code[G9P_MAX_VARYINGS + 2];
   unsigned nc = 0, iterates = n, first = 0;
   bool any_persp = false;

   if (!n)
      return VK_SUCCESS;

   for (unsigned v = 0; v < n; v++) {
      const bool read = v < fs->num_varyings;

      state->flat_varyings |= read && fs->varying_flat[v];
      any_persp |= !read || (fs->varying_perspective[v] && !fs->varying_flat[v]);
   }
   /* The W iterate only with perspective (`flat`, `noperspective` captures have none) */
   if (any_persp) {
      iterates = n + 1;
      first = 1;
   }
   for (unsigned v = 0; v < iterates; v++)
      code[nc++] = g9p_pds_dout(G9P_DOUTI, v, G9P_PDS_DATA, 0,
                                v + 1 == iterates ? G9P_PDS_END : 0);
   code[nc++] = g9p_pds_halt();
   state->varying_units = DIV_ROUND_UP(8 * iterates, 16);
   /* In vec4s, W included (iPadOS: flat or noperspective vec4 1, with W 2) */
   state->varying_coeffs = any_persp ? 2 * n : n;

   for (unsigned pv = 0; pv < (state->flat_varyings ? 3 : 1); pv++) {
      VkResult result;

      for (unsigned v = 0; v < n; v++) {
         const bool read = v < fs->num_varyings;
         const bool flat = read && fs->varying_flat[v];
         const bool persp = !read || (fs->varying_perspective[v] && !flat);
         const unsigned loc = 2 + 8 * v;

         /* top byte: the shade model, 3 Gouraud or the flat colour's vertex */
         data[2 * (first + v)] = (flat ? pv : 3u) << 24 | (3u << 2 | persp) << 16 | loc << 8 | loc |
                                 (fs->uses_point_coord && v == fs->point_coord_slot ? BITFIELD_BIT(23) : 0);
         data[2 * (first + v) + 1] = (persp ? BITFIELD_BIT(22) : 0) | (2 * v) << 23 |
                                     (v + 1 == n ? BITFIELD_BIT(31) : 0);
      }
      result = pvr_gpu_upload_pds(device, data, 2 * iterates, 16, code, nc, 16, 64,
                                  &state->varyings[pv]);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}

/* The fragment shader stores to memory: run once per group of targets, it would store again */
static bool
g9p_writes_memory(const nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_store_ssbo:
            case nir_intrinsic_ssbo_atomic:
            case nir_intrinsic_ssbo_atomic_swap:
            case nir_intrinsic_store_global:
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
            case nir_intrinsic_image_deref_store:
            case nir_intrinsic_image_deref_atomic:
            case nir_intrinsic_image_deref_atomic_swap:
            case nir_intrinsic_image_store:
            case nir_intrinsic_image_atomic:
            case nir_intrinsic_image_atomic_swap:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

/* Group @g's targets of @all: the others absent, their outputs dropped (into @buf) */
static const struct g9p_target *
g9p_group_of(const struct g9p_target *all, const struct pvr_g9p_graphics_state *state, unsigned g,
             struct g9p_target *buf)
{
   if (state->num_groups <= 1)
      return all;
   for (unsigned t = 0; t < G9P_MAX_TARGETS; t++) {
      buf[t] = all[t];
      buf[t].present = all[t].present && (state->group_targets[g] >> t & 1);
   }
   return buf;
}

/*
 * Two groups' fragment programs take the same uniforms, textures and varyings and run
 * as the same pass type: a draw's state words serve both but for the kick
 */
static bool
g9p_same_interface(const struct g9p_shader *a, const struct g9p_shader *b)
{
   if (a->num_buffers != b->num_buffers || a->num_fs_runs != b->num_fs_runs ||
       a->num_varyings != b->num_varyings || a->num_textures != b->num_textures ||
       a->uses_frag_coord != b->uses_frag_coord || a->uses_point_coord != b->uses_point_coord ||
       a->point_coord_slot != b->point_coord_slot || a->uses_discard != b->uses_discard ||
       a->writes_depth != b->writes_depth || a->uses_derivatives != b->uses_derivatives ||
       a->straight_samples != b->straight_samples || a->writes_coverage != b->writes_coverage ||
       a->uses_fbfetch != b->uses_fbfetch || a->punch_fbfetch != b->punch_fbfetch)
      return false;
   return !memcmp(a->buffers, b->buffers, a->num_buffers * sizeof(a->buffers[0])) &&
          !memcmp(a->fs_runs, b->fs_runs, a->num_fs_runs * sizeof(a->fs_runs[0])) &&
          !memcmp(a->varying_perspective, b->varying_perspective, sizeof(a->varying_perspective)) &&
          !memcmp(a->varying_flat, b->varying_flat, sizeof(a->varying_flat)) &&
          !memcmp(a->varying_linear, b->varying_linear, sizeof(a->varying_linear)) &&
          !memcmp(a->textures, b->textures, a->num_textures * sizeof(a->textures[0]));
}

/* A binding's immutable sampler's YCbCr conversion (pvr_arch_pipeline.c's lookup_ycbcr_conversion()) */
static const struct vk_ycbcr_conversion_state *
g9p_ycbcr_lookup(const void *data, uint32_t set, uint32_t binding, uint32_t array_index)
{
   const struct vk_pipeline_layout *layout = data;

   if (!layout || set >= layout->set_count || !layout->set_layouts[set])
      return NULL;
   const struct pvr_descriptor_set_layout *set_layout =
      vk_to_pvr_descriptor_set_layout(layout->set_layouts[set]);

   if (binding >= set_layout->binding_count)
      return NULL;
   const struct pvr_descriptor_set_layout_binding *b = &set_layout->bindings[binding];

   if (!b->immutable_samplers || !b->immutable_sampler_count)
      return NULL;
   const struct pvr_sampler *sampler =
      b->immutable_samplers[MIN2(array_index, b->immutable_sampler_count - 1)];

   return sampler && sampler->vk.ycbcr_conversion ? &sampler->vk.ycbcr_conversion->state : NULL;
}

static VkResult
g9p_compile_state(struct pvr_device *device, const VkGraphicsPipelineCreateInfo *create_info,
                  struct pvr_graphics_pipeline *pipeline,
                  const struct vk_graphics_pipeline_state *vk_state,
                  struct pvr_g9p_graphics_state *state, bool seamful, bool mag_at_half,
                  bool *has_cube)
{
   const bool point_size = vk_state->ia &&
                           vk_state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   const VkPipelineShaderStageCreateInfo *vs_info = NULL, *fs_info = NULL;
   struct g9p_vertex_attrib attribs[G9P_MAX_ATTRIBS] = { 0 };
   void *mem_ctx = ralloc_context(NULL);
   struct g9p_shader vs, fs = { 0 };
   /* multiview: the vertex shader per view, views past the first (view_index_constant()) */
   nir_shader *vs_views[PVR_MAX_MULTIVIEW] = { 0 };
   struct g9p_shader vs_view[PVR_MAX_MULTIVIEW];
   const nir_xfb_info *vs_xfb = NULL;
   static unsigned next_id;
   VkResult result;


   memset(state, 0, sizeof(*state));
   state->id = p_atomic_inc_return(&next_id);
   state->is_seamful = seamful;
   if (getenv("G9P_DEBUG"))
      fprintf(stderr, "g9p: pipeline %u\n", state->id);
   for (unsigned i = 0; i < create_info->stageCount; i++) {
      if (create_info->pStages[i].stage == VK_SHADER_STAGE_VERTEX_BIT)
         vs_info = &create_info->pStages[i];
      else if (create_info->pStages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
         fs_info = &create_info->pStages[i];
   }
   if (!vs_info || !fs_info) {
      result = g9p_error(device,
                         "G9P: pipelines need a vertex and a fragment shader so far");
      goto out;
   }
   const bool robust = PVR_PER_ARCH(g9p_buffers_robust)(device, create_info->pNext, vs_info->pNext);

   if (vk_state->vi) {
      u_foreach_bit (loc, vk_state->vi->attributes_valid) {
         const struct vk_vertex_attribute_state *a = &vk_state->vi->attributes[loc];

         if (loc >= G9P_MAX_ATTRIBS || !attrib_format_ok(a->format, a->offset)) {
            result = g9p_error(device, "G9P: vertex attribute %u: format %s not supported yet",
                               loc, vk_Format_to_str(a->format));
            goto out;
         }
         const struct vk_vertex_binding_state *b = &vk_state->vi->bindings[a->binding];

         state->vertex_binding_end[a->binding] =
            MAX2(state->vertex_binding_end[a->binding],
                 a->offset + vk_format_get_blocksize(a->format));
         attribs[loc] = (struct g9p_vertex_attrib){
            .present = true,
            .per_instance = b->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE,
            .divisor = b->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE ? b->divisor : 1,
            .binding = a->binding,
            .offset = a->offset,
            .format = vk_format_to_pipe_format(a->format),
         };
      }
   }

   {
      /* gl_FragCoord's varying follows the vertex shader's own */
      nir_shader *vs_nir, *fs_nir;
      nir_lower_blend_options blend;
      unsigned slot;

      result = stage_nir(device, pipeline, vs_info, mem_ctx, &vs_nir);
      if (result == VK_SUCCESS)
         result = stage_nir(device, pipeline, fs_info, mem_ctx, &fs_nir);
         /* G9P_NIRLOG=id (debug): that pipeline's fragment shader as it arrives */
         if (result == VK_SUCCESS && getenv("G9P_NIRLOG") &&
             (unsigned)atoi(getenv("G9P_NIRLOG")) == state->id)
            nir_print_shader(fs_nir, stderr);
      if (result != VK_SUCCESS)
         goto out;
      lower_input_attachments(create_info, fs_nir);
      {
         /* YCbCr samplers: a sample per plane and the conversion in the shader */
         VK_FROM_HANDLE(vk_pipeline_layout, layout, create_info->layout);

         NIR_PASS(_, vs_nir, nir_vk_lower_ycbcr_tex, g9p_ycbcr_lookup, layout);
         NIR_PASS(_, fs_nir, nir_vk_lower_ycbcr_tex, g9p_ycbcr_lookup, layout);
      }
      vs_xfb = vs_nir->xfb_info;
      if (seamful) {
         g9p_lower_cubes_seamful(vs_nir, mag_at_half);
         g9p_lower_cubes_seamful(fs_nir, false);
      } else {
         nir_foreach_function_impl (impl, vs_nir)
            nir_foreach_block (block, impl)
               nir_foreach_instr (instr, block)
                  *has_cube |= instr->type == nir_instr_type_tex &&
                               nir_instr_as_tex(instr)->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
         nir_foreach_function_impl (impl, fs_nir)
            nir_foreach_block (block, impl)
               nir_foreach_instr (instr, block)
                  *has_cube |= instr->type == nir_instr_type_tex &&
                               nir_instr_as_tex(instr)->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
      }
      {
         unsigned persp_slots, flat_slots;
         const bool last_with_w = g9p_gap_varyings(vs_nir, fs_nir, &persp_slots, &flat_slots) &&
                                  !vs_nir->xfb_info;

         state->varying_classes = persp_slots < G9P_MAX_VARYINGS;
         state->varying_persp_slots = persp_slots;
         state->varying_flat_slots = flat_slots;

         slot = MIN2(g9p_frag_coord_slot(vs_nir) + last_with_w, G9P_MAX_VARYINGS - 1);
      }
      /* gl_ViewIndex as load_view_index (a system value variable until then) */
      NIR_PASS(_, vs_nir, nir_lower_system_values);
      if (reads_view_index(vs_nir)) {
         for (unsigned v = 0; v < PVR_MAX_MULTIVIEW; v++) {
            vs_views[v] = v ? nir_shader_clone(mem_ctx, vs_nir) : vs_nir;
            if (v)
               NIR_PASS(_, vs_views[v], nir_shader_intrinsics_pass, view_index_constant,
                        nir_metadata_control_flow, &v);
         }
         {
            unsigned zero = 0;

            NIR_PASS(_, vs_nir, nir_shader_intrinsics_pass, view_index_constant,
                     nir_metadata_control_flow, &zero);
         }
      }
      /* Several samples with a coverage: the fragment program writes it (Zink: static state) */
      /* only a pipeline that drops samples writes its coverage: that takes punch-through */
      /* so does one that discards (g9p_folds_discards()) */
      const unsigned samples = vk_state->ms ? vk_state->ms->rasterization_samples : 1;
      const uint32_t all = BITFIELD_MASK(samples);
      const struct g9p_coverage coverage = { true, samples };
      const struct g9p_coverage *coverage_ptr =
         samples > 1 &&
               ((vk_state->ms->sample_mask & all) != all || vk_state->ms->alpha_to_coverage_enable ||
                g9p_folds_discards(fs_nir))
            ? &coverage
            : NULL;
      struct g9p_target targets[G9P_MAX_TARGETS] = { 0 }, group_targets[G9P_MAX_TARGETS];

      for (unsigned t = 0; vk_state->rp && t < MIN2(vk_state->rp->color_attachment_count, G9P_MAX_TARGETS); t++) {
         const VkFormat f = vk_state->rp->color_attachment_formats[t];

         if (f != VK_FORMAT_UNDEFINED)
            targets[t] = (struct g9p_target){ true, g9p_format_output(f), vk_format_is_int(f),
                                              vk_format_is_float(f), .write_mask = 0xf,
                                              .rgb565 = f == VK_FORMAT_R5G6B5_UNORM_PACK16 };
      }
      for (unsigned t = 0; vk_state->cb && t < MIN2(vk_state->cb->attachment_count, G9P_MAX_TARGETS); t++)
      {
         targets[t].keep = targets[t].present && targets[t].integer &&
                           !(vk_state->cb->attachments[t].write_mask & 0xf);
         targets[t].write_mask = vk_state->cb->attachments[t].write_mask;
      }
      /* no attachment: as for BGRA8, the first target's programs stay valid */
      bool any_target = false;
      for (unsigned t = 0; t < G9P_MAX_TARGETS; t++)
         any_target |= targets[t].present;
      if (!any_target)
         targets[0] = (struct g9p_target){ true, G9P_OUTPUT_HALF2, false, false };
      const bool zs_attachment =
         vk_state->rp && (vk_state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
                          vk_state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED);

      /*
       * More words than a pixel holds: a fragment program per group of targets
       * (g9p_target_groups()), each writing only its own, when the draws can run once
       * per group: no memory writes, transform feedback or multiview
       */
      {
         enum g9p_output outputs[8] = { 0 };
         unsigned present = 0;

         for (unsigned t = 0; t < G9P_MAX_TARGETS; t++) {
            outputs[t] = targets[t].output;
            present |= targets[t].present ? BITFIELD_BIT(t) : 0;
         }
         state->num_groups = g9p_target_groups(outputs, present, state->group_targets);
         if (state->num_groups > 1 &&
             (g9p_writes_memory(fs_nir) || vs_xfb || vs_views[1] || getenv("G9P_NO_GROUPS") ||
              (present >> G9P_MAX_HW_TARGETS)))
            state->num_groups = 1;
      }
      nir_shader *fs_all = state->num_groups > 1 ? nir_shader_clone(mem_ctx, fs_nir) : NULL;

      result = compile_stage(device, fs_nir, fs_info, NULL, slot, false,
                             blend_options(vk_state, &blend) ? &blend : NULL, coverage_ptr,
                             g9p_group_of(targets, state, 0, group_targets),
                             zs_attachment, &fs, false, robust, mem_ctx);
      for (unsigned g = 1; result == VK_SUCCESS && g < state->num_groups; g++) {
         struct g9p_shader *gs = rzalloc(mem_ctx, struct g9p_shader);

         result = compile_stage(device, nir_shader_clone(mem_ctx, fs_all), fs_info, NULL, slot, false,
                                blend_options(vk_state, &blend) ? &blend : NULL, coverage_ptr,
                                g9p_group_of(targets, state, g, group_targets),
                                zs_attachment, gs, false, robust, mem_ctx);
         if (result != VK_SUCCESS) {
            state->num_groups = 1;
            result = VK_SUCCESS;
            break;
         }
         if (!g9p_same_interface(&fs, gs)) {
            if (getenv("G9P_PASSLOG"))
               fprintf(stderr, "g9p: target group %u's program differs: no groups\n", g);
            state->num_groups = 1;
            break;
         }
         if (result == VK_SUCCESS)
            result = pvr_gpu_upload_usc(device, gs->code, gs->code_size, 64, &state->fs_group_bo[g]);
         if (result == VK_SUCCESS)
            result = upload_kick(device, state->fs_group_bo[g], gs->num_regs, 0, &state->fs_group_kick[g]);
      }
      /* a group's program differs or failed: all targets in one, those past a pixel to memory */
      if (fs_all && state->num_groups == 1) {
         for (unsigned g = 1; g < ARRAY_SIZE(state->fs_group_bo); g++) {
            if (state->fs_group_kick[g].pvr_bo)
               pvr_bo_suballoc_free(state->fs_group_kick[g].pvr_bo);
            if (state->fs_group_bo[g])
               pvr_bo_suballoc_free(state->fs_group_bo[g]);
         }
         memset(state->fs_group_bo, 0, sizeof(state->fs_group_bo));
         memset(state->fs_group_kick, 0, sizeof(state->fs_group_kick));
         memset(&fs, 0, sizeof(fs));
         result = compile_stage(device, fs_all, fs_info, NULL, slot, false,
                                blend_options(vk_state, &blend) ? &blend : NULL, coverage_ptr, targets,
                                zs_attachment, &fs, false, robust, mem_ctx);
      }
      if (result == VK_SUCCESS)
         result = compile_stage(device, vs_nir, vs_info, attribs,
                                fs.uses_frag_coord ? (int)slot : -1, fs.uses_point_coord, NULL, NULL, NULL, false, &vs,
                                point_size, robust, mem_ctx);
      for (unsigned v = 1; result == VK_SUCCESS && vs_views[1] && v < PVR_MAX_MULTIVIEW; v++) {
         result = compile_stage(device, vs_views[v], vs_info, attribs,
                                fs.uses_frag_coord ? (int)slot : -1, fs.uses_point_coord, NULL, NULL, NULL,
                                false, &vs_view[v], point_size, robust, mem_ctx);
         if (result == VK_SUCCESS)
            vs.num_regs = MAX2(vs.num_regs, vs_view[v].num_regs);
      }
   }
   if (result != VK_SUCCESS)
      goto out;
   if (getenv("G9P_PIPELOG"))
      fprintf(stderr, "g9p: pipeline %u vs %08x fs %08x vs regs %u fs regs %u vs %" PRId64 " us fs %" PRId64 " us\n",
              state->id, g9p_pipelog_hash[1], g9p_pipelog_hash[0], vs.num_regs, fs.num_regs,
              g9p_pipelog_us[1], g9p_pipelog_us[0]);
   if (fs.num_varyings > vs.num_varyings) {
      result = g9p_error(device,
                         "G9P: the fragment shader reads varyings the vertex shader "
                         "does not write");
      goto out;
   }
   state->fs_num_buffers = fs.num_buffers;
   for (unsigned i = 0; i < fs.num_buffers; i++) {
      state->fs_buffers[i].set = fs.buffers[i].set;
      state->fs_buffers[i].binding = fs.buffers[i].binding;
      state->fs_buffers[i].dwords = fs.buffers[i].dwords;
      state->fs_common_dwords = (state->fs_common_dwords ? state->fs_common_dwords
                                                         : g9p_fs_buf_base(fs.num_textures)) +
                                fs.buffers[i].dwords;
   }
   state->num_fs_runs = fs.num_fs_runs;
   memcpy(state->fs_runs, fs.fs_runs, sizeof(state->fs_runs));
   for (unsigned i = 0; i < fs.num_fs_runs; i++)
      state->fs_common_dwords = i ? MAX2(state->fs_common_dwords,
                                         (unsigned)fs.fs_runs[i].dest + fs.fs_runs[i].count)
                                  : (unsigned)fs.fs_runs[i].dest + fs.fs_runs[i].count;
   state->num_textures = fs.num_textures;
   for (unsigned i = 0; i < fs.num_textures; i++) {
      state->textures[i].set = fs.textures[i].set;
      state->textures[i].binding = fs.textures[i].binding;
      state->textures[i].index = fs.textures[i].index;
      state->textures[i].sampler_set = fs.textures[i].sampler_set;
      state->textures[i].sampler_binding = fs.textures[i].sampler_binding;
      state->textures[i].sampler_index = fs.textures[i].sampler_index;
      state->textures[i].plane = fs.textures[i].plane;
   }
   state->vs_num_textures = vs.num_textures;
   {
      const nir_xfb_info *x = vs_xfb;

      if (x && x->buffers_written) {
         struct g9p_xfb_layout *l = &state->xfb_layout;

         if (x->streams_written > 1 || x->output_count > G9P_XFB_MAX_RANGES) {
            result = g9p_error(device, "G9P: transform feedback of streams %#x, %u outputs",
                               x->streams_written, x->output_count);
            goto out;
         }
         state->has_xfb = true;
         l->buffers = x->buffers_written;
         for (unsigned b = 0; b < G9P_XFB_BUFFERS; b++)
            l->stride[b] = x->buffers[b].stride;
         for (unsigned i = 0; i < x->output_count; i++) {
            l->ranges[l->nranges].buffer = x->outputs[i].buffer;
            l->ranges[l->nranges].offset = x->outputs[i].offset;
            l->ranges[l->nranges++].size = 4 * util_bitcount(x->outputs[i].component_mask);
         }
         for (unsigned k = 0; k < vs.num_buffers; k++) {
            if (vs.buffers[k].set != G9P_XFB)
               continue;
            if (vs.buffers[k].binding < G9P_XFB_BUFFERS)
               l->slot[vs.buffers[k].binding] = k;
            else if (vs.buffers[k].binding == G9P_XFB_NUM_VERTICES)
               l->num_vertices_slot = k;
            else
               l->mask_slot = k;
         }
      }
   }
   state->vs_common_dwords = vs.num_textures
                                ? g9p_tex_sampler(G9P_VS_TEX_BASE, vs.num_textures, vs.num_textures)
                                : 2 * vs.num_buffers;
   state->vs_block_dwords = state->vs_common_dwords;
   state->vs_uniform_dwords = 0;
   for (unsigned k = 0; k < vs.num_buffers; k++) {
      state->vs_buf_dwords[k] = vs.buffers[k].dwords;
      state->vs_uniform_dwords += vs.buffers[k].dwords;
   }
   if (state->vs_uniform_dwords)
      state->vs_common_dwords = g9p_vs_buf_base(vs.num_textures) + state->vs_uniform_dwords;
   for (unsigned i = 0; i < vs.num_textures; i++) {
      state->vs_textures[i].set = vs.textures[i].set;
      state->vs_textures[i].binding = vs.textures[i].binding;
      state->vs_textures[i].index = vs.textures[i].index;
      state->vs_textures[i].sampler_set = vs.textures[i].sampler_set;
      state->vs_textures[i].sampler_binding = vs.textures[i].sampler_binding;
      state->vs_textures[i].sampler_index = vs.textures[i].sampler_index;
      state->vs_textures[i].plane = vs.textures[i].plane;
   }

   result = pvr_gpu_upload_usc(device, vs.code, vs.code_size, 64, &state->vs_bo);
   if (result != VK_SUCCESS)
      goto out;
   for (unsigned v = 1; vs_views[1] && v < PVR_MAX_MULTIVIEW; v++) {
      result = pvr_gpu_upload_usc(device, vs_view[v].code, vs_view[v].code_size, 64,
                                  &state->vs_view_bo[v]);
      if (result != VK_SUCCESS)
         goto out;
   }
   result = pvr_gpu_upload_usc(device, fs.code, fs.code_size, 64, &state->fs_bo);
   if (result != VK_SUCCESS)
      goto out;

   state->num_varyings = vs.num_varyings;
   state->vs_outputs = vs.num_outputs;
   state->vs_point_size = point_size;
   state->uses_discard = fs.uses_discard;
   state->writes_depth = fs.writes_depth;
   if (getenv("G9P_PASSLOG"))
      fprintf(stderr, "g9p: pipeline %u: fbfetch %d native_blend %d discard %d depth %d coverage %d, fs %u regs, vs %u regs\n",
              state->id, fs.uses_fbfetch, fs.native_blend, fs.uses_discard, fs.writes_depth,
              fs.writes_coverage, fs.num_regs, vs.num_regs);
   state->uses_derivatives = fs.uses_derivatives;
   state->straight_samples = fs.straight_samples;
   state->writes_coverage = fs.writes_coverage;
   state->uses_fbfetch = fs.uses_fbfetch;
   state->punch_fbfetch = fs.punch_fbfetch;
   state->fs_output_words = fs.output_words;
   /*
    * Whole blocks of 4: 17 and 18 registers drew wrong values with the field
    * in VDM_STATE5 covering them, 20 did not (dEQP vertex shaders).
    */
   vs.num_regs = align(vs.num_regs, 4);
   state->vs_regs = vs.num_regs;
   state->num_buffers = vs.num_buffers;
   for (unsigned i = 0; i < vs.num_buffers; i++) {
      state->buffers[i].set = vs.buffers[i].set;
      state->buffers[i].binding = vs.buffers[i].binding;
   }

   /*
    * Vertex kick: temps q0 holds the vertex index (low half) and the
    * instance index (high half); one DOUTW each into r0 and r1 (Rogue
    * control: AO destination at bit 13, BSIZE 0 lower / 1 upper; the
    * `instanced` capture), then DOUTU (CC as iPadOS's)
    */
   {
      const uint32_t data[4] = { usc_offset(device, state->vs_bo), usc_temps(vs.num_regs),
                                 0, 0x80000000u | 1u << 13 | 1u };
      const uint32_t code[4] = {
         g9p_pds_dout(G9P_DOUTW, 0, G9P_PDS_TEMPS, 2, 0),
         g9p_pds_dout(G9P_DOUTW, 0, G9P_PDS_TEMPS, 3, 0),
         g9p_pds_dout(G9P_DOUTU, 0, G9P_PDS_DATA, 0, G9P_PDS_END | G9P_PDS_CC),
         g9p_pds_halt(),
      };

      result = pvr_gpu_upload_pds(device, data, ARRAY_SIZE(data), 16, code,
                                  ARRAY_SIZE(code), 16, 64, &state->vs_kick);
      if (result != VK_SUCCESS)
         goto out;
   }
   /*
    * Multiview: a vertex kick per view, each with that view's program (the view index a
    * constant in it, g9p_view_index_constant()); view 0's is the pipeline's own program.
    * Kick data beyond four dwords hangs the geometry job, so the kick cannot carry it.
    */
   state->uses_view_index = vs_views[1] != NULL;
   for (unsigned v = 0; state->uses_view_index && v < PVR_MAX_MULTIVIEW; v++) {
      const struct pvr_suballoc_bo *bo = v ? state->vs_view_bo[v] : state->vs_bo;
      const uint32_t data[4] = { usc_offset(device, bo), usc_temps(vs.num_regs),
                                 0, 0x80000000u | 1u << 13 | 1u };
      const uint32_t code[4] = {
         g9p_pds_dout(G9P_DOUTW, 0, G9P_PDS_TEMPS, 2, 0),
         g9p_pds_dout(G9P_DOUTW, 0, G9P_PDS_TEMPS, 3, 0),
         g9p_pds_dout(G9P_DOUTU, 0, G9P_PDS_DATA, 0, G9P_PDS_END | G9P_PDS_CC),
         g9p_pds_halt(),
      };

      result = pvr_gpu_upload_pds(device, data, ARRAY_SIZE(data), 16, code,
                                  ARRAY_SIZE(code), 16, 64, &state->vs_kick_views[v]);
      if (result != VK_SUCCESS)
         goto out;
   }
   result = upload_kick(device, state->fs_bo, fs.num_regs, 0, &state->fs_kick);
   if (result == VK_SUCCESS)
      result = upload_varyings(device, state, &fs);
   if (result == VK_SUCCESS && dumping()) {
      dump16("vs usc", usc_offset(device, state->vs_bo), vs.code, vs.code_size / 2);
      dump16("fs usc", usc_offset(device, state->fs_bo), fs.code, fs.code_size / 2);
      dump_pds("vs kick", &state->vs_kick);
      dump_pds("fs kick", &state->fs_kick);
      dump_pds("varyings", &state->varyings[0]);
   }

out:
   ralloc_free(mem_ctx);
   return result;
}

VkResult
PVR_PER_ARCH(g9p_graphics_pipeline_compile)(struct pvr_device *device,
                                            const VkGraphicsPipelineCreateInfo *create_info,
                                            struct pvr_graphics_pipeline *pipeline,
                                            const struct vk_graphics_pipeline_state *vk_state)
{
   struct pvr_g9p_graphics_state *state = &pipeline->g9p;
   bool has_cube = false;
   const int64_t t0 = os_time_get_nano();

   if (getenv("G9P_PIPELOG"))
      fprintf(stderr, "g9p: pipeline start %p\n", (void *)pipeline);
   VkResult result = g9p_compile_state(device, create_info, pipeline, vk_state, state, false,
                                       false, &has_cube);

   if (getenv("G9P_PIPELOG"))
      fprintf(stderr, "g9p: pipeline %p id %u total %" PRId64 " us%s\n", (void *)pipeline, state->id,
              (os_time_get_nano() - t0) / 1000, result == VK_SUCCESS ? "" : " FAILED");

   if (result != VK_SUCCESS || !has_cube)
      return result;
   /* too much for the backend: the draws filter across faces, as seamless ones do */
   for (unsigned i = 0; i < 2; i++) {
      struct pvr_g9p_graphics_state **v = i ? &state->seamful_mag : &state->seamful;

      *v = calloc(1, sizeof(**v));
      if (!*v)
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      if (g9p_compile_state(device, create_info, pipeline, vk_state, *v, true, i,
                            &has_cube) != VK_SUCCESS) {
         free(*v);
         *v = NULL;
      }
   }
   return VK_SUCCESS;
}

static void
g9p_state_destroy(struct pvr_g9p_graphics_state *state)
{
   for (unsigned i = 0; i < ARRAY_SIZE(state->varyings); i++) {
      if (state->varyings[i].pvr_bo)
         pvr_bo_suballoc_free(state->varyings[i].pvr_bo);
   }
   if (state->fs_kick.pvr_bo)
      pvr_bo_suballoc_free(state->fs_kick.pvr_bo);
   if (state->vs_kick.pvr_bo)
      pvr_bo_suballoc_free(state->vs_kick.pvr_bo);
   for (unsigned v = 0; v < PVR_MAX_MULTIVIEW; v++) {
      if (state->vs_kick_views[v].pvr_bo)
         pvr_bo_suballoc_free(state->vs_kick_views[v].pvr_bo);
      if (state->vs_view_bo[v])
         pvr_bo_suballoc_free(state->vs_view_bo[v]);
   }
   pvr_bo_suballoc_free(state->fs_bo);
   for (unsigned g = 1; g < ARRAY_SIZE(state->fs_group_bo); g++) {
      if (state->fs_group_kick[g].pvr_bo)
         pvr_bo_suballoc_free(state->fs_group_kick[g].pvr_bo);
      if (state->fs_group_bo[g])
         pvr_bo_suballoc_free(state->fs_group_bo[g]);
   }
   pvr_bo_suballoc_free(state->vs_bo);
}

void
PVR_PER_ARCH(g9p_graphics_pipeline_destroy)(struct pvr_graphics_pipeline *pipeline)
{
   if (pipeline->g9p.seamful) {
      g9p_state_destroy(pipeline->g9p.seamful);
      free(pipeline->g9p.seamful);
   }
   if (pipeline->g9p.seamful_mag) {
      g9p_state_destroy(pipeline->g9p.seamful_mag);
      free(pipeline->g9p.seamful_mag);
   }
   g9p_state_destroy(&pipeline->g9p);
}

/* --- Draws ---------------------------------------------------------------- */

static void
emit_words(struct pvr_csb *csb, const uint32_t *w, unsigned n)
{
   uint32_t *dst = pvr_arch_csb_alloc_dwords(csb, n);

   if (dst)
      memcpy(dst, w, 4 * n);
   dump32("vdm", 0, w, n);
}

/* PPP_STATE: word count and address bits 39:32, then bits 31:2 */
static void
emit_ppp(struct pvr_csb *csb, uint64_t addr, unsigned words)
{
   const uint32_t w[2] = { words << 8 | (uint32_t)(addr >> 32), (uint32_t)addr };

   emit_words(csb, w, 2);
}

static unsigned
hw_topology(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return 0;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return 1;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return 3;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return 9;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return 11;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   default:
      return 6;
   }
}

static VkResult upload_buffer_addrs(struct pvr_cmd_buffer *cmd_buffer, unsigned n,
                                    const unsigned (*sets)[2],
                                    enum pvr_stage_allocation stage, uint64_t *addr_out,
                                    uint8_t **map);
static VkResult buffer_addrs(struct pvr_cmd_buffer *cmd_buffer, unsigned n,
                             const unsigned (*sets)[2], enum pvr_stage_allocation stage,
                             uint64_t *addrs);

/*
 * The texture state of a cube view sampled as a 2D array per face
 * (g9p_lower_cubes_seamful()): layout 3, six layers at bit 111
 */
static VkResult
seamful_tex_state(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_descriptor_set *set,
                  unsigned offset, uint64_t *addr)
{
   const uint32_t *d = (const uint32_t *)((const uint8_t *)set->mapping + offset);
   uint32_t w[4] = { d[0], d[1], d[2], d[3] };
   struct pvr_suballoc_bo *bo;
   VkResult result;

   if ((w[0] & 7) != 6)
      return VK_SUCCESS;
   w[0] = (w[0] & ~7u) | 3;
   w[3] |= 5u << 15;
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, w, sizeof(w), &bo);
   if (result == VK_SUCCESS)
      *addr = bo->dev_addr.addr;
   return result;
}

/* Bit 63 of the sampler word, which the hardware ignores: g9p_pack_sampler() */
#define G9P_SAMPLER_SEAMFUL BITFIELD64_BIT(63)

/*
 * The set and byte offset of a texture slot's sampler word: after the image in a combined
 * image sampler's descriptor, or at the start of a separate sampler's (vk_meta's blits
 * sample a sampled image with one; read after the image, a linear blit sampled nearest)
 */
static const struct pvr_descriptor_set *
tex_sampler_at(const struct pvr_descriptor_state *desc, unsigned set_idx, unsigned binding,
               unsigned index, int sampler_set, int sampler_binding, unsigned sampler_index,
               unsigned *offset)
{
   const bool separate = sampler_binding >= 0;
   const struct pvr_descriptor_set *set = desc->sets[separate ? (unsigned)sampler_set : set_idx];

   if (!set)
      return NULL;

   const struct pvr_descriptor_set_layout_binding *b =
      &set->layout->bindings[separate ? (unsigned)sampler_binding : binding];

   *offset = separate ? b->offset + sampler_index * b->stride
                      : b->offset + index * b->stride + sizeof(struct pvr_image_descriptor);
   return set;
}

/*
 * A texture slot's words for a common store: the image's state and its sampler word, from the
 * bound descriptor sets (as the vertex shader's block takes them); zero when unbound. Compute
 * dispatches copy them to G9P_CS_TEX_BASE.
 */
void
PVR_PER_ARCH(g9p_texture_words)(const struct pvr_descriptor_state *desc, unsigned set_idx,
                                unsigned binding, unsigned index, int sampler_set,
                                int sampler_binding, unsigned sampler_index, uint32_t state[4],
                                uint32_t sampler[2])
{
   const struct pvr_descriptor_set *set = desc->sets[set_idx];
   const struct pvr_descriptor_set *ss;
   unsigned so = 0;

   memset(state, 0, 16);
   memset(sampler, 0, 8);
   if (set && set->mapping) {
      const struct pvr_descriptor_set_layout_binding *b = &set->layout->bindings[binding];

      memcpy(state, (const uint8_t *)set->mapping + b->offset + index * b->stride, 16);
   }
   /* texel fetches: the caller supplies the sampler (no sampler descriptor to read) */
   if (sampler_binding == G9P_FETCH_SAMPLER)
      return;
   ss = tex_sampler_at(desc, set_idx, binding, index, sampler_set, sampler_binding, sampler_index,
                       &so);
   if (ss && ss->mapping)
      memcpy(sampler, (const uint8_t *)ss->mapping + so, 8);
}

/*
 * Where a combined image sampler descriptor keeps a plane's texture state: plane 0's is the
 * image's own, plane 1's of a YCbCr view the sampler's gather words, which G9P doesn't use
 * (pvr_arch_descriptor_set.c write_image_sampler())
 */
static inline unsigned
g9p_plane_state_offset(unsigned plane)
{
   return plane ? offsetof(struct pvr_combined_image_sampler_descriptor, sampler.gather_words) : 0;
}

#define TEX_SAMPLER_AT(desc, tex, offset)                                                  \
   tex_sampler_at(desc, (tex).set, (tex).binding, (tex).index, (tex).sampler_set,         \
                  (tex).sampler_binding, (tex).sampler_index, offset)

static bool
tex_wants_seamful(const struct pvr_descriptor_state *desc, unsigned set_idx, unsigned binding,
                  unsigned index, const struct pvr_descriptor_set *sampler_set,
                  unsigned sampler_offset, bool *mag_at_half)
{
   const struct pvr_descriptor_set *set = desc->sets[set_idx];

   if (!set || !set->mapping || !sampler_set || !sampler_set->mapping)
      return false;

   const struct pvr_descriptor_set_layout_binding *b = &set->layout->bindings[binding];
   const uint8_t *d = (const uint8_t *)set->mapping + b->offset + index * b->stride;
   uint64_t sampler;

   memcpy(&sampler, (const uint8_t *)sampler_set->mapping + sampler_offset, sizeof(sampler));
   if ((*(const uint32_t *)d & 7) != 6 || !(sampler & G9P_SAMPLER_SEAMFUL))
      return false;
   /*
    * g9p_pack_sampler(): magnification linear, minification nearest, mipmapped
    * (a maximum level above Zink's 0.25, which means no mipmaps)
    */
   if (mag_at_half && (sampler >> 23 & 1) && !(sampler >> 25 & 1) && (sampler >> 27 & 3) &&
       (sampler >> 10 & 0x3ff) > 16)
      *mag_at_half = true;
   return true;
}

static const struct pvr_g9p_graphics_state *
draw_state(const struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g9p_graphics_state *state)
{
   const struct pvr_descriptor_state *desc = &cmd_buffer->state.gfx_desc_state;
   bool seamful = false, mag = false;

   if (!state->seamful)
      return state;
   for (unsigned t = 0; t < state->num_textures; t++) {
      unsigned so = 0;
      const struct pvr_descriptor_set *ss = TEX_SAMPLER_AT(desc, state->textures[t], &so);

      seamful |= tex_wants_seamful(desc, state->textures[t].set, state->textures[t].binding,
                                   state->textures[t].index, ss, so, NULL);
   }
   for (unsigned t = 0; t < state->vs_num_textures; t++) {
      unsigned so = 0;
      const struct pvr_descriptor_set *ss = TEX_SAMPLER_AT(desc, state->vs_textures[t], &so);

      seamful |= tex_wants_seamful(desc, state->vs_textures[t].set, state->vs_textures[t].binding,
                                   state->vs_textures[t].index, ss, so, &mag);
   }
   return !seamful ? state : mag && state->seamful_mag ? state->seamful_mag : state->seamful;
}

/*
 * The fragment shader's common store, DMA'd per draw by the program
 * TEXUNICODEBASE points at (its data by UNIFORMDATABASE): the first dwords
 * of each buffer the shader reads (slot k at G9P_FS_BUF_BASE +
 * G9P_FS_BUF_DWORDS k) and, per texture t (RENDER.md "Textures in Mesa"),
 * the texture state (4 dwords from the descriptor, 4 zeros) at dword 16t and
 * the sampler (2 dwords) at 16t + 8.
 */
static VkResult
upload_textures(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g9p_graphics_state *state,
                struct pvr_pds_upload *up)
{
   const struct pvr_g9p_gfx_programs *p = &cmd_buffer->device->g9p.gfx;
   const struct pvr_descriptor_state *desc = &cmd_buffer->state.gfx_desc_state;
   uint64_t src[G9P_MAX_FS_RUNS + G9P_MAX_BUFFERS + 3 * G9P_MAX_TEXTURES];
   uint32_t ctrl[G9P_MAX_FS_RUNS + G9P_MAX_BUFFERS + 3 * G9P_MAX_TEXTURES];
   uint32_t data[3 * (G9P_MAX_FS_RUNS + G9P_MAX_BUFFERS + 3 * G9P_MAX_TEXTURES) + 4] = { 0 };
   uint32_t code[G9P_MAX_FS_RUNS + G9P_MAX_BUFFERS + 3 * G9P_MAX_TEXTURES + 1];
   unsigned n = 0, nc = 0;

   if (state->fs_num_buffers) {
      unsigned sets[G9P_MAX_BUFFERS][2];
      uint64_t addrs[G9P_MAX_BUFFERS];
      VkResult result;

      for (unsigned k = 0; k < state->fs_num_buffers; k++) {
         sets[k][0] = state->fs_buffers[k].set;
         sets[k][1] = state->fs_buffers[k].binding;
      }
      if (dumping())
         fprintf(stderr, "g9p: fs buffers of pipeline %u (%u dwords at set %u binding %u)\n",
                 state->id, state->fs_buffers[0].dwords, state->fs_buffers[0].set,
                 state->fs_buffers[0].binding);
      result = buffer_addrs(cmd_buffer, state->fs_num_buffers, sets,
                            PVR_STAGE_ALLOCATION_FRAGMENT, addrs);
      if (result != VK_SUCCESS)
         return result;
      unsigned next = g9p_fs_buf_base(state->num_textures);

      for (unsigned k = 0; k < state->num_fs_runs; k++) {
         if (!addrs[state->fs_runs[k].slot])
            continue;
         src[n] = addrs[state->fs_runs[k].slot] + 4 * state->fs_runs[k].first;
         ctrl[n++] = doutd_ctrl(state->fs_runs[k].dest, state->fs_runs[k].count, false);
      }
      for (unsigned k = 0; !state->num_fs_runs && k < state->fs_num_buffers; k++) {
         const unsigned base = next;

         next += state->fs_buffers[k].dwords;
         if (!state->fs_buffers[k].dwords || !addrs[k])
            continue;
         src[n] = addrs[k];
         ctrl[n++] = doutd_ctrl(base,
                                state->fs_buffers[k].dwords, false);
      }
   }

   /*
    * Texture states and samplers in one table, one DMA, leaving the PDS constant
    * register bank for the shader's uniform runs (g9p_compile_fragment()).
    */
   uint32_t table[10 * G9P_MAX_TEXTURES] = { 0 };
   /* or when their three DMAs each would take the program past its data (G9P_PDS_MAX_DMAS) */
   const bool use_table = state->num_textures >= G9P_FS_TEXTURE_TABLE_FROM ||
                          n + 3 * state->num_textures > G9P_PDS_MAX_DMAS;

   for (unsigned t = 0; t < state->num_textures; t++) {
      const struct pvr_descriptor_set *set = desc->sets[state->textures[t].set];
      uint64_t addr = 0;

      if (set) {
         const struct pvr_descriptor_set_layout_binding *b =
            &set->layout->bindings[state->textures[t].binding];
         const unsigned offset = b->offset + state->textures[t].index * b->stride +
                                 g9p_plane_state_offset(state->textures[t].plane);

         addr = set->dev_addr.addr + offset;
         if (set->mapping)
            dump32("texture descriptor", addr, (const uint32_t *)((uint8_t *)set->mapping + offset),
                   (sizeof(struct pvr_image_descriptor) + 8) / 4);
      }
      uint64_t state_addr = addr;

      if (set && state->is_seamful && set->mapping) {
         const struct pvr_descriptor_set_layout_binding *b =
            &set->layout->bindings[state->textures[t].binding];
         const VkResult r = seamful_tex_state(cmd_buffer, set,
                                              b->offset + state->textures[t].index * b->stride,
                                              &state_addr);

         if (r != VK_SUCCESS)
            return r;
      }
      if (use_table) {
         /* a descriptor pool's memory is mapped by its set, not listed for the CPU */
         if (set && set->mapping) {
            const struct pvr_descriptor_set_layout_binding *b =
               &set->layout->bindings[state->textures[t].binding];
            const uint8_t *d = (const uint8_t *)set->mapping + b->offset + state->textures[t].index * b->stride +
                               g9p_plane_state_offset(state->textures[t].plane);

            unsigned so = 0;
            const struct pvr_descriptor_set *ss = TEX_SAMPLER_AT(desc, state->textures[t], &so);

            memcpy(&table[g9p_tex_state(0, t)], d, 4 * 4);
            if (ss && ss->mapping)
               memcpy(&table[g9p_tex_sampler(0, state->num_textures, t)],
                      (const uint8_t *)ss->mapping + so, 2 * 4);
            /* a seamful draw's cube state: a 2D array of six layers (seamful_tex_state()) */
            if (state_addr != addr) {
               table[g9p_tex_state(0, t)] = (table[g9p_tex_state(0, t)] & ~7u) | 3;
               table[g9p_tex_state(0, t) + 3] |= 5u << 15;
            }
         }
         continue;
      }
      unsigned sampler_offset = 0;
      const struct pvr_descriptor_set *sampler_set =
         TEX_SAMPLER_AT(desc, state->textures[t], &sampler_offset);
      /* no set bound: the zeros, as the image's state comes from address 0 then */
      const uint64_t sampler_addr = sampler_set ? sampler_set->dev_addr.addr + sampler_offset
                                                : p->zeros->dev_addr.addr;

      for (unsigned k = 0; k < 3; k++) {
         src[n] = k == 0 ? state_addr : k == 1 ? p->zeros->dev_addr.addr : sampler_addr;
         ctrl[n++] = doutd_ctrl(k == 2 ? g9p_tex_sampler(0, state->num_textures, t)
                                       : g9p_tex_state(0, t) + 4 * k,
                                k == 2 ? 2 : 4, false);
      }
   }

   if (use_table) {
      struct pvr_suballoc_bo *table_bo;
      const VkResult r = pvr_arch_cmd_buffer_upload_general(cmd_buffer, table, 4 * g9p_fs_buf_base(state->num_textures),
                                                            &table_bo);

      if (r != VK_SUCCESS)
         return r;
      src[n] = table_bo->dev_addr.addr;
      ctrl[n++] = doutd_ctrl(0, g9p_fs_buf_base(state->num_textures), false);
   }

   /* a program needs a DMA: a zero dword when there is nothing to load */
   if (!n) {
      src[n] = p->zeros->dev_addr.addr;
      ctrl[n++] = doutd_ctrl(0, 1, false);
   }
   if (n > G9P_FS_MAX_DMAS)
      return g9p_error(cmd_buffer->device,
                       "G9P: fragment uniform program needs %u DMAs (maximum %u)",
                       n, G9P_FS_MAX_DMAS);

   if (n > G9P_PDS_MAX_DMAS)
      mesa_logw_once("G9P: a fragment shader's common store takes %u DMAs, over %u: the "
                     "fragment job will hang", n, G9P_PDS_MAX_DMAS);
   /* data: the source addresses, then the control words; one DOUTD each */
   ctrl[n - 1] |= BITFIELD_BIT(31);
   for (unsigned i = 0; i < n; i++) {
      data[2 * i] = src[i];
      data[2 * i + 1] = src[i] >> 32;
      data[2 * n + i] = ctrl[i];
      code[nc++] = g9p_pds_dout(G9P_DOUTD, i, G9P_PDS_DATA, 2 * n + i,
                                i + 1 == n ? G9P_PDS_END : 0);
   }
   code[nc++] = g9p_pds_halt();
   dump32("fs common store dma", 0, data, 3 * n);
   return pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ALIGN_POT(3 * n, 4), 16, code, nc,
                                         16, 64, up);
}

/*
 * The address of the buffer a descriptor set binding holds: read from the
 * descriptor (its address comes first) or, for dynamic buffers, the set's
 * dynamic buffer plus its bound offset
 */
static uint64_t
descriptor_buffer_addr(const struct pvr_descriptor_set *ds, unsigned slot_binding)
{
   const unsigned element = slot_binding >> G9P_BINDING_ELEMENT_SHIFT;
   const unsigned index = slot_binding & BITFIELD_MASK(G9P_BINDING_ELEMENT_SHIFT);
   const struct pvr_descriptor_set_layout_binding *b = &ds->layout->bindings[index];

   /* A set of another layout than the pipeline's: no buffer, not what lies past its bindings */
   if (index >= ds->layout->binding_count)
      return 0;
   if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
       b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
      const struct pvr_buffer_descriptor *d = &ds->dynamic_buffers[b->dynamic_buffer_idx + element];

      return d->addr + d->offset;
   }
   return ((const struct pvr_buffer_descriptor *)((const uint8_t *)ds->mapping + b->offset +
                                                  element * b->stride))
      ->addr;
}

/* The size of the buffer behind a descriptor (get_ssbo_size, get_ubo_size) */
static uint32_t
descriptor_buffer_size(const struct pvr_descriptor_set *ds, unsigned slot_binding)
{
   const unsigned element = slot_binding >> G9P_BINDING_ELEMENT_SHIFT;
   const unsigned index = slot_binding & BITFIELD_MASK(G9P_BINDING_ELEMENT_SHIFT);
   const struct pvr_descriptor_set_layout_binding *b = &ds->layout->bindings[index];

   if (index >= ds->layout->binding_count)
      return 0;
   if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
       b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
      return ds->dynamic_buffers[b->dynamic_buffer_idx + element].size;
   return ((const struct pvr_buffer_descriptor *)((const uint8_t *)ds->mapping + b->offset +
                                                  element * b->stride))
      ->size;
}

/*
 * Vertex fetch reads words from the buffer's address + index x stride + the
 * attribute's offset, and only the offset's bytes are handled in the shader. A
 * binding with an address or stride that is not a multiple of 4 draws from a
 * copy with a stride that is: the stride reported for it here. Room for the
 * widest attribute, which may reach past a small stride (GL's byte vec4 of
 * stride 2).
 */
static uint32_t
realigned_stride(uint32_t stride)
{
   return stride ? align(MAX2(stride, 16), 4) : 0;
}

static bool
binding_needs_copy(const struct pvr_vertex_binding *vb, uint32_t stride)
{
   return vb->buffer && (((vb->buffer->dev_addr.addr + vb->offset) | stride) & 3);
}

/*
 * The copy reads the buffer when the job is submitted: a transfer recorded
 * before the draw (they run on the CPU at submission) may be what fills it.
 */
/* struct g9p_realign: pvr_g9p.h (G5P's draws queue them too) */

/*
 * An indirect draw's words from its arguments: the index list's address
 * from firstIndex, the counts (indices past the index buffer not drawn, as
 * a direct draw), the first vertex or vertex offset, and the first
 * instance. A draw of no instances gets a count of 0, which draws nothing
 * (measured, points too).
 */
static void
patch_indirect(const struct g9p_indirect *p)
{
   uint32_t count, instances, offset, first_instance;
   uint32_t *w = p->words;

   if (!w)
      return;
   if (p->indexed) {
      VkDrawIndexedIndirectCommand c;

      memcpy(&c, p->args, sizeof(c));
      const uint64_t in_buffer = (p->index_end - p->index_addr) / p->index_size;
      const uint64_t addr = p->index_addr + (uint64_t)c.firstIndex * p->index_size;

      count = c.firstIndex < in_buffer ? MIN2(c.indexCount, in_buffer - c.firstIndex) : 0;
      instances = c.instanceCount;
      offset = c.vertexOffset;
      first_instance = c.firstInstance;
      w[0] = (w[0] & ~0xffu) | (uint32_t)(addr >> 32);
      w[1] = (uint32_t)addr;
      w += 2;
   } else {
      VkDrawIndirectCommand c;

      memcpy(&c, p->args, sizeof(c));
      count = c.vertexCount;
      instances = c.instanceCount;
      offset = c.firstVertex;
      first_instance = c.firstInstance;
      w += 1;
   }
   if (!instances)
      count = 0;
   w[0] = count;
   w[1] = MAX2(instances, 1) - 1;
   w[2] = offset;
   if (p->first_instance)
      *p->first_instance = first_instance;
}

void
PVR_PER_ARCH(g9p_patch_indirect_draws)(struct pvr_sub_cmd_gfx *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->g9p_indirects, struct g9p_indirect, p)
      patch_indirect(p);
}

/* As g9p_realign_needs_wait(): arguments a GPU job before may have written */
bool
PVR_PER_ARCH(g9p_indirect_needs_wait)(const struct pvr_sub_cmd_gfx *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->g9p_indirects, struct g9p_indirect, p) {
      if (p->buffer && p->buffer->g9p_gpu_written)
         return true;
   }
   return false;
}

static void
realign_copy(const struct g9p_realign *r)
{
   for (uint64_t i = 0; i < r->count; i++) {
      const uint64_t at = i * r->stride;

      if (at < r->size)
         memcpy(r->dst + i * r->new_stride, r->src + at,
                MIN2(MAX2(r->new_stride, 16), r->size - at));
   }
}

void
PVR_PER_ARCH(g9p_realign_vertex_bindings)(struct pvr_sub_cmd_gfx *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->g9p_realigns, struct g9p_realign, r)
      realign_copy(r);
}

/*
 * Whether the copies must wait for the jobs before: host writes are visible at
 * submission and buffer transfers run on the CPU in order before this job, so
 * only a source the GPU itself can write needs it. The buffer's flag is read
 * here, at submission, not only when the draw was recorded: a storage or
 * transform feedback binding recorded after the draw, in a command buffer
 * submitted before this one, sets it in between.
 */
bool
PVR_PER_ARCH(g9p_realign_needs_wait)(const struct pvr_sub_cmd_gfx *sub_cmd)
{
   util_dynarray_foreach (&sub_cmd->g9p_realigns, struct g9p_realign, r) {
      if (r->gpu_written || (r->buffer && r->buffer->g9p_gpu_written))
         return true;
   }
   return false;
}

static VkResult
realign_vertex_binding(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_vertex_binding *vb,
                       uint32_t stride, uint64_t *addr)
{
   const uint8_t *src =
      (const uint8_t *)PVR_PER_ARCH(g9p_cpu_addr)(cmd_buffer->device,
                                                  vb->buffer->dev_addr.addr + vb->offset);
   const uint32_t new_stride = realigned_stride(stride);
   const uint64_t size = vb->size == VK_WHOLE_SIZE ? vb->buffer->vk.size - vb->offset : vb->size;
   const uint64_t count = stride ? size / stride + 1 : 1;
   const uint64_t copy_size = MAX2(new_stride, 16) * count;
   struct pvr_suballoc_bo *bo;
   uint8_t *dst;
   VkResult result;

   if (!src)
      return VK_SUCCESS; /* not mapped: as it is */
   if (g9p_env()->waitlog)
      fprintf(stderr, "g9p: realign addr 0x%" PRIx64 " stride %u size %" PRIu64 " copy %" PRIu64 "\n",
              vb->buffer->dev_addr.addr + vb->offset, stride, size, copy_size);
   dst = calloc(1, copy_size);
   if (!dst)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, dst, copy_size, &bo);
   free(dst);
   if (result != VK_SUCCESS)
      return result;
   *addr = bo->dev_addr.addr;

   const struct g9p_realign r = {
      .src = src,
      .dst = pvr_bo_suballoc_get_map_addr(bo),
      .size = size,
      .count = count,
      .stride = stride,
      .new_stride = new_stride,
      .gpu_written = vb->buffer->g9p_gpu_written || g9p_env()->realign_wait,
      .buffer = vb->buffer,
   };

   /* a secondary's render joins its primary's job: no list of its own there */
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY)
      realign_copy(&r);
   else
      util_dynarray_append_typed(&cmd_buffer->state.current_sub_cmd->gfx.g9p_realigns,
                                 struct g9p_realign, r);
   return VK_SUCCESS;
}

/*
 * The last element of vertex binding @binding whose attributes all lie in
 * the bound range, which the vertex shader clamps its element to (0 when
 * not even the first does: the fetch stays at the binding's start)
 */
static uint32_t
vertex_binding_last(const struct pvr_cmd_buffer *cmd_buffer, unsigned binding, uint32_t stride)
{
   const struct pvr_vertex_binding *vb = &cmd_buffer->state.vertex_bindings[binding];
   const struct pvr_graphics_pipeline *pipeline = cmd_buffer->state.gfx_pipeline;
   const uint64_t end = pipeline ? pipeline->g9p.vertex_binding_end[binding] : 0;
   uint64_t size;

   if (!vb->buffer || !stride)
      return 0;
   size = vb->size == VK_WHOLE_SIZE ? vb->buffer->vk.size - vb->offset : vb->size;
   if (size < end)
      return 0;
   return MIN2((size - end) / stride, UINT32_MAX);
}

/*
 * The addresses of a stage's buffers by common-store slot (vertex buffers
 * and strides, push constants, the viewport, descriptor set buffers)
 */
static VkResult
buffer_addrs(struct pvr_cmd_buffer *cmd_buffer, unsigned n, const unsigned (*sets)[2],
             enum pvr_stage_allocation stage, uint64_t *addrs)
{
   struct pvr_cmd_buffer_state *cs = &cmd_buffer->state;
   VkResult result;

   memset(addrs, 0, n * sizeof(*addrs));
   for (unsigned k = 0; k < n; k++) {
      const unsigned set = sets[k][0], binding = sets[k][1];

      if (set == G9P_VERTEX_BUFFERS) {
         const struct pvr_vertex_binding *vb = &cs->vertex_bindings[binding];

         if (vb->buffer)
            addrs[k] = vb->buffer->dev_addr.addr + vb->offset;
         if (binding_needs_copy(vb, cmd_buffer->vk.dynamic_graphics_state.vi_binding_strides[binding])) {
            result = realign_vertex_binding(
               cmd_buffer, vb, cmd_buffer->vk.dynamic_graphics_state.vi_binding_strides[binding],
               &addrs[k]);
            if (result != VK_SUCCESS)
               return result;
         }
         if (vb->buffer && dumping()) {
            const uint32_t *v = (const uint32_t *)PVR_PER_ARCH(g9p_cpu_addr)(cmd_buffer->device,
                                                                            addrs[k]);

            if (v)
               dump32("vertex buffer", addrs[k], v, 16);
         }
      } else if (set == G9P_VERTEX_STRIDES) {
         const uint32_t stride = cmd_buffer->vk.dynamic_graphics_state.vi_binding_strides[binding];

         addrs[k] = binding_needs_copy(&cs->vertex_bindings[binding], stride)
                       ? realigned_stride(stride)
                       : stride;
         addrs[k] |= (uint64_t)vertex_binding_last(cmd_buffer, binding, stride) << 32;
      } else if (set == G9P_PUSH_CONSTANTS) {
         struct pvr_push_constants *pc = &cs->push_consts[stage];

         if (pc->dirty || !pc->dev_addr.addr) {
            struct pvr_suballoc_bo *pbo;

            result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, pc->data,
                                                        MAX2(pc->bytes_updated, 4), &pbo);
            if (result != VK_SUCCESS)
               return result;
            pc->dev_addr = pbo->dev_addr;
            pc->dirty = false;
         }
         addrs[k] = pc->dev_addr.addr;
      } else if (set == G9P_BLEND_CONSTANTS) {
         struct pvr_suballoc_bo *bbo;

         result = pvr_arch_cmd_buffer_upload_general(
            cmd_buffer, cmd_buffer->vk.dynamic_graphics_state.cb.blend_constants,
            4 * sizeof(float), &bbo);
         if (result != VK_SUCCESS)
            return result;
         addrs[k] = bbo->dev_addr.addr;
      } else if (set == G9P_OVERFLOW_TARGETS) {
         const struct pvr_render_pass_info *info = &cs->render_pass_info;
         const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);
         const int surface = g9p_colour_surface(hw, binding);
         const struct pvr_image_view *v = info->attachments[hw->eot_surfaces[surface >= 0 ? surface : binding].attachment_idx];
         const struct pvr_image *im = pvr_image_view_get_image(v);
         const struct pvr_image_plane *pl = pvr_single_plane_const(im);
         const uint64_t addr = pvr_image_addr(im).addr + pl->offset + pl->mip_levels[v->vk.base_mip_level].offset +
                               v->vk.base_array_layer * pl->layer_size;
         const uint32_t block[3] = { addr, addr >> 32, pl->mip_levels[v->vk.base_mip_level].pitch };
         struct pvr_suballoc_bo *obo;

         if (im->memlayout != PVR_MEMLAYOUT_LINEAR)
            mesa_logw_once("G9P: a target past what a pixel holds must be linear");
         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, block, sizeof(block), &obo);
         if (result != VK_SUCCESS)
            return result;
         addrs[k] = obo->dev_addr.addr;
      } else if (set == G9P_COVERAGE) {
         const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
         const uint32_t block[2] = { dyn->ms.sample_mask, dyn->ms.alpha_to_coverage_enable };
         struct pvr_suballoc_bo *cbo;

         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, block, sizeof(block), &cbo);
         if (result != VK_SUCCESS)
            return result;
         addrs[k] = cbo->dev_addr.addr;
      } else if (set == G9P_DRAW_PARAMS) {
         addrs[k] = cs->draw_state.base_instance;
      } else if (set == G9P_FRONT_FACE) {
         const uint32_t cw = cmd_buffer->vk.dynamic_graphics_state.rs.front_face ==
                                   VK_FRONT_FACE_CLOCKWISE
                                ? ~0u
                                : 0;
         struct pvr_suballoc_bo *fbo;

         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, &cw, sizeof(cw), &fbo);
         if (result != VK_SUCCESS)
            return result;
         addrs[k] = fbo->dev_addr.addr;
      } else if (set == G9P_XFB) {
         /* filled after the upload (g9p_cmd_draw()) */
      } else if (set == G9P_VIEWPORT) {
         /* scale/offset x, y, z of viewport 0 (gl_FragCoord's varying) */
         const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
         const VkViewport *vp = &dyn->vp.viewports[0];
         const float v[8] = { vp->width / 2, vp->x + vp->width / 2, vp->height / 2,
                              vp->y + vp->height / 2, vp->maxDepth - vp->minDepth,
                              vp->minDepth, 0, 0 };
         struct pvr_suballoc_bo *vbo;

         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, v, sizeof(v), &vbo);
         if (result != VK_SUCCESS)
            return result;
         addrs[k] = vbo->dev_addr.addr;
      } else if (binding & G9P_BINDING_ADDR) {
         /*
          * A fragment shader's load at a dynamic offset: a two-dword "buffer" holding the
          * binding's address, which the shader loads through (g9p_compile.c emit_mem())
          */
         const struct pvr_descriptor_set *ds = cs->gfx_desc_state.sets[set];
         uint64_t addr = 0;
         struct pvr_suballoc_bo *abo;

         if (ds && ds->layout)
            addr = descriptor_buffer_addr(ds, binding & ~G9P_BINDING_ADDR);
         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, &addr, sizeof(addr), &abo);
         if (result != VK_SUCCESS)
            return result;
         addrs[k] = abo->dev_addr.addr;
      } else if (binding & G9P_BINDING_SIZE) {
         /*
          * get_ssbo_size in a vertex or fragment shader: a one-dword "buffer" with the
          * binding's range, which the shader reads as dword 0 (g9p_compile.c)
          */
         const struct pvr_descriptor_set *ds = cs->gfx_desc_state.sets[set];
         const unsigned b = binding & BITFIELD_MASK(G9P_BINDING_ELEMENT_SHIFT);
         const unsigned element = (binding & ~G9P_BINDING_SIZE) >> G9P_BINDING_ELEMENT_SHIFT;
         uint32_t size[2] = { 0, 0 };
         struct pvr_suballoc_bo *sbo;

         if (ds && ds->layout && b < ds->layout->binding_count) {
            const struct pvr_descriptor_set_layout_binding *lb = &ds->layout->bindings[b];
            bool dynamic;

            if (!pvr_descriptor_set_dynamic_slot(ds, b, element, true, size, &dynamic))
               size[0] = 0;
            else if (!dynamic && ds->mapping)
               size[0] = ((const struct pvr_buffer_descriptor *)((const uint8_t *)ds->mapping +
                                                                 lb->offset +
                                                                 element * lb->stride))
                            ->size;
         }
         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, size, sizeof(size), &sbo);
         if (result != VK_SUCCESS)
            return result;
         addrs[k] = sbo->dev_addr.addr;
      } else {
         const struct pvr_descriptor_set *ds = cs->gfx_desc_state.sets[set];

         if (ds && ds->layout && (binding & G9P_BINDING_SIZE))
            addrs[k] = descriptor_buffer_size(ds, binding & ~G9P_BINDING_SIZE);
         else if (ds && ds->layout)
            addrs[k] = descriptor_buffer_addr(ds, binding);
         if (addrs[k] && dumping()) {
            const uint32_t *v = (const uint32_t *)PVR_PER_ARCH(g9p_cpu_addr)(cmd_buffer->device,
                                                                            addrs[k]);

            /* G9P_DUMP_FULL: whole buffers (128 dwords), for replaying a draw */
            if (v)
               dump32(stage == PVR_STAGE_ALLOCATION_FRAGMENT ? "fs buffer" : "vs buffer",
                      addrs[k], v, g9p_env()->dump_full ? 128 : 16);
         }
      }
   }
   return VK_SUCCESS;
}

/*
 * The addresses of a stage's buffers by common-store slot, uploaded: the
 * DMA of the vertex shader's program copies them into the common store
 */
static VkResult
upload_buffer_addrs(struct pvr_cmd_buffer *cmd_buffer, unsigned n,
                    const unsigned (*sets)[2], enum pvr_stage_allocation stage,
                    uint64_t *addr_out, uint8_t **map)
{
   uint64_t addrs[G9P_MAX_BUFFERS];
   struct pvr_suballoc_bo *bo;
   VkResult result;

   result = buffer_addrs(cmd_buffer, n, sets, stage, addrs);
   if (result != VK_SUCCESS)
      return result;
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, addrs, MAX2(8 * n, 8), &bo);
   if (result != VK_SUCCESS)
      return result;
   dump32("buffer addresses", bo->dev_addr.addr, (const uint32_t *)addrs, 2 * n);
   *addr_out = bo->dev_addr.addr;
   if (map)
      *map = pvr_bo_suballoc_get_map_addr(bo);
   return VK_SUCCESS;
}

/* The vertex shader's common store: its buffer addresses, by the draw's DMA */
static VkResult
upload_vs_uniforms(struct pvr_cmd_buffer *cmd_buffer,
                   const struct pvr_g9p_graphics_state *state, struct pvr_pds_upload *dma,
                   uint8_t **block_map)
{
   unsigned sets[G9P_MAX_BUFFERS][2];
   uint32_t data[4];
   uint64_t addr, vs_addrs[G9P_MAX_BUFFERS] = { 0 };
   VkResult result;

   for (unsigned k = 0; k < state->num_buffers; k++) {
      sets[k][0] = state->buffers[k].set;
      sets[k][1] = state->buffers[k].binding;
   }
   if (state->vs_num_textures) {
      /* the common store in one block: the addresses, then the textures' words */
      const struct pvr_descriptor_state *desc = &cmd_buffer->state.gfx_desc_state;
      uint32_t block[G9P_VS_TEX_BASE + 10 * G9P_MAX_TEXTURES] = { 0 };
      uint64_t addrs[G9P_MAX_BUFFERS];
      struct pvr_suballoc_bo *bo;

      result = buffer_addrs(cmd_buffer, state->num_buffers, sets,
                            PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY, addrs);
      if (result != VK_SUCCESS)
         return result;
      memcpy(block, addrs, 8 * state->num_buffers);
      memcpy(vs_addrs, addrs, 8 * state->num_buffers);
      for (unsigned t = 0; t < state->vs_num_textures; t++) {
         const struct pvr_descriptor_set *set = desc->sets[state->vs_textures[t].set];

         if (set && set->mapping) {
            const struct pvr_descriptor_set_layout_binding *b =
               &set->layout->bindings[state->vs_textures[t].binding];
            const uint8_t *d = (const uint8_t *)set->mapping + b->offset +
                               state->vs_textures[t].index * b->stride;

            memcpy(&block[g9p_tex_state(G9P_VS_TEX_BASE, t)], d, 16);
            /* a cube sampled as a 2D array (seamful_tex_state()) */
            if (state->is_seamful && (block[g9p_tex_state(G9P_VS_TEX_BASE, t)] & 7) == 6) {
               block[g9p_tex_state(G9P_VS_TEX_BASE, t)] =
                  (block[g9p_tex_state(G9P_VS_TEX_BASE, t)] & ~7u) | 3;
               block[g9p_tex_state(G9P_VS_TEX_BASE, t) + 3] |= 5u << 15;
            }
            unsigned so = 0;
            const struct pvr_descriptor_set *ss = TEX_SAMPLER_AT(desc, state->vs_textures[t], &so);

            if (ss && ss->mapping)
               memcpy(&block[g9p_tex_sampler(G9P_VS_TEX_BASE, state->vs_num_textures, t)],
                      (const uint8_t *)ss->mapping + so, 8);
         }
      }
      result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, block,
                                                  4 * state->vs_block_dwords, &bo);
      if (result != VK_SUCCESS)
         return result;
      addr = bo->dev_addr.addr;
      *block_map = pvr_bo_suballoc_get_map_addr(bo);
   } else if (state->vs_uniform_dwords) {
      struct pvr_suballoc_bo *bo;

      result = buffer_addrs(cmd_buffer, state->num_buffers, sets,
                            PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY, vs_addrs);
      if (result != VK_SUCCESS)
         return result;
      result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, vs_addrs,
                                                  MAX2(8 * state->num_buffers, 8), &bo);
      if (result != VK_SUCCESS)
         return result;
      addr = bo->dev_addr.addr;
      *block_map = pvr_bo_suballoc_get_map_addr(bo);
   } else {
      result = upload_buffer_addrs(cmd_buffer, state->num_buffers, sets,
                                   PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY, &addr, block_map);
      if (result != VK_SUCCESS)
         return result;
   }
   if (!state->vs_uniform_dwords) {
      data[0] = addr;
      data[1] = addr >> 32;
      data[2] = doutd_ctrl(0, MAX2(state->vs_common_dwords, 2), true);
      data[3] = 0;
      return pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, NULL, 0,
                                            0, 64, dma);
   }

   /*
    * With uniform dwords: one DOUTD for the address block, then one per buffer copying its
    * first dwords to g9p_vs_buf_base() onwards, in a program of the draw's own (as the
    * fragment shader's, upload_textures())
    */
   uint64_t src[1 + G9P_MAX_BUFFERS + G9P_VS_BUF_DWORDS / 8];
   uint32_t ctrl[1 + G9P_MAX_BUFFERS + G9P_VS_BUF_DWORDS / 8];
   uint32_t pds_data[3 * (1 + G9P_MAX_BUFFERS + G9P_VS_BUF_DWORDS / 8) + 4] = { 0 };
   uint32_t code[2 + G9P_MAX_BUFFERS + G9P_VS_BUF_DWORDS / 8];
   unsigned n = 0, nc = 0, dest = g9p_vs_buf_base(state->vs_num_textures);

   src[n] = addr;
   ctrl[n++] = doutd_ctrl(0, MAX2(state->vs_block_dwords, 2), false);
   for (unsigned k = 0; k < state->num_buffers; k++) {
      if (!state->vs_buf_dwords[k])
         continue;
      /*
       * in chunks: one DOUTD of 129 dwords left the vertex uniforms wrong (dEQP ubo);
       * of 128 when 64 would take the program past its data (G9P_PDS_MAX_DMAS)
       */
      unsigned chunk = g9p_env()->vs_dma_chunk;

      if (chunk == 64) {
         unsigned need = 1;

         for (unsigned j = 0; j < state->num_buffers; j++)
            need += vs_addrs[j] ? DIV_ROUND_UP(state->vs_buf_dwords[j], 64) : 0;
         if (need > G9P_PDS_MAX_DMAS)
            chunk = 128;
      }

      for (unsigned d = 0; vs_addrs[k] && d < state->vs_buf_dwords[k]; d += chunk) {
         src[n] = vs_addrs[k] + 4 * d;
         ctrl[n++] = doutd_ctrl(dest + d, MIN2(chunk, state->vs_buf_dwords[k] - d), false);
      }
      dest += state->vs_buf_dwords[k];
   }
   if (n > G9P_PDS_MAX_DMAS)
      mesa_logw_once("G9P: a vertex shader's common store takes %u DMAs, over %u", n,
                     G9P_PDS_MAX_DMAS);
   ctrl[n - 1] |= BITFIELD_BIT(31);
   if (g9p_env()->vsu_log) {
      fprintf(stderr, "g9p: vs uniforms pipeline %u: %u buffers, block %u dwords:", state->id,
              state->num_buffers, state->vs_block_dwords);
      for (unsigned k = 0; k < state->num_buffers; k++)
         fprintf(stderr, " [%u set %x b %u: %u dw @%" PRIx64 "]", k, state->buffers[k].set,
                 state->buffers[k].binding, state->vs_buf_dwords[k], vs_addrs[k]);
      fprintf(stderr, "\n");
   }
   for (unsigned i = 0; i < n; i++) {
      pds_data[2 * i] = src[i];
      pds_data[2 * i + 1] = src[i] >> 32;
      pds_data[2 * n + i] = ctrl[i];
      code[nc++] = g9p_pds_dout(G9P_DOUTD, i, G9P_PDS_DATA, 2 * n + i,
                                i + 1 == n ? G9P_PDS_END : 0);
   }
   code[nc++] = g9p_pds_halt();
   return pvr_arch_cmd_buffer_upload_pds(cmd_buffer, pds_data, ALIGN_POT(3 * n, 4), 16, code, nc,
                                         16, 64, dma);
}

/*
 * What a draw's words need besides the pipeline state: the vertex shader's
 * common-store DMA, the fragment shader's uniform/texture program (or none)
 * and its common-store size in dwords, and the viewport
 */
struct g9p_draw_programs {
   const struct pvr_pds_upload *dma, *tex;
   unsigned fs_common_dwords;
   float vp[6]; /* a0 m0 a1 m1 a2 m2 */
   /* PPP control's cull mode (Rogue's CULLMODE) */
   unsigned cull;
   /* the draw's entry in the render's depth bias table, or -1 for none */
   int dbias;
   /* the draw's entry in the render's scissor table, or -1 for none */
   int scissor;
   /*
    * Region clip in 32-pixel tiles, inclusive (left, top, right, bottom):
    * the tiler bins the draw into these tiles only. All zero: the whole
    * render area.
    */
   uint32_t region[4];
   /* no pixels, the vertex shader only: transform feedback */
   bool discard;
   /* ISP words of a draw that sets its own (g9p_ds_clear()) */
   bool isp_set;
   uint32_t isp[5];
   /* the depth test (a depth attachment and the test enabled), its write and compare op */
   bool depth_test, depth_write;
   VkCompareOp depth_compare;
   /* an indirect draw: the vertex shader's G9P_DRAW_PARAMS slot, filled at submission */
   uint32_t *first_instance;
};

/*
 * A scissor table entry for the render (the scissor capture: {left << 16 |
 * right, top << 16 | bottom}, right and bottom exclusive), reusing the
 * previous one when equal; its index
 */
static int
scissor_index(struct pvr_cmd_buffer *cmd_buffer, VkRect2D r)
{
   struct util_dynarray *a = &cmd_buffer->scissor_array;
   const struct pvr_scissor_words w = {
      .w0 = (uint32_t)r.offset.x << 16 | (r.offset.x + r.extent.width),
      .w1 = (uint32_t)r.offset.y << 16 | (r.offset.y + r.extent.height),
   };
   const unsigned n = util_dynarray_num_elements(a, struct pvr_scissor_words);

   if (n && !memcmp(util_dynarray_element(a, struct pvr_scissor_words, n - 1), &w, sizeof(w)))
      return n - 1;
   util_dynarray_append_typed(a, struct pvr_scissor_words, w);
   return n;
}

/* The hardware render of the current subpass, NULL outside a render pass */
static const struct pvr_renderpass_hwsetup_render *
g9p_current_hw_render(const struct pvr_render_pass_info *info)
{
   if (info->dr_info)
      return &info->dr_info->hw_render;
   if (!info->pass)
      return NULL;

   const struct pvr_renderpass_hwsetup *setup = info->pass->hw_setup;

   return &setup->renders[setup->subpass_map[info->subpass_idx].render];
}

static unsigned
g9p_current_samples(const struct pvr_render_pass_info *info)
{
   const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);

   return hw ? hw->sample_count : 1;
}

static bool
g9p_is_line(VkPrimitiveTopology t)
{
   return t == VK_PRIMITIVE_TOPOLOGY_LINE_LIST || t == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
}

/* ISPA's object type (lines are not drawn as triangles) */
static uint32_t
g9p_isp_objtype(const struct vk_dynamic_graphics_state *dyn)
{
   if (dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST)
      return ROGUE_TA_OBJTYPE_SPRITE_01UV;
   return g9p_is_line(dyn->ia.primitive_topology) ? ROGUE_TA_OBJTYPE_LINE
                                                  : ROGUE_TA_OBJTYPE_TRIANGLE;
}

/* ISPA's line width: 4.4 fixed point, less one; 15 for anything but lines */
static uint32_t
g9p_isp_line_width(const struct vk_dynamic_graphics_state *dyn)
{
   uint32_t w;

   if (!g9p_is_line(dyn->ia.primitive_topology))
      return 15;
   w = util_unsigned_fixed(dyn->rs.line.width, 4);
   return MIN2((!!w) * (w - 1), ROGUE_TA_STATE_ISPA_POINTLINEWIDTH_SIZE_MAX);
}

/* A depth bias table entry for the render, reusing the previous one when equal; its index */
static int
depth_bias_index(struct pvr_cmd_buffer *cmd_buffer, VkFormat format)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
   struct util_dynarray *a = &cmd_buffer->depth_bias_array;
   float constant = dyn->rs.depth_bias.constant_factor;
   struct pvr_depth_bias_state b;
   unsigned n;

   /* The hardware's equation is the float one: a unorm format's r made from it */
   if (format == VK_FORMAT_D16_UNORM)
      constant *= 512.0f;
   b = (struct pvr_depth_bias_state){
      .constant_factor = constant,
      .slope_factor = dyn->rs.depth_bias.slope_factor,
      .clamp = dyn->rs.depth_bias.clamp,
   };
   n = util_dynarray_num_elements(a, struct pvr_depth_bias_state);
   if (n && !memcmp(util_dynarray_element(a, struct pvr_depth_bias_state, n - 1), &b, sizeof(b)))
      return n - 1;
   util_dynarray_append_typed(a, struct pvr_depth_bias_state, b);
   return n;
}

/*
 * A draw's ISP words with a stencil aspect: ISPCTL and the front and back
 * ISPA/ISPB (the A9 driver, Rogue's face setup in the
 * form Apple's A9 driver emits it)
 */
static void
g9p_ds_isp_words(const struct pvr_cmd_buffer *cmd_buffer, unsigned pass, bool scissor,
              bool no_colour, uint32_t w[5])
{
   const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);
   const VkFormat f = info->attachments[hw->ds_attach_idx]->vk.format;
   const VkImageAspectFlags aspects = (vk_format_has_depth(f) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                                      (vk_format_has_stencil(f) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
   struct vk_depth_stencil_state ds = dyn->ds;
   const struct vk_stencil_test_face_state *face[2] = { &ds.stencil.front, &ds.stencil.back };
   uint32_t a[2], b[2], t;
   bool stencil;

   vk_optimize_depth_stencil_state(&ds, aspects, true);
   stencil = ds.stencil.test_enable;
   for (unsigned i = 0; i < 2; i++) {
      pvr_csb_pack (&a[i], TA_STATE_ISPA, x) {
         x.objtype = g9p_isp_objtype(dyn);
         x.passtype = pass;
         x.dwritedisable = !ds.depth.write_enable;
         x.dfbztestenable = true;
         /* VkCompareOp and ROGUE_TA_CMPMODE share their numbering */
         x.dcmpmode = ds.depth.test_enable ? (uint32_t)ds.depth.compare_op
                                           : ROGUE_TA_CMPMODE_ALWAYS;
         x.pointlinewidth = g9p_isp_line_width(dyn);
         x.sref = stencil ? face[i]->reference : 0;
      }
      pvr_csb_pack (&b[i], TA_STATE_ISPB, x) {
         x.scmpmode = stencil ? (uint32_t)face[i]->op.compare : ROGUE_TA_CMPMODE_ALWAYS;
         if (stencil) {
            /* VkStencilOp and ROGUE_TA_ISPB_STENCILOP share their numbering */
            x.sop1 = face[i]->op.fail;
            x.sop2 = face[i]->op.depth_fail;
            x.sop3 = face[i]->op.pass;
            x.scmpmask = face[i]->compare_mask;
            x.swmask = face[i]->write_mask;
         }
      }
   }
   if (a[0] != a[1] || b[0] != b[1]) {
      if (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT) {
         a[1] = a[0], b[1] = b[0];
      } else if (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT) {
         a[0] = a[1], b[0] = b[1];
      } else if (dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE) {
         t = a[0], a[0] = a[1], a[1] = t;
         t = b[0], b[0] = b[1], b[1] = t;
      }
   }
   pvr_csb_pack (&w[0], TA_STATE_ISPCTL, c) {
      c.upass = no_colour ? 0 : 15;
      c.tagwritedisable = no_colour;
      c.bpres = stencil;
      c.two_sided = stencil;
      c.scenable = scissor;
      c.dbenable = !no_colour && dyn->rs.depth_bias.enable &&
                   g9p_isp_objtype(dyn) == ROGUE_TA_OBJTYPE_TRIANGLE;
   }
   w[1] = a[0], w[2] = b[0], w[3] = a[1], w[4] = b[1];
}

/*
 * The ISP pass type: 5 depth feedback for a shader's depth, 1 translucent for
 * tile reads (blending, colour masks), 4 punch-through for discards, else 0.
 * A shader's depth comes first: as translucent its depth is lost and the
 * draw's depth is 0 (comet's depth rebuild has a colour target with a write
 * mask of 0, which reads the tile).
 */
static unsigned
g9p_pass_type(const struct pvr_g9p_graphics_state *state)
{
   if (state->writes_depth)
      return 5u;
   if (state->uses_fbfetch && !state->writes_coverage &&
       !(state->punch_fbfetch && state->uses_discard))
      return 1u;
   return state->uses_discard ? 4u : 0u;
}

/*
 * A draw in a render whose attachment has a stencil aspect: its ISP words
 * replace the depth-only ones of emit_draw()
 */
static void
g9p_ds_draw_isp(const struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g9p_graphics_state *state,
             bool scissor, uint32_t *ppp_block)
{
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);
   const unsigned pass = g9p_pass_type(state);

   if (!hw || hw->ds_attach_idx == VK_ATTACHMENT_UNUSED ||
       !vk_format_has_stencil(info->attachments[hw->ds_attach_idx]->vk.format))
      return;
   g9p_ds_isp_words(cmd_buffer, pass, scissor, false, &ppp_block[1]);
   /* a shader's depth: bit 20 of the ISPA words off (iOS `fragdepth`) */
   if (state->writes_depth) {
      ppp_block[2] &= ~BITFIELD_BIT(20);
      ppp_block[4] &= ~BITFIELD_BIT(20);
   }
}

static VkResult g9p_ds_clear(struct pvr_cmd_buffer *cmd_buffer, const VkClearAttachment *att,
                             uint32_t rect_count, const VkClearRect *rects);
/*
 * The draw's transform feedback slots in its common store block. Not
 * capturing: every store goes to one scratch word. Capturing: the event fills
 * them when the job is submitted (the counters are only known then).
 */
static VkResult
xfb_draw(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g9p_graphics_state *state,
         const struct pvr_g9p_draw *draw, uint8_t *block, bool capturing)
{
   const struct g9p_xfb_layout *l = &state->xfb_layout;
   const VkPrimitiveTopology topology = cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology;
   VkResult result;

   g9p_xfb_put32(block + 8 * l->mask_slot, capturing ? ~0u : 0);
   if (capturing) {
      if (draw->indexed)
         return g9p_feature_error(cmd_buffer,
                          "G9P: transform feedback of an indexed draw");
      result = PVR_PER_ARCH(g9p_xfb_draw_check)(cmd_buffer, topology);
      if (result == VK_SUCCESS)
         result = PVR_PER_ARCH(g9p_xfb_draw)(cmd_buffer, l, block, draw->count, draw->instances,
                                             draw->offset, topology);
      return result;
   }

   /* room for a record's offsets (the mask leaves them) */
   const uint32_t zero[512] = { 0 };
   struct pvr_suballoc_bo *scratch;

   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, zero, sizeof(zero), &scratch);
   if (result != VK_SUCCESS)
      return result;
   for (unsigned b = 0; b < G9P_XFB_BUFFERS; b++) {
      if (l->buffers & BITFIELD_BIT(b))
         g9p_xfb_put64(block + 8 * l->slot[b], scratch->dev_addr.addr);
   }
   g9p_xfb_put32(block + 8 * l->num_vertices_slot, 1);
   return VK_SUCCESS;
}

static VkResult emit_draw(struct pvr_cmd_buffer *cmd_buffer,
                          const struct pvr_g9p_graphics_state *state,
                          const struct g9p_draw_programs *dp, const struct pvr_g9p_draw *draw,
                          VkPrimitiveTopology topology);

static VkResult g9p_cmd_draw_now(struct pvr_cmd_buffer *cmd_buffer,
                                 const struct pvr_g9p_draw *draw);

VkResult
PVR_PER_ARCH(g9p_cmd_draw)(struct pvr_cmd_buffer *cmd_buffer,
                           const struct pvr_g9p_draw *draw)
{
   /* a merged render that may have to split before this draw */
   pvr_arch_g9p_merge_check_draw(cmd_buffer,
                                 draw_state(cmd_buffer, &cmd_buffer->state.gfx_pipeline->g9p));
   return g9p_cmd_draw_now(cmd_buffer, draw);
}

static VkResult
g9p_cmd_draw_now(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g9p_draw *draw)
{
   struct pvr_cmd_buffer_state *cs = &cmd_buffer->state;
   const struct pvr_graphics_pipeline *pipeline = cs->gfx_pipeline;
   const struct pvr_g9p_graphics_state *state = draw_state(cmd_buffer, &pipeline->g9p);
   const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
   const struct pvr_render_pass_info *info = &cs->render_pass_info;
   const uint32_t width = info->render_area.offset.x + info->render_area.extent.width;
   const uint32_t height = info->render_area.offset.y + info->render_area.extent.height;
   struct pvr_pds_upload dma, tex = { 0 };
   struct g9p_draw_programs dp = { .dma = &dma };
   /* the capture's own common store block, and draws (below) */
   struct pvr_pds_upload capture_dma;
   struct g9p_draw_programs capture_dp;
   const bool capturing = state->has_xfb && PVR_PER_ARCH(g9p_xfb_capturing)(cmd_buffer);
   VkResult result;

   /*
    * A stencil load op clear: ISP_BGOBJVALS does not set stencil on the A10
    * (dEQP depth_stencil_clear.stencil, every value of its upper bits), so
    * the first draw of the render does it by a draw. Zero is what it holds.
    */
   {
      const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);

      if (!cs->render_pass_info.g9p_stencil_cleared && hw &&
          hw->ds_attach_idx != VK_ATTACHMENT_UNUSED &&
          hw->ds_attach_idx < info->clear_value_count &&
          hw->stencil_init == VK_ATTACHMENT_LOAD_OP_CLEAR &&
          vk_format_has_stencil(info->attachments[hw->ds_attach_idx]->vk.format) &&
          (info->clear_values[hw->ds_attach_idx].depthStencil.stencil & 0xff)) {
         const VkClearAttachment att = {
            .aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT,
            .clearValue = info->clear_values[hw->ds_attach_idx],
         };
         const VkClearRect rect = { .rect = info->render_area, .layerCount = 1 };

         cs->render_pass_info.g9p_stencil_cleared = true;
         result = g9p_ds_clear(cmd_buffer, &att, 1, &rect);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   /* the scissor (all of the render area without one), within the render area */
   {
      const VkRect2D *ra = &info->render_area;
      VkRect2D sc = dyn->vp.scissor_count ? dyn->vp.scissors[0] : *ra;
      int32_t x0 = MAX2(sc.offset.x, ra->offset.x), y0 = MAX2(sc.offset.y, ra->offset.y);
      int32_t x1 = MIN2((int64_t)sc.offset.x + sc.extent.width, (int64_t)width);
      int32_t y1 = MIN2((int64_t)sc.offset.y + sc.extent.height, (int64_t)height);

      /*
       * And within the viewport: the hardware clips only front and rear, and
       * geometry past a viewport smaller than the target must not draw there
       * (dEQP clipping.triangle_vertex)
       */
      if (dyn->vp.viewport_count) {
         const VkViewport *v = &dyn->vp.viewports[0];

         x0 = MAX2(x0, (int32_t)floorf(MIN2(v->x, v->x + v->width)));
         x1 = MIN2(x1, (int32_t)ceilf(MAX2(v->x, v->x + v->width)));
         y0 = MAX2(y0, (int32_t)floorf(MIN2(v->y, v->y + v->height)));
         y1 = MIN2(y1, (int32_t)ceilf(MAX2(v->y, v->y + v->height)));
      }

      if (x1 <= x0 || y1 <= y0 || dyn->rs.rasterizer_discard_enable) {
         /* nothing passes; the vertex stores of transform feedback still happen */
         if (!capturing)
            return VK_SUCCESS;
         dp.discard = true;
         x0 = ra->offset.x;
         y0 = ra->offset.y;
         x1 = width;
         y1 = height;
      }
      sc = (VkRect2D){ { x0, y0 }, { x1 - x0, y1 - y0 } };
      dp.scissor = scissor_index(cmd_buffer, sc);
      dp.region[0] = x0 / 32;
      dp.region[1] = y0 / 32;
      dp.region[2] = (x1 - 1) / 32;
      dp.region[3] = (y1 - 1) / 32;
   }
   if (result != VK_SUCCESS)
      return result;
   {
      struct pvr_render_job *job = &cs->current_sub_cmd->gfx.job;

      uint32_t *t = job->g9p_draws.tiles;

      if (job->g9p_draws.num_draws < ARRAY_SIZE(job->g9p_draws.pipelines))
         job->g9p_draws.pipelines[job->g9p_draws.num_draws] = state->id;
      /* G9P_DRAWLOG (debug): each draw's pipeline and counts */
      if (unlikely(getenv("G9P_DRAWLOG")))
         fprintf(stderr, "g9p: draw pipeline %u %s count %u instances %u%s topo %d tiles %u,%u-%u,%u\n",
                 state->id, draw->indexed ? "indexed" : "linear", draw->count, draw->instances,
                 draw->indirect ? " indirect" : "", (int)cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology,
                 dp.region[0], dp.region[1], dp.region[2], dp.region[3]);
      if (!job->g9p_draws.num_draws) {
         job->g9p_draws.render_area = info->render_area;
         memcpy(t, dp.region, sizeof(dp.region));
      } else {
         t[0] = MIN2(t[0], dp.region[0]);
         t[1] = MIN2(t[1], dp.region[1]);
         t[2] = MAX2(t[2], dp.region[2]);
         t[3] = MAX2(t[3], dp.region[3]);
      }
      job->g9p_draws.max_fs_words = MAX2(job->g9p_draws.max_fs_words, state->fs_output_words);
      job->g9p_draws.num_draws++;
   }

   if (cs->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY].dirty) {
      struct pvr_push_constants *pc = &cs->push_consts[PVR_STAGE_ALLOCATION_VERTEX_GEOMETRY];
      struct pvr_suballoc_bo *bo;

      result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, pc->data,
                                                  MAX2(pc->bytes_updated, 4), &bo);
      if (result != VK_SUCCESS)
         return result;
      pc->dev_addr = bo->dev_addr;
      pc->dirty = false;
   }
   uint8_t *vs_block;

   result = upload_vs_uniforms(cmd_buffer, state, &dma, &vs_block);
   if (result != VK_SUCCESS)
      return result;
   /* the addresses come first in the uploaded block, two dwords each */
   for (unsigned k = 0; draw->indirect && vs_block && k < state->num_buffers; k++) {
      if (state->buffers[k].set == G9P_DRAW_PARAMS)
         dp.first_instance = (uint32_t *)vs_block + 2 * k;
   }
   if (state->has_xfb) {
      result = xfb_draw(cmd_buffer, state, draw, vs_block, false);
      if (result != VK_SUCCESS)
         return result;
   }
   if (capturing) {
      result = upload_vs_uniforms(cmd_buffer, state, &capture_dma, &vs_block);
      if (result == VK_SUCCESS)
         result = xfb_draw(cmd_buffer, state, draw, vs_block, true);
      if (result != VK_SUCCESS)
         return result;
   }
   if (state->num_textures || state->fs_num_buffers) {
      result = upload_textures(cmd_buffer, state, &tex);
      if (result != VK_SUCCESS)
         return result;
      dp.tex = &tex;
      dp.fs_common_dwords = MAX2(state->fs_common_dwords,
                                 g9p_tex_sampler(0, state->num_textures, state->num_textures));
   }
   /* the viewport (a0 m0 a1 m1 a2 m2) */
   {
      const VkViewport *vp = &dyn->vp.viewports[0];
      const bool have_vp = dyn->vp.viewport_count > 0;
      const float w = have_vp ? vp->width : width, h = have_vp ? vp->height : height;
      const float x = have_vp ? vp->x : 0, y = have_vp ? vp->y : 0;
      const float zmin = have_vp ? vp->minDepth : 0, zmax = have_vp ? vp->maxDepth : 1;
      const float v[6] = { x + w / 2, w / 2, y + h / 2, h / 2, zmin, zmax - zmin };

      memcpy(dp.vp, v, sizeof(v));
   }
   /* culling, as upstream's PPP control: triangles only; both faces draw nothing */
   {
      const VkPrimitiveTopology t = dyn->ia.primitive_topology;
      const bool triangles = t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
                             t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                             t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;

      if (dyn->rs.cull_mode == VK_CULL_MODE_FRONT_AND_BACK && triangles) {
         if (!capturing)
            return VK_SUCCESS;
         dp.discard = true;
      }
      if (dyn->rs.cull_mode == VK_CULL_MODE_BACK_BIT || dyn->rs.cull_mode == VK_CULL_MODE_FRONT_BIT)
         dp.cull = (dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE) ^
                         (dyn->rs.cull_mode == VK_CULL_MODE_FRONT_BIT)
                      ? 1
                      : 2;
   }
   /* the depth test: only with a depth attachment (D32_SFLOAT, the decoded one) */
   {
      const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);
      const bool has_depth = hw && hw->ds_attach_idx != VK_ATTACHMENT_UNUSED &&
                             vk_format_has_depth(
                                info->attachments[hw->ds_attach_idx]->vk.format);

      dp.dbias = -1;
      if (has_depth && dyn->rs.depth_bias.enable &&
          g9p_isp_objtype(dyn) == ROGUE_TA_OBJTYPE_TRIANGLE)
         dp.dbias = depth_bias_index(cmd_buffer, info->attachments[hw->ds_attach_idx]->vk.format);
      dp.depth_test = has_depth && dyn->ds.depth.test_enable;
      dp.depth_write = dp.depth_test && dyn->ds.depth.write_enable;
      dp.depth_compare = dyn->ds.depth.compare_op;
   }
   /*
    * The stores take the first vertex of a geometry job right; the later ones
    * land at the right address with wrong data, also one point per draw (dEQP
    * transform_feedback, gpu a10/MESA.md "Transform feedback"). Open.
    */
   if (capturing) {
      capture_dp = dp;
      capture_dp.dma = &capture_dma;
      return emit_draw(cmd_buffer, state, &capture_dp, draw, dyn->ia.primitive_topology);
   }
   return emit_draw(cmd_buffer, state, &dp, draw, dyn->ia.primitive_topology);
}

/*
 * A draw's words in the control stream: VDM state (the vertex kick), the
 * vertex shader's common-store DMA, the PPP state blocks and INDEX_LIST
 */
/*
 * VDM_STATE5's MAX_INSTANCES (bits 25-29, 0 = 32): how many instances one
 * vertex task may hold. With too many for the shader's registers the task
 * never finishes and the geometry job hangs, sooner with more instances
 * (pvr-tri, 1000 instances x 300 renders, 3 runs each: 8 registers x 32 and
 * 14 x 4/8/16 pass, 14 x 32 hangs by render 17; iPadOS's 8-register shaders
 * keep 0). Kept at 256 register-instances, rounded down to an even count:
 * odd counts (9 for a 28-register shader) stalled the aquarium's geometry job
 * twice a run, even ones did not (a 20-register shader: 12, not 8; field
 * 38 -> 44 fps). Transform feedback keeps a power of two: its separate-buffer
 * captures hung the geometry job with 12 (dEQP transform_feedback.basic_types.
 * separate.*).
 */
static uint32_t
vs_max_instances(unsigned regs, bool xfb)
{
   const unsigned allocated = 2 * DIV_ROUND_UP(MAX2(regs, 8), 2);
   /*
    * At least 4: vertex shaders of 68 to 124 registers (2 here) drew wrong values or hung
    * the geometry job, and passed with 4 (dEQP indexing with homes, 2026-11-08)
    */
   /*
    * At least 8 for shaders of 34 to 64 registers (up to 512 register-instances,
    * beyond the bound above): comet-night-7's 61-register vertex shader (clustered
    * lights, 78 indirect draws a frame) took 214-234 ms of geometry a render with 4
    * and 114 ms with 8 (336 renders), and ran 5 browser runs and a 134 s soak with 8
    * without a hang (2026-12-03). The recorded stalls above were 32 instances or odd
    * counts.
    *
    * Not 16 for 25 to 64 registers: Chromium's WebGL Aquarium at 10000 fish (26-register
    * vertex shaders, about 29 fps) froze the whole SoC 50-140 s into the run three times out
    * of three with 16 and ran 300 s with 8 (2026-12-05). Nor full tasks (32 instances) for up
    * to 64 registers: a 14-register shader with 32 instances hangs the geometry job in
    * pvr-tri (448 register-instances), and a full-task build hung the geometry job three
    * times in one 8-tab Chromium soak.
    */
   const unsigned floor_n = allocated > 64 ? 4 : 8;
   const unsigned fit = MIN2(MAX2(256 / allocated, floor_n), 32);
   const struct g9p_draw_env *env = g9p_env();
   const unsigned n = env->has_vs_maxinst ? env->vs_maxinst
                      : xfb ? 1u << util_logbase2(fit)
                            : fit & ~1u;

   if (env->vs_reglog)
      fprintf(stderr, "g9p: vertex shader %u registers, %u instances\n", regs, n);

   return n >= 32 ? 0 : n;
}

/* The DOUTI program whose flat varyings take the draw's provoking vertex (as Rogue's) */
static const struct pvr_pds_upload *
varyings_for_draw(const struct pvr_cmd_buffer *cmd_buffer,
                  const struct pvr_g9p_graphics_state *state)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;

   if (!state->flat_varyings)
      return &state->varyings[0];
   if (dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
      return &state->varyings[2];
   if (dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)
      return &state->varyings[1];
   return &state->varyings[0];
}

static VkResult
emit_draw(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_g9p_graphics_state *state,
          const struct g9p_draw_programs *dp, const struct pvr_g9p_draw *draw,
          VkPrimitiveTopology topology)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_g9p_gfx_programs *p = &device->g9p.gfx;
   struct pvr_cmd_buffer_state *cs = &cmd_buffer->state;
   const struct pvr_render_pass_info *info = &cs->render_pass_info;
   const uint32_t width = info->render_area.offset.x + info->render_area.extent.width;
   const uint32_t height = info->render_area.offset.y + info->render_area.extent.height;
   const struct pvr_pds_upload *dma = dp->dma, *tex = dp->tex;
   struct pvr_csb *csb = &cs->current_sub_cmd->gfx.control_stream;

   /* What the render's depth/stencil store depends on; a clear draw writes both */
   cs->current_sub_cmd->gfx.modifies_depth |= dp->isp_set || dp->depth_write;
   cs->current_sub_cmd->gfx.modifies_stencil |= dp->isp_set || cmd_buffer->vk.dynamic_graphics_state.ds.stencil.test_enable;
   struct pvr_suballoc_bo *ppp_bo;
   uint32_t ppp[64], at = 0, blocks[12][2], nb = 0, pass;
   VkResult result;

   /*
    * PPP blocks, as iPadOS splits them (RENDER.md "Own programs"): each one
    * a header and its words, 16-byte aligned in one buffer
    */
#define PPP_BLOCK(...)                                                        \
   do {                                                                       \
      const uint32_t _w[] = { __VA_ARGS__ };                                  \
      blocks[nb][0] = at;                                                     \
      blocks[nb++][1] = ARRAY_SIZE(_w);                                       \
      memcpy(&ppp[at], _w, sizeof(_w));                                       \
      at += ALIGN_POT(ARRAY_SIZE(_w), 4);                                     \
   } while (0)

   /*
    * 0: varying words by class (g9p_gap_varyings()): f32_linear (perspective),
    * f32_flat, f32_npc (screen-linear)
    */
   {
      const unsigned persp = state->varying_classes ? MIN2(state->varying_persp_slots, state->num_varyings)
                                                    : state->num_varyings;
      const unsigned flat = state->varying_classes ? MIN2(state->varying_flat_slots, state->num_varyings - persp)
                                                   : 0;

      PPP_BLOCK(0x001c0000, 4 * persp | 4 * flat << 8 | 4 * (state->num_varyings - persp - flat) << 16,
                0, 0);
   }
   /*
    * 1: PDS state pointers 0-1: shader base, texture/uniform program,
    * SIZEINFO1 (uniform data in 16-byte units, varying sizes), SIZEINFO2
    * (the USC common store, 64-byte units), varying base
    */
   struct pvr_pds_upload fs_kick = state->fs_kick;

   if (g9p_current_samples(info) > 1) {
      result = g9p_kick_ms(cmd_buffer, &state->fs_kick, &fs_kick);
      if (result != VK_SUCCESS)
         return result;
   }
   /* the fragment kick's word, for the copies of a render of target groups */
   const unsigned fs_kick_at = at + 1;

   PPP_BLOCK(0xc0, fs_kick.data_offset, tex ? tex->code_offset : p->halt.code_offset,
             (tex ? MAX2(tex->data_size / 4, 1) : 1) << 23 |
                (state->num_varyings
                    ? state->varying_units << 10 | state->varying_coeffs << 4
                    : 0),
             DIV_ROUND_UP(4 * dp->fs_common_dwords, 64) << 23 |
                /*
                 * Triangle merging off for samples iterated straight to the sampler: their
                 * gradients come from the triangle's own plane, and a neighbour's has
                 * another when W varies (dEQP texture.mipmap.2d.projected, samplers). Computed
                 * coordinates and derivatives take their neighbours from helper pixels,
                 * which want merging (texture.units, shaders.derivate.*.texture). Rogue
                 * disables it for lines too.
                 */
                (state->straight_samples && !state->uses_derivatives ||
                       g9p_is_line(cmd_buffer->vk.dynamic_graphics_state.ia.primitive_topology)
                    ? BITFIELD_BIT(14)
                    : 0),
             state->num_varyings ? varyings_for_draw(cmd_buffer, state)->data_offset
                                 : p->halt.code_offset);
   /* 1b: PDS state pointer 3: the texture/buffer program's data */
   if (tex)
      PPP_BLOCK(0x200, tex->data_offset);
   /* 2: output selects: vertex size, rhw */
   PPP_BLOCK(0x00020000, state->vs_outputs << 24 | 0x00010000 |
                            (state->vs_point_size ? BITFIELD_BIT(18) : 0));
   /*
    * 3: ISP control and front/back words; pass type in
    * ISPA/BA bits 24-26: 1 translucent for shaders that read the tile
    * (blending, `blend` capture), else 4 punch-through for discarding
    * shaders (`discard` capture). The depth compare function is ISPA bits
    * 17-19 in VkCompareOp's order and bit 21 disables the depth write; with
    * a depth test the back words repeat the front ones and ISP_CTL bit 18
    * is clear (`depth` capture: compare less and write, 03c00000 00120f00
    * 0e000000 00120f00 0e000000). Without one: always, no write.
    */
   /* a shader's depth (iOS `fragdepth`): pass 5, and bit 20 of the ISPA words off */
   /* a written coverage with tile reads: punch-through, or the samples it drops are lost */
   pass = g9p_pass_type(state);
   const uint32_t obj = g9p_isp_objtype(&cmd_buffer->vk.dynamic_graphics_state) << 28 |
                        g9p_isp_line_width(&cmd_buffer->vk.dynamic_graphics_state) << 8;

   if (dp->depth_test) {
      const uint32_t a = (state->writes_depth ? 0 : 0x00100000) | obj | pass << 24 |
                         (uint32_t)dp->depth_compare << 17 |
                         (dp->depth_write ? 0 : BITFIELD_BIT(21));

      PPP_BLOCK(0x1f, 0x03c00000 | (dp->scissor >= 0 ? BITFIELD_BIT(16) : 0) |
                         (dp->dbias >= 0 ? BITFIELD_BIT(17) : 0), a, 0x0e000000, a,
                0x0e000000);
   } else {
      PPP_BLOCK(0x1f, 0x03c40000 | (dp->scissor >= 0 ? BITFIELD_BIT(16) : 0) |
                         (dp->dbias >= 0 ? BITFIELD_BIT(17) : 0),
                0x003e0000 | obj | pass << 24, 0x0e000000, 0x00100000 | obj | pass << 24,
                state->vs_point_size ? 0x0e000000 : 0);
   }
   if (dp->discard) {
      /*
       * Rasterizer discard: the vertex shader runs for its stores and no pixel
       * follows: tag write off, the colour-only form (Rogue's ISPCTL, PR #6)
       */
      uint32_t *isp = &ppp[blocks[nb - 1][0] + 1];

      isp[0] = 0x03c40000 | BITFIELD_BIT(21) | (dp->scissor >= 0 ? BITFIELD_BIT(16) : 0);
      isp[1] = 0x003e0000 | obj;
      isp[2] = 0x0e000000;
      isp[3] = 0x00100000 | obj;
      isp[4] = state->vs_point_size ? 0x0e000000 : 0;
   } else if (dp->isp_set)
      memcpy(&ppp[blocks[nb - 1][0] + 1], dp->isp, sizeof(dp->isp));
   else
      g9p_ds_draw_isp(cmd_buffer, state, dp->scissor >= 0, &ppp[blocks[nb - 1][0]]);
   /* Several samples: user pass 7 for every draw that shades */
   if (g9p_current_samples(info) > 1) {
      uint32_t *isp0 = &ppp[blocks[nb - 1][0] + 1];

      if (((*isp0 >> 22) & 0xf) == 0xf)
         *isp0 = (*isp0 & ~(0xfu << 22)) | 7u << 22;
   }
   /* An occlusion query counts draws; never the clears (isp_set). Target groups: in group 0. */
   const unsigned isp_at = blocks[nb - 1][0] + 1;
   const uint32_t isp_uncounted = ppp[isp_at];

   if (cmd_buffer->state.vis_test_enabled && !dp->isp_set && !dp->discard) {
      ppp[blocks[nb - 1][0] + 1] |= BITFIELD_BIT(15) | cmd_buffer->state.vis_reg;
   }
   /*
    * 4: region clip (32-pixel tiles, inclusive; mode OUTSIDE drops what lies
    * outside) and the viewport (a0 m0 a1 m1 a2 m2). The clip is the draw's
    * scissor, so the tiler bins a scissored draw (Hyprland's damage, its
    * blur passes) into its own tiles only, and a render that loads its
    * target skips the others (ISP_CTL in g9p_frag_stream())
    */
   {
      const bool all = !(dp->region[0] | dp->region[1] | dp->region[2] | dp->region[3]);
      const uint32_t right = all ? DIV_ROUND_UP(width, 32) - 1 : dp->region[2];
      const uint32_t bottom = all ? DIV_ROUND_UP(height, 32) - 1 : dp->region[3];

      PPP_BLOCK(0xc00, 0x80000000u | dp->region[0] << 16 | right, dp->region[1] << 16 | bottom,
                fui(dp->vp[0]), fui(dp->vp[1]), fui(dp->vp[2]), fui(dp->vp[3]),
                fui(dp->vp[4]), fui(dp->vp[5]));
   }
   /*
    * 5: w clamp (1e-20) and PPP control: bits 7-8 the provoking vertex + 1, whose flat
    * values the triangles of a clipped one keep (0x4a0 kept the first: GL's last lost
    * them where the TA clipped, in our flat varying clipping test)
    */
   {
      const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
      const uint32_t pv = dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT ? 2
                          : dyn->ia.primitive_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN ? 1
                                                                                               : 0;

      PPP_BLOCK(0x00210000, 0x1e3ce508, 0x420 | (pv + 1) << 7 | dp->cull);
   }
   /* 6: depth bias / scissor index (ISPCTL bit 16 enables the scissor) */
   PPP_BLOCK(0x20, (dp->dbias >= 0 ? (uint32_t)dp->dbias << 16 : 0) |
                      (dp->scissor >= 0 ? (uint32_t)dp->scissor : 0));
   /* 7: stream out (the data's address; HALT after it) */
   PPP_BLOCK(0x00c00000, 1, 0x4022, p->stream_out.data_offset);
#undef PPP_BLOCK

   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, ppp, 4 * at, &ppp_bo);
   if (result != VK_SUCCESS)
      return result;
   /*
    * A render of target groups: per group past the first the same words with that group's
    * fragment kick, the occlusion query left out (g9p_build_group_streams() names them)
    */
   unsigned group_masks[G9P_MAX_GROUPS];
   const unsigned groups = g9p_render_groups(info, g9p_current_hw_render(info), group_masks);
   uint64_t group_addr[G9P_MAX_GROUPS] = { ppp_bo->dev_addr.addr };

   if (groups <= 1 && state->num_groups > 1)
      mesa_logw_once("G9P: a program of target groups in a render without them (multiview)");
   if (groups > 1) {
      const bool own = state->num_groups == groups &&
                       !memcmp(state->group_targets, group_masks, groups * sizeof(group_masks[0]));

      if (!own)
         mesa_logw_once("G9P: a draw whose program writes all targets in a render of target groups");
      for (unsigned g = 1; g < groups; g++) {
         const struct pvr_pds_upload *kick = own ? &state->fs_group_kick[g] : &state->fs_kick;
         struct pvr_pds_upload ms_kick = *kick;
         struct pvr_suballoc_bo *bo;
         uint32_t words[ARRAY_SIZE(ppp)];

         if (g9p_current_samples(info) > 1) {
            result = g9p_kick_ms(cmd_buffer, kick, &ms_kick);
            if (result != VK_SUCCESS)
               return result;
         }
         memcpy(words, ppp, 4 * at);
         words[fs_kick_at] = ms_kick.data_offset;
         words[isp_at] = isp_uncounted;
         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, words, 4 * at, &bo);
         if (result != VK_SUCCESS)
            return result;
         group_addr[g] = bo->dev_addr.addr;
      }
   }
   for (unsigned i = 0; i < nb; i++)
      dump32("ppp", ppp_bo->dev_addr.addr + 4 * blocks[i][0], &ppp[blocks[i][0]], blocks[i][1]);
   dump_pds("draw dma", dma);

   /*
    * VDM_STATE: vertex PDS code, output dwords, sizes: the vertex shader's
    * registers in bits 10-15, units of 2 (the kick's DOUTU temps do not
    * allocate them; ISA.md "Register allocation"), PDS temps 2, PDS data 1
    */
   /*
    * The draw's words move whole into the next buffer when the stream fills
    * up mid-draw (pvr_csb_buffer_extend(); ~150 draws in one render)
    */
   pvr_csb_set_relocation_mark(csb);
   /*
    * VDM_STATE0's vertex cache by the vertex's size (output dwords + 5), and
    * VDM_STATE5 bit 30 above 64 (PR #6's A9 values, but its 63 up to 48 hangs here: dEQP
    * transform_feedback.array mat3x4 at 46): a fixed 95 hangs the geometry job with large
    * vertices
    */
   const unsigned vector = state->vs_outputs + 5;
   /*
    * VDM_STATE0 bits 1-2: the vertex of a strip's triangle with the flat colour (Rogue's
    * flatshade_control, needed for strips: dEQP rasterization.flatshading.triangle_strip)
    */
   const struct vk_dynamic_graphics_state *dyn_pv = &cmd_buffer->vk.dynamic_graphics_state;
   const uint32_t flatshade =
      dyn_pv->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT ? 2
      : topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN                         ? 1
                                                                               : 0;
   const uint32_t cam = (vector <= 32 ? 95u : vector <= 64 ? 31u : 15u) << 7 | flatshade << 1;

   /* a shader reading the view index: the first view's kick (others: g9p_build_view_streams()) */
   const uint32_t view_mask = MAX2(cs->current_sub_cmd->gfx.view_mask, 1);
   const struct pvr_pds_upload *kick =
      state->uses_view_index ? &state->vs_kick_views[ffs(view_mask) - 1] : &state->vs_kick;
   const uint32_t kick_data = kick->data_offset;
   {
      const uint32_t w[4] = { 0x44000000 | cam, kick->code_offset, state->vs_outputs,
                              (vector > 64 ? BITFIELD_BIT(30) : 0) |
                                 vs_max_instances(state->vs_regs, state->has_xfb) << 25 |
                                 DIV_ROUND_UP(MAX2(state->vs_regs, 8), 2) << 10 | 2 << 6 | 1 };

      emit_words(csb, w, 4);
   }
   emit_ppp(csb, ppp_bo->dev_addr.addr + 4 * blocks[0][0], blocks[0][1]);
   /*
    * PDS_STATE: the vertex-buffer DMA into the common store. Its size field
    * is not Rogue's 64-byte unit here: 1 hangs with 8 bytes loaded, 2 runs
    * (iPadOS: 2 for 24 bytes); 16-byte units, at least 2, until it is
    * measured further (pvr-tri TRI_PDS_STATE0).
    */
   pvr_csb_emit (csb, VDMCTRL_PDS_STATE0, s0) {
      s0.dm_target = ROGUE_VDMCTRL_DM_TARGET_VDM;
      s0.usc_target = ROGUE_VDMCTRL_USC_TARGET_ALL;
      s0.usc_common_size = MAX2(DIV_ROUND_UP(4 * state->vs_common_dwords, 16), 2);
      s0.pds_data_size = DIV_ROUND_UP(PVR_DW_TO_BYTES(dma->data_size),
                                      ROGUE_VDMCTRL_PDS_STATE0_PDS_DATA_SIZE_UNIT_SIZE);
      if (g9p_env()->has_vs_dma_units)
         s0.pds_data_size = g9p_env()->vs_dma_units;
   }
   {
      /* a draw with vertex uniforms has its own DMA program (upload_vs_uniforms()) */
      const uint32_t w[2] = { dma->data_offset,
                              state->vs_uniform_dwords ? dma->code_offset : p->dma.code_offset };

      emit_words(csb, w, 2);
   }
   {
      const uint32_t w[2] = { 0x48000000 | cam, kick_data };

      emit_words(csb, w, 2);
   }
   for (unsigned i = 1; i < nb; i++)
      emit_ppp(csb, ppp_bo->dev_addr.addr + 4 * blocks[i][0], blocks[i][1]);

   /*
    * INDEX_LIST: count, instances - 1, index offset, [address], split count;
    * primitive restart before it as the A9's (PR #6, Apple's g3b-idx16-restart): a VDM
    * state update with the cut index, all ones of the index size
    */
   {
      uint32_t w[9], n = 0;

      if (draw->indexed && cmd_buffer->vk.dynamic_graphics_state.ia.primitive_restart_enable) {
         pvr_csb_pack (&w[n++], VDMCTRL_VDM_STATE0, v0) {
            v0.cut_index_present = true;
            v0.cut_index_enable = true;
            v0.cam_size = vector <= 32 ? 95 : vector <= 64 ? 31 : 15;
            v0.flatshade_control = flatshade;
         }
         pvr_csb_pack (&w[n++], VDMCTRL_VDM_STATE1, v1) {
            v1.cut_index = draw->index_size == 1   ? 0xff
                           : draw->index_size == 2 ? 0xffff
                                                   : 0xffffffff;
         }
      }
      w[n++] = 3u << 29 | BITFIELD_BIT(27) | BITFIELD_BIT(26) | BITFIELD_BIT(25) |
               BITFIELD_BIT(22) | hw_topology(topology) << 8 |
               (draw->indexed ? BITFIELD_BIT(28) | (uint32_t)(draw->index_addr >> 32) : 0) |
               (draw->indexed ? util_logbase2(draw->index_size) : 2u) << 17;
      if (draw->indexed)
         w[n++] = (uint32_t)draw->index_addr;
      const unsigned list = n;

      w[n++] = draw->count;
      w[n++] = MAX2(draw->instances, 1) - 1;
      w[n++] = draw->offset;
      w[n++] = 0xaa;
      if (draw->indirect) {
         uint32_t *dst = pvr_arch_csb_alloc_dwords(csb, n);
         const struct g9p_indirect ind = {
            .words = dst ? dst + list - (draw->indexed ? 2 : 1) : NULL,
            .first_instance = dp->first_instance,
            .args = draw->indirect,
            .buffer = draw->indirect_buffer,
            .index_addr = draw->index_addr,
            .index_end = draw->index_end,
            .index_size = draw->index_size,
            .indexed = draw->indexed,
         };

         if (!dst)
            return csb->status;
         memcpy(dst, w, 4 * n);
         /* a secondary's render joins its primary's job: filled now */
         if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY)
            patch_indirect(&ind);
         else
            util_dynarray_append_typed(&cs->current_sub_cmd->gfx.g9p_indirects,
                                       struct g9p_indirect, ind);
      } else {
         emit_words(csb, w, n);
      }
   }
   /*
    * Multiview: where this draw's kick word ended up (the whole draw sits in the current
    * buffer, moved there whole if the stream grew), for the other views' copies
    */
   if (state->uses_view_index && util_bitcount(view_mask) > 1 && csb->status == VK_SUCCESS) {
      const uint32_t *start = csb->start, *p = csb->next;

      const uint32_t *q;

      while (--p > start && !(p[0] == kick_data && p[-1] == (0x48000000 | cam)))
         ;
      /* and the first VDM state's word naming the kick's code, before it */
      for (q = p; q > start && !(q[0] == kick->code_offset && q[-1] == (0x44000000 | cam)); q--)
         ;
      if (p > start && q > start) {
         struct g9p_view_kick k = { csb->pvr_bo, p - start, q - start };

         for (unsigned v = 0; v < PVR_MAX_MULTIVIEW; v++) {
            k.data_offset[v] = state->vs_kick_views[v].data_offset;
            k.code_offset[v] = state->vs_kick_views[v].code_offset;
         }
         util_dynarray_append_typed(&cs->current_sub_cmd->gfx.g9p_view_kicks, struct g9p_view_kick, k);
      }
   }
   /* Target groups: where each of the draw's state-word pointers ended up */
   if (groups > 1 && csb->status == VK_SUCCESS) {
      struct g9p_group_ppp r = { .bo = csb->pvr_bo, .n = nb };
      const uint32_t *start = csb->start;

      memcpy(r.addr, group_addr, sizeof(r.addr));
      for (unsigned i = 0; i < nb; i++) {
         const uint64_t a = ppp_bo->dev_addr.addr + 4 * blocks[i][0];
         const uint32_t hi = blocks[i][1] << 8 | (uint32_t)(a >> 32), lo = (uint32_t)a;
         const uint32_t *q = csb->next;

         while (--q > start && !(q[0] == lo && q[-1] == hi))
            ;
         if (q <= start) {
            mesa_logw_once("G9P: a draw's state words not found for its target groups");
            r.n = 0;
            break;
         }
         r.dword[i] = q - start;
         r.offset[i] = 4 * blocks[i][0];
         r.words[i] = blocks[i][1];
      }
      if (r.n)
         util_dynarray_append_typed(&cs->current_sub_cmd->gfx.g9p_group_ppps, struct g9p_group_ppp, r);
   }
   pvr_csb_clear_relocation_mark(csb);
   return csb->status;
}

/*
 * A copy of a sub-command's control stream buffers @orig into @copy (kept with the
 * sub-command), each one's link to the next naming the next copy
 */
static VkResult
g9p_copy_stream(struct pvr_cmd_buffer *cmd_buffer, struct pvr_sub_cmd_gfx *sub_cmd,
                struct pvr_bo *const *orig, unsigned nbo, struct pvr_bo **copy)
{
   struct pvr_device *device = cmd_buffer->device;
   unsigned i;

   for (i = 0; i < nbo; i++) {
      /* a control stream segment is asked for as PVR_CMD_BUFFER_CSB_BO_SIZE (bo->size may be
       * that rounded up to the CPU page): ask the same, so the copy can come from the BO cache
       */
      const uint64_t size = orig[i]->cacheable ? PVR_CMD_BUFFER_CSB_BO_SIZE : orig[i]->bo->size;
      VkResult result = pvr_bo_cache_alloc(device, device->heaps.general_heap, size,
                                           pvr_get_slc_cache_line_size(&device->pdevice->dev_info),
                                           PVR_BO_ALLOC_FLAG_CPU_MAPPED, &copy[i]);

      if (result != VK_SUCCESS)
         return result;
      util_dynarray_append_typed(&sub_cmd->g9p_view_bos, struct pvr_bo *, copy[i]);
      if (copy[i]->bo->size < orig[i]->bo->size)
         return vk_errorf(cmd_buffer, VK_ERROR_UNKNOWN, "G9P: view control stream copy too small");
      memcpy(copy[i]->bo->map, orig[i]->bo->map, orig[i]->bo->size);
   }
   /* each buffer's link to the next, packed as pvr_csb_emit_link_unmarked() does */
   for (i = 0; i + 1 < nbo; i++) {
      uint32_t from[2], to[2], *w = copy[i]->bo->map;
      const unsigned n = orig[i]->bo->size / 4;
      unsigned j;

      pvr_csb_pack (&from[0], VDMCTRL_STREAM_LINK0, link)
         link.link_addrmsb = orig[i + 1]->vma->dev_addr;
      pvr_csb_pack (&from[1], VDMCTRL_STREAM_LINK1, link)
         link.link_addrlsb = orig[i + 1]->vma->dev_addr;
      pvr_csb_pack (&to[0], VDMCTRL_STREAM_LINK0, link)
         link.link_addrmsb = copy[i + 1]->vma->dev_addr;
      pvr_csb_pack (&to[1], VDMCTRL_STREAM_LINK1, link)
         link.link_addrlsb = copy[i + 1]->vma->dev_addr;
      for (j = 0; j + 1 < n && !(w[j] == from[0] && w[j + 1] == from[1]); j++)
         ;
      if (j + 1 == n)
         return vk_errorf(cmd_buffer, VK_ERROR_UNKNOWN, "G9P: control stream link not found");
      w[j] = to[0];
      w[j + 1] = to[1];
   }
   /* indirect draws: their words in the copy are filled at submission too (patch_indirect()) */
   const unsigned num_indirects = util_dynarray_num_elements(&sub_cmd->g9p_indirects, struct g9p_indirect);

   for (unsigned k = 0; k < num_indirects; k++) {
      struct g9p_indirect ind =
         *util_dynarray_element(&sub_cmd->g9p_indirects, struct g9p_indirect, k);

      for (i = 0; i < nbo; i++) {
         const uint32_t *map = orig[i]->bo->map;

         if (ind.words >= map && ind.words < map + orig[i]->bo->size / 4) {
            ind.words = (uint32_t *)copy[i]->bo->map + (ind.words - map);
            util_dynarray_append_typed(&sub_cmd->g9p_indirects, struct g9p_indirect, ind);
            break;
         }
      }
   }
   return VK_SUCCESS;
}

/*
 * A render of target groups: per group past the first a copy of the sub-command's control
 * stream whose draws name that group's state words (struct g9p_group_ppp)
 */
VkResult
PVR_PER_ARCH(g9p_build_group_streams)(struct pvr_cmd_buffer *cmd_buffer,
                                      struct pvr_sub_cmd_gfx *sub_cmd)
{
   struct pvr_csb *csb = &sub_cmd->control_stream;
   const unsigned nbo = list_length(&csb->pvr_bo_list);
   struct pvr_bo *orig[64], *copy[64];
   unsigned i = 0, groups = 1;

   util_dynarray_foreach (&sub_cmd->g9p_group_ppps, struct g9p_group_ppp, r) {
      for (unsigned g = 1; g < G9P_MAX_GROUPS; g++)
         groups = r->addr[g] ? MAX2(groups, g + 1) : groups;
   }
   if (groups <= 1)
      return VK_SUCCESS;
   if (csb->stream_type != PVR_CMD_STREAM_TYPE_GRAPHICS || nbo > ARRAY_SIZE(orig)) {
      mesa_logw_once("G9P: target groups not rendered for this command buffer");
      return VK_SUCCESS;
   }
   list_for_each_entry (struct pvr_bo, bo, &csb->pvr_bo_list, link)
      orig[i++] = bo;
   for (unsigned g = 1; g < groups; g++) {
      VkResult result = g9p_copy_stream(cmd_buffer, sub_cmd, orig, nbo, copy);

      if (result != VK_SUCCESS)
         return result;
      util_dynarray_foreach (&sub_cmd->g9p_group_ppps, struct g9p_group_ppp, r) {
         for (i = 0; i < nbo && orig[i] != r->bo; i++)
            ;
         if (i == nbo || !r->addr[g])
            continue;
         uint32_t *w = copy[i]->bo->map;

         for (unsigned b = 0; b < r->n; b++) {
            const uint64_t a = r->addr[g] + r->offset[b];

            w[r->dword[b] - 1] = r->words[b] << 8 | (uint32_t)(a >> 32);
            w[r->dword[b]] = (uint32_t)a;
         }
      }
      sub_cmd->g9p_group_stream[g] = copy[0]->vma->dev_addr.addr;
   }
   return VK_SUCCESS;
}

/*
 * Multiview with the view index in the vertex shader: per view a copy of the sub-command's
 * control stream, its links between buffers and its draws' kick words naming that view's
 * vertex kick (the jobs share nothing else that could carry the index)
 */
VkResult
PVR_PER_ARCH(g9p_build_view_streams)(struct pvr_cmd_buffer *cmd_buffer,
                                     struct pvr_sub_cmd_gfx *sub_cmd)
{
   struct pvr_csb *csb = &sub_cmd->control_stream;
   const unsigned nbo = list_length(&csb->pvr_bo_list);
   struct pvr_bo *orig[64], *copy[64];
   unsigned i = 0;

   if (!util_dynarray_num_elements(&sub_cmd->g9p_view_kicks, struct g9p_view_kick))
      return VK_SUCCESS;
   if (csb->stream_type != PVR_CMD_STREAM_TYPE_GRAPHICS || nbo > ARRAY_SIZE(orig)) {
      mesa_logw_once("G9P: multiview view index not passed for this command buffer");
      return VK_SUCCESS;
   }
   list_for_each_entry (struct pvr_bo, bo, &csb->pvr_bo_list, link)
      orig[i++] = bo;

   u_foreach_bit (view, sub_cmd->view_mask) {
      VkResult result = g9p_copy_stream(cmd_buffer, sub_cmd, orig, nbo, copy);

      if (result != VK_SUCCESS)
         return result;
      util_dynarray_foreach (&sub_cmd->g9p_view_kicks, struct g9p_view_kick, k) {
         for (i = 0; i < nbo && orig[i] != k->bo; i++)
            ;
         if (i < nbo) {
            ((uint32_t *)copy[i]->bo->map)[k->dword] = k->data_offset[view];
            ((uint32_t *)copy[i]->bo->map)[k->code_dword] = k->code_offset[view];
         }
      }
      sub_cmd->g9p_view_stream[view] = copy[0]->vma->dev_addr.addr;
      if (getenv("G9P_DEBUG"))
         fprintf(stderr, "g9p: view %u stream @0x%" PRIx64 " (%u buffers, %u kicks)\n", view,
                 sub_cmd->g9p_view_stream[view], nbo,
                 (unsigned)util_dynarray_num_elements(&sub_cmd->g9p_view_kicks, struct g9p_view_kick));
   }
   return VK_SUCCESS;
}

/*
 * A clear draw in a render of target groups: per group a program that keeps the tile's
 * words, or clears colour target @colour's from the common store in its group (-1: none)
 */
static VkResult
g9p_clear_group_kicks(struct pvr_cmd_buffer *cmd_buffer, int colour, struct pvr_g9p_graphics_state *state)
{
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);
   unsigned masks[G9P_MAX_GROUPS];
   const unsigned n = g9p_render_groups(info, hw, masks);

   if (n <= 1)
      return VK_SUCCESS;
   for (unsigned g = 0; g < n; g++) {
      const unsigned words = g9p_group_words(info, hw, masks[g], G9P_MAX_TARGETS);
      VkResult result;

      if (colour >= 0 && (masks[g] >> colour & 1))
         result = g9p_clear_one_kick(cmd_buffer->device, words, g9p_group_words(info, hw, masks[g], colour),
                                     g9p_group_words(info, hw, BITFIELD_BIT(colour), G9P_MAX_TARGETS),
                                     &state->fs_group_kick[g]);
      else
         result = g9p_keep_kick(cmd_buffer->device, words, &state->fs_group_kick[g]);
      if (result != VK_SUCCESS)
         return result;
      state->group_targets[g] = masks[g];
   }
   state->num_groups = n;
   state->fs_kick = state->fs_group_kick[0];
   return VK_SUCCESS;
}

/*
 * vkCmdClearAttachments of depth and/or stencil: a draw of the rectangles
 * with depth ALWAYS (written when cleared) and stencil REPLACE by the
 * clear value (written when cleared), no colour written and no fragment
 * shading (ISPCTL tag write off, as the A9 driver's mask-none draws)
 */
static VkResult
g9p_ds_clear(struct pvr_cmd_buffer *cmd_buffer, const VkClearAttachment *att,
             uint32_t rect_count, const VkClearRect *rects)
{
   const struct pvr_g9p_gfx_programs *p = &cmd_buffer->device->g9p.gfx;
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);
   const float w = info->render_area.offset.x + info->render_area.extent.width;
   const float h = info->render_area.offset.y + info->render_area.extent.height;
   const bool depth = att->aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT;
   const bool stencil = att->aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT;
   const unsigned targets = hw ? hw->eot_surface_count : 0;
   struct pvr_g9p_graphics_state state = {
      .vs_kick = p->clear_vs_kick,
      .fs_kick = p->keep_kick[hw && hw->eot_surface_count
                                 ? g9p_format_output(info->attachments[hw->eot_surfaces[0].attachment_idx]->vk.format)
                                 : G9P_OUTPUT_HALF2],
      .vs_outputs = 4,
      .vs_regs = 8,
      .num_buffers = 1,
      .vs_common_dwords = 2,
   };
   struct pvr_pds_upload dma;
   struct g9p_draw_programs dp = {
      .dma = &dma,
      /* z = the clear depth: the clear vertex shader's z is 0 */
      .vp = { w / 2, w / 2, h / 2, h / 2, att->clearValue.depthStencil.depth, 0 },
      .scissor = -1,
      .dbias = -1,
      .isp_set = true,
   };

   if (targets > 1) {
      VkResult keep = g9p_keep_kick(cmd_buffer->device, g9p_render_words(info, hw, targets), &state.fs_kick);

      if (keep == VK_SUCCESS)
         keep = g9p_clear_group_kicks(cmd_buffer, -1, &state);
      if (keep != VK_SUCCESS)
         return keep;
   }
   struct pvr_suballoc_bo *verts_bo, *table_bo;
   float *verts;
   VkResult result;

   if (!hw || hw->ds_attach_idx == VK_ATTACHMENT_UNUSED || !rect_count)
      return VK_SUCCESS;
   /*
    * Tag writes on and translucent, measured on the A10 (dEQP stencil_depth_funcs):
    * without a tag, or opaque, the draw drops the colour drawn before it.
    * The stencil aspect also needs bpres and two_sided, as in g9p_ds_isp_words().
    */
   dp.isp[0] = stencil ? 0x03cc0000 : 0x03c40000;
   pvr_csb_pack (&dp.isp[1], TA_STATE_ISPA, x) {
      x.objtype = ROGUE_TA_OBJTYPE_TRIANGLE;
      x.passtype = ROGUE_TA_PASSTYPE_TRANSLUCENT;
      x.dwritedisable = !depth;
      x.dfbztestenable = true;
      x.dcmpmode = ROGUE_TA_CMPMODE_ALWAYS;
      x.pointlinewidth = 15;
      x.sref = att->clearValue.depthStencil.stencil & 0xff;
   }
   pvr_csb_pack (&dp.isp[2], TA_STATE_ISPB, x) {
      x.scmpmode = ROGUE_TA_CMPMODE_ALWAYS;
      if (stencil) {
         x.sop3 = ROGUE_TA_ISPB_STENCILOP_REPLACE;
         x.scmpmask = 0xff;
         x.swmask = 0xff;
      }
   }
   dp.isp[3] = dp.isp[1];
   dp.isp[4] = dp.isp[2];

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (result != VK_SUCCESS)
      return result;
   verts = malloc(rect_count * 12 * sizeof(float));
   if (!verts)
      return vk_error(cmd_buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
   for (uint32_t r = 0; r < rect_count; r++) {
      const VkRect2D *rc = &rects[r].rect;
      const float x0 = 2 * rc->offset.x / w - 1, y0 = 2 * rc->offset.y / h - 1;
      const float x1 = 2 * (rc->offset.x + rc->extent.width) / w - 1;
      const float y1 = 2 * (rc->offset.y + rc->extent.height) / h - 1;
      const float v[12] = { x0, y0, x1, y0, x0, y1, x1, y0, x1, y1, x0, y1 };

      memcpy(&verts[12 * r], v, sizeof(v));
   }
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, verts, rect_count * 12 * sizeof(float),
                                               &verts_bo);
   free(verts);
   if (result != VK_SUCCESS)
      return result;
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, &verts_bo->dev_addr.addr, 8,
                                               &table_bo);
   if (result != VK_SUCCESS)
      return result;
   {
      const uint32_t data[4] = { table_bo->dev_addr.addr, table_bo->dev_addr.addr >> 32,
                                 doutd_ctrl(0, 2, true), 0 };

      result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, NULL, 0,
                                              0, 64, &dma);
      if (result != VK_SUCCESS)
         return result;
   }
   return emit_draw(cmd_buffer, &state, &dp,
                    &(const struct pvr_g9p_draw){ .count = 6 * rect_count, .instances = 1 },
                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
}

/*
 * vkCmdClearAttachments: depth and stencil by g9p_ds_clear(), the rectangles
 * of the first colour attachment as a draw of the clear shader (the
 * background object's, the colour through its DMA), two triangles each.
 */
VkResult
PVR_PER_ARCH(g9p_clear_attachments)(struct pvr_cmd_buffer *cmd_buffer, uint32_t attachment_count,
                                    const VkClearAttachment *attachments, uint32_t rect_count,
                                    const VkClearRect *rects)
{
   const struct pvr_g9p_gfx_programs *p = &cmd_buffer->device->g9p.gfx;
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const float w = info->render_area.offset.x + info->render_area.extent.width;
   const float h = info->render_area.offset.y + info->render_area.extent.height;
   const VkClearAttachment *colour = NULL;
   uint32_t packed[4] = { 0 };
   const void *colour_data = NULL;
   struct pvr_g9p_graphics_state state = {
      .vs_kick = p->clear_vs_kick,
      .fs_kick = p->clear_kick,
      .vs_outputs = 4,
      .vs_regs = 8,
      .num_buffers = 1,
      .vs_common_dwords = 2,
   };
   struct pvr_pds_upload dma, colour_dma;
   struct g9p_draw_programs dp = {
      .dma = &dma, .tex = &colour_dma, .fs_common_dwords = 4,
      .vp = { w / 2, w / 2, h / 2, h / 2, 0, 1 },
      .scissor = -1,
      .dbias = -1,
      /* always, nothing but colour written: not the application's depth and stencil state */
      .isp_set = true,
      .isp = { 0x03c40000, 0x003e0f00, 0x0e000000, 0x00100f00, 0 },
   };
   struct pvr_suballoc_bo *verts_bo, *table_bo, *colour_bo;
   float *verts;
   VkResult result;

   for (uint32_t i = 0; i < attachment_count; i++) {
      if (attachments[i].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
         /* one colour attachment at a time */
         if (colour) {
            result = PVR_PER_ARCH(g9p_clear_attachments)(cmd_buffer, 1, &attachments[i], rect_count,
                                                         rects);
            if (result != VK_SUCCESS)
               return result;
         } else {
            colour = &attachments[i];
         }
      }
      if (attachments[i].aspectMask &
          (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
         result = g9p_ds_clear(cmd_buffer, &attachments[i], rect_count, rects);
         if (result != VK_SUCCESS)
            return result;
      }
   }
   if (!colour || !rect_count)
      return VK_SUCCESS;
   colour_data = colour->clearValue.color.float32;

   result = pvr_arch_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (result != VK_SUCCESS)
      return result;

   /* window coordinates to clip space for the full-target viewport */
   verts = malloc(rect_count * 12 * sizeof(float));
   if (!verts)
      return vk_error(cmd_buffer, VK_ERROR_OUT_OF_HOST_MEMORY);
   for (uint32_t r = 0; r < rect_count; r++) {
      const VkRect2D *rc = &rects[r].rect;
      const float x0 = 2 * rc->offset.x / w - 1, y0 = 2 * rc->offset.y / h - 1;
      const float x1 = 2 * (rc->offset.x + rc->extent.width) / w - 1;
      const float y1 = 2 * (rc->offset.y + rc->extent.height) / h - 1;
      const float v[12] = { x0, y0, x1, y0, x0, y1, x1, y0, x1, y1, x0, y1 };

      memcpy(&verts[12 * r], v, sizeof(v));
   }
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, verts, rect_count * 12 * sizeof(float),
                                               &verts_bo);
   free(verts);
   if (result != VK_SUCCESS)
      return result;

   /* the vertex shader's common store: the vertices' address (a one-entry table) */
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, &verts_bo->dev_addr.addr, 8,
                                               &table_bo);
   if (result != VK_SUCCESS)
      return result;
   {
      const uint32_t data[4] = { table_bo->dev_addr.addr, table_bo->dev_addr.addr >> 32,
                                 doutd_ctrl(0, 2, true), 0 };

      result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, NULL, 0,
                                              0, 64, &dma);
      if (result != VK_SUCCESS)
         return result;
   }

   /* the clear shader's: the colour, by the DMA program the background uses */
   {
      const struct pvr_renderpass_hwsetup_render *hw = g9p_current_hw_render(info);

      const int surface = g9p_colour_surface(hw, colour->colorAttachment);

      if (surface >= 0 && (g9p_hw_overflow(info, hw) >> surface & 1)) {
         g9p_fill_target(cmd_buffer, info->attachments[hw->eot_surfaces[surface].attachment_idx],
                         colour->clearValue.color.uint32);
         return VK_SUCCESS;
      }
      if (surface >= 0) {
         const unsigned t = surface;
         const VkFormat format = info->attachments[hw->eot_surfaces[t].attachment_idx]->vk.format;

         if (hw->eot_surface_count > 1) {
            g9p_pack_clear(format, colour->clearValue.color.float32, packed);
            colour_data = packed;
            result = g9p_clear_one_kick(cmd_buffer->device,
                                        g9p_render_words(info, hw, hw->eot_surface_count),
                                        g9p_render_words(info, hw, t),
                                        g9p_output_words(g9p_format_output(format)), &state.fs_kick);
            if (result == VK_SUCCESS)
               result = g9p_clear_group_kicks(cmd_buffer, colour->colorAttachment, &state);
            if (result != VK_SUCCESS)
               return result;
            state.uses_fbfetch = true;
         } else if (g9p_clear_is_raw(format)) {
            g9p_pack_clear(format, colour->clearValue.color.float32, packed);
            colour_data = packed;
            state.fs_kick = p->clear_raw_kick[g9p_format_output(format)];
         }
      }
   }
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, colour_data,
                                               4 * sizeof(float), &colour_bo);
   if (result != VK_SUCCESS)
      return result;
   {
      const uint32_t data[4] = { colour_bo->dev_addr.addr, colour_bo->dev_addr.addr >> 32,
                                 doutd_ctrl(0, 4, true), 0 };

      result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, NULL, 0,
                                              0, 64, &colour_dma);
      if (result != VK_SUCCESS)
         return result;
      colour_dma.code_offset = p->dma.code_offset;
   }

   return emit_draw(cmd_buffer, &state, &dp,
                    &(const struct pvr_g9p_draw){ .count = 6 * rect_count, .instances = 1 },
                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
}

/* --- Image and sampler states ---------------------------------------------- */

/*
 * The texture state of an image view's base level and layer (dwords 0-3;
 * the draw's DMA zeroes 4-7): the image state layout of render targets
 */
static void
g9p_pack_view_plane(const struct pvr_image_view *iview, unsigned p, uint64_t words[2])
{
   const struct pvr_image *image = pvr_image_view_get_image(iview);
   /*
    * A YCbCr view: plane p as a texture of its own (R8 luma, R8G8 chroma at its
    * subsampled size), the shader does the conversion (nir_vk_lower_ycbcr_tex()).
    * A single plane's view of a multi-planar image: that plane.
    */
   const struct vk_format_ycbcr_info *ycbcr = vk_format_get_ycbcr_info(iview->vk.format);
   unsigned pi = p;

   if (image->plane_count > 1 && !ycbcr)
      pi = iview->vk.aspects & VK_IMAGE_ASPECT_PLANE_2_BIT ? 2 :
           iview->vk.aspects & VK_IMAGE_ASPECT_PLANE_1_BIT ? 1 : 0;
   const struct pvr_image_plane *plane =
      image->plane_count > 1 ? &image->planes[MIN2(pi, image->plane_count - 1)]
                             : pvr_single_plane_const(image);
   const VkFormat view_format = ycbcr ? vk_format_get_plane_format(iview->vk.format, p)
                                      : iview->vk.format;
   const VkComponentMapping identity = { 0 };
   const VkComponentMapping *sw = ycbcr ? &identity : &iview->vk.swizzle;
   /* D32F_S8's stencil aspect: the plane after the depth, bytes (g9p_ds_stencil_offset()) */
   const bool stencil_plane = image->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
                              iview->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
   const uint64_t plane_offset =
      stencil_plane ? image->total_size / 2 : 0;
   uint32_t fmt = g9p_image_format(stencil_plane ? VK_FORMAT_R8_UINT : view_format);
   const bool linear = image->memlayout == PVR_MEMLAYOUT_LINEAR;
   const uint64_t addr = pvr_image_addr(image).addr + plane->offset + plane_offset +
                         plane->mip_levels[iview->vk.base_mip_level].offset +
                         iview->vk.base_array_layer * plane->layer_size;
   const uint32_t w = ycbcr ? DIV_ROUND_UP(iview->vk.extent.width, ycbcr->planes[p].denominator_scales[0])
                            : iview->vk.extent.width;
   const uint32_t h = ycbcr ? DIV_ROUND_UP(iview->vk.extent.height, ycbcr->planes[p].denominator_scales[1])
                            : iview->vk.extent.height;
   uint32_t d[4];

   if (!fmt) {
      mesa_logw("G9P: texture format %s not decoded yet", vk_Format_to_str(view_format));
      fmt = g9p_image_format(VK_FORMAT_B8G8R8A8_UNORM);
   }
   /*
    * The selectors of the stored channels (bits 15, 18, 21, 24), 4 one and
    * 5 zero as in Rogue's SWIZ: the view's swizzle over the format's own
    * selectors (g9p_formats.h). L8 and A8 reach us this way.
    */
   const unsigned stored[4] = { (fmt >> 15) & 7, (fmt >> 18) & 7, (fmt >> 21) & 7, (fmt >> 24) & 7 };
   const VkComponentSwizzle view[4] = { sw->r, sw->g, sw->b, sw->a };
   uint32_t selectors = 0;

   for (unsigned c = 0; c < 4; c++) {
      unsigned sel;

      switch (view[c]) {
      case VK_COMPONENT_SWIZZLE_IDENTITY: sel = stored[c]; break;
      case VK_COMPONENT_SWIZZLE_ONE: sel = 4; break;
      case VK_COMPONENT_SWIZZLE_ZERO: sel = 5; break;
      default: sel = stored[view[c] - VK_COMPONENT_SWIZZLE_R]; break;
      }
      selectors |= sel << (15 + 3 * c);
   }
   d[0] = selectors | (fmt & 0x7fe0) | (linear ? 0x02 : 0x0a) | (w - 1) << 27;
   if (image->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
       image->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
      /*
       * Twiddled, mip chains (from the A9, its captures g3b-samp-mip,
       * g3b-rt-mip2): level 0's size, the chain's base, the base level at bit
       * 57, the last level in bits 0-3 of the address word, 0x10 when the
       * image has mips. Arrays and cubes (always twiddled, pvr_image.c): the
       * layout in bits 0-2 (2 2D, 3 2D array, 6 cube), layers - 1 at bit 111,
       * bit 125 when the layer stride is rounded to 16 KiB rather than 64 bytes.
       */
      const uint64_t base = pvr_image_addr(image).addr + plane->offset + plane_offset +
                            iview->vk.base_array_layer * plane->layer_size;
      const uint32_t w0 = image->vk.extent.width, h0 = image->vk.extent.height;

      d[0] = (d[0] & ~(0x1fu << 27)) | (w0 - 1) << 27;
      d[1] = (w0 - 1) >> 5 | (h0 - 1) << 9 | iview->vk.base_mip_level << 25;
      /*
       * Several samples: the texture unit's multisample form (g9p_ms_sample()),
       * dimension 4 and log2(samples) - 1 at bit 55, the pixels' size. The
       * surface is twiddled by pixel, each pixel's samples one after another
       * (iOS msaa4-store at four samples).
       */
      if (image->vk.samples > 1) {
         d[0] = (d[0] & ~7u) | 4;
         d[1] |= (util_logbase2(image->vk.samples) - 1) << 23;
      }
      d[2] = (uint32_t)(base >> 1) | (iview->vk.base_mip_level + iview->vk.level_count - 1) |
             (image->vk.mip_levels > 1 ? 0x10 : 0);
      d[3] = (uint32_t)(base >> 33);
      if (iview->vk.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
          iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE ||
          iview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D) {
         const bool cube = iview->vk.view_type == VK_IMAGE_VIEW_TYPE_CUBE;
         const bool is3d = iview->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;

         d[0] = (d[0] & ~7u) | (cube ? 6 : is3d ? 5 : 3);
         if (is3d)
            d[3] |= (image->vk.extent.depth - 1) << 15;
         else if (!cube)
            d[3] |= (iview->vk.layer_count - 1) << 15;
         if (plane->layer_size >= 16384)
            d[3] |= BITFIELD_BIT(29);
      }
   } else {
      d[1] = (w - 1) >> 5 | (h - 1) << 9;
      d[2] = (uint32_t)(addr >> 1);
      d[3] = (uint32_t)(addr >> 33) |
             (plane->mip_levels[iview->vk.base_mip_level].pitch / 64 - 1) << 15;
   }
   if (vk_format_is_srgb(view_format))
      d[3] |= BITFIELD_BIT(13);
   words[0] = d[0] | (uint64_t)d[1] << 32;
   words[1] = d[2] | (uint64_t)d[3] << 32;
}

void
PVR_PER_ARCH(g9p_pack_image_view)(const struct pvr_image_view *iview, uint64_t words[2])
{
   g9p_pack_view_plane(iview, 0, words);
}

/* plane p's state of a YCbCr view (g9p_plane_state_offset()) */
void
PVR_PER_ARCH(g9p_pack_image_view_plane)(const struct pvr_image_view *iview, unsigned p,
                                        uint64_t words[2])
{
   g9p_pack_view_plane(iview, p, words);
}

/*
 * The sampler word, from the A9 (PR #5's series; iOS sampler states): min LOD
 * (bits 0-9) and max LOD (10-19) in 1/64 units clamped to 14, linear
 * magnification at 23 and minification at 25, mip-nearest at 27, mip-linear at
 * 28, address modes U/V/W at 29/32/35 (0 clamp to edge, 1 repeat, 2 mirrored
 * repeat, 3 clamp to transparent black), the fixed high half 0x00c00780.
 */
static unsigned
g9p_sampler_lod(float lod)
{
   const float x = lod * 64.0f;

   return x <= 0.0f ? 0 : x >= 896.0f ? 896 : (unsigned)x;
}

static unsigned
g9p_sampler_address(VkSamplerAddressMode mode)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return 1;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return 2;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return 3;
   default:
      return 0;
   }
}

uint64_t
PVR_PER_ARCH(g9p_pack_sampler)(const VkSamplerCreateInfo *info)
{
   const bool mip_nearest = info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST;
   const bool mip_linear = info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
   const unsigned min_lod = g9p_sampler_lod(info->minLod);
   const unsigned max_lod = MAX2(g9p_sampler_lod(info->maxLod), min_lod);
   uint64_t w = 0x00c0078000000000ull;

   w |= min_lod | (uint64_t)max_lod << 10;
   w |= (uint64_t)(info->magFilter == VK_FILTER_LINEAR) << 23;
   w |= (uint64_t)(info->minFilter == VK_FILTER_LINEAR) << 25;
   w |= (uint64_t)mip_nearest << 27;
   w |= (uint64_t)mip_linear << 28;
   w |= (uint64_t)g9p_sampler_address(info->addressModeU) << 29;
   w |= (uint64_t)g9p_sampler_address(info->addressModeV) << 32;
   w |= (uint64_t)g9p_sampler_address(info->addressModeW) << 35;
   if (info->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT)
      w |= G9P_SAMPLER_SEAMFUL;
   /*
    * The compare function of compare samples, bits 39-41, enable bit 42: the
    * constant above is "never", enabled, for samples that do not compare
    * (tested with dEQP texture.shadow; the order is not VkCompareOp's)
    */
   if (info->compareEnable) {
      static const uint8_t func[] = {
         [VK_COMPARE_OP_LESS_OR_EQUAL] = 0, [VK_COMPARE_OP_GREATER_OR_EQUAL] = 1,
         [VK_COMPARE_OP_LESS] = 2,          [VK_COMPARE_OP_GREATER] = 3,
         [VK_COMPARE_OP_EQUAL] = 4,         [VK_COMPARE_OP_NOT_EQUAL] = 5,
         [VK_COMPARE_OP_ALWAYS] = 6,        [VK_COMPARE_OP_NEVER] = 7,
      };

      w = (w & ~(7ull << 39)) | (uint64_t)func[info->compareOp] << 39;
   }
   if (getenv("G9P_DEBUG"))
      fprintf(stderr, "g9p: sampler filter %u/%u mip %u lod %f..%f address %u/%u/%u: %016" PRIx64 "\n",
              info->magFilter, info->minFilter, info->mipmapMode, info->minLod, info->maxLod,
              info->addressModeU, info->addressModeV, info->addressModeW, w);
   return w;
}

/* --- Render jobs ---------------------------------------------------------- */

/*
 * Image state of a BGRA8 render target (RENDER.md "A triangle from
 * scratch", "Render target captures"): format bits as captured, width - 1
 * at bit 27, height - 1 at bit 41 (the real size, also for twiddled NPOT
 * images), the address >> 1 with bit 63 set. Linear: layout bits 0x2
 * instead of 0xa, the row pitch in 64-byte units minus one at bit 111, and
 * dword 5 0xc0000000, as iPadOS writes them.
 */

/*
 * The format an end of tile stores a target as. The emit of every sample takes the
 * tile in 16-bit channels: R32F stored as itself came out wrong. A target of one or two
 * raw words goes out as 16-bit integers then, bit for bit (RG16 and RGBA16 uint).
 */
static VkFormat
g9p_eot_format(VkFormat format, unsigned samples)
{
   if (samples <= 1)
      return format;
   switch (g9p_format_output(format)) {
   case G9P_OUTPUT_RAW1:
      return VK_FORMAT_R16G16_UINT;
   case G9P_OUTPUT_RAW2:
      return VK_FORMAT_R16G16B16A16_UINT;
   default:
      return format;
   }
}

static void
pack_image_state(uint32_t *w, uint64_t addr, uint32_t width, uint32_t height,
                 bool linear, uint32_t pitch, VkFormat format)
{
   uint32_t key = g9p_image_format(format);

   memset(w, 0, 8 * 4);
   w[0] = (key ? key : g9p_image_format(VK_FORMAT_B8G8R8A8_UNORM)) | (linear ? 0x02 : 0x0a) |
          (width - 1) << 27;
   w[1] = (width - 1) >> 5 | (height - 1) << 9;
   w[2] = (uint32_t)(addr >> 1);
   w[3] = 0x80000000u | (uint32_t)(addr >> 33) | (vk_format_is_srgb(format) ? BITFIELD_BIT(13) : 0);
   if (linear) {
      w[3] |= (pitch / 64 - 1) << 15;
      w[5] = 0xc0000000u;
   }
}

static bool
g9p_ds_format(VkFormat f)
{
   return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_S8_UINT ||
          f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

/*
 * g9p_job_init() (before upstream fills job->ds): what these attachments
 * cannot do
 */
static VkResult
g9p_ds_check(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_renderpass_hwsetup_render *hw)
{
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   const struct pvr_image_view *iview;
   const struct pvr_image_plane *plane;

   if (!hw || hw->ds_attach_idx == VK_ATTACHMENT_UNUSED)
      return VK_SUCCESS;
   iview = info->attachments[hw->ds_attach_idx];
   plane = pvr_single_plane_const(pvr_image_view_get_image(iview));
   if (!g9p_ds_format(iview->vk.format))
      return g9p_feature_error(cmd_buffer,
                       "G9P: depth/stencil format %s", vk_Format_to_str(iview->vk.format));
   /*
    * A stencil plane takes ZLS_PIXELS aligned to 32 (g9p_zls_pixels()): in a
    * chain of levels one under 32 pixels would be stored past its end. D32F_S8
    * renders such a level in a scratch plane (g9p_ds_scratch()).
    */
   const struct pvr_image *image = pvr_image_view_get_image(iview);
   const unsigned level = iview->vk.base_mip_level;

   if (vk_format_has_stencil(iview->vk.format) && iview->vk.format != VK_FORMAT_D32_SFLOAT_S8_UINT &&
       image->vk.mip_levels > 1 &&
       (u_minify(plane->physical_extent.width, level) < 32 ||
        u_minify(plane->physical_extent.height, level) < 32))
      return g9p_feature_error(cmd_buffer,
                       "G9P: level %u of a %ux%u depth/stencil chain: "
                       "stencil levels of 32 pixels and more only",
                       level, plane->physical_extent.width, plane->physical_extent.height);
   return VK_SUCCESS;
}

/*
 * The background of several targets: for each, its load (the old target
 * sampled, into temporaries) or its clear words, then the outputs. In the
 * common store target t's texture state or clear words at dword 8t, the
 * nearest sampler behind them; the coordinate scale is in the program.
 */
static VkResult
g9p_background_mrt(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_render_pass_info *info,
                   const struct pvr_renderpass_hwsetup_render *hw, unsigned n,
                   struct pvr_render_job *job, struct pvr_pds_upload *up)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_g9p_gfx_programs *p = &device->g9p.gfx;
   uint32_t data[8 * G9P_MAX_HW_TARGETS + 2] = { 0 };
   struct g9p_code *c = calloc(1, sizeof(*c));
   struct pvr_suballoc_bo *bo;
   struct pvr_pds_upload kick;
   /* the targets' count in the key too: RGBA8's output kind is 0 */
   uint64_t key = (uint64_t)G9P_CACHED_BACKGROUND << 60 | (uint64_t)n << 16;
   unsigned tmp = 8, words = 0, loads = 0;
   unsigned at[G9P_MAX_HW_TARGETS];
   VkResult result;

   if (!c)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   c->fragment = true;
   for (unsigned t = 0; t < n; t++) {
      const uint32_t idx = hw->eot_surfaces[t].attachment_idx;

      /* a resolve has no words of its own (g9p_words_surface()) */
      if (hw->eot_surfaces[t].need_resolve)
         continue;
      for (unsigned j = 0; j < hw->color_init_count; j++)
         loads |= (hw->color_init[j].index == idx && hw->color_init[j].op == VK_ATTACHMENT_LOAD_OP_LOAD) << t;
   }
   if (loads) {
      const struct pvr_image_view *v = info->attachments[hw->eot_surfaces[0].attachment_idx];

      key |= (uint64_t)v->vk.extent.width << 40 | (uint64_t)v->vk.extent.height << 26;
      if (job->g9p.samples > 1) {
         /* each sample its own (g9p_ms_load_coords()), the multisampled targets so read */
         g9p_ms_load_coords(c, job->g9p.samples);
         key |= (uint64_t)util_logbase2(job->g9p.samples) << 56;
      } else {
         G9P_EMIT(c, 0x211c, 0x6800);
         g9p_wait(c);
         g9p_convert(c, 2, 0, G9P_U2F);
         g9p_convert(c, 3, 1, G9P_U2F);
         g9p_mov_imm(c, 4, fui(1.0f / (16 * v->vk.extent.width)));
         g9p_mov_imm(c, 5, fui(1.0f / (16 * v->vk.extent.height)));
         g9p_alu2(c, G9P_FMUL, 0, 2, 4, false);
         g9p_alu2(c, G9P_FMUL, 1, 3, 5, false);
      }
   }
   for (unsigned t = 0; t < n; t++) {
      const uint32_t idx = hw->eot_surfaces[t].attachment_idx;
      const struct pvr_image_view *v = info->attachments[idx];
      const enum g9p_output o = g9p_format_output(v->vk.format);
      const unsigned w = g9p_output_words(o);

      if (hw->eot_surfaces[t].need_resolve) {
         key |= (uint64_t)1 << (20 + t);
         continue;
      }

      key |= (uint64_t)(o | (loads >> t & 1) << 3) << (4 * t);
      at[t] = tmp;
      if (loads >> t & 1) {
         uint64_t tex[2];

         PVR_PER_ARCH(g9p_pack_image_view)(v, tex);
         if (job->g9p.samples > 1) {
            g9p_ms_sample(c, o < G9P_OUTPUT_RAW1, tmp, 8 * t, 8 * n);
         } else {
            G9P_EMIT(c, o >= G9P_OUTPUT_RAW1 ? 0xf51a : 0xf518, g9p_sample_w1(tmp, 8 * t),
                     0x8100 | 8 * n, 0x0700, 0x0200);
         }
         memcpy(&data[8 * t], tex, sizeof(tex));
         tmp += 4;
      } else {
         float clear[4] = { 0 };

         for (unsigned j = 0; j < hw->color_init_count; j++) {
            if (hw->color_init[j].index == idx && hw->color_init[j].op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
                idx < info->clear_value_count)
               memcpy(clear, info->clear_values[idx].color.float32, sizeof(clear));
         }
         g9p_pack_clear(v->vk.format, clear, &data[8 * t]);
         for (unsigned k = 0; k < w; k++)
            G9P_EMIT(c, 0x0198, 0x0100 | 2 * (tmp + k), 0x0181 | (8 * t + k) << 2, 0x4100, 0x0154, 0x0038);
         tmp += w;
      }
      words += w;
   }
   if (loads)
      g9p_wait(c);
   data[8 * n] = 0x000e0000;
   data[8 * n + 1] = 0x00c00780;
   {
      unsigned base = 0;

      for (unsigned t = 0; t < n; t++) {
         const unsigned w = g9p_output_words(g9p_format_output(info->attachments[hw->eot_surfaces[t].attachment_idx]->vk.format));

         if (hw->eot_surfaces[t].need_resolve)
            continue;

         for (unsigned k = 0; k < w; k++)
            g9p_alu2(c, G9P_OR, base + k, at[t] + k, at[t] + k, false);
         base += w;
      }
   }
   g9p_end_fragment(c, words);
   result = g9p_cached_kick(device, key, c, 28, &kick);
   free(c);
   if (result != VK_SUCCESS)
      return result;
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, data, 4 * (8 * n + 2), &bo);
   if (result != VK_SUCCESS)
      return result;
   {
      const uint32_t pds[4] = { bo->dev_addr.addr, bo->dev_addr.addr >> 32,
                                doutd_ctrl(0, 8 * n + 2, true), 0 };

      result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, pds, ARRAY_SIZE(pds), 16, NULL, 0, 0, 64, up);
      if (result != VK_SUCCESS)
         return result;
   }
   const uint64_t units = DIV_ROUND_UP(8 * n + 2, 16);

   if (job->g9p.samples > 1) {
      result = g9p_kick_ms(cmd_buffer, &kick, &kick);
      if (result != VK_SUCCESS)
         return result;
   }
   job->g9p.bgnd[0] = (uint64_t)p->dma.code_offset << 32 | kick.data_offset;
   job->g9p.bgnd[1] = 0;
   job->g9p.bgnd[2] = up->data_offset;
   job->g9p.bgnd[3] = units * 0x0080000000800000ull;
   return VK_SUCCESS;
}

/*
 * Where the end of tile stores colour target @t, at @addr in its level. Its
 * emit takes only a 64-byte aligned address: a level at 0x1550 in a 64x16
 * RGBA8 chain (2x1) or at 0xa0 in a 16x2 one (4x1) kept none of a render's
 * pixels, where every level at a multiple of 64 bytes was exact, and the
 * sampler reads them all where they are. Such levels (a chain's tail, past
 * its first level under 64 bytes) store to a scratch slot instead, which
 * g9p_colour_scratch() fills from the level before the render and copies
 * back after it. Not with multiview: the views share the slot.
 */
static uint64_t
g9p_eot_addr(struct pvr_cmd_buffer *cmd_buffer, const struct pvr_renderpass_hwsetup_render *hw,
             struct pvr_render_job *job, unsigned t, uint64_t addr)
{
   uint64_t scratch;

   if (!(addr & 63))
      return addr;
   if (util_bitcount(hw->view_mask) > 1) {
      mesa_logw_once("G9P: multiview render into a level not 64-byte aligned");
      return addr;
   }
   scratch = PVR_PER_ARCH(g9p_zls_scratch)(cmd_buffer->device);
   if (!scratch)
      return addr;
   job->g9p.colour_scratch |= BITFIELD_BIT(t);
   return g9p_colour_scratch_slot(scratch, t);
}

static VkResult
g9p_job_init_targets(struct pvr_cmd_buffer *cmd_buffer,
                     const struct pvr_renderpass_hwsetup_render *hw_render,
                     struct pvr_render_job *job);

/*
 * A render's job. With target groups (g9p_render_groups()) the same for each group's
 * surfaces alone, a render each (pvr_process_graphics_cmd()): only the last stores depth
 * and stencil, the others load what the render started with.
 */
VkResult
PVR_PER_ARCH(g9p_job_init)(struct pvr_cmd_buffer *cmd_buffer,
                           const struct pvr_renderpass_hwsetup_render *hw_render,
                           struct pvr_render_job *job)
{
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   unsigned masks[G9P_MAX_GROUPS];
   const unsigned n = g9p_render_groups(info, hw_render, masks);

   job->g9p_groups = 1;
   if (n <= 1)
      return g9p_job_init_targets(cmd_buffer, hw_render, job);
   for (unsigned g = n; g-- > 0;) {
      struct pvr_renderpass_hwsetup_render part = *hw_render;
      struct pvr_renderpass_hwsetup_eot_surface eot[2 * G9P_MAX_TARGETS];
      struct pvr_renderpass_colorinit init[2 * G9P_MAX_TARGETS];
      VkResult result;

      part.eot_surfaces = eot;
      part.color_init = init;
      part.eot_surface_count = 0;
      part.color_init_count = 0;
      for (unsigned t = 0; t < hw_render->eot_surface_count && part.eot_surface_count < ARRAY_SIZE(eot); t++) {
         /* a surface's colour target, a resolve's its source's */
         const unsigned s = g9p_words_surface(hw_render, t);
         unsigned j = 0;

         for (unsigned k = 0; k < s; k++)
            j += !hw_render->eot_surfaces[k].need_resolve;
         if (masks[g] >> j & 1)
            eot[part.eot_surface_count++] = hw_render->eot_surfaces[t];
      }
      for (unsigned i = 0; i < hw_render->color_init_count && part.color_init_count < ARRAY_SIZE(init); i++) {
         for (unsigned t = 0; t < part.eot_surface_count; t++) {
            if (!eot[t].need_resolve && eot[t].attachment_idx == hw_render->color_init[i].index) {
               init[part.color_init_count++] = hw_render->color_init[i];
               break;
            }
         }
      }
      result = g9p_job_init_targets(cmd_buffer, &part, job);
      if (result != VK_SUCCESS)
         return result;
      if (job->g9p.colour_scratch)
         mesa_logw_once("G9P: target groups with a level the end of tile can't store to");
      job->g9p.zs_keep = g + 1 < n;
      job->g9p_group[g] = job->g9p;
      job->g9p_group_eot_data[g] = job->view_state.view[0].pds_pixel_event_data_offset;
   }
   job->g9p_groups = n;
   return VK_SUCCESS;
}

static VkResult
g9p_job_init_targets(struct pvr_cmd_buffer *cmd_buffer,
                     const struct pvr_renderpass_hwsetup_render *hw_render,
                     struct pvr_render_job *job)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_g9p_gfx_programs *p = &device->g9p.gfx;
   const struct pvr_render_pass_info *info = &cmd_buffer->state.render_pass_info;
   float clear[4] = { 0, 0, 0, 0 };
   struct pvr_suballoc_bo *bo;
   struct pvr_pds_upload up;
   uint32_t image[8 * G9P_MAX_HW_TARGETS];
   VkResult result;

   result = g9p_ds_check(cmd_buffer, hw_render);
   if (result != VK_SUCCESS)
      return result;

   /*
    * Targets past what a pixel holds take no part in the pixel's storage, end of tile or
    * background; the CPU clears them before the job. Everything below sees the others.
    */
   struct pvr_renderpass_hwsetup_render live_render = *hw_render;
   struct pvr_renderpass_hwsetup_eot_surface live_eot[G9P_MAX_HW_TARGETS];
   struct pvr_renderpass_colorinit live_init[G9P_MAX_HW_TARGETS];
   const unsigned overflow = g9p_hw_overflow(info, hw_render);
   /* resolves by transfer (more surfaces than an end of tile stores): no part of it either */
   unsigned by_transfer = 0;

   for (unsigned t = 0; t < hw_render->eot_surface_count; t++) {
      if (hw_render->eot_surfaces[t].need_resolve &&
          hw_render->eot_surfaces[t].resolve_type == PVR_RESOLVE_TYPE_TRANSFER)
         by_transfer |= BITFIELD_BIT(t);
   }
   if (overflow || by_transfer) {
      live_render.eot_surfaces = live_eot;
      live_render.color_init = live_init;
      live_render.eot_surface_count = 0;
      live_render.color_init_count = 0;
      for (unsigned t = 0; t < hw_render->eot_surface_count; t++) {
         if (!((overflow | by_transfer) >> t & 1) && live_render.eot_surface_count < G9P_MAX_HW_TARGETS)
            live_eot[live_render.eot_surface_count++] = hw_render->eot_surfaces[t];
      }
      for (unsigned i = 0; i < hw_render->color_init_count; i++) {
         const struct pvr_renderpass_colorinit *init = &hw_render->color_init[i];
         bool past = false;

         u_foreach_bit (t, overflow)
            past |= hw_render->eot_surfaces[t].attachment_idx == init->index;
         if (!past) {
            if (live_render.color_init_count < G9P_MAX_HW_TARGETS)
               live_init[live_render.color_init_count++] = *init;
         } else if (init->op == VK_ATTACHMENT_LOAD_OP_CLEAR && init->index < info->clear_value_count) {
            g9p_fill_target(cmd_buffer, info->attachments[init->index],
                            info->clear_values[init->index].color.uint32);
         }
      }
      hw_render = &live_render;
   }

   const unsigned eot_targets = MIN2(hw_render->eot_surface_count, G9P_MAX_HW_TARGETS);

   memset(&job->g9p, 0, sizeof(job->g9p));
   job->g9p.enabled = true;
   job->g9p.samples = hw_render->sample_count;
   if (!util_is_power_of_two_nonzero(hw_render->sample_count) || hw_render->sample_count > 8)
      return g9p_feature_error(cmd_buffer, "G9P: %u samples", hw_render->sample_count);

   /* multiview: each view's job stores to its own layer */
   u_foreach_bit (view, MAX2(hw_render->view_mask, 1)) {
      if (hw_render->eot_surface_count) {
         const struct pvr_image_view *iview =
            info->attachments[hw_render->eot_surfaces[0].attachment_idx];
         const struct pvr_image *image_obj = pvr_image_view_get_image(iview);
         const struct pvr_image_plane *plane = pvr_single_plane_const(image_obj);
         const uint64_t addr = pvr_image_addr(image_obj).addr + plane->offset +
                               plane->mip_levels[iview->vk.base_mip_level].offset +
                               (iview->vk.base_array_layer + view) * plane->layer_size;

         if (!g9p_image_format(iview->vk.format))
            mesa_logw_once("G9P: render target format %s stored as BGRA8",
                           vk_Format_to_str(iview->vk.format));
         const bool linear = image_obj->memlayout == PVR_MEMLAYOUT_LINEAR;
         const uint32_t pitch = plane->mip_levels[iview->vk.base_mip_level].pitch;

         if (linear && pitch % 64)
            mesa_logw("G9P: linear render target pitch %u is not a multiple of 64", pitch);
         job->g9p.target_addr = addr;
         job->g9p.target_pitch = pitch;
         job->g9p.target_linear = linear;
         pack_image_state(image, g9p_eot_addr(cmd_buffer, hw_render, job, 0, addr),
                          iview->vk.extent.width, iview->vk.extent.height, linear, pitch,
                          g9p_eot_format(iview->vk.format, image_obj->vk.samples));
         if (image_obj->vk.samples > 1)
            image[0] = (image[0] & ~0xfu) | 0x0c; /* 2D multisample, twiddled (iOS msaa4-store) */
         /* the other targets' blocks: their state, their output-half offset (PR #6) */
         for (unsigned t = 1; t < eot_targets; t++) {
            const struct pvr_image_view *v = info->attachments[hw_render->eot_surfaces[t].attachment_idx];
            const struct pvr_image *im = pvr_image_view_get_image(v);
            const struct pvr_image_plane *pl = pvr_single_plane_const(im);

            pack_image_state(&image[8 * t],
                             g9p_eot_addr(cmd_buffer, hw_render, job, t,
                                          pvr_image_addr(im).addr + pl->offset +
                                             pl->mip_levels[v->vk.base_mip_level].offset +
                                             (v->vk.base_array_layer + view) * pl->layer_size),
                             v->vk.extent.width, v->vk.extent.height,
                             im->memlayout == PVR_MEMLAYOUT_LINEAR,
                             pl->mip_levels[v->vk.base_mip_level].pitch,
                             g9p_eot_format(v->vk.format, im->vk.samples));
            if (im->vk.samples > 1)
               image[8 * t] = (image[8 * t] & ~0xfu) | 0x0c;
            image[8 * t + 6] = 2 * g9p_render_words(info, hw_render, g9p_words_surface(hw_render, t));
            image[8 * t - 1] = 0xffffffff;
         }
         job->g9p.width = iview->vk.extent.width;
         job->g9p.height = iview->vk.extent.height;
      } else {
         memset(image, 0, sizeof(image));
         /*
          * No colour attachment (a depth/stencil-only pass): the render's own
          * extent, as its render target dataset's. Left at 0, the region
          * array was sized for 32x32 and a larger pass hung its fragment job
          * (glmark2 [shadow], a 1600x1200 depth-only pass; orchard#183).
          */
         job->g9p.width = info->rstate->width;
         job->g9p.height = info->rstate->height;
      }
      const unsigned eot_dwords = 8 * MAX2(eot_targets, 1) - 1;

      result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, image, 4 * eot_dwords, &bo);
      if (result != VK_SUCCESS)
         return result;
      {
         /* the targets of 32-bit channels, whose emit says so */
         unsigned raw = 0;

         for (unsigned t = 0; t < eot_targets; t++) {
            const VkFormat f =
               info->attachments[hw_render->eot_surfaces[t].attachment_idx]->vk.format;

            /* several samples: the emit of 16-bit channels (g9p_eot_format()) */
            if (g9p_format_output(f) >= G9P_OUTPUT_RAW1 && job->g9p.samples == 1)
               raw |= BITFIELD_BIT(t);
         }

         const uint32_t data[8] = { bo->dev_addr.addr, bo->dev_addr.addr >> 32,
                                    doutd_ctrl(0, eot_dwords, true), 0,
                                    usc_offset(device, eot_targets > 1
                                                          ? (job->g9p.samples > 1 ? p->eot_mrt_ms_usc[eot_targets][raw]
                                                                                   : p->eot_mrt_usc[eot_targets][raw])
                                                          : (job->g9p.samples > 1 ? p->eot_ms_usc[raw & 1]
                                                                                   : p->eot_usc[raw & 1])),
                                    usc_temps(8), 0, 0 };

         result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, NULL,
                                                 0, 0, 64, &up);
         if (result != VK_SUCCESS)
            return result;
      }
      job->view_state.view[view].pds_pixel_event_data_offset = up.data_offset;
   }
   job->g9p.eot_code = p->eot.code_offset;
   /* twice DIV_ROUND_UP(dwords, 16) at bit 9 (Apple's 0x402, 0x402, 0x802) */
   job->g9p.eot_info = eot_targets > 2 ? 0x802 : 0x402;
   {
      /*
       * Pipelines compiled for subpasses with unstored (DONT_CARE) MRT targets
       * still emit their full non-overflow pixel word count, so size the
       * partition to cover both the EOT targets and the job's fragment shaders.
       */
      const unsigned words = MAX2(g9p_render_words(info, hw_render, hw_render->eot_surface_count),
                                  job->g9p_draws.max_fs_words);

      job->g9p.pixel_width = words > 4 ? 8 : words > 2 ? 4 : 2;
   }

   /*
    * Background object. Load op load: the load shader with the target's own
    * texture state (dwords 0-7), a nearest/clamp sampler (8-9) and its
    * coordinate scale (12-13) in the common store. Otherwise the clear
    * colour of the first colour attachment (dwords 0-3) and the clear
    * shader; load ops other than these clear to transparent black.
    */
   /*
    * A render area that ends inside tiles: the tiles' pixels outside it keep their
    * contents, which only a load does (tiles are drawn and stored whole). Load op don't
    * care loads them then (vk_meta's blits render into their rectangle with it; without
    * the load the rest of each edge tile came out white).
    */
   bool partial_tiles = false;

   if (hw_render->eot_surface_count && !getenv("G9P_NO_PARTIAL_LOAD")) {
      const struct pvr_image_view *iv = info->attachments[hw_render->eot_surfaces[0].attachment_idx];
      const VkRect2D *ra = &info->render_area;
      const uint32_t x1 = ra->offset.x + ra->extent.width, y1 = ra->offset.y + ra->extent.height;

      partial_tiles = (ra->offset.x % 32) || (ra->offset.y % 32) ||
                      ((x1 % 32) && x1 < iv->vk.extent.width) ||
                      ((y1 % 32) && y1 < iv->vk.extent.height);
   }
   const bool load = hw_render->eot_surface_count &&
                     ((hw_render->color_init_count &&
                       hw_render->color_init[0].op == VK_ATTACHMENT_LOAD_OP_LOAD) ||
                      (partial_tiles && (!hw_render->color_init_count ||
                                         hw_render->color_init[0].op != VK_ATTACHMENT_LOAD_OP_CLEAR)));
   uint32_t bg[16] = { 0 };
   unsigned bg_dwords = 4;

   if (load) {
      const struct pvr_image_view *iview =
         info->attachments[hw_render->eot_surfaces[0].attachment_idx];
      uint64_t tex[2];

      PVR_PER_ARCH(g9p_pack_image_view)(iview, tex);
      memcpy(bg, tex, sizeof(tex));
      {
         /*
          * A level above 0 of a twiddled chain: the level as the end of tile stores it, a
          * single-level texture of its own size at its own address. Through the chain's
          * state (level 0's size, the base level field) the load read other texels: copies
          * into level 2 left the rest of their edge tiles green.
          */
         const struct pvr_image *img = pvr_image_view_get_image(iview);
         const struct pvr_image_plane *pl = pvr_single_plane_const(img);

         if (iview->vk.base_mip_level && img->memlayout == PVR_MEMLAYOUT_TWIDDLED &&
             img->vk.samples == VK_SAMPLE_COUNT_1_BIT) {
            const uint64_t level_addr = pvr_image_addr(img).addr + pl->offset +
                                        pl->mip_levels[iview->vk.base_mip_level].offset +
                                        iview->vk.base_array_layer * pl->layer_size;
            const uint32_t lw = iview->vk.extent.width, lh = iview->vk.extent.height;

            bg[0] = (bg[0] & ~(0x1fu << 27) & ~7u) | 2u | (lw - 1) << 27;
            bg[1] = (lw - 1) >> 5 | (lh - 1) << 9;
            bg[2] = (uint32_t)(level_addr >> 1);
            bg[3] = (uint32_t)(level_addr >> 33);
         }
      }
      bg[8] = 0x000e0000;
      bg[9] = 0x00c00780;
      bg[12] = fui(1.0f / (16 * iview->vk.extent.width));
      bg[13] = fui(1.0f / (16 * iview->vk.extent.height));
      bg_dwords = 16;
   } else if (hw_render->color_init_count &&
              hw_render->color_init[0].op == VK_ATTACHMENT_LOAD_OP_CLEAR &&
              hw_render->color_init[0].index < info->clear_value_count) {
      memcpy(clear, info->clear_values[hw_render->color_init[0].index].color.float32,
             sizeof(clear));
   }
   job->g9p.load = load;
   job->g9p.load_op = !hw_render->eot_surface_count ? VK_ATTACHMENT_LOAD_OP_CLEAR
                      : load ? VK_ATTACHMENT_LOAD_OP_LOAD
                      : hw_render->color_init_count ? (int)hw_render->color_init[0].op
                                                    : G9P_LOAD_OP_NONE;
   if (!load)
      memcpy(bg, clear, sizeof(clear));
   const VkFormat bg_format = hw_render->eot_surface_count
                                 ? info->attachments[hw_render->eot_surfaces[0].attachment_idx]->vk.format
                                 : VK_FORMAT_B8G8R8A8_UNORM;
   const enum g9p_output bg_output = g9p_format_output(bg_format);
   const bool bg_raw = !load && g9p_clear_is_raw(bg_format);

   if (bg_raw)
      g9p_pack_clear(bg_format, clear, bg);
   result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, bg, 4 * bg_dwords, &bo);
   if (result != VK_SUCCESS)
      return result;
   {
      const uint32_t data[4] = { bo->dev_addr.addr, bo->dev_addr.addr >> 32,
                                 doutd_ctrl(0, bg_dwords, true), 0 };

      result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, NULL,
                                              0, 0, 64, &up);
      if (result != VK_SUCCESS)
         return result;
   }
   /*
    * Multiview loads: each view's job loads its own layer, a 2D state at that layer's
    * address (the address in the state's second qword, >> 1)
    */
   if (load && util_bitcount(hw_render->view_mask) > 1) {
      const struct pvr_image_view *iview =
         info->attachments[hw_render->eot_surfaces[0].attachment_idx];
      const struct pvr_image_plane *plane =
         pvr_single_plane_const(pvr_image_view_get_image(iview));

      if (eot_targets > 1)
         mesa_logw_once("G9P: multiview loads of several targets load the first layer");
      u_foreach_bit (view, hw_render->view_mask) {
         uint32_t vbg[16];
         uint64_t tex[2];
         struct pvr_suballoc_bo *vbo;
         struct pvr_pds_upload vup;

         memcpy(vbg, bg, sizeof(vbg));
         memcpy(tex, bg, sizeof(tex));
         tex[0] = (tex[0] & ~7ull) | 2;
         tex[1] = (tex[1] & ~((uint64_t)0x3fff << 47)) + ((uint64_t)view * plane->layer_size >> 1);
         memcpy(vbg, tex, sizeof(tex));
         result = pvr_arch_cmd_buffer_upload_general(cmd_buffer, vbg, 4 * bg_dwords, &vbo);
         if (result != VK_SUCCESS)
            return result;
         const uint32_t data[4] = { vbo->dev_addr.addr, vbo->dev_addr.addr >> 32,
                                    doutd_ctrl(0, bg_dwords, true), 0 };

         result = pvr_arch_cmd_buffer_upload_pds(cmd_buffer, data, ARRAY_SIZE(data), 16, NULL,
                                                 0, 0, 64, &vup);
         if (result != VK_SUCCESS)
            return result;
         job->g9p.bgnd_data_view[view] = vup.data_offset;
      }
   }
   if (eot_targets > 1) {
      result = g9p_background_mrt(cmd_buffer, info, hw_render, eot_targets, job, &up);
      if (result != VK_SUCCESS)
         return result;
   } else {
   struct pvr_pds_upload bg_kick = load && job->g9p.samples > 1 ? p->load_ms_kick[util_logbase2(job->g9p.samples) - 1][bg_output]
                                   : load   ? p->load_kick[bg_output]
                                   : bg_raw ? p->clear_raw_kick[bg_output]
                                            : p->clear_kick;

   if (job->g9p.samples > 1) {
      result = g9p_kick_ms(cmd_buffer, &bg_kick, &bg_kick);
      if (result != VK_SUCCESS)
         return result;
   }
   job->g9p.bgnd[0] = (uint64_t)p->dma.code_offset << 32 | bg_kick.data_offset;
   job->g9p.bgnd[1] = 0;
   job->g9p.bgnd[2] = up.data_offset;
   job->g9p.bgnd[3] = 0x0080000000800000ull;
   }
   dump32("image state", 0, image, 8);
   dump_pds("clear dma", &up);
   return VK_SUCCESS;
}

/* --- Job streams (the kernel's Apple extension, as pvr-tri builds them) --- */

struct g9p_stream {
   uint8_t *buf;
   uint32_t len, size;
};

static void
put(struct g9p_stream *s, const void *p, uint32_t size, uint32_t align)
{
   s->len = ALIGN_POT(s->len, align);
   assert(s->len + size <= s->size);
   memcpy(s->buf + s->len, p, size);
   s->len += size;
}

static void
put32(struct g9p_stream *s, uint32_t v)
{
   put(s, &v, 4, 4);
}

static void
put64(struct g9p_stream *s, uint64_t v)
{
   put(s, &v, 8, 8);
}

#define G9P_EXTHDR_APPLE (BITFIELD_BIT(29) | 1u)

/* A context store/resume pair as the registers take it: {sizes, code, data << 32 | sizes} */
static uint64_t
ctx_pds(uint64_t sizes, uint32_t data)
{
   return (uint64_t)data << 32 | sizes;
}

uint32_t
PVR_PER_ARCH(g9p_geom_stream)(const struct pvr_device *device,
                              const struct pvr_render_job *job, uint8_t *buf, uint32_t size)
{
   const struct pvr_g9p_gfx_programs *p = &device->g9p.gfx;
   const uint32_t halt = p->halt.code_offset, data = p->stream_out.data_offset;
   const uint64_t ctx = p->ctx_state->dev_addr.addr;
   struct g9p_stream s = { .buf = buf, .len = 8, .size = size };

   put64(&s, job->ctrl_stream_addr.addr); /* VDM control stream base */
   put64(&s, 0);                          /* border colour table */
   put32(&s, 2);                          /* PPP_CTRL */
   put32(&s, job->geometry_terminate ? 0x20000 : 0); /* TE_PSG: complete on terminate */
   put32(&s, 0);
   put32(&s, 0);
   *(uint32_t *)buf = s.len;

   put32(&s, G9P_EXTHDR_APPLE);
   put64(&s, 0x1e3ce508); /* 0xc90 */
   put64(&s, ctx + 0x200);
   put64(&s, ctx);
   /* context store / resume: HALT (they run only on a context switch) */
   put64(&s, 0x0003000524001002ull);
   put64(&s, halt);
   put64(&s, ctx_pds(0x4820, data));
   put64(&s, 0x0003002121001002ull);
   put64(&s, halt);
   put64(&s, ctx_pds(0x4820, data));
   put64(&s, p->vdm_end.data_offset); /* 0x470 */
   put64(&s, 0);                      /* 0x418 */
   put64(&s, ctx_pds(0x20000001, data | 5));
   put64(&s, halt);
   put64(&s, ctx_pds(0x20000001, data | 1));
   put64(&s, halt);
   put64(&s, 0);
   put64(&s, 0);
   for (unsigned i = 0; i < 6; i++)
      put64(&s, 0); /* cluster */
   put32(&s, (uint32_t)g9p_positions(job->g9p.samples)); /* 0xc78 */
   dump32("geom stream", 0, (const uint32_t *)buf, s.len / 4);
   return s.len;
}

/*
 * D16, S8 and D32F_S8 attachments, ported from the A9 (G5P) driver
 * (OrchardLinux/mesa PR #5, Berkay Kösebay), packed from Rogue's fields:
 *  - ZLSCTL takes the plane format (D16 16BITINT, the others F32Z) and,
 *    with a stencil aspect, the stencil load/store enables; the force bits
 *    follow either aspect;
 *  - stencil is a plane of its own, one byte per pixel, with its own load
 *    and store base (the base's enable bit set: the plane holds no depth).
 *    D32F_S8 keeps its depth plane first and the stencil plane in the
 *    second half of the image's eight bytes per pixel. Upstream's Rogue
 *    layout for D32F_S8 is F64Z, depth and stencil interleaved; which one
 *    the A10 uses is not known, and this one is the A9's;
 *  - the background depth is in the plane's format (D16: 1.0 is 0xffff);
 *    ISP_BGOBJVALS takes the stencil clear;
 *  - a stencil test sets ISPCTL bpres and two_sided and per-face ISPA/ISPB
 *    words (Rogue's fields, VkStencilOp's numbering), as Apple's A9 driver
 *    emits them (the A9 driver).
 * As iOS: ZLS loads and stores twiddled with the extents in ZLSCTL 0, and
 * ISP_ZLS_PIXELS in 0xfd0 sizes the surface. Earlier notes say a stencil base breaks the depth load "even
 * with stencil off in ZLSCTL": here a stencil base is set only for a render
 * whose attachment has a stencil aspect, with the stencil enables on.
 * Never 24-bit depth: X8_D24 crashed the A10's GFX firmware (glmark2), and
 * Zink renders GL's DEPTH24_STENCIL8 with D32F_S8.
 * Sampled as the matching colour format.
 * Sides under 32 pixels: the ZLS writes whole 32-pixel tiles, so such an
 * image is allocated with them (pvr_image.c). In a chain of levels, a depth
 * plane alone takes its level's exact size instead, and stencil levels under
 * 32 pixels are refused by name.
 */

/*
 * The ZLS's surface: the attachment's level and layer, at the offsets the
 * sampler reads them from (g9p_pack_image_view())
 */
static uint64_t
g9p_ds_addr(const struct pvr_render_job *job)
{
   const struct pvr_image_view *iview = job->ds.iview;
   const struct pvr_image *img;
   const struct pvr_image_plane *pl;

   if (job->ds.g9p_scratch)
      return job->ds.g9p_scratch;
   if (!iview)
      return job->ds.addr.addr;
   img = pvr_image_view_get_image(iview);
   pl = pvr_single_plane_const(img);
   return pvr_image_addr(img).addr + pl->offset + pl->mip_levels[iview->vk.base_mip_level].offset +
          iview->vk.base_array_layer * pl->layer_size;
}

/* The stencil plane's offset in a D32F_S8 image: the second half, after the depth's whole chain */
static uint64_t
g9p_ds_stencil_offset(const struct pvr_image *img)
{
   return img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT
             ? img->total_size / 2
             : 0;
}


/* The ZLS words of a render's depth/stencil attachment, or false for D32F alone */
static bool
g9p_ds_zls(const struct pvr_render_job *job, uint64_t *zlsctl, uint64_t *stencil_base,
        uint32_t *bgobjdepth, uint32_t *bgobjvals)
{
   const struct pvr_image_view *iview = job->ds.iview;
   const struct pvr_image *img;
   const VkFormat f = iview ? iview->vk.format : VK_FORMAT_UNDEFINED;

   if ((!job->has_depth_attachment && !job->has_stencil_attachment) || !iview)
      return false;
   img = pvr_image_view_get_image(iview);
   /*
    * Through arrays and memcpy(): the packs write dwords, and through a uint64_t *
    * the compiler keeps the variable's old value (strict aliasing).
    */
   uint32_t ctl[2], base[2] = { 0, 0 };

   pvr_csb_pack (&ctl, CR_ISP_ZLSCTL, z) {
      z.zloadformat = z.zstoreformat = f == VK_FORMAT_D16_UNORM
                                          ? ROGUE_CR_ZLS_FORMAT_TYPE_16BITINT
                                          : ROGUE_CR_ZLS_FORMAT_TYPE_F32Z;
      z.zloaden = job->has_depth_attachment && job->ds.load.d;
      z.zstoreen = job->has_depth_attachment && job->ds.store.d && !job->g9p.zs_keep;
      z.sloaden = job->has_stencil_attachment && job->ds.load.s;
      z.sstoreen = job->has_stencil_attachment && job->ds.store.s && !job->g9p.zs_keep;
      z.forcezload = z.zloaden || z.sloaden;
      z.forcezstore = z.zstoreen || z.sstoreen;
      z.loadtwiddled = z.storetwiddled = true;
   }
   memcpy(zlsctl, ctl, sizeof(ctl));
   if (job->has_stencil_attachment) {
      pvr_csb_pack (&base, CR_ISP_STENCIL_LOAD_BASE, s) {
         s.addr = PVR_DEV_ADDR(g9p_ds_addr(job) + (job->ds.g9p_scratch ? job->ds.g9p_scratch_stencil
                                                                       : g9p_ds_stencil_offset(img)));
         s.enable = true;
      }
   }
   memcpy(stencil_base, base, sizeof(base));
   /* The clear in the plane's format: D16 as its integer (iOS `dsreload16`: 0000ffff) */
   *bgobjdepth = f == VK_FORMAT_D16_UNORM
                    ? (uint32_t)lroundf(CLAMP(job->ds_clear_value.depth, 0.0f, 1.0f) * 65535.0f)
                    : fui(job->ds_clear_value.depth);
   pvr_csb_pack (bgobjvals, CR_ISP_BGOBJVALS, v) {
      v.enablebgtag = true;
      v.mask = true;
      v.stencil = job->has_stencil_attachment ? job->ds_clear_value.stencil & 0xff : 0;
   }
   return true;
}

/*
 * ISP_ZLS_PIXELS (0xfd0): the surface the ZLS stores, width - 1 | (height - 1) << 15,
 * aligned to 32 with a stencil plane or a side under 32 (iOS's FramebufferGen2; `depth`
 * capture 0x001f803f for 64x64). 0xfd8 is not this word: it is the output partition count.
 */
static uint64_t
g9p_zls_pixels(const struct pvr_render_job *job)
{
   if (!job->has_depth_attachment && !job->has_stencil_attachment)
      return 0;
   const bool stencil = job->ds.iview && vk_format_has_stencil(job->ds.iview->vk.format);
   uint32_t w = job->ds.physical_extent.width, h = job->ds.physical_extent.height;

   /*
    * A depth plane alone in a chain of levels: its level's exact size, the
    * ZLS stores a level smaller than a tile then (measured down to 1x1),
    * where the whole tiles would reach into the next level
    */
   if (!stencil && job->ds.iview &&
       pvr_image_view_get_image(job->ds.iview)->vk.mip_levels > 1)
      return (w - 1) | (uint64_t)(h - 1) << 15;
   if (stencil || w < 32 || h < 32) {
      w = ALIGN_POT(w, 32);
      h = ALIGN_POT(h, 32);
   }
   return (w - 1) | (uint64_t)(h - 1) << 15;
}

/* The render loads or stores a depth/stencil plane */
static bool
g9p_zls_used(const struct pvr_render_job *job)
{
   return job->ds.load.d || job->ds.load.s || job->ds.store.d || job->ds.store.s;
}

uint32_t
PVR_PER_ARCH(g9p_frag_stream)(const struct pvr_device *device,
                              const struct pvr_render_job *job, uint8_t *buf, uint32_t size)
{
   const uint32_t w = MAX2(job->g9p.width, 32), h = MAX2(job->g9p.height, 32);
   struct g9p_stream s = { .buf = buf, .len = 8, .size = size };
   const float t15 = tanf(15.0f * M_PI / 180.0f), t60 = tanf(60.0f * M_PI / 180.0f);

   /*
    * ISP scissor table base, then the dbias and occlusion query bases,
    * ZLSCTL and the depth and stencil load/store bases (the kernel puts the
    * depth base into both 0xf50 and 0xf60). ZLSCTL as Rogue's (`depth`
    * capture: 0x000a2004, store twiddled and load twiddled, Z store and its
    * force bit, format F32Z) with the extent in 32-pixel tiles minus one,
    * which iPadOS's userspace passes as pixels (0x001f803f for 64x64).
    */
   put64(&s, job->scissor_table_addr.addr);
   put64(&s, job->depth_bias_table_addr.addr);
   put64(&s, job->g9p.oclqry_base);
   uint64_t zlsctl = 0, stencil_base = 0;
   uint32_t bgobjdepth = job->has_depth_attachment ? fui(job->ds_clear_value.depth) : 0x3f800000;
   uint32_t bgobjvals = 0x300;

   g9p_ds_zls(job, &zlsctl, &stencil_base, &bgobjdepth, &bgobjvals);
   put64(&s, zlsctl);
   put64(&s, job->has_depth_attachment ? g9p_ds_addr(job) : 0);
   /*
    * The stencil base. The kernel's Apple record takes the depth base for
    * 0xf50/0xf58 (Z load and store) and this one for 0xf60/0xf68; a stencil
    * base set here breaks the depth load even with stencil off in ZLSCTL,
    * so only attachments with a stencil aspect have one.
    */
   put64(&s, stencil_base);
   for (unsigned i = 0; i < 8 * 3; i++)
      put64(&s, 0); /* PBE words: in the image state instead */
   put64(&s, 0);
   for (unsigned i = 0; i < 6; i++)
      put64(&s, 0); /* Rogue background words: in the extension instead */
   for (unsigned i = 0; i < 8; i++)
      put32(&s, 0); /* USC clear registers */
   put32(&s, 0);
   put32(&s, bgobjdepth); /* ISP_BGOBJDEPTH: the depth clear */
   put32(&s, bgobjvals);  /* ISP_BGOBJVALS */
   /* ISP_AA: log2 of the samples */
   put32(&s, util_logbase2(job->g9p.samples));
   /*
    * ISP_CTL: bit 17 (Rogue's process_empty_tiles) runs the background object
    * on tiles without geometry too; without it a render's clear reaches
    * only the tiles a primitive touched (pvr-tri TRI_NODRAW). A render that
    * loads its target leaves it off: tiles no draw reaches (outside every
    * draw's region clip) are neither loaded nor stored and keep their
    * memory, which is the load's result anyway. So does a render whose
    * target has no load op (don't care): its old contents are undefined,
    * and Hyprland's blur renders this way over the whole screen to draw a
    * small damaged part. G9P_ALL_TILES=1 keeps it on.
    */
   {
      /* Several samples: the low bits 7, and the partition mode of the output below */
      const bool ms = job->g9p.samples > 1;
      const uint32_t ctl = (job->g9p.load || job->g9p.load_op == G9P_LOAD_OP_NONE) && !getenv("G9P_ALL_TILES")
                              ? 0x21000f
                              : 0x23000f;

      put32(&s, !ms ? ctl : (ctl & ~(0xfu | BITFIELD_BIT(21))) | 0x7 | (job->g9p.pixel_width == 8 ? 0 : BITFIELD_BIT(21)));
   }
   put32(&s, job->g9p.eot_info); /* EVENT_PIXEL_PDS_INFO */
   put32(&s, 0);
   put32(&s, job->view_state.view[job->view_state.view_index].pds_pixel_event_data_offset);
   put32(&s, 0);
   put32(&s, 0);
   *(uint32_t *)buf = s.len;

   put32(&s, G9P_EXTHDR_APPLE);
   put64(&s, g9p_positions(job->g9p.samples)); /* 0xfa8 sample positions */
   for (unsigned i = 0; i < 4; i++) {
      const uint32_t view_data = job->g9p.bgnd_data_view[job->view_state.view_index];

      put64(&s, i == 2 && view_data ? view_data : job->g9p.bgnd[i]);
   }
   for (unsigned i = 0; i < 6; i++)
      put64(&s, 0);     /* cluster 0 */
   /*
    * Pixel output: partitions from the output width, the same in 0xfd8 (without
    * a depth buffer), 0x4070 and each core's word (PR #74's g5p_ru_fill_3d_width(),
    * Apple's table by width; iOS record +0x6ec): 0x1d3 is width 4
    */
   /* tiles of 2048 samples when multisampled: 32 x 32 pixels at 2x, 32 x 16 at 4x, 16 x 16 at 8x */
   const unsigned output_count = 0x4000 / (job->g9p.pixel_width << (job->g9p.samples > 1 ? 11 : 10));
   const unsigned output_code = job->g9p.pixel_width == 8 ? 0x20 : job->g9p.pixel_width == 4 ? 0x10 : 0;

   for (unsigned i = 0; i < 6; i++)
      put64(&s, output_code | (output_count - 1) << 7 | 0x43); /* cluster 1 */
   put64(&s, g9p_zls_pixels(job)); /* 0xfd0 */
   put32(&s, job->g9p.eot_code);
   /*
    * ISP_RGN: the dwords of one macrotile's region array: tiles per
    * macrotile (32x32 tiles, macrotiles of round_up(ceil(tiles / 4), 4) as
    * the kernel's HWRT dataset) x the region header size. iPadOS's 0x14 is
    * 4x4 tiles of 5 bytes; a fixed 0x14 hangs above 512 pixels.
    */
   {
      const uint32_t mx = ALIGN_POT(DIV_ROUND_UP(DIV_ROUND_UP(w, 32), 4), 4);
      const uint32_t my = ALIGN_POT(DIV_ROUND_UP(DIV_ROUND_UP(h, 32), 4), 4);

      /*
       * Several samples are tiles of tiles, 1x2 at 2x, 2x2 at 4x (PR #6's
       * g5p_ru_rt_derive_samples()) and 2x4 at 8x, as the kernel's TE_AA has them
       */
      put32(&s, DIV_ROUND_UP(mx * my * job->g9p.samples *
                                rogue_get_region_header_size(&device->pdevice->dev_info),
                             4));
   }
   put32(&s, 0x1f); /* 0x6d0 */
   put32(&s, output_count > 1 ? 0x408 : 0x204); /* 0x3e00: the mode * 0x204 */
   put32(&s, output_count); /* 0xfd8 */
   put32(&s, output_code >> 4 | 0xf8);
   /* line rasterization (iOS 10): tan 15° / size, tan 60° / size, 16 x width */
   put32(&s, fui(t15 / w));
   put32(&s, fui(t15 / h));
   put32(&s, fui(t60 / w));
   put32(&s, fui(t60 / h));
   put32(&s, fui(16.0f * w));
   put32(&s, fui(t15 / w));
   dump32("frag stream", 0, (const uint32_t *)buf, s.len / 4);
   return s.len;
}
