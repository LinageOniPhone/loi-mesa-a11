/* SPDX-License-Identifier: MIT */
/*
 * Colour formats of Apple's G9P (A10): the image-state key, the same in a
 * texture's state and a render target's. Header-only; the Vulkan driver's
 * image states and its format features both read it, so a format is offered
 * only with its key.
 *
 * The keys are PR #6's A9 table (pvr_g5p_format_table.h, from iOS captures and
 * tests on the A9); the rule reproduces the A10's own captures of BGRA8, RGBA8
 * and RGBA16F. The code is a bit layout | 0x80 signed | 0x100 integer | 0x200
 * float. Layouts: 0x00 8, 0x0a 8_8, 0x28 8_8_8_8, 0x09 16, 0x23 16_16,
 * 0x32 16_16_16_16, 0x21 32, 0x31 32_32, 0x38 32_32_32_32, 0x26 10_10_10_2,
 * 0x25 11_11_10, 0x27 9_9_9_e5, 0x0b 5_6_5, 0x0c 4_4_4_4. Selectors, for R, G,
 * B, A: 0-3 a stored component (0 the lowest field of a packed format), 4 one,
 * 5 zero. Zink and Mesa pick another format for what is not here.
 */
#ifndef G9P_FORMATS_H
#define G9P_FORMATS_H

#include <stdbool.h>
#include <stdint.h>

#include <vulkan/vulkan_core.h>

#define G9P_FORMAT_KEY(code, r, g, b, a)                                                          \
   ((uint32_t)(code) << 5 | (uint32_t)(r) << 15 | (uint32_t)(g) << 18 | (uint32_t)(b) << 21 |     \
    (uint32_t)(a) << 24)
#define G9P_RGBA(code) G9P_FORMAT_KEY(code, 0, 1, 2, 3)
#define G9P_BGRA(code) G9P_FORMAT_KEY(code, 2, 1, 0, 3)
#define G9P_RG01(code) G9P_FORMAT_KEY(code, 0, 1, 5, 4)
#define G9P_R001(code) G9P_FORMAT_KEY(code, 0, 5, 5, 4)
#define G9P_RGB1(code) G9P_FORMAT_KEY(code, 0, 1, 2, 4)

/* The image-state key of @format (bits 5-26), 0 if it has none */
static inline uint32_t
g9p_image_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_SRGB:
      return G9P_BGRA(0x28);
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
      return G9P_RGBA(0x28);
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return G9P_RGBA(0x26);
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
      return G9P_BGRA(0x26);
   case VK_FORMAT_A2B10G10R10_UINT_PACK32:
      return G9P_RGBA(0x126);
   /* the 16-bit normalized formats (PR #6's table): what EAC is decoded to, too */
   case VK_FORMAT_R16_UNORM:
      return G9P_R001(0x09);
   case VK_FORMAT_R16_SNORM:
      return G9P_R001(0x89);
   case VK_FORMAT_R16G16_UNORM:
      return G9P_RG01(0x23);
   case VK_FORMAT_R16G16_SNORM:
      return G9P_RG01(0xa3);
   case VK_FORMAT_R16G16B16A16_UNORM:
      return G9P_RGBA(0x32);
   case VK_FORMAT_R16G16B16A16_SNORM:
      return G9P_RGBA(0xb2);
   case VK_FORMAT_R8_UNORM:
      return G9P_R001(0x00);
   case VK_FORMAT_R8G8_UNORM:
      return G9P_RG01(0x0a);
   case VK_FORMAT_R8_SNORM:
      return G9P_R001(0x80);
   case VK_FORMAT_R8G8_SNORM:
      return G9P_RG01(0x8a);
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
      return G9P_RGBA(0xa8);
   case VK_FORMAT_R16_SFLOAT:
      return G9P_R001(0x209);
   case VK_FORMAT_R16G16_SFLOAT:
      return G9P_RG01(0x223);
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return G9P_RGBA(0x232);
   /* depth textures, as the matching colour format (PR #6's R16_UNORM) */
   case VK_FORMAT_D16_UNORM:
      return G9P_R001(0x09);
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT: /* depth first, stencil after it */
      return G9P_R001(0x221);
   case VK_FORMAT_R32_SFLOAT:
      return G9P_R001(0x221);
   case VK_FORMAT_R32G32_SFLOAT:
      return G9P_RG01(0x231);
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      return G9P_RGBA(0x238);
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      return G9P_RGB1(0x225);
   case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
      return G9P_RGB1(0x227);
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
      return G9P_FORMAT_KEY(0x0b, 2, 1, 0, 4);
   case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
      return G9P_FORMAT_KEY(0x0c, 1, 2, 3, 0);
   case VK_FORMAT_S8_UINT: /* its plane, sampled */
   case VK_FORMAT_R8_UINT:
      return G9P_R001(0x100);
   case VK_FORMAT_R8G8_UINT:
      return G9P_RG01(0x10a);
   case VK_FORMAT_R8G8B8A8_UINT:
   case VK_FORMAT_A8B8G8R8_UINT_PACK32:
      return G9P_RGBA(0x128);
   case VK_FORMAT_R16_UINT:
      return G9P_R001(0x109);
   case VK_FORMAT_R16G16_UINT:
      return G9P_RG01(0x123);
   case VK_FORMAT_R16G16B16A16_UINT:
      return G9P_RGBA(0x132);
   case VK_FORMAT_R32_UINT:
      return G9P_R001(0x121);
   case VK_FORMAT_R32G32_UINT:
      return G9P_RG01(0x131);
   case VK_FORMAT_R32G32B32A32_UINT:
      return G9P_RGBA(0x138);
   case VK_FORMAT_R8_SINT:
      return G9P_R001(0x180);
   case VK_FORMAT_R8G8_SINT:
      return G9P_RG01(0x18a);
   case VK_FORMAT_R8G8B8A8_SINT:
   case VK_FORMAT_A8B8G8R8_SINT_PACK32:
      return G9P_RGBA(0x1a8);
   case VK_FORMAT_R16_SINT:
      return G9P_R001(0x189);
   case VK_FORMAT_R16G16_SINT:
      return G9P_RG01(0x1a3);
   case VK_FORMAT_R16G16B16A16_SINT:
      return G9P_RGBA(0x1b2);
   case VK_FORMAT_R32_SINT:
      return G9P_R001(0x1a1);
   case VK_FORMAT_R32G32_SINT:
      return G9P_RG01(0x1b1);
   case VK_FORMAT_R32G32B32A32_SINT:
      return G9P_RGBA(0x1b8);
   /* ETC2/EAC (PR #6's A9 table, twiddled 4x4 blocks; sRGB via d[3] bit 13) */
   case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK:
      return G9P_RGB1(0x58);
   case VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A1_SRGB_BLOCK:
      return G9P_RGBA(0x5a);
   case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK:
   case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:
      return G9P_RGBA(0x59);
   case VK_FORMAT_EAC_R11_UNORM_BLOCK:
      return G9P_R001(0x5b);
   case VK_FORMAT_EAC_R11_SNORM_BLOCK:
      return G9P_R001(0xdb);
   case VK_FORMAT_EAC_R11G11_UNORM_BLOCK:
      return G9P_RG01(0x5c);
   case VK_FORMAT_EAC_R11G11_SNORM_BLOCK:
      return G9P_RG01(0xdc);
   /* ASTC LDR 4x4..12x12 (PR #6's A9 table, twiddled over pow2 block grids) */
   case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:
   case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:
      return G9P_RGBA(0x60);
   case VK_FORMAT_ASTC_5x4_UNORM_BLOCK:
   case VK_FORMAT_ASTC_5x4_SRGB_BLOCK:
      return G9P_RGBA(0x61);
   case VK_FORMAT_ASTC_5x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_5x5_SRGB_BLOCK:
      return G9P_RGBA(0x62);
   case VK_FORMAT_ASTC_6x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_6x5_SRGB_BLOCK:
      return G9P_RGBA(0x63);
   case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:
      return G9P_RGBA(0x64);
   case VK_FORMAT_ASTC_8x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x5_SRGB_BLOCK:
      return G9P_RGBA(0x65);
   case VK_FORMAT_ASTC_8x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x6_SRGB_BLOCK:
      return G9P_RGBA(0x66);
   case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:
   case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:
      return G9P_RGBA(0x67);
   case VK_FORMAT_ASTC_10x5_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x5_SRGB_BLOCK:
      return G9P_RGBA(0x68);
   case VK_FORMAT_ASTC_10x6_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x6_SRGB_BLOCK:
      return G9P_RGBA(0x69);
   case VK_FORMAT_ASTC_10x8_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x8_SRGB_BLOCK:
      return G9P_RGBA(0x6a);
   case VK_FORMAT_ASTC_10x10_UNORM_BLOCK:
   case VK_FORMAT_ASTC_10x10_SRGB_BLOCK:
      return G9P_RGBA(0x6b);
   case VK_FORMAT_ASTC_12x10_UNORM_BLOCK:
   case VK_FORMAT_ASTC_12x10_SRGB_BLOCK:
      return G9P_RGBA(0x6c);
   case VK_FORMAT_ASTC_12x12_UNORM_BLOCK:
   case VK_FORMAT_ASTC_12x12_SRGB_BLOCK:
      return G9P_RGBA(0x6d);
   default:
      return 0;
   }
}

/*
 * What a fragment shader writes for a render target (Apple's compiler, each
 * format): four 16-bit halves in two words, or two in one, floats as f16 and
 * integers as their low 16 bits; or the channels' 32 bits, a word each. The PBE
 * packs them into the format. The tile holds these words.
 */
enum g9p_output {
   G9P_OUTPUT_HALF2,
   G9P_OUTPUT_HALF1,
   G9P_OUTPUT_RAW1,
   G9P_OUTPUT_RAW2,
   G9P_OUTPUT_RAW4,
   G9P_OUTPUT_COUNT,
};

static inline enum g9p_output
g9p_format_output(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
   case VK_FORMAT_R8G8_UINT:
   case VK_FORMAT_R8G8_SINT:
   case VK_FORMAT_R16_UINT:
   case VK_FORMAT_R16_SINT:
   case VK_FORMAT_R16G16_UINT:
   case VK_FORMAT_R16G16_SINT:
      return G9P_OUTPUT_HALF1;
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32_UINT:
   case VK_FORMAT_R32_SINT:
      return G9P_OUTPUT_RAW1;
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32_UINT:
   case VK_FORMAT_R32G32_SINT:
      return G9P_OUTPUT_RAW2;
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      return G9P_OUTPUT_RAW4;
   default:
      return G9P_OUTPUT_HALF2;
   }
}

static inline unsigned
g9p_output_words(enum g9p_output output)
{
   return output == G9P_OUTPUT_RAW4 ? 4 : output == G9P_OUTPUT_HALF2 || output == G9P_OUTPUT_RAW2 ? 2 : 1;
}

/* A pixel holds eight output words (A10: 32 bytes) */
#define G9P_PIXEL_WORDS 8

/* Groups of targets, at most one a target (G9P_MAX_TARGETS) */
#define G9P_MAX_GROUPS 4

/*
 * More words than a pixel holds: the targets in groups of at most G9P_PIXEL_WORDS
 * words, in order, each group rendered by itself (the draws of the render again for
 * each). Returns how many groups, 1 when the targets fit; @masks gets each one's
 * targets. Every caller with the same outputs gets the same groups.
 */
static inline unsigned
g9p_target_groups(const enum g9p_output *outputs, unsigned present, unsigned masks[G9P_MAX_GROUPS])
{
   unsigned n = 0, words = 0;

   for (unsigned g = 0; g < G9P_MAX_GROUPS; g++)
      masks[g] = 0;
   for (unsigned t = 0; t < G9P_MAX_GROUPS; t++) {
      const unsigned w = g9p_output_words(outputs[t]);

      if (!(present >> t & 1))
         continue;
      if (words + w > G9P_PIXEL_WORDS && masks[n]) {
         n++;
         words = 0;
      }
      masks[n] |= 1u << t;
      words += w;
   }
   return n + 1;
}

/*
 * The targets past what a pixel holds: the fragment program writes these to memory itself.
 * Only 32-bit channels, which need no packing and don't blend; four targets of the others
 * always fit. Largest first, from the last target: every caller gets the same answer.
 * @present: the targets there are
 */
static inline unsigned
g9p_overflow_targets(const enum g9p_output *outputs, unsigned present)
{
   static const enum g9p_output order[] = { G9P_OUTPUT_RAW4, G9P_OUTPUT_RAW2, G9P_OUTPUT_RAW1 };
   unsigned total = 0, mask = 0;

   for (unsigned t = 0; t < 8; t++)
      total += present >> t & 1 ? g9p_output_words(outputs[t]) : 0;
   for (unsigned t = 4; t < 8; t++) {
      if (present >> t & 1) {
         mask |= 1u << t;
         total -= g9p_output_words(outputs[t]);
      }
   }
   for (unsigned o = 0; o < 3; o++) {
      for (int t = 7; t >= 0 && total > G9P_PIXEL_WORDS; t--) {
         if ((present >> t & 1) && outputs[t] == order[o]) {
            mask |= 1u << t;
            total -= g9p_output_words(outputs[t]);
         }
      }
   }
   return mask;
}

/* Has a key, and is not snorm, shared-exponent or 4444 (Zink picks another for those) */
static inline bool
g9p_format_renderable(VkFormat format)
{
   const uint32_t key = g9p_image_format(format);
   const uint32_t code = (key >> 5) & 0x3ff;

   return key && (code == 0x28 || code == 0x26 || code == 0x00 || code == 0x0a || code == 0x0b || (code & 0x100) ||
          code == 0x209 || code == 0x223 || code == 0x232 || code == 0x225 || code == 0x221 ||
          code == 0x231 || code == 0x238);
}

/* The hardware filters it: not integers, not 32-bit float */
static inline bool
g9p_format_filterable(VkFormat format)
{
   const uint32_t key = g9p_image_format(format);
   const uint32_t code = (key >> 5) & 0x3ff;

   return key && !(code & 0x100) && code != 0x221 && code != 0x231 && code != 0x238;
}

#endif /* G9P_FORMATS_H */
