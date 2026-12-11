/*
 * Copyright 2022 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "asahi/genxml/agx_pack.h"
#include "agx_compile.h"
#include "libagx_dgc.h"
#include "shader_enums.h"

static inline unsigned
agx_usc_size(unsigned num_reg_bindings)
{
   STATIC_ASSERT(AGX_USC_UNIFORM_HIGH_LENGTH == AGX_USC_UNIFORM_LENGTH);
   STATIC_ASSERT(AGX_USC_TEXTURE_LENGTH == AGX_USC_UNIFORM_LENGTH);
   STATIC_ASSERT(AGX_USC_SAMPLER_LENGTH == AGX_USC_UNIFORM_LENGTH);

   size_t size = AGX_USC_UNIFORM_LENGTH * num_reg_bindings;

   size += AGX_USC_SHARED_LENGTH;
   size += AGX_USC_SHADER_LENGTH;
   size += AGX_USC_REGISTERS_LENGTH;
   size += MAX2(AGX_USC_NO_PRESHADER_LENGTH, AGX_USC_PRESHADER_LENGTH);
   size += AGX_USC_FRAGMENT_PROPERTIES_LENGTH;

   return size;
}

static void
agx_usc_shared_none(struct agx_usc_builder *b)
{
   agx_usc_pack(b, SHARED, cfg) {
      cfg.layout = AGX_SHARED_LAYOUT_VERTEX_COMPUTE;
      cfg.bytes_per_threadgroup = 65536;
   }
}

static inline void
agx_usc_shared(struct agx_usc_builder *b, uint16_t local_size,
               uint16_t imageblock_stride, unsigned variable_shared_mem)
{
   if (imageblock_stride) {
      assert(local_size == 0 && "we don't handle this interaction");
      assert(variable_shared_mem == 0 && "we don't handle this interaction");

      agx_usc_pack(b, SHARED, cfg) {
         cfg.layout = AGX_SHARED_LAYOUT_32X32;
         cfg.uses_shared_memory = true;
         cfg.sample_count = 1;
         cfg.sample_stride_in_8_bytes = DIV_ROUND_UP(imageblock_stride, 8);
         cfg.bytes_per_threadgroup = cfg.sample_stride_in_8_bytes * 8 * 32 * 32;
      }
   } else if (local_size || variable_shared_mem) {
      unsigned size = local_size + variable_shared_mem;

      agx_usc_pack(b, SHARED, cfg) {
         cfg.layout = AGX_SHARED_LAYOUT_VERTEX_COMPUTE;
         cfg.bytes_per_threadgroup = size > 0 ? size : 65536;
         cfg.uses_shared_memory = size > 0;
      }
   } else {
      agx_usc_shared_none(b);
   }
}

#if AGX_G11
/* G11: the shader with its registers and threadgroup memory, in one word. */
static inline void
agx_usc_shader_g11(struct agx_usc_builder *b, uint32_t code, unsigned nr_gprs,
                   unsigned shared_size)
{
   agx_usc_pack(b, SHADER_G11, cfg) {
      cfg.code = code;
      cfg.register_count = nr_gprs;
      cfg.uses_shared_memory = shared_size > 0;
      cfg.bytes_per_threadgroup = shared_size ? shared_size + 16 : 65536;
   }
}

/*
 * G10P (A11) fragment / background / end-of-tile USC launch word (per Apple
 * iOS 16 captures and x-droid's docs/G10-CAPTURES-SET4.md section 3.2):
 *   [3:0]   = 0xf (tag)
 *   [7:4]   = register chunks of 16 halves (0 = 16 chunks = 256 halves)
 *   [8]     = 1 when tilebuffer is non-empty
 *   [9]     = 1 for multisampled draw fragment shaders
 *   [10]    = 1 for draw fragment shaders (0 for background / end-of-tile)
 *   [15]    = 1 when draw fragment shader loads varyings
 *   [16]    = 1
 *   [21:19] = tilebuffer size one-hot: <=8 KiB bit 19, <=16 KiB bit 20,
 *             <=32 KiB bit 21
 *   [23:22] = log2(samples) (0: 1x, 1: 2x, 2: 4x)
 *   [35:32] = pixel bytes / 8 (1..8)
 *   [37:36] = 3 on background / end-of-tile launch words
 *   [63:38] = main shader USC offset >> 6
 */
static inline void
agx_usc_shader_g10p_frag(struct agx_usc_builder *b, uint32_t code,
                         unsigned nr_gprs, unsigned sample_size_B,
                         unsigned tile_size, unsigned samples, bool is_draw,
                         bool has_varyings)
{
   unsigned chunks = DIV_ROUND_UP(MAX2(nr_gprs, 1u), 16u) & 0xfu;
   uint64_t w = 0xfull | ((uint64_t)chunks << 4) | BITFIELD64_BIT(16) |
                ((uint64_t)(code >> 6) << 38);

   if (is_draw) {
      w |= BITFIELD64_BIT(10);
      if (has_varyings)
         w |= BITFIELD64_BIT(15);
      if (samples > 1)
         w |= BITFIELD64_BIT(9);
   } else {
      w |= 3ull << 36;
   }

   unsigned pbytes = sample_size_B ? ALIGN_POT(sample_size_B, 8) : 0;
   unsigned tb = pbytes * tile_size * MAX2(samples, 1u);
   if (tb) {
      uint64_t onehot = tb <= 8192    ? BITFIELD64_BIT(19)
                        : tb <= 16384 ? BITFIELD64_BIT(20)
                                      : BITFIELD64_BIT(21);
      uint64_t sc = samples >= 4 ? 2ull : samples >= 2 ? 1ull : 0ull;

      w |= BITFIELD64_BIT(8) | onehot | (sc << 22) |
           ((uint64_t)((pbytes / 8u) & 0xfu) << 32);
   }

   memcpy(b->head, &w, 8);
   b->head += 8;
}

/*
 * G11 fragment programs describe the tilebuffer in the same word, as Metal's
 * LoadShader::setFragmentImageBlockData does: bytes per pixel in 8-byte units
 * at 35:32, the tile layout at 31:26 (47 for 32x32 tiles, 63 for 32x16, 54
 * for 16x16), and the tile's bytes in 256-byte units at 23:16 with bit 8.
 * sample_size_B is 0 without a tilebuffer.
 *
 * ponytail: single sample only, as agx_build_tilebuffer_layout allows
 */
static inline void
agx_usc_shader_g11_frag(struct agx_usc_builder *b, uint32_t code,
                        unsigned nr_gprs, unsigned sample_size_B,
                        unsigned tile_size)
{
   void *word = b->head;
   uint64_t w;

   agx_usc_shader_g11(b, code, nr_gprs, 0);
   memcpy(&w, word, 8);
   w &= ~(BITFIELD64_BIT(8) | BITFIELD64_RANGE(16, 20));

   unsigned layout = tile_size == 32 * 32 ? 47 : tile_size == 32 * 16 ? 63 : 54;
   unsigned size_B = ALIGN_POT(sample_size_B, 8) * tile_size;

   w |= (uint64_t)layout << 26;
   if (size_B) {
      w |= BITFIELD64_BIT(8) | ((uint64_t)DIV_ROUND_UP(size_B, 256) << 16) |
           ((uint64_t)((sample_size_B / 8) & 0xf) << 32);
   }

   memcpy(word, &w, 8);
}
#endif

static inline void
agx_usc_immediates(struct agx_usc_builder *b, const struct agx_rodata *ro,
                   uint64_t base_addr)
{
   for (unsigned range = 0; range < DIV_ROUND_UP(ro->size_16, 64); ++range) {
      unsigned offset = 64 * range;
      assert(offset < ro->size_16);

      agx_usc_uniform(b, ro->base_uniform + offset,
                      MIN2(64, ro->size_16 - offset),
                      base_addr + ro->offset + (offset * 2));
   }
}

static void
agx_usc_shared_non_fragment(struct agx_usc_builder *b,
                            const struct agx_shader_info *info,
                            unsigned variable_shared_mem)
{
   if (info->stage != MESA_SHADER_FRAGMENT) {
      agx_usc_shared(b, info->local_size, info->imageblock_stride,
                     variable_shared_mem);
   }
}
