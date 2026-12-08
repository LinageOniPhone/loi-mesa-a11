/*
 * Copyright 2023 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "util/macros.h"
#include "agx_builder.h"
#include "agx_compile.h"
#include "agx_compiler.h"

/* Lower moves involving memory registers (created when spilling) to concrete
 * spills and fills.
 */

static void
spill_fill(agx_builder *b, agx_instr *I, enum agx_size size, unsigned channels,
           unsigned component_offset_el)
{
   unsigned size_B = agx_size_align_16(size) * 2;
   enum agx_format format = size_B == 2 ? AGX_FORMAT_I16 : AGX_FORMAT_I32;
   unsigned format_size_B = size_B == 2 ? 2 : 4;

   unsigned offset_B = component_offset_el * size_B;
   unsigned effective_chans = size == AGX_SIZE_64 ? (channels * 2) : channels;
   unsigned mask = BITFIELD_MASK(effective_chans);

   assert(effective_chans <= 4);

   /* Pick off the memory and register parts of the move */
   agx_index mem = I->dest[0].memory ? I->dest[0] : I->src[0];
   agx_index reg = I->dest[0].memory ? I->src[0] : I->dest[0];

   assert(mem.type == AGX_INDEX_REGISTER && mem.memory);
   assert(reg.type == AGX_INDEX_REGISTER && !reg.memory);

   /* Slice the register according to the part of the spill we're handling */
   if (component_offset_el > 0 || channels != agx_channels(reg)) {
      reg.value += component_offset_el * agx_size_align_16(reg.size);
      reg.channels_m1 = channels - 1;
   }

   /* Calculate stack offset in bytes. IR registers are 2-bytes each. */
   unsigned stack_offs_B = b->shader->spill_base_B + (mem.value * 2) + offset_B;
   unsigned stack_offs_end_B = stack_offs_B + (effective_chans * format_size_B);

   assert(stack_offs_end_B <= b->shader->scratch_size_B &&
          "RA allocates enough scratch");

   /* Emit the spill/fill */
   if (AGX_G11) {
      /* r3l holds this thread's spill base, r3h the address of the access */
      agx_index addr = agx_register(7, AGX_SIZE_16);
      agx_mov_imm_to(b, addr, stack_offs_B);
      agx_iadd_to(b, addr, agx_register(6, AGX_SIZE_16), addr, 0);

      if (I->dest[0].memory)
         agx_local_store(b, reg, addr, agx_zero(), format, mask);
      else
         agx_local_load_to(b, reg, addr, agx_zero(), format, mask);
   } else if (I->dest[0].memory) {
      agx_stack_store(b, reg, agx_immediate(stack_offs_B), format, mask);
   } else {
      agx_stack_load_to(b, reg, agx_immediate(stack_offs_B), format, mask);
   }
}

/*
 * G11 kills the thread on stack_load/stack_store, so spill to threadgroup
 * memory instead: each thread gets spill_stride bytes, stacked down
 * from AGX_G11_SPILL_TOP. Nothing is live at entry, so r1-r3 (reserved by RA
 * when spilling) are free to compute the base,
 * r3l = TOP - (local_index + 1) * stride.
 */
static void
g11_spill_base(agx_context *ctx)
{
   assert(ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble);
   assert(ctx->has_spill_pcopy_reserved);

   unsigned stride = align(ctx->scratch_size_B, 16);
   agx_index r1 = agx_register(2, AGX_SIZE_32);
   agx_index r2 = agx_register(4, AGX_SIZE_32);
   agx_index r3 = agx_register(6, AGX_SIZE_32);
   agx_builder b = agx_init_builder(ctx, agx_before_block(agx_start_block(ctx)));

   agx_get_sr_to(&b, r1, AGX_SR_THREAD_POSITION_IN_THREADGROUP_X + 2);
   agx_get_sr_to(&b, r2, AGX_SR_THREADS_PER_THREADGROUP_X + 1);
   agx_get_sr_to(&b, r3, AGX_SR_THREAD_POSITION_IN_THREADGROUP_X + 1);
   agx_imad_to(&b, r1, r1, r2, r3, 0);
   agx_get_sr_to(&b, r2, AGX_SR_THREADS_PER_THREADGROUP_X);
   agx_get_sr_to(&b, r3, AGX_SR_THREAD_POSITION_IN_THREADGROUP_X);
   agx_imad_to(&b, r1, r1, r2, r3, 0);
   agx_mov_imm_to(&b, r2, (uint32_t)-stride);
   agx_mov_imm_to(&b, r3, AGX_G11_SPILL_TOP - stride);
   agx_imad_to(&b, r3, r1, r2, r3, 0);

   ctx->max_reg = MAX2(ctx->max_reg, 7);
   ctx->out->spill_stride = stride;
}

void
agx_lower_spill(agx_context *ctx)
{
   if (AGX_G11)
      g11_spill_base(ctx);

   agx_foreach_instr_global_safe(ctx, I) {
      if (I->op != AGX_OPCODE_MOV || (!I->dest[0].memory && !I->src[0].memory))
         continue;

      enum agx_size size = I->dest[0].size;
      unsigned channels = agx_channels(I->dest[0]);

      assert(size == I->src[0].size);
      assert(channels == agx_channels(I->src[0]));

      /* Texture gradient sources can be vec6, and if such a vector is spilled,
       * we need to be able to spill/fill a vec6. Since stack_store/stack_load
       * only work up to vec4, we break up into (at most) vec4 components.
       */
      agx_builder b = agx_init_builder(ctx, agx_before_instr(I));

      for (unsigned c = 0; c < channels; c += 4) {
         spill_fill(&b, I, size, MIN2(channels - c, 4), c);
      }

      agx_remove_instruction(I);
   }
}
