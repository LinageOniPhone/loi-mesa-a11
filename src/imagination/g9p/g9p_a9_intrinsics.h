/* SPDX-License-Identifier: MIT */
#include "../g5p/g5p_barrier.h"
#include "../g5p/g5p_atomic.h"
#include "../g5p/g5p_shared_atomic.h"
#include "../g5p/g5p_image.h"
/* Static threadgroup operands: A9 host-compiler forms (compute.md §4).
 * TG0/1 hold the workgroup IDs x/y, TG2 the software-barrier counter, TG3 the ID z (G9P_A9_TG_WGID_Z).
 * CDM allocation covers system words plus the native shared block. */
/* S and RI address forms from compute-isa-shared-atomic.md §1.3.
 * RI reads a temporary half index for the last time (short parcel8800).
 * The uint32->half conversion uses the helper's explicitly inferred1189 form. */
static bool a9_shared(struct g9p_ctx *ctx, nir_intrinsic_instr *in)
{
   bool load = in->intrinsic == nir_intrinsic_load_shared;
   nir_src offset = in->src[load ? 0 : 1];
   unsigned bits = load ? in->def.bit_size : nir_src_bit_size(in->src[0]);
   unsigned comps = load ? in->def.num_components : nir_src_num_components(in->src[0]);
   unsigned base = 16 + nir_intrinsic_base(in);
   unsigned unit = 4 * comps, shift_bits = util_logbase2(unit);
   unsigned size = comps == 1 ? G9P_SIZE_U32 : comps == 2 ? G9P_SIZE_2X32 : G9P_SIZE_4X32;
   if (!ctx->out->a9 || bits != 32 || (comps != 1 && comps != 2 && comps != 4) ||
       base % unit || (!load && nir_intrinsic_write_mask(in) != BITFIELD_MASK(comps)))
      return false;
   unsigned word = base / unit;
   bool constant = nir_src_is_const(offset);
   int index = -1;
   if (constant) {
      unsigned byte = nir_src_as_uint(offset);
      if (byte % unit) return false;
      word += byte / unit;
   } else {
      int src = src_reg(ctx, nir_get_scalar(offset.ssa, 0));
      int shift = const_reg(ctx, shift_bits);
      index = alloc_temp(ctx);
      if (src < 0 || shift < 0 || index < 0) return false;
      g9p_shift(ctx->c, index, src, shift, true);
      g9p_shared_index(ctx->c, index, index, shift_bits);
   }
   int reg;
   if (load) {
      reg = comps == 1 ? alloc_reg(ctx) : alloc_range(ctx, comps);
   } else if (comps == 1) {
      reg = src_reg(ctx, nir_get_scalar(in->src[0].ssa, 0));
   } else {
      reg = alloc_range(ctx, comps);
      if (reg < 0) return false;
      ctx->temps |= BITFIELD64_RANGE(reg, comps);
      for (unsigned j = 0; j < comps; j++) {
         int r = src_reg(ctx, nir_get_scalar(in->src[0].ssa, j));
         if (r < 0) return false;
         g9p_alu2(ctx->c, G9P_OR, reg + j, r, r, false);
      }
   }
   if (reg < 0 || 2 * reg + 2 * comps - 1 >= 128 || word >= 4096) return false;
   g9p_shared_access(ctx->c, size, !load, reg, word, constant ? -1 : 2 * index);
   g9p_wait(ctx->c);
   release(ctx, &in->instr);
   if (load) for (unsigned j = 0; j < comps; j++) {
      ctx->reg[key(&in->def, j)] = reg + j;
      if (!ctx->last_use[key(&in->def, j)]) ctx->busy &= ~BITFIELD64_BIT(reg + j);
   }
   return true;
}
/* Keep the election's local-index source live for every task barrier. */
static void a9_generate_init(struct g9p_ctx *ctx, nir_function_impl *impl)
{
   ctx->a9_barriers_remaining = 0;
   ctx->a9_storage_images = 0;
   ctx->a9_sampled_images = 0;
   ctx->out->a9_device_fence = false;
   if (!ctx->out->a9) return;
   unsigned n = ctx->out->local_size[0] * ctx->out->local_size[1] * ctx->out->local_size[2];
   uint32_t st_keys[4], sm_keys[4];
   unsigned nst = 0, nsm = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex) {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            unsigned set, binding, element;
            if (tex->op != nir_texop_txs && tex->op != nir_texop_query_levels &&
                a9_tex_var(tex, nir_tex_src_texture_deref, &set, &binding, &element)) {
               const uint32_t k = (set << 16) | (binding << 8) | (element & 0xff);
               bool seen = false;
               for (unsigned i = 0; i < nsm; i++)
                  seen |= sm_keys[i] == k;
               if (!seen && nsm < ARRAY_SIZE(sm_keys))
                  sm_keys[nsm++] = k;
            }
            continue;
         }
         if (instr->type != nir_instr_type_intrinsic) continue;
         nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
         if (in->intrinsic == nir_intrinsic_image_deref_load ||
             in->intrinsic == nir_intrinsic_image_deref_store) {
            nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
            nir_variable *v = deref ? nir_deref_instr_get_variable(deref) : NULL;
            if (v) {
               const uint32_t k = (v->data.descriptor_set << 16) | v->data.binding;
               bool seen = false;
               for (unsigned i = 0; i < nst; i++)
                  seen |= st_keys[i] == k;
               if (!seen && nst < ARRAY_SIZE(st_keys))
                  st_keys[nst++] = k;
            }
         }
         if (in->intrinsic == nir_intrinsic_barrier &&
             (nir_intrinsic_memory_modes(in) & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image)))
            ctx->out->a9_device_fence = true;
         if (in->intrinsic == nir_intrinsic_ssbo_atomic_swap)
            ctx->busy |= ctx->pinned |= BITFIELD64_BIT(0);
         if (in->intrinsic == nir_intrinsic_barrier &&
             nir_intrinsic_execution_scope(in) == SCOPE_WORKGROUP)
            ctx->a9_barriers_remaining++;
      }
   }
   ctx->a9_storage_images = (uint8_t)nst;
   ctx->a9_sampled_images = (uint8_t)nsm;
   ctx->out->a9_has_barriers = n > 32 && ctx->a9_barriers_remaining;
   if (ctx->out->a9_has_barriers) ctx->busy |= ctx->pinned |= BITFIELD64_BIT(0);
}
static bool a9_barrier(struct g9p_ctx *ctx, nir_intrinsic_instr *in)
{
   if (!ctx->out->a9) return false;
   unsigned n = ctx->out->local_size[0] * ctx->out->local_size[1] * ctx->out->local_size[2];
   unsigned scope = nir_intrinsic_execution_scope(in);
   unsigned modes=nir_intrinsic_memory_modes(in);
   bool device=modes & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image);
   if ((modes & ~(nir_var_mem_shared | nir_var_mem_ssbo | nir_var_mem_global | nir_var_image)) ||
       (scope != SCOPE_NONE && scope != SCOPE_INVOCATION && scope != SCOPE_WORKGROUP)) {
      mesa_logw("g5p: unsupported barrier memory mode or execution scope");
      return false;
   }
   int fence_pair=-1;
   if (device) {
      int zero=const_reg(ctx,0);
      fence_pair=alloc_pair(ctx);
      if (zero<0 || fence_pair<0 || fence_pair>30) return false;
      ctx->temps |= BITFIELD64_RANGE(fence_pair,2);
      /* Reserved common dwords56/57 hold this dispatch's writable scratch VA. */
      g9p_mov_uniform(ctx->c,fence_pair,56,zero);
      g9p_mov_uniform(ctx->c,fence_pair+1,57,zero);
   }
   if (scope == SCOPE_WORKGROUP) {
      /* Apple's A9 b30/b32/b40/b70 (disassembled barrier kernels): both
       * X2f and X0f count down and wrap in 1..15, not 1..31. */
      unsigned rem = ctx->a9_barriers_remaining--;
      unsigned N = ((rem - 1) % 15) + 1;
      if (n > 32) {
         int r = alloc_temp(ctx), t = alloc_temp(ctx);
         if (r < 0 || t < 0) return false;
         /* Local size is fixed per pipeline: specialize Apple's target uniform. */
         g9p_mov_imm(ctx->c, t, DIV_ROUND_UP(n, 32) - 1);
         g5p_shared_barrier_fenced(ctx->c, r, 2 * t, 2, ctx->st, N, fence_pair);
         release(ctx, &in->instr);
         return true;
      }
      /* Apple's <=32 compiler form; cross-lane hardware qualification pending. */
   }
   if (device) {
      G9P_EMIT(ctx->c,0xc330,0x0100 | (unsigned)fence_pair<<10,0x0900,0x1000);
      release(ctx,&in->instr);
   }
   g9p_wait(ctx->c);
   return true;
}
static bool a9_shared_atomic(struct g9p_ctx *ctx, nir_intrinsic_instr *in)
{
   if (!ctx->out->a9 || ctx->stage != MESA_SHADER_COMPUTE ||
       in->def.bit_size != 32 || in->def.num_components != 1 ||
       (nir_intrinsic_base(in) & 3)) return false;
   nir_atomic_op op = nir_intrinsic_atomic_op(in);
   bool cas = in->intrinsic == nir_intrinsic_shared_atomic_swap;
   if (cas && op != nir_atomic_op_cmpxchg) return false;
   switch (op) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_imin: case nir_atomic_op_umin:
   case nir_atomic_op_imax: case nir_atomic_op_umax:
   case nir_atomic_op_iand: case nir_atomic_op_ior: case nir_atomic_op_ixor:
   case nir_atomic_op_xchg: break;
   case nir_atomic_op_cmpxchg: if (!cas) return false; break;
   default:
      mesa_logw("g5p: unsupported shared atomic op %u", op);
      return false;
   }
   unsigned word = 4 + nir_intrinsic_base(in) / 4;
   int index = -1;
   if (nir_src_is_const(in->src[0])) {
      unsigned byte = nir_src_as_uint(in->src[0]);
      if (byte & 3) return false;
      word += byte / 4;
   } else {
      int src = src_reg(ctx, nir_get_scalar(in->src[0].ssa, 0));
      int shift = const_reg(ctx, 2);
      index = alloc_temp(ctx);
      if (src < 0 || shift < 0 || index < 0) return false;
      g9p_shift(ctx->c, index, src, shift, true);
      g9p_shared_index(ctx->c, index, index, 2); /* a dword index */
   }
   int val = src_reg(ctx, nir_get_scalar(in->src[cas ? 2 : 1].ssa, 0));
   int cmp = cas ? src_reg(ctx, nir_get_scalar(in->src[1].ssa, 0)) : 0;
   int old = alloc_reg(ctx), next = alloc_temp(ctx);
   if (val < 0 || cmp < 0 || old < 0 || next < 0 || word >= 4096) return false;
   g5p_shared_atomic(ctx->c, op, old, val, cmp, next, word,
                     index < 0 ? -1 : 2 * index, ctx->st);
   release(ctx, &in->instr);
   ctx->reg[key(&in->def, 0)] = old;
   if (!ctx->last_use[key(&in->def, 0)]) ctx->busy &= ~BITFIELD64_BIT(old);
   return true;
}

static bool a9_ssbo_atomic(struct g9p_ctx *ctx, nir_intrinsic_instr *in)
{
   if (!ctx->out->a9 || ctx->stage != MESA_SHADER_COMPUTE ||
       in->def.bit_size != 32 || in->def.num_components != 1 ||
       nir_intrinsic_offset_shift(in) != 0) return false;
   unsigned group, op;
   switch (nir_intrinsic_atomic_op(in)) {
   case nir_atomic_op_iadd: group=0; op=0; break;
   case nir_atomic_op_isub: group=0; op=1; break;
   case nir_atomic_op_xchg: group=0; op=2; break;
   case nir_atomic_op_umin: group=1; op=0; break;
   case nir_atomic_op_imin: group=1; op=1; break;
   case nir_atomic_op_umax: group=1; op=2; break;
   case nir_atomic_op_imax: group=1; op=3; break;
   case nir_atomic_op_iand: group=2; op=0; break;
   case nir_atomic_op_ior: group=2; op=1; break;
   case nir_atomic_op_ixor: group=2; op=2; break;
   default: return false;
   }
   int slot=buffer_slot(ctx,in->src[0]);
   int off=src_reg(ctx,nir_get_scalar(in->src[1].ssa,0));
   int val=src_reg(ctx,nir_get_scalar(in->src[2].ssa,0));
   int zero=const_reg(ctx,0), pair=alloc_pair(ctx), dst=alloc_reg(ctx);
   if (slot<0 || off<0 || val<0 || zero<0 || pair<0 || dst<0 || pair>30 || dst>31) return false;
   ctx->temps |= BITFIELD64_RANGE(pair,2);
   g9p_addr(ctx->c,pair,2*slot,off,0,false);
   g5p_device_atomic(ctx->c,group,op,pair,dst,zero,val);
   release(ctx,&in->instr);
   ctx->reg[key(&in->def,0)]=dst;
   return true;
}
static bool a9_ssbo_cas(struct g9p_ctx *ctx, nir_intrinsic_instr *in)
{
   if (!ctx->out->a9 || ctx->stage != MESA_SHADER_COMPUTE ||
       in->def.bit_size != 32 || in->def.num_components != 1 ||
       nir_intrinsic_atomic_op(in) != nir_atomic_op_cmpxchg ||
       nir_intrinsic_offset_shift(in) != 0) return false;
   int slot=buffer_slot(ctx,in->src[0]);
   int off=src_reg(ctx,nir_get_scalar(in->src[1].ssa,0));
   int cmp=src_reg(ctx,nir_get_scalar(in->src[2].ssa,0));
   int val=src_reg(ctx,nir_get_scalar(in->src[3].ssa,0));
   int pair=alloc_pair(ctx), i=alloc_temp(ctx), dst=alloc_reg(ctx);
   if (slot<0 || off<0 || cmp<0 || val<0 || pair<0 || i<0 || dst<0 || pair>30 || dst>31 || i>31)
      return false;
   ctx->temps |= BITFIELD64_RANGE(pair,2);
   g9p_addr(ctx->c,pair,2*slot,off,0,false);
   g5p_device_cas(ctx->c,pair,dst,cmp,val,i,ctx->st);
   release(ctx,&in->instr);
   ctx->reg[key(&in->def,0)]=dst;
   return true;
}
static bool a9_image(struct g9p_ctx *ctx, nir_intrinsic_instr *in)
{
   bool store = in->intrinsic == nir_intrinsic_image_deref_store;
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(in);
   bool array = nir_intrinsic_image_array(in);
   if (!ctx->out->a9 || ctx->stage != MESA_SHADER_COMPUTE)
      return false;
   /* a load takes the third coordinate (array layer, cube face) as a store does: the same image access with
    * three coordinates (GLES3.1 image_load_store 2d_array / cube load_store and format_reinterpret pass) */
   if (dim != GLSL_SAMPLER_DIM_2D && dim != GLSL_SAMPLER_DIM_CUBE) {
      char why[128];
      snprintf(why, sizeof(why), "image %s dimension %s is_array=%u unsupported",
               store ? "store" : "load", (dim == GLSL_SAMPLER_DIM_CUBE ? "cube" : dim == GLSL_SAMPLER_DIM_3D ? "3D" :
               dim == GLSL_SAMPLER_DIM_2D ? "2D" : "other"), array);
      a9_tex_refuse(ctx, why);
      return false;
   }
   nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
   nir_variable *v = nir_deref_instr_get_variable(deref);
   if (!v || deref->deref_type != nir_deref_type_var) {
      a9_tex_refuse(ctx, "image access without a constant storage binding");
      return false;
   }
   enum pipe_format format = v->data.image.format;
   /* a load reads the texel's 32-bit words as they are (four raw dwords): the 32-bit-channel formats */
   bool packed = false, supported = format == PIPE_FORMAT_R32_UINT || format == PIPE_FORMAT_R32_SINT ||
                                     format == PIPE_FORMAT_R32_FLOAT || format == PIPE_FORMAT_R32G32B32A32_UINT ||
                                     format == PIPE_FORMAT_R32G32B32A32_SINT ||
                                     format == PIPE_FORMAT_R32G32B32A32_FLOAT;
   /* 8/16-bit channels: through the narrow class, two dwords of f16 (lower_image_packed_load() unpacks them) */
   if (!store) switch (format) {
   /* R8G8B8A8_UNORM reads back wrong this way (every channel off by up to 1.0): still refused */
   case PIPE_FORMAT_R16G16B16A16_FLOAT: case PIPE_FORMAT_R16G16_FLOAT: case PIPE_FORMAT_R16_FLOAT:
      supported = packed = in->def.num_components == 2; break;
   case PIPE_FORMAT_R8G8B8A8_UINT: case PIPE_FORMAT_R8G8B8A8_SINT: case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT: case PIPE_FORMAT_R8_UINT: case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT: case PIPE_FORMAT_R16G16B16A16_SINT: case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT: case PIPE_FORMAT_R16_UINT: case PIPE_FORMAT_R16_SINT:
      supported = packed = in->def.num_components == 2 && !getenv("G5P_NO_INT_PACK"); break;
   default: break;
   }
   if (store) switch (format) {
   case PIPE_FORMAT_R32_UINT: case PIPE_FORMAT_R32_SINT: case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_UINT: case PIPE_FORMAT_R32G32B32A32_SINT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
      supported = true; break;
   case PIPE_FORMAT_R8G8B8A8_UNORM: case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT: case PIPE_FORMAT_R16_FLOAT:
      supported = packed = true; break;
   case PIPE_FORMAT_R8G8B8A8_UINT: case PIPE_FORMAT_R8G8B8A8_SINT: case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT: case PIPE_FORMAT_R8_UINT: case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT: case PIPE_FORMAT_R16G16B16A16_SINT: case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT: case PIPE_FORMAT_R16_UINT: case PIPE_FORMAT_R16_SINT:
      supported = packed = !getenv("G5P_NO_INT_PACK"); break;
   default: break;
   }
   if (!supported) {
      char why[160];
      snprintf(why, sizeof(why), "image %s format %s (%s)", store ? "store" : "load",
               util_format_short_name(format), store ? "no A9 pack path yet" : "R32_UINT only");
      a9_tex_refuse(ctx, why);
      return false;
   }
   if (!nir_src_is_const(in->src[store ? 4 : 3]) ||
       nir_src_as_uint(in->src[store ? 4 : 3]) != 0) {
      a9_tex_refuse(ctx, "image access at a nonzero or dynamic level");
      return false;
   }
   /* storage image i's words are DMAed to common 40 + 8 * i (pvr_arch_g5p_compute.c): two fit below the
    * device fence at 56; the second shares 48-55 with a second sampled texture (a9_tex_image_dw) */
   unsigned image = 0;
   while (image < ctx->out->num_textures && (ctx->out->textures[image].set != v->data.descriptor_set ||
                                             ctx->out->textures[image].binding != v->data.binding))
      image++;
   if (image == ctx->out->num_textures) {
      unsigned sampled = 0;
      for (unsigned i = 0; i < ctx->out->a9_num_uploads; i++)
         sampled += ctx->out->a9_uploads[i].kind == G9P_A9_UP_IMAGE;
      if (image >= 2 || (image == 1 && sampled >= 2)) {
         a9_tex_refuse(ctx, image >= 2 ? "more than two storage image bindings"
                                       : "a second storage image with two sampled textures (both at common 48)");
         return false;
      }
      ctx->out->textures[image].set = v->data.descriptor_set;
      ctx->out->textures[image].binding = v->data.binding;
      ctx->out->num_textures = image + 1;
   }
   unsigned coords = array || dim == GLSL_SAMPLER_DIM_CUBE ? 3 : 2;
   int co = alloc_range(ctx, coords);
   if (co < 0 || co + coords > 32) return false;
   ctx->temps |= BITFIELD64_RANGE(co, coords);
   for (unsigned j = 0; j < coords; j++) {
      int r = src_reg(ctx, nir_get_scalar(in->src[1].ssa, j));
      if (r < 0) return false;
      g9p_alu2(ctx->c, G9P_OR, co + j, r, r, false);
   }
   unsigned words = packed ? 2 : 4;
   int data = alloc_range(ctx, words);
   if (data < 0 || data + words > 32) return false;
   if (store) {
      if (nir_src_bit_size(in->src[3]) != 32 || nir_src_num_components(in->src[3]) != words)
         return false;
      ctx->temps |= BITFIELD64_RANGE(data, words);
      for (unsigned j = 0; j < words; j++) {
         int r = src_reg(ctx, nir_get_scalar(in->src[3].ssa, j));
         if (r < 0) return false;
         g9p_alu2(ctx->c, G9P_OR, data + j, r, r, false);
      }
   } else if (in->def.bit_size != 32 || in->def.num_components > 4) return false;
   g5p_image_access(ctx->c, store, packed, coords == 3, data, co, 40 + 8 * image, 31);
   release(ctx, &in->instr);
   if (!store) for (unsigned j = 0; j < 4; j++) {
      ctx->reg[key(&in->def, j)] = data + j;
      if (j >= in->def.num_components || !ctx->last_use[key(&in->def, j)])
         ctx->busy &= ~BITFIELD64_BIT(data + j);
   }
   return true;
}
/* textureDimensions() on a storage image (nir_intrinsic_image_deref_size):
 * reuses the CPU-computed G9P_A9_UP_SIZE block (pvr_g5p_image_size() reads the
 * storage descriptor's A9 image state), placed in common slots not occupied by
 * storage or sampled images. */
static bool a9_image_size(struct g9p_ctx *ctx, nir_intrinsic_instr *in)
{
   if (!ctx->out->a9 || ctx->stage != MESA_SHADER_COMPUTE)
      return false;
   if (nir_intrinsic_image_dim(in) == GLSL_SAMPLER_DIM_BUF) {
      a9_tex_refuse(ctx, "storage texel-buffer size query in a compute shader");
      return false;
   }
   nir_deref_instr *deref = nir_src_as_deref(in->src[0]);
   nir_variable *v = deref ? nir_deref_instr_get_variable(deref) : NULL;
   unsigned element = 0;
   if (!v) {
      a9_tex_refuse(ctx, "storage image size query without a constant binding");
      return false;
   }
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index)) {
         a9_tex_refuse(ctx, "storage image size query with a non-constant array index");
         return false;
      }
      element = nir_src_as_uint(deref->arr.index);
   } else if (deref->deref_type != nir_deref_type_var) {
      a9_tex_refuse(ctx, "storage image size query without a constant binding");
      return false;
   }
   if (!nir_src_is_const(in->src[1])) {
      a9_tex_refuse(ctx, "storage image size query at a non-constant level");
      return false;
   }
   const unsigned level = nir_src_as_uint(in->src[1]);
   const int common = a9_tex_upload(ctx, G9P_A9_UP_SIZE, v->data.descriptor_set, v->data.binding, element, 0, level);
   if (common < 0)
      return false;
   int zero = const_reg(ctx, 0);
   if (zero < 0 || (zero = low_reg(ctx, zero)) < 0)
      return false;
   const bool array_1d = nir_intrinsic_image_dim(in) == GLSL_SAMPLER_DIM_1D && nir_intrinsic_image_array(in);
   const unsigned n = in->def.num_components;
   int dst[4];
   for (unsigned c = 0; c < n; c++) {
      if (!ctx->last_use[key(&in->def, c)]) {
         dst[c] = -1;
         continue;
      }
      dst[c] = alloc_reg(ctx);
      if (dst[c] < 0)
         return false;
      g9p_mov_uniform(ctx->c, dst[c], common + (array_1d && c == 1 ? 2 : c), zero);
   }
   release(ctx, &in->instr);
   for (unsigned c = 0; c < n; c++)
      ctx->reg[key(&in->def, c)] = dst[c];
   return true;
}
#define G9P_A9_INTRINSICS \
   if (ctx->out->a9) { switch (intr->intrinsic) { \
   case nir_intrinsic_image_deref_atomic: case nir_intrinsic_image_deref_atomic_swap: \
      a9_tex_refuse(ctx, "image atomics unsupported on A9"); return false; \
   case nir_intrinsic_image_deref_size: return a9_image_size(ctx, intr); \
   case nir_intrinsic_image_deref_store: case nir_intrinsic_image_deref_load: return a9_image(ctx, intr); \
   case nir_intrinsic_shared_atomic: case nir_intrinsic_shared_atomic_swap: return a9_shared_atomic(ctx, intr); \
   case nir_intrinsic_ssbo_atomic_swap: return a9_ssbo_cas(ctx, intr); \
   case nir_intrinsic_ssbo_atomic: return a9_ssbo_atomic(ctx, intr); \
   case nir_intrinsic_load_shared: case nir_intrinsic_store_shared: return a9_shared(ctx, intr); \
   case nir_intrinsic_barrier: return a9_barrier(ctx, intr); \
   default: break; } }
