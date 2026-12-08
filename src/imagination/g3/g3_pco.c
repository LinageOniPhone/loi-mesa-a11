/* SPDX-License-Identifier: MIT */
/*
 * G3: compute for the Apple A7 through upstream pco's whole pipeline (NIR ->
 * pco IR -> RA -> schedule -> encode), for the shaders g3_compute.c's narrow
 * path refuses (loads, ALU, control flow).
 *
 * The A7 deltas:
 *  - encoding: a single lower or upper source with a 3-bit bank is 2 bytes
 *    (pco_binary.c and pco_group_instrs.c with pco_igrp_a7_short_src());
 *  - stores: pco already builds a st's address and data as one register
 *    vector, {addr lo, addr hi, data..} (trans_store_global()), which is the
 *    A7's rule (the data are the registers after the address pair), puts a wdf
 *    after every st (pco_schedule()), and on the A7 stores write-through, the
 *    only cache mode that ran. g3_pco_check() refuses a 4-byte (extended) st;
 *    compute/tools/a7dec.py checks the rest on the bytes;
 *  - bitwise groups in the three shapes the a7-cdm R8 rungs ran on the J71
 *    (and/or/xor, lsl/shr, a 32-bit immediate; g3_bitwise_why_not()), with the
 *    phase-0 bit Apple's A7 programs set (pco_igrp_a7_phase0_bit(); the A7
 *    also runs them without it, r8pand0). PVR_G3_BITWISE=0 refuses them.
 *    Shifts left by a constant still become multiplies, and 32-bit constants
 *    outside Rogue's table (0..31) come from the unified store (a pool the PDS
 *    writes);
 *  - inputs: no coefficient registers, no common (shared) store. Everything a
 *    shader reads comes from the unified store, written by the kernel's PDS
 *    program (g3_pds_code()): vi0 = the workgroup ID along x (CPU-folded, one
 *    CDM record per workgroup as the narrow path does), vi1 = the workgroup
 *    count along x, vi4 = the lane (PDS temps q0), vi8 + 2k = storage buffer
 *    k's address, then the constant pool. Shaders use them through
 *    load_vtxin_pco.
 *
 *  - threadgroup memory in a buffer slice per workgroup, barriers removed,
 *    storage-buffer and threadgroup atomics as the dma atomic (lower_shmem());
 *
 * Refused by name: compare-exchange atomics, push constants, uniform
 * buffers, images, textures, subgroup operations, buffer sizes, spilling and
 * scratch, workgroups other than Nx1x1 with N <= 32.
 */
#include "g3_compute.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_math.h"

#define G3_PCO_WGID 0u
#define G3_PCO_NUM_WG 1u
#define G3_PCO_LANE 4u
#define G3_PCO_BUFFER0 8u

static bool
refuse(struct g3_program *p, const char *fmt, ...) PRINTFLIKE(2, 3);

static bool
refuse(struct g3_program *p, const char *fmt, ...)
{
   va_list ap;
   va_start(ap, fmt);
   int n = snprintf(p->refusal, sizeof(p->refusal), "pco: ");
   vsnprintf(p->refusal + n, sizeof(p->refusal) - n, fmt, ap);
   va_end(ap);
   return false;
}

const struct spirv_to_nir_options *
g3_pco_spirv_options(void)
{
   static struct spirv_to_nir_options o;
   static bool init;
   if (!init) {
      o = *pco_spirv_options();
      /* storage buffers by address: the descriptor is its base, in vi8 + 2k */
      o.ssbo_addr_format = nir_address_format_2x32bit_global;
      init = true;
   }
   return &o;
}

const struct nir_shader_compiler_options *
g3_pco_nir_options(void)
{
   return pco_nir_options();
}

struct lower_state {
   struct g3_program *p;
   bool failed;
};

static nir_def *
vtxin(nir_builder *b, unsigned reg, unsigned comps)
{
   return nir_load_vtxin_pco(b, comps, nir_imm_int(b, reg));
}

/* the buffer's index in p->buffers (added on first use) */
static int
buffer_index(struct g3_program *p, unsigned set, unsigned binding)
{
   for (unsigned i = 0; i < p->num_buffers; i++)
      if (p->buffers[i].set == set && p->buffers[i].binding == binding)
         return i;
   if (p->num_buffers == G3_MAX_BUFFERS)
      return -1;
   p->buffers[p->num_buffers].set = set;
   p->buffers[p->num_buffers].binding = binding;
   return p->num_buffers++;
}

static bool
lower_descriptor(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *st = data;

   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;
   nir_intrinsic_instr *res = nir_src_as_intrinsic(intr->src[0]);
   if (!res || res->intrinsic != nir_intrinsic_vulkan_resource_index) {
      st->failed = !refuse(st->p, "a descriptor that is not a plain binding");
      return false;
   }
   if (!nir_src_is_const(res->src[0]) || nir_src_as_uint(res->src[0])) {
      st->failed = !refuse(st->p, "an element of a descriptor array");
      return false;
   }
   if (nir_intrinsic_desc_type(res) != nir_descriptor_type_storage_buffer) {
      st->failed = !refuse(st->p, "a descriptor of type %u (storage buffers only)", nir_intrinsic_desc_type(res));
      return false;
   }
   const int k = buffer_index(st->p, nir_intrinsic_desc_set(res), nir_intrinsic_binding(res));
   if (k < 0) {
      st->failed = !refuse(st->p, "more than %u storage buffers", G3_MAX_BUFFERS);
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, vtxin(b, G3_PCO_BUFFER0 + 2 * k, 2));
   return true;
}

static bool
lower_sysvals(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_local_invocation_index:
      v = vtxin(b, G3_PCO_LANE, 1);
      break;
   case nir_intrinsic_load_workgroup_id:
      v = nir_vec3(b, vtxin(b, G3_PCO_WGID, 1), nir_imm_int(b, 0), nir_imm_int(b, 0));
      break;
   case nir_intrinsic_load_num_workgroups:
      v = nir_vec3(b, vtxin(b, G3_PCO_NUM_WG, 1), nir_imm_int(b, 1), nir_imm_int(b, 1));
      break;
   default:
      return false;
   }
   if (intr->def.bit_size != 32)
      return false;
   nir_def_replace(&intr->def, nir_trim_vector(b, v, intr->def.num_components));
   return true;
}

/*
 * Threadgroup memory on the A7: a buffer slice per workgroup (g3_cmd_dispatch() allocates shmem_size bytes a
 * workgroup; the PDS writes the slice's address, G3_PDS_SHMEM), accessed with the ld/st/wdf and dma atomic forms
 * that ran on the J71: r9stld (a ld sees the lane's own st), r9xlane (lanes 0-15 see lanes 16-31's st of the
 * previous group, no barrier), r9atomadd (32 lanes' atomic add, distinct old values). pco would put it in
 * coefficient registers with indexed access (not run); the buffer needs no new form.
 * Barriers: a workgroup is one task of at most 32 instances that run each group together, and every st is
 * followed by its wdf (pco_schedule()), so a barrier needs no instruction (r9xlane); they are removed.
 */
struct shmem_state {
   unsigned reg;    /* the slice address's unified register pair */
   bool failed;
   struct g3_program *p;
};

static bool
lower_shmem(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct shmem_state *st = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_barrier:
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
   case nir_intrinsic_shared_atomic:
      break;
   case nir_intrinsic_shared_atomic_swap:
      st->failed = !refuse(st->p, "a threadgroup compare-exchange (pco emulates it under a mutex: not built)");
      return false;
   default:
      return false;
   }
   const bool store = intr->intrinsic == nir_intrinsic_store_shared;
   nir_def *off = nir_iadd_imm(b, intr->src[store ? 1 : 0].ssa, nir_intrinsic_base(intr));
   nir_def *base = vtxin(b, st->reg, 2);
   /* no carry: the slices lie in one buffer that does not cross 4 GiB (the general heap, pvr_device.c) */
   nir_def *addr = nir_vec2(b, nir_iadd(b, nir_channel(b, base, 0), off), nir_channel(b, base, 1));
   if (store) {
      nir_store_global_2x32(b, intr->src[0].ssa, addr, .write_mask = nir_intrinsic_write_mask(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));
      nir_instr_remove(&intr->instr);
   } else if (intr->intrinsic == nir_intrinsic_load_shared) {
      nir_def *v = nir_load_global_2x32(b, intr->def.num_components, intr->def.bit_size, addr,
                                        .align_mul = nir_intrinsic_align_mul(intr),
                                        .align_offset = nir_intrinsic_align_offset(intr));
      nir_def_replace(&intr->def, v);
   } else {
      nir_def *v = nir_global_atomic_2x32(b, intr->def.bit_size, addr, intr->src[1].ssa,
                                          .atomic_op = nir_intrinsic_atomic_op(intr));
      nir_def_replace(&intr->def, v);
   }
   return true;
}

/* pco's instance check (pco_nir_compute_instance_check()) is lane < local size: always true here, as the CDM
 * starts only local size instances (KERNEL8 size_x; the 16-lane rungs ran with 16 stores) */
static bool
drop_instance_check(nir_builder *b, nir_instr *instr, void *data)
{
   const unsigned *local = data;
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if ((alu->op != nir_op_ilt && alu->op != nir_op_ult) || !nir_src_is_const(alu->src[1].src))
      return false;
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   if (!nir_scalar_is_intrinsic(s) || nir_scalar_intrinsic_op(s) != nir_intrinsic_load_local_invocation_index)
      return false;
   if (nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) < *local)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def_replace(&alu->def, nir_imm_true(b));
   return true;
}

/* nir_lower_explicit_io gives storage buffer loads in nir_address_format_2x32bit_global a load_global with a
 * 2x32 address (stores get store_global_2x32): make them load_global_2x32 */
static bool
fix_load_global(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_global || intr->src[0].ssa->num_components != 2 ||
       intr->src[0].ssa->bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = nir_load_global_2x32(b, intr->def.num_components, intr->def.bit_size, intr->src[0].ssa,
                                     .access = nir_intrinsic_access(intr), .align_mul = nir_intrinsic_align_mul(intr),
                                     .align_offset = nir_intrinsic_align_offset(intr));
   nir_def_replace(&intr->def, v);
   return true;
}

/*
 * pco encodes shifts, logical ops and 32-bit immediates in bitwise groups, none of which has run on the A7 yet
 * (g3_bitwise_why_not()). A shift left by a constant becomes a multiply (main ALU), and every 32-bit constant
 * outside Rogue's constant table (0..31) comes from the unified store (the pool after the buffers, written by the
 * PDS). Other bitwise work is checked after grouping.
 */
struct pool_state {
   struct g3_program *p;
   unsigned base;
   bool failed;
};

static bool
shl_to_mul(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_ishl || alu->def.bit_size != 32 || !nir_src_is_const(alu->src[1].src))
      return false;
   const unsigned k = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]) & 31;
   b->cursor = nir_before_instr(instr);
   nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
   nir_def_replace(&alu->def, nir_imul(b, x, nir_imm_int(b, 1u << k)));
   return true;
}

/*
 * The A7's test op has no working "ne": on the J71 (overlay 15) dne, b = a != 50 ? 1000 : 2000, came out
 * wrong in 33 of 64 lanes, and the transfer kernel's mode != 0 select stored its fill value. Tests that ran:
 * ge, g, z, gz. So a != b on integers is (a ^ b) > 0 unsigned (xor, then tst g after trans_cmp's swap), and
 * on floats a < b || b < a (two tests g; a NaN operand gives false, not true).
 */
static bool
lower_ne(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_ine && alu->op != nir_op_fneu)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
   nir_def *y = nir_mov_alu(b, alu->src[1], alu->def.num_components);
   nir_def *r = alu->op == nir_op_ine ? nir_ult(b, nir_imm_intN_t(b, 0, x->bit_size), nir_ixor(b, x, y))
                                      : nir_ior(b, nir_flt(b, x, y), nir_flt(b, y, x));
   nir_def_replace(&alu->def, r);
   return true;
}

bool
g3_nir_lower_ne(struct nir_shader *nir)
{
   return nir_shader_instructions_pass(nir, lower_ne, nir_metadata_control_flow, NULL);
}

/* pco's min (O_MIN) tests "less" in its own encoding: as a select of a comparison, which trans_cmp() swaps */
static bool
lower_min(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_imin && alu->op != nir_op_umin && alu->op != nir_op_fmin)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
   nir_def *y = nir_mov_alu(b, alu->src[1], alu->def.num_components);
   nir_def *lt = alu->op == nir_op_imin ? nir_ilt(b, x, y) : alu->op == nir_op_umin ? nir_ult(b, x, y)
                                                                                     : nir_flt(b, x, y);
   nir_def_replace(&alu->def, nir_bcsel(b, lt, x, y));
   return true;
}

static bool
const_to_pool(nir_builder *b, nir_instr *instr, void *data)
{
   struct pool_state *st = data;
   if (instr->type != nir_instr_type_load_const)
      return false;
   nir_load_const_instr *lc = nir_instr_as_load_const(instr);
   if (lc->def.bit_size != 32 || lc->def.num_components != 1)
      return false;
   const uint32_t v = lc->value[0].u32;
   if (v < 32)
      return false;
   /* not where an intrinsic needs a constant (load_vtxin_pco's offset), nor an if condition */
   nir_foreach_use_including_if (use, &lc->def) {
      if (nir_src_is_if(use))
         return false;
      nir_instr *u = nir_src_use_instr(use);
      if (u->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(u)->intrinsic != nir_intrinsic_store_global_2x32)
         return false;
      if (u->type != nir_instr_type_alu && u->type != nir_instr_type_intrinsic)
         return false;
   }
   unsigned i;
   /* the first num_params entries are the caller's parameters (g3_compile_pco()), never shared */
   for (i = st->p->num_params; i < st->p->num_pool && st->p->pool[i] != v; i++)
      ;
   if (i == st->p->num_pool) {
      if (i == G3_MAX_POOL) {
         st->failed = true;
         return false;
      }
      st->p->pool[st->p->num_pool++] = v;
   }
   b->cursor = nir_after_instr(instr);
   nir_def *r = vtxin(b, st->base + i, 1);
   nir_def_rewrite_uses_after(&lc->def, r);
   return true;
}

/* What may reach pco on the A7: refuse every intrinsic outside these by name */
static bool
check_intrinsics(nir_shader *nir, struct g3_program *p)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_tex)
               return refuse(p, "a texture instruction");
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
            switch (in->intrinsic) {
            case nir_intrinsic_load_global_2x32:
            case nir_intrinsic_store_global_2x32:
            /* the dma atomic (r9atomadd ran add; the op is a field of the same form) */
            case nir_intrinsic_global_atomic_pco:
            case nir_intrinsic_load_vtxin_pco:
            case nir_intrinsic_decl_reg:
            case nir_intrinsic_load_reg:
            case nir_intrinsic_store_reg:
               break;
            default:
               return refuse(p, "intrinsic %s", nir_intrinsic_infos[in->intrinsic].name);
            }
         }
      }
   }
   return true;
}

/*
 * The bitwise group shapes the a7-cdm R8 rungs test (compute/R8.md), with the A7's phase-0 bit: pco's O_LOGICAL
 * (phase 0 bypass of s2, phase 1 and/or/xor with s3, no masks; r8pand/r8pxor), O_SHIFT (phase 0 bypass of s1,
 * phase 2 lsl/shr by s4, no test; r8pshl/r8pshr) and O_MOVI32 (phase 0 imm32; r8pimm). NULL if allowed, else why not.
 */
static const char *
g3_bitwise_why_not(const pco_igrp *igrp)
{
   const pco_instr *p0 = igrp->instrs[PCO_OP_PHASE_0], *p1 = igrp->instrs[PCO_OP_PHASE_1],
                   *p2 = igrp->instrs[PCO_OP_PHASE_2];
   const char *env = getenv("PVR_G3_BITWISE");
   if (env && !strcmp(env, "0"))
      return "PVR_G3_BITWISE=0";
   if (!p0)
      return "no phase 0";
   if (p0->op == PCO_OP_BBYP0BM_IMM32 && !p1 && !p2)
      return NULL;
   if (p0->op == PCO_OP_BBYP0S1 && p1 && !p2 && p1->op == PCO_OP_LOGICAL) {
      const enum pco_logiop op = pco_instr_get_mod(p1, PCO_OP_MOD_LOGIOP);
      if (op != PCO_LOGIOP_OR && op != PCO_LOGIOP_AND && op != PCO_LOGIOP_XOR)
         return "a logical op other than or/and/xor";
      if (!pco_ref_is_null(p1->src[0]) || !pco_ref_is_null(p1->src[2]))
         return "a masked logical op";
      return NULL;
   }
   if (p0->op == PCO_OP_BBYP0BM && !p1 && p2 && p2->op == PCO_OP_SHIFT) {
      const enum pco_shiftop op = pco_instr_get_mod(p2, PCO_OP_MOD_SHIFTOP);
      if (op != PCO_SHIFTOP_LSL && op != PCO_SHIFTOP_SHR)
         return "a shift other than lsl/shr";
      if (!pco_ref_is_null(p2->src[2]))
         return "a shift with a test source";
      return NULL;
   }
   return "a bitwise shape the R8 rungs do not test";
}

/*
 * The A7's rules on the final program (after grouping): bitwise groups only in
 * the R8 shapes, no 4-byte (tiled/extended) st, a wdf right after every st.
 */
static bool
g3_pco_check(pco_shader *s, struct g3_program *p)
{
   pco_foreach_func_in_shader (func, s) {
      pco_foreach_block_in_func (block, func) {
         pco_foreach_igrp_in_block (igrp, block) {
            const char *why = igrp->hdr.alutype == PCO_ALUTYPE_BITWISE ? g3_bitwise_why_not(igrp) : NULL;
            if (why) {
               const pco_instr *bi = igrp->instrs[PCO_OP_PHASE_0] ? igrp->instrs[PCO_OP_PHASE_0]
                                     : igrp->instrs[PCO_OP_PHASE_1] ? igrp->instrs[PCO_OP_PHASE_1]
                                                                    : igrp->instrs[PCO_OP_PHASE_2];
               return refuse(p, "a bitwise group (%s: %s)", bi ? pco_op_info[bi->op].str : "?", why);
            }
            /* the A7's test op is 3 bits (see trans_cmp()): no less/lequal, whose fourth bit it ignores */
            const pco_instr *tst =
               igrp->hdr.alutype == PCO_ALUTYPE_MAIN ? igrp->instrs[PCO_OP_PHASE_2_TST] : NULL;
            if (tst && pco_instr_has_mod(tst, PCO_OP_MOD_TST_OP_MAIN)) {
               const enum pco_tst_op_main op = pco_instr_get_tst_op_main(tst);
               if (op == PCO_TST_OP_MAIN_LESS || op == PCO_TST_OP_MAIN_LEQUAL)
                  return refuse(p, "a %s test (the A7's test op has no fourth bit)",
                                op == PCO_TST_OP_MAIN_LESS ? "less" : "lequal");
               if (op == PCO_TST_OP_MAIN_NOTEQUAL)
                  return refuse(p, "a notequal test (wrong on the A7: lower_ne())");
            }
            pco_instr *be = igrp->hdr.alutype == PCO_ALUTYPE_MAIN ? igrp->instrs[PCO_OP_PHASE_BACKEND] : NULL;
            if (!be || be->op != PCO_OP_ST32)
               continue;
            if (igrp->variant.instr[PCO_OP_PHASE_BACKEND].backend != PCO_BACKEND_ST_IMMBL)
               return refuse(p, "a st in form %u (only the 3-byte st_immbl ran on the A7)",
                             igrp->variant.instr[PCO_OP_PHASE_BACKEND].backend);
            pco_igrp *next = pco_next_igrp(igrp);
            if (!next || next->hdr.alutype != PCO_ALUTYPE_CONTROL || !next->instrs[PCO_OP_PHASE_CTRL] ||
                next->instrs[PCO_OP_PHASE_CTRL]->op != PCO_OP_WDF)
               return refuse(p, "a st not followed by its wdf (the A7 reads a store's data late)");
         }
      }
   }
   return true;
}

bool
g3_compile_pco(void *pco, struct nir_shader *nir, struct g3_program *out)
{
   pco_ctx *ctx = pco;
   void *mem_ctx = ralloc_context(NULL);
   pco_data data = { 0 };
   struct lower_state st = { .p = out };
   bool ok = false;

   /* an internal program's parameters (pvr_arch_g3_compute.c's copy kernel): pool entries 0..num_params-1,
    * unified registers G3_PCO_BUFFER0 + i with no buffers, each dispatch's own values */
   const unsigned num_params = out->num_params;
   const bool movi_consts = out->movi_consts;
   memset(out, 0, sizeof(*out));
   out->num_params = num_params;
   out->movi_consts = movi_consts;
   out->num_pool = num_params;
   out->pco = true;
   if (nir->info.stage != MESA_SHADER_COMPUTE) {
      refuse(out, "a non-compute shader");
      goto out;
   }
   if (nir->info.workgroup_size_variable || nir->info.workgroup_size[1] != 1 ||
       nir->info.workgroup_size[2] != 1 || !nir->info.workgroup_size[0] || nir->info.workgroup_size[0] > 32) {
      refuse(out, "a %ux%ux%u workgroup (Nx1x1 with N <= 32: one task)", nir->info.workgroup_size[0],
             nir->info.workgroup_size[1], nir->info.workgroup_size[2]);
      goto out;
   }
   out->local_size = nir->info.workgroup_size[0];
   for (unsigned i = 0; i < 3; i++)
      data.cs.workgroup_size[i] = nir->info.workgroup_size[i];

   /* the device reports a subgroup size of 1 (the Apple paths); subgroup operations are refused below */
   nir->info.api_subgroup_size = 0;
   pco_preprocess_nir(ctx, nir, &data);
   NIR_PASS(_, nir, nir_shader_instructions_pass, drop_instance_check, nir_metadata_control_flow,
            &out->local_size);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dead_cf);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_sysvals, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_descriptor, nir_metadata_control_flow, &st);
   if (st.failed)
      goto out;
   NIR_PASS(_, nir, nir_opt_dce);
   {
      /* threadgroup memory: a buffer slice per workgroup, barriers removed (lower_shmem()) */
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
      out->shmem_size = ALIGN_POT(nir->info.shared_size, 16);
      struct shmem_state ss = { .p = out };
      if (out->shmem_size) {
         if (out->num_buffers == G3_MAX_BUFFERS) {
            refuse(out, "threadgroup memory and %u storage buffers", G3_MAX_BUFFERS);
            goto out;
         }
         ss.reg = G3_PCO_BUFFER0 + 2 * out->num_buffers;
         out->buffers[out->num_buffers].set = G3_SHMEM_SET;
         out->buffers[out->num_buffers++].binding = 0;
      }
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_shmem, nir_metadata_control_flow, &ss);
      if (ss.failed)
         goto out;
      nir->info.shared_size = 0;
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, NULL);
   }
   {
      /* one pass both, so that NIR validates only the fixed loads */
      bool progress = false;
      nir_lower_explicit_io(nir, nir_var_mem_ssbo, nir_address_format_2x32bit_global);
      progress |= nir_shader_intrinsics_pass(nir, fix_load_global, nir_metadata_control_flow, NULL);
      (void)progress;
      nir_validate_shader(nir, "after the A7's storage buffer lowering");
   }
   pco_lower_nir(ctx, nir, &data);
   pco_postprocess_nir(ctx, nir, &data);
   {
      /* as few bitwise groups as possible on the A7 (see shl_to_mul()) */
      struct pool_state ps = { .p = out, .base = G3_PCO_BUFFER0 + 2 * out->num_buffers };
      nir_shader_instructions_pass(nir, shl_to_mul, nir_metadata_control_flow, NULL);
      nir_shader_instructions_pass(nir, lower_min, nir_metadata_control_flow, NULL);
      g3_nir_lower_ne(nir);
      if (!out->movi_consts)
         nir_shader_instructions_pass(nir, const_to_pool, nir_metadata_control_flow, &ps);
      nir_opt_dce(nir);
      if (ps.failed) {
         refuse(out, "more than %u 32-bit constants outside 0..31", G3_MAX_POOL);
         goto out;
      }
   }
   if (!check_intrinsics(nir, out))
      goto out;

   pco_shader *s = pco_trans_nir(ctx, nir, &data, mem_ctx);
   if (!s) {
      refuse(out, "pco_trans_nir failed");
      goto out;
   }
   pco_process_ir(ctx, s);
   pco_encode_ir(ctx, s);

   const pco_data *d = pco_shader_data(s);
   if (d->common.spilled_temps || d->common.scratch) {
      refuse(out, "register spilling or scratch memory");
      goto out;
   }
   if (d->common.coeffs || d->common.shareds) {
      refuse(out, "coefficient or shared registers (%u, %u)", d->common.coeffs, d->common.shareds);
      goto out;
   }
   if (s->a7_unencodable) {
      refuse(out, "a short (2-byte) source the A7 cannot encode (an index above 255 or a mux)");
      goto out;
   }
   if (!g3_pco_check(s, out))
      goto out;
   const unsigned size = pco_shader_binary_size(s);
   if (size > sizeof(out->code)) {
      refuse(out, "a %u-byte program (at most %zu)", size, sizeof(out->code));
      goto out;
   }
   memcpy(out->code, pco_shader_binary_data(s), size);
   out->code_size = size;
   out->entry_offset = d->common.entry_offset;
   out->usc_temps = d->common.temps;
   if (out->usc_temps > 4 * 0x3f) {
      refuse(out, "%u temporaries (DOUTU allocates at most 252)", out->usc_temps);
      ok = false;
      goto out;
   }
   out->uses_wgid = true;
   out->unified_regs = G3_PCO_BUFFER0 + 2 * out->num_buffers + ALIGN_POT(out->num_pool, 2);

   /* the PDS writes: {wgid, groups} -> vi0, buffer k -> vi8 + 2k, the lane -> vi4 (temps last, as R6) */
   out->num_writes = 0;
   out->writes[out->num_writes++] = (struct g3_pds_write){ G3_PDS_WGID, 0, 0, G3_PCO_WGID };
   for (unsigned k = 0; k < out->num_buffers; k++)
      out->writes[out->num_writes++] = (struct g3_pds_write){
         out->buffers[k].set == G3_SHMEM_SET ? G3_PDS_SHMEM : G3_PDS_BUFFER, k, 0, G3_PCO_BUFFER0 + 2 * k };
   for (unsigned i = 0; i < out->num_pool; i += 2)
      out->writes[out->num_writes++] =
         (struct g3_pds_write){ G3_PDS_POOL, 0, i / 2, G3_PCO_BUFFER0 + 2 * out->num_buffers + i };
   out->writes[out->num_writes++] = (struct g3_pds_write){ G3_PDS_LANE, 0, 0, G3_PCO_LANE };
   if (getenv("PVR_G3_PCO_PRINT"))
      pco_print_shader(s, stderr, "a7");
   ok = true;

out:
   ralloc_free(mem_ctx);
   return ok;
}

/*
 * The A7's transfer kernel (pvr_arch_g3_compute.c g3_cmd_copy()): one workgroup of 32 lanes copies or fills a 2D
 * region of dwords, lane l taking the dwords l, l + 32, .. of each row, rows one after another. Only forms that
 * ran on the J71: ld/st with a wdf, loops on a tst ge (ploop), imadd, movc. Its parameters are pool entries
 * (G3_COPY_*: unified registers 8 + i, written by each dispatch's PDS), so one program serves every transfer.
 */
bool
g3_build_copy(void *pco_ctx, struct g3_program *out, const uint32_t *imm, bool bypass, bool fill_only)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, g3_pco_nir_options(), "a7-copy");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   /* imm: the parameters baked in as constants (diagnostics: no parameter registers) */
#define P(i) (imm ? nir_imm_int(&b, imm[i]) : nir_load_vtxin_pco(&b, 1, nir_imm_int(&b, G3_PCO_BUFFER0 + (i))))
   nir_def *src_lo = P(G3_COPY_SRC_LO), *src_hi = P(G3_COPY_SRC_HI);
   nir_def *dst_lo = P(G3_COPY_DST_LO), *dst_hi = P(G3_COPY_DST_HI);
   nir_def *w = P(G3_COPY_WIDTH), *h = P(G3_COPY_HEIGHT);
   nir_def *sp = P(G3_COPY_SRC_PITCH), *dp = P(G3_COPY_DST_PITCH);
   nir_def *fill = P(G3_COPY_FILL), *mode = P(G3_COPY_MODE);
#undef P
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_variable *yv = nir_local_variable_create(b.impl, glsl_uint_type(), "y");
   nir_variable *xv = nir_local_variable_create(b.impl, glsl_uint_type(), "x");
   nir_store_var(&b, yv, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   {
      nir_def *y = nir_load_var(&b, yv);
      nir_break_if(&b, nir_uge(&b, y, h));
      nir_store_var(&b, xv, lane, 1);
      nir_push_loop(&b);
      {
         nir_def *x = nir_load_var(&b, xv);
         nir_break_if(&b, nir_uge(&b, x, w));
         nir_def *x4 = nir_imul_imm(&b, x, 4);
         nir_def *soff = nir_iadd(&b, nir_imul(&b, y, sp), x4);
         nir_def *doff = nir_iadd(&b, nir_imul(&b, y, dp), x4);
         /* no carry: transfers stay within one 4 GiB window (the A7's heaps) */
         /* bypass: the ld skips the MCU cache (diagnostics). Copy and fill are two programs: with one, a select on
          * the mode register (tst ne, movc) stored the fill value in copy mode on the J71 (overlays 12-14) */
         (void)mode;
         nir_def *v = fill_only ? fill
                                : nir_load_global_2x32(&b, 1, 32, nir_vec2(&b, nir_iadd(&b, src_lo, soff), src_hi),
                                                       .access = bypass ? ACCESS_COHERENT : 0);
         nir_store_global_2x32(&b, v, nir_vec2(&b, nir_iadd(&b, dst_lo, doff), dst_hi), .write_mask = 1);
         nir_store_var(&b, xv, nir_iadd_imm(&b, x, 32), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_var(&b, yv, nir_iadd_imm(&b, y, 1), 1);
   }
   nir_pop_loop(&b, NULL);
   nir_lower_vars_to_ssa(b.shader);
   memset(out, 0, sizeof(*out));
   out->num_params = imm ? 0 : G3_COPY_PARAMS;
   out->movi_consts = imm != NULL;
   return g3_compile_pco(pco_ctx, b.shader, out);
}

/*
 * The A7's byte-granular transfer kernel (pvr_arch_g3_compute.c): rows of any byte length at any byte offset
 * and pitch (8- and 16-bit formats, sub-rectangles). Lane l writes destination dwords l, l + 32, .. of each row,
 * built from the source bytes with shifts and masks (bitwise groups that ran: r8, pbits), and keeps the bytes of
 * an edge dword outside the row (a read-modify-write; rows run one after another in the 32 lanes, so a dword two
 * rows share is never written by two lanes at once). Parameters as g3_build_copy(), WIDTH in bytes; fill_only
 * stores the 32-bit FILL pattern (already replicated for 8/16-bit texels).
 */
static nir_def *
al4(nir_builder *b, nir_def *x)
{
   return nir_ishl_imm(b, nir_ushr_imm(b, x, 2), 2); /* x & ~3 without the constant */
}

bool
g3_build_copy_bytes(void *pco_ctx, struct g3_program *out, bool fill_only)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, g3_pco_nir_options(), "a7-copy-bytes");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
#define P(i) nir_load_vtxin_pco(&b, 1, nir_imm_int(&b, G3_PCO_BUFFER0 + (i)))
   nir_def *src_lo = P(G3_COPY_SRC_LO), *src_hi = P(G3_COPY_SRC_HI);
   nir_def *dst_lo = P(G3_COPY_DST_LO), *dst_hi = P(G3_COPY_DST_HI);
   nir_def *n = P(G3_COPY_WIDTH), *h = P(G3_COPY_HEIGHT);
   nir_def *sp = P(G3_COPY_SRC_PITCH), *dp = P(G3_COPY_DST_PITCH);
   nir_def *fill = P(G3_COPY_FILL);
#undef P
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_variable *yv = nir_local_variable_create(b.impl, glsl_uint_type(), "y");
   nir_variable *kv = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
   nir_store_var(&b, yv, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   {
      nir_def *y = nir_load_var(&b, yv);
      nir_break_if(&b, nir_uge(&b, y, h));
      nir_def *db = nir_iadd(&b, dst_lo, nir_imul(&b, y, dp));      /* the row's first byte */
      nir_def *sb = nir_iadd(&b, src_lo, nir_imul(&b, y, sp));
      nir_def *end = nir_iadd(&b, db, n);                            /* one past its last byte */
      nir_def *first = al4(&b, db);
      nir_def *ndw = nir_ushr_imm(&b, nir_isub(&b, al4(&b, nir_iadd_imm(&b, end, 3)), first), 2);
      nir_store_var(&b, kv, lane, 1);
      nir_push_loop(&b);
      {
         nir_def *k = nir_load_var(&b, kv);
         nir_break_if(&b, nir_uge(&b, k, ndw));
         nir_def *a = nir_iadd(&b, first, nir_imul_imm(&b, k, 4));
         nir_def *v = fill;
         if (!fill_only) {
            nir_def *s = nir_iadd(&b, sb, nir_isub(&b, a, db));     /* the source byte for byte 0 of this dword */
            nir_def *s4 = al4(&b, s);
            nir_def *sh = nir_ishl_imm(&b, nir_iand_imm(&b, s, 3), 3);
            nir_def *aligned = nir_ult_imm(&b, sh, 1);
            /* the dwords read stay inside the source row's (the bytes from outside it are masked off) */
            nir_def *sfirst = al4(&b, sb);
            nir_def *slast = al4(&b, nir_isub(&b, nir_iadd(&b, sb, n), nir_imm_int(&b, 1)));
            nir_def *a0 = nir_bcsel(&b, nir_ult(&b, s4, sfirst), sfirst, s4);
            nir_def *a1 = nir_bcsel(&b, aligned, a0, nir_iadd_imm(&b, s4, 4));
            a1 = nir_bcsel(&b, nir_ult(&b, slast, a1), slast, a1);
            nir_def *s0 = nir_load_global_2x32(&b, 1, 32, nir_vec2(&b, a0, src_hi));
            nir_def *s1 = nir_load_global_2x32(&b, 1, 32, nir_vec2(&b, a1, src_hi));
            nir_def *hi = nir_ishl_imm(&b, nir_ishl(&b, s1, nir_isub(&b, nir_imm_int(&b, 24), sh)), 8);
            v = nir_ior(&b, nir_ushr(&b, s0, sh), nir_bcsel(&b, aligned, nir_imm_int(&b, 0), hi));
         }
         /* bytes j of this dword inside the row: lo <= j < hi */
         nir_def *lo = nir_bcsel(&b, nir_ult(&b, a, db), nir_isub(&b, db, a), nir_imm_int(&b, 0));
         nir_def *hi = nir_bcsel(&b, nir_ult(&b, end, nir_iadd_imm(&b, a, 4)), nir_isub(&b, end, a), nir_imm_int(&b, 4));
         /* the row's bytes of this dword, lo <= j < hi (hi > lo), as a mask; the bytes outside it kept with a
          * subtraction (no complement: few 32-bit constants, and an and-not is a logical op the A7 has not run) */
         nir_def *gap = nir_imul_imm(&b, nir_isub(&b, nir_iadd_imm(&b, lo, 4), hi), 8); /* 8 * (4 - (hi - lo)) */
         nir_def *m = nir_ishl(&b, nir_ushr(&b, nir_imm_int(&b, ~0u), gap), nir_imul_imm(&b, lo, 8));
         nir_def *old = nir_load_global_2x32(&b, 1, 32, nir_vec2(&b, a, dst_hi));
         nir_def *res = nir_iadd(&b, nir_isub(&b, old, nir_iand(&b, old, m)), nir_iand(&b, v, m));
         nir_store_global_2x32(&b, res, nir_vec2(&b, a, dst_hi), .write_mask = 1);
         nir_store_var(&b, kv, nir_iadd_imm(&b, k, 32), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_var(&b, yv, nir_iadd_imm(&b, y, 1), 1);
   }
   nir_pop_loop(&b, NULL);
   nir_lower_vars_to_ssa(b.shader);
   memset(out, 0, sizeof(*out));
   out->num_params = G3_COPY_PARAMS;
   return g3_compile_pco(pco_ctx, b.shader, out);
}
