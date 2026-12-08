/* SPDX-License-Identifier: MIT */
/*
 * NIR -> G9P (Apple A10 shader ISA) compiler for compute, vertex and
 * fragment shaders: control flow, integer and float ALU, storage buffers,
 * push constants, vertex attributes from memory, vec4 varyings and one
 * colour output; everything else is rejected with a message.
 */
#ifndef G9P_COMPILE_H
#define G9P_COMPILE_H

#include <stdbool.h>
#include <stdint.h>

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_lower_blend.h"
#include "util/format/u_formats.h"

#include "g9p_formats.h"
#include "g9p_texture_binding.h"

#include "g9p_a9.h"
/*
 * Common-store buffer slots per shader; a vertex binding takes two (its
 * address and stride), and Zink gives each attribute its own binding
 */
/* A buffer slot's binding: the array element above the binding number */
#define G9P_BINDING_ELEMENT_SHIFT 8
/* On a slot's binding: the buffer's size (the descriptor's dword 2), not its address */
#define G9P_BINDING_SIZE (1u << 30)
/*
 * On a slot's binding: the address of the descriptor itself, for a storage
 * image's record (struct g9p_storage_image)
 */
#define G9P_BINDING_DESCRIPTOR (1u << 29)
/* On a fragment shader's slot: the buffer's address (2 dwords), for loads at offsets not known at compile time */
#define G9P_BINDING_ADDR (1u << 28)
#define G9P_BINDING_FLAGS (G9P_BINDING_SIZE | G9P_BINDING_DESCRIPTOR | G9P_BINDING_ADDR)

/*
 * A10 compute storage images are read and written as memory
 * (lower_storage_image()): their descriptor holds this record in place of
 * texture state. The texels of the view's level and first layer, as the
 * sampler lays them out. Twiddled, the low @bits bits of x and y are
 * interleaved (y in bit 0) and the rest of the longer side follows, so a
 * texel's index is col(x) + row(y) with disjoint bits. A linear image is the
 * same with no interleaved bits and @row_bytes per row: texel
 * col(x) * cpp + row(y) * row_bytes, with @row_bytes the texel size when
 * twiddled.
 */
struct g9p_storage_image {
   uint64_t base;
   uint32_t bits;
   uint32_t row_bytes;
   uint32_t layer_stride;
   uint32_t width, height, layers;
};
#define G9P_MAX_BUFFERS 40 /* 16 vertex bindings x address and stride, 4 capture buffers, uniforms */
#define G9P_MAX_ATTRIBS 16
/*
 * vec4 varyings: a fragment iterate's index (7 bits) holds W and 120 components, and
 * the coefficient count (6 bits) two per vec4 with W
 */
#define G9P_MAX_VARYINGS 30
/*
 * Texture state in the common store (Apple's layout for n textures, metal-tt):
 * texture t's state (8 dwords) at dword 8t, its sampler (2 dwords) at 8n + 2t,
 * from dword 0 in fragment shaders and after the buffers' address slots in
 * vertex shaders. In fragment shaders the buffers' contents follow from
 * g9p_fs_buf_base(), one after the other with the dwords each is read for (at
 * most G9P_FS_BUF_DWORDS), which the shader reads as uniform operands (as Apple's
 * fragment code does).
 */
#define G9P_VS_TEX_BASE (2 * G9P_MAX_BUFFERS)
/*
 * Compute shaders: the textures' words from dword 96, past the buffers' address slots and the
 * thread count after them (2 * G9P_MAX_BUFFERS + 1 dwords), so that 16 textures end at 255,
 * the last dword a sample's state and sampler fields reach
 */
#define G9P_CS_TEX_BASE 96
/*
 * Vertex shaders: the first dwords of each buffer they read at constant offsets, copied into
 * the common store per draw from g9p_vs_buf_base() (the buffers in slot order,
 * buffers[k].dwords each) and read as uniform operands instead of a memory load and a wait
 * each
 */
#define G9P_VS_BUF_DWORDS 256
/* uniform operands of vertex code reach dword 255 (dEQP ubo: from 240 on they read wrong) */
#define G9P_VS_UNIFORM_LIMIT 256
#define G9P_FS_BUF_DWORDS 512
#define G9P_MAX_FS_RUNS 64
/*
 * A DOUTD program's DMAs: its data (two address dwords and a control dword each) holds at
 * most 128 dwords. 42 DMAs draw right, 43 hang the fragment job.
 */
#define G9P_PDS_MAX_DMAS 42
/*
 * A PDS task has 128 constant dwords. Each DMA uses a source address (two
 * dwords) and a control word. A larger PDS data allocation does not enlarge
 * the constant register bank: operands >= 128 address PDS temporaries.
 * Keep textures in one descriptor table so many fragment buffer bindings do
 * not exhaust the DOUT source registers. Buffer contents still DMA directly
 * from their GPU addresses; no CPU readback or visibility change is needed.
 */
#define G9P_FS_MAX_DMAS (128u / 3u)
#define G9P_FS_TEXTURE_TABLE_FROM 1
#define G9P_FS_TEXTURE_DMAS(n) ((n) ? 1u : 0u)

static inline unsigned
g9p_tex_state(unsigned base, unsigned t)
{
   return base + 8 * t;
}

static inline unsigned
g9p_tex_sampler(unsigned base, unsigned n, unsigned t)
{
   return base + 8 * n + 2 * t;
}

/* Where a vertex shader with @num_textures textures has its uniform dwords (G9P_VS_BUF_DWORDS) */
static inline unsigned
g9p_vs_buf_base(unsigned num_textures)
{
   return num_textures ? g9p_tex_sampler(G9P_VS_TEX_BASE, num_textures, num_textures)
                       : G9P_VS_TEX_BASE;
}

static inline unsigned
g9p_fs_buf_base(unsigned n)
{
   return n <= 1 ? 16 : (10 * n + 15) & ~15u;
}

/* Compute: where shared variables start in threadgroup memory (the workgroup IDs before) */
#define G9P_SHARED_BASE 16
/* Compute: gl_NumWorkGroups, x and y in binding 0's slot, z in binding 1's (filled per dispatch) */
#define G9P_NUM_WORKGROUPS (~22u)
/* Device-backed workgroup memory, binding 0. */
#define G9P_SHARED_SPILL (~24u)
/* A9 image atomics (g9p_a9_compute.h): a storage image's base address, and the address of its
 * {Morton bits, layer stride} (filled per dispatch); binding: set << 16 | binding (< 256) */
#define G9P_IMAGE_BASE (~25u)
#define G9P_IMAGE_INFO (~26u)
/* A draw's parameters: binding 0's slot holds firstInstance (filled per draw) */
#define G9P_DRAW_PARAMS (~23u)
/* The set of the push-constant slot (its address is loaded like a buffer's) */
#define G9P_PUSH_CONSTANTS (~0u)
/* The set of the dynamic blend constants (binding 0): 4 floats */
#define G9P_BLEND_CONSTANTS (~5u)
/* The set of target t's memory (binding t) when it overflows: address, pitch (3 dwords) */
#define G9P_OVERFLOW_TARGETS (~20u)
/*
 * The set of the device's barrier counters (binding 0), for workgroups of more
 * than one task: G9P_BARRIER_SLOTS slots of a count and a generation
 */
#define G9P_BARRIER_COUNTERS (~27u)
#define G9P_BARRIER_SLOTS 4096u
/* The set of a draw's coverage state (binding 0): the sample mask, alpha to coverage */
#define G9P_COVERAGE (~21u)
/* The set of the front face state: one word, ~0 for clockwise */
#define G9P_FRONT_FACE (~6u)
/* The set of vertex buffer slots (binding = the vertex buffer binding) */
#define G9P_VERTEX_BUFFERS (~1u)
/*
 * The set of the viewport buffer (binding 0): 8 floats, x/y/z scale and
 * offset (scale x, offset x, scale y, offset y, scale z, offset z), read by
 * vertex shaders that pass the fragment position on
 */
#define G9P_VIEWPORT (~2u)
/*
 * The set of vertex buffer stride slots (binding = the vertex buffer
 * binding): the stride as a 64-bit value, filled per draw (strides can be
 * dynamic state)
 */
#define G9P_VERTEX_STRIDES (~3u)
/*
 * The set of transform feedback's slots, filled per draw: buffer b's capture
 * address (binding b), the vertices per instance, and a mask on the record
 * offsets (0 sends every store to one place while not capturing)
 */
#define G9P_XFB (~7u)
#define G9P_XFB_NUM_VERTICES 4
#define G9P_XFB_MASK 5
/*
 * gl_FragCoord comes in a varying (window x, y, z, 1/w) the vertex shader
 * writes after its own (g9p_frag_coord_slot()), iterated without
 * perspective correction: the position read's 16-bit results are not
 * decoded for f32 use yet
 */

/*
 * A vertex attribute from a vertex buffer: loaded as 32-bit words, and
 * formats with smaller channels (Qt Quick's 8-bit colours) unpacked in the
 * shader
 */
struct g9p_vertex_attrib {
   bool present;
   bool per_instance; /* indexed by the instance (r1), not the vertex (r0) */
   unsigned divisor;  /* per-instance: instances per element */
   unsigned binding, offset;
   enum pipe_format format;
};

/* A colour attachment of the pipeline, as the fragment shader writes it */
#define G9P_MAX_HW_TARGETS 4
#define G9P_MAX_TARGETS 8
struct g9p_target {
   bool present;
   enum g9p_output output;
   bool integer, is_float;
   /* colour mask 0 on an integer target: the tile's value stays */
   bool keep;
   /* VkColorComponentFlags, for a target the program writes to memory */
   uint8_t write_mask;
   /* past what a pixel holds: the program writes it to memory */
   bool overflow;
   /* R5G6B5: the PBE keeps floor(v * 2^bits), the shader rounds for it (lower_rgb565_output()) */
   bool rgb565;
};

struct g9p_shader {
   mesa_shader_stage stage;
   G9P_A9_FIELDS
   /* USC code, a multiple of 64 bytes, ending with the end word */
   uint16_t *code;
   unsigned code_size;
   /* fragment: max pixel output words referenced by tile reads / end_fragment */
   unsigned output_words;

   /*
    * Storage buffers by common-store slot: buffer k's address is loaded
    * into common-store dwords 2k-2k+1, the threads per workgroup (both
    * halves) into dword 2 * num_buffers.
    */
   unsigned num_buffers;
   struct {
      unsigned set, binding;
      /* fragment: how many dwords of it the shader reads (from its start) */
      unsigned dwords;
   } buffers[G9P_MAX_BUFFERS];

   /*
    * Fragment: with buffers over the uniform operands' 256 dwords, what is loaded
    * instead of each buffer's first dwords: runs of the dwords it reads
    */
   unsigned num_fs_runs;
   struct {
      uint16_t slot, first, count, dest;
   } fs_runs[G9P_MAX_FS_RUNS];

   /* Registers per thread, mask stack included (G9P_CDM_KERNEL_REGS) */
   unsigned num_regs;

   /* Compute: the workgroup ID is read from threadgroup words 0-2 */
   bool uses_workgroup_id;
   unsigned local_size[3];
   /* compute: bytes of shared variables (after G9P_SHARED_BASE) */
   unsigned shared_size;
   unsigned shared_spill_stride; /* 0: hardware threadgroup memory */

   /*
    * Vertex: varyings written (VARn, each 4 components after the position);
    * fragment: varyings read and whether perspective-correct
    */
   unsigned num_varyings;
   bool varying_perspective[G9P_MAX_VARYINGS];
   bool varying_flat[G9P_MAX_VARYINGS];
   /* Fragment: noperspective inputs, by varying (find_flat_varyings()) */
   bool varying_linear[G9P_MAX_VARYINGS];
   /* Fragment: what the first render target takes; integers its low 16 bits */
   enum g9p_output output;
   bool output_int;
   bool output_float;
   struct g9p_target targets[G9P_MAX_TARGETS];
   /* Vertex: output dwords (4 + 4 x num_varyings) */
   unsigned num_outputs;

   /* Fragment: reads gl_FragCoord (the frag_coord_slot varying) */
   bool uses_frag_coord;
   /* Fragment: reads gl_PointCoord (this varying, filled by the DOUTI's pointsprite bit) */
   bool uses_point_coord;
   unsigned point_coord_slot;
   /* Fragment: may discard (punch-through pass type) */
   bool uses_discard;
   bool writes_depth;
   bool uses_derivatives;
   /* samples with coordinates straight from the varyings (to the sampler or through registers) */
   bool straight_samples;
   /* writes its coverage (sample mask, alpha to coverage) */
   bool writes_coverage;
   bool uses_fbfetch;
   /*
    * Fragment: reads the tile and may discard, with a depth/stencil attachment:
    * the punch-through pass type, so a discarded pixel writes no depth or stencil
    */
   bool punch_fbfetch;
   /*
    * Fragment: premultiplied source-over blended at the end with Apple's
    * half-precision sequence (g9p_blend_src_over()) instead of
    * nir_lower_blend's f32 code
    */
   bool native_blend;
   uint8_t native_blend_kind;  /* enum g9p_blend */
   bool native_keep_alpha;     /* the write mask leaves alpha: the tile's stays */

   /*
    * Fragment: the textures sampled, by common-store slot: combined image
    * samplers, or a sampled image with its separate sampler (sampler_binding
    * -1 for a combined one, whose sampler follows its image)
    */
   unsigned num_textures;
   struct g9p_texture_binding textures[G9P_MAX_TEXTURES];
};

const struct spirv_to_nir_options *g9p_spirv_options(void);
const nir_shader_compiler_options *g9p_nir_options(void);

/* The common-store slot of a (set, binding), added if new; -1 when full */
int g9p_buffer_slot(struct g9p_shader *out, unsigned set, unsigned binding);

/*
 * Lowers and compiles @nir (a compute shader fresh from SPIR-V) into @out;
 * @out->code is allocated on @mem_ctx. Returns false with a message on
 * stderr for anything the backend does not handle yet.
 */
bool g9p_compile_compute(nir_shader *nir, struct g9p_shader *out, bool robust, void *mem_ctx);
bool g9p_compile_compute_bank0(nir_shader *nir, struct g9p_shader *out, bool robust, void *mem_ctx,
                               unsigned bank1);

/* The varying slot after the vertex shader's own: gl_FragCoord's */
unsigned g9p_frag_coord_slot(const nir_shader *vs);

/* Cube samples as 2D array samples per face; false when the shader has none */
bool g9p_lower_cubes_seamful(nir_shader *nir, bool mag_at_half);

/*
 * Vertex shader: @attribs by attribute location (VERT_ATTRIB_GENERIC0 +
 * n); the vertex index arrives in r0. Vertex buffer b's address is loaded
 * into the common store as buffer (G9P_VERTEX_BUFFERS, b). It writes
 * gl_FragCoord's varying at @frag_coord_slot, or not with -1, and with
 * @point_coord reserves the next one for gl_PointCoord.
 */
bool g9p_compile_vertex(nir_shader *nir, const struct g9p_vertex_attrib *attribs,
                        int frag_coord_slot, bool point_coord, struct g9p_shader *out,
                        bool point_size, bool robust, void *mem_ctx);

/*
 * Fragment shader: @blend, if not NULL, is done in the shader (Apple's way:
 * nir_lower_blend, reading the tile's colour); out->uses_fbfetch tells the
 * pipeline to mark its draws translucent.
 */
/*
 * A multisampled pipeline: the fragment program writes its coverage from the draw's
 * sample mask and alpha to coverage, the block of G9P_COVERAGE (binding 0: mask, enable)
 */
struct g9p_coverage {
   bool dynamic;
   uint8_t samples; /* 2, 4 or 8 */
};

bool g9p_folds_discards(const nir_shader *nir);

bool g9p_compile_fragment(nir_shader *nir, unsigned frag_coord_slot,
                          const nir_lower_blend_options *blend, const struct g9p_coverage *coverage,
                          const struct g9p_target targets[G9P_MAX_TARGETS], bool zs_attachment,
                          struct g9p_shader *out, void *mem_ctx);

/*
 * A shader the backend refused, with what its compile was given, for replaying it offline
 * (g9p_replay): written to the directory in G9P_CAPTURE, one file per shader
 */
struct g9p_capture_args {
   uint32_t stage; /* gl_shader_stage */
   int32_t frag_coord_slot;
   uint8_t point_coord, point_size, has_blend, has_coverage;
   struct g9p_vertex_attrib attribs[G9P_MAX_ATTRIBS];
   nir_lower_blend_options blend;
   struct g9p_coverage coverage;
   struct g9p_target targets[G9P_MAX_TARGETS];
   uint8_t zs_attachment;
};

#define G9P_CAPTURE_MAGIC 0x43503947u /* "G9PC" */

void g9p_capture_failure(const nir_shader *nir, const struct g9p_capture_args *args);

#endif /* G9P_COMPILE_H */
