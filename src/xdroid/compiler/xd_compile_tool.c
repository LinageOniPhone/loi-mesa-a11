/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * xd_compile: compile an OpenCL kernel (SPIR-V, e.g. from mesa_clc) to A11
 * machine code.
 *
 *    xd_compile KERNEL.spv ENTRYPOINT OUT.bin [-v]
 *
 * Kernel arguments are expected in uniform registers at their byte offset
 * (argument at byte B = uniform half B / 2; buffer 1 at u2_u3, as in the
 * A11's Metal kernels). -v prints the NIR and the compiler's IR.
 *
 * Fragment shaders (--stage frag) take the colour attachments as
 * xd_binary.rt_* (docs/G10-TILE-STORES.md), one option per attachment:
 *
 *    --rt I=F,OFFSET,COMPS,INT   attachment I: tile format F, byte offset,
 *                                components, 0 float / 1 uint / 2 sint
 *    --blend I[:MASK]            blend attachment I as GL's driver does
 *                                (nir_lower_blend: source alpha, one minus
 *                                source alpha; colour mask MASK, hex), so
 *                                the program reads the tile (needs --rt I)
 *    --fetch I:MASK              only the colour mask MASK on attachment I
 *                                (no blending): the masked-out components
 *                                are the tile's, read back
 */

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_lower_blend.h"
#include "compiler/spirv/nir_spirv.h"
#include "xd_compiler.h"

static int
vec4_slots(const struct glsl_type *type, bool bindless)
{
   return glsl_count_vec4_slots(type, false, bindless);
}

/* a pipe format with attachment a's component count and kind, for
 * nir_lower_blend (it looks at the count, float/integer, and sRGB) */
static enum pipe_format
blend_format(const struct xd_binary *b, unsigned a)
{
   static const enum pipe_format f[][4] = {
      {PIPE_FORMAT_R8_UNORM, PIPE_FORMAT_R8G8_UNORM, PIPE_FORMAT_R8G8B8_UNORM,
       PIPE_FORMAT_R8G8B8A8_UNORM},
      {PIPE_FORMAT_R32_UINT, PIPE_FORMAT_R32G32_UINT, PIPE_FORMAT_R32G32B32_UINT,
       PIPE_FORMAT_R32G32B32A32_UINT},
      {PIPE_FORMAT_R32_SINT, PIPE_FORMAT_R32G32_SINT, PIPE_FORMAT_R32G32B32_SINT,
       PIPE_FORMAT_R32G32B32A32_SINT},
      {PIPE_FORMAT_R16_FLOAT, PIPE_FORMAT_R16G16_FLOAT, PIPE_FORMAT_R16G16B16_FLOAT,
       PIPE_FORMAT_R16G16B16A16_FLOAT},
      {PIPE_FORMAT_R32_FLOAT, PIPE_FORMAT_R32G32_FLOAT, PIPE_FORMAT_R32G32B32_FLOAT,
       PIPE_FORMAT_R32G32B32A32_FLOAT},
   };
   const unsigned n = CLAMP(b->rt_comps[a], 1, 4) - 1;
   if (b->rt_int[a])
      return f[b->rt_int[a] == 2 ? 2 : 1][n];
   if (b->rt_format[a] == 1)
      return f[3][n];
   if (b->rt_format[a] == 2)
      return f[4][n];
   if (b->rt_format[a] == 8)
      return PIPE_FORMAT_R10G10B10A2_UNORM;
   if (b->rt_format[a] == 10 && n == 3)
      return PIPE_FORMAT_R8G8B8A8_SRGB;
   return f[0][n];
}

/*
 * Blending as x-droid's gallium driver does it (xd_gl.c lower_blend): the
 * program's IO lowered to intrinsics, nir_lower_blend (its framebuffer
 * reads become load_output with fb_fetch_output), then variables again for
 * xd_preprocess_nir
 */
static void
lower_blend(nir_shader *nir, const struct xd_binary *b, unsigned blend, unsigned fetch,
            const unsigned *mask)
{
   nir_lower_blend_options o;
   /* the inputs' interpolation, which load_input does not carry (variables
    * made again from it are flat) */
   uint8_t interp[VARYING_SLOT_MAX] = {0};
   bool centroid[VARYING_SLOT_MAX] = {false}, sample[VARYING_SLOT_MAX] = {false};

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in) {
      if (var->data.location >= 0 && var->data.location < VARYING_SLOT_MAX) {
         interp[var->data.location] = var->data.interpolation;
         centroid[var->data.location] = var->data.centroid;
         sample[var->data.location] = var->data.sample;
      }
   }

   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries, nir_shader_get_entrypoint(nir), true,
            false);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   nir_assign_io_var_locations(nir, nir_var_shader_in, &nir->num_inputs, nir->info.stage);
   nir_assign_io_var_locations(nir, nir_var_shader_out, &nir->num_outputs, nir->info.stage);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, vec4_slots,
            (nir_lower_io_options)0);
   nir->info.io_lowered = true;

   memset(&o, 0, sizeof(o));
   for (unsigned a = 0; a < 8; ++a) {
      const nir_lower_blend_channel ch = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                                          PIPE_BLENDFACTOR_ZERO};
      o.rt[a].rgb = o.rt[a].alpha = ch;
      o.rt[a].colormask = 0xf;
      o.format[a] = a < b->rt_count && b->rt_comps[a] ? blend_format(b, a)
                                                      : PIPE_FORMAT_R8G8B8A8_UNORM;
      if (blend >> a & 1) {
         const nir_lower_blend_channel bl = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
                                             PIPE_BLENDFACTOR_INV_SRC_ALPHA};
         o.rt[a].rgb = o.rt[a].alpha = bl;
      }
      if ((blend | fetch) >> a & 1)
         o.rt[a].colormask = mask[a];
   }
   NIR_PASS(_, nir, nir_lower_blend, &o);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_shader_out)
      exec_node_remove(&var->node);
   NIR_PASS(_, nir, nir_unlower_io_to_vars, false);
   nir->info.io_lowered = false;
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in) {
      if (var->data.location >= 0 && var->data.location < VARYING_SLOT_MAX) {
         var->data.interpolation = interp[var->data.location];
         var->data.centroid = centroid[var->data.location];
         var->data.sample = sample[var->data.location];
      }
   }
}

int
main(int argc, char **argv)
{
   if (argc < 4) {
      fprintf(stderr, "usage: %s KERNEL.spv ENTRYPOINT OUT.bin [-v] [--stage vert|frag] [--rt I=F,OFF,COMPS,INT]...\n"
                      "       [--background LOADMASK] (the driver's background program: no input file)\n",
              argv[0]);
      return 1;
   }
   bool verbose = false;
   mesa_shader_stage stage = MESA_SHADER_KERNEL;
   struct xd_binary bin = {0};
   unsigned blend = 0, fetch = 0, mask[8];
   int background = -1; /* --background LOADMASK: the driver's background program */
   for (int i = 4; i < argc; ++i) {
      unsigned a, f, off, n, in;
      if (!strcmp(argv[i], "-v"))
         verbose = true;
      else if (!strcmp(argv[i], "--rt") && i + 1 < argc) {
         if (sscanf(argv[++i], "%u=%u,%u,%u,%u", &a, &f, &off, &n, &in) != 5 || a >= 8 ||
             f >= 16 || off >= 64 || n > 4 || in > 2) {
            fprintf(stderr, "--rt I=F,OFFSET,COMPS,INT, not %s\n", argv[i]);
            return 1;
         }
         bin.rt_count = MAX2(bin.rt_count, a + 1);
         bin.rt_format[a] = f;
         bin.rt_offset[a] = off;
         bin.rt_comps[a] = n;
         bin.rt_int[a] = in;
      } else if (!strcmp(argv[i], "--blend") && i + 1 < argc) {
         unsigned m = 0xf;
         if (sscanf(argv[++i], "%u:%x", &a, &m) < 1 || a >= 8) {
            fprintf(stderr, "--blend I[:MASK], not %s\n", argv[i]);
            return 1;
         }
         blend |= 1u << a;
         mask[a] = m & 0xf;
      } else if (!strcmp(argv[i], "--fetch") && i + 1 < argc) {
         unsigned m;
         if (sscanf(argv[++i], "%u:%x", &a, &m) != 2 || a >= 8) {
            fprintf(stderr, "--fetch I:MASK, not %s\n", argv[i]);
            return 1;
         }
         fetch |= 1u << a;
         mask[a] = m & 0xf;
      }
      else if (!strcmp(argv[i], "--background") && i + 1 < argc)
         background = (int)strtoul(argv[++i], NULL, 0);
      else if (!strcmp(argv[i], "--stage") && i + 1 < argc) {
         const char *st = argv[++i];
         stage = !strcmp(st, "vert") ? MESA_SHADER_VERTEX
                 : !strcmp(st, "frag") ? MESA_SHADER_FRAGMENT : MESA_SHADER_NONE;
         if (stage == MESA_SHADER_NONE) {
            fprintf(stderr, "unknown stage %s\n", st);
            return 1;
         }
      }
   }

   if (background >= 0) {
      glsl_type_singleton_init_or_ref();
      nir_shader *nir = xd_background_nir(&bin, background);
      xd_preprocess_nir(nir);
      if (verbose)
         nir_print_shader(nir, stderr);
      if (!xd_compile_nir(nir, &bin, verbose ? stderr : NULL)) {
         fprintf(stderr, "compilation failed\n");
         return 1;
      }
      FILE *fp = fopen(argv[3], "wb");
      fwrite(bin.code, 1, bin.size, fp);
      fclose(fp);
      printf("%s: %u bytes of A11 code, %u register halves\n", argv[3], bin.size, bin.nr_halves);
      ralloc_free(nir);
      return 0;
   }
   int fd = open(argv[1], O_RDONLY);
   if (fd < 0) {
      perror(argv[1]);
      return 1;
   }
   struct stat st;
   fstat(fd, &st);
   const uint32_t *spirv = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
   close(fd);

   glsl_type_singleton_init_or_ref();

   /* OpenCL kernels, or Vulkan-style vertex/fragment shaders (GLSL through
    * glslang): push constants (buffer addresses) and buffer references */
   struct spirv_to_nir_options opts = {
      .environment = stage == MESA_SHADER_KERNEL ? NIR_SPIRV_OPENCL : NIR_SPIRV_VULKAN,
      .shared_addr_format = stage == MESA_SHADER_KERNEL ? nir_address_format_32bit_offset_as_64bit
                                                       : nir_address_format_32bit_offset,
      .global_addr_format = nir_address_format_64bit_global,
      .temp_addr_format = stage == MESA_SHADER_KERNEL ? nir_address_format_32bit_offset_as_64bit
                                                     : nir_address_format_32bit_offset,
      .constant_addr_format = nir_address_format_64bit_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
   };

   nir_shader *nir = spirv_to_nir(spirv, st.st_size / 4, NULL, 0, stage, argv[2], &opts,
                                  &xd_nir_options);
   if (!nir) {
      fprintf(stderr, "spirv_to_nir failed\n");
      return 1;
   }

   if (blend | fetch)
      lower_blend(nir, &bin, blend, fetch, mask);
   xd_preprocess_nir(nir);
   if (verbose)
      nir_print_shader(nir, stderr);

   if (!xd_compile_nir(nir, &bin, verbose ? stderr : NULL)) {
      fprintf(stderr, "compilation failed\n");
      return 1;
   }

   FILE *fp = fopen(argv[3], "wb");
   fwrite(bin.code, 1, bin.size, fp);
   fclose(fp);
   printf("%s: %u bytes of A11 code, %u register halves, %u bytes of scratch\n", argv[3],
          bin.size, bin.nr_halves, bin.scratch_bytes);

   ralloc_free(nir);
   glsl_type_singleton_decref();
   return 0;
}
