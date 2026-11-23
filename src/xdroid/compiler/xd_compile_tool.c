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
 */

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "xd_compiler.h"

int
main(int argc, char **argv)
{
   if (argc < 4) {
      fprintf(stderr, "usage: %s KERNEL.spv ENTRYPOINT OUT.bin [-v] [--stage vert|frag]\n",
              argv[0]);
      return 1;
   }
   bool verbose = false;
   mesa_shader_stage stage = MESA_SHADER_KERNEL;
   for (int i = 4; i < argc; ++i) {
      if (!strcmp(argv[i], "-v"))
         verbose = true;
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

   xd_preprocess_nir(nir);
   if (verbose)
      nir_print_shader(nir, stderr);

   struct xd_binary bin = {0};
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
