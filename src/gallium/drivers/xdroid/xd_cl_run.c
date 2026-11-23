/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * xd-cl-run: OpenCL kernels through the gallium driver on the phone (x-droid
 * stage 2, docs/MESA-G10.md): SPIR-V -> NIR (spirv_to_nir), the driver's
 * create_compute_state (x-droid's compiler), buffers, global bindings,
 * constant buffer 0 as the kernel arguments, launch_grid.
 *
 *    xd-cl-run CASES RESULTS [/dev/dri/renderD128]
 *
 * CASES (x-droid's scripts/host/pvr-xdtests.py --gallium): "XDCS" u32 1,
 * u32 spv_len, the SPIR-V module (padded to 4), u32 count, per kernel:
 * name[32], entry[64], u32 threads, group, nbufs, per buffer u32 len, bytes
 * (padded to 4). Buffer 0 is the output; argument i is buffer i's address.
 * RESULTS as x-droid's pvr-compute writes them: per kernel u32 status (0 or
 * an error), u32 microseconds, u32 len, buffer 0 (padded to 4).
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/u_inlines.h"
#include "xd_public.h"

#define MAX_BUFS 16

static uint32_t
rd32(const uint8_t **p)
{
   uint32_t v;

   memcpy(&v, *p, 4);
   *p += 4;
   return v;
}

static uint64_t
now_us(void)
{
   struct timespec ts;

   clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec * 1000000ull + ts.tv_nsec / 1000;
}

static void
wr32(FILE *f, uint32_t v)
{
   fwrite(&v, 4, 1, f);
}

int
main(int argc, char **argv)
{
   if (argc < 3) {
      fprintf(stderr, "usage: %s CASES RESULTS [render node]\n", argv[0]);
      return 1;
   }
   int cfd = open(argv[1], O_RDONLY);
   struct stat st;
   if (cfd < 0 || fstat(cfd, &st)) {
      perror(argv[1]);
      return 1;
   }
   const uint8_t *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, cfd, 0);
   if (p == MAP_FAILED || memcmp(p, "XDCS", 4)) {
      fprintf(stderr, "%s: not a case bundle\n", argv[1]);
      return 1;
   }
   p += 4;
   if (rd32(&p) != 1) {
      fprintf(stderr, "%s: unknown version\n", argv[1]);
      return 1;
   }
   uint32_t spv_len = rd32(&p);
   const uint32_t *spirv = (const uint32_t *)p;
   p += (spv_len + 3) & ~3u;
   uint32_t count = rd32(&p);

   int fd = open(argc > 3 ? argv[3] : "/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      perror("render node");
      return 1;
   }
   struct pipe_screen *screen = xd_screen_create(fd);
   if (!screen) {
      fprintf(stderr, "xd-cl-run: no A11 screen\n");
      return 1;
   }
   struct pipe_context *ctx = screen->context_create(screen, NULL, PIPE_CONTEXT_COMPUTE_ONLY);
   printf("xd-cl-run: %s (%s), %u kernels through gallium\n", screen->get_name(screen),
          screen->get_vendor(screen), count);

   const struct spirv_to_nir_options opts = {
      .environment = NIR_SPIRV_OPENCL,
      .shared_addr_format = nir_address_format_32bit_offset_as_64bit,
      .global_addr_format = nir_address_format_64bit_global,
      .temp_addr_format = nir_address_format_32bit_offset_as_64bit,
      .constant_addr_format = nir_address_format_64bit_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
   };

   FILE *out = fopen(argv[2], "wb");
   if (!out) {
      perror(argv[2]);
      return 1;
   }
   unsigned failed = 0;
   for (uint32_t k = 0; k < count; ++k) {
      char name[33] = {0}, entry[65] = {0};
      memcpy(name, p, 32);
      memcpy(entry, p + 32, 64);
      p += 96;
      uint32_t threads = rd32(&p), group = rd32(&p), nbufs = rd32(&p);
      uint32_t len[MAX_BUFS];
      const uint8_t *data[MAX_BUFS];
      for (uint32_t b = 0; b < nbufs && b < MAX_BUFS; ++b) {
         len[b] = rd32(&p);
         data[b] = p;
         p += (len[b] + 3) & ~3u;
      }

      uint32_t status = 0;
      uint64_t t0 = now_us(), us = 0;
      struct pipe_resource *res[MAX_BUFS] = {0};
      uint8_t *result = calloc(1, len[0] + 4);
      nir_shader *nir = spirv_to_nir(spirv, spv_len / 4, NULL, 0, MESA_SHADER_KERNEL, entry,
                                     &opts, screen->nir_options[MESA_SHADER_COMPUTE]);
      struct pipe_compute_state cso = { .ir_type = PIPE_SHADER_IR_NIR, .prog = nir };
      void *cs = nir ? ctx->create_compute_state(ctx, &cso) : NULL;

      if (!cs) {
         status = 1;
      } else {
         uint64_t args[MAX_BUFS] = {0};
         uint32_t *handles[MAX_BUFS];

         for (uint32_t b = 0; b < nbufs; ++b) {
            res[b] = pipe_buffer_create(screen, PIPE_BIND_GLOBAL, PIPE_USAGE_DEFAULT, len[b]);
            if (b) {
               pipe_buffer_write(ctx, res[b], 0, len[b], data[b]);
            } else {
               uint8_t *zero = calloc(1, len[0]);
               pipe_buffer_write(ctx, res[0], 0, len[0], zero);
               free(zero);
            }
            handles[b] = (uint32_t *)&args[b];
         }
         ctx->bind_compute_state(ctx, cs);
         ctx->set_global_binding(ctx, 0, nbufs, res, handles);
         struct pipe_constant_buffer cb = { .user_buffer = args, .buffer_size = 8 * nbufs };
         ctx->set_constant_buffer(ctx, MESA_SHADER_COMPUTE, 0, &cb);
         struct pipe_grid_info grid = {
            .work_dim = 1,
            .block = { group, 1, 1 },
            .grid = { threads / group, 1, 1 },
         };
         t0 = now_us();
         ctx->launch_grid(ctx, &grid);
         us = now_us() - t0;
         pipe_buffer_read(ctx, res[0], 0, len[0], result);
         ctx->set_global_binding(ctx, 0, nbufs, NULL, NULL);
         ctx->delete_compute_state(ctx, cs);
         for (uint32_t b = 0; b < nbufs; ++b)
            pipe_resource_reference(&res[b], NULL);
      }
      printf("  %s: %s, %llu us\n", name, status ? "not compiled" : "launched",
             (unsigned long long)us);
      failed += status != 0;
      wr32(out, status);
      wr32(out, (uint32_t)us);
      wr32(out, len[0]);
      fwrite(result, 1, (len[0] + 3) & ~3u, out);
      free(result);
   }
   fclose(out);
   ctx->destroy(ctx);
   screen->destroy(screen);
   printf("xd-cl-run: results written, %u kernels not compiled\n", failed);
   return failed ? 1 : 0;
}
