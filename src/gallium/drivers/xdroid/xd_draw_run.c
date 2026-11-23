/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 *
 * xd-draw: renders through the gallium driver on the phone (x-droid stage
 * 3, docs/MESA-G10.md): vertex and fragment shaders from SPIR-V (Vulkan
 * style: the vertex buffer's address as a push constant, vertex pulling),
 * a BGRA8 render target, clear, draw_vbo, flush, read back.
 *
 *    xd-draw CASES RESULTS [/dev/dri/renderD128]
 *
 * CASES (x-droid's scripts/host/gpu-draw-check.py): "XDDW" u32 1, u32 count,
 * per render: name[32], u32 width, height, cull_face (PIPE_FACE_x, fronts
 * counter-clockwise), u32 draws (each draws the same vertices), f32 clear
 * rgba[4], u32 vertices, then three blobs (u32 len, bytes, padded to 4):
 * vertex SPIR-V, fragment SPIR-V, vertex buffer. RESULTS: per render u32
 * status (0 or an error), u32 width, height, the pixels (BGRA8, rows of
 * width pixels).
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/u_inlines.h"
#include "xd_public.h"

static uint32_t
rd32(const uint8_t **p)
{
   uint32_t v;

   memcpy(&v, *p, 4);
   *p += 4;
   return v;
}

static const uint8_t *
blob(const uint8_t **p, uint32_t *len)
{
   const uint8_t *b;

   *len = rd32(p);
   b = *p;
   *p += (*len + 3) & ~3u;
   return b;
}

static nir_shader *
spirv(struct pipe_screen *screen, const uint8_t *code, uint32_t len, mesa_shader_stage stage)
{
   const struct spirv_to_nir_options opts = {
      .environment = NIR_SPIRV_VULKAN,
      .shared_addr_format = nir_address_format_32bit_offset,
      .global_addr_format = nir_address_format_64bit_global,
      .temp_addr_format = nir_address_format_32bit_offset,
      .constant_addr_format = nir_address_format_64bit_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
   };

   return spirv_to_nir((const uint32_t *)code, len / 4, NULL, 0, stage, "main", &opts,
                       screen->nir_options[stage]);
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
   if (p == MAP_FAILED || memcmp(p, "XDDW", 4)) {
      fprintf(stderr, "%s: not a render bundle\n", argv[1]);
      return 1;
   }
   p += 4;
   if (rd32(&p) != 1) {
      fprintf(stderr, "%s: unknown version\n", argv[1]);
      return 1;
   }
   uint32_t count = rd32(&p);

   int fd = open(argc > 3 ? argv[3] : "/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (fd < 0) {
      perror("render node");
      return 1;
   }
   struct pipe_screen *screen = xd_screen_create(fd);
   if (!screen) {
      fprintf(stderr, "xd-draw: no A11 screen\n");
      return 1;
   }
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);
   printf("xd-draw: %s, %u renders through gallium\n", screen->get_name(screen), count);
   FILE *out = fopen(argv[2], "wb");
   if (!out) {
      perror(argv[2]);
      return 1;
   }

   unsigned failed = 0;
   for (uint32_t k = 0; k < count; ++k) {
      char name[33] = {0};
      memcpy(name, p, 32);
      p += 32;
      uint32_t W = rd32(&p), H = rd32(&p), cull = rd32(&p), ndraws = rd32(&p);
      union pipe_color_union clear;
      memcpy(clear.f, p, 16);
      p += 16;
      uint32_t nverts = rd32(&p), vlen, flen, blen;
      const uint8_t *vspv = blob(&p, &vlen), *fspv = blob(&p, &flen), *vbuf = blob(&p, &blen);

      uint32_t status = 0;
      uint8_t *pixels = calloc(W * H, 4);
      struct pipe_shader_state vss = { .type = PIPE_SHADER_IR_NIR };
      struct pipe_shader_state fss = { .type = PIPE_SHADER_IR_NIR };
      vss.ir.nir = spirv(screen, vspv, vlen, MESA_SHADER_VERTEX);
      fss.ir.nir = spirv(screen, fspv, flen, MESA_SHADER_FRAGMENT);
      void *vs = vss.ir.nir ? ctx->create_vs_state(ctx, &vss) : NULL;
      void *fs = fss.ir.nir ? ctx->create_fs_state(ctx, &fss) : NULL;

      struct pipe_resource tmpl = {
         .target = PIPE_TEXTURE_2D,
         .format = PIPE_FORMAT_B8G8R8A8_UNORM,
         .width0 = W, .height0 = H, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET,
      };
      struct pipe_resource *rt = screen->resource_create(screen, &tmpl);
      struct pipe_resource *vb = pipe_buffer_create(screen, PIPE_BIND_VERTEX_BUFFER,
                                                    PIPE_USAGE_DEFAULT, blen);
      if (!vs || !fs || !rt || !vb) {
         status = !vs || !fs ? 1 : 2;
      } else {
         pipe_buffer_write(ctx, vb, 0, blen, vbuf);
         struct pipe_framebuffer_state fb = { .width = W, .height = H, .nr_cbufs = 1 };
         fb.cbufs[0].format = tmpl.format;
         fb.cbufs[0].texture = rt;
         ctx->set_framebuffer_state(ctx, &fb);
         ctx->bind_vs_state(ctx, vs);
         ctx->bind_fs_state(ctx, fs);
         struct pipe_rasterizer_state rs = { .cull_face = cull, .front_ccw = 1 };
         void *rso = ctx->create_rasterizer_state(ctx, &rs);
         ctx->bind_rasterizer_state(ctx, rso);
         uint64_t addr = screen->resource_get_address(screen, vb);
         struct pipe_constant_buffer cb = { .user_buffer = &addr, .buffer_size = 8 };
         ctx->set_constant_buffer(ctx, MESA_SHADER_VERTEX, 0, &cb);
         ctx->clear(ctx, PIPE_CLEAR_COLOR0, NULL, &clear, 0, 0);
         struct pipe_draw_info info = { .mode = MESA_PRIM_TRIANGLES, .instance_count = 1 };
         struct pipe_draw_start_count_bias draw = { .start = 0, .count = nverts };
         for (uint32_t d = 0; d < ndraws; ++d)
            ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
         ctx->flush(ctx, NULL, 0);

         struct pipe_transfer *t;
         struct pipe_box box = { .width = W, .height = H, .depth = 1 };
         const uint8_t *map = ctx->texture_map(ctx, rt, 0, PIPE_MAP_READ, &box, &t);
         for (uint32_t y = 0; y < H; ++y)
            memcpy(pixels + 4 * W * y, map + t->stride * y, 4 * W);
         ctx->texture_unmap(ctx, t);
         ctx->bind_rasterizer_state(ctx, NULL);
         ctx->delete_rasterizer_state(ctx, rso);
         ctx->set_framebuffer_state(ctx, &(struct pipe_framebuffer_state){ 0 });
      }
      printf("  %s: %ux%u, %u vertices x %u draws: %s\n", name, W, H, nverts, ndraws,
             status == 1 ? "not compiled" : status ? "no memory" : "rendered");
      failed += status != 0;
      wr32(out, status);
      wr32(out, W);
      wr32(out, H);
      fwrite(pixels, 4, W * H, out);
      free(pixels);
      if (vs)
         ctx->delete_vs_state(ctx, vs);
      if (fs)
         ctx->delete_fs_state(ctx, fs);
      pipe_resource_reference(&rt, NULL);
      pipe_resource_reference(&vb, NULL);
   }
   fclose(out);
   ctx->destroy(ctx);
   screen->destroy(screen);
   printf("xd-draw: results written, %u renders failed\n", failed);
   return failed ? 1 : 0;
}
