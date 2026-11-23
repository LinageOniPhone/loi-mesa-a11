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
 * CASES (x-droid's scripts/host/gpu-draw-check.py): "XDDW" u32 2, u32 count,
 * per render: name[32], u32 width, height, cull_face (PIPE_FACE_x, fronts
 * counter-clockwise), u32 draws (each draws the same vertices), f32 clear
 * rgba[4], u32 vertices, then three blobs (u32 len, bytes, padded to 4):
 * vertex SPIR-V, fragment SPIR-V, vertex buffer; then u32 texture width,
 * height (0: none) and a blob of its RGBA8 texels (linear rows): the
 * fragment shader's texture 0, sampled nearest with clamping. RESULTS: per render u32
 * status (0 or an error), u32 width, height, the pixels (BGRA8, rows of
 * width pixels).
 *
 *    xd-draw show VCUBE.spv FCOL.spv SECONDS [/dev/dri/card1]
 *
 * The lab's cube (scripts/host/gpu-lab.py cube_mvp / cube_tris: rotation
 * about y and 0.7 x that about x, back faces culled) spinning on the whole
 * screen, rendered by the gallium driver straight into the display's
 * scanout buffers (two XRGB8888 dumb buffers of the display's KMS driver,
 * exported as dma-bufs and imported with resource_from_handle), one
 * page flip per frame, as x-droid's pvr-cube kms does with the kernel's
 * render library. Prints frames per second.
 *
 *    xd-draw show-tex VTEXCUBE.spv FTEX.spv SECONDS [/dev/dri/card1]
 *
 * The same cube textured: a 128x128 RGBA8 texture made here (four coloured
 * quadrants, a 16-pixel checker, a white border, a dark diagonal), sampled
 * nearest, on every face.
 */

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <errno.h>
#include <math.h>
#include <sys/ioctl.h>
#include <time.h>

#include "compiler/glsl_types.h"
#include "drm-uapi/drm.h"
#include "drm-uapi/drm_fourcc.h"
#include "drm-uapi/drm_mode.h"
#include "frontend/winsys_handle.h"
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

/* ---- show: the cube on the screen ---- */

static int
kms(int fd, unsigned long req, void *arg)
{
   int r;

   do {
      r = ioctl(fd, req, arg);
   } while (r == -1 && (errno == EINTR || errno == EAGAIN));
   return r == -1 ? -errno : 0;
}

static double
now_s(void)
{
   struct timespec ts;

   clock_gettime(CLOCK_MONOTONIC, &ts);
   return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void
mat_mul(double r[4][4], double a[4][4], double b[4][4])
{
   double t[4][4];

   for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
         t[i][j] = 0;
         for (int k = 0; k < 4; ++k)
            t[i][j] += a[i][k] * b[k][j];
      }
   memcpy(r, t, sizeof(t));
}

/*
 * the lab's cube_data(t): the MVP (column-major), then 36 vertices x y z r g b
 * a, or with uv x y z u v (the face's corners: u right, v down)
 */
static void
cube_data(double t, unsigned W, unsigned H, bool uv, float *out)
{
   static const int faces[6][5] = {   /* normal axis, sign, colour */
      { 0, 1, 1, 0, 0 }, { 0, -1, 0, 1, 1 }, { 1, 1, 0, 1, 0 },
      { 1, -1, 1, 0, 1 }, { 2, 1, 0, 0, 1 }, { 2, -1, 1, 1, 0 },
   };
   static const int quad[4][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
   static const int order[6] = { 0, 1, 2, 0, 2, 3 };
   const double nearz = 1, farz = 10, sx = 0.8 * sqrt(4.5 * 4.5 - 3) / sqrt(3);
   double proj[4][4] = { { sx, 0, 0, 0 }, { 0, sx * W / H, 0, 0 },
                         { 0, 0, farz / (nearz - farz), nearz * farz / (nearz - farz) },
                         { 0, 0, -1, 0 } };
   double view[4][4] = { { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, -4.5 }, { 0, 0, 0, 1 } };
   double cy = cos(t), sy = sin(t), cx = cos(0.7 * t), sxr = sin(0.7 * t);
   double ry[4][4] = { { cy, 0, sy, 0 }, { 0, 1, 0, 0 }, { -sy, 0, cy, 0 }, { 0, 0, 0, 1 } };
   double rx[4][4] = { { 1, 0, 0, 0 }, { 0, cx, -sxr, 0 }, { 0, sxr, cx, 0 }, { 0, 0, 0, 1 } };
   double m[4][4];
   unsigned n = 0;

   mat_mul(m, ry, rx);
   mat_mul(m, view, m);
   mat_mul(m, proj, m);
   for (int c = 0; c < 4; ++c)
      for (int r = 0; r < 4; ++r)
         out[n++] = (float)m[r][c];
   for (int f = 0; f < 6; ++f) {
      int ax = faces[f][0], sg = faces[f][1], u = (ax + 1) % 3, v = (ax + 2) % 3;

      for (int i = 0; i < 6; ++i) {
         float q[3];

         q[ax] = sg;
         q[u] = quad[order[i]][0] * sg;
         q[v] = quad[order[i]][1];
         out[n++] = q[0]; out[n++] = q[1]; out[n++] = q[2];
         if (uv) {
            out[n++] = (quad[order[i]][0] + 1) * 0.5f;
            out[n++] = (1 - quad[order[i]][1]) * 0.5f;
         } else {
            out[n++] = faces[f][2]; out[n++] = faces[f][3]; out[n++] = faces[f][4];
            out[n++] = 1.0f;
         }
      }
   }
}

static void *
load_spirv(struct pipe_screen *screen, struct pipe_context *ctx, const char *path,
           mesa_shader_stage stage)
{
   int f = open(path, O_RDONLY);
   struct stat st;

   if (f < 0 || fstat(f, &st)) {
      perror(path);
      exit(1);
   }
   const uint8_t *code = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, f, 0);
   struct pipe_shader_state ss = { .type = PIPE_SHADER_IR_NIR };
   ss.ir.nir = spirv(screen, code, st.st_size, stage);
   if (!ss.ir.nir)
      return NULL;
   return stage == MESA_SHADER_VERTEX ? ctx->create_vs_state(ctx, &ss)
                                      : ctx->create_fs_state(ctx, &ss);
}

/* the show-tex texture: 128 x 128 RGBA8, linear rows */
#define TEX_SIZE 128
static void
make_texture(uint8_t *t)
{
   static const uint8_t quadrant[4][3] = {
      { 230, 40, 40 }, { 40, 190, 60 }, { 40, 90, 230 }, { 240, 200, 30 },
   };

   for (int y = 0; y < TEX_SIZE; ++y)
      for (int x = 0; x < TEX_SIZE; ++x) {
         uint8_t *p = t + 4 * (y * TEX_SIZE + x);
         const uint8_t *c = quadrant[(y >= TEX_SIZE / 2) * 2 + (x >= TEX_SIZE / 2)];
         int dark = ((x / 16) + (y / 16)) & 1;

         for (int i = 0; i < 3; ++i)
            p[i] = dark ? c[i] * 3 / 4 : c[i];
         if (x < 4 || y < 4 || x >= TEX_SIZE - 4 || y >= TEX_SIZE - 4)
            p[0] = p[1] = p[2] = 255;
         if (abs(x - y) < 3)
            p[0] = p[1] = p[2] = 20;
         p[3] = 255;
      }
}

static int
show(int argc, char **argv)
{
   bool textured = !strcmp(argv[1], "show-tex");

   if (argc < 5) {
      fprintf(stderr, "usage: xd-draw show|show-tex VERTEX.spv FRAGMENT.spv SECONDS [card]\n");
      return 1;
   }
   double seconds = atof(argv[4]);
   int card = open(argc > 5 ? argv[5] : "/dev/dri/card1", O_RDWR | O_CLOEXEC);
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   if (card < 0 || fd < 0) {
      perror("open");
      return 1;
   }

   /* KMS: the first CRTC, the first connected connector and its first mode */
   uint32_t crtcs[4], conns[4];
   struct drm_mode_modeinfo modes[8];
   struct drm_mode_card_res res = {0};
   struct drm_mode_get_connector conn = {0};
   if (kms(card, DRM_IOCTL_MODE_GETRESOURCES, &res) || !res.count_crtcs ||
       !res.count_connectors || res.count_crtcs > 4 || res.count_connectors > 4) {
      fprintf(stderr, "xd-draw: no KMS display\n");
      return 1;
   }
   res.count_fbs = res.count_encoders = 0;
   res.crtc_id_ptr = (uintptr_t)crtcs;
   res.connector_id_ptr = (uintptr_t)conns;
   kms(card, DRM_IOCTL_MODE_GETRESOURCES, &res);
   conn.connector_id = conns[0];
   kms(card, DRM_IOCTL_MODE_GETCONNECTOR, &conn);
   if (!conn.count_modes) {
      fprintf(stderr, "xd-draw: no mode\n");
      return 1;
   }
   conn.count_modes = MIN2(conn.count_modes, 8);
   conn.count_props = conn.count_encoders = 0;
   conn.modes_ptr = (uintptr_t)modes;
   kms(card, DRM_IOCTL_MODE_GETCONNECTOR, &conn);
   unsigned W = modes[0].hdisplay, H = modes[0].vdisplay;

   struct pipe_screen *screen = xd_screen_create(fd);
   if (!screen) {
      fprintf(stderr, "xd-draw: no A11 screen\n");
      return 1;
   }
   struct pipe_context *ctx = screen->context_create(screen, NULL, 0);

   /* two scanout buffers, shared with the GPU */
   struct pipe_resource *rt[2];
   uint32_t fb[2];
   for (int i = 0; i < 2; ++i) {
      struct drm_mode_create_dumb c = { .height = H, .width = W, .bpp = 32 };
      struct drm_mode_fb_cmd2 f = { .width = W, .height = H, .pixel_format = DRM_FORMAT_XRGB8888 };
      struct drm_prime_handle ex = { .flags = DRM_CLOEXEC | DRM_RDWR };
      if (kms(card, DRM_IOCTL_MODE_CREATE_DUMB, &c)) {
         fprintf(stderr, "xd-draw: CREATE_DUMB failed\n");
         return 1;
      }
      f.handles[0] = c.handle;
      f.pitches[0] = c.pitch;
      ex.handle = c.handle;
      if (kms(card, DRM_IOCTL_MODE_ADDFB2, &f) || kms(card, DRM_IOCTL_PRIME_HANDLE_TO_FD, &ex)) {
         fprintf(stderr, "xd-draw: ADDFB2 / PRIME export failed\n");
         return 1;
      }
      fb[i] = f.fb_id;
      struct pipe_resource tmpl = {
         .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_B8G8R8X8_UNORM,
         .width0 = W, .height0 = H, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SCANOUT,
      };
      struct winsys_handle wh = { .type = WINSYS_HANDLE_TYPE_FD, .handle = ex.fd,
                                  .stride = c.pitch };
      rt[i] = screen->resource_from_handle(screen, &tmpl, &wh, 0);
      close(ex.fd);
      if (!rt[i]) {
         fprintf(stderr, "xd-draw: the GPU cannot import scanout buffer %d (pitch %u)\n", i,
                 c.pitch);
         return 1;
      }
   }

   void *vs = load_spirv(screen, ctx, argv[2], MESA_SHADER_VERTEX);
   void *fs = load_spirv(screen, ctx, argv[3], MESA_SHADER_FRAGMENT);
   if (!vs || !fs) {
      fprintf(stderr, "xd-draw: shaders not compiled\n");
      return 1;
   }
   ctx->bind_vs_state(ctx, vs);
   ctx->bind_fs_state(ctx, fs);
   struct pipe_rasterizer_state rs = { .cull_face = PIPE_FACE_BACK, .front_ccw = 1 };
   void *rso = ctx->create_rasterizer_state(ctx, &rs);
   ctx->bind_rasterizer_state(ctx, rso);
   struct pipe_resource *tex = NULL;
   struct pipe_sampler_view *view = NULL;
   void *sampler = NULL;
   if (textured) {
      static uint8_t texels[TEX_SIZE * TEX_SIZE * 4];
      struct pipe_resource tt = {
         .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .width0 = TEX_SIZE, .height0 = TEX_SIZE, .depth0 = 1, .array_size = 1,
         .bind = PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_box box = { .width = TEX_SIZE, .height = TEX_SIZE, .depth = 1 };
      struct pipe_sampler_view vt = {
         .format = tt.format, .target = PIPE_TEXTURE_2D,
         .swizzle_r = PIPE_SWIZZLE_X, .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z, .swizzle_a = PIPE_SWIZZLE_W,
      };
      struct pipe_sampler_state ss = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST, .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      };

      make_texture(texels);
      tex = screen->resource_create(screen, &tt);
      ctx->texture_subdata(ctx, tex, 0, PIPE_MAP_WRITE, &box, texels, 4 * TEX_SIZE, 0);
      view = ctx->create_sampler_view(ctx, tex, &vt);
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
      sampler = ctx->create_sampler_state(ctx, &ss);
      ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1, &sampler);
   }
   struct pipe_resource *vb = pipe_buffer_create(screen, PIPE_BIND_VERTEX_BUFFER,
                                                 PIPE_USAGE_DEFAULT, (16 + 36 * 7) * 4);
   uint64_t addr = screen->resource_get_address(screen, vb);
   struct pipe_constant_buffer cb = { .user_buffer = &addr, .buffer_size = 8 };
   ctx->set_constant_buffer(ctx, MESA_SHADER_VERTEX, 0, &cb);
   /* a deep blue background, unlike the kernel's own (white) cube */
   union pipe_color_union clear = { .f = { 0.05f, 0.25f, 0.45f, 1.0f } };
   struct pipe_draw_info info = { .mode = MESA_PRIM_TRIANGLES, .instance_count = 1 };
   struct pipe_draw_start_count_bias draw = { .start = 0, .count = 36 };
   float data[16 + 36 * 7];

   printf("xd-draw %s: %ux%u, two XRGB8888 scanout buffers rendered by the gallium driver\n",
          argv[1], W, H);
   double t0 = now_s(), render = 0;
   unsigned frames = 0;
   for (unsigned i = 0;; ++i) {
      unsigned back = i & 1;
      struct pipe_framebuffer_state fbs = { .width = W, .height = H, .nr_cbufs = 1 };

      fbs.cbufs[0].format = PIPE_FORMAT_B8G8R8X8_UNORM;
      fbs.cbufs[0].texture = rt[back];
      cube_data(i * M_PI / 180.0, W, H, textured, data);
      pipe_buffer_write(ctx, vb, 0, sizeof(data), data);
      double r0 = now_s();
      ctx->set_framebuffer_state(ctx, &fbs);
      ctx->clear(ctx, PIPE_CLEAR_COLOR0, NULL, &clear, 0, 0);
      ctx->draw_vbo(ctx, &info, 0, NULL, &draw, 1);
      ctx->flush(ctx, NULL, 0);
      render += now_s() - r0;
      if (i == 0) {
         struct drm_mode_crtc c = {
            .set_connectors_ptr = (uintptr_t)&conns[0], .count_connectors = 1,
            .crtc_id = crtcs[0], .fb_id = fb[back], .mode_valid = 1, .mode = modes[0],
         };
         if (kms(card, DRM_IOCTL_MODE_SETCRTC, &c)) {
            fprintf(stderr, "xd-draw: SETCRTC failed (is another program the display's master?)\n");
            return 1;
         }
         t0 = now_s();
         render = 0;
         continue;
      }
      struct drm_mode_crtc_page_flip pf = {
         .crtc_id = crtcs[0], .fb_id = fb[back], .flags = DRM_MODE_PAGE_FLIP_EVENT,
         .user_data = i,
      };
      if (kms(card, DRM_IOCTL_MODE_PAGE_FLIP, &pf)) {
         fprintf(stderr, "xd-draw: PAGE_FLIP failed\n");
         return 1;
      }
      struct drm_event_vblank ev;
      while (read(card, &ev, sizeof(ev)) > 0 && ev.base.type != DRM_EVENT_FLIP_COMPLETE)
         ;
      frames++;
      if (now_s() - t0 >= seconds)
         break;
   }
   double secs = now_s() - t0;
   printf("xd-draw %s: %u frames in %.1f s: %.1f frames/s, %.2f ms per frame in the driver\n",
          argv[1], frames, secs, frames / secs, 1000 * render / (frames + 1));
   if (textured) {
      ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
      ctx->sampler_view_release(ctx, view);
      ctx->delete_sampler_state(ctx, sampler);
      pipe_resource_reference(&tex, NULL);
   }
   ctx->bind_rasterizer_state(ctx, NULL);
   ctx->delete_rasterizer_state(ctx, rso);
   ctx->set_framebuffer_state(ctx, &(struct pipe_framebuffer_state){ 0 });
   pipe_resource_reference(&rt[0], NULL);
   pipe_resource_reference(&rt[1], NULL);
   pipe_resource_reference(&vb, NULL);
   ctx->delete_vs_state(ctx, vs);
   ctx->delete_fs_state(ctx, fs);
   ctx->destroy(ctx);
   screen->destroy(screen);
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc > 1 && (!strcmp(argv[1], "show") || !strcmp(argv[1], "show-tex")))
      return show(argc, argv);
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
   if (rd32(&p) != 2) {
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
      uint32_t tw = rd32(&p), th = rd32(&p), tlen;
      const uint8_t *texels = blob(&p, &tlen);
      struct pipe_resource *tex = NULL;
      struct pipe_sampler_view *view = NULL;
      void *sampler = NULL;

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
         if (tw) {
            struct pipe_resource tt = {
               .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
               .width0 = tw, .height0 = th, .depth0 = 1, .array_size = 1,
               .bind = PIPE_BIND_SAMPLER_VIEW,
            };
            struct pipe_box box = { .width = tw, .height = th, .depth = 1 };
            tex = screen->resource_create(screen, &tt);
            ctx->texture_subdata(ctx, tex, 0, PIPE_MAP_WRITE, &box, texels, 4 * tw, 0);
            struct pipe_sampler_view vt = {
               .format = tt.format, .target = PIPE_TEXTURE_2D,
               .swizzle_r = PIPE_SWIZZLE_X, .swizzle_g = PIPE_SWIZZLE_Y,
               .swizzle_b = PIPE_SWIZZLE_Z, .swizzle_a = PIPE_SWIZZLE_W,
            };
            view = ctx->create_sampler_view(ctx, tex, &vt);
            ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
            struct pipe_sampler_state ss = {
               .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE, .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
               .min_img_filter = PIPE_TEX_FILTER_NEAREST, .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
            };
            sampler = ctx->create_sampler_state(ctx, &ss);
            ctx->bind_sampler_states(ctx, MESA_SHADER_FRAGMENT, 0, 1, &sampler);
         }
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
         if (tw) {
            ctx->set_sampler_views(ctx, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
            ctx->sampler_view_release(ctx, view);
            ctx->delete_sampler_state(ctx, sampler);
            pipe_resource_reference(&tex, NULL);
         }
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
