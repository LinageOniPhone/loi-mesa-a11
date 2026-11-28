/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#include "util/format/u_format.h"
#include "xd_screen.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_screen.h"
#include "util/disk_cache.h"
#include "util/mesa-sha1.h"
#include "drm-uapi/drm.h"
#include "frontend/winsys_handle.h"
#include "util/detect_os.h"
#include "util/libsync.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include <unistd.h>
#include "xd_compiler.h"
#include "xd_context.h"
#include "xd_gl.h"
#include "xd_public.h"
#include "xd_rt.h"
#include "xd_texture.h"

static const char *
xd_get_name(struct pipe_screen *pscreen)
{
   return "Apple A11 (G10)";
}

static const char *
xd_get_vendor(struct pipe_screen *pscreen)
{
   return "x-droid";
}

static const char *
xd_get_device_vendor(struct pipe_screen *pscreen)
{
   return "Apple";
}

/*
 * Buffers, and linear 2D textures in the render-target formats (one level,
 * one layer, one sample): rows of a multiple of 4 pixels, as the kernel's
 * render job needs them.
 */

/*
 * Sampled textures are twiddled, also those that may become render targets
 * (st/mesa asks for both, the EGL pbuffer too): the render job draws into
 * twiddled RGBA8 and BGRA8 levels (kernel patch 0039); other formats it
 * cannot draw into yet. Render targets alone (renderbuffers) and imported
 * buffers are linear.
 */
static bool
xd_twiddled_texture(const struct pipe_resource *t)
{
   /* depth: cube maps, 2D arrays, and mipmapped 2D textures (the render
    * job's depth plane has one level) */
   return (t->bind & PIPE_BIND_SAMPLER_VIEW) && t->nr_samples <= 1 &&
          (xd_format_sampled(t->format) || xd_layered_depth(t->format, t->target) ||
           (t->target == PIPE_TEXTURE_2D && t->last_level > 0 &&
            xd_layered_depth(t->format, PIPE_TEXTURE_CUBE)));
}

/*
 * Render targets: the formats the kernel's render job stores, or with the
 * client's tile programs (x-droid kernel patch 0057, xd_rt.c) every colour
 * format xd_rt.c lays out
 */
static bool
xd_format_rt(const struct xd_screen *screen, enum pipe_format f)
{
   return xd_format_renderable(f) || (screen->dev.client_programs && xd_rt_format(f));
}

/* multisample render targets (patch 0057): 2 or 4 samples of a colour
 * format that is not an integer one, or a depth/stencil format. Not the
 * 32-bit float ones: the end of tile's resolve (the PBE store of the
 * resolve slot) gave no correct result for them under any K (measured
 * with fbo.msaa r32f/rg32f/rgba32f, K 0-15): GetInternalformativ
 * reports no sample counts for them */
static bool
xd_samples_ok(const struct xd_screen *screen, enum pipe_format f, unsigned samples)
{
   if (samples <= 1)
      return true;
   if (!screen->dev.client_programs || (samples != 2 && samples != 4))
      return false;
   if (xd_format_zs(f))
      return true;
   const struct xd_rt_format *rf = xd_rt_format(f);
   return rf && !util_format_is_pure_integer(f) && rf->F != 2;
}

static struct pipe_resource *
xd_resource_create(struct pipe_screen *pscreen, const struct pipe_resource *templ)
{
   struct xd_screen *screen = xd_screen(pscreen);
   struct xd_resource *res;
   uint64_t size;
   const unsigned samples = MAX2(templ->nr_samples, 1);

   /* S8 (stencil only): with patch 0057's separate stencil */
   if (templ->format == PIPE_FORMAT_S8_UINT && !screen->dev.client_programs)
      return NULL;

   if (templ->target == PIPE_BUFFER) {
      size = templ->width0;
   } else if (((templ->target == PIPE_TEXTURE_2D && templ->array_size <= 1 &&
                templ->depth0 <= 1) ||
               (templ->target == PIPE_TEXTURE_CUBE && templ->array_size == 6 &&
                templ->depth0 <= 1) ||
               /* 2D arrays and 3D textures (OpenGL ES 3.0): layers like cube
                * faces; the image state's slice count has 16 bits */
               (templ->target == PIPE_TEXTURE_2D_ARRAY && templ->depth0 <= 1 &&
                templ->array_size <= XD_MAX_LAYERS) ||
               (templ->target == PIPE_TEXTURE_3D && templ->array_size <= 1 &&
                templ->depth0 <= XD_MAX_3D_SIZE)) &&
              xd_twiddled_texture(templ) && templ->width0 <= 4096 && templ->height0 <= 4096 &&
              templ->nr_samples <= 1) {
      size = 0; /* below: twiddled */
   } else if (templ->target == PIPE_TEXTURE_2D &&
              (xd_format_rt(screen, templ->format) ||
               (xd_format_zs(templ->format) &&
                (templ->bind & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW)))) &&
              templ->last_level == 0 && templ->array_size <= 1 && templ->depth0 <= 1 &&
              xd_samples_ok(screen, templ->format, samples)) {
      /* (a multisample target holds its resolved single-sample image,
       * xd_rt.c; its depth and stencil planes every sample) */
      size = 0; /* below */
   } else {
      return NULL;
   }
   res = CALLOC_STRUCT(xd_resource);
   if (!res)
      return NULL;
   res->base = *templ;
   res->base.screen = pscreen;
   pipe_reference_init(&res->base.reference, 1);
   if (templ->target != PIPE_BUFFER && xd_twiddled_texture(templ)) {
      /* XD_TEX_LINEAR=1: one-level textures linear instead (testing the
       * linear image state) */
      if (getenv("XD_TEX_LINEAR") && templ->last_level == 0 &&
          templ->target == PIPE_TEXTURE_2D) {
         res->stride = ALIGN_POT(templ->width0 * xd_tex_format(templ->format)->bpp, 64);
         size = (uint64_t)res->stride * templ->height0;
      } else {
         res->twiddled = true;
         size = xd_tex_layout(res);
      }
   } else if (xd_format_zs(templ->format)) {
      /* the render job loads and stores depth as 32-bit floats in iOS's
       * tiled layout (x-droid kernel patch 0036), Z16 as 16-bit unorm
       * (patch 0038); with samples, every sample: the planes samples times
       * larger, the stencil plane at the next 16 KiB after the whole depth
       * plane (patch 0057) */
      res->depth16 = templ->format == PIPE_FORMAT_Z16_UNORM;
      size = samples * (res->depth16 ? XD_DEPTH16_SIZE(templ->width0, templ->height0)
                                     : XD_DEPTH_SIZE(templ->width0, templ->height0));
      if (templ->format == PIPE_FORMAT_S8_UINT) {
         /* stencil only: its plane in a buffer of its own (patch 0057's
          * separate stencil, 256-byte aligned), the depth plane only the
          * placeholder the kernel's render command wants */
         res->stencil = true;
         res->no_depth = true;
         res->sbo = xd_bo_create(&screen->dev,
                                 samples * XD_STENCIL_SIZE(templ->width0, templ->height0),
                                 XD_HEAP_GENERAL);
         if (!res->sbo) {
            FREE(res);
            return NULL;
         }
      } else if (util_format_has_stencil(util_format_description(templ->format))) {
         res->stencil = true;
         size = align64(size, 16384) + samples * XD_STENCIL_SIZE(templ->width0, templ->height0);
      }
      if (getenv("XD_DEPTH_PAD"))     /* finding faults: more room, marked */
         size *= atoi(getenv("XD_DEPTH_PAD"));
      res->depth_clear = res->depth16 ? 0xffff : 0x3f800000;
   } else if (templ->target != PIPE_BUFFER) {
      /* rows of 16-byte multiples (the PBE's pitch unit) */
      res->stride = ALIGN_POT(templ->width0 * util_format_get_blocksize(templ->format), 16);
      size = (uint64_t)res->stride * templ->height0;
   }
   /* depth (and stencil): the tile layout's pages only (XD_DEPTH_PAD, for
    * finding faults: a whole marked buffer instead) */
   /* (a layered depth texture is twiddled: an ordinary buffer of its size) */
   /* (multisample planes: whole, every page backed) */
   if (xd_format_zs(templ->format) && !res->twiddled && !getenv("XD_DEPTH_PAD") && samples == 1)
      res->bo = xd_bo_create_zs(&screen->dev, templ->width0, templ->height0,
                                res->stencil && !res->sbo, res->depth16);
   else
      res->bo = xd_bo_create(&screen->dev, size, XD_HEAP_GENERAL);
   if (!res->bo) {
      xd_bo_destroy(&screen->dev, res->sbo);
      FREE(res);
      return NULL;
   }
   if (xd_format_depth(templ->format) && !res->twiddled && getenv("XD_DEPTH_PAD"))
      memset(res->bo->map, 0xab, size);
   return &res->base;
}

/*
 * A render target from another driver (the display's scanout buffers, as
 * x-droid's pvr-cube kms renders into them): a dma-buf with its row pitch.
 */
static struct pipe_resource *
xd_resource_from_handle(struct pipe_screen *pscreen, const struct pipe_resource *templ,
                        struct winsys_handle *whandle, unsigned usage)
{
   struct xd_resource *res;

   if (whandle->type != WINSYS_HANDLE_TYPE_FD || templ->target != PIPE_TEXTURE_2D ||
       !xd_format_renderable(templ->format) || whandle->offset ||
       whandle->stride % 16 ||
       whandle->stride < templ->width0 * util_format_get_blocksize(templ->format))
      return NULL;
   res = CALLOC_STRUCT(xd_resource);
   if (!res)
      return NULL;
   res->base = *templ;
   res->base.screen = pscreen;
   pipe_reference_init(&res->base.reference, 1);
   res->stride = whandle->stride;
   res->bo = xd_bo_import(&xd_screen(pscreen)->dev, whandle->handle,
                          (uint64_t)whandle->stride * templ->height0, XD_HEAP_GENERAL);
   if (!res->bo) {
      FREE(res);
      return NULL;
   }
   return &res->base;
}

static void
xd_resource_destroy(struct pipe_screen *pscreen, struct pipe_resource *pres)
{
   struct xd_resource *res = xd_resource(pres);

   xd_bo_destroy(&xd_screen(pscreen)->dev, res->bo);
   xd_bo_destroy(&xd_screen(pscreen)->dev, res->sbo);
   FREE(res);
}

static void
xd_fence_reference(struct pipe_screen *pscreen, struct pipe_fence_handle **ptr,
                   struct pipe_fence_handle *fence)
{
   if (pipe_reference(*ptr ? &(*ptr)->reference : NULL, fence ? &fence->reference : NULL)) {
      if ((*ptr)->fd >= 0)
         close((*ptr)->fd);
      FREE(*ptr);
   }
   *ptr = fence;
}

struct pipe_fence_handle *
xd_fence_create(uint64_t point, int fd)
{
   struct pipe_fence_handle *f = CALLOC_STRUCT(pipe_fence_handle);

   if (f) {
      pipe_reference_init(&f->reference, 1);
      f->point = point;
      f->fd = fd;
   }
   return f;
}

/* EGL_ANDROID_native_fence_sync: our fence as a sync_file (-1: signalled) */
static int
xd_fence_get_fd(struct pipe_screen *pscreen, struct pipe_fence_handle *fence)
{
   if (fence->fd >= 0)
      return os_dupfd_cloexec(fence->fd);
   return xd_export_point(&xd_screen(pscreen)->dev, fence->point);
}

static bool
xd_fence_finish(struct pipe_screen *pscreen, struct pipe_context *ctx,
                struct pipe_fence_handle *fence, uint64_t timeout)
{
   if (ctx)
      xd_draw_flush(xd_context(ctx));
   if (fence->fd >= 0)
      return !sync_wait(fence->fd, timeout == OS_TIMEOUT_INFINITE ? -1
                                   : (int)MIN2(DIV_ROUND_UP(timeout, 1000000), INT32_MAX));
   return xd_wait_point(&xd_screen(pscreen)->dev, fence->point,
                        timeout == OS_TIMEOUT_INFINITE ? -1 : (int64_t)MIN2(timeout, INT64_MAX));
}

static bool
xd_is_format_supported(struct pipe_screen *pscreen, enum pipe_format format,
                       enum pipe_texture_target target, unsigned sample_count,
                       unsigned storage_sample_count, unsigned bind)
{
   struct xd_screen *screen = xd_screen(pscreen);

   /* 2 and 4 samples with the client's tile programs (patch 0057): render
    * targets and depth/stencil buffers only (ES 3.0 samples no multisample
    * texture) */
   if (sample_count > 1 || storage_sample_count > 1) {
      if (MAX2(storage_sample_count, 1) != sample_count || target != PIPE_TEXTURE_2D ||
          !xd_samples_ok(screen, format, sample_count) ||
          (bind & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_DISPLAY_TARGET |
                    PIPE_BIND_LINEAR)))
         return false;
      if (bind & PIPE_BIND_DEPTH_STENCIL)
         return xd_format_zs(format);
      return xd_rt_format(format) != NULL;
   }
   if (target == PIPE_BUFFER) {
      /* vertex formats the pulling converts; Mesa's u_vbuf translates the others */
      if ((bind & PIPE_BIND_VERTEX_BUFFER) && format != PIPE_FORMAT_NONE &&
          !xd_gl_vertex_format_supported(format))
         return false;
      return !(bind & ~(PIPE_BIND_GLOBAL | PIPE_BIND_SHADER_BUFFER | PIPE_BIND_CONSTANT_BUFFER |
                        PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER |
                        PIPE_BIND_STREAM_OUTPUT));
   }
   if (getenv("XD_DEBUG") && strstr(getenv("XD_DEBUG"), "formats"))
      fprintf(stderr, "xdroid: is_format_supported %s target %u bind %#x\n",
              util_format_name(format), target, bind);
   /* render targets: the formats the render job stores (a sampled format
    * that cannot be drawn into was taken for one, and its draws refused) */
   if ((bind & PIPE_BIND_RENDER_TARGET) && !xd_format_rt(screen, format))
      return false;
   /* a stencil-only buffer (patch 0057's separate stencil) */
   if (format == PIPE_FORMAT_S8_UINT)
      return screen->dev.client_programs && target == PIPE_TEXTURE_2D &&
             (bind & PIPE_BIND_DEPTH_STENCIL) && !(bind & ~(PIPE_BIND_DEPTH_STENCIL));
   if (target == PIPE_TEXTURE_CUBE || target == PIPE_TEXTURE_2D_ARRAY ||
       target == PIPE_TEXTURE_3D)
      return (bind & PIPE_BIND_SAMPLER_VIEW) &&
             (xd_format_sampled(format) || xd_layered_depth(format, target)) &&
             !(bind & ~(PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_RENDER_TARGET));
   if (target != PIPE_TEXTURE_2D)
      return false;
   /* sampled: twiddled (xd_twiddled_texture), render targets too */
   /* depth textures: the depth plane, sampled in place (xd_texture.h) */
   if (xd_format_depth(format) && (bind & (PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW)))
      return !(bind & ~(PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_LINEAR));
   if (bind & PIPE_BIND_SAMPLER_VIEW)
      return xd_format_sampled(format);
   if (bind & PIPE_BIND_DEPTH_STENCIL)
      return false;
   return xd_format_rt(screen, format) &&
          !(bind & ~(PIPE_BIND_RENDER_TARGET | PIPE_BIND_DISPLAY_TARGET | PIPE_BIND_LINEAR));
}

static uint64_t
xd_resource_get_address(struct pipe_screen *pscreen, struct pipe_resource *pres)
{
   return xd_resource(pres)->bo->va;
}

/* st/mesa's shader cache, keyed to this build of the driver (its code's
 * identity): with one, GL's program binaries work too (st serializes the
 * programs; NUM_PROGRAM_BINARY_FORMATS 1) */
static struct disk_cache *
xd_get_disk_shader_cache(struct pipe_screen *pscreen)
{
   return xd_screen(pscreen)->disk_cache;
}

static void
xd_disk_cache_init(struct xd_screen *screen)
{
   struct mesa_sha1 ctx;
   unsigned char sha1[20];
   char id[41];

   _mesa_sha1_init(&ctx);
   if (!disk_cache_get_function_identifier(xd_disk_cache_init, &ctx))
      return;
   _mesa_sha1_final(&ctx, sha1);
   _mesa_sha1_format(id, sha1);
   screen->disk_cache = disk_cache_create("xdroid", id, 0);
}

static void
xd_screen_destroy(struct pipe_screen *pscreen)
{
   struct xd_screen *screen = xd_screen(pscreen);

   if (screen->disk_cache)
      disk_cache_destroy(screen->disk_cache);
   xd_device_fini(&screen->dev);
   glsl_type_singleton_decref();
   FREE(screen);
}

/*
 * Compute only: what the decoded hardware and our compiler support (one
 * thread group launch per dispatch, 11-bit thread group sizes in the CDM's
 * launch words, 64-bit global addresses; no shared memory yet).
 */
static void
xd_init_caps(struct xd_screen *screen)
{
   struct pipe_caps *caps = (struct pipe_caps *)&screen->base.caps;
   struct pipe_compute_caps *cc = (struct pipe_compute_caps *)&screen->base.compute_caps;
   struct pipe_shader_caps *sc =
      (struct pipe_shader_caps *)&screen->base.shader_caps[MESA_SHADER_COMPUTE];

   caps->compute = true;
   caps->graphics = true;
   /*
    * Android: renders are handed on with fences (EGL_ANDROID_native_fence_sync,
    * the buffer queue's acquire fences) instead of finishing at each
    * eglSwapBuffers. Elsewhere nothing passes them on, and a frame's end
    * waits (xd_flush).
    */
   caps->native_fence_fd = DETECT_OS_ANDROID && screen->dev.rctx;
   /* GLES's primitives are native (xd_draw.c); st/mesa converts the rest
    * (quads, polygons) into them. No primitive restart yet. */
   caps->supported_prim_modes = BITFIELD_BIT(MESA_PRIM_POINTS) | BITFIELD_BIT(MESA_PRIM_LINES) |
                                BITFIELD_BIT(MESA_PRIM_LINE_LOOP) |
                                BITFIELD_BIT(MESA_PRIM_LINE_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLES) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_STRIP) |
                                BITFIELD_BIT(MESA_PRIM_TRIANGLE_FAN);
   /* primitive restart: split on the CPU (xd_draw.c) */
   caps->supported_prim_modes_with_restart = caps->supported_prim_modes;
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;
   caps->max_vertex_buffers = 16;
   /* instancing: a draw per instance (xd_draw.c) */
   caps->vs_instanceid = true;
   caps->vertex_element_instance_divisor = true;
   /* transform feedback: stored by the vertex shader (xd_gl.c), so no
    * limit of the hardware's; NIR's xfb offsets reach 1020 bytes */
   caps->max_stream_output_buffers = 4;
   caps->max_stream_output_separate_components = 64;
   caps->max_stream_output_interleaved_components = 128;
   caps->stream_output_pause_resume = true;
   /* captured components may sit anywhere in a varying (the store reads
    * each one's xfb info): without this the linker copies each captured
    * array element into an output of its own (gl_nir_lower_xfb_varying),
    * which took a varying slot and shifted the fragment shader's */
   caps->packed_stream_output = true;
   /* occlusion queries, counted by the hardware into a buffer the kernel
    * takes from patch 0056 on (xd_draw.c) */
   caps->occlusion_query = screen->dev.occlusion;
   caps->max_vertex_element_src_offset = 2047;
   caps->packed_uniforms = true;
   /* gl_FrontFacing as load_front_face (sr62), gl_PointCoord as
    * load_point_coord (the sprite's varying table entry) */
   caps->fs_face_is_integer_sysval = true;
   /* gl_FragCoord: the pixel from sr80/81 + 0.5, row 0 at the top (st/mesa
    * flips y for GL's lower-left origin) */
   caps->fs_position_is_sysval = true;
   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_pixel_center_half_integer = true;
   caps->fs_point_is_sysval = true;
   /* EGL_EXT_image_dma_buf_import: render into other drivers' buffers (resource_from_handle) */
   caps->dmabuf = DRM_PRIME_CAP_IMPORT; /* load_uniform in 32-bit slots: push constants (xd_gl.c) */
   /* OpenGL ES 2.0 (st/mesa): its required extensions, GLSL ES 1.00 */
   caps->npot_textures = true;
   /* half floats filter, 32-bit floats do not (AGXMetalA11's
    * isFloat32FilteringSupported is 0) */
   caps->texture_half_float_linear = true;
   caps->texture_float_linear = false;
   caps->generate_mipmap = true; /* on the CPU (xd_texture.c) */
   caps->blend_equation_separate = true;
   /* GLSL ES 3.00: with the rest of compute_version_es2's list, Mesa
    * offers OpenGL ES 3.0 without MESA_GLES_VERSION_OVERRIDE (desktop GL's
    * compatibility profile stays at 1.20) */
   caps->glsl_feature_level = 130;
   caps->glsl_feature_level_compatibility = 120;
   caps->essl_feature_level = 300;
   caps->max_texture_2d_size = 4096;
   /* the sample's constant offset: 4 bits per coordinate (xd_isel.c) */
   caps->min_texel_offset = -8;
   caps->max_texel_offset = 7;
   /* depth comparisons in the sample (GL_TEXTURE_COMPARE_MODE) */
   caps->texture_shadow_map = true;
   /* EXT_clip_control: zero-to-one depth is the hardware's own clip volume
    * (xd_gl.c clip_minus_one is left out); st/mesa flips for the origin */
   caps->clip_halfz = true;
   /* EXT_multisampled_render_to_texture: surfaces with more samples than
    * their texture (xd_draw.c: the pass's samples, resolved at the end) */
   caps->surface_sample_count = true;
   /* textureLod and textureGrad in fragment shaders (xd_isel.c: the
    * sample's explicit level and gradients); ES 3.0 needs them */
   caps->fragment_shader_texture_lod = true;
   caps->max_texture_cube_levels = 13;
   /* OpenGL ES 3.0's minimums (the image state's fields allow more) */
   caps->max_texture_3d_levels = util_logbase2(XD_MAX_3D_SIZE) + 1;
   caps->max_texture_array_layers = XD_MAX_LAYERS;
   /* the client's tile programs (patch 0057, xd_rt.c): 8 colour buffers of
    * mixed formats and sizes, each with its blend state */
   caps->max_render_targets = screen->dev.client_programs ? XD_MAX_RTS : 1;
   /* framebuffer reads: the tile read nir_lower_blend uses (every colour
    * buffer with the client's programs, colour 0 otherwise), in order with
    * the pixel waits: coherent. st/mesa lowers KHR_blend_equation_advanced
    * onto them. */
   caps->fbfetch = getenv("XD_NOFBFETCH") ? 0 : caps->max_render_targets;
   caps->fbfetch_coherent = true;
   caps->indep_blend_enable = screen->dev.client_programs;
   caps->indep_blend_func = screen->dev.client_programs;
   caps->mixed_colorbuffer_formats = screen->dev.client_programs;
   caps->mixed_framebuffer_sizes = screen->dev.client_programs;
   caps->max_viewports = 1;
   /* the rasterizer's vertex positions in 1/16 pixels (Rogue's, as Mesa's
    * PowerVR driver reports subPixelPrecisionBits; GLES 2 needs 4) */
   caps->rasterizer_subpixel_bits = 4;
   caps->max_vertex_attrib_stride = 2048;
   /* core Mesa's buffer for current vertex attributes (glVertexAttrib*,
    * vbo_exec): 0 mapped an empty buffer (dEQP's state reset asserted) */
   caps->gl_begin_end_buffer_size = 512 * 1024;
   /* 16 vec4: vertex slots up to 4 + 64 + a point size, fragment slots up
    * to w, z, 64 and the sprite's 2, inside the varying instructions' 7-bit
    * slots and the varying table's 7-bit fields */
   caps->max_varyings = XD_MAX_VARYINGS;
   caps->accelerated = 1;
   caps->uma = true;
   caps->max_line_width = 16;   /* ISPA's 8-bit 4.4 width (xd_draw.c) */
   caps->max_line_width_aa = 1;
   caps->min_point_size = 1;                 /* the shader clamps to these (xd_gl.c) */
   caps->max_point_size = XD_POINT_SIZE_MAX;
   caps->max_point_size_aa = 1;
   caps->max_texture_anisotropy = 1;
   caps->max_texture_lod_bias = 16;
   caps->max_texture_anisotropy = 16;   /* the sampler word's bits 20-22 (xd_texture.c) */   /* the sampler's lod fields reach 14 (ES 3.0: 2) */
   /* a uniform buffer is read where it is, at most this much of it
    * (OpenGL ES 3.0: at least 16 KB); its offset 16-byte aligned */
   caps->max_constant_buffer_size = 65536;
   caps->constant_buffer_offset_alignment = 16;
   caps->min_map_buffer_alignment = 64;
   caps->max_texel_buffer_elements = 0;

   cc->address_bits = 64;
   cc->grid_dimension = 3;
   cc->max_grid_size[0] = cc->max_grid_size[1] = cc->max_grid_size[2] = 65535;
   cc->max_block_size[0] = cc->max_block_size[1] = 512;
   cc->max_block_size[2] = 64;
   cc->max_threads_per_block = 512;
   cc->max_local_size = 0;
   cc->max_clock_frequency = 1000;
   cc->max_compute_units = 3;
   cc->subgroup_sizes = 32;
   cc->max_subgroups = 512 / 32;
   cc->max_mem_alloc_size = 256 << 20;
   cc->max_global_size = 1ull << 30;

   sc->max_const_buffer0_size = 128;
   sc->max_const_buffers = 1;
   sc->max_shader_buffers = 0;
   sc->max_inputs = 0;
   sc->max_temps = 128;
   sc->integers = true;
   sc->fp16 = true;
   sc->supported_irs = 1 << PIPE_SHADER_IR_NIR;

   /* vertex and fragment shaders for OpenGL ES 2.0 */
   for (unsigned st = 0; st < 2; ++st) {
      struct pipe_shader_caps *g = (struct pipe_shader_caps *)
         &screen->base.shader_caps[st ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX];

      g->max_instructions = g->max_alu_instructions = 16384;
      g->max_tex_instructions = g->max_tex_indirections = 16384;
      g->max_control_flow_depth = 32;
      g->max_inputs = st ? XD_MAX_VARYINGS : 16;
      g->max_outputs = st ? (screen->dev.client_programs ? XD_MAX_RTS : 1) : 1 + XD_MAX_VARYINGS;
      /* 8 KiB: st/mesa reserves 9 vec4 of the vertex shader's for clip
       * planes and the point size, which 4 KiB left below ES 3.0's 256;
       * uniforms past the push bytes come from memory (xd_gl.c) */
      g->max_const_buffer0_size = 8192;
      g->max_const_buffers = XD_MAX_UBOS;   /* the uniforms and 12 uniform buffers */
      g->indirect_const_addr = true;        /* indexed uniforms come from memory (xd_gl.c) */
      g->max_temps = 128;
      g->cont_supported = true;
      g->integers = true;
      g->fp16 = true;
      g->max_texture_samplers = g->max_sampler_views = XD_MAX_TEXTURES;   /* vertex too */
      g->supported_irs = 1 << PIPE_SHADER_IR_NIR;
   }
}

struct pipe_screen *
xd_screen_create(int fd)
{
   struct xd_screen *screen = CALLOC_STRUCT(xd_screen);

   if (!screen)
      return NULL;
   if (!xd_device_init(&screen->dev, fd)) {
      FREE(screen);
      return NULL;
   }
   glsl_type_singleton_init_or_ref();

   struct pipe_screen *ps = &screen->base;
   ps->destroy = xd_screen_destroy;
   ps->get_disk_shader_cache = xd_get_disk_shader_cache;
   ps->get_name = xd_get_name;
   ps->get_vendor = xd_get_vendor;
   ps->get_device_vendor = xd_get_device_vendor;
   ps->context_create = xd_context_create;
   ps->resource_create = xd_resource_create;
   ps->resource_destroy = xd_resource_destroy;
   ps->fence_reference = xd_fence_reference;
   ps->fence_finish = xd_fence_finish;
   ps->fence_get_fd = xd_fence_get_fd;
   ps->is_format_supported = xd_is_format_supported;
   ps->resource_get_address = xd_resource_get_address;
   ps->resource_from_handle = xd_resource_from_handle;
   ps->nir_options[MESA_SHADER_COMPUTE] = &xd_nir_options; /* kernels too */
   ps->nir_options[MESA_SHADER_VERTEX] = &xd_nir_options;
   ps->nir_options[MESA_SHADER_FRAGMENT] = &xd_nir_options;
   xd_disk_cache_init(screen);
   xd_init_caps(screen);
   return ps;
}
