/*
 * Copyright © 2026
 * SPDX-License-Identifier: MIT
 *
 * G9P backend results in Mesa's disk cache. The backend's output depends on its NIR input, the
 * pipeline state g9p_capture_args carries (g9p_replay reproduces it byte for byte from just
 * those), the pipeline's buffer robustness and the G9P_* variables the compiler reads, so those
 * are the key. The cache
 * directory is per device UUID and driver build (pvr_physical_device_setup_pipeline_cache()).
 *
 * Big WebGPU kernels take seconds in the backend (comet-night-7: ~35 s of compiles at start);
 * Chromium recreates every pipeline after a device loss and again on each page load.
 *
 * Without Mesa's disk cache (MESA_SHADER_CACHE_DISABLE=true) every shader is compiled.
 */

#ifndef PVR_G9P_CACHE_H
#define PVR_G9P_CACHE_H

/* header-only: included by the per-arch G9P files */
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/nir/nir_serialize.h"
#include "g9p_compile.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "util/macros.h"
#include "util/ralloc.h"

extern char **environ;

#define G9P_CACHE_MAGIC 0x32435047u /* "GPC2" */
/* the size word of a refusal's entry: the backend refused this shader */
#define G9P_CACHE_REFUSED 0u

/* variables that only log, select diagnostics or set draw/submit state, not the code */
static inline bool
g9p_cache_env_ignored(const char *e)
{
   static const char *const ignored[] = {
      "G9P_PIPELOG=", "G9P_WAITLOG=", "G9P_CAPTURE=", "G9P_CAPTURE_REGS=", "G9P_DRAWLOG=",
      "G9P_SYNC=", "G9P_TIME=", "G9P_PROBE=", "G9P_VS_MAXINST=", "G9P_VS_REGLOG=",
   };

   for (unsigned i = 0; i < ARRAY_SIZE(ignored); i++)
      if (!strncmp(e, ignored[i], strlen(ignored[i])))
         return true;
   return false;
}

static inline int
g9p_cache_strcmp(const void *a, const void *b)
{
   return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static inline bool
g9p_cache_key(struct disk_cache *cache, const nir_shader *nir,
              const struct g9p_capture_args *args, bool robust, cache_key key)
{
   const char *env[64];
   unsigned num_env = 0;
   struct blob blob;
   bool ok;

   if (!cache)
      return false;
   for (char **e = environ; e && *e && num_env < ARRAY_SIZE(env); e++)
      if (!strncmp(*e, "G9P_", 4) && !g9p_cache_env_ignored(*e))
         env[num_env++] = *e;
   qsort(env, num_env, sizeof(env[0]), g9p_cache_strcmp);

   blob_init(&blob);
   blob_write_uint32(&blob, G9P_CACHE_MAGIC);
   blob_write_uint32(&blob, sizeof(struct g9p_shader));
   blob_write_uint32(&blob, num_env);
   for (unsigned i = 0; i < num_env; i++)
      blob_write_string(&blob, env[i]);
   /*
    * Whether the backend bounded the shader's buffer accesses (g9p_buffers_robust()): a shader
    * compiled without the bounds for one pipeline must never be served to a robust one
    */
   blob_write_uint32(&blob, robust);
   blob_write_uint32(&blob, args ? 1 : 0);
   if (args)
      blob_write_bytes(&blob, args, sizeof(*args));
   /*
    * Names stripped and the SPIR-V's hash (info.source_blake3) left out: Chromium's SPIR-V for
    * the same kernel differs from session to session while the NIR does not, and the backend
    * reads neither
    */
   nir_shader *n = (nir_shader *)nir;
   blake3_hash source;

   memcpy(source, n->info.source_blake3, sizeof(source));
   memset(n->info.source_blake3, 0, sizeof(source));
   nir_serialize(&blob, n, true);
   memcpy(n->info.source_blake3, source, sizeof(source));
   ok = !blob.out_of_memory;
   if (ok)
      disk_cache_compute_key(cache, blob.data, blob.size, key);

   blob_finish(&blob);
   return ok;
}

/* 1: a cached result, its code allocated on @mem_ctx like the backend's; -1: a cached refusal;
 * 0: nothing cached */
static inline int
g9p_cache_get(struct disk_cache *cache, const cache_key key, struct g9p_shader *out,
              void *mem_ctx)
{
   size_t size = 0;
   uint8_t *data = disk_cache_get(cache, key, &size);
   struct blob_reader r;
   int ret = 0;

   if (!data)
      return 0;
   blob_reader_init(&r, data, size);
   if (blob_read_uint32(&r) == G9P_CACHE_MAGIC) {
      const uint32_t shader_size = blob_read_uint32(&r);

      if (shader_size == G9P_CACHE_REFUSED && !r.overrun && r.current == r.end) {
         ret = -1;
      } else if (shader_size == sizeof(struct g9p_shader)) {
         struct g9p_shader shader;

         blob_copy_bytes(&r, &shader, sizeof(shader));
         const void *code = blob_read_bytes(&r, shader.code_size);
         if (!r.overrun && r.current == r.end) {
            shader.code = shader.code_size ? ralloc_memdup(mem_ctx, code, shader.code_size) : NULL;
            if (shader.code || !shader.code_size) {
               *out = shader;
               ret = 1;
            }
         }
      }
   }
   free(data);
   return ret;
}

static inline void
g9p_cache_put(struct disk_cache *cache, const cache_key key, const struct g9p_shader *shader)
{
   struct g9p_shader copy = *shader;
   struct blob blob;

   copy.code = NULL;
   blob_init(&blob);
   blob_write_uint32(&blob, G9P_CACHE_MAGIC);
   blob_write_uint32(&blob, sizeof(copy));
   blob_write_bytes(&blob, &copy, sizeof(copy));
   blob_write_bytes(&blob, shader->code, shader->code_size);
   if (!blob.out_of_memory)
      disk_cache_put(cache, key, blob.data, blob.size, NULL);
   blob_finish(&blob);
}

/* the backend refused the shader: it takes long to (comet: 9 s), and would on every load */
static inline void
g9p_cache_put_refusal(struct disk_cache *cache, const cache_key key)
{
   const uint32_t entry[2] = { G9P_CACHE_MAGIC, G9P_CACHE_REFUSED };

   disk_cache_put(cache, key, entry, sizeof(entry), NULL);
}

#endif
