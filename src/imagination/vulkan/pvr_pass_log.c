/*
 * Copyright © 2026 Orchard contributors
 * SPDX-License-Identifier: MIT
 */

#include "pvr_pass_log.h"

#include <errno.h>
#include <inttypes.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "util/mesa-blake3.h"
#include "util/set.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_call_once.h"
#include "vk_shader_module.h"
#include "vk_enum_to_str.h"
#include "vk_util.h"

static int log_fd = -2; /* -2: not opened yet, -1: stderr */
static util_once_flag log_once = UTIL_ONCE_FLAG_INIT;
static uint32_t log_serial;
static __thread uint32_t current_serial;
static struct set *seen_images;
static util_once_flag seen_images_once = UTIL_ONCE_FLAG_INIT;
static simple_mtx_t seen_images_mtx = SIMPLE_MTX_INITIALIZER;

static void
seen_images_init(void)
{
   seen_images = _mesa_pointer_set_create(NULL);
}

bool
pvr_pass_log_image_first(const void *img)
{
   if (!img)
      return false;
   util_call_once(&seen_images_once, seen_images_init);
   if (!seen_images)
      return false;
   simple_mtx_lock(&seen_images_mtx);
   bool found = false;
   _mesa_set_search_or_add(seen_images, img, &found);
   simple_mtx_unlock(&seen_images_mtx);
   return !found;
}

static void
log_open(void)
{
   const char *path = getenv("PVR_PASS_LOG");
   log_fd = -1;
   if (!path || !*path)
      return;
   char name[4096];
   snprintf(name, sizeof(name), "%s.%ld", path, (long)getpid());
   const int fd = open(name, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
   if (fd < 0) {
      fprintf(stderr, "pvr pass_log: cannot open %s (errno %d), logging to stderr\n", name, errno);
      return;
   }
   log_fd = fd;
}

void
pvr_pass_log_printf(const char *fmt, ...)
{
   char line[1024];
   va_list ap;

   util_call_once(&log_once, log_open);
   va_start(ap, fmt);
   int n = vsnprintf(line, sizeof(line) - 1, fmt, ap);
   va_end(ap);
   if (n < 0)
      return;
   if (n > (int)sizeof(line) - 2)
      n = sizeof(line) - 2; /* truncated: still one line */
   line[n++] = '\n';

   const int fd = log_fd >= 0 ? log_fd : STDERR_FILENO;
   const char *p = line;
   while (n > 0) {
      const ssize_t w = write(fd, p, n);
      if (w < 0 && errno == EINTR)
         continue;
      if (w <= 0)
         return;
      p += w;
      n -= w;
   }
}

uint64_t
pvr_pass_log_now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

uint32_t
pvr_pass_log_next_serial(void)
{
   return p_atomic_inc_return(&log_serial);
}

uint32_t
pvr_pass_log_stage_id(const VkPipelineShaderStageCreateInfo *info)
{
   const VkShaderModuleCreateInfo *inline_ci =
      vk_find_struct_const(info->pNext, SHADER_MODULE_CREATE_INFO);
   const uint32_t *words = NULL;
   size_t bytes = 0;

   if (info->module != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_shader_module, module, info->module);
      words = (const uint32_t *)module->data;
      bytes = module->size;
   } else if (inline_ci) {
      words = inline_ci->pCode;
      bytes = inline_ci->codeSize;
   }
   if (!words || !bytes)
      return 0;

   blake3_hash hash;
   _mesa_blake3_compute(words, bytes, hash);
   const uint32_t id = (uint32_t)hash[0] << 24 | (uint32_t)hash[1] << 16 | (uint32_t)hash[2] << 8 | hash[3];
   return id ? id : 1;
}

void
pvr_pass_log_draw(struct pvr_pass_log_stats *s, const struct pvr_pass_log_pipe *pipe, bool indexed, bool indirect,
                  uint64_t verts)
{
   s->draws++;
   s->verts += verts;
   s->indexed += indexed;
   s->indirect += indirect;
   if (!pipe) {
      s->no_pipe++;
      return;
   }
   s->ycbcr += pipe->ycbcr != 0;
   for (uint32_t i = 0; i < s->npipes; i++)
      if (s->pipes[i] == pipe->fs_id)
         return;
   if (s->npipes < PVR_PASS_LOG_MAX_PIPES)
      s->pipes[s->npipes++] = pipe->fs_id;
   else
      s->pipes_overflow = true;
}

void
pvr_pass_log_rect(struct pvr_pass_log_stats *s, int32_t x, int32_t y, uint32_t w, uint32_t h)
{
   const int32_t x1 = x + (int32_t)MIN2(w, (uint32_t)INT32_MAX / 2), y1 = y + (int32_t)MIN2(h, (uint32_t)INT32_MAX / 2);
   if (!s->bbox_valid) {
      s->bx0 = x, s->by0 = y, s->bx1 = x1, s->by1 = y1;
      s->bbox_valid = true;
      return;
   }
   s->bx0 = MIN2(s->bx0, x);
   s->by0 = MIN2(s->by0, y);
   s->bx1 = MAX2(s->bx1, x1);
   s->by1 = MAX2(s->by1, y1);
}

void
pvr_pass_log_set_current(uint32_t serial)
{
   current_serial = serial;
}

void
pvr_pass_log_submit(const char *type, const char *jobs, uint64_t t0, uint64_t t1, int result)
{
   pvr_pass_log_printf("S t0=%" PRIu64 " t1=%" PRIu64 " tid=%d type=%s jobs=%s pass=%u res=%d", t0, t1,
                       (int)syscall(SYS_gettid), type, jobs, current_serial, result);
}

const char *
pvr_pass_log_format(VkFormat format)
{
   const char *name = vk_Format_to_str(format);
   return strncmp(name, "VK_FORMAT_", 10) ? name : name + 10;
}
