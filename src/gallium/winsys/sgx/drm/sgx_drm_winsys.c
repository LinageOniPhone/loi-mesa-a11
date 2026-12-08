/*
 * Copyright 2026 Project Cascadia
 * SPDX-License-Identifier: MIT
 */
#include <unistd.h>

#include "util/os_file.h"
#include "util/u_screen.h"

#include "sgx_drm_public.h"
#include "sgx/sgx_screen.h"

struct pipe_screen *
sgx_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   int dup = os_dupfd_cloexec(fd);
   struct pipe_screen *screen;

   if (dup < 0)
      return NULL;
   screen = u_pipe_screen_lookup_or_create(dup, config, NULL, sgx_screen_create);
   /* a device the driver refused (sgx_screen_create) keeps no file */
   if (!screen)
      close(dup);
   return screen;
}
