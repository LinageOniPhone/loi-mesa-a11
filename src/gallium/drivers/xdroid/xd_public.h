/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef XD_PUBLIC_H
#define XD_PUBLIC_H

struct pipe_screen;

/* A screen on a powervr render node driving an A11 (x-droid's kernel interface). */
struct pipe_screen *xd_screen_create(int fd);

#endif
