/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef XD_GL_H
#define XD_GL_H

#include <stdbool.h>

#include "util/format/u_formats.h"

struct nir_shader;

/* the vertex layout a vertex shader variant is compiled for */
struct xd_vertex_layout {
   unsigned count;      /* attributes */
   unsigned comps[16];  /* components the buffer supplies per attribute */
};

/* every input and output as lowered IO intrinsics (some st/mesa shaders keep variables) */
void xd_gl_normalize(struct nir_shader *nir);
/* attributes a (lowered-IO) vertex shader reads: push-constant bytes 16 * n */
unsigned xd_gl_vertex_inputs(const struct nir_shader *nir);
/* vertex formats the pulling supports (32-bit floats), their component count */
bool xd_gl_layout_supported(enum pipe_format f, unsigned *comps);
/* st/mesa's NIR (io_lowered) into the form x-droid's compiler takes */
void xd_gl_prepare(struct nir_shader *nir, const struct xd_vertex_layout *vl);

#endif
