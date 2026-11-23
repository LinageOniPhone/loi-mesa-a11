/*
 * Copyright 2026 x-droid contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef XD_GL_H
#define XD_GL_H

#include <stdbool.h>

#include "util/format/u_formats.h"

struct nir_shader;

#define XD_GL_MAX_VARYINGS 8

/* the vertex layout a vertex shader variant is compiled for (compared whole) */
struct xd_vertex_layout {
   unsigned count;                /* attributes */
   enum pipe_format format[16];   /* per attribute */
   unsigned index_size;           /* 0 (not indexed), 1, 2 or 4 bytes */
   /* the varyings' interpolation, in location order (0 perspective, 1 flat,
    * 2 noperspective): the fragment shader's, which GL vertex outputs lack */
   unsigned char vary_kind[XD_GL_MAX_VARYINGS];
};

/* every input and output as lowered IO intrinsics (some st/mesa shaders keep variables) */
void xd_gl_normalize(struct nir_shader *nir);
/* attributes a (lowered-IO) vertex shader reads: push-constant bytes 16 + 16 * n */
unsigned xd_gl_vertex_inputs(const struct nir_shader *nir);
/* vertex formats the pulling converts (others: u_vbuf translates them first) */
bool xd_gl_vertex_format_supported(enum pipe_format f);
/* st/mesa's NIR (io_lowered) into the form x-droid's compiler takes */
void xd_gl_prepare(struct nir_shader *nir, const struct xd_vertex_layout *vl);

#endif
