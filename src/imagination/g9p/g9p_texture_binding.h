/* SPDX-License-Identifier: MIT */
#ifndef G9P_TEXTURE_BINDING_H
#define G9P_TEXTURE_BINDING_H

#define G9P_MAX_TEXTURES 16
/* A fetch has no sampler, even when its image comes from a combined descriptor. */
#define G9P_FETCH_SAMPLER (-2)

struct g9p_texture_binding {
   unsigned set, binding, index;
   int sampler_set, sampler_binding;
   unsigned sampler_index;
   unsigned plane;
};

#endif
