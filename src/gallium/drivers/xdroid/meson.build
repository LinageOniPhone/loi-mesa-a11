# Copyright 2026 x-droid contributors
# SPDX-License-Identifier: MIT
#
# x-droid's gallium driver for the Apple A11 GPU (G10): x-droid's
# docs/MESA-G10.md.

libxdroidgallium = static_library(
  'xdroidgallium',
  files(
    'xd_context.c',
    'xd_device.c',
    'xd_draw.c',
    'xd_gl.c',
    'xd_screen.c',
    'xd_state.c',
    'xd_texture.c',
  ),
  include_directories : [inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_xdroid],
  dependencies : [idep_nir, idep_mesautil],
  c_args : [no_override_init_args],
  gnu_symbol_visibility : 'hidden',
)

driver_xdroid = declare_dependency(
  compile_args : '-DGALLIUM_XDROID',
  link_with : [libxdroidgallium, libxdroid_compiler],
)

# OpenCL kernels through the driver, for the phone (stage 2)
xd_cl_run = executable(
  'xd-cl-run',
  files('xd_cl_run.c'),
  link_with : [libxdroidgallium, libxdroid_compiler, libgallium],
  include_directories : [inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_xdroid],
  dependencies : [idep_vtn, idep_nir, idep_mesautil],
  c_args : [no_override_init_args],
  build_by_default : true,
)

# renders through the driver, for the phone (stage 3)
xd_draw_run = executable(
  'xd-draw',
  files('xd_draw_run.c'),
  link_with : [libxdroidgallium, libxdroid_compiler, libgallium],
  include_directories : [inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_xdroid],
  dependencies : [idep_vtn, idep_nir, idep_mesautil],
  c_args : [no_override_init_args],
  build_by_default : true,
)
