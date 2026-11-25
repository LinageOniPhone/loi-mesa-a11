# Copyright 2026 x-droid contributors
# SPDX-License-Identifier: MIT

libxdroid_compiler = static_library(
  'xdroid_compiler',
  files(
    'xd_compile.c',
    'xd_isel.c',
    'xd_ra.c',
    'xd_opt.c',
    'xd_pack.c',
    'xd_print.c',
  ),
  include_directories : [inc_include, inc_src, inc_xdroid],
  dependencies : [idep_nir, idep_mesautil],
  c_args : [no_override_init_args],
  gnu_symbol_visibility : 'hidden',
)

# the offline compiler (-Dtools=xdroid): not part of a driver build
if with_tools.contains('xdroid')
xd_compile = executable(
  'xd_compile',
  files('xd_compile_tool.c'),
  link_with : [libxdroid_compiler],
  include_directories : [inc_include, inc_src, inc_xdroid],
  dependencies : [idep_vtn, idep_nir, idep_mesautil],
  c_args : [no_override_init_args],
  build_by_default : true,
)
endif
