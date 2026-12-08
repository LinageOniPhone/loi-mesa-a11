#!/bin/sh
# Copyright 2026 Lunia
# SPDX-License-Identifier: MIT
#
# Builds this tree's host tools (mesa_clc, vtn_bindgen2, pco_clc,
# pdsc_precomp), bundled like prebuilts/mesa-build-dep, which
# android/mesa3d_cross.mk looks for in prebuilts/mesa-build-dep-orchard.
# They must come from the same sources as the driver: rebuild them when
# this tree moves to a new base.
#
# Usage, with podman on an x86_64 host:
#   android/orchard-host-tools/build.sh OUT_DIR
#   cp -r OUT_DIR/mesa-build-dep-orchard <aosp>/prebuilts/
set -eu

here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/../.." && pwd)
out=${1:?usage: $0 OUT_DIR}

mkdir -p "$out"
out=$(cd "$out" && pwd)
podman build -q -t mesa-hosttools:sid "$here"
podman run --rm -v "$src:/src:ro" -v "$out:/work" mesa-hosttools:sid \
    sh /src/android/orchard-host-tools/build-tools.sh
