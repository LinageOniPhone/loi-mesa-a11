#!/bin/sh
# Copyright 2026 Lunia
# SPDX-License-Identifier: MIT
#
# Runs in the container (build.sh): this tree at /src, output in /work.
set -eu
cd /src
B=/work/build
[ -d $B ] || meson setup $B /src --prefix=/usr --buildtype=release \
  -Dplatforms= -Dglx=disabled -Degl=disabled -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled \
  -Dgallium-drivers= -Dvulkan-drivers=imagination -Dllvm=enabled \
  -Dmesa-clc=enabled -Dinstall-mesa-clc=true -Dprecomp-compiler=enabled -Dinstall-precomp-compiler=true \
  -Dvideo-codecs= -Dtools= -Dvulkan-layers= -Dbuild-tests=false
ninja -C $B
rm -rf /work/stage && DESTDIR=/work/stage meson install -C $B --quiet
ls -la /work/stage/usr/bin
# Bundle each tool like prebuilts/mesa-build-dep: wrapper + .real + every library incl. glibc/ld.so
O=/work/mesa-build-dep-orchard; rm -rf $O; mkdir -p $O/bin $O/lib64
for t in /work/stage/usr/bin/*; do
  n=$(basename $t); cp $t $O/bin/$n.real
  ldd $t | awk '/=>/ {print $3} /^\t\// {print $1}' | grep ^/ | while read l; do cp -nL $l $O/lib64/; done
  cat > $O/bin/$n <<'W'
#!/bin/bash
MY_DIR=$(dirname "$(realpath "$0")")
MY_PARENT_DIR=$(realpath "$MY_DIR/..")
exec env LD_LIBRARY_PATH=${MY_PARENT_DIR}/lib64 PATH=${MY_DIR} ${MY_PARENT_DIR}/lib64/ld-linux-x86-64.so.2 ${0}.real "$@"
W
  chmod +x $O/bin/$n
done
cp -nL /lib64/ld-linux-x86-64.so.2 $O/lib64/
ls $O/bin; du -sh $O
