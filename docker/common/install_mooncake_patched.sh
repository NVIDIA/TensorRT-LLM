#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Build a Mooncake component from MOONCAKE_COMMIT plus the TensorRT-LLM patches
# PATCH_DIR/mooncake_<component>_*.patch, applied in file-name order.
#
#   install_mooncake_patched.sh store PATCH_DIR OUT
#       OUT/*.whl: the mooncake-transfer-engine-cuda13 wheel (store client,
#       transfer engine, Python package), to install over the PyPI pin.
#   install_mooncake_patched.sh master PATCH_DIR OUT
#       OUT/bin/mooncake_master, a Release build, with OUT/lib holding every
#       library it needs beyond glibc and the C++ runtime (RPATH $ORIGIN/../lib).
#
# OUT/src/ keeps the patched source archive and the yalantinglibs source the
# build compiles in, for /third-party-source. A non-empty GITHUB_MIRROR (the
# replacement for https://github.com) serves every GitHub download, and the
# Artifactory PyPI mirror the Python packages.
set -euo pipefail

COMPONENT=${1:?usage: install_mooncake_patched.sh store|master PATCH_DIR OUT}
PATCH_DIR=${2:?usage: install_mooncake_patched.sh store|master PATCH_DIR OUT}
OUT=${3:?usage: install_mooncake_patched.sh store|master PATCH_DIR OUT}

# Mooncake v0.3.14-pre-3, the base every patch in PATCH_DIR is made against.
MOONCAKE_COMMIT=f3d81669b41b66028a6f2cab5d0abb1a0e5fa3d8
# The wheel's version. The commit's pyproject still says 0.3.13, while
# requirements.txt pins the 0.3.14 release that follows it; the local label
# marks the patched build and still satisfies the ==0.3.14 pin (PEP 440).
MOONCAKE_WHEEL_VERSION="0.3.14+trtllm.${MOONCAKE_COMMIT:0:7}"
GITHUB_URL="${GITHUB_MIRROR:-https://github.com}"
MOONCAKE_REPO="${GITHUB_URL}/kvcache-ai/Mooncake.git"
if [ -n "${GITHUB_MIRROR:-}" ]; then
    export PIP_INDEX_URL="https://artifactory.nvidia.com/artifactory/api/pypi/pypi-remote/simple"
fi

# Authenticate the github.com fetches below; no-op when no token is available.
source "$(dirname "${BASH_SOURCE[0]}")/github_auth.sh"

# Absolute paths: the build changes into the source tree before using them.
PATCH_DIR=$(realpath "${PATCH_DIR}")
OUT=$(realpath -m "${OUT}")

shopt -s nullglob
PATCHES=("${PATCH_DIR}"/mooncake_"${COMPONENT}"_*.patch)
shopt -u nullglob
[ "${#PATCHES[@]}" -gt 0 ] || { echo "no mooncake_${COMPONENT}_*.patch in ${PATCH_DIR}" >&2; exit 1; }

apt-get update
apt-get install -y --no-install-recommends \
    build-essential libibverbs-dev libgoogle-glog-dev libgflags-dev libjsoncpp-dev libnuma-dev \
    libunwind-dev libssl-dev libyaml-cpp-dev libcurl4-openssl-dev libhiredis-dev liburing-dev \
    libfmt-dev libxxhash-dev libboost-dev libasio-dev pkg-config patchelf
rm -rf /var/lib/apt/lists/*

WORK=$(mktemp -d)
trap 'rm -rf "${WORK}"' EXIT
SRC="${WORK}/Mooncake"
git init -q "${SRC}"
git -C "${SRC}" fetch -q --depth 1 "${MOONCAKE_REPO}" "${MOONCAKE_COMMIT}"
git -C "${SRC}" checkout -q --detach FETCH_HEAD
git -C "${SRC}" submodule init -q extern/pybind11
if [ -n "${GITHUB_MIRROR:-}" ]; then
    # Set the URL itself: a URL rewrite would lose to the github.com token rewrite.
    git -C "${SRC}" config submodule.extern/pybind11.url "${GITHUB_URL}/pybind/pybind11.git"
fi
git -C "${SRC}" submodule update -q --depth 1 extern/pybind11
for patch_file in "${PATCHES[@]}"; do
    echo "applying $(basename "${patch_file}")"
    patch -d "${SRC}" -p1 --batch --forward --no-backup-if-mismatch -i "${patch_file}"
done
mkdir -p "${OUT}/src"
tar -czf "${OUT}/src/Mooncake-${MOONCAKE_COMMIT:0:7}-trtllm-${COMPONENT}.tar.gz" -C "${WORK}" --exclude=.git Mooncake

# yalantinglibs at the commit and hash Mooncake pins, fetched here so the build
# uses (and OUT/src keeps) exactly the verified source.
YLT_COMMIT=$(sed -n 's/^set(YLT_COMMIT \([0-9a-f]\{40\}\))$/\1/p' "${SRC}/mooncake-common/FindYLT.cmake")
YLT_SHA256=$(sed -n 's/^ *URL_HASH SHA256=\([0-9a-f]\{64\}\)$/\1/p' "${SRC}/mooncake-common/FindYLT.cmake")
[ -n "${YLT_COMMIT}" ] && [ -n "${YLT_SHA256}" ] || { echo "no yalantinglibs pin in FindYLT.cmake" >&2; exit 1; }
YLT_ARCHIVE="${OUT}/src/yalantinglibs-${YLT_COMMIT:0:7}.tar.gz"
curl -sSfL -o "${YLT_ARCHIVE}" "${GITHUB_URL}/alibaba/yalantinglibs/archive/${YLT_COMMIT}.tar.gz"
echo "${YLT_SHA256}  ${YLT_ARCHIVE}" | sha256sum -c -
mkdir -p "${WORK}/yalantinglibs"
tar -xzf "${YLT_ARCHIVE}" -C "${WORK}/yalantinglibs" --strip-components=1
YLT_SOURCE="-DFETCHCONTENT_SOURCE_DIR_YALANTINGLIBS=${WORK}/yalantinglibs"

cd "${SRC}"
case "${COMPONENT}" in
store)
    python3 -m pip install --no-cache-dir auditwheel build
    sed -i "s/^version = \".*\"$/version = \"${MOONCAKE_WHEEL_VERSION}\"/" mooncake-wheel/pyproject.toml
    grep -qx "version = \"${MOONCAKE_WHEEL_VERSION}\"" mooncake-wheel/pyproject.toml
    # The store client the KV connector uses, over NVLink (MNNVL) and RDMA.
    # Unlike the PyPI wheel it has no expert-parallel (WITH_EP), intra-node
    # NVLink or etcd support.
    cmake -S . -B build "${YLT_SOURCE}" -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON -DUSE_MNNVL=ON \
        -DUSE_HTTP=ON -DWITH_EP=OFF -DWITH_STORE_RUST=OFF -DENABLE_SCCACHE=OFF \
        -DBUILD_UNIT_TESTS=OFF -DSTORE_USE_ETCD=OFF
    cmake --build build -j "$(nproc)"
    cmake --install build
    PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    CU13_BUILD=1 bash scripts/build_wheel.sh "${PYTHON_VERSION}" dist-trtllm
    cp mooncake-wheel/dist-trtllm/*.whl "${OUT}/"
    ;;
master)
    # shellcheck disable=SC2016 # $ORIGIN is for the linker, not the shell.
    cmake -S . -B build "${YLT_SOURCE}" -DCMAKE_BUILD_TYPE=Release -DENABLE_DEBUG_SYMBOLS=OFF \
        -DWITH_TE=OFF -DWITH_STORE=ON -DWITH_STORE_RUST=OFF -DWITH_RUST_EXAMPLE=OFF \
        -DWITH_CONDUCTOR=OFF -DWITH_P2P_STORE=OFF -DUSE_CUDA=OFF -DUSE_MNNVL=OFF -DUSE_TENT=OFF \
        -DUSE_NOF=OFF -DUSE_ETCD=OFF -DSTORE_USE_ETCD=OFF -DSTORE_USE_REDIS=OFF \
        -DSTORE_USE_K8S_LEASE=OFF -DSTORE_USE_JEMALLOC=OFF \
        -DBUILD_UNIT_TESTS=OFF -DBUILD_BENCHMARK=OFF -DBUILD_EXAMPLES=OFF \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib' \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags
    cmake --build build --target mooncake_master -j "$(nproc)"
    mkdir -p "${OUT}/bin" "${OUT}/lib"
    install -m 0755 build/mooncake-store/src/mooncake_master "${OUT}/bin/mooncake_master"
    SYSTEM_LIBS='^(linux-vdso|ld-linux|libc\.so|libm\.so|libdl\.so|libpthread\.so|librt\.so|libresolv\.so|libstdc\+\+\.so|libgcc_s\.so)'
    LD_LIBRARY_PATH="${SRC}/build/mooncake-common${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ldd "${OUT}/bin/mooncake_master" \
        | awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' | while read -r soname path; do
            if ! [[ "${soname}" =~ ${SYSTEM_LIBS} ]]; then cp -L "${path}" "${OUT}/lib/${soname}"; fi
        done
    if env -u LD_LIBRARY_PATH ldd "${OUT}/bin/mooncake_master" | grep "not found"; then exit 1; fi
    "${OUT}/bin/mooncake_master" --version
    ;;
*)
    echo "unknown component ${COMPONENT}" >&2
    exit 1
    ;;
esac
