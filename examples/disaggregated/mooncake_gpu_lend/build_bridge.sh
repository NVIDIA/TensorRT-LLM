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

# Build the native bridge store_host_donor.hbm_lend_size_per_gpu mounts its GPU memory through
# (mooncake_gpu_lend_bridge.cpp), against the Mooncake store client installed in this Python environment.
#
# The bridge reaches into the store client through mooncake::PyClient, so it is compiled against the headers of the
# exact Mooncake source commit the installed store library was released from. The caller names both:
#   <mooncake commit>   Mooncake commit of the installed release (the release tag's commit)
#   <store sha256>      sha256 of the installed Mooncake store library (python3 check_bridge.py --store-path)
#   <mooncake checkout> optional: a git checkout of that commit (at least the headers); fetched from GitHub when
#                       omitted
# The third-party headers the store headers include and a runtime image may lack are fetched from GitHub and checked:
# yalantinglibs at the commit that Mooncake commit pins, and jsoncpp unless installed. Any mismatch fails the build.
# Set THIRD_PARTY_SOURCE_DIR to keep an archive of each downloaded source there, as a runtime image build must.
#
# Output in <out dir>: mooncake_gpu_lend_bridge.so and mooncake_gpu_lend_bridge.so.mooncake_store.sha256, the
# sha256 and path of the store library it links. The lend loads the bridge only in a process that loaded that
# library. Point store_host_donor.hbm_lend_bridge_path at the .so; keep the record next to it.
#
# Usage: build_bridge.sh <mooncake commit> <store sha256> <out dir> [<mooncake checkout>]
set -euo pipefail

HERE=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
USAGE="usage: build_bridge.sh <mooncake commit> <store sha256> <out dir> [<mooncake checkout>]"
MOONCAKE_SOURCE_COMMIT=${1:?${USAGE}}
MOONCAKE_STORE_SHA256=${2:?${USAGE}}
OUT=${3:?${USAGE}}
MOONCAKE_SOURCE_DIR=${4:-}
MOONCAKE_REPO=https://github.com/kvcache-ai/Mooncake.git
# The store headers use Json::Value only by reference, so any jsoncpp 1.9 parses them.
JSONCPP_URL=https://github.com/open-source-parsers/jsoncpp/archive/refs/tags/1.9.5.tar.gz
JSONCPP_SHA256=f409856e5920c18d0c2fb85276e24ee607d2a09b5e7d5f0a371368903c275da2
NAME=mooncake_gpu_lend_bridge.so
HEADER_PATHS=(mooncake-common/include mooncake-common/FindYLT.cmake mooncake-store/include mooncake-store/src/config
    mooncake-transfer-engine/include mooncake-transfer-engine/CMakeLists.txt)

fail() {
    echo "mooncake gpu lend bridge: $*" >&2
    exit 1
}

STORE=$(python3 "${HERE}/check_bridge.py" --store-path) || fail "the Mooncake store library is not installed"
got=$(sha256sum "${STORE}" | cut -c1-64)
[ "${got}" = "${MOONCAKE_STORE_SHA256}" ] || fail "${STORE} sha256 ${got} != ${MOONCAKE_STORE_SHA256}"

WORK=$(mktemp -d)
keep_sources() {
    # THIRD_PARTY_SOURCE_DIR keeps an archive of every downloaded source, as image builds must.
    if [ -n "${THIRD_PARTY_SOURCE_DIR:-}" ]; then
        mkdir -p "${THIRD_PARTY_SOURCE_DIR}"
        if [ -d "${WORK}/mooncake" ]; then
            tar -czf "${THIRD_PARTY_SOURCE_DIR}/gpu-lend-bridge-mooncake.tar.gz" -C "${WORK}" mooncake
        fi
        for archive in "${WORK}"/archives/*.tar.gz; do
            [ -e "${archive}" ] && cp "${archive}" "${THIRD_PARTY_SOURCE_DIR}/gpu-lend-bridge-$(basename "${archive}")"
        done
    fi
    rm -rf "${WORK}"
}
trap keep_sources EXIT

if [ -n "${MOONCAKE_SOURCE_DIR}" ]; then
    SRC=${MOONCAKE_SOURCE_DIR}
else
    SRC=${WORK}/mooncake
    git init -q "${SRC}"
    git -C "${SRC}" sparse-checkout set --no-cone "${HEADER_PATHS[@]}"
    git -C "${SRC}" fetch -q --depth 1 "${MOONCAKE_REPO}" "${MOONCAKE_SOURCE_COMMIT}"
    git -C "${SRC}" checkout -q --detach FETCH_HEAD
fi
[ "$(git -C "${SRC}" rev-parse HEAD)" = "${MOONCAKE_SOURCE_COMMIT}" ] \
    || fail "${SRC} is not at Mooncake commit ${MOONCAKE_SOURCE_COMMIT}"
git -C "${SRC}" diff --quiet HEAD -- "${HEADER_PATHS[@]}" || fail "${SRC} has local changes"
for p in "${HEADER_PATHS[@]}"; do
    [ -e "${SRC}/${p}" ] || fail "${SRC}/${p} is missing"
done

# Fetch <url>, check its sha256 and unpack its include/ into <dir>.
fetch_headers() {
    curl -sSfL -o "${WORK}/headers.tar.gz" "$1" || fail "cannot fetch $1"
    [ "$(sha256sum "${WORK}/headers.tar.gz" | cut -c1-64)" = "$2" ] || fail "$1 is not sha256 $2"
    mkdir -p "$3" "${WORK}/archives"
    tar -xzf "${WORK}/headers.tar.gz" -C "$3" --strip-components=1 --wildcards '*/include/*'
    # The verified source package, kept whole for THIRD_PARTY_SOURCE_DIR.
    mv "${WORK}/headers.tar.gz" "${WORK}/archives/$(basename "$3").tar.gz"
}

# yalantinglibs, header only, at the commit the store library was built with.
YLT_COMMIT=$(sed -n 's/^set(YLT_COMMIT \([0-9a-f]\{40\}\))$/\1/p' "${SRC}/mooncake-common/FindYLT.cmake")
YLT_SHA256=$(sed -n 's/^ *SHA256=\([0-9a-f]\{64\}\))$/\1/p' "${SRC}/mooncake-common/FindYLT.cmake")
[ -n "${YLT_COMMIT}" ] && [ -n "${YLT_SHA256}" ] || fail "no yalantinglibs pin in mooncake-common/FindYLT.cmake"
YLT=${WORK}/yalantinglibs
fetch_headers "https://github.com/alibaba/yalantinglibs/archive/${YLT_COMMIT}.tar.gz" "${YLT_SHA256}" "${YLT}"
JSONCPP=${WORK}/jsoncpp
if ! printf '#include <json/json.h>\n' | c++ -E -x c++ -I/usr/include/jsoncpp - -o /dev/null 2>/dev/null; then
    fetch_headers "${JSONCPP_URL}" "${JSONCPP_SHA256}" "${JSONCPP}"
fi

# mooncake_te_build_config.h: the one configure-time field of the public transfer-engine headers is
# MOONCAKE_ENABLE_ADAPTIVE_CONGESTION_CONTROL (CMake option, default OFF). The release library is built with it OFF,
# and it changes public struct layouts, so the bridge must see it OFF too.
GEN=${WORK}/generated
mkdir -p "${GEN}"
python3 - "${SRC}" "${STORE}" "${GEN}/mooncake_te_build_config.h" <<'PY'
import pathlib
import re
import subprocess
import sys

src, store, out = sys.argv[1:]
src = pathlib.Path(src)
template = (src / "mooncake-transfer-engine/include/mooncake_te_build_config.h.in").read_text()
field = "MOONCAKE_ENABLE_ADAPTIVE_CONGESTION_CONTROL"
if re.findall(r"^#cmakedefine\s+(\w+)", template, re.M) != [field]:
    sys.exit("mooncake gpu lend bridge: unexpected configure-time fields in mooncake_te_build_config.h.in")
cmake = (src / "mooncake-transfer-engine/CMakeLists.txt").read_text()
if not re.search(r"option\(\s*" + field + r'\s+"[^"]*"\s+OFF\s*\)', cmake):
    sys.exit("mooncake gpu lend bridge: " + field + " no longer defaults to OFF")
symbols = subprocess.run(
    ["nm", "-D", "--defined-only", store], check=True, capture_output=True, text=True
).stdout
if "_ZN8mooncake9Transport13getSliceCacheEv" not in symbols or "congestion" in symbols.lower():
    sys.exit("mooncake gpu lend bridge: " + store + " does not match a build without " + field)
pathlib.Path(out).write_text(
    template.replace("#cmakedefine " + field + " 1", "/* #undef " + field + " */")
)
PY

c++ --version | head -1
c++ -std=c++20 -O2 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
    -DUSE_CUDA -DUSE_MNNVL -DENABLE_MULTI_PROTOCOL \
    -I"${GEN}" \
    -I"${SRC}/mooncake-store/include" \
    -I"${SRC}/mooncake-store/include/cachelib_memory_allocator" \
    -I"${SRC}/mooncake-store/include/cachelib_memory_allocator/include" \
    -I"${SRC}/mooncake-store/include/cachelib_memory_allocator/fake_include" \
    -I"${SRC}/mooncake-store/src/config" \
    -I"${SRC}/mooncake-transfer-engine/include" \
    -I"${SRC}/mooncake-common/include" \
    -I"${YLT}/include" -I"${YLT}/include/ylt/thirdparty" -I"${YLT}/include/ylt/standalone" \
    -I/usr/local/include -I"${JSONCPP}/include" -I/usr/include/jsoncpp -I/usr/local/cuda/include \
    "${HERE}/mooncake_gpu_lend_bridge.cpp" "${STORE}" -Wl,-rpath,"$(dirname "${STORE}")" \
    -o "${WORK}/${NAME}"

mkdir -p "${OUT}"
install -m 0755 "${WORK}/${NAME}" "${OUT}/${NAME}"
sha256sum "${STORE}" > "${OUT}/${NAME}.mooncake_store.sha256"
echo "mooncake gpu lend bridge built: ${OUT}/${NAME} (store library ${STORE})"
echo "check it with: python3 ${HERE}/check_bridge.py ${OUT}/${NAME}"
