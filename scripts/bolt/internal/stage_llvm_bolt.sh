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
#
# stage_llvm_bolt.sh - put the pinned llvm-bolt on PATH, downloading it if needed.
#
# No-op when llvm-bolt is already available, so callers can invoke it
# unconditionally. Prints the bin directory it staged (nothing when the toolchain
# was already present), and exports PATH for anything sourcing it.
#
# Usage:
#   . scripts/bolt/internal/stage_llvm_bolt.sh          # sourced: updates PATH
#   bash scripts/bolt/internal/stage_llvm_bolt.sh       # executed: prints bin dir
#
# Env:
#   BOLT_LLVM_STAGE_DIR  where to unpack. The default, ./.bolt-llvm, belongs to
#                        this script: a ./.bolt-llvm without llvm-bolt is replaced.
#                        A directory named here is never deleted; if it exists
#                        without llvm-bolt, staging fails and leaves it alone.
#   GITHUB_MIRROR        mirror base in place of https://github.com, matching
#                        docker/common/install_ccache.sh and install_cmake.sh so
#                        this works inside an image build. GitHub itself is tried
#                        when the mirror cannot serve the release, and the mirror
#                        once more after it, for builds that reach only the mirror
#   LLVM_BOLT_VERSION    overrides the pin in llvm_bolt_version.sh

_bolt_stage_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_bolt_stage_llvm() {
    command -v llvm-bolt >/dev/null 2>&1 && return 0

    local dir="${BOLT_LLVM_STAGE_DIR:-$PWD/.bolt-llvm}"
    if [ -x "$dir/bin/llvm-bolt" ]; then
        export PATH="$dir/bin:$PATH"
        return 0
    fi

    . "$_bolt_stage_here/llvm_bolt_version.sh"

    local arch
    case "$(uname -m)" in
        aarch64) arch=ARM64 ;;
        x86_64)  arch=X64 ;;
        *) echo "[stage-llvm-bolt] unsupported arch $(uname -m)" >&2; return 1 ;;
    esac

    local base="${GITHUB_MIRROR:-https://github.com}"
    base="${base%/}"
    local tb="LLVM-${LLVM_BOLT_VERSION}-Linux-${arch}.tar.xz"
    local release="llvm/llvm-project/releases/download/llvmorg-${LLVM_BOLT_VERSION}/${tb}"
    # "<curl retries> <url>" per source, in order. A mirror first gets 3 retries,
    # so a dead mirror hands over to GitHub within minutes, and then the other 7
    # of its 10 after GitHub, so a build that reaches only the mirror rides out
    # an outage as long as before. An attempt that stays below 1 KiB/s for two
    # minutes fails and uses one retry.
    local sources=()
    if [ "$base" != "https://github.com" ]; then
        sources+=("3 ${base}/${release}" "10 https://github.com/${release}" "7 ${base}/${release}")
    else
        sources+=("10 https://github.com/${release}")
    fi

    # Extract into a staging dir and rename, so a concurrent or interrupted run
    # can never leave a half-populated toolchain that the -x check above would
    # then accept. A source counts only when its archive downloads and extracts
    # completely with llvm-bolt in it; otherwise the next source is tried.
    local stage="${dir}.stage.$$" archive="/tmp/${tb}.$$"
    echo "[stage-llvm-bolt] staging llvm-bolt ${LLVM_BOLT_VERSION} -> $dir" >&2
    local candidate staged=0
    for candidate in "${sources[@]}"; do
        rm -rf "$stage"; mkdir -p "$stage"
        if ! curl -fSL --retry "${candidate%% *}" --retry-all-errors --retry-delay 15 --connect-timeout 60 \
                --speed-limit 1024 --speed-time 120 -o "$archive" "${candidate#* }"; then
            echo "[stage-llvm-bolt] download failed: ${candidate#* }" >&2
        elif ! tar -xJf "$archive" -C "$stage" --strip-components=1; then
            echo "[stage-llvm-bolt] extraction failed: ${candidate#* }" >&2
        elif [ ! -x "$stage/bin/llvm-bolt" ]; then
            echo "[stage-llvm-bolt] no bin/llvm-bolt in the archive from ${candidate#* }" >&2
        else
            staged=1
            break
        fi
    done
    rm -f "$archive"
    if [ "$staged" != 1 ]; then
        rm -rf "$stage"
        return 1
    fi
    # A default directory without llvm-bolt, such as one an interrupted staging
    # left behind, would block the rename, so replace it. A directory the caller
    # named is never deleted: the rename below fails on it if it is not empty.
    if [ -z "${BOLT_LLVM_STAGE_DIR:-}" ] && [ -e "$dir" ] && [ ! -x "$dir/bin/llvm-bolt" ]; then
        rm -rf "$dir"
    fi
    mv -T "$stage" "$dir" 2>/dev/null || rm -rf "$stage"

    [ -x "$dir/bin/llvm-bolt" ] || { echo "[stage-llvm-bolt] no llvm-bolt in $dir" >&2; return 1; }
    export PATH="$dir/bin:$PATH"
    echo "$dir/bin"
}

_bolt_stage_llvm
