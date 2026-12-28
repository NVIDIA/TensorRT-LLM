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
# apply_latest.sh - premerge "consume the latest bundle" step.
#
# Pulls the branch-keyed `latest` BOLT profile bundle promoted by postmerge and
# applies it to a BOLT-compatible artifact, producing a bolted one (no
# recompile; apply_bolt.py swaps bolted ELFs into the wheel + tree).
#
# The artifact is either a release tarball or a standalone .whl. The mode is
# picked from the input extension.
#
# STRICT/FATAL by design. This runs only when the caller has opted into BOLT
# consumption (premerge BOLT_CONSUME), i.e. it expects a BOLTed build. Silently
# proceeding un-BOLTed would let premerge "pass" while actually testing the wrong
# binary, so every failure here is fatal (distinct non-zero codes for triage):
#   1  usage / input artifact missing
#   2  the netrc could not be removed after the pull, llvm-bolt could not be
#      staged, or apply_bolt failed (bundle present but did not apply cleanly)
#   3  no bundle promoted for the branch (cold start / new branch): nothing to
#      consume -- await/trigger a postmerge BoltProfileGen (PROMOTE=true), or turn
#      BOLT_CONSUME off for this build.
#   4  the profile store could not be read: it refused the request or the read
#      failed, so whether a bundle is promoted is unknown. Trying another branch
#      would fail the same way.
#
# Usage: apply_latest.sh <branch> <triple> <in_artifact> <out_bolted_artifact> [out_wheel]
#        <in_artifact> is a release tarball or a .whl.
#        [out_wheel] exports the tarball's optimized release wheel unchanged.
# Requires: llvm-bolt on PATH (staged here when it is missing); and, for
#           artifactory.sh pull-latest, the environment that
#           jenkins/scripts/fetch_build_artifact.sh reads: ARTIFACTORY_NETRC (a
#           netrc file with the credential for artifactory.nvidia.com) and
#           ARTIFACTORY_CREDENTIAL_ID.
#
# The credential is for the pull alone. Once the bundle is pulled, the script
# unsets ARTIFACTORY_NETRC and ARTIFACTORY_CREDENTIAL_ID, so nothing it starts
# afterwards inherits them. With ARTIFACTORY_NETRC_REMOVE_AFTER_READ=1 it also
# removes the netrc file at that point: a caller sets this when the file is this
# call's own, so that llvm-bolt's staging and the apply cannot read the
# credential. A pull that found no bundle leaves the file, for a caller that
# tries another branch with it; so does a pull that could not read the store,
# and the caller removes the file. ARTIFACTORY_NETRC names a regular file. A
# caller keeps the staged llvm-bolt off PATH until this script adds it, so that
# the pull runs none of the downloaded release's programs.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../scripts/bolt/internal
TOOLKIT="$(dirname "$HERE")"                            # .../scripts/bolt

# Exit statuses that this script shares with artifactory.sh pull-latest: no
# bundle is promoted, and the profile store could not be read.
BOLT_NO_BUNDLE=3
BOLT_STORE_UNREADABLE=4

BRANCH="${1:?apply_latest: <branch> <triple> <in_artifact> <out_bolted_artifact>}"
TRIPLE="${2:?triple required}"
IN_ARTIFACT="${3:?in_artifact required}"
OUT_ARTIFACT="${4:?out_bolted_artifact required}"
OUTPUT_WHEEL="${5:-}"

if [[ "$IN_ARTIFACT" == *.whl && -n "$OUTPUT_WHEEL" ]]; then
    echo "[apply_latest] FATAL: out_wheel requires a tarball input" >&2
    exit 1
fi

if [ ! -f "$IN_ARTIFACT" ]; then
    echo "[apply_latest] FATAL: input artifact not found: $IN_ARTIFACT" >&2
    exit 1
fi

DEST="$(mktemp -d)"
trap 'rm -rf "$DEST"' EXIT

# 1) Pull the branch `latest` bundle, or the one BOLT_PROFILE_REF pins. A missing
#    bundle is fatal here (see header): consumption was requested but there is
#    nothing promoted to consume. A store that could not be read keeps its own
#    status, so that a caller can tell it from a branch without a bundle; any
#    other failure of the pull counts as no bundle.
PULL_STATUS=0
bash "$HERE/artifactory.sh" pull-latest "$BRANCH" "$TRIPLE" "$DEST" || PULL_STATUS=$?
if [ "$PULL_STATUS" -eq "$BOLT_STORE_UNREADABLE" ]; then
    echo "[apply_latest] FATAL: the BOLT profile store could not be read for ${BRANCH}/${TRIPLE}." >&2
    echo "[apply_latest]   the store refused the request or the read failed; the messages above say why." >&2
    exit "$BOLT_STORE_UNREADABLE"
elif [ "$PULL_STATUS" -ne 0 ]; then
    echo "[apply_latest] FATAL: no promoted bundle for ${BRANCH}/${TRIPLE}." >&2
    echo "[apply_latest]   run/await a postmerge BoltProfileGen (PROMOTE=true) or unset BOLT_CONSUME." >&2
    exit "$BOLT_NO_BUNDLE"
fi

# 2) Take the credential away: nothing below asks the profile store for anything,
#    and what runs below handles the artifact with tools from outside this
#    checkout (llvm-bolt, the interpreter and its packages). A netrc that the
#    caller asked to have removed and that is still there is fatal, because the
#    apply would run with the credential readable.
if [ "${ARTIFACTORY_NETRC_REMOVE_AFTER_READ:-}" = 1 ] && [ -n "${ARTIFACTORY_NETRC:-}" ]; then
    rm -f -- "$ARTIFACTORY_NETRC" || true
    if [ -e "$ARTIFACTORY_NETRC" ]; then
        echo "[apply_latest] FATAL: could not remove the netrc after the pull: $ARTIFACTORY_NETRC" >&2
        exit 2
    fi
fi
unset ARTIFACTORY_NETRC ARTIFACTORY_CREDENTIAL_ID

# 3) Put llvm-bolt on PATH, downloading the pinned LLVM release unless llvm-bolt
#    is already there. The Jenkins callers leave the staging to this step, so the
#    download happens only for a bundle that will be applied, and after the
#    credential is gone.
if ! . "$HERE/stage_llvm_bolt.sh"; then
    echo "[apply_latest] FATAL: could not stage llvm-bolt" >&2
    exit 2
fi

# 4) Apply the pulled profiles. Fatal on failure -- do NOT fall back to the
#    un-BOLTed artifact (that would silently test/ship the wrong binary).
#    --manifest verifies ELF hashes against the release layout, which only the
#    tarball has; a standalone wheel has no tree to walk, so it is omitted there.
case "$IN_ARTIFACT" in
    *.whl) APPLY_ARGS=(--wheel "$IN_ARTIFACT") ;;
    *)     APPLY_ARGS=(--tarball "$IN_ARTIFACT" --manifest "$DEST/manifest.json") ;;
esac
if [ -n "$OUTPUT_WHEEL" ]; then
    APPLY_ARGS+=(--output-wheel "$OUTPUT_WHEEL")
fi

if ! python3 "$TOOLKIT/apply_bolt.py" \
        "${APPLY_ARGS[@]}" \
        --profiles "$DEST" \
        --output "$OUT_ARTIFACT"; then
    echo "[apply_latest] FATAL: apply_bolt failed for ${BRANCH}/${TRIPLE}" >&2
    exit 2
fi

echo "[apply_latest] bolted artifact -> $OUT_ARTIFACT"
