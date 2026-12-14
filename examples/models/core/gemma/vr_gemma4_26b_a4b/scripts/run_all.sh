#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Submit every workload (one Slurm job each, one node each). Same environment as run_point.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
for p in recipes/*/; do bash scripts/run_point.sh "$p" "$@"; done
