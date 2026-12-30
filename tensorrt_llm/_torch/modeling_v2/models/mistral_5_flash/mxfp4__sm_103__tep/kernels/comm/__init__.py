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
"""SM103 TEP communication kernels (MNNVL Lamport Push-GEMM & tail push)."""

from __future__ import annotations

from .lamport_ar import (
    DEFAULT_ONE_SHOT_MAX_BYTES,
    FUSED_ONE_SHOT_MAX_ROWS,
    MAX_M,
    ML5_HIDDEN_SIZE,
    ML5_LATENT_SIZE,
    ML5_PACKED_WIDTH,
    NUM_BUFFERS,
    Ml5LamportWorkspace,
    Ml5SplitKTactic,
    build_lamport_tail_push_spec,
    can_push,
    fused_one_shot_max_rows,
    get_ml5_lamport_workspace,
    lamport_finish_opt_enabled,
    lamport_fused_enabled,
    max_prescale_bytes,
    ml5_lamport_push_mm,
    one_shot_for,
    prescale_ml5_lamport_workspace,
    reduce_chunk,
    required_bytes,
    run_bf16_gemm_ar_push,
    run_bf16_gemm_local,
    run_lamport_finish,
    run_lamport_finish_in_place,
    run_lamport_tail_push,
    sanitize_bf16_tensor_cpu,
    tactic_for,
    tep_arpush_uneven_splitk_enabled,
    tep_decode_fusions_enabled,
)

__all__ = [
    "DEFAULT_ONE_SHOT_MAX_BYTES",
    "FUSED_ONE_SHOT_MAX_ROWS",
    "MAX_M",
    "ML5_HIDDEN_SIZE",
    "ML5_LATENT_SIZE",
    "ML5_PACKED_WIDTH",
    "Ml5LamportWorkspace",
    "Ml5SplitKTactic",
    "NUM_BUFFERS",
    "build_lamport_tail_push_spec",
    "can_push",
    "fused_one_shot_max_rows",
    "get_ml5_lamport_workspace",
    "lamport_finish_opt_enabled",
    "lamport_fused_enabled",
    "max_prescale_bytes",
    "ml5_lamport_push_mm",
    "one_shot_for",
    "prescale_ml5_lamport_workspace",
    "reduce_chunk",
    "required_bytes",
    "run_bf16_gemm_ar_push",
    "run_bf16_gemm_local",
    "run_lamport_finish",
    "run_lamport_finish_in_place",
    "run_lamport_tail_push",
    "sanitize_bf16_tensor_cpu",
    "tactic_for",
    "tep_arpush_uneven_splitk_enabled",
    "tep_decode_fusions_enabled",
]
