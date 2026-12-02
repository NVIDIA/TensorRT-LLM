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
"""Paired GSM8K delta gate for the DeepSeek-R1-0528 modeling_v2 target.

Kept free of integration-only imports, pytest markers, and ``LLM_MODELS_ROOT``
evaluation at import time so CPU unit tests can exercise the real gate cleanly
under ``--strict-markers`` without side effects on accuracy modules.
"""

from __future__ import annotations

import platform
from collections.abc import Mapping

from tensorrt_llm._utils import get_sm_version

DEP4_PARALLEL: dict[str, int | bool] = {
    "tensor_parallel_size": 4,
    "moe_tensor_parallel_size": 1,
    "moe_expert_parallel_size": 4,
    "enable_attention_dp": True,
}

# Default limit on |mtp3 - identity| gsm8k for uncalibrated layouts and GPUs.
MTP3_DELTA_LIMIT = 1.2

# Limit on |mtp3 - identity| gsm8k for dep4 on 4x GB300, sized from the
# delta's own run-to-run spread rather than the ~0.6 stderr lm-eval prints
# for a single score over the 1319 questions. Over 20 identical-code dep4
# runs on 4x GB300 the identity score had sd 0.35, the mtp3 score sd 0.39,
# their correlation was +0.03, and the delta had mean +0.02 and sd 0.51.
# The limit is ~3.9 sigma of that measured delta.
MTP3_DEP4_GB300_DELTA_LIMIT = 2.0


def is_gb300_host() -> bool:
    """Return True on aarch64 SM 10.3 hosts (GB300 and aarch64 GB110)."""
    # Matches l0_gb300_multi_gpus.yml (aarch64 + sm_103, covering both GB300
    # and bring-up GB110 labels) without matching x86_64 B300 (sm_103) or
    # sm_100 (GB200/B200).
    return platform.machine().lower() == "aarch64" and get_sm_version() == 103


def mtp3_delta_limit(parallel: Mapping[str, int | bool]) -> float:
    """Return the active |mtp3 - identity| GSM8K delta bound for ``parallel``."""
    if parallel == DEP4_PARALLEL and is_gb300_host():
        return MTP3_DEP4_GB300_DELTA_LIMIT
    return MTP3_DELTA_LIMIT


def assert_gsm8k_identity_vs_mtp3_delta(
    identity: float,
    mtp3: float,
    parallel: Mapping[str, int | bool],
) -> None:
    """Log and enforce the paired identity-vs-MTP3 GSM8K score bound."""
    delta_limit = mtp3_delta_limit(parallel)
    delta = mtp3 - identity
    print(
        f"[modeling_v2] gsm8k identity={identity:.4f} mtp3={mtp3:.4f} "
        f"delta={delta:+.4f} limit={delta_limit:.1f}"
    )
    assert abs(delta) < delta_limit, (
        f"MTP moved gsm8k by {delta:+.4f} (identity={identity:.4f}, "
        f"mtp3={mtp3:.4f}); limit is {delta_limit}"
    )
