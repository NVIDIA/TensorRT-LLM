# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Two-GPU qualification of late KV completion after cancellation."""

from pathlib import Path

import pytest
import test_transfer_lifecycle_gpu as lifecycle


@pytest.mark.gpu2
@pytest.mark.timeout(lifecycle._WORKER_TIMEOUT_S + 4 * lifecycle._TIMEOUT_S, method="signal")
@pytest.mark.parametrize(
    "context_first", [False, True], ids=["fp4-generation-first", "bf16-context-first"]
)
def test_cancel_late_kv_tp1(context_first: bool, tmp_path: Path) -> None:
    """Hold both endpoints' allocations through cancellation until the real KV transfer retires.

    Args:
        context_first: Exercise BF16 K/V rather than generation-first FP4 key/scale storage.
        tmp_path: Isolated rendezvous directory for the two single-rank MPI jobs.
    """
    lifecycle._run_transfer_lifecycle_gpu(
        "cancel_late_kv", tmp_path, context_first, endpoint_size=1
    )
