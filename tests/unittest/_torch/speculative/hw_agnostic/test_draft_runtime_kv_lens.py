# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A draft loop advances the host KV lengths together with the device KV lengths.

The single-token decode kernels size their shared memory from the largest host length
(``kv_lens_runtime``) and index it with the device lengths (``kv_lens_cuda``). A draft loop that
advanced only the device lengths let them pass the host bound by up to ``draft_len - 1`` tokens, and
the kernel then wrote past the end of its shared memory.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative.draft_target import DraftTargetOneModelWorker
from tensorrt_llm._torch.speculative.interface import advance_draft_runtime_kv_lens

pytestmark = pytest.mark.cpu_only


def _metadata(host, device):
    return SimpleNamespace(
        kv_lens_runtime=torch.tensor(host, dtype=torch.int32),
        kv_lens_cuda=torch.tensor(device, dtype=torch.int32),
        update_for_spec_dec=lambda: None,
    )


def test_helper_advances_only_the_requested_rows():
    metadata = _metadata([10, 20, 30, 40], [10, 20, 30, 40])
    advance_draft_runtime_kv_lens(metadata, 2)
    assert metadata.kv_lens_runtime.tolist() == [11, 21, 30, 40]


def test_helper_without_host_lengths_does_nothing():
    advance_draft_runtime_kv_lens(SimpleNamespace(), 4)


@pytest.mark.parametrize("accepted", [[3, 3], [3, 1], [3, 0]])
def test_draft_target_loop_keeps_the_host_length_an_upper_bound(accepted):
    """After the verification step and every chained draft step, host >= device for every row."""
    draft_len, past = 3, 100
    # The verification step fed draft_len + 1 tokens: host and device start equal.
    start = [past + draft_len + 1] * 2
    metadata = _metadata(start, start)
    worker = DraftTargetOneModelWorker.__new__(DraftTargetOneModelWorker)

    worker._update_kv_after_first_draft_step(
        metadata,
        torch.tensor(accepted),
        num_contexts=0,
        batch_size=2,
        runtime_draft_len=draft_len,
    )
    assert (metadata.kv_lens_runtime >= metadata.kv_lens_cuda).all()
    for _ in range(draft_len - 1):
        worker._update_kv_for_chained_draft_step(metadata, batch_size=2)
        assert (metadata.kv_lens_runtime >= metadata.kv_lens_cuda).all()
