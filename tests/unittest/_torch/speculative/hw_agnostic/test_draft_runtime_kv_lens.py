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
from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelWorker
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


@pytest.mark.parametrize("accepted", [[3, 3], [3, 1], [3, 0], [4, 4], [4, 1]])
def test_draft_target_loop_keeps_the_host_length_an_upper_bound(accepted):
    """After the verification step and every chained draft step, host >= device for every row.

    ``draft_len + 1`` accepted tokens means every draft token and the bonus token were accepted:
    the first-step correction then raises the row's device length by one.
    """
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


@pytest.mark.parametrize("epilogue", [False, True], ids=["torch_update", "step0_epilogue"])
@pytest.mark.parametrize("defer_increment", [False, True], ids=["inline", "deferred"])
@pytest.mark.parametrize("accepted", [[1, 4, 4], [1, 4, 1], [1, 2, 3]])
def test_eagle3_loop_keeps_the_host_length_an_upper_bound(accepted, defer_increment, epilogue):
    """One context row and two generation rows through the first draft step and two chained steps."""
    draft_len, num_contexts, batch_size = 3, 1, 3
    start = [50, 104, 104]  # prompt length, then past + draft_len + 1
    metadata = _metadata(start, start)
    accepted = torch.tensor(accepted)

    if epilogue:
        # The step-0 epilogue kernel applies the device update itself.
        metadata.kv_lens_cuda += torch.cat(
            [torch.ones(num_contexts, dtype=torch.int32), (accepted[num_contexts:] - draft_len).int()]
        )
    Eagle3OneModelWorker._update_kv_lens_after_first_draft_step(
        metadata, accepted, num_contexts, batch_size, draft_len, epilogue
    )
    assert (metadata.kv_lens_runtime >= metadata.kv_lens_cuda).all()
    # A context row grows by exactly one token on both sides.
    assert metadata.kv_lens_runtime[0] == metadata.kv_lens_cuda[0] == start[0] + 1

    for _ in range(draft_len - 1):
        Eagle3OneModelWorker._update_kv_lens_for_chained_draft_step(
            metadata, batch_size, defer_increment
        )
        if defer_increment:
            metadata.kv_lens_cuda[:batch_size] += 1  # applied by the next draft pass
        assert (metadata.kv_lens_runtime >= metadata.kv_lens_cuda).all()
