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

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.speculative.mtp import MTPWorker

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    ("num_contexts", "is_cuda_graph", "has_host_cache"),
    [(2, False, True), (5, False, True), (2, True, True), (2, False, False)],
)
def test_mtp_metadata_batches_host_accepted_counts(
    num_contexts: int,
    is_cuda_graph: bool,
    has_host_cache: bool,
) -> None:
    """Check host KV accounting without per-request scalar reads.

    CPU tensors stand in for device buffers so this regression can run in the
    CPU stage. The strided counts include an inactive trailing slot.
    """
    counts = [4, 4, 1, 2, 4, 99]
    counts_storage = torch.empty(12, dtype=torch.int32)
    counts_storage[::2] = torch.tensor(counts, dtype=torch.int32)
    counts_storage[1::2] = -99
    accepted_counts = counts_storage[::2]
    seq_lens = torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.int32)
    kv_lens = torch.tensor([10, 20, 2, 8, 10, 60], dtype=torch.int32)
    host_cache = SimpleNamespace(num_cached_tokens_per_seq=[10, 20, 30, 40, 50, 60])
    metadata = SimpleNamespace(
        num_seqs=5,
        num_contexts=num_contexts,
        is_cuda_graph=is_cuda_graph,
        _seq_lens=seq_lens.clone(),
        _seq_lens_cuda=seq_lens.clone(),
        kv_lens_cuda=kv_lens.clone(),
        kv_cache_params=host_cache if has_host_cache else None,
        on_update=Mock(),
        on_update_kv_lens=Mock(),
        fp4_mla_state=None,
    )
    worker = Mock()
    spec_metadata = SimpleNamespace(runtime_draft_len=3)

    with patch.object(
        torch.Tensor,
        "item",
        side_effect=AssertionError("Accepted counts must be read together"),
    ):
        MTPWorker.change_attn_metadata(worker, accepted_counts, metadata, spec_metadata)

    expected_seq_lens = seq_lens.clone()
    expected_seq_lens[num_contexts:5] -= 1
    expected_kv_lens = kv_lens.clone()
    expected_host_cache = [10, 20, 30, 40, 50, 60]
    for index in range(num_contexts, 5):
        rejected = 4 - counts[index]
        expected_kv_lens[index] = max(3, int(kv_lens[index]) - rejected)
        if has_host_cache and not is_cuda_graph:
            expected_host_cache[index] -= rejected

    torch.testing.assert_close(metadata._seq_lens, expected_seq_lens, rtol=0, atol=0)
    torch.testing.assert_close(metadata._seq_lens_cuda, expected_seq_lens, rtol=0, atol=0)
    torch.testing.assert_close(metadata.kv_lens_cuda, expected_kv_lens, rtol=0, atol=0)
    assert host_cache.num_cached_tokens_per_seq == expected_host_cache
    assert accepted_counts.tolist() == counts
    worker._prepare_attn_metadata_for_spec_dec.assert_called_once_with(metadata)
    metadata.on_update.assert_called_once_with()
    metadata.on_update_kv_lens.assert_called_once_with()
