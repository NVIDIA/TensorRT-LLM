# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the five/six-request native indexer schedule across live graph updates."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.paged_mqa_schedule import (
    warp_paged_mqa_schedule_into,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.attention import (
    verify_index_schedule,
)


@pytest.mark.parametrize("num_seqs", [5, 6])
def test_native_narrow_verify_index_schedule(num_seqs: int):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    if torch.cuda.get_device_properties(0).multi_processor_count != 152:
        pytest.skip("requires the full GB300 score grid")
    lengths = torch.zeros(num_seqs, device="cuda", dtype=torch.int32)
    schedule = torch.empty((153, 2), device="cuda", dtype=torch.int32)
    metadata = SimpleNamespace(
        num_contexts=0,
        num_seqs=num_seqs,
        num_sms=152,
        use_cute_dsl_paged_mqa_logits=True,
        is_ragged_verify=False,
        dsl_kernel_atoms=1,
        dsl_expand_factor=1,
        _indexer_compress_ratio=1,
        gen_indexer_kv_lens_cuda_runtime=lengths,
        scheduler_metadata_buffer=schedule,
    )
    verify_index_schedule.refresh_long_verify_schedule(metadata)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        verify_index_schedule.refresh_long_verify_schedule(metadata)
    cases = (
        ([0, 1, 255, 256, 524287] + [0] * (num_seqs - 5)),
        ([524288, 0, 0, 240000, 0] + [128] * (num_seqs - 5)),
        ([0] * num_seqs),
    )
    for values in cases:
        lengths.copy_(torch.tensor(values, dtype=torch.int32))
        graph.replay()
        active = 120 if max(values) >= 524288 else 152
        reference = torch.empty((active + 1, 2), device="cuda", dtype=torch.int32)
        warp_paged_mqa_schedule_into(lengths[:, None], active, reference)
        assert torch.equal(schedule[: active + 1], reference)
        assert torch.equal(schedule[active + 1 :], reference[-1].expand(152 - active, -1))

    for field, value in (
        ("num_contexts", 1),
        ("num_seqs", 4),
        ("is_ragged_verify", True),
        ("dsl_expand_factor", 2),
        ("dsl_kernel_atoms", 2),
        ("use_cute_dsl_paged_mqa_logits", False),
    ):
        previous = getattr(metadata, field)
        setattr(metadata, field, value)
        schedule.fill_(-7)
        verify_index_schedule.refresh_long_verify_schedule(metadata)
        assert bool((schedule == -7).all())
        setattr(metadata, field, previous)
