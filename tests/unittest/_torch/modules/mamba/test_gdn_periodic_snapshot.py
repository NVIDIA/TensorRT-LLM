# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Periodic GDN states and resumed scans against independent context iterations."""

import pytest
import torch

from tensorrt_llm._torch.modules.fla.periodic_snapshot import (
    PeriodicSnapshotBatch,
    PeriodicSnapshotEntry,
)
from tensorrt_llm._torch.modules.mamba import gdn_mixer
from tensorrt_llm._torch.modules.mamba.causal_conv1d import causal_conv1d_fn

_GdnInputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs one CUDA GPU")


@pytest.fixture
def periodic() -> PeriodicSnapshotBatch:
    if not gdn_mixer._use_flashinfer_gdn_prefill():
        pytest.skip("periodic GDN snapshots require the FlashInfer prefill backend")
    entry = PeriodicSnapshotEntry(start=128, end=273, points=(192, 256))
    cu_seqlens = tuple(
        torch.tensor([0, length], dtype=torch.int64, device="cuda") for length in (64, 64, 17)
    )
    return PeriodicSnapshotBatch(entry=entry, cu_seqlens=cu_seqlens, live_slot=2)


def _inputs(length: int) -> _GdnInputs:
    torch.manual_seed(2137)
    shape = (1, length, 2, 128)
    query, key = (
        torch.nn.functional.normalize(torch.randn(shape, device="cuda"), dim=-1).bfloat16()
        for _ in range(2)
    )
    value = (torch.randn(1, length, 4, 128, device="cuda") * 0.1).bfloat16()
    gate = torch.exp(-torch.rand(1, length, 4, device="cuda") * 0.05)
    beta = torch.rand(1, length, 4, device="cuda")
    return query, key, value, gate, beta


def _reference_scan(
    inputs: _GdnInputs, initial: torch.Tensor, begin: int, end: int
) -> tuple[torch.Tensor, torch.Tensor]:
    query, key, value, gate, beta = inputs
    output, state = gdn_mixer.chunk_gated_delta_rule(
        q=query[:, begin:end],
        k=key[:, begin:end],
        v=value[:, begin:end],
        g=gate[:, begin:end],
        beta=beta[:, begin:end],
        initial_state=initial.unsqueeze(0),
        output_final_state=True,
        cu_seqlens=torch.tensor([0, end - begin], dtype=torch.int64, device="cuda"),
        head_first=False,
        use_qk_l2norm_in_kernel=False,
        use_cp=gdn_mixer._gdn_prefill_use_cp(end - begin),
        g_is_linear=True,
    )
    return output, state[0].to(initial.dtype)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_periodic_scan_matches_stored_state_iterations(
    periodic: PeriodicSnapshotBatch, state_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each checkpoint includes the cache dtype round-trip before the next segment reads it."""
    length = periodic.entry.end - periodic.entry.start
    inputs = _inputs(length)
    pool = (torch.randn(4, 4, 128, 128, device="cuda") * 0.02).to(state_dtype)
    initial_pool = pool.clone()
    stage = torch.full((3, 4, 128, 128), 9.0, device="cuda", dtype=state_dtype)
    reference_state = pool[periodic.live_slot].clone()
    reference_outputs = []
    reference_checkpoints = []
    begin = 0
    for point in (*periodic.entry.points, periodic.entry.end):
        end = point - periodic.entry.start
        result, reference_state = _reference_scan(inputs, reference_state, begin, end)
        reference_outputs.append(result)
        reference_checkpoints.append(reference_state.clone())
        begin = end

    segment_lengths = []
    ordinary_policy = gdn_mixer._gdn_prefill_use_cp

    def record_policy(length: int) -> bool | str:
        segment_lengths.append(length)
        return ordinary_policy(length)

    monkeypatch.setattr(gdn_mixer, "_gdn_prefill_use_cp", record_policy)
    supplied_output = torch.empty_like(inputs[2]) if state_dtype == torch.bfloat16 else None
    actual = gdn_mixer._periodic_snapshot_prefill_core(
        *inputs,
        pool,
        torch.tensor([periodic.live_slot], device="cuda", dtype=torch.int32),
        periodic,
        stage,
        supplied_output,
        g_is_linear=True,
    )
    assert segment_lengths == [64, 64, 17]
    if supplied_output is not None:
        assert actual.data_ptr() == supplied_output.data_ptr()
    torch.testing.assert_close(actual, torch.cat(reference_outputs, dim=1), atol=0.001, rtol=0.016)
    torch.testing.assert_close(pool[periodic.live_slot], reference_state, atol=0.001, rtol=0.016)
    assert stage.dtype == state_dtype
    for row, point in enumerate(periodic.entry.points):
        torch.testing.assert_close(stage[row], reference_checkpoints[row], atol=0.001, rtol=0.016)
        offset = point - periodic.entry.start
        resumed, resumed_state = _reference_scan(inputs, stage[row], offset, offset + 1)
        expected, expected_state = _reference_scan(
            inputs, reference_checkpoints[row], offset, offset + 1
        )
        torch.testing.assert_close(resumed, expected, atol=0.001, rtol=0.016)
        torch.testing.assert_close(resumed_state, expected_state, atol=0.001, rtol=0.016)
    torch.testing.assert_close(pool[[0, 1, 3]], initial_pool[[0, 1, 3]], atol=0, rtol=0)
    torch.testing.assert_close(
        stage[periodic.entry.final_row], torch.full_like(stage[0], 9), atol=0, rtol=0
    )


def test_periodic_conv_histories_match_independent_chunks(periodic: PeriodicSnapshotBatch) -> None:
    """Raw histories are saved before the convolution can modify its input storage."""
    torch.manual_seed(910)
    length = periodic.entry.end - periodic.entry.start
    raw = torch.randn(length, 32, device="cuda", dtype=torch.bfloat16)
    initial_raw = raw.clone()
    conv_pool = torch.randn(4, 32, 3, device="cuda", dtype=torch.bfloat16)
    initial_pool = conv_pool.clone()
    stage = torch.full((3, 32, 3), 9.0, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(32, 4, device="cuda", dtype=torch.bfloat16)
    gdn_mixer._periodic_snapshot_conv_states(raw, periodic, stage)
    raw.zero_()
    begin = 0
    for row, point in enumerate(periodic.entry.points):
        end = point - periodic.entry.start
        causal_conv1d_fn(
            initial_raw[begin:end].T.contiguous(),
            weight,
            None,
            activation="silu",
            conv_states=conv_pool,
            has_initial_state=torch.ones(1, dtype=torch.bool, device="cuda"),
            cache_indices=torch.tensor([periodic.live_slot], dtype=torch.int32, device="cuda"),
            query_start_loc=torch.tensor([0, end - begin], dtype=torch.int32, device="cuda"),
        )
        torch.testing.assert_close(stage[row], conv_pool[periodic.live_slot], atol=0, rtol=0)
        begin = end
    torch.testing.assert_close(conv_pool[[0, 1, 3]], initial_pool[[0, 1, 3]], atol=0, rtol=0)
    torch.testing.assert_close(
        stage[periodic.entry.final_row], torch.full_like(stage[0], 9), atol=0, rtol=0
    )
