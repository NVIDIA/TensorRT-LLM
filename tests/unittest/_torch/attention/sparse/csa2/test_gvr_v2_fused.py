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
"""SM100 and SM103 tests for the native five-stage GVR V2 fused prefill Top-512 kernel."""

from __future__ import annotations

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not (IS_CUTLASS_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() in (100, 103)),
    reason="Native GVR V2 fused prefill requires SM100 or SM103 with CuTe DSL",
)


@pytest.fixture(autouse=True)
def _clean_gvr_cache():
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import clear_cache

    clear_cache()
    yield
    clear_cache()


def _exact_inputs(rows: int, keys: int, seed: int) -> tuple[torch.Tensor, ...]:
    """Construct exactly representable MXFP4 inputs for deterministic Top-512 checks."""
    rng = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.full((rows, 32, 64), 0x22, device="cuda", dtype=torch.int8)
    qs = torch.full((rows, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    w = torch.full((rows, 32), 1 / 4096, device="cuda", dtype=torch.float32)
    k = torch.randint(0, 2, (keys, 64), device="cuda", dtype=torch.int8, generator=rng) * 0x22
    ks = torch.full((keys,), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    ends = keys - (rows - torch.arange(rows, device="cuda", dtype=torch.int32)) // 2
    if rows >= 4:
        ends[:4] = torch.tensor([0, 1, 511, 512], device="cuda", dtype=torch.int32)
    return q, qs, w, k, ks, ends


def _check_exact_output(ids: torch.Tensor, args: tuple[torch.Tensor, ...]) -> None:
    k, ends = args[3], args[5]
    assert ids.shape == (len(ends), 512) and ids.dtype == torch.int32
    scores = (k != 0).sum(dim=1).float() / 64
    mask = torch.arange(len(k), device="cuda")[None, :] >= ends[:, None]
    ref = scores.expand(len(ends), -1).masked_fill(mask, -torch.inf).topk(512).values
    selected = scores[ids.long().clamp_min(0)].masked_fill(ids < 0, -torch.inf)
    ordered = ids.sort(dim=1).values
    assert ((ids >= -1) & (ids < ends[:, None])).all()
    assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
    torch.testing.assert_close((ids >= 0).sum(1).int(), ends.clamp_max(512))
    torch.testing.assert_close(selected.sort(descending=True).values, ref, atol=0, rtol=0)


def _decode_e2m1_nibbles(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=packed.device,
        dtype=torch.float32,
    )
    u8 = packed.view(torch.uint8)
    lo = lut[(u8 & 0x0F).long()]
    hi = lut[(u8 >> 4).long()]
    return torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def _decode_ue8m0_scales(words: torch.Tensor) -> torch.Tensor:
    u8 = words.contiguous().view(torch.uint8)
    scales = torch.ldexp(torch.ones_like(u8, dtype=torch.float32), u8.to(torch.int32) - 127)
    return scales.masked_fill(u8 == 255, torch.nan)


def _reference_four_chain_scores(
    q: torch.Tensor,
    qs: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    ks: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 4-chain FP32 MQA scores matching tcgen05 + Stage-3 reduction order."""
    q_f = _decode_e2m1_nibbles(q).reshape(-1, 32, 4, 32)
    qs_f = _decode_ue8m0_scales(qs).reshape(-1, 32, 4, 1)
    q_scaled = (q_f * qs_f).reshape(-1, 32, 128)
    k_f = _decode_e2m1_nibbles(k).reshape(-1, 4, 32)
    ks_f = _decode_ue8m0_scales(ks).reshape(-1, 4, 1)
    k_scaled = (k_f * ks_f).reshape(-1, 128)
    # Match verify_refine.py's 4-chain accumulation over heads h=4*i+c (i=0..7, c=0..3).
    dots = torch.einsum("qhd,kd->qhk", q_scaled, k_scaled).relu()
    chains = torch.zeros_like(dots[:, :4])
    for h in range(0, 32, 4):
        chains = torch.addcmul(chains, dots[:, h : h + 4], w[:, h : h + 4, None])
    c0, c1, c2, c3 = chains.unbind(1)
    return (c0 + c2) + (c1 + c3)


def _pack_tau16(row_tau16: list[int], qb_alloc: int, device: torch.device) -> torch.Tensor:
    packed = torch.zeros((qb_alloc, 4), dtype=torch.int64, device=device)
    for row, bits in enumerate(row_tau16):
        qb, q_i = divmod(row, 7)
        word = q_i >> 1
        shift = (q_i & 1) * 16
        packed[qb, word] |= (bits & 0xFFFF) << shift
    return packed.to(torch.int32)


@pytest.mark.parametrize(
    ("rows", "keys"),
    [
        (49, 16639),
        (52, 8192),
        (2048, 16384),
        (8192, 16384),
        (97, 98304),
        (61, 393217),
    ],
)
def test_gvr_v2_fused_exact_shapes(rows: int, keys: int) -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill_topk

    args = _exact_inputs(rows, keys, seed=73)
    _check_exact_output(prefill_topk(*args), args)


def test_gvr_v2_fused_device_support() -> None:
    """Keep model dispatch on SM103 and reject unsupported GPUs before kernel launch."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill

    args = _exact_inputs(1, 8192, seed=17)
    device = args[0].device
    assert prefill.supports_device(device) == (get_sm_version() == 103)
    with (
        patch.object(torch.cuda, "current_device", side_effect=[0, 1, 1, 0]),
        patch.object(
            torch.cuda, "get_device_capability", side_effect=lambda d: (10, 3 - 3 * d.index)
        ),
    ):
        prefill._device_capability.cache_clear()
        try:
            assert [prefill.supports_device(torch.device("cuda")) for _ in range(4)] == [
                True,
                False,
                False,
                True,
            ]
        finally:
            prefill._device_capability.cache_clear()
    for capability in ((9, 0), (12, 0)):
        with patch.object(prefill, "_device_capability", return_value=capability):
            assert not prefill.supports_device(device)
            for entry in (prefill.prefill_topk, prefill.make):
                with pytest.raises(ValueError, match="SM100 or SM103"):
                    entry(*args)


@pytest.mark.parametrize("wide_scales", [False, True])
def test_gvr_v2_fused_four_chain_random_mxfp4_parity(wide_scales: bool) -> None:
    """Verify exact 0-ULP selected-score match on random MXFP4 queries, keys, and scales."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import make

    rows, keys = 32, 16384
    rng = torch.Generator(device="cuda").manual_seed(2026)
    q = torch.randint(0, 256, (rows, 32, 64), device="cuda", dtype=torch.uint8, generator=rng).view(
        torch.int8
    )
    k = torch.randint(0, 256, (keys, 64), device="cuda", dtype=torch.uint8, generator=rng).view(
        torch.int8
    )
    low, high = (123, 132) if wide_scales else (126, 129)
    qs = torch.randint(low, high, (rows, 32, 4), device="cuda", dtype=torch.uint8, generator=rng)
    qs = qs.contiguous().view(torch.int32).reshape(rows, 32)
    ks = torch.randint(low, high, (keys, 4), device="cuda", dtype=torch.uint8, generator=rng)
    ks = ks.contiguous().view(torch.int32).reshape(keys)
    w = torch.randn((rows, 32), device="cuda", dtype=torch.float32, generator=rng).abs() * 0.125
    if not wide_scales:
        w.mul_(0.0625)
    ends = torch.linspace(512, keys, rows, device="cuda").to(torch.int32)
    ends[0] = 0
    ends[1] = 257

    handle = make(q, qs, w, k, ks, ends)
    ids = handle()
    if not wide_scales:
        # Ensure the parity check exercises streaming and refinement on nontrivial rows.
        assert not handle.pipeline.row_bad[:rows].any()
        assert handle.recovery_queue[0].item() < rows - 2
    scores = _reference_four_chain_scores(q, qs, w, k, ks)
    _check_visible_topk(ids, scores, ends)


def _check_visible_topk(ids: torch.Tensor, scores: torch.Tensor, ends: torch.Tensor) -> None:
    """Only visible keys participate. NaNs rank below -Inf and padding is never a key."""
    assert ids.shape == (len(ends), 512) and ids.dtype == torch.int32
    assert ((ids >= -1) & (ids < ends[:, None])).all()
    # Widen before nan_to_num maps +/-Inf to finite extremes, leaving -Inf for NaN.
    ranks = scores.double().nan_to_num(nan=-torch.inf)
    for row, end in enumerate(ends.tolist()):
        picked = ids[row, ids[row] >= 0].long()
        count = min(end, 512)
        assert picked.numel() == picked.unique().numel() == count
        expected = ranks[row, :end].topk(count).values
        selected = ranks[row, picked].sort(descending=True).values
        torch.testing.assert_close(selected, expected, atol=0, rtol=0)


def test_gvr_v2_fused_nonfinite_scores() -> None:
    """Standalone recovery must prefer -Inf to NaN while permitting any NaN tie."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill_topk

    q, qs, w, k, ks, ends = _exact_inputs(3, 8192, seed=17)
    q.zero_()
    k.zero_()
    w.zero_()
    ends[0], ends[1:] = 17, 513
    k[510, 0], k[511, 1], k[512, 2] = 0x22, 0x22, 0x22
    q[1, 24:26, 2] = 0x22
    q[2, 24, 1:3], q[2, 25, :3] = 0x22, 0x22
    w[:, 24], w[:, 25] = 2.0**127, -(2.0**127)
    scores = _reference_four_chain_scores(q, qs, w, k, ks)
    assert (scores[1, :512] == 0).all() and scores[1, 512].isnan()
    assert (scores[2, :510] == 0).all() and scores[2, 510].isneginf()
    assert scores[2, 511:513].isnan().all()
    ids = prefill_topk(q, qs, w, k, ks, ends)
    _check_visible_topk(ids, scores, ends)


def test_gvr_v2_fused_packed_relu24() -> None:
    """Compare the reserved workspace with the packed indexer's DeepGEMM epilogue."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill
    from tensorrt_llm.deep_gemm import fp8_fp4_mqa_logits

    q, qs, w, k, ks, ends = _exact_inputs(4, 8192, seed=17)
    q.zero_()
    k.zero_()
    w.zero_()
    ends.fill_(513)
    k[:511, 0], k[511, 1], k[512, 2] = 0x02, 0x02, 0x02
    q[:, 25, 0], q[:, 26, 2] = 0x02, 0x02
    w[:, 25], w[:, 26] = 16, 8
    scales = qs.view(torch.uint8).view(len(q), 32, 4)
    # Head 0 loses its low bit when halved. Head 24 cancels the remaining term.
    q[0, 0, 1], q[0, 24, 1] = 0x02, 0x02
    scales[0, 0, 0], scales[0, 24, 0] = 227, 227
    w[0, 0], w[0, 24] = 2.0**-126 + 2.0**-149, -(2.0**-126)
    w[0, 26] = 2.0**-50
    # The ALU heads use fmaxf(NaN, 0). Other heads still determine the ranking.
    q[1, 24, 1], scales[1, 24, 0], w[1, 24] = 0x02, 255, 1
    # Halving is unsafe here even though the dot bound alone would pass.
    q[2, 0, 1], w[2, 0] = 0x02, 2.0**-126 + 2.0**-149
    w[2, 25], w[2, 26] = 2, 1
    # Doubling 2**127 overflows before multiplying by the half weight.
    q[3, 0, 1], scales[3, 0, 0], w[3, 0] = 0x02, 254, 2.0**-125
    scores = fp8_fp4_mqa_logits(
        (q, qs),
        (k, ks),
        w,
        torch.zeros_like(ends),
        ends,
        clean_logits=False,
        max_seqlen_k=len(k),
    )
    assert scores[0, 511:513].tolist() == [0, 2.0**-50]
    assert scores[1, 511:513].tolist() == [0, 8]
    assert scores[3, 511].isposinf()
    args = (q, qs, w, k, ks, ends)
    # Use the same geometry in both modes to exercise the compiled-kernel cache.
    direct = prefill.prefill_topk(*args)
    assert (direct[0] == 511).any() and (direct[3] == 512).any()
    workspace = prefill.PrefillWorkspace(q.device, 8)
    ids = workspace.try_topk(*args)
    assert ids is not None and workspace.pool.row_bad[:4].all()
    _check_visible_topk(ids, scores, ends)


def test_gvr_v2_fused_sample_boundary() -> None:
    """Exercise both sides of the CTA-wide short-prefix and sampling decisions."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill_topk

    args = _exact_inputs(7, 8192, seed=73)
    for end in (0, 512, 513, 2048, 2049):
        args[-1].fill_(end)
        _check_exact_output(prefill_topk(*args), args)
    args[-1].copy_(torch.tensor([0, 512, 513, 513, 2047, 2048, 2049], device="cuda"))
    _check_exact_output(prefill_topk(*args), args)


def test_gvr_v2_fused_cutoff_ties_and_short_rows() -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill_topk

    rows, keys = 16, 16384
    q = torch.full((rows, 32, 64), 0x22, device="cuda", dtype=torch.int8)
    qs = torch.full((rows, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    w = torch.full((rows, 32), 1 / 4096, device="cuda", dtype=torch.float32)
    ks = torch.full((keys,), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    ends = torch.full((rows,), keys, device="cuda", dtype=torch.int32)
    ends[:6] = torch.tensor([0, 1, 17, 511, 512, 513], device="cuda", dtype=torch.int32)

    k = torch.zeros((keys, 64), device="cuda", dtype=torch.int8)
    k[:500, :4] = 0x22
    k[500:1500, :2] = 0x22
    args = (q, qs, w, k, ks, ends)
    _check_exact_output(prefill_topk(*args), args)

    k_all_tied = torch.full((keys, 64), 0x22, device="cuda", dtype=torch.int8)
    args_tied = (q, qs, w, k_all_tied, ks, ends)
    _check_exact_output(prefill_topk(*args_tied), args_tied)


def test_gvr_v2_fused_eager_and_external_capture() -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import (
        clear_cache,
        graph_stats,
        make,
        prefill_topk,
    )
    from tensorrt_llm._torch.nccl_window_graph import defer_capture_gc

    for stage in range(3):
        args = _exact_inputs(49 + stage, 65537 + stage, seed=31 + stage)
        refs = [weakref.ref(arg) for arg in args]
        args[2].requires_grad_()
        with torch.inference_mode(stage == 0):
            ids = prefill_topk(*args)
        _check_exact_output(ids, args)
        del args
        assert all(ref() is None for ref in refs), "A cached plan retained an input tensor"
        assert graph_stats()["last_mode"] == "eager"
    stats = graph_stats()
    assert stats["hits"] == 2 and stats["plans"] == 1
    assert stats["eager"] == 3 and stats["captures"] == stats["replays"] == 0
    clear_cache()

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        args = _exact_inputs(73, 65543, seed=47)
        handle = make(*args)
        for _ in range(2):
            _check_exact_output(handle(), args)
            assert handle.last_mode == "eager"
        outer = torch.cuda.CUDAGraph()
        # An unrelated graph finalizer can invalidate the caller's capture.
        with defer_capture_gc():
            outer.capture_begin(capture_error_mode="thread_local")
            try:
                ids = handle()
            finally:
                outer.capture_end()
        assert handle.last_mode == "external"
        clear_cache()
        for seed in (55, 56):
            args[3].copy_(_exact_inputs(73, 65543, seed)[3])
            outer.replay()
            _check_exact_output(ids, args)
        del outer
        _check_exact_output(handle(), args)
        assert graph_stats()["last_mode"] == "none"
    with pytest.raises(RuntimeError, match="stream"):
        handle()


def test_gvr_v2_fused_minimum_and_finite_high_scores() -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import (
        clear_cache,
        prefill_topk,
    )

    data = _exact_inputs(8, 8192, seed=37)
    args = tuple(x if i in (3, 4) else x[-1:] for i, x in enumerate(data))
    for end in (0, 1, 511, 512, 513, 8192):
        args[-1].fill_(end)
        _check_exact_output(prefill_topk(*args), args)
    clear_cache()

    keys = 65533
    generator = torch.Generator(device="cuda").manual_seed(321)
    for qs_byte, ks_byte in ((127, 127), (247, 127), (127, 247), (187, 187), (143, 143)):
        ids = torch.randperm(keys, device="cuda", generator=generator)
        q = torch.full((16, 32, 64), 0x22, device="cuda", dtype=torch.int8)
        k = torch.zeros((keys, 64), device="cuda", dtype=torch.int8)
        k[ids[:512]] = 0x33
        k[ids[512:1024]] = 0x22
        qs = torch.full((16, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
        qs.view(torch.uint8)[:, :4].fill_(qs_byte)
        ks = torch.empty(keys, device="cuda", dtype=torch.int32)
        ks.view(torch.uint8).fill_(ks_byte)
        w = torch.zeros((16, 32), device="cuda", dtype=torch.float32)
        w[:, 0] = 2.0**-12
        if qs_byte == 143:
            w[5, 0] = 2.0**-149
        ends = torch.full((16,), keys, device="cuda", dtype=torch.int32)
        got = prefill_topk(q, qs, w, k, ks, ends)
        expected = ids[:512].int().sort().values.expand(16, -1)
        assert torch.equal(got.sort(1).values, expected), (qs_byte, ks_byte)


def test_gvr_v2_fused_forced_recovery_rounding() -> None:
    """The last two keys swap rank under either serial addition or adjacent pairings."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import make

    q, qs, w, k, ks, ends = _exact_inputs(2, 8192, seed=17)
    q.zero_()
    q[0, 0, 0], q[0, 1, 0], q[0, 2, 1], q[0, 3, 1] = 0x02, 0x20, 0x02, 0x20
    q[1].copy_(q[0])
    w.zero_()
    w[0, 0], w[0, 1:4] = 2**24, 1
    w[1].copy_(w[0] * (2.0**-24))
    k.zero_()
    k[:511, 0] = 0x04
    k[511:513, 0] = 0x32
    k[511, 1], k[512, 1] = 0x05, 0x52
    ends.fill_(len(k))
    scores = _reference_four_chain_scores(q, qs, w, k, ks)
    assert scores[0, 511:513].tolist() == [16777222, 16777220]
    handle = make(q, qs, w, k, ks, ends)
    # Only the scaled row refines the 513 nonzero keys. The large weights force recovery.
    pipeline = handle.pipeline
    sample = pipeline.sample

    def sample_with_cutoff(cs):
        sample(cs)
        pipeline.w_meta[0, 112] = 0x38000000  # FP16 threshold 0.5 for row one.

    with patch.object(pipeline, "sample", sample_with_cutoff):
        ids = handle()
    assert handle.recovery_queue[:2].tolist() == [1, 0]
    expected = torch.arange(512, dtype=torch.int32, device=q.device).expand(2, -1)
    assert torch.equal(ids.sort(dim=1).values, expected)


def test_gvr_v2_fused_bound_weight_strides() -> None:
    """Rebind one allocation as two distinct weight matrices and check each selection."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import make

    q, qs, w, k, ks, ends = _exact_inputs(32, 8192, seed=42)
    q.zero_()
    q[:, 0, 0], q[:, 1, 0] = 0x02, 0x20
    w.zero_()
    w[0, 0], w[0, 1], w[1, 0] = 1, 2, 0.5
    k.zero_()
    k[:512, 0], k[512:1024, 0] = 0x02, 0x20
    ends.fill_(len(k))
    z = torch.complex(torch.zeros_like(w), w)
    for weights in (w.T, w, w.T, z.imag, z.conj().imag, z.imag):
        handle = make(q, qs, weights, k, ks, ends)
        ids = handle()
        scores = _reference_four_chain_scores(q, qs, weights, k, ks)
        selected = scores.gather(1, ids.long())
        torch.testing.assert_close(
            selected.sort(descending=True).values, scores.topk(512).values, atol=0, rtol=0
        )
        plan = weakref.ref(handle.pipeline)
        del handle
        assert plan() is None

    # Binding pins view metadata. In-place changes to the view must not redirect a live
    # handle or a new handle bound to the same address.
    source = w.T
    bound = make(q, qs, source, k, ks, ends)
    source.transpose_(0, 1)
    fresh = make(q, qs, w.T, k, ks, ends)
    transposed_scores = _reference_four_chain_scores(q, qs, w.T, k, ks)
    _check_visible_topk(bound(), transposed_scores, ends)
    _check_visible_topk(fresh(), transposed_scores, ends)

    flipped = z.conj().imag
    handle = make(q, qs, flipped, k, ks, ends)
    for _ in range(3):
        z.imag.neg_()
        ids = handle()
        scores = _reference_four_chain_scores(q, qs, flipped, k, ks)
        _check_visible_topk(ids, scores, ends)


@pytest.mark.parametrize("keys", [65536, 524288])
def test_gvr_v2_fused_forced_recovery(keys: int) -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import make

    rows = 16
    args = _exact_inputs(rows, keys, seed=83)
    handle = make(*args)
    pipeline = handle.pipeline
    sample, stream_filter = pipeline.sample, pipeline.stream_filter
    qb_alloc = pipeline.w_meta.shape[0]
    num_banks = pipeline.num_banks
    span = pipeline.span
    tau_slice = pipeline.w_meta[:, 112:116]
    bank_headers = pipeline.cand_banks[:rows, :num_banks]
    forced = torch.empty_like(tau_slice)
    before = torch.empty_like(bank_headers)

    def sample_and_override(cs):
        sample(cs)
        tau_slice.copy_(forced)

    def filter_and_snapshot(cs):
        stream_filter(cs)
        before.copy_(bank_headers)

    pipeline.sample = sample_and_override
    pipeline.stream_filter = filter_and_snapshot
    try:
        hi_f16 = 0x7BFF
        lo_f16 = 0xFBFF
        for phase in ("underflow", "overflow", "mixed", "empty", "mixed"):
            row_tau = [hi_f16 if phase == "underflow" else lo_f16] * rows
            ends = args[5]
            ends[4:] = keys
            if phase == "mixed":
                ends[4:8] = 513
                for r in range(8, 12):
                    row_tau[r] = hi_f16
            elif phase == "empty":
                ends[4:] = 512
            forced.copy_(_pack_tau16(row_tau, qb_alloc, tau_slice.device))
            ids = handle()
            _check_exact_output(ids, args)
            queue = handle.recovery_queue
            tasks = int(queue[0].item())
            if phase == "empty":
                expected: list[int] = []
            elif phase == "mixed":
                expected = list(range(8, 16))
            else:
                expected = list(range(4, 16))
            assert sorted(queue[1 : tasks + 1].tolist()) == expected, (keys, phase, tasks)
            row_totals = before.sum(dim=1)
            row_overflow = (before > span).any(dim=1)
            if phase == "underflow":
                assert (row_totals[4:] == 0).all()
            elif phase == "overflow":
                assert row_overflow[4:].all()
            elif phase == "mixed":
                assert (row_totals[4:8] == 513).all() and not row_overflow[4:8].any()
                assert (row_totals[8:12] == 0).all()
                assert row_overflow[12:].all()
    finally:
        del pipeline.sample, pipeline.stream_filter


def test_gvr_v2_fused_reserved_workspace() -> None:
    """A forward stream can use the load-time arena without growing the direct-call cache."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill

    workspace = prefill.PrefillWorkspace(torch.device("cuda"), 32)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        previous = prefill.graph_stats()["plans"]
        args = _exact_inputs(32, 8192, seed=67)
        ids = workspace.try_topk(*args)
        assert ids is not None
        _check_exact_output(ids, args)
        assert workspace.try_topk(*_exact_inputs(33, 8192, seed=67)) is None
        assert prefill.graph_stats()["plans"] == previous

        def other_worker() -> torch.Tensor | None:
            with torch.cuda.device(stream.device), torch.cuda.stream(stream):
                return workspace.try_topk(*args)

        with ThreadPoolExecutor(max_workers=1) as executor:
            assert executor.submit(other_worker).result() is None
    assert workspace.try_topk(*_exact_inputs(32, 8192, seed=67)) is None
    assert workspace.pool.capacity == 32


@pytest.mark.parametrize("enabled", [True, False])
def test_gvr_v2_fused_workspace_private_graph(enabled: bool) -> None:
    """Evict the staged plan while keeping its graph and fixed buffer addresses alive."""
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill

    with patch.object(prefill, "_USE_GRAPH", enabled), patch.object(prefill, "_MAX_PLANS", 1):
        workspace = prefill.PrefillWorkspace(torch.device("cuda"), 32, max_keys=8448)

        def check(keys: int, seed: int, expected: str) -> None:
            args = _exact_inputs(32, keys, seed)
            ids = workspace.try_topk(*args)
            assert ids is not None
            _check_exact_output(ids, args)
            cache = workspace._cache
            assert cache is not None and len(cache.plans) == 1
            assert cache.execution.last_mode == (expected if enabled else "eager")

        # Different logical widths share the 8448-key graph, including after eviction.
        check(8193, 31, "warm")
        check(8194, 32, "capture")
        check(8195, 33, "replay")
        check(8192, 34, "eager")
        check(8192, 35, "eager")
        check(8196, 36, "replay")
        assert workspace._cache is not None and workspace._cache.evictions == 2
        assert len(workspace.pool.graphs or {}) == int(enabled)


def test_gvr_v2_fused_logical_key_limit() -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill

    workspace = prefill.PrefillWorkspace(torch.device("cuda"), 8, max_keys=131073)
    assert len(workspace.pool.inputs[3]) == len(workspace.pool.inputs[4]) == 131328
    assert workspace.try_topk(*_exact_inputs(3, 131074, seed=71)) is None
    assert workspace._cache is None
    with torch.cuda.stream(torch.cuda.Stream()):
        args = _exact_inputs(3, 131073, seed=72)
        ids = workspace.try_topk(*args)
        assert ids is not None
        _check_exact_output(ids, args)


def test_gvr_v2_fused_worker_exit() -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import prefill

    device = torch.cuda.current_device()

    def worker() -> weakref.ReferenceType:
        with torch.cuda.device(device):
            args = _exact_inputs(9, 8192, seed=37)
            handle = prefill.make(*args)
            for _ in range(2):
                _check_exact_output(handle(), args)
                _check_exact_output(prefill.prefill_topk(*args), args)
            cache = prefill._cache(torch.cuda.current_stream())
            assert cache.execution.calls["eager"] == 4
            return weakref.ref(cache.pool)

    with ThreadPoolExecutor(max_workers=1) as executor:
        pool = executor.submit(worker).result()
        assert pool() is not None
    assert pool() is None


def test_gvr_v2_fused_lifetime_and_concurrent_streams() -> None:
    from tensorrt_llm._torch.attention.kernels.blackwell.gvr_v2_fused import (
        clear_cache,
        graph_stats,
        make,
        prefill,
        prefill_topk,
    )

    with patch.object(prefill, "_MAX_PLANS", 2):
        args = _exact_inputs(33, 65536, seed=13)
        handle = make(*args)
        handle()
        handle()
        ref = weakref.ref(handle.pipeline)
        for rows in (41, 57, 73, 513):
            prefill_topk(*_exact_inputs(rows, 65536, seed=rows))
            assert graph_stats()["plans"] <= 2
        assert graph_stats()["evictions"] == 3
        _check_exact_output(handle(), args)
        clear_cache()
        args[3].copy_(_exact_inputs(33, 65536, seed=76)[3])
        _check_exact_output(handle(), args)
        assert graph_stats()["plans"] == 0
        del handle
        assert ref() is None

    device = torch.cuda.current_device()
    for shared in (False, True):
        left = torch.cuda.Stream()
        right = left if shared else torch.cuda.Stream()
        barrier = threading.Barrier(2, timeout=120)

        def worker(stream: torch.cuda.Stream, seed: int) -> int:
            with torch.cuda.device(device), torch.cuda.stream(stream):
                local_args = _exact_inputs(33, 65536, seed=seed)
                local_handle = make(*local_args)
                for i in range(4):
                    local_args[3].copy_(_exact_inputs(33, 65536, seed=seed + i)[3])
                    barrier.wait()
                    _check_exact_output(local_handle(), local_args)
                stats = graph_stats()
                assert stats["eager"] == 4 and stats["replays"] == 0, stats
                barrier.wait()
                address = local_handle.ids.data_ptr()
                clear_cache()
                return address

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = (executor.submit(worker, left, 3), executor.submit(worker, right, 103))
            a, b = [f.result() for f in futures]
            assert a != b
