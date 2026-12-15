# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kda_mtp_verify entry of the Kimi K3.1 family.

A sample of the certified cells runs the op (through its guard) and the entry's plain-torch reference on
identical inputs and compares the returned core and every tensor the call writes in place.
"""

import zlib
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm import kda_mtp_decode_v2
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_mtp_verify import (
    kda_mtp_verify as op,
)

__extra_import_path__ = [".", "../../../..", "../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _k31_utils import sample_cells  # noqa: E402 — needs the path declared above
from _rubin_kda_verify_inputs import (  # noqa: E402 — needs the path declared above
    MUTATED,
    check_bf16_output,
    check_writes,
    kda_verify_args,
)
from _validating import validating  # noqa: E402 — needs the path declared above

_HAS_CUDA = torch.cuda.is_available()
_IS_SM103 = _HAS_CUDA and torch.cuda.get_device_capability() == (10, 3)

# The target's fused verify is the only caller; its shapes are the entry's own cells.
TARGET_CELLS: dict = {}

CELLS = certified_cells(op, TARGET_CELLS)
#: The smallest and typical reference cells, plus the largest SM103 streamed k5 cell.
_CELLS = sample_cells(CELLS, size_key="N")[:2]
_WIDE_K5_CELL = next(
    cell for cell in CELLS if cell.spec.get("N") == 36 and cell.spec.get("stream_wide_state")
)


@pytest.mark.skipif(not _HAS_CUDA, reason="kda_mtp_verify requires a CUDA device")
@pytest.mark.parametrize(
    "cell",
    [
        *(pytest.param(cell, id=cell.why[:44]) for cell in _CELLS),
        pytest.param(
            _WIDE_K5_CELL,
            id="SM103-streamed-k5-N36",
            marks=pytest.mark.skipif(not _IS_SM103, reason="SM103 streamed k5"),
        ),
    ],
)
def test_certified_cells(cell) -> None:
    spec = dict(cell.spec)
    use_pdl = spec.pop("use_pdl", False)
    state_evict_last = spec.pop("state_evict_last", False)
    wide_k5 = spec.pop("wide_k5", False)
    stream_wide_state = spec.pop("stream_wide_state", False)
    seed = zlib.crc32(cell.why.encode()) % 2**31
    op_args = kda_verify_args(seed=seed, **spec)
    ref_args = kda_verify_args(seed=seed, **spec)
    untouched = [
        s
        for s in range(op_args["recurrent_state"].shape[0])
        if s not in op_args["ssm_state_indices"].tolist()
    ]
    before = op_args["recurrent_state"][untouched].clone()
    with validating(op):
        out = op(
            **op_args,
            use_pdl=use_pdl,
            state_evict_last=state_evict_last,
            wide_k5=wide_k5,
            stream_wide_state=stream_wide_state,
        )
    ref = op.reference(**ref_args)
    torch.cuda.synchronize()
    check_bf16_output(out, ref)
    check_writes(op_args, ref_args, untouched, before)


@pytest.mark.skipif(not _IS_SM103, reason="SM103 full-head verify")
@pytest.mark.parametrize("batch", [2, 3, 4])
def test_small_k7_verify(batch: int, monkeypatch: pytest.MonkeyPatch):
    """Check partial and full replay, including every committed and pending state slot."""
    monkeypatch.setattr(kda_mtp_decode_v2, "_compiled_cache", {})

    def run(kernel):
        args = kda_verify_args(batch, 96, 7, seed=749, state_layer_view=True)
        slots = args["ssm_state_indices"].long()
        args["num_accepted_tokens"][slots[0]] = 0
        args["num_accepted_tokens"][slots[-1]] = 7
        core = kda_mtp_decode_v2.k31_kda_mtp_verify_impl(
            **args, kernel=kernel, use_pdl=True, state_evict_last=True
        )
        return core, *(args[name] for name in MUTATED)

    actual = run(None)
    (key,) = kda_mtp_decode_v2._compiled_cache
    variant = dict(key[2])
    assert variant["CTA_THREADS"] == 256
    assert variant["ACCEPTED_REPLAY_ONLY"]
    assert not variant.get("PIPELINED_STATE_STORE")
    for got, want in zip(actual, run("two_cta"), strict=True):
        assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


@pytest.mark.skipif(not _IS_SM103, reason="SM103 grouped verify")
@pytest.mark.parametrize("batch", [2, 3])
def test_grouped_k5_small_batch(batch: int, monkeypatch: pytest.MonkeyPatch):
    """Check both state halves, pending tokens and the fused MXFP8 o_proj input."""
    monkeypatch.setattr(kda_mtp_decode_v2, "_compiled_cache", {})
    rows, width = batch * 6, 96 * 128

    def run(grouped):
        args = kda_verify_args(batch, 96, 5, seed=438, state_layer_view=True)
        # Include a complete acceptance alongside the zero-acceptance request.
        args["num_accepted_tokens"][args["ssm_state_indices"][-1].long()] = 5
        codes = torch.empty(rows, width, device="cuda", dtype=torch.float8_e4m3fn)
        scales = torch.zeros(width // 128 * 512, device="cuda", dtype=torch.uint8)
        core = kda_mtp_decode_v2.k31_kda_mtp_verify_impl(
            **args,
            use_pdl=True,
            state_evict_last=True,
            mx_out=(codes, scales, 1),
            pipelined_group=grouped,
        )
        return core, codes, scales, *(args[name] for name in MUTATED)

    actual = run(True)
    (key,) = kda_mtp_decode_v2._compiled_cache
    assert dict(key[2])["PIPELINED_STATE_STORE"]
    for got, want in zip(actual, run(False), strict=True):
        assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


@pytest.mark.skipif(not _IS_SM103, reason="SM103 DEP24 verify")
@pytest.mark.parametrize(
    ("batch", "use_pdl", "state_offset"),
    [
        (2, True, 0),
        (10, False, 0),
        (11, False, 0),
        (12, True, 0),
        (16, True, 0),
        (19, False, 0),
        (20, False, 0),
        (20, False, 4),
        (21, False, 0),
        (21, False, 4),
        (32, True, 0),
        (33, False, 0),
        (33, False, 4),
        (36, True, 0),
        (37, False, 0),
    ],
)
def test_dep24_verify_eager_and_graph(
    batch: int, use_pdl: bool, state_offset: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kda_mtp_decode_v2, "_compiled_cache", {})
    options = dict(N=batch, H=96, num_spec=5, pool=batch + 2, seed=319, state_layer_view=True)
    expected = kda_verify_args(**options)
    actual = kda_verify_args(**options)
    ref_args = kda_verify_args(**options)
    if state_offset:
        # The normal TMA path supports a 16-byte aligned base with no 32-byte sector alignment.
        state = actual["recurrent_state"]
        backing = torch.empty(state.numel() + state_offset, device=state.device, dtype=state.dtype)
        displaced = backing[state_offset:].view_as(state)
        displaced.copy_(state)
        actual["recurrent_state"] = displaced
        assert displaced.data_ptr() % 32 == 16
    untouched = [
        s
        for s in range(actual["recurrent_state"].shape[0])
        if s not in actual["ssm_state_indices"].tolist()
    ]
    before = actual["recurrent_state"][untouched].clone()

    def compare(out, ref):
        # Compare every slot, including untouched padding and all pending replay entries.
        for got, want in [(out, ref), *((actual[key], expected[key]) for key in MUTATED)]:
            assert torch.equal(
                got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)
            )

    flags = dict(use_pdl=use_pdl, state_evict_last=True)
    with patch.object(
        kda_mtp_decode_v2,
        "k31_kda_mtp_verify_impl",
        wraps=kda_mtp_decode_v2.k31_kda_mtp_verify_impl,
    ) as dispatch:
        with validating(op):
            out = op(**actual, **flags, wide_k5=True, stream_wide_state=True)
            (plan,) = kda_mtp_decode_v2._compiled_cache
            assert dict(plan[2]).get("PIPELINED_STATE_STORE", False) == (
                11 <= batch <= 36 and state_offset == 0
            )
        assert dispatch.call_args.kwargs["kernel"] == (
            "two_warpgroups"
            if 20 < batch <= 32 or (11 <= batch <= 20 or 32 < batch <= 36) and state_offset == 0
            else None
        )
        ref = op(**expected, **flags)
        assert dispatch.call_args.kwargs["kernel"] is None
    compare(out, ref)
    torch_ref = op.reference(**ref_args)
    torch.cuda.synchronize()
    check_bf16_output(out, torch_ref)
    check_writes(actual, ref_args, untouched, before)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(**actual, **flags, wide_k5=True, stream_wide_state=True)
        ref = op(**expected, **flags)
    for accepted in (0, 5):
        # Neighboring heads are read together by the wide BF16 beta path.
        for args in (actual, expected):
            args["beta"].neg_()
            args["beta_cache"].neg_()
            if batch == 32:
                args["num_accepted_tokens"].fill_(accepted)
                # Exercise both halves of the V window on changed-input replay.
                args["x_v"][:, 1::6, :, :64].neg_()
                args["x_v"][:, 4::6, :, 64:].neg_()
        graph.replay()
        compare(out, ref)


@pytest.mark.skipif(not _IS_SM103, reason="SM103 verify layout")
@pytest.mark.parametrize("stream_wide", [False, True], ids=["automatic", "explicit-streaming"])
def test_verify_cache_shares_batch_sizes_and_distinguishes_row_pitches(
    monkeypatch: pytest.MonkeyPatch, stream_wide: bool
) -> None:
    monkeypatch.setattr(kda_mtp_decode_v2, "_compiled_cache", {})
    options = dict(N=21, H=96, num_spec=5, pool=23, seed=28, state_layer_view=True)
    actual, expected = (kda_verify_args(**options) for _ in range(2))

    def batch_view(args: dict, batch: int) -> dict:
        view = args.copy()
        view["ssm_state_indices"] = args["ssm_state_indices"][:batch]
        for name in ("x_q", "x_k", "x_v", "g", "beta", "onorm_g"):
            view[name] = args[name][:, : 6 * batch]
        return view

    for batch, repitch in ((20, False), (21, False), (21, True)):
        inputs = batch_view(actual, batch)
        if repitch:
            # The token rows originally have the pitch of the fused QKVG projection.
            inputs["x_q"] = inputs["x_q"].contiguous()
        out = op(
            **inputs, state_evict_last=True, wide_k5=stream_wide, stream_wide_state=stream_wide
        )
        ref = op(**batch_view(expected, batch), state_evict_last=False)
        assert torch.equal(out, ref)
        for key in MUTATED:
            assert torch.equal(actual[key], expected[key]), key
        plans = [
            key for key in kda_mtp_decode_v2._compiled_cache if "OPERAND_STRIDES" in dict(key[2])
        ]
        assert len(plans) == 1 + int(repitch)
        for plan in plans:
            flags = dict(plan[2])
            assert flags["CTA_THREADS"] == 256 and flags["PIPELINED_STATE_STORE"]
            assert flags["S0_EVICT_LAST"] == (not stream_wide)


@pytest.mark.cpu_only
def test_strided_pool_views_use_64bit_stride_layout_key() -> None:
    """Strided cache pools produce identical 64-bit layout keys across distinct slot counts."""
    stride_slot = 4096
    backing = torch.empty(61 * stride_slot, dtype=torch.float32)
    small_view = backing.as_strided((15, 2, 16, 128), (stride_slot, 2048, 128, 1))
    large_view = backing.as_strided((61, 2, 16, 128), (stride_slot, 2048, 128, 1))
    arg_small = kda_mtp_decode_v2._wide_dlpack_arg(small_view, assumed_align=16)
    arg_large = kda_mtp_decode_v2._wide_dlpack_arg(large_view, assumed_align=16)
    key_small = kda_mtp_decode_v2._wide_layout_key(small_view, arg_small, assumed_align=16)
    key_large = kda_mtp_decode_v2._wide_layout_key(large_view, arg_large, assumed_align=16)
    assert key_small == key_large
    assert key_small[3] is False
