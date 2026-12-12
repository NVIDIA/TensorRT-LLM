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

assert torch.cuda.is_available(), "kda_mtp_verify requires a CUDA device"

# The target's fused verify is the only caller; its shapes are the entry's own cells.
TARGET_CELLS: dict = {}

CELLS = certified_cells(op, TARGET_CELLS)
#: A boundary and a typical cell of ``op.CELLS``.
_CELLS = sample_cells(CELLS, size_key="N")[:2]


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:44] for c in _CELLS])
def test_certified_cells(cell) -> None:
    spec = dict(cell.spec)
    use_pdl = spec.pop("use_pdl", False)
    state_evict_last = spec.pop("state_evict_last", False)
    wide_k5 = spec.pop("wide_k5", False)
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
        )
    ref = op.reference(**ref_args)
    torch.cuda.synchronize()
    check_bf16_output(out, ref)
    check_writes(op_args, ref_args, untouched, before)


@pytest.mark.skipif(torch.cuda.get_device_capability() != (10, 3), reason="SM103 DEP24 verify")
@pytest.mark.parametrize(
    ("batch", "use_pdl", "state_offset"),
    [(19, False, 0), (20, False, 0), (20, False, 4), (21, False, 0), (21, False, 4), (32, True, 0)],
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
                batch >= 20 and state_offset == 0
            )
        assert dispatch.call_args.kwargs["kernel"] == (
            "two_warpgroups" if batch > 20 or (batch == 20 and state_offset == 0) else None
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
    for _ in range(2):
        # Neighboring heads are read together by the wide BF16 beta path.
        for args in (actual, expected):
            args["beta"].neg_()
            args["beta_cache"].neg_()
        graph.replay()
        compare(out, ref)


@pytest.mark.skipif(torch.cuda.get_device_capability() != (10, 3), reason="SM103 DEP24 verify")
def test_dep24_verify_graph_padded_requests_and_slot_update() -> None:
    """30 live requests padded to 32 with repeated dummy slot: live outputs and live/untouched
    cache slots must stay bitwise identical to the 2-CTA baseline across graph replays with a
    mutated live slot map."""
    live, padded, pool = 30, 32, 35
    dummy_slot = pool - 1
    options = dict(N=padded, H=96, num_spec=5, pool=pool, seed=777, state_layer_view=True)
    actual = kda_verify_args(**options)
    expected = kda_verify_args(**options)

    def _set_slots(live_slots: list[int]) -> None:
        slots = torch.tensor(
            live_slots + [dummy_slot, dummy_slot], dtype=torch.int32, device="cuda"
        )
        actual["ssm_state_indices"].copy_(slots)
        expected["ssm_state_indices"].copy_(slots)

    live_slots_a = list(range(live))
    live_slots_b = list(range(2, 2 + live))
    _set_slots(live_slots_a)
    flags = dict(use_pdl=True, state_evict_last=True)

    # Warm up before graph capture.
    out = op(**actual, **flags, wide_k5=True, stream_wide_state=True)
    ref = op(**expected, **flags)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(**actual, **flags, wide_k5=True, stream_wide_state=True)
        ref = op(**expected, **flags)

    for slots in (live_slots_a, live_slots_b):
        _set_slots(slots)
        graph.replay()
        torch.cuda.synchronize()
        live_rows = live * 6
        assert torch.equal(
            out[:, :live_rows].contiguous().view(torch.uint8),
            ref[:, :live_rows].contiguous().view(torch.uint8),
        )
        check_slots = sorted(set(slots) | (set(range(pool)) - {dummy_slot}))
        for key in MUTATED:
            assert torch.equal(
                actual[key][check_slots].contiguous().view(torch.uint8),
                expected[key][check_slots].contiguous().view(torch.uint8),
            )


@pytest.mark.skipif(torch.cuda.get_device_capability() != (10, 3), reason="SM103 DEP24 verify")
def test_dep24_verify_fp32_beta() -> None:
    options = dict(N=21, H=96, num_spec=5, seed=1551)
    actual, expected = (kda_verify_args(**options) for _ in range(2))
    for args in (actual, expected):
        args["beta"] = args["beta"].float()
        args["beta_cache"] = args["beta_cache"].float()
    got = op(**actual, wide_k5=True, state_evict_last=True, stream_wide_state=True)
    reference = op(**expected, state_evict_last=True)
    assert torch.equal(got, reference)
    for key in MUTATED:
        assert torch.equal(actual[key], expected[key])
