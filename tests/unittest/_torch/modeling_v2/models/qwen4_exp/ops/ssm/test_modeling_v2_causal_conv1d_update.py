# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the causal_conv1d_update entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_update import (  # noqa: E501
    CKPT_DIM,
    CKPT_X_STRIDE,
    GDN_PAGE_LAYERS,
    RANK_DIM,
    RANK_X_STRIDE,
    _decode_conv_ok,
    _spread,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_update import (  # noqa: E501
    causal_conv1d_update as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "causal_conv1d_update requires a CUDA device"


def _compare(
    out: tuple[torch.Tensor, torch.Tensor], ref: tuple[torch.Tensor, torch.Tensor]
) -> None:
    """`(x, conv_state)` pairs: the returned `x` with the pool as the call
    left it, against `reference`'s pair.

    Activation at torch's default band: bf16/fp16 were measured bitwise
    equal to the fp32 reference in every cell; fp32 differs by tap order
    (max 1.43e-6, inside the default fp32 atol). The pool is a copy of
    input values, so it is gated bitwise -- over the whole pool, which is
    the lock on every slot the batch did not name.
    """
    (act, state), (ref_act, ref_state) = out, ref
    assert act.dtype == ref_act.dtype and act.shape == ref_act.shape
    torch.testing.assert_close(act, ref_act)
    assert torch.equal(state, ref_state), "the advanced state must be bitwise exact"


PAD_SLOT_ID = -1
#: Rows of prefill ahead of the decode rows in the in_proj output.
_PREFILL_ROWS = 37


def _build(spec, seed):
    """`__call__`'s arguments for one spec, plus the buffers x and the pool view.

    x is the first `dim` columns of the decode rows of a `[rows, x_row_stride]`
    projection output (its z | a | b columns past them); the pool is the last
    layer's view of a `[slots, pool_layers, dim, 3]` page, as the V2 manager
    coalesces the GDN layers' conv states inside each slot.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    dim, batch, layers = spec["dim"], spec["batch"], spec.get("pool_layers", 1)
    row_stride = spec.get("x_row_stride", CKPT_X_STRIDE)

    def randn(*shape):
        return torch.randn(*shape, generator=g, device="cuda").to(torch.bfloat16)

    buf = randn(_PREFILL_ROWS + batch, row_stride)
    x = buf[_PREFILL_ROWS:, :dim]
    assert x.stride() == (row_stride, 1)
    pool_buf = randn(spec["pool_slots"], layers, dim, 3)
    conv_state = pool_buf[:, layers - 1]
    assert conv_state.stride() == (layers * dim * 3, 3, 1)
    weight = randn(dim, 4)
    slots = spec["slots"]
    if slots == "random":
        indices = torch.randperm(spec["pool_slots"], generator=g, device="cuda")[:batch]
        indices = indices.to(torch.int32)
    else:
        indices = torch.tensor(slots, dtype=torch.int32, device="cuda")
    args = [x, conv_state, weight, None, True, None, indices, PAD_SLOT_ID]
    return args, dict(buf=buf, pool_buf=pool_buf)


def _run(args, extras):
    """Drive the op on copies of x and the pool, through the same views."""
    got = list(args)
    got_buf, got_pool = extras["buf"].clone(), extras["pool_buf"].clone()
    got[0] = got_buf[_PREFILL_ROWS:, : args[0].shape[1]]
    got[1] = got_pool[:, got_pool.shape[1] - 1]
    returned = op(*got)
    assert returned is got[0], "returns the x it was handed"
    assert torch.equal(got_buf[:_PREFILL_ROWS], extras["buf"][:_PREFILL_ROWS])
    dim = args[0].shape[1]
    assert torch.equal(got_buf[:, dim:], extras["buf"][:, dim:]), "columns past x written"
    assert torch.equal(got_pool[:, :-1], extras["pool_buf"][:, :-1]), "another layer written"
    return returned, got[1]


#: A tp2/tep2 rank of the FP8 target: 5120 channels (the TRT-LLM kernel below 64 rows, the CuTe
#: one from 64), in_proj row stride 8240, over the largest pool the TRT-LLM kernel addresses (its
#: `int slot * uint32_t stride` slot offset wraps from slot 7768 at this page's slot stride).
_TP2 = dict(dim=5120, x_row_stride=8240, pool_slots=7768, pool_layers=GDN_PAGE_LAYERS)

#: qwen4_35b_a3b_bf16 at tp1: 8192 conv channels (`[q | k | v]` of 16 key and 32 value heads of
#: 128), the q|k|v view of its `[q | k | v | z | a | b]` in_proj (8192 + 4096 + 32 + 32 = 12352
#: wide), over the conv pool the stock manager allocates at the gates' settings (max_batch_size
#: 64, max_seq_len 5120, the same at MTP depth 1 and 3): each GDN layer's view `[69, 8192, 3]`,
#: slot stride 737280, i.e. 30 GDN layers to a slot's page, layer `i` `i * 24576` elements in.
_QWEN4_35B = dict(dim=8192, x_row_stride=12352, pool_slots=69, pool_layers=30)

#: The shapes each target calls this entry with beyond its own cells, by target directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="qwen4_35b decode, 1 row at 8192 / stride 12352: the top slot of the 69-slot page",
            spec=dict(_QWEN4_35B, batch=1, slots=_spread(1, 69)),
        ),
        Cell(
            why="qwen4_35b, 63 rows (a mixed step's most generation rows), pad rows (-1) on the "
            "TRT-LLM kernel",
            spec=dict(_QWEN4_35B, batch=63, slots=_spread(63, 69, 21)),
        ),
        Cell(
            why="qwen4_35b, 64 rows (max_batch_size, the CuTe kernel) over the 69-slot page",
            spec=dict(_QWEN4_35B, batch=64, slots=_spread(64, 69)),
        ),
    ),
    "qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default": (
        Cell(
            why="fp8 tp2/tep2 decode, 1 row at 5120 / stride 8240: the top addressable slot",
            spec=dict(_TP2, batch=1, slots=_spread(1, 7768)),
        ),
        Cell(
            why="fp8 tp2/tep2, 128 rows at 5120 / stride 8240, pad rows (-1) on the CuTe kernel",
            spec=dict(_TP2, batch=128, slots=_spread(128, 7768, 21)),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    certifying(op)
    args, extras = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    weight = args[2].clone()
    ref = op.reference(*args)
    returned, state = _run(args, extras)
    assert torch.equal(args[2], weight), "weight is read-only"
    _compare((returned, state), ref)
    # Non-vacuity: every slot the batch named moved (the whole-pool gate above
    # holds every other slot, and every pad row, unchanged).
    for slot in args[6].tolist():
        if slot != PAD_SLOT_ID:
            assert not torch.equal(state[slot], args[1][slot]), slot


def test_which_kernel_each_member_runs() -> None:
    """The path the note states each member's cells certify: a tp4/tep4 rank's 2560
    channels never reach the CuTe kernel (2560 is not a multiple of 1024), so its 128-row
    cells certify the TRT-LLM kernel; a dep4 rank's 10240 do from 64 rows. qwen4_35b's 8192
    over its 30-layer page run the TRT-LLM kernel to 63 rows and the CuTe one at 64."""
    for dim, row_stride, expect in (
        (RANK_DIM, RANK_X_STRIDE, False),
        (CKPT_DIM, CKPT_X_STRIDE, True),
    ):
        spec = dict(dim=dim, x_row_stride=row_stride, batch=128, pool_slots=256, slots="random")
        args = _build(spec, seed=dim)[0]
        assert _decode_conv_ok(*args[:7]) is expect, (dim, expect)
    for batch, expect in ((1, False), (63, False), (64, True)):
        spec = dict(_QWEN4_35B, batch=batch, slots=_spread(batch, 69))
        args = _build(spec, seed=batch)[0]
        assert _decode_conv_ok(*args[:7]) is expect, (batch, expect)


@pytest.mark.parametrize("captured, live", [(48, 45), (64, 57)], ids=["48-trtllm", "64-cute"])
def test_padded_entries_sharing_the_dummy_slot(captured, live) -> None:
    """qwen4_35b's captured decode pads a batch of `live` requests to the graph's `captured`
    rows, every padded entry naming the manager's one dummy slot. Their programs race on that
    slot; every live row and every other slot must still be what the live rows alone give, on
    both kernels."""
    slots = list(_spread(live, 69))
    dummy = sorted(set(range(69)) - set(slots))[0]
    spec = dict(_QWEN4_35B, batch=captured, slots=tuple(slots + [dummy] * (captured - live)))
    args, extras = _build(spec, seed=captured)
    assert _decode_conv_ok(*args[:7]) is (captured >= 64)
    live_args = [args[0][:live], *args[1:6], args[6][:live], args[7]]
    ref_act, ref_state = op.reference(*live_args)
    returned, state = _run(args, extras)
    torch.testing.assert_close(returned[:live], ref_act)
    others = torch.arange(69, device="cuda") != dummy
    assert torch.equal(state[others], ref_state[others]), "a live or untouched slot changed"


def test_op_rejects_metadata_violations_loudly() -> None:
    """Why the entry has no `is_valid`: the op raises on metadata violations
    itself (probed here at int64 slot indices)."""
    spec = dict(dim=512, batch=4, pool_slots=16, slots=(0, 1, 2, 3))
    args = _build(spec, seed=14)[0]
    args[6] = args[6].long()
    with pytest.raises(RuntimeError, match="conv_state_indices.scalar_type"):
        with validating(op):
            op(*args)
