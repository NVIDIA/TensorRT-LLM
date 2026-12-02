# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_producer entry of the MiniMax-M3.1 sm_107 tp2 target: the pre-wait-staged NVFP4 QKV +
indexer producer at the TP2 per-rank heads (32 query, 2 KV, 2 index; packed row 39 x 128 = 4992 columns), on this
target's op (``minimax_m3_sm107_tp2_producer_pw``, the M3 tp2 target's wrapper).

Every cell runs as the target calls it (pre-wait step-input reads on) and is held to the fp32 torch reference: the
FP8 outputs within one E4M3 step, the decoded NVFP4 K / V of each KV head within one E2M1 step of their block scale; a
padded row (slot -1) or a slot past the pool writes no cache byte.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m3_producer import (  # noqa: E501
        FP4_BLOCK,
        HEADS_KV,
        HEADS_PACKED,
        HEADS_Q,
        PAGE,
        decode_nvfp4_token,
        scale_index,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.attention.m3_producer import (  # noqa: E501
        m3_producer as op,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

PAGES = 1024
MAX_POSITIONS = 262144
EPS = 1e-6
KV_QUANT = (1.0, 0.37, 0.61)


def _caches():
    return (
        torch.zeros(PAGES, 2, HEADS_KV, PAGE, 64, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 2, HEADS_KV, PAGE, 8, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 1, PAGE, 128, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def _inputs(tokens: int, scale: float, bad_slots: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rotary = torch.randn(MAX_POSITIONS, 2, 32, device="cuda", generator=g)
    weights = [(torch.randn(128, device="cuda", generator=g) * 0.3).bfloat16() for _ in range(4)]
    packed = (
        torch.randn(tokens, HEADS_PACKED * 128, device="cuda", generator=g) * scale
    ).bfloat16()
    slots = torch.randperm(PAGES * PAGE, device="cuda", generator=g)[:tokens].int()
    if bad_slots:
        slots[1] = -1
        slots[2] = PAGES * PAGE + 5
    positions = torch.randint(
        0, MAX_POSITIONS, (tokens,), device="cuda", dtype=torch.int32, generator=g
    )
    quant = torch.tensor(KV_QUANT, device="cuda")
    return packed, slots, quant, weights, rotary, positions


def _args(inputs, caches, early: bool = True):
    packed, slots, quant, weights, rotary, positions = inputs
    return (packed, *caches, slots, quant, EPS, *weights, rotary, positions, HEADS_Q, True, early)


def _within_fp8(out: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    # Tolerance: one E4M3 step (3 mantissa bits: 2^-3 relative) of the value, or the smallest subnormal step (2^-9):
    # the kernel rounds the fp32 value once to E4M3; the fp32 norm / RoPE before it differ from the reference only
    # in order and approximate rsqrt, far below that step, so the rounding lands at most one code away.
    err = (out.float() - ref).abs()
    assert bool((err <= ref.abs() * 2.0**-3 + 2.0**-9).all()), (name, float(err.max()))


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    early = spec.get("early", True)
    inputs = _inputs(
        spec["tokens"], spec["scale"], spec.get("bad_slots", False), zlib.crc32(cell.why.encode())
    )
    caches = _caches()
    args = _args(inputs, caches, early)
    certifying(op)
    ref = op.reference(*args)
    out = op(*args, prewait_step_inputs=True)  # the target's call passes True
    torch.cuda.synchronize()
    # Tolerance: one E4M3 step (2^-3 relative) or the smallest subnormal step (2^-9), as derived in _within_fp8.
    for name, got in (("q", out[0]), ("index_q", out[1])):
        want = ref[name]
        assert_close_to_reference(
            got.float().reshape(want.shape), want, atol=2.0**-9, rtol=2.0**-3, what=name
        )
    kv_data, kv_scale, index_k = caches
    slots = inputs[1]
    # Exact: a padded row (slot -1) or a slot past the pool writes nothing; the cache data of every slot no valid
    # token owns stays zero (a store, no arithmetic).
    owned = torch.zeros(PAGES * PAGE, dtype=torch.bool, device="cuda")
    valid = slots[(slots >= 0) & (slots < PAGES * PAGE)].long()
    owned[valid] = True
    owned = owned.view(PAGES, PAGE)
    assert not bool(kv_data.permute(0, 3, 1, 2, 4)[~owned].any()), (
        "a K / V byte outside the owned slots"
    )
    assert not bool(index_k[:, 0].view(torch.uint8)[~owned].any()), (
        "an index-K byte outside the owned slots"
    )
    checked = 0
    for t in range(spec["tokens"]):
        slot = int(slots[t])
        if slot < 0 or slot >= PAGES * PAGE:
            continue
        page, within = divmod(slot, PAGE)
        _within_fp8(index_k[page, 0, within], ref["index_k"][t], f"index_k token {t}")
        for (plane, name), head in ((p, h) for p in ((0, "k"), (1, "v")) for h in range(HEADS_KV)):
            scales = kv_scale[page, plane, head].reshape(-1)[scale_index(within, plane).cuda()]
            dq = decode_nvfp4_token(kv_data[page, plane, head, within], scales, KV_QUANT[1 + plane])
            r = ref[name][t, head].bfloat16().float()
            # Round to nearest E2M1 under the block's E4M3-rounded scale s (in value units s / quant_scale): at most
            # half the widest E2M1 step (one unit), plus the clipping at 6 units when s rounded down; a scale that
            # underflows E4M3 zeroes the block. A slack of one E4M3 step covers the kernel's approximate reciprocals.
            qs = KV_QUANT[1 + plane]
            amax = r.view(-1, FP4_BLOCK).abs().amax(dim=1)
            unit = (qs * amax / 6.0).to(torch.float8_e4m3fn).float() / qs
            bound = torch.where(
                unit > 0, 1.15 * unit + (amax - 6.0 * unit / 1.15).clamp_min(0.0), amax
            )
            bound = bound.repeat_interleave(FP4_BLOCK) + 1e-12
            assert bool(((dq - r).abs() <= bound).all()), (name, t, head)
        checked += 1
    assert checked >= spec["tokens"] - 2


def test_guard_refuses_a_repeated_slot() -> None:
    """Two tokens writing one cache slot race: the guard refuses it rather than leave whichever write lands last."""
    inputs = list(_inputs(4, 1.0, False, 3))
    inputs[1] = inputs[1].clone()
    inputs[1][1] = inputs[1][0]
    with pytest.raises(AssertionError, match="must not repeat a slot"):
        with validating(op):
            op(*_args(tuple(inputs), _caches()))
