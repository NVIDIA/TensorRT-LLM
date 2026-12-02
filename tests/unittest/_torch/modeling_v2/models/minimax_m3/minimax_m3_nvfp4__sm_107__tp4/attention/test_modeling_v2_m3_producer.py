# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_producer entry: the pre-wait-staged NVFP4 QKV + indexer producer.

Every cell, on the shared op and on this target's pre-wait-step-inputs copy, is held to the fp32 torch reference: the
FP8 outputs within one E4M3 step, the decoded NVFP4 K / V within one E2M1 step of their block scale.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_producer_sm107 import (  # noqa: E501
    FP4_BLOCK,
    PAGE,
    decode_nvfp4_token,
    scale_index,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_producer_sm107 import (
    HEADS_Q_TP4 as HEADS_Q,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.m3_producer_sm107 import (  # noqa: E501
    m3_producer as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

if not torch.cuda.is_available():
    pytest.skip("m3_producer requires a CUDA device", allow_module_level=True)

PAGES = 1024
MAX_POSITIONS = 262144
EPS = 1e-6
KV_QUANT = (1.0, 0.37, 0.61)


def _caches():
    return (
        torch.zeros(PAGES, 2, 1, PAGE, 64, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 2, 1, PAGE, 8, dtype=torch.uint8, device="cuda"),
        torch.zeros(PAGES, 1, PAGE, 128, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def _inputs(tokens: int, scale: float, bad_slots: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rotary = torch.randn(MAX_POSITIONS, 2, 32, device="cuda", generator=g)
    weights = [(torch.randn(128, device="cuda", generator=g) * 0.3).bfloat16() for _ in range(4)]
    packed = (
        torch.randn(tokens, (HEADS_Q + 4) * 128, device="cuda", generator=g) * scale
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


def _args(inputs, caches, early: bool = True, prewait_step_inputs: bool = False):
    packed, slots, quant, weights, rotary, positions = inputs
    return (
        packed,
        *caches,
        slots,
        quant,
        EPS,
        *weights,
        rotary,
        positions,
        HEADS_Q,
        True,
        early,
        prewait_step_inputs,
    )


def _within_fp8(out: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    # One E4M3 step (3 mantissa bits) of the value, or its smallest subnormal step.
    err = (out.float() - ref).abs()
    assert bool((err <= ref.abs() * 2.0**-3 + 2.0**-9).all()), (name, float(err.max()))


# prewait_step_inputs: True is this target's copy (minimax_m3_sm107_tp4_producer_pw, the
# position ids, slots and RoPE rows read before its grid wait), which the target runs on decode steps.
@pytest.mark.parametrize(
    "prewait_step_inputs", [False, True], ids=["shared", "prewait_step_inputs"]
)
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, prewait_step_inputs, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    early = spec.get("early", True)
    inputs = _inputs(
        spec["tokens"], spec["scale"], spec.get("bad_slots", False), zlib.crc32(cell.why.encode())
    )
    caches = _caches()
    args = _args(inputs, caches, early, prewait_step_inputs)
    certifying(op)
    ref = op.reference(*args)
    out = op(*args)
    torch.cuda.synchronize()
    _within_fp8(out[0], ref["q"], "q")
    _within_fp8(out[1][:, 0], ref["index_q"], "index_q")
    kv_data, kv_scale, index_k = caches
    slots = inputs[1]
    checked = 0
    for t in range(spec["tokens"]):
        slot = int(slots[t])
        if slot < 0 or slot >= PAGES * PAGE:
            continue
        page, within = divmod(slot, PAGE)
        _within_fp8(index_k[page, 0, within], ref["index_k"][t], f"index_k token {t}")
        for plane, name in ((0, "k"), (1, "v")):
            scales = kv_scale[page, plane, 0].reshape(-1)[scale_index(within, plane).cuda()]
            dq = decode_nvfp4_token(kv_data[page, plane, 0, within], scales, KV_QUANT[1 + plane])
            r = ref[name][t].bfloat16().float()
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
            assert bool(((dq - r).abs() <= bound).all()), (name, t)
        checked += 1
    assert checked >= spec["tokens"] - 2


def _repeated_slot():
    inputs = list(_inputs(4, 1.0, False, 3))
    inputs[1] = inputs[1].clone()
    inputs[1][1] = inputs[1][0]
    return _args(tuple(inputs), _caches())


def _position_ids_on_the_host():
    inputs = list(_inputs(4, 1.0, False, 9))
    inputs[5] = inputs[5].cpu()
    return _args(tuple(inputs), _caches())


def _unaligned_index_k_page_stride():
    kv_data, kv_scale, _ = _caches()
    backing = torch.zeros(PAGES * (128 * 128 + 1), dtype=torch.float8_e4m3fn, device="cuda")
    index_k = backing.as_strided((PAGES, 1, PAGE, 128), (128 * 128 + 1, 128 * 128, 128, 1))
    return _args(_inputs(4, 1.0, False, 13), (kv_data, kv_scale, index_k))


def _offset_norm_weight():
    packed, slots, quant, weights, rotary, positions = _inputs(4, 1.0, False, 17)
    offset_weight = torch.zeros(129, dtype=torch.bfloat16, device="cuda")[1:]
    return _args(
        (packed, slots, quant, [offset_weight, *weights[1:]], rotary, positions), _caches()
    )


def _offset_rope_table():
    packed, slots, quant, weights, rotary, positions = _inputs(4, 1.0, False, 17)
    offset_rope = torch.zeros(rotary.numel() + 1, device="cuda")[1:].view(rotary.shape)
    return _args((packed, slots, quant, weights, offset_rope, positions), _caches())


# (inputs, checked by is_valid (else by the op itself), error, message). Two tokens on one slot race on the write;
# the others would fault: a host pointer, and the 32-bit index-K word / 8-byte norm-weight / float4 RoPE-row accesses
# off their alignment.
_GUARDS = {
    "repeated_slot": (_repeated_slot, True, AssertionError, "must not repeat a slot"),
    "position_ids_on_the_host": (
        _position_ids_on_the_host,
        False,
        RuntimeError,
        "packed's CUDA device",
    ),
    "unaligned_index_k_page_stride": (
        _unaligned_index_k_page_stride,
        False,
        RuntimeError,
        "index_k",
    ),
    "offset_norm_weight": (_offset_norm_weight, False, RuntimeError, "norm weights"),
    "offset_rope_table": (_offset_rope_table, False, RuntimeError, "rotary_cos_sin"),
}


@pytest.mark.parametrize("case", sorted(_GUARDS))
def test_guard_refuses_inputs_that_race_or_fault(case) -> None:
    build, through_is_valid, error, match = _GUARDS[case]
    args = build()
    with pytest.raises(error, match=match):
        if through_is_valid:
            with validating(op):
                op(*args)
        else:
            op(*args)
