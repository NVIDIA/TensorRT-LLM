# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the attention/m3_producer entry: the pre-wait-staged NVFP4 QKV + indexer producer at the TP2 heads.

Every cell runs as the target calls it (``prewait_step_inputs`` = modeling's ``PRODUCER_PREWAIT_STEP_INPUTS``) and is
held to the fp32 torch reference: the FP8 outputs within one E4M3 step, the decoded NVFP4 K / V within one E2M1 step of
their block scale. The guards refuse the inputs the kernel would answer wrongly
(a repeated slot) or fault on (an operand off the device, unaligned word / vector reads).
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention.m3_producer import (  # noqa: E501
    FP4_BLOCK,
    HEADS_KV,
    HEADS_PACKED,
    HEADS_Q,
    PAGE,
    decode_nvfp4_token,
    scale_index,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention.m3_producer import (  # noqa: E501
    m3_producer as op,
)

__extra_import_path__ = ["../../../..", "~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import certifying, validating  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("m3_producer requires a CUDA device", allow_module_level=True)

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
    # Tolerance: atol=2**-9, rtol=2**-3: one E4M3 code (3 mantissa bits, 2**-3 of the value; 2**-9, the smallest
    # subnormal step, near zero). The reference is the fp32 value before quantization; the kernel's fp32 norm and rope
    # differ from it by a few fp32 ulps (sum order, approximate rsqrt / reciprocals), and its single E4M3 rounding adds
    # at most half a code, so the decoded byte is within one code of the fp32 value.
    assert_close_to_reference(out.float(), ref.float(), atol=2**-9, rtol=2**-3, what=name)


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
    out = op(*args, prewait_step_inputs=modeling.PRODUCER_PREWAIT_STEP_INPUTS)
    torch.cuda.synchronize()
    _within_fp8(out[0], ref["q"], "q")
    _within_fp8(out[1], ref["index_q"], "index_q")
    kv_data, kv_scale, index_k = caches
    slots = inputs[1]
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
            # Tolerance: round to nearest E2M1 under the block's E4M3-rounded scale s (in value units
            # s / quant_scale): at most half the widest E2M1 step (one unit), plus the clipping at 6 units when s
            # rounded down; a scale that underflows E4M3 zeroes the block. A slack of one E4M3 step covers the
            # kernel's approximate reciprocals.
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


def _repeated_slot(inputs, caches):
    inputs[1] = inputs[1].clone()
    inputs[1][1] = inputs[1][0]
    return inputs, caches


def _positions_on_the_host(inputs, caches):
    inputs[5] = inputs[5].cpu()
    return inputs, caches


def _unaligned_index_k_page_stride(inputs, caches):
    """The index-K rows are written as 32-bit words: a page stride that is not a multiple of 4."""
    backing = torch.zeros(PAGES * (128 * 128 + 1), dtype=torch.float8_e4m3fn, device="cuda")
    index_k = backing.as_strided((PAGES, 1, PAGE, 128), (128 * 128 + 1, 128 * 128, 128, 1))
    return inputs, (caches[0], caches[1], index_k)


def _unaligned_norm_weight(inputs, caches):
    """The norm weights are read as 8-byte words: an offset view."""
    inputs[3] = [torch.zeros(129, dtype=torch.bfloat16, device="cuda")[1:], *inputs[3][1:]]
    return inputs, caches


def _unaligned_rope_table(inputs, caches):
    """The RoPE rows are read as float4: an offset view."""
    flat = torch.zeros(inputs[4].numel() + 1, device="cuda")
    inputs[4] = flat[1:].view(inputs[4].shape)
    return inputs, caches


# (break the inputs, the error, its message, whether the refusal is is_valid's rather than the kernel's own check)
_GUARDS = {
    "repeated_slot": (_repeated_slot, AssertionError, "must not repeat a slot", True),
    "operand_off_the_device": (_positions_on_the_host, RuntimeError, "packed's CUDA device", False),
    "unaligned_index_k_page_stride": (
        _unaligned_index_k_page_stride,
        RuntimeError,
        "index_k",
        False,
    ),
    "unaligned_norm_weight": (_unaligned_norm_weight, RuntimeError, "norm weights", False),
    "unaligned_rope_table": (_unaligned_rope_table, RuntimeError, "rotary_cos_sin", False),
}


@pytest.mark.parametrize("name", list(_GUARDS))
def test_guard_refuses(name) -> None:
    breaks, error, match, by_is_valid = _GUARDS[name]
    inputs, caches = breaks(list(_inputs(4, 1.0, False, 3)), _caches())
    with pytest.raises(error, match=match):
        if by_is_valid:
            with validating(op):
                op(*_args(tuple(inputs), caches))
        else:
            op(*_args(tuple(inputs), caches))
