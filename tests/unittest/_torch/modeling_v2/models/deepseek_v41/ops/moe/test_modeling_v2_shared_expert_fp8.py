# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the family's FP8 shared-expert entries.

* `shared_expert_fp8_deep_gemm` (stock's DeepGEMM path) and `shared_expert_fp8_deep_gemm_prequant` (the same from the
  input quantized once for both FFN consumers by `nvfp4_fp8_quantize`): FP8 block-scale GEMMs against the fp32 product
  over the dequantized weights. Weights are requantized from random bf16 with `requantize_block128`; the gate is a
  relative RMS error of 6%: from the context chunk on both activations are quantized to FP8 E4M3 per 1x128 block
  (3 mantissa bits) and the reference keeps them exact; measured 4.2-4.4%. The prequantized form must also be bitwise
  the one that quantizes the input itself. The K32 tests use different exponents within each 128-column tile.
* `megamoe_pack_shared_expert` (the MegaMoE kernel's fused shared expert): the MXFP8 weight packing keeps every
  dequantized weight, and is bitwise the engine's packing of a 128-block shared expert (a changed memory layout).
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_shared_expert import (
    megamoe_pack_shared_expert,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.nvfp4_fp8_quantize import (  # noqa: E501
    nvfp4_fp8_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.shared_expert_fp8 import (  # noqa: E501
    deep_gemm_weight_scale,
    k64_prefill_applies,
    k64_prefill_supported,
    requantize_block128,
    shared_expert_fp8_deep_gemm,
    shared_expert_fp8_deep_gemm_prequant,
    shared_expert_k32,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.shared_expert import K32SharedExpert

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="DeepGEMM kernels, SM103",
)
E4M3 = torch.float8_e4m3fn

_FP8_CELLS = [(shared_expert_fp8_deep_gemm, c) for c in shared_expert_fp8_deep_gemm.CELLS] + [
    (shared_expert_fp8_deep_gemm_prequant, c) for c in shared_expert_fp8_deep_gemm_prequant.CELLS
]


def _rel(y, ref):
    return (
        (y.float() - ref.float()).pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()
    ).item()


@_SM103
@pytest.mark.parametrize(
    "op,cell",
    _FP8_CELLS,
    ids=[f"{'prequant' if op is shared_expert_fp8_deep_gemm_prequant else 'deep_gemm'}-{c.why[:40]}"
         for op, c in _FP8_CELLS],
)  # fmt: skip
def test_shared_expert_fp8_cells(op, cell, certifying):  # noqa: F811
    certifying(op)
    s = cell.spec
    gen = gen_for(cell)
    h, i, n, lim = s["hidden"], s["inter"], s["n"], s["limit"]
    w13, s13 = requantize_block128(torch.randn(2 * i, h, generator=gen, device=DEV) * 0.02)
    w2, s2 = requantize_block128(torch.randn(h, i, generator=gen, device=DEV) * 0.02)
    sf13, sf2 = deep_gemm_weight_scale(s13, *w13.shape), deep_gemm_weight_scale(s2, *w2.shape)
    x = (torch.randn(n, h, generator=gen, device=DEV) * 2).bfloat16()
    plain = shared_expert_fp8_deep_gemm(x, w13, sf13, s13, w2, sf2, s2, lim)
    if op is shared_expert_fp8_deep_gemm:
        y = plain
        ref = op.reference(x, w13, sf13, s13, w2, sf2, s2, lim)
    else:
        _, _, a, a_sf = nvfp4_fp8_quantize(x, torch.ones(1, device=DEV))
        y = op(a, a_sf, w13, sf13, w2, sf2, lim)
        assert torch.equal(y, plain), "the prequantized input changes the result"
        ref = op.reference(a, a_sf, w13, sf13, w2, sf2, lim, x=x, s13=s13, s2=s2)
    assert y.shape == ref.shape == (n, h) and y.dtype == torch.bfloat16
    assert _rel(y, ref) < 0.06, _rel(y, ref)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 3), (10, 7)),
    reason="SM103 / SM107 K32 shared expert",
)
@pytest.mark.parametrize(
    "cell", shared_expert_k32.CELLS, ids=[c.why for c in shared_expert_k32.CELLS]
)
def test_shared_expert_k32(cell, certifying):  # noqa: F811
    """Within 6% relative RMS of the fp32 product; the prefill shared expert also within 5e-4 of the K32 kernels it
    replaces from 4096 rows (another FP32 summation order)."""
    if cell.spec.get("prefill") and not k64_prefill_supported(torch.cuda.current_device()):
        pytest.skip("SM107 CuTe DSL prefill shared expert")
    certifying(shared_expert_k32)
    gen = gen_for(cell)
    rows, hidden, width = cell.spec["m"], 5120, cell.spec["inter"]
    if cell.spec.get("prefill"):
        w13, _, sf13, r13 = _k32_form(2 * width, hidden, gen)
        w2, _, sf2, r2 = _k32_form(hidden, width, gen)
        x = (torch.randn(rows, hidden, generator=gen, device=DEV) * 2).bfloat16()
        _, _, a, a_sf = nvfp4_fp8_quantize(x, torch.ones(1, device=DEV))
        assert k64_prefill_applies(a, a_sf, w13, w2)
        y = shared_expert_k32(a, w13, sf13, w2, sf2, 10.0, a_sf, r13=r13, r2=r2)
        ref = shared_expert_k32.reference(a, w13, sf13, w2, sf2, 10.0, a_sf)
        assert y.shape == ref.shape == (rows, hidden) and y.dtype == torch.bfloat16
        assert _rel(y, ref) < 0.06, _rel(y, ref)
        k32 = shared_expert_k32(a, w13, sf13, w2, sf2, 10.0, a_sf)
        assert _rel(y, k32) < 5e-4, (_rel(y, k32), _rel(k32, ref))
        return
    expert = K32SharedExpert(hidden, width, 10.0).to(DEV)
    weights = {}
    for name in ("w1", "w3", "w2"):
        n, k = (hidden, width) if name == "w2" else (width, hidden)
        weights[name + ".weight"] = torch.randn(n, k, device=DEV, generator=gen).to(E4M3)
        weights[name + ".scale"] = torch.randint(
            118, 123, (n // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
        )
    expert.load(weights, "", DEV)
    x = torch.randn(rows, hidden, generator=gen, device=DEV).bfloat16()
    y = expert(x)
    # a capped DeepGEMM grid (the MegaMoE side stream's) is launch geometry only: the same bits
    assert torch.equal(expert(x, max_sms=48), y)
    if cell.spec["fp8"]:
        _, _, a, sf = nvfp4_fp8_quantize(x, torch.ones(1, device=DEV))
        assert torch.equal(expert.forward_fp8(a, sf), y)
    ref = shared_expert_k32.reference(
        x, expert.w13, expert.sf13, expert.w2, expert.sf2, expert.limit
    )
    assert y.shape == ref.shape == (rows, hidden) and y.dtype == torch.bfloat16
    assert _rel(y, ref) < 0.06, _rel(y, ref)


def test_requant_keeps_pow2_scaled_e4m3_exactly():
    """The block-128 conversion is exact when all rescaled E4M3 values stay normal."""
    gen = torch.Generator(device=DEV).manual_seed(3)
    # normal-range E4M3 codes (|q| in [1, 448]) and block exponents within 2**4 of each other: rescaling to the coarser
    # tile's scale keeps every value in E4M3's normal range, where it is exact
    mag = torch.exp2(torch.rand(256, 512, generator=gen, device=DEV) * 8.8)
    sign = torch.where(torch.rand(256, 512, generator=gen, device=DEV) < 0.5, -1.0, 1.0)
    q = (mag * sign).to(E4M3).float()
    exps = torch.randint(-6, -2, (8, 16), generator=gen, device=DEV).float()
    w = q * torch.exp2(exps).repeat_interleave(32, 0).repeat_interleave(32, 1)
    wq, sc = requantize_block128(w)
    back = wq.float() * sc.repeat_interleave(128, 0).repeat_interleave(128, 1)
    assert tuple(sc.shape) == (2, 4) and torch.equal(back, w)


def _proj(g, n, k, block):
    w = (torch.randn(n, k, device=DEV, generator=g) * 2).clamp(-400, 400).to(E4M3)
    rb, cb = block
    s = torch.randint(
        118, 128, (-(-n // rb), -(-k // cb)), device=DEV, generator=g, dtype=torch.int32
    )
    return w, s.to(torch.uint8)


def _unblock(flat, rows, cols):
    """Undo the 128x4 atom layout of per-row, per-32 scale bytes."""
    r, c = -(-rows // 128) * 128, -(-cols // 4) * 4
    atoms = flat.view(r // 128, c // 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
    return atoms.reshape(r, c)[:rows, :cols]


@pytest.mark.parametrize("block", [(32, 32), (128, 128)])
def test_megamoe_packing_preserves_every_dequantized_weight(block):
    """Also: a clamp of 0 or None is no clamp (not a clamp at 0)."""
    inter, hidden = 1024, 1024
    g = torch.Generator(device=DEV).manual_seed(4)
    w1, s1 = _proj(g, inter, hidden, block)
    w3, s3 = _proj(g, inter, hidden, block)
    w2, s2 = _proj(g, hidden, inter, block)
    out = megamoe_pack_shared_expert(w1, s1, w3, s3, w2, s2, 10.0, block)
    assert out["intermediate_size"] == inter and out["gate_up_clamp"] == 10.0
    # fc1: gate and up interleaved by 16 rows, each row's per-32 scales in 128x4 atoms
    fc1 = out["fc1_weight"].view(inter // 16, 2, 16, hidden)
    assert torch.equal(fc1[:, 0].reshape(inter, hidden).view(torch.uint8), w1.view(torch.uint8))
    assert torch.equal(fc1[:, 1].reshape(inter, hidden).view(torch.uint8), w3.view(torch.uint8))
    sf = _unblock(out["fc1_weight_sf"], 2 * inter, hidden // 32).view(
        inter // 16, 2, 16, hidden // 32
    )
    for half, (w, s) in enumerate(((w1, s1), (w3, s3))):
        got = torch.exp2(sf[:, half].reshape(inter, hidden // 32).float() - 127.0)
        want = torch.exp2(s.float() - 127.0).repeat_interleave(block[0], 0)[:inter]
        want = want.repeat_interleave(block[1] // 32, 1)[:, : hidden // 32]
        assert torch.equal(got, want)
    assert torch.equal(out["fc2_weight"].view(torch.uint8), w2.view(torch.uint8))
    sf2 = _unblock(out["fc2_weight_sf"], hidden, inter // 32).float()
    want2 = torch.exp2(s2.float() - 127.0).repeat_interleave(block[0], 0)[:hidden]
    want2 = want2.repeat_interleave(block[1] // 32, 1)[:, : inter // 32]
    assert torch.equal(torch.exp2(sf2 - 127.0), want2)
    assert megamoe_pack_shared_expert(w1, s1, w3, s3, w2, s2, 0.0, block)["gate_up_clamp"] is None
    assert megamoe_pack_shared_expert(w1, s1, w3, s3, w2, s2, None, block)["gate_up_clamp"] is None


def test_megamoe_packing_matches_the_engines_of_a_128_block_shared_expert():
    from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import build_shared_expert_weights

    inter, hidden = 1024, 1024
    g = torch.Generator(device=DEV).manual_seed(8)
    w1, s1 = _proj(g, inter, hidden, (128, 128))
    w3, s3 = _proj(g, inter, hidden, (128, 128))
    w2, s2 = _proj(g, hidden, inter, (128, 128))
    pow2 = lambda s: torch.exp2(s.float() - 127.0)  # noqa: E731
    gate_up = SimpleNamespace(
        weight=torch.cat([w1, w3], 0), weight_scale=torch.cat([pow2(s1), pow2(s3)], 0), bias=None
    )
    down = SimpleNamespace(weight=w2, weight_scale=pow2(s2), bias=None)
    mlp = SimpleNamespace(
        gate_up_proj=gate_up, down_proj=down, swiglu_alpha=None, swiglu_beta=None,
        activation=F.silu, swiglu_limit=10.0,
    )  # fmt: skip
    theirs = build_shared_expert_weights(mlp, hidden)
    assert theirs is not None
    mine = megamoe_pack_shared_expert(w1, s1, w3, s3, w2, s2, 10.0, (128, 128))
    for key in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf"):
        assert torch.equal(mine[key].view(torch.uint8), theirs[key].view(torch.uint8)), key
    assert mine["intermediate_size"] == theirs["intermediate_size"]
    assert mine["gate_up_clamp"] == theirs["gate_up_clamp"]


@pytest.mark.parametrize("block", [(32, 48), (32, 16)])
def test_megamoe_packing_refuses_scale_blocks_off_the_32_column_groups(block):
    """A 48-column block would give column 32 the second exponent (it belongs to the first block), a 16-column one
    has two exponents per 32-column group: both refused instead of packed wrong."""
    g = torch.Generator(device=DEV).manual_seed(5)
    w1, s1 = _proj(g, 1024, 1024, (32, 32))
    w2, s2 = _proj(g, 1024, 1024, (32, 32))
    with pytest.raises(ValueError, match="scale block"):
        megamoe_pack_shared_expert(w1, s1, w1, s1, w2, s2, 10.0, block)


def _k32_form(n, k, gen):
    """E4M3 weights with UE8M0 codes per 32x32 block (the checkpoint's form): `(w, per-row codes [N, K/32], packed
    int32 [N, K/128] of the K32 path, R128c4 bytes of the prefill path)`."""
    from tensorrt_llm.quantization.utils.fp8_block_scales import pack_k32_scales

    w = (torch.randn(n, k, generator=gen, device=DEV) * 48).to(E4M3)
    blocks = torch.randint(
        110, 118, (n // 32, k // 32), generator=gen, device=DEV, dtype=torch.uint8
    )
    rows = blocks.repeat_interleave(32, 0).contiguous()
    packed = torch.empty_strided((n, k // 128), (1, n), dtype=torch.int32, device=DEV)
    packed.copy_(pack_k32_scales(blocks))
    return w, rows, packed, torch.ops.trtllm.block_scale_interleave(rows)
