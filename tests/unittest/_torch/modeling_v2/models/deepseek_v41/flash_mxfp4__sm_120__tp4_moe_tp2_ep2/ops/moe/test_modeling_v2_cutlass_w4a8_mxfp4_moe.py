# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for the cutlass_w4a8_mxfp4_moe entry: the engine's CUTLASS W4A8 MXFP4 x MXFP8 fused MoE against its fp32
reference, on this target's expert window and intermediate slice.

Weights are drawn as random packed E2M1 bytes with UE8M0 exponents in a 3-wide window, so both sides read
bit-identical operands; the activations are `mxfp8_quantize`'s torch reference of random bf16 rows (exact MXFP8). The
exponent window puts the FC1 outputs at a standard deviation near 4 (K = 5120, E[e2m1^2] = 8.56), so the SwiGLU limit
of 10 clamps a few percent of the gate and up values. The routing is random over all 384 experts, so about half the
picks fall outside the window (they must contribute nothing, and rows without a local pick must be exactly zero).

Gate (`assert_within_ulp`): 8 bf16 ulp of the row's magnitude per element, 4 ulp of relative RMS -- the sibling
MXFP4 x MXFP8 entry's gate (`mxe4m3_mxe2m1_block_scale_moe_runner`, measured 2.0 / 0.87 ulp there), which models the
same FC1-output MXFP8 requantization. Not yet measured on SM120: this kernel also stages the FC1 output and the
activation in bf16 before requantizing (not modelled), and the first GPU run records the worst figures here.

`load_routed_experts` is checked separately: the buffers it fills decode to the checkpoint's own slices (the layout is
a reorder of bytes, so the check is bit-exact).
"""

from types import SimpleNamespace

import pytest
import torch

__extra_import_path__ = ["../../..", "../../../../.."]  # _v41_util; _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.catalog.moe.mxe4m3_mxe2m1_block_scale_moe_runner import (  # noqa: E501
    dequantize_mxfp4,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.moe_weights import (  # noqa: E501
    load_routed_experts,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_mxfp4__sm_120__tp4_moe_tp2_ep2.ops.moe.cutlass_w4a8_mxfp4_moe import (  # noqa: E501
    cutlass_w4a8_mxfp4_moe,
    dequant_mxfp4_prepared,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the sm_120 target's entry (CUTLASS W4A8 MXFP4 x MXFP8 MoE)",
)

_EXP_LO, _EXP_HI = 120, 123  # UE8M0 window of the random weights (see the module docstring)


def _swizzled(exps: torch.Tensor) -> torch.Tensor:
    """`[E, rows, cols]` uint8 exponents -> per expert 128x4-swizzled, viewed as int32 `[E, rows, cols / 4]`."""
    return (
        torch.ops.trtllm.block_scale_interleave(exps.contiguous())
        .view(exps.shape)
        .view(torch.int32)
    )


def _weights(e, rows, k, gen):
    packed = torch.randint(0, 256, (e, rows, k // 2), dtype=torch.uint8, device=DEV, generator=gen)
    exps = torch.randint(
        _EXP_LO, _EXP_HI, (e, rows, k // 32), dtype=torch.uint8, device=DEV, generator=gen
    )
    return packed.view(torch.int64), _swizzled(exps)


def _call_args(s, gen):
    h, i, local, n, k = s["hidden"], s["inter"], s["local"], s["n"], s["top_k"]
    w31, w31_sf = _weights(local, 2 * i, h, gen)
    w2, w2_sf = _weights(local, h, i, gen)
    x = torch.randn(n, h, generator=gen, device=DEV).bfloat16()
    xq, xsf = mxfp8_quantize.reference(x, True, 128)
    ids = torch.argsort(torch.rand(n, s["experts"], generator=gen, device=DEV), dim=1)[:, :k].to(
        torch.int32
    )
    w = torch.rand(n, k, generator=gen, device=DEV) + 0.1
    w = (w / w.sum(-1, keepdim=True) * 1.5).contiguous()
    ones = torch.ones(local, dtype=torch.float32, device=DEV)
    limit = torch.full((local,), s["limit"], dtype=torch.float32, device=DEV)
    ep_size = s["experts"] // local
    return (xq, xsf, ids, w, w31, w31_sf, w2, w2_sf, ones, ones, limit, ep_size, s["ep_rank"], s["tp_size"],
            s["tp_rank"])  # fmt: skip


@pytest.mark.parametrize(
    "cell", cutlass_w4a8_mxfp4_moe.CELLS, ids=[c.why[:44] for c in cutlass_w4a8_mxfp4_moe.CELLS]
)
def test_cutlass_w4a8_mxfp4_moe_cells(cell, certifying):  # noqa: F811
    certifying(cutlass_w4a8_mxfp4_moe)
    args = _call_args(cell.spec, gen_for(cell))
    y = cutlass_w4a8_mxfp4_moe(*args)
    ref = cutlass_w4a8_mxfp4_moe.reference(*args)
    assert y.dtype == torch.bfloat16 and y.shape == (cell.spec["n"], cell.spec["hidden"])
    assert_within_ulp(y, ref, element_ulp=8, rms_ulp=4)


def test_guard_refuses_row_major_input_scales():
    """`mxfp8_quantize(x, False, ...)`'s row-major scales would be read as swizzled ones."""
    spec = dict(cutlass_w4a8_mxfp4_moe.CELLS[1].spec)
    args = list(_call_args(spec, torch.Generator(device=DEV).manual_seed(2)))
    x = torch.randn(spec["n"], spec["hidden"], device=DEV).bfloat16()
    args[0], args[1] = mxfp8_quantize.reference(x, False, 128)
    with validating(cutlass_w4a8_mxfp4_moe), pytest.raises(AssertionError, match="x_sf"):
        cutlass_w4a8_mxfp4_moe(*args)


def _ckpt_value(sw: dict, key: str) -> torch.Tensor:
    """fp32 value of one checkpoint MXFP4 tensor (int8 packed E2M1, the low nibble first; UE8M0 per 32)."""
    b = sw[key + ".weight"].view(torch.uint8).to(DEV)
    codes = torch.stack([b & 0xF, b >> 4], -1).reshape(b.shape[0], -1)
    return dequantize_mxfp4(codes, sw[key + ".scale"].view(torch.uint8).to(DEV))


def test_loaded_experts_decode_to_the_checkpoint_slices():
    """`load_routed_experts` on a small checkpoint-format bank: every loaded expert of every (moe tp, moe ep) rank
    decodes to its checkpoint expert's w3 rows then w1 rows of that rank's intermediate slice (FC1), and to the
    slice's columns of w2 (FC2)."""
    gen = torch.Generator(device=DEV).manual_seed(3)
    experts, hidden, inter, tp, ep = 6, 512, 512, 2, 2
    local, i = experts // ep, inter // tp
    sw = {}
    for e in range(experts):
        for n, (rows, k) in {
            "w1": (inter, hidden),
            "w3": (inter, hidden),
            "w2": (hidden, inter),
        }.items():
            key = f"ffn.experts.{e}.{n}"
            sw[key + ".weight"] = torch.randint(
                -128, 128, (rows, k // 2), dtype=torch.int8, device=DEV, generator=gen
            ).cpu()
            exps = torch.randint(
                110, 140, (rows, k // 32), dtype=torch.uint8, device=DEV, generator=gen
            )
            sw[key + ".scale"] = exps.cpu().view(torch.float8_e8m0fnu)
    for tr in range(tp):
        for er in range(ep):
            moe = SimpleNamespace(
                cfg=SimpleNamespace(swiglu_limit=10.0), inter=i, tp_rank=tr, local=local, offset=er * local,
                w31=torch.empty(local, 2 * i, hidden // 16, dtype=torch.int64, device=DEV),
                w31_sf=torch.empty(local, 2 * i, hidden // 128, dtype=torch.int32, device=DEV),
                w2=torch.empty(local, hidden, i // 16, dtype=torch.int64, device=DEV),
                w2_sf=torch.empty(local, hidden, i // 128, dtype=torch.int32, device=DEV),
                unit=torch.empty(local, device=DEV), limit=torch.empty(local, device=DEV),
            )  # fmt: skip
            load_routed_experts(moe, sw, "ffn.experts.", DEV)
            assert bool((moe.unit == 1).all()) and bool((moe.limit == 10.0).all())
            sl = slice(tr * i, (tr + 1) * i)
            for le in range(local):
                p = f"ffn.experts.{er * local + le}."
                fc1 = torch.cat([_ckpt_value(sw, p + "w3")[sl], _ckpt_value(sw, p + "w1")[sl]])
                assert torch.equal(dequant_mxfp4_prepared(moe.w31[le], moe.w31_sf[le]), fc1)
                fc2 = _ckpt_value(sw, p + "w2")[:, sl]
                assert torch.equal(dequant_mxfp4_prepared(moe.w2[le], moe.w2_sf[le]), fc2)
