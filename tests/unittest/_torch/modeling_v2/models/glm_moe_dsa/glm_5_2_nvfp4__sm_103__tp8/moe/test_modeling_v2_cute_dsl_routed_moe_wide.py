# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The wide (9-24 rows) routed_moe variants against the 8-row kernels, row by row, bit for bit.

One GLM-5.3 TP8 rank's MoE layer (256 experts, hidden 6144, intermediate 256 per rank, top-8)
with random checkpoint-format NVFP4 experts through the loader's own shuffle. For 9..24 rows, the
wide call's finalized rows, raw FC2 rows and routing weights must equal the 8-row kernel's for the
same rows run in calls of at most 8 rows (the expert-cluster schedule computes every row
independently: no split-K, independent MMA columns); calls of at most 8 rows keep the 8-row
schedule.
"""

from types import SimpleNamespace

import pytest
import torch

E, INTER, H, TOPK = 256, 256, 6144, 8

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)


def _routed_moe():
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tp8.kernels.routed_moe import (  # noqa: E501
        routed_moe,
    )

    return routed_moe


class _Leaf(torch.nn.Module):
    def __init__(self, tensors):
        super().__init__()
        for name, t in tensors.items():
            self.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))


@pytest.fixture(scope="module")
def runner():
    from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEBaseMethod

    gen = torch.Generator(device="cuda").manual_seed(20261125)

    def sf(*shape):
        return torch.randint(
            0x30, 0x40, shape, dtype=torch.uint8, device="cuda", generator=gen
        ).view(torch.float8_e4m3fn)

    ns = SimpleNamespace(
        w3_w1_weight=torch.randint(
            0, 256, (E, 2 * INTER, H // 2), dtype=torch.uint8, device="cuda", generator=gen
        ),
        w2_weight=torch.randint(
            0, 256, (E, H, INTER // 2), dtype=torch.uint8, device="cuda", generator=gen
        ),
        w3_w1_weight_scale=sf(E, 2 * INTER, H // 16),
        w2_weight_scale=sf(E, H, INTER // 16),
        is_gated_activation=True,
        bias=False,
    )
    NVFP4TRTLLMGenFusedMoEBaseMethod()._shuffle_all_experts(ns)
    wgs1 = 140.0 * (0.8 + 0.4 * torch.rand(E, device="cuda", generator=gen))
    wgs2 = 140.0 * (0.8 + 0.4 * torch.rand(E, device="cuda", generator=gen))
    x_gs, h_gs = 448.0 * 6.0 / 8.0, 448.0 * 6.0 / 32.0
    alpha1 = (1.0 / (x_gs * wgs1)).float().contiguous()
    leaf = _Leaf(
        dict(
            w3_w1_weight=ns.w3_w1_weight,
            w2_weight=ns.w2_weight,
            w3_w1_weight_scale=ns.w3_w1_weight_scale,
            w2_weight_scale=ns.w2_weight_scale,
            fc31_alpha=alpha1,
            fc31_scale_c=(h_gs * alpha1).float().contiguous(),
            fc2_alpha=(1.0 / (h_gs * wgs2)).float().contiguous(),
            fc31_input_scale=torch.tensor([x_gs], dtype=torch.float32, device="cuda"),
        )
    )
    bias = (0.01 * torch.randn(E, device="cuda", generator=gen)).to(torch.bfloat16)
    return _routed_moe().RoutedMoe(leaf, bias)


def _inputs(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(1000 + seed)
    x = torch.randn(rows, H, device="cuda", generator=gen).to(torch.bfloat16)
    logits = torch.randn(rows, E, device="cuda", generator=gen).float()
    return x.contiguous(), logits.contiguous()


def _call(runner, x, logits, finalize):
    if finalize:
        return runner(x, logits, do_finalize=True).clone()
    return [t.clone() for t in runner(x, logits, do_finalize=False)]


def _chunked(runner, x, logits, chunk):
    fin, rows, scales = [], [], []
    for s in range(0, x.shape[0], chunk):
        xs, ls = x[s : s + chunk].contiguous(), logits[s : s + chunk].contiguous()
        fin.append(_call(runner, xs, ls, True))
        r, sc, _ = _call(runner, xs, ls, False)
        rows.append(r)
        scales.append(sc)
    return torch.cat(fin), torch.cat(rows), torch.cat(scales)


def _bits(t):
    return t.contiguous().view(torch.int16)


def test_schedules(runner):
    for rows in range(1, 9):
        assert runner.schedule(rows, True) in ("xc", "v6")
    for rows in range(9, 25):
        assert runner.schedule(rows, True) == "xcw"
        assert runner.schedule(rows, False) == "xcw"
        assert runner.schedule(rows, False, True) == "none"
    assert runner.schedule(25, True) == "none"


@pytest.mark.parametrize("rows", [9, 12, 13, 16, 17, 18, 21, 24])
@pytest.mark.parametrize("seed", [0, 1])
def test_wide_rows_match_8_row_kernel_bitwise(runner, rows, seed):
    x, logits = _inputs(rows, seed)
    fin = _call(runner, x, logits, True)
    raw_rows, raw_scales, raw_idx = _call(runner, x, logits, False)
    ref_fin, ref_rows, ref_scales = _chunked(runner, x, logits, 8)
    assert torch.equal(_bits(fin), _bits(ref_fin))
    assert torch.equal(_bits(raw_rows), _bits(ref_rows))
    assert torch.equal(_bits(raw_scales), _bits(ref_scales))
    assert torch.equal(raw_idx.flatten().cpu(), torch.arange(rows * TOPK, dtype=torch.int32))
    if seed == 0:
        one_fin, one_rows, one_scales = _chunked(runner, x, logits, 1)
        assert torch.equal(_bits(fin), _bits(one_fin))
        assert torch.equal(_bits(raw_rows), _bits(one_rows))
