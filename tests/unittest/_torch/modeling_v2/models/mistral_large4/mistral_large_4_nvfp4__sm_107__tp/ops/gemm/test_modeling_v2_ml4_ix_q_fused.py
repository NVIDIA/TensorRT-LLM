# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU tests for single-launch fused Indexer Q (`ml4_ix_q_fused`)."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm.ml4_ix_q_fused import (  # noqa: E501
    HEAD_DIM,
    HEADS,
    K_IN,
    N_OUT,
    ROPE_DIM,
    IxQFusedConfig,
    ml4_ix_q_fused,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)


def _make_inputs(m: int, seed: int, *, rope: bool = True, max_pos: int = 65536):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen).contiguous()
    ln_w = (
        torch.rand((K_IN,), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 0.88
    ).to(torch.bfloat16)
    ln_b = (torch.randn((K_IN,), dtype=torch.float32, device="cuda", generator=gen) * 0.05).to(
        torch.bfloat16
    )
    w_bf16 = torch.randn((N_OUT, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen)
    w, ws = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(w_bf16, True)
    wp = (
        torch.randn((HEADS, K_IN), dtype=torch.bfloat16, device="cuda", generator=gen) * 0.02
    ).contiguous()
    pos = torch.randint(0, max_pos, (m,), dtype=torch.int32, device="cuda", generator=gen)
    pos[0] = max_pos - 1
    ssmax_s = (
        torch.rand((HEADS,), dtype=torch.float32, device="cuda", generator=gen) * 0.11 - 0.045
    ).to(torch.bfloat16)
    ssmax_b = (
        torch.rand((HEADS,), dtype=torch.float32, device="cuda", generator=gen) * 0.07 + 0.975
    ).to(torch.bfloat16)
    if rope:
        theta = torch.randn(
            (max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda", generator=gen
        )
        cos_sin = torch.cat(
            [
                torch.cos(theta).to(torch.bfloat16).float(),
                torch.sin(theta).to(torch.bfloat16).float(),
            ],
            dim=-1,
        ).contiguous()
    else:
        cos_sin = torch.cat(
            [
                torch.ones((max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda"),
                torch.zeros((max_pos, ROPE_DIM // 2), dtype=torch.float32, device="cuda"),
            ],
            dim=-1,
        ).contiguous()
    kw = torch.zeros((m, HEAD_DIM + HEADS), dtype=torch.bfloat16, device="cuda")
    kw[:, HEAD_DIM:] = (x.float() @ wp.float().t()).to(torch.bfloat16)
    return dict(
        x=x,
        ln_w=ln_w,
        ln_b=ln_b,
        w=w,
        ws=ws,
        wp=wp,
        kw_w=kw[:, HEAD_DIM:],
        pos=pos,
        ssmax_s=ssmax_s,
        ssmax_b=ssmax_b,
        cos_sin=cos_sin,
        eps=1e-6,
        weight_scale=1.0 / math.sqrt(HEAD_DIM),
    )


def _assert_parity(q_fp8, weights, ref_q_fp8, ref_weights) -> None:
    eff = q_fp8.float() * weights.unsqueeze(-1)
    ref_eff = ref_q_fp8.float() * ref_weights.unsqueeze(-1)
    rel_rms = (eff - ref_eff).pow(2).mean().sqrt() / (ref_eff.pow(2).mean().sqrt() + 1e-8)
    assert rel_rms.item() < 0.015, f"effective indexer Q rel_rms too high: {rel_rms.item():.6f}"
    w_rel = (weights - ref_weights).abs().max() / (ref_weights.abs().max() + 1e-8)
    assert w_rel.item() < 0.02, f"weights max rel diff too high: {w_rel.item():.6f}"


@pytest.mark.parametrize(
    "cell", ml4_ix_q_fused.CELLS, ids=[c.why[:48] for c in ml4_ix_q_fused.CELLS]
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_ix_q_fused)
    m, rope = cell.spec["m"], cell.spec["rope"]
    inp = _make_inputs(m, seed=1200 + m * 7 + int(rope), rope=rope)
    q_out = torch.empty((m, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((m, HEADS), dtype=torch.float32, device="cuda")
    args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        inp["pos"],
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    ref_q, ref_w = ml4_ix_q_fused.reference(*args, wp=inp["wp"])
    assert ml4_ix_q_fused(*args, wp=inp["wp"], kw_w=inp["kw_w"])
    _assert_parity(q_out, w_out, ref_q, ref_w)


def test_external_kw_w_and_cuda_graph_replay() -> None:
    """External `kw_w` mode (L2 reduction) and CUDA-graph replay match reference."""
    inp = _make_inputs(4, seed=901, rope=True)
    q_out = torch.empty((4, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((4, HEADS), dtype=torch.float32, device="cuda")
    args = (
        inp["x"],
        inp["ln_w"],
        inp["ln_b"],
        inp["eps"],
        inp["w"],
        inp["ws"],
        inp["pos"],
        inp["ssmax_s"],
        inp["ssmax_b"],
        inp["cos_sin"],
        inp["weight_scale"],
        q_out,
        w_out,
    )
    l2_cfg = IxQFusedConfig("l2", 6, 4, False, True, False)
    ref_q, ref_w = ml4_ix_q_fused.reference(*args, kw_w=inp["kw_w"])
    assert ml4_ix_q_fused(*args, kw_w=inp["kw_w"], cfg=l2_cfg)
    _assert_parity(q_out, w_out, ref_q, ref_w)

    assert ml4_ix_q_fused(*args, wp=inp["wp"])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert ml4_ix_q_fused(*args, wp=inp["wp"])
    for step in range(3):
        fresh = _make_inputs(4, seed=1000 + step, rope=True)
        inp["x"].copy_(fresh["x"])
        inp["pos"].copy_(fresh["pos"])
        inp["wp"].copy_(fresh["wp"])
        graph.replay()
        torch.cuda.synchronize()
        rq, rw = ml4_ix_q_fused.reference(*args, wp=inp["wp"])
        _assert_parity(q_out, w_out, rq, rw)
