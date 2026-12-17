# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CTX_SE_GEMM_SWIGLU_EPI: the shared expert's gate_up GEMM with the SwiGLU + MXFP8 epilogue (CuTe DSL, SM107).

q and every scale byte, pad rows included, equal the pinned cuBLASLt gate_up + minimax_m31_swiglu_oai_mxfp8 pair at
row counts in each pinned band; the interleaved weight is the [gate; up] weight in 32-row blocks with its swizzled
scales moved with the rows, and the in-place interleave keeps calls through the module (the fallback path) bitwise
the [gate | up] GEMM output. Skipped off SM107."""

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107, reason="SM107 (Rubin) only"
)
N, K = 6144, 6144  # the shared expert's gate_up (d 3072)


def _modules():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx import (  # noqa: E501
        modeling,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx.kernels import (  # noqa: E501
        gemm_swiglu_mxfp8_sm107 as gs,
    )

    return modeling, gs


def _weight(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w, w_sf = torch.ops.trtllm.mxfp8_quantize(
        (torch.randn(N, K, device="cuda", generator=gen) * 0.03).to(torch.bfloat16), True
    )
    return w, w_sf.view(torch.uint8), gen


def _act(m, gen):
    x = torch.randn(m, K, device="cuda", generator=gen)
    e = torch.randint(-6, 7, (m, K // 32, 1), device="cuda", generator=gen).float()
    act, act_sf = torch.ops.trtllm.mxfp8_quantize(
        (x.view(m, K // 32, 32) * torch.exp2(e)).view(m, K).to(torch.bfloat16), True
    )
    return act, act_sf.view(torch.uint8)


def _pinned_pair(act, act_sf, w, w_sf, pins):
    m, d = act.shape[0], N // 2
    h1 = family_ops().minimax_m31_mxfp8_cublaslt_gemm(act, act_sf, w, w_sf, pins)
    q = torch.empty(m, d, dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.empty((m + 127) // 128 * 128 * d // 32, dtype=torch.uint8, device="cuda")
    family_ops().minimax_m31_swiglu_oai_mxfp8(h1, q, sf, None)
    return h1, q, sf


def _fused(gs, act, act_sf, w, w_sf):
    m, d = act.shape[0], N // 2
    q = torch.empty(m, d, dtype=torch.float8_e4m3fn, device="cuda")
    sf = torch.full(((m + 127) // 128 * 128 * d // 32,), 0xAB, dtype=torch.uint8, device="cuda")
    alpha = torch.ones(1, dtype=torch.float32, device="cuda")
    gs.GateUpSwigluMxfp8("t256_c21_clc_n").run(act, act_sf, w, w_sf, alpha, q, sf)
    torch.cuda.synchronize()
    return q, sf


def test_bitwise_vs_pinned_pair():
    modeling, gs = _modules()
    w, w_sf, gen = _weight(3)
    wi, wsfi = gs.interleave_gate_up(w, w_sf)
    perm = gs.gate_up_permutation(N, w.device)
    assert torch.equal(wi.view(torch.uint8), w.view(torch.uint8)[perm])
    off = gs._sf_offsets(N, K // 32, w.device)
    assert torch.equal(wsfi[off], w_sf[off][perm])
    bands = modeling._MXFP8_CUBLASLT_PINS[(N, K)]
    for m in (1024, 5461, 16383):
        band = next(b for b in bands if b[0] <= m <= b[1])
        act, act_sf = _act(m, gen)
        _, q_ref, sf_ref = _pinned_pair(act, act_sf, w, w_sf, list(band[2]))
        q, sf = _fused(gs, act, act_sf, wi, wsfi)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), f"q differs at M={m}"
        assert torch.equal(sf, sf_ref), f"scales differ at M={m}"


class _PinnedGateUp(torch.nn.Module):
    """A gate_up projection on the pinned cuBLASLt MXFP8 GEMM (the fallback path's GEMM)."""

    def __init__(self, w, w_sf, pins):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(w_sf, requires_grad=False)
        self.pins = pins

    def forward(self, act, act_sf):
        return family_ops().minimax_m31_mxfp8_cublaslt_gemm(
            act, act_sf, self.weight, self.weight_scale, self.pins
        )


def test_in_place_weights_keep_fallback_bitwise():
    """The gate_up weight is interleaved in place (no copy); calls through the module still return the [gate | up]
    columns bit for bit, and the fused GEMM on the module's own tensors equals the pinned pair."""
    modeling, gs = _modules()
    w, w_sf, gen = _weight(5)
    pins = list(modeling._MXFP8_CUBLASLT_PINS[(N, K)][0][2])
    gate_up = _PinnedGateUp(w.clone(), w_sf.clone(), pins)
    cases = []
    for m in (1024, 3000):
        act, act_sf = _act(m, gen)
        cases.append((act, act_sf, *_pinned_pair(act, act_sf, w, w_sf, pins)))
    ptr = gate_up.weight.data_ptr()
    w_il, w_sf_il = modeling._se_gemm_swiglu_weights(gate_up)
    assert gate_up.weight.data_ptr() == ptr and w_il.data_ptr() == ptr
    exp_w, exp_sf = gs.interleave_gate_up(w, w_sf)
    assert torch.equal(w_il.view(torch.uint8), exp_w.view(torch.uint8))
    assert torch.equal(w_sf_il.reshape(-1), exp_sf.reshape(-1))
    assert modeling._se_gemm_swiglu_weights(gate_up)[0].data_ptr() == ptr
    for act, act_sf, h1_ref, q_ref, sf_ref in cases:
        m = act.shape[0]
        assert torch.equal(gate_up(act, act_sf), h1_ref), (
            f"fallback gate_up output differs at M={m}"
        )
        q, sf = _fused(gs, act, act_sf, w_il, w_sf_il)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8)), f"q differs at M={m}"
        assert torch.equal(sf, sf_ref), f"scales differ at M={m}"
