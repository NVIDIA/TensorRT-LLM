# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GPU unit tests for the GLM-5.2 sm_107 three-kernel MoE block (head, tail, and chain)."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="three-kernel MoE tests require a Blackwell-family GPU (sm_100, sm_103, or sm_107)",
)

_H = 6144
_SHARED = 256
_E = 256
_TOPK = 8
_SCALE = 2.5
_EPS = 1e-5
_EMPTY_I32 = -(2**31)
_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_nvfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = _E2M1_LUT.to(codes.device)
    lo = lut[(codes & 0xF).to(torch.int64)]
    hi = lut[((codes >> 4) & 0xF).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * sf


def _head_reference(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    routed_scaling_factor: float,
):
    logits = x.float() @ gate_weight.float().T
    sig = 0.5 * torch.tanh(logits * 0.5) + 0.5
    scores = sig + bias.float()
    _, ids = torch.topk(scores, _TOPK, dim=-1, largest=True, sorted=True)
    picked = sig.gather(-1, ids)
    wts = (picked * routed_scaling_factor / picked.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

    gu = (x.float() @ gate_up_weight.float().T).to(torch.bfloat16).float()
    gate, up = gu[:, :_SHARED], gu[:, _SHARED:]
    h = ((gate * torch.sigmoid(gate)) * up).to(torch.bfloat16)
    return ids.to(torch.int32), wts, h


def _tail_reference(
    h: torch.Tensor,
    down_weight: torch.Tensor,
    slots: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    rank: int,
):
    tokens = residual.shape[0]
    shared_rank = (h[:tokens].float() @ down_weight.float().T).to(torch.bfloat16)
    full = slots.clone()
    full[:tokens, 8 + rank, :] = shared_rank
    summed = full[:tokens].float().sum(dim=1) + residual.float()
    res_out = summed.to(torch.bfloat16)
    rstd = torch.rsqrt((summed * summed).mean(dim=-1, keepdim=True) + eps)
    norm_out = (summed * rstd * gamma.float()).to(torch.bfloat16)
    return norm_out, res_out


def test_moe_head_matches_reference():
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency.kernels.three_kernel import (  # noqa: E501
        head,
    )

    device = torch.device("cuda:0")
    if not head.supported(8, device):
        pytest.skip("GPU has fewer SMs than moe_head requires for T=8")

    gen = torch.Generator(device=device).manual_seed(11)
    gate_weight = (
        torch.randn((_E, _H), device=device, generator=gen, dtype=torch.float32) * 0.02
    ).to(torch.bfloat16)
    # Well-separated biases keep top-8 ordering unambiguous across FP32 rounding paths.
    bias = (torch.arange(_E, device=device, dtype=torch.float32) * 0.01)[
        torch.randperm(_E, device=device, generator=gen)
    ].contiguous()
    gate_up = (
        torch.randn((2 * _SHARED, _H), device=device, generator=gen, dtype=torch.float32) * 0.02
    ).to(torch.bfloat16)
    ho = head.make_handover(device, 8)
    global_scale = 2.0

    for idx, tokens in enumerate((1, 4, 8)):
        tag = 1 + idx
        x = (torch.randn((tokens, _H), device=device, generator=gen, dtype=torch.float32) * 0.5).to(
            torch.bfloat16
        )
        head.moe_head(
            x,
            gate_weight,
            bias,
            gate_up,
            ho["route_ids"],
            ho["route_idw"],
            ho["x_codes"],
            ho["x_sf"],
            ho["x_ready"],
            ho["h"],
            ho["h_ready"],
            tag=tag,
            global_scale=global_scale,
            routed_scaling_factor=_SCALE,
        )
        torch.cuda.synchronize(device)

        ref_ids, ref_wts, ref_h = _head_reference(x, gate_weight, bias, gate_up, _SCALE)
        n = tokens * _TOPK
        got_ids_w = ho["route_ids"][:n].view(tokens, _TOPK)
        got_idw = ho["route_idw"][:n].view(tokens, _TOPK)
        assert torch.all((got_ids_w >> 26) & 63 == tag)
        assert torch.all((got_idw >> 26) & 63 == tag)
        assert torch.equal(got_ids_w & 1023, ref_ids)
        assert torch.equal(got_idw & 1023, ref_ids)

        got_wts = ((got_idw >> 10) & 0xFFFF).to(torch.uint16).view(torch.bfloat16)
        torch.testing.assert_close(got_wts.float(), ref_wts.float(), atol=1e-2, rtol=1e-2)

        assert torch.all(ho["x_ready"][: head.x_writers(tokens)] == tag)
        assert torch.all(ho["h_ready"][: head.h_writers(tokens)] == tag)

        x_deq = _dequant_nvfp4(ho["x_codes"][:tokens], ho["x_sf"][:tokens]) / global_scale
        x_rel = (x_deq - x.float()).norm() / (x.float().norm() + 1e-12)
        assert x_rel < 0.12, f"NVFP4 quantization error too high at T={tokens}: {x_rel:.4f}"

        torch.testing.assert_close(ho["h"][:tokens].float(), ref_h.float(), atol=2e-2, rtol=2e-2)


def test_moe_tail_matches_reference_and_cols192_matches_cols64():
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency.kernels.three_kernel import (  # noqa: E501
        tail,
    )

    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(23)
    down = (
        torch.randn((_H, _SHARED), device=device, generator=gen, dtype=torch.float32) * 0.05
    ).to(torch.bfloat16)
    gamma = (torch.randn((_H,), device=device, generator=gen, dtype=torch.float32) * 0.1 + 1.0).to(
        torch.bfloat16
    )
    rank = 3

    for idx, tokens in enumerate((1, 4, 8)):
        tag64 = 10 + 2 * idx
        tag192 = 11 + 2 * idx
        h = (torch.randn((8, _SHARED), device=device, generator=gen, dtype=torch.float32) * 0.5).to(
            torch.bfloat16
        )
        h_ready64 = torch.full((64,), tag64, dtype=torch.int32, device=device)
        h_ready192 = torch.full((64,), tag192, dtype=torch.int32, device=device)
        residual = (
            torch.randn((tokens, _H), device=device, generator=gen, dtype=torch.float32) * 0.5
        ).to(torch.bfloat16)
        slots = (
            torch.randn((8, 16, _H), device=device, generator=gen, dtype=torch.float32) * 0.05
        ).to(torch.bfloat16)

        xch64 = tail.make_exchange(device, sets=1, hidden=_H)
        xch192 = tail.make_exchange(device, sets=1, hidden=_H)
        for xch in (xch64, xch192):
            xch[0].copy_(slots)
            xch[0, :, 8 + rank, :].view(torch.int32).fill_(_EMPTY_I32)

        norm64, res64 = tail.moe_tail(
            h,
            h_ready64,
            down,
            xch64,
            xch64,
            0,
            residual,
            gamma,
            _EPS,
            rank,
            tag64,
            cols=64,
            mc_out=False,
        )
        norm192, res192 = tail.moe_tail(
            h,
            h_ready192,
            down,
            xch192,
            xch192,
            0,
            residual,
            gamma,
            _EPS,
            rank,
            tag192,
            cols=192,
            mc_out=False,
        )
        torch.cuda.synchronize(device)

        assert torch.equal(norm192, norm64), f"cols=192 norm drifted from cols=64 at T={tokens}"
        assert torch.equal(res192, res64), f"cols=192 residual drifted from cols=64 at T={tokens}"

        ref_norm, ref_res = _tail_reference(h, down, slots, residual, gamma, _EPS, rank)
        torch.testing.assert_close(res192.float(), ref_res.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(norm192.float(), ref_norm.float(), atol=2e-2, rtol=2e-2)

    # Verify the production multimem.st variant compiles and rejects aliasing local xch.
    tail.prepare(device, (4,), cols=192, mc_out=True)
    with pytest.raises(AssertionError, match="mc_out=True"):
        tail.moe_tail(
            h,
            h_ready192,
            down,
            xch192,
            xch192,
            0,
            residual,
            gamma,
            _EPS,
            rank,
            tag192,
            cols=192,
            mc_out=True,
        )


def test_three_kernel_chain_replays_in_cuda_graph():
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency._three_kernel_moe import (  # noqa: E501
        TAIL_COLS,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency.kernels.three_kernel import (  # noqa: E501
        head,
        tail,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels import (
        three_kernel_routed as tkr,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels.three_kernel_routed import (
        op as routed_op,
    )

    device = torch.device("cuda:0")
    if not head.supported(8, device):
        pytest.skip("GPU has fewer SMs than moe_head requires for T=8")

    gen = torch.Generator(device=device).manual_seed(37)
    gate_w = (torch.randn((_E, _H), device=device, generator=gen) * 0.02).to(torch.bfloat16)
    bias = (torch.arange(_E, device=device, dtype=torch.float32) * 0.01).contiguous()
    gate_up = (torch.randn((2 * _SHARED, _H), device=device, generator=gen) * 0.02).to(
        torch.bfloat16
    )
    down = (torch.randn((_H, _SHARED), device=device, generator=gen) * 0.05).to(torch.bfloat16)
    gamma = (torch.randn((_H,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)

    w1c = torch.randint(
        0, 256, (_E, _SHARED, _H // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w3c = torch.randint(
        0, 256, (_E, _SHARED, _H // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w2c = torch.randint(
        0, 256, (_E, _H, _SHARED // 2), dtype=torch.uint8, device=device, generator=gen
    )
    w1s = torch.randint(
        40, 56, (_E, _SHARED, _H // 16), dtype=torch.uint8, device=device, generator=gen
    )
    w3s = torch.randint(
        40, 56, (_E, _SHARED, _H // 16), dtype=torch.uint8, device=device, generator=gen
    )
    w2s = torch.randint(
        40, 56, (_E, _H, _SHARED // 16), dtype=torch.uint8, device=device, generator=gen
    )
    a1 = torch.full((_E,), 0.005, dtype=torch.float32, device=device)
    a2 = torch.full((_E,), 0.01, dtype=torch.float32, device=device)
    rw = routed_op.prepare_weights((w1c, w1s), (w3c, w3s), (w2c, w2s), a1, a1, a2)

    rank = 0
    rows = 4
    tag = 5
    ho = head.make_handover(device, 8)
    xch = tail.make_exchange(device, sets=1, hidden=_H)
    other_slots = (torch.randn((8, 16, _H), device=device, generator=gen) * 0.02).to(torch.bfloat16)

    def _reset_xch():
        xch[0].copy_(other_slots)
        xch[0, :, rank, :].view(torch.int32).fill_(_EMPTY_I32)
        xch[0, :, 8 + rank, :].view(torch.int32).fill_(_EMPTY_I32)

    def _run_chain(x_in, res_in, norm_out, res_out, call_tag: int):
        head.moe_head(
            x_in,
            gate_w,
            bias,
            gate_up,
            ho["route_ids"],
            ho["route_idw"],
            ho["x_codes"],
            ho["x_sf"],
            ho["x_ready"],
            ho["h"],
            ho["h_ready"],
            tag=call_tag,
            global_scale=2.0,
            routed_scaling_factor=_SCALE,
        )
        routed_op.routed_experts(
            ho["x_codes"][:rows],
            ho["x_sf"][:rows],
            ho["route_idw"][: rows * _TOPK].view(rows, _TOPK),
            None,
            rw,
            xch[0].view(-1)[rank * _H :],
            out_row_stride=16 * _H,
            ids_ready=(ho["route_ids"], call_tag),
            x_ready=(ho["x_ready"], call_tag, head.x_writers(rows)),
            ids_packed=True,
            w_late=True,
            extra=tkr.routed_extra(rows),
            grid_ctas=128,
        )
        tail.moe_tail(
            ho["h"],
            ho["h_ready"],
            down,
            xch,
            xch,
            0,
            res_in,
            gamma,
            _EPS,
            rank,
            call_tag,
            norm_out=norm_out,
            residual_out=res_out,
            h_words=head.h_writers(rows),
            cols=TAIL_COLS,
            mc_out=False,
        )

    # Capture two consecutive layers with distinct tags (matching multi-layer decode where
    # consecutive MoE calls on one GPU always advance the tag).
    x_buf = (torch.randn((rows, _H), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    res_buf = (torch.randn((rows, _H), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    mid_norm = torch.empty_like(res_buf)
    mid_res = torch.empty_like(res_buf)
    norm_g = torch.empty_like(res_buf)
    res_g = torch.empty_like(res_buf)
    _reset_xch()
    _run_chain(x_buf, res_buf, mid_norm, mid_res, tag)
    _reset_xch()
    _run_chain(mid_norm, mid_res, norm_g, res_g, tag + 1)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _reset_xch()
        _run_chain(x_buf, res_buf, mid_norm, mid_res, tag)
        _reset_xch()
        _run_chain(mid_norm, mid_res, norm_g, res_g, tag + 1)

    for _ in range(3):
        x_new = (torch.randn((rows, _H), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        res_new = (torch.randn((rows, _H), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        x_buf.copy_(x_new)
        res_buf.copy_(res_new)
        graph.replay()
        got_norm, got_res = norm_g.clone(), res_g.clone()

        eager_mid_n = torch.empty_like(res_buf)
        eager_mid_r = torch.empty_like(res_buf)
        eager_norm = torch.empty_like(res_buf)
        eager_res = torch.empty_like(res_buf)
        _reset_xch()
        _run_chain(x_new, res_new, eager_mid_n, eager_mid_r, tag + 2)
        _reset_xch()
        _run_chain(eager_mid_n, eager_mid_r, eager_norm, eager_res, tag + 3)
        torch.cuda.synchronize(device)

        assert torch.equal(got_norm, eager_norm), "CUDA graph norm_out drifted from eager"
        assert torch.equal(got_res, eager_res), "CUDA graph residual_out drifted from eager"
