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
"""GPU unit tests for the GLM-5.2 sm_103 TP8 hop-routing head and K2 routed integration."""

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="three_kernel_hop_route requires a Blackwell-family GPU (sm_100, sm_103, or sm_107)",
)

HID = 6144
INTER = 256
EXPERTS = 256
TOPK = 8
RANKS = 8
N_BUF = 3
SENT = -2147483648  # 0x80000000


def _load_ops():
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tp8.kernels.three_kernel_hop_route import (  # noqa: E501
        hop_route as hr,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels.three_kernel_routed import (
        op as routed_op,
    )

    return hr, routed_op


def _reference_hop_and_route(
    partials: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    router_w: torch.Tensor,
    bias: torch.Tensor,
    *,
    routed_scaling_factor: float = 2.5,
    fact: bool = True,
):
    """Plain-PyTorch reference matching GlmMoeHopRoute's hop, RMSNorm, and top-8 routing."""
    # Sum 8 rank partials in rank order in FP32, round to BF16, add residual, round to BF16.
    summed = partials.float().sum(dim=1).to(torch.bfloat16)
    res_out = (summed.float() + residual.float()).to(torch.bfloat16)
    # RMSNorm matches the kernel's bf16(res_out^2) mean + eps.
    sq = (res_out.float() ** 2).to(torch.bfloat16).float().mean(dim=-1, keepdim=True)
    rr = torch.rsqrt(sq + eps)
    norm_out = ((res_out.float() * rr) * gamma.float()).to(torch.bfloat16)

    if fact:
        x_router = (res_out.float() * gamma.float()).to(torch.bfloat16)
        logits = (x_router.float() @ router_w.float().T) * rr
    else:
        logits = norm_out.float() @ router_w.float().T
    sig = 0.5 * torch.tanh(0.5 * logits) + 0.5
    score = sig + bias.unsqueeze(0)
    top_idx = torch.topk(score, TOPK, dim=-1, largest=True, sorted=True).indices
    top_sig = sig.gather(1, top_idx)
    wt = (top_sig * routed_scaling_factor / top_sig.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    return res_out, norm_out, top_idx, wt


def _dequant_nvfp4_rows(codes: torch.Tensor, sf: torch.Tensor, global_scale: float) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=codes.device,
        dtype=torch.float32,
    )
    lo = lut[(codes & 0x0F).to(torch.int64)]
    hi = lut[((codes >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack([lo, hi], dim=-1).reshape(codes.shape[0], -1)
    scales = sf.view(torch.float8_e4m3fn).float() / global_scale
    return vals * scales.repeat_interleave(16, dim=-1)


def _unpack_bf16_bits(u16: torch.Tensor) -> torch.Tensor:
    return u16.to(torch.int16).view(torch.bfloat16).float()


def _make_transport(device: torch.device, t_max: int):
    """Allocate a simulated 3-buffer Lamport transport initialized to the 0x80000000 sentinel."""
    ws = torch.empty((N_BUF, t_max, RANKS, HID), dtype=torch.bfloat16, device=device)
    ws.view(torch.int32).fill_(SENT)
    flags = torch.zeros(4, dtype=torch.int32, device=device)
    return ws, flags


def test_hop_route_matches_reference_and_rotates_transport() -> None:
    hr, _ = _load_ops()
    device = torch.device("cuda")
    torch.manual_seed(0)

    ws, flags = _make_transport(device, hr.T_MAX)
    ho = hr.make_handover(device)
    gamma = (torch.randn(HID, device=device) * 0.25 + 1.0).to(torch.bfloat16)
    router_w = (torch.randn((EXPERTS, HID), device=device) * 0.05).to(torch.bfloat16)
    bias = torch.randn(EXPERTS, device=device, dtype=torch.float32) * 0.05
    eps = 1e-5
    gsf = 12.0

    # Run across 4 consecutive calls (rotating through all 3 Lamport buffers and wrapping around),
    # covering rows 1, 4, 6, 8 and both fact=False and fact=True.
    calls = [(1, 3, False), (4, 7, True), (6, 11, True), (8, 15, True)]
    prev_clear_bytes = 0
    for step, (rows, tag, fact) in enumerate(calls):
        cur = step % N_BUF
        partials = (torch.randn((rows, RANKS, HID), device=device) * 0.1).to(torch.bfloat16)
        residual = (torch.randn((rows, HID), device=device) * 0.2).to(torch.bfloat16)
        # Ensure no 32-bit word accidentally equals the Lamport sentinel 0x80000000.
        ws[cur, :rows].copy_(partials)
        w32 = ws[cur, :rows].view(torch.int32)
        w32[w32 == SENT] = 0
        partials = ws[cur, :rows].clone()

        res_out = torch.empty_like(residual)
        norm_out = torch.empty_like(residual)
        hr.hop_route(
            ws,
            flags,
            residual,
            gamma,
            eps,
            router_w,
            bias,
            res_out,
            norm_out,
            ho["route_ids"],
            ho["route_idw"],
            ho["x_codes"],
            ho["x_sf"],
            ho["x_ready"],
            tag=tag,
            global_scale=gsf,
            fact=fact,
        )
        torch.cuda.synchronize()

        ref_res, ref_norm, ref_ids, ref_wt = _reference_hop_and_route(
            partials, residual, gamma, eps, router_w, bias, fact=fact
        )
        assert (res_out.float() - ref_res.float()).abs().max().item() <= 1e-2
        assert (norm_out.float() - ref_norm.float()).abs().max().item() <= 2e-2

        # Verify tagged routing words (ids, weights, tags) and x_ready words.
        r_ids = ho["route_ids"][: rows * TOPK].view(rows, TOPK)
        r_idw = ho["route_idw"][: rows * TOPK].view(rows, TOPK)
        assert torch.all((r_ids >> 26) == tag)
        assert torch.all((r_idw >> 26) == tag)
        assert torch.all(ho["x_ready"] == tag)

        got_ids = r_ids & 0x3FF
        got_ids2 = r_idw & 0x3FF
        assert torch.equal(got_ids, got_ids2)
        got_wt = _unpack_bf16_bits((r_idw >> 10) & 0xFFFF)
        assert torch.equal(got_ids, ref_ids.to(torch.int32))
        assert (got_wt - ref_wt.float()).abs().max().item() <= 2e-2

        # Verify NVFP4 activations dequantize close to norm_out.
        deq = _dequant_nvfp4_rows(ho["x_codes"][:rows], ho["x_sf"][:rows], gsf)
        rel_err = (deq - norm_out.float()).norm() / norm_out.float().norm().clamp_min(1e-6)
        assert rel_err.item() < 0.12

        # Verify Lamport protocol state advanced and previous dirty buffer was cleared to SENT.
        f = flags.cpu().tolist()
        assert f[0] == (cur + 1) % N_BUF
        assert f[1] == rows * RANKS * HID * 2
        assert f[2] == 0
        if prev_clear_bytes > 0:
            dirty = (cur + 2) % N_BUF
            cleared = ws[dirty].view(torch.int32).reshape(-1)[: prev_clear_bytes // 4]
            assert torch.all(cleared == SENT)
        prev_clear_bytes = f[1]


def test_hop_route_into_k2_cuda_graph_replay() -> None:
    """Capture a 2-layer alternating-tag hop_route -> K2 (red_out=1, xpf=2, trig_late=1) chain in a
    CUDA graph and verify 3 consecutive replays across the rotating 3-buffer Lamport transport."""
    hr, routed_op = _load_ops()
    device = torch.device("cuda")
    torch.manual_seed(7)

    rows = 6
    tags = (19, 20)
    eps = 1e-5
    gsf = 12.0

    # Synthetic NVFP4 routed expert weights (small values for clean numerics).
    w1_c = torch.randint(0, 256, (EXPERTS, INTER, HID // 2), dtype=torch.uint8, device=device)
    w3_c = torch.randint(0, 256, (EXPERTS, INTER, HID // 2), dtype=torch.uint8, device=device)
    w2_c = torch.randint(0, 256, (EXPERTS, HID, INTER // 2), dtype=torch.uint8, device=device)
    one_e4m3 = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=device).view(torch.uint8).item()
    w1_s = torch.full((EXPERTS, INTER, HID // 16), one_e4m3, dtype=torch.uint8, device=device)
    w3_s = torch.full((EXPERTS, INTER, HID // 16), one_e4m3, dtype=torch.uint8, device=device)
    w2_s = torch.full((EXPERTS, HID, INTER // 16), one_e4m3, dtype=torch.uint8, device=device)
    alpha = torch.full((EXPERTS,), 1.0 / 64.0, dtype=torch.float32, device=device)
    routed_w = routed_op.prepare_weights(
        (w1_c, w1_s), (w3_c, w3_s), (w2_c, w2_s), alpha, alpha, alpha
    )

    ws, flags = _make_transport(device, hr.T_MAX)
    ho = hr.make_handover(device)
    gamma = (torch.randn(HID, device=device) * 0.25 + 1.0).to(torch.bfloat16)
    router_w = (torch.randn((EXPERTS, HID), device=device) * 0.05).to(torch.bfloat16)
    bias = torch.randn(EXPERTS, device=device, dtype=torch.float32) * 0.05
    residual = (torch.randn((rows, HID), device=device) * 0.2).to(torch.bfloat16)
    res_out = torch.empty_like(residual)
    norm_out = torch.empty_like(residual)
    acc = torch.zeros((rows, HID), dtype=torch.float32, device=device)
    # Shared-expert dummy weights for xpf=2 L2 prefetch.
    shared_gu = torch.zeros((512, HID), dtype=torch.bfloat16, device=device)
    shared_dn = torch.zeros((HID, 256), dtype=torch.bfloat16, device=device)

    extra = {"act_words": 1, "act_t": 1, "act_hint": 0, "xpf": 2, "red_out": 1, "trig_late": 1}

    def _run_layer(layer_tag: int):
        acc.zero_()
        hr.hop_route(
            ws,
            flags,
            residual,
            gamma,
            eps,
            router_w,
            bias,
            res_out,
            norm_out,
            ho["route_ids"],
            ho["route_idw"],
            ho["x_codes"],
            ho["x_sf"],
            ho["x_ready"],
            tag=layer_tag,
            global_scale=gsf,
        )
        routed_op.routed_experts(
            ho["x_codes"][:rows],
            ho["x_sf"][:rows],
            ho["route_idw"][: rows * TOPK].view(rows, TOPK),
            None,
            routed_w,
            acc,
            ids_ready=(ho["route_ids"], layer_tag),
            x_ready=(ho["x_ready"], layer_tag, hr.hop_route_writers(rows)),
            ids_packed=True,
            w_late=True,
            extra=extra,
            grid_ctas=128,
            xpf=(shared_gu, shared_gu.numel() * shared_gu.element_size()),
            xpf2=(shared_dn, shared_dn.numel() * shared_dn.element_size()),
        )

    def _fill_slot(buf_idx: int, partials: torch.Tensor):
        ws[buf_idx, :rows].copy_(partials)
        w32 = ws[buf_idx, :rows].view(torch.int32)
        w32[w32 == SENT] = 0

    # Warmup compile before capture.
    warm_p = (torch.randn((rows, RANKS, HID), device=device) * 0.1).to(torch.bfloat16)
    _fill_slot(0, warm_p)
    _fill_slot(1, warm_p)
    _run_layer(tags[0])
    _run_layer(tags[1])
    torch.cuda.synchronize()

    # Reset transport and capture the 2-layer alternating-tag chain on a non-default stream.
    ws.view(torch.int32).fill_(SENT)
    flags.zero_()
    ho["route_ids"].zero_()
    ho["route_idw"].zero_()
    ho["x_ready"].zero_()

    s = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            # Two consecutive layers rotate tags (19 -> 20) as in the 78-layer model, so each
            # replay polls for a tag distinct from the handover buffer's previous state.
            _run_layer(tags[0])
            _run_layer(tags[1])
    torch.cuda.synchronize()

    # Replay 3 times (6 total hop_route + K2 calls wrapping twice through the 3 Lamport buffers)
    # and compare each replay's final K2 accumulator against eager red_out=0 reference.
    buf_cursor = 0
    for step in range(3):
        p0 = (torch.randn((rows, RANKS, HID), device=device) * 0.1).to(torch.bfloat16)
        p1 = (torch.randn((rows, RANKS, HID), device=device) * 0.1).to(torch.bfloat16)
        _fill_slot(buf_cursor % N_BUF, p0)
        _fill_slot((buf_cursor + 1) % N_BUF, p1)
        buf_cursor += 2
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            g.replay()
        torch.cuda.synchronize()
        got = acc.clone()
        assert torch.isfinite(got).all()

        ref = torch.empty((rows, HID), dtype=torch.float32, device=device)
        routed_op.routed_experts(
            ho["x_codes"][:rows],
            ho["x_sf"][:rows],
            ho["route_idw"][: rows * TOPK].view(rows, TOPK),
            None,
            routed_w,
            ref,
            ids_ready=(ho["route_ids"], tags[1]),
            ids_packed=True,
            w_late=True,
            extra={"act_words": 1, "act_t": 1, "act_hint": 0, "red_out": 0},
            grid_ctas=128,
        )
        torch.cuda.synchronize()
        max_err = (got - ref).abs().max().item()
        scale = ref.abs().max().item() + 1e-6
        assert max_err / scale < 1e-4, f"step {step}: max_err={max_err}, scale={scale}"
