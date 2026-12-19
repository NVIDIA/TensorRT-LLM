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
"""GPU unit tests for the GLM-5.2 family-shared three-kernel routed MoE (K2)."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="three_kernel_routed requires a Blackwell-family GPU (sm_100, sm_103, or sm_107)",
)

_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_H = 6144
_I = 256
_E = 256
_TOPK = 8


def _dequant_nvfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = _E2M1_LUT.to(codes.device)
    lo = lut[(codes & 0xF).to(torch.int64)]
    hi = lut[((codes >> 4) & 0xF).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * sf


def _quant_dequant_nvfp4_block16(x: torch.Tensor) -> torch.Tensor:
    """Reference NVFP4 block-16 round-trip (matches K2's FC1->FC2 requantization)."""
    blocks = x.reshape(*x.shape[:-1], -1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    sf = (amax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    safe_sf = torch.where(sf > 0, sf, torch.ones_like(sf))
    scaled = torch.where(sf > 0, blocks / safe_sf, torch.zeros_like(blocks))
    pos = _E2M1_LUT[:8].to(x.device)
    abs_s = scaled.abs().unsqueeze(-1)
    idx = (abs_s - pos).abs().argmin(dim=-1)
    q = pos[idx] * torch.sign(scaled)
    return (q * sf).reshape_as(x)


def _reference_routed_experts(
    x_codes: torch.Tensor,
    x_sf: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w1: tuple[torch.Tensor, torch.Tensor],
    w3: tuple[torch.Tensor, torch.Tensor],
    w2: tuple[torch.Tensor, torch.Tensor],
    a1g: torch.Tensor,
    a1u: torch.Tensor,
    a2: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch FP32 reference for K2 routed experts on the selected active experts."""
    rows = x_codes.shape[0]
    x_f32 = _dequant_nvfp4(x_codes, x_sf)
    active = torch.unique(ids).tolist()
    w1_f = {e: _dequant_nvfp4(w1[0][e], w1[1][e]) for e in active}
    w3_f = {e: _dequant_nvfp4(w3[0][e], w3[1][e]) for e in active}
    w2_f = {e: _dequant_nvfp4(w2[0][e], w2[1][e]) for e in active}
    a2max = float(a2.abs().max().item())
    out = torch.zeros((rows, _H), dtype=torch.float32, device=x_codes.device)
    w_bf16 = weights.to(torch.bfloat16).float()
    for t in range(rows):
        wref = float(w_bf16[t].abs().max().item())
        if wref == 0.0:
            continue
        acc = torch.zeros(_H, dtype=torch.float32, device=x_codes.device)
        for k in range(_TOPK):
            e = int(ids[t, k].item())
            wt = float(w_bf16[t, k].item())
            g = float(a1g[e].item()) * (w1_f[e] @ x_f32[t])
            u = float(a1u[e].item()) * (w3_f[e] @ x_f32[t])
            h = (g * torch.sigmoid(g)) * u
            c = (float(a2[e].item()) / a2max) * (wt / wref)
            q_mid = _quant_dequant_nvfp4_block16(c * h)
            acc = acc + (w2_f[e] @ q_mid)
        out[t] = (a2max * wref) * acc
    return out


def _make_weights(device: torch.device, seed: int = 123):
    gen = torch.Generator(device=device).manual_seed(seed)
    w1c = torch.randint(0, 256, (_E, _I, _H // 2), dtype=torch.uint8, device=device, generator=gen)
    w3c = torch.randint(0, 256, (_E, _I, _H // 2), dtype=torch.uint8, device=device, generator=gen)
    w2c = torch.randint(0, 256, (_E, _H, _I // 2), dtype=torch.uint8, device=device, generator=gen)
    # Normal positive E4M3 scales in [0.125, 1.0) keep activations within E4M3 range.
    w1s = torch.randint(40, 56, (_E, _I, _H // 16), dtype=torch.uint8, device=device, generator=gen)
    w3s = torch.randint(40, 56, (_E, _I, _H // 16), dtype=torch.uint8, device=device, generator=gen)
    w2s = torch.randint(40, 56, (_E, _H, _I // 16), dtype=torch.uint8, device=device, generator=gen)
    a1g = torch.full((_E,), 0.005, dtype=torch.float32, device=device)
    a1u = torch.full((_E,), 0.005, dtype=torch.float32, device=device)
    a2 = torch.full((_E,), 0.01, dtype=torch.float32, device=device)
    return (w1c, w1s), (w3c, w3s), (w2c, w2s), a1g, a1u, a2


def _make_routes(rows: int, device: torch.device, gen: torch.Generator, overlap: bool):
    if overlap:
        base = torch.randperm(_E, device=device, generator=gen)[:12]
        ids = torch.stack(
            [base[torch.randperm(12, device=device, generator=gen)[:_TOPK]] for _ in range(rows)]
        ).to(torch.int32)
    else:
        ids = torch.stack(
            [torch.randperm(_E, device=device, generator=gen)[:_TOPK] for _ in range(rows)]
        ).to(torch.int32)
    wts = torch.rand((rows, _TOPK), device=device, generator=gen, dtype=torch.float32) + 0.1
    wts = (2.5 * wts / wts.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    return ids, wts


@pytest.fixture(scope="module")
def routed_fixture():
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels.three_kernel_routed import (
        op as routed_op,
    )

    device = torch.device("cuda:0")
    w1, w3, w2, a1g, a1u, a2 = _make_weights(device)
    rw = routed_op.prepare_weights(w1, w3, w2, a1g, a1u, a2)
    return device, w1, w3, w2, a1g, a1u, a2, rw


def test_routed_experts_matches_reference_and_packed_handover(routed_fixture):
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels import (
        three_kernel_routed as tkr,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels.three_kernel_routed import (
        op as routed_op,
    )

    device, w1, w3, w2, a1g, a1u, a2, rw = routed_fixture
    gen = torch.Generator(device=device).manual_seed(7)

    for rows, overlap in ((1, False), (4, True), (6, False), (8, True)):
        xc = torch.randint(0, 256, (rows, _H // 2), dtype=torch.uint8, device=device, generator=gen)
        xs = torch.randint(
            40, 56, (rows, _H // 16), dtype=torch.uint8, device=device, generator=gen
        )
        ids, wts = _make_routes(rows, device, gen, overlap=overlap)

        out = torch.empty((rows, _H), dtype=torch.bfloat16, device=device)
        routed_op.routed_experts(
            xc,
            xs,
            ids,
            wts,
            rw,
            out,
            extra=tkr.routed_extra(rows),
            grid_ctas=128,
        )

        # Packed routing words + w_late + x_ready handover must match the direct launch bit-for-bit.
        tag = 1 + rows
        w_u16 = wts.view(torch.uint16).to(torch.int32)
        route_ids = (ids.reshape(-1) | (tag << 26)).to(torch.int32).contiguous()
        route_idw = (ids | (w_u16 << 10) | (tag << 26)).to(torch.int32).contiguous()
        x_ready = torch.full((rows,), tag, dtype=torch.int32, device=device)
        out_packed = torch.empty((rows, _H), dtype=torch.bfloat16, device=device)
        routed_op.routed_experts(
            xc,
            xs,
            route_idw,
            None,
            rw,
            out_packed,
            ids_ready=(route_ids, tag),
            x_ready=(x_ready, tag, rows),
            ids_packed=True,
            w_late=True,
            extra=tkr.routed_extra(rows),
            grid_ctas=128,
        )
        torch.cuda.synchronize(device)

        assert torch.equal(out, out_packed), f"packed handover mismatch at rows={rows}"

        ref = _reference_routed_experts(xc, xs, ids, wts, w1, w3, w2, a1g, a1u, a2)
        rel_l2 = (out.float() - ref).norm() / (ref.norm() + 1e-12)
        assert rel_l2 < 3e-2, f"rows={rows} overlap={overlap} rel_l2={rel_l2:.4f}"


def test_routed_experts_red_out_matches_gather_and_replays_in_cuda_graph(routed_fixture):
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels import (
        three_kernel_routed as tkr,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels.three_kernel_routed import (
        op as routed_op,
    )

    device, w1, _w3, w2, _a1g, _a1u, _a2, rw = routed_fixture
    gen = torch.Generator(device=device).manual_seed(99)

    for rows in (1, 4, 6, 8):
        xc = torch.randint(0, 256, (rows, _H // 2), dtype=torch.uint8, device=device, generator=gen)
        xs = torch.randint(
            40, 56, (rows, _H // 16), dtype=torch.uint8, device=device, generator=gen
        )
        ids, wts = _make_routes(rows, device, gen, overlap=(rows in (4, 8)))

        ref_fp32 = torch.zeros((rows, _H), dtype=torch.float32, device=device)
        routed_op.routed_experts(
            xc,
            xs,
            ids,
            wts,
            rw,
            ref_fp32,
            extra={**tkr.routed_extra(rows), "red_out": 0},
            grid_ctas=128,
        )

        extra_red = {**tkr.routed_extra(rows), "red_out": 1, "xpf": 2, "xpf_ctas": 32}
        out_red = torch.zeros((rows, _H), dtype=torch.float32, device=device)
        routed_op.routed_experts(
            xc,
            xs,
            ids,
            wts,
            rw,
            out_red,
            extra=extra_red,
            grid_ctas=128,
            xpf=(w1[0], 1024),
            xpf2=(w2[0], 1024),
        )
        torch.cuda.synchronize(device)

        rel = (out_red - ref_fp32).abs().max().item() / (ref_fp32.abs().max().item() + 1e-12)
        assert rel < 1e-5, f"red_out=1 mismatch at rows={rows}: rel={rel:.2e}"

        # Determinism across repeated launches (zero drift across solo stores and L2 atomic adds).
        for _ in range(3):
            out_rep = torch.zeros((rows, _H), dtype=torch.float32, device=device)
            routed_op.routed_experts(
                xc,
                xs,
                ids,
                wts,
                rw,
                out_rep,
                extra=extra_red,
                grid_ctas=128,
                xpf=(w1[0], 1024),
                xpf2=(w2[0], 1024),
            )
            torch.cuda.synchronize(device)
            rep_rel = (out_rep - out_red).abs().max().item() / (out_red.abs().max().item() + 1e-12)
            assert rep_rel < 1e-6, f"red_out=1 nondeterminism at rows={rows}: {rep_rel:.2e}"

    # CUDA graph capture + 3x replay on fresh inputs at rows=6 (non-bulk exchange path).
    rows = 6
    xc_g = torch.randint(0, 256, (rows, _H // 2), dtype=torch.uint8, device=device, generator=gen)
    xs_g = torch.randint(40, 56, (rows, _H // 16), dtype=torch.uint8, device=device, generator=gen)
    ids_g, wts_g = _make_routes(rows, device, gen, overlap=False)
    out_g = torch.zeros((rows, _H), dtype=torch.float32, device=device)
    extra_red = {**tkr.routed_extra(rows), "red_out": 1, "xpf": 2, "xpf_ctas": 32}

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g.zero_()
        routed_op.routed_experts(
            xc_g,
            xs_g,
            ids_g,
            wts_g,
            rw,
            out_g,
            extra=extra_red,
            grid_ctas=128,
            xpf=(w1[0], 1024),
            xpf2=(w2[0], 1024),
        )

    for _ in range(3):
        xc_new = torch.randint(
            0, 256, (rows, _H // 2), dtype=torch.uint8, device=device, generator=gen
        )
        xs_new = torch.randint(
            40, 56, (rows, _H // 16), dtype=torch.uint8, device=device, generator=gen
        )
        ids_new, wts_new = _make_routes(rows, device, gen, overlap=True)
        xc_g.copy_(xc_new)
        xs_g.copy_(xs_new)
        ids_g.copy_(ids_new)
        wts_g.copy_(wts_new)
        graph.replay()

        eager = torch.zeros((rows, _H), dtype=torch.float32, device=device)
        routed_op.routed_experts(
            xc_new,
            xs_new,
            ids_new,
            wts_new,
            rw,
            eager,
            extra={**tkr.routed_extra(rows), "red_out": 0},
            grid_ctas=128,
        )
        torch.cuda.synchronize(device)
        rel = (out_g - eager).abs().max().item() / (eager.abs().max().item() + 1e-12)
        assert rel < 1e-5, f"CUDA graph replay mismatch: rel={rel:.2e}"
