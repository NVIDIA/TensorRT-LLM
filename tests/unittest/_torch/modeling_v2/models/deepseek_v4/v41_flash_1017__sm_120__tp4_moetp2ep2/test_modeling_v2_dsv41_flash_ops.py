# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target Triton ops against their PyTorch references, plus the target's environment surface.

``mhc_final_collapse`` replaces ``mHC.collapse`` on the last layer and must be bit-identical to it;
``small_n_gemv`` replaces cuBLAS for small-N decode Linears and differs only in summation order.
"""

import re
from pathlib import Path

import pytest
import torch

import tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2 as target  # noqa: E501

# The only environment variables the target's own code reads: names TensorRT-LLM itself defines.
# The run's kill switches and tuning knobs are hard-coded at their served values.
_UPSTREAM_ENV = {
    "FORCE_DETERMINISTIC",
    "TRTLLM_DISAGG_ROLE",
    "TRTLLM_ENABLE_PDL",
    "TRTLLM_MHC_ENABLE_FUSED_HC",
    "TRTLLM_V41_MHC_DEFER",
}
# The shared-kernel opt-ins __init__.py sets (NATIVE_OPS.md).
_SHARED_KERNEL_OPT_INS = {
    "TLLM_AR_SM120_CTAS_PER_TOKEN",
    "TLLM_AR_SM120_PDL",
    "TLLM_PCIE_CUSTOM_AR_MAX_BYTES",
    "TRTLLM_LP_AR_PUSH",
    "TRTLLM_SM120_FP8_BLOCKSCALE_TILE_HEURISTIC",
    "TRTLLM_GATE_FORWARD_FAST_BODY",
}


def test_target_reads_only_upstream_environment():
    root = Path(target.__file__).parent
    read = set()
    for path in root.rglob("*.py"):
        if "flashinfer_overlay" in path.parts:  # FlashInfer v0.7.2's own variables
            continue
        text = path.read_text()
        assert "getenv" not in text, path
        read |= set(re.findall(r"os\.environ\.get\(\s*\"(\w+)\"", text))
        assert not re.search(r"os\.environ\.get\(\s*[^\s\"]", text), path
        assert not re.search(r"os\.environ\[", text), path
    assert read == _UPSTREAM_ENV
    assert set(target._SERVED_SHARED_KERNEL_ENV) == _SHARED_KERNEL_OPT_INS


_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the target's kernels are tuned for SM120",
)


@_needs_sm120
@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_final_collapse_is_bitwise_mhc_collapse(m):
    from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.mhc import (  # noqa: E501
        hyper_connection,
        mhc_final_collapse,
    )

    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn((m, 4, 5120), generator=g, device="cuda").to(torch.bfloat16)
    pre = torch.rand((m, 4, 1), generator=g, device="cuda", dtype=torch.float32)
    assert mhc_final_collapse.final_collapse_supported(x, pre)
    out = mhc_final_collapse.mhc_final_collapse(x, pre)
    torch.testing.assert_close(out, hyper_connection.mHC.collapse(x, pre), rtol=0, atol=0)


@_needs_sm120
@pytest.mark.parametrize("m, n", [(1, 64), (2, 64), (4, 128), (8, 32)])
def test_small_n_gemv_matches_matmul(m, n):
    from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops import (  # noqa: E501
        small_n_gemv,
    )

    g = torch.Generator(device="cuda").manual_seed(m * 1000 + n)
    x = torch.randn((m, 5120), generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn((n, 5120), generator=g, device="cuda") / 64).to(torch.bfloat16)
    ref = (x.float() @ w.float().T).to(torch.bfloat16)
    torch.testing.assert_close(small_n_gemv.small_n_gemv(x, w), ref, rtol=1e-2, atol=1e-2)


# Routed experts of one moe_tp2 x moe_ep2 rank: 384 experts / EP2, moe_intermediate 2304 / TP2.
_MOE_HIDDEN, _MOE_INTER, _MOE_LOCAL_E, _MOE_TOP_K, _MOE_LIMIT = 4096, 1152, 192, 6, 10.0
_MOE_SLOT_START = 192  # the second EP rank: global ids 0..191 are another rank's (unrouted here)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _moe_overlay_ops():
    """FlashInfer's own modified SM12x MoE modules when the target's flashinfer_overlay is installed."""
    import inspect

    try:
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
            kernel_moe_mxfp8_mxfp4_fc12_fused,
            moe_mxfp8_mxfp4_fc1_act_q1,
            moe_mxfp8_q0_route_triton,
        )
    except ImportError:
        return None
    if (
        "expert_offset"
        not in inspect.signature(moe_mxfp8_q0_route_triton.mxfp8_q0_route_triton).parameters
    ):
        return None
    return moe_mxfp8_q0_route_triton, moe_mxfp8_mxfp4_fc1_act_q1, kernel_moe_mxfp8_mxfp4_fc12_fused


def _moe_weights(g, rows, k):
    """Random MXFP4 weight (E, rows, k/2) and its ue8m0 scales: raw (E, rows, k/32) and FlashInfer's packs."""
    w = torch.randint(
        0, 256, (_MOE_LOCAL_E, rows, k // 2), generator=g, device="cuda", dtype=torch.uint8
    )
    raw = torch.randint(
        119, 123, (_MOE_LOCAL_E, rows, k // 32), generator=g, device="cuda", dtype=torch.uint8
    )
    return w, raw, raw.view(torch.int32).transpose(1, 2).contiguous().view(torch.uint8)


def _deq_fp4(w, raw):
    lut = torch.tensor(_E2M1, device=w.device)
    v = torch.stack((lut[(w & 0xF).long()], lut[(w >> 4).long()]), dim=-1).flatten(-2)
    return v * torch.exp2(raw.float() - 127).repeat_interleave(32, dim=-1)


def _mxfp8_round_trip(t):
    """MXFP8 (ue8m0 per 32, amax / 448 rounded up) quantize + dequantize, as the route's q0."""
    g = t.float().unflatten(-1, (-1, 32))
    bits = (g.abs().amax(-1).clamp_min(1e-4) / 448.0).view(torch.int32)
    exp = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()).clamp(1, 254)
    scale = (exp << 23).view(torch.float32).unsqueeze(-1)
    return ((g / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def _moe_reference(x, ids, weights, w1, sf1, w2, sf2):
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xq = _mxfp8_round_trip(x)
    local = ids.long() - _MOE_SLOT_START
    for e in local[(local >= 0) & (local < _MOE_LOCAL_E)].unique().tolist():
        tok, slot = (local == e).nonzero(as_tuple=True)
        h = xq[tok] @ _deq_fp4(w1[e], sf1[e]).T
        u, gate = h[:, :_MOE_INTER], h[:, _MOE_INTER:]
        act = torch.nn.functional.silu(gate.clamp(max=_MOE_LIMIT)) * u.clamp(
            -_MOE_LIMIT, _MOE_LIMIT
        )
        y = _mxfp8_round_trip(act) @ _deq_fp4(w2[e], sf2[e]).T
        out.index_add_(0, tok, y * weights[tok, slot, None])
    return out


def _moe_chain(route_mod, fc1_call, fc12, x, ids, weights, w, tiles):
    """route -> fc1_act_q1 -> fc2_finalize (fc12 None) or route -> fused fc1+fc2, into one zeroed
    q1/sf1/out buffer laid out as Sm12xW4a8DecodeState does.

    Returns (per-pair tensors, out): every routed row and scale column gathered by its (token, slot)
    pair (the prefill route assigns rows within an expert by atomics, so in run-dependent order), and
    the BF16 output."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_mxfp4_fc1_act_q1 as fi_fc1
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_mxfp4_fc2_finalize as fi_fc2
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_mxfp8_mxfp4_fc2_finalize import (
        cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4 as fc2,
    )

    w1, w1_sf, w2, w2_sf = w
    m, pairs = x.shape[0], ids.numel()
    sf1_shape = fi_fc1.out_sf_shape(pairs, _MOE_INTER, _MOE_LOCAL_E)
    n_q1, n_sf1 = pairs * _MOE_INTER, sf1_shape[0] * sf1_shape[1] * 4
    off_sf1 = (n_q1 + 255) // 256 * 256
    off_out = (off_sf1 + n_sf1 + 255) // 256 * 256
    buf = torch.full((off_out + m * _MOE_HIDDEN * 2,), 0x7F, dtype=torch.uint8, device="cuda")
    q1 = buf[:n_q1].view(torch.float8_e4m3fn).view(pairs, _MOE_INTER)
    sf1 = buf[off_sf1 : off_sf1 + n_sf1].view(torch.int32).view(sf1_shape)
    out = buf[off_out:].view(torch.bfloat16).view(m, _MOE_HIDDEN)
    ws = route_mod.make_mxfp8_q0_route_workspace(x, ids, _MOE_LOCAL_E)
    routed = route_mod.mxfp8_q0_route_triton(
        x,
        ids,
        weights,
        _MOE_LOCAL_E,
        workspace=ws,
        enable_pdl=True,
        expert_offset=_MOE_SLOT_START,
        zero_buf=buf,
    )
    offsets, token_map, route_w, a_q, a_sf = routed
    if fc12 is not None:
        fc12(
            a_q,
            a_sf,
            w1,
            w1_sf,
            offsets,
            w2,
            w2_sf,
            token_map,
            route_w,
            m,
            out_q=q1,
            out_sf=sf1,
            out=out,
            swiglu_limit=_MOE_LIMIT,
            enable_pdl=True,
        )
    else:
        bm1, bm2 = tiles
        kw1 = {} if bm1 is None else {"tile": (bm1, 128, fi_fc1.BK), "epi": fi_fc1.DEFAULT_EPI}
        kw2 = {} if bm2 is None else {"tile": (bm2, 128, fi_fc2.BK)}
        fc1_call(
            a_q,
            a_sf,
            w1,
            w1_sf,
            offsets,
            out_q=q1,
            out_sf=sf1,
            swiglu_limit=_MOE_LIMIT,
            enable_pdl=True,
            **kw1,
        )
        fc2(
            q1,
            sf1,
            w2,
            w2_sf,
            offsets,
            token_map,
            route_w,
            m,
            tune=False,
            enable_pdl=True,
            out=out,
            **kw2,
        )
    torch.cuda.synchronize()
    rows, sf_rows = ws.dst_rows.flatten().long(), ws.scale_dst_rows.flatten().long()
    live = rows >= 0
    rows, sf_rows = rows[live], sf_rows[live]
    per_pair = (
        offsets,
        live,
        token_map[rows],
        route_w[rows],
        a_q[rows].view(torch.uint8),
        a_sf[:, sf_rows],
        q1[rows].view(torch.uint8),
        sf1[:, sf_rows],
        q1.view(torch.uint8)[int(offsets[-1]) :],  # rows no pair routes to
    )
    return per_pair, out


@_needs_sm120
@pytest.mark.parametrize(
    "m, tiles",
    [(1, None), (32, None), (64, (None, None)), (1024, (64, 32))],
    ids=["decode_m1_splitk", "decode_m32", "prefill_m64", "prefill_m1024_tile64"],
)
def test_sm12x_moe_ops_match_overlay_and_reference(m, tiles):
    """The in-tree route / fc1_act_q1 (split-K) / fused fc1+fc2 at one rank's shapes: bitwise the
    flashinfer_overlay kernels where that FlashInfer is installed (fc2's scatter atomics aside),
    the fused kernel's q1/sf1 bitwise the two-kernel chain's, and close to a PyTorch reference."""
    pytest.importorskip("flashinfer")
    from tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.moe import (  # noqa: E501
        fc1_act_q1,
        fc12_fused,
        mxfp8_q0_route,
    )

    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn((m, _MOE_HIDDEN), generator=g, device="cuda").to(torch.bfloat16)
    ids = torch.stack(
        [
            torch.randperm(2 * _MOE_LOCAL_E, generator=g, device="cuda")[:_MOE_TOP_K]
            for _ in range(m)
        ]
    ).to(torch.int32)
    weights = torch.rand((m, _MOE_TOP_K), generator=g, device="cuda", dtype=torch.float32)
    w1, raw1, w1_sf = _moe_weights(g, 2 * _MOE_INTER, _MOE_HIDDEN)
    w2, raw2, w2_sf = _moe_weights(g, _MOE_HIDDEN, _MOE_INTER)
    w = (w1, w1_sf, w2, w2_sf)

    runs = {
        "chain": _moe_chain(
            mxfp8_q0_route, fc1_act_q1.fc1_act_q1, None, x, ids, weights, w, tiles or (None, None)
        )
    }
    if tiles is None:  # decode: the persistent fc1+fc2 kernel the target serves
        runs["fused"] = _moe_chain(
            mxfp8_q0_route,
            None,
            fc12_fused.cute_dsl_sm12x_fc12_fused_mxfp8_mxfp4,
            x,
            ids,
            weights,
            w,
            None,
        )
    overlay = _moe_overlay_ops()
    if overlay is not None:
        o_route, o_fc1, o_fc12 = overlay

        def o_fc1_call(*args, **kw):
            o_fc1.cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4(*args, tune=False, **kw)

        runs["overlay_chain"] = _moe_chain(
            o_route, o_fc1_call, None, x, ids, weights, w, tiles or (None, None)
        )
        if tiles is None:
            runs["overlay_fused"] = _moe_chain(
                o_route,
                None,
                o_fc12.cute_dsl_sm12x_fc12_fused_mxfp8_mxfp4,
                x,
                ids,
                weights,
                w,
                None,
            )

    base_pairs, base_out = runs["chain"]
    assert not base_pairs[-1].any(), "q1 rows past the routed ones must stay zero (route zero-fill)"
    for name, (pairs, out) in runs.items():
        for i, (a, b) in enumerate(zip(pairs, base_pairs)):
            assert torch.equal(a, b), f"{name}: per-pair tensor {i} differs"
        # fc2 scatter-adds BF16 rows with atomics: only the summation order may differ.
        diff = (out.float() - base_out.float()).norm() / base_out.float().norm()
        assert diff < 1e-2, f"{name}: output differs from the chain's by {diff:.4f}"

    ref = _moe_reference(x, ids, weights, w1, raw1, w2, raw2)
    rel = (base_out.float() - ref).norm() / ref.norm()
    assert rel < 3e-2, f"relative error {rel:.4f} vs the PyTorch reference"
