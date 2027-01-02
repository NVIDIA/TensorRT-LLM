# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe_bf16_engine catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.kernels.blackwell.moe_bf16_engine import new_state
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.moe.moe_bf16_engine import (
    MoeBf16Engine,
    TrtllmGenBf16MoEWeights,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.moe_bf16_engine import moe_bf16_engine as op
from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend
from tensorrt_llm._torch.moe.fused_moe.quantization import BF16TRTLLMGenFusedMoEMethod
from tensorrt_llm._torch.moe.fused_moe.routing import RoutingMethodType
from tensorrt_llm._torch.utils import ActType_TrtllmGen
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "moe_bf16_engine requires a CUDA device"
if get_sm_version() not in (100, 103):
    pytest.skip("moe_bf16_engine requires Blackwell SM100/SM103", allow_module_level=True)

_H, _INTER = 512, 256


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    m, num_experts, top_k, e_local = s["m"], s["num_experts"], s["top_k"], s["e_local"]
    local_start = 0
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)

    w1_raw = (torch.randn((e_local, _INTER, _H), generator=g, device="cuda") * 0.02).bfloat16()
    w3_raw = (torch.randn((e_local, _INTER, _H), generator=g, device="cuda") * 0.03).bfloat16()
    w2_raw = (torch.randn((e_local, _H, _INTER), generator=g, device="cuda") * 0.02).bfloat16()

    packer = BF16TRTLLMGenFusedMoEMethod()
    w31 = torch.stack(
        [
            packer._w3_w1_to_kernel_layout(
                type("M", (), {"is_gated_activation": True})(),
                torch.cat([w3_raw[e], w1_raw[e]], dim=0),
            )
            for e in range(e_local)
        ],
        dim=0,
    ).contiguous()
    w2 = torch.stack(
        [packer._w2_to_kernel_layout(w2_raw[e]) for e in range(e_local)], dim=0
    ).contiguous()

    x = torch.randn(m, _H, generator=g, device="cuda").bfloat16()
    lg = torch.randn(m, num_experts, generator=g, device="cuda")
    lg[:, local_start : local_start + e_local] += 2.0
    lg = lg.bfloat16()

    h = torch.empty((m * top_k, _INTER), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((m * top_k, _H), dtype=torch.bfloat16, device="cuda")
    wts = torch.empty((m, top_k), dtype=torch.bfloat16, device="cuda")
    e2p = torch.empty((m, top_k), dtype=torch.int32, device="cuda")
    state = new_state(x.device)

    op(x, lg, w31, w2, h, out, wts, e2p, state, top_k=top_k, local_start=local_start)

    if cell is op.CELLS[0]:
        bundle = TrtllmGenBf16MoEWeights(
            fc1_weight=w31,
            fc2_weight=w2,
            hidden_size=_H,
            intermediate_size_per_partition=_INTER,
            layout=MoeBf16Engine.weight_layout(_H, _INTER, num_local_experts=e_local),
        )
        out_b = torch.empty_like(out)
        wts_b = torch.empty_like(wts)
        e2p_b = torch.empty_like(e2p)
        with validating(op):
            op(
                x,
                lg,
                None,
                None,
                torch.empty_like(h),
                out_b,
                wts_b,
                e2p_b,
                new_state(x.device),
                top_k=top_k,
                local_start=local_start,
                weights=bundle,
            )
        vb = e2p >= 0
        assert torch.equal(e2p_b, e2p) and torch.equal(wts_b, wts)
        assert torch.equal(out_b[e2p_b[vb].long()], out[e2p[vb].long()])

    r_rows, r_wts, r_e2p = TRTLLMOpBackend().run_bf16_moe(
        lg,
        None,
        x,
        w31,
        w2,
        num_experts,
        top_k,
        None,
        None,
        _INTER,
        local_start,
        e_local,
        None,
        RoutingMethodType.Renormalize,
        gated_act_type=int(ActType_TrtllmGen.SwiGlu),
        do_finalize=False,
    )
    r_e2p = r_e2p.reshape(m, top_k)
    valid = e2p >= 0
    assert torch.equal(valid, r_e2p >= 0)
    assert int(valid.sum()) > 0
    assert torch.equal(out[e2p[valid].long()], r_rows[r_e2p[valid].long()])
    ulps = (wts.view(torch.int16).int() - r_wts.view(torch.int16).int()).abs()
    assert int(ulps.max()) <= 1

    # Verify against unpacked true_fp32_matmul() reference over w1_raw, w3_raw, w2_raw.
    with true_fp32_matmul():
        ref_unpacked = op.reference(x, lg, w1_raw, w3_raw, w2_raw, e2p, top_k, local_start)
    rows = e2p[valid].long()
    assert_within_ulp(
        out[rows],
        ref_unpacked[rows],
        element_ulp=4.0,
        rms_ulp=2.0,
        ulp=ULP[torch.bfloat16],
    )


def test_guards_refuse_bad_m_and_unsupported_top_k() -> None:
    w31 = torch.empty((64, _H // 64, 2 * _INTER, 64), dtype=torch.bfloat16, device="cuda")
    w2 = torch.empty((64, _INTER // 64, _H, 64), dtype=torch.bfloat16, device="cuda")
    x = torch.empty((33, _H), dtype=torch.bfloat16, device="cuda")
    lg = torch.empty((33, 512), dtype=torch.bfloat16, device="cuda")
    h = torch.empty((33 * 10, _INTER), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((33 * 10, _H), dtype=torch.bfloat16, device="cuda")
    wts = torch.empty((33, 10), dtype=torch.bfloat16, device="cuda")
    e2p = torch.empty((33, 10), dtype=torch.int32, device="cuda")
    state = new_state(x.device)
    with pytest.raises(AssertionError, match="1 <= m <="):
        with validating(op):
            op(x, lg, w31, w2, h, out, wts, e2p, state, top_k=10, local_start=0)
    with pytest.raises(AssertionError, match="unsupported routing"):
        with validating(op):
            op(
                x[:4],
                lg[:4],
                w31,
                w2,
                h[:40],
                out[:40],
                wts[:4],
                e2p[:4],
                state,
                top_k=17,
                local_start=0,
            )

    layout = MoeBf16Engine.weight_layout(_H, _INTER, num_local_experts=64)
    bundle = TrtllmGenBf16MoEWeights(
        fc1_weight=torch.zeros_like(w31),
        fc2_weight=torch.zeros_like(w2),
        hidden_size=_H,
        intermediate_size_per_partition=_INTER,
        layout=layout,
    )
    with validating(op):
        op(
            torch.zeros_like(x[:4]),
            torch.zeros_like(lg[:4]),
            None,
            None,
            h[:40],
            out[:40],
            wts[:4],
            e2p[:4],
            state,
            top_k=10,
            local_start=0,
            weights=bundle,
        )
    bad_bundle = replace(bundle, layout=replace(layout, fc1_half_order="gate_up"))
    with pytest.raises(AssertionError, match="TRTLLM-Gen BF16 MoE weight layout mismatch"):
        with validating(op):
            op(
                x[:4],
                lg[:4],
                None,
                None,
                h[:40],
                out[:40],
                wts[:4],
                e2p[:4],
                state,
                top_k=10,
                local_start=0,
                weights=bad_bundle,
            )
