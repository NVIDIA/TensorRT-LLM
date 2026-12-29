# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep8 target's shared expert on the checkpoint's bytes (`weights.load_shared_expert` + `K32SharedExpert`).

A synthetic shared expert in the checkpoint's own names (`<prefix>{w1,w2,w3}.{weight,scale}`: E4M3 bytes and 32x32
UE8M0 block scales as in the checkpoint file (`float8_e8m0fnu`); the real width 2304 at tp 8) is loaded for every rank.
Proved: the eight ranks' partial outputs sum to the whole shared expert over the stored weights, exact-weight fp32
products up to bf16 rounding of the intermediate up to 64 rows (each rank's decode piece: the low-M kernel, eager and
graph alike), and above 64 rows within the band of two FP8 1x128 activation roundings (each rank's K32 DeepGEMM shard,
scaled by 1/4 for the shard's four replicas: 5%), also from the FFN boundary's FP8 1x128 copy of its input. The
target's own low-M kernel (`shared_expert_lowm`) is checked against its reference.
"""

import contextlib
import importlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _validating
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.shared_expert import K32SharedExpert

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="sm_103 (GB300)",
)

_TARGET = (
    "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2"
)
wts = importlib.import_module(f"{_TARGET}.weights")
DEV = "cuda"
H, INTER, TP, LIMIT = 5120, 2304, 8, 10.0
PREFIX = "layers.3.ffn.shared_experts."


def _checkpoint(gen):
    def fp8(r, c):
        return (torch.randn(r, c, generator=gen, device=DEV) * 2).to(torch.float8_e4m3fn)

    def scales(r, c):  # UE8M0 bytes around 2**-6
        return (
            (torch.randint(118, 124, (r // 32, c // 32), generator=gen, device=DEV))
            .to(torch.uint8)
            .view(torch.float8_e8m0fnu)
        )

    return {
        PREFIX + "w1.weight": fp8(INTER, H), PREFIX + "w1.scale": scales(INTER, H),
        PREFIX + "w3.weight": fp8(INTER, H), PREFIX + "w3.scale": scales(INTER, H),
        PREFIX + "w2.weight": fp8(H, INTER), PREFIX + "w2.scale": scales(H, INTER),
    }  # fmt: skip


def _dequant(ck, w):
    """One stored projection in fp32: its E4M3 values times their 32x32 block scales (exact)."""
    q = ck[PREFIX + f"{w}.weight"].float()
    codes = ck[PREFIX + f"{w}.scale"].view(torch.uint8).float()
    s = torch.exp2(codes - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return q * s[: q.shape[0], : q.shape[1]]


def _reference(ck, x):
    a = x.float()
    g, u = a @ _dequant(ck, "w1").t(), a @ _dequant(ck, "w3").t()
    h = (
        (torch.nn.functional.silu(g.clamp(max=LIMIT)) * u.clamp(-LIMIT, LIMIT))
        .to(torch.bfloat16)
        .float()
    )
    return h @ _dequant(ck, "w2").t()


@pytest.fixture(scope="module")
def experts():
    gen = torch.Generator(device=DEV).manual_seed(7)
    ck = _checkpoint(gen)
    out = []
    for rank in range(TP):
        se = K32SharedExpert(H, INTER, LIMIT, TP).to(DEV)
        wts.load_shared_expert(se, ck, PREFIX, DEV, rank)
        out.append(se)
    return ck, out


def test_boundary_quantized_steps_sum_to_the_shared_expert(experts):
    """From 1024 rows the shared expert reads the FFN boundary's FP8 1x128 copy of its input (`nvfp4_fp8_quantize`);
    with that copy the ranks still sum to the shared expert within the band of two FP8 1x128 activation roundings."""
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.nvfp4_fp8_quantize import (
        nvfp4_fp8_quantize,
    )

    ck, ses = experts
    m = 1100
    x = torch.randn(m, H, generator=torch.Generator(device=DEV).manual_seed(m), device=DEV).to(
        torch.bfloat16
    )
    fp8 = nvfp4_fp8_quantize(x, torch.ones(1, device=DEV))[2:]
    got = sum(se(x, fp8).float() for se in ses)
    ref = _reference(ck, x)
    assert float((got - ref).norm() / ref.norm()) < 5e-2


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize("m", [6, 64, 300])
def test_ranks_sum_to_the_shared_expert(experts, m, graph):
    """`graph`: a decode-graph step (under `flashinfer_mxfp8_decode_graph_capture`); up to 64 rows take each rank's
    decode piece (the low-M kernel) either way, larger steps its K32 DeepGEMM shard."""
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture

    ck, ses = experts
    gen = torch.Generator(device=DEV).manual_seed(m)
    x = torch.randn(m, H, generator=gen, device=DEV).to(torch.bfloat16)
    with flashinfer_mxfp8_decode_graph_capture() if graph else contextlib.nullcontext():
        got = sum(se(x).float() for se in ses)
    ref = _reference(ck, x)
    err = (got - ref).norm() / ref.norm()
    # low-M (<= 64 rows): exact FP8 weights x bf16 activations (bf16 intermediate and output roundings); otherwise
    # two FP8 1x128 activation roundings
    assert err < (1e-2 if m <= 64 else 5e-2), (m, graph, float(err))


_lowm = importlib.import_module(
    "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.shared_expert_lowm"
)


@pytest.mark.parametrize(
    "cell", _lowm.shared_expert_lowm.CELLS, ids=[c.why[:44] for c in _lowm.shared_expert_lowm.CELLS]
)
def test_shared_expert_lowm_cells(cell, certifying):  # noqa: F811
    certifying(_lowm.shared_expert_lowm)
    m, p = cell.spec["m"], cell.spec["piece"]
    gen = torch.Generator(device=DEV).manual_seed(m + p)
    w13 = (torch.randn(2 * p, H, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    s13 = torch.randint(
        118, 122, (2 * p, H // 32), generator=gen, device=DEV, dtype=torch.int32
    ).to(torch.uint8)
    w2 = (torch.randn(H, p, generator=gen, device=DEV) * 0.5).to(torch.float8_e4m3fn)
    s2 = torch.randint(118, 122, (H, p // 32), generator=gen, device=DEV, dtype=torch.int32).to(
        torch.uint8
    )
    x = torch.randn(m, H, generator=gen, device=DEV).to(torch.bfloat16)
    args = (x, w13, s13, w2, s2, LIMIT)
    kw = {"release_at_exit": True} if cell.spec.get("release_at_exit") else {}
    with validating(_lowm.shared_expert_lowm):
        got = _lowm.shared_expert_lowm(*args, **kw)
    ref = _lowm.shared_expert_lowm.reference(*args)
    err = (got.float() - ref.float()).norm() / ref.float().norm()
    assert got.shape == (m, H) and got.dtype == torch.bfloat16 and err < 1e-2, float(err)
    if kw:  # where the down GEMM releases its dependents changes no bit
        assert torch.equal(got, _lowm.shared_expert_lowm(*args))
