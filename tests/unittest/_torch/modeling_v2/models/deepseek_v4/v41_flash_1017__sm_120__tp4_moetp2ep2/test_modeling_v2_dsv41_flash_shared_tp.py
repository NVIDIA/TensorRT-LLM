# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP4-split shared expert (ops/moe/shared_tp.py) and the partial combine (ops/moe/combine.py) against
plain-torch references.

Mirrors cz-inference-engine 04989526 experiments/czeo/shared_tp_check.py (emulated TP4 on one GPU): the four rank
partials sum to the shared expert computed in FP64 on the same BF16 h (rel_l2 <= 1e-6), and the whole split
expert is within rel_l2 1e-3 of the reference (precision class: no BF16 rounding of S, FP32 K-split); accumulating
into y is y + partial bitwise; repeat-bitwise. Both weight layouts: the checkpoint's 32x32 scales (the engine's) and
TensorRT-LLM's 128x128 requant as GatedMLP holds it (two 1152-column shards, two 576-column parts each).
"""

import pytest
import torch

_needs_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="the ported czie kernels target SM120",
)

H, I_FULL, LIMIT = 5120, 2304, 10.0


def _moe():
    """The ops.moe package with the submodules these tests use imported (the package imports none itself)."""
    import importlib

    pkg = "tensorrt_llm._torch._experimental.modeling_v2.models.deepseek_v4.v41_flash_1017__sm_120__tp4_moetp2ep2.ops.moe"
    for name in ("weights", "router", "route", "persist", "pairs", "decode", "combine", "shared_tp"):
        importlib.import_module(f"{pkg}.{name}")
    return importlib.import_module(pkg)


def pow2_ceil(v):
    bits = v.float().contiguous().view(torch.int32)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    return (e << 23).view(torch.float32)


def qdq_fp8(x):
    xf = x.float().unflatten(-1, (-1, 32))
    s = pow2_ceil(xf.abs().amax(-1, keepdim=True).clamp_min(1e-4) * torch.tensor(1.0 / 448.0))
    return ((xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).flatten(-2)


def deq(w, s, block):
    n, k = w.shape
    return (w.float().view(n // block, block, k // block, block) * s.float()[:, None, :, None]).view(n, k)


def rel_l2(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def make_weights(block):
    """Full shared expert w1 / w3 [I, H], w2 [H, I] E4M3 with power-of-two block scales (FP32 [n/b, k/b])."""
    g = torch.Generator(device="cuda").manual_seed(block)

    def w(n, k):
        return (torch.randn(n, k, generator=g, device="cuda") * 32).to(torch.float8_e4m3fn)

    def s(n, k):
        return torch.pow(2.0, torch.randint(-14, -10, (n // block, k // block), generator=g, device="cuda").float())

    return w(I_FULL, H), s(I_FULL, H), w(I_FULL, H), s(I_FULL, H), w(H, I_FULL), s(H, I_FULL)


def shared_reference(x, ws, block):
    """The unsplit shared expert with FP32 output (no BF16 rounding of S), FP64 GEMMs."""
    w1, s1, w3, s3, w2, s2 = ws
    xq = qdq_fp8(x).double()
    g = (xq @ deq(w1, s1, block).double().t()).float().to(torch.bfloat16).float()
    u = (xq @ deq(w3, s3, block).double().t()).float().to(torch.bfloat16).float()
    h = (torch.nn.functional.silu(g.clamp(max=LIMIT)) * u.clamp(-LIMIT, LIMIT)).to(torch.bfloat16)
    return qdq_fp8(h).double() @ deq(w2, s2, block).double().t()


def ue8m0(s):
    return ((s.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


def rank_weights(ws, layout):
    """Four SharedTPWeights, one per TP rank."""
    SW = _moe().weights.SharedTPWeights
    w1, s1, w3, s3, w2, s2 = ws
    if layout == "checkpoint":
        return [SW.from_checkpoint(w1, ue8m0(s1), w3, ue8m0(s3), w2, ue8m0(s2), rank=r, world=4, limit=LIMIT)
                for r in range(4)]
    out = []
    i_s = I_FULL // 2
    b = i_s // 128
    for r in range(4):
        sh, part = r % 2, r // 2          # GatedMLP column shard r % shared_tp_size, row part r // shared_tp_size
        rows = slice(sh * i_s, (sh + 1) * i_s)
        brow = slice(sh * b, (sh + 1) * b)
        gu = torch.cat([w1[rows], w3[rows]]).contiguous()
        gs = torch.cat([s1[brow], s3[brow]]).contiguous()
        out.append(SW.from_gated_mlp(gu, gs, w2[:, rows].contiguous(), s2[:, brow].contiguous(), part_index=part,
                                     parts=2, swiglu_limit=LIMIT))
    return out


@_needs_sm120
@pytest.mark.parametrize("layout, block", [("checkpoint", 32), ("trtllm", 128)])
@pytest.mark.parametrize("m", [1, 8, 16, 32, 100, 128])
def test_shared_tp_partials_sum_to_reference(layout, block, m):
    moe = _moe()
    ws = make_weights(block)
    ranks = rank_weights(ws, layout)
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, H, generator=g, device="cuda").to(torch.bfloat16)
    parts = [moe.shared_tp.shared_tp_partial(x, sw) for sw in ranks]
    assert all(p is not None and p.dtype == torch.float32 and p.shape == x.shape for p in parts)
    total = sum(p.double() for p in parts)
    assert rel_l2(total, shared_reference(x, ws, block)) <= 1e-3
    # the w2 K-split on the kernels' own h: FP32 partials vs FP64 (engine gate 1e-6)
    oracle = torch.zeros_like(total)
    for sw in ranks:
        w1, s1, w3, s3, w2, s2 = sw.slices()
        h = moe.shared_tp.swiglu_slice(x, w1, s1, w3, s3, sw.limit)
        s2_val = torch.exp2(s2.contiguous().float() - 127.0)  # the slices hold raw UE8M0 exponent bytes
        oracle += qdq_fp8(h).double() @ deq(w2.contiguous(), s2_val, 32).double().t()
    assert rel_l2(total, oracle) <= 1e-6
    again = [moe.shared_tp.shared_tp_partial(x, sw) for sw in ranks]
    assert all(torch.equal(a, b) for a, b in zip(parts, again))
    y0 = torch.randn(x.shape, device="cuda")
    y = y0.clone()
    assert moe.shared_tp.shared_tp_partial(x, ranks[1], y=y) is y
    assert torch.equal(y, y0 + parts[1])


@_needs_sm120
def test_shared_tp_gate():
    moe = _moe()
    sw = rank_weights(make_weights(32), "checkpoint")[0]
    x = torch.randn(129, H, device="cuda").to(torch.bfloat16)
    assert moe.shared_tp.shared_tp_partial(x, sw) is None                     # M > 128: caller's path
    assert moe.shared_tp.shared_tp_partial(x[:8].float(), sw) is None         # not BF16


@_needs_sm120
@pytest.mark.parametrize("m", [1, 37])
def test_partials_to_bf16(m):
    moe = _moe()
    a, b = torch.randn(m, H, device="cuda"), torch.randn(m, H, device="cuda")
    assert torch.equal(moe.combine.partials_to_bf16(a, b), (a + b).to(torch.bfloat16))
    assert torch.equal(moe.combine.partials_to_bf16(a), a.to(torch.bfloat16))
    assert moe.combine.partials_to_bf16(a.to(torch.bfloat16)) is None
