# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP2CTX_ROUTER_BF16S (not bitwise) numerics on the GPU: the BF16 N-stacked split router GEMM
(the family module minimax_m3/ops/router_bf16_split, ``trtllm::cublas_mm``; the dep2ctx target is its only user)
against the stock TF32 ``F.linear`` on the FP32 rows.

- At 1024 / 16384 rows the split logits are closer to the FP64 product than TF32 (max |error|), agree
  with the FP64 top-4 (sigmoid + correction bias) at least as often, and repeat bit for bit.
- Reported, not asserted: p99.99 |error| per arm and top-4 agreement against the stock router.

- Both gate classes the ModelCore binds at load (DEP2CTX_ROUTER_BF16S, a kept switch, on by default): the default
  ``MiniMaxM3GateBf16s`` returns the split logits bit for bit, and ``MiniMaxM3Gate`` (the switch's off path,
  TRTLLM_M31_DISABLE_DEP2CTX_ROUTER_BF16S=1) the TF32 ``F.linear`` on the FP32 rows bit for bit, eager, at a row
  count each side of the router cast's 1024-row floor.

The boundary's case-5 flavor (BF16 norm, no FP32 copy) is covered bit for bit by
test_modeling_v2_m31_dep2ctx_normq_v2_gpu.py (every write_norm / write_f32 / fp4 flavor vs the served op).
"""

import pytest
import torch

import tensorrt_llm  # noqa: F401
import tensorrt_llm._torch.custom_ops  # noqa: F401

H = 6144
E = 128
TOPK = 4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


@pytest.fixture(scope="module")
def rbs():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import router_bf16_split

    return router_bf16_split


@pytest.fixture
def tf32_on():
    """Today's served precision: torch's fp32 matmul as TF32."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    yield
    torch.backends.cuda.matmul.allow_tf32 = old


def _inputs(rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(E, H, generator=g, device="cuda") * 0.02
    scale = 2.0 ** torch.randint(-2, 3, (rows, 1), generator=g, device="cuda").float()
    x = (torch.randn(rows, H, generator=g, device="cuda") * scale).to(torch.bfloat16)
    bias = torch.randn(E, generator=g, device="cuda") * 0.01
    return w, x, bias


def _top(logits, bias):
    return torch.topk(torch.sigmoid(logits) + bias.double(), TOPK, dim=-1).indices.sort(-1).values


@pytest.mark.parametrize("terms", [2, 3])
@pytest.mark.parametrize("rows", [1024, 16384])
def test_split_router_closer_to_fp64_than_tf32(rbs, tf32_on, rows, terms):
    w, x, bias = _inputs(rows)
    wn = rbs.n_stacked_split(w, terms)
    new = rbs.logits(x, wn, terms)
    assert new.shape == (rows, E) and new.dtype == torch.float32 and new.is_contiguous()
    # Tolerance: exact; the same op on the same inputs (run-to-run determinism, no other implementation).
    assert torch.equal(new, rbs.logits(x, wn, terms)), "run to run"
    old = torch.nn.functional.linear(x.float(), w)
    ref = x.double() @ w.double().t()
    err_new = (new.double() - ref).abs()
    err_old = (old.double() - ref).abs()
    top_ref = _top(ref, bias)
    agree_new = int((_top(new.double(), bias) == top_ref).all(-1).sum())
    agree_old = int((_top(old.double(), bias) == top_ref).all(-1).sum())
    flips = int((_top(new.double(), bias) != _top(old.double(), bias)).any(-1).sum())
    print(
        f"[ROUTER_BF16S] rows {rows} terms {terms}: max|err| {float(err_new.max()):.3e} vs TF32 "
        f"{float(err_old.max()):.3e}; p99.99 {float(err_new.flatten().float().quantile(0.9999)):.3e} vs "
        f"{float(err_old.flatten().float().quantile(0.9999)):.3e}; top-4 vs fp64 {agree_new} vs {agree_old} "
        f"/ {rows}; rows whose set changes vs today {flips}"
    )
    assert float(err_new.max()) <= float(err_old.max())
    assert agree_new >= agree_old


@pytest.mark.parametrize("rows", [1023, 4096])
def test_both_gates_bound_at_load(rbs, tf32_on, rows):
    """The on path (``MiniMaxM3GateBf16s``) and the off path (``MiniMaxM3Gate``) of DEP2CTX_ROUTER_BF16S."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx import (  # noqa: E501
        modeling as dep2ctx,
    )

    w, x, bias = _inputs(rows, seed=7)
    gates = {}
    for cls in (dep2ctx.MiniMaxM3Gate, dep2ctx.MiniMaxM3GateBf16s):
        gate = cls(H, E, TOPK, 2.0).cuda()
        gate.load_weights([dict(weight=w, e_score_correction_bias=bias)])
        gates[cls.__name__] = gate
    off, on = gates["MiniMaxM3Gate"], gates["MiniMaxM3GateBf16s"]
    assert off.bf16s_weight() is None and on.bf16s_weight() is not None
    # Tolerance: exact; a ModelCore configuration check (which router the load binds): each gate must run this very
    # call on the same inputs, so the bits are equal; a gate bound to the other router differs by the TF32 rounding.
    assert torch.equal(off(x), torch.nn.functional.linear(x.float(), w)), (
        "off: the TF32 router on the FP32 rows"
    )
    assert torch.equal(
        on(x), rbs.logits(x, rbs.n_stacked_split(w, rbs.DEFAULT_TERMS), rbs.DEFAULT_TERMS)
    ), "on: the BF16 split router"
