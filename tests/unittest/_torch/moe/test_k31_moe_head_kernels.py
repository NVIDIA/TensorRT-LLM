# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sharded MoE head, the two kernels that run on one GPU.

* ``k31_chunked_tgv_gemm.run_chunked_tgv``: a GEMM that sums K in given chunks. With the chunk map of a row range
  (``kimi_k31_moe_head_shard.SPLITS``) its output must be the bits of the GEMM the replicated head runs there
  (router: ``dsv3_router_gemm_op``, FP32 output; latent down projection: ``dsv3_fused_a_gemm_op``, the op the
  model's ``_routed_projection`` calls at these rows), for the full weight and for one rank's slice of it, on inputs
  that include exact cancellation (K's second half repeats the first with the weight's sign flipped, so every output
  is the summation order's own rounding).
* ``k31_moe_prologue.k31_moe_prologue``: top-16 + MXFP8 quantization in one launch. Up to 64 rows it must return the
  bytes of ``kimi_k3_noaux_tc_mxfp8_quant``; with the TRTLLM-Gen runner's routing weights (unit scale) the same
  experts and MXFP8 bytes, and weights within 2^-7 relative of it.
"""

import pytest
import torch

HIDDEN, ROUTER, LATENT = 7168, 896, 3584


def _supported() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3):
        return False
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="CuTe DSL kernels; the chunk maps are cuBLAS's K split on SM103 (GB300)",
)


def _trt():
    return getattr(getattr(torch, "ops"), "trtllm")


def _battery(rows: int, n: int, seed: int):
    """``(x [rows, 7168], weight [n, 7168])`` BF16 pairs."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = (torch.randn(n, HIDDEN, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    cancel = weight.clone()
    cancel[:, HIDDEN // 2 :] = -cancel[:, : HIDDEN // 2]
    pairs = [
        ((torch.randn(rows, HIDDEN, generator=gen, device="cuda") * s).to(torch.bfloat16), weight)
        for s in (0.5, 4.0)
    ]
    one = (torch.randn(1, HIDDEN, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    pairs.append((one.repeat(rows, 1), weight))
    spikes = torch.randn(rows, HIDDEN, generator=gen, device="cuda") * 0.01
    spikes[:, ::97] = 30.0
    pairs.append((spikes.to(torch.bfloat16), weight))
    for _ in range(2):
        x = torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
        x[:, HIDDEN // 2 :] = x[:, : HIDDEN // 2]
        pairs.append((x, cancel))
    pairs.append((torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device="cuda"), weight))
    return pairs


def _router(x, w):
    return _trt().dsv3_router_gemm_op(x, w.t(), bias=None, out_dtype=torch.float32)


def _latent(x, w):
    return _trt().dsv3_fused_a_gemm_op(x, w.t(), None, None)


def _chunked(x, w, bounds, dtype, cta_n, stages):
    from tensorrt_llm._torch.kernels.blackwell.k31_chunked_tgv_gemm import (
        kind_tiles,
        run_chunked_tgv,
    )

    out = torch.empty(x.shape[0], kind_tiles(w.shape[0]) * 64, dtype=dtype, device=x.device)
    run_chunked_tgv(x, [(w, out, tuple(bounds))], cta_n, stages, True)
    return out[:, : w.shape[0]]


@pytest.mark.parametrize("rows", [33, 48, 49, 64, 65, 96])
@pytest.mark.parametrize("kind", ["router", "latent"])
def test_chunk_maps_are_bitwise(rows, kind) -> None:
    from tensorrt_llm._torch.modules import kimi_k31_moe_head_shard as head

    cta_n, stages, latent_bounds, router_bounds = head.shard_config(rows)
    n, bounds, dtype, ref_fn = (
        (ROUTER, router_bounds, torch.float32, _router)
        if kind == "router"
        else (LATENT, latent_bounds, torch.bfloat16, _latent)
    )
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    for i, (x, w) in enumerate(_battery(rows, n, seed=rows * 131 + n)):
        ref = ref_fn(x, w)
        for lo, hi in [(0, n)] + [(r * n // 8, (r + 1) * n // 8) for r in (0, 3, 7)]:
            out = _chunked(x, w[lo:hi], bounds, dtype, cta_n, stages)
            diff = int((out.contiguous().view(bits) != ref[:, lo:hi].contiguous().view(bits)).sum())
            assert diff == 0, f"{kind} rows={rows} weight rows {lo}-{hi} input {i}: {diff} differ"


def _prologue_inputs(rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(rows, ROUTER, generator=g, device="cuda", dtype=torch.float32)
    bias = torch.randn(ROUTER, generator=g, device="cuda", dtype=torch.float32) * 0.1
    x = (torch.randn(rows, LATENT, generator=g, device="cuda") * 3).to(torch.bfloat16)
    x[0, :32] = 0  # an all-zero block: scale byte 0, zero codes
    if rows > 1:
        x[1, 32:64] *= 1e4  # a block near the E4M3 range edge
    return logits, bias, x


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8).reshape(-1)


@pytest.mark.parametrize("rows", [1, 33, 48, 64])
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_prologue_matches_fused_noaux_quant(rows, scale) -> None:
    from tensorrt_llm._torch.moe.kernels.blackwell.k31_moe_prologue import k31_moe_prologue

    logits, bias, x = _prologue_inputs(rows, seed=rows * 17)
    out = k31_moe_prologue(logits, bias, scale, x)
    ref = _trt().kimi_k3_noaux_tc_mxfp8_quant(logits, bias, x, scale)
    for name, a, b in zip(("ids", "weights", "x_fp8", "x_sf"), out, ref):
        assert torch.equal(_bytes(a), _bytes(b)), f"{name} differs at {rows} rows, scale {scale}"


@pytest.mark.parametrize("rows", [33, 64, 65, 96])
def test_prologue_runner_weights(rows) -> None:
    from tensorrt_llm._torch.moe.kernels.blackwell.k31_moe_prologue import k31_moe_prologue

    logits, bias, x = _prologue_inputs(rows, seed=rows * 19)
    ids, weights, x_fp8, x_sf = k31_moe_prologue(logits, bias, 1.0, x, True)
    r_ids, r_weights, r_fp8, r_sf = k31_moe_prologue(logits, bias, 1.0, x)
    assert torch.equal(ids, r_ids), "the runner's weights must not change the top-16"
    assert torch.equal(_bytes(x_fp8), _bytes(r_fp8)) and torch.equal(_bytes(x_sf), _bytes(r_sf))
    # FP32 arithmetic instead of one FP64 rounding: within 2^-7 relative (one BF16 step at the bottom of a binade)
    rel = (weights.float() - r_weights.float()).abs() / r_weights.float().abs().clamp_min(1e-6)
    assert float(rel.max()) <= 2**-7, f"weights differ by {float(rel.max()):.3e} relative"
    total = weights.float().sum(dim=1)
    assert float((total - 1.0).abs().max()) < 2e-2
    with pytest.raises(ValueError):
        k31_moe_prologue(logits, bias, 2.5, x, True)
