# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1 sm_103 DEP ModelCore's decode-step routing and pinned GEMM tactics against the stock path.

* The staged router chain (one launch: router GEMM, ordered split-K reduce, top-k into the MegaMoE staging rows) gives
  the gate's stock GEMM's logits bit for bit (`trtllm::cublas_mm` of `cat([x] * 3)` and the BF16 split router
  weight) at every row count the chain admits, and the stock chain's staging bit for bit (that GEMM followed by the
  route stage) at the smallest and largest row counts and the padded 64-row tile form, top-k 8, with the DEP16 and the
  DEP32 (lane weights) launch forms, once with every row live and no placement and once with a live-row word and an
  expert placement.
* Every weight-first GEMM tactic the decode step pins (and the SwiGLU epilogue's) passes FlashInfer's own
  `can_implement` for the GEMM it is launched on.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers import (  # noqa: E501
        plan,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers.decoder import (  # noqa: E501
        DECODE_MAX_ROWS,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep.layers.kernels import (  # noqa: E501
        m31_gen_fuse,
        m31_router_chain,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

from tensorrt_llm._torch.models.modeling_minimaxm3 import split_router_weight_bf16

NUM_EXPERTS = 128
HIDDEN = 6144
TOP_K = 8
ROUTED_SCALING = 2.5
# Staging rows past the step's rows: the bucket's padded tail.
BUCKET_TAIL = 24


def _sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


needs_sm103 = pytest.mark.skipif(not _sm103(), reason="needs an sm_103 GPU")


@pytest.fixture(scope="module")
def router():
    gen = torch.Generator(device="cuda").manual_seed(1234)
    weight = torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02
    bias = torch.randn(NUM_EXPERTS, device="cuda", generator=gen) * 0.1
    placement = torch.randperm(NUM_EXPERTS, device="cuda", generator=gen).to(torch.int32)
    return split_router_weight_bf16(weight), bias, placement


def _stock_logits(x: torch.Tensor, split_weight: torch.Tensor) -> torch.Tensor:
    """MiniMaxM3Gate.forward on BF16 rows with a split weight."""
    terms = split_weight.shape[1] // HIDDEN
    return torch.ops.trtllm.cublas_mm(
        torch.cat([x] * terms, dim=-1), split_weight.t(), bias=None, out_dtype=torch.float32
    )


def _bucket(rows: int):
    idx = torch.full((rows + BUCKET_TAIL, TOP_K), 7, dtype=torch.int64, device="cuda")
    w = torch.full((rows + BUCKET_TAIL, TOP_K), 3.0, dtype=torch.float32, device="cuda")
    return idx, w


def _live_word(rows: int, live: str):
    if live == "all":
        return None
    # Four requests, three of them real: the last quarter of the rows are padding rows.
    return torch.tensor([3 | (4 << 16)], dtype=torch.int32, device="cuda")


@needs_sm103
@pytest.mark.parametrize("rows", sorted(plan.ROUTER_CHAIN_STAGE_KERNEL))
def test_router_chain_logits_are_the_gate_gemm(router, rows):
    split_weight, bias, _ = router
    m31_router_chain.load(16)
    assert m31_router_chain.stage_ready(rows), f"the cluster form of {rows} rows is not resident"
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    idx, w = _bucket(rows)
    logits = m31_router_chain.stage(x, split_weight, bias, TOP_K, ROUTED_SCALING, idx, w)
    assert logits is not None
    expected = _stock_logits(x, split_weight)
    assert torch.equal(logits.view(torch.int32), expected.view(torch.int32))


@needs_sm103
@pytest.mark.parametrize("live, placed", [("all", False), ("partial", True)])
@pytest.mark.parametrize("world_size", [16, 32])
@pytest.mark.parametrize("rows", [8, 120, 160])
def test_router_chain_staging_is_the_stock_chain(router, world_size, rows, live, placed):
    split_weight, bias, placement = router
    m31_router_chain.load(world_size)
    slots = placement if placed else None
    word = _live_word(rows, live)
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
    idx, w = _bucket(rows)
    assert (
        m31_router_chain.stage(
            x,
            split_weight,
            bias,
            TOP_K,
            ROUTED_SCALING,
            idx,
            w,
            live_word=word,
            slot_of_expert=slots,
        )
        is not None
    )
    ref_idx, ref_w = _bucket(rows)
    m31_gen_fuse.route_stage(
        _stock_logits(x, split_weight),
        bias,
        TOP_K,
        ROUTED_SCALING,
        ref_idx,
        ref_w,
        rows,
        live_word=word,
        slot_of_expert=slots,
    )
    assert torch.equal(idx, ref_idx)
    assert torch.equal(w.view(torch.int32), ref_w.view(torch.int32))


def _pinned_weight_first_gemms():
    """(m, n, k, tactic) of every weight-first GEMM `solopt_mxfp8_pins.run` / `run_swiglu_mxfp8` launches."""
    for n, k in sorted(plan.WEIGHT_FIRST_SHAPES):
        for m in range(1, DECODE_MAX_ROWS + 1):
            if plan.weight_first_takes(m, n, k):
                yield m, n, k, plan.entry_for(m, n, k)


def test_weight_first_tactics_pass_flashinfer_can_implement():
    cutlass = pytest.importorskip("cutlass")
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    checked = 0
    for m, n, k, tactic in _pinned_weight_first_gemms():
        mma_tiler_mn, cluster_shape_mn, swap_ab, _, split_k = tactic
        assert split_k == 1, (m, n, k, tactic)
        kernel_m, kernel_n = (n, m) if swap_ab else (m, n)
        assert Sm100BlockScaledPersistentDenseGemmKernel.can_implement(
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            32,
            cutlass.BFloat16,
            mma_tiler_mn,
            cluster_shape_mn,
            kernel_m,
            kernel_n,
            k,
            1,
            "k",
            "k",
            "m" if swap_ab else "n",
        ), (m, n, k, tactic)
        checked += 1
    assert checked > 0
