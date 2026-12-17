# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_GEMM_PROVIDER (gemm_provider.py) at 65..128 decode rows: qkv [9856, 6144], o_proj [6144, 8192], the shared
gate_up [6144, 6144] and the shared down [6144, 3072] on cuBLASLt at one pinned algorithm (DEP_GEMM_CUBLASLT); o_proj
and the shared gate_up on CuteDSLMXFP8RubinLinear at split-K 2 without it.

* the route: only those shapes, only those rows, phase 1 with DEP_GEMM_CUBLASLT off, nothing with the switch off;
* DEP_GEMM_PROVIDER_MID (default ON, kill switch): qkv / o_proj on cuBLASLt at 24..64 rows too (the shared shapes keep
  the table), off with its switch or without DEP_GEMM_CUBLASLT, and a declined shape keeps the pinned tactic;
* on an SM107 GPU: the output is close to the pinned full-K tactic (rel-L2 <= 1e-2 on split-K 2, <= 1e-4 on cuBLASLt),
  deterministic, and a CUDA graph replays it bit for bit; the hand-off GEMM returns it and the pinned tactic runs where
  it declines; with DEP_GEMM_CUBLASLT off o_proj and the shared gate_up are split-K 2's output.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    gemm_provider,
    merge_mxfp8,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm import (
    mxfp8_cute_pinned_tactics as pin,
)
from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
needs_sm107 = pytest.mark.skipif(not SM107, reason="needs an SM107 GPU")

CUBLASLT = (gemm_provider.CUBLASLT, gemm_provider.CUBLASLT_ALGO66)
RUBIN = (gemm_provider.RUBIN, gemm_provider.RUBIN_SPLIT_K2)
ROUTED = {
    "qkv_proj": ((9856, 6144), CUBLASLT),
    "o_proj": ((6144, 8192), CUBLASLT),
    "shared_gate_up": ((6144, 6144), CUBLASLT),
    "shared_down": ((6144, 3072), CUBLASLT),
}


MID = {"qkv_proj": (9856, 6144), "o_proj": (6144, 8192)}


def _operands(n, k, rows, seed):
    from flashinfer import mxfp8_quantize

    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.02
    a = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    w_mx, w_sf = mxfp8_quantize(w, is_sf_swizzled_layout=True)
    a_mx, a_sf = mxfp8_quantize(a, is_sf_swizzled_layout=True)
    return a_mx, a_sf, w_mx, w_sf


@needs_sm107
@torch.inference_mode()
@pytest.mark.parametrize(
    "name,rows",
    [(name, rows) for name in ROUTED for rows in (72, 96, 128)]
    + [(name, rows) for name in MID for rows in (24, 32, 33, 40, 48, 56, 64)],
)
def test_the_provider_is_close_to_the_pinned_tactic_and_deterministic(name, rows, monkeypatch):
    monkeypatch.setattr(gemm_provider, "DEP_GEMM_PROVIDER", True)
    (n, k), routed = ROUTED[name]
    a_mx, a_sf, w_mx, w_sf = _operands(n, k, rows, seed=rows + n % 97)
    first = gemm_provider.run(a_mx, a_sf, w_mx, w_sf, torch.bfloat16)
    assert first is not None and first.shape == (rows, n) and first.dtype == torch.bfloat16
    again = gemm_provider.run(a_mx, a_sf, w_mx, w_sf, torch.bfloat16)
    assert torch.equal(first.view(torch.int16), again.view(torch.int16)), (
        f"{routed[0]} must be deterministic"
    )
    # below the table's row floor the pinned tactic is engaged for the test only (bitwise FlashInfer's default there)
    floor = rows if rows < pin.MIN_ROWS else None
    with pin.engaged_for("test DEP_GEMM_PROVIDER", min_rows=floor):
        pinned = pin.run(a_mx, a_sf, w_mx, w_sf, torch.bfloat16)
    assert pinned is not None
    rel = ((first.float() - pinned.float()).norm() / pinned.float().norm()).item()
    bound = 1e-4 if routed == CUBLASLT else 1e-2
    assert rel <= bound, f"{routed[0]}: rel-L2 {rel:.3e} vs the pinned full-K tactic"


@needs_sm107
@torch.inference_mode()
@pytest.mark.parametrize("rows", (24, 48, 96))
@pytest.mark.parametrize("name", ["o_proj", "qkv_proj"])
def test_a_cuda_graph_replays_the_provider_output(name, rows, monkeypatch):
    monkeypatch.setattr(gemm_provider, "DEP_GEMM_PROVIDER", True)
    (n, k), _ = ROUTED[name]
    a_mx, a_sf, w_mx, w_sf = _operands(n, k, rows, seed=3)
    eager = gemm_provider.run(a_mx, a_sf, w_mx, w_sf, torch.bfloat16).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = gemm_provider.run(a_mx, a_sf, w_mx, w_sf, torch.bfloat16)
    captured.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int16), eager.view(torch.int16))


def _method():
    method = MXFP8LinearMethod()
    method.__class__ = merge_mxfp8.DepMergeMxfp8LinearMethod
    method.use_cutlass = True
    method.backend = "trtllm"
    method.use_native_autotuner = False
    method._flashinfer_autotuned = False
    method.tune_decode_graph_backends = True
    return method
