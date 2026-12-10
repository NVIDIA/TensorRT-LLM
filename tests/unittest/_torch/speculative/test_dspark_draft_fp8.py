# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_DSPARK_DRAFT_FP8: which drafter GEMMs take the FP8 copy of their weight, that a copy is made once and
outside a CUDA graph capture, and that its GEMM is the BF16 one within the FP8 conversion's error."""

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.speculative import dspark_draft_gemm as dg
from tensorrt_llm._utils import get_sm_version

_FP8_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="the FP8 block-scale GEMMs need SM100 or SM103",
)

# The K3.1 drafters' weights on a Helix decode rank: role -> (rows, columns). "qkv" is the GQA drafter's
# [q | k | v] projection (96 query heads and 2 x 16 key / value heads of 64, over 8 ranks).
_SHAPES = {
    "q_kv_a": (2112, 7168),
    "qkv": (1024, 7168),
    "gate_up": (3584, 7168),
    "down": (7168, 1792),
    "o_proj": (7168, 1024),
    "ctx_latent": (2880, 7168),
    "lm_head": (20480, 7168),
}


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(dg, "_FP8_COPIES", {})
    monkeypatch.setattr(dg, "_FP8_CAPTURE_WARNED", set())
    monkeypatch.delenv(dg.DRAFT_GEMM_ENV_VAR, raising=False)
    monkeypatch.delenv(dg.DRAFT_FP8_ENV_VAR, raising=False)


def _operands(m, n, k, seed=0, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    weight = (torch.randn(n, k, device=device, generator=gen) * 0.02).to(torch.bfloat16)
    x = torch.randn(m, k, device=device, generator=gen).to(torch.bfloat16)
    return x, weight


def _relative_error(got, want):
    return (
        torch.linalg.vector_norm(got.float() - want.float())
        / torch.linalg.vector_norm(want.float())
    ).item()


def test_roles_cover_the_weights_the_drafter_streams():
    assert dg._FP8_ROLES == set(_SHAPES)
    # q_b keeps its BF16 kernel.
    assert "q_b" in dg._PINS and "q_b" not in dg._FP8_ROLES


@pytest.mark.cpu_only
def test_cpu_operands_keep_the_module_path(monkeypatch):
    monkeypatch.setenv(dg.DRAFT_FP8_ENV_VAR, "1")
    x, weight = _operands(6, 256, 256, device="cpu")
    assert dg.draft_fp8_enabled()
    assert dg.draft_gemm(x, weight, "gate_up") is None
    assert not dg._FP8_COPIES


@_FP8_GPU
def test_off_by_default():
    x, weight = _operands(6, 256, 256)
    assert not dg.draft_fp8_enabled()
    for role in sorted(dg._FP8_ROLES):
        assert dg.draft_gemm(x, weight, role) is None
    assert not dg._FP8_COPIES


@_FP8_GPU
@pytest.mark.parametrize("role", sorted(_SHAPES))
@pytest.mark.parametrize("m", [1, 6, 48, 300])
def test_fp8_copy_gemm_is_the_bf16_gemm_within_the_conversion_error(role, m, monkeypatch):
    monkeypatch.setenv(dg.DRAFT_FP8_ENV_VAR, "1")
    n, k = _SHAPES[role]
    x, weight = _operands(m, n, k, seed=m)
    got = dg.draft_gemm(x, weight, role)
    assert got is not None and got.dtype == torch.bfloat16 and tuple(got.shape) == (m, n)
    assert got.is_contiguous()
    assert _relative_error(got, F.linear(x, weight)) < 0.06
    # Leading dimensions of the input are kept.
    block = dg.draft_gemm(x.view(1, m, k), weight, role)
    assert tuple(block.shape) == (1, m, n) and torch.equal(block.view(m, n), got)


@_FP8_GPU
def test_one_copy_per_weight(monkeypatch):
    monkeypatch.setenv(dg.DRAFT_FP8_ENV_VAR, "1")
    x, weight = _operands(6, 512, 256)
    first = dg.draft_gemm(x, weight, "gate_up")
    (entry,) = dg._FP8_COPIES.values()
    assert entry[0] is weight and tuple(entry[1].shape) == (512, 256)
    assert torch.equal(dg.draft_gemm(x, weight, "gate_up"), first)
    assert len(dg._FP8_COPIES) == 1 and next(iter(dg._FP8_COPIES.values())) is entry
    # Another weight of the same shape, and a row range of the first one, are weights of their own.
    other = weight.clone()
    assert torch.equal(dg.draft_gemm(x, other, "gate_up"), first)
    head = dg.draft_gemm(x, weight[:256], "gate_up")
    assert len(dg._FP8_COPIES) == 3
    assert _relative_error(head, F.linear(x, weight[:256])) < 0.06


@_FP8_GPU
def test_other_roles_and_off_grid_operands_keep_their_path(monkeypatch):
    monkeypatch.setenv(dg.DRAFT_FP8_ENV_VAR, "1")
    x, weight = _operands(6, 256, 256)
    assert dg.draft_gemm(x, weight, "q_b") is None
    # Columns off the 128 grid, rows off the 16 grid, FP32 operands, rows that are not contiguous.
    assert dg.draft_gemm(x[:, :200].contiguous(), weight[:, :200].contiguous(), "gate_up") is None
    assert dg.draft_gemm(x, weight[:100], "gate_up") is None
    assert dg.draft_gemm(x.float(), weight, "gate_up") is None
    assert dg.draft_gemm(x, weight.float(), "gate_up") is None
    wide, _ = _operands(6, 16, 512)
    assert dg.draft_gemm(wide[:, ::2], weight, "gate_up") is None
    assert dg.draft_gemm(x[:0], weight, "gate_up") is None
    assert not dg._FP8_COPIES


@_FP8_GPU
def test_fp8_copy_takes_precedence_over_the_pinned_kernel(monkeypatch):
    monkeypatch.setenv(dg.DRAFT_FP8_ENV_VAR, "1")
    n, k = _SHAPES["gate_up"]
    x, weight = _operands(6, n, k)
    fp8 = dg.draft_gemm(x, weight, "gate_up")
    monkeypatch.setenv(dg.DRAFT_GEMM_ENV_VAR, "1")
    assert torch.equal(dg.draft_gemm(x, weight, "gate_up"), fp8)
    # o_proj has no pinned kernel: without the FP8 switch it keeps its module path.
    monkeypatch.delenv(dg.DRAFT_FP8_ENV_VAR)
    o_x, o_weight = _operands(6, *_SHAPES["o_proj"])
    assert dg.draft_gemm(o_x, o_weight, "o_proj") is None


@_FP8_GPU
def test_first_use_inside_a_graph_capture_keeps_the_bf16_gemm(monkeypatch):
    monkeypatch.setenv(dg.DRAFT_FP8_ENV_VAR, "1")
    x, weight = _operands(6, 512, 256)
    plain = F.linear(x, weight)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        inside = dg.draft_gemm(x, weight, "down")
        x + 1  # a capture of its own kernel
    assert inside is None and not dg._FP8_COPIES
    assert len(dg._FP8_CAPTURE_WARNED) == 1
    # Once the copy exists, a capture runs the FP8 GEMM.
    eager = dg.draft_gemm(x, weight, "down")
    assert eager is not None and len(dg._FP8_COPIES) == 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dg.draft_gemm(x, weight, "down")
    assert captured is not None
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)
    assert _relative_error(captured, plain) < 0.06
