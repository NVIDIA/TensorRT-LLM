# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the Python side of ``TRTLLM_K3_MERGED_AR_QUANT``.

The gate that makes the merged MoE all-reduce quantize its latent rows (R128c4 FP8 for the Rubin MXFP8 GEMM): the
decisions of ``KimiK3MoERuntime._merged_quant_blocker``, the all-reduce call and the return contract of
``_merged_reduce``, and the plumbing of ``AllReduceParams.quant_rows``. The kernel itself is covered by
``multi_gpu/test_mnnvl_allreduce.py`` and the end-to-end bits by ``multi_gpu/test_kimi_k3_merged_moe_allreduce.py``.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.distributed import AllReduceFusionOp, AllReduceParams
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm._torch.models import modeling_kimi_linear as mkl

HIDDEN = 7168
LATENT = 3584
MAX_TOKENS = 128
OP = AllReduceFusionOp.RESIDUAL_RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4


class _RubinUpProj(mkl._Fp8BlockScaleWeightReadLinear):
    """The FP8 weight-read up-projection with the Rubin prequantized input, without weights."""

    supports_prequantized_input = True


class _NoPrequantizedUpProj(mkl._Fp8BlockScaleWeightReadLinear):
    """The FP8 weight read on a device without the Rubin GEMM (DeepGEMM variant): no R128c4 input."""

    supports_prequantized_input = False


class _AllReduce:
    """Stand-in of the routed all-reduce: records the call and returns shaped zeros."""

    def __init__(self, mnnvl=True):
        self.mnnvl_allreduce = object() if mnnvl else None
        self.calls = []

    def __call__(self, x, *, all_reduce_params):
        self.calls.append((x, all_reduce_params))
        rows = x.shape[0]
        op = all_reduce_params.fusion_op
        if op == OP:
            quant_rows = all_reduce_params.quant_rows
            padded = (quant_rows + 127) // 128 * 128
            return (
                torch.zeros((quant_rows, LATENT), dtype=torch.uint8).view(torch.float8_e4m3fn),
                torch.zeros(padded * LATENT // 32, dtype=torch.uint8),
                torch.arange(rows * LATENT, dtype=torch.float32).bfloat16().view(rows, LATENT),
            )
        return torch.zeros_like(x), torch.arange(rows * LATENT).bfloat16().view(rows, LATENT)


def _runtime(all_reduce, up_proj):
    runtime = mkl.KimiK3MoERuntime.__new__(mkl.KimiK3MoERuntime)
    nn.Module.__init__(runtime)
    runtime.hidden_size = HIDDEN
    runtime.moe_hidden_size = LATENT
    runtime.routed_experts = SimpleNamespace(all_reduce=all_reduce)
    runtime.routed_expert_norm = SimpleNamespace(
        weight=torch.ones(LATENT, dtype=torch.bfloat16), variance_epsilon=1e-6
    )
    runtime.routed_expert_up_proj = up_proj
    return runtime


@pytest.fixture
def gate_on(monkeypatch):
    monkeypatch.setattr(mkl, "_K3_MERGED_AR_QUANT", True)
    monkeypatch.setattr(mkl, "_K3_MERGED_MOE_AR_MAX_TOKENS", MAX_TOKENS)


def _up_proj():
    return _RubinUpProj.__new__(_RubinUpProj)


def test_blocker_none_when_every_prerequisite_holds(gate_on):
    runtime = _runtime(_AllReduce(), _up_proj())
    assert runtime._merged_quant_blocker(MAX_TOKENS, torch.bfloat16) is None


def test_gate_default_is_off(monkeypatch):
    monkeypatch.setattr(mkl, "_K3_MERGED_AR_QUANT", False)
    runtime = _runtime(_AllReduce(), _up_proj())
    assert "TRTLLM_K3_MERGED_AR_QUANT" in runtime._merged_quant_blocker(8, torch.bfloat16)


@pytest.mark.parametrize(
    "case",
    ["dtype", "width", "compiling", "tokens", "not_mnnvl", "dense_up", "no_prequantized_up"],
)
def test_blocker_falls_back(gate_on, monkeypatch, case):
    all_reduce, up_proj, dtype, tokens = _AllReduce(), _up_proj(), torch.bfloat16, 8
    runtime = _runtime(all_reduce, up_proj)
    if case == "dtype":
        dtype = torch.float16
    elif case == "width":
        runtime.moe_hidden_size = 3584 + 64
    elif case == "compiling":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif case == "tokens":
        tokens = MAX_TOKENS + 1
    elif case == "not_mnnvl":
        runtime.routed_experts.all_reduce = _AllReduce(mnnvl=False)
    elif case == "dense_up":
        runtime.routed_expert_up_proj = nn.Linear(4, 4)
    elif case == "no_prequantized_up":
        runtime.routed_expert_up_proj = _NoPrequantizedUpProj.__new__(_NoPrequantizedUpProj)
    assert runtime._merged_quant_blocker(tokens, dtype) is not None


def test_blocker_unlimited_tokens_when_max_is_zero(gate_on, monkeypatch):
    monkeypatch.setattr(mkl, "_K3_MERGED_MOE_AR_MAX_TOKENS", 0)
    runtime = _runtime(_AllReduce(), _up_proj())
    assert runtime._merged_quant_blocker(4096, torch.bfloat16) is None


@pytest.mark.parametrize("num_tokens", [1, 6, MAX_TOKENS])
def test_merged_reduce_gate_on_quantizes_only_the_latent_rows(gate_on, num_tokens):
    all_reduce = _AllReduce()
    runtime = _runtime(all_reduce, _up_proj())
    rows = num_tokens * (1 + HIDDEN // LATENT)
    buffer = torch.zeros(rows * LATENT, dtype=torch.bfloat16)
    zero_residual = torch.zeros_like(buffer)
    latent_fp8, latent_scale, shared = runtime._merged_reduce(buffer, zero_residual, num_tokens)

    ((x, params),) = all_reduce.calls
    assert x.shape == (rows, LATENT)
    assert params.fusion_op == OP
    assert params.quant_rows == num_tokens
    assert params.residual.shape == (rows, LATENT)
    assert params.norm_weight is runtime.routed_expert_norm.weight
    assert latent_fp8.dtype == torch.float8_e4m3fn and latent_fp8.shape == (num_tokens, LATENT)
    assert latent_scale.dtype == torch.uint8
    # The shared rows follow the latent rows of the residual output.
    expected = torch.arange(rows * LATENT, dtype=torch.float32).bfloat16().view(rows, LATENT)
    assert torch.equal(shared, expected[num_tokens:].reshape(num_tokens, HIDDEN))


def test_merged_reduce_gate_off_keeps_unquantized_merged_ar(monkeypatch):
    monkeypatch.setattr(mkl, "_K3_MERGED_AR_QUANT", False)
    num_tokens = 6
    all_reduce = _AllReduce()
    runtime = _runtime(all_reduce, _up_proj())
    rows = num_tokens * (1 + HIDDEN // LATENT)
    buffer = torch.zeros(rows * LATENT, dtype=torch.bfloat16)
    normed, scale, shared = runtime._merged_reduce(buffer, torch.zeros_like(buffer), num_tokens)
    ((_, params),) = all_reduce.calls
    assert params.fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM
    assert params.quant_rows == 0
    assert scale is None
    assert normed.shape == (num_tokens, LATENT) and shared.shape == (num_tokens, HIDDEN)


def test_merged_reduce_blocked_call_never_requests_the_new_op(gate_on):
    """A gated call that a prerequisite blocks must not reach an all-reduce that does not know the op."""
    num_tokens = 6
    all_reduce = _AllReduce(mnnvl=False)
    runtime = _runtime(all_reduce, _up_proj())
    rows = num_tokens * (1 + HIDDEN // LATENT)
    buffer = torch.zeros(rows * LATENT, dtype=torch.bfloat16)
    _, scale, _ = runtime._merged_reduce(buffer, torch.zeros_like(buffer), num_tokens)
    ((_, params),) = all_reduce.calls
    assert params.fusion_op == AllReduceFusionOp.RESIDUAL_RMS_NORM
    assert scale is None


def test_all_reduce_params_quant_rows_plumbing():
    residual = torch.zeros(4, 8)
    assert AllReduceParams(fusion_op=OP, residual=residual).quant_rows == 0
    assert AllReduceParams(fusion_op=OP, residual=residual, quant_rows=3).quant_rows == 3
    assert AllReduceParams().quant_rows == 0
    # The residual operand is mandatory for the new op, as for the other residual fusions.
    with pytest.raises(AssertionError):
        AllReduceParams(fusion_op=OP)


def test_new_op_is_mnnvl_only_and_numbered_after_r128c4():
    assert int(OP) == 12
    assert int(AllReduceFusionOp.RMS_NORM_QUANT_FP8_BLOCKSCALE_R128C4) == 11
    assert OP in MNNVLAllReduce.SUPPORTED_FUSION_OPS
