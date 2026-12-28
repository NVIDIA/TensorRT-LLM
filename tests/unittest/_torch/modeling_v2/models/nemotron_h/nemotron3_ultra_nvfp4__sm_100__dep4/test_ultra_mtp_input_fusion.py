# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra dual RMSNorm/concat, FlashInfer parity and changed-input graph replay.

The full SM100 prefill envelope uses the large test marker. Sampling and cache behavior have separate model tests.
"""

import math
from types import SimpleNamespace

import flashinfer.norm
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4 import (  # noqa: E501
    mtp,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm import (
    dual_rmsnorm_concat as dual_norm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.dual_rmsnorm_concat import (
    EPS,
    HIDDEN,
    can_fuse_dual_rmsnorm_concat,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.norm.dual_rmsnorm_concat import (
    dual_rmsnorm_concat as op,
)

__extra_import_path__ = ["../../.."]
from _validating import certifying  # noqa: E402,F401 — fixture by name

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="requires an SM100 GPU",
)


def _inputs(rows: int, near_eps: bool = False) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(72000 + rows)
    embedding = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator)
    hidden = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=generator)
    embedding.mul_(0.001 if near_eps else 0.25)
    hidden.mul_(0.003 if near_eps else 4.0)
    if near_eps:
        embedding[0].zero_()
        hidden[0].fill_(0.001)
    return dict(
        embedding=embedding,
        hidden_states=hidden,
        embedding_weight=torch.linspace(0.5, 1.5, HIDDEN, device="cuda", dtype=torch.bfloat16),
        hidden_weight=torch.linspace(1.8, 0.8, HIDDEN, device="cuda", dtype=torch.bfloat16),
        eps=EPS,
    )


def _distribution(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    values, reference = actual.float(), expected.float()
    difference = values - reference
    rel_rms = difference.square().mean().sqrt() / reference.square().mean().sqrt().clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(values.flatten(), reference.flatten(), dim=0)
    row_scale = reference.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    errors = (difference.abs() / row_scale).flatten()
    # torch.quantile cannot accept >2^24 elements; sample a fixed row-major
    # stride only for the percentile. RMS/cosine include the complete output.
    errors = errors[:: max(1, errors.numel() // (1 << 20))]
    return dict(
        relative_l2=rel_rms.item(),
        cosine=cosine.item(),
        normalized_error_p99=torch.quantile(errors, 0.99).item(),
    )


def _compare(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    assert actual.is_contiguous() and torch.isfinite(actual).all()
    metrics = _distribution(actual, expected)
    print("ULTRA_MTP_INPUT_FUSION_ERROR", metrics)
    # FP32 sum/rsqrt order can move outputs at BF16 rounding midpoints. The
    # established dual-norm entry allows 0.25 BF16 ulp in relative RMS; its
    # distribution bound also avoids turning one rare midpoint into failure.
    rms_budget = 0.25 * 2**-8
    assert metrics["relative_l2"] <= rms_budget, metrics
    assert metrics["cosine"] >= math.sqrt(1 - rms_budget**2) - 2**-22, metrics
    assert metrics["normalized_error_p99"] <= 2 * 2**-8, metrics


def _native(args: dict) -> torch.Tensor:
    return torch.cat(
        [
            flashinfer_rmsnorm(args["embedding"], args["embedding_weight"], args["eps"]),
            flashinfer_rmsnorm(args["hidden_states"], args["hidden_weight"], args["eps"]),
        ],
        dim=-1,
    )


def _assert_native_codes(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Compare every BF16 code, including the sign bit of zero."""
    assert actual.dtype == expected.dtype == torch.bfloat16 and actual.shape == expected.shape
    actual_codes, expected_codes = actual.view(torch.int16), expected.view(torch.int16)
    assert torch.equal(actual_codes, expected_codes), (
        f"{torch.count_nonzero(actual_codes != expected_codes).item()} BF16 codes differ"
    )
    print("ULTRA_MTP_INPUT_NATIVE_CODES_EQUAL", actual.numel())


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(c, id=c.why, marks=pytest.mark.large if c.spec.get("large") else ())
        for c in op.CELLS
    ],
)
@requires_cuda
def test_dual_rmsnorm_concat_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _inputs(cell.spec["rows"], cell.spec.get("near_eps", False))
    saved = {name: value.clone() for name, value in args.items() if isinstance(value, torch.Tensor)}
    assert can_fuse_dual_rmsnorm_concat(**args)
    actual = op(**args)
    _compare(actual, op.reference(**args))
    native = _native(args)
    if not flashinfer.norm._use_cuda_norm(torch.device("cuda")):
        # The kernel intentionally preserves FlashInfer CuTe's geometry and
        # arithmetic; this is stronger than distributional reference parity.
        _assert_native_codes(actual, native)
    else:
        _compare(actual, native)
    assert actual.data_ptr() not in {args["embedding"].data_ptr(), args["hidden_states"].data_ptr()}
    for name, value in saved.items():
        torch.testing.assert_close(args[name], value, rtol=0, atol=0)
    if cell.spec.get("near_eps"):
        assert torch.count_nonzero(actual[0, :HIDDEN]).item() == 0
        assert torch.count_nonzero(actual[0, HIDDEN:]).item() == HIDDEN


@requires_cuda
def test_wrong_weight_and_joint_norm_controls(certifying) -> None:  # noqa: F811
    certifying(op)
    args = _inputs(7, near_eps=True)
    expected = op.reference(**args)
    _compare(op(**args), expected)
    wrong_weight = op(
        **{
            **args,
            "embedding_weight": args["hidden_weight"],
            "hidden_weight": args["embedding_weight"],
        }
    )
    joined = torch.cat([args["embedding"], args["hidden_states"]], dim=-1).float()
    weights = torch.cat([args["embedding_weight"], args["hidden_weight"]]).float()
    wrong_joint = (joined * torch.rsqrt(joined.square().mean(-1, keepdim=True) + EPS) * weights).to(
        torch.bfloat16
    )
    for name, result in (("swapped_weight", wrong_weight), ("joint_norm", wrong_joint)):
        metrics = _distribution(result, expected)
        print("ULTRA_MTP_INPUT_FUSION_NEGATIVE", name, metrics)
        assert metrics["relative_l2"] > 0.1, (name, metrics)


@requires_cuda
def test_graph_replay_reads_both_inputs_and_weights(certifying) -> None:  # noqa: F811
    certifying(op)
    args = _inputs(60)
    _compare(op(**args), op.reference(**args))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(**args)
    graph.replay()
    _compare(captured, op.reference(**args))
    old = captured.clone()
    args["embedding"].mul_(-0.5).add_(0.125)
    args["hidden_states"].add_(0.5)
    args["embedding_weight"].add_(0.25)
    args["hidden_weight"].mul_(-1)
    graph.replay()
    _compare(captured, op.reference(**args))
    native = _native(args)
    if not flashinfer.norm._use_cuda_norm(torch.device("cuda")):
        _assert_native_codes(captured, native)
    else:
        _compare(captured, native)
    assert not torch.equal(captured, old)
    args["embedding"].zero_()
    args["hidden_states"].zero_()
    graph.replay()
    native = _native(args)
    if not flashinfer.norm._use_cuda_norm(torch.device("cuda")):
        _assert_native_codes(captured, native)
    else:
        torch.testing.assert_close(captured, native, rtol=0, atol=0)
    assert torch.count_nonzero(captured).item() == 0, "stale rows survived graph replay"


@pytest.mark.parametrize(
    "invalid", ["width", "height", "height_above", "dtype", "layout", "weight", "eps"]
)
@requires_cuda
def test_unsupported_metadata_has_target_fallback_and_loud_op_error(invalid: str) -> None:
    args = _inputs(1)
    if invalid == "width":
        args["embedding"] = args["embedding"][:, : HIDDEN // 2].contiguous()
        args["hidden_states"] = args["hidden_states"][:, : HIDDEN // 2].contiguous()
    elif invalid == "height":
        args["embedding"] = args["embedding"][:0]
        args["hidden_states"] = args["hidden_states"][:0]
    elif invalid == "height_above":
        args["embedding"] = torch.empty(8193, HIDDEN, dtype=torch.bfloat16, device="cuda")
        args["hidden_states"] = args["embedding"]
    elif invalid == "dtype":
        args["hidden_states"] = args["hidden_states"].float()
    elif invalid == "layout":
        args["embedding"] = torch.empty(1, HIDDEN * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
    elif invalid == "weight":
        args["hidden_weight"] = args["hidden_weight"][:-1]
    else:
        args["eps"] = 1e-6
    assert not can_fuse_dual_rmsnorm_concat(**args)
    with pytest.raises(ValueError):
        op(**args)


class _InputBoundaryReached(Exception):
    """Stop the real MTP forward at the EH GEMM's input boundary."""


@pytest.mark.parametrize("width", [HIDDEN, 32], ids=["fused-envelope", "unfused-fallback"])
@requires_cuda
def test_real_mtp_front_preserves_bound_callable_clamp_and_position_zero(
    monkeypatch,
    certifying,  # noqa: F811 — fixture by name
    width: int,
) -> None:
    if width == HIDDEN:
        certifying(op)
    source = _inputs(3)
    embedding_weight = source["embedding_weight"][:width].contiguous()
    hidden_weight = source["hidden_weight"][:width].contiguous()
    hidden = source["hidden_states"][:, :width].contiguous()
    table = source["embedding"][:, :width].contiguous()
    token_ids = torch.tensor([-1, 0, 2], device="cuda", dtype=torch.int32)
    seen_ids, prepared, fused_calls = [], [], []

    class EmbeddingCallable:
        # This is a bound callable without an nn.Embedding/.weight interface.
        def lookup(self, ids: torch.Tensor) -> torch.Tensor:
            seen_ids.append(ids.clone())
            return torch.nn.functional.embedding(ids, table)

    def stop_at_eh(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        prepared.append(values)
        raise _InputBoundaryReached

    launch = dual_norm._launch_dual_rmsnorm_concat

    def tracked_launch(embedding, hidden_states, ew, hw, eps, use_pdl):
        fused_calls.append(use_pdl)
        return launch(embedding, hidden_states, ew, hw, eps, use_pdl)

    monkeypatch.setattr(mtp, "cublas_mm", stop_at_eh)
    monkeypatch.setattr(dual_norm, "_launch_dual_rmsnorm_concat", tracked_launch)
    weights = dict(
        enorm=embedding_weight,
        hnorm=hidden_weight,
        eh_proj=torch.empty(width, 2 * width, device="meta", dtype=torch.bfloat16),
    )
    for enabled, use_pdl in ((False, False), (True, False), (True, True)):
        layer = SimpleNamespace(w=weights, eps=EPS, input_fusion=enabled, use_pdl=use_pdl)
        with pytest.raises(_InputBoundaryReached):
            mtp.UltraMtpLayer.forward(
                layer,
                input_ids=token_ids,
                position_ids=torch.tensor([0, 0, 7], device="cuda", dtype=torch.int32),
                hidden_states=hidden,
                embed_tokens=EmbeddingCallable().lookup,
                attn_metadata=None,
                spec_metadata=SimpleNamespace(wants_advanced_draft_sampling=True),
            )
    assert fused_calls == ([False, True] if width == HIDDEN else [])
    assert len(seen_ids) == 3
    _assert_native_codes(prepared[1], prepared[2])
    expected_ids = token_ids.clamp_min(0)
    assert all(torch.equal(ids, expected_ids) for ids in seen_ids)
    assert token_ids[0].item() == -1
    if width == HIDDEN:
        expected = op.reference(
            torch.nn.functional.embedding(expected_ids, table),
            hidden,
            embedding_weight,
            hidden_weight,
            EPS,
        )
        _compare(prepared[1], expected)
    _compare(prepared[1], prepared[0])
    if not flashinfer.norm._use_cuda_norm(torch.device("cuda")):
        _assert_native_codes(prepared[1], prepared[0])
    assert torch.count_nonzero(prepared[1][0, :width]).item() > 0


@pytest.mark.cpu_only
def test_mtp_input_fusion_flag_defaults_off_and_is_read_once(monkeypatch) -> None:
    monkeypatch.delenv("TRTLLM_ULTRA_MTP_INPUT_FUSION", raising=False)
    cfg = SimpleNamespace(
        hidden_size=HIDDEN,
        layer_norm_epsilon=EPS,
        head_dim=128,
        num_attention_heads=64,
        num_key_value_heads=2,
        moe_shared_expert_intermediate_size=10240,
        n_routed_experts=512,
        num_experts_per_tok=22,
        routed_scaling_factor=5.0,
        moe_latent_size=2048,
        moe_intermediate_size=5120,
    )
    mapping = SimpleNamespace(moe_ep_size=4, moe_ep_rank=3)
    config = SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        moe_backend_requested="CUTEDSL",
        moe_tactic=None,
        moe_max_num_tokens=None,
        moe_disable_finalize_fusion=False,
    )
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    with torch.device("meta"):
        off = mtp.UltraMtpLayer(config, layer_idx=3)
    assert off.input_fusion is False
    monkeypatch.setenv("TRTLLM_ULTRA_MTP_INPUT_FUSION", "1")
    assert off.input_fusion is False
    monkeypatch.delenv("TRTLLM_ENABLE_PDL")
    with torch.device("meta"):
        on = mtp.UltraMtpLayer(config, layer_idx=3)
    assert on.input_fusion is True
    assert not off.use_pdl and on.use_pdl
