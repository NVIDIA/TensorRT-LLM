# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    H3AttentionRuntime,
    H3SkipSoftmax,
    prims_dense,
    prims_routed,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.fmha_registry import (
    H3FmhaRegistry,
)
from tensorrt_llm.visual_gen.args import (
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def prims_available(monkeypatch):
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    monkeypatch.delenv("TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA", raising=False)
    for name in ("prims_ts", "prims_ts_block_sparse"):
        monkeypatch.setattr(FMHA_LIBS[name], "is_available", staticmethod(lambda layer: True))


def test_h3_rejects_unknown_fmha_provider(monkeypatch):
    monkeypatch.setenv("TLLM_FMHA_LIBS", "unknown")
    with pytest.raises(ValueError, match="Unknown FMHA library"):
        H3FmhaRegistry()


def test_sparse_only_admission_for_fp8_and_vc(monkeypatch):
    monkeypatch.delenv("TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA", raising=False)
    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts_block_sparse")
    probes = []

    def available(layer):
        probes.append(layer.is_mla_enable)
        return True

    monkeypatch.setattr(FMHA_LIBS["prims_ts_block_sparse"], "is_available", staticmethod(available))
    H3FmhaRegistry()
    with pytest.raises(RuntimeError, match="VC attention requires an available dense PrimTS"):
        prims_dense.H3PrimsDenseAttention(
            num_heads=1,
            head_dim=128,
            recipe=VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
            attention_metadata_state={},
        )
    with pytest.raises(RuntimeError, match="per-tensor FP8 recipe requires an available dense"):
        prims_dense.H3PrimsDenseAttention(
            num_heads=1,
            head_dim=128,
            recipe=QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
            attention_metadata_state={},
        )
    assert not probes
    prims_routed.H3PrimsRoutedAttention(
        num_heads=1,
        head_dim=128,
        recipe=QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
        attention_metadata_state={},
    )
    assert probes == [False]

    monkeypatch.setattr(
        FMHA_LIBS["prims_ts_block_sparse"], "is_available", staticmethod(lambda layer: False)
    )
    with pytest.raises(RuntimeError, match="per-tensor FP8 routed recipe requires"):
        prims_routed.H3PrimsRoutedAttention(
            num_heads=1,
            head_dim=128,
            recipe=QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
            attention_metadata_state={},
        )


def test_dense_prims_rejects_skip_softmax_at_load(monkeypatch, prims_available):
    monkeypatch.setenv("TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA", "1")
    for recipe, expected in (
        (QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"), "Per-tensor FP8"),
        (VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"), "VC"),
    ):
        with pytest.raises(ValueError, match=f"{expected} PrimTS attention does not support"):
            prims_dense.H3PrimsDenseAttention(
                num_heads=1,
                head_dim=128,
                recipe=recipe,
                attention_metadata_state={},
                sparse_params=H3SkipSoftmax(4.0, None),
            )


@pytest.mark.parametrize(
    ("value", "flag", "explicit_dense"),
    [
        (None, None, False),
        (None, "1", True),
        ("fallback,prims_ts_block_sparse", "1", False),
        ("fallback,prims_ts,prims_ts_block_sparse", "0", True),
        ("-prims_ts", "1", False),
        ("-fallback", "1", True),
    ],
)
def test_h3_dense_prims_policy(monkeypatch, prims_available, value, flag, explicit_dense):
    if flag is not None:
        monkeypatch.setenv("TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA", flag)
    if value is not None:
        monkeypatch.setenv("TLLM_FMHA_LIBS", value)
    recipe = QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")
    vc_recipe = VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")
    q = torch.empty(1, 16, 1, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(prims_dense, "prims_dense_attention", lambda q, k, v, **kwargs: v)
    if explicit_dense:
        impl = prims_dense.H3PrimsDenseAttention(
            num_heads=1, head_dim=128, recipe=recipe, attention_metadata_state={}
        )
        assert impl._run_dense(q, q, q) is q
    else:
        with pytest.raises(RuntimeError, match="per-tensor FP8"):
            prims_dense.H3PrimsDenseAttention(
                num_heads=1, head_dim=128, recipe=recipe, attention_metadata_state={}
            )
        with pytest.raises(RuntimeError, match="VC attention"):
            prims_dense.H3PrimsDenseAttention(
                num_heads=1, head_dim=128, recipe=vc_recipe, attention_metadata_state={}
            )


def test_routed_sage_passes_quantization_recipe(monkeypatch, prims_available):
    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts_block_sparse")
    recipe = SageQuantAttentionConfig(
        qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16
    )
    impl = prims_routed.H3PrimsRoutedAttention(
        num_heads=1, head_dim=128, recipe=recipe, attention_metadata_state={}
    )
    q = torch.empty(1, 128, 1, 128, dtype=torch.bfloat16)
    routes = prims_routed.PrimsRoutes(
        q_block_size=128,
        kv_block_size=128,
        max_blocks_per_row=1,
        block_indptr=torch.tensor([[[0, 1]]], dtype=torch.int32),
        block_indices=torch.tensor([0], dtype=torch.int32),
    )

    def run(q, k, v, *, quantization, **kwargs):
        assert quantization == prims_routed.PrimsSageQuantization(
            torch.float8_e4m3fn, 1, 16, False, False
        )
        return v

    monkeypatch.setattr(prims_routed, "prims_routed_attention", run)
    assert impl._run_routed(q, q, q, routes, skip_threshold_active=False) is q


def test_optional_sage_plan_fallback(monkeypatch, prims_available):
    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts_block_sparse,fallback")
    recipe = SageQuantAttentionConfig(
        qk_dtype="fp8",
        v_dtype="fp8",
        q_block_size=1,
        k_block_size=16,
        smooth_v=True,
    )
    instance = prims_routed.H3PrimsRoutedAttention(
        num_heads=2, head_dim=64, recipe=recipe, attention_metadata_state={}
    )
    x = torch.empty(1, 32, 2, 64, dtype=torch.bfloat16)
    monkeypatch.setattr(
        prims_routed,
        "prims_routed_attention",
        lambda *a, **kw: pytest.fail("unsupported head dimension reached compiler"),
    )
    with pytest.raises(RuntimeError, match="SageAttention V smoothing needs the PrimTS"):
        instance._run_routed(x, x, x, None, skip_threshold_active=False)

    def broken(*a, **kw):
        raise ValueError("compiler error after profile admission")

    monkeypatch.setattr(prims_routed, "prims_routed_attention", broken)
    y = torch.empty(1, 32, 2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="compiler error after profile admission"):
        instance._run_routed(y, y, y, None, skip_threshold_active=False)


@pytest.mark.parametrize(
    "steps",
    [(None, None), (0, 1, 4, 4, 5, 0, 4, 8, 7, 1)],
    ids=["untracked-refiner", "successive-generations"],
)
def test_vc_denoising_schedule(monkeypatch, prims_available, steps):
    from tensorrt_llm._torch.attention.backends.prims_ts.vc_attention import (
        quantization as provider,
    )

    monkeypatch.setenv("TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA", "1")
    recipe = VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")
    state = {}
    impl = prims_dense.H3PrimsDenseAttention(
        num_heads=1, head_dim=2, recipe=recipe, attention_metadata_state=state
    )
    reference = provider.VCAttentionPreprocessor()
    monkeypatch.setattr(
        provider,
        "vc_quantize",
        lambda k, v, *, perm, demean, enable_pdl=None: (perm.clone(), demean),
    )
    monkeypatch.setattr(
        prims_dense,
        "prims_dense_attention",
        lambda q, k, v, *, vc_permutation, vc_demean, **kwargs: (vc_permutation.clone(), vc_demean),
    )
    rows = torch.arange(97, dtype=torch.bfloat16)
    values = torch.stack((rows, rows * 0.5), dim=-1).view(1, 97, 1, 2)
    for call, idx in enumerate(steps):
        step = None if idx is None else (idx, 20)
        state["denoise_step"] = step
        v = values.roll(11 * call, dims=1)
        expected_perm, expected_demean = reference.prepare(v, v, denoise_step=step)
        perm, demean = impl._run_dense(v, v, v)
        assert torch.equal(perm, expected_perm)
        assert demean == expected_demean


def test_vc_denoising_schedule_prefers_runtime_step_over_legacy_metadata(
    monkeypatch: pytest.MonkeyPatch, prims_available: None
) -> None:
    from tensorrt_llm._torch.attention.backends.prims_ts.vc_attention import (
        quantization as provider,
    )

    monkeypatch.setenv("TLLM_FMHA_ENABLE_PRIMS_TS_EXTRA", "1")
    recipe = VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")
    runtime = H3AttentionRuntime()
    legacy_state: dict = {}
    impl = prims_dense.H3PrimsDenseAttention(
        num_heads=1,
        head_dim=2,
        recipe=recipe,
        attention_metadata_state=legacy_state,
        runtime=runtime,
    )
    monkeypatch.setattr(
        provider, "vc_quantize", lambda k, v, *, perm, demean: (perm.clone(), demean)
    )
    monkeypatch.setattr(
        prims_dense,
        "prims_dense_attention",
        lambda q, k, v, *, vc_permutation, vc_demean, **kwargs: (vc_permutation.clone(), vc_demean),
    )
    rows = torch.arange(97, dtype=torch.bfloat16)
    values = torch.stack((rows, rows * 0.5), dim=-1).view(1, 97, 1, 2)

    runtime.denoise_step = (10, 20)
    _, demean_runtime_only = impl._run_dense(values, values, values)
    assert demean_runtime_only is False

    legacy_state["denoise_step"] = (0, 20)
    _, demean_runtime_wins = impl._run_dense(values, values, values)
    assert demean_runtime_wins is False
