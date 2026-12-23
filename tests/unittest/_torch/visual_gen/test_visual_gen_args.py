# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for VisualGenArgs construction, validation, and serialization."""

import itertools
import pickle
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from tensorrt_llm.visual_gen import DeCoQuantAttentionConfig, PlpQuantAttentionConfig
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    CacheDiTConfig,
    CompilationConfig,
    CudaGraphConfig,
    ParallelConfig,
    QuantAttentionConfig,
    RuntimeLoRAConfig,
    SageQuantAttentionConfig,
    SeaCacheConfig,
    SkipSoftmaxAttentionConfig,
    TeaCacheConfig,
    TorchCompileConfig,
    VAEConfig,
    VCQuantAttentionConfig,
    VideoSparseAttentionConfig,
    VisualGenArgs,
)

pytestmark = pytest.mark.cpu_only


class TestVisualGenArgsStrictValidation:
    """extra='forbid' rejects unknown fields at every nesting level."""

    def test_unknown_top_level_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(model="/tmp/model", unknown_field="bad")

    def test_typo_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(model="/tmp/model", chekpoint_path="/typo")

    def test_nested_parallel_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(
                model="/tmp/model",
                parallel_config={"cfg_size": 1, "nonexistent_param": 42},
            )

    def test_nested_attention_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            AttentionConfig(backend="VANILLA", extra_key="bad")

    def test_nested_vae_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(model="/tmp/model", vae_config={"unknown_field": True})

    def test_nested_teacache_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            TeaCacheConfig(unknown_opt=True)

    def test_nested_torch_compile_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            TorchCompileConfig(enable=True, bad_key=1)

    def test_nested_cuda_graph_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            CudaGraphConfig(enable=False, extra=True)

    def test_nested_warmup_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            CompilationConfig(resolutions=[(480, 832)], bad_field=True)

    def test_nested_runtime_lora_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            RuntimeLoRAConfig(path="/tmp/lora.safetensors", unknown_opt=True)

    def test_legacy_linear_field_rejected(self):
        """The removed 'linear' YAML field must now cause an error."""
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(
                model="/tmp/model",
                linear={"type": "default"},
            )


class TestAttentionConfigQuantValidation:
    """Unsupported quantized-attention recipes are rejected with ValueError."""

    def test_quant_config_rejected_on_unsupported_backend(self):
        with pytest.raises(ValidationError, match="requires backend in"):
            AttentionConfig(
                backend="VANILLA",
                quant_attention_config=QuantAttentionConfig(),
            )

    def test_quant_config_rejected_when_unsupported(self):
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=100):
            with pytest.raises(ValidationError, match="Unsupported quant_attention_config"):
                AttentionConfig(
                    backend="TRTLLM",
                    quant_attention_config=SageQuantAttentionConfig(
                        qk_dtype="int8", q_block_size=1, k_block_size=127
                    ),
                )

    def test_vsa_and_quantization_compose_only_on_trtllm(self):
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=100):
            sage = SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=1)
            attention = AttentionConfig(
                backend="TRTLLM",
                quant_attention_config=sage,
                sparse_attention_config=VideoSparseAttentionConfig(vsa_sparsity=0.9),
            )
            assert attention.quant_attention_config is sage

            with pytest.raises(
                ValidationError,
                match="VSA and quant_attention_config are mutually exclusive",
            ):
                AttentionConfig(
                    backend="CUTEDSL",
                    quant_attention_config=QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
                    sparse_attention_config=VideoSparseAttentionConfig(vsa_sparsity=0.9),
                )

    def test_skip_softmax_and_sage_quantization_can_be_combined(self):
        # int8 Q/K SAGE has a compiled cubin only on SM100; pin the SM so this
        # combination check is host-independent (CI CPU stages have no GPU).
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=100):
            attention = AttentionConfig(
                backend="TRTLLM",
                quant_attention_config=SageQuantAttentionConfig(
                    qk_dtype="int8",
                    q_block_size=1,
                    k_block_size=4,
                ),
                sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=0.3),
            )

        assert attention.sparse_attention_config is not None
        assert attention.sparse_attention_config.algorithm == "skip_softmax"

    @pytest.mark.parametrize(
        ("sm_ver", "recipe"),
        [
            (90, SageQuantAttentionConfig()),
            (100, SageQuantAttentionConfig()),
            (103, SageQuantAttentionConfig()),
            (103, SageQuantAttentionConfig(k_block_size=4)),
            (
                90,
                SageQuantAttentionConfig(qk_dtype="int8", q_block_size=2, k_block_size=16),
            ),
            (
                100,
                SageQuantAttentionConfig(qk_dtype="int8", q_block_size=1, k_block_size=1),
            ),
            (
                100,
                SageQuantAttentionConfig(qk_dtype="int8", q_block_size=1, k_block_size=4),
            ),
            (
                100,
                SageQuantAttentionConfig(qk_dtype="int8", q_block_size=1, k_block_size=16),
            ),
            (
                100,
                SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=1),
            ),
            (
                100,
                SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=4),
            ),
            (
                100,
                SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=16),
            ),
            (
                103,
                SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=1),
            ),
            (
                103,
                SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=4),
            ),
            (
                103,
                SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=16),
            ),
            (100, QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")),
            (100, QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")),
            (103, QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8")),
            (103, QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")),
            (107, QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")),
        ],
    )
    def test_supported_quant_config_trtllm(self, sm_ver, recipe):
        """The SageAttention recipes of each architecture, the bare SageAttention config with the
        fields the GPU resolves, and the per-tensor PrimTS recipes validate on TRTLLM from the
        config and from its dump, the mapping a YAML file gives."""
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=sm_ver):
            attention = AttentionConfig(backend="TRTLLM", quant_attention_config=recipe)
            from_mapping = AttentionConfig(
                backend="TRTLLM", quant_attention_config=recipe.model_dump()
            )

        q_config = attention.quant_attention_config
        assert type(q_config) is type(recipe)
        if isinstance(recipe, SageQuantAttentionConfig):
            # Unset fields take the recipe of the GPU: int8 (2, 16) on SM90, int8 (1, 16) on
            # SM100, fp8 (1, 16) on SM103.
            qk_dtype, (q_block_size, k_block_size) = {
                90: ("int8", (2, 16)),
                100: ("int8", (1, 16)),
                103: ("fp8", (1, 16)),
            }[sm_ver]
            assert q_config.qk_dtype == (recipe.qk_dtype or qk_dtype)
            assert q_config.q_block_size == (recipe.q_block_size or q_block_size)
            assert q_config.k_block_size == (recipe.k_block_size or k_block_size)
        else:
            assert q_config == recipe
        assert from_mapping == attention

    @pytest.mark.parametrize("sm_ver", [100, 103])
    @pytest.mark.parametrize("qk_dtype", ["bf16", "fp8"])
    @pytest.mark.parametrize("repair_budget", [0.0, 0.005])
    def test_supported_quant_config_vc_attention(self, sm_ver, qk_dtype, repair_budget):
        """VC-Attention-QK16 and VC-Attention-QK8 validate on Blackwell, with tile means or repair
        rows, from a VCQuantAttentionConfig and from a mapping that names the algorithm, as a YAML
        file gives it."""
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=sm_ver):
            attention = AttentionConfig(
                backend="TRTLLM",
                quant_attention_config=VCQuantAttentionConfig(
                    qk_dtype=qk_dtype, repair_budget=repair_budget
                ),
            )
            from_mapping = AttentionConfig(
                backend="TRTLLM",
                quant_attention_config=dict(
                    algorithm="vc_attention",
                    qk_dtype=qk_dtype,
                    repair_budget=repair_budget,
                ),
            )
            from_dump = AttentionConfig(**attention.model_dump())

        q_config = attention.quant_attention_config
        assert type(q_config) is VCQuantAttentionConfig
        assert (q_config.qk_dtype, q_config.v_dtype) == (qk_dtype, "fp8")
        assert q_config.repair_budget == repair_budget
        assert from_mapping == attention
        assert from_dump == attention

    @pytest.mark.parametrize(
        ("backend", "sm_ver", "quant", "sparse", "match"),
        [
            (
                "TRTLLM",
                103,
                dict(algorithm="sage_attention", qk_dtype="int8"),
                None,
                "Unsupported quant_attention_config",
            ),
            (
                "TRTLLM",
                90,
                dict(algorithm="sage_attention", qk_dtype="int8", q_block_size=1),
                None,
                "Unsupported quant",
            ),
            (
                "TRTLLM",
                120,
                dict(algorithm="sage_attention", qk_dtype="fp8"),
                None,
                "Unsupported quant_attention_config",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="sage_attention", qk_dtype="bf16"),
                None,
                "Input should be 'int8' or 'fp8'",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="sage_attention", qk_dtype="int8", v_dtype="mxfp8"),
                None,
                "Input should be 'fp8'",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="sage_attention", qk_dtype="int8", q_block_size=0),
                None,
                "greater than or equal",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="sage_attention", qk_dtype="int8", repair_budget=0.005),
                None,
                r"sage_attention\.repair_budget\s+Extra inputs are not permitted",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="sage_attention", qk_dtype="fp8"),
                None,
                "SageAttention .* is a TRTLLM backend",
            ),
            (
                "TRTLLM",
                100,
                dict(
                    algorithm="vc_attention",
                    qk_dtype="fp8",
                    q_block_size=128,
                    k_block_size=128,
                ),
                None,
                r"vc_attention\.q_block_size\s+Extra inputs are not permitted",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16", repair_budget=-0.1),
                None,
                "repair_budget",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16", repair_budget=1.0),
                None,
                "repair_budget",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="int8"),
                None,
                "Input should be 'bf16' or 'fp8'",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16", v_dtype="nvfp4"),
                None,
                "Input should be 'fp8'",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16", smooth_k=True),
                None,
                r"vc_attention\.smooth_k\s+Extra inputs are not permitted",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16", smooth_v=True),
                None,
                r"vc_attention\.smooth_v\s+Extra inputs are not permitted",
            ),
            (
                "TRTLLM",
                90,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                None,
                "Supported VC-Attention recipes",
            ),
            (
                "TRTLLM",
                120,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                None,
                "Supported VC-Attention recipes",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                VideoSparseAttentionConfig(vsa_sparsity=0.9),
                "does not compose with sparse_attention",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                SkipSoftmaxAttentionConfig(threshold_scale_factor=0.3),
                "does not compose with sparse_attention",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                None,
                "VC-Attention .* is a TRTLLM backend option",
            ),
            (
                "CUDNN",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                None,
                "VC-Attention .* is a TRTLLM backend option",
            ),
            (
                "FLASHINFER",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                None,
                "VC-Attention .* is a TRTLLM backend option",
            ),
            (
                "VANILLA",
                100,
                dict(algorithm="vc_attention", qk_dtype="bf16"),
                None,
                "VC-Attention .* is a TRTLLM backend option",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="deco_attention", qk_dtype="nvfp4"),
                None,
                "DeCo-Attention .* is a CUTEDSL backend option",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="deco_attention", qk_dtype="fp8"),
                None,
                "Input should be 'nvfp4' or 'mxfp8'",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="deco_attention", qk_dtype="nvfp4", v_dtype="mxfp8"),
                None,
                "Input should be 'fp8' or 'nvfp4'",
            ),
            (
                "CUTEDSL",
                100,
                dict(
                    algorithm="deco_attention",
                    qk_dtype="nvfp4",
                    v_scale_granularity="per_channel",
                ),
                None,
                r"deco_attention\.v_scale_granularity\s+Extra inputs are not permitted",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="deco_attention", qk_dtype="nvfp4", smooth_v=True),
                None,
                r"deco_attention\.smooth_v\s+Extra inputs are not permitted",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="deco_attention", qk_dtype="nvfp4"),
                VideoSparseAttentionConfig(vsa_sparsity=0.9),
                "DeCo-Attention does not compose with sparse_attention",
            ),
            (
                "CUTEDSL",
                107,
                dict(algorithm="deco_attention", q_channels=96, k_channels=48),
                None,
                "at most 128 compensation channels",
            ),
            (
                "CUTEDSL",
                107,
                dict(algorithm="deco_attention", q_channels=80),
                None,
                "at most 128 compensation channels",
            ),
            (
                "CUTEDSL",
                100,
                dict(
                    algorithm="deco_attention",
                    qk_dtype="mxfp8",
                    q_channels=48,
                    k_channels=32,
                ),
                None,
                "at most 64 compensation channels",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="deco_attention", qk_dtype="mxfp8", q_channels=48),
                None,
                "at most 64 compensation channels",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="deco_attention", qk_dtype="mxfp8", v_dtype="nvfp4"),
                None,
                "does not support qk_dtype='mxfp8' with v_dtype='nvfp4'",
            ),
            (
                "TRTLLM",
                100,
                dict(algorithm="plp_attention", qk_dtype="nvfp4"),
                None,
                "PLP attention .* is a CUTEDSL backend option",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="plp_attention"),
                None,
                r"plp_attention\.qk_dtype\s+Field required",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="plp_attention", qk_dtype="mxfp8"),
                None,
                "Input should be 'nvfp4', 'fp6' or 'fp8'",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="plp_attention", qk_dtype="fp8", v_dtype="nvfp4"),
                None,
                "Input should be 'fp8'",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="plp_attention", qk_dtype="fp8", long=True),
                None,
                r"plp_attention\.long\s+Extra inputs are not permitted",
            ),
            (
                "CUTEDSL",
                100,
                dict(algorithm="plp_attention", qk_dtype="nvfp4"),
                SkipSoftmaxAttentionConfig(threshold_scale_factor=0.3),
                "PLP attention does not compose with sparse_attention",
            ),
        ],
        ids=[
            "sage_int8_on_sm103",
            "sage_hopper_block_sizes",
            "sage_sm120",
            "sage_bf16_qk",
            "sage_mxfp8_v",
            "sage_zero_block_size",
            "sage_vc_field",
            "sage_other_backend",
            "vc_block_sizes",
            "vc_budget_below_zero",
            "vc_budget_at_one",
            "vc_int8_qk",
            "vc_nvfp4_v",
            "vc_smooth_k",
            "vc_smooth_v",
            "vc_sm90",
            "vc_sm120",
            "vc_vsa",
            "vc_skip_softmax",
            "vc_cutedsl",
            "vc_cudnn",
            "vc_flashinfer",
            "vc_vanilla",
            "deco_other_backend",
            "deco_other_qk_dtype",
            "deco_other_v_dtype",
            "deco_v_scale",
            "deco_sage_smoothing",
            "deco_sparse_attention",
            "deco_too_many_channels",
            "deco_wide_term_with_unset_partner",
            "deco_mxfp8_too_many_channels",
            "deco_mxfp8_wide_term_with_unset_partner",
            "deco_mxfp8_with_nvfp4_v",
            "plp_other_backend",
            "plp_without_qk_dtype",
            "plp_other_qk_dtype",
            "plp_other_v_dtype",
            "plp_other_field",
            "plp_sparse_attention",
        ],
    )
    def test_algorithm_config_rejections(self, backend, sm_ver, quant, sparse, match):
        """Each algorithm config takes the recipes of its table, the fields of its own and the
        backend of its kernels: SageAttention int8 or fp8 Q/K with block sizes of at least 1 on
        TRTLLM; VC-Attention bf16 or fp8 Q/K with fp8 V and the repair budget on TRTLLM and
        Blackwell, never with a sparse algorithm; DeCo-Attention nvfp4 Q/K with fp8 or nvfp4 V
        on CUTEDSL, never with a sparse algorithm; PLP attention a named nvfp4 or fp8 Q/K
        format with fp8 V on CUTEDSL, never with a sparse algorithm."""
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=sm_ver):
            with pytest.raises(ValidationError, match=match):
                AttentionConfig(
                    backend=backend,
                    quant_attention_config=quant,
                    sparse_attention_config=sparse,
                )

    @pytest.mark.parametrize(
        "recipe",
        [
            pytest.param({}, id="defaults"),
            pytest.param(
                dict(
                    v_dtype="nvfp4",
                    q_channels=48,
                    k_channels=16,
                    q_sample_rate=1 / 64,
                    k_sample_rate=1.0,
                    min_sample_rows=64,
                    ignore=["*.attn"],
                ),
                id="all_explicit",
            ),
            pytest.param(
                dict(
                    qk_dtype="mxfp8",
                    q_channels=16,
                    k_channels=16,
                ),
                id="mxfp8_explicit",
            ),
            pytest.param(
                dict(
                    qk_dtype="mxfp8",
                    q_channels=32,
                    k_channels=32,
                ),
                id="mxfp8_wide",
            ),
            pytest.param(
                dict(
                    qk_dtype="mxfp8",
                    q_channels=16,
                    k_channels=16,
                    basis="separate",
                    qk_smoothing=True,
                ),
                id="mxfp8_separate_smoothing",
            ),
            pytest.param(
                dict(
                    qk_dtype="nvfp4",
                    q_channels=0,
                    k_channels=0,
                    qk_smoothing=True,
                ),
                id="nvfp4_uncompensated_smoothing",
            ),
        ],
    )
    def test_supported_quant_config_deco_attention(self, recipe: dict) -> None:
        """Explicit DeCo options and exclusions round-trip through the YAML mapping."""
        attention = AttentionConfig(
            backend="CUTEDSL", quant_attention_config=DeCoQuantAttentionConfig(**recipe)
        )
        from_mapping = AttentionConfig(
            backend="CUTEDSL",
            quant_attention_config=dict(algorithm="deco_attention", **recipe),
        )

        q_config = attention.quant_attention_config
        assert type(q_config) is DeCoQuantAttentionConfig
        assert (q_config.qk_dtype, q_config.v_dtype) == (
            recipe.get("qk_dtype", "nvfp4"),
            recipe.get("v_dtype", "fp8"),
        )
        assert from_mapping == attention
        assert AttentionConfig(**attention.model_dump()) == attention
        assert AttentionConfig(**attention.model_dump(exclude_defaults=True)) == attention
        assert AttentionConfig(**attention.model_dump(exclude_unset=True)) == attention
        args = VisualGenArgs(attention_config=attention)
        assert (
            VisualGenArgs.model_validate_json(args.model_dump_json()).attention_config == attention
        )

    @pytest.mark.parametrize(
        "recipe",
        [
            pytest.param(dict(qk_dtype="nvfp4"), id="nvfp4"),
            pytest.param(dict(qk_dtype="fp6"), id="fp6"),
            pytest.param(dict(qk_dtype="fp8", v_dtype="fp8", ignore=["*.self_attn"]), id="fp8"),
        ],
    )
    def test_supported_quant_config_plp_attention(self, recipe: dict) -> None:
        """PLP attention takes its Q/K format, which has no default, and the exclusions; both
        round-trip through the YAML mapping."""
        attention = AttentionConfig(
            backend="CUTEDSL", quant_attention_config=PlpQuantAttentionConfig(**recipe)
        )
        from_mapping = AttentionConfig(
            backend="CUTEDSL", quant_attention_config=dict(algorithm="plp_attention", **recipe)
        )

        q_config = attention.quant_attention_config
        assert type(q_config) is PlpQuantAttentionConfig
        assert (q_config.qk_dtype, q_config.v_dtype) == (recipe["qk_dtype"], "fp8")
        assert from_mapping == attention
        assert AttentionConfig(**attention.model_dump()) == attention
        assert AttentionConfig(**attention.model_dump(exclude_defaults=True)) == attention
        assert AttentionConfig(**attention.model_dump(exclude_unset=True)) == attention
        args = VisualGenArgs(attention_config=attention)
        assert (
            VisualGenArgs.model_validate_json(args.model_dump_json()).attention_config == attention
        )
        with pytest.raises(ValidationError, match=r"qk_dtype\s+Field required"):
            PlpQuantAttentionConfig()

    @pytest.mark.parametrize("smoothing", ["smooth_k", "smooth_v"])
    @pytest.mark.parametrize("backend", ["TRTLLM", "CUTEDSL", "CUDNN", "FLASHINFER", "VANILLA"])
    def test_smoothing_rejected_without_sage_recipe(self, backend, smoothing):
        """The smoothing fields belong to SageQuantAttentionConfig; a recipe given by its dtypes
        takes neither."""
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=100):
            with pytest.raises(ValidationError, match=rf"default\.{smoothing}\s+Extra inputs"):
                AttentionConfig(
                    backend=backend,
                    quant_attention_config=dict(
                        qk_dtype="bf16", v_dtype="fp8", **{smoothing: True}
                    ),
                )

    @pytest.mark.parametrize(
        ("sm_ver", "qk_dtype", "q_block_size", "accepted"),
        [(90, "int8", 2, False), (100, "int8", 1, True), (103, "fp8", 1, True)],
    )
    def test_smooth_v_requires_primts_architecture(self, sm_ver, qk_dtype, q_block_size, accepted):
        def build():
            return AttentionConfig(
                backend="TRTLLM",
                quant_attention_config=SageQuantAttentionConfig(
                    qk_dtype=qk_dtype,
                    q_block_size=q_block_size,
                    k_block_size=16,
                    smooth_v=True,
                ),
            )

        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=sm_ver):
            if accepted:
                assert build().quant_attention_config.smooth_v
            else:
                with pytest.raises(ValidationError, match="smooth_v needs the PrimTS kernels"):
                    build()

    def test_supported_quant_config_cute(self):
        """A mapping without an algorithm is a QuantAttentionConfig, also with the dtypes of
        DeCo-Attention or VC-Attention, and it survives a dump; an algorithm without a config
        class, a non-string algorithm and the fields of an algorithm without its name are
        rejected."""
        attention = AttentionConfig(
            backend="CUTEDSL",
            quant_attention_config=QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
        )

        assert attention.quant_attention_config is not None
        plain = AttentionConfig(
            backend="CUTEDSL",
            quant_attention_config=dict(qk_dtype="nvfp4", v_dtype="fp8"),
        )
        assert type(plain.quant_attention_config) is QuantAttentionConfig
        assert plain.quant_attention_config.algorithm == "default"
        assert AttentionConfig(**plain.model_dump()) == plain
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=100):
            plain = AttentionConfig(
                backend="TRTLLM",
                quant_attention_config=dict(qk_dtype="bf16", v_dtype="fp8"),
            )
        assert type(plain.quant_attention_config) is QuantAttentionConfig

        sage, deco, vc = (
            SageQuantAttentionConfig(),
            DeCoQuantAttentionConfig(),
            VCQuantAttentionConfig(),
        )
        assert (sage.qk_dtype, sage.v_dtype) == (None, "fp8")
        assert (sage.q_block_size, sage.k_block_size) == (None, None)
        assert (sage.smooth_k, sage.smooth_v) == (False, False)
        assert (deco.qk_dtype, deco.v_dtype) == ("nvfp4", "fp8")
        assert (deco.q_channels, deco.k_channels, deco.min_sample_rows) == (
            None,
            None,
            1024,
        )
        assert (deco.q_sample_rate, deco.k_sample_rate) == (1 / 64, 1 / 64)
        assert (vc.qk_dtype, vc.v_dtype, vc.repair_budget) == ("bf16", "fp8", 0.0)

        for quant, match in (
            (dict(algorithm="deco"), "Unknown quant_attention_config algorithm"),
            (dict(algorithm=1), "Unknown quant_attention_config algorithm"),
            (
                dict(qk_dtype="int8", q_block_size=1, k_block_size=16),
                r"default\.q_block_size\s+Extra inputs are not permitted",
            ),
            (
                dict(qk_dtype="bf16", repair_budget=0.005),
                r"default\.repair_budget\s+Extra inputs",
            ),
            (
                dict(qk_dtype="nvfp4", q_channels=32),
                r"default\.q_channels\s+Extra inputs",
            ),
        ):
            with pytest.raises(ValidationError, match=match):
                AttentionConfig(backend="CUTEDSL", quant_attention_config=quant)

    @pytest.mark.parametrize("v_scale_granularity", ["per_tensor", "per_channel"])
    def test_supported_quant_config_cute_mxfp8(self, v_scale_granularity):
        attention = AttentionConfig(
            backend="CUTEDSL",
            quant_attention_config=QuantAttentionConfig(
                qk_dtype="mxfp8",
                v_dtype="fp8",
                v_scale_granularity=v_scale_granularity,
            ),
        )

        assert isinstance(attention.quant_attention_config, QuantAttentionConfig)
        assert attention.quant_attention_config.v_scale_granularity == v_scale_granularity

    @pytest.mark.parametrize("v_scale_granularity", ["per_tensor", "per_channel"])
    def test_supported_quant_config_cute_nvfp4(self, v_scale_granularity):
        attention = AttentionConfig(
            backend="CUTEDSL",
            quant_attention_config=QuantAttentionConfig(
                qk_dtype="nvfp4",
                v_dtype="fp8",
                v_scale_granularity=v_scale_granularity,
            ),
        )

        assert isinstance(attention.quant_attention_config, QuantAttentionConfig)
        assert attention.quant_attention_config.v_scale_granularity == v_scale_granularity

    @pytest.mark.parametrize(
        ("qk_dtype", "v_dtype"),
        [("mxfp8", "fp8"), ("nvfp4", "fp8"), ("nvfp4", "nvfp4")],
    )
    def test_supported_quant_config_flashinfer(self, qk_dtype: str, v_dtype: str) -> None:
        attention = AttentionConfig(
            backend="FLASHINFER",
            quant_attention_config=QuantAttentionConfig(
                qk_dtype=qk_dtype,
                v_dtype=v_dtype,
            ),
        )

        assert attention.quant_attention_config is not None

    @pytest.mark.parametrize("qk_dtype", ("mxfp8", "nvfp4"))
    def test_blockscaled_per_channel_v_scale_rejected_on_flashinfer(self, qk_dtype: str) -> None:
        with pytest.raises(ValidationError, match="Unsupported quant_attention_config"):
            AttentionConfig(
                backend="FLASHINFER",
                quant_attention_config=QuantAttentionConfig(
                    qk_dtype=qk_dtype, v_dtype="fp8", v_scale_granularity="per_channel"
                ),
            )

    def test_mxfp8_with_nvfp4_v_rejected_on_flashinfer(self) -> None:
        with pytest.raises(ValidationError, match="Unsupported quant_attention_config"):
            AttentionConfig(
                backend="FLASHINFER",
                quant_attention_config=QuantAttentionConfig(
                    qk_dtype="mxfp8",
                    v_dtype="nvfp4",
                ),
            )

    def test_fp8_qk_dtype_rejected_on_flashinfer(self) -> None:
        with pytest.raises(ValidationError, match="Unsupported quant_attention_config"):
            AttentionConfig(
                backend="FLASHINFER",
                quant_attention_config=QuantAttentionConfig(
                    qk_dtype="fp8",
                    v_dtype="fp8",
                ),
            )

    def test_blockscaled_qk_dtype_rejected_on_trtllm(self):
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=100):
            with pytest.raises(ValidationError, match="Unsupported quant_attention_config"):
                AttentionConfig(
                    backend="TRTLLM",
                    quant_attention_config=QuantAttentionConfig(qk_dtype="nvfp4"),
                )

    @pytest.mark.parametrize(
        "recipe",
        [
            QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
            SageQuantAttentionConfig(qk_dtype="fp8", q_block_size=1, k_block_size=4),
            SageQuantAttentionConfig(qk_dtype="int8", q_block_size=1, k_block_size=4),
        ],
    )
    def test_unsupported_quant_config_trtllm_sm107(self, recipe):
        """On SM107 TRTLLM accepts only the per-tensor FP8 recipe."""
        with patch("tensorrt_llm.visual_gen.args.get_sm_version", return_value=107):
            with pytest.raises(ValidationError, match="Unsupported quant_attention_config"):
                AttentionConfig(backend="TRTLLM", quant_attention_config=recipe)

    def test_supported_quant_config_cudnn_fp8(self):
        attention = AttentionConfig(
            backend="CUDNN",
            quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
        )

        assert attention.quant_attention_config is not None

    def test_supported_quant_config_cudnn_mxfp8(self):
        attention = AttentionConfig(
            backend="CUDNN",
            quant_attention_config=QuantAttentionConfig(qk_dtype="mxfp8", v_dtype="mxfp8"),
        )

        assert attention.quant_attention_config is not None
        assert attention.quant_attention_config.v_dtype == "mxfp8"

    def test_sage_qk_block_size_rejected_on_cute(self):
        with pytest.raises(ValidationError, match=r"default\.q_block_size\s+Extra inputs"):
            AttentionConfig(
                backend="CUTEDSL",
                quant_attention_config=dict(qk_dtype="mxfp8", q_block_size=1),
            )


class TestPipelineRegistryUnique:
    """Guard against duplicate HF IDs across PIPELINE_REGISTRY entries.

    A single HF model id must dispatch to exactly one entry so
    ``VisualGen.supported_models()`` doesn't list duplicates and
    ``VisualGen.pipeline_config(id)`` returns a deterministic
    defaults dict. When a checkpoint has multiple runtime variants
    (e.g. LTX2 one-stage vs two-stage), only the user-facing entry
    should carry the hf_id — variants swap in at load time via
    ``BasePipeline.resolve_variant()``.
    """

    def test_no_duplicate_hf_ids(self):
        from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY

        seen: dict[str, str] = {}
        for entry_name, entry in PIPELINE_REGISTRY.items():
            for hf_id in entry.hf_ids:
                assert hf_id not in seen, (
                    f"HF id {hf_id!r} registered on both {seen[hf_id]!r} and "
                    f"{entry_name!r}; only the user-facing entry should carry it."
                )
                seen[hf_id] = entry_name

    def test_supported_models_no_duplicates(self):
        from tensorrt_llm.visual_gen import VisualGen

        ids = VisualGen.supported_models()
        assert len(ids) == len(set(ids)), f"VisualGen.supported_models() returned duplicates: {ids}"


class TestVisualGenArgsCacheBackend:
    def test_cache_dit_nested_config(self):
        args = VisualGenArgs(
            model="/tmp/model",
            cache_config=CacheDiTConfig(Fn_compute_blocks=2, max_warmup_steps=4),
        )
        assert isinstance(args.cache_config, CacheDiTConfig)
        assert args.cache_dit.Fn_compute_blocks == 2
        assert args.cache_dit.max_warmup_steps == 4

    def test_cache_union_discriminated_teacache(self):
        args = VisualGenArgs(
            model="/tmp/model",
            cache_config=TeaCacheConfig(teacache_thresh=0.11),
        )
        assert args.cache_backend == "teacache"
        assert isinstance(args.cache_config, TeaCacheConfig)
        assert args.teacache.teacache_thresh == 0.11

    def test_cache_union_discriminated_seacache(self):
        args = VisualGenArgs(
            model="/tmp/model",
            cache_config={"cache_backend": "seacache", "threshold": 0.15},
        )
        assert args.cache_backend == "seacache"
        assert isinstance(args.cache_config, SeaCacheConfig)
        assert args.seacache.threshold == 0.15
        assert args.seacache.max_continuous_cached_steps == 2
        assert args.teacache is None and args.cache_dit is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"threshold": 0.0},
            {"threshold": -0.1},
            {"max_continuous_cached_steps": -2},
            {"max_warmup_steps": -1},
            {"thresh": 0.2},
            # The cap is named like Cache-DiT's; the earlier name is not an alias.
            {"max_consecutive_cached_steps": 2},
        ],
    )
    def test_seacache_rejects_invalid_values(self, kwargs):
        with pytest.raises(ValidationError):
            SeaCacheConfig(**kwargs)

    @pytest.mark.parametrize("cap", [-1, 0, 5])
    def test_seacache_accepts_unlimited_disabled_and_positive_caps(self, cap):
        assert SeaCacheConfig(max_continuous_cached_steps=cap).max_continuous_cached_steps == cap

    def test_seacache_config_round_trips(self):
        args = VisualGenArgs(
            model="/tmp/model",
            cache_config={
                "cache_backend": "seacache",
                "max_warmup_steps": 3,
                "max_continuous_cached_steps": -1,
            },
        )
        dumped = args.model_dump()["cache_config"]
        assert dumped == {
            "cache_backend": "seacache",
            "threshold": 0.25,
            "max_warmup_steps": 3,
            "max_continuous_cached_steps": -1,
        }
        restored = VisualGenArgs(model="/tmp/model", cache_config=dumped)
        assert restored.cache_config == args.cache_config

    def test_cache_default_is_none(self):
        args = VisualGenArgs(model="/tmp/model")
        assert args.cache_config is None
        assert args.cache_backend is None


class TestVisualGenArgsFromDict:
    """VisualGenArgs construction from dicts enforces strict validation."""

    def test_vae_config_defaults_to_checkpoint_driven_quantization(self):
        args = VisualGenArgs(model="/tmp/model")

        assert isinstance(args.vae_config, VAEConfig)
        assert args.vae_config.quant_conv_config is None

    def test_valid_dict(self):
        args = VisualGenArgs(
            **{
                "model": "/tmp/model",
                "parallel_config": {"cfg_size": 2, "ulysses_size": 1},
            }
        )
        assert args.model == "/tmp/model"
        assert args.parallel_config.cfg_size == 2

    def test_unknown_field_raises(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(
                **{
                    "model": "/tmp/model",
                    "bad_key": 123,
                }
            )

    def test_nested_dict_auto_coerced(self):
        args = VisualGenArgs(
            **{
                "model": "/tmp/model",
                "attention_config": {"backend": "TRTLLM"},
                "vae_config": {"quant_conv_config": {"quant_algo": "NVFP4", "dynamic": True}},
                "cache_config": {"cache_backend": "teacache", "teacache_thresh": 0.3},
            }
        )
        assert isinstance(args.attention_config, AttentionConfig)
        assert args.attention_config.backend == "TRTLLM"
        assert isinstance(args.vae_config, VAEConfig)
        assert isinstance(args.vae_config.quant_conv_config, dict)
        assert args.vae_config.quant_conv_config["dynamic"] is True
        assert isinstance(args.cache_config, TeaCacheConfig)
        assert args.teacache.teacache_thresh == 0.3

    def test_runtime_lora_nested_dict_auto_coerced(self):
        args = VisualGenArgs(
            **{
                "model": "/tmp/model",
                "runtime_lora_config": {
                    "path": "/tmp/lora.safetensors",
                    "scale": 0.75,
                    "target_components": ["transformer"],
                },
            }
        )
        assert isinstance(args.runtime_lora_config, RuntimeLoRAConfig)
        assert args.runtime_lora_config.path == "/tmp/lora.safetensors"
        assert args.runtime_lora_config.scale == 0.75
        assert args.runtime_lora_config.target_components == ["transformer"]

    def test_quant_config_dict_passthrough(self):
        """ModelOpt-format dicts are accepted as-is — they parse in PipelineLoader."""
        from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig

        raw = {"quant_algo": "FP8", "dynamic": True}
        args = VisualGenArgs(model="/tmp/model", quant_config=raw)
        # The dict stays a dict on the public schema (no eager coercion to
        # QuantConfig), so the derived dynamic flags don't leak onto VisualGenArgs.
        assert isinstance(args.quant_config, dict)
        assert args.quant_config["quant_algo"] == "FP8"
        # The same dict is the source of truth for the derived flags; verify
        # the pipeline-config parser will run on it.
        qc, _, dwq, _ = DiffusionPipelineConfig.load_diffusion_quant_config(args.quant_config)
        assert qc.quant_algo is not None
        assert dwq is True

    def test_quant_config_dict_does_not_leak_dynamic_flags(self):
        """Dynamic quant flags are not part of the VisualGenArgs schema."""
        args = VisualGenArgs(
            model="/tmp/model",
            quant_config={"quant_algo": "FP8", "dynamic": True},
            runtime_lora_config=RuntimeLoRAConfig(path="/tmp/lora.safetensors"),
        )
        # Negative: removed fields raise ValidationError when set directly.
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(model="/tmp/model", dynamic_weight_quant=True)
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs(model="/tmp/model", force_dynamic_quantization=True)
        # The names do not appear in model_fields or model_dump output.
        fields = set(args.model_fields)
        assert "dynamic_weight_quant" not in fields
        assert "force_dynamic_quantization" not in fields
        dumped = set(args.model_dump())
        assert "dynamic_weight_quant" not in dumped
        assert "force_dynamic_quantization" not in dumped

    def test_runtime_lora_rejects_quantized_visual_gen_config(self, tmp_path):
        from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig

        model_dir = tmp_path / "model"
        transformer_dir = model_dir / "transformer"
        transformer_dir.mkdir(parents=True)
        (model_dir / "model_index.json").write_text(
            '{"transformer": ["diffusers", "WanTransformer3DModel"]}'
        )
        (transformer_dir / "config.json").write_text("{}")

        args = VisualGenArgs(
            model=str(model_dir),
            quant_config={"quant_algo": "FP8", "dynamic": True},
            runtime_lora_config=RuntimeLoRAConfig(path="/tmp/lora.safetensors"),
        )

        with pytest.raises(ValueError, match="runtime_lora_config.*weight quantization"):
            DiffusionPipelineConfig.from_pretrained(model_dir, args=args)


class TestVisualGenArgsFromYaml:
    """from_yaml round-trips through a YAML file."""

    def test_from_yaml_basic(self, tmp_path):
        yaml_path = tmp_path / "config.yml"
        yaml_path.write_text(
            'model: /tmp/model\nparallel_config:\n  cfg_size: 2\n  ulysses_size: 2\n  ulysses_head_plan: "2, 3, 2"\n'
        )
        args = VisualGenArgs.from_yaml(yaml_path)
        assert args.model == "/tmp/model"
        assert args.parallel_config.cfg_size == 2
        assert args.parallel_config.ulysses_head_plan == "2,3,2"

    def test_from_yaml_with_overrides(self, tmp_path):
        yaml_path = tmp_path / "config.yml"
        yaml_path.write_text("model: /tmp/model\nrevision: original\n")
        args = VisualGenArgs.from_yaml(yaml_path, revision="override")
        assert args.revision == "override"

    def test_from_yaml_runtime_lora_config(self, tmp_path):
        yaml_path = tmp_path / "config.yml"
        yaml_path.write_text(
            "model: /tmp/model\nruntime_lora_config:\n  path: /tmp/lora.safetensors\n  scale: 0.5\n"
        )
        args = VisualGenArgs.from_yaml(yaml_path)
        assert isinstance(args.runtime_lora_config, RuntimeLoRAConfig)
        assert args.runtime_lora_config.scale == 0.5

    def test_from_yaml_unknown_field_raises(self, tmp_path):
        yaml_path = tmp_path / "bad.yml"
        yaml_path.write_text("model: /tmp/model\nlinear:\n  type: default\n")
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            VisualGenArgs.from_yaml(yaml_path)


class TestParallelConfigValidation:
    """ParallelConfig no longer checks WORLD_SIZE at construction time."""

    def test_large_parallel_no_env_check(self):
        pc = ParallelConfig(cfg_size=2, ulysses_size=4)
        assert pc.total_parallel_size == 8
        assert pc.n_workers == 8

    def test_validate_world_size_passes(self):
        pc = ParallelConfig(cfg_size=2, ulysses_size=2)
        pc.validate_world_size(4)

    def test_validate_world_size_fails(self):
        pc = ParallelConfig(cfg_size=2, ulysses_size=4)
        with pytest.raises(ValueError, match="exceeds world_size"):
            pc.validate_world_size(4)

    def test_attn2d_config_basic(self):
        pc = ParallelConfig(attn2d_size=(2, 2))
        assert pc.seq_parallel_size == 4
        assert pc.total_parallel_size == 4
        assert pc.n_workers == 4

    def test_attn2d_with_cfg(self):
        pc = ParallelConfig(cfg_size=2, attn2d_size=(2, 2))
        assert pc.seq_parallel_size == 4
        assert pc.total_parallel_size == 8
        assert pc.n_workers == 8

    def test_attn2d_validate_world_size_passes(self):
        pc = ParallelConfig(cfg_size=2, attn2d_size=(2, 2))
        pc.validate_world_size(8)

    def test_attn2d_validate_world_size_fails(self):
        pc = ParallelConfig(cfg_size=2, attn2d_size=(2, 2))
        with pytest.raises(ValueError, match="exceeds world_size"):
            pc.validate_world_size(4)

    def test_attn2d_asymmetric_mesh(self):
        pc = ParallelConfig(attn2d_size=(1, 4))
        assert pc.seq_parallel_size == 4

    def test_seq_parallel_size_ulysses(self):
        pc = ParallelConfig(ulysses_size=4)
        assert pc.seq_parallel_size == 4
        assert pc.ulysses_head_plan is None

    @pytest.mark.parametrize(
        ("plan", "groups"),
        [
            ("auto", (1, 5, 1)),
            ("whole", (7,)),
            ("per_head", (1,) * 7),
            ("1,rest", (1, 6)),
            ("2, 3, 2", (2, 3, 2)),
        ],
    )
    def test_ulysses_head_plan(self, plan: str, groups: tuple[int, ...]) -> None:
        from tensorrt_llm._torch.visual_gen.parallel.ulysses_head_plan import plan_head_groups

        normalized = ParallelConfig(ulysses_size=2, ulysses_head_plan=plan).ulysses_head_plan
        assert normalized is not None
        assert plan_head_groups(7, 37800, 1, 148, normalized, query_tile_rows=256) == groups

    @pytest.mark.parametrize(
        ("local_heads", "groups"),
        [(28, (4, 20, 4)), (5, (5,)), (3, (3,))],
    )
    def test_ulysses_auto_head_plan_min_group_width(
        self, local_heads: int, groups: tuple[int, ...]
    ) -> None:
        from tensorrt_llm._torch.visual_gen.parallel.ulysses_head_plan import plan_head_groups

        assert (
            plan_head_groups(local_heads, 37800, 1, 148, query_tile_rows=256, min_group_heads=4)
            == groups
        )

    @pytest.mark.parametrize("plan", ["per_head", "1,rest"])
    def test_ulysses_explicit_split_rejects_narrow_group(self, plan: str) -> None:
        from tensorrt_llm._torch.visual_gen.parallel.ulysses_head_plan import plan_head_groups

        with pytest.raises(ValueError, match="Head group widths must be at least 4"):
            plan_head_groups(28, 37800, 1, 148, plan, query_tile_rows=256, min_group_heads=4)

    def test_ulysses_whole_head_plan_allows_narrow_local_count(self) -> None:
        from tensorrt_llm._torch.visual_gen.parallel.ulysses_head_plan import plan_head_groups

        assert plan_head_groups(
            3, 37800, 1, 148, "whole", query_tile_rows=256, min_group_heads=4
        ) == (3,)

    def test_ulysses_head_plan_requires_ulysses(self) -> None:
        with pytest.raises(ValidationError, match="ulysses_head_plan requires ulysses_size > 1"):
            ParallelConfig(ulysses_head_plan="auto")

    def test_ulysses_head_plan_rejects_standalone_rest(self) -> None:
        with pytest.raises(ValidationError, match="ulysses_head_plan"):
            ParallelConfig(ulysses_size=2, ulysses_head_plan="rest")

    def test_ulysses_head_plan_rejects_native_string(self) -> None:
        with pytest.raises(ValidationError, match="ulysses_head_plan"):
            ParallelConfig(ulysses_size=2, ulysses_head_plan="native")

    @pytest.mark.parametrize("plan", ["auto", "whole", "per_head", "1,rest"])
    def test_async_ulysses_rejects_head_plan(self, plan: str) -> None:
        with pytest.raises(
            ValidationError, match="async_ulysses=True requires ulysses_head_plan=None"
        ):
            ParallelConfig(ulysses_size=2, async_ulysses=True, ulysses_head_plan=plan)

    def test_async_ulysses_plan_error_precedes_size_error(self) -> None:
        with pytest.raises(
            ValidationError, match="async_ulysses=True requires ulysses_head_plan=None"
        ):
            ParallelConfig(async_ulysses=True, ulysses_head_plan="auto")

    def test_async_ulysses_accepts_default_head_plan(self) -> None:
        assert ParallelConfig(ulysses_size=2, async_ulysses=True).ulysses_head_plan is None

    def test_attn2d_default_is_disabled(self):
        pc = ParallelConfig()
        assert pc.seq_parallel_size == 1

    def test_parallel_vae_size_must_be_positive(self):
        with pytest.raises(ValidationError):
            ParallelConfig(parallel_vae_size=0)

    def test_text_encoder_tp_size_does_not_change_worker_count(self):
        pc = ParallelConfig(ulysses_size=2, text_encoder_tp_size=2)
        assert pc.n_workers == 2
        pc.validate_world_size(2)

    def test_text_encoder_tp_size_validate_world_size_fails(self):
        pc = ParallelConfig(text_encoder_tp_size=2)
        with pytest.raises(ValueError, match="text_encoder_tp_size"):
            pc.validate_world_size(1)

    def test_attn2d_and_ulysses_seq_parallel_size(self):
        pc = ParallelConfig(
            attn2d_size=(2, 2),
            ulysses_size=2,
        )
        assert pc.seq_parallel_size == 8


class TestTokenShardedTPConfig:
    """parallel_config.tp_layout validation and round trips."""

    @pytest.mark.parametrize("tp_size,layout", [(1, None), (1, "replicated"), (2, "replicated")])
    def test_off_unless_token_sharded(self, tp_size, layout):
        # "replicated" is a truthy string: callers must test the property, not the field.
        assert ParallelConfig(tp_size=tp_size, tp_layout=layout).token_sharded_tp is False

    def test_requires_tp(self):
        with pytest.raises(ValidationError, match=r"requires tp_size > 1 \(got tp_size=1\)"):
            ParallelConfig(tp_layout="token_sharded")

    @pytest.mark.parametrize(
        "seq_kwargs",
        [{"ulysses_size": 2}, {"ring_size": 2}, {"attn2d_size": (2, 1)}],
        ids=["ulysses", "ring", "attn2d"],
    )
    def test_rejects_sequence_sharding(self, seq_kwargs):
        with pytest.raises(ValidationError, match="cannot be combined with ulysses_size"):
            ParallelConfig(tp_size=2, tp_layout="token_sharded", **seq_kwargs)

    def test_composes_with_cfg(self):
        pc = ParallelConfig(cfg_size=2, tp_size=2, tp_layout="token_sharded")
        assert pc.token_sharded_tp is True
        assert pc.n_workers == 4

    def test_yaml_roundtrip(self, tmp_path):
        yaml_path = tmp_path / "config.yml"
        yaml_path.write_text(
            "model: /tmp/model\n"
            "parallel_config:\n"
            "  cfg_size: 2\n"
            "  tp_size: 2\n"
            "  tp_layout: token_sharded\n"
        )
        args = VisualGenArgs.from_yaml(yaml_path)
        assert args.parallel_config.token_sharded_tp is True
        dumped = args.model_dump()
        assert dumped["parallel_config"]["tp_layout"] == "token_sharded"
        assert VisualGenArgs(**dumped).parallel_config == args.parallel_config


class TestVisualGenArgsPickle:
    """VisualGenArgs must survive pickle round-trip (mp.Process spawn)."""

    def test_pickle_roundtrip(self):
        args = VisualGenArgs(
            model="/tmp/model",
            compilation_config=CompilationConfig(skip_warmup=True),
            parallel_config=ParallelConfig(cfg_size=2, ulysses_size=1),
            attention_config=AttentionConfig(backend="TRTLLM"),
            quant_config={"quant_algo": "FP8", "dynamic": True},
            runtime_lora_config=RuntimeLoRAConfig(path="/tmp/lora.safetensors"),
        )
        data = pickle.dumps(args)
        restored = pickle.loads(data)

        assert restored.model == args.model
        assert restored.compilation_config.skip_warmup is True
        assert restored.parallel_config.cfg_size == 2
        assert restored.attention_config.backend == "TRTLLM"
        assert restored.runtime_lora_config.path == "/tmp/lora.safetensors"
        # quant_config is the user dict (lazy-parsed in PipelineLoader)
        assert restored.quant_config["quant_algo"] == "FP8"

    def test_model_copy_override(self):
        args = VisualGenArgs(model="/tmp/model")
        updated = args.model_copy(update={"revision": "v2"})
        assert updated.revision == "v2"
        assert args.revision is None


# =============================================================================
# Batch Generation Input Parsing
# =============================================================================


class TestDiffusionRequestBatchPrompt:
    """DiffusionRequest accepts Union[str, List[str]] for prompt field."""

    def test_single_prompt(self):
        from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest

        req = DiffusionRequest(request_id=0, prompt="hello")
        assert req.prompt == "hello"

    def test_list_prompt(self):
        from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest

        prompts = ["a sunset", "a city"]
        req = DiffusionRequest(request_id=0, prompt=prompts)
        assert req.prompt == prompts
        assert len(req.prompt) == 2


class TestVisualGenInputParsing:
    """Test that VisualGen.generate_async() correctly parses inputs.

    Uses mocking to avoid spawning GPU worker processes.
    """

    def _make_visual_gen_with_mock_executor(self):
        """Create a VisualGen instance with a mocked executor."""
        from tensorrt_llm.visual_gen import VisualGen

        # Patch __init__ to avoid spawning workers
        with patch.object(VisualGen, "__init__", lambda self, *a, **kw: None):
            vg = VisualGen.__new__(VisualGen)
            vg.model = "/tmp/fake"
            vg.args = VisualGenArgs(model="/tmp/fake")
            vg._req_counter = itertools.count()
            vg.executor = MagicMock()
            return vg

    def test_string_input(self):
        """String input → single-element list in DiffusionRequest."""
        vg = self._make_visual_gen_with_mock_executor()

        vg.generate_async(inputs="a cat")

        call_args = vg.executor.enqueue_requests.call_args[0][0]
        assert len(call_args) == 1
        assert call_args[0].prompt == ["a cat"]

    def test_list_of_strings_input(self):
        """List of strings → batch prompt in single DiffusionRequest."""
        vg = self._make_visual_gen_with_mock_executor()

        vg.generate_async(inputs=["a sunset", "a city"])

        call_args = vg.executor.enqueue_requests.call_args[0][0]
        assert len(call_args) == 1
        req = call_args[0]
        assert req.prompt == ["a sunset", "a city"]

    def test_params_default_materializes_visual_gen_params(self):
        """Omitting params materializes a fresh ``VisualGenParams`` at the
        enqueue site, so the executor never sees ``params is None``."""
        from tensorrt_llm.visual_gen import VisualGenParams

        vg = self._make_visual_gen_with_mock_executor()

        vg.generate_async(inputs="a cat")

        call_args = vg.executor.enqueue_requests.call_args[0][0]
        req = call_args[0]
        assert isinstance(req.params, VisualGenParams)
        # ``seed`` is materialized at the public Python boundary so every
        # downstream layer sees a concrete int; the other universal fields
        # stay ``None`` until the executor applies pipeline defaults in
        # ``DiffusionExecutor._merge_defaults``.
        assert isinstance(req.params.seed, int)
        assert req.params.height is None

    def test_negative_prompt_via_params(self):
        """negative_prompt is passed through params, not inputs."""
        from tensorrt_llm.visual_gen import VisualGenParams

        vg = self._make_visual_gen_with_mock_executor()
        params = VisualGenParams(negative_prompt="blurry")

        vg.generate_async(inputs="a cat", params=params)

        call_args = vg.executor.enqueue_requests.call_args[0][0]
        assert call_args[0].params.negative_prompt == "blurry"

    def test_empty_batch_raises(self):
        """Empty batch input raises ValueError."""
        vg = self._make_visual_gen_with_mock_executor()

        with pytest.raises(ValueError, match="at least one item"):
            vg.generate_async(inputs=[])

    def test_invalid_input_raises(self):
        """Invalid input type raises ValueError."""
        vg = self._make_visual_gen_with_mock_executor()

        with pytest.raises(ValueError, match="Invalid inputs type"):
            vg.generate_async(inputs=12345)
