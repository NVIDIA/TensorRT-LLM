# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import types
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pydantic
import pytest
import torch
from torch.nn import functional as F

import tensorrt_llm.visual_gen.args as vg_args
from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_keys_scope
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import KeyPadding
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import flash_attention_4 as fa4
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    MAX_THOP_WORKSPACES,
    PADDED_ATTENTION,
    H3AttentionRuntime,
    H3BlockSparseAttention,
    H3CudnnAttention,
    H3CudnnCache,
    H3CuteFMHAAttention,
    H3DeCoAttention,
    H3DeCoUnquantizedAttention,
    H3FA4Attention,
    H3FlashInferAttention,
    H3FlashInferCache,
    H3PaddingDelivery,
    H3PrimsDenseAttention,
    H3PrimsDensePlanCache,
    H3PrimsRoutedAttention,
    H3PrimsRoutedPlanCache,
    H3ScheduledQuantAttention,
    H3ScheduledSparseAttention,
    H3SkipSoftmax,
    H3SolAttention,
    H3SolSdpaDenseAttention,
    H3StepContext,
    H3TrtllmContextAttention,
    H3TrtllmWorkspaceCache,
    H3VanillaAttention,
    create_h3_attention,
    filter_adapter_inputs,
    h3_attention_classes,
    key_padding,
    padded_attention_summary,
    padding_delivery,
    resolve_h3_attention_cls,
    takes_step_context,
    takes_token_tags,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    dispatch as dispatch_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    fa4 as h3_fa4,
)
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    DeCoQuantAttentionConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import (
    SkipSoftmaxAttentionConfig,
    SolAttentionConfig,
    VideoSparseAttentionConfig,
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("config", "expected_cls", "expected_padding", "expected_delivery", "expected_tags"),
    [
        (
            AttentionConfig(backend="VANILLA"),
            H3VanillaAttention,
            KeyPadding.MASK,
            H3PaddingDelivery.MASK,
            False,
        ),
        (
            AttentionConfig(backend="FA4"),
            H3FA4Attention,
            KeyPadding.PREFIX,
            H3PaddingDelivery.MASK,
            False,
        ),
        (
            AttentionConfig(backend="FLASHINFER"),
            H3FlashInferAttention,
            KeyPadding.MASK,
            H3PaddingDelivery.MASK,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="FLASHINFER",
                quant_attention_config=QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
            ),
            H3FlashInferAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig(backend="CUDNN"),
            H3CudnnAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig(backend="CUTEDSL"),
            H3CuteFMHAAttention,
            KeyPadding.PREFIX,
            H3PaddingDelivery.HOST_PREFIX,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
            ),
            H3CuteFMHAAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0),
            ),
            H3CuteFMHAAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=VideoSparseAttentionConfig(vsa_sparsity=0.8),
            ),
            H3BlockSparseAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig(
                backend="CUTEDSL",
                quant_attention_config=DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
            ),
            H3DeCoAttention,
            KeyPadding.PREFIX,
            H3PaddingDelivery.MASK,
            True,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3SolAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig(backend="TRTLLM"),
            H3TrtllmContextAttention,
            KeyPadding.PREFIX,
            H3PaddingDelivery.HOST_PREFIX,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0),
            ),
            H3TrtllmContextAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=SageQuantAttentionConfig(
                    qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_k=True
                ),
            ),
            H3TrtllmContextAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=SageQuantAttentionConfig(
                    qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_v=True
                ),
            ),
            H3PrimsRoutedAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=SageQuantAttentionConfig(
                    qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_v=True
                ),
                sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0),
            ),
            H3PrimsRoutedAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=VideoSparseAttentionConfig(vsa_sparsity=0.8),
            ),
            H3PrimsRoutedAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
            ),
            H3PrimsDenseAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
            ),
            H3PrimsDenseAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3PrimsRoutedAttention,
            KeyPadding.PREFIX,
            H3PaddingDelivery.HOST_PREFIX,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3PrimsRoutedAttention,
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
            False,
        ),
    ],
)
def test_h3_attention_claims_are_disjoint_and_consistent(
    config, expected_cls, expected_padding, expected_delivery, expected_tags
):
    claimants = [cls for cls in h3_attention_classes() if cls.claims(config)]
    assert claimants == [expected_cls]
    assert key_padding(config) is expected_padding
    assert padding_delivery(config) is expected_delivery
    assert takes_token_tags(config) is expected_tags


@pytest.mark.cpu_only
def test_h3_attention_claims_cover_validated_config_product(monkeypatch):
    """Every SM100 AttentionConfig accepted by model_validate has a unique H3 claimant."""
    monkeypatch.setattr(vg_args, "get_sm_version", lambda: 100)
    backends = ("VANILLA", "FA4", "FLASHINFER", "CUDNN", "CUTEDSL", "TRTLLM")
    recipes = (
        None,
        QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
        QuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
        QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
        QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8", v_scale_granularity="per_channel"),
        DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
        SageQuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16),
        SageQuantAttentionConfig(
            qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_k=True
        ),
        SageQuantAttentionConfig(
            qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_v=True
        ),
        SageQuantAttentionConfig(
            qk_dtype="int8", v_dtype="fp8", q_block_size=1, k_block_size=16, smooth_k=True
        ),
        VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
    )
    sparses = (
        None,
        SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0),
        SolAttentionConfig(tau=0.5, thresh_type="exact"),
        VideoSparseAttentionConfig(vsa_sparsity=0.8),
    )

    validated_count = 0
    seen_classes: set[type] = set()
    for backend, recipe, sparse in itertools.product(backends, recipes, sparses):
        try:
            config = AttentionConfig.model_validate(
                {
                    "backend": backend,
                    "quant_attention_config": recipe,
                    "sparse_attention_config": sparse,
                }
            )
        except pydantic.ValidationError:
            continue
        validated_count += 1
        claimants = [cls for cls in h3_attention_classes() if cls.claims(config)]
        assert len(claimants) == 1, (
            f"Expected unique claimant for ({backend}, {recipe!r}, {sparse!r}), got {claimants}"
        )
        cls = claimants[0]
        seen_classes.add(cls)
        assert takes_token_tags(config) is (cls is H3DeCoAttention)
        kp = key_padding(config)
        delivery = padding_delivery(config)
        if kp is KeyPadding.NONE:
            assert delivery is H3PaddingDelivery.NONE
        elif backend == "TRTLLM" or cls is H3CuteFMHAAttention:
            assert delivery is H3PaddingDelivery.HOST_PREFIX
        else:
            assert delivery is H3PaddingDelivery.MASK

    assert validated_count >= 36
    assert seen_classes == set(h3_attention_classes())


@pytest.mark.cpu_only
def test_padded_attention_summary_is_derived_from_registered_classes():
    assert PADDED_ATTENTION == padded_attention_summary()
    described = {cls for cls in h3_attention_classes() if cls.padded_config_description is not None}
    assert described == {
        H3VanillaAttention,
        H3FA4Attention,
        H3FlashInferAttention,
        H3CuteFMHAAttention,
        H3DeCoAttention,
        H3TrtllmContextAttention,
        H3PrimsRoutedAttention,
    }
    for cls in described:
        assert cls.padded_config_description in PADDED_ATTENTION


def _cpu_model_config(attention: AttentionConfig) -> DiffusionModelConfig:
    return DiffusionModelConfig.model_construct(
        attention=attention,
        attention_metadata_state={},
        quant_config=None,
        component_name=None,
        pretrained_config=None,
    )


@pytest.mark.cpu_only
def test_h3_attention_resolver_rejects_unknown_and_overlapping_claims(monkeypatch):
    unknown = AttentionConfig.model_construct(
        backend="CUTEDSL",
        quant_attention_config=SageQuantAttentionConfig(
            qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16
        ),
    )
    assert resolve_h3_attention_cls(unknown) is None
    with pytest.raises(ValueError, match="backend='CUTEDSL'.*SageQuantAttentionConfig"):
        create_h3_attention(
            _cpu_model_config(unknown),
            num_heads=2,
            head_dim=128,
            layer_idx=0,
            module_name="attn",
        )

    class _DuplicateVanilla(H3VanillaAttention):
        pass

    monkeypatch.setattr(
        dispatch_module, "h3_attention_classes", lambda: (H3VanillaAttention, _DuplicateVanilla)
    )
    with pytest.raises(RuntimeError, match="H3VanillaAttention, _DuplicateVanilla"):
        resolve_h3_attention_cls(AttentionConfig(backend="VANILLA"))


@pytest.mark.cpu_only
def test_create_h3_attention_builds_skip_softmax_and_scheduled_sparse_wrappers(monkeypatch):
    for name in ("prims_ts", "prims_ts_block_sparse"):
        monkeypatch.setattr(FMHA_LIBS[name], "is_available", staticmethod(lambda layer: True))
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")

    skip = SkipSoftmaxAttentionConfig(threshold_scale_factor=6.0, disabled_until_timestep=0.5)
    for backend, expected_cls in (
        ("TRTLLM", H3TrtllmContextAttention),
        ("CUTEDSL", H3CuteFMHAAttention),
    ):
        built = create_h3_attention(
            _cpu_model_config(
                AttentionConfig.model_construct(backend=backend, sparse_attention_config=skip)
            ),
            num_heads=2,
            head_dim=128,
            layer_idx=0,
            module_name="transformer_blocks.0.attn",
        )
        assert isinstance(built, expected_cls)
        resolved = (
            built.sparse if isinstance(built, H3TrtllmContextAttention) else built.sparse_params
        )
        assert resolved == H3SkipSoftmax(6.0, 0.5)

    sol = SolAttentionConfig(tau=0.5, thresh_type="exact", disabled_until_timestep=0.6)
    bf16_runtime = H3AttentionRuntime()
    bf16_sol = create_h3_attention(
        _cpu_model_config(
            AttentionConfig.model_construct(backend="TRTLLM", sparse_attention_config=sol)
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="attn",
        runtime=bf16_runtime,
    )
    assert isinstance(bf16_sol, H3ScheduledSparseAttention)
    assert isinstance(bf16_sol.dense, H3TrtllmContextAttention)
    assert isinstance(bf16_sol.sparse, H3PrimsRoutedAttention)
    assert bf16_sol.dense.runtime is bf16_runtime
    assert bf16_sol.sparse.runtime is bf16_runtime

    fp8 = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")
    fp8_runtime = H3AttentionRuntime()
    fp8_sol = create_h3_attention(
        _cpu_model_config(
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=fp8,
                sparse_attention_config=sol,
            )
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="attn",
        runtime=fp8_runtime,
    )
    assert isinstance(fp8_sol, H3ScheduledSparseAttention)
    assert isinstance(fp8_sol.dense, H3PrimsDenseAttention)
    assert isinstance(fp8_sol.sparse, H3PrimsRoutedAttention)
    assert fp8_sol.dense.runtime is fp8_runtime
    assert fp8_sol.sparse.runtime is fp8_runtime

    calls: list[tuple[str, object]] = []
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    dense_out = torch.ones(1, 8, 256, dtype=torch.bfloat16)
    routed_out = torch.full((1, 8, 2, 128), 2.0, dtype=torch.bfloat16)
    sentinel_routes = {"q_block_size": 128, "kv_block_size": 128}

    monkeypatch.setattr(
        fp8_sol.dense,
        "forward",
        lambda q_in, k_in, v_in, **kw: (calls.append(("dense", fp8_sol.dense.recipe)), dense_out)[
            1
        ],
    )
    monkeypatch.setattr(
        fp8_sol.sparse,
        "_predict_sol_routes",
        lambda q_in, k_in, v_in: sentinel_routes,
    )
    monkeypatch.setattr(
        fp8_sol.sparse,
        "_run_routed",
        lambda q_in, k_in, v_in, routes, **kw: (calls.append(("routed", routes)), routed_out)[1],
    )

    out_dense = fp8_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.6)
    out_sparse = fp8_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.5)
    assert torch.equal(out_dense, dense_out)
    assert torch.equal(out_sparse, routed_out.flatten(2))
    assert calls == [("dense", fp8), ("routed", sentinel_routes)]

    # CUDA-graph sparse_attn_phase overrides the timestep cutoff for TRTLLM SOL as well.
    calls.clear()
    with resolved_extra_keys_scope({"sparse_attn_phase": 0}):
        assert torch.equal(
            fp8_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.1), dense_out
        )
    with resolved_extra_keys_scope({"sparse_attn_phase": 1}):
        assert torch.equal(
            fp8_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.9), routed_out.flatten(2)
        )
    assert calls == [("dense", fp8), ("routed", sentinel_routes)]

    # TRTLLM Sage (both smooth_k and smooth_v) + SOL with cutoff composes through H3ScheduledSparseAttention.
    for sage_kwargs, expected_dense_cls in (
        ({"smooth_k": True}, H3TrtllmContextAttention),
        ({"smooth_v": True}, H3PrimsRoutedAttention),
    ):
        sage = SageQuantAttentionConfig(
            qk_dtype="fp8", v_dtype="fp8", q_block_size=1, k_block_size=16, **sage_kwargs
        )
        sage_sol = create_h3_attention(
            _cpu_model_config(
                AttentionConfig.model_construct(
                    backend="TRTLLM", quant_attention_config=sage, sparse_attention_config=sol
                )
            ),
            num_heads=2,
            head_dim=128,
            layer_idx=0,
            module_name="attn",
        )
        assert isinstance(sage_sol, H3ScheduledSparseAttention)
        assert isinstance(sage_sol.dense, expected_dense_cls)
        assert isinstance(sage_sol.sparse, H3PrimsRoutedAttention)
        assert sage_sol.dense.recipe == sage
        assert sage_sol.sparse.recipe == sage
        assert sage_sol.sparse.sol_params is not None

        sage_calls: list[str] = []
        monkeypatch.setattr(
            sage_sol.dense,
            "forward",
            lambda *a, **kw: (sage_calls.append("dense"), dense_out)[1],
        )
        monkeypatch.setattr(
            sage_sol.sparse, "_predict_sol_routes", lambda q_in, k_in, v_in: sentinel_routes
        )
        monkeypatch.setattr(
            sage_sol.sparse,
            "_run_routed",
            lambda *a, **kw: (sage_calls.append("sparse"), routed_out)[1],
        )
        assert torch.equal(
            sage_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.6), dense_out
        )
        assert torch.equal(
            sage_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.5), routed_out.flatten(2)
        )
        assert sage_calls == ["dense", "sparse"]


@pytest.mark.cpu_only
def test_trtllm_sol_skips_unreachable_child_when_not_needed(monkeypatch):
    monkeypatch.setattr(
        FMHA_LIBS["prims_ts_block_sparse"], "is_available", staticmethod(lambda layer: True)
    )
    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts_block_sparse")

    fp8 = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")
    sparse_only_sol = SolAttentionConfig(tau=0.5, thresh_type="exact")
    sol_attn = create_h3_attention(
        _cpu_model_config(
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=fp8,
                sparse_attention_config=sparse_only_sol,
            )
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=1,
        module_name="attn",
    )
    assert isinstance(sol_attn, H3PrimsRoutedAttention)
    assert sol_attn.sol_params is not None

    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    routed_out = torch.full((1, 8, 2, 128), 2.0, dtype=torch.bfloat16)
    sentinel_routes = {"q_block_size": 128, "kv_block_size": 128}
    monkeypatch.setattr(sol_attn, "_predict_sol_routes", lambda q_in, k_in, v_in: sentinel_routes)
    monkeypatch.setattr(sol_attn, "_run_routed", lambda q_in, k_in, v_in, routes, **kw: routed_out)
    assert torch.equal(sol_attn.forward(q, q, q, batch_size=1, seq_len=8), routed_out.flatten(2))

    for dense_sol, layer_idx in (
        (SolAttentionConfig(tau=0.5, thresh_type="exact", disabled_until_timestep=0.6), 1),
        (SolAttentionConfig(tau=0.5, thresh_type="exact", dense_layers=[1]), 1),
    ):
        with pytest.raises(RuntimeError, match="per-tensor FP8 recipe requires"):
            create_h3_attention(
                _cpu_model_config(
                    AttentionConfig.model_construct(
                        backend="TRTLLM",
                        quant_attention_config=fp8,
                        sparse_attention_config=dense_sol,
                    )
                ),
                num_heads=2,
                head_dim=128,
                layer_idx=layer_idx,
                module_name="attn",
            )

    monkeypatch.setattr(FMHA_LIBS["prims_ts"], "is_available", staticmethod(lambda layer: True))
    monkeypatch.setattr(
        FMHA_LIBS["prims_ts_block_sparse"], "is_available", staticmethod(lambda layer: False)
    )
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts,-prims_ts_block_sparse")
    dense_only_runtime = H3AttentionRuntime()
    dense_only_sol = create_h3_attention(
        _cpu_model_config(
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=fp8,
                sparse_attention_config=SolAttentionConfig(
                    tau=0.5, thresh_type="exact", dense_layers=[0]
                ),
            )
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="attn",
        runtime=dense_only_runtime,
    )
    assert isinstance(dense_only_sol, H3PrimsDenseAttention)
    assert dense_only_sol.runtime is dense_only_runtime
    dense_out = torch.ones(1, 8, 256, dtype=torch.bfloat16)
    monkeypatch.setattr(dense_only_sol, "_run_dense", lambda *a, **kw: dense_out.view(1, 8, 2, 128))
    assert torch.equal(dense_only_sol.forward(q, q, q, batch_size=1, seq_len=8), dense_out)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cute_fmha_supported", "dense_cls"),
    [
        pytest.param(True, H3CuteFMHAAttention, id="sm100"),
        # SM120: the dense CuTe FMHA kernel rejects the device, so the scheduled
        # dense steps must run SDPA or the schedule cannot run at all.
        pytest.param(False, H3SolSdpaDenseAttention, id="sm120"),
    ],
)
def test_h3_cutedsl_sol_forward_switches_across_cutoff(monkeypatch, cute_fmha_supported, dense_cls):
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import cute_fmha

    monkeypatch.setattr(cute_fmha, "is_cute_fmha_supported", lambda: cute_fmha_supported)
    sol = SolAttentionConfig(tau=0.5, thresh_type="exact", disabled_until_timestep=0.6)
    dense_layer = create_h3_attention(
        _cpu_model_config(
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=SolAttentionConfig(
                    tau=0.5, thresh_type="exact", dense_layers=[0]
                ),
            )
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="attn",
    )
    assert isinstance(dense_layer, dense_cls)
    if dense_cls is H3SolSdpaDenseAttention:
        # Same [B, S, H, D] layout as the SOL child, not VANILLA's heads-first one.
        assert dense_layer.heads_first is False
        q_in, k_in, v_in = (torch.randn(1, 8, 2, 128) for _ in range(3))
        expected = F.scaled_dot_product_attention(
            q_in.transpose(1, 2), k_in.transpose(1, 2), v_in.transpose(1, 2)
        ).transpose(1, 2)
        torch.testing.assert_close(dense_layer.forward(q_in, k_in, v_in), expected)
    attn = create_h3_attention(
        _cpu_model_config(
            AttentionConfig.model_construct(backend="CUTEDSL", sparse_attention_config=sol)
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="attn",
    )
    assert isinstance(attn, H3ScheduledSparseAttention)
    assert isinstance(attn.dense, dense_cls)
    assert isinstance(attn.sparse, H3SolAttention)
    calls: list[str] = []
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    dense_out = torch.ones_like(q)
    sol_out = torch.full_like(q, 3.0)

    monkeypatch.setattr(
        attn.dense,
        "forward",
        lambda q_in, k_in, v_in, **kw: (calls.append("dense"), dense_out)[1],
    )
    monkeypatch.setattr(
        attn.sparse,
        "sol",
        lambda q_in, k_in, v_in, **kw: (calls.append("sol"), sol_out)[1],
    )

    assert torch.equal(attn.forward(q, q, q, timestep=torch.tensor([0.6])), dense_out)
    assert torch.equal(attn.forward(q, q, q, timestep=torch.tensor([0.5])), sol_out)
    with resolved_extra_keys_scope({"sparse_attn_phase": 0}):
        assert torch.equal(attn.forward(q, q, q, timestep=torch.tensor([0.1])), dense_out)
    with resolved_extra_keys_scope({"sparse_attn_phase": 1}):
        assert torch.equal(attn.forward(q, q, q, timestep=torch.tensor([0.9])), sol_out)
    assert calls == ["dense", "sol", "dense", "sol"]


@pytest.mark.cpu_only
def test_layer_boundary_and_adapter_signatures_reject_unaccepted_inputs(monkeypatch):
    for name in ("prims_ts", "prims_ts_block_sparse"):
        monkeypatch.setattr(FMHA_LIBS[name], "is_available", staticmethod(lambda layer: True))
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    routes = {"q_block_size": 64, "kv_block_size": 64}
    mask = torch.ones(1, 8, dtype=torch.bool)
    tags = torch.zeros(8, dtype=torch.int64)

    context = H3TrtllmContextAttention(num_heads=2, head_dim=128)
    dense = H3PrimsDenseAttention(
        num_heads=2,
        head_dim=128,
        recipe=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
    )
    vc_dense = H3PrimsDenseAttention(
        num_heads=2,
        head_dim=128,
        recipe=VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
    )
    vanilla = H3VanillaAttention(num_heads=2, head_dim=128)
    block_sparse = H3BlockSparseAttention(num_heads=2, head_dim=128)
    step_ctx = H3StepContext(denoise_step=(0, 10))

    # Layer-boundary filter strips broadcast context and rejects undeclared active inputs.
    assert filter_adapter_inputs(
        vanilla,
        {
            "key_padding_mask": mask,
            "timestep": torch.tensor([0.5]),
            "discard_padded_queries": True,
            "step_context": step_ctx,
        },
    ) == {"key_padding_mask": mask}
    assert filter_adapter_inputs(
        context, {"valid_seq_len": 4, "discard_padded_queries": True, "timestep": 0.5}
    ) == {"valid_seq_len": 4, "discard_padded_queries": True}
    assert filter_adapter_inputs(block_sparse, {"routes": routes, "timestep": 0.5}) == {
        "routes": routes
    }
    assert filter_adapter_inputs(dense, {"step_context": step_ctx}) == {}
    assert filter_adapter_inputs(vc_dense, {"step_context": step_ctx}) == {"step_context": step_ctx}

    for adapter, bad_input in (
        (context, {"routes": routes}),
        (context, {"key_padding_mask": mask}),
        (dense, {"routes": routes}),
        (dense, {"valid_seq_len": 4}),
        (vanilla, {"routes": routes}),
        (vanilla, {"token_tags": tags}),
        (vanilla, {"encoder_k": q}),
        (block_sparse, {"key_padding_mask": mask}),
    ):
        with pytest.raises(ValueError, match="does not accept input"):
            filter_adapter_inputs(adapter, bad_input)

    # Adapters drop **kwargs so direct calls with unknown kwargs fail with TypeError.
    with pytest.raises(TypeError):
        context.forward(q, q, q, batch_size=1, seq_len=8, routes=routes)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        dense.forward(q, q, q, batch_size=1, seq_len=8, routes=routes)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        vanilla.forward(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2), routes=routes)  # type: ignore[call-arg]


@pytest.mark.parametrize("backend", ["VANILLA", "FA4", "FLASHINFER", "CUTEDSL", "CUDNN"])
def test_h3_dense_attention_padding(backend):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Requires SM100")
    heads, seq, lengths = (56, 12, [8]) if backend == "FLASHINFER" else (2, 32, [17, 29])
    config = DiffusionModelConfig(
        attention=AttentionConfig(backend=backend),
        attention_metadata_state={},
    )
    attention = create_h3_attention(
        config, num_heads=heads, head_dim=128, layer_idx=0, module_name="attn"
    )
    generator = torch.Generator(device="cuda").manual_seed(10)
    q, k, v = [
        torch.randn(
            (len(lengths), seq, heads, 128),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        for _ in range(3)
    ]
    mask = torch.arange(seq, device="cuda")[None, :] < torch.tensor(lengths, device="cuda")[:, None]
    v.masked_fill_(~mask[:, :, None, None], 100)
    valid_seq_len: int | None = None
    if backend == "CUDNN":
        with pytest.raises(NotImplementedError, match="unpadded"):
            attention.forward(q, k, v, key_padding_mask=mask)
        mask = None
    elif backend == "CUTEDSL":
        with pytest.raises(NotImplementedError, match="valid_seq_len"):
            attention.forward(q, k, v, key_padding_mask=mask)
        q, k, v = q[:1], k[:1], v[:1]
        mask = mask[:1]
        valid_seq_len = lengths[0]
    q_hnd, k_hnd, v_hnd = (x.transpose(1, 2) for x in (q, k, v))
    expected = F.scaled_dot_product_attention(
        q_hnd.double(),
        k_hnd.double(),
        v_hnd.double(),
        attn_mask=mask[:, None, None, :] if mask is not None else None,
    )
    if backend == "VANILLA":
        actual = attention.forward(q_hnd, k_hnd, v_hnd, key_padding_mask=mask)
    elif backend == "CUTEDSL":
        actual = attention.forward(q, k, v, valid_seq_len=valid_seq_len).transpose(1, 2)
    else:
        actual = attention.forward(q, k, v, key_padding_mask=mask).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)


@pytest.mark.cpu_only
def test_h3_quant_ignore_and_ignore_steps_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
        cute_fmha as cute_fmha_catalog,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
        deco_attention as deco_catalog,
    )

    monkeypatch.setattr(vg_args, "get_sm_version", lambda: 100)
    monkeypatch.setattr(deco_catalog, "deco_unavailable_reason", lambda recipe: None)
    monkeypatch.setattr(cute_fmha_catalog, "is_cute_fmha_supported", lambda: False)

    # component_name=None matches only explicit paths without stripping a real path segment.
    for pattern in ("0.attn", "0"):
        recipe = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8", ignore=[pattern])
        assert not dispatch_module._is_quant_excluded(recipe, None, "transformer_blocks.0.attn")
    refiner_recipe = QuantAttentionConfig(
        qk_dtype="fp8", v_dtype="fp8", ignore=["refiner_blocks.0.attn"]
    )
    assert not dispatch_module._is_quant_excluded(
        refiner_recipe, None, "token_refiner.refiner_blocks.0.attn"
    )
    exact_recipe = QuantAttentionConfig(
        qk_dtype="fp8", v_dtype="fp8", ignore=["transformer_blocks.0.attn"]
    )
    assert dispatch_module._is_quant_excluded(exact_recipe, None, "transformer_blocks.0.attn")
    for pattern in ("transformer_blocks.0.attn", "transformer.transformer_blocks.0.attn"):
        recipe = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8", ignore=[pattern])
        assert dispatch_module._is_quant_excluded(
            recipe, "transformer", "transformer_blocks.0.attn"
        )
    assert not dispatch_module._is_quant_excluded(
        QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8", ignore=["0.attn"]),
        "transformer",
        "transformer_blocks.0.attn",
    )

    # Layer-level ignore selects the unquantized counterpart with isolated bf16 runtime scope.
    for backend, recipe, expected_cls in (
        (
            "TRTLLM",
            SageQuantAttentionConfig(
                qk_dtype="fp8",
                v_dtype="fp8",
                q_block_size=1,
                k_block_size=16,
                smooth_k=True,
                ignore=["transformer_blocks.0.attn"],
            ),
            H3TrtllmContextAttention,
        ),
        (
            "CUTEDSL",
            QuantAttentionConfig(
                qk_dtype="fp8", v_dtype="fp8", ignore=["transformer_blocks.0.attn"]
            ),
            H3CuteFMHAAttention,
        ),
        (
            "CUTEDSL",
            DeCoQuantAttentionConfig(
                qk_dtype="nvfp4", v_dtype="fp8", ignore=["transformer_blocks.0.attn"]
            ),
            H3DeCoUnquantizedAttention,
        ),
        (
            "CUDNN",
            QuantAttentionConfig(
                qk_dtype="fp8", v_dtype="fp8", ignore=["transformer_blocks.0.attn"]
            ),
            H3CudnnAttention,
        ),
        (
            "FLASHINFER",
            QuantAttentionConfig(
                qk_dtype="nvfp4", v_dtype="nvfp4", ignore=["transformer_blocks.0.attn"]
            ),
            H3FlashInferAttention,
        ),
    ):
        runtime = H3AttentionRuntime()
        cfg = DiffusionModelConfig(
            component_name="transformer",
            attention=AttentionConfig(backend=backend, quant_attention_config=recipe),
            attention_metadata_state=None,
        )
        ignored = create_h3_attention(
            cfg,
            num_heads=2,
            head_dim=128,
            layer_idx=0,
            module_name="transformer_blocks.0.attn",
            runtime=runtime,
        )
        assert cfg.attention_metadata_state is None
        assert isinstance(ignored, expected_cls)
        if isinstance(ignored, H3TrtllmContextAttention):
            assert ignored.workspace_cache is runtime.find_resource(
                H3TrtllmWorkspaceCache, scope="bf16"
            )
            assert runtime.find_resource(H3TrtllmWorkspaceCache) is None
            assert ignored.recipe is None
        elif isinstance(ignored, H3FlashInferAttention):
            bf16_cache = runtime.find_resource(H3FlashInferCache, scope="bf16")
            assert bf16_cache is not None and ignored.runner._cache is bf16_cache.state
            assert runtime.find_resource(H3FlashInferCache) is None
            assert ignored.recipe is None
        elif isinstance(ignored, H3CudnnAttention):
            bf16_cache = runtime.find_resource(H3CudnnCache, scope="bf16")
            assert bf16_cache is not None
            assert ignored.runner._graphs is bf16_cache.graphs
            assert ignored.runner._scales is bf16_cache.softmax_scales
            assert runtime.find_resource(H3CudnnCache) is None
            assert ignored.recipe is None
        elif isinstance(ignored, H3CuteFMHAAttention):
            assert ignored.recipe is None

    # DeCo ignore_steps works with attention_metadata_state=None and routes via H3StepContext
    # (and CUDA-graph resolved_extra_key overrides); H3DeCoUnquantizedAttention handles both
    # unpadded and padded calls on SM120 / non-CuTe-FMHA hosts without calling run_cute_fmha.
    deco_step_recipe = DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8", ignore_steps=[0])
    deco_cfg = DiffusionModelConfig(
        component_name="transformer",
        attention=AttentionConfig(backend="CUTEDSL", quant_attention_config=deco_step_recipe),
        attention_metadata_state=None,
    )
    scheduled = create_h3_attention(
        deco_cfg,
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert deco_cfg.attention_metadata_state is None
    assert isinstance(scheduled, H3ScheduledQuantAttention)
    assert isinstance(scheduled.quantized, H3DeCoAttention)
    assert isinstance(scheduled.unquantized, H3DeCoUnquantizedAttention)
    assert scheduled.resolve_adapter(None) is scheduled.quantized
    assert scheduled.resolve_adapter(H3StepContext(attention_quant_ignored=False)) is (
        scheduled.quantized
    )
    assert scheduled.resolve_adapter(H3StepContext(attention_quant_ignored=True)) is (
        scheduled.unquantized
    )
    with resolved_extra_keys_scope({"attention_quant_ignored": True}):
        assert scheduled.resolve_adapter(H3StepContext(attention_quant_ignored=False)) is (
            scheduled.unquantized
        )

    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    tags = torch.zeros(8, dtype=torch.long)
    mask = torch.tensor([[True, True, True, True, True, False, False, False]])
    v_padded = v.clone()
    v_padded[:, 5:] = float("nan")
    assert filter_adapter_inputs(
        scheduled.unquantized, {"key_padding_mask": mask, "token_tags": tags}
    ) == {"key_padding_mask": mask, "token_tags": tags}

    ignored_ctx = H3StepContext(denoise_step=(0, 10), attention_quant_ignored=True)
    unpadded_out = scheduled.forward(
        q, k, v, batch_size=1, seq_len=8, token_tags=tags, step_context=ignored_ctx
    )
    unpadded_ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    torch.testing.assert_close(unpadded_out, unpadded_ref, rtol=1e-2, atol=1e-2)

    padded_out = scheduled.forward(
        q,
        k,
        v_padded,
        batch_size=1,
        seq_len=8,
        key_padding_mask=mask,
        token_tags=tags,
        step_context=ignored_ctx,
    )
    assert torch.isfinite(padded_out).all()
    assert torch.equal(padded_out[:, 5:], torch.zeros_like(padded_out[:, 5:]))
    padded_ref = deco_catalog.deco_attention_unquantized(q, k, v_padded, mask)
    torch.testing.assert_close(padded_out, padded_ref, rtol=0, atol=0)


def test_h3_deco_unpadded_ignore_steps_cuda(
    require_deco_kernels: Callable[..., torch.device],
) -> None:
    """Run an 8192-token unpadded H3 DeCo step switch on SM100/SM103/SM120."""
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention as kernels
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.deco_attention import (
        DECO_MIN_SEQ_LEN,
        deco_attention,
    )

    device = require_deco_kernels("fp8")
    recipe = DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8", ignore_steps=[0])
    config = DiffusionModelConfig(
        component_name="transformer",
        attention=AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe),
        attention_metadata_state=None,
    )
    layer = create_h3_attention(
        config,
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert isinstance(layer, H3ScheduledQuantAttention)
    assert isinstance(layer.quantized, H3DeCoAttention)
    assert isinstance(layer.unquantized, H3DeCoUnquantizedAttention)

    gen = torch.Generator(device=device).manual_seed(11)
    q = (torch.randn((1, DECO_MIN_SEQ_LEN, 2, 128), device=device, generator=gen) * 4).bfloat16()
    k = torch.randn((1, DECO_MIN_SEQ_LEN, 2, 128), device=device, generator=gen).bfloat16()
    v = torch.randn((1, DECO_MIN_SEQ_LEN, 2, 128), device=device, generator=gen).bfloat16()
    ref = deco_attention.reference(q, k, v, recipe=recipe)

    from tensorrt_llm._torch.visual_gen.utils import Modality

    # Excluded step runs BF16 attention (CuTe FMHA on SM100/SM103, SDPA on SM120).
    with patch.object(kernels, "prepare", wraps=kernels.prepare) as prepare_ignored:
        ignored_out = layer.forward(
            q,
            k,
            v,
            batch_size=1,
            seq_len=DECO_MIN_SEQ_LEN,
            token_tags=Modality.VISUAL,
            step_context=H3StepContext(denoise_step=(0, 2), attention_quant_ignored=True),
        )
    assert prepare_ignored.call_count == 0
    assert torch.isfinite(ignored_out).all()
    torch.testing.assert_close(ignored_out.float(), ref.float(), rtol=2e-2, atol=2e-2)

    # Active step runs the real DeCo kernel and tracks the reference.
    with patch.object(kernels, "prepare", wraps=kernels.prepare) as prepare_active:
        active_out = layer.forward(
            q,
            k,
            v,
            batch_size=1,
            seq_len=DECO_MIN_SEQ_LEN,
            token_tags=Modality.VISUAL,
            step_context=H3StepContext(denoise_step=(1, 2), attention_quant_ignored=False),
        )
    assert prepare_active.call_count == 1
    assert torch.isfinite(active_out).all()
    rel_err = float((active_out.float() - ref.float()).norm() / ref.float().norm())
    uniform = v.float().mean(dim=1, keepdim=True).expand_as(ref)
    uniform_err = float((uniform - ref.float()).norm() / ref.float().norm())
    assert rel_err < max(0.5 * uniform_err, 0.02)


def test_h3_deco_padded_ignore_steps_cuda(
    require_deco_kernels: Callable[..., torch.device],
) -> None:
    """Padded DeCo ignore_steps switches adapters, zeros padded rows, and blocks NaN leakage."""
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.deco_attention import (
        deco_attention,
    )

    device = require_deco_kernels("fp8")
    recipe = DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8", ignore_steps=[0])
    config = DiffusionModelConfig(
        component_name="transformer",
        attention=AttentionConfig(backend="CUTEDSL", quant_attention_config=recipe),
        attention_metadata_state=None,
    )
    layer = create_h3_attention(
        config,
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert isinstance(layer, H3ScheduledQuantAttention)
    gen = torch.Generator(device=device).manual_seed(13)
    seq_len, valid = 256, 192
    q = torch.randn((1, seq_len, 2, 128), device=device, dtype=torch.bfloat16, generator=gen)
    k = torch.randn((1, seq_len, 2, 128), device=device, dtype=torch.bfloat16, generator=gen)
    v = torch.randn((1, seq_len, 2, 128), device=device, dtype=torch.bfloat16, generator=gen)
    mask = torch.arange(seq_len, device=device)[None] < valid
    k[:, valid:] = float("nan")
    v[:, valid:] = float("nan")
    ref = deco_attention.reference(q, k, v, recipe=recipe, key_padding_mask=mask)

    from tensorrt_llm._torch.visual_gen.utils import Modality

    with (
        patch.object(layer.unquantized, "forward", wraps=layer.unquantized.forward) as unquant_spy,
        patch.object(layer.quantized, "forward", wraps=layer.quantized.forward) as quant_spy,
    ):
        ignored_out = layer.forward(
            q,
            k,
            v,
            batch_size=1,
            seq_len=seq_len,
            key_padding_mask=mask,
            token_tags=Modality.VISUAL,
            step_context=H3StepContext(denoise_step=(0, 2), attention_quant_ignored=True),
        )
        assert (unquant_spy.call_count, quant_spy.call_count) == (1, 0)
        assert torch.isfinite(ignored_out).all()
        assert torch.equal(ignored_out[:, valid:], torch.zeros_like(ignored_out[:, valid:]))
        torch.testing.assert_close(
            ignored_out[:, :valid].float(), ref[:, :valid].float(), rtol=2e-2, atol=2e-2
        )

        active_out = layer.forward(
            q,
            k,
            v,
            batch_size=1,
            seq_len=seq_len,
            key_padding_mask=mask,
            token_tags=Modality.VISUAL,
            step_context=H3StepContext(denoise_step=(1, 2), attention_quant_ignored=False),
        )
        assert (unquant_spy.call_count, quant_spy.call_count) == (1, 1)
        assert torch.isfinite(active_out).all()
        assert torch.equal(active_out[:, valid:], torch.zeros_like(active_out[:, valid:]))
        torch.testing.assert_close(
            active_out[:, :valid].float(), ref[:, :valid].float(), rtol=2e-2, atol=2e-2
        )


def test_h3_trtllm_sage_ignore_steps_cuda() -> None:
    """Real TRTLLM Sage ignore_steps isolates bf16 runtime scope and cleans up both caches."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("TRTLLM Sage attention requires SM100 or SM103")

    recipe = SageQuantAttentionConfig(
        qk_dtype="fp8",
        v_dtype="fp8",
        q_block_size=1,
        k_block_size=16,
        smooth_k=True,
        ignore_steps=[0],
    )
    runtime = H3AttentionRuntime()
    config = DiffusionModelConfig(
        component_name="transformer",
        attention=AttentionConfig(backend="TRTLLM", quant_attention_config=recipe),
        attention_metadata_state=None,
    )
    layer = create_h3_attention(
        config,
        num_heads=4,
        head_dim=128,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
        runtime=runtime,
    )
    assert isinstance(layer, H3ScheduledQuantAttention)
    assert isinstance(layer.quantized, H3TrtllmContextAttention)
    assert isinstance(layer.unquantized, H3TrtllmContextAttention)
    quant_cache = runtime.find_resource(H3TrtllmWorkspaceCache)
    bf16_cache = runtime.find_resource(H3TrtllmWorkspaceCache, scope="bf16")
    assert quant_cache is not None and bf16_cache is not None and quant_cache is not bf16_cache
    assert layer.quantized.workspace_cache is quant_cache
    assert layer.unquantized.workspace_cache is bf16_cache

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(17)
    seq_len = 256
    q = torch.randn((1, seq_len, 4, 128), device=device, dtype=torch.bfloat16, generator=gen)
    k = torch.randn((1, seq_len, 4, 128), device=device, dtype=torch.bfloat16, generator=gen)
    v = torch.randn((1, seq_len, 4, 128), device=device, dtype=torch.bfloat16, generator=gen)
    ref = (
        F.scaled_dot_product_attention(
            q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
        )
        .transpose(1, 2)
        .bfloat16()
        .flatten(2)
    )

    bf16_out = layer.forward(
        q,
        k,
        v,
        batch_size=1,
        seq_len=seq_len,
        step_context=H3StepContext(denoise_step=(0, 2), attention_quant_ignored=True),
    )
    assert len(bf16_cache.workspaces) == 1 and len(quant_cache.workspaces) == 0
    assert torch.isfinite(bf16_out).all()
    torch.testing.assert_close(bf16_out.float(), ref.float(), rtol=2e-2, atol=2e-2)

    quant_out = layer.forward(
        q,
        k,
        v,
        batch_size=1,
        seq_len=seq_len,
        step_context=H3StepContext(denoise_step=(1, 2), attention_quant_ignored=False),
    )
    assert len(quant_cache.workspaces) == 1
    assert torch.isfinite(quant_out).all()
    rel_err = float((quant_out.float() - ref.float()).norm() / ref.float().norm())
    assert rel_err < 0.15

    runtime.cleanup()
    assert not bf16_cache.workspaces and not quant_cache.workspaces


@pytest.mark.cpu_only
def test_h3_attention_runtime_lru_eviction_and_validation() -> None:
    assert MAX_THOP_WORKSPACES == 4
    for invalid in (0, -1):
        with pytest.raises(ValueError, match="max_workspaces must be >= 1"):
            H3TrtllmWorkspaceCache(max_workspaces=invalid)

    runtime = H3AttentionRuntime()
    thop_cache = runtime.get_resource(
        H3TrtllmWorkspaceCache,
        factory=lambda: H3TrtllmWorkspaceCache(max_workspaces=2),
    )
    assert runtime.find_resource(H3TrtllmWorkspaceCache) is thop_cache
    assert runtime.find_resource(H3CudnnCache) is None

    w1 = thop_cache.get(torch.device("cpu"), 1, 64)
    w1.scratch = torch.zeros(4)
    w2 = thop_cache.get(torch.device("cpu"), 1, 128)
    w2.scratch = torch.zeros(4)
    # Touch w1 so w2 becomes LRU.
    assert thop_cache.get(torch.device("cpu"), 1, 64) is w1
    w3 = thop_cache.get(torch.device("cpu"), 1, 256)
    w3.scratch = torch.zeros(4)
    assert list(thop_cache.workspaces.keys()) == [
        (torch.device("cpu"), 1, 64),
        (torch.device("cpu"), 1, 256),
    ]
    assert w2.scratch is None
    assert w1.scratch is not None and w3.scratch is not None

    scale = torch.ones(1)
    cudnn_cache = runtime.get_resource(H3CudnnCache)
    bf16_runtime = runtime.scoped("bf16")
    cudnn_bf16_cache = bf16_runtime.get_resource(H3CudnnCache)
    assert cudnn_bf16_cache is runtime.find_resource(H3CudnnCache, scope="bf16")
    assert cudnn_bf16_cache is not cudnn_cache
    cudnn_cache.graphs[("k",)] = object()
    cudnn_cache.softmax_scales[torch.device("cpu")] = (scale, scale, scale)
    cudnn_bf16_cache.graphs[("bf16",)] = object()
    flashinfer_cache = runtime.get_resource(H3FlashInferCache)
    flashinfer_cache.state["v2_flashinfer_plans"] = {("k",): object()}
    routed_cache = runtime.get_resource(H3PrimsRoutedPlanCache)
    routed_cache.plans[("k",)] = object()
    dense_cache = runtime.get_resource(H3PrimsDensePlanCache)
    dense_cache.plans[("k",)] = object()
    assert not hasattr(runtime, "denoise_step")
    runtime.cleanup()

    assert w1.scratch is None and w3.scratch is None
    assert not thop_cache.workspaces
    assert not cudnn_cache.graphs
    assert not cudnn_cache.softmax_scales
    assert not cudnn_bf16_cache.graphs
    assert not flashinfer_cache.state
    assert not routed_cache.plans
    assert not dense_cache.plans

    # Registered resources stay attached in place across sleep/wake cycles so subsequent cleanups
    # release newly populated buffers as well.
    w_wake = thop_cache.get(torch.device("cpu"), 1, 64)
    w_wake.scratch = torch.zeros(4)
    cudnn_cache.graphs[("wake",)] = object()
    runtime.cleanup()
    assert w_wake.scratch is None
    assert not thop_cache.workspaces
    assert not cudnn_cache.graphs

    # H3PrimsDensePlanCache, H3PrimsRoutedPlanCache, H3CudnnCache, and H3FlashInferCache
    # validate positive capacities and enforce bounded LRU eviction just like H3TrtllmWorkspaceCache.
    for cache_cls, kwarg in (
        (H3PrimsDensePlanCache, "max_plans"),
        (H3PrimsRoutedPlanCache, "max_plans"),
        (H3CudnnCache, "max_graphs"),
        (H3FlashInferCache, "max_plans"),
    ):
        for invalid in (0, -1):
            with pytest.raises(ValueError, match=f"{kwarg} must be >= 1"):
                cache_cls(**{kwarg: invalid})
        cap1 = cache_cls(**{kwarg: 1})
        mapping: dict[tuple[object, ...], object]
        if isinstance(cap1, H3FlashInferCache):
            mapping = cap1.state.setdefault("v2_flashinfer_plans", {})
        elif isinstance(cap1, H3CudnnCache):
            mapping = cap1.graphs
        else:
            mapping = cap1.plans
        mapping[("k1",)] = 1
        mapping[("k2",)] = 2
        assert list(mapping.keys()) == [("k2",)]

    bounded_dense = H3PrimsDensePlanCache(max_plans=2)
    bounded_dense.plans[("a",)] = 1
    bounded_dense.plans[("b",)] = 2
    assert bounded_dense.plans[("a",)] == 1  # refresh ("a",) so ("b",) is LRU
    bounded_dense.plans[("c",)] = 3
    assert list(bounded_dense.plans.keys()) == [("a",), ("c",)]

    bounded_routed = H3PrimsRoutedPlanCache(max_plans=2)
    bounded_routed.plans[("x",)] = 1
    bounded_routed.plans[("y",)] = 2
    assert bounded_routed.plans.get(("x",)) == 1
    bounded_routed.plans[("z",)] = 3
    assert list(bounded_routed.plans.keys()) == [("x",), ("z",)]

    bounded_cudnn = H3CudnnCache(max_graphs=2)
    bounded_cudnn.graphs[("g1",)] = 1
    bounded_cudnn.graphs[("g2",)] = 2
    assert bounded_cudnn.graphs[("g1",)] == 1
    bounded_cudnn.graphs[("g3",)] = 3
    assert list(bounded_cudnn.graphs.keys()) == [("g1",), ("g3",)]

    bounded_fi = H3FlashInferCache(max_plans=2)
    fi_plans = bounded_fi.state.setdefault("v2_flashinfer_plans", {})
    fi_plans[("p1",)] = 1
    fi_plans[("p2",)] = 2
    assert fi_plans.get(("p1",)) == 1
    fi_plans[("p3",)] = 3
    assert list(fi_plans.keys()) == [("p1",), ("p3",)]
    bounded_fi.cleanup()
    assert not bounded_fi.state
    # After cleanup(), setdefault() re-creates a bounded LRU sub-cache.
    fi_plans_after = bounded_fi.state.setdefault("v2_flashinfer_plans", {})
    for idx in range(4):
        fi_plans_after[(idx,)] = idx
    assert list(fi_plans_after.keys()) == [(2,), (3,)]

    # Entries accessed during CUDA graph capture are pinned against eager LRU eviction
    # and released only on cleanup().
    pinned_fi = H3FlashInferCache(max_plans=2)
    pinned_plans = pinned_fi.state.setdefault("v2_flashinfer_plans", {})
    pinned_plans[("captured",)] = "graph_wrapper"
    with patch.object(type(pinned_plans), "_is_capturing", staticmethod(lambda: True)):
        assert pinned_plans.get(("captured",)) == "graph_wrapper"
    pinned_plans[("eager1",)] = 1
    pinned_plans[("eager2",)] = 2
    pinned_plans[("eager3",)] = 3
    assert ("captured",) in pinned_plans
    assert ("eager1",) not in pinned_plans
    assert ("eager2",) in pinned_plans and ("eager3",) in pinned_plans
    pinned_fi.cleanup()
    assert not pinned_fi.state


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "backend,expected_cls,expected_resource_cls",
    [
        ("CUDNN", H3CudnnAttention, H3CudnnCache),
        ("FLASHINFER", H3FlashInferAttention, H3FlashInferCache),
        ("TRTLLM", H3TrtllmContextAttention, H3TrtllmWorkspaceCache),
        ("VANILLA", H3VanillaAttention, None),
    ],
)
def test_h3_attention_adapters_share_runtime_without_mutating_config(
    backend: str, expected_cls: type, expected_resource_cls: type | None
) -> None:
    runtime = H3AttentionRuntime()
    cfg = DiffusionModelConfig(
        attention=AttentionConfig(backend=backend),
        attention_metadata_state=None,
    )
    adapter0 = create_h3_attention(
        cfg,
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="attn",
        runtime=runtime,
    )
    adapter1 = create_h3_attention(
        cfg,
        num_heads=2,
        head_dim=128,
        layer_idx=1,
        module_name="attn",
        runtime=runtime,
    )
    assert isinstance(adapter0, expected_cls)
    assert isinstance(adapter1, expected_cls)
    assert cfg.attention_metadata_state is None
    if expected_resource_cls is None:
        for res_cls in (H3CudnnCache, H3FlashInferCache, H3TrtllmWorkspaceCache):
            assert runtime.find_resource(res_cls) is None
    else:
        assert adapter0.runtime is runtime
        assert adapter1.runtime is runtime
        active = runtime.find_resource(expected_resource_cls)
        assert active is not None
        for other_cls in (H3CudnnCache, H3FlashInferCache, H3TrtllmWorkspaceCache):
            if other_cls is not expected_resource_cls:
                assert runtime.find_resource(other_cls) is None


@pytest.mark.cpu_only
def test_h3_ulysses_attention_delegates_stream_to_runtime_and_releases_on_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weakref

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components import (
        ulysses_attention,
    )

    class _DummyStream:
        def __init__(self, device: int) -> None:
            self.device = device

    created: list[_DummyStream] = []

    def _make_stream(*, device: int) -> _DummyStream:
        stream = _DummyStream(device)
        created.append(stream)
        return stream

    monkeypatch.setattr(ulysses_attention.dist, "get_world_size", lambda _group: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", _make_stream)

    boxed = object()
    group = SimpleNamespace(boxed=lambda: boxed)
    vgm = SimpleNamespace(ulysses_size=2, ulysses_group=group)
    config = DiffusionModelConfig(
        parallel=vg_args.ParallelConfig(ulysses_size=2, async_ulysses=True)
    )
    inner = SimpleNamespace(heads_first=False)
    runtime = H3AttentionRuntime()

    wrapped = ulysses_attention.wrap_parallel_attention(
        inner, visual_gen_mapping=vgm, async_ulysses=True, config=config, runtime=runtime
    )
    assert isinstance(wrapped, ulysses_attention.H3UlyssesAttention)
    assert wrapped._boxed_group is boxed
    assert wrapped._stream is None
    assert runtime.find_resource(ulysses_attention.H3UlyssesStreamPool) is None
    assert created == []

    stream = wrapped._get_stream()
    pool = runtime.find_resource(ulysses_attention.H3UlyssesStreamPool)
    assert pool is not None
    assert stream is pool.streams[0]
    assert wrapped._get_stream() is stream
    assert len(created) == 1

    stream_ref = weakref.ref(stream)
    del stream
    created.clear()
    runtime.cleanup()
    assert not pool.streams
    assert stream_ref() is None

    recreated = wrapped._get_stream()
    assert recreated is pool.streams[0]
    assert len(created) == 1
    runtime.cleanup()
    assert not pool.streams

    standalone = ulysses_attention.wrap_parallel_attention(
        inner, visual_gen_mapping=vgm, async_ulysses=True, config=config, runtime=None
    )
    assert isinstance(standalone, ulysses_attention.H3UlyssesAttention)
    assert standalone._stream is created[-1]
    assert standalone._get_stream() is created[-1]


@pytest.mark.cpu_only
def test_h3_scheduled_sparse_attention_forwards_step_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        prims_dense as prims_dense_module,
    )

    monkeypatch.setattr(vg_args, "get_sm_version", lambda: 100)
    assert takes_step_context(
        AttentionConfig(
            backend="TRTLLM",
            quant_attention_config=VCQuantAttentionConfig(
                qk_dtype="bf16", v_dtype="fp8", ignore_steps=[0]
            ),
        )
    )
    assert takes_step_context(
        AttentionConfig(
            backend="CUDNN",
            quant_attention_config=QuantAttentionConfig(
                qk_dtype="fp8", v_dtype="fp8", ignore_steps=[0]
            ),
        )
    )
    assert not takes_step_context(AttentionConfig(backend="VANILLA"))

    scheduled_seen: list[tuple[str, H3StepContext | None]] = []

    class _StubDense:
        heads_first = False
        accepted_inputs = frozenset({"step_context"})
        num_heads = 1
        head_dim = 64

        def support_fused_qkv(self) -> bool:
            return False

        def forward(self, q, k, v, *, step_context=None, **_kwargs):
            scheduled_seen.append(("dense", step_context))
            return q

    class _StubSparse:
        heads_first = False
        accepted_inputs = frozenset()
        num_heads = 1
        head_dim = 64

        def support_fused_qkv(self) -> bool:
            return False

        def forward(self, q, k, v, **_kwargs):
            scheduled_seen.append(("sparse", None))
            return q

    scheduled = H3ScheduledSparseAttention(
        dense=_StubDense(),  # type: ignore[arg-type]
        sparse=_StubSparse(),  # type: ignore[arg-type]
        disabled_until_timestep=0.5,
    )
    assert "step_context" in scheduled.accepted_inputs
    q_stub = torch.zeros(1, 2, 1, 64, dtype=torch.bfloat16)
    ctx_dense = H3StepContext(denoise_step=(0, 10))
    ctx_sparse = H3StepContext(denoise_step=(6, 10))
    scheduled.forward(q_stub, q_stub, q_stub, timestep=0.8, step_context=ctx_dense)
    scheduled.forward(q_stub, q_stub, q_stub, timestep=0.2, step_context=ctx_sparse)
    assert scheduled_seen == [("dense", ctx_dense), ("sparse", None)]
    assert prims_dense_module.vc_smooth_phase(ctx_dense.denoise_step) == 3


def _gpus(monkeypatch, capabilities, current=0):
    """A host whose GPU ``i`` has ``capabilities[i]``; returns the devices each capability query named."""
    queried = []

    def capability(device=None):
        index = torch.device(device).index if device is not None else None
        index = current if index is None else index
        queried.append(index)
        return capabilities[index]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    return queried


class _FakeDeviceTensor:
    """A BF16 CUDA tensor on one GPU, for the adapter's per-device request."""

    is_cuda = True
    dtype = torch.bfloat16

    def __init__(self, index: int) -> None:
        self.device = torch.device("cuda", index)

    def to(self, dtype: torch.dtype) -> "_FakeDeviceTensor":
        return self


def _calls_ask_for(monkeypatch, adapter, q, expected):
    """All three FA4 entry points of ``adapter`` pass ``two_cta=expected`` for input ``q``."""
    op = Mock()
    monkeypatch.setattr(fa4, "flash_attention_4", op)
    between = Mock()
    op.return_value = (q, None)
    adapter.forward(q, q, q)
    adapter.forward_last_head_apart(q, q, q, between=between)
    adapter.last_head_apart_decline(q, q)
    op.assert_called_once_with(
        q, q, q, softmax_scale=adapter.scale, seqused_k=None, two_cta=expected
    )
    op.last_head_apart.assert_called_once_with(
        q, q, q, softmax_scale=adapter.scale, between=between, seqused_k=None, two_cta=expected
    )
    op.last_head_apart_decline.assert_called_once_with(q, q, two_cta=expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "device, index, expected",
    [
        ("cuda:1", 1, True),
        ("cuda:0", 0, False),
        ("cuda", 1, True),
        (None, 1, True),
        ("cpu", None, False),
    ],
)
def test_h3_fa4_resolves_2cta_for_its_configured_device_at_build(
    monkeypatch, device, index, expected
):
    """GPU 0 is SM100, GPU 1 SM107 and current: calls on the configured device never query the GPU."""
    queried = _gpus(monkeypatch, {0: (10, 0), 1: (10, 7)}, current=1)
    monkeypatch.setattr(fa4.flash_attention_4, "two_cta_forward_available", lambda: True)
    config = None if device is None else types.SimpleNamespace(device=device)
    adapter = h3_fa4.H3FA4Attention.build(
        config, num_heads=2, head_dim=64, layer_idx=0, module_name="attention"
    )
    at_build = list(queried)
    q = (
        torch.zeros(1, 2, 2, 64, dtype=torch.bfloat16)
        if index is None
        else _FakeDeviceTensor(index)
    )
    for _ in range(2):
        _calls_ask_for(monkeypatch, adapter, q, expected)
    assert queried == at_build


@pytest.mark.cpu_only
@pytest.mark.parametrize("built", [True, False], ids=["build", "direct"])
def test_h3_fa4_asks_for_2cta_on_the_device_of_each_input(monkeypatch, built):
    """One adapter fed SM100, SM107 and CPU inputs: each input's device decides, resolved once each."""
    queried = _gpus(monkeypatch, {0: (10, 0), 1: (10, 7)})
    monkeypatch.setattr(fa4.flash_attention_4, "two_cta_forward_available", lambda: True)
    if built:
        adapter = h3_fa4.H3FA4Attention.build(
            None, num_heads=2, head_dim=64, layer_idx=0, module_name="attention"
        )
    else:
        adapter = h3_fa4.H3FA4Attention(num_heads=2, head_dim=64)
    cpu = torch.zeros(1, 2, 2, 64, dtype=torch.bfloat16)
    for _ in range(2):
        for q, expected in (
            (_FakeDeviceTensor(0), False),
            (_FakeDeviceTensor(1), True),
            (cpu, False),
        ):
            _calls_ask_for(monkeypatch, adapter, q, expected)
    assert sorted(queried) == [0, 1]


@pytest.mark.cpu_only
@pytest.mark.parametrize("available", [True, False])
def test_h3_fa4_says_at_load_whether_fa4_can_lift_2cta(monkeypatch, available):
    """On SM107 the adapter still asks for 2-CTA, and warns once when the installed FA4 cannot lift it."""
    _gpus(monkeypatch, {0: (10, 7)})
    monkeypatch.setattr(fa4.flash_attention_4, "two_cta_forward_available", lambda: available)
    log = Mock()
    monkeypatch.setattr(h3_fa4, "logger", log)
    adapter = h3_fa4.H3FA4Attention.build(
        None, num_heads=2, head_dim=64, layer_idx=0, module_name="attention"
    )
    assert adapter._two_cta(_FakeDeviceTensor(0)) is True
    said, silent = (
        (log.info_once, log.warning_once) if available else (log.warning_once, log.info_once)
    )
    said.assert_called_once()
    silent.assert_not_called()
