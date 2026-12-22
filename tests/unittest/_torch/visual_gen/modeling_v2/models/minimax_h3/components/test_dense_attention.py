# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import types
from unittest.mock import Mock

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
    H3FA4Attention,
    H3FlashInferAttention,
    H3FlashInferCache,
    H3PaddingDelivery,
    H3PrimsDenseAttention,
    H3PrimsDensePlanCache,
    H3PrimsRoutedAttention,
    H3PrimsRoutedPlanCache,
    H3ScheduledSparseAttention,
    H3SkipSoftmax,
    H3SolAttention,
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
            KeyPadding.NONE,
            H3PaddingDelivery.NONE,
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
        elif backend == "TRTLLM":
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
def test_h3_cutedsl_sol_forward_switches_across_cutoff(monkeypatch):
    sol = SolAttentionConfig(tau=0.5, thresh_type="exact", disabled_until_timestep=0.6)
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
    assert isinstance(attn.dense, H3CuteFMHAAttention)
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

    context = H3TrtllmContextAttention(num_heads=2, head_dim=128, attention_metadata_state={})
    dense = H3PrimsDenseAttention(
        num_heads=2,
        head_dim=128,
        recipe=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
        attention_metadata_state={},
    )
    vanilla = H3VanillaAttention(num_heads=2, head_dim=128)
    block_sparse = H3BlockSparseAttention(num_heads=2, head_dim=128)

    # Layer-boundary filter strips broadcast context and rejects undeclared active inputs.
    assert filter_adapter_inputs(
        vanilla,
        {"key_padding_mask": mask, "timestep": torch.tensor([0.5]), "discard_padded_queries": True},
    ) == {"key_padding_mask": mask}
    assert filter_adapter_inputs(
        context, {"valid_seq_len": 4, "discard_padded_queries": True, "timestep": 0.5}
    ) == {"valid_seq_len": 4, "discard_padded_queries": True}
    assert filter_adapter_inputs(block_sparse, {"routes": routes, "timestep": 0.5}) == {
        "routes": routes
    }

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
    if backend in ("CUTEDSL", "CUDNN"):
        with pytest.raises(NotImplementedError, match="unpadded"):
            attention.forward(q, k, v, key_padding_mask=mask)
        mask = None
    q_hnd, k_hnd, v_hnd = (x.transpose(1, 2) for x in (q, k, v))
    expected = F.scaled_dot_product_attention(
        q_hnd.double(),
        k_hnd.double(),
        v_hnd.double(),
        attn_mask=mask[:, None, None, :] if mask is not None else None,
    )
    if backend == "VANILLA":
        actual = attention.forward(q_hnd, k_hnd, v_hnd, key_padding_mask=mask)
    else:
        actual = attention.forward(q, k, v, key_padding_mask=mask).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)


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
    cudnn_bf16_cache = runtime.get_resource(H3CudnnCache, scope="bf16")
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
    runtime.denoise_step = (2, 10)
    runtime.cleanup()

    assert w1.scratch is None and w3.scratch is None
    assert not thop_cache.workspaces
    assert not cudnn_cache.graphs
    assert not cudnn_cache.softmax_scales
    assert not cudnn_bf16_cache.graphs
    assert not flashinfer_cache.state
    assert not routed_cache.plans
    assert not dense_cache.plans
    assert runtime.denoise_step is None

    # Registered resources stay attached in place across sleep/wake cycles so subsequent cleanups
    # release newly populated buffers as well.
    w_wake = thop_cache.get(torch.device("cpu"), 1, 64)
    w_wake.scratch = torch.zeros(4)
    cudnn_cache.graphs[("wake",)] = object()
    runtime.cleanup()
    assert w_wake.scratch is None
    assert not thop_cache.workspaces
    assert not cudnn_cache.graphs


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
def test_h3_pipeline_owns_shared_attention_runtime_and_cleans_up_in_order() -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.fasth3.pipeline import (
        FastH3Pipeline,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
        MiniMaxH3Pipeline,
    )
    from tensorrt_llm.models.modeling_utils import QuantAlgo
    from tensorrt_llm.visual_gen.args import LinearQuantConfig
    from tensorrt_llm.visual_gen.sparse_attention import VideoSparseAttentionConfig

    pretrained = SimpleNamespace(
        num_attention_heads=2,
        attention_head_dim=128,
        hidden_size=256,
        num_layers=2,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=2,
        audio_in_channels=3,
        patch_size=(1, 1, 1),
        text_dim=5,
        freq_dim=8,
        time_embed_hidden_dim=12,
        time_embed_dim=6,
        rope_freq_dim=16,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
    )
    quant_cfg = LinearQuantConfig(quant_algo=QuantAlgo.FP8, ignore_steps=[0])
    model_cfg = DiffusionModelConfig(
        pretrained_config=pretrained,
        attention=AttentionConfig(backend="CUDNN"),
        quant_config=quant_cfg,
        dynamic_weight_quant=True,
        attention_metadata_state=None,
        skip_create_weights_in_init=True,
    )
    pipeline_cfg = DiffusionPipelineConfig(
        model_configs={"transformer": model_cfg},
        attention=model_cfg.attention,
        quant_config=quant_cfg,
        dynamic_weight_quant=True,
        device="cpu",
        skip_create_weights_in_init=True,
    )
    pipeline = MiniMaxH3Pipeline(pipeline_cfg)
    assert model_cfg.attention_metadata_state is None
    variants = [model for _, model in pipeline.transformer_quant_models()]
    assert len(variants) == 2
    for variant in variants:
        assert variant.attention_runtime is pipeline.attention_runtime
        assert (
            variant.token_refiner.refiner_blocks[0].attn.attn.runtime is pipeline.attention_runtime
        )
        assert variant.transformer_blocks[0].attn.attn.runtime is pipeline.attention_runtime
        assert variant.transformer_blocks[1].attn.attn.runtime is pipeline.attention_runtime

    fasth3_model_cfg = DiffusionModelConfig(
        pretrained_config=pretrained,
        attention=AttentionConfig(
            backend="CUTEDSL", sparse_attention_config=VideoSparseAttentionConfig()
        ),
        attention_metadata_state=None,
        skip_create_weights_in_init=True,
    )
    fasth3_cfg = DiffusionPipelineConfig(
        model_configs={"transformer": fasth3_model_cfg},
        attention=fasth3_model_cfg.attention,
        device="cpu",
        skip_create_weights_in_init=True,
    )
    fasth3_pipeline = FastH3Pipeline(fasth3_cfg)
    assert fasth3_pipeline.transformer is not None
    assert fasth3_pipeline.transformer.attention_runtime is fasth3_pipeline.attention_runtime

    pipeline._publish_denoise_step((2, 10))
    assert pipeline.attention_runtime.denoise_step == (2, 10)
    cudnn_cache = pipeline.attention_runtime.find_resource(H3CudnnCache)
    assert cudnn_cache is not None
    assert pipeline.attention_runtime.find_resource(H3TrtllmWorkspaceCache) is None
    assert pipeline.attention_runtime.find_resource(H3FlashInferCache) is None
    cudnn_cache.graphs[("k",)] = object()
    pipeline._sleep_manager = SimpleNamespace(
        sleep=lambda *, on_drained=None: on_drained() if on_drained is not None else None
    )
    pipeline._check_sleep_world_size = lambda: None
    pipeline.sleep()
    assert not cudnn_cache.graphs
    assert pipeline.attention_runtime.denoise_step is None

    events: list[str] = []
    orig_runtime_cleanup = pipeline.attention_runtime.cleanup

    def _record_runtime_cleanup() -> None:
        events.append("attention_runtime")
        orig_runtime_cleanup()

    pipeline.attention_runtime.cleanup = _record_runtime_cleanup
    thop_cache = pipeline.attention_runtime.get_resource(H3TrtllmWorkspaceCache)
    w_tmp = thop_cache.get(torch.device("cpu"), 1, 32)
    w_tmp.scratch = torch.zeros(4)
    pipeline._profiler = SimpleNamespace(close_window=lambda: events.append("profiler"))
    pipeline.offloader = SimpleNamespace(cleanup=lambda: events.append("offloader"))
    pipeline._cuda_graph_runners = {
        "transformer": SimpleNamespace(
            _get_pool=lambda: None, clear=lambda: events.append("cuda_graphs")
        )
    }
    pipeline.cleanup()
    assert w_tmp.scratch is None
    assert not thop_cache.workspaces
    assert events == ["profiler", "offloader", "cuda_graphs", "attention_runtime"]


@pytest.mark.cpu_only
def test_h3_pipeline_cleanup_releases_async_ulysses_group_after_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
        MiniMaxH3Pipeline,
    )

    events: list[str] = []
    boxed_group = object()
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._device = torch.device("cuda", 0)
    pipeline._profiler = SimpleNamespace(close_window=lambda: events.append("profiler"))
    pipeline.offloader = SimpleNamespace(cleanup=lambda: events.append("offloader"))
    pipeline._cuda_graph_runners = {}
    pipeline._ulysses_ce_context = None
    pipeline.attention_runtime = H3AttentionRuntime()
    pipeline.transformer = None
    pipeline.pipeline_config = SimpleNamespace(
        visual_gen_mapping=SimpleNamespace(
            ulysses_size=2,
            ulysses_group=SimpleNamespace(boxed=lambda: boxed_group),
        ),
        parallel=SimpleNamespace(async_ulysses=True),
    )

    released: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: events.append("sync"))
    monkeypatch.setattr(
        torch.ops.trtllm,
        "ulysses_a2a_async_release",
        lambda pg: (events.append("release"), released.append(pg)),
        raising=False,
    )

    pipeline.cleanup()
    assert released == [boxed_group]
    assert events.index("sync") < events.index("release")


@pytest.mark.cpu_only
def test_h3_ulysses_attention_delegates_stream_to_runtime_and_releases_on_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weakref
    from types import SimpleNamespace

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
def test_h3_sleep_drains_active_generation_before_releasing_attention_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from contextlib import nullcontext

    from tensorrt_llm._torch.visual_gen import sleep as sleep_mod
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_pipeline.pipeline import (
        MiniMaxH3Pipeline,
    )

    monkeypatch.setattr(sleep_mod.torch.cuda, "device", lambda _d: nullcontext())
    monkeypatch.setattr(sleep_mod.torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(sleep_mod.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(sleep_mod.virtual_memory, "scope", lambda _tag, _mode: nullcontext())
    monkeypatch.setattr(sleep_mod.virtual_memory, "release_with_tag", lambda _tag: 1)

    manager = sleep_mod.PipelineSleepManager("CPU", torch.device("cpu"))
    with manager.loading():
        pass
    runtime = H3AttentionRuntime()
    thop_cache = runtime.get_resource(H3TrtllmWorkspaceCache)
    workspace = thop_cache.get(torch.device("cpu"), 1, 64)
    workspace.scratch = torch.zeros(4)

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.attention_runtime = runtime
    pipeline.transformer = None
    pipeline._sleep_manager = manager
    pipeline._check_sleep_world_size = lambda: None

    workspace_acquired = threading.Event()
    allow_forward_finish = threading.Event()
    errors: list[BaseException] = []

    def active_generation() -> None:
        try:
            with manager.generation():
                ws = thop_cache.get(torch.device("cpu"), 1, 64)
                workspace_acquired.set()
                assert allow_forward_finish.wait(timeout=5.0)
                assert ws.scratch is not None
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            errors.append(exc)

    def run_sleep() -> None:
        try:
            pipeline.sleep()
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            errors.append(exc)

    gen_thread = threading.Thread(target=active_generation)
    gen_thread.start()
    assert workspace_acquired.wait(timeout=5.0)

    sleep_thread = threading.Thread(target=run_sleep)
    sleep_thread.start()
    with manager._condition:
        assert manager._condition.wait_for(lambda: manager._state == "sleeping", timeout=5.0)
    assert workspace.scratch is not None
    with pytest.raises(RuntimeError, match="sleeping"):
        manager.ensure_awake()

    allow_forward_finish.set()
    gen_thread.join(timeout=5.0)
    sleep_thread.join(timeout=5.0)
    assert not gen_thread.is_alive()
    assert not sleep_thread.is_alive()
    assert not errors
    assert pipeline.is_sleeping
    assert workspace.scratch is None
    assert not thop_cache.workspaces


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
