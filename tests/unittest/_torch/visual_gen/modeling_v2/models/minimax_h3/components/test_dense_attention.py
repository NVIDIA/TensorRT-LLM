# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import patch

import pydantic
import pytest
import torch
from torch.nn import functional as F

import tensorrt_llm.visual_gen.args as vg_args
from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.visual_gen.config import (
    DiffusionModelConfig,
    create_attention_metadata_state,
)
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_keys_scope
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import KeyPadding
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    PADDED_ATTENTION,
    H3BlockSparseAttention,
    H3CudnnAttention,
    H3CuteFMHAAttention,
    H3DeCoAttention,
    H3DeCoUnquantizedAttention,
    H3FA4Attention,
    H3FlashInferAttention,
    H3PaddingDelivery,
    H3PrimsDenseAttention,
    H3PrimsRoutedAttention,
    H3ScheduledQuantAttention,
    H3ScheduledSparseAttention,
    H3SkipSoftmax,
    H3SolAttention,
    H3TrtllmContextAttention,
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
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.transformer import (
    MiniMaxH3Transformer3DModel,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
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
    bf16_sol = create_h3_attention(
        _cpu_model_config(
            AttentionConfig.model_construct(backend="TRTLLM", sparse_attention_config=sol)
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="attn",
    )
    assert isinstance(bf16_sol, H3ScheduledSparseAttention)
    assert isinstance(bf16_sol.dense, H3TrtllmContextAttention)
    assert isinstance(bf16_sol.sparse, H3PrimsRoutedAttention)

    fp8 = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")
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
    )
    assert isinstance(fp8_sol, H3ScheduledSparseAttention)
    assert isinstance(fp8_sol.dense, H3PrimsDenseAttention)
    assert isinstance(fp8_sol.sparse, H3PrimsRoutedAttention)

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
    )
    assert isinstance(dense_only_sol, H3PrimsDenseAttention)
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

    # Layer-level ignore selects the unquantized counterpart with isolated BF16 state.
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
        cfg = DiffusionModelConfig(
            component_name="transformer",
            attention=AttentionConfig(backend=backend, quant_attention_config=recipe),
            attention_metadata_state=create_attention_metadata_state(),
        )
        cfg_state = cfg.attention_metadata_state
        assert cfg_state is not None
        ignored = create_h3_attention(
            cfg,
            num_heads=2,
            head_dim=128,
            layer_idx=0,
            module_name="transformer_blocks.0.attn",
        )
        assert isinstance(ignored, expected_cls)
        if isinstance(ignored, H3TrtllmContextAttention):
            assert ignored.metadata_state is cfg_state["bf16_attention_metadata_state"]
            assert ignored.recipe is None
        elif isinstance(ignored, H3FlashInferAttention):
            assert ignored.runner._cache is cfg_state["bf16_attention_metadata_state"]
            assert ignored.recipe is None
        elif isinstance(ignored, H3CudnnAttention):
            bf16_state = cfg_state["bf16_attention_metadata_state"]
            assert ignored.runner._graphs is bf16_state["h3_cudnn_graphs"]
            assert ignored.runner._scales is bf16_state["h3_cudnn_softmax_scales"]
            assert ignored.recipe is None
        elif isinstance(ignored, H3CuteFMHAAttention):
            assert ignored.recipe is None

    # ignore_steps requires attention_metadata_state without mutating config.
    deco_step_recipe = DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8", ignore_steps=[0])
    no_state_cfg = DiffusionModelConfig(
        component_name="transformer",
        attention=AttentionConfig(backend="CUTEDSL", quant_attention_config=deco_step_recipe),
        attention_metadata_state=None,
    )
    with pytest.raises(ValueError, match="attention_metadata_state is required"):
        create_h3_attention(
            no_state_cfg,
            num_heads=2,
            head_dim=128,
            layer_idx=0,
            module_name="transformer_blocks.0.attn",
        )
    assert no_state_cfg.attention_metadata_state is None

    # DeCo ignore_steps switches via H3ScheduledQuantAttention; H3DeCoUnquantizedAttention handles
    # both unpadded and padded calls on SM120 / non-CuTe-FMHA hosts without calling run_cute_fmha.
    deco_cfg = DiffusionModelConfig(
        component_name="transformer",
        attention=AttentionConfig(backend="CUTEDSL", quant_attention_config=deco_step_recipe),
        attention_metadata_state=create_attention_metadata_state(),
    )
    state = deco_cfg.attention_metadata_state
    assert state is not None
    scheduled = create_h3_attention(
        deco_cfg,
        num_heads=2,
        head_dim=128,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert isinstance(scheduled, H3ScheduledQuantAttention)
    assert isinstance(scheduled.quantized, H3DeCoAttention)
    assert isinstance(scheduled.unquantized, H3DeCoUnquantizedAttention)
    assert scheduled.active_adapter is scheduled.quantized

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

    state["attention_quant_ignored"] = True
    assert scheduled.active_adapter is scheduled.unquantized
    unpadded_out = scheduled.forward(q, k, v, batch_size=1, seq_len=8, token_tags=tags)
    unpadded_ref = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    torch.testing.assert_close(unpadded_out, unpadded_ref, rtol=1e-2, atol=1e-2)

    padded_out = scheduled.forward(
        q, k, v_padded, batch_size=1, seq_len=8, key_padding_mask=mask, token_tags=tags
    )
    assert torch.isfinite(padded_out).all()
    assert torch.equal(padded_out[:, 5:], torch.zeros_like(padded_out[:, 5:]))
    padded_ref = deco_catalog.deco_attention_unquantized(q, k, v_padded, mask)
    torch.testing.assert_close(padded_out, padded_ref, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_h3_cudnn_ignore_shares_caches_without_mutating_model_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vg_args, "get_sm_version", lambda: 100)
    pretrained_config = SimpleNamespace(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=3,
        num_refiner_layers=1,
        ffn_dim=32,
        in_channels=2,
        audio_in_channels=3,
        patch_size=(1, 1, 1),
        text_dim=5,
        freq_dim=8,
        time_embed_hidden_dim=12,
        time_embed_dim=6,
        rope_freq_dim=1,
        rope_theta=10000.0,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
    )
    model_config = DiffusionModelConfig(
        component_name="transformer",
        pretrained_config=pretrained_config,
        quant_config=QuantConfig(),
        mapping=Mapping(),
        attention=AttentionConfig(
            backend="CUDNN",
            quant_attention_config=QuantAttentionConfig(
                qk_dtype="fp8",
                v_dtype="fp8",
                ignore=["token_refiner.*", "transformer_blocks.0.attn"],
            ),
        ),
        attention_metadata_state=None,
    )
    model = MiniMaxH3Transformer3DModel(model_config)
    assert model_config.attention_metadata_state is None

    refiner_attn = model.token_refiner.refiner_blocks[0].attn.attn
    block0_attn = model.transformer_blocks[0].attn.attn
    block1_attn = model.transformer_blocks[1].attn.attn
    block2_attn = model.transformer_blocks[2].attn.attn
    assert isinstance(refiner_attn, H3CudnnAttention) and refiner_attn.recipe is None
    assert isinstance(block0_attn, H3CudnnAttention) and block0_attn.recipe is None
    assert isinstance(block1_attn, H3CudnnAttention) and block1_attn.recipe is not None
    assert isinstance(block2_attn, H3CudnnAttention) and block2_attn.recipe is not None

    assert refiner_attn.runner._graphs is block0_attn.runner._graphs
    assert refiner_attn.runner._scales is block0_attn.runner._scales
    assert block1_attn.runner._graphs is block2_attn.runner._graphs
    assert block1_attn.runner._scales is block2_attn.runner._scales
    assert refiner_attn.runner._graphs is not block1_attn.runner._graphs
    assert refiner_attn.runner._scales is not block1_attn.runner._scales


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
        attention_metadata_state=create_attention_metadata_state(),
    )
    state = config.attention_metadata_state
    assert state is not None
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

    # Excluded step runs BF16 attention (CuTe FMHA on SM100/SM103, SDPA on SM120).
    state["attention_quant_ignored"] = True
    with patch.object(kernels, "prepare", wraps=kernels.prepare) as prepare_ignored:
        ignored_out = layer.forward(q, k, v, batch_size=1, seq_len=DECO_MIN_SEQ_LEN)
    assert prepare_ignored.call_count == 0
    assert torch.isfinite(ignored_out).all()
    torch.testing.assert_close(ignored_out.float(), ref.float(), rtol=2e-2, atol=2e-2)

    # Active step runs the real DeCo kernel and tracks the reference.
    state["attention_quant_ignored"] = False
    with patch.object(kernels, "prepare", wraps=kernels.prepare) as prepare_active:
        active_out = layer.forward(q, k, v, batch_size=1, seq_len=DECO_MIN_SEQ_LEN)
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
        attention_metadata_state=create_attention_metadata_state(),
    )
    state = config.attention_metadata_state
    assert state is not None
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

    with (
        patch.object(layer.unquantized, "forward", wraps=layer.unquantized.forward) as unquant_spy,
        patch.object(layer.quantized, "forward", wraps=layer.quantized.forward) as quant_spy,
    ):
        state["attention_quant_ignored"] = True
        ignored_out = layer.forward(q, k, v, batch_size=1, seq_len=seq_len, key_padding_mask=mask)
        assert (unquant_spy.call_count, quant_spy.call_count) == (1, 0)
        assert torch.isfinite(ignored_out).all()
        assert torch.equal(ignored_out[:, valid:], torch.zeros_like(ignored_out[:, valid:]))
        torch.testing.assert_close(
            ignored_out[:, :valid].float(), ref[:, :valid].float(), rtol=2e-2, atol=2e-2
        )

        state["attention_quant_ignored"] = False
        active_out = layer.forward(q, k, v, batch_size=1, seq_len=seq_len, key_padding_mask=mask)
        assert (unquant_spy.call_count, quant_spy.call_count) == (1, 1)
        assert torch.isfinite(active_out).all()
        assert torch.equal(active_out[:, valid:], torch.zeros_like(active_out[:, valid:]))
        torch.testing.assert_close(
            active_out[:, :valid].float(), ref[:, :valid].float(), rtol=2e-2, atol=2e-2
        )


def test_h3_trtllm_sage_ignore_steps_cuda() -> None:
    """Real TRTLLM Sage ignore_steps isolates BF16 metadata state and validates both steps."""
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
    config = DiffusionModelConfig(
        component_name="transformer",
        attention=AttentionConfig(backend="TRTLLM", quant_attention_config=recipe),
        attention_metadata_state=create_attention_metadata_state(),
    )
    state = config.attention_metadata_state
    assert state is not None
    layer = create_h3_attention(
        config,
        num_heads=4,
        head_dim=128,
        layer_idx=0,
        module_name="transformer_blocks.0.attn",
    )
    assert isinstance(layer, H3ScheduledQuantAttention)
    assert isinstance(layer.quantized, H3TrtllmContextAttention)
    assert isinstance(layer.unquantized, H3TrtllmContextAttention)
    assert layer.quantized.metadata_state is state
    assert layer.unquantized.metadata_state is state["bf16_attention_metadata_state"]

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

    state["attention_quant_ignored"] = True
    bf16_out = layer.forward(q, k, v, batch_size=1, seq_len=seq_len)
    assert "h3_thop" in state["bf16_attention_metadata_state"] and "h3_thop" not in state
    assert torch.isfinite(bf16_out).all()
    torch.testing.assert_close(bf16_out.float(), ref.float(), rtol=2e-2, atol=2e-2)

    state["attention_quant_ignored"] = False
    quant_out = layer.forward(q, k, v, batch_size=1, seq_len=seq_len)
    assert "h3_thop" in state
    assert torch.isfinite(quant_out).all()
    rel_err = float((quant_out.float() - ref.float()).norm() / ref.float().norm())
    assert rel_err < 0.15
