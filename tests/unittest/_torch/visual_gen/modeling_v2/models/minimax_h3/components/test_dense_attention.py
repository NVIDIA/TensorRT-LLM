# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.attention.backends.fmha.registry import FMHA_LIBS
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import KeyPadding
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention import (
    H3CudnnAttention,
    H3CuteFMHAAttention,
    H3DeCoAttention,
    H3FA4Attention,
    H3FlashInferAttention,
    H3PrimsDenseAttention,
    H3PrimsRoutedAttention,
    H3SolAttention,
    H3TrtllmContextAttention,
    H3TrtllmSolAttention,
    H3VanillaAttention,
    create_h3_attention,
    h3_attention_classes,
    key_padding,
    resolve_h3_attention_cls,
    takes_token_tags,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention import (
    dispatch as dispatch_module,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention.skip_softmax_threshold import (
    H3SkipSoftmax,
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
    ("config", "expected_cls", "expected_padding", "expected_tags"),
    [
        (AttentionConfig(backend="VANILLA"), H3VanillaAttention, KeyPadding.MASK, False),
        (AttentionConfig(backend="FA4"), H3FA4Attention, KeyPadding.PREFIX, False),
        (AttentionConfig(backend="FLASHINFER"), H3FlashInferAttention, KeyPadding.MASK, False),
        (
            AttentionConfig.model_construct(
                backend="FLASHINFER",
                quant_attention_config=QuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
            ),
            H3FlashInferAttention,
            KeyPadding.NONE,
            False,
        ),
        (AttentionConfig(backend="CUDNN"), H3CudnnAttention, KeyPadding.NONE, False),
        (AttentionConfig(backend="CUTEDSL"), H3CuteFMHAAttention, KeyPadding.NONE, False),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
            ),
            H3CuteFMHAAttention,
            KeyPadding.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0),
            ),
            H3CuteFMHAAttention,
            KeyPadding.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=VideoSparseAttentionConfig(vsa_sparsity=0.8),
            ),
            H3CuteFMHAAttention,
            KeyPadding.NONE,
            False,
        ),
        (
            AttentionConfig(
                backend="CUTEDSL",
                quant_attention_config=DeCoQuantAttentionConfig(qk_dtype="nvfp4", v_dtype="fp8"),
            ),
            H3DeCoAttention,
            KeyPadding.PREFIX,
            True,
        ),
        (
            AttentionConfig.model_construct(
                backend="CUTEDSL",
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3SolAttention,
            KeyPadding.NONE,
            False,
        ),
        (AttentionConfig(backend="TRTLLM"), H3TrtllmContextAttention, KeyPadding.PREFIX, False),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0),
            ),
            H3TrtllmContextAttention,
            KeyPadding.NONE,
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
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=VideoSparseAttentionConfig(vsa_sparsity=0.8),
            ),
            H3PrimsRoutedAttention,
            KeyPadding.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
            ),
            H3PrimsDenseAttention,
            KeyPadding.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=VCQuantAttentionConfig(qk_dtype="bf16", v_dtype="fp8"),
            ),
            H3PrimsDenseAttention,
            KeyPadding.NONE,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3TrtllmSolAttention,
            KeyPadding.PREFIX,
            False,
        ),
        (
            AttentionConfig.model_construct(
                backend="TRTLLM",
                quant_attention_config=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
                sparse_attention_config=SolAttentionConfig(tau=0.5, thresh_type="exact"),
            ),
            H3TrtllmSolAttention,
            KeyPadding.NONE,
            False,
        ),
    ],
)
def test_h3_attention_claims_are_disjoint_and_consistent(
    config, expected_cls, expected_padding, expected_tags
):
    claimants = [cls for cls in h3_attention_classes() if cls.claims(config)]
    assert claimants == [expected_cls]
    assert key_padding(config) is expected_padding
    assert takes_token_tags(config) is expected_tags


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
def test_create_h3_attention_builds_skip_softmax_and_trtllm_sol_delegates(monkeypatch):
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
    assert isinstance(bf16_sol, H3TrtllmSolAttention)
    assert isinstance(bf16_sol._dense, H3TrtllmContextAttention)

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
    assert isinstance(fp8_sol, H3TrtllmSolAttention)
    assert isinstance(fp8_sol._dense, H3PrimsDenseAttention)

    calls: list[tuple[str, object]] = []
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    dense_out = torch.ones(1, 8, 256, dtype=torch.bfloat16)
    routed_out = torch.full((1, 8, 2, 128), 2.0, dtype=torch.bfloat16)
    sentinel_routes = {"q_block_size": 128, "kv_block_size": 128}

    monkeypatch.setattr(
        fp8_sol._dense,
        "forward",
        lambda q_in, k_in, v_in, **kw: (calls.append(("dense", fp8_sol._dense.recipe)), dense_out)[
            1
        ],
    )
    monkeypatch.setattr(
        fp8_sol,
        "_sol_routes",
        lambda q_in, k_in, v_in, ts: None if ts >= 0.6 else sentinel_routes,
    )
    monkeypatch.setattr(
        fp8_sol._routed,
        "_run_routed",
        lambda q_in, k_in, v_in, routes, **kw: (calls.append(("routed", routes)), routed_out)[1],
    )

    out_dense = fp8_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.6)
    out_sparse = fp8_sol.forward(q, k, v, batch_size=1, seq_len=8, timestep=0.5)
    assert torch.equal(out_dense, dense_out)
    assert torch.equal(out_sparse, routed_out.flatten(2))
    assert calls == [("dense", fp8), ("routed", sentinel_routes)]


@pytest.mark.cpu_only
def test_trtllm_sol_skips_dense_delegate_when_not_needed(monkeypatch):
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
    assert isinstance(sol_attn, H3TrtllmSolAttention)
    assert sol_attn._dense is None

    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    routed_out = torch.full((1, 8, 2, 128), 2.0, dtype=torch.bfloat16)
    sentinel_routes = {"q_block_size": 128, "kv_block_size": 128}
    monkeypatch.setattr(sol_attn, "_sol_routes", lambda q_in, k_in, v_in, ts: sentinel_routes)
    monkeypatch.setattr(
        sol_attn._routed, "_run_routed", lambda q_in, k_in, v_in, routes, **kw: routed_out
    )
    assert torch.equal(
        sol_attn.forward(q, q, q, batch_size=1, seq_len=8, timestep=0.5), routed_out.flatten(2)
    )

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
    assert isinstance(dense_only_sol, H3TrtllmSolAttention)
    assert isinstance(dense_only_sol._dense, H3PrimsDenseAttention)
    assert dense_only_sol._routed is None
    assert not hasattr(dense_only_sol, "fmha")
    dense_out = torch.ones(1, 8, 256, dtype=torch.bfloat16)
    monkeypatch.setattr(dense_only_sol._dense, "forward", lambda *a, **kw: dense_out)
    assert torch.equal(
        dense_only_sol.forward(q, q, q, batch_size=1, seq_len=8, timestep=0.5), dense_out
    )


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
    assert isinstance(attn, H3SolAttention)
    calls: list[str] = []
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    dense_out = torch.ones_like(q)
    sol_out = torch.full_like(q, 3.0)

    monkeypatch.setattr(
        attn,
        "_dense_fallback",
        lambda q_in, k_in, v_in: (calls.append("dense"), dense_out)[1],
    )
    monkeypatch.setattr(
        attn,
        "sol",
        lambda q_in, k_in, v_in, **kw: (calls.append("sol"), sol_out)[1],
    )

    assert torch.equal(attn.forward(q, q, q, timestep=torch.tensor([0.6])), dense_out)
    assert torch.equal(attn.forward(q, q, q, timestep=torch.tensor([0.5])), sol_out)
    assert calls == ["dense", "sol"]


@pytest.mark.cpu_only
def test_non_routed_h3_adapters_reject_routes(monkeypatch):
    for name in ("prims_ts", "prims_ts_block_sparse"):
        monkeypatch.setattr(FMHA_LIBS[name], "is_available", staticmethod(lambda layer: True))
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    q = torch.randn(1, 8, 2, 128, dtype=torch.bfloat16)
    routes = {"q_block_size": 64, "kv_block_size": 64}

    context = H3TrtllmContextAttention(num_heads=2, head_dim=128, attention_metadata_state={})
    with pytest.raises(ValueError, match="block-sparse routes"):
        context.forward(q, q, q, batch_size=1, seq_len=8, routes=routes)

    dense = H3PrimsDenseAttention(
        num_heads=2,
        head_dim=128,
        recipe=QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8"),
        attention_metadata_state={},
    )
    with pytest.raises(ValueError, match="block-sparse routes"):
        dense.forward(q, q, q, batch_size=1, seq_len=8, routes=routes)

    vanilla = H3VanillaAttention(num_heads=2, head_dim=128)
    with pytest.raises(ValueError, match="block-sparse routes"):
        vanilla.forward(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2), routes=routes)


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
