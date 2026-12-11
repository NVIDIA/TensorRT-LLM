# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.visual_gen.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
    MAX_THOP_WORKSPACES,
    H3AttentionRuntime,
    H3PrimsDenseAttention,
    H3PrimsRoutedAttention,
    H3ScheduledSparseAttention,
    H3SkipSoftmax,
    H3TrtllmContextAttention,
    H3TrtllmWorkspaceCache,
    create_h3_attention,
)
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)

_CAPABILITY = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
# Dense and SageAttention calls reach the native context kernels, which also cover SM90.
requires_h3_trtllm = pytest.mark.skipif(
    _CAPABILITY not in ((9, 0), (10, 0), (10, 3)),
    reason="H3 TRTLLM attention uses SM90, SM100 or SM103",
)
requires_blackwell = pytest.mark.skipif(
    _CAPABILITY not in ((10, 0), (10, 3)),
    reason="PrimTS, skip-softmax and SOL attention use SM100 or SM103",
)


@requires_h3_trtllm
def test_h3_uneven_padded_prefix():
    torch.manual_seed(42)
    seq, valid, heads = 65, 37, 4
    q, k, v = [
        torch.randn(2, seq, heads, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    v[:, valid:].fill_(100)
    attn = H3TrtllmContextAttention(num_heads=heads, head_dim=128, attention_metadata_state={})
    actual = attn.forward(
        q, k, v, batch_size=2, seq_len=seq, discard_padded_queries=True, valid_seq_len=valid
    )
    expected = (
        F.scaled_dot_product_attention(*[x[:, :valid].transpose(1, 2).float() for x in (q, k, v)])
        .transpose(1, 2)
        .flatten(2)
    )
    torch.testing.assert_close(actual[:, :valid].float(), expected, rtol=0.02, atol=0.02)
    assert torch.count_nonzero(actual[:, valid:]) == 0


@requires_h3_trtllm
def test_h3_sage_key_smoothing():
    torch.manual_seed(42)
    # SM90 takes one recipe: int8 Q/K with two query rows per scale, paired as (r, r + 8) within
    # 64-row tiles. 258 rows end in a partial tile.
    hopper = _CAPABILITY == (9, 0)
    batch, seq, heads, dim = 1, 258 if hopper else 257, 4, 128
    q, k, v = [
        torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    # A common offset changes quantization error while preserving the ideal attention weights.
    k += 32 * torch.randn((1, 1, heads, dim), device=k.device, dtype=k.dtype)
    cfg = SageQuantAttentionConfig(
        qk_dtype="int8" if hopper else "fp8",
        v_dtype="fp8",
        q_block_size=2 if hopper else 1,
        k_block_size=16,
        smooth_k=True,
    )
    args = dict(num_heads=heads, num_kv_heads=heads, head_dim=dim)
    inputs = dict(batch_size=batch, seq_len=seq)
    candidate = H3TrtllmContextAttention(
        **args,
        attention_metadata_state={},
        attention_config=AttentionConfig(backend="TRTLLM", quant_attention_config=cfg),
    )
    reference = TrtllmAttention(
        **args, dtype=q.dtype, attention_metadata_state={}, quant_attention_config=cfg
    )
    expected = reference.forward(q, k, v, **inputs)
    actual = candidate.forward(q, k, v, **inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    reference.quant_attention_config = cfg.model_copy(update={"smooth_k": False})
    assert not torch.equal(expected, reference.forward(q, k, v, **inputs))


def _attention_pair(config, num_heads=1, *, v1_sparse=None, v2_sparse=None):
    options = dict(num_heads=num_heads, head_dim=128, dtype=torch.bfloat16)
    v1 = TrtllmAttention(
        **options,
        quant_attention_config=config.quant_attention_config,
        sparse_params=v1_sparse,
        attention_metadata_state={},
    )
    if v2_sparse is not None:
        v2 = H3PrimsRoutedAttention(
            num_heads=num_heads,
            head_dim=128,
            recipe=config.quant_attention_config,
            attention_metadata_state={},
            sparse_params=v2_sparse,
        )
    else:
        model_config = DiffusionModelConfig(attention=config, attention_metadata_state={})
        v2 = create_h3_attention(
            model_config, num_heads=num_heads, head_dim=128, layer_idx=0, module_name="attn"
        )
    return v1, v2


@requires_blackwell
def test_h3_primts_unavailable_rejects_sage_smooth_v(monkeypatch):
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts import PrimsTSFmha
    from tensorrt_llm._torch.attention.backends.sparse.params import (
        BlockSparseForwardInputs,
        SparseBackendForwardArgs,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.prims_routed_attention import (
        PrimsRoutes,
    )
    from tensorrt_llm.bindings.internal import thop

    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    # The PrimTS availability probe requires this binding. Native context attention uses run_context.
    monkeypatch.delattr(thop, "trtllm_gen_generation_preprocess", raising=False)
    recipe = SageQuantAttentionConfig(
        qk_dtype="fp8",
        v_dtype="fp8",
        q_block_size=1,
        k_block_size=16,
        smooth_v=True,
    )
    v1, v2 = _attention_pair(AttentionConfig(backend="TRTLLM", quant_attention_config=recipe))
    assert not any(isinstance(fmha, PrimsTSFmha) for fmha in v1._fmha_manager.fmha_libs)
    rng = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = [
        torch.randn(1, 128, 1, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
        for _ in range(3)
    ]
    inputs = dict(batch_size=1, seq_len=128)
    for attention in (v1, v2):
        with pytest.raises(RuntimeError, match="SageAttention V smoothing needs the PrimTS"):
            attention.forward(q, k, v, **inputs)
    routes = PrimsRoutes(
        q_block_size=128,
        kv_block_size=128,
        max_blocks_per_row=1,
        block_indptr=torch.tensor([[[0, 1]]], dtype=torch.int32, device=q.device),
        block_indices=torch.tensor([0], dtype=torch.int32, device=q.device),
    )
    with pytest.raises(RuntimeError, match="SageAttention V smoothing needs the PrimTS"):
        v1.forward(
            q,
            k,
            v,
            **inputs,
            sparse_backend_args=SparseBackendForwardArgs(
                block_sparse_inputs=BlockSparseForwardInputs(**routes)
            ),
        )
    with pytest.raises(RuntimeError, match="available PrimTS block-sparse"):
        v2.forward(q, k, v, **inputs, routes=routes)


@requires_blackwell
@pytest.mark.parametrize("qk_dtype", ["bf16", "fp8"])
def test_h3_per_tensor_fp8_dense_and_routed(monkeypatch, qk_dtype):
    from tensorrt_llm._torch.attention.backends.sparse.params import (
        BlockSparseForwardInputs,
        SparseBackendForwardArgs,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.prims_routed_attention import (
        PrimsRoutes,
    )

    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    recipe = QuantAttentionConfig(qk_dtype=qk_dtype, v_dtype="fp8")
    v1, v2_dense = _attention_pair(AttentionConfig(backend="TRTLLM", quant_attention_config=recipe))
    assert isinstance(v2_dense, H3PrimsDenseAttention)
    v2_routed = H3PrimsRoutedAttention(
        num_heads=1, head_dim=128, recipe=recipe, attention_metadata_state={}
    )
    rng = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = [
        torch.randn(1, 256, 1, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
        for _ in range(3)
    ]
    inputs = dict(batch_size=1, seq_len=256)
    expected = v1.forward(q, k, v, **inputs)
    torch.testing.assert_close(v2_dense.forward(q, k, v, **inputs), expected, rtol=0, atol=0)
    routes = PrimsRoutes(
        q_block_size=128,
        kv_block_size=128,
        max_blocks_per_row=1,
        block_indptr=torch.tensor([[[0, 1, 2]]], dtype=torch.int32, device=q.device),
        block_indices=torch.tensor([0, 0], dtype=torch.int32, device=q.device),
    )
    v1_routes = SparseBackendForwardArgs(block_sparse_inputs=BlockSparseForwardInputs(**routes))
    routed = v1.forward(q, k, v, **inputs, sparse_backend_args=v1_routes)
    torch.testing.assert_close(
        v2_routed.forward(q, k, v, **inputs, routes=routes), routed, rtol=0, atol=0
    )
    assert not torch.equal(routed, expected)


@requires_blackwell
@pytest.mark.parametrize("qk_dtype", ["bf16", "fp8"])
def test_h3_vc_repair_matches_v1(monkeypatch, qk_dtype):
    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    recipe = VCQuantAttentionConfig(qk_dtype=qk_dtype, v_dtype="fp8", repair_budget=0.25)
    v1, v2 = _attention_pair(AttentionConfig(backend="TRTLLM", quant_attention_config=recipe), 2)
    for length in (256, 265):
        q = torch.zeros(1, length, 2, 128, dtype=torch.bfloat16, device="cuda")
        v = torch.ones_like(q)
        expected = v1.forward(q, q, v, batch_size=1, seq_len=length)
        actual = v2.forward(q, q, v, batch_size=1, seq_len=length)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, v.flatten(2), rtol=0, atol=0)


@requires_blackwell
@pytest.mark.parametrize("skip_first", [False, True])
def test_h3_sage_smoothing_with_skip_softmax_phases(monkeypatch, skip_first):
    from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig

    monkeypatch.setenv("TLLM_FMHA_LIBS", "prims_ts_block_sparse,fallback")
    recipe = SageQuantAttentionConfig(
        qk_dtype="fp8",
        v_dtype="fp8",
        q_block_size=1,
        k_block_size=16,
        smooth_v=True,
    )
    skip = SkipSoftmaxAttentionConfig(threshold_scale_factor=8.0, disabled_until_timestep=0.6)
    config = AttentionConfig(
        backend="TRTLLM", quant_attention_config=recipe, sparse_attention_config=skip
    )
    v1, v2 = _attention_pair(
        config, v1_sparse=skip.to_sparse_params(), v2_sparse=H3SkipSoftmax(8.0, 0.6)
    )
    q = torch.zeros(1, 512, 1, 128, dtype=torch.bfloat16, device="cuda")
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0] = 128**0.5
    k[:, 128:256, :, 0], k[:, 256:384, :, 0], k[:, 384:, :, 0] = -4, -5, -9
    v[:, 128:256], v[:, 256:384], v[:, 384:] = 1, 8, 64
    for active in (skip_first, not skip_first, skip_first):
        timestep = torch.tensor([0.4 if active else 0.8], device=q.device)
        inputs = dict(batch_size=1, seq_len=512, timestep=timestep)
        if active:
            for attention in (v1, v2):
                with pytest.raises(
                    RuntimeError, match="SageAttention V smoothing needs the PrimTS"
                ):
                    attention.forward(q, k, v, **inputs)
        else:
            expected = v1.forward(q, k, v, **inputs)
            actual = v2.forward(q, k, v, **inputs)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@requires_blackwell
def test_sol_trtllm_predictor_and_dense_prefix(monkeypatch):
    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sol_predictor import (
        sol_predictor,
    )
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters import (
        H3CuteFMHAAttention,
        H3SolAttention,
        create_h3_attention,
    )
    from tensorrt_llm.visual_gen.sparse_attention import SolAttentionConfig

    sparse = SolAttentionConfig(tau=0.5, thresh_type="exact", disabled_until_timestep=0.6)
    config = DiffusionModelConfig(
        attention=AttentionConfig(backend="TRTLLM", sparse_attention_config=sparse),
        attention_metadata_state={},
    )
    attention = create_h3_attention(
        config, num_heads=2, head_dim=128, layer_idx=1, module_name="attn"
    )
    assert isinstance(attention, H3ScheduledSparseAttention)
    assert isinstance(attention.dense, H3TrtllmContextAttention)
    assert isinstance(attention.sparse, H3PrimsRoutedAttention)
    rng = torch.Generator(device="cuda").manual_seed(39)
    q, k, v = [
        (torch.randint(-16, 17, (1, 321, 2, 128), device="cuda", generator=rng) / 16).bfloat16()
        for _ in range(3)
    ]
    assert attention._use_dense_by_step(0.6)
    assert not attention._use_dense_by_step(0.5)
    routes = attention.sparse._predict_sol_routes(q, k, v)
    expected = sol_predictor.reference(q, k, v, tau=0.5, sm_scale=128**-0.5, thresh_type="exact")
    for actual, reference in zip(
        (routes["exact_block_bits"], routes["k_summary"], routes["v_summary"]),
        expected,
        strict=True,
    ):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)

    dense_ref = H3TrtllmContextAttention(num_heads=2, head_dim=128, attention_metadata_state={})
    routed_ref = H3PrimsRoutedAttention(num_heads=2, head_dim=128, attention_metadata_state={})
    dense_out = attention.forward(q, k, v, batch_size=1, seq_len=321, timestep=0.6)
    torch.testing.assert_close(
        dense_out, dense_ref.forward(q, k, v, batch_size=1, seq_len=321), atol=0, rtol=0
    )
    sparse_out = attention.forward(q, k, v, batch_size=1, seq_len=321, timestep=0.5)
    torch.testing.assert_close(
        sparse_out,
        routed_ref.forward(q, k, v, batch_size=1, seq_len=321, routes=routes),
        atol=0,
        rtol=0,
    )
    assert not torch.equal(sparse_out, dense_out)

    valid = 257
    padded_out = attention.forward(
        q,
        k,
        v,
        batch_size=1,
        seq_len=321,
        valid_seq_len=valid,
        discard_padded_queries=True,
        timestep=0.6,
    )
    torch.testing.assert_close(
        padded_out[:, :valid],
        dense_ref.forward(q[:, :valid], k[:, :valid], v[:, :valid], batch_size=1, seq_len=valid),
        atol=0,
        rtol=0,
    )
    assert torch.count_nonzero(padded_out[:, valid:]) == 0

    padded_sparse = attention.forward(
        q,
        k,
        v,
        batch_size=1,
        seq_len=321,
        valid_seq_len=valid,
        discard_padded_queries=True,
        timestep=0.5,
    )
    torch.testing.assert_close(
        padded_sparse[:, :valid],
        attention.forward(
            q[:, :valid], k[:, :valid], v[:, :valid], batch_size=1, seq_len=valid, timestep=0.5
        ),
        atol=0,
        rtol=0,
    )
    assert torch.count_nonzero(padded_sparse[:, valid:]) == 0

    monkeypatch.setenv("TLLM_FMHA_LIBS", "+prims_ts")
    fp8 = QuantAttentionConfig(qk_dtype="fp8", v_dtype="fp8")
    fp8_sol = create_h3_attention(
        DiffusionModelConfig(
            attention=AttentionConfig.model_construct(
                backend="TRTLLM", quant_attention_config=fp8, sparse_attention_config=sparse
            ),
            attention_metadata_state={},
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=1,
        module_name="attn",
    )
    assert isinstance(fp8_sol, H3ScheduledSparseAttention)
    assert isinstance(fp8_sol.dense, H3PrimsDenseAttention)
    assert isinstance(fp8_sol.sparse, H3PrimsRoutedAttention)
    fp8_dense = fp8_sol.forward(q, k, v, batch_size=1, seq_len=321, timestep=0.6)
    torch.testing.assert_close(
        fp8_dense, fp8_sol.dense.forward(q, k, v, batch_size=1, seq_len=321), atol=0, rtol=0
    )
    fp8_sparse = fp8_sol.forward(q, k, v, batch_size=1, seq_len=321, timestep=0.5)
    fp8_routed_ref = H3PrimsRoutedAttention(
        num_heads=2, head_dim=128, recipe=fp8, attention_metadata_state={}
    )
    torch.testing.assert_close(
        fp8_sparse,
        fp8_routed_ref.forward(q, k, v, batch_size=1, seq_len=321, routes=routes),
        atol=0,
        rtol=0,
    )
    assert not torch.equal(fp8_sparse, fp8_dense)

    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.sol_attention import (
        sol_attention,
    )

    cute_sol = create_h3_attention(
        DiffusionModelConfig(
            attention=AttentionConfig.model_construct(
                backend="CUTEDSL", sparse_attention_config=sparse
            ),
            attention_metadata_state={},
        ),
        num_heads=2,
        head_dim=128,
        layer_idx=1,
        module_name="attn",
    )
    assert isinstance(cute_sol, H3ScheduledSparseAttention)
    assert isinstance(cute_sol.dense, H3CuteFMHAAttention)
    assert isinstance(cute_sol.sparse, H3SolAttention)
    cute_dense = H3CuteFMHAAttention(None, num_heads=2, head_dim=128)
    cute_dense_out = cute_sol.forward(q, k, v, timestep=0.6)
    torch.testing.assert_close(cute_dense_out, cute_dense.forward(q, k, v), atol=0, rtol=0)
    cute_sparse_out = cute_sol.forward(q, k, v, timestep=0.5)
    torch.testing.assert_close(
        cute_sparse_out,
        sol_attention(q, k, v, tau=0.5, thresh_type="exact", sm_scale=128**-0.5),
        atol=0,
        rtol=0,
    )
    assert not torch.equal(cute_sparse_out, cute_dense_out)


@requires_blackwell
def test_h3_trtllm_workspace_lru_bounds_gpu_memory_and_cleans_up() -> None:
    """Bounded workspace LRU keeps GPU allocation steady across sequence lengths and releases on cleanup."""

    def _retained_scratch_bytes(cache: H3TrtllmWorkspaceCache) -> int:
        return sum(
            ws.scratch.numel() * ws.scratch.element_size()
            for ws in cache.workspaces.values()
            if ws.scratch is not None
        )

    def _make_qkv(seq_len: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=device).manual_seed(seed)
        q = torch.randn(1, seq_len, 32, 128, device=device, dtype=torch.bfloat16, generator=gen)
        k = torch.randn(1, seq_len, 32, 128, device=device, dtype=torch.bfloat16, generator=gen)
        v = torch.randn(1, seq_len, 32, 128, device=device, dtype=torch.bfloat16, generator=gen)
        return q, k, v

    device = torch.device("cuda", torch.cuda.current_device())
    recipe = SageQuantAttentionConfig(
        qk_dtype="fp8",
        v_dtype="fp8",
        q_block_size=1,
        k_block_size=16,
        smooth_k=True,
    )
    attn_config = AttentionConfig(backend="TRTLLM", quant_attention_config=recipe)
    runtime = H3AttentionRuntime()
    attn = H3TrtllmContextAttention(
        num_heads=32, head_dim=128, runtime=runtime, attention_config=attn_config
    )
    cache = runtime.find_resource(H3TrtllmWorkspaceCache)
    assert cache is attn.workspace_cache

    q_warm, k_warm, v_warm = _make_qkv(256, seed=0)
    out_warm = attn.forward(q_warm, k_warm, v_warm, batch_size=1, seq_len=256)
    assert torch.isfinite(out_warm).all()
    del q_warm, k_warm, v_warm, out_warm
    runtime.cleanup()
    assert len(cache.workspaces) == 0
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()

    lengths = [3072 + 16 * i for i in range(MAX_THOP_WORKSPACES + 4)]
    first_ws = None
    second_ws = None
    first_out_cpu: torch.Tensor | None = None
    retained_after_cap = 0
    retained_scratch_after_cap = 0

    for idx, seq_len in enumerate(lengths):
        q, k, v = _make_qkv(seq_len, seed=100 + idx)
        out = attn.forward(q, k, v, batch_size=1, seq_len=seq_len)
        assert torch.isfinite(out).all()
        if idx == 0:
            first_out_cpu = out.cpu()
        del q, k, v, out
        torch.cuda.synchronize()
        assert len(cache.workspaces) <= MAX_THOP_WORKSPACES
        if idx == 0:
            first_ws = cache.workspaces[(device, 1, lengths[0])]
        elif idx == 1:
            second_ws = cache.workspaces[(device, 1, lengths[1])]
        if idx == MAX_THOP_WORKSPACES - 1:
            retained_after_cap = torch.cuda.memory_allocated()
            retained_scratch_after_cap = _retained_scratch_bytes(cache)
            # Revisit lengths[0] so move_to_end makes lengths[1] the LRU entry.
            q0, k0, v0 = _make_qkv(lengths[0], seed=100)
            out0 = attn.forward(q0, k0, v0, batch_size=1, seq_len=lengths[0])
            assert first_out_cpu is not None
            torch.testing.assert_close(out0.cpu(), first_out_cpu, rtol=0, atol=0)
            del q0, k0, v0, out0
            torch.cuda.synchronize()
            assert list(cache.workspaces.keys())[-1] == (device, 1, lengths[0])
            assert cache.workspaces[(device, 1, lengths[0])] is first_ws
        elif idx == MAX_THOP_WORKSPACES:
            assert second_ws is not None and second_ws.scratch is None
            assert (device, 1, lengths[1]) not in cache.workspaces
            assert first_ws is not None and first_ws.scratch is not None
            assert (device, 1, lengths[0]) in cache.workspaces

    steady_bytes = torch.cuda.memory_allocated()
    steady_scratch_bytes = _retained_scratch_bytes(cache)
    assert len(cache.workspaces) == MAX_THOP_WORKSPACES
    assert retained_after_cap - baseline_bytes > 50 * 1024 * 1024
    assert retained_scratch_after_cap > 50 * 1024 * 1024
    assert first_ws is not None and first_ws.scratch is None
    assert (device, 1, lengths[0]) not in cache.workspaces
    assert steady_scratch_bytes <= int(retained_scratch_after_cap * 1.25)
    assert steady_bytes <= baseline_bytes + int((retained_after_cap - baseline_bytes) * 1.25)

    # Revisiting an evicted length reallocates cleanly and matches both the prior run and SDPA.
    q_revisit, k_revisit, v_revisit = _make_qkv(lengths[0], seed=100)
    revisited_out = attn.forward(q_revisit, k_revisit, v_revisit, batch_size=1, seq_len=lengths[0])
    assert first_out_cpu is not None
    torch.testing.assert_close(revisited_out.cpu(), first_out_cpu, rtol=0, atol=0)
    expected = (
        F.scaled_dot_product_attention(
            q_revisit.transpose(1, 2).float(),
            k_revisit.transpose(1, 2).float(),
            v_revisit.transpose(1, 2).float(),
        )
        .transpose(1, 2)
        .flatten(2)
    )
    cos_sim = F.cosine_similarity(
        revisited_out.float().reshape(-1), expected.reshape(-1), dim=0
    ).item()
    assert cos_sim > 0.99
    revisited_ws = cache.workspaces[(device, 1, lengths[0])]
    assert revisited_ws is not first_ws and revisited_ws.scratch is not None
    assert len(cache.workspaces) == MAX_THOP_WORKSPACES
    del q_revisit, k_revisit, v_revisit, revisited_out, expected
    torch.cuda.synchronize()

    runtime.cleanup()
    torch.cuda.synchronize()
    assert len(cache.workspaces) == 0
    assert _retained_scratch_bytes(cache) == 0
    assert revisited_ws.scratch is None
    assert torch.cuda.memory_allocated() <= baseline_bytes + 1 * 1024 * 1024
