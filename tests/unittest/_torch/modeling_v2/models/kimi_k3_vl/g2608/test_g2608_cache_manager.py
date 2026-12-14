# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the Kimi K3 Helix16 generation target's cache manager (``K3UllCacheManager``) on this
tree's KV cache manager V2: the KDA checkpoints (layout, seed, commit, indices), the drafter's
private context layers (ids, layer group, page-index scale, block-table decode, disaggregated
page table) and the cache budget.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention_backend.fp4_mla import (
    FP4_MLA_ATTENTION_BACKEND_ENV,
    FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV,
    FP4_MLA_TOKENS_PER_BLOCK,
)
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import AttentionLayerGroup, MambaLayerGroup
from tensorrt_llm._torch.disaggregation.resource.utils import (
    get_layer_to_layer_group,
    get_pool_view_global_layer_ids,
)
from tensorrt_llm._torch.kimi_k3_cache_policy import KIMI_K3_FP8_KV_LAYERS_ENV
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kernels.k3r_spec.draft_block_table import (
    decode_draft_block_table,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.cache.k3_ull_cache_manager import (
    _PRIVATE_DRAFT_TRANSFER_ID_BASE,
    K3UllCacheManager,
    K3UllKdaState,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.cache.k3_ull_kda_checkpoints import (
    kda_checkpoint_layout,
)
from tensorrt_llm._torch.pyexecutor.kv_cache_manager_v2 import Role
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.mamba_cache_manager import (
    _KDA_REPLAY_COUNT_BYTES,
    KDAHybridCacheManagerV2,
    MambaHybridCacheManagerV2,
    _get_num_cuda_graph_padding_dummy_slots,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    CacheTypeCpp,
    DataType,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import CpType, Mapping

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

K = 7  # drafts per step
LATENT = 576  # the drafter's context latent: kv_lora_rank + qk_rope_head_dim
DRAFT_LAYERS = 2
PAGE = FP4_MLA_TOKENS_PER_BLOCK


def _spec_config(max_draft_len: int = K) -> DSparkDecodingConfig:
    return DSparkDecodingConfig(
        max_draft_len=max_draft_len, speculative_model="unused", attention_backend="VANILLA"
    )


def _mapping(cp_size: int) -> Mapping:
    if cp_size == 1:
        return Mapping(world_size=1, rank=0, tp_size=1, pp_size=1)
    return Mapping(
        world_size=cp_size,
        rank=0,
        tp_size=1,
        pp_size=1,
        cp_size=cp_size,
        cp_config={"cp_type": CpType.HELIX},
    )


# Small geometry: KDA layers 0 and 2 around one MLA layer.
SMALL = dict(heads=2, head_dim=16, kda_mask=[True, False, True])
# The Kimi K3 geometry: 93 layers, MLA at every fourth (1-based) layer and the last, KDA elsewhere.
K3 = dict(heads=96, head_dim=128, kda_mask=[(i + 1) % 4 != 0 and i != 92 for i in range(93)])


def _manager(
    monkeypatch,
    *,
    geometry=SMALL,
    cp_size: int = 1,
    role: str = "generation",
    manager_cls=K3UllCacheManager,
    draft_layers: int = DRAFT_LAYERS,
    draft_scratch_tokens: int = K + 1,
    max_batch_size: int = 2,
    max_tokens: int = 4096,
    max_seq_len: int = 2048,
    ssm_dtype=torch.bfloat16,
    enable_block_reuse: bool = False,
    pool_ratio=None,
    **kwargs,
):
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    monkeypatch.delenv(KIMI_K3_FP8_KV_LAYERS_ENV, raising=False)
    kda_mask = list(geometry["kda_mask"])
    attention_mask = [not is_kda for is_kda in kda_mask]
    draft_kwargs = {}
    if draft_layers:
        draft_kwargs = dict(
            draft_num_layers=draft_layers,
            draft_num_kv_heads=1,
            draft_head_dim=LATENT,
            draft_dtype=DataType.FP8,
            draft_kv_factor=1,
            draft_total_num_kv_heads=1,
            draft_scratch_tokens=draft_scratch_tokens,
        )
    if manager_cls is KDAHybridCacheManagerV2:
        kwargs.setdefault("kda_replay_num_spec", K)
    return manager_cls(
        geometry["head_dim"],  # mamba_d_state: the KDA key head dim
        4,  # mamba_d_conv
        geometry["heads"],
        geometry["heads"],  # mamba_n_groups: one key head per value head
        geometry["head_dim"],
        sum(kda_mask),
        kda_mask,
        torch.bfloat16,
        ssm_dtype,
        KvCacheConfig(
            max_tokens=max_tokens,
            host_cache_size=0,
            dtype="nvfp4",
            enable_block_reuse=enable_block_reuse,
            tokens_per_block=PAGE,
            pool_ratio=pool_ratio,
        ),
        CacheTypeCpp.SELFKONLY,
        num_layers=sum(attention_mask),
        layer_mask=attention_mask,
        num_kv_heads=1,
        head_dim=LATENT,
        tokens_per_block=PAGE,
        max_seq_len=max_seq_len,
        max_batch_size=max_batch_size,
        max_num_tokens=128,
        mapping=_mapping(cp_size),
        dtype=DataType.NVFP4,
        spec_config=_spec_config(),
        vocab_size=1024,
        conv_state_layout="q_k_v",
        pretrained_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        is_disagg=True,
        **draft_kwargs,
        **kwargs,
    )


def _request(request_id: int, num_tokens: int) -> LlmRequest:
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=8,
        input_tokens=list(range(10, 10 + num_tokens)),
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )


def _admit(manager, request: LlmRequest) -> None:
    """Allocate a request's pages and state slot (the context path of the manager)."""
    manager.prepare_expect_snapshot_points([request])
    assert manager.prepare_context(request)
    assert manager.resize_context(request, num_tokens=request.context_remaining_length)
    batch = ScheduledRequests()
    batch.append_context_request(request)
    manager.prepare_resources(batch)
    request.context_current_position = request.prompt_len
    manager.update_context_resources(batch)


def _target():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling,
    )

    return modeling


def _worker():
    """The target worker's drafter-context binding, without the rest of the worker."""
    worker = object.__new__(_target().K3DSparkWorker)
    worker.use_separate_draft_kv_cache = False
    worker._ctx_unified_cache = True
    worker._ctx_kv_factor = 1
    worker._ctx_layer_ids = None
    return worker


# ---------------------------------------------------------------------------- configuration


@needs_cuda
@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (dict(enable_block_reuse=True), "disable block reuse"),
        (dict(role="context"), "generation servers only"),
        (dict(draft_scratch_tokens=K), "positions past"),
        (dict(pool_ratio=[0.5, 0.5]), "pool_ratio"),
        (dict(max_batch_size=5), "at most 4 requests"),
        (dict(draft_layers=0), "TLLM_DSPARK_UNIFIED_MLA_DRAFT_CACHE=1"),
    ],
)
def test_unsupported_configurations_are_refused(monkeypatch, overrides, match):
    with pytest.raises(ValueError, match=match):
        _manager(monkeypatch, **overrides)


@needs_cuda
@pytest.mark.parametrize(
    "env",
    [
        {FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV: "1"},
        {FP4_MLA_ATTENTION_BACKEND_ENV: "triton"},
    ],
    ids=["fused_v", "triton"],
)
def test_other_fp4_mla_v_layouts_are_refused(monkeypatch, env):
    """The target's decode reads the V^T sidecar of the cutedsl dual-copy layout."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="dual-copy"):
        _manager(monkeypatch)


def test_budget_counts_checkpoints_and_drafter_layers_once(monkeypatch):
    """The static estimate adds each state slot's checkpoints and counts the drafter's layers at
    one page per ledger block, not one per CP rank."""
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    pretrained = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        linear_attn_config={
            "head_dim": 8,
            "num_heads": 4,
            "short_conv_kernel_size": 4,
            "kda_layers": [1, 3],
            "full_attn_layers": [2, 4],
        },
        dtype=torch.bfloat16,
    )
    model = SimpleNamespace(
        pretrained_config=pretrained,
        quant_config=None,
        mapping=None,
        spec_config=None,
        sparse_attention_config=None,
        get_num_mamba_layers=lambda: 2,
    )
    spec_config = _spec_config()
    for cp_size in (1, 2):
        mapping = _mapping(cp_size)
        kwargs = dict(
            max_batch_size=2,
            max_seq_len=1024,
            tokens_per_block=PAGE,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False),
            spec_config=spec_config,
            is_disagg=True,
            draft_num_layers=DRAFT_LAYERS,
            draft_num_kv_heads=1,
            draft_head_dim=LATENT,
            draft_dtype=DataType.FP8,
            draft_kv_factor=1,
            draft_scratch_tokens=K + 1,
        )
        baseline = MambaHybridCacheManagerV2.get_cache_size_per_token(model, mapping, **kwargs)
        result = K3UllCacheManager.get_cache_size_per_token(model, mapping, **kwargs)
        # This tree keeps the Kimi KDA state in FP32 unless the KV cache config opts in to BF16.
        layout = kda_checkpoint_layout(K, 4 // cp_size, 8, 3, torch.float32, torch.bfloat16)
        per_slot = 2 * layout.nbytes + _KDA_REPLAY_COUNT_BYTES
        slots = 2 + _get_num_cuda_graph_padding_dummy_slots(spec_config, 2)
        assert result[0] == baseline[0] - (cp_size - 1) * DRAFT_LAYERS * LATENT
        assert result[1] == baseline[1] + slots * per_slot


# ---------------------------------------------------------------------------- drafter layers


@needs_cuda
@pytest.mark.parametrize("cp_size", [1, 2])
def test_drafter_layers_are_private_layers_of_their_own_group(monkeypatch, cp_size):
    mgr = _manager(monkeypatch, cp_size=cp_size)
    try:
        assert mgr.draft_layer_ids == ()
        assert mgr.cp_as_tp_layer_ids == frozenset()
        num_layers = len(SMALL["kda_mask"])
        assert mgr.k3_ull_draft_layer_ids == tuple(range(num_layers, num_layers + DRAFT_LAYERS))
        local_ids = [mgr.layer_offsets[layer] for layer in mgr.k3_ull_draft_layer_ids]
        assert min(local_ids) >= mgr.num_local_layers
        pool = mgr.k3_ull_draft_pool_id
        assert sorted(int(layer) for layer in mgr.impl.layer_grouping[pool]) == local_ids
        scale = mgr.get_layer_page_index_scale(mgr.k3_ull_draft_layer_ids[0])
        assert int(mgr.index_scales[pool]) == scale == mgr._index_scale_ints[pool]
        assert int(mgr.kv_offset[pool]) == 0
        assert mgr._get_pool_roles(pool) == (Role.KEY, None)
        assert not any(mgr._is_local_mamba_layer(local) for local in local_ids)
        assert mgr.get_disagg_global_layer_ids(pool) == [
            _PRIVATE_DRAFT_TRANSFER_ID_BASE + int(local) for local in mgr.impl.layer_grouping[pool]
        ]
        assert mgr._standalone_draft_reserve == mgr._shared_draft_block_width == K + 1
        for layer in mgr.k3_ull_draft_layer_ids:
            view = mgr.get_buffers(layer, kv_layout="HND")
            assert tuple(view.shape[1:]) == (1, 1, PAGE, LATENT)
            assert view.dtype == torch.float8_e4m3fn
            assert view.stride(0) == PAGE * LATENT
        # The cost model counts the drafter's layers once per ledger block.
        copies = (cp_size - 1) * DRAFT_LAYERS * LATENT
        assert mgr._private_draft_copies_bytes_per_token() == copies
        base = KDAHybridCacheManagerV2._get_runtime_cache_size_components(mgr)
        assert mgr._get_runtime_cache_size_components() == (
            base[0] - copies,
            base[1] - copies,
            base[2],
        )
    finally:
        mgr.shutdown()


@needs_cuda
def test_block_table_decode_addresses_each_drafter_page_once(monkeypatch):
    """The worker binds the private layers through the target manager and decodes their row of
    the step's block offsets into each layer's own page indices."""
    mgr = _manager(monkeypatch, max_batch_size=2)
    worker = _worker()
    requests = [_request(101, 3 * PAGE + 5), _request(102, PAGE)]
    try:
        for request in requests:
            _admit(mgr, request)
        resources = SimpleNamespace(
            get_resource_manager=lambda kind: (
                mgr if kind == ResourceManagerType.KV_CACHE_MANAGER else None
            )
        )
        assert worker.get_draft_kv_cache_manager(resources) is mgr
        pool = worker._managed_ctx_pool(mgr, DRAFT_LAYERS, 1, LATENT, torch.float8_e4m3fn, 1)
        assert pool is not None and len(pool) == DRAFT_LAYERS
        assert worker._ctx_layer_ids == mgr.k3_ull_draft_layer_ids
        assert worker._init_ctx_block_offsets(mgr, pool, DRAFT_LAYERS, 1, LATENT, PAGE)
        assert worker._ctx_pool_idx == mgr.k3_ull_draft_pool_id
        assert worker._ctx_block_divisor == 1
        assert worker._ctx_block_offset == 0

        request_ids = [request.py_request_id for request in requests]
        offsets = torch.full(
            (mgr.num_pools, 4, 2, mgr.max_blocks_per_seq), -1, dtype=torch.int32, device="cuda"
        )
        mgr.copy_batch_block_offsets(offsets, request_ids, beam_width=1, num_contexts=2, num_seqs=2)
        table = torch.zeros((3, mgr.max_blocks_per_seq), dtype=torch.int32, device="cuda")
        counts = torch.zeros(3, dtype=torch.long, device="cuda")
        decode_draft_block_table(
            offsets[worker._ctx_pool_idx, :2, 0],
            worker._ctx_block_divisor,
            table,
            counts,
            block_offset=worker._ctx_block_offset,
        )
        torch.cuda.synchronize()
        addresses = set()
        for row, request_id in enumerate(request_ids):
            num_blocks = mgr.kv_cache_map[request_id].num_blocks
            assert counts[row].item() >= num_blocks
            for layer, view in zip(mgr.k3_ull_draft_layer_ids, pool):
                expected = mgr.get_batch_cache_indices([request_id], layer_idx=layer)[0]
                assert table[row, :num_blocks].tolist() == expected[:num_blocks]
                for page in map(int, expected[:num_blocks]):
                    assert 0 <= page < view.shape[0]
                    addresses.add(view.data_ptr() + page * view.stride(0))
        num_pages = sum(mgr.kv_cache_map[rid].num_blocks for rid in request_ids)
        assert len(addresses) == DRAFT_LAYERS * num_pages
    finally:
        for request in requests:
            mgr.free_resources(request)
        mgr.shutdown()


@needs_cuda
def test_disaggregated_page_tables_skip_the_drafter_layers(monkeypatch):
    """The generation server's page table names the drafter's layers with ids the context server
    does not have, and matches every other attention view."""
    gen = _manager(monkeypatch)
    try:
        gen_table = build_page_table_from_manager(gen)
    finally:
        gen.shutdown()
    ctx = _manager(monkeypatch, role="context", manager_cls=KDAHybridCacheManagerV2, draft_layers=0)
    try:
        ctx_table = build_page_table_from_manager(ctx)
    finally:
        ctx.shutdown()
    ctx_layers = get_layer_to_layer_group(ctx_table)
    private = set()
    for group in gen_table.layer_groups:
        if isinstance(group, MambaLayerGroup):
            continue
        assert isinstance(group, AttentionLayerGroup)
        ids = [int(layer.global_layer_id) for layer in group.local_layers]
        if min(ids) >= _PRIVATE_DRAFT_TRANSFER_ID_BASE:
            private.update(ids)
            assert not group.cp_as_tp
            assert not set(ids) & set(ctx_layers)
            continue
        for view in group.pool_views:
            assert set(get_pool_view_global_layer_ids(view, group)) <= set(ctx_layers)
    assert len(private) == DRAFT_LAYERS
    assert sum(isinstance(group, MambaLayerGroup) for group in gen_table.layer_groups) == 1


@needs_cuda
@pytest.mark.parametrize("ctx_dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_context_server_with_another_kda_state_dtype_is_refused_when_paired(monkeypatch, ctx_dtype):
    """The KDA state dtype must equal the context server's. The deployment check cannot see the
    context server's configuration; the transceiver's peer check refuses the pair instead."""
    from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
    from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo

    gen = _manager(monkeypatch, ssm_dtype=torch.bfloat16)
    try:
        gen_info = RankInfo.from_kv_cache_manager("gen", gen, device_id=0)
    finally:
        gen.shutdown()
    ctx = _manager(
        monkeypatch,
        role="context",
        manager_cls=KDAHybridCacheManagerV2,
        draft_layers=0,
        ssm_dtype=ctx_dtype,
    )
    try:
        ctx_info = RankInfo.from_kv_cache_manager("ctx", ctx, device_id=0)
    finally:
        ctx.shutdown()
    pairs = [(ctx_info, gen_info), (gen_info, ctx_info)]
    for self_info, peer_info in pairs:
        if ctx_dtype == torch.bfloat16:
            MambaPolicy.validate_peer_compatible(
                self_info, peer_info, self_info.page_table, peer_info.page_table
            )
        else:
            with pytest.raises(ValueError, match="mamba_ssm_cache_dtype"):
                MambaPolicy.validate_peer_compatible(
                    self_info, peer_info, self_info.page_table, peer_info.page_table
                )


# ---------------------------------------------------------------------------- KDA checkpoints


@needs_cuda
@pytest.mark.parametrize("ssm_dtype", [torch.bfloat16, torch.float32])
def test_checkpoints_seed_select_and_commit(monkeypatch, ssm_dtype):
    mgr = _manager(monkeypatch, ssm_dtype=ssm_dtype)
    request = _request(201, PAGE + 3)
    try:
        assert mgr.uses_kda_checkpoints
        state = mgr._speculative_state
        assert state.prev_num_accepted_tokens is mgr.prev_num_accepted_tokens
        assert state._stacked_seed is not None
        layout = state.checkpoint_layout
        heads, head_dim = SMALL["heads"], SMALL["head_dim"]
        assert layout == kda_checkpoint_layout(K, heads, head_dim, 3, ssm_dtype, torch.bfloat16)
        _admit(mgr, request)
        slot = mgr._request_id_to_state_index[request.py_request_id]
        kda_layers = [layer for layer, is_kda in enumerate(SMALL["kda_mask"]) if is_kda]
        generator = torch.Generator(device="cuda").manual_seed(2608)

        def rand_like(tensor):
            return torch.randn(tensor.shape, generator=generator, device="cuda").to(tensor.dtype)

        live = {}
        for layer in kda_layers:
            ssm, conv = mgr.get_ssm_states(layer), mgr.get_conv_states(layer)
            ssm[slot] = rand_like(ssm[slot])
            conv[slot] = rand_like(conv[slot])
            live[layer] = (ssm[slot].clone(), conv[slot].clone())
        mgr.prev_num_accepted_tokens[slot] = 5
        mgr.seed_kda_replay_caches_for_disagg_gen([request.py_request_id])
        torch.cuda.synchronize()
        assert mgr.prev_num_accepted_tokens[slot].item() == 0
        for offset, layer in enumerate(kda_layers):
            views = state.pool_layers[offset]
            torch.testing.assert_close(views["kda_ckpt"][slot, 0], live[layer][0], rtol=0, atol=0)
            torch.testing.assert_close(
                views["kda_vconv"][slot, :, :3], live[layer][1], rtol=0, atol=0
            )

        # The acceptance records 3 accepted drafts; the indices select checkpoint 3.
        mgr.get_state_indices([request.py_request_id], [False])
        slots = torch.tensor([slot], dtype=torch.int32, device="cuda")
        metadata = SimpleNamespace(num_seqs=1, num_contexts=0)
        accepted = torch.tensor([4], dtype=torch.int32, device="cuda")
        mgr.update_mamba_states(metadata, accepted, state_indices=slots)
        torch.cuda.synchronize()
        assert mgr.prev_num_accepted_tokens[slot].item() == 3
        rows, counts = mgr.checkpoint_indices(slots)
        assert counts.tolist() == [4]
        position_rows = state.checkpoint_header_units + torch.arange(K + 1) * (
            state.checkpoint_state_units
        )
        assert rows[0].tolist() == (slot * state.checkpoint_slot_units + position_rows).tolist()
        written = {}
        for offset, layer in enumerate(kda_layers):
            views = state.pool_layers[offset]
            views["kda_ckpt"][slot, 3] = rand_like(views["kda_ckpt"][slot, 3])
            views["kda_vconv"][slot] = rand_like(views["kda_vconv"][slot])
            written[layer] = (views["kda_ckpt"][slot, 3].clone(), views["kda_vconv"][slot].clone())
            flat = mgr.kda_checkpoint_views(layer)
            for position in range(K + 1):
                torch.testing.assert_close(
                    flat.state_flat[rows[0, position]],
                    views["kda_ckpt"][slot, position],
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(
                flat.conv_flat[rows[0, 0]], views["kda_vconv"][slot], rtol=0, atol=0
            )
            caches = mgr.kda_kernel_caches(layer)
            assert [t.data_ptr() for t in caches] == [
                flat.conv_flat.data_ptr(),
                flat.state_flat.data_ptr(),
            ]
        chain_slots = torch.zeros((1, K + 1), dtype=torch.int32, device="cuda")
        chain_counts = torch.zeros(1, dtype=torch.int32, device="cuda")
        K3UllKdaState(mgr).indices(slots, chain_slots, chain_counts)
        assert chain_slots.tolist() == rows.tolist() and chain_counts.tolist() == [4]

        mgr.commit_kda_checkpoints(slots)
        torch.cuda.synchronize()
        for layer in kda_layers:
            ckpt, vconv = written[layer]
            torch.testing.assert_close(mgr.get_ssm_states(layer)[slot], ckpt.to(ssm_dtype))
            torch.testing.assert_close(mgr.get_conv_states(layer)[slot], vconv[:, 3:6])
        assert mgr.prev_num_accepted_tokens[slot].item() == 3
        assert isinstance(mgr.mamba_layer_cache(kda_layers[0]).temporal, torch.Tensor)
    finally:
        mgr.free_resources(request)
        mgr.shutdown()


@needs_cuda
def test_kimi_k3_geometry_at_helix16(monkeypatch):
    """The real Kimi K3 layer layout on one Helix16 rank: 69 KDA layers of 6 local heads, 24 FP4
    MLA layers, 5 drafter layers; checkpoints and drafter pages bind at a small token budget."""
    mgr = _manager(
        monkeypatch,
        geometry=K3,
        cp_size=16,
        draft_layers=5,
        max_batch_size=4,
        max_tokens=64 * PAGE * 16,
        max_seq_len=16 * PAGE * 16,
    )
    try:
        assert mgr.local_num_mamba_layers == 69
        assert mgr.ssm_state_shape == [6, 128, 128]
        state = mgr._speculative_state
        layout = kda_checkpoint_layout(K, 6, 128, 3, torch.bfloat16, torch.bfloat16)
        assert state.checkpoint_layout == layout
        assert len(state.checkpoint_views) == 69
        assert state._stacked_seed is not None
        capacity = mgr.prev_num_accepted_tokens.shape[0]
        assert capacity >= 4 + mgr._num_reserved_dummy_slots
        assert state.checkpoint_unit_bytes == 256
        assert len(mgr.k3_ull_draft_layer_ids) == 5
        assert mgr.k3_ull_draft_layer_ids[0] == 93
        scale = int(mgr.index_scales[mgr.k3_ull_draft_pool_id])
        assert scale == mgr.get_layer_page_index_scale(93)
        assert mgr._helix_cp_size == 16
        # Bytes of one state slot: live states and the checkpoints of every layer, one count.
        per_layer = mgr.ssm_bytes + mgr.conv_bytes + layout.nbytes
        assert mgr._mamba_state_bytes_per_slot() == 69 * per_layer + _KDA_REPLAY_COUNT_BYTES
        assert math.isclose(layout.nbytes / 2**20, 1.544, rel_tol=1e-3)
    finally:
        mgr.shutdown()
