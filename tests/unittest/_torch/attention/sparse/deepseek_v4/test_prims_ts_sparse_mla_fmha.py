# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the PrimTS native sparse MLA FMHA library (DeepSeek-V4, SM100)."""

import gc
import math
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fmha import registry
from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
    PrimsTSSparseMlaFmha,
    get_prims_ts_toolchain_unsupported_reason,
)
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._utils import get_sm_version

from ..test_sparse_mla_forward import HAS_FLASH_MLA
from ..test_sparse_mla_forward import (
    test_forward_sparse_mla_unified as _run_unified_sparse_mla_forward,
)

LIB_NAME = "prims_ts_sparse_mla"
LATENT = 512
ROPE = 64
BLOCK = 128


@pytest.fixture(autouse=True)
def _strict_precompile_workers(monkeypatch):
    """A precompile worker failure is an error here, not a logged fallback."""
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import _workspace_size

    monkeypatch.setenv("TLLM_PRIMTS_WARM_STRICT", "1")
    _workspace_size.cache_clear()
    yield
    _workspace_size.cache_clear()


requires_sm100_or_sm103 = pytest.mark.skipif(
    get_sm_version() not in (100, 103), reason="PrimTS sparse MLA requires SM100 or SM103"
)


def _skip_unless_toolchain() -> None:
    """Skip the tests that need the library to actually serve a batch."""
    if get_sm_version() != 100:
        pytest.skip("PrimTS sparse MLA serves SM100 only (SM103 is not yet qualified)")
    reason = get_prims_ts_toolchain_unsupported_reason()
    if reason is not None:
        pytest.skip(reason)


@pytest.mark.cpu_only
def test_registry_entry_is_default_before_fallback(monkeypatch) -> None:
    """The library ships enabled and ahead of the TRTLLM-Gen fallback.

    Its ``is_available`` restricts it to DeepSeek-V4 on SM100, so being
    in the default set changes nothing for other models or architectures.
    """
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    assert registry.FMHA_LIBS[LIB_NAME] is PrimsTSSparseMlaFmha
    assert LIB_NAME in registry.DEFAULT_FMHA_LIBS
    names = registry.DEFAULT_FMHA_LIBS
    assert names.index(LIB_NAME) < names.index("trtllm_gen")
    assert PrimsTSSparseMlaFmha in registry.get_enabled_fmha_lib_classes()
    monkeypatch.setenv("TLLM_FMHA_LIBS", f"-{LIB_NAME}")
    assert PrimsTSSparseMlaFmha not in registry.get_enabled_fmha_lib_classes()


@pytest.mark.cpu_only
def test_sm103_stays_on_the_fallback_until_qualified(monkeypatch) -> None:
    """B300/GB300 report an SM reason; SM100 proceeds to the shape and toolchain checks.

    The vendored kernels admit SM103 through their architecture guard, but they
    are signed off on SM100 only, so the adapter keeps SM103 on TRTLLM-Gen.
    """
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla as mod

    attn = SimpleNamespace(
        use_fp8_ds_mla=False,
        kv_cache_dtype="auto",
        _uses_nvfp4_compress=False,
        kv_lora_rank=448,
        qk_rope_head_dim=64,
        head_dim=512,
        num_heads=16,
    )
    monkeypatch.setattr(mod, "get_sm_version", lambda: 103)
    assert "SM103" in PrimsTSSparseMlaFmha._unavailable_reason(attn)
    monkeypatch.setattr(mod, "get_sm_version", lambda: 90)
    assert "requires SM100" in PrimsTSSparseMlaFmha._unavailable_reason(attn)
    monkeypatch.setattr(mod, "get_sm_version", lambda: 100)
    reason = PrimsTSSparseMlaFmha._unavailable_reason(attn)
    assert reason is None or reason == get_prims_ts_toolchain_unsupported_reason()


@pytest.mark.cpu_only
def test_softmax_scale_follows_qk_head_dim() -> None:
    """The scale uses ``qk_nope + qk_rope`` like attentionOp.cpp, not the 512 latent.

    DeepSeek-V4 checkpoints have 448 + 64 = 512, so only a narrower nope width
    (the 128 + 64 scenario of ``test_deepseek_v4_sparse_mla``) tells the two apart.
    """
    attn = SimpleNamespace(qk_nope_head_dim=128, qk_rope_head_dim=64, q_scaling=0.5336)
    expected = 1.0 / (0.5336 * math.sqrt(192.0))
    assert PrimsTSSparseMlaFmha._softmax_scale(attn) == pytest.approx(expected, rel=1e-12)
    attn = SimpleNamespace(qk_nope_head_dim=448, qk_rope_head_dim=64, q_scaling=1.0)
    assert PrimsTSSparseMlaFmha._softmax_scale(attn) == pytest.approx(LATENT**-0.5, rel=1e-12)


@requires_sm100_or_sm103
def test_pool_view_cache_follows_the_owning_manager() -> None:
    """A new cache manager gets fresh pool views, even at the old manager's address.

    The views wrap the raw pool base pointer, so a view cached for a freed
    manager would alias released memory. The cache is owned through a weak
    reference and dropped whenever the owner changes.
    """
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
        DeepseekV4AttentionType,
    )

    class _Owner:  # weak-referenceable stand-ins for TrtllmAttention / the manager
        pool: torch.Tensor
        swa_pool_ptr: int
        compress_pool_ptrs: dict[int, int]
        pp_layers: list[int]
        _compress_ratios: dict[int, int]
        dtype: torch.dtype
        get_buffers: Callable[[int, DeepseekV4AttentionType], torch.Tensor]

    def make_manager(rows: int) -> _Owner:
        manager = _Owner()
        manager.pool = torch.empty(rows, 1, LATENT, dtype=torch.bfloat16, device="cuda")
        manager.swa_pool_ptr = manager.pool.data_ptr()
        manager.compress_pool_ptrs = {}
        manager.pp_layers = [0]
        manager._compress_ratios = {0: 4}
        manager.dtype = torch.bfloat16
        manager.get_buffers = lambda layer, attn_type: manager.pool
        return manager

    def covers(view: torch.Tensor, rows: int) -> bool:
        return tuple(view.shape[1:]) == (1, LATENT) and view.shape[0] >= rows

    attn = _Owner()
    fmha = PrimsTSSparseMlaFmha(attn)
    first = make_manager(8)
    view = fmha._pool_view(first, DeepseekV4AttentionType.SWA, 1)
    assert view.data_ptr() == first.swa_pool_ptr
    assert covers(view, 8)
    assert fmha._pool_view(first, DeepseekV4AttentionType.SWA, 1) is view

    second = make_manager(16)
    other = fmha._pool_view(second, DeepseekV4AttentionType.SWA, 1)
    assert other is not view
    assert other.data_ptr() == second.swa_pool_ptr
    assert covers(other, 16)
    assert fmha._pool_views_owner() is second

    del second
    gc.collect()
    assert fmha._pool_views_owner() is None
    third = make_manager(4)
    assert covers(fmha._pool_view(third, DeepseekV4AttentionType.SWA, 1), 4)


@requires_sm100_or_sm103
def test_pool_view_covers_rows_a_rebalance_grows_into(monkeypatch) -> None:
    """A cached pool view keeps covering a pool that KV pool rebalancing grows in place.

    The kernel bounds every read by the view's rows, and the view is cached (and
    captured by decode CUDA graphs) for the manager's lifetime. A view sized to
    the buffers at first use would cut off the rows a later in-place grow adds,
    which silently drops them from attention.
    """
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
        DeepseekV4AttentionType,
    )

    class _Owner:  # weak-referenceable stand-in for TrtllmAttention
        pass

    class _Manager:
        """Weak-referenceable DeepseekV4CacheManager stand-in: the fields ``_pool_view`` reads."""

        def __init__(self, storage: torch.Tensor) -> None:
            self.storage = storage
            self.live_rows = 8
            self.swa_pool_ptr = storage.data_ptr()
            self.compress_pool_ptrs = {4: storage.data_ptr()}
            self.pp_layers = [0]
            self._compress_ratios = {0: 4}
            self.dtype = torch.bfloat16
            self.enable_kv_pool_rebalance = True

        def get_buffers(self, layer: int, attn_type: object) -> torch.Tensor:
            # VMM growth keeps the base address and extends the buffer behind it.
            return self.storage[: self.live_rows]

    manager = _Manager(torch.empty(64, 1, LATENT, dtype=torch.bfloat16, device="cuda"))
    storage = manager.storage

    fmha = PrimsTSSparseMlaFmha(_Owner())
    for attn_type, ratio in (
        (DeepseekV4AttentionType.SWA, 1),
        (DeepseekV4AttentionType.COMPRESS, 4),
    ):
        manager.live_rows = 8
        view = fmha._pool_view(manager, attn_type, ratio)
        rows_at_first_use = view.shape[0]
        manager.live_rows = 64
        assert fmha._pool_view(manager, attn_type, ratio) is view
        assert view.data_ptr() == storage.data_ptr()
        assert view.shape[0] == rows_at_first_use >= 64
        assert view.shape[0] <= (1 << 31) - 2

    # Without rebalancing the pools keep their startup size: the view is the buffers.
    manager.enable_kv_pool_rebalance = False
    manager.live_rows = 8
    fmha = PrimsTSSparseMlaFmha(_Owner())
    for attn_type, ratio in (
        (DeepseekV4AttentionType.SWA, 1),
        (DeepseekV4AttentionType.COMPRESS, 4),
    ):
        assert tuple(fmha._pool_view(manager, attn_type, ratio).shape) == (8, 1, LATENT)

    # A bound past the int32 row range clamps one row below what the PrimTS wrapper accepts.
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla as mod

    monkeypatch.setattr(mod, "get_current_kv_pool_growth_bound_bytes", lambda: 1 << 50)
    manager.enable_kv_pool_rebalance = True
    fmha = PrimsTSSparseMlaFmha(_Owner())
    view = fmha._pool_view(manager, DeepseekV4AttentionType.SWA, 1)
    assert view.shape[0] == (1 << 31) - 2


@requires_sm100_or_sm103
def test_plans_are_shared_through_the_metadata_cache(monkeypatch) -> None:
    """Layers with one static profile share one plan via ``metadata.fmha_plan_caches``.

    The plan owns the kernel workspace, so caching it per layer would keep one
    workspace per layer per CUDA-graph geometry; the metadata cache (the
    convention of the block-sparse and FlashInfer wrappers) keeps one per
    profile, and layers sharing a metadata object run serially.
    """
    import gc
    import weakref

    import tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode as mla_decode

    planned = []

    class _FakeWrapper:
        def __init__(self, workspace_buffer=None):
            self.workspace_buffer = workspace_buffer

        def plan(self, device, rows, heads, **kwargs):
            planned.append((device, rows, heads, kwargs, weakref.ref(self.workspace_buffer)))

    def fake_resolve(device, rows, heads, **kwargs):
        return 1024 * (1 + kwargs["max_extra_topk"] // 256)

    monkeypatch.setattr(mla_decode, "BatchSparseMLADecodePagedTSWrapper", _FakeWrapper)
    monkeypatch.setattr(mla_decode, "get_prims_ts_sparse_mla_decode_workspace_size", fake_resolve)

    class _Attn:  # weak-referenceable stand-in for TrtllmAttention
        num_heads = 16
        attn_layer_config = SimpleNamespace(
            sparse_attention_config=SimpleNamespace(
                window_size=128, enable_kv_cache_offload=False, enable_heuristic_topk=False
            )
        )

    attn_a, attn_b = _Attn(), _Attn()
    layer_a, layer_b = PrimsTSSparseMlaFmha(attn_a), PrimsTSSparseMlaFmha(attn_b)
    metadata = SimpleNamespace(fmha_plan_caches={})
    profile = dict(
        metadata=metadata,
        device=torch.device("cuda"),
        rows=4,
        extra=256,
        q_dtype=torch.bfloat16,
        has_sinks=False,
        fused_groups=None,
    )
    plan_a = layer_a._get_plan(**profile)
    plan_b = layer_b._get_plan(**profile)
    assert plan_a is plan_b
    assert len(planned) == 1
    assert planned[0][3]["max_topk"] == 128 and planned[0][3]["max_extra_topk"] == 256
    # DeepSeek-V4's index producers emit valid prefixes, so the plan promises
    # them unless KV-cache offload (which masks non-resident pages to -1 in
    # place) or heuristic top-k is on; see test_plan_keeps_the_hole_checking_path.
    assert planned[0][3]["assume_valid_prefix"] is True
    cache = metadata.fmha_plan_caches[PrimsTSSparseMlaFmha.PLAN_CACHE_KEY]
    assert list(cache.values()) == [plan_a]
    workspace = metadata.fmha_plan_caches[PrimsTSSparseMlaFmha.WORKSPACE_CACHE_KEY]["buffer"]
    assert planned[0][4]() is workspace and workspace.numel() == 2048

    # A smaller profile reuses the shared workspace; a larger one grows it and evicts
    # uncaptured stale plans so old workspace storages are freed before allocating the replacement.
    smaller = layer_a._get_plan(**{**profile, "extra": 0})
    assert smaller is not plan_a and planned[1][4]() is workspace
    old_ws_ref = weakref.ref(workspace)
    del plan_a, plan_b, smaller, workspace

    orig_empty = torch.empty
    old_alive_at_alloc = []

    def _checked_empty(*args, **kwargs):
        gc.collect()
        old_alive_at_alloc.append(old_ws_ref() is not None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _checked_empty)
    larger = layer_b._get_plan(**{**profile, "extra": 512})
    monkeypatch.setattr(torch, "empty", orig_empty)
    grown = metadata.fmha_plan_caches[PrimsTSSparseMlaFmha.WORKSPACE_CACHE_KEY]["buffer"]
    assert old_alive_at_alloc == [False]
    assert old_ws_ref() is None
    assert planned[2][4]() is grown and grown.numel() == 3072
    assert len(planned) == 3 and list(cache.values()) == [larger]
    # Re-requesting the smaller profile now binds it to the grown workspace too.
    plan_a_rebuilt = layer_a._get_plan(**profile)
    assert plan_a_rebuilt in cache.values() and planned[3][4]() is grown and len(cache) == 2

    # CUDA-graph metadata preserves prior plans when the workspace grows so captured
    # graph addresses stay valid.
    graph_meta = SimpleNamespace(fmha_plan_caches={}, is_cuda_graph=True)
    graph_profile = {**profile, "metadata": graph_meta}
    g_small = layer_a._get_plan(**graph_profile)
    g_old_ref = weakref.ref(
        graph_meta.fmha_plan_caches[PrimsTSSparseMlaFmha.WORKSPACE_CACHE_KEY]["buffer"]
    )
    g_large = layer_b._get_plan(**{**graph_profile, "extra": 512})
    graph_cache = graph_meta.fmha_plan_caches[PrimsTSSparseMlaFmha.PLAN_CACHE_KEY]
    assert g_old_ref() is not None
    assert (
        len(graph_cache) == 2
        and g_small in graph_cache.values()
        and g_large in graph_cache.values()
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "compress_ratio, offload, has_arena, rejected",
    [
        (4, True, True, False),
        (4, True, False, True),
        (4, False, False, False),
        (128, True, False, False),
    ],
)
def test_offloaded_compressed_rows_need_their_arena(
    compress_ratio, offload, has_arena, rejected
) -> None:
    """An offloaded ratio-4 layer is served from its sparse cache arena, so it is
    rejected only when the offload state has no arena for it. Other layers keep
    their compress pool whether or not offload is on."""

    class _Attn:
        attn_layer_config: SimpleNamespace
        layer_idx: int

    attn = _Attn()
    attn.attn_layer_config = SimpleNamespace(compress_ratio=compress_ratio)
    attn.layer_idx = 3
    library = PrimsTSSparseMlaFmha(attn)
    metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(swa_pool_ptr=0, get_sparse_compress_buffers=None),
        sparse_offload_state=(
            SimpleNamespace(layers={3: object()} if has_arena else {}) if offload else None
        ),
        # Rejected by the next check, so a layer that passes the arena check stops there.
        beam_width=2,
    )
    reason = library._unsupported_reason(
        SimpleNamespace(device=torch.device("cuda"), ndim=2),
        None,
        None,
        metadata,
        SimpleNamespace(attention_input_type=AttentionInputType.generation_only),
    )
    if rejected:
        assert reason == "the offloaded layer has no sparse cache arena."
    else:
        assert reason == "beam search is not supported."


@requires_sm100_or_sm103
@pytest.mark.parametrize("offload, heuristic_topk", [(True, False), (False, True)])
def test_plan_keeps_the_hole_checking_path(monkeypatch, offload, heuristic_topk) -> None:
    """Offload (pages masked to -1 in place) and the heuristic GVR top-k (pads from its
    own candidate count) can leave -1 inside a live prefix, so no prefix promise."""
    import tensorrt_llm._torch.attention.backends.prims_ts.mla_decode as mla_decode

    planned = []

    class _FakeWrapper:
        def __init__(self, workspace_buffer=None):
            pass

        def plan(self, device, rows, heads, **kwargs):
            planned.append(kwargs)

    monkeypatch.setattr(mla_decode, "BatchSparseMLADecodePagedTSWrapper", _FakeWrapper)
    monkeypatch.setattr(
        mla_decode, "get_prims_ts_sparse_mla_decode_workspace_size", lambda *a, **k: 1024
    )

    class _Attn:
        num_heads = 16
        attn_layer_config = SimpleNamespace(
            sparse_attention_config=SimpleNamespace(
                window_size=128,
                enable_kv_cache_offload=offload,
                enable_heuristic_topk=heuristic_topk,
            )
        )

    attn = _Attn()  # the library only holds a weak reference to its attention module
    PrimsTSSparseMlaFmha(attn)._get_plan(
        metadata=SimpleNamespace(fmha_plan_caches={}),
        device=torch.device("cuda"),
        rows=4,
        extra=256,
        q_dtype=torch.bfloat16,
        has_sinks=False,
        fused_groups=None,
    )
    assert planned[0]["assume_valid_prefix"] is False


def _rope_table(max_positions: int, device: torch.device) -> torch.Tensor:
    """Forward [cos(32), sin(32)] rows, the layout both kernels consume."""
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, ROPE, 2, dtype=torch.float32, device=device) / ROPE)
    )
    angles = torch.outer(torch.arange(max_positions, dtype=torch.float32, device=device), inv_freq)
    return torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()


def _random_indices(rows: int, capacity: int, pool_rows: int, device: torch.device):
    lengths = torch.randint(1, capacity + 1, (rows,), dtype=torch.int32, device=device)
    indices = torch.randint(0, pool_rows, (rows, capacity), dtype=torch.int32, device=device)
    inactive = torch.arange(capacity, device=device)[None, :] >= lengths[:, None]
    indices[inactive] = -1
    return indices, lengths


def _two_source_case(rows: int, heads: int, topk: int, extra_topk: int, device, dtype):
    """Pools, query and two index sets for one two-source BF16/FP8 attention."""
    pool_rows, extra_rows = 2048, 1024
    pool = torch.randn(pool_rows, 1, LATENT, dtype=torch.bfloat16, device=device).to(dtype)
    extra_pool = torch.randn(extra_rows, 1, LATENT, dtype=torch.bfloat16, device=device).to(dtype)
    query = (torch.randn(rows, 1, heads, LATENT, dtype=torch.bfloat16, device=device) * 0.5).to(
        dtype
    )
    sets = []
    for _ in range(2):
        indices, lengths = _random_indices(rows, topk, pool_rows, device)
        extra_indices, extra_lengths = _random_indices(rows, extra_topk, extra_rows, device)
        sets.append((indices, lengths, extra_indices, extra_lengths))
    return pool, extra_pool, query, sets


class _OffloadAttn:
    """A ratio-4 BF16 DeepSeek-V4 layer, as much of it as the adapter's forward reads."""

    num_heads = 16
    layer_idx = 0
    qk_nope_head_dim = 448
    qk_rope_head_dim = ROPE
    q_scaling = 1.0

    def __init__(self, offload: bool):
        self.attn_layer_config = SimpleNamespace(
            compress_ratio=4,
            sparse_attention_config=SimpleNamespace(
                window_size=BLOCK, enable_kv_cache_offload=offload, enable_heuristic_topk=False
            ),
        )


class _WeakrefableNamespace(SimpleNamespace):
    """A manager stand-in; the adapter's pool-view cache holds its owner weakly."""


def _run_adapter(attn, manager, query, indices, lengths, extra_lengths, offload_layers):
    """Run the adapter's forward on one generation-only BF16 batch and return the output."""
    rows, heads = query.shape[0], attn.num_heads
    metadata = SimpleNamespace(
        kv_cache_manager=manager,
        num_ctx_tokens=0,
        num_tokens=rows,
        fmha_plan_caches={},
        token_positions_cuda=torch.zeros(rows, dtype=torch.int32, device=query.device),
        sparse_mla_swa_lens=lengths,
        sparse_mla_extra_lens={attn.attn_layer_config.compress_ratio: extra_lengths},
        max_compressed_indices={attn.attn_layer_config.compress_ratio: indices.shape[1] - BLOCK},
        sparse_offload_state=(
            SimpleNamespace(layers=offload_layers) if offload_layers is not None else None
        ),
    )
    output = torch.empty(rows, heads * LATENT, dtype=torch.bfloat16, device=query.device)
    fwd = SimpleNamespace(
        sparse_runtime_params=SimpleNamespace(sparse_attn_indices=indices),
        output=output,
        enable_dsv4_epilogue_fusion=False,
        quant_q_buffer=None,
        attention_sinks=None,
        output_sf=None,
        out_scale=None,
        dsv4_inv_rope_cos_sin_cache=None,
    )
    PrimsTSSparseMlaFmha(attn).forward(query, None, None, metadata, fwd)
    torch.cuda.synchronize()
    return output


@requires_sm100_or_sm103
def test_offloaded_layer_reads_the_sparse_cache_arena(monkeypatch):
    """With offload, the compressed slots are rows of the layer's sparse cache arena.

    The same compressed rows are scattered into an arena whose other rows are
    noise, and the indices are remapped to their arena rows. PrimTS must read the
    arena through the manager's view and match the same attention over the
    compress pool. One live arena slot is a -1 hole, which offload produces and
    the kernel must mask; the reference drops that slot instead.
    """
    _skip_unless_toolchain()
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
        DeepseekV4AttentionType,
    )

    # Request validation is covered elsewhere; this test
    # pins down which pool the compressed indices address.
    monkeypatch.setattr(PrimsTSSparseMlaFmha, "_check_request", lambda *args: None)

    torch.manual_seed(11)
    device = torch.device("cuda")
    rows, extra_topk, pool_rows, arena_rows = 6, 256, 1024, 1536
    heads = _OffloadAttn.num_heads
    swa = torch.randn(2048, 1, LATENT, dtype=torch.bfloat16, device=device)
    compress = torch.randn(pool_rows, 1, LATENT, dtype=torch.bfloat16, device=device)
    # Noise an order of magnitude larger than the real rows, so reading the
    # wrong arena row cannot go unnoticed.
    arena = torch.randn(arena_rows, 1, LATENT, dtype=torch.bfloat16, device=device) * 8
    arena_row_of = torch.randperm(arena_rows, device=device)[:pool_rows].to(torch.int32)
    arena[arena_row_of.long()] = compress
    query = torch.randn(rows, heads * LATENT, dtype=torch.bfloat16, device=device) * 0.5

    swa_indices, lengths = _random_indices(rows, BLOCK, swa.shape[0], device)
    extra_indices, extra_lengths = _random_indices(rows, extra_topk, pool_rows, device)
    extra_lengths.clamp_(min=2)
    extra_indices[:, :2] = torch.randint(0, pool_rows, (rows, 2), dtype=torch.int32, device=device)

    manager = _WeakrefableNamespace(
        dtype=torch.bfloat16,
        swa_pool_ptr=swa.data_ptr(),
        compress_pool_ptrs={4: compress.data_ptr()},
        pp_layers=[0],
        _compress_ratios={0: 4},
        get_buffers=lambda layer, attn_type: (
            swa if attn_type == DeepseekV4AttentionType.SWA else compress
        ),
        get_sparse_compress_buffers=lambda layer: (arena, None),
    )

    # Arena run: remap every live compressed slot, then punch a hole in slot 0
    # of row 0, which stays inside its live prefix.
    arena_extra = torch.where(
        extra_indices >= 0, arena_row_of[extra_indices.clamp(min=0).long()], extra_indices
    )
    arena_extra[0, 0] = -1
    offload_attn = _OffloadAttn(offload=True)
    got = _run_adapter(
        offload_attn,
        manager,
        query,
        torch.cat([swa_indices, arena_extra], dim=1).contiguous(),
        lengths,
        extra_lengths,
        offload_layers={0: object()},
    )

    # Reference: the compress pool, with row 0's hole removed from its prefix.
    ref_extra = extra_indices.clone()
    ref_extra[0, :-1] = extra_indices[0, 1:].clone()
    ref_extra[0, -1] = -1
    ref_extra_lengths = extra_lengths.clone()
    ref_extra_lengths[0] -= 1
    pool_attn = _OffloadAttn(offload=False)
    ref = _run_adapter(
        pool_attn,
        manager,
        query,
        torch.cat([swa_indices, ref_extra], dim=1).contiguous(),
        lengths,
        ref_extra_lengths,
        offload_layers=None,
    )
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.fixture
def isolated_prims_ts_disk_cache(monkeypatch, tmp_path):
    reason = get_prims_ts_toolchain_unsupported_reason()
    if reason is not None:
        pytest.skip(reason)

    from flashinfer.jit import env as jit_env

    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode

    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    relative = jit_env.FLASHINFER_JIT_DIR.relative_to(jit_env.FLASHINFER_CACHE_DIR)
    monkeypatch.setattr(
        jit_env, "FLASHINFER_JIT_DIR", tmp_path / ".cache" / "flashinfer" / relative
    )
    mla_decode.get_compiled_mla_decode.cache_clear()
    yield
    mla_decode.get_compiled_mla_decode.cache_clear()


@requires_sm100_or_sm103
@pytest.mark.usefixtures("isolated_prims_ts_disk_cache")
def test_reloaded_kernel_accepts_the_same_launch(monkeypatch):
    """A kernel reloaded from the persistent compile cache runs the adapter's launch.

    CI processes always compile cold, while every later process (and
    production restarts) reload the exported TVM-FFI kernels, whose positional
    entry has no Python defaults. Drop the in-process kernel memo after the
    first run so the second plan takes the reload path, and require identical
    results from validated and trusted launches.
    """
    _skip_unless_toolchain()
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode

    torch.manual_seed(1)
    device = torch.device("cuda")
    rows, heads, topk, extra_topk = 5, 64, 128, 256
    pool, extra_pool, query, sets = _two_source_case(
        rows, heads, topk, extra_topk, device, torch.bfloat16
    )
    indices, lengths, extra_indices, extra_lengths = sets[0]

    def launch(wrapper, primary, out, *, validate):
        wrapper.run(
            query,
            primary,
            indices,
            lengths,
            extra_pool,
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
            softmax_scale=LATENT**-0.5,
            output_scale=1.0,
            out=out,
            validate=validate,
        )

    def run_fresh_plan(primary):
        wrapper = mla_decode.BatchSparseMLADecodePagedTSWrapper()
        kwargs = dict(max_topk=topk, max_extra_topk=extra_topk)
        cache_info = mla_decode.get_compiled_mla_decode.cache_info()
        wrapper.plan(device, rows, heads, compile=False, **kwargs)
        spec = wrapper.state["compile_spec"]
        assert wrapper.state["compiled"] is None
        assert mla_decode.get_compiled_mla_decode.cache_info() == cache_info
        with pytest.raises(RuntimeError, match="plan\\(compile=True\\)"):
            wrapper.run(None, None, None, None)
        wrapper.plan(device, rows, heads, **kwargs)
        compiled = wrapper.state["compiled"]
        assert compiled is not None and wrapper.state["compile_spec"] == spec
        # A planning-only replan must not retain an old executable kernel.
        wrapper.plan(device, rows, heads, compile=False, **kwargs)
        assert wrapper.state["compiled"] is None
        wrapper.plan(device, rows, heads, **kwargs)
        assert wrapper.state["compiled"] is compiled
        out = torch.empty(rows, 1, heads, LATENT, dtype=torch.bfloat16, device=device)
        launch(wrapper, primary, out, validate=True)
        torch.cuda.synchronize()
        return wrapper, out

    wrapper, first = run_fresh_plan(pool)
    for _ in range(2):
        launch(wrapper, pool, first, validate=False)
    # Reuse the bound views after a data update at the same address.
    pool.neg_()
    first.fill_(torch.nan)
    launch(wrapper, pool, first, validate=False)
    previous = first.clone()
    replacement_pool = -pool
    rebound = torch.full_like(first, torch.nan)
    launch(wrapper, replacement_pool, rebound, validate=False)

    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    mla_decode.get_compiled_mla_decode.cache_clear()
    _, second = run_fresh_plan(pool)
    torch.testing.assert_close(second, previous, rtol=0, atol=0)
    _, reference = run_fresh_plan(replacement_pool)
    torch.testing.assert_close(rebound, reference, rtol=0, atol=0)
    torch.testing.assert_close(first, previous, rtol=0, atol=0)


@requires_sm100_or_sm103
def test_graph_replay_follows_new_indices_and_lengths():
    """A captured run reads the live index and length buffers on replay.

    Warm up eagerly, capture one run with ``validate=False``, swap in a second
    index set and compare the replayed output with an eager run on that set.
    """
    _skip_unless_toolchain()
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode

    torch.manual_seed(2)
    device = torch.device("cuda")
    rows, heads, topk, extra_topk = 8, 64, 128, 256
    pool, extra_pool, query, sets = _two_source_case(
        rows, heads, topk, extra_topk, device, torch.bfloat16
    )
    buffers = [tensor.clone() for tensor in sets[0]]  # fixed-address launch inputs
    indices, lengths, extra_indices, extra_lengths = buffers
    out = torch.empty(rows, 1, heads, LATENT, dtype=torch.bfloat16, device=device)
    wrapper = mla_decode.BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(device, rows, heads, max_topk=topk, max_extra_topk=extra_topk)

    def launch(validate: bool) -> None:
        wrapper.run(
            query,
            pool,
            indices,
            lengths,
            extra_pool,
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
            softmax_scale=LATENT**-0.5,
            output_scale=1.0,
            out=out,
            validate=validate,
        )

    launch(validate=True)  # eager warmup on set 0, also prepares the scalar cache
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(validate=False)
    for buffer, source in zip(buffers, sets[1]):
        buffer.copy_(source)
    graph.replay()
    torch.cuda.synchronize()
    replayed = out.clone()
    launch(validate=True)  # eager reference on set 1 through the same plan
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed, out, rtol=0, atol=0)
    assert not torch.equal(replayed, torch.zeros_like(replayed))


@pytest.mark.cpu_only
def test_request_check_runs_once_per_geometry(monkeypatch) -> None:
    """The full request re-check runs on the first call and again only when the
    request geometry changes; repeated steps of one shape skip it."""
    adapter = PrimsTSSparseMlaFmha.__new__(PrimsTSSparseMlaFmha)
    adapter._checked_key = None
    reasons = []

    def fake_reason(self, q, k, v, metadata, fwd):
        reasons.append(1)
        return None

    monkeypatch.setattr(PrimsTSSparseMlaFmha, "_unsupported_reason", fake_reason)

    def make(rows: int, width: int = 640, fusion: bool = False, ctx: int = 0):
        metadata = SimpleNamespace(num_tokens=ctx + rows, num_ctx_tokens=ctx)
        indices = torch.zeros(rows, width, dtype=torch.int32)
        output = torch.empty(rows, 64 * LATENT, dtype=torch.bfloat16)
        fwd = SimpleNamespace(
            sparse_runtime_params=SimpleNamespace(sparse_attn_indices=indices),
            output=output,
            enable_dsv4_epilogue_fusion=fusion,
            quant_q_buffer=None,
            attention_sinks=None,
            output_sf=None,
            out_scale=None,
            dsv4_inv_rope_cos_sin_cache=None,
        )
        return torch.empty(rows, 64 * LATENT, dtype=torch.bfloat16), metadata, fwd

    q, metadata, fwd = make(8)
    adapter._check_request(q, None, None, metadata, fwd)
    adapter._check_request(q, None, None, metadata, fwd)
    adapter._check_request(q, None, None, metadata, fwd)
    assert len(reasons) == 1
    q2, _, fwd2 = make(16)  # new row count on the same metadata object
    adapter._check_request(q2, None, None, metadata, fwd2)
    assert len(reasons) == 2
    adapter._check_request(q2, None, None, metadata, fwd2)
    assert len(reasons) == 2
    _, _, fwd3 = make(16, fusion=True)
    adapter._check_request(q2, None, None, metadata, fwd3)
    assert len(reasons) == 3
    adapter._check_request(q2, None, None, metadata, fwd3)
    assert len(reasons) == 3
    _, metadata4, fwd4 = make(16, fusion=True)  # only the metadata object differs
    adapter._check_request(q2, None, None, metadata4, fwd4)
    assert len(reasons) == 4

    def rejecting_reason(self, q, k, v, metadata, fwd):
        return "nope"

    monkeypatch.setattr(PrimsTSSparseMlaFmha, "_unsupported_reason", rejecting_reason)
    adapter._check_request(q2, None, None, metadata4, fwd4)  # same geometry: skipped
    q5, metadata5, fwd5 = make(4)
    with pytest.raises(RuntimeError, match="nope"):
        adapter._check_request(q5, None, None, metadata5, fwd5)


@requires_sm100_or_sm103
def test_sinks_pass_through_or_are_prepared_once_per_layer() -> None:
    """FP32 per-head sinks are passed through at a stable address; other
    dtypes are converted once per source tensor, so the kernel key keyed by the
    sinks address stays stable for every layer served by one adapter."""
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_sparse_mla as mod

    adapter = PrimsTSSparseMlaFmha.__new__(PrimsTSSparseMlaFmha)
    adapter._sinks_cache = {}
    fp32 = torch.nn.Parameter(torch.randn(64, device="cuda"), requires_grad=False)
    assert adapter._sinks(SimpleNamespace(attention_sinks=fp32)) is fp32
    assert not adapter._sinks_cache
    bf16_a = torch.randn(64, device="cuda").to(torch.bfloat16)
    bf16_b = torch.randn(64, device="cuda").to(torch.bfloat16)
    prep_a = adapter._sinks(SimpleNamespace(attention_sinks=bf16_a))
    prep_b = adapter._sinks(SimpleNamespace(attention_sinks=bf16_b))
    assert prep_a.dtype == torch.float32 and prep_a is not prep_b
    assert adapter._sinks(SimpleNamespace(attention_sinks=bf16_a)) is prep_a
    assert adapter._sinks(SimpleNamespace(attention_sinks=bf16_b)) is prep_b
    torch.testing.assert_close(prep_a, bf16_a.float())
    assert adapter._sinks(SimpleNamespace(attention_sinks=None)) is None
    assert mod._SINKS_CACHE_LIMIT >= 61


# supports_dsv4_epilogue_fusion admits only 128 heads over an FP8 cache, which
# plans an FP8 query.
@requires_sm100_or_sm103
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn], ids=["fp8"])
@pytest.mark.parametrize(
    "rows,heads,groups,topk,extra_topk",
    [
        (1, 128, 16, 128, 0),
        (5, 128, 16, 128, 512),
        (64, 128, 16, 128, 512),
    ],
)
def test_fused_output_matches_trtllm_inverse_rope_quant(
    dtype, rows, heads, groups, topk, extra_topk
):
    """The kernel's fused epilogue must reproduce TRT-LLM's inverse-RoPE + FP8 quant.

    Reference: the same attention with a BF16 output, followed by
    ``trtllm.fused_inv_rope_fp8_quant_vllm_port`` (the op the unfused DSv4
    path runs). The fused kernel quantizes from FP32 accumulators instead of
    the BF16 output, so compare dequantized values up to FP8 rounding.
    """
    _skip_unless_toolchain()
    from tensorrt_llm._torch.attention.backends.prims_ts.mla_decode import (
        BatchSparseMLADecodePagedTSWrapper,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    pool_rows, extra_rows, max_positions = 4096, 2048, 4096

    def make_pool(n):
        return (torch.randn(n, 1, LATENT, dtype=torch.bfloat16, device=device)).to(dtype)

    pool = make_pool(pool_rows)
    extra_pool = make_pool(extra_rows) if extra_topk else None
    indices, lengths = _random_indices(rows, topk, pool_rows, device)
    extra_indices, extra_lengths = (
        (None, None) if extra_topk == 0 else _random_indices(rows, extra_topk, extra_rows, device)
    )
    query = (torch.randn(rows, 1, heads, LATENT, dtype=torch.bfloat16, device=device) * 0.5).to(
        dtype
    )
    positions = torch.randint(0, max_positions, (rows,), dtype=torch.int32, device=device)
    cos_sin = _rope_table(max_positions, device)

    softmax_scale = LATENT**-0.5
    descale = 0.75 if dtype == torch.float8_e4m3fn else 1.0
    # The kernel takes the combined scales (attention x Q descale x KV descale
    # on the softmax, the KV descale on the output), as the adapter passes them.
    run_scales = dict(softmax_scale=softmax_scale * descale * descale, output_scale=descale)
    sources = dict(extra_indices=extra_indices, extra_lengths=extra_lengths) if extra_topk else {}
    plan_args = dict(max_topk=topk, max_extra_topk=extra_topk, max_q_len=1, q_dtype=dtype)

    reference = BatchSparseMLADecodePagedTSWrapper()
    reference.plan(device, rows, heads, **plan_args)
    out_bf16 = reference.run(query, pool, indices, lengths, extra_pool, **sources, **run_scales)
    heads_per_group = heads // groups
    ref_fp8, ref_scale = torch.ops.trtllm.fused_inv_rope_fp8_quant_vllm_port(
        out_bf16.view(rows, heads, LATENT),
        positions,
        cos_sin,
        groups,
        heads_per_group,
        LATENT - ROPE,
        ROPE,
        BLOCK,
        False,
    )

    fused = BatchSparseMLADecodePagedTSWrapper()
    fused.plan(
        device,
        rows,
        heads,
        output_quant_block_size=BLOCK,
        out_scale_format="fp32",
        num_output_groups=groups,
        **plan_args,
    )
    channels = heads_per_group * LATENT
    padded_rows = (rows + 3) // 4 * 4
    # The exact buffers TRT-LLM's fused DSv4 epilogue allocates.
    out_buf = torch.empty((groups, rows, channels), dtype=torch.float8_e4m3fn, device=device)
    scale_buf = torch.empty(
        (groups, channels // BLOCK, padded_rows), dtype=torch.float32, device=device
    )
    fused_out, fused_scale = fused.run(
        query,
        pool,
        indices,
        lengths,
        extra_pool,
        **sources,
        out=out_buf.transpose(0, 1),
        out_scale=scale_buf.permute(2, 0, 1)[:rows],
        token_positions=positions.view(rows, 1),
        cos_sin_cache=cos_sin,
        **run_scales,
    )
    assert fused_out.data_ptr() == out_buf.data_ptr()
    assert fused_scale.data_ptr() == scale_buf.data_ptr()
    assert ref_fp8.shape == out_buf.shape and ref_scale.shape == scale_buf.shape

    ref_scales = ref_scale[..., :rows].permute(0, 2, 1)  # [G, T, blocks]
    got_scales = scale_buf[..., :rows].permute(0, 2, 1)
    torch.testing.assert_close(got_scales, ref_scales, rtol=2e-2, atol=1e-6)

    def dequant(values, scales):
        blocks = values.float().view(groups, rows, channels // BLOCK, BLOCK)
        return (blocks * scales[..., None]).flatten(-2)

    ref = dequant(ref_fp8, ref_scales)
    got = dequant(out_buf, got_scales)
    # One E4M3 ulp is 1/8 of the magnitude. The reference rotates the
    # BF16-rounded output, so near-cancelling RoPE channels (D[448:512]) carry
    # an absolute error of a few BF16 ulps of their O(1) inputs, which the
    # kernel (rotating FP32 accumulators) does not have; that shows up as up to
    # about one quantization step of the block. Allow two steps there and half
    # a step elsewhere, on top of two relative ulps.
    block_scales = ref_scales.repeat_interleave(BLOCK, dim=-1)
    is_rope = torch.zeros(channels, dtype=torch.bool, device=device)
    is_rope.view(-1, LATENT)[:, LATENT - ROPE :] = True
    step_allowance = torch.where(is_rope, 2.0, 0.5) * block_scales
    ulp = ref.abs() * 0.125 + block_scales * 2.0**-6
    diff = (got - ref).abs()
    assert (diff <= 2.0 * ulp + step_allowance + 1e-6).all(), (
        f"max fused-vs-reference gap {diff.max().item()}"
    )
    assert diff.mean().item() <= 0.02 * ref.abs().mean().item() + 1e-6


@requires_sm100_or_sm103
@pytest.mark.skipif(not HAS_FLASH_MLA, reason="FlashMLA not available")
@pytest.mark.parametrize("library", ["prims_ts", "fallback"])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize(
    "batch_name",
    [
        "small_decode",
        "medium_decode",
        "single_decode",
        "small_mixed",
        "mixed_heavy_decode",
    ],
)
def test_forward_sparse_mla_unified_prims_ts(monkeypatch, batch_name, kv_cache_dtype, library):
    """Run the DeepSeek-V4 module test on the default library set and on the opt-out.

    ``prims_ts``: no ``TLLM_FMHA_LIBS`` override; the PrimTS library is in the
    default set and must win the generation phase on its own. ``fallback``:
    ``TLLM_FMHA_LIBS=-prims_ts_sparse_mla``, the documented opt-out, must hand
    generation back to the TRTLLM-Gen fallback (``TrtllmGenFmha``) with PrimTS
    never entered, so a regression on that path (what SM103, ``fp8_ds_mla`` and
    NVFP4 deployments run) still fails here.
    """
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType

    if library == "prims_ts":
        _skip_unless_toolchain()
        monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)
    else:
        monkeypatch.setenv("TLLM_FMHA_LIBS", f"-{LIB_NAME}")
    prims_calls: list = []
    fallback_calls: list = []
    original_forward = PrimsTSSparseMlaFmha.forward
    original_fallback = TrtllmGenFmha.forward

    def counting_forward(self, *args, **kwargs):
        prims_calls.append(1)
        return original_forward(self, *args, **kwargs)

    def counting_fallback(self, q, k, v, metadata, forward_args, *args, **kwargs):
        if (
            metadata.num_generations > 0
            and forward_args.attention_input_type != AttentionInputType.context_only
        ):
            fallback_calls.append(1)
        return original_fallback(self, q, k, v, metadata, forward_args, *args, **kwargs)

    if (library, batch_name, kv_cache_dtype) == ("prims_ts", "single_decode", "auto"):
        from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
            warmup_prims_ts_sparse_mla,
        )
        from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode

        from .. import test_sparse_mla_forward as unified

        gen = unified.forward_generation_deepseek_v4_mla

        def forward_after_warmup(mla, *, attn_metadata, **kwargs):
            compiled = mla_decode.get_compiled_mla_decode
            compiled.cache_clear()
            warmup_prims_ts_sparse_mla(mla, attn_metadata)
            warmed = compiled.cache_info()
            assert warmed.currsize > 0
            result = gen(mla, attn_metadata=attn_metadata, **kwargs)
            assert compiled.cache_info().misses == warmed.misses
            return result

        monkeypatch.setattr(unified, "forward_generation_deepseek_v4_mla", forward_after_warmup)

    monkeypatch.setattr(PrimsTSSparseMlaFmha, "forward", counting_forward)
    monkeypatch.setattr(TrtllmGenFmha, "forward", counting_fallback)
    _run_unified_sparse_mla_forward(batch_name, kv_cache_dtype, "deepseek_v4")
    if library == "prims_ts":
        assert prims_calls, "the PrimTS sparse MLA FMHA did not serve the generation phase"
    else:
        assert not prims_calls, "TLLM_FMHA_LIBS=-prims_ts_sparse_mla did not disable PrimTS"
        assert fallback_calls, "the TRTLLM-Gen fallback did not serve the generation phase"


def _dequant_fused(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize a fused DSv4 epilogue buffer.

    ``values`` is ``[G, T, C]`` E4M3 and ``scales`` is ``[G, C // 128, pad4(T)]``
    FP32, exactly as ``_create_dsv4_epilogue_buffers`` allocates them.
    """
    groups, rows, channels = values.shape
    sc = scales[..., :rows].permute(0, 2, 1)  # [G, T, blocks]
    blocks = values.float().view(groups, rows, channels // BLOCK, BLOCK)
    return (blocks * sc[..., None]).flatten(-2), sc


def _assert_fused_close(got, got_sc, ref, ref_sc, channels, device):
    """Same tolerance as the kernel-level fused test: two relative E4M3 ulps plus
    half a quantization step, two steps on the RoPE channels D[448:512]."""
    torch.testing.assert_close(got_sc, ref_sc, rtol=2e-2, atol=1e-6)
    block_scales = ref_sc.repeat_interleave(BLOCK, dim=-1)
    is_rope = torch.zeros(channels, dtype=torch.bool, device=device)
    is_rope.view(-1, LATENT)[:, LATENT - ROPE :] = True
    step_allowance = torch.where(is_rope, 2.0, 0.5) * block_scales
    diff = (got - ref).abs()
    ulp = ref.abs() / 8.0
    assert (diff <= 2.0 * ulp + step_allowance + 1e-6).all(), (
        f"max diff {diff.max().item():.4g} vs allowance "
        f"{(2.0 * ulp + step_allowance).max().item():.4g}"
    )
    assert diff.mean().item() <= 0.02 * ref.abs().mean().item() + 1e-6


@requires_sm100_or_sm103
@pytest.mark.skipif(not HAS_FLASH_MLA, reason="FlashMLA not available")
# The module fuses this epilogue only over an FP8 cache.
@pytest.mark.parametrize("kv_cache_dtype", ["fp8"])
@pytest.mark.parametrize("batch_name", ["small_decode", "medium_decode", "single_decode"])
def test_forward_sparse_mla_unified_fused_epilogue(monkeypatch, batch_name, kv_cache_dtype):
    """Module-level coverage of the fused DSv4 epilogue (production ADP path).

    ``prepare_sparse_attn_outputs`` only hands out the 3D fused buffer under
    attention-DP with 128 heads, an FP8 cache and an FP8 ``o_a_proj``, which the
    module test harness does not configure. The generation entry point
    ``forward_generation_sparse_attn`` takes ``enable_dsv4_epilogue_fusion``
    directly, so wrap the harness's call to it and, on the same prepared cache,
    metadata and inputs, additionally run the fused mode on the default library
    set: PrimTS must serve it with ``forward_args.enable_dsv4_epilogue_fusion``
    set, and its fused output must match the unfused BF16 output pushed through
    ``trtllm.fused_inv_rope_fp8_quant_vllm_port`` (the path the module takes when
    fusion is off). The harness's own reference check still runs on the unfused
    call.

    The TRTLLM-Gen fallback is not run in fused mode here: the module only
    enables the fused epilogue for it at 128 heads, and at the harness's 64
    heads its C++ op aborts the process rather than raising.
    """
    _skip_unless_toolchain()
    monkeypatch.delenv("TLLM_FMHA_LIBS", raising=False)

    from .. import test_sparse_mla_forward as harness

    original_gen = harness.forward_generation_deepseek_v4_mla
    original_forward = PrimsTSSparseMlaFmha.forward
    seen_fused_flags: list[bool] = []
    results: dict[str, object] = {}

    def spy_forward(self, q, k, v, metadata, forward_args):
        seen_fused_flags.append(bool(forward_args.enable_dsv4_epilogue_fusion))
        return original_forward(self, q, k, v, metadata, forward_args)

    _INPLACE_INPUTS = ("q", "compressed_kv", "k_pe", "latent_cache")

    def run_fused(mla, kwargs, pristine):
        # The RoPE/KV-write prologue rotates ``q`` and ``latent_cache`` in
        # place, so every call needs the inputs as they were before the first.
        fused_kwargs = dict(kwargs)
        fused_kwargs.update({k: v.clone() for k, v in pristine.items()})
        fused_kwargs["output"] = None
        fused_kwargs["enable_dsv4_epilogue_fusion"] = True
        return original_gen(mla, **fused_kwargs)

    def wrapped_gen(mla, **kwargs):
        pristine = {k: kwargs[k].clone() for k in _INPLACE_INPUTS if kwargs.get(k) is not None}
        # 1. The harness's unfused call, untouched (it validates against the
        #    Python reference afterwards).
        out = original_gen(mla, **kwargs)
        output = kwargs["output"]
        rows = output.shape[0]
        heads = mla.num_heads_tp
        groups = mla.n_local_groups
        positions = kwargs["position_ids"].view(-1).to(torch.int32)
        cos_sin = mla.inverse_rotary_emb.rotary_cos_sin
        torch.cuda.synchronize()

        # Path B: the standalone inverse-RoPE + FP8 quant op on the BF16 output.
        ref_fp8, ref_scale = torch.ops.trtllm.fused_inv_rope_fp8_quant_vllm_port(
            output.view(rows, heads, LATENT).clone(),
            positions,
            cos_sin,
            groups,
            heads // groups,
            LATENT - ROPE,
            ROPE,
            BLOCK,
            False,
        )

        # 2. Path A on the default library set: PrimTS serves the fused epilogue.
        #    (The module hands out the 3D buffer only under ADP + 128 heads + FP8,
        #    which is what production throughput configs run.)
        before = len(seen_fused_flags)
        prims_fp8, prims_scale = run_fused(mla, kwargs, pristine)
        torch.cuda.synchronize()
        assert seen_fused_flags[before:] == [True], (
            "the PrimTS sparse MLA FMHA did not serve the fused generation call"
        )

        results.update(
            rows=rows,
            heads=heads,
            groups=groups,
            ref=(ref_fp8.clone(), ref_scale.clone()),
            prims=(prims_fp8.clone(), prims_scale.clone()),
        )
        return out

    monkeypatch.setattr(PrimsTSSparseMlaFmha, "forward", spy_forward)
    monkeypatch.setattr(harness, "forward_generation_deepseek_v4_mla", wrapped_gen)
    _run_unified_sparse_mla_forward(batch_name, kv_cache_dtype, "deepseek_v4")

    assert results, "the generation phase never ran"
    assert seen_fused_flags.count(False) >= 1, "the unfused call did not reach PrimTS"
    device = results["prims"][0].device
    channels = results["heads"] // results["groups"] * LATENT

    ref, ref_sc = _dequant_fused(*results["ref"])
    got, got_sc = _dequant_fused(*results["prims"])
    assert got.shape == ref.shape
    _assert_fused_close(got, got_sc, ref, ref_sc, channels, device)


@pytest.mark.cpu_only
def test_warmup_collects_only_enabled_layer_profiles(monkeypatch) -> None:
    import builtins
    from unittest.mock import Mock

    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla as mod
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import module
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.backend import (
        DeepseekV4TrtllmAttention,
    )
    from tensorrt_llm._torch.attention.mla import MLA

    real_import = builtins.__import__

    def no_vendor_import(name, *args, **kwargs):
        assert name != "tensorrt_llm._torch.attention.backends.prims_ts"
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", no_vendor_import)
        mod._warmup_profiles([], SimpleNamespace())

    from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
    from tensorrt_llm._torch.models.modeling_utils import remove_weights

    layers = []
    for enabled, fused, sinks, dtype in (
        ("prims", True, True, torch.bfloat16),
        ("prims", False, False, torch.bfloat16),
        ("disabled", False, False, torch.bfloat16),
        ("prims", False, False, torch.float16),
        ("fallback_first", False, True, torch.bfloat16),
    ):
        attn = Mock(spec=DeepseekV4TrtllmAttention)
        attn.attn_layer_config = SimpleNamespace(compress_ratio=4)
        attn.attn_sink = object() if sinks else None
        attn.is_mla_enable = True
        libraries = [FallbackFmha(attn)] if enabled == "fallback_first" else []
        if enabled != "disabled":
            libraries.append(PrimsTSSparseMlaFmha(attn))
        attn._fmha_manager = SimpleNamespace(fmha_libs=libraries)
        layer = MLA.__new__(MLA)
        torch.nn.Module.__init__(layer)
        layer.mqa, layer.dtype = attn, dtype
        layer.o_a_proj = torch.nn.Parameter(torch.empty(1))
        layer.n_local_groups, layer.fused = 8, fused
        layer.mapping = SimpleNamespace(has_cp_helix=lambda: False)
        layers.append(layer)
    # PP keeps the backend on a remote stage's layer after stripping its parameters.
    remote = MLA.__new__(MLA)
    torch.nn.Module.__init__(remote)
    remote.mqa, remote.o_a_proj = layers[0].mqa, layers[0].o_a_proj
    remove_weights(remote)
    assert not hasattr(remote, "o_a_proj")
    layers.append(remote)
    metadata = SimpleNamespace(
        beam_width=1,
        is_cuda_graph=False,
        token_positions_cuda=SimpleNamespace(device=torch.device("cuda", 0)),
        max_compressed_indices={4: 512},
    )
    captured = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod.PrimsTSSparseMlaFmha, "_is_fp8_cache", staticmethod(lambda _: True))
    monkeypatch.setattr(module, "supports_dsv4_epilogue_fusion", lambda layer: layer.fused)
    monkeypatch.setattr(mod, "_warmup_profiles", lambda profiles, meta: captured.extend(profiles))
    mod.warmup_prims_ts_sparse_mla(SimpleNamespace(modules=lambda: iter(layers)), metadata)
    assert [(p.extra, p.q_dtype, p.has_sinks, p.fused_groups) for p in captured] == [
        (512, torch.float8_e4m3fn, True, 8),
        (512, torch.float8_e4m3fn, False, None),
        (512, torch.float8_e4m3fn, True, None),
    ]
    metadata.is_cuda_graph = True
    with pytest.raises(RuntimeError, match="outside graph capture"):
        mod.warmup_prims_ts_sparse_mla(SimpleNamespace(modules=lambda: iter(layers)), metadata)


@requires_sm100_or_sm103
def test_warmup_combines_profiles_and_loads_largest_workspace_first(monkeypatch) -> None:
    """One worker group serves all distinct layer profiles before local plan loading."""
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile as pp
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla as mod
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode

    planned, fanned, workspace_calls = [], [], []
    wrapper_type = _fake_sparse_plan(monkeypatch, planned)
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "2")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)

    def workspace_size(device, rows, heads, **kwargs):
        workspace_calls.append((rows, kwargs["max_extra_topk"]))
        return rows * kwargs["max_extra_topk"]

    monkeypatch.setattr(mla_decode, "get_prims_ts_sparse_mla_decode_workspace_size", workspace_size)
    monkeypatch.setattr(pp, "precompile_payloads", lambda payloads, **kw: fanned.append(payloads))
    attn, profile, eager = _attn_and_profile()
    lib = PrimsTSSparseMlaFmha(attn)
    profiles = [mod._PlanProfile(lib, extra=extra, **profile) for extra in (32, 512, 32)]
    mod._warmup_profiles(profiles, eager)
    assert len(fanned) == 1
    assert [(p["rows"], p["plan_kwargs"]["max_extra_topk"]) for p in fanned[0]] == [
        (20, 32),
        (15, 32),
        (7, 32),
        (20, 512),
        (15, 512),
        (7, 512),
    ]
    assert planned == [(20, 512), (15, 512), (7, 512), (20, 32), (15, 32), (7, 32)]
    workspace = eager.fmha_plan_caches[lib.WORKSPACE_CACHE_KEY]["buffer"]
    assert workspace.numel() == 20 * 512
    representative = lib._get_plan(metadata=eager, rows=15, extra=512, **profile)
    assert len(planned) == 6
    compiler = wrapper_type.compile_kernel
    misses = compiler.cache_info().misses
    with monkeypatch.context() as no_jit:
        no_jit.setenv("FLASHINFER_DISABLE_JIT", "1")
        next_plan = lib._get_plan(metadata=eager, rows=14, extra=512, **profile)
    assert next_plan is not representative and planned[6:] == [(14, 512)]
    assert isinstance(next_plan.wrapper, wrapper_type)
    assert isinstance(representative.wrapper, wrapper_type)
    assert next_plan.wrapper.state["compiled"] is representative.wrapper.state["compiled"]
    assert compiler.cache_info().misses == misses
    assert len(fanned) == 1
    assert len(workspace_calls) == 40  # One public size query per distinct shape.

    # Workspace requirements need not grow with rows within one compile spec.
    monkeypatch.setattr(
        mla_decode,
        "get_prims_ts_sparse_mla_decode_workspace_size",
        lambda device, rows, heads, **kw: 100000 if rows == 6 else rows * 64,
    )
    planned.clear()
    mod._warmup_profiles([mod._PlanProfile(lib, extra=64, **profile)], eager)
    assert planned == [(6, 64), (20, 64), (15, 64)]
    assert eager.fmha_plan_caches[lib.WORKSPACE_CACHE_KEY]["buffer"].numel() == 100000


@requires_sm100_or_sm103
def test_warm_set_covers_the_speculative_decoding_rows(monkeypatch) -> None:
    """With MTP the generation step carries ``requests * (1 + draft)`` rows; the warm-up
    plans the largest row count of every variant up to that ceiling (bounded by the
    token budget), so the MTP row counts never compile during the first serving step."""
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla as mod

    planned: list = []
    _fake_sparse_plan(monkeypatch, planned, signature_div=8)
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "0")
    attn, profile, _ = _attn_and_profile()
    lib = PrimsTSSparseMlaFmha(attn)

    mtp = SimpleNamespace(
        fmha_plan_caches={},
        max_num_tokens=256,
        max_num_requests=4,
        max_total_draft_tokens=5,
        mapping=None,
        is_cuda_graph=False,
    )
    mod._warmup_profiles([mod._PlanProfile(lib, extra=512, **profile)], mtp)
    rows = [r for r, _ in planned]
    assert rows[0] == 4 * (1 + 5), rows
    assert rows == sorted(rows, reverse=True)
    assert set(rows) == {24, 23, 15, 7}  # the largest row count of each variant

    # The step's token budget bounds the rows even when the MTP ceiling is larger.
    planned.clear()
    budget = SimpleNamespace(
        fmha_plan_caches={},
        max_num_tokens=10,
        max_num_requests=4,
        max_total_draft_tokens=5,
        mapping=None,
        is_cuda_graph=False,
    )
    mod._warmup_profiles([mod._PlanProfile(lib, extra=512, **profile)], budget)
    assert [r for r, _ in planned][0] == 10

    # A larger capacity includes every reachable signature up to a non-power-of-two limit.
    planned.clear()
    larger = SimpleNamespace(
        **{
            **vars(mtp),
            "max_num_requests": 32,
            "max_num_tokens": 183,
            "fmha_plan_caches": {},
        }
    )
    mod._warmup_profiles([mod._PlanProfile(lib, extra=512, **profile)], larger)
    assert [row for row, _ in planned] == [183, *range(175, 0, -8)]

    # A metadata class that does not declare the fields fails loudly.
    renamed = SimpleNamespace(
        fmha_plan_caches={}, max_num_tokens=10, max_num_requests=4, is_cuda_graph=False
    )
    with pytest.raises(AttributeError):
        mod._warmup_profiles([mod._PlanProfile(lib, extra=512, **profile)], renamed)


@pytest.mark.cpu_only
def test_index_contract_is_validated_once_per_process(monkeypatch) -> None:
    """One validated eager launch per contract (producers + pools); the same contract never
    re-validates, because that synchronizes the host inside the context ramp."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla as mod

    monkeypatch.setattr(mod, "_VALIDATED_CONTRACTS", set())
    key = ("cuda:0", 128, 512, 4, False, "torch.bfloat16", 1, 4096, 2, 4096)
    assert PrimsTSSparseMlaFmha._claim_contract_validation(key) is True
    assert PrimsTSSparseMlaFmha._claim_contract_validation(key) is False
    other_pools = key[:6] + (3, 4096, 4, 4096)
    assert PrimsTSSparseMlaFmha._claim_contract_validation(other_pools) is True


def _fake_sparse_plan(monkeypatch, planned, *, signature_div=8):
    """Record executable plans and expose specs from planning-only calls."""
    import os
    from functools import cache

    from flashinfer.jit.core import MissingJITCacheError

    import tensorrt_llm._torch.attention.backends.prims_ts.mla_decode as mla_decode

    class _FakeWrapper:
        discovery_rows = []
        cached_specs: set = set()

        @staticmethod
        @cache
        def compile_kernel(spec):
            if os.environ.get("FLASHINFER_DISABLE_JIT") and spec not in _FakeWrapper.cached_specs:
                raise MissingJITCacheError(f"Missing kernel for {spec}")
            return object()

        def is_kernel_cached(self):
            return self.state["compile_spec"] in self.cached_specs

        def __init__(self, workspace_buffer=None):
            self.state = None

        def plan(self, device, rows, heads, *, compile=True, **kwargs):
            spec = (rows // signature_div, kwargs["max_extra_topk"])
            self.state = {
                "compile_spec": spec,
                "compiled": self.compile_kernel(spec) if compile else None,
            }
            if compile:
                planned.append((rows, kwargs["max_extra_topk"]))
            else:
                self.discovery_rows.append(rows)

    monkeypatch.setattr(mla_decode, "BatchSparseMLADecodePagedTSWrapper", _FakeWrapper)
    monkeypatch.setattr(
        mla_decode, "get_prims_ts_sparse_mla_decode_workspace_size", lambda *a, **kw: 1024
    )
    return _FakeWrapper


def _attn_and_profile():
    class _Attn:
        num_heads = 16
        attn_layer_config = SimpleNamespace(
            sparse_attention_config=SimpleNamespace(
                window_size=128, enable_kv_cache_offload=False, enable_heuristic_topk=False
            )
        )

    attn = _Attn()  # the library holds a weak reference to its owner
    profile = dict(
        device=torch.device("cuda", 0), q_dtype=torch.bfloat16, has_sinks=False, fused_groups=None
    )
    eager = SimpleNamespace(
        fmha_plan_caches={},
        max_num_tokens=20,
        max_num_requests=20,
        max_total_draft_tokens=None,
        mapping=None,
        is_cuda_graph=False,
    )
    return attn, profile, eager


@requires_sm100_or_sm103
def test_warmup_loads_after_workers_and_falls_back_on_failure(monkeypatch) -> None:
    """Workers see only representative plans; their failure falls back to the parent."""
    import json

    from flashinfer.jit.core import MissingJITCacheError

    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile as pp
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla as mod

    planned, fanned = [], []
    wrapper_type = _fake_sparse_plan(monkeypatch, planned)
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "2")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)

    def fake_workers(payloads, workers):
        assert not planned  # Discovery must not compile serially in the parent.
        fanned.append((list(payloads), workers))

    monkeypatch.setattr(pp, "run_precompile_workers", fake_workers)
    attn, profile, eager = _attn_and_profile()
    lib = PrimsTSSparseMlaFmha(attn)
    mod._warmup_profiles([mod._PlanProfile(lib, extra=32, **profile)], eager)
    assert planned == [(20, 32), (15, 32), (7, 32)]
    # A later pass can also dispatch newly encountered variants before preparing its local plans.
    planned.clear()
    fresh = SimpleNamespace(**{**vars(eager), "fmha_plan_caches": {}})
    mod._warmup_profiles([mod._PlanProfile(lib, extra=64, **profile)], fresh)
    assert planned == [(20, 64), (15, 64), (7, 64)]
    assert wrapper_type.discovery_rows == list(range(20, 0, -1)) * 2
    assert len(fanned) == 2
    assert [p["plan_kwargs"]["max_extra_topk"] for p in fanned[1][0]] == [64, 64, 64]
    payloads, workers = fanned[0]
    assert workers == 2
    assert [p["rows"] for p in payloads] == [20, 15, 7]
    assert payloads[0]["plan_kwargs"]["q_dtype"] == "bfloat16"
    assert payloads[0]["device_index"] == 0
    json.dumps(payloads)

    # Only missing specializations go to workers; every new metadata still gets all its plans.
    cached = wrapper_type.cached_specs
    for cached_bucket in (0, 1, 2):
        cached.add((cached_bucket, 32))
        planned.clear()
        fanned.clear()
        fresh = SimpleNamespace(**{**vars(eager), "fmha_plan_caches": {}})
        mod._warmup_profiles([mod._PlanProfile(lib, extra=32, **profile)], fresh)
        assert planned == [(20, 32), (15, 32), (7, 32)]
        assert [[p["rows"] for p in ps] for ps, _ in fanned] == (
            [[20, 15]] if cached_bucket == 0 else []
        )
    cached.clear()

    def broken_workers(payloads, workers):
        raise OSError("no subprocesses here")

    monkeypatch.setattr(pp, "run_precompile_workers", broken_workers)
    monkeypatch.setenv("TLLM_PRIMTS_WARM_STRICT", "0")
    planned.clear()
    fresh = SimpleNamespace(**{**vars(eager), "fmha_plan_caches": {}})
    mod._warmup_profiles([mod._PlanProfile(lib, extra=32, **profile)], fresh)
    assert planned == [(20, 32), (15, 32), (7, 32)]
    monkeypatch.setenv("TLLM_PRIMTS_WARM_STRICT", "1")
    with pytest.raises(OSError):
        mod._warmup_profiles([mod._PlanProfile(lib, extra=32, **profile)], eager)

    # The smaller cached variant is still loaded after the larger variants miss.
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    cached.add((0, 32))
    wrapper_type.compile_kernel.cache_clear()
    planned.clear()
    fresh = SimpleNamespace(**{**vars(eager), "fmha_plan_caches": {}})
    mod._warmup_profiles([mod._PlanProfile(lib, extra=32, **profile)], fresh)
    assert planned == [(7, 32)]
    with pytest.raises(MissingJITCacheError):
        lib._get_plan(metadata=fresh, rows=20, extra=32, **profile)


@pytest.mark.cpu_only
def test_precompile_worker_count_follows_the_env(monkeypatch) -> None:
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile as pp

    monkeypatch.delenv("TLLM_PRIMTS_WARM_WORKERS", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    assert pp.worker_count(12) == 4  # default for a single rank
    assert pp.worker_count(3) == 3  # never more workers than variants
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "0")
    assert pp.worker_count(12) == 0
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "8")
    assert pp.worker_count(12) == 8  # explicit values are never capped
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "many")
    assert pp.worker_count(12) == 4  # unparsable: default with a warning
    monkeypatch.setenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "1")
    assert pp.worker_count(12) == 0  # nothing to persist into
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE")
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    assert pp.worker_count(12) == 0  # compiling is forbidden


@pytest.mark.cpu_only
def test_default_worker_count_is_capped_by_the_ranks_on_the_host(monkeypatch) -> None:
    """Under the default launcher every rank has a private FlashInfer workspace and fans
    out on its own, so the per-rank default shrinks with the ranks on the host: the
    host never starts more than 16 compile subprocesses at the default, and an
    explicit ``TLLM_PRIMTS_WARM_WORKERS`` still wins."""
    import tensorrt_llm._torch.attention.backends.fmha.prims_ts_precompile as pp

    monkeypatch.delenv("TLLM_PRIMTS_WARM_WORKERS", raising=False)
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    expected = {1: 4, 2: 4, 4: 4, 8: 2, 16: 1, 32: 1}
    for ranks, workers in expected.items():
        assert pp.default_worker_count(ranks) == workers, ranks
        assert pp.worker_count(12, local_ranks=ranks) == workers, ranks
        assert ranks * workers <= 16 or workers == 1
    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "4")
    assert pp.worker_count(12, local_ranks=8) == 4  # explicit values are never capped

    # The rank count comes from the model's Mapping (no MPI call inside the
    # forward), else from the launcher's environment, else 1.
    for name in pp._LOCAL_RANK_ENV:
        monkeypatch.delenv(name, raising=False)
    assert pp.local_rank_count(SimpleNamespace(world_size=8, gpus_per_node=8)) == 8
    assert pp.local_rank_count(SimpleNamespace(world_size=16, gpus_per_node=8)) == 8
    assert pp.local_rank_count(SimpleNamespace(world_size=4, gpus_per_node=8)) == 4
    assert pp.local_rank_count(None) == 1
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "8")
    assert pp.local_rank_count(None) == 8
    monkeypatch.setenv("OMPI_COMM_WORLD_LOCAL_SIZE", "many")
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "4")
    assert pp.local_rank_count(None) == 4


@requires_sm100_or_sm103
@pytest.mark.usefixtures("isolated_prims_ts_disk_cache")
def test_workers_publish_cold_variants_for_jit_disabled_parent(monkeypatch) -> None:
    import json
    from pathlib import Path
    from unittest.mock import patch

    from flashinfer.jit.core import MissingJITCacheError

    from tensorrt_llm._torch.attention.backends._cute_dsl_compat import JitSpecCuteDsl
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_precompile as pp
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts_dsa_sparse_mla import (
        PrimsTSDsaSparseMlaFmha,
    )
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
        _plan_kernel_variants,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode

    monkeypatch.setenv("TLLM_PRIMTS_WARM_WORKERS", "2")
    device = torch.device("cuda", torch.cuda.current_device())
    kwargs = PrimsTSDsaSparseMlaFmha._plan_kwargs(256)
    _, misses = _plan_kernel_variants(device, 64, kwargs, range(1, 17), local_ranks=1)
    payloads = misses[:2]
    assert len(payloads) == 2
    stale = JitSpecCuteDsl("prims_ts_mla_decode", "obsolete", lambda: None, "stale")
    stale.module_dir.mkdir(parents=True)
    stale.meta_path.write_text(json.dumps(stale.expected_meta))
    stale.object_path.touch()
    assert stale.is_compiled
    with patch.object(Path, "open", side_effect=PermissionError("unreadable marker")):
        assert not stale.is_compiled
    with patch.object(stale, "_load_from_disk", side_effect=PermissionError("unreadable object")):
        with pytest.raises(PermissionError, match="unreadable object"):
            stale.load()

    def invalidate_during_load():
        new_marker = stale.meta_path.with_suffix(".new")
        new_marker.write_text("{}")
        new_marker.replace(stale.meta_path)
        raise FileNotFoundError("object invalidated during load")

    retained = object()
    with (
        patch.object(stale, "_compiled_kernel", retained),
        patch.object(stale, "_load_from_disk", side_effect=invalidate_during_load),
    ):
        assert stale.load() is retained

    pp.precompile_payloads(payloads)
    assert not stale.object_path.exists()
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    mla_decode.get_compiled_mla_decode.cache_clear()
    monkeypatch.setattr(
        "tensorrt_llm._torch.attention.backends._cute_dsl_compat.get_tmpdir",
        lambda: pytest.fail("JIT-disabled cache lookups must not request a lock"),
    )
    with pytest.raises(MissingJITCacheError) as miss:
        stale.build_and_load()
    assert miss.value.spec is stale
    for payload in payloads:
        wrapper = mla_decode.BatchSparseMLADecodePagedTSWrapper()
        wrapper.plan(device, payload["rows"], 64, **kwargs)
        assert wrapper.is_kernel_cached() and callable(wrapper.state["compiled"])


@requires_sm100_or_sm103
def test_precompile_worker_imports_vendor_without_runtime() -> None:
    import json
    import subprocess
    import sys
    from pathlib import Path

    from tensorrt_llm._torch.attention.backends.fmha import _prims_ts_worker

    source = """
import json, runpy, sys
worker = runpy.run_path(sys.argv[1])
worker["_init_worker"](json.load(sys.stdin))
from tensorrt_llm._torch.attention.backends.prims_ts import mla_decode
from tensorrt_llm._torch.attention.backends import _cute_dsl_compat
assert mla_decode.BatchSparseMLADecodePagedTSWrapper.__module__ == mla_decode.__name__
assert sys.modules["tensorrt_llm"].__spec__.origin is None
assert "tensorrt_llm._bootstrap" not in sys.modules and "mpi4py.MPI" not in sys.modules
print(mla_decode.__file__)
"""
    worker = Path(_prims_ts_worker.__file__)
    result = subprocess.run(
        [sys.executable, "-c", source, str(worker)],
        input=json.dumps(sys.path),
        timeout=120,
        text=True,
        capture_output=True,
        check=True,
    )
    assert (
        Path(result.stdout.splitlines()[-1]).resolve()
        == worker.parents[1] / "prims_ts" / "variants" / "mla_decode" / "__init__.py"
    )


@requires_sm100_or_sm103
def test_precompile_workers_get_a_clean_environment_and_bounded_wait(monkeypatch, tmp_path) -> None:
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import psutil

    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_precompile as pp

    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "2")
    monkeypatch.setenv("SLURM_PROCID", "2")
    monkeypatch.setattr(pp, "__file__", str(tmp_path / "prims_ts_precompile.py"))
    worker = tmp_path / "_prims_ts_worker.py"
    worker.write_text(
        "import json, multiprocessing, os, signal, subprocess, sys\n"
        "from pathlib import Path\n"
        "assert 'OMPI_COMM_WORLD_RANK' not in os.environ and 'SLURM_PROCID' not in os.environ\n"
        "request = json.load(sys.stdin)\n"
        "assert request['sys_path'] and sys.argv[1] == '2'\n"
        "payload = request['payloads'][0]\n"
        "if payload:\n"
        "    semaphore = multiprocessing.get_context('spawn').Semaphore()\n"
        "    child = subprocess.Popen([sys.executable, '-c', payload['child']], stdout=subprocess.PIPE)\n"
        "    assert child.stdout.readline() == b'ready\\n'\n"
        "    Path(payload['pids']).write_text(f'{os.getpid()} {child.pid} {semaphore._semlock.name}')\n"
        "    if 'failure' in payload:\n"
        "        print(payload['failure'], flush=True)\n"
        "        os.kill(os.getpid(), signal.SIGKILL)\n"
        "    print('waiting for child', flush=True)\n"
        "    child.wait()\n"
    )
    monkeypatch.setenv("TLLM_PRIMTS_WARM_TIMEOUT", "inf")
    pp.run_precompile_workers([{}], 2)
    pid_file = tmp_path / "pids"
    release = tmp_path / "release"
    child = (
        "import signal, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        f"while not Path({str(release)!r}).exists(): time.sleep(0.05)\n"
    )

    def is_live(pid):
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def assert_pool_stopped():
        supervisor, child_pid, semaphore_name = pid_file.read_text().split()
        deadline = time.monotonic() + 3
        while (
            any(is_live(int(pid)) for pid in (supervisor, child_pid))
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        assert not is_live(int(supervisor))
        assert not is_live(int(child_pid))
        assert not (Path("/dev/shm") / f"sem.{semaphore_name.lstrip('/')}").exists()

    payload = {"pids": str(pid_file), "child": child}
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            monkeypatch.setenv("TLLM_PRIMTS_WARM_TIMEOUT", "2147484")
            call = pool.submit(
                pp.run_precompile_workers, [payload | {"failure": "test compile error"}], 2
            )
            with pytest.raises(RuntimeError, match="test compile error"):
                call.result(timeout=15)
            assert_pool_stopped()
            pid_file.unlink()

            monkeypatch.setenv("TLLM_PRIMTS_WARM_TIMEOUT", "3")
            call = pool.submit(pp.run_precompile_workers, [payload], 2)
            with pytest.raises(subprocess.TimeoutExpired) as timed_out:
                call.result(timeout=15)
            assert b"waiting for child" in timed_out.value.output
            assert_pool_stopped()
        finally:
            # Unblock both processes even if group termination regresses.
            release.touch()
