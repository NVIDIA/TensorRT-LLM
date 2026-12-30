# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests and SM103 GPU parity checks for DEP16 mbs=64 and high-B TopK:

1. DEP16 mbs=64 (rows=256) one-shot Lamport selection & zero lazy ``get_a2a()`` allocation.
2. DEP16 d=33 & DEP8 d=39 (mbs=64, host_history=180 GiB/rank, host_cache=20 GiB/rank) sparse
   layout, arena/host capacity sizing, and ``gen_prompt_tail_tokens`` fail-fast validation.
3. Lossless FP32 high-B (B=32..64, rows=128..256) TopK cluster ladder (C=4 added to
   ``DEFAULT_VERIFY_CLUSTERS``) and GPU exactness parity on ragged contexts.
"""

from __future__ import annotations

import inspect
import warnings
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.configs.mistral_large4 import MistralLarge4Config
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import deployment
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.kernels.comm import (  # noqa: E501
    _moe_lamport_sparse_dispatch_cute as cute_disp,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__dep.ops.comm import (  # noqa: E501
    _moe_workspace as ws_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention import (
    dsa_indexer_topk_decode as dsa_topk_mod,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_gvr_topk_prefill import (  # noqa: E501
    gvr_workspace,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_radix_topk_decode import (  # noqa: E501
    DEFAULT_VERIFY_CLUSTERS,
    TOP_K,
    build_cluster,
    cluster_radix_topk_decode,
    reachable_cluster_sizes,
    select_cluster_size,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.dsa_indexer_topk_decode import (  # noqa: E501
    HIGHB_TOPK_BACKEND_ENV,
    HIGHB_TOPK_BACKENDS,
    build_decode_topk_selector,
    dsa_indexer_topk_decode,
    requested_highb_topk_backend,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache import cache_manager
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    TOKEN_BYTES,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.sparse_layout import (
    INDEX_TOPK,
    LOGICAL_MAX_SEQ_LEN,
    MAX_INPUT_TOKENS,
    SPARSE_HANDOFF_DEPTH_ENV,
    SPARSE_PAGE_TOKENS,
    VERIFY_TOKENS,
    plan_sparse_layout,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager,
    MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager,
    Ml4HbmAwareAdmissionPlanner,
    build_dep_runtime_hooks,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.sparse_offload_memory import (
    SparseArenaShape,
    sparse_cache_cells,
    sparse_units_per_page,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi.llm_args import (
    CacheTransceiverConfig,
    DeepSeekSparseAttentionConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

_SM103 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103,
    reason="requires GB300/SM103",
)

_DUMMY_MODEL = "/tmp/dummy_ml4_model"
_SOURCES = [35 if i > 35 and i % 4 == 3 else i for i in range(72)]
_INDEXERS = [i <= 16 or i % 4 in (0, 3) for i in range(72)]
_INDEX_SHARING = ["full" if full else "shared" for full in _INDEXERS]
_GIB = 1 << 30
_INDEX_KEY_BYTES_PER_TOKEN = 132


def _dep_mapping(world: int) -> Mapping:
    return Mapping(
        world_size=world,
        tp_size=world,
        pp_size=1,
        moe_ep_size=world,
        moe_tp_size=1,
        enable_attention_dp=True,
        gpus_per_node=min(world, 4),
    )


def _native_dspark() -> DSparkDecodingConfig:
    spec = DSparkDecodingConfig(
        max_draft_len=3,
        block_size=3,
        target_layer_ids=[1, 18, 36, 54, 71],
        mask_token_id=204800,
        markov_rank=512,
        markov_head_type="rnn",
        attention_backend="VANILLA",
    )
    spec._draft_model_config = {
        "n_layers": 3,
        "depth": 3,
        "ragged_attention": "2048,2048,2048",
        "norm_strategy": "eagle",
        "dspark": {
            "draft_input": "position_specific",
            "head_type": "rnn",
            "markov_rank": 512,
        },
    }
    spec._use_shared_kv_cache = False
    spec._allow_separate_draft_kv_cache = True
    return spec


@pytest.mark.cpu_only
def test_dep16_mbs64_one_shot_lamport_and_zero_lazy_a2a(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEP16 mbs=64 (max_num_tokens=256) stays on one-shot Lamport with zero lazy get_a2a()."""
    assert M._ONE_SHOT_ROWS == {4: 1024, 8: 256, 16: 256}
    assert M._LAMPORT_TILE_ROWS[16] >= M._ONE_SHOT_ROWS[16] == 256

    mapping = _dep_mapping(16)
    max_num_tokens = 256  # mbs=64, DSpark next_n=4
    one_shot_rows = min(M._ONE_SHOT_ROWS[len(mapping.tp_group)], max_num_tokens)
    lamport_rows = min(M._LAMPORT_TILE_ROWS[len(mapping.tp_group)], max_num_tokens)
    assert one_shot_rows == 256
    assert lamport_rows == 256

    built_ws: list[tuple[int, int, int, int]] = []

    def _fake_build_ws(hidden: int, max_rows: int, rank: int, world: int):
        built_ws.append((hidden, max_rows, rank, world))
        return SimpleNamespace(
            hidden=hidden,
            max_rows=max_rows,
            rank=rank,
            world=world,
            programs=152,
            buffer=None,
            region_words=max_rows * hidden + 32,
            ack_off=max_rows * hidden,
        )

    def _forbid_a2a(*args, **kwargs):
        raise AssertionError("build_moe_alltoall must never be invoked for DEP16 mbs=64")

    monkeypatch.setattr(ws_mod, "build_moe_comm_workspace", _fake_build_ws)
    monkeypatch.setattr(ws_mod, "build_moe_alltoall", _forbid_a2a)

    comm = ws_mod.build_moe_comm_handle(
        mapping,
        hidden=6144,
        num_experts=128,
        top_k=4,
        max_num_tokens=max_num_tokens,
        one_shot_max_rows=one_shot_rows,
        a2a_world=M._A2A_WORLDS,
        dp_pg=None,
        lamport_max_rows=lamport_rows,
    )
    assert built_ws == [(6144, 256, 0, 16)]
    assert comm.one_shot_max_rows == 256
    assert comm.local_experts == 8
    assert comm._a2a_spec is None
    assert not ws_mod._has_a2a(comm)
    assert ws_mod.get_a2a(comm) is None

    # Every DEP16 mbs=64 CUDA-graph bucket (including B=36..64 -> rows=144..256) uses one-shot
    # Lamport and preserves fused lamport_moe_combine_sparse (sum(counts) <= expert_call_tokens).
    for batch in (4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64):
        rows = batch * 4
        counts = (rows,) * 16
        assert ws_mod.use_one_shot(counts, comm), f"DEP16 B={batch} (rows={rows}) left one-shot"
        assert sum(counts) <= M._EXPERT_CALL_TOKENS[16]
        assert ws_mod.moe_combine_payload(counts, comm) is None

    # Verify sparse dispatch buffer bounds for W=16, max_rows=256 (and tile_rows=512).
    _, _, payload_v4 = cute_disp.payload_v4_for(6144)
    for ring_rows in (256, 512):
        pbase = cute_disp.payload_base_bytes_for(ring_rows)
        assert pbase % 128 == 0 and pbase >= ring_rows * 16
        assert pbase + ring_rows * payload_v4 * 16 <= ring_rows * 6144 * 2

    # Verify a larger prefill max_num_tokens=16384 still allocates _a2a_spec for >256 rows while
    # keeping <=256 rows on one-shot Lamport.
    comm_prefill = ws_mod.build_moe_comm_handle(
        mapping,
        hidden=6144,
        num_experts=128,
        top_k=4,
        max_num_tokens=16384,
        one_shot_max_rows=M._ONE_SHOT_ROWS[16],
        a2a_world=M._A2A_WORLDS,
        dp_pg=None,
        lamport_max_rows=M._LAMPORT_TILE_ROWS[16],
    )
    assert comm_prefill._a2a_spec is not None
    assert ws_mod.use_one_shot((256,) * 16, comm_prefill)
    assert not ws_mod.use_one_shot((260,) * 16, comm_prefill)


@pytest.mark.cpu_only
def test_dep16_d33_and_dep8_d39_mbs64_capacity_and_prompt_tail_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate DEP16 d=33 and DEP8 d=39 (mbs=64, hh=180G, hc=20G) layout, arena/NUMA sizing,
    and fail-fast gen_prompt_tail_tokens > 0 rejection on sparse GEN."""
    pretrained = MistralLarge4Config(
        num_hidden_layers=72,
        kv_source_layers=_SOURCES,
        index_sharing=_INDEX_SHARING,
    )
    gen_sparse = DeepSeekSparseAttentionConfig(
        index_n_heads=32,
        index_head_dim=128,
        index_topk=INDEX_TOPK,
        enable_kv_cache_offload=True,
    )
    spec = _native_dspark()
    units_per_page = sparse_units_per_page(1, SPARSE_PAGE_TOKENS)
    assert units_per_page == SPARSE_PAGE_TOKENS == 32
    sparse_cells_kwargs: dict[str, object] = dict(
        cache_factor=1.5,
        num_selected_units=INDEX_TOPK * VERIFY_TOKENS,
        units_per_cell=units_per_page,
    )
    if "max_in_flight_units" in inspect.signature(sparse_cache_cells).parameters:
        sparse_cells_kwargs["max_in_flight_units"] = MAX_INPUT_TOKENS
    cells_per_buf = sparse_cache_cells(**sparse_cells_kwargs)
    assert cells_per_buf == 385  # ceil((1.5 * 8192 + in_flight) / 32)

    # GB300 Grace NUMA safe pinned limit: 420 GiB per 2-GPU NUMA socket (210 GiB/rank).
    numa_safe_per_socket = 420 * _GIB
    host_history_budget = 180 * _GIB
    host_cache_size = 20 * _GIB
    assert 2 * (host_history_budget + host_cache_size) == 400 * _GIB <= numa_safe_per_socket

    scenarios = [
        # (world, depth, cls, hbm_free_gib, expected_device_b_tok, expected_groups, expected_arena_gib_bounds)
        (
            16,
            33,
            MistralLarge4SparseHandoffDepth33PrefetchPerfCacheManager,
            203.7,
            25488,
            12,
            (15.5, 16.5),
        ),
        (
            8,
            39,
            MistralLarge4SparseHandoffDepth39PrefetchPerfCacheManager,
            170.5,
            21552,
            15,
            (18.4, 19.4),
        ),
    ]
    mbs = 64
    for world, depth, mgr_cls, hbm_free_gib, exp_dev_b, exp_groups, arena_bounds in scenarios:
        mapping = _dep_mapping(world)
        layout = plan_sparse_layout(_SOURCES, _INDEXERS, depth=depth)
        assert len(layout.offloaded) == depth
        assert len(layout.resident) == 63 - depth
        assert len(layout.groups) == exp_groups
        assert 35 in layout.resident and layout.protected == (35,)

        # Exact per-token device and host history bytes.
        dev_b = mgr_cls.get_cache_size_per_token(
            SimpleNamespace(pretrained_config=pretrained, sparse_attention_config=gen_sparse),
            mapping,
        )
        assert dev_b == exp_dev_b == (63 - depth) * TOKEN_BYTES + 44 * _INDEX_KEY_BYTES_PER_TOKEN
        host_b = depth * TOKEN_BYTES

        # Exact GPU sparse arena size for mbs=64 leases (including shared selection metadata rows).
        shape = SparseArenaShape(
            num_layers=depth,
            num_selections=len(layout.groups),
            cells_per_buffer=cells_per_buf,
            units_per_cell=units_per_page,
            cell_bytes=(SPARSE_PAGE_TOKENS * TOKEN_BYTES,) * depth,
        )
        arena_gib = shape.layout_bytes(mbs) / _GIB
        assert arena_bounds[0] <= arena_gib <= arena_bounds[1], (world, depth, arena_gib)

        # Effective per-rank token capacity = min(HBM resident pool, 180 GiB host history budget).
        usable_hbm_bytes = int((hbm_free_gib - arena_gib) * _GIB)
        hbm_blocks = usable_hbm_bytes // (dev_b * SPARSE_PAGE_TOKENS)
        host_blocks = host_history_budget // (host_b * SPARSE_PAGE_TOKENS)
        eff_blocks = min(hbm_blocks, host_blocks)
        eff_tokens_per_rank = eff_blocks * SPARSE_PAGE_TOKENS
        assert eff_tokens_per_rank >= 7_400_000, (world, depth, eff_tokens_per_rank)

        # Admission planner registers min(primary_blocks, _host_history_capacity_blocks).
        hooks = build_dep_runtime_hooks(
            mapping, use_cuda_graph=True, allow_sparse_handoff=True, sparse_handoff_depth=depth
        )
        planner = hooks.kv_balanced_admission_planner
        assert isinstance(planner, Ml4HbmAwareAdmissionPlanner)
        stub_mgr = object.__new__(mgr_cls)
        stub_mgr.is_estimating_kv_cache = False
        stub_mgr.enable_block_reuse = False
        stub_mgr.max_num_blocks = hbm_blocks
        stub_mgr.tokens_per_block = SPARSE_PAGE_TOKENS
        stub_mgr.sparse_layout = layout
        stub_mgr._host_history_capacity_blocks = host_blocks
        stub_mgr._max_util_for_resume = 0.99
        stub_mgr._registered_hbm_planners = ()
        stub_mgr._maybe_register_hbm_admission_capacity()
        assert planner.rank_hbm_tokens == eff_tokens_per_rank
        for registered in stub_mgr._registered_hbm_planners:
            registered.reset_rank_capacity()

        # Check deployment passes cleanly with gen_prompt_tail_tokens=None and fails fast with 256.
        monkeypatch.setattr(
            cache_manager,
            "_ml4_sparse_runtime_prerequisites_missing",
            lambda *, require_gen_apis: [],
        )
        monkeypatch.setenv(SPARSE_HANDOFF_DEPTH_ENV, str(depth))
        monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
        model_cfg = ModelConfig(
            pretrained_config=PretrainedConfig(
                architectures=["MistralLarge4ForCausalLM"],
                num_hidden_layers=72,
                hidden_size=6144,
                num_attention_heads=64,
                n_routed_experts=128,
                n_shared_experts=1,
                moe_intermediate_size=6144,
                intermediate_size=24576,
                vocab_size=204800,
                max_position_embeddings=LOGICAL_MAX_SEQ_LEN,
            ),
            mapping=mapping,
            spec_config=spec,
            sparse_attention_config=gen_sparse,
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
            max_seq_len=LOGICAL_MAX_SEQ_LEN,
        )
        base_args = dict(
            model=_DUMMY_MODEL,
            modeling_v2="require",
            max_seq_len=LOGICAL_MAX_SEQ_LEN,
            max_batch_size=mbs,
            max_num_tokens=mbs * VERIFY_TOKENS,
            sparse_attention_config=gen_sparse,
            cache_transceiver_config=CacheTransceiverConfig(
                backend="NIXL", transceiver_runtime="PYTHON"
            ),
            kv_cache_config=KvCacheConfig(
                use_kv_cache_manager_v2=True,
                dtype="fp8_ds_mla",
                tokens_per_block=SPARSE_PAGE_TOKENS,
                enable_block_reuse=False,
            ),
        )
        deployment.check_deployment(
            "mistral_large_4_nvfp4__sm_103__dep",
            model_cfg,
            TorchLlmArgs(**base_args, gen_prompt_tail_tokens=None),
            (10, 3),
        )
        with pytest.raises(NoTarget, match="gen_prompt_tail_tokens"):
            deployment.check_deployment(
                "mistral_large_4_nvfp4__sm_103__dep",
                model_cfg,
                TorchLlmArgs(**base_args, gen_prompt_tail_tokens=256),
                (10, 3),
            )


@pytest.mark.cpu_only
def test_highb_topk_cluster_ladder_and_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C=4 in DEFAULT_VERIFY_CLUSTERS and lossless high-B selector backend routing."""
    assert DEFAULT_VERIFY_CLUSTERS == (4, 8, 16, 32)
    # SM103 (152 SMs): C=16 for rows<=8, C=8 for rows<=16, C=4 for rows in [20..256].
    assert select_cluster_size(4, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 16
    assert select_cluster_size(8, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 16
    assert select_cluster_size(12, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 8
    assert select_cluster_size(16, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 8
    assert select_cluster_size(20, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 4
    assert select_cluster_size(132, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 4
    assert select_cluster_size(256, 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == 4
    assert reachable_cluster_sizes((4, 8, 12), 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == (4, 8, 16)
    assert reachable_cluster_sizes((132, 256), 1048584, 152, DEFAULT_VERIFY_CLUSTERS) == (4,)

    # Env toggle parsing defaults conservatively to gvr_varlen and rejects invalid values.
    monkeypatch.delenv(HIGHB_TOPK_BACKEND_ENV, raising=False)
    assert requested_highb_topk_backend() == "gvr_varlen"
    for mode in HIGHB_TOPK_BACKENDS:
        monkeypatch.setenv(HIGHB_TOPK_BACKEND_ENV, mode)
        assert requested_highb_topk_backend() == mode
    monkeypatch.setenv(HIGHB_TOPK_BACKEND_ENV, "bf16_lossy")
    with pytest.raises(ValueError, match=HIGHB_TOPK_BACKEND_ENV):
        requested_highb_topk_backend()

    # Verify build_decode_topk_selector wiring for all high-B modes without GPU compilation.
    monkeypatch.delenv(HIGHB_TOPK_BACKEND_ENV, raising=False)
    built_clusters: list[tuple[int, ...]] = []
    warmed_varlen: list[tuple[int, ...]] = []

    monkeypatch.setattr(dsa_topk_mod, "build_radix_topk_decode", lambda *a, **kw: "single")
    monkeypatch.setattr(dsa_topk_mod, "build_gvr_ragged_topk", lambda *a, **kw: "ragged")
    monkeypatch.setattr(
        dsa_topk_mod,
        "_warm_gvr_varlen_decode",
        lambda dev, ctx, topk, rows, *, use_pdl: warmed_varlen.append(tuple(rows)),
    )

    def _fake_build_clusters(dev, *, next_n, clusters, use_pdl):
        built_clusters.append(tuple(clusters))
        return {c: f"cluster_{c}" for c in clusters}

    monkeypatch.setattr(dsa_topk_mod, "build_cluster_topk_verify", _fake_build_clusters)

    fake_ws = torch.empty(1, dtype=torch.uint8)
    verify_rows = tuple(range(4, 257, 4))

    # Default mode: gvr_varlen warmed for rows>128, highb_verify_compiled stays None.
    sel_default = build_decode_topk_selector(
        0,
        1048584,
        TOP_K,
        sm_count=152,
        verify_columns=(20480, 1048584),
        verify_rows=verify_rows,
        gvr_workspace=fake_ws,
    )
    assert sel_default.highb_backend == "gvr_varlen"
    assert sel_default.highb_verify_compiled is None
    assert warmed_varlen[-1] == tuple(range(132, 257, 4))
    assert dsa_topk_mod._uses_gvr_varlen(torch.empty((160, 1048584)), 4, sel_default)

    # Opt-in cluster_radix_c4 / cluster_radix_c8 / cluster_radix bypass gvr_varlen for rows>128.
    for mode, expected_override in (
        ("cluster_radix_c4", "cluster_4"),
        ("cluster_radix_c8", "cluster_8"),
        ("cluster_radix", None),
    ):
        warm_before = len(warmed_varlen)
        sel = build_decode_topk_selector(
            0,
            1048584,
            TOP_K,
            sm_count=152,
            verify_columns=(20480, 1048584),
            verify_rows=verify_rows,
            gvr_workspace=fake_ws,
            highb_backend=mode,
        )
        assert len(warmed_varlen) == warm_before
        assert sel.highb_backend == mode
        logits_highb = torch.empty((160, 1048584))
        logits_ragged = torch.empty((64, 1048584))
        assert dsa_topk_mod._uses_gvr_ragged(logits_ragged, 4, sel)
        assert not dsa_topk_mod._uses_gvr_varlen(logits_highb, 4, sel)
        assert dsa_topk_mod._uses_cluster_verify(logits_highb, 4, sel)
        resolved = dsa_topk_mod._cluster_verify_compiled(logits_highb, sel)
        if expected_override is not None:
            assert resolved == expected_override
        else:
            assert isinstance(resolved, dict) and 4 in resolved and 8 in resolved


def _long_context_ragged_kv_lens(batch: int, max_len: int) -> list[int]:
    """Deterministic long-context ragged KV lengths with 750K-894K stragglers.

    Models a multi-turn decode distribution (~165K mean, short/medium turns plus
    heavy-tail 750K-894K long-context stragglers that dominate makespan).
    """
    stragglers = [min(894_000, max_len), min(820_000, max_len), min(755_000, max_len)]
    # Realistic non-straggler mix: short/medium/long turns around 18K..320K.
    base_mix = [
        24_576,
        48_128,
        65_536,
        96_000,
        128_000,
        164_000,
        196_000,
        240_000,
        310_000,
        38_000,
        82_000,
        142_000,
    ]
    n_stragglers = 2 if batch <= 36 else 3
    lens = stragglers[:n_stragglers]
    for i in range(batch - n_stragglers):
        lens.append(min(base_mix[i % len(base_mix)] + (i * 1319) % 16384, max_len))
    return lens


def _assert_lossless_topk_exact(
    logits: torch.Tensor, kv_lens: torch.Tensor, got: torch.Tensor
) -> None:
    """Verify exact lossless FP32 top-2048 score multiset and -1 suffix against ``torch.topk``."""
    rows = logits.shape[0]
    kv_host = kv_lens.tolist()
    for r in range(rows):
        n_r = max(0, min(logits.shape[1], kv_host[r // 4] - 3 + (r % 4)))
        valid = min(TOP_K, n_r)
        got_row = got[r]
        if valid < TOP_K:
            assert bool((got_row[valid:] == -1).all()), f"row {r}: tail not -1"
        if valid > 0:
            got_ids = got_row[:valid]
            assert bool(((got_ids >= 0) & (got_ids < n_r)).all()), f"row {r}: out-of-range index"
            assert got_ids.unique().numel() == valid, f"row {r}: duplicate winner index"
            got_scores = logits[r, got_ids.long()].sort(descending=True).values
            ref_scores = torch.topk(logits[r, :n_r], valid, largest=True, sorted=True).values
            assert torch.equal(got_scores, ref_scores), f"row {r}: FP32 top-k score set mismatch"


def _time_cold_l2(fn, l2_flush_buf: torch.Tensor, *, warmup: int = 8, iters: int = 30) -> float:
    """Measure median GPU kernel latency (us) with explicit cold-L2 (>192 MB) flush before each run."""
    for _ in range(warmup):
        l2_flush_buf.add_(1)
        fn()
    torch.cuda.synchronize()
    samples_us: list[float] = []
    for _ in range(iters):
        l2_flush_buf.add_(1)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000.0)
    samples_us.sort()
    return samples_us[len(samples_us) // 2]


@_SM103
@pytest.mark.post_merge
def test_sm103_highb_topk_parity_and_cold_l2_microbenchmark(record_property) -> None:
    """SM103 GPU lossless FP32 parity + cold-L2 latency microbench at B in {32, 40, 48, 56, 64}
    (rows=128..256) with ragged 750K-894K stragglers comparing
    ``selfsampling_topk_run_varlen`` vs ``ClusterRadix(C=4)`` vs ``ClusterRadix(C=8)``."""
    dev = torch.cuda.current_device()
    sm_count = torch.cuda.get_device_properties(dev).multi_processor_count
    width = 900_096  # Multiple of 256 covering 894K stragglers within <= 1 GiB logits slab.
    verify_rows = tuple(range(4, 257, 4))
    ws = gvr_workspace(torch.device("cuda", dev))

    sel_varlen = build_decode_topk_selector(
        dev,
        width,
        TOP_K,
        sm_count=sm_count,
        use_pdl=True,
        verify_columns=(20480, 1048584),
        verify_rows=verify_rows,
        gvr_workspace=ws,
        highb_backend="gvr_varlen",
    )
    sel_c4 = build_decode_topk_selector(
        dev,
        width,
        TOP_K,
        sm_count=sm_count,
        use_pdl=True,
        verify_columns=(20480, 1048584),
        verify_rows=verify_rows,
        gvr_workspace=ws,
        highb_backend="cluster_radix_c4",
    )
    sel_c8 = build_decode_topk_selector(
        dev,
        width,
        TOP_K,
        sm_count=sm_count,
        use_pdl=True,
        verify_columns=(20480, 1048584),
        verify_rows=verify_rows,
        gvr_workspace=ws,
        highb_backend="cluster_radix_c8",
    )
    # Direct C=4 and C=8 handles so B=32 (rows=128) is also benchmarked apples-to-apples against
    # both gvr_ragged and direct selfsampling_topk_run_varlen.
    compiled_c4 = build_cluster(dev, next_n=4, cluster=4, use_pdl=True)
    compiled_c8 = build_cluster(dev, next_n=4, cluster=8, use_pdl=True)

    # >192 MB L2 flush tensor (256 MiB int32) to guarantee cold-L2 measurements on GB300 SM103.
    l2_flush = torch.zeros(64 * 1024 * 1024, dtype=torch.int32, device="cuda")

    max_rows = 64 * 4
    gen = torch.Generator(device="cuda").manual_seed(20261224)
    logits_full = torch.randn((max_rows, width), dtype=torch.float32, device="cuda", generator=gen)
    aux_i_full = torch.empty((max_rows, 10 * TOP_K), dtype=torch.int32, device="cuda")
    aux_l_full = torch.empty((max_rows, 10 * TOP_K), dtype=torch.float32, device="cuda")
    out_varlen = torch.empty((max_rows, TOP_K), dtype=torch.int32, device="cuda")
    out_c4 = torch.empty((max_rows, TOP_K), dtype=torch.int32, device="cuda")
    out_c8 = torch.empty((max_rows, TOP_K), dtype=torch.int32, device="cuda")
    out_ragged = torch.empty((max_rows, TOP_K), dtype=torch.int32, device="cuda")

    summary_lines = [
        f"[SM103 High-B TopK Cold-L2 Microbench (width={width}, ragged 750K-894K stragglers, median us/call)]",
        (
            f"{'B':>3} {'rows':>4} {'mean_kv':>8} {'max_kv':>7} | "
            f"{'varlen_us':>10} {'c4_us':>10} {'c8_us':>10} {'extra_us':>10} | "
            f"{'best':>10} {'44L_delta_ms':>12}"
        ),
    ]
    print(f"\n{summary_lines[0]}")
    print(summary_lines[1])

    for batch in (32, 40, 48, 56, 64):
        rows = batch * 4
        kv_list = _long_context_ragged_kv_lens(batch, width)
        kv_lens = torch.tensor(kv_list, dtype=torch.int32, device="cuda")
        logits = logits_full[:rows]
        aux_i = aux_i_full[:rows]
        aux_l = aux_l_full[:rows]
        ov = out_varlen[:rows]
        o4 = out_c4[:rows]
        o8 = out_c8[:rows]
        orag = out_ragged[:rows]

        # Exact lossless FP32 parity against independent torch.topk reference on all paths.
        if batch == 32:
            # At B=32 (rows=128), selector runs gvr_ragged; also run direct varlen for apples-to-apples.
            dsa_indexer_topk_decode(logits, kv_lens, orag, 4, aux_i, aux_l, selector=sel_varlen)
            _assert_lossless_topk_exact(logits, kv_lens, orag)
            dsa_topk_mod.selfsampling_topk_run_varlen(
                logits,
                kv_lens,
                ov,
                next_n=4,
                compress_ratio=1,
                max_seq_len=width,
                workspace=ws,
                wide_cta_rows=True,
                pdl=True,
            )
            cluster_radix_topk_decode(logits, kv_lens, o4, aux_i, aux_l, compiled=compiled_c4)
            cluster_radix_topk_decode(logits, kv_lens, o8, aux_i, aux_l, compiled=compiled_c8)
        else:
            dsa_indexer_topk_decode(logits, kv_lens, ov, 4, aux_i, aux_l, selector=sel_varlen)
            dsa_indexer_topk_decode(logits, kv_lens, o4, 4, aux_i, aux_l, selector=sel_c4)
            dsa_indexer_topk_decode(logits, kv_lens, o8, 4, aux_i, aux_l, selector=sel_c8)

        _assert_lossless_topk_exact(logits, kv_lens, ov)
        _assert_lossless_topk_exact(logits, kv_lens, o4)
        _assert_lossless_topk_exact(logits, kv_lens, o8)
        assert int(ws[:512].count_nonzero().item()) == 0, f"dirty GVR control header at B={batch}"

        # Cold-L2 timings.
        if batch == 32:
            t_varlen = _time_cold_l2(
                lambda: dsa_topk_mod.selfsampling_topk_run_varlen(
                    logits,
                    kv_lens,
                    ov,
                    next_n=4,
                    compress_ratio=1,
                    max_seq_len=width,
                    workspace=ws,
                    wide_cta_rows=True,
                    pdl=True,
                ),
                l2_flush,
            )
            t_c4 = _time_cold_l2(
                lambda: cluster_radix_topk_decode(
                    logits, kv_lens, o4, aux_i, aux_l, compiled=compiled_c4
                ),
                l2_flush,
            )
            t_c8 = _time_cold_l2(
                lambda: cluster_radix_topk_decode(
                    logits, kv_lens, o8, aux_i, aux_l, compiled=compiled_c8
                ),
                l2_flush,
            )
            t_ragged = _time_cold_l2(
                lambda: dsa_indexer_topk_decode(
                    logits, kv_lens, orag, 4, aux_i, aux_l, selector=sel_varlen
                ),
                l2_flush,
            )
            extra_str = f"{t_ragged:>8.1f}r"
        else:
            t_varlen = _time_cold_l2(
                lambda: dsa_indexer_topk_decode(
                    logits, kv_lens, ov, 4, aux_i, aux_l, selector=sel_varlen
                ),
                l2_flush,
            )
            t_c4 = _time_cold_l2(
                lambda: dsa_indexer_topk_decode(
                    logits, kv_lens, o4, 4, aux_i, aux_l, selector=sel_c4
                ),
                l2_flush,
            )
            t_c8 = _time_cold_l2(
                lambda: dsa_indexer_topk_decode(
                    logits, kv_lens, o8, 4, aux_i, aux_l, selector=sel_c8
                ),
                l2_flush,
            )
            extra_str = f"{'--':>10}"

        candidates = [("varlen", t_varlen), ("cluster_c4", t_c4), ("cluster_c8", t_c8)]
        best_name, best_us = min(candidates, key=lambda item: item[1])
        # Net 44-layer step delta of best cluster variant vs gvr_varlen (negative = faster).
        best_cluster_us = min(t_c4, t_c8)
        delta_44l_ms = (best_cluster_us - t_varlen) * 44.0 / 1000.0
        mean_kv = sum(kv_list) // len(kv_list)
        max_kv = max(kv_list)
        row_str = (
            f"{batch:>3} {rows:>4} {mean_kv:>8} {max_kv:>7} | "
            f"{t_varlen:>8.1f}us {t_c4:>8.1f}us {t_c8:>8.1f}us {extra_str} | "
            f"{best_name:>10} {delta_44l_ms:>+10.3f}ms"
        )
        summary_lines.append(row_str)
        print(row_str)
        assert t_varlen > 0.0 and t_c4 > 0.0 and t_c8 > 0.0

    # Verify CUDA-graph capture with zero capture allocations for ClusterRadix C=4 at B=64 (rows=256).
    rows_cg = 64 * 4
    kv_cg = torch.tensor(_long_context_ragged_kv_lens(64, width), dtype=torch.int32, device="cuda")
    out_cg = torch.empty((rows_cg, TOP_K), dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dsa_indexer_topk_decode(
            logits_full[:rows_cg],
            kv_cg,
            out_cg,
            4,
            aux_i_full[:rows_cg],
            aux_l_full[:rows_cg],
            selector=sel_c4,
        )
    assert torch.cuda.memory_allocated() == alloc_before
    out_cg.fill_(-7)
    g.replay()
    _assert_lossless_topk_exact(logits_full[:rows_cg], kv_cg, out_cg)

    summary_str = "\n".join(summary_lines)
    record_property("highb_topk_microbench", summary_str)
    warnings.warn(summary_str, UserWarning)
