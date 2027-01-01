# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU and 1-GPU C++ KVCM2 tests for MistralLarge4PerfCacheManager static non-TTL retention."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs.mistral_large4 import MistralLarge4Config
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    MistralLarge4PerfCacheManager,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import DataType, SamplingConfig
from tensorrt_llm.bindings.executor import KvCacheRetentionConfig
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

_SOURCES = [35 if layer >= 39 and (layer - 39) % 4 == 0 else layer for layer in range(72)]
_INDEX_LAYERS = [layer for layer in range(72) if layer < 17 or (layer - 17) % 4 >= 2]


@dataclass
class _StubManagerConfig:
    cold_tier_offload_min_priority: int = 30
    cache_tiers: list = field(default_factory=list)


def _make_manager(**overrides) -> MistralLarge4PerfCacheManager:
    probed = overrides.pop("probed_reuse", 0)
    mgr = object.__new__(MistralLarge4PerfCacheManager)
    state = {
        "enable_block_reuse": True,
        "is_draft": False,
        "is_estimating_kv_cache": False,
        "_has_cp_helix": False,
        "is_disagg": True,
        "tokens_per_block": 32,
        "kv_cache_map": {},
        "_ml4_auto_retention": True,
        "_ml4_cold_tier_offload_min_priority": 35,
        "_ml4_seen_conv_ids": OrderedDict(),
        "probe_context_reuse": lambda _req: probed,
    }
    state.update(overrides)
    mgr.__dict__.update(state)
    return mgr


def _make_req(
    prompt_len: int,
    *,
    req_id: int = 1,
    conv_id: object = "conv-1",
    retention_config: KvCacheRetentionConfig | None = None,
    is_dummy: bool = False,
) -> SimpleNamespace:
    conv = None if conv_id is None else SimpleNamespace(conversation_id=conv_id)
    return SimpleNamespace(
        py_request_id=req_id,
        prompt_len=prompt_len,
        kv_cache_retention_config=retention_config,
        py_conversation_params=conv,
        is_dummy=is_dummy,
        is_first_context_chunk=True,
    )


def _assert_ranges(cfg: KvCacheRetentionConfig, expected: list[tuple], decode_prio: int) -> None:
    actual = [
        (r.token_start, r.token_end, r.priority, r.duration_ms)
        for r in cfg.token_range_retention_configs
    ]
    assert actual == expected
    assert cfg.decode_retention_priority == decode_prio and cfg.decode_duration_ms is None


@pytest.mark.cpu_only
def test_build_manager_config_auto_offload_min_priority_and_override(monkeypatch) -> None:
    def _stub_base_build(self, kv_cache_config, *, tokens_per_block, cache_tiers):
        explicit = kv_cache_config.cold_tier_offload_min_priority
        return _StubManagerConfig(30 if explicit is None else explicit)

    monkeypatch.setattr(MistralLarge4CacheManager, "_build_manager_config", _stub_base_build)

    def _build(m, reuse, disk_path, explicit, disk_size=...):
        if disk_size is ...:
            disk_size = (64 << 20) if disk_path else None
        cfg = SimpleNamespace(
            enable_block_reuse=reuse,
            disk_cache_path=disk_path,
            disk_cache_size=disk_size,
            cold_tier_offload_min_priority=explicit,
        )
        return m._build_manager_config(cfg, tokens_per_block=32, cache_tiers=[])

    mgr = _make_manager(_ml4_auto_retention=False, _ml4_cold_tier_offload_min_priority=0)
    assert _build(mgr, True, "/tmp/kv_disk", None).cold_tier_offload_min_priority == 35
    assert mgr._ml4_auto_retention is True
    assert mgr._ml4_cold_tier_offload_min_priority == 35

    for exp in (0, 30, 35, 42):
        assert _build(mgr, True, "/tmp/kv_disk", exp).cold_tier_offload_min_priority == exp
        assert mgr._ml4_auto_retention is False
        assert mgr._ml4_cold_tier_offload_min_priority == exp
        assert mgr._retention_config_for_request(_make_req(8192)) is None

    for is_draft, is_est, reuse, disk_path, disk_size in (
        (False, False, True, None, None),
        (False, False, True, "/tmp/kv_disk", None),
        (False, False, True, "/tmp/kv_disk", 0),
        (False, False, False, "/tmp/kv_disk", 64 << 20),
        (True, False, True, "/tmp/kv_disk", 64 << 20),
        (False, True, True, "/tmp/kv_disk", 64 << 20),
    ):
        mgr_case = _make_manager(
            is_draft=is_draft,
            is_estimating_kv_cache=is_est,
            _ml4_auto_retention=False,
            _ml4_cold_tier_offload_min_priority=0,
        )
        assert (
            _build(mgr_case, reuse, disk_path, None, disk_size).cold_tier_offload_min_priority == 30
        )
        assert mgr_case._ml4_auto_retention is False
        assert mgr_case._ml4_cold_tier_offload_min_priority == 30


@pytest.mark.cpu_only
def test_static_retention_filter_policy_prepare_and_lru(monkeypatch) -> None:
    explicit_cfg = KvCacheRetentionConfig(
        [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 80, None)]
    )
    for bad_mgr, bad_req in (
        (
            _make_manager(_ml4_auto_retention=False, _ml4_cold_tier_offload_min_priority=30),
            _make_req(8192),
        ),
        (
            _make_manager(_ml4_auto_retention=False, _ml4_cold_tier_offload_min_priority=42),
            _make_req(8192),
        ),
        (_make_manager(is_draft=True), _make_req(8192)),
        (_make_manager(enable_block_reuse=False), _make_req(8192)),
        (_make_manager(is_estimating_kv_cache=True), _make_req(8192)),
        (_make_manager(), _make_req(8192, is_dummy=True)),
    ):
        assert bad_mgr._retention_config_for_request(bad_req) is None
    assert (
        _make_manager()._retention_config_for_request(
            _make_req(8192, retention_config=explicit_cfg)
        )
        is explicit_cfg
    )

    mgr = _make_manager(probed_reuse=0)
    captured: list[KvCacheRetentionConfig] = []
    should_create = {"ok": False}

    def _stub_prepare(self, req, reuse_limit=None):
        captured.append(self._retention_config_for_request(req))
        if should_create["ok"]:
            self.kv_cache_map[req.py_request_id] = object()
            return 0
        return None

    monkeypatch.setattr(MistralLarge4CacheManager, "prepare_context_cache", _stub_prepare)

    req_t0 = _make_req(8192, req_id=10, conv_id="short-conv")
    assert mgr.prepare_context_cache(req_t0) is None
    assert "short-conv" not in mgr._ml4_seen_conv_ids
    _assert_ranges(captured[-1], [(0, None, 30, None)], 30)

    should_create["ok"] = True
    assert mgr.prepare_context_cache(req_t0) == 0
    assert "short-conv" in mgr._ml4_seen_conv_ids
    _assert_ranges(captured[-1], [(0, None, 30, None)], 30)

    assert mgr.prepare_context_cache(_make_req(12288, req_id=11, conv_id="short-conv")) == 0
    _assert_ranges(captured[-1], [(0, None, 50, None)], 50)

    mgr.probe_context_reuse = lambda _req: 4096
    assert mgr.prepare_context_cache(_make_req(8192, req_id=12, conv_id="partial-t0")) == 0
    _assert_ranges(captured[-1], [(0, 4096, 50, None), (4096, None, 30, None)], 30)

    mgr.probe_context_reuse = lambda _req: 8192
    assert mgr.prepare_context_cache(_make_req(8192, req_id=13, conv_id="full-t0")) == 0
    _assert_ranges(captured[-1], [(0, None, 50, None)], 50)

    mgr.probe_context_reuse = lambda _req: 0
    for rid, plen, cid in ((14, 16384, "edge-t0"), (15, 32768, "long-t0"), (16, 4096, None)):
        assert mgr.prepare_context_cache(_make_req(plen, req_id=rid, conv_id=cid)) == 0
        _assert_ranges(captured[-1], [(0, None, 50, None)], 50)

    assert mgr.RETENTION_SEEN_CONV_CAP == 65536
    mgr._ml4_seen_conv_ids.clear()
    mgr.RETENTION_SEEN_CONV_CAP = 4
    for i in range(5):
        assert mgr._mark_conversation_seen(f"c{i}") is True
    assert list(mgr._ml4_seen_conv_ids) == ["c1", "c2", "c3", "c4"]
    assert mgr._mark_conversation_seen("c1") is False
    assert list(mgr._ml4_seen_conv_ids) == ["c2", "c3", "c4", "c1"]


def _real_ml4_manager(
    *, disk_path: str | None, disk_size: int | None = None, offload_min_priority: int | None = None
) -> MistralLarge4PerfCacheManager:
    cfg = MistralLarge4Config(
        num_hidden_layers=72,
        kv_source_layers=_SOURCES,
        index_sharing=["full" if layer in _INDEX_LAYERS else "shared" for layer in range(72)],
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
    )
    kv_cfg = KvCacheConfig(
        enable_block_reuse=True,
        max_gpu_total_bytes=24 << 20,
        host_cache_size=48 << 20,
        disk_cache_size=disk_size,
        disk_cache_path=disk_path,
        cold_tier_offload_min_priority=offload_min_priority,
    )
    sparse = DeepSeekSparseAttentionConfig(index_n_heads=32, index_head_dim=128, index_topk=2048)
    return MistralLarge4PerfCacheManager(
        kv_cache_config=kv_cfg,
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=72,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=32,
        max_seq_len=1024,
        max_batch_size=16,
        max_num_tokens=1024,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.FP8,
        sparse_attention_config=sparse,
        pretrained_config=cfg,
        is_disagg=True,
    )


def _real_req(
    req_id: int,
    tokens: list[int],
    conv_id: str | None,
    *,
    retention_config: KvCacheRetentionConfig | None = None,
) -> LlmRequest:
    req = LlmRequest(
        request_id=req_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        kv_cache_retention_config=retention_config,
    )
    req.state = LlmRequestState.CONTEXT_INIT
    if conv_id is not None:
        req.py_conversation_params = SimpleNamespace(conversation_id=conv_id)
    return req


def _run_real_context(
    mgr: MistralLarge4PerfCacheManager, req: LlmRequest, *, fill_seed: int | None = None
) -> list[int]:
    batch = ScheduledRequests()
    batch.append_context_request(req)
    mgr.prepare_resources(batch)
    assert mgr.prepare_context(req)
    assert mgr.resize_context(req, num_tokens=req.context_remaining_length)
    n_blk = (req.prompt_len + 31) // 32
    blocks = list(mgr.get_batch_cache_indices([req.py_request_id], raw_indices=True)[0][:n_blk])
    if fill_seed is not None:
        latent = mgr.get_latent_pool()
        for ordinal, blk in enumerate(blocks):
            latent[blk].fill_(1 + ((fill_seed + 13 * ordinal) % 250))
        torch.cuda.current_stream(latent.device).synchronize()
    req.context_current_position = req.prompt_len
    mgr.update_context_resources(batch)
    return blocks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_kvcm2_static_filter_zero_cold_writes_and_exact_reload(
    tmp_path,
) -> None:
    torch.cuda.init()
    disk_a, disk_b = tmp_path / "disk_a", tmp_path / "disk_b"
    disk_a.mkdir()
    disk_b.mkdir()
    for dp, dsz, override, expected in ((None, None, None, 30), (str(disk_b), 64 << 20, 0, 0)):
        m = _real_ml4_manager(disk_path=dp, disk_size=dsz, offload_min_priority=override)
        try:
            assert m.impl.init_config.cold_tier_offload_min_priority == expected
        finally:
            m.shutdown()

    mgr = _real_ml4_manager(disk_path=str(disk_a), disk_size=128 << 20)
    try:
        assert mgr.impl.init_config.cold_tier_offload_min_priority == 35
        mgr.RETENTION_SHORT_T0_MAX_TOKENS = 96

        short_tokens = [100 + i for i in range(64)]
        r_short = _real_req(1, short_tokens, "conv-short-t0")
        _run_real_context(mgr, r_short, fill_seed=11)
        assert mgr.kv_cache_map[1].get_page_priorities(0) == [30, 30]
        mgr.free_resources(r_short)

        low_prio = KvCacheRetentionConfig(
            [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 30, None)]
        )
        pressure, next_id = [], 10
        while mgr.get_storage_statistics(CacheLevel(0))[0].evictable > 0:
            g0 = mgr.get_storage_statistics(CacheLevel(0))[0]
            take_blocks = min(8, g0.free + g0.evictable)
            assert take_blocks > 0 and next_id < 40
            p_req = _real_req(
                next_id,
                [next_id * 10000 + i for i in range(take_blocks * 32)],
                f"pressure-{next_id}",
                retention_config=low_prio,
            )
            _run_real_context(mgr, p_req)
            pressure.append(p_req)
            next_id += 1
        for p_req in pressure:
            mgr.free_resources(p_req)

        assert mgr.probe_prefix_match_length(short_tokens + [999999]) == 0
        assert sum(s.evictable for s in mgr.get_storage_statistics(CacheLevel(1))) == 0
        assert sum(s.evictable for s in mgr.get_storage_statistics(CacheLevel(2))) == 0

        long_tokens = [20000 + i for i in range(128)]
        r_long = _real_req(100, long_tokens, "conv-long-t0")
        long_blocks = _run_real_context(mgr, r_long, fill_seed=42)
        assert mgr.kv_cache_map[100].get_page_priorities(0) == [50, 50, 50, 50]
        ref_long = mgr.get_latent_pool()[long_blocks].clone().cpu()
        mgr.free_resources(r_long)

        promo_t0_tokens = [50000 + i for i in range(64)]
        r_p0 = _real_req(101, promo_t0_tokens, "conv-promote")
        p0_blocks = _run_real_context(mgr, r_p0, fill_seed=77)
        assert mgr.kv_cache_map[101].get_page_priorities(0) == [30, 30]
        ref_promo = mgr.get_latent_pool()[p0_blocks].clone().cpu()
        mgr.free_resources(r_p0)

        r_p1 = _real_req(102, promo_t0_tokens + [60000 + i for i in range(32)], "conv-promote")
        _run_real_context(mgr, r_p1)
        assert mgr.kv_cache_map[102].get_page_priorities(0) == [50, 50, 50]
        mgr.free_resources(r_p1)

        perm_id = 200
        while (
            sum(s.evictable for s in mgr.get_storage_statistics(CacheLevel(2))) == 0
            and perm_id < 400
        ):
            filler = _real_req(perm_id, [perm_id * 10000 + i for i in range(256)], None)
            _run_real_context(mgr, filler)
            mgr.free_resources(filler)
            perm_id += 1
        assert sum(s.evictable for s in mgr.get_storage_statistics(CacheLevel(2))) > 0

        for rid, prefix, ref, cid in (
            (998, long_tokens, ref_long, "conv-long-t0"),
            (999, promo_t0_tokens, ref_promo, "conv-promote"),
        ):
            exact_blocks = min(len(ref), mgr.probe_prefix_match_length(prefix + [999999]) // 32)
            assert exact_blocks >= 2
            r_reload = _real_req(rid, prefix + [70000 + i for i in range(32)], cid)
            r_blocks = _run_real_context(mgr, r_reload)
            reloaded = mgr.get_latent_pool()[r_blocks[:exact_blocks]].clone().cpu()
            torch.testing.assert_close(reloaded, ref[:exact_blocks], rtol=0, atol=0)
            mgr.free_resources(r_reload)

        hit_req = _real_req(5001, long_tokens + [80000 + i for i in range(32)], "probe-hit")
        miss_req = _real_req(5002, [999000 + i for i in range(256)], "probe-miss")
        assert mgr.probe_context_reuse(hit_req) > 0
        assert mgr.probe_context_reuse(miss_req) == 0
    finally:
        mgr.shutdown()


@pytest.mark.cpu_only
def test_p40flat_subagent_retention_policy_and_disk_tier_wiring(monkeypatch) -> None:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskCacheTierConfig

    has_tier_prio = hasattr(DiskCacheTierConfig, "offload_min_priority")
    disk_tier = (
        DiskCacheTierConfig(quota=64 << 20, path="/tmp")
        if has_tier_prio
        else SimpleNamespace(quota=64 << 20, path="/tmp", offload_min_priority=0)
    )

    def _stub_base_build(self, kv_cache_config, *, tokens_per_block, cache_tiers):
        explicit = kv_cache_config.cold_tier_offload_min_priority
        return _StubManagerConfig(
            cold_tier_offload_min_priority=30 if explicit is None else explicit,
            cache_tiers=list(cache_tiers),
        )

    monkeypatch.setattr(MistralLarge4CacheManager, "_build_manager_config", _stub_base_build)
    if not has_tier_prio:
        # Also verify real DiskCacheTierConfig without offload_min_priority passes through untouched.
        plain_mgr = _make_manager(_ml4_cold_tier_offload_min_priority=0)
        plain_built = plain_mgr._build_manager_config(
            SimpleNamespace(
                enable_block_reuse=True,
                disk_cache_path="/tmp/kv_disk",
                disk_cache_size=64 << 20,
                cold_tier_offload_min_priority=None,
            ),
            tokens_per_block=32,
            cache_tiers=[DiskCacheTierConfig(quota=64 << 20, path="/tmp")],
        )
        assert plain_built.cold_tier_offload_min_priority == 35
        assert plain_mgr._ml4_disk_offload_min_priority == 0

    mgr = _make_manager(_ml4_cold_tier_offload_min_priority=0)
    built = mgr._build_manager_config(
        SimpleNamespace(
            enable_block_reuse=True,
            disk_cache_path="/tmp/kv_disk",
            disk_cache_size=64 << 20,
            cold_tier_offload_min_priority=None,
        ),
        tokens_per_block=32,
        cache_tiers=[disk_tier],
    )
    assert built.cold_tier_offload_min_priority == 35
    assert getattr(disk_tier, "offload_min_priority", 0) == 0
    assert getattr(built.cache_tiers[0], "offload_min_priority", 0) == 45
    assert mgr._ml4_disk_offload_min_priority == 45

    def _make_sub_req(
        prompt_len: int,
        *,
        req_id: int,
        conv_id: str,
        affinity_id: str = "parent-conv",
    ) -> SimpleNamespace:
        req = _make_req(prompt_len, req_id=req_id, conv_id=conv_id)
        req.py_scheduling_params = SimpleNamespace(subagent_affinity_id=affinity_id)
        return req

    # Subagent T0 pure uncached < 160k -> prio 40.
    mgr.probe_context_reuse = lambda _req: 0
    _assert_ranges(
        mgr._retention_config_for_request(_make_sub_req(100_000, req_id=20, conv_id="sub-short")),
        [(0, None, 40, None)],
        40,
    )
    # Subagent T0 pure uncached >= 160k -> prio 50.
    _assert_ranges(
        mgr._retention_config_for_request(_make_sub_req(163_840, req_id=21, conv_id="sub-long")),
        [(0, None, 50, None)],
        50,
    )
    # Subagent T>=1 (seen conv) -> [0, matched)=50, [matched, None)=40.
    mgr._mark_conversation_seen("sub-seen")
    mgr.probe_context_reuse = lambda _req: 32_768
    _assert_ranges(
        mgr._retention_config_for_request(_make_sub_req(120_000, req_id=22, conv_id="sub-seen")),
        [(0, 32_768, 50, None), (32_768, None, 40, None)],
        40,
    )
    # Subagent T>=1 with full prompt match keeps reused prefix at 50 and suffix/decode at 40.
    mgr.probe_context_reuse = lambda _req: 120_000
    _assert_ranges(
        mgr._retention_config_for_request(_make_sub_req(120_000, req_id=23, conv_id="sub-seen")),
        [(0, 120_000, 50, None), (120_000, None, 40, None)],
        40,
    )
    # Root conversation (affinity_id == conv_id) keeps all tokens at prio 50.
    mgr.probe_context_reuse = lambda _req: 0
    _assert_ranges(
        mgr._retention_config_for_request(
            _make_sub_req(100_000, req_id=24, conv_id="root-conv", affinity_id="root-conv")
        ),
        [(0, None, 50, None)],
        50,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_kvcm2_p40flat_disk_filter(tmp_path) -> None:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import DiskCacheTierConfig

    if not hasattr(DiskCacheTierConfig, "offload_min_priority"):
        pytest.skip("requires DiskCacheTierConfig.offload_min_priority")
    torch.cuda.init()
    disk_dir = tmp_path / "disk_p40"
    disk_dir.mkdir()
    mgr = _real_ml4_manager(disk_path=str(disk_dir), disk_size=128 << 20)
    try:
        disk_tiers = [
            t for t in mgr.impl.init_config.cache_tiers if hasattr(t, "offload_min_priority")
        ]
        assert len(disk_tiers) == 1 and disk_tiers[0].offload_min_priority == 45

        tokens = [88000 + i for i in range(128)]
        req = _real_req(701, tokens, None)
        blocks = _run_real_context(mgr, req, fill_seed=91)
        ref = mgr.get_latent_pool()[blocks].clone().cpu()
        mgr.free_resources(req)

        # Push committed pages to Host by running low-priority pressure requests on GPU.
        low_prio = KvCacheRetentionConfig(
            [KvCacheRetentionConfig.TokenRangeRetentionConfig(0, None, 30, None)]
        )
        pressure_reqs = []
        for idx in range(12):
            g0 = mgr.get_storage_statistics(CacheLevel(0))[0]
            if sum(s.evictable for s in mgr.get_storage_statistics(CacheLevel(1))) >= 4:
                break
            take = min(8, g0.free + g0.evictable)
            if take <= 0:
                break
            pr = _real_req(
                800 + idx,
                [(800 + idx) * 10000 + i for i in range(take * 32)],
                f"p-{idx}",
                retention_config=low_prio,
            )
            _run_real_context(mgr, pr)
            pressure_reqs.append(pr)
        for pr in pressure_reqs:
            mgr.free_resources(pr)

        assert sum(s.evictable for s in mgr.get_storage_statistics(CacheLevel(1))) >= 4
        next_req = _real_req(702, tokens + [99000 + i for i in range(32)], None)
        r_blocks = _run_real_context(mgr, next_req)
        reloaded = mgr.get_latent_pool()[r_blocks[:4]].clone().cpu()
        torch.testing.assert_close(reloaded, ref[:4], rtol=0, atol=0)
        mgr.free_resources(next_req)
    finally:
        mgr.shutdown()
