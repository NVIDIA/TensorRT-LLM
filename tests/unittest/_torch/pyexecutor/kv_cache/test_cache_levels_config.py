# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
from pydantic import ValidationError

from tensorrt_llm.llmapi import KvCacheLevelsConfig
from tensorrt_llm.llmapi.llm_args import (
    ColdPageQuantizationCompressionConfig,
    KvCacheConfig,
    SleepConfig,
    TorchLlmArgs,
)

pytestmark = pytest.mark.cpu_only

MIXED = dict(dtype="mixed_nvfp4_fp8", mixed_precision_first_n=64, mixed_precision_last_n=64)


def _kv(**fields) -> KvCacheConfig:
    fields.setdefault("use_kv_cache_manager_v2", True)
    return KvCacheConfig(**fields)


def _args(kv_cache_config, compression=None, **fields) -> TorchLlmArgs:
    return TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=kv_cache_config,
        kv_cache_compression_config=compression,
        **fields,
    )


def test_the_shares_default_to_the_features_own_and_are_checked_for_range():
    shares = KvCacheLevelsConfig()
    assert (
        shares.gpu_low_precision_fraction,
        shares.host_low_precision_fraction,
        shares.disk_low_precision_fraction,
    ) == (None,) * 3
    assert KvCacheConfig().cache_levels is None
    KvCacheLevelsConfig(
        gpu_low_precision_fraction=0.0,
        host_low_precision_fraction=1.0,
        disk_low_precision_fraction=0.0,
    )
    # gpu.hi can never be empty (a request must fit it); the host and the disk may hold one precision only.
    for bad in (
        dict(gpu_low_precision_fraction=1.0),
        dict(gpu_low_precision_fraction=-0.1),
        dict(host_low_precision_fraction=1.5),
    ):
        with pytest.raises(ValidationError):
            KvCacheLevelsConfig(**bad)
    with pytest.raises(ValidationError):
        KvCacheLevelsConfig(
            gpu_low_precision_fraction=0.5, low_format="raw"
        )  # no field beyond the three shares


def test_the_short_form_lists_the_shares_of_the_gpu_the_host_and_the_disk():
    host, disk = (
        dict(host_cache_size=1 << 30),
        dict(disk_cache_size=1 << 30, disk_cache_path="/tmp"),
    )
    assert _kv(cache_levels=[0.8]).cache_levels == KvCacheLevelsConfig(
        gpu_low_precision_fraction=0.8
    )
    assert _kv(cache_levels=[0.8, 0.2], **host).cache_levels == KvCacheLevelsConfig(
        gpu_low_precision_fraction=0.8, host_low_precision_fraction=0.2
    )
    shares = _kv(cache_levels=(0.8, 0.2, 0.5), **host, **disk).cache_levels
    assert shares.disk_low_precision_fraction == 0.5
    for bad in ([], [0.5, 0.5, 0.5, 0.5], [1.0], [0.5, 1.5]):
        with pytest.raises(ValidationError):
            _kv(cache_levels=bad, **host)
    # The named form's checks of the configuration hold for the short form too.
    with pytest.raises(ValidationError, match="host_cache_size is 0"):
        _kv(cache_levels=[0.5, 0.5], host_cache_size=0)


def test_the_kv_cache_config_refuses_shares_it_has_no_level_for():
    with pytest.raises(ValidationError, match="requires use_kv_cache_manager_v2"):
        KvCacheConfig(
            cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.3),
            use_kv_cache_manager_v2=False,
        )
    with pytest.raises(ValidationError, match="host_cache_size is 0"):
        _kv(cache_levels=KvCacheLevelsConfig(host_low_precision_fraction=0.5), host_cache_size=0)
    with pytest.raises(ValidationError, match="disk_cache_size is"):
        _kv(
            cache_levels=KvCacheLevelsConfig(disk_low_precision_fraction=0.5),
            host_cache_size=1 << 30,
        )
    accepted = _kv(
        cache_levels=KvCacheLevelsConfig(
            gpu_low_precision_fraction=0.3, host_low_precision_fraction=1.0
        ),
        host_cache_size=1 << 30,
    )
    assert accepted.cache_levels.gpu_low_precision_fraction == 0.3


def test_cold_page_v2_is_an_option_of_the_nvfp4_cold_page_only():
    default = ColdPageQuantizationCompressionConfig()
    assert default.cold_page_v2 is False and default.model_dump()["cold_page_v2"] is False
    assert ColdPageQuantizationCompressionConfig(cold_page_v2=True).quant == "nvfp4"
    # TurboQuant pages leave the GPU through main's cold-page codec; cold_page_v2 would quantize them twice.
    with pytest.raises(
        ValidationError, match="cold_page_v2 cannot be combined with quant='turboquant'"
    ):
        ColdPageQuantizationCompressionConfig(quant="turboquant", cold_page_v2=True)
    assert ColdPageQuantizationCompressionConfig(quant="turboquant").cold_page_v2 is False
    # The cold-page first N / last N window keeps high-precision pages below the GPU, cold_page_v2 none.
    with pytest.raises(ValidationError, match="mixed_precision_first_n / mixed_precision_last_n"):
        ColdPageQuantizationCompressionConfig(cold_page_v2=True, mixed_precision_first_n=64)
    with pytest.raises(ValidationError):  # an NVFP4 option is not a TurboQuant option
        ColdPageQuantizationCompressionConfig(quant="turboquant", nvfp4_residual_dim=0)


def test_the_arguments_accept_the_features_with_their_shares():
    host = 1 << 30
    _args(_kv(**MIXED, cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.25)))
    _args(
        _kv(
            cache_levels=KvCacheLevelsConfig(host_low_precision_fraction=0.5), host_cache_size=host
        ),
        ColdPageQuantizationCompressionConfig(
            mixed_precision_first_n=64, mixed_precision_last_n=64
        ),
    )
    _args(
        _kv(cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.3), host_cache_size=host),
        ColdPageQuantizationCompressionConfig(cold_page_v2=True),
    )
    # Nothing configured is main's configuration.
    assert _args(_kv()).kv_cache_config.cache_levels is None


def test_the_arguments_refuse_what_no_feature_builds_levels_for():
    with pytest.raises(ValidationError, match="neither is configured"):
        _args(_kv(cache_levels=KvCacheLevelsConfig(gpu_low_precision_fraction=0.3)))
    with pytest.raises(ValidationError, match="neither is configured"):
        _args(
            _kv(
                cache_levels=KvCacheLevelsConfig(host_low_precision_fraction=1.0),
                host_cache_size=1 << 30,
            )
        )


def test_cold_page_v2_refuses_sleep_and_beam_search():
    v2 = ColdPageQuantizationCompressionConfig(cold_page_v2=True)
    host = _kv(host_cache_size=1 << 30)
    with pytest.raises(ValidationError, match="cold_page_v2 with sleep_config is not supported"):
        _args(host, v2, sleep_config=SleepConfig())
    with pytest.raises(ValidationError, match="requires single-beam execution"):
        _args(host, v2, max_beam_width=2)
    # Main's cold page keeps both.
    _args(host, ColdPageQuantizationCompressionConfig(), sleep_config=SleepConfig())


def test_the_mixed_dtype_keeps_mains_refusals():
    with pytest.raises(ValidationError, match="use_kv_cache_manager_v2=True"):
        _args(KvCacheConfig(**MIXED, use_kv_cache_manager_v2=False))
    with pytest.raises(
        ValidationError, match="cannot be combined with kv_cache_compression_config"
    ):
        _args(_kv(**MIXED, host_cache_size=1 << 30), ColdPageQuantizationCompressionConfig())
    with pytest.raises(ValidationError, match="sleep_config is not supported"):
        _args(_kv(**MIXED), sleep_config=SleepConfig())


def test_cold_page_v2_fails_fast_when_cache_levels_cannot_run():
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels import plan

    def _run_choice(compression_cfg, *, is_v2=True, host_cache_size=1 << 30):
        kv = _kv(host_cache_size=host_cache_size)
        llm_args = _args(kv, compression_cfg)
        factory = object.__new__(KvCacheCreator)
        factory._llm_args = llm_args
        factory._kv_cache_config = llm_args.kv_cache_config
        factory._is_kv_cache_manager_v2 = is_v2
        factory._kv_cache_manager_cls = KVCacheManagerV2
        factory._cache_levels_decided = False
        factory._cache_levels_deciding = False
        factory._cache_levels_choice = None
        factory._model_engine = SimpleNamespace(
            model=SimpleNamespace(
                model_config=SimpleNamespace(
                    quant_config=None,
                    modeling_v2_target=None,
                    sparse_attention_config=None,
                )
            ),
            attn_runtime_features=SimpleNamespace(chunked_prefill=True),
        )
        factory._cache_levels_facts = lambda: plan.CacheLevelsFacts(
            kv_cache_config=llm_args.kv_cache_config,
            kv_dtype=None,
            attn_backend="TRTLLM",
            sm_version=100,
            compression_config=compression_cfg,
        )
        return factory._choose_cache_levels()

    with pytest.raises(ValueError, match="cold_page_v2=True requires cache levels"):
        _run_choice(ColdPageQuantizationCompressionConfig(cold_page_v2=True), is_v2=False)
    with pytest.raises(ValueError, match="cold_page_v2=True requires cache levels"):
        _run_choice(
            ColdPageQuantizationCompressionConfig(cold_page_v2=True),
            is_v2=True,
            host_cache_size=0,
        )
    # Plain cold page (cold_page_v2=False) keeps main's legacy fallback when V1 is selected.
    plain = _run_choice(ColdPageQuantizationCompressionConfig(), is_v2=False)
    assert not plain.runs and plain.keeps_mains_code


def test_default_mixed_dsv4_sets_hot_window_blocks_and_explicit_share_wins():
    from dataclasses import replace
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels import plan

    kv = SimpleNamespace(cache_levels=None, max_util_for_resume=0.95)
    manager = SimpleNamespace(
        _cache_levels_gpu_quota=1 << 30,
        _cache_levels_kv_cache_config=kv,
        tokens_per_block=128,
        max_draft_len=0,
        num_extra_kv_tokens=0,
        max_num_tokens=8192,
        max_seq_len=8192,
        _get_generation_request_capacity=lambda: 16,
        _gpu_quota_for_max_tokens=lambda padded, util: 944774225 - 4 * (2 << 20),
        is_estimating_kv_cache=False,
    )
    choice = plan.LevelChoice(
        plan.MIXED_DTYPE, True, "dsv4_records", "mixed", window=(256, 256), chunked_prefill=True
    )
    shares, blocks = plan._shares(manager, choice, None)
    assert blocks == 229 and shares["gpu"][1] is False

    # Explicit user share takes precedence and does not install a default window cap.
    kv.cache_levels = SimpleNamespace(
        gpu_low_precision_fraction=0.25,
        host_low_precision_fraction=None,
        disk_low_precision_fraction=None,
    )
    shares_pin, blocks_pin = plan._shares(manager, choice, None)
    assert blocks_pin is None and shares_pin["gpu"] == (0.25, True)

    # Non-dsv4 formats do not attach a hot_window_blocks cap.
    kv.cache_levels = None
    _, blocks_dsa = plan._shares(manager, replace(choice, low_format="fp8rope"), None)
    _, blocks_dense = plan._shares(manager, replace(choice, low_format="nvfp4_rows"), None)
    assert blocks_dsa is None and blocks_dense is None


def _fake_reuse_manager(stats, page_levels, pools_fn=lambda _level: [0]):
    from types import SimpleNamespace

    import numpy as np

    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BufferConfig,
        CacheTier,
        GpuCacheTierConfig,
        HostCacheTierConfig,
        KVCacheManagerConfig,
    )

    init_cfg = KVCacheManagerConfig(
        tokens_per_block=32,
        cache_tiers=[
            GpuCacheTierConfig(quota=8 << 20, evict=[1], transfer=[1]),
            GpuCacheTierConfig(quota=8 << 20, codec_index=0, evict=[2]),
            HostCacheTierConfig(quota=16 << 20, codec_index=0, restore=[1]),
        ],
        layers=[AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=1024)])],
    )
    native = SimpleNamespace(
        init_config=init_cfg,
        cache_tier_list=[CacheTier.GPU_MEM, CacheTier.GPU_MEM, CacheTier.HOST_MEM],
        get_life_cycle_pool_group_indices=pools_fn,
        get_storage_statistics=lambda level: stats[int(level)],
    )
    restore = [1 if lv in (1, 2) else 0 for lv in page_levels]
    kv_cache = SimpleNamespace(
        num_committed_tokens=len(page_levels) * 32,
        get_page_info=lambda _g: {
            "level": np.array(page_levels, dtype=np.int8),
            "slot": np.arange(len(page_levels), dtype=np.int32),
            "num_lockers": np.zeros(len(page_levels), dtype=np.uint16),
            "committed": np.ones(len(page_levels), dtype=bool),
            "restore_level": np.array(restore, dtype=np.int8),
        },
    )
    return SimpleNamespace(impl=native, tokens_per_block=32, _encoded_gpu_level=1), kv_cache


def test_reuse_fit_cut_trims_incoming_low_blocks_and_validates_global_headroom(monkeypatch):
    from types import SimpleNamespace

    import tensorrt_llm._torch.pyexecutor.kv_cache.levels.reuse as reuse_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.reuse import reuse_fit_cut

    st = lambda tot, free, ev: SimpleNamespace(total=tot, free=free, evictable=ev)  # noqa: E731
    mgr, kc = _fake_reuse_manager({0: [st(512, 300, 54)], 1: [st(43, 0, 4)]}, [2] * 39)
    assert reuse_fit_cut(mgr, kc, prompt_tokens=180 * 32) == 4 * 32
    mgr, kc = _fake_reuse_manager({0: [st(512, 300, 54)], 1: [st(43, 0, 43)]}, [2] * 39)
    assert reuse_fit_cut(mgr, kc, prompt_tokens=180 * 32) is None
    mgr, kc = _fake_reuse_manager({0: [st(512, 50, 50)], 1: [st(43, 0, 4)]}, [2] * 39)
    assert reuse_fit_cut(mgr, kc, prompt_tokens=180 * 32) is None
    mgr, kc = _fake_reuse_manager({0: [st(512, 300, 54)], 1: [st(43, 0, 4)]}, [1, 1] + [2] * 37)
    assert reuse_fit_cut(mgr, kc, prompt_tokens=180 * 32) == 4 * 32
    monkeypatch.setattr(reuse_mod, "read_in_place_layer_groups", lambda _n: frozenset({0, 1}))
    mgr, kc = _fake_reuse_manager(
        {0: [st(512, 300, 54)], 1: [st(10, 4, 0)]}, [2, 2, 2], lambda _lv: [0, 0]
    )
    assert reuse_fit_cut(mgr, kc, prompt_tokens=10 * 32) == 2 * 32
    mgr, kc = _fake_reuse_manager(
        {0: [st(10, 6, 0)], 1: [st(9, 1, 0), st(9, 3, 0)]},
        [2, 2, 2, 2],
        lambda lv: [0, 0] if int(lv) == 0 else [0, 1],
    )
    assert reuse_fit_cut(mgr, kc, prompt_tokens=5 * 32) is None


def test_choose_levels_handles_plain_v1_manager_class_without_attribute_error():
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import CacheLevelsFacts, choose_levels

    class _PlainV1Manager:
        pass

    args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            dtype="mixed_nvfp4_fp8",
            use_kv_cache_manager_v2=False,
            mixed_precision_kv=SimpleNamespace(first_n=64, last_n=64, high="fp8", low="nvfp4"),
            cache_levels=None,
        ),
        kv_cache_compression_config=None,
        max_beam_width=1,
        enable_locality_domains=False,
        kv_connector_config=None,
        sparse_attention_config=None,
        context_parallel_size=1,
    )
    choice = choose_levels(args, None, _PlainV1Manager, CacheLevelsFacts())
    assert choice is not None and choice.keeps_mains_code
    assert any("V1" in r for r in choice.reasons)


def test_build_cache_tiers_rejects_unreachable_native_disk_and_zero_native_gpu():
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels import plan
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        DiskCacheTierConfig,
        GpuCacheTierConfig,
        HostCacheTierConfig,
    )

    choice = plan.LevelChoice(plan.COLD_PAGE, True, "fp8rope", "cold_page_v2")
    kv_unreach = SimpleNamespace(
        cache_levels=SimpleNamespace(
            gpu_low_precision_fraction=0.4,
            host_low_precision_fraction=1.0,
            disk_low_precision_fraction=0.5,
        )
    )
    mgr = SimpleNamespace(_cache_levels_kv_cache_config=kv_unreach, tokens_per_block=64)
    tiers = [
        GpuCacheTierConfig(quota=100 << 20),
        HostCacheTierConfig(quota=100 << 20),
        DiskCacheTierConfig(quota=100 << 20, path="/tmp"),
    ]
    with pytest.raises(ValueError, match="no incoming route"):
        plan.build_cache_tiers(mgr, choice, tiers)

    kv_zero_gpu = SimpleNamespace(
        cache_levels=SimpleNamespace(
            gpu_low_precision_fraction=0.999999999,
            host_low_precision_fraction=None,
            disk_low_precision_fraction=None,
        )
    )
    mgr2 = SimpleNamespace(_cache_levels_kv_cache_config=kv_zero_gpu, tokens_per_block=64)
    with pytest.raises(ValueError, match="native GPU quota rounds to 0"):
        plan.build_cache_tiers(mgr2, choice, [GpuCacheTierConfig(quota=10)])


def test_strict_window_cut_first_n_zero_non_aligned_and_speculative(monkeypatch):
    """T6: strict reuse arithmetic across first_n=0, last_n=0, non-aligned windows, and draft rewind."""
    from types import SimpleNamespace

    import numpy as np

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels import plan, reuse

    monkeypatch.setattr(reuse, "read_in_place_layer_groups", lambda _native: [0])
    monkeypatch.setattr(
        reuse,
        "native_levels",
        lambda _native: [SimpleNamespace(codec_index=None), SimpleNamespace(codec_index=0)],
    )
    kv_cache = SimpleNamespace(
        get_page_info=lambda _g: {"level": np.array([0, 0, 1, 1, 1], dtype=np.int32)}
    )
    cases = [
        # (first_n, last_n, reuse_mode, prompt_tokens, max_draft, expected_cut)
        (64, 64, "strict", 161, 0, 96),
        (64, 64, "strict", 161, 4, 64),
        (64, 0, "strict", 161, 0, None),
        (0, 64, "default", 161, 0, 96),  # first_n=0 forces strict even under default!
        (96, 96, "strict", 161, 0, 64),
        (64, 64, "strict", 257, 0, None),
    ]
    for first_n, last_n, mode, prompt_tokens, draft, expected in cases:
        mgr = SimpleNamespace(
            impl=SimpleNamespace(),
            _cache_levels_choice=plan.LevelChoice(
                plan.MIXED_DTYPE, True, "fp8rope", "mixed_nvfp4_fp8", window=(first_n, last_n)
            ),
            _cache_levels_kv_cache_config=SimpleNamespace(mixed_precision_reuse=mode),
            max_draft_len=draft,
            num_extra_kv_tokens=0,
        )
        assert reuse._strict_window_cut(mgr, kv_cache, 160, 32, prompt_tokens) == expected


def test_chunked_window_rule_rejects_delayed_commit_policies(monkeypatch):
    """T8: per_request / per_conversation cannot commit between chunks and must not advertise combined length."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels import plan, runtime

    monkeypatch.setattr(runtime, "read_in_place_layer_groups", lambda _native: [0])
    import tensorrt_llm.runtime.kv_cache_manager_v2 as kvcm2_rt

    monkeypatch.setattr(
        kvcm2_rt, "plan_layer_groups", lambda _cfg: [SimpleNamespace(full_history=True)]
    )
    for policy, expected in [
        (None, True),
        ("all_reusable", True),
        ("per_request", False),
        ("per_conversation", False),
    ]:
        mgr = SimpleNamespace(
            _cache_levels_choice=plan.LevelChoice(
                plan.MIXED_DTYPE,
                True,
                "fp8rope",
                "mixed_nvfp4_fp8",
                window=(64, 64),
                chunked_prefill=True,
            ),
            _encoded_gpu_level=1,
            _cache_levels_kv_cache_config=SimpleNamespace(
                enable_block_reuse=True,
                block_reuse_config=None if policy is None else SimpleNamespace(policy=policy),
            ),
            impl=SimpleNamespace(
                init_config=SimpleNamespace(),
                clamp_max_seq_len_for_mem=lambda _b, n: n,
            ),
            max_draft_len=0,
            num_extra_kv_tokens=0,
            tokens_per_block=32,
            max_num_tokens=64,
            _kv_alloc_extra_tokens=0,
        )
        assert runtime.chunked_window_rule(mgr) is expected


def test_reuse_fit_cut_uses_public_num_lockers_for_evictable_vs_locked_low_pages(monkeypatch):
    """M1 + T11: using only public 5-key get_page_info, unlocked (evictable) resident gpu.lo pages
    consume avail1 while locked (num_lockers>0) resident gpu.lo pages do not."""
    from types import SimpleNamespace

    import numpy as np

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels import reuse

    monkeypatch.setattr(reuse, "has_explicit_levels", lambda _native: True)
    monkeypatch.setattr(reuse, "read_in_place_layer_groups", lambda _native: [0])

    # T11: free=3, evictable=0, 2 locked resident gpu.lo pages (num_lockers=1), 2 incoming host.lo pages -> fits!
    stats_locked = {
        0: [SimpleNamespace(total=20, free=20, evictable=0)],
        1: [SimpleNamespace(total=10, free=3, evictable=0)],
    }
    native_locked = SimpleNamespace(
        get_storage_statistics=lambda lv: stats_locked[int(lv)],
        get_life_cycle_pool_group_indices=lambda _lv: [0],
    )
    kc_locked = SimpleNamespace(
        num_committed_tokens=128,
        get_page_info=lambda _g: {
            "level": np.array([1, 1, 2, 2], dtype=np.int8),
            "slot": np.array([0, 1, 0, 1], dtype=np.int32),
            "num_lockers": np.array([1, 1, 0, 0], dtype=np.uint16),
            "committed": np.array([True, True, True, True], dtype=bool),
            "restore_level": np.array([1, 1, 1, 1], dtype=np.int8),
        },
    )
    mgr_locked = SimpleNamespace(impl=native_locked, _encoded_gpu_level=1, tokens_per_block=32)
    assert reuse.reuse_fit_cut(mgr_locked, kc_locked, prompt_tokens=160) is None

    # M1: free=0, evictable=2, 2 unlocked/evictable resident gpu.lo pages (num_lockers=0), 2 incoming -> cut at 64!
    stats_evict = {
        0: [SimpleNamespace(total=20, free=20, evictable=0)],
        1: [SimpleNamespace(total=10, free=0, evictable=2)],
    }
    native_evict = SimpleNamespace(
        get_storage_statistics=lambda lv: stats_evict[int(lv)],
        get_life_cycle_pool_group_indices=lambda _lv: [0],
    )
    kc_evict = SimpleNamespace(
        num_committed_tokens=128,
        get_page_info=lambda _g: {
            "level": np.array([1, 1, 2, 2], dtype=np.int8),
            "slot": np.array([0, 1, 0, 1], dtype=np.int32),
            "num_lockers": np.array([0, 0, 0, 0], dtype=np.uint16),
            "committed": np.array([True, True, True, True], dtype=bool),
            "restore_level": np.array([1, 1, 1, 1], dtype=np.int8),
        },
    )
    mgr_evict = SimpleNamespace(impl=native_evict, _encoded_gpu_level=1, tokens_per_block=32)
    assert reuse.reuse_fit_cut(mgr_evict, kc_evict, prompt_tokens=257) == 64


def test_strict_mixed_route_does_not_enable_pressure_eviction_into_gpu_lo():
    """M2: under strict reuse (or first_n=0) with host_low_precision_fraction=1.0, gpu.hi keeps transfer=[gpu.lo]
    but must not evict protected suspended pages into gpu.lo under memory pressure."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.kv_cache.levels import plan
    from tensorrt_llm.runtime.kv_cache_manager_v2 import GpuCacheTierConfig, HostCacheTierConfig

    base_tiers = [GpuCacheTierConfig(quota=100 << 20), HostCacheTierConfig(quota=100 << 20)]
    shares = SimpleNamespace(
        gpu_low_precision_fraction=0.5,
        host_low_precision_fraction=1.0,
        disk_low_precision_fraction=None,
    )
    for reuse_mode, window, expect_evict in [
        ("default", (64, 64), [1]),
        ("strict", (64, 64), []),
        ("default", (0, 64), []),
    ]:
        choice = plan.LevelChoice(
            plan.MIXED_DTYPE, True, "fp8rope", "mixed_nvfp4_fp8", window=window
        )
        mgr = SimpleNamespace(
            _cache_levels_kv_cache_config=SimpleNamespace(
                cache_levels=shares, mixed_precision_reuse=reuse_mode
            ),
            tokens_per_block=32,
        )
        built_tiers = plan.build_cache_tiers(mgr, choice, base_tiers)
        assert built_tiers[0].transfer == [1]
        assert built_tiers[0].evict == expect_evict


def test_self_suspend_of_already_suspended_gen_request_does_not_count_as_eviction_progress():
    """T9: resuming and immediately self-suspending an already-suspended gen request must not mask deadlock."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler

    sched = object.__new__(KVCacheV2Scheduler)
    active_state = {"active": False}

    def _try_alloc(_req):
        # Resumes request (now active) then fails resize.
        active_state["active"] = True
        return False

    def _suspend(_req):
        active_state["active"] = False

    sched._cache_levels_request_limit = None
    sched._single_beam = True
    sched.has_cp_helix = False
    sched.enable_recompute_pause = False
    sched._lost_kv_error = None
    sched.kv_cache_manager = SimpleNamespace(
        is_request_active=lambda _rid: active_state["active"],
        flush_deferred_closes=lambda: False,
        has_cache_tier_below_gpu=False,
    )
    sched._try_allocate_generation = _try_alloc
    sched._try_evict_for_gen = lambda _r, _l, _i, end, _e, _inf: (end, False)
    sched._try_recompute_pause_for_gen = lambda _r, _l, _i, end, *_a: (end, False)
    sched._has_pending_connector_load = lambda _r: False
    sched._suspend_request = _suspend
    req = SimpleNamespace(
        py_request_id=7,
        py_draft_tokens=None,
        state=SimpleNamespace(name="GENERATION_IN_PROGRESS"),
    )
    budget = SimpleNamespace(can_fit_tokens=lambda _n: True)
    evicted = []
    sched._try_schedule_generation(req, budget, [req], 0, 1, None, evicted, [], set(), 0)
    assert evicted == []
    assert not active_state["active"]
