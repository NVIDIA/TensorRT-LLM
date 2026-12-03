# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cold-page method of the cache levels with its first N / last N window, without a cache manager.

Main's cold-page window (``kv_cache_compression_config: {algorithm: quantization_for_cold_page,
mixed_precision_first_n, mixed_precision_last_n}``) as an option of the cold-page method of the level
framework (``kv_cache_compression/cold_page``): which part of main's configuration is the method's, the levels
and the transition matrix it declares, its default shares, and the rule that writes the marks, against a fake
level API. No GPU is used. The method on real managers (``DSACacheManagerV2``, ``DeepseekV4CacheManager``):
``pyexecutor/kv_cache/test_cold_page_window_levels.py``.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import cold_page
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods.cold_page import (
    DISK_HI,
    DISK_LO,
    HOST_HI,
    HOST_LO,
    PAGE_PRESSURE,
    ColdPage,
    codec_options,
    create_cold_page_method,
    takes_window,
    window_of,
    window_only,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods.level_method import LevelMethodExposure, method_cells, with_method_cells
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import GPU_HI, KvLevelPolicy, LayerGroupInfo, LevelInfo
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix as lm
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_matrix as matrix_mod
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig, FirstLastNLevelConfig

pytestmark = pytest.mark.cpu_only

BLOCK = 64
GIB = 1 << 30
MODEL = lm.ModelDeclaration(
    manager_name="DSACacheManagerV2",
    low_formats=(lm.LowFormat("fp8rope", frozenset({"convert"})), lm.LowFormat("cold_page_blob")),
    life_cycles=(lm.LifeCycle("attention", (lm.Layer(True), lm.Layer(True))),),
)


def _config(first_n=128, last_n=128, **options):
    return ColdPageQuantizationCompressionConfig(
        mixed_precision_first_n=first_n, mixed_precision_last_n=last_n, **options
    )


def _effective(mode="cold_page", low_format="fp8rope"):
    settings = None if mode == "offload" else lm.LevelMixSettings(mode=mode)
    return lm.EffectiveLevelMix(mode, mode, settings, None if mode == "offload" else low_format)


# ---- main's configuration: which part of it is the method's ---------------------------------------------------


def test_the_window_is_mains_two_fields_and_the_levels_decide_who_runs_it():
    config = _config(256, 64)
    # Main's class, main's fields, unchanged: nothing above the manager is new.
    assert config.algorithm == "quantization_for_cold_page" and not getattr(type(config), "is_level_method", False)
    assert config.mixed_precision_high_window == (256, 64) and window_of(config) == (256, 64)
    assert window_of(_config(0, 0)) is None and window_of(_config(0, 7)) == (0, 7)
    assert window_of(None) is None and window_of(FirstLastNLevelConfig()) is None
    # THE CONDITION: the window is asked for AND the cold-page layout of the levels runs.
    assert takes_window(config, _effective("cold_page"))
    assert takes_window(config, _effective("cold_page", "cold_page_blob"))
    # No level configuration: main runs its own window (the high layers of its two-pool machinery).
    assert not takes_window(config, None)
    # Another layout of the levels, or the family runs with high-precision levels only: not this method.
    for mode in ("no_requant_cold_page", "first_last_n", "policy", "offload"):
        assert not takes_window(config, _effective(mode))
    assert not takes_window(_config(0, 0), _effective("cold_page"))
    assert not takes_window(None, _effective("cold_page"))


def test_the_codec_is_built_without_the_window_the_level_path_takes():
    config = _config(256, 64, skip_rope_quantization=True)
    stripped = codec_options(config, _effective("cold_page"))
    # The window belongs to the method: the codec provider is built from the same options without it, so
    # nothing below it builds main's high layers. The user's configuration object is not written.
    assert stripped is not config and stripped.mixed_precision_high_window is None
    assert stripped.skip_rope_quantization is True and stripped.algorithm == "quantization_for_cold_page"
    assert config.mixed_precision_high_window == (256, 64)
    # Everything else passes through as it is.
    assert codec_options(config, None) is config
    assert codec_options(config, _effective("no_requant_cold_page")) is config
    plain = ColdPageQuantizationCompressionConfig()
    assert codec_options(plain, _effective("cold_page")) is plain and codec_options(None, None) is None
    # A configuration that sets nothing but the window can run on a family with a codec of its own.
    assert window_only(_config(256, 64)) and window_only(_config(0, 1))
    assert not window_only(config) and not window_only(plain) and not window_only(None)
    assert not window_only(_config(8, 8, nvfp4_residual_dim=0))


def test_the_method_object_exists_only_with_the_window_on_the_cold_page_layout():
    provider = object()
    engine = SimpleNamespace(model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config="pretrained")))
    config = _config(100, 150)
    method = create_cold_page_method(
        config, _effective("cold_page"), provider, model_engine=engine, kv_cache_config=SimpleNamespace(avg_seq_len=4096)
    )
    assert type(method) is ColdPage and isinstance(method, KvLevelPolicy) and isinstance(method, LevelMethodExposure)
    assert isinstance(method, KVCacheCompressionManager)
    # Main's two capability flags, as for every level method: handed to the KV cache manager as its codec
    # provider AND registered as the executor's KV-cache compression manager.
    assert method.provides_cold_page_codec and method.uses_iteration_lifecycle and method.is_level_method
    assert method.config is config and method.pretrained_config == "pretrained" and method.model_engine is engine
    assert method.codec_provider is provider and method.typical_request_tokens == 4096
    assert (method.first_n, method.last_n, method.has_window) == (100, 150, True)
    # The object itself carries no window for main's manager code (which would build the high layers).
    assert method.mixed_precision_high_window is None
    assert method.kv is None and not method.executor_driven
    # No object without the window (pressure only), without the levels, or on another layout.
    assert create_cold_page_method(_config(0, 0), _effective("cold_page"), provider) is None
    assert create_cold_page_method(config, None, provider) is None
    assert create_cold_page_method(config, _effective("first_last_n"), provider) is None
    assert create_cold_page_method(None, _effective("cold_page"), provider) is None


# ---- what the method declares: levels and cells ----------------------------------------------------------------


def test_declarations():
    plain = ColdPage(ColdPageQuantizationCompressionConfig())
    # Cold page offloading: host.lo; what leaves the GPU is quantized, and decoded on the way back.
    assert not plain.has_window and plain.requires_levels == (HOST_LO,) and plain.requires_transfers == ()
    assert method_cells(plain) == {
        (GPU_HI, HOST_LO): "pressure",
        (HOST_LO, GPU_HI): "return",
        (DISK_LO, GPU_HI): "return",
    }
    window = ColdPage(_config(128, 128))
    # With the window: host.hi too, and the base default's cell gpu.hi -> host.hi stays beside the method's own
    # pressure cell, for the pages that carry host.hi as their pressure target.
    assert window.requires_levels == (HOST_HI, HOST_LO) and window.requires_transfers == ()
    assert method_cells(window) == {**method_cells(plain), (GPU_HI, HOST_HI): PAGE_PRESSURE}
    assert ColdPage.transition_overrides == method_cells(plain)  # the class attribute is not written
    # The kernels write and read gpu.hi only: no low GPU level.
    assert window.kernel_writes == (GPU_HI,) and window.kernel_reads == (GPU_HI,)
    # No low GPU level; the shares below the GPU are decided when a plan is built (they need the manager).
    assert window.default_lo_fraction == {"gpu": 0.0, "host": None, "disk": None}


def _plan(method, quota, **settings):
    settings = lm.LevelMixSettings("cold_page", **settings)
    return lm.build_level_plan(with_method_cells(settings, method), group_quota=quota, model=MODEL)


def test_the_matrix_of_the_method_with_the_window():
    method = ColdPage(_config(128, 128))
    plan = _plan(method, {"gpu": 60 * GIB, "host": 100 * GIB}, lo_fraction={"host": 0.9})
    assert plan.names == ("gpu.hi", "host.hi", "host.lo")
    assert [spec.quota // GIB for spec in plan.levels] == [60, 10, 90]
    assert plan.low_format == "cold_page_blob"  # no low GPU level: the format nothing on the GPU reads
    # Rows = from, columns = to. T = memory pressure for a page that carries that level as its own target.
    assert plan.matrix.rows() == [
        [".", "T pack", "P enc"],
        ["R unpack", ".", "-"],
        ["R dec", "-", "."],
    ]
    # The pressure successor of gpu.hi is the LOW chain; host.hi and host.lo end their chains without a disk.
    assert plan.matrix.successors() == (2, None, None)
    assert plan.matrix.kind("gpu.hi", "host.hi") is matrix_mod.TransitionKind.PAGE_PRESSURE
    assert not plan.matrix.kind("gpu.hi", "host.hi").by_pressure  # never the row's successor
    described = "\n".join(plan.matrix.describe())
    assert "under memory pressure its pages go to host.lo (encode to low precision)" in described
    assert "as its own pressure target goes there instead: host.hi (lossless pack)" in described

    with_disk = _plan(
        method, {"gpu": 60 * GIB, "host": 100 * GIB, "disk": 400 * GIB}, lo_fraction={"host": 0.9, "disk": 0.9}
    )
    assert with_disk.names == ("gpu.hi", "host.hi", "host.lo", "disk.hi", "disk.lo")
    assert with_disk.matrix.rows() == [
        [".", "T pack", "P enc", "-", "-"],
        ["R unpack", ".", "-", "P copy", "-"],
        ["R dec", "-", ".", "-", "P copy"],
        ["R unpack", "A copy", "-", ".", "-"],
        ["R dec", "-", "A copy", "-", "."],
    ]
    assert with_disk.matrix.successors() == (2, 3, 4, None, None)


def test_without_the_window_the_matrix_is_todays_cold_page():
    plain = ColdPage(ColdPageQuantizationCompressionConfig())
    quota = {"gpu": 60 * GIB, "host": 100 * GIB, "disk": 400 * GIB}
    declared = _plan(plain, quota)
    today = lm.build_level_plan(lm.LevelMixSettings("cold_page"), group_quota=quota, model=MODEL)
    assert declared.names == today.names == ("gpu.hi", "host.lo", "disk.lo")
    assert declared.matrix.rows() == today.matrix.rows() == [
        [".", "P enc", "-"],
        ["R dec", ".", "P copy"],
        ["R dec", "A copy", "."],
    ]


def test_a_high_level_below_the_gpu_needs_the_window():
    from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring

    quota = {"gpu": 60 * GIB, "host": 100 * GIB}
    # The share is accepted where the configuration is built (the window is not known there) ...
    resolved = lm.resolve_settings(lm.LevelMixSettings("cold_page", lo_fraction={"host": 0.9}))
    assert resolved.lo_fraction[lm.Hardware.HOST] == 0.9 and resolved.lo_fraction[lm.Hardware.DISK] == 1.0
    # ... and refused when a manager is built with it and no window is configured.
    without = lm.build_level_plan(
        lm.LevelMixSettings("cold_page", lo_fraction={"host": 0.9}), group_quota=quota, model=MODEL
    )
    with pytest.raises(ValueError, match="fills only with its first N / last N window"):
        wiring.check_cold_page_levels(without)
    wiring.check_cold_page_levels(_plan(ColdPage(_config(128, 128)), quota, lo_fraction={"host": 0.9}))
    wiring.check_cold_page_levels(lm.build_level_plan(lm.LevelMixSettings("cold_page"), group_quota=quota, model=MODEL))
    # No low-precision host level at all stays what it was: refused with the plan's own text.
    with pytest.raises(ValueError, match="stores host and disk pages in low precision"):
        lm.resolve_settings(lm.LevelMixSettings("cold_page", lo_fraction={"host": 0.0}))
    # The modes with a low GPU level keep their fixed shares below the GPU.
    with pytest.raises(ValueError, match="stores host and disk pages in low precision"):
        lm.resolve_settings(lm.LevelMixSettings("no_requant_cold_page", lo_fraction={"host": 0.9}))


def test_a_page_pressure_cell_needs_the_rows_own_pressure_cell():
    generate = matrix_mod.generate_transition_matrix
    levels = ("gpu.hi", "host.hi", "host.lo")
    # Beside the base default's pressure cell of the row it is fine (gpu.hi -> host.hi stays the successor).
    beside = generate(levels, rule="defined_cells", cells={("host.lo", "gpu.hi"): "return"})
    assert beside.rows()[0] == [".", "P pack", "-"]
    # A row whose only cell into a deeper level is a page-pressure cell has no successor for the other pages.
    with pytest.raises(ValueError, match="must also have its ordinary pressure entry"):
        generate(
            levels,
            rule="defined_cells",
            cells={("gpu.hi", "host.hi"): PAGE_PRESSURE, ("host.lo", "gpu.hi"): "return"},
        )
    with pytest.raises(ValueError, match="only falls to a colder level"):
        generate(
            (*levels, "disk.hi"),
            rule="defined_cells",
            cells={("host.lo", "gpu.hi"): "return", ("disk.hi", "host.hi"): PAGE_PRESSURE},
        )


# ---- the default shares ----------------------------------------------------------------------------------------


def test_default_shares_follow_the_window_and_a_typical_request():
    method = ColdPage(_config(256, 256))
    # Whole blocks: 4 of the head; the tail window of 256 (+ 1: the block being written) spans up to 6.
    assert method.kept_tokens(BLOCK) == (4 + 6) * BLOCK
    assert method.kept_tokens(BLOCK, rewind_tail_tokens=8) == (4 + 6) * BLOCK
    assert method.kept_tokens(128) == (2 + 4) * 128
    assert ColdPage(_config(0, 64)).kept_tokens(BLOCK) == 3 * BLOCK
    # A typical request of 6400 tokens keeps a tenth of its blocks; a low page takes half the bytes of a high
    # one: 0.1 / (0.1 + 0.9 / 2).
    assert method.high_share(BLOCK, 6400) == pytest.approx(0.1 / 0.55)
    # A longer typical request leaves the kept blocks a smaller share; the bounds hold at both ends.
    assert method.high_share(BLOCK, 64000) < method.high_share(BLOCK, 6400)
    assert method.high_share(BLOCK, 10**9) == cold_page.MIN_HIGH_SHARE
    assert method.high_share(BLOCK, 100) == cold_page.MAX_HIGH_SHARE

    manager = SimpleNamespace(tokens_per_block=BLOCK, max_seq_len=12800, max_draft_len=0, num_extra_kv_tokens=0)
    settings = lm.LevelMixSettings("cold_page", method="quantization_for_cold_page")
    planned = method.plan_settings(settings, manager)
    # Unset: the method's default (typical request = half the longest, as main sizes its two pools); the disk
    # follows the host, so a kept block keeps its precision when it leaves the host.
    host = 1 - method.high_share(BLOCK, 6400)
    assert planned.default_lo_fraction == {"gpu": 0.0, "host": pytest.approx(host), "disk": pytest.approx(host)}
    assert method.default_lo_fraction == planned.default_lo_fraction
    assert planned.mode == "cold_page" and planned.lo_fraction == {} and settings.default_lo_fraction == {}
    resolved = lm.resolve_settings(planned)
    assert resolved.lo_fraction[lm.Hardware.HOST] == pytest.approx(host)
    assert resolved.lo_fraction[lm.Hardware.DISK] == pytest.approx(host)
    assert resolved.lo_source[lm.Hardware.HOST] == "default of quantization_for_cold_page"
    # kv_cache_config.avg_seq_len is the typical request when it is set ...
    method.typical_request_tokens = 9600
    assert method.plan_settings(settings, manager).default_lo_fraction["host"] == pytest.approx(
        1 - method.high_share(BLOCK, 9600)
    )
    # ... and never more than the longest request that can be admitted (a request must fit gpu.hi by itself;
    # this stand-in manager knows only its max_seq_len): a split sized for requests that never run would
    # leave host.hi too small for the kept blocks of the ones that do.
    assert ColdPage.admitted_tokens(manager) == 12800
    method.typical_request_tokens = 64000
    assert method.plan_settings(settings, manager).default_lo_fraction["host"] == pytest.approx(
        1 - method.high_share(BLOCK, 12800)
    )
    # A manager that knows its GPU KV budget: gpu.hi is the whole budget (this method builds no low GPU
    # level), and the typical request that is derived is half of what it holds.
    budget = SimpleNamespace(
        tokens_per_block=BLOCK, max_seq_len=12800, max_draft_len=0, num_extra_kv_tokens=0,
        _level_mix_gpu_quota=1 << 20, _max_tokens_for_gpu_quota=lambda quota, utilisation: 3200.2,
    )
    assert ColdPage.admitted_tokens(budget) == 3200
    derived = ColdPage(_config(256, 256))
    assert derived.plan_settings(settings, budget).default_lo_fraction["host"] == pytest.approx(
        1 - derived.high_share(BLOCK, 1600)
    )
    derived.typical_request_tokens = 2400  # the user's typical request, below what is admitted: as given
    assert derived.plan_settings(settings, budget).default_lo_fraction["host"] == pytest.approx(
        1 - derived.high_share(BLOCK, 2400)
    )
    # kv_cache_config.level_mix pins the shares: the host's (the disk then follows it), or both.
    pinned = lm.resolve_settings(
        method.plan_settings(lm.LevelMixSettings("cold_page", lo_fraction={lm.Hardware.HOST: 0.75}), manager)
    )
    assert pinned.lo_fraction[lm.Hardware.HOST] == 0.75 and pinned.lo_fraction[lm.Hardware.DISK] == 0.75
    assert pinned.lo_source[lm.Hardware.HOST] == "given" and pinned.lo_source[lm.Hardware.DISK] != "given"
    both = lm.resolve_settings(
        method.plan_settings(lm.LevelMixSettings("cold_page", lo_fraction={"host": 0.75, "disk": 0.5}), manager)
    )
    assert (both.lo_fraction[lm.Hardware.HOST], both.lo_fraction[lm.Hardware.DISK]) == (0.75, 0.5)
    assert method.planned_lo_fraction == {"gpu": 0.0, "host": 0.75, "disk": 0.5}
    # The default without kv_cache_config.avg_seq_len is sized for max_seq_len / 2, and says so once per plan
    # (main's warning for its two pools); nothing is said when the typical request or the share is given.
    from unittest.mock import patch

    from tensorrt_llm.logger import logger

    unknown = ColdPage(_config(256, 256))
    with patch.object(logger, "warning") as warning:
        unknown.plan_settings(settings, manager)
        assert warning.call_count == 1 and "avg_seq_len is not set" in str(warning.call_args.args[0])
        unknown.plan_settings(lm.LevelMixSettings("cold_page", lo_fraction={"host": 0.75}), manager)
        method.plan_settings(settings, manager)  # its typical request is known (64000)
        assert warning.call_count == 1
    # Without the window, and for the settings of another layout, nothing is decided here.
    plain = ColdPage(ColdPageQuantizationCompressionConfig())
    assert plain.plan_settings(settings, manager) is settings
    other = lm.LevelMixSettings("no_requant_cold_page")
    assert method.plan_settings(other, manager) is other


# ---- the rule that writes the marks, against a fake level API ---------------------------------------------------


class FakeLevelApi:
    """The level API as the method sees it: requests whose blocks are pages (two requests that reuse a prefix
    name the same pages), and the pressure target written on a page."""

    level_names = ("gpu.hi", "host.hi", "host.lo")

    def __init__(self, rewind_tail_tokens=0, kinds=None, available=True, groups=None):
        self.tokens_per_block = BLOCK
        self.rewind_tail_tokens = rewind_tail_tokens
        self.kinds = {
            ("gpu.hi", "host.lo"): "pressure",
            ("gpu.hi", "host.hi"): PAGE_PRESSURE,
            ("host.hi", "gpu.hi"): "return",
            ("host.lo", "gpu.hi"): "return",
        }
        self.kinds.update(kinds or {})
        self.available = available
        self.groups = groups if groups is not None else [("full history", (True, True, True))]
        self.pages = {}  # request id -> page of every block
        self.history = {}  # request id -> tokens of history
        self.running = set()
        self.target = {}  # page -> the level name written on it
        self.calls = []  # (request id, blocks, level, layer groups)
        self._next_page = 0

    # ---- test set-up ----

    def add_request(self, request_id, blocks, history=0, share=None, shared_blocks=0):
        pages = list(self.pages[share][:shared_blocks]) if share is not None else []
        self.pages[request_id] = pages
        self.grow(request_id, blocks - len(pages))
        self.history[request_id] = history
        self.running.add(request_id)
        return SimpleNamespace(py_request_id=request_id, is_dummy_request=False)

    def grow(self, request_id, blocks=1):
        for _ in range(blocks):
            self.pages[request_id].append(self._next_page)
            self._next_page += 1

    def marked(self, request_id):
        return [block for block, page in enumerate(self.pages[request_id]) if self.target.get(page) is not None]

    # ---- the level API ----

    @staticmethod
    def _id(request):
        return request if isinstance(request, int) else request.py_request_id

    def levels(self, layer_group=None):
        return tuple(
            LevelInfo(
                name=name,
                index=index,
                hardware=name.split(".")[0],
                precision=name.split(".")[1],
                is_device=index == 0,
                read_in_place=False,
                quota_bytes=1000,
                free_bytes=0,
                evictable_bytes=0,
            )
            for index, name in enumerate(self.level_names)
        )

    def transition(self, src, dst):
        return self.kinds.get((src, dst), "forbidden"), None

    def transfer_allowed(self, src, dst):
        return False

    def block_counter_names(self):
        return ()

    def layer_groups(self):
        return tuple(
            LayerGroupInfo(index=index, kind=kind, layers=(index,), holds=holds, read_levels=("gpu.hi",))
            for index, (kind, holds) in enumerate(self.groups)
        )

    def pressure_target_available(self):
        return self.available

    def is_running(self, request):
        return self._id(request) in self.running

    def num_blocks(self, request):
        return len(self.pages[self._id(request)])

    def history_tokens(self, request):
        return self.history[self._id(request)]

    def num_committed_blocks(self, request):
        return self.history[self._id(request)] // BLOCK

    def num_committed_tokens(self, request):
        return self.history[self._id(request)]

    def set_pressure_target(self, request, blocks, level, *, layer_groups=None):
        request_id = self._id(request)
        self.calls.append((request_id, list(blocks), level, layer_groups))
        changed = 0
        pages = self.pages[request_id]
        for block in blocks:
            if block < len(pages) and self.target.get(pages[block]) != level:
                self.target[pages[block]] = level
                changed += 1
        return changed


def _bound(first_n=100, last_n=150, **api_options):
    api = FakeLevelApi(**api_options)
    method = ColdPage(_config(first_n, last_n))
    method.bind_level_api(api)
    return method, api


def _batch(*requests):
    return SimpleNamespace(all_requests=lambda: list(requests))


def test_bind_checks_the_levels_the_cells_and_the_native_manager():
    method, api = _bound()
    assert method.kv is api and method.first_blocks == 2 and method.keep_last == 150
    assert method._marked_groups == [0]
    # The tail speculative decoding may still take back is kept beside the last N.
    assert _bound(rewind_tail_tokens=9)[0].keep_last == 159
    # A level the window needs is not built (the shares gave it no bytes).
    two_levels = FakeLevelApi()
    two_levels.level_names = ("gpu.hi", "host.lo")
    with pytest.raises(ValueError, match="needs level"):
        ColdPage(_config()).bind_level_api(two_levels)
    # The matrix must have both pressure cells of gpu.hi.
    with pytest.raises(ValueError, match="needs both pressure cells of gpu.hi.*gpu.hi->host.hi is 'pressure'"):
        ColdPage(_config()).bind_level_api(
            FakeLevelApi(kinds={("gpu.hi", "host.hi"): "pressure", ("gpu.hi", "host.lo"): "forbidden"})
        )
    # A native manager whose pages cannot carry a pressure target: refused, nothing falls back.
    with pytest.raises(NotImplementedError, match="set_block_pressure_target"):
        ColdPage(_config()).bind_level_api(FakeLevelApi(available=False))
    # Only attention with full history that has slots in host.hi takes the mark (main: full-attention layers;
    # sliding-window layers are ordinary cold pages).
    mixed = FakeLevelApi(
        groups=[
            ("full history", (True, True, True)),
            ("sliding window", (True, False, True)),
            ("state", (True, False, True)),
            ("full history", (True, True, True)),
            ("sliding window", (True, True, True)),
        ]
    )
    several = ColdPage(_config())
    several.bind_level_api(mixed)
    assert several._marked_groups == [0, 3]
    # Without the window the object binds to a plain cold-page layout and writes nothing.
    plain = ColdPage(ColdPageQuantizationCompressionConfig())
    plain.bind_level_api(two_levels)
    request = two_levels.add_request(1, 8, history=500)
    plain.on_generation_step_begin(_batch(request))
    plain.on_step_end([request])
    assert two_levels.calls == [] and plain.stats()["cold_page_window_syncs"] == 0


def test_the_kept_head_and_tail_are_marked_and_the_tail_slides():
    # Blocks of 64 tokens; first 100 tokens = blocks 0, 1; last 150 tokens.
    method, api = _bound(first_n=100, last_n=150)
    request = api.add_request(1, blocks=16, history=1000)
    method.on_step_end([request])
    # (1000 - 150) // 64 = 13: blocks 13, 14, 15 hold the last 150 tokens (and what the step writes).
    assert api.marked(1) == [0, 1, 13, 14, 15]
    assert {api.target[page] for page in api.pages[1] if api.target.get(page)} == {"host.hi"}
    # The first look of a request clears whatever an earlier request left between its head and its tail
    # (nothing here), then the kept blocks are marked.
    assert api.calls == [(1, list(range(2, 13)), None, [0]), (1, [0, 1, 13, 14, 15], "host.hi", [0])]
    # Nothing changed: the kept blocks are asserted again (a page may have been replaced by a copy), and no
    # page changes.
    before = dict(method.stats())
    method.on_generation_step_begin(_batch(request))
    assert api.marked(1) == [0, 1, 13, 14, 15]
    assert method.stats()["cold_page_window_marks_set"] == before["cold_page_window_marks_set"] == 5
    # The step allocates a new block: it is the newest, marked before its forward runs.
    api.grow(1)
    method.on_generation_step_begin(_batch(request))
    assert api.marked(1) == [0, 1, 13, 14, 15, 16]
    # The history advances over two block boundaries: blocks 13 and 14 slide out of the tail and lose the mark.
    api.history[1] = 1000 + 2 * BLOCK
    api.grow(1)
    method.on_step_end([request])
    assert api.marked(1) == [0, 1, 15, 16, 17]
    assert (1, [13, 14], None, [0]) in api.calls
    assert method.stats() == {
        "cold_page_window": [100, 150],
        "cold_page_window_syncs": 4,
        "cold_page_window_marks_set": 7,
        "cold_page_window_marks_cleared": 2,
    }


def test_a_short_request_is_kept_whole_and_a_window_of_zero_keeps_the_newest_block():
    method, api = _bound(first_n=100, last_n=150)
    short = api.add_request(1, blocks=3, history=170)
    method.on_step_end([short])
    assert api.marked(1) == [0, 1, 2]  # (170 - 150) // 64 = 0: everything is head or tail
    # last_n = 0: the block that is being written (the tokens the next step may still change) and the head.
    only_head, api = _bound(first_n=64, last_n=0)
    request = api.add_request(1, blocks=10, history=600)
    only_head.on_step_end([request])
    assert api.marked(1) == [0, 9]
    # first_n = 0: no head.
    only_tail, api = _bound(first_n=0, last_n=64)
    request = api.add_request(1, blocks=10, history=600)
    only_tail.on_step_end([request])
    assert api.marked(1) == [8, 9]


def test_a_request_that_reuses_a_prompt_finds_the_head_marked_and_clears_the_old_tail():
    method, api = _bound(first_n=100, last_n=150)
    first = api.add_request(1, blocks=16, history=1000)
    method.on_step_end([first])
    # The first conversation ends. The marks stay on the pages: its kept head, and its last window.
    api.running.discard(1)
    method.forget_request(1)
    assert api.marked(1) == [0, 1, 13, 14, 15]
    # The next turn reuses the 15 full blocks of the prompt and goes on: 22 blocks, 1300 tokens of history.
    second = api.add_request(2, blocks=22, history=1300, share=1, shared_blocks=15)
    assert api.marked(2) == [0, 1, 13, 14]  # what it found before its first look
    method.on_request_resumed(2)
    # Its own window: (1300 - 150) // 64 = 17. The old tail (blocks 13, 14) is outside it and loses the mark;
    # the head it reuses was marked already.
    assert api.marked(2) == [0, 1, 17, 18, 19, 20, 21]
    assert api.calls[-2] == (2, list(range(2, 17)), None, [0])
    assert method.stats()["cold_page_window_marks_cleared"] == 2
    # A request that is not running is left alone, and so is a dummy request.
    api.running.discard(2)
    before = len(api.calls)
    method.on_request_resumed(2)
    method.on_step_end([])
    method.on_generation_step_begin(_batch(second, SimpleNamespace(py_request_id=3, is_dummy_request=True)))
    assert len(api.calls) == before


def test_a_request_that_ends_in_the_pass_that_prefilled_it_keeps_only_its_head_and_tail():
    method, api = _bound(first_n=100, last_n=150)
    # The only look before the request ends is the one before its prefill pass: it has no history yet, so every
    # block is its newest and is marked.
    request = api.add_request(1, blocks=16, history=0)
    method.on_generation_step_begin(_batch(request))
    assert api.marked(1) == list(range(16))
    # The pass computed 1000 tokens and the request ended in it (one generated token). The executor frees the
    # request after the manager's update of the pass and while its KV cache is still open, and the framework
    # delivers the request's last decision point then (``on_request_last_step``, before main's
    # ``on_request_finish``; its default body is this method's step end for the one request): the last look.
    # (The step end of that pass comes after the cache was closed and looks at nothing.)
    api.history[1] = 1000
    method.on_request_last_step(request)
    method.on_request_finish(request)
    assert api.marked(1) == [0, 1, 13, 14, 15]
    assert method.stats()["cold_page_window_marks_cleared"] == 11
    assert 1 not in method._tail
    # A request whose cache is closed already, and a dummy request, are left alone.
    api.running.discard(1)
    before = len(api.calls)
    method.on_request_last_step(request)
    method.on_request_finish(request)
    method.on_request_last_step(SimpleNamespace(py_request_id=3, is_dummy_request=True))
    method.on_request_finish(SimpleNamespace(py_request_id=3, is_dummy_request=True))
    assert len(api.calls) == before


def test_a_rewind_and_the_tail_of_speculative_decoding():
    # Speculative decoding: 12 tokens at the end may still be taken back; they stay kept beside the last 150.
    method, api = _bound(first_n=0, last_n=150, rewind_tail_tokens=12)
    request = api.add_request(1, blocks=17, history=1050)
    method.on_step_end([request])
    assert api.marked(1) == [13, 14, 15, 16]  # (1050 - 162) // 64 = 13; without the tail it would be 14
    # A rewind gives the last block back and the next step allocates a new page for it: asserted again.
    stale_page = api.pages[1].pop()
    method.on_step_end([request])
    api.grow(1)
    method.on_generation_step_begin(_batch(request))
    assert api.marked(1) == [13, 14, 15, 16] and api.pages[1][-1] != stale_page
    assert api.target[api.pages[1][-1]] == "host.hi"


def test_the_kept_blocks_are_those_of_mains_window_rule():
    """Main's rule is the native sliding-window rule of its high layers (``AttnLifeCycle.get_stale_range``, a
    window of ``last_n + 1`` tokens and ``first_n`` sink tokens): the method keeps exactly the blocks main
    does not release."""
    kv = pytest.importorskip("tensorrt_llm.runtime.kv_cache_manager_v2")
    import random

    rng = random.Random(20261202)
    for _ in range(400):
        per_block = rng.choice([16, 32, 64, 128])
        first_n, last_n = rng.choice([0, 1, 100, 256, 1000]), rng.choice([0, 1, 65, 256, 1000])
        history = rng.randrange(0, 6000)
        method = ColdPage(_config(first_n, last_n)) if first_n or last_n else None
        if method is None:
            continue
        api = FakeLevelApi()
        api.tokens_per_block = per_block
        method.bind_level_api(api)
        # The blocks that exist: the history and the token the step writes.
        num_blocks = history // per_block + 1
        head, tail = method.kept_blocks(history, num_blocks)
        stale = kv.AttnLifeCycle.make(last_n + 1, first_n, per_block).get_stale_range(history, per_block)
        released = set(range(int(stale.beg), int(stale.end)))
        assert set(head) | set(tail) == set(range(num_blocks)) - released, (per_block, first_n, last_n, history)
