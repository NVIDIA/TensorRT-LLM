# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix through the configuration: ``kv_cache_config.level_mix`` -> switch -> level plan -> native tiers
with precisions and routes -> the policy object, on real managers.

No GPU: the configuration fields and their validation, how the configuration reaches the process-wide switch
(and how the variable overrides it), the switch of each mode, the tiers / precisions / routes of each plan shape.

GPU (a real ``DSACacheManagerV2``, driven the way the executor does; helpers of ``test_level_mix_capacity.py``):
each mode builds its levels; ``first_last_n`` moves through the ``FirstLastNPolicy``; four levels (a
high-precision host level: the kept blocks leave the GPU and come back in FP8, byte for byte, the moved blocks
come back to the low GPU level without a second encode); six levels with a disk; the least-recently-selected
policy with the real level API; the start-up refusals; nothing configured = main's tiers.
"""

import os
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from test_level_mix_capacity import (
    BLOCK,
    _dsa_manager,
    _finish_context_step,
    _generation_batch,
    _in_use,
    _Pages,
    _prefill_chunk,
    _request,
    _start_generation,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.kv_cache_compression.level_policy import (
    FirstLastNPolicy,
    LeastRecentlySelectedPolicy,
    TransferResult,
)
from tensorrt_llm._torch.kv_cache_compression.level_policy.dsa_selection import DsaSelectionSource
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import HotPressure, build_level_plan
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.llmapi.llm_args import (
    FirstLastNLevelPolicyConfig,
    KvCacheConfig,
    KvLevelMixConfig,
    LeastRecentlySelectedLevelPolicyConfig,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    CacheLevel,
    CachePrecision,
    DiskCacheTierConfig,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    HotPressurePreference,
    LevelRouteConfig,
)

# A low GPU level is read by the SM100-family attention paths only (refused at start-up below it).
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
FIRST_N = LAST_N = 64


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _kv(level_mix=None, max_tokens=16384, host_bytes=64 << 20, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(max_tokens=max_tokens, host_cache_size=host_bytes, level_mix=level_mix, **fields)


def _first_last_n(gpu=0.5, host=1.0, **fields):
    return {
        "mode": "first_last_n",
        "gpu_lo_fraction": gpu,
        "host_lo_fraction": host,
        "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
        **fields,
    }


# ---- the configuration fields (no GPU) ---------------------------------------------------------------------------


def test_level_mix_is_off_by_default():
    assert KvCacheConfig().level_mix is None
    assert wiring.read_level_mix_switch(KvCacheConfig()) is None
    assert ENV not in os.environ


def test_configuration_fields_and_modes():
    config = _kv({"mode": "first_last_n"}).level_mix
    assert isinstance(config, KvLevelMixConfig)
    assert (config.gpu_lo_fraction, config.host_lo_fraction, config.disk_lo_fraction) == (None, None, None)
    assert config.policy is None and config.low_format == "auto" and config.rules.pressure_order == {}
    # The policy is a tagged union on its name.
    config = _kv(_first_last_n()).level_mix
    assert isinstance(config.policy, FirstLastNLevelPolicyConfig) and config.policy.first_n == FIRST_N
    config = _kv({"mode": "policy", "policy": {"name": "least_recently_selected", "period": 4}}).level_mix
    assert isinstance(config.policy, LeastRecentlySelectedLevelPolicyConfig) and config.policy.period == 4
    assert _kv({"mode": "policy", "policy": {"name": "registered", "key": "mine"}}).level_mix.policy.key == "mine"
    for mode in ("offload", "cold_page", "no_requant_cold_page"):
        assert _kv({"mode": mode}).level_mix.mode == mode
    # What does not agree with the mode is refused when the configuration is built, with the plan's own text.
    for level_mix, text in (
        ({"mode": "offload", "gpu_lo_fraction": 0.5}, "builds no gpu.lo level"),
        ({"mode": "cold_page", "host_lo_fraction": 0.0}, "stores host and disk pages in low precision"),
        ({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.0}, "needs a gpu.lo level"),
        ({"mode": "policy"}, "requires level_mix.policy"),
        ({"mode": "cold_page", "policy": {"name": "first_last_n"}}, "runs without a policy"),
        ({"mode": "first_last_n", "policy": {"name": "least_recently_selected"}}, "takes only the first_last_n"),
        ({"mode": "first_last_n", "gpu_lo_fraction": 1.0}, "less than 1"),
        ({"mode": "first_last_n", "rules": {"pressure_order": {"gpu.hi": []}}}, "is empty"),
        ({"mode": "first_last_n", "rules": {"pressure_order": {"gpu.x": ["drop"]}}}, "unknown level"),
        ({"mode": "nothing"}, "mode"),
        ({"mode": "first_last_n", "unknown_field": 1}, "unknown_field"),
    ):
        with pytest.raises(ValidationError, match=text):
            _kv(level_mix)
    # What the rest of the KV cache configuration rules out.
    with pytest.raises(ValidationError, match="requires use_kv_cache_manager_v2"):
        _kv({"mode": "first_last_n"}, use_kv_cache_manager_v2=False)
    with pytest.raises(ValidationError, match="mixed-precision KV dtype"):
        _kv({"mode": "first_last_n"}, dtype="mixed_nvfp4_fp8")
    with pytest.raises(ValidationError, match="host_lo_fraction is set but host_cache_size is 0"):
        _kv(_first_last_n(), host_bytes=0)
    with pytest.raises(ValidationError, match="disk_lo_fraction is set but disk_cache_size"):
        _kv({"mode": "first_last_n", "disk_lo_fraction": 0.5})
    for mode in ("cold_page", "no_requant_cold_page"):
        with pytest.raises(ValidationError, match="needs a host or disk cache level"):
            _kv({"mode": mode}, host_bytes=0)
    # mode offload is main's behaviour and is allowed with everything.
    assert _kv({"mode": "offload"}, host_bytes=0).level_mix.mode == "offload"


def test_arguments_refuse_before_the_model_is_loaded():
    """What the LLM arguments alone rule out is refused when they are validated, not after the model load."""
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig, TorchLlmArgs

    def args(level_mix, **fields):
        return TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=_kv(level_mix), **fields)

    assert args(_first_last_n()).kv_cache_config.level_mix.mode == "first_last_n"
    # Main's cold-page compression config is the codec of a plain KV cache's low-precision levels; whether
    # the model family takes it, and which attention backends read a low GPU level, is known only once the
    # model's cache manager is (test_level_mix_families.py).
    cold_window = ColdPageQuantizationCompressionConfig()
    for mode in ("cold_page", "no_requant_cold_page", "first_last_n"):
        assert args({"mode": mode}, kv_cache_compression_config=cold_window).kv_cache_compression_config
    for mode in ("no_requant_cold_page", "first_last_n"):
        assert args({"mode": mode}, attn_backend="VANILLA").attn_backend == "VANILLA"
        with pytest.raises(ValueError, match="requires single-beam execution"):
            args({"mode": mode}, max_beam_width=2)
    # No low GPU level: attention reads one GPU level as on main. mode offload is main's behaviour.
    assert args({"mode": "cold_page"}, attn_backend="VANILLA").attn_backend == "VANILLA"
    assert args({"mode": "offload"}, kv_cache_compression_config=cold_window).kv_cache_config.level_mix.mode == "offload"


def test_configuration_reaches_the_switch(monkeypatch):
    """The configuration is exported into the process-wide switch; the user's variable overrides it."""
    apply = level_mix_switch.apply_level_mix_config
    for level_mix, setting in (
        (None, None),
        ({"mode": "offload"}, None),
        ({"mode": "cold_page"}, "cold_page_host"),
        ({"mode": "no_requant_cold_page"}, "cold_page"),
        ({"mode": "first_last_n"}, "first_last_n:256:256"),
        (_first_last_n(), f"first_last_n:{FIRST_N}:{LAST_N}"),
        (
            {"mode": "policy", "policy": {"name": "least_recently_selected", "protect_first_n": 32}},
            "first_last_n:32:256",
        ),
    ):
        apply(_kv(level_mix), reset=True)
        assert os.environ.get(ENV) == setting
        assert level_mix_switch.level_mix_enabled() == (setting is not None)
        assert level_mix_switch.switch_is_from_config() == (setting is not None)
    # A manager's own call never takes the switch away from the others of its executor ...
    apply(_kv(_first_last_n()), reset=True)
    apply(_kv(None))
    assert os.environ[ENV] == f"first_last_n:{FIRST_N}:{LAST_N}"
    # ... but a manager whose configuration has no level_mix gets no levels.
    assert wiring.read_level_mix_switch(_kv(None)) is None
    # The next executor's configuration replaces it.
    apply(_kv(None), reset=True)
    assert ENV not in os.environ and not level_mix_switch.switch_is_from_config()

    # The user's variable overrides the configuration: its own setting, or off.
    monkeypatch.setenv(ENV, "cold_page")
    switch = wiring.read_level_mix_switch(_kv(_first_last_n()))
    assert (switch.mode, switch.source) == ("cold_page", "environment")
    assert os.environ[ENV] == "cold_page" and not level_mix_switch.switch_is_from_config()
    for off in ("off", "0", ""):
        monkeypatch.setenv(ENV, off)
        assert wiring.read_level_mix_switch(_kv(_first_last_n())) is None
        assert not level_mix_switch.level_mix_enabled() and os.environ[ENV] == off


def test_executor_builds_the_codec_provider_from_the_configuration():
    """The executor's builder: ``KvCacheCreator._declare_level_mix_once`` (run by the creator itself after the
    constructor, which reads nothing of the feature from ``llm_args``) exports the configuration, and the
    creator's one hook then builds the record codec provider; without ``level_mix`` nothing changes."""
    import inspect

    from tensorrt_llm._torch.pyexecutor import _util as util_mod

    # (With a level method named in kv_cache_compression_config the layout is derived from its class: the
    # method object of main's factory is handed to the export.)
    start_up = " ".join(inspect.getsource(util_mod.KvCacheCreator._declare_level_mix_once).split())
    assert "apply_level_mix_config(self._kv_cache_config, reset=True, method=self._level_method_declarations)" in start_up
    # The constructor only takes back what an earlier executor exported; it reads no field of llm_args for the
    # feature (main's constructor does not read kv_cache_compression_config).
    constructor = inspect.getsource(util_mod.KvCacheCreator.__init__)
    assert "apply_level_mix_config(None, reset=True)" in constructor and "_declared_level_method" not in constructor
    from tensorrt_llm._torch.pyexecutor import py_executor_creator

    # Main's builder calls nothing of the feature on the creator: main's tests hand it stand-in creators.
    assert "declare_level_mix" not in inspect.getsource(py_executor_creator)

    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts
    from tensorrt_llm.bindings import DataType

    assert "self._export_effective_level_mix()" in start_up

    def creator(kv_cache_config=None):
        """A creator after __init__ for a GLM-5.2-like model: the manager class is known, and the mode that
        class runs was decided from the configuration and exported."""
        bare = object.__new__(util_mod.KvCacheCreator)
        bare._llm_args = SimpleNamespace(kv_cache_compression_config=None, attn_backend="TRTLLM")
        bare._model_engine = None
        bare._cold_page_codec_provider = None
        bare._cold_page_codec_provider_built = False
        bare._kv_cache_manager_cls = DSACacheManagerV2
        bare._level_mix_effective = None
        if level_mix_switch.level_mix_enabled():
            facts = LevelMixFacts(kv_cache_config=kv_cache_config, kv_dtype=DataType.FP8, attn_backend="TRTLLM")
            bare._level_mix_effective = wiring.export_effective_level_mix(
                kv_cache_config, DSACacheManagerV2, facts
            )
        return bare

    for level_mix in (None, {"mode": "offload"}):
        level_mix_switch.apply_level_mix_config(_kv(level_mix), reset=True)  # what __init__ does
        off = creator()
        assert off._create_kv_cache_compression_manager(None) is None
        assert off._cold_page_codec_provider_built is False  # the level-mix branch was not entered
    for level_mix in ({"mode": "cold_page"}, {"mode": "no_requant_cold_page"}, _first_last_n()):
        level_mix_switch.apply_level_mix_config(_kv(level_mix), reset=True)
        on = creator(_kv(level_mix))
        assert on._level_mix_effective.mode == level_mix["mode"] and on._level_mix_effective.low_format == "fp8rope"
        provider = on._create_kv_cache_compression_manager(None)
        assert isinstance(provider, codec.LevelMixRecordCodecProvider)
        assert provider.provides_cold_page_codec and not provider.uses_iteration_lifecycle
        assert getattr(provider, wiring.ATTN_BACKEND_ATTRIBUTE) == "TRTLLM"
        assert on._create_kv_cache_compression_manager(None) is provider  # built once
    # The next executor without level_mix: off again.
    level_mix_switch.apply_level_mix_config(_kv(None), reset=True)
    assert creator()._create_kv_cache_compression_manager(None) is None


def test_the_creator_runs_its_start_up_on_first_use_and_once(monkeypatch):
    """The level-mix start-up (``KvCacheCreator._declare_level_mix_once``) is run by the creator itself, before
    the first thing of the KV cache is estimated (``try_prepare_estimation``, when it estimates) or built
    (``build_managers``), and once. Main's ``create_py_executor`` calls nothing for it, and an object whose
    constructor did not run has no start-up to run."""
    import inspect

    from tensorrt_llm._torch.pyexecutor import _util as util_mod

    creator_cls = util_mod.KvCacheCreator
    assert creator_cls._level_mix_start_up_due is False  # only the constructor leaves a start-up to run
    assert "self._level_mix_start_up_due = True" in inspect.getsource(creator_cls.__init__)

    class StartUp(Exception):
        """Raised by the first statement of the start-up."""

    asked = []

    def declared(*arguments):
        asked.append(arguments)
        raise StartUp

    monkeypatch.setattr(creator_cls, "_declared_level_method", staticmethod(declared))

    def constructed(**attributes):
        """A creator as the constructor leaves it, with only what is read before the start-up."""
        made = object.__new__(creator_cls)
        made._llm_args = made._model_engine = made._kv_cache_config = made._old_config_route = None
        made._level_mix_start_up_due = True
        for name, value in attributes.items():
            setattr(made, name, value)
        return made

    # build_managers: its first statement, and only the first time.
    made = constructed()
    with pytest.raises(StartUp):
        made.build_managers({})
    assert len(asked) == 1 and made._level_mix_start_up_due is False
    with pytest.raises(AttributeError, match="_skip_est"):  # the method's own first line now
        made.build_managers({})
    assert len(asked) == 1

    # try_prepare_estimation, when it estimates: before the estimation cache is sized.
    estimating = dict(
        _skip_est=False,
        _mapping=SimpleNamespace(cp_config={}),
        _model_engine=SimpleNamespace(
            model=SimpleNamespace(model_config=SimpleNamespace(attn_backend="TRTLLM", is_encoder_decoder=False))
        ),
        _kv_cache_config=SimpleNamespace(pool_ratio=0.25),
    )
    made = constructed(**estimating)
    with pytest.raises(StartUp):
        made.try_prepare_estimation()
    assert len(asked) == 2 and made._kv_cache_config.pool_ratio == 0.25
    # When it does not estimate, the first thing of the KV cache is built by build_managers.
    made = constructed(**dict(estimating, _skip_est=True))
    assert made.try_prepare_estimation() is False
    assert len(asked) == 2 and made._level_mix_start_up_due is True
    with pytest.raises(StartUp):
        made.build_managers({})
    assert len(asked) == 3

    # What main's tests hand these methods: an object whose constructor did not run.
    bare = object.__new__(creator_cls)
    bare._declare_level_mix_once()
    assert len(asked) == 3 and "_level_mix_start_up_due" not in vars(bare)


def test_switch_of_each_mode():
    read = wiring.read_level_mix_switch
    assert read(_kv({"mode": "offload"})) is None

    switch = read(_kv({"mode": "cold_page"}))
    assert (switch.mode, switch.source) == (wiring.MODE_COLD_PAGE_HOST, "configuration")
    assert not switch.has_low_gpu_level and not switch.moves_by_policy and switch.needs_host_level
    assert switch.policy_config() is None

    level_mix_switch.apply_level_mix_config(None, reset=True)
    switch = read(_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4}))
    assert (switch.mode, switch.low_fraction) == (wiring.MODE_COLD_PAGE, 0.4)
    assert switch.has_low_gpu_level and not switch.moves_by_policy and switch.needs_host_level

    level_mix_switch.apply_level_mix_config(None, reset=True)
    switch = read(_kv({"mode": "first_last_n"}))  # the mode's defaults
    assert (switch.mode, switch.first_n, switch.last_n, switch.low_fraction) == ("first_last_n", 256, 256, 0.7)
    assert switch.has_low_gpu_level and switch.moves_by_policy and switch.keeps_window
    assert isinstance(switch.policy_config(), FirstLastNLevelPolicyConfig)

    level_mix_switch.apply_level_mix_config(None, reset=True)
    switch = read(_kv(_first_last_n(gpu=0.25)))
    assert (switch.first_n, switch.last_n, switch.low_fraction) == (FIRST_N, LAST_N, 0.25)
    assert switch == wiring.LevelMixSwitch(FIRST_N, LAST_N, 0.25)  # the fields the variable would give

    level_mix_switch.apply_level_mix_config(None, reset=True)
    switch = read(_kv({"mode": "policy", "policy": {"name": "least_recently_selected"}}))
    assert switch.mode == wiring.MODE_POLICY and switch.moves_by_policy and not switch.keeps_window
    assert switch.policy_config().name == "least_recently_selected"

    # mode policy with the first-N / last-N policy is the first_last_n layout.
    level_mix_switch.apply_level_mix_config(None, reset=True)
    switch = read(_kv({"mode": "policy", "policy": {"name": "first_last_n", "first_n": 96, "last_n": 32}}))
    assert (switch.mode, switch.first_n, switch.last_n) == (wiring.MODE_FIRST_LAST_N, 96, 32)


def test_the_variable_stands_for_a_configuration(monkeypatch):
    """What each spelling of the variable builds: the levels the prototype built for it."""
    quota = {"gpu": 1000, "host": 1000, "disk": 1000}
    model = wiring.ModelDeclaration("M", (wiring.LowFormat("records", frozenset({"convert"})),))
    for setting, names in (
        ("first_last_n:64:64", ("gpu.hi", "gpu.lo", "host.lo", "disk.lo")),
        ("cold_page", ("gpu.hi", "gpu.lo", "host.lo", "disk.lo")),
        ("cold_page_host", ("gpu.hi", "host.lo", "disk.lo")),
    ):
        monkeypatch.setenv(ENV, setting)
        monkeypatch.setenv(wiring.LOW_FRACTION_ENV, "0.25")
        switch = wiring.read_level_mix_switch()
        assert switch.source == "environment"
        plan = build_level_plan(switch.plan_settings(), group_quota=quota, model=model)
        assert plan.names == names
        if switch.has_low_gpu_level:
            assert (plan.spec("gpu.hi").quota, plan.spec("gpu.lo").quota) == (750, 250)


def _tiers(host=True, disk=False):
    tiers = [GpuCacheTierConfig(quota=1 << 30)]
    if host:
        tiers.append(HostCacheTierConfig(quota=2 << 30))
    if disk:
        tiers.append(
            DiskCacheTierConfig(quota=4 << 30, path="/tmp/kv", num_io_threads=3, keep_copy_after_restore=True)
        )
    return tiers


def _plan(level_mix, tiers):
    disk = {"disk_cache_size": int(tiers[2].quota), "disk_cache_path": "/tmp"} if len(tiers) == 3 else {}
    switch = wiring.read_level_mix_switch(_kv(level_mix, **disk))
    level_mix_switch.apply_level_mix_config(None, reset=True)
    model = wiring.ModelDeclaration("M", (wiring.LowFormat("records", frozenset({"convert"})),))
    quota = {name: int(tier.quota) for name, tier in zip(("gpu", "host", "disk"), tiers)}
    return build_level_plan(switch.plan_settings(), group_quota=quota, model=model)


def test_tiers_precisions_and_routes_of_each_plan():
    """The native manager gets main's tier list split into the plan's levels, a precision per level, and the
    plan's transition matrix as routes: the owner's model (``defined_cells_only``), the pressure successor of
    every level, and the cells that are not base default (those of the method and of the user's rules)."""
    none = LevelRouteConfig.NONE

    def handed(routes):
        assert routes.defined_cells_only
        return list(routes.successor), [(src, dst, kind.name) for src, dst, kind in routes.transitions]

    # cold_page: [gpu.hi, host.lo]. The method's cells: gpu.hi -> host.lo pressure (quantize); host.lo -> gpu.hi
    # return (decode).
    tiers, precisions, routes = wiring.level_plan_tiers(_tiers(), _plan({"mode": "cold_page"}, _tiers()))
    assert [type(tier).__name__ for tier in tiers] == ["GpuCacheTierConfig", "HostCacheTierConfig"]
    assert precisions == [HIGH, LOW] and not tiers[0].read_in_place
    assert handed(routes) == ([1, none], [(0, 1, "PRESSURE"), (1, 0, "RETURN")])
    # no_requant_cold_page: [gpu.hi, gpu.lo, host.lo]. gpu.hi -> gpu.lo pressure; the low levels -> gpu.hi return.
    plan = _plan({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.25}, _tiers())
    tiers, precisions, routes = wiring.level_plan_tiers(_tiers(), plan)
    assert precisions == [HIGH, LOW, LOW]
    assert handed(routes) == ([1, 2, none], [(0, 1, "PRESSURE"), (1, 0, "RETURN"), (2, 0, "RETURN")])
    assert [int(tier.quota) for tier in tiers] == [3 << 28, 1 << 28, 2 << 30]
    assert [bool(getattr(tier, "read_in_place", False)) for tier in tiers] == [False, True, False]
    assert plan.hot_pressure is HotPressure.DEMOTE_FIRST and plan.pressure_order == ((1, 2), (2,), ())

    # first_last_n, four levels: the generated rule keeps precision (0 -> host.hi, gpu.lo -> host.lo).
    plan = _plan(_first_last_n(gpu=0.5, host=0.25), _tiers())
    tiers, precisions, routes = wiring.level_plan_tiers(_tiers(), plan)
    assert plan.names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
    assert precisions == [HIGH, LOW, HIGH, LOW]
    # The ONE cell the method defines; the pressure chains are the base default's (each precision its own).
    assert handed(routes) == ([2, 3, none, none], [(0, 1, "ALGORITHM")])
    assert [int(tier.quota) for tier in tiers] == [1 << 29, 1 << 29, 3 << 29, 1 << 29]
    assert plan.pressure_order == ((2,), (3,), (), ()) and plan.resume == (0, 1, 0, 1)

    # Six levels with a disk; each disk level keeps the disk tier's settings.
    plan = _plan(_first_last_n(gpu=0.5, host=0.5, disk_lo_fraction=0.5), _tiers(disk=True))
    tiers, precisions, routes = wiring.level_plan_tiers(_tiers(disk=True), plan)
    assert plan.names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo")
    assert precisions == [HIGH, LOW, HIGH, LOW, HIGH, LOW]
    assert handed(routes) == ([2, 3, 4, 5, none, none], [(0, 1, "ALGORITHM")])
    assert plan.pressure_order == ((2, 4), (3, 5), (4,), (5,), (), ())
    for tier in tiers[4:]:
        assert (tier.path, tier.num_io_threads, tier.keep_copy_after_restore) == ("/tmp/kv", 3, True)
        assert int(tier.quota) == 2 << 30

    # "Demote first" with both precisions below level 0 needs the native route setting.
    plan = _plan(_first_last_n(gpu=0.5, host=0.5, rules={"hot_pressure": "demote_first"}), _tiers())
    tiers, precisions, routes = wiring.level_plan_tiers(_tiers(), plan)
    assert routes.hot_pressure == HotPressurePreference.DEMOTE_FIRST
    # The user's preference lets memory pressure quantize into gpu.lo (the cell is the method's own, so: both),
    # and a low page a request must still write returns to gpu.hi decoded.
    assert handed(routes) == (
        [1, 3, none, none],
        [(0, 1, "BOTH"), (0, 2, "FORBIDDEN"), (1, 0, "RETURN"), (3, 0, "RETURN")],
    )
    assert plan.pressure_order[0] == (1, 3)
    # A user route: host.hi drops its pages, gpu.lo's go straight to the disk.
    rules = {"pressure_order": {"host.hi": ["drop"], "gpu.lo": ["disk.lo"]}}
    plan = _plan(_first_last_n(gpu=0.5, host=0.5, disk_lo_fraction=0.5, rules=rules), _tiers(disk=True))
    tiers, precisions, routes = wiring.level_plan_tiers(_tiers(disk=True), plan)
    successor, cells = handed(routes)
    assert successor == [2, 5, none, 5, none, none]
    assert cells == [(0, 1, "ALGORITHM"), (1, 3, "FORBIDDEN"), (1, 5, "PRESSURE"), (2, 4, "FORBIDDEN")]
    assert routes.hot_pressure == HotPressurePreference.KEEP_PRECISION

    # A host share of 0 or 1 builds one host level; without a host there is none.
    assert _plan(_first_last_n(host=0.0), _tiers()).names == ("gpu.hi", "gpu.lo", "host.hi")
    assert _plan({"mode": "first_last_n", "gpu_lo_fraction": 0.5}, _tiers(host=False)).names == ("gpu.hi", "gpu.lo")


# ---- real managers (GPU) -------------------------------------------------------------------------------------------


def _precisions(manager):
    native = manager.impl
    return [native.cache_precision(CacheLevel(level)) for level in range(len(native.cache_tier_list))]


def _successors(manager):
    native = manager.impl
    result = []
    for level in range(len(native.cache_tier_list)):
        successor = native.eviction_successor(CacheLevel(level))
        result.append(None if successor is None else int(successor))
    return result


@needs_gpu
def test_a_user_route_that_quantizes_under_pressure_without_a_way_back_is_refused():
    """A user route next to a transfer method: level 0 sends its pages straight to host.lo under memory pressure
    (quantized), gpu.lo drops what it cannot keep. The method (first N / last N) defines no decode return, so a
    page a request still writes that fell into host.lo could never come back: the native manager refuses the
    layout when it is built (its rule V8, since the native flip's build of 14:42Z; before that build this
    parameter set of ``test_each_mode_builds_its_levels`` built the levels with the successors [2, None, None]).
    The Python plan does not check this and does not add the return cell: to decide with ``rules.pressure_order``
    (notes/feat-restore-no-requant.md, section 7)."""
    level_mix = _first_last_n(rules={"pressure_order": {"gpu.hi": ["host.lo"], "gpu.lo": ["drop"]}})
    with pytest.raises(ValueError, match="cache level 2 has no return entry to level 0"):
        manager = _dsa_manager(
            kv_cache_config=_kv(level_mix), cold_page_codec_provider=codec.LevelMixRecordCodecProvider()
        )
        manager.shutdown()


@needs_gpu
def test_nothing_configured_builds_mains_tiers():
    """Without ``level_mix`` (and for mode ``offload``) the manager is main's: one GPU level, no precision list,
    no plan, no mover, the variable untouched."""
    for level_mix in (None, {"mode": "offload"}):
        manager = _dsa_manager(kv_cache_config=_kv(level_mix))
        try:
            assert ENV not in os.environ
            assert manager._level_mix is None and manager._level_plan is None and manager._level_mix_mover is None
            assert manager._level_mix_capacity is None and manager._first_level_below_gpu == 1
            config = manager.kv_cache_manager_py_config
            assert [type(tier).__name__ for tier in config.cache_tiers] == ["GpuCacheTierConfig", "HostCacheTierConfig"]
            assert list(config.cache_tier_precisions) == [] and config.level_routes is None
            assert not manager.impl.has_level_table and manager.impl.read_in_place_level is None
        finally:
            manager.shutdown()


@needs_gpu
@pytest.mark.parametrize(
    "level_mix, setting, names, precisions, successors, in_place",
    [
        ({"mode": "cold_page"}, "cold_page_host", ("gpu.hi", "host.lo"), [HIGH, LOW], [1, None], None),
        (
            {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
            "cold_page",
            ("gpu.hi", "gpu.lo", "host.lo"),
            [HIGH, LOW, LOW],
            [1, 2, None],
            1,
        ),
        (
            # A host that holds low precision only: memory pressure never lowers a precision unless the method
            # defines that cell, and this method moves blocks by transfer: gpu.hi has no deeper level of its
            # precision and ends its chain. Low pages go gpu.lo -> host.lo.
            _first_last_n(),
            f"first_last_n:{FIRST_N}:{LAST_N}",
            ("gpu.hi", "gpu.lo", "host.lo"),
            [HIGH, LOW, LOW],
            [None, 2, None],
            1,
        ),
        (
            _first_last_n(host=0.5),
            f"first_last_n:{FIRST_N}:{LAST_N}",
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
            [HIGH, LOW, HIGH, LOW],
            [2, 3, None, None],
            1,
        ),
        (
            _first_last_n(host=0.5, rules={"hot_pressure": "demote_first"}),
            f"first_last_n:{FIRST_N}:{LAST_N}",
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
            [HIGH, LOW, HIGH, LOW],
            [1, 3, None, None],
            1,
        ),
    ],
    ids=[
        "cold_page",
        "no_requant_cold_page",
        "first_last_n",
        "first_last_n_four_levels",
        "four_levels_demote_first",
    ],
)
def test_each_mode_builds_its_levels(level_mix, setting, names, precisions, successors, in_place):
    manager = _dsa_manager(kv_cache_config=_kv(level_mix), cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    try:
        assert os.environ[ENV] == setting and level_mix_switch.switch_is_from_config()
        switch, plan, mover, native = manager._level_mix, manager._level_plan, manager._level_mix_mover, manager.impl
        assert switch.source == "configuration" and plan.names == names == mover.level_names
        assert native.has_level_table and _precisions(manager) == precisions
        assert _successors(manager) == successors
        assert native.read_in_place_level == in_place
        assert manager._first_level_below_gpu == (2 if in_place else 1)
        config = manager.kv_cache_manager_py_config
        assert list(config.cache_tier_precisions) == precisions
        quotas = [int(native.get_quota(CacheLevel(level))) for level in range(len(names))]
        print(f"{names}: planned {[int(spec.quota) for spec in plan.levels]} bytes, built {quotas}")
        assert all(quota > 0 for quota in quotas)
        assert (mover.policy is not None) == switch.moves_by_policy
        state = mover.state()
        assert state["levels"] == list(names) and state["source"] == "configuration"
        assert set(state["migration_op_pages"]) >= {"ENCODE_LOW", "DECODE_LOW", "ENCODE_HIGH", "DECODE_HIGH", "RAW_COPY"}
    finally:
        manager.shutdown()


@needs_gpu
def test_first_last_n_moves_through_the_policy_object():
    """The first-N / last-N move is the ``FirstLastNPolicy``, bound to the manager through the level API."""
    # gpu_lo_only_read_in_place changes nothing for a model whose only layer group is read in place.
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(gpu_lo_only_read_in_place=True)),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        assert list(manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups) == []
        mover = manager._level_mix_mover
        policy = mover.policy
        assert isinstance(policy, FirstLastNPolicy)
        assert (policy.first_n, policy.keep_last, policy.first_block) == (FIRST_N, mover.keep_last, FIRST_N // BLOCK)
        api = policy.kv
        assert api.tokens_per_block == BLOCK and api.rewind_tail_tokens == 0
        topology = api.level_topology()
        assert topology.names == ("gpu.hi", "gpu.lo", "host.lo") and topology.can_transfer("gpu.hi", "gpu.lo")
        pages = _Pages(manager, 20261211)
        request = _request(1, list(range(1000, 1000 + 20 * BLOCK)))
        _prefill_chunk(manager, request, 20 * BLOCK)
        pages.write_new_blocks(1)
        assert api.block_levels(request) == ["gpu.hi"] * 20 and not api.num_committed_blocks(request)
        _finish_context_step(manager, [request])
        # Blocks 2..17 are outside the first 64 and the last 64 committed tokens.
        assert api.block_levels(request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        assert (api.num_committed_blocks(request), api.num_committed_tokens(request)) == (20, 20 * BLOCK)
        assert _in_use(manager, 1, mover._pool_groups[1]) == 16
        pages.check([1], 20)
        state = mover.state()
        assert state["policy"] == "first_last_n" and state["pages_moved"] == 16 and state["move_calls"] == 1
        assert state["left_behind_blocks"] == 0 and state["retry_calls"] == 0
        assert state["migration_op_pages"]["ENCODE_LOW"] == 16 and state["migration_op_pages"]["DECODE_LOW"] == 0
        assert state["device_level_moves"] == [16, 0]
        stats = api.level_stats()
        assert set(stats) == {"gpu.hi", "gpu.lo", "host.lo"} and 0.0 < stats["gpu.lo"].used_fraction < 1.0
        # The exact-range move of the level API: nothing left to move in the window; the kept tail can be asked
        # for block by block and answers what the native call did.
        assert api.transfer_blocks(request, 2, 17, "gpu.lo") == [TransferResult.ALREADY_THERE] * 16
        assert api.transfer_blocks(request, 17, 18, "gpu.lo") == [TransferResult.ALREADY_THERE, TransferResult.MOVED]
        assert api.transfer_blocks(request, 19, 20, "gpu.lo") == [TransferResult.NOT_ALLOWED] * 2  # not committed
        assert api.transfer_blocks(request, 0, 0, "host.lo") == [TransferResult.NOT_ALLOWED]
        assert api.block_levels(request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 17 + ["gpu.hi"]
        pages.check([1], 20)
        manager.free_resources(request)
        assert not policy._covered_end and not mover._known_requests
    finally:
        manager.shutdown()


@needs_gpu
def test_a_policy_bound_from_outside_is_driven_by_the_manager():
    """``KvLevelPolicy.bind_kv_cache_managers`` (the compression-manager way of binding): a policy created by
    someone else binds to a manager that has a low GPU level and no policy of its own (pressure only), and the
    manager's updates drive it. The cell it moves blocks along is named in ``rules.transitions``: the native
    matrix is fixed when the manager is built, so a cell cannot be added at the bind."""
    rules = {"transitions": {"gpu.hi->gpu.lo": "both"}}
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5, "rules": rules}),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        mover = manager._level_mix_mover
        assert mover.policy is None
        policy = FirstLastNPolicy(FirstLastNLevelPolicyConfig(first_n=FIRST_N, last_n=LAST_N))
        policy.bind_kv_cache_managers(manager)
        assert mover.policy is policy and policy.kv_cache_manager is manager
        assert manager.kv_compression_manages_history is False  # generated blocks are still committed
        pages = _Pages(manager, 20261214)
        request = _request(1, list(range(1000, 1000 + 12 * BLOCK)))
        _prefill_chunk(manager, request, 12 * BLOCK)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request])
        assert policy.kv.block_levels(request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 8 + ["gpu.hi"] * 2
        pages.check([1], 12)
        manager.free_resources(request)
    finally:
        manager.shutdown()
    # A manager without a low GPU level has nothing for such a policy to work on.
    level_mix_switch.apply_level_mix_config(None, reset=True)
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "cold_page"}), cold_page_codec_provider=codec.LevelMixRecordCodecProvider()
    )
    try:
        with pytest.raises(ValueError, match=r"needs level\(s\) \['gpu.lo'\], but level_mix built \['gpu.hi', 'host.lo'\]"):
            FirstLastNPolicy(FirstLastNLevelPolicyConfig()).bind_kv_cache_managers(manager)
    finally:
        manager.shutdown()


def _fill_and_free(manager, pages, first_id, count, blocks_each=12):
    """Prefill, commit and end ``count`` distinct requests: their pages stay in the reuse tree and push older
    pages down the levels."""
    for index in range(count):
        request_id = first_id + index
        filler = _request(request_id, [100000 * request_id + token for token in range(blocks_each * BLOCK)])
        _prefill_chunk(manager, filler, blocks_each * BLOCK)
        pages.write_new_blocks(request_id)
        _finish_context_step(manager, [filler])
        manager.free_resources(filler)
    torch.cuda.synchronize()


def _reuse_after_pressure(manager, fillers, extra_levels=()):
    """A 20-block prompt is prefilled (16 blocks move to gpu.lo), ends, is pushed off the GPU by ``fillers``
    requests, and is then reused by a second request. Returns what the second request found and the state."""
    mover = manager._level_mix_mover
    pages = _Pages(manager, 20261212)
    prompt = list(range(1000, 1000 + 20 * BLOCK))
    first = _request(1, prompt)
    _prefill_chunk(manager, first, 20 * BLOCK)
    pages.write_new_blocks(1)
    _finish_context_step(manager, [first])
    pages.check([1], 20)
    manager.free_resources(first)
    _fill_and_free(manager, pages, 100, fillers)
    before = mover.state()
    # The same prompt and 16 new tokens: 20 whole blocks are reused.
    second = _request(2, prompt + list(range(5, 21)))
    _prefill_chunk(manager, second, 21 * BLOCK)
    cache = manager.kv_cache_map[2]
    by_level = [int(tokens) for tokens in cache.cached_tokens_by_level]
    pages.write_new_blocks(2, share_from=1)
    levels = mover.policy.kv.block_levels(second)
    # Every reused block is back on the GPU with what request 1 wrote: the kept head and tail in level 0, byte
    # for byte; the moved blocks in gpu.lo, one encode of what was written (no second quantization).
    pages.check([2], 21)
    _finish_context_step(manager, [second])
    pages.check([2], 21)
    after = mover.state()
    manager.free_resources(second)
    return by_level, levels, before, after


@needs_gpu
def test_four_levels_keep_fp8_blocks_through_the_host():
    """``first_last_n`` with a high-precision host level: under memory pressure the kept first / last blocks go
    gpu.hi -> host.hi (lossless pack) and return to gpu.hi unchanged; the moved blocks go gpu.lo -> host.lo and
    return to gpu.lo by plain copies. Nothing is decoded, nothing is encoded twice."""
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(host=0.5), max_tokens=1536, host_bytes=96 << 20),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        mover = manager._level_mix_mover
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        capacity = manager._level_mix_capacity
        fillers = 2 * (capacity.level0_blocks + capacity.level1_blocks) // 12 + 4
        by_level, levels, before, after = _reuse_after_pressure(manager, fillers)
        print(
            f"four levels: level 0 {capacity.level0_blocks} blocks, level 1 {capacity.level1_blocks}; {fillers} "
            f"fillers; reused tokens by level {by_level}; before the reuse {before['migration_op_pages']}, "
            f"after {after['migration_op_pages']}; device moves {after['device_level_moves']}"
        )
        # Where the reused prompt was when the second request matched it: the kept 4 blocks in host.hi, the 16
        # moved blocks in host.lo, nothing left on the GPU.
        assert by_level == [0, 0, 4 * BLOCK, 16 * BLOCK]
        assert levels[:20] == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        ops_before, ops = before["migration_op_pages"], after["migration_op_pages"]
        assert ops["DECODE_HIGH"] - ops_before["DECODE_HIGH"] == 4  # the kept blocks came back unpacked
        assert ops["DECODE_LOW"] == 0  # no record page was ever decoded
        assert ops["ENCODE_HIGH"] >= 4 and ops_before["RAW_COPY"] >= 16
        assert ops["RAW_COPY"] - ops_before["RAW_COPY"] >= 16  # host.lo -> gpu.lo
        # Every low page was encoded exactly once: by the policy's move out of level 0.
        assert ops["ENCODE_LOW"] == after["pages_moved"] == after["device_level_moves"][0]
        assert after["level2_evicted_pages"] == 0 and after["level3_evicted_pages"] == 0  # the host levels are the last
        assert after["level0_restored_pages"] == 4 and after["level1_restored_pages"] >= 16
    finally:
        manager.shutdown()


@needs_gpu
def test_six_levels_with_a_disk(tmp_path):
    """All six levels: small host levels overflow into the disk levels of their precision, and a prompt that
    went all the way down comes back as in the four-level case."""
    manager = _dsa_manager(
        kv_cache_config=_kv(
            _first_last_n(host=0.5, disk_lo_fraction=0.5),
            max_tokens=1536,
            host_bytes=1 << 20,
            disk_cache_size=128 << 20,
            disk_cache_path=str(tmp_path),
        ),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        mover = manager._level_mix_mover
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo")
        assert _precisions(manager) == [HIGH, LOW, HIGH, LOW, HIGH, LOW]
        assert _successors(manager) == [2, 3, 4, 5, None, None]
        assert mover._tier_names == ["gpu", "gpu", "host", "host", "disk", "disk"]
        capacity = manager._level_mix_capacity
        fillers = 2 * (capacity.level0_blocks + capacity.level1_blocks) // 12 + 16
        by_level, levels, before, after = _reuse_after_pressure(manager, fillers)
        print(
            f"six levels: {fillers} fillers; reused tokens by level {by_level}; "
            f"{after['migration_op_pages']}; evicted per level "
            f"{[after[f'level{level}_evicted_pages'] for level in range(6)]}"
        )
        assert sum(by_level) == 20 * BLOCK and by_level[0] == by_level[1] == 0
        assert by_level[2] + by_level[4] == 4 * BLOCK and by_level[3] + by_level[5] == 16 * BLOCK
        assert by_level[4] > 0 and by_level[5] > 0, "the prompt did not reach the disk levels"
        assert levels[:20] == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        assert after["level2_evicted_pages"] > 0 and after["level3_evicted_pages"] > 0  # host -> disk, each precision
        ops_before, ops = before["migration_op_pages"], after["migration_op_pages"]
        assert ops["DECODE_HIGH"] - ops_before["DECODE_HIGH"] == 4 and ops["DECODE_LOW"] == 0
        assert ops["ENCODE_LOW"] == after["pages_moved"]
    finally:
        manager.shutdown()


class _ScriptedSelection:
    """A selection source that reports the same blocks every step."""

    def __init__(self, blocks):
        self.blocks = blocks

    def selected_blocks(self, scheduled_batch):
        return {request.py_request_id: self.blocks for request in scheduled_batch.generation_requests}


@needs_gpu
def test_least_recently_selected_policy_on_a_real_manager():
    """``mode: policy`` with the least-recently-selected policy: created from the configuration with the DSA
    selection source, driven by the manager's generation updates, moving the blocks that were not selected
    through the level API's exact-range move."""
    policy_config = {
        "name": "least_recently_selected",
        "hot_fraction": 0.0,
        "period": 2,
        "sample_period": 1,
        "max_blocks_per_round": 4,
        "protect_first_n": FIRST_N,
        "protect_last_n": LAST_N,
    }
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "policy", "gpu_lo_fraction": 0.5, "host_lo_fraction": 1.0, "policy": policy_config}),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        mover = manager._level_mix_mover
        policy = mover.policy
        assert manager._level_mix.mode == wiring.MODE_POLICY and isinstance(policy, LeastRecentlySelectedPolicy)
        assert isinstance(mover._selection_source, DsaSelectionSource) and policy._source is mover._selection_source
        assert getattr(mover.reader, "selection_source") is mover._selection_source
        assert os.environ[ENV] == f"first_last_n:{FIRST_N}:{LAST_N}"
        # The longest request is bounded by level 0 alone, as in every mode.
        assert manager.level_mix_request_limit() <= manager.max_seq_len
        pages = _Pages(manager, 20261213)
        request = _request(1, list(range(1000, 1000 + 20 * BLOCK)), max_new_tokens=64)
        _prefill_chunk(manager, request, 20 * BLOCK)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request])
        api = policy.kv
        assert api.block_levels(request) == ["gpu.hi"] * 20  # nothing moves at prefill
        # Sparse attention keeps selecting blocks 2..9: the policy moves the others, coldest (never selected,
        # earliest) first, four per round (every second step), and never the protected head and tail.
        policy._source = _ScriptedSelection(list(range(2, 10)))
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        for step in range(1, 6):
            assert manager.try_allocate_generation(request)  # the next step, before this one's update
            request.add_new_token(9, 0)
            pages.write_new_blocks(1)
            manager.update_resources(_generation_batch([request]), SimpleNamespace())
            moved = [block for block, level in enumerate(api.block_levels(request)) if level == "gpu.lo"]
            assert moved == list(range(10, 10 + 4 * (step // 2))), (step, moved)
            pages.check([1], 21)
        state = mover.state()
        print(f"least recently selected: {state}")
        assert state["policy"] == "least_recently_selected" and state["pages_moved"] == 8
        assert state["policy_rounds"] == 2 and state["policy_sampled_steps"] == 5
        assert state["migration_op_pages"]["ENCODE_LOW"] == 8 and state["level0_restored_pages"] == 0
        # Once only selected blocks are left, they go too (the hot level is still above hot_fraction 0).
        for _ in range(4):
            assert manager.try_allocate_generation(request)
            request.add_new_token(9, 0)
            pages.write_new_blocks(1)
            manager.update_resources(_generation_batch([request]), SimpleNamespace())
        levels = api.block_levels(request)
        assert levels[:2] == ["gpu.hi"] * 2 and levels[2:18] == ["gpu.lo"] * 16 and levels[18:20] == ["gpu.hi"] * 2
        pages.check([1], 21)
        manager.free_resources(request)
        assert not policy._records
    finally:
        manager.shutdown()
        assert getattr(mover.reader, "selection_source", None) is None


def _dsv4_manager(kv_cache_config, provider):
    """A DeepSeek-V4 manager (three layers, compress ratios 1 / 4 / 128) with the given KV cache configuration:
    ``_dsv4_manager`` of ``test_level_mix_modes.py`` with the configuration as an argument."""
    from test_level_mix_modes import RATIOS, ROW, TOKENS

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig
    from tensorrt_llm.mapping import Mapping

    return DeepseekV4CacheManager(
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=len(RATIOS),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=1024,
        max_batch_size=2,
        max_input_len=1024,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.FP8,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=2050,
        sparse_attn_config=DeepSeekV4SparseAttentionConfig(
            index_n_heads=64,
            index_head_dim=128,
            window_size=TOKENS,
            compress_ratios=RATIOS,
            index_topk=512,
            skip_indexer_for_short_seqs=False,
        ),
        cold_page_codec_provider=provider,
        enable_stats=True,
    )


@needs_gpu
def test_deepseek_v4_sliding_window_groups_skip_the_low_gpu_level(monkeypatch):
    """DeepSeek-V4 with ``gpu_lo_only_read_in_place``: the sliding-window life cycles, which are never read in
    the low GPU level, get no slots there (the level's bytes all go to the compressed history) and their pages
    go from level 0 straight to the host; the history is converted once, copied to the host and back, and read
    in the low GPU level. With the option off every layer group has its share of the low GPU level. (The
    default and the other shapes: ``test_level_mix_skip.py``.)"""
    import numpy as np
    from test_level_mix_modes import (
        TOKENS,
        _dsv4_finish_context_step,
        _dsv4_prefill,
        _dsv4_request,
        _dsv4_write_history,
    )

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm

    A = lm.DeepseekV4AttentionType

    def kv(level_mix):
        # The host level is large enough to keep the sliding-window pages of every filler too: a prefix whose
        # sliding-window pages were dropped from the last level cannot be reused.
        return KvCacheConfig(
            max_tokens=4096, enable_block_reuse=True, event_buffer_max_size=0, host_cache_size=3 << 30,
            level_mix=level_mix,
        )

    def level1_pages(manager):
        """(history pages, pages of the other layer groups) the low GPU level has."""
        native, group = manager.impl, manager._level_mix_mover.layer_group_id
        stats = native.get_storage_statistics(CacheLevel(1))
        groups = [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(1))]
        others = sum(int(stats[index].total) for lc, index in enumerate(groups) if lc != group)
        return int(stats[groups[group]].total), others

    # The option off: the sliding-window pool groups take part of the low GPU level.
    manager = _dsv4_manager(
        kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4, "gpu_lo_only_read_in_place": False}),
        codec.LevelMixRecordCodecProvider(),
    )
    try:
        assert not manager._level_mix.gpu_lo_only_read_in_place
        assert list(manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups) == []
        prototype_history, prototype_others = level1_pages(manager)
        assert prototype_others > 0
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)

    # With the option a tenth of that share still holds as many history pages: a small low GPU level keeps
    # the number of fillers (and the sliding-window pages they push to the host) small.
    manager = _dsv4_manager(
        kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.04, "gpu_lo_only_read_in_place": True}),
        codec.LevelMixRecordCodecProvider(),
    )
    try:
        mover, native = manager._level_mix_mover, manager.impl
        group = mover.layer_group_id
        assert manager._level_mix.gpu_lo_only_read_in_place
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.lo") and isinstance(mover.reader, lm.Dsv4LevelMixRead)
        num_groups = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))
        others = [lc for lc in range(num_groups) if lc != group]
        skipped = [list(groups) for groups in manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups]
        assert skipped == [[], others, []] and len(others) == 2
        assert native.is_read_in_place_layer_group(group)
        for lc in others:
            assert not native.is_read_in_place_layer_group(lc)
            assert not native.holds_layer_group(CacheLevel(1), lc) and native.holds_layer_group(CacheLevel(2), lc)
        history, other_pages = level1_pages(manager)
        print(
            f"DeepSeek-V4 low GPU level: history pages {prototype_history} -> {history}, pages of the "
            f"sliding-window groups {prototype_others} -> {other_pages}"
        )
        assert other_pages == 0 and history >= prototype_history

        rng = np.random.default_rng(7)
        prompt = [1000 + token for token in range(700)]
        first = _dsv4_request(0, prompt)
        _dsv4_prefill(manager, first)
        _dsv4_write_history(manager, 0, 700, rng)
        swa = manager.get_buffers(0, A.SWA).view(torch.uint8)
        swa_written = {}
        for block, page in enumerate(manager.get_cache_indices(0, 0, A.SWA)[:6]):
            if page >= 0:
                data = torch.from_numpy(rng.integers(0, 256, size=tuple(swa[page].shape), dtype=np.uint8)).cuda()
                swa[page] = data
                swa_written[block] = data
        torch.cuda.synchronize()
        _dsv4_finish_context_step(manager, first, 700)
        manager.free_resources(first)
        start = mover.state()
        total = start["level0_pages_total"] + start["level1_pages_total"]
        request_id, pushed_blocks = 100, 0
        while pushed_blocks < total + 12:
            filler = _dsv4_request(request_id, [100000 * request_id + token for token in range(768)])
            _dsv4_prefill(manager, filler)
            _dsv4_finish_context_step(manager, filler, 768)
            manager.free_resources(filler)
            request_id += 1
            pushed_blocks += 6
        pushed = mover.state()
        assert pushed["level0_evicted_pages"] >= 6 and pushed["level1_evicted_pages"] >= 6
        # [level, pool group, in use, total, evicted, restored] of the sliding-window pool groups: they left
        # level 0, never were in the low GPU level, and are on the host.
        print(f"DeepSeek-V4 after {request_id - 100} fillers: other pool groups {pushed['other_groups']}")
        rows = {(row[0], row[1]): row for row in pushed["other_groups"]}
        assert sum(row[4] for (level, _), row in rows.items() if level == 0) > 0
        assert all(row[2] == row[3] == row[4] == row[5] == 0 for (level, _), row in rows.items() if level == 1)
        assert sum(row[2] for (level, _), row in rows.items() if level == 2) > 0

        second = _dsv4_request(1, prompt + [7000 + token for token in range(100)])
        cache = _dsv4_prefill(manager, second)
        reused = int(cache.num_committed_tokens)
        back = mover.state()
        print(
            f"DeepSeek-V4 reuse through the configuration: reused {reused} tokens; history "
            f"{back['migration_op_pages']}; every life cycle {back['migration_op_pages_all']}"
        )
        assert reused >= 5 * TOKENS
        # The history: converted once on the way out of level 0, at most the partly reused block decoded.
        assert back["migration_op_pages"]["DECODE_LOW"] <= 1
        level0 = list(cache.get_base_page_indices(group))[:5]
        level1 = list(cache.get_in_place_page_indices(group))[:5]
        assert all(slot >= 0 for slot in level1) and all(slot < 0 for slot in level0), (level0, level1)
        assert back["level1_restored_pages"] - pushed["level1_restored_pages"] >= 5
        assert back["level0_restored_pages"] - pushed["level0_restored_pages"] <= 1
        # The sliding-window pages of the reused prefix are back in level 0, byte for byte.
        new_swa_pages = manager.get_cache_indices(1, 0, A.SWA)[:6]
        checked = 0
        for block, data in swa_written.items():
            if block < reused // TOKENS and new_swa_pages[block] >= 0:
                assert torch.equal(swa[new_swa_pages[block]], data), block
                checked += 1
        assert checked > 0
        for lc in others:
            assert all(slot < 0 for slot in cache.get_in_place_page_indices(lc)), lc
        _dsv4_finish_context_step(manager, second, 800)
        manager.free_resources(second)
    finally:
        manager.shutdown()


@needs_gpu
def test_start_up_refusals_through_the_configuration():
    provider = codec.LevelMixRecordCodecProvider()
    # A manager of another model family.
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from test_level_mix_capacity import _options

    plain = _options(kv_cache_config=_kv(_first_last_n()), cold_page_codec_provider=provider)
    plain.pop("sparse_attention_config")
    plain.pop("pretrained_config")

    class OwnAttention(KVCacheManagerV2):
        """A family that brings attention code of its own and has not declared that it runs inside main's
        staging context (the base class itself reads a low GPU level through the dense staging:
        test_level_mix_dense_reader.py)."""

    # It has no reader for a low GPU level: first_last_n runs with high-precision levels only (main's tiers)
    # instead of refusing the engine (the other families: test_level_mix_families.py).
    manager = OwnAttention(**plain)
    try:
        effective = manager._level_mix_effective
        assert (effective.requested_mode, effective.mode) == ("first_last_n", "offload")
        assert "has no reader for a low-precision GPU level" in effective.reasons[0]
        assert manager._level_mix is None and manager._level_plan is None and not manager.impl.has_level_table
        assert ENV not in os.environ
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # The base manager class reads a low GPU level through the dense staging; its format is the NVFP4 row
    # records, which the record codec provider of the DSA family does not write: refused, with both names.
    with pytest.raises(NotImplementedError, match="low-precision format 'nvfp4_rows'"):
        KVCacheManagerV2(**plain)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # No codec provider (kv_cache_compression_config is set, or the manager is built without the executor's).
    with pytest.raises(NotImplementedError, match="no cold-page codec provider was passed"):
        _dsa_manager(kv_cache_config=_kv(_first_last_n()))
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # Settings the levels cannot work with. (kv_cache_config.disk_prefetch_num_reqs was one until the task
    # fix-compat, 2026-12-02: the manager now prefetches once per host level.)
    for fields, text in (({"enable_kv_pool_rebalance": True}, "enable_kv_pool_rebalance"),):
        with pytest.raises(NotImplementedError, match=text):
            _dsa_manager(kv_cache_config=_kv(_first_last_n(), **fields), cold_page_codec_provider=provider)
        level_mix_switch.apply_level_mix_config(None, reset=True)
    # Without block reuse nothing is ever committed, so a policy could move nothing: no low GPU level, no policy.
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(), enable_block_reuse=False), cold_page_codec_provider=provider
    )
    try:
        assert manager._level_mix is None and manager._level_mix_effective.mode == "offload"
        assert "enable_block_reuse=False" in manager._level_mix_effective.reasons[0]
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # A policy that is not registered.
    with pytest.raises(NotImplementedError, match="'mine', which is not a registered level policy"):
        _dsa_manager(
            kv_cache_config=_kv({"mode": "policy", "policy": {"name": "registered", "key": "mine"}}),
            cold_page_codec_provider=provider,
        )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # A level too small for its mode: the plan says what to change.
    with pytest.raises(ValueError, match="rounds to 0 bytes; raise gpu_lo_fraction"):
        _dsa_manager(
            kv_cache_config=_kv(_first_last_n(gpu=1e-12)), cold_page_codec_provider=provider
        )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # A route that names no built level.
    with pytest.raises(ValueError, match="has no built level"):
        _dsa_manager(
            kv_cache_config=_kv(_first_last_n(rules={"pressure_order": {"gpu.lo": ["disk.lo"]}})),
            cold_page_codec_provider=provider,
        )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # The estimation build and a draft manager keep main's tiers, also when the configuration asks for levels.
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n()), cold_page_codec_provider=provider, is_estimating_kv_cache=True
    )
    try:
        assert manager._level_mix is None and manager._level_plan is None and not manager.impl.has_level_table
    finally:
        manager.shutdown()
