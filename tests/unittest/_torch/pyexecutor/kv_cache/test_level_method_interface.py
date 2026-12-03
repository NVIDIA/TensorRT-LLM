# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The method interface of the cache levels: what the user writes, where a method runs, what it is told and
what it may do where.

- The user names a level method in ``kv_cache_compression_config`` and may write the SHARES of the levels in
  ``kv_cache_config.level_mix``; nothing else. Naming a method never changes a configuration object: the level
  layout is derived where the managers are built, from the method's class and the shares.
- A method that defines no cell (it only observes, or steers the engine's own memory pressure with retention
  hints) is turned on by configuration alone and runs on main's cache tiers.
- A note hook cannot move pages; a decision-point hook can.
- One ``StepInfo`` and one ``PressureEvent``; the order and the arguments of the hooks of a request's life.
- A method can supply its own codec through main's ``create_cold_page_codec`` protocol.

The real-manager tests play the executor's part by hand, in its order, as ``test_level_method_exposure.py``
does: the scheduler side of a step, ``method.prepare_resources``, the forward, the manager's own update,
``method.update_resources``, and ``method.free_resources`` before the manager frees a request.
"""

import hashlib
from types import SimpleNamespace
from typing import Literal

import pytest
import torch
from pydantic import Field, ValidationError
from test_level_mix_capacity import (
    BLOCK,
    LATENT,
    LAYERS,
    _chunked_provider,
    _context_batch,
    _dsa_manager,
    _generation_batch,
    _Pages,
    _prefill_chunk,
    _random_fp8,
    _request,
    _scheduler,
    _start_generation,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_method, level_policy
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.kv_cache_compression.level_method import NOTE_HOOKS, ManagerEvents, PressureEvent, StepInfo
from tensorrt_llm._torch.kv_cache_compression.level_policy import FirstLastNPolicy, KvLevelPolicy, ManagerLevelApi
from tensorrt_llm._torch.kv_cache_compression.level_policy import base as policy_base
from tensorrt_llm._torch.kv_cache_compression.level_policy.level_api import GPU_HI, GPU_LO, TransferResult, request_id_of
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_method, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.llmapi.llm_args import (
    FirstLastNLevelConfig,
    FirstLastNLevelPolicyConfig,
    KvCacheConfig,
    KvLevelMethodConfig,
    NoLevelPolicyConfig,
    TorchLlmArgs,
)

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
FIRST_N = LAST_N = 64
METHOD = {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}
HOOKS = (
    "on_request_init",
    "on_generation_step_begin",
    "on_level_pressure",
    "on_step_end",
    "on_blocks_committed",
    "on_context_step_end",
    "on_generation_step_end",
    "on_request_finish",
    "on_admission",
    "on_request_resumed",
    "on_request_suspended",
    "on_locks_released",
    "forget_request",
)

# The pattern of main's own tests (tests/unittest/llmapi/llm_test_utils.py: ``global_kvcache_config``): ONE
# module-level object handed to every LLM of the test session.
global_kvcache_config = KvCacheConfig(free_gpu_memory_fraction=0.4)


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


class _Log:
    """The lines the package's logger was asked to write (it does not propagate to ``logging``)."""

    def __init__(self):
        self.lines = []

    @property
    def text(self):
        return "\n".join(self.lines)

    def clear(self):
        del self.lines[:]


@pytest.fixture
def log(monkeypatch):
    from tensorrt_llm.logger import logger

    captured = _Log()
    monkeypatch.setattr(logger, "info", lambda message, *args, **kwargs: captured.lines.append(str(message)))
    monkeypatch.setattr(
        logger, "warning", lambda message, *args, **kwargs: captured.lines.append("WARNING " + str(message))
    )
    return captured


def _engine():
    """What main's factory reads of the model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=None, quant_config=None)),
    )


def _kv(level_mix=None, max_tokens=16384, host_bytes=0, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(max_tokens=max_tokens, host_cache_size=host_bytes, level_mix=level_mix, **fields)


def _args(kv_cache_config, compression=None):
    return TorchLlmArgs(
        model="/tmp/dummy_model", kv_cache_config=kv_cache_config, kv_cache_compression_config=compression
    )


def _dump(model):
    return None if model is None else model.model_dump()


def _built(kv_cache_config, compression, builder=_dsa_manager, provider=None, **manager_options):
    """What the executor's builder does with the two fields the user wrote: validated arguments, the method
    object of main's factory, the export of the layout derived from its class, the family's codec provider on
    the object, the manager built with the object as its codec provider. Returns (arguments, method, manager)."""
    args = _args(kv_cache_config, compression)
    assert args.kv_cache_config is kv_cache_config  # the arguments keep the user's object
    method = util_mod.KvCacheCreator._declared_level_method(args, _engine(), kv_cache_config)
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=method)
    if method is not None and level_mix_switch.level_mix_enabled() and method.codec_provider is None:
        method.codec_provider = provider if provider is not None else codec.LevelMixRecordCodecProvider()
    manager = builder(kv_cache_config=kv_cache_config, cold_page_codec_provider=method, **manager_options)
    return args, method, manager


def _built_by_hand(kv_cache_config, method, builder=_dsa_manager, provider=None, **manager_options):
    """The same for a method object of a class that is not in main's union (a test-local class): what
    ``KvCacheCreator`` does once main's factory has built the object."""
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=method)
    if level_mix_switch.level_mix_enabled() and method.codec_provider is None:
        # The family's codec provider, unless the method brought its own (KvCacheCreator does the same).
        method.codec_provider = provider if provider is not None else codec.LevelMixRecordCodecProvider()
    return builder(kv_cache_config=kv_cache_config, cold_page_codec_provider=method, **manager_options)


def _dsv4_builder(kv_cache_config, cold_page_codec_provider=None, **_options):
    from test_level_mix_config import _dsv4_manager

    return _dsv4_manager(kv_cache_config, cold_page_codec_provider)


def _levels_of(manager):
    """(level name, quota bytes) of every cache level of a built manager, read off its level API."""
    return [(info.name, int(info.quota_bytes)) for info in ManagerLevelApi(manager).levels()]


def _prefill_pass(manager, method, request, chunk, write=None):
    """One executor pass of a prefill chunk of one request, with the method's part of the resource cycle."""
    _prefill_chunk(manager, request, chunk)
    batch = _context_batch([request])
    if method is not None:
        method.prepare_resources(batch)
    if write is not None:
        write(request.py_request_id)
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    if method is not None:
        method.update_resources(batch)
    torch.cuda.synchronize()


def _generation_pass(manager, method, request, write=None):
    batch = _generation_batch([request])
    if method is not None:
        method.prepare_resources(batch)
    assert manager.try_allocate_generation(request)  # the next step, before this one's update (overlap)
    request.add_new_token(9, 0)
    if write is not None:
        write(request.py_request_id)
    manager.update_resources(batch, SimpleNamespace())
    if method is not None:
        method.update_resources(batch, SimpleNamespace())
    torch.cuda.synchronize()


# ---- test-local methods (classes outside main's union) -----------------------------------------------------------


class _NoCellConfig(KvLevelMethodConfig):
    """The config class of a method that defines no cell: nothing about levels is stated here."""

    algorithm: Literal["test_no_cell"] = Field(default="test_no_cell")


class Recording(KvLevelPolicy):
    """Declares no level and no cell; records every hook delivery with what it received."""

    def __init__(self, config=None, **kwargs):
        super().__init__(config if config is not None else _NoCellConfig(), **kwargs)
        self.calls = []
        for name in HOOKS:
            setattr(self, name, self._recorded(name))

    def _recorded(self, name):
        original = getattr(type(self), name)

        def hook(*args, **kwargs):
            self.calls.append((name, self._describe(args)))
            return original(self, *args, **kwargs)

        return hook

    @staticmethod
    def _describe(args):
        first = args[0] if args else None
        if isinstance(first, StepInfo):
            return "step"
        if isinstance(first, PressureEvent):
            return "event"
        if isinstance(first, (list, tuple)):
            return ("requests", [int(request.py_request_id) for request in first])
        if hasattr(first, "py_request_id"):
            return ("request", int(first.py_request_id))
        if hasattr(first, "all_requests"):
            return ("batch", [int(request.py_request_id) for request in first.all_requests()])
        if isinstance(first, int):
            return ("id", first) + tuple(args[1:2])
        return type(first).__name__

    def on_blocks_committed(self, request, first_block, last_block, **kwargs):
        """Overridden (to do nothing), so that the default ``on_step_end`` reports the commits."""

    def names(self):
        return [name for name, _ in self.calls]


class PinFirst(Recording):
    """Retention hints only: the first two blocks of a request leave the GPU last, the others first."""

    def __init__(self, config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.pages_changed = 0

    def on_blocks_committed(self, request, first_block, last_block, **kwargs):
        head = [block for block in range(first_block, last_block + 1) if block < 2]
        rest = [block for block in range(first_block, last_block + 1) if block >= 2]
        for blocks, priority in ((head, 90), (rest, 10)):
            if blocks:
                self.pages_changed += int(self.kv.set_retention(request, blocks, priority))


class Bare(KvLevelPolicy):
    """The bare base class: it does nothing."""

    def __init__(self, config=None, **kwargs):
        super().__init__(config if config is not None else _NoCellConfig(), **kwargs)


# ---- problem 1: naming a method does not change what the user passed in (no GPU) --------------------------------


def test_naming_a_method_never_changes_what_the_user_passed_in():
    kv = _kv()
    before = _dump(kv)
    assert kv.level_mix is None
    with_method = _args(kv, dict(METHOD))
    assert with_method.kv_cache_config is kv and kv.level_mix is None and _dump(kv) == before
    # A second LLM built from the SAME object with nothing else is main: no level, no method.
    plain = _args(kv)
    assert plain.kv_cache_config is kv and plain.kv_cache_compression_config is None
    assert plain.kv_cache_config.level_mix is None
    level_mix_switch.apply_level_mix_config(plain.kv_cache_config, reset=True)  # KvCacheCreator.__init__
    assert not level_mix_switch.level_mix_enabled()
    assert level_mix_method.requested_level_mix(plain.kv_cache_config, None) is None
    # The other order: a plain LLM first, then one with a method.
    other = _kv()
    plain_first = _args(other)
    method_second = _args(other, dict(METHOD))
    assert plain_first.kv_cache_config is other is method_second.kv_cache_config
    assert other.level_mix is None and plain_first.kv_cache_compression_config is None
    # A different method on the same object afterwards is accepted, and each gets its own layout.
    age = _args(kv, {"algorithm": "age_out", "max_age_steps": 8})
    assert kv.level_mix is None and _dump(kv) == before
    assert age.kv_cache_compression_config.level_layout(kv.level_mix).mode == "policy"
    assert with_method.kv_cache_compression_config.level_layout(kv.level_mix).mode == "first_last_n"
    # The layout is derived, never stored: asked twice it is two equal objects, and none is on the config.
    first = level_mix_method.requested_level_mix(kv, FirstLastNPolicy(with_method.kv_cache_compression_config))
    second = level_mix_method.requested_level_mix(kv, FirstLastNPolicy(with_method.kv_cache_compression_config))
    assert first == second and first is not second and kv.level_mix is None
    assert first.policy == FirstLastNLevelPolicyConfig(first_n=FIRST_N, last_n=LAST_N)
    # A dump of the validated arguments, validated again (a worker process, a saved configuration): the same.
    dumped = with_method.model_dump(exclude_none=True, include={"kv_cache_config", "kv_cache_compression_config"})
    assert "level_mix" not in dumped["kv_cache_config"]
    again = TorchLlmArgs(model="/tmp/dummy_model", **dumped)
    assert again.kv_cache_config.level_mix is None
    assert again.kv_cache_compression_config == with_method.kv_cache_compression_config
    # The shares the user wrote stay exactly what was written.
    shares = _kv({"gpu_lo_fraction": 0.5})
    _args(shares, dict(METHOD))
    assert shares.level_mix.model_dump(exclude_unset=True) == {"gpu_lo_fraction": 0.5}
    # With dictionaries (a YAML file) nothing was ever shared.
    as_dict = {"max_tokens": 16384, "enable_block_reuse": True, "host_cache_size": 0}
    _args(dict(as_dict), dict(METHOD))
    assert _args(dict(as_dict)).kv_cache_config.level_mix is None


def test_mains_shared_module_level_config_object_still_gives_main():
    """Main's tests keep one module-level ``KvCacheConfig`` and hand it to every LLM. An LLM with a level method
    in between leaves it as it was: the LLMs after it are main."""
    before = _dump(global_kvcache_config)
    plain = [_args(global_kvcache_config) for _ in range(2)]
    method_args = _args(global_kvcache_config, dict(METHOD))
    plain += [_args(global_kvcache_config) for _ in range(2)]
    assert _dump(global_kvcache_config) == before and global_kvcache_config.level_mix is None
    for args in plain:
        assert args.kv_cache_config is global_kvcache_config and args.kv_cache_compression_config is None
        # KvCacheCreator.__init__ of that LLM: no level method to ask, nothing to export.
        assert util_mod.KvCacheCreator._declared_level_method(args, _engine(), args.kv_cache_config) is None
        level_mix_switch.apply_level_mix_config(args.kv_cache_config, reset=True)
        assert not level_mix_switch.level_mix_enabled()
    # The LLM with the method: its builder derives the layout and exports it; the next plain LLM resets it.
    declared = util_mod.KvCacheCreator._declared_level_method(method_args, _engine(), global_kvcache_config)
    assert type(declared) is FirstLastNPolicy
    level_mix_switch.apply_level_mix_config(global_kvcache_config, reset=True, method=declared)
    assert level_mix_switch.level_mix_setting() == f"first_last_n:{FIRST_N}:{LAST_N}"
    level_mix_switch.apply_level_mix_config(plain[-1].kv_cache_config, reset=True)
    assert not level_mix_switch.level_mix_enabled() and ENV not in __import__("os").environ
    # The builder of a plain LLM builds no compression manager at all.
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=None, attn_backend="TRTLLM")
    creator._model_engine = None
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    assert creator._create_kv_cache_compression_manager(global_kvcache_config) is None


@needs_gpu
def test_one_config_object_shared_by_a_level_method_manager_and_a_plain_manager():
    """ONE ``KvCacheConfig`` object: an LLM with a level method, then an LLM with nothing configured, then the
    other order. The plain manager is main's every time: no level table, no method, the tiers of a fresh
    configuration."""
    reference = _dsa_manager(kv_cache_config=_kv())
    try:
        main_levels = _levels_of(reference)
        assert [name for name, _ in main_levels] == ["gpu.hi"]
    finally:
        reference.shutdown()
    shared = _kv()
    for order in ("method first", "plain first"):
        steps = ("method", "plain") if order == "method first" else ("plain", "method", "plain")
        for step in steps:
            args, method, manager = _built(shared, dict(METHOD) if step == "method" else None)
            try:
                assert shared.level_mix is None, (order, step)
                if step == "plain":
                    assert method is None and not level_mix_switch.level_mix_enabled()
                    assert manager._level_method is None and manager._level_mix is None
                    assert manager._level_mix_mover is None and manager._level_hooks is None
                    assert _levels_of(manager) == main_levels, (order, step)
                else:
                    assert manager._level_method is method and manager._level_mix is not None
                    assert [name for name, _ in _levels_of(manager)] == ["gpu.hi", "gpu.lo"]
                    method.bind_kv_cache_managers(manager)
                    pages = _Pages(manager, 20261251)
                    request = _request(1, list(range(1000, 1000 + 12 * BLOCK)))
                    _prefill_pass(manager, method, request, 12 * BLOCK, pages.write_new_blocks)
                    assert method.kv.block_levels(request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 8 + ["gpu.hi"] * 2
                    pages.check([1], 12)
                    method.free_resources(request)
                    manager.free_resources(request)
                    method.shutdown()
            finally:
                manager.shutdown()


# ---- problem 12: the user writes only shares in level_mix; three spellings, one behaviour ----------------------


def _layout_of(manager):
    """What decides a manager's behaviour of the levels: the levels with their bytes, the transition matrix,
    the switch's window."""
    switch = manager._level_mix
    return {
        "levels": _levels_of(manager),
        "matrix": ManagerLevelApi(manager).matrix.to_dict(),
        "window": (switch.first_n, switch.last_n, switch.mode),
    }


def _run_first_last_n(manager, method, seed):
    """One request, a 20-block prompt in two chunks and 40 generated tokens; returns the level of every block
    after each pass and the runtime's counters."""
    if method is not None:
        method.bind_kv_cache_managers(manager)
    api = ManagerLevelApi(manager)
    pages = _Pages(manager, seed)
    request = _request(1, list(range(1000, 1000 + 20 * BLOCK)))
    trail = []
    for chunk in (12 * BLOCK, 8 * BLOCK):
        _prefill_pass(manager, method, request, chunk, pages.write_new_blocks)
        trail.append(api.block_levels(request))
    _start_generation(request)
    assert manager.try_allocate_generation(request)
    for _ in range(40):
        _generation_pass(manager, method, request, pages.write_new_blocks)
        trail.append(api.block_levels(request))
    pages.check([1], 21)
    state = manager._level_mix_mover.state()
    counters = {key: state[key] for key in ("pages_moved", "migration_op_pages", "device_level_moves", "policy")}
    if method is not None:
        method.free_resources(request)
    manager.free_resources(request)
    return trail, counters


@needs_gpu
def test_the_three_spellings_of_first_last_n_are_one_behaviour(log):
    """(a) the method alone; (b) the method and the shares; (c) the engineering spelling, with ``mode`` in
    ``level_mix`` next to the method, and with ``mode`` and ``policy`` alone. Same shares -> the same levels,
    matrix, window and page moves. The start-up record shows what the user wrote."""
    own = {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}
    spellings = {
        # name: (kv_cache_compression_config, level_mix)
        "a: method alone": (dict(METHOD), None),
        "c: method + mode": (dict(METHOD), {"mode": "first_last_n"}),
        "c: mode + policy alone": (None, {"mode": "first_last_n", "policy": dict(own)}),
        "b: method + shares": (dict(METHOD), {"gpu_lo_fraction": 0.5}),
        "c: method + mode + shares": (dict(METHOD), {"mode": "first_last_n", "gpu_lo_fraction": 0.5}),
        "c: mode + policy + shares alone": (None, {"mode": "first_last_n", "gpu_lo_fraction": 0.5, "policy": dict(own)}),
    }
    seen = {}
    for name, (compression, level_mix) in spellings.items():
        kv = _kv(level_mix)
        written = None if kv.level_mix is None else kv.level_mix.model_dump(exclude_unset=True)
        log.clear()
        if compression is None:
            level_mix_switch.apply_level_mix_config(kv, reset=True)
            method = None
            manager = _dsa_manager(kv_cache_config=kv, cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
        else:
            _, method, manager = _built(kv, compression)
        started = log.text
        try:
            # What the user wrote is what it was, and the start-up record shows exactly that.
            assert (None if kv.level_mix is None else kv.level_mix.model_dump(exclude_unset=True)) == written
            record = manager._level_mix_rules["configuration"]
            assert record["level_mix"] == written, name
            assert record["kv_cache_compression_config"] == compression, name
            assert record["level_method_class"] == (None if compression is None else "FirstLastNPolicy")
            shares = {row["level"]: (row["share"], row["source"]) for row in manager._level_mix_rules["shares"]}
            given = level_mix is not None and "gpu_lo_fraction" in level_mix
            if given:
                expected = (0.5, "given")
            elif compression is None:
                # Today's spelling alone: the class's fixed value.
                expected = (0.7, "default of first_last_n")
            else:
                # A method object computes its default from the configuration, the longest request first
                # (FirstLastNPolicy.default_shares): gpu.hi is planned with the 2048 tokens this manager
                # serves and their slack (two percent, whole blocks, and two blocks more): 2176 tokens of a
                # budget of 16384. The pools of a manager this small lose pages to their allocation units, so
                # the manager gives gpu.hi more until it holds the 2048 tokens
                # (level_mix_wiring.fit_default_shares): the built share of gpu.lo is at most the planned
                # one, and the longest request is main's.
                expected = shares["gpu.lo"]
                assert expected[1] == "default of first_last_n", (name, shares)
                assert 0.5 < expected[0] <= 1 - 2176 / 16384 + 1e-5, (name, shares)
                assert manager.level_mix_request_limit() == 2048, name
            assert shares["gpu.lo"] == expected, (name, shares)
            assert shares["gpu.hi"][0] == pytest.approx(1 - shares["gpu.lo"][0])
            # The start-up log prints each level's share and where it comes from.
            assert f"Level-mix share: gpu.lo {shares['gpu.lo'][0]:.2f} of the gpu KV budget" in started
            assert ("): given" if given else "): default of first_last_n") in started
            if compression is not None:
                assert "the none policy" not in started
                assert "Level-mix: on (kv_cache_compression_config.algorithm='first_last_n'" in started
                assert manager._level_mix.label == "kv_cache_compression_config.algorithm='first_last_n'"
            seen[name] = (_layout_of(manager), *_run_first_last_n(manager, method, 20261252))
        finally:
            manager.shutdown()
    # Without a pinned share the method object's default is its rule; today's spelling alone keeps the class's
    # fixed value until that spelling becomes the method object, so it is compared at the pinned share only.
    default = ("a: method alone", "c: method + mode")
    pinned = ("b: method + shares", "c: method + mode + shares", "c: mode + policy + shares alone")
    assert seen["c: mode + policy alone"][0]["matrix"] == seen[default[0]][0]["matrix"]
    assert seen["c: mode + policy alone"][2]["pages_moved"] > 0
    for group in (default, pinned):
        layout, trail, counters = seen[group[0]]
        assert counters["pages_moved"] > 0 and counters["policy"] == "first_last_n"
        for name in group[1:]:
            assert seen[name][0] == layout, name
            assert seen[name][1] == trail, name
            assert seen[name][2] == counters, name
    # The two groups differ only by the shares.
    assert seen[default[0]][0]["levels"] != seen[pinned[0]][0]["levels"]
    assert seen[default[0]][0]["matrix"] == seen[pinned[0]][0]["matrix"]


@needs_gpu
def test_the_three_spellings_on_the_deepseek_v4_manager():
    """The same on ``DeepseekV4CacheManager`` with ``age_out``: the method alone, with the shares, and with
    the engineering spelling build the same levels (same shares), and blocks move."""
    from test_level_mix_modes import TOKENS, _dsv4_finish_context_step, _dsv4_prefill, _dsv4_request

    age = {"algorithm": "age_out", "max_age_steps": 2}
    spellings = {
        "a": None,
        "b": {"gpu_lo_fraction": 0.5},
        "c": {"mode": "policy", "policy": {"name": "none"}, "gpu_lo_fraction": 0.5},
    }
    seen = {}
    for name, level_mix in spellings.items():
        kv = _kv(level_mix, max_tokens=8192, event_buffer_max_size=0)
        _, method, manager = _built(kv, dict(age), builder=_dsv4_builder)
        try:
            assert manager._level_method is method and manager._level_mix_mover.reader is not None
            shares = {row["level"]: (row["share"], row["source"]) for row in manager._level_mix_rules["shares"]}
            if name == "a":
                # The method's own default: its fixed 0.7, or what the longest request the configuration
                # allows leaves of the GPU KV budget when that is less (the base class's rule).
                assert shares["gpu.lo"][1] == "default of age_out" and 0.1 <= shares["gpu.lo"][0] <= 0.7, shares
            else:
                assert shares["gpu.lo"] == (0.5, "given"), (name, shares)
            assert manager._level_mix_rules["configuration"]["level_mix"] == level_mix
            method.bind_kv_cache_managers(manager)
            api = method.kv
            length = 6 * TOKENS
            request = _dsv4_request(1, [1000 + token for token in range(length)])
            _dsv4_prefill(manager, request)
            batch = _context_batch([request])
            method.prepare_resources(batch)
            _dsv4_finish_context_step(manager, request, length)
            for _ in range(4):
                method.update_resources(batch)
                torch.cuda.synchronize()
            levels = api.block_levels(request)
            assert "gpu.lo" in levels and levels[0] == "gpu.hi"
            seen[name] = (_levels_of(manager), api.matrix.to_dict(), levels, manager._level_mix_mover.state()["pages_moved"])
            method.free_resources(request)
            manager.free_resources(request)
        finally:
            manager.shutdown()
    assert seen["b"] == seen["c"]
    assert seen["a"][1:] == seen["b"][1:] and seen["a"][0] != seen["b"][0]  # only the shares differ


@needs_gpu
def test_default_shares_are_the_methods_own_rule(log):
    """Decided as main decides its pool split: what the user writes pins a share; else the method's own
    default, computed from the configuration: the longest request the configuration allows must fit gpu.hi
    by itself and the rest goes to gpu.lo; a typical request (``kv_cache_config.avg_seq_len``) can only make
    gpu.lo smaller. The class's fixed value is for a manager that knows neither. The start-up log says which."""
    assert FirstLastNPolicy.default_lo_fraction == {"gpu": 0.7}

    def gpu_lo(kv):
        log.clear()
        _, method, manager = _built(kv, dict(METHOD))
        try:
            shares = {row["level"]: (row["share"], row["source"]) for row in manager._level_mix_rules["shares"]}
            return shares["gpu.lo"], log.text
        finally:
            manager.shutdown()

    # This manager serves requests of up to 2048 tokens out of a budget of 16384: gpu.hi is planned with those
    # tokens and their slack (two percent, whole blocks, and two blocks more), 2176 tokens; the rest is
    # gpu.lo's. The built share is at most the planned one (the manager gives gpu.hi what its pools lost to
    # their allocation units).
    def planned(text):
        import re

        return float(re.search(r"default share of gpu\.lo, planned ([0-9.]+) of the GPU KV budget", text).group(1))

    (share, source), started = gpu_lo(_kv())
    assert source == "default of first_last_n" and 0.5 < share <= 1 - 2176 / 16384 + 1e-5
    assert planned(started) == pytest.approx(1 - 2176 / 16384, abs=1e-4)
    # A typical request of 1024 tokens in blocks of 32: the first 64 tokens (2 blocks) and the last 64 (the
    # 3 blocks a window of 65 tokens can span, and the block being written: 4 blocks) stay in gpu.hi, 192
    # tokens; the other 832 are low at half the bytes: 416 / (192 + 416).
    (share, source), started = gpu_lo(_kv(avg_seq_len=1024))
    assert share == pytest.approx(416 / 608, abs=1e-6) and source == "default of first_last_n"
    assert "a typical request of 1024 tokens (kv_cache_config.avg_seq_len)" in started
    # With 4096 tokens of budget and a typical request of 2048: the window alone would give gpu.lo 928 / (192
    # + 928), a typical request that must fit gpu.hi at most half, and the longest request (2048 tokens with
    # its slack: 2176) leaves 1 - 2176 / 4096, which is the least of the three.
    (share, source), started = gpu_lo(_kv(avg_seq_len=2048, max_tokens=4096))
    assert 0.1 <= share <= 1 - 2176 / 4096 + 1e-5 and source == "default of first_last_n"
    assert planned(started) == pytest.approx(1 - 2176 / 4096, abs=1e-4)
    # What the user writes pins the share, whatever the typical request.
    assert gpu_lo(_kv({"gpu_lo_fraction": 0.25}, avg_seq_len=1024))[0] == (0.25, "given")


def test_what_level_mix_may_say_next_to_a_method():
    """Decided where the managers are built, from the method's class: a share for a method that builds no
    low-precision level is an error; the engineering spelling must agree with the method."""
    no_cell = Recording()
    assert level_mix_method.method_low_levels(no_cell) == ()
    assert level_mix_method.method_low_levels(FirstLastNPolicy(FirstLastNLevelConfig())) == ("gpu.lo",)
    # What a shipped config class says about its method's levels (for the refusal before the model is loaded)
    # is what the method's class declares.
    from tensorrt_llm._torch.kv_cache_compression.age_out.age_out import AgeOutPolicy
    from tensorrt_llm._torch.kv_cache_compression.level_policy import LeastRecentlySelectedPolicy
    from tensorrt_llm.llmapi.llm_args import AgeOutLevelConfig, LeastRecentlySelectedLevelConfig

    for config_class, method_class in (
        (FirstLastNLevelConfig, FirstLastNPolicy),
        (LeastRecentlySelectedLevelConfig, LeastRecentlySelectedPolicy),
        (AgeOutLevelConfig, AgeOutPolicy),
    ):
        assert config_class.low_levels == level_mix_method.method_low_levels(method_class) == ("gpu.lo",)
    assert KvLevelMethodConfig.low_levels is None  # an outside author's config class need not repeat it
    # A method that declares no low-precision level: main's cache tiers, with or without a host cache.
    assert level_mix_method.requested_level_mix(_kv(), no_cell) is None
    assert level_mix_method.requested_level_mix(_kv(host_bytes=64 << 20), no_cell) is None
    assert level_mix_method.requested_level_mix(_kv({"gpu_lo_fraction": 0.0}), no_cell) is None
    with pytest.raises(ValueError, match=r"gives \{'gpu_lo_fraction': 0.25\}, but the level method .*'test_no_cell' builds no"):
        level_mix_method.requested_level_mix(_kv({"gpu_lo_fraction": 0.25}), no_cell)
    # It runs on a layout no method has to fill, written the engineering way; a layout that needs a method
    # to fill its low GPU level disagrees with it.
    cold = _kv({"mode": "cold_page"}, host_bytes=64 << 20)
    assert level_mix_method.requested_level_mix(cold, no_cell) is cold.level_mix
    with pytest.raises(ValueError, match=r"'test_no_cell' and kv_cache_config.level_mix.mode='policy' disagree"):
        level_mix_method.requested_level_mix(_kv({"mode": "policy", "policy": {"name": "none"}, "gpu_lo_fraction": 0.25}), no_cell)
    # Shares without any method: nobody builds the levels they are for.
    with pytest.raises(ValueError, match="no level method is named"):
        level_mix_method.requested_level_mix(_kv({"gpu_lo_fraction": 0.5}), None)
    with pytest.raises(ValidationError, match="no level method is named"):
        _args(_kv({"gpu_lo_fraction": 0.5}))


@needs_gpu
def test_a_low_gpu_level_that_no_method_fills_is_a_start_up_error():
    """Unchanged: a gpu.lo nobody defines a move into is refused when the manager is built."""
    kv = _kv({"mode": "policy", "policy": {"name": "none"}, "gpu_lo_fraction": 0.25})
    level_mix_switch.apply_level_mix_config(kv, reset=True)
    with pytest.raises(Exception, match="no behaviour defines a move into it"):
        manager = _dsa_manager(kv_cache_config=kv, cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
        manager.shutdown()


# ---- problem 2: a method that defines no cell runs on main's levels, by configuration alone ---------------------


class _Level0Pages:
    """Known bytes in the level-0 latent pages of requests of a DSA manager (any manager: no reader needed)."""

    def __init__(self, manager, seed):
        self.manager = manager
        self.api = ManagerLevelApi(manager)
        self.latent = manager.get_unique_primary_pool().view(torch.uint8)
        self.generator = torch.Generator().manual_seed(seed)
        self.written = set()

    def write_new_blocks(self, request_id):
        info = self.api.blocks(request_id)
        for block in range(len(info)):
            if (request_id, block) in self.written or int(info.level[block]) != 0:
                continue
            for layer in range(LAYERS):
                self.latent[int(info.slot[block]), layer, 0].view(BLOCK, LATENT).copy_(
                    _random_fp8((BLOCK, LATENT), self.generator)
                )
            self.written.add((request_id, block))

    def snapshot(self, request_id):
        """Per block: (level, the bytes of its level-0 page as a digest, or None below the GPU)."""
        torch.cuda.synchronize()
        info = self.api.blocks(request_id)
        rows = []
        for block in range(len(info)):
            level = int(info.level[block])
            digest = None
            if level == 0:
                data = self.latent[int(info.slot[block])].contiguous().cpu().numpy().tobytes()
                digest = hashlib.sha256(data).hexdigest()[:16]
            rows.append((level, digest, int(info.priority[block]), bool(info.committed[block])))
        return rows


def _pool_statistics(manager):
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    rows = []
    for level in range(len(manager.impl.cache_tier_list)):
        for stats in manager.impl.get_storage_statistics(CacheLevel(level)):
            rows.append((level, int(stats.total), int(stats.free), [int(size) for size in stats.slot_sizes]))
    return rows


def _one_life(manager, method, seed):
    """A request's life on a DSA manager: prefill in two chunks, generation, a suspension and a resume, the
    end. Returns what the levels held after every step."""
    pages = _Level0Pages(manager, seed)
    request = _request(1, list(range(1000, 1000 + 8 * BLOCK)))
    trail = []
    for chunk in (4 * BLOCK, 4 * BLOCK):
        _prefill_pass(manager, method, request, chunk, pages.write_new_blocks)
        trail.append(("chunk", pages.snapshot(1), _pool_statistics(manager)))
    _start_generation(request)
    assert manager.try_allocate_generation(request)
    for _ in range(3):
        _generation_pass(manager, method, request, pages.write_new_blocks)
    trail.append(("generation", pages.snapshot(1), _pool_statistics(manager)))
    manager.suspend_request(request)  # the scheduler suspends it
    trail.append(("suspended", _pool_statistics(manager)))
    assert manager.try_allocate_generation(request)  # and resumes it
    trail.append(("resumed", pages.snapshot(1), _pool_statistics(manager)))
    _generation_pass(manager, method, request, pages.write_new_blocks)
    trail.append(("after", pages.snapshot(1), _pool_statistics(manager)))
    if method is not None:
        method.free_resources(request)
    manager.free_resources(request)
    trail.append(("freed", _pool_statistics(manager)))
    return trail


@needs_gpu
@pytest.mark.parametrize("host_bytes", [0, 64 << 20], ids=["gpu only", "with a host cache"])
def test_a_method_without_a_cell_runs_on_mains_levels_by_configuration_alone(host_bytes, log):
    """``kv_cache_compression_config`` names a method that declares no level and no cell; no ``level_mix``.
    The levels are what the user's host settings give (main's), no gpu.lo is built, the level API is bound on
    the manager, the hooks arrive, and retention calls reach the pages."""
    expected = ["gpu.hi"] + (["host.hi"] if host_bytes else [])
    kv = _kv(host_bytes=host_bytes)
    method = PinFirst()
    manager = _built_by_hand(kv, method)
    try:
        # Main's manager: the switch is off, no level table, no runtime, no codec.
        assert kv.level_mix is None and not level_mix_switch.level_mix_enabled()
        assert manager._level_method is method and manager._level_mix is None and manager._level_mix_mover is None
        assert method.codec_provider is None and [name for name, _ in _levels_of(manager)] == expected
        method.bind_kv_cache_managers(manager)  # main's bind
        assert method.executor_driven and isinstance(method.kv, ManagerLevelApi)
        assert [info.name for info in method.kv.levels()] == expected
        assert isinstance(manager._level_hooks.policies[0], ManagerEvents)
        assert "main's cache tiers: the method declares no low-precision level" in log.text
        pages = _Level0Pages(manager, 20261253)
        request = _request(1, list(range(1000, 1000 + 8 * BLOCK)))
        _prefill_pass(manager, method, request, 8 * BLOCK, pages.write_new_blocks)
        # The hooks arrived: the manager's notes in the scheduler's pass, then the executor's cycle.
        assert method.names() == [
            "on_admission", "on_request_resumed", "on_request_init", "on_generation_step_begin", "on_step_end",
            "on_blocks_committed", "on_context_step_end", "on_generation_step_end",
        ]
        # The retention calls reached the manager: the priorities are on the pages.
        info = method.kv.blocks(request)
        assert method.pages_changed > 0
        assert [int(priority) for priority in info.priority[:8]] == [90, 90] + [10] * 6
        assert all(int(level) == 0 for level in info.level[:8])
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        _generation_pass(manager, method, request, pages.write_new_blocks)
        manager.suspend_request(request)
        assert manager.try_allocate_generation(request)
        assert {"on_request_suspended", "on_locks_released", "on_request_resumed"} <= set(method.names())
        method.free_resources(request)
        manager.free_resources(request)
        assert method.names()[-3:] == ["on_request_finish", "forget_request", "on_locks_released"]
        method.shutdown()
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("host_bytes", [0, 64 << 20], ids=["gpu only", "with a host cache"])
def test_a_method_that_does_nothing_is_nothing_configured(host_bytes):
    """Two DSA managers of the same shape, one with nothing configured, one built with the bare base class as
    its level method (bound and driven by the cycle): the same levels, the same pools, the same bytes in every
    block after every step of a request's life."""
    nothing = _dsa_manager(kv_cache_config=_kv(host_bytes=host_bytes))
    try:
        levels = _levels_of(nothing)
        reference = _one_life(nothing, None, 20261254)
    finally:
        nothing.shutdown()
    method = Bare()
    manager = _built_by_hand(_kv(host_bytes=host_bytes), method)
    try:
        assert _levels_of(manager) == levels
        method.bind_kv_cache_managers(manager)
        assert method.kv is not None
        trail = _one_life(manager, method, 20261254)
        assert method.driver_stats()["executor_passes"] == 6 and method.driver_stats()["executor_free_calls"] == 1
    finally:
        manager.shutdown()
    assert len(trail) == len(reference)
    for step, (got, want) in enumerate(zip(trail, reference)):
        assert got == want, (step, got[0])


@needs_gpu
def test_a_method_without_a_cell_on_the_deepseek_v4_manager():
    """``DeepseekV4CacheManager``, with and without a host cache: the same levels and pools as with nothing
    configured; the method is bound, its hooks arrive and its retention reaches the pages."""
    from test_level_mix_modes import TOKENS, _dsv4_finish_context_step, _dsv4_prefill, _dsv4_request

    for host_bytes in (0, 64 << 20):
        kv_fields = dict(max_tokens=8192, host_bytes=host_bytes, event_buffer_max_size=0)
        nothing = _dsv4_builder(_kv(**kv_fields))
        try:
            levels, pools = _levels_of(nothing), _pool_statistics(nothing)
        finally:
            nothing.shutdown()
        method = PinFirst()
        manager = _built_by_hand(_kv(**kv_fields), method, builder=_dsv4_builder)
        try:
            assert not level_mix_switch.level_mix_enabled() and manager._level_mix is None
            assert _levels_of(manager) == levels and _pool_statistics(manager) == pools
            assert [name for name, _ in levels] == ["gpu.hi"] + (["host.hi"] if host_bytes else [])
            method.bind_kv_cache_managers(manager)
            assert method.kv is not None
            length = 6 * TOKENS
            request = _dsv4_request(1, [1000 + token for token in range(length)])
            _dsv4_prefill(manager, request)
            batch = _context_batch([request])
            method.prepare_resources(batch)
            _dsv4_finish_context_step(manager, request, length)
            method.update_resources(batch)
            torch.cuda.synchronize()
            assert method.names()[:4] == ["on_admission", "on_request_resumed", "on_request_init", "on_generation_step_begin"]
            assert "on_blocks_committed" in method.names() and method.pages_changed > 0
            committed = method.kv.num_committed_blocks(request)
            assert committed >= 5
            # Every page of every layer group has the priority the method gave its block (the sliding-window
            # layer groups keep pages for their newest blocks only), and every page is in level 0.
            with_pages = 0
            for group in method.kv.layer_groups():
                info = method.kv.blocks(request, layer_group=group.index)
                for block in range(committed):
                    if int(info.level[block]) < 0:
                        continue
                    with_pages += 1
                    assert int(info.level[block]) == 0, (group.index, block)
                    assert int(info.priority[block]) == (90 if block < 2 else 10), (group.index, block)
            assert with_pages >= committed
            method.free_resources(request)
            manager.free_resources(request)
            method.shutdown()
        finally:
            manager.shutdown()


# ---- problem 3: a note hook cannot move pages; a decision-point hook can ----------------------------------------


class MovesEverywhere(FirstLastNPolicy):
    """First N / last N that ALSO asks for a move of another running request's blocks from every note hook
    (the verifier's scenario), and reads page information there."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.running = {}
        self.asked = []  # (hook, answers)
        self.read_in_notes = 0

    def _ask(self, hook, about):
        others = [rid for rid in self.running if rid != about and self.kv.is_running(rid)]
        if not others:
            return
        other = others[0]
        info = self.kv.blocks(other)  # reading page information in a note is allowed
        self.read_in_notes += 1
        hot = [block for block in range(len(info)) if int(info.level[block]) == 0 and bool(info.full[block])][:2]
        if not hot:
            return
        answers = self.kv.transfer({other: hot}, GPU_LO)[other]
        queued = self.kv.transfer_queued(GPU_HI, None, 4, GPU_LO)
        self.asked.append((hook, [answer.value for answer in answers], queued))

    def on_step_end(self, requests, step=None, **kwargs):
        for request in requests:
            self.running[request_id_of(request)] = request
        super().on_step_end(requests, step, **kwargs)

    def on_admission(self, request, info, **kwargs):
        self._ask("on_admission", request_id_of(request))
        return True

    def on_request_resumed(self, request, **kwargs):
        self._ask("on_request_resumed", request_id_of(request))
        super().on_request_resumed(request, **kwargs)

    def on_request_suspended(self, request, **kwargs):
        self._ask("on_request_suspended", request_id_of(request))

    def on_locks_released(self, request_id=None, reason="", **kwargs):
        self._ask("on_locks_released", request_id)
        super().on_locks_released(request_id, reason, **kwargs)

    def forget_request(self, request_id):
        self._ask("forget_request", request_id)
        self.running.pop(request_id, None)
        super().forget_request(request_id)


@needs_gpu
def test_a_note_hook_cannot_move_pages_and_a_decision_point_can(log):
    """Two running requests whose kept head and tail are in gpu.hi. One is suspended and resumed (what the
    scheduler does when memory is short), then closed. From every note the method asks for a move of the other
    request's gpu.hi blocks: nothing moves, every block is answered NOT_ALLOWED, and one warning per hook names
    it. The same method's ``on_step_end`` moved its blocks before and moves again afterwards."""
    kv = _kv({"gpu_lo_fraction": 0.5})
    method = MovesEverywhere(FirstLastNLevelConfig(first_n=FIRST_N, last_n=LAST_N))
    manager = _built_by_hand(kv, method)
    try:
        method.bind_kv_cache_managers(manager)
        api = method.kv
        mover = manager._level_mix_mover
        pages = _Pages(manager, 20261255)
        requests = []
        for request_id in (1, 2):
            request = _request(request_id, [10000 * request_id + token for token in range(12 * BLOCK)])
            _prefill_pass(manager, method, request, 12 * BLOCK, pages.write_new_blocks)
            _start_generation(request)
            assert manager.try_allocate_generation(request)
            requests.append(request)
        # The decision point moved: blocks 2..9 of both requests are in gpu.lo.
        kept = ["gpu.hi"] * 2 + ["gpu.lo"] * 8 + ["gpu.hi"] * 2
        assert api.block_levels(requests[0])[:12] == kept and api.block_levels(requests[1])[:12] == kept
        moved_by_steps = mover.pages_moved
        assert moved_by_steps == 16
        # (The admission and the resume of request 2 already asked for a move of request 1's blocks.)
        assert [hook for hook, _answers, _queued in method.asked] == ["on_admission", "on_request_resumed"]
        del method.asked[:]
        method.read_in_notes = 0
        refused_before = api.moves_refused_in_notes
        manager.suspend_request(requests[1])  # on_request_suspended, on_locks_released("suspended")
        assert manager.try_allocate_generation(requests[1])  # on_request_resumed
        method.free_resources(requests[1])
        manager.free_resources(requests[1])  # forget_request, on_locks_released("closed")
        warned = log.text
        hooks = [hook for hook, _answers, _queued in method.asked]
        assert hooks == ["on_request_suspended", "on_locks_released", "on_request_resumed", "forget_request", "on_locks_released"]
        for hook, answers, queued in method.asked:
            assert answers == ["not_allowed", "not_allowed"] and queued == 0, (hook, answers, queued)
        # Nothing moved: request 1 has what it had, and the runtime counted no move.
        assert api.block_levels(requests[0])[:12] == kept and mover.pages_moved == moved_by_steps
        assert method.read_in_notes == len(method.asked)  # page information was read in every note
        assert api.moves_refused_in_notes - refused_before == 2 * len(method.asked)
        pages.check([1], 12)
        # ONE warning per hook over the whole life of the manager, and it names the hook.
        for hook in ("on_admission", "on_request_resumed", "on_request_suspended", "on_locks_released", "forget_request"):
            assert warned.count(f"WARNING Level API: transfer was called from {hook}, which is a note") == 1, hook
        assert warned.count("which is a note") == 5
        assert api._note is None  # the mark is gone when the hook returns
        # A decision-point hook still moves: 64 more tokens push two more blocks of request 1 out of its tail.
        for _ in range(2 * BLOCK):
            _generation_pass(manager, method, requests[0], pages.write_new_blocks)
        assert api.block_levels(requests[0])[:12] == ["gpu.hi"] * 2 + ["gpu.lo"] * 10
        assert mover.pages_moved == moved_by_steps + 2
        pages.check([1], 13)
        method.free_resources(requests[0])
        manager.free_resources(requests[0])
    finally:
        manager.shutdown()


@needs_gpu
def test_no_note_moves_a_page_under_the_real_scheduler():
    """The real scheduler and the real manager, four levels, eight requests that need more than the two GPU
    levels hold: the scheduler suspends requests to make room (its eviction path) and resumes them. The method
    asks for a move from every note; none is served. Its decision points move pages as always, every request
    finishes, and every block holds what was written."""
    count = 8
    budget = 16 * BLOCK
    generated = 48
    kv = KvCacheConfig(
        max_tokens=3072, enable_block_reuse=True, host_cache_size=96 << 20,
        level_mix={"gpu_lo_fraction": 0.5, "host_lo_fraction": 0.5},
    )
    method = MovesEverywhere(FirstLastNLevelConfig(first_n=FIRST_N, last_n=LAST_N))
    manager = _built_by_hand(
        kv, method, provider=_chunked_provider(), max_seq_len=2048, max_batch_size=count, max_num_tokens=budget
    )
    try:
        method.bind_kv_cache_managers(manager)
        mover = manager._level_mix_mover
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo") and manager.can_evict
        pages = _Pages(manager, 20261256)
        scheduler = _scheduler(manager, count, budget)
        lengths = [30 * BLOCK + 7 * index + 5 for index in range(count)]
        requests = [
            _request(index + 1, [100000 * (index + 1) + token for token in range(length)], max_new_tokens=generated)
            for index, length in enumerate(lengths)
        ]
        max_blocks = -(-(max(lengths) + generated + 8) // BLOCK)
        active = list(requests)
        suspended_ever = set()
        iterations = 0
        while active:
            iterations += 1
            assert iterations < 3000, [request.py_request_id for request in active]
            output = scheduler.schedule_request(active, set())  # admission, suspension and resume happen here
            assert not output.failed_requests and not output.recompute_paused_requests
            suspended_ever.update(request.py_request_id for request in output.paused_requests)
            context, generation = list(output.context_requests), list(output.generation_requests)
            batch = _context_batch(context)
            for request in generation:
                batch.generation_requests.append(request)
            method.prepare_resources(batch)
            for request in context + generation:
                pages.write_new_blocks(request.py_request_id)  # the forward
            for request in context:
                request.move_to_next_context_chunk()
            manager.update_context_resources(_context_batch(context))
            for request in context:
                if request.context_remaining_length == 0:
                    _start_generation(request)
            for request in generation:
                request.add_new_token(11, 0)
            manager.update_resources(_generation_batch(generation))
            finished = [
                request for request in generation if request.max_beam_num_tokens - request.prompt_len > generated
            ]
            for request in finished:  # the executor frees finished requests before the step end
                pages.check([request.py_request_id], max_blocks)
                request.state = LlmRequestState.GENERATION_COMPLETE
                method.free_resources(request)
                manager.free_resources(request)
                active.remove(request)
            method.update_resources(batch)
            torch.cuda.synchronize()
        state = mover.state()
        assert suspended_ever, "the levels were never full: the scheduler was not under pressure"
        note_hooks = {hook for hook, _answers, _queued in method.asked}
        assert {"on_request_suspended", "on_locks_released", "on_request_resumed", "on_admission"} <= note_hooks
        for hook, answers, queued in method.asked:
            assert set(answers) == {"not_allowed"} and queued == 0, (hook, answers, queued)
        assert method.kv.moves_refused_in_notes == 2 * len(method.asked) > 0
        # Every page that became low was moved by a decision point of the method (ALGORITHM), encoded once.
        ops = state["migration_op_pages"]
        assert state["pages_moved"] > 0 and ops["ENCODE_LOW"] == state["pages_moved"] and ops["DECODE_LOW"] == 0, ops
        assert state["policy_driver"] == "executor" and state["policy_class"] == "MovesEverywhere"
    finally:
        manager.shutdown()


def test_the_note_hooks_are_the_designs_list():
    """FRAMEWORK chapter 5 (the column "may a page move?"): the manager's four events, the closing of a KV
    cache, the polled pressure note and main's three hooks that are no decision point (``on_request_init``,
    ``on_generation_step_begin``, ``on_request_finish``) are notes; the hooks of the executor's cycle that may
    move blocks are not."""
    assert set(NOTE_HOOKS) == {
        "on_admission", "on_request_resumed", "on_request_suspended", "on_locks_released", "forget_request",
        "on_level_pressure", "on_request_init", "on_generation_step_begin", "on_request_finish",
    }
    for hook in (
        "on_step_end", "on_blocks_committed", "on_context_step_end", "on_generation_step_end", "on_request_last_step"
    ):
        assert hook not in NOTE_HOOKS and hasattr(KvLevelPolicy, hook)
    assert set(NOTE_HOOKS) | {
        "on_step_end", "on_blocks_committed", "on_context_step_end", "on_generation_step_end", "on_request_last_step"
    } == set(HOOKS) | {"on_request_last_step"}

    class Api:
        """The mark of ``ManagerLevelApi`` without a manager."""

        _note = None
        _note_warned = set()
        moves_refused_in_notes = 0
        in_note = ManagerLevelApi.in_note
        _refused_in_note = ManagerLevelApi._refused_in_note

    api = Api()
    assert not api._refused_in_note("transfer")
    with api.in_note("on_request_suspended"):
        assert api._note == "on_request_suspended" and api._refused_in_note("transfer")
        with api.in_note("on_locks_released"):  # nested notes restore the outer one
            assert api._refused_in_note("transfer_queued")
        assert api._note == "on_request_suspended"
    assert api._note is None and not api._refused_in_note("transfer") and api.moves_refused_in_notes == 2


# ---- problems 5 and 6: one StepInfo / PressureEvent; the delivery record of a request's life --------------------


def test_one_step_info_and_one_pressure_event():
    assert level_policy.StepInfo is level_method.StepInfo is policy_base.StepInfo
    assert level_policy.PressureEvent is level_method.PressureEvent is policy_base.PressureEvent
    fields = lambda cls: [field.name for field in __import__("dataclasses").fields(cls)]  # noqa: E731
    assert fields(StepInfo) == ["index", "scheduled_batch", "kind", "attn_metadata"]
    assert fields(PressureEvent) == ["moved", "dropped", "returned", "exact"]
    batch = _context_batch([])
    assert level_method.step_kind(batch) == "generation"  # an empty pass has no prefill chunk
    assert StepInfo(3, batch).index == 3 and StepInfo(index=1, kind="context").scheduled_batch is None


@needs_gpu
def test_a_method_driven_either_way_receives_the_same_step_fields():
    """The executor's cycle and the manager's own driver (today's spelling) hand ``on_step_end`` the same
    class with the same fields."""

    class Steps(KvLevelPolicy):
        def __init__(self, config):
            super().__init__(config)
            self.steps = []

        def on_step_end(self, requests, step=None, **kwargs):
            self.steps.append(step)

    seen = {}
    for driver in ("executor", "manager"):
        kv = _kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5}, host_bytes=64 << 20)
        level_mix_switch.apply_level_mix_config(kv, reset=True)
        manager = _dsa_manager(kv_cache_config=kv, cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
        try:
            method = Steps(NoLevelPolicyConfig())
            method.executor_driven = driver == "executor"
            method.bind_kv_cache_managers(manager)
            assert method.executor_driven == (driver == "executor")
            cycle = method if driver == "executor" else None
            request = _request(1, list(range(1000, 1000 + 4 * BLOCK)))
            _prefill_pass(manager, cycle, request, 4 * BLOCK)
            _start_generation(request)
            assert manager.try_allocate_generation(request)
            _generation_pass(manager, cycle, request)
            seen[driver] = method.steps
            if cycle is not None:
                cycle.free_resources(request)
            manager.free_resources(request)
        finally:
            manager.shutdown()
    for driver, steps in seen.items():
        assert [type(step) for step in steps] == [StepInfo, StepInfo], driver
        assert [step.kind for step in steps] == ["context", "generation"], driver
        assert [step.index for step in steps] == [1, 2], driver
        context, generation = steps
        assert [r.py_request_id for r in context.scheduled_batch.context_requests] == [1], driver
        assert not context.scheduled_batch.generation_requests, driver
        assert [r.py_request_id for r in generation.scheduled_batch.generation_requests] == [1], driver
        assert not generation.scheduled_batch.context_requests, driver
        assert context.attn_metadata is None, driver
    # The one difference is stated in the class: main's cycle hands a compression manager no attention metadata.
    assert seen["executor"][1].attn_metadata is None and seen["manager"][1].attn_metadata is not None


@needs_gpu
def test_the_delivery_record_of_one_requests_life():
    """What a method is told about one request, in order, with what each hook receives: admission and the
    first pass, a second prefill chunk, generation, a suspension and a resume, the end. A request that was
    never admitted (the executor's warm-up requests) is closed without a word; a finished request is forgotten
    once."""
    kv = _kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5}, host_bytes=64 << 20)
    level_mix_switch.apply_level_mix_config(kv, reset=True)
    manager = _dsa_manager(kv_cache_config=kv, cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    try:
        method = Recording(NoLevelPolicyConfig())
        method.executor_driven = True
        method.bind_kv_cache_managers(manager)
        # A warm-up request of the executor: a dummy request, prefilled and freed. The method hears nothing.
        warm_up = _request(900, list(range(5000, 5000 + 2 * BLOCK)))
        warm_up.is_dummy_request = True
        _prefill_chunk(manager, warm_up, 2 * BLOCK)
        warm_up.move_to_next_context_chunk()
        manager.update_context_resources(_context_batch([warm_up]))
        manager.free_resources(warm_up)
        assert method.calls == []

        request = _request(1, list(range(1000, 1000 + 8 * BLOCK)))
        marks = {}

        def mark(name):
            marks[name] = len(method.calls)

        mark("scheduler: first chunk")
        _prefill_chunk(manager, request, 4 * BLOCK)
        batch = _context_batch([request])
        mark("prepare_resources: first chunk")
        method.prepare_resources(batch)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        mark("update_resources: first chunk")
        method.update_resources(batch)
        mark("scheduler: second chunk")
        _prefill_chunk(manager, request, 4 * BLOCK)
        batch = _context_batch([request])
        mark("prepare_resources: second chunk")
        method.prepare_resources(batch)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        mark("update_resources: second chunk")
        method.update_resources(batch)
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        batch = _generation_batch([request])
        mark("prepare_resources: generation")
        method.prepare_resources(batch)
        assert manager.try_allocate_generation(request)
        request.add_new_token(9, 0)
        manager.update_resources(batch, SimpleNamespace())
        mark("update_resources: generation")
        method.update_resources(batch, SimpleNamespace())
        mark("scheduler: suspension")
        manager.suspend_request(request)
        mark("scheduler: resume")
        assert manager.try_allocate_generation(request)
        mark("free_resources of the executor")
        method.free_resources(request)
        mark("the manager closes the KV cache")
        manager.free_resources(request)
        mark("end")
        names = list(marks)
        record = {
            name: method.calls[marks[name] : marks[names[index + 1]]] for index, name in enumerate(names[:-1])
        }
        one, batch_of_one = ("request", 1), ("batch", [1])
        assert record == {
            # The manager's notes come first: a method hears of a request in on_admission, before main's
            # on_request_init. Both receive the request object.
            "scheduler: first chunk": [("on_admission", one), ("on_request_resumed", one)],
            "prepare_resources: first chunk": [("on_request_init", one), ("on_generation_step_begin", batch_of_one)],
            "update_resources: first chunk": [
                ("on_step_end", ("requests", [1])),
                ("on_blocks_committed", one),
                ("on_generation_step_end", batch_of_one),
            ],
            "scheduler: second chunk": [],
            "prepare_resources: second chunk": [("on_generation_step_begin", batch_of_one)],
            "update_resources: second chunk": [
                ("on_step_end", ("requests", [1])),
                ("on_blocks_committed", one),
                ("on_context_step_end", ("requests", [1])),
                ("on_generation_step_end", batch_of_one),
            ],
            "prepare_resources: generation": [("on_generation_step_begin", batch_of_one)],
            "update_resources: generation": [
                ("on_step_end", ("requests", [1])),
                ("on_generation_step_end", batch_of_one),
            ],
            "scheduler: suspension": [("on_request_suspended", one), ("on_locks_released", ("id", 1, "suspended"))],
            # The request object, as on_request_suspended gets it.
            "scheduler: resume": [("on_request_resumed", one)],
            # Main's hook; the request is NOT forgotten here ...
            "free_resources of the executor": [("on_request_finish", one)],
            # ... but once, when the manager closes its KV cache.
            "the manager closes the KV cache": [("forget_request", ("id", 1)), ("on_locks_released", ("id", 1, "closed"))],
        }
        assert method.names().count("forget_request") == 1
        # A first chunk the scheduler gives back: the KV cache is closed without a finished request. The
        # method was told about the request, so it is told to forget it, once.
        del method.calls[:]
        given_back = _request(2, list(range(3000, 3000 + 4 * BLOCK)))
        _prefill_chunk(manager, given_back, 4 * BLOCK)
        manager.free_resources(given_back)
        assert method.calls == [
            ("on_admission", ("request", 2)),
            ("on_request_resumed", ("request", 2)),
            ("forget_request", ("id", 2)),
            ("on_locks_released", ("id", 2, "closed")),
        ]
        method.shutdown()
    finally:
        manager.shutdown()


# ---- problem 7: a method supplies its own codec through main's protocol -----------------------------------------


class _CountingProvider(codec.LevelMixRecordCodecProvider):
    """A codec provider (main's protocol on an object of its own) that counts how often it is asked."""

    def __init__(self):
        super().__init__()
        self.asked = 0

    def create_cold_page_codec(self, *args, **kwargs):
        self.asked += 1
        return super().create_cold_page_codec(*args, **kwargs)


@needs_gpu
def test_a_method_can_supply_its_own_codec_the_way_mains_pattern_does():
    """Main's protocol: the provider handed to the KV cache manager is asked ``create_cold_page_codec`` once
    per native manager. A level method IS that object, so the manager asks the method. A method that returns a
    codec object supplies the codec (its own wins); a method that returns nothing gets the model family's."""

    class ReturnsItsOwn(Recording):
        """Declares no level; on a cold-page layout it supplies the codec of the low-precision levels."""

        def __init__(self):
            super().__init__()
            self.asked = 0
            self.own = _CountingProvider()  # a separate object: it references neither the method nor a manager

        def create_cold_page_codec(self, cache_config, **kwargs):
            self.asked += 1
            return self.own.create_cold_page_codec(cache_config, **kwargs)

    class ReturnsNothing(Recording):
        def __init__(self):
            super().__init__()
            self.asked = 0

        def create_cold_page_codec(self, cache_config, **kwargs):
            self.asked += 1
            return super().create_cold_page_codec(cache_config, **kwargs)  # the default body: None

    cold_page = {"mode": "cold_page"}  # the engineering spelling of a layout no method has to fill
    for method_class in (ReturnsItsOwn, ReturnsNothing):
        method = method_class()
        family = _CountingProvider()
        manager = _built_by_hand(_kv(dict(cold_page), host_bytes=64 << 20), method, provider=family)
        try:
            assert method.codec_provider is family  # the builder gave it the family's provider
            assert [name for name, _ in _levels_of(manager)] == ["gpu.hi", "host.lo"]
            assert method.asked >= 1, "the manager never asked the method's own create_cold_page_codec"
            if method_class is ReturnsItsOwn:
                # The codec object the method returned is the one the manager took: the family's provider
                # was never asked for one.
                assert method.own.asked == method.asked and family.asked == 0
            else:
                assert family.asked == method.asked
        finally:
            manager.shutdown()


@needs_gpu
def test_a_method_that_brings_its_own_codec_provider_keeps_it():
    """The other way to supply a codec: the method sets ``codec_provider`` in its constructor. The builder
    keeps it (it sets the family's only when the method has none), the manager asks it, and with a low GPU
    level the family's reader is attached to it: blocks move through it and are read back right."""

    class BringsItsOwn(FirstLastNPolicy):
        def __init__(self, config):
            super().__init__(config)
            self.codec_provider = _CountingProvider()

    method = BringsItsOwn(FirstLastNLevelConfig(first_n=FIRST_N, last_n=LAST_N))
    own = method.codec_provider
    family = _CountingProvider()
    manager = _built_by_hand(_kv({"gpu_lo_fraction": 0.5}), method, provider=family)
    try:
        assert method.codec_provider is own and own.asked >= 1 and family.asked == 0
        method.bind_kv_cache_managers(manager)
        pages = _Pages(manager, 20261257)
        request = _request(1, list(range(1000, 1000 + 12 * BLOCK)))
        _prefill_pass(manager, method, request, 12 * BLOCK, pages.write_new_blocks)
        assert method.kv.block_levels(request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 8 + ["gpu.hi"] * 2
        pages.check([1], 12)
        assert manager._level_mix_mover.state()["migration_op_pages"]["ENCODE_LOW"] == 8
        method.free_resources(request)
        manager.free_resources(request)
    finally:
        manager.shutdown()
    # The executor's builder: a provider the method carries is kept, the family's fills an empty one.
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=FirstLastNLevelConfig(), attn_backend="TRTLLM")
    creator._model_engine = _engine()
    creator._cold_page_codec_provider = family
    creator._cold_page_codec_provider_built = True
    creator._level_mix_effective = None
    level_mix_switch.apply_level_mix_config(_kv(), reset=True, method=FirstLastNPolicy(FirstLastNLevelConfig()))
    assert level_mix_switch.level_mix_enabled()
    assert creator._create_kv_cache_compression_manager(_kv()).codec_provider is family
    brought = BringsItsOwn(FirstLastNLevelConfig())
    original = util_mod.create_kv_cache_compression_manager
    util_mod.create_kv_cache_compression_manager = lambda *args, **kwargs: brought
    try:
        built = creator._create_kv_cache_compression_manager(_kv())
    finally:
        util_mod.create_kv_cache_compression_manager = original
    assert built is brought and built.codec_provider is not family


# ---- problem 11: the start-up output names the real method class -------------------------------------------------


@needs_gpu
def test_the_start_up_record_names_the_method_and_its_driver(log):
    if True:
        _, method, manager = _built(_kv(), {"algorithm": "age_out", "max_age_steps": 4})
        try:
            record = manager._level_mix_rules["transition_matrix"]
            # Written when the manager is built, before main's bind: the class is the method's, not the base.
            assert record["policy_classes"] == ["AgeOutPolicy"] and record["policy_driver"] == "executor"
            undelivered = " ".join(record["undelivered_decision_points"])
            assert "on_context_step_end" not in undelivered and "on_generation_step_begin" not in undelivered
            assert manager._level_mix_rules["configuration"] == {
                "kv_cache_compression_config": {"algorithm": "age_out", "max_age_steps": 4},
                "level_method_class": "AgeOutPolicy",
                "level_mix": None,
            }
            method.bind_kv_cache_managers(manager)
        finally:
            manager.shutdown()
    started = log.text
    assert "the none policy" not in started
    assert (
        "the level method 'age_out' (AgeOutPolicy) moves blocks to level 1; the executor's resource cycle drives it"
        in started
    )
    assert "Level-mix: on (kv_cache_compression_config.algorithm='age_out'" in started
    assert "Level method 'age_out' (AgeOutPolicy) is the executor's KV-cache compression manager" in started
    assert "Delivered by the executor's resource cycle: on_request_init, on_generation_step_begin" in started
    # Today's spelling keeps its record: the runtime's own policy, driven by the manager.
    kv = _kv({"mode": "first_last_n", "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}})
    level_mix_switch.apply_level_mix_config(kv, reset=True)
    manager = _dsa_manager(kv_cache_config=kv, cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    try:
        record = manager._level_mix_rules["transition_matrix"]
        assert record["policy_classes"] == ["FirstLastNPolicy"] and record["policy_driver"] == "manager"
        assert "on_context_step_end / on_generation_step_begin" in record["undelivered_decision_points"]
        assert manager._level_mix_rules["configuration"]["kv_cache_compression_config"] is None
    finally:
        manager.shutdown()


# ---- problem 9: a level method is not "KV cache compression is on" for a shared draft KV cache -------------------


def test_a_level_method_does_not_count_as_kv_cache_compression_for_a_shared_draft_kv_cache():
    """The executor's two questions "is KV cache compression on" (whether target and draft layers may share
    one KV cache manager): main's own algorithms answer yes, as on main; a level method answers what the same
    method answers when its layout is written in ``kv_cache_config.level_mix`` (no compression config): no."""
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

    def creator(compression):
        made = object.__new__(util_mod.KvCacheCreator)
        made._llm_args = SimpleNamespace(attn_backend="TRTLLM", kv_cache_compression_config=compression)
        made._mapping = SimpleNamespace(pp_size=1, cp_size=1)
        made._kv_cache_config = SimpleNamespace(mixed_precision_kv=None)
        return made

    assert creator(None)._parallelism_or_kv_format_blocker() is None
    assert not creator(None)._kv_cache_compression_changes_kv_layout()
    for config in (FirstLastNLevelConfig(), _NoCellConfig()):
        assert creator(config)._parallelism_or_kv_format_blocker() is None
        assert not creator(config)._kv_cache_compression_changes_kv_layout()
    main = creator(ColdPageQuantizationCompressionConfig())
    assert main._kv_cache_compression_changes_kv_layout()
    assert main._parallelism_or_kv_format_blocker() == "KV cache compression is enabled"
