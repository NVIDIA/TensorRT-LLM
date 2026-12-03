# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The old configurations of main run as level methods (``pyexecutor/kv_cache/level_mix_old_configs.py``).

- ``kv_cache_config.dtype: mixed_nvfp4_<high>`` (main's mixed-precision KV), written exactly as before, builds
  the SAME manager as ``kv_cache_compression_config: {algorithm: first_last_n}`` with the same N: the same
  levels and shares, the same transition matrix, the same hooks, and it moves the same pages for the same
  scripted request. Nothing of main's two-pool machinery is built, and every block exists once.
- ``kv_cache_compression_config: {algorithm: quantization_for_cold_page}`` (main's cold-page compression),
  configured alone, runs as the cold-page method with MAIN'S codec object on every family: every page that
  leaves the GPU holds the bytes main's own path writes (a digest of each page, old path against level path),
  the pages come back equal, the pressure counters are equal.
- The engineering switch ``TRTLLM_KV_OLD_CONFIG_PATH=main`` keeps main's own code, for comparison.
- A deployment the level path does not serve keeps main's own code and says so once; nothing is refused.

The real-manager tests play the executor's builder by hand, as ``test_level_method_interface.py`` does
(``_built``): validated arguments, ``KvCacheCreator._declared_level_method``, the export of the derived layout,
the family's codec provider on the method object, the manager built with the object as its codec provider.
"""

import ctypes
import hashlib
import json
import os
from types import SimpleNamespace

import pytest
import torch
from test_level_method_interface import (
    _args,
    _built,
    _dsv4_builder,
    _engine,
    _layout_of,
    _levels_of,
    _run_first_last_n,
)
from test_level_mix_capacity import BLOCK, LAYERS, _dsa_manager, _options

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import FirstLastNPolicy, ManagerLevelApi
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_old_configs as old_configs
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
N = 64
NEW_SPELLING = {"algorithm": "first_last_n", "first_n": N, "last_n": N}


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variables and gives back what a configuration exported."""
    for name in (
        ENV,
        old_configs.OLD_CONFIG_PATH_ENV,
        wiring.LOW_FRACTION_ENV,
        wiring.TRACE_ENV,
        wiring.SHORT_SEQ_MHA_ENV,
        wiring.CHECK_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


class _Log:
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


def _record(name, data):
    """Keep what a test saw as a file, when the level-mix project's launcher runs it (``OUT_NAME`` is its run
    name and the project's scratch directory exists); nothing otherwise."""
    root = "/home/scratch.tianruih_coreai/level-mix-20261201/notes/scratch/uni/out"
    run = os.environ.get("OUT_NAME", "")
    if not run or not os.path.isdir(root):
        return
    os.makedirs(os.path.join(root, run), exist_ok=True)
    with open(os.path.join(root, run, name + ".json"), "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, default=str)


def _mixed_kv(high="fp8", max_tokens=16384, host_bytes=0, level_mix=None, **fields):
    """Main's mixed-precision KV, as a user writes it today."""
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        use_kv_cache_manager_v2=True,
        dtype=f"mixed_nvfp4_{high}",
        mixed_precision_first_n=N,
        mixed_precision_last_n=N,
        level_mix=level_mix,
        **fields,
    )


def _fp8_kv(max_tokens=16384, host_bytes=0, level_mix=None, dtype="fp8", **fields):
    """The same deployment in the new spelling: the KV cache in the high dtype; the method is named separately."""
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens,
        host_cache_size=host_bytes,
        use_kv_cache_manager_v2=True,
        dtype=dtype,
        level_mix=level_mix,
        **fields,
    )


def _hooks_of(manager):
    """Which hooks the manager delivers to which method: the class, how it is driven, the hooks' names."""
    summary = manager._level_mix_rules["transition_matrix"]
    return {
        "method_class": type(manager._level_method).__name__ if manager._level_method is not None else None,
        "policy_classes": summary["policy_classes"],
        "policy_driver": summary["policy_driver"],
        "undelivered_decision_points": summary["undelivered_decision_points"],
    }


def _shares_of(manager):
    return [(row["level"], row["share"], row["source"], row["bytes"]) for row in manager._level_mix_rules["shares"]]


# ---- S1: main's mixed-precision dtype runs as the single-copy first N / last N method ---------------------------


def test_the_route_of_the_old_dtype_is_decided_before_any_manager_exists(monkeypatch):
    """No GPU: the old dtype alone names the first N / last N method with the window of the old fields; the
    engineering switch and a deployment the level path does not serve keep main's own code, with the reason."""
    kv = _mixed_kv()
    decided = old_configs.route(_args(kv), _engine().model.model_config)
    assert decided.kind == old_configs.MIXED_DTYPE and decided.level_path and decided.reasons == ()
    assert decided.method_config.model_dump() == NEW_SPELLING
    assert decided.configuration == "kv_cache_config.dtype='mixed_nvfp4_fp8'"
    # The loader builds the model with the mixed dtype's own answer unless a sparse family runs the level path.
    assert old_configs.loader_kv_dtype(_args(kv), _engine().model.model_config) == "mixed_nvfp4_fp8"
    sparse = SimpleNamespace(sparse_attention_config=SimpleNamespace(algorithm="dsa"), quant_config=None)
    if torch.cuda.is_available() and is_sm_100f():
        assert old_configs.loader_kv_dtype(_args(kv), sparse) == "fp8"
        assert old_configs.route(_args(kv), sparse).decided_at_load
    # The user's object is what it was.
    assert kv.dtype == "mixed_nvfp4_fp8" and kv.level_mix is None and _args(kv).kv_cache_compression_config is None

    # The engineering switch: main's own code.
    monkeypatch.setenv(old_configs.OLD_CONFIG_PATH_ENV, "main")
    decided = old_configs.route(_args(kv), _engine().model.model_config)
    assert not decided.level_path and "TRTLLM_KV_OLD_CONFIG_PATH=main" in decided.reasons[0]
    assert old_configs.loader_kv_dtype(_args(kv), sparse) == "mixed_nvfp4_fp8"
    assert util_mod.KvCacheCreator._declared_level_method(_args(kv), _engine(), kv) is None
    monkeypatch.delenv(old_configs.OLD_CONFIG_PATH_ENV)

    # What the level path does not serve keeps main's own code; each with its sentence, none an error.
    kept = {
        "pool_ratio": dict(pool_ratio=[0.9, 0.1]),
        "mixed_precision_reuse": dict(mixed_precision_reuse="strict"),
        "enable_block_reuse": dict(enable_block_reuse=False),
        "enable_kv_pool_rebalance": dict(enable_kv_pool_rebalance=True),
    }
    for word, fields in kept.items():
        decided = old_configs.route(_args(_mixed_kv(**fields)), _engine().model.model_config)
        assert not decided.level_path and any(word in reason for reason in decided.reasons), (word, decided)
    high = old_configs.route(_args(_mixed_kv(high="bfloat16")), sparse)
    assert not high.level_path and any("high dtype is bfloat16" in reason for reason in high.reasons)
    # Nothing configured, or a level method: no old configuration.
    assert old_configs.route(_args(_fp8_kv()), None) is None
    assert old_configs.route(_args(_fp8_kv(), NEW_SPELLING), None) is None


@needs_gpu
def test_the_old_dtype_and_the_new_spelling_build_the_same_dsa_manager(log):
    """GLM-5.2's manager class (``DSACacheManagerV2``, FP8 level 0): the old dtype alone and
    ``kv_cache_compression_config: first_last_n`` with the same N build the same levels, shares, matrix and
    hooks, and move the same pages for the same scripted request. Nothing of the two-pool machinery exists."""
    seen = {}
    for name, (kv, compression) in {
        "old": (_mixed_kv(), None),
        "new": (_fp8_kv(), dict(NEW_SPELLING)),
    }.items():
        log.clear()
        _, method, manager = _built(kv, compression)
        started = log.text
        try:
            assert isinstance(method, FirstLastNPolicy) and manager._level_method is method
            assert old_configs.old_configuration(method) == ("mixed_dtype" if name == "old" else "")
            # Main's two-pool machinery: nothing of it.
            assert manager.mixed_precision_high_layers == {} and manager.mixed_precision_low_dtype is None
            assert manager.mixed_precision_reuse == "strict" and (manager.first_n, manager.last_n) == (0, 0)
            assert manager.dtype == DataType.FP8
            assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "gpu.lo"]
            assert (method.first_n, method.last_n) == (N, N)
            shares = _shares_of(manager)
            assert [row[2] for row in shares] == ["default of first_last_n"] * 2, shares
            # The start-up log: each level's share and where it comes from, the longest request, and what
            # the two GPU levels hold together.
            assert "Level-mix share: gpu.hi" in started and "Level-mix share: gpu.lo" in started
            assert "): default of first_last_n" in started
            assert "First N / last N: default share of gpu.lo" in started
            assert "the longest request the configuration allows (max_seq_len = 2048 tokens)" in started
            assert "Level-mix shares: the longest request (prompt and generated tokens) is" in started
            assert "gpu.hi and gpu.lo together hold" in started
            record = manager._level_mix_rules["configuration"]
            assert record["level_method_class"] == "FirstLastNPolicy"
            assert record.get("old_configuration") == ("mixed_dtype" if name == "old" else None)
            # The user's object is what it was.
            assert kv.level_mix is None and kv.dtype == ("mixed_nvfp4_fp8" if name == "old" else "fp8")
            seen[name] = (
                _layout_of(manager),
                shares,
                _hooks_of(manager),
                *_run_first_last_n(manager, method, 20261202),
                int(manager.max_seq_len),
            )
        finally:
            manager.shutdown()
    old, new = seen["old"], seen["new"]
    _record(
        "s1-dsa-old-and-new",
        {
            name: dict(levels=value[0]["levels"], window=value[0]["window"], shares=value[1], hooks=value[2],
                       block_levels_at_the_end=value[3][-1], counters=value[4], longest_request=value[5],
                       matrix=value[0]["matrix"]["table"])
            for name, value in seen.items()
        },
    )
    assert old[0] == new[0]  # levels with their bytes, the transition matrix, the window
    assert old[1] == new[1]  # shares
    assert old[2] == new[2]  # hooks
    assert old[3] == new[3]  # the level of every block after each pass
    assert old[4] == new[4] and old[4]["pages_moved"] > 0 and old[4]["policy"] == "first_last_n"
    assert old[5] == new[5]  # the longest request
    # The only cell between the two GPU levels is the method's algorithm cell.
    entries = old[0]["matrix"]["entries"]
    assert entries["gpu.hi->gpu.lo"]["kind"] == "algorithm", entries
    assert entries["gpu.lo->gpu.hi"]["kind"] not in ("pressure", "both", "page_pressure"), entries


@needs_gpu
def test_the_engineering_switch_keeps_mains_two_pool_manager(monkeypatch):
    """``TRTLLM_KV_OLD_CONFIG_PATH=main``: the builder hands no method over, and the manager built from the old
    dtype is main's (its own pool in NVFP4 on this family, a high layer per layer, no level table)."""
    monkeypatch.setenv(old_configs.OLD_CONFIG_PATH_ENV, "main")
    kv = _mixed_kv()
    method = util_mod.KvCacheCreator._declared_level_method(_args(kv), _engine(), kv)
    assert method is None
    level_mix_switch.apply_level_mix_config(kv, reset=True, method=method)
    assert not level_mix_switch.level_mix_enabled()
    manager = _dsa_manager(kv_cache_config=kv, dtype=DataType.NVFP4)
    try:
        assert manager._level_method is None and manager._level_mix is None
        assert len(manager.mixed_precision_high_layers) == LAYERS
        assert manager.mixed_precision_low_dtype == DataType.NVFP4 and (manager.first_n, manager.last_n) == (N, N)
        assert not manager.impl.has_level_table
    finally:
        manager.shutdown()


@needs_gpu
def test_a_manager_built_directly_from_the_old_dtype_is_mains(log):
    """A manager never decides the route: built with the old dtype and no method object (what main's own tests
    do), it builds main's two-pool machinery, with the switch of the levels off."""
    kv = _mixed_kv()
    manager = _dsa_manager(kv_cache_config=kv, dtype=DataType.NVFP4)
    try:
        assert len(manager.mixed_precision_high_layers) == LAYERS and manager._level_mix is None
        assert not level_mix_switch.level_mix_enabled()
    finally:
        manager.shutdown()


@needs_gpu
def test_the_users_shares_override_the_default_of_the_old_dtype(log):
    """``kv_cache_config.level_mix`` next to the old dtype holds shares only, and they pin the split."""
    kv = _mixed_kv(level_mix={"gpu_lo_fraction": 0.5})
    _, method, manager = _built(kv, None)
    try:
        shares = {row[0]: (row[1], row[2]) for row in _shares_of(manager)}
        assert shares["gpu.lo"] == (0.5, "given") and shares["gpu.hi"][0] == pytest.approx(0.5)
        assert kv.level_mix.model_dump(exclude_unset=True) == {"gpu_lo_fraction": 0.5}
    finally:
        manager.shutdown()
    # A mode next to the old dtype stays refused by main's own validation of the two fields.
    with pytest.raises(ValueError, match="cannot be combined with dtype='mixed_nvfp4_fp8'"):
        _mixed_kv(level_mix={"mode": "first_last_n"})


# ---- S1 through the builder's own functions: both target families and dense families ----------------------------


def _model_engine(model_type="plain", **fields):
    """What main's codec factory reads of a model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(
            model_config=SimpleNamespace(
                pretrained_config=SimpleNamespace(model_type=model_type, architectures=[], **fields),
                quant_config=None,
            )
        ),
    )


def _creator(args, manager_cls, kv_dtype, engine, **facts_fields):
    """``KvCacheCreator`` as far as it decides the route of an old configuration, the levels, and builds the
    compression manager: its own functions, in the order of its ``__init__`` (what needs a whole model engine
    is given here: the deployment facts)."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts

    kv_cache_config = args.kv_cache_config
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = args
    creator._model_engine = engine
    creator._kv_cache_config = kv_cache_config
    creator._kv_cache_manager_cls = manager_cls
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    creator._level_mix_effective = None
    creator._old_config_route = creator._old_configuration_route(args, engine)
    creator._level_method_declarations = creator._declared_level_method(
        args, engine, kv_cache_config, creator._old_config_route
    )
    level_mix_switch.apply_level_mix_config(
        kv_cache_config, reset=True, method=creator._level_method_declarations
    )
    if level_mix_switch.level_mix_enabled():
        facts = LevelMixFacts(
            kv_cache_config=kv_cache_config,
            kv_dtype=kv_dtype,
            attn_backend="TRTLLM",
            compression_config=creator._method_config(),
            **facts_fields,
        )
        creator._level_mix_effective = creator._export_effective_for(facts)
    if creator._old_config_route is not None:
        creator._settle_old_configuration()
    return creator


def _mixed_families():
    from test_level_mix_config import _dsv4_manager
    from test_level_mix_families import _build_dense, _build_dsa

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    def build_dsv4(kv_cache_config, provider, dtype=DataType.FP8, **_):
        return _dsv4_manager(kv_cache_config, provider)

    # name -> (builder, manager class, level-0 dtype, the old dtype's high type, the new spelling's dtype)
    return {
        "dsa_fp8": (_build_dsa, DSACacheManagerV2, DataType.FP8, "fp8", "fp8"),
        "dsv4_fp8": (build_dsv4, DeepseekV4CacheManager, DataType.FP8, "fp8", "fp8"),
        "dense_fp8": (_build_dense, KVCacheManagerV2, DataType.FP8, "fp8", "fp8"),
        "dense_bf16": (_build_dense, KVCacheManagerV2, DataType.BF16, "bfloat16", "auto"),
    }


def _build_mixed(family, spelling, builder_options=None, facts_fields=None, **kv_fields):
    """One manager of ``family`` from the old dtype alone (``spelling == "old"``) or from the new spelling of
    the same deployment, through the builder's own functions. Returns ``(manager or None, built, creator)``;
    the manager is None when ``build`` is False in ``builder_options``."""
    builder, cls, dtype, high, plain = _mixed_families()[family]
    kv_fields.setdefault("max_tokens", 8192)
    if spelling == "old":
        kv, compression = _mixed_kv(high=high, **kv_fields), None
    else:
        kv, compression = _fp8_kv(dtype=plain, **kv_fields), dict(NEW_SPELLING)
    creator = _creator(_args(kv, compression), cls, dtype, _model_engine(), **(facts_fields or {}))
    built = creator._create_kv_cache_compression_manager(kv)
    manager = builder(kv, built, dtype=dtype, **(builder_options or {}))
    if getattr(type(built), "is_level_method", False):
        built.bind_kv_cache_managers(manager)
    return manager, built, creator


def _move_pages(family, manager, method):
    """The same scripted request for every spelling: a prompt of several blocks is prefilled and committed,
    and the method's step end runs. Returns the level of every block and the pages the runtime moved."""
    from test_level_mix_capacity import _context_batch, _prefill_chunk, _request

    api = ManagerLevelApi(manager)
    if family.startswith("dsv4"):
        from test_level_mix_modes import TOKENS, _dsv4_finish_context_step, _dsv4_prefill, _dsv4_request

        length = 6 * TOKENS
        request = _dsv4_request(1, [1000 + token for token in range(length)])
        _dsv4_prefill(manager, request)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        _dsv4_finish_context_step(manager, request, length)
        for _ in range(4):
            method.update_resources(batch)
            torch.cuda.synchronize()
    else:
        length = 12 * int(manager.tokens_per_block)
        request = _request(1, [1000 + token for token in range(length)])
        _prefill_chunk(manager, request, request.prompt_len)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        method.update_resources(batch)
        torch.cuda.synchronize()
    levels = list(api.block_levels(request))
    state = manager._level_mix_mover.state()
    moved = {key: state[key] for key in ("pages_moved", "migration_op_pages", "device_level_moves", "policy")}
    method.free_resources(request)
    manager.free_resources(request)
    return levels, moved


@needs_gpu
@pytest.mark.parametrize("family", ["dsa_fp8", "dsv4_fp8", "dense_fp8", "dense_bf16"])
def test_the_old_dtype_alone_builds_the_manager_of_the_new_spelling(family, log):
    """GLM-5.2's class, DeepSeek-V4's class and the dense base class (FP8 and BF16 level 0), built by the
    builder's own functions: the old dtype alone and ``first_last_n`` with the same N give the same levels,
    shares, matrix and hooks, the same reader, and the same pages move for the same request."""
    seen = {}
    for spelling in ("old", "new"):
        log.clear()
        manager, method, creator = _build_mixed(family, spelling)
        started = log.text
        try:
            decided = creator._old_config_route
            assert isinstance(method, FirstLastNPolicy) and manager._level_method is method
            if spelling == "old":
                assert decided.level_path and old_configs.old_configuration(method) == "mixed_dtype"
                assert "runs as a level method (first_last_n, first 64, last 64)" in started
                assert manager._level_mix.label.startswith("kv_cache_config.dtype='mixed_nvfp4_")
            else:
                assert decided is None and old_configs.old_configuration(method) == ""
            assert manager.mixed_precision_high_layers == {} and manager.mixed_precision_low_dtype is None
            reader = manager._level_mix_mover.reader
            assert reader is not None  # the family reads its low GPU level
            assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "gpu.lo"]
            entries = manager._level_mix_rules["transition_matrix"]["entries"]
            assert entries["gpu.hi->gpu.lo"]["kind"] == "algorithm", entries
            assert "default of first_last_n" in started and "gpu.hi and gpu.lo together hold" in started
            levels, moved = _move_pages(family, manager, method)
            assert levels[0] == "gpu.hi" and levels[-1] == "gpu.hi" and "gpu.lo" in levels, levels
            assert moved["pages_moved"] > 0
            layout = _layout_of(manager)
            # The window is the method's; the switch's own label differs by design (what the user wrote).
            seen[spelling] = dict(
                levels=layout["levels"],
                matrix=layout["matrix"],
                window=layout["window"],
                shares=_shares_of(manager),
                hooks=_hooks_of(manager),
                reader=(type(reader).__name__, getattr(reader, "kind", None)),
                low_format=manager._level_plan.low_format,
                codec_provider=type(method.codec_provider).__name__,
                block_levels=levels,
                moved=moved,
                longest_request=int(manager.max_seq_len),
            )
        finally:
            manager.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)
    _record(f"s1-{family}-old-and-new", {k: {**v, "matrix": v["matrix"]["table"]} for k, v in seen.items()})
    assert seen["old"] == seen["new"]



@needs_gpu
def test_the_old_dtype_on_kimi_k3s_class_builds_the_manager_of_the_new_spelling():
    """Kimi K3's manager class (``KimiK3HybridCacheManager``: MLA layers and recurrent state, BF16 KV), built
    as the executor builds it for the checkpoint: the old dtype alone (``mixed_nvfp4_bfloat16``) and
    ``first_last_n`` with the same N give the same levels, shares, matrix, hooks and reader (the dense staging
    reader), and nothing of the two-pool machinery."""
    k3 = pytest.importorskip("test_level_mix_kimi_k3")
    from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager, get_kv_cache_manager_cls

    seen = {}
    for spelling in ("old", "new"):
        model_config = k3._model_config("bf16")
        fields = dict(
            max_tokens=k3.PRESSURE_TOKENS,
            tokens_per_block=k3.BLOCK,
            mamba_state_config=k3.MambaStateConfig(additional_snapshot_offsets_from_end=[0]),
        )
        if spelling == "old":
            kv, compression = _mixed_kv(high="bfloat16", **fields), None
        else:
            kv, compression = _fp8_kv(dtype="auto", **fields), dict(NEW_SPELLING)
        cls = get_kv_cache_manager_cls(model_config, kv)
        assert cls is k3.KimiK3HybridCacheManager
        engine = SimpleNamespace(
            mapping=SimpleNamespace(has_cp_helix=lambda: False),
            spec_config=None,
            model=SimpleNamespace(model_config=model_config),
        )
        creator = _creator(
            _args(kv, compression), cls, DataType.BF16, engine, attn_backend_cls="TrtllmAttention", chunked_prefill=True
        )
        built = creator._create_kv_cache_compression_manager(kv)
        manager = _create_kv_cache_manager(
            model_engine=None,
            kv_cache_manager_cls=cls,
            mapping=model_config.mapping,
            kv_cache_config=kv,
            tokens_per_block=k3.BLOCK,
            max_seq_len=k3.PRESSURE_TOKENS,
            max_batch_size=2,
            spec_config=None,
            sparse_attention_config=None,
            max_num_tokens=8192,
            max_beam_width=1,
            kv_connector_manager=None,
            model_config=model_config,
            dtype=torch.bfloat16,
            is_draft=False,
            enable_kv_cache_stats=True,
            execution_stream=torch.cuda.Stream(),
            cold_page_codec_provider=built,
        )
        try:
            assert isinstance(built, FirstLastNPolicy) and manager._level_method is built
            assert old_configs.old_configuration(built) == ("mixed_dtype" if spelling == "old" else "")
            assert manager.mixed_precision_high_layers == {} and manager.mixed_precision_low_dtype is None
            reader = manager._level_mix_mover.reader
            assert reader is not None and getattr(reader, "kind", None) == "staging"
            assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "gpu.lo"]
            layout = _layout_of(manager)
            seen[spelling] = dict(
                levels=layout["levels"],
                matrix=layout["matrix"],
                window=layout["window"],
                shares=_shares_of(manager),
                hooks=_hooks_of(manager),
                reader=(type(reader).__name__, reader.kind),
                low_format=manager._level_plan.low_format,
                codec_provider=type(built.codec_provider).__name__,
                longest_request=int(manager.max_seq_len),
            )
        finally:
            manager.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)
    _record("s1-kimi-k3-old-and-new", {k: {**v, "matrix": v["matrix"]["table"]} for k, v in seen.items()})
    assert seen["old"] == seen["new"]


@needs_gpu
def test_the_old_dtype_with_a_host_cache_keeps_each_precision_on_its_own_chain(log):
    """With a host cache the old dtype builds gpu.hi, gpu.lo, host.hi, host.lo: high pages leave the GPU into
    host.hi, low pages into host.lo, and nothing but the method's algorithm cell joins the two GPU levels."""
    manager, method, _ = _build_mixed("dsa_fp8", "old", host_bytes=64 << 20)
    try:
        assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "gpu.lo", "host.hi", "host.lo"]
        entries = manager._level_mix_rules["transition_matrix"]["entries"]
        assert entries["gpu.hi->gpu.lo"]["kind"] == "algorithm", entries
        assert entries["gpu.hi->host.hi"]["kind"] in ("pressure", "both"), entries
        assert entries["gpu.lo->host.lo"]["kind"] in ("pressure", "both"), entries
        for pair in ("gpu.hi->host.lo", "gpu.lo->host.hi"):
            assert entries[pair]["kind"] not in ("pressure", "both", "page_pressure"), (pair, entries[pair])
        shares = {row[0]: row[2] for row in _shares_of(manager)}
        assert shares["gpu.lo"] == "default of first_last_n"
        assert shares["host.lo"].startswith("default of first_last_n")
    finally:
        manager.shutdown()


@needs_gpu
def test_the_default_shares_put_the_longest_request_first(log):
    """The method's own default, computed from the configuration: the longest request the configuration
    allows (``max_seq_len``) must fit gpu.hi by itself, the rest goes to gpu.lo; a typical request
    (``avg_seq_len``) can only make gpu.lo smaller; what the user writes pins the share."""

    def built(builder_options=None, **kv_fields):
        log.clear()
        manager, _, _ = _build_mixed("dsa_fp8", "old", builder_options=builder_options, max_tokens=16384, **kv_fields)
        try:
            shares = {row[0]: (row[1], row[2]) for row in _shares_of(manager)}
            quota = manager._level_mix_gpu_quota
            utilisation = float(manager._level_mix_kv_cache_config.max_util_for_resume)
            extra = manager._kv_alloc_extra_tokens + 2 * BLOCK
            # The share the longest request leaves, by the manager's own "quota that holds this many tokens":
            # the request with two percent on top (whole blocks) and two blocks of slack.
            rest = {
                tokens: 1.0
                - manager._gpu_quota_for_max_tokens(
                    -(-(tokens + int(tokens * 0.02)) // BLOCK) * BLOCK + extra, utilisation
                )
                / quota
                for tokens in (2048, 8192, 16384)
            }
            capacity = manager._level_mix_capacity
            return SimpleNamespace(
                lo=shares["gpu.lo"],
                longest=int(manager.max_seq_len),
                both=capacity.gpu_tokens,
                rest=rest.__getitem__,
                text=log.text,
                blocks=(capacity.level0_blocks, capacity.level1_blocks, capacity.other_level0_blocks),
                quota=int(quota),
                scratch=getattr(manager._level_mix_mover, "level0_scratch_slots", None),
            )
        finally:
            manager.shutdown()
            level_mix_switch.apply_level_mix_config(None, reset=True)

    # The manager serves requests of up to 2048 tokens out of a budget of 16384: gpu.hi takes what such a
    # request needs, and the request is as long as it is without the method.
    default = built()
    assert default.lo[1] == "default of first_last_n"
    # The plan: the share that request leaves (1 - 2176 / 16384). A manager of this size loses whole blocks to
    # the allocation units of its pools, so the manager gives gpu.hi more until it holds the request
    # (level_mix_wiring.fit_default_shares): the built share is at most the planned one, and the longest
    # request is exactly the configuration's.
    assert default.rest(2048) == pytest.approx(1 - 2176 / 16384, abs=1e-5)
    assert f"planned {default.rest(2048):.4f} of the GPU KV budget" in default.text
    assert 0.5 < default.lo[0] <= default.rest(2048) + 1e-5
    assert default.longest == 2048
    assert default.both > 16384  # the two GPU levels together hold more tokens than the budget does in FP8
    assert "the longest request the configuration allows (max_seq_len = 2048 tokens) must fit gpu.hi" in default.text
    assert f"Level-mix shares: the longest request (prompt and generated tokens) is {default.longest} tokens" in default.text
    assert f"gpu.hi and gpu.lo together hold {default.both} tokens" in default.text
    # A longer longest request leaves gpu.lo less.
    longer = built(builder_options=dict(max_seq_len=8192))
    assert 0.1 < longer.lo[0] <= longer.rest(8192) + 1e-5 and longer.lo[0] < 0.5
    assert longer.longest == 8192
    # When the longest request takes the whole budget, gpu.lo keeps its least share and the log says what
    # happened to the longest request.
    whole = built(builder_options=dict(max_seq_len=16384))
    assert whole.lo == (pytest.approx(0.1), "default of first_last_n") and whole.longest < 16384
    assert "the longest request shortens to what gpu.hi then holds" in whole.text
    # ... in ONE warning, with the number the level then holds.
    (cannot,) = [line for line in whole.text.splitlines() if "cannot hold the longest request" in line]
    assert cannot.startswith("WARNING Level-mix default shares: ")
    assert f"and the longest request is {whole.longest} tokens" in cannot
    # A typical request of 1024 tokens keeps 192 of them high: the levels fill together at 416 / 608, which
    # is less than the rest the longest request leaves.
    typical = built(avg_seq_len=1024)
    assert typical.lo[0] == pytest.approx(416 / 608, abs=1e-6) and typical.longest == 2048
    assert "a typical request of 1024 tokens (kv_cache_config.avg_seq_len)" in typical.text
    # What the user writes pins the share.
    pinned = built(level_mix={"gpu_lo_fraction": 0.25})
    assert pinned.lo == (0.25, "given")
    _record(
        "s1-default-shares",
        {
            name: dict(gpu_lo=case.lo, longest_request=case.longest, both_gpu_levels_tokens=case.both,
                       gpu_blocks_hi_lo_other=case.blocks, gpu_quota_bytes=case.quota, reader_scratch_slots=case.scratch)
            for name, case in dict(default=default, longer=longer, whole=whole, typical=typical, pinned=pinned).items()
        },
    )


@needs_gpu
def test_a_deployment_without_a_reader_keeps_mains_two_pool_manager_and_says_so_once(log):
    """A deployment whose attention cannot read a low GPU level through the default connection (here: HELIX
    context parallelism, whose generation path does not enter the staging): the old dtype keeps main's own
    code, as before; one line says why, nothing is refused, and no switch of the levels is left behind."""
    log.clear()
    manager, built, creator = _build_mixed("dense_fp8", "old", facts_fields=dict(cp_helix=True))
    try:
        decided = creator._old_config_route
        assert not decided.level_path and decided.reasons and decided.reasons[0].startswith("on KVCacheManagerV2: ")
        assert built is None and creator._level_method_declarations is None
        assert not level_mix_switch.level_mix_enabled()
        assert manager._level_method is None and manager._level_mix is None and not manager.impl.has_level_table
        assert len(manager.mixed_precision_high_layers) == 2 and manager.mixed_precision_low_dtype == DataType.NVFP4
        lines = [line for line in log.lines if "keeps main's own code path" in line]
        assert len(lines) == 1 and "kv_cache_config.dtype='mixed_nvfp4_fp8'" in lines[0], log.text
        assert not any(line.startswith("WARNING Level-mix") for line in log.lines), log.text
    finally:
        manager.shutdown()
    # Shares for levels that are not built are an error that says so.
    with pytest.raises(ValueError, match="there are no levels these shares apply to"):
        _build_mixed("dense_fp8", "old", facts_fields=dict(cp_helix=True), level_mix={"gpu_lo_fraction": 0.5})


def test_what_keeps_mains_code_for_the_old_dtype_before_the_model_is_loaded(monkeypatch):
    """No GPU: a Modeling V2 target, disaggregated serving and the variable of the levels keep main's own
    code, and the loader then builds the model as main does."""
    kv = _mixed_kv()
    sparse = dict(sparse_attention_config=SimpleNamespace(algorithm="deepseek_v4"), quant_config=None)
    target = SimpleNamespace(modeling_v2_target=object(), **sparse)
    decided = old_configs.route(_args(kv), target)
    assert not decided.level_path and any("Modeling V2 target" in reason for reason in decided.reasons)
    assert old_configs.loader_kv_dtype(_args(kv), target) == "mixed_nvfp4_fp8"
    monkeypatch.setenv(ENV, "first_last_n:64:64")
    decided = old_configs.route(_args(kv), SimpleNamespace(**sparse))
    assert not decided.level_path and any("TRTLLM_KV_LEVEL_MIX" in reason for reason in decided.reasons)
    monkeypatch.delenv(ENV)
    disagg = SimpleNamespace(
        kv_cache_config=kv,
        kv_cache_compression_config=None,
        cache_transceiver_config=SimpleNamespace(backend="UCX"),
        sparse_attention_config=None,
        attn_backend="TRTLLM",
    )
    decided = old_configs.route(disagg, None)
    assert not decided.level_path and any("disaggregated serving" in reason for reason in decided.reasons)


# ---- S2: main's cold-page compression, configured alone, runs as the cold-page method with MAIN'S bytes ----------

COLD = {"algorithm": "quantization_for_cold_page"}


def _cold_kv(max_tokens=1024, host_bytes=64 << 20, level_mix=None, **fields):
    """A KV cache with a host cache, as a user of main's cold-page compression writes it."""
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(
        max_tokens=max_tokens, host_cache_size=host_bytes, use_kv_cache_manager_v2=True, level_mix=level_mix, **fields
    )


class _PagesThatLeft:
    """Records, through the callbacks of main's codec provider, every page that leaves the GPU: a digest of the
    bytes the codec wrote into the level below (the host cache, which is host memory the GPU reaches)."""

    def __init__(self, provider):
        self.digests = []  # (life cycle, sha256 of the page below the GPU), in the order they left
        self.decoded = 0
        encode, decode = provider.encode_cold_pages, provider.decode_cold_pages

        def record_encode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream):
            size = int(codec_state.lifecycle_metadata[lifecycle_index].cold_page_bytes)
            pairs = (ctypes.c_int32 * (2 * num_pages)).from_address(page_indices)
            destinations = [int(pairs[2 * index]) for index in range(num_pages)]  # PageIndexPair: dst, src
            for destination in destinations:
                # Bytes the codec leaves untouched (padding) must not carry what the slot held before.
                ctypes.memset(cold_base + destination * size, 0, size)
            encode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream)
            torch.cuda.synchronize()
            for destination in destinations:
                page = ctypes.string_at(cold_base + destination * size, size)
                self.digests.append((int(lifecycle_index), hashlib.sha256(page).hexdigest()))

        def record_decode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream):
            self.decoded += int(num_pages)
            decode(codec_state, lifecycle_index, cold_base, page_indices, num_pages, stream)

        provider.encode_cold_pages = record_encode
        provider.decode_cold_pages = record_decode


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def _cold_families():
    from test_level_mix_config import _dsv4_manager
    from test_level_mix_families import _build_dense, _build_dsa

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    def build_dsv4(kv_cache_config, provider, dtype=DataType.FP8, **_):
        return _dsv4_manager(kv_cache_config, provider)

    # name -> (builder, manager class, level-0 dtype, the model type main's codec is built for)
    return {
        # DeepSeek-V4's class: sliding-window caches, ratio-4 and ratio-128 compressed rows, compressor state.
        "dsv4_fp8": (build_dsv4, DeepseekV4CacheManager, DataType.FP8, dict(model_type="deepseek_v4")),
        "dense_fp8": (_build_dense, KVCacheManagerV2, DataType.FP8, dict(model_type="plain")),
        "dense_bf16": (_build_dense, KVCacheManagerV2, DataType.BF16, dict(model_type="plain")),
        # GLM-5.2's class and layout: an FP8 512 + 64 MLA latent with an indexer key per token.
        "dsa_fp8": (
            _build_dsa,
            DSACacheManagerV2,
            DataType.FP8,
            dict(model_type="glm_moe_dsa", head_dim=576, kv_lora_rank=512, qk_rope_head_dim=64),
        ),
    }


def _build_cold(family, path, options=None, **kv_fields):
    """One manager of ``family`` for main's cold-page compression configured alone, on main's own code
    (``path == "main"``: the engineering switch) or on the level path. Returns
    ``(manager, method or None, recorder, creator)``."""
    builder, cls, dtype, model = _cold_families()[family]
    kv = _cold_kv(**kv_fields)
    args = _args(kv, dict(COLD, **(options or {})))
    engine = _model_engine(**model)
    creator = _creator(args, cls, dtype, engine)
    built = creator._create_kv_cache_compression_manager(kv)
    is_method = getattr(type(built), "is_level_method", False)
    assert is_method == (path == "level"), (family, path, type(built).__name__, creator._old_config_route)
    provider = built.codec_provider if is_method else built
    recorder = _PagesThatLeft(provider)
    manager = builder(kv, built, dtype=dtype)
    if is_method:
        built.bind_kv_cache_managers(manager)
    return manager, (built if is_method else None), recorder, creator


@needs_gpu
@pytest.mark.parametrize("family", ["dense_fp8", "dense_bf16", "dsa_fp8", "dsv4_fp8"])
def test_cold_page_alone_leaves_the_gpu_with_mains_bytes(family, monkeypatch, log):
    """Main's cold-page compression configured alone, on main's own code and on the level path, for the same
    scripted requests: every page that left the GPU has the same bytes (a digest of each), the pages come back
    equal, the conversions and the pages per level are counted the same."""
    from test_level_mix_families import _round_trip
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    dtype = _cold_families()[family][2]
    seen = {}
    for path in ("main", "level"):
        if path == "main":
            monkeypatch.setenv(old_configs.OLD_CONFIG_PATH_ENV, "main")
        else:
            monkeypatch.delenv(old_configs.OLD_CONFIG_PATH_ENV, raising=False)
        log.clear()
        manager, method, recorder, creator = _build_cold(
            family, path, **(dict(max_tokens=4096, host_bytes=3 << 30) if family.startswith("dsv4") else {})
        )
        started = log.text
        try:
            native = manager.impl
            precisions = [native.cache_precision(CacheLevel(level)).name for level in range(2)]
            assert precisions == ["HIGH", "LOW"], (path, precisions)
            if path == "main":
                assert manager._level_mix is None and not native.has_level_table and manager._level_method is None
                assert "keeps main's own code path" in started and "TRTLLM_KV_OLD_CONFIG_PATH=main" in started
            else:
                assert native.has_level_table and manager._level_method is method
                assert type(method).__name__ == "ColdPage" and not method.has_window
                assert old_configs.old_configuration(method) == "cold_page"
                assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "host.lo"]
                assert manager._level_plan.low_format == "cold_page_blob"
                assert type(method.codec_provider).__name__ == "Nvfp4ColdPageQuantizationCompression"
                assert manager._level_mix_rules["configuration"]["old_configuration"] == "cold_page"
                entries = manager._level_mix_rules["transition_matrix"]["entries"]
                assert entries["gpu.hi->host.lo"]["kind"] == "pressure", entries
                assert entries["host.lo->gpu.hi"]["kind"] == "return", entries
                assert "runs as a level method (cold page offloading)" in started
            result = _round_trip(manager, dtype)
            torch.cuda.synchronize()
            page_bytes = [
                [int(wiring._page_bytes(native, level, group)) for group in range(len(result.in_use_before_reuse[0]))]
                for level in range(2)
            ] if hasattr(wiring, "_page_bytes") else None
            seen[path] = SimpleNamespace(
                left=sorted(recorder.digests),
                decoded=recorder.decoded,
                returned={key: _digest(data) for key, data in result.returned.items()},
                written={key: _digest(data) for key, data in result.written.items()},
                ops=result.ops,
                ops_before=result.ops_before,
                fillers=result.fillers,
                by_level=result.by_level,
                reused=result.reused_blocks,
                in_use=result.in_use_before_reuse,
                tier_bytes=[
                    (str(tier.tier), int(tier.quota)) for tier in manager.kv_cache_manager_py_config.cache_tiers
                ],
            )
        finally:
            manager.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)
    main, level = seen["main"], seen["level"]
    print(
        f"{family}: {len(main.left)} pages left the GPU on main's path, {len(level.left)} on the level path; "
        f"decoded {main.decoded} / {level.decoded}; conversions {main.ops} / {level.ops}; reused "
        f"{main.reused} / {level.reused} blocks; tokens by level {main.by_level} / {level.by_level}"
    )
    _record(
        f"s2-{family}-main-and-level",
        {
            name: dict(pages_left=len(value.left), first_digests=value.left[:4], decoded=value.decoded,
                       conversions=value.ops, conversions_before_the_reuse=value.ops_before, fillers=value.fillers,
                       tokens_by_level=value.by_level, reused_blocks=value.reused, in_use=value.in_use,
                       tier_bytes=value.tier_bytes, pages_written=len(value.written),
                       pages_returned=len(value.returned))
            for name, value in seen.items()
        },
    )
    assert main.written == level.written and len(main.written) > 0  # the same script wrote the same bytes
    assert len(main.left) > 0 and main.left == level.left  # every page that left the GPU: the same bytes
    assert main.decoded == level.decoded > 0
    assert main.returned == level.returned and len(main.returned) > 0  # and they come back equal
    assert main.returned != main.written  # the codec really converted (NVFP4 of random numbers)
    assert (main.ops, main.ops_before, main.fillers) == (level.ops, level.ops_before, level.fillers)
    assert (main.by_level, main.reused, main.in_use) == (level.by_level, level.reused, level.in_use)
    assert main.tier_bytes == level.tier_bytes  # the same tiers with the same quotas, in the same order



@needs_gpu
def test_cold_page_alone_with_its_window_stores_the_window_once_with_mains_codec(log):
    """Main's cold-page compression with ``mixed_precision_first_n / last_n``, configured alone, on GLM-5.2's
    class: gpu.hi, host.hi, host.lo. The kept blocks leave the GPU as they are and come back byte for byte;
    every other block is quantized by MAIN'S codec; nothing is stored twice (none of main's high layers)."""
    from test_cold_page_window_levels import GPU_HI, HOST_HI, HOST_LO, NATIVE_MARKS, TABLE, _Io, _moved, _two_turns

    if not NATIVE_MARKS:
        pytest.skip("the installed native KV cache manager has no page pressure target (PAGE_PRESSURE)")
    window = dict(mixed_precision_first_n=64, mixed_precision_last_n=64)
    manager, method, recorder, creator = _build_cold(
        "dsa_fp8", "level", options=window, max_tokens=1536, host_bytes=96 << 20
    )
    try:
        assert creator._old_config_route.level_path and old_configs.old_configuration(method) == "cold_page"
        assert method.has_window and (method.first_n, method.last_n) == (64, 64)
        provider = method.codec_provider
        assert type(provider).__name__ == "Nvfp4ColdPageQuantizationCompression"
        assert provider.mixed_precision_high_window is None  # the window is the method's, not the codec's
        assert manager.mixed_precision_high_layers == {} and manager.mixed_precision_low_dtype is None
        assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "host.hi", "host.lo"]
        assert manager._level_plan.matrix.rows() == TABLE and manager._level_plan.low_format == "cold_page_blob"
        sources = {row[0]: row[2] for row in _shares_of(manager)}
        assert sources["host.hi"] == sources["host.lo"] == "default of quantization_for_cold_page", sources
        io = _Io(manager, 20261203)
        kept = [0, 1, 18, 19]  # the first 64 tokens; (640 - 64) // 32 = 18: the last 64
        turn = _two_turns(manager, method, io)
        matched, away = turn.away
        assert matched == 20 * BLOCK
        assert away["level"].tolist() == [HOST_HI if block in kept else HOST_LO for block in range(20)]
        moved = turn.away_moved
        assert set(moved) == {(GPU_HI, HOST_HI, "PRESSURE"), (GPU_HI, HOST_LO, "PRESSURE")}, moved
        # Main's codec wrote exactly the pages that went to host.lo (counted now: the second request's new
        # blocks pushed more pages out): the kept pages never passed through it.
        moved_now = _moved(manager, io.group)
        assert moved[GPU_HI, HOST_LO, "PRESSURE"] >= 16 and moved[GPU_HI, HOST_HI, "PRESSURE"] >= 4, moved
        assert len(recorder.digests) == moved_now[GPU_HI, HOST_LO, "PRESSURE"], (len(recorder.digests), moved_now)
        assert turn.by_level == [0, 4 * BLOCK, 16 * BLOCK]
        method.prepare_resources(turn.batch)
        io.write_new(2, share_from=1)
        read = io.read(2, range(20))
        for block in range(20):
            for layer, (latent, index) in enumerate(io.written[2, block]):
                got_latent, got_index = read[block][layer]
                assert torch.equal(got_index, index), (block, layer)  # main's codec copies the indexer keys
                # A kept block: the bytes written. Any other: quantized once by main's codec (not those bytes).
                assert torch.equal(got_latent, latent) == (block in kept), (block, layer)
        _record(
            "s2-dsa-window-level",
            dict(levels=_levels_of(manager), matrix=manager._level_plan.matrix.rows(), moved={str(k): v for k, v in moved.items()},
                 pages_through_mains_codec=len(recorder.digests), decoded=recorder.decoded, shares=_shares_of(manager)),
        )
        turn.second.move_to_next_context_chunk()
        manager.update_context_resources(turn.batch)
        method.update_resources(turn.batch)
        method.free_resources(turn.second)
        manager.free_resources(turn.second)
    finally:
        manager.shutdown()


# ---- S3: nothing configured is main's manager; the configurations a level list refuses keep main's code ---------


def test_nothing_configured_has_no_route_no_method_and_main_reads_its_own_fields():
    """No GPU: without an old configuration nothing of this round is asked (no route, no method object, the
    loader's dtype is the user's), whatever tiers the user's cache sizes give."""
    from tensorrt_llm._torch.pyexecutor import model_loader

    for fields in (dict(), dict(host_cache_size=0), dict(host_cache_size=1 << 30), dict(dtype="fp8")):
        kv = KvCacheConfig(max_tokens=4096, use_kv_cache_manager_v2=True, **fields)
        args = _args(kv)
        assert util_mod.KvCacheCreator._old_configuration_route(args, _engine()) is None
        assert util_mod.KvCacheCreator._declared_level_method(args, _engine(), kv) is None
        assert old_configs.route(args, _engine().model.model_config) is None
        assert model_loader._loader_kv_dtype(args, _engine().model.model_config) == kv.dtype
        level_mix_switch.apply_level_mix_config(kv, reset=True)
        assert not level_mix_switch.level_mix_enabled()


@needs_gpu
def test_nothing_configured_with_the_automatic_host_tier_is_mains_manager():
    """What a user with nothing configured gets: ``host_cache_size`` unset, so main sizes a host tier itself.
    The manager has no level table, no method, no codec of its own; pages leave the GPU into that tier and come
    back byte for byte (the lossless default codec), counted as main counts them."""
    from test_level_mix_families import _build_dense, _round_trip, _same_bytes
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CacheTier

    kv = KvCacheConfig(max_tokens=1024, enable_block_reuse=True, use_kv_cache_manager_v2=True)
    assert kv.host_cache_size is None and kv.level_mix is None
    args = _args(kv)
    assert util_mod.KvCacheCreator._declared_level_method(args, _engine(), kv) is None
    level_mix_switch.apply_level_mix_config(kv, reset=True)
    assert not level_mix_switch.level_mix_enabled()
    manager = _build_dense(kv, None, dtype=DataType.FP8)
    try:
        native = manager.impl
        tiers = list(native.cache_tier_list)
        assert tiers == [CacheTier.GPU_MEM, CacheTier.HOST_MEM], tiers  # the automatic host tier
        host_quota = int(manager.kv_cache_manager_py_config.cache_tiers[1].quota)
        assert host_quota > 0
        assert not native.has_level_table and list(manager.kv_cache_manager_py_config.cache_tier_precisions) == []
        assert manager._level_mix is None and manager._level_mix_effective is None and manager._level_method is None
        assert manager._level_mix_mover is None and manager._level_hooks is None
        assert manager.level_mix_request_limit() is None
        assert native.cache_precision(CacheLevel(1)).name == "HIGH"
        # The automatic host tier is as large as the GPU tier: 24 fillers push the prompt's six blocks (the
        # oldest) off the GPU and leave them in the host tier.
        result = _round_trip(manager, DataType.FP8, max_fillers=24)
        assert result.fillers == 24
        assert result.reused_blocks == result.prompt_blocks and result.by_level[0] == 0  # all of it came back
        assert _same_bytes(result)  # from the host tier, byte for byte
        ops = {name: pages for name, pages in result.ops.items() if pages}
        assert set(ops) <= {"ENCODE_HIGH", "DECODE_HIGH"} and ops.get("ENCODE_HIGH", 0) > 0, ops
        _record(
            "s3-nothing-configured-auto-host",
            dict(tiers=[str(tier) for tier in tiers], host_quota=host_quota,
                 conversions=result.ops, reused_blocks=result.reused_blocks, tokens_by_level=result.by_level,
                 fillers=result.fillers),
        )
    finally:
        manager.shutdown()


def test_the_configurations_a_level_list_refuses_keep_mains_code():
    """No GPU: of the configurations main accepts and a level list refuses, the ones the Python manager can
    build are a remote cache level and a codec without a level below the GPU. Next to an old configuration
    each keeps main's own code (no list is built), so neither is refused."""
    cold = dict(COLD)
    without_host = old_configs.route(_args(_cold_kv(host_bytes=0), cold), None)
    assert not without_host.level_path and any("host_cache_size is 0" in reason for reason in without_host.reasons)
    remote = SimpleNamespace(level=1, donor=None)
    for kv, compression in (
        (SimpleNamespace(remote_cache_config=remote, mixed_precision_kv=_mixed_kv().mixed_precision_kv,
                         dtype="mixed_nvfp4_fp8", level_mix=None, use_kv_cache_manager_v2=True), None),
        (SimpleNamespace(remote_cache_config=remote, mixed_precision_kv=None, dtype="fp8", level_mix=None,
                         use_kv_cache_manager_v2=True, host_cache_size=None),
         _args(_cold_kv(), cold).kv_cache_compression_config),
    ):
        llm_args = SimpleNamespace(kv_cache_config=kv, kv_cache_compression_config=compression, attn_backend="TRTLLM")
        decided = old_configs.route(llm_args, None)
        assert not decided.level_path and any("remote cache level" in reason for reason in decided.reasons), decided
    # With a host cache and nothing else in the way: the level path, with main's codec in the LOW seat.
    assert old_configs.route(_args(_cold_kv(), cold), None).level_path
