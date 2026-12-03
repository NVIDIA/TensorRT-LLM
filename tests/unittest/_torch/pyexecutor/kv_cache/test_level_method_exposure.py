# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A level method of KV cache manager v2 is exposed the way main exposes a KV-cache compression algorithm.

Configuration (``kv_cache_compression_config: {algorithm: ...}``) -> the config class of main's union -> main's
factory -> the object is handed to the KV cache manager as codec provider AND registered as the executor's
compression manager -> main's bind -> the executor's resource cycle delivers the hooks -> pages move through
the level API. The real-manager tests play the executor's part by hand, in its order (see
``kv_cache_compression/level_method.py``): the scheduler side of a step, ``policy.prepare_resources``, the
forward, the manager's own update, ``policy.update_resources``, and ``policy.free_resources`` before the manager
frees a request.

With nothing configured nothing of this is built; main's own compression algorithms are unchanged
(``test_kv_cache_compression_manager.py``, ``test_quantization_for_cold_page.py`` and the TriAttention files are
the proof and are not edited).
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import ValidationError
from test_level_mix_capacity import (
    BLOCK,
    _context_batch,
    _dsa_manager,
    _generation_batch,
    _Pages,
    _prefill_chunk,
    _request,
    _start_generation,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.kv_cache_compression.level_method import (
    LevelMethodExposure,
    ManagerEvents,
    StepInfo,
    method_cells,
)
from tensorrt_llm._torch.kv_cache_compression.level_policy import FirstLastNPolicy, KvLevelPolicy
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager, ResourceManagerType
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.llmapi.llm_args import (
    AgeOutLevelConfig,
    ColdPageQuantizationCompressionConfig,
    FirstLastNLevelConfig,
    FirstLastNLevelPolicyConfig,
    KvCacheCompressionConfig,
    KvCacheConfig,
    KvLevelMethodConfig,
    LeastRecentlySelectedLevelConfig,
    LeastRecentlySelectedLevelPolicyConfig,
    NoLevelPolicyConfig,
    TorchLlmArgs,
)

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
FIRST_N = LAST_N = 64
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


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _kv(level_mix=None, max_tokens=16384, host_bytes=0, **fields):
    fields.setdefault("enable_block_reuse", True)
    return KvCacheConfig(max_tokens=max_tokens, host_cache_size=host_bytes, level_mix=level_mix, **fields)


def _args(compression, level_mix=None, **kv_fields):
    return TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=_kv(level_mix, **kv_fields),
        kv_cache_compression_config=compression,
    )


def _engine(pretrained_config=None, helix=False):
    """What main's factory reads of the model engine."""
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: helix),
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=pretrained_config, quant_config=None)),
    )


def _record_hooks(method):
    """Record every hook delivery of ``method`` (name, in order); the hooks still run."""
    calls = []

    def wrap(name):
        original = getattr(method, name)

        def recorded(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        return recorded

    for name in HOOKS:
        if hasattr(method, name):
            setattr(method, name, wrap(name))
    return calls


def _built_with_method(compression, level_mix=None, **kv_fields):
    """What the executor's builder does for ``kv_cache_compression_config=<a level method>``: the arguments are
    validated, main's factory builds the object, the level layout is derived from the method's class and from
    ``kv_cache_config.level_mix`` (the shares, if the user wrote any) and exported, the object carries the
    model family's codec provider, and the KV cache manager is built with it as its
    ``cold_page_codec_provider`` (``KvCacheCreator.__init__``, ``_create_kv_cache_compression_manager``,
    ``build_managers``). No configuration object is written."""
    args = _args(compression, level_mix, **kv_fields)
    kv_cache_config = args.kv_cache_config
    method = create_kv_cache_compression_manager(
        args.kv_cache_compression_config, model_engine=_engine(), kv_cache_config=kv_cache_config
    )
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=method)
    method.codec_provider = codec.LevelMixRecordCodecProvider()
    manager = _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=method)
    return args, method, manager


def _levels(method, request):
    return list(method.kv.block_levels(request))


# ---- configuration -> the config class of main's union (no GPU) ------------------------------------------------


def test_a_level_method_is_named_like_a_compression_algorithm():
    args = _args({"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N})
    config = args.kv_cache_compression_config
    assert isinstance(config, FirstLastNLevelConfig) and isinstance(config, KvLevelMethodConfig)
    assert isinstance(config, KvCacheCompressionConfig)  # main's base: main's field, main's union
    assert config.model_dump() == {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}
    assert config.is_level_method and config.name == "first_last_n"
    # Answered once for every level method: committed blocks only move, the physical KV length never changes.
    assert not config.changes_physical_kv_length
    assert config.supports_block_reuse() and config.supports_speculative_decoding()
    # Naming a method writes nothing: the user's level_mix stays as it was (none). The method's own layout
    # is DERIVED where the managers are built, from what its class declares.
    assert args.kv_cache_config.level_mix is None
    level_mix = config.level_layout(None, low_levels=("gpu.lo",))
    assert level_mix.mode == "first_last_n"
    assert level_mix.policy == FirstLastNLevelPolicyConfig(first_n=FIRST_N, last_n=LAST_N)
    assert level_mix_switch.config_switch_setting(level_mix) == f"first_last_n:{FIRST_N}:{LAST_N}"
    assert args.kv_cache_config.level_mix is None
    # The defaults.
    assert _args({"algorithm": "first_last_n"}).kv_cache_compression_config.model_dump() == {
        "algorithm": "first_last_n",
        "first_n": 256,
        "last_n": 256,
    }

    lrs = _args({"algorithm": "least_recently_selected", "hot_fraction": 0.25, "period": 4})
    assert isinstance(lrs.kv_cache_compression_config, LeastRecentlySelectedLevelConfig)
    assert lrs.kv_cache_config.level_mix is None
    layout = lrs.kv_cache_compression_config.level_layout(None)
    assert layout.mode == "policy"
    assert layout.policy == LeastRecentlySelectedLevelPolicyConfig(hot_fraction=0.25, period=4)

    age = _args({"algorithm": "age_out", "max_age_steps": 8})
    assert isinstance(age.kv_cache_compression_config, AgeOutLevelConfig)
    assert age.kv_cache_compression_config.model_dump() == {"algorithm": "age_out", "max_age_steps": 8}
    # A method without a spelling in today's level_mix.policy: the runtime creates no policy of its own.
    assert age.kv_cache_config.level_mix is None
    layout = age.kv_cache_compression_config.level_layout(None)
    assert (layout.mode, layout.policy) == ("policy", NoLevelPolicyConfig())


def test_level_mix_holds_only_the_shares_of_a_level_method():
    """The user names the method in ``kv_cache_compression_config`` and may give the shares in
    ``kv_cache_config.level_mix``. What the user wrote is never changed; the layout is derived."""
    method = {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}
    own = FirstLastNLevelPolicyConfig(first_n=FIRST_N, last_n=LAST_N)
    # (b) shares only: no mode, no policy.
    args = _args(method, {"gpu_lo_fraction": 0.5})
    written = args.kv_cache_config.level_mix
    assert written.model_dump(exclude_unset=True) == {"gpu_lo_fraction": 0.5}
    assert (written.mode, written.policy) == (None, None)
    layout = args.kv_cache_compression_config.level_layout(written)
    assert (layout.mode, layout.gpu_lo_fraction, layout.policy) == ("first_last_n", 0.5, own)
    assert layout is not written and written.model_dump(exclude_unset=True) == {"gpu_lo_fraction": 0.5}
    # (c) the engineering spelling: the mode is written too and agrees with the method.
    args = _args(method, {"mode": "first_last_n", "gpu_lo_fraction": 0.5})
    written = args.kv_cache_config.level_mix
    assert (written.mode, written.gpu_lo_fraction, written.policy) == ("first_last_n", 0.5, None)  # not written
    layout = args.kv_cache_compression_config.level_layout(written)
    assert (layout.mode, layout.gpu_lo_fraction, layout.policy) == ("first_last_n", 0.5, own)
    # Validating the same configuration again changes nothing.
    again = TorchLlmArgs(
        model="/tmp/dummy_model",
        kv_cache_config=args.kv_cache_config,
        kv_cache_compression_config=args.kv_cache_compression_config,
    )
    assert again.kv_cache_config.level_mix.policy is None
    # The placeholder `none` of the engineering spelling `mode: policy` is accepted next to a method.
    placeholder = {"mode": "policy", "policy": {"name": "none"}, "gpu_lo_fraction": 0.4}
    config = _args({"algorithm": "first_last_n"}, dict(placeholder)).kv_cache_compression_config
    assert config.level_layout(KvCacheConfig(level_mix=dict(placeholder)).level_mix).policy == FirstLastNLevelPolicyConfig()
    age = _args({"algorithm": "age_out"}, dict(placeholder))
    layout = age.kv_cache_compression_config.level_layout(age.kv_cache_config.level_mix)
    assert (layout.mode, layout.gpu_lo_fraction, layout.policy) == ("policy", 0.4, NoLevelPolicyConfig())

    # A disagreement between the two fields is refused when the arguments are validated; the message names both.
    with pytest.raises(ValidationError, match=r"algorithm='first_last_n' and kv_cache_config.level_mix.mode='cold_page' disagree"):
        _args({"algorithm": "first_last_n"}, {"mode": "cold_page"}, host_bytes=1 << 20)
    with pytest.raises(ValidationError, match=r"algorithm='age_out' and kv_cache_config.level_mix.mode='offload' disagree"):
        _args({"algorithm": "age_out"}, {"mode": "offload"})
    with pytest.raises(ValidationError, match=r"'first_n': 32.*level_mix.policy=.*'first_n': 64.*disagree"):
        _args(
            {"algorithm": "first_last_n", "first_n": 32},
            {"mode": "first_last_n", "policy": {"name": "first_last_n", "first_n": 64, "last_n": 64}},
        )
    with pytest.raises(ValidationError, match="requires kv_cache_config.use_kv_cache_manager_v2"):
        _args({"algorithm": "first_last_n"}, use_kv_cache_manager_v2=False)
    # A share the method's layout cannot have, and a policy without a mode.
    with pytest.raises(ValidationError, match="needs a gpu.lo level"):
        _args({"algorithm": "first_last_n"}, {"gpu_lo_fraction": 0.0})
    with pytest.raises(ValidationError, match="level_mix.policy is set without level_mix.mode"):
        _args({"algorithm": "first_last_n"}, {"policy": {"name": "first_last_n"}})
    # Shares without a method are refused: level_mix names no method.
    with pytest.raises(ValidationError, match="no level method is named"):
        _args(None, {"gpu_lo_fraction": 0.5})


def test_main_compression_configs_keep_their_meaning_next_to_level_mix():
    """One compression config per LLM (main's field). A level method and main's algorithms are members of the
    same union, so they cannot be given together; with ``level_mix`` main's two keep today's rules."""
    # Nothing configured: no level_mix, no compression config.
    plain = TorchLlmArgs(model="/tmp/dummy_model")
    assert plain.kv_cache_compression_config is None and plain.kv_cache_config.level_mix is None
    # Main's algorithms alone: untouched, and no level_mix appears.
    cold = _args({"algorithm": "quantization_for_cold_page"})
    assert isinstance(cold.kv_cache_compression_config, ColdPageQuantizationCompressionConfig)
    assert cold.kv_cache_config.level_mix is None and not getattr(cold.kv_cache_compression_config, "is_level_method", False)
    # quantization_for_cold_page with a level layout gives the options of the low codec (as before).
    with_levels = _args({"algorithm": "quantization_for_cold_page"}, {"mode": "cold_page"}, host_bytes=1 << 20)
    assert with_levels.kv_cache_config.level_mix.mode == "cold_page"
    assert with_levels.kv_cache_config.level_mix.policy is None
    # TriAttention with a level layout stays refused (one slot; it changes the physical KV length).
    with pytest.raises(ValidationError, match="cannot be combined with"):
        _args(
            {"algorithm": "triattention", "calibration_path": "/tmp/calibration.pt"},
            {"mode": "first_last_n"},
        )
    # A level method with main's mixed dtype is refused by main's own validator.
    with pytest.raises(ValidationError, match="cannot be combined with kv_cache_compression_config"):
        _args({"algorithm": "first_last_n"}, dtype="mixed_nvfp4_fp8")
    # A name outside the union is not a compression algorithm.
    with pytest.raises(ValidationError):
        _args({"algorithm": "no_such_level_method"})


# ---- main's factory and main's routing --------------------------------------------------------------------------


def test_mains_factory_builds_a_compression_manager_with_both_flags():
    pretrained_config = object()
    config = FirstLastNLevelConfig(first_n=FIRST_N, last_n=LAST_N)
    engine = _engine(pretrained_config)
    method = create_kv_cache_compression_manager(config, model_engine=engine, kv_cache_config=KvCacheConfig())
    assert type(method) is FirstLastNPolicy
    assert isinstance(method, KvLevelPolicy) and isinstance(method, LevelMethodExposure)
    assert isinstance(method, KVCacheCompressionManager)
    # Both of main's capability flags: handed over as codec provider AND registered for the executor's cycle.
    assert method.provides_cold_page_codec and method.uses_iteration_lifecycle and method.is_level_method
    assert method.config is config and method.pretrained_config is pretrained_config and method.model_engine is engine
    assert (method.first_n, method.last_n) == (FIRST_N, LAST_N)
    assert method.kv is None and method.codec_provider is None and not method.executor_driven
    assert method.mixed_precision_high_window is None  # main's cold-page window is not a level method's
    # The level branches come before main's HELIX check: what a level layout supports is decided when the
    # manager is built.
    assert isinstance(
        create_kv_cache_compression_manager(config, model_engine=_engine(helix=True), kv_cache_config=KvCacheConfig()),
        FirstLastNPolicy,
    )
    # One branch per algorithm, the class imported lazily.
    from tensorrt_llm._torch.kv_cache_compression.age_out.age_out import AgeOutPolicy
    from tensorrt_llm._torch.kv_cache_compression.level_policy import LeastRecentlySelectedPolicy

    age = create_kv_cache_compression_manager(AgeOutLevelConfig(), model_engine=engine, kv_cache_config=KvCacheConfig())
    assert type(age) is AgeOutPolicy and age.max_age_steps == 64
    lrs = create_kv_cache_compression_manager(
        LeastRecentlySelectedLevelConfig(), model_engine=engine, kv_cache_config=KvCacheConfig()
    )
    assert type(lrs) is LeastRecentlySelectedPolicy

    # The codec: main's provider protocol is asked of the method by the KV cache manager. The default body
    # supplies no codec of the method's own (None): the manager then takes the provider the object carries
    # (the model family's). test_level_method_interface.py shows both on a real manager.
    arguments = dict(runtime_dtype=None, pp_layers=[0], num_kv_heads_per_layer=[1], head_dim_per_layer=[576])
    assert method.create_cold_page_codec("cache config", **arguments) is None
    provider = MagicMock()
    method.codec_provider = provider
    assert method.create_cold_page_codec("cache config", **arguments, is_draft=True) is None
    provider.create_cold_page_codec.assert_not_called()
    # An algorithm must not change the physical KV length.
    changing = SimpleNamespace(changes_physical_kv_length=True, algorithm="x", first_n=0, last_n=0)
    with pytest.raises(ValueError, match="must not change the physical KV length"):
        FirstLastNPolicy(changing)


def test_the_builder_hands_the_method_over_and_registers_it():
    """``KvCacheCreator``: the object main's factory builds for a level method carries the family's codec
    provider; ``build_managers`` routes it by main's two flags: it is the ``cold_page_codec_provider`` of the
    target and the draft manager AND ``resources[KV_CACHE_COMPRESSION_MANAGER]``."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts
    from tensorrt_llm.bindings import DataType

    args = _args({"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}, {"mode": "first_last_n", "gpu_lo_fraction": 0.5})
    kv_cache_config, config = args.kv_cache_config, args.kv_cache_compression_config
    # KvCacheCreator.__init__: one object of main's factory to read the declarations of the method's class,
    # then the export of the derived layout.
    declarations = create_kv_cache_compression_manager(config, model_engine=_engine(), kv_cache_config=kv_cache_config)
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=declarations)
    assert level_mix_switch.level_mix_setting() == f"first_last_n:{FIRST_N}:{LAST_N}"
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._level_method_declarations = declarations
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=config, attn_backend="TRTLLM")
    creator._model_engine = _engine()
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    creator._kv_cache_manager_cls = DSACacheManagerV2
    facts = LevelMixFacts(
        kv_cache_config=kv_cache_config, kv_dtype=DataType.FP8, attn_backend="TRTLLM", compression_config=config
    )
    # A level method in kv_cache_compression_config is not "a cold-page codec the levels cannot take".
    creator._level_mix_effective = wiring.export_effective_level_mix(
        kv_cache_config, DSACacheManagerV2, facts, method=declarations
    )
    assert creator._level_mix_effective.mode == "first_last_n" and creator._level_mix_effective.low_format == "fp8rope"

    method = creator._create_kv_cache_compression_manager(kv_cache_config)
    assert type(method) is FirstLastNPolicy and method.config is config
    family = method.codec_provider
    assert isinstance(family, codec.LevelMixRecordCodecProvider)
    assert getattr(family, wiring.ATTN_BACKEND_ATTRIBUTE) == "TRTLLM"
    # One method object per build (the estimation one is shut down); the family's provider is built once.
    second = creator._create_kv_cache_compression_manager(kv_cache_config)
    assert second is not method and second.codec_provider is family

    # main's routing (build_managers), with the two manager constructors replaced.
    creator._cache_transceiver_config = None
    creator._skip_est = False
    creator._max_seq_len = 1024
    creator._kv_cache_config = kv_cache_config
    creator._kv_connector_manager = None
    creator._is_kv_cache_manager_v2 = True
    creator._fp8_ctx_mla_kv_len_cap = None
    creator._remote_donor = None
    creator._is_encoder_decoder = MagicMock(return_value=False)
    creator._should_create_separate_draft_kv_cache = MagicMock(return_value=True)
    creator._joint_reuse_supported = MagicMock(return_value=False)
    creator._needs_gpu_kv_cache_budget_split = MagicMock(return_value=False)
    creator._split_kv_cache_budget_for_draft = MagicMock(return_value=(kv_cache_config, kv_cache_config))
    creator._warn_if_admitted_concurrency_outruns_graph_capture = MagicMock()
    creator._model_engine.attn_runtime_features = SimpleNamespace(chunked_prefill=True)
    target, draft = SimpleNamespace(), object()
    creator._create_kv_cache_manager = MagicMock(return_value=target)
    creator._create_one_model_draft_kv_cache_manager = MagicMock(return_value=draft)
    resources = {}
    creator.build_managers(resources)
    built = resources[ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER]
    assert type(built) is FirstLastNPolicy and built.codec_provider is family
    assert creator._create_kv_cache_manager.call_args.kwargs["cold_page_codec_provider"] is built
    assert creator._create_one_model_draft_kv_cache_manager.call_args.kwargs["cold_page_codec_provider"] is built
    # The deployment facts stay on the family's provider, where a manager built without an executor reads them.
    assert getattr(family, wiring.SEPARATE_DRAFT_ATTRIBUTE) is True
    assert getattr(family, wiring.CHUNKED_PREFILL_ATTRIBUTE) is True
    assert not hasattr(built, wiring.SEPARATE_DRAFT_ATTRIBUTE)
    # Teardown: main shuts the compression manager down before the KV cache managers.
    built.kv_cache_manager = object()
    resources[ResourceManagerType.KV_CACHE_MANAGER] = MagicMock()
    resources[ResourceManagerType.DRAFT_KV_CACHE_MANAGER] = None
    resources[ResourceManagerType.CROSS_KV_CACHE_MANAGER] = None
    creator.teardown_managers(resources)
    assert ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER not in resources
    assert built.kv is None and built.kv_cache_manager is None


def test_nothing_configured_builds_no_level_method():
    """No ``kv_cache_compression_config``, no ``level_mix``, no variable: main."""
    assert not level_mix_switch.level_mix_enabled()
    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=None, attn_backend="TRTLLM")
    creator._model_engine = None
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    assert creator._create_kv_cache_compression_manager(KvCacheConfig()) is None
    assert create_kv_cache_compression_manager(None, model_engine=None, kv_cache_config=KvCacheConfig()) is None
    # The base class of main is untouched: one flag, no level attribute.
    assert KVCacheCompressionManager.uses_iteration_lifecycle and not KVCacheCompressionManager.provides_cold_page_codec
    assert not hasattr(KVCacheCompressionManager, "is_level_method")
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    assert KVCacheManagerV2._level_method is None and KVCacheManagerV2._level_mix is None
    # The executor's modules do not import the level packages at load time (they are imported lazily by the
    # factory branch of the configured algorithm).
    import subprocess

    probe = (
        "import sys; import tensorrt_llm._torch.pyexecutor._util; "
        "print(sorted(name for name in sys.modules if 'level_policy' in name or 'level_method' in name "
        "or name.endswith(('first_last_n', 'age_out', 'least_recently_selected'))))"
    )
    loaded = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=600)
    assert loaded.returncode == 0, loaded.stderr[-2000:]
    assert loaded.stdout.strip().splitlines()[-1] == "[]", loaded.stdout[-2000:]


@needs_gpu
def test_a_manager_without_a_method_is_as_before():
    manager = _dsa_manager(kv_cache_config=_kv(None))
    try:
        assert manager._level_method is None and manager._level_mix is None and manager._level_mix_mover is None
        assert not level_mix_switch.level_mix_enabled()
    finally:
        manager.shutdown()
    # Today's spelling (level_mix alone): the runtime creates and drives its policy, as before.
    level_mix_switch.apply_level_mix_config(None, reset=True)
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "first_last_n", "gpu_lo_fraction": 0.5, "host_lo_fraction": None,
                             "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}}),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        policy = manager._level_mix_mover.policy
        assert manager._level_method is None and type(policy) is FirstLastNPolicy and not policy.executor_driven
        request = _request(1, list(range(1000, 1000 + 12 * BLOCK)))
        _prefill_chunk(manager, request, 12 * BLOCK)
        _Pages(manager, 20261231).write_new_blocks(1)
        request.move_to_next_context_chunk()
        manager.update_context_resources(_context_batch([request]))
        torch.cuda.synchronize()
        assert _levels(policy, request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 8 + ["gpu.hi"] * 2  # the manager drove it
        assert not policy.executor_driven and policy.driver_stats()["policy_driver"] == "manager"
        manager.free_resources(request)
    finally:
        manager.shutdown()


# ---- the hand-over, main's bind and the executor's cycle on a real manager --------------------------------------


@needs_gpu
def test_first_last_n_from_the_factory_is_driven_by_the_executors_cycle():
    """Configuration -> class -> hooks delivered in order -> pages moved, on a real ``DSACacheManagerV2``."""
    args, method, manager = _built_with_method(
        {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}, {"mode": "first_last_n", "gpu_lo_fraction": 0.5}
    )
    try:
        # The hand-over: the manager keeps the method and goes on with the codec provider it carries.
        assert manager._level_method is method and manager._level_mix is not None
        assert manager._level_mix.mode == wiring.MODE_FIRST_LAST_N
        mover = manager._level_mix_mover
        assert mover.policy is None  # the runtime created no policy of its own
        assert mover.reader is not None  # the family's codec provider reached the manager and its reader
        assert method.kv is None and not method.executor_driven
        calls = _record_hooks(method)

        # main's bind (create_py_executor_resources).
        method.bind_kv_cache_managers(manager)
        assert method.executor_driven and method.kv is not None and method.kv_cache_manager is manager
        assert manager.kv_compression_manages_history is False  # generated blocks are still committed
        assert (method.first_n, method.keep_last, method.first_block) == (FIRST_N, mover.keep_last, FIRST_N // BLOCK)
        events = mover.policy
        assert isinstance(events, ManagerEvents) and events.method is method  # the manager tells four events only
        state = mover.state()
        assert state["policy"] == "first_last_n" and state["policy_driver"] == "executor"
        assert state["policy_class"] == "FirstLastNPolicy" and state["executor_passes"] == 0

        pages = _Pages(manager, 20261232)
        request = _request(1, list(range(1000, 1000 + 20 * BLOCK)))
        # One executor pass of a one-chunk prefill.
        _prefill_chunk(manager, request, 20 * BLOCK)  # the scheduler: the KV cache, the chunk's blocks
        # The scheduler's pass: the manager tells the method its own events (the admission and the resume of
        # the new KV cache, where its hook delivery has them) and never a step hook.
        assert set(calls) <= {"on_admission", "on_request_resumed"}
        assert calls.count("on_admission") == (1 if hasattr(KvLevelPolicy, "on_admission") else 0)
        del calls[:]
        batch = _context_batch([request])
        method.prepare_resources(batch)  # resource_manager.prepare_resources
        assert calls == ["on_request_init", "on_generation_step_begin"]
        pages.write_new_blocks(1)  # the forward
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)  # the manager's own update: the commits
        torch.cuda.synchronize()
        # The manager does not drive a method of the executor: nothing moved, no hook was delivered.
        assert _levels(method, request) == ["gpu.hi"] * 20 and calls == ["on_request_init", "on_generation_step_begin"]
        assert mover.pages_moved == 0
        method.update_resources(batch)  # resource_manager.update_resources: the step end
        torch.cuda.synchronize()
        assert calls[2:] == ["on_step_end", "on_context_step_end", "on_generation_step_end"]
        # Blocks 2..17 are outside the first 64 and the last 64 committed tokens: the pages today's
        # manager-driven policy moves (test_level_mix_config.test_first_last_n_moves_through_the_policy_object).
        assert _levels(method, request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        pages.check([1], 20)
        state = mover.state()
        assert state["pages_moved"] == 16 and state["move_calls"] == 1 and state["left_behind_blocks"] == 0
        assert state["migration_op_pages"]["ENCODE_LOW"] == 16 and state["migration_op_pages"]["DECODE_LOW"] == 0
        assert state["device_level_moves"] == [16, 0]
        assert (state["executor_passes"], state["executor_prepare_calls"]) == (1, 1)

        # Generation passes: one more block fills, and leaves the window when 64 newer tokens are committed.
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        del calls[:]
        for step in range(1, 2 * BLOCK + 1):
            batch = _generation_batch([request])
            method.prepare_resources(batch)
            assert manager.try_allocate_generation(request)  # the next step, before this one's update
            request.add_new_token(9, 0)
            pages.write_new_blocks(1)
            moved = mover.pages_moved
            manager.update_resources(batch, SimpleNamespace())
            assert mover.pages_moved == moved, step  # the manager's own update moves nothing
            method.update_resources(batch, SimpleNamespace())
            torch.cuda.synchronize()
        assert calls[:3] == ["on_generation_step_begin", "on_step_end", "on_generation_step_end"]
        assert calls.count("on_step_end") == calls.count("on_generation_step_end") == 2 * BLOCK
        assert "on_request_init" not in calls and "on_context_step_end" not in calls
        assert _levels(method, request)[:20] == ["gpu.hi"] * 2 + ["gpu.lo"] * 18
        assert mover.state()["pages_moved"] == 18
        pages.check([1], 21)

        # The end of the request: main's free_resources first, then the manager closes the KV cache.
        del calls[:]
        method.free_resources(request)
        manager.free_resources(request)
        assert calls[0] == "on_request_finish" and calls.count("on_request_finish") == 1
        assert "forget_request" in calls and "on_locks_released" in calls
        assert not method._covered_end and not method._left_behind
        state = mover.state()
        assert state["executor_free_calls"] == 1 and state["executor_passes"] == 1 + 2 * BLOCK

        # Teardown (KvCacheCreator.teardown_managers): the method first, then the managers.
        method.shutdown()
        assert method.kv is None and method.kv_cache_manager is None and events.method is None
        del calls[:]
        method.update_resources(_generation_batch([]))  # an unbound method does nothing
        assert calls == [] and events.stats() == {}
    finally:
        manager.shutdown()


@needs_gpu
def test_the_same_pages_move_as_with_todays_spelling():
    """The method object of main's factory moves exactly what the policy the level-mix runtime creates from
    ``level_mix.mode`` moves, step by step, on two managers that see the same requests."""
    _, method, new = _built_with_method(
        {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}, {"mode": "first_last_n", "gpu_lo_fraction": 0.5}
    )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    old = None
    try:
        method.bind_kv_cache_managers(new)
        old = _dsa_manager(
            kv_cache_config=_kv({"mode": "first_last_n", "gpu_lo_fraction": 0.5,
                                 "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}}),
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        )
        policy = old._level_mix_mover.policy
        assert type(policy) is FirstLastNPolicy and not policy.executor_driven
        if hasattr(method.kv, "matrix"):
            # One transition matrix, whichever way the method was named: the base default plus the one cell
            # the class defines (gpu.hi -> gpu.lo, algorithm).
            assert method.kv.matrix.to_dict() == policy.kv.matrix.to_dict()
            assert method.kv.transition("gpu.hi", "gpu.lo")[0] == "algorithm"
            assert not method.kv.transfer_allowed("gpu.lo", "gpu.hi")
        pages = {"new": _Pages(new, 20261233), "old": _Pages(old, 20261233)}
        requests = {}
        for name, manager in (("new", new), ("old", old)):
            # Two requests, the second one's prompt in two chunks.
            first = _request(1, list(range(1000, 1000 + 10 * BLOCK)))
            second = _request(2, list(range(5000, 5000 + 16 * BLOCK)))
            requests[name] = (first, second)
            for chunk in (8 * BLOCK, 8 * BLOCK):
                scheduled = [request for request in (first, second) if request.context_remaining_length > 0]
                for request in scheduled:
                    _prefill_chunk(manager, request, chunk)
                batch = _context_batch(scheduled)
                if name == "new":
                    method.prepare_resources(batch)
                for request in scheduled:
                    pages[name].write_new_blocks(request.py_request_id)
                    request.move_to_next_context_chunk()
                manager.update_context_resources(batch)
                torch.cuda.synchronize()
                if name == "new":
                    method.update_resources(batch)
                    torch.cuda.synchronize()
        for index in (0, 1):
            assert _levels(method, requests["new"][index]) == _levels(policy, requests["old"][index]), index
        assert _levels(method, requests["new"][1]) == ["gpu.hi"] * 2 + ["gpu.lo"] * 12 + ["gpu.hi"] * 2
        new_state, old_state = new._level_mix_mover.state(), old._level_mix_mover.state()
        for key in ("pages_moved", "left_behind_blocks", "level0_pages_in_use", "level1_pages_in_use", "migration_op_pages", "device_level_moves"):
            assert new_state[key] == old_state[key], key
        assert new_state["pages_moved"] == 6 + 12 and new_state["policy"] == old_state["policy"] == "first_last_n"
        pages["new"].check([1, 2], 16)
        pages["old"].check([1, 2], 16)
        for name, manager in (("new", new), ("old", old)):
            for request in requests[name]:
                if name == "new":
                    method.free_resources(request)
                manager.free_resources(request)
    finally:
        new.shutdown()
        if old is not None:
            old.shutdown()


@needs_gpu
def test_the_manager_tells_an_executor_driven_method_its_four_events():
    """Admission, resume, suspension and the closing of a KV cache happen inside the scheduler's pass: the
    manager's runtime tells them to the method; it never delivers a step hook to it."""
    _, method, manager = _built_with_method(
        {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N}, {"mode": "first_last_n", "gpu_lo_fraction": 0.5}
    )
    try:
        method.bind_kv_cache_managers(manager)
        calls = _record_hooks(method)
        pages = _Pages(manager, 20261234)
        request = _request(1, list(range(1000, 1000 + 12 * BLOCK)))
        _prefill_chunk(manager, request, 12 * BLOCK)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        pages.write_new_blocks(1)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        method.update_resources(batch)
        torch.cuda.synchronize()
        assert _levels(method, request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 8 + ["gpu.hi"] * 2
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        del calls[:]
        releases = method._releases
        # The scheduler suspends the request and resumes it.
        manager.suspend_request(request)
        assert "on_locks_released" in calls and method._releases == releases + 1
        if hasattr(KvLevelPolicy, "on_request_suspended"):
            assert calls.count("on_request_suspended") == 1
        assert not any(name in calls for name in ("on_step_end", "on_request_init", "on_generation_step_end"))
        del calls[:]
        assert manager.try_allocate_generation(request)  # resumes
        assert "on_request_resumed" in calls
        assert not any(name in calls for name in ("on_step_end", "on_request_init", "on_generation_step_end"))
        pages.check([1], 12)
        # The KV cache is closed without a finished request (a first chunk the scheduler gave back is the
        # same call): the method forgets the request although main's free_resources never ran.
        del calls[:]
        manager.free_resources(request)
        assert "forget_request" in calls and "on_request_finish" not in calls
        assert not method._covered_end
    finally:
        manager.shutdown()


class _ScriptedSelection:
    """A selection source that reports the same blocks every step."""

    def __init__(self, blocks):
        self.blocks = blocks

    def selected_blocks(self, scheduled_batch):
        return {request.py_request_id: self.blocks for request in scheduled_batch.generation_requests}


@needs_gpu
def test_least_recently_selected_through_the_same_path():
    """The hot / cold method, named in ``kv_cache_compression_config``: main's factory builds it without a
    selection source, it takes the one of the manager's reader at main's bind, and main's
    ``on_generation_step_end`` (the real batch of the pass) drives its rounds."""
    from tensorrt_llm._torch.kv_cache_compression.level_policy import LeastRecentlySelectedPolicy
    from tensorrt_llm._torch.kv_cache_compression.level_policy.dsa_selection import DsaSelectionSource

    _, method, manager = _built_with_method(
        {
            "algorithm": "least_recently_selected",
            "hot_fraction": 0.0,
            "period": 2,
            "sample_period": 1,
            "max_blocks_per_round": 4,
            "protect_first_n": FIRST_N,
            "protect_last_n": LAST_N,
        },
        {"mode": "policy", "policy": {"name": "none"}, "gpu_lo_fraction": 0.5},
    )
    try:
        mover = manager._level_mix_mover
        assert type(method) is LeastRecentlySelectedPolicy and manager._level_method is method
        assert manager._level_mix.mode == wiring.MODE_POLICY and mover.policy is None
        method.bind_kv_cache_managers(manager)
        assert method.executor_driven and isinstance(mover.policy, ManagerEvents)
        assert isinstance(method._source, DsaSelectionSource)  # the selection the manager's reader counts
        # The one cell the class defines is in the manager's matrix (mode `policy` names no policy of its own).
        assert method.kv.transition("gpu.hi", "gpu.lo")[0] == "algorithm"
        assert not method.kv.transfer_allowed("gpu.lo", "gpu.hi")
        calls = _record_hooks(method)
        pages = _Pages(manager, 20261236)
        request = _request(1, list(range(1000, 1000 + 20 * BLOCK)), max_new_tokens=64)
        _prefill_chunk(manager, request, 20 * BLOCK)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        pages.write_new_blocks(1)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        method.update_resources(batch)
        torch.cuda.synchronize()
        assert calls.count("on_request_init") == 1 and 1 in method._records
        assert _levels(method, request) == ["gpu.hi"] * 20  # nothing moves at prefill
        # Sparse attention keeps selecting blocks 2..9: the method moves the others, coldest (never selected,
        # earliest) first, four per round, and never the protected head and tail.
        method._source = _ScriptedSelection(list(range(2, 10)))
        _start_generation(request)
        assert manager.try_allocate_generation(request)
        seen = []
        for step in range(1, 5):
            batch = _generation_batch([request])
            method.prepare_resources(batch)
            assert manager.try_allocate_generation(request)
            request.add_new_token(9, 0)
            pages.write_new_blocks(1)
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
            torch.cuda.synchronize()
            moved = [block for block, level in enumerate(_levels(method, request)) if level == "gpu.lo"]
            seen.append(len(moved))
            assert moved == list(range(10, 10 + len(moved))), (step, moved)  # the never-selected blocks, in order
            pages.check([1], 21)
        # Main's cycle calls on_generation_step_end every pass (the prefill pass too): a round every second pass.
        assert sorted(set(seen)) == [4, 8] and seen == sorted(seen), seen
        state = mover.state()
        assert state["policy"] == "least_recently_selected" and state["policy_driver"] == "executor"
        assert state["pages_moved"] == 8 and state["policy_blocks_moved"] == 8
        assert state["migration_op_pages"]["ENCODE_LOW"] == 8 and state["level0_restored_pages"] == 0
        assert calls.count("on_generation_step_end") == 5 and calls.count("on_step_end") == 5
        method.free_resources(request)
        manager.free_resources(request)
        assert not method._records
    finally:
        manager.shutdown()


@needs_gpu
def test_mains_second_door_a_ready_object_bound_to_a_built_manager():
    """Main's second door (``extra_resource_managers``): a ready object under KV_CACHE_COMPRESSION_MANAGER,
    with ``executor_driven`` set, is bound to a manager that was built without it and driven by the
    executor's cycle: every hook arrives once. It uses the levels and cells the manager has (here the
    gpu.lo of ``no_requant_cold_page``; the cell gpu.hi -> gpu.lo the object moves blocks along is named in
    ``level_mix.rules.transitions``: the native matrix is fixed when the manager is built, so a cell cannot
    be added at the bind)."""
    manager = _dsa_manager(
        kv_cache_config=_kv(
            {
                "mode": "no_requant_cold_page",
                "gpu_lo_fraction": 0.5,
                "rules": {"transitions": {"gpu.hi->gpu.lo": "both"}},
            },
            host_bytes=64 << 20,
        ),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        mover = manager._level_mix_mover
        # A policy bound by hand and never cycled is driven by the manager (a manager without an executor).
        by_hand = FirstLastNPolicy(FirstLastNLevelPolicyConfig(first_n=FIRST_N, last_n=LAST_N))
        by_hand.bind_kv_cache_managers(manager)
        assert manager._level_method is None and not by_hand.executor_driven and mover.policy is by_hand
        # The first call of the executor's cycle makes the cycle its driver: the manager keeps the events only.
        by_hand.prepare_resources(_context_batch([]))
        assert by_hand.executor_driven and isinstance(mover.policy, ManagerEvents) and mover.policy.method is by_hand
        by_hand.shutdown()

        policy = FirstLastNPolicy(FirstLastNLevelPolicyConfig(first_n=FIRST_N, last_n=LAST_N))
        policy.executor_driven = True  # what is put into extra_resource_managers
        policy.bind_kv_cache_managers(manager)  # create_py_executor_resources
        assert isinstance(mover.policy, ManagerEvents) and mover.policy.method is policy
        calls = _record_hooks(policy)
        pages = _Pages(manager, 20261235)
        request = _request(1, list(range(1000, 1000 + 12 * BLOCK)))
        _prefill_chunk(manager, request, 12 * BLOCK)
        batch = _context_batch([request])
        policy.prepare_resources(batch)
        pages.write_new_blocks(1)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        torch.cuda.synchronize()
        assert _levels(policy, request) == ["gpu.hi"] * 12 and "on_step_end" not in calls
        policy.update_resources(batch)
        torch.cuda.synchronize()
        assert _levels(policy, request) == ["gpu.hi"] * 2 + ["gpu.lo"] * 8 + ["gpu.hi"] * 2
        assert calls.count("on_step_end") == 1 and calls.count("on_request_init") == 1
        pages.check([1], 12)
        policy.free_resources(request)
        manager.free_resources(request)
        assert calls.count("on_request_finish") == 1
    finally:
        manager.shutdown()


def _prefill_pass(manager, method, pages, request, chunk, share_from=None):
    """One executor pass of a prefill chunk of one request, with the method's part of the resource cycle."""
    _prefill_chunk(manager, request, chunk)
    batch = _context_batch([request])
    method.prepare_resources(batch)
    pages.write_new_blocks(request.py_request_id, share_from=share_from)
    request.move_to_next_context_chunk()
    manager.update_context_resources(batch)
    method.update_resources(batch)
    torch.cuda.synchronize()


@needs_gpu
def test_four_levels_under_memory_pressure_with_the_method_of_the_factory():
    """The scenario of ``test_level_mix_config.test_four_levels_keep_fp8_blocks_through_the_host`` with the
    method named in ``kv_cache_compression_config`` and driven by the executor's cycle: under memory pressure
    the kept first / last blocks go gpu.hi -> host.hi and return to gpu.hi unchanged; the blocks the method
    moved go gpu.lo -> host.lo and return to gpu.lo by plain copies. Nothing is decoded, nothing is encoded
    twice. Memory pressure itself never calls the method."""
    _, method, manager = _built_with_method(
        {"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
        {"mode": "first_last_n", "gpu_lo_fraction": 0.5, "host_lo_fraction": 0.5},
        max_tokens=1536,
        host_bytes=96 << 20,
    )
    try:
        method.bind_kv_cache_managers(manager)
        mover = manager._level_mix_mover
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        calls = _record_hooks(method)
        pages = _Pages(manager, 20261238)
        prompt = list(range(1000, 1000 + 20 * BLOCK))
        first = _request(1, prompt)
        _prefill_pass(manager, method, pages, first, 20 * BLOCK)
        assert _levels(method, first) == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        pages.check([1], 20)
        method.free_resources(first)
        manager.free_resources(first)
        # Fillers push the finished prompt off the GPU: each is prefilled, moved by the method, and ended.
        capacity = manager._level_mix_capacity
        fillers = 2 * (capacity.level0_blocks + capacity.level1_blocks) // 12 + 4
        for index in range(fillers):
            filler = _request(100 + index, [100000 * (100 + index) + token for token in range(12 * BLOCK)])
            _prefill_pass(manager, method, pages, filler, 12 * BLOCK)
            method.free_resources(filler)
            manager.free_resources(filler)
        torch.cuda.synchronize()
        before = mover.state()
        # The same prompt and 16 new tokens: 20 whole blocks are reused.
        second = _request(2, prompt + list(range(5, 21)))
        _prefill_chunk(manager, second, 21 * BLOCK)
        by_level = [int(tokens) for tokens in manager.kv_cache_map[2].cached_tokens_by_level]
        batch = _context_batch([second])
        method.prepare_resources(batch)
        pages.write_new_blocks(2, share_from=1)
        # Where the prompt was when the second request matched it: the kept 4 blocks in host.hi, the 16 moved
        # blocks in host.lo, nothing left on the GPU. Every reused block is back on the GPU with what request
        # 1 wrote: the kept head and tail in gpu.hi byte for byte, the moved blocks in gpu.lo.
        assert by_level == [0, 0, 4 * BLOCK, 16 * BLOCK]
        assert _levels(method, second)[:20] == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        pages.check([2], 21)
        second.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        method.update_resources(batch)
        torch.cuda.synchronize()
        pages.check([2], 21)
        after = mover.state()
        ops_before, ops = before["migration_op_pages"], after["migration_op_pages"]
        assert ops["DECODE_HIGH"] - ops_before["DECODE_HIGH"] == 4  # the kept blocks came back unpacked
        assert ops["DECODE_LOW"] == 0  # no record page was ever decoded
        assert ops["RAW_COPY"] - ops_before["RAW_COPY"] >= 16  # host.lo -> gpu.lo
        # Every low page was encoded exactly once: by the method's transfer out of gpu.hi.
        assert ops["ENCODE_LOW"] == after["pages_moved"] == after["device_level_moves"][0]
        assert after["policy_driver"] == "executor" and after["left_behind_blocks"] == 0
        # Pressure did all of this without one call of the method outside its cycle.
        assert set(calls) <= {
            "on_admission", "on_request_resumed", "on_request_suspended", "on_locks_released", "forget_request",
            "on_request_init", "on_generation_step_begin", "on_step_end", "on_context_step_end",
            "on_generation_step_end", "on_request_finish",
        }
        assert calls.count("on_step_end") == fillers + 2 and "on_level_pressure" not in calls
        method.free_resources(second)
        manager.free_resources(second)
    finally:
        manager.shutdown()


@needs_gpu
def test_on_level_pressure_is_polled_after_the_fact():
    """Memory pressure is the engine's own: it never calls a method. A method that overrides
    ``on_level_pressure`` is told afterwards, from counters the cycle polls, what pressure moved."""
    from test_level_mix_config import _fill_and_free

    class Listener(KvLevelPolicy):
        def __init__(self, config):
            super().__init__(config)
            self.events = []

        def on_level_pressure(self, event, **kwargs):
            self.events.append(event)

    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5}, max_tokens=1536, host_bytes=96 << 20),
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
    )
    try:
        listener = Listener(NoLevelPolicyConfig())
        listener.executor_driven = True
        listener.bind_kv_cache_managers(manager)
        assert listener.kv is not None and listener._listens_to_pressure()
        empty = _context_batch([])
        listener.update_resources(empty)  # the first poll only takes the counters
        assert listener.events == []
        capacity = manager._level_mix_capacity
        fillers = 2 * (capacity.level0_blocks + capacity.level1_blocks) // 12 + 4
        _fill_and_free(manager, _Pages(manager, 20261237), 100, fillers)  # pages fall gpu.hi -> gpu.lo -> host.lo
        listener.update_resources(empty)
        assert len(listener.events) == 1 and listener.driver_stats()["pressure_events"] == 1
        event = listener.events[0]
        down = {(src, dst): pages for (src, dst, _group), pages in event.moved.items()}
        assert down.get(("gpu.hi", "gpu.lo"), 0) > 0 and down.get(("gpu.lo", "host.lo"), 0) > 0, event
        listener.update_resources(empty)  # nothing happened since
        assert len(listener.events) == 1
        # A method that does not override the hook is not polled at all.
        assert not FirstLastNPolicy(FirstLastNLevelPolicyConfig())._listens_to_pressure()
    finally:
        manager.shutdown()


@needs_gpu
def test_a_method_is_inactive_on_a_manager_without_a_level_table():
    """The KV cache estimation build, a model family that runs with main's tiers, the switch turned off: the
    manager built no level table. Main binds the method all the same; it stays inactive and nothing is
    delivered, so the engine runs exactly as without it."""
    args = _args({"algorithm": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N})
    kv_cache_config = args.kv_cache_config
    method = create_kv_cache_compression_manager(
        args.kv_cache_compression_config, model_engine=_engine(), kv_cache_config=kv_cache_config
    )
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True, method=method)
    method.codec_provider = codec.LevelMixRecordCodecProvider()
    manager = _dsa_manager(kv_cache_config=kv_cache_config, cold_page_codec_provider=method, is_estimating_kv_cache=True)
    try:
        assert manager._level_method is method and manager._level_mix is None and manager._level_mix_mover is None
        calls = _record_hooks(method)
        method.bind_kv_cache_managers(manager)
        assert method.executor_driven and method.kv is None
        request = _request(1, list(range(1000, 1000 + 4 * BLOCK)))
        _prefill_chunk(manager, request, 4 * BLOCK)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        method.update_resources(batch)
        method.free_resources(request)
        manager.free_resources(request)
        assert calls == []
        assert method.driver_stats()["executor_passes"] == 0
        method.shutdown()
    finally:
        manager.shutdown()


# ---- the declarations and the data of the API (no GPU) ----------------------------------------------------------


def test_declarations_and_step_info():
    assert method_cells(FirstLastNPolicy) == {("gpu.hi", "gpu.lo"): "algorithm"}

    class Both(KvLevelPolicy):
        requires_transfers = (("gpu.hi", "gpu.lo"),)
        transition_overrides = {("gpu.hi", "gpu.lo"): "both", ("gpu.lo", "gpu.hi"): "return"}

    assert method_cells(Both) == {("gpu.hi", "gpu.lo"): "both", ("gpu.lo", "gpu.hi"): "return"}
    # The base class defines the cells of its own requires_transfers (none once it is today's engine).
    assert method_cells(KvLevelPolicy) == {tuple(pair): "algorithm" for pair in KvLevelPolicy.requires_transfers}
    assert LevelMethodExposure.kernel_writes == ("gpu.hi",) and LevelMethodExposure.kernel_reads == ("gpu.hi",)
    step = StepInfo(3, "batch")
    assert (step.index, step.scheduled_batch) == (3, "batch")
    # What the builder and the KV cache manager recognise a level method by is a mark on the CLASS (of the
    # object and of its config): an object that answers every attribute, like the Mock providers of main's
    # own tests (test_kvcm2_integration.py: test_cold_codec_provider_*), is not taken for one.
    from unittest.mock import Mock

    assert getattr(type(FirstLastNPolicy(FirstLastNLevelConfig())), "is_level_method", False) is True
    assert getattr(type(FirstLastNLevelConfig()), "is_level_method", False) is True
    assert not getattr(type(Mock(mixed_precision_high_window=None)), "is_level_method", False)
    assert not getattr(type(ColdPageQuantizationCompressionConfig()), "is_level_method", False)
    assert not getattr(type(None), "is_level_method", False)

    # The cycle of an unbound method is a no-op (main may call it for the estimation build).
    method = FirstLastNPolicy(FirstLastNLevelConfig())
    method.prepare_resources(SimpleNamespace())
    method.update_resources(SimpleNamespace())
    method.free_resources(SimpleNamespace())
    assert method.driver_stats() == {
        "policy_class": "FirstLastNPolicy",
        "policy_driver": "manager",
        "executor_passes": 0,
        "executor_prepare_calls": 0,
        "executor_free_calls": 0,
        "pressure_events": 0,
    }
    # A reserved declaration is refused at main's bind.
    class WritesLow(KvLevelPolicy):
        kernel_writes = ("gpu.hi", "gpu.lo")

    writes_low = WritesLow(FirstLastNLevelConfig())
    manager = SimpleNamespace(_level_method=writes_low, _level_mix=object(), _level_mix_mover=None)
    with pytest.raises(ValueError, match="new tokens are written to gpu.hi only"):
        writes_low._bind_as_level_method(manager)
    # A manager that was not built with the object: not main's hand-over (the policy is bound by hand).
    assert WritesLow(FirstLastNLevelConfig())._bind_as_level_method(SimpleNamespace(_level_method=None)) is False
