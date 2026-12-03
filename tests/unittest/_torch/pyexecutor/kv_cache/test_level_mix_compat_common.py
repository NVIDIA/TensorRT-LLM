# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the level-mix COMPATIBILITY tests (``test_level_mix_compat_*.py``). No test lives here.

What those tests are for: requirement Rd, "the other mechanisms of the KV cache manager stay compatible". Every
mechanism of KV cache manager V2 is exercised on REAL manager classes in three arms and the outcome is recorded:

- ``nothing``       nothing configured: the reference (main's manager).
- ``cold_page``     a level method that builds NO low GPU level (cold page offloading: gpu.hi, host.lo).
- ``first_last_n``  a level method that builds gpu.lo (mixed precision first N / last N, single copy).

Manager classes ("families"): ``glm52`` = ``DSACacheManagerV2`` (GLM-5.2's class), ``dsv4`` =
``DeepseekV4CacheManager`` (DeepSeek-V4-Flash's class), ``dense`` = the plain ``KVCacheManagerV2``, ``k3`` =
``KimiK3HybridCacheManager`` (Kimi K3's class: recurrent state next to MLA attention; the hybrid class that
DOES build gpu.lo), built from the checkpoint's configuration without a model.

The managers are built the way the executor builds them: the mode of the class is decided and exported, the
executor's own builder (``KvCacheCreator._create_kv_cache_compression_manager``) makes the codec provider the
class names, or the level method object (main's cold-page window is an option of the cold-page method), then the
manager is constructed and a method object is bound and driven by the resource cycle.

Every test states what it saw through ``record(...)``: one line per (mechanism, family, arm) with the status

- ``WORKS``      the mechanism does what the reference does (bytes or state equal where they must be),
- ``REFUSED``    the manager (or the argument check) does not start; the exact message is kept,
- ``DIFFERENT``  it runs and something differs from the reference; the detail says what,
- ``NARROWED``   the family runs the arm with main's levels only (no low-precision level was built),
- ``BROKEN``     a wrong result or a crash,

together with the UTC time and the tree state the launcher recorded for the run (``provenance.log``). The lines
go to ``<run directory>/compat-records.jsonl`` and to stdout (``COMPAT {...}``).

The tests assert TODAY'S behaviour. A refusal or a difference that should go carries a comment ``TO FIX: ...``;
such a test fails loudly when the product changes, and its expectation is then updated together with the note
``notes/compat-by-tests.md`` of the level-mix project.
"""

import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

# The other test modules of this directory (helpers some compatibility tests borrow) when this file is run from
# a scratch directory: the launcher's working directory is the tests/ directory of its snapshot.
_KV_TESTS = os.path.join(os.getcwd(), "unittest", "_torch", "pyexecutor", "kv_cache")
if os.path.isdir(_KV_TESTS) and _KV_TESTS not in sys.path:
    sys.path.append(_KV_TESTS)

# A low GPU level is read by the SM100-family attention paths only; main's NVFP4 cold-page codec too.
needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)

ENV = level_mix_switch.LEVEL_MIX_ENV
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
ARMS = ("nothing", "cold_page", "first_last_n")
FAMILY_NAMES = ("glm52", "dsv4", "dense", "k3")
#: The families with recurrent state. Such a manager reuses a prefix only up to a state snapshot (these tests
#: take one at the end of the prompt) and commits what a request generates only at snapshot points.
HYBRID = ("k3",)
PROJECT = "/home/scratch.tianruih_coreai/level-mix-20261201"


# ---- the record ------------------------------------------------------------------------------------------------------


def _tree_state():
    """What the launcher recorded for this run: the UTC start, the built C++ state and the Python + tests state
    (``runs/<run>/provenance.log``). Outside the launcher: "unknown"."""
    run = os.environ.get("OUT_NAME")
    state = {"run": run or "unknown"}
    path = os.path.join(PROJECT, "runs", run, "provenance.log") if run else None
    if path and os.path.isfile(path):
        with open(path) as handle:
            lines = handle.read().splitlines()
        state["run_started"] = lines[0] if lines else "unknown"
        for line in lines:
            if "built cpp source state" in line:
                state["cpp"] = line.split("built cpp source state", 1)[1].split()[-1][:12]
            if line.startswith("python+tests state"):
                state["python_tests"] = line.split()[-1][:12]
    return state


_TREE = None


def record(mechanism, family, arm, status, detail="", **extra):
    """State what a test saw: one line for the table of ``notes/compat-by-tests.md``."""
    global _TREE
    if _TREE is None:
        _TREE = _tree_state()
    entry = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mechanism": mechanism,
        "family": family,
        "arm": arm,
        "status": status,
        "detail": str(detail),
        "test": os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0],
        "tree": _TREE,
    }
    entry.update(extra)
    line = json.dumps(entry, default=str)
    print("COMPAT " + line)
    run = os.environ.get("OUT_NAME")
    if run and os.path.isdir(os.path.join(PROJECT, "runs", run)):
        with open(os.path.join(PROJECT, "runs", run, "compat-records.jsonl"), "a") as handle:
            handle.write(line + "\n")
    return entry


# ---- the three arms and the three families ---------------------------------------------------------------------------


def reset_switch():
    level_mix_switch.apply_level_mix_config(None, reset=True)


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    reset_switch()
    yield
    reset_switch()


class Family:
    """One real manager class with a small shape, and what a test needs to drive it."""

    def __init__(self, name, block, kept_tokens, dtype, default_max_tokens, default_host_bytes, filler_blocks=None):
        self.name = name
        # Blocks of a filler prompt of the pressure scenarios (None: as many as the scenario's own prompt).
        self.filler_blocks = filler_blocks
        self.block = block  # tokens per block
        self.kept = kept_tokens  # first N = last N of the first-N / last-N arm
        self.dtype = dtype
        self.max_tokens = default_max_tokens
        self.host_bytes = default_host_bytes

    @property
    def cls(self):
        if self.name == "glm52":
            from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

            return DSACacheManagerV2
        if self.name == "dsv4":
            from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
                DeepseekV4CacheManager,
            )

            return DeepseekV4CacheManager
        if self.name == "k3":
            from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager

            return KimiK3HybridCacheManager
        return KVCacheManagerV2

    def level_mix(self, arm, **fields):
        """The ``kv_cache_config.level_mix`` of an arm (None: nothing configured)."""
        if arm == "nothing":
            return None
        if arm == "cold_page":
            return dict({"mode": "cold_page"}, **fields)
        if arm == "cold_page_raw":  # the same levels with the lossless page format: bytes can be compared
            return dict({"mode": "cold_page", "low_format": "raw"}, **fields)
        if arm == "no_requant_cold_page":
            return dict({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4}, **fields)
        assert arm == "first_last_n", arm
        policy = {"name": "first_last_n", "first_n": self.kept, "last_n": self.kept}
        return dict({"mode": "first_last_n", "gpu_lo_fraction": 0.5, "policy": policy}, **fields)

    def pressure_level_mix(self, arm):
        """The arm's ``level_mix`` for a memory-pressure scenario. DeepSeek-V4's sliding-window life cycles
        hold no slots in gpu.lo, so the compressed history has all of that level: with half of the GPU budget
        it would take thousands of filler blocks to fill it. A small gpu.lo keeps the fillers few (as
        ``test_level_mix_modes.py`` does)."""
        if arm == "first_last_n" and self.name == "dsv4":
            return self.level_mix(arm, gpu_lo_fraction=0.04)
        return self.level_mix(arm)

    def options(self, kv_cache_config, provider, **overrides):
        """The constructor arguments of the family's manager."""
        if self.name == "glm52":
            options = dict(
                kv_cache_config=kv_cache_config,
                kv_cache_type=CacheType.SELFKONLY,
                num_layers=2,
                num_kv_heads=1,
                head_dim=576,
                tokens_per_block=self.block,
                max_seq_len=2048,
                max_batch_size=2,
                mapping=Mapping(),
                dtype=self.dtype,
                enable_stats=True,
                sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256),
                pretrained_config=SimpleNamespace(num_hidden_layers=2),
                cold_page_codec_provider=provider,
            )
        elif self.name == "dsv4":
            options = dict(
                kv_cache_config=kv_cache_config,
                kv_cache_type=CacheType.SELFKONLY,
                num_layers=3,
                num_kv_heads=1,
                head_dim=512,
                tokens_per_block=self.block,
                max_seq_len=1024,
                max_batch_size=2,
                max_input_len=1024,
                mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
                dtype=self.dtype,
                compressor_dtype=DataType.FLOAT,
                vocab_size=129280,
                max_num_tokens=2050,
                sparse_attn_config=DeepSeekV4SparseAttentionConfig(
                    index_n_heads=64,
                    index_head_dim=128,
                    window_size=self.block,
                    compress_ratios=[1, 4, 128],
                    index_topk=512,
                    skip_indexer_for_short_seqs=False,
                ),
                cold_page_codec_provider=provider,
                enable_stats=True,
            )
        else:
            options = dict(
                kv_cache_config=kv_cache_config,
                kv_cache_type=CacheType.SELF,
                num_layers=2,
                num_kv_heads=2,
                head_dim=64,
                tokens_per_block=self.block,
                max_seq_len=2048,
                max_batch_size=2,
                mapping=Mapping(),
                dtype=self.dtype,
                enable_stats=True,
                cold_page_codec_provider=provider,
            )
        options.update(overrides)
        return options


FAMILIES = {
    "glm52": Family("glm52", 32, 64, DataType.FP8, 16384, 64 << 20),
    "dsv4": Family("dsv4", 128, 128, DataType.FP8, 8192, 256 << 20),
    "dense": Family("dense", 32, 64, DataType.FP8, 4096, 64 << 20),
    # Kimi K3's class as the executor builds it for the checkpoint's configuration (93 layers: 24 MLA layers,
    # 69 KDA layers whose recurrent state is one 450 MB slot per request; blocks of 64 tokens; FP8 KV).
    # Long filler prompts: every prompt leaves one 450 MB state snapshot below the GPU, and the host (12 GiB)
    # must hold the snapshots of all of them, so a prompt is pushed off the GPU with few, long fillers.
    "k3": Family("k3", 64, 64, DataType.FP8, 12288, 12 << 30, filler_blocks=15),
}
#: The families whose managers are built by calling the class (the others have a builder of their own).
CONSTRUCTED = ("glm52", "dsv4", "dense")


def _engine():
    """What the cold-page codec factory reads of a model engine."""
    pretrained_config = SimpleNamespace(model_type="plain", architectures=[])
    return SimpleNamespace(
        mapping=SimpleNamespace(has_cp_helix=lambda: False),
        spec_config=None,
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=pretrained_config, quant_config=None)),
    )


def kv_config(family, arm, level_mix="arm", **fields):
    """The KV cache configuration of an arm. ``level_mix="arm"``: the arm's own; anything else is taken as it
    is (a dict with more fields, or None)."""
    family = FAMILIES[family] if isinstance(family, str) else family
    fields.setdefault("enable_block_reuse", True)
    fields.setdefault("max_tokens", family.max_tokens)
    fields.setdefault("host_cache_size", family.host_bytes)
    if family.name == "dsv4":
        fields.setdefault("event_buffer_max_size", 0)
    if family.name == "k3":
        # The tree's Kimi K3 recipes: blocks of 64 tokens, a recurrent-state snapshot at the prompt end.
        from tensorrt_llm.llmapi.llm_args import MambaStateConfig

        fields.setdefault("tokens_per_block", family.block)
        fields.setdefault("use_kv_cache_manager_v2", True)
        fields.setdefault("mamba_state_config", MambaStateConfig(additional_snapshot_offsets_from_end=[0]))
    if level_mix == "arm":
        level_mix = family.level_mix(arm)
    return KvCacheConfig(level_mix=level_mix, **fields)


def _k3_model_config(spec_config=None, mapping=None):
    """What the executor reads of the Kimi K3 model configuration (FP8 KV), from the Kimi K3 test's helpers."""
    import test_level_mix_kimi_k3 as kimi_k3

    model_config = kimi_k3._model_config("fp8", spec_config)
    if mapping is not None:
        model_config.mapping = mapping
    return model_config


def _creator(kv_cache_config, manager_cls, compression_config, facts, engine):
    """``KvCacheCreator`` as far as it decides the levels and builds the compression manager: the executor's own
    code for "which codec provider, or which level method object, does the manager get"."""
    from tensorrt_llm._torch.pyexecutor import _util as util_mod

    creator = object.__new__(util_mod.KvCacheCreator)
    creator._llm_args = SimpleNamespace(kv_cache_compression_config=compression_config, attn_backend="TRTLLM")
    creator._model_engine = engine
    creator._cold_page_codec_provider = None
    creator._cold_page_codec_provider_built = False
    creator._kv_cache_manager_cls = manager_cls
    creator._level_mix_effective = None
    if level_mix_switch.level_mix_enabled():
        creator._level_mix_effective = wiring.export_effective_level_mix(kv_cache_config, manager_cls, facts)
    return creator


def _construct(family, kv_cache_config, provider, overrides):
    """The manager of a family: the class's constructor, or (Kimi K3) the executor's factory with the model
    configuration of the checkpoint."""
    if family.name in CONSTRUCTED:
        return family.cls(**family.options(kv_cache_config, provider, **overrides))
    from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager, get_kv_cache_manager_cls

    overrides = dict(overrides)
    spec_config = overrides.pop("spec_config", None)
    model_config = _k3_model_config(spec_config, overrides.pop("mapping", None))
    cls = get_kv_cache_manager_cls(model_config, kv_cache_config)
    assert cls is family.cls, cls
    options = dict(
        model_engine=None,
        kv_cache_manager_cls=cls,
        mapping=model_config.mapping,
        kv_cache_config=kv_cache_config,
        tokens_per_block=family.block,
        # Short requests: every prompt's recurrent-state snapshot is 450 MB, so the pressure scenarios must
        # push a prompt off the GPU with few filler prompts (the host has to hold a snapshot of each).
        max_seq_len=overrides.pop("max_seq_len", 1024),
        max_batch_size=2,
        spec_config=spec_config,
        sparse_attention_config=None,
        max_num_tokens=8192,
        max_beam_width=overrides.pop("max_beam_width", 1),
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=overrides.pop("is_draft", False),
        estimating_kv_cache=overrides.pop("is_estimating_kv_cache", False),
        enable_kv_cache_stats=True,
        # The executor hands every manager its execution stream.
        execution_stream=torch.cuda.Stream(),
        cold_page_codec_provider=provider,
    )
    options.update(overrides)  # enable_locality_domains, disable_overlap_scheduler, joint_kv_cache_reuse, ...
    return _create_kv_cache_manager(**options)


def build(family, arm, kv=None, level_mix="arm", compression_config=None, **overrides):
    """Build a family's manager in an arm the way the executor does: decide the mode of its class and export
    it, let the executor's builder (``KvCacheCreator._create_kv_cache_compression_manager``) make the codec
    provider the class names or the level method object, build the manager, and bind a method object (which
    the scenarios then drive through the resource cycle, see ``method_of``).

    ``kv``: fields of ``KvCacheConfig`` (``max_tokens``, ``host_cache_size``, ...). ``overrides``: constructor
    arguments of the manager (``max_beam_width``, ``enable_locality_domains``, ``mapping``, ...).
    """
    family = FAMILIES[family] if isinstance(family, str) else family
    kv_cache_config = kv_config(family, arm, level_mix=level_mix, **(kv or {}))
    reset_switch()
    level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
    provider = overrides.pop("cold_page_codec_provider", None)
    if provider is None and (compression_config is not None or level_mix_switch.level_mix_enabled()):
        # What the executor knows before a manager exists (PyTorchModelEngine / KvCacheCreator fill the same).
        mapping = overrides.get("mapping")
        more = {}
        engine = _engine()
        if family.name == "k3":
            more = dict(attn_backend_cls="TrtllmAttention", chunked_prefill=True)
            engine = SimpleNamespace(
                mapping=SimpleNamespace(has_cp_helix=lambda: bool(mapping is not None and mapping.has_cp_helix())),
                spec_config=None,
                model=SimpleNamespace(model_config=_k3_model_config(overrides.get("spec_config"), mapping)),
            )
        facts = LevelMixFacts(
            kv_cache_config=kv_cache_config,
            kv_dtype=overrides.get("dtype", family.dtype),
            attn_backend="TRTLLM",
            cp_helix=bool(mapping is not None and mapping.has_cp_helix()),
            spec_config=overrides.get("spec_config"),
            sparse_attention_config=overrides.get("sparse_attn_config", overrides.get("sparse_attention_config")),
            compression_config=compression_config,
            **more,
        )
        creator = _creator(kv_cache_config, family.cls, compression_config, facts, engine)
        provider = creator._create_kv_cache_compression_manager(kv_cache_config)
    manager = _construct(family, kv_cache_config, provider, overrides)
    if getattr(type(provider), "is_level_method", False):
        # A level method object (kv_cache_compression_config names it, or main's cold-page window made the
        # cold-page method one): main's bind, then the executor's resource cycle drives it.
        try:
            provider.bind_kv_cache_managers(manager)
        except BaseException:
            manager.shutdown()
            raise
        manager._compat_method = provider
    return manager


def method_of(manager):
    """The level method object the executor would drive in its resource cycle for this manager; None when the
    manager has none (nothing configured, a codec provider only, or the method the manager creates itself)."""
    return getattr(manager, "_compat_method", None)


def levels(manager):
    """The built levels as names, read off the native manager: "gpu.hi", "gpu.lo", "host.hi", ..."""
    native = manager.impl
    # CacheTier.GPU_MEM / HOST_MEM / DISK / REMOTE -> "gpu" / "host" / "disk" / "remote"
    tiers = [getattr(tier, "name", str(tier)).rsplit(".", 1)[-1].lower().split("_")[0] for tier in native.cache_tier_list]
    has_table = bool(native.has_level_table)
    names = []
    for index, tier in enumerate(tiers):
        precision = native.cache_precision(CacheLevel(index)) if has_table else HIGH
        names.append(f"{tier}.{'lo' if precision == LOW else 'hi'}")
    return tuple(names)


def facts_of(manager):
    """What a start-up test records about a built manager."""
    native = manager.impl
    effective = getattr(manager, "_level_mix_effective", None)
    return {
        "levels": levels(manager),
        "level_table": bool(native.has_level_table),
        "read_in_place_level": native.read_in_place_level,
        "requested_mode": getattr(effective, "requested_mode", None),
        "mode": getattr(effective, "mode", None),
        "reasons": list(getattr(effective, "reasons", []) or []),
    }


class Started:
    """The outcome of a start-up: a manager (``status`` WORKS or NARROWED) or a refusal (the exception)."""

    def __init__(self, family, arm, manager=None, error=None):
        self.family, self.arm, self.manager, self.error = family, arm, manager, error
        self.facts = facts_of(manager) if manager is not None else {}

    @property
    def refused(self):
        return self.error is not None

    @property
    def message(self):
        return "" if self.error is None else f"{type(self.error).__name__}: {self.error}"

    @property
    def status(self):
        if self.refused:
            return "REFUSED"
        if self.arm != "nothing" and not self.facts["level_table"]:
            return "NARROWED"
        return "WORKS"

    @property
    def detail(self):
        if self.refused:
            return self.message
        text = "levels " + ", ".join(self.facts["levels"])
        if self.status == "NARROWED" and self.facts["requested_mode"] is None:
            # A separate draft manager and the estimation build decide for themselves.
            text += " (this manager keeps main's levels: no level list)"
        elif self.status == "NARROWED":
            text += f" (asked {self.facts['requested_mode']}, runs {self.facts['mode']}: " + "; ".join(
                self.facts["reasons"]
            ) + ")"
        return text

    def close(self):
        if self.manager is not None:
            self.manager.shutdown()
            self.manager = None
        reset_switch()


def start(family, arm, **arguments):
    """Build a manager and say what happened; never raises for a refusal of the product."""
    try:
        return Started(family, arm, manager=build(family, arm, **arguments))
    except (NotImplementedError, ValueError, RuntimeError, AssertionError, TypeError) as error:
        reset_switch()
        return Started(family, arm, error=error)


# ---- driving a manager the way the executor does ---------------------------------------------------------------------


def request(request_id, tokens, max_new_tokens=64, **fields):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=list(tokens),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        **fields,
    )


def prompt(family, blocks, seed=1000, extra=0):
    """Token ids of a prompt of ``blocks`` whole blocks (+ ``extra`` tokens)."""
    family = FAMILIES[family] if isinstance(family, str) else family
    return [seed + token for token in range(blocks * family.block + extra)]


def context_batch(requests):
    batch = ScheduledRequests()
    for one in requests:
        batch.append_context_request(one)
    return batch


def generation_batch(requests):
    batch = ScheduledRequests()
    for one in requests:
        batch.generation_requests.append(one)
    return batch


def prefill(manager, one, chunk=None):
    """Scheduler side of one prefill chunk: create or resume the cache, allocate the chunk's tokens. Returns
    the request's KV cache. (A reused prefix comes back to the GPU here.)"""
    hybrid = hasattr(manager, "prepare_expect_snapshot_points")
    if hybrid:
        manager.prepare_expect_snapshot_points([one])  # a recurrent-state manager: where snapshots are taken
    assert manager.prepare_context(one)
    remaining = one.prompt_len - one.context_current_position
    one.context_chunk_size = remaining if chunk is None else min(chunk, remaining)
    assert manager.resize_context(one, one.context_chunk_size)
    batch = context_batch([one])
    # The executor commits the statistics of what it scheduled (reused / missed blocks, cached tokens by level).
    manager.commit_scheduled_kv_cache_stats(batch)
    if hybrid:
        manager.prepare_resources(batch)  # binds the request's state slot
    if method_of(manager) is not None:
        method_of(manager).prepare_resources(batch)
    torch.cuda.synchronize()  # copies of reused pages are queued on the manager's stream; tests write after them
    return manager.kv_cache_map[one.py_request_id]


def finish_context(manager, requests):
    """Executor side after the forward of a prefill step: advance the requests, commit, let a method move."""
    for one in requests:
        one.move_to_next_context_chunk()
    batch = context_batch(requests)
    manager.update_context_resources(batch)
    if method_of(manager) is not None:
        method_of(manager).update_resources(batch)
    torch.cuda.synchronize()


def start_generation(one, token=7):
    """The request's first sampled token: it leaves prefill."""
    one.state = LlmRequestState.GENERATION_IN_PROGRESS
    one.add_new_token(token, 0)
    one.py_num_accepted_draft_tokens = 0
    one.py_rewind_len = 0


def generate(manager, one, steps, token=11):
    """``steps`` generation steps of one request in the order of the overlap loop: allocate the step, the
    forward (nothing here), a new token, the manager's update."""
    for _ in range(steps):
        assert manager.try_allocate_generation(one)
        batch = generation_batch([one])
        if method_of(manager) is not None:
            method_of(manager).prepare_resources(batch)
        one.add_new_token(token, 0)
        manager.update_resources(batch)
        if method_of(manager) is not None:
            method_of(manager).update_resources(batch)
    torch.cuda.synchronize()


def end(manager, one):
    if method_of(manager) is not None:
        method_of(manager).free_resources(one)
    manager.free_resources(one)


def run_prompt(manager, one, pages=None, share_from=None):
    """Prefill a whole prompt in one step, write known bytes into its new level-0 pages, commit."""
    cache = prefill(manager, one)
    if pages is not None:
        pages.fill(one.py_request_id, share_from=share_from)
    finish_context(manager, [one])
    return cache


def history_groups(manager, cache):
    """The layer groups whose every block of this request has a page on the GPU (the full history; a sliding
    window keeps only its last blocks)."""
    state = getattr(manager, "ssm_layer_group_id", None)
    return [
        group
        for group, where in block_levels(manager, cache).items()
        if where and "-" not in where and (state is None or group != int(state))
    ]


def push_out(
    manager,
    family,
    pages=None,
    first_id=1000,
    blocks_each=6,
    max_fillers=250,
    through_levels=1,
    extra=0,
    groups=None,
    needed=None,
    request_fields=None,
):
    """Distinct filler prompts are prefilled, committed and ended until what was written before has left the
    first ``through_levels`` levels (or exactly the levels in ``needed``). Judged on the pool groups of the
    layer groups in ``groups`` (default: all): level 0 has evicted more pages than it holds (+ ``extra``);
    every lower level has evicted at least ``extra`` pages (pages leave a level oldest first, so the first
    ``extra`` pages that entered it are gone). Returns the number of fillers (``max_fillers``: the levels
    never emptied). ``request_fields()``: more constructor arguments of every filler request."""
    family = FAMILIES[family] if isinstance(family, str) else family
    native = manager.impl
    wanted = list(range(through_levels)) if needed is None else list(needed)
    blocks_each = family.filler_blocks or blocks_each
    fillers = 0
    while fillers < max_fillers:
        if all(_pushed_out(native, level, extra, groups) for level in wanted):
            break
        filler = request(
            first_id + fillers,
            prompt(family, blocks_each, seed=100000 * (first_id + fillers)),
            **(request_fields() if request_fields is not None else {}),
        )
        run_prompt(manager, filler, pages)
        end(manager, filler)
        if pages is not None:
            pages.forget(first_id + fillers)
        fillers += 1
    torch.cuda.synchronize()
    return fillers


def levels_to_empty_for_the_disk(manager):
    """The levels a prompt must leave so that part of it sits on a disk level: the GPU levels and ONE host
    level, the low-precision one when both precisions are built. (With both, the kept blocks of a first N /
    last N prompt trickle into host.hi two per prompt; waiting for them to leave it too takes more prompts
    than the smallest pool group of the disk holds, in the reference as well.)"""
    names = levels(manager)
    host = [index for index, name in enumerate(names) if name.startswith("host")]
    low_host = [index for index in host if names[index].endswith(".lo")]
    gpu = [index for index, name in enumerate(names) if name.startswith("gpu")]
    return gpu + (low_host[:1] if low_host and len(host) > 1 else host[:1])


def _pushed_out(native, level, extra, groups=None):
    stats = native.get_storage_statistics(CacheLevel(level))
    pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(level))
    return all(
        int(stats[pool_groups[group]].evicted_blocks)
        >= (int(stats[pool_groups[group]].total) if level == 0 else 0) + max(extra, 1)
        for group in (range(len(pool_groups)) if groups is None else groups)
        if native.holds_layer_group(CacheLevel(level), group)
    )


MAX_FILLERS = 250


def slots(manager):
    """Slots per level and pool group, as the native manager built them."""
    return [
        [int(stats.total) for stats in manager.impl.get_storage_statistics(CacheLevel(level))]
        for level in range(len(manager.impl.cache_tier_list))
    ]


def dropped(manager):
    """Pages dropped for lack of room (capacity) per level, summed over the pool groups."""
    return [
        sum(int(stats.capacity_dropped_blocks) for stats in manager.impl.get_storage_statistics(CacheLevel(level)))
        for level in range(len(manager.impl.cache_tier_list))
    ]


def conversions(manager):
    """Pages converted so far, by operation (ENCODE_LOW, DECODE_LOW, ENCODE_HIGH, DECODE_HIGH, RAW_COPY)."""
    return {str(name).rsplit(".", 1)[-1]: int(pages) for name, pages in manager.impl.migration_op_pages().items()}


def in_use(manager, level):
    """Pages in use at a level, per pool group."""
    return [int(stats.total) - int(stats.free) for stats in manager.impl.get_storage_statistics(CacheLevel(level))]


def evicted(manager, level):
    return [int(stats.evicted_blocks) for stats in manager.impl.get_storage_statistics(CacheLevel(level))]


def restored(manager, level):
    return [int(stats.restored_blocks) for stats in manager.impl.get_storage_statistics(CacheLevel(level))]


def block_levels(manager, cache, layer_group=None):
    """Where each block of a request is, per layer group: "gpu.hi", "gpu.lo" or "-" (no page on the GPU).
    One list per layer group, or the list of ``layer_group``."""
    native = manager.impl
    in_place = native.read_in_place_level is not None
    groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
    result = {}
    for group in groups if layer_group is None else [layer_group]:
        base = [int(slot) for slot in cache.get_base_page_indices(group)][: int(cache.num_blocks)]
        low = [int(slot) for slot in cache.get_in_place_page_indices(group)][: int(cache.num_blocks)] if in_place else []
        result[group] = [
            "gpu.hi" if slot >= 0 else ("gpu.lo" if in_place and low[block] >= 0 else "-")
            for block, slot in enumerate(base)
        ]
    return result if layer_group is None else result[layer_group]


class Pages:
    """Known bytes in the level-0 pages of requests, for every layer group, and what is found later.

    The page of a block of a layer group is one slot of each pool of its pool group (as the native manager
    describes level 0). ``fill`` writes random finite FP8 bytes into every block of a request that has a
    level-0 page and no known content; ``check`` compares every known block that is in level 0 with what was
    written and counts the others ("gpu.lo": read in place there; "-": no page on the GPU).
    """

    def __init__(self, manager, seed=20261202):
        native = manager.impl
        self.manager = manager
        self.views = {
            int(group.pool_group_index): [
                convert_to_torch_tensor(
                    TensorWrapper(int(pool.base_address), torch.uint8, [int(group.num_slots), int(pool.slot_bytes)])
                )
                for pool in group.pools
            ]
            for group in native.pool_group_descs
        }
        self.pool_group = [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(0))]
        # The recurrent state of a hybrid manager is not a page of KV rows (one slot of hundreds of MB that the
        # model writes): its round trip is the hybrid tests' subject, not these scenarios'.
        state = getattr(manager, "ssm_layer_group_id", None)
        self.skipped = set() if state is None else {int(state)}
        self.generator = torch.Generator().manual_seed(seed)
        self.written = {}  # (request id, layer group, block) -> bytes

    @property
    def layer_groups(self):
        return [group for group in range(len(self.pool_group)) if group not in self.skipped]

    def page_bytes(self, layer_group):
        return sum(int(view.shape[1]) for view in self.views[self.pool_group[layer_group]])

    def read(self, layer_group, slot):
        return torch.cat([view[slot] for view in self.views[self.pool_group[layer_group]]]).clone()

    def write(self, layer_group, slot, data):
        offset = 0
        for view in self.views[self.pool_group[layer_group]]:
            view[slot] = data[offset : offset + view.shape[1]]
            offset += view.shape[1]

    def _random(self, num_bytes):
        # Finite FP8 values: the record codecs store the two NaN codes (0x7F, 0xFF) as 0.
        magnitude = torch.randint(0, 0x7F, (num_bytes,), generator=self.generator, dtype=torch.uint8)
        sign = torch.randint(0, 2, (num_bytes,), generator=self.generator, dtype=torch.uint8) << 7
        return (magnitude | sign).cuda()

    def slots(self, cache, layer_group):
        return [int(slot) for slot in cache.get_base_page_indices(layer_group)][: int(cache.num_blocks)]

    def fill(self, request_id, share_from=None, only_new=True):
        """Write every block of the request that is in level 0 and has no known content. A block the request
        reused from ``share_from`` keeps that request's content."""
        cache = self.manager.kv_cache_map[request_id]
        reused = int(cache.num_committed_tokens) // int(self.manager.tokens_per_block)
        count = 0
        for group in self.layer_groups:
            for block, slot in enumerate(self.slots(cache, group)):
                key = (request_id, group, block)
                if key in self.written:
                    continue
                if share_from is not None and block < reused and (share_from, group, block) in self.written:
                    self.written[key] = self.written[share_from, group, block]
                    continue
                if slot < 0:
                    continue
                data = self._random(self.page_bytes(group))
                self.write(group, slot, data)
                self.written[key] = data
                count += 1
        torch.cuda.synchronize()
        return count

    def forget(self, request_id, first_block=0):
        for key in [key for key in self.written if key[0] == request_id and key[2] >= first_block]:
            del self.written[key]

    def check(self, request_id, blocks=None):
        """Compare the known blocks of a request with what its level-0 pages hold now. Returns counts:
        ``same`` / ``changed`` (in level 0, equal / not equal), ``low`` (in gpu.lo), ``absent`` (no GPU page),
        and the keys of the changed ones."""
        torch.cuda.synchronize()
        cache = self.manager.kv_cache_map[request_id]
        where = block_levels(self.manager, cache)
        result = {"same": 0, "changed": 0, "low": 0, "absent": 0, "changed_keys": [], "changed_by_group": {}}
        digest = hashlib.sha1()
        for (owner, group, block), data in sorted(self.written.items(), key=lambda item: item[0]):
            if owner != request_id or (blocks is not None and block >= blocks) or block >= len(where[group]):
                continue
            level = where[group][block]
            if level == "gpu.lo":
                result["low"] += 1
                continue
            if level == "-":
                result["absent"] += 1
                continue
            found = self.read(group, self.slots(cache, group)[block])
            digest.update(f"{group}:{block}:".encode())
            digest.update(found.cpu().numpy().tobytes())
            if torch.equal(found, data):
                result["same"] += 1
            else:
                result["changed"] += 1
                result["changed_keys"].append((group, block))
                result["changed_by_group"][group] = result["changed_by_group"].get(group, 0) + 1
        # What the level-0 pages hold now (two arms that return the same bytes have the same digest).
        result["digest"] = digest.hexdigest()[:12]
        return result


# ---- one scenario in several arms, judged against the reference ------------------------------------------------------


def gpu_levels(manager):
    """How many levels of the manager are GPU memory (1, or 2 with a low GPU level)."""
    return sum(1 for name in levels(manager) if name.startswith("gpu"))


def run_arms(family, scenario, arms=ARMS, **arguments):
    """Run ``scenario(manager, family, arm) -> dict`` on a fresh manager of each arm. A refusal at start-up
    gives ``{"refused": message}``, an exception of the scenario ``{"crashed": message}``; nothing is raised."""
    family = FAMILIES[family] if isinstance(family, str) else family
    results = {}
    for arm in arms:
        started = start(family, arm, **{key: (value(arm) if callable(value) else value) for key, value in arguments.items()})
        if started.refused:
            results[arm] = {"refused": started.message}
            continue
        try:
            observation = dict(scenario(started.manager, family, arm))
            observation["levels"] = started.facts["levels"]
            observation["narrowed"] = started.status == "NARROWED"
            if observation["narrowed"]:
                observation["narrowed_why"] = "; ".join(started.facts["reasons"])
            results[arm] = observation
        except Exception as error:  # the scenario itself failed: a crash of the mechanism in this arm
            import traceback

            results[arm] = {
                "crashed": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc()[-1500:],
            }
        finally:
            started.close()
    return results


def judge(mechanism, family, results, must_equal, pinned=None, show=(), require=None):
    """Record one line per arm and return the problems (empty: every arm did what is expected today).

    ``must_equal``: keys of the observation that must equal the reference arm ("nothing") for WORKS.
    ``pinned``: arm -> (status, what, note) for an arm that is NOT expected to work today:
    ("REFUSED", fragment of the message, note), ("BROKEN", fragment, note), ("NARROWED", None, note),
    ("DIFFERENT", {key: value the arm shows, or None for "any"}, note). The note starts with "intended" or
    "TO FIX".
    ``show``: more keys of the observation to put into the recorded detail.
    ``require``: arm -> {key: value, or a function of the value}: what that arm must show BY ITSELF, whatever
    the reference shows (pages in gpu.lo, pages quantized, nothing decoded: so that a level method that moves
    nothing fails the test). An arm with requirements must have run with its levels.
    """
    family_name = family if isinstance(family, str) else family.name
    pinned = pinned or {}
    reference = results.get("nothing", {})
    problems = []

    def summary(observation):
        keys = [key for key in list(must_equal) + list(show) if key in observation]
        return ", ".join(f"{key}={observation[key]}" for key in keys)

    for arm, observation in results.items():
        expected = pinned.get(arm, ("WORKS", None, ""))
        note = f" [{expected[2]}]" if expected[2] else ""
        different = {}
        if "refused" in observation:
            status, detail = "REFUSED", observation["refused"]
        elif "crashed" in observation:
            status, detail = "BROKEN", observation["crashed"]
        else:
            different = (
                {}
                if arm == "nothing" or "refused" in reference or "crashed" in reference
                else {
                    key: (reference.get(key), observation.get(key))
                    for key in must_equal
                    if observation.get(key) != reference.get(key)
                }
            )
            if different:
                status = "DIFFERENT"
                detail = "; ".join(f"{key}: reference {a}, here {b}" for key, (a, b) in different.items())
                detail += " | " + summary(observation)
            elif observation.get("narrowed"):
                status = "NARROWED"
                detail = f"runs main's levels ({observation.get('narrowed_why', '')}); as the reference: " + summary(
                    observation
                )
            else:
                status, detail = "WORKS", summary(observation)
        record(
            mechanism,
            family_name,
            arm,
            status,
            detail + note,
            levels=observation.get("levels"),
            different={key: _plain(pair[1]) for key, pair in different.items()} if status == "DIFFERENT" else None,
        )
        if status != expected[0]:
            problems.append(f"{arm}: expected {expected[0]}, saw {status}: {detail}")
            if "traceback" in observation:
                problems.append(observation["traceback"])
        elif status in ("REFUSED", "BROKEN") and expected[1] not in detail:
            problems.append(f"{arm}: expected {status} with {expected[1]!r}, saw: {detail}")
        elif status == "DIFFERENT":
            wanted = expected[1] or {}
            if set(wanted) != set(different):
                problems.append(f"{arm}: expected differences in {sorted(wanted)}, saw {sorted(different)}: {detail}")
            for key, value in wanted.items():
                if value is not None and key in different and _plain(different[key][1]) != _plain(value):
                    problems.append(f"{arm}: expected {key}={value}, saw {different[key][1]}")
        wanted_here = (require or {}).get(arm)
        if wanted_here and status in ("REFUSED", "BROKEN", "NARROWED"):
            problems.append(f"{arm}: must show {sorted(wanted_here)} but did not run with its levels ({status})")
        elif wanted_here:
            for key, wanted_value in wanted_here.items():
                got = observation.get(key)
                fine = bool(wanted_value(got)) if callable(wanted_value) else _plain(got) == _plain(wanted_value)
                if not fine:
                    what = "a condition" if callable(wanted_value) else repr(wanted_value)
                    problems.append(f"{arm}: must show {key} = {what} by itself, saw {got!r}")
    return problems


def positive(value):
    """A requirement of ``judge``: a count above zero."""
    return isinstance(value, int) and value > 0


def with_low_blocks(count):
    """A requirement of ``judge`` on a string of block levels ("HHLLLLHH"): ``count`` blocks in gpu.lo, and the
    first and the last block of the prompt in gpu.hi (the first N / last N method keeps them)."""

    def check(levels):
        return isinstance(levels, str) and levels.count("L") == count and levels[:1] == "H" and "-" not in levels

    return check


def not_run(mechanism, family, reason):
    """State that a scenario is not run on a family, and why (one record line), and skip the test."""
    record(mechanism, family if isinstance(family, str) else family.name, "all", "NOT RUN", reason)
    pytest.skip(f"{mechanism} on {family}: {reason}")


def _plain(value):
    """A value as JSON would hold it (tuples and lists compare equal)."""
    return json.loads(json.dumps(value, default=str))


# ---- what is not equal to the reference today, said once -------------------------------------------------------------

# Work item 11 is done (task "one reader", 2026-12-02): the plain KVCacheManagerV2 reads a low GPU level through
# the default connection (main's staging), so first N / last N builds gpu.lo on it and its arm is judged like the
# other two families' (the pin that narrowed it, NARROWED_DENSE, is gone; what differs is pinned per test).
# The cold-page levels hold a lossy format: a page that left the GPU and came back is not the bytes written.
def lossy(changed, present):
    """The pin of a cold-page arm whose pages left the GPU: ``changed`` pages came back with other bytes and
    ``present`` pages with the bytes written (the life cycles the low codec does not convert)."""
    return (
        "DIFFERENT",
        {"pages_changed": changed, "pages_present": present},
        "intended: the low-precision level is lossy, exactly as main's cold-page compression is; with the "
        "lossless format (arm cold_page_raw) every byte returns",
    )


def pinned(table, test, family):
    """The pins of one test on one family: the table's entry."""
    return dict(table.get((test, family), {}))
