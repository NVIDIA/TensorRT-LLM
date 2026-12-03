# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the switch, the level plan handed to the native manager, and what KV cache manager V2 does with it.

The feature is configured by ``kv_cache_config.level_mix`` (``llm_args.KvLevelMixConfig``)::

    mode: offload                 high precision everywhere (main's tiers; nothing of this module is used)
    mode: cold_page               GPU high, host / disk low: pages are converted by the record codec on the way down
                                  and decoded back into level 0 when a request needs them
    mode: no_requant_cold_page    GPU high, GPU low (records, read in place), host / disk low: under pressure pages
                                  go GPU high -> GPU low (converted once) -> host (plain copy) and back to GPU low
    mode: first_last_n            the first-N / last-N policy moves the middle of every sequence to GPU low; with a
                                  high-precision host level (host_lo_fraction < 1) the kept blocks leave the GPU in
                                  FP8 (four levels; six with a disk)
    mode: policy                  the policy named in ``policy`` (least_recently_selected, or a registered one)

``level_mix.build_level_plan`` turns it into the level list (gpu.hi, gpu.lo, host.hi, host.lo, disk.hi, disk.lo, as
far as they are built); ``level_plan_tiers`` splits main's tier list by it and adds the precision list and the
routes of the native level table; ``LevelMixMover`` binds the policy object (``kv_cache_compression/level_policy``)
and drives it after every step.

The variable ``TRTLLM_KV_LEVEL_MIX`` overrides the configuration for experiments (``off`` turns the feature off)::

    first_last_n:<first_n>:<last_n>   = mode first_last_n with host_lo_fraction 1 (1 / on / true = first_last_n:256:256)
    cold_page                         = mode no_requant_cold_page
    cold_page_host                    = mode cold_page

    TRTLLM_KV_LEVEL_MIX_LOW_FRACTION=<share of the GPU KV budget given to GPU level 1>   (with the variable only;
                                               default 0.5; unused by cold_page_host)
    TRTLLM_KV_LEVEL_MIX_TRACE=<path prefix>    one JSON line per page move / every LOG_EVERY steps, per rank
    TRTLLM_KV_LEVEL_MIX_LOG_EVERY=<steps>      how often the state is logged when nothing moved (default 64)
    TRTLLM_KV_LEVEL_MIX_REUSE_WAIT=<passes>    an option, off by default (0): a new request waits up to that
                                               many scheduling passes for room in GPU level 1 for the history
                                               it reuses, while other running requests read their pages there,
                                               before it is admitted anyway. Without it a request is admitted
                                               at once, as without level-mix, and the native manager decodes
                                               what does not fit level 1 into level 0
    TRTLLM_KV_LEVEL_MIX_CHECK=1                debug: level-0 slot 0 is reserved and filled with FP8 NaN bytes, so
                                               a reader that takes a block of level 1 for page 0 of level 0 (what
                                               the generic page table and the DSA block table make of a missing
                                               page) reads NaN instead of another request's rows; the DSA readers
                                               also check every selected token on the device (dsa/level_mix.py).
                                               GLM-5.2 (DSA) only; DeepSeek-V4 has the device check alone.

Every KV-cache-manager-V2 class runs through this module. What a model family adds are four methods of its
manager class (defaults on ``KVCacheManagerV2``): ``level_mix_low_formats`` (its low-precision page formats),
``create_level_mix_codec_provider`` (the codec that writes them), ``level_mix_gpu_lo_unsupported_reasons`` (why a
low-precision GPU level cannot be read) and ``attach_level_mix_reader`` (the reader of that level). A family that
cannot read a low GPU level, or has no low-precision format, runs with the levels it supports and one warning
says why (``effective_level_mix``).

Two families read a low GPU level today: the DSA family (``DSACacheManagerV2``, GLM-5.2: FP8 latent of 576 bytes
per token, 352-byte records) and DeepSeek-V4 (``DeepseekV4CacheManager``: FP8 compressed rows of 512 bytes,
288-byte records; its sliding-window caches and compressor state stay in level 0). Their read side is
``level_mix_read.py`` + ``attention/backends/sparse/dsa/level_mix.py`` and
``attention/backends/sparse/deepseek_v4/level_mix.py``. The others (dense K/V, dense MLA, the hybrid recurrent
families, MiniMax-M3) store host and disk pages with main's NVFP4 cold-page codec (format ``cold_page_blob``) or
in high precision. ``low_format: raw`` stores the low-precision levels losslessly, for verification.

Every layer group (life cycle) has its own rules: the levels it holds pages in, where its pages go under memory
pressure and what each hop does to them, where they return when a request needs them, and the levels attention
reads them in. ``life_cycle_rules`` reads them off the built native manager; they are logged once at start-up.

Admission and memory pressure are the engine's own in every mode. A request must fit GPU level 0 (gpu.hi) by
itself, exactly as without a low GPU level; a longer one is refused directly
(``KVCacheManagerV2.level_mix_refusal``). A policy moves committed blocks of running requests to the low GPU
level when that level has room; a block that cannot move stays in level 0, and nothing waits for it or counts
on it. No path that handles "not enough memory" (admission, allocation, suspend and resume, the scheduler's
waiting and recompute decisions) moves, keeps or chooses pages by their precision: this module only tells the
engine which levels exist and which of them are GPU memory.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Iterable, Optional

import torch

from tensorrt_llm.logger import logger

from .level_mix import (
    COLD_PAGE_BLOB,
    GPU_LO,
    RAW_FORMAT,
    Deployment,
    EffectiveLevelMix,
    Hardware,
    HotPressure,
    LevelMixFacts,
    LevelMixSettings,
    LevelPlan,
    LowFormat,
    ModelDeclaration,
    Precision,
    build_level_plan,
    check_deployment,
    effective_settings,
    resolve_settings,
    settings_from_config,
)
from .level_mix_switch import (
    LEVEL_MIX_ENV,
    apply_level_mix_config,
    deployment_facts,
    env_flag,
    export_effective_setting,
    first_time,
    keep_requested_setting,
    level_mix_enabled,
    restore_effective_setting,
    set_deployment_facts,
    switch_is_from_config,
)

if TYPE_CHECKING:
    from .kv_cache_manager_v2 import KVCacheManagerV2

LOW_FRACTION_ENV = "TRTLLM_KV_LEVEL_MIX_LOW_FRACTION"
TRACE_ENV = "TRTLLM_KV_LEVEL_MIX_TRACE"
LOG_EVERY_ENV = "TRTLLM_KV_LEVEL_MIX_LOG_EVERY"
REUSE_WAIT_ENV = "TRTLLM_KV_LEVEL_MIX_REUSE_WAIT"
CHECK_ENV = "TRTLLM_KV_LEVEL_MIX_CHECK"
SHORT_SEQ_MHA_ENV = "TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD"

# The kinds of level layout (the spellings of the variable; the configuration's modes map onto them).
MODE_FIRST_LAST_N = "first_last_n"  # a low GPU level filled by the first-N / last-N policy
MODE_POLICY = "policy"  # a low GPU level filled by another policy
MODE_COLD_PAGE = "cold_page"  # a low GPU level filled by memory pressure (mode no_requant_cold_page)
MODE_COLD_PAGE_HOST = "cold_page_host"  # no low GPU level (mode cold_page)

_DEFAULT_WINDOW = 256
#: Scheduling passes a new request waits for level-1 room for its reused history (TRTLLM_KV_LEVEL_MIX_REUSE_WAIT).
#: 0 = it does not wait (the default: admission is the engine's, whatever the precision of the pages).
_DEFAULT_REUSE_WAIT = 0
#: Id of the never-committed cache that holds the poisoned level-0 slot of the debug check.
_POISON_CACHE_ID = (1 << 63) + 20261201
#: An FP8 (E4M3) NaN.
_FP8_NAN_BYTE = 0x7F
_POLICY = re.compile(r"first_last_n:(\d+):(\d+)")
#: The attribute of the cold-page codec provider on which the executor leaves the attention backend's name.
ATTN_BACKEND_ATTRIBUTE = "level_mix_attn_backend"
#: The attribute of the provider on which the executor leaves whether prompts are prefilled in chunks.
CHUNKED_PREFILL_ATTRIBUTE = "level_mix_chunked_prefill"
#: The attribute of the provider on which the executor leaves whether the draft layers of one-model speculative
#: decoding get a separate draft KV cache manager.
SEPARATE_DRAFT_ATTRIBUTE = "level_mix_separate_draft_kv"


@dataclass(frozen=True)
class LevelMixSwitch:
    """What ``kv_cache_config.level_mix`` (or the variable ``TRTLLM_KV_LEVEL_MIX``) asks for."""

    first_n: int  # tokens at the start of a request that stay in level 0 (first_last_n)
    last_n: int  # newest committed tokens of a request that stay in level 0 (first_last_n)
    low_fraction: float  # share of the GPU KV budget given to GPU level 1
    mode: str = MODE_FIRST_LAST_N  # first_last_n, policy, cold_page or cold_page_host
    # What the level plan is built from (None: derived from the fields above, see plan_settings).
    settings: Optional[LevelMixSettings] = field(default=None, compare=False)
    # The configuration of the policy object (llm_args.LevelPolicyConfig); None: derived from first_n / last_n.
    policy: Optional[object] = field(default=None, compare=False)
    source: str = field(default="environment", compare=False)  # "configuration" or "environment"
    # Whether layer groups that are never read in the low GPU level hold no pages there
    # (level_mix.gpu_lo_only_read_in_place). On by default, so also for a switch read from the variable.
    gpu_lo_only_read_in_place: bool = field(default=True, compare=False)
    # How the user asked for it, when the model family runs a narrower mode than that (effective_switch);
    # empty when the mode runs as asked.
    asked: str = field(default="", compare=False)
    # The level method named in kv_cache_compression_config, when that is what asks for the levels (the
    # layout was derived from it, level_mix_method.requested_level_mix); empty otherwise.
    method: str = field(default="", compare=False)

    @property
    def has_low_gpu_level(self) -> bool:
        """Whether a low-precision GPU level (read in place) is built below level 0."""
        return self.mode != MODE_COLD_PAGE_HOST

    @property
    def moves_by_policy(self) -> bool:
        """Whether a policy object moves blocks to the low GPU level (otherwise only memory pressure moves)."""
        return self.mode in (MODE_FIRST_LAST_N, MODE_POLICY)

    @property
    def keeps_window(self) -> bool:
        """Whether the policy is the first-N / last-N one: every committed block outside the two windows goes
        to the low GPU level when that level has room."""
        return self.mode == MODE_FIRST_LAST_N

    @property
    def needs_level_below_gpu(self) -> bool:
        """Whether the method IS a level below the GPU level(s): a host or a disk level is required."""
        return self.mode in (MODE_COLD_PAGE, MODE_COLD_PAGE_HOST)

    @property
    def needs_host_level(self) -> bool:
        """The old name of ``needs_level_below_gpu`` (a disk level without a host is enough)."""
        return self.needs_level_below_gpu

    @property
    def label(self) -> str:
        """How the user turned this on, for messages: the configuration's mode or the variable's value."""
        if self.asked:
            return self.asked
        if self.method.startswith("kv_cache_"):
            # An old configuration of main that runs as a level method (level_mix_old_configs.py), in the
            # user's own words.
            return self.method
        if self.method:
            return f"kv_cache_compression_config.algorithm={self.method!r}"
        if self.source == "configuration" and self.settings is not None:
            return f"kv_cache_config.level_mix.mode={self.settings.mode!r}"
        return f"{LEVEL_MIX_ENV}={self.mode}"

    @property
    def how_to_turn_off(self) -> str:
        if self.method.startswith("kv_cache_"):
            return (
                "This old configuration runs as a level method; TRTLLM_KV_OLD_CONFIG_PATH=main runs main's own "
                "code path for comparison."
            )
        if self.method:
            return f"Remove kv_cache_compression_config (or set {LEVEL_MIX_ENV}=off) to run without it."
        if self.source == "configuration":
            return f"Remove kv_cache_config.level_mix (or set {LEVEL_MIX_ENV}=off) to run without it."
        return f"Unset {LEVEL_MIX_ENV} to run without it."

    def plan_settings(self) -> LevelMixSettings:
        """The settings of the level plan: the configuration's, or what the variable's spelling stands for."""
        if self.settings is not None:
            return self.settings
        if self.mode == MODE_COLD_PAGE_HOST:
            return LevelMixSettings(mode="cold_page")
        if self.mode == MODE_COLD_PAGE:
            return LevelMixSettings(mode="no_requant_cold_page", lo_fraction={"gpu": self.low_fraction})
        # The variable's first_last_n: every page below the GPU is a record page (as the prototype built it).
        return LevelMixSettings(
            mode="first_last_n", lo_fraction={"gpu": self.low_fraction, "host": 1.0, "disk": 1.0}
        )

    def policy_config(self) -> Optional[object]:
        """The configuration the policy object is created from; None when no policy moves blocks."""
        if not self.moves_by_policy:
            return None
        if self.policy is not None:
            return self.policy
        from tensorrt_llm.llmapi.llm_args import FirstLastNLevelPolicyConfig

        return FirstLastNLevelPolicyConfig(first_n=self.first_n, last_n=self.last_n)


def _switch_from_config(level_mix_config: object, method: str = "") -> Optional[LevelMixSwitch]:
    """The switch of a ``kv_cache_config.level_mix``; None for a mode that builds no low-precision level.
    ``method``: the level method the layout was derived from (``kv_cache_compression_config``), if any."""
    settings = settings_from_config(level_mix_config)
    resolved = resolve_settings(settings)
    mode = {
        "offload": None,
        "cold_page": MODE_COLD_PAGE_HOST,
        "no_requant_cold_page": MODE_COLD_PAGE,
        "first_last_n": MODE_FIRST_LAST_N,
        "policy": MODE_POLICY,
    }[level_mix_config.mode]
    if mode is None:
        return None
    policy = level_mix_config.policy
    first_n = last_n = 0
    if mode == MODE_FIRST_LAST_N:
        if policy is None:
            from tensorrt_llm.llmapi.llm_args import FirstLastNLevelPolicyConfig

            policy = FirstLastNLevelPolicyConfig()
        first_n, last_n = int(policy.first_n), int(policy.last_n)
    elif mode == MODE_POLICY and policy.name == "first_last_n":
        mode, first_n, last_n = MODE_FIRST_LAST_N, int(policy.first_n), int(policy.last_n)
    return LevelMixSwitch(
        first_n=first_n,
        last_n=last_n,
        low_fraction=float(resolved.lo_fraction[Hardware.GPU]),
        mode=mode,
        settings=settings,
        policy=policy if mode in (MODE_FIRST_LAST_N, MODE_POLICY) else None,
        source="configuration",
        gpu_lo_only_read_in_place=bool(getattr(level_mix_config, "gpu_lo_only_read_in_place", True)),
        method=method,
    )


def read_level_mix_switch(
    kv_cache_config: Optional[object] = None, method: Optional[object] = None
) -> Optional[LevelMixSwitch]:
    """The switch, or None when it is off (the default).

    Args:
        kv_cache_config: The KV cache configuration. Its ``level_mix`` turns the feature on unless the variable
            ``TRTLLM_KV_LEVEL_MIX`` is set, which overrides it. Without it only the variable is read.
        method: The level method ``kv_cache_compression_config`` names (the object main's factory built), when
            there is one: the levels are then the method's own layout with the shares ``level_mix`` gives
            (``level_mix_method.requested_level_mix``). The configuration is only read.

    Raises:
        ValueError: The variable is set to something that is not understood, or the configuration's fields do
            not agree with its mode or with the method.
    """
    if kv_cache_config is not None:
        apply_level_mix_config(kv_cache_config, method=method)
    if not level_mix_enabled():
        return None
    if switch_is_from_config():
        # The switch was exported from a configuration: this manager's own configuration decides (one without
        # level_mix and without a level method gets no levels, whatever another manager of the process was
        # given).
        from .level_mix_method import method_label, requested_level_mix

        level_mix_config = requested_level_mix(kv_cache_config, method)
        if level_mix_config is None:
            return None
        return _switch_from_config(level_mix_config, method_label(method))
    setting = os.environ[LEVEL_MIX_ENV].strip()
    mode = MODE_FIRST_LAST_N
    first_n = last_n = _DEFAULT_WINDOW
    if setting.lower() in (MODE_COLD_PAGE, MODE_COLD_PAGE_HOST):
        mode = setting.lower()
        first_n = last_n = 0
    elif setting.lower() not in ("1", "on", "true"):
        match = _POLICY.fullmatch(setting)
        if match is None:
            raise ValueError(
                f"{LEVEL_MIX_ENV}={setting!r} is not understood; use first_last_n:<first_n>:<last_n> "
                f"(for example first_last_n:256:256), {MODE_COLD_PAGE} or {MODE_COLD_PAGE_HOST}, or leave it "
                "unset to turn level-mix off"
            )
        first_n, last_n = int(match.group(1)), int(match.group(2))
    fraction_setting = os.environ.get(LOW_FRACTION_ENV, "").strip() or "0.5"
    try:
        low_fraction = float(fraction_setting)
    except ValueError:
        low_fraction = -1.0
    if not 0.0 < low_fraction < 1.0:
        raise ValueError(
            f"{LOW_FRACTION_ENV}={fraction_setting!r} must be a number between 0 and 1 (both excluded)"
        )
    return LevelMixSwitch(first_n=first_n, last_n=last_n, low_fraction=low_fraction, mode=mode)


# ---- the level plan and what the native manager gets of it ---------------------------------------------------------

#: How attention reads the records of the level-mix record codec on the GPU: after a conversion into a scratch,
#: or directly. The readers of the two record formats (``fp8rope``, ``dsv4_records``).
RECORD_READERS = frozenset({"convert", "direct"})
#: Class names of the codec providers of the formats this module knows (``LowFormat.provider``).
RECORD_PROVIDER = "LevelMixRecordCodecProvider"
COLD_PAGE_BLOB_PROVIDER = "ColdPageQuantizationCompression"
RAW_PROVIDER = "LevelMixRawCodecProvider"
#: Main's NVFP4 row record (per token and head: E2M1 data, one E4M3 scale per 16 values), each layer's rows
#: contiguous in the page: the page format of the dense staging reader (``level_mix_row_codec.py``). Until
#: that reader is wired into the manager class the format has no GPU reader: host and disk levels, by name.
NVFP4_ROWS = "nvfp4_rows"
NVFP4_ROWS_PROVIDER = "LevelMixRowCodecProvider"


def cold_page_blob_problem(facts: LevelMixFacts) -> Optional[str]:
    """Why main's NVFP4 cold-page codec cannot write the low-precision levels of this deployment; None when
    it can. The conditions are the ones its own code states (``create_kv_cache_compression_manager``,
    ``Nvfp4ColdPageQuantizationCompression.build_codec_state``, the manager's codec hook)."""
    from tensorrt_llm._utils import is_sm_100f
    from tensorrt_llm.bindings import DataType

    if facts.kv_dtype == DataType.NVFP4:
        return "the KV cache of level 0 is already NVFP4; there is no lower format"
    if facts.kv_dtype not in (DataType.HALF, DataType.BF16, DataType.FP8):
        return f"main's NVFP4 cold-page codec converts FP16, BF16 or FP8 KV, not {facts.kv_dtype}"
    if not is_sm_100f():
        return "NVFP4 cold-page quantization requires an SM100-family GPU"
    if facts.cp_helix:
        return "main's cold-page codec does not support HELIX context parallelism"
    if facts.mixed_layer_dtypes:
        return "main's cold-page codec does not support KV cache layer specs of several dtypes"
    odd = sorted({int(head_dim) for head_dim in facts.head_dims if int(head_dim) <= 0 or int(head_dim) % 16})
    if odd:
        return f"main's NVFP4 cold-page codec needs head dims that are multiples of 16; this cache has {odd}"
    if facts.kv_buffers is not None and facts.kv_buffers > 256:
        # The codec takes at most 256 buffers per layer group; the K / V buffers of all layers are counted
        # here, which is that number for a cache whose layers are one layer group.
        return (
            f"main's NVFP4 cold-page codec takes at most 256 buffers per layer group; this cache has "
            f"{facts.kv_buffers} K / V buffers"
        )
    compression = facts.compression_config
    if getattr(type(compression), "is_level_method", False):
        compression = None  # a level method is not a codec configuration: main's codec runs with its defaults
    if compression is not None and getattr(compression, "algorithm", None) != "quantization_for_cold_page":
        return (
            f"kv_cache_compression_config.algorithm={getattr(compression, 'algorithm', None)!r} is set; the "
            "low-precision levels take one cold-page codec"
        )
    if facts.spec_config is not None:
        mode = facts.spec_config.spec_dec_mode
        if not (mode.is_mtp_eagle_one_model() or mode.is_eagle3_one_model()):
            return (
                f"main's cold-page codec does not support speculative decoding mode {mode.name} "
                "(one-model MTP-EAGLE or EAGLE3 only)"
            )
    return None


def nvfp4_rows_problem(facts: LevelMixFacts) -> Optional[str]:
    """Why the row codec (``level_mix_row_codec.LevelMixRowCodecProvider``) cannot write the low-precision
    levels of this deployment; None when it can. It converts full ``key`` (and ``value``) buffers of
    window-less attention layers of an FP16, BF16 or FP8 cache whose head dims are multiples of 16."""
    from tensorrt_llm.bindings import DataType

    if facts.kv_dtype not in (DataType.HALF, DataType.BF16, DataType.FP8):
        return f"the row codec converts FP16, BF16 or FP8 KV, not {facts.kv_dtype}"
    if facts.mixed_layer_dtypes:
        return "the row codec does not support KV cache layer specs of several dtypes"
    odd = sorted({int(head_dim) for head_dim in facts.head_dims if int(head_dim) <= 0 or int(head_dim) % 16})
    if odd:
        return f"the row codec needs head dims that are multiples of 16; this cache has {odd}"
    return None


def create_default_codec_provider(
    manager_cls: type,
    low_format: Optional[str],
    model_engine: object,
    kv_cache_config: object,
    compression_config: Optional[object] = None,
) -> Optional[object]:
    """The codec provider of the formats every manager class has (``create_level_mix_codec_provider`` of
    ``KVCacheManagerV2``): main's NVFP4 cold-page codec for ``cold_page_blob``, the row codec for
    ``nvfp4_rows``, the lossless default codec for ``raw``; None without a low-precision format.

    Raises:
        RuntimeError: Main's codec declined a deployment for which the format was declared (a defect: the
            conditions of ``cold_page_blob_problem`` are incomplete).
        ValueError: The class has no codec for this format.
    """
    if low_format is None:
        return None
    if low_format == RAW_FORMAT:
        # The lossless default codec of KV cache manager V2 as the codec of the low-precision levels: they
        # then hold the level-0 bytes of a block, pool after pool. Nothing is saved; every route, conversion
        # counter and policy of the low-precision levels runs, and what a request reads is bit-identical to
        # a run without level-mix. For verification.
        from tensorrt_llm._torch.kv_cache_compression.level_mix_row_codec import LevelMixRawCodecProvider

        return LevelMixRawCodecProvider()
    if low_format == NVFP4_ROWS:
        from tensorrt_llm._torch.kv_cache_compression.level_mix_row_codec import LevelMixRowCodecProvider

        return LevelMixRowCodecProvider()
    if low_format == COLD_PAGE_BLOB:
        from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
        from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

        config = compression_config
        if getattr(config, "algorithm", None) != "quantization_for_cold_page":
            config = ColdPageQuantizationCompressionConfig()
        provider = create_kv_cache_compression_manager(
            config, model_engine=model_engine, kv_cache_config=kv_cache_config
        )
        if provider is None:
            raise RuntimeError(
                f"Level-mix: main's cold-page codec declined {manager_cls.__name__}, although the format "
                f"{COLD_PAGE_BLOB!r} was declared for it"
            )
        return provider
    raise ValueError(f"{manager_cls.__name__} has no codec for the low-precision format {low_format!r}")


def level_mix_declaration(manager_cls: type, facts: LevelMixFacts, low_format: str = "auto") -> ModelDeclaration:
    """What a manager class declares about low precision for a deployment: its own formats, best first, and
    the lossless ``raw`` format when the user names it (``auto`` never picks it)."""
    formats = tuple(manager_cls.level_mix_low_formats(facts))
    if low_format == RAW_FORMAT and all(candidate.name != RAW_FORMAT for candidate in formats):
        formats += (LowFormat(RAW_FORMAT, provider=RAW_PROVIDER, by_name=True),)
    return ModelDeclaration(manager_cls.__name__, formats)


def model_declaration(manager: "KVCacheManagerV2") -> ModelDeclaration:
    """What the manager's model declares about low precision (kept from ``resolve_level_mix``)."""
    declared = getattr(manager, "_level_mix_declaration", None)
    if declared is not None:
        return declared
    return level_mix_declaration(type(manager), manager_facts(manager, None, None))


def manager_facts(
    manager: "KVCacheManagerV2", kv_cache_config: Optional[object], codec_provider: Optional[object]
) -> LevelMixFacts:
    """The deployment facts for a manager that is being built.

    What the executor knows (the attention backend, a separate draft manager, chunked prefill, the
    speculative and compression configurations, a Modeling V2 target) comes from the facts it left for its
    managers; a manager built without an executor takes the three attributes the executor used to leave on
    the codec provider. What the manager knows better is its own: the dtype of its level 0, its layer specs,
    its head dims and buffer count, its mapping. So the manager's decision can be narrower than the
    executor's (a head dim main's cold-page codec does not take): the manager's is the one that is built,
    the codec provider the executor made is then not used, and the switch is exported again.
    """
    from tensorrt_llm._utils import get_sm_version

    base = deployment_facts()
    if base is None:
        base = LevelMixFacts(
            attn_backend=getattr(codec_provider, ATTN_BACKEND_ATTRIBUTE, None),
            separate_draft_kv=bool(getattr(codec_provider, SEPARATE_DRAFT_ATTRIBUTE, False)),
            chunked_prefill=bool(getattr(codec_provider, CHUNKED_PREFILL_ATTRIBUTE, False)),
        )
    layer_specs = getattr(manager, "layer_specs", None)
    mapping = getattr(manager, "mapping", None)
    head_dims = tuple(int(head_dim) for head_dim in getattr(manager, "head_dim_per_layer", ()))
    if layer_specs:
        kv_buffers = sum(len(layer.buffer_roles) for layer in layer_specs)
    else:
        kv_buffers = len(head_dims) * int(getattr(manager, "kv_factor", 2))
    return replace(
        base,
        kv_cache_config=kv_cache_config if kv_cache_config is not None else base.kv_cache_config,
        kv_dtype=manager.dtype,
        sm_version=get_sm_version(),
        mixed_layer_dtypes=bool(layer_specs) and len({layer.dtype for layer in layer_specs}) > 1,
        cp_helix=bool(mapping is not None and mapping.has_cp_helix()),
        head_dims=head_dims,
        kv_buffers=kv_buffers,
        manager=manager,
    )


def level_path_manager_cls(model: object, resolved_cls: type) -> type:
    """The KV cache manager class an executor whose cache levels are on builds for ``model``'s own KV cache.

    ``resolved_cls`` is the class the engine resolved for the model and configuration: main's choice, and
    what is built with nothing configured. A model class can name a subclass of it that carries the level-mix
    declarations of its own attention code (``level_mix_kv_cache_manager_cls`` on the model class: a Modeling
    V2 target, see ``effective_level_mix``); the levels then run on that subclass. A model class that names
    none, or names a class the resolved one is not a superclass of, keeps the resolved class.

    The executor asks this in ONE place, where its level path is on
    (``KvCacheCreator._export_effective_level_mix``); nothing else reads the attribute.
    """
    named = getattr(type(model), "level_mix_kv_cache_manager_cls", None)
    if named is not None and issubclass(named, resolved_cls):
        return named
    return resolved_cls


def effective_level_mix(settings: LevelMixSettings, manager_cls: type, facts: LevelMixFacts) -> EffectiveLevelMix:
    """The mode a manager class runs for these settings in this deployment (``level_mix.effective_settings``
    with what the class declares): the requested mode, or the nearest one it supports, with the reasons.

    Reasons against a low-precision GPU level that hold for every family are added here: a Modeling V2
    target whose own KV cache manager class has not declared a reader, and a policy mode without block
    reuse. (A separate draft KV cache manager is not one: the draft forward reads one GPU level as on main,
    ``sparse/dsa/level_mix.level_mix_of``; a family whose reader cannot do that says so itself.)
    """
    resolved_mode = settings.mode
    reasons = []
    if resolved_mode != "offload":
        reasons.extend(manager_cls.level_mix_gpu_lo_unsupported_reasons(facts))
        if facts.modeling_v2_target and manager_cls.__dict__.get("level_mix_modeling_v2_reader") not in (
            "staging",
            "gather",
        ):
            # A Modeling V2 target brings attention code of its own. It reads a low-precision GPU level
            # only when the KV cache manager class the target declares says so in its OWN body (read from
            # the class's __dict__: not inherited): level_mix_modeling_v2_reader = "staging" (its attention
            # ops run inside main's mixed-precision staging context) or "gather" (its sparse attention takes
            # the rows the family's gather reader prepares after top-k).
            reasons.append(
                "a Modeling V2 target was selected for this model: its model-private attention code was "
                "not taught to read a low-precision GPU level (modeling_v2='off' runs the standard path)"
            )
        if resolved_mode in ("first_last_n", "policy") and not getattr(
            facts.kv_cache_config, "enable_block_reuse", True
        ):
            # The policy moves committed blocks only.
            reasons.append(
                "kv_cache_config.enable_block_reuse=False: blocks are never committed, so a policy could "
                "move none to a low-precision GPU level"
            )
    declaration = level_mix_declaration(manager_cls, facts, settings.low_format)
    return effective_settings(settings, declaration, reasons)


def level_plan(
    manager: "KVCacheManagerV2", switch: LevelMixSwitch, cache_tiers: list
) -> LevelPlan:
    """The level plan of a manager whose tier list main's code has built (one tier per hardware).

    Raises:
        ValueError: The settings cannot be built with these tiers (a level of no bytes, a route that names no
            built level, no low-precision format for the model); the message says what to change.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    hardware_of = {CacheTier.GPU_MEM: Hardware.GPU, CacheTier.HOST_MEM: Hardware.HOST, CacheTier.DISK: Hardware.DISK}
    group_quota: dict = {}
    for tier in cache_tiers:
        hardware = hardware_of.get(tier.tier)
        if hardware is None:
            raise ValueError(
                f"kv_cache_config.level_mix cannot be combined with a {tier.tier.name} cache tier "
                "(remote_cache_config.level)."
            )
        group_quota[hardware] = group_quota.get(hardware, 0) + int(tier.quota)
    from .level_mix_api import with_policy_transitions

    # The transition-matrix entries the policy class asks for join the user's rules (which win).
    settings = with_policy_transitions(switch.plan_settings(), switch.policy_config())
    if getattr(type(getattr(manager, "_level_method", None)), "is_level_method", False):
        # The level method the executor handed over declares the cells it defines on its class.
        from tensorrt_llm._torch.kv_cache_compression.level_method import with_method_cells

        settings = with_method_cells(settings, manager._level_method)
        # A method that decides the layout of its levels (its own default shares) rewrites the plan's settings:
        # the cold-page method with its first N / last N window (kv_cache_compression/cold_page).
        plan_settings = getattr(manager._level_method, "plan_settings", None)
        if plan_settings is not None:
            settings = plan_settings(settings, manager)
    plan = build_level_plan(settings, group_quota=group_quota, model=model_declaration(manager))
    check_cold_page_levels(plan)
    return plan


def _has_page_pressure_cell(plan: LevelPlan) -> bool:
    """Whether the plan's transition matrix has a cell only a page with its own pressure target takes."""
    from .level_mix_matrix import TransitionKind

    matrix = getattr(plan, "matrix", None)
    return matrix is not None and any(
        entry.kind is TransitionKind.PAGE_PRESSURE for row in matrix.entries for entry in row
    )


def check_cold_page_levels(plan: LevelPlan) -> None:
    """The cold-page method stores what leaves the GPU in low precision. A high-precision level below the GPU
    exists in its layout only for its first N / last N window, whose marked pages are the only ones that go
    there (``kv_cache_compression/cold_page``).

    Raises:
        ValueError: Mode ``cold_page`` was given a share that builds such a level, and no window is configured.
    """
    high = [spec.name for spec in plan.levels[1:] if spec.precision is Precision.HI]
    if plan.mode != "cold_page" or not high or _has_page_pressure_cell(plan):
        return
    raise ValueError(
        f"kv_cache_config.level_mix.mode='cold_page' builds the high-precision level(s) {high} below the GPU "
        "(host_lo_fraction / disk_lo_fraction below 1), which the cold-page method fills only with its first N "
        "/ last N window. Set kv_cache_compression_config: {algorithm: quantization_for_cold_page, "
        "mixed_precision_first_n / mixed_precision_last_n}, or leave the two fractions unset."
    )


def layer_groups_skipping_page_pressure_levels(native: object, plan: LevelPlan) -> Optional[list]:
    """Per cache level, the layer groups that hold no pages there, for a plan whose matrix has a cell only a
    page with its own pressure target takes (the cold-page window: gpu.hi -> host.hi).

    A level only such pages reach (the cell's destination and the levels its pages fall to from there, unless
    the ordinary pressure chain of level 0 leads there too) holds only the layer groups a method marks: the
    attention layer groups with full history. Every other layer group (a sliding-window or state life cycle)
    never has a page there, and its pool group would take bytes the level has for the kept blocks. A layer
    group that shares its pool group AT THAT LEVEL with a marked one keeps its slots (a pool group is skipped
    whole or not at all). None when there is nothing to skip.
    """
    if not _has_page_pressure_cell(plan):
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    from .level_mix_matrix import TransitionKind

    matrix = plan.matrix
    ordinary = set(matrix.pressure_chain(0))
    marked_only = set()
    for row in matrix.entries:
        for target, entry in enumerate(row):
            if entry.kind is TransitionKind.PAGE_PRESSURE:
                marked_only.update(level for level in (target, *matrix.pressure_chain(target)) if level not in ordinary)
    count = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))

    def full_history(group: int) -> bool:
        life_cycle = native.get_life_cycle(group)
        return hasattr(life_cycle, "num_sink_blocks") and getattr(life_cycle, "window_size", 0) is None

    marked = [group for group in range(count) if full_history(group)]
    skipped: list = [[] for _ in plan.levels]
    for level in sorted(marked_only):
        pool_groups = [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(level))]
        kept_pool_groups = {pool_groups[group] for group in marked}
        skipped[level] = [
            group for group in range(count) if group not in marked and pool_groups[group] not in kept_pool_groups
        ]
    return skipped if any(skipped) else None


def level_plan_tiers(cache_tiers: list, plan: LevelPlan) -> tuple[list, list, Optional[object]]:
    """Main's tier list split into the plan's levels, for the native manager's level table.

    Returns:
        ``(cache_tiers, cache_tier_precisions, level_routes)`` of ``KVCacheManagerConfig``. The precision list
        is empty when the plan builds no low-precision level (main's tiers, feature off in the native manager).
        ``level_routes`` is None unless the plan departs from the native default (the generated rule that keeps
        precision first): "demote first" with both precisions below level 0, or a user route.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        CachePrecision,
        CacheTier,
        GpuCacheTierConfig,
        HotPressurePreference,
        LevelRouteConfig,
    )

    if not plan.uses_level_table:
        return list(cache_tiers), [], None
    hardware_of = {CacheTier.GPU_MEM: Hardware.GPU, CacheTier.HOST_MEM: Hardware.HOST, CacheTier.DISK: Hardware.DISK}
    base = {hardware_of[tier.tier]: tier for tier in cache_tiers}
    tiers, precisions = [], []
    for spec in plan.levels:
        if spec.hardware is Hardware.GPU and spec.precision is Precision.LO:
            # The low GPU level: its committed attention pages are read where they are.
            tiers.append(GpuCacheTierConfig(quota=int(spec.quota), read_in_place=True))
        else:
            tiers.append(_tier_with_quota(base[spec.hardware], int(spec.quota)))
        precisions.append(
            CachePrecision.HIGH if spec.precision is Precision.HI else CachePrecision.LOW
        )
    routes = None
    below = {spec.precision for spec in plan.levels[1:]}
    demote_first = plan.hot_pressure is HotPressure.DEMOTE_FIRST and len(below) == 2
    if demote_first or plan.pressure_overrides:
        successor = [LevelRouteConfig.GENERATED] * len(plan.levels)
        for level, order in plan.pressure_overrides:
            successor[level] = int(order[0]) if order else LevelRouteConfig.NONE
        routes = LevelRouteConfig(
            hot_pressure=(
                HotPressurePreference.DEMOTE_FIRST if demote_first else HotPressurePreference.KEEP_PRECISION
            ),
            successor=successor if plan.pressure_overrides else [],
        )
    from .level_mix_api import matrix_routes

    # The plan's transition matrix is what the native manager follows: the owner's model (only defined cells,
    # nothing falls back), the pressure successor of every level, and every cell that is not base default.
    return tiers, precisions, matrix_routes(plan, routes)


def layer_groups_skipping_low_gpu_level(
    native: object, plan: LevelPlan, switch: LevelMixSwitch
) -> Optional[list]:
    """Per cache level, the layer groups that should hold no pages there (``cache_tier_skipped_layer_groups``).

    At the low GPU level: every layer group whose pages are never read in place (a sliding-window or state life
    cycle, such as DeepSeek-V4's sliding-window caches). The record codec leaves its bytes as they are, so a page
    of it in that level would only be a raw copy on its way to the host, and its pool group would take bytes the
    level has for the pages that are read there. With the list, its pages fall from level 0 straight to the next
    level of the chain.

    On by default, through the configuration and through the variable; ``level_mix.gpu_lo_only_read_in_place:
    false`` gives every layer group its share of the level, as of every other level. Asked of a built native
    manager, which is then built again with the list: the ids of the layer groups (``LifeCycleRegistry``) and
    their pool groups and page bytes at the low GPU level (the codecs answer after ``StorageManager`` has
    configured them with its level-0 pool groups) exist only there. None when there is nothing to skip:
    switched off, no low GPU level, every layer group is read in place (GLM-5.2), or none is.

    A layer group that is never read there but shares its pool group AT THAT LEVEL with one that is (its page
    bytes there equal the record page bytes, same reuse policy) is not listed: the native manager skips a pool
    group whole or not at all and refuses a list that splits one. That pool group keeps every layer group it
    has, as without the option, and one warning names them; the other unread layer groups are still listed.

    Where a page of level 0 lands under memory pressure is the pressure chain of level 0 in the plan's
    transition matrix. When that chain does not enter the low GPU level (a method that moves blocks by
    transfer: level 0 sends its pages to a high-precision level below the GPU, or ends its chain), no page of
    an unread layer group can ever get there, and the list is returned: with nothing below, such a page simply
    stays in level 0. Nothing is skipped when the chain does enter the low GPU level and ends there (pressure
    into the low GPU level with nothing below it, by a user rule): a page that passed it by would be dropped as
    soon as pressure pushes it out of level 0, and a prompt that lost such a page cannot be reused although
    its history is still in the low GPU level. The layer groups then keep their slots there; one warning says so.
    """
    level = plan.index(GPU_LO)
    if level is None or not switch.gpu_lo_only_read_in_place:
        # No low GPU level: a level that only pages with their own pressure target reach (the high-precision
        # host level of the cold-page window) holds only the layer groups whose pages a method marks.
        return layer_groups_skipping_page_pressure_levels(native, plan)
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    # The pool group of every layer group AT THE LOW GPU LEVEL (layer groups with the same page bytes there and
    # the same reuse policy share one), and whether its committed full pages are read there.
    pool_groups = [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(level))]
    read = [bool(native.is_read_in_place_layer_group(group)) for group in range(len(pool_groups))]
    read_pool_groups = {pool_group for pool_group, is_read in zip(pool_groups, read) if is_read}
    unread = [group for group, is_read in enumerate(read) if not is_read]
    # A pool group is skipped whole or not at all: its slots are shared by its layer groups.
    stay = [group for group in unread if pool_groups[group] in read_pool_groups]
    skip = [group for group in unread if pool_groups[group] not in read_pool_groups]
    if stay:
        shared = {pool_groups[group] for group in stay}
        partners = [group for group, is_read in enumerate(read) if is_read and pool_groups[group] in shared]
        logger.warning(
            f"Level-mix: layer group(s) {stay} are never read in the low GPU level (cache level {level}) but "
            f"keep their slots there: they share a pool group of that level (same page bytes and reuse policy) "
            f"with layer group(s) {partners}, which are read there, and a pool group is skipped whole or not at "
            f"all. Layer group(s) that skip the level: {skip or 'none'}."
        )
    if not skip or not read_pool_groups:
        # Nothing to skip, or no layer group is read there (the level would hold nothing).
        return None
    # Where a page of level 0 lands under memory pressure: the pressure chain of level 0 in the plan's
    # transition matrix (a plan built without one: its old pressure order).
    matrix = getattr(plan, "matrix", None)
    if matrix is not None:
        chain = list(matrix.pressure_chain(0))
    else:
        chain, current = [], 0
        while plan.pressure_order[current]:
            current = plan.pressure_order[current][0]
            chain.append(current)
    # The chain enters the low GPU level and ends there: a page that passed it by would have no level to go to.
    if level in chain and chain[-1] == level:
        logger.warning(
            f"Level-mix: layer group(s) {skip} are never read in the low GPU level (cache level {level}) but "
            "keep their slots there: no cache level is built below it for their pages (no host or disk "
            "level on their route), so a page that passed it by would be dropped as soon as it leaves "
            "level 0, and the prompt it belongs to could not be reused."
        )
        return None
    skipped: list = [[] for _ in plan.levels]
    skipped[level] = skip
    return skipped


#: The constructor fields of each native tier configuration besides its quota (they are bindings, not
#: dataclasses, so a level of the same hardware is built again from them).
_TIER_FIELDS = {
    "GpuCacheTierConfig": ("enable_locality_domains",),
    "HostCacheTierConfig": ("max_quota", "allow_remote_numa_fallback"),
    "DiskCacheTierConfig": (
        "path",
        "num_io_threads",
        "keep_copy_after_restore",
        "write_through",
        "protected_copy_fraction",
    ),
}


def _tier_with_quota(tier: object, quota: int) -> object:
    """A tier of the same hardware and settings with another quota (one level of that hardware)."""
    fields = {name: getattr(tier, name) for name in _TIER_FIELDS[type(tier).__name__]}
    if fields.get("max_quota") is not None:
        # The host tier may grow up to max_quota: each of its levels keeps its share of that room.
        fields["max_quota"] = max(quota, int(fields["max_quota"] * quota / max(1, int(tier.quota))))
    return type(tier)(quota=quota, **fields)


def check_native_levels(native: object, plan: LevelPlan) -> None:
    """Compare the built native manager with the plan: per level its precision and where its pages fall
    under pressure, and per ordered pair of levels the conversion and the KIND of the cell (who may take it:
    memory pressure, an algorithm, both, a request's return, nobody) of the plan's transition matrix.

    Raises:
        RuntimeError: The native level table does not do what the plan says (a defect, not a user error).
    """
    if not plan.uses_level_table:
        return
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

    problems = []
    matrix = getattr(plan, "matrix", None)
    if matrix is not None:
        # The plan's transition matrix is what the native manager was handed (level_mix_api.matrix_routes):
        # precision, read-in-place level, pressure successor, and the conversion and the KIND of every cell.
        from .level_mix_matrix import native_differences

        problems.extend(native_differences(matrix, native, kinds=True))
    for level, spec in enumerate(plan.levels):
        if matrix is None:
            precision = native.cache_precision(CacheLevel(level))
            wanted = CachePrecision.HIGH if spec.precision is Precision.HI else CachePrecision.LOW
            if precision != wanted:
                problems.append(f"level {level} ({spec.name}) is {precision.name} in the native manager")
            successor = native.eviction_successor(CacheLevel(level))
            planned = plan.pressure_order[level][0] if plan.pressure_order[level] else None
            if (None if successor is None else int(successor)) != planned:
                problems.append(
                    f"pages of level {level} ({spec.name}) fall to level {successor} in the native manager, the "
                    f"plan says {planned}"
                )
        for other in range(len(plan.levels)):
            if other != level and bool(native.can_migrate(CacheLevel(other), CacheLevel(level))) != plan.allowed(
                level, other
            ):
                problems.append(
                    f"a page can{'' if plan.allowed(level, other) else 'not'} move from {spec.name} to "
                    f"{plan.levels[other].name} by the plan; the native manager says otherwise"
                )
    if problems:
        raise RuntimeError("Level-mix: the native level table differs from the level plan: " + "; ".join(problems))


def read_path_problems(
    manager: "KVCacheManagerV2", kv_cache_config: object, attn_backend: Optional[str]
) -> list[str]:
    """Attention paths that read GPU level 0 only: with a low GPU level they would silently drop its tokens.

    Args:
        manager: The DSA-family or DeepSeek-V4 manager being built.
        kv_cache_config: Its configuration.
        attn_backend: The attention backend's name (``llm_args.attn_backend``) when the caller knows it.
    """
    from tensorrt_llm._utils import get_sm_version

    problems = []
    if attn_backend is not None and str(attn_backend).upper() != "TRTLLM":
        problems.append(
            f"attn_backend={attn_backend!r}: only the TRTLLM sparse attention backends (DSATrtllmAttention, "
            "DeepseekV4TrtllmAttention) read both GPU levels; DSAVanillaAttention reads level 0 only"
        )
    sm_version = get_sm_version()
    if sm_version < 100:
        problems.append(
            f"this GPU is SM{sm_version}: below SM100 attention runs on the FlashMLA path "
            "(forward_sparse_mla_kvcache_bf16 / DeepSeekV4FlashMLA), which reads level 0 only"
        )
    if getattr(kv_cache_config, "dtype", None) == "fp8_ds_mla":
        problems.append(
            "kv_cache_config.dtype='fp8_ds_mla': the inline-scale cache is read by the FlashInfer sparse MLA "
            "backend (dsa_flashinfer.py / deepseek_v4/flashinfer.py), which reads level 0 only"
        )
    try:
        short_seq_mha = int(os.environ.get(SHORT_SEQ_MHA_ENV, "0") or "0")
    except ValueError:
        short_seq_mha = 1
    if short_seq_mha > 0:
        problems.append(
            f"{SHORT_SEQ_MHA_ENV} > 0 (the dense short-sequence attention reads history through the "
            "level-0 page table only)"
        )
    return problems


def effective_switch(
    switch: LevelMixSwitch, manager_cls: type, facts: LevelMixFacts
) -> tuple[Optional[LevelMixSwitch], EffectiveLevelMix]:
    """The switch of the mode that runs for a manager class: the given one, the ``cold_page`` layout when a
    low GPU level cannot be read (``no_requant_cold_page``), or None when every level below the GPU stays in
    high precision (main's tiers). The second value says what was asked, what runs and why."""
    effective = effective_level_mix(switch.plan_settings(), manager_cls, facts)
    if not effective.changed:
        return switch, effective
    if effective.mode == "offload":
        return None, effective
    narrowed = replace(
        switch,
        first_n=0,
        last_n=0,
        mode=MODE_COLD_PAGE_HOST,
        settings=effective.settings if switch.settings is not None else None,
        policy=None,
        asked=switch.label,
    )
    return narrowed, effective


def _export_effective(effective: EffectiveLevelMix, label: str, manager_cls: type) -> None:
    """Log the one warning of a narrowed mode and put the mode that runs into the process-wide switch."""
    if not effective.changed:
        keep_requested_setting()
        return
    message = f"Level-mix: {label}: on {manager_cls.__name__}, {effective.describe()}"
    if first_time(message):
        logger.warning(message)
    export_effective_setting("" if effective.mode == "offload" else MODE_COLD_PAGE_HOST)


def executor_read_connection(
    effective: Optional[EffectiveLevelMix], manager_cls: type, facts: LevelMixFacts
) -> Optional[str]:
    """The connection through which the KV cache manager with a low GPU level that an executor is about to
    build will be read: what the read switch asks for when the family's low format offers it, else the default
    connection (as ``LevelMixReader.read_mode``); None when the mode that runs builds no low GPU level."""
    if effective is None or not effective.has_gpu_lo:
        return None
    from .level_mix_read import READ_CONVERT, level_mix_read_mode

    asked = level_mix_read_mode()
    if asked == READ_CONVERT:
        return asked
    declared = level_mix_declaration(manager_cls, facts, effective.low_format or "auto").low_formats
    offered = next((candidate.readers for candidate in declared if candidate.name == effective.low_format), ())
    return asked if asked in offered else READ_CONVERT


def _announce_read(model: Optional[object], connection: Optional[str]) -> None:
    """Leave the executor's read connection on the attention layers of its model (None: no model given)."""
    if model is not None:
        from .level_mix_read import announce_level_mix_read

        announce_level_mix_read(model, connection)


def export_effective_level_mix(
    kv_cache_config: object,
    manager_cls: type,
    facts: LevelMixFacts,
    method: Optional[object] = None,
    model: Optional[object] = None,
) -> Optional[EffectiveLevelMix]:
    """The executor's call, once the manager class of its model is known and before anything reads the switch:
    decide the mode this model family and deployment run, export it in place of the requested one, and leave
    the deployment facts for the managers. None with the switch off.

    ``method``: the level method ``kv_cache_compression_config`` names, built by main's factory, when there is
    one (its class declares the levels its layout has).

    ``model``: the model of the executor's engine. The connection through which its manager with a low GPU
    level will be read (``executor_read_connection``) is left on the model's own attention layers
    (``level_mix_read.announce_level_mix_read``), not in the process: an attention library that chooses a
    kernel per layer before that manager exists asks the layer. Without a low GPU level nothing is left there.

    Raises:
        ValueError: ``kv_cache_compression_config`` is set but no low-precision level of this family takes
            main's cold-page codec; or the settings do not agree with their mode.
    """
    set_deployment_facts(facts)
    switch = read_level_mix_switch(kv_cache_config, method)
    if switch is None:
        _announce_read(model, None)
        return None
    _, effective = effective_switch(switch, manager_cls, facts)
    _announce_read(model, executor_read_connection(effective, manager_cls, facts))
    # A level method (kv_cache_compression_config names it) runs on these levels; it is not a codec.
    is_level_method = getattr(type(facts.compression_config), "is_level_method", False)
    from tensorrt_llm._torch.kv_cache_compression.cold_page.cold_page import (
        names_the_plain_cold_page,
        takes_window,
        window_only,
    )

    # Main's cold-page configuration that sets nothing but the first N / last N window gives the cold-page
    # method of the levels its option; the pages are written by the model family's own codec. With both
    # window fields 0 (and no option of main's codec) it asks for the plain cold page, which is what the
    # cold-page layout of the levels is: the family's codec, no method object.
    is_window = takes_window(facts.compression_config, effective) and window_only(facts.compression_config)
    is_plain = names_the_plain_cold_page(facts.compression_config, effective)
    if (
        facts.compression_config is not None
        and not is_level_method
        and not is_window
        and not is_plain
        and effective.low_format != COLD_PAGE_BLOB
    ):
        why = (
            f"its low-precision levels hold the {effective.low_format!r} format"
            if effective.low_format is not None
            else f"it runs with high-precision levels only ({effective.describe()})"
        )
        raise ValueError(
            f"{switch.label} cannot be combined with kv_cache_compression_config on "
            f"{manager_cls.__name__}: {why}, so no level takes that cold-page codec. Enable one of the two."
        )
    _export_effective(effective, switch.label, manager_cls)
    return effective


def method_default_shares(manager: "KVCacheManagerV2", switch: LevelMixSwitch) -> tuple[dict, str]:
    """The default level shares of the configured method, and its name: ``(default_lo_fraction, name)``.

    ``default_lo_fraction`` is the ONE place a method states its shares: an attribute of the method object (a
    class attribute, or a property when it is a rule of the method's parameters), a mapping hardware name
    ("gpu", "host", "disk") -> the low-precision share of that hardware's KV budget. A hardware that is
    missing or None is not decided by the method (the mode's preset applies). Asked of the level method the
    executor handed over (``kv_cache_compression_config``), else of the class the level-mix runtime creates
    for today's spelling (``level_mix.mode`` / ``policy``); a mode without a class (the cold-page modes)
    declares nothing.
    """
    method = getattr(manager, "_level_method", None)
    if getattr(type(method), "is_level_method", False):
        name = getattr(getattr(method, "config", None), "algorithm", None) or type(method).__name__
        # A method whose default is a rule of its parameters and of what the manager knows (the typical
        # request, tokens per block) answers default_shares(manager); its value is default_lo_fraction.
        rule = getattr(method, "default_shares", None)
        declared = rule(manager) if rule is not None else getattr(method, "default_lo_fraction", None)
        return dict(declared or {}), str(name)
    policy_config = switch.policy_config()
    if policy_config is not None:
        from tensorrt_llm._torch.kv_cache_compression.level_policy import level_policy_class, level_policy_name

        name = level_policy_name(policy_config)
        return dict(getattr(level_policy_class(name), "default_lo_fraction", None) or {}), str(name)
    return {}, str(switch.plan_settings().mode)


def with_method_shares(switch: LevelMixSwitch, manager: "KVCacheManagerV2") -> LevelMixSwitch:
    """The switch with the default shares of the configured method: what the user wrote in
    ``kv_cache_config.level_mix`` stays pinned, what was left out becomes the method's own default
    (``level_mix.resolve_settings``), and the switch's GPU share is the resolved one.

    Raises:
        ValueError: A default of the method is out of range, or does not agree with its mode.
    """
    defaults, name = method_default_shares(manager, switch)
    settings = replace(switch.plan_settings(), default_lo_fraction=defaults, method=name)
    low_fraction = switch.low_fraction
    if switch.has_low_gpu_level:
        low_fraction = float(resolve_settings(settings).lo_fraction[Hardware.GPU])
    return replace(switch, settings=settings, low_fraction=low_fraction)


#: The most native builds ``fit_default_shares`` makes after the first one.
_FIT_REBUILDS = 8


def gpu_hi_request_tokens(manager: "KVCacheManagerV2", switch: LevelMixSwitch, native: object, longest: int) -> int:
    """How many tokens of ONE request of up to ``longest`` tokens (prompt and generated tokens) the built
    gpu.hi holds by itself.

    The native clamp on level 0 for the request with the tokens every allocation adds (what
    ``KVCacheManagerV2.get_num_available_tokens`` asks when it clamps ``max_seq_len``: every pool group, whole
    pages). And, where the reader of gpu.lo will take scratch slots from the level-0 pool (a policy mode read
    through the ``direct`` connection: at most 1/128 of the slots of its pool group, at least one,
    ``level_mix_read.LevelMixRead.pool_scratch_fits``), what fits beside them, as
    ``LevelMixMover.longest_request`` sets them aside. The reader does not exist yet when the pools are built,
    so the slots are set aside for every manager that is read through ``direct`` (a reader without such a
    scratch then has a few pages more in gpu.hi than it needs).
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    from .level_mix_read import POOL_SCRATCH_ENV, READ_DIRECT, level_mix_read_mode

    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
    held = int(native.clamp_max_seq_len_for_mem(1, int(longest) + extra)) - extra
    if (
        switch.moves_by_policy
        and level_mix_read_mode() == READ_DIRECT
        and os.environ.get(POOL_SCRATCH_ENV, "1") != "0"
    ):
        per_block = int(manager.tokens_per_block)
        pool_groups = [int(group) for group in native.get_life_cycle_pool_group_indices(CacheLevel(0))]
        stats = native.get_storage_statistics(CacheLevel(0))
        for layer_group, pool_group in enumerate(pool_groups):
            if native.is_read_in_place_layer_group(layer_group):
                slots = int(stats[pool_group].total)
                blocks = (slots - max(1, slots // 128)) // pool_groups.count(pool_group)
                held = min(held, blocks * per_block - extra)
    return max(0, min(int(longest), held))


def fit_default_shares(
    manager: "KVCacheManagerV2", config: object, max_seq_len: int, native: object, rebuild: Callable[[], object]
) -> object:
    """Make the DEFAULT share of gpu.lo of a level method true to its rule on the pools that were built:
    first the longest request the configuration allows must fit gpu.hi by itself.

    Called by ``KVCacheManagerV2.__init__`` with the native manager it just built from the level plan. The
    method planned its share from the manager's own "quota that holds this many tokens"
    (``level_method.share_left_by_the_longest_request``); what the pools lose when the bytes of a level are
    turned into slots (every pool is a whole number of allocation units) is known only now. While the built
    gpu.hi holds less than the longest request (``gpu_hi_request_tokens``: pages rounded up, the tokens every
    allocation adds, the reader's scratch slots), gpu.hi gets the bytes of the pages it is short of, gpu.lo
    the rest, and the native manager is built again (``rebuild``); the levels below the GPU follow as the plan
    says (``level_plan`` is asked again).

    When that leaves gpu.lo less than the least default share (``level_method.MIN_DEFAULT_GPU_LO_SHARE``), the
    GPU KV budget cannot give that request and a gpu.lo: gpu.lo takes the least share, the longest request is
    what gpu.hi then holds, and ONE warning says so.

    Nothing is done, and ``native`` is returned as it is, for a share the user wrote
    (``kv_cache_config.level_mix.gpu_lo_fraction``: pinned; the longest request is what that share leaves), for
    a layout without gpu.lo, and for today's engineering spelling without a method object (``level_mix.mode``
    / the variable alone keep their fixed share). One log line states what was built; the same numbers are
    kept on the manager (``_level_mix_default_fit``).

    Returns:
        The native manager to use: ``native``, or the one the last ``rebuild()`` returned.
    """
    switch, plan = manager._level_mix, manager._level_plan
    method = getattr(manager, "_level_method", None)
    if switch is None or plan is None or not switch.has_low_gpu_level or plan.index(GPU_LO) is None:
        return native
    if not getattr(type(method), "is_level_method", False):
        return native
    planned = next(((float(share), source) for hardware, share, source in plan.shares if hardware == "gpu"), None)
    if planned is None or planned[1] == "given":
        return native
    from tensorrt_llm._torch.kv_cache_compression.level_method import MIN_DEFAULT_GPU_LO_SHARE as least

    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
    per_block = max(1, int(manager.tokens_per_block))
    longest = int(max_seq_len)
    budget_tokens = getattr(getattr(manager, "_level_mix_kv_cache_config", None), "max_tokens", None)
    if budget_tokens:
        # With a token budget a request is never longer than the budget (get_num_available_tokens).
        longest = min(longest, int(budget_tokens) - extra)
    first_share = share = planned[0]
    held = first_held = gpu_hi_request_tokens(manager, switch, native, longest)
    builds = 0
    while held < longest and share > least:
        gpu_bytes = sum(int(spec.quota) for spec in plan.levels if spec.hardware is Hardware.GPU)
        held_blocks = max(1, (held + extra) // per_block)
        # The pages gpu.hi is short of, and after every build that was still short twice as many more.
        want_blocks = max(held_blocks + 1, -(-(longest + extra) // per_block) + (1 << builds) - 1)
        needed = int(plan.levels[0].quota) * want_blocks / held_blocks
        share = 1.0 - needed / float(gpu_bytes)
        if share < least or builds >= _FIT_REBUILDS:
            share = least
        builds += 1
        settings = switch.plan_settings()
        defaults = {
            str(getattr(hardware, "value", hardware)): value
            for hardware, value in dict(settings.default_lo_fraction).items()
        }
        defaults["gpu"] = share
        settings = replace(settings, default_lo_fraction=defaults)
        switch = replace(
            switch, settings=settings, low_fraction=float(resolve_settings(settings).lo_fraction[Hardware.GPU])
        )
        native.shutdown()
        manager._level_mix = switch
        manager._level_plan = plan = level_plan(manager, switch, list(config.cache_tiers))
        config.cache_tiers = level_plan_tiers(list(config.cache_tiers), plan)[0]
        native = rebuild()
        held = gpu_hi_request_tokens(manager, switch, native, longest)
    name = switch.plan_settings().method or type(method).__name__
    said = f"Level-mix default shares: {name} on {type(manager).__name__}: "
    asked = f"max_seq_len = {int(max_seq_len)}" + (
        f", kv_cache_config.max_tokens = {int(budget_tokens)}" if budget_tokens else ""
    )
    if held >= longest:
        logger.info(
            said
            + f"gpu.hi holds the longest request the configuration allows by itself ({longest} tokens: {asked}); "
            + (
                f"gpu.lo keeps the planned default share, {share:.4f} of the GPU KV budget."
                if builds == 0
                else f"gpu.lo's default share is {share:.4f} of the GPU KV budget, not the planned "
                f"{first_share:.4f}: with that the built gpu.hi held {first_held} tokens of one request (a "
                f"pool is a whole number of allocation units), so gpu.hi was given more in {builds} more "
                "build(s) of the pools."
            )
        )
    else:
        logger.warning(
            said
            + f"the GPU KV budget cannot hold the longest request the configuration allows ({longest} tokens: "
            f"{asked}) in gpu.hi and a gpu.lo beside it: gpu.lo takes {share:.4f} of the GPU KV budget (the "
            f"least a default share gives it is {least:g}) and the longest request is {held} tokens. Lower "
            "max_seq_len to the longest "
            "request the deployment serves, raise the GPU KV budget, or pin "
            "kv_cache_config.level_mix.gpu_lo_fraction."
        )
    manager._level_mix_default_fit = {
        "method": name,
        "longest_request_asked": longest,
        "longest_request_held": held,
        "planned_gpu_lo_share": first_share,
        "gpu_lo_share": share,
        "rebuilds": builds,
        "fits": held >= longest,
    }
    return native


def deployment_of(
    manager: "KVCacheManagerV2",
    switch: LevelMixSwitch,
    kv_cache_config: object,
    cold_page_codec_provider: Optional[object],
    *,
    is_disagg: bool,
    enable_locality_domains: bool,
    has_kv_connector: bool,
) -> Deployment:
    """What a manager that is being built is started with, for ``level_mix.check_deployment``: the three
    conditions a refusal may depend on, and the facts of the deployment.

    "Both precisions below the GPU" is read off the settings, before the tiers exist: the cold-page method
    with its first N / last N window builds a high level beside the low one; otherwise a hardware below the
    GPU holds both when its low-precision share is strictly between 0 and 1 (and a host or a disk is
    configured at all).
    """
    method = getattr(manager, "_level_method", None)
    cold_page_window = bool(getattr(method, "has_window", False))
    host_level = getattr(kv_cache_config, "host_cache_size", None) != 0
    disk_level = bool(getattr(kv_cache_config, "disk_cache_size", None))
    shares = resolve_settings(switch.plan_settings()).lo_fraction
    both_precisions = (host_level or disk_level) and (
        cold_page_window
        or any(0.0 < float(shares[hardware]) < 1.0 for hardware in (Hardware.HOST, Hardware.DISK))
    )
    reuse_policy = getattr(manager, "block_reuse_policy", None)
    remote = getattr(kv_cache_config, "remote_cache_config", None)
    mapping = manager.mapping
    return Deployment(
        manager_name=type(manager).__name__,
        label=switch.label,
        builds_gpu_lo=switch.has_low_gpu_level,
        both_precisions_below_gpu=bool(both_precisions),
        moves_pages=switch.moves_by_policy,
        beam_width=int(manager.max_beam_width),
        cold_page_window=cold_page_window,
        mains_window_layers=getattr(cold_page_codec_provider, "mixed_precision_high_window", None) is not None,
        locality_domains=bool(enable_locality_domains),
        disaggregated=bool(is_disagg),
        kv_connector=bool(has_kv_connector),
        sparse_kv_offload=manager._sparse_kv_offload is not None,
        context_parallel_size=int(mapping.cp_size),
        helix=bool(mapping.has_cp_helix()),
        reuse_policy="all_reusable" if reuse_policy is None else str(getattr(reuse_policy, "value", reuse_policy)),
        # A hybrid (recurrent-state) manager commits the prompt at its snapshot points under per_request and
        # says so itself (level_mix_policy_reuse_policies).
        committing_reuse_policies=tuple(getattr(manager, "level_mix_policy_reuse_policies", ("all_reusable",))),
        pool_rebalance=bool(getattr(kv_cache_config, "enable_kv_pool_rebalance", False)),
        remote_level=remote is not None and getattr(remote, "level", None) is not None,
        needs_level_below_gpu=switch.needs_level_below_gpu,
        host_level=host_level,
        disk_level=disk_level,
    )


def resolve_level_mix(
    manager: "KVCacheManagerV2",
    kv_cache_config: object,
    cold_page_codec_provider: Optional[object],
    *,
    is_disagg: bool,
    enable_locality_domains: bool,
    has_kv_connector: bool,
) -> Optional[LevelMixSwitch]:
    """Decide, while a manager is being built, whether it gets the level-mix tiers.

    Returns None with the switch off (no ``kv_cache_config.level_mix`` and no variable, or mode ``offload``),
    for a separate draft manager and for the estimation build (those keep one GPU level), for the manager of
    a cross-attention KV cache (a level method is for the self-attention history; main's tiers), and when the
    model family runs the requested mode with high-precision levels only (``effective_level_mix``; main's
    tiers).
    A mode the family cannot run as asked is narrowed, with one warning; a deployment that is not supported
    is refused.

    Raises:
        NotImplementedError: The switch is on for a deployment that is not supported (one message listing
            every reason).
        ValueError: The settings do not agree with their mode, or the variable is not understood.
    """
    requested = read_level_mix_switch(kv_cache_config, getattr(manager, "_level_method", None))
    if requested is None:
        return None
    # The configuration as the user wrote it (only read): a method's rule for its default shares reads the
    # typical request off it, and the start-up record shows its level_mix (the layout above is derived from
    # it and never stored).
    manager._level_mix_kv_cache_config = kv_cache_config
    # A share the user left out of kv_cache_config.level_mix is the configured method's own default.
    requested = with_method_shares(requested, manager)
    if manager.is_draft:
        # Its configuration was exported like every manager's: when the target's mode was narrowed to "off",
        # that put the requested spelling back into the switch. The decided one goes back.
        restore_effective_setting()
        logger.info("Level-mix: a separate draft KV cache manager keeps one GPU cache level")
        return None
    if getattr(getattr(manager, "kv_cache_type", None), "name", None) == "CROSS":
        # The cross pool holds the encoder's K / V, written once by CrossAttention, which calls its backend
        # outside main's staging context: nothing could read a low GPU level there, and the executor passes
        # this manager no codec. A level method is for the self-attention history: main's tiers, not refused.
        restore_effective_setting()
        logger.info(
            "Level-mix: the KV cache manager of a cross-attention cache keeps main's cache levels (a level "
            "method applies to the self-attention KV cache)"
        )
        return None
    manager_cls = type(manager)
    from .level_mix_old_configs import mains_mixed_precision_kv

    if mains_mixed_precision_kv(kv_cache_config, getattr(manager, "_level_method", None)) is not None:
        # Main's mixed precision builds its own high-precision layers before the levels are decided: one
        # mixed-precision mechanism at a time, whatever the model family. (Not when the old dtype runs as
        # the level method this manager was handed: nothing of main's machinery is built then.)
        raise NotImplementedError(
            f"{requested.label} is on, but kv_cache_config.dtype={getattr(kv_cache_config, 'dtype', None)!r} "
            f"is the old mixed-precision dtype; use dtype='fp8'. {requested.how_to_turn_off}"
        )
    facts = manager_facts(manager, kv_cache_config, cold_page_codec_provider)
    switch, effective = effective_switch(requested, manager_cls, facts)
    _export_effective(effective, requested.label, manager_cls)
    has_window = getattr(cold_page_codec_provider, "mixed_precision_high_window", None) is not None
    if switch is None:
        # Every level below the GPU holds high precision: main's tiers, no codec. A codec handed to the
        # manager is not used (KVCacheManagerV2's codec hook asks _level_mix_effective).
        if has_window:
            raise NotImplementedError(
                f"{requested.label} runs with high-precision levels only on {manager_cls.__name__}, but the "
                "cold-page codec provider that was passed keeps a first / last N window "
                "(kv_cache_compression_config.mixed_precision_first_n / last_n), which is built before the "
                f"levels are decided. {requested.how_to_turn_off}"
            )
        if not manager.is_estimating_kv_cache:
            manager._level_mix_effective = effective
            manager._has_lossy_cold_page_codec = False
        return None
    declaration = level_mix_declaration(manager_cls, facts, switch.plan_settings().low_format)
    problems = []
    # The codec of the low-precision levels: the one the model family names for its format.
    wanted = {candidate.name: candidate.provider for candidate in declaration.low_formats}.get(
        effective.low_format, ""
    )
    if cold_page_codec_provider is None:
        problems.append(
            "no cold-page codec provider was passed; the executor passes the one of the model family "
            f"({manager_cls.__name__}.create_level_mix_codec_provider)"
        )
    elif wanted and wanted not in {base.__name__ for base in type(cold_page_codec_provider).__mro__}:
        problems.append(
            f"the cold-page codec provider is {type(cold_page_codec_provider).__name__}, but the "
            f"low-precision format {effective.low_format!r} of {manager_cls.__name__} is written by {wanted}"
        )
    if switch.moves_by_policy:
        from tensorrt_llm._torch.kv_cache_compression.level_policy import (
            level_policy_name,
            registered_level_policies,
        )

        policy_name = level_policy_name(switch.policy_config())
        if policy_name not in registered_level_policies():
            problems.append(
                f"level_mix.policy names {policy_name!r}, which is not a registered level policy "
                f"(registered: {registered_level_policies()})"
            )
        if policy_name == "least_recently_selected":
            from tensorrt_llm._torch.kv_cache_compression.level_policy.dsa_selection import (
                manager_reports_selection,
            )

            if not manager_reports_selection(manager):
                problems.append(
                    "the least_recently_selected policy needs the selection of sparse attention (the DSA "
                    f"family and DeepSeek-V4 report it); {manager_cls.__name__} reports none"
                )
    # The other mechanisms of the KV cache manager: ONE place decides which of them conflict with these
    # levels (level_mix.check_deployment), by three conditions: a low GPU level is built, both precisions
    # exist below the GPU, a method moves pages.
    answer = check_deployment(
        deployment_of(
            manager,
            switch,
            kv_cache_config,
            cold_page_codec_provider,
            is_disagg=is_disagg,
            enable_locality_domains=enable_locality_domains,
            has_kv_connector=has_kv_connector,
        )
    )
    problems.extend(answer.refusals)
    if problems:
        how = (
            "kv_cache_config.level_mix is set"
            if switch.source == "configuration"
            else f"{LEVEL_MIX_ENV} is on"
        )
        raise NotImplementedError(
            f"{how}, but this deployment conflicts with its levels ({manager_cls.__name__}: low-precision "
            f"format {effective.low_format!r}): " + "; ".join(problems) + f". {switch.how_to_turn_off}"
        )
    for warning in answer.warnings:
        message = f"Level-mix: {switch.label}: on {manager_cls.__name__}, {warning}"
        if first_time(message):
            logger.warning(message)
    if manager.is_estimating_kv_cache:
        # The estimation build holds dummy requests only and builds no cold-page codec.
        logger.info("Level-mix: the KV cache estimation build keeps one GPU cache level")
        return None
    manager._level_mix_effective = effective
    manager._level_mix_declaration = declaration
    return switch


def split_gpu_quota(quota: int, switch: LevelMixSwitch) -> tuple[int, int]:
    """The GPU KV budget as (level 0 bytes, level 1 bytes)."""
    low = int(quota * switch.low_fraction)
    return int(quota) - low, low


@dataclass(frozen=True)
class LevelMixCapacity:
    """What the GPU cache levels of a level-mix manager hold, in blocks (one page per block and level). For
    reports only: admission never reads it (a request must fit GPU level 0 by itself, as without level-mix).

    ``level0_blocks`` / ``level1_blocks`` are the pages of the life cycle that is read in place (the DSA latent
    layers, DeepSeek-V4's compressed history) in GPU level 0 (FP8) and GPU level 1 (records). A block has a page
    in exactly one of them. ``other_level0_blocks`` are the level-0 pages of every other pool group (life cycles
    that are read in level 0 only, such as DeepSeek-V4's sliding-window caches).

    Where the blocks of a running request are:

    * a policy mode (``first_last_n``, ``policy``): every block is allocated in level 0; the policy moves
      committed full blocks to level 1 when level 1 has room (best effort);
    * ``cold_page``: every block the request computes stays in level 0 while it runs; level 1 fills when memory
      pressure pushes pages of requests that are not running out of level 0, and a block a request reuses from
      there (or from the host) is read in level 1 as far as level 1 has room. What does not fit is decoded into
      level 0 by the native manager.
    """

    mode: str
    tokens_per_block: int
    level0_blocks: int
    level1_blocks: int
    other_level0_blocks: int
    level1: int = 1  # the cache level that is read in place
    level1_pool_groups: tuple = ()  # its pool groups whose pages are read in place

    def level1_counts(self, native: object) -> tuple[int, int, int]:
        """(blocks in use, blocks free or evictable, blocks) of GPU level 1 now, read-in-place pool groups only."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        stats = native.get_storage_statistics(CacheLevel(self.level1))
        total = sum(int(stats[group].total) for group in self.level1_pool_groups)
        available = sum(int(stats[group].available) for group in self.level1_pool_groups)
        return total - available, available, total

    @property
    def gpu_blocks(self) -> int:
        """Blocks the two GPU levels hold together (level 0 of every pool group, and the low GPU level)."""
        return self.level0_blocks + self.level1_blocks + self.other_level0_blocks

    @property
    def gpu_tokens(self) -> int:
        return self.gpu_blocks * self.tokens_per_block

    def describe(self) -> str:
        tpb = self.tokens_per_block
        text = (
            f"GPU level 0 {self.level0_blocks} blocks ({self.level0_blocks * tpb} tokens), GPU level 1 "
            f"{self.level1_blocks} blocks ({self.level1_blocks * tpb} tokens)"
        )
        if self.other_level0_blocks:
            text += f", other level-0 pool groups {self.other_level0_blocks} blocks"
        return text


def level_mix_capacity(manager: "KVCacheManagerV2", switch: LevelMixSwitch) -> Optional[LevelMixCapacity]:
    """What the GPU levels of a manager that was built with a low GPU level hold; None without one.

    Called as soon as the native manager exists (before the mover is built), so it asks the native manager
    which layer groups are read in place (``is_read_in_place_layer_group``): their pool groups in level 0 and
    in the low GPU level hold the history that can be in either; every other pool group is read in level 0
    only. (Not by page size: a lossless low format keeps the size of the level-0 page.)
    """
    native = manager.impl
    level1 = native.read_in_place_level
    if level1 is None or not switch.has_low_gpu_level:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    level0_stats = native.get_storage_statistics(CacheLevel(0))
    level1_stats = native.get_storage_statistics(CacheLevel(int(level1)))
    groups0 = [int(group) for group in native.get_life_cycle_pool_group_indices(CacheLevel(0))]
    groups1 = [int(group) for group in native.get_life_cycle_pool_group_indices(CacheLevel(int(level1)))]
    converted0, converted1 = set(), set()
    for layer_group, (group0, group1) in enumerate(zip(groups0, groups1)):
        if native.is_read_in_place_layer_group(layer_group):
            converted0.add(group0)
            converted1.add(group1)
    return LevelMixCapacity(
        mode=switch.mode,
        tokens_per_block=int(manager.tokens_per_block),
        level0_blocks=sum(int(level0_stats[group].total) for group in converted0),
        level1_blocks=sum(int(level1_stats[group].total) for group in converted1),
        other_level0_blocks=sum(
            int(stats.total) for group, stats in enumerate(level0_stats) if group not in converted0
        ),
        level1=int(level1),
        level1_pool_groups=tuple(sorted(converted1)),
    )


def reader_scratch_slots(manager: "KVCacheManagerV2", switch: LevelMixSwitch, reader: Optional[object]) -> int:
    """Level-0 slots the reader of the low GPU level may take as scratch, in the pool group of its layer group.

    The DSA reader dequantizes the rows it reads in the low GPU level into scratch rows that the attention
    kernel must reach from the level-0 pool, and in the modes in which a policy moves blocks it takes them
    from that pool: a few slots, at the first step that reads a block in the low GPU level
    (``level_mix_read.LevelMixRead.pool_scratch``, ``dsa/level_mix.py``). The longest request is sized next to
    them (``LevelMixMover.longest_request``), so that a request of exactly that length still fits. The bound is
    the reader's own (``pool_scratch_fits``: the most slots it accepts), not a second copy of its rule.

    0 for a reader that has no such scratch (DeepSeek-V4, the dense staging), without a reader, and in the
    memory-pressure modes, where the scratch is outside the pools.
    """
    fits = getattr(reader, "pool_scratch_fits", None)
    if fits is None or not switch.moves_by_policy or not fits(1):
        return 0
    low, high = 1, 2  # fits(low); the most the reader accepts is in [low, high)
    while fits(high):
        low, high = high, 2 * high
    while low < high - 1:
        middle = (low + high) // 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return low


def keep_last_tokens(manager: "KVCacheManagerV2", switch: LevelMixSwitch) -> int:
    """The newest committed tokens of a request that the policy leaves in level 0.

    The user's last N, plus the tail speculative decoding works on: draft tokens are written behind the
    committed tokens and are rewound or relocated every step (``update_resources``), and the one-model draft
    layers read ``num_extra_kv_tokens`` positions back. Only committed full blocks ever move, so this margin is
    what keeps a block that the next steps still rewrite out of level 1.
    """
    return max(1, switch.last_n + int(manager.max_draft_len) + int(manager.num_extra_kv_tokens))


def reader_layer_groups(reader: Optional[object]) -> tuple:
    """The layer groups a reader of the low GPU level reads there: its ``layer_group_ids``, or the one layer
    group of its layout (the readers of the two record formats); none without a reader."""
    if reader is None:
        return ()
    groups = getattr(reader, "layer_group_ids", None) or (reader.layout.layer_group_id,)
    return tuple(int(group) for group in groups)


def check_reader_layer_groups(manager: "KVCacheManagerV2", reader: object) -> None:
    """Compare, ONCE, when the reader of the low GPU level is attached, the layer groups it reads there with
    the layer groups the native manager reads in place.

    The native rule decides which layer groups are read in place (their committed pages are locked in the low
    GPU level and are never brought back to level 0 to be read); the reader states the same set as its
    ``layer_group_ids``. A layer group only the native manager names would have its pages in the low GPU level
    read as level-0 pages; a layer group only the reader names would be looked up in a level that never holds
    a page of it for attention.

    Raises:
        RuntimeError: The two sets differ. The message names the layer groups of each side.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native = manager.impl
    count = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))
    in_place = {group for group in range(count) if native.is_read_in_place_layer_group(group)}
    reads = set(reader_layer_groups(reader))
    if reads == in_place:
        return
    unread, stray = sorted(in_place - reads), sorted(reads - in_place)
    problems = []
    if unread:
        problems.append(
            f"layer group(s) {unread} are read in place by the native manager, but the attached reader does "
            "not cover them: attention would read other pages in their place"
        )
    if stray:
        problems.append(
            f"layer group(s) {stray} are named by the reader, but the native manager does not read them in "
            "place: none of their pages is ever locked in the low GPU level"
        )
    raise RuntimeError(
        f"Level-mix read: on {type(manager).__name__} the {getattr(reader, 'kind', '?')!r} reader "
        f"({type(reader).__name__}) reads the layer groups {sorted(reads)} in the low GPU level (cache level "
        f"{native.read_in_place_level}), and the native manager reads the layer groups {sorted(in_place)} in "
        f"place there: {'; '.join(problems)}. Give the reader the same layer groups, or tell the native "
        "manager which ones are read in place (KVCacheManagerConfig.read_in_place_layer_groups, "
        "cache_tier_skipped_layer_groups)."
    )


def _declared_low_formats(manager: "KVCacheManagerV2") -> str:
    """The low-precision formats the manager's class declared for this deployment, with the connections each
    can be read through on the GPU, in words (for a start-up message)."""
    formats = model_declaration(manager).low_formats
    if not formats:
        return "none"
    return ", ".join(
        f"{candidate.name!r} ("
        + (f"read through {sorted(candidate.readers)}" if candidate.readers else "no GPU reader")
        + ")"
        for candidate in formats
    )


def _first_low_level(native: object) -> Optional[int]:
    """The first cache level that stores low-precision pages: with a precision list the first LOW level, without
    one (a codec was given to a manager of main's tiers) level 1; None when there is none."""
    count = len(native.cache_tier_list)
    if getattr(native, "has_level_table", False):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

        for level in range(1, count):
            if native.cache_precision(CacheLevel(level)) == CachePrecision.LOW:
                return level
        return None
    return 1 if count > 1 else None


def _page_bytes(native: object, level: int, layer_group: int) -> int:
    """Bytes of one page (the pages of one block) of a layer group at a cache level; 0 where it holds none."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    if not native.holds_layer_group(CacheLevel(level), layer_group):
        return 0
    pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(level))[layer_group]
    return sum(int(size) for size in native.get_storage_statistics(CacheLevel(level))[pool_group].slot_sizes)


def layer_group_kinds(manager: "KVCacheManagerV2") -> list[dict]:
    """What every layer group (life cycle) of a built manager is: ``kind`` is ``full history`` (attention
    without a window), ``sliding window`` (with ``window_tokens`` and ``sink_tokens``), ``sparse`` (attention
    whose history sits in a host-backed sparse pool) or ``state`` (recurrent state, a request region)."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, CacheLevel

    native = manager.impl
    layers = manager.kv_cache_manager_py_config.layers
    # The member order of a group is not specified by the native manager: sorted here.
    members = [
        (sorted({int(buffer.layer_id) for buffer in buffers}), sorted({str(buffer.role) for buffer in buffers}))
        for buffers in native.buffer_grouping
    ]
    kinds = []
    for group in range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))):
        layer_ids, roles = members[group] if group < len(members) else ([], [])
        config = layers[layer_ids[0]] if layer_ids and layer_ids[0] < len(layers) else None
        row = {"layer_group": group, "layers": layer_ids, "roles": roles, "window_tokens": None, "sink_tokens": None}
        if not isinstance(config, AttentionLayerConfig):
            row["kind"] = "state"
        else:
            sparse = {str(buffer.role) for buffer in config.buffers if buffer.is_sparse}
            window = config.sliding_window_size
            if window is not None:
                row["kind"] = "sliding window"
                row["window_tokens"] = int(window)
                row["sink_tokens"] = int(config.num_sink_tokens or 0)
            elif sparse.intersection(roles):
                row["kind"] = "sparse"
            else:
                row["kind"] = "full history"
        kinds.append(row)
    return kinds


def low_level_layer_groups(manager: "KVCacheManagerV2") -> tuple:
    """The layer groups the low-precision levels convert, for a manager without a low GPU level (its reader
    names them otherwise): those whose page at the first low-precision level has another size than their
    level-0 page. With a lossless low format no size differs; then the full-history attention groups, which
    are what a codec converts. Full-history groups come first; never empty."""
    native = manager.impl
    kinds = layer_group_kinds(manager)
    low = _first_low_level(native)
    groups = []
    if low is not None:
        groups = [
            row["layer_group"]
            for row in kinds
            if _page_bytes(native, low, row["layer_group"]) not in (0, _page_bytes(native, 0, row["layer_group"]))
        ]
    full = [row["layer_group"] for row in kinds if row["kind"] == "full history"]
    if not groups:
        groups = full or [0]
    return tuple(sorted(groups, key=lambda group: (group not in full, group)))


_CONVERSION_WORDS = {
    "RAW_COPY": "plain copy",
    "ENCODE_HIGH": "lossless pack",
    "DECODE_HIGH": "lossless unpack",
    "ENCODE_LOW": "encode to low precision",
    "DECODE_LOW": "decode from low precision",
}


def level_names_of(manager: "KVCacheManagerV2", names: Optional[tuple] = None) -> tuple:
    """The names of a built manager's cache levels: the plan's (gpu.hi, gpu.lo, host.hi, ...), or without a
    plan the tier name with ``.hi``, and ``.lo`` for a level that stores what a cold-page codec makes of a
    page."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

    native = manager.impl
    tiers = [str(name) for name in manager._stats_cache_level_tier_names()]
    if names is not None and len(names) == len(tiers):
        return tuple(names)
    return tuple(
        f"{tier}.{'lo' if level and native.cache_precision(CacheLevel(level)) == CachePrecision.LOW else 'hi'}"
        for level, tier in enumerate(tiers)
    )


def life_cycle_rules(
    manager: "KVCacheManagerV2", level_names: Optional[tuple] = None, reader_groups: Iterable[int] = ()
) -> list[dict]:
    """The level rules of every layer group (life cycle), read off the built native manager.

    One row per layer group: what it is (``layer_group_kinds``); ``holds``: the levels it has slots in, with
    the bytes of one page and the slots of its pool group there; ``route``: for each of those levels where its
    pages fall under memory pressure (the native successor of the level, passing by the levels the group
    holds no slots in) and what that hop does to the bytes (``migration_op``; ``changes_size`` says whether
    the page really has another size there: a layer group the low-precision codec does not own is copied
    although the hop is called an encode); ``returns``: for each level below level 0 the GPU level its pages
    come back to when a request needs them, and the conversion; ``read_at``: the levels attention reads its
    pages in; ``reader``: whether the attached reader of the low GPU level covers it; ``shares_pool_group``:
    the layer groups it shares its slots with. Pool groups below level 0 are per PRECISION, not per level: every
    low-precision level has one mapping and every high-precision level below level 0 another, so two layer
    groups that share a pool group in gpu.lo share it in host.lo and disk.lo too.

    Args:
        level_names: The names of the cache levels (gpu.hi, gpu.lo, ...); None takes main's naming (the tier
            name with ``.hi``, or ``.lo`` for a level that stores what a cold-page codec makes of a page).
        reader_groups: The layer groups the attached reader of the low GPU level reads.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native = manager.impl
    count = len(native.cache_tier_list)
    level_names = level_names_of(manager, level_names)
    in_place = native.read_in_place_level
    in_place = None if in_place is None else int(in_place)
    reader_groups = set(int(group) for group in reader_groups)

    def successor(level: int, group: int) -> Optional[int]:
        """Where a page of the group goes when ``level`` is full: the level's successor, or the next one down
        the chain that holds the group."""
        following = native.eviction_successor(CacheLevel(level))
        while following is not None and not native.holds_layer_group(CacheLevel(int(following)), group):
            following = native.eviction_successor(CacheLevel(int(following)))
        return None if following is None else int(following)

    def operation(src: int, dst: int) -> str:
        return native.migration_op(CacheLevel(dst), CacheLevel(src)).name

    def hop(src: int, dst: int, group: int) -> dict:
        name = operation(src, dst)
        return {
            "from": level_names[src],
            "to": level_names[dst],
            "conversion": _CONVERSION_WORDS.get(name, name),
            "changes_size": _page_bytes(native, src, group) != _page_bytes(native, dst, group),
        }

    rules = []
    for row in layer_group_kinds(manager):
        group = row["layer_group"]
        read_in_place = in_place is not None and bool(native.is_read_in_place_layer_group(group))
        held = [level for level in range(count) if native.holds_layer_group(CacheLevel(level), group)]
        holds, route, returns = [], [], []
        for level in held:
            pool_group = int(native.get_life_cycle_pool_group_indices(CacheLevel(level))[group])
            stats = native.get_storage_statistics(CacheLevel(level))[pool_group]
            holds.append(
                {
                    "level": level_names[level],
                    "pool_group": pool_group,
                    "page_bytes": sum(int(size) for size in stats.slot_sizes),
                    "slots": int(stats.total),
                }
            )
            following = successor(level, group)
            if following is None:
                route.append({"from": level_names[level], "to": "drop", "conversion": "dropped", "changes_size": False})
            else:
                route.append(hop(level, following, group))
            if level == 0:
                continue
            # Where a page at this level is locked when a request resumes (the native lockLevel): the low GPU
            # level for a committed page of a layer group that is read there, when it is there already or a
            # plain copy brings it there; level 0 for every other page.
            if read_in_place and level == in_place:
                returns.append(
                    {"from": level_names[level], "to": level_names[level], "conversion": "read where it is",
                     "changes_size": False}
                )
            elif read_in_place and operation(level, in_place) == "RAW_COPY":
                returns.append(hop(level, in_place, group))
            else:
                returns.append(hop(level, 0, group))
        read_at = [level_names[0]] + ([level_names[in_place]] if read_in_place else [])
        rules.append(
            {
                **row,
                "holds": holds,
                "route": route,
                "returns": returns,
                "read_at": read_at,
                "reader": bool(read_in_place and group in reader_groups),
                "shares_pool_group": [],
            }
        )
    # Who shares slots with whom: level 0 has its own pool groups; below it they are per precision.
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CachePrecision

    classes: dict = {}
    for level in range(count):
        if level == 0:
            where = "level 0"
        elif native.cache_precision(CacheLevel(level)) == CachePrecision.LOW:
            where = "every low-precision level"
        else:
            where = "every high-precision level below level 0"
        classes.setdefault(where, []).append(level_names[level])
    for row in rules:
        for where, names in classes.items():
            mine = next((entry for entry in row["holds"] if entry["level"] in names), None)
            if mine is None:
                continue
            partners = sorted(
                other["layer_group"]
                for other in rules
                if other is not row
                and any(
                    entry["level"] == mine["level"] and entry["pool_group"] == mine["pool_group"]
                    for entry in other["holds"]
                )
            )
            if partners:
                row["shares_pool_group"].append({"where": where, "levels": names, "with": partners})
    return rules


def describe_life_cycle_rules(rules: list[dict]) -> list[str]:
    """One line of plain words per layer group, for the start-up log."""
    lines = []
    for row in rules:
        what = row["kind"]
        if row["kind"] == "sliding window":
            what += f" of {row['window_tokens']} tokens" + (
                f" + {row['sink_tokens']} sink tokens" if row["sink_tokens"] else ""
            )
        layers = row["layers"]
        which = (
            f"layers {layers[0]}..{layers[-1]} ({len(layers)})" if len(layers) > 4 else f"layers {layers}"
        ) if layers else "no layer (a region)"
        holds = ", ".join(
            f"{entry['level']} ({entry['slots']} pages of {entry['page_bytes']} bytes)" for entry in row["holds"]
        )

        def words(entry: dict) -> str:
            if entry["to"] == "drop":
                return f"{entry['from']} -> dropped"
            if entry["from"] == entry["to"]:
                return f"{entry['from']}: {entry['conversion']}"
            note = "" if entry["changes_size"] or "copy" in entry["conversion"] or "lossless" in entry[
                "conversion"
            ] else ", same bytes: the low-precision format stores this layer group as it is"
            return f"{entry['from']} -> {entry['to']} ({entry['conversion']}{note})"

        route = "; ".join(words(entry) for entry in row["route"])
        returns = "; ".join(words(entry) for entry in row["returns"]) or "never leaves level 0"
        shares = "; ".join(
            f"with layer group(s) {entry['with']} in {entry['where']} ({', '.join(entry['levels'])})"
            for entry in row.get("shares_pool_group", ())
        )
        lines.append(
            f"layer group {row['layer_group']}: {what}, {which}, buffers {row['roles']}. Holds pages in: {holds}. "
            f"Under memory pressure: {route}. When a request needs a page again: {returns}. "
            f"Attention reads it in: {', '.join(row['read_at'])}."
            + (f" Shares its slots (one pool group) {shares}." if shares else "")
        )
    return lines


def check_life_cycle_rules(manager: "KVCacheManagerV2", rules: list[dict], level_names: tuple) -> list[str]:
    """What the rules of the layer groups say that the user should know, as warnings (returned, not logged).

    Raises:
        RuntimeError: A layer group is read in the low GPU level, but the attached reader does not cover it:
            attention would take its pages there for level-0 pages. Refused, because it would read wrong data.
    """
    in_place = manager.impl.read_in_place_level
    warnings = []
    if in_place is not None:
        low_name = level_names[int(in_place)]
        uncovered = [row["layer_group"] for row in rules if low_name in row["read_at"] and not row["reader"]]
        if uncovered:
            raise RuntimeError(
                f"Level-mix: layer group(s) {uncovered} of {type(manager).__name__} are read in the low GPU "
                f"level ({low_name}): the native manager locks their committed pages there, but the attached "
                "reader does not cover them, so attention would read other pages in their place. Give these "
                "layers a reader, or keep the layer group out of that level (cache_tier_skipped_layer_groups)."
            )
        if manager.impl.eviction_successor(int(in_place)) is None:
            warnings.append(
                f"the low GPU level ({low_name}) has no level below it: a page that falls out of it is dropped, "
                "and a dropped history page removes its block and every later block of the prompt, in every "
                "layer group; a page of a layer group that is not read there but falls into it takes a slot "
                "of the history. Configure a host cache (kv_cache_config.host_cache_size) below it"
            )
        unread = [
            row["layer_group"]
            for row in rules
            if low_name not in row["read_at"] and any(entry["level"] == low_name for entry in row["holds"])
        ]
        if unread:
            warnings.append(
                f"layer group(s) {unread} are never read in the low GPU level ({low_name}) but hold slots "
                "there: their pages in it are plain copies on the way to the next level and take room from "
                "the pages that are read there (level_mix.gpu_lo_only_read_in_place keeps them out, unless "
                "they share a pool group of that level with a layer group that is read there, or no level "
                "is built below it for their pages)"
            )
    below_gpu = [name for name in level_names if not name.startswith("gpu.")]
    if below_gpu and getattr(manager, "_gpu_hi_ends_chain", False):
        # Memory pressure never changes the precision of a page, so a page of gpu.hi leaves it under pressure
        # only into a high-precision level; this layout builds none below the GPU.
        warnings.append(
            f"a level below the GPU exists ({', '.join(below_gpu)}), but pages of {level_names[0]} have no "
            "level to go to under memory pressure: pressure never changes the precision of a page, and no "
            "high-precision level is built below the GPU. Every page that memory pressure pushes out of "
            f"{level_names[0]} is DROPPED (the first and last blocks a first N / last N method keeps there, "
            "every block the method has not moved yet, the pages of a layer group that is never read in the "
            "low GPU level), and a dropped page removes its block and every later block of its prompt: nothing "
            f"of such a prompt can be reused, whatever {', '.join(below_gpu)} still hold of it. To keep those "
            "pages, give the host a high-precision share: kv_cache_config.level_mix.host_lo_fraction below 1 "
            "(or leave it unset: a method that builds gpu.lo then gives the host the split of the GPU)"
        )
    # A block can be reused only while every layer group still has its page, and pages are dropped per pool
    # group when the last level of their route is full. Main sizes the pool groups of a level against each
    # other; what level-mix changes is that a layer group may hold no pages in a level the others do (it
    # skips the low GPU level), so everything it loses from level 0 lands in the next level at once. Compared
    # per layer group: the pages it can hold below level 0, as a multiple of its pages in the last level of
    # its route. A layer group with a much smaller multiple fills its last level, and drops, much earlier.
    retention = {}
    for row in rules:
        below = [entry["slots"] for entry in row["holds"] if entry["level"] != level_names[0]]
        if below and below[-1] > 0:
            retention[row["layer_group"]] = sum(below) / below[-1]
    if len(retention) > 1:
        least, most = min(retention, key=retention.get), max(retention, key=retention.get)
        if retention[least] * 2 < retention[most]:
            by_group = {row["layer_group"]: row for row in rules}
            last = by_group[least]["holds"][-1]
            warnings.append(
                f"layer group {least} holds pages below level 0 only in "
                f"{[entry['level'] for entry in by_group[least]['holds'][1:]]} ({last['slots']} pages in its "
                f"last level {last['level']}), layer group {most} in "
                f"{[entry['level'] for entry in by_group[most]['holds'][1:]]} ({retention[most]:.1f} times the "
                f"pages of its last level): under memory pressure the pages of layer group {least} are "
                f"dropped from {last['level']} much earlier than those of layer group {most}, and a block is "
                "reused only while every layer group still has its page, so what the other layer groups keep "
                f"of those blocks is of no use (give {last['level']} more room)"
            )
    return warnings


# The admission rule of every mode, as the header of the rule table states it (the owner's principle on
# memory pressure: admission is main's rule; a level-mix policy never makes room for a request).
ADMISSION_RULE = "a request must fit {level0} by itself; the policy moves blocks when it can"


def configuration_record(manager: "KVCacheManagerV2") -> dict:
    """What the user wrote that decides the levels of ``manager``, as plain data for the start-up record:
    the level method of ``kv_cache_compression_config`` (its config as written and its class) and
    ``kv_cache_config.level_mix`` as written (None when the user wrote none)."""

    def dump(model: Optional[object]) -> Optional[object]:
        if model is None:
            return None
        to_dict = getattr(model, "model_dump", None)
        return to_dict(exclude_unset=True) if to_dict is not None else repr(model)

    method = getattr(manager, "_level_method", None)
    is_method = getattr(type(method), "is_level_method", False)
    record = {
        "kv_cache_compression_config": dump(getattr(method, "config", None)) if is_method else None,
        "level_method_class": type(method).__name__ if is_method else None,
        "level_mix": dump(getattr(getattr(manager, "_level_mix_kv_cache_config", None), "level_mix", None)),
    }
    old_configuration = getattr(method, "old_configuration", None) if is_method else None
    if old_configuration:
        # The method object was built from an old configuration of main (level_mix_old_configs.py): the
        # mixed-precision dtype ("mixed_dtype") or cold-page compression configured alone ("cold_page").
        record["old_configuration"] = str(old_configuration)
    return record


def start_level_mix(manager: "KVCacheManagerV2", codec_provider: Optional[object]) -> Optional["LevelMixMover"]:
    """Called once by a manager for which level-mix was asked, after its native manager is built: build the
    runtime of the levels (``LevelMixMover``; none when the model family runs with high-precision levels
    only), read the level rules of every layer group off the native manager, log them once in plain words,
    check them, and keep them: ``manager._level_mix_rules``, and with ``TRTLLM_KV_LEVEL_MIX_TRACE`` the file
    ``<prefix>.rank<rank>.rules.json`` next to the trace.

    Raises:
        RuntimeError: A layer group is read in the low GPU level and no reader covers it.
    """
    switch = manager._level_mix
    effective = manager._level_mix_effective
    from .level_mix_api import level_hooks, log_matrix, matrix_summary

    # The delivery of the decision points to the level policies exists on every manager that runs level-mix:
    # with no policy configured it drives the base class, whose defaults are the engine's own behaviour.
    level_hooks(manager)
    mover = LevelMixMover(manager, switch, codec_provider) if switch is not None else None
    try:
        plan = getattr(manager, "_level_plan", None)
        level_names = level_names_of(manager, None if plan is None else tuple(plan.names))
        reader = getattr(mover, "reader", None)
        rules = life_cycle_rules(manager, level_names, reader_layer_groups(reader))
        warnings = check_life_cycle_rules(manager, rules, level_names)
    except BaseException:
        if mover is not None:
            mover.close()
        raise
    summary = {
        "manager": type(manager).__name__,
        "requested_mode": effective.requested_mode if effective is not None else None,
        "mode": effective.mode if effective is not None else None,
        "low_format": effective.low_format if effective is not None else None,
        "reasons": list(effective.reasons) if effective is not None else [],
        "levels": list(level_names),
        # What the user wrote: the level method named in kv_cache_compression_config with its parameters, and
        # kv_cache_config.level_mix as written (None: the method's own default shares). Never a derived block.
        "configuration": configuration_record(manager),
        # Per level its share of its hardware's KV budget, and "given" (pinned by kv_cache_config.level_mix) or
        # "default of <method>".
        "shares": plan.share_rows() if plan is not None else [],
        "admission": ADMISSION_RULE.format(level0=level_names[0]),
        "life_cycles": rules,
        "warnings": warnings,
        # For every ordered pair of levels: memory pressure, an algorithm, a request's return, or not allowed.
        "transition_matrix": matrix_summary(manager),
    }
    manager._level_mix_rules = summary
    logger.info(
        f"Level-mix rules of {type(manager).__name__} (mode {summary['mode']!r}, asked "
        f"{summary['requested_mode']!r}, low-precision format {summary['low_format']!r}; levels "
        f"{', '.join(level_names)}; admission: {summary['admission']}), per layer group:"
    )
    for line in describe_life_cycle_rules(rules):
        logger.info(f"Level-mix rules: {line}")
    log_matrix(manager)
    for warning in warnings:
        logger.warning(f"Level-mix rules of {type(manager).__name__}: {warning}")
    trace_prefix = os.environ.get(TRACE_ENV, "").strip()
    if trace_prefix:
        with open(f"{trace_prefix}.rank{manager.mapping.rank}.rules.json", "w") as rules_file:
            json.dump({"time": round(time.time(), 3), **summary}, rules_file, indent=1)
    return mover


class LevelMixMover:
    """The level-mix runtime of one manager.

    It attaches the read side of the low GPU level, creates the policy object the switch names and drives it
    after every step (``after_step``), gives the policy's level API its native calls (the moves, where a
    request's blocks are, how full the levels are), and records what the levels hold (every setting).

    It takes no part in admission or in memory pressure. A request is admitted when it fits GPU level 0 by
    itself (``longest_request`` only sets the reader's scratch slots aside), the policy moves blocks after a
    step when the low GPU level has room, and what cannot move stays in level 0. One option departs from the
    engine's admission and is off by default: ``TRTLLM_KV_LEVEL_MIX_REUSE_WAIT`` (``admits_reuse``).
    """

    def __init__(self, manager: "KVCacheManagerV2", switch: LevelMixSwitch, codec_provider: object) -> None:
        """
        Raises:
            NotImplementedError: The manager attached no reader for its low GPU level (its codec did not take
                the KV layout, so level-1 pages could not be read where they are), or a required host level
                is missing.
            RuntimeError: The layer groups the attached reader reads in the low GPU level are not the ones
                the native manager reads in place (``check_reader_layer_groups``).
            ValueError: The policy cannot work with the levels that were built.
        """
        self.manager = manager
        self.switch = switch
        native = manager.impl
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        self._tier_names = [str(name) for name in manager._stats_cache_level_tier_names()]
        # The level names of the plan (gpu.hi, gpu.lo, host.hi, ...); without a plan (a manager whose tiers
        # were built elsewhere) the tier names with ".hi" for level 0 and ".lo" below it.
        plan = getattr(manager, "_level_plan", None)
        self.level_names: tuple = (
            tuple(plan.names)
            if plan is not None and len(plan.names) == len(self._tier_names)
            else tuple(
                f"{name}.{'hi' if level == 0 else 'lo'}" for level, name in enumerate(self._tier_names)
            )
        )
        self._plan = plan
        if switch.needs_level_below_gpu and not {"host", "disk"} & set(self._tier_names[1:]):
            raise NotImplementedError(
                f"{switch.label} needs a host cache level or a disk cache level below the GPU, but the "
                f"manager was built with the levels {self._tier_names}; set kv_cache_config.host_cache_size "
                f"or a disk cache. {switch.how_to_turn_off}"
            )
        self.reader = None
        if switch.has_low_gpu_level:
            # The reader of the low GPU level is the model family's (attach_level_mix_reader of its manager).
            reader = manager.attach_level_mix_reader(codec_provider)
            if reader is None:
                raise NotImplementedError(
                    f"{switch.label} is on, but {type(manager).__name__} attached no reader for its low GPU "
                    f"level (low-precision format {getattr(plan, 'low_format', None)!r}; the class declares: "
                    f"{_declared_low_formats(manager)}; codec provider: {type(codec_provider).__name__}): "
                    "the codec provider holds no page layout of that format for this manager's KV cache, or "
                    "the class has no reader for it, so the second GPU cache level could not be read where "
                    f"it is. {switch.how_to_turn_off}"
                )
            # The native rule and the reader must name the same layer groups: compared once, here.
            check_reader_layer_groups(manager, reader)
            self.reader = reader
            # The layer groups the reader reads in the low GPU level (one for the readers of today).
            self.reader_layer_groups: tuple = reader_layer_groups(reader)
            self.layer_group_ids: tuple = self.reader_layer_groups
            self.layer_group_id = int(reader.layout.layer_group_id)
            self.page_bytes = int(reader.layout.page_bytes)
        else:
            # No low GPU level: the layer groups the low-precision levels convert, asked of the native manager.
            # The first one is the one the state and the counters follow.
            self.reader_layer_groups = ()
            self.layer_group_ids = low_level_layer_groups(manager)
            self.layer_group_id = int(self.layer_group_ids[0])
            low_level = _first_low_level(native)
            self.page_bytes = _page_bytes(native, 1 if low_level is None else low_level, self.layer_group_id)
        # The newest committed tokens stay in level 0; the tail that speculative decoding may rewind or relocate
        # (draft tokens, the extra KV tokens of one-model draft layers) is added to the user's last N.
        self.keep_last = keep_last_tokens(manager, switch)
        self.tokens_per_block = int(manager.tokens_per_block)
        # The level-0 slots the reader may take as scratch (policy modes, the DSA reader), and the tokens one
        # request can have in level 0 next to them: a block takes one slot per layer group of that pool group.
        self.level0_scratch_slots = reader_scratch_slots(manager, switch, self.reader)
        self._tokens_beside_scratch: Optional[int] = None
        if self.level0_scratch_slots:
            pool_groups = [int(group) for group in native.get_life_cycle_pool_group_indices(CacheLevel(0))]
            own_group = pool_groups[self.layer_group_id]
            slots = int(native.get_storage_statistics(CacheLevel(0))[own_group].total)
            blocks = (slots - self.level0_scratch_slots) // pool_groups.count(own_group)
            self._tokens_beside_scratch = max(
                0, blocks * self.tokens_per_block - int(manager._kv_alloc_extra_tokens)
            )
        # The native move calls made for the policy. `pages_moved` counts a block once per request that reads
        # it in level 1 after a call.
        self.pages_moved = 0
        self.pages_moved_shared = 0  # of them, by the calls for pages several running requests hold
        self.move_calls = 0
        self.shared_move_calls = 0
        self.move_seconds = 0.0
        self.steps = 0
        #: What the GPU levels hold, for reports (set by the manager right after it built the native manager).
        self.capacity: Optional[LevelMixCapacity] = getattr(manager, "_level_mix_capacity", None)
        # The option TRTLLM_KV_LEVEL_MIX_REUSE_WAIT (0 = off, the default). Request id -> scheduling passes a
        # new request has waited for level-1 room for its reused history.
        self._reuse_waits: dict[int, int] = {}
        self._reuse_wait_limit = max(0, int(os.environ.get(REUSE_WAIT_ENV, "") or _DEFAULT_REUSE_WAIT))
        self.reuse_wait_passes = 0  # passes requests were held back for level-1 room
        self.reuse_waited_requests = 0  # requests that were held back at least once
        self.reuse_admitted_without_room = 0  # requests admitted although level 1 could not take their history
        # (cache level, pool group) -> pages that left the level because a method's transfer needed room in it
        # (watch_destination). The native storage statistics count what memory pressure evicts, not these.
        self.pages_displaced_by_transfers: dict = {}
        # Of them, per level name: what the native counters saw move on (to the level's pressure successor)
        # and saw dropped; "left" is the measured total.
        self.displaced_by_transfers: dict = {}
        self._log_every = max(1, int(os.environ.get(LOG_EVERY_ENV, "64") or "64"))
        self._trace = None
        trace_prefix = os.environ.get(TRACE_ENV, "").strip()
        if trace_prefix:
            self._trace = open(f"{trace_prefix}.rank{manager.mapping.rank}.jsonl", "a", buffering=1)

        # Every cache level, and in each the pool group of the life cycle the record codec converts.
        self._levels = tuple(CacheLevel(level) for level in range(len(self._tier_names)))
        self._pool_groups = tuple(
            native.get_life_cycle_pool_group_indices(level)[self.layer_group_id] for level in self._levels
        )
        # Whether a level stores record pages (LOW). Without a precision list every level below 0 does.
        self._has_level_table = bool(getattr(native, "has_level_table", False))
        self._low_levels = tuple(self._is_low_level(level) for level in range(len(self._levels)))
        self._last_signature: Optional[tuple] = None
        self._poison_cache = None
        if env_flag(CHECK_ENV):
            if hasattr(self.reader, "key_pool_pointers"):
                self._poison_level0_slot_0()
            else:
                # DeepSeek-V4 has no single primary pool and no DSA block table to poison; its read path's own
                # device check (every selected row must have a source) runs with the same variable.
                logger.warning(
                    f"Level-mix check ({CHECK_ENV}): the level-0 slot poison is for the DSA family only; "
                    f"{type(manager).__name__} / {switch.mode} runs without it"
                )
        # The policy object: created from the switch's policy configuration, bound to this manager through
        # the level API, driven by after_step().
        self.policy = None
        self._selection_source = None
        self._known_requests: set[int] = set()
        if self.reader is not None:
            # The selection of sparse attention as the block counter "selected" of the level API, for every
            # policy; the reader counts only once a policy asks for it.
            from .level_mix_api import level_hooks

            def selection_source() -> Optional[object]:
                if self._selection_source is None:
                    from tensorrt_llm._torch.kv_cache_compression.level_policy.dsa_selection import (
                        selection_source_for,
                    )

                    self._selection_source = selection_source_for(self.reader)
                return self._selection_source

            level_hooks(manager).register_block_counter_factory("selected", selection_source)
        policy_config = switch.policy_config()
        if policy_config is not None:
            from tensorrt_llm._torch.kv_cache_compression.level_policy import (
                ManagerLevelApi,
                create_level_policy,
                level_policy_name,
            )

            if level_policy_name(policy_config) == "least_recently_selected":
                # The two-level readers of the sparse families (DSA, DeepSeek-V4) see every layer's selection.
                from tensorrt_llm._torch.kv_cache_compression.level_policy.dsa_selection import (
                    selection_source_for,
                )

                self._selection_source = selection_source_for(self.reader)
            # A level method the executor handed over (manager._level_method) is the policy object: it is
            # bound by the executor (KvLevelPolicy.bind_kv_cache_managers) and driven by the executor's
            # resource cycle. The runtime creates none of its own then.
            policy = (
                None
                if getattr(type(getattr(manager, "_level_method", None)), "is_level_method", False)
                else create_level_policy(policy_config, selection_source=self._selection_source)
            )
            if policy is not None:
                policy.bind_level_api(ManagerLevelApi(manager, self))
                self.policy = policy
        quotas = ", ".join(
            f"level {int(level)} ({name}) {native.get_quota(level) / (1 << 30):.2f} GiB"
            for level, name in zip(self._levels, self.level_names)
        )
        if switch.keeps_window:
            what = (
                f"blocks of {self.tokens_per_block} tokens outside the first {switch.first_n} and the last "
                f"{self.keep_last} committed tokens of a request move to level {self.reader.layout.level} "
                "after each step, when that level has room (a block that cannot move stays in level 0)"
            )
        elif switch.moves_by_policy:
            handed = getattr(manager, "_level_method", None)
            if getattr(type(handed), "is_level_method", False):
                # The method object main's factory built: bound by the executor after this manager is built.
                what = (
                    f"the level method {getattr(getattr(handed, 'config', None), 'algorithm', None)!r} "
                    f"({type(handed).__name__}) moves blocks to level {self.reader.layout.level}; the "
                    "executor's resource cycle drives it"
                )
            else:
                what = (
                    f"the {level_policy_name(policy_config)} policy moves blocks to level "
                    f"{self.reader.layout.level}"
                )
        elif switch.has_low_gpu_level:
            what = (
                "no policy move: memory pressure sends pages level 0 -> level 1 (converted to records once), "
                "level 1 -> host (plain copy) and back host -> level 1 (plain copy), where they are read"
            )
        else:
            what = (
                "no low GPU level: memory pressure sends pages level 0 -> host converted to the low-precision "
                "format, and they are decoded back into level 0 when a request needs them"
            )
        in_place = (
            f"level {self.reader.layout.level} is read in place: {self.reader.layout.num_slots} pages of "
            f"{self.page_bytes} bytes ({self.reader.layout.rows_per_page} rows)"
            if self.reader is not None
            else f"low-precision pages of {self.page_bytes} bytes below the GPU (layer group "
            f"{self.layer_group_id}; format {getattr(plan, 'low_format', None)!r})"
        )
        logger.info(
            f"Level-mix: on ({switch.label}; level layout {switch.mode}). Quotas: {quotas}; {in_place}; {what}"
        )
        longest = self.longest_request(int(manager.max_seq_len))
        logger.info(
            "Level-mix admission: a request must fit GPU level 0 (gpu.hi) by itself, as without a low GPU "
            f"level; the longest request (prompt and generated tokens) is {longest} tokens"
            + (
                f" (level 0 alone holds {int(manager.max_seq_len)}; {self.level0_scratch_slots} of its slots "
                "are set aside for the scratch of the reader of the low GPU level)"
                if longest < int(manager.max_seq_len)
                else ""
            )
            + (
                "; a longer request is refused directly"
                if manager.level_mix_request_limit() is not None
                # Main's cold-page compression configured alone (level_mix_old_configs.py).
                else "; this old configuration keeps main's admission (no request is refused because of the levels)"
            )
            + ". Memory pressure is the engine's own: no page moves, "
            "and no request waits, because of the precision of a level"
            + (
                f", except the option {REUSE_WAIT_ENV}={self._reuse_wait_limit} (a new request waits up to "
                "that many passes for room in the low GPU level for the history it reuses)"
                if self._reuse_wait_limit and self.reader is not None
                else ""
            )
        )
        if plan is not None:
            for line in plan.describe().splitlines():
                logger.info(f"Level-mix plan: {line}")
            # The shares: what kv_cache_config.level_mix gives is pinned, what it leaves out is the method's
            # own default; and the trade they make (more low-precision GPU memory = a shorter longest request).
            for line in plan.describe_shares():
                logger.info(f"Level-mix share: {line}")
            both = f"; gpu.hi and gpu.lo together hold {self.capacity.gpu_tokens} tokens" if self.capacity else ""
            logger.info(
                f"Level-mix shares: the longest request (prompt and generated tokens) is {longest} tokens: it "
                f"must fit gpu.hi by itself{both}"
            )

    def _is_low_level(self, level: int) -> bool:
        """Whether cache level ``level`` stores record pages."""
        if level == 0:
            return False
        if not self._has_level_table:
            return True
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CachePrecision

        return self.manager.impl.cache_precision(self._levels[level]) == CachePrecision.LOW

    # Counters of the first-N / last-N policy, kept readable here (tests and reports read them from the mover).
    @property
    def retry_calls(self) -> int:
        return int(getattr(self.policy, "retry_calls", 0))

    @property
    def pages_moved_on_retry(self) -> int:
        return int(getattr(self.policy, "pages_moved_on_retry", 0))

    def _poison_level0_slot_0(self) -> None:
        """Debug check: take level-0 slot 0 before any request can, and fill it with FP8 NaN bytes.

        A page index of -1 (the block is not in level 0) is turned into page 0 by the generic page-table copy
        (``kvCacheManagerV2Utils.cu``) and by ``DSACacheManagerV2.get_pool_block_indices``. With this slot
        poisoned, a reader that follows such an entry computes NaN instead of silently reading the rows of
        whichever request owns slot 0.

        Raises:
            RuntimeError: Slot 0 could not be reserved.
        """
        manager = self.manager
        native = manager.impl
        cache = native.create_kv_cache(None, None, id=_POISON_CACHE_ID)
        native.mark_stats_excluded(_POISON_CACHE_ID)
        try:
            if not cache.resume(manager._stream.cuda_stream):
                raise RuntimeError("Level-mix check: could not allocate the page to poison")
            # Never committed, so the reuse tree can never hand this page to a request.
            cache.stop_committing()
            if not cache.resize(1):
                raise RuntimeError("Level-mix check: could not allocate the page to poison")
            slot = int(cache.get_base_page_indices(self.layer_group_id)[0])
            if slot != 0:
                raise RuntimeError(
                    f"Level-mix check: the first level-0 page is slot {slot}, not slot 0; the poison would "
                    "not be where a missing page index points"
                )
        except BaseException:
            cache.close()
            native.clear_stats_excluded(_POISON_CACHE_ID)
            raise
        self._poison_cache = cache
        # The bytes are written by after_step(): the manager's views of its pools exist only once the
        # subclass has finished its own construction, and warm-up may scrub the pools.
        logger.warning(
            f"Level-mix check ({CHECK_ENV}): level-0 slot 0 is reserved and holds FP8 NaN bytes from the "
            "first step on; a read of a level-1 block through a level-0 page table then yields NaN"
        )

    def poison_slot_0(self) -> None:
        """(Re)write the NaN bytes of the reserved level-0 slot: the latent and the indexer keys of every layer."""
        manager = self.manager
        manager.get_unique_primary_pool()[0].view(torch.uint8).fill_(_FP8_NAN_BYTE)
        for global_layer, local_layer in manager.layer_offsets.items():
            if manager.indexer_k_cache_pool_per_layer[local_layer] is not None:
                manager.get_indexer_k_cache_buffers(global_layer)[0].fill_(_FP8_NAN_BYTE)

    # ---- after a step -------------------------------------------------------------------------------------------

    def after_step(self, requests: Iterable[object], attn_metadata: Optional[object] = None) -> None:
        """Drive the policy for the step that just committed. Call after the step's commit, before the next
        ``prepare()``: the only moment at which the pages of a running request may move.

        Args:
            requests: The requests of the step whose KV caches this manager updated.
            attn_metadata: The attention metadata, when the caller has it (the generation update; for the read
                counters). The context update passes none.
        """
        manager = self.manager
        if self._poison_cache is not None:
            self.poison_slot_0()
        requests = list(requests)
        moved_before = self.pages_moved
        # The decision points of the step (on_step_end, on_generation_step_end, on_level_pressure) of every
        # level policy bound to this manager: the one the configuration names, one bound from outside, or the
        # base class (level_mix_api.LevelHooks).
        from .level_mix_api import level_hooks

        level_hooks(manager).drive_step(requests, attn_metadata)
        moved_now = self.pages_moved - moved_before
        self.steps += 1
        pressure_moved = False
        if not self.switch.moves_by_policy and attn_metadata is None and requests:
            # Only memory pressure moves pages here, and it does so when a prefill chunk allocates or reuses
            # blocks: look at the levels after every context update (a few native calls), not every token.
            signature = self._signature()
            pressure_moved = signature != self._last_signature
            self._last_signature = signature
        if moved_now or pressure_moved or self.steps % self._log_every == 0:
            self.record(moved_now, attn_metadata)

    def watch_destination(self, level: int):
        """Called right before a method's transfer into cache level ``level``; returns the function to call
        right after it. Between the two calls only the transfer runs, so the pages that LEFT the level are
        the pages that entered it minus the growth of what it holds: the transfer displaced them to make room
        (its destination makes room the old way: unused pages fall along the level's pressure cell, or are
        dropped where the chain ends or their priority is below the offload floor). Counted per pool group.
        """
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        native = self.manager.impl
        counters = getattr(native, "get_level_counters", None)
        if counters is None:
            return lambda: None
        cache_level = CacheLevel(int(level))

        def snapshot():
            used = [int(stat.total) - int(stat.free) for stat in native.get_storage_statistics(cache_level)]
            pool_groups = [int(index) for index in native.get_life_cycle_pool_group_indices(cache_level)]
            entered, moved_on = [0] * len(used), 0
            counted = counters()
            for src, dst, group, _cause, pages in counted["moved"]:
                if int(dst) == int(level):
                    entered[pool_groups[int(group)]] += int(pages)
                if int(src) == int(level):
                    moved_on += int(pages)
            dropped = sum(int(pages) for at, _group, pages in counted["dropped"] if int(at) == int(level))
            return used, entered, moved_on, dropped

        before = snapshot()

        def finish() -> None:
            after = snapshot()
            left_total = 0
            for pool_group, (used_before, used_after) in enumerate(zip(before[0], after[0])):
                left = (after[1][pool_group] - before[1][pool_group]) - (used_after - used_before)
                if left > 0:
                    key = (int(level), pool_group)
                    self.pages_displaced_by_transfers[key] = self.pages_displaced_by_transfers.get(key, 0) + left
                    left_total += left
            if left_total:
                name = self.level_names[int(level)]
                row = self.displaced_by_transfers.setdefault(name, {"left": 0, "moved_on": 0, "dropped": 0})
                row["left"] += left_total
                row["moved_on"] += after[2] - before[2]
                row["dropped"] += after[3] - before[3]

        return finish

    def released(self) -> None:
        """A request gave up its locks (it was closed or suspended): shared pages may be movable now.

        Only a note for the policy: nothing moves here. The policy looks again at its next ``after_step``.
        """
        # The policies are told by the manager's hook delivery, with the request
        # (level_mix_api.LevelHooks.request_suspended: on_request_suspended, on_locks_released).

    def resumed(self, request_id: int) -> None:
        """The KV cache of ``request_id`` was suspended and is active again.

        Pages of it that had left the GPU came back into the low GPU level as far as that level had room and
        were decoded into level 0 otherwise, also for blocks the policy had moved before. Only a note for the
        policy, so that it knows where the request's blocks are now: nothing moves here, and the resume does
        not depend on it. The policy moves such a block again after a later step of the request, when the low
        GPU level has room.
        """
        # The policies are told by the manager's hook delivery (level_mix_api.LevelHooks.request_resumed).

    def longest_request(self, level0_tokens: int) -> int:
        """The longest request (prompt and generated tokens) the manager serves.

        ``level0_tokens`` is the engine's answer: what GPU level 0 holds of one request (the manager's
        ``max_seq_len``, from the native clamp on level 0). The low GPU level adds nothing to it. In the modes
        in which the reader takes its scratch from the level-0 pool, those slots are set aside
        (``reader_scratch_slots``), so that a request of exactly this length fits next to them.
        """
        if self._tokens_beside_scratch is None:
            return level0_tokens
        return min(level0_tokens, self._tokens_beside_scratch)

    def forget(self, request_id: int, held_locks: bool = True) -> None:
        """Drop the bookkeeping of a request whose KV cache is being closed.

        Args:
            held_locks: Whether the cache was active, so that closing it releases page locks (pages it shared
                with a running request may then move). A cache that was never resumed or is suspended holds
                no lock.
        """
        # Not `_reuse_waits`: a request that is held back gives its cache up (the scheduler releases a first
        # chunk it did not schedule) and matches its prefix again on the next pass; its count goes on.
        self._known_requests.discard(request_id)
        # The policies are told by the manager's hook delivery (level_mix_api.LevelHooks.request_closed:
        # on_request_finish, on_locks_released).

    def set_level_policy(self, policy: object) -> None:
        """Drive ``policy`` from now on (a policy bound from outside with ``bind_kv_cache_managers``)."""
        self.policy = policy

    # ---- the native calls of the level API (level_policy.ManagerLevelApi) -----------------------------------------

    def move_outside_window(self, kv_cache: object, keep_first_tokens: int, keep_last_tokens: int) -> tuple:
        """One native move call for one request: ``(moved, locked by others, no room)`` pages."""
        started = time.perf_counter()
        result = tuple(
            int(count)
            for count in kv_cache.move_committed_pages_to_read_in_place_level_detailed(
                int(keep_first_tokens), int(keep_last_tokens)
            )
        )
        self.move_seconds += time.perf_counter() - started
        self.move_calls += 1
        self.pages_moved += result[0]
        return result

    def move_shared_outside_window(
        self, kv_caches: list, keep_first_tokens: int, keep_last_tokens: int
    ) -> list:
        """One native call for several running requests: a level-0 page that only they hold, each of them
        outside its kept head and tail, is converted once, and each of them reads it in level 1 afterwards."""
        started = time.perf_counter()
        results = [
            tuple(int(count) for count in result)
            for result in self.manager.impl.move_committed_pages_to_read_in_place_level(
                kv_caches, int(keep_first_tokens), int(keep_last_tokens)
            )
        ]
        self.move_seconds += time.perf_counter() - started
        self.move_calls += 1
        self.shared_move_calls += 1
        moved = sum(result[0] for result in results)
        self.pages_moved += moved
        self.pages_moved_shared += moved
        return results

    def block_levels(self, kv_cache: object) -> list:
        """The cache level of every block of an active request (its converted life cycle): 0, the read-in-place
        level, or -1 for a block without a page."""
        import numpy as np

        count = int(kv_cache.num_blocks)
        if count == 0:
            return []
        base = np.frombuffer(
            kv_cache.get_base_page_indices(self.layer_group_id), dtype=np.int32, count=count
        )
        levels = np.where(base >= 0, 0, -1)
        if self.reader is not None:
            in_place = np.asarray(kv_cache.get_in_place_page_indices(self.layer_group_id)[:count])
            levels = np.where(in_place >= 0, int(self.reader.layout.level), levels)
        return levels.tolist()

    def level_bytes(self) -> dict:
        """Level name -> (quota, free, evictable) bytes of the converted life cycle's pool group there."""
        native = self.manager.impl
        result = {}
        for level, pool_group, name in zip(self._levels, self._pool_groups, self.level_names):
            stats = native.get_storage_statistics(level)[pool_group]
            slot = sum(int(size) for size in stats.slot_sizes)
            result[name] = (int(stats.total) * slot, int(stats.free) * slot, int(stats.evictable) * slot)
        return result

    def transferable_levels(self) -> list:
        """The (from, to) level names a page can move between in one hop."""
        native = self.manager.impl
        names = self.level_names
        pairs = []
        for src in range(len(names)):
            for dst in range(len(names)):
                if src != dst and (
                    not self._has_level_table or native.can_migrate(self._levels[dst], self._levels[src])
                ):
                    pairs.append((names[src], names[dst]))
        return pairs

    # ---- the option TRTLLM_KV_LEVEL_MIX_REUSE_WAIT (off by default) ----------------------------------------------

    def admits_reuse(self, request_id: int, kv_cache: object) -> bool:
        """Whether a new request may take the history it matched in the reuse tree now. Always True unless the
        option ``TRTLLM_KV_LEVEL_MIX_REUSE_WAIT`` is set to a number of passes above 0.

        By default a request is admitted as without level-mix: pages of its history that are below GPU level 1
        (host, disk) come up into level 1 as far as level 1 has room, and the native manager decodes the rest
        into level 0. With the option, the request is held back instead while level 1 cannot take its history
        because other running requests read their pages there: this answers False, so that the scheduler
        tries again on its next pass, when those requests may have finished. It answers True when level 1 has
        the room, when nothing is locked there (waiting would not help), and after the configured number of
        passes. Pages that already are in level 1 need no room, also when another running request reads them.

        Args:
            kv_cache: The request's cache before its first resume (the reuse match is taken at creation).
        """
        if self.reader is None or self._reuse_wait_limit == 0:
            return True
        level = int(self.reader.layout.level)
        # Reused tokens by the level their coldest page was at when the match was taken. Only record pages
        # (the low-precision levels below the GPU) come up into level 1; a page of a high-precision host or
        # disk level returns to level 0.
        cached = list(kv_cache.cached_tokens_by_level)
        need = -(
            -sum(
                int(tokens)
                for below, tokens in enumerate(cached[level + 1 :], level + 1)
                if below >= len(self._low_levels) or self._low_levels[below]
            )
            // self.tokens_per_block
        )
        if need == 0:
            return True
        stats = self.manager.impl.get_storage_statistics(self._levels[level])[self._pool_groups[level]]
        available, locked = int(stats.available), int(stats.total) - int(stats.available)
        waited = self._reuse_waits.get(request_id, 0)
        if need <= available or locked == 0:
            self._reuse_waits.pop(request_id, None)
            return True
        if waited >= self._reuse_wait_limit:
            self._reuse_waits.pop(request_id, None)
            self.reuse_admitted_without_room += 1
            logger.info(
                f"Level-mix: request {request_id} reuses {need} blocks that are read in level {level}, which "
                f"has room for {available} ({locked} are locked by running requests); admitted after {waited} "
                "scheduling passes, the rest is decoded into level 0"
            )
            return True
        if waited == 0:
            self.reuse_waited_requests += 1
            if len(self._reuse_waits) > 4096:  # requests that were cancelled while they waited
                self._reuse_waits.clear()
        self._reuse_waits[request_id] = waited + 1
        self.reuse_wait_passes += 1
        return False

    # ---- state --------------------------------------------------------------------------------------------------

    def _signature(self) -> tuple:
        """Pages in use and the movement counters of the converted life cycle in every level."""
        native = self.manager.impl
        signature = []
        for level, pool_group in zip(self._levels, self._pool_groups):
            stats = native.get_storage_statistics(level)[pool_group]
            signature.append(
                (int(stats.total) - int(stats.free), int(stats.evicted_blocks), int(stats.restored_blocks))
            )
        return tuple(signature)

    def state(self, attn_metadata: Optional[object] = None) -> dict:
        """Pages in use per level and the movement counters, of the converted life cycle and of the others.

        ``level<i>_*`` are the pool group of the life cycle the record codec converts (the DSA latent layers,
        DeepSeek-V4's compressed history) in cache level ``i``; ``tiers[i]`` names the level's memory.
        ``level<i>_evicted_pages`` counts pages that left level ``i`` for a level below, and
        ``level<i>_restored_pages`` pages that came into level ``i`` from a level below (the native manager
        counts them only when its statistics are on). So ``level0_evicted_pages`` = pages converted to records,
        ``level0_restored_pages`` = pages decoded back into level 0, and with a low GPU level and a host level
        ``level1_evicted_pages`` / ``level1_restored_pages`` = plain copies GPU low -> host / host -> GPU low.
        ``other_groups`` lists every other pool group (life cycles that are never read in place, such as
        DeepSeek-V4's sliding-window caches) as ``[level, pool group, in use, total, evicted, restored]``.
        """
        native = self.manager.impl
        state = {"step": self.steps, "mode": self.switch.mode, "source": self.switch.source,
                 "tiers": self._tier_names, "levels": list(self.level_names),
                 "layer_group": self.layer_group_id, "layer_groups": list(self.layer_group_ids),
                 "pages_moved": self.pages_moved, "move_calls": self.move_calls,
                 "move_ms": round(1000 * self.move_seconds, 2),
                 # Blocks the first-N / last-N policy wanted in level 1 that are still in level 0 (shared with
                 # another running request, or level 1 was full), the tries made for them and what those tries
                 # moved; zero without that policy.
                 "left_behind_blocks": 0, "left_behind_requests": 0,
                 "retry_calls": 0, "pages_moved_on_retry": 0, "retry_ms": 0.0,
                 # Calls that moved pages several running requests hold, and the blocks they moved (counted
                 # once per request that holds them, as `pages_moved` does).
                 "shared_move_calls": self.shared_move_calls, "pages_moved_shared": self.pages_moved_shared,
                 # Pages that left a level because a method's transfer needed room in it, per level name:
                 # "left" (measured around every transfer), and of them what the native counters saw move on
                 # to the level's pressure successor ("moved_on") and saw dropped ("dropped").
                 "displaced_by_transfers": {name: dict(row) for name, row in self.displaced_by_transfers.items()},
                 # Level-0 slots set aside for the reader's scratch in the longest request (0: none taken there).
                 "level0_scratch_slots": self.level0_scratch_slots,
                 # The option TRTLLM_KV_LEVEL_MIX_REUSE_WAIT (0 = off): new requests held back until level 1
                 # had room for the history they reuse.
                 "reuse_wait_limit": self._reuse_wait_limit,
                 "reuse_waited_requests": self.reuse_waited_requests,
                 "reuse_wait_passes": self.reuse_wait_passes,
                 "reuse_admitted_without_room": self.reuse_admitted_without_room}
        other_groups = []
        for level, own_group in zip(self._levels, self._pool_groups):
            name = f"level{int(level)}"
            for pool_group, stats in enumerate(native.get_storage_statistics(level)):
                in_use = int(stats.total) - int(stats.free)
                if pool_group != int(own_group):
                    other_groups.append([int(level), pool_group, in_use, int(stats.total),
                                         int(stats.evicted_blocks), int(stats.restored_blocks)])
                    continue
                state[f"{name}_pages_in_use"] = in_use
                state[f"{name}_pages_total"] = int(stats.total)
                state[f"{name}_pages_evictable"] = int(stats.evictable)
                # Counted by the native manager only when its statistics are on (enable_stats).
                state[f"{name}_restored_pages"] = int(stats.restored_blocks)
                state[f"{name}_evicted_pages"] = int(stats.evicted_blocks)
        state["other_groups"] = other_groups
        if self.policy is not None:
            state["policy"] = getattr(self.policy.config, "name", type(self.policy).__name__)
            state.update(self.policy.stats())
        if self._has_level_table:
            # Pages of the converted life cycle each conversion moved (the native level table's counters):
            # ENCODE_LOW / DECODE_LOW are the record codec (level 0 <-> a low-precision level), ENCODE_HIGH /
            # DECODE_HIGH the lossless pack of a high-precision host or disk level, RAW_COPY the plain copies
            # between levels of one precision. `migration_op_pages_all` sums every life cycle (the pages of a
            # life cycle the codec does not own are counted by the levels they moved between, although their
            # bytes are copied). `device_level_moves`: pages that moved GPU high -> GPU low, GPU low -> GPU high.
            state["migration_op_pages"] = {
                str(name): int(pages)
                for name, pages in native.migration_op_pages(self.layer_group_id).items()
            }
            state["migration_op_pages_all"] = {
                str(name): int(pages) for name, pages in native.migration_op_pages().items()
            }
            state["device_level_moves"] = [int(count) for count in native.device_level_moves()]
            counters = getattr(native, "get_level_counters", None)
            if counters is not None:
                # What changed level and WHY, from the native counters, summed over the layer groups:
                # "<from>-><to>" -> {cause: pages}, cause PRESSURE (memory pressure), ALGORITHM (a method's
                # transfer), RETURN (a request took the page back) or PREFETCH; the pages dropped per level;
                # and the pages whose return level had no room (0 by construction: nothing falls back).
                counted = counters()
                by_cause: dict = {}
                for src, dst, _, cause, pages in counted["moved"]:
                    pair = f"{self.level_names[int(src)]}->{self.level_names[int(dst)]}"
                    causes = by_cause.setdefault(pair, {})
                    causes[str(cause)] = causes.get(str(cause), 0) + int(pages)
                state["moved_by_cause"] = by_cause
                dropped: dict = {}
                for level, _, pages in counted["dropped"]:
                    name = self.level_names[int(level)]
                    dropped[name] = dropped.get(name, 0) + int(pages)
                state["dropped_pages"] = dropped
        # Every CUDA graph has its own metadata copy, so the per-manager sum (when the reader has one) is the
        # complete count; the metadata the executor passes in covers only the forwards outside a graph.
        read_counts = getattr(self.reader, "read_counts", None)
        if read_counts is None:
            read_counts = getattr(getattr(attn_metadata, "level_mix", None), "read_counts", None)
        if read_counts is not None:
            state["rows_read"] = read_counts()
        if self.reader is not None:
            # Which connection read the low GPU level: the reader's piece ("staging" / "gather"), the
            # connection asked for when the reader was attached, and the one the last step took.
            state["read_kind"] = getattr(self.reader, "kind", None)
            state["read_requested"] = getattr(self.reader, "requested_read_mode", None)
            taken = getattr(self.reader, "read_taken", None)
            state["read_taken"] = taken() if taken is not None else None
        return state

    def record(self, moved_now: int = 0, attn_metadata: Optional[object] = None) -> dict:
        """Log the state (and append it to the trace file when one is set)."""
        state = self.state(attn_metadata)
        state["moved_now"] = moved_now
        in_use = ", ".join(
            f"level {index} ({name}) {state[f'level{index}_pages_in_use']}/{state[f'level{index}_pages_total']}"
            for index, name in enumerate(self._tier_names)
        )
        left = ", ".join(
            f"level {index} {state[f'level{index}_evicted_pages']}" for index in range(len(self._tier_names) - 1)
        )
        came = ", ".join(
            f"level {index} {state[f'level{index}_restored_pages']}" for index in range(1, len(self._tier_names) - 1)
        )
        logger.info(
            f"Level-mix: step {state['step']}: moved {moved_now} pages to level 1 ({state['pages_moved']} so "
            f"far); in use {in_use}; pages that left for a level below so far: {left}; pages that came up into "
            f"a low level so far: {came or 'none'}; copied back to level 0 so far "
            f"{state['level0_restored_pages']}; rows read {state.get('rows_read')}"
        )
        if self._trace is not None:
            self._trace.write(json.dumps({"time": round(time.time(), 3), **state}) + "\n")
        return state

    def close(self) -> None:
        """Before the native manager frees its pools: drop the views of the level-1 pool."""
        if self._trace is not None:
            self._trace.close()
            self._trace = None
        if self._poison_cache is not None:
            self._poison_cache.close()
            self.manager.impl.clear_stats_excluded(_POISON_CACHE_ID)
            self._poison_cache = None
        if self._selection_source is not None:
            self._selection_source.release()
            self._selection_source = None
        if self.reader is not None:
            self.reader.release()
