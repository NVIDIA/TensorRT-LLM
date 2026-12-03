# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: what a manager's arguments ask for, the level plan handed to the native manager, and what KV cache
manager V2 does with it.

A manager's levels come from its own arguments only: ``kv_cache_config.cache_levels`` (the user's shares, or an internal
``levels.methods.layout.LevelLayout`` with a mode, which tests and main's entries build) and the level method it is
handed as its codec provider (``read_cache_levels_switch``). The modes of a layout::

    mode: offload                 high precision everywhere (main's tiers; nothing of this module is used)
    mode: cold_page               GPU high, host / disk low: pages are converted by the record codec on the way down
                                  and decoded back into level 0 when a request needs them
    mode: no_requant_cold_page    GPU high, GPU low (records, read in place), host / disk low: under pressure pages
                                  go GPU high -> GPU low (converted once) -> host (plain copy) and back to GPU low
    mode: first_last_n            the first-N / last-N policy moves the middle of every sequence to GPU low; with a
                                  high-precision host level (host_lo_fraction < 1) the kept blocks leave the GPU in
                                  FP8 (four levels; six with a disk)
    mode: policy                  the level method the manager is handed moves blocks along the cells it defines

``table.build_level_plan`` turns it into the level list (gpu.hi, gpu.lo, host.hi, host.lo, disk.hi, disk.lo, as
far as they are built); ``level_plan_tiers`` splits main's tier list by it and adds the precision list and the
routes of the native level table; ``CacheLevelsMover`` binds the policy object (``levels/methods``) and drives it
after every step.

The variables of the levels report; none of them builds or changes a level::

    TRTLLM_KV_CACHE_LEVELS_TRACE=<path prefix>    one JSON line per page move / every LOG_EVERY steps, per rank
    TRTLLM_KV_CACHE_LEVELS_LOG_EVERY=<steps>      how often the state is logged when nothing moved (default 64)

Every KV-cache-manager-V2 class runs through this module. What a model family adds are four methods of its
manager class (defaults on ``KVCacheManagerV2``): ``cache_levels_low_formats`` (its low-precision page formats),
``create_cache_levels_codec_provider`` (the codec that writes them), ``cache_levels_gpu_lo_unsupported_reasons`` (why a
low-precision GPU level cannot be read) and ``attach_cache_levels_reader`` (the reader of that level). A family that
cannot read a low GPU level, or has no low-precision format, runs with the levels it supports and one warning
says why (``effective_cache_levels``).

Two families read a low GPU level today: the DSA family (``DSACacheManagerV2``, GLM-5.2: FP8 latent of 576 bytes
per token, 352-byte records) and DeepSeek-V4 (``DeepseekV4CacheManager``: FP8 compressed rows of 512 bytes,
288-byte records; its sliding-window caches and compressor state stay in level 0). Their read side is
``levels/read/base.py`` + ``levels/read/sparse_dsa.py`` and ``levels/read/sparse_dsv4.py``. The others (dense
K/V, dense MLA, the hybrid recurrent families, MiniMax-M3) store host and disk pages with main's NVFP4 cold-page
codec (format ``cold_page_blob``) or in high precision. ``low_format: raw`` stores the low-precision levels
losslessly, for verification.

Every layer group (life cycle) has its own rules: the levels it holds pages in, where its pages go under memory
pressure and what each hop does to them, where they return when a request needs them, and the levels attention
reads them in. ``life_cycle_rules`` reads them off the built native manager; they are logged once at start-up.

Admission and memory pressure are the engine's own in every mode. A request must fit GPU level 0 (gpu.hi) by
itself, exactly as without a low GPU level; a longer one is refused directly
(``KVCacheManagerV2.cache_levels_refusal``). A policy moves committed blocks of running requests to the low GPU
level when that level has room; a block that cannot move stays in level 0, and nothing waits for it or counts
on it. No path that handles "not enough memory" (admission, allocation, suspend and resume, the scheduler's
waiting and recompute decisions) moves, keeps or chooses pages by their precision: this module only tells the
engine which levels exist and which of them are GPU memory.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.switch import (
    deployment_facts,
    first_time,
    set_deployment_facts,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.table import (
    COLD_PAGE_BLOB,
    GPU_LO,
    RAW_FORMAT,
    CacheLevelsFacts,
    CacheLevelsSettings,
    Deployment,
    EffectiveCacheLevels,
    Hardware,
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
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

TRACE_ENV = "TRTLLM_KV_CACHE_LEVELS_TRACE"
LOG_EVERY_ENV = "TRTLLM_KV_CACHE_LEVELS_LOG_EVERY"
SHORT_SEQ_MHA_ENV = "TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD"

# The kinds of level layout a switch runs (the layout's modes map onto them, ``_switch_from_config``).
MODE_FIRST_LAST_N = "first_last_n"  # a low GPU level filled by the first-N / last-N policy
MODE_POLICY = "policy"  # a low GPU level filled by another policy
MODE_COLD_PAGE = (
    "cold_page"  # a low GPU level filled by memory pressure (mode no_requant_cold_page)
)
MODE_COLD_PAGE_HOST = "cold_page_host"  # no low GPU level (mode cold_page)

#: The attribute of the cold-page codec provider on which the executor leaves the attention backend's name.
ATTN_BACKEND_ATTRIBUTE = "cache_levels_attn_backend"
#: The attribute of the provider on which the executor leaves whether prompts are prefilled in chunks.
CHUNKED_PREFILL_ATTRIBUTE = "cache_levels_chunked_prefill"
#: The attribute of the provider on which the executor leaves whether the draft layers of one-model speculative
#: decoding get a separate draft KV cache manager.
SEPARATE_DRAFT_ATTRIBUTE = "cache_levels_separate_draft_kv"


@dataclass(frozen=True)
class CacheLevelsSwitch:
    """What a manager's arguments ask for: ``kv_cache_config.cache_levels`` and the level method it was handed."""

    first_n: int  # tokens at the start of a request that stay in level 0 (first_last_n)
    last_n: int  # newest committed tokens of a request that stay in level 0 (first_last_n)
    low_fraction: float  # share of the GPU KV budget given to GPU level 1
    mode: str = MODE_FIRST_LAST_N  # first_last_n, policy, cold_page or cold_page_host
    # What the level plan is built from (None, for a switch built by hand: derived from the fields above, see
    # plan_settings).
    settings: Optional[CacheLevelsSettings] = field(default=None, compare=False)
    # The configuration of the policy object (llm_args.LevelPolicyConfig); None: derived from first_n / last_n.
    policy: Optional[object] = field(default=None, compare=False)
    # How the user asked for it, when the model family runs a narrower mode than that (effective_switch);
    # empty when the mode runs as asked.
    asked: str = field(default="", compare=False)
    # The level method the manager was handed, when that is what asks for the levels (the layout was derived
    # from it, levels.methods.declared.requested_cache_levels); empty otherwise.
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
    def label(self) -> str:
        """How the levels were asked for, for messages: the level method, or the layout's mode."""
        if self.asked:
            return self.asked
        if self.method.startswith("kv_cache_"):
            # An old configuration of main that runs as a level method (levels/methods/entries.py), in the
            # user's own words.
            return self.method
        if self.method:
            return f"kv_cache_compression_config.algorithm={self.method!r}"
        return f"kv_cache_config.cache_levels.mode={self.plan_settings().mode!r}"

    @property
    def how_to_turn_off(self) -> str:
        if self.method.startswith("kv_cache_"):
            return f"This old configuration runs as a level method; remove {self.method} to run without it."
        if self.method:
            return "Remove kv_cache_compression_config to run without it."
        return "Remove kv_cache_config.cache_levels to run without it."

    def plan_settings(self) -> CacheLevelsSettings:
        """The settings of the level plan: the layout's, or (a switch built by hand) the ones its fields give."""
        if self.settings is not None:
            return self.settings
        if self.mode == MODE_COLD_PAGE_HOST:
            return CacheLevelsSettings(mode="cold_page")
        if self.mode == MODE_COLD_PAGE:
            return CacheLevelsSettings(
                mode="no_requant_cold_page", lo_fraction={"gpu": self.low_fraction}
            )
        # A policy mode: every page below the GPU is a record page.
        return CacheLevelsSettings(
            mode="first_last_n", lo_fraction={"gpu": self.low_fraction, "host": 1.0, "disk": 1.0}
        )

    def policy_config(self) -> Optional[object]:
        """The configuration the policy object is created from; None when no policy moves blocks."""
        if not self.moves_by_policy:
            return None
        if self.policy is not None:
            return self.policy
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import (
            FirstLastNLevelPolicyConfig,
        )

        return FirstLastNLevelPolicyConfig(first_n=self.first_n, last_n=self.last_n)


def _switch_from_config(
    cache_levels_config: object, method: str = ""
) -> Optional[CacheLevelsSwitch]:
    """The switch of a ``kv_cache_config.cache_levels``; None for a mode that builds no low-precision level.
    ``method``: the level method the layout was derived from (``kv_cache_compression_config``), if any."""
    settings = settings_from_config(cache_levels_config)
    resolved = resolve_settings(settings)
    mode = {
        "offload": None,
        "cold_page": MODE_COLD_PAGE_HOST,
        "no_requant_cold_page": MODE_COLD_PAGE,
        "first_last_n": MODE_FIRST_LAST_N,
        "policy": MODE_POLICY,
    }[cache_levels_config.mode]
    if mode is None:
        return None
    policy = cache_levels_config.policy
    first_n = last_n = 0
    if mode == MODE_FIRST_LAST_N:
        if policy is None:
            from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import (
                FirstLastNLevelPolicyConfig,
            )

            policy = FirstLastNLevelPolicyConfig()
        first_n, last_n = int(policy.first_n), int(policy.last_n)
    elif mode == MODE_POLICY and policy.name == "first_last_n":
        mode, first_n, last_n = MODE_FIRST_LAST_N, int(policy.first_n), int(policy.last_n)
    return CacheLevelsSwitch(
        first_n=first_n,
        last_n=last_n,
        low_fraction=float(resolved.lo_fraction[Hardware.GPU]),
        mode=mode,
        settings=settings,
        policy=policy if mode in (MODE_FIRST_LAST_N, MODE_POLICY) else None,
        method=method,
    )


def read_cache_levels_switch(
    kv_cache_config: Optional[object] = None, method: Optional[object] = None
) -> Optional[CacheLevelsSwitch]:
    """What a manager's own arguments ask for; None when they ask for no cache levels (main's tiers).

    Nothing of the process is read: managers built with other arguments get their own answers.

    Args:
        kv_cache_config: The KV cache configuration. Its ``cache_levels`` holds the user's shares (for a level
            method), or an internal layout with a mode (``levels.methods.layout.LevelLayout``, which tests and
            main's entries build).
        method: The level method the manager is handed (the object main's factory built for
            ``kv_cache_compression_config``, or the method an old configuration of main runs as), when there is
            one: the levels are then the method's own layout with the shares ``cache_levels`` gives
            (``levels.methods.declared.requested_cache_levels``). The configuration is only read.

    Raises:
        ValueError: ``cache_levels`` gives shares and no level method is named, or the configuration's fields do
            not agree with its mode or with the method.
    """
    if getattr(kv_cache_config, "cache_levels", None) is None and not getattr(
        type(method), "is_level_method", False
    ):
        # Nothing asked: nothing of the level methods is imported.
        return None
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.declared import (
        method_label,
        requested_cache_levels,
    )

    cache_levels_config = requested_cache_levels(kv_cache_config, method)
    if getattr(cache_levels_config, "mode", None) is None:
        # No layout: a method that builds no low-precision level, or shares no method of this manager takes.
        return None
    return _switch_from_config(cache_levels_config, method_label(method))


# ---- the level plan and what the native manager gets of it ---------------------------------------------------------

#: How attention reads the records of the cache-levels record codec on the GPU: after a conversion into a scratch
#: (``convert``). The readers of the two record formats (``fp8rope``, ``dsv4_records``).
RECORD_READERS = frozenset({"convert"})
#: Class names of the codec providers of the formats this module knows (``LowFormat.provider``).
RECORD_PROVIDER = "CacheLevelsRecordCodecProvider"
COLD_PAGE_BLOB_PROVIDER = "ColdPageQuantizationCompression"
RAW_PROVIDER = "CacheLevelsRawCodecProvider"
#: Main's NVFP4 row record (per token and head: E2M1 data, one E4M3 scale per 16 values), each layer's rows
#: contiguous in the page: the page format of the dense staging reader (``levels/read/rows.py``), read at gpu.lo
#: for a class whose attention enters main's staging context; for any other class host and disk levels, by name.
NVFP4_ROWS = "nvfp4_rows"
NVFP4_ROWS_PROVIDER = "CacheLevelsRowCodecProvider"


def cold_page_blob_problem(facts: CacheLevelsFacts) -> Optional[str]:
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
    odd = sorted(
        {int(head_dim) for head_dim in facts.head_dims if int(head_dim) <= 0 or int(head_dim) % 16}
    )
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
        compression = (
            None  # a level method is not a codec configuration: main's codec runs with its defaults
        )
    if (
        compression is not None
        and getattr(compression, "algorithm", None) != "quantization_for_cold_page"
    ):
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


def nvfp4_rows_problem(facts: CacheLevelsFacts) -> Optional[str]:
    """Why the row codec (``levels.read.rows.CacheLevelsRowCodecProvider``) cannot write the low-precision
    levels of this deployment; None when it can. It converts full ``key`` (and ``value``) buffers of
    window-less attention layers of an FP16, BF16 or FP8 cache whose head dims are multiples of 16."""
    from tensorrt_llm.bindings import DataType

    if facts.kv_dtype not in (DataType.HALF, DataType.BF16, DataType.FP8):
        return f"the row codec converts FP16, BF16 or FP8 KV, not {facts.kv_dtype}"
    if facts.mixed_layer_dtypes:
        return "the row codec does not support KV cache layer specs of several dtypes"
    odd = sorted(
        {int(head_dim) for head_dim in facts.head_dims if int(head_dim) <= 0 or int(head_dim) % 16}
    )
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
    """The codec provider of the formats every manager class has (``create_cache_levels_codec_provider`` of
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
        # a run without cache-levels. For verification.
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.rows import (
            CacheLevelsRawCodecProvider,
        )

        return CacheLevelsRawCodecProvider()
    if low_format == NVFP4_ROWS:
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.rows import (
            CacheLevelsRowCodecProvider,
        )

        return CacheLevelsRowCodecProvider()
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
                f"Cache levels: main's cold-page codec declined {manager_cls.__name__}, although the format "
                f"{COLD_PAGE_BLOB!r} was declared for it"
            )
        return provider
    raise ValueError(
        f"{manager_cls.__name__} has no codec for the low-precision format {low_format!r}"
    )


def cache_levels_declaration(
    manager_cls: type, facts: CacheLevelsFacts, low_format: str = "auto"
) -> ModelDeclaration:
    """What a manager class declares about low precision for a deployment: its own formats, best first, and
    the lossless ``raw`` format when the user names it (``auto`` never picks it)."""
    formats = tuple(manager_cls.cache_levels_low_formats(facts))
    if low_format == RAW_FORMAT and all(candidate.name != RAW_FORMAT for candidate in formats):
        formats += (LowFormat(RAW_FORMAT, provider=RAW_PROVIDER, by_name=True),)
    return ModelDeclaration(manager_cls.__name__, formats)


def model_declaration(manager: "KVCacheManagerV2") -> ModelDeclaration:
    """What the manager's model declares about low precision (kept from ``resolve_cache_levels``)."""
    declared = getattr(manager, "_cache_levels_declaration", None)
    if declared is not None:
        return declared
    return cache_levels_declaration(type(manager), manager_facts(manager, None, None))


def manager_facts(
    manager: "KVCacheManagerV2", kv_cache_config: Optional[object], codec_provider: Optional[object]
) -> CacheLevelsFacts:
    """The deployment facts for a manager that is being built.

    What the executor knows (the attention backend, a separate draft manager, chunked prefill, the
    speculative and compression configurations, a Modeling V2 target) comes from the facts it left for its
    managers; a manager built without an executor takes the three attributes the executor used to leave on
    the codec provider. What the manager knows better is its own: the dtype of its level 0, its layer specs,
    its head dims and buffer count, its mapping. So the manager's decision can be narrower than the
    executor's (a head dim main's cold-page codec does not take): the manager's is the one that is built,
    and the codec provider the executor made is then not used.
    """
    from tensorrt_llm._utils import get_sm_version

    base = deployment_facts()
    if base is None:
        base = CacheLevelsFacts(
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
    what is built with nothing configured. A model class can name a subclass of it that carries the cache-levels
    declarations of its own attention code (``cache_levels_kv_cache_manager_cls`` on the model class: a Modeling
    V2 target, see ``effective_cache_levels``); the levels then run on that subclass. A model class that names
    none, or names a class the resolved one is not a superclass of, keeps the resolved class.

    The executor asks this in ONE place, where its level path is on
    (``KvCacheCreator._export_effective_cache_levels``); nothing else reads the attribute.
    """
    named = getattr(type(model), "cache_levels_kv_cache_manager_cls", None)
    if named is not None and issubclass(named, resolved_cls):
        return named
    return resolved_cls


def effective_cache_levels(
    settings: CacheLevelsSettings, manager_cls: type, facts: CacheLevelsFacts
) -> EffectiveCacheLevels:
    """The mode a manager class runs for these settings in this deployment (``table.effective_settings``
    with what the class declares): the requested mode, or the nearest one it supports, with the reasons.

    Reasons against a low-precision GPU level that hold for every family are added here: a Modeling V2
    target whose own KV cache manager class has not declared a reader, and a policy mode without block
    reuse. (A separate draft KV cache manager is not one: the draft forward reads one GPU level as on main,
    ``levels.read.sparse_dsa.cache_levels_of``; a family whose reader cannot do that says so itself.)
    """
    resolved_mode = settings.mode
    reasons = []
    if resolved_mode != "offload":
        reasons.extend(manager_cls.cache_levels_gpu_lo_unsupported_reasons(facts))
        if facts.modeling_v2_target and manager_cls.__dict__.get(
            "cache_levels_modeling_v2_reader"
        ) not in (
            "staging",
            "gather",
        ):
            # A Modeling V2 target brings attention code of its own. It reads a low-precision GPU level
            # only when the KV cache manager class the target declares says so in its OWN body (read from
            # the class's __dict__: not inherited): cache_levels_modeling_v2_reader = "staging" (its attention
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
    declaration = cache_levels_declaration(manager_cls, facts, settings.low_format)
    return effective_settings(settings, declaration, reasons)


def level_plan(
    manager: "KVCacheManagerV2", switch: CacheLevelsSwitch, cache_tiers: list
) -> LevelPlan:
    """The level plan of a manager whose tier list main's code has built (one tier per hardware).

    Raises:
        ValueError: The settings cannot be built with these tiers (a level of no bytes, a route that names no
            built level, no low-precision format for the model); the message says what to change.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    hardware_of = {
        CacheTier.GPU_MEM: Hardware.GPU,
        CacheTier.HOST_MEM: Hardware.HOST,
        CacheTier.DISK: Hardware.DISK,
    }
    group_quota: dict = {}
    for tier in cache_tiers:
        hardware = hardware_of.get(tier.tier)
        if hardware is None:
            raise ValueError(
                f"kv_cache_config.cache_levels cannot be combined with a {tier.tier.name} cache tier "
                "(remote_cache_config.level)."
            )
        group_quota[hardware] = group_quota.get(hardware, 0) + int(tier.quota)
    settings = switch.plan_settings()
    method = getattr(manager, "_level_method", None)
    if getattr(type(method), "is_level_method", False) or getattr(
        method, "level_transition_cells", None
    ):
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import (
            with_method_cells,
        )

        settings = with_method_cells(settings, method)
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
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.matrix import TransitionKind

    matrix = getattr(plan, "matrix", None)
    return matrix is not None and any(
        entry.kind is TransitionKind.PAGE_PRESSURE for row in matrix.entries for entry in row
    )


def check_cold_page_levels(plan: LevelPlan) -> None:
    """The cold-page methods store what leaves the GPU in low precision. A high-precision level below the GPU
    exists in their layouts only for the pages the method marks, the only ones that go there
    (``levels/methods/cold_page.py``): the blocks of the first N / last N window (``cold_page``), the blocks a
    request can still write, which never enter gpu.lo (``no_requant_cold_page``).

    Raises:
        ValueError: Mode ``cold_page`` or ``no_requant_cold_page`` was given a share that builds such a level,
            and the method marks no page for it.
    """
    high = [spec.name for spec in plan.levels[1:] if spec.precision is Precision.HI]
    if (
        plan.mode not in ("cold_page", "no_requant_cold_page")
        or not high
        or _has_page_pressure_cell(plan)
    ):
        return
    if plan.mode == "no_requant_cold_page":
        raise ValueError(
            f"kv_cache_config.cache_levels.mode='no_requant_cold_page' builds the high-precision level(s) {high} "
            "below the GPU (host_lo_fraction / disk_lo_fraction below 1), which only the blocks the cold page "
            "without re-quantization does not quantize go to. Set kv_cache_compression_config: {algorithm: "
            "quantization_for_cold_page, cold_page_v2: true}, or leave the two fractions unset."
        )
    raise ValueError(
        f"kv_cache_config.cache_levels.mode='cold_page' builds the high-precision level(s) {high} below the GPU "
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
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.matrix import TransitionKind
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    matrix = plan.matrix
    ordinary = set(matrix.pressure_chain(0))
    marked_only = set()
    for row in matrix.entries:
        for target, entry in enumerate(row):
            if entry.kind is TransitionKind.PAGE_PRESSURE:
                marked_only.update(
                    level
                    for level in (target, *matrix.pressure_chain(target))
                    if level not in ordinary
                )
    count = len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))

    def full_history(group: int) -> bool:
        life_cycle = native.get_life_cycle(group)
        return (
            hasattr(life_cycle, "num_sink_blocks") and getattr(life_cycle, "window_size", 0) is None
        )

    marked = [group for group in range(count) if full_history(group)]
    skipped: list = [[] for _ in plan.levels]
    for level in sorted(marked_only):
        pool_groups = [
            int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(level))
        ]
        kept_pool_groups = {pool_groups[group] for group in marked}
        skipped[level] = [
            group
            for group in range(count)
            if group not in marked and pool_groups[group] not in kept_pool_groups
        ]
    return skipped if any(skipped) else None


def level_plan_tiers(cache_tiers: list, plan: LevelPlan) -> tuple[list, list, list]:
    """Main's tier list split into the plan's levels, for the native manager's level table.

    Returns:
        ``(cache_tiers, cache_tier_precisions, transition_cells)`` of ``KVCacheManagerConfig``. The precision
        list and the cells are empty when the plan builds no low-precision level (main's tiers, feature off in
        the native manager). The low GPU level is read in place: it is the LOW level of the GPU group.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        CachePrecision,
        CacheTier,
        GpuCacheTierConfig,
    )

    if not plan.uses_level_table:
        return list(cache_tiers), [], []
    hardware_of = {
        CacheTier.GPU_MEM: Hardware.GPU,
        CacheTier.HOST_MEM: Hardware.HOST,
        CacheTier.DISK: Hardware.DISK,
    }
    base = {hardware_of[tier.tier]: tier for tier in cache_tiers}
    tiers, precisions = [], []
    for spec in plan.levels:
        if spec.hardware is Hardware.GPU and spec.precision is Precision.LO:
            # The low GPU level: its committed attention pages are read where they are.
            tiers.append(GpuCacheTierConfig(quota=int(spec.quota)))
        else:
            tiers.append(_tier_with_quota(base[spec.hardware], int(spec.quota)))
        precisions.append(
            CachePrecision.HIGH if spec.precision is Precision.HI else CachePrecision.LOW
        )
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import matrix_cells

    # The plan's transition matrix is what the native manager follows: only defined cells, nothing falls back;
    # the native manager is handed every cell that is not the base default's.
    return tiers, precisions, matrix_cells(plan)


def layer_groups_skipping_low_gpu_level(
    native: object, plan: LevelPlan, switch: CacheLevelsSwitch
) -> Optional[list]:
    """Per cache level, the layer groups that should hold no pages there (``cache_tier_skipped_layer_groups``).

    At the low GPU level: every layer group whose pages are never read in place (a sliding-window or state life
    cycle, such as DeepSeek-V4's sliding-window caches). The record codec leaves its bytes as they are, so a page
    of it in that level would only be a raw copy on its way to the host, and its pool group would take bytes the
    level has for the pages that are read there. With the list, its pages fall from level 0 straight to the next
    level of the chain.

    Asked of a built native manager, which is then built again with the list: the ids of the layer groups
    (``LifeCycleRegistry``) and their pool groups and page bytes at the low GPU level (the codecs answer after
    ``StorageManager`` has configured them with its level-0 pool groups) exist only there. None when there is
    nothing to skip: no cache levels, no low GPU level, every layer group is read in place (GLM-5.2), or none is.

    A layer group that is never read there but shares its pool group AT THAT LEVEL with one that is (its page
    bytes there equal the record page bytes, same reuse policy) is not listed: the native manager skips a pool
    group whole or not at all and refuses a list that splits one. That pool group keeps every layer group it
    has, and one warning names them; the other unread layer groups are still listed.

    Where a page of level 0 lands under memory pressure is the pressure chain of level 0 in the plan's
    transition matrix. When that chain does not enter the low GPU level (a method that moves blocks by
    transfer: level 0 sends its pages to a high-precision level below the GPU, or ends its chain), no page of
    an unread layer group can ever get there, and the list is returned: with nothing below, such a page simply
    stays in level 0. Nothing is skipped when the chain does enter the low GPU level and ends there (pressure
    into the low GPU level with nothing below it): a page that passed it by would be dropped as
    soon as pressure pushes it out of level 0, and a prompt that lost such a page cannot be reused although
    its history is still in the low GPU level. The layer groups then keep their slots there; one warning says so.

    A listed layer group also holds no slots in a level below the GPU that its pages never reach. Its pages leave
    level 0 only along that chain (passing the low GPU level by), so a level off it (host.lo and disk.lo where
    level 0 keeps the precision of its pages, gpu.hi -> host.hi -> disk.hi; a high-precision level that only pages
    with their own pressure target reach) would hold slots of it that stay empty, sized by the typical request
    (a recurrent-state slot of Kimi K3 is 449 MB), while the history that falls into that level from the low GPU
    level is dropped for lack of room. Such a level holds the pages of the other layer groups only.
    """
    level = plan.index(GPU_LO)
    if level is None:
        # No low GPU level: a level that only pages with their own pressure target reach (the high-precision
        # host level of the cold-page window) holds only the layer groups whose pages a method marks.
        return layer_groups_skipping_page_pressure_levels(native, plan)
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    # The pool group of every layer group AT THE LOW GPU LEVEL (layer groups with the same page bytes there and
    # the same reuse policy share one), and whether its committed full pages are read there.
    pool_groups = [
        int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(level))
    ]
    read = [bool(native.is_read_in_place_layer_group(group)) for group in range(len(pool_groups))]
    read_pool_groups = {pool_group for pool_group, is_read in zip(pool_groups, read) if is_read}
    unread = [group for group, is_read in enumerate(read) if not is_read]
    # A pool group is skipped whole or not at all: its slots are shared by its layer groups.
    stay = [group for group in unread if pool_groups[group] in read_pool_groups]
    skip = [group for group in unread if pool_groups[group] not in read_pool_groups]
    if stay:
        shared = {pool_groups[group] for group in stay}
        partners = [
            group for group, is_read in enumerate(read) if is_read and pool_groups[group] in shared
        ]
        logger.warning(
            f"Cache levels: layer group(s) {stay} are never read in the low GPU level (cache level {level}) but "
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
            f"Cache levels: layer group(s) {skip} are never read in the low GPU level (cache level {level}) but "
            "keep their slots there: no cache level is built below it for their pages (no host or disk "
            "level on their route), so a page that passed it by would be dropped as soon as it leaves "
            "level 0, and the prompt it belongs to could not be reused."
        )
        return None
    skipped: list = [[] for _ in plan.levels]
    skipped[level] = skip
    # The levels below the GPU that the chain of level 0 never reaches hold no slots of the listed layer groups
    # either (a pool group is skipped whole or not at all: one shared with a layer group that holds slots there
    # stays).
    reached = set(chain)
    for below, spec in enumerate(plan.levels):
        if below == 0 or spec.hardware is Hardware.GPU or below in reached:
            continue
        below_pool_groups = [
            int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(below))
        ]
        held = {
            below_pool_groups[group] for group in range(len(below_pool_groups)) if group not in skip
        }
        skipped[below] = [group for group in skip if below_pool_groups[group] not in held]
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
    switch: CacheLevelsSwitch, manager_cls: type, facts: CacheLevelsFacts
) -> tuple[Optional[CacheLevelsSwitch], EffectiveCacheLevels]:
    """The switch of the mode that runs for a manager class: the given one, the ``cold_page`` layout when a
    low GPU level cannot be read (``no_requant_cold_page``), or None when every level below the GPU stays in
    high precision (main's tiers). The second value says what was asked, what runs and why."""
    effective = effective_cache_levels(switch.plan_settings(), manager_cls, facts)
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


def _warn_narrowed(effective: EffectiveCacheLevels, label: str, manager_cls: type) -> None:
    """Log the one warning of a mode the model family runs narrower than it was asked."""
    if not effective.changed:
        return
    message = f"Cache levels: {label}: on {manager_cls.__name__}, {effective.describe()}"
    if first_time(message):
        logger.warning(message)


def executor_read_connection(
    effective: Optional[EffectiveCacheLevels], manager_cls: type, facts: CacheLevelsFacts
) -> Optional[str]:
    """The connection through which the KV cache manager with a low GPU level that an executor is about to
    build will be read (as ``CacheLevelsReader.read_mode``: ``convert``); None when the mode that runs builds no
    low GPU level."""
    if effective is None or not effective.has_gpu_lo:
        return None
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import READ_CONVERT

    return READ_CONVERT


def _announce_read(model: Optional[object], connection: Optional[str]) -> None:
    """Leave the executor's read connection on the attention layers of its model (None: no model given)."""
    if model is not None:
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import (
            announce_cache_levels_read,
        )

        announce_cache_levels_read(model, connection)


def export_effective_cache_levels(
    kv_cache_config: object,
    manager_cls: type,
    facts: CacheLevelsFacts,
    method: Optional[object] = None,
    model: Optional[object] = None,
) -> Optional[EffectiveCacheLevels]:
    """The executor's call, once the manager class of its model is known and before any manager is built:
    decide the mode this model family and deployment run (``KvCacheCreator._cache_levels_effective``) and leave
    the deployment facts for the managers it builds. None when the configuration asks for no cache levels.

    Every manager decides again from its own arguments (``resolve_cache_levels``) with these facts, so it runs
    the mode decided here; nothing is put into the process environment.

    ``method``: the level method ``kv_cache_compression_config`` names, built by main's factory, when there is
    one (its class declares the levels its layout has).

    ``model``: the model of the executor's engine. The connection through which its manager with a low GPU
    level will be read (``executor_read_connection``) is left on the model's own attention layers
    (``levels/read/base.py``, ``announce_cache_levels_read``), not in the process: an attention library that chooses a
    kernel per layer before that manager exists asks the layer. Without a low GPU level nothing is left there.

    Raises:
        ValueError: ``kv_cache_compression_config`` is set but no low-precision level of this family takes
            main's cold-page codec; or the settings do not agree with their mode.
    """
    set_deployment_facts(facts)
    switch = read_cache_levels_switch(kv_cache_config, method)
    if switch is None:
        _announce_read(model, None)
        return None
    _, effective = effective_switch(switch, manager_cls, facts)
    _announce_read(model, executor_read_connection(effective, manager_cls, facts))
    # A level method (kv_cache_compression_config names it) runs on these levels; it is not a codec.
    is_level_method = getattr(type(facts.compression_config), "is_level_method", False)
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.cold_page import (
        names_the_plain_cold_page,
        takes_window,
        window_only,
    )

    # Main's cold-page configuration that sets nothing but the first N / last N window gives the cold-page
    # method of the levels its option; the pages are written by the model family's own codec. With both
    # window fields 0 (and no option of main's codec) it asks for the plain cold page, which is what the
    # cold-page layout of the levels is: the family's codec, no method object.
    is_window = takes_window(facts.compression_config, effective) and window_only(
        facts.compression_config
    )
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
    _warn_narrowed(effective, switch.label, manager_cls)
    return effective


def method_default_shares(
    manager: "KVCacheManagerV2", switch: CacheLevelsSwitch
) -> tuple[dict, str]:
    """The default level shares of the configured method, and its name: ``(default_lo_fraction, name)``.

    A method states its shares in ONE place, main's ``KVCacheCompressionManager.level_shares(manager)`` hook: a
    mapping hardware name ("gpu", "host", "disk") -> the low-precision share of that hardware's KV budget,
    checked like ``kv_cache_config.cache_levels`` (``level_method.method_level_shares``). The built-in methods
    answer it with ``default_shares(manager)``: their ``default_lo_fraction``, or a rule of their parameters
    and of what the manager knows. A hardware that is missing is not decided by the method (the mode's preset
    applies). Asked of the level method the executor handed over (``kv_cache_compression_config``), else the
    ``default_lo_fraction`` of the class the cache-levels runtime creates for today's spelling (``cache_levels.mode``
    / ``policy``); a mode without a class (the cold-page modes) declares nothing.
    """
    method = getattr(manager, "_level_method", None)
    if getattr(type(method), "is_level_method", False):
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import (
            method_level_shares,
        )

        name = getattr(getattr(method, "config", None), "algorithm", None) or type(method).__name__
        return method_level_shares(method, manager), str(name)
    policy_config = switch.policy_config()
    if policy_config is not None:
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import (
            level_policy_class,
            level_policy_name,
        )

        name = level_policy_name(policy_config)
        return dict(getattr(level_policy_class(name), "default_lo_fraction", None) or {}), str(name)
    return {}, str(switch.plan_settings().mode)


def with_method_shares(switch: CacheLevelsSwitch, manager: "KVCacheManagerV2") -> CacheLevelsSwitch:
    """The switch with the default shares of the configured method: what the user wrote in
    ``kv_cache_config.cache_levels`` stays pinned, what was left out becomes the method's own default
    (``table.resolve_settings``), and the switch's GPU share is the resolved one.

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


def gpu_hi_request_tokens(
    manager: "KVCacheManagerV2", switch: CacheLevelsSwitch, native: object, longest: int
) -> int:
    """How many tokens of ONE request of up to ``longest`` tokens (prompt and generated tokens) the built
    gpu.hi holds by itself.

    The native clamp on level 0 for the request with the tokens every allocation adds (what
    ``KVCacheManagerV2.get_num_available_tokens`` asks when it clamps ``max_seq_len``: every pool group, whole
    pages).
    """
    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
    held = int(native.clamp_max_seq_len_for_mem(1, int(longest) + extra)) - extra
    return max(0, min(int(longest), held))


def fit_default_shares(
    manager: "KVCacheManagerV2",
    config: object,
    max_seq_len: int,
    native: object,
    rebuild: Callable[[], object],
) -> object:
    """Make the DEFAULT share of gpu.lo of a level method true to its rule on the pools that were built:
    first the longest request the configuration allows must fit gpu.hi by itself.

    Called by ``KVCacheManagerV2.__init__`` with the native manager it just built from the level plan. The
    method planned its share from the manager's own "quota that holds this many tokens"
    (``level_method.share_left_by_the_longest_request``); what the pools lose when the bytes of a level are
    turned into slots (every pool is a whole number of allocation units) is known only now. While the built
    gpu.hi holds less than the longest request (``gpu_hi_request_tokens``: pages rounded up, the tokens every
    allocation adds), gpu.hi gets the bytes of the pages it is short of, gpu.lo
    the rest, and the native manager is built again (``rebuild``); the levels below the GPU follow as the plan
    says (``level_plan`` is asked again).

    When that leaves gpu.lo less than the least default share (``level_method.MIN_DEFAULT_GPU_LO_SHARE``), the
    GPU KV budget cannot give that request and a gpu.lo: gpu.lo takes the least share, the longest request is
    what gpu.hi then holds, and ONE warning says so.

    Nothing is done, and ``native`` is returned as it is, for a share the user wrote
    (``kv_cache_config.cache_levels.gpu_lo_fraction``: pinned; the longest request is what that share leaves), for
    a layout without gpu.lo, and for a layout without a method object (an internal ``LevelLayout`` with a mode
    keeps its fixed share). One log line states what was built; the same numbers are
    kept on the manager (``_cache_levels_default_fit``).

    Returns:
        The native manager to use: ``native``, or the one the last ``rebuild()`` returned.
    """
    switch, plan = manager._cache_levels, manager._level_plan
    method = getattr(manager, "_level_method", None)
    if switch is None or plan is None or not switch.has_low_gpu_level or plan.index(GPU_LO) is None:
        return native
    if not getattr(type(method), "is_level_method", False):
        return native
    planned = next(
        ((float(share), source) for hardware, share, source in plan.shares if hardware == "gpu"),
        None,
    )
    if planned is None or planned[1] == "given":
        return native
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.level_method import (
        MIN_DEFAULT_GPU_LO_SHARE as least,
    )

    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
    per_block = max(1, int(manager.tokens_per_block))
    longest = int(max_seq_len)
    budget_tokens = getattr(
        getattr(manager, "_cache_levels_kv_cache_config", None), "max_tokens", None
    )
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
            switch,
            settings=settings,
            low_fraction=float(resolve_settings(settings).lo_fraction[Hardware.GPU]),
        )
        native.shutdown()
        manager._cache_levels = switch
        manager._level_plan = plan = level_plan(manager, switch, list(config.cache_tiers))
        if plan.matrix is not None and any(config.cache_tier_skipped_layer_groups or ()):
            # The native routes keep the return cells of the layer groups that pass the low GPU level by (the
            # first build's skip list, KVCacheManagerV2 allocate_planned_pools); the plan built again has them too.
            from tensorrt_llm._torch.pyexecutor.kv_cache.levels.matrix import with_unread_returns

            manager._level_plan = plan = replace(plan, matrix=with_unread_returns(plan.matrix))
        config.cache_tiers = level_plan_tiers(list(config.cache_tiers), plan)[0]
        refit = getattr(manager, "_cache_levels_refit_gpu_levels", None)
        if refit is not None:
            # A manager that divides its GPU levels itself (a hybrid manager keeps its recurrent states in
            # level 0) divides them again as at its first build; the plan gets the quotas it built.
            refit(config)
            plan = manager._level_plan
        native = rebuild()
        held = gpu_hi_request_tokens(manager, switch, native, longest)
    name = switch.plan_settings().method or type(method).__name__
    said = f"Cache levels default shares: {name} on {type(manager).__name__}: "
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
            "kv_cache_config.cache_levels.gpu_lo_fraction."
        )
    manager._cache_levels_default_fit = {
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
    switch: CacheLevelsSwitch,
    kv_cache_config: object,
    cold_page_codec_provider: Optional[object],
    *,
    enable_locality_domains: bool,
    has_kv_connector: bool,
) -> Deployment:
    """What a manager that is being built is started with, for ``table.check_deployment``: the two
    conditions a refusal may depend on, and the facts of the deployment."""
    method = getattr(manager, "_level_method", None)
    cold_page_window = bool(getattr(method, "has_window", False))
    host_level = getattr(kv_cache_config, "host_cache_size", None) != 0
    disk_level = bool(getattr(kv_cache_config, "disk_cache_size", None))
    reuse_policy = getattr(manager, "block_reuse_policy", None)
    remote = getattr(kv_cache_config, "remote_cache_config", None)
    mapping = manager.mapping
    return Deployment(
        label=switch.label,
        builds_gpu_lo=switch.has_low_gpu_level,
        moves_pages=switch.moves_by_policy,
        beam_width=int(manager.max_beam_width),
        cold_page_window=cold_page_window,
        mains_window_layers=getattr(cold_page_codec_provider, "mixed_precision_high_window", None)
        is not None,
        locality_domains=bool(enable_locality_domains),
        kv_connector=bool(has_kv_connector),
        sparse_kv_offload=manager._sparse_kv_offload is not None,
        context_parallel_size=int(mapping.cp_size),
        helix=bool(mapping.has_cp_helix()),
        reuse_policy="all_reusable"
        if reuse_policy is None
        else str(getattr(reuse_policy, "value", reuse_policy)),
        # A hybrid (recurrent-state) manager commits the prompt at its snapshot points under per_request and
        # says so itself (cache_levels_policy_reuse_policies).
        committing_reuse_policies=tuple(
            getattr(manager, "cache_levels_policy_reuse_policies", ("all_reusable",))
        ),
        pool_rebalance=bool(getattr(kv_cache_config, "enable_kv_pool_rebalance", False)),
        remote_level=remote is not None and getattr(remote, "level", None) is not None,
        needs_level_below_gpu=switch.needs_level_below_gpu,
        host_level=host_level,
        disk_level=disk_level,
    )


def resolve_cache_levels(
    manager: "KVCacheManagerV2",
    kv_cache_config: object,
    cold_page_codec_provider: Optional[object],
    *,
    enable_locality_domains: bool,
    has_kv_connector: bool,
) -> Optional[CacheLevelsSwitch]:
    """Decide, while a manager is being built, whether it gets the cache-levels tiers.

    Returns None when the manager's arguments ask for no cache levels (no ``kv_cache_config.cache_levels`` and no
    level method, or mode ``offload``), for a separate draft manager and for the estimation build (those keep
    one GPU level), for the manager of
    a cross-attention KV cache (a level method is for the self-attention history; main's tiers), and when the
    model family runs the requested mode with high-precision levels only (``effective_cache_levels``; main's
    tiers).
    A mode the family cannot run as asked is narrowed, with one warning; a deployment that is not supported
    is refused.

    Raises:
        NotImplementedError: Cache levels are asked for a deployment that is not supported (one message listing
            every reason).
        ValueError: The settings do not agree with their mode or with the level method.
    """
    requested = read_cache_levels_switch(kv_cache_config, getattr(manager, "_level_method", None))
    if requested is None:
        return None
    # The configuration as the user wrote it (only read): a method's rule for its default shares reads the
    # typical request off it, and the start-up record shows its cache_levels (the layout above is derived from
    # it and never stored).
    manager._cache_levels_kv_cache_config = kv_cache_config
    # A share the user left out of kv_cache_config.cache_levels is the configured method's own default.
    requested = with_method_shares(requested, manager)
    if manager.is_draft:
        logger.info("Cache levels: a separate draft KV cache manager keeps one GPU cache level")
        return None
    if getattr(getattr(manager, "kv_cache_type", None), "name", None) == "CROSS":
        # The cross pool holds the encoder's K / V, written once by CrossAttention, which calls its backend
        # outside main's staging context: nothing could read a low GPU level there, and the executor passes
        # this manager no codec. A level method is for the self-attention history: main's tiers, not refused.
        logger.info(
            "Cache levels: the KV cache manager of a cross-attention cache keeps main's cache levels (a level "
            "method applies to the self-attention KV cache)"
        )
        return None
    manager_cls = type(manager)
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.entries import (
        mains_mixed_precision_kv,
    )

    if (
        mains_mixed_precision_kv(kv_cache_config, getattr(manager, "_level_method", None))
        is not None
    ):
        # Main's mixed precision builds its own high-precision layers before the levels are decided: one
        # mixed-precision mechanism at a time, whatever the model family. (Not when the old dtype runs as
        # the level method this manager was handed: nothing of main's machinery is built then.)
        raise NotImplementedError(
            f"{requested.label} is on, but kv_cache_config.dtype={getattr(kv_cache_config, 'dtype', None)!r} "
            f"is the old mixed-precision dtype; use dtype='fp8'. {requested.how_to_turn_off}"
        )
    facts = manager_facts(manager, kv_cache_config, cold_page_codec_provider)
    switch, effective = effective_switch(requested, manager_cls, facts)
    _warn_narrowed(effective, requested.label, manager_cls)
    has_window = getattr(cold_page_codec_provider, "mixed_precision_high_window", None) is not None
    if switch is None:
        # Every level below the GPU holds high precision: main's tiers, no codec. A codec handed to the
        # manager is not used (KVCacheManagerV2's codec hook asks _cache_levels_effective).
        if has_window:
            raise NotImplementedError(
                f"{requested.label} runs with high-precision levels only on {manager_cls.__name__}, but the "
                "cold-page codec provider that was passed keeps a first / last N window "
                "(kv_cache_compression_config.mixed_precision_first_n / last_n), which is built before the "
                f"levels are decided. {requested.how_to_turn_off}"
            )
        if not manager.is_estimating_kv_cache:
            manager._cache_levels_effective = effective
            manager._has_lossy_cold_page_codec = False
        return None
    declaration = cache_levels_declaration(manager_cls, facts, switch.plan_settings().low_format)
    problems = []
    # The codec of the low-precision levels: the one the model family names for its format.
    wanted = {candidate.name: candidate.provider for candidate in declaration.low_formats}.get(
        effective.low_format, ""
    )
    if cold_page_codec_provider is None:
        problems.append(
            "no cold-page codec provider was passed; the executor passes the one of the model family "
            f"({manager_cls.__name__}.create_cache_levels_codec_provider)"
        )
    elif wanted and wanted not in {
        base.__name__ for base in type(cold_page_codec_provider).__mro__
    }:
        problems.append(
            f"the cold-page codec provider is {type(cold_page_codec_provider).__name__}, but the "
            f"low-precision format {effective.low_format!r} of {manager_cls.__name__} is written by {wanted}"
        )
    # The other mechanisms of the KV cache manager: ONE place decides which of them conflict with these
    # levels (table.check_deployment), by two conditions: a low GPU level is built, a method moves pages.
    answer = check_deployment(
        deployment_of(
            manager,
            switch,
            kv_cache_config,
            cold_page_codec_provider,
            enable_locality_domains=enable_locality_domains,
            has_kv_connector=has_kv_connector,
        )
    )
    problems.extend(answer.refusals)
    if problems:
        raise NotImplementedError(
            f"{switch.label} is set, but this deployment conflicts with its levels ({manager_cls.__name__}: "
            f"low-precision format {effective.low_format!r}): "
            + "; ".join(problems)
            + f". {switch.how_to_turn_off}"
        )
    for warning in answer.warnings:
        message = f"Cache levels: {switch.label}: on {manager_cls.__name__}, {warning}"
        if first_time(message):
            logger.warning(message)
    if manager.is_estimating_kv_cache:
        # The estimation build holds dummy requests only and builds no cold-page codec.
        logger.info("Cache levels: the KV cache estimation build keeps one GPU cache level")
        return None
    manager._cache_levels_effective = effective
    manager._cache_levels_declaration = declaration
    return switch


@dataclass(frozen=True)
class CacheLevelsCapacity:
    """What the GPU cache levels of a cache-levels manager hold, in blocks (one page per block and level). For
    reports only: admission never reads it (a request must fit GPU level 0 by itself, as without cache-levels).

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


def cache_levels_capacity(
    manager: "KVCacheManagerV2", switch: CacheLevelsSwitch
) -> Optional[CacheLevelsCapacity]:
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
    groups1 = [
        int(group) for group in native.get_life_cycle_pool_group_indices(CacheLevel(int(level1)))
    ]
    converted0, converted1 = set(), set()
    for layer_group, (group0, group1) in enumerate(zip(groups0, groups1)):
        if native.is_read_in_place_layer_group(layer_group):
            converted0.add(group0)
            converted1.add(group1)
    return CacheLevelsCapacity(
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


def keep_last_tokens(manager: "KVCacheManagerV2", switch: CacheLevelsSwitch) -> int:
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
        f"Cache levels read: on {type(manager).__name__} the {getattr(reader, 'kind', '?')!r} reader "
        f"({type(reader).__name__}) reads the layer groups {sorted(reads)} in the low GPU level (cache level "
        f"{native.read_in_place_level}), and the native manager reads the layer groups {sorted(in_place)} in "
        f"place there: {'; '.join(problems)}. Give the reader the same layer groups, or give the layer groups "
        "it does not read no slots in the low GPU level (KVCacheManagerConfig.cache_tier_skipped_layer_groups)."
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
    return sum(
        int(size)
        for size in native.get_storage_statistics(CacheLevel(level))[pool_group].slot_sizes
    )


def layer_group_kinds(manager: "KVCacheManagerV2") -> list[dict]:
    """What every layer group (life cycle) of a built manager is: ``kind`` is ``full history`` (attention
    without a window), ``sliding window`` (with ``window_tokens`` and ``sink_tokens``), ``sparse`` (attention
    whose history sits in a host-backed sparse pool) or ``state`` (recurrent state, a request region)."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, CacheLevel

    native = manager.impl
    layers = manager.kv_cache_manager_py_config.layers
    # The member order of a group is not specified by the native manager: sorted here.
    members = [
        (
            sorted({int(buffer.layer_id) for buffer in buffers}),
            sorted({str(buffer.role) for buffer in buffers}),
        )
        for buffers in native.buffer_grouping
    ]
    kinds = []
    for group in range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))):
        layer_ids, roles = members[group] if group < len(members) else ([], [])
        config = layers[layer_ids[0]] if layer_ids and layer_ids[0] < len(layers) else None
        row = {
            "layer_group": group,
            "layers": layer_ids,
            "roles": roles,
            "window_tokens": None,
            "sink_tokens": None,
        }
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
            if _page_bytes(native, low, row["layer_group"])
            not in (0, _page_bytes(native, 0, row["layer_group"]))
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
    manager: "KVCacheManagerV2",
    level_names: Optional[tuple] = None,
    reader_groups: Iterable[int] = (),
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
        while following is not None and not native.holds_layer_group(
            CacheLevel(int(following)), group
        ):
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
        held = [
            level for level in range(count) if native.holds_layer_group(CacheLevel(level), group)
        ]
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
                route.append(
                    {
                        "from": level_names[level],
                        "to": "drop",
                        "conversion": "dropped",
                        "changes_size": False,
                    }
                )
            else:
                route.append(hop(level, following, group))
            if level == 0:
                continue
            # Where a page at this level is locked when a request resumes (the native lockLevel): the low GPU
            # level for a committed page of a layer group that is read there, when it is there already or a
            # plain copy brings it there; level 0 for every other page.
            if read_in_place and level == in_place:
                returns.append(
                    {
                        "from": level_names[level],
                        "to": level_names[level],
                        "conversion": "read where it is",
                        "changes_size": False,
                    }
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
            (
                f"layers {layers[0]}..{layers[-1]} ({len(layers)})"
                if len(layers) > 4
                else f"layers {layers}"
            )
            if layers
            else "no layer (a region)"
        )
        holds = ", ".join(
            f"{entry['level']} ({entry['slots']} pages of {entry['page_bytes']} bytes)"
            for entry in row["holds"]
        )

        def words(entry: dict) -> str:
            if entry["to"] == "drop":
                return f"{entry['from']} -> dropped"
            if entry["from"] == entry["to"]:
                return f"{entry['from']}: {entry['conversion']}"
            note = (
                ""
                if entry["changes_size"]
                or "copy" in entry["conversion"]
                or "lossless" in entry["conversion"]
                else ", same bytes: the low-precision format stores this layer group as it is"
            )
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


def check_life_cycle_rules(
    manager: "KVCacheManagerV2", rules: list[dict], level_names: tuple
) -> list[str]:
    """What the rules of the layer groups say that the user should know, as warnings (returned, not logged).

    Raises:
        RuntimeError: A layer group is read in the low GPU level, but the attached reader does not cover it:
            attention would take its pages there for level-0 pages. Refused, because it would read wrong data.
    """
    in_place = manager.impl.read_in_place_level
    warnings = []
    if in_place is not None:
        low_name = level_names[int(in_place)]
        uncovered = [
            row["layer_group"] for row in rules if low_name in row["read_at"] and not row["reader"]
        ]
        if uncovered:
            raise RuntimeError(
                f"Cache levels: layer group(s) {uncovered} of {type(manager).__name__} are read in the low GPU "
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
            if low_name not in row["read_at"]
            and any(entry["level"] == low_name for entry in row["holds"])
        ]
        if unread:
            warnings.append(
                f"layer group(s) {unread} are never read in the low GPU level ({low_name}) but hold slots "
                "there: their pages in it are plain copies on the way to the next level and take room from "
                "the pages that are read there (such layer groups are kept out of it unless they share a pool "
                "group of that level with a layer group that is read there, or no level is built below it for "
                "their pages)"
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
            "pages, give the host a high-precision share: kv_cache_config.cache_levels.host_lo_fraction below 1 "
            "(or leave it unset: a method that builds gpu.lo then gives the host the split of the GPU)"
        )
    # A block can be reused only while every layer group still has its page, and pages are dropped per pool
    # group when the last level of their route is full. Main sizes the pool groups of a level against each
    # other; what cache-levels changes is that a layer group may hold no pages in a level the others do (it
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
# memory pressure: admission is main's rule; a cache-levels policy never makes room for a request).
ADMISSION_RULE = "a request must fit {level0} by itself; the policy moves blocks when it can"


def configuration_record(manager: "KVCacheManagerV2") -> dict:
    """What the user wrote that decides the levels of ``manager``, as plain data for the start-up record:
    the level method of ``kv_cache_compression_config`` (its config as written and its class) and
    ``kv_cache_config.cache_levels`` as written (None when the user wrote none)."""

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
        "cache_levels": dump(
            getattr(getattr(manager, "_cache_levels_kv_cache_config", None), "cache_levels", None)
        ),
    }
    old_configuration = getattr(method, "old_configuration", None) if is_method else None
    if old_configuration:
        # The method object was built from an old configuration of main (levels/methods/entries.py): the
        # mixed-precision dtype ("mixed_dtype") or cold-page compression configured alone ("cold_page").
        record["old_configuration"] = str(old_configuration)
    return record


def start_cache_levels(
    manager: "KVCacheManagerV2", codec_provider: Optional[object]
) -> Optional["CacheLevelsMover"]:
    """Called once by a manager for which cache-levels was asked, after its native manager is built: build the
    runtime of the levels (``CacheLevelsMover``; none when the model family runs with high-precision levels
    only), read the level rules of every layer group off the native manager, log them once in plain words,
    check them, and keep them: ``manager._cache_levels_rules``, and with ``TRTLLM_KV_CACHE_LEVELS_TRACE`` the file
    ``<prefix>.rank<rank>.rules.json`` next to the trace.

    Raises:
        RuntimeError: A layer group is read in the low GPU level and no reader covers it.
    """
    switch = manager._cache_levels
    effective = manager._cache_levels_effective
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import (
        level_hooks,
        log_matrix,
        matrix_summary,
    )

    # The delivery of the decision points to the level policies exists on every manager that runs cache-levels:
    # with no policy configured it drives the base class, whose defaults are the engine's own behaviour.
    level_hooks(manager)
    mover = CacheLevelsMover(manager, switch, codec_provider) if switch is not None else None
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
        # kv_cache_config.cache_levels as written (None: the method's own default shares). Never a derived block.
        "configuration": configuration_record(manager),
        # Per level its share of its hardware's KV budget, and "given" (pinned by kv_cache_config.cache_levels) or
        # "default of <method>".
        "shares": plan.share_rows() if plan is not None else [],
        "admission": ADMISSION_RULE.format(level0=level_names[0]),
        "life_cycles": rules,
        "warnings": warnings,
        # For every ordered pair of levels: memory pressure, an algorithm, a request's return, or not allowed.
        "transition_matrix": matrix_summary(manager),
    }
    manager._cache_levels_rules = summary
    logger.info(
        f"Cache levels rules of {type(manager).__name__} (mode {summary['mode']!r}, asked "
        f"{summary['requested_mode']!r}, low-precision format {summary['low_format']!r}; levels "
        f"{', '.join(level_names)}; admission: {summary['admission']}), per layer group:"
    )
    for line in describe_life_cycle_rules(rules):
        logger.info(f"Cache levels rules: {line}")
    log_matrix(manager)
    for warning in warnings:
        logger.warning(f"Cache levels rules of {type(manager).__name__}: {warning}")
    trace_prefix = os.environ.get(TRACE_ENV, "").strip()
    if trace_prefix:
        with open(f"{trace_prefix}.rank{manager.mapping.rank}.rules.json", "w") as rules_file:
            json.dump({"time": round(time.time(), 3), **summary}, rules_file, indent=1)
    return mover


class CacheLevelsMover:
    """The cache-levels runtime of one manager.

    It attaches the read side of the low GPU level, creates the policy object the switch names and drives it
    after every step (``after_step``), gives the policy's level API its native calls (the moves, where a
    request's blocks are, how full the levels are), and records what the levels hold (every setting).

    It takes no part in admission or in memory pressure. A request is admitted when it fits GPU level 0 by
    itself, the policy moves blocks after a step when the low GPU level has room, and what cannot move stays in
    level 0.
    """

    def __init__(
        self, manager: "KVCacheManagerV2", switch: CacheLevelsSwitch, codec_provider: object
    ) -> None:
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
                f"{name}.{'hi' if level == 0 else 'lo'}"
                for level, name in enumerate(self._tier_names)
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
            # The reader of the low GPU level is the model family's (attach_cache_levels_reader of its manager).
            reader = manager.attach_cache_levels_reader(codec_provider)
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
            self.page_bytes = _page_bytes(
                native, 1 if low_level is None else low_level, self.layer_group_id
            )
        # The newest committed tokens stay in level 0; the tail that speculative decoding may rewind or relocate
        # (draft tokens, the extra KV tokens of one-model draft layers) is added to the user's last N.
        self.keep_last = keep_last_tokens(manager, switch)
        self.tokens_per_block = int(manager.tokens_per_block)
        # The native move calls made for the policy. `pages_moved` counts a block once per request that reads
        # it in level 1 after a call.
        self.pages_moved = 0
        self.pages_moved_shared = 0  # of them, by the calls for pages several running requests hold
        self.move_calls = 0
        self.shared_move_calls = 0
        self.move_seconds = 0.0
        self.steps = 0
        #: What the GPU levels hold, for reports (set by the manager right after it built the native manager).
        self.capacity: Optional[CacheLevelsCapacity] = getattr(
            manager, "_cache_levels_capacity", None
        )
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
            native.get_life_cycle_pool_group_indices(level)[self.layer_group_id]
            for level in self._levels
        )
        # Whether the native manager has a level table (a precision per level and its counters).
        self._has_level_table = bool(getattr(native, "has_level_table", False))
        self._last_signature: Optional[tuple] = None
        # The policy object: created from the switch's policy configuration, bound to this manager through
        # the level API, driven by after_step().
        self.policy = None
        policy_config = switch.policy_config()
        handed = getattr(manager, "_level_method", None)
        if (
            policy_config is not None
            and policy_config.name == "first_last_n"
            and not getattr(type(handed), "is_level_method", False)
        ):
            from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import (
                FirstLastNPolicy,
                ManagerLevelApi,
            )

            # A level method the executor handed over (manager._level_method) is the policy object: it is
            # bound by the executor (KvLevelPolicy.bind_kv_cache_managers) and driven by the executor's
            # resource cycle. The runtime creates none of its own then.
            policy = FirstLastNPolicy(policy_config)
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
            # The method object main's factory built: bound by the executor after this manager is built.
            what = (
                f"the level method {getattr(getattr(handed, 'config', None), 'algorithm', None)!r} "
                f"({type(handed).__name__}) moves blocks to level {self.reader.layout.level}; the "
                "executor's resource cycle drives it"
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
            f"Cache levels: on ({switch.label}; level layout {switch.mode}). Quotas: {quotas}; {in_place}; {what}"
        )
        longest = int(manager.max_seq_len)
        logger.info(
            "Cache levels admission: a request must fit GPU level 0 (gpu.hi) by itself, as without a low GPU "
            f"level; the longest request (prompt and generated tokens) is {longest} tokens"
            + (
                "; a longer request is refused directly"
                if manager.cache_levels_request_limit() is not None
                # Main's cold-page compression configured alone (levels/methods/entries.py).
                else "; this old configuration keeps main's admission (no request is refused because of the levels)"
            )
            + ". Memory pressure is the engine's own: no page moves, "
            "and no request waits, because of the precision of a level"
        )
        if plan is not None:
            for line in plan.describe().splitlines():
                logger.info(f"Cache levels plan: {line}")
            # The shares: what kv_cache_config.cache_levels gives is pinned, what it leaves out is the method's
            # own default; and the trade they make (more low-precision GPU memory = a shorter longest request).
            for line in plan.describe_shares():
                logger.info(f"Cache levels share: {line}")
            both = (
                f"; gpu.hi and gpu.lo together hold {self.capacity.gpu_tokens} tokens"
                if self.capacity
                else ""
            )
            logger.info(
                f"Cache levels shares: the longest request (prompt and generated tokens) is {longest} tokens: it "
                f"must fit gpu.hi by itself{both}"
            )

    # ---- after a step -------------------------------------------------------------------------------------------

    def after_step(
        self, requests: Iterable[object], attn_metadata: Optional[object] = None
    ) -> None:
        """Drive the policy for the step that just committed. Call after the step's commit, before the next
        ``prepare()``: the only moment at which the pages of a running request may move.

        Args:
            requests: The requests of the step whose KV caches this manager updated.
            attn_metadata: The attention metadata, when the caller has it (the generation update; for the read
                counters). The context update passes none.
        """
        manager = self.manager
        requests = list(requests)
        moved_before = self.pages_moved
        # The step end of the level policy this manager created itself (the layout's ``policy``); an
        # executor-driven method gets its own from the executor's cycle (levels/hooks.py, LevelHooks.drive_step).
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.hooks import level_hooks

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
            used = [
                int(stat.total) - int(stat.free)
                for stat in native.get_storage_statistics(cache_level)
            ]
            pool_groups = [
                int(index) for index in native.get_life_cycle_pool_group_indices(cache_level)
            ]
            entered, moved_on = [0] * len(used), 0
            counted = counters()
            for src, dst, group, _cause, pages in counted["moved"]:
                if int(dst) == int(level):
                    entered[pool_groups[int(group)]] += int(pages)
                if int(src) == int(level):
                    moved_on += int(pages)
            dropped = sum(
                int(pages) for at, _group, pages in counted["dropped"] if int(at) == int(level)
            )
            return used, entered, moved_on, dropped

        before = snapshot()

        def finish() -> None:
            after = snapshot()
            left_total = 0
            for pool_group, (used_before, used_after) in enumerate(zip(before[0], after[0])):
                left = (after[1][pool_group] - before[1][pool_group]) - (used_after - used_before)
                if left > 0:
                    key = (int(level), pool_group)
                    self.pages_displaced_by_transfers[key] = (
                        self.pages_displaced_by_transfers.get(key, 0) + left
                    )
                    left_total += left
            if left_total:
                name = self.level_names[int(level)]
                row = self.displaced_by_transfers.setdefault(
                    name, {"left": 0, "moved_on": 0, "dropped": 0}
                )
                row["left"] += left_total
                row["moved_on"] += after[2] - before[2]
                row["dropped"] += after[3] - before[3]

        return finish

    def set_level_policy(self, policy: object) -> None:
        """The policy the level state and the trace report from now on (``LevelHooks.add_policy``): the one this
        manager created, or the ``ManagerEvents`` of an executor-driven method."""
        self.policy = policy

    # ---- state --------------------------------------------------------------------------------------------------

    def _signature(self) -> tuple:
        """Pages in use and the movement counters of the converted life cycle in every level."""
        native = self.manager.impl
        signature = []
        for level, pool_group in zip(self._levels, self._pool_groups):
            stats = native.get_storage_statistics(level)[pool_group]
            signature.append(
                (
                    int(stats.total) - int(stats.free),
                    int(stats.evicted_blocks),
                    int(stats.restored_blocks),
                )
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
        state = {
            "step": self.steps,
            "mode": self.switch.mode,
            "tiers": self._tier_names,
            "levels": list(self.level_names),
            "layer_group": self.layer_group_id,
            "layer_groups": list(self.layer_group_ids),
            "pages_moved": self.pages_moved,
            "move_calls": self.move_calls,
            "move_ms": round(1000 * self.move_seconds, 2),
            # Calls that moved pages several running requests hold, and the blocks they moved (counted
            # once per request that holds them, as `pages_moved` does).
            "shared_move_calls": self.shared_move_calls,
            "pages_moved_shared": self.pages_moved_shared,
            # Pages that left a level because a method's transfer needed room in it, per level name:
            # "left" (measured around every transfer), and of them what the native counters saw move on
            # to the level's pressure successor ("moved_on") and saw dropped ("dropped").
            "displaced_by_transfers": {
                name: dict(row) for name, row in self.displaced_by_transfers.items()
            },
        }
        other_groups = []
        for level, own_group in zip(self._levels, self._pool_groups):
            name = f"level{int(level)}"
            for pool_group, stats in enumerate(native.get_storage_statistics(level)):
                in_use = int(stats.total) - int(stats.free)
                if pool_group != int(own_group):
                    other_groups.append(
                        [
                            int(level),
                            pool_group,
                            in_use,
                            int(stats.total),
                            int(stats.evicted_blocks),
                            int(stats.restored_blocks),
                        ]
                    )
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
            read_counts = getattr(getattr(attn_metadata, "cache_levels", None), "read_counts", None)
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
            f"level {index} {state[f'level{index}_evicted_pages']}"
            for index in range(len(self._tier_names) - 1)
        )
        came = ", ".join(
            f"level {index} {state[f'level{index}_restored_pages']}"
            for index in range(1, len(self._tier_names) - 1)
        )
        logger.info(
            f"Cache levels: step {state['step']}: moved {moved_now} pages to level 1 ({state['pages_moved']} so "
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
        if self.reader is not None:
            self.reader.release()
