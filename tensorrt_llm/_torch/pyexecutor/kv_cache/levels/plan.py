# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels of KV cache manager v2: the one start-up decision and the plan of the levels.

A cache level is one cache tier at one precision (``gpu.hi``, ``gpu.lo``, ``host.hi``, ``host.lo``, ``disk.hi``,
``disk.lo``); every block lives in exactly one of them. Two features of main run on them, with their own entry and
framework: the mixed-precision KV dtype (``kv_cache_config.dtype=mixed_nvfp4_<high>``; the manager moves the blocks
that leave its first N / last N window to ``gpu.lo``) and cold-page compression
(``kv_cache_compression_config.algorithm=quantization_for_cold_page``; ``levels.methods.cold_page.ColdPage``).

``choose_levels`` decides once per executor whether and how a configured feature runs on the levels, from the
configuration and what the family's KV cache manager class declares (``cache_levels_low_formats``). The result,
``LevelChoice``, is kept on ``ModelConfig.cache_levels`` and handed to the manager, which plans its levels from it
(``plan_levels``). This module imports nothing of the package at load time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger


class Hardware(str, Enum):
    GPU = "gpu"
    HOST = "host"
    DISK = "disk"


class Precision(str, Enum):
    HI = "hi"
    LO = "lo"


HARDWARE_ORDER = tuple(Hardware)


def level_name(hardware: Hardware, precision: Precision) -> str:
    return f"{hardware.value}.{precision.value}"


GPU_HI, GPU_LO = level_name(Hardware.GPU, Precision.HI), level_name(Hardware.GPU, Precision.LO)
HOST_HI, HOST_LO = level_name(Hardware.HOST, Precision.HI), level_name(Hardware.HOST, Precision.LO)
DISK_LO = level_name(Hardware.DISK, Precision.LO)

MIXED_DTYPE = "mixed_dtype"
COLD_PAGE = "cold_page"
COLD_PAGE_ALGORITHM = "quantization_for_cold_page"
#: Main's cold-page page (NVFP4 or TurboQuant, as ``kv_cache_compression_config.quant`` says), host and disk only.
COLD_PAGE_BLOB = "cold_page_blob"
#: Main's NVFP4 row record per token and head, read in gpu.lo through main's mixed-precision staging.
NVFP4_ROWS = "nvfp4_rows"
RECORD_PROVIDER = "CacheLevelsRecordCodecProvider"
NVFP4_ROWS_PROVIDER = "CacheLevelsRowCodecProvider"
COLD_PAGE_BLOB_PROVIDER = "ColdPageQuantizationCompression"
SPARSE_FAMILIES = ("dsa", "deepseek_v4")
TRACE_ENV = "TRTLLM_KV_CACHE_LEVELS_TRACE"
SHORT_SEQ_MHA_ENV = "TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD"
#: The model class attribute of a Modeling V2 target that names the KV cache manager class the levels run on, and what
#: that class says in its OWN body when the target's attention code reads gpu.lo (the reader kind).
MODELING_V2_MANAGER = "cache_levels_kv_cache_manager_cls"
MODELING_V2_READER = "cache_levels_modeling_v2_reader"
#: The least and the most of the GPU KV budget a default share gives gpu.lo.
MIN_GPU_LO_SHARE, MAX_GPU_LO_SHARE = 0.1, 0.9
#: Bytes of a low-precision page per byte of the high-precision page of the same block (for the default shares).
LOW_PAGE_PER_HIGH_PAGE = 0.5
#: The slack the default gpu.lo share leaves above the longest request (a share of its tokens).
_LONGEST_REQUEST_MARGIN = 0.02
#: The allocation granule of a native pool (bytes).
_POOL_GRANULE = 2 << 20


@dataclass(frozen=True)
class LowFormat:
    """A low-precision page format a KV cache manager class offers: ``readable_on_gpu`` when its attention reads it in
    gpu.lo; ``unsupported_reason`` when the format (or the gpu.lo read) cannot serve this deployment."""

    name: str
    readable_on_gpu: bool = False
    unsupported_reason: Optional[str] = None
    provider: str = ""


@dataclass(frozen=True)
class CacheLevelsFacts:
    """What is known of a deployment when the levels are decided (the families' declarations read it)."""

    kv_cache_config: Optional[object] = None
    kv_dtype: Optional[object] = None  # dtype of gpu.hi (``tensorrt_llm.bindings.DataType``)
    attn_backend: Optional[str] = None
    attn_backend_cls: Optional[str] = (
        None  # the backend class the built model resolved; None before load
    )
    sm_version: Optional[int] = None
    separate_draft_kv: bool = False
    chunked_prefill: bool = False
    cp_helix: bool = False
    modeling_v2_target: bool = False
    num_kv_shared_layers: int = 0
    # Class names of the model's attention modules that call their backend outside main's staging context; None when
    # nobody looked (before load).
    attention_outside_staging: Optional[Tuple[str, ...]] = None
    spec_config: Optional[object] = None
    sparse_attention_config: Optional[object] = None
    compression_config: Optional[object] = None
    max_beam_width: int = 1


@dataclass(frozen=True)
class LevelChoice:
    """The one start-up decision: which feature runs on the levels, with or without gpu.lo, in which page format."""

    feature: str  # MIXED_DTYPE or COLD_PAGE
    gpu_lo: bool
    low_format: Optional[str]
    configuration: str  # what the user wrote, for messages
    manager_cls: Optional[type] = (
        None  # the class a Modeling V2 target names for the levels; None: the resolved one
    )
    keeps_mains_code: bool = (
        False  # True: the levels cannot run it; main's own code runs (``reasons`` say why)
    )
    reasons: Tuple[str, ...] = ()
    window: Optional[Tuple[int, int]] = None  # (first_n, last_n) of the mixed dtype

    @property
    def runs(self) -> bool:
        return not self.keeps_mains_code

    @property
    def mode(self) -> str:
        """The layout's name in the start-up record (``rules.json``); nothing branches on it."""
        if self.feature == MIXED_DTYPE:
            return "first_last_n"
        if self.feature == COLD_PAGE:
            return "no_requant_cold_page" if self.gpu_lo else "cold_page"
        return "policy"  # a method of another algorithm, on the cells it defines

    def describe(self) -> str:
        if self.runs:
            return f"{self.configuration} runs on the cache levels ({self.mode}, low format {self.low_format})"
        return f"{self.configuration} keeps main's own code path: " + "; ".join(self.reasons)


# ---- the decision -----------------------------------------------------------------------------------------------


def _cold_page_config(llm_args: object) -> Optional[object]:
    config = getattr(llm_args, "kv_cache_compression_config", None)
    return config if getattr(config, "algorithm", None) == COLD_PAGE_ALGORITHM else None


def configured_feature(llm_args: object) -> Optional[str]:
    """MIXED_DTYPE, COLD_PAGE or None (main's validation refuses the two together)."""
    if getattr(getattr(llm_args, "kv_cache_config", None), "mixed_precision_kv", None) is not None:
        return MIXED_DTYPE
    return COLD_PAGE if _cold_page_config(llm_args) is not None else None


def _sparse_algorithm(llm_args: object, model_config: Optional[object]) -> Optional[str]:
    sparse = getattr(model_config, "sparse_attention_config", None) or getattr(
        llm_args, "sparse_attention_config", None
    )
    return getattr(sparse, "algorithm", None)


def decides_before_load(llm_args: object, model_config: Optional[object]) -> bool:
    """Whether the model loader needs the decision: the sparse families take the high type of the mixed dtype on the
    levels (main builds them with the low type)."""
    return configured_feature(llm_args) == MIXED_DTYPE and (
        _sparse_algorithm(llm_args, model_config) in SPARSE_FAMILIES
    )


def modeling_v2_manager_cls(target: Optional[object]) -> Optional[type]:
    """The manager class a Modeling V2 target's model class names for the levels, when that class says in its own body
    through which reader the target's attention code reads gpu.lo; None otherwise."""
    manager_cls = getattr(target, MODELING_V2_MANAGER, None)
    if isinstance(manager_cls, type) and vars(manager_cls).get(MODELING_V2_READER) in (
        "staging",
        "gather",
    ):
        return manager_cls
    return None


def _conflicts(
    llm_args: object, feature: str, builds_gpu_lo: bool, window: bool, manager_cls: type
) -> List[str]:
    """The mechanisms of the KV cache manager the levels of this deployment conflict with."""
    kv = llm_args.kv_cache_config
    reasons = []
    if getattr(kv, "use_kv_cache_manager_v2", True) is not True:
        reasons.append("the V1 KV cache manager has no cache levels")
    beam = int(getattr(llm_args, "max_beam_width", 1) or 1)
    if beam > 1 and (builds_gpu_lo or window):
        reasons.append(
            f"beam search (max_beam_width={beam}): the levels follow blocks per request, not per beam"
        )
    if builds_gpu_lo and getattr(llm_args, "enable_locality_domains", False):
        reasons.append("locality domains split only the hot GPU tier")
    policy = getattr(getattr(kv, "block_reuse_config", None), "policy", "all_reusable")
    policy = str(getattr(policy, "value", policy))
    committing = tuple(
        getattr(manager_cls, "cache_levels_policy_reuse_policies", ("all_reusable",))
    )
    if builds_gpu_lo and policy not in committing:
        reasons.append(
            f"block_reuse_config.policy={policy!r} commits the prompt only, and blocks move when committed"
        )
    if getattr(llm_args, "kv_connector_config", None) is not None:
        reasons.append(
            "a KV connector (how a low-precision page is exported to it is not designed)"
        )
    sparse = getattr(llm_args, "sparse_attention_config", None)
    if getattr(sparse, "enable_kv_cache_offload", False):
        reasons.append("sparse KV cache offload (its offloaded history is a sparse buffer)")
    if int(getattr(llm_args, "context_parallel_size", 1) or 1) > 1:
        reasons.append(
            "context parallelism (no codec of the levels is built for a context-parallel rank)"
        )
    if getattr(kv, "enable_kv_pool_rebalance", False):
        reasons.append(
            "kv_cache_config.enable_kv_pool_rebalance (the pool auto-tuner is off with levels)"
        )
    remote = getattr(kv, "remote_cache_config", None)
    if remote is not None and getattr(remote, "level", None) is not None:
        reasons.append("a remote cache level (remote_cache_config.level)")
    if feature == COLD_PAGE and getattr(kv, "host_cache_size", None) == 0:
        reasons.append(
            "kv_cache_config.host_cache_size is 0: the cold page stores what leaves the GPU in the host"
        )
    return reasons


def choose_levels(
    llm_args: object,
    model_config: Optional[object],
    manager_cls: type,
    facts: CacheLevelsFacts,
) -> Optional[LevelChoice]:
    """The one decision: None when no feature of the levels is configured, else the choice (``keeps_mains_code`` when
    the levels cannot run the feature as configured; then main's own code runs it, said once in the log)."""
    feature = configured_feature(llm_args)
    if feature is None:
        return None
    kv = llm_args.kv_cache_config
    target = getattr(model_config, "modeling_v2_target", None)
    named = modeling_v2_manager_cls(target)
    cls = named if named is not None else manager_cls
    reasons: List[str] = []
    if target is not None and named is None:
        reasons.append(
            f"a Modeling V2 target was selected ({getattr(target, '__name__', target)}): its attention code "
            f"reads no low-precision GPU level (its model class names no {MODELING_V2_MANAGER} that declares "
            f"{MODELING_V2_READER})"
        )
    formats = tuple(cls.cache_levels_low_formats(facts))
    readable = next(
        (f for f in formats if f.readable_on_gpu and f.unsupported_reason is None), None
    )
    gpu_lo_problems = [
        f"{f.name}: {f.unsupported_reason}"
        for f in formats
        if f.readable_on_gpu and f.unsupported_reason
    ]
    cold = _cold_page_config(llm_args)
    window = None
    if feature == MIXED_DTYPE:
        mixed = kv.mixed_precision_kv
        window = (int(mixed.first_n), int(mixed.last_n))
        configuration = f"kv_cache_config.dtype={getattr(kv, 'dtype', None)!r}"
        builds_gpu_lo, has_window = True, False
        if not getattr(kv, "enable_block_reuse", True):
            reasons.append(
                "kv_cache_config.enable_block_reuse=False: blocks are never committed, so none moves"
            )
        if getattr(kv, "pool_ratio", None) is not None:
            reasons.append("kv_cache_config.pool_ratio sizes main's two pools")
        if getattr(kv, "mixed_precision_reuse", "default") != "default":
            reasons.append(f"kv_cache_config.mixed_precision_reuse={kv.mixed_precision_reuse!r}")
        if _sparse_algorithm(llm_args, model_config) in SPARSE_FAMILIES and mixed.high != "fp8":
            reasons.append(
                f"the high dtype is {mixed.high}: the sparse families' records need an FP8 gpu.hi"
            )
        low_format = None if readable is None else readable.name
    else:
        configuration = f"kv_cache_compression_config.algorithm={COLD_PAGE_ALGORITHM!r}"
        builds_gpu_lo = bool(getattr(cold, "cold_page_v2", False))
        has_window = getattr(cold, "mixed_precision_high_window", None) is not None
        quant = getattr(getattr(model_config, "quant_config", None), "kv_cache_quant_algo", None)
        if quant is not None and str(getattr(quant, "value", quant)).upper() == "NVFP4":
            reasons.append("the KV cache is already NVFP4 (main passes no cold-page codec)")
        if builds_gpu_lo:
            low_format = None if readable is None else readable.name
        else:
            blob = next((f for f in formats if f.name == COLD_PAGE_BLOB), None)
            low_format = COLD_PAGE_BLOB
            if blob is None or blob.unsupported_reason is not None:
                reasons.append(
                    f"{cls.__name__} declares no {COLD_PAGE_BLOB} page"
                    + ("" if blob is None else f": {blob.unsupported_reason}")
                )
    if builds_gpu_lo and readable is None:
        reasons.append(
            "a low-precision GPU level cannot be read here: "
            + ("; ".join(gpu_lo_problems) or f"{cls.__name__} declares no format read in gpu.lo")
        )
    reasons.extend(_conflicts(llm_args, feature, builds_gpu_lo, has_window, cls))
    return LevelChoice(
        feature=feature,
        gpu_lo=builds_gpu_lo,
        low_format=low_format,
        configuration=configuration,
        manager_cls=named,
        keeps_mains_code=bool(reasons),
        reasons=tuple(reasons),
        window=window,
    )


def sparse_read_path_problems(kv_cache_config: object, attn_backend: Optional[str]) -> List[str]:
    """The attention paths of the sparse families that read gpu.hi only (a family declaration helper)."""
    from tensorrt_llm._utils import get_sm_version

    problems = []
    if attn_backend is not None and str(attn_backend).upper() != "TRTLLM":
        problems.append(
            f"attn_backend={attn_backend!r}: only the TRTLLM sparse attention backends read gpu.lo"
        )
    if get_sm_version() < 100:
        problems.append("below SM100 attention runs on FlashMLA, which reads gpu.hi only")
    if getattr(kv_cache_config, "dtype", None) == "fp8_ds_mla":
        problems.append(
            "kv_cache_config.dtype='fp8_ds_mla' is read by FlashInfer sparse MLA, gpu.hi only"
        )
    try:
        short_seq_mha = int(os.environ.get(SHORT_SEQ_MHA_ENV, "0") or "0")
    except ValueError:
        short_seq_mha = 1
    if short_seq_mha > 0:
        problems.append(
            f"{SHORT_SEQ_MHA_ENV} > 0 (short-sequence attention reads the gpu.hi page table only)"
        )
    return problems


def log_choice(choice: Optional[LevelChoice]) -> None:
    """One line per executor that says how the configured feature runs."""
    if choice is not None:
        logger.info(f"Cache levels: {choice.describe()}")


# ---- the plan ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LevelSpec:
    name: str
    hardware: Hardware
    precision: Precision
    quota: int


@dataclass(frozen=True)
class LevelPlan:
    """The levels a manager builds (in level order), the cells of the transition matrix the feature defines on top of
    the native base default, and the share of every hardware with where it comes from."""

    choice: LevelChoice
    levels: Tuple[LevelSpec, ...]
    cells: Tuple[
        Tuple[str, str, str], ...
    ] = ()  # (src level, dst level, kind) as the native manager is given them
    shares: Tuple[
        Tuple[str, float, str], ...
    ] = ()  # (hardware, low share, "given" or "default of <feature>")

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(spec.name for spec in self.levels)

    @property
    def low_format(self) -> Optional[str]:
        return self.choice.low_format

    def index(self, name: str) -> Optional[int]:
        return next((level for level, spec in enumerate(self.levels) if spec.name == name), None)

    def has(self, name: str) -> bool:
        return self.index(name) is not None

    @property
    def uses_level_table(self) -> bool:
        return any(spec.precision is Precision.LO for spec in self.levels)

    def share_rows(self) -> List[dict]:
        by_hardware = {hardware: (share, source) for hardware, share, source in self.shares}
        rows = []
        for spec in self.levels:
            if spec.hardware.value in by_hardware:
                low, source = by_hardware[spec.hardware.value]
                share = low if spec.precision is Precision.LO else 1.0 - low
                rows.append(
                    {
                        "level": spec.name,
                        "share": round(share, 6),
                        "of": spec.hardware.value,
                        "source": source,
                        "bytes": int(spec.quota),
                    }
                )
        return rows


def share_left_by_the_longest_request(manager: object) -> Tuple[Optional[float], int]:
    """``(share of the GPU KV budget left when gpu.hi holds the longest request, its tokens)``."""
    quota = getattr(manager, "_cache_levels_gpu_quota", None)
    longest = int(getattr(manager, "max_seq_len", 0) or 0)
    quota_for = getattr(manager, "_gpu_quota_for_max_tokens", None)
    if not quota or longest <= 0 or quota_for is None:
        return None, 0
    per_block = max(1, int(manager.tokens_per_block))
    utilisation = float(
        getattr(manager._cache_levels_kv_cache_config, "max_util_for_resume", 1.0) or 1.0
    )
    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0) + 2 * per_block
    padded = -(-(longest + int(longest * _LONGEST_REQUEST_MARGIN)) // per_block) * per_block
    needed = int(quota_for(padded + extra, utilisation))
    # Every level-0 pool is a whole number of 2 MiB granules (one pool per buffer slot; at most four here).
    needed += 4 * _POOL_GRANULE
    return max(0.0, 1.0 - needed / float(quota)), longest


def _mixed_gpu_share(manager: object, window: Tuple[int, int]) -> float:
    """gpu.lo's default share under the mixed dtype: what the longest request leaves of the GPU KV budget, and with a
    typical request (``kv_cache_config.avg_seq_len``) no more than its low part, in [0.1, 0.9]."""
    first_n, last_n = window
    kv_cache_config = manager._cache_levels_kv_cache_config
    per_block = max(1, int(manager.tokens_per_block))
    rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
    rest, longest = share_left_by_the_longest_request(manager)
    typical = getattr(kv_cache_config, "avg_seq_len", None)
    balanced = None
    if typical:
        typical = int(typical)
        head = -(-first_n // per_block) * per_block
        tail = (-(-(last_n + rewind + 1) // per_block) + 1) * per_block
        kept = min(typical, head + tail)
        low = (typical - kept) * LOW_PAGE_PER_HIGH_PAGE
        balanced = low / (kept + low)
        budget = getattr(kv_cache_config, "max_tokens", None)
        if budget:
            balanced = min(balanced, 1.0 - min(1.0, typical / float(budget)))
    if rest is None and balanced is None:
        return 0.7
    wanted = min(value for value in (rest, balanced) if value is not None)
    share = min(MAX_GPU_LO_SHARE, max(MIN_GPU_LO_SHARE, wanted))
    logger.info(
        f"First N / last N: default share of gpu.lo {share:.4f} of the GPU KV budget (the longest request, "
        f"max_seq_len = {longest} tokens, leaves {rest}; a typical request of {typical} tokens gives {balanced}). "
        "kv_cache_config.cache_levels.gpu_lo_fraction pins another share."
    )
    return share


def _shares(
    manager: object, choice: LevelChoice, method: Optional[object]
) -> Dict[Hardware, Tuple[float, str]]:
    """Per hardware the low-precision share and its source: the user's ``kv_cache_config.cache_levels`` > the method's
    ``level_shares(manager)`` > the feature's default."""
    written = getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
    given = {
        hardware: float(getattr(written, f"{hardware.value}_lo_fraction"))
        for hardware in HARDWARE_ORDER
        if written is not None
        and getattr(written, f"{hardware.value}_lo_fraction", None) is not None
    }
    if not choice.gpu_lo and given.get(Hardware.GPU):
        raise ValueError(
            f"kv_cache_config.cache_levels.gpu_lo_fraction={given[Hardware.GPU]:g} is given, but "
            f"{choice.configuration} "
            "builds no low-precision GPU level. Remove it."
        )
    method_shares = {}
    if method is not None and not manager.is_estimating_kv_cache:
        for hardware, value in dict(method.level_shares(manager) or {}).items():
            if value is not None:
                method_shares[Hardware(str(getattr(hardware, "value", hardware)))] = float(value)
    if choice.feature == COLD_PAGE and Hardware.HOST in given and Hardware.DISK not in given:
        method_shares[Hardware.DISK] = given[Hardware.HOST]  # the disk follows the host
    name = "first_last_n" if choice.feature == MIXED_DTYPE else choice.mode
    shares: Dict[Hardware, Tuple[float, str]] = {}
    for hardware in HARDWARE_ORDER:
        if hardware in given:
            value, source = given[hardware], "given"
        elif hardware in method_shares:
            value, source = method_shares[hardware], f"default of {name}"
        elif hardware is Hardware.GPU:
            if not choice.gpu_lo:
                value = 0.0
            elif choice.feature == MIXED_DTYPE:
                value = _mixed_gpu_share(manager, choice.window)
            else:
                rest, _ = share_left_by_the_longest_request(manager)
                value = 0.7 if rest is None else min(0.7, max(MIN_GPU_LO_SHARE, rest))
            source = f"default of {name}"
        elif choice.feature == MIXED_DTYPE:
            warmer = HARDWARE_ORDER[HARDWARE_ORDER.index(hardware) - 1]
            value, source = shares[warmer][0], f"default of {name}: the share of {warmer.value}"
        else:
            value, source = 1.0, f"default of {name}"
        limit_ok = 0.0 <= value < 1.0 if hardware is Hardware.GPU else 0.0 <= value <= 1.0
        if not limit_ok:
            raise ValueError(
                f"the {hardware.value} low-precision share {value:g} ({source}) is out of range"
            )
        shares[hardware] = (value, source)
    return shares


def _cells(
    choice: LevelChoice, names: Sequence[str], method: Optional[object]
) -> Tuple[Tuple[str, str, str], ...]:
    """The cells the feature defines (the native base default gives the rest): the cold page's own
    (``level_transition_cells``), or the mixed dtype's one move gpu.hi -> gpu.lo, by the window move and, when no
    high-precision level is built below the GPU but a low one is, by memory pressure too."""
    if choice.feature == MIXED_DTYPE:
        high_below = any(name.endswith(".hi") for name in names[1:])
        low_below_gpu = any(name.endswith(".lo") and not name.startswith("gpu.") for name in names)
        kind = "both" if low_below_gpu and not high_below else "algorithm"
        defined = {(GPU_HI, GPU_LO): kind}
    else:
        defined = dict(getattr(method, "level_transition_cells", None) or {})
    return tuple(
        (str(src), str(dst), str(getattr(kind, "value", kind)))
        for (src, dst), kind in defined.items()
        if src in names and dst in names
    )


def plan_levels(
    manager: object,
    choice: LevelChoice,
    cache_tiers: Sequence[object],
    method: Optional[object] = None,
    shares: Optional[Mapping[Hardware, Tuple[float, str]]] = None,
) -> LevelPlan:
    """The plan of a manager whose tier list main's code built (one tier per hardware)."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    hardware_of = {
        CacheTier.GPU_MEM: Hardware.GPU,
        CacheTier.HOST_MEM: Hardware.HOST,
        CacheTier.DISK: Hardware.DISK,
    }
    quota: Dict[Hardware, int] = {}
    for tier in cache_tiers:
        hardware = hardware_of.get(tier.tier)
        if hardware is None:
            raise ValueError(
                f"the cache levels take no {tier.tier.name} cache tier (remote_cache_config.level)"
            )
        quota[hardware] = quota.get(hardware, 0) + int(tier.quota)
    shares = dict(shares) if shares is not None else _shares(manager, choice, method)
    levels: List[LevelSpec] = []
    for hardware in HARDWARE_ORDER:
        total = quota.get(hardware, 0)
        if total <= 0:
            continue
        low = min(total, max(0, round(total * shares[hardware][0])))
        for precision, size in ((Precision.HI, total - low), (Precision.LO, low)):
            if size > 0:
                levels.append(LevelSpec(level_name(hardware, precision), hardware, precision, size))
    if not levels or levels[0].name != GPU_HI:
        raise ValueError("the cache levels need a non-empty gpu.hi: new tokens are written there")
    names = [spec.name for spec in levels]
    if choice.gpu_lo and GPU_LO not in names:
        raise ValueError(
            f"{choice.configuration}: the gpu.lo share rounds to 0 bytes; raise gpu_lo_fraction"
        )
    high_below = [spec.name for spec in levels[1:] if spec.precision is Precision.HI]
    if (
        choice.feature == COLD_PAGE
        and high_below
        and not any(kind == "page_pressure" for _, _, kind in _cells(choice, names, method))
    ):
        raise ValueError(
            f"{choice.configuration} builds the high-precision level(s) {high_below} below the GPU "
            "(host_lo_fraction / disk_lo_fraction below 1), which only the blocks kept by its first N / last N window "
            "go to; set the window or leave the two fractions unset."
        )
    return LevelPlan(
        choice=choice,
        levels=tuple(levels),
        cells=_cells(choice, names, method),
        shares=tuple(
            (hardware.value, float(shares[hardware][0]), shares[hardware][1])
            for hardware in HARDWARE_ORDER
            if any(spec.hardware is hardware for spec in levels)
        ),
    )


#: The constructor fields of each native tier configuration besides its quota.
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
    fields = {name: getattr(tier, name) for name in _TIER_FIELDS[type(tier).__name__]}
    if fields.get("max_quota") is not None:
        # Each level of a growing host tier keeps its share of the room.
        fields["max_quota"] = max(quota, int(fields["max_quota"] * quota / max(1, int(tier.quota))))
    return type(tier)(quota=quota, **fields)


def level_plan_tiers(cache_tiers: Sequence[object], plan: LevelPlan) -> Tuple[list, list, list]:
    """Main's tier list split into the plan's levels: (tiers, precisions, native transition cells)."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        CachePrecision,
        CacheTier,
        GpuCacheTierConfig,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import TransitionKind as NativeKind

    hardware_of = {
        CacheTier.GPU_MEM: Hardware.GPU,
        CacheTier.HOST_MEM: Hardware.HOST,
        CacheTier.DISK: Hardware.DISK,
    }
    base = {hardware_of[tier.tier]: tier for tier in cache_tiers}
    tiers, precisions = [], []
    for spec in plan.levels:
        if spec.hardware is Hardware.GPU and spec.precision is Precision.LO:
            tiers.append(GpuCacheTierConfig(quota=int(spec.quota)))
        else:
            tiers.append(_tier_with_quota(base[spec.hardware], int(spec.quota)))
        precisions.append(
            CachePrecision.HIGH if spec.precision is Precision.HI else CachePrecision.LOW
        )
    index = {name: level for level, name in enumerate(plan.names)}
    cells = [
        (index[src], index[dst], getattr(NativeKind, kind.upper())) for src, dst, kind in plan.cells
    ]
    return tiers, precisions, cells


# ---- what the first build tells the plan: the layer groups that skip a level -------------------------------------


def _pool_groups(native: object, level: int) -> List[int]:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    return [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(level))]


def _pressure_chain(native: object, level: int) -> List[int]:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    chain = []
    following = native.eviction_successor(CacheLevel(level))
    while following is not None:
        chain.append(int(following))
        following = native.eviction_successor(CacheLevel(int(following)))
    return chain


def _unread_skips(native: object, plan: LevelPlan) -> Tuple[Optional[list], List[int]]:
    """Per level the layer groups with no slots there, and the layer groups not read in gpu.lo (built plan with gpu.lo):
    they get no slots in gpu.lo, nor in a level below the GPU that level 0's chain never reaches."""
    level = plan.index(GPU_LO)
    pool_groups = _pool_groups(native, level)
    read = [bool(native.is_read_in_place_layer_group(group)) for group in range(len(pool_groups))]
    read_pool_groups = {pool_groups[group] for group, is_read in enumerate(read) if is_read}
    skip = [
        group
        for group, is_read in enumerate(read)
        if not is_read and pool_groups[group] not in read_pool_groups
    ]
    if not skip or not read_pool_groups:
        return None, []
    chain = _pressure_chain(native, 0)
    if level in chain and chain[-1] == level:
        logger.warning(
            f"Cache levels: layer group(s) {skip} are never read in gpu.lo but keep their slots there: no level is "
            "built below it for their pages (no host or disk level)."
        )
        return None, []
    skipped: list = [[] for _ in plan.levels]
    skipped[level] = skip
    for below, spec in enumerate(plan.levels):
        if below and spec.hardware is not Hardware.GPU and below not in chain:
            held = {
                pool for group, pool in enumerate(_pool_groups(native, below)) if group not in skip
            }
            skipped[below] = [
                group for group in skip if _pool_groups(native, below)[group] not in held
            ]
    return skipped, skip


def _marked_level_skips(native: object, plan: LevelPlan) -> Optional[list]:
    """Without gpu.lo: a level only marked pages reach (the cold-page window's host.hi) holds only the full-history
    attention layer groups whose pages are marked."""
    if not any(kind == "page_pressure" for _, _, kind in plan.cells):
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, TransitionKind

    ordinary = set(_pressure_chain(native, 0))
    marked_only = set()
    for src in range(len(plan.levels)):
        for dst in range(len(plan.levels)):
            if (
                src != dst
                and native.transition(CacheLevel(src), CacheLevel(dst))[0]
                == TransitionKind.PAGE_PRESSURE
            ):
                marked_only.update(
                    level for level in (dst, *_pressure_chain(native, dst)) if level not in ordinary
                )
    count = len(_pool_groups(native, 0))
    full = [
        group
        for group in range(count)
        if hasattr(native.get_life_cycle(group), "num_sink_blocks")
        and getattr(native.get_life_cycle(group), "window_size", 0) is None
    ]
    skipped: list = [[] for _ in plan.levels]
    for level in sorted(marked_only):
        pool_groups = _pool_groups(native, level)
        kept = {pool_groups[group] for group in full}
        skipped[level] = [g for g in range(count) if g not in full and pool_groups[g] not in kept]
    return skipped if any(skipped) else None


def _host_share_of(native: object, plan: LevelPlan, groups: Sequence[int]) -> Optional[float]:
    """The share of the first low level below the GPU the built pools gave ``groups``."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    level = next(
        (
            i
            for i, spec in enumerate(plan.levels)
            if spec.hardware is not Hardware.GPU and spec.precision is Precision.LO
        ),
        None,
    )
    if level is None:
        return None
    mine = {pool for group, pool in enumerate(_pool_groups(native, level)) if group in groups}
    sizes = [
        int(stats.total) * sum(int(size) for size in stats.slot_sizes)
        for stats in native.get_storage_statistics(CacheLevel(level))
    ]
    return sum(sizes[pool] for pool in mine) / sum(sizes) if sum(sizes) else None


def _unread_returns(native: object, plan: LevelPlan) -> Tuple[Tuple[str, str, str], ...]:
    """The returns a layer group that falls past gpu.lo needs (level 0's successor is gpu.lo and no page of level 0
    leaves the GPU unquantized): from every low level below the GPU without a return to level 0."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, TransitionKind

    level = plan.index(GPU_LO)
    successor = None if level is None else native.eviction_successor(CacheLevel(0))
    if successor is None or int(successor) != level:
        return ()
    if any(
        src == GPU_HI and dst.endswith(".hi") and kind == "page_pressure"
        for src, dst, kind in plan.cells
    ):
        return ()
    return tuple(
        (spec.name, GPU_HI, "return")
        for index, spec in enumerate(plan.levels)
        if index
        and spec.precision is Precision.LO
        and spec.hardware is not Hardware.GPU
        and native.transition(CacheLevel(index), CacheLevel(0))[0] == TransitionKind.FORBIDDEN
    )


def _fitted_gpu_share(manager: object, native: object, plan: LevelPlan) -> Optional[float]:
    """A DEFAULT gpu.lo share that leaves the built gpu.hi short of the longest request (pools are whole allocation
    units): the share that gives gpu.hi the missing blocks, at least the floor; None when it fits or is pinned."""
    gpu = next(
        (
            (share, source)
            for hardware, share, source in plan.shares
            if hardware == Hardware.GPU.value
        ),
        None,
    )
    if gpu is None or gpu[1] == "given" or not plan.has(GPU_LO) or gpu[0] <= MIN_GPU_LO_SHARE:
        return None
    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
    per_block = max(1, int(manager.tokens_per_block))
    longest = int(manager.max_seq_len)
    budget = getattr(manager._cache_levels_kv_cache_config, "max_tokens", None)
    if budget:
        longest = min(longest, int(budget) - extra)
    held = max(0, min(longest, int(native.clamp_max_seq_len_for_mem(1, longest + extra)) - extra))
    if held >= longest:
        return None
    gpu_bytes = sum(int(spec.quota) for spec in plan.levels if spec.hardware is Hardware.GPU)
    held_blocks = max(1, (held + extra) // per_block)
    want_blocks = max(held_blocks + 1, -(-(longest + extra) // per_block) + 1)
    share = 1.0 - int(plan.levels[0].quota) * want_blocks / held_blocks / float(gpu_bytes)
    logger.info(
        f"Cache levels: gpu.hi held {held} of the {longest} tokens of the longest request; gpu.lo share "
        f"{gpu[0]:.4f} -> {max(MIN_GPU_LO_SHARE, share):.4f}"
    )
    return max(MIN_GPU_LO_SHARE, share)


def refine_after_build(manager: object, config: object, native: object) -> bool:
    """Look at the first build once: a default gpu.lo share that leaves gpu.hi short of the longest request, the layer
    groups that skip a level, and with cold_page_v2 the host.hi share of the layer groups that leave the GPU
    unquantized. Updates ``manager._level_plan`` and ``config``; True when the pools must be built again (``native``
    is shut down then)."""
    plan = manager._level_plan
    method = manager._level_method
    unread: List[int] = []
    if plan.has(GPU_LO):
        skipped, unread = _unread_skips(native, plan)
    else:
        skipped = _marked_level_skips(native, plan)
    gpu_share = None
    if skipped is None and gpu_share is None:
        return False
    count = len(_pool_groups(native, 0))
    declared = dict(getattr(method, "level_transition_cells", None) or {})
    unquantized = bool(unread) and str(declared.get((GPU_HI, HOST_HI), "")) == "page_pressure"
    share = _host_share_of(native, plan, unread) if unquantized else None
    returns = _unread_returns(native, plan) if unread else ()
    native.shutdown()
    pinned = any(
        hardware == Hardware.HOST.value and source == "given" for hardware, _, source in plan.shares
    )
    take = getattr(method, "take_unread_layer_groups", None)
    took = bool(share and not pinned and take is not None and take(share))
    if gpu_share is not None or took:
        # Planned again with the fitted gpu.lo share and (cold_page_v2) host.hi's share of the unread layer groups.
        shares = _shares(manager, plan.choice, method)
        if gpu_share is not None:
            shares[Hardware.GPU] = (gpu_share, shares[Hardware.GPU][1])
        tiers = list(
            config.cache_tiers
        )  # as main's configuration built them (its own adjustments kept)
        plan = plan_levels(manager, plan.choice, tiers, method, shares)
        manager._level_plan = plan
        config.cache_tiers, config.cache_tier_precisions, _ = level_plan_tiers(tiers, plan)
        refit = getattr(manager, "_cache_levels_refit_gpu_levels", None)
        if refit is not None:
            refit(config)
            plan = manager._level_plan
        if took and plan.has(HOST_HI):
            returns = ()
    if skipped is None:
        skipped = []
    elif unquantized and plan.has(HOST_HI):
        keep_read_high = bool(getattr(manager, "_has_recurrent_state", False))
        read = [group for group in range(count) if group not in unread]
        skipped = [
            list(unread)
            if level and spec.precision is Precision.LO
            else (
                read if level and spec.hardware is not Hardware.GPU and not keep_read_high else []
            )
            for level, spec in enumerate(plan.levels)
        ]
    if returns:
        plan = replace(plan, cells=plan.cells + returns)
    manager._level_plan = plan
    config.cache_tier_skipped_layer_groups = skipped
    config.transition_cells = level_plan_tiers(list(config.cache_tiers), plan)[2]
    return True


# ---- the formats every manager class has, and their codec providers ---------------------------------------------


def cold_page_blob_problem(facts: CacheLevelsFacts) -> Optional[str]:
    """Why main's NVFP4 cold-page codec cannot write the low-precision levels of this deployment; None when it can."""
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
    compression = facts.compression_config
    if compression is not None and getattr(compression, "algorithm", None) != COLD_PAGE_ALGORITHM:
        return f"kv_cache_compression_config.algorithm={getattr(compression, 'algorithm', None)!r} is set"
    if facts.spec_config is not None:
        mode = facts.spec_config.spec_dec_mode
        if not (mode.is_mtp_eagle_one_model() or mode.is_eagle3_one_model()):
            return f"main's cold-page codec does not support speculative decoding mode {mode.name}"
    return None


def nvfp4_rows_problem(facts: CacheLevelsFacts) -> Optional[str]:
    """Why the row codec (``levels.read.rows``) cannot write the low-precision levels; None when it can."""
    from tensorrt_llm.bindings import DataType

    if facts.kv_dtype not in (DataType.HALF, DataType.BF16, DataType.FP8):
        return f"the row codec converts FP16, BF16 or FP8 KV, not {facts.kv_dtype}"
    return None


def create_codec_provider(
    manager_cls: type,
    low_format: Optional[str],
    model_engine: object,
    kv_cache_config: object,
    compression_config: Optional[object] = None,
) -> Optional[object]:
    """The codec provider of the formats every manager class has: main's cold-page codec object (its factory, from
    the user's options) for ``cold_page_blob``, the row codec for ``nvfp4_rows``."""
    if low_format is None:
        return None
    if low_format == NVFP4_ROWS:
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.rows import (
            CacheLevelsRowCodecProvider,
        )

        return CacheLevelsRowCodecProvider()
    if low_format == COLD_PAGE_BLOB:
        from tensorrt_llm._torch.pyexecutor._util import create_kv_cache_compression_manager
        from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig

        config = compression_config
        if getattr(config, "algorithm", None) != COLD_PAGE_ALGORITHM:
            config = ColdPageQuantizationCompressionConfig()
        provider = create_kv_cache_compression_manager(
            config, model_engine=model_engine, kv_cache_config=kv_cache_config
        )
        if provider is None:
            raise RuntimeError(
                f"Cache levels: main's cold-page codec declined {manager_cls.__name__}"
            )
        return provider
    raise ValueError(
        f"{manager_cls.__name__} has no codec for the low-precision format {low_format!r}"
    )


def choose_before_load(llm_args: object, model_config: object) -> LevelChoice:
    """The decision for a sparse family under the mixed dtype, before the model is loaded (the loader needs the KV
    type): from the configuration, the GPU and main's own class resolver."""
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
    from tensorrt_llm._utils import get_sm_version, str_dtype_to_binding

    kv = llm_args.kv_cache_config
    high = str(kv.mixed_precision_kv.high)
    facts = CacheLevelsFacts(
        kv_cache_config=kv,
        kv_dtype=str_dtype_to_binding(high),
        attn_backend=getattr(llm_args, "attn_backend", None),
        sm_version=get_sm_version(),
        modeling_v2_target=getattr(model_config, "modeling_v2_target", None) is not None,
        sparse_attention_config=getattr(model_config, "sparse_attention_config", None),
        max_beam_width=int(getattr(llm_args, "max_beam_width", 1) or 1),
    )
    manager_cls = get_kv_cache_manager_cls(model_config, kv)
    return choose_levels(llm_args, model_config, manager_cls, facts)


def loader_kv_dtype(llm_args: object, model_config: object) -> str:
    """``kv_cache_config.dtype`` as the model loader applies it: the sparse families take the mixed dtype's high type
    when it runs on the levels (the decision is taken here and kept on ``model_config.cache_levels``)."""
    dtype = llm_args.kv_cache_config.dtype
    if not decides_before_load(llm_args, model_config):
        return dtype
    choice = choose_before_load(llm_args, model_config)
    model_config.cache_levels = choice
    return str(llm_args.kv_cache_config.mixed_precision_kv.high) if choice.runs else dtype
