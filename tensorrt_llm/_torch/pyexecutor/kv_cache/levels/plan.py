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
from copy import copy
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
SHORT_SEQ_MHA_ENV = "TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD"
#: The model class attribute of a Modeling V2 target that names the KV cache manager class the levels run on, and what
#: that class says in its OWN body when the target's attention code reads gpu.lo (the reader kind).
MODELING_V2_MANAGER = "cache_levels_kv_cache_manager_cls"
MODELING_V2_READER = "cache_levels_modeling_v2_reader"
#: The least of the GPU KV budget a default share gives gpu.lo, and the default share of ``cold_page_v2``.
MIN_GPU_LO_SHARE = 0.1
#: Bytes of a low-precision page per byte of the high-precision page of the same block (for the default shares).
LOW_PAGE_PER_HIGH_PAGE = 0.5
#: The slack a default share leaves gpu.hi above the tokens it must hold (a share of them).
_GPU_HI_MARGIN = 0.02
#: The allocation granule of a native pool (bytes).
_POOL_GRANULE = 2 << 20
#: The fields of ``kv_cache_config.cache_levels`` per hardware.
SHARE_FIELD = "{}_low_precision_fraction"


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
    cp_helix: bool = False
    modeling_v2_target: bool = False
    num_kv_shared_layers: int = 0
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
    # The executor's prompts arrive in chunks: with the mixed dtype only a request's window and current chunk must
    # fit gpu.hi (the executor sets it once it knows; it decides nothing).
    chunked_prefill: bool = False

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
    if builds_gpu_lo and target is not None and named is None:
        reasons.append(
            f"a Modeling V2 target was selected ({getattr(target, '__name__', target)}): its attention code "
            f"reads no low-precision GPU level (its model class names no {MODELING_V2_MANAGER} that declares "
            f"{MODELING_V2_READER})"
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
    hot_window_blocks: Optional[int] = None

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


def _share_left_by_gpu_hi(manager: object, tokens: int) -> Tuple[Optional[float], Optional[int]]:
    """The share of the GPU KV budget left when gpu.hi holds ``tokens`` tokens (main's sizing model, with a margin and
    the 2 MiB granules of its pools), and the padded block target; (None, None) when the budget is not known."""
    quota = getattr(manager, "_cache_levels_gpu_quota", None)
    quota_for = getattr(manager, "_gpu_quota_for_max_tokens", None)
    if not quota or quota_for is None:
        return None, None
    per_block = max(1, int(manager.tokens_per_block))
    utilisation = float(
        getattr(manager._cache_levels_kv_cache_config, "max_util_for_resume", 1.0) or 1.0
    )
    padded = -(-(tokens + int(tokens * _GPU_HI_MARGIN)) // per_block) * per_block
    # Every level-0 pool is a whole number of 2 MiB granules (one pool per buffer slot; at most four here).
    needed = int(quota_for(padded, utilisation)) + 4 * _POOL_GRANULE
    return max(0.0, 1.0 - needed / float(quota)), padded // per_block


def window_blocks(window: Tuple[int, int], tokens_per_block: int, rewind: int) -> int:
    """Blocks of one request the mixed dtype keeps in gpu.hi: the first N, the last N with the tail speculative
    decoding may rewind, the block the window's end falls in and the block being written."""
    first_n, last_n = window
    return (
        -(-int(first_n) // tokens_per_block)
        + -(-max(1, int(last_n) + rewind) // tokens_per_block)
        + 2
    )


def _mixed_gpu_share(manager: object, choice: LevelChoice) -> Tuple[float, Optional[int]]:
    """gpu.lo's default share under the mixed dtype: gpu.hi holds the first N / last N windows of the requests the
    manager keeps resident (main's count for per-request windows) and one iteration's new tokens (with the overlap
    scheduler also those of the iteration before, whose blocks move after the next one is scheduled), with a margin.
    Without chunked prefill a request must also fit gpu.hi by itself (its whole prompt is written there in one pass).
    gpu.lo takes the rest of the GPU KV budget, at least 0.1."""
    per_block = max(1, int(manager.tokens_per_block))
    rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
    resident = int(manager._get_generation_request_capacity())
    iterations = 1 if getattr(manager, "_disable_overlap_scheduler", False) else 2
    step = -(-int(manager.max_num_tokens) // per_block) * per_block
    tokens = (
        resident * window_blocks(choice.window, per_block, rewind) * per_block + iterations * step
    )
    longest = int(getattr(manager, "max_seq_len", 0) or 0)
    if not choice.chunked_prefill:
        tokens = max(tokens, longest + extra + 2 * per_block)
    left, blocks = _share_left_by_gpu_hi(manager, tokens)
    share = 0.7 if left is None else max(MIN_GPU_LO_SHARE, left)
    logger.info(
        f"First N / last N: default share of gpu.lo {share:.4f} of the GPU KV budget: gpu.hi holds {tokens} tokens, "
        f"the windows of {resident} requests and {iterations} x {step} new tokens"
        + ("" if choice.chunked_prefill else f", at least the longest request ({longest} tokens)")
        + f" (left {left}). kv_cache_config.cache_levels.{SHARE_FIELD.format('gpu')} pins another share."
    )
    return share, blocks if choice.low_format == "dsv4_records" else None


def _shares(
    manager: object, choice: LevelChoice, method: Optional[object]
) -> Tuple[Dict[Hardware, Tuple[float, str]], Optional[int]]:
    """Per hardware the low-precision share and its source: the user's ``kv_cache_config.cache_levels`` > the method's
    ``level_shares(manager)`` > the feature's default."""
    written = getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
    given = {
        hardware: float(getattr(written, SHARE_FIELD.format(hardware.value)))
        for hardware in HARDWARE_ORDER
        if written is not None
        and getattr(written, SHARE_FIELD.format(hardware.value), None) is not None
    }
    if not choice.gpu_lo and given.get(Hardware.GPU):
        raise ValueError(
            f"kv_cache_config.cache_levels.{SHARE_FIELD.format('gpu')}={given[Hardware.GPU]:g} is given, but "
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
    hot_window_blocks: Optional[int] = None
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
                value, hot_window_blocks = _mixed_gpu_share(manager, choice)
            else:
                value = MIN_GPU_LO_SHARE  # cold_page_v2: memory pressure fills gpu.lo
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
    return shares, hot_window_blocks


def _cells(
    choice: LevelChoice, names: Sequence[str], method: Optional[object]
) -> Tuple[Tuple[str, str, str], ...]:
    """The cells the feature defines (the native base default gives the rest): the cold page's own
    (``level_transition_cells``), or the mixed dtype's one move gpu.hi -> gpu.lo, by the window move and, when no
    high-precision level is built below the GPU but a low one is, by memory pressure too."""
    high_below = [name for name in names[1:] if name.endswith(".hi")]
    if choice.feature == MIXED_DTYPE:
        low_below_gpu = any(name.endswith(".lo") and not name.startswith("gpu.") for name in names)
        kind = "both" if low_below_gpu and not high_below else "algorithm"
        defined = {(GPU_HI, GPU_LO): kind}
    else:
        defined = dict(getattr(method, "level_transition_cells", None) or {})
    cells = tuple(
        (str(src), str(dst), str(getattr(kind, "value", kind)))
        for (src, dst), kind in defined.items()
        if src in names and dst in names
    )
    if (
        choice.feature == COLD_PAGE
        and high_below
        and not any(kind == "page_pressure" for _, _, kind in cells)
    ):
        raise ValueError(
            f"{choice.configuration} builds the high-precision level(s) {high_below} below the GPU "
            f"({SHARE_FIELD.format('host')} / {SHARE_FIELD.format('disk')} below 1), which only the blocks kept by "
            "its first N / last N window "
            "go to; set the window or leave the two fractions unset."
        )
    return cells


def _split_quota(hardware: Hardware, total: int, share: float) -> List[LevelSpec]:
    low = min(total, max(0, round(total * share)))
    return [
        LevelSpec(level_name(hardware, precision), hardware, precision, size)
        for precision, size in ((Precision.HI, total - low), (Precision.LO, low))
        if size > 0
    ]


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
    shares, hot_window_blocks = (
        (dict(shares), None) if shares is not None else _shares(manager, choice, method)
    )
    levels = [
        spec
        for hardware in HARDWARE_ORDER
        if quota.get(hardware, 0) > 0
        for spec in _split_quota(hardware, quota[hardware], shares[hardware][0])
    ]
    if not levels or levels[0].name != GPU_HI:
        raise ValueError("the cache levels need a non-empty gpu.hi: new tokens are written there")
    names = [spec.name for spec in levels]
    if choice.gpu_lo and GPU_LO not in names:
        raise ValueError(
            f"{choice.configuration}: the gpu.lo share rounds to 0 bytes; raise "
            f"kv_cache_config.cache_levels.{SHARE_FIELD.format('gpu')}"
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
        hot_window_blocks=hot_window_blocks,
    )


def _tier_has_explicit_fields(tier: object) -> bool:
    if str(getattr(tier, "tier", "")).endswith("REMOTE"):
        return False
    transfer = getattr(tier, "transfer", ())
    return (
        getattr(tier, "codec_index", None) is not None
        or bool(getattr(tier, "evict", ()))
        or (isinstance(transfer, (list, tuple)) and bool(transfer))
        or bool(getattr(tier, "restore", ()))
        or bool(getattr(tier, "skip_groups", ()))
    )


def native_levels(native: object) -> list:
    """CacheTierConfig list from ``native.init_config.cache_tiers`` when explicit level fields are set, else []."""
    cfg = getattr(native, "init_config", None)
    tiers = list(getattr(cfg, "cache_tiers", ()) or ()) if cfg is not None else []
    return tiers if any(_tier_has_explicit_fields(t) for t in tiers) else []


def has_explicit_levels(native: object) -> bool:
    """Whether ``native`` was built with declarative multi-level fields on ``cache_tiers``."""
    return bool(native_levels(native))


def first_read_in_place_level(native: object) -> Optional[int]:
    """Index of the first compressed GPU level on ``native``, or None."""
    levels = native_levels(native)
    if not levels:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    tiers = list(getattr(native, "cache_tier_list", ()) or ())
    for idx in range(1, min(len(levels), len(tiers))):
        if (
            tiers[idx] == CacheTier.GPU_MEM
            and getattr(levels[idx], "codec_index", None) is not None
        ):
            return idx
    return None


def holds_layer_group(native: object, level: int, layer_group: int) -> bool:
    """Whether ``layer_group`` allocates slots at ``level`` (not listed in ``skip_groups``)."""
    levels = native_levels(native)
    if not levels or level < 0 or level >= len(levels):
        return True
    return int(layer_group) not in getattr(levels[level], "skip_groups", ())


_READ_IN_PLACE_GROUPS_CACHE: Dict[int, Tuple[object, frozenset]] = {}


def read_in_place_layer_groups(native: object) -> frozenset:
    """Layer groups read in place at any compressed GPU level of ``native`` (cached per manager)."""
    if first_read_in_place_level(native) is None:
        return frozenset()
    key = id(native)
    cfg = native.init_config
    cached = _READ_IN_PLACE_GROUPS_CACHE.get(key)
    if cached is not None and cached[0] is cfg:
        return cached[1]
    from tensorrt_llm.runtime.kv_cache_manager_v2 import plan_layer_groups

    groups = frozenset(g for g, info in enumerate(plan_layer_groups(cfg)) if info.read_in_place)
    if len(_READ_IN_PLACE_GROUPS_CACHE) > 64:
        _READ_IN_PLACE_GROUPS_CACHE.clear()
    _READ_IN_PLACE_GROUPS_CACHE[key] = (cfg, groups)
    return groups


def is_read_in_place_layer_group(native: object, layer_group: int) -> bool:
    """Whether ``layer_group`` is read in place at any compressed GPU level of ``native``."""
    return int(layer_group) in read_in_place_layer_groups(native)


def _apply_plan_routes(
    tiers: Sequence[object], plan: LevelPlan, skipped: Optional[Sequence[Sequence[int]]] = None
) -> list:
    """Populate declarative ``codec_index / evict / transfer / restore / skip_groups`` directly on ``tiers``."""
    n = len(plan.levels)
    index = {name: level for level, name in enumerate(plan.names)}
    evict_primary: List[Optional[int]] = [None] * n
    evict_alt: List[List[int]] = [[] for _ in range(n)]
    transfer: List[List[int]] = [[] for _ in range(n)]
    restore: List[List[int]] = [[] for _ in range(n)]

    # Base defaults: same-precision deeper eviction, native/gpu.lo restore, non-GPU same-precision prefetch.
    for src, s_spec in enumerate(plan.levels):
        for dst in range(src + 1, n):
            if plan.levels[dst].precision is s_spec.precision:
                evict_primary[src] = dst
                break
        for dst in range(src):
            d_spec = plan.levels[dst]
            if dst == 0 and s_spec.precision is Precision.HI:
                restore[src].append(0)
            elif s_spec.precision is d_spec.precision:
                if d_spec.hardware is Hardware.GPU and d_spec.precision is Precision.LO:
                    restore[src].insert(0, dst)
                elif s_spec.hardware is not Hardware.GPU and d_spec.hardware is not Hardware.GPU:
                    transfer[src].append(dst)

    def _clear_edge(s: int, d: int) -> None:
        if evict_primary[s] == d:
            evict_primary[s] = None
        if d in evict_alt[s]:
            evict_alt[s].remove(d)
        if d in transfer[s]:
            transfer[s].remove(d)
        if d in restore[s]:
            restore[s].remove(d)

    for src_name, dst_name, kind in plan.cells:
        s, d = index[src_name], index[dst_name]
        k = kind.lower()
        _clear_edge(s, d)
        if k in ("pressure", "both"):
            evict_primary[s] = d
            if k == "both":
                transfer[s].append(d)
        elif k == "page_pressure":
            evict_alt[s].append(d)
        elif k == "algorithm":
            transfer[s].append(d)
        elif k == "return":
            if d == 0:
                restore[s].append(0)
            else:
                restore[s].insert(0, d)

    out = []
    for s, (tier_obj, s_spec) in enumerate(zip(tiers, plan.levels)):
        tier = copy(tier_obj)
        evict = ([evict_primary[s]] if evict_primary[s] is not None else []) + [
            d for d in evict_alt[s] if d != evict_primary[s]
        ]
        tier.codec_index = None if s_spec.precision is Precision.HI else 0
        tier.evict = evict
        tier.transfer = transfer[s]
        tier.restore = restore[s]
        tier.skip_groups = list(skipped[s]) if skipped is not None and s < len(skipped) else []
        out.append(tier)
    # Reject any compressed tier below GPU that has no incoming evict or transfer edge (e.g. unreachable disk.lo).
    for dst in range(1, n):
        if out[dst].codec_index is not None and not any(
            dst in out[src].evict or dst in out[src].transfer for src in range(n) if src != dst
        ):
            raise ValueError(
                f"{plan.choice.configuration}: cache level {dst} ({plan.names[dst]}) has no incoming "
                "evict or transfer route; check host/disk low_precision_fraction settings"
            )
    return out


def level_plan_tiers(cache_tiers: Sequence[object], plan: LevelPlan) -> list:
    """Main's tier list split into the plan's tiers with embedded level routes and codec indices."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        CacheTier,
        GpuCacheTierConfig,
        HostCacheTierConfig,
    )

    hardware_of = {
        CacheTier.GPU_MEM: Hardware.GPU,
        CacheTier.HOST_MEM: Hardware.HOST,
        CacheTier.DISK: Hardware.DISK,
    }
    base = {hardware_of[tier.tier]: tier for tier in cache_tiers}
    tiers = []
    for spec in plan.levels:
        if spec.hardware is Hardware.GPU and spec.precision is Precision.LO:
            tiers.append(GpuCacheTierConfig(quota=int(spec.quota)))
        else:
            tier = copy(base[spec.hardware])
            if isinstance(tier, HostCacheTierConfig) and tier.max_quota is not None:
                tier.max_quota = max(spec.quota, tier.max_quota * spec.quota // max(1, tier.quota))
            if spec.name == GPU_HI and plan.hot_window_blocks is not None:
                tier.max_history_slots = int(plan.hot_window_blocks)
            tier.quota = spec.quota
            tiers.append(tier)
    return _apply_plan_routes(tiers, plan)


# ---- the layer groups that skip a level, from the configuration before the one build ------------------------------


def _eviction_successors(levels: Sequence[object]) -> List[Optional[int]]:
    return [int(lvl.evict[0]) if lvl.evict else None for lvl in levels]


def _chain(successors: Sequence[Optional[int]], level: int) -> List[int]:
    """The levels the pages evicted from ``level`` fall through, in order."""
    chain, following = [], successors[level]
    while following is not None:
        chain.append(int(following))
        following = successors[int(following)]
    return chain


def _unread_skips(
    group_layouts: Sequence[object], levels: Sequence[object], plan: LevelPlan
) -> Tuple[Optional[list], List[int]]:
    level = plan.index(GPU_LO)
    read = [bool(info.read_in_place) for info in group_layouts]
    skip = [group for group, is_read in enumerate(read) if not is_read]
    if not skip or not any(read):
        return None, []
    chain = _chain(_eviction_successors(levels), 0)
    if level in chain and chain[-1] == level:
        logger.warning(
            f"Cache levels: layer group(s) {skip} are never read in gpu.lo but keep their slots there: no level is "
            "built below it for their pages (no host or disk level)."
        )
        return None, []
    skipped: list = [[] for _ in plan.levels]
    skipped[level] = list(skip)
    for below, spec in enumerate(plan.levels):
        if below and spec.hardware is not Hardware.GPU and below not in chain:
            skipped[below] = list(skip)
    return skipped, skip


def _marked_level_skips(
    group_layouts: Sequence[object], levels: Sequence[object], plan: LevelPlan
) -> Optional[list]:
    """Without gpu.lo: a HIGH level only marked pages reach holds only full-history attention layer groups."""
    if not any(kind == "page_pressure" for _, _, kind in plan.cells):
        return None
    successors = _eviction_successors(levels)
    ordinary = set(_chain(successors, 0))
    marked_only = set()
    for lvl in levels:
        for dst in lvl.evict[1:]:
            marked_only.update(
                level
                for level in (int(dst), *_chain(successors, int(dst)))
                if level not in ordinary
            )
    full = [group for group, info in enumerate(group_layouts) if info.full_history]
    pools = [int(info.native_pool_group) for info in group_layouts]
    kept = {pools[group] for group in full}
    skipped: list = [[] for _ in plan.levels]
    for level in sorted(marked_only):
        if plan.levels[level].precision is Precision.HI:
            skipped[level] = [
                g for g in range(len(pools)) if g not in full and pools[g] not in kept
            ]
    return skipped if any(skipped) else None


def _unread_host_share(
    manager: object, group_layouts: Sequence[object], unread: Sequence[int]
) -> Optional[float]:
    method = manager._level_method
    typical = int(method._typical_request(manager)[0]) if method is not None else 0
    blocks = max(1, -(-typical // max(1, int(manager.tokens_per_block))))
    weights = [
        (blocks if info.full_history else 1) * int(info.native_page_bytes) for info in group_layouts
    ]
    high = sum(weights[group] for group in unread)
    low = LOW_PAGE_PER_HIGH_PAGE * sum(w for group, w in enumerate(weights) if group not in unread)
    return high / (high + low) if high + low > 0 else None


def _unread_returns(levels: Sequence[object], plan: LevelPlan) -> Tuple[Tuple[str, str, str], ...]:
    level = plan.index(GPU_LO)
    successors = _eviction_successors(levels)
    if level is None or successors[0] != level:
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
        and 0 not in levels[index].restore
    )


def plan_layer_group_skips(manager: object, config: object, main_tiers: Sequence[object]) -> None:
    """Before the one build: layer groups that skip a level, returns for skipped groups, and host.hi share."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import plan_layer_groups

    plan = manager._level_plan
    method = manager._level_method
    group_layouts = plan_layer_groups(config)
    levels = list(config.cache_tiers)
    unread: List[int] = []
    if plan.has(GPU_LO):
        skipped, unread = _unread_skips(group_layouts, levels, plan)
    else:
        skipped = _marked_level_skips(group_layouts, levels, plan)
    if skipped is None:
        return
    count = len(group_layouts)
    declared = dict(getattr(method, "level_transition_cells", None) or {})
    unquantized = bool(unread) and str(declared.get((GPU_HI, HOST_HI), "")) == "page_pressure"
    returns = _unread_returns(levels, plan) if unread else ()
    written = getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
    pinned = getattr(written, SHARE_FIELD.format("host"), None) is not None
    share = (
        _unread_host_share(manager, group_layouts, unread) if unquantized and not pinned else None
    )
    if share and getattr(method, "cold_page_v2", False):
        new_levels = [spec for spec in plan.levels if spec.hardware is Hardware.GPU]
        shares = []
        for name, low, source in plan.shares:
            hardware = Hardware(name)
            if hardware is not Hardware.GPU:
                if source != "given":
                    low *= 1.0 - share
                total = sum(spec.quota for spec in plan.levels if spec.hardware is hardware)
                new_levels.extend(_split_quota(hardware, total, low))
            shares.append((name, low, source))
        plan = replace(plan, levels=tuple(new_levels), shares=tuple(shares))
        plan = replace(plan, cells=_cells(plan.choice, plan.names, method))
        config.cache_tiers = level_plan_tiers(main_tiers, plan)
        if plan.has(HOST_HI):
            returns = ()
    if unquantized and plan.has(HOST_HI):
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
    config.cache_tiers = _apply_plan_routes(config.cache_tiers, plan, skipped=skipped)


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


def sparse_record_low_formats(
    facts: CacheLevelsFacts, record_format: str, fallback: object
) -> tuple:
    """Shared low-format declaration for sparse families with an FP8 record format on gpu.lo."""
    from tensorrt_llm.bindings import DataType

    offload = getattr(facts.sparse_attention_config, "enable_kv_cache_offload", False)
    if offload or getattr(facts.kv_cache_config, "dtype", None) == "fp8_ds_mla":
        return ()
    if facts.kv_dtype == DataType.BF16:
        return fallback(facts)
    if facts.kv_dtype != DataType.FP8:
        return ()
    problems = sparse_read_path_problems(facts.kv_cache_config, facts.attn_backend)
    return (
        LowFormat(record_format, True, "; ".join(problems) or None, RECORD_PROVIDER),
        LowFormat(COLD_PAGE_BLOB, provider=COLD_PAGE_BLOB_PROVIDER),
    )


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
    manager_cls = modeling_v2_manager_cls(getattr(model_config, "modeling_v2_target", None))
    if manager_cls is None:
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
