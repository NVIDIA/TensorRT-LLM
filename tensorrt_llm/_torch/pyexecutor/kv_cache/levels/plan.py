# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels of KV cache manager v2: the one start-up decision and the plan of the levels.

A cache level is one cache tier at one precision (``gpu.hi``, ``gpu.lo``, ``host.hi``, ``host.lo``, ``disk.hi``,
``disk.lo``); every block lives in exactly one of them. Two features of main run on them, with their own entry and
framework: the mixed-precision KV dtype (``kv_cache_config.dtype=mixed_nvfp4_<high>``; the manager moves the blocks
that leave its first N / last N window to ``gpu.lo``) and cold-page compression
(``kv_cache_compression_config.algorithm=quantization_for_cold_page``; ``levels.cold_page.ColdPage``).

``choose_levels`` decides once per executor whether and how a configured feature runs on the levels, from the
configuration and what the family's KV cache manager class declares (``cache_levels_low_formats``). The result,
``LevelChoice``, is kept on ``ModelConfig.cache_levels`` and handed to the manager, which plans its levels from it
(``build_cache_tiers``). This module imports nothing of the package at load time.
"""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

TIER_KEYS = ("gpu", "host", "disk")
GPU_HI, GPU_LO = "gpu.hi", "gpu.lo"
HOST_HI, HOST_LO = "host.hi", "host.lo"
DISK_LO = "disk.lo"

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
    """Resolve a Modeling V2 target's KV cache manager class when it declares a cache-levels reader."""
    manager_cls = getattr(target, MODELING_V2_MANAGER, None)
    if manager_cls is None:
        hooks = getattr(target, "runtime_hooks", None)
        manager_cls = getattr(hooks, "kv_cache_manager_cls", None)
    if isinstance(manager_cls, type) and vars(manager_cls).get(MODELING_V2_READER) in (
        "staging",
        "gather",
    ):
        return manager_cls
    return None


def _conflicts(llm_args: object, feature: str, builds_gpu_lo: bool, window: bool) -> List[str]:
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
    formats_fn = getattr(cls, "cache_levels_low_formats", None)
    formats = tuple(formats_fn(facts)) if callable(formats_fn) else ()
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
    reasons.extend(_conflicts(llm_args, feature, builds_gpu_lo, has_window))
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


# ---- direct CacheTierConfig builder ------------------------------------------------------------------------------


def _tier_key(tier_enum: object) -> str:
    s = str(tier_enum)
    if s.endswith("GPU_MEM"):
        return "gpu"
    if s.endswith("HOST_MEM"):
        return "host"
    if s.endswith("DISK"):
        return "disk"
    return s.lower()


def _share_left_by_gpu_hi(manager: object, tokens: int) -> Tuple[Optional[float], Optional[int]]:
    """Share of the GPU KV budget left after native GPU level 0 holds ``tokens`` tokens, plus padded block count."""
    quota = getattr(manager, "_cache_levels_gpu_quota", None)
    quota_for = getattr(manager, "_gpu_quota_for_max_tokens", None)
    if not quota or quota_for is None:
        return None, None
    per_block = max(1, int(manager.tokens_per_block))
    utilisation = float(
        getattr(manager._cache_levels_kv_cache_config, "max_util_for_resume", 1.0) or 1.0
    )
    padded = -(-(tokens + int(tokens * _GPU_HI_MARGIN)) // per_block) * per_block
    needed = int(quota_for(padded, utilisation)) + 4 * _POOL_GRANULE
    return max(0.0, 1.0 - needed / float(quota)), padded // per_block


def window_blocks(window: Tuple[int, int], tokens_per_block: int, rewind: int) -> int:
    """Blocks per request kept in native GPU level 0 (first N, last N + rewind, boundary + active block)."""
    first_n, last_n = window
    return (
        -(-int(first_n) // tokens_per_block)
        + -(-max(1, int(last_n) + rewind) // tokens_per_block)
        + 2
    )


def _mixed_gpu_share(manager: object, choice: LevelChoice) -> Tuple[float, Optional[int]]:
    """Default encoded GPU fraction under mixed precision."""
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
        f"Mixed-precision KV cache: default encoded GPU share {share:.4f} (native GPU holds {tokens} tokens, "
        f"{resident} request windows + {iterations}x{step} step tokens"
        + ("" if choice.chunked_prefill else f", >= longest request {longest}")
        + f"; left={left}). Override with kv_cache_config.cache_levels.{SHARE_FIELD.format('gpu')}."
    )
    return share, blocks if choice.low_format == "dsv4_records" else None


def _shares(
    manager: object, choice: LevelChoice, method: Optional[object]
) -> Tuple[Dict[str, Tuple[float, bool]], Optional[int]]:
    """Per storage tier key ('gpu'/'host'/'disk'): ``(encoded_fraction, is_explicit)`` and optional hot window cap."""
    written = getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
    given = {
        key: float(getattr(written, SHARE_FIELD.format(key)))
        for key in TIER_KEYS
        if written is not None and getattr(written, SHARE_FIELD.format(key), None) is not None
    }
    if not choice.gpu_lo and given.get("gpu"):
        raise ValueError(
            f"kv_cache_config.cache_levels.{SHARE_FIELD.format('gpu')}={given['gpu']:g} is set, "
            f"but {choice.configuration} builds no encoded GPU level."
        )
    method_shares: Dict[str, float] = {}
    if method is not None and hasattr(method, "level_shares"):
        for k, value in (method.level_shares(manager) or {}).items():
            method_shares[str(getattr(k, "value", k))] = float(value)
    if choice.feature == COLD_PAGE and "host" in given and "disk" not in given:
        method_shares["disk"] = given["host"]

    shares: Dict[str, Tuple[float, bool]] = {}
    hot_window_blocks: Optional[int] = None
    for idx, key in enumerate(TIER_KEYS):
        if key in given:
            value, explicit = given[key], True
        elif key in method_shares:
            value, explicit = method_shares[key], False
        elif key == "gpu":
            if not choice.gpu_lo:
                value, explicit = 0.0, False
            elif choice.feature == MIXED_DTYPE:
                value, hot_window_blocks = _mixed_gpu_share(manager, choice)
                explicit = False
            else:
                value, explicit = MIN_GPU_LO_SHARE, False
        else:
            value = 1.0 if choice.feature == COLD_PAGE else shares[TIER_KEYS[idx - 1]][0]
            explicit = False
        limit_ok = 0.0 <= value < 1.0 if key == "gpu" else 0.0 <= value <= 1.0
        if not limit_ok:
            raise ValueError(
                f"kv_cache_config.cache_levels.{SHARE_FIELD.format(key)}={value:g} is out of range"
            )
        shares[key] = (value, explicit)
    return shares, hot_window_blocks


def _split_tier_configs(
    cache_tiers: Sequence[object],
    shares: Mapping[str, Tuple[float, bool]],
    choice: LevelChoice,
    hot_window_blocks: Optional[int],
) -> list:
    """Split each input ``CacheTierConfig`` into native (codec_index=None) and encoded (codec_index=0) tiers."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import GpuCacheTierConfig, HostCacheTierConfig

    out = []
    for base in cache_tiers:
        key = _tier_key(base.tier)
        if key not in shares:
            continue
        total = int(base.quota)
        if total <= 0:
            continue
        low = int(round(total * shares[key][0]))
        high = total - low
        if key == "gpu" and choice.gpu_lo and low == 0:
            raise ValueError(
                f"{choice.configuration}: encoded GPU quota rounds to 0 bytes; raise "
                f"kv_cache_config.cache_levels.{SHARE_FIELD.format('gpu')}"
            )
        if high > 0:
            tier = copy(base)
            if isinstance(tier, HostCacheTierConfig) and tier.max_quota is not None:
                tier.max_quota = max(high, tier.max_quota * high // max(1, total))
            if key == "gpu" and hot_window_blocks is not None:
                tier.max_history_slots = int(hot_window_blocks)
            tier.quota = high
            tier.codec_index = None
            out.append(tier)
        if low > 0:
            if key == "gpu":
                tier = GpuCacheTierConfig(quota=low, codec_index=0)
            else:
                tier = copy(base)
                if isinstance(tier, HostCacheTierConfig) and tier.max_quota is not None:
                    tier.max_quota = max(low, tier.max_quota * low // max(1, total))
                tier.quota = low
                tier.codec_index = 0
            out.append(tier)
    return out


def _populate_routes(
    tiers: list,
    choice: LevelChoice,
    has_window: bool,
    extra_restore_to_0: Sequence[int] = (),
) -> list:
    """Populate ``evict / transfer / restore`` directly on ``tiers`` from the active feature policy."""
    n = len(tiers)
    keys = [_tier_key(t.tier) for t in tiers]
    enc = [t.codec_index is not None for t in tiers]

    gpu_lo = next((i for i in range(1, n) if keys[i] == "gpu" and enc[i]), None)
    host_hi = next((i for i in range(1, n) if keys[i] == "host" and not enc[i]), None)
    host_lo = next((i for i in range(1, n) if keys[i] == "host" and enc[i]), None)
    disk_lo = next((i for i in range(1, n) if keys[i] == "disk" and enc[i]), None)

    for s in range(n):
        evict = (
            [next(d for d in range(s + 1, n) if enc[d] == enc[s])]
            if any(enc[d] == enc[s] for d in range(s + 1, n))
            else []
        )
        restore: List[int] = []
        transfer: List[int] = []
        for d in range(s):
            if d == 0 and not enc[s]:
                restore.append(0)
            elif enc[s] == enc[d]:
                if keys[d] == "gpu" and enc[d]:
                    restore.insert(0, d)
                elif keys[s] != "gpu" and keys[d] != "gpu":
                    transfer.append(d)
        tiers[s].evict = evict
        tiers[s].transfer = transfer
        tiers[s].restore = restore

    high_below = [i for i in range(1, n) if not enc[i]]
    if choice.feature == MIXED_DTYPE:
        if gpu_lo is not None:
            low_below_gpu = any(enc[i] and keys[i] != "gpu" for i in range(1, n))
            tiers[0].transfer = [gpu_lo]
            if low_below_gpu and not high_below:
                tiers[0].evict = [gpu_lo]
    elif choice.gpu_lo:
        ev = []
        if gpu_lo is not None:
            ev.append(gpu_lo)
        if host_hi is not None:
            ev.append(host_hi)
        tiers[0].evict = ev
    else:
        if high_below and not has_window:
            names_hi = [f"{keys[i]}.hi" for i in high_below]
            raise ValueError(
                f"{choice.configuration} builds native tier(s) {names_hi} below the GPU "
                f"({SHARE_FIELD.format('host')} / {SHARE_FIELD.format('disk')} < 1), which require a "
                "first-N / last-N window; configure a window or leave those fractions unset."
            )
        ev = []
        if host_lo is not None:
            ev.append(host_lo)
        if has_window and host_hi is not None:
            ev.append(host_hi)
        tiers[0].evict = ev
        for idx in (host_lo, disk_lo):
            if idx is not None:
                tiers[idx].restore = [0]

    for idx in extra_restore_to_0:
        if 0 < idx < n and 0 not in tiers[idx].restore:
            tiers[idx].restore = [*tiers[idx].restore, 0]

    for dst in range(1, n):
        if enc[dst] and not any(
            dst in tiers[src].evict or dst in tiers[src].transfer for src in range(n) if src != dst
        ):
            raise ValueError(
                f"{choice.configuration}: cache level {dst} ({keys[dst]}.lo) has no incoming "
                "evict or transfer route; check host/disk low_precision_fraction settings"
            )
    return tiers


def build_cache_tiers(
    manager: object,
    choice: LevelChoice,
    cache_tiers: Sequence[object],
    method: Optional[object] = None,
) -> list:
    """Build declarative ``CacheTierConfig`` list directly from ``cache_tiers`` and ``choice``."""
    shares, hot_window_blocks = _shares(manager, choice, method)
    manager._cache_levels_shares = shares
    manager._cache_levels_hot_window_blocks = hot_window_blocks
    tiers = _split_tier_configs(cache_tiers, shares, choice, hot_window_blocks)
    return _populate_routes(tiers, choice, bool(getattr(method, "has_window", False)))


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
    """Index of the first read-in-place encoded GPU level on ``native``, or None."""
    levels = native_levels(native)
    if not levels:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    tiers = list(getattr(native, "cache_tier_list", ()) or ())
    for idx in range(1, min(len(levels), len(tiers))):
        if (
            tiers[idx] == CacheTier.GPU_MEM
            and getattr(levels[idx], "codec_index", None) is not None
            and getattr(levels[idx], "read_in_place", True)
        ):
            return idx
    return None


def holds_layer_group(native: object, level: int, layer_group: int) -> bool:
    """Whether ``layer_group`` allocates slots at ``level`` (not listed in ``skip_groups``)."""
    levels = native_levels(native)
    if not levels or level < 0 or level >= len(levels):
        return True
    return int(layer_group) not in getattr(levels[level], "skip_groups", ())


def read_in_place_layer_groups(native: object) -> frozenset:
    """Layer groups read in place at any encoded GPU level of ``native``."""
    if first_read_in_place_level(native) is None:
        return frozenset()
    from tensorrt_llm.runtime.kv_cache_manager_v2 import plan_layer_groups

    return frozenset(
        g for g, info in enumerate(plan_layer_groups(native.init_config)) if info.read_in_place
    )


# ---- layer-group skip resolution directly on CacheTierConfig -----------------------------------------------------


def _eviction_chain(tiers: Sequence[object], start: int) -> List[int]:
    chain: List[int] = []
    cur = tiers[start].evict[0] if tiers[start].evict else None
    while cur is not None and cur not in chain:
        chain.append(int(cur))
        cur = tiers[cur].evict[0] if tiers[cur].evict else None
    return chain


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


def plan_layer_group_skips(manager: object, config: object, main_tiers: Sequence[object]) -> None:
    """Populate ``skip_groups``, unread-group restore routes, and native host split on ``config.cache_tiers``."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import plan_layer_groups

    choice = manager._cache_levels_choice
    method = manager._level_method
    has_window = bool(getattr(method, "has_window", False))
    group_layouts = plan_layer_groups(config)
    tiers = list(config.cache_tiers)
    gpu_lo = next(
        (
            i
            for i in range(1, len(tiers))
            if _tier_key(tiers[i].tier) == "gpu" and tiers[i].codec_index is not None
        ),
        None,
    )
    unread: List[int] = []
    skipped: Optional[List[List[int]]] = None

    if gpu_lo is not None:
        read = [bool(info.read_in_place) for info in group_layouts]
        skip = [g for g, is_read in enumerate(read) if not is_read]
        if skip and any(read):
            chain = _eviction_chain(tiers, 0)
            if gpu_lo in chain and chain[-1] == gpu_lo:
                logger.warning(
                    f"Cache levels: layer group(s) {skip} are not read in place at level {gpu_lo} but retain slots "
                    "there because no host/disk tier exists below it."
                )
            else:
                unread = skip
                skipped = [[] for _ in tiers]
                skipped[gpu_lo] = list(skip)
                for below, t in enumerate(tiers):
                    if below and _tier_key(t.tier) != "gpu" and below not in chain:
                        skipped[below] = list(skip)
    elif has_window:
        ordinary = set(_eviction_chain(tiers, 0))
        marked_only = set()
        for t in tiers:
            for dst in t.evict[1:]:
                marked_only.update(
                    lv for lv in (int(dst), *_eviction_chain(tiers, int(dst))) if lv not in ordinary
                )
        full = [g for g, info in enumerate(group_layouts) if info.full_history]
        pools = [int(info.native_pool_group) for info in group_layouts]
        kept = {pools[g] for g in full}
        cand = [[] for _ in tiers]
        for lv in sorted(marked_only):
            if tiers[lv].codec_index is None:
                cand[lv] = [g for g in range(len(pools)) if g not in full and pools[g] not in kept]
        if any(cand):
            skipped = cand

    if skipped is None:
        return

    count = len(group_layouts)
    unquantized = bool(unread) and choice.feature == COLD_PAGE and (choice.gpu_lo or has_window)
    extra_restore: List[int] = []
    if unread and gpu_lo is not None and tiers[0].evict and tiers[0].evict[0] == gpu_lo:
        has_native_alt = any(tiers[d].codec_index is None for d in tiers[0].evict[1:])
        if not has_native_alt:
            extra_restore = [
                i
                for i in range(1, len(tiers))
                if tiers[i].codec_index is not None
                and _tier_key(tiers[i].tier) != "gpu"
                and 0 not in tiers[i].restore
            ]

    written = getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
    pinned = getattr(written, SHARE_FIELD.format("host"), None) is not None
    share = (
        _unread_host_share(manager, group_layouts, unread) if unquantized and not pinned else None
    )
    if share and getattr(method, "cold_page_v2", False):
        new_shares = dict(manager._cache_levels_shares)
        for key in ("host", "disk"):
            val, explicit = new_shares[key]
            if not explicit:
                new_shares[key] = (val * (1.0 - share), False)
        manager._cache_levels_shares = new_shares
        tiers = _split_tier_configs(
            main_tiers, new_shares, choice, manager._cache_levels_hot_window_blocks
        )
        tiers = _populate_routes(tiers, choice, has_window)
        if any(_tier_key(t.tier) == "host" and t.codec_index is None for t in tiers):
            extra_restore = []

    has_host_hi = any(_tier_key(t.tier) == "host" and t.codec_index is None for t in tiers)
    if unquantized and has_host_hi:
        keep_read_high = bool(getattr(manager, "_has_recurrent_state", False))
        read_groups = [g for g in range(count) if g not in unread]
        skipped = [
            list(unread)
            if lv and t.codec_index is not None
            else (read_groups if lv and _tier_key(t.tier) != "gpu" and not keep_read_high else [])
            for lv, t in enumerate(tiers)
        ]

    if extra_restore:
        tiers = _populate_routes(tiers, choice, has_window, extra_restore_to_0=extra_restore)
    for lv, t in enumerate(tiers):
        t.skip_groups = list(skipped[lv]) if lv < len(skipped) else []
    config.cache_tiers = tiers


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
