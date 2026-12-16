# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start-up selection and declarative CacheTierConfig builder for multi-level KV cache."""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

TIER_KEYS = ("gpu", "host", "disk")
GPU_LO = "gpu.lo"
HOST_HI = "host.hi"

MIXED_DTYPE = "mixed_dtype"
COLD_PAGE = "cold_page"
COLD_PAGE_ALGORITHM = "quantization_for_cold_page"
COLD_PAGE_BLOB = "cold_page_blob"
NVFP4_ROWS = "nvfp4_rows"
RECORD_PROVIDER = "CacheLevelsRecordCodecProvider"
NVFP4_ROWS_PROVIDER = "CacheLevelsRowCodecProvider"
COLD_PAGE_BLOB_PROVIDER = "ColdPageQuantizationCompression"
SPARSE_FAMILIES = ("dsa", "deepseek_v4")
SHORT_SEQ_MHA_ENV = "TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD"
MODELING_V2_MANAGER = "cache_levels_kv_cache_manager_cls"
MODELING_V2_READER = "cache_levels_modeling_v2_reader"
MIN_GPU_LO_SHARE = 0.1
LOW_PAGE_PER_HIGH_PAGE = 0.5
_GPU_HI_MARGIN = 0.02
_POOL_GRANULE = 2 << 20
SHARE_FIELD = "{}_low_precision_fraction"


@dataclass(frozen=True)
class LowFormat:
    name: str
    readable_on_gpu: bool = False
    unsupported_reason: Optional[str] = None
    provider: str = ""


@dataclass(frozen=True)
class CacheLevelsFacts:
    kv_cache_config: Optional[object] = None
    kv_dtype: Optional[object] = None
    attn_backend: Optional[str] = None
    attn_backend_cls: Optional[str] = None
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
    feature: str
    gpu_lo: bool
    low_format: Optional[str]
    configuration: str
    manager_cls: Optional[type] = None
    keeps_mains_code: bool = False
    reasons: Tuple[str, ...] = ()
    window: Optional[Tuple[int, int]] = None
    chunked_prefill: bool = False

    @property
    def runs(self) -> bool:
        return not self.keeps_mains_code

    @property
    def mode(self) -> str:
        if self.feature == MIXED_DTYPE:
            return "first_last_n"
        return "no_requant_cold_page" if self.gpu_lo else "cold_page"

    def describe(self) -> str:
        if self.runs:
            return (
                f"{self.configuration} runs on cache levels ({self.mode}, format={self.low_format})"
            )
        return f"{self.configuration} falls back to default path: " + "; ".join(self.reasons)


def _cold_page_config(llm_args: object) -> Optional[object]:
    cfg = getattr(llm_args, "kv_cache_compression_config", None)
    return cfg if getattr(cfg, "algorithm", None) == COLD_PAGE_ALGORITHM else None


def configured_feature(llm_args: object) -> Optional[str]:
    if getattr(getattr(llm_args, "kv_cache_config", None), "mixed_precision_kv", None) is not None:
        return MIXED_DTYPE
    return COLD_PAGE if _cold_page_config(llm_args) is not None else None


def _sparse_algorithm(llm_args: object, model_config: Optional[object]) -> Optional[str]:
    sparse = getattr(model_config, "sparse_attention_config", None) or getattr(
        llm_args, "sparse_attention_config", None
    )
    return getattr(sparse, "algorithm", None)


def decides_before_load(llm_args: object, model_config: Optional[object]) -> bool:
    return configured_feature(llm_args) == MIXED_DTYPE and (
        _sparse_algorithm(llm_args, model_config) in SPARSE_FAMILIES
    )


def modeling_v2_manager_cls(target: Optional[object]) -> Optional[type]:
    """Resolve a Modeling V2 target's KV cache manager class when it declares a cache-levels reader."""
    if target is None:
        return None
    cls = getattr(target, MODELING_V2_MANAGER, None)
    if cls is None:
        cls = getattr(getattr(target, "runtime_hooks", None), "kv_cache_manager_cls", None)
    if isinstance(cls, type) and vars(cls).get(MODELING_V2_READER) in ("staging", "gather"):
        return cls
    return None


def _conflicts(llm_args: object, feature: str, builds_gpu_lo: bool, window: bool) -> List[str]:
    kv = llm_args.kv_cache_config
    reasons: List[str] = []
    if getattr(kv, "use_kv_cache_manager_v2", True) is not True:
        reasons.append("V1 KV cache manager has no cache levels")
    beam = int(getattr(llm_args, "max_beam_width", 1) or 1)
    if beam > 1 and (builds_gpu_lo or window):
        reasons.append(f"beam search (max_beam_width={beam})")
    if builds_gpu_lo and getattr(llm_args, "enable_locality_domains", False):
        reasons.append("locality domains")
    if getattr(llm_args, "kv_connector_config", None) is not None:
        reasons.append("KV connector")
    if getattr(
        getattr(llm_args, "sparse_attention_config", None), "enable_kv_cache_offload", False
    ):
        reasons.append("sparse KV cache offload")
    if int(getattr(llm_args, "context_parallel_size", 1) or 1) > 1:
        reasons.append("context parallelism")
    if getattr(kv, "enable_kv_pool_rebalance", False):
        reasons.append("enable_kv_pool_rebalance")
    remote = getattr(kv, "remote_cache_config", None)
    if remote is not None and getattr(remote, "level", None) is not None:
        reasons.append("remote_cache_config.level")
    if feature == COLD_PAGE and getattr(kv, "host_cache_size", None) == 0:
        reasons.append("host_cache_size is 0")
    return reasons


def choose_levels(
    llm_args: object,
    model_config: Optional[object],
    manager_cls: type,
    facts: CacheLevelsFacts,
) -> Optional[LevelChoice]:
    feature = configured_feature(llm_args)
    if feature is None:
        return None
    kv = llm_args.kv_cache_config
    target = getattr(model_config, "modeling_v2_target", None)
    named = modeling_v2_manager_cls(target)
    cls = named if named is not None else manager_cls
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
    reasons: List[str] = []
    window = None
    if feature == MIXED_DTYPE:
        mixed = kv.mixed_precision_kv
        window = (int(mixed.first_n), int(mixed.last_n))
        configuration = f"kv_cache_config.dtype={getattr(kv, 'dtype', None)!r}"
        builds_gpu_lo, has_window = True, False
        if getattr(kv, "pool_ratio", None) is not None:
            reasons.append("kv_cache_config.pool_ratio is set")
        if getattr(kv, "mixed_precision_reuse", "default") != "default":
            reasons.append(f"mixed_precision_reuse={kv.mixed_precision_reuse!r}")
        if _sparse_algorithm(llm_args, model_config) in SPARSE_FAMILIES and mixed.high != "fp8":
            reasons.append(f"sparse record formats require FP8 native KV, got {mixed.high}")
        low_format = None if readable is None else readable.name
    else:
        cold = _cold_page_config(llm_args)
        configuration = f"kv_cache_compression_config.algorithm={COLD_PAGE_ALGORITHM!r}"
        builds_gpu_lo = bool(getattr(cold, "cold_page_v2", False))
        has_window = getattr(cold, "mixed_precision_high_window", None) is not None
        quant = getattr(getattr(model_config, "quant_config", None), "kv_cache_quant_algo", None)
        if quant is not None and str(getattr(quant, "value", quant)).upper() == "NVFP4":
            reasons.append("KV cache is already NVFP4")
        if builds_gpu_lo:
            low_format = None if readable is None else readable.name
        else:
            blob = next((f for f in formats if f.name == COLD_PAGE_BLOB), None)
            low_format = COLD_PAGE_BLOB
            if blob is None or blob.unsupported_reason is not None:
                reasons.append(
                    f"{cls.__name__} has no {COLD_PAGE_BLOB}: {getattr(blob, 'unsupported_reason', 'undeclared')}"
                )
    if builds_gpu_lo and target is not None and named is None:
        reasons.append(
            f"Modeling V2 target {getattr(target, '__name__', target)} declares no {MODELING_V2_READER} reader"
        )
    if builds_gpu_lo and readable is None:
        reasons.append(
            "encoded GPU read unsupported: "
            + ("; ".join(gpu_lo_problems) or f"{cls.__name__} declares no GPU-readable format")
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
    from tensorrt_llm._utils import get_sm_version

    problems: List[str] = []
    if attn_backend is not None and str(attn_backend).upper() != "TRTLLM":
        problems.append(f"attn_backend={attn_backend!r} (only TRTLLM reads encoded GPU level)")
    if get_sm_version() < 100:
        problems.append("SM < 100 (FlashMLA reads level 0 only)")
    if getattr(kv_cache_config, "dtype", None) == "fp8_ds_mla":
        problems.append("dtype='fp8_ds_mla' uses FlashInfer level-0 reader")
    try:
        short_seq = int(os.environ.get(SHORT_SEQ_MHA_ENV, "0") or "0")
    except ValueError:
        short_seq = 1
    if short_seq > 0:
        problems.append(f"{SHORT_SEQ_MHA_ENV} > 0")
    return problems


def log_choice(choice: Optional[LevelChoice]) -> None:
    if choice is not None:
        logger.info(f"Cache levels: {choice.describe()}")


def _tier_key(tier_enum: object) -> str:
    s = str(tier_enum)
    return (
        "gpu"
        if s.endswith("GPU_MEM")
        else ("host" if s.endswith("HOST_MEM") else ("disk" if s.endswith("DISK") else s.lower()))
    )


def window_blocks(window: Tuple[int, int], tokens_per_block: int, rewind: int) -> int:
    return (
        -(-int(window[0]) // tokens_per_block)
        + -(-max(1, int(window[1]) + rewind) // tokens_per_block)
        + 2
    )


def _mixed_gpu_share(manager: object, choice: LevelChoice) -> Tuple[float, Optional[int]]:
    per_block = max(1, int(manager.tokens_per_block))
    rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
    extra = int(getattr(manager, "_kv_alloc_extra_tokens", 0) or 0)
    resident = int(manager._get_generation_request_capacity())
    iterations = 1 if getattr(manager, "_disable_overlap_scheduler", False) else 2
    step = -(-int(manager.max_num_tokens) // per_block) * per_block
    tokens = (
        resident * window_blocks(choice.window, per_block, rewind) * per_block + iterations * step
    )
    if not choice.chunked_prefill:
        tokens = max(tokens, int(getattr(manager, "max_seq_len", 0) or 0) + extra + 2 * per_block)
    quota = getattr(manager, "_cache_levels_gpu_quota", None)
    quota_for = getattr(manager, "_gpu_quota_for_max_tokens", None)
    left, blocks = None, None
    if quota and quota_for is not None:
        util = float(
            getattr(manager._cache_levels_kv_cache_config, "max_util_for_resume", 1.0) or 1.0
        )
        padded = -(-(tokens + int(tokens * _GPU_HI_MARGIN)) // per_block) * per_block
        needed = int(quota_for(padded, util)) + 4 * _POOL_GRANULE
        left, blocks = max(0.0, 1.0 - needed / float(quota)), padded // per_block
    share = 0.7 if left is None else max(MIN_GPU_LO_SHARE, left)
    logger.info(
        f"Mixed-precision KV: default encoded GPU share={share:.4f} (native_tokens={tokens}, left={left})"
    )
    return share, blocks if choice.low_format == "dsv4_records" else None


def _shares(
    manager: object, choice: LevelChoice, method: Optional[object]
) -> Tuple[Dict[str, Tuple[float, bool]], Optional[int]]:
    written = getattr(manager._cache_levels_kv_cache_config, "cache_levels", None)
    given = {
        k: float(getattr(written, SHARE_FIELD.format(k)))
        for k in TIER_KEYS
        if written is not None and getattr(written, SHARE_FIELD.format(k), None) is not None
    }
    if not choice.gpu_lo and given.get("gpu"):
        raise ValueError(
            f"{SHARE_FIELD.format('gpu')}={given['gpu']:g} requires an encoded GPU level"
        )
    method_shares = (
        {
            str(getattr(k, "value", k)): float(v)
            for k, v in (method.level_shares(manager) or {}).items()
        }
        if method is not None and hasattr(method, "level_shares")
        else {}
    )
    if choice.feature == COLD_PAGE and "host" in given and "disk" not in given:
        method_shares["disk"] = given["host"]
    shares: Dict[str, Tuple[float, bool]] = {}
    hot_window_blocks: Optional[int] = None
    for idx, key in enumerate(TIER_KEYS):
        if key in given:
            val, explicit = given[key], True
        elif key in method_shares:
            val, explicit = method_shares[key], False
        elif key == "gpu":
            if not choice.gpu_lo:
                val, explicit = 0.0, False
            elif choice.feature == MIXED_DTYPE:
                val, hot_window_blocks = _mixed_gpu_share(manager, choice)
                explicit = False
            else:
                val, explicit = MIN_GPU_LO_SHARE, False
        else:
            val = 1.0 if choice.feature == COLD_PAGE else shares[TIER_KEYS[idx - 1]][0]
            explicit = False
        if not (0.0 <= val < 1.0 if key == "gpu" else 0.0 <= val <= 1.0):
            raise ValueError(f"{SHARE_FIELD.format(key)}={val:g} is out of range")
        shares[key] = (val, explicit)
    return shares, hot_window_blocks


def _split_tier_configs(
    cache_tiers: Sequence[object],
    shares: Mapping[str, Tuple[float, bool]],
    choice: LevelChoice,
    hot_window_blocks: Optional[int],
) -> list:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import GpuCacheTierConfig, HostCacheTierConfig

    out = []
    for base in cache_tiers:
        key = _tier_key(base.tier)
        total = int(base.quota)
        if key not in shares or total <= 0:
            continue
        low = int(round(total * shares[key][0]))
        high = total - low
        if key == "gpu" and high == 0:
            raise ValueError(f"{choice.configuration}: native GPU quota rounds to 0 bytes")
        if key == "gpu" and choice.gpu_lo and low == 0:
            raise ValueError(f"{choice.configuration}: encoded GPU quota rounds to 0 bytes")
        if high > 0:
            t = copy(base)
            if isinstance(t, HostCacheTierConfig) and t.max_quota is not None:
                t.max_quota = max(high, t.max_quota * high // max(1, total))
            if key == "gpu" and hot_window_blocks is not None:
                t.max_history_slots = int(hot_window_blocks)
            t.quota, t.codec_index = high, None
            out.append(t)
        if low > 0:
            if key == "gpu":
                out.append(GpuCacheTierConfig(quota=low, codec_index=0))
            else:
                t = copy(base)
                if isinstance(t, HostCacheTierConfig) and t.max_quota is not None:
                    t.max_quota = max(low, t.max_quota * low // max(1, total))
                t.quota, t.codec_index = low, 0
                out.append(t)
    return out


def _populate_routes(
    tiers: list,
    choice: LevelChoice,
    has_window: bool,
    extra_restore_to_0: Sequence[int] = (),
) -> list:
    n = len(tiers)
    keys = [_tier_key(t.tier) for t in tiers]
    enc = [t.codec_index is not None for t in tiers]
    gpu_lo = next((i for i in range(1, n) if keys[i] == "gpu" and enc[i]), None)
    host_hi = next((i for i in range(1, n) if keys[i] == "host" and not enc[i]), None)
    host_lo = next((i for i in range(1, n) if keys[i] == "host" and enc[i]), None)
    disk_lo = next((i for i in range(1, n) if keys[i] == "disk" and enc[i]), None)

    for s in range(n):
        tiers[s].evict = (
            [next(d for d in range(s + 1, n) if enc[d] == enc[s])]
            if any(enc[d] == enc[s] for d in range(s + 1, n))
            else []
        )
        restore, transfer = [], []
        for d in range(s):
            if d == 0 and not enc[s]:
                restore.append(0)
            elif enc[s] == enc[d]:
                if keys[d] == "gpu" and enc[d]:
                    restore.insert(0, d)
                elif keys[s] != "gpu" and keys[d] != "gpu":
                    transfer.append(d)
        tiers[s].restore, tiers[s].transfer = restore, transfer

    high_below = [i for i in range(1, n) if not enc[i]]
    if choice.feature == MIXED_DTYPE:
        if gpu_lo is not None:
            tiers[0].transfer = [gpu_lo]
            if any(enc[i] and keys[i] != "gpu" for i in range(1, n)) and not high_below:
                tiers[0].evict = [gpu_lo]
    elif choice.gpu_lo:
        tiers[0].evict = [i for i in (gpu_lo, host_hi) if i is not None]
    else:
        if high_below and not has_window:
            raise ValueError(
                f"{choice.configuration}: native host/disk tiers require a first-N/last-N window"
            )
        tiers[0].evict = [i for i in (host_lo, host_hi if has_window else None) if i is not None]
        for idx in (host_lo, disk_lo):
            if idx is not None:
                tiers[idx].restore = [0]

    for idx in extra_restore_to_0:
        if 0 < idx < n and 0 not in tiers[idx].restore:
            tiers[idx].restore = [*tiers[idx].restore, 0]

    for dst in range(1, n):
        if not any(
            dst in tiers[src].evict or dst in tiers[src].transfer for src in range(n) if src != dst
        ):
            suffix = "lo" if enc[dst] else "hi"
            raise ValueError(
                f"{choice.configuration}: cache level {dst} ({keys[dst]}.{suffix}) has no incoming route"
            )
    return tiers


def build_cache_tiers(
    manager: object,
    choice: LevelChoice,
    cache_tiers: Sequence[object],
    method: Optional[object] = None,
) -> list:
    shares, hot_window_blocks = _shares(manager, choice, method)
    manager._cache_levels_shares = shares
    manager._cache_levels_hot_window_blocks = hot_window_blocks
    tiers = _split_tier_configs(cache_tiers, shares, choice, hot_window_blocks)
    return _populate_routes(tiers, choice, bool(getattr(method, "has_window", False)))


def native_levels(native: object) -> list:
    cfg = getattr(native, "init_config", None)
    tiers = list(getattr(cfg, "cache_tiers", ()) or ()) if cfg is not None else []
    for t in tiers:
        if str(getattr(t, "tier", "")).endswith("REMOTE"):
            continue
        tr = getattr(t, "transfer", ())
        if (
            getattr(t, "codec_index", None) is not None
            or bool(getattr(t, "evict", ()))
            or (isinstance(tr, (list, tuple)) and bool(tr))
            or bool(getattr(t, "restore", ()))
            or bool(getattr(t, "skip_groups", ()))
        ):
            return tiers
    return []


def has_explicit_levels(native: object) -> bool:
    return bool(native_levels(native))


def first_read_in_place_level(native: object) -> Optional[int]:
    levels = native_levels(native)
    if not levels:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    tiers = list(getattr(native, "cache_tier_list", ()) or ())
    return next(
        (
            i
            for i in range(1, min(len(levels), len(tiers)))
            if tiers[i] == CacheTier.GPU_MEM
            and getattr(levels[i], "codec_index", None) is not None
            and getattr(levels[i], "read_in_place", True)
        ),
        None,
    )


def holds_layer_group(native: object, level: int, layer_group: int) -> bool:
    levels = native_levels(native)
    return not (
        0 <= level < len(levels) and int(layer_group) in getattr(levels[level], "skip_groups", ())
    )


def read_in_place_layer_groups(native: object) -> frozenset:
    if first_read_in_place_level(native) is None:
        return frozenset()
    from tensorrt_llm.runtime.kv_cache_manager_v2 import plan_layer_groups

    return frozenset(
        g for g, info in enumerate(plan_layer_groups(native.init_config)) if info.read_in_place
    )


def _eviction_chain(tiers: Sequence[object], start: int) -> List[int]:
    chain: List[int] = []
    cur = tiers[start].evict[0] if tiers[start].evict else None
    while cur is not None and cur not in chain:
        chain.append(int(cur))
        cur = tiers[cur].evict[0] if tiers[cur].evict else None
    return chain


def plan_layer_group_skips(manager: object, config: object, main_tiers: Sequence[object]) -> None:
    """Populate ``skip_groups``, unread-group restore routes, and native host split on ``config.cache_tiers``."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import plan_layer_groups

    choice, method = manager._cache_levels_choice, manager._level_method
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
        skip = [g for g, r in enumerate(read) if not r]
        if skip and any(read):
            chain = _eviction_chain(tiers, 0)
            if gpu_lo in chain and chain[-1] == gpu_lo:
                logger.warning(
                    f"Cache levels: groups {skip} keep slots at level {gpu_lo} (no host/disk below)"
                )
            else:
                unread = skip
                skipped = [
                    list(skip)
                    if (i == gpu_lo or (i > 0 and _tier_key(t.tier) != "gpu" and i not in chain))
                    else []
                    for i, t in enumerate(tiers)
                ]
    elif has_window:
        ordinary = set(_eviction_chain(tiers, 0))
        marked = {
            lv
            for t in tiers
            for d in t.evict[1:]
            for lv in (int(d), *_eviction_chain(tiers, int(d)))
            if lv not in ordinary
        }
        full = [g for g, info in enumerate(group_layouts) if info.full_history]
        pools = [int(info.native_pool_group) for info in group_layouts]
        kept = {pools[g] for g in full}
        cand = [
            [g for g in range(len(pools)) if g not in full and pools[g] not in kept]
            if (lv in marked and tiers[lv].codec_index is None)
            else []
            for lv in range(len(tiers))
        ]
        if any(cand):
            skipped = cand

    if skipped is None:
        return

    count = len(group_layouts)
    unquantized = bool(unread) and choice.feature == COLD_PAGE and (choice.gpu_lo or has_window)
    extra_restore = (
        [
            i
            for i in range(1, len(tiers))
            if tiers[i].codec_index is not None
            and _tier_key(tiers[i].tier) != "gpu"
            and 0 not in tiers[i].restore
        ]
        if (
            unread
            and gpu_lo is not None
            and tiers[0].evict
            and tiers[0].evict[0] == gpu_lo
            and not any(tiers[d].codec_index is None for d in tiers[0].evict[1:])
        )
        else []
    )
    pinned = (
        getattr(
            getattr(manager._cache_levels_kv_cache_config, "cache_levels", None),
            SHARE_FIELD.format("host"),
            None,
        )
        is not None
    )
    if unquantized and not pinned and getattr(method, "cold_page_v2", False):
        typical = int(method._typical_request(manager)[0]) if method is not None else 0
        blocks = max(1, -(-typical // max(1, int(manager.tokens_per_block))))
        weights = [
            (blocks if info.full_history else 1) * int(info.native_page_bytes)
            for info in group_layouts
        ]
        hi_w = sum(weights[g] for g in unread)
        lo_w = LOW_PAGE_PER_HIGH_PAGE * sum(w for g, w in enumerate(weights) if g not in unread)
        share = hi_w / (hi_w + lo_w) if hi_w + lo_w > 0 else None
        if share:
            new_shares = {
                k: (v * (1.0 - share), False) if (k != "gpu" and not exp) else (v, exp)
                for k, (v, exp) in manager._cache_levels_shares.items()
            }
            manager._cache_levels_shares = new_shares
            tiers = _populate_routes(
                _split_tier_configs(
                    main_tiers, new_shares, choice, manager._cache_levels_hot_window_blocks
                ),
                choice,
                has_window,
            )
            if any(_tier_key(t.tier) == "host" and t.codec_index is None for t in tiers):
                extra_restore = []

    if unquantized and any(_tier_key(t.tier) == "host" and t.codec_index is None for t in tiers):
        keep_read_high = bool(getattr(manager, "_has_recurrent_state", False))
        read_groups = [g for g in range(count) if g not in unread]
        skipped = [
            list(unread)
            if (lv and t.codec_index is not None)
            else (read_groups if (lv and _tier_key(t.tier) != "gpu" and not keep_read_high) else [])
            for lv, t in enumerate(tiers)
        ]

    if extra_restore:
        tiers = _populate_routes(tiers, choice, has_window, extra_restore_to_0=extra_restore)
    for lv, t in enumerate(tiers):
        t.skip_groups = list(skipped[lv]) if lv < len(skipped) else []
    config.cache_tiers = tiers


def cold_page_blob_problem(facts: CacheLevelsFacts) -> Optional[str]:
    from tensorrt_llm._utils import is_sm_100f
    from tensorrt_llm.bindings import DataType

    if facts.kv_dtype == DataType.NVFP4:
        return "level 0 is already NVFP4"
    if facts.kv_dtype not in (DataType.HALF, DataType.BF16, DataType.FP8):
        return f"unsupported KV dtype {facts.kv_dtype}"
    if not is_sm_100f():
        return "requires SM100-family GPU"
    if facts.cp_helix:
        return "HELIX CP unsupported"
    comp = facts.compression_config
    if comp is not None and getattr(comp, "algorithm", None) != COLD_PAGE_ALGORITHM:
        return f"compression algorithm={getattr(comp, 'algorithm', None)!r}"
    if facts.spec_config is not None:
        mode = facts.spec_config.spec_dec_mode
        if not (mode.is_mtp_eagle_one_model() or mode.is_eagle3_one_model()):
            return f"unsupported speculative mode {mode.name}"
    return None


def nvfp4_rows_problem(facts: CacheLevelsFacts) -> Optional[str]:
    from tensorrt_llm.bindings import DataType

    return (
        None
        if facts.kv_dtype in (DataType.HALF, DataType.BF16, DataType.FP8)
        else f"unsupported KV dtype {facts.kv_dtype}"
    )


def sparse_record_low_formats(
    facts: CacheLevelsFacts, record_format: str, fallback: object
) -> tuple:
    from tensorrt_llm.bindings import DataType

    if (
        getattr(facts.sparse_attention_config, "enable_kv_cache_offload", False)
        or getattr(facts.kv_cache_config, "dtype", None) == "fp8_ds_mla"
    ):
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

        cfg = (
            compression_config
            if getattr(compression_config, "algorithm", None) == COLD_PAGE_ALGORITHM
            else ColdPageQuantizationCompressionConfig()
        )
        provider = create_kv_cache_compression_manager(
            cfg, model_engine=model_engine, kv_cache_config=kv_cache_config
        )
        if provider is None:
            raise RuntimeError(f"Cold-page codec declined {manager_cls.__name__}")
        return provider
    raise ValueError(f"{manager_cls.__name__} has no codec for format {low_format!r}")


def choose_before_load(llm_args: object, model_config: object) -> LevelChoice:
    from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
    from tensorrt_llm._utils import get_sm_version, str_dtype_to_binding

    kv = llm_args.kv_cache_config
    facts = CacheLevelsFacts(
        kv_cache_config=kv,
        kv_dtype=str_dtype_to_binding(str(kv.mixed_precision_kv.high)),
        attn_backend=getattr(llm_args, "attn_backend", None),
        sm_version=get_sm_version(),
        modeling_v2_target=getattr(model_config, "modeling_v2_target", None) is not None,
        sparse_attention_config=getattr(model_config, "sparse_attention_config", None),
        max_beam_width=int(getattr(llm_args, "max_beam_width", 1) or 1),
    )
    target = getattr(model_config, "modeling_v2_target", None)
    manager_cls = modeling_v2_manager_cls(target) or get_kv_cache_manager_cls(model_config, kv)
    return choose_levels(llm_args, model_config, manager_cls, facts)


def loader_kv_dtype(llm_args: object, model_config: object) -> str:
    dtype = llm_args.kv_cache_config.dtype
    if not decides_before_load(llm_args, model_config):
        return dtype
    choice = choose_before_load(llm_args, model_config)
    model_config.cache_levels = choice
    return str(llm_args.kv_cache_config.mixed_precision_kv.high) if choice.runs else dtype
