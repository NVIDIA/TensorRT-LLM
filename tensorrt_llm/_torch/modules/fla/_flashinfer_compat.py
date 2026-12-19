# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Centralized compatibility adapter for FlashInfer GDN symbols.

Isolates all FlashInfer GDN imports and internal/private symbol probes in one
module so FlashInfer upgrades only require changes here. Each shortcut verifies
availability explicitly and degrades cleanly to a public API or Triton fallback.

Tracked internal/private FlashInfer dependencies:
  * Prefill direct launcher:
      ``flashinfer.gdn_kernels.blackwell.gdn_prefill.chunk_gated_delta_rule_sm100``
      Fallback: public ``flashinfer.chunk_gated_delta_rule``, else Triton FLA.
  * Decode T=1 wide-vector fast path and compile-cache shortcut:
      ``flashinfer.gdn_kernels.gdn_decode_bf16_state`` attributes
      ``_select_wide_vec_tile_v``, ``gated_delta_rule_t1_wide_vec``,
      ``_compiled_kernels_wide_vec``, ``_dtype_key``, ``_USE_PACKED_FMA``.
      Fallback: ``gated_delta_rule`` on ``gdn_decode_bf16_state``, else Triton.
  * Ring-buffer speculative replay strided-QKV flag and ring size check:
      ``flashinfer.gdn_kernels.gdn_decode_bf16_wy_ucache_flush`` attributes
      ``_STRIDED_QKV`` (mutated to ``True`` on load) and ``RING_SLOTS == 32``.
      Fallback: disable FlashInfer ring replay (use Triton cached replay).
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

from tensorrt_llm.logger import logger

FLASHINFER_REPLAY_RING_SIZE = 32


@dataclass(frozen=True)
class FlashInferGdnDecodeCompat:
    """Resolved FlashInfer BF16-state GDN decode and MTP verify callables."""

    available: bool
    gated_delta_rule: Optional[Callable[..., Any]] = None
    gated_delta_rule_mtp: Optional[Callable[..., Any]] = None
    wide_vec_available: bool = False
    select_wide_vec_tile_v: Optional[Callable[..., Any]] = None
    gated_delta_rule_t1_wide_vec: Optional[Callable[..., Any]] = None
    wide_vec_compiled_cache: Optional[dict[Any, Any]] = None
    dtype_key: Optional[Callable[..., Any]] = None
    use_packed_fma: Optional[bool] = None
    cuda_driver: Optional[Any] = None


@dataclass(frozen=True)
class FlashInferRingReplayCompat:
    """Resolved FlashInfer 32-row ring-buffer replay callable."""

    available: bool
    ring_replay: Optional[Callable[..., Any]] = None


_bf16_state_decode_compat: Optional[FlashInferGdnDecodeCompat] = None
_ring_replay_compat: Optional[FlashInferRingReplayCompat] = None
_cu_streams: dict[int, Any] = {}
_wide_vec_entries: dict[tuple[Any, ...], tuple[Any, torch.Tensor]] = {}


@functools.lru_cache(maxsize=1)
def get_flashinfer_module() -> Optional[Any]:
    """Import and cache the top-level ``flashinfer`` module, or return ``None``."""
    try:
        return importlib.import_module("flashinfer")
    except (ImportError, RuntimeError):
        return None


def is_flashinfer_prefill_available() -> bool:
    """Return whether public ``flashinfer.chunk_gated_delta_rule`` is importable."""
    fi_mod = get_flashinfer_module()
    return fi_mod is not None and callable(getattr(fi_mod, "chunk_gated_delta_rule", None))


@functools.lru_cache(maxsize=1)
def get_sm100_prefill_direct_launcher() -> Optional[Callable[..., Any]]:
    """Return FlashInfer's private Blackwell GDN prefill launcher, or ``None``.

    Falls back to ``flashinfer.chunk_gated_delta_rule`` when the internal
    symbol is absent.
    """
    try:
        mod = importlib.import_module("flashinfer.gdn_kernels.blackwell.gdn_prefill")
        launcher = getattr(mod, "chunk_gated_delta_rule_sm100", None)
    except (ImportError, RuntimeError):
        launcher = None
    if not callable(launcher):
        logger.warning("FlashInfer's direct GDN launcher is unavailable; using the public wrapper")
        return None
    return launcher


def _load_bf16_state_decode_compat() -> FlashInferGdnDecodeCompat:
    """Probe FlashInfer's BF16-state GDN decode module and private wide-vec hooks."""
    try:
        mod = importlib.import_module("flashinfer.gdn_kernels.gdn_decode_bf16_state")
    except (ImportError, RuntimeError):
        return FlashInferGdnDecodeCompat(available=False)

    gated_delta_rule = getattr(mod, "gated_delta_rule", None)
    gated_delta_rule_mtp = getattr(mod, "gated_delta_rule_mtp", None)
    if not (callable(gated_delta_rule) and callable(gated_delta_rule_mtp)):
        return FlashInferGdnDecodeCompat(available=False)

    select_wide_vec_tile_v = getattr(mod, "_select_wide_vec_tile_v", None)
    gated_delta_rule_t1_wide_vec = getattr(mod, "gated_delta_rule_t1_wide_vec", None)
    wide_vec_available = callable(select_wide_vec_tile_v) and callable(gated_delta_rule_t1_wide_vec)

    wide_vec_compiled = getattr(mod, "_compiled_kernels_wide_vec", None)
    dtype_key = getattr(mod, "_dtype_key", None)
    use_packed_fma = getattr(mod, "_USE_PACKED_FMA", None)
    try:
        cuda_driver = importlib.import_module("cuda.bindings.driver")
    except (ImportError, RuntimeError):
        cuda_driver = None

    if not (
        isinstance(wide_vec_compiled, dict)
        and callable(dtype_key)
        and use_packed_fma is not None
        and cuda_driver is not None
    ):
        wide_vec_compiled = None
        dtype_key = None
        use_packed_fma = None
        cuda_driver = None

    return FlashInferGdnDecodeCompat(
        available=True,
        gated_delta_rule=gated_delta_rule,
        gated_delta_rule_mtp=gated_delta_rule_mtp,
        wide_vec_available=wide_vec_available,
        select_wide_vec_tile_v=select_wide_vec_tile_v if wide_vec_available else None,
        gated_delta_rule_t1_wide_vec=gated_delta_rule_t1_wide_vec if wide_vec_available else None,
        wide_vec_compiled_cache=wide_vec_compiled,
        dtype_key=dtype_key,
        use_packed_fma=use_packed_fma,
        cuda_driver=cuda_driver,
    )


def get_bf16_state_decode_compat() -> FlashInferGdnDecodeCompat:
    """Return the cached BF16-state GDN decode compatibility bundle."""
    global _bf16_state_decode_compat
    if _bf16_state_decode_compat is None:
        _bf16_state_decode_compat = _load_bf16_state_decode_compat()
    return _bf16_state_decode_compat


def current_cu_stream(device_index: int) -> Any:
    """Return the cached ``CUstream`` for the current CUDA stream on ``device_index``."""
    handle = torch._C._cuda_getCurrentRawStream(device_index)
    stream = _cu_streams.get(handle)
    if stream is None:
        compat = get_bf16_state_decode_compat()
        assert compat.cuda_driver is not None
        if len(_cu_streams) >= 64:
            _cu_streams.clear()
        stream = _cu_streams[handle] = compat.cuda_driver.CUstream(handle)
    return stream


def get_wide_vec_compiled_entry(
    H: int,
    HV: int,
    pool: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    tile_v: int,
) -> Optional[tuple[Any, torch.Tensor]]:
    """Return ``(compiled_kernel, dummy_intermediate)`` from FlashInfer's wide-vec cache.

    Returns ``None`` when FlashInfer's private cache symbols are unavailable or
    when the kernel for this shape has not compiled yet.
    """
    compat = get_bf16_state_decode_compat()
    if (
        compat.wide_vec_compiled_cache is None
        or compat.dtype_key is None
        or compat.use_packed_fma is None
    ):
        return None
    key = (
        H,
        HV,
        pool.device,
        pool.shape[0],
        tuple(pool.stride()),
        pool.dtype,
        A_log.dtype,
        dt_bias.dtype,
        indices.dtype,
        scale,
        tile_v,
    )
    entry = _wide_vec_entries.get(key)
    if entry is not None:
        return entry
    K = V = pool.shape[-1]
    contiguous = pool.is_contiguous()
    cache_key = (
        "v3_mtp_bf16_tiled_dynB",
        1,
        H,
        HV,
        K,
        V,
        -1 if contiguous else pool.shape[0],
        (-1,) if contiguous else tuple(int(s) for s in pool.stride()),
        tile_v,
        False,
        False,
        True,
        scale,
        1.0,
        20.0,
        compat.use_packed_fma,
        True,
        compat.dtype_key(A_log, dt_bias, indices),
    )
    cache = compat.wide_vec_compiled_cache.get(cache_key)
    if not isinstance(cache, dict):
        return None
    compiled = cache.get("compiled")
    if compiled is None:
        return None
    # Own storage avoids keeping the full pool alive in this module-level cache.
    entry = (compiled, pool[:1, :1, :1].clone())
    if len(_wide_vec_entries) >= 256:
        _wide_vec_entries.clear()
    _wide_vec_entries[key] = entry
    return entry


def _load_ring_replay_compat(
    expected_ring_slots: int = FLASHINFER_REPLAY_RING_SIZE,
) -> FlashInferRingReplayCompat:
    """Probe FlashInfer's ring-buffer replay module and enable strided-QKV mode."""
    try:
        mod = importlib.import_module("flashinfer.gdn_kernels.gdn_decode_bf16_wy_ucache_flush")
    except (ImportError, RuntimeError):
        return FlashInferRingReplayCompat(available=False)

    ring_replay = getattr(mod, "gated_delta_rule_mtp_ucache_flush", None)
    ring_slots = getattr(mod, "RING_SLOTS", None)
    if not (
        callable(ring_replay) and hasattr(mod, "_STRIDED_QKV") and ring_slots == expected_ring_slots
    ):
        logger.warning_once(
            "FlashInfer ring replay private symbols are incompatible; "
            "falling back to Triton cached replay",
            key="flashinfer_ring_replay_compat_fallback",
        )
        return FlashInferRingReplayCompat(available=False)

    # Enable strided mode for block-strided state pools regardless of import order.
    mod._STRIDED_QKV = True
    return FlashInferRingReplayCompat(available=True, ring_replay=ring_replay)


def get_ring_replay_compat() -> FlashInferRingReplayCompat:
    """Return the cached FlashInfer ring-replay compatibility bundle."""
    global _ring_replay_compat
    if _ring_replay_compat is None:
        _ring_replay_compat = _load_ring_replay_compat(FLASHINFER_REPLAY_RING_SIZE)
    return _ring_replay_compat


def clear_compat_caches() -> None:
    """Reset all cached FlashInfer probes and compiled-entry lookups."""
    global _bf16_state_decode_compat, _ring_replay_compat
    get_flashinfer_module.cache_clear()
    get_sm100_prefill_direct_launcher.cache_clear()
    _bf16_state_decode_compat = None
    _ring_replay_compat = None
    _wide_vec_entries.clear()
    _cu_streams.clear()
