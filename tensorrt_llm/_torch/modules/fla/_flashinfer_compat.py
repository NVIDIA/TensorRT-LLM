# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Centralized compatibility adapter for FlashInfer GDN symbols.

Isolates all FlashInfer GDN imports and internal/private symbol probes in one
module so FlashInfer upgrades only require changes here. Each shortcut verifies
availability explicitly and degrades cleanly to a public API or Triton fallback.

Tracked internal/private FlashInfer dependencies:
  * Prefill plain-kernel binding and direct launcher:
      ``flashinfer.gdn_prefill`` plain bindings (``chunk_gated_delta_rule_sm90``,
      ``chunk_gated_delta_rule_sm100``, ``chunk_gated_delta_rule_sm120``) and
      ``flashinfer.gdn_kernels.blackwell.gdn_prefill.chunk_gated_delta_rule_sm100``.
      Fallback: public ``flashinfer.chunk_gated_delta_rule``, else Triton FLA.
  * Decode T=1 wide-vector fast path and compile-cache shortcut:
      ``flashinfer.gdn_kernels.gdn_decode_bf16_state`` attributes
      ``_select_wide_vec_tile_v``, ``gated_delta_rule_t1_wide_vec``,
      ``_compiled_kernels_wide_vec``, ``_dtype_key``, ``gdn_device_target``
      (FlashInfer 0.7+) or ``_USE_PACKED_FMA`` (FlashInfer 0.6).
      Fallback: ``gated_delta_rule`` on ``gdn_decode_bf16_state``, else Triton.
  * Ring-buffer speculative replay strided-QKV flag and ring size check:
      ``flashinfer.gdn_kernels.gdn_decode_bf16_wy_ucache_flush`` attributes
      ``_STRIDED_QKV`` (enabled lazily on the first strided launch) and
      ``RING_SLOTS == 32``.
      Fallback: disable FlashInfer ring replay.
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

FLASHINFER_REPLAY_RING_SIZE = 32

_PREFILL_PLAIN_KERNEL_BY_MAJOR = {
    9: "chunk_gated_delta_rule_sm90",
    10: "chunk_gated_delta_rule_sm100",
    12: "chunk_gated_delta_rule_sm120",
}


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
    device_target_fn: Optional[Callable[[torch.device], Any]] = None
    cuda_driver: Optional[Any] = None


@dataclass(frozen=True)
class FlashInferRingReplayCompat:
    """Resolved FlashInfer 32-row ring-buffer replay callable."""

    available: bool
    ring_replay: Optional[Callable[..., Any]] = None
    module: Optional[Any] = None

    def enable_strided_qkv(self) -> None:
        """Activate FlashInfer's strided-QKV mode when launching a strided ring call."""
        if self.module is not None and not getattr(self.module, "_STRIDED_QKV", False):
            self.module._STRIDED_QKV = True


_bf16_state_decode_compat: Optional[FlashInferGdnDecodeCompat] = None
_ring_replay_compat: Optional[FlashInferRingReplayCompat] = None
_cu_streams: dict[int, Any] = {}
_wide_vec_entries: dict[tuple[Any, ...], tuple[Any, torch.Tensor]] = {}


def _cuda_major_version() -> Optional[int]:
    """Return the CUDA toolkit major version from ``torch.version.cuda``, or ``None``."""
    ver = torch.version.cuda
    if not ver:
        return None
    try:
        return int(ver.split(".", 1)[0])
    except ValueError:
        return None


@functools.lru_cache(maxsize=1)
def get_flashinfer_module() -> Optional[Any]:
    """Import and cache the top-level ``flashinfer`` module, or return ``None``."""
    try:
        return importlib.import_module("flashinfer")
    except (ImportError, RuntimeError):
        return None


@functools.lru_cache(maxsize=1)
def _get_flashinfer_gdn_prefill_module() -> Optional[Any]:
    """Import and cache ``flashinfer.gdn_prefill`` when present, or return ``None``."""
    try:
        return importlib.import_module("flashinfer.gdn_prefill")
    except (ImportError, RuntimeError):
        return None


@functools.lru_cache(maxsize=None)
def _sm_version_for_device(device_index: int) -> int:
    """Return ``major * 10 + minor`` for the given CUDA device index."""
    prop = torch.cuda.get_device_properties(device_index)
    return prop.major * 10 + prop.minor


def get_current_sm_version(device: Optional[torch.device] = None) -> int:
    """Return the SM version of ``device`` or the active CUDA device."""
    if device is not None and device.type == "cuda":
        device_index = torch.cuda.current_device() if device.index is None else device.index
        return _sm_version_for_device(device_index)
    if torch.cuda.is_available():
        return _sm_version_for_device(torch.cuda.current_device())
    return get_sm_version()


@functools.cache
def is_gdn_cute_target_compatible(sm_version: int) -> bool:
    """Require a native CuTe compiler target when the worker SM differs from device zero."""
    if sm_version == get_sm_version():
        return True
    try:
        dsl = importlib.import_module("cutlass.cutlass_dsl").CuTeDSL._get_dsl()
        return dsl.envar.arch == f"sm_{sm_version}a"
    except (ImportError, AttributeError, RuntimeError, ValueError):
        return False


def is_flashinfer_prefill_available(sm_version: Optional[int] = None) -> bool:
    """Return whether FlashInfer's plain GDN chunk-prefill entry can run on this GPU."""
    fi_mod = get_flashinfer_module()
    if fi_mod is None or not callable(getattr(fi_mod, "chunk_gated_delta_rule", None)):
        return False

    arch_sm = get_current_sm_version() if sm_version is None else sm_version
    if not is_gdn_cute_target_compatible(arch_sm):
        return False
    arch_major = arch_sm // 10
    if arch_major == 10:
        cuda_major = _cuda_major_version()
        if cuda_major is not None and cuda_major < 13:
            return False

    plain_sym = _PREFILL_PLAIN_KERNEL_BY_MAJOR.get(arch_major)
    if plain_sym is not None:
        prefill_mod = _get_flashinfer_gdn_prefill_module()
        if prefill_mod is not None and hasattr(prefill_mod, plain_sym):
            if not callable(getattr(prefill_mod, plain_sym)):
                return False
    return True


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
    device_target_fn = getattr(mod, "gdn_device_target", None)
    if not callable(device_target_fn):
        device_target_fn = None
    try:
        cuda_driver = importlib.import_module("cuda.bindings.driver")
    except (ImportError, RuntimeError):
        cuda_driver = None

    has_fma_source = device_target_fn is not None or use_packed_fma is not None
    if not (
        isinstance(wide_vec_compiled, dict)
        and callable(dtype_key)
        and has_fma_source
        and cuda_driver is not None
    ):
        wide_vec_compiled = None
        dtype_key = None
        use_packed_fma = None
        device_target_fn = None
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
        device_target_fn=device_target_fn,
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
        or (compat.device_target_fn is None and compat.use_packed_fma is None)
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
    pool_size_key = -1 if contiguous else pool.shape[0]
    pool_stride_key = (-1,) if contiguous else tuple(int(s) for s in pool.stride())
    dkey = compat.dtype_key(A_log, dt_bias, indices)
    if compat.device_target_fn is not None:
        target = compat.device_target_fn(pool.device)
        cache_key = (
            "v3_mtp_bf16_tiled_dynB",
            1,
            1,
            H,
            HV,
            K,
            V,
            pool_size_key,
            pool_stride_key,
            tile_v,
            False,
            False,
            True,
            scale,
            1.0,
            20.0,
            target.use_packed_fma,
            True,
            dkey,
            target.compile_key,
        )
    else:
        cache_key = (
            "v3_mtp_bf16_tiled_dynB",
            1,
            H,
            HV,
            K,
            V,
            pool_size_key,
            pool_stride_key,
            tile_v,
            False,
            False,
            True,
            scale,
            1.0,
            20.0,
            compat.use_packed_fma,
            True,
            dkey,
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


def launch_wide_vec_compiled(
    compiled: Any,
    inter: torch.Tensor,
    pool: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    """Invoke a compiled FlashInfer wide-vec T=1 kernel with its private ABI."""
    compiled(
        pool,
        inter,
        A_log,
        a,
        dt_bias,
        q,
        k,
        v,
        b,
        output,
        indices,
        indices,
        current_cu_stream(q.device.index),
    )


def _load_ring_replay_compat(
    expected_ring_slots: int = FLASHINFER_REPLAY_RING_SIZE,
) -> FlashInferRingReplayCompat:
    """Probe FlashInfer's ring-buffer replay module without mutating global flags."""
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
            "disabling FlashInfer ring replay",
            key="flashinfer_ring_replay_compat_fallback",
        )
        return FlashInferRingReplayCompat(available=False)

    return FlashInferRingReplayCompat(available=True, ring_replay=ring_replay, module=mod)


def get_ring_replay_compat() -> FlashInferRingReplayCompat:
    """Return the cached FlashInfer ring-replay compatibility bundle."""
    global _ring_replay_compat
    if _ring_replay_compat is None:
        _ring_replay_compat = _load_ring_replay_compat(FLASHINFER_REPLAY_RING_SIZE)
    return _ring_replay_compat
