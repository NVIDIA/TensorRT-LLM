# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schedule-keyed immutable AdaLN modulation-table cache for MiniMax-H3.

Eliminates redundant per-request ``prepare_adaln_plan`` projections (50x 448x64
BF16 GEMMs, ~4.76 ms on Rank 0) when consecutive requests share the exact same
deterministic denoising schedule, model weights, dtype, and device, while
preserving request-specific row-to-timestep indices and full dynamic fallback.
"""

from __future__ import annotations

import math
import os
import struct
from collections import OrderedDict
from typing import Any, Callable, Hashable, Iterable, Optional, Sequence

import torch
from torch import nn

_DEFAULT_MAX_ENTRIES = 2


def _env_cache_enabled() -> bool:
    raw = os.environ.get("H3_ADALN_PLAN_CACHE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _env_fast_snapshot_enabled() -> bool:
    raw = os.environ.get("H3_ADALN_FAST_SNAPSHOT", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _env_max_entries() -> int:
    raw = os.environ.get("H3_ADALN_PLAN_CACHE_MAX_ENTRIES")
    if raw is None:
        return _DEFAULT_MAX_ENTRIES
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_MAX_ENTRIES


def _to_f32_bits(value: float) -> tuple[float, bytes] | None:
    """Convert a Python float to IEEE-754 float32 matching ``torch.float32``."""
    v = float(value)
    if not math.isfinite(v):
        return None
    packed = struct.pack("=f", v)
    rounded = struct.unpack("=f", packed)[0]
    if rounded == 0.0:
        rounded = 0.0
        packed = struct.pack("=f", 0.0)
    return rounded, packed


def compute_present_segments(layout: Any) -> tuple[bool, bool, bool, bool] | None:
    """Return ``(has_base, has_cond_video, has_gen_audio, has_cond_audio)`` for ``layout``.

    Mirrors ``packing._analyze_timestep_segments`` without importing private helpers.
    """
    seq_len = int(getattr(layout, "sequence_length", 0))
    if seq_len <= 0:
        return (False, False, False, False)

    c_v = int(getattr(layout, "num_condition_video_rows", 0))
    c_a = int(getattr(layout, "num_condition_audio_rows", 0))
    audio_indices = layout.audio_indices
    video_indices = layout.video_indices
    n_a = int(audio_indices.numel())
    n_v = int(video_indices.numel())

    # O(1) T2VA fast path (no conditioning video/audio rows; disjoint audio span).
    if c_v == 0 and c_a == 0:
        if n_a == 0:
            return (True, False, False, False)
        if n_a <= seq_len:
            return (n_a < seq_len, False, True, False)

    # General exact fallback mirroring packing._analyze_timestep_segments overwrite order.
    if c_v < 0 or c_v > n_v or c_a < 0 or c_a > n_a:
        return None
    seg_ids = torch.zeros(seq_len, dtype=torch.uint8)
    if c_v > 0:
        seg_ids[video_indices[:c_v].detach().cpu()] = 1
    if n_a > c_a:
        seg_ids[audio_indices[c_a:].detach().cpu()] = 2
    if c_a > 0:
        seg_ids[audio_indices[:c_a].detach().cpu()] = 3
    counts = torch.bincount(seg_ids.to(torch.int64), minlength=4).tolist()
    return (counts[0] > 0, counts[1] > 0, counts[2] > 0, counts[3] > 0)


def build_adaln_schedule_key(
    *,
    video_timesteps: Sequence[float],
    audio_timesteps: Sequence[float],
    present_segments: tuple[bool, bool, bool, bool] | None,
    condition_video_noise_aug: float,
    condition_audio_timestep: float,
    unique_timesteps_per_step: Sequence[torch.Tensor],
) -> tuple[Any, ...] | None:
    """Build an exact canonical CPU schedule key with zero GPU-to-CPU synchronization.

    Cross-checks every step's ``unique_timesteps.shape[0]`` against the GPU tensors
    so any custom or mutated ``row_timestep_plan`` safely misses and falls back.
    """
    if present_segments is None:
        return None
    num_steps = len(video_timesteps)
    if (
        num_steps == 0
        or num_steps != len(audio_timesteps)
        or num_steps != len(unique_timesteps_per_step)
    ):
        return None
    if not any(present_segments):
        return None

    ca_pair = _to_f32_bits(condition_audio_timestep)
    if ca_pair is None or not math.isfinite(float(condition_video_noise_aug)):
        return None

    step_keys: list[tuple[bytes, ...]] = []
    dtypes: list[torch.dtype] = []
    devices: list[tuple[str, int | None]] = []

    for vt_raw, at_raw, ts_tensor in zip(
        video_timesteps, audio_timesteps, unique_timesteps_per_step, strict=True
    ):
        if ts_tensor.ndim != 1:
            return None
        vt = float(vt_raw)
        at = float(at_raw)
        if not (math.isfinite(vt) and math.isfinite(at)):
            return None
        cvt = max(vt, float(condition_video_noise_aug))
        seg_pairs = (
            _to_f32_bits(vt),
            _to_f32_bits(cvt),
            _to_f32_bits(at),
            ca_pair,
        )
        active: list[tuple[float, bytes]] = []
        for is_present, pair in zip(present_segments, seg_pairs, strict=True):
            if not is_present:
                continue
            if pair is None:
                return None
            active.append(pair)
        # Deduplicate and sort by rounded float32 scalar value (matching packing._resolve_step_ranks).
        uniq_map: dict[float, bytes] = {val: bits for val, bits in active}
        sorted_bits = tuple(uniq_map[val] for val in sorted(uniq_map))
        if len(sorted_bits) != int(ts_tensor.shape[0]):
            return None
        step_keys.append(sorted_bits)
        dtypes.append(ts_tensor.dtype)
        dev = ts_tensor.device
        devices.append((dev.type, dev.index))

    return ("cpu_schedule_v1", tuple(step_keys), tuple(dtypes), tuple(devices))


def build_adaln_tensor_schedule_key(
    unique_timesteps_per_step: Sequence[torch.Tensor],
) -> tuple[Any, ...] | None:
    """Fallback exact schedule key built directly from ``unique_timesteps_per_step``.

    Zero host sync when tensors live on CPU; uses one tiny batched D2H transfer
    (~400 bytes) only when called directly on CUDA without a precomputed CPU key.
    """
    if not unique_timesteps_per_step:
        return None
    counts: list[int] = []
    dtypes: list[torch.dtype] = []
    devices: list[tuple[str, int | None]] = []
    for ts in unique_timesteps_per_step:
        if ts.ndim != 1:
            return None
        counts.append(int(ts.shape[0]))
        dtypes.append(ts.dtype)
        devices.append((ts.device.type, ts.device.index))
    if sum(counts) == 0:
        return None

    # Validate homogeneous dtype/device for single batched cat; else per-tensor fallback.
    if len(set(dtypes)) == 1 and len(set(devices)) == 1:
        flat = (
            torch.cat(list(unique_timesteps_per_step), dim=0)
            .detach()
            .to(device="cpu", dtype=torch.float32)
        )
        if not bool(torch.isfinite(flat).all()):
            return None
        raw_vals = flat.tolist()
        step_keys: list[tuple[bytes, ...]] = []
        cursor = 0
        for cnt in counts:
            bits = tuple(
                struct.pack("=f", 0.0 if v == 0.0 else v) for v in raw_vals[cursor : cursor + cnt]
            )
            step_keys.append(bits)
            cursor += cnt
        return ("cpu_schedule_v1", tuple(step_keys), tuple(dtypes), tuple(devices))

    step_keys = []
    for ts in unique_timesteps_per_step:
        cpu_ts = ts.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(cpu_ts).all()):
            return None
        step_keys.append(tuple(struct.pack("=f", 0.0 if v == 0.0 else v) for v in cpu_ts.tolist()))
    return ("cpu_schedule_v1", tuple(step_keys), tuple(dtypes), tuple(devices))


def _module_has_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None) or getattr(module, "_forward_pre_hooks", None)
    )


def _safe_tensor_version(tensor: torch.Tensor) -> int | None:
    if tensor.is_inference():
        return None
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


def _tensor_identity(tensor: torch.Tensor) -> tuple[Any, ...]:
    dev = tensor.device
    return (
        id(tensor),
        int(tensor.data_ptr()),
        _safe_tensor_version(tensor),
        tensor.dtype,
        dev.type,
        dev.index,
        tuple(tensor.shape),
        tuple(tensor.stride()),
    )


def _iter_module_tensors(module: nn.Module) -> Iterable[torch.Tensor]:
    for param in module.parameters():
        yield param
    for buf in module.buffers():
        yield buf


def _build_model_state_key(
    model: nn.Module,
    raw_blocks: Sequence[nn.Module],
    raw_norm_out: nn.Module,
) -> tuple[Any, ...] | None:
    """Fingerprint every weight, buffer, dtype, device, and config read by ``prepare_adaln_plan``."""
    time_proj = getattr(model, "time_proj", None)
    time_embedder = getattr(model, "time_embedder", None)
    if time_proj is None or time_embedder is None:
        return None

    watched_modules: list[nn.Module] = [time_proj, time_embedder, raw_norm_out]
    norm_linear = getattr(raw_norm_out, "linear", None)
    if isinstance(norm_linear, nn.Module):
        watched_modules.append(norm_linear)
    for block in raw_blocks:
        adaln_proj = getattr(block, "adaln_proj", None)
        if not isinstance(adaln_proj, nn.Module):
            return None
        watched_modules.append(adaln_proj)
        lin = getattr(adaln_proj, "linear", None)
        if isinstance(lin, nn.Module):
            watched_modules.append(lin)

    # Bypass cache if any forward hook/pre-hook (e.g. runtime LoRA/debug hook) is attached.
    for mod in watched_modules:
        if _module_has_hooks(mod):
            return None

    # Deduplicate visited tensors while preserving deterministic order.
    seen_ids: set[int] = set()
    tensor_sigs: list[tuple[Any, ...]] = []
    for mod in (time_proj, time_embedder, *(b.adaln_proj for b in raw_blocks), raw_norm_out):
        for tensor in _iter_module_tensors(mod):
            tid = id(tensor)
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            tensor_sigs.append(_tensor_identity(tensor))

    time_proj_cfg = (
        type(time_proj).__qualname__,
        getattr(time_proj, "num_channels", None),
        getattr(time_proj, "flip_sin_to_cos", None),
        getattr(time_proj, "downscale_freq_shift", None),
        getattr(time_proj, "scale", None),
        getattr(time_proj, "max_period", None),
    )
    linear_dtypes = tuple(getattr(b.adaln_proj.linear, "dtype", None) for b in raw_blocks)
    norm_dtype = getattr(raw_norm_out.linear, "dtype", None)
    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 0))

    return (
        len(raw_blocks),
        hidden_size,
        time_proj_cfg,
        linear_dtypes,
        norm_dtype,
        tuple(tensor_sigs),
    )


class _ModelStateSnapshot:
    """Compact fast-path verifier for ``_build_model_state_key`` (~0.06 ms vs ~2.08 ms).

    Records exact submodule links, parameter/buffer dictionary sizes, hook-watched modules,
    tensor ``(ref, data_ptr, _version, dtype, device, shape, stride)`` signatures, and
    static config attributes. Any structural, hook, config, or tensor mutation fails the
    fast check immediately and falls back cleanly to full ``_build_model_state_key``.
    """

    __slots__ = (
        "model_state_key",
        "model_ref",
        "raw_blocks_tuple",
        "raw_norm_out_ref",
        "time_proj_ref",
        "time_embedder_ref",
        "watched_modules",
        "block_adaln_links",
        "norm_linear_ref",
        "module_structure",
        "tensor_checks",
        "time_proj_cfg",
        "linear_dtypes",
        "norm_dtype",
        "hidden_size",
    )

    def __init__(
        self,
        *,
        model_state_key: tuple[Any, ...],
        model_ref: nn.Module,
        raw_blocks_tuple: tuple[nn.Module, ...],
        raw_norm_out_ref: nn.Module,
        time_proj_ref: nn.Module,
        time_embedder_ref: nn.Module,
        watched_modules: tuple[nn.Module, ...],
        block_adaln_links: tuple[tuple[nn.Module, nn.Module, Any], ...],
        norm_linear_ref: Any,
        module_structure: tuple[tuple[nn.Module, int, int, int, tuple[tuple[str, Any], ...]], ...],
        tensor_checks: tuple[
            tuple[
                nn.Module,
                bool,
                str,
                torch.Tensor,
                int,
                int | None,
                torch.dtype,
                torch.device,
                tuple[int, ...],
                tuple[int, ...],
            ],
            ...,
        ],
        time_proj_cfg: tuple[Any, ...],
        linear_dtypes: tuple[Any, ...],
        norm_dtype: Any,
        hidden_size: int,
    ) -> None:
        self.model_state_key = model_state_key
        self.model_ref = model_ref
        self.raw_blocks_tuple = raw_blocks_tuple
        self.raw_norm_out_ref = raw_norm_out_ref
        self.time_proj_ref = time_proj_ref
        self.time_embedder_ref = time_embedder_ref
        self.watched_modules = watched_modules
        self.block_adaln_links = block_adaln_links
        self.norm_linear_ref = norm_linear_ref
        self.module_structure = module_structure
        self.tensor_checks = tensor_checks
        self.time_proj_cfg = time_proj_cfg
        self.linear_dtypes = linear_dtypes
        self.norm_dtype = norm_dtype
        self.hidden_size = hidden_size


def _build_model_state_snapshot(
    model: nn.Module,
    raw_blocks: Sequence[nn.Module],
    raw_norm_out: nn.Module,
) -> _ModelStateSnapshot | None:
    """Build full ``model_state_key`` together with its compact fast-verification snapshot."""
    time_proj = getattr(model, "time_proj", None)
    time_embedder = getattr(model, "time_embedder", None)
    if time_proj is None or time_embedder is None:
        return None

    raw_blocks_tuple = tuple(raw_blocks)
    watched_modules: list[nn.Module] = [time_proj, time_embedder, raw_norm_out]
    norm_linear = getattr(raw_norm_out, "linear", None)
    if isinstance(norm_linear, nn.Module):
        watched_modules.append(norm_linear)
    block_adaln_links: list[tuple[nn.Module, nn.Module, Any]] = []
    for block in raw_blocks_tuple:
        adaln_proj = getattr(block, "adaln_proj", None)
        if not isinstance(adaln_proj, nn.Module):
            return None
        watched_modules.append(adaln_proj)
        lin = getattr(adaln_proj, "linear", None)
        if isinstance(lin, nn.Module):
            watched_modules.append(lin)
        block_adaln_links.append((block, adaln_proj, lin))

    for mod in watched_modules:
        if _module_has_hooks(mod):
            return None

    seen_mod_ids: set[int] = set()
    module_structure: list[tuple[nn.Module, int, int, int, tuple[tuple[str, Any], ...]]] = []
    seen_tensor_ids: set[int] = set()
    tensor_sigs: list[tuple[Any, ...]] = []
    tensor_checks: list[
        tuple[
            nn.Module,
            bool,
            str,
            torch.Tensor,
            int,
            int | None,
            torch.dtype,
            torch.device,
            tuple[int, ...],
            tuple[int, ...],
        ]
    ] = []

    def _visit_root(root_mod: nn.Module) -> None:
        # Match PyTorch's parameters() + buffers() traversal order while recording exact ownership.
        submods = list(root_mod.modules())
        for sm in submods:
            sm_id = id(sm)
            if sm_id not in seen_mod_ids:
                seen_mod_ids.add(sm_id)
                child_items = tuple(sm._modules.items())
                module_structure.append(
                    (sm, len(sm._modules), len(sm._parameters), len(sm._buffers), child_items)
                )
        for sm in submods:
            for pname, param in sm._parameters.items():
                if param is None:
                    continue
                tid = id(param)
                if tid in seen_tensor_ids:
                    continue
                seen_tensor_ids.add(tid)
                sig = _tensor_identity(param)
                tensor_sigs.append(sig)
                tensor_checks.append(
                    (
                        sm,
                        True,
                        pname,
                        param,
                        sig[1],
                        sig[2],
                        param.dtype,
                        param.device,
                        sig[6],
                        sig[7],
                    )
                )
        for sm in submods:
            for bname, buf in sm._buffers.items():
                if buf is None:
                    continue
                tid = id(buf)
                if tid in seen_tensor_ids:
                    continue
                seen_tensor_ids.add(tid)
                sig = _tensor_identity(buf)
                tensor_sigs.append(sig)
                tensor_checks.append(
                    (
                        sm,
                        False,
                        bname,
                        buf,
                        sig[1],
                        sig[2],
                        buf.dtype,
                        buf.device,
                        sig[6],
                        sig[7],
                    )
                )

    for root_mod in (
        time_proj,
        time_embedder,
        *(b.adaln_proj for b in raw_blocks_tuple),
        raw_norm_out,
    ):
        _visit_root(root_mod)

    time_proj_cfg = (
        type(time_proj).__qualname__,
        getattr(time_proj, "num_channels", None),
        getattr(time_proj, "flip_sin_to_cos", None),
        getattr(time_proj, "downscale_freq_shift", None),
        getattr(time_proj, "scale", None),
        getattr(time_proj, "max_period", None),
    )
    linear_dtypes = tuple(getattr(b.adaln_proj.linear, "dtype", None) for b in raw_blocks_tuple)
    norm_dtype = getattr(raw_norm_out.linear, "dtype", None)
    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 0))
    model_state_key = (
        len(raw_blocks_tuple),
        hidden_size,
        time_proj_cfg,
        linear_dtypes,
        norm_dtype,
        tuple(tensor_sigs),
    )
    return _ModelStateSnapshot(
        model_state_key=model_state_key,
        model_ref=model,
        raw_blocks_tuple=raw_blocks_tuple,
        raw_norm_out_ref=raw_norm_out,
        time_proj_ref=time_proj,
        time_embedder_ref=time_embedder,
        watched_modules=tuple(watched_modules),
        block_adaln_links=tuple(block_adaln_links),
        norm_linear_ref=norm_linear,
        module_structure=tuple(module_structure),
        tensor_checks=tuple(tensor_checks),
        time_proj_cfg=time_proj_cfg,
        linear_dtypes=linear_dtypes,
        norm_dtype=norm_dtype,
        hidden_size=hidden_size,
    )


def _verify_model_state_snapshot(
    snap: _ModelStateSnapshot,
    model: nn.Module,
    raw_blocks: Sequence[nn.Module],
    raw_norm_out: nn.Module,
) -> bool:
    """Verify fast snapshot matches live model weights, hooks, submodules, and config."""
    if model is not snap.model_ref or raw_norm_out is not snap.raw_norm_out_ref:
        return False
    if len(raw_blocks) != len(snap.raw_blocks_tuple):
        return False
    for cur_b, exp_b in zip(raw_blocks, snap.raw_blocks_tuple):
        if cur_b is not exp_b:
            return False
    time_proj = getattr(model, "time_proj", None)
    if time_proj is not snap.time_proj_ref:
        return False
    if getattr(model, "time_embedder", None) is not snap.time_embedder_ref:
        return False
    if getattr(raw_norm_out, "linear", None) is not snap.norm_linear_ref:
        return False
    for block, exp_adaln, exp_lin in snap.block_adaln_links:
        cur_adaln = getattr(block, "adaln_proj", None)
        if cur_adaln is not exp_adaln:
            return False
        if getattr(cur_adaln, "linear", None) is not exp_lin:
            return False
    for mod in snap.watched_modules:
        if _module_has_hooks(mod):
            return False
    for sm, n_m, n_p, n_b, child_items in snap.module_structure:
        if len(sm._modules) != n_m or len(sm._parameters) != n_p or len(sm._buffers) != n_b:
            return False
        cur_mods = sm._modules
        for cname, cmod in child_items:
            if cur_mods.get(cname) is not cmod:
                return False
    for (
        sm,
        is_param,
        name,
        t_ref,
        exp_ptr,
        exp_ver,
        exp_dt,
        exp_dev,
        exp_shp,
        exp_strd,
    ) in snap.tensor_checks:
        cur_t = sm._parameters.get(name) if is_param else sm._buffers.get(name)
        if cur_t is not t_ref:
            return False
        if (
            int(t_ref.data_ptr()) != exp_ptr
            or _safe_tensor_version(t_ref) != exp_ver
            or t_ref.dtype is not exp_dt
            or t_ref.device != exp_dev
            or tuple(t_ref.shape) != exp_shp
            or tuple(t_ref.stride()) != exp_strd
        ):
            return False
    if (
        type(time_proj).__qualname__,
        getattr(time_proj, "num_channels", None),
        getattr(time_proj, "flip_sin_to_cos", None),
        getattr(time_proj, "downscale_freq_shift", None),
        getattr(time_proj, "scale", None),
        getattr(time_proj, "max_period", None),
    ) != snap.time_proj_cfg:
        return False
    if int(getattr(getattr(model, "config", None), "hidden_size", 0)) != snap.hidden_size:
        return False
    if getattr(snap.norm_linear_ref, "dtype", None) != snap.norm_dtype:
        return False
    for (_, _, lin), exp_dt in zip(snap.block_adaln_links, snap.linear_dtypes):
        if getattr(lin, "dtype", None) != exp_dt:
            return False
    return True


class AdalnPlanCache:
    """Bounded per-model LRU cache for immutable ``prepare_adaln_plan`` tables."""

    def __init__(self, max_entries: int | None = None, enabled: bool | None = None) -> None:
        self.max_entries = _env_max_entries() if max_entries is None else max(0, int(max_entries))
        self.enabled = _env_cache_enabled() if enabled is None else bool(enabled)
        self._entries: OrderedDict[Hashable, tuple[Any, ...]] = OrderedDict()
        self._last_model_state_key: Hashable | None = None
        self._fast_snapshot: _ModelStateSnapshot | None = None
        self.hits = 0
        self.misses = 0
        self.bypasses = 0
        self.evictions = 0
        self.invalidations = 0
        self.fast_snapshot_hits = 0
        self.fast_snapshot_fallbacks = 0

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.invalidate()

    def invalidate(self) -> None:
        if self._entries:
            self.invalidations += 1
            self._entries.clear()
        self._last_model_state_key = None
        self._fast_snapshot = None

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_entries": self.max_entries,
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "evictions": self.evictions,
            "invalidations": self.invalidations,
            "fast_snapshot_hits": self.fast_snapshot_hits,
            "fast_snapshot_fallbacks": self.fast_snapshot_fallbacks,
        }

    def get_or_compute(
        self,
        model: nn.Module,
        unique_timesteps_per_step: Sequence[torch.Tensor],
        compute_fn: Callable[[], Optional[list[Any]]],
        *,
        schedule_key: Hashable | None = None,
        raw_blocks: Sequence[nn.Module],
        raw_norm_out: nn.Module,
    ) -> Optional[list[Any]]:
        if not self.enabled or self.max_entries <= 0 or model.training or torch.is_grad_enabled():
            self.bypasses += 1
            return compute_fn()

        resolved_schedule_key = (
            schedule_key
            if schedule_key is not None
            else build_adaln_tensor_schedule_key(unique_timesteps_per_step)
        )
        if resolved_schedule_key is None:
            self.bypasses += 1
            return compute_fn()

        model_state_key: Hashable | None = None
        use_fast_snap = _env_fast_snapshot_enabled()
        snap = self._fast_snapshot if use_fast_snap else None
        if snap is not None and _verify_model_state_snapshot(snap, model, raw_blocks, raw_norm_out):
            self.fast_snapshot_hits += 1
            model_state_key = snap.model_state_key
        else:
            if use_fast_snap:
                if snap is not None:
                    self.fast_snapshot_fallbacks += 1
                new_snap = _build_model_state_snapshot(model, raw_blocks, raw_norm_out)
                self._fast_snapshot = new_snap
                model_state_key = new_snap.model_state_key if new_snap is not None else None
            else:
                self._fast_snapshot = None
                model_state_key = _build_model_state_key(model, raw_blocks, raw_norm_out)

        if model_state_key is None:
            self.bypasses += 1
            return compute_fn()

        # Auto-evict stale entries immediately whenever weights/dtype/device change
        # so outdated modulation tables do not retain GPU memory.
        if self._last_model_state_key is not None and self._last_model_state_key != model_state_key:
            self.invalidate()
        self._last_model_state_key = model_state_key

        full_key = (resolved_schedule_key, model_state_key)
        cached = self._entries.get(full_key)
        if cached is not None:
            self._entries.move_to_end(full_key)
            self.hits += 1
            return list(cached)

        self.misses += 1
        # Evict LRU entry before allocating new tables so peak VRAM remains strictly bounded.
        while len(self._entries) >= self.max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1

        with torch.no_grad():
            plan = compute_fn()
        if plan is None:
            return None

        frozen_entry = tuple(plan)
        self._entries[full_key] = frozen_entry
        return list(frozen_entry)


def get_adaln_plan_cache(model: nn.Module) -> AdalnPlanCache:
    """Return (or lazily attach) the model-scoped ``AdalnPlanCache``."""
    cache = getattr(model, "_adaln_plan_cache", None)
    if not isinstance(cache, AdalnPlanCache):
        cache = AdalnPlanCache()
        setattr(model, "_adaln_plan_cache", cache)
    return cache


def invalidate_adaln_plan_cache(model: Any) -> None:
    """Clear any cached AdaLN modulation tables attached to ``model``."""
    if model is None:
        return
    cache = getattr(model, "_adaln_plan_cache", None)
    if isinstance(cache, AdalnPlanCache):
        cache.invalidate()


def get_adaln_plan_cache_stats(model: Any) -> dict[str, Any]:
    """Return cache hit/miss/eviction telemetry for ``model``."""
    if model is None:
        return AdalnPlanCache(enabled=False).stats()
    return get_adaln_plan_cache(model).stats()
