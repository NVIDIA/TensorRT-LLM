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
"""SM103 mid-chunk 1,024-token GDP snapshot cache manager for Mistral 5 Flash.

Lifts ``_get_forced_context_chunk_size``'s forced 1,024-token prefill step boundary while
strictly preserving every periodic / branch / waiter snapshot in the V2 radix tree
(``mamba_state_config.periodic_snapshot_interval=1024``):

1. ``prepare_context_cache`` moves interior snapshot points ``(start < p < prompt_len)`` out
   of ``req.expect_snapshot_points`` into ``req.py_gdp_internal_points`` and sets
   ``req.py_midchunk_snapshot_alignment`` / ``req.py_midchunk_pass_point`` so the V2
   scheduler can schedule full ``max_num_tokens`` context chunks (4K / 8K+).
2. ``prepare_resources`` restores ``req.expect_snapshot_points`` and acquires one pending
   SSM snapshot slot per interior snapshot point ``p in (start, start + chunk_size)`` via
   ``owner.acquire_ssm_snapshot_slot()``, borrowing extra ``_KVCache`` handles from
   ``self.impl.create_kv_cache(...)`` whenever more than one snapshot falls inside one
   context chunk.
3. ``build_midchunk_snapshot_plan`` (and ``get_gdp_midchunk_snapshots``) hands the active
   step's ``MidchunkSnapshotPlan`` — mapping each interior snapshot to
   ``(req_idx, local_tok_offset, snap_slot)`` plus pre-computed GDP sub-segment bounds —
   to the 40 GDP layers once per forward pass.
4. ``update_context_resources`` advances history and commits every filled checkpoint in
   strictly ascending ``point`` order via ``cache.commit(tokens, ssm_from_pending=True)``
   before delegating the step's trailing boundary update to ``super()``.

Controlled by ``sm103_cache_manager`` (default ``"1"`` = ON; ``"0"``
delegates every lifecycle hook directly to ``Mistral5FlashCacheManager``).
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import torch

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ..cache_manager import Mistral5FlashCacheManager

try:
    from .dep_fast_step_prep import (
        FastBlockOffsetsGuard,
        sm103_dep_fast_step_prep_enabled,
        sm103_dep_step_prologue_op,
        warmup_sm103_dep_step_prologue,
    )
except ImportError:  # pragma: no cover - standalone CPU stub-package unit tests
    import importlib.util as _cm_imp_util
    from pathlib import Path as _CmPath

    _dep_prep_file = _CmPath(__file__).resolve().with_name("dep_fast_step_prep.py")
    if _dep_prep_file.is_file():
        _dp_name = f"{__package__}.dep_fast_step_prep" if __package__ else "dep_fast_step_prep"
        _dp_spec = _cm_imp_util.spec_from_file_location(_dp_name, _dep_prep_file)
        assert _dp_spec is not None and _dp_spec.loader is not None
        _dp_mod = _cm_imp_util.module_from_spec(_dp_spec)
        sys.modules[_dp_name] = _dp_mod
        _dp_spec.loader.exec_module(_dp_mod)
        FastBlockOffsetsGuard = _dp_mod.FastBlockOffsetsGuard
        sm103_dep_fast_step_prep_enabled = _dp_mod.sm103_dep_fast_step_prep_enabled
        sm103_dep_step_prologue_op = _dp_mod.sm103_dep_step_prologue_op
        warmup_sm103_dep_step_prologue = _dp_mod.warmup_sm103_dep_step_prologue
    else:
        FastBlockOffsetsGuard = None  # type: ignore[misc,assignment]

        def sm103_dep_fast_step_prep_enabled(*, default: bool = True) -> bool:
            del default
            return False

        sm103_dep_step_prologue_op = None  # type: ignore[assignment]

        def warmup_sm103_dep_step_prologue(*_args: Any, **_kwargs: Any) -> None:
            return None


try:
    import triton
    import triton as _triton
    import triton.language as _tl
    import triton.language as tl

    _HAS_TRITON = True
    _HAS_TRITON_CM = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    _triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
    _HAS_TRITON_CM = False


DEFAULT_DEP_MIDCHUNK_MAX_TOKENS = 4096

SM103_GPU_SSM_STATES_DEFAULT = 4


#: Default mid-chunk alignment (tokens) advertised to ``_get_forced_context_chunk_size``.
#: Matches Mistral 5 Flash's ``tokens_per_block=64`` and divides ``periodic_snapshot_interval=1024``
#: cleanly, while also allowing 64-token-aligned branch/waiter/tail checkpoints.
SM103_MIDCHUNK_SNAPSHOT_ALIGNMENT = 64

#: FlashInfer GDN chunk size in expanded 3x substeps (``checkpoint_every_n_tokens % 64 == 0``).
_FLASHINFER_GDN_CHUNK_SUBSTEPS = 64
_BATCHED_SLOT_COPY_BLOCK_U32 = 1024

#: Hard safety ceiling for env-driven Grace host-cache override (GiB per GPU).
#: Raised from 180 -> 320 GiB/GPU for high-concurrency Grace NVL72 nodes (still strictly clamped by
#: 0.78 * mem_available / local_ranks, 0.85 * memlock_limit, and fleet-wide ReduceOp.MIN).
SM103_HOST_CACHE_MAX_GIB = 320.0

#: Default Grace host KV cache target (GiB/GPU) when ``sm103_cache_manager`` is unset
#: and ``kv_cache_config.host_cache_size is None`` on CTX / Agg servers with block reuse enabled
#: (matches ML4 GB300 ``max_throughput.yaml``'s ~198 GB Grace host tier; opt out via ``=0``).
SM103_HOST_CACHE_DEFAULT_GIB = 192.0

#: Maximum fraction of per-rank available node host memory pinned by the env override.
SM103_HOST_CACHE_MAX_MEM_SHARE = 0.78

#: Maximum fraction of RLIMIT_MEMLOCK pinned by the env override.
SM103_HOST_CACHE_MAX_MEMLOCK_SHARE = 0.85

#: Default executor-thread physical core pin count on GPU's NUMA node (matches ``host_stall.py``).
SM103_EXECUTOR_THREAD_PIN_CORES = 2

_GIB_BYTES = 1 << 30
_FALLBACK_PAGE_PRIORITY_MIN = 0
_FALLBACK_PAGE_PRIORITY_DEFAULT = 35
_FALLBACK_COLD_TIER_OFFLOAD_MIN_PRIORITY = 30


def sm103_midchunk_snapshots_enabled() -> bool:
    """Return True (mid-chunk SSM/GDP prefix snapshots are enabled on SM103)."""
    return True


def sm103_fast_block_offsets_enabled() -> bool:
    """Return True (fast native block-offset copy is enabled on SM103)."""
    return True


def _load_native_copy_per_layer_block_offsets() -> Any | None:
    """Return C++ ``copy_per_layer_block_offsets_to_device`` binding, or ``None`` if unavailable."""
    try:
        from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
            copy_per_layer_block_offsets_to_device,
        )

        return copy_per_layer_block_offsets_to_device
    except (ImportError, AttributeError):
        return None


def sm103_gdp_compact_verify_enabled() -> bool:
    """Return True (compact GDP verify state layout is enabled on SM103)."""
    return True


def resolve_dep_midchunk_max_tokens(*, is_attention_dp: bool) -> int | None:
    """Return calibrated per-request mid-chunk token cap (4096 on DEP, uncapped on TEP)."""
    return DEFAULT_DEP_MIDCHUNK_MAX_TOKENS if is_attention_dp else None


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["dst_slot", "src_slot", "n_u32_per_plane"])
    def _batched_copy_state_planes_u32_kernel(
        layer_ptrs_ptr,
        layer_slot_strides_ptr,
        dst_slot,
        src_slot,
        n_u32_per_plane,
        BLOCK: tl.constexpr,
    ):
        """Copy one ``[H, ...]`` state plane from ``src_slot`` to ``dst_slot`` across all layers in 1 launch."""
        layer_idx = tl.program_id(0).to(tl.int64)
        chunk_idx = tl.program_id(1).to(tl.int64)
        base_addr = tl.load(layer_ptrs_ptr + layer_idx)
        slot_stride_u32 = tl.load(layer_slot_strides_ptr + layer_idx)
        base_ptr = base_addr.to(tl.pointer_type(tl.uint32))
        offs = chunk_idx * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_u32_per_plane
        zero_i64 = tl.zeros((), dtype=tl.int64)
        src_off = (zero_i64 + src_slot) * slot_stride_u32 + offs.to(tl.int64)
        dst_off = (zero_i64 + dst_slot) * slot_stride_u32 + offs.to(tl.int64)
        vals = tl.load(base_ptr + src_off, mask=mask)
        tl.store(base_ptr + dst_off, vals, mask=mask)

    @_triton.jit(
        do_not_specialize_on_alignment=[
            "src_idx_ptr",
            "acc_pos_ptr",
            "dst_slot_ptr",
            "valid_ptr",
        ]
    )
    def _promote_conv_guarded_kernel(
        src_ptr,
        dst_ptr,
        src_idx_ptr,
        acc_pos_ptr,
        dst_slot_ptr,
        valid_ptr,
        num_gens,
        count,
        src_s_layer,
        src_s_row,
        src_s_step,
        dst_s_layer,
        dst_s_block,
        BLOCK: _tl.constexpr,
    ):
        """CUDA-graph-safe guarded conv-window promotion kernel (1 launch across all layers)."""
        pair = _tl.program_id(0)
        tile = _tl.program_id(1)
        layer = (pair // num_gens).to(_tl.int64)
        g = (pair % num_gens).to(_tl.int64)

        is_valid = _tl.load(valid_ptr + g).to(_tl.int1)
        if not is_valid:
            return

        row = _tl.load(src_idx_ptr + g).to(_tl.int64)
        acc = _tl.load(acc_pos_ptr + g).to(_tl.int64)
        blk = _tl.load(dst_slot_ptr + g).to(_tl.int64)

        src_base = (
            layer * _tl.cast(src_s_layer, _tl.int64)
            + row * _tl.cast(src_s_row, _tl.int64)
            + acc * _tl.cast(src_s_step, _tl.int64)
        )
        dst_base = layer * _tl.cast(dst_s_layer, _tl.int64) + blk * _tl.cast(dst_s_block, _tl.int64)
        offs = tile * BLOCK + _tl.arange(0, BLOCK)
        mask = offs < count
        vals = _tl.load(src_ptr + src_base + offs.to(_tl.int64), mask=mask)
        _tl.store(dst_ptr + dst_base + offs.to(_tl.int64), vals, mask=mask)

    @triton.jit(do_not_specialize=["n_pos", "n_kv"])
    def _sm103_spec_offsets_add_kernel(
        pos_ptr,
        pos_off_ptr,
        kv_ptr,
        kv_off_ptr,
        n_pos,
        n_kv,
        BLOCK: tl.constexpr,
    ):
        """Apply ``pos += pos_off`` and ``kv += kv_off`` (int32 wrapping) in 1 Triton launch."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        pos_mask = offs < n_pos
        p = tl.load(pos_ptr + offs.to(tl.int64), mask=pos_mask, other=0)
        po = tl.load(pos_off_ptr + offs.to(tl.int64), mask=pos_mask, other=0)
        tl.store(pos_ptr + offs.to(tl.int64), p + po, mask=pos_mask)
        kv_mask = offs < n_kv
        k = tl.load(kv_ptr + offs.to(tl.int64), mask=kv_mask, other=0)
        ko = tl.load(kv_off_ptr + offs.to(tl.int64), mask=kv_mask, other=0)
        tl.store(kv_ptr + offs.to(tl.int64), k + ko, mask=kv_mask)


def _promote_conv_window_cuda_guarded(
    conv_states: tuple[torch.Tensor, ...],
    intermediate_conv: torch.Tensor,
    src_idx: torch.Tensor,
    acc_pos: torch.Tensor,
    dst_idx: torch.Tensor,
    valid: torch.Tensor,
    *,
    stacked_conv: torch.Tensor | None = None,
    block: int = 2048,
) -> None:
    """Launch ``_promote_conv_guarded_kernel`` across all GDP layers with zero host syncs."""
    num_gens = int(src_idx.shape[0])
    if num_gens == 0:
        return
    src_c = src_idx if src_idx.is_contiguous() else src_idx.contiguous()
    acc_c = acc_pos if acc_pos.is_contiguous() else acc_pos.contiguous()
    dst_c = dst_idx if dst_idx.is_contiguous() else dst_idx.contiguous()
    val_c = valid.to(torch.bool)
    val_c = val_c if val_c.is_contiguous() else val_c.contiguous()

    def _launch(dst_view: torch.Tensor, src_view: torch.Tensor) -> None:
        nl = int(dst_view.shape[0])
        count = 1
        for dim in dst_view.shape[2:]:
            count *= int(dim)
        if _HAS_TRITON_CM and dst_view.is_cuda:
            grid = (nl * num_gens, _triton.cdiv(count, block))
            _promote_conv_guarded_kernel[grid](
                src_view,
                dst_view,
                src_c,
                acc_c,
                dst_c,
                val_c,
                num_gens,
                count,
                src_view.stride(0),
                src_view.stride(1),
                src_view.stride(2),
                dst_view.stride(0),
                dst_view.stride(1),
                BLOCK=block,
            )
            return
        # Fallback when Triton is unavailable on CUDA (should not happen on SM103).
        s_long = src_c.long()
        a_long = acc_c.long()
        d_long = dst_c.long()
        mask = val_c.view(1, num_gens, *([1] * (dst_view.dim() - 2)))
        gathered = src_view[:, s_long, a_long]
        prev = dst_view[:, d_long]
        dst_view[:, d_long] = torch.where(mask, gathered, prev)

    if stacked_conv is not None:
        _launch(stacked_conv, intermediate_conv)
        return
    for layer_idx, dst_layer in enumerate(conv_states):
        _launch(dst_layer.unsqueeze(0), intermediate_conv[layer_idx : layer_idx + 1])


def _promote_conv_window_states(
    conv_states: tuple[torch.Tensor, ...],
    intermediate_conv: torch.Tensor | None,
    batch: Any,
    stacked_conv: torch.Tensor | None,
) -> None:
    """Promote accepted intermediate causal-conv windows into persistent ``conv_states``.

    Guards ``num_accepted <= 0`` (skipping rows with ``accepted_positions < 0``), ``dst_slot < 0``,
    ``src_row < 0``, and ``is_dummy_request == True`` so rejected or padded requests never
    corrupt persistent ``conv_states``. Launches ``_promote_conv_guarded_kernel`` on CUDA with
    zero host synchronizations and an exact guarded loop on CPU.
    """
    if intermediate_conv is None or batch.num_generations <= 0 or not conv_states:
        return

    src_idx = batch.source_state_indices
    dst_idx = batch.destination_state_indices
    acc_pos = batch.accepted_positions
    is_dummy = batch.is_dummy_request
    ref_conv = stacked_conv if stacked_conv is not None else conv_states[0]

    if ref_conv.is_cuda:
        width = int(intermediate_conv.shape[2])
        if is_dummy is None:
            valid = (dst_idx >= 0) & (src_idx >= 0) & (acc_pos >= 0) & (acc_pos < width)
        else:
            valid = (
                (~is_dummy.bool())
                & (dst_idx >= 0)
                & (src_idx >= 0)
                & (acc_pos >= 0)
                & (acc_pos < width)
            )
        safe_acc = acc_pos.clamp(0, max(0, width - 1)).to(torch.int32)
        safe_src = src_idx.clamp_min(0).to(torch.int32)
        safe_dst = dst_idx.clamp_min(0).to(torch.int32)
        _promote_conv_window_cuda_guarded(
            conv_states,
            intermediate_conv,
            safe_src,
            safe_acc,
            safe_dst,
            valid,
            stacked_conv=stacked_conv,
        )
        return

    # CPU reference path (exact per-request guarding for unit tests).
    width = int(intermediate_conv.shape[2])
    src_list = src_idx.tolist()
    dst_list = dst_idx.tolist()
    acc_list = acc_pos.tolist()
    dummy_list = is_dummy.tolist() if is_dummy is not None else [False] * len(src_list)
    for layer_idx, dst_layer in enumerate(conv_states):
        for g in range(len(src_list)):
            s = int(src_list[g])
            d = int(dst_list[g])
            p = int(acc_list[g])
            if bool(dummy_list[g]) or s < 0 or d < 0 or p < 0 or p >= width:
                continue
            dst_layer[d].copy_(intermediate_conv[layer_idx, s, p])


@dataclass(frozen=True, kw_only=True)
class Sm103GdpCompactLayerCache:
    """Per-layer GDP recurrent cache payload exposing compact verify replay buffers.

    Preserves the exact ``MambaLayerCache`` field contract (``conv``, ``temporal``,
    ``intermediate_conv_window``, ``intermediate_ssm=None``) while attaching compact
    per-token recurrence inputs ``(compact_verify_k, compact_verify_v,
    compact_verify_decay, compact_verify_beta)`` for zero-snapshot FP32 verify + replay.
    """

    conv: torch.Tensor
    temporal: torch.Tensor
    intermediate_conv_window: torch.Tensor | None = None
    intermediate_ssm: torch.Tensor | None = None
    compact_verify_k: torch.Tensor | None = None
    compact_verify_v: torch.Tensor | None = None
    compact_verify_decay: torch.Tensor | None = None
    compact_verify_beta: torch.Tensor | None = None
    uses_compact_verify: bool = True


class Sm103GdpCompactVerifyState:
    """``MambaState`` implementation replacing 4x FP32 ``intermediate_ssm`` with compact replay.

    Allocates:
      - ``intermediate_conv``: ``[L, max_batch, width, conv_dim, d_conv - 1]`` BF16 (exact conv).
      - ``compact_verify_k``:  ``[L, max_batch, width, M, H, DK]`` BF16
      - ``compact_verify_v``:  ``[L, max_batch, width, M, H, DV]`` BF16
      - ``compact_verify_decay``: ``[L, max_batch, width, H]`` FP32
      - ``compact_verify_beta``:  ``[L, max_batch, width, M, H]`` FP32
      - ``intermediate_ssm = None`` (**ZERO** 4x FP32 intermediate SSM snapshots allocated!)

    On ``update(MambaAcceptanceBatch)`` (invoked inside ``MTPEagleWorker`` on
    ``_promotion_stream`` overlapped with MTP draft steps, with CUDA-graph-safe event
    ordering):
      1. Advances each live slot's persistent FP32 ``temporal`` state in place by
         ``k = clamp(num_accepted_tokens[g], 0, width)`` exact FP32 Householder steps via
         ``promote_gdp_compact_verify_states`` (1 Triton launch across all 40 layers).
      2. Promotes each live slot's exact accepted conv window from ``intermediate_conv``
         via ``_promote_conv_window_states`` (1 Triton launch across all 40 layers).
    """

    uses_replay = False
    uses_compact_verify = True

    def __init__(self, *, householder_steps: int = 3) -> None:
        self._householder_steps = int(householder_steps)
        self._ssm_states: tuple[torch.Tensor, ...] = ()
        self._conv_states: tuple[torch.Tensor, ...] = ()
        self._stacked_ssm: torch.Tensor | None = None
        self._stacked_conv: torch.Tensor | None = None
        self.intermediate_ssm: torch.Tensor | None = None
        self.intermediate_conv: torch.Tensor | None = None
        self.intermediate_indices: torch.Tensor | None = None
        self.compact_verify_k: torch.Tensor | None = None
        self.compact_verify_v: torch.Tensor | None = None
        self.compact_verify_decay: torch.Tensor | None = None
        self.compact_verify_beta: torch.Tensor | None = None
        self._tokens_per_step: int = 0

    @staticmethod
    def _stack_views_safe(states: list[torch.Tensor]) -> torch.Tensor | None:
        try:
            from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
                _stack_state_views,
            )

            return _stack_state_views(states)
        except Exception:
            return None

    def bind(
        self,
        context: Any,
        ssm_states: list[torch.Tensor],
        conv_states: list[torch.Tensor],
    ) -> None:
        self._ssm_states = tuple(ssm_states)
        self._conv_states = tuple(conv_states)
        self._stacked_ssm = self._stack_views_safe(ssm_states)
        self._stacked_conv = self._stack_views_safe(conv_states)
        if not context.mamba_pp_layers or not ssm_states:
            return

        device = ssm_states[0].device
        if context.spec_config is not None:
            tokens_per_step = int(context.spec_config.tokens_per_gen_step)
            self._tokens_per_step = tokens_per_step
            num_layers = len(context.mamba_pp_layers)
            max_batch = int(context.max_batch_size)
            heads, dv, dk = (
                int(context.ssm_state_shape[0]),
                int(context.ssm_state_shape[1]),
                int(context.ssm_state_shape[2]),
            )
            m = self._householder_steps
            conv_dtype = context.conv_state_dtype

            # Keep exact intermediate_conv (tiny: ~169 KB/req/layer for DEP) while eliminating
            # the massive 4x FP32 intermediate_ssm buffer completely.
            self.intermediate_ssm = None
            self.intermediate_conv = torch.zeros(
                [num_layers, max_batch, tokens_per_step] + list(context.conv_state_shape),
                dtype=conv_dtype,
                device=device,
            )
            self.intermediate_indices = torch.arange(max_batch, dtype=torch.int32, device=device)
            self.compact_verify_k = torch.zeros(
                (num_layers, max_batch, tokens_per_step, m, heads, dk),
                dtype=conv_dtype,
                device=device,
            )
            self.compact_verify_v = torch.zeros(
                (num_layers, max_batch, tokens_per_step, m, heads, dv),
                dtype=conv_dtype,
                device=device,
            )
            self.compact_verify_decay = torch.zeros(
                (num_layers, max_batch, tokens_per_step, heads),
                dtype=torch.float32,
                device=device,
            )
            self.compact_verify_beta = torch.zeros(
                (num_layers, max_batch, tokens_per_step, m, heads),
                dtype=torch.float32,
                device=device,
            )
            # Pre-compile SM103 persistent TVM-FFI GDP promote kernel outside CUDA-graph capture
            # so _promotion_stream replay hits pre-warmed cubins with 0 B allocations.
            if (
                device.type == "cuda"
                and dk in (64, 128)
                and dv == 64
                and torch.cuda.is_available()
                and not torch.cuda.is_current_stream_capturing()
            ):
                try:
                    from .kernels.ssm.gdp_promote_v3_tma import (
                        dep_gdp_promote_v3_enabled,
                        warmup_sm103_gdp_promote_v3_tma,
                    )

                    if dep_gdp_promote_v3_enabled():
                        warmup_sm103_gdp_promote_v3_tma(
                            device,
                            dks=(dk,),
                            has_dummy_modes=(False, True),
                            idx_i64_modes=(False,),
                        )
                except Exception as exc:
                    logger.warning(
                        f"[Sm103GdpCompactVerifyState] GDP promote CuTe-DSL warmup skipped: {exc}"
                    )

    def reset_slots(self, slots: torch.Tensor, host_slots: list[int]) -> None:
        del slots, host_slots

    def make_layer_cache(
        self, layer_offset: int, conv: torch.Tensor, temporal: torch.Tensor
    ) -> Sm103GdpCompactLayerCache:
        return Sm103GdpCompactLayerCache(
            conv=conv,
            temporal=temporal,
            intermediate_conv_window=(
                self.intermediate_conv[layer_offset] if self.intermediate_conv is not None else None
            ),
            intermediate_ssm=None,
            compact_verify_k=(
                self.compact_verify_k[layer_offset] if self.compact_verify_k is not None else None
            ),
            compact_verify_v=(
                self.compact_verify_v[layer_offset] if self.compact_verify_v is not None else None
            ),
            compact_verify_decay=(
                self.compact_verify_decay[layer_offset]
                if self.compact_verify_decay is not None
                else None
            ),
            compact_verify_beta=(
                self.compact_verify_beta[layer_offset]
                if self.compact_verify_beta is not None
                else None
            ),
            uses_compact_verify=self.compact_verify_k is not None,
        )

    def update(self, batch: Any) -> None:
        """Promote accepted GDP SSM + conv states using compact verify replay inputs."""
        if self.intermediate_indices is None or batch.num_generations <= 0:
            return
        if (
            self.compact_verify_k is None
            or self.compact_verify_v is None
            or self.compact_verify_decay is None
            or self.compact_verify_beta is None
        ):
            return

        from .kernels.ssm.gdp_decode_fused import promote_gdp_compact_verify_states

        # For linear MTP verify, accepted_positions = num_accepted_tokens - 1, so we replay
        # k = num_accepted_tokens steps (0 when rejected / 0 accepted).
        promote_gdp_compact_verify_states(
            self._ssm_states,
            self.compact_verify_k,
            self.compact_verify_v,
            self.compact_verify_decay,
            self.compact_verify_beta,
            batch.source_state_indices,
            batch.num_accepted_tokens,
            batch.destination_state_indices,
            is_dummy_request=batch.is_dummy_request,
            stacked_ssm=self._stacked_ssm,
            max_steps=self._tokens_per_step or int(self.compact_verify_k.shape[2]),
        )
        _promote_conv_window_states(
            self._conv_states,
            self.intermediate_conv,
            batch,
            self._stacked_conv,
        )

    def shutdown(self) -> None:
        self._ssm_states = ()
        self._conv_states = ()
        self._stacked_ssm = None
        self._stacked_conv = None
        self.intermediate_ssm = None
        self.intermediate_conv = None
        self.intermediate_indices = None
        self.compact_verify_k = None
        self.compact_verify_v = None
        self.compact_verify_decay = None
        self.compact_verify_beta = None
        self._tokens_per_step = 0


def sm103_runtime_fast_hooks_enabled() -> bool:
    """Return True (SM103 certified runtime fast hooks are enabled)."""
    return True


def _parse_sm103_host_cache_gib_env() -> tuple[float | None, bool]:
    """Return default policy tuple ``(None, False)`` (caller uses ``kv_cache_config.host_cache_size``)."""
    return None, False


def _normalize_disagg_role_env() -> str | None:
    """Normalize ``TRTLLM_DISAGG_ROLE`` to ``'context'``, ``'generation'``, or ``None``."""
    raw = (os.environ.get("TRTLLM_DISAGG_ROLE", "") or "").strip().lower()
    if raw == "context" or raw.startswith("ctx"):
        return "context"
    if raw.startswith("gen"):
        return "generation"
    return None


def _is_disagg_generation_role(kv_cache_config: Any) -> bool:
    """Return True when this worker is a disaggregated generation-only (GEN) server."""
    if _normalize_disagg_role_env() == "generation":
        return True
    if kv_cache_config is not None and (
        bool(getattr(kv_cache_config, "defer_generation_only_release", False))
        or bool(getattr(kv_cache_config, "enable_disagg_completion_reservation", False))
    ):
        return True
    return False


def _clone_kv_cache_config_with_host_cache_size(kv_cache_config: Any, host_cache_size: int) -> Any:
    """Return a copy of ``kv_cache_config`` with ``host_cache_size`` updated.

    Preserves every other field verbatim — including NVMe ``disk_cache_size``,
    ``disk_cache_path``, ``disk_write_through``, ``disk_io_threads``,
    ``disk_keep_copy_after_restore``, ``disk_protected_copy_fraction``,
    ``block_reuse_config``, and ``mamba_state_config``.
    """
    if kv_cache_config is None:
        return None
    if hasattr(kv_cache_config, "model_copy"):
        return kv_cache_config.model_copy(update={"host_cache_size": int(host_cache_size)})
    if isinstance(kv_cache_config, SimpleNamespace):
        attrs = dict(vars(kv_cache_config))
        attrs["host_cache_size"] = int(host_cache_size)
        return SimpleNamespace(**attrs)
    return replace(kv_cache_config, host_cache_size=int(host_cache_size))


def _connector_registers_gpu_pages(kv_connector_manager: Any) -> bool:
    """Return True when an attached KV connector registers GPU page addresses.

    Matches ``KVCacheManagerV2.__init__`` (``kv_cache_manager_v2.py:3569-3586``): a non-capacity-only
    connector that does not accept tiers below GPU requires ``host_quota=0`` so tier migration cannot
    reassign GPU slots underneath registered addresses.
    """
    return (
        kv_connector_manager is not None
        and not bool(getattr(kv_connector_manager, "capacity_only", False))
        and getattr(kv_connector_manager, "accepts_cache_tiers_below_gpu", False) is not True
    )


def resolve_sm103_host_cache_size_override(
    kv_cache_config: Any,
    mapping: Any,
    *,
    is_draft: bool = False,
    is_estimating_kv_cache: bool = False,
    kv_connector_manager: Any = None,
    current_host_quota: int = 0,
    host_memory_limits: tuple[int, float, float] | None = None,
    sync_quota: Any = None,
) -> int | None:
    """Compute a safe per-rank ``host_cache_size`` override (bytes) for SM103 Grace Host KV.

    Applied ONLY when (all preconditions are rank-uniform config checks):
      - ``kv_cache_config`` is present with ``host_cache_size is None`` (an explicit
        ``kv_cache_config.host_cache_size`` — including ``0`` or any explicit byte budget — is
        ALWAYS respected verbatim!);
      - ``kv_cache_config.enable_disagg_completion_reservation`` is False;
      - no attached ``kv_connector_manager`` registers GPU page addresses;
      - not a separate draft manager and not an estimation-probe manager;
      - EITHER ``sm103_cache_manager`` is set to a positive number, OR
        ``sm103_cache_manager`` is unset AND ``kv_cache_config.enable_block_reuse``
        is True on a Context or Aggregated server (NOT Disagg GEN), in which case it defaults to
        ``SM103_HOST_CACHE_DEFAULT_GIB`` (``192 GiB/GPU``, opt-out via ``sm103_cache_manager``).

    Clamps strictly to:
      - ``<= 320 GiB`` per GPU (``SM103_HOST_CACHE_MAX_GIB``);
      - ``<= 0.78 * (mem_available + local_ranks * current_host_quota) / local_ranks``
        (``SM103_HOST_CACHE_MAX_MEM_SHARE``) so 4 co-located Grace GPUs can never host-OOM
        and ``expand_from_estimation`` adds back the already-resident host tier just like
        ``KVCacheManagerV2.expand_from_estimation``;
      - ``<= 0.85 * memlock_limit`` when RLIMIT_MEMLOCK is finite;
      - fleet ``ReduceOp.MIN`` across ``mapping`` ranks BEFORE deciding whether to return
        ``None`` vs. an integer override so every rank enters ``KVCacheManagerV2.__init__``
        on the exact same branch without collective deadlock or host quota divergence.
    """
    if kv_cache_config is None or is_draft or is_estimating_kv_cache:
        return None
    if getattr(kv_cache_config, "host_cache_size", None) is not None:
        return None
    if bool(getattr(kv_cache_config, "enable_disagg_completion_reservation", False)):
        return None
    if _connector_registers_gpu_pages(kv_connector_manager):
        return None

    requested_gib, was_explicit = _parse_sm103_host_cache_gib_env()
    source_desc = f"host_cache={requested_gib:g}GiB" if requested_gib is not None else ""
    if not was_explicit:
        # Safe default Grace Host KV policy on SM103 CTX / Agg servers when block reuse is enabled
        # and neither kv_cache_config.host_cache_size nor sm103_cache_manager is set.
        if not bool(getattr(kv_cache_config, "enable_block_reuse", False)):
            return None
        if _is_disagg_generation_role(kv_cache_config):
            return None
        requested_gib = SM103_HOST_CACHE_DEFAULT_GIB
        source_desc = f"default({SM103_HOST_CACHE_DEFAULT_GIB:g}GiB)"
    elif requested_gib is None:
        return None

    capped_gib = min(requested_gib, SM103_HOST_CACHE_MAX_GIB)
    candidates: list[int] = [int(capped_gib * _GIB_BYTES)]

    if host_memory_limits is None:
        try:
            from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
                get_host_memory_limits,
            )
        except (ImportError, ModuleNotFoundError):
            host_memory_limits = None
        else:
            limits = get_host_memory_limits(mapping)
            host_memory_limits = (
                int(limits.local_ranks),
                float(limits.mem_available),
                float(limits.memlock_limit),
            )

    resident_host_quota = max(0, int(current_host_quota))
    local_blocked = False
    if host_memory_limits is not None:
        local_ranks, mem_available, memlock_limit = host_memory_limits
        local_ranks = max(1, int(local_ranks))
        effective_mem_available = mem_available
        if math.isfinite(effective_mem_available) and resident_host_quota > 0:
            effective_mem_available += local_ranks * resident_host_quota
        if math.isfinite(effective_mem_available) and effective_mem_available > 0.0:
            candidates.append(
                int(effective_mem_available / local_ranks * SM103_HOST_CACHE_MAX_MEM_SHARE)
            )
        elif effective_mem_available <= 0.0 or math.isnan(effective_mem_available):
            local_blocked = True
        if math.isfinite(memlock_limit) and memlock_limit > 0.0:
            candidates.append(int(memlock_limit * SM103_HOST_CACHE_MAX_MEMLOCK_SHARE))
        elif memlock_limit <= 0.0 or math.isnan(memlock_limit):
            local_blocked = True

    # Never early-return before the fleet-wide ReduceOp.MIN collective! Clamp rank-locally to 0
    # so every rank participates in _sync_host_tier_quota and makes an identical post-collective
    # override-vs-None decision (preventing multi-rank collective deadlocks & quota divergence).
    target_bytes = 0 if local_blocked else max(0, min(candidates))

    if sync_quota is not None:
        target_bytes = int(sync_quota(target_bytes, mapping))
    elif mapping is not None and int(getattr(mapping, "world_size", 1)) > 1:
        try:
            from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
                _sync_host_tier_quota,
            )
        except (ImportError, ModuleNotFoundError):
            pass
        else:
            target_bytes = int(_sync_host_tier_quota(target_bytes, mapping))

    if target_bytes <= 0:
        return None

    logger.info(
        f"[Sm103MidchunkCacheManager] {source_desc} -> "
        f"clamped host_cache_size={target_bytes / _GIB_BYTES:.2f}GiB "
        f"(cap={SM103_HOST_CACHE_MAX_GIB:g}GiB, share<={SM103_HOST_CACHE_MAX_MEM_SHARE:.2f})"
    )
    return int(target_bytes)


def _sm103_priority_constants() -> tuple[int, int, int, type | None]:
    """Return ``(PAGE_PRIORITY_MIN, PAGE_PRIORITY_DEFAULT, DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY, AttnLifeCycle)``."""
    p_min = _FALLBACK_PAGE_PRIORITY_MIN
    p_default = _FALLBACK_PAGE_PRIORITY_DEFAULT
    cold_floor = _FALLBACK_COLD_TIER_OFFLOAD_MIN_PRIORITY
    attn_lc_cls: type | None = None
    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            PAGE_PRIORITY_DEFAULT,
            PAGE_PRIORITY_MIN,
        )

        p_min = int(PAGE_PRIORITY_MIN)
        p_default = int(PAGE_PRIORITY_DEFAULT)
    except Exception:
        pass
    try:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import (
            DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY,
            AttnLifeCycle,
        )

        cold_floor = int(DEFAULT_COLD_TIER_OFFLOAD_MIN_PRIORITY)
        attn_lc_cls = AttnLifeCycle
    except Exception:
        pass
    return p_min, p_default, cold_floor, attn_lc_cls


def sm103_host_ssm_endpoint_only_enabled(kv_cache_config: Any) -> bool:
    """Return True when ``kv_cache_config.mamba_state_config.cold_tier_states_per_request`` is set."""
    state_cfg = getattr(kv_cache_config, "mamba_state_config", None)
    return getattr(state_cfg, "cold_tier_states_per_request", None) is not None


def _parse_sm103_gpu_ssm_states_env() -> tuple[int | None, bool]:
    """Return default policy tuple ``(None, False)`` (applies SM103 default 4 states/req with cold tier)."""
    return None, False


def _kv_cache_config_has_cold_tier(kv_cache_config: Any) -> bool:
    """Return True when ``kv_cache_config`` provisions any Host, Disk, or Remote cold KV tier."""
    if kv_cache_config is None:
        return False
    host_sz = getattr(kv_cache_config, "host_cache_size", None)
    if host_sz is not None and int(host_sz) > 0:
        return True
    disk_sz = getattr(kv_cache_config, "disk_cache_size", None)
    if disk_sz is not None and int(disk_sz) > 0:
        return True
    remote_cfg = getattr(kv_cache_config, "remote_cache_config", None)
    if remote_cfg is not None and getattr(remote_cfg, "level", None) is not None:
        return True
    return False


def resolve_sm103_gpu_ssm_states_cap(
    kv_cache_config: Any,
    *,
    has_cold_tier: bool | None = None,
) -> int | None:
    """Return the GPU-tier SSM typical-request state cap, or ``None`` to keep legacy V2 sizing.

    Active when ``kv_cache_config.enable_block_reuse`` is True AND either:
      - ``sm103_cache_manager`` is explicitly set to a positive integer ``N``; OR
      - ``sm103_cache_manager`` is unset AND a cold tier exists (Host/Disk/Remote)
        or ``mamba_state_config.cold_tier_states_per_request`` is configured, defaulting to
        ``SM103_GPU_SSM_STATES_DEFAULT`` (``4``: 1 live + 1 endpoint + 2 midchunk/branch anchors).

    Explicit ``sm103_cache_manager`` (or ``off``) disables the cap cleanly.
    """
    if kv_cache_config is None or not bool(getattr(kv_cache_config, "enable_block_reuse", False)):
        return None
    env_val, was_explicit = _parse_sm103_gpu_ssm_states_env()
    if was_explicit:
        return env_val
    state_cfg = getattr(kv_cache_config, "mamba_state_config", None)
    has_cold_states = getattr(state_cfg, "cold_tier_states_per_request", None) is not None
    cold_active = (
        bool(has_cold_tier)
        if has_cold_tier is not None
        else _kv_cache_config_has_cold_tier(kv_cache_config)
    )
    if cold_active or has_cold_states:
        return SM103_GPU_SSM_STATES_DEFAULT
    return None


@dataclass
class _GdpMidchunkCheckpoint:
    """One reserved pending SSM/conv snapshot page inside an active context step."""

    point: int
    offset: int
    slot: int
    # V2 owns at most one pending SSM snapshot slot per native _KVCache handle.
    # Additional interior checkpoints in the same chunk borrow a temporary handle
    # from the same pool until update_context_resources copies & commits them.
    owner: Any


@dataclass(frozen=True)
class MidchunkSegment:
    """One packed FlashInfer GDN sub-segment spanning ``[lo, hi)`` of each active sequence.

    All sequences with remaining tokens in this segment step together in a single
    ``flashinfer.chunk_gated_delta_rule`` call. Sequences whose segment ends at an
    interior snapshot write their post-segment FP32 state into ``snap_slots[k]``;
    sequences reaching their full chunk end write into ``live_slots[req_idx]``.
    """

    # Context batch indices (in ``0..num_ctx-1``) participating in this sub-segment.
    req_indices: tuple[int, ...]
    # Half-open token spans ``(tok_lo, tok_hi)`` in the flat packed ``[T_ctx, ...]`` buffer.
    token_spans: tuple[tuple[int, int], ...]
    # Destination SSM pool slot for each participating sequence at the end of this segment.
    # Interior snapshot -> ``snap_slot``; final segment of the sequence -> ``live_slot`` (or -1).
    dst_slots: tuple[int, ...]
    # True for participating sequences that are finishing an interior snapshot (not their live end).
    is_interior_snapshot: tuple[bool, ...]
    # Packed substep ``cu_seqlens`` (multiplied by M=3) on host for FlashInfer.
    cu_seqlens_3x_cpu: tuple[int, ...]
    max_seqlen_3x: int
    # True when this segment covers every active token contiguously (zero gather/scatter copy
    # needed on ``q/k/v/alpha/beta/out`` — we can slice ``q_pack[lo*3 : hi*3]`` directly!).
    is_contiguous_slice: bool
    contiguous_tok_lo: int
    contiguous_tok_hi: int


@dataclass
class MidchunkSnapshotPlan:
    """Per-step immutable plan shared across all 40 GDP layers in one prefill forward.

    Attributes:
        snapshots: Sorted tuples ``(req_idx, local_tok_offset, snap_slot)`` for every
            interior snapshot captured in this context step.
        seq_lengths: Context chunk token length per request ``[num_ctx]``.
        seq_starts: Prefix sums ``[0, len_0, len_0 + len_1, ...]`` of ``seq_lengths``.
        segments: Ordered sub-segments that partition every context sequence's chunk at
            its interior snapshot offsets so FlashInfer GDN runs once per segment wave
            while packing ``q/k/v/alpha/beta`` only ONCE for the full chunk.
        single_pass: Optional ``SinglePassCheckpointSpec`` enabling 1-kernel native
            FlashInfer ``checkpoint_every_n_tokens`` capture when all interior snapshots
            sit on a uniform 64-substep-aligned cadence (e.g. every 1,024 tokens).
    """

    snapshots: tuple[tuple[int, int, int], ...]
    seq_lengths: tuple[int, ...]
    seq_starts: tuple[int, ...]
    segments: tuple[MidchunkSegment, ...]
    _conv_meta_cache: dict[
        torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = field(default_factory=dict, repr=False, compare=False)
    _seg_tensor_cache: dict[
        tuple[torch.device, int],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None],
    ] = field(default_factory=dict, repr=False, compare=False)
    _single_pass_tensor_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def num_snapshots(self) -> int:
        return len(self.snapshots)

    @classmethod
    def build(
        cls,
        snapshots: Sequence[tuple[int, int, int]],
        seq_lengths: Sequence[int],
        *,
        live_slots: Sequence[int] | None = None,
        substeps_per_token: int = 3,
    ) -> MidchunkSnapshotPlan | None:
        """Build a step-shared ``MidchunkSnapshotPlan`` from ``(req_idx, local_tok_offset, snap_slot)``.

        Args:
            snapshots: Sequence of ``(req_idx, local_tok_offset, snap_slot)`` tuples where
                ``0 < local_tok_offset < seq_lengths[req_idx]``.
            seq_lengths: Token length of each context request in this step.
            live_slots: Optional per-request live SSM slots; if provided, each request's final
                segment records its live slot in ``dst_slots`` (otherwise ``-1`` as sentinel,
                resolved against the ``slots`` tensor passed to ``gdp_prefill_flashinfer_chunk``).
            substeps_per_token: Expanded GDN substeps per token (``M=3`` for Mistral 5 Flash).
        """
        if not snapshots:
            return None

        lengths = tuple(int(v) for v in seq_lengths)
        num_ctx = len(lengths)
        starts_list = [0]
        for length in lengths:
            starts_list.append(starts_list[-1] + length)
        starts = tuple(starts_list)

        # Group and sort interior snapshots per request by ascending local token offset.
        by_req: dict[int, list[tuple[int, int]]] = {}
        normalized: list[tuple[int, int, int]] = []
        for req_idx, local_off, snap_slot in snapshots:
            r = int(req_idx)
            off = int(local_off)
            slot = int(snap_slot)
            if not (0 <= r < num_ctx):
                raise ValueError(f"Snapshot req_idx={r} out of range for num_ctx={num_ctx}")
            if not (0 < off < lengths[r]):
                raise ValueError(
                    f"Interior snapshot offset={off} must satisfy 0 < offset < len={lengths[r]} "
                    f"for req_idx={r}"
                )
            by_req.setdefault(r, []).append((off, slot))

        for r in sorted(by_req):
            pts = sorted(by_req[r], key=lambda item: item[0])
            # Deduplicate identical offsets while preserving order if ever supplied.
            deduped: list[tuple[int, int]] = []
            for off, slot in pts:
                if deduped and deduped[-1][0] == off:
                    deduped[-1] = (off, slot)
                else:
                    deduped.append((off, slot))
            by_req[r] = deduped
            for off, slot in deduped:
                normalized.append((r, off, slot))

        # Partition each request's [0, len_r) interval into sub-intervals ending at each
        # interior snapshot offset and finally at len_r.
        # per_req_pieces[r] = [(lo_local, hi_local, dst_slot_or_sentinel, is_interior), ...]
        per_req_pieces: list[list[tuple[int, int, int, bool]]] = []
        max_waves = 0
        for r in range(num_ctx):
            length = lengths[r]
            if length == 0:
                per_req_pieces.append([])
                continue
            pieces: list[tuple[int, int, int, bool]] = []
            cursor = 0
            for off, slot in by_req.get(r, ()):
                pieces.append((cursor, off, slot, True))
                cursor = off
            live_slot = int(live_slots[r]) if live_slots is not None else -1
            pieces.append((cursor, length, live_slot, False))
            per_req_pieces.append(pieces)
            if len(pieces) > max_waves:
                max_waves = len(pieces)

        segments: list[MidchunkSegment] = []
        for wave in range(max_waves):
            req_indices: list[int] = []
            token_spans: list[tuple[int, int]] = []
            dst_slots: list[int] = []
            is_interior: list[bool] = []
            cu_3x = [0]
            max_len_3x = 0
            for r in range(num_ctx):
                if wave >= len(per_req_pieces[r]):
                    continue
                lo_local, hi_local, dst_slot, interior = per_req_pieces[r][wave]
                lo_global = starts[r] + lo_local
                hi_global = starts[r] + hi_local
                seg_len = hi_global - lo_global
                req_indices.append(r)
                token_spans.append((lo_global, hi_global))
                dst_slots.append(dst_slot)
                is_interior.append(interior)
                step_len_3x = seg_len * substeps_per_token
                cu_3x.append(cu_3x[-1] + step_len_3x)
                if step_len_3x > max_len_3x:
                    max_len_3x = step_len_3x

            # A wave forms a single contiguous slice of the packed [T_ctx, ...] buffer iff
            # there is at least one span and adjacent spans abut (span[k].hi == span[k+1].lo).
            contiguous = bool(token_spans) and all(
                token_spans[k][1] == token_spans[k + 1][0] for k in range(len(token_spans) - 1)
            )
            c_lo = token_spans[0][0] if contiguous else 0
            c_hi = token_spans[-1][1] if contiguous else 0
            segments.append(
                MidchunkSegment(
                    req_indices=tuple(req_indices),
                    token_spans=tuple(token_spans),
                    dst_slots=tuple(dst_slots),
                    is_interior_snapshot=tuple(is_interior),
                    cu_seqlens_3x_cpu=tuple(cu_3x),
                    max_seqlen_3x=max_len_3x,
                    is_contiguous_slice=contiguous,
                    contiguous_tok_lo=c_lo,
                    contiguous_tok_hi=c_hi,
                )
            )

        return cls(
            snapshots=tuple(normalized),
            seq_lengths=lengths,
            seq_starts=starts,
            segments=tuple(segments),
        )

    def get_single_pass_tensors(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return cached ``(checkpoint_cu_starts_i64, scatter_slots_i32)`` on ``device``."""
        spec = self.single_pass
        if spec is None:
            return None
        cached = self._single_pass_tensor_cache.get(device)
        if cached is not None:
            return cached
        pin = device.type == "cuda" and prefer_pinned()

        def _to_dev(values: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
            host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=pin)
            return host.to(device, non_blocking=pin) if device.type != "cpu" else host

        packed = (
            _to_dev(spec.checkpoint_cu_starts_cpu, torch.int64),
            _to_dev(spec.scatter_slots_cpu, torch.int32),
        )
        self._single_pass_tensor_cache[device] = packed
        return packed

    def get_conv_snapshot_tensors(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached ``(req_idx_i32, seq_start_i32, local_off_i32, snap_slot_i32)`` on ``device``."""
        cached = self._conv_meta_cache.get(device)
        if cached is not None:
            return cached
        req_ids = [r for r, _, _ in self.snapshots]
        seq_starts = [self.seq_starts[r] for r, _, _ in self.snapshots]
        local_offs = [off for _, off, _ in self.snapshots]
        snap_slots = [slot for _, _, slot in self.snapshots]
        pin = device.type == "cuda" and prefer_pinned()

        def _to_dev(values: list[int]) -> torch.Tensor:
            host = torch.tensor(values, dtype=torch.int32, device="cpu", pin_memory=pin)
            return host.to(device, non_blocking=pin) if device.type != "cpu" else host

        packed = (_to_dev(req_ids), _to_dev(seq_starts), _to_dev(local_offs), _to_dev(snap_slots))
        self._conv_meta_cache[device] = packed
        return packed

    def get_segment_tensors(
        self, wave_idx: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return cached ``(cu_3x_i32, req_idx_i64, snap_slots_i32, tok_gather_i64)`` on ``device``.

        ``snap_slots_i32`` holds the interior snapshot slot for sequences finishing an interior
        snapshot on this wave and ``-1`` for sequences finishing their live end (which scatter
        into ``live_slots`` at the end of the wave). ``tok_gather_i64`` is ``None`` when the
        wave is a contiguous slice of the packed chunk; otherwise it holds the 3x substep row
        indices to gather/scatter for non-contiguous multi-request waves.
        """
        key = (device, wave_idx)
        cached = self._seg_tensor_cache.get(key)
        if cached is not None:
            return cached
        seg = self.segments[wave_idx]
        pin = device.type == "cuda" and prefer_pinned()

        def _to_dev(values: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
            host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=pin)
            return host.to(device, non_blocking=pin) if device.type != "cpu" else host

        cu_3x_i32 = _to_dev(seg.cu_seqlens_3x_cpu, torch.int32)
        req_idx_i64 = _to_dev(seg.req_indices, torch.int64)
        snap_slots = [
            slot if interior else -1
            for slot, interior in zip(seg.dst_slots, seg.is_interior_snapshot)
        ]
        snap_slots_i32 = _to_dev(snap_slots, torch.int32)
        substep_gather_i64: torch.Tensor | None = None
        if not seg.is_contiguous_slice:
            sub_indices: list[int] = []
            for lo, hi in seg.token_spans:
                sub_indices.extend(range(lo * 3, hi * 3))
            substep_gather_i64 = _to_dev(sub_indices, torch.int64)

        result = (cu_3x_i32, req_idx_i64, snap_slots_i32, substep_gather_i64)
        self._seg_tensor_cache[key] = result
        return result


class Sm103MidchunkCacheManager(Mistral5FlashCacheManager):
    """SM103 Mistral 5 Flash KV/GDP cache manager supporting mid-chunk 1,024-token snapshots.

    Subclasses ``Mistral5FlashCacheManager`` so ``model_declared_kv_cache_manager_cls``
    accepts it directly via ``RuntimeHooks(kv_cache_manager_cls=Sm103MidchunkCacheManager)``.
    """

    _supports_periodic_conversation_snapshots = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._midchunk_enabled = False
        self._midchunk_alignment = SM103_MIDCHUNK_SNAPSHOT_ALIGNMENT
        self._gdp_checkpoints: dict[int, list[_GdpMidchunkCheckpoint]] = {}
        self._gdp_fetched: set[int] = set()
        self._gdp_midchunk_snapshots_taken_total = 0
        self._gdp_midchunk_snapshots_skipped_total = 0
        self._active_midchunk_plan: MidchunkSnapshotPlan | None = None
        self._fast_block_offsets_guard = FastBlockOffsetsGuard()
        # Resolve GDP Householder step count M before super().__init__ calls _initialize_spec_state().
        model_cfg = kwargs.get("model_config")
        pre_cfg = getattr(model_cfg, "pretrained_config", None) if model_cfg is not None else None
        text_cfg = getattr(pre_cfg, "text_config", None) or pre_cfg
        self._gdp_householder_steps = int(getattr(text_cfg, "gdp_num_householder", 3) or 3)
        kv_cache_config = kwargs.get("kv_cache_config")
        override_host_bytes = resolve_sm103_host_cache_size_override(
            kv_cache_config,
            kwargs.get("mapping"),
            is_draft=bool(kwargs.get("is_draft", False)),
            is_estimating_kv_cache=bool(kwargs.get("is_estimating_kv_cache", False)),
            kv_connector_manager=kwargs.get("kv_connector_manager"),
        )
        if override_host_bytes is not None and kv_cache_config is not None:
            kwargs["kv_cache_config"] = _clone_kv_cache_config_with_host_cache_size(
                kv_cache_config, override_host_bytes
            )
        super().__init__(*args, **kwargs)
        self._midchunk_enabled = self._resolve_midchunk_enabled()

    @override
    def _initialize_spec_state(self) -> Any:
        """Select compact zero-snapshot GDP verify state unless disabled by env toggle."""
        spec_config = getattr(self, "spec_config", None)
        if spec_config is None:
            return None
        if (
            sm103_gdp_compact_verify_enabled()
            and not bool(getattr(self, "is_draft", False))
            and not bool(getattr(spec_config, "use_dynamic_tree", False))
        ):
            return Sm103GdpCompactVerifyState(
                householder_steps=int(getattr(self, "_gdp_householder_steps", 3))
            )
        return super()._initialize_spec_state()

    @property
    def uses_compact_gdp_verify(self) -> bool:
        """Whether this cache manager uses SM103 compact zero-snapshot verify."""
        state = getattr(self, "_speculative_state", None)
        return bool(getattr(state, "uses_compact_verify", False))

    @override
    def expand_from_estimation(
        self,
        kv_cache_config: Any,
        *,
        max_seq_len: int,
    ) -> bool:
        current_host_quota = 0
        py_cfg = getattr(self, "kv_cache_manager_py_config", None)
        tiers = getattr(py_cfg, "cache_tiers", None) or ()
        impl = getattr(self, "impl", None)
        if len(tiers) > 1 and impl is not None and hasattr(impl, "get_quota"):
            try:
                from tensorrt_llm.runtime.kv_cache_manager_v2 import CACHE_LEVEL1

                current_host_quota = max(0, int(impl.get_quota(CACHE_LEVEL1)))
            except (ImportError, ModuleNotFoundError):
                current_host_quota = max(0, int(impl.get_quota(1)))
        override_host_bytes = resolve_sm103_host_cache_size_override(
            kv_cache_config,
            getattr(self, "mapping", None),
            is_draft=bool(getattr(self, "is_draft", False)),
            is_estimating_kv_cache=False,
            kv_connector_manager=getattr(self, "kv_connector_manager", None),
            current_host_quota=current_host_quota,
        )
        if override_host_bytes is not None and kv_cache_config is not None:
            kv_cache_config = _clone_kv_cache_config_with_host_cache_size(
                kv_cache_config, override_host_bytes
            )
        return super().expand_from_estimation(kv_cache_config, max_seq_len=max_seq_len)

    def _resolve_midchunk_enabled(self) -> bool:
        """Enable mid-chunk GDP snapshots on target managers with block reuse when toggle is ON."""
        return (
            sm103_midchunk_snapshots_enabled()
            and bool(getattr(self, "enable_block_reuse", False))
            and not bool(getattr(self, "is_draft", False))
        )

    @property
    def midchunk_enabled(self) -> bool:
        """Whether mid-chunk GDP snapshot capture is currently active on this manager."""
        return (
            bool(getattr(self, "_midchunk_enabled", False)) and sm103_midchunk_snapshots_enabled()
        )

    @property
    def active_midchunk_plan(self) -> MidchunkSnapshotPlan | None:
        """Latest ``MidchunkSnapshotPlan`` prepared for the running context step, if any."""
        return getattr(self, "_active_midchunk_plan", None)

    @override
    def _num_ssm_states_per_typical_request(
        self,
        capacity: int,
        kv_cache_config: Any,
    ) -> int:
        """Cap GPU-tier typical-request SSM states to prevent periodic-snapshot HBM starvation.

        ``MambaHybridCacheManagerV2._build_cache_config`` computes GPU pool split ratios from
        ``_num_ssm_states_per_typical_request(avg_seq_len, kv_cache_config)``, while
        ``cold_tier_states_per_request`` only adjusts cold tiers. With ML5's mandatory
        ``periodic_snapshot_interval=1024`` and ``avg_seq_len=65536``, stock V2 models 65 SSM
        states/req (3,669 MiB SSM vs 567 MiB Attn KV = 86.6% SSM HBM!), starving GPU Attention KV
        to ~21.7–27.9 GiB even though ``_context_priority_callback`` already assigns interior
        periodic snapshots priority 29 (<30) so they drop immediately on GPU eviction.

        Capping to ``min(base_states, cap)`` (default ``cap=4``: 1 live + 1 endpoint + 2
        midchunk/branch anchors, gated by ``sm103_cache_manager``, rollback
        ``=0``) boosts DEP8 CTX GPU Attention KV 5.34x–5.79x (27.9 -> 149–163 GiB) while keeping
        ``ssm_floor_slots = max_resident + dummy`` strictly enforced by ``_build_cache_config``.
        """
        base_states = int(super()._num_ssm_states_per_typical_request(capacity, kv_cache_config))
        if bool(getattr(self, "is_draft", False)) or base_states <= 1:
            return base_states
        py_cfg = getattr(self, "kv_cache_manager_py_config", None)
        tiers = getattr(py_cfg, "cache_tiers", None)
        has_cold = (
            (len(tiers) > 1)
            if tiers is not None
            else (
                getattr(self, "_build_config_num_tiers", 1) > 1
                or _kv_cache_config_has_cold_tier(kv_cache_config)
            )
        )
        cap = resolve_sm103_gpu_ssm_states_cap(kv_cache_config, has_cold_tier=has_cold)
        if cap is None or base_states <= cap:
            return base_states
        logger.info_once(
            f"[Sm103MidchunkCacheManager] GPU SSM typical-request state cap active: "
            f"{base_states} -> {cap} states/req (capacity={capacity}, "
            f"gpu_ssm_states_per_req={cap})",
            key="sm103_gpu_ssm_states_cap",
        )
        return int(cap)

    @override
    def _build_cache_config(self, config: Any) -> Any:
        """Record actual ``len(config.cache_tiers)`` before ``super()._build_cache_config`` calls
        ``_num_ssm_states_per_typical_request`` so auto-provisioned Host/Disk cold tiers are
        detected even when ``kv_cache_config.host_cache_size is None``."""
        tiers = getattr(config, "cache_tiers", None)
        self._build_config_num_tiers = len(tiers) if tiers is not None else 1
        try:
            return super()._build_cache_config(config)
        finally:
            self._build_config_num_tiers = 1

    def _is_host_ssm_endpoint_only_active(self) -> bool:
        """Whether cold-tier SSM endpoint-only priority filtering applies on this manager."""
        if (
            bool(getattr(self, "is_draft", False))
            or not bool(getattr(self, "enable_block_reuse", False))
            or int(getattr(self, "local_num_mamba_layers", 0)) <= 0
        ):
            return False
        kv_cfg = getattr(self, "kv_cache_config", None)
        return sm103_host_ssm_endpoint_only_enabled(kv_cfg)

    @override
    def _context_priority_callback(self, req: Any) -> Any:
        """Prioritize conversation endpoints & branch anchors over interior periodic SSM checkpoints.

        When cold-tier SSM endpoint-only filtering is active (default ON whenever
        ``kv_cache_config.mamba_state_config.cold_tier_states_per_request`` is set, or forced via
        ``sm103_cache_manager``):
          - Attention/indexer KV pages keep ``PAGE_PRIORITY_DEFAULT`` (35) so full prompt KV
            offloads cleanly to Grace Host RAM.
          - Conversation terminal endpoint SSM page receives ``min(100, PAGE_PRIORITY_DEFAULT + 20)``
            (55) so it offloads cleanly to Host and is retained ahead of everything else.
          - Explicit branch / waiter / configured from-start / from-end SSM anchors receive
            ``min(100, PAGE_PRIORITY_DEFAULT + 10)`` (45) so subagent forks and explicit anchors
            offload cleanly to Host.
          - Interior periodic checkpoints (e.g. 1,024-token periodic snapshots) receive
            ``max(PAGE_PRIORITY_MIN, cold_tier_offload_min_priority - 1)`` (29 < 30), staying
            resident on GPU (L0) while hot and being dropped cleanly on GPU eviction instead of
            thrashing Host (L1) SSM slots.
        """
        if not self._is_host_ssm_endpoint_only_active() or getattr(req, "is_dummy", False):
            return super()._context_priority_callback(req)

        p_min, p_default, default_cold_floor, attn_lc_cls = _sm103_priority_constants()
        kv_cfg = getattr(self, "kv_cache_config", None)
        floor = getattr(kv_cfg, "cold_tier_offload_min_priority", None)
        if floor is None:
            floor = default_cold_floor
        floor = int(floor)

        endpoint_priority = min(100, p_default + 20)
        branch_priority = min(100, p_default + 10)
        intermediate_priority = max(p_min, floor - 1) if floor > p_min else p_min

        block_size = max(1, int(getattr(self, "tokens_per_block", 64)))
        prompt_len = max(1, int(getattr(req, "prompt_len", block_size)))
        state_cfg = getattr(kv_cfg, "mamba_state_config", None)
        periodic_interval = int(getattr(state_cfg, "periodic_snapshot_interval", 0) or 0)
        from_start_points = frozenset(
            int(p)
            for p in (getattr(state_cfg, "additional_snapshot_offsets_from_start", None) or ())
        )
        from_end_offsets = tuple(
            int(off)
            for off in (getattr(state_cfg, "additional_snapshot_offsets_from_end", None) or ())
            if int(off) > 0
        )
        from_end_blocks = frozenset(
            (prompt_len - off - 1) // block_size for off in from_end_offsets if prompt_len - off > 0
        )
        from_start_blocks = frozenset((p - 1) // block_size for p in from_start_points if p > 0)

        rid = getattr(req, "py_request_id", None)

        def _all_snapshot_points() -> tuple[int, ...]:
            visible = getattr(req, "expect_snapshot_points", None) or ()
            hidden = getattr(req, "py_gdp_internal_points", None) or ()
            if hidden:
                return tuple(visible) + tuple(hidden)
            return tuple(visible)

        def _endpoint_block() -> int:
            pts = _all_snapshot_points()
            # Use the highest actually-committed SSM snapshot point <= prompt_len so non-1024-aligned
            # prompts (e.g. prompt_len=5000 with periodic_snapshot_interval=1024 -> last committed
            # snapshot at 4096) assign endpoint_priority (55) to their terminal committed snapshot
            # rather than computing (prompt_len - 1) // block_size and dropping every snapshot!
            terminal = max((int(p) for p in pts if 0 < int(p) <= prompt_len), default=prompt_len)
            return max(0, (terminal - 1) // block_size)

        def _is_attention_life_cycle(life_cycle: Any) -> bool:
            if attn_lc_cls is not None:
                return isinstance(life_cycle, attn_lc_cls)
            return type(life_cycle).__name__ == "AttnLifeCycle"

        def _ssm_priority(ordinal: int) -> int:
            end_block = _endpoint_block()
            if ordinal >= end_block:
                return endpoint_priority

            # Explicit branch and inflight-waiter anchors (dynamically looked up on ``self``
            # because ``_waiter_snapshot_points`` starts as None at create_kv_cache time and is
            # lazily replaced with a new dict by ``_add_waiter_snapshot_point``).
            if rid is not None:
                branch_map = getattr(self, "_branch_snapshot_points", None)
                if branch_map:
                    branch_pt = branch_map.get(rid)
                    if (
                        branch_pt is not None
                        and branch_pt > 0
                        and (branch_pt - 1) // block_size == ordinal
                    ):
                        return branch_priority
                waiter_map = getattr(self, "_waiter_snapshot_points", None)
                if waiter_map:
                    waiter_pts = waiter_map.get(rid)
                    if waiter_pts and any(
                        wp > 0 and (wp - 1) // block_size == ordinal for wp in waiter_pts
                    ):
                        return branch_priority

            # Explicit configured from-start / from-end anchors.
            if ordinal in from_start_blocks or ordinal in from_end_blocks:
                return branch_priority

            # Any non-periodic explicit snapshot point on this block (even when sharing a 64-token
            # block with a periodic boundary, e.g. explicit anchor 1000 on block 15 with tok_end=1024).
            pts = _all_snapshot_points()
            if any(
                p > 0
                and (p - 1) // block_size == ordinal
                and not (periodic_interval and p % periodic_interval == 0)
                for p in pts
            ):
                return branch_priority

            # Interior periodic checkpoint -> drop on GPU eviction instead of thrashing Host SSM slots.
            return intermediate_priority

        def priority(ordinal: int, life_cycle: Any) -> int:
            if _is_attention_life_cycle(life_cycle):
                return p_default
            return _ssm_priority(int(ordinal))

        return priority

    @staticmethod
    def _restore_snapshot_points(req: Any) -> None:
        """Merge hidden interior points from ``req.py_gdp_internal_points`` back into ``expect_snapshot_points``."""
        hidden = getattr(req, "py_gdp_internal_points", None)
        if hidden:
            existing = getattr(req, "expect_snapshot_points", None) or ()
            req.expect_snapshot_points = sorted(set(existing).union(hidden))
            req.py_gdp_internal_points = None

    @override
    def prepare_expect_snapshot_points(self, requests: list[Any]) -> None:
        if not self.midchunk_enabled:
            super().prepare_expect_snapshot_points(requests)
            return
        for req in requests:
            req.py_gdp_internal_points = None
        super().prepare_expect_snapshot_points(requests)

    def _is_attention_dp_rank(self) -> bool:
        mapping = getattr(self, "mapping", None)
        return bool(getattr(mapping, "enable_attention_dp", False))

    def _effective_midchunk_max_tokens(self) -> int | None:
        return resolve_dep_midchunk_max_tokens(is_attention_dp=self._is_attention_dp_rank())

    @override
    def prepare_context_cache(self, req: Any, reuse_limit: int | None = None) -> int | None:
        if not self.midchunk_enabled:
            return super().prepare_context_cache(req, reuse_limit)

        self._restore_snapshot_points(req)
        reused = super().prepare_context_cache(req, reuse_limit)
        if reused is None or getattr(req, "is_dummy_request", False):
            return reused
        if getattr(req, "is_disagg_generation_init_state", False):
            return reused

        start = reused if req.is_first_context_chunk else req.context_current_position
        points = list(getattr(req, "expect_snapshot_points", ()) or ())
        interior = [p for p in points if start < p < req.prompt_len]
        alignment = int(getattr(self, "_midchunk_alignment", SM103_MIDCHUNK_SNAPSHOT_ALIGNMENT))
        max_chunk_tokens = self._effective_midchunk_max_tokens()
        # Optional per-request cap (e.g. 4096 tokens on DEP): keep the first snapshot point at
        # or beyond ``start + max_chunk_tokens`` visible in ``expect_snapshot_points`` so
        # ``_get_forced_context_chunk_size`` caps the step at that boundary cleanly while still
        # letting single-pass mid-chunk checkpointing span the interior snapshots below it!
        cap_stop: int | None = None
        if max_chunk_tokens is not None and interior:
            cap_limit = start + max_chunk_tokens
            cap_stop = next((p for p in interior if p >= cap_limit), None)
            if cap_stop is not None and cap_stop == interior[0]:
                # No interior point falls strictly before cap_stop (e.g. cap == 1024):
                # keep every snapshot point untouched so _get_forced_context_chunk_size stops at cap_stop.
                req.py_midchunk_snapshot_alignment = None
                req.py_midchunk_pass_point = None
                return reused

        passable_interior = (
            [p for p in interior if p < cap_stop] if cap_stop is not None else interior
        )
        first = next((p for p in passable_interior if (p - start) % alignment == 0), None)
        # [M2] When capped and every interior point before cap_stop is non-64-aligned (first is None),
        # disable alignment-based pass-through so _get_forced_context_chunk_size cannot treat a
        # sole visible cap_stop (with (cap_stop - start) % 64 == 0) as passable and bypass the cap.
        req.py_midchunk_snapshot_alignment = (
            None if (cap_stop is not None and first is None) else alignment
        )
        req.py_midchunk_pass_point = first
        # Move interior snapshot points out of expect_snapshot_points so
        # _get_forced_context_chunk_size does not chop the prefill into 1,024-token chunks.
        # When `first` is aligned, keeping only `first` (plus optional `cap_stop` and any
        # terminal >= prompt_len) lets the scheduler pass `first` cleanly and schedule up to
        # ``cap_stop`` (if capped) or ``prompt_len`` / ``max_num_tokens``.
        hidden_interior = (
            [p for p in passable_interior if p != first] if cap_stop is not None else interior
        )
        if passable_interior and (
            cap_stop is not None or len(passable_interior) > 1 or first is None
        ):
            req.py_gdp_internal_points = hidden_interior if cap_stop is not None else interior
            req.expect_snapshot_points = [
                p
                for p in points
                if p <= start
                or p >= req.prompt_len
                or p == first
                or (cap_stop is not None and p >= cap_stop)
            ]
        return reused

    @override
    def _apply_branch_snapshot_point(
        self, request: Any, context_current_position: int | None = None
    ) -> None:
        if not self.midchunk_enabled:
            super()._apply_branch_snapshot_point(request, context_current_position)
            return
        self._restore_snapshot_points(request)
        super()._apply_branch_snapshot_point(request, context_current_position)

    @override
    def _merge_waiter_snapshot_points(self, request: Any) -> None:
        if not self.midchunk_enabled:
            super()._merge_waiter_snapshot_points(request)
            return
        self._restore_snapshot_points(request)
        super()._merge_waiter_snapshot_points(request)

    @override
    def _format_branch_snapshot_counters(self) -> str:
        counters = super()._format_branch_snapshot_counters()
        if not getattr(self, "_midchunk_enabled", False):
            return counters
        return (
            f"{counters} "
            f"gdp_midchunk_snapshots_taken={self._gdp_midchunk_snapshots_taken_total} "
            f"gdp_midchunk_snapshots_skipped={self._gdp_midchunk_snapshots_skipped_total}"
        )

    def _release_checkpoints(self, rid: int) -> None:
        self._gdp_fetched.discard(rid)
        checkpoints = self._gdp_checkpoints.pop(rid, ())
        for idx, checkpoint in enumerate(checkpoints):
            if idx > 0:
                checkpoint.owner.close()
            elif checkpoint.owner.pending_ssm_snapshot_slot == checkpoint.slot:
                checkpoint.owner.release_ssm_snapshot_slot()

    def _cuda_stream_handle(self) -> Any:
        stream = getattr(self, "_stream", None)
        return getattr(stream, "cuda_stream", None)

    @override
    def prepare_resources(self, scheduled_batch: Any) -> None:
        super().prepare_resources(scheduled_batch)
        self._active_midchunk_plan = None
        if not self.midchunk_enabled:
            return

        has_local_gdp = int(getattr(self, "local_num_mamba_layers", 0)) > 0
        for req in scheduled_batch.context_requests:
            self._restore_snapshot_points(req)
            rid = req.py_request_id
            self._release_checkpoints(rid)
            if getattr(req, "is_dummy_request", False) or getattr(
                req, "is_disagg_generation_init_state", False
            ):
                continue
            cache = self.kv_cache_map.get(rid)
            if cache is None or not cache.is_active:
                continue

            start = int(req.context_current_position)
            end = start + int(req.context_chunk_size)
            interior_points = sorted(
                p for p in (getattr(req, "expect_snapshot_points", ()) or ()) if start < p < end
            )
            if not interior_points:
                continue

            if not has_local_gdp:
                # Attention-only PP ranks own no recurrent pool pages, but keep checkpoint
                # points in ascending order so commit logic stays rank-consistent.
                self._gdp_checkpoints[rid] = [
                    _GdpMidchunkCheckpoint(point=p, offset=p - start, slot=-1, owner=cache)
                    for p in interior_points
                ]
                continue

            checkpoints: list[_GdpMidchunkCheckpoint] = []
            for point in interior_points:
                owner = cache
                if checkpoints:
                    owner = self.impl.create_kv_cache(
                        locality_domain_id=getattr(cache, "locality_domain_id", None)
                    )
                    if not owner.resume(self._cuda_stream_handle()):
                        owner.close()
                        self._gdp_midchunk_snapshots_skipped_total += 1
                        logger.debug(
                            f"SM103 mid-chunk GDP snapshot skipped for request {rid} at {point}: "
                            "failed to resume borrowed V2 KV cache handle"
                        )
                        break
                slot = owner.acquire_ssm_snapshot_slot()
                if slot is None:
                    if owner is not cache:
                        owner.close()
                    self._gdp_midchunk_snapshots_skipped_total += 1
                    logger.debug(
                        f"SM103 mid-chunk GDP snapshot skipped for request {rid} at {point}: "
                        "no SSM snapshot slot available"
                    )
                    break
                checkpoints.append(
                    _GdpMidchunkCheckpoint(
                        point=point, offset=point - start, slot=slot, owner=owner
                    )
                )
            if checkpoints:
                self._gdp_checkpoints[rid] = checkpoints

    def get_gdp_midchunk_snapshots(self, request_ids: Sequence[int]) -> list[tuple[int, int, int]]:
        """Return ``[(req_idx, local_tok_offset, snap_slot), ...]`` for this step's GDP layers.

        Marks each returned request as fetched so ``update_context_resources`` commits only
        snapshots whose state was actually written by the forward pass.
        """
        if not self.midchunk_enabled or not self._gdp_checkpoints:
            return []
        snapshots: list[tuple[int, int, int]] = []
        for req_idx, rid in enumerate(request_ids):
            checkpoints = self._gdp_checkpoints.get(rid)
            if not checkpoints:
                continue
            for checkpoint in checkpoints:
                if checkpoint.slot >= 0:
                    snapshots.append((req_idx, checkpoint.offset, checkpoint.slot))
                    self._gdp_fetched.add(rid)
        return snapshots

    def build_midchunk_snapshot_plan(
        self,
        request_ids: Sequence[int],
        seq_lengths: Sequence[int],
        *,
        live_slots: Sequence[int] | None = None,
    ) -> MidchunkSnapshotPlan | None:
        """Build and attach the per-step ``MidchunkSnapshotPlan`` for GDP prefill layers."""
        snapshots = self.get_gdp_midchunk_snapshots(request_ids)
        if not snapshots:
            self._active_midchunk_plan = None
            return None
        plan = MidchunkSnapshotPlan.build(snapshots, seq_lengths, live_slots=live_slots)
        self._active_midchunk_plan = plan
        return plan

    def _advance_history(self, req: Any, cache: Any, history_length: int) -> None:
        """Advance V2 KV cache history watermark to ``history_length`` before committing."""
        if history_length <= cache.history_length:
            return
        if not cache.resize(None, history_length, complete_optional_recovery=True):
            raise ValueError(
                f"Failed to advance KV cache history of request {req.py_request_id} "
                f"to {history_length} tokens at mid-chunk GDP snapshot"
            )

    def _resolve_copy_stream(self, cache: Any | None, device: torch.device) -> Any | None:
        """Resolve the target CUDA stream on which ``cache.commit`` records its completion event.

        Prefers ``cache.cuda_stream`` when it matches an attached ``torch.cuda.Stream`` (e.g.
        ``self._stream``) or wraps a distinct raw CUstream handle via ``torch.cuda.ExternalStream``,
        falling back to ``self._stream`` when ``cache`` does not expose a numeric ``cuda_stream``.
        Returns ``None`` on CPU or when no CUDA stream handle is attached.
        """
        if device.type != "cuda":
            return None

        mgr_stream = getattr(self, "_stream", None)
        mgr_handle = getattr(mgr_stream, "cuda_stream", None)

        raw_cache_stream = getattr(cache, "cuda_stream", None) if cache is not None else None
        if isinstance(raw_cache_stream, int):
            if mgr_stream is not None and mgr_handle == raw_cache_stream:
                return mgr_stream
            if raw_cache_stream != 0:
                return torch.cuda.ExternalStream(raw_cache_stream, device=device)
            return torch.cuda.default_stream(device)
        elif raw_cache_stream is not None and hasattr(raw_cache_stream, "cuda_stream"):
            return raw_cache_stream

        if mgr_stream is not None and isinstance(mgr_handle, int):
            return mgr_stream
        return None

    def _get_batched_copy_meta(
        self, pools: Sequence[Any], cache_attr: str
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """Cache ``(layer_ptrs_i64, layer_slot_strides_u32_i64, n_u32_per_plane)`` for 1-launch copies.

        Returns ``None`` if any pool is not a real CUDA ``torch.Tensor`` or its inner plane is
        not contiguous and 4-byte aligned (falling back cleanly to per-pool ``.copy_()``).
        """
        if not _HAS_TRITON or not pools:
            return None
        first = pools[0]
        if (
            not isinstance(first, torch.Tensor)
            or not first.is_cuda
            or first.ndim < 2
            or first.shape[0] == 0
        ):
            return None
        key = tuple(
            (p.data_ptr(), tuple(p.shape), tuple(p.stride()), p.dtype)
            for p in pools
            if isinstance(p, torch.Tensor)
        )
        if len(key) != len(pools):
            return None
        cached = getattr(self, cache_attr, None)
        if cached is not None and cached[0] == key:
            return cached[1]

        elem_bytes = first.element_size()
        inner_elems = int(first[0].numel())
        plane_bytes = inner_elems * elem_bytes
        if plane_bytes == 0 or (plane_bytes & 3) != 0:
            return None
        n_u32 = plane_bytes // 4
        ptrs: list[int] = []
        strides_u32: list[int] = []
        for pool in pools:
            if (
                not isinstance(pool, torch.Tensor)
                or not pool.is_cuda
                or pool.ndim < 2
                or pool.shape[0] == 0
                or pool.device != first.device
                or pool.dtype != first.dtype
                or tuple(pool.shape[1:]) != tuple(first.shape[1:])
                or not pool[0].is_contiguous()
            ):
                return None
            slot_stride_bytes = int(pool.stride(0)) * elem_bytes
            if (pool.data_ptr() & 3) != 0 or (slot_stride_bytes & 3) != 0:
                return None
            ptrs.append(int(pool.data_ptr()))
            strides_u32.append(slot_stride_bytes // 4)

        device = first.device
        meta = (
            torch.tensor(ptrs, dtype=torch.int64, device=device),
            torch.tensor(strides_u32, dtype=torch.int64, device=device),
            n_u32,
        )
        setattr(self, cache_attr, (key, meta))
        return meta

    def _launch_slot_copy_for_pools(
        self, pools: Sequence[Any], dst_slot: int, src_slot: int, cache_attr: str
    ) -> None:
        """Copy ``src_slot -> dst_slot`` across ``pools`` in 1 Triton launch (or fallback loop)."""
        if not pools:
            return
        meta = self._get_batched_copy_meta(pools, cache_attr)
        if meta is not None:
            layer_ptrs, layer_strides_u32, n_u32 = meta
            grid = (len(pools), triton.cdiv(n_u32, _BATCHED_SLOT_COPY_BLOCK_U32))
            _batched_copy_state_planes_u32_kernel[grid](
                layer_ptrs,
                layer_strides_u32,
                int(dst_slot),
                int(src_slot),
                int(n_u32),
                BLOCK=_BATCHED_SLOT_COPY_BLOCK_U32,
                num_warps=8,
            )
            return
        for pool in pools:
            pool[dst_slot].copy_(pool[src_slot], non_blocking=True)

    def _copy_state_slot(self, dst_slot: int, src_slot: int, cache: Any | None = None) -> None:
        """Copy all local SSM and conv state planes from borrowed ``src_slot`` into ``dst_slot``.

        Uses at most 2 batched Triton launches on CUDA (1 across all 40 SSM layers + 1 across
        all 40 conv layers instead of 80 sequential ``.copy_()`` launches per checkpoint).
        Executes on ``cache.cuda_stream`` / ``self._stream`` so that ``cache.commit(...,
        ssm_from_pending=True)`` (which fences its page publication with an event recorded on
        ``cache.cuda_stream``) observes the completed copy. When the producer stream
        (``torch.cuda.current_stream(device)`` where forward wrote ``pool[src_slot]``) differs
        from the target cache stream, waits on a CUDA event recorded on the producer stream
        before issuing the D2D copies.
        """
        ssm_pools = tuple(self.all_ssm_states)
        conv_pools = tuple(self.all_conv_states)
        if not ssm_pools and not conv_pools:
            return

        first_device = (ssm_pools[0] if ssm_pools else conv_pools[0]).device
        target_stream = self._resolve_copy_stream(cache, first_device)
        if target_stream is None:
            self._launch_slot_copy_for_pools(ssm_pools, dst_slot, src_slot, "_ssm_copy_meta_cache")
            self._launch_slot_copy_for_pools(
                conv_pools, dst_slot, src_slot, "_conv_copy_meta_cache"
            )
            return

        producer_stream = torch.cuda.current_stream(first_device)
        same_stream = getattr(target_stream, "cuda_stream", None) == getattr(
            producer_stream, "cuda_stream", None
        )
        if same_stream:
            self._launch_slot_copy_for_pools(ssm_pools, dst_slot, src_slot, "_ssm_copy_meta_cache")
            self._launch_slot_copy_for_pools(
                conv_pools, dst_slot, src_slot, "_conv_copy_meta_cache"
            )
            return

        ready = torch.cuda.Event()
        ready.record(producer_stream)
        target_stream.wait_event(ready)
        with torch.cuda.stream(target_stream):
            self._launch_slot_copy_for_pools(ssm_pools, dst_slot, src_slot, "_ssm_copy_meta_cache")
            self._launch_slot_copy_for_pools(
                conv_pools, dst_slot, src_slot, "_conv_copy_meta_cache"
            )

    def _commit_checkpoints(self, req: Any) -> None:
        """Commit every filled interior checkpoint for ``req`` in strictly ascending ``point`` order."""
        rid = req.py_request_id
        checkpoints = self._gdp_checkpoints.get(rid)
        if not checkpoints:
            return
        cache = self.kv_cache_map.get(rid)
        has_local_gdp = int(getattr(self, "local_num_mamba_layers", 0)) > 0
        pending_copy: int | None = None
        try:
            if cache is None or not cache.is_active:
                self._gdp_midchunk_snapshots_skipped_total += len(checkpoints)
                return
            if has_local_gdp and (
                rid not in self._gdp_fetched or cache is not checkpoints[0].owner
            ):
                self._gdp_midchunk_snapshots_skipped_total += len(checkpoints)
                return

            # Enforce ascending point order defensively.
            ordered = sorted(checkpoints, key=lambda cp: cp.point)
            for checkpoint in ordered:
                if has_local_gdp and checkpoint.owner.pending_ssm_snapshot_slot != checkpoint.slot:
                    self._gdp_midchunk_snapshots_skipped_total += 1
                    break
                if checkpoint.point > req.context_current_position:
                    self._gdp_midchunk_snapshots_skipped_total += 1
                    break
                if checkpoint.point <= cache.num_committed_tokens:
                    if has_local_gdp and checkpoint.owner is cache:
                        cache.release_ssm_snapshot_slot()
                    continue

                if has_local_gdp and checkpoint.owner is not cache:
                    # Native _KVCache holds only one pending SSM page at a time. Now that the
                    # previous checkpoint has been committed (releasing cache's pending slot),
                    # acquire a fresh pending slot on `cache` and D2D-copy the borrowed state.
                    slot = cache.acquire_ssm_snapshot_slot()
                    if slot is None:
                        self._gdp_midchunk_snapshots_skipped_total += 1
                        break
                    pending_copy = slot
                    self._copy_state_slot(slot, checkpoint.slot, cache=cache)

                self._advance_history(req, cache, checkpoint.point)
                tokens = self._augment_tokens_for_block_reuse(
                    self._reuse_token_source(req),
                    req,
                    start=cache.num_committed_tokens,
                    end=checkpoint.point,
                )
                cache.commit(tokens, ssm_from_pending=has_local_gdp)
                pending_copy = None
                if has_local_gdp:
                    self._gdp_midchunk_snapshots_taken_total += 1
                    self._count_snapshot_commit(req, checkpoint.point)
        finally:
            if (
                pending_copy is not None
                and cache is not None
                and cache.is_active
                and cache.pending_ssm_snapshot_slot == pending_copy
            ):
                cache.release_ssm_snapshot_slot()
            self._release_checkpoints(rid)

    @override
    def update_context_resources(self, scheduled_batch: Any) -> None:
        self._active_midchunk_plan = None
        if self.midchunk_enabled and self._gdp_checkpoints:
            for req in scheduled_batch.context_requests:
                if req.py_request_id in self._gdp_checkpoints:
                    self._commit_checkpoints(req)
        super().update_context_resources(scheduled_batch)

    def _abort_request_midchunk_state(self, req: Any) -> None:
        """Clear active plan, restore hidden snapshot points, and release borrowed checkpoints."""
        self._active_midchunk_plan = None
        if getattr(self, "_midchunk_enabled", False):
            self._restore_snapshot_points(req)
            self._release_checkpoints(req.py_request_id)

    @override
    def revert_unexecuted_context_chunk(self, req: Any) -> None:
        self._abort_request_midchunk_state(req)
        super().revert_unexecuted_context_chunk(req)

    @override
    def keep_context_allocation(self, req: Any) -> None:
        self._abort_request_midchunk_state(req)
        super().keep_context_allocation(req)

    @override
    def suspend_request(self, req: Any) -> None:
        self._abort_request_midchunk_state(req)
        super().suspend_request(req)

    @override
    def free_resources(self, request: Any, pin_on_release: bool = False) -> None:
        self._abort_request_midchunk_state(request)
        super().free_resources(request, pin_on_release)

    @override
    def _prepare_swa_scratch_copy_tensors(self, index_mapper_capacity: int) -> None:
        """Populate native C++ per-layer converter tables even when ``enable_swa_scratch_reuse=False``.

        Base ``KVCacheManagerV2._prepare_swa_scratch_copy_tensors`` only materializes
        ``_device_attention_op_converters``, ``_device_attention_op_pool_lanes``,
        ``_device_attention_op_pool_lane_offsets``, and ``_device_copy_idx_int32_staging`` when
        ``enable_swa_scratch_reuse`` is True, leaving non-SWA mixed-role managers (such as ML5's
        unified FP8 main + BF16 MTP pool manager) stuck on ``_copy_per_layer_block_offsets_compiled``
        which scans the full ``staging_capacity * max_blocks_per_seq`` buffer on every step.
        Building these read-only device tables here once at init enables the exact O(num_seqs *
        max_blocks) native C++ ``copy_per_layer_block_offsets_to_device`` path with zero
        per-step allocations and 100% bit-exact parity.
        """
        super()._prepare_swa_scratch_copy_tensors(index_mapper_capacity)
        if bool(getattr(self, "enable_swa_scratch_reuse", False)):
            return
        if (
            getattr(self, "_device_attention_op_converters", None) is not None
            and getattr(self, "_device_attention_op_pool_lanes", None) is not None
            and getattr(self, "_device_attention_op_pool_lane_offsets", None) is not None
            and getattr(self, "_device_copy_idx_int32_staging", None) is not None
        ):
            return
        pool_ids = getattr(self, "_device_attention_op_pool_ids", None)
        scales = getattr(self, "_device_attention_op_scales", None)
        layer_offsets = getattr(self, "_device_attention_op_layer_offsets", None)
        if pool_ids is None or scales is None or layer_offsets is None:
            return
        device = pool_ids.device
        pool_ids_cpu = pool_ids.to(device="cpu", dtype=torch.int64)
        lane_pools = pool_ids_cpu.reshape(-1)
        num_pools = int(getattr(self, "num_pools", 0))
        if num_pools <= 0 or (
            lane_pools.numel() > 0
            and (int(lane_pools.min().item()) < 0 or int(lane_pools.max().item()) >= num_pools)
        ):
            return
        pool_lanes = torch.argsort(lane_pools, stable=True).to(dtype=torch.int32)
        pool_lane_offsets = torch.zeros(num_pools + 1, dtype=torch.int32)
        pool_lane_offsets[1:] = torch.cumsum(torch.bincount(lane_pools, minlength=num_pools), dim=0)
        max_copy_beam_width = int(getattr(self, "max_copy_beam_width", 1))
        staging_capacity = max(1, int(index_mapper_capacity) * max_copy_beam_width)
        self._device_copy_idx_int32_staging = torch.zeros(
            staging_capacity, dtype=torch.int32, device=device
        )
        self._device_attention_op_converters = (
            torch.stack(
                (
                    pool_ids.to(dtype=torch.int32),
                    scales.to(dtype=torch.int32),
                    layer_offsets.to(dtype=torch.int32),
                ),
                dim=-1,
            )
            .to(device=device)
            .contiguous()
        )
        self._device_attention_op_pool_lanes = pool_lanes.to(device=device).contiguous()
        self._device_attention_op_pool_lane_offsets = pool_lane_offsets.to(
            device=device
        ).contiguous()

    @override
    def _copy_batch_block_offsets_per_layer(
        self,
        dst_tensor: torch.Tensor,
        request_ids: list[int],
        copy_idx: torch.Tensor,
        num_contexts: int,
        num_seqs: int,
        max_blocks: int | None,
    ) -> None:
        """Route non-SWA per-layer block-offset copies through native C++ O(num_seqs * max_blocks).

        Gated by ``sm103_cache_manager`` (default ON ``"1"``; ``"0"`` falls back
        cleanly to ``super()._copy_batch_block_offsets_per_layer``). Falls back safely whenever
        the C++ binding, converter metadata, or ``_copy_per_layer_block_offsets`` is unavailable.
        """
        if (
            not bool(getattr(self, "enable_swa_scratch_reuse", False))
            and sm103_fast_block_offsets_enabled()
            and getattr(self, "_device_attention_op_converters", None) is not None
            and getattr(self, "_device_attention_op_pool_lanes", None) is not None
            and getattr(self, "_device_attention_op_pool_lane_offsets", None) is not None
            and getattr(self, "_device_copy_idx_int32_staging", None) is not None
            and hasattr(self, "_copy_per_layer_block_offsets")
            and _load_native_copy_per_layer_block_offsets() is not None
        ):
            materializer = getattr(self, "_page_table_materializer", None)
            uses_device_staging = bool(getattr(materializer, "uses_device_staging", False))
            capturing = dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing()
            if uses_device_staging or capturing:
                stream = torch.cuda.current_stream(dst_tensor.device)
            else:
                stream = getattr(self, "_stream", None) or torch.cuda.current_stream(
                    dst_tensor.device
                )
            num_blocks = int(self.max_blocks_per_seq) if max_blocks is None else int(max_blocks)
            self._copy_per_layer_block_offsets(
                dst_tensor,
                copy_idx,
                num_seqs,
                num_blocks,
                stream,
            )
            return
        super()._copy_batch_block_offsets_per_layer(
            dst_tensor,
            request_ids,
            copy_idx,
            num_contexts,
            num_seqs,
            max_blocks,
        )

    @override
    def copy_batch_block_offsets(
        self,
        dst_tensor: torch.Tensor,
        request_ids: list[int],
        beam_width: int,
        num_contexts: int,
        num_seqs: int,
        max_blocks: int | None = None,
    ) -> None:
        """Elide redundant pure-decode block-offset copies when active page tables are unchanged.

        Complementary to ``SM103 default``'s ``FAST_BLOCK_OFFSETS`` native C++ path:
        - When unchanged on a pure-decode step outside CUDA-graph capture, returns early in O(B)
          with zero device copies (keyed per ``dst_tensor.untyped_storage().data_ptr()`` so target
          and MTP draft buffers never thrash each other).
        - On cache miss, context steps, or CUDA-graph capture, delegates cleanly to
          ``super().copy_batch_block_offsets(...)``, which routes into
          ``_copy_batch_block_offsets_per_layer``'s native C++ ``FAST_BLOCK_OFFSETS`` kernel!
        """
        guard = getattr(self, "_fast_block_offsets_guard", None)
        capturing = bool(dst_tensor.is_cuda and torch.cuda.is_current_stream_capturing())
        if (
            guard is not None
            and not capturing
            and sm103_dep_fast_step_prep_enabled()
            and num_contexts == 0
            and beam_width == 1
            and num_seqs > 0
            and not bool(getattr(self, "enable_swa_scratch_reuse", False))
            and hasattr(self, "index_mapper")
            and hasattr(self, "host_kv_cache_block_offsets")
            and hasattr(self, "kv_cache_map")
        ):
            copy_idx = self.index_mapper.get_copy_index(
                request_ids,
                num_contexts,
                beam_width,
                False,
            )
            if guard.check_and_update(
                dst_tensor,
                self.host_kv_cache_block_offsets,
                copy_idx,
                request_ids,
                self.kv_cache_map,
                num_contexts=num_contexts,
                num_seqs=num_seqs,
                max_blocks=max_blocks,
                beam_width=beam_width,
                is_capturing=False,
            ):
                return
        elif guard is not None:
            # Invalidate only this dst_tensor entry so target/draft don't needlessly evict each other
            # (or invalidate all if a non-decode context step modified shared state).
            if num_contexts != 0:
                guard.invalidate()
            else:
                guard.invalidate(dst_tensor)
        super().copy_batch_block_offsets(
            dst_tensor,
            request_ids,
            beam_width,
            num_contexts,
            num_seqs,
            max_blocks,
        )

    @override
    def _shutdown_caches(self) -> None:
        self._active_midchunk_plan = None
        guard = getattr(self, "_fast_block_offsets_guard", None)
        if guard is not None:
            guard.invalidate()
        if getattr(self, "_midchunk_enabled", False):
            for rid in list(self._gdp_checkpoints):
                self._release_checkpoints(rid)
        super()._shutdown_caches()


def _resolve_sm103_conversation_adp_router_cls() -> type | None:
    """Return ``Sm103ConversationPrefixADPRouter`` when importable, else None."""
    try:
        from .adp_router import Sm103ConversationPrefixADPRouter
    except Exception:
        return None
    return Sm103ConversationPrefixADPRouter


_SPEC_OFFSETS_BLOCK = 256
_SPEC_OFFSETS_WARMED_DEVICES: set[int] = set()


def _warmup_sm103_spec_offsets(device: torch.device) -> None:
    """Pre-compile ``_sm103_spec_offsets_add_kernel`` once per CUDA device outside graph capture."""
    if (
        not _HAS_TRITON
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    if dev_idx in _SPEC_OFFSETS_WARMED_DEVICES:
        return
    buf = torch.zeros(4, dtype=torch.int32, device=device)
    _sm103_spec_offsets_add_kernel[(1,)](
        buf,
        buf,
        buf[:1],
        buf[:1],
        4,
        1,
        BLOCK=_SPEC_OFFSETS_BLOCK,
        num_warps=4,
    )
    _SPEC_OFFSETS_WARMED_DEVICES.add(dev_idx)


def sm103_spec_offsets_op(
    positions: torch.Tensor,
    position_offsets: torch.Tensor,
    kv_lens: torch.Tensor,
    kv_lens_offsets: torch.Tensor,
) -> bool:
    """Fused 1-launch ``RuntimeHooks.spec_offsets_op`` for overlap speculative step correction.

    Computes ``positions += position_offsets`` and ``kv_lens += kv_lens_offsets`` (wrapping int32)
    in a single Triton launch on CUDA, eliminating 1 ATen add launch inside every decode CUDA
    graph. Returns ``False`` (writing nothing) whenever operands do not satisfy the contiguous
    1-D int32 CUDA contract or when called inside capture before pre-warmup, letting the engine
    fall back cleanly to its two stock ATen adds.
    """
    tensors = (positions, position_offsets, kv_lens, kv_lens_offsets)
    if (
        not _HAS_TRITON
        or any(
            not isinstance(t, torch.Tensor)
            or not t.is_cuda
            or t.dtype != torch.int32
            or t.ndim != 1
            or t.stride(0) != 1
            or t.device != positions.device
            for t in tensors
        )
        or positions.numel() != position_offsets.numel()
        or kv_lens.numel() != kv_lens_offsets.numel()
    ):
        return False
    n_pos = int(positions.numel())
    n_kv = int(kv_lens.numel())
    if n_pos == 0 and n_kv == 0:
        return True
    dev_idx = (
        torch.cuda.current_device()
        if positions.device.index is None
        else int(positions.device.index)
    )
    if torch.cuda.is_current_stream_capturing() and dev_idx not in _SPEC_OFFSETS_WARMED_DEVICES:
        return False
    n_max = max(n_pos, n_kv)
    grid = (triton.cdiv(n_max, _SPEC_OFFSETS_BLOCK),)
    _sm103_spec_offsets_add_kernel[grid](
        positions,
        position_offsets,
        kv_lens,
        kv_lens_offsets,
        n_pos,
        n_kv,
        BLOCK=_SPEC_OFFSETS_BLOCK,
        num_warps=4,
    )
    if not torch.cuda.is_current_stream_capturing():
        _SPEC_OFFSETS_WARMED_DEVICES.add(dev_idx)
    return True


class Sm103ExecutorEvents:
    """``ExecutorEvents`` for SM103 Mistral 5 Flash: pre-warms lazy Triton/TVM-FFI step-hook
    kernels after warmup and before the overlap loop starts (never raises)."""

    def __init__(
        self,
        *,
        warm_spec_offsets: bool = False,
        warm_step_prologue: bool = False,
    ) -> None:
        self._warm_spec_offsets = bool(warm_spec_offsets)
        self._warm_step_prologue = bool(warm_step_prologue)

    def after_warmup(self) -> None:
        if not torch.cuda.is_available():
            return
        try:
            dev = torch.device("cuda", torch.cuda.current_device())
            if self._warm_spec_offsets:
                _warmup_sm103_spec_offsets(dev)
            if self._warm_step_prologue:
                warmup_sm103_dep_step_prologue(dev)
        except Exception as exc:
            logger.warning(f"[Sm103ExecutorEvents] after_warmup hook prewarm skipped: {exc}")

    def before_overlap_loop(self) -> None:
        return None

    def at_shutdown(self) -> None:
        return None


def get_sm103_runtime_hooks() -> RuntimeHooks:
    """Return certified SM103 ``RuntimeHooks`` for Mistral 5 Flash TEP and DEP targets."""
    conv_router_cls = _resolve_sm103_conversation_adp_router_cls()
    exec_events = Sm103ExecutorEvents(
        warm_spec_offsets=True,
        warm_step_prologue=True,
    )
    return RuntimeHooks(
        kv_cache_manager_cls=Sm103MidchunkCacheManager,
        conversation_adp_router_cls=conv_router_cls,
        pack_step_inputs=True,
        pack_parallel_scatter=True,
        pack_in_graph=True,
        pack_early_copy=True,
        pack_prologue_op=sm103_dep_step_prologue_op,
        skip_unchanged_h2d=True,
        h2d_changed_span=True,
        loop_on_execution_stream=True,
        kv_lens_update_once=True,
        spec_offsets_op=sm103_spec_offsets_op,
        executor_events=exec_events,
        spec_tail_bookkeep=True,
        skip_greedy_rng_upload=True,
        pack_spec_rng_uploads=True,
        spec_small_h2d=True,
        context_onehot_index_fill=True,
        sampler_d2h_side_stream=True,
        skip_adp_count_gather=True,
        skip_verify_row_gather=True,
        prompts_to_owners=True,
        executor_thread_pin_cores=SM103_EXECUTOR_THREAD_PIN_CORES,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
        gpu_timestamps=True,
        prioritize_decode_graphs=True,
        kv_cache_gil_fast_path=True,
        kv_fabric_write=True,
        bounce_scatter_on_order_stream=True,
        postlaunch_admission=True,
        ctx_batch_wait_skip=True,
        ctx_only_preemption=True,
        ctx_srpt_aging=True,
        ctx_oop_retry_gate=True,
    )


__all__ = [
    "DEFAULT_DEP_MIDCHUNK_MAX_TOKENS",
    "SM103_EXECUTOR_THREAD_PIN_CORES",
    "SM103_GPU_SSM_STATES_DEFAULT",
    "SM103_HOST_CACHE_DEFAULT_GIB",
    "SM103_HOST_CACHE_MAX_GIB",
    "SM103_HOST_CACHE_MAX_MEMLOCK_SHARE",
    "SM103_HOST_CACHE_MAX_MEM_SHARE",
    "SM103_MIDCHUNK_SNAPSHOT_ALIGNMENT",
    "MidchunkSegment",
    "MidchunkSnapshotPlan",
    "Sm103ExecutorEvents",
    "Sm103GdpCompactLayerCache",
    "Sm103GdpCompactVerifyState",
    "Sm103MidchunkCacheManager",
    "get_sm103_runtime_hooks",
    "resolve_dep_midchunk_max_tokens",
    "resolve_sm103_gpu_ssm_states_cap",
    "resolve_sm103_host_cache_size_override",
    "sm103_fast_block_offsets_enabled",
    "sm103_gdp_compact_verify_enabled",
    "sm103_host_ssm_endpoint_only_enabled",
    "sm103_midchunk_snapshots_enabled",
    "sm103_runtime_fast_hooks_enabled",
    "sm103_spec_offsets_op",
]
