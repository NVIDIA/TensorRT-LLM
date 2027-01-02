# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 FlashInfer CuTe-DSL zero-copy NHD and ragged FMHA custom ops for MiniMax-H3 DiT."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from tensorrt_llm._utils import get_sm_version

FLASHINFER_CUTE_HEAD_DIM = 128
FLASHINFER_CUTE_MIN_SEQ_LEN = 64
_WORKSPACE_BYTES = 256 * 1024 * 1024
_MAX_PLAN_CACHE_ENTRIES = 4  # 256 MiB per device


class FlashInferCuteState:
    """Owner-scoped FlashInfer CuTe-DSL workspaces and bound plan wrappers.

    Workspaces and wrappers must share the same lifetime because FlashInfer
    ``BatchPrefillWithRaggedKVCacheWrapper`` retains the raw workspace pointer.
    """

    def __init__(self) -> None:
        self.workspaces: dict[int, torch.Tensor] = {}
        self.cache: dict[
            tuple[Any, ...],
            tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.ragged_cache: dict[
            tuple[Any, ...], tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def get_or_alloc_workspace(self, device: torch.device) -> tuple[int, torch.Tensor]:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        ws = self.workspaces.get(dev_idx)
        if ws is None:
            with torch.cuda.device(device), torch.inference_mode(False):
                ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            self.workspaces[dev_idx] = ws
        return dev_idx, ws

    def cleanup(self) -> None:
        """Synchronize device streams and release wrappers before freeing workspaces."""
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            for dev_idx in list(self.workspaces.keys()):
                torch.cuda.current_stream(dev_idx).synchronize()
        self.cache.clear()
        self.ragged_cache.clear()
        self.workspaces.clear()


_ACTIVE_FI_STATE: ContextVar[FlashInferCuteState | None] = ContextVar(
    "_h3_active_flashinfer_cute_state", default=None
)


@contextmanager
def flashinfer_cute_state_context(state: FlashInferCuteState) -> Iterator[FlashInferCuteState]:
    """Bind an owner-scoped ``FlashInferCuteState`` for custom ops on this context."""
    token = _ACTIVE_FI_STATE.set(state)
    try:
        yield state
    finally:
        _ACTIVE_FI_STATE.reset(token)


def get_active_flashinfer_cute_state() -> FlashInferCuteState | None:
    """Return the active pipeline-owned ``FlashInferCuteState``, or None outside a scope."""
    return _ACTIVE_FI_STATE.get()


@lru_cache(maxsize=1)
def _is_sm100_plus() -> bool:
    return bool(torch.cuda.is_available() and get_sm_version() in (100, 103))


def flashinfer_cute_dsl_sdpa_available() -> bool:
    """Return True when SM100+ FlashInfer CuTe-DSL NHD FMHA can execute."""
    return bool(IS_FLASHINFER_AVAILABLE and _is_sm100_plus())


def flashinfer_cute_dsl_sdpa_ragged_available() -> bool:
    """Return True when SM100+ FlashInfer CuTe-DSL ragged or asymmetric FMHA can execute."""
    return flashinfer_cute_dsl_sdpa_available()


def cleanup_flashinfer_cute_caches(state: FlashInferCuteState | None = None) -> None:
    """Release cached FlashInfer CuTe-DSL wrappers and per-device scratch workspaces."""
    target = state if state is not None else _ACTIVE_FI_STATE.get()
    if target is not None:
        target.cleanup()


def _get_or_alloc_workspace(
    device: torch.device, state: FlashInferCuteState | None = None
) -> tuple[int, torch.Tensor]:
    target = state if state is not None else _ACTIVE_FI_STATE.get()
    if target is not None:
        return target.get_or_alloc_workspace(device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(device), torch.inference_mode(False):
        return dev_idx, torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)


def _get_fi_wrapper(
    device: torch.device,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    scale: float,
    seq_len_kv: int | None = None,
    state: FlashInferCuteState | None = None,
) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return ``(wrapper, qo_indptr, kv_indptr, transient_ws)`` for ``(seq_len_q, seq_len_kv)``."""
    import flashinfer

    eff_q = int(seq_len)
    eff_kv = eff_q if seq_len_kv is None else int(seq_len_kv)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    target = state if state is not None else _ACTIVE_FI_STATE.get()
    key = (
        dev_idx,
        int(batch),
        eff_q,
        eff_kv,
        int(num_heads),
        int(head_dim),
        dtype,
        round(float(scale), 10),
    )
    if target is not None:
        entry = target.cache.get(key)
        if entry is not None:
            target.cache[key] = target.cache.pop(key)
            return entry[0], entry[1], entry[2], None

    with torch.cuda.device(device), torch.inference_mode(False):
        if target is not None:
            _, ws = target.get_or_alloc_workspace(device)
            transient_ws = None
        else:
            ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            transient_ws = ws
        qo_indptr_gpu = torch.arange(
            0, (batch + 1) * eff_q, eff_q, dtype=torch.int32, device=device
        )
        qo_indptr_cpu = torch.arange(0, (batch + 1) * eff_q, eff_q, dtype=torch.int32, device="cpu")
        if eff_kv == eff_q:
            kv_indptr_gpu = qo_indptr_gpu
            kv_indptr_cpu = qo_indptr_cpu
        else:
            kv_indptr_gpu = torch.arange(
                0, (batch + 1) * eff_kv, eff_kv, dtype=torch.int32, device=device
            )
            kv_indptr_cpu = torch.arange(
                0, (batch + 1) * eff_kv, eff_kv, dtype=torch.int32, device="cpu"
            )
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, kv_layout="NHD", backend="cute-dsl"
        )
        plan_kwargs: dict[str, Any] = dict(
            num_qo_heads=int(num_heads),
            num_kv_heads=int(num_heads),
            head_dim_qk=int(head_dim),
            head_dim_vo=int(head_dim),
            causal=False,
            sm_scale=float(scale),
            q_data_type=dtype,
            kv_data_type=dtype,
            o_data_type=dtype,
        )
        try:
            wrapper.plan(
                qo_indptr_gpu,
                kv_indptr_gpu,
                max_token_per_sequence=eff_q,
                max_sequence_kv=eff_kv,
                qo_indptr_cpu=qo_indptr_cpu,
                kv_indptr_cpu=kv_indptr_cpu,
                **plan_kwargs,
            )
        except TypeError:
            wrapper.plan(qo_indptr_gpu, kv_indptr_gpu, **plan_kwargs)
        if target is not None:
            while len(target.cache) >= _MAX_PLAN_CACHE_ENTRIES:
                target.cache.pop(next(iter(target.cache)))
            target.cache[key] = (
                wrapper,
                qo_indptr_gpu,
                kv_indptr_gpu,
                qo_indptr_cpu,
                kv_indptr_cpu,
            )
        return wrapper, qo_indptr_gpu, kv_indptr_gpu, transient_ws


def _get_fi_ragged_wrapper(
    device: torch.device,
    qo_indptr_gpu: torch.Tensor,
    kv_indptr_gpu: torch.Tensor,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    max_q: int,
    max_kv: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    scale: float,
    state: FlashInferCuteState | None = None,
) -> tuple[Any, torch.Tensor | None]:
    import flashinfer

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    target = state if state is not None else _ACTIVE_FI_STATE.get()
    qo_tuple = tuple(int(x) for x in qo_indptr_cpu.tolist())
    kv_tuple = tuple(int(x) for x in kv_indptr_cpu.tolist())
    key = (
        dev_idx,
        qo_tuple,
        kv_tuple,
        int(max_q),
        int(max_kv),
        int(num_heads),
        int(head_dim),
        dtype,
        round(float(scale), 10),
    )
    if target is not None:
        entry = target.ragged_cache.get(key)
        if entry is not None:
            target.ragged_cache[key] = target.ragged_cache.pop(key)
            return entry[0], None

    with torch.cuda.device(device), torch.inference_mode(False):
        if target is not None:
            _, ws = target.get_or_alloc_workspace(device)
            transient_ws = None
        else:
            ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            transient_ws = ws
        qo_gpu_owned = qo_indptr_gpu.to(device=device, dtype=torch.int32).contiguous().clone()
        kv_gpu_owned = kv_indptr_gpu.to(device=device, dtype=torch.int32).contiguous().clone()
        qo_cpu_owned = qo_indptr_cpu.to(device="cpu", dtype=torch.int32).contiguous().clone()
        kv_cpu_owned = kv_indptr_cpu.to(device="cpu", dtype=torch.int32).contiguous().clone()

        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, kv_layout="NHD", backend="cute-dsl"
        )
        plan_kwargs: dict[str, Any] = dict(
            num_qo_heads=int(num_heads),
            num_kv_heads=int(num_heads),
            head_dim_qk=int(head_dim),
            head_dim_vo=int(head_dim),
            causal=False,
            sm_scale=float(scale),
            q_data_type=dtype,
            kv_data_type=dtype,
            o_data_type=dtype,
        )
        try:
            wrapper.plan(
                qo_gpu_owned,
                kv_gpu_owned,
                max_token_per_sequence=int(max_q),
                max_sequence_kv=int(max_kv),
                qo_indptr_cpu=qo_cpu_owned,
                kv_indptr_cpu=kv_cpu_owned,
                **plan_kwargs,
            )
        except TypeError:
            wrapper.plan(qo_gpu_owned, kv_gpu_owned, **plan_kwargs)

        if target is not None:
            while len(target.ragged_cache) >= _MAX_PLAN_CACHE_ENTRIES:
                target.ragged_cache.pop(next(iter(target.ragged_cache)))
            target.ragged_cache[key] = (
                wrapper,
                qo_gpu_owned,
                kv_gpu_owned,
                qo_cpu_owned,
                kv_cpu_owned,
            )
        return wrapper, transient_ws


def _fallback_sdpa_ragged(
    q_rag: torch.Tensor,
    k_rag: torch.Tensor,
    v_rag: torch.Tensor,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact PyTorch SDPA reference for ragged ``[total_q, H, D]`` inputs."""
    qo = qo_indptr_cpu.tolist()
    kv = kv_indptr_cpu.tolist()
    out = torch.empty_like(q_rag)
    for b in range(len(qo) - 1):
        q0, q1 = int(qo[b]), int(qo[b + 1])
        k0, k1 = int(kv[b]), int(kv[b + 1])
        if q1 <= q0:
            continue
        qb = q_rag[q0:q1].unsqueeze(0).transpose(1, 2)
        kb = k_rag[k0:k1].unsqueeze(0).transpose(1, 2)
        vb = v_rag[k0:k1].unsqueeze(0).transpose(1, 2)
        ob = F.scaled_dot_product_attention(
            qb, kb, vb, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
        )
        out[q0:q1].copy_(ob.transpose(1, 2).squeeze(0))
    return out


def run_flashinfer_cute_dsl_sdpa_ragged(
    q_rag: torch.Tensor,
    k_rag: torch.Tensor,
    v_rag: torch.Tensor,
    qo_indptr_gpu: torch.Tensor,
    kv_indptr_gpu: torch.Tensor,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    max_q: int,
    max_kv: int,
    scale: float,
) -> torch.Tensor:
    """Execute single-call ragged FlashInfer SM100 CuTe-DSL FMHA."""
    total_q, num_heads, head_dim = q_rag.shape
    if total_q == 0:
        return q_rag.new_empty(q_rag.shape)

    if (
        IS_FLASHINFER_AVAILABLE
        and q_rag.is_cuda
        and _is_sm100_plus()
        and head_dim == FLASHINFER_CUTE_HEAD_DIM
        and q_rag.dtype in (torch.bfloat16, torch.float16)
        and k_rag.dtype == q_rag.dtype
        and v_rag.dtype == q_rag.dtype
        and max_q >= FLASHINFER_CUTE_MIN_SEQ_LEN
        and max_kv >= FLASHINFER_CUTE_MIN_SEQ_LEN
    ):
        wrapper, _transient_ws = _get_fi_ragged_wrapper(
            q_rag.device,
            qo_indptr_gpu,
            kv_indptr_gpu,
            qo_indptr_cpu,
            kv_indptr_cpu,
            max_q,
            max_kv,
            num_heads,
            head_dim,
            q_rag.dtype,
            scale,
        )
        qc = q_rag if q_rag.is_contiguous() else q_rag.contiguous()
        kc = k_rag if k_rag.is_contiguous() else k_rag.contiguous()
        vc = v_rag if v_rag.is_contiguous() else v_rag.contiguous()
        out = wrapper.run(qc, kc, vc, enable_pdl=get_env_enable_pdl())
        if _transient_ws is not None:
            torch.cuda.current_stream(q_rag.device).synchronize()
        return out

    return _fallback_sdpa_ragged(q_rag, k_rag, v_rag, qo_indptr_cpu, kv_indptr_cpu, scale)


def run_flashinfer_cute_dsl_sdpa_asym(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Execute unequal-length ``[B, S_q, H, D] x [B, S_k, H, D]`` FlashInfer SM100 CuTe-DSL FMHA."""
    batch, seq_len_q, num_heads, head_dim = q.shape
    seq_len_kv = k.shape[1]
    if seq_len_q == seq_len_kv:
        return run_flashinfer_cute_dsl_sdpa_qkv(q, k, v, scale)
    if (
        IS_FLASHINFER_AVAILABLE
        and q.is_cuda
        and _is_sm100_plus()
        and head_dim == FLASHINFER_CUTE_HEAD_DIM
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and seq_len_q >= FLASHINFER_CUTE_MIN_SEQ_LEN
        and seq_len_kv >= FLASHINFER_CUTE_MIN_SEQ_LEN
    ):
        wrapper, _, _, _transient_ws = _get_fi_wrapper(
            q.device,
            batch,
            seq_len_q,
            num_heads,
            head_dim,
            q.dtype,
            scale,
            seq_len_kv=seq_len_kv,
        )
        q_rag = (
            q.view(batch * seq_len_q, num_heads, head_dim)
            if q.is_contiguous()
            else q.contiguous().view(batch * seq_len_q, num_heads, head_dim)
        )
        k_rag = (
            k.view(batch * seq_len_kv, num_heads, head_dim)
            if k.is_contiguous()
            else k.contiguous().view(batch * seq_len_kv, num_heads, head_dim)
        )
        v_rag = (
            v.view(batch * seq_len_kv, num_heads, head_dim)
            if v.is_contiguous()
            else v.contiguous().view(batch * seq_len_kv, num_heads, head_dim)
        )
        out = wrapper.run(q_rag, k_rag, v_rag, enable_pdl=get_env_enable_pdl())
        if _transient_ws is not None:
            torch.cuda.current_stream(q.device).synchronize()
        return out.view(batch, seq_len_q, num_heads, head_dim)

    out_bhsd = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )
    return out_bhsd.transpose(1, 2).contiguous()


def run_flashinfer_cute_dsl_sdpa_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Execute zero-copy NHD FlashInfer SM100 CuTe-DSL FMHA (falls back to SDPA)."""
    batch, seq_len_q, num_heads, head_dim = q.shape
    seq_len_kv = k.shape[1]
    if (
        IS_FLASHINFER_AVAILABLE
        and q.is_cuda
        and _is_sm100_plus()
        and head_dim == FLASHINFER_CUTE_HEAD_DIM
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and seq_len_q >= FLASHINFER_CUTE_MIN_SEQ_LEN
        and seq_len_kv >= FLASHINFER_CUTE_MIN_SEQ_LEN
    ):
        wrapper, _, _, _transient_ws = _get_fi_wrapper(
            q.device,
            batch,
            seq_len_q,
            num_heads,
            head_dim,
            q.dtype,
            scale,
            seq_len_kv=seq_len_kv,
        )
        q_rag = (
            q.view(batch * seq_len_q, num_heads, head_dim)
            if q.is_contiguous()
            else q.contiguous().view(batch * seq_len_q, num_heads, head_dim)
        )
        k_rag = (
            k.view(batch * seq_len_kv, num_heads, head_dim)
            if k.is_contiguous()
            else k.contiguous().view(batch * seq_len_kv, num_heads, head_dim)
        )
        v_rag = (
            v.view(batch * seq_len_kv, num_heads, head_dim)
            if v.is_contiguous()
            else v.contiguous().view(batch * seq_len_kv, num_heads, head_dim)
        )
        out = wrapper.run(q_rag, k_rag, v_rag, enable_pdl=get_env_enable_pdl())
        if _transient_ws is not None:
            torch.cuda.current_stream(q.device).synchronize()
        return out.view(batch, seq_len_q, num_heads, head_dim)

    out_bhsd = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )
    return out_bhsd.transpose(1, 2).contiguous()


run_flashinfer_cute_dsl_sdpa = run_flashinfer_cute_dsl_sdpa_qkv


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_flashinfer_cute_dsl_sdpa",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def flashinfer_cute_dsl_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Zero-copy NHD FlashInfer SM100 CuTe-DSL FMHA."""
    return run_flashinfer_cute_dsl_sdpa_qkv(q, k, v, scale)


@flashinfer_cute_dsl_sdpa.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    del k, v, scale
    return torch.empty_like(q)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_flashinfer_cute_dsl_sdpa_asym",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def flashinfer_cute_dsl_sdpa_asym(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Unequal-length NHD FlashInfer SM100 CuTe-DSL FMHA."""
    return run_flashinfer_cute_dsl_sdpa_asym(q, k, v, scale)


@flashinfer_cute_dsl_sdpa_asym.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    del k, v, scale
    return torch.empty_like(q)
