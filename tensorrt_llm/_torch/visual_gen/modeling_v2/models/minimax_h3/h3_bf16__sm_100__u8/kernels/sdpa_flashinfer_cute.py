# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 FlashInfer CuTe-DSL zero-copy NHD & ragged FMHA custom ops for MiniMax-H3 DiT.

Provides:
- ``flashinfer_cute_dsl_sdpa`` (``trtllm::minimax_h3_v2_flashinfer_cute_dsl_sdpa_u8``):
  equal-length ``[B, S, H, D]`` NHD self-attention (exact ``combine-v2`` fast path).
- ``run_flashinfer_cute_dsl_sdpa_ragged``:
  single-call varlen ragged ``[sum(S_q), H, D]`` x ``[sum(S_kv), H, D]`` FMHA supporting
  head-as-batch asymmetric Q-row delegation (``H=1, B_eff=7..9, S_q[b] != S_kv[b]``).
- ``flashinfer_cute_dsl_sdpa_asym`` / ``run_flashinfer_cute_dsl_sdpa_asym``:
  unequal-length ``q: [B, S_q, H, D]``, ``k, v: [B, S_kv, H, D]`` FMHA.
- ``run_flashinfer_cute_dsl_sdpa_deleg``:
  executes a local ``H3FmhaDelegationPlan`` in either ``ragged`` (1 launch) or
  ``two_call`` (full prefix + unequal-length partial slice) mode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from .fmha_delegation import H3FmhaDelegationPlan

FLASHINFER_CUTE_HEAD_DIM = 128
FLASHINFER_CUTE_MIN_SEQ_LEN = 64
_WORKSPACE_BYTES = 256 * 1024 * 1024  # 256 MiB per device

_FI_WORKSPACES: dict[int, torch.Tensor] = {}
_FI_CACHE: dict[tuple[Any, ...], tuple[Any, torch.Tensor, torch.Tensor]] = {}
_FI_RAGGED_CACHE: dict[
    tuple[Any, ...], tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
] = {}
_FI_FAILED = False
_FI_RAGGED_FAILED = False
_SM100_PLUS: bool | None = None


def _is_sm100_plus() -> bool:
    global _SM100_PLUS
    if _SM100_PLUS is None:
        _SM100_PLUS = bool(torch.cuda.is_available() and get_sm_version() >= 100)
    return _SM100_PLUS


def flashinfer_cute_dsl_sdpa_available() -> bool:
    """Return True when SM100+ FlashInfer CuTe-DSL NHD FMHA can execute."""
    return not _FI_FAILED and IS_FLASHINFER_AVAILABLE and _is_sm100_plus()


def flashinfer_cute_dsl_sdpa_ragged_available() -> bool:
    """Return True when SM100+ FlashInfer CuTe-DSL ragged/asymmetric FMHA can execute."""
    return not _FI_RAGGED_FAILED and flashinfer_cute_dsl_sdpa_available()


def cleanup_flashinfer_cute_caches() -> None:
    """Release cached FlashInfer CuTe-DSL wrappers and per-device scratch workspaces."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for dev_idx in list(_FI_WORKSPACES.keys()):
            torch.cuda.current_stream(dev_idx).synchronize()
    _FI_CACHE.clear()
    _FI_RAGGED_CACHE.clear()
    _FI_WORKSPACES.clear()


def _get_or_alloc_workspace(device: torch.device) -> tuple[int, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _FI_WORKSPACES.get(dev_idx)
    if ws is None:
        with torch.cuda.device(device), torch.inference_mode(False):
            ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        _FI_WORKSPACES[dev_idx] = ws
    return dev_idx, ws


def _get_fi_wrapper(
    device: torch.device,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    scale: float,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    import flashinfer

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, batch, seq_len, num_heads, head_dim, dtype, round(float(scale), 10))
    entry = _FI_CACHE.get(key)
    if entry is not None:
        return entry

    with torch.cuda.device(device):
        _, ws = _get_or_alloc_workspace(device)
        indptr_gpu = torch.arange(
            0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device=device
        )
        indptr_cpu = torch.arange(
            0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device="cpu"
        )
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, kv_layout="NHD", backend="cute-dsl"
        )
        plan_kwargs = dict(
            num_qo_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            causal=False,
            sm_scale=float(scale),
            q_data_type=dtype,
            kv_data_type=dtype,
            o_data_type=dtype,
        )
        try:
            wrapper.plan(
                indptr_gpu,
                indptr_gpu,
                max_token_per_sequence=seq_len,
                max_sequence_kv=seq_len,
                qo_indptr_cpu=indptr_cpu,
                kv_indptr_cpu=indptr_cpu,
                **plan_kwargs,
            )
        except TypeError:
            wrapper.plan(indptr_gpu, indptr_gpu, **plan_kwargs)
        entry = (wrapper, indptr_gpu, indptr_cpu)
        _FI_CACHE[key] = entry
        return entry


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
) -> Any:
    import flashinfer

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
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
    entry = _FI_RAGGED_CACHE.get(key)
    if entry is not None:
        return entry[0]

    with torch.cuda.device(device), torch.inference_mode(False):
        _, ws = _get_or_alloc_workspace(device)
        # Keep private owned copies in cache so wrapper's planned indptr references stay live.
        qo_gpu_owned = qo_indptr_gpu.to(device=device, dtype=torch.int32).contiguous().clone()
        kv_gpu_owned = kv_indptr_gpu.to(device=device, dtype=torch.int32).contiguous().clone()
        qo_cpu_owned = qo_indptr_cpu.to(device="cpu", dtype=torch.int32).contiguous().clone()
        kv_cpu_owned = kv_indptr_cpu.to(device="cpu", dtype=torch.int32).contiguous().clone()

        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, kv_layout="NHD", backend="cute-dsl"
        )
        plan_kwargs = dict(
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

        _FI_RAGGED_CACHE[key] = (wrapper, qo_gpu_owned, kv_gpu_owned, qo_cpu_owned, kv_cpu_owned)
        return wrapper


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
        qb = q_rag[q0:q1].unsqueeze(0).transpose(1, 2)  # [1, H, S_q, D]
        kb = k_rag[k0:k1].unsqueeze(0).transpose(1, 2)  # [1, H, S_kv, D]
        vb = v_rag[k0:k1].unsqueeze(0).transpose(1, 2)  # [1, H, S_kv, D]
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
    """Execute single-call ragged FlashInfer SM100 CuTe-DSL FMHA (with exact SDPA fallback)."""
    global _FI_RAGGED_FAILED
    total_q, num_heads, head_dim = q_rag.shape
    if total_q == 0:
        return q_rag.new_empty(q_rag.shape)

    if (
        not _FI_RAGGED_FAILED
        and not _FI_FAILED
        and IS_FLASHINFER_AVAILABLE
        and q_rag.is_cuda
        and q_rag.dtype in (torch.bfloat16, torch.float16)
        and k_rag.dtype == q_rag.dtype
        and v_rag.dtype == q_rag.dtype
        and head_dim == FLASHINFER_CUTE_HEAD_DIM
        and max_q >= FLASHINFER_CUTE_MIN_SEQ_LEN
        and max_kv >= FLASHINFER_CUTE_MIN_SEQ_LEN
        and _is_sm100_plus()
    ):
        try:
            wrapper = _get_fi_ragged_wrapper(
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
            q_c = q_rag if q_rag.is_contiguous() else q_rag.contiguous()
            k_c = k_rag if k_rag.is_contiguous() else k_rag.contiguous()
            v_c = v_rag if v_rag.is_contiguous() else v_rag.contiguous()
            return wrapper.run(q_c, k_c, v_c)
        except Exception as exc:  # noqa: BLE001
            _FI_RAGGED_FAILED = True
            logger.warning(
                f"H3FlashInferCuteDslSDPA(ragged) failed; falling back to PyTorch SDPA: {exc}"
            )

    return _fallback_sdpa_ragged(q_rag, k_rag, v_rag, qo_indptr_cpu, kv_indptr_cpu, scale)


def run_flashinfer_cute_dsl_sdpa_asym(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Execute unequal-length ``q: [B, S_q, H, D]``, ``k, v: [B, S_kv, H, D]`` FMHA."""
    batch, s_q, num_heads, head_dim = q.shape
    s_kv = k.shape[1]
    if batch == 0 or s_q == 0:
        return q.new_empty(q.shape)

    qo_cpu = torch.arange(0, (batch + 1) * s_q, s_q, dtype=torch.int32, device="cpu")
    kv_cpu = torch.arange(0, (batch + 1) * s_kv, s_kv, dtype=torch.int32, device="cpu")
    qo_gpu = qo_cpu.to(device=q.device)
    kv_gpu = kv_cpu.to(device=q.device)
    q_rag = (
        q.view(batch * s_q, num_heads, head_dim)
        if q.is_contiguous()
        else q.contiguous().view(batch * s_q, num_heads, head_dim)
    )
    k_rag = (
        k.view(batch * s_kv, num_heads, head_dim)
        if k.is_contiguous()
        else k.contiguous().view(batch * s_kv, num_heads, head_dim)
    )
    v_rag = (
        v.view(batch * s_kv, num_heads, head_dim)
        if v.is_contiguous()
        else v.contiguous().view(batch * s_kv, num_heads, head_dim)
    )
    out_rag = run_flashinfer_cute_dsl_sdpa_ragged(
        q_rag, k_rag, v_rag, qo_gpu, kv_gpu, qo_cpu, kv_cpu, s_q, s_kv, scale
    )
    return out_rag.view(batch, s_q, num_heads, head_dim)


def run_flashinfer_cute_dsl_sdpa_deleg(
    q_rag: torch.Tensor,
    k_rag: torch.Tensor,
    v_rag: torch.Tensor,
    plan: H3FmhaDelegationPlan,
    scale: float,
) -> torch.Tensor:
    """Execute delegated FMHA for ``plan`` in ``ragged`` (1-call) or ``two_call`` mode."""
    if plan.exec_mode != "two_call":
        return run_flashinfer_cute_dsl_sdpa_ragged(
            q_rag,
            k_rag,
            v_rag,
            plan.local_qo_indptr_gpu,
            plan.local_kv_indptr_gpu,
            plan.local_qo_indptr_cpu,
            plan.local_kv_indptr_cpu,
            plan.local_max_q,
            plan.valid_seq_len,
            scale,
        )

    # Optional two-call execution mode: run contiguous full-length prefix as one call
    # and each unequal-length partial slice as a separate S_q != S_kv call.
    s_kv = plan.valid_seq_len
    tasks = plan.local_tasks
    n_full_prefix = 0
    while n_full_prefix < len(tasks) and tasks[n_full_prefix].seqlen_q == s_kv:
        n_full_prefix += 1

    parts: list[torch.Tensor] = []
    if n_full_prefix > 0:
        q_end = n_full_prefix * s_kv
        kv_end = n_full_prefix * s_kv
        qo_p_cpu = plan.local_qo_indptr_cpu[: n_full_prefix + 1]
        kv_p_cpu = plan.local_kv_indptr_cpu[: n_full_prefix + 1]
        qo_p_gpu = plan.local_qo_indptr_gpu[: n_full_prefix + 1]
        kv_p_gpu = plan.local_kv_indptr_gpu[: n_full_prefix + 1]
        parts.append(
            run_flashinfer_cute_dsl_sdpa_ragged(
                q_rag[:q_end],
                k_rag[:kv_end],
                v_rag[:kv_end],
                qo_p_gpu,
                kv_p_gpu,
                qo_p_cpu,
                kv_p_cpu,
                s_kv,
                s_kv,
                scale,
            )
        )

    for idx in range(n_full_prefix, len(tasks)):
        seg = tasks[idx]
        q0 = seg.q_base_tok
        q1 = q0 + seg.seqlen_q
        k0 = idx * s_kv
        k1 = k0 + s_kv
        out_i = run_flashinfer_cute_dsl_sdpa_asym(
            q_rag[q0:q1].unsqueeze(0),
            k_rag[k0:k1].unsqueeze(0),
            v_rag[k0:k1].unsqueeze(0),
            scale,
        )
        parts.append(out_i.squeeze(0))

    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)


def run_flashinfer_cute_dsl_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Execute zero-copy NHD FlashInfer SM100 CuTe-DSL FMHA directly (no custom_op overhead)."""
    global _FI_FAILED
    batch, seq_len, num_heads, head_dim = q.shape
    if seq_len == 0:
        return q.new_empty(q.shape)

    if (
        not _FI_FAILED
        and IS_FLASHINFER_AVAILABLE
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and head_dim == FLASHINFER_CUTE_HEAD_DIM
        and seq_len >= FLASHINFER_CUTE_MIN_SEQ_LEN
        and _is_sm100_plus()
    ):
        try:
            wrapper, _, _ = _get_fi_wrapper(
                q.device, batch, seq_len, num_heads, head_dim, q.dtype, scale
            )
            q_rag = (
                q.view(batch * seq_len, num_heads, head_dim)
                if q.is_contiguous()
                else q.contiguous().view(batch * seq_len, num_heads, head_dim)
            )
            k_rag = (
                k.view(batch * seq_len, num_heads, head_dim)
                if k.is_contiguous()
                else k.contiguous().view(batch * seq_len, num_heads, head_dim)
            )
            v_rag = (
                v.view(batch * seq_len, num_heads, head_dim)
                if v.is_contiguous()
                else v.contiguous().view(batch * seq_len, num_heads, head_dim)
            )
            out = wrapper.run(q_rag, k_rag, v_rag)
            return out.view(batch, seq_len, num_heads, head_dim)
        except Exception as exc:  # noqa: BLE001
            _FI_FAILED = True
            logger.warning(f"H3FlashInferCuteDslSDPA failed; falling back to PyTorch SDPA: {exc}")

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


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_flashinfer_cute_dsl_sdpa_u8",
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
    """Zero-copy NHD FlashInfer SM100 CuTe-DSL FMHA (cached plan, 0 Dynamo graph breaks)."""
    return run_flashinfer_cute_dsl_sdpa(q, k, v, scale)


@flashinfer_cute_dsl_sdpa.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(q)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_flashinfer_cute_dsl_sdpa_asym_u8",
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
    """Unequal-length NHD FlashInfer SM100 CuTe-DSL FMHA (``q: [B, S_q, H, D]``)."""
    return run_flashinfer_cute_dsl_sdpa_asym(q, k, v, scale)


@flashinfer_cute_dsl_sdpa_asym.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(q)
