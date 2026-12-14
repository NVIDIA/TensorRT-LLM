# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in FlashInfer KDA prefill for the Kimi K3 KDA mixer.

``TLLM_KDA_FLASHINFER_PREFILL=1`` routes KDA context (prefill) batches through the
FlashInfer BT16 / Small-BH chunk kernels and the CuTe DSL fused token-major prefill
convolution (``trtllm::kda_prefill_flashinfer`` and ``trtllm::kda_prefill_conv``,
``custom_ops/cute_dsl_kimi_k3_flashinfer_ops.py``). Unset or ``0`` (the default) leaves
the in-tree prefill untouched: the mixer runs its own path, the metadata adds nothing
and no FlashInfer KDA module is imported.

Decode and multi-token verification are shared and unchanged. The FlashInfer prefill
reads and writes the same value-first ``[slots, H, V, K]`` recurrent pool and the same
``[slots, 3D, W - 1]`` convolution pool as the in-tree prefill and decode.
"""

from __future__ import annotations

import importlib
import math
import os
from types import ModuleType
from typing import TYPE_CHECKING, Callable, Optional

import torch

from tensorrt_llm.logger import logger

from .. import k3_ctx_host_trim as _host_trim
from ..mamba.causal_conv1d import causal_conv1d_fn
from ..mamba.recurrent_state_cache import (
    plan_recurrent_state_rows_reset,
    reset_recurrent_state_rows,
    reset_recurrent_state_rows_planned,
)
from . import _kda_trusted_launch as _trusted_launch
from ._kda_flashinfer_schedule import FLASHINFER_PREFILL_ENV, flashinfer_prefill_requested
from ._kda_kernels import get_kda_sm_version, is_kda_optimized_supported

if TYPE_CHECKING:
    from .kimi_kda_mixer import KimiKDALinearAttention

_OPS_MODULE = "tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_flashinfer_ops"


def load_flashinfer_prefill_ops() -> ModuleType:
    """Import the FlashInfer KDA prefill ops module (registers its two ops)."""
    return importlib.import_module(_OPS_MODULE)


def flashinfer_prefill_unavailable_reason(mixer: KimiKDALinearAttention) -> Optional[str]:
    """``None`` when ``mixer`` can run the FlashInfer prefill, else the reason it cannot."""
    if os.environ.get("TLLM_KDA_ENABLE_OPT_PREFILL", "1") != "1":
        return "TLLM_KDA_ENABLE_OPT_PREFILL disables the optimized prefill"
    if mixer.head_k_dim != 128 or mixer.head_dim != 128:
        return f"head dims {mixer.head_k_dim}/{mixer.head_dim} are not 128"
    if mixer.conv_size != 4:
        return f"short convolution width {mixer.conv_size} is not 4"
    bound = mixer.gate_lower_bound
    if bound is None or not math.isfinite(bound) or bound >= 0:
        return f"gate lower bound {bound!r} is not finite and negative"
    if not is_kda_optimized_supported():
        return f"SM{get_kda_sm_version()} is not SM100, SM103 or SM107"
    from ...cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        return "the CuTe DSL is not available"
    try:
        load_flashinfer_prefill_ops()
    except ImportError as exc:
        return f"the FlashInfer KDA prefill ops do not import ({exc})"
    return None


def select_flashinfer_prefill(mixer: KimiKDALinearAttention) -> bool:
    """Decide the prefill path of one mixer; log the engagement line once per process.

    Returns ``False`` without importing anything when the flag is unset or ``0``. When the
    flag is ``1`` but the mixer cannot run the FlashInfer prefill, the in-tree prefill
    stays selected and a warning names the reason.
    """
    if not flashinfer_prefill_requested():
        return False
    reason = flashinfer_prefill_unavailable_reason(mixer)
    if reason is not None:
        logger.warning_once(
            f"{FLASHINFER_PREFILL_ENV}=1 ignored: {reason}; Kimi K3 KDA prefill stays on the "
            "in-tree path.",
            key="kimi_k3_kda_flashinfer_prefill_unavailable",
        )
        return False
    logger.info_once(
        "Kimi K3 KDA prefill: FlashInfer BT16/Small-BH chunk kernels with the fused "
        f"token-major convolution ({FLASHINFER_PREFILL_ENV}=1)",
        key="kimi_k3_kda_flashinfer_prefill",
    )
    return True


def kda_layout_qkv(
    packed: torch.Tensor,
    num_heads: int,
    head_dim: int,
    l2_norm_eps: float = 1e-6,
    *,
    normalize_qk: bool = True,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Portable layout conversion for the unfused convolution fallback.

    ``packed`` is the channel-major ``[3 * H * D, T]`` convolution output; the result is
    ``[1, T, H, D]`` Q/K/V. The fused path produces this layout directly in the
    convolution kernel and normalizes Q/K within the recurrent kernel.
    """
    if packed.ndim != 2 or packed.shape[0] != 3 * num_heads * head_dim:
        raise ValueError("Expected packed [3 * H * D, T] convolution output")
    qkv = tuple(
        t.t().reshape(1, packed.shape[1], num_heads, head_dim).contiguous()
        for t in packed.chunk(3, dim=0)
    )
    if normalize_qk:
        q, k, v = qkv

        def normalize(t):
            f = t.float()
            return (f * torch.rsqrt((f * f).sum(-1, keepdim=True) + l2_norm_eps)).to(t.dtype)

        qkv = (normalize(q), normalize(k), v)
    if out is not None:
        if len(out) != 3 or any(
            dst.shape != src.shape
            or dst.dtype != src.dtype
            or dst.device != src.device
            or not dst.is_contiguous()
            for dst, src in zip(out, qkv)
        ):
            raise ValueError("Invalid KDA layout output buffers")
        for dst, src in zip(out, qkv):
            dst.copy_(src)
        return out
    return qkv


def can_use_indexed_flashinfer_prefill(
    *,
    state_pool: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_states: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    num_sequences: int,
    num_tokens: int,
) -> bool:
    """Return whether the FlashInfer prefill can update this V-first pool directly."""
    if num_tokens == 0:
        return False
    if (
        cu_seqlens is None
        or cu_seqlens.dtype != torch.int64
        or cu_seqlens.shape != (num_sequences + 1,)
        or not cu_seqlens.is_contiguous()
    ):
        return False
    if state_pool.dtype not in (torch.bfloat16, torch.float32) or state_pool.ndim != 4:
        return False
    _, H, V, K = state_pool.shape
    if state_pool.stride()[1:] != (V * K, K, 1):
        return False
    if (
        (V, K) != (128, 128)
        or state_pool.stride(0) < H * V * K
        or state_pool.stride(0) * state_pool.element_size() % 16
    ):
        return False
    if state_pool.data_ptr() % 16:
        return False
    if (
        state_indices.ndim != 1
        or state_indices.shape[0] != num_sequences
        or state_indices.dtype != torch.int32
        or not state_indices.is_contiguous()
    ):
        return False
    if (
        has_initial_states.ndim != 1
        or has_initial_states.shape[0] != num_sequences
        or has_initial_states.dtype != torch.bool
        or not has_initial_states.is_contiguous()
    ):
        return False
    if state_pool.device != state_indices.device or state_pool.device != has_initial_states.device:
        return False
    return True


_DIRECT_IMPLS: dict = {}


def _kda_op(name: str):
    """``torch.ops.trtllm.<name>``, or with ``KDA_DIRECT`` its registered CUDA implementation.

    ``torch.library.custom_op`` registers its Python function as the CUDA kernel of the op and the
    dispatcher's CUDA entry (``backend_impl``) calls exactly ``op._backend_fns["cuda"]``, so calling
    that directly runs the same code on the same arguments. What the dispatcher adds around it is the
    autograd / ADInplaceOrView bookkeeping (a version bump of the mutated pool and convolution
    state, which nothing in the serving path reads) and the output aliasing check. Under
    ``torch.compile`` the op must stay a graph node, so it is never bypassed there.
    """
    if _host_trim.KDA_DIRECT and not torch.compiler.is_compiling():
        impl = _DIRECT_IMPLS.get(name)
        if impl is None:
            impl = False
            try:
                op = getattr(load_flashinfer_prefill_ops(), name)
                fn = op._backend_fns.get("cuda")
                if callable(fn):
                    impl = fn
            except (ImportError, AttributeError, TypeError):
                impl = False
            _DIRECT_IMPLS[name] = impl
        if impl:
            return impl
    return getattr(torch.ops.trtllm, name)


def _project_conv_input(
    mixer: KimiKDALinearAttention, x: torch.Tensor, x2d: torch.Tensor
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Token-major ``[T, 3D or 4D]`` q|k|v(|g) for the fused conv, else the packed ``[3D, T]``."""
    if not mixer._kda_fi_fuse_conv:
        return mixer._project_packed_conv_input(x, x2d)
    d = mixer.proj_size
    if mixer._qkvg_proj_weight is not None:
        qkvg = torch.nn.functional.linear(x, mixer._qkvg_proj_weight)
    elif mixer.qkvg_proj is not None:
        qkvg = mixer.qkvg_proj(x)
    else:
        qkvg = torch.cat((mixer.q_proj(x), mixer.k_proj(x), mixer.v_proj(x)), dim=-1)
    onorm_g = qkvg[..., 3 * d : 4 * d] if qkvg.shape[-1] == 4 * d else None
    return qkvg.squeeze(0), onorm_g


def _convolve(
    mixer: KimiKDALinearAttention,
    conv_input: torch.Tensor,
    slot_indices: torch.Tensor,
    has_init: torch.Tensor,
    conv_pool: torch.Tensor,
    mamba_metadata,
    num_prefills: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convolve, update the live convolution cache and return raw ``[1, T, H, D]`` Q/K/V."""
    assert mixer._packed_conv_weight is not None
    query_start_loc = mamba_metadata.query_start_loc[: num_prefills + 1]
    if mixer._kda_fi_fuse_conv:
        return _kda_op("kda_prefill_conv")(
            conv_input,
            mixer._packed_conv_weight,
            conv_pool,
            query_start_loc,
            slot_indices,
            has_init,
            getattr(mamba_metadata, "kda_max_seqlen", conv_input.shape[0]),
        )
    packed = causal_conv1d_fn(
        conv_input,
        mixer._packed_conv_weight,
        query_start_loc=query_start_loc,
        cache_indices=mamba_metadata.state_indices[:num_prefills],
        has_initial_state=has_init,
        conv_states=conv_pool,
        activation="silu",
    )
    return kda_layout_qkv(packed, mixer.num_heads, mixer.head_dim, normalize_qk=False)


def project_gate_beta(
    mixer: KimiKDALinearAttention, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forget-gate logits ``[1, T, H, D]`` and beta logits ``[1, T, H]`` of ``x``.

    ``x`` is ``[1, T, hidden]``. Row-wise in ``T``: nothing here reads the batch metadata.
    """
    from einops import rearrange

    if mixer._bfa_proj_weight is not None:
        bfa = torch.nn.functional.linear(x, mixer._bfa_proj_weight)
        f_a = bfa[..., : mixer.head_dim]
        beta = bfa[..., mixer.head_dim : mixer.head_dim + mixer.num_heads]
        g = mixer.f_b_proj(f_a)
    else:
        g = mixer.f_b_proj(mixer.f_a_proj(x))
        beta = mixer.b_proj(x)
    g = rearrange(g, "... (h d) -> ... h d", d=mixer.head_dim)
    return g, beta


class _PrefillPlan:
    """Batch-metadata views and validation verdict shared by every KDA layer of one batch.

    Built once per (metadata buffers, request count) by ``get_prefill_plan``. The slices are
    views of the metadata's persistent buffers, so they follow the buffers' in-place updates;
    ``ok`` only depends on the dtype, shape, contiguity and device of those views.
    """

    __slots__ = (
        "state_indices",
        "has_init",
        "query_start_loc",
        "query_start_loc_long",
        "num_prefills",
        "slot_indices",
        "has_init_rows",
        "cu_seqlens",
        "cu_seqlens_conv",
        "device",
        "ok",
        "seq_order",
        "cu_chunks",
        "conv_ok",
        "conv_ptrs",
        "fi_ok",
        "fi_ptrs",
    )


def get_prefill_plan(mamba_metadata, num_prefills: int) -> Optional[_PrefillPlan]:
    """The ``_PrefillPlan`` of this batch's metadata, or ``None`` when the base path must run.

    The cache lives on ``mamba_metadata``. Its key holds strong references to the four metadata
    buffers and the request count, compared by identity: the metadata creates new
    ``query_start_loc`` views on every ``prepare``, so the plan is rebuilt once per batch and
    shared by every layer of that batch, and a reallocated buffer can never match a stale plan.
    """
    if num_prefills <= 0:
        return None
    state_indices = mamba_metadata.state_indices
    has_init = mamba_metadata.has_initial_states
    qsl = mamba_metadata.query_start_loc
    qsl_long = mamba_metadata.query_start_loc_long
    seq_order = getattr(mamba_metadata, "kda_seq_order", None)
    cu_chunks = getattr(mamba_metadata, "kda_cu_chunks", None)
    plan = getattr(mamba_metadata, "_k3_ctx_trim_plan", None)
    if (
        plan is not None
        and plan.state_indices is state_indices
        and plan.has_init is has_init
        and plan.query_start_loc is qsl
        and plan.query_start_loc_long is qsl_long
        and plan.seq_order is seq_order
        and plan.cu_chunks is cu_chunks
        and plan.num_prefills == num_prefills
    ):
        return plan if plan.ok else None
    plan = _PrefillPlan()
    plan.state_indices = state_indices
    plan.has_init = has_init
    plan.query_start_loc = qsl
    plan.query_start_loc_long = qsl_long
    plan.num_prefills = num_prefills
    plan.seq_order = seq_order
    plan.cu_chunks = cu_chunks
    plan.ok = False
    plan.conv_ok = False
    plan.fi_ok = False
    plan.conv_ptrs = plan.fi_ptrs = frozenset()
    if qsl is not None and qsl_long is not None:
        slot_indices = state_indices[:num_prefills]
        has_init_rows = has_init[:num_prefills]
        cu_seqlens = qsl_long[: num_prefills + 1]
        plan.slot_indices = slot_indices
        plan.has_init_rows = has_init_rows
        plan.cu_seqlens = cu_seqlens
        plan.cu_seqlens_conv = qsl[: num_prefills + 1]
        plan.device = slot_indices.device
        # The metadata-only checks of can_use_indexed_flashinfer_prefill.
        plan.ok = (
            cu_seqlens.dtype == torch.int64
            and cu_seqlens.shape == (num_prefills + 1,)
            and cu_seqlens.is_contiguous()
            and slot_indices.ndim == 1
            and slot_indices.shape[0] == num_prefills
            and slot_indices.dtype == torch.int32
            and slot_indices.is_contiguous()
            and has_init_rows.ndim == 1
            and has_init_rows.shape[0] == num_prefills
            and has_init_rows.dtype == torch.bool
            and has_init_rows.is_contiguous()
            and slot_indices.device == has_init_rows.device
        )
        if plan.ok:
            # The extra operand checks of the two ops (see _kda_trusted_launch.py).
            starts = plan.cu_seqlens_conv
            device = slot_indices.device
            plan.conv_ok = (
                starts.dtype == torch.int32
                and starts.shape == (num_prefills + 1,)
                and starts.is_contiguous()
                and starts.device == device
                and has_init_rows.device == device
            )
            plan.conv_ptrs = frozenset(
                t.untyped_storage().data_ptr() for t in (starts, slot_indices, has_init_rows)
            )
            sched_ok = (seq_order is None) == (cu_chunks is None)
            fi_ptrs = [slot_indices, cu_seqlens]
            if seq_order is not None and cu_chunks is not None:
                sched_ok = (
                    sched_ok
                    and seq_order.device == device
                    and seq_order.dtype == torch.int32
                    and seq_order.shape == (num_prefills,)
                    and seq_order.is_contiguous()
                    and cu_chunks.device == device
                    and cu_chunks.dtype == torch.int32
                    and cu_chunks.shape == (num_prefills + 1,)
                    and cu_chunks.is_contiguous()
                )
                fi_ptrs += [seq_order, cu_chunks]
            plan.fi_ok = sched_ok and cu_seqlens.device == device
            plan.fi_ptrs = frozenset(t.untyped_storage().data_ptr() for t in fi_ptrs)
    try:
        mamba_metadata._k3_ctx_trim_plan = plan
    except AttributeError:
        return None
    return plan if plan.ok else None


def _pool_verdict(mixer: KimiKDALinearAttention, state_pool: torch.Tensor, device: torch.device):
    """Reset plan of this layer's recurrent pool, or ``None`` when the pool cannot take the prefill.

    The pool-only checks of ``can_use_indexed_flashinfer_prefill`` and of
    ``reset_recurrent_state_rows`` read the dtype, shape, strides, device and the 16-byte
    alignment of the base pointer, so the verdict is keyed on exactly those.
    """
    sig = (
        state_pool.dtype,
        state_pool.shape,
        state_pool.stride(),
        state_pool.device,
        state_pool.data_ptr() & 15,
    )
    cached = mixer.__dict__.get("_k3_ctx_trim_pool")
    if cached is None or cached[0] != sig:
        reset_plan = None
        if state_pool.dtype in (torch.bfloat16, torch.float32) and state_pool.ndim == 4:
            _, H, V, K = state_pool.shape
            if (
                state_pool.stride()[1:] == (V * K, K, 1)
                and (V, K) == (128, 128)
                and state_pool.stride(0) >= H * V * K
                and state_pool.stride(0) * state_pool.element_size() % 16 == 0
                and state_pool.data_ptr() % 16 == 0
            ):
                try:
                    reset_plan = plan_recurrent_state_rows_reset(state_pool)
                except ValueError:
                    reset_plan = None
        cached = (sig, reset_plan)
        mixer.__dict__["_k3_ctx_trim_pool"] = cached
    if cached[1] is None or state_pool.device != device:
        return None
    return cached[1]


def _bf16_operand(t: torch.Tensor) -> torch.Tensor:
    """``t.to(torch.bfloat16)``; for a BF16 tensor that is ``t`` itself, so skip the call."""
    if _host_trim.KDA_CONST and t.dtype == torch.bfloat16:
        return t
    return t.to(torch.bfloat16)


def _f32_contiguous_operand(t: torch.Tensor) -> torch.Tensor:
    """``t.float().contiguous()``; for an FP32 contiguous tensor that is ``t`` itself."""
    if _host_trim.KDA_CONST and t.dtype == torch.float32 and t.is_contiguous():
        return t
    return t.float().contiguous()


# Whether this process has logged that the context host trim engaged.
_HOST_TRIM_LOGGED = False


def _log_host_trim_engaged() -> None:
    """Log once per process that a KDA prefill ran with ``TRTLLM_K3_CTX_HOST_TRIM=1``."""
    global _HOST_TRIM_LOGGED
    _HOST_TRIM_LOGGED = True
    logger.info(
        "K3 context host trim engaged (TRTLLM_K3_CTX_HOST_TRIM=1): first KDA prefill in this process"
    )


def run_prefill_core(
    mixer: KimiKDALinearAttention,
    conv_input: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    mamba_metadata,
    num_prefills: int,
    conv_pool: torch.Tensor,
    ssm_pool: torch.Tensor,
    layer_cache=None,
    num_tokens: Optional[int] = None,
    plan: Optional[_PrefillPlan] = None,
) -> torch.Tensor:
    """The batch-dependent part of the FlashInfer prefill: reset, convolution, chunk recurrence.

    ``conv_input`` ``[T, 3D or 4D]`` (or ``[3D, T]`` on the unfused convolution), ``g``
    ``[1, T, H, D]`` and ``beta`` ``[1, T, H]`` are the row-wise projections of the context
    tokens. With ``num_tokens`` set, only that many leading token rows are real and the rest
    is padding: the unfused ``[3D, T]`` layout is not supported then. Returns the recurrence
    output ``[1, num_tokens, H, D]`` (BF16); the selected rows of the recurrent and convolution
    pools hold each request's state after its last token.

    ``plan`` (``get_prefill_plan`` of ``mamba_metadata``) carries the metadata views and the
    batch-level validation verdict; without it every call validates.
    """
    if _host_trim.HOST_TRIM and not _HOST_TRIM_LOGGED:
        _log_host_trim_engaged()
    if plan is not None and plan.num_prefills == num_prefills and cu_seqlens is plan.cu_seqlens:
        planned = _run_prefill_core_planned(
            mixer,
            conv_input,
            g,
            beta,
            plan,
            mamba_metadata,
            conv_pool,
            ssm_pool,
            layer_cache,
            num_tokens,
        )
        if planned is not None:
            return planned
    # The metadata owns stable int32 slot indices; never convert per layer.
    slot_indices = mamba_metadata.state_indices[:num_prefills]
    has_init = mamba_metadata.has_initial_states[:num_prefills]
    if num_tokens is not None and num_tokens != g.shape[1]:
        if num_tokens > g.shape[1]:
            raise ValueError(f"{num_tokens} KDA prefill tokens exceed the {g.shape[1]} rows given")
        if not mixer._kda_fi_fuse_conv:
            raise ValueError("Padded KDA prefill rows need the fused token-major convolution")
        conv_input = conv_input[:num_tokens]
        g = g[:, :num_tokens]
        beta = beta[:, :num_tokens]
    if not can_use_indexed_flashinfer_prefill(
        state_pool=ssm_pool,
        state_indices=slot_indices,
        has_initial_states=has_init,
        cu_seqlens=cu_seqlens,
        num_sequences=num_prefills,
        num_tokens=g.shape[1],
    ):
        raise ValueError("Unsupported FlashInfer KDA state layout or prepared metadata")
    # Fresh requests start from zero state; the recurrence then updates the rows in place.
    reset_recurrent_state_rows(ssm_pool, slot_indices, has_init)
    q, k, v = _convolve(
        mixer, conv_input, slot_indices, has_init, conv_pool, mamba_metadata, num_prefills
    )

    a_log = mixer._A_log_f32 if mixer._A_log_f32 is not None else mixer.A_log
    dt_bias = mixer._dt_bias_f32 if mixer._dt_bias_f32 is not None else mixer.dt_bias
    o = _kda_op("kda_prefill_flashinfer")(
        q,
        k,
        v,
        g,
        _bf16_operand(beta),
        ssm_pool,
        slot_indices,
        cu_seqlens,
        _f32_contiguous_operand(a_log),
        _f32_contiguous_operand(dt_bias),
        mixer.head_k_dim**-0.5,
        mixer.gate_lower_bound,
        mixer._kda_fi_mode,
        getattr(mamba_metadata, "kda_max_seqlen", 0),
        getattr(mamba_metadata, "kda_seq_order", None),
        getattr(mamba_metadata, "kda_cu_chunks", None),
    )
    # Fused-verify replay caches: seed the committed conv window so the first verify
    # round convolves the correct history.
    mixer._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)
    return o


def _run_prefill_core_planned(
    mixer: KimiKDALinearAttention,
    conv_input: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    plan: _PrefillPlan,
    mamba_metadata,
    conv_pool: torch.Tensor,
    ssm_pool: torch.Tensor,
    layer_cache,
    num_tokens: Optional[int],
) -> Optional[torch.Tensor]:
    """``run_prefill_core`` with the batch and pool validation answered by cached verdicts.

    Same state reset, convolution and recurrence launches with the same arguments. Returns
    ``None`` (before any launch) whenever the base path has to decide: unsupported layout,
    padded rows on the unfused convolution, or inconsistent row counts, so the base path raises
    its own errors.
    """
    rows = g.shape[1]
    if num_tokens is not None and num_tokens != rows:
        if num_tokens > rows or not mixer._kda_fi_fuse_conv:
            return None
        rows = num_tokens
    if rows == 0 or not mixer._kda_fi_fuse_conv:
        return None
    reset_plan = _pool_verdict(mixer, ssm_pool, plan.device)
    if reset_plan is None:
        return None
    if rows != g.shape[1]:
        conv_input = conv_input[:rows]
        g = g[:, :rows]
        beta = beta[:, :rows]
    slot_indices = plan.slot_indices
    has_init = plan.has_init_rows
    # Fresh requests start from zero state; the recurrence then updates the rows in place.
    reset_recurrent_state_rows_planned(ssm_pool, slot_indices, has_init, reset_plan)
    assert mixer._packed_conv_weight is not None
    conv_max_seqlen = getattr(mamba_metadata, "kda_max_seqlen", conv_input.shape[0])
    qkv = (
        _trusted_launch.convolve(mixer, conv_input, plan, conv_pool, conv_max_seqlen)
        if _host_trim.KDA_LAUNCH
        else None
    )
    if qkv is None:
        qkv = _kda_op("kda_prefill_conv")(
            conv_input,
            mixer._packed_conv_weight,
            conv_pool,
            plan.cu_seqlens_conv,
            slot_indices,
            has_init,
            conv_max_seqlen,
        )
    q, k, v = qkv
    a_log = mixer._A_log_f32 if mixer._A_log_f32 is not None else mixer.A_log
    dt_bias = mixer._dt_bias_f32 if mixer._dt_bias_f32 is not None else mixer.dt_bias
    a_log = _f32_contiguous_operand(a_log)
    dt_bias = _f32_contiguous_operand(dt_bias)
    fi_max_seqlen = getattr(mamba_metadata, "kda_max_seqlen", 0)
    beta = _bf16_operand(beta)
    o = (
        _trusted_launch.recurrence(
            mixer,
            q,
            k,
            v,
            g,
            beta,
            ssm_pool,
            plan,
            a_log,
            dt_bias,
            mixer._kda_fi_mode,
            fi_max_seqlen,
        )
        if _host_trim.KDA_LAUNCH
        else None
    )
    if o is None:
        o = _kda_op("kda_prefill_flashinfer")(
            q,
            k,
            v,
            g,
            beta,
            ssm_pool,
            slot_indices,
            plan.cu_seqlens,
            a_log,
            dt_bias,
            mixer.head_k_dim**-0.5,
            mixer.gate_lower_bound,
            mixer._kda_fi_mode,
            fi_max_seqlen,
            getattr(mamba_metadata, "kda_seq_order", None),
            getattr(mamba_metadata, "kda_cu_chunks", None),
        )
    mixer._sync_kda_replay_conv_window(layer_cache, slot_indices, conv_pool)
    return o


def forward_prefill_flashinfer(
    mixer: KimiKDALinearAttention,
    x2d: torch.Tensor,
    cu_seqlens: torch.Tensor,
    mamba_metadata,
    num_prefills: int,
    conv_pool: torch.Tensor,
    ssm_pool: torch.Tensor,
    slot_indices: torch.Tensor,
    layer_cache=None,
) -> torch.Tensor:
    """``KimiKDALinearAttention.forward_prefill`` on the FlashInfer prefill.

    Same contract as the in-tree path: packed context tokens in, the gated o_proj output
    out; the selected rows of the recurrent and convolution pools hold each request's
    state after its last token.
    """
    if x2d.shape[0] == 0:
        return x2d.new_empty((0, mixer.hidden_size))
    x = x2d.unsqueeze(0)  # [1, T, hidden]
    conv_input, onorm_g = _project_conv_input(mixer, x, x2d)
    g, beta = project_gate_beta(mixer, x)
    plan = get_prefill_plan(mamba_metadata, num_prefills) if _host_trim.KDA_VALIDATE else None
    o = run_prefill_core(
        mixer,
        conv_input,
        g,
        beta,
        cu_seqlens if plan is None else plan.cu_seqlens,
        mamba_metadata,
        num_prefills,
        conv_pool,
        ssm_pool,
        layer_cache,
        plan=plan,
    )
    return mixer._output_gate_and_proj(x, o, onorm_g)


def forward_prefill_flashinfer_breakable(
    mixer: KimiKDALinearAttention,
    x2d: torch.Tensor,
    run_core: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None],
) -> torch.Tensor:
    """``forward_prefill_flashinfer`` split for a breakable CUDA graph, before the all-reduce.

    ``x2d`` ``[T, hidden]`` holds the context tokens, possibly followed by padding rows. The
    input projections, the output gate and ``o_proj`` are row-wise and meant to be captured;
    ``run_core(conv_input, g, beta, o)`` is the eager break that fills the leading rows of the
    zero-initialized ``o`` ``[1, T, H, D]`` from the batch metadata (``run_prefill_core``).
    """
    x = x2d.unsqueeze(0)  # [1, T, hidden]
    conv_input, onorm_g = _project_conv_input(mixer, x, x2d)
    g, beta = project_gate_beta(mixer, x)
    o = x2d.new_zeros((1, x2d.shape[0], mixer.num_heads, mixer.head_dim))
    run_core(conv_input, g, beta, o)
    return mixer._output_gate_and_proj(x, o, onorm_g)
