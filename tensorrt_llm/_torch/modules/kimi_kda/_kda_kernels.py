# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA FlashInfer prefill, native decode/verification and portable FLA dispatch."""

from __future__ import annotations

import importlib
import os
from types import ModuleType
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from . import _kda_decode

try:
    from tensorrt_llm._utils import get_sm_version as _tllm_get_sm_version
except ImportError:  # pragma: no cover — source-loader stub path
    _tllm_get_sm_version = None


def _default_get_sm_version() -> int:
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return -1
    prop = torch.cuda.get_device_properties(0)
    return prop.major * 10 + prop.minor


def get_kda_sm_version() -> int:
    """Return the runtime SM version used for KDA kernel selection.

    Prefers ``tensorrt_llm._utils.get_sm_version`` when the real package is
    importable so environment-side overrides propagate. Falls back to a
    plain CUDA-property probe when we are executing under the source-loader
    stub subtree.
    """
    if _tllm_get_sm_version is not None:
        try:
            return int(_tllm_get_sm_version())
        except RuntimeError:
            # torch raises RuntimeError when no CUDA device is usable;
            # the property probe below handles that case itself.
            return _default_get_sm_version()
    return _default_get_sm_version()


def is_kda_optimized_supported() -> bool:
    """The optimized prefill/decode kernels need Blackwell sm_100 or Rubin sm_107."""
    return get_kda_sm_version() in (100, 103, 107)


def fused_kda_post_conv(
    packed: torch.Tensor,
    num_heads: int,
    head_dim: int,
    l2_norm_eps: float = 1e-6,
    *,
    normalize_qk: bool = True,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Portable layout conversion for the unfused convolution fallback.

    The production FlashInfer path produces this layout directly in the
    convolution kernel and normalizes Q/K within the recurrent kernel.
    """
    if packed.ndim != 2 or packed.shape[0] != 3 * num_heads * head_dim:
        raise ValueError("Expected packed [3 * H * D, T] convolution output")
    if packed.shape[1] > 1 and 1 not in packed.stride():
        raise ValueError("Packed KDA post-conv requires a unit stride along tokens or features")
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


@triton.jit
def _copy_kda_replay_conv_window_kernel(
    conv_ptr,
    q_cache_ptr,
    k_cache_ptr,
    v_cache_ptr,
    state_indices_ptr,
    replay_indices_ptr,
    conv_stride_slot,
    conv_stride_dim,
    conv_stride_window,
    cache_stride_slot,
    cache_stride_dim,
    cache_stride_window,
    PROJECTION_SIZE: tl.constexpr,
    COMMITTED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    request = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < PROJECTION_SIZE * COMMITTED
    dim = offsets // COMMITTED
    window = offsets % COMMITTED
    slot = tl.load(state_indices_ptr + request).to(tl.int64)
    replay_slot = tl.load(replay_indices_ptr + request).to(tl.int64)

    conv_offset = slot * conv_stride_slot + dim * conv_stride_dim + window * conv_stride_window
    cache_offset = (
        replay_slot * cache_stride_slot + dim * cache_stride_dim + window * cache_stride_window
    )
    section_offset = PROJECTION_SIZE * conv_stride_dim
    tl.store(q_cache_ptr + cache_offset, tl.load(conv_ptr + conv_offset, mask=mask), mask=mask)
    tl.store(
        k_cache_ptr + cache_offset,
        tl.load(conv_ptr + conv_offset + section_offset, mask=mask),
        mask=mask,
    )
    tl.store(
        v_cache_ptr + cache_offset,
        tl.load(conv_ptr + conv_offset + 2 * section_offset, mask=mask),
        mask=mask,
    )


def copy_kda_replay_conv_window(
    conv_pool: torch.Tensor,
    q_cache: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    state_indices: torch.Tensor,
    replay_indices: Optional[torch.Tensor] = None,
) -> None:
    """Copy selected packed ``W - 1`` rows into KDA replay caches.

    The live convolution pool is ``[slots, 3D, W - 1]``. Replay caches are
    ``[replay_slots, D, W - 1 + num_spec]`` with a dim-contiguous inner layout.
    Row ``state_indices[n]`` of the pool goes to row ``replay_indices[n]`` of
    the caches; without ``replay_indices`` the caches share the pool's slots.
    """
    if conv_pool.ndim != 3 or conv_pool.shape[1] % 3:
        raise ValueError(f"Expected packed rank-3 KDA convolution pool, got {conv_pool.shape}")
    projection_size = conv_pool.shape[1] // 3
    committed = conv_pool.shape[2]
    caches = (q_cache, k_cache, v_cache)
    if any(cache.ndim != 3 or cache.shape[1] != projection_size for cache in caches):
        raise ValueError("KDA replay convolution caches do not match the live pool geometry")
    if replay_indices is None:
        if any(cache.shape[0] != conv_pool.shape[0] for cache in caches):
            raise ValueError("KDA replay convolution caches do not match the live pool slots")
        replay_indices = state_indices
    if any(cache.shape[2] < committed for cache in caches):
        raise ValueError("KDA replay convolution caches are shorter than the committed window")
    if any(cache.stride() != q_cache.stride() for cache in caches[1:]):
        raise ValueError("KDA replay convolution caches must share one layout")
    for indices in (state_indices, replay_indices):
        if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("KDA replay state indices must be a rank-1 int32 or int64 tensor")
    if replay_indices.shape != state_indices.shape:
        raise ValueError("Expected one replay index per state index")
    if any(
        tensor.device != conv_pool.device for tensor in (*caches, state_indices, replay_indices)
    ):
        raise ValueError("KDA replay convolution tensors must be on one device")
    if state_indices.numel() == 0:
        return

    block_size = 256
    grid = (
        state_indices.numel(),
        triton.cdiv(projection_size * committed, block_size),
    )
    with torch.cuda.device(conv_pool.device.index):
        _copy_kda_replay_conv_window_kernel[grid](
            conv_pool,
            q_cache,
            k_cache,
            v_cache,
            state_indices,
            replay_indices,
            conv_pool.stride(0),
            conv_pool.stride(1),
            conv_pool.stride(2),
            q_cache.stride(0),
            q_cache.stride(1),
            q_cache.stride(2),
            PROJECTION_SIZE=projection_size,
            COMMITTED=committed,
            BLOCK_SIZE=block_size,
        )


# ---------------------------------------------------------------------------
# In-tree KDA prefill op (CuTe DSL, trtllm::kda_prefill).
# ---------------------------------------------------------------------------

_PREFILL_MODULE: Optional[ModuleType] = None
_PREFILL_IMPORT_ERROR: Optional[Exception] = None


# The per-request vectors are the generation rows of whole-batch tensors, sliced
# from row ``num_contexts`` (``update_mamba_states``), so their alignment follows
# the batch, as ``num_requests`` does; neither is part of the compile key.
@triton.jit(
    do_not_specialize=["num_requests"],
    do_not_specialize_on_alignment=["state_indices_ptr", "num_accepted_ptr", "is_dummy_ptr"],
)
def _record_kda_replay_acceptance_kernel(
    prev_num_accepted_ptr,
    prev_num_accepted_stride,
    state_indices_ptr,
    num_accepted_ptr,
    is_dummy_ptr,
    num_requests,
    num_bonus_tokens,
    HAS_DUMMY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < num_requests
    if HAS_DUMMY:
        mask = mask & (tl.load(is_dummy_ptr + rows, mask=mask, other=1) == 0)
    slots = tl.load(state_indices_ptr + rows, mask=mask, other=0).to(tl.int64)
    num_accepted = tl.load(num_accepted_ptr + rows, mask=mask, other=0)
    accepted_drafts = tl.maximum((num_accepted - num_bonus_tokens).to(tl.int32), 0)
    tl.store(prev_num_accepted_ptr + slots * prev_num_accepted_stride, accepted_drafts, mask=mask)


_KDA_ACCEPTANCE_INDEX_DTYPES = (torch.int32, torch.int64)
_KDA_ACCEPTANCE_BLOCK = 256


def _is_dense_vector(tensor: torch.Tensor, device: torch.device, dtypes: tuple) -> bool:
    return (
        tensor.device == device
        and tensor.dtype in dtypes
        and tensor.dim() == 1
        and (tensor.stride(0) == 1 or tensor.numel() <= 1)
    )


def _is_supported_acceptance_layout(
    prev_num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor,
    is_dummy_request: Optional[torch.Tensor],
) -> bool:
    device = prev_num_accepted_tokens.device
    return (
        device.type == "cuda"
        and prev_num_accepted_tokens.dtype == torch.int32
        and prev_num_accepted_tokens.dim() == 1
        and _is_dense_vector(state_indices, device, _KDA_ACCEPTANCE_INDEX_DTYPES)
        and _is_dense_vector(num_accepted, device, _KDA_ACCEPTANCE_INDEX_DTYPES)
        and num_accepted.numel() == state_indices.numel()
        and (
            is_dummy_request is None
            or (
                _is_dense_vector(is_dummy_request, device, (torch.bool,))
                and is_dummy_request.numel() == state_indices.numel()
            )
        )
    )


def record_kda_replay_acceptance(
    prev_num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted: torch.Tensor,
    is_dummy_request: Optional[torch.Tensor],
    num_bonus_tokens: int,
) -> None:
    """Record each request's accepted drafts for the next KDA replay in one launch.

    For every request ``i`` that is not a dummy,
    ``prev_num_accepted_tokens[state_indices[i]] =
    max(int32(num_accepted[i] - num_bonus_tokens), 0)``; a dummy request's slot
    keeps its value. The launch shape depends only on the host-side length, so
    the call is CUDA-graph capturable.

    Dummy rows are not written at all. This relies on the V2 manager's slot
    assignment (``_setup_state_indices``): dummy and CUDA-graph padding
    requests own the reserved dummy slots (``_num_reserved_dummy_slots``),
    which several dummy rows may share but which never alias a real
    request's slot, so no real request's count is written by a dummy row.

    Args:
        prev_num_accepted_tokens: ``[num_slots]`` int32, may be strided (a
            column of a per-slot state pool).
        state_indices: ``[batch]`` int32/int64 destination slots, contiguous.
        num_accepted: ``[batch]`` int32/int64 accepted counts, contiguous.
        is_dummy_request: ``[batch]`` bool, contiguous, or None (no dummies).
        num_bonus_tokens: subtracted from ``num_accepted`` to get the
            accepted drafts (1 for accepted-token counts that include the
            target's own token, 0 for draft counts).

    Raises:
        ValueError: if a tensor is not on ``prev_num_accepted_tokens``'s CUDA
            device or does not have the dtype, rank, contiguity or length
            listed above.
    """
    if not _is_supported_acceptance_layout(
        prev_num_accepted_tokens, state_indices, num_accepted, is_dummy_request
    ):
        described = ", ".join(
            f"{name}={tuple(t.shape)}:{t.dtype}:stride{tuple(t.stride())}@{t.device}"
            for name, t in (
                ("prev_num_accepted_tokens", prev_num_accepted_tokens),
                ("state_indices", state_indices),
                ("num_accepted", num_accepted),
                ("is_dummy_request", is_dummy_request),
            )
            if t is not None
        )
        raise ValueError(f"record_kda_replay_acceptance: unsupported tensor layout ({described})")
    num_requests = state_indices.numel()
    if num_requests == 0:
        return
    has_dummy = is_dummy_request is not None
    with torch.cuda.device(prev_num_accepted_tokens.device.index):
        _record_kda_replay_acceptance_kernel[(triton.cdiv(num_requests, _KDA_ACCEPTANCE_BLOCK),)](
            prev_num_accepted_tokens,
            prev_num_accepted_tokens.stride(0),
            state_indices,
            num_accepted,
            is_dummy_request if has_dummy else state_indices,
            num_requests,
            num_bonus_tokens,
            HAS_DUMMY=has_dummy,
            BLOCK=_KDA_ACCEPTANCE_BLOCK,
        )


# The slot vectors are the generation rows of whole-batch tensors, sliced from
# row ``num_contexts``, so their alignment follows the batch, as
# ``num_requests`` does; neither is part of the compile key.
@triton.jit(
    do_not_specialize=["num_requests"],
    do_not_specialize_on_alignment=["state_indices_ptr", "replay_indices_ptr"],
)
def _build_kda_mtp_replay_work_items_kernel(
    work_items_ptr,
    state_indices_ptr,
    replay_indices_ptr,
    history_len_ptr,
    history_len_stride,
    num_requests,
    POSITION: tl.constexpr,
    CACHE_SLOT: tl.constexpr,
    HISTORY_LEN: tl.constexpr,
    UNUSED: tl.constexpr,
    REPLAY_SLOT: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < num_requests
    slots = tl.load(state_indices_ptr + rows, mask=mask, other=0).to(tl.int32)
    replay_slots = tl.load(replay_indices_ptr + rows, mask=mask, other=0).to(tl.int32)
    lengths = tl.load(
        history_len_ptr + replay_slots.to(tl.int64) * history_len_stride, mask=mask, other=0
    )
    row = work_items_ptr + rows * WIDTH
    tl.store(row + POSITION, rows, mask=mask)
    tl.store(row + CACHE_SLOT, slots, mask=mask)
    tl.store(row + HISTORY_LEN, lengths, mask=mask)
    tl.store(row + UNUSED, tl.zeros_like(rows), mask=mask)
    tl.store(row + REPLAY_SLOT, replay_slots, mask=mask)


def build_kda_mtp_replay_work_items(
    state_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    history_len: torch.Tensor,
    work_items: torch.Tensor,
) -> None:
    """Snapshot the rows the KDA MTP commit processes, in one launch.

    Row ``i`` of ``work_items`` becomes (decode position ``i``, recurrent-state
    slot, accepted history length at replay, 0, replay slot), the ``WI_*``
    columns of the KDA MTP commit. The launch shape depends only on the
    host-side length, so the call is CUDA-graph capturable.

    Args:
        state_indices: ``[batch]`` int32/int64 recurrent-state slots, contiguous.
        replay_indices: ``[batch]`` int32/int64 replay slots, contiguous.
        history_len: ``[replay_slots]`` int32, may be strided (a column of the
            per-slot replay count rows).
        work_items: ``[>= batch, WI_MIN_WIDTH]`` contiguous int32.
    """
    from tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_commit import (
        WI_HISTORY_LEN,
        WI_MIN_WIDTH,
        WI_POSITION,
        WI_REPLAY_SLOT,
        WI_STATE_SLOT,
        WI_UNUSED,
    )

    device = history_len.device
    num_requests = state_indices.numel()
    if not (
        _is_dense_vector(state_indices, device, _KDA_ACCEPTANCE_INDEX_DTYPES)
        and _is_dense_vector(replay_indices, device, _KDA_ACCEPTANCE_INDEX_DTYPES)
        and replay_indices.numel() == num_requests
        and history_len.dtype == torch.int32
        and history_len.dim() == 1
        and work_items.device == device
        and work_items.dtype == torch.int32
        and work_items.dim() == 2
        and work_items.shape[0] >= num_requests
        and work_items.shape[1] == WI_MIN_WIDTH
        and work_items.is_contiguous()
    ):
        raise ValueError("build_kda_mtp_replay_work_items: unsupported tensor layout")
    if num_requests == 0:
        return
    with torch.cuda.device(device.index):
        _build_kda_mtp_replay_work_items_kernel[
            (triton.cdiv(num_requests, _KDA_ACCEPTANCE_BLOCK),)
        ](
            work_items,
            state_indices,
            replay_indices,
            history_len,
            history_len.stride(0),
            num_requests,
            POSITION=WI_POSITION,
            CACHE_SLOT=WI_STATE_SLOT,
            HISTORY_LEN=WI_HISTORY_LEN,
            UNUSED=WI_UNUSED,
            REPLAY_SLOT=WI_REPLAY_SLOT,
            WIDTH=WI_MIN_WIDTH,
            BLOCK=_KDA_ACCEPTANCE_BLOCK,
        )


def _load_prefill_module() -> ModuleType:
    """Import the in-tree prefill custom-op module (registers the op)."""
    global _PREFILL_MODULE, _PREFILL_IMPORT_ERROR
    if _PREFILL_MODULE is not None:
        return _PREFILL_MODULE
    if _PREFILL_IMPORT_ERROR is not None:
        raise _PREFILL_IMPORT_ERROR
    try:
        module = importlib.import_module(
            "tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops"
        )
    except ImportError as exc:
        _PREFILL_IMPORT_ERROR = exc
        raise
    _PREFILL_MODULE = module
    return module


def is_intree_prefill_available() -> bool:
    """True when the vendored prefill toolchain and operator are available."""
    from ...cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

    if not IS_CUTLASS_DSL_AVAILABLE:
        return False
    try:
        _load_prefill_module()
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# In-tree KDA multi-token verify op (CuTe DSL, trtllm::kda_mtp_decode).
# ---------------------------------------------------------------------------

_MTP_MODULE: Optional[ModuleType] = None
_MTP_IMPORT_ERROR: Optional[Exception] = None


def _load_mtp_module() -> ModuleType:
    """Import the in-tree MTP verify custom-op module (registers the op)."""
    global _MTP_MODULE, _MTP_IMPORT_ERROR
    if _MTP_MODULE is not None:
        return _MTP_MODULE
    if _MTP_IMPORT_ERROR is not None:
        raise _MTP_IMPORT_ERROR
    try:
        module = importlib.import_module(
            "tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_ops"
        )
    except Exception as exc:  # typically ImportError when CuTe DSL is unavailable
        _MTP_IMPORT_ERROR = exc
        raise
    _MTP_MODULE = module
    return module


def is_intree_mtp_available() -> bool:
    """True when the in-tree CuTe DSL MTP verify op can be imported."""
    try:
        _load_mtp_module()
        return True
    except Exception:
        return False


def is_kda_mtp_verify_available() -> bool:
    """True when the fused multi-token verify kernel can run here.

    Used by the executor (cache-manager sizing) to decide whether to
    allocate the KDA replay caches instead of the legacy intermediate
    verification buffers.
    """
    return is_kda_optimized_supported() and is_intree_mtp_available()


def kda_mtp_max_num_spec() -> int:
    """Largest draft count the fused multi-token verify kernel supports."""
    from tensorrt_llm._torch.attention.kernels.blackwell.kimi_k3_kda.kda_mtp_decode import (
        MAX_NUM_SPEC,
    )

    return MAX_NUM_SPEC


def is_kda_verify_shape_supported(
    head_k_dim: int, head_dim: int, conv_kernel: Optional[int] = None
) -> bool:
    """Whether the optimized KDA verify kernels support this shape."""
    return head_k_dim == 128 and head_dim == 128 and (conv_kernel is None or conv_kernel == 4)


def kda_mtp_replay_num_spec(
    num_spec: int,
    *,
    head_k_dim: Optional[int] = None,
    head_dim: Optional[int] = None,
    conv_kernel: Optional[int] = None,
) -> Optional[int]:
    """Draft count to size the KDA replay caches for, or ``None``.

    ``None`` keeps the legacy intermediate verification buffers, so the
    module runs the sequential FLA verify: either the fused kernel cannot
    run here, the head or convolution geometry is unsupported, or ``num_spec``
    exceeds what it supports.
    """
    if conv_kernel is not None and conv_kernel != 4:
        return None
    if (
        head_k_dim is not None
        and head_dim is not None
        and not is_kda_verify_shape_supported(head_k_dim, head_dim, conv_kernel=conv_kernel)
    ):
        return None
    if not is_kda_mtp_verify_available():
        return None
    max_num_spec = kda_mtp_max_num_spec()
    if num_spec > max_num_spec:
        from tensorrt_llm.logger import logger

        logger.warning_once(
            f"KDA fused multi-token verify supports at most {max_num_spec} draft "
            f"tokens, got {num_spec}; using the sequential FLA verify.",
            key="kda_mtp_num_spec_fallback",
        )
        return None
    return num_spec


# ---------------------------------------------------------------------------
# Fused CUDA MTP verify kernel (trtllm::kimi_k3_kda_mtp_verify).
# ---------------------------------------------------------------------------

# (heads per rank, num_spec) the kernel takes: attention-DP ranks (96 heads) with 3 or 5 drafts. TP8 ranks (12 heads)
# stay on the CuTe DSL kernels, which are as fast there when launched with PDL.
_CUDA_VERIFY_ROUTES = frozenset({(96, 3), (96, 5)})
# The Kimi K3 constants the kernel bakes in.
_CUDA_LOWER_BOUND = -5.0
_CUDA_SCALE = 128**-0.5
_CUDA_ONORM_EPS = 1e-5
_CUDA_BF16_INPUTS = (
    "x_q",
    "x_k",
    "x_v",
    "g",
    "beta",
    "onorm_g",
    "cs_q",
    "cs_k",
    "cs_v",
    "recurrent_state",
    "k_cache",
    "v_cache",
    "beta_cache",
)
# The constants the kernel reads as float32. The mixer casts its parameters to BF16 (A_log and dt_bias among them), so
# it passes FP32 copies of those two (see mtp_verify).
_CUDA_FP32_INPUTS = ("w_q", "w_k", "w_v", "A_log", "dt_bias", "onorm_weight")
# Tensors read through tensor maps or bulk copies: (name, stride dims that must be whole 16-byte units). beta and the
# beta cache are read through tensor maps with boxes of 8 heads, so their rows must be padded to a multiple of 8 heads
# (the [f_a | b] projection and the cache manager do; a separate [T, 12] beta output at TP8 is not eligible).
_CUDA_ROW_ALIGNED = (
    ("x_q", (1,)),
    ("x_k", (1,)),
    ("x_v", (1,)),
    ("g", (1,)),
    ("beta", (1,)),
    ("onorm_g", (1,)),
    ("cs_q", (0, 2)),
    ("cs_k", (0, 2)),
    ("cs_v", (0, 2)),
    ("k_cache", (0, 1)),
    ("g_cache", (0, 1)),
    ("v_cache", (0, 1)),
    ("beta_cache", (0, 1)),
    ("recurrent_state", (0,)),
    ("w_q", ()),
    ("w_k", ()),
    ("w_v", ()),
)
# The replay pool's tensors, indexed by replay slot (the accepted counts too).
_CUDA_REPLAY_POOL_INPUTS = ("cs_q", "cs_k", "cs_v", "k_cache", "g_cache", "v_cache", "beta_cache")
_cuda_logged: set = set()


def _log_cuda_once(key: str, message: str) -> None:
    """Log once per process and key: which routes ran and why other calls stayed on the CuTe DSL kernels."""
    if key in _cuda_logged:
        return
    _cuda_logged.add(key)
    try:
        from tensorrt_llm.logger import logger
    except ImportError:  # pragma: no cover - source-loader stub path
        return
    logger.info(message)


def _cuda_layout_ok(kwargs: dict, num_heads: int, num_spec: int) -> bool:
    """Return whether the tensors have the layouts that ``kimi_k3_kda_mtp_verify`` checks.

    The CuTe DSL op ``kda_mtp_decode_fp8`` accepts more layouts.
    """
    dim = num_heads * 128
    x_q, indices = kwargs["x_q"], kwargs["ssm_state_indices"]
    if x_q.dim() != 4 or indices.dim() != 1 or kwargs["A_log"].dim() != 1:
        return False
    rows = x_q.shape[1]
    if rows != indices.shape[0] * (num_spec + 1):
        return False
    if indices.dtype == torch.int32 and not indices.is_contiguous():
        return False
    for name in ("x_q", "x_k", "x_v", "g", "onorm_g"):  # [1, T, H, 128], contiguous head blocks
        t = kwargs[name]
        if t.shape != (1, rows, num_heads, 128) or t.stride(3) != 1 or t.stride(2) != 128:
            return False
    beta = kwargs["beta"]
    if beta.shape != (1, rows, num_heads) or beta.stride(2) != 1:
        return False
    for name, shape in (
        ("w_q", (dim, 4)),
        ("w_k", (dim, 4)),
        ("w_v", (dim, 4)),
        ("A_log", (num_heads,)),
        ("dt_bias", (dim,)),
        ("onorm_weight", (128,)),
    ):
        t = kwargs[name]
        if t.dtype != torch.float32 or t.shape != shape or not t.is_contiguous():
            return False
    state = kwargs["recurrent_state"]
    if state.dim() != 4 or state.shape[1:] != (num_heads, 128, 128):
        return False
    if state.stride()[1:] != (128 * 128, 128, 1):
        return False
    # The conv windows, replay caches and accepted counts sit at the requests' replay slots. With
    # replay_state_indices they form a pool of their own (the KV cache manager's replay region); without, they share
    # the state slots and must cover the state pool.
    replay_pool = state.shape[0]
    replay = kwargs.get("replay_state_indices")
    if replay is not None:
        if replay.dim() != 1 or replay.shape != indices.shape:
            return False
        if replay.dtype == torch.int32 and not replay.is_contiguous():
            return False
        replay_pool = min(kwargs[name].shape[0] for name in _CUDA_REPLAY_POOL_INPUTS)
    # Accepted counts may have any slot stride (KV cache manager v2 keeps a count block per slot).
    accepted = kwargs["num_accepted_tokens"]
    if accepted.dim() != 1 or accepted.shape[0] < replay_pool:
        return False
    for name in (
        "cs_q",
        "cs_k",
        "cs_v",
    ):  # [>= replay pool, H * 128, >= 3 + num_spec], dim-contiguous
        t = kwargs[name]
        if (
            t.dim() != 3
            or t.shape[0] < replay_pool
            or t.shape[1] != dim
            or t.shape[2] < 3 + num_spec
        ):
            return False
        if t.stride(1) != 1:
            return False
    for name, width in (
        ("k_cache", dim),
        ("g_cache", dim),
        ("v_cache", dim),
        ("beta_cache", num_heads),
    ):
        t = kwargs[name]
        if (
            t.dim() != 3
            or t.shape[0] < replay_pool
            or t.shape[1:] != (num_spec, width)
            or t.stride(2) != 1
        ):
            return False
    return True


def _cuda_verify_ineligibility(kwargs: dict, mxfp8_output: bool) -> Optional[str]:
    """Return why the CUDA verify kernel cannot take an `mtp_verify` call, or None if it can.

    Mirrors the checks of ``kimi_k3_kda_mtp_verify`` (which raises on a violation), so
    the routing never turns a call that the CuTe DSL kernels take into an error:
    such a call stays on the CuTe DSL kernels, and `KDAKernelDispatch.mtp_verify` logs each
    distinct reason once.
    """
    if not mxfp8_output:
        return "BF16 output"
    if not kwargs.get("packed_token_layout", False) or not kwargs.get("fuse_output_norm", False):
        return "not the packed fused-norm layout"
    if kwargs.get("cu_seqlens") is not None:
        return "cu_seqlens"
    if kwargs.get("onorm_g") is None or kwargs.get("onorm_weight") is None:
        return "no output-norm inputs"
    num_heads = kwargs["A_log"].shape[0]
    if (num_heads, kwargs["num_spec"]) not in _CUDA_VERIFY_ROUTES:
        return f"{num_heads} heads with num_spec {kwargs['num_spec']}"
    scale = kwargs.get("scale")
    if (
        kwargs.get("lower_bound") != _CUDA_LOWER_BOUND
        or (scale is not None and scale != _CUDA_SCALE)
        or kwargs.get("onorm_eps", 1e-5) != _CUDA_ONORM_EPS
    ):
        return "constants"
    if any(kwargs[name].dtype != torch.bfloat16 for name in _CUDA_BF16_INPUTS):
        return "dtype"
    if kwargs["g_cache"].dtype != torch.float32:
        return "dtype"
    for name in _CUDA_FP32_INPUTS:
        if kwargs[name].dtype != torch.float32:
            return f"{name} is {kwargs[name].dtype}, not torch.float32"
    if not _cuda_layout_ok(kwargs, num_heads, kwargs["num_spec"]):
        return "layout"
    for name, dims in _CUDA_ROW_ALIGNED:
        tensor = kwargs[name]
        units = 16 // tensor.element_size()
        if tensor.data_ptr() % 16 != 0 or any(
            tensor.stride(d) <= 0 or tensor.stride(d) % units != 0 for d in dims
        ):
            return f"{name} alignment"
    return None


def _with_fp32_gate_constants(
    kwargs: dict, A_log_f32: Optional[torch.Tensor], dt_bias_f32: Optional[torch.Tensor]
) -> dict:
    """The verify arguments with FP32 copies of ``A_log`` / ``dt_bias``, which the CUDA kernel reads as float32.

    The copies hold the same values as the parameters (BF16 -> FP32 is exact). Without them, or with other shapes,
    the arguments stay as they are and the eligibility check names a parameter that is not float32.
    """
    if A_log_f32 is None or dt_bias_f32 is None:
        return kwargs
    if A_log_f32.shape != kwargs["A_log"].shape or dt_bias_f32.shape != kwargs["dt_bias"].shape:
        return kwargs
    return {**kwargs, "A_log": A_log_f32, "dt_bias": dt_bias_f32}


def _cuda_mtp_verify(
    *,
    enable_pdl: bool,
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    cs_q: torch.Tensor,
    cs_k: torch.Tensor,
    cs_v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    k_cache: torch.Tensor,
    g_cache: torch.Tensor,
    v_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_spec: int,
    num_accepted_tokens: torch.Tensor,
    onorm_g: torch.Tensor,
    onorm_weight: torch.Tensor,
    lower_bound: float = _CUDA_LOWER_BOUND,
    scale: Optional[float] = None,
    onorm_eps: float = _CUDA_ONORM_EPS,
    replay_state_indices: Optional[torch.Tensor] = None,
    **unused,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``trtllm::kda_mtp_decode_fp8`` (packed layout, fused output norm) on the CUDA verify kernel.

    The slots follow that op: ``ssm_state_indices`` address the recurrent state, and ``replay_state_indices`` (the
    state slots when None) the conv windows, the replay caches and the accepted counts.

    Returns the E4M3 output [T, H * 128] and its UE8M0 scale bytes in the R128c4 layout.
    """
    num_tokens = x_q.shape[1]
    num_heads = A_log.shape[0]
    head_dim = x_v.shape[-1]
    if scale is None:
        scale = x_q.shape[-1] ** -0.5
    out = torch.empty(
        (num_tokens, num_heads * head_dim), dtype=torch.float8_e4m3fn, device=x_q.device
    )
    out_scale = torch.empty(
        ((num_tokens + 127) // 128 * 128 * num_heads * 4,), dtype=torch.uint8, device=x_q.device
    )
    # The kernel waits for its programmatic-launch predecessor before reading anything, so the int32
    # conversions (a kernel each, when needed) do not restrict PDL.
    torch.ops.trtllm.kimi_k3_kda_mtp_verify(
        x_q,
        x_k,
        x_v,
        g,
        beta,
        onorm_g,
        w_q,
        w_k,
        w_v,
        A_log,
        dt_bias,
        onorm_weight,
        ssm_state_indices.to(torch.int32),
        None if replay_state_indices is None else replay_state_indices.to(torch.int32),
        num_accepted_tokens.to(torch.int32),
        cs_q,
        cs_k,
        cs_v,
        recurrent_state,
        k_cache,
        g_cache,
        v_cache,
        beta_cache,
        out,
        out_scale,
        num_spec,
        lower_bound,
        scale,
        onorm_eps,
        enable_pdl,
    )
    return out, out_scale


# ---------------------------------------------------------------------------
# Dispatch API used by the KimiKDALinearAttention module.
# ---------------------------------------------------------------------------


class KDAKernelDispatch:
    """Kernel dispatch state for one ``KimiKDALinearAttention`` instance.

    Attributes
    ----------
    prefill_kernel_path : str
        Selected prefill path: ``"optimized"`` or ``"fla"``.
    decode_kernel_path : str
        Selected decode path: ``"optimized"`` or ``"fla"``.
    verify_kernel_path : str
        Selected multi-token verify path: ``"optimized"`` (fused
        ``trtllm::kda_mtp_decode`` replay kernel) or ``"fla"`` (sequential
        per-step ``fused_recurrent_kda`` with intermediate-buffer state
        promotion).
    Notes
    -----
    Prefill, decode, and verify dispatch are decided independently. All
    require a supported GPU; the in-tree CuTe DSL ops additionally require
    their modules to be importable.
    """

    _selection_logged = False

    def __init__(
        self,
        use_optimized_prefill: bool = True,
        use_optimized_decode: bool = True,
        use_optimized_verify: bool = True,
    ) -> None:
        optimized_supported = is_kda_optimized_supported()
        self.prefill_kernel_path = "fla"
        if use_optimized_prefill and optimized_supported and is_intree_prefill_available():
            self.prefill_kernel_path = "optimized"
        self.decode_kernel_path = (
            "optimized" if use_optimized_decode and optimized_supported else "fla"
        )
        self.verify_kernel_path = "fla"
        if use_optimized_verify and optimized_supported and is_intree_mtp_available():
            self.verify_kernel_path = "optimized"
        # The optimized verify path sends every eligible call to the CUDA verify kernel
        # (see _cuda_verify_ineligibility).
        self._cuda_verify = self.verify_kernel_path == "optimized"
        if self._cuda_verify and not hasattr(torch.ops.trtllm, "kimi_k3_kda_mtp_verify"):
            raise RuntimeError(
                "the KDA verify dispatch needs trtllm::kimi_k3_kda_mtp_verify; "
                "rebuild the TensorRT-LLM C++ extension"
            )
        # One line per process so runs record which paths actually executed
        # (the fallback is otherwise silent).
        if not KDAKernelDispatch._selection_logged:
            KDAKernelDispatch._selection_logged = True
            try:
                from tensorrt_llm.logger import logger
            except ImportError:  # pragma: no cover — source-loader stub path
                pass
            else:
                logger.info(
                    f"KDA kernel dispatch: prefill={self.prefill_kernel_path} "
                    f"decode={self.decode_kernel_path} "
                    f"verify={self.verify_kernel_path} "
                    f"verify_cuda={self._cuda_verify}"
                )

    def mtp_verify(
        self,
        *,
        mxfp8_output: bool = False,
        A_log_f32: Optional[torch.Tensor] = None,
        dt_bias_f32: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the fused KDA multi-token verify kernel.

        Thin passthrough to ``trtllm::kda_mtp_decode``, or with
        ``mxfp8_output`` to ``trtllm::kda_mtp_decode_fp8``, which always
        fuses the output norm and returns the E4M3 core and its R128c4
        scales (see
        ``custom_ops/cute_dsl_kimi_k3_kda_mtp_ops.py`` for the full
        argument and state-management contract). Only defined on the
        optimized path; the FLA fallback is the module's sequential
        per-step loop with intermediate-buffer promotion.

        ``A_log_f32`` / ``dt_bias_f32``: FP32 copies of ``A_log`` / ``dt_bias``
        (the mixer casts those parameters to BF16), read only by the CUDA
        verify kernel; the CuTe DSL kernels read ``A_log`` / ``dt_bias``.
        """
        if self.verify_kernel_path != "optimized":
            raise RuntimeError(
                "mtp_verify called on non-optimized path; use the module's "
                "sequential FLA verify fallback instead."
            )
        if self._cuda_verify:
            cuda_kwargs = _with_fp32_gate_constants(kwargs, A_log_f32, dt_bias_f32)
            reason = _cuda_verify_ineligibility(cuda_kwargs, mxfp8_output)
            if reason is None:
                route = (cuda_kwargs["A_log"].shape[0], cuda_kwargs["num_spec"])
                _log_cuda_once(
                    f"route {route}",
                    f"KDA MTP verify: CUDA verify kernel for {route[0]} heads, num_spec {route[1]}",
                )
                # PDL follows the stack-wide TRTLLM_ENABLE_PDL switch. The kernel waits for its
                # producer before its first global access and never triggers early.
                enable_pdl = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
                return _cuda_mtp_verify(enable_pdl=enable_pdl, **cuda_kwargs)
            _log_cuda_once(
                reason,
                f"KDA MTP verify: CuTe DSL verify kernels for an ineligible call ({reason})",
            )
        _load_mtp_module()  # registers both the BF16 and the MXFP8-output ops
        if mxfp8_output:
            if not kwargs.pop("fuse_output_norm", True):
                raise ValueError("the MXFP8-output KDA MTP op always fuses the output norm")
            return torch.ops.trtllm.kda_mtp_decode_fp8(**kwargs)
        return torch.ops.trtllm.kda_mtp_decode(**kwargs)

    def can_use_indexed_prefill(
        self,
        *,
        state_pool: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor],
        num_sequences: int,
        num_tokens: int,
    ) -> bool:
        """Return whether prefill can update this V-first or packed 2FP4 pool directly."""
        if self.prefill_kernel_path != "optimized" or num_tokens == 0:
            return False
        if (
            cu_seqlens is None
            or cu_seqlens.dtype != torch.int64
            or cu_seqlens.shape != (num_sequences + 1,)
            or not cu_seqlens.is_contiguous()
        ):
            return False
        if state_pool.dtype == torch.uint8:
            from .kda_2fp4 import STATE_BYTES_PER_HEAD

            if (
                state_pool.ndim not in (3, 4)
                or (state_pool.ndim == 4 and state_pool.shape[2] != 1)
                or state_pool.shape[-1] != STATE_BYTES_PER_HEAD
                or state_pool.stride(1) != STATE_BYTES_PER_HEAD
                or state_pool.stride(-1) != 1
                or state_pool.stride(0) < state_pool.shape[1] * STATE_BYTES_PER_HEAD
                or state_pool.stride(0) % 16
            ):
                return False
        elif state_pool.dtype not in (torch.bfloat16, torch.float32) or state_pool.ndim != 4:
            return False
        else:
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
        if (
            state_pool.device != state_indices.device
            or state_pool.device != has_initial_states.device
        ):
            return False
        return True

    def prefill_chunk_kda(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: Optional[torch.Tensor],
        safe_gate: bool,
        lower_bound: Optional[float],
        cu_seqlens: Optional[torch.Tensor],
        chunk_indices: Optional[torch.Tensor] = None,
        chunk_size: int = 64,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
        state_pool: Optional[torch.Tensor] = None,
        state_indices: Optional[torch.Tensor] = None,
        varlen_is_aligned: Optional[bool] = None,
        single_sequence_length: Optional[int] = None,
        max_seqlen: int = 0,
        seq_order: Optional[torch.Tensor] = None,
        cu_chunks: Optional[torch.Tensor] = None,
        sm_reserve: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run prefill on raw Q/K/V and gate/beta logits.

        FlashInfer updates indexed BF16/FP32 V-first state or packed 2FP4
        checkpoints directly; FLA uses dense FP32 initial/final states. Both
        normalize Q/K internally. ``cu_seqlens_cpu``, the host copy of
        ``cu_seqlens``, keeps FLA from reading the sequence lengths back from
        the GPU in every KDA layer.

        ``sm_reserve`` SMs are left out of the optimized kernels' persistent
        grids for a kernel that runs concurrently with prefill.
        """
        if state_pool is not None:
            if self.prefill_kernel_path != "optimized" or initial_state is not None:
                raise ValueError("Indexed prefill requires FlashInfer and no dense initial state")
            if not safe_gate or lower_bound is None:
                raise ValueError("FlashInfer requires a finite negative gate bound")
            _load_prefill_module()
            out = torch.ops.trtllm.kda_prefill(
                q,
                k,
                v,
                g,
                beta.to(torch.bfloat16),
                state_pool,
                state_indices,
                cu_seqlens,
                A_log.float().contiguous(),
                dt_bias.float().contiguous(),
                scale,
                lower_bound,
                getattr(self, "prefill_mode", "auto"),
                max_seqlen,
                seq_order,
                cu_chunks,
                sm_reserve,
            )
            return out, None

        from fla.ops.kda import chunk_kda

        return chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )

    def decode_kda(self, **kwargs) -> torch.Tensor:
        """Run the fused KDA single-token decode kernel.

        This is only defined on the optimized path; the FLA fallback runs
        ``fla.ops.kda.fused_recurrent_kda`` directly and does not use this
        wrapper (see ``_decode_via_fla`` on the module).
        """
        if self.decode_kernel_path != "optimized":
            raise RuntimeError(
                "decode_kda called on non-optimized path; use FLA path via "
                "the module's fallback handling instead."
            )
        return _kda_decode.run_kda_decode_fusion_cuda(**kwargs)
