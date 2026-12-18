# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""Grouped-query attention over a chunk-causal window: the boundary for per-SM attention kernels.

:func:`window_attention` takes ``q``, ``k``, ``v`` and the :class:`WindowLayout` of the sequence.
An implementation derives what it needs from the layout (a dense mask, a block mask, or spans of a
shared prefix plus the query's own chunk) and caches it per layout. On CUDA it runs compiled
FlexAttention with a block mask, on every architecture; elsewhere it runs the reference,
:func:`dense_window_attention`, SDPA with a dense mask (its math kernel on CPU).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from .window_layout import WindowLayout, window_block_mask, window_mask

FlexBackend = Literal["flash", "triton"]

# The CuTe flash kernel of FlexAttention runs the block mask on Hopper and datacenter Blackwell
# only: on SM120 its key tiles are 64 wide and it takes no block-sparse mask. Other architectures
# run the default Triton kernel.
_FLASH_MAJORS = (9, 10)
# Query rows per block of the block mask. The flash kernel on datacenter Blackwell computes two
# 128-row query tiles per CTA on a window, and its block-sparse mask must cover whole CTAs; the flash
# kernel on Hopper and the Triton kernel take 128-row blocks.
_Q_BLOCK_SIZE = 128
_FLASH_Q_BLOCK_SIZE = {10: 256}
# Window layouts per process are few (first or later call, per embodiment), so a small cache holds
# every mask a served model needs.
_MASK_CACHE_SIZE = 16


def window_attention(
    q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout, *, flex_backend: FlexBackend = "flash"
) -> Tensor:
    """Attend each query to the keys of ``layout`` that its token may read.

    Args:
        q: ``[B, Hq, N, D]`` queries.
        k: ``[B, Hkv, N, D]`` keys, ``Hq % Hkv == 0``.
        v: ``[B, Hkv, N, D]`` values.
        layout: Layout of the ``N`` tokens.
        flex_backend: FlexAttention kernel on CUDA: ``"flash"`` (the CuTe flash kernel where the
            architecture and ``flash_attn.cute`` allow it) or ``"triton"``.

    Returns:
        ``[B, Hq, N, D]`` in the dtype of ``q``, with the default ``1 / sqrt(D)`` scale.
    """
    if q.device.type != "cuda":
        return dense_window_attention(q, k, v, layout)
    _check_window(q, layout)
    kernel_options = _flex_kernel_options(flex_backend, q.device)
    return _compiled_flex_attention()(
        q,
        k,
        v,
        block_mask=_block_mask(layout, q.device, _q_block_size(kernel_options, q.device)),
        enable_gqa=True,
        kernel_options=kernel_options,
    )


def dense_window_attention(q: Tensor, k: Tensor, v: Tensor, layout: WindowLayout) -> Tensor:
    """The reference of :func:`window_attention` on any device: SDPA with the dense mask.

    On CPU it runs SDPA's math kernel. The CPU flash kernel that SDPA picks there by default returned
    wrong rows for a first-call window once ``torch.set_num_threads(1)`` and back had run in the process
    (torch 2.15.0a0 of the 2026-12 TensorRT-LLM nightlies); the math kernel is exact.

    Args:
        q: ``[B, Hq, N, D]`` queries.
        k: ``[B, Hkv, N, D]`` keys, ``Hq % Hkv == 0``.
        v: ``[B, Hkv, N, D]`` values.
        layout: Layout of the ``N`` tokens.

    Returns:
        ``[B, Hq, N, D]`` in the dtype of ``q``, with the default ``1 / sqrt(D)`` scale.
    """
    _check_window(q, layout)
    mask = _dense_mask(layout, q.device)[None, None]
    if q.device.type != "cpu":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


def _check_window(q: Tensor, layout: WindowLayout) -> None:
    if q.shape[2] != layout.num_tokens:
        raise ValueError(f"{q.shape[2]} queries for a window of {layout.num_tokens} tokens")


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def _dense_mask(layout: WindowLayout, device: torch.device) -> Tensor:
    kinds, chunks = layout.kinds_and_chunks(device)
    return window_mask(kinds=kinds, chunks=chunks)


@functools.lru_cache(maxsize=_MASK_CACHE_SIZE)
def _block_mask(layout: WindowLayout, device: torch.device, q_block_size: int) -> BlockMask:
    kinds, chunks = layout.kinds_and_chunks(device)
    return window_block_mask(kinds=kinds, chunks=chunks, q_block_size=q_block_size)


@functools.cache
def _compiled_flex_attention() -> Callable[..., Tensor]:
    # One compiled callable for the process; each new sequence length compiles once more.
    return torch.compile(flex_attention)


@functools.cache
def _upstream_fa4_available() -> bool:
    """Whether ``flash_attn.cute`` imports; FlexAttention's flash kernel imports it when it compiles.

    Importing it through TRT-LLM's loader first restores the CuTe DSL aliases that the pinned
    FlashAttention-4 and QuACK releases still read, so the flash kernel then compiles.
    """
    from tensorrt_llm._torch.cute_dsl_utils import load_flash_attn_cute_forward

    try:
        load_flash_attn_cute_forward()
    except (AttributeError, ImportError, OSError):
        return False
    return True


def _q_block_size(kernel_options: dict[str, str] | None, device: torch.device) -> int:
    if kernel_options is None:
        return _Q_BLOCK_SIZE
    return _FLASH_Q_BLOCK_SIZE.get(torch.cuda.get_device_capability(device)[0], _Q_BLOCK_SIZE)


def _flex_kernel_options(backend: FlexBackend, device: torch.device) -> dict[str, str] | None:
    if (
        backend == "flash"
        and torch.cuda.get_device_capability(device)[0] in _FLASH_MAJORS
        and _upstream_fa4_available()
    ):
        return {"BACKEND": "FLASH"}
    return None
