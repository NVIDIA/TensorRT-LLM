# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100/SM103 2-CTA CuTe-DSL dense BF16 attention op wrapper."""

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.flash_attention_4 import (
    flash_attention_4,
)

from ..kernels.dit_attn_cute import (
    DEFAULT_ONLINE_RESCALE_THRESHOLD,
    SCALE,
    D,
    H3DitAttnCuteCache,
    dit_attn_cute_available,
)
from ..kernels.dit_attn_cute import h3_dit_attn_cute_cleanup as _kernel_dit_attn_cute_cleanup
from ..kernels.dit_attn_cute import run as run_dit_attn_cute

_MASK64 = (1 << 64) - 1
_SIGN64 = 1 << 63
_DIT_ATTN_CACHES: dict[tuple[int, int], H3DitAttnCuteCache] = {}


def _pack_mask_i64(mask: int) -> int:
    val = int(mask) & _MASK64
    return val - (1 << 64) if val >= _SIGN64 else val


def _unpack_mask_u64(mask: int) -> int:
    return int(mask) & _MASK64


def _get_cache(device: torch.device) -> H3DitAttnCuteCache:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_ptr)
    cache = _DIT_ATTN_CACHES.get(key)
    if cache is None:
        cache = H3DitAttnCuteCache()
        _DIT_ATTN_CACHES[key] = cache
    return cache


def _is_valid_precomputed_head_norm_max(
    tensor: Optional[torch.Tensor],
    heads: int,
    device: torch.device,
) -> bool:
    if tensor is None:
        return True
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.ndim == 2
        and tuple(tensor.shape) == (2, heads)
        and tensor.dtype == torch.float32
        and tensor.device == device
    )


def _can_use_cute_kernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    sm_scale: float = SCALE,
    precomputed_head_norm_max: Optional[torch.Tensor] = None,
) -> bool:
    if (
        not q.is_cuda
        or not k.is_cuda
        or not v.is_cuda
        or k.device != q.device
        or v.device != q.device
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[0] != 1
        or k.shape[0] != 1
        or v.shape[0] != 1
        or q.shape[3] != D
        or k.shape[3] != D
        or v.shape[3] != D
        or q.shape[2] < 1
        or q.shape[2] != k.shape[2]
        or q.shape[2] != v.shape[2]
        or k.shape[1] != v.shape[1]
        or q.shape[1] < 1
        or k.shape[1] < 1
        or abs(float(sm_scale) - SCALE) > 1e-6
        or not _is_valid_precomputed_head_norm_max(precomputed_head_norm_max, q.shape[2], q.device)
    ):
        return False
    if torch.is_grad_enabled() and any(
        tensor.requires_grad
        for tensor in (q, k, v, precomputed_head_norm_max)
        if tensor is not None
    ):
        return False
    return True


def _fallback_dit_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    scale = float(sm_scale)
    if (
        q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and k.device == q.device
        and v.device == q.device
        and q.ndim == 4
        and k.ndim == 4
        and v.ndim == 4
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.shape[0] == k.shape[0] == v.shape[0]
        and q.shape[2] == k.shape[2] == v.shape[2]
        and q.shape[3] == k.shape[3] == v.shape[3]
        and k.shape[1] == v.shape[1]
    ):
        try:
            out, _ = flash_attention_4(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                softmax_scale=scale,
            )
            return out.contiguous()
        except Exception:
            pass
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        is_causal=False,
        scale=scale,
    )
    return out.transpose(1, 2).contiguous()


def h3_dit_attn_cute_cleanup() -> None:
    """Release all cached CuTe-DSL DiT attention workspaces across devices."""
    for cache in list(_DIT_ATTN_CACHES.values()):
        cache.cleanup()
    _DIT_ATTN_CACHES.clear()
    _kernel_dit_attn_cute_cleanup()


@torch.library.custom_op("trtllm::minimax_h3_v2_dit_attn_cute_u1", mutates_args=())
def _minimax_h3_v2_dit_attn_cute_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    is_token_refiner: bool = False,
    online_head_mask: int = 0,
    poly_chunks: int = 2,
    precomputed_head_norm_max: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (
        q.is_cuda
        and dit_attn_cute_available(q.device)
        and _can_use_cute_kernel(
            q,
            k,
            v,
            sm_scale=sm_scale,
            precomputed_head_norm_max=precomputed_head_norm_max,
        )
    ):
        out = torch.empty_like(q)
        cache = _get_cache(q.device)
        eff_poly = (
            int(poly_chunks)
            if (
                not is_token_refiner
                and precomputed_head_norm_max is not None
                and int(poly_chunks) > 0
            )
            else 0
        )
        eff_precomp = precomputed_head_norm_max if eff_poly > 0 else None
        eff_head_mask = 0 if is_token_refiner else _unpack_mask_u64(online_head_mask)
        run_dit_attn_cute(
            q,
            k,
            v,
            out,
            workspace_provider=cache,
            return_flags=False,
            use_polynomial=(eff_poly > 0),
            poly_chunks=eff_poly,
            runtime_weight_shift=True,
            tail_last_sched=False,
            skip_norm_when_no_poly=True,
            skip_norm_with_poly=False,
            packed_f32x2="chunk16",
            l2_hints=False,
            kv_stages=4,
            self_reset_pass2=True,
            single_pass_online=False,
            online_rescale_threshold=DEFAULT_ONLINE_RESCALE_THRESHOLD,
            wide_safe_bounds=1,
            weight_shift_bias=0.0,
            cta1_oob_skip=False,
            online_head_mask=eff_head_mask,
            precomputed_head_norm_max=eff_precomp,
        )
        return out
    return _fallback_dit_attn(q, k, v, sm_scale)


@_minimax_h3_v2_dit_attn_cute_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    is_token_refiner: bool = False,
    online_head_mask: int = 0,
    poly_chunks: int = 2,
    precomputed_head_norm_max: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    del k, v, sm_scale, is_token_refiner, online_head_mask, poly_chunks, precomputed_head_norm_max
    return torch.empty_like(q)


class H3DitAttnCute(OpWrapper):
    """Blackwell SM100/SM103 2-CTA CuTe-DSL BF16 non-causal self-attention for MiniMax-H3."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "Square self-attention with non-tile-aligned sequence and 56 heads",
            dict(q_len=257, kv_len=257, heads=56),
        ),
        Cell(
            "Rectangular self-attention with prefix-trimmed key/value sequence",
            dict(q_len=513, kv_len=500, heads=56),
        ),
        Cell(
            "Pass-2 persistent multi-wave fallback with odd Q tile and 1-key tail",
            dict(q_len=2816, kv_len=129, heads=32),
        ),
    )

    def available(self, device: torch.device | None = None) -> bool:
        return dit_attn_cute_available(device)

    def supports_attention(
        self,
        *,
        backend: str,
        num_heads: int,
        head_dim: int,
        device: torch.device | None = None,
    ) -> bool:
        return (
            backend in ("VANILLA", "CUTEDSL")
            and head_dim == D
            and num_heads >= 1
            and self.available(device)
        )

    def can_use(
        self,
        *,
        enabled: bool,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        sm_scale: float = SCALE,
        precomputed_head_norm_max: Optional[torch.Tensor] = None,
    ) -> bool:
        if not enabled or key_padding_mask is not None:
            return False
        return _can_use_cute_kernel(
            q,
            k,
            v,
            sm_scale=sm_scale,
            precomputed_head_norm_max=precomputed_head_norm_max,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        sm_scale: float = SCALE,
        is_token_refiner: bool = False,
        online_head_mask: int = 0,
        poly_chunks: int = 2,
        precomputed_head_norm_max: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _minimax_h3_v2_dit_attn_cute_op(
            q,
            k,
            v,
            float(sm_scale),
            bool(is_token_refiner),
            _pack_mask_i64(online_head_mask),
            int(poly_chunks),
            precomputed_head_norm_max,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        sm_scale: float = SCALE,
        is_token_refiner: bool = False,
        online_head_mask: int = 0,
        poly_chunks: int = 2,
        precomputed_head_norm_max: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del is_token_refiner, online_head_mask, poly_chunks, precomputed_head_norm_max
        qh = q.transpose(1, 2).double()
        kh = k.transpose(1, 2).double()
        vh = v.transpose(1, 2).double()
        scores = (qh @ kh.transpose(-1, -2)) * sm_scale
        return (scores.softmax(-1) @ vh).transpose(1, 2).to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        sm_scale: float = SCALE,
        is_token_refiner: bool = False,
        online_head_mask: int = 0,
        poly_chunks: int = 2,
        precomputed_head_norm_max: Optional[torch.Tensor] = None,
    ) -> None:
        del is_token_refiner, online_head_mask, poly_chunks
        assert sm_scale > 0.0
        assert self.can_use(
            enabled=True,
            q=q,
            k=k,
            v=v,
            key_padding_mask=None,
            sm_scale=sm_scale,
            precomputed_head_norm_max=precomputed_head_norm_max,
        )


h3_dit_attn_cute = H3DitAttnCute()

__all__ = [
    "H3DitAttnCute",
    "H3DitAttnCuteCache",
    "h3_dit_attn_cute",
    "h3_dit_attn_cute_cleanup",
]
