# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense attention backend wrapper for the 8-GPU SM100 BF16 MiniMax-H3 target."""

from __future__ import annotations

import math
import os
from contextlib import nullcontext

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # pragma: no cover
    SDPBackend = None  # type: ignore[assignment]
    sdpa_kernel = None  # type: ignore[assignment]

from ...components.attention_adapters import PADDED_ATTENTION, key_padding
from ...ops.sdpa import h3_flashinfer_cute_dsl_sdpa
from ..kernels.r5_bookend_ops import r5_pre_refiner_fast_sdpa_enabled, r5_pre_refiner_sdpa_max_seq
from ..ops.dit_attn_cute import can_dispatch as can_dispatch_dit_attn_cute
from ..ops.dit_attn_cute import minimax_h3_v2_dit_attn_cute, pr24441_2cta_attn_enabled

__all__ = [
    "H3DenseAttention",
    "PADDED_ATTENTION",
    "create_h3_attention",
    "key_padding",
    "no_cudnn_sdpa_enabled",
    "no_jit_dense_sdpa",
    "pre_refiner_opt_enabled",
]

_DEFAULT_NO_CUDNN_SDPA_MAX_SEQ = 1024
_FLASH_ATTN_FUNC = None
_FLASH_ATTN_CHECKED = False


def _env_disabled(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def pre_refiner_opt_enabled() -> bool:
    """Return True unless ``H3_DISABLE_PRE_REFINER_OPT=1`` is set."""
    return not _env_disabled("H3_DISABLE_PRE_REFINER_OPT")


def no_cudnn_sdpa_enabled() -> bool:
    """Return True when short or masked SDPA calls should avoid SM100 cuDNN JIT."""
    return pre_refiner_opt_enabled() and not _env_disabled("H3_DISABLE_REFINER_NO_CUDNN_SDPA")


def _no_cudnn_sdpa_max_seq() -> int:
    raw = os.environ.get("H3_NO_CUDNN_SDPA_MAX_SEQ")
    if raw is None or not raw.strip():
        return _DEFAULT_NO_CUDNN_SDPA_MAX_SEQ
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return _DEFAULT_NO_CUDNN_SDPA_MAX_SEQ


def _should_use_r5_short_sdpa(seq_len: int, use_no_cudnn: bool) -> bool:
    return (
        use_no_cudnn
        and r5_pre_refiner_fast_sdpa_enabled()
        and seq_len <= r5_pre_refiner_sdpa_max_seq()
    )


def _get_flash_attn_func():
    global _FLASH_ATTN_FUNC, _FLASH_ATTN_CHECKED
    if not _FLASH_ATTN_CHECKED:
        _FLASH_ATTN_CHECKED = True
        try:
            from flash_attn.flash_attn_interface import flash_attn_func

            _FLASH_ATTN_FUNC = flash_attn_func
        except (ImportError, OSError, AttributeError):
            _FLASH_ATTN_FUNC = None
    return _FLASH_ATTN_FUNC


def _sdpa_without_cudnn(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    scale: float,
    allow_flash: bool = True,
) -> torch.Tensor:
    """Run PyTorch SDPA with ``SDPBackend.CUDNN_ATTENTION`` excluded."""
    if sdpa_kernel is not None and SDPBackend is not None:
        backends = []
        if allow_flash and attn_mask is None:
            backends.append(SDPBackend.FLASH_ATTENTION)
        backends.append(SDPBackend.EFFICIENT_ATTENTION)
        backends.append(SDPBackend.MATH)
        ctx = sdpa_kernel(backends)
    else:
        ctx = nullcontext()
    with ctx:
        return F.scaled_dot_product_attention(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )


def no_jit_dense_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-JIT, non-cuDNN dense bidirectional SDPA on NHD ``[B, S, H, D]`` tensors."""
    if q.shape[0] == 0 or q.shape[1] == 0:
        return q.new_empty(q.shape)

    if key_padding_mask is None:
        if (
            q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.shape[-1] <= 256
            and not torch.compiler.is_compiling()
        ):
            fa_func = _get_flash_attn_func()
            if fa_func is not None:
                return fa_func(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    dropout_p=0.0,
                    softmax_scale=scale,
                    causal=False,
                )
        return _sdpa_without_cudnn(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None,
            scale=scale,
            allow_flash=True,
        ).transpose(1, 2)

    if key_padding_mask.is_floating_point():
        orig_dtype = q.dtype
        work_dtype = torch.promote_types(orig_dtype, key_padding_mask.dtype)
        has_valid = torch.isfinite(key_padding_mask).any(dim=-1, keepdim=True)
        mask_f = key_padding_mask.to(dtype=work_dtype)[:, None, None, :]
        mask_safe = torch.where(has_valid[:, None, None, :], mask_f, mask_f.new_zeros(()))
        q_w = q if orig_dtype == work_dtype else q.to(dtype=work_dtype)
        k_w = k if k.dtype == work_dtype else k.to(dtype=work_dtype)
        v_w = v if v.dtype == work_dtype else v.to(dtype=work_dtype)
        out = _sdpa_without_cudnn(
            q_w.transpose(1, 2),
            k_w.transpose(1, 2),
            v_w.transpose(1, 2),
            attn_mask=mask_safe,
            scale=scale,
            allow_flash=False,
        ).transpose(1, 2)
        out = torch.where(has_valid[:, :, None, None], out, out.new_zeros(()))
        return out if out.dtype == orig_dtype else out.to(dtype=orig_dtype)
    mask_bool = key_padding_mask.to(dtype=torch.bool)
    has_valid = mask_bool.any(dim=-1, keepdim=True)
    mask = mask_bool[:, None, None, :]
    mask_safe = mask | (~has_valid[:, None, None, :])
    out = _sdpa_without_cudnn(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=mask_safe,
        scale=scale,
        allow_flash=False,
    ).transpose(1, 2)
    return torch.where(has_valid[:, :, None, None], out, out.new_zeros(()))


class H3DenseAttention:
    """Target dense attention wrapper for FLASHINFER (2-CTA CuTe-DSL + FlashInfer NHD) and VANILLA."""

    def __init__(self, config, backend: str, num_heads: int, head_dim: int, layer_idx: int) -> None:
        del layer_idx
        self.backend = backend
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.recipe = config.attention.quant_attention_config
        self.heads_first = backend == "VANILLA"
        self.supports_return_unpadded = backend == "VANILLA" or (
            backend == "FLASHINFER" and self.recipe is None
        )
        self._pr24441_2cta_enabled = bool(
            self.recipe is None
            and backend in ("FLASHINFER", "CUTEDSL")
            and pr24441_2cta_attn_enabled()
        )

    @staticmethod
    def support_fused_qkv() -> bool:
        return False

    def _maybe_pr24441_dense(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor | None:
        if self._pr24441_2cta_enabled and can_dispatch_dit_attn_cute(q, k, v, scale=self.scale):
            return minimax_h3_v2_dit_attn_cute(q, k, v)
        return None

    def forward(
        self,
        q,
        k,
        v,
        *,
        key_padding_mask=None,
        valid_seq_len=None,
        discard_padded_queries=False,
        return_unpadded=False,
        timestep=None,
        **kwargs,
    ):
        del timestep, kwargs
        if self.backend == "VANILLA":
            use_no_cudnn = no_cudnn_sdpa_enabled() and not torch.compiler.is_compiling()
            max_no_cudnn_seq = _no_cudnn_sdpa_max_seq() if use_no_cudnn else 0
            if key_padding_mask is None and valid_seq_len is not None and discard_padded_queries:
                seq_len = q.shape[2]
                if k.shape[2] != seq_len or v.shape[2] != seq_len:
                    raise ValueError(
                        "H3 VANILLA valid_seq_len trimming requires full self-attention."
                    )
                if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
                    raise ValueError(
                        "valid_seq_len must be a host integer in [0, sequence length]."
                    )
                if return_unpadded:
                    if valid_seq_len == 0:
                        return q.new_empty((q.shape[0], q.shape[1], 0, q.shape[3]))
                    if use_no_cudnn and valid_seq_len <= max_no_cudnn_seq:
                        return no_jit_dense_sdpa(
                            q[:, :, :valid_seq_len, :].transpose(1, 2),
                            k[:, :, :valid_seq_len, :].transpose(1, 2),
                            v[:, :, :valid_seq_len, :].transpose(1, 2),
                            self.scale,
                        ).transpose(1, 2)
                    return F.scaled_dot_product_attention(
                        q[:, :, :valid_seq_len, :],
                        k[:, :, :valid_seq_len, :],
                        v[:, :, :valid_seq_len, :],
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=self.scale,
                    )
                if valid_seq_len < seq_len:
                    if valid_seq_len == 0:
                        return q.new_zeros(q.shape)
                    if use_no_cudnn and valid_seq_len <= max_no_cudnn_seq:
                        out = no_jit_dense_sdpa(
                            q[:, :, :valid_seq_len, :].transpose(1, 2),
                            k[:, :, :valid_seq_len, :].transpose(1, 2),
                            v[:, :, :valid_seq_len, :].transpose(1, 2),
                            self.scale,
                        ).transpose(1, 2)
                    else:
                        out = F.scaled_dot_product_attention(
                            q[:, :, :valid_seq_len, :],
                            k[:, :, :valid_seq_len, :],
                            v[:, :, :valid_seq_len, :],
                            attn_mask=None,
                            dropout_p=0.0,
                            is_causal=False,
                            scale=self.scale,
                        )
                    return F.pad(out, (0, 0, 0, seq_len - valid_seq_len))
            if use_no_cudnn and q.shape[2] <= max_no_cudnn_seq:
                return no_jit_dense_sdpa(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    self.scale,
                    key_padding_mask=key_padding_mask,
                ).transpose(1, 2)
            mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        if self.backend == "FLASHINFER":
            use_no_cudnn = no_cudnn_sdpa_enabled() and not torch.compiler.is_compiling()
            if key_padding_mask is not None:
                if use_no_cudnn and q.shape[1] <= _no_cudnn_sdpa_max_seq():
                    return no_jit_dense_sdpa(
                        q,
                        k,
                        v,
                        self.scale,
                        key_padding_mask=key_padding_mask,
                    )
                mask = key_padding_mask[:, None, None, :]
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=mask,
                    scale=self.scale,
                ).transpose(1, 2)
            if valid_seq_len is not None and discard_padded_queries:
                seq_len = q.shape[1]
                if k.shape[1] != seq_len or v.shape[1] != seq_len:
                    raise ValueError(
                        "H3 FLASHINFER valid_seq_len trimming requires full self-attention."
                    )
                if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
                    raise ValueError(
                        "valid_seq_len must be a host integer in [0, sequence length]."
                    )
                if return_unpadded:
                    if valid_seq_len == 0:
                        return q.new_empty((q.shape[0], 0, q.shape[2], q.shape[3]))
                    qt = q[:, :valid_seq_len, :, :]
                    kt = k[:, :valid_seq_len, :, :]
                    vt = v[:, :valid_seq_len, :, :]
                    if _should_use_r5_short_sdpa(valid_seq_len, use_no_cudnn):
                        return no_jit_dense_sdpa(qt, kt, vt, self.scale)
                    pr_out = self._maybe_pr24441_dense(qt, kt, vt)
                    if pr_out is not None:
                        return pr_out
                    if h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
                        return h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, self.scale)
                    if use_no_cudnn:
                        return no_jit_dense_sdpa(qt, kt, vt, self.scale)
                    return F.scaled_dot_product_attention(
                        qt.transpose(1, 2),
                        kt.transpose(1, 2),
                        vt.transpose(1, 2),
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=self.scale,
                    ).transpose(1, 2)
                if valid_seq_len < seq_len:
                    if valid_seq_len == 0:
                        return q.new_zeros(q.shape)
                    qt = q[:, :valid_seq_len, :, :]
                    kt = k[:, :valid_seq_len, :, :]
                    vt = v[:, :valid_seq_len, :, :]
                    if _should_use_r5_short_sdpa(valid_seq_len, use_no_cudnn):
                        out = no_jit_dense_sdpa(qt, kt, vt, self.scale)
                    else:
                        pr_out = self._maybe_pr24441_dense(qt, kt, vt)
                        if pr_out is not None:
                            out = pr_out
                        elif h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
                            out = h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, self.scale)
                        elif use_no_cudnn:
                            out = no_jit_dense_sdpa(qt, kt, vt, self.scale)
                        else:
                            out = F.scaled_dot_product_attention(
                                qt.transpose(1, 2),
                                kt.transpose(1, 2),
                                vt.transpose(1, 2),
                                attn_mask=None,
                                dropout_p=0.0,
                                is_causal=False,
                                scale=self.scale,
                            ).transpose(1, 2)
                    return F.pad(out, (0, 0, 0, 0, 0, seq_len - valid_seq_len))
            if _should_use_r5_short_sdpa(int(q.shape[1]), use_no_cudnn):
                return no_jit_dense_sdpa(q, k, v, self.scale)
            pr_out = self._maybe_pr24441_dense(q, k, v)
            if pr_out is not None:
                return pr_out
            if h3_flashinfer_cute_dsl_sdpa.can_use(q, k, v):
                return h3_flashinfer_cute_dsl_sdpa(q, k, v, self.scale)
            if use_no_cudnn:
                return no_jit_dense_sdpa(q, k, v, self.scale)
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
            ).transpose(1, 2)
        raise ValueError(f"Unsupported H3 u8 attention backend {self.backend}")


def create_h3_attention(
    config,
    *,
    num_heads: int,
    head_dim: int,
    layer_idx: int,
    module_name: str,
) -> H3DenseAttention:
    del module_name
    return H3DenseAttention(config, config.attention.backend, num_heads, head_dim, layer_idx)
