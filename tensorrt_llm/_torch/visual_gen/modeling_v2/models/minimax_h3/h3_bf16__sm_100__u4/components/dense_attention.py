# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense attention backend wrapper for the 4-GPU SM100 BF16 MiniMax-H3 target."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version

from ...components.attention_adapters import PADDED_ATTENTION, key_padding
from ...ops.sdpa import h3_flashinfer_cute_dsl_sdpa

__all__ = [
    "H3DenseAttention",
    "PADDED_ATTENTION",
    "_small_dense_sdpa",
    "create_h3_attention",
    "key_padding",
    "warm_small_dense_sdpa",
]

_SMALL_DENSE_SDPA_MAX_SEQ_LEN = 512
_SMALL_DENSE_SDPA_MAX_SCORE_ELEMENTS = 16 * 1024 * 1024


def _use_small_dense_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    heads_first: bool,
) -> bool:
    """Return True when short-sequence dense attention runs zero-compile FP32 matmul + softmax."""
    if heads_first:
        batch, num_heads, seq_q = q.shape[0], q.shape[1], q.shape[2]
        num_heads_k, seq_k = k.shape[1], k.shape[2]
        num_heads_v, seq_v = v.shape[1], v.shape[2]
    else:
        batch, seq_q, num_heads = q.shape[0], q.shape[1], q.shape[2]
        seq_k, num_heads_k = k.shape[1], k.shape[2]
        seq_v, num_heads_v = v.shape[1], v.shape[2]
    if (
        num_heads != num_heads_k
        or num_heads != num_heads_v
        or seq_k != seq_v
        or seq_q <= 0
        or seq_k <= 0
        or seq_q > _SMALL_DENSE_SDPA_MAX_SEQ_LEN
        or seq_k > _SMALL_DENSE_SDPA_MAX_SEQ_LEN
    ):
        return False
    return batch * num_heads * seq_q * seq_k <= _SMALL_DENSE_SDPA_MAX_SCORE_ELEMENTS


def _small_dense_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    key_padding_mask: torch.Tensor | None = None,
    heads_first: bool,
) -> torch.Tensor:
    """Zero-compile FP32 dense attention for short sequences (``S <= 512``)."""
    if heads_first:
        qh, kh, vh = q, k, v
    else:
        qh = q.transpose(1, 2)
        kh = k.transpose(1, 2)
        vh = v.transpose(1, 2)
    qf = qh.float()
    kf = kh.float()
    vf = vh.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if key_padding_mask is not None:
        mask = key_padding_mask[:, None, None, :]
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            probs = torch.where(
                mask, probs, torch.zeros((), dtype=probs.dtype, device=probs.device)
            )
        else:
            scores = scores + mask.to(dtype=scores.dtype)
            has_valid = torch.isfinite(scores).any(dim=-1, keepdim=True)
            probs = F.softmax(scores, dim=-1)
            probs = torch.where(
                has_valid, probs, torch.zeros((), dtype=probs.dtype, device=probs.device)
            )
    else:
        probs = F.softmax(scores, dim=-1)
    out_fp32 = torch.matmul(probs, vf)
    del qf, kf, vf, scores, probs
    if heads_first:
        return out_fp32.to(dtype=q.dtype)
    if os.environ.get("H3_SMALL_SDPA_FUSED_CAST_TRANSPOSE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        return out_fp32.transpose(1, 2).to(dtype=q.dtype, memory_format=torch.contiguous_format)
    return out_fp32.to(dtype=q.dtype).transpose(1, 2).contiguous()


_SMALL_DENSE_SDPA_WARMUP_SEQLENS: tuple[int, ...] = (
    4,
    32,
    64,
    96,
    128,
    160,
    176,
    180,
    184,
    188,
    204,
    212,
    256,
    384,
    512,
)


@torch.inference_mode()
def warm_small_dense_sdpa(
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    num_heads: int = 14,
    head_dim: int = 128,
    seq_lens: tuple[int, ...] | list[int] | None = None,
) -> None:
    """Pre-load lazy CUDA kernels and cuBLASLt cubins for ``_small_dense_sdpa``."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    if seq_lens is None:
        raw = os.environ.get("H3_PREWARM_PRE_DENOISE_GEMMS", "1").strip().lower()
        lengths = (
            _SMALL_DENSE_SDPA_WARMUP_SEQLENS if raw not in ("0", "false", "no", "off") else (4,)
        )
    else:
        lengths = tuple(
            s for s in (int(x) for x in seq_lens) if 0 < s <= _SMALL_DENSE_SDPA_MAX_SEQ_LEN
        )
    if not lengths:
        return
    max_s = max(lengths)
    q_buf = torch.zeros((1, max_s, int(num_heads), int(head_dim)), dtype=dtype, device=dev)
    mask_buf = torch.ones((1, max_s), dtype=torch.bool, device=dev)
    scale = 1.0 / math.sqrt(int(head_dim))
    small_pool_keep = [
        torch.empty((1, 256, int(num_heads), int(head_dim)), dtype=dtype, device=dev)
        for _ in range(4)
    ]
    for idx, seq_len in enumerate(lengths):
        q = q_buf[:, :seq_len]
        if idx == 0:
            _ = _small_dense_sdpa(q, q, q, scale=scale, key_padding_mask=None, heads_first=False)
        mask = mask_buf[:, :seq_len]
        if seq_len > 1:
            mask[:, seq_len - 1] = False
        _ = _small_dense_sdpa(q, q, q, scale=scale, key_padding_mask=mask, heads_first=False)
        if seq_len > 1:
            mask[:, seq_len - 1] = True
    del small_pool_keep


def _trailing_padding_mask(
    batch_size: int,
    seq_len: int,
    valid_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
        raise ValueError("valid_seq_len must be a host integer in [0, sequence length].")
    return (
        (torch.arange(seq_len, device=device) < valid_seq_len).unsqueeze(0).expand(batch_size, -1)
    )


class H3DenseAttention:
    """Target dense attention wrapper for FLASHINFER (CuTe-DSL NHD + small SDPA) and VANILLA."""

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
        self.runner = None
        if backend == "FLASHINFER" and (
            self.recipe is not None or not (torch.cuda.is_available() and get_sm_version() >= 100)
        ):
            from .....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner

            if config.attention_metadata_state is None:
                raise ValueError("FLASHINFER requires shared attention metadata state.")
            self.runner = FlashInferPrefillRunner(
                num_heads=num_heads,
                head_dim=head_dim,
                plan_cache=config.attention_metadata_state,
            )

    @staticmethod
    def support_fused_qkv() -> bool:
        return False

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
            if key_padding_mask is None and valid_seq_len is not None:
                seq_len = q.shape[2]
                if k.shape[2] != seq_len or v.shape[2] != seq_len:
                    raise ValueError(
                        "H3 VANILLA valid_seq_len trimming requires full self-attention."
                    )
                if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
                    raise ValueError(
                        "valid_seq_len must be a host integer in [0, sequence length]."
                    )
                if valid_seq_len < seq_len:
                    if discard_padded_queries:
                        if valid_seq_len == 0:
                            if return_unpadded:
                                return q.new_empty((q.shape[0], q.shape[1], 0, q.shape[3]))
                            return q.new_zeros(q.shape)
                        qt = q[:, :, :valid_seq_len, :]
                        kt = k[:, :, :valid_seq_len, :]
                        vt = v[:, :, :valid_seq_len, :]
                        if _use_small_dense_sdpa(qt, kt, vt, heads_first=True):
                            out = _small_dense_sdpa(
                                qt,
                                kt,
                                vt,
                                scale=self.scale,
                                key_padding_mask=None,
                                heads_first=True,
                            )
                        else:
                            out = F.scaled_dot_product_attention(
                                qt,
                                kt,
                                vt,
                                attn_mask=None,
                                dropout_p=0.0,
                                is_causal=False,
                                scale=self.scale,
                            )
                        if return_unpadded:
                            return out
                        return F.pad(out, (0, 0, 0, seq_len - valid_seq_len))
                    key_padding_mask = _trailing_padding_mask(
                        q.shape[0], seq_len, valid_seq_len, q.device
                    )
            if _use_small_dense_sdpa(q, k, v, heads_first=True):
                return _small_dense_sdpa(
                    q,
                    k,
                    v,
                    scale=self.scale,
                    key_padding_mask=key_padding_mask,
                    heads_first=True,
                )
            mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        if self.backend == "FLASHINFER":
            if (
                key_padding_mask is None
                and valid_seq_len is not None
                and not discard_padded_queries
            ):
                seq_len = q.shape[1]
                if k.shape[1] != seq_len or v.shape[1] != seq_len:
                    raise ValueError(
                        "H3 FLASHINFER valid_seq_len trimming requires full self-attention."
                    )
                if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
                    raise ValueError(
                        "valid_seq_len must be a host integer in [0, sequence length]."
                    )
                if valid_seq_len < seq_len:
                    key_padding_mask = _trailing_padding_mask(
                        q.shape[0], seq_len, valid_seq_len, q.device
                    )
            if key_padding_mask is not None:
                if _use_small_dense_sdpa(q, k, v, heads_first=False):
                    return _small_dense_sdpa(
                        q,
                        k,
                        v,
                        scale=self.scale,
                        key_padding_mask=key_padding_mask,
                        heads_first=False,
                    )
                if self.runner is not None:
                    from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

                    output, _ = flashinfer_prefill(
                        q,
                        k,
                        v,
                        runner=self.runner,
                        qk_dtype=None,
                        v_dtype=None,
                        key_padding_mask=key_padding_mask,
                    )
                    return output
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
                if valid_seq_len < seq_len:
                    if valid_seq_len == 0:
                        if return_unpadded:
                            return q.new_empty((q.shape[0], 0, q.shape[2], q.shape[3]))
                        return q.new_zeros(q.shape)
                    qt = q[:, :valid_seq_len, :, :]
                    kt = k[:, :valid_seq_len, :, :]
                    vt = v[:, :valid_seq_len, :, :]
                    if _use_small_dense_sdpa(qt, kt, vt, heads_first=False):
                        out = _small_dense_sdpa(
                            qt,
                            kt,
                            vt,
                            scale=self.scale,
                            key_padding_mask=None,
                            heads_first=False,
                        )
                    elif h3_flashinfer_cute_dsl_sdpa.can_use(qt, kt, vt):
                        out = h3_flashinfer_cute_dsl_sdpa(qt, kt, vt, self.scale)
                    elif self.runner is not None:
                        from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

                        out, _ = flashinfer_prefill(
                            qt,
                            kt,
                            vt,
                            runner=self.runner,
                            qk_dtype=None,
                            v_dtype=None,
                            key_padding_mask=None,
                        )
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
                    if return_unpadded:
                        return out
                    return F.pad(out, (0, 0, 0, 0, 0, seq_len - valid_seq_len))
            if _use_small_dense_sdpa(q, k, v, heads_first=False):
                return _small_dense_sdpa(
                    q,
                    k,
                    v,
                    scale=self.scale,
                    key_padding_mask=None,
                    heads_first=False,
                )
            if h3_flashinfer_cute_dsl_sdpa.can_use(q, k, v):
                return h3_flashinfer_cute_dsl_sdpa(q, k, v, self.scale)
            if self.runner is not None:
                from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

                output, _ = flashinfer_prefill(
                    q,
                    k,
                    v,
                    runner=self.runner,
                    qk_dtype=None,
                    v_dtype=None,
                    key_padding_mask=None,
                )
                return output
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale,
            ).transpose(1, 2)
        raise ValueError(f"Unsupported H3 u4 attention backend {self.backend}")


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
