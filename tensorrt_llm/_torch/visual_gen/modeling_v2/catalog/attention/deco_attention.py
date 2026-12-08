# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import ModuleType

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm.logger import logger

from ._key_padding import AttentionOpWrapper, KeyPadding

DECO_HEAD_DIM = 128


def _kernels() -> ModuleType:
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention

    return deco_attention


# Self-attention over fewer rows runs unquantized.
DECO_MIN_SEQ_LEN = _kernels().SELF_ATTENTION_MIN_SEQ_LEN


def deco_unavailable_reason(qk_dtype: str | None, v_dtype: str | None) -> str | None:
    """Why the current GPU has no DeCo-Attention kernel for the recipe; None when it has one."""
    try:
        formats = tuple(_kernels().pv_formats())
    except (ImportError, OSError) as error:
        return f"The DeCo-Attention kernels do not import: {error}"
    except NotImplementedError:
        return "DeCo-Attention has kernels for SM100, SM103, SM107 and SM120 GPUs only."
    if qk_dtype != "nvfp4" or v_dtype not in formats:
        return (
            f"DeCo-Attention has no kernel for qk_dtype={qk_dtype!r}, v_dtype={v_dtype!r} on this "
            f"GPU, whose kernels take qk_dtype='nvfp4' with v_dtype in {formats}."
        )
    return None


def deco_attention_ineligible_reason(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> str | None:
    """Why the kernels do not take a self-attention call of q, k and v ``[B, S, H, D]``; None
    when they do."""
    return _kernels().ineligible_reason(q, k, v, min_seq_len=DECO_MIN_SEQ_LEN)


def _unquantized(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_padding_mask: torch.Tensor | None
) -> torch.Tensor:
    padded = None
    if key_padding_mask is not None:
        counts = key_padding_mask.sum(dim=1, dtype=torch.int32)
        positions = torch.arange(q.shape[1], dtype=torch.int32, device=q.device)
        key_padding_mask = positions[None] < counts[:, None]
        padded = ~key_padding_mask[:, :, None, None]
        # SDPA spreads a NaN in a zero-weight V row over the valid rows.
        k = k.masked_fill(padded, 0)
        v = v.masked_fill(padded, 0)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None if key_padding_mask is None else key_padding_mask[:, None, None, :],
    ).transpose(1, 2)
    return out if padded is None else out.masked_fill(padded, 0)


@torch.compiler.disable
def _launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_dtype: str,
    key_padding_mask: torch.Tensor | None,
    token_tags: torch.Tensor | None,
) -> torch.Tensor:
    return _kernels().run_self_attention(
        q,
        k,
        v,
        pv=v_dtype,
        key_padding_mask=key_padding_mask,
        token_tags=token_tags,
    )


class DeCoAttention(AttentionOpWrapper):
    """Self-attention on NVFP4 Q/K that corrects the first-order score quantization error, with V
    smoothed over key blocks and quantized to ``v_dtype``.

    ``key_padding_mask`` ``[B, S]`` is read as each sample's count of leading tokens; padded rows
    get no attention weight and return zero. ``token_tags`` ``[S]`` (0 video, positive text or
    audio, negative padding) draws half of the compensation-basis tokens from text and audio.
    A self-attention call the kernels do not take (``deco_attention_ineligible_reason``) runs
    unquantized with the same padding semantics.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_120})
    CELLS = (
        Cell("FP8 V over an unpadded sequence", dict(v_dtype="fp8", tokens=8192, padding=0)),
        Cell(
            "FP8 V with trailing padding and modality tags",
            dict(v_dtype="fp8", tokens=8448, padding=256),
        ),
        Cell(
            "FP8 V with per-sample padding",
            dict(v_dtype="fp8", tokens=8448, padding=(256, 0)),
        ),
        Cell(
            "Shorter sequence with per-sample padding runs unquantized",
            dict(v_dtype="fp8", tokens=320, padding=(64, 0)),
        ),
        Cell("NVFP4 V over an unpadded sequence", dict(v_dtype="nvfp4", tokens=8192, padding=0)),
        Cell(
            "NVFP4 V with trailing padding and modality tags",
            dict(v_dtype="nvfp4", tokens=8448, padding=256),
        ),
    )

    def key_padding(
        self,
        *,
        qk_dtype: str | None = None,
        v_dtype: str | None = None,
        is_causal: bool = False,
    ) -> KeyPadding:
        del qk_dtype, v_dtype, is_causal
        return KeyPadding.PREFIX

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        v_dtype: str,
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not q.shape == k.shape == v.shape:
            raise ValueError("DeCo-Attention takes self-attention: q, k and v of one shape.")
        if key_padding_mask is not None and key_padding_mask.dtype != torch.bool:
            key_padding_mask = key_padding_mask.bool()
        # A traced no-op copy would add a graph in a compiled caller.
        if key_padding_mask is not None and key_padding_mask.device != q.device:
            key_padding_mask = key_padding_mask.to(q.device)
        reason = deco_attention_ineligible_reason(q, k, v)
        if reason is None:
            return _launch(q, k, v, v_dtype, key_padding_mask, token_tags)
        logger.warning_once(
            f"DeCo-Attention runs unquantized because of {reason}.",
            key=("deco_unquantized", reason),
        )
        return _unquantized(q, k, v, key_padding_mask)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        v_dtype: str,
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = None
        if key_padding_mask is not None:
            counts = key_padding_mask.to(q.device).sum(dim=1)
            tokens = torch.arange(q.shape[1], device=q.device)[None] < counts[:, None]
            # Padded rows have no influence, whatever they hold.
            k = k.masked_fill(~tokens[:, :, None, None], 0)
            v = v.masked_fill(~tokens[:, :, None, None], 0)
        out = F.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            k.float().transpose(1, 2),
            v.float().transpose(1, 2),
            attn_mask=None if tokens is None else tokens[:, None, None, :],
        ).transpose(1, 2)
        if tokens is not None:
            out = out.masked_fill(~tokens[:, :, None, None], 0)
        return out.to(q.dtype)

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        v_dtype: str,
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | None = None,
    ) -> None:
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        if deco_attention_ineligible_reason(q, k, v) is None:
            assert deco_unavailable_reason("nvfp4", v_dtype) is None
        if key_padding_mask is not None:
            assert key_padding_mask.dtype == torch.bool
            assert key_padding_mask.shape == q.shape[:2]
            counts = key_padding_mask.sum(dim=1)
            positions = torch.arange(q.shape[1], device=key_padding_mask.device)
            # Interior padding would be attended as if the tokens came first.
            assert torch.equal(key_padding_mask, positions[None] < counts[:, None])
        if token_tags is not None:
            assert token_tags.shape == (q.shape[1],)


deco_attention = DeCoAttention()
