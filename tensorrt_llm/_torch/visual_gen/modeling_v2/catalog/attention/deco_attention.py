# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import ModuleType

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ._key_padding import KeyPadding

# Self-attention over fewer rows runs unquantized.
DECO_MIN_SEQ_LEN = 8192
DECO_HEAD_DIM = 128


def _kernels() -> ModuleType:
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention

    return deco_attention


def deco_unavailable_reason(
    qk_dtype: str | None,
    v_dtype: str | None,
    q_channels: int | None = None,
    k_channels: int | None = None,
) -> str | None:
    """Why the current GPU has no DeCo-Attention kernel for the recipe; None when it has one.

    An unset channel count is the GPU's default.
    """
    try:
        kernels = _kernels()
        formats = tuple(kernels.pv_formats())
    except (ImportError, OSError) as error:
        return f"The DeCo-Attention kernels do not import: {error}"
    except NotImplementedError:
        return "DeCo-Attention has kernels for SM100, SM103, SM107 and SM120 GPUs only."
    if qk_dtype != "nvfp4" or v_dtype not in formats:
        return (
            f"DeCo-Attention has no kernel for qk_dtype={qk_dtype!r}, v_dtype={v_dtype!r} on this "
            f"GPU, whose kernels take qk_dtype='nvfp4' with v_dtype in {formats}."
        )
    try:
        kernels.rank_pair((q_channels, k_channels))
    except ValueError as error:
        return f"DeCo-Attention {error}"
    return None


def deco_attention_ineligible_reason(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> str | None:
    """Why the kernels do not take a self-attention call of q, k and v ``[B, S, H, D]``; None
    when they do."""
    if q.ndim != 4 or q.shape[-1] != DECO_HEAD_DIM:
        return f"head_dim {q.shape[-1]}, while the kernels take {DECO_HEAD_DIM}"
    if not q.is_cuda:
        return "inputs that are not on a CUDA device"
    if q.numel() == 0:
        return "empty inputs"
    if q.shape[1] < DECO_MIN_SEQ_LEN:
        return f"a sequence under the op's {DECO_MIN_SEQ_LEN}-row threshold"
    if not q.dtype == k.dtype == v.dtype == torch.bfloat16:
        dtypes = sorted({str(x.dtype) for x in (q, k, v)} - {"torch.bfloat16"})
        return f"{' and '.join(dtypes)} inputs"
    return None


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
    q_channels: int | None,
    k_channels: int | None,
    basis: str,
    visual_weight: float,
    q_sample_rate: float,
    k_sample_rate: float,
    min_sample_rows: int,
) -> torch.Tensor:
    kernels = _kernels()
    # The kernels read contiguous tensors and slices of a fused projection in place.
    q, k, v = (
        x
        if (x.is_contiguous() or kernels.token_rows(x))
        and x.data_ptr() % kernels.TENSOR_ALIGNMENT == 0
        else x.clone(memory_format=torch.contiguous_format)
        for x in (q, k, v)
    )
    batch_size, seq_len, num_heads, _ = q.shape
    token_counts = None
    if key_padding_mask is not None:
        token_counts = key_padding_mask.to(q.device).sum(dim=1, dtype=torch.int32)
    rank = kernels.rank_pair((q_channels, k_channels))
    rows, grams = kernels.basis_inputs(
        q,
        k,
        rank,
        key_padding_mask,
        token_counts,
        token_tags,
        visual_weight=visual_weight,
        q_rate=q_sample_rate,
        k_rate=k_sample_rate,
        min_rows=min_sample_rows,
    )
    with torch.cuda.device(q.device):
        num_bytes = kernels.workspace_size(
            batch_size, seq_len, num_heads, q.device, v_dtype, rank, bases=basis
        )
        operands = kernels.prepare(
            q,
            k,
            v,
            torch.empty(num_bytes, dtype=torch.uint8, device=q.device),
            v_dtype,
            rank,
            rows=rows,
            grams=grams,
            valid_seq_lens=token_counts,
            bases=basis,
        )
        return kernels.attention(operands, torch.empty_like(q))


class DeCoAttention(OpWrapper):
    """Self-attention on NVFP4 Q/K that corrects the first-order score quantization error, with V
    smoothed over key blocks and quantized to ``v_dtype``.

    ``key_padding_mask`` ``[B, S]`` is read as each sample's count of leading tokens; padded rows
    get no attention weight and return zero. With ``token_tags`` ``[S]`` (0 video, positive text
    or audio, negative padding), the compensation bases come from the Grams of sampled video rows
    and of all text and audio rows, weighted by ``visual_weight``. The channel, basis and sampling
    arguments are the fields of ``DeCoQuantAttentionConfig``, with its defaults.
    A self-attention call the kernels do not take (``deco_attention_ineligible_reason``) runs
    unquantized with the same padding semantics.
    """

    ARCHS = frozenset({Arch.SM_100})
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
    )

    def key_padding(self) -> KeyPadding:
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
        q_channels: int | None = None,
        k_channels: int | None = None,
        basis: str = "shared",
        visual_weight: float = 0.7,
        q_sample_rate: float = 1 / 64,
        k_sample_rate: float = 1 / 64,
        min_sample_rows: int = 1024,
    ) -> torch.Tensor:
        if not q.shape == k.shape == v.shape:
            raise ValueError("DeCo-Attention takes self-attention: q, k and v of one shape.")
        reason = deco_attention_ineligible_reason(q, k, v)
        if reason is None:
            return _launch(
                q,
                k,
                v,
                v_dtype,
                key_padding_mask,
                token_tags,
                q_channels,
                k_channels,
                basis,
                visual_weight,
                q_sample_rate,
                k_sample_rate,
                min_sample_rows,
            )
        logger.warning_once(
            f"DeCo-Attention runs unquantized because of {reason}.",
            key=("deco_unquantized", reason),
        )
        # A traced no-op copy would add a graph in a compiled caller.
        if key_padding_mask is not None and key_padding_mask.device != q.device:
            key_padding_mask = key_padding_mask.to(q.device)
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
        q_channels: int | None = None,
        k_channels: int | None = None,
        basis: str = "shared",
        visual_weight: float = 0.7,
        q_sample_rate: float = 1 / 64,
        k_sample_rate: float = 1 / 64,
        min_sample_rows: int = 1024,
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
        q_channels: int | None = None,
        k_channels: int | None = None,
        basis: str = "shared",
        visual_weight: float = 0.7,
        q_sample_rate: float = 1 / 64,
        k_sample_rate: float = 1 / 64,
        min_sample_rows: int = 1024,
    ) -> None:
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        if deco_attention_ineligible_reason(q, k, v) is None:
            assert deco_unavailable_reason("nvfp4", v_dtype, q_channels, k_channels) is None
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
