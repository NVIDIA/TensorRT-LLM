# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import ModuleType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ....utils import Modality
from ._key_padding import KeyPadding

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

# Self-attention over fewer rows runs unquantized.
DECO_MIN_SEQ_LEN = 8192
DECO_HEAD_DIM = 128


def _kernels() -> ModuleType:
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import deco_attention

    return deco_attention


def deco_unavailable_reason(recipe: "DeCoQuantAttentionConfig") -> str | None:
    """Why the current GPU has no DeCo-Attention kernel for the recipe; None when it has one.

    An unset channel count is the default of the GPU and ``recipe.qk_dtype``.
    """
    qk_dtype, v_dtype = recipe.qk_dtype, recipe.v_dtype
    try:
        kernels = _kernels()
        pv_formats = tuple(kernels.pv_formats())
        qk_formats = tuple(kernels.qk_formats())
    except (ImportError, OSError) as error:
        return f"The DeCo-Attention kernels do not import: {error}"
    except NotImplementedError:
        return "DeCo-Attention has kernels for SM100, SM103, SM107 and SM120 GPUs only."
    if qk_dtype not in qk_formats or v_dtype not in pv_formats:
        return (
            f"DeCo-Attention has no kernel for qk_dtype={qk_dtype!r}, v_dtype={v_dtype!r} on this "
            f"GPU, whose kernels take qk_dtype in {qk_formats} with v_dtype in {pv_formats}."
        )
    try:
        kernels.rank_pair((recipe.q_channels, recipe.k_channels), qk=qk_dtype)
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
    recipe: "DeCoQuantAttentionConfig",
    key_padding_mask: torch.Tensor | None,
    token_tags: torch.Tensor | None,
) -> torch.Tensor:
    kernels = _kernels()
    kernels.capture_graph(q.device)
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
    rank = kernels.rank_pair((recipe.q_channels, recipe.k_channels), qk=recipe.qk_dtype)
    rows, grams, k_mean = kernels.smoothing_basis_inputs(
        q,
        k,
        rank,
        key_padding_mask,
        token_counts,
        token_tags,
        q_rate=recipe.q_sample_rate,
        k_rate=recipe.k_sample_rate,
        min_rows=recipe.min_sample_rows,
        qk=recipe.qk_dtype,
        qk_smoothing=recipe.qk_smoothing,
    )
    with torch.cuda.device(q.device):
        num_bytes = kernels.workspace_size(
            batch_size,
            seq_len,
            num_heads,
            q.device,
            recipe.v_dtype,
            rank,
            bases=recipe.basis,
            qk=recipe.qk_dtype,
            qk_smoothing=recipe.qk_smoothing,
        )
        operands = kernels.prepare(
            q,
            k,
            v,
            torch.empty(num_bytes, dtype=torch.uint8, device=q.device),
            recipe.v_dtype,
            rank,
            rows=rows,
            grams=grams,
            valid_seq_lens=token_counts,
            bases=recipe.basis,
            qk=recipe.qk_dtype,
            qk_smoothing=recipe.qk_smoothing,
            k_mean=k_mean,
        )
        return kernels.attention(operands, torch.empty_like(q))


class DeCoAttention(OpWrapper):
    """Self-attention on ``recipe.qk_dtype`` Q/K (NVFP4 or MXFP8) that corrects the first-order
    score quantization error, with V smoothed over key blocks and quantized to ``recipe.v_dtype``.

    ``key_padding_mask`` ``[B, S]`` is read as each sample's count of leading tokens; padded rows
    get no attention weight and return zero. ``token_tags`` is a ``Modality`` or ``[S]`` tags
    (0 video, positive text or audio, negative padding). With ``[S]`` tags, the compensation bases
    and the K mean of ``recipe.qk_smoothing`` are estimated from sampled video rows and all valid
    text and audio rows. Video gets weight 0.7 when both groups are present. ``recipe`` gives the
    compensation channels, the shared or separate bases, the Q/K smoothing switch and the sampling
    budgets.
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
            "MXFP8 Q/K with per-sample padding and modality tags",
            dict(qk_dtype="mxfp8", v_dtype="fp8", tokens=8448, padding=(256, 0)),
        ),
        Cell(
            "Separate compensation bases with fused Q/K smoothing and modality tags",
            dict(
                qk_dtype="nvfp4",
                v_dtype="fp8",
                tokens=8448,
                padding=(256, 0),
                basis="separate",
                qk_smoothing=True,
            ),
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
        recipe: "DeCoQuantAttentionConfig",
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | Modality | None = None,
    ) -> torch.Tensor:
        if not q.shape == k.shape == v.shape:
            raise ValueError("DeCo-Attention takes self-attention: q, k and v of one shape.")
        token_tags, _ = _kernels().kernel_tags(
            token_tags, None, q.shape[1], k.shape[1], q.device, cross_attention=False
        )
        reason = deco_attention_ineligible_reason(q, k, v)
        if reason is None:
            return _launch(q, k, v, recipe, key_padding_mask, token_tags)
        if (
            q.is_cuda
            and not torch.compiler.is_compiling()
            and torch.cuda.current_stream(q.device).is_capturing()
        ):
            _kernels().capture_graph(q.device)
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
        recipe: "DeCoQuantAttentionConfig",
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | Modality | None = None,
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
        recipe: "DeCoQuantAttentionConfig",
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | Modality | None = None,
    ) -> None:
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        if deco_attention_ineligible_reason(q, k, v) is None:
            assert deco_unavailable_reason(recipe) is None
        if key_padding_mask is not None:
            assert key_padding_mask.dtype == torch.bool
            assert key_padding_mask.shape == q.shape[:2]
            counts = key_padding_mask.sum(dim=1)
            positions = torch.arange(q.shape[1], device=key_padding_mask.device)
            # Interior padding would be attended as if the tokens came first.
            assert torch.equal(key_padding_mask, positions[None] < counts[:, None])
        assert isinstance(token_tags, Modality) or token_tags.shape == (q.shape[1],)


deco_attention = DeCoAttention()
