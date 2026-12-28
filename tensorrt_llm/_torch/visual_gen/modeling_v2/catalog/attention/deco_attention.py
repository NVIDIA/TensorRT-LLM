# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import ModuleType
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell import _deco_eligibility
from tensorrt_llm.logger import logger

from ....utils import Modality, kernel_tags
from ._key_padding import AttentionOpWrapper, KeyPadding

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen.args import DeCoQuantAttentionConfig

# Self-attention over fewer rows runs unquantized.
DECO_MIN_SEQ_LEN = _deco_eligibility.SELF_ATTENTION_MIN_SEQ_LEN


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
    return _deco_eligibility.ineligible_reason(q, k, v, quantize_min_seq_len=DECO_MIN_SEQ_LEN)


def deco_attention_unquantized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run unquantized PyTorch SDPA on ``[B, S, H, D]`` inputs with DeCo prefix-padding semantics.

    When ``key_padding_mask`` is supplied, each sample's nonzero entries count its valid prefix;
    padded K/V rows are zeroed before SDPA (so NaNs in zero-weight V rows cannot propagate) and
    padded output rows are zeroed.
    """
    padded = None
    if key_padding_mask is not None:
        # A traced no-op copy would add a graph in a compiled caller.
        mask = (
            key_padding_mask.to(device=q.device, dtype=torch.bool)
            if key_padding_mask.device != q.device or key_padding_mask.dtype != torch.bool
            else key_padding_mask
        )
        counts = mask.sum(dim=1, dtype=torch.int32)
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
    return _kernels().run_self_attention(
        q,
        k,
        v,
        pv=recipe.v_dtype,
        qk=recipe.qk_dtype,
        rank=(recipe.q_channels, recipe.k_channels),
        bases=recipe.basis,
        qk_smoothing=recipe.qk_smoothing,
        q_sample_rate=recipe.q_sample_rate,
        k_sample_rate=recipe.k_sample_rate,
        min_sample_rows=recipe.min_sample_rows,
        key_padding_mask=key_padding_mask,
        token_tags=token_tags,
    )


class DeCoAttention(AttentionOpWrapper):
    """Self-attention on ``recipe.qk_dtype`` Q/K (NVFP4 or MXFP8) that corrects the first-order
    score quantization error, with V smoothed over key blocks and quantized to ``recipe.v_dtype``.

    ``key_padding_mask`` ``[B, S]`` is read as each sample's count of leading tokens; padded rows
    get no attention weight and return zero. ``token_tags`` is a ``Modality`` or ``[S]`` tags
    (0 video, positive text/audio/other, negative padding). With ``[S]`` tags, the compensation
    Gram statistics and the weighted K mean that centers the K Gram are estimated from sampled
    video rows and all valid non-video rows. Video gets weight 0.7 when both groups are present.
    ``recipe`` gives the compensation channels, the shared or separate bases, the Q/K smoothing
    switch and the Gram budgets.
    A self-attention call the kernels do not take (``deco_attention_ineligible_reason``) runs
    unquantized with the same padding semantics.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_120})
    KEY_PADDING = KeyPadding.PREFIX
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
            dict(
                qk_dtype="mxfp8",
                v_dtype="fp8",
                tokens=8448,
                padding=(256, 0),
                archs=frozenset({Arch.SM_100, Arch.SM_103}),
            ),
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
        Cell(
            "NVFP4 V over an unpadded sequence on SM120",
            dict(v_dtype="nvfp4", tokens=8192, padding=0, archs=frozenset({Arch.SM_120})),
        ),
        Cell(
            "NVFP4 V with trailing padding and modality tags on SM120",
            dict(v_dtype="nvfp4", tokens=8448, padding=256, archs=frozenset({Arch.SM_120})),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        recipe: "DeCoQuantAttentionConfig",
        token_tags: torch.Tensor | Modality,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not q.shape == k.shape == v.shape:
            raise ValueError("DeCo-Attention takes self-attention: q, k and v of one shape.")
        resolved_tags, _ = kernel_tags(
            token_tags, None, q.shape[1], k.shape[1], q.device, cross_attention=False
        )
        reason = deco_attention_ineligible_reason(q, k, v)
        if reason is None:
            return _launch(q, k, v, recipe, key_padding_mask, resolved_tags)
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
        return deco_attention_unquantized(q, k, v, key_padding_mask)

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
            counts = key_padding_mask.to(device=q.device, dtype=torch.bool).sum(dim=1)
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
        token_tags: torch.Tensor | Modality,
        key_padding_mask: torch.Tensor | None = None,
    ) -> None:
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        if deco_attention_ineligible_reason(q, k, v) is None:
            assert deco_unavailable_reason(recipe) is None
        if key_padding_mask is not None:
            assert key_padding_mask.shape == q.shape[:2]
            mask = key_padding_mask.bool()
            counts = mask.sum(dim=1)
            positions = torch.arange(q.shape[1], device=mask.device)
            # Interior padding would be attended as if the tokens came first.
            assert torch.equal(mask, positions[None] < counts[:, None])
        assert (isinstance(token_tags, Modality) and token_tags is not Modality.NONE) or (
            isinstance(token_tags, torch.Tensor) and token_tags.shape == (q.shape[1],)
        )


deco_attention = DeCoAttention()
