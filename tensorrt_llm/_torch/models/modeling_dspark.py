# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# DSpark backbone ported from the DeepSeek-V4-Pro-DSpark reference
# (`inference/model.py`: DSparkBlock / Transformer.forward_spec).
#
# The captured-context attention primitives are ported from DeepSeek's DeepSpec
# reference ``inference/kernel.py`` (``sparse_attn``) and ``inference/model.py``
# (``get_dspark_topk_idxs``). The reference computes these with a TileLang
# kernel; this is a functional-first pure-PyTorch port with the same math
# (index-gather + online softmax + a learnable attention sink that contributes
# only to the softmax denominator).
#
# The draft I/O stages are ported from the same reference
# (`inference/model.py`: DSparkBlock.forward_embed / forward_head).
"""DSpark speculative-decoding drafters.

``DSpark`` names the speculative-decoding *algorithm*: a parallel block draft
over captured target hidden states, refined by a low-rank Markov head and
scheduled by a confidence head. Every ``decoding_type: DSpark`` drafter is built
here, in one of two flavours that differ only in how the draft is delivered:

* **embedded** — the draft weights ship inside the DeepSeek-V4-Pro *target*
  checkpoint under the ``mtp.*`` namespace and reuse the V4 decoder block, so the
  draft inherits the target's EPLB layer namespace and fp8/NVFP4 quantization.
  Most of this module is this flavour.
* **standalone** — the drafter ships as its own checkpoint and shares nothing
  with the target but the vocabulary and the captured hidden states. Its block
  decode is DFlash's, so :class:`GQADSparkForCausalLM` subclasses
  ``DFlashForCausalLM`` and adds the Markov head, the confidence head and the
  shift_label convention. See "Standalone DSpark drafters" near the bottom.

The dependency runs one way, ``modeling_dspark -> modeling_dflash``: DFlash is
DSpark minus those three heads, and :mod:`modeling_dflash` must not name a DSpark
class or the edge would become a cycle.

Four parts live here:

1. **Draft backbone** — ``n_mtp_layers`` (3 for V4-Pro) full DeepSeek-V4 blocks
   (MLA attention + MoE + manifold Hyper-Connections), plus:

     - **stage 0**: ``main_proj`` (Linear, fp8) + ``main_norm`` (RMSNorm) —
       projects the concatenation of captured target-layer hidden states
       ([58,59,60]) into the draft's cross-attention context (``main_x``);
       replaces vanilla-MTP's enorm/hnorm + e_proj/h_proj single-hidden mixing.
     - **last stage**: ``norm`` + ``markov_head`` + ``confidence_head`` + flat
       ``hc_head`` — the block-draft output head. The heads themselves are shared
       with the standalone path and live in :mod:`modeling_speculative`.

2. **Captured-context attention primitives** — the dense sliding-window MLA the
   draft block attends with (``get_dspark_topk_idxs`` / ``dspark_sparse_attn``
   and the rotary helpers). Hardware-agnostic and unit-testable in isolation.

3. **Block draft I/O** — ``build_draft_input_ids`` (the
   ``[bonus_token, noise, ...]`` block input) and ``dspark_propose`` (Markov
   refinement + static confidence truncation).

4. **Standalone DSpark drafters** — :class:`GQADSparkForCausalLM`, plus the
   ``_build_dspark_draft`` dispatch that picks between the two flavours on
   deployment form alone.

The per-stage *backbone* forward (block attention whose K/V derive from
``main_x``, + MoE + mHC) is brought up and numerically validated against the real
fp8 weights separately; ``forward_embed`` (capture) and ``forward_head`` (block
draft) are the reference-faithful, unit-validated I/O stages.
"""

import copy
import json
import math
import os
import re
from contextlib import nullcontext
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from typing_extensions import NotRequired, TypedDict

from tensorrt_llm.functional import PositionEmbeddingType, RopeEmbeddingUtils
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.quantization.utils.fp8_block_scales import block_scale_values

from ..._utils import get_sm_version, is_blackwell_datacenter, is_sm_100f
from ...models.modeling_utils import QuantConfig
from ..attention.attention import Attention
from ..attention.backends.interface import PositionalEmbeddingParams, RopeParams
from ..attention.kernels.dspark import write_dspark_context
from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, IS_CUTLASS_DSL_RUBIN_AVAILABLE
from ..distributed import AllReduce, AllReduceFusionOp, AllReduceParams, allgather
from ..flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from ..model_config import ModelConfig, MoESelection
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding, LMHead
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import Linear, TensorParallelMode
from ..modules.mhc.hyper_connection import HCHead
from ..modules.mhc.mhc_lowm import (
    MoeCombinePlane,
    MoeSharedAdd,
    MoeUnfinalized,
    defer_ob_projection,
    mhc_allreduce_post_collapse_norm,
    mhc_post_update,
    mhc_split_enabled,
    ob_boundary_enabled,
)
from ..modules.multi_stream_utils import private_stream
from ..modules.mxfp8_draft_head import quantize_mxfp8_rows
from ..modules.rms_norm import RMSNorm
from ..pyexecutor.config_utils import MINIMAX_DSPARK_DRAFT_ARCH, is_mla_dspark_drafter
from ..speculative.dspark_ring_metadata import dspark_ring_metadata
from ..speculative.interface import SpeculativeDecodingMode
from ..speculative.spec_tail_kernels import DraftBlockPlacement
from ..speculative.vocab_parallel import markov_chain_logits
from ..utils import (
    AuxStreamType,
    decode_stream_priority,
    mxfp8_scale_infer_shape,
    swizzle_sf,
    unswizzle_sf,
)
from .modeling_deepseekv4 import (
    DeepseekV4DecoderLayer,
    DeepseekV4MoE,
    DeepseekV4WeightLoader,
    _get_deepseek_v4_routed_moe_scale_name,
    _maybe_view_deepseek_v4_routed_moe_tensor,
    _normalize_deepseek_v4_nvfp4_mixed_precision_config,
    _rename_deepseek_v4_attn_subkey,
    _rename_deepseek_v4_ffn_subkey,
    fuse_megamoe_shared_experts,
)
from .modeling_dflash import TRTLLM_GEN_LSE_LN2, DFlashForCausalLM, resolve_dspark_head_config
from .modeling_speculative import (
    DSparkConfidenceHead,
    SpecDecOneEngineForCausalLM,
    VanillaMarkov,
    _draft_moe_selection,
    _mxfp4_run_quant_config,
    build_markov_head,
    markov_prev_embeddings,
)
from .modeling_utils import (
    DecoderModel,
    DecoderModelForCausalLM,
    register_auto_model,
    register_draft_model,
)

if TYPE_CHECKING:
    from ..speculative.dspark_markov_logits import MarkovTable
    from ..speculative.group_sharded_draft_head import GroupShardedDraftHead
    from .dspark_stage0_table import Stage0Table, Stage0Weights

_DSPARK_LINEAR_BACKEND_ENV = "TRTLLM_DSPARK_LINEAR_BACKEND"

if IS_CUTLASS_DSL_AVAILABLE:
    from ..attention.kernels.blackwell.dspark import tp_argmax
    from ..attention.kernels.blackwell.dspark.generation_prepare import dspark_draft_block_inputs
    from ..custom_ops.dspark_attention_custom_op import (
        fused_dsv4_dspark_attention,
        is_dsv4_dspark_attention_config_supported,
        is_fused_dsv4_dspark_attention_supported,
    )
    from ..custom_ops.dspark_rmsnorm_rope_custom_op import (
        _get_dspark_arch_str,
        cute_dsl_dspark_backfill,
        cute_dsl_dspark_concat_fp8_quant,
        cute_dsl_dspark_paged_backfill,
        cute_dsl_dspark_rmsnorm_fp8_quant,
        cute_dsl_dspark_rmsnorm_rope,
        cute_dsl_dspark_rmsnorm_rope_cache_write,
        cute_dsl_dspark_rmsnorm_rope_draft_block,
        cute_dsl_dspark_rmsnorm_rope_page_write,
        is_fused_dspark_attention_preparation_supported,
        is_fused_dspark_rmsnorm_rope_supported,
    )

# ----------------------------------------------------------------------------
# Captured-context attention primitives.
# ----------------------------------------------------------------------------


def precompute_dspark_freqs_cis(
    rope_head_dim: int,
    seqlen: int,
    rope_theta: float = 10000.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Plain (non-YaRN) RoPE complex exponentials for the DSpark draft.

    The dense draft attention (``compress_ratio == 0``) disables YaRN and uses the
    base ``rope_theta`` (DeepSpec ``precompute_freqs_cis`` with
    ``original_seq_len == 0``).

    Returns:
        complex64 tensor ``[seqlen, rope_head_dim // 2]``.
    """
    freqs = 1.0 / (
        rope_theta
        ** (torch.arange(0, rope_head_dim, 2, dtype=torch.float32, device=device) / rope_head_dim)
    )
    t = torch.arange(seqlen, dtype=torch.float32, device=device)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_dspark_rotary(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """Apply (or, with ``inverse``, de-apply) rotary embeddings, DeepSpec-style.

    Functional (non-in-place) port of DeepSpec ``apply_rotary_emb``: treats the
    last dim as adjacent (re, im) pairs, rotates by ``freqs_cis`` indexed along the
    sequence axis, and conjugates for the inverse (de-rotation applied to the
    attention output). ``x`` is the rope-dim slice only: ``[b, s, rd]`` (3D) or
    ``[b, s, h, rd]`` (4D), with ``freqs_cis`` of shape ``[s, rd // 2]``.
    """
    orig_dtype = x.dtype
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if xc.ndim == 3:
        fc = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:
        fc = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    out = torch.view_as_real(xc * fc).flatten(-2)
    return out.to(orig_dtype)


def apply_dspark_rotary_batched(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """Per-row (batched) variant of :func:`apply_dspark_rotary`.

    Identical math, but ``freqs_cis`` carries a leading batch axis so each row of
    ``x`` is rotated by its own per-request phases (the generation draft runs each
    request at a different absolute ``start_pos``). ``x`` is the rope-dim slice
    only: ``[G, s, rd]`` (3D) or ``[G, s, h, rd]`` (4D), with ``freqs_cis`` of shape
    ``[G, s, rd // 2]``.
    """
    orig_dtype = x.dtype
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    g, s, half = freqs_cis.shape
    if xc.ndim == 3:
        fc = freqs_cis.view(g, s, half)
    else:
        fc = freqs_cis.view(g, s, 1, half)
    out = torch.view_as_real(xc * fc).flatten(-2)
    return out.to(orig_dtype)


@lru_cache(maxsize=64)
def _topk_matrix(window_size: int, block_size: int, start_pos: int) -> torch.Tensor:
    # [min(window, start_pos+1)] context positions in the rolling KV window,
    # followed by [block_size] positions for the current block's own K/V (which
    # the caller appends to the window at offset ``window_size``).
    ctx = torch.arange(min(window_size, start_pos + 1))
    blk = window_size + torch.arange(block_size)
    return torch.cat([ctx, blk]).int()


def get_dspark_topk_idxs(
    window_size: int,
    bsz: int,
    block_size: int,
    start_pos: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Per-query attended-position indices for the DSpark draft block.

    Mirrors DeepSpec ``get_dspark_topk_idxs``: every one of the ``block_size``
    query positions attends to the same set — the ``min(window_size, start_pos+1)``
    most-recent context positions in the rolling KV window, then the
    ``block_size`` positions of the current block (stored at offset
    ``window_size`` in the concatenated KV). Note this is *non-causal* within the
    block (every position sees every block position), matching the reference.

    Args:
        window_size: sliding-window length of the captured-context KV cache.
        bsz: batch size.
        block_size: number of draft positions per request.
        start_pos: absolute decode position (must be > 0); bounds the context.
        device: device for the returned index tensor.

    Returns:
        int32 tensor ``[bsz, block_size, topk]`` with
        ``topk = min(window_size, start_pos+1) + block_size``.
    """
    assert start_pos > 0, "DSpark draft attention runs at generation (start_pos > 0)"
    matrix = _topk_matrix(int(window_size), int(block_size), int(start_pos)).to(device)
    return matrix.view(1, 1, -1).expand(bsz, block_size, -1).contiguous()


def get_dspark_topk_idxs_batched(
    window_size: int,
    block_size: int,
    start_pos: torch.Tensor,
    valid_len: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sync-free, fixed-size (CUDA-graph-safe) batched ``get_dspark_topk_idxs``.

    Unlike the scalar :func:`get_dspark_topk_idxs` (whose ``topk`` width
    ``min(window_size, start_pos+1) + block_size`` depends on the host int
    ``start_pos``), this always returns the **fixed** width ``window_size +
    block_size`` and masks the unfilled context slots with ``-1``. The masked
    slots are excluded by :func:`dspark_sparse_attn` exactly as if they were
    absent while the shape remains CUDA-graph safe.

    Every query attends to the actually written circular-window suffix, followed
    by the current-block positions. Without ``valid_len`` this preserves the
    legacy ``start_pos``-only behavior.

    Args:
        window_size: sliding-window length of the captured-context KV cache.
        block_size: number of draft positions per request.
        start_pos: ``[G]`` int tensor of per-request absolute decode positions.
        valid_len: optional ``[G]`` count of actually written rolling-window
            entries. When omitted, preserve the legacy ``start_pos`` mask.

    Returns:
        int32 tensor ``[G, block_size, window_size + block_size]``.
    """
    device = start_pos.device
    g = start_pos.shape[0]
    ctx_cols = torch.arange(window_size, device=device)  # [win]
    if valid_len is None:
        valid = ctx_cols.unsqueeze(0) <= start_pos.unsqueeze(1)  # [G, win]
    else:
        # The valid entries are the contiguous logical suffix ending at
        # start_pos, but their physical slots wrap modulo window_size.
        valid_len = valid_len.clamp(min=0, max=window_size)
        age = torch.remainder(start_pos.unsqueeze(1) - ctx_cols.unsqueeze(0), window_size)
        valid = age < valid_len.unsqueeze(1)
    ctx_idx = torch.where(
        valid, ctx_cols.unsqueeze(0).expand(g, -1), torch.full_like(valid, -1, dtype=torch.long)
    )
    blk_idx = window_size + torch.arange(block_size, device=device)  # [block]
    blk_idx = blk_idx.unsqueeze(0).expand(g, -1)  # [G, block]
    row = torch.cat([ctx_idx, blk_idx], dim=1).to(torch.int32)  # [G, win+block]
    return row.unsqueeze(1).expand(g, block_size, -1).contiguous()


def dspark_sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Index-gathered multi-query attention with an attention sink.

    Functional-first port of the DeepSpec ``sparse_attn`` TileLang kernel. For
    each ``(batch, query, head)`` it gathers the ``topk`` KV rows named by
    ``topk_idxs`` (an index of ``-1`` masks that slot), computes a scaled
    dot-product softmax over them, and adds a per-head learnable *sink* logit that
    participates only in the softmax denominator (i.e. an "attend-to-nothing"
    option with a zero value vector). KV is shared across query heads (MQA).

    Args:
        q: ``[b, m, h, d]`` query (``m`` = block_size, ``h`` = heads).
        kv: ``[b, n, d]`` keys/values (shared across heads).
        attn_sink: ``[h]`` per-head sink logits (fp32).
        topk_idxs: ``[b, m, topk]`` int gather indices into ``kv`` (``-1`` masks).
        softmax_scale: scalar applied to the q·k scores (``head_dim ** -0.5``).

    Returns:
        ``[b, m, h, d]`` attention output, in ``q.dtype``.
    """
    b, m, h, d = q.shape
    idx = topk_idxs.long()  # [b, m, topk]
    valid = idx >= 0
    safe = idx.clamp(min=0)

    # Invalid slots read kv[0, :] (via safe.clamp), but masked_fill below
    # zeros their softmax probs, so the einsum nullifies them.
    kv_exp = kv.unsqueeze(1).expand(b, m, kv.shape[1], d)
    gathered = torch.gather(kv_exp, 2, safe.unsqueeze(-1).expand(b, m, safe.shape[-1], d)).float()

    # Scores [b, m, h, topk]; mask invalid slots to -inf before the softmax.
    scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), gathered) * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))

    # Online-softmax max is taken over gathered positions only (the sink is added
    # to the denominator afterwards), matching the kernel's reduce order.
    smax = scores.max(dim=-1, keepdim=True).values  # [b, m, h, 1]
    smax = torch.where(torch.isinf(smax), torch.zeros_like(smax), smax)
    probs = torch.exp(scores - smax)  # masked slots -> exp(-inf) = 0
    sink = torch.exp(attn_sink.to(torch.float32).view(1, 1, h) - smax.squeeze(-1))
    denom = probs.sum(dim=-1) + sink  # [b, m, h]
    out = torch.einsum("bmhk,bmkd->bmhd", probs, gathered) / denom.unsqueeze(-1)
    return out.to(q.dtype)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm matching the DeepSpec reference (fp32 reduce, then * weight)."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (weight.float() * xf).to(dtype)


def _rope_last_dims(
    t: torch.Tensor, rope_head_dim: int, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """Apply RoPE to the last ``rope_head_dim`` dims; pass the rest through."""
    nope = t[..., :-rope_head_dim]
    rope = apply_dspark_rotary(t[..., -rope_head_dim:], freqs_cis, inverse=inverse)
    return torch.cat([nope, rope], dim=-1)


def _rope_last_dims_batched(
    t: torch.Tensor, rope_head_dim: int, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """Apply per-request RoPE to the last dimensions, preserving the non-RoPE prefix."""
    nope = t[..., :-rope_head_dim]
    rope = apply_dspark_rotary_batched(t[..., -rope_head_dim:], freqs_cis, inverse=inverse)
    return torch.cat([nope, rope], dim=-1)


def _mla_rope_into(
    q: torch.Tensor,
    freqs_cis: torch.Tensor,
    out: torch.Tensor,
    num_heads: int,
    rope_head_dim: int,
    out_rope_offset: int,
) -> bool:
    """Rotate q's rope tail into ``out[..., out_rope_offset:]``; False if unavailable.

    Returns a bool rather than raising so the caller keeps the eager path for
    builds without the fused kernel, the same way _rmsnorm_rope_batched does.
    """
    if not (IS_CUTLASS_DSL_AVAILABLE and _get_dspark_arch_str() is not None):
        return False
    freqs_real = torch.view_as_real(freqs_cis).reshape(-1, freqs_cis.shape[-1], 2)
    if not is_fused_dspark_rmsnorm_rope_supported(
        q, None, freqs_real, num_heads, rope_head_dim, q.shape[-1] - rope_head_dim
    ):
        return False
    torch.ops.trtllm.cute_dsl_dspark_rope_into(
        q, freqs_real, out, num_heads, rope_head_dim, out_rope_offset
    )
    return True


# Plain row RMSNorms of at most this many rows take FlashInfer's kernel.
_ROW_RMSNORM_MAX_ROWS = 64


def _rmsnorm_rope_batched(
    t: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    rope_head_dim: int,
    freqs_cis: torch.Tensor,
    *,
    num_heads: int = 1,
    apply_weight: bool = True,
    apply_rmsnorm: bool = True,
    inverse_rope: bool = False,
    norm_dim: Optional[int] = None,
) -> torch.Tensor:
    """Fuse DSpark RMSNorm and last-dimension RoPE when supported.

    ``weight`` may be None when ``apply_weight`` is False -- no path reads it
    then, fused or eager.

    ``norm_dim`` bounds the RMSNorm (and the weight) to a prefix of the row.
    None means the whole row, which is DSpark's own convention. The other
    supported value is ``t.shape[-1] - rope_head_dim``: DeepSeek-style MLA
    normalizes the kv_lora_rank latent and leaves k_pe raw, and then ``weight``
    spans only that latent.
    """
    if (
        IS_FLASHINFER_AVAILABLE
        and rope_head_dim == 0
        and apply_rmsnorm
        and apply_weight
        and norm_dim is None
        and num_heads == 1
        and t.is_cuda
        and t.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and 0 < t.numel() <= _ROW_RMSNORM_MAX_ROWS * t.shape[-1]
    ):
        # A plain row RMSNorm of decode-sized rows (the draft's q_norm): RMSNorm's FlashInfer kernel.
        from ..custom_ops import flashinfer_rmsnorm

        return flashinfer_rmsnorm(t.reshape(-1, t.shape[-1]), weight, eps).view(t.shape)
    if IS_CUTLASS_DSL_AVAILABLE and _get_dspark_arch_str() is not None:
        freqs_real = torch.view_as_real(freqs_cis).reshape(-1, freqs_cis.shape[-1], 2)
        if is_fused_dspark_rmsnorm_rope_supported(
            t, weight, freqs_real, num_heads, rope_head_dim, norm_dim
        ):
            return cute_dsl_dspark_rmsnorm_rope(
                t,
                weight,
                freqs_real,
                num_heads,
                rope_head_dim,
                eps,
                apply_weight,
                apply_rmsnorm,
                inverse_rope,
                norm_dim,
            )

    split_norm = norm_dim is not None and norm_dim != t.shape[-1]
    head, tail = (t[..., :norm_dim], t[..., norm_dim:]) if split_norm else (t, None)
    if apply_rmsnorm:
        if apply_weight:
            head = _rmsnorm(head, weight, eps)
        else:
            head = head * torch.rsqrt(head.square().mean(-1, keepdim=True) + eps)
    elif apply_weight:
        head = (head.float() * weight.float()).to(head.dtype)
    t = head if tail is None else torch.cat([head, tail], dim=-1)
    if rope_head_dim > 0:
        t = _rope_last_dims_batched(t, rope_head_dim, freqs_cis, inverse=inverse_rope)
    return t


class _DSparkAttentionWeights(TypedDict):
    wq_a: torch.Tensor | None
    q_norm_w: torch.Tensor
    wq_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor]
    wkv: torch.Tensor | None
    kv_norm_w: torch.Tensor
    wo_a: torch.Tensor | None
    wo_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor]
    attn_sink: torch.Tensor
    qkv_proj: NotRequired[Callable[[torch.Tensor], torch.Tensor] | None]
    o_a_proj: NotRequired[torch.Tensor | None]
    o_a_scale: NotRequired[torch.Tensor | None]
    o_a_dequant: NotRequired[torch.Tensor | None]
    use_fused_output_projection: NotRequired[bool]
    use_fused_qkv_input_projection: NotRequired[bool]
    use_fused_q_input_projection: NotRequired[bool]


class _DSparkAttentionParams(TypedDict):
    n_heads: int
    head_dim: int
    rope_head_dim: int
    n_groups: int
    o_lora_rank: int
    window_size: int
    eps: float
    softmax_scale: float
    q_b_norm_enabled: NotRequired[bool]


def dspark_attention_forward(
    x: torch.Tensor,
    main_x: torch.Tensor,
    start_pos: int,
    kv_cache: torch.Tensor,
    *,
    wq_a: Optional[torch.Tensor],
    q_norm_w: torch.Tensor,
    wq_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    wkv: Optional[torch.Tensor],
    kv_norm_w: torch.Tensor,
    wo_a: Optional[torch.Tensor],
    wo_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    attn_sink: torch.Tensor,
    n_heads: int,
    head_dim: int,
    rope_head_dim: int,
    n_groups: int,
    o_lora_rank: int,
    window_size: int,
    eps: float,
    softmax_scale: float,
    freqs_cis: torch.Tensor,
    persist: bool = False,
    q_b_norm_enabled: bool = True,
    qkv_proj: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    o_a_proj: Optional[torch.Tensor] = None,
    o_a_scale: Optional[torch.Tensor] = None,
    o_a_dequant: Optional[torch.Tensor] = None,
    use_fused_output_projection: Optional[bool] = None,
    use_fused_qkv_input_projection: bool = False,
    use_fused_q_input_projection: bool = False,
    projection_gemm=None,
) -> torch.Tensor:
    """Captured-context DSpark draft attention (generation path, ``start_pos > 0``).

    Functional port of DeepSpec ``DSparkAttention.forward`` for the dense
    (``compress_ratio == 0``) draft: low-rank Q (``wq_a`` -> ``q_norm`` -> ``wq_b``)
    with a per-head RMS + RoPE, MQA K/V from ``wkv`` (shared across heads), keys
    gathered from a rolling captured-context window (``kv_cache``, into which the
    projected ``main_x`` context is written at ``start_pos % window_size``) plus the
    block's own positions, attention-sink softmax, inverse-RoPE on the output, and a
    grouped low-rank O projection (``wo_a`` einsum + ``wo_b``).

    Projections accept tensor weights or loaded projection modules. Activations
    and weights are BF16 unless stated otherwise.

    Args:
        x: ``[b, block, dim]`` block layer input.
        main_x: ``[b, 1, dim]`` projected captured context.
        start_pos: absolute decode position (> 0); the context K/V row is written
            at ``start_pos % window_size``.
        kv_cache: ``[b, window_size, head_dim]`` rolling captured-context window.
            Cloned before the write unless ``persist`` is set.
        wq_a: ``[q_lora_rank, dim]`` Q down-projection; may be None when
            ``qkv_proj`` is given.
        q_norm_w: ``[q_lora_rank]`` RMSNorm weight of the Q latent.
        wq_b: ``[n_heads * head_dim, q_lora_rank]`` Q up-projection weight, or a
            callable that applies it.
        wkv: ``[head_dim, dim]`` MQA K/V projection shared by all heads; may be
            None when ``qkv_proj`` is given.
        kv_norm_w: ``[head_dim]`` RMSNorm weight of K/V.
        wo_a: ``[n_groups * o_lora_rank, n_heads * head_dim // n_groups]`` raw
            grouped O down-projection; may be None when ``o_a_proj`` is given.
        wo_b: ``[dim, n_groups * o_lora_rank]`` O up-projection weight, or a
            callable that applies it.
        attn_sink: ``[n_heads]`` FP32 per-head sink logits.
        n_heads: number of query heads.
        head_dim: query/key/value head dimension (the MQA latent dimension).
        rope_head_dim: number of trailing head dimensions that RoPE rotates.
        n_groups: number of O-projection groups.
        o_lora_rank: per-group rank of the O down-projection.
        window_size: number of rows in the rolling context window.
        eps: RMSNorm epsilon.
        softmax_scale: attention logit scale.
        freqs_cis: ``[maxlen, rope_head_dim // 2]`` complex plain-RoPE table;
            must satisfy ``maxlen > start_pos + block``.
        persist: write the context K/V row into ``kv_cache`` in place, for a
            worker-owned window that carries across decode steps.
        q_b_norm_enabled: apply the per-head RMS normalization after ``wq_b``.
        qkv_proj: fused ``wq_a`` + ``wkv`` projection whose output is
            ``[..., q_lora_rank + head_dim]``; replaces ``wq_a`` and ``wkv``.
        o_a_proj: ``[n_groups, o_lora_rank, n_heads * head_dim // n_groups]``
            grouped O down-projection, BF16 or FP8 E4M3; replaces ``wo_a``.
        o_a_scale: FP32 block scales of an FP8 ``o_a_proj``.
        o_a_dequant: optional dequantized ``o_a_proj`` passed to the FP8 grouped
            BMM.
        use_fused_output_projection: run the fused FP8 output projection with an
            FP8 ``o_a_proj``; None decides from the weight shapes.
        use_fused_qkv_input_projection: quantize the ``qkv_proj`` input to FP8 in
            one fused producer.
        use_fused_q_input_projection: produce the FP8 ``wq_b`` input with the
            fused RMSNorm + FP8 quantization kernel.

    Returns:
        ``[b, block, dim]`` attention output (residual stream contribution).
    """
    assert start_pos > 0, "DSpark draft attention runs at generation (start_pos > 0)"
    b, block, _ = x.shape
    rd = rope_head_dim
    # Host-int slices run off the end of the table silently, unlike the batched
    # path's gathers: a short blk_freqs drops RoPE from the block tail and shows
    # up only as lower acceptance. Fail loudly instead.
    assert start_pos + block < freqs_cis.shape[0], (
        f"DSpark RoPE table holds {freqs_cis.shape[0]} entries, short of the "
        f"{start_pos + block + 1} the block at start_pos {start_pos} needs"
    )
    main_freqs = freqs_cis[start_pos : start_pos + 1]
    blk_freqs = freqs_cis[start_pos + 1 : start_pos + 1 + block]

    q_latent, block_kv_input, main_kv_input = _qkv_projections(
        x,
        main_x,
        wq_a=wq_a,
        wkv=wkv,
        q_norm_w=q_norm_w,
        qkv_proj=qkv_proj,
        use_fused_fp8_input=use_fused_qkv_input_projection,
    )

    # Captured-context K/V from main_x (MQA, shared across heads).
    main_kv = _rmsnorm(main_kv_input, kv_norm_w, eps)  # [b, 1, head_dim]
    main_kv = _rope_last_dims(main_kv, rd, main_freqs)

    # Query: low-rank + per-head RMS + RoPE.
    q = _q_projection(
        q_latent, q_norm_w, eps, wq_b, use_fused_q_input_projection, projection_gemm=projection_gemm
    ).unflatten(-1, (n_heads, head_dim))
    # Per-head RMS in the query dtype (matches the reference inline normalization,
    # which is NOT the fp32 RMSNorm path).
    if q_b_norm_enabled:
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
    q = _rope_last_dims(q, rd, blk_freqs)

    # Block K/V.
    kv = _rmsnorm(block_kv_input, kv_norm_w, eps)  # [b, block, head_dim]
    kv = _rope_last_dims(kv, rd, blk_freqs)

    # Write the context K/V into the rolling window, then attend over
    # [window context | block] with the sink. ``persist=True`` writes through
    # to the caller's buffer (cross-step decode, worker-owned window); the
    # default clones so single-shot callers (golden / unit tests) stay pure.
    cache = kv_cache if persist else kv_cache.clone()
    cache[:, start_pos % window_size] = main_kv.squeeze(1)
    kv_full = torch.cat([cache, kv], dim=1)  # [b, window + block, head_dim]
    topk = get_dspark_topk_idxs(window_size, b, block, start_pos, device=x.device)
    o = dspark_sparse_attn(q, kv_full, attn_sink, topk, softmax_scale)  # [b, block, h, head_dim]
    o = _rope_last_dims(o, rd, blk_freqs, inverse=True)

    # Grouped low-rank O projection.
    return _output_projection(
        o,
        wo_a=wo_a,
        wo_b=wo_b,
        n_groups=n_groups,
        o_lora_rank=o_lora_rank,
        o_a_proj=o_a_proj,
        o_a_scale=o_a_scale,
        o_a_dequant=o_a_dequant,
        use_fused_output_projection=use_fused_output_projection,
        projection_gemm=projection_gemm,
    )


def _dspark_ring_attention_metadata(
    slots: torch.Tensor,
    start_pos: torch.Tensor,
    valid_len: torch.Tensor,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map a rolling window to two aliases of the same physical page.

    The paged kernel reads rows ``[end - 128, end)`` of a ``2 * window_size``
    ring. Both page-table columns alias the request's one ``window_size``-row page
    (the page size must equal the kernel's 128-row window), and ``end`` is shifted
    by ``window_size`` so every window row lands in one of the two aliases and the
    kernel's ``min(128, position)`` bound never truncates ``valid_len``. Capacity
    ``2 * window_size`` keeps the capacity mask from dropping rows.
    """
    if slots.is_cuda:
        return dspark_ring_metadata(slots, start_pos, valid_len, window_size)
    slots_i32 = slots.to(torch.int32)
    return (
        torch.stack((slots_i32, slots_i32), dim=1),
        start_pos.to(torch.int64).remainder(window_size) + window_size + 1,
        valid_len.to(torch.int64),
        torch.full_like(start_pos, 2 * window_size, dtype=torch.int64),
    )


def _prepare_dspark_attention_rope(
    start_pos: torch.Tensor, block_size: int, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the ``(main, draft block)`` RoPE phases shared by all draft stages of a forward."""
    main_freqs = freqs_cis[start_pos].unsqueeze(1)
    block_pos = start_pos.unsqueeze(1) + 1 + torch.arange(block_size, device=start_pos.device)
    return main_freqs, freqs_cis[block_pos]


def dspark_attention_forward_batched(
    x: torch.Tensor,
    main_x: torch.Tensor,
    start_pos: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    valid_len: torch.Tensor | None = None,
    *,
    wq_a: Optional[torch.Tensor],
    q_norm_w: torch.Tensor,
    wq_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor] | None,
    wkv: Optional[torch.Tensor],
    kv_norm_w: torch.Tensor,
    wo_a: Optional[torch.Tensor],
    wo_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    attn_sink: torch.Tensor,
    n_heads: int,
    head_dim: int,
    rope_head_dim: int,
    n_groups: int,
    o_lora_rank: int,
    window_size: int,
    eps: float,
    softmax_scale: float,
    freqs_cis: torch.Tensor,
    persist: bool = False,
    q_b_norm_enabled: bool = True,
    rope_metadata: tuple[torch.Tensor, torch.Tensor] | None = None,
    qkv_proj: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    o_a_proj: Optional[torch.Tensor] = None,
    o_a_scale: Optional[torch.Tensor] = None,
    o_a_dequant: Optional[torch.Tensor] = None,
    use_fused_output_projection: Optional[bool] = None,
    use_fused_qkv_input_projection: bool = False,
    use_fused_q_input_projection: bool = False,
    ring_attention_metadata: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    block_tables: Optional[torch.Tensor] = None,
    capacities: Optional[torch.Tensor] = None,
    mxfp8: "DSparkMXFP8Projections | None" = None,
    projection_gemm=None,
) -> torch.Tensor:
    """Batched, CUDA-graph-safe captured-context DSpark draft attention.

    This path belongs to the embedded DeepSeek-V4-Pro draft. Standalone DSpark
    drafters (including Kimi-K3-DSpark) use the DFlash paged-KV decode instead.

    Without ``mxfp8``, numerically identical, per request, to :func:`dspark_attention_forward`, but
    free of host syncs and data-dependent shapes so it can be captured into a CUDA
    graph (the one-engine drafter runs inside the target's graph). The differences
    from the scalar path are purely mechanical:

    * ``start_pos`` is a ``[G]`` int tensor (one absolute decode position per gen
      request) instead of a python int; RoPE phases are *gathered* per request from
      the fixed ``freqs_cis`` table rather than sliced.
    * the rolling-window context K/V is written/read through the ``slots`` index
      into a shared ``kv_cache`` (``persist=True`` writes through to the caller's
      worker-owned buffer; otherwise a clone is used), instead of mutating a
      per-request cache in place.
    * the fused CuTe DSL kernel attends the ``valid_len`` written window rows plus
      the block; other GPUs and shapes take the PyTorch reference
      (:func:`dspark_sparse_attn` over :func:`get_dspark_topk_idxs_batched`).

    Args:
        x: ``[G, block, dim]`` block layer input (per gen request).
        main_x: ``[G, 1, hidden]`` projected captured context.
        start_pos: ``[G]`` int tensor of absolute decode positions (> 0).
        kv_cache: ``[N, window_size, head_dim]`` rolling captured-context windows
            (``N`` rows indexed by ``slots``), or ``[N, page_size, head_dim]``
            managed pages addressed by ``block_tables``.
        slots: ``[G]`` int tensor mapping each request to its ``kv_cache`` row.
        valid_len: ``[G]`` count of actually written context entries;
            masks holes left when absolute positions are bootstrapped without
            receiving the corresponding DSpark rolling-window state.
        freqs_cis: ``[maxlen, rope_head_dim // 2]`` precomputed plain-RoPE table;
            must satisfy ``maxlen > start_pos.max() + block_size``.
        block_tables: Optional ``[G, max_blocks]`` logical-to-physical page indices.
        capacities: Logical token capacity of each request's managed pages.
        mxfp8: MXFP8 operands of the same projections. Their GEMMs then run in MXFP8 with
            activations quantized per 32 elements and ``wq_a``/``wq_b`` are unused; the output
            projections fall back to BF16 ``wo_a``/``wo_b`` when the grouped GEMM declines (a
            capture before its compile) or the rows exceed ``mxfp8.positions``.

    Returns:
        ``[G, block, dim]`` attention output (residual stream contribution).
    """
    g, block, _ = x.shape
    if block_tables is not None and (capacities is None or valid_len is None):
        raise ValueError("Paged DSpark attention requires capacities and valid lengths")
    if block_tables is None and kv_cache.shape[1] != window_size:
        raise ValueError(
            f"kv_cache window extent {kv_cache.shape[1]} does not match window_size {window_size}"
        )
    if g == 0:
        return x
    rd = rope_head_dim
    # The model shares these live gathers across stages; direct callers build them here.
    if rope_metadata is None:
        rope_metadata = _prepare_dspark_attention_rope(start_pos, block, freqs_cis)
    main_freqs, blk_freqs = rope_metadata

    # ``persist=True`` writes through to the worker-owned rolling window;
    # single-shot callers keep the original functional clone behavior.
    write_target = kv_cache if persist else kv_cache.clone()
    main_rope_freqs = torch.view_as_real(main_freqs).reshape(-1, rd // 2, 2).contiguous()
    inverse_rope_freqs = torch.view_as_real(blk_freqs).contiguous()
    block_rope_freqs = inverse_rope_freqs.reshape(-1, rd // 2, 2)

    # The K/V half (the wkv projections, the cache write and the draft-block RMSNorm/RoPE) runs
    # on a side stream next to the query path and joins before attention; CPU inputs run inline.
    on_gpu = x.is_cuda
    main = torch.cuda.current_stream() if on_gpu else None
    side = private_stream(x.device.index, "dspark_attn_kv") if on_gpu else None
    rows = g * block
    if mxfp8 is not None:
        from ..attention.backends.sparse.csa2.projection import mxfp8_quantize_rows, rms_norm_mxfp8

        if side is None:
            raise ValueError("DSpark MXFP8 attention requires CUDA tensors")
        x_act = mxfp8_quantize_rows(x.reshape(rows, -1))
        side.wait_stream(main)
        with torch.cuda.stream(side):
            # Keep the two GEMM outputs live until dispatch so their RMSNorm/RoPE
            # kernels store directly into attention's physical inputs.
            main_act = mxfp8_quantize_rows(main_x.reshape(g, -1))
            main_kv_input = _mxfp8_gemm(main_act, mxfp8.wkv).view(g, 1, -1)
            block_kv_input = _mxfp8_gemm(x_act, mxfp8.wkv).view(g, block, -1)
        for tensor in x_act:
            tensor.record_stream(side)
        _, *q_act = rms_norm_mxfp8(_mxfp8_gemm(x_act, mxfp8.wq_a), q_norm_w, eps, normalized=False)
        q = _mxfp8_gemm(q_act, mxfp8.wq_b).view(g, block, n_heads, head_dim)
    else:
        if qkv_proj is None:
            if side is not None:
                side.wait_stream(main)
            with torch.cuda.stream(side) if on_gpu else nullcontext():
                # Keep these GEMM outputs live for the RMSNorm/RoPE kernels.
                main_kv_input = F.linear(main_x, wkv)
                block_kv_input = F.linear(x, wkv)
            q_latent = F.linear(x, wq_a)
        else:
            # One fused q_a + wkv projection; the K/V half reads its output.
            q_latent, block_kv_input, main_kv_input = _qkv_projections(
                x,
                main_x,
                wq_a=wq_a,
                wkv=wkv,
                q_norm_w=q_norm_w,
                qkv_proj=qkv_proj,
                use_fused_fp8_input=use_fused_qkv_input_projection,
            )
            if side is not None:
                side.wait_stream(main)

        q = _q_projection(
            q_latent,
            q_norm_w,
            eps,
            wq_b,
            use_fused_q_input_projection,
            batched_freqs_cis=blk_freqs,
            projection_gemm=projection_gemm,
        ).unflatten(-1, (n_heads, head_dim))  # [G, block, h, head_dim]
    # Without the per-head norm only the RoPE tails change: rotate them in place (the same
    # kernel arithmetic) instead of copying all of q.
    if q_b_norm_enabled or not _mla_rope_into(q, blk_freqs, q, n_heads, rd, head_dim - rd):
        q = _rmsnorm_rope_batched(
            q,
            None,
            eps,
            rd,
            blk_freqs,
            num_heads=n_heads,
            apply_weight=False,
            apply_rmsnorm=q_b_norm_enabled,
        )

    # The fused kernel requires explicit physical-window validity.
    paged_attention = (
        {} if block_tables is None else dict(block_tables=block_tables, window_size=window_size)
    )
    paged_write = (
        {} if block_tables is None else dict(block_tables=block_tables, capacities=capacities)
    )
    fused = (
        valid_len is not None
        and IS_CUTLASS_DSL_AVAILABLE
        and is_fused_dsv4_dspark_attention_supported(
            q, write_target, valid_len, attn_sink, inverse_rope_freqs, **paged_attention
        )
        and is_fused_dspark_attention_preparation_supported(
            main_kv_input,
            block_kv_input,
            kv_norm_w,
            main_rope_freqs,
            block_rope_freqs,
            write_target,
            slots,
            start_pos,
            **paged_write,
        )
    )
    if fused:
        if block_tables is None and ring_attention_metadata is None:
            ring_attention_metadata = _dspark_ring_attention_metadata(
                slots, start_pos, valid_len, window_size
            )
        with torch.cuda.stream(side) if on_gpu else nullcontext():
            # The preparation kernels consume compact rows; fused QKV projections
            # return strided views into the shared projection output.
            if block_tables is None:
                cute_dsl_dspark_rmsnorm_rope_cache_write(
                    main_kv_input.contiguous(),
                    kv_norm_w,
                    main_rope_freqs,
                    write_target,
                    slots,
                    start_pos,
                    eps,
                )
            else:
                cute_dsl_dspark_rmsnorm_rope_page_write(
                    main_kv_input.contiguous(),
                    kv_norm_w,
                    main_rope_freqs,
                    write_target,
                    block_tables,
                    start_pos,
                    capacities,
                    eps,
                )
            draft_block = cute_dsl_dspark_rmsnorm_rope_draft_block(
                block_kv_input.contiguous(),
                kv_norm_w,
                block_rope_freqs,
                eps,
            )
        if on_gpu:
            main.wait_stream(side)
            for tensor in (
                main_x,
                x,
                write_target,
                slots,
                start_pos,
                main_rope_freqs,
                block_rope_freqs,
                main_kv_input,
                block_kv_input,
            ):
                if tensor is not None:
                    tensor.record_stream(side)
            for tensor in (block_tables, capacities):
                if tensor is not None:
                    tensor.record_stream(side)
            draft_block.record_stream(main)
        if block_tables is None:
            tables, positions, valid_lengths, limits = ring_attention_metadata
        else:
            tables, positions, valid_lengths, limits = (
                block_tables,
                start_pos,
                valid_len,
                capacities,
            )
        attention = (
            fused_dsv4_dspark_attention
            if block_tables is None
            else torch.ops.trtllm.fused_dsv4_dspark_attention
        )
        o = attention(
            q,
            draft_block,
            write_target,
            tables,
            positions,
            valid_lengths,
            limits,
            attn_sink,
            inverse_rope_freqs,
            softmax_scale,
        )
    else:
        if on_gpu:
            main.wait_stream(side)
            for tensor in (main_x, x):
                tensor.record_stream(side)
            for tensor in (main_kv_input, block_kv_input):
                tensor.record_stream(main)
        main_kv = _rmsnorm_rope_batched(main_kv_input, kv_norm_w, eps, rd, main_freqs)
        kv = _rmsnorm_rope_batched(block_kv_input, kv_norm_w, eps, rd, blk_freqs)
        if block_tables is None:
            write_target[slots, start_pos % window_size] = main_kv.squeeze(1).to(write_target.dtype)
            kv_full = torch.cat([write_target[slots], kv], dim=1)
            topk = get_dspark_topk_idxs_batched(window_size, block, start_pos, valid_len)
            o = dspark_sparse_attn(q, kv_full, attn_sink, topk, softmax_scale)
        else:
            write_dspark_context(
                main_kv,
                start_pos[:, None],
                torch.ones_like(start_pos[:, None], dtype=torch.bool),
                write_target,
                block_tables.contiguous(),
                capacities.contiguous(),
            )
            positions = (
                start_pos[:, None] - window_size + torch.arange(window_size, device=x.device)
            )
            valid = (positions >= (start_pos - valid_len).clamp_min(0)[:, None]) & (
                positions < capacities[:, None]
            )
            page_size = write_target.shape[1]
            columns = (positions // page_size).clamp(0, block_tables.shape[1] - 1)
            pages = block_tables.gather(1, columns).long()
            valid = valid & (pages >= 0)
            context = write_target[pages.clamp_min(0), positions % page_size]
            context = torch.where(valid[..., None], context, 0)
            kv_full = torch.cat((context, kv), dim=1)
            scores = torch.einsum("bshd,btd->bsht", q.float(), kv_full.float()) * softmax_scale
            mask = torch.cat(
                (valid, torch.ones((g, block), device=x.device, dtype=torch.bool)), dim=1
            )
            scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
            sink = attn_sink.float()[None, None, :, None].expand(g, block, -1, 1)
            probs = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
            o = torch.einsum("bsht,btd->bshd", probs, kv_full.float()).to(q.dtype)
        o = _rmsnorm_rope_batched(
            o,
            None,
            eps,
            rd,
            blk_freqs,
            num_heads=n_heads,
            apply_weight=False,
            apply_rmsnorm=False,
            inverse_rope=True,
        )

    if mxfp8 is not None and rows <= mxfp8.positions.numel():
        from ..attention.backends.sparse.csa2.projection import grouped_output_mxfp8

        # O already carries its inverse RoPE: zero positions on a unit-rotation table make the
        # grouped GEMM's own inverse RoPE the identity. Its epilogue quantizes wo_b's input.
        latent = grouped_output_mxfp8(
            o.reshape(rows, -1),
            mxfp8.positions[:rows],
            mxfp8.unit_rotation,
            *mxfp8.wo_a,
            mxfp8.alpha,
            quantize_output=True,
        )
        if latent is not None:
            return _mxfp8_gemm(latent, mxfp8.wo_b).view(g, block, -1)

    # Grouped low-rank O projection.
    return _output_projection(
        o,
        wo_a=wo_a,
        wo_b=wo_b,
        n_groups=n_groups,
        o_lora_rank=o_lora_rank,
        o_a_proj=o_a_proj,
        o_a_scale=o_a_scale,
        o_a_dequant=o_a_dequant,
        use_fused_output_projection=use_fused_output_projection,
        projection_gemm=projection_gemm,
    )


# Row cap of the small-M kernels the TP path uses (one row per draft position).
_TP_ATTN_ROW_LIMIT = 64


def _draft_early_release(rows: int) -> bool:
    """Whether SM103's five-row TP draft attention (one request's block) releases its O-A launch at its dependency
    wait; the O-A converts its first weight chunks meanwhile and waits before it reads the attention output."""
    return rows == 5 and get_sm_version() == 103 and get_env_enable_pdl()


# The stage-0 token table trades KV-cache capacity for lower batch-one draft latency: on by default on SM107 and for
# a draft that serves one request at a time, off elsewhere; "1" / "0" override it.
_STAGE0_TABLE_ENV = "TRTLLM_DSPARK_STAGE0_TABLE"


def _stage0_table_enabled(serves_batch_one_only: bool) -> bool:
    """`TRTLLM_DSPARK_STAGE0_TABLE`, read at load; unset: SM107 or a batch-one-only draft."""
    value = os.environ.get(_STAGE0_TABLE_ENV, "").strip().lower()
    if not value:
        return get_sm_version() == 107 or serves_batch_one_only
    if value in ("1", "true", "on"):
        return True
    if value in ("0", "false", "off"):
        return False
    raise ValueError(f"{_STAGE0_TABLE_ENV} must be a boolean, got {value!r}")


def _ue8m0_row_scales(scale: torch.Tensor, rows: int, block: int) -> Optional[torch.Tensor]:
    """Square ``block``x``block`` UE8M0 checkpoint scales as exact per-row 1x32 exponents, or None
    when an FP32 scale is not a positive normal power of two."""
    if scale.dtype in (torch.float8_e8m0fnu, torch.uint8):
        exponents = scale.view(torch.uint8)
    else:
        bits = scale.float().view(torch.int32)
        # A power of two keeps only the FP32 exponent field, which has the UE8M0 bias.
        exponents = bits >> 23
        if not bool(torch.all(((bits & 0x7FFFFF) == 0) & (exponents > 0) & (exponents < 255))):
            return None
        exponents = exponents.to(torch.uint8)
    return exponents.repeat_interleave(block, 0)[:rows].repeat_interleave(block // 32, 1)


def _mxfp8_weight(
    weight: torch.Tensor, scale: torch.Tensor, block: int
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """A checkpoint E4M3 weight and its ``block``x``block`` UE8M0 scales as the MXFP8 GEMM's
    operand: the same values with exact 1x32 scales in the tensor-core swizzled layout. None when
    the scales are not exact powers of two."""
    rows = _ue8m0_row_scales(scale, weight.shape[0], block)
    if rows is None:
        return None
    return weight.contiguous(), torch.ops.trtllm.block_scale_interleave(rows.contiguous())


def _mxfp8_gemm(act: tuple, weight: tuple) -> torch.Tensor:
    """BF16 ``act @ weight.T`` of MXFP8 operands on the engine's tuned, rank-agreed MXFP8 GEMM."""
    from ..custom_ops.torch_custom_ops import mxfp8_gemm_autotuned

    return mxfp8_gemm_autotuned(act[0], act[1], weight[0], weight[1], torch.bfloat16)


class DSparkMXFP8Projections(NamedTuple):
    """A draft stage's attention projections as MXFP8 GEMM operands: E4M3, swizzled UE8M0 scales."""

    wq_a: tuple[torch.Tensor, torch.Tensor]
    wkv: tuple[torch.Tensor, torch.Tensor]
    wq_b: tuple[torch.Tensor, torch.Tensor]
    wo_a: tuple[torch.Tensor, torch.Tensor]  # [groups, rank, depth] E4M3, per-group scales
    wo_b: tuple[torch.Tensor, torch.Tensor]
    alpha: torch.Tensor  # FP32 1.0, the grouped GEMM's output scale
    positions: torch.Tensor  # int32 zeros, one per row
    unit_rotation: torch.Tensor  # FP32 [1, rope_dim]: cos 1, sin 0


def dspark_mxfp8_projections(
    attn: nn.Module,
    wo_a: tuple[torch.Tensor, torch.Tensor],
    block: int,
    n_groups: int,
    o_lora_rank: int,
    rope_head_dim: int,
    max_rows: int,
) -> Optional[DSparkMXFP8Projections]:
    """One stage's MXFP8 operands for up to ``max_rows`` rows: the native projections of its CSA2
    module ``attn``, and ``wo_a`` from its checkpoint pair, which the module holds requantized.
    None when ``wo_a``'s scales are not exact powers of two."""
    weight, scale = wo_a
    wo_a_rows = _ue8m0_row_scales(scale, weight.shape[0], block)
    if wo_a_rows is None:
        return None
    grouped_scale = torch.stack(
        [
            torch.ops.trtllm.block_scale_interleave(group.contiguous()).reshape(-1)
            for group in wo_a_rows.view(n_groups, o_lora_rank, -1)
        ]
    )
    device, half = weight.device, rope_head_dim // 2
    return DSparkMXFP8Projections(
        wq_a=(attn.wq_a.weight, attn.wq_a.weight_scale),
        wkv=(attn.wkv.weight, attn.wkv.weight_scale),
        wq_b=(attn.wq_b.weight, attn.wq_b.weight_scale),
        wo_a=(weight.view(n_groups, o_lora_rank, -1).contiguous(), grouped_scale),
        wo_b=(attn.o_b_proj.weight, attn.o_b_proj.weight_scale),
        alpha=attn._fp8_alpha,
        positions=torch.zeros(max_rows, dtype=torch.int32, device=device),
        unit_rotation=torch.cat(
            (
                torch.ones(half, device=device, dtype=torch.float32),
                torch.zeros(half, device=device, dtype=torch.float32),
            )
        ).view(1, -1),
    )


class DSparkTPAttentionStep(NamedTuple):
    """Per-forward inputs of ``dspark_attention_forward_tp`` shared by all draft stages."""

    main_rope_freqs: torch.Tensor  # [G, rope_dim // 2, 2] fp32 phases of each request's frame
    block_freqs: torch.Tensor  # [G, block, rope_dim // 2] complex draft-row phases
    positions: torch.Tensor  # [G * block] int32 row index into ``rope_table``
    rope_table: torch.Tensor  # [G * block, 2, rope_dim // 2] fp32 (cos, sin) per draft row
    inverse_rope_freqs: torch.Tensor  # [G, block, rope_dim // 2, 2] fp32
    block_rope_freqs: torch.Tensor  # [G * block, rope_dim // 2, 2] fp32 view of the above


# SM107 attention-DP draft rows up to which the MoE pair is added inside the post update; targets may raise it at load.
_PAIR_POST_MAX_ROWS = 448


def _moe_finalizes_in_boundary(mlp: nn.Module) -> bool:
    experts = getattr(mlp, "experts", None)
    backend = getattr(experts, "backend", experts)
    return (
        is_sm_100f()
        and getattr(mlp, "shared_experts", None) is not None
        and backend is not None
        and backend.supports_unfinalized_output()
    )


class _DraftLamport(NamedTuple):
    """The attention-TP draft MoE's Lamport FC2 buffer (``draft_cute_mx.draft_lamport_buffer``, shared by the stages)
    and the target of the plain launch that ends its shared expert's stream (``_draft_lamport_setup``)."""

    rows: torch.Tensor
    fence: torch.Tensor


def _draft_lamport_setup(stages) -> Optional[_DraftLamport]:
    """At load on SM107 attention TP: the draft MoE's Lamport FC2 state where every stage's MoE-finalize boundary
    polls the rows (that rsar form is compiled now), else None."""
    from ..kernels.blackwell.mhc import rsar
    from ..moe.fused_moe.trtllm_gen.draft_cute_mx import draft_lamport_buffer
    from ..moe.fused_moe.trtllm_gen.trtllm_w4a8_mxfp4_mxfp8 import TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl

    if get_sm_version() != 107:
        return None
    groups = []
    for stage in stages:
        allreduce = stage._mhc_fused_allreduce()
        leaf = getattr(getattr(stage.mlp, "experts", None), "backend", None)
        if not (
            allreduce is not None
            and allreduce.mnnvl
            and isinstance(leaf, TrtllmTrtllmGenW4a8Mxfp4Mxfp8Impl)
            and leaf.input_requirement.routing_scales_dtype == torch.bfloat16
            and rsar.rsar_fits(allreduce.nranks, leaf.hidden_size, leaf.routing_method.top_k)
        ):
            return None
        groups.append((allreduce.nranks, leaf))
    for nranks, leaf in groups:
        rsar.prime(nranks, leaf.routing_method.top_k, True, get_env_enable_pdl(), fc2_lamport=True)
    leaf = groups[0][1]
    dev = leaf.w2_weight.device
    return _DraftLamport(
        draft_lamport_buffer(leaf, dev), torch.zeros(1, dtype=torch.int32, device=dev)
    )


def _draft_moe_cute_partial(
    mlp: nn.Module, x: torch.Tensor, lamport: Optional[_DraftLamport] = None
) -> Optional[MoeUnfinalized]:
    """The attention-TP draft stage's MoE of ``x`` as the ``MoeUnfinalized`` its next all-reduce finalizes, routed on
    SM107's fused router and CuTe MXFP8 x MXFP4 pair; None where the plan declines (the caller runs ``mlp``)."""
    from ..modules.multi_stream_utils import maybe_execute_in_parallel
    from ..moe.fused_moe.configurable_moe import ConfigurableMoE
    from ..moe.fused_moe.trtllm_gen.draft_cute_mx import draft_cute_plan, draft_cute_run
    from ..utils import EventType

    experts = mlp.experts
    if (
        not isinstance(experts, ConfigurableMoE)
        or mlp.use_dp
        or mlp._per_layer_dynamic_eplb_enabled
        or experts.comm is not None
        or experts.enable_dwdp
        or experts.apply_router_weight_on_input
        or experts.unfinalized_combine_fn is not None
        # the perfect router (ENABLE_PERFECT_ROUTER, read at the module's init) replaces the routing this path skips
        or experts._enable_perfect_router
        or experts._enable_perfect_router_expert_ids
        or torch.compiler.is_compiling()
        or x.dim() != 2
        or x.shape[0] == 0
    ):
        return None
    plan = draft_cute_plan(experts.backend, x, mlp.gate)
    if plan is None:
        return None

    def shared():
        out = mlp.shared_output(x)
        if lamport is not None:
            # The boundary polls this fill, so the shared row is complete when it starts.
            lamport.fence.zero_()
        return out

    (fc2, scales, perm), shared_out = maybe_execute_in_parallel(
        lambda: draft_cute_run(plan, x, None if lamport is None else lamport.rows),
        shared,
        mlp.event_dict[EventType.Main],
        mlp.event_dict[EventType.MoeShared],
        mlp.aux_stream,
    )
    rows, hidden = x.shape
    return MoeUnfinalized(
        shared=shared_out.reshape(rows, hidden),
        fc2=fc2,
        scales=scales.view(rows, -1),
        perm=perm.view(rows, -1),
        lamport=lamport is not None,
    )


class DSparkDeferredMoe(NamedTuple):
    """Draft MoE output and post-mapping gates for the next boundary.

    TP carries a partial sum or expert rows for all-reduce. Attention DP
    carries a dense local result or borrowed expert rows for a split entry.
    """

    x: torch.Tensor | MoeUnfinalized | MoeSharedAdd | MoeCombinePlane
    post_mix: torch.Tensor  # the stage's FFN-boundary post gates
    comb_mix: torch.Tensor  # the stage's FFN-boundary comb mix
    coeff_event: Optional[torch.cuda.Event]  # set when the two above are computed on a side stream
    allreduce: object | None  # None for a local attention-DP boundary


def _dspark_tp_qkv(
    x: torch.Tensor, qkv: tuple[torch.Tensor, torch.Tensor, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q_a, kv)`` of the attention-TP draft's rows ``x [rows, hidden]``: the fused
    ``[wq_a; wkv]`` small-M GEMM (``qkv``: fused weight, linear UE8M0 scales, query rank)."""
    from ..modules.low_m_gemm import lowm_tiles, mxfp8_lowm_linear

    weight, scale, q_rank = qkv
    return mxfp8_lowm_linear(
        x, weight, scale, split_n=q_rank, n_tiles=lowm_tiles(weight.shape[0], x.shape[0])
    )


def _dspark_tp_query_input(
    q_a: torch.Tensor, q_norm_w: torch.Tensor, eps: float, block_freqs: torch.Tensor
) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, float]]]:
    """``wq_b``'s input rows and ``rms_norm`` argument for the query latent ``q_a [G*block, rank]``
    (``block_freqs [G, block, R / 2]``): the SM100 family normalizes inside the Q-B GEMM, others first."""
    if is_sm_100f(get_sm_version()):
        return q_a, (q_norm_w, eps)
    g, block = block_freqs.shape[:2]
    normalized = _rmsnorm_rope_batched(q_a.view(g, block, -1), q_norm_w, eps, 0, block_freqs)
    return normalized.reshape(q_a.shape), None


def _dspark_tp_query(
    q_a: torch.Tensor,
    q_norm_w: torch.Tensor,
    eps: float,
    wq_b_weight: torch.Tensor,
    wq_b_scale: torch.Tensor,
    block_freqs: torch.Tensor,
    rope: Optional[tuple[torch.Tensor, torch.Tensor, int]] = None,
) -> torch.Tensor:
    """The attention-TP draft's BF16 query rows ``wq_b(rmsnorm(q_a))`` with ``mxfp8_lowm_linear``'s
    ``rope`` epilogue; the stage-0 token table builds and checks its entries with the same calls."""
    from ..modules.low_m_gemm import lowm_tiles, mxfp8_lowm_linear

    q_in, rms_norm = _dspark_tp_query_input(q_a, q_norm_w, eps, block_freqs)
    return mxfp8_lowm_linear(
        q_in,
        wq_b_weight,
        wq_b_scale,
        rope=rope,
        rms_norm=rms_norm,
        n_tiles=lowm_tiles(wq_b_weight.shape[0], q_a.shape[0]),
    )


def _tp_draft_block(
    kv: torch.Tensor, kv_norm_w: torch.Tensor, freqs: torch.Tensor, eps: float
) -> torch.Tensor:
    """``cute_dsl_dspark_rmsnorm_rope_draft_block(kv, kv_norm_w, freqs, eps)``; on SM107 the NVRTC kernel where it takes
    the shapes (``rmsnorm_rope_fused_sm107``; draft-only: the sum of squares in another order)."""
    from ..attention.kernels.blackwell.dspark.rmsnorm_rope_fused_sm107 import (
        dspark_draft_block_sm107,
    )

    out = dspark_draft_block_sm107(kv, kv_norm_w, freqs, eps)
    if out is not None:
        return out
    return cute_dsl_dspark_rmsnorm_rope_draft_block(kv, kv_norm_w, freqs, eps)


def dspark_attention_forward_tp(
    x: Optional[torch.Tensor],
    main_x: Optional[torch.Tensor],
    start_pos: torch.Tensor,
    kv_window: torch.Tensor,
    slots: torch.Tensor,
    valid_len: torch.Tensor,
    step: DSparkTPAttentionStep,
    *,
    attn: nn.Module,
    qkv: tuple[torch.Tensor, torch.Tensor, int],
    wo_a_scale: torch.Tensor,
    wkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    eps: float,
    softmax_scale: float,
    ring_attention_metadata: Optional[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    block_tables: Optional[torch.Tensor] = None,
    capacities: Optional[torch.Tensor] = None,
    main_kv_written: bool = False,
    stage0: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ob_allreduce=None,
) -> torch.Tensor:
    """Captured-context draft attention on this rank's head shard; returns the TP partial sum.

    ``ob_allreduce``: the boundary that all-reduces this partial; where it takes this ``wo_b``
    (``defer_ob_projection``), the result is the deferred projection (an ``ObUnprojected``) instead.

    Same math as :func:`dspark_attention_forward_batched` for the V4.1 draft (no per-head query
    norm), on the draft stage's CSA2 attention module ``attn``, whose tensor-parallel native FP8
    weights the checkpoint loader already prepared: ``[wq_a; wkv]`` (``qkv``: fused weight,
    linear UE8M0 scales, query rank) in one small-M GEMM (replicated), ``wq_b`` with the query
    norm on its input (SM100/SM103) and the query RoPE in its epilogue (this rank's heads), the
    fused window attention over this rank's heads, the grouped ``wo_a`` and the row-parallel
    ``wo_b``. The caller reduces the returned ``[G, block, hidden]`` partial across the TP group.
    ``block_tables`` and ``capacities`` describe managed pages. For a rolling window,
    ``ring_attention_metadata`` maps the window to the same paged operator.
    ``stage0`` supplies precomputed ``(q, draft_block)`` in place of projecting ``x``.
    When ``main_kv_written`` is true, the caller has already synchronized the history write.
    """
    from ..modules.low_m_gemm import (
        fp8_grouped_lowm,
        lowm_tiles,
        mxfp8_linear_scale,
        mxfp8_lowm_linear,
    )

    g, block, _ = step.inverse_rope_freqs.shape[:3]
    rows = g * block
    main = torch.cuda.current_stream()
    # The K/V path (main-KV frame and draft-block K/V) runs on a side stream next to the query path.
    side = private_stream(kv_window.device.index, "dspark_attn_kv")
    side_inputs: tuple[torch.Tensor, ...] = ()
    if block_tables is not None and capacities is None:
        raise ValueError("Paged TP attention requires request capacities")
    if not main_kv_written:
        assert main_x is not None
        side.wait_stream(main)
        with torch.cuda.stream(side):
            projected_main_kv = F.linear(main_x, wkv)
            if block_tables is None:
                cute_dsl_dspark_rmsnorm_rope_cache_write(
                    projected_main_kv,
                    kv_norm_w,
                    step.main_rope_freqs,
                    kv_window,
                    slots,
                    start_pos,
                    eps,
                )
                side_inputs = (main_x, slots, start_pos, step.main_rope_freqs)
            else:
                assert capacities is not None
                cute_dsl_dspark_rmsnorm_rope_page_write(
                    projected_main_kv,
                    kv_norm_w,
                    step.main_rope_freqs,
                    kv_window,
                    block_tables,
                    start_pos,
                    capacities,
                    eps,
                )
                side_inputs = (main_x, block_tables, start_pos, capacities, step.main_rope_freqs)
    head_dim = attn.qk_head_dim
    if stage0 is not None:
        q, draft_block = stage0
    else:
        assert x is not None
        q_a, kv = _dspark_tp_qkv(x.reshape(rows, x.shape[-1]), qkv)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            draft_block = _tp_draft_block(
                kv.view(g, block, -1), kv_norm_w, step.block_rope_freqs, eps
            )
        side_inputs += (kv, step.block_rope_freqs)
        q = _dspark_tp_query(
            q_a,
            q_norm_w,
            eps,
            attn.wq_b.weight,
            mxfp8_linear_scale(attn.wq_b),
            step.block_freqs,
            rope=(step.positions, step.rope_table, head_dim),
        )
    if side_inputs:
        main.wait_stream(side)
        for tensor in side_inputs:
            tensor.record_stream(side)
    if stage0 is None:
        draft_block.record_stream(main)

    if block_tables is None:
        if ring_attention_metadata is None:
            ring_attention_metadata = _dspark_ring_attention_metadata(
                slots, start_pos, valid_len, kv_window.shape[1]
            )
        block_tables, positions, valid_lengths, capacities = ring_attention_metadata
    else:
        positions, valid_lengths = start_pos, valid_len
    early = _draft_early_release(rows)
    o = fused_dsv4_dspark_attention(
        q.view(g, block, attn.num_heads_tp, head_dim),
        draft_block,
        kv_window,
        block_tables,
        positions,
        valid_lengths,
        capacities,
        attn.attn_sink,
        step.inverse_rope_freqs,
        softmax_scale,
        pdl=True,
        early_release=early,
    )
    groups, o_rank, group_k = attn.o_a_proj.shape
    o_flat = o.view(rows, groups * group_k)
    # the engine's tile count for the small-M launches, as the query projections take it (the same bits)
    o_tiles = lowm_tiles(groups * o_rank, rows, o_rank)
    if groups == 1 and wo_a_scale.dtype == torch.uint8:
        # one group is a plain projection: the batch-1 decode O-A kernel (`sm107_ll`) on SM107 at 5 or 6 rows
        o_lora = mxfp8_lowm_linear(
            o_flat,
            attn.o_a_proj.view(o_rank, group_k),
            wo_a_scale,
            n_tiles=o_tiles,
            sm107_ll=True,
        )
    else:
        o_lora = fp8_grouped_lowm(
            o_flat,
            attn.o_a_proj.view(groups * o_rank, group_k),
            wo_a_scale,
            o_rank,
            n_tiles=o_tiles,
            early_oa=early and groups == 1 and (o_rank, group_k, o_tiles) == (1024, 4096, 2),
        )
    if ob_allreduce is not None and ob_boundary_enabled(rows):
        # the boundary's launch runs this wo_b with the low-M GEMM's bits, then reduces and finishes
        deferred = defer_ob_projection(
            o_lora, attn.o_b_proj.weight, mxfp8_linear_scale(attn.o_b_proj)
        )
        if deferred is not None:
            logger.info_once(
                f"DSpark draft: wo_b ({rows} rows, K {o_lora.shape[1]}) inside its "
                f"{ob_allreduce.nranks}-rank all-reduce boundary",
                key=f"dspark_tp_ob_boundary_{rows}",
            )
            return deferred
    out = mxfp8_lowm_linear(
        o_lora,
        attn.o_b_proj.weight,
        mxfp8_linear_scale(attn.o_b_proj),
        n_tiles=lowm_tiles(attn.o_b_proj.weight.shape[0], rows),
    )
    return out.view(g, block, -1)


# ----------------------------------------------------------------------------
# Block draft I/O.
# ----------------------------------------------------------------------------


def build_draft_input_ids(
    bonus_token_ids: torch.Tensor, *, block_size: int, noise_token_id: int
) -> torch.Tensor:
    """``[batch] -> [batch, block_size]`` = ``[bonus, noise, noise, ...]``.

    The first position is the verified bonus token (the target's last accepted
    token); the rest are the DSpark noise/mask token (id 128799 for V4-Pro).
    """
    batch = bonus_token_ids.shape[0]
    out = bonus_token_ids.new_full((batch, block_size), int(noise_token_id))
    out[:, 0] = bonus_token_ids
    return out


def dspark_propose(
    base_logits: torch.Tensor,
    *,
    bonus_token_ids: torch.Tensor,
    block_hidden: torch.Tensor,
    markov_head: Optional[nn.Module],
    confidence_head: Optional[nn.Module],
    block_size: int,
    temperature: float = 0.0,
    return_confidence: bool = False,
    return_logits: bool = False,
    confidence_hidden: Optional[torch.Tensor] = None,
) -> tuple:
    """Produce DSpark draft tokens for one block (functional-first, static length).

    Always proposes the full block: confidence scoring does not shorten the
    parallel draft pass. The verification scheduler consumes the scores and
    decides how many draft tokens are worth sending to the target.

    Args:
        base_logits: ``[batch, block_size, vocab]`` from the backbone + lm_head.
        bonus_token_ids: ``[batch]`` the token preceding the first draft position.
        block_hidden: ``[batch, block_size, hidden]`` proposal-head hidden.
        confidence_hidden: Optional separate pre-normalization confidence input.
            Defaults to ``block_hidden`` for callers without a separate input.
        markov_head / confidence_head: the validated DSpark heads (may be None).
        return_confidence: Compute fixed-shape per-position confidence logits.
            This is a run-constant flag so CUDA-graph execution cannot diverge.
    Returns:
        draft_tokens: ``[batch, block_size]`` sampled tokens (full block; callers
            keep the tensor fixed-width for CUDA-graph safety).
        confidence: ``[batch, block_size]`` fp32 raw confidence logits, or None
            when scoring is disabled. Apply the confidence head's STS
            calibration before computing prefix survival.
    """
    # ``draft_logits`` are the per-position distributions the draft token is drawn
    # from (markov-corrected when a head is present, else the raw base logits).
    # Surfaced under ``return_logits`` for rejection sampling.
    draft_logits = base_logits
    if markov_head is not None:
        draft_tokens, corrected = markov_head.sample_block_tokens(
            base_logits,
            first_prev_token_ids=bonus_token_ids,
            hidden_states=block_hidden,
            temperature=temperature,
        )
        draft_logits = corrected
    else:
        from .modeling_speculative import greedy_or_sample

        draft_tokens = greedy_or_sample(base_logits, temperature)

    # Branch-free, fixed-shape confidence scoring keeps the full draft path
    # CUDA-graph capturable.
    confidence = None
    if return_confidence and confidence_head is not None:
        scoring_hidden = block_hidden if confidence_hidden is None else confidence_hidden
        # prev token at position k is [bonus, draft_0, ..., draft_{k-1}]
        prev_ids = torch.cat([bonus_token_ids.unsqueeze(1), draft_tokens[:, :-1]], dim=1)
        prev_emb = (
            markov_head.get_prev_embeddings(prev_ids)
            if (markov_head is not None and confidence_head.with_markov)
            else None
        )
        confidence = (
            confidence_head(scoring_hidden, prev_embeddings=prev_emb)
            if prev_emb is not None
            else confidence_head(scoring_hidden)
        )
    if return_logits:
        return draft_tokens, confidence, draft_logits
    return draft_tokens, confidence


_MAX_EXACT_FLOAT_ID = 1 << 24
# Draft rows per rank up to which splitting the draft head over the attention-DP group pays off.
_GROUP_DRAFT_HEAD_MAX_ROWS = 192
# The head GEMV's row limit (``mxfp8_draft_head.MAX_ROWS``); the W8A8 MXFP8 GEMM runs above it.
_HEAD_STREAM_MAX_ROWS = 16


def _vocab_split(head: LMHead) -> tuple[int, int]:
    """``(rank, ranks)`` over which ``head``'s vocabulary rows are divided.

    Only a column-parallel head divides them. Attention DP builds the shared head
    without a tensor-parallel mode, so every rank holds the whole vocabulary even
    when its mapping spans the DP group (as with ``enable_lm_head_tp_in_adp``).
    """
    if head.tp_mode == TensorParallelMode.COLUMN:
        return head.tp_rank, head.tp_size
    return 0, 1


def is_full_vocab_head(head: LMHead, markov: VanillaMarkov) -> bool:
    """Whether the gathered ``head`` logits span exactly the VanillaMarkov vocabulary."""
    if type(head) is not LMHead or type(markov) is not VanillaMarkov:
        return False
    return head.num_embeddings == markov.vocab_size and (
        head.tp_size == 1
        or (head.tp_mode is None and head.out_features == head.num_embeddings)
        or (
            head.tp_mode == TensorParallelMode.COLUMN
            and head.gather_output
            and not head.mapping.enable_attention_dp
        )
    )


class CompactTPArgmax:
    """Cache BF16 Markov projection weights without changing fallback parameters.

    ``mxfp8_head_copy=False`` reads the BF16 head as stored, with no MXFP8 copy."""

    def __init__(self, mxfp8_head_copy: bool = True) -> None:
        self._mxfp8_head_copy = mxfp8_head_copy
        self._warmed_shapes: set[tuple] = set()
        self._weight_key: tuple | None = None
        self._w1: torch.Tensor | None = None
        self._w2: torch.Tensor | None = None
        # Dedicated Lamport workspace of the fused Markov chain (``dspark_markov_chain``), set
        # by the draft model at load time for vocabulary-sharded heads; None keeps the loop.
        self.markov_workspace = None
        # The TEP16 layout's 16-rank workspace over both replicas (``dspark_markov_chain.MarkovReplicas``), set next
        # to it at load time; None keeps the replica's.
        self.markov_replicas = None
        # Draft-only MXFP8 copy of this rank's head shard, the source of the base logits on
        # SM100/SM103: (head-weight key, E4M3 values, UE8M0 scales in the swizzled
        # layout of the tensor-core GEMM).
        self._head_fp8: tuple | None = None
        # The copy's linear-layout UE8M0 scales for a vocabulary-sharded head's GEMV, else None.
        self._head_fp8_linear_scales: torch.Tensor | None = None
        # Attention-DP group's vocabulary-split head (``GroupShardedDraftHead``), else None.
        self.group: GroupShardedDraftHead | None = None
        # ``[B, K + 1]`` int32 ``[bonus, tokens]`` of the last ``next_tokens`` fused chain, or None.
        self.next_new_tokens: torch.Tensor | None = None
        # Instance-owned key workspace for fused K=1 add-base argmax (isolated from other streams).
        self._argmax_keys: torch.Tensor | None = None
        self._retired_argmax_keys: list[torch.Tensor] = []
        # A target's one-launch Markov position for an unsharded head (W2 GEMM, base add and local candidates), set at
        # load time by ``set_markov_position_op``; None keeps the loop's F.linear + local_candidates.
        self.w2_argmax = None
        # A target's persistent Markov block (``takes(base, w2, w1, bonus)`` and the call: int64 tokens [B, K], the
        # loop's ids), handed over at load time (``DSv4DSparkForCausalLM.set_markov_chain_op``); None keeps the loop.
        self.markov_chain = None

    def _ensure_argmax_keys(self, rows: int, device: torch.device) -> torch.Tensor:
        keys = self._argmax_keys
        if keys is None or keys.device != device or keys.numel() < rows:
            prev = keys.numel() if (keys is not None and keys.device == device) else 0
            if keys is not None:
                self._retired_argmax_keys.append(keys)
            cap = max(rows, prev * 2, 1024)
            keys = self._argmax_keys = torch.zeros((cap,), dtype=torch.int64, device=device)
        return keys

    @staticmethod
    def supports_head(head: LMHead) -> bool:
        """The checks of :meth:`try_propose` that depend on ``head`` alone."""
        return (
            head.num_embeddings < _MAX_EXACT_FLOAT_ID
            # The CuTe kernels read 16-byte aligned BF16 rows.
            and head.out_features % 8 == 0
            and not head.has_any_quant
            and head.weight.dtype == torch.bfloat16
        )

    def prepare(self, head: LMHead, markov: VanillaMarkov) -> None:
        """Build the derived weights, the MXFP8 head copy included, ahead of the first draft step."""
        if head.weight.is_cuda and self.supports_head(head):
            with torch.cuda.device(head.weight.device):
                self._prepare_weights(head, markov)
                ranks = _vocab_split(head)[1]
                if ranks > 1 and head.bias is None:
                    # The fused draft head + Markov chain's die-local copy of the shard (over both TEP16 replicas: of
                    # this replica's half), before KV-cache sizing (a no-op where that launch cannot serve).
                    from ..speculative.dspark_markov_chain import (
                        prepare_markov_head,
                        prepare_markov_head_replicas,
                    )

                    if self.markov_replicas is not None:
                        prepare_markov_head_replicas(head.weight, self.markov_replicas)
                    else:
                        prepare_markov_head(head.weight, ranks)

    def prewarm_fused_k1(self, head: LMHead, max_rows: int) -> int:
        """Pre-compile reachable fused K=1 add-base argmax buckets up to ``max_rows`` rows."""
        if max_rows <= 0 or not head.weight.is_cuda or not self.supports_head(head):
            return 0
        rank, ranks = _vocab_split(head)
        del rank
        vocab = head.num_embeddings
        if ranks != 1 or head.bias is not None or head.out_features != vocab:
            return 0
        from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

        if not IS_CUTLASS_DSL_AVAILABLE:
            return 0
        from ..kernels.blackwell.argmax_epilogue import (
            bf16_argmax_bucket_rows,
            bf16_head_argmax_add_base,
            is_bf16_argmax_ready,
            is_mxfp8_argmax_ready,
            mxfp8_argmax_bucket_rows,
            mxfp8_head_argmax_add_base,
            supports_bf16_argmax_head,
            supports_blackwell_fused_argmax,
            supports_mxfp8_argmax_head,
        )

        device = head.weight.device
        if not supports_blackwell_fused_argmax(device):
            return 0
        hidden = head.weight.shape[1]
        compiled = 0
        with torch.cuda.device(device):
            if self._head_fp8 is not None:
                _, values, swizzled = self._head_fp8
                reps = mxfp8_argmax_bucket_rows(max_rows, vocab, add_base=True)
                if not reps:
                    return 0
                key_buf = self._ensure_argmax_keys(max_rows, device)
                for rep_m in reps:
                    if is_mxfp8_argmax_ready(rep_m, vocab, device, add_base=True):
                        continue
                    x_zero = torch.zeros((rep_m, hidden), dtype=torch.bfloat16, device=device)
                    act, act_scale = torch.ops.trtllm.mxfp8_quantize(x_zero, True)
                    if not supports_mxfp8_argmax_head(rep_m, vocab, act.shape[1], act, values):
                        continue
                    bias_zero = torch.zeros((rep_m, vocab), dtype=torch.bfloat16, device=device)
                    mxfp8_head_argmax_add_base(
                        act, act_scale, values, swizzled, bias_zero, valid_n=vocab, keys=key_buf
                    )
                    compiled += 1
            else:
                reps = bf16_argmax_bucket_rows(max_rows, vocab, add_base=True)
                if not reps:
                    return 0
                key_buf = self._ensure_argmax_keys(max_rows, device)
                for rep_m in reps:
                    if is_bf16_argmax_ready(rep_m, vocab, device, add_base=True):
                        continue
                    x_zero = torch.zeros((rep_m, hidden), dtype=torch.bfloat16, device=device)
                    if not supports_bf16_argmax_head(rep_m, vocab, hidden, x_zero, head.weight):
                        continue
                    bias_zero = torch.zeros((rep_m, vocab), dtype=torch.bfloat16, device=device)
                    bf16_head_argmax_add_base(
                        x_zero, head.weight, bias_zero, valid_n=vocab, keys=key_buf
                    )
                    compiled += 1
        return compiled

    def _prepare_weights(self, head: LMHead, markov: VanillaMarkov) -> None:
        from ..custom_ops.torch_custom_ops import IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE

        if (
            self._mxfp8_head_copy
            and IS_FLASHINFER_MXFP8_CUTE_DSL_AVAILABLE
            and get_sm_version() in (100, 103)
            and head.weight.shape[1] % 32 == 0
            and head.bias is None
        ):
            weight = head.weight
            head_key = (
                weight.device,
                weight.data_ptr(),
                None if weight.is_inference() else weight._version,
                tuple(weight.shape),
            )
            if self._head_fp8 is None or self._head_fp8[0] != head_key:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("The FP8 DSpark head must be prepared before capture")
                values, scales = quantize_mxfp8_rows(weight.detach())
                self._head_fp8 = (head_key, values, torch.ops.trtllm.block_scale_interleave(scales))
                self._head_fp8_linear_scales = (
                    scales if _vocab_split(head)[1] > 1 and is_blackwell_datacenter() else None
                )
        w1, w2 = markov.markov_w1.weight, markov.markov_w2.weight
        rank, ranks = _vocab_split(head)
        key = (
            w1.device,
            w1.data_ptr(),
            None if w1.is_inference() else w1._version,
            w2.data_ptr(),
            None if w2.is_inference() else w2._version,
            rank,
            ranks,
            head.out_features,
            head.num_embeddings,
        )
        if key == self._weight_key:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compact DSpark Markov weights must be prepared before capture")
        offset = rank * head.out_features
        end = min(offset + head.out_features, head.num_embeddings)
        self._w1 = w1.detach().to(dtype=torch.bfloat16).contiguous()
        self._w2 = w2[offset:end].detach().to(dtype=torch.bfloat16).contiguous()
        padding = head.out_features - self._w2.shape[0]
        if padding:
            self._w2 = F.pad(self._w2, (0, 0, 0, padding))
        self._weight_key = key

    def try_propose(
        self,
        head: LMHead,
        markov: VanillaMarkov,
        normalized: torch.Tensor,
        bonus_tokens: torch.Tensor,
        *,
        block_size: int,
        temperature: float,
        return_logits: bool,
        all_rank_num_tokens: Optional[List[int]] = None,
        next_tokens: bool = False,
    ) -> torch.Tensor | None:
        """Return global proposal IDs while keeping vocabulary logits local.

        Inputs are BF16 states [B, K, H] and integer anchors [B]. The private
        candidate uses BF16 Markov GEMM output, followed by FP32 addition and
        argmax; original Markov parameters remain available for the full-logit
        fallback. The caller guarantees ``is_full_vocab_head(head, markov)``; other
        unsupported metadata returns None before any GEMM or collective. All TP
        ranks must enter the same statically guarded path; ``all_rank_num_tokens``
        (every attention-DP rank's draft tokens) selects the attention-DP group's split head.
        ``next_tokens``: fused Markov paths also write ``self.next_new_tokens``.
        """
        self.next_new_tokens = None
        supported = (
            not torch.is_grad_enabled()
            and not return_logits
            and temperature <= 0.0
            and normalized.shape[0] > 0
            and normalized.dtype == torch.bfloat16
            and normalized.is_contiguous()
            and self.supports_head(head)
        )
        if not supported:
            return None
        rank, ranks = _vocab_split(head)
        group = self.group
        markov_rank = markov.markov_rank
        if group is not None and not (
            ranks == 1
            and head.bias is None
            and (group.vocab, group.hidden) == (head.num_embeddings, normalized.shape[-1])
            # The group's select kernel copies power-of-two embedding rows.
            and markov_rank > 0
            and markov_rank & (markov_rank - 1) == 0
            and group.supports(normalized.shape[0], normalized.shape[1], all_rank_num_tokens)
        ):
            group = None
        with torch.cuda.device(normalized.device):
            warmup_key = (
                normalized.device,
                tuple(normalized.shape),
                head.out_features,
                head.num_embeddings,
                ranks,
                rank,
                group is not None,
                next_tokens,
            )
            capturing = torch.cuda.is_current_stream_capturing()
            if capturing and warmup_key not in self._warmed_shapes:
                raise RuntimeError(
                    "Compact DSpark TP argmax requires eager warmup for each graph shape"
                )
            self._prepare_weights(head, markov)
            # Without the MXFP8 copy the group head reads the BF16 head as stored.
            if group is not None and (self._head_fp8 is not None or not self._mxfp8_head_copy):
                values, scales = (
                    (head.weight, None) if self._head_fp8 is None else self._head_fp8[1:]
                )
                tokens = group.propose(
                    normalized, bonus_tokens.long().contiguous(), values, scales, self._w1, self._w2
                )
                if not capturing:
                    self._warmed_shapes.add(warmup_key)
                return tokens
            batch = normalized.shape[0]
            local_vocab = head.out_features
            offset = rank * local_vocab
            vocab = head.num_embeddings
            if block_size == 1 and ranks == 1 and head.bias is None and local_vocab == vocab:
                from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

                if IS_CUTLASS_DSL_AVAILABLE:
                    from ..kernels.blackwell.argmax_epilogue import (
                        bf16_head_argmax_add_base,
                        is_bf16_argmax_ready,
                        is_mxfp8_argmax_ready,
                        mxfp8_head_argmax_add_base,
                        supports_bf16_argmax_head,
                        supports_blackwell_fused_argmax,
                        supports_mxfp8_argmax_head,
                    )

                    if supports_blackwell_fused_argmax(normalized.device):
                        x2d = normalized.reshape(batch, normalized.shape[-1])
                        keys_ready = (
                            self._argmax_keys is not None
                            and self._argmax_keys.device == x2d.device
                            and self._argmax_keys.numel() >= batch
                        )
                        if self._head_fp8 is not None:
                            if not capturing or (
                                keys_ready
                                and is_mxfp8_argmax_ready(batch, vocab, x2d.device, add_base=True)
                            ):
                                _, values, swizzled = self._head_fp8
                                if (
                                    x2d.shape[1] % 128 == 0
                                    and values.dtype == torch.float8_e4m3fn
                                    and values.is_contiguous()
                                    and values.data_ptr() % 32 == 0
                                ):
                                    act, act_scale = torch.ops.trtllm.mxfp8_quantize(x2d, True)
                                    if supports_mxfp8_argmax_head(
                                        batch, vocab, act.shape[1], act, values
                                    ):
                                        key_buf = self._ensure_argmax_keys(batch, act.device)
                                        latent = torch.empty(
                                            (batch, markov.markov_rank),
                                            device=act.device,
                                            dtype=torch.bfloat16,
                                        )
                                        tp_argmax.masked_embedding(
                                            bonus_tokens.long(), self._w1, latent
                                        )
                                        bias = F.linear(latent, self._w2)
                                        tokens = mxfp8_head_argmax_add_base(
                                            act,
                                            act_scale,
                                            values,
                                            swizzled,
                                            bias,
                                            valid_n=vocab,
                                            keys=key_buf,
                                        )
                                        if not capturing:
                                            self._warmed_shapes.add(warmup_key)
                                        return tokens.unsqueeze(1)
                        elif supports_bf16_argmax_head(
                            batch, vocab, x2d.shape[1], x2d, head.weight
                        ) and (
                            not capturing
                            or (
                                keys_ready
                                and is_bf16_argmax_ready(batch, vocab, x2d.device, add_base=True)
                            )
                        ):
                            key_buf = self._ensure_argmax_keys(batch, x2d.device)
                            latent = torch.empty(
                                (batch, markov.markov_rank),
                                device=x2d.device,
                                dtype=torch.bfloat16,
                            )
                            tp_argmax.masked_embedding(bonus_tokens.long(), self._w1, latent)
                            bias = F.linear(latent, self._w2)
                            tokens = bf16_head_argmax_add_base(
                                x2d, head.weight, bias, valid_n=vocab, keys=key_buf
                            )
                            if not capturing:
                                self._warmed_shapes.add(warmup_key)
                            return tokens.unsqueeze(1)
            workspace = self.markov_workspace
            if (
                self._head_fp8 is None
                and head.bias is None
                and ranks > 1
                and head.num_embeddings == ranks * head.out_features
                and head.output_dtype in (None, torch.bfloat16)
                and workspace is not None
                and workspace.nranks == ranks
                and workspace.rank == rank
            ):
                from ..speculative.dspark_markov_chain import (
                    markov_head_fused,
                    markov_head_replicas,
                )

                # The BF16 head GEMM and the whole chain in one launch (at TEP16 over this replica's half and all 16
                # ranks); None: not this device or shape, on every rank alike.
                fused = markov_head_replicas(
                    normalized,
                    head.weight,
                    self._w2,
                    self._w1,
                    bonus_tokens,
                    rank * head.out_features,
                    head.num_embeddings,
                    self.markov_replicas,
                    next_tokens=next_tokens,
                )
                if fused is None:
                    fused = markov_head_fused(
                        normalized,
                        head.weight,
                        self._w2,
                        self._w1,
                        bonus_tokens,
                        rank * head.out_features,
                        head.num_embeddings,
                        workspace,
                        next_tokens=next_tokens,
                    )
                if fused is not None:
                    if next_tokens:
                        tokens, self.next_new_tokens = fused
                    else:
                        tokens = fused
                    if not capturing:
                        self._warmed_shapes.add(warmup_key)
                    return tokens
            base = self._fp8_head_logits(head, normalized)
            if base is None and head.bias is None and _plain_bf16_head(head, normalized):
                # The plain BF16 head GEMM on its pinned cuBLASLt algo where one applies (the same logits bits).
                base = _draft_gemm_pinned(normalized, head.weight)
            if base is None:
                # Keep the shared target head's gather_output behavior unchanged.
                base = head.apply_linear(normalized, head.bias)
            # The chain kernels read BF16 logits; a head with an FP32 output dtype is rounded here.
            base = base.to(torch.bfloat16)
            if (
                batch == 1
                and 1 < block_size == base.shape[1]
                and ranks == 1
                and local_vocab == vocab
            ):
                from ..speculative.dspark_markov_chain import try_unsharded_markov_chain

                chain = try_unsharded_markov_chain(
                    base, self._w2, self._w1, bonus_tokens, next_tokens
                )
                if chain is not None:
                    tokens, self.next_new_tokens = chain
                    if not capturing:
                        self._warmed_shapes.add(warmup_key)
                    return tokens
            workspace = self.markov_workspace
            if (
                ranks > 1
                and workspace is not None
                and workspace.nranks == ranks
                and workspace.rank == rank
            ):
                from ..speculative.dspark_markov_chain import (
                    markov_chain_fused,
                    markov_chain_supported,
                )

                if markov_chain_supported(base, self._w2, self._w1, workspace):
                    # All block positions in one launch: GEMV, local argmax and the cross-rank
                    # candidate exchange per position (INT32 [B, K] proposals).
                    tokens = markov_chain_fused(
                        base,
                        self._w2,
                        self._w1,
                        bonus_tokens,
                        offset,
                        vocab,
                        workspace,
                        next_tokens=next_tokens,
                    )
                    if next_tokens:
                        tokens, self.next_new_tokens = tokens
                    if not capturing:
                        self._warmed_shapes.add(warmup_key)
                    return tokens
            # The target's persistent Markov block (``markov_chain``): all positions in one launch, unsharded heads.
            chain = (
                self.markov_chain if ranks == 1 and offset == 0 and local_vocab == vocab else None
            )
            if chain is not None:
                base3 = base.view(batch, block_size, local_vocab) if base.is_contiguous() else None
                bonus64 = bonus_tokens.long()
                if base3 is not None and chain.takes(base3, self._w2, self._w1, bonus64):
                    tokens = chain(base3, self._w2, self._w1, bonus64)
                    if not capturing:
                        self._warmed_shapes.add(warmup_key)
                    return tokens
            parts = -(-local_vocab // tp_argmax.WORDS_PER_PART)
            previous = bonus_tokens.long()
            latent = torch.empty(
                (batch, markov.markov_rank), device=base.device, dtype=torch.bfloat16
            )
            tp_argmax.masked_embedding(previous, self._w1, latent)
            # The target's one-launch position (``w2_argmax``), unsharded heads only: its part count follows the local
            # batch, so sharded ranks with different batches would gather unequal packets.
            w2_argmax = self.w2_argmax if ranks == 1 else None
            if w2_argmax is not None and not w2_argmax.takes(latent, self._w2, base[:, 0]):
                w2_argmax = None
            if w2_argmax is not None:
                parts = w2_argmax.parts(batch, base.device)
            sampled = []
            for step in range(block_size):
                packet = torch.empty((batch, parts, 2), device=base.device, dtype=torch.float32)
                if w2_argmax is not None:
                    w2_argmax(latent, self._w2, base[:, step], offset, vocab, packet)
                else:
                    bias = F.linear(latent, self._w2)
                    tp_argmax.local_candidates(base[:, step], bias, offset, vocab, packet)
                # Rank-major output avoids a post-collective column concatenation.
                gathered = packet if ranks == 1 else allgather(packet, head.mapping, dim=0)
                previous = torch.empty((batch,), device=base.device, dtype=torch.int64)
                # The current-stream GEMM has consumed latent before the next
                # selected embedding overwrites it. The last step only needs IDs.
                tp_argmax.global_argmax(
                    gathered,
                    previous,
                    vocab,
                    embedding_weight=self._w1 if step + 1 < block_size else None,
                    embedding_output=latent if step + 1 < block_size else None,
                )
                sampled.append(previous)
            tokens = torch.stack(sampled, dim=1)
            if not capturing:
                self._warmed_shapes.add(warmup_key)
            return tokens

    def _fp8_head_logits(self, head: LMHead, normalized: torch.Tensor) -> torch.Tensor | None:
        """This rank's base logits ``[B, K, local vocab]`` from the MXFP8 head copy, or None (the
        BF16 head) without a copy.

        On SM100/SM103 a vocabulary shard at decode rows (``_HEAD_STREAM_MAX_ROWS``) streams the
        copy against the BF16 activations (``mxfp8_head_gemv``: exact products, FP32 sums).
        Otherwise the activations are quantized to MXFP8 for the tuned MXFP8 GEMM
        (``mxfp8_gemm_autotuned``), whose tactic the engine's MXFP8 warmup picks once, agrees across
        ranks and keeps in the autotuner cache; every candidate accumulates K in one pass, so the
        logits do not depend on the pick.
        """
        prepared = self._head_fp8
        if prepared is None or head.bias is not None:
            return None
        from ..custom_ops.torch_custom_ops import mxfp8_gemm_autotuned
        from ..modules import mxfp8_draft_head

        _, values, swizzled = prepared
        rows = normalized.numel() // normalized.shape[-1]
        if (
            self._head_fp8_linear_scales is not None
            and rows <= _HEAD_STREAM_MAX_ROWS
            and normalized.shape[-1] % 512 == 0
        ):
            logits = torch.empty(
                (rows, values.shape[0]), dtype=torch.bfloat16, device=normalized.device
            )
            mxfp8_draft_head.mxfp8_head_gemv(
                normalized.reshape(rows, -1),
                values,
                self._head_fp8_linear_scales,
                logits,
                argmax=False,
                use_pdl=get_env_enable_pdl(),
            )
            return logits.view(*normalized.shape[:-1], values.shape[0])
        act, act_scale = torch.ops.trtllm.mxfp8_quantize(
            normalized.reshape(-1, normalized.shape[-1]), True
        )
        logits = mxfp8_gemm_autotuned(act, act_scale, values, swizzled, torch.bfloat16)
        return logits.view(*normalized.shape[:-1], values.shape[0])


# ----------------------------------------------------------------------------
# Draft backbone (``mtp.*`` stages of DeepSeek-V4 blocks).
# ----------------------------------------------------------------------------

# Matches the draft namespace ``mtp.<stage>.<rest>`` in the V4-Pro-DSpark
# checkpoint. Each draft stage is a full DeepSeek-V4 block stored under this
# prefix; the main model's keys (``layers.*``, ``embed.weight``, ``head.weight``,
# top-level ``norm.weight`` / ``hc_head_*``) are loaded by the target model.
_DSPARK_MTP_RE = re.compile(r"^mtp\.(\d+)\.(.+)$")


def _active_moe_load_balancer():
    """The engine-wide ``MoeLoadBalancer``, or None when EPLB is not active.

    Non-None exactly inside ``maybe_create_moe_load_balancer(...)`` when EPLB is
    really enabled for this engine (supported arch, ``moe_ep_size > 1``, no smart
    router, ``moe_load_balancer`` configured) -- i.e. exactly the condition under
    which ``MoE._init_load_balancer`` consumes ``model_config.moe_load_balancer``.
    Gating every DSpark EPLB check on it keeps the non-EPLB path untouched.
    """
    from ..moe.fused_moe.moe_load_balancer import get_moe_load_balancer

    return get_moe_load_balancer()


def _draft_learns_placement() -> bool:
    """Whether the target learns its expert placement in warmup, and the draft stages with it."""
    return getattr(_active_moe_load_balancer(), "warmup_placement", None) is not None


def validate_dspark_eplb_layer_base(model_config, draft_config) -> None:
    """Require the draft's layer namespace to match the target's, under EPLB.

    DSpark stages take ``layer_idx = draft_config.num_hidden_layers + stage_id``
    and register as extra EPLB layers in the *target* engine's balancer, whose
    ``initial_global_assignments`` are keyed by target layer index. If the draft
    checkpoint's config reports a different depth the stages silently land on the
    wrong keys, so fail fast instead. Only enforced when EPLB is active; a
    draft-only checkpoint config remains valid without EPLB.
    """
    if _active_moe_load_balancer() is None:
        return
    target_layers = model_config.pretrained_config.num_hidden_layers
    draft_layers = draft_config.pretrained_config.num_hidden_layers
    if target_layers != draft_layers:
        raise ValueError(
            "DSpark + EPLB requires the draft checkpoint config to report the "
            f"same num_hidden_layers as the target (target={target_layers}, "
            f"draft={draft_layers}). DSpark stage layer indices are derived as "
            "draft num_hidden_layers + stage_id and must line up with the "
            "target layer namespace that initial_global_assignments is keyed by."
        )


def validate_dspark_eplb_stage_layers(model_config, base: int, num_stages: int) -> None:
    """Validate the EPLB config actually covers the DSpark draft stages.

    DSpark registers each stage as an independent EPLB layer at index
    ``base + stage_id`` (``base = num_hidden_layers``). Two failure modes are
    caught here, before any DSpark MoE layer is built, so the user gets one
    actionable error instead of a bare ``KeyError`` from deep inside MoE init:

      1. online EPLB, which DSpark does not support (see below);
      2. an ``initial_global_assignments`` map generated without DSpark enabled,
         which therefore lacks the draft stage indices.
    """
    if _active_moe_load_balancer() is None:
        return
    lb_config = getattr(model_config, "moe_load_balancer", None)
    if lb_config is None:
        return

    draft_layers = list(range(base, base + num_stages))

    # DSpark supports STATIC EPLB only. Online EPLB requires every registered MoE
    # layer to run exactly once per iteration, but the DSpark draft MoE is skipped
    # on iterations with no generation requests anywhere (context-only batches,
    # warmup), and the balancer's CPU worker then spins forever in its untimed
    # waitCpuStage() waiting for a GPU signal that is only emitted from an MoE
    # forward -- a silent deadlock.
    if getattr(lb_config, "layer_updates_per_iter", 0) > 0:
        raise ValueError(
            "DSpark speculative decoding supports static EPLB only, but "
            f"layer_updates_per_iter={lb_config.layer_updates_per_iter} requests "
            "online EPLB. The DSpark draft MoE does not run on iterations without "
            "generation requests (context-only batches, warmup), which deadlocks "
            "the MoE load balancer worker. Set layer_updates_per_iter=0 in the "
            "load balancer config, or disable DSpark."
        )

    assignments = getattr(lb_config, "initial_global_assignments", None)
    if not assignments or _draft_learns_placement():
        # No custom placement, or the draft's own learned one: the default covers every layer.
        return
    missing = [layer_idx for layer_idx in draft_layers if layer_idx not in assignments]
    if missing:
        raise ValueError(
            f"initial_global_assignments is missing DSpark layer(s) {missing}. "
            f"The {num_stages} DSpark draft stages register as additional EPLB "
            f"layers with indices [{base}, {base + num_stages}). Regenerate the "
            "EPLB config from statistics collected with DSpark enabled (see "
            "examples/wide_ep/ep_load_balancer/README.md), or omit "
            "initial_global_assignments to use the auto-generated placement."
        )


def count_dspark_stages(ckpt_dir: str) -> Optional[int]:
    """Count the DSpark draft stages (``mtp.{s}.*``) in a checkpoint index.

    The HF ``config.json`` does not expose ``n_mtp_layers`` (only the reference
    ``inference/config.json`` does), so the authoritative draft stage count is
    the number of distinct ``mtp.<stage>`` prefixes in the weight index. Returns
    ``None`` if the index is missing or has no ``mtp.*`` keys (caller falls back
    to the config-derived default).
    """
    index = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if not os.path.isfile(index):
        return None
    with open(index, encoding="utf-8") as f:
        weight_map = json.load(f).get("weight_map", {})
    stages = {int(m.group(1)) for k in weight_map if (m := _DSPARK_MTP_RE.match(k))}
    return (max(stages) + 1) if stages else None


def _rename_dspark_stage_subkey(rest: str, routed_scale: str) -> str:
    """Map a per-stage checkpoint subkey to the ``DSv4DSparkBlock`` param subkey."""
    if rest == "attn_norm.weight":
        return "input_layernorm.weight"
    if rest == "ffn_norm.weight":
        return "post_attention_layernorm.weight"
    # Flat manifold-Hyper-Connections / draft-head weights are loaded via
    # ``load_flat_hc_weights`` (keyed by the parent module stem), so pass the
    # flat-underscore form through unchanged:
    #   hc_attn_* / hc_ffn_*  -> mHC on every block
    #   hc_head_*             -> HCHead on the last stage
    if rest.startswith(("hc_attn_", "hc_ffn_", "hc_head_")):
        return rest
    # DSpark capture projection (stage 0): fp8 Linear .scale -> .weight_scale_inv.
    if rest == "main_proj.scale":
        return "main_proj.weight_scale_inv"
    if rest.startswith("attn."):
        return f"self_attn.{_rename_deepseek_v4_attn_subkey(rest[len('attn.') :])}"
    if rest.startswith("ffn."):
        return f"mlp.{_rename_deepseek_v4_ffn_subkey(rest[len('ffn.') :], routed_scale)}"
    # main_proj.weight, main_norm.weight, norm.weight, markov_head.*,
    # confidence_head.* map 1:1 onto the DSv4DSparkBlock submodules.
    return rest


def remap_dspark_draft_keys(weights: Dict, num_stages: int) -> Dict:
    """Convert checkpoint ``mtp.{s}.*`` keys to ``mtp_layers.{s}.*`` model keys.

    Only the draft namespace is consumed (stages ``[0, num_stages)``); shared
    ``embed_tokens`` / ``lm_head`` and other top-level keys belong to the target
    model and are skipped here. The routed-expert scale suffix mirrors the V4
    loader: ``weight_scale`` for the packed MXFP4 layout, else ``weight_scale_inv``.
    """
    routed_scale = _get_deepseek_v4_routed_moe_scale_name(weights, "mtp.")
    out: Dict[str, torch.Tensor] = {}
    for k, v in weights.items():
        m = _DSPARK_MTP_RE.match(k)
        if not m:
            continue
        stage = int(m.group(1))
        if stage >= num_stages:
            continue
        sub = _rename_dspark_stage_subkey(m.group(2), routed_scale)
        model_key = f"mtp_layers.{stage}.{sub}"
        v = _maybe_view_deepseek_v4_routed_moe_tensor(model_key, v, routed_scale)
        out[model_key] = v
    return out


# The checkpoint stores
# ``mtp.{s}.attn.wo_a`` as fp8_e4m3 + a UE8M0 128x128 block scale (verified), and
# the reference (`inference/model.py`, ``self.wo_a`` is a bf16 ColumnParallelLinear
# loaded from the fp8 ckpt) uses the DEQUANTIZED bf16 ``wo_a`` (== ``wo_a_fp8 *
# scale`` ~ absmean 0.065). The bf16 captured-context path historically skipped
# this dequant (raw fp8-cast-to-bf16, ~993x too large); the correct behavior is to
# dequantize ``wo_a`` (cos 1.0 vs ``wo_a_fp8 * scale``). Always dequantize now.


class DSv4DSparkBlock(DeepseekV4DecoderLayer):
    """One DSpark draft stage = a DeepSeek-V4 decoder block + DSpark extras.

    ``stage_id`` in ``[0, num_stages)``; only stage 0 owns the capture projection
    and only the last stage owns the draft heads, matching the ``mtp.*`` schema.
    """

    _dspark_attn: _DSparkAttentionWeights
    uses_hc_head = True

    @staticmethod
    def _capture_quant_config(model_config: ModelConfig) -> QuantConfig:
        return model_config.get_quant_config()

    def __init__(
        self,
        model_config,
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        *,
        stage_id: int,
        num_stages: int,
        num_capture_layers: int,
        block_size: int = 0,
    ):
        # The inherited attention uses a draft-local layer index, while the
        # decoder layer keeps its model-level index for weights and captures.
        super().__init__(
            model_config,
            layer_idx,
            aux_stream_dict,
            attention_layer_idx=stage_id,
            disable_post_moe_fusion=True,
        )
        config = model_config.pretrained_config
        spec_cfg = getattr(model_config, "spec_config", None)
        self.stage_id = int(stage_id)
        self.num_stages = int(num_stages)
        # mask_token_id is a user override on the speculative_config; None means
        # fall back to the draft checkpoint's dspark_noise_token_id.
        mask_token_id = getattr(spec_cfg, "mask_token_id", None)
        self.noise_token_id = int(
            mask_token_id
            if mask_token_id is not None
            else getattr(config, "dspark_noise_token_id", config.vocab_size)
        )
        self.markov_rank = int(getattr(config, "dspark_markov_rank", 0))
        self.hc_mult = config.hc_mult
        # markov_head_type is a user override on the speculative_config; None
        # means fall back to the draft checkpoint's dspark_markov_head_type.
        markov_head_type = getattr(spec_cfg, "markov_head_type", None)
        if markov_head_type is None:
            markov_head_type = getattr(config, "dspark_markov_head_type", "vanilla")
        self.markov_head_type = markov_head_type

        # Stage 0: capture projection of the concatenated target-layer hiddens.
        if self.has_capture:
            self.main_proj = Linear(
                config.hidden_size * num_capture_layers,
                config.hidden_size,
                bias=False,
                dtype=config.torch_dtype,
                quant_config=self._capture_quant_config(model_config),
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
            )
            self.main_norm = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )

        # Last stage: the block-draft output heads + mHC head + final norm.
        if self.has_heads:
            self.norm = RMSNorm(
                hidden_size=config.hidden_size,
                eps=config.rms_norm_eps,
                dtype=config.torch_dtype,
            )
            if self.uses_hc_head:
                self.hc_head = HCHead(config.hc_mult, config.hidden_size)
            self.markov_head = build_markov_head(
                markov_head_type=self.markov_head_type,
                vocab_size=config.vocab_size,
                markov_rank=self.markov_rank,
                hidden_size=config.hidden_size,
            )
            self.confidence_head = DSparkConfidenceHead(
                hidden_size=config.hidden_size,
                markov_rank=self.markov_rank,
                # Only concat the Markov prev-token embedding when a Markov head
                # actually exists (build_markov_head returns None for
                # markov_rank <= 0); otherwise dspark_propose passes no
                # prev_embeddings and DSparkConfidenceHead.forward would assert.
                with_markov=self.markov_rank > 0,
                # Sizes the per-position STS calibration table once, up front.
                block_size=int(block_size),
            )

    @property
    def has_capture(self) -> bool:
        return self.stage_id == 0

    @property
    def has_heads(self) -> bool:
        return self.stage_id == self.num_stages - 1


def _runtime_position_cap(model_config, pretrained_config, slack: int = 0) -> int:
    """Fallback RoPE table length: the served length, not the advertised one.

    Both drafter families size a position table from the checkpoint's
    max_position_embeddings. K3 advertises 1,048,576: ~256 MiB per rank as
    complex64, ~768 MiB transient via full-size fp32 cos/sin, while the context
    cache is bounded by the runtime max_seq_len. Only the table length moves;
    YaRN's correction range comes from original_max_position_embeddings.

    Shrinking the table this way is also what made its bound matter: sized from
    max_position_embeddings it could not be indexed past, sized from
    model_config.max_seq_len it can. Hence _runtime_position_ceiling, which
    every drafter prefers over this value whenever a worker has published it.
    """
    runtime = getattr(model_config, "max_seq_len", None)
    return int(runtime or getattr(pretrained_config, "max_position_embeddings", 163840)) + slack


class _PrivateMnnvlAllReduce(nn.Module):
    """``MNNVLAllReduce`` on a multicast workspace of its own.

    The same op and arguments as the template, on triple-buffer flags no other all-reduce advances,
    so it may run concurrently with them. Collective over the TP group.
    """

    def __init__(self, template: nn.Module, rows: int, hidden: int):
        super().__init__()
        from ..distributed.ops import (
            _get_mnnvl_workspace_comm,
            _initialize_allreduce_mnnvl_protocol,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
            use_mnnvl_fabric_handle,
        )

        mapping = template.mapping
        self.dtype = template.dtype
        self.rows = rows
        # The template's sizing: one-shot calls of fewer rows may fill up to the one-shot threshold.
        buffer_bytes = template.max_buffer_size_bytes(rows, hidden)
        buffer_bytes = -(-buffer_bytes // (1 << 20)) * (1 << 20)
        comm = _get_mnnvl_workspace_comm(mapping)
        device = torch.device("cuda", _mnnvl_device_index(mapping))
        workspace, error = None, None
        try:
            handle = _make_mnnvl_mcast_buffer(
                comm, 3 * buffer_bytes, mapping, use_mnnvl_fabric_handle(mapping)
            )
            workspace = {
                "handle": handle,
                "uc_buffer": handle.get_uc_buffer(
                    mapping.tp_rank, (3 * buffer_bytes // 4,), torch.float32, 0
                ),
                "buffer_flags": torch.zeros(9, dtype=torch.uint32, device=device),
                "buffer_size_bytes": buffer_bytes,
                "comm": comm,
            }
        except Exception as e:  # converged below, so no rank waits on a failed peer
            error = e
        if not _mnnvl_workspace_all_succeeded(comm, error is None):
            raise RuntimeError("private MNNVL all-reduce workspace failed on a TP rank") from error
        _initialize_allreduce_mnnvl_protocol(workspace)
        self._workspace = workspace

    def forward(self, input: torch.Tensor, *, all_reduce_params: AllReduceParams):
        from ..distributed.ops import MNNVLAllReduce

        fusion_op = all_reduce_params.fusion_op
        if (
            fusion_op not in MNNVLAllReduce.SUPPORTED_FUSION_OPS
            or input.dtype != self.dtype
            or input.numel() // input.shape[-1] > self.rows
        ):
            raise ValueError("the private MNNVL all-reduce serves its fusion ops, dtype and rows")
        workspace = self._workspace
        outputs = torch.ops.trtllm.mnnvl_fusion_allreduce(
            input.contiguous(),
            all_reduce_params.norm_weight,
            all_reduce_params.residual,
            all_reduce_params.eps,
            workspace["uc_buffer"].view(self.dtype).view(3, -1),
            workspace["buffer_flags"],
            fusion_op != AllReduceFusionOp.NONE,
            all_reduce_params.scale,
            int(fusion_op),
        )
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def _private_allreduce(template: nn.Module, rows: int, hidden: int) -> Optional[nn.Module]:
    """An all-reduce of ``template``'s TP group for up to ``rows`` x ``hidden`` inputs on a
    workspace of its own, or None where none fits.

    One-shot kernels advance flag words in their workspace, so two may only run concurrently on
    different workspaces; neither the autotuner nor NCCL may run on a side stream next to the
    model's collectives (two streams on one NCCL communicator can deadlock across ranks). Where the
    template runs MNNVL: the same MNNVL kernel; otherwise within a node: ONESHOT on an IPC Lamport
    workspace. Collective over the TP group.
    """
    from tensorrt_llm._ipc_utils import can_access_peer

    from ..distributed import AllReduceStrategy
    from ..distributed.allreduce_helper import CustomAllReduceHelper

    mapping = template.mapping
    if (
        mapping.tp_size not in (2, 4, 8)
        or mapping.enable_attention_dp
        or mapping.has_pp()
        or mapping.has_cp()
        or template.symm_mem_allreduce is not None
    ):
        return None
    if template.mnnvl_allreduce is not None:
        try:
            return _PrivateMnnvlAllReduce(template.mnnvl_allreduce, rows, hidden)
        except RuntimeError as e:  # every rank of the group raised
            logger.warning(f"DSpark draft prep fork: no private MNNVL all-reduce ({e})")
            return None
    if (
        template.strategy not in (AllReduceStrategy.AUTO, AllReduceStrategy.ONESHOT)
        or template.workspace is None
        or not can_access_peer(mapping)
    ):
        return None
    allreduce = AllReduce(mapping=mapping, strategy=AllReduceStrategy.ONESHOT)
    buffers, workspace = CustomAllReduceHelper.allocate_allreduce_fusion_workspace(
        mapping, rows * hidden * 4
    )
    allreduce.workspace = workspace
    # Keeps the IPC allocations (and their peer mappings) alive with the module.
    allreduce._private_workspace_buffers = buffers
    return allreduce


# Construction-time FALLBACK only, for direct construction in tests. The
# real bound is _runtime_position_ceiling: the engine raises max_seq_len
# past model_config's and never writes back. DSv4 reaches it via the
# target's position_ids.


def _new_side_stream(avoid: tuple) -> Optional[torch.cuda.Stream]:
    """A CUDA stream no other code uses: a new non-blocking stream (cuda-python), else a pooled torch stream distinct
    from ``avoid`` and the current stream; None when neither is possible. Called at load, never in a capture."""
    dev = torch.cuda.current_device()
    try:
        from cuda.bindings import runtime as _rt
    except ImportError:
        _rt = None
    if _rt is not None:
        err, h = _rt.cudaStreamCreateWithFlags(_rt.cudaStreamNonBlocking)
        if int(err) == 0:
            return torch.cuda.ExternalStream(int(h), device=dev)
    handles = {int(x.cuda_stream) for x in avoid if x is not None} | {
        int(torch.cuda.current_stream().cuda_stream)
    }
    for _ in range(64):
        c = torch.cuda.Stream(device=dev)
        if int(c.cuda_stream) not in handles:
            return c
    logger.warning("DSpark draft: no draft-only CUDA stream; the draft keeps the shared one")
    return None


class DSv4DSparkDraftModel(nn.Module):
    """The ``n_mtp_layers``-stage DSpark draft stacked on a DeepSeek-V4 target.

    Shares ``embed_tokens`` / ``lm_head`` with the target model. ``forward_embed``
    builds the block input from the captured context; the per-stage backbone runs
    the 3 blocks; ``forward_head`` produces the block draft tokens + confidence.
    """

    block_cls = DSv4DSparkBlock
    uses_lagged_pre = False
    checkpoint_fp8_block_size = 128
    # Whether post_load_weights(weights) can bind the loaded FP8 attention Linears.
    supports_fp8_attn_projections = True
    confidence_uses_normalized_hidden = True
    # Set by _prepare_tp_attention once every stage can run dspark_attention_forward_tp.
    _tp_attention_ready = False
    # Set from the target's generation capture plan when the draft is built.
    captures_batch_one_graph = False
    # Set when the draft is built: a batch-one graph and an executor batch of one request.
    serves_batch_one_only = False
    # Set by _prepare_ffn_coeff_stream: the stream of the one-request TP stages' FFN coefficients.
    _draft_ffn_coeff_stream: Optional[torch.cuda.Stream] = None
    # The batch-one Markov bias table (prepare_markov_table).
    _markov_table: "MarkovTable | None" = None
    # Whether the deployment builds that table: the same on every rank, also where it does not fit.
    _markov_table_requested = False
    # Native FP8 copies for the captured-row projections (set by _cache_fp8_prep_weights).
    _backfill_wkv_fp8: Optional[tuple] = None
    _main_proj_shard: Optional[tuple] = None
    # The stacked back-fill wkv and K/V norms (_pack_backfill_wkv_weights), and the Rubin FP8
    # stacked context wkv (_bind_attn_projections).
    _backfill_wkv_weight: Optional[torch.Tensor] = None
    _backfill_kv_norm_weight: Optional[torch.Tensor] = None
    _context_wkv_fp8: Optional[tuple] = None
    # MXFP8 GEMM operands of attention-DP rows (set by _cache_mxfp8_weights).
    _main_proj_mxfp8: Optional[tuple] = None

    def __init__(
        self,
        model_config,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        num_stages: Optional[int] = None,
        block_size: Optional[int] = None,
        draft_moe_selection: Optional[MoESelection] = None,
        mxfp8_head_copy: bool = True,
    ):
        super().__init__()
        config = model_config.pretrained_config
        self.model_config = model_config
        self.config = config
        # The DSpark stage count is NOT the HF ``num_nextn_predict_layers`` (=1).
        # It is ``n_mtp_layers`` (3 for V4-Pro), which lives in the draft
        # sub-checkpoint config (inference/config.json) and is reflected by the
        # ``mtp.{0..n-1}.*`` weight namespace. Resolve it from (in priority):
        # an explicit override, the spec config's ``num_draft_layers``, a
        # pretrained-config ``n_mtp_layers``, else fall back to nextn.
        spec_cfg = getattr(model_config, "spec_config", None)
        self.num_stages = int(
            num_stages
            if num_stages is not None
            else getattr(spec_cfg, "num_draft_layers", None)
            or getattr(config, "n_mtp_layers", None)
            or config.num_nextn_predict_layers
        )
        # Production passes the validated speculative-config value explicitly;
        # direct construction falls back to the checkpoint's trained block size.
        self.block_size = int(
            block_size if block_size is not None else getattr(config, "dspark_block_size", 5)
        )
        # mask_token_id is a user override on the speculative_config; None means
        # fall back to the draft checkpoint's dspark_noise_token_id.
        mask_token_id = getattr(spec_cfg, "mask_token_id", None)
        self.noise_token_id = int(
            mask_token_id
            if mask_token_id is not None
            else getattr(config, "dspark_noise_token_id", config.vocab_size)
        )
        self.hc_mult = config.hc_mult
        target_layer_ids = getattr(config, "dspark_target_layer_ids", [])
        self.num_capture_layers = len(target_layer_ids)
        base = config.num_hidden_layers
        # Each DSpark stage becomes an independent EPLB layer at index base + s.
        # Validate the load-balancer config covers them (and rejects online EPLB)
        # before building any MoE, so a stale config fails with one actionable
        # error instead of a bare KeyError from inside MoE._init_load_balancer.
        validate_dspark_eplb_stage_layers(model_config, base, self.num_stages)
        # Derive a draft-only model_config (a shallow copy so the shared config
        # and the target model are untouched) carrying two draft-specific fixes:
        #
        #  1. compress_ratios SLICE — the draft runs as a separate engine, so the
        #     inherited DeepSeek-V4 block remaps each block's layer_idx to a
        #     draft-local index in [0, num_stages) (the 1-layer-style draft KV
        #     cache). Sparse-attention compress_ratios / RoPE are indexed by that
        #     draft-local id, so they must be the draft slice
        #     (compress_ratios[base : base + num_stages]); otherwise indices
        #     0..n-1 resolve to the first *main* layers' sparse ratios — building
        #     a compressor the DSpark draft lacks and selecting YaRN over the
        #     dense path. For V4-Pro the draft slice is [1, 1, 1] (dense).
        #
        #  2. quant_config_dict EXTENSION — the checkpoint's per-module quant map
        #     only enumerates the base layers, so the draft layers' routed
        #     experts fall back to the global fp8 config and build fp8-shaped
        #     buffers. The draft experts are physically MXFP4 (same as the main
        #     MoE layers), so copy a main MoE layer's experts quant onto the
        #     draft layer keys.
        draft_model_config = self._derive_draft_model_config(
            model_config,
            base,
            self.num_stages,
            draft_moe_selection=draft_moe_selection,
            block_size=self.block_size,
        )
        self.mtp_layers = nn.ModuleList(
            [
                self.block_cls(
                    draft_model_config,
                    base + s,
                    aux_stream_dict,
                    stage_id=s,
                    num_stages=self.num_stages,
                    num_capture_layers=self.num_capture_layers,
                    block_size=self.block_size,
                )
                for s in range(self.num_stages)
            ]
        )
        # Shared with target; wired by the spec wrapper after construction.
        self.embed_tokens: Optional[nn.Module] = None
        self.lm_head: Optional[nn.Module] = None
        self._compact_tp_argmax = CompactTPArgmax(mxfp8_head_copy=mxfp8_head_copy)
        # The attention-TP draft's own side streams for its mHC coefficients and its MoE's shared expert
        # (`_prepare_draft_streams`, at load); None: the streams the target layers share.
        self._draft_coeff_stream: Optional[torch.cuda.Stream] = None
        self._draft_aux_stream: Optional[torch.cuda.Stream] = None
        # The draft MoE's Lamport FC2 state (`_draft_lamport_setup`, at load); None: its FC2 rows are its own.
        self._draft_lamport: Optional[_DraftLamport] = None
        # A target's small-M BF16 projection op for wq_b and the grouped wo_a (``takes`` / call: the stock bits at its
        # rows), handed over at load time (``DSv4DSparkForCausalLM.set_projection_gemm_op``); None: the stock calls.
        self._projection_gemm = None
        # Rows up to which the FFN tail adds the MoE pair inside its post update (``set_pair_post_max_rows``).
        self._pair_post_max_rows = _PAIR_POST_MAX_ROWS

        # Scalar attention params for the captured-context draft attention. These
        # are the dense (compress_ratio == 0) DSparkAttention constants — see the
        # reference ``inference/model.py`` ``Attention.__init__``. ``head_dim`` is
        # the MLA latent (MQA) dim; ``softmax_scale = head_dim ** -0.5``; the dense
        # draft disables YaRN and uses the base ``rope_theta``.
        head_dim = int(getattr(config, "head_dim", config.kv_lora_rank + config.qk_rope_head_dim))
        self._attn_params = _DSparkAttentionParams(
            n_heads=int(config.num_attention_heads),
            head_dim=head_dim,
            softmax_scale=head_dim**-0.5,
            rope_head_dim=int(config.qk_rope_head_dim),
            n_groups=int(config.o_groups),
            o_lora_rank=int(config.o_lora_rank),
            window_size=int(getattr(config, "window_size", 128)),
            eps=float(config.rms_norm_eps),
        )
        self._rope_theta = float(getattr(config, "rope_theta", 10000.0))
        # Fixed-cap plain-RoPE table shared by the eager and CUDA-graph-safe
        # batched paths. It is built once per device and gathered/sliced by the
        # runtime decode positions, so the cache does not grow with sequence
        # length and the batched consuming op's shape remains static.
        # Fallback: _dspark_freqs_table prefers _runtime_position_ceiling.
        self._freqs_cap = _runtime_position_cap(model_config, config, self.block_size + 2)
        self._freqs_table_cache: Dict = {}
        self._context_wkv_fp8 = None
        self._use_bf16_linear = _use_dspark_bf16_linear(
            model_config.mapping, fp8_supported=self.supports_fp8_attn_projections
        )
        self._tp_row_positions: torch.Tensor | None = None
        # The K-slice all-reduce on a workspace of its own, for the forked back-fill projection.
        self.prep_fork_allreduce: nn.Module | None = None
        # The stage-0 token table and whether it passed its check (None: not checked yet).
        self._stage0_table: Stage0Table | None = None
        self._stage0_ready: Optional[bool] = None
        self._stage0_disabled_for_refit = False

    def post_load_weights(self, weights: Optional[Dict] = None) -> None:
        """Transform draft linears and bind the selected attention backend."""
        # DSparkForCausalLM.load_weights supplies the complete raw draft
        # checkpoint before the generic zero-argument post-load walk. Only that
        # explicit draft load owns these derived projections; a target-model
        # reload does not reload the separate draft model.
        # The target honors this decision for matching MegaMoE layouts and combine formats.
        self.megamoe_shared_expert_fusion = fuse_megamoe_shared_experts(self.mtp_layers)
        attn_linear_ids = set()
        if weights is None or self._use_bf16_linear:
            for stage in self.mtp_layers:
                for module in stage.self_attn.modules():
                    if isinstance(module, Linear):
                        attn_linear_ids.add(id(module))

        for module in self.modules():
            if isinstance(module, Linear) and id(module) not in attn_linear_ids:
                module.transform_weights()
        if self.uses_lagged_pre and self._compact_tp_argmax.markov_workspace is None:
            # The fused Markov chain's exchange workspace: an IPC allocation (collective over the
            # TP group), so it happens here, where every rank loads in step.
            from ..speculative.dspark_markov_chain import allocate_markov_workspace

            self._compact_tp_argmax.markov_workspace = allocate_markov_workspace(
                self.model_config.mapping
            )
            # The TEP16 layout's 16-rank workspace over both replicas (collective; None elsewhere).
            from ..speculative.dspark_markov_chain import allocate_markov_replicas

            self._compact_tp_argmax.markov_replicas = allocate_markov_replicas(
                self.model_config.mapping
            )
        if (
            self.uses_lagged_pre
            and self._compact_tp_argmax.group is None
            and get_sm_version() in (100, 103)
        ):
            # The attention-DP group's split head: an IPC allocation (collective over the group).
            from ..speculative.group_sharded_draft_head import GroupShardedDraftHead

            self._compact_tp_argmax.group = GroupShardedDraftHead.create(
                self.model_config.mapping,
                self.config.vocab_size,
                self.config.hidden_size,
                _GROUP_DRAFT_HEAD_MAX_ROWS,
            )
        if self.uses_lagged_pre and not self.model_config.mapping.enable_attention_dp:
            for stage in self.mtp_layers:
                # The deferred MoE boundaries use the stage's all-reduce workspace: resolve it
                # now rather than during graph capture.
                stage._mhc_fused_allreduce()
            if self._draft_lamport is None:
                self._draft_lamport = _draft_lamport_setup(self.mtp_layers)
        self._prepare_tp_attention()
        self._prepare_draft_streams()
        self._prepare_ffn_coeff_stream()
        if weights is None:
            return
        if self._use_bf16_linear:
            self._bind_bf16_attn_projections(weights)
        else:
            self._bind_attn_projections()

    def prepare_markov_table(self) -> None:
        """Build the Markov bias table of a batch-one deployment after load, so that KV-cache
        sizing sees it; a second call rebuilds it in place."""
        # The table spends KV-cache capacity, which only a batch-one deployment can spare.
        if (
            self._stage0_disabled_for_refit
            or not self.uses_lagged_pre
            or not self.serves_batch_one_only
            or self.model_config.mapping.enable_attention_dp
        ):
            return
        head = self.mtp_layers[-1].markov_head
        if type(head) is not VanillaMarkov:
            return
        from ..speculative.dspark_markov_logits import prepare_markov_table

        self._markov_table_requested = True
        self._markov_table = prepare_markov_table(
            head.markov_w1.weight, head.markov_w2.weight, self._markov_table
        )
        if self._markov_table is None:
            logger.warning("[DSpark] Markov table unavailable; computing the biases live.")
        else:
            bias = self._markov_table.bias
            logger.info(
                f"[DSpark] Markov table ready: {tuple(bias.shape)} {bias.dtype}, "
                f"{bias.nbytes / 2**30:.2f} GiB, sample rows checked"
                + (", merged SM103 chain" if self._markov_table.merged else "")
            )

    def prepare_greedy_proposals(self) -> None:
        """Build the greedy proposal path's weights from the shared target head, the MXFP8 head copy
        among them, so that they exist before KV-cache sizing."""
        markov = self.mtp_layers[-1].markov_head
        if self.uses_lagged_pre and is_full_vocab_head(self.lm_head, markov):
            self._compact_tp_argmax.prepare(self.lm_head, markov)

    def prewarm_greedy_proposals(self, max_rows: int) -> int:
        """Pre-compile reachable fused K=1 greedy proposal buckets up to ``max_rows`` requests."""
        markov = self.mtp_layers[-1].markov_head
        if (
            self.block_size == 1
            and self.uses_lagged_pre
            and is_full_vocab_head(self.lm_head, markov)
        ):
            return self._compact_tp_argmax.prewarm_fused_k1(self.lm_head, max_rows)
        return 0

    def _prepare_draft_streams(self) -> None:
        """Give the draft its own side streams for mHC coefficients and the shared expert under attention TP on SM107,
        so its captures don't queue behind the target's last layer on the shared streams."""
        if (
            self.model_config.mapping.enable_attention_dp
            or self._draft_coeff_stream is not None
            or get_sm_version() != 107
        ):
            return
        for stage in self.mtp_layers:
            if stage._mhc_coeff_stream is None or not isinstance(stage.mlp, DeepseekV4MoE):
                return
        stage = self.mtp_layers[0]
        self._draft_coeff_stream = _new_side_stream((stage._mhc_coeff_stream, stage.mlp.aux_stream))
        self._draft_aux_stream = _new_side_stream(
            (stage.mlp.aux_stream, stage._mhc_coeff_stream, self._draft_coeff_stream)
        )
        if self._draft_aux_stream is not None:
            for stage in self.mtp_layers:
                stage.mlp.aux_stream = self._draft_aux_stream
        logger.info(
            "DSpark draft: mHC coefficients on "
            + (
                "a draft-only stream"
                if self._draft_coeff_stream is not None
                else "the shared stream"
            )
            + ", MoE shared expert on "
            + ("a draft-only stream" if self._draft_aux_stream is not None else "the shared stream")
        )

    def _coeff_stream(self, stage) -> Optional[torch.cuda.Stream]:
        """The stream of ``stage``'s mHC coefficients: the draft's own (`_prepare_draft_streams`), else the shared."""
        if stage._mhc_coeff_stream is None or self._draft_coeff_stream is None:
            return stage._mhc_coeff_stream
        return self._draft_coeff_stream

    def _prepare_ffn_coeff_stream(self) -> None:
        """On SM103, a draft that serves one request at a time computes its attention-TP stages' FFN coefficients on
        a private stream at the decode graphs' priority, apart from the coefficient stream it shares with the target."""
        self._draft_ffn_coeff_stream = None
        if not (
            self.serves_batch_one_only
            and self._tp_attention_ready
            and get_sm_version() == 103
            and all(stage._mhc_coeff_stream is not None for stage in self.mtp_layers)
        ):
            return
        priority = decode_stream_priority(self.model_config.max_num_tokens)
        self._draft_ffn_coeff_stream = private_stream(
            torch.cuda.current_device(), "dspark_ffn_coeff", priority=priority
        )
        logger.info(
            f"[DSpark] one-request draft FFN coefficients on a private stream, priority {priority}"
        )

    def _ffn_coeff_stream(
        self, stage: DSv4DSparkBlock, rows: int, deferred_tp: bool
    ) -> Optional[torch.cuda.Stream]:
        """The stream of ``stage``'s FFN coefficients for a step of ``rows`` rows."""
        if self._draft_ffn_coeff_stream is not None and rows == self.block_size and deferred_tp:
            return self._draft_ffn_coeff_stream
        return self._coeff_stream(stage)

    def _prepare_tp_attention(self) -> None:
        """Ready every stage's attention module for :func:`dspark_attention_forward_tp`.

        V4.1 draft stages own CSA2 attention modules built with the target's mapping, so their
        native FP8 projections are already loaded with the target's tensor-parallel sharding
        (``wq_b`` / ``wo_a`` / ``wo_b`` / sink per head shard, ``wq_a`` / ``wkv`` replicated and
        fused in ``_fused_qkv_weight``). Requires plain TP (no attention DP), the small-M FP8
        kernels and a fused attention kernel for this rank's head count. Runs outside CUDA-graph
        capture (load time): the small-M scale layouts and the fused all-reduce workspace are
        resolved here.
        """
        from ..modules.low_m_gemm import lowm_fp8_supported, mxfp8_linear_scale

        refit = self._tp_attention_ready
        self._tp_attention_ready = False
        if not self.uses_lagged_pre or not IS_CUTLASS_DSL_AVAILABLE or not lowm_fp8_supported():
            return
        mapping = self.model_config.mapping
        if mapping.enable_attention_dp or mapping.tp_size < 2:
            return
        params = self._attn_params
        has_fused_allreduce = True
        for stage in self.mtp_layers:
            attn = stage.self_attn
            fused_weight = getattr(attn, "_fused_qkv_weight", None)
            if (
                fused_weight is None
                or fused_weight.dtype != torch.float8_e4m3fn
                or attn.o_a_proj.dtype != torch.float8_e4m3fn
                or attn.o_a_proj_scale is None
                or attn.wq_b.weight.dtype != torch.float8_e4m3fn
                or attn.o_b_proj.weight.dtype != torch.float8_e4m3fn
                or attn.o_b_proj.all_reduce is None
                or attn.qk_head_dim != params["head_dim"]
                or attn.qk_rope_head_dim != params["rope_head_dim"]
                or not is_dsv4_dspark_attention_config_supported(
                    self.block_size,
                    attn.num_heads_tp,
                    params["head_dim"],
                    params["window_size"],
                )
            ):
                return
            # Captured TP steps read these linear scales, not the swizzled parameters.
            fused_scale = torch.cat(
                (mxfp8_linear_scale(attn.wq_a), mxfp8_linear_scale(attn.wkv)),
                out=stage._dspark_tp_qkv[1] if refit else None,
            )
            mxfp8_linear_scale(attn.wq_b)
            mxfp8_linear_scale(attn.o_b_proj)
            stage._dspark_tp_qkv = (fused_weight, fused_scale, attn.wq_a.weight.shape[0])
            groups, o_rank, group_k = attn.o_a_proj.shape
            # 128x128-block FP32 scales, or each group's swizzled 32-column UE8M0 scales.
            if attn._o_a_fp8_block128:
                stage._dspark_tp_wo_a_scale = attn.o_a_proj_scale.view(
                    groups * o_rank // 128, group_k // 128
                )
            else:
                rows = unswizzle_sf(attn.o_a_proj_scale, o_rank, group_k, 32)
                if refit:
                    stage._dspark_tp_wo_a_scale.copy_(rows)
                else:
                    stage._dspark_tp_wo_a_scale = rows
            has_fused_allreduce &= stage._mhc_fused_allreduce() is not None
        device = self.mtp_layers[0].input_layernorm.weight.device
        if not refit:
            self._tp_row_positions = torch.arange(
                _TP_ATTN_ROW_LIMIT, dtype=torch.int32, device=device
            )
        self._tp_attention_ready = True
        if (
            self._stage0_table is None
            and self._stage0_ready is None
            and not self._stage0_disabled_for_refit
            and has_fused_allreduce
            and _stage0_table_enabled(self.serves_batch_one_only)
            and is_sm_100f(get_sm_version())
            and self.captures_batch_one_graph
            and type(self.mtp_layers[-1].markov_head) in (type(None), VanillaMarkov)
            and all(stage._mhc_coeff_stream is not None for stage in self.mtp_layers)
            and mhc_split_enabled(self.block_size, self.config.hidden_size, self.hc_mult)
        ):
            # Allocated with the weights, so the KV-cache budget sees it; filled at the first step.
            from .dspark_stage0_table import Stage0Table

            attn = self.mtp_layers[0].self_attn
            self._stage0_table = Stage0Table(
                self.config.vocab_size,
                attn.num_heads_tp,
                attn.qk_head_dim,
                attn.qk_rope_head_dim,
                device,
                hc_mult=self.hc_mult,
            )

    def disable_stage0_table_for_refit(self, retire_graphs: Callable[[], None] | None) -> None:
        """Disable the token and Markov tables before refit can overwrite their source weights.

        Graphs that captured the gather must be retired. Check for a table that
        was allocated even if validation then rejected it on this TP rank.
        """
        if self._stage0_disabled_for_refit or (
            self._stage0_table is None
            and self._stage0_ready is None
            and not self._markov_table_requested
        ):
            return
        torch.cuda.synchronize()
        if retire_graphs is not None:
            retire_graphs()
        self._stage0_disabled_for_refit = True
        self._stage0_table, self._stage0_ready = None, False
        self._markov_table = None

    def _tp_attention_step(
        self,
        rope_metadata: tuple[torch.Tensor, torch.Tensor],
        rope_table: Optional[torch.Tensor] = None,
    ) -> DSparkTPAttentionStep:
        main_freqs, blk_freqs = rope_metadata
        g, block, half = blk_freqs.shape
        rows = g * block
        inverse = torch.view_as_real(blk_freqs)  # [G, block, half, 2]
        if rope_table is None:
            rope_table = inverse.view(rows, half, 2).transpose(1, 2).contiguous()
        return DSparkTPAttentionStep(
            main_rope_freqs=torch.view_as_real(main_freqs).reshape(-1, half, 2),
            block_freqs=blk_freqs,
            positions=self._tp_row_positions[:rows],
            rope_table=rope_table,
            inverse_rope_freqs=inverse,
            block_rope_freqs=inverse.view(rows, half, 2),
        )

    def _stage0_weights(self) -> "Stage0Weights":
        from ..modules.low_m_gemm import mxfp8_linear_scale
        from .dspark_stage0_table import Stage0Weights

        stage = self.mtp_layers[0]
        attn = stage.self_attn
        qkv_weight, qkv_scale, q_rank = stage._dspark_tp_qkv
        assert self.embed_tokens is not None
        return Stage0Weights(
            embed=self.embed_tokens.weight,
            hc_mult=self.hc_mult,
            entry_norm_w=stage.input_layernorm.weight,
            entry_norm_eps=stage.input_layernorm.variance_epsilon,
            qkv_weight=qkv_weight,
            qkv_scale=qkv_scale,
            q_rank=q_rank,
            q_norm_w=stage._dspark_attn["q_norm_w"],
            kv_norm_w=stage._dspark_attn["kv_norm_w"],
            eps=self._attn_params["eps"],
            wq_b_weight=attn.wq_b.weight,
            wq_b_scale=mxfp8_linear_scale(attn.wq_b),
            heads=attn.num_heads_tp,
            head_dim=attn.qk_head_dim,
            rope_dim=attn.qk_rope_head_dim,
            coefficients=stage.hc_attn.lagged_coefficients,
        )

    def _stage0_table_for(self, gens: int, rows: int) -> "Stage0Table | None":
        """The stage-0 token table when it serves a one-request attention-TP step of ``rows`` rows,
        else None; the first eager step that would take it fills and checks it."""
        table = self._stage0_table
        if (
            table is None
            or gens != 1
            or not self._tp_attention_ready
            or not is_sm_100f(get_sm_version())
            or not self._fuses_moe_boundary(rows)
            or self.embed_tokens is None
            or self.embed_tokens.tp_size != 1
            or self.mtp_layers[0]._mhc_coeff_stream is None
        ):
            return None
        if self._stage0_ready is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            from .dspark_stage0_table import check_stage0_table, fill_stage0_table

            w = self._stage0_weights()
            if w.embed.shape[0] != table.vocab:
                logger.warning(
                    f"[DSpark] stage-0 table vocabulary {table.vocab} differs from the "
                    f"embedding vocabulary {w.embed.shape[0]}. Stage 0 will compute its inputs live."
                )
                self._stage0_ready, self._stage0_table = False, None
                return None
            fill_stage0_table(table, w, self.block_size)
            freqs = self._dspark_freqs_table(w.embed.device)
            self._stage0_ready = check_stage0_table(
                table, w, freqs, self.noise_token_id, self.block_size
            )
            coefficients = "tabled" if table.coeff_ready else "live"
            logger.info(
                f"[DSpark] stage-0 token table: {table.nbytes / 2**30:.2f} GiB, "
                f"{'in use' if self._stage0_ready else 'unused'} ({table.modes}, "
                f"{coefficients} entry coefficients)"
            )
            if not self._stage0_ready:
                logger.warning(
                    f"[DSpark] stage 0 will compute its inputs live on this rank. "
                    f"Set {_STAGE0_TABLE_ENV}=0 to skip allocating the table."
                )
                self._stage0_table = None
        return self._stage0_table if self._stage0_ready else None

    def _stage0_coefficients(self, stage: DSv4DSparkBlock, residual: torch.Tensor) -> tuple:
        """Stage 0's entry coefficients on the coefficient stream, as ``split_hc_lagged`` computes
        them: ``(pre, post, comb, done event)``."""
        fork, done = stage._mhc_attn_events
        fork.record()
        with torch.cuda.stream(self._coeff_stream(stage)):
            fork.wait()
            pre, post, comb = stage.hc_attn.lagged_coefficients(
                residual.reshape(-1, residual.shape[-2], residual.shape[-1])
            )
            done.record()
        return pre, post, comb, done

    @staticmethod
    def _block_dequant(
        weight_fp8: torch.Tensor, scale: torch.Tensor, block: int = 128
    ) -> torch.Tensor:
        """Dequantize a block-scaled FP8 checkpoint weight to BF16."""
        weight = weight_fp8.float()
        output_features, input_features = weight.shape
        scale = block_scale_values(scale)
        scale = scale.repeat_interleave(block, 0)[:output_features]
        scale = scale.repeat_interleave(block, 1)[:, :input_features]
        return (weight * scale).to(torch.bfloat16)

    def _cache_fp8_prep_weights(self, src: Dict) -> None:
        """Native FP8 packed back-fill ``wkv`` (every stage's rows) for the small-M prep GEMM, and
        this rank's ``main_proj`` K-slice.

        The checkpoint's E4M3 values with their 32x32 UE8M0 scales expanded to exact 1x32 row
        scales (the layout ``mxfp8_lowm_linear`` reads): the same weights as the dequantized BF16
        copy, read at half the bytes and in one kernel.
        """
        from ..modules.low_m_gemm import lowm_fp8_supported

        block = self.checkpoint_fp8_block_size
        if (
            not self.uses_lagged_pre
            or not lowm_fp8_supported()
            or block % 32
            or "mtp.0.attn.wkv.scale" not in src
            or src["mtp.0.attn.wkv.weight"].dtype != torch.float8_e4m3fn
            or src["mtp.0.attn.wkv.weight"].shape[1] % block
        ):
            if self._backfill_wkv_fp8 is not None or self._main_proj_shard is not None:
                raise ValueError("DSpark refit changed the FP8 projection layout")
            return
        dev = self._backfill_wkv_weight.device
        previous = self._main_proj_shard
        self._main_proj_shard = None
        self._cache_main_proj_shard(src, block, dev)
        if previous is not None:
            if self._main_proj_shard is None or self._main_proj_shard[2:] != previous[2:]:
                raise ValueError("DSpark refit changed the main projection shard")
            previous[0].copy_(self._main_proj_shard[0])
            previous[1].copy_(self._main_proj_shard[1])
            self._main_proj_shard = previous

        def native(key: str) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            weight = src[f"{key}.weight"].to(dev)
            scale = _ue8m0_row_scales(src[f"{key}.scale"].to(dev), weight.shape[0], block)
            return weight, scale

        wkv = [native(f"mtp.{s}.attn.wkv") for s in range(len(self.mtp_layers))]
        if all(sc is not None for _, sc in wkv):
            cached = self._backfill_wkv_fp8
            self._backfill_wkv_fp8 = (
                torch.cat([w for w, _ in wkv], out=cached[0] if cached else None),
                torch.cat([sc for _, sc in wkv], out=cached[1] if cached else None),
            )
        elif self._backfill_wkv_fp8 is not None:
            raise ValueError("DSpark refit requires exact UE8M0 KV scales")
        if self._main_proj_shard is not None and self.prep_fork_allreduce is None:
            # Collective over the TP group; every rank loads in step.
            self.prep_fork_allreduce = _private_allreduce(
                self.mtp_layers[0].self_attn.o_b_proj.all_reduce,
                _TP_ATTN_ROW_LIMIT,
                self._main_proj_shard[0].shape[0],
            )

    def _cache_mxfp8_weights(self, src: Dict) -> None:
        """Cache MXFP8 attention-DP operands for each stage's attention and ``main_proj``."""
        for stage in self.mtp_layers:
            stage._dspark_attn_mxfp8 = None
        self._main_proj_mxfp8 = None
        block = self.checkpoint_fp8_block_size
        attns = [getattr(stage, "self_attn", None) for stage in self.mtp_layers]
        if (
            not self.uses_lagged_pre
            or os.environ.get(_DSPARK_LINEAR_BACKEND_ENV, "").lower() == "bf16"
            or not self.model_config.mapping.enable_attention_dp
            or not is_blackwell_datacenter()
            or block % 32
            or not all(
                getattr(attn, "projection_quantization", None) == "mxfp8"
                and f"mtp.{s}.attn.wo_a.scale" in src
                and src[f"mtp.{s}.attn.wo_a.weight"].dtype == torch.float8_e4m3fn
                for s, attn in enumerate(attns)
            )
        ):
            return
        dev = self.mtp_layers[0].input_layernorm.weight.device

        def checkpoint(key: str) -> tuple[torch.Tensor, torch.Tensor]:
            return src[f"{key}.weight"].to(dev), src[f"{key}.scale"].to(dev)

        params = self._attn_params
        projections = [
            dspark_mxfp8_projections(
                attn,
                checkpoint(f"mtp.{s}.attn.wo_a"),
                block,
                params["n_groups"],
                params["o_lora_rank"],
                params["rope_head_dim"],
                max(int(self.model_config.max_num_tokens), 1),
            )
            for s, attn in enumerate(attns)
        ]
        if any(projection is None for projection in projections):
            return
        for stage, projection in zip(self.mtp_layers, projections):
            stage._dspark_attn_mxfp8 = projection
        if (
            "mtp.0.main_proj.scale" in src
            and src["mtp.0.main_proj.weight"].dtype == torch.float8_e4m3fn
        ):
            self._main_proj_mxfp8 = _mxfp8_weight(*checkpoint("mtp.0.main_proj"), block)

    def _cache_main_proj_shard(self, src: Dict, block: int, dev: torch.device) -> None:
        """This rank's K-slice of the native FP8 ``main_proj`` for :meth:`project_captured_rows`.

        Kept only for plain TP (no attention DP) when the K extent splits into whole scale blocks
        per rank; ``main_proj`` itself stays replicated for every other path.
        """
        mapping = self.model_config.mapping
        stage0 = self.mtp_layers[0]
        key = "mtp.0.main_proj"
        if (
            mapping.tp_size < 2
            or mapping.enable_attention_dp
            or getattr(stage0, "main_norm", None) is None
            or getattr(stage0.self_attn, "o_b_proj", None) is None
            or getattr(stage0.self_attn.o_b_proj, "all_reduce", None) is None
            or f"{key}.scale" not in src
        ):
            return
        weight, scale = src[f"{key}.weight"], src[f"{key}.scale"]
        n, k = weight.shape
        width = k // mapping.tp_size
        if weight.dtype != torch.float8_e4m3fn or k % (mapping.tp_size * block) or width % 64:
            return
        # Every rank checks the whole scale, so all agree on the collective prep_fork_allreduce.
        row_scales = _ue8m0_row_scales(scale.to(dev), n, block)
        if row_scales is None:
            return
        k0 = mapping.tp_rank * width
        self._main_proj_shard = (
            weight[:, k0 : k0 + width].to(dev).contiguous(),
            row_scales[:, k0 // 32 : (k0 + width) // 32].contiguous(),
            k0,
            width,
        )

    def project_captured_rows(
        self,
        captured: torch.Tensor,
        row_index: torch.Tensor,
        all_reduce: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """``project_captured(captured[row_index])`` for ``row_index`` ``[G, rows]``.

        With this rank's ``main_proj`` K-slice (plain TP) only that slice of the rows is gathered
        and projected (native FP8 small-M GEMM), and the partial sums are all-reduced with
        ``main_norm`` fused into the all-reduce (``all_reduce``, by default stage 0's). Under
        attention DP the checkpoint's FP8 ``main_proj`` runs as an MXFP8 GEMM.
        """
        shard = self._main_proj_shard
        rows = row_index.numel()
        if self._main_proj_mxfp8 is not None and rows > 0 and captured.dtype == torch.bfloat16:
            gathered = captured.index_select(0, row_index.reshape(-1))
            act = torch.ops.trtllm.mxfp8_quantize(gathered, True)
            out = self.mtp_layers[0].main_norm(_mxfp8_gemm(act, self._main_proj_mxfp8))
            return out.view(*row_index.shape, out.shape[-1])
        if shard is None or not 0 < rows <= _TP_ATTN_ROW_LIMIT or captured.dtype != torch.bfloat16:
            return self.project_captured(captured[row_index])
        from ..modules.low_m_gemm import mxfp8_lowm_linear

        weight, scale, k0, width = shard
        x = captured[:, k0 : k0 + width][row_index.reshape(-1)]  # [rows, width]
        partial = mxfp8_lowm_linear(x, weight, scale)  # [rows, hidden]
        stage0 = self.mtp_layers[0]
        if all_reduce is None:
            all_reduce = stage0.self_attn.o_b_proj.all_reduce
        # A zero residual: the MNNVL all-reduce fuses RMSNorm only after a residual add.
        out = all_reduce(
            partial,
            all_reduce_params=AllReduceParams(
                fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                residual=torch.zeros_like(partial),
                norm_weight=stage0.main_norm.weight,
                eps=stage0.main_norm.variance_epsilon,
            ),
        )[0]
        return out.view(*row_index.shape, out.shape[-1])

    def forks_backfill(self, captured: torch.Tensor, num_gens: int, width: int) -> bool:
        """Whether the projection of ``num_gens`` x ``width`` captured rows may run on a side stream
        next to the target forward: its K-slice all-reduce has a workspace of its own."""
        return (
            self._main_proj_shard is not None
            and self.prep_fork_allreduce is not None
            and self._backfill_wkv_fp8 is not None
            and captured.dtype == torch.bfloat16
            and 0 < num_gens * width <= _TP_ATTN_ROW_LIMIT
        )

    def forks_backfill_dp(self, captured: torch.Tensor, pools: tuple[torch.Tensor, ...]) -> bool:
        """Whether the attention-DP back-fill projection may fork on SM107: no collective, and the
        unforked step's MXFP8 ``main_proj`` and paged back-fill ``wkv`` operands."""
        return (
            get_sm_version() == 107
            and self._main_proj_shard is None
            and self._main_proj_mxfp8 is not None
            and self.model_config.mapping.enable_attention_dp
            and captured.dtype == torch.bfloat16
            and bool(pools)
            and getattr(self.mtp_layers[0], "_dspark_attn", None) is not None
            and self._backfills_paged_kv(pools)
        )

    def project_backfill_rows(
        self, captured: torch.Tensor, rows: torch.Tensor, all_rows: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The forked projection of ``captured[rows]`` (``rows`` ``[G, W]``) on the fork's
        all-reduce under TP, and the back-fill ``wkv`` of each request's first ``W - 1`` rows (its
        intermediate rows; :meth:`write_context_windows_batched` takes it as ``kv``), or of all
        ``W`` rows with ``all_rows``."""
        from ..modules.low_m_gemm import lowm_tiles, mxfp8_lowm_linear

        gens, width = rows.shape
        width -= 0 if all_rows else 1
        if self._main_proj_shard is None:
            main_x = self.project_captured_rows(captured, rows)
            return main_x, self._project_backfill_kv(main_x[:, :width])
        main_x = self.project_captured_rows(captured, rows, all_reduce=self.prep_fork_allreduce)
        weight, scale = self._backfill_wkv_fp8
        interim = main_x[:, :width].reshape(gens * width, -1)
        # SM107: the draft projections' tile count (swapped operands, half the CTAs next to the target's last layer)
        tiles = lowm_tiles(weight.shape[0], interim.shape[0]) if get_sm_version() == 107 else 1
        kv = mxfp8_lowm_linear(interim, weight, scale, n_tiles=tiles).view(gens, width, -1)
        return main_x, kv

    def _pack_backfill_wkv_weights(self) -> None:
        """Share one loaded projection, and stack the K/V norms, across the backfill stages."""
        weights = [stage._dspark_attn["wkv"] for stage in self.mtp_layers]
        self._backfill_wkv_weight = torch.cat(weights, dim=0, out=self._backfill_wkv_weight)
        self._backfill_kv_norm_weight = torch.stack(
            [stage._dspark_attn["kv_norm_w"] for stage in self.mtp_layers],
            out=self._backfill_kv_norm_weight,
        )
        # Stage attention and backfill share storage.
        views = self._backfill_wkv_weight.split(weights[0].shape[0], dim=0)
        for stage, weight, norm in zip(self.mtp_layers, views, self._backfill_kv_norm_weight):
            stage._dspark_attn["wkv"] = weight
            stage._dspark_attn["kv_norm_w"] = norm

    def _dspark_freqs_table(self, device: torch.device) -> torch.Tensor:
        """Return the plain-RoPE table cached for ``(device, cap)``.

        Sized from the ceiling the worker publishes once it knows the runtime one,
        because that is what decode positions reach: they come from the target's
        position_ids, and py_executor_creator raises the engine's max_seq_len past
        model_config's without writing it back. ``_freqs_cap`` is the fallback for
        direct construction in tests; _mla_freqs_cis reads the same attribute.
        """
        cap = int(getattr(self, "_runtime_position_ceiling", None) or self._freqs_cap)
        key = (str(device), cap)
        cached = self._freqs_table_cache.get(key)
        if cached is None:
            cached = precompute_dspark_freqs_cis(
                self._attn_params["rope_head_dim"],
                cap,
                rope_theta=self._rope_theta,
                device=device,
            )
            self._freqs_table_cache[key] = cached
        return cached

    @classmethod
    def _derive_draft_model_config(
        cls,
        model_config,
        base: int,
        num_stages: int,
        draft_moe_selection: Optional[MoESelection] = None,
        block_size: Optional[int] = None,
    ):
        """Return a draft-only ``model_config`` copy with draft-specific fixes.

        Applies (1) the ``compress_ratios`` draft slice and (2) the
        ``quant_config_dict`` MXFP4 extension for the draft layers' routed
        experts. A single shallow copy is made (and only when something needs to
        change) so the shared ``model_config`` and the target model are untouched.

        The draft MoE layers inherit ``model_config``'s selection unless
        ``draft_moe_selection`` is set, which replaces it, dropping any tactic
        ``model_config.moe_tactic`` pins. ``draft_moe_selection`` is resolved
        after the draft-specific quantization normalization below, against the
        draft stages' entries only, so its backend follows the draft weights
        rather than the target's; a tactic also picks the format the stages'
        MXFP4 experts run as. The draft ``mtp.*`` stages are full V4
        blocks, so they share the target's MXFP4
        ``n_routed_experts=384`` / ``n_group=8`` (= 48 experts/group) layout
        and therefore the same backend constraints: select a backend that
        supports it (CUTLASS today, DeepGEMM megaMoE once available). The
        TRTLLM-Gen ``blockScaleMoe`` routing kernel asserts
        ``experts/group <= 32`` (warp size), so it is incompatible with this
        layout for both the target and the draft.
        """
        new_sa = cls._draft_sparse_config(model_config, base, num_stages)
        draft_moe_backend = draft_moe_selection.backend if draft_moe_selection is not None else None
        new_qcd = cls._draft_quant_config_dict(model_config, base, num_stages, draft_moe_backend)
        new_qc = cls._draft_normalized_quant_config(model_config)
        resolved_moe_backend = None
        if draft_moe_selection is not None:
            draft_qcd = new_qcd if new_qcd is not None else model_config.quant_config_dict or {}
            if draft_moe_selection.tactic is not None:
                # The embedded draft's checkpoint is loaded without the draft
                # tactic (external_drafter_config_kwargs), so the stages' MXFP4
                # experts carry the format that load picked; run them in the
                # one the tactic names.
                stage_keys = [f"model.layers.{base + s}.mlp.experts" for s in range(num_stages)]
                run_qcd = {
                    key: _mxfp4_run_quant_config(model_config, draft_moe_selection, draft_qcd[key])
                    for key in stage_keys
                    if key in draft_qcd
                }
                if any(run_qcd[key] is not draft_qcd[key] for key in run_qcd):
                    draft_qcd = new_qcd = {**draft_qcd, **run_qcd}
            # A draft tactic that names no NVFP4_PLUS implementation is refused by resolution.
            if draft_moe_selection.tactic is None and any(
                getattr(draft_qcd.get(f"model.layers.{base + s}.mlp.experts"), "quant_algo", None)
                == QuantAlgo.NVFP4_PLUS
                for s in range(num_stages)
            ):
                ModelConfig.require_nvfp4_plus_moe_backend(
                    draft_moe_selection.backend, "speculative_config.moe_backend"
                )
            architectures = getattr(model_config.pretrained_config, "architectures", None) or []
            # Only the draft stages' entries describe the draft's experts, so
            # the target layers' formats must not widen a tactic's family.
            stage_prefixes = tuple(f"model.layers.{base + s}." for s in range(num_stages))
            stage_qcd = {
                name: quant_config
                for name, quant_config in draft_qcd.items()
                if name.startswith(stage_prefixes)
            }
            resolved_moe_backend = draft_moe_selection.resolve_backend(
                architectures[0] if architectures else "",
                new_qc if new_qc is not None else model_config.quant_config,
                stage_qcd or None,
            )
        new_lb = cls._draft_load_balancer_config(model_config)
        changes = {
            name: value
            for name, value in (
                ("sparse_attention_config", new_sa),
                ("quant_config_dict", new_qcd),
                ("quant_config", new_qc),
            )
            if value is not None
        }
        if resolved_moe_backend is not None:
            changes.update(moe_backend=resolved_moe_backend, moe_tactic=draft_moe_selection.tactic)
        if new_lb is not None:
            changes.update(
                moe_load_balancer=new_lb,
                moe_row_space="draft",
                moe_row_space_rows_per_request=int(block_size),
            )
        if not changes:
            return model_config
        return model_config.copy_with(**changes)

    @staticmethod
    def _draft_load_balancer_config(model_config):
        """The draft stages' own balancer config when the target learns its placement in warmup:
        one slot per draft expert and no assignments, so the warmup learns a one-copy draft
        placement. Else None: the draft shares the target's slots, which replicate its experts."""
        lb_config = getattr(model_config, "moe_load_balancer", None)
        if lb_config is None or not _draft_learns_placement():
            return None
        num_experts = int(model_config.pretrained_config.n_routed_experts)
        ep_size = int(model_config.mapping.moe_ep_size)
        if num_experts % ep_size:
            raise ValueError(
                f"DSpark: the draft's {num_experts} experts must split evenly over EP{ep_size} "
                "for its learned one-copy placement"
            )
        draft_lb = lb_config.model_copy(
            update={"num_slots": num_experts, "initial_global_assignments": None}
        )
        draft_lb.setup(ep_rank=int(model_config.mapping.moe_ep_rank), ep_size=ep_size)
        logger.info(
            f"DSpark: draft MoE stages hold one slot per expert ({num_experts // ep_size} per "
            "rank), placed by the warmup placement with the target's layers"
        )
        return draft_lb

    @staticmethod
    def _draft_normalized_quant_config(model_config):
        """Resolved global ``quant_config`` for NVFP4 DSpark checkpoints, or None.

        NVFP4 DSpark checkpoints declare a global ``MIXED_PRECISION`` quant algo
        (per-layer NVFP4 routed experts over an FP8 base). The target resolves it
        in :func:`_normalize_deepseek_v4_nvfp4_mixed_precision_config`
        (base -> ``FP8_BLOCK_SCALES``); the separately-built draft config needs
        the same, otherwise the inherited ``DeepseekV4DecoderLayer`` asserts
        ``"MIXED_PRECISION is ambiguous"`` when it builds the draft stages.
        Returns the resolved ``quant_config`` to set on the draft copy, or None
        when nothing changes (e.g. the MXFP4 checkpoint, whose global algo is not
        ``MIXED_PRECISION``) so the draft config is left byte-identical.
        """
        qc = getattr(model_config, "quant_config", None)
        if qc is None or getattr(qc, "quant_algo", None) != QuantAlgo.MIXED_PRECISION:
            return None
        # Reuse the target normalizer on a throwaway shallow copy so we only
        # extract the resolved global quant_config; the shared ``model_config``
        # is left untouched (the normalizer rebinds ``.quant_config`` on the copy).
        probe = copy.copy(model_config)
        object.__setattr__(probe, "_frozen", False)
        normalized = _normalize_deepseek_v4_nvfp4_mixed_precision_config(probe)
        resolved = getattr(normalized, "quant_config", qc)
        return resolved if resolved is not qc else None

    @staticmethod
    def _draft_sparse_config(model_config, base: int, num_stages: int):
        """Sparse-attention config sliced to the draft layers, or None if N/A.

        The inherited block remaps ``layer_idx`` to a draft-local index, so the
        sparse config must expose the draft layers' per-layer ratios at indices
        ``[0, num_stages)``.
        """
        sa = getattr(model_config, "sparse_attention_config", None)
        compress_ratios = getattr(sa, "compress_ratios", None) if sa is not None else None
        if not compress_ratios or len(compress_ratios) < base + num_stages:
            return None
        draft_ratios = list(compress_ratios)[base : base + num_stages]
        # Already draft-local (e.g. a draft-only checkpoint config); no slice.
        if (
            draft_ratios == list(compress_ratios)[:num_stages]
            and len(compress_ratios) == num_stages
        ):
            return None
        return sa.model_copy(update={"compress_ratios": draft_ratios})

    @staticmethod
    def _draft_quant_config_dict(
        model_config, base: int, num_stages: int, draft_moe_backend: Optional[str] = None
    ):
        """quant_config_dict extended to cover draft-layer experts, or None.

        The checkpoint's per-module quant map only enumerates the base layers, so
        ``model.layers.{base+s}.mlp.experts`` would fall back to the global fp8
        config and build fp8-shaped expert buffers. The draft routed experts are
        physically MXFP4 (identical to the main MoE layers), so copy a
        representative main MoE layer's experts quant onto the draft layer keys.
        """
        qcd = getattr(model_config, "quant_config_dict", None)
        if not qcd:
            return None
        src = next(
            (
                qcd[f"model.layers.{li}.mlp.experts"]
                for li in range(base)
                if f"model.layers.{li}.mlp.experts" in qcd
            ),
            None,
        )
        if src is None:
            return None
        new_qcd = dict(qcd)
        changed = False
        for s in range(num_stages):
            key = f"model.layers.{base + s}.mlp.experts"
            if new_qcd.get(key) is not src:
                new_qcd[key] = src
                changed = True
        return new_qcd if changed else None

    @torch.inference_mode()
    def write_context_windows(
        self,
        main_hidden: torch.Tensor,
        positions: torch.Tensor,
        stage_windows: torch.Tensor,
    ) -> None:
        """Write captured-context ``main_kv`` into the rolling per-stage KV windows.

        Replicates exactly the per-position context write that
        :func:`dspark_attention_forward` performs each generation step
        (``main_kv = RoPE_pos(rmsnorm(wkv @ main_x))`` written at
        ``window[pos % window_size]``), but for an arbitrary set of
        ``(captured-hidden, position)`` pairs. Used to (a) seed a request's
        window from its prompt at prefill and (b) back-fill the intermediate
        accepted tokens of a multi-accept step — both of which the per-step
        generation path would otherwise leave as holes, starving the draft
        attention of context (acceptance-rate only; verified decoding keeps
        output correctness regardless).

        Args:
            main_hidden: ``[M, num_capture * hidden]`` captured target hiddens.
            positions: ``[M]`` absolute window positions (used for BOTH the RoPE
                phase and the slot ``pos % window_size``). By the generation-path
                convention this is ``committed_position + 1``. Must hold at most
                ``window_size`` entries with distinct slots (the caller passes a
                contiguous, deduplicated range) so the scatter is well defined.
            stage_windows: ``[num_stages, window_size, head_dim]`` window for one
                request's slot; updated in place.
        """
        if getattr(self.mtp_layers[0], "_dspark_attn", None) is None:
            return
        M = int(main_hidden.shape[0])
        if M == 0:
            return
        win = int(self._attn_params["window_size"])
        rd = int(self._attn_params["rope_head_dim"])
        eps = float(self._attn_params["eps"])
        positions = positions.to(main_hidden.device).long()
        # main_x is stage-invariant (stage 0's projection), matching forward_embed.
        stage0 = self.mtp_layers[0]
        main_x = stage0.main_norm(stage0.main_proj(main_hidden))  # [M, hidden]
        freqs = self._dspark_freqs_table(main_x.device)[positions]
        slots = positions % win  # [M]
        mx = main_x.unsqueeze(0)  # [1, M, hidden] for the per-position RoPE layout
        projected_wkv = self._project_context_wkv(mx)
        for s, stage in enumerate(self.mtp_layers):
            a = stage._dspark_attn
            kv = self._project_context_wkv_stage(mx, s, projected_wkv)
            kv = _rmsnorm(kv, a["kv_norm_w"], eps)
            kv = _rope_last_dims(kv, rd, freqs)  # [1, M, head_dim]
            stage_windows[s, slots] = kv[0].to(stage_windows.dtype)

    def write_context_pages(
        self,
        main_hidden: Optional[torch.Tensor],
        positions: torch.Tensor,
        mask: torch.Tensor,
        pools: tuple[torch.Tensor, ...],
        block_tables: torch.Tensor,
        capacities: torch.Tensor,
        main_x: Optional[torch.Tensor] = None,
        kv: Optional[torch.Tensor] = None,
    ) -> None:
        """Project captured context and store only valid tokens in managed pages.

        Inputs have fixed [batch, tokens] leading dimensions. Positions are RoPE
        frames (logical token position + 1), including for chunked prefill.
        """
        if positions.numel() == 0 or getattr(self.mtp_layers[0], "_dspark_attn", None) is None:
            return
        rd = int(self._attn_params["rope_head_dim"])
        eps = float(self._attn_params["eps"])
        if self._backfills_paged_kv(pools):
            if kv is None:
                if main_x is None:
                    main_x = self.project_captured(main_hidden)
                kv = self._project_backfill_kv(main_x)
            cute_dsl_dspark_paged_backfill(
                kv,
                self._backfill_kv_norm_weight,
                torch.view_as_real(self._dspark_freqs_table(positions.device)),
                mask,
                positions,
                block_tables,
                capacities,
                [pool[:, 0, 0] for pool in pools],
                eps,
            )
            return
        safe_positions = torch.where(mask, positions, torch.zeros_like(positions))
        freqs = self._dspark_freqs_table(positions.device)[safe_positions]
        if main_x is None and kv is None:
            main_x = self.project_captured(main_hidden)
        for stage_idx, (stage, pool) in enumerate(zip(self.mtp_layers, pools)):
            a = stage._dspark_attn
            width = int(self._attn_params["head_dim"])
            projected = (
                F.linear(main_x, a["wkv"])
                if kv is None
                else kv[..., stage_idx * width : (stage_idx + 1) * width]
            )
            values = _rope_last_dims_batched(_rmsnorm(projected, a["kv_norm_w"], eps), rd, freqs)
            write_dspark_context(values, positions, mask, pool[:, 0, 0], block_tables, capacities)

    def _backfills_paged_kv(self, pools: tuple[torch.Tensor, ...]) -> bool:
        """Whether :meth:`write_context_pages` writes through the paged back-fill kernel, which takes
        every stage's ``wkv`` from :meth:`_project_backfill_kv`."""
        return (
            IS_CUTLASS_DSL_AVAILABLE
            and _get_dspark_arch_str() is not None
            and self._attn_params["head_dim"] == 512
            and int(self._attn_params["rope_head_dim"]) == 64
            and pools[0].shape[-2] in (128, 256)
            and self._backfill_kv_norm_weight is not None
        )

    def project_captured(self, main_hidden: torch.Tensor) -> torch.Tensor:
        """``main_norm(main_proj(main_hidden))``: the stage-0 projection of captured rows."""
        stage0 = self.mtp_layers[0]
        return stage0.main_norm(stage0.main_proj(main_hidden))

    def _project_backfill_kv(self, main_x: torch.Tensor) -> torch.Tensor:
        """Project all draft stages together, retaining the small-M FP8 path."""
        projected = self._project_context_wkv(main_x)
        if projected is not None:
            return projected.flatten(-2)
        gens, tokens = main_x.shape[:2]
        if (
            self._backfill_wkv_fp8 is not None
            and gens * tokens <= _TP_ATTN_ROW_LIMIT
            and main_x.dtype == torch.bfloat16
        ):
            from ..modules.low_m_gemm import mxfp8_lowm_linear

            weight, scale = self._backfill_wkv_fp8
            kv = mxfp8_lowm_linear(main_x.reshape(gens * tokens, -1), weight, scale)
            return kv.view(gens, tokens, -1)
        if self._backfill_wkv_weight is not None:
            return F.linear(main_x, self._backfill_wkv_weight)
        return torch.cat(
            [
                self._project_context_wkv_stage(main_x, stage, None)
                for stage in range(len(self.mtp_layers))
            ],
            dim=-1,
        )

    def write_context_windows_batched(
        self,
        main_hidden: Optional[torch.Tensor],
        positions: torch.Tensor,
        slots: torch.Tensor,
        mask: torch.Tensor,
        kv_windows: torch.Tensor,
        main_x: Optional[torch.Tensor] = None,
        kv: Optional[torch.Tensor] = None,
    ) -> None:
        """CUDA-graph-safe batched + masked variant of :meth:`write_context_windows`.

        Back-fills the intermediate accepted tokens of a multi-accept step into the
        rolling per-stage KV windows for ALL gen requests at once, with a fixed
        ``[G, M]`` shape (``M = max interim per request``) and a validity mask
        (invalid entries are left untouched), so nothing depends on
        the per-request accept count. Same per-position math as the scalar version
        (``RoPE_pos(rmsnorm(wkv @ main_x))`` written at ``window[pos % window]``),
        but indexed/scattered through ``slots`` into the shared persistent buffer.

        Args:
            main_hidden: ``[G, M, num_capture * hidden]`` captured target hiddens
                (rows beyond a request's interim count are masked).
            positions: ``[G, M]`` absolute window positions (RoPE phase + slot).
            slots: ``[G]`` row index of each request into ``kv_windows``.
            mask: ``[G, M]`` bool — which ``(g, m)`` entries are real interim writes.
            kv_windows: ``[N, num_stages, window_size, head_dim]`` persistent buffer;
                updated in place.
            main_x: ``project_captured(main_hidden)`` when the caller already has it
                (``main_hidden`` is then unused).
            kv: the rows' back-fill ``wkv`` projection when the caller already has it
                (:meth:`project_backfill_rows`; ``main_hidden`` and ``main_x`` are then unused).
        """
        if getattr(self.mtp_layers[0], "_dspark_attn", None) is None:
            return
        G, M = positions.shape
        if G == 0 or M == 0:
            return
        if main_x is None and kv is None:
            main_x = self.project_captured(main_hidden)  # [G, M, hidden]
        if kv is None:
            # [G, M, num_stages * head_dim]: every stage's wkv in one projection.
            projected = self._project_context_wkv(main_x)
            if projected is not None:
                kv = projected.flatten(-2)
            elif (
                self._backfill_wkv_fp8 is not None
                and G * M <= _TP_ATTN_ROW_LIMIT
                and main_x.dtype == torch.bfloat16
            ):
                from ..modules.low_m_gemm import mxfp8_lowm_linear

                weight, scale = self._backfill_wkv_fp8
                kv = mxfp8_lowm_linear(main_x.reshape(G * M, -1), weight, scale)
                kv = kv.view(G, M, -1)
            elif self._backfill_wkv_weight is not None:
                kv = F.linear(main_x, self._backfill_wkv_weight)  # [G, M, num_stages * head_dim]
            else:
                kv = torch.cat(
                    [
                        self._project_context_wkv_stage(main_x, s, None)
                        for s in range(len(self.mtp_layers))
                    ],
                    dim=-1,
                )
        norm_weight = self._backfill_kv_norm_weight
        if norm_weight is None:
            norm_weight = torch.stack(
                [stage._dspark_attn["kv_norm_w"] for stage in self.mtp_layers]
            )
        eps = float(self._attn_params["eps"])
        if kv.is_cuda and IS_CUTLASS_DSL_AVAILABLE and _get_dspark_arch_str() is not None:
            cute_dsl_dspark_backfill(
                kv,
                norm_weight,
                torch.view_as_real(self._dspark_freqs_table(positions.device)),
                mask,
                positions.long(),
                slots.long(),
                kv_windows,
                eps,
            )
            return
        # PyTorch reference: a masked read-modify-write of each stage's window.
        win = int(self._attn_params["window_size"])
        rd = int(self._attn_params["rope_head_dim"])
        positions = positions.long()
        freqs = self._dspark_freqs_table(positions.device)[
            torch.where(mask, positions, torch.zeros_like(positions))
        ]
        rows, cols = slots.long()[:, None].expand(-1, M), positions % win
        stage_kvs = kv.chunk(len(self.mtp_layers), dim=-1)
        for s, (stage_kv, norm_w) in enumerate(zip(stage_kvs, norm_weight)):
            stage_kv = _rope_last_dims_batched(_rmsnorm(stage_kv, norm_w, eps), rd, freqs)
            win_s = kv_windows[:, s]
            win_s[rows, cols] = torch.where(
                mask.unsqueeze(-1), stage_kv.to(win_s.dtype), win_s[rows, cols]
            )

    def forward_embed(
        self,
        main_hidden: Optional[torch.Tensor],
        bonus_token_ids: torch.Tensor,
        main_x: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the draft block input and the cross-attention context.

        Args:
            main_hidden: ``[num_tokens, num_capture * hidden]`` captured context.
            bonus_token_ids: ``[num_tokens]`` last accepted token per request.
            main_x: ``project_captured(main_hidden)`` when the caller already has it
                (``main_hidden`` is then unused).
        Returns:
            x: hc-expanded block embeddings ``[num_tokens, block_size, hc_mult, hidden]``
            main_x: projected context ``[num_tokens, hidden]``
            draft_ids: block input token ids ``[num_tokens, block_size]`` (the callers
                reuse these as the per-position MoE routing ids, so we return them
                rather than rebuild).
        """
        if main_x is None:
            main_x = self.project_captured(main_hidden)
        draft_ids = build_draft_input_ids(
            bonus_token_ids, block_size=self.block_size, noise_token_id=self.noise_token_id
        )
        x = self.embed_tokens(draft_ids)
        x = torch.stack([x] * self.hc_mult, dim=-2)
        return x, main_x, draft_ids

    def _forward_stage(
        self,
        stage: "DSv4DSparkBlock",
        h: torch.Tensor,
        main_x: Optional[torch.Tensor],
        start_pos,
        freqs_cis: torch.Tensor,
        moe_input_ids: torch.Tensor,
        stage_window: Optional[torch.Tensor] = None,
        slots: Optional[torch.Tensor] = None,
        valid_len: Optional[torch.Tensor] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
        pre_mix: Optional[torch.Tensor] = None,
        rope_metadata: tuple[torch.Tensor, torch.Tensor] | None = None,
        page_tables: Optional[torch.Tensor] = None,
        page_capacities: Optional[torch.Tensor] = None,
        tp_step: Optional[DSparkTPAttentionStep] = None,
        deferred_in: Optional[DSparkDeferredMoe] = None,
        defer_out: bool = False,
        next_split: bool = False,
        ring_attention_metadata: Optional[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
        windows_ready: Optional[torch.cuda.Event] = None,
        main_kv_written: bool = False,
        stage0: Optional[tuple] = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, DSparkDeferredMoe]
    ):
        """One DSpark stage = reference ``Block.forward`` with captured-context attn.

        ``h`` is the mHC residual stream ``[T, block, hc_mult, hidden]``. The mHC
        ``pre_mapping``/``post_mapping`` preserve the leading ``[T, block]`` dims;
        the captured-context attention and MoE run on the collapsed token axis.
        Matches the reference mHC boundaries, with the norms folded into the mHC kernels:
        ``hc_pre → attn_norm → DSparkAttention → hc_post`` then
        ``hc_pre → ffn_norm → MoE → hc_post``.

        ``stage_window`` is this stage's persistent rolling captured-context KV
        window ``[T, window_size, head_dim]`` owned by the worker across decode
        steps; the attention writes the current ``main_kv`` into it in place. When
        ``None`` (golden / single-shot) a zero window is allocated per call.

        When ``slots`` (a ``[G]`` int tensor) is given, the CUDA-graph-safe batched
        attention (:func:`dspark_attention_forward_batched`) is used instead: it
        takes ``start_pos`` as a ``[G]`` tensor and writes/reads ``stage_window``
        (then shaped ``[N, window_size, head_dim]``) through the ``slots`` index.

        With ``tp_step`` the attention runs on this rank's head shard
        (:func:`dspark_attention_forward_tp`); its partial sum is all-reduced inside the
        FFN boundary when that boundary is split (else by the output projection's
        all-reduce).

        ``deferred_in`` supplies the previous stage's MoE output for the entry post update.
        TP also all-reduces this output and requires split boundaries. Attention DP
        consumes a dense local tensor except at split entries, which can fold expert rows.
        With ``defer_out``, return ``(residual, ffn_pre, deferred)``. Only request
        borrowed MoE rows when ``next_split`` identifies a split consumer.

        ``stage0``: stage 0's ``(q, draft_block, coeffs)`` from the stage-0 token table (``coeffs``
        None: computed here); ``main_kv_written``: see :meth:`forward_batched`.
        """
        T, block, _, hidden = h.shape

        # --- attention sub-block (captured-context, not paged-KV MLA) ---
        residual = h
        # V4.1 split boundaries (see DeepseekV41DecoderLayer._mhc_split): the stage's
        # coefficients run on the coefficient stream, overlapping attention / MoE.
        split = (
            pre_mix is not None
            and getattr(stage, "_mhc_split", None) is not None
            and stage._mhc_split(T * block)
        )
        attn_pre = ffn_pre = None
        attn_coeff_event = ffn_coeff_event = None
        if (
            (deferred_in is not None or defer_out)
            and not split
            and not self.model_config.mapping.enable_attention_dp
        ):
            raise ValueError("Deferred TP draft MoE boundaries require split mHC boundaries")
        if pre_mix is None:
            post_mix, comb_mix, layer_input = stage.hc_attn.pre_mapping(residual)
            layer_input = stage.input_layernorm(layer_input)  # [T, block, hidden]
        elif stage0 is not None:
            if not split or deferred_in is not None or tp_step is None:
                raise ValueError("Stage-0 table inputs need the first split attention-TP stage")
            if stage0[2] is not None:
                attn_pre, post_mix, comb_mix = stage0[2]
            else:
                attn_pre, post_mix, comb_mix, attn_coeff_event = self._stage0_coefficients(
                    stage, residual
                )
            layer_input = None
        elif split:
            x_prev = post_prev = comb_prev = entry_allreduce = None
            if deferred_in is not None:
                if deferred_in.coeff_event is not None:
                    torch.cuda.current_stream().wait_event(deferred_in.coeff_event)
                x_prev, post_prev, comb_prev, _, entry_allreduce = deferred_in
            entry_residual, attn_pre, post_mix, comb_mix, layer_input, attn_coeff_event = (
                stage.hc_attn.split_hc_lagged(
                    x_prev,
                    residual,
                    post_prev,
                    comb_prev,
                    pre_mix,
                    stage.input_layernorm.weight,
                    stage.input_layernorm.variance_epsilon,
                    coeff_stream=self._coeff_stream(stage),
                    events=stage._mhc_attn_events,
                    allreduce=entry_allreduce,
                )
            )
            if deferred_in is not None:
                residual = entry_residual.view(T, block, -1, hidden)
            layer_input = layer_input.view(T, block, hidden)
        elif deferred_in is not None:
            # A non-split boundary only accepts a dense previous output.
            if deferred_in.coeff_event is not None:
                torch.cuda.current_stream().wait_event(deferred_in.coeff_event)
            prev = deferred_in.x
            assert isinstance(prev, torch.Tensor)
            residual, attn_pre, post_mix, comb_mix, layer_input = stage.hc_attn.fused_hc_lagged(
                prev.reshape(T, block, hidden),
                residual,
                deferred_in.post_mix,
                deferred_in.comb_mix,
                pre_mix,
                norm_weight=stage.input_layernorm.weight,
                norm_eps=stage.input_layernorm.variance_epsilon,
            )
        else:
            boundary = stage.hc_attn.pre_mapping_lagged(
                residual,
                pre_mix,
                norm_weight=stage.input_layernorm.weight,
                norm_eps=stage.input_layernorm.variance_epsilon,
                sinkhorn_stream=getattr(stage, "_mhc_coeff_stream", None),
                return_coeff_event=True,
            )
            attn_pre, post_mix, comb_mix, layer_input, attn_coeff_event = boundary
        # Rolling-window cache: persist through the worker-owned ``stage_window``
        # for cross-step decode, else a fresh zero window for a single block.
        persist = stage_window is not None
        kv_cache = (
            stage_window
            if persist
            else torch.zeros(
                T,
                self._attn_params["window_size"],
                self._attn_params["head_dim"],
                dtype=torch.bfloat16,
                device=h.device,
            )
        )
        if windows_ready is not None:
            torch.cuda.current_stream().wait_event(windows_ready)
        attn_allreduce = None
        if tp_step is not None:
            attn = dspark_attention_forward_tp(
                layer_input,
                main_x,
                start_pos,
                kv_cache,
                slots,
                valid_len,
                tp_step,
                attn=stage.self_attn,
                qkv=stage._dspark_tp_qkv,
                wo_a_scale=stage._dspark_tp_wo_a_scale,
                wkv=stage._dspark_attn["wkv"],
                q_norm_w=stage._dspark_attn["q_norm_w"],
                kv_norm_w=stage._dspark_attn["kv_norm_w"],
                eps=self._attn_params["eps"],
                softmax_scale=self._attn_params["softmax_scale"],
                ring_attention_metadata=ring_attention_metadata,
                block_tables=page_tables,
                capacities=page_capacities,
                main_kv_written=main_kv_written,
                stage0=None if stage0 is None else stage0[:2],
                # the split boundary's workspace, which then takes this stage's wo_b into its launch
                ob_allreduce=stage._mhc_fused_allreduce() if split else None,
            )
            if split:
                attn_allreduce = stage._mhc_fused_allreduce()
            if attn_allreduce is None:
                attn = stage.self_attn.o_b_proj.all_reduce(attn.view(T * block, hidden)).view(
                    T, block, hidden
                )
        elif page_tables is not None or slots is not None:
            assert main_x is not None
            # Batched, CUDA-graph-safe path (start_pos is a [G] tensor; window is
            # written/read through ``slots``).
            attn = dspark_attention_forward_batched(
                layer_input,
                main_x,
                start_pos,
                kv_cache,
                slots,
                valid_len=valid_len,
                ring_attention_metadata=ring_attention_metadata,
                freqs_cis=freqs_cis,
                persist=True,
                block_tables=page_tables,
                capacities=page_capacities,
                rope_metadata=rope_metadata,
                mxfp8=getattr(stage, "_dspark_attn_mxfp8", None),
                projection_gemm=self._projection_gemm,
                **stage._dspark_attn,
                **self._attn_params,
            )
        else:
            assert main_x is not None
            attn = dspark_attention_forward(
                layer_input,
                main_x,
                start_pos,
                kv_cache,
                freqs_cis=freqs_cis,
                persist=persist,
                projection_gemm=self._projection_gemm,
                **stage._dspark_attn,
                **self._attn_params,
            )
        if attn_coeff_event is not None:
            torch.cuda.current_stream().wait_event(attn_coeff_event)
        if split:
            residual, ffn_pre, post_mix, comb_mix, layer_input, ffn_coeff_event = (
                stage.hc_ffn.split_hc_lagged(
                    attn,
                    residual,
                    post_mix,
                    comb_mix,
                    attn_pre,
                    stage.post_attention_layernorm.weight,
                    stage.post_attention_layernorm.variance_epsilon,
                    coeff_stream=self._ffn_coeff_stream(
                        stage, T * block, defer_out and tp_step is not None
                    ),
                    events=stage._mhc_ffn_events,
                    allreduce=attn_allreduce,
                )
            )
            residual = residual.view(T, block, -1, hidden)
            layer_input = layer_input.view(T, block, hidden)
        elif attn_pre is not None:
            boundary = stage.hc_ffn.fused_hc_lagged(
                attn,
                residual,
                post_mix,
                comb_mix,
                attn_pre,
                norm_weight=stage.post_attention_layernorm.weight,
                norm_eps=stage.post_attention_layernorm.variance_epsilon,
                sinkhorn_stream=getattr(stage, "_mhc_coeff_stream", None),
                return_coeff_event=True,
            )
            residual, ffn_pre, post_mix, comb_mix, layer_input, ffn_coeff_event = boundary
        elif stage.enable_fused_hc:
            residual, post_mix, comb_mix, layer_input = stage.hc_ffn.fused_hc(
                x_prev=attn,
                residual_prev=residual,
                post_mix_prev=post_mix,
                comb_mix_prev=comb_mix,
                norm_weight=stage.post_attention_layernorm.weight,
                norm_eps=stage.post_attention_layernorm.variance_epsilon,
            )
        else:
            residual = stage.hc_attn.post_mapping(
                x=attn,
                residual=residual,
                post_layer_mix=post_mix,
                comb_res_mix=comb_mix,
            )
            post_mix, comb_mix, layer_input = stage.hc_ffn.pre_mapping(residual)
            layer_input = stage.post_attention_layernorm(layer_input)
        num_tokens = T * block
        # FUSED_COMM MoE backends (DeepGEMM MegaMoE) size their in-kernel
        # NVLink-barrier chunk loop from ``max(all_rank_num_tokens)`` and index
        # the local slice by ``moe_ep_rank``, so every EP rank must pass the same
        # globally-gathered per-rank list (here: gen tokens = num_gens * block per
        # rank). Passing only the local ``[num_tokens]`` desyncs the phase-flip
        # barrier across ranks (hang / "unspecified launch failure"). Fall back to
        # the local count for single-rank / non-ADP runs where no list is threaded.
        moe_all_rank_num_tokens = (
            all_rank_num_tokens if all_rank_num_tokens is not None else [num_tokens]
        )
        # The draft captured-context MoE must mirror the target DeepseekV4MoE's TP
        # reduction policy. Under attention DP each rank is data-parallel (owns a
        # distinct set of requests) and needs no cross-rank reduction; but under
        # plain tensor parallelism (attention_dp off, tp_size > 1) the expert-sharded
        # MoE output must be all-reduced across ranks -- exactly what the target MoE
        # does (enable_allreduce = not (POST_MOE_FUSION or tp_size == 1)). Previously
        # this was hard-coded to False, which dropped the reduction on the non-ADP
        # path, corrupting the draft block proposals and roughly halving DSpark
        # acceptance length whenever attention_dp was disabled.
        moe_enable_allreduce = (
            not self.model_config.mapping.enable_attention_dp
            and self.model_config.mapping.tp_size > 1
        )
        local = defer_out and self.model_config.mapping.enable_attention_dp
        # A non-split entry or final head needs the backend's fused top-k reduction.
        local_fold = local and split and next_split
        unfinalized = defer_out and not local and _moe_finalizes_in_boundary(stage.mlp)
        # SM107, at most 8 rows: the routed part on the fused router launch + the CuTe pair (None: the module runs)
        cute_moe = (
            _draft_moe_cute_partial(
                stage.mlp, layer_input.reshape(num_tokens, hidden), self._draft_lamport
            )
            if unfinalized and moe_enable_allreduce
            else None
        )
        # Attention DP on SM107: the MoE may hand on its (shared, routed) pair (`MoeSharedAdd`), which the post
        # mapping below adds in its own launch.
        pair_post = (
            not defer_out
            and not moe_enable_allreduce
            and get_sm_version() == 107
            and 0 < num_tokens <= self._pair_post_max_rows
        )
        if cute_moe is None:
            moe_out = stage.mlp(
                layer_input.reshape(num_tokens, hidden),
                input_ids=moe_input_ids,
                all_rank_num_tokens=moe_all_rank_num_tokens,
                final_all_reduce_params=AllReduceParams(
                    enable_allreduce=moe_enable_allreduce and not defer_out
                ),
                do_finalize=not unfinalized,
                **({"defer_moe_fold": True} if local_fold or pair_post else {}),
            )
        if defer_out:
            if cute_moe is not None:
                moe_out = cute_moe
            elif unfinalized:
                # The boundary sums the expert rows and the shared output in FP32 and rounds once.
                shared, fc2, scales, perm = moe_out
                moe_out = MoeUnfinalized(
                    shared=shared.reshape(num_tokens, hidden),
                    fc2=fc2,
                    scales=scales.view(num_tokens, -1),
                    perm=perm.view(num_tokens, -1),
                )
            elif isinstance(moe_out, torch.Tensor):
                moe_out = moe_out.reshape(num_tokens, hidden)
            # The next boundary consumes the partial and the matching FFN coefficients.
            return (
                residual,
                ffn_pre,
                DSparkDeferredMoe(
                    moe_out,
                    post_mix,
                    comb_mix,
                    ffn_coeff_event,
                    stage._mhc_fused_allreduce() if moe_enable_allreduce else None,
                ),
            )
        if ffn_coeff_event is not None:
            torch.cuda.current_stream().wait_event(ffn_coeff_event)
        if isinstance(moe_out, MoeSharedAdd):
            hc = stage.hc_ffn.mult
            h = mhc_post_update(
                moe_out,
                residual.reshape(num_tokens, hc, hidden),
                post_mix.reshape(num_tokens, hc),
                comb_mix.reshape(num_tokens, hc, hc),
            ).view(T, block, hc, hidden)
            return (h, ffn_pre) if pre_mix is not None else h
        moe_out = moe_out.reshape(T, block, hidden)
        h = stage.hc_ffn.post_mapping(
            x=moe_out, residual=residual, post_layer_mix=post_mix, comb_res_mix=comb_mix
        )
        return (h, ffn_pre) if pre_mix is not None else h

    def forward(
        self,
        main_hidden: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        start_pos: int,
        *,
        kv_windows: Optional[torch.Tensor] = None,
        kv_pages: Optional[tuple[torch.Tensor, ...]] = None,
        block_tables: Optional[torch.Tensor] = None,
        capacities: Optional[torch.Tensor] = None,
        valid_len: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
        return_confidence: bool = False,
        return_logits: bool = False,
        all_rank_num_tokens: Optional[List[int]] = None,
    ) -> tuple:
        """Full block-draft forward: chain the ``num_stages`` DSpark stages.

        Mirrors the reference ``Transformer.forward_spec`` (generation path,
        ``start_pos > 0``): ``forward_embed`` builds the block input + captured
        context, each stage runs the captured-context backbone, and
        ``forward_head`` emits the block draft tokens + per-position confidence.

        Args:
            main_hidden: ``[T, num_capture * hidden]`` captured target context.
            bonus_token_ids: ``[T]`` last accepted token per request.
            start_pos: absolute decode position (must be > 0).
            kv_windows: optional persistent per-stage rolling captured-context KV
                windows ``[T, num_stages, window_size, head_dim]`` owned by the
                worker; updated in place each call. ``None`` allocates fresh zero
                windows (single-shot golden / test path).
            valid_len: written history per request. With managed pages, omission
                assumes the available window up to ``start_pos`` is populated.
        Returns:
            ``(draft_tokens [T, block], confidence [T, block] or None)``.
        """
        assert start_pos > 0, "DSpark draft runs at generation (start_pos > 0)"
        if kv_pages is not None:
            positions = torch.full(
                (bonus_token_ids.shape[0],),
                start_pos,
                dtype=torch.long,
                device=bonus_token_ids.device,
            )
            if valid_len is None:
                valid_len = positions.clamp(max=int(self._attn_params["window_size"]))
            return self.forward_batched(
                main_hidden,
                bonus_token_ids,
                positions,
                kv_pages=kv_pages,
                block_tables=block_tables,
                capacities=capacities,
                valid_len=valid_len,
                temperature=temperature,
                return_confidence=return_confidence,
                return_logits=return_logits,
                all_rank_num_tokens=all_rank_num_tokens,
            )
        if getattr(self.mtp_layers[0], "_dspark_attn", None) is None:
            raise RuntimeError(
                "DSpark attention weights are not bound; load the draft checkpoint with "
                "load_weights(weights) before running the drafter."
            )
        x, main_x, draft_ids = self.forward_embed(main_hidden, bonus_token_ids)
        main_x = main_x.unsqueeze(1)  # [T, 1, hidden] for the MQA K/V projection
        freqs_cis = self._dspark_freqs_table(x.device)
        moe_input_ids = draft_ids.reshape(-1)

        h = x
        pre_mix = self._initial_pre_mix(x)
        for s, stage in enumerate(self.mtp_layers):
            stage_window = kv_windows[:, s] if kv_windows is not None else None
            h = self._forward_stage(
                stage,
                h,
                main_x,
                start_pos,
                freqs_cis,
                moe_input_ids,
                stage_window,
                all_rank_num_tokens=all_rank_num_tokens,
                pre_mix=pre_mix,
            )
            if self.uses_lagged_pre:
                h, pre_mix = h

        return self.forward_head(
            h,
            bonus_token_ids,
            temperature=temperature,
            return_confidence=return_confidence,
            return_logits=return_logits,
            pre_mix=pre_mix,
        )

    def forward_batched(
        self,
        main_hidden: Optional[torch.Tensor],
        bonus_token_ids: torch.Tensor,
        start_pos: torch.Tensor,
        *,
        kv_windows: Optional[torch.Tensor] = None,
        slots: Optional[torch.Tensor] = None,
        kv_pages: Optional[tuple[torch.Tensor, ...]] = None,
        block_tables: Optional[torch.Tensor] = None,
        capacities: Optional[torch.Tensor] = None,
        valid_len: Optional[torch.Tensor] = None,
        temperature: float = 0.0,
        return_confidence: bool = False,
        return_logits: bool = False,
        all_rank_num_tokens: Optional[List[int]] = None,
        main_x: Optional[torch.Tensor] = None,
        next_tokens: bool = False,
        windows_ready: Optional[torch.cuda.Event] = None,
        main_kv_written: bool = False,
        main_x_rows: Optional[torch.Tensor] = None,
    ) -> tuple:
        """CUDA-graph-safe batched block-draft forward (all gen requests at once).

        Same computation as :meth:`forward`, but every host-int / data-dependent
        operation is tensorized so the whole path can be captured into the target's
        CUDA graph (DSpark is a one-engine drafter — its worker runs inside the
        graph). ``start_pos`` is a ``[G]`` tensor (one absolute decode position per
        gen request); the rolling captured-context windows are written/read through
        ``slots`` into the worker-owned ``kv_windows`` buffer; RoPE phases are
        gathered from a fixed table. ``forward_head`` always proposes the full
        block; ``return_confidence`` only adds a fixed-shape scoring matmul, so
        both settings stay capturable.

        Args:
            main_hidden: ``[G, num_capture * hidden]`` captured target context.
            bonus_token_ids: ``[G]`` last accepted token per gen request.
            start_pos: ``[G]`` int tensor of absolute decode positions (> 0).
            kv_windows: ``[N, num_stages, window_size, head_dim]`` persistent rolling
                windows; written in place through ``slots``.
            slots: ``[G]`` int tensor mapping each request to its ``kv_windows`` row.
            valid_len: ``[G]`` count of actually written rolling-window entries.
            main_x: ``project_captured(main_hidden)`` when the caller already has it
                (``main_hidden`` is then unused).
            next_tokens: A fused Markov chain also writes the next step's input tokens
                (:meth:`take_next_new_tokens`).
            windows_ready: Event after a side stream writes the history; the first stage waits.
            main_kv_written: Marks prewritten main-KV frames for the TP attention path.
            main_x_rows: Optional bonus-row indices into the projected context in main_x.
        Returns:
            ``(draft_tokens [G, block], confidence [G, block] or None)``.
        """
        if getattr(self.mtp_layers[0], "_dspark_attn", None) is None:
            raise RuntimeError(
                "DSpark attention weights are not bound; load the draft checkpoint with "
                "load_weights(weights) before running the drafter."
            )
        freqs_cis = self._dspark_freqs_table(bonus_token_ids.device)
        block_inputs = None
        stage0 = rope_table = None
        rows = bonus_token_ids.shape[0] * self.block_size
        use_tp_attention = (
            self._tp_attention_ready and valid_len is not None and 0 < rows <= _TP_ATTN_ROW_LIMIT
        )
        if (
            bonus_token_ids.is_cuda
            and IS_CUTLASS_DSL_AVAILABLE
            and _get_dspark_arch_str() is not None
            and self.embed_tokens.tp_size == 1
        ):
            if (
                use_tp_attention
                and self.uses_lagged_pre
                and self._stage0_table is not None
                and get_sm_version() == 103
            ):
                table = self._stage0_table_for(bonus_token_ids.shape[0], rows)
                if table is not None:
                    from .dspark_stage0_table import stage0_block_inputs

                    fused = stage0_block_inputs(
                        table,
                        bonus_token_ids,
                        start_pos,
                        self.embed_tokens.weight,
                        freqs_cis,
                        self.noise_token_id,
                        self.block_size,
                        self.hc_mult,
                    )
                    if fused is not None:
                        block_inputs, stage0, rope_table = fused
            if block_inputs is None:
                block_inputs = dspark_draft_block_inputs(
                    bonus_token_ids,
                    start_pos,
                    self.embed_tokens.weight,
                    freqs_cis,
                    block_size=self.block_size,
                    noise_token_id=self.noise_token_id,
                    hc_mult=self.hc_mult,
                    pre_mix=self.uses_lagged_pre,
                )
        skip_bonus = block_inputs is not None and main_kv_written and use_tp_attention
        if skip_bonus:
            main_x = None
        elif main_x_rows is not None:
            assert main_x is not None
            main_x = main_x.index_select(0, main_x_rows)
        if block_inputs is None:
            x, main_x, draft_ids = self.forward_embed(main_hidden, bonus_token_ids, main_x)
            rope_metadata = _prepare_dspark_attention_rope(start_pos, self.block_size, freqs_cis)
            pre_mix = self._initial_pre_mix(x)
        else:
            x, draft_ids, rope_metadata, pre_mix = block_inputs
            if main_x is None and not skip_bonus:
                main_x = self.project_captured(main_hidden)
        if main_x is not None:
            main_x = main_x.unsqueeze(1)  # [G, 1, hidden] for the MQA K/V projection
        moe_input_ids = draft_ids.reshape(-1)
        tp_step = None
        if use_tp_attention:
            table = (
                self._stage0_table_for(x.shape[0], rows)
                if stage0 is None and block_inputs is not None
                else None
            )
            if table is not None:
                from .dspark_stage0_table import stage0_gather

                blk_freqs = torch.view_as_real(rope_metadata[1]).reshape(rows, -1, 2)
                q0, block0, rope_table, coeffs = stage0_gather(
                    table, bonus_token_ids, blk_freqs, self.noise_token_id, self.block_size
                )
                stage0 = (q0, block0, coeffs)
            tp_step = self._tp_attention_step(rope_metadata, rope_table)
        defer_stages = not return_confidence and self._fuses_moe_boundary(rows)
        defer_head = defer_stages
        local_boundary = not return_confidence and self._fuses_local_moe_boundary(x, rows)
        if local_boundary:
            from ..kernels.blackwell.mhc.mhc_boundary import POST_UPDATE_MAX_TOKENS

            # Above the single-pass limit a fused post update would change
            # the next stage's coefficient reduction. The head has no such GEMM.
            defer_stages = rows <= POST_UPDATE_MAX_TOKENS
            defer_head = True

        ring_attention_metadata = (
            _dspark_ring_attention_metadata(
                slots, start_pos, valid_len, int(self._attn_params["window_size"])
            )
            if block_tables is None and valid_len is not None and IS_CUTLASS_DSL_AVAILABLE
            else None
        )
        h = x
        deferred = None
        for s, stage in enumerate(self.mtp_layers):
            defer = defer_head if s == len(self.mtp_layers) - 1 else defer_stages
            stage_window = (
                kv_pages[s][:, 0, 0] if kv_pages is not None else kv_windows[:, s]
            )  # [N, window_size, head_dim]
            h = self._forward_stage(
                stage,
                h,
                main_x,
                start_pos,
                freqs_cis,
                moe_input_ids,
                stage_window,
                slots,
                valid_len,
                all_rank_num_tokens=all_rank_num_tokens,
                pre_mix=pre_mix,
                rope_metadata=rope_metadata,
                page_tables=block_tables,
                page_capacities=capacities,
                tp_step=tp_step,
                deferred_in=deferred,
                defer_out=defer,
                next_split=(
                    local_boundary
                    and defer
                    and s + 1 < len(self.mtp_layers)
                    and self.mtp_layers[s + 1]._mhc_split(rows)
                ),
                ring_attention_metadata=ring_attention_metadata,
                windows_ready=windows_ready if s == 0 else None,
                main_kv_written=main_kv_written,
                stage0=stage0 if s == 0 else None,
            )
            if defer:
                h, pre_mix, deferred = h
            elif self.uses_lagged_pre:
                h, pre_mix = h

        return self.forward_head(
            h,
            bonus_token_ids,
            temperature=temperature,
            return_confidence=return_confidence,
            return_logits=return_logits,
            pre_mix=pre_mix,
            deferred=deferred,
            all_rank_num_tokens=all_rank_num_tokens,
            next_tokens=next_tokens,
        )

    def take_next_new_tokens(self) -> Optional[torch.Tensor]:
        """``[G, block + 1]`` int32 ``[bonus, drafts]`` from the fused Markov chain of the last
        ``forward_batched(next_tokens=True)`` (None otherwise), handed out once."""
        tokens = self._compact_tp_argmax.next_new_tokens
        self._compact_tp_argmax.next_new_tokens = None
        return tokens

    def _fuses_local_moe_boundary(self, x: torch.Tensor, rows: int) -> bool:
        """Fold the draft post update into the next stage or the final local norm."""
        return (
            self.uses_lagged_pre
            and IS_CUTLASS_DSL_AVAILABLE
            # The PyTorch fallback rounds to BF16 before multiplying the norm weight.
            and IS_FLASHINFER_AVAILABLE
            and x.is_cuda
            and self.model_config.mapping.enable_attention_dp
            and x.dtype == torch.bfloat16
            and x.shape[-2:] == (4, 5120)
            and 64 <= rows <= 1536
            and torch.cuda.get_device_capability(x.device) == (10, 3)
            and type(self.mtp_layers[-1].markov_head) in (type(None), VanillaMarkov)
            and type(self.mtp_layers[-1].norm) is RMSNorm
            and not self.mtp_layers[-1].norm.use_cuda_tile
            and not self.mtp_layers[-1].norm.use_gemma
            and self.mtp_layers[-1].norm.weight.dtype == torch.bfloat16
        )

    def _fuses_moe_boundary(self, rows: int) -> bool:
        """Whether each draft MoE output is all-reduced and post-mapped by the next boundary.

        Needs plain TP with the in-boundary one-shot all-reduce and split boundaries for these
        rows.
        """
        if not self.uses_lagged_pre:
            return False
        # The fused last boundary forms only the normalized hidden; gated and RNN Markov heads
        # read the collapse.
        if type(self.mtp_layers[-1].markov_head) not in (type(None), VanillaMarkov):
            return False
        mapping = self.model_config.mapping
        if mapping.enable_attention_dp or mapping.tp_size < 2:
            return False
        return all(
            stage._mhc_split(rows) and stage._mhc_fused_allreduce() is not None
            for stage in self.mtp_layers
        )

    def _initial_pre_mix(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        """V4.1 seeds the lagged input mix with a one-hot on residual stream 0."""
        if not self.uses_lagged_pre:
            return None
        pre_mix = torch.zeros(
            (*hidden_states.shape[:-1], 1),
            dtype=torch.float32,
            device=hidden_states.device,
        )
        pre_mix[..., 0, :] = 1.0
        return pre_mix

    def run_moe_lockstep_noop(
        self, all_rank_num_tokens: Optional[List[int]], device: torch.device
    ) -> None:
        """Cross the FUSED_COMM MoE NVLink barrier the same number of times as
        gen-bearing ranks, for an EP rank whose local draft batch is empty.

        DeepGEMM MegaMoE (``scheduler_kind == FUSED_COMM``) synchronizes EP ranks
        with an in-kernel phase-flip NVLink barrier that flips on every kernel
        call, so every rank must invoke the MoE the same number of times or the
        barrier desyncs (hang / "unspecified launch failure"). In the DSpark
        draft only the MoE carries a cross-rank barrier (the captured-context
        attention and the markov/confidence heads are per-rank), so a rank with
        zero local generation requests replays just the per-stage MoE call with a
        single 1-row dummy (its entry in ``all_rank_num_tokens`` is ``1``). The
        scheduler runs its ``max``-derived chunk count, slicing this rank to the
        1 dummy row and zero-padding the remaining chunks, keeping the barrier
        lockstep. No-op when there is no cross-rank work (single-rank / non-ADP,
        or every rank is empty).
        """
        if all_rank_num_tokens is None or max(all_rank_num_tokens) == 0:
            return
        hidden = self.config.hidden_size
        # Use a 1-row dummy, NOT a 0-row tensor: DeepseekV4MoE's router /
        # shared-expert dense GEMMs reject a 0-row input (cuBLAS
        # CUBLAS_STATUS_INVALID_VALUE). The paired ``all_rank_num_tokens`` encodes
        # 1 for this rank, so the FUSED_COMM scheduler slices to this 1 dummy row
        # and still launches ``num_chunks`` cross-rank barrier crossings in
        # lockstep with the gen-bearing ranks.
        dummy_x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
        dummy_ids = torch.zeros((1,), dtype=torch.long, device=device)
        for stage in self.mtp_layers:
            stage.mlp(
                dummy_x,
                input_ids=dummy_ids,
                all_rank_num_tokens=all_rank_num_tokens,
                final_all_reduce_params=AllReduceParams(enable_allreduce=False),
                do_finalize=True,
            )

    def forward_head(
        self,
        block_hidden: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        *,
        temperature: float = 0.0,
        return_confidence: bool = False,
        return_logits: bool = False,
        pre_mix: Optional[torch.Tensor] = None,
        deferred: Optional[DSparkDeferredMoe] = None,
        all_rank_num_tokens: Optional[List[int]] = None,
        next_tokens: bool = False,
    ) -> tuple:
        """Block-draft head: hc_head + norm + lm_head -> markov refine + confidence.

        ``block_hidden`` is the last stage's mHC residual ``[*, block, hc_mult, hidden]``.
        Returns (draft_tokens [*, block], confidence [*, block] or None); with ``return_logits``
        also returns the per-position draft logits [*, block, vocab].
        ``deferred`` supplies the last MoE result for post-mapping, collapse and RMSNorm.
        TP reduces its partial output here. Attention DP supplies a dense local output.
        Only the normalized hidden is available to the head.
        ``all_rank_num_tokens``: every attention-DP rank's draft tokens, for the group's split head.
        ``next_tokens``: see :meth:`forward_batched`.
        """
        last = self.mtp_layers[-1]
        self._compact_tp_argmax.next_new_tokens = None
        if deferred is not None:
            if (
                pre_mix is None
                or (
                    deferred.allreduce is None and not self.model_config.mapping.enable_attention_dp
                )
                or return_confidence
                or type(last.markov_head) not in (type(None), VanillaMarkov)
            ):
                raise ValueError(
                    "A deferred DSpark head needs the pre-mix, a local or TP boundary, no confidence "
                    "scoring and a Markov head that ignores the hidden"
                )
            if deferred.coeff_event is not None:
                torch.cuda.current_stream().wait_event(deferred.coeff_event)
            *lead, hc, hidden = block_hidden.shape
            rows = block_hidden.numel() // (hc * hidden)
            if deferred.allreduce is None:
                from ..attention.kernels.blackwell.dspark.head_post_norm import (
                    dspark_head_post_norm,
                )

                assert isinstance(deferred.x, torch.Tensor)
                normalized = dspark_head_post_norm(
                    deferred.x,
                    block_hidden.reshape(rows, hc, hidden),
                    deferred.post_mix,
                    deferred.comb_mix,
                    pre_mix,
                    last.norm.weight,
                    last.norm.variance_epsilon,
                )
            else:
                assert isinstance(deferred.x, (torch.Tensor, MoeUnfinalized))
                _, normalized = mhc_allreduce_post_collapse_norm(
                    deferred.x,
                    block_hidden.reshape(rows, hc, hidden),
                    deferred.post_mix,
                    deferred.comb_mix,
                    pre_mix,
                    last.norm.weight,
                    last.norm.variance_epsilon,
                    deferred.allreduce,
                    # Only the normalized output is used at this boundary.
                    store_residual=get_sm_version() != 103,
                )
            h = normalized = normalized.view(*lead, hidden)
        elif self.uses_lagged_pre:
            if pre_mix is None:
                raise ValueError("V4.1 DSpark head requires the final FFN pre-mix")
            h = last.hc_ffn.collapse(block_hidden, pre_mix)
            normalized = last.norm(h)
        else:
            h = last.hc_head(block_hidden)
            normalized = last.norm(h)
        if (
            not return_confidence
            and self.uses_lagged_pre
            and is_full_vocab_head(self.lm_head, last.markov_head)
        ):
            compact = self._compact_tp_argmax.try_propose(
                self.lm_head,
                last.markov_head,
                normalized,
                bonus_token_ids,
                block_size=self.block_size,
                temperature=temperature,
                return_logits=return_logits,
                all_rank_num_tokens=all_rank_num_tokens,
                next_tokens=next_tokens,
            )
            if compact is not None:
                return compact, None
        confidence_hidden = h if return_confidence and last.confidence_head is not None else None
        base_logits = self.lm_head(normalized)
        if (
            self.uses_lagged_pre
            and return_logits
            and not return_confidence
            and temperature <= 0.0
            and type(last.markov_head) is VanillaMarkov
            and not torch.is_grad_enabled()
        ):
            from ..speculative.dspark_markov_logits import try_markov_logits

            fused = try_markov_logits(
                base_logits,
                bonus_token_ids,
                last.markov_head.markov_w1.weight,
                last.markov_head.markov_w2.weight,
                table=self._markov_table,
            )
            if fused is not None:
                tokens, corrected = fused
                logger.info_once(
                    f"[DSpark] fused Markov logits for {tuple(base_logits.shape)}: "
                    f"{base_logits.dtype} base, {corrected.dtype} output, "
                    f"table={self._markov_table is not None and base_logits.shape[0] == 1}",
                    key=f"dspark_markov_logits_{base_logits.shape[0]}",
                )
                return tokens, None, corrected
        proposal_hidden = normalized if self.confidence_uses_normalized_hidden else h
        return dspark_propose(
            base_logits,
            bonus_token_ids=bonus_token_ids,
            block_hidden=proposal_hidden,
            markov_head=last.markov_head,
            confidence_head=last.confidence_head,
            block_size=self.block_size,
            temperature=temperature,
            return_confidence=return_confidence,
            return_logits=return_logits,
            confidence_hidden=confidence_hidden,
        )

    def _bind_bf16_attn_projections(self, weights: Dict) -> None:
        """Bind the captured-context attention projections as BF16 tensors.

        Dequantizes the raw ``mtp.{s}.attn.*`` checkpoint tensors with the
        checkpoint's FP8 block size and disables the FP8 projection paths of
        :meth:`_bind_attn_projections`. Scalar attention reads the BF16 query
        weights. Batched attention DP uses the cached MXFP8 operands when available.
        Only :meth:`post_load_weights` calls this, and only when the BF16
        backend is selected.
        """
        self._cache_mxfp8_weights(weights)
        for stage_id, stage in enumerate(self.mtp_layers):
            prefix = f"mtp.{stage_id}.attn."
            device = stage.input_layernorm.weight.device

            def dequant(name: str) -> torch.Tensor:
                weight = weights[f"{prefix}{name}.weight"].to(device)
                scale = weights[f"{prefix}{name}.scale"].to(device)
                return self._block_dequant(weight, scale, block=self.checkpoint_fp8_block_size)

            stage._dspark_context_wkv_slice = None
            attn = _DSparkAttentionWeights(
                wq_a=dequant("wq_a"),
                q_norm_w=weights[f"{prefix}q_norm.weight"].to(
                    device=device, dtype=torch.bfloat16, copy=True
                ),
                wq_b=dequant("wq_b"),
                wkv=dequant("wkv"),
                kv_norm_w=weights[f"{prefix}kv_norm.weight"].to(
                    device=device, dtype=torch.bfloat16
                ),
                wo_a=dequant("wo_a"),
                wo_b=dequant("wo_b"),
                attn_sink=weights[f"{prefix}attn_sink"].to(
                    device=device, dtype=torch.float32, copy=True
                ),
                qkv_proj=None,
                o_a_proj=None,
                o_a_scale=None,
                o_a_dequant=None,
                use_fused_output_projection=False,
                use_fused_qkv_input_projection=False,
                use_fused_q_input_projection=False,
            )
            if self._backfill_wkv_weight is not None:
                # The stacked KV tensors below own the remaining two views.
                for key in ("wq_a", "q_norm_w", "wq_b", "wo_a", "wo_b", "attn_sink"):
                    attn[key] = stage._dspark_attn[key].copy_(attn[key])
            stage._dspark_attn = attn
        self._context_wkv_fp8 = None
        self._pack_backfill_wkv_weights()
        self._cache_fp8_prep_weights(weights)

    def _bind_attn_projections(self) -> None:
        """Bind loaded MLA modules to the DSpark attention functional path.

        DeepSeek-V4 loads q_a+wkv as one block-scaled FP8 ``Linear`` and keeps
        o_a as a grouped FP8 weight. Reusing those objects avoids a second BF16
        copy of every attention projection and preserves the Rubin CuTe DSL
        weight/scale layouts produced by ``Linear.transform_weights``.
        """
        expected_heads = self._attn_params["n_heads"]
        expected_groups = self._attn_params["n_groups"]
        head_dim = self._attn_params["head_dim"]
        for stage in self.mtp_layers:
            attn = stage.self_attn
            if attn.num_heads_tp != expected_heads or attn.n_local_groups != expected_groups:
                raise ValueError(
                    "DSpark FP8 attention requires unsharded attention projections; "
                    f"got {attn.num_heads_tp} heads and {attn.n_local_groups} groups, "
                    f"expected {expected_heads} heads and {expected_groups} groups. "
                    "Enable attention DP (or use TP=1)."
                )
            qkv_in_features = attn.kv_a_proj_with_mqa.in_features
            q_lora_rank = attn.q_a_layernorm.weight.shape[0]
            # Every WKV consumer slices the trailing head_dim columns after q_lora_rank.
            qkv_out_features = attn.kv_a_proj_with_mqa.out_features
            if qkv_out_features != q_lora_rank + head_dim:
                raise ValueError(
                    "DSpark fused q_a+wkv projection must have q_lora_rank + head_dim = "
                    f"{q_lora_rank} + {head_dim} outputs, got {qkv_out_features}"
                )
            use_fused_qkv_input_projection = _can_use_fused_fp8_input_projection(
                attn.kv_a_proj_with_mqa, qkv_in_features
            )
            use_fused_q_input_projection = _can_use_fused_fp8_input_projection(
                attn.q_b_proj, q_lora_rank
            )
            if use_fused_qkv_input_projection or use_fused_q_input_projection:
                from ..custom_ops.dspark_rmsnorm_rope_custom_op import (
                    precompile_dspark_fp8_input_fusions,
                )

                precompile_dspark_fp8_input_fusions(
                    qkv_in_features if use_fused_qkv_input_projection else None,
                    q_lora_rank if use_fused_q_input_projection else None,
                    self._attn_params["eps"],
                )
            stage._dspark_context_wkv_slice = None
            if not use_fused_qkv_input_projection:
                projection = attn.kv_a_proj_with_mqa
                projection.prepare_output_slice(q_lora_rank, q_lora_rank + head_dim)
                stage._dspark_context_wkv_slice = (projection, q_lora_rank, q_lora_rank + head_dim)
            stage._dspark_attn = _DSparkAttentionWeights(
                wq_a=None,
                q_norm_w=attn.q_a_layernorm.weight,
                wq_b=attn.q_b_proj,
                wkv=None,
                kv_norm_w=attn.kv_a_layernorm.weight,
                wo_a=None,
                wo_b=attn.o_b_proj,
                attn_sink=attn.mqa.attn_sink,
                qkv_proj=attn.kv_a_proj_with_mqa,
                o_a_proj=attn.o_a_proj,
                o_a_scale=attn.o_a_proj_scale,
                o_a_dequant=attn.o_a_proj_dequant,
                use_fused_output_projection=_can_use_fused_fp8_output_projection(
                    attn.o_b_proj,
                    attn.o_a_proj,
                    attn.n_local_groups,
                    attn.o_a_proj.shape[1],
                ),
                use_fused_qkv_input_projection=use_fused_qkv_input_projection,
                use_fused_q_input_projection=use_fused_q_input_projection,
            )
        # Context seeding needs only the trailing WKV rows of each stage.
        self._context_wkv_fp8 = (
            _stack_fp8_projection_output_rows(
                [stage.self_attn.kv_a_proj_with_mqa for stage in self.mtp_layers],
                head_dim,
            )
            if self.mtp_layers
            and all(
                stage._dspark_attn["use_fused_qkv_input_projection"] for stage in self.mtp_layers
            )
            else None
        )

    def _project_context_wkv_stage(
        self,
        main_x: torch.Tensor,
        stage_id: int,
        projected_wkv: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Select a stacked context projection or evaluate one stage's WKV."""
        if projected_wkv is not None:
            return projected_wkv[..., stage_id, :]
        stage = self.mtp_layers[stage_id]
        context_slice = getattr(stage, "_dspark_context_wkv_slice", None)
        if context_slice is not None:
            projection, start, end = context_slice
            return projection.forward_slice(main_x, start, end)
        attn = stage._dspark_attn
        if attn.get("qkv_proj") is not None:
            head_dim = int(self._attn_params["head_dim"])
            return attn["qkv_proj"](main_x)[..., -head_dim:]
        return F.linear(main_x, attn["wkv"])

    def _project_context_wkv(self, main_x: torch.Tensor) -> Optional[torch.Tensor]:
        """Quantize once and project every stage's WKV with one stacked GEMM."""
        if self._context_wkv_fp8 is None:
            return None
        rows = main_x.reshape(-1, main_x.shape[-1])
        input_fp8, input_scale = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(rows)
        weight, weight_scale = self._context_wkv_fp8
        output = torch.ops.trtllm.cute_dsl_dspark_context_wkv_gemm_rubin(
            input_fp8, weight, input_scale, weight_scale
        )
        head_dim = self._attn_params["head_dim"]
        return output.view(*main_x.shape[:-1], len(self.mtp_layers), head_dim)


class DSv4DSparkForCausalLM(nn.Module):
    """One-engine draft wrapper for DSpark (mirrors ``DFlashForCausalLM``).

    Wraps :class:`DSv4DSparkDraftModel` (the ``n_mtp_layers``-stage ``mtp.*`` backbone)
    for the single-engine external-drafter flow: created by ``get_draft_model``,
    appended to the target's epilogue, and driven by ``DSv4DSparkWorker``.

    ``embed_tokens`` / ``lm_head`` are shared with the target model
    (:meth:`load_weights_from_target_model`). The draft weights live in the SAME
    checkpoint under ``mtp.*``; :meth:`load_weights` remaps them
    (``remap_dspark_draft_keys``), loads via ``DeepseekV4WeightLoader``, runs the
    fp8 ``post_load_weights`` transforms, and caches the bf16 captured-context
    attention weights from the in-memory state dict.
    """

    draft_model_cls = DSv4DSparkDraftModel

    def __init__(
        self,
        draft_config,
        aux_stream_dict=None,
        num_stages=None,
        block_size=None,
        draft_moe_selection: Optional[MoESelection] = None,
        *,
        draft_model_cls: type[DSv4DSparkDraftModel] | None = None,
    ):
        super().__init__()
        self.dspark_model = (draft_model_cls or self.draft_model_cls)(
            draft_config,
            aux_stream_dict,
            num_stages=num_stages,
            block_size=block_size,
            draft_moe_selection=draft_moe_selection,
        )
        # Generic handles expected by the loader / weight mappers.
        self.model = self.dspark_model
        self.model_config = draft_config
        self.config = draft_config.pretrained_config
        # Worker-facing interface (the worker receives this wrapper as
        # ``draft_model`` and calls forward()/reads these properties and scalars).
        self.num_stages = self.dspark_model.num_stages
        self._attn_params = self.dspark_model._attn_params
        self.lm_head = None  # shared from the target (load_weights_from_target_model)
        self.logits_processor = None  # set by the caller after construction

    @property
    def block_size(self):
        return self.dspark_model.block_size

    @property
    def embed_tokens(self):
        return self.dspark_model.embed_tokens

    @property
    def supports_greedy_token_reuse(self) -> bool:
        """Whether the V4.1 head samples the shared, complete vocabulary."""
        model = self.dspark_model
        return model.uses_lagged_pre and is_full_vocab_head(
            model.lm_head, model.mtp_layers[-1].markov_head
        )

    @property
    def checkpoint_key_prefixes(self) -> tuple[str, ...]:
        """Checkpoint key prefixes that :meth:`load_weights` reads; the model loader passes it only these keys."""
        return tuple(f"mtp.{stage}." for stage in range(self.num_stages))

    def forward(self, main_hidden, bonus_token_ids, start_pos, **kwargs):
        return self.dspark_model.forward(main_hidden, bonus_token_ids, start_pos, **kwargs)

    def forward_batched(self, main_hidden, bonus_token_ids, start_pos, **kwargs):
        """CUDA-graph-safe batched draft forward (delegates to the draft model)."""
        return self.dspark_model.forward_batched(main_hidden, bonus_token_ids, start_pos, **kwargs)

    def take_next_new_tokens(self) -> Optional[torch.Tensor]:
        return self.dspark_model.take_next_new_tokens()

    def run_moe_lockstep_noop(self, all_rank_num_tokens, device):
        """Empty-batch MoE barrier lockstep (delegates to the draft model)."""
        return self.dspark_model.run_moe_lockstep_noop(all_rank_num_tokens, device)

    def write_context_windows(self, main_hidden, positions, stage_windows):
        """Seed / back-fill the rolling KV windows (delegates to the draft model)."""
        return self.dspark_model.write_context_windows(main_hidden, positions, stage_windows)

    def project_captured_rows(self, captured, row_index):
        return self.dspark_model.project_captured_rows(captured, row_index)

    def prepare_greedy_proposals(self):
        return self.dspark_model.prepare_greedy_proposals()

    def prepare_markov_table(self) -> None:
        return self.dspark_model.prepare_markov_table()

    def prewarm_greedy_proposals(self, max_rows: int) -> int:
        return self.dspark_model.prewarm_greedy_proposals(max_rows)

    def set_markov_position_op(self, op) -> None:
        """Hand the greedy proposal loop a target's one-launch Markov position (``CompactTPArgmax.w2_argmax``), or
        None for the loop's two launches. Load time, before the first draft step."""
        self.dspark_model._compact_tp_argmax.w2_argmax = op

    def set_markov_chain_op(self, op) -> None:
        """Hand the greedy proposal loop a target's persistent Markov block (``CompactTPArgmax.markov_chain``: every
        position in one launch, the loop's ids), or None for the loop. Load time, before the first draft step."""
        self.dspark_model._compact_tp_argmax.markov_chain = op

    def set_projection_gemm_op(self, op) -> None:
        """Hand the draft's attention projections (wq_b, the grouped wo_a) a target's small-M BF16 GEMM op, or None
        for the stock calls. Load time, before the first draft step."""
        self.dspark_model._projection_gemm = op

    def set_pair_post_max_rows(self, rows: int) -> None:
        """Rows up to which an SM107 attention-DP draft stage adds its MoE pair inside the FFN boundary's post update
        (the same bits). Load time, before the first draft step."""
        self.dspark_model._pair_post_max_rows = int(rows)

    def forks_backfill(self, captured, num_gens, width):
        return self.dspark_model.forks_backfill(captured, num_gens, width)

    def forks_backfill_dp(self, captured, pools):
        return self.dspark_model.forks_backfill_dp(captured, pools)

    def project_backfill_rows(self, captured, rows, all_rows=False):
        return self.dspark_model.project_backfill_rows(captured, rows, all_rows)

    def write_context_windows_batched(
        self, main_hidden, positions, slots, mask, kv_windows, main_x=None, kv=None
    ):
        """Batched + masked window back-fill (delegates to the draft model)."""
        return self.dspark_model.write_context_windows_batched(
            main_hidden, positions, slots, mask, kv_windows, main_x=main_x, kv=kv
        )

    def _prepare_confidence_head_for_load(self, weights: Dict) -> None:
        """Prepare and validate the embedded confidence namespace before loading."""
        last = self.dspark_model.mtp_layers[-1]
        head = last.confidence_head
        prefix = f"mtp_layers.{self.num_stages - 1}.confidence_head."
        module_weights = {
            name[len(prefix) :]: value for name, value in weights.items() if name.startswith(prefix)
        }
        if head is not None and not module_weights:
            # A checkpoint without a trained confidence head still serves static
            # DSpark; drop the untrained head instead of rejecting the load.
            last.confidence_head = head = None
        if head is None:
            if module_weights:
                raise ValueError("DSpark confidence head checkpoint has no constructed head")
            return
        if "proj.bias" in module_weights and head.proj.bias is None:
            # This runs before weight loading and graph capture. Empty storage
            # avoids consuming RNG or reinitializing the existing projection.
            head.proj.bias = nn.Parameter(head.proj.weight.new_empty(head.proj.out_features))
        # The generic V4 loader skips this parameter-free head container and
        # visits its Linear child, so strict validation must run at this seam.
        head._validate_checkpoint_weights(module_weights)

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        """Load the ``mtp.*`` draft weights from the (full) checkpoint dict.

        ``weight_mapper`` is accepted for interface parity with the draft-weight
        loader but unused: DSpark does its own ``mtp.{s}.* -> mtp_layers.{s}.*``
        remap (``remap_dspark_draft_keys``) onto the shared V4 weight loader.
        """
        remapped = remap_dspark_draft_keys(weights, num_stages=self.num_stages)
        self._prepare_confidence_head_for_load(remapped)
        logger.info(
            f"[DSpark] loading {len(remapped)} draft params across {self.num_stages} stages"
        )
        DeepseekV4WeightLoader(self.dspark_model).load_weights(remapped)
        self.dspark_model.post_load_weights(weights)
        logger.info(
            f"[DSpark] draft weight load complete "
            f"(linear_backend={'bf16' if self.dspark_model._use_bf16_linear else 'fp8'})"
        )

    def load_weights_from_target_model(self, target_model):
        """Share the target's embed_tokens / lm_head (DSpark has neither)."""
        if self.dspark_model.embed_tokens is None:
            self.dspark_model.embed_tokens = target_model.model.embed_tokens
        if self.lm_head is None:
            self.lm_head = target_model.lm_head
            self.dspark_model.lm_head = target_model.lm_head

    def write_context_pages(
        self,
        main_hidden: Optional[torch.Tensor],
        positions: torch.Tensor,
        mask: torch.Tensor,
        pools: tuple[torch.Tensor, ...],
        block_tables: torch.Tensor,
        capacities: torch.Tensor,
        *,
        main_x: Optional[torch.Tensor] = None,
        kv: Optional[torch.Tensor] = None,
    ) -> None:
        """Write captured context into manager-owned draft pages."""
        self.dspark_model.write_context_pages(
            main_hidden, positions, mask, pools, block_tables, capacities, main_x=main_x, kv=kv
        )


# ----------------------------------------------------------------------------
# MLA-shaped standalone drafter backbone (Inferact/Kimi-K3-DSpark).
#
# A weight container, not a servable model: nothing here registers with the
# attention backend or the KV cache manager, so the layers have no working
# ``forward``. ``MLADSparkForCausalLM`` runs its own block decode over them.
# Not a ``DeepseekV3`` subclass -- that carries MoE, a fused ``qkv_a_proj``
# switch, quantization and KV-manager registration, none of which apply.
# ----------------------------------------------------------------------------


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def build_dspark_mla_yarn_rope(
    *,
    dim: int,
    base: float,
    scaling_factor: float,
    original_max_position_embeddings: int,
    max_position_embeddings: int,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    mscale: float = 1.0,
    mscale_all_dim: float = 0.0,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """YaRN cos/sin tables for an MLA drafter's ``qk_rope_head_dim`` slice.

    Repacks ``RopeEmbeddingUtils.create_sinusoidal_positions_yarn``, the same HF
    DeepSeek-V2 transcription the drafters are distilled under. NOT reused:
    ``RopeParams.create_rope_const_params()`` pins the fused MLA kernel's GPT-J
    packing and hard-codes ``device='cuda'``.

    ``duplicate_data=True`` though only the first half is read as a complex
    pair: the util's two modes disagree by 1 ulp on 6 of 8224 entries, and the
    duplicated one is what every measured drafter run used.

    Returns ``(cos, sin)``, both ``[max_position_embeddings, dim]`` fp32, with
    the frequency half duplicated so ``rotate_half`` applies.
    """
    # The util returns a flat numpy [pos][slot](cos, sin); split the pair.
    _, packed = RopeEmbeddingUtils.create_sinusoidal_positions_yarn(
        num_pos=max_position_embeddings,
        dim=dim,
        base=base,
        scaling_factor=scaling_factor,
        original_max_position_embeddings=original_max_position_embeddings,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        mscale=mscale,
        mscale_all_dim=mscale_all_dim,
        duplicate_data=True,
    )
    table = torch.from_numpy(packed).reshape(max_position_embeddings, dim, 2)
    return (
        table[..., 0].contiguous().to(device),
        table[..., 1].contiguous().to(device),
    )


def build_dspark_mla_yarn_freqs_cis(*, device: str = "cuda", **kwargs) -> torch.Tensor:
    """The same YaRN table as :func:`build_dspark_mla_yarn_rope`, adjacent-pair.

    Returns ``[max_position_embeddings, dim // 2]`` complex64: the convention the
    fused ``cute_dsl_dspark_rmsnorm_rope`` kernel consumes, where the last dim of
    the rotated slice is read as (re, im) pairs.

    HF DeepSeek de-interleaves and rotates halves instead, writing the same
    values to lanes i and i + dim/2 rather than 2i and 2i+1. That permutation
    cancels inside ``q_rope . k_rope``, so either convention works -- but every
    producer of a rope slice must use the SAME one, and mixing them only shows
    up as lower AL. ``mscale`` rides in the modulus, not the phase.
    """
    cos, sin = build_dspark_mla_yarn_rope(device=device, **kwargs)
    half = cos.shape[-1] // 2
    return torch.complex(cos[..., :half], sin[..., :half]).contiguous()


def apply_dspark_mla_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the trailing ``qk_rope_head_dim`` of ``x`` the HF DeepSeek way.

    ``x`` is ``[..., dim]`` and ``cos``/``sin`` are ``[..., dim]`` already
    gathered at the query positions. HF interleaves the rope slice, so it first
    reshapes ``(d//2, 2) -> transpose -> (d,)`` and only then applies the
    half-split ``rotate_half``; the net rotation is GPT-J style.

    Equal to ``RotaryEmbedding.apply_rotary_pos_emb(..., is_neox=False)`` up to
    an even/odd lane split of its output (checked exactly, max diff 0.0). Kept
    separate because that helper unsqueezes cos/sin itself, so routing through
    it would push a rank contract onto every caller for no numerical gain.
    """
    d = x.shape[-1]
    x = x.reshape(*x.shape[:-1], d // 2, 2).transpose(-1, -2).reshape(*x.shape[:-1], d)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


class K3DsparkMLA(nn.Module):
    """MLA projections for one drafter layer. No attention, no KV registration.

    Head sharding follows :class:`~tensorrt_llm._torch.modules.mla.MLA`: the
    low-rank ``*_a`` projections are replicated (every head reads the same
    latent), ``q_b_proj`` / ``kv_b_proj`` are column-sharded by head and
    ``o_proj`` is row-sharded. Under attention-DP ``tp_size`` collapses to 1,
    which is also why the drafter's latent cache is unsharded.
    """

    def __init__(self, model_config, layer_idx: int):
        super().__init__()
        config = model_config.pretrained_config
        self.layer_idx = layer_idx
        dtype = config.torch_dtype

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        # What the drafter's KV cache stores per token: one MLA latent, no V.
        self.kv_cache_head_dim = self.kv_lora_rank + self.qk_rope_head_dim

        mapping = model_config.mapping
        if mapping.cp_size > 1:
            # MLA's own module folds cp_size into the head split and the o_proj
            # mapping; this drafter does not, and a silently wrong world_size
            # would mis-shard the head projections.
            raise NotImplementedError(
                f"The MLA DSpark drafter does not support context parallelism "
                f"(cp_size={mapping.cp_size})."
            )
        tp_size = mapping.tp_size
        dp_size = 1
        if mapping.enable_attention_dp:
            dp_size = tp_size
            tp_size = 1
        if self.num_heads % tp_size != 0:
            raise ValueError(
                f"DSpark MLA drafter has {self.num_heads} heads, not divisible by tp_size {tp_size}."
            )
        self.num_heads_tp = self.num_heads // tp_size
        attn_mapping = Mapping(
            world_size=mapping.pp_size * dp_size * tp_size,
            tp_size=tp_size,
            pp_size=mapping.pp_size * dp_size,
            rank=mapping.rank,
            gpus_per_node=mapping.gpus_per_node,
            enable_attention_dp=mapping.enable_attention_dp,
        )
        self.mapping = attn_mapping
        # Row-parallel o_proj reduces only when the heads are actually split.
        reduce_output = not mapping.enable_attention_dp and mapping.tp_size > 1

        skip_init = model_config.skip_create_weights_in_init
        self.q_a_proj = Linear(
            self.hidden_size,
            self.q_lora_rank,
            bias=False,
            dtype=dtype,
            skip_create_weights_in_init=skip_init,
        )
        self.q_a_layernorm = RMSNorm(
            hidden_size=self.q_lora_rank, eps=config.rms_norm_eps, dtype=dtype
        )
        self.q_b_proj = Linear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            dtype=dtype,
            mapping=attn_mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            skip_create_weights_in_init=skip_init,
            allreduce_strategy=model_config.allreduce_strategy,
        )
        self.kv_a_proj_with_mqa = Linear(
            self.hidden_size,
            self.kv_cache_head_dim,
            bias=False,
            dtype=dtype,
            skip_create_weights_in_init=skip_init,
        )
        self.kv_a_layernorm = RMSNorm(
            hidden_size=self.kv_lora_rank, eps=config.rms_norm_eps, dtype=dtype
        )
        self.kv_b_proj = Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            dtype=dtype,
            mapping=attn_mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            skip_create_weights_in_init=skip_init,
            allreduce_strategy=model_config.allreduce_strategy,
        )
        self.o_proj = Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            dtype=dtype,
            mapping=attn_mapping,
            tensor_parallel_mode=TensorParallelMode.ROW,
            reduce_output=reduce_output,
            skip_create_weights_in_init=skip_init,
            allreduce_strategy=model_config.allreduce_strategy,
        )

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "K3DsparkMLA holds the drafter's MLA weights for MLADSparkForCausalLM's "
            "block decode; it has no standalone attention path."
        )


class K3DsparkDecoderLayer(DecoderLayer):
    """One drafter layer: MLA projections + dense gated MLP + the two norms."""

    def __init__(self, model_config, layer_idx: int):
        super().__init__()
        config = model_config.pretrained_config
        self.layer_idx = layer_idx
        self.self_attn = K3DsparkMLA(model_config, layer_idx)
        self.mlp = GatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bias=False,
            dtype=config.torch_dtype,
            overridden_tp_size=1 if model_config.mapping.enable_attention_dp else None,
            config=model_config,
            layer_idx=layer_idx,
        )
        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "K3DsparkDecoderLayer is driven by MLADSparkForCausalLM.dflash_forward, "
            "not by the generic decoder loop."
        )


class K3DsparkModel(DecoderModel):
    def __init__(self, model_config):
        super().__init__(model_config)
        config = model_config.pretrained_config
        # The drafter ships its own trained embedding rather than sharing the
        # target's -- verified different weights on Inferact/Kimi-K3-DSpark --
        # so this is loaded from the drafter checkpoint, not overwritten.
        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            mapping=model_config.mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            gather_output=True,
        )
        self.layers = nn.ModuleList(
            [
                K3DsparkDecoderLayer(model_config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "K3DsparkModel is a weight container for the DSpark block decode; "
            "see MLADSparkForCausalLM.dflash_forward."
        )


@register_auto_model("K3DsparkForCausalLM")
class K3DsparkForCausalLM(SpecDecOneEngineForCausalLM[K3DsparkModel, PretrainedConfig]):
    """Registry entry for the MLA DSpark drafter checkpoint.

    The name is the one ``DFlashForCausalLM.__init__`` derives from the
    checkpoint's ``model_type`` ("k3_dspark"), but MLADSparkForCausalLM pins
    ``architectures`` explicitly rather than relying on that derivation --
    the Laguna precedent in ``modeling_dflash.py``.
    """

    def __init__(self, model_config):
        super().__init__(K3DsparkModel(model_config), model_config)


# ----------------------------------------------------------------------------
# Standalone DSpark drafters.
#
# The other DSpark flavour: the drafter ships as its own checkpoint instead of
# living in the target's ``mtp.*`` namespace, so it shares nothing with the
# target but the vocabulary and the captured hidden states. Its block decode is
# DFlash's -- DSpark is DFlash plus a Markov logit bias, a confidence head and
# the shift_label slot convention -- so these subclass ``DFlashForCausalLM`` and
# add exactly those three.
# ----------------------------------------------------------------------------

# Both published drafters (RadixArk/Kimi-K3-DSpark, Inferact/Kimi-K3-DSpark)
# name the head tensors after the submodules that own them: markov_head is a
# VanillaMarkov, confidence_head an AcceptRatePredictor whose linear is ``proj``.
# The bare spellings are kept for drafters exported without that nesting.
_DSPARK_HEAD_WEIGHT_ALIASES = {
    "markov_w1.weight": ("markov_head.markov_w1.weight", "markov_w1.weight"),
    "markov_w2.weight": ("markov_head.markov_w2.weight", "markov_w2.weight"),
    "confidence_proj.weight": ("confidence_head.proj.weight", "confidence_proj.weight"),
    "confidence_proj.bias": ("confidence_head.proj.bias", "confidence_proj.bias"),
}

# Reserve the same initial workspace as DFlash for paged MLA decode.
_MLA_DECODE_WORKSPACE_BYTES = 256 * 1024 * 1024


class _MLABlockFixup(NamedTuple):
    """Layer-invariant state for the MLA block-decode fixup.

    The block's own latents are written into the pool at ``ctx_len + j``. Those
    slots belong to this request -- the draft KV manager adds
    ``max(draft_len, max_total_draft_tokens)`` tokens per generation request each
    step (resource_manager.py:1060) -- and the accepted tokens overwrite them next
    step. Same thing the GQA drafter's TRTLLM backend does.

    In-block causality then leaves query j seeing block keys 0..j, so only the
    strict upper triangle needs fixing up. Every field depends on ctx_len, the
    page table and the block geometry alone, so it is built once per forward.
    """

    pages: torch.Tensor  # [B, block] page holding each block position
    offsets: torch.Tensor  # [B, block] offset of that position inside its page
    valid: torch.Tensor  # [1, block, 1, block] strict upper triangle
    page_tables_i32: torch.Tensor  # kernel operands, cast once
    seq_lens_i32: torch.Tensor  # ctx_len + block_size
    kv_bounds_i32: torch.Tensor  # [B * block] seq_lens repeated per query token


@lru_cache(maxsize=1)
def cute_dsl_mla_decode_unavailability_reason() -> Optional[str]:
    """Return why the cute-dsl MLA decode cannot run here, or None.

    Mirrors ``dflash_trtllm_gen_unavailability_reason``: the op itself only
    reports by raising, and ``attention_backend="CUTEDSL"`` has to fail at
    construction rather than five layers into the first draft step.

    The ``kv_bounds`` probe is not paranoia. The op exists upstream without
    per-token KV bounds, and this backend's whole shape -- one pass over
    context and block, no fixup -- is expressed through them. Without the probe
    the mismatch surfaces as a torch dispatch TypeError at the first draft
    step, naming an argument count rather than a missing kernel feature.
    """
    if (sm := get_sm_version()) not in (100, 103, 107):
        return f"requires SM100, SM103 or SM107, got SM{sm}"
    try:
        import cutlass  # noqa: F401

        from ..custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner  # noqa: F401
    except ImportError as error:
        return f"the cute-dsl kernels are not importable: {error}"
    op = getattr(torch.ops.trtllm, "cute_dsl_mla_decode_fp16_blackwell", None)
    if op is None:
        return "trtllm::cute_dsl_mla_decode_fp16_blackwell is not registered"
    if not any(
        arg.name == "kv_bounds"
        for overload in op.overloads()
        for arg in getattr(op, overload)._schema.arguments
    ):
        return (
            "the registered cute_dsl_mla_decode_fp16_blackwell takes no kv_bounds, "
            "so per-token KV bounds are unavailable in this build"
        )
    return None


def _all_reduce_add_norm(
    all_reduce: AllReduce, partial: torch.Tensor, residual: torch.Tensor, norm: RMSNorm
) -> tuple[torch.Tensor, torch.Tensor]:
    """``norm(all_reduce(partial) + residual)`` and the new residual, fused."""
    return all_reduce(
        partial,
        all_reduce_params=AllReduceParams(
            fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
            residual=residual,
            norm_weight=norm.weight,
            eps=norm.variance_epsilon,
        ),
    )


def _block_upper_triangle(block_size: int, device) -> torch.Tensor:
    """``[1, block, 1, block]``: query i sees block key j > i (the fixup's part)."""
    idx = torch.arange(block_size, device=device)
    return (idx.view(1, block_size) > idx.view(block_size, 1)).view(1, block_size, 1, block_size)


def _build_mla_block_fixup(ctx_len, page_tables, block_size, page_size) -> _MLABlockFixup:
    """Where the block's latents go, and the upper-triangle mask, for all layers."""
    device = ctx_len.device
    pos = ctx_len.view(-1, 1) + torch.arange(block_size, device=device)
    seq_lens = (ctx_len + block_size).to(torch.int32)
    return _MLABlockFixup(
        pages=page_tables.gather(1, pos // page_size),
        offsets=pos % page_size,
        valid=_block_upper_triangle(block_size, device),
        page_tables_i32=page_tables.to(torch.int32),
        seq_lens_i32=seq_lens,
        # repeat_interleave, not repeat: the kernel indexes kv_bounds at
        # b * seq_len_q + q (mla_decode_fp16.py:400-407), so the batch must be
        # the slow axis. B == 1 cannot tell the two apart.
        kv_bounds_i32=seq_lens.repeat_interleave(block_size),
    )


def _resolve_dspark_mla_rope_params(pretrained_config, model_config=None, slack: int = 0) -> Dict:
    """RoPE settings for an MLA drafter, from either HF spelling.

    Transformers v5 checkpoints (TorchSpec) carry ``rope_parameters``; older
    ones carry ``rope_scaling``. Only YaRN is accepted: both published MLA
    drafters use it, and silently treating an unknown scaling as plain RoPE
    would cost acceptance without an error.
    """
    scaling = (
        getattr(pretrained_config, "rope_parameters", None)
        or getattr(pretrained_config, "rope_scaling", None)
        or {}
    )
    rope_type = scaling.get("rope_type") or scaling.get("type") or "default"
    if rope_type != "yarn":
        raise ValueError(
            f"MLA DSpark drafter declares rope_type={rope_type!r}; only 'yarn' is "
            "supported (the block decode builds its own YaRN table)."
        )
    theta = scaling.get("rope_theta") or getattr(pretrained_config, "rope_theta", 10000.0)
    return {
        "theta": float(theta),
        "scaling_factor": float(scaling["factor"]),
        "original_max_positions": int(scaling["original_max_position_embeddings"]),
        # Table length, not YaRN math: the correction range below uses
        # original_max_positions, so capping this at the served length is free.
        # K3 advertises 1,048,576, which would build a ~256 MiB complex64 table
        # per rank -- through full-size fp32 cos/sin, so ~768 MiB transient --
        # for a drafter whose point is 5760 B/token instead of 20480.
        "max_positions": _runtime_position_cap(model_config, pretrained_config, slack),
        "beta_fast": float(scaling.get("beta_fast", 32.0)),
        "beta_slow": float(scaling.get("beta_slow", 1.0)),
        "mscale": float(scaling.get("mscale", 1.0)),
        "mscale_all_dim": float(scaling.get("mscale_all_dim", 0.0)),
    }


class _DSparkHeadMixin:
    """The DSpark head set, shared by the GQA and MLA drafter wrappers.

    DSpark is DFlash plus three things common to both backbone shapes: the
    vanilla Markov intra-block logit bias, the ``shift_label`` slot convention
    (block slot j predicts draft token j+1, so slot 0 holds the anchor) and the
    confidence head. The block decode has nothing in common between the shapes,
    which is why this is a mixin and not a base class.

    Drafting always proposes the full K tokens. The confidence head only scores
    them (:meth:`draft_confidence_logits`) for the verification scheduler.
    """

    config: PretrainedConfig
    block_size: int

    def _init_dspark_heads(
        self,
        cfg,
        spec_max_draft_len: Optional[int] = None,
        spec_confidence_scheduling: bool = False,
    ) -> None:
        # Defaults on, unlike the DFlash base: the shift_label slot layout is
        # part of what DSpark *is*, and both published drafters set
        # block_size == max_draft_len, where the DFlash layout (slots 1..K)
        # runs one slot past the block and reads the next request's anchor.
        # An explicit false still selects the legacy layout.
        shift_label = resolve_dspark_head_config(cfg, "shift_label")
        self.shift_label = True if shift_label is None else bool(shift_label)
        self._dspark_markov_rank = int(resolve_dspark_head_config(cfg, "markov_rank") or 0)
        self._dspark_markov_head_type = str(
            resolve_dspark_head_config(cfg, "markov_head_type") or "vanilla"
        ).lower()
        self._dspark_use_confidence_head = bool(
            resolve_dspark_head_config(cfg, "use_confidence_head") or False
        )
        # Plain None placeholders rather than nn.Parameter/buffer: the shapes
        # ([vocab, rank]) are checkpoint-dependent, so nothing is pre-allocated
        # and nothing is constructed in the module's default dtype. Using the
        # checkpoint tensor as-is is also what keeps the head in the checkpoint's
        # dtype instead of an nn.Module default. load_weights() fills them in;
        # consumers treat None as "head absent".
        self.markov_w1 = None  # [vocab, rank] (nn.Embedding weight layout)
        self.markov_w2 = None  # [vocab, rank] (nn.Linear(rank->vocab) weight)
        # Built by load_weights() from ``confidence_proj``, whose width says
        # whether the head also reads the Markov embedding. It scores the
        # speculative config's ``max_draft_len`` positions; a drafter config
        # need not declare a block size.
        self.confidence_head: Optional[DSparkConfidenceHead] = None
        self._dspark_max_draft_len = spec_max_draft_len
        # Whether the verification scheduler reads the head; drafting never does.
        self._dspark_confidence_scheduling = bool(spec_confidence_scheduling)

        if self._dspark_markov_rank > 0 and self._dspark_markov_head_type != "vanilla":
            raise ValueError(
                f"DSpark drafter declares markov_head_type="
                f"'{self._dspark_markov_head_type}'; only 'vanilla' is "
                "supported (gated/rnn heads need per-step hidden features)."
            )
        # The block decode only supports the non-causal DSpark convention.
        # Legacy DFlash drafter configs (e.g. Laguna) also carry a causal field
        # and handle it in the legacy decode path, which is why this check lives
        # here rather than in the DFlash base.
        if resolve_dspark_head_config(cfg, "causal"):
            raise ValueError(
                "DSpark drafter sets causal=true; the block decode only "
                "supports the non-causal DSpark convention."
            )

    @property
    def has_markov_head(self) -> bool:
        return self._dspark_markov_rank > 0 and self.markov_w1 is not None

    def draft_confidence_logits(
        self,
        block_hidden: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Raw per-position confidence logits ``[num_gens, K]`` of one drafted block.

        ``block_hidden`` is the drafter's output hidden state at the K draft
        slots (``[num_gens, K, hidden]``). A head trained with the Markov
        feature also reads ``markov_w1`` of each position's previous token: the
        anchor ``first_prev_tokens`` (``[num_gens]``) for position 0, then the
        drafts ``draft_tokens`` (``[num_gens, K]``).
        """
        head = self.confidence_head
        if not head.with_markov:
            return head(block_hidden)
        prev_tokens = torch.cat([first_prev_tokens.view(-1, 1), draft_tokens[:, :-1]], dim=1)
        return head(
            block_hidden, prev_embeddings=markov_prev_embeddings(prev_tokens, self.markov_w1)
        )

    def _build_confidence_head(
        self, weight: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> Optional[DSparkConfidenceHead]:
        """The confidence head for a checkpoint's ``confidence_proj`` tensors.

        A projection width it does not know is an error under confidence scheduling,
        which would score drafts with the head, and builds no head (None) otherwise.
        """
        hidden_size = self.config.hidden_size
        with_markov = self.has_markov_head and (
            weight.shape[-1] == hidden_size + self._dspark_markov_rank
        )
        if not with_markov and weight.shape[-1] != hidden_size:
            mismatch = (
                f"DSpark confidence_proj.weight has shape {tuple(weight.shape)}; expected "
                f"[1, hidden_size] = [1, {hidden_size}], or [1, hidden_size + markov_rank] = "
                f"[1, {hidden_size + self._dspark_markov_rank}] with a Markov head."
            )
            if self._dspark_confidence_scheduling:
                raise ValueError(
                    f"{mismatch} Confidence scheduling cannot score drafts with it; set "
                    "speculative_config.enable_confidence_scheduling=False"
                )
            logger.warning(f"{mismatch} The confidence head is not built.")
            return None
        head = DSparkConfidenceHead(
            hidden_size=hidden_size,
            markov_rank=self._dspark_markov_rank,
            with_markov=with_markov,
            bias=bias is not None,
            block_size=self._dspark_max_draft_len or self.block_size or 0,
        )
        head_weights = {"proj.weight": weight}
        if bias is not None:
            head_weights["proj.bias"] = bias
        head.load_weights([head_weights])
        return head.to("cuda")

    def apply_markov_chain_logits(
        self,
        base_logits: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        tp_exchange=None,
    ) -> torch.Tensor:
        """Apply the vanilla-Markov intra-block bias to float32 block logits.

        No-op (returns ``base_logits`` unchanged) when the checkpoint ships no
        Markov head. See :func:`dspark_markov_chain` for the semantics and
        :func:`markov_chain_logits` for the arguments: ``base_logits`` is the
        full vocab, or this rank's vocab shard with the TP group's
        ``tp_exchange`` -- ``DSparkWorker`` handles both.
        """
        if not self.has_markov_head:
            return base_logits
        return markov_chain_logits(
            base_logits, first_prev_tokens, self.markov_w1, self.markov_w2, tp_exchange
        )

    def _take_dspark_head_weights(self, weights: Dict) -> tuple[Dict, Dict]:
        """Pull the head tensors out of ``weights`` and load them onto self.

        The head keys are pulled out before the backbone remap: left in, they
        would pick up a ``model.`` prefix and be dropped by partial loading.
        Returns the remaining weights and the extracted head weights.
        """
        dspark_weights = {}
        consumed = set()
        for canonical, aliases in _DSPARK_HEAD_WEIGHT_ALIASES.items():
            for name in aliases:
                if name in weights:
                    dspark_weights[canonical] = weights[name]
                    consumed.add(name)
                    break
        if consumed:
            weights = {k: v for k, v in weights.items() if k not in consumed}
        # The inverse of the missing-weights check below. Without it, a config
        # whose head switches this build cannot resolve loads the drafter with
        # the heads silently dropped -- correct output, lower acceptance.
        if self._dspark_markov_rank <= 0 and "markov_w1.weight" in dspark_weights:
            raise ValueError(
                "DSpark drafter ships markov_w1/markov_w2 but markov_rank resolved to 0. "
                "The checkpoint's head switches were not found in dspark_config, "
                "dflash_config, or at the top level; loading it would drop the Markov "
                "head silently."
            )
        if self._dspark_markov_rank > 0:
            vocab = self.config.vocab_size
            rank = self._dspark_markov_rank
            for k in ("markov_w1.weight", "markov_w2.weight"):
                if k not in dspark_weights:
                    raise ValueError(
                        f"DSpark drafter declares markov_rank="
                        f"{self._dspark_markov_rank} but the checkpoint is "
                        f"missing {k}."
                    )
                if tuple(dspark_weights[k].shape) != (vocab, rank):
                    raise ValueError(
                        f"DSpark {k} has shape "
                        f"{tuple(dspark_weights[k].shape)}, expected "
                        f"[vocab, markov_rank] = ({vocab}, {rank})."
                    )
            self.markov_w1 = dspark_weights["markov_w1.weight"].to("cuda")
            self.markov_w2 = dspark_weights["markov_w2.weight"].to("cuda")
        if "confidence_proj.weight" in dspark_weights:
            self.confidence_head = self._build_confidence_head(
                dspark_weights["confidence_proj.weight"],
                dspark_weights.get("confidence_proj.bias"),
            )
        return weights, dspark_weights


class GQADSparkForCausalLM(_DSparkHeadMixin, DFlashForCausalLM):
    """DSpark drafter on a GQA-shaped backbone, from a standalone checkpoint.

    Adds the DSpark head set (see :class:`_DSparkHeadMixin`) on top of the
    DFlash block decode.

    Named for the attention shape, not a model: the backbone is whatever the
    drafter config resolves to, and the inherited block decode covers every GQA
    family the DFlash drafters already do (qwen3, llama, gpt_oss, ...), so a
    per-model subclass would be empty. The GQA precondition is inherited from
    ``DFlashForCausalLM._validate_gqa_shape``, not introduced here.

    The MLA-backboned drafter is the sibling :class:`MLADSparkForCausalLM`, not a
    subclass of this.

    Reference: arXiv 2607.05147; deepseek-ai/DeepSpec.
    """

    # TRTLLM matches the shipped K3 configs (examples/kimi_k3/
    # eval_extra_llm_options_dspark{,_nvfp4}.yaml) and pages the context KV;
    # _paged_ctx_cache is False here, so VANILLA is the only route to the arena.
    _default_attention_backend = "TRTLLM"

    def __init__(
        self,
        draft_config,
        *,
        dflash_attention_backend: str = "AUTO",
        spec_mask_token_id: Optional[int] = None,
        spec_max_draft_len: Optional[int] = None,
        spec_confidence_scheduling: bool = False,
    ):
        super().__init__(draft_config, dflash_attention_backend=dflash_attention_backend)
        # The worker embeds the speculative config's mask id when it has one, and that config also reads keys the
        # drafter config resolution does not (``dspark_noise_token_id``). Adopting it keeps the trained row of the id
        # the worker uses.
        if spec_mask_token_id is not None and int(spec_mask_token_id) != self.mask_token_id:
            logger.info(
                f"{type(self).__name__}: mask_token_id {int(spec_mask_token_id)} from the speculative config "
                f"(the drafter config resolves {self.mask_token_id})."
            )
            self.mask_token_id = int(spec_mask_token_id)
        self._init_dspark_heads(
            draft_config.pretrained_config, spec_max_draft_len, spec_confidence_scheduling
        )

    def _get_attention_mask_args(self, layer_idx):
        """DSpark block attention is non-causal on every layer.

        The DFlash default reads a windowed sliding layer as causal. DSpark
        drafters are trained non-causal (the heads refuse ``causal=true``, see
        :class:`_DSparkHeadMixin`), and a windowed layer bounds both sides by
        the window, as the HF flash path they are trained under does (see
        ``dspark_layer_window_size``).

        Explicit checkpoint metadata wins over this default: a config that
        declares a causal window (``is_causal: true``, or the speculators
        schema's ``sliding_window_non_causal: false``) keeps the DFlash
        resolution, the causal windowed decode.
        """
        base = super()._get_attention_mask_args(layer_idx)
        if self._declares_causal_window():
            causal, _ = base
            layer_window = (
                self._layer_windows[layer_idx] if layer_idx < len(self._layer_windows) else (-1, -1)
            )
            if not causal and layer_window[0] >= 0:
                # The window comes from ``dflash_config.use_swa`` alone, which
                # the DFlash default reads as a full-attention layer.
                return True, (layer_window[0], 0)
            return base
        _, (window_left, _) = base
        return False, (window_left, window_left)

    def _declares_causal_window(self) -> bool:
        """Whether the drafter config states that its sliding window is causal."""
        is_causal = getattr(self.config, "is_causal", None)
        if is_causal is not None:
            return bool(is_causal)
        non_causal = getattr(self.config, "sliding_window_non_causal", None)
        return non_causal is not None and not bool(non_causal)

    def set_draft_projection_binder(self, binder: Callable) -> None:
        """Shard the input projection before loading and bind the worker's kernels afterwards."""
        if getattr(self, "fc", None) is not None:
            raise RuntimeError("Bind the input projection before loading weights")
        self._tp_split = True
        self._dflash_projection_binder = binder

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        """Take the DSpark head weights, then hand the rest to DFlash."""
        weights, _ = self._take_dspark_head_weights(weights)
        # Checked before the load so a bad row fails early; placed after it, once ``fc`` (its device) exists.
        mask_row = self._trained_mask_row(weights)
        loaded = super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)
        if self._dflash_projection_binder is not None:
            self._dflash_ctx_kv_linear = self._dflash_projection_binder(
                self, enable_pdl=self._dflash_attn_pdl
            )
        if mask_row is not None:
            self.mask_token_embedding = mask_row.to(
                device=self.fc.weight.device, dtype=self.model_config.torch_dtype
            )
        return loaded

    def _trained_mask_row(self, weights: Dict) -> Optional[torch.Tensor]:
        """The checkpoint's own embedding row for the mask token, [hidden_size]; None if it ships no embedding.

        This drafter takes the target's embedding (``load_weights_from_target_model``). A drafter checkpoint that ships
        an embedding has trained the mask token's row, which the target's embedding does not have: the block decode
        reads ``mask_token_embedding`` for every masked slot instead of the shared lookup. Only that row is kept: in
        the Kimi K3 drafter (RedHatAI/Kimi-K3-speculator.dspark) it is the only row of the shipped embedding that
        differs from the target's, and the shipped ``lm_head`` is bit-exact with the target's.

        Raises:
            ValueError: the embedding is not ``[rows, hidden_size]``, or the mask id in use is not one of its rows.
        """
        names = [k for k in ("embed_tokens.weight", "model.embed_tokens.weight") if k in weights]
        if not names:
            return None
        name = names[0]
        weight = weights[name]
        hidden_size = self.config.hidden_size
        if weight.dim() != 2 or weight.shape[1] != hidden_size:
            raise ValueError(
                f"{type(self).__name__}: the checkpoint's {name} has shape {list(weight.shape)}, "
                f"expected [rows, hidden_size={hidden_size}]."
            )
        if 0 <= self.mask_token_id < weight.shape[0]:
            return weight[self.mask_token_id]
        if self.mask_token_id == self.config.vocab_size:
            # DFlash's default id, used when no config names a mask token.
            logger.warning(
                f"{type(self).__name__}: the checkpoint ships {name}, but mask_token_id is DFlash's default "
                f"({self.mask_token_id} = vocab_size, outside its {weight.shape[0]} rows): no trained mask row is "
                "kept, and the masked slots use the shared embedding's row."
            )
            return None
        raise ValueError(
            f"{type(self).__name__}: mask_token_id {self.mask_token_id} is not a row of the checkpoint's {name} "
            f"({weight.shape[0]} rows)."
        )


class MLADSparkForCausalLM(_DSparkHeadMixin, DFlashForCausalLM):
    """DSpark drafter on an MLA-shaped backbone, from a standalone checkpoint.

    Separate from the GQA class because DFlash's block decode splits a fused
    ``qkv_proj`` by (num_heads, num_kv_heads, head_dim) and fuses per-head K/V
    across layers, neither of which MLA has. It keeps the DFlash contract --
    dual-source KV, non-causal block attention, one precomputed context cache.

    The cache stores one ``kv_lora_rank + qk_rope_head_dim`` latent per token
    per layer and no V, which is the point: 5 x 576 x 2B = 5760 B/token/rank
    against the GQA drafter's 20480 under attention-DP, where KV heads are
    unsharded.

    ``spec_config.attention_backend`` selects among this class's own three
    block-decode implementations, not among the shared DFlash worker op sets:

    ``CUTEDSL``  one cute-dsl pass with ``kv_bounds``, no fixup; paged only, AUTO's pick.
    ``TRTLLM``   trtllm-gen absorbed-MLA paged decode + upper-triangle fixup.
    ``VANILLA``  the eager torch reference; where the other two land unpaged.

    Reference: arXiv 2607.05147; deepseek-ai/DeepSpec.
    """

    # Attention is _mla_paged_attention, so neither worker OP SET applies and
    # neither backend's shape checks bind -- the absorbed shape (64 heads : 1 KV
    # head, head_dim 576) would fail both. The backend NAME still selects, via
    # _mla_block_decode_variant below.
    _uses_worker_attention_backend = False
    # CUTEDSL by default: one cute-dsl pass over context and block through the
    # per-token kv_bounds of cute_dsl_mla_decode_fp16_blackwell, with no
    # upper-triangle fixup -- 35.7% off the drafter region (947.50 -> 608.95
    # us/iter) at unchanged acceptance and accuracy. It does not degrade (see
    # _auto_fallback_attention_backend): a build without the kernel raises in
    # __init__ with the reason from cute_dsl_mla_decode_unavailability_reason.
    _default_attention_backend = "CUTEDSL"
    _supported_attention_backends = ("VANILLA", "TRTLLM", "CUTEDSL")
    # No AUTO degrade. This drafter needs a 288 GB Blackwell part to hold the
    # target at all, so a build that cannot run its kernels cannot run the
    # model either; falling back to the eager reference would hide that behind
    # a path orders slower at identical output.
    _auto_fallback_attention_backend = None

    # The whole point of the MLA drafter: its context KV comes out of the
    # manager's pool (5760 B/token/rank) instead of an arena dense in
    # max_seq_len that free_gpu_memory_fraction never bounds. Independent of the
    # backend field, which is why either value of it works here.
    _paged_ctx_cache = True

    # Acceptance length is measured with the TP fusions: the split fc, and each
    # o_proj / down_proj all-reduce of the block decode below fused with the
    # residual add and the RMSNorm after it.
    _tp_fusions = True

    def __init__(
        self,
        draft_config,
        *,
        dflash_attention_backend: str = "AUTO",
        spec_max_draft_len: Optional[int] = None,
        spec_confidence_scheduling: bool = False,
    ):
        cfg = draft_config.pretrained_config
        # Pin the backbone instead of relying on the model_type-derived name
        # (the Laguna precedent in modeling_dflash.py): the checkpoint labels
        # itself "K3DSparkModel", which is registered nowhere.
        cfg.architectures = ["K3DsparkForCausalLM"]
        super().__init__(draft_config, dflash_attention_backend=dflash_attention_backend)
        self._init_dspark_heads(cfg, spec_max_draft_len, spec_confidence_scheduling)

        attn0 = self.model.layers[0].self_attn
        self.qk_nope_head_dim = attn0.qk_nope_head_dim
        self.qk_rope_head_dim = attn0.qk_rope_head_dim
        self.kv_lora_rank = attn0.kv_lora_rank
        self.v_head_dim = attn0.v_head_dim
        # The cache contract the worker sizes its arena from. Config-derived, so
        # it is published here rather than waiting for the lazy buffer build:
        # one MLA latent per token per layer, no V half.
        self._num_attn_layers = len(self.model.layers)
        self._num_heads = attn0.num_heads_tp
        self._num_kv_heads = 1
        self._head_dim = attn0.kv_cache_head_dim
        self._kv_factor = 1

        # No slack: the lookahead lives in dflash_position_ceiling, which the
        # worker publishes as _runtime_position_ceiling before any forward and
        # _mla_freqs_cis builds the table from. This config-derived cap is only
        # the fallback for direct construction, where no worker runs and the
        # positions asked for are whatever the caller passes.
        rope = _resolve_dspark_mla_rope_params(cfg, draft_config)
        self._mla_rope_params = rope
        self._mla_workspace = None
        self._mla_freqs = None
        self._mla_freqs_cap = None
        self._cute_dsl_checked_shape = None
        # HF DeepSeek folds YaRN's attention scaling into the softmax scale:
        # softmax_scale = mscale^2 / sqrt(qk_nope + qk_rope). NOT 1/sqrt(576) --
        # the absorbed product reproduces the 192-dim un-absorbed score.
        mscale = _yarn_get_mscale(rope["scaling_factor"], rope["mscale_all_dim"])
        self.softmax_scale = (mscale * mscale) / math.sqrt(
            self.qk_nope_head_dim + self.qk_rope_head_dim
        )

    # -- shape / buffers ---------------------------------------------------

    def _validate_gqa_shape(self):
        """Replace the base's GQA precondition with the MLA one."""
        layers = getattr(self.model, "layers", None)
        if not layers:
            return
        attn0 = layers[0].self_attn
        keys = (
            "num_heads_tp",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "kv_lora_rank",
            "v_head_dim",
        )
        base = tuple(getattr(attn0, k) for k in keys)
        for idx, layer in enumerate(layers[1:], start=1):
            attn = getattr(layer, "self_attn", None)
            if attn is None or not hasattr(attn, "kv_a_proj_with_mqa"):
                raise ValueError(
                    f"MLA DSpark block decode needs self_attn.kv_a_proj_with_mqa on every "
                    f"draft layer, but layer {idx} of {type(self.config).__name__} has none."
                )
            if tuple(getattr(attn, k) for k in keys) != base:
                raise ValueError(
                    "MLA DSpark fuses the latent projection across layers and needs one "
                    f"uniform MLA shape, but layer {idx} differs from layer 0 "
                    f"({dict(zip(keys, base))})."
                )

    def _init_rope(self):
        """No shared RoPE cache: the MLA path rotates only the rope slice."""
        self._rope_initialized = True

    @classmethod
    def _attention_backend_unavailability_reason(cls, backend: str) -> Optional[str]:
        """Only the CuTe DSL backend depends on an optional MLA kernel."""
        if backend == "CUTEDSL":
            return cute_dsl_mla_decode_unavailability_reason()
        return None

    def _mla_block_decode_variant(self, paged: bool) -> str:
        """Which of the three block-decode implementations this step runs.

        ``paged`` is False on the private arena, where there are no page tables
        for either kernel, so both kernel backends degrade to eager there.
        """
        if not paged or self.dflash_attention_backend == "VANILLA":
            return "eager"
        if self.dflash_attention_backend == "CUTEDSL":
            return "cute_dsl"
        return "trtllm_gen"

    def _mla_decode_workspace(self, device, min_bytes: int = 0):
        want = max(_MLA_DECODE_WORKSPACE_BYTES, int(min_bytes))
        if self._mla_workspace is None or self._mla_workspace.numel() < want:
            self._mla_workspace = torch.zeros(want, dtype=torch.uint8, device=device)
        return self._mla_workspace

    def _assert_cute_dsl_can_implement(self, batch, block_size, page_size, dtype) -> None:
        """Reject a shape the kernel cannot serve, here, naming the reason.

        Without this the rejection is silent until it is not: ``get_valid_tactics``
        returns [] (cute_dsl_custom_ops.py:8508), the AutoTuner falls back to its -1
        sentinel, and ``forward`` compiles an unvalidated config -- so a draft pool
        with ``tokens_per_block=256`` (``128 % 256 != 0``, mla_decode_fp16.py:3798)
        surfaces as a CUTLASS error out of the fifth drafter layer.

        Page size is the only operand here that is not fixed by the checkpoint,
        and it comes from the draft KV pool, so this cannot move to __init__.
        """
        key = (batch, block_size, page_size, dtype)
        if self._cute_dsl_checked_shape == key:
            return
        import cutlass

        from ..custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

        in_dtype = cutlass.Float16 if dtype == torch.float16 else cutlass.BFloat16
        runner = CuteDSLNVMlaDecodeBlackwellRunner
        # Mirror the runner's own probe (cute_dsl_custom_ops.py:8542) through its
        # own constants, so this cannot drift from the tactic it will pick. Its
        # candidate tiler list has one entry; split_kv=1 is always in range.
        ok = runner._KERNEL_CLASS_BY_DTYPE[in_dtype].can_implement(
            batch,
            block_size,
            page_size,
            self._num_heads,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            in_dtype,
            in_dtype,
            cutlass.Float32,
            cutlass.Float32,
            (128, 128),
            (128, 256),
            1,
            False,
            runner._IS_VAR_SEQ,
            runner._IS_VAR_SPLIT_KV,
            page_size,
        )
        if not ok:
            raise ValueError(
                f"attention_backend='CUTEDSL' cannot serve this shape: batch={batch}, "
                f"block_size={block_size}, page_size={page_size}, "
                f"num_heads={self._num_heads}, dtype={dtype}. Use "
                f"attention_backend='TRTLLM'."
            )
        self._cute_dsl_checked_shape = key

    def _cute_dsl_block_decode(self, query, layer_cache, fixup, block_size):
        """One cute-dsl MLA decode over context AND block, no fixup.

        The trtllm-gen path splits the work: its q_len semantics are causal, so
        query i cannot see block positions j > i, and the strict upper triangle is
        recovered eagerly and merged by LSE. The cute-dsl kernel takes ``kv_bounds``,
        a per-query-token KV length REPLACING the implicit causal bound
        (mla_decode_fp16.py:400-407), so one pass sees all of it and the fixup goes.

        No fallback: what the kernel cannot serve raises. Build-level
        availability is checked at construction through
        ``cute_dsl_mla_decode_unavailability_reason``; the shape depends on the
        draft pool's page size, which is not known until here, so it is checked
        on the first call.
        """
        import cutlass

        from ..custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

        batch, _, num_heads, _ = query.shape
        device = query.device
        pool = layer_cache[:, 0, 0]  # [pages, page_size, head_dim]
        page_size = pool.shape[1]
        d_latent = self.kv_lora_rank
        self._assert_cute_dsl_can_implement(batch, block_size, page_size, query.dtype)

        # stride[1] == 1 is the kernel's only layout demand (mla_decode_fp16.py:465-470),
        # kept by a 576-wide row sliced at 512. detach() because from_dlpack refuses
        # grad-requiring tensors, which the pool write adds outside inference_mode.
        q_latent = query.detach()[..., :d_latent].permute(2, 3, 1, 0)
        q_rope = query.detach()[..., d_latent:].permute(2, 3, 1, 0)
        c_latent = pool.detach()[..., :d_latent].permute(1, 2, 0)
        c_rope = pool.detach()[..., d_latent:].permute(1, 2, 0)

        out = torch.empty(batch, block_size, num_heads, d_latent, dtype=query.dtype, device=device)
        workspace_numel = CuteDSLNVMlaDecodeBlackwellRunner.get_max_padded_workspace_size(
            num_heads, block_size, d_latent, batch, cutlass.Float32
        )
        workspace = self._mla_decode_workspace(device, workspace_numel)
        torch.ops.trtllm.cute_dsl_mla_decode_fp16_blackwell(
            q_latent,
            q_rope,
            c_latent,
            c_rope,
            # .t() WITHOUT .contiguous(): the kernel wants (max_blocks, B) with dim 0
            # stride-1. contiguous() gives stride (B, 1) and it raises "Expected
            # strides[leading_dim] == 1, but got B" for B > 1 (probe job 3005553).
            fixup.page_tables_i32.t(),
            fixup.seq_lens_i32,
            out.permute(2, 3, 1, 0),
            workspace,
            num_heads,
            block_size,
            page_size,
            self.softmax_scale,
            1.0,
            batch,
            None,
            # Every block token sees the whole block, not just its causal prefix.
            fixup.kv_bounds_i32,
        )
        return out

    def _mla_paged_attention(self, query, blk_kv, layer_cache, fixup, block_size, max_kv_len):
        """Absorbed-MLA block attention: paged kernel + a block-local fixup.

        The kernel is causal across the query block and takes no mask (measured,
        not assumed: it matches a causal reference to 1.6e-4 against 1.5e-2 for
        full visibility). Its LSE is base 2 (also measured: exact against
        ``log2(sum exp)``, 1.84 off against the natural log).

        The block's own latents go into the pool first, at ``ctx_len + j`` (see
        _MLABlockFixup). With ``seq_lens = ctx_len + block_size`` the kernel covers
        context AND block, and in-block causality leaves only the strict upper
        triangle -- 8 keys, attended eagerly against ``blk_kv`` and merged by
        log-sum-exp. ``dflash_allocated_ctx_limit`` reserves the room.

        Returns the latent-space output ``[B, block, heads, kv_lora_rank]``.
        """
        batch, _, num_heads, _ = query.shape
        device = query.device

        # --- the block's own latents into the pool, then one causal pass ---
        # Must precede BOTH decode paths: each reads the block back out of the
        # pool, so writing it afterwards would attend uninitialised slots.
        pool = layer_cache[:, 0, 0]  # [pages, page_size, head_dim]
        pool[fixup.pages.reshape(-1), fixup.offsets.reshape(-1)] = blk_kv.reshape(
            -1, blk_kv.shape[-1]
        )

        if self._mla_block_decode_variant(paged=True) == "cute_dsl":
            return self._cute_dsl_block_decode(query, layer_cache, fixup, block_size)

        from ..attention.backends.fmha.trtllm_gen_prepared_decode import trtllm_gen_mla_decode

        out_lower = torch.empty(
            batch,
            block_size,
            num_heads,
            self.kv_lora_rank,
            dtype=query.dtype,
            device=device,
        )
        lse_lower = torch.empty(batch * block_size, num_heads, dtype=torch.float32, device=device)
        trtllm_gen_mla_decode(
            query,
            layer_cache[:, 0],  # [pages, 1, page, head_dim]
            self._mla_decode_workspace(device),
            self.qk_nope_head_dim,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            fixup.page_tables_i32,
            fixup.seq_lens_i32,
            max_kv_len,
            out=out_lower,
            bmm1_scale=self.softmax_scale,
            lse=lse_lower,
            return_lse=True,
        )

        # --- fixup: the block's strict upper triangle, the only thing the
        # kernel's in-block causality hides once the block is in the pool ---
        scores = torch.einsum("bshc,btc->bsht", query, blk_kv).float() * self.softmax_scale
        scores = scores.masked_fill(~fixup.valid, float("-inf"))
        lse_upper = scores.logsumexp(-1)
        probs = torch.softmax(scores, dim=-1).nan_to_num_().to(blk_kv.dtype)
        out_upper = torch.einsum("bsht,btc->bshc", probs, blk_kv[..., : self.kv_lora_rank])

        # --- log-sum-exp merge (flash-decoding combine), kernel LSE is base 2 ---
        # w_u / (w_l + w_u) == sigmoid(lse_u - lse_l): one sigmoid and one lerp, no
        # explicit max needed. The last query's triangle is empty, so sigmoid is 0.
        lse_l = lse_lower.view(batch, block_size, num_heads).float() * TRTLLM_GEN_LSE_LN2
        weight_upper = torch.sigmoid(lse_upper - lse_l).unsqueeze(-1)
        merged = torch.lerp(out_lower.float(), out_upper.float(), weight_upper)
        return merged.to(query.dtype)

    def _mla_freqs_cis(self, device):
        """Adjacent-pair YaRN table, cached. See build_dspark_mla_yarn_freqs_cis.

        Sized from the ceiling the worker publishes once it knows the runtime one
        (_runtime_position_ceiling, set in DFlashWorker._lazy_init_ctx_buffers before
        any forward), because that is what ctx_len is clamped to and it exceeds
        model_config.max_seq_len whenever spec decoding is on. The config cap is the
        fallback for direct construction in tests.
        """
        rope = dict(self._mla_rope_params)
        runtime_cap = self._runtime_position_ceiling
        if runtime_cap is not None:
            # Outright, not max(): the published ceiling is already
            # min(runtime, max_position_embeddings) + lookahead, so it is
            # both sufficient and the only thing that keeps the table small
            # when max_seq_len is unset and the config cap is the
            # checkpoint's advertised 1,048,576.
            rope["max_positions"] = int(runtime_cap)
        # Keyed on the cap, not just built once: _lazy_init_ctx_buffers
        # re-publishes the ceiling when the KV-estimation probe manager is
        # swapped for the real one, and drafter forwards do run during
        # estimation. A table built short for a later, larger cap would index
        # out of range on freqs[positions].
        if self._mla_freqs is None or self._mla_freqs_cap != rope["max_positions"]:
            self._mla_freqs = build_dspark_mla_yarn_freqs_cis(
                dim=self.qk_rope_head_dim,
                base=rope["theta"],
                scaling_factor=rope["scaling_factor"],
                original_max_position_embeddings=rope["original_max_positions"],
                max_position_embeddings=rope["max_positions"],
                beta_fast=rope["beta_fast"],
                beta_slow=rope["beta_slow"],
                mscale=rope["mscale"],
                mscale_all_dim=rope["mscale_all_dim"],
                device=device,
            )
            self._mla_freqs_cap = rope["max_positions"]
        return self._mla_freqs

    def _build_fused_kv_buffers(self) -> None:
        """Stack the per-layer latent projection and its RMSNorm weight.

        The MLA analogue of the base's fused K/V GEMM: one ``[L*576, hidden]``
        weight, plus the ``[L, kv_lora_rank]`` layernorm scales applied after.
        """
        if self._fused_kv_weight is not None:
            return
        layers_attn = [layer.self_attn for layer in self.model.layers]
        attn0 = layers_attn[0]
        self._fused_kv_weight = torch.cat(
            [a.kv_a_proj_with_mqa.weight for a in layers_attn], dim=0
        ).contiguous()
        self._fused_kv_bias = None
        self._kv_a_norm_stacked = torch.stack([a.kv_a_layernorm.weight.data for a in layers_attn])
        self._kv_a_norm_eps = attn0.kv_a_layernorm.variance_epsilon
        self._input_ln_eps = None
        self._has_qk_norm = False
        self._use_fused_qk_norm_rope = False

        # Split kv_b_proj into the absorption operands once. K absorbs into the
        # query, V un-absorbs the attention output.
        nh = attn0.num_heads_tp
        for a in layers_attn:
            w = a.kv_b_proj.weight.view(nh, self.qk_nope_head_dim + self.v_head_dim, -1)
            a._k_b_proj = w[:, : self.qk_nope_head_dim].contiguous()
            a._v_b_proj = w[:, self.qk_nope_head_dim :].contiguous()

        logger.debug(
            f"MLA DSpark: fused latent projection built for {self._num_attn_layers} layers "
            f"(weight={tuple(self._fused_kv_weight.shape)}, head_dim={self._head_dim})"
        )

    # -- context cache -----------------------------------------------------

    def precompute_context_kv(self, projected_hidden, positions):
        """Post-norm / post-RoPE MLA latent for ALL drafter layers in one GEMM.

        Returns ``(latent, None)``: ``[N, L, 1, kv_lora_rank + qk_rope_head_dim]``
        and no V half, which is what ``_kv_factor == 1`` means to the worker.
        """
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        n = projected_hidden.shape[0]
        num_layers = self._num_attn_layers
        weight_dtype = self._fused_kv_weight.dtype
        if projected_hidden.dtype != weight_dtype:
            projected_hidden = projected_hidden.to(weight_dtype)

        latent = F.linear(projected_hidden, self._fused_kv_weight)
        latent = latent.view(n, num_layers, self._head_dim)

        # One fused RMSNorm+RoPE per layer, not one eager chain for all of them:
        # the kernel takes a single norm weight per call and the layers do not
        # share one. Same op the block path uses, so the two halves of an
        # attention stay numerically consistent. This runs for each prefill
        # chunk and in every decode step.
        freqs = self._mla_freqs_cis(latent.device)[positions.view(-1).long()]
        out = torch.empty_like(latent)
        for layer_idx in range(num_layers):
            # 3D throughout: the eager fallback's rotary indexes [G, s, rd].
            # latent[:, layer_idx] has row stride num_layers * head_dim; the
            # fused kernel reads it in place.
            out[:, layer_idx] = _rmsnorm_rope_batched(
                latent[:, layer_idx].unsqueeze(0),
                self._kv_a_norm_stacked[layer_idx],
                self._kv_a_norm_eps,
                self.qk_rope_head_dim,
                freqs.unsqueeze(0),
                norm_dim=self.kv_lora_rank,
            ).squeeze(0)
        return out.unsqueeze(2).contiguous(), None

    # -- block decode ------------------------------------------------------

    def dflash_forward(
        self,
        noise_embedding,
        query_positions,
        num_ctx_per_req,
        ctx_k_cache,
        ctx_v_cache,
        ctx_cache_batch_idx,
        ctx_kv_cache=None,
        ctx_page_table=None,
        block_placement: Optional[DraftBlockPlacement] = None,
    ):
        """Eager absorbed-MLA block decode over the drafter's latent cache.

        Args mirror the base: ``ctx_k_cache`` is
        ``[pool_slots, L, max_ctx+block_size, 1, kv_cache_head_dim]`` and
        ``ctx_v_cache`` is unused (``None``). ``block_placement`` is where the
        worker already placed the block in the pages (paged context only).
        """
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()

        batch, block_size = noise_embedding.shape[0], noise_embedding.shape[1]
        device = noise_embedding.device
        num_heads = self._num_heads
        latent_dim = self.kv_lora_rank

        # [B, blk, rope/2] complex: one phase per draft position, shared by the
        # query and the block latent of every layer.
        blk_freqs = self._mla_freqs_cis(device)[query_positions.long()]

        slots = ctx_cache_batch_idx.long()
        paged = ctx_page_table is not None
        # attention_backend picks the implementation; both kernel backends need
        # page tables, so the eager gather also covers the private arena.
        variant = self._mla_block_decode_variant(paged)
        use_kernel = variant != "eager"
        # Context pages for this batch, resolved once: rows are batch positions
        # when bound to the manager's per-request block table and slots on the
        # private arena, which is exactly what ctx_cache_batch_idx already is.
        page_tables = None if not paged else ctx_page_table.index_select(0, slots)

        # Valid-key mask, shared by every layer: context slots below this
        # request's length, then the whole block (DSpark is non-causal). Pages
        # past a request's allocation hold another request's data, so the mask
        # is what keeps them out -- not the block table.
        page_size = None if not paged else ctx_kv_cache[0].shape[-2]
        capacity = ctx_k_cache.shape[2] if not paged else ctx_page_table.shape[1] * page_size
        # Kernel path: index and mask operands are layer-invariant, so build
        # them once here rather than five times inside the decode loop.
        if not use_kernel:
            fixup = None
        elif block_placement is not None:
            fixup = _MLABlockFixup(
                pages=block_placement.pages,
                offsets=block_placement.offsets,
                valid=_block_upper_triangle(block_size, device),
                page_tables_i32=page_tables,
                seq_lens_i32=block_placement.seq_lens,
                kv_bounds_i32=block_placement.kv_bounds,
            )
        else:
            fixup = _build_mla_block_fixup(
                num_ctx_per_req[:batch], page_tables.long(), block_size, page_size
            )
        logger.info_once(
            "MLA DSpark block decode: "
            + {
                "trtllm_gen": "trtllm-gen paged kernel, block in pool + upper-triangle fixup",
                "cute_dsl": "one cute-dsl pass over context and block, no fixup",
                "eager": f"eager (backend={self.dflash_attention_backend!r}, paged={paged})",
            }[variant],
            key="mla_dspark_block_decode_variant",
        )
        # Eager path only: dense key mask over the gathered context.
        key_valid = None
        if not use_kernel:
            if paged:
                page_tables = page_tables.long()
            ctx_valid = torch.arange(capacity, device=device).unsqueeze(0) < num_ctx_per_req[
                :batch
            ].view(-1, 1)
            key_valid = torch.cat(
                [ctx_valid, torch.ones(batch, block_size, dtype=torch.bool, device=device)], dim=1
            )
        hidden_states = noise_embedding
        residual = None
        # With the fused all-reduce, the previous layer's un-reduced MLP output
        # and the all-reduce that sums it.
        partial, partial_all_reduce = None, None
        for layer_idx, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            hs_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            if residual is None:
                residual = hidden_states.clone()
                hs_normed = layer.input_layernorm(hs_flat)
            elif partial is not None:
                hs_normed, res_flat = _all_reduce_add_norm(
                    partial_all_reduce,
                    partial,
                    residual.reshape(-1, residual.shape[-1]),
                    layer.input_layernorm,
                )
                residual = res_flat.reshape(batch, block_size, -1)
            else:
                res_flat = residual.reshape(-1, residual.shape[-1])
                hs_normed, res_flat = layer.input_layernorm(hs_flat, res_flat)
                residual = res_flat.reshape(batch, block_size, -1)

            q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(hs_normed)))
            q = q.view(batch, block_size, num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim)
            # Assemble the query in one buffer to avoid concatenating a
            # non-contiguous RoPE slice.
            query = torch.empty(
                (batch, block_size, num_heads, self.kv_lora_rank + self.qk_rope_head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            # Rotate the trailing rope slice of every head straight into the
            # destination's rope columns. No norm and no weight here --
            # q_a_layernorm already ran. Writing the rotation into `query`
            # instead of back into `q` removes the strided
            # `query[..., kv_lora_rank:] = q_rope` copy that replaced the cat.
            q_rope_into = _mla_rope_into(
                q, blk_freqs, query, num_heads, self.qk_rope_head_dim, self.kv_lora_rank
            )
            if not q_rope_into:
                q = _rmsnorm_rope_batched(
                    q,
                    None,
                    0.0,
                    self.qk_rope_head_dim,
                    blk_freqs,
                    num_heads=num_heads,
                    apply_weight=False,
                    apply_rmsnorm=False,
                )
                query[..., self.kv_lora_rank :] = q[..., self.qk_nope_head_dim :]
            q_nope = q[..., : self.qk_nope_head_dim]
            # Absorb the nope half into latent space so the block attends the
            # stored latent directly (MQA), instead of expanding it per head.
            # [h, b*s, nope] x [h, nope, kv_lora_rank] straight into the latent
            # half. view(), never reshape(): both of these are strided views and
            # reshape would silently stage a copy that bmm_out then writes into
            # and throws away, whereas view() raises.
            torch.ops.trtllm.bmm_out(
                q_nope.view(batch * block_size, num_heads, self.qk_nope_head_dim).transpose(0, 1),
                attn._k_b_proj.to(q.dtype),
                query[..., : self.kv_lora_rank]
                .view(batch * block_size, num_heads, self.kv_lora_rank)
                .transpose(0, 1),
            )

            # The block's own latent comes from the draft hidden; the context's
            # from the projected target hidden (precompute_context_kv). That
            # dual-source split is the DFlash contract, not an MLA detail.
            blk_latent = attn.kv_a_proj_with_mqa(hs_normed).view(batch, block_size, -1)
            # RMSNorm over the latent, RoPE over k_pe, one kernel. norm_dim keeps
            # k_pe out of the reduction, which is what DeepSeek-style MLA wants
            # and what DSpark's own convention (whole row) does not do.
            blk_kv = _rmsnorm_rope_batched(
                blk_latent,
                attn.kv_a_layernorm.weight,
                attn.kv_a_layernorm.variance_epsilon,
                self.qk_rope_head_dim,
                blk_freqs,
                norm_dim=latent_dim,
            )
            if use_kernel:
                ctx_out = self._mla_paged_attention(
                    query,
                    blk_kv,
                    ctx_kv_cache[layer_idx],
                    fixup,
                    block_size,
                    capacity,
                )
            else:
                if not paged:
                    ctx = ctx_k_cache[slots, layer_idx, :, 0, :]
                else:
                    # [pages, kv_factor=1, nkv=1, page, hd] -> gather this
                    # batch's pages and flatten back to a per-request context.
                    ctx = ctx_kv_cache[layer_idx][:, 0, 0][page_tables].reshape(batch, capacity, -1)
                kv_full = torch.cat([ctx, blk_kv], dim=1)

                scores = torch.einsum("bshc,btc->bsht", query, kv_full).float() * self.softmax_scale
                scores = scores.masked_fill(~key_valid.view(batch, 1, 1, -1), float("-inf"))
                probs = torch.softmax(scores, dim=-1).to(kv_full.dtype)
                ctx_out = torch.einsum("bsht,btc->bshc", probs, kv_full[..., :latent_dim])
            attn_out = torch.einsum("bshc,hvc->bshv", ctx_out, attn._v_b_proj.to(ctx_out.dtype))

            res_flat = residual.reshape(-1, residual.shape[-1])
            # With the TP fusions, o_proj and down_proj reduce their outputs;
            # fuse each all-reduce with the residual add and the RMSNorm after it.
            if self._tp_split:
                hidden_out = attn.o_proj(
                    attn_out.reshape(batch * block_size, -1),
                    all_reduce_params=AllReduceParams(enable_allreduce=False),
                )
                hidden_out, res_flat = _all_reduce_add_norm(
                    attn.o_proj.all_reduce, hidden_out, res_flat, layer.post_attention_layernorm
                )
                partial = layer.mlp(
                    hidden_out, final_all_reduce_params=AllReduceParams(enable_allreduce=False)
                )
                partial_all_reduce = layer.mlp.down_proj.all_reduce
                hidden_states = partial
            else:
                hidden_out = attn.o_proj(attn_out.reshape(batch * block_size, -1))
                hidden_out, res_flat = layer.post_attention_layernorm(hidden_out, res_flat)
                hidden_out = layer.mlp(hidden_out)
                hidden_states = hidden_out.reshape(batch, block_size, -1)
            residual = res_flat.reshape(batch, block_size, -1)

        res_flat = residual.reshape(-1, residual.shape[-1])
        if partial is not None:
            hidden_states_out, _ = _all_reduce_add_norm(
                partial_all_reduce, partial, res_flat, self.model.norm
            )
            return hidden_states_out
        hidden_states_out, _ = self.model.norm(
            hidden_states.reshape(-1, hidden_states.shape[-1]), res_flat
        )
        return hidden_states_out

    # -- weights -----------------------------------------------------------

    #: Only the head is shared. This drafter ships its own embed_tokens whose
    #: values differ from the target's -- see load_weights_from_target_model --
    #: so a checkpoint missing it must fail rather than run on random weights.
    WEIGHTS_SHARED_WITH_TARGET = ("lm_head",)

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        """Take the DSpark heads, rename the TorchSpec spellings, then load.

        The TorchSpec drafters name the capture projection ``context_proj`` /
        ``context_norm`` and the final norm ``final_norm``, where the SpecForge
        ones use ``fc`` / ``hidden_norm`` / ``norm``. Everything below that is
        already HF-standard MLA.
        """
        weights, _ = self._take_dspark_head_weights(weights)
        renames = {
            "context_proj.weight": "fc.weight",
            "context_norm.weight": "hidden_norm.weight",
            "final_norm.weight": "norm.weight",
        }
        weights = {renames.get(k, k): v for k, v in weights.items()}
        return super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)

    def load_weights_from_target_model(self, target_model: torch.nn.Module) -> None:
        """Share only ``lm_head``; the drafter has its own trained embedding.

        Inferact/Kimi-K3-DSpark ships ``embed_tokens`` whose values differ from
        the target's, so adopting the target's would feed the block decode
        embeddings it was not distilled against -- silently, at some acceptance
        cost. The GQA drafters ship no embedding and keep the base behavior.
        """
        self.draft_model_full.lm_head = target_model.lm_head
        self.lm_head = target_model.lm_head


# ----------------------------------------------------------------------------
# MiniMax-M3 standalone DSpark drafter (architecture ``DSparkMiniMaxDraftModel``).
#
# A GQA backbone (64 heads / 4 KV heads / head_dim 128 at hidden 6144), per-head
# Gemma Q/K norm, NeoX RoPE over the first ``rotary_dim`` channels of each head,
# a dense swiglu-oai MLP and Gemma boundary norms: the dense-layer block of the
# MiniMax-M3 target. Weights ship MXFP8 (e4m3 + UE8M0 1x32 block scales) under
# ``language_model.model.dspark.layers.<i>.decoder_layer.*``; the heads are
# ``language_model.model.dspark.{fc,hidden_norm,final_norm,markov_head.*,
# confidence_head.proj.*}``.
# ----------------------------------------------------------------------------

MINIMAX_DSPARK_WEIGHT_PREFIX = "language_model.model.dspark."
_MINIMAX_DSPARK_DECODER_LAYER_INFIX = ".decoder_layer."
_MINIMAX_DSPARK_RENAMES = {"final_norm.weight": "norm.weight"}
# Every RMSNorm in this drafter is a Gemma norm, (1 + weight) * x. The three
# backbone norms (``input_layernorm``, ``post_attention_layernorm``, ``norm``)
# are built with ``use_gemma=True`` and keep the stored weight. Only the norms
# whose consumers read the raw weight get ``1 + weight`` folded in at load:
# ``q_norm`` / ``k_norm`` (the stacked k_norm read and the fused qk-norm + RoPE
# kernel in the block decode) and the wrapper-owned ``hidden_norm`` (a torch
# ``nn.RMSNorm``). The fold rounds ``1 + weight`` to bf16 once, which the
# MiniMax-M3 target also accepts for its layer-boundary norms.
_MINIMAX_DSPARK_GEMMA_NORM_SUFFIXES = (
    "q_norm.weight",
    "k_norm.weight",
    "hidden_norm.weight",
)
_MXFP8_BLOCK_SIZE = 32
_MXFP8_SCALE_SUFFIX = ".weight_scale_inv"


def remap_minimax_dspark_weight_name(name: str) -> str:
    """Checkpoint tensor name -> the name the DFlash/DSpark loaders expect.

    Strips the ``language_model.model.dspark.`` namespace and the
    ``.decoder_layer.`` level, and renames ``final_norm`` to ``norm``. Names
    outside the namespace are returned unchanged.
    """
    if not name.startswith(MINIMAX_DSPARK_WEIGHT_PREFIX):
        return name
    name = name[len(MINIMAX_DSPARK_WEIGHT_PREFIX) :]
    name = name.replace(_MINIMAX_DSPARK_DECODER_LAYER_INFIX, ".")
    return _MINIMAX_DSPARK_RENAMES.get(name, name)


def dequantize_mxfp8_weight(
    weight: torch.Tensor, scale_inv: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """``weight`` (e4m3, ``[out, in]``) times ``2 ** (scale_inv - 127)`` per
    ``[1, 32]`` block (``scale_inv``: UE8M0 as uint8, ``[out, in / 32]``), in
    ``dtype``."""
    if scale_inv.dtype != torch.uint8:
        # The exponent code is wanted, not the value it encodes: ``.to`` of a
        # float8_e8m0fnu tensor would convert ``2 ** k``, not ``k``.
        if scale_inv.element_size() != 1:
            raise ValueError(
                "MXFP8 weight_scale_inv must hold UE8M0 bytes (uint8 or "
                f"float8_e8m0fnu), got {scale_inv.dtype}"
            )
        scale_inv = scale_inv.view(torch.uint8)
    w = weight.to(torch.float32)
    exponent = scale_inv.to(torch.int32) - 127
    scale = torch.exp2(exponent.to(torch.float32))
    scale = scale.repeat_interleave(_MXFP8_BLOCK_SIZE, dim=1)[:, : w.shape[1]]
    return (w * scale).to(dtype)


def prepare_minimax_dspark_weights(weights: Dict, dtype: torch.dtype) -> Dict:
    """Rename, dequantize and norm-fold a MiniMax DSpark drafter checkpoint.

    Returns a new dict keyed by the DFlash/DSpark loader names, with every
    MXFP8 ``weight`` / ``weight_scale_inv`` pair replaced by one ``dtype``
    tensor and the raw-weight-consumed Gemma norms
    (``_MINIMAX_DSPARK_GEMMA_NORM_SUFFIXES``) incremented by one.
    """
    renamed = {remap_minimax_dspark_weight_name(k): v for k, v in weights.items()}
    # Every tensor is materialized whole on the host, and the dequantization
    # goes through float32, before any TP slicing: sized for this five-layer
    # drafter, not a pattern for a full backbone.
    out = {}
    for name, value in renamed.items():
        if name.endswith(_MXFP8_SCALE_SUFFIX):
            continue
        tensor = value[:] if hasattr(value, "__getitem__") else value
        scale_name = name[: -len(".weight")] + _MXFP8_SCALE_SUFFIX
        if name.endswith(".weight") and scale_name in renamed:
            scale = renamed[scale_name]
            scale = scale[:] if hasattr(scale, "__getitem__") else scale
            tensor = dequantize_mxfp8_weight(tensor, scale, dtype)
        elif name.endswith(_MINIMAX_DSPARK_GEMMA_NORM_SUFFIXES):
            tensor = tensor + 1.0
        out[name] = tensor
    return out


class MiniMaxDSparkAttention(Attention):
    """GQA attention of the MiniMax DSpark drafter: fused ``qkv_proj`` +
    ``o_proj`` with per-head ``q_norm`` / ``k_norm`` and partial NeoX RoPE.

    Only the projections, norms and RoPE parameters are read; the block decode
    is ``DFlashForCausalLM.dflash_forward``. ``self.pretrained_config`` is what
    that decode reads ``partial_rotary_factor`` from.
    """

    def __init__(self, model_config: ModelConfig, layer_idx: int) -> None:
        config = model_config.pretrained_config
        self.pretrained_config = config
        head_dim = int(
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        )
        super().__init__(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            max_position_embeddings=config.max_position_embeddings,
            bias=False,
            pos_embd_params=PositionalEmbeddingParams(
                type=PositionEmbeddingType.rope_gpt_neox,
                rope=RopeParams.from_config(config),
            ),
            rope_fusion=False,
            layer_idx=layer_idx,
            dtype=config.torch_dtype,
            dense_bias=False,
            config=model_config,
            head_dim=head_dim,
        )
        self.q_norm = RMSNorm(
            hidden_size=head_dim, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )
        self.k_norm = RMSNorm(
            hidden_size=head_dim, eps=config.rms_norm_eps, dtype=config.torch_dtype
        )


class MiniMaxDSparkDecoderLayer(DecoderLayer):
    """One drafter layer: GQA projections + dense swiglu-oai MLP + the two norms."""

    def __init__(self, model_config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        config = model_config.pretrained_config
        self.layer_idx = layer_idx
        self.self_attn = MiniMaxDSparkAttention(model_config, layer_idx)
        intermediate_size = int(
            getattr(config, "dspark_ffn_hidden_size", None)
            or getattr(config, "dense_intermediate_size", config.intermediate_size)
        )
        self.mlp = GatedMLP(
            hidden_size=config.hidden_size,
            intermediate_size=intermediate_size,
            bias=False,
            activation=torch.nn.functional.silu,
            swiglu_alpha=float(getattr(config, "swiglu_alpha", 1.702)),
            swiglu_beta=1.0,
            swiglu_limit=float(getattr(config, "swiglu_limit", 7.0)),
            dtype=config.torch_dtype,
            config=model_config,
            overridden_tp_size=1 if model_config.mapping.enable_attention_dp else None,
            layer_idx=layer_idx,
        )
        self.input_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=True,
        )
        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=True,
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError(
            "MiniMaxDSparkDecoderLayer is driven by DFlashForCausalLM.dflash_forward, "
            "not by the generic decoder loop."
        )


class MiniMaxDSparkModel(DecoderModel):
    """Weight container for the MiniMax DSpark block decode."""

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        config = model_config.pretrained_config
        # Replaced by the target's embedding in load_weights_from_target_model;
        # the checkpoint ships none.
        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            dtype=config.torch_dtype,
            mapping=model_config.mapping,
            tensor_parallel_mode=TensorParallelMode.COLUMN,
            gather_output=True,
        )
        self.layers = nn.ModuleList(
            [
                MiniMaxDSparkDecoderLayer(model_config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(
            hidden_size=config.hidden_size,
            eps=config.rms_norm_eps,
            dtype=config.torch_dtype,
            use_gemma=True,
        )

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError(
            "MiniMaxDSparkModel is a weight container for the DSpark block decode; "
            "see DFlashForCausalLM.dflash_forward."
        )


@register_auto_model("DSparkMiniMaxDraftModel")
class MiniMaxDSparkBackbone(DecoderModelForCausalLM[MiniMaxDSparkModel, PretrainedConfig]):
    """Registry entry for the MiniMax DSpark drafter checkpoint
    (``config.architectures == ["DSparkMiniMaxDraftModel"]``)."""

    def __init__(self, model_config: ModelConfig) -> None:
        config = model_config.pretrained_config
        super().__init__(
            MiniMaxDSparkModel(model_config),
            config=model_config,
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
        )


class MiniMaxDSparkForCausalLM(GQADSparkForCausalLM):
    """DSpark drafter on the MiniMax-M3 GQA backbone, from a standalone checkpoint.

    The GQA block decode and head set are inherited; this class only translates
    the checkpoint (namespace, MXFP8 dequantization, Gemma norm fold) before
    the DFlash loader sees it. See :func:`prepare_minimax_dspark_weights`.
    """

    def __init__(self, draft_config, *args: Any, **kwargs: Any) -> None:
        # The backbone must be built unquantized: the loader hands it bf16
        # tensors. ``quantization_config`` is dropped from config.json by
        # ``build_minimax_dspark_draft_config``, but a ``hf_quant_config.json``
        # next to the checkpoint would still quantize the Linears.
        quant_algo = getattr(draft_config.quant_config, "quant_algo", None)
        if quant_algo is not None:
            raise ValueError(
                "The MiniMax DSpark drafter dequantizes its MXFP8 weights at "
                f"load and must be built unquantized; the draft config carries "
                f"quant_algo={quant_algo}. Remove hf_quant_config.json from the "
                "drafter directory."
            )
        super().__init__(draft_config, *args, **kwargs)

    def load_weights(self, weights: Dict, weight_mapper: Any = None, **kwargs: Any) -> Any:
        weights = prepare_minimax_dspark_weights(weights, self.config.torch_dtype)
        return super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)


def draft_is_embedded_in_target(model_config) -> bool:
    """True when the DSpark draft weights live inside the target checkpoint.

    That is the DeepSeek-V4-Pro layout: the draft is ``mtp.*`` inside the target
    checkpoint and inherits its block definition, EPLB layer namespace and
    quantization.

    The answer comes from ``DSparkDecodingConfig.draft_is_embedded_in_target``
    rather than being re-derived here, because the worker and the spec metadata
    have to make the same call from ``_torch/speculative/`` -- which cannot
    import this package -- and a builder that disagreed with them would hand
    the worker a draft model whose attributes it does not have.
    """
    return bool(model_config.spec_config.draft_is_embedded_in_target)


@register_draft_model(SpeculativeDecodingMode.DSPARK)
def _build_dspark_draft(model_config, draft_config, lm_head, model):
    """Build the DSpark drafter for either flavour.

    Two levels of dispatch:

    1. Are the draft weights embedded in the target checkpoint? If so this is
       the DeepSeek-V4-Pro draft, whose stage count (``n_mtp_layers``) is not in
       the HF config and is derived from the ``mtp.*`` namespace.
    2. Otherwise the drafter is standalone, and its own ``model_type`` selects
       the backbone-specific class.

    Args:
        model_config: the target engine's ``ModelConfig``.
        draft_config: the drafter's own ``ModelConfig``.
        lm_head: unused; DSpark shares the target's head at weight-load time.
        model: the target model, whose aux streams the draft stages reuse.

    Returns:
        The draft ``nn.Module`` for this drafter.
    """
    if draft_is_embedded_in_target(model_config):
        num_stages = count_dspark_stages(model_config.spec_config.speculative_model)
        validate_dspark_eplb_layer_base(model_config, draft_config)
        draft_cls = DSv4DSparkForCausalLM
        draft_kwargs = {}
        if draft_config.pretrained_config.model_type in (
            "deepseek_v41",
            "deepseek_v41_text",
        ):
            from ..configs.deepseek_v41 import disagg_context_draft_kv_only_enabled
            from .modeling_dspark_v41 import DSv41DSparkForCausalLM

            draft_cls = DSv41DSparkForCausalLM
            # The separate draft config clears spec_config to avoid recursion.
            # Select the context implementation from the target's spec config.
            draft_kwargs["is_context_worker"] = disagg_context_draft_kv_only_enabled(
                model_config.spec_config
            )
        draft = draft_cls(
            draft_config,
            getattr(model, "aux_stream_dict", None),
            num_stages=num_stages,
            block_size=model_config.spec_config.block_size,
            # Resolved again against the draft's normalized quantization. The
            # embedded stages register into the target's load balancer.
            draft_moe_selection=_draft_moe_selection(
                model_config,
                model_config.spec_config,
                load_balancer=model_config.moe_load_balancer,
            ),
            **draft_kwargs,
        )
        draft.dspark_model.captures_batch_one_graph = (
            not draft_kwargs.get("is_context_worker", False)
            and 1 in model_config.cuda_graph_batch_sizes
        )
        draft.dspark_model.serves_batch_one_only = (
            draft.dspark_model.captures_batch_one_graph and model_config.max_batch_size == 1
        )
        return draft

    # Dispatch on the attention shape, not on model_type: the block decode is
    # what differs between the two wrappers, and everything below it
    # (``DFlashForCausalLM.__init__``) already resolves the backbone through the
    # model registry, so keying on model_type a second time would force a new
    # entry for every GQA family that already works. The MiniMax drafter is the
    # one architecture-keyed exception: its checkpoint needs a translation step
    # (namespace, MXFP8, Gemma norms) that the generic GQA loader has no hook for.
    draft_arches = getattr(draft_config.pretrained_config, "architectures", None) or []
    if draft_arches and draft_arches[0] == MINIMAX_DSPARK_DRAFT_ARCH:
        drafter_cls = MiniMaxDSparkForCausalLM
    elif is_mla_dspark_drafter(draft_config.pretrained_config):
        return MLADSparkForCausalLM(
            draft_config,
            dflash_attention_backend=model_config.spec_config.attention_backend,
            spec_max_draft_len=model_config.spec_config.max_draft_len,
            spec_confidence_scheduling=model_config.spec_config.enable_confidence_scheduling,
        )
    else:
        drafter_cls = GQADSparkForCausalLM
    # The drafter's own ModelConfig has no spec_config, so the worker's mask id,
    # draft length and use of the confidence head are handed over here.
    return drafter_cls(
        draft_config,
        dflash_attention_backend=model_config.spec_config.attention_backend,
        spec_mask_token_id=model_config.spec_config.mask_token_id,
        spec_max_draft_len=model_config.spec_config.max_draft_len,
        spec_confidence_scheduling=model_config.spec_config.enable_confidence_scheduling,
    )


__all__ = [
    # Embedded (DeepSeek-V4-Pro) flavour.
    "DSv4DSparkBlock",
    "DSv4DSparkDraftModel",
    "DSv4DSparkForCausalLM",
    # Standalone flavour.
    "GQADSparkForCausalLM",
    "MLADSparkForCausalLM",
    # MiniMax-M3 GQA drafter and its checkpoint translation.
    "MiniMaxDSparkForCausalLM",
    "MiniMaxDSparkBackbone",
    "MiniMaxDSparkModel",
    "prepare_minimax_dspark_weights",
    "remap_minimax_dspark_weight_name",
    "dequantize_mxfp8_weight",
    # MLA drafter backbone (a weight container for the block decode).
    "K3DsparkForCausalLM",
    "K3DsparkModel",
    "build_dspark_mla_yarn_rope",
    "build_dspark_mla_yarn_freqs_cis",
    "apply_dspark_mla_rope",
    "draft_is_embedded_in_target",
    "validate_dspark_eplb_layer_base",
    "validate_dspark_eplb_stage_layers",
    # Captured-context attention primitives.
    "get_dspark_topk_idxs",
    "get_dspark_topk_idxs_batched",
    "dspark_sparse_attn",
    "precompute_dspark_freqs_cis",
    "apply_dspark_rotary",
    "apply_dspark_rotary_batched",
    "dspark_attention_forward",
    "dspark_attention_forward_batched",
    # Block draft I/O.
    "build_draft_input_ids",
    "dspark_propose",
]


#: cuBLASLt configs (``CublasLtBf16GemmRunner`` ids) for the DSpark draft's BF16 GEMMs on SM107 by weight ``(n, k)``:
#: ``(min_rows, max_rows, ids)``, all split-K 1 so the outputs are F.linear's bits; other rows keep F.linear.
_DRAFT_GEMM_PINS = {
    # The shared target LM head (vocab 129280, hidden 5120); 128x320 needs a third row tile past 640 rows.
    (129280, 5120): (
        # 128x320, cluster 1x2
        (561, 640, (66, 176, 35, 1, 0, 0, 0, 5, 0)),
        # 192x192, cluster 1x2
        (705, 768, (66, 209, 35, 1, 0, 0, 0, 5, 0)),
    ),
    # wo_b (hidden 5120 from the 8 x 1024 O-LoRA rows): 160x128, cluster 1x2
    (5120, 8192): ((705, 768, (66, 30, 35, 1, 0, 0, 0, 5, 0)),),
}


@lru_cache(maxsize=1)
def _draft_gemm_runner():
    """The cuBLASLt runner of ``_DRAFT_GEMM_PINS`` on SM107 where the build carries it, else None (decided once)."""
    if get_sm_version() != 107:
        return None
    try:
        runner = torch.classes.trtllm.CublasLtBf16GemmRunner()
    except (AttributeError, RuntimeError):
        return None
    logger.info(
        f"DSpark draft GEMM pins: {len(_DRAFT_GEMM_PINS)} weight shapes on SM107 (cuBLASLt split-K 1)"
    )
    return runner


def _draft_gemm_pinned(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """``x @ weight.T`` (``x [..., k]`` BF16) on the pinned cuBLASLt algo of its row band, or None (no pin applies)."""
    if weight.dim() != 2 or x.dim() < 2 or x.shape[-1] != weight.shape[1]:
        return None
    n, k = weight.shape
    bands = _DRAFT_GEMM_PINS.get((n, k))
    if bands is None:
        return None
    rows = x.numel() // k
    ids = next((ids for lo, hi, ids in bands if lo <= rows <= hi), None)
    if ids is None:
        return None
    runner = _draft_gemm_runner()
    if runner is None:
        return None
    flat = x.reshape(rows, k)
    if not (
        flat.is_cuda
        and weight.is_cuda
        and flat.dtype == weight.dtype == torch.bfloat16
        and flat.stride(-1) == weight.stride(-1) == 1
        and flat.stride(0) == k
        and weight.stride(0) == k
        # cuBLASLt's algo lists assume 256-byte aligned operands.
        and flat.data_ptr() % 256 == 0
        and weight.data_ptr() % 256 == 0
    ):
        return None
    out = flat.new_empty((rows, n))
    runner.run_gemm(flat, weight, out, [0, *ids])
    return out.view(*x.shape[:-1], n)


def _plain_bf16_head(head: LMHead, rows: torch.Tensor) -> bool:
    """Whether ``head.apply_linear(rows)`` is the plain BF16 ``F.linear`` (one cuBLAS GEMM, FP32 accumulation, BF16
    logits), the GEMM ``_draft_gemm_pinned`` reproduces. Depends only on the head's configuration and the row count."""
    from ..._utils import is_sm_100f
    from ..modules.linear import UnquantizedLinearMethod
    from ..modules.low_m_gemm import _should_apply_low_m_gemm

    return (
        type(head.quant_method) is UnquantizedLinearMethod
        and not head._writes_output_dtype()
        and head._locality_domain_weight_shards is None
        and head.lora is None
        and not (head.use_cute_dsl_bf16_gemm and is_sm_100f())
        and not head.use_custom_cublas_mm
        and not _should_apply_low_m_gemm(rows, head)
    )


def _projection_gemm(
    x: torch.Tensor, weight: torch.Tensor, op, out: Optional[torch.Tensor] = None, groups: int = 1
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` per group (``[..., groups * K]`` rows) on a target's small-M BF16 projection op where it
    takes the operands (the stock call's bits), into ``out`` (new when None), else None."""
    if op is None or x.dtype != torch.bfloat16 or weight.dim() != 2:
        return None
    rows = x.reshape(-1, x.shape[-1])
    if out is None:
        out = x.new_empty((*x.shape[:-1], weight.shape[0] // groups * groups))
    flat = out.view(rows.shape[0], -1)
    if not op.takes(rows, weight, flat, groups):
        return None
    op(rows, weight, flat, groups)
    return out


def _linear_projection(
    x: torch.Tensor,
    weight_or_projection: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    projection_gemm=None,
) -> torch.Tensor:
    """Apply either a reference tensor weight (on a target's small-M projection op or its pinned cuBLASLt algo where
    one applies, the same bits) or a loaded ``Linear`` module."""
    if callable(weight_or_projection):
        return weight_or_projection(x)
    small = _projection_gemm(x, weight_or_projection, projection_gemm)
    if small is not None:
        return small
    pinned = _draft_gemm_pinned(x, weight_or_projection)
    return pinned if pinned is not None else F.linear(x, weight_or_projection)


def _can_use_fused_fp8_input_projection(
    projection: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    in_features: int,
) -> bool:
    """Return whether a loaded Linear accepts Rubin R128c4 FP8 input."""
    if (
        get_sm_version() != 107
        or not IS_CUTLASS_DSL_RUBIN_AVAILABLE
        or not callable(projection)
        or in_features % 128 != 0
        or getattr(projection, "in_features", None) != in_features
        or getattr(projection, "has_fp8_block_scales", False) is not True
        or not (
            getattr(projection, "use_cute_dsl_blockscaling_mm", False) is True
            or getattr(projection, "disable_deep_gemm", False) is True
        )
        or getattr(projection, "bias", None) is not None
        or getattr(projection, "lora", None) is not None
        or getattr(projection, "_locality_domain_weight_shards", None) is not None
    ):
        return False

    weight = getattr(projection, "weight", None)
    weight_scale = getattr(projection, "weight_scale", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.dtype == torch.float8_e4m3fn
        and weight.ndim == 2
        and weight.shape[1] == in_features
        and weight.is_contiguous()
        and isinstance(weight_scale, torch.Tensor)
        and weight_scale.dtype == torch.uint8
        and weight_scale.is_contiguous()
    )


def _can_use_fused_fp8_output_projection(
    wo_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    o_a_proj: torch.Tensor,
    n_groups: int,
    o_lora_rank: int,
) -> bool:
    """Return whether ``wo_b`` consumes the Rubin R128c4 FP8 layout."""
    return (
        _can_use_fused_fp8_input_projection(wo_b, n_groups * o_lora_rank)
        and o_a_proj.dtype == torch.float8_e4m3fn
        and o_lora_rank % 128 == 0
        and tuple(o_a_proj.shape[:2]) == (n_groups, o_lora_rank)
    )


def _qkv_projections(
    x: torch.Tensor,
    main_x: torch.Tensor,
    *,
    wq_a: Optional[torch.Tensor],
    wkv: Optional[torch.Tensor],
    q_norm_w: torch.Tensor,
    qkv_proj: Optional[Callable[[torch.Tensor], torch.Tensor]],
    use_fused_fp8_input: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project Q-latent and MQA K/V, fusing q_a+wkv when a module is supplied."""
    if qkv_proj is None:
        if wq_a is None or wkv is None:
            raise ValueError("DSpark attention requires tensor weights or a fused qkv projection")
        return F.linear(x, wq_a), F.linear(x, wkv), F.linear(main_x, wkv)

    q_lora_rank = q_norm_w.shape[0]
    # Group main and draft rows separately so the last-dimension Q/KV splits
    # retain a constant row stride across batches. The views are metadata-only.
    main_rows = main_x.view(-1, main_x.shape[-1])
    block_rows = x.view(-1, x.shape[-1])
    if use_fused_fp8_input:
        qkv_input = cute_dsl_dspark_concat_fp8_quant(main_rows, block_rows)
    else:
        qkv_input = torch.cat((main_rows, block_rows), dim=0)
    qkv_rows = qkv_proj(qkv_input)
    main_qkv, qkv = qkv_rows.split((main_rows.shape[0], block_rows.shape[0]), dim=0)
    main_qkv = main_qkv.view(*main_x.shape[:-1], qkv_rows.shape[-1])
    qkv = qkv.view(*x.shape[:-1], qkv_rows.shape[-1])
    q_latent, kv = qkv.split((q_lora_rank, qkv.shape[-1] - q_lora_rank), dim=-1)
    main_kv = main_qkv[..., q_lora_rank:]
    return q_latent, kv, main_kv


def _q_projection(
    q_latent: torch.Tensor,
    q_norm_w: torch.Tensor,
    eps: float,
    wq_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    use_fused_fp8_input: bool,
    batched_freqs_cis: Optional[torch.Tensor] = None,
    projection_gemm=None,
) -> torch.Tensor:
    """Apply q-latent RMSNorm and q_b, optionally sharing one FP8 producer (``projection_gemm``: see
    ``_linear_projection``)."""
    if use_fused_fp8_input:
        q_input = cute_dsl_dspark_rmsnorm_fp8_quant(q_latent, q_norm_w, eps)
        q = wq_b(q_input)
        return q.view(*q_latent.shape[:-1], q.shape[-1])

    if batched_freqs_cis is not None:
        return _linear_projection(
            _rmsnorm_rope_batched(q_latent, q_norm_w, eps, 0, batched_freqs_cis),
            wq_b,
            projection_gemm,
        )
    q = _rmsnorm(q_latent, q_norm_w, eps)
    return _linear_projection(q, wq_b, projection_gemm)


def _output_projection(
    o: torch.Tensor,
    *,
    wo_a: Optional[torch.Tensor],
    wo_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    n_groups: int,
    o_lora_rank: int,
    o_a_proj: Optional[torch.Tensor],
    o_a_scale: Optional[torch.Tensor],
    o_a_dequant: Optional[torch.Tensor],
    use_fused_output_projection: Optional[bool] = None,
    projection_gemm=None,
) -> torch.Tensor:
    """Apply the grouped o_a projection followed by o_b (``projection_gemm``: see ``_linear_projection``)."""
    batch, block = o.shape[:2]
    if o_a_proj is None:
        if wo_a is None:
            raise ValueError("DSpark attention requires a tensor wo_a or a loaded FP8 o_a")
        # The batched GEMM writes straight into the [batch, block, n_groups * o_lora_rank]
        # input of wo_b.
        wo_a_v = wo_a.view(n_groups, o_lora_rank, -1)
        o_lora = o.new_empty(batch, block, n_groups * o_lora_rank)
        if (
            _projection_gemm(
                o.reshape(batch * block, -1), wo_a, projection_gemm, o_lora, groups=n_groups
            )
            is None
        ):
            torch.bmm(
                o.reshape(batch * block, n_groups, -1).transpose(0, 1),
                wo_a_v.transpose(1, 2),
                out=o_lora.view(batch * block, n_groups, o_lora_rank).transpose(0, 1),
            )
        return _linear_projection(o_lora, wo_b)

    if o_a_proj.dtype != torch.float8_e4m3fn:
        grouped_o = o.reshape(batch * block, n_groups, -1).transpose(0, 1)
        o_lora = torch.bmm(grouped_o, o_a_proj.transpose(1, 2))
        o_lora = o_lora.transpose(0, 1).reshape(batch, block, n_groups * o_lora_rank)
        return _linear_projection(o_lora, wo_b)

    if o_a_scale is None:
        raise ValueError("The DSpark FP8 o_a projection requires block scales")

    grouped_o = o.reshape(batch * block, n_groups, -1)
    if use_fused_output_projection is None:
        use_fused_output_projection = _can_use_fused_fp8_output_projection(
            wo_b, o_a_proj, n_groups, o_lora_rank
        )
    if use_fused_output_projection:
        grouped_o_fp8, grouped_o_scale = torch.ops.trtllm.fp8_batched_quantize_1x128_permute102(
            grouped_o
        )
        return _fused_fp8_output_projection_from_quantized(
            grouped_o_fp8,
            grouped_o_scale,
            batch=batch,
            block=block,
            wo_b=wo_b,
            n_groups=n_groups,
            o_lora_rank=o_lora_rank,
            o_a_proj=o_a_proj,
            o_a_scale=o_a_scale,
        )

    from ..attention.mla import fp8_block_scaling_bmm_out

    o_lora = o.new_empty((n_groups, batch * block, o_lora_rank))
    fp8_block_scaling_bmm_out(
        grouped_o,
        o_a_proj,
        o_a_scale,
        o_lora,
        mat2_dequant=o_a_dequant,
        use_cute_dsl_blockscaling_bmm=True,
    )
    o_lora = o_lora.transpose(0, 1).reshape(batch, block, n_groups * o_lora_rank)
    return _linear_projection(o_lora, wo_b)


def _fused_fp8_output_projection_from_quantized(
    grouped_o_fp8: torch.Tensor,
    grouped_o_scale: torch.Tensor,
    *,
    batch: int,
    block: int,
    wo_b: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
    n_groups: int,
    o_lora_rank: int,
    o_a_proj: torch.Tensor,
    o_a_scale: torch.Tensor,
) -> torch.Tensor:
    """Consume group-major FP8 attention output in the fused OA/OB path."""
    rows = batch * block
    flat_n = n_groups * o_lora_rank
    fp8_output = grouped_o_fp8.new_empty((rows, flat_n))
    fp8_batched = fp8_output.view(rows, n_groups, o_lora_rank).transpose(0, 1)
    packed_scale = torch.empty(
        (mxfp8_scale_infer_shape([[rows, flat_n]]),),
        dtype=torch.uint8,
        device=grouped_o_fp8.device,
    )
    torch.ops.trtllm.cute_dsl_fp8_bmm_quantize_rubin_out(
        grouped_o_fp8,
        o_a_proj,
        grouped_o_scale,
        o_a_scale,
        fp8_batched,
        packed_scale,
    )
    projected = wo_b((fp8_output, packed_scale))
    return projected.view(batch, block, projected.shape[-1])


def _use_dspark_bf16_linear(mapping, fp8_supported: bool = True) -> bool:
    """Select the weight binder for the DSpark draft attention projections.

    Without ``TRTLLM_DSPARK_LINEAR_BACKEND``, FP8 is used only on SM107 with
    unsharded attention (TP=1 or attention DP). ``fp8_supported=False`` marks a
    drafter that requires BF16 fallback weights (DeepSeek-V4.1). Its batched
    paths can use native MXFP8 operands under their own eligibility checks.
    """
    requested = os.environ.get(_DSPARK_LINEAR_BACKEND_ENV)
    sharded = mapping.tp_size > 1 and not mapping.enable_attention_dp
    if requested is None:
        return not fp8_supported or sharded or get_sm_version() != 107
    backend = requested.lower()
    if backend not in ("fp8", "bf16"):
        raise ValueError(f"{_DSPARK_LINEAR_BACKEND_ENV} must be 'fp8' or 'bf16', got {backend!r}")
    if backend == "fp8" and not fp8_supported:
        raise ValueError(
            f"{_DSPARK_LINEAR_BACKEND_ENV}=fp8 is not supported by this DSpark drafter "
            "(DeepSeek-V4.1 uses the BF16 weight binder); unset "
            f"{_DSPARK_LINEAR_BACKEND_ENV} or set it to bf16"
        )
    if backend == "fp8" and sharded:
        raise ValueError(f"{_DSPARK_LINEAR_BACKEND_ENV}=fp8 requires TP=1 or attention DP")
    return backend == "bf16"


def _stack_fp8_projection_output_rows(
    projections: List[Linear], output_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack trailing output rows and rebuild their shared R128c4 scales."""
    if output_rows <= 0 or output_rows % 128 != 0:
        raise ValueError(
            f"DSpark stacked FP8 output_rows must be a positive multiple of 128, got {output_rows}"
        )

    weights = []
    linear_scales = []
    for projection in projections:
        weight = projection.weight
        if (
            weight.ndim != 2
            or weight.shape[0] % 128 != 0
            or weight.shape[1] % 128 != 0
            or output_rows > weight.shape[0]
        ):
            raise ValueError(
                "DSpark stacked FP8 projections require 2-D 128-aligned weights "
                f"with at least {output_rows} rows, got shape {tuple(weight.shape)}"
            )
        linear_scale = unswizzle_sf(
            projection.weight_scale,
            weight.shape[0],
            weight.shape[1],
            scaling_vector_size=32,
        )
        weights.append(weight[-output_rows:])
        linear_scales.append(linear_scale[-output_rows:])

    stacked_weight = torch.cat(weights, dim=0).contiguous()
    stacked_scale = swizzle_sf(
        torch.cat(linear_scales, dim=0),
        len(projections) * output_rows,
        stacked_weight.shape[1],
        scaling_vector_size=32,
    )
    return stacked_weight, stacked_scale
