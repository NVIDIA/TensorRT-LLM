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
# Captured-context attention reads managed KV pages and the noncausal draft
# block, with a learnable attention sink contributing only to the denominator.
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

2. **Captured-context attention** — projections and rotary helpers feeding
   paged attention over the retained context and the noncausal draft block.

3. **Block draft I/O** — ``build_draft_input_ids`` (the
   ``[bonus_token, noise, ...]`` block input) and ``dspark_propose`` (Markov
   refinement + static confidence truncation).

4. **Standalone DSpark drafters** — :class:`GQADSparkForCausalLM`, plus the
   ``_build_dspark_draft`` dispatch that picks between the two flavours on
   deployment form alone.

The per-stage *backbone* forward (block attention whose K/V derive from
``main_x``, + MoE + mHC) consumes the loaded block-scaled FP8 projections directly by
default when attention projections are unsharded. Plain tensor parallelism
automatically uses dequantized BF16 projections; set
``TRTLLM_DSPARK_LINEAR_BACKEND=bf16`` before model construction to select the same
fallback explicitly.
``forward_embed`` (capture) and ``forward_head`` (block draft) below are the
reference-faithful, unit-validated I/O stages.
"""

import copy
import gc
import json
import math
import os
import re
import weakref
from functools import lru_cache
from typing import Callable, Dict, List, NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._utils import get_sm_version, is_sm_100f
from ..attention_backend.dspark import write_dspark_context
from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE, IS_CUTLASS_DSL_RUBIN_AVAILABLE
from ..distributed import AllReduceFusionOp, AllReduceParams
from ..modules.decoder_layer import DecoderLayer
from ..modules.embedding import Embedding
from ..modules.gated_mlp import GatedMLP
from ..modules.linear import Linear, TensorParallelMode
from ..modules.mhc.hyper_connection import HCHead
from ..modules.multi_stream_utils import do_multi_stream
from ..modules.rms_norm import RMSNorm
from ..pyexecutor.config_utils import is_mla
from ..speculative.dflash_attention import DRAFT_FP8_KV_SCALE, to_draft_fp8
from ..speculative.interface import SpeculativeDecodingMode
from ..speculative.spec_tail_kernels import (
    draft_fusion_enabled,
    scatter_rows_to_pool,
    spec_tail_fusion_enabled,
)
from ..utils import AuxStreamType, swizzle_sf, unswizzle_sf
from .modeling_deepseekv4 import (
    DeepseekV4DecoderLayer,
    DeepseekV4WeightLoader,
    _get_deepseek_v4_routed_moe_scale_name,
    _maybe_view_deepseek_v4_routed_moe_tensor,
    _normalize_deepseek_v4_nvfp4_mixed_precision_config,
    _rename_deepseek_v4_attn_subkey,
    _rename_deepseek_v4_ffn_subkey,
)
from .modeling_dflash import DFlashForCausalLM, resolve_dspark_head_config
from .modeling_speculative import (
    DSparkConfidenceHead,
    SpecDecOneEngineForCausalLM,
    build_markov_head,
    confident_prefix_length,
    dspark_markov_chain_logits,
)
from .modeling_utils import DecoderModel, register_auto_model, register_draft_model

if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
    from ..custom_ops.dspark_attention_custom_op import (
        _run_cute_dsl_dspark_mxfp8_gemm_rubin_prevalidated,
    )

if IS_CUTLASS_DSL_AVAILABLE:
    from ..custom_ops import dspark_attention_custom_op  # noqa: F401
    from ..custom_ops.dspark_rmsnorm_rope_custom_op import (
        _get_dspark_arch_str,
        cute_dsl_dspark_concat_fp8_quant,
        cute_dsl_dspark_rmsnorm_fp8_quant,
        cute_dsl_dspark_rmsnorm_rope,
        cute_dsl_dspark_rmsnorm_rope_draft_block,
        cute_dsl_dspark_rmsnorm_rope_page_write,
        is_fused_dspark_rmsnorm_rope_supported,
    )


# TLLM_DSPARK_MLA_SPLIT_QKV_STREAMS=1, read per call (a CUDA graph keeps what was
# read at capture), cute_dsl block decode over a BF16 pool only: every MLA drafter
# layer runs its kv path (block latents -> RMSNorm/RoPE -> block write into the
# pool) beside its q path (q_a_layernorm -> q_b -> rope_into -> k absorption),
# joined before attention. With the fused q_a / kv_a GEMM the fork follows that
# GEMM. The RMSNorm/RoPE kernel stores the block latents straight into the pool
# instead of a staging buffer and a scatter. Same arithmetic as the
# sequential path, so bit-exact with it. Two streams are used only where
# multi-stream is on (do_multi_stream(): the CUDA graph runner's warmup and
# capture); other steps run the two halves one after the other.
_SPLIT_QKV_STREAMS_ENV_VAR = "TLLM_DSPARK_MLA_SPLIT_QKV_STREAMS"


def _split_qkv_streams_on() -> bool:
    return os.environ.get(_SPLIT_QKV_STREAMS_ENV_VAR, "0") == "1"


def _split_qkv_use_aux_stream() -> bool:
    """The two-stream half of the split (a seam: tests turn it off to measure the pool write alone)."""
    return True


def _split_qkv_direct_pool_write() -> bool:
    """The direct pool-write half of the split (a seam: tests turn it off to measure the streams alone)."""
    return True


if IS_CUTLASS_DSL_AVAILABLE:
    import cutlass
    import cutlass.cute as cute

    from ..cute_dsl_kernels.blackwell.dspark_rmsnorm_rope import DSparkRMSNormRoPEKernel

    try:
        from cuda.bindings import driver as _cuda_driver
    except ImportError:
        from cuda import cuda as _cuda_driver

    class _RMSNormRoPEPoolWriteKernel(DSparkRMSNormRoPEKernel):
        """``DSparkRMSNormRoPEKernel`` (weight, RMSNorm over ``norm_dim``, one head)
        whose row ``r`` lands in ``pool[pages[r], offsets[r]]`` instead of
        ``output[r]``. The body is the base kernel's; only the store index differs."""

        def __init__(self, hidden_dim: int, rope_dim: int, eps: float, norm_dim: int):
            super().__init__(hidden_dim, rope_dim, 1, eps, True, True, False, norm_dim=norm_dim)

        @cute.jit
        def __call__(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            freqs: cute.Tensor,
            pool: cute.Tensor,
            pages: cute.Tensor,
            offsets: cute.Tensor,
            stream: _cuda_driver.CUstream,
        ):
            self.kernel(x, weight, freqs, pool, pages, offsets).launch(
                grid=[x.shape[0], 1, 1],
                block=[self.num_threads, 1, 1],
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            freqs: cute.Tensor,
            pool: cute.Tensor,
            pages: cute.Tensor,
            offsets: cute.Tensor,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            row, _, _ = cute.arch.block_idx()
            page = pages[row]
            off = offsets[row]

            inverse_rms = cutlass.Float32(1.0)
            if cutlass.const_expr(self.apply_rmsnorm):
                sum_sq = cutlass.Float32(0.0)
                for item in cutlass.range_constexpr(self.norm_elements_per_thread):
                    dim = tidx + item * self.num_threads
                    value = cutlass.Float32(x[row, dim])
                    sum_sq += value * value
                sum_sq = cute.arch.warp_reduction_sum(sum_sq)
                inverse_rms = cute.math.rsqrt(sum_sq / self.norm_dim + self.eps)

            if cutlass.const_expr(self.write_nope):
                for item in cutlass.range_constexpr(self.nope_elements_per_thread):
                    dim = tidx + item * self.num_threads
                    value = cutlass.Float32(x[row, dim]) * inverse_rms
                    if cutlass.const_expr(self.apply_weight):
                        value *= cutlass.Float32(weight[dim])
                    pool[page, off, dim] = value.to(pool.element_type)

            if cutlass.const_expr(self.rope_pairs > 0):
                freq_row = row // self.num_heads
                for item in cutlass.range_constexpr(self.pairs_per_thread):
                    pair = tidx + item * self.num_threads
                    real_dim = self.nope_dim + pair * 2
                    imag_dim = real_dim + 1
                    out_real = self.out_rope_offset + pair * 2
                    out_imag = out_real + 1
                    real = cutlass.Float32(x[row, real_dim])
                    imag = cutlass.Float32(x[row, imag_dim])
                    if cutlass.const_expr(self.norm_covers_rope):
                        real *= inverse_rms
                        imag *= inverse_rms
                        if cutlass.const_expr(self.apply_weight):
                            real *= cutlass.Float32(weight[real_dim])
                            imag *= cutlass.Float32(weight[imag_dim])
                    cos = cutlass.Float32(freqs[freq_row, pair, 0])
                    sin = cutlass.Float32(freqs[freq_row, pair, 1])
                    if cutlass.const_expr(self.inverse_rope):
                        sin = -sin
                    pool[page, off, out_real] = (real * cos - imag * sin).to(pool.element_type)
                    pool[page, off, out_imag] = (imag * cos + real * sin).to(pool.element_type)

    @lru_cache(maxsize=None)
    def _compile_rmsnorm_rope_pool_write(
        hidden_dim: int, rope_dim: int, eps: float, norm_dim: int, strided_rows: bool
    ):
        """Compile ``_RMSNormRoPEPoolWriteKernel``. ``strided_rows`` compiles ``x``
        with a runtime row stride: with the fused q_a / kv_a GEMM the block
        latents are the kv columns of each row of that GEMM's output."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "DSpark RMSNorm/RoPE pool write must be warmed up before CUDA graph capture"
            )
        rows = cute.sym_int()
        if strided_rows:
            x_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (rows, hidden_dim), stride=(cute.sym_int64(), 1)
            )
        else:
            x_fake = cute.runtime.make_fake_compact_tensor(
                cutlass.BFloat16, (rows, hidden_dim), stride_order=(1, 0)
            )
        weight_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.BFloat16, (norm_dim,), stride_order=(0,)
        )
        freqs_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (cute.sym_int(), cute.sym_int(), 2), stride_order=(2, 1, 0)
        )
        pool_fake = cute.runtime.make_fake_tensor(
            cutlass.BFloat16,
            (cute.sym_int(), cute.sym_int(), hidden_dim),
            stride=(cute.sym_int64(), hidden_dim, 1),
        )
        pages_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int64, (rows,), stride_order=(0,)
        )
        offsets_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int64, (rows,), stride_order=(0,)
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        kernel = _RMSNormRoPEPoolWriteKernel(hidden_dim, rope_dim, eps, norm_dim)
        return cute.compile(
            kernel,
            x_fake,
            weight_fake,
            freqs_fake,
            pool_fake,
            pages_fake,
            offsets_fake,
            stream_fake,
            options="--opt-level 2 --enable-tvm-ffi",
        )


def _rmsnorm_rope_pool_write(
    blk_latent, weight, eps, rope_head_dim, freqs_cis, layer_cache, fixup, norm_dim
) -> bool:
    """``_rmsnorm_rope_batched(blk_latent, ..., norm_dim=norm_dim)`` stored at
    ``pool[fixup.pages, fixup.offsets]`` in one kernel.

    Returns False, writing nothing, when the inputs do not fit the kernel (a
    BF16 pool, BF16 rows of unit inner stride, int64 pages / offsets).
    """
    if not (IS_CUTLASS_DSL_AVAILABLE and is_sm_100f()):
        return False
    freqs_real = torch.view_as_real(freqs_cis).reshape(-1, freqs_cis.shape[-1], 2)
    if not is_fused_dspark_rmsnorm_rope_supported(
        blk_latent, weight, freqs_real, 1, rope_head_dim, norm_dim
    ):
        return False
    pool = layer_cache[:, 0, 0]  # [pages, page_size, head_dim]
    x = blk_latent.view(-1, blk_latent.shape[-1])
    pages, offsets = fixup.pages.reshape(-1), fixup.offsets.reshape(-1)
    if not (
        x.stride(-1) == 1
        and x.stride(0) >= x.shape[-1]
        and freqs_real.shape[0] == x.shape[0]
        and pool.dtype == x.dtype == torch.bfloat16
        and pool.shape[-1] == x.shape[-1]
        and pool.stride(1) == pool.shape[-1]
        and pool.stride(2) == 1
        and pages.dtype == offsets.dtype == torch.int64
        and pages.is_contiguous()
        and offsets.is_contiguous()
        and pages.numel() == x.shape[0]
        and x.shape[0] > 0
    ):
        return False
    _compile_rmsnorm_rope_pool_write(
        x.shape[-1], rope_head_dim, eps, norm_dim, x.stride(0) != x.shape[-1]
    )(x, weight, freqs_real, pool, pages, offsets)
    return True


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


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm matching the DeepSpec reference (fp32 reduce, then * weight)."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (weight.float() * xf).to(dtype)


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
    if not (IS_CUTLASS_DSL_AVAILABLE and is_sm_100f()):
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
    if IS_CUTLASS_DSL_AVAILABLE and is_sm_100f():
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


def _linear_projection(
    x: torch.Tensor,
    weight_or_projection: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Apply either a reference tensor weight or a loaded ``Linear`` module."""
    if callable(weight_or_projection):
        return weight_or_projection(x)
    return F.linear(x, weight_or_projection)


def _prequantized_fp8_projection(
    x: tuple[torch.Tensor, torch.Tensor],
    projection: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Run a bind-time-validated Rubin FP8 projection without Linear dispatch."""
    activation, activation_scale = x
    tuning_config = getattr(projection, "_dspark_generation_tuning_config", None)
    return _run_cute_dsl_dspark_mxfp8_gemm_rubin_prevalidated(
        activation,
        projection.weight,
        activation_scale,
        projection.weight_scale,
        materialize_launch=True,
        tuning_config=tuning_config,
    )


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
        or getattr(projection, "_ugpu_weight_shards", None) is not None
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
    if (
        get_sm_version() != 107
        or not IS_CUTLASS_DSL_RUBIN_AVAILABLE
        or not callable(wo_b)
        or getattr(wo_b, "has_fp8_block_scales", False) is not True
        or not (
            getattr(wo_b, "use_cute_dsl_blockscaling_mm", False) is True
            or getattr(wo_b, "disable_deep_gemm", False) is True
        )
    ):
        return False

    weight = getattr(wo_b, "weight", None)
    weight_scale = getattr(wo_b, "weight_scale", None)
    flat_n = n_groups * o_lora_rank
    return (
        o_a_proj.dtype == torch.float8_e4m3fn
        and o_lora_rank % 128 == 0
        and tuple(o_a_proj.shape[:2]) == (n_groups, o_lora_rank)
        and getattr(wo_b, "in_features", None) == flat_n
        and isinstance(weight, torch.Tensor)
        and weight.dtype == torch.float8_e4m3fn
        and isinstance(weight_scale, torch.Tensor)
        and weight_scale.dtype == torch.uint8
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
    # Rubin folds their concatenation into the projection FP8 input producer;
    # other paths keep the original concatenation.
    main_rows = main_x.view(-1, main_x.shape[-1])
    block_rows = x.view(-1, x.shape[-1])
    if use_fused_fp8_input:
        qkv_input = cute_dsl_dspark_concat_fp8_quant(main_rows, block_rows)
    else:
        qkv_input = torch.cat((main_rows, block_rows), dim=0)
    qkv_rows = (
        _prequantized_fp8_projection(qkv_input, qkv_proj)
        if use_fused_fp8_input
        else qkv_proj(qkv_input)
    )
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
) -> torch.Tensor:
    """Apply q-latent RMSNorm and q_b, optionally sharing one FP8 producer."""
    if use_fused_fp8_input:
        q_input = cute_dsl_dspark_rmsnorm_fp8_quant(q_latent, q_norm_w, eps)
        q = _prequantized_fp8_projection(q_input, wq_b)
        return q.view(*q_latent.shape[:-1], q.shape[-1])

    if batched_freqs_cis is not None:
        return _linear_projection(
            _rmsnorm_rope_batched(q_latent, q_norm_w, eps, 0, batched_freqs_cis),
            wq_b,
        )
    q = _rmsnorm(q_latent, q_norm_w, eps)
    return _linear_projection(q, wq_b)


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
) -> torch.Tensor:
    """Apply the grouped o_a projection followed by o_b."""
    batch, block = o.shape[:2]
    if o_a_proj is None:
        if wo_a is None:
            raise ValueError("DSpark attention requires a tensor wo_a or a loaded FP8 o_a")
        o = o.reshape(batch, block, n_groups, -1)
        wo_a_v = wo_a.view(n_groups, o_lora_rank, -1)
        o_lora = torch.einsum("bsgd,grd->bsgr", o, wo_a_v).flatten(2)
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

    from ..modules.mla import fp8_block_scaling_bmm_out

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
    scale_m = (rows + 127) // 128 * 128
    scale_k = ((flat_n + 31) // 32 + 3) // 4 * 4
    packed_scale = torch.empty(
        (scale_m * scale_k,),
        dtype=torch.uint8,
        device=grouped_o_fp8.device,
    )
    max_batch = getattr(wo_b, "_dspark_generation_max_batch", 0)
    rows_per_request = getattr(wo_b, "_dspark_generation_rows_per_request", 0)
    torch.ops.trtllm.cute_dsl_dspark_fp8_bmm_quantize_rubin_out(
        grouped_o_fp8,
        o_a_proj,
        grouped_o_scale,
        o_a_scale,
        fp8_batched,
        packed_scale,
        True,
        max_batch,
        rows_per_request,
    )
    projected = _prequantized_fp8_projection((fp8_output, packed_scale), wo_b)
    return projected.view(batch, block, projected.shape[-1])


def dspark_attention_forward(
    x: torch.Tensor,
    main_x: torch.Tensor,
    start_pos: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    capacities: torch.Tensor,
    valid_len: torch.Tensor,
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
    qkv_proj: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    o_a_proj: Optional[torch.Tensor] = None,
    o_a_scale: Optional[torch.Tensor] = None,
    o_a_dequant: Optional[torch.Tensor] = None,
    use_fused_output_projection: Optional[bool] = None,
    use_fused_qkv_input_projection: bool = False,
    use_fused_q_input_projection: bool = False,
) -> torch.Tensor:
    """CUDA-graph-safe DSpark attention over managed context pages and a draft block.

    ``x`` is [batch, block, dim], ``main_x`` is [batch, 1, dim], and
    ``kv_cache`` is [pages, page_size, head_dim]. The [batch, max_pages]
    block table maps absolute token positions into that pool. ``start_pos``
    contains RoPE frames (logical token positions + 1); ``valid_len`` counts
    initialized context tokens. Zero capacities disable synthetic page access.
    """
    if window_size != 128 or rope_head_dim != 64:
        raise ValueError("Embedded DSpark attention requires a 128-token window and 64 RoPE dims")
    g, block, _ = x.shape
    rd = rope_head_dim
    # Per-request RoPE phases gathered from the fixed table (no host-int slicing).
    main_freqs = freqs_cis[start_pos].unsqueeze(1)  # [G, 1, rd//2]
    blk_pos = start_pos.unsqueeze(1) + 1 + torch.arange(block, device=x.device)  # [G, block]
    blk_freqs = freqs_cis[blk_pos]  # [G, block, rd//2]

    q_latent, block_kv_input, main_kv_input = _qkv_projections(
        x,
        main_x,
        wq_a=wq_a,
        wkv=wkv,
        q_norm_w=q_norm_w,
        qkv_proj=qkv_proj,
        use_fused_fp8_input=use_fused_qkv_input_projection,
    )

    # Query: low-rank + per-head RMS + RoPE.
    q = _q_projection(
        q_latent, q_norm_w, eps, wq_b, use_fused_q_input_projection, blk_freqs
    ).unflatten(-1, (n_heads, head_dim))
    q = _rmsnorm_rope_batched(
        q,
        None,
        eps,
        rd,
        blk_freqs,
        num_heads=n_heads,
        apply_weight=False,
    )

    if IS_CUTLASS_DSL_AVAILABLE and _get_dspark_arch_str() is not None and block in (5, 6):
        main_rope_freqs = torch.view_as_real(main_freqs).reshape(-1, rd // 2, 2).contiguous()
        inverse_rope_freqs = torch.view_as_real(blk_freqs).contiguous()
        cute_dsl_dspark_rmsnorm_rope_page_write(
            main_kv_input,
            kv_norm_w,
            main_rope_freqs,
            kv_cache,
            block_tables,
            start_pos,
            capacities,
            eps,
        )
        draft_block = cute_dsl_dspark_rmsnorm_rope_draft_block(
            block_kv_input, kv_norm_w, inverse_rope_freqs.reshape(-1, rd // 2, 2), eps
        )
        if use_fused_output_projection is None:
            use_fused_output_projection = (
                o_a_proj is not None
                and _can_use_fused_fp8_output_projection(wo_b, o_a_proj, n_groups, o_lora_rank)
            )
        if use_fused_output_projection:
            if o_a_proj is None or o_a_scale is None:
                raise ValueError("The fused DSpark FP8 output path requires o_a weights and scales")
            grouped_o_fp8, grouped_o_scale = torch.ops.trtllm.fused_dsv4_dspark_attention_fp8(
                q,
                draft_block,
                kv_cache,
                block_tables,
                start_pos,
                valid_len,
                capacities,
                attn_sink,
                inverse_rope_freqs,
                softmax_scale,
                n_groups,
            )
            return _fused_fp8_output_projection_from_quantized(
                grouped_o_fp8,
                grouped_o_scale,
                batch=g,
                block=block,
                wo_b=wo_b,
                n_groups=n_groups,
                o_lora_rank=o_lora_rank,
                o_a_proj=o_a_proj,
                o_a_scale=o_a_scale,
            )
        o = torch.ops.trtllm.fused_dsv4_dspark_attention(
            q,
            draft_block,
            kv_cache,
            block_tables,
            start_pos,
            valid_len,
            capacities,
            attn_sink,
            inverse_rope_freqs,
            softmax_scale,
        )
    else:
        main_kv = _rmsnorm_rope_batched(main_kv_input, kv_norm_w, eps, rd, main_freqs)
        draft_block = _rmsnorm_rope_batched(block_kv_input, kv_norm_w, eps, rd, blk_freqs)
        write_dspark_context(
            main_kv,
            start_pos[:, None],
            torch.ones_like(start_pos[:, None], dtype=torch.bool),
            kv_cache,
            block_tables,
            capacities,
        )

        # Gather only the retained context window; masked rows may have no pages.
        positions = start_pos[:, None] - window_size + torch.arange(window_size, device=x.device)
        valid = (positions >= (start_pos - valid_len).clamp_min(0)[:, None]) & (
            positions < capacities[:, None]
        )
        page_size = kv_cache.shape[1]
        columns = (positions // page_size).clamp(0, block_tables.shape[1] - 1)
        pages = block_tables.gather(1, columns).long()
        valid = valid & (pages >= 0)
        context = kv_cache[pages.clamp_min(0), positions % page_size]
        context = torch.where(valid[..., None], context, 0)
        kv = torch.cat((context, draft_block), dim=1)

        scores = torch.einsum("bshd,btd->bsht", q.float(), kv.float()) * softmax_scale
        mask = torch.cat((valid, torch.ones((g, block), device=x.device, dtype=torch.bool)), dim=1)
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        sink = attn_sink.float()[None, None, :, None].expand(g, block, -1, 1)
        probs = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
        o = torch.einsum("bsht,btd->bshd", probs, kv.float()).to(q.dtype)
        o = _rope_last_dims_batched(o, rd, blk_freqs, inverse=True)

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
    )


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
    confidence_threshold: float = 0.0,
    return_logits: bool = False,
) -> tuple:
    """Produce DSpark draft tokens for one block (functional-first, static length).

    Args:
        base_logits: ``[batch, block_size, vocab]`` from the backbone + lm_head.
        bonus_token_ids: ``[batch]`` the token preceding the first draft position.
        block_hidden: ``[batch, block_size, hidden]`` backbone hidden (feeds the
            confidence head, and the RNN-head variant).
        markov_head / confidence_head: the validated DSpark heads (may be None).
    Returns:
        draft_tokens: ``[batch, block_size]`` sampled tokens (full block; callers
            keep the tensor fixed-width for CUDA-graph safety).
        num_proposed: ``[batch]`` int32 — how many leading tokens survive the
            static confidence-threshold truncation (== block_size when no head /
            threshold<=0).
    """
    batch = base_logits.shape[0]
    # ``draft_logits`` are the per-position distributions the draft token is drawn
    # from (markov-corrected when a head is present, else the raw base logits).
    # Surfaced under ``return_logits`` for the §7.9 probabilistic-acceptance
    # (1-TV) measurement; the normal path ignores them.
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

    # Scaffolding: confidence-based dynamic drafting is NOT enabled in this PR.
    # The worker always calls with confidence_threshold=0.0, so the block below is
    # inert and num_proposed stays == block_size (the full block is proposed). The
    # returned num_proposed is intentionally not yet consumed by the speculative
    # scheduler/verifier; wiring it through is a follow-up (see PR description).
    num_proposed = torch.full(
        (batch,), int(block_size), dtype=torch.int32, device=base_logits.device
    )
    if confidence_head is not None and confidence_threshold > 0.0:
        # prev token at position k is [bonus, draft_0, ..., draft_{k-1}]
        prev_ids = torch.cat([bonus_token_ids.unsqueeze(1), draft_tokens[:, :-1]], dim=1)
        prev_emb = (
            markov_head.get_prev_embeddings(prev_ids)
            if (markov_head is not None and getattr(confidence_head, "with_markov", False))
            else None
        )
        conf_logits = (
            confidence_head(block_hidden, prev_embeddings=prev_emb)
            if prev_emb is not None
            else confidence_head(block_hidden)
        )
        # Per-request prefix truncation (batch handled row-wise to stay simple;
        # functional-first scope typically runs batch=1 for the draft).
        for b in range(batch):
            num_proposed[b] = confident_prefix_length(
                conf_logits[b : b + 1], block_size=block_size, threshold=confidence_threshold
            )
    if return_logits:
        return draft_tokens, num_proposed, draft_logits
    return draft_tokens, num_proposed


# ----------------------------------------------------------------------------
# Draft backbone (``mtp.*`` stages of DeepSeek-V4 blocks).
# ----------------------------------------------------------------------------

# Matches the draft namespace ``mtp.<stage>.<rest>`` in the V4-Pro-DSpark
# checkpoint. Each draft stage is a full DeepSeek-V4 block stored under this
# prefix; the main model's keys (``layers.*``, ``embed.weight``, ``head.weight``,
# top-level ``norm.weight`` / ``hc_head_*``) are loaded by the target model.
_DSPARK_MTP_RE = re.compile(r"^mtp\.(\d+)\.(.+)$")
_DSPARK_LINEAR_BACKEND_ENV = "TRTLLM_DSPARK_LINEAR_BACKEND"
# Opt-in: drop the drafter's own LM head once it is rebound to the target's (see
# MLADSparkForCausalLM.load_weights_from_target_model).
_DSPARK_RELEASE_DRAFT_LM_HEAD_ENV = "TLLM_DSPARK_RELEASE_DRAFT_LM_HEAD"


def _use_dspark_bf16_linear(mapping) -> bool:
    """Select BF16 for an explicit override or sharded attention projections."""
    backend = os.environ.get(_DSPARK_LINEAR_BACKEND_ENV, "fp8").lower()
    if backend not in ("fp8", "bf16"):
        raise ValueError(f"{_DSPARK_LINEAR_BACKEND_ENV} must be 'fp8' or 'bf16', got {backend!r}")
    return backend == "bf16" or (mapping.tp_size > 1 and not mapping.enable_attention_dp)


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


def _active_moe_load_balancer():
    """The engine-wide ``MoeLoadBalancer``, or None when EPLB is not active.

    Non-None exactly inside ``maybe_create_moe_load_balancer(...)`` when EPLB is
    really enabled for this engine (supported arch, ``moe_ep_size > 1``, no smart
    router, ``moe_load_balancer`` configured) -- i.e. exactly the condition under
    which ``MoE._init_load_balancer`` consumes ``model_config.moe_load_balancer``.
    Gating every DSpark EPLB check on it keeps the non-EPLB path untouched.
    """
    from ..modules.fused_moe.moe_load_balancer import get_moe_load_balancer

    return get_moe_load_balancer()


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
    if not assignments:
        # No custom placement: the auto-generated assignment covers every layer.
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


class DSv4DSparkBlock(DeepseekV4DecoderLayer):
    """One DSpark draft stage = a DeepSeek-V4 decoder block + DSpark extras.

    ``stage_id`` in ``[0, num_stages)``; only stage 0 owns the capture projection
    and only the last stage owns the draft heads, matching the ``mtp.*`` schema.
    """

    def __init__(
        self,
        model_config,
        layer_idx: int,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        *,
        stage_id: int,
        num_stages: int,
        num_capture_layers: int,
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
                quant_config=model_config.get_quant_config(),
                skip_create_weights_in_init=model_config.skip_create_weights_in_init,
                use_cute_dsl_blockscaling_mm=model_config.use_cute_dsl_blockscaling_mm,
            )
            self.main_norm = RMSNorm(
                hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
            )

        # Last stage: the block-draft output heads + mHC head + final norm.
        if self.has_heads:
            self.norm = RMSNorm(
                hidden_size=config.hidden_size, eps=config.rms_norm_eps, dtype=config.torch_dtype
            )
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
            )

    @property
    def has_capture(self) -> bool:
        return self.stage_id == 0

    @property
    def has_heads(self) -> bool:
        return self.stage_id == self.num_stages - 1


def _runtime_position_cap(model_config, pretrained_config, slack: int = 0) -> int:
    """Fallback RoPE table length: the served length, not the advertised one.

    Both drafter families build a position table, and both were sized from the
    checkpoint's max_position_embeddings. K3 advertises 1,048,576, which costs
    ~256 MiB per rank as complex64 -- built via full-size fp32 cos/sin, so
    ~768 MiB transient -- while the context cache is bounded by the runtime
    max_seq_len. Only the table length is affected; YaRN's correction range is
    computed from original_max_position_embeddings and does not move.

    Shrinking the table this way is also what made its bound matter: sized from
    max_position_embeddings it could not be indexed past, sized from
    model_config.max_seq_len it can. Hence _runtime_position_ceiling, which
    every drafter prefers over this value whenever a worker has published it.
    """
    runtime = getattr(model_config, "max_seq_len", None)
    return int(runtime or getattr(pretrained_config, "max_position_embeddings", 163840)) + slack


# NOTE on slack: this is a construction-time FALLBACK only, for direct
# construction in tests. Every drafter's real bound comes at runtime from
# dflash_position_ceiling (published as _runtime_position_ceiling), because the
# engine raises max_seq_len past model_config's value and never writes it back.
# DSv4 needs it too: not being driven by DFlashWorker keeps its ctx_len from
# being clamped to the engine's value, but its positions still come from the
# target's position_ids, which are bounded by exactly that value.


class DSv4DSparkDraftModel(nn.Module):
    """The ``n_mtp_layers``-stage DSpark draft stacked on a DeepSeek-V4 target.

    Shares ``embed_tokens`` / ``lm_head`` with the target model. ``forward_embed``
    builds the block input from the captured context; the per-stage backbone runs
    the 3 blocks; ``forward_head`` produces the block draft tokens + confidence.
    """

    def __init__(
        self,
        model_config,
        aux_stream_dict: Dict[AuxStreamType, torch.cuda.Stream],
        num_stages: Optional[int] = None,
        block_size: Optional[int] = None,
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
        draft_model_config = self._derive_draft_model_config(model_config, base, self.num_stages)
        self.mtp_layers = nn.ModuleList(
            [
                DSv4DSparkBlock(
                    draft_model_config,
                    base + s,
                    aux_stream_dict,
                    stage_id=s,
                    num_stages=self.num_stages,
                    num_capture_layers=self.num_capture_layers,
                )
                for s in range(self.num_stages)
            ]
        )
        # Shared with target; wired by the spec wrapper after construction.
        self.embed_tokens: Optional[nn.Module] = None
        self.lm_head: Optional[nn.Module] = None

        # Scalar attention params for the captured-context draft attention. These
        # are the dense (compress_ratio == 0) DSparkAttention constants — see the
        # reference ``inference/model.py`` ``Attention.__init__``. ``head_dim`` is
        # the MLA latent (MQA) dim; ``softmax_scale = head_dim ** -0.5``; the dense
        # draft disables YaRN and uses the base ``rope_theta``.
        self._attn_params = dict(
            n_heads=int(config.num_attention_heads),
            head_dim=int(
                getattr(config, "head_dim", config.kv_lora_rank + config.qk_rope_head_dim)
            ),
            rope_head_dim=int(config.qk_rope_head_dim),
            n_groups=int(config.o_groups),
            o_lora_rank=int(config.o_lora_rank),
            window_size=int(getattr(config, "window_size", 128)),
            eps=float(config.rms_norm_eps),
        )
        self._attn_params["softmax_scale"] = self._attn_params["head_dim"] ** -0.5
        self._rope_theta = float(getattr(config, "rope_theta", 10000.0))
        # Fixed-cap plain-RoPE table shared by the eager and CUDA-graph-safe
        # batched paths. It is built once per device and gathered/sliced by the
        # runtime decode positions, so the cache does not grow with sequence
        # length and the batched consuming op's shape remains static.
        # Fallback: _dspark_freqs_table prefers _runtime_position_ceiling.
        self._freqs_cap = _runtime_position_cap(model_config, config, self.block_size + 2)
        self._freqs_table_cache: Dict = {}
        self._context_wkv_fp8 = None
        self._use_bf16_linear = _use_dspark_bf16_linear(model_config.mapping)

    def post_load_weights(self, weights: Optional[Dict] = None) -> None:
        """Transform draft linears and bind the selected attention backend."""
        # DSparkForCausalLM.load_weights supplies the complete raw draft
        # checkpoint before the generic zero-argument post-load walk. Only that
        # explicit draft load owns these derived projections; a target-model
        # reload does not reload the separate draft model.
        if weights is None:
            return

        # The separately constructed draft config does not receive the target
        # model's SM107 CuTe block-scaling default. Select the same backend for
        # the draft attention linears before their one-time weight transform;
        # otherwise they materialize DeepGEMM int32 scales and cannot consume
        # the fused Rubin attention/projection layouts.
        if not self._use_bf16_linear and get_sm_version() == 107:
            for stage in self.mtp_layers:
                for module in stage.self_attn.modules():
                    if isinstance(module, Linear):
                        module.use_cute_dsl_blockscaling_mm = True

        attn_linear_ids = set()
        if self._use_bf16_linear:
            for stage in self.mtp_layers:
                for module in stage.self_attn.modules():
                    if isinstance(module, Linear):
                        attn_linear_ids.add(id(module))

        for module in self.modules():
            if isinstance(module, Linear) and id(module) not in attn_linear_ids:
                module.transform_weights()
        if self._use_bf16_linear:
            self._bind_bf16_attn_projections(weights)
        else:
            self._bind_attn_projections()

    @staticmethod
    def _block_dequant(
        weight_fp8: torch.Tensor, scale: torch.Tensor, block: int = 128
    ) -> torch.Tensor:
        """Dequantize a block-scaled FP8 checkpoint weight to BF16."""
        weight = weight_fp8.float()
        output_features, input_features = weight.shape
        scale = scale.float()
        scale = scale.repeat_interleave(block, 0)[:output_features]
        scale = scale.repeat_interleave(block, 1)[:, :input_features]
        return (weight * scale).to(torch.bfloat16)

    def _bind_bf16_attn_projections(self, weights: Dict) -> None:
        """Bind all five captured-context attention projections as BF16 tensors."""
        for stage_id, stage in enumerate(self.mtp_layers):
            prefix = f"mtp.{stage_id}.attn."
            device = stage.input_layernorm.weight.device

            def dequant(name: str) -> torch.Tensor:
                weight = weights[f"{prefix}{name}.weight"].to(device)
                scale = weights[f"{prefix}{name}.scale"].to(device)
                return self._block_dequant(weight, scale)

            stage._dspark_attn = dict(
                wq_a=dequant("wq_a"),
                q_norm_w=weights[f"{prefix}q_norm.weight"].to(device=device, dtype=torch.bfloat16),
                wq_b=dequant("wq_b"),
                wkv=dequant("wkv"),
                kv_norm_w=weights[f"{prefix}kv_norm.weight"].to(
                    device=device, dtype=torch.bfloat16
                ),
                wo_a=dequant("wo_a"),
                wo_b=dequant("wo_b"),
                attn_sink=weights[f"{prefix}attn_sink"].to(device=device, dtype=torch.float32),
                qkv_proj=None,
                o_a_proj=None,
                o_a_scale=None,
                o_a_dequant=None,
                use_fused_output_projection=False,
                use_fused_qkv_input_projection=False,
                use_fused_q_input_projection=False,
            )
        self._context_wkv_fp8 = None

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
            stage._dspark_attn = dict(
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
        # Generation consumes q_a+wkv, while context-window seeding needs only
        # the trailing wkv rows. Stack the three transformed WKV weights once so
        # CTX runs one N=(stages*head_dim) GEMM instead of three small-N GEMMs.
        # Scale layout conversion and the weight copy never enter serving.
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

    def configure_generation_autotuner(self, max_batch: int) -> None:
        """Give DSpark projection runners the worker's real generation capacity."""
        if self._use_bf16_linear:
            return
        if max_batch < 1:
            raise ValueError(f"DSpark max_batch must be positive, got {max_batch}")

        from ..custom_ops.dspark_attention_custom_op import (
            _get_dspark_generation_mxfp8_tuning_config,
        )

        projection_rows = (
            ("qkv_proj", self.block_size + 1),
            ("wq_b", self.block_size),
            ("wo_b", self.block_size),
        )
        for stage in self.mtp_layers:
            for name, rows_per_request in projection_rows:
                projection = stage._dspark_attn[name]
                projection._dspark_generation_tuning_config = (
                    _get_dspark_generation_mxfp8_tuning_config(
                        rows_per_request,
                        max_batch,
                    )
                )
                if name == "wo_b":
                    projection._dspark_generation_max_batch = max_batch
                    projection._dspark_generation_rows_per_request = rows_per_request

    def _dspark_freqs_table(self, device: torch.device) -> torch.Tensor:
        """Return the plain-RoPE table cached for ``(device, cap)``.

        Sized from the ceiling the worker publishes once it knows the runtime
        one, because that is what the decode positions actually reach: they come
        from the target's position_ids, and py_executor_creator raises the
        engine's max_seq_len past model_config's value without writing it back.
        ``_freqs_cap`` is the fallback for direct construction in tests, where no
        worker runs. MLADSparkForCausalLM reads the same attribute in
        ``_mla_freqs_cis``.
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
    def _derive_draft_model_config(cls, model_config, base: int, num_stages: int):
        """Return a draft-only ``model_config`` copy with draft-specific fixes.

        Applies (1) the ``compress_ratios`` draft slice, (2) the
        ``quant_config_dict`` MXFP4 extension for the draft layers' routed
        experts, and (3) default EPLB assignments for draft layers omitted from
        a target-only assignment file. A single shallow copy is made (and only
        when something needs to change) so the shared ``model_config`` and the
        target model are untouched.

        The draft MoE backend is **inherited** from the target's
        ``model_config.moe_backend`` (carried by the shallow copy) — not pinned —
        matching every other drafter (the MTP module reuses the V4 decoder layer,
        whose MoE is built with ``moe_backend=model_config.moe_backend``; separate
        Eagle3/DFlash drafts resolve it from their own config the same way). The
        draft ``mtp.*`` stages are full V4 blocks, so they share the target's
        MXFP4 ``n_routed_experts=384`` / ``n_group=8`` (= 48 experts/group) layout
        and therefore the same backend constraints: pick a backend that supports
        it (CUTLASS today, DeepGEMM megaMoE once available) on the target and the
        draft follows. Note the TRTLLM-Gen ``blockScaleMoe`` routing kernel asserts
        ``experts/group <= 32`` (warp size), so it is incompatible with this layout
        for both the target and the draft.
        """
        new_sa = cls._draft_sparse_config(model_config, base, num_stages)
        new_qcd = cls._draft_quant_config_dict(model_config, base, num_stages)
        new_qc = cls._draft_normalized_quant_config(model_config)
        new_mlb = cls._draft_moe_load_balancer_config(model_config, base, num_stages)
        if new_sa is None and new_qcd is None and new_qc is None and new_mlb is None:
            return model_config
        draft_cfg = copy.copy(model_config)
        # ModelConfig is a frozen dataclass; bypass the guard for these fields.
        if new_sa is not None:
            object.__setattr__(draft_cfg, "sparse_attention_config", new_sa)
        if new_qcd is not None:
            object.__setattr__(draft_cfg, "quant_config_dict", new_qcd)
        if new_qc is not None:
            object.__setattr__(draft_cfg, "quant_config", new_qc)
        if new_mlb is not None:
            object.__setattr__(draft_cfg, "moe_load_balancer", new_mlb)
        return draft_cfg

    @staticmethod
    def _draft_moe_load_balancer_config(model_config, base: int, num_stages: int):
        """EPLB config with deterministic defaults for omitted draft layers."""
        load_balancer = getattr(model_config, "moe_load_balancer", None)
        assignments = (
            getattr(load_balancer, "initial_global_assignments", None)
            if load_balancer is not None
            else None
        )
        if assignments is None or all(base + stage in assignments for stage in range(num_stages)):
            return None

        num_experts = model_config.pretrained_config.n_routed_experts
        ep_size = model_config.mapping.moe_ep_size
        local_slots = load_balancer.num_slots // ep_size
        default_assignments = [
            (ep_rank * num_experts // ep_size + local_slot) % num_experts
            for ep_rank in range(ep_size)
            for local_slot in range(local_slots)
        ]
        draft_assignments = dict(assignments)
        for stage in range(num_stages):
            draft_assignments.setdefault(base + stage, default_assignments)
        return load_balancer.model_copy(update={"initial_global_assignments": draft_assignments})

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
    def _draft_quant_config_dict(model_config, base: int, num_stages: int):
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

    def write_context_pages(
        self,
        main_hidden: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor,
        pools: tuple[torch.Tensor, ...],
        block_tables: torch.Tensor,
        capacities: torch.Tensor,
    ) -> None:
        """Project captured context and store only valid tokens in managed pages.

        Inputs have fixed [batch, tokens] leading dimensions. Positions are RoPE
        frames (logical token position + 1), including for chunked prefill.
        """
        if main_hidden.numel() == 0 or getattr(self.mtp_layers[0], "_dspark_attn", None) is None:
            return
        rd = int(self._attn_params["rope_head_dim"])
        eps = float(self._attn_params["eps"])
        safe_positions = torch.where(mask, positions, torch.zeros_like(positions))
        freqs = self._dspark_freqs_table(main_hidden.device)[safe_positions]
        stage0 = self.mtp_layers[0]
        main_x = stage0.main_norm(stage0.main_proj(main_hidden))
        head_dim = int(self._attn_params["head_dim"])
        projected_wkv = self._project_context_wkv(main_x)
        for s, (stage, pool) in enumerate(zip(self.mtp_layers, pools)):
            a = stage._dspark_attn
            kv = (
                projected_wkv[..., s, :]
                if projected_wkv is not None
                else (
                    a["qkv_proj"](main_x)[..., -head_dim:]
                    if a["qkv_proj"] is not None
                    else F.linear(main_x, a["wkv"])
                )
            )
            kv = _rmsnorm(kv, a["kv_norm_w"], eps)  # [G, M, head_dim]
            kv = _rope_last_dims_batched(kv, rd, freqs)  # [G, M, head_dim]
            write_dspark_context(kv, positions, mask, pool[:, 0, 0], block_tables, capacities)

    def forward_embed(
        self, main_hidden: torch.Tensor, bonus_token_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the draft block input and the cross-attention context.

        Args:
            main_hidden: ``[num_tokens, num_capture * hidden]`` captured context.
            bonus_token_ids: ``[num_tokens]`` last accepted token per request.
        Returns:
            x: hc-expanded block embeddings ``[num_tokens, block_size, hc_mult, hidden]``
            main_x: projected context ``[num_tokens, hidden]``
            draft_ids: block input token ids ``[num_tokens, block_size]`` (the callers
                reuse these as the per-position MoE routing ids, so we return them
                rather than rebuild).
        """
        stage0 = self.mtp_layers[0]
        main_x = stage0.main_norm(stage0.main_proj(main_hidden))
        draft_ids = build_draft_input_ids(
            bonus_token_ids, block_size=self.block_size, noise_token_id=self.noise_token_id
        )
        x = self.embed_tokens(draft_ids)
        x = x.unsqueeze(-2).repeat(1, 1, self.hc_mult, 1)
        return x, main_x, draft_ids

    def _forward_stage(
        self,
        stage: "DSv4DSparkBlock",
        h: torch.Tensor,
        main_x: torch.Tensor,
        start_pos: torch.Tensor,
        freqs_cis: torch.Tensor,
        moe_input_ids: torch.Tensor,
        kv_cache: torch.Tensor,
        block_tables: torch.Tensor,
        capacities: torch.Tensor,
        valid_len: torch.Tensor,
        all_rank_num_tokens: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """One DSpark stage = reference ``Block.forward`` with captured-context attn.

        ``h`` is the mHC residual stream ``[T, block, hc_mult, hidden]``. The mHC
        ``pre_mapping``/``post_mapping`` preserve the leading ``[T, block]`` dims;
        the captured-context attention and MoE run on the collapsed token axis.
        Mirrors the reference (unfused) mHC boundaries exactly:
        ``hc_pre → attn_norm → DSparkAttention → hc_post`` then
        ``hc_pre → ffn_norm → MoE → hc_post``.

        ``kv_cache`` is this stage's managed [pages, page_size, head_dim] pool.
        Page tables and per-request lengths address captured context directly.
        """
        T, block, _, hidden = h.shape

        # --- attention sub-block (captured-context, not paged-KV MLA) ---
        residual = h
        post_mix, comb_mix, layer_input = stage.hc_attn.pre_mapping(residual)
        layer_input = stage.input_layernorm(layer_input)  # [T, block, hidden]
        attn = dspark_attention_forward(
            layer_input,
            main_x,
            start_pos,
            kv_cache,
            block_tables,
            capacities,
            valid_len,
            freqs_cis=freqs_cis,
            **stage._dspark_attn,
            **self._attn_params,
        )
        if stage.enable_fused_hc:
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
        moe_out = stage.mlp(
            layer_input.reshape(num_tokens, hidden),
            input_ids=moe_input_ids,
            all_rank_num_tokens=moe_all_rank_num_tokens,
            final_all_reduce_params=AllReduceParams(enable_allreduce=moe_enable_allreduce),
            do_finalize=True,
        ).reshape(T, block, hidden)
        h = stage.hc_ffn.post_mapping(
            x=moe_out, residual=residual, post_layer_mix=post_mix, comb_res_mix=comb_mix
        )
        return h

    def forward(
        self,
        main_hidden: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        start_pos: torch.Tensor,
        *,
        kv_pages: tuple[torch.Tensor, ...],
        block_tables: torch.Tensor,
        capacities: torch.Tensor,
        valid_len: torch.Tensor,
        temperature: float = 0.0,
        confidence_threshold: float = 0.0,
        return_logits: bool = False,
        all_rank_num_tokens: Optional[List[int]] = None,
    ) -> tuple:
        """Draft all generation requests against manager-owned context pages.

        ``main_hidden`` is [batch, num_capture * hidden], ``bonus_token_ids``
        and ``start_pos`` are [batch]. Each stage updates its pool in
        ``kv_pages`` through the shared [batch, max_pages] block table.
        ``valid_len`` counts initialized context tokens; ``capacities`` is
        zero for synthetic rows. Returns draft tokens and proposal lengths,
        optionally including the per-position logits.
        """
        if getattr(self.mtp_layers[0], "_dspark_attn", None) is None:
            raise RuntimeError(
                "DSpark attention projections are not bound; call post_load_weights() after loading."
            )
        x, main_x, draft_ids = self.forward_embed(main_hidden, bonus_token_ids)
        main_x = main_x.unsqueeze(1)  # [G, 1, hidden] for the MQA K/V projection
        freqs_cis = self._dspark_freqs_table(x.device)
        moe_input_ids = draft_ids.reshape(-1)

        h = x
        for s, stage in enumerate(self.mtp_layers):
            h = self._forward_stage(
                stage,
                h,
                main_x,
                start_pos,
                freqs_cis,
                moe_input_ids,
                kv_pages[s][:, 0, 0],
                block_tables,
                capacities,
                valid_len,
                all_rank_num_tokens=all_rank_num_tokens,
            )

        return self.forward_head(
            h,
            bonus_token_ids,
            temperature=temperature,
            confidence_threshold=confidence_threshold,
            return_logits=return_logits,
        )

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
        confidence_threshold: float = 0.0,
        return_logits: bool = False,
    ) -> tuple:
        """Block-draft head: hc_head + norm + lm_head -> markov refine + confidence.

        ``block_hidden`` is the last stage's mHC residual ``[*, block, hc_mult, hidden]``.
        Returns (draft_tokens [*, block], num_proposed [*]); with ``return_logits``
        also returns the per-position draft logits [*, block, vocab] (§7.9 1-TV).
        """
        last = self.mtp_layers[-1]
        h = last.hc_head(block_hidden)
        h = last.norm(h)
        base_logits = self.lm_head(h)
        return dspark_propose(
            base_logits,
            bonus_token_ids=bonus_token_ids,
            block_hidden=h,
            markov_head=last.markov_head,
            confidence_head=last.confidence_head,
            block_size=self.block_size,
            temperature=temperature,
            confidence_threshold=confidence_threshold,
            return_logits=return_logits,
        )


class DSv4DSparkForCausalLM(nn.Module):
    """One-engine draft wrapper for DSpark (mirrors ``DFlashForCausalLM``).

    Wraps :class:`DSv4DSparkDraftModel` (the ``n_mtp_layers``-stage ``mtp.*`` backbone)
    for the single-engine external-drafter flow: created by ``get_draft_model``,
    appended to the target's epilogue, and driven by ``DSv4DSparkWorker``.

    ``embed_tokens`` / ``lm_head`` are shared with the target model
    (:meth:`load_weights_from_target_model`). The draft weights live in the SAME
    checkpoint under ``mtp.*``; :meth:`load_weights` remaps them
    (``remap_dspark_draft_keys``), loads via ``DeepseekV4WeightLoader``, runs the
    selected post-load transforms, and binds the captured-context path to the
    selected attention projection backend.
    """

    def __init__(self, draft_config, aux_stream_dict=None, num_stages=None, block_size=None):
        super().__init__()
        self.dspark_model = DSv4DSparkDraftModel(
            draft_config,
            aux_stream_dict,
            num_stages=num_stages,
            block_size=block_size,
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

    def forward(self, main_hidden, bonus_token_ids, start_pos, **kwargs):
        return self.dspark_model.forward(main_hidden, bonus_token_ids, start_pos, **kwargs)

    def run_moe_lockstep_noop(self, all_rank_num_tokens, device):
        """Empty-batch MoE barrier lockstep (delegates to the draft model)."""
        return self.dspark_model.run_moe_lockstep_noop(all_rank_num_tokens, device)

    def configure_generation_autotuner(self, max_batch):
        """Delegate generation autotuner capacity to the DSpark model."""
        self.dspark_model.configure_generation_autotuner(max_batch)

    def write_context_pages(self, main_hidden, positions, mask, pools, block_tables, capacities):
        """Project captured context directly into the managed draft pools."""
        return self.dspark_model.write_context_pages(
            main_hidden, positions, mask, pools, block_tables, capacities
        )

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        """Load the ``mtp.*`` draft weights from the (full) checkpoint dict.

        ``weight_mapper`` is accepted for interface parity with the draft-weight
        loader but unused: DSpark does its own ``mtp.{s}.* -> mtp_layers.{s}.*``
        remap (``remap_dspark_draft_keys``) onto the shared V4 weight loader.
        """
        remapped = remap_dspark_draft_keys(weights, num_stages=self.num_stages)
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


# ----------------------------------------------------------------------------
# MLA-shaped standalone drafter backbone (Inferact/Kimi-K3-DSpark).
#
# A weight container, not a servable model: ``DFlashForCausalLM`` builds this
# through the registry only to own the drafter's modules, then runs its own
# hand-written block decode over them (see ``MLADSparkForCausalLM``). Nothing
# here registers with the attention backend or the KV cache manager, so the
# layers deliberately have no working ``forward``.
#
# Not a ``DeepseekV3`` reuse: that model carries MoE branches, a fused
# ``qkv_a_proj`` switch, quantization and KV-manager registration, none of
# which this bf16 five-layer drafter has.
# ----------------------------------------------------------------------------


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_find_correction_dim(
    num_rotations: float, dim: int, base: float, max_position_embeddings: int
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _yarn_find_correction_range(
    low_rot: float, high_rot: float, dim: int, base: float, max_position_embeddings: int
) -> tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(minimum: float, maximum: float, dim: int) -> torch.Tensor:
    if minimum == maximum:
        maximum += 0.001  # Prevent singularity.
    linear_func = (torch.arange(dim, dtype=torch.float32) - minimum) / (maximum - minimum)
    return torch.clamp(linear_func, 0, 1)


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

    Transcribed from HF ``DeepseekV3YarnRotaryEmbedding``: the drafters are
    distilled under HF/vLLM numerics, so the table is built here rather than
    routed through ``RopeParams`` (whose MLA convention carries the fused
    kernel's ``duplicate_data`` / GPT-J packing).

    Returns ``(cos, sin)``, both ``[max_position_embeddings, dim]`` fp32, with
    the frequency half duplicated so ``rotate_half`` applies.
    """
    freq_extra = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freq_inter = 1.0 / (
        scaling_factor * base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    low, high = _yarn_find_correction_range(
        beta_fast, beta_slow, dim, base, original_max_position_embeddings
    )
    inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(low, high, dim // 2)
    inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask

    t = torch.arange(max_position_embeddings, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    # HF divides the two mscales; both published drafters set them equal, so
    # this is 1.0 there. Kept general because the checkpoint declares both.
    scale = _yarn_get_mscale(scaling_factor, mscale) / _yarn_get_mscale(
        scaling_factor, mscale_all_dim
    )
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * scale).to(device), (emb.sin() * scale).to(device)


def build_dspark_mla_yarn_freqs_cis(*, device: str = "cuda", **kwargs) -> torch.Tensor:
    """The same YaRN table as :func:`build_dspark_mla_yarn_rope`, adjacent-pair.

    Returns ``[max_position_embeddings, dim // 2]`` complex64: the convention the
    fused ``cute_dsl_dspark_rmsnorm_rope`` kernel consumes, where the last dim of
    the rotated slice is read as (re, im) pairs.

    HF DeepSeek instead de-interleaves and then rotates halves. The two produce
    the *same values in a different order*: with even/odd the pair members,
    HF writes ``even*cos - odd*sin`` to lane i and ``odd*cos + even*sin`` to lane
    i + dim/2, while this one writes them to lanes 2i and 2i+1. That permutation
    of the rope slice cancels inside ``q_rope . k_rope``, so the drafter is free
    to use either -- but every producer of a rope slice must use the SAME one.
    Mixing them changes the scores silently and only shows up as lower AL.

    ``mscale`` rides in the modulus rather than the phase, exactly as the
    cos/sin builder folds it into the table.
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


_LN2 = math.log(2.0)
# flashinfer sizes its own scratch from this; the MLA decode path is the only
# consumer here and 256 MiB is what the DFlash TRTLLM buffers already reserve.
_MLA_DECODE_WORKSPACE_BYTES = 256 * 1024 * 1024
_DSPARK_MLA_MAX_SPLIT_KV_ENV = "TLLM_DSPARK_MLA_MAX_SPLIT_KV"
_DSPARK_MLA_SPLIT_PLAN_ENV = "TLLM_DSPARK_MLA_SPLIT_PLAN"
# Fixed cost of one split-KV piece, in KV tiles, in the per-request split plan
# of the cute-dsl block decode (launch_mla_split_kv_plan): fitted on sweeps over
# long contexts and small batches of equal and mixed lengths, for 64 heads folded
# two tokens per M tile; other head counts start from it. An FP8 KV tile is half
# the bytes of a BF16 one, so the same fixed cost is twice the tiles.
_MLA_SPLIT_PLAN_PIECE_COST_TILES = 30
_MLA_SPLIT_PLAN_PIECE_COST_TILES_FP8 = 60


def _dspark_mla_max_split_kv() -> int:
    """``TLLM_DSPARK_MLA_MAX_SPLIT_KV``: cap on the cute-dsl drafter attention's split_kv.

    0 or unset keeps the kernel's occupancy-derived split, which is sized for a
    target model's long KV. The drafter attends only the tokens decoded on this
    worker, so at large batches its split mostly writes and reduces partial
    outputs: a cap of 1 shortens the backbone at large batch sizes. Small batches keep
    the split either way (see
    ``CuteDSLNVMlaDecodeBlackwellRunner._SPLIT_CAP_MIN_BATCH``). The split only
    moves FP32 rounding, so draft tokens can differ in near-ties.
    """
    value = os.environ.get(_DSPARK_MLA_MAX_SPLIT_KV_ENV, "").strip()
    try:
        cap = int(value) if value else 0
    except ValueError:
        cap = -1
    if cap < 0:
        raise ValueError(
            f"{_DSPARK_MLA_MAX_SPLIT_KV_ENV} must be a non-negative integer (0 = no cap), "
            f"got {value!r}"
        )
    return cap


def _dspark_mla_split_plan_enabled() -> bool:
    """``TLLM_DSPARK_MLA_SPLIT_PLAN=1``: plan the cute-dsl drafter attention's split-KV per request.

    Unset keeps the kernel's uniform split, sized from the batch alone. The
    plan is launched once per step from the step's KV lengths and gives each
    request as many of the split slots as its KV length is worth, for a drafter
    that attends a long context (the unified draft cache) over a batch of mixed
    lengths. A request's result depends on its split only through the order of
    its FP32 partial sums, so draft tokens can differ in near-ties.
    """
    return os.environ.get(_DSPARK_MLA_SPLIT_PLAN_ENV, "0") == "1"


class _MLABlockFixup(NamedTuple):
    """Layer-invariant state for the MLA block-decode fixup.

    The block's own latents are written into the pool at ``ctx_len + j`` first.
    Those slots belong to this request -- the draft KV manager adds
    ``max(draft_len, max_total_draft_tokens)`` tokens to every generation
    request each step (resource_manager.py:1060) -- and the accepted tokens
    overwrite them next step, so the write is transient rather than a claim on
    the cache. It is what the GQA drafter's TRTLLM backend already does
    (modeling_dflash.py append_paged_kv_cache).

    With ``seq_lens = ctx_len + block_size`` the kernel's in-block causality
    then leaves query j seeing block keys 0..j, so all that is left to fix up is
    the block's strict upper triangle -- ``blk_kv`` itself, already in hand. The
    earlier form kept the pool read-only and paid for it twice: a gather of the
    hidden context tail, and a 15-key rather than 8-key fixup.

    Every field depends only on ctx_len, the page table and the block geometry,
    so it is built once per forward rather than once per layer.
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
    """
    if (sm := get_sm_version()) not in (100, 103, 107):
        return f"requires SM100, SM103 or SM107, got SM{sm}"
    try:
        import cutlass  # noqa: F401

        from ..custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner  # noqa: F401
    except ImportError as error:
        return f"the cute-dsl kernels are not importable: {error}"
    return None


def _build_mla_block_fixup(ctx_len, page_tables, block_size, page_size) -> _MLABlockFixup:
    """Where the block's latents go, and the upper-triangle mask, for all layers."""
    device = ctx_len.device
    pos = ctx_len.view(-1, 1) + torch.arange(block_size, device=device)
    idx = torch.arange(block_size, device=device)
    seq_lens = (ctx_len + block_size).to(torch.int32)
    return _MLABlockFixup(
        pages=page_tables.gather(1, pos // page_size),
        offsets=pos % page_size,
        valid=(idx.view(1, block_size) > idx.view(block_size, 1)).view(
            1, block_size, 1, block_size
        ),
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

    DSpark is DFlash plus three things, and only these three are common to both
    backbone shapes: the vanilla Markov intra-block logit bias, the
    ``shift_label`` slot convention (block slot j predicts draft token j+1, so
    slot 0 holds the anchor) and the confidence head. The block decode itself
    has nothing in common between the shapes, which is why this is a mixin and
    not a base class.

    Confidence-scheduled verification is not implemented yet: ``confidence_proj``
    is loaded but unused, and drafting always proposes the full K tokens.
    """

    def _init_dspark_heads(self, cfg) -> None:
        # Defaults on, unlike the DFlash base: the shift_label slot layout is
        # part of what DSpark *is*, and both published drafters set
        # block_size == max_draft_len, where the DFlash layout (slots 1..K)
        # runs one slot past the block and reads the next request's anchor.
        # An explicit false still selects the legacy layout.
        shift_label = resolve_dspark_head_config(cfg, "shift_label")
        self._dspark_shift_label = True if shift_label is None else bool(shift_label)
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
        self.confidence_proj_weight = None  # loaded, unused (follow-up MR)
        self.confidence_proj_bias = None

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
        if self._dspark_use_confidence_head:
            logger.warning(
                "DSpark drafter declares use_confidence_head; "
                "confidence-scheduled verification is not implemented yet "
                "(confidence_proj weights are loaded but unused, drafting "
                "always proposes the full K tokens)."
            )

    @property
    def has_markov_head(self) -> bool:
        return self._dspark_markov_rank > 0 and self.markov_w1 is not None

    def apply_markov_chain_logits(
        self,
        base_logits: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        argmax_fn=None,
        vocab_slice: Optional[slice] = None,
    ) -> torch.Tensor:
        """Apply the vanilla-Markov intra-block bias to block logits.

        No-op (returns ``base_logits`` unchanged) when the checkpoint ships no
        Markov head. See :func:`dspark_markov_chain` for the semantics; when
        ``base_logits`` is a TP vocab shard the caller must pass this rank's
        ``vocab_slice`` (to shard the markov_w2 rows identically) and an
        ``argmax_fn`` returning full-vocab token ids -- ``DFlashWorker`` handles
        both.
        """
        if not self.has_markov_head:
            return base_logits
        markov_w2 = self.markov_w2 if vocab_slice is None else self.markov_w2[vocab_slice]
        return dspark_markov_chain_logits(
            base_logits, first_prev_tokens, self.markov_w1, markov_w2, argmax_fn=argmax_fn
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
            self.confidence_proj_weight = dspark_weights["confidence_proj.weight"].to("cuda")
        if "confidence_proj.bias" in dspark_weights:
            self.confidence_proj_bias = dspark_weights["confidence_proj.bias"].to("cuda")
        return weights, dspark_weights


class GQADSparkForCausalLM(_DSparkHeadMixin, DFlashForCausalLM):
    """DSpark drafter on a GQA-shaped backbone, from a standalone checkpoint.

    Adds the DSpark head set (see :class:`_DSparkHeadMixin`) on top of the
    DFlash block decode.

    Named for the attention shape, not for a model: the backbone is whatever
    the drafter config resolves to through the model registry, and the
    inherited block decode works for every GQA family the DFlash drafters
    already cover (qwen3, llama, gpt_oss, ...). A per-model subclass would be
    empty. The GQA precondition is inherited, not introduced here -- see
    ``DFlashForCausalLM._validate_gqa_shape``. The MLA-backboned drafter is the
    sibling :class:`MLADSparkForCausalLM`, not a subclass of this.

    Reference: arXiv 2607.05147; deepseek-ai/DeepSpec.
    """

    # TRTLLM, matching what the shipped K3 configs already pin
    # (examples/kimi_k3/eval_extra_llm_options_dspark{,_nvfp4}.yaml); VANILLA
    # additionally needs the optional flash-attn package. AUTO degrades to
    # VANILLA off SM100/SM103.
    #
    # This also moves the drafter's context KV into the manager's paged pool,
    # and that is the point, not a side effect: dflash.py:592 keys `use_paged`
    # off the backend name, and this class leaves _paged_ctx_cache False, so
    # VANILLA is the only way to get the arena that is dense in max_seq_len and
    # that free_gpu_memory_fraction never bounds.
    _default_attention_backend = "TRTLLM"

    def __init__(self, draft_config, *, dflash_attention_backend: str = "AUTO"):
        super().__init__(draft_config, dflash_attention_backend=dflash_attention_backend)
        self._init_dspark_heads(draft_config.pretrained_config)

    def load_weights(self, weights: Dict, weight_mapper=None, **kwargs):
        """Take the DSpark head weights, then hand the rest to DFlash."""
        weights, _ = self._take_dspark_head_weights(weights)
        return super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)


class MLADSparkForCausalLM(_DSparkHeadMixin, DFlashForCausalLM):
    """DSpark drafter on an MLA-shaped backbone, from a standalone checkpoint.

    The sibling ``modeling_dspark``'s GQA class could not be: DFlash's block
    decode splits a fused ``qkv_proj`` by (num_heads, num_kv_heads, head_dim)
    and fuses per-head K/V across layers, and MLA has neither. What it keeps is
    the DFlash *contract* -- dual-source KV (context from the projected target
    hidden, block from the draft hidden), non-causal block attention, one
    precomputed context cache -- and the DSpark head set on top.

    The cache stores one ``kv_lora_rank + qk_rope_head_dim`` latent per token
    per layer and no V, which is the point: 5 x 576 x 2B = 5760 B/token/rank
    against the GQA drafter's 20480 under attention-DP, where KV heads are
    unsharded.

    ``spec_config.attention_backend`` selects among this class's own three
    block-decode implementations, not among the shared DFlash worker op sets:

    ``CUTEDSL``  one cute-dsl pass with ``kv_bounds``, no fixup
                 (``_cute_dsl_block_decode``). Paged only. What ``AUTO`` picks
                 on a build that can run it.
    ``TRTLLM``   flashinfer's trtllm-gen absorbed-MLA paged decode plus the
                 upper-triangle fixup (``_mla_paged_attention``).
    ``VANILLA``  the eager torch reference. It is also what the other two
                 degrade to on the unpaged arena, where there are no page
                 tables to hand a kernel.

    ``context_kv_dtype="fp8"`` stores the latents as FP8 E4M3 at a unit
    per-tensor scale (``to_draft_fp8``), 2880 instead of 5760 B/token/rank, and
    the CUTEDSL decode then reads them with an FP8 query through the FP8 MLA
    decode; the other two backends read BF16 only.

    Reference: arXiv 2607.05147; deepseek-ai/DeepSpec.
    """

    # Attention is _mla_paged_attention, so neither worker OP SET applies and
    # neither backend's shape checks bind -- the absorbed shape (64 heads : 1 KV
    # head, head_dim 576) would fail both. The backend NAME still selects, via
    # _mla_block_decode_variant below.
    _uses_worker_attention_backend = False
    # CUTEDSL by default: 35.7% off the drafter region (947.50 -> 608.95
    # us/iteration) at no cost in acceptance or accuracy, measured on both
    # aggregated and disaggregated gsm8k. It does not degrade to another backend: this drafter
    # needs a 288 GB Blackwell part to hold the target at all, so a build
    # without the cute-dsl kernel cannot run the model either, and raising in
    # __init__ names the reason instead of hiding it behind a slower path.
    _default_attention_backend = "CUTEDSL"
    _supported_attention_backends = ("VANILLA", "TRTLLM", "CUTEDSL")

    # The whole point of the MLA drafter: its context KV comes out of the
    # manager's pool (5760 B/token/rank) instead of an arena dense in
    # max_seq_len that free_gpu_memory_fraction never bounds. Independent of the
    # backend field, which is why either value of it works here.
    _paged_ctx_cache = True

    def __init__(
        self,
        draft_config,
        *,
        dflash_attention_backend: str = "AUTO",
        context_kv_only: bool = False,
        context_kv_dtype: str = "auto",
    ):
        if context_kv_dtype not in ("auto", "fp8"):
            raise ValueError(f"context_kv_dtype must be 'auto' or 'fp8', got {context_kv_dtype!r}")
        cfg = draft_config.pretrained_config
        # Pin the backbone instead of relying on the model_type-derived name
        # (the Laguna precedent in modeling_dflash.py): the checkpoint labels
        # itself "K3DSparkModel", which is registered nowhere.
        cfg.architectures = ["K3DsparkForCausalLM"]
        super().__init__(draft_config, dflash_attention_backend=dflash_attention_backend)
        self._init_dspark_heads(cfg)
        self.context_kv_only = context_kv_only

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
        # (device, table length) -> table; see _mla_freqs_cis.
        self._mla_freqs_cache: Dict = {}
        self._mla_fp8_scales = None
        self._cute_dsl_checked_shape = None
        self._mla_max_split_kv = _dspark_mla_max_split_kv()
        self._mla_split_plan_enabled = _dspark_mla_split_plan_enabled()
        # (fixup, fp8, plan) of the last _mla_split_kv_plan.
        self._mla_split_plan = None
        # HF DeepSeek folds YaRN's attention scaling into the softmax scale:
        # softmax_scale = mscale^2 / sqrt(qk_nope + qk_rope). NOT 1/sqrt(576) --
        # the absorbed product reproduces the 192-dim un-absorbed score.
        mscale = _yarn_get_mscale(rope["scaling_factor"], rope["mscale_all_dim"])
        self.softmax_scale = (mscale * mscale) / math.sqrt(
            self.qk_nope_head_dim + self.qk_rope_head_dim
        )
        # Raise here rather than five layers into the first draft step, and name
        # the reason. Reached for an explicit CUTEDSL and for the AUTO default
        # alike -- neither degrades.
        if self.dflash_attention_backend == "CUTEDSL" and not context_kv_only:
            reason = cute_dsl_mla_decode_unavailability_reason()
            if reason is not None:
                raise ValueError(
                    f"attention_backend='CUTEDSL' was requested but the cute-dsl "
                    f"MLA decode is unavailable: {reason}."
                )
        # The pool's dtype is what the decode keys on; this flag is what sizes
        # the pool (KvCacheCreator) and what rejects a backend that reads BF16.
        self.context_kv_fp8 = context_kv_dtype == "fp8"
        if (
            self.context_kv_fp8
            and not context_kv_only
            and self.dflash_attention_backend != "CUTEDSL"
        ):
            raise ValueError(
                "speculative_config.context_kv_dtype='fp8' is read by the CUTEDSL block decode "
                f"only, but attention_backend resolved to {self.dflash_attention_backend!r}."
            )
        if self.context_kv_fp8 and not context_kv_only and self._mla_max_split_kv:
            raise ValueError(
                f"{_DSPARK_MLA_MAX_SPLIT_KV_ENV} caps the split of the BF16 decode; the FP8 "
                "decode has no such cap, so unset it with speculative_config.context_kv_dtype='fp8'."
            )
        if context_kv_only:
            self._keep_context_kv_modules()

    def _keep_context_kv_modules(self) -> None:
        """Drop every module the context KV build does not read.

        A disaggregated context server only stores the drafter's context KV:
        the target hidden states through ``fc`` / ``hidden_norm``, then each
        layer's ``kv_a_proj_with_mqa`` and ``kv_a_layernorm`` plus RoPE
        (``precompute_context_kv``). The embedding, the query / output
        projections, the MLPs, the LM head and the DSpark heads are never read
        there. Construction runs under meta init, so dropped modules never
        allocate device memory.
        """
        backbone = self.draft_model_full.model
        backbone.embed_tokens = None
        backbone.norm = None
        for layer in backbone.layers:
            layer.mlp = None
            layer.input_layernorm = None
            layer.post_attention_layernorm = None
            for name in ("q_a_proj", "q_a_layernorm", "q_b_proj", "kv_b_proj", "o_proj"):
                setattr(layer.self_attn, name, None)
        self.draft_model_full.lm_head = None
        self.lm_head = None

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

    @staticmethod
    @lru_cache(maxsize=1)
    def _mla_decode_op():
        """flashinfer's absorbed-MLA paged decode, or None when unavailable.

        Loaded lazily so a build without flashinfer still runs the eager path.
        """
        try:
            import flashinfer

            return flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla
        except (ImportError, AttributeError):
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
        return "trtllm_gen" if self._mla_decode_op() is not None else "eager"

    def _mla_decode_workspace(self, device, min_bytes: int = 0):
        want = max(_MLA_DECODE_WORKSPACE_BYTES, int(min_bytes))
        if self._mla_workspace is None or self._mla_workspace.numel() < want:
            self._mla_workspace = torch.zeros(want, dtype=torch.uint8, device=device)
        return self._mla_workspace

    def _mla_fp8_decode_scales(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        """The FP8 decode's device scales, the target FP8 MLA's at unit q / kv scales.

        ``bmm1 = softmax_scale * dq_q * dq_kv`` and ``bmm2 = dq_kv`` (mlaKernels.cu),
        with both dequant scales ``DRAFT_FP8_KV_SCALE``. Built on first use, which
        the eager warmup reaches before any graph capture.
        """
        if self._mla_fp8_scales is None or self._mla_fp8_scales[0].device != device:
            dq = DRAFT_FP8_KV_SCALE
            self._mla_fp8_scales = (
                torch.full((1,), self.softmax_scale * dq * dq, dtype=torch.float32, device=device),
                torch.full((1,), dq, dtype=torch.float32, device=device),
            )
        return self._mla_fp8_scales

    def _assert_cute_dsl_can_implement(
        self, batch, block_size, page_size, dtype, out_dtype=None
    ) -> None:
        """Reject a shape the kernel cannot serve, here, naming the reason.

        Without this the rejection is silent until it is not: ``get_valid_tactics``
        returns [] (cute_dsl_custom_ops.py:8508), the AutoTuner falls back to its
        -1 sentinel, and ``forward`` compiles an unvalidated config -- so a draft
        pool with ``tokens_per_block=256`` (``128 % 256 != 0``,
        mla_decode_fp16.py:3798) surfaces as a CUTLASS error out of the fifth
        drafter layer rather than as the configuration problem it is.

        Page size is the only operand here that is not fixed by the checkpoint,
        and it comes from the draft KV pool, so this cannot move to __init__.
        ``dtype`` is the kernel input dtype and ``out_dtype`` the dtype of the
        output the decode allocates (the query's); by default an FP8 input
        writes BF16 and the others write their own dtype.
        """
        key = (batch, block_size, page_size, dtype, out_dtype)
        if self._cute_dsl_checked_shape == key:
            return
        import cutlass

        from ..custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

        fp8 = dtype == torch.float8_e4m3fn
        if out_dtype is None:
            out_dtype = torch.bfloat16 if fp8 else dtype
        in_dtype = (
            cutlass.Float8E4M3FN
            if fp8
            else cutlass.Float16
            if dtype == torch.float16
            else cutlass.BFloat16
        )
        out_dtype = cutlass.Float16 if out_dtype == torch.float16 else cutlass.BFloat16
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
            out_dtype,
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
            if fp8:
                hint = (
                    "The FP8 decode (speculative_config.context_kv_dtype='fp8') writes BF16, so "
                    "it needs a BF16 drafter, and kv_cache_config.tokens_per_block a divisor of "
                    "128 other than 1."
                )
            else:
                hint = (
                    "Use attention_backend='TRTLLM', or set kv_cache_config.tokens_per_block "
                    "to a divisor of 128 other than 1."
                )
            raise ValueError(
                f"attention_backend='CUTEDSL' cannot serve this shape: batch={batch}, "
                f"block_size={block_size}, page_size={page_size}, "
                f"num_heads={self._num_heads}, dtype={dtype}. {hint}"
            )
        self._cute_dsl_checked_shape = key

    def _mla_split_kv_plan(self, fixup, block_size, fp8) -> Optional[torch.Tensor]:
        """Per-request split-KV counts for the block decode of ``fixup``'s step.

        The decode kernel's grid holds the uniform split of its tactic, sized
        from the batch alone; the plan lets each request use as many of those
        slots as its KV length is worth (cute_dsl_mla.launch_mla_split_kv_plan,
        the target MLA decode's planner, at this decode's piece cost). Every
        layer of a step decodes the same lengths, so the first layer launches
        the plan and the others reuse it; a new fixup -- the next step, or a
        CUDA graph capture -- plans again. None (the uniform split) for a
        batch beyond the planner's request capacity.
        """
        cached = self._mla_split_plan
        if cached is not None and cached[0] is fixup and cached[1] == fp8:
            return cached[2]
        from ..attention_backend.fmha.cute_dsl_mla import (
            _SPLIT_PLAN_MAX_REQUESTS,
            launch_mla_split_kv_plan,
        )
        from ..custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

        seq_lens = fixup.seq_lens_i32
        batch = seq_lens.shape[0]
        plan = None
        if batch <= _SPLIT_PLAN_MAX_REQUESTS:
            rows, wave_clusters = CuteDSLNVMlaDecodeBlackwellRunner.get_split_plan_geometry(
                self._num_heads, block_size
            )
            plan = torch.empty(batch, dtype=torch.int32, device=seq_lens.device)
            launch_mla_split_kv_plan(
                seq_lens,
                plan,
                num_requests=batch,
                rows_per_request=rows,
                wave_clusters=wave_clusters,
                piece_cost=(
                    _MLA_SPLIT_PLAN_PIECE_COST_TILES_FP8
                    if fp8
                    else _MLA_SPLIT_PLAN_PIECE_COST_TILES
                ),
            )
        self._mla_split_plan = (fixup, fp8, plan)
        return plan

    def _cute_dsl_block_decode(self, query, layer_cache, fixup, block_size):
        """One cute-dsl MLA decode over context AND block, no fixup.

        The trtllm-gen path has to split the work: its q_len semantics are
        causal, so query i cannot see block positions j > i, and the strict
        upper triangle is recovered eagerly afterwards and merged by LSE. The
        cute-dsl kernel takes ``kv_bounds`` -- a per-query-token KV length that
        REPLACES the implicit causal bound (mla_decode_fp16.py:400-407) -- so
        filling it with ctx_len + block_size makes every block position visible
        to every other in one pass and deletes the fixup outright.

        No fallback: what the kernel cannot serve raises. Build-level
        availability is checked at construction through
        ``cute_dsl_mla_decode_unavailability_reason``; the shape depends on the
        draft pool's page size, which is not known until here, so it is checked
        on the first call.

        An FP8 pool (``context_kv_dtype="fp8"``) is read by the FP8 decode with
        the query quantized the same way (``to_draft_fp8``); the output stays in
        the query's dtype.

        With ``TLLM_DSPARK_MLA_SPLIT_PLAN=1`` each request splits its KV as the
        step's plan says (``_mla_split_kv_plan``), which the kernel clamps to
        the tactic's split; the output stays the uniform launch's up to the
        order of the FP32 partial sums.
        """
        import cutlass

        from ..custom_ops.cute_dsl_custom_ops import CuteDSLNVMlaDecodeBlackwellRunner

        batch, _, num_heads, _ = query.shape
        device = query.device
        pool = layer_cache[:, 0, 0]  # [pages, page_size, head_dim]
        page_size = pool.shape[1]
        d_latent = self.kv_lora_rank
        fp8 = pool.dtype == torch.float8_e4m3fn
        self._assert_cute_dsl_can_implement(
            batch, block_size, page_size, pool.dtype if fp8 else query.dtype, query.dtype
        )

        # stride[1] == 1 is the kernel's only layout demand (mla_decode_fp16.py:465-470);
        # a 576-wide row sliced at 512 keeps that on both halves, so no copy.
        # detach(): cute.runtime.from_dlpack refuses a tensor that requires grad
        # ("Can't export tensors that require gradient"). Production runs under
        # inference_mode so nothing here carries grad, but the in-place pool
        # write above pulls the pool into the autograd graph whenever a caller
        # does not -- a unit test, for one. Views, so no copy.
        kernel_query = to_draft_fp8(query.detach()) if fp8 else query.detach()
        q_latent = kernel_query[..., :d_latent].permute(2, 3, 1, 0)
        q_rope = kernel_query[..., d_latent:].permute(2, 3, 1, 0)
        c_latent = pool.detach()[..., :d_latent].permute(1, 2, 0)
        c_rope = pool.detach()[..., d_latent:].permute(1, 2, 0)

        out = torch.empty(batch, block_size, num_heads, d_latent, dtype=query.dtype, device=device)
        workspace_numel = CuteDSLNVMlaDecodeBlackwellRunner.get_max_padded_workspace_size(
            num_heads, block_size, d_latent, batch, cutlass.Float32
        )
        workspace = self._mla_decode_workspace(device, workspace_numel)
        if fp8:
            decode = torch.ops.trtllm.cute_dsl_mla_decode_fp8_blackwell
            softmax_scale, output_scale = self._mla_fp8_decode_scales(device)
            decode_kwargs = {}
        else:
            decode = torch.ops.trtllm.cute_dsl_mla_decode_fp16_blackwell
            softmax_scale, output_scale = self.softmax_scale, 1.0
            decode_kwargs = {"max_split_kv": self._mla_max_split_kv}
        plan = (
            self._mla_split_kv_plan(fixup, block_size, fp8)
            if self._mla_split_plan_enabled
            else None
        )
        decode(
            q_latent,
            q_rope,
            c_latent,
            c_rope,
            # .t() WITHOUT .contiguous(): the kernel wants (max_blocks, B) with
            # dim 0 as the leading (stride-1) dimension. contiguous() would make
            # it row-major, i.e. stride (B, 1), and the kernel rejects it with
            # "Expected strides[leading_dim] == 1, but got B" for every B > 1
            # (B=1 passes by coincidence). The transposed
            # view of a row-major (B, max_blocks) already has stride (1, max_blocks).
            fixup.page_tables_i32.t(),
            fixup.seq_lens_i32,
            out.permute(2, 3, 1, 0),
            workspace,
            num_heads,
            block_size,
            page_size,
            softmax_scale,
            output_scale,
            batch,
            None,
            # Every block token sees the whole block, not just its causal prefix.
            fixup.kv_bounds_i32,
            plan,
            **decode_kwargs,
        )
        return out

    @staticmethod
    def _write_block_latents(blk_kv, layer_cache, fixup) -> None:
        """The block's own latents into the pool at ``fixup.pages`` / ``fixup.offsets``."""
        pool = layer_cache[:, 0, 0]  # [pages, page_size, head_dim]
        pages, offsets = fixup.pages.reshape(-1), fixup.offsets.reshape(-1)
        blk_rows = blk_kv.reshape(-1, blk_kv.shape[-1])
        fused_store = spec_tail_fusion_enabled() and blk_kv.is_contiguous()
        if pool.dtype == torch.float8_e4m3fn and not fused_store:
            # Stored like the context latents; byte views because index_put
            # support for FP8 varies across builds.
            pool, blk_rows = pool.view(torch.uint8), to_draft_fp8(blk_rows).view(torch.uint8)
        if fused_store:
            scatter_rows_to_pool(blk_kv.view(-1, blk_kv.shape[-1]), pool, pages, offsets)
        else:
            pool[pages, offsets] = blk_rows

    def _block_kv_to_pool(
        self,
        attn,
        blk_latent_rows,
        hs_normed,
        batch,
        block_size,
        blk_freqs,
        layer_cache,
        fixup,
        variant,
    ):
        """The kv path of one drafter layer: block latents -> RMSNorm/RoPE -> pool.

        ``blk_latent_rows`` are the kv columns of the fused q_a / kv_a GEMM, or
        None to run kv_a here. Returns ``blk_kv``, or None when the cute_dsl
        variant stored it straight into the pool (that decode reads the block
        back from the pool only).
        """
        if blk_latent_rows is None:
            blk_latent_rows = attn.kv_a_proj_with_mqa(hs_normed)
        blk_latent = blk_latent_rows.view(batch, block_size, -1)
        if (
            variant == "cute_dsl"
            and _split_qkv_direct_pool_write()
            and _rmsnorm_rope_pool_write(
                blk_latent,
                attn.kv_a_layernorm.weight,
                attn.kv_a_layernorm.variance_epsilon,
                self.qk_rope_head_dim,
                blk_freqs,
                layer_cache,
                fixup,
                self.kv_lora_rank,
            )
        ):
            return None
        blk_kv = _rmsnorm_rope_batched(
            blk_latent,
            attn.kv_a_layernorm.weight,
            attn.kv_a_layernorm.variance_epsilon,
            self.qk_rope_head_dim,
            blk_freqs,
            norm_dim=self.kv_lora_rank,
        )
        self._write_block_latents(blk_kv, layer_cache, fixup)
        return blk_kv

    def _split_qkv_stream(self, device) -> Optional[torch.cuda.Stream]:
        """The aux stream of the q / kv split, created outside graph capture (None
        until then, which keeps that step on one stream)."""
        stream = getattr(self, "_kv_path_stream", None)
        if stream is None and not torch.cuda.is_current_stream_capturing():
            stream = self._kv_path_stream = torch.cuda.Stream(device=device)
            self._kv_path_events = (torch.cuda.Event(), torch.cuda.Event())
        return stream

    def _mla_paged_attention(
        self, query, blk_kv, layer_cache, fixup, block_size, max_kv_len, block_written=False
    ):
        """Absorbed-MLA block attention: paged kernel + a block-local fixup.

        The kernel is causal across the query block and takes no mask (measured,
        not assumed: it matches a causal reference to 1.6e-4 against 1.5e-2 for
        full visibility). Its LSE is base 2 (also measured: exact against
        ``log2(sum exp)``, 1.84 off against the natural log).

        The block's own latents go into the pool first, at ``ctx_len + j`` --
        slots the draft KV manager already reserves for this request each step
        (see _MLABlockFixup). With ``seq_lens = ctx_len + block_size`` the kernel
        then covers context AND block, and in-block causality leaves only the
        block's strict upper triangle: 8 keys, no context-tail gather. Those are
        attended eagerly against ``blk_kv``, already in hand, and merged by
        log-sum-exp.

        Writing into the pool is safe because dflash.py bounds the advertised
        context at ``allocated - block_size``; without that the first block
        position lands on the first unallocated page, whose table entry was
        clamped to physical block 0 -- another request's.

        Returns the latent-space output ``[B, block, heads, kv_lora_rank]``.
        ``block_written``: the caller already stored the block (the q / kv split);
        ``blk_kv`` may then be None on the cute_dsl variant.
        """
        decode = self._mla_decode_op()
        batch, _, num_heads, _ = query.shape
        device = query.device

        # --- the block's own latents into the pool, then one causal pass ---
        # Must precede BOTH decode paths: each reads the block back out of the
        # pool, so writing it afterwards would attend uninitialised slots.
        if not block_written:
            self._write_block_latents(blk_kv, layer_cache, fixup)

        if self._mla_block_decode_variant(paged=True) == "cute_dsl":
            return self._cute_dsl_block_decode(query, layer_cache, fixup, block_size)
        if layer_cache.dtype == torch.float8_e4m3fn:
            raise NotImplementedError("An FP8 MLA DSpark context needs the CUTEDSL decode.")
        out_lower = torch.empty(
            batch, block_size, num_heads, self.kv_lora_rank, dtype=query.dtype, device=device
        )
        lse_lower = torch.empty(batch * block_size, num_heads, dtype=torch.float32, device=device)
        decode(
            query,
            layer_cache[:, 0],  # [pages, 1, page, head_dim]
            self._mla_decode_workspace(device),
            self.qk_nope_head_dim,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            fixup.page_tables_i32,
            fixup.seq_lens_i32,
            max_kv_len,
            0,
            out_lower,
            self.softmax_scale,
            1.0,
            None,
            None,
            None,
            backend="trtllm-gen",
            is_var_seq=True,
            uses_shared_paged_kv_idx=True,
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
        # The weight pair collapses: w_u / (w_l + w_u) == sigmoid(lse_u - lse_l),
        # so the merge is one sigmoid and one lerp instead of a peak subtraction,
        # two exps and a division -- and it needs no explicit max for stability.
        # The last query has an empty triangle, hence lse_upper -inf, sigmoid 0,
        # pure kernel output.
        lse_l = lse_lower.view(batch, block_size, num_heads).float() * _LN2
        weight_upper = torch.sigmoid(lse_upper - lse_l).unsqueeze(-1)
        merged = torch.lerp(out_lower.float(), out_upper.float(), weight_upper)
        return merged.to(query.dtype)

    def _mla_freqs_cis(self, device):
        """Adjacent-pair YaRN table, cached per ``(device, length)``. See
        build_dspark_mla_yarn_freqs_cis.

        Sized from the ceiling the worker publishes once it knows the runtime
        one (_runtime_position_ceiling, set in DFlashWorker._lazy_init_ctx_buffers
        before any forward), because that is the value ctx_len is clamped to and
        it is strictly above model_config.max_seq_len whenever spec decoding is
        on. The config-derived cap is the fallback for direct construction in
        tests, where no worker runs.

        The ceiling is read on every call, and the table follows it. The worker
        publishes a new one whenever the draft KV cache manager is replaced: KV
        cache estimation runs against a probe whose max_seq_len is only what the
        probe pool holds, and a context server's estimation warmup already
        builds this table from a prompt batch. A table kept from that pass
        would be indexed past its end by the first prompt longer than the
        probe, and the out-of-range gather is a device-side assertion rather
        than an exception. The tables built earlier stay cached: a captured
        graph may still read one.
        """
        rope = dict(self._mla_rope_params)
        runtime_cap = getattr(self, "_runtime_position_ceiling", None)
        if runtime_cap is not None:
            # Outright, not max(): the published ceiling is already
            # min(runtime, max_position_embeddings) + lookahead, so it is
            # both sufficient and the only thing that keeps the table small
            # when max_seq_len is unset and the config cap is the
            # checkpoint's advertised 1,048,576.
            rope["max_positions"] = int(runtime_cap)
        key = (str(device), rope["max_positions"])
        table = self._mla_freqs_cache.get(key)
        if table is None:
            table = build_dspark_mla_yarn_freqs_cis(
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
            self._mla_freqs_cache[key] = table
        return table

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
        # query, V un-absorbs the attention output. Block decode only.
        nh = attn0.num_heads_tp
        for a in layers_attn if not self.context_kv_only else ():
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
        # attention stay numerically consistent -- which is the point here, not
        # speed (this runs per request, not per decode step).
        freqs = self._mla_freqs_cis(latent.device)[positions.view(-1).long()]
        out = torch.empty_like(latent)
        for layer_idx in range(num_layers):
            # 3D throughout: the eager fallback's rotary indexes [G, s, rd].
            out[:, layer_idx] = _rmsnorm_rope_batched(
                latent[:, layer_idx].unsqueeze(0).contiguous(),
                self._kv_a_norm_stacked[layer_idx],
                self._kv_a_norm_eps,
                self.qk_rope_head_dim,
                freqs.unsqueeze(0),
                norm_dim=self.kv_lora_rank,
            ).squeeze(0)
        return out.unsqueeze(2).contiguous(), None

    def precompute_context_kv_layer_major(self, projected_hidden, positions):
        """``precompute_context_kv``'s latents laid out ``[L, N, head_dim]``.

        Same GEMM, same frequency gather and the same fused RMSNorm+RoPE kernel
        per layer, but the kernel reads its layer's slice of the GEMM output in
        place and writes straight into a layer-major buffer, so no per-layer
        staging copies run. Returns None when the fused kernel is unavailable
        (the caller then uses ``precompute_context_kv``).
        """
        from ..custom_ops.dspark_rmsnorm_rope_custom_op import (
            _compile_fused_dspark_rmsnorm_rope,
            is_fused_dspark_rmsnorm_rope_supported,
        )

        if not (IS_CUTLASS_DSL_AVAILABLE and is_sm_100f()):
            return None
        if self._fused_kv_weight is None:
            self._build_fused_kv_buffers()
        n = projected_hidden.shape[0]
        num_layers = self._num_attn_layers
        weight_dtype = self._fused_kv_weight.dtype
        if projected_hidden.dtype != weight_dtype:
            projected_hidden = projected_hidden.to(weight_dtype)
        latent = F.linear(projected_hidden, self._fused_kv_weight).view(
            n, num_layers, self._head_dim
        )
        freqs = self._mla_freqs_cis(latent.device)[positions.view(-1).long()]
        freqs_real = torch.view_as_real(freqs).reshape(-1, freqs.shape[-1], 2)
        if not is_fused_dspark_rmsnorm_rope_supported(
            latent[:, 0],
            self._kv_a_norm_stacked[0],
            freqs_real,
            1,
            self.qk_rope_head_dim,
            self.kv_lora_rank,
        ):
            return None
        # latent[:, layer_idx] is a strided view (row stride num_layers * head_dim),
        # so the kernel is compiled for a runtime row stride.
        compiled = _compile_fused_dspark_rmsnorm_rope(
            self._head_dim,
            self.qk_rope_head_dim,
            1,
            self._kv_a_norm_eps,
            True,
            True,
            False,
            self.kv_lora_rank,
            strided_rows=True,
        )
        out = torch.empty((num_layers, n, self._head_dim), dtype=latent.dtype, device=latent.device)
        for layer_idx in range(num_layers):
            compiled(
                latent[:, layer_idx], self._kv_a_norm_stacked[layer_idx], freqs_real, out[layer_idx]
            )
        return out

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
        block_fixup: Optional["_MLABlockFixup"] = None,
    ):
        """Eager absorbed-MLA block decode over the drafter's latent cache.

        Args mirror the base: ``ctx_k_cache`` is
        ``[pool_slots, L, max_ctx+block_size, 1, kv_cache_head_dim]`` and
        ``ctx_v_cache`` is unused (``None``). ``block_fixup`` optionally
        supplies the kernel-path fixup operands already built by the worker.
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
        if paged and ctx_kv_cache[0].dtype == torch.float8_e4m3fn and variant != "cute_dsl":
            raise NotImplementedError(
                f"An FP8 MLA DSpark context needs the CUTEDSL paged decode; got {variant!r}."
            )
        # Context pages for this batch, resolved once: rows are batch positions
        # when bound to the manager's per-request block table and slots on the
        # private arena, which is exactly what ctx_cache_batch_idx already is.
        # A caller-built fixup already carries what the kernels read.
        page_tables = (
            None
            if not paged or (use_kernel and block_fixup is not None)
            else ctx_page_table.index_select(0, slots).long()
        )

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
        elif block_fixup is not None:
            fixup = block_fixup
        else:
            fixup = _build_mla_block_fixup(
                num_ctx_per_req[:batch], page_tables, block_size, page_size
            )
        logger.info_once(
            "MLA DSpark block decode: "
            + {
                "trtllm_gen": "trtllm-gen paged kernel, block in pool + upper-triangle fixup",
                "cute_dsl": "one cute-dsl pass over context and block, no fixup",
                "eager": f"eager (backend={self.dflash_attention_backend!r}, "
                f"paged={page_tables is not None}, "
                f"flashinfer={self._mla_decode_op() is not None})",
            }[variant],
            key="mla_dspark_block_decode_variant",
        )
        # Eager path only: dense key mask over the gathered context.
        if not use_kernel:
            ctx_valid = torch.arange(capacity, device=device).unsqueeze(0) < num_ctx_per_req[
                :batch
            ].view(-1, 1)
            key_valid = torch.cat(
                [ctx_valid, torch.ones(batch, block_size, dtype=torch.bool, device=device)], dim=1
            )
        hidden_states = noise_embedding
        residual = None
        # With the fused all-reduce, o_proj and down_proj return their
        # un-reduced partials and each reduction is fused with the residual add
        # and the following RMSNorm (post_attention_layernorm, the next layer's
        # input_layernorm, or the final norm).
        fused_ar = self._draft_fused_all_reduce()
        partial = None
        for layer_idx, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            hs_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            if residual is None:
                residual = hidden_states.clone()
                hs_normed = layer.input_layernorm(hs_flat)
            elif partial is not None:
                res_flat = residual.reshape(-1, residual.shape[-1])
                hs_normed, res_flat = self._fused_ar_residual_norm(
                    fused_ar, partial, res_flat, layer.input_layernorm
                )
                residual = res_flat.reshape(batch, block_size, -1)
            else:
                res_flat = residual.reshape(-1, residual.shape[-1])
                hs_normed, res_flat = layer.input_layernorm(hs_flat, res_flat)
                residual = res_flat.reshape(batch, block_size, -1)

            fused_a = self._draft_fused_a_proj(layer_idx) if fused_ar is not None else None
            if fused_a is not None:
                # q_a and kv_a read the same normed input: one GEMM, split after.
                # Both halves are consumed as row-strided views (q_a_layernorm
                # and the fused RMSNorm+RoPE read strided rows), so no copies.
                q_kv_a = fused_a(hs_normed)
                q_a = q_kv_a[:, : attn.q_lora_rank]
                blk_latent_rows = q_kv_a[:, attn.q_lora_rank :]
            else:
                q_a = None
                blk_latent_rows = None
            # TLLM_DSPARK_MLA_SPLIT_QKV_STREAMS: the kv path beside the q path, on two
            # streams where multi-stream is on (CUDA graph warmup and capture).
            # Everything the kv path reads exists before the fork and everything it
            # writes is read after the join; the next layer's fork orders the aux
            # stream after this layer's main-stream work. Only the cute_dsl decode
            # over a BF16 pool takes the split; other variants and pools keep the
            # sequential path.
            split_qkv = (
                variant == "cute_dsl"
                and ctx_kv_cache[layer_idx].dtype == torch.bfloat16
                and _split_qkv_streams_on()
            )
            aux_stream = (
                self._split_qkv_stream(device)
                if split_qkv and _split_qkv_use_aux_stream() and do_multi_stream()
                else None
            )
            if aux_stream is not None:
                kv_start, kv_done = self._kv_path_events
                kv_start.record()
                with torch.cuda.stream(aux_stream):
                    kv_start.wait()
                    blk_kv = self._block_kv_to_pool(
                        attn,
                        blk_latent_rows,
                        hs_normed,
                        batch,
                        block_size,
                        blk_freqs,
                        ctx_kv_cache[layer_idx],
                        fixup,
                        variant,
                    )
                    kv_done.record()
            if q_a is None:
                q_a = attn.q_a_proj(hs_normed)
            q = attn.q_b_proj(attn.q_a_layernorm(q_a))
            q = q.view(batch, block_size, num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim)
            # The 576-wide query is assembled in one buffer rather than
            # cat([absorbed, rope]): q's rope half is a 64-slice of a 192-wide
            # row, so that cat had a non-contiguous input and PyTorch dropped
            # off CatArrayBatchedCopy_alignedK_contig onto the generic kernel --
            # 17.3 us vs 1.6 us per launch, five launches per iteration
            # (measured). Mirrors fused_q in modules/mla.py
            # forward_absorption_generation.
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

            if aux_stream is not None:
                kv_done.wait()
                if blk_kv is not None and not torch.cuda.is_current_stream_capturing():
                    # Allocated on the aux stream, read here: keep its memory from the
                    # aux stream's next allocations until this stream is done with it.
                    blk_kv.record_stream(torch.cuda.current_stream())
            elif split_qkv:
                blk_kv = self._block_kv_to_pool(
                    attn,
                    blk_latent_rows,
                    hs_normed,
                    batch,
                    block_size,
                    blk_freqs,
                    ctx_kv_cache[layer_idx],
                    fixup,
                    variant,
                )
            else:
                # The block's own latent comes from the draft hidden; the context's
                # from the projected target hidden (precompute_context_kv). That
                # dual-source split is the DFlash contract, not an MLA detail.
                if blk_latent_rows is None:
                    blk_latent_rows = attn.kv_a_proj_with_mqa(hs_normed)
                blk_latent = blk_latent_rows.view(batch, block_size, -1)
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
                    block_written=split_qkv,
                )
            else:
                if page_tables is None:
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
            if spec_tail_fusion_enabled():
                # Same batched GEMM as the einsum, written straight into the
                # [tokens, heads, v] rows o_proj reads, so no reshape copy.
                attn_out = torch.empty(
                    (batch * block_size, num_heads, self.v_head_dim),
                    dtype=ctx_out.dtype,
                    device=ctx_out.device,
                )
                torch.ops.trtllm.bmm_out(
                    ctx_out.reshape(batch * block_size, num_heads, -1).transpose(0, 1),
                    attn._v_b_proj.to(ctx_out.dtype).transpose(1, 2),
                    attn_out.transpose(0, 1),
                )
            else:
                attn_out = torch.einsum("bshc,hvc->bshv", ctx_out, attn._v_b_proj.to(ctx_out.dtype))

            res_flat = residual.reshape(-1, residual.shape[-1])
            if fused_ar is not None:
                no_reduce = AllReduceParams(enable_allreduce=False)
                hidden_out = attn.o_proj(
                    attn_out.reshape(batch * block_size, -1), all_reduce_params=no_reduce
                )
                hidden_out, res_flat = self._fused_ar_residual_norm(
                    fused_ar, hidden_out, res_flat, layer.post_attention_layernorm
                )
                partial = layer.mlp(hidden_out, final_all_reduce_params=no_reduce)
                hidden_states = partial
            else:
                hidden_out = attn.o_proj(attn_out.reshape(batch * block_size, -1))
                hidden_out, res_flat = layer.post_attention_layernorm(hidden_out, res_flat)
                hidden_out = layer.mlp(hidden_out)
                hidden_states = hidden_out.reshape(batch, block_size, -1)
            residual = res_flat.reshape(batch, block_size, -1)

        if partial is not None:
            hidden_states_out, _ = self._fused_ar_residual_norm(
                fused_ar, partial, residual.reshape(-1, residual.shape[-1]), self.model.norm
            )
            return hidden_states_out
        hidden_states_out, _ = self.model.norm(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            residual.reshape(-1, residual.shape[-1]),
        )
        return hidden_states_out

    def _draft_fused_all_reduce(self):
        """The all-reduce the block decode fuses with residual + RMSNorm, or None.

        Enabled by ``TLLM_DSPARK_DRAFT_FUSION=1`` for a TP-sharded drafter
        whose o_proj reduces over MNNVL (the fusion the MNNVL all-reduce
        implements).
        """
        if not draft_fusion_enabled():
            return None
        layers = self.model.layers
        all_reduce = getattr(layers[0].self_attn.o_proj, "all_reduce", None) if layers else None
        if all_reduce is None or all_reduce.mnnvl_allreduce is None:
            return None
        return all_reduce

    def _draft_fused_a_proj(self, layer_idx: int):
        """One ``Linear`` computing ``[q_a_proj; kv_a_proj_with_mqa]`` of a layer.

        Both replicated projections read the same normed input, so one GEMM
        replaces two. The separate modules' weights become row views of the
        fused weight, so no memory is added. None when either module is
        quantized or biased.
        """
        cache = self.__dict__.setdefault("_fused_a_projs", {})
        if layer_idx in cache:
            return cache[layer_idx]
        attn = self.model.layers[layer_idx].self_attn
        q_a, kv_a = attn.q_a_proj, attn.kv_a_proj_with_mqa
        fused = None
        if (
            not q_a.has_any_quant
            and not kv_a.has_any_quant
            and q_a.bias is None
            and kv_a.bias is None
            and q_a.weight.dtype == kv_a.weight.dtype
            and not torch.cuda.is_current_stream_capturing()
        ):
            weight = torch.cat([q_a.weight.data, kv_a.weight.data], dim=0).contiguous()
            fused = Linear(
                q_a.in_features,
                weight.shape[0],
                bias=False,
                dtype=weight.dtype,
            ).to(weight.device)
            fused.weight.data = weight
            q_a.weight.data = weight[: q_a.out_features]
            kv_a.weight.data = weight[q_a.out_features :]
        cache[layer_idx] = fused
        return fused

    @staticmethod
    def _fused_ar_residual_norm(all_reduce, partial, residual, norm):
        """``norm(all_reduce(partial) + residual)`` and the new residual, in one kernel."""
        return all_reduce(
            partial,
            all_reduce_params=AllReduceParams(
                fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                residual=residual,
                norm_weight=norm.weight,
                eps=norm.variance_epsilon,
            ),
        )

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
        renames = {
            "context_proj.weight": "fc.weight",
            "context_norm.weight": "hidden_norm.weight",
            "final_norm.weight": "norm.weight",
        }
        if self.context_kv_only:
            # Only the tensors _keep_context_kv_modules left a home for.
            weights = {renames.get(k, k): v for k, v in weights.items()}
            weights = {
                k: v
                for k, v in weights.items()
                if k in self.WRAPPER_OWNED_WEIGHTS
                or ".self_attn.kv_a_proj_with_mqa." in k
                or ".self_attn.kv_a_layernorm." in k
            }
            return super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)
        weights, _ = self._take_dspark_head_weights(weights)
        weights = {renames.get(k, k): v for k, v in weights.items()}
        return super().load_weights(weights, weight_mapper=weight_mapper, **kwargs)

    def load_weights_from_target_model(self, target_model: torch.nn.Module) -> None:
        """Share only ``lm_head``; the drafter has its own trained embedding.

        Inferact/Kimi-K3-DSpark ships ``embed_tokens`` whose values differ from
        the target's, so adopting the target's would feed the block decode
        embeddings it was not distilled against -- silently, at some acceptance
        cost. The GQA drafters ship no embedding and keep the base behavior.
        A context-KV-only drafter has no LM head.

        The drafter's own LM head, built at construction, is orphaned by the
        two assignments below but stays referenced by
        ``draft_model_full.epilogue`` (a plain list), so its weight is never
        freed: 2.19 GiB per GPU for K3 under attention DP. The checkpoint has
        no ``lm_head``, so those bytes are never loaded, and nothing reads
        them. With ``TLLM_DSPARK_RELEASE_DRAFT_LM_HEAD=1`` that last reference
        is dropped here, before the KV cache is sized.
        """
        if self.context_kv_only:
            return
        release = os.environ.get(_DSPARK_RELEASE_DRAFT_LM_HEAD_ENV, "0") == "1"
        own_head = self.draft_model_full.lm_head if release else None
        self.draft_model_full.lm_head = target_model.lm_head
        self.lm_head = target_model.lm_head
        if own_head is None or own_head is target_model.lm_head:
            return
        live = {id(p) for p in self.draft_model_full.parameters()}
        if any(id(p) in live for p in own_head.parameters()):
            # Tied to a live parameter (e.g. tie_word_embeddings): there is nothing to free.
            logger.info("DSpark: the drafter's lm_head weight is shared; nothing released")
            return
        epilogue = getattr(self.draft_model_full, "epilogue", None)
        if isinstance(epilogue, list):
            # In place, via a comprehension, so no loop variable keeps the old head alive.
            epilogue[:] = [target_model.lm_head if m is own_head else m for m in epilogue]
        num_bytes = sum(p.numel() * p.element_size() for p in own_head.parameters())
        own_ref = weakref.ref(own_head)
        del own_head
        gc.collect()
        if own_ref() is None:
            logger.info(f"DSpark: released the drafter's unused lm_head ({num_bytes} B)")
        else:
            logger.warning(
                f"DSpark: the drafter's unused lm_head is still referenced; {num_bytes} B not freed"
            )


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
    context_kv_only = model_config.spec_config.context_kv_only
    context_kv_dtype = getattr(model_config.spec_config, "context_kv_dtype", "auto")
    for name, is_set in (
        ("context_kv_only", context_kv_only),
        ("context_kv_dtype", context_kv_dtype != "auto"),
    ):
        if is_set and (
            draft_is_embedded_in_target(model_config) or not is_mla(draft_config.pretrained_config)
        ):
            raise ValueError(
                f"speculative_config.{name} is implemented for standalone MLA DSpark drafters only."
            )
    if draft_is_embedded_in_target(model_config):
        num_stages = count_dspark_stages(model_config.spec_config.speculative_model)
        validate_dspark_eplb_layer_base(model_config, draft_config)
        return DSv4DSparkForCausalLM(
            draft_config,
            getattr(model, "aux_stream_dict", None),
            num_stages=num_stages,
            block_size=model_config.spec_config.block_size,
        )

    # Dispatch on the attention shape, not on model_type: the block decode is
    # what differs between the two wrappers, and everything below it
    # (``DFlashForCausalLM.__init__``) already resolves the backbone through the
    # model registry, so keying on model_type a second time would force a new
    # entry for every GQA family that already works.
    if not is_mla(draft_config.pretrained_config):
        return GQADSparkForCausalLM(
            draft_config, dflash_attention_backend=model_config.spec_config.attention_backend
        )
    return MLADSparkForCausalLM(
        draft_config,
        dflash_attention_backend=model_config.spec_config.attention_backend,
        context_kv_only=context_kv_only,
        context_kv_dtype=context_kv_dtype,
    )


__all__ = [
    # Embedded (DeepSeek-V4-Pro) flavour.
    "DSv4DSparkBlock",
    "DSv4DSparkDraftModel",
    "DSv4DSparkForCausalLM",
    # Standalone flavour.
    "GQADSparkForCausalLM",
    "MLADSparkForCausalLM",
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
    "precompute_dspark_freqs_cis",
    "apply_dspark_rotary",
    "apply_dspark_rotary_batched",
    "dspark_attention_forward",
    # Block draft I/O.
    "build_draft_input_ids",
    "dspark_propose",
]
