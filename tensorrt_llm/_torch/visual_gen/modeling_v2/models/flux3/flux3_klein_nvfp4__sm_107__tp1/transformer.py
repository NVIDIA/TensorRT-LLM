# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FLUX.3-klein NVFP4 / sm_107 / tp1 denoiser (`Flux3KleinTransformer`).

The package is BFL's flux-3-image-klein, ``variants/nvfp4``: a flow-map joint image/text DiT
(hidden 3072, 24 heads of 128, MLP 9216) with five per-mode blocks for each of ``image``,
``image_cond`` (references) and text, then 28 joint single blocks over
``image | image_cond | text``.

This target computes what the built-in (V1) ``Flux3Transformer2DModel`` computes on an SM107
GPU for that package with VANILLA attention: the same arithmetic on the same operands, with the
same packing, scales, dtypes, layouts and order. Where it launches other kernels than V1 (the
fused gate_up GEMM, the Triton QK-norm + RoPE, the request's prebuilt RoPE table, the
single-sample attention output and the text-mode overlap, each described below), they
reproduce V1's values bit for bit, and each op runs V1's kernels on inputs it does not take.
The one exception is the NVFP4 blocks' fused LayerNorm + modulate + quantize (steps 1 and 2
below): the same arithmetic, but its LayerNorm statistics are summed in another FP32 order than
the compiled block's, so a modulated value can round differently (not bitwise V1; set
``TLLM_FLUX3_SM107_FUSED_ADALN=0`` before the model loads to keep the unfused steps).
Each block is compiled on its own (``BasePipeline.torch_compile``), as V1's are; the per-mode
and joint blocks are two classes, so each compiles its own forward, as in V1.

**Precision layout** (the package's, as V1 loads it): content_mode_blocks.image.1-4,
image_cond.0-4 and single_blocks.0-23 are static NVFP4; content_mode_blocks.image.0,
single_blocks.24-27, the text blocks, the embedders, the modulations and the output layer are
BF16 (``F.linear`` in the blocks; ``_Linear``, which dispatches as V1's ``Linear``, outside
them).

**NVFP4 block** (V1: SEPARATE_QKV attention with the Prims-TS QKV, TRT-LLM's NVFP4 GatedMLP):
  1. LayerNorm (FP32, no affine) and the adaLN modulate ``(1 + scale) * norm + shift``;
  2. one NVFP4 quantize of the modulated rows (``tunable_fp4_quantize``), shared by the QKV and
     gate_up GEMMs when their activation scales are equal; where it is shared, steps 1 and 2
     run as one Triton kernel (``ops/adaln_nvfp4.py``, ``_Block._fused_adaln_can_run``), which
     writes the quantized rows only (not bitwise, see above);
  3. the Prims-TS QKV GEMM with per-head RMSNorm and RoPE in its epilogue
     (``prepare_fp4_qkv_qknorm_rope``, one dequantization factor per q / k / v plane), reading
     the RoPE table ``prepare_static_inputs`` built once per request; where it cannot run,
     three NVFP4 GEMMs, FP32 RMSNorm and RoPE;
  4. torch SDPA on [B, H, S, D] views, per packed sample (one sample spanning every row: SDPA's
     output, as is, is the attention output; see ``_Block._attend_projected``);
  5. attn_out: NVFP4 quantize + GEMM; gate_up: NVFP4 GEMM, SwiGLU fused with the NVFP4 quantize
     of down's input (``swiglu_nvfp4_quantize``), down: NVFP4 GEMM. On SM107 with CuTe DSL's
     Rubin kernels, gate_up, SwiGLU and down's quantize run as one CuTe DSL GEMM
     (``ops/gate_up_swiglu_nvfp4.py``, ``_Block.prepare_fused_gate_up``), bitwise the pair
     when its GEMM runs the same CuTe DSL tactic;
  6. ``x + gate * (attn_out + down)``.

**BF16 block** (V1: FUSE_QKV attention): the QKV GEMM on ``cat([wq, wk, wv])``, the in-place
QK-norm + RoPE kernel (``fused_dit_qk_norm_rope``), torch SDPA, then attn_out, gate_up, SwiGLU
(``silu_and_mul``) and down. Calls of at least 1024 rows (image.0, single 24-27) run the same
QK-norm + RoPE as one token-tiled Triton kernel (``ops/qk_norm_rope_bf16.py``), bitwise.

The eager parts (embedders, timestep embeddings, modulation rows, the joint concatenation and
the output layer) run per step in V1's order. One packed sample per call: one prompt, no CFG.

**Klein Base mode** (``Flux3KleinBaseTransformer``, for ``flux-3-image-klein-base``: the same
DiT and ``variants/nvfp4`` precision layout without the flow map): what V1's
``Flux3Transformer2DModel`` computes with ``flow_map=False``. No target-time embedder (the
package has no ``ref_time_in``); one or two packed samples per call (classifier-free guidance
packs the prompt and the negative prompt, conditional first); ``prepare_static_inputs`` also
runs the text and reference streams once per request (they sit at timestep 0 and, without the
flow-map target, do not change between steps), and each step runs only the image stream on top
of them. Two packed samples of equal length attend as one batched SDPA, V1's equal-segment
path (``_Block._attend_projected``). The blocks, their ops and the fast paths above take packed
rows, so they run unchanged on two samples; ``copy_removals``' output path applies to
one-sample calls only.

**Levers** (``levers.py``; the set the pipeline passes when it builds the transformer):
  * ``copy_removals``: the output projection reads the output norm's result without the
    one-part ``torch.cat`` copy.

**Text-mode overlap** (always on in eager, untuned forwards): the text and image streams share
nothing until the joint concatenation, so ``forward`` queues the text-mode stream (embedder, the
five BF16 text blocks, the modulations) on a private side CUDA stream after the image-mode stream
is queued on the caller's stream, and the caller's stream waits for it before ``joint()``. The
same kernels run on the same inputs in the same order on each stream; only their concurrency
changes. Tuning (``autotune``), CUDA graph capture and Dynamo tracing keep the serial order
(``Flux3KleinTransformer._text_side_stream``).
"""

from __future__ import annotations

import math
import weakref
from typing import AbstractSet, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tensorrt_llm._torch.modules.layer_norm import LayerNorm
from tensorrt_llm._torch.modules.low_m_gemm import _should_apply_low_m_gemm, apply_low_m_gemm

# The text-mode overlap: TRT-LLM's fork gate (False under autotune's no_eager_forks), its
# dedicated side streams and its record_stream walk.
from tensorrt_llm._torch.modules.multi_stream_utils import _record_stream, forks_now, private_stream
from tensorrt_llm._torch.modules.swiglu import swiglu

# V1 imports (each listed in the FLUX.3 V1 dependency test): the helpers V1's FLUX.3 transformer
# computes with, so that this target computes the same values.
from tensorrt_llm._torch.visual_gen.attention.attention import apply_rotary_emb
from tensorrt_llm._torch.visual_gen.models.flux.pos_embed_flux import FluxPosEmbed
from tensorrt_llm._torch.visual_gen.models.flux3 import fused_gemm_common
from tensorrt_llm._torch.visual_gen.models.flux3.packed import Bounds, Layout, bounds
from tensorrt_llm._torch.visual_gen.models.flux3.transformer_flux3 import (
    _expand_rows,
    _select_rows,
    flux3_timestep_embedding,
)
from tensorrt_llm._torch.visual_gen.prims_ts import (
    config_for,
    device_supported,
    m_bucket,
    nvfp4_qkv_available,
    token_positions,
)
from tensorrt_llm.logger import logger

from . import levers
from .ops import OP_NAMESPACE, adaln_nvfp4, gate_up_swiglu_nvfp4, qk_norm_rope_bf16

IMAGE, IMAGE_COND, TEXT = "image", "image_cond", "text"

#: The package keeps these blocks BF16 (routing.py checks the layout); every other block is
#: static NVFP4.
BF16_IMAGE_BLOCKS = frozenset({0})
BF16_SINGLE_BLOCKS = frozenset(range(24, 28))

#: NVFP4 elements per E4M3 block scale.
_NVFP4_BLOCK = 16
#: The NVFP4 GEMM backends TRT-LLM's Linear autotunes among by default.
_NVFP4_GEMM_BACKENDS = "cutlass,cublaslt,cutedsl,cuda_core"

#: ``private_stream`` purpose of the text-mode overlap's side stream (one stream per device).
_TEXT_STREAM_PURPOSE = "vg_flux3_sm107_text_mode"
#: Whether the text-mode overlap's one-time INFO line was logged.
_TEXT_OVERLAP_LOGGED = {"active": False}

#: ``prepare_static_inputs`` key suffix of a stream's Prims-TS RoPE table (``_flux3_<stream>_``
#: prefix), built once per request and passed to the blocks as the third rotary entry.
ROPE_TABLE_KEY = "ropetab"
#: Klein Base mode: the fields of a text or reference stream that ``prepare_static_inputs``
#: computes once per request (``_flux3_<stream>_<field>``) and the joint blocks read; V1's
#: ``transformer_flux3._JOINT_FIELDS``.
STATIC_STREAM_FIELDS = ("tokens", "single_shift", "single_scale", "single_gate")


def _param(*shape: int, dtype: torch.dtype) -> nn.Parameter:
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)


def _nvfp4_quantize(x2d: Tensor, input_scale: Tensor) -> Tuple[Tensor, Tensor]:
    """TRT-LLM's static NVFP4 activation quantize (``NVFP4LinearMethod`` with the tunable
    kernel VisualGen selects): E2M1 data and 128x4-swizzled E4M3 block scales."""
    data, scales = torch.ops.trtllm.tunable_fp4_quantize(x2d, input_scale, _NVFP4_BLOCK, False)
    return data, scales


def _nvfp4_gemm(
    data: Tensor, scales: Tensor, weight: Tensor, weight_scale: Tensor, alpha: Tensor
) -> Tensor:
    """TRT-LLM's NVFP4 GEMM as ``NVFP4LinearMethod.apply`` calls it on one GPU, BF16 out (the
    op's defaults: a plain output buffer, no group, no bias)."""
    return torch.ops.trtllm.nvfp4_gemm(
        data,
        weight,
        scales,
        weight_scale,
        alpha,
        torch.bfloat16,
        allowed_backends=_NVFP4_GEMM_BACKENDS,
    )


# ---------------------------------------------------------------------------------------------
# The Prims-TS NVFP4 QKV GEMM (QK RMSNorm and RoPE in the epilogue).
# ---------------------------------------------------------------------------------------------

# The blocks whose QKV runs on Prims-TS, by packed QKV weight storage, so the custom op takes
# only tensors and the per-block host scales stay out of the traced graph.
_PRIMS_TS_BLOCKS: "weakref.WeakSet[_Block]" = weakref.WeakSet()
_BY_STORAGE: "weakref.WeakValueDictionary[int, _Block]" = weakref.WeakValueDictionary()


def _lookup(weight: Tensor) -> "_Block":
    block = _BY_STORAGE.get(weight.data_ptr())
    if block is None or block.qkv_weight.data_ptr() != weight.data_ptr():
        # A device move replaced the storage; re-key every prepared block.
        _BY_STORAGE.clear()
        for candidate in list(_PRIMS_TS_BLOCKS):
            _BY_STORAGE[candidate.qkv_weight.data_ptr()] = candidate
        block = _BY_STORAGE.get(weight.data_ptr())
    if block is None:
        raise RuntimeError("FLUX.3 sm_107 Prims-TS QKV weight has no prepared block")
    return block


@torch.library.custom_op(
    f"{OP_NAMESPACE}::prims_ts_nvfp4_qkv", mutates_args=(), device_types="cuda"
)
def _prims_ts_nvfp4_qkv(data: Tensor, scales: Tensor, weight: Tensor, cos_sin: Tensor) -> Tensor:
    """Prepared NVFP4 QKV GEMM + QK-norm + RoPE: BF16 [3, M, N/3], the q, k and v planes.

    The planes are declared as the kernel writes them: viewing an [M, N] result as [3, M, N/3]
    under symbolic M keeps the plane width static for every downstream kernel.
    """
    m = data.shape[0]
    out = _lookup(weight).prims_ts_launcher(m)(
        data.view(torch.uint8).contiguous(),
        scales.view(torch.uint8).contiguous(),
        cos_sin=cos_sin,
        positions=token_positions(m, data.device),
    )
    return out.view(3, m, weight.shape[0] // 3)


@_prims_ts_nvfp4_qkv.register_fake
def _prims_ts_nvfp4_qkv_fake(data: Tensor, scales: Tensor, weight: Tensor, cos_sin: Tensor):
    return data.new_empty((3, data.shape[0], weight.shape[0] // 3), dtype=torch.bfloat16)


# ---------------------------------------------------------------------------------------------
# The Prims-TS RoPE table, built once per request.
# ---------------------------------------------------------------------------------------------


def _static_rope_table(cos: Tensor, sin: Tensor) -> Tensor:
    """``fused_gemm_common.rope_table`` of one sequence's [1, S, 1, 128] FP32 cos and sin: the
    FP32 [S, 128] half cos | half sin table of the Prims-TS QKV epilogue.

    The same ops as ``rope_table`` at batch 1 (``x.numel() // x.shape[-1] == S``, so no expand):
    a copy of FP32 elements with no arithmetic, so the table holds bitwise the values the NVFP4
    blocks built in every call.
    """
    head_dim = fused_gemm_common.HEAD_DIM
    table = torch.cat(
        (cos.reshape(-1, head_dim)[:, ::2], sin.reshape(-1, head_dim)[:, ::2]), dim=-1
    )
    return table.float().contiguous()


def _hoisted_rope_table(x: Tensor, image_rotary_emb: Tuple[Tensor, ...]) -> Tensor | None:
    """The request's prebuilt Prims-TS RoPE table, the third entry of ``image_rotary_emb``, when
    it holds one contiguous FP32 128-wide row per token of ``x`` on ``x``'s device; otherwise
    None, and the block builds the table itself (the stock path)."""
    if len(image_rotary_emb) < 3:
        return None
    table = image_rotary_emb[2]
    if not isinstance(table, Tensor):
        return None
    rows = x.numel() // x.shape[-1] if x.numel() else 0
    if (
        table.dim() != 2
        or table.dtype != torch.float32
        or table.device != x.device
        or table.shape[-1] != fused_gemm_common.HEAD_DIM
        or table.shape[0] != rows
        or not table.is_contiguous()
    ):
        return None
    return table


def _rotary_emb(inputs: dict, prefix: str) -> Tuple[Tensor, ...]:
    """A stream's ``(cos, sin, table)`` from ``forward``'s inputs, or ``(cos, sin)`` when the
    caller passed no ``prepare_static_inputs`` table for it."""
    cos, sin = inputs[prefix + "cos"], inputs[prefix + "sin"]
    table = inputs.get(prefix + ROPE_TABLE_KEY)
    return (cos, sin) if table is None else (cos, sin, table)


# ---------------------------------------------------------------------------------------------
# Projections, embedders and modulations.
# ---------------------------------------------------------------------------------------------


class _Linear(nn.Module):
    """A bias-free BF16 projection, dispatched as TRT-LLM's unquantized ``Linear`` dispatches
    it: eager calls of at most 32 rows go to the opt-in low-M GEMM dispatcher
    (``TRTLLM_LOW_M_GEMM_BACKEND``), everything else to ``F.linear`` (cuBLAS)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = _param(out_features, in_features, dtype=torch.bfloat16)

    def forward(self, x: Tensor) -> Tensor:
        if _should_apply_low_m_gemm(x, self):
            # None: the dispatcher declined this shape, so the GEMM runs on cuBLAS.
            output = apply_low_m_gemm(self, x, self.weight, None)
            if output is not None:
                return output
        return F.linear(x, self.weight)


class _NVFP4Linear(nn.Module):
    """A static NVFP4 projection: E2M1 weight [out, in / 2], 128x4-swizzled E4M3 block scales,
    the activation quantize multiplier (``input_scale``, 1 / the checkpoint's) and the GEMM's
    dequantization factor (``alpha``, checkpoint input_scale * weight_scale_2)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = _param(out_features, in_features // 2, dtype=torch.uint8)
        self.weight_scale = _param(
            fused_gemm_common.nvfp4_scale_bytes(out_features, in_features), dtype=torch.uint8
        )
        self.input_scale = _param(1, dtype=torch.float32)
        self.alpha = _param(1, dtype=torch.float32)

    def gemm(self, data: Tensor, scales: Tensor) -> Tensor:
        """The GEMM of an activation already quantized with ``input_scale``."""
        return _nvfp4_gemm(data, scales, self.weight, self.weight_scale, self.alpha)

    def forward(self, x: Tensor) -> Tensor:
        """Quantize BF16 ``x`` [..., in] and run the GEMM; rank > 2 runs on a 2D view."""
        if x.dim() <= 2:
            return self.gemm(*_nvfp4_quantize(x, self.input_scale))
        out = self.gemm(*_nvfp4_quantize(x.reshape(-1, x.shape[-1]), self.input_scale))
        return out.reshape(*x.shape[:-1], out.shape[-1])


class _TimestepEmbedder(nn.Module):
    """Two-layer SiLU MLP over a sinusoidal timestep embedding (BFL ``time_in``)."""

    def __init__(self, in_channels: int, hidden: int):
        super().__init__()
        self.linear_1 = _Linear(in_channels, hidden)
        self.linear_2 = _Linear(hidden, hidden)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class _Modulation(nn.Module):
    """SiLU-activated conditioning rows [n, hidden] to shift, scale and gate rows."""

    def __init__(self, hidden: int):
        super().__init__()
        self.linear = _Linear(hidden, 3 * hidden)

    def forward(self, act: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        return self.linear(act).chunk(3, dim=-1)


class _OutputNorm(nn.Module):
    """The output adaptive LayerNorm; its projection rows are ordered scale, then shift (the
    loader swaps the package's shift-first halves, as V1's)."""

    def __init__(self, hidden: int, eps: float):
        super().__init__()
        self.linear = _Linear(hidden, 2 * hidden)
        self.norm = LayerNorm(
            hidden_size=hidden, eps=eps, has_weights=False, has_bias=False, dtype=torch.bfloat16
        )

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        """Modulate x [B, S, hidden] with one conditioning row per batch entry, vec [B, hidden]."""
        scale, shift = self.linear(F.silu(vec)).unsqueeze(1).chunk(2, dim=-1)
        return (1 + scale) * self.norm(x) + shift


# ---------------------------------------------------------------------------------------------
# Blocks.
# ---------------------------------------------------------------------------------------------


class _Block(nn.Module):
    """Parallel attention and gated MLP on one modulated input, with a gated residual.

    ``nvfp4`` (fixed at construction) selects the static NVFP4 projections or the BF16 ones.
    NVFP4 Q, K and V are stored packed: weights ``[q ; k ; v]`` and each projection's swizzled
    block scales back to back, with per-projection activation scales and alphas, so one
    Prims-TS GEMM reads them and the fallback slices one projection out.

    ``image_rotary_emb`` is ``(cos, sin)`` or ``(cos, sin, table)``: ``table`` is the request's
    prebuilt Prims-TS RoPE table (``prepare_static_inputs``); without it, an NVFP4 block on the
    Prims-TS path builds the table itself.
    """

    def __init__(self, hidden: int, heads: int, mlp_hidden: int, eps: float, nvfp4: bool):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.eps = eps
        self.nvfp4 = nvfp4
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm = LayerNorm(
            hidden_size=hidden, eps=eps, has_weights=False, has_bias=False, dtype=torch.bfloat16
        )
        self.norm_q = _param(self.head_dim, dtype=torch.bfloat16)
        self.norm_k = _param(self.head_dim, dtype=torch.bfloat16)
        if nvfp4:
            self.qkv_weight = _param(3 * hidden, hidden // 2, dtype=torch.uint8)
            self.qkv_scale_bytes = fused_gemm_common.nvfp4_scale_bytes(hidden, hidden)
            self.qkv_weight_scale = _param(3 * self.qkv_scale_bytes, dtype=torch.uint8)
            self.qkv_input_scale = _param(3, dtype=torch.float32)
            self.qkv_alpha = _param(3, dtype=torch.float32)
            self.qkv_weight_scale_2 = _param(3, dtype=torch.float32)
            self.out = _NVFP4Linear(hidden, hidden)
            self.gate_up = _NVFP4Linear(hidden, 2 * mlp_hidden)
            self.down = _NVFP4Linear(mlp_hidden, hidden)
            # Set by prepare_fused_gate_up(): whether gate_up, SwiGLU and down's quantize run as
            # one GEMM, and the copy of gate_up's weight and block scales with gate and up rows
            # paired in 128-row blocks that it reads (derived at load, not checkpointed).
            self.fused_gate_up = False
            self.register_buffer("gate_up_paired_weight", None, persistent=False)
            self.register_buffer("gate_up_paired_weight_scale", None, persistent=False)
        else:
            self.qkv_weight = _param(3 * hidden, hidden, dtype=torch.bfloat16)
            self.out_weight = _param(hidden, hidden, dtype=torch.bfloat16)
            self.gate_up_weight = _param(2 * mlp_hidden, hidden, dtype=torch.bfloat16)
            self.down_weight = _param(hidden, mlp_hidden, dtype=torch.bfloat16)
        # Set by prepare() once the weights are loaded.
        self.prims_ts = False
        self.share_quant = False
        self.fused_adaln = False
        self.input_global_scale = 0.0
        self.weight_global_scale = 0.0
        self._launchers: Dict[int, object] = {}

    def _apply(self, fn, recurse=True):
        # Launchers hold the old storage; rebuild them after .to()/.cuda().
        self._launchers.clear()
        return super()._apply(fn, recurse=recurse)

    # -- load-time decisions ------------------------------------------------------------------

    def prepare(self) -> None:
        """Decide, from the loaded scales and the GPU, whether the QKV runs on Prims-TS and
        whether it shares gate_up's quantized input; V1 decides both the same way
        (``prepare_prims_ts_qkv``, ``_shares_nvfp4_quant``). A block that shares the quantize
        and whose LayerNorm has the identity affine runs LayerNorm + modulate + quantize as one
        Triton kernel (``fused_adaln``)."""
        self.prims_ts = False
        self.share_quant = False
        self.fused_adaln = False
        self._launchers.clear()
        _PRIMS_TS_BLOCKS.discard(self)
        # Independent of the QKV decisions below (whose early returns it must not follow).
        self.prepare_fused_gate_up()
        if not self.nvfp4 or not fused_gemm_common.FUSED_GEMMS:
            return
        if not device_supported(self.qkv_weight.device) or not self._qk_norm_epilogue_eligible():
            return
        if len(set(self.qkv_input_scale.tolist())) != 1:
            # One activation quantize feeds all three planes.
            return
        if not nvfp4_qkv_available():
            return
        input_scale = float(self.qkv_input_scale[0].item())
        weight_global_scales = [float(s) for s in self.qkv_weight_scale_2.tolist()]
        if not all(math.isfinite(s) and s > 0 for s in (input_scale, *weight_global_scales)):
            raise ValueError("Prims-TS QKV requires finite positive NVFP4 global scales")
        # The stored input_scale is the quantize multiplier; the GEMM takes its inverse.
        self.input_global_scale = 1.0 / input_scale
        self.weight_global_scale = weight_global_scales[0]
        self.prims_ts = True
        _PRIMS_TS_BLOCKS.add(self)
        _BY_STORAGE[self.qkv_weight.data_ptr()] = self
        self.share_quant = bool(torch.equal(self.qkv_input_scale[0:1], self.gate_up.input_scale))
        self.fused_adaln = self.share_quant and adaln_nvfp4.block_supported(self.hidden, self.norm)

    def _qk_norm_epilogue_eligible(self) -> bool:
        """Whether the QK-norm matches the fused epilogue (head 128, eps 1e-6, BF16)."""
        return (
            self.head_dim == fused_gemm_common.HEAD_DIM
            and math.isclose(self.eps, fused_gemm_common.RMS_EPS)
            and all(
                norm.dtype == torch.bfloat16 and tuple(norm.shape) == (self.head_dim,)
                for norm in (self.norm_q, self.norm_k)
            )
        )

    def prims_ts_launcher(self, m: int):
        """The prepared Prims-TS QKV GEMM for ``m`` rows (one per tactic-table M bucket)."""
        bucket = m_bucket(m)
        launcher = self._launchers.get(bucket)
        if launcher is None:
            from flashinfer.prims_ts import gemm

            head_dim = fused_gemm_common.HEAD_DIM
            n, k = self.qkv_weight.shape[0], self.hidden
            launcher = gemm.prepare_fp4_qkv_qknorm_rope(
                self.qkv_weight.detach(),
                self.qkv_weight_scale.detach(),
                self.input_global_scale,
                self.weight_global_scale,
                self.norm_q.detach(),
                self.norm_k.detach(),
                num_q_heads=self.heads,
                num_kv_heads=self.heads,
                head_dim=head_dim,
                is_neox=False,
                qkv_scale=self.qkv_alpha.detach(),
                config=config_for(
                    self.qkv_weight.device,
                    "nvfp4_e2m1",
                    "qkv_qknorm_rope",
                    m,
                    k,
                    n,
                    head_dim,
                    qkv_scale=True,
                ),
            )
            self._launchers[bucket] = launcher
        return launcher

    # -- forward ------------------------------------------------------------------------------

    def _update(
        self,
        hidden_states: Tensor,
        image_rotary_emb: Tuple[Tensor, ...],
        mod: Tuple[Tensor, Tensor, Tensor],
        sample_bounds: Bounds,
    ) -> Tensor:
        shift, scale, gate = mod
        if self.nvfp4 and self._fused_adaln_can_run(hidden_states, scale, shift, image_rotary_emb):
            # LayerNorm + modulate + the shared NVFP4 quantize in one kernel: the quantized rows
            # feed the Prims-TS QKV and gate_up GEMMs, and hidden_states carries the shape.
            quantized = adaln_nvfp4.adaln_nvfp4_quantize(
                hidden_states, scale, shift, self.qkv_input_scale[0:1], self.norm.variance_epsilon
            )
            output = self._nvfp4_attention_mlp(
                hidden_states, image_rotary_emb, sample_bounds, quantized
            )
            return hidden_states + gate * output
        norm_hidden_states = (1 + scale) * self.norm(hidden_states) + shift
        if self.nvfp4:
            output = self._nvfp4_attention_mlp(norm_hidden_states, image_rotary_emb, sample_bounds)
        else:
            output = self._bf16_attention_mlp(norm_hidden_states, image_rotary_emb, sample_bounds)
        return hidden_states + gate * output

    def _fused_adaln_can_run(
        self,
        hidden_states: Tensor,
        scale: Tensor,
        shift: Tensor,
        image_rotary_emb: Tuple[Tensor, ...],
    ) -> bool:
        """Whether this call takes the fused LayerNorm + modulate + quantize kernel: the block
        shares one quantize between the Prims-TS QKV and gate_up (so nothing reads the BF16
        modulated rows) and the inputs are the kernel's. The modulated rows have the shape,
        dtype and device of ``hidden_states``, so the Prims-TS check gives the same answer."""
        return (
            self.fused_adaln
            and self.share_quant
            and self._prims_ts_can_run(hidden_states, image_rotary_emb[0])
            and adaln_nvfp4.can_run(hidden_states, scale, shift)
        )

    def _nvfp4_attention_mlp(
        self,
        x: Tensor,
        image_rotary_emb: Tuple[Tensor, ...],
        sample_bounds: Bounds,
        quantized=None,
    ) -> Tensor:
        """``quantized``: the rows already quantized with the shared activation scale (the
        fused LayerNorm + modulate + quantize); then ``x`` only carries their shape."""
        cos = image_rotary_emb[0]
        if quantized is None and self.share_quant and self._prims_ts_can_run(x, cos):
            # One NVFP4 quantize feeds the Prims-TS QKV GEMM and the gate_up GEMM.
            quantized = self._quantize_qkv_input(x)
        attn = self._nvfp4_attend(x, image_rotary_emb, sample_bounds, quantized)
        if self.fused_gate_up:
            # gate_up GEMM + SwiGLU + down's NVFP4 quantize as one kernel, bitwise the pair below
            # (which the op runs itself on inputs its kernel does not take).
            data, scales = (
                quantized
                if quantized is not None
                else _nvfp4_quantize(x.reshape(-1, x.shape[-1]), self.gate_up.input_scale)
            )
            h2_fp4, h2_sf = gate_up_swiglu_nvfp4.gate_up_swiglu_nvfp4(
                data,
                scales,
                self.gate_up_paired_weight,
                self.gate_up_paired_weight_scale,
                self.gate_up.weight,
                self.gate_up.weight_scale,
                self.gate_up.alpha,
                self.down.input_scale,
            )
            mlp_out = self.down.gemm(h2_fp4, h2_sf).reshape(*x.shape[:-1], -1)
            return self.out(attn) + mlp_out
        if quantized is not None:
            h1 = self.gate_up.gemm(*quantized)
        else:
            h1 = self.gate_up(x.reshape(-1, x.shape[-1]))
        h2_fp4, h2_sf = torch.ops.trtllm.swiglu_nvfp4_quantize(h1, self.down.input_scale)
        mlp_out = self.down.gemm(h2_fp4.view(torch.uint8), h2_sf).reshape(*x.shape[:-1], -1)
        return self.out(attn) + mlp_out

    def prepare_fused_gate_up(self) -> None:
        """Decide, from the GPU and gate_up's shapes, whether gate_up, SwiGLU and down's NVFP4
        quantize run as one CuTe DSL GEMM (``ops/gate_up_swiglu_nvfp4.py``), and if so build the
        copy of gate_up's weight and block scales with gate and up rows paired that it reads. The
        stock tensors stay: the op runs the stock pair on them for inputs its kernel does not
        take."""
        self.fused_gate_up = False
        if not self.nvfp4:
            return
        self.gate_up_paired_weight = None
        self.gate_up_paired_weight_scale = None
        weight, weight_scale = self.gate_up.weight.detach(), self.gate_up.weight_scale.detach()
        if not fused_gemm_common.FUSED_GEMMS or not gate_up_swiglu_nvfp4.block_supported(
            weight, weight_scale
        ):
            return
        paired_weight, paired_weight_scale = gate_up_swiglu_nvfp4.pair_gate_up_rows(
            weight, weight_scale
        )
        self.gate_up_paired_weight = paired_weight
        self.gate_up_paired_weight_scale = paired_weight_scale
        self.fused_gate_up = True

    def _prims_ts_can_run(self, x: Tensor, cos: Tensor) -> bool:
        return self.prims_ts and fused_gemm_common.fused_input_ok(
            x, cos, self.hidden, self.qkv_weight.device
        )

    def _quantize_qkv_input(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        return _nvfp4_quantize(x.reshape(-1, x.shape[-1]).contiguous(), self.qkv_input_scale[0:1])

    def _nvfp4_attend(
        self,
        x: Tensor,
        image_rotary_emb: Tuple[Tensor, ...],
        sample_bounds: Bounds,
        quantized,
    ) -> Tensor:
        b = x.shape[0]
        cos, sin = image_rotary_emb[0], image_rotary_emb[1]
        if self._prims_ts_can_run(x, cos):
            data, scales = quantized if quantized is not None else self._quantize_qkv_input(x)
            # The request's prebuilt table (bitwise the values rope_table builds); built here
            # only when the caller passed none, e.g. a bare (cos, sin) pair.
            cos_sin = _hoisted_rope_table(x, image_rotary_emb)
            if cos_sin is None:
                cos_sin = fused_gemm_common.rope_table(x, cos, sin)
            out = _prims_ts_nvfp4_qkv(data, scales.reshape(-1), self.qkv_weight, cos_sin)
            shape = (*x.shape[:-1], out.shape[-1])
            q, k, v = (plane.view(shape) for plane in out.unbind(0))
            return self._attend_projected(q, k, v, sample_bounds)
        # Three NVFP4 GEMMs, each quantizing with its own activation scale, then FP32 QK RMSNorm
        # and RoPE.
        q, k, v = (self._qkv_projection(i, x) for i in range(3))
        q = q.view(b, -1, self.heads, self.head_dim)
        k = k.view(b, -1, self.heads, self.head_dim)
        v = v.view(b, -1, self.heads, self.head_dim)
        q, k = self._qk_norm(q, k)
        q = apply_rotary_emb(q, cos, sin).to(v.dtype)
        k = apply_rotary_emb(k, cos, sin).to(v.dtype)
        return self._attend_projected(q.flatten(2), k.flatten(2), v.flatten(2), sample_bounds)

    def _qkv_projection(self, plane: int, x: Tensor) -> Tensor:
        """Projection ``plane`` (0 q, 1 k, 2 v) of BF16 ``x`` [B, S, hidden] alone."""
        rows, nbytes = self.hidden, self.qkv_scale_bytes
        x2d = x.reshape(-1, x.shape[-1])
        data, scales = _nvfp4_quantize(x2d, self.qkv_input_scale[plane : plane + 1])
        out = _nvfp4_gemm(
            data,
            scales,
            self.qkv_weight[plane * rows : (plane + 1) * rows],
            self.qkv_weight_scale[plane * nbytes : (plane + 1) * nbytes],
            self.qkv_alpha[plane : plane + 1],
        )
        return out.reshape(*x.shape[:-1], out.shape[-1])

    def _qk_norm(self, q: Tensor, k: Tensor) -> Tuple[Tensor, Tensor]:
        q, k = q.float(), k.float()
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps) * self.norm_q.float()
        k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + self.eps) * self.norm_k.float()
        return q, k

    def _bf16_attention_mlp(
        self, x: Tensor, image_rotary_emb: Tuple[Tensor, ...], sample_bounds: Bounds
    ) -> Tensor:
        cos, sin = image_rotary_emb[0], image_rotary_emb[1]
        qkv = F.linear(x, self.qkv_weight)
        qkv = qkv.view(*x.shape[:-1], qkv.shape[-1])
        batch, seq, width = qkv.shape
        # In place on the packed QKV: per-head RMSNorm of q and k, then interleaved RoPE.
        qkv2d = qkv.view(batch * seq, width)
        cos2d = cos.reshape(-1, self.head_dim).contiguous()
        sin2d = sin.reshape(-1, self.head_dim).contiguous()
        if qk_norm_rope_bf16.can_route(self.head_dim, self.eps):
            # The same arithmetic as one token-tiled Triton kernel, bitwise to the CUDA op below
            # (the op checks that once and falls back to the CUDA op otherwise). The route reads
            # no shape, so every BF16 block (text S=80, image, single) traces one graph, and
            # Inductor picks the same LayerNorm kernels as with the CUDA op; the op picks the
            # kernel or the CUDA op per call.
            qk_norm_rope_bf16.qk_norm_rope_bf16(
                qkv2d, self.norm_q, self.norm_k, cos2d, sin2d, self.heads, self.eps
            )
        else:
            torch.ops.trtllm.fused_dit_qk_norm_rope(
                qkv2d,
                self.heads,
                self.heads,
                self.heads,
                self.head_dim,
                self.eps,
                self.norm_q,
                self.norm_k,
                None,
                None,
                cos2d,
                sin2d,
                -1,
                True,
                0,
            )
        q, k, v = qkv.split([self.hidden, self.hidden, self.hidden], dim=-1)
        attn = self._attend_projected(q, k, v, sample_bounds)
        h1 = F.linear(x.reshape(-1, x.shape[-1]), self.gate_up_weight)
        h2 = swiglu(h1, swiglu_limit=None, swiglu_alpha=None, swiglu_beta=None)
        mlp_out = F.linear(h2, self.down_weight).reshape(*x.shape[:-1], -1)
        return F.linear(attn, self.out_weight) + mlp_out

    def _attend_projected(self, q: Tensor, k: Tensor, v: Tensor, sample_bounds: Bounds) -> Tensor:
        """Attention of projected, normalized and rotated Q/K/V [B, S, heads * head_dim] within
        each packed sample; SDPA takes strided [B, H, S, D] views of each sample's rows.

        One packed sample spanning all S rows (every call of this target: ``forward`` runs one
        packed sample) returns SDPA's output itself. The per-sample path below would run the
        same SDPA on the same views (``q[:, 0:S]`` is ``q``) and copy its output, value for
        value, into a zero-filled tensor that it overwrites entirely; Inductor drops that copy
        only where it can prove the slice spans the tensor (static shapes), so the
        dynamic-shape block graphs ran it. SDPA (cuDNN) writes its output in q's
        [B, S, H, D] layout, so the [B, S, heads * head_dim] view of it is contiguous and
        attn_out reads it without a copy.

        Several packed samples of one length that span all S rows (Klein Base's conditional
        and unconditional samples; never a flow-map call, which packs one sample) attend as
        one SDPA over [samples, length] views, as V1's ``Flux3Attention.attend_projected``
        batches equal packed segments; other bounds take the per-sample path, as in V1.
        """
        if len(sample_bounds) == 1:
            start, end = sample_bounds[0]
            if start == 0 and end == q.shape[1] and end > start:
                return self._sdpa(q, k, v)
        if len(sample_bounds) > 1 and q.shape[0] == 1:
            length = sample_bounds[0][1]
            if (
                length > 0
                and sample_bounds[-1][1] == q.shape[1]
                and all(
                    (start, end) == (i * length, (i + 1) * length)
                    for i, (start, end) in enumerate(sample_bounds)
                )
            ):
                return self._sdpa(
                    *(x.view(len(sample_bounds), length, x.shape[-1]) for x in (q, k, v))
                ).reshape_as(q)
        output = torch.zeros_like(q)
        for start, end in sample_bounds:
            if end > start:
                output[:, start:end] = self._sdpa(q[:, start:end], k[:, start:end], v[:, start:end])
        return output

    def _sdpa(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        b = q.shape[0]
        q = q.view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, -1, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=False, scale=self.scale, enable_gqa=False
        )
        return out.transpose(1, 2).flatten(2)


class _ModeBlock(_Block):
    """Per-mode block: tokens attend only within their own modality and sample."""

    def forward(
        self,
        hidden_states: Tensor,
        image_rotary_emb: Tuple[Tensor, ...],
        mod: Tuple[Tensor, Tensor, Tensor],
        sample_bounds: Bounds,
    ) -> Tensor:
        return self._update(hidden_states, image_rotary_emb, mod, sample_bounds)


class _SingleBlock(_Block):
    """Joint block: image, reference-image and text tokens of each sample attend together.

    ``mod`` is shift, scale and gate, each [1, S, hidden] BF16.
    """

    def forward(
        self,
        hidden_states: Tensor,
        image_rotary_emb: Tuple[Tensor, ...],
        mod: Tuple[Tensor, Tensor, Tensor],
        sample_bounds: Bounds,
    ) -> Tensor:
        return self._update(hidden_states, image_rotary_emb, mod, sample_bounds)


# ---------------------------------------------------------------------------------------------
# The DiT.
# ---------------------------------------------------------------------------------------------

_MODE_BLOCKS = {
    IMAGE: "image_mode_blocks",
    IMAGE_COND: "image_cond_mode_blocks",
    TEXT: "txt_mode_blocks",
}
_EMBEDDERS = {IMAGE: "image_embedder", IMAGE_COND: "image_cond_embedder", TEXT: "context_embedder"}
_EARLY_MODULATIONS = {
    IMAGE: "image_early_modulation",
    IMAGE_COND: "image_cond_early_modulation",
    TEXT: "txt_early_modulation",
}
_SINGLE_MODULATIONS = {
    IMAGE: "image_single_modulation",
    IMAGE_COND: "image_cond_single_modulation",
    TEXT: "txt_single_modulation",
}


class Flux3KleinTransformer(nn.Module):
    """The DiT. ``forward`` is one denoise step; ``prepare_static_inputs`` (the RoPE tables)
    runs once per request.

    The block stacks are the module's only ``nn.ModuleList`` children, so
    ``BasePipeline.torch_compile`` compiles each block on its own.

    ``enabled_levers``: the lever names (``levers.py``) to apply, fixed here; none when omitted.
    The pipeline passes its resolved set (``levers.DEFAULT`` unless ``TLLM_FLUX3_SM107_LEVERS``
    names others), whose default lever acts in the text encoder only.
    """

    def __init__(self, c, enabled_levers: AbstractSet[str] = frozenset()):
        super().__init__()
        unknown = set(enabled_levers) - levers.KNOWN
        if unknown:
            raise ValueError(f"unknown FLUX.3 sm_107 levers {sorted(unknown)}")
        self.levers = frozenset(enabled_levers)
        hidden, heads = c.hidden_size, c.num_heads
        mlp_hidden = int(hidden * c.mlp_ratio)
        eps = c.eps
        self.timestep_channels = c.timestep_channels
        self.in_channels = dict(c.in_channels)
        self.context_in_dim = c.context_in_dim

        self.pos_embed = FluxPosEmbed(theta=c.theta, axes_dim=list(c.axes_dim))
        self.timestep_embedder = _TimestepEmbedder(c.timestep_channels, hidden)
        self.target_timestep_embedder = _TimestepEmbedder(c.timestep_channels, hidden)
        for names in (_EARLY_MODULATIONS, _SINGLE_MODULATIONS):
            for name in names.values():
                setattr(self, name, _Modulation(hidden))
        self.image_embedder = _Linear(self.in_channels[IMAGE], hidden)
        self.image_cond_embedder = _Linear(self.in_channels[IMAGE_COND], hidden)
        self.context_embedder = _Linear(c.context_in_dim, hidden)

        block = (hidden, heads, mlp_hidden, eps)
        self.image_mode_blocks = nn.ModuleList(
            [_ModeBlock(*block, nvfp4=i not in BF16_IMAGE_BLOCKS) for i in range(c.depth)]
        )
        self.image_cond_mode_blocks = nn.ModuleList(
            [_ModeBlock(*block, nvfp4=True) for _ in range(c.depth)]
        )
        self.txt_mode_blocks = nn.ModuleList(
            [_ModeBlock(*block, nvfp4=False) for _ in range(c.depth)]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [
                _SingleBlock(*block, nvfp4=i not in BF16_SINGLE_BLOCKS)
                for i in range(c.depth_single_blocks)
            ]
        )
        self.norm_out = _OutputNorm(hidden, eps)
        self.proj_out = _Linear(hidden, self.in_channels[IMAGE])

    @property
    def packed_channels(self) -> Dict[str, int]:
        """Token width of every packed modality."""
        return {**self.in_channels, TEXT: self.context_in_dim}

    def _blocks(self) -> List[_Block]:
        return [m for m in self.modules() if isinstance(m, _Block)]

    def post_load_weights(self) -> None:
        """Settle each NVFP4 block's Prims-TS QKV and shared quantize from the loaded scales."""
        blocks = self._blocks()
        for block in blocks:
            block.prepare()
        nvfp4 = sum(block.nvfp4 for block in blocks)
        prims_ts = sum(block.prims_ts for block in blocks)
        shared = sum(block.share_quant for block in blocks)
        if prims_ts:
            logger.info(
                f"FLUX.3 sm_107 target: {prims_ts}/{nvfp4} NVFP4 blocks run the Prims-TS NVFP4 "
                f"QKV ({shared} sharing one quantize with gate_up)."
            )
        elif nvfp4 and fused_gemm_common.FUSED_GEMMS:
            logger.warning(
                "FLUX.3 sm_107 target: no NVFP4 block runs the Prims-TS QKV (it needs "
                "flashinfer.prims_ts.gemm.prepare_fp4_qkv_qknorm_rope and equal q/k/v input "
                "scales); the three NVFP4 GEMMs run instead."
            )

    def register_cuda_graph_extra_key_fns(self, runner) -> None:
        """Key graphs on the packed layout, which sets attention bounds at a fixed shape."""
        runner.register_extra_key_fn("flux3_layout", lambda *args, **kwargs: kwargs.get("layout"))

    @staticmethod
    def _joint_chunks(layout: Layout) -> Tuple[List[Tuple[str, int, int]], Bounds]:
        ranges = {name: bounds(lengths) for name, lengths in layout}
        chunks, lengths = [], []
        for sample in range(len(layout[0][1])):
            length = 0
            for name, _ in layout:
                start, end = ranges[name][sample]
                if end > start:
                    chunks.append((name, start, end))
                    length += end - start
            lengths.append(length)
        return chunks, bounds(tuple(lengths))

    def prepare_static_inputs(self, *, layout: Layout, **inputs) -> Dict[str, Tensor]:
        """The RoPE tables of each modality and of the joint sequence, [1, S, 1, 128] FP32 cos
        and sin, from the packed position ids; every forward call of the request takes them.

        Also, per modality and for the joint sequence, ``_flux3_<stream>_ropetab``: the FP32
        [S, 128] half cos | half sin table of the Prims-TS QKV epilogue
        (``fused_gemm_common.rope_table``), built here once instead of in every NVFP4 block call.
        Every stream gets one, so every block call takes a (cos, sin, table) triple.
        """
        prepared = {}
        for name, lengths in layout:
            if not any(lengths):
                continue
            cos, sin = self.pos_embed(inputs["x_" + name + "_ids"])
            prepared[f"_flux3_{name}_cos"] = cos
            prepared[f"_flux3_{name}_sin"] = sin
            prepared[f"_flux3_{name}_{ROPE_TABLE_KEY}"] = _static_rope_table(cos, sin)
        chunks, _ = self._joint_chunks(layout)
        for field in ("cos", "sin"):
            prepared[f"_flux3_joint_{field}"] = torch.cat(
                [prepared[f"_flux3_{name}_{field}"][:, start:end] for name, start, end in chunks],
                dim=1,
            )
        prepared[f"_flux3_joint_{ROPE_TABLE_KEY}"] = _static_rope_table(
            prepared["_flux3_joint_cos"], prepared["_flux3_joint_sin"]
        )
        return prepared

    def _mode_stream(
        self,
        name: str,
        inputs: dict,
        lengths: Tuple[int, ...],
        rotary_emb: Tuple[Tensor, ...],
        target: Tensor | None,
        timestep: Tensor | None,
    ) -> Dict[str, Tensor]:
        """Embed one modality and run its per-mode blocks; conditioning is one row per sample.

        Image tokens flow at ``timestep``; text and reference tokens sit at timestep 0.
        ``target`` is the flow-map target-time embedding added to every row; Klein Base mode
        has none (None), as V1 without a flow map, and its text and reference streams take no
        ``timestep``.
        """
        rows = [index for index, length in enumerate(lengths) if length]
        row_lengths = [lengths[index] for index in rows]
        tokens = inputs[f"x_{name}"]
        if name == IMAGE:
            timesteps = _select_rows(timestep.reshape(-1).expand(len(lengths)), rows)
        else:
            timesteps = tokens.new_zeros(len(rows))
        vec = self.timestep_embedder(
            flux3_timestep_embedding(
                timesteps.to(tokens.dtype), self.timestep_channels, out_dtype=tokens.dtype
            )
        )
        if target is not None:
            vec = vec + _select_rows(target, rows)
        act = F.silu(vec)
        early = tuple(
            _expand_rows(value, row_lengths)
            for value in getattr(self, _EARLY_MODULATIONS[name])(act)
        )
        x = getattr(self, _EMBEDDERS[name])(tokens).unsqueeze(0)
        sample_bounds = bounds(lengths)
        for block in getattr(self, _MODE_BLOCKS[name]):
            x = block(x, rotary_emb, early, sample_bounds)
        state = {"tokens": x}
        single = getattr(self, _SINGLE_MODULATIONS[name])(act)
        for field, value in zip(("shift", "scale", "gate"), single):
            state["single_" + field] = _expand_rows(value, row_lengths)
        if name == IMAGE:
            state["vec"] = vec
        return state

    @staticmethod
    def _text_side_stream(layout: Layout, inputs: dict):
        """The side stream the text-mode stream runs on, concurrently with the image-mode
        stream, or None to run it in place on the caller's stream (the stock order).

        The text-mode stream reads only the packed text tokens, the text RoPE tables, ``target``
        and its own weights, and nothing reads its results before ``joint()``. The overlap keeps
        the stock launch order (``pack`` sorts the modalities, so text is the last stream and is
        queued after the image-mode stream), and runs only in eager, untuned forwards:
        ``forks_now`` is False inside ``autotune`` (``no_eager_forks``), so warmup tunes,
        compiles and benchmarks serially as before; CUDA graph capture and Dynamo tracing keep
        the serial order too.
        """
        names = [name for name, lengths in layout if any(lengths)]
        if len(names) < 2 or names[-1] != TEXT or IMAGE not in names:
            return None
        tokens = inputs.get(f"x_{TEXT}")
        if not isinstance(tokens, Tensor) or not tokens.is_cuda:
            return None
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return None
        if not forks_now(True):
            return None
        device = tokens.device.index
        if device is None:
            device = torch.cuda.current_device()
        side = private_stream(device, _TEXT_STREAM_PURPOSE)
        if side.cuda_stream == torch.cuda.current_stream(device).cuda_stream:
            return None
        return side

    def _overlapped_mode_stream(
        self, side: torch.cuda.Stream, main: torch.cuda.Stream, *args, **kwargs
    ) -> Dict[str, Tensor]:
        """``_mode_stream(*args, **kwargs)`` queued on ``side``, which already waits for
        ``main``'s work up to the fork that ``forward`` records before the image-mode stream;
        ``main`` then waits for ``side`` before it queues anything that reads the results.

        The tensors ``side`` reads from ``main`` (``target``, the packed text tokens and RoPE
        tables, the weights) stay referenced by the caller until ``forward`` returns, after the
        join, so a later reuse of their memory on ``main`` is ordered after ``side``'s reads.
        """
        with torch.cuda.stream(side):
            state = self._mode_stream(*args, **kwargs)
        # Join: joint() and everything after it on main wait for the whole text-mode stream.
        main.wait_stream(side)
        # The results were allocated in side-stream order and are read on main: without the
        # record, releasing them would hand their memory to later side-stream work while main's
        # reads may still be queued. (Every value of ``state`` is a tensor.)
        _record_stream(state, main)
        if not _TEXT_OVERLAP_LOGGED["active"]:
            _TEXT_OVERLAP_LOGGED["active"] = True
            logger.info(
                "FLUX.3 sm_107 target: text-mode stream overlap active: the text embedder, text "
                "blocks and text modulations run on a side CUDA stream concurrently with the "
                "image-mode blocks, joined before the joint blocks."
            )
        return state

    def forward(
        self, *, layout: Layout, timestep: Tensor, target_timestep: Tensor, **inputs
    ) -> Dict[str, Tensor]:
        """Image velocity ``{"x_image": [image tokens, in_channels]}`` of one flow-map step.

        ``inputs`` holds ``pack(...).kwargs()``'s tokens and ``prepare_static_inputs``' tables;
        ``timestep`` is the image flow time, ``target_timestep`` [1] the step's target time.
        In eager, untuned calls the text-mode stream overlaps the image-mode stream on a side
        CUDA stream (``_text_side_stream``).
        """
        if len(layout[0][1]) != 1:
            raise ValueError("the FLUX.3-klein sm_107 target runs one packed sample per call")
        output_tokens = inputs[f"x_{IMAGE}"]
        target_timestep = target_timestep.to(output_tokens)
        target = self.target_timestep_embedder(
            flux3_timestep_embedding(
                target_timestep, self.timestep_channels, out_dtype=output_tokens.dtype
            )
        )
        side = self._text_side_stream(layout, inputs)
        main = None
        if side is not None:
            main = torch.cuda.current_stream(side.device)
            # Fork before the image-mode stream is queued: the text-mode stream needs only what
            # main has queued so far (target, the packed inputs), not the image-mode blocks.
            side.wait_stream(main)
        streams = {}
        for name, lengths in layout:
            if not any(lengths):
                continue
            prefix = f"_flux3_{name}_"
            args = (name, inputs, lengths, _rotary_emb(inputs, prefix))
            if side is not None and name == TEXT:
                # Text is the last stream, so the image-mode stream is already queued on main.
                streams[name] = self._overlapped_mode_stream(
                    side, main, *args, target=target, timestep=timestep
                )
            else:
                streams[name] = self._mode_stream(*args, target=target, timestep=timestep)

        chunks, sample_bounds = self._joint_chunks(layout)

        def joint(field: str) -> Tensor:
            return torch.cat(
                [streams[name][field][:, start:end] for name, start, end in chunks], dim=1
            )

        combined = joint("tokens")
        mod = tuple(joint("single_" + field) for field in ("shift", "scale", "gate"))
        rotary_emb = _rotary_emb(inputs, "_flux3_joint_")
        for block in self.single_transformer_blocks:
            combined = block(combined, rotary_emb, mod, sample_bounds)

        vec = streams[IMAGE]["vec"]
        if "copy_removals" in self.levers:
            # One sample, so one image chunk: proj_out reads norm_out's output directly, where
            # the path below copies it through a one-part torch.cat first.
            offset = 0
            for name, start, end in chunks:
                if name == IMAGE:
                    part = combined[:, offset : offset + end - start].contiguous()
                    break
                offset += end - start
            output = self.proj_out(self.norm_out(part, vec[0:1]))[0]
            return {"x_" + IMAGE: output}
        parts, offset = [], 0
        for name, start, end in chunks:
            if name == IMAGE:
                # Every sample has one image chunk, in sample order.
                row = len(parts)
                part = combined[:, offset : offset + end - start].contiguous()
                parts.append(self.norm_out(part, vec[row : row + 1]))
            offset += end - start
        output = self.proj_out(torch.cat(parts, dim=1))[0]
        return {"x_" + IMAGE: output}


# ---------------------------------------------------------------------------------------------
# Klein Base mode.
# ---------------------------------------------------------------------------------------------


class Flux3KleinBaseTransformer(Flux3KleinTransformer):
    """The DiT in Klein Base mode (``flux-3-image-klein-base``): what V1's
    ``Flux3Transformer2DModel`` computes with ``flow_map=False``, on this target's blocks.

    * No flow-map target time: no ``target_timestep_embedder`` (the package has no
      ``ref_time_in``), and ``forward`` takes no ``target_timestep``.
    * One packed sample, or two for classifier-free guidance (conditional, then unconditional:
      ``pack``'s sample order); two samples of one length attend as one batched SDPA
      (``_Block._attend_projected``), as in V1.
    * ``prepare_static_inputs`` also runs the text and reference streams once per request
      (``_flux3_<stream>_<field>`` for ``STATIC_STREAM_FIELDS``), as V1's does without a flow
      map: they sit at timestep 0 and no target term reaches them, so they are the same at every
      step. ``forward`` reads them and runs only the image stream per step, so the text-mode
      overlap has nothing to overlap and is not used.

    ``copy_removals``' output path runs on one-sample calls only.
    """

    def __init__(self, c, enabled_levers: AbstractSet[str] = frozenset()):
        super().__init__(c, enabled_levers)
        # V1 builds the target-time embedder only with a flow map, and the Base package has no
        # ref_time_in tensors: the module is dropped (weights.load skips it).
        self.target_timestep_embedder = None

    def prepare_static_inputs(self, *, layout: Layout, **inputs) -> Dict[str, Tensor]:
        """The RoPE tables (``Flux3KleinTransformer.prepare_static_inputs``), then, once per
        request and in layout order, every text and reference stream: its embedder, per-mode
        blocks and single modulations at timestep 0 with no target term, returned as
        ``_flux3_<stream>_<field>`` for each field of ``STATIC_STREAM_FIELDS``."""
        prepared = super().prepare_static_inputs(layout=layout, **inputs)
        for name, lengths in layout:
            if name == IMAGE or not any(lengths):
                continue
            prefix = f"_flux3_{name}_"
            state = self._mode_stream(
                name, inputs, lengths, _rotary_emb(prepared, prefix), target=None, timestep=None
            )
            prepared.update({prefix + field: state[field] for field in STATIC_STREAM_FIELDS})
        return prepared

    def forward(
        self,
        *,
        layout: Layout,
        timestep: Tensor,
        target_timestep: Tensor | None = None,
        **inputs,
    ) -> Dict[str, Tensor]:
        """Image velocity ``{"x_image": [image tokens of every sample, in_channels]}`` of one
        step, in packed sample order (conditional first).

        A text or reference stream whose ``_flux3_<stream>_tokens`` the call carries
        (``prepare_static_inputs``) is read as prepared; any other stream is computed here.
        """
        if target_timestep is not None:
            raise ValueError("FLUX.3-klein-base has no flow map; it takes no target_timestep")
        num_samples = len(layout[0][1])
        if num_samples not in (1, 2):
            raise ValueError(
                "the FLUX.3 sm_107 target's Klein Base mode runs one packed sample, or two for "
                f"classifier-free guidance, per call; got {num_samples}"
            )
        streams = {}
        for name, lengths in layout:
            if not any(lengths):
                continue
            prefix = f"_flux3_{name}_"
            if name != IMAGE and prefix + "tokens" in inputs:
                streams[name] = {field: inputs[prefix + field] for field in STATIC_STREAM_FIELDS}
                continue
            streams[name] = self._mode_stream(
                name, inputs, lengths, _rotary_emb(inputs, prefix), target=None, timestep=timestep
            )

        chunks, sample_bounds = self._joint_chunks(layout)

        def joint(field: str) -> Tensor:
            return torch.cat(
                [streams[name][field][:, start:end] for name, start, end in chunks], dim=1
            )

        combined = joint("tokens")
        mod = tuple(joint("single_" + field) for field in ("shift", "scale", "gate"))
        rotary_emb = _rotary_emb(inputs, "_flux3_joint_")
        for block in self.single_transformer_blocks:
            combined = block(combined, rotary_emb, mod, sample_bounds)

        vec = streams[IMAGE]["vec"]
        parts, offset = [], 0
        for name, start, end in chunks:
            if name == IMAGE:
                # Every sample has one image chunk, in sample order.
                row = len(parts)
                part = combined[:, offset : offset + end - start].contiguous()
                parts.append(self.norm_out(part, vec[row : row + 1]))
            offset += end - start
        if len(parts) == 1 and "copy_removals" in self.levers:
            # One sample (guidance 1): proj_out reads norm_out's output without the one-part
            # torch.cat copy. Two samples keep both parts: the guidance reads the second.
            return {"x_" + IMAGE: self.proj_out(parts[0])[0]}
        output = self.proj_out(torch.cat(parts, dim=1))[0]
        return {"x_" + IMAGE: output}
