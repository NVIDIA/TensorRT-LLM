# SPDX-FileCopyrightText: Copyright (c) 2026 Black Forest Labs, Inc.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FLUX.3-klein NVFP4 / sm_120 / tp1 denoiser (`Flux3KleinTransformer`).

The package is BFL's flux-3-image-klein, ``variants/nvfp4``: a flow-map joint image/text
DiT (hidden 3072, 24 heads of 128, MLP 9216) with five per-modality mode blocks for each
of ``image``, ``image_cond`` (i2i references) and text, then 28 joint single blocks over
``image | image_cond | text``; a Qwen3-VL text encoder and a KL image VAE. One prompt, no
CFG, no PAG.

**Precision layout.** The package's NVFP4 blocks (image.1-4, image_cond.0-4, single
0-23) and single_blocks.24-27 (BF16 in the package, quantized to NVFP4 W4A4 at load with a
unit activation scale) run the NVFP4 block route below. content_mode_blocks.image.0
(BF16 in the package) runs FP8 rowwise (per-channel weights quantized at load, per-token
activations). The text blocks, the embedders, the modulations and the final layer stay
BF16 (``F.linear`` under Inductor, cuBLAS).

**NVFP4 block** (one launch per step unless noted):
  1. LayerNorm + adaLN modulate + NVFP4 quantize (``adaln_nvfp4_quant``; the bf16 x_mod
     is not stored: QKV and gate_up read the NVFP4 activation alone);
  2. the QKV GEMM whose epilogue does per-head RMSNorm, RoPE (compact per-request
     table) and a static Q/K E4M3 scale, then V's E4M3 quantize (``qkv_rope_fp8``);
  3. per-tensor FP8 attention (G3 fmha) whose epilogue writes attn_out's NVFP4
     activation, with gate_up (SwiGLU + NVFP4 in the epilogue, v2w-permuted rows)
     forked onto an equal-priority side stream right after the FMHA is enqueued;
  4. down || attn_out with ``x + gate * (attn_out + down)`` in attn_out's epilogue
     (``lpt_pair_residual``).
The last single block computes only the final layer's rows: QKV and the FMHA K/V still
see every joint row, the FMHA runs on the image-row prefix, and gate_up and the tail run
at M = image rows.

**FP8R block** (image.0): fused LN + modulate + per-token E4M3; the FP8 rowwise QKV GEMM;
QK RMSNorm + RoPE + per-tensor E4M3 (dynamic Q/K amax); BF16-out G3 attention; gate_up
FP8R GEMM -> SwiGLU + E4M3; down || attn_out on two streams; the residual in Inductor.

**Step batching.** A flow-map text stream depends only on the prompt and each step's
target time, so the five text blocks run once per request over all N steps (M = N*T,
BF16 SDPA attention per step); the image stream's vec rows (time + target embeddings,
early/single modulations, final adaLN) run once per request at M = N. Each step's
transformer forward (captured as a CUDA graph per resolution and mode) runs emb_in, the
image (and i2i reference) mode blocks, the single blocks and the final layer.

**Numerics relative to the built-in pipeline**: FP8 E4M3 attention on every image/joint
block (static RMSNorm-bound Q/K scale on the NVFP4 blocks), NVFP4 W4A4 for
single_blocks.24-27, FP8 rowwise for image.0, and step-batched (reordered) text and vec
GEMMs. The accuracy gate (V1 vs V2 LPIPS on the same prompts, references and seeds)
certifies the whole.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tensorrt_llm._torch.modules.layer_norm import LayerNorm
from tensorrt_llm._torch.modules.swiglu import swiglu
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.fp8_attention_bf16_out import (
    fp8_attention_bf16_out,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.fp8_attention_nvfp4_out import (
    fp8_attention_nvfp4_out,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention.qknorm_rope_fp8 import (
    qknorm_rope_fp8,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm.gate_up_swiglu_nvfp4 import (
    allocate_outputs as gate_up_outputs,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm.gate_up_swiglu_nvfp4 import (
    gate_up_swiglu_nvfp4,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm.qkv_epi_fp8 import (
    build_rope_compact,
    qkv_epi_fp8,
)

# V1 import (listed in tests/unittest/_torch/visual_gen/modeling_v2/flux3/test_flux3_v1_dependencies.py):
# the packed layout type, shared with V1's pack().
from tensorrt_llm._torch.visual_gen.models.flux3.packed import Layout
from tensorrt_llm.logger import logger

from ..ops.attention.fp8_attention_nvfp4_out_q_rows import fp8_attention_nvfp4_out_q_rows
from ..ops.gemm.fp8r_gemm import fp8r_gemm
from ..ops.gemm.pair_residual import nvfp4_pair_residual
from ..ops.norm.adaln_nvfp4 import adaln_nvfp4
from ..ops.norm.fp8r_adaln_quant import fp8r_adaln_quant
from ..ops.quantization.fp8r_quantize import fp8r_quantize
from ..ops.quantization.swiglu_fp8r_quant import swiglu_fp8r_quant

_SM = (12, 0)

# Each constant below is a property of this target's path, not a knob.

#: txt_mode_blocks run QKV as one GEMM on cat([wq, wk, wv]) at exactly this many rows
#: (16 steps x T = 80). Bitwise the three GEMMs at every M = 16*T, T = 80..960; measured
#: faster only here (-30.5 us/block) and slower at M = 2560.
_TEXT_QKV_FUSED_ROWS = 1280
#: The last single block's kept row count must be a multiple of this (the NVFP4-out FMHA's
#: row blocks and the tail's GEMM M tiles); otherwise it runs on every row.
_LAST_BLOCK_ROWS_MULTIPLE = 256
#: Time embedding width.
_TIME_DIM = 256

# Step-invariant transformer.forward kwargs: built eagerly once per request (fresh tensors,
# never written in place), so a graph replay skips their copy after the first step.
GRAPH_REUSABLE_INPUTS = frozenset(
    {
        f"_flux3_{stream}_{table}"
        for stream in ("image", "image_cond", "joint")
        for table in ("rope_tab", "rope_idx")
    }
    | {
        "_flux3_image_cos_sin",
        "_flux3_joint_select",
        "_flux3_joint_index",
        "_flux3_image_positions",
        "_flux3_image_cond_vec",
        "x_image_cond",
    }
)


def _rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    """FLUX.3's 2x2 rotation matrices of one axis, fp64 -> fp32."""
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos.to(torch.float64), omega)
    cos, sin = torch.cos(out), torch.sin(out)
    out = torch.stack([cos, -sin, sin, cos], dim=-1)
    out = out.reshape(*out.shape[:-1], 2, 2)
    return out.float()


def _pos_embed(ids: Tensor, axes_dim: tuple[int, ...], theta: int) -> Tensor:
    """[1, L, 4] ids -> pe [1, 1, L, head_dim / 2, 2, 2]."""
    emb = torch.cat([_rope(ids[..., i], axes_dim[i], theta) for i in range(len(axes_dim))], dim=-3)
    return emb.unsqueeze(1)


def _pe_to_cos_sin(pe: Tensor) -> tuple[Tensor, Tensor]:
    """pe [1, 1, L, head_dim / 2, 2, 2] -> (cos, sin) each [1, L, 1, head_dim] fp32."""
    cos = pe[..., 0, 0].repeat_interleave(2, dim=-1)
    sin = pe[..., 1, 0].repeat_interleave(2, dim=-1)
    return cos.transpose(1, 2).contiguous(), sin.transpose(1, 2).contiguous()


def _cos_sin_table(cos: Tensor, sin: Tensor) -> Tensor:
    """The fused QK-norm + RoPE kernels' FP32 [rows, 128] table: the cos half, then the sin
    half (every other column of the repeat-interleaved cos / sin)."""
    table = torch.cat((cos.reshape(-1, 128)[:, ::2], sin.reshape(-1, 128)[:, ::2]), dim=-1)
    return table.float().contiguous()


def _timestep_embedding(t: Tensor, dim: int, out_dtype: torch.dtype) -> Tensor:
    t = 1000.0 * t
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half
    )
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return embedding.to(out_dtype)


def _apply_rotary_emb(x: Tensor, freqs_cos: Tensor, freqs_sin: Tensor) -> Tensor:
    freqs_cos = freqs_cos.to(x.dtype)
    freqs_sin = freqs_sin.to(x.dtype)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def _bf16(*shape: int) -> Tensor:
    return torch.empty(*shape, dtype=torch.bfloat16)


@lru_cache(maxsize=8)
def _gate_up_stream(device_index: int, priority: int) -> torch.cuda.Stream:
    """gate_up's side stream, at the priority of the stream that forks it."""
    return torch.cuda.Stream(device_index, priority=priority)


@lru_cache(maxsize=8)
def _tail_pair_stream(device_index: int) -> torch.cuda.Stream:
    """The FP8R block's attn_out stream (default priority)."""
    return torch.cuda.Stream(device_index)


@torch.library.custom_op(
    "vg_flux3::attention_nvfp4_out_gate_up", mutates_args=(), device_types="cuda"
)
def _attention_nvfp4_out_gate_up(
    qkv8: Tensor,
    qkv8_scales: Tensor,
    heads: int,
    q_rows: int,
    out_act_global: Tensor,
    up_act: Tensor,
    up_act_sf: Tensor,
    up_weight: Tensor,
    up_weight_sf: Tensor,
    up_alpha: Tensor,
    down_act_global: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """FP8 attention writing attn_out's NVFP4 activation, with the block's gate_up beside it.

    Order (fmha_first): gate_up's outputs are allocated on the current stream, the side
    stream waits on the current one, the FMHA is enqueued, then gate_up on the side stream,
    then the current stream waits on the side stream. gate_up's CTAs fill the FMHA's last
    wave. Returns (fp4 [1, S, W/2], sf, packed gate_up [M, I/2], packed sf); q_rows > 0
    runs the FMHA on the Q-row prefix [0, q_rows) (only those fp4 rows and SF row blocks are
    defined) and gate_up on the first q_rows rows of its activation.
    """
    device = qkv8.device
    rows = qkv8.shape[1]
    up_rows = q_rows if q_rows > 0 else rows
    if q_rows > 0:
        # The leading q_rows / 128 row blocks of the flat 128x4 scale layout.
        up_cols = (up_act.shape[-1] * 2 // 16 + 3) // 4 * 4
        up_act, up_act_sf = up_act[:q_rows], up_act_sf.reshape(-1)[: q_rows * up_cols]
    up_act = up_act.contiguous()
    packed, packed_sf = gate_up_outputs(up_rows, up_weight.shape[0], device)
    current = torch.cuda.current_stream(device)
    side = _gate_up_stream(device.index, current.priority)
    side.wait_stream(current)
    if q_rows > 0:
        fp4, sf = fp8_attention_nvfp4_out_q_rows(
            qkv8, qkv8_scales, 1, heads, out_act_global, min(q_rows, rows)
        )
    else:
        fp4, sf = fp8_attention_nvfp4_out(qkv8, qkv8_scales, 1, heads, out_act_global)
    with torch.cuda.stream(side):
        packed, packed_sf = gate_up_swiglu_nvfp4(
            up_act, up_weight, up_act_sf, up_weight_sf, up_alpha, down_act_global, packed, packed_sf
        )
    current.wait_stream(side)
    return fp4, sf, packed, packed_sf


@_attention_nvfp4_out_gate_up.register_fake
def _(
    qkv8,
    qkv8_scales,
    heads,
    q_rows,
    out_act_global,
    up_act,
    up_act_sf,
    up_weight,
    up_weight_sf,
    up_alpha,
    down_act_global,
):
    _, rows, width = qkv8.shape
    up_rows = q_rows if q_rows > 0 else rows
    padded = (rows + 127) // 128 * 128
    up_padded = (up_rows + 127) // 128 * 128
    hidden = up_weight.shape[0] // 2
    return (
        qkv8.new_empty((1, rows, width // 2), dtype=torch.uint8),
        qkv8.new_empty((padded * ((width // 16 + 3) // 4 * 4),), dtype=torch.uint8),
        qkv8.new_empty((up_rows, hidden // 2), dtype=torch.uint8),
        qkv8.new_empty((up_padded * ((hidden // 16 + 3) // 4 * 4),), dtype=torch.uint8),
    )


@torch.library.custom_op("vg_flux3::fp8r_out_pair", mutates_args=(), device_types="cuda")
def _fp8r_out_pair(
    down_data: Tensor,
    down_scales: Tensor,
    down_weight: Tensor,
    down_weight_scale: Tensor,
    attn: Tensor,
    attn_weight: Tensor,
    attn_weight_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    """(attn_out(attn), down(hidden)) of the FP8R block: down on the current stream, attn_out
    (per-token quantize + GEMM) on the side stream."""
    device = attn.device
    current = torch.cuda.current_stream(device)
    side = _tail_pair_stream(device.index)
    side.wait_stream(current)
    down = fp8r_gemm(down_data, down_weight, down_scales, down_weight_scale)
    with torch.cuda.stream(side):
        data, scales = fp8r_quantize(attn)
        attn_y = fp8r_gemm(
            data.contiguous(),
            attn_weight,
            scales.float().reshape(-1).contiguous(),
            attn_weight_scale,
        )
    current.wait_stream(side)
    # attn_y was allocated on the side stream; keep its block until the current stream is done.
    attn_y.record_stream(current)
    return attn_y, down


@_fp8r_out_pair.register_fake
def _(down_data, down_scales, down_weight, down_weight_scale, attn, attn_weight, attn_weight_scale):
    return (
        attn.new_empty((attn.shape[0], attn_weight.shape[0]), dtype=torch.bfloat16),
        attn.new_empty((down_data.shape[0], down_weight.shape[0]), dtype=torch.bfloat16),
    )


class _Linear(nn.Module):
    """A bias-free BF16 projection (``F.linear``, cuBLAS)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.register_buffer("weight", _bf16(out_features, in_features))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight)


class _MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.in_layer = _Linear(in_dim, hidden)
        self.out_layer = _Linear(hidden, hidden)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.silu(self.in_layer(x)))


class _Modulation(nn.Module):
    """vec -> (shift, scale, gate) rows."""

    def __init__(self, hidden: int):
        super().__init__()
        self.lin = _Linear(hidden, 3 * hidden)

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        out = self.lin(F.silu(vec))
        if out.ndim == 2:
            out = out[:, None, :]
        shift, scale, gate = out.chunk(3, dim=-1)
        return shift, scale, gate


class _FinalLayer(nn.Module):
    """final_layer.image: LayerNorm + adaLN modulate + linear (compiled)."""

    def __init__(self, hidden: int, out_channels: int, eps: float):
        super().__init__()
        self.norm_final = LayerNorm(
            hidden_size=hidden, eps=eps, has_weights=False, has_bias=False, dtype=torch.bfloat16
        )
        self.linear = _Linear(hidden, out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), _Linear(hidden, 2 * hidden))

    def forward(self, x: Tensor, mod: Tensor) -> Tensor:
        shift, scale = mod.chunk(2, dim=-1)
        x = (1 + scale) * self.norm_final(x) + shift
        return self.linear(x)


class _TextBlock(nn.Module):
    """txt_mode_blocks.<i>, BF16; run once per request over every step (``steps`` equal
    segments of ``length`` rows), compiled. Attention is BF16 SDPA per segment."""

    def __init__(self, hidden: int, heads: int, mlp_hidden: int, eps: float):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.eps = eps
        for name in ("wq", "wk", "wv"):
            self.register_buffer(name, _bf16(hidden, hidden))
        # cat([wq, wk, wv]) for the _TEXT_QKV_FUSED_ROWS GEMM (weights.py).
        self.register_buffer("wqkv", _bf16(3 * hidden, hidden))
        self.register_buffer("w_out", _bf16(hidden, hidden))
        self.register_buffer("w_gate_up", _bf16(2 * mlp_hidden, hidden))  # [gate | up]
        self.register_buffer("w_down", _bf16(hidden, mlp_hidden))
        self.register_buffer("norm_q", _bf16(self.head_dim))
        self.register_buffer("norm_k", _bf16(self.head_dim))
        self.pre_norm = LayerNorm(
            hidden_size=hidden, eps=eps, has_weights=False, has_bias=False, dtype=torch.bfloat16
        )

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
        steps: int,
        length: int,
    ) -> Tensor:
        x_mod = (1 + scale) * self.pre_norm(x) + shift
        b = x_mod.shape[0]
        width = self.heads * self.head_dim
        if x_mod.numel() == _TEXT_QKV_FUSED_ROWS * x_mod.shape[-1]:
            q, k, v = F.linear(x_mod, self.wqkv, None).split([width, width, width], dim=-1)
        else:
            q, k, v = F.linear(x_mod, self.wq), F.linear(x_mod, self.wk), F.linear(x_mod, self.wv)
        q = q.view(b, -1, self.heads, self.head_dim)
        k = k.view(b, -1, self.heads, self.head_dim)
        v = v.view(b, -1, self.heads, self.head_dim)
        q, k = q.float(), k.float()
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps) * self.norm_q.float()
        k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + self.eps) * self.norm_k.float()
        q = _apply_rotary_emb(q, cos, sin).to(v.dtype)
        k = _apply_rotary_emb(k, cos, sin).to(v.dtype)
        q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
        # Equal segments are independent batch rows: [steps, length, H, D].
        qs, ks, vs = (
            t.view(steps, length, t.shape[-1]).view(steps, -1, self.heads, self.head_dim)
            for t in (q, k, v)
        )
        qs, ks, vs = qs.contiguous(), ks.contiguous(), vs.contiguous()
        out = F.scaled_dot_product_attention(
            qs.transpose(1, 2),
            ks.transpose(1, 2),
            vs.transpose(1, 2),
            is_causal=False,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        attn = out.transpose(1, 2).flatten(2).reshape_as(q)
        mlp_shape = x_mod.shape
        mlp_input = x_mod.reshape(-1, mlp_shape[-1])
        mlp_out = F.linear(swiglu(F.linear(mlp_input, self.w_gate_up)), self.w_down)
        mlp_out = mlp_out.reshape(*mlp_shape[:-1], -1)
        output = F.linear(attn, self.w_out) + mlp_out
        return x + gate * output


def _nvfp4_linear_buffers(
    module: nn.Module, name: str, rows: int, k: int, alphas: int = 1, act_global: bool = True
):
    """Declare one prepared NVFP4 projection: E2M1 weight [rows, k/2], 128x4-swizzled E4M3
    scales (flat), alpha(s) = input global scale x weight global scale and, where a kernel
    quantizes this projection's input, that activation's global scale (1 / input global
    scale). weights.py fills them."""
    module.register_buffer(f"{name}_weight", torch.empty(rows, k // 2, dtype=torch.uint8))
    sf = (rows + 127) // 128 * 128 * ((k // 16 + 3) // 4 * 4)
    module.register_buffer(f"{name}_weight_sf", torch.empty(sf, dtype=torch.uint8))
    module.register_buffer(f"{name}_alpha", torch.empty(alphas, dtype=torch.float32))
    if act_global:
        module.register_buffer(f"{name}_act_global", torch.empty(1, dtype=torch.float32))


class _NVFP4Block(nn.Module):
    """An NVFP4 block's weights and body (see the module docstring), compiled.

    ``select`` is None for a mode block (shift/scale/gate are [1, 1, D] rows) and the joint
    row picker for a single block ([1, S, 1] bool for two chunks, uint8 chunk number for
    three; shift/scale/gate are [1, K, D] tables).
    """

    def __init__(self, hidden: int, heads: int, mlp_hidden: int, eps: float):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.eps = eps
        self.sm_scale = 1.0 / math.sqrt(self.head_dim)
        # qkv: [q ; k ; v] rows, one alpha per plane.
        _nvfp4_linear_buffers(self, "qkv", 3 * hidden, hidden, alphas=3, act_global=False)
        # gate_up: [up, gate] row pairs, then the v2w row permutation (its SwiGLU epilogue).
        _nvfp4_linear_buffers(self, "gate_up", 2 * mlp_hidden, hidden)
        _nvfp4_linear_buffers(self, "down", hidden, mlp_hidden)
        _nvfp4_linear_buffers(self, "out", hidden, hidden)
        self.register_buffer("norm_q", _bf16(self.head_dim))
        self.register_buffer("norm_k", _bf16(self.head_dim))
        # nvfp4_pair_residual's zero-filled workspace, shared by every block; the pipeline
        # sets it after load (allocated outside graph capture).
        self.pair_workspace: Tensor | None = None

    def _qkv_attention(self, x, shift, scale, select, rope_tab, rope_idx, q_rows):
        # LayerNorm (unit affine) + modulate + NVFP4; the bf16 x_mod is not stored: QKV and
        # gate_up read only this activation (one global scale for both, checked at load).
        act, act_sf = adaln_nvfp4(x, select, scale, shift, self.gate_up_act_global, self.eps)
        # keep_v=False: nothing reads the BF16 v plane (no PAG); its L2 lines are dropped.
        qkv8, qkv8_scales, _ = qkv_epi_fp8(
            act,
            self.qkv_weight,
            act_sf,
            self.qkv_weight_sf,
            self.qkv_alpha,
            self.norm_q,
            self.norm_k,
            rope_tab,
            rope_idx,
            self.sm_scale,
            False,
        )
        return _attention_nvfp4_out_gate_up(
            qkv8,
            qkv8_scales,
            self.heads,
            q_rows,
            self.out_act_global,
            act,
            act_sf,
            self.gate_up_weight,
            self.gate_up_weight_sf,
            self.gate_up_alpha,
            self.down_act_global,
        )

    def _tail(self, fp4, sf, packed, packed_sf, x, gate, select):
        """x + gate[select] * (attn_out(fp4) + down(packed)), one launch."""
        out = nvfp4_pair_residual(
            packed,
            self.down_weight,
            packed_sf,
            self.down_weight_sf,
            self.down_alpha,
            fp4.reshape(-1, fp4.shape[-1]),
            self.out_weight,
            sf,
            self.out_weight_sf,
            self.out_alpha,
            x,
            gate,
            select,
            self.pair_workspace,
        )
        return out.reshape(x.shape)

    def _block(self, x, shift, scale, gate, select, rope_tab, rope_idx) -> Tensor:
        fp4, sf, packed, packed_sf = self._qkv_attention(
            x, shift, scale, select, rope_tab, rope_idx, 0
        )
        return self._tail(fp4, sf, packed, packed_sf, x, gate, select)


# One subclass per call form, each with its own forward code object (so its own compile
# cache).


class _NVFP4ModeBlock(_NVFP4Block):
    """content_mode_blocks.image.1-4 and image_cond.0-4: [1, 1, D] modulation rows."""

    def forward(
        self,
        x: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
        rope_tab: Tensor,
        rope_idx: Tensor,
    ) -> Tensor:
        return self._block(x, shift, scale, gate, None, rope_tab, rope_idx)


class _NVFP4SingleBlock(_NVFP4Block):
    """single_blocks.0-26: [1, K, D] modulation tables and the joint row picker."""

    def forward(
        self,
        x: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
        select: Tensor,
        rope_tab: Tensor,
        rope_idx: Tensor,
    ) -> Tensor:
        return self._block(x, shift, scale, gate, select, rope_tab, rope_idx)


class _LastNVFP4Block(_NVFP4Block):
    """single_blocks[-1]: only rows [0, keep_rows) of the joint stream are read after it (the
    image rows, first). The head, QKV and the FMHA's K/V cover every row; the FMHA's Q rows,
    gate_up and the tail cover the first keep_rows. Bitwise those rows of the full block.
    Its own forward code object, so its compile cache stays apart from the other blocks'."""

    def forward(
        self,
        x: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
        select: Tensor,
        rope_tab: Tensor,
        rope_idx: Tensor,
        keep_rows: int,
    ) -> Tensor:
        if keep_rows <= 0:
            return self._block(x, shift, scale, gate, select, rope_tab, rope_idx)
        n = keep_rows
        fp4, sf, packed, packed_sf = self._qkv_attention(
            x, shift, scale, select, rope_tab, rope_idx, n
        )
        # The attention output's first n rows: fp4 rows and the leading n / 128 SF row blocks.
        out_cols = (fp4.shape[-1] * 2 // 16 + 3) // 4 * 4
        return self._tail(
            fp4[:, :n], sf[: n * out_cols], packed, packed_sf, x[:, :n], gate, select[:, :n]
        )


class _FP8RBlock(nn.Module):
    """content_mode_blocks.image.0: FP8 rowwise (see the module docstring), compiled."""

    def __init__(self, hidden: int, heads: int, mlp_hidden: int, eps: float):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.eps = eps
        self.sm_scale = 1.0 / math.sqrt(self.head_dim)
        e4m3 = torch.float8_e4m3fn
        for name, rows, k in (
            ("qkv", 3 * hidden, hidden),  # [q ; k ; v]
            ("gate_up", 2 * mlp_hidden, hidden),  # [gate | up]
            ("down", hidden, mlp_hidden),
            ("out", hidden, hidden),
        ):
            self.register_buffer(f"{name}_weight", torch.empty(rows, k, dtype=e4m3))
            self.register_buffer(f"{name}_weight_scale", torch.empty(rows, dtype=torch.float32))
        self.register_buffer("norm_q", _bf16(self.head_dim))
        self.register_buffer("norm_k", _bf16(self.head_dim))

    def forward(
        self,
        x: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
        cos_sin: Tensor,
        positions: Tensor,
    ) -> Tensor:
        # LayerNorm (unit affine) + modulate + per-token E4M3; the bf16 x_mod is not stored:
        # QKV and gate_up read only its E4M3 rows.
        data, scales = fp8r_adaln_quant(x, shift, scale, self.eps)
        data = data.contiguous()
        scales = scales.float().reshape(-1).contiguous()
        batch = x.shape[0]
        gemm = fp8r_gemm(data, self.qkv_weight, scales, self.qkv_weight_scale)
        width = gemm.shape[1] // 3
        # Dynamic Q/K amax; the GEMM output's columns are undefined afterwards (L2 discard).
        qkv8, qkv8_scales = qknorm_rope_fp8(
            gemm[:, :width],
            gemm[:, width : 2 * width],
            gemm[:, 2 * width :],
            self.norm_q,
            self.norm_k,
            cos_sin,
            positions,
            self.sm_scale,
        )
        attn = fp8_attention_bf16_out(qkv8, qkv8_scales, batch, self.heads).flatten(2)
        hidden, hidden_scales = swiglu_fp8r_quant(
            fp8r_gemm(data, self.gate_up_weight, scales, self.gate_up_weight_scale)
        )
        attn_y, mlp_y = _fp8r_out_pair(
            hidden,
            hidden_scales,
            self.down_weight,
            self.down_weight_scale,
            attn.reshape(-1, attn.shape[-1]).contiguous(),
            self.out_weight,
            self.out_weight_scale,
        )
        output = attn_y.reshape(*attn.shape[:-1], -1) + mlp_y.reshape(*x.shape[:-1], -1)
        return x + gate * output


class Flux3KleinTransformer(nn.Module):
    """The DiT. ``forward`` is one denoise step (graph-captured); ``prepare_request`` and
    ``prepare_text_steps`` / ``prepare_image_steps`` run once per request, eagerly."""

    def __init__(self, pretrained_config):
        super().__init__()
        p = pretrained_config
        hidden, heads = p.hidden_size, p.num_heads
        mlp_hidden = int(hidden * p.mlp_ratio)
        eps = getattr(p, "eps", 1e-6)
        self.hidden = hidden
        self.heads = heads
        self.axes_dim = tuple(p.axes_dim)
        self.theta = p.theta
        self.context_in_dim = p.context_in_dim
        self.in_channels = dict(p.in_channels)
        image_ch = self.in_channels["image"]

        self.emb_in = nn.ModuleDict({m: _Linear(c, hidden) for m, c in self.in_channels.items()})
        self.txt_in = _Linear(p.context_in_dim, hidden)
        self.time_in = _MLPEmbedder(_TIME_DIM, hidden)
        self.ref_time_in = _MLPEmbedder(_TIME_DIM, hidden)
        modes = (*sorted(self.in_channels), "txt")
        self.early_stream_modulations = nn.ModuleDict({m: _Modulation(hidden) for m in modes})
        self.single_stream_modulations = nn.ModuleDict({m: _Modulation(hidden) for m in modes})

        block = (hidden, heads, mlp_hidden, eps)
        # image.0 is the FP8R block; image.1-4 and every image_cond block NVFP4.
        self.image_blocks = nn.ModuleList(
            [_FP8RBlock(*block)] + [_NVFP4ModeBlock(*block) for _ in range(p.depth - 1)]
        )
        self.cond_blocks = nn.ModuleList([_NVFP4ModeBlock(*block) for _ in range(p.depth)])
        self.text_blocks = nn.ModuleList([_TextBlock(*block) for _ in range(p.depth)])
        self.single_blocks = nn.ModuleList(
            [_NVFP4SingleBlock(*block) for _ in range(p.depth_single_blocks - 1)]
            + [_LastNVFP4Block(*block)]
        )
        self.final_layer = _FinalLayer(hidden, image_ch, eps)
        self._logged_keep_rows: set = set()

    def _stream_tables(self, prepared: dict, prefix: str, cos: Tensor, sin: Tensor) -> None:
        """The NVFP4 blocks' compact RoPE table (rope_tab, rope_idx); image.0 (FP8R) also
        reads the full fp32 cos|sin table."""
        table = _cos_sin_table(cos, sin)
        if prefix == "_flux3_image_":
            prepared[prefix + "cos_sin"] = table
        prepared[prefix + "rope_tab"], prepared[prefix + "rope_idx"] = build_rope_compact(table)

    def prepare_request(self, inputs: dict, layout: Layout) -> dict:
        """The per-request RoPE tables, joint row picker and positions (forward kwargs), plus
        the text cos / sin the step-batched text stream reads."""
        prepared, positions = {}, {}
        lengths = dict(layout)
        for name, stream_lengths in layout:
            if not any(stream_lengths):
                continue
            pe = _pos_embed(inputs["x_" + name + "_ids"].unsqueeze(0), self.axes_dim, self.theta)
            positions[name] = pe
            cos, sin = _pe_to_cos_sin(pe)
            if name == "text":
                prepared["text_cos"], prepared["text_sin"] = cos, sin
            else:
                self._stream_tables(prepared, f"_flux3_{name}_", cos, sin)
        # Joint order: image | image_cond | text (the layout's sorted stream names).
        chunks = [name for name, stream_lengths in layout if any(stream_lengths)]
        pe = torch.cat([positions[name] for name in chunks], dim=2)
        self._stream_tables(prepared, "_flux3_joint_", *_pe_to_cos_sin(pe))
        device = pe.device
        if len(chunks) == 2:
            # Bool [1, S, 1]: True on the second chunk's rows.
            first, total = lengths[chunks[0]][0], sum(lengths[c][0] for c in chunks)
            prepared["_flux3_joint_select"] = (torch.arange(total, device=device) >= first).view(
                1, total, 1
            )
        else:
            # u8 [1, S, 1]: the chunk number of every row.
            starts, total = [], 0
            for name in chunks:
                starts.append(total)
                total += lengths[name][0]
            ar = torch.arange(total, device=device)
            index = torch.zeros(total, dtype=torch.uint8, device=device)
            for boundary in starts[1:]:
                index += (ar >= boundary).to(torch.uint8)
            prepared["_flux3_joint_index"] = index.view(1, total, 1)
        prepared["_flux3_image_positions"] = torch.arange(
            lengths["image"][0], device=device, dtype=torch.int64
        )
        return prepared

    def prepare_text_steps(
        self,
        x_text: Tensor,
        text_timesteps: Tensor,
        ref: Tensor,
        text_cos: Tensor,
        text_sin: Tensor,
    ) -> dict:
        """The text stream for every step at once: txt_mode_blocks at M = N*T.

        A flow-map text stream depends only on the prompt and step i's target time (``ref``,
        [N, D]), so step i's text tokens and single_* rows are f(ctx, targets[i]). Returns
        [1, N*T, D] tokens and [1, N, D] single_* rows.
        """
        steps, length = ref.shape[0], x_text.shape[0]
        vec = self.time_in(_timestep_embedding(text_timesteps[:1], _TIME_DIM, x_text.dtype))
        vec = (vec + ref).unsqueeze(0)  # [1, N, D]
        early = self.early_stream_modulations["txt"](vec)
        single = self.single_stream_modulations["txt"](vec)

        def per_token(rows: Tensor) -> Tensor:
            return (
                rows[0]
                .unsqueeze(1)
                .expand(steps, length, rows.shape[-1])
                .reshape(1, steps * length, rows.shape[-1])
            )

        # txt_in does not depend on the step: once at M = T, repeated.
        tokens = self.txt_in(x_text).unsqueeze(0).repeat(1, steps, 1)
        shift, scale, gate = (per_token(rows) for rows in early)
        cos, sin = text_cos.repeat(1, steps, 1, 1), text_sin.repeat(1, steps, 1, 1)
        for block in self.text_blocks:
            tokens = block(tokens, cos, sin, shift, scale, gate, steps, length)
        return {"tokens": tokens, "single": single}

    def prepare_image_steps(self, image_timesteps: Tensor, ref: Tensor, dtype) -> dict:
        """The image stream's vec rows for every step at once (M = N): early / single
        modulations and the final layer's adaLN row, laid out [N, 1, 1, *]."""
        steps = image_timesteps.shape[0]
        vec = self.time_in(_timestep_embedding(image_timesteps, _TIME_DIM, dtype))
        vec = (vec + ref).unsqueeze(0)  # [1, N, D]
        rows = {}
        for stage, modules in (
            ("early", self.early_stream_modulations),
            ("single", self.single_stream_modulations),
        ):
            module = modules["image"]
            out = module.lin(F.silu(vec))
            rows[stage] = out.reshape(steps, 1, 1, out.shape[-1])
        mod = self.final_layer.adaLN_modulation(vec)
        rows["final"] = mod.reshape(steps, 1, 1, mod.shape[-1])
        return rows

    def ref_rows(self, targets: Tensor) -> Tensor:
        """ref_time_in(targets) [N, D]: each step's target-time embedding."""
        return self.ref_time_in(_timestep_embedding(targets, _TIME_DIM, targets.dtype))

    def forward(
        self,
        *,
        layout: Layout,
        x_image: Tensor,
        _flux3_image_step_early: Tensor,
        _flux3_image_step_single: Tensor,
        _flux3_image_step_final: Tensor,
        _flux3_text_step_tokens: Tensor,
        _flux3_text_step_single_shift: Tensor,
        _flux3_text_step_single_scale: Tensor,
        _flux3_text_step_single_gate: Tensor,
        _flux3_image_cos_sin: Tensor,
        _flux3_image_rope_tab: Tensor,
        _flux3_image_rope_idx: Tensor,
        _flux3_image_positions: Tensor,
        _flux3_joint_rope_tab: Tensor,
        _flux3_joint_rope_idx: Tensor,
        _flux3_joint_select: Tensor | None = None,
        _flux3_joint_index: Tensor | None = None,
        x_image_cond: Tensor | None = None,
        _flux3_image_cond_vec: Tensor | None = None,
        _flux3_image_cond_rope_tab: Tensor | None = None,
        _flux3_image_cond_rope_idx: Tensor | None = None,
        timesteps_ref: Tensor | None = None,
    ) -> Tensor:
        """Step i's velocity [n, C] for the image rows."""
        lengths = dict(layout)
        n = lengths["image"][0]

        # Image stream: only emb_in runs per step; its rows come from prepare_image_steps.
        image = self.emb_in["image"](x_image).unsqueeze(0)
        shift, scale, gate = _flux3_image_step_early.chunk(3, dim=-1)
        # image.0 is the FP8R block (_FP8RBlock), image.1-4 NVFP4.
        image = self.image_blocks[0](
            image, shift, scale, gate, _flux3_image_cos_sin, _flux3_image_positions
        )
        for block in self.image_blocks[1:]:
            image = block(image, shift, scale, gate, _flux3_image_rope_tab, _flux3_image_rope_idx)
        streams = [(image, _flux3_image_step_single.chunk(3, dim=-1))]

        if x_image_cond is not None:
            # i2i reference stream, per step: its vec carries the step's target time.
            target = timesteps_ref.to(torch.bfloat16)
            ref = self.ref_rows(target)
            vec = _flux3_image_cond_vec + torch.stack([ref[0]]).unsqueeze(0)  # [1, 1, D]
            early = self.early_stream_modulations["image_cond"](vec)
            single = self.single_stream_modulations["image_cond"](vec)
            cond = self.emb_in["image_cond"](x_image_cond).unsqueeze(0)
            for block in self.cond_blocks:
                cond = block(cond, *early, _flux3_image_cond_rope_tab, _flux3_image_cond_rope_idx)
            streams.append((cond, single))

        streams.append(
            (
                _flux3_text_step_tokens,
                (
                    _flux3_text_step_single_shift,
                    _flux3_text_step_single_scale,
                    _flux3_text_step_single_gate,
                ),
            )
        )

        # Joint stream: [1, K, D] modulation tables (one broadcast row per chunk) and the
        # per-row chunk picker.
        combined = torch.cat([tokens for tokens, _ in streams], dim=1)
        shift, scale, gate = (
            torch.cat([rows[field] for _, rows in streams], dim=1) for field in range(3)
        )
        select = _flux3_joint_select if _flux3_joint_select is not None else _flux3_joint_index
        rows = combined.shape[1]
        keep_rows = n if (0 < n < rows and n % _LAST_BLOCK_ROWS_MULTIPLE == 0) else 0
        last = len(self.single_blocks) - 1
        for index, block in enumerate(self.single_blocks):
            args = (
                combined,
                shift,
                scale,
                gate,
                select,
                _flux3_joint_rope_tab,
                _flux3_joint_rope_idx,
            )
            combined = block(*args, keep_rows) if index == last else block(*args)
        if keep_rows:
            if combined.shape[1] != keep_rows:
                raise RuntimeError(
                    f"last single block returned {combined.shape[1]} rows, expected {keep_rows}"
                )
            key = (rows, keep_rows)
            if key not in self._logged_keep_rows:
                self._logged_keep_rows.add(key)
                logger.info(
                    f"FLUX.3 single_blocks.{last}: kept the image rows [0, {keep_rows}) of "
                    f"S={rows}; the tail runs at M={keep_rows}"
                )
        part = combined[:, :n].contiguous()
        # No single-part cat copy. Restride the B=1 view so its batch stride is n*D, not the
        # joint length's: the compiled final layer's guards then ignore the text length.
        tokens = part[0].unsqueeze(0)
        return self.final_layer(tokens, _flux3_image_step_final)[0]
