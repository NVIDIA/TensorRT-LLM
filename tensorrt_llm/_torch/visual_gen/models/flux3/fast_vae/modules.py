# SPDX-FileCopyrightText: Copyright (c) 2026 Black Forest Labs, Inc.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX 3 VAE encoder / decoder modules of the ``exact`` and ``fp8`` modes.

The module tree follows the Black Forest Labs package (``encoder.down.{i}.block.{j}``,
``decoder.up.{i}``, ``mid.block_1`` / ``attn_1``); ``DIFFUSERS_KEY_MAP`` maps it onto the
Diffusers ``AutoencoderKLFlux2`` state_dict, and ``load_from_diffusers`` checks that the
two key sets match exactly in both directions.

Encoder (both modes; reference images): FP32, run on channels_last weights. GroupNorm from
per-channel statistics, FP32 mid-block attention (``scaled_dot_product_attention`` on FP32
operands, as Diffusers runs it).

Exact decoder: FP32 throughout. Each upsample (nearest-2x + 3x3 conv) is one stride-2
``conv_transpose2d`` with the sub-pixel weight (fp64 tap sums, rounded once to FP32), and
the last block's residual add, norm_out, swish and conv_out are one Triton kernel
(split-TF32 dots, FP32-level error).

FP8 decoder: a BF16 trunk with conv_out (and the output pixels) in FP32;
  - every ResnetBlock conv1 / conv2 (28 convs) an E4M3 cuDNN conv whose epilogue adds the
    bias and the residual (per-Cout weight scales, per-tensor activation scale from the
    GroupNorm + swish prologue); a 1x1 shortcut runs bias-free and its bias joins conv2's
    as one FP32 epilogue bias;
  - the mid-block attention as the split E4M3 kernel pair (V quantized per channel);
  - each upsample as one stride-2 BF16 cuDNN dgrad with an FP32 bias epilogue;
  - the same fused tail as the exact decoder, on BF16 inputs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import ops

# The packaged VAE's architecture.
IN_CHANNELS = 3
CH = 128
OUT_CH = 3
CH_MULT = (1, 2, 4, 4)
NUM_RES_BLOCKS = 2
Z_CHANNELS = 32
NUM_GROUPS = 32
GN_EPS = 1e-6

FP8 = torch.float8_e4m3fn
QMAX = 448.0
# |min_t swish(t)| = 0.2784645... (at t = -1.27846), rounded UP so the bound holds.
SWISH_NEG_BOUND = 0.2784646


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


# --------------------------------------------------------------------------- GroupNorm
def _group_stats(x: Tensor, num_groups: int, eps: float) -> tuple[Tensor, Tensor]:
    """FP32 per-channel ``(mean, rstd)`` ``[N, C]`` of each channel's group.

    Each channel's population mean / variance over the spatial axes is reduced first (a
    coalesced reduction on channels_last activations); a group's statistics are combined
    exactly from its C/G equal-count channels:
    ``mean_g = mean_c(mean_c)``, ``var_g = mean_c(var_c) + mean_c((mean_c - mean_g)^2)``.
    """
    n, c = x.shape[:2]
    g = num_groups
    red = tuple(range(2, x.dim()))
    var_c, mean_c = torch.var_mean(x.to(torch.float32), dim=red, correction=0)
    mean_c = mean_c.view(n, g, c // g)
    var_c = var_c.view(n, g, c // g)
    mean_g = mean_c.mean(-1, keepdim=True)
    var_g = var_c.mean(-1, keepdim=True) + (mean_c - mean_g).square().mean(-1, keepdim=True)
    rstd_g = torch.rsqrt(var_g + eps)
    mean = mean_g.expand(n, g, c // g).reshape(n, c)
    rstd = rstd_g.expand(n, g, c // g).reshape(n, c)
    return mean, rstd


def group_norm_channel_stats(
    x: Tensor, num_groups: int, weight: Tensor, bias: Tensor, eps: float
) -> Tensor:
    """GroupNorm (F.group_norm's math, reordered), normalized in FP32, in x's dtype."""
    n, c = x.shape[:2]
    mean, rstd = _group_stats(x, num_groups, eps)
    bshape = (n, c) + (1,) * (x.dim() - 2)
    y = (x.float() - mean.view(bshape)) * rstd.view(bshape)
    y = y * weight.float().view((1, c) + (1,) * (x.dim() - 2))
    y = y + bias.float().view((1, c) + (1,) * (x.dim() - 2))
    return y.to(x.dtype)


def group_norm_channel_affine(
    x: Tensor, num_groups: int, weight: Tensor, bias: Tensor, eps: float
) -> tuple[Tensor, Tensor]:
    """FP32 ``[N, C]`` ``(scale, shift)`` with ``GroupNorm(x) == x * scale + shift``."""
    c = x.shape[1]
    mean, rstd = _group_stats(x, num_groups, eps)
    scale = rstd * weight.float().view(1, c)
    shift = bias.float().view(1, c) - mean * scale
    return scale.contiguous(), shift.contiguous()


def gn_swish_fp8(x: Tensor, norm: nn.GroupNorm) -> tuple[Tensor, Tensor]:
    """``swish(GroupNorm(x))`` quantized to E4M3 with a per-tensor scale: ``(q, s_x [1])``.

    With ``a_c = gamma_c * rstd_g`` and ``b_c = beta_c - mean_g * a_c``, channel c's
    GroupNorm output lies in the affine image of ``[min_c, max_c]``, so
    ``amax = max(max_c swish(max(hi_c, 0)), |min swish|)`` bounds ``|swish(GN(x))|`` without
    a pass over the activation. ``s_x = amax / 448`` and
    ``q = sat_e4m3(swish(a_c * x + b_c) / s_x)``, all FP32.
    """
    n, c = x.shape[:2]
    red = tuple(range(2, x.dim()))
    mean, rstd = _group_stats(x, norm.num_groups, norm.eps)
    mn_c = torch.amin(x, dim=red).float()
    mx_c = torch.amax(x, dim=red).float()
    a = norm.weight.float().view(1, c) * rstd
    b = norm.bias.float().view(1, c) - mean * a
    hi = torch.maximum(a * mn_c + b, a * mx_c + b).clamp_min(0.0)
    top = (hi * torch.sigmoid(hi)).amax()
    s_x = (torch.clamp_min(top, SWISH_NEG_BOUND) / QMAX).reshape(1)
    bshape = (n, c) + (1,) * (x.dim() - 2)
    y = x.float() * a.view(bshape) + b.view(bshape)
    y = y * torch.sigmoid(y)
    q = torch.div(y, s_x.view((1,) * x.dim())).clamp(-QMAX, QMAX).to(FP8)
    return q, s_x


class GroupNorm(nn.GroupNorm):
    """nn.GroupNorm (same parameters) computed by ``group_norm_channel_stats``."""

    def __init__(self, num_channels: int) -> None:
        super().__init__(NUM_GROUPS, num_channels, eps=GN_EPS, affine=True)

    def forward(self, x: Tensor) -> Tensor:
        return group_norm_channel_stats(x, self.num_groups, self.weight, self.bias, self.eps)

    def forward_silu(self, x: Tensor) -> Tensor:
        return swish(self.forward(x))


# --------------------------------------------------------------------------- weights
def quantize_conv3x3_weight(weight: Tensor) -> tuple[Tensor, Tensor]:
    """``[Cout, Cin, 3, 3]`` -> ``(E4M3 KRSC [Cout, 3, 3, Cin], s_w [Cout] FP32)``.

    ``s_w[o] = amax |W[o]| / 448`` (1 for an all-zero row); saturating cast.
    """
    wf = weight.detach().float()
    amax = wf.abs().amax(dim=(1, 2, 3))
    s_w = torch.where(amax > 0, amax / QMAX, torch.ones_like(amax))
    q = torch.div(wf, s_w.view(-1, 1, 1, 1)).clamp(-QMAX, QMAX).to(FP8)
    return q.permute(0, 2, 3, 1).contiguous(), s_w.contiguous()


# --------------------------------------------------------------------------- blocks
class AttnBlock(nn.Module):
    """Single-head self-attention over the ``h * w`` tokens.

    ``q`` / ``k`` / ``v`` / ``proj_out`` are linear layers over channels (the Diffusers
    ``to_q`` / ``to_k`` / ``to_v`` / ``to_out.0`` weights); on channels_last activations
    the ``[B, H*W, C]`` token view is free.
    """

    def __init__(self, channels: int, fp8: bool = False) -> None:
        super().__init__()
        self.fp8 = fp8
        self.norm = GroupNorm(channels)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).permute(0, 2, 3, 1).reshape(b, h * w, c)
        q, k, v = self.q(tokens), self.k(tokens), self.v(tokens)
        o = self._attention_e4m3(q, k, v) if self.fp8 else self._attention(q, k, v)
        o = self.proj_out(o)
        return x + o.reshape(b, h, w, c).permute(0, 3, 1, 2)

    @staticmethod
    def _attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """softmax(q k^T / sqrt(C)) v in the operands' dtype, as Diffusers runs it."""
        return F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]

    @staticmethod
    def _attention_e4m3(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        """BF16 q / k (b == 1); V quantized per channel to E4M3 (``s_v = amax / 448``),
        then the split E4M3 attention."""
        c = q.shape[-1]
        q = q[0].to(torch.bfloat16).t()  # [C, T], strides (1, C)
        k = k[0].to(torch.bfloat16).t()
        vf = v[0].float().t()  # [C, T]
        s_v = (vf.abs().amax(dim=-1, keepdim=True) / QMAX).clamp(min=1e-30)
        vq = (vf / s_v).clamp(-QMAX, QMAX).to(FP8).contiguous()
        o = ops.split_attn_e4m3(q, k, vq, s_v.reshape(c), c**-0.5)  # [T, C] bf16
        return o[None].to(v.dtype)


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = GroupNorm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = GroupNorm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def _conv2_input(self, x: Tensor) -> Tensor:
        h = self.conv1(self.norm1.forward_silu(x))
        return self.norm2.forward_silu(h)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv2(self._conv2_input(x))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h

    def forward_parts(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``(shortcut, conv2 output without bias, conv2 bias)`` of a same-channel block."""
        h = F.conv2d(self._conv2_input(x), self.conv2.weight, None, padding=1)
        return x, h, self.conv2.bias


class Fp8ResnetBlock(ResnetBlock):
    """conv1 / conv2 as E4M3 cuDNN convs fed by ``gn_swish_fp8`` (after ``quantize_convs``).

    Non-persistent buffers: ``w1q`` / ``w2q`` E4M3 KRSC weights, ``s1`` / ``s2`` FP32
    per-Cout scales, and for a 1x1-shortcut block ``bias2_sc`` = conv2.bias +
    nin_shortcut.bias in FP32 (conv2's epilogue bias).
    """

    @torch.no_grad()
    def quantize_convs(self) -> None:
        for conv, wname, sname in ((self.conv1, "w1q", "s1"), (self.conv2, "w2q", "s2")):
            wq, s_w = quantize_conv3x3_weight(conv.weight)
            self.register_buffer(wname, wq, persistent=False)
            self.register_buffer(sname, s_w, persistent=False)
        if self.in_channels != self.out_channels:
            bias = self.conv2.bias.float() + self.nin_shortcut.bias.float()
            self.register_buffer("bias2_sc", bias, persistent=False)

    def _conv2_input_fp8(self, x: Tensor) -> tuple[Tensor, Tensor]:
        hq, sx = gn_swish_fp8(x, self.norm1)
        h = ops.fp8_conv3x3(hq, sx, self.w1q, self.s1, self.conv1.bias, None)
        return gn_swish_fp8(h, self.norm2)

    def forward(self, x: Tensor) -> Tensor:
        hq, sx = self._conv2_input_fp8(x)
        if self.in_channels != self.out_channels:
            sc = F.conv2d(x, self.nin_shortcut.weight, None)
            return ops.fp8_conv3x3(hq, sx, self.w2q, self.s2, self.bias2_sc, sc)
        return ops.fp8_conv3x3(hq, sx, self.w2q, self.s2, self.conv2.bias, x)

    def forward_parts(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hq, sx = self._conv2_input_fp8(x)
        return x, ops.fp8_conv3x3(hq, sx, self.w2q, self.s2, None, None), self.conv2.bias


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0))


class Upsample(nn.Module):
    """nearest-2x upsample + 3x3 conv as one stride-2 transposed conv with the sub-pixel
    weight ``transpose_weight`` (non-persistent; ``derive_subpixel_weight`` at load)."""

    def __init__(self, channels: int, fp8: bool = False) -> None:
        super().__init__()
        self.fp8 = fp8
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.register_buffer(
            "transpose_weight", torch.zeros(channels, channels, 4, 4), persistent=False
        )

    @torch.no_grad()
    def derive_subpixel_weight(self) -> None:
        """fp64 tap sums of the 3x3 weight, rounded once to its dtype."""
        self.transpose_weight = ops.subpixel_transpose_weight(self.conv.weight.detach())

    def forward(self, x: Tensor) -> Tensor:
        if self.fp8:
            return ops.subpixel_up_conv(x, self.transpose_weight, self.conv.bias)
        return F.conv_transpose2d(x, self.transpose_weight, self.conv.bias, stride=2, padding=1)


# --------------------------------------------------------------------------- encoder
class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_resolutions = len(CH_MULT)
        self.conv_in = nn.Conv2d(IN_CHANNELS, CH, kernel_size=3, stride=1, padding=1)
        in_ch_mult = (1,) + CH_MULT
        self.down = nn.ModuleList()
        block_in = CH
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            block_in = CH * in_ch_mult[i_level]
            block_out = CH * CH_MULT[i_level]
            for _ in range(NUM_RES_BLOCKS):
                block.append(ResnetBlock(block_in, block_out))
                block_in = block_out
            down = nn.Module()
            down.block = block
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in)
            self.down.append(down)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(block_in, block_in)
        self.norm_out = GroupNorm(block_in)
        self.conv_out = nn.Conv2d(block_in, 2 * Z_CHANNELS, kernel_size=3, stride=1, padding=1)
        self.quant_conv = nn.Conv2d(2 * Z_CHANNELS, 2 * Z_CHANNELS, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Pixels ``[B, 3, H, W]`` -> the posterior mode ``[B, 32, H/8, W/8]``."""
        h = self.conv_in(x)
        for i_level in range(self.num_resolutions):
            for i_block in range(NUM_RES_BLOCKS):
                h = self.down[i_level].block[i_block](h)
            if i_level != self.num_resolutions - 1:
                h = self.down[i_level].downsample(h)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        h = self.conv_out(self.norm_out.forward_silu(h))
        # The mode of the diagonal Gaussian is its mean, the first half of the moments.
        return self.quant_conv(h)[:, :Z_CHANNELS]


# --------------------------------------------------------------------------- decoder
class Decoder(nn.Module):
    def __init__(self, fp8: bool = False, fused_tail: bool = True) -> None:
        super().__init__()
        self.fp8 = fp8
        self.fused_tail = fused_tail
        block_cls = Fp8ResnetBlock if fp8 else ResnetBlock
        self.post_quant_conv = nn.Conv2d(Z_CHANNELS, Z_CHANNELS, 1)
        self.num_resolutions = len(CH_MULT)
        block_in = CH * CH_MULT[-1]
        self.conv_in = nn.Conv2d(Z_CHANNELS, block_in, kernel_size=3, stride=1, padding=1)
        self.mid = nn.Module()
        self.mid.block_1 = block_cls(block_in, block_in)
        self.mid.attn_1 = AttnBlock(block_in, fp8=fp8)
        self.mid.block_2 = block_cls(block_in, block_in)
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            block_out = CH * CH_MULT[i_level]
            for _ in range(NUM_RES_BLOCKS + 1):
                block.append(block_cls(block_in, block_out))
                block_in = block_out
            up = nn.Module()
            up.block = block
            if i_level != 0:
                up.upsample = Upsample(block_in, fp8=fp8)
            self.up.insert(0, up)
        self.norm_out = GroupNorm(block_in)
        self.conv_out = nn.Conv2d(block_in, OUT_CH, kernel_size=3, stride=1, padding=1)

    def forward(self, z: Tensor) -> Tensor:
        """Latents ``[B, 32, H/8, W/8]`` -> FP32 pixels ``[B, 3, H, W]``."""
        z = self.post_quant_conv(z.to(self.post_quant_conv.weight.dtype))
        h = self.conv_in(z)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        last = self.up[0].block[NUM_RES_BLOCKS]
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(NUM_RES_BLOCKS + 1):
                if i_level == 0 and i_block == NUM_RES_BLOCKS:
                    break  # the last block runs with the tail
                h = self.up[i_level].block[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)
        norm, conv = self.norm_out, self.conv_out
        if not self.fused_tail:
            h = norm.forward_silu(last(h))
            return F.conv2d(h.float(), conv.weight.float(), conv.bias.float(), padding=1)
        # conv_out(swish(norm_out(x + (r + r_bias)))) from the last block's parts; the
        # kernel re-forms the sum as it loads its input (never stored), norm_out's affine
        # comes from the statistics of that sum.
        x, r, r_bias = last.forward_parts(h)
        s = x + (r + r_bias.view(1, -1, 1, 1))
        scale, shift = group_norm_channel_affine(
            s, norm.num_groups, norm.weight, norm.bias, norm.eps
        )
        return ops.add_norm_swish_conv_out_3x3(x, r, r_bias, scale, shift, conv.weight, conv.bias)

    @torch.no_grad()
    def prepare(self) -> None:
        """Load-time derivations: sub-pixel weights from the FP32 conv weights; for the FP8
        decoder, the BF16 trunk (all but conv_out) and the E4M3 ResnetBlock weights."""
        for m in self.modules():
            if isinstance(m, Upsample):
                m.derive_subpixel_weight()
        if self.fp8:
            for name, child in self.named_children():
                if name != "conv_out":
                    child.to(torch.bfloat16)
            for m in self.modules():
                if isinstance(m, Fp8ResnetBlock):
                    m.quantize_convs()


# --------------------------------------------------------------------------- key map
#: (internal regex, Diffusers template) pairs, tried in order; ``{u}`` is the Diffusers
#: up-block index ``3 - i`` of the internal level ``i`` (Diffusers orders the decoder's up
#: blocks from the lowest resolution).
DIFFUSERS_KEY_MAP: tuple[tuple[str, str], ...] = (
    (r"encoder\.quant_conv\.(.+)", r"quant_conv.\1"),
    (r"decoder\.post_quant_conv\.(.+)", r"post_quant_conv.\1"),
    (r"(encoder|decoder)\.conv_in\.(.+)", r"\1.conv_in.\2"),
    (r"(encoder|decoder)\.conv_out\.(.+)", r"\1.conv_out.\2"),
    (r"(encoder|decoder)\.norm_out\.(.+)", r"\1.conv_norm_out.\2"),
    (
        r"encoder\.down\.(\d)\.block\.(\d)\.nin_shortcut\.(.+)",
        r"encoder.down_blocks.\1.resnets.\2.conv_shortcut.\3",
    ),
    (
        r"encoder\.down\.(\d)\.block\.(\d)\.(norm1|conv1|norm2|conv2)\.(.+)",
        r"encoder.down_blocks.\1.resnets.\2.\3.\4",
    ),
    (
        r"encoder\.down\.(\d)\.downsample\.conv\.(.+)",
        r"encoder.down_blocks.\1.downsamplers.0.conv.\2",
    ),
    (
        r"decoder\.up\.(\d)\.block\.(\d)\.nin_shortcut\.(.+)",
        r"decoder.up_blocks.{u}.resnets.\2.conv_shortcut.\3",
    ),
    (
        r"decoder\.up\.(\d)\.block\.(\d)\.(norm1|conv1|norm2|conv2)\.(.+)",
        r"decoder.up_blocks.{u}.resnets.\2.\3.\4",
    ),
    (r"decoder\.up\.(\d)\.upsample\.conv\.(.+)", r"decoder.up_blocks.{u}.upsamplers.0.conv.\2"),
    (r"(encoder|decoder)\.mid\.block_1\.(.+)", r"\1.mid_block.resnets.0.\2"),
    (r"(encoder|decoder)\.mid\.block_2\.(.+)", r"\1.mid_block.resnets.1.\2"),
    (r"(encoder|decoder)\.mid\.attn_1\.norm\.(.+)", r"\1.mid_block.attentions.0.group_norm.\2"),
    (r"(encoder|decoder)\.mid\.attn_1\.(q|k|v)\.(.+)", r"\1.mid_block.attentions.0.to_\2.\3"),
    (r"(encoder|decoder)\.mid\.attn_1\.proj_out\.(.+)", r"\1.mid_block.attentions.0.to_out.0.\2"),
)
#: Diffusers keys the caller owns: the latent BatchNorm (un-)normalization stays in the
#: pipeline.
DIFFUSERS_CALLER_KEYS = ("bn.running_mean", "bn.running_var", "bn.num_batches_tracked")


def diffusers_key(internal: str) -> str:
    """The Diffusers ``AutoencoderKLFlux2`` state_dict key of an internal key."""
    for pattern, template in DIFFUSERS_KEY_MAP:
        m = re.fullmatch(pattern, internal)
        if m is not None:
            key = m.expand(template)
            if "{u}" in key:
                key = key.replace("{u}", str(len(CH_MULT) - 1 - int(m.group(1))))
            return key
    raise KeyError(f"no Diffusers key for the fast VAE parameter {internal!r}")


class VAEModules(nn.Module):
    """The encoder and decoder(s) of one mode, keyed like the BFL package."""

    def __init__(self, fp8_decoder: bool, exact_decoder: bool, fused_tail: bool = True) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(fp8=False, fused_tail=fused_tail) if exact_decoder else None
        self.fp8_decoder = Decoder(fp8=True) if fp8_decoder else None


def build_state_dict_map(module: nn.Module, prefix_map: dict[str, str]) -> dict[str, str]:
    """``{module key: Diffusers key}`` over the persistent state_dict of ``module``; a key's
    first component is renamed through ``prefix_map`` (``fp8_decoder`` -> ``decoder``)."""
    out = {}
    for key in module.state_dict().keys():
        head, rest = key.split(".", 1)
        out[key] = diffusers_key(f"{prefix_map.get(head, head)}.{rest}")
    return out


#: Diffusers key prefixes each part of the fast VAE consumes.
_PART_PREFIXES = {
    "encoder": ("encoder.", "quant_conv."),
    "decoder": ("decoder.", "post_quant_conv."),
    "fp8_decoder": ("decoder.", "post_quant_conv."),
}


def check_key_map(module: VAEModules, diffusers_keys: Iterable[str]) -> dict[str, str]:
    """The ``{module key: Diffusers key}`` map, checked complete in both directions.

    Every module key must map to a Diffusers key, and each part present (encoder,
    decoder, FP8 decoder) must consume every Diffusers key under its prefixes, each
    exactly once. The latent BatchNorm (``bn.*``) is the caller's; any other Diffusers
    key outside the parts' prefixes is an error.

    Args:
        module: The fast VAE's modules.
        diffusers_keys: The Diffusers ``AutoencoderKLFlux2`` state_dict keys.

    Returns:
        ``{module state_dict key: Diffusers key}``.

    Raises:
        KeyError: A key is missing, unconsumed, consumed twice or belongs to no part.
    """
    diffusers_keys = set(diffusers_keys)
    key_map = build_state_dict_map(module, {"fp8_decoder": "decoder"})
    missing = sorted(set(key_map.values()) - diffusers_keys)
    if missing:
        raise KeyError(f"fast VAE: the Diffusers state_dict lacks {missing[:8]} ({len(missing)})")
    all_prefixes = tuple(p for prefixes in _PART_PREFIXES.values() for p in prefixes)
    stray = sorted(
        k for k in diffusers_keys - set(DIFFUSERS_CALLER_KEYS) if not k.startswith(all_prefixes)
    )
    if stray:
        raise KeyError(f"fast VAE: Diffusers keys no part consumes: {stray[:8]}")
    for part, prefixes in _PART_PREFIXES.items():
        if getattr(module, part) is None:
            continue
        mapped = [d for k, d in key_map.items() if k.split(".", 1)[0] == part]
        if len(mapped) != len(set(mapped)):
            raise KeyError(f"fast VAE {part}: a Diffusers key is mapped twice")
        unused = sorted({k for k in diffusers_keys if k.startswith(prefixes)} - set(mapped))
        if unused:
            raise KeyError(f"fast VAE {part}: Diffusers keys not consumed: {unused[:8]}")
    return key_map


@torch.no_grad()
def load_from_diffusers(
    module: VAEModules, diffusers_state: dict[str, Tensor], share: bool
) -> None:
    """Load ``module`` from a Diffusers ``AutoencoderKLFlux2`` state_dict (``check_key_map``);
    pass ``state_dict(keep_vars=True)`` to share.

    ``share=True`` makes the encoder and exact decoder hold the Diffusers parameters
    themselves (no copy: a later in-place layout change applies to both); the FP8
    decoder, whose trunk is cast to BF16, always gets copies. A 1x1 conv weight and a
    linear weight of the same size are reshaped into each other.

    Args:
        module: The fast VAE's modules, built on the meta device.
        diffusers_state: The Diffusers ``AutoencoderKLFlux2`` state_dict.
        share: Assign the Diffusers parameters to the encoder and exact decoder.

    Raises:
        KeyError: The key map is incomplete (``check_key_map``).
        ValueError: A Diffusers tensor's size does not fit its module parameter.
    """
    key_map = check_key_map(module, diffusers_state.keys())
    own = module.state_dict()
    state = {}
    for key, dkey in key_map.items():
        src = diffusers_state[dkey]
        if src.shape != own[key].shape:
            if src.numel() != own[key].numel():
                raise ValueError(
                    f"fast VAE: {dkey} {tuple(src.shape)} does not fit {key} {tuple(own[key].shape)}"
                )
            src = src.reshape(own[key].shape)
        if share and not key.startswith("fp8_decoder."):
            # The Diffusers Parameter object itself (state_dict(keep_vars=True)).
            state[key] = src
        else:
            state[key] = nn.Parameter(src.detach().clone(), requires_grad=False)
    module.load_state_dict(state, strict=True, assign=True)
