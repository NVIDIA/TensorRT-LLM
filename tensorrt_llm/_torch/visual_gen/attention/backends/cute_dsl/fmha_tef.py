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
"""NVFP4 attention with exact keys: producer and launcher of the CuTe DSL kernel.

`tef_quantize` turns BF16 (B, S, H, D) queries, keys and values into NVFP4 operands plus
the per-row and per-key terms of the kernel's score. `tef_pack` lays them out the way the
kernel reads them. `cute_dsl_fmha_tef_fwd` compiles the kernel once per configuration and
launches it.
"""

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from tensorrt_llm.logger import logger

from .fmha import _check_cute_runtime_available, _cute_dsl_import_error, _get_gpu_arch

if _cute_dsl_import_error is None:
    import cutlass
    from cuda.bindings import driver as cuda_driver
    from cutlass import cute
    from cutlass.cute import typing as cute_typing
    from cutlass.cute.runtime import from_dlpack

    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.attention.fmha_tef import (
        BlackwellTefAttentionForward,
    )

TILE = 128
HEAD_DIM = 128
SF_VEC = 16
# Stored scale factor = true scale factor * SF_UNIT: a block of magnitude 1 uses the top of
# the E4M3 range (448) and of the E2M1 range (6).
SF_UNIT = 2688.0
# Row width of the original K and V rows the kernel gathers: 8 unused columns keep rows that
# threads of a warp read together on different shared-memory banks.
ORIG_PITCH = 136
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def nvfp4_pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """NVFP4 along the last axis for |x| <= 1.

    Returns E2M1 values (same shape as x) and one stored E4M3 scale per 16 elements;
    x ~= code * scale / SF_UNIT. Rounding is to nearest, ties to even.
    """
    width = x.shape[-1]
    blocks = F.pad(x, (0, -width % SF_VEC)).unflatten(-1, (-1, SF_VEC))
    sf = (448 * blocks.abs().amax(-1, keepdim=True)).clamp(2**-9, 448)
    sf = sf.to(torch.float8_e4m3fn).float()
    values = blocks * (SF_UNIT / sf)
    mid = x.new_tensor(_E2M1_MIDPOINTS)
    mag = values.abs().contiguous()
    idx = torch.bucketize(mag, mid)
    up = (idx < 7) & (mag == mid[idx.clamp_max(6)]) & (idx % 2 == 1)
    code = values.sign() * x.new_tensor(_E2M1_LEVELS)[idx + up.long()]
    return code.flatten(-2)[..., :width], sf.squeeze(-1)


def nvfp4_unpack(code: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    return code * sf.repeat_interleave(SF_VEC, -1)[..., : code.shape[-1]] / SF_UNIT


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal fast Walsh-Hadamard transform along the last axis."""
    width = x.shape[-1]
    y = x.reshape(-1, width)
    rows = y.shape[0]
    stride = 1
    while stride < width:
        a, b = y.reshape(rows, -1, 2, stride).unbind(2)
        y = torch.stack((a + b, a - b), dim=2).reshape(rows, width)
        stride *= 2
    return (y / math.sqrt(width)).view_as(x)


@dataclass(frozen=True)
class TefQuantized:
    """Logical (one value per element) operands of the kernel.

    q, k, v:   (B, S, H, D) BF16 originals; H_q = H_k * h_r, query head h reads KV head h // h_r
    q_code:    (B, S_q, H_q, D) E2M1 values;  q_sf: (B, S_q, H_q, D / 16) stored E4M3 scales
    k_code:    (B, S_k, H_k, D);              k_sf: (B, S_k, H_k, D / 16)
    v_code:    (B, H_k, D, S_k);              v_sf: (B, H_k, D, ceil(S_k / 16))
    q_mult, q_shift: (B, S_q, H_q) FP32;      k_bias: (B, H_q, S_k) FP32
    v_scale, v_rscale: (B, H_k, D) FP32;      scale: softmax scale of the original scores
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_code: torch.Tensor
    q_sf: torch.Tensor
    k_code: torch.Tensor
    k_sf: torch.Tensor
    v_code: torch.Tensor
    v_sf: torch.Tensor
    q_mult: torch.Tensor
    q_shift: torch.Tensor
    k_bias: torch.Tensor
    v_scale: torch.Tensor
    v_rscale: torch.Tensor
    scale: float


@dataclass(frozen=True)
class TefInputs:
    """Kernel operands in their physical layout (S_kp = S_k rounded up to 128).

    q4:  (B, S_q, H_q, D / 2) bytes, element 2i in the low nibble of byte i
    k4:  (B, S_k, H_k, D / 2) bytes
    v4:  (B, H_k, D, S_kp / 2) bytes, zero codes for keys >= S_k
    q_sf, k_sf, v_sf: E4M3 bytes in the tcgen05 block layout
        (B, H, 128-row atoms, 64-element atoms, row % 32, row // 32, 4 scales),
        rows = queries / keys / value channels, elements = head_dim / head_dim / keys
    k_bias: (B, H_q, S_kp) FP32, -inf for keys >= S_k
    k, v: (B, S_k, H_k, ORIG_PITCH) BF16 originals, columns >= D unused
    Everything else as in `TefQuantized`.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q4: torch.Tensor
    q_sf: torch.Tensor
    k4: torch.Tensor
    k_sf: torch.Tensor
    v4: torch.Tensor
    v_sf: torch.Tensor
    q_mult: torch.Tensor
    q_shift: torch.Tensor
    k_bias: torch.Tensor
    v_scale: torch.Tensor
    v_rscale: torch.Tensor
    scale: float


def tef_quantize(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> TefQuantized:
    """Quantize (B, S, H, D) queries, keys and values for the kernel.

    Queries and keys are centered (per query head over rows, per KV head over keys), rotated
    by a Hadamard transform and packed to NVFP4; the centering terms come back as `k_bias`
    (added to the tensor-core score) and `q_shift` (subtracted from exact scores). Values are
    scaled per channel and packed with keys contiguous.
    """
    if not (q.dim() == k.dim() == v.dim() == 4):
        raise ValueError("Expected (B, S, H, D) queries, keys and values.")
    batch, _, heads_q, head_dim = q.shape
    heads_k = k.shape[2]
    if head_dim != HEAD_DIM or k.shape[3] != HEAD_DIM or v.shape[3] != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}.")
    if k.shape != v.shape or k.shape[0] != batch or heads_q % heads_k != 0:
        raise ValueError(f"Incompatible shapes: q {q.shape}, k {k.shape}, v {v.shape}.")
    group = heads_q // heads_k
    scale = head_dim**-0.5
    qf, kf, vf = q.float(), k.float(), v.float()
    qm = qf.mean(1, keepdim=True)
    km = kf.mean(1, keepdim=True)
    kc = kf - km
    qr, kr = _hadamard(qf - qm), _hadamard(kc)

    q_factor = qr.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    q_code, q_sf = nvfp4_pack(qr / q_factor)
    k_factor = kr.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-30)
    k_code, k_sf = nvfp4_pack(kr / k_factor)
    qh = nvfp4_unpack(q_code, q_sf)
    gain = (
        qr.square().sum(-1, keepdim=True)
        / (qh * q_factor).square().sum(-1, keepdim=True).clamp_min(1e-30)
    ).sqrt()

    v_scale = vf.abs().amax(1).clamp_min(1e-30)
    v_code, v_sf = nvfp4_pack((vf / v_scale[:, None]).permute(0, 2, 3, 1).contiguous())
    km_q = km.repeat_interleave(group, 2)
    kc_q = kc.repeat_interleave(group, 2)
    return TefQuantized(
        q=q,
        k=k,
        v=v,
        q_code=q_code,
        q_sf=q_sf,
        k_code=k_code,
        k_sf=k_sf,
        v_code=v_code,
        v_sf=v_sf,
        q_mult=(q_factor * gain * k_factor.repeat_interleave(group, 2) * scale).squeeze(-1),
        q_shift=(qf * km_q).sum(-1) * scale,
        k_bias=torch.einsum("bhd,bjhd->bhj", qm[:, 0], kc_q) * scale,
        v_scale=v_scale,
        v_rscale=v_scale.reciprocal(),
        scale=scale,
    )


def _nibbles(code: torch.Tensor) -> torch.Tensor:
    """E2M1 values to packed bytes along the last (even) axis."""
    levels = code.new_tensor(_E2M1_LEVELS)
    nibble = torch.bucketize(code.abs(), levels) | ((code < 0).long() << 3)
    return (nibble[..., 0::2] | (nibble[..., 1::2] << 4)).to(torch.uint8)


def _block_scales(sf: torch.Tensor) -> torch.Tensor:
    """(..., rows, scales) stored scale values to E4M3 bytes in the tcgen05 block layout.

    Rows are padded to 128 and scales to 4; a block of 128 rows by 4 scales holds the byte
    of (row, scale) at (row % 32) * 16 + (row // 32) * 4 + scale.
    """
    rows, scales = sf.shape[-2:]
    sf = F.pad(sf, (0, -scales % 4, 0, -rows % TILE))
    # (..., row atoms, row // 32, row % 32, scale atoms, 4)
    sf = sf.unflatten(-1, (-1, 4)).unflatten(-3, (-1, 4, 32))
    lead = sf.dim() - 5
    order = (*range(lead), lead, lead + 3, lead + 2, lead + 1, lead + 4)
    # (..., row atoms, scale atoms, row % 32, row // 32, 4)
    return sf.permute(order).contiguous().to(torch.float8_e4m3fn).view(torch.uint8)


def tef_pack(quantized: TefQuantized) -> TefInputs:
    """Lay the quantized operands out for the kernel."""
    num_keys = quantized.k.shape[1]
    key_pad = -num_keys % TILE
    v_scale_pad = (num_keys + key_pad) // SF_VEC - quantized.v_sf.shape[-1]
    return TefInputs(
        q=quantized.q.contiguous(),
        k=F.pad(quantized.k, (0, ORIG_PITCH - HEAD_DIM)),
        v=F.pad(quantized.v, (0, ORIG_PITCH - HEAD_DIM)),
        q4=_nibbles(quantized.q_code).contiguous(),
        q_sf=_block_scales(quantized.q_sf.transpose(1, 2)),
        k4=_nibbles(quantized.k_code).contiguous(),
        k_sf=_block_scales(quantized.k_sf.transpose(1, 2)),
        v4=_nibbles(F.pad(quantized.v_code, (0, key_pad))).contiguous(),
        v_sf=_block_scales(F.pad(quantized.v_sf, (0, v_scale_pad))),
        q_mult=quantized.q_mult.contiguous(),
        q_shift=quantized.q_shift.contiguous(),
        k_bias=F.pad(quantized.k_bias, (0, key_pad), value=-torch.inf).contiguous(),
        v_scale=quantized.v_scale.contiguous(),
        v_rscale=quantized.v_rscale.contiguous(),
        scale=quantized.scale,
    )


def tef_produce(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> TefInputs:
    """Everything the kernel reads for (B, S, H, D) BF16 queries, keys and values."""
    return tef_pack(tef_quantize(q, k, v))


class _CacheKey(NamedTuple):
    exact_keys: int
    is_persistent: bool
    out_dtype: torch.dtype
    gpu_arch_str: str


_COMPILE_CACHE: dict = {}
_SF_TABLES: dict = {}


def _sf_table(device: torch.device) -> torch.Tensor:
    """Per non-negative E4M3 byte with value s: log2(SF_UNIT / s) and s / SF_UNIT."""
    table = _SF_TABLES.get(device)
    if table is None:
        values = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
        usable = torch.isfinite(values) & (values > 0)
        values = torch.where(usable, values, torch.ones_like(values))
        table = torch.stack(((SF_UNIT / values).log2(), values / SF_UNIT), dim=1)
        table = (table * usable[:, None]).float().to(device).contiguous()
        _SF_TABLES[device] = table
    return table


def clear_cute_dsl_fmha_tef_cache() -> None:
    """Drop all compiled kernels (for tests / teardown)."""
    _COMPILE_CACHE.clear()


def _cute_view(tensor: torch.Tensor, element_type: Any = None):
    """Flat CuTe view of a contiguous, 16-byte aligned tensor; the kernel uses its base pointer."""
    if not tensor.is_contiguous():
        raise ValueError("Kernel operands must be contiguous.")
    if tensor.data_ptr() % 16 != 0:
        raise ValueError("Kernel operands must be 16-byte aligned.")
    flat = tensor.view(-1)
    if element_type is not None:
        flat = flat.view(torch.int8)
    view = from_dlpack(flat, assumed_align=16).mark_layout_dynamic(leading_dim=0)
    if element_type is not None:
        view.element_type = element_type
    return view


@torch.compiler.disable
def cute_dsl_fmha_tef_fwd(
    inputs: TefInputs,
    o: torch.Tensor,
    *,
    exact_keys: int,
    is_persistent: bool = True,
) -> None:
    """Full attention on `inputs`, written to `o` ((B, S_q, H_q, D), BF16 or FP32).

    `exact_keys` keys per query row per 128-key tile (the largest approximate scores) are
    recomputed in FP32 from the original rows. `o` must not alias any input.
    """
    _check_cute_runtime_available()
    batch, num_queries, heads_q, head_dim = inputs.q.shape
    _, num_keys, heads_k, _ = inputs.k.shape
    keys_padded = num_keys + -num_keys % TILE
    queries_padded = num_queries + -num_queries % TILE
    half = HEAD_DIM // 2
    scales = HEAD_DIM // SF_VEC
    expected = {
        "q": (inputs.q, torch.bfloat16, (batch, num_queries, heads_q, HEAD_DIM)),
        "k": (inputs.k, torch.bfloat16, (batch, num_keys, heads_k, ORIG_PITCH)),
        "v": (inputs.v, torch.bfloat16, (batch, num_keys, heads_k, ORIG_PITCH)),
        "q4": (inputs.q4, torch.uint8, (batch, num_queries, heads_q, half)),
        "k4": (inputs.k4, torch.uint8, (batch, num_keys, heads_k, half)),
        "v4": (inputs.v4, torch.uint8, (batch, heads_k, HEAD_DIM, keys_padded // 2)),
        "q_sf": (inputs.q_sf, torch.uint8, (batch, heads_q, queries_padded * scales)),
        "k_sf": (inputs.k_sf, torch.uint8, (batch, heads_k, keys_padded * scales)),
        "v_sf": (inputs.v_sf, torch.uint8, (batch, heads_k, HEAD_DIM * keys_padded // SF_VEC)),
        "q_mult": (inputs.q_mult, torch.float32, (batch, num_queries, heads_q)),
        "q_shift": (inputs.q_shift, torch.float32, (batch, num_queries, heads_q)),
        "k_bias": (inputs.k_bias, torch.float32, (batch, heads_q, keys_padded)),
        "v_scale": (inputs.v_scale, torch.float32, (batch, heads_k, HEAD_DIM)),
        "v_rscale": (inputs.v_rscale, torch.float32, (batch, heads_k, HEAD_DIM)),
    }
    for name, (tensor, dtype, shape) in expected.items():
        if tensor.dtype != dtype or tuple(tensor.flatten(len(shape) - 1).shape) != shape:
            raise ValueError(
                f"{name}: expected {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}."
            )
        if tensor.device != o.device:
            raise ValueError(f"{name} must be on the output device.")
    if head_dim != HEAD_DIM or heads_q % heads_k != 0 or num_queries == 0 or num_keys == 0:
        raise ValueError(f"Unsupported problem: q {inputs.q.shape}, k {inputs.k.shape}.")
    if tuple(o.shape) != tuple(inputs.q.shape) or o.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Output must be BF16 or FP32 {tuple(inputs.q.shape)}.")

    fp4 = cutlass.Float4E2M1FN
    e4m3 = cutlass.Float8E4M3FN
    launch_args = (
        _cute_view(inputs.q4, fp4),
        _cute_view(inputs.k4, fp4),
        _cute_view(inputs.q_sf, e4m3),
        _cute_view(inputs.k_sf, e4m3),
        _cute_view(inputs.v4, fp4),
        _cute_view(inputs.v_sf, e4m3),
        _cute_view(inputs.q),
        _cute_view(inputs.k),
        _cute_view(inputs.v),
        _cute_view(inputs.q_mult),
        _cute_view(inputs.q_shift),
        _cute_view(inputs.k_bias),
        _cute_view(inputs.v_scale),
        _cute_view(inputs.v_rscale),
        _cute_view(_sf_table(o.device)),
        _cute_view(o),
        (batch, num_queries, num_keys, heads_q, heads_k),
        cute_typing.Float32(inputs.scale),
        cuda_driver.CUstream(torch.cuda.current_stream(o.device).cuda_stream),
    )
    key = _CacheKey(exact_keys, is_persistent, o.dtype, _get_gpu_arch(o.device))
    compiled = _COMPILE_CACHE.get(key)
    if compiled is None:
        logger.info(f"Compiling CuTe DSL TEF attention kernel for {key} ...")
        compiled = cute.compile(
            BlackwellTefAttentionForward(exact_keys, is_persistent), *launch_args
        )
        _COMPILE_CACHE[key] = compiled
    compiled(*launch_args)
