# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The Kimi K3.1 DSA indexer's MXFP4 prologue in one launch (CuTe DSL).

Kimi K3.1's DSA indexer is position-free (NoPE: neither Q nor K rotates). For the ``T`` tokens of
a step, from the indexer query ``q`` (bf16 ``[>= T, H, 128]``, the ``wq_b`` output), the index key
``k`` (bf16 ``[>= T, 128]``, either raw ``wk`` output with optional fused LayerNorm or already
normalized) and the head weights ``w`` (bf16 ``[>= T, H]``, a column view of the fused
``wk | weights_proj`` output), one launch writes:

1. ``q_fp4`` (int8 ``[T * H, 64]``, two packed FP4 E2M1 nibbles per byte, even channel in low
   nibble) and ``q_scale`` (int32 ``[T * H, 1]``, four packed little-endian UE8M0 exponent bytes
   for the four 32-wide groups of each 128-wide row), matching ``fusedCatFp4``'s exact arithmetic:
   ``amax = max(max |x|, 1e-12)``, ``scale = ceil_pow2(amax * fp32(1 / 6))``, exact power-of-2
   scaling ``x / scale``, ties-toward-zero E2M1 quantization (``magnitudes {0, 0.5, 1, 1.5, 2, 3,
   4, 6}``, sign bit clear when magnitude code is 0);
2. ``k_fp4`` (int8 ``[T, 64]``) and ``k_scale`` (int32 ``[T, 1]``): optionally after fusing the
   index-key LayerNorm (``index_key_norm_row``'s fixed 16-lane reduction order, rounded to bf16
   before quantization), the same MXFP4 E2M1 + UE8M0 group-32 encoding for each key row;
3. ``weights`` (fp32 ``[T, H]``): ``float(w) * weight_scale`` (round-to-nearest fp32 multiply;
   for FP4 the packed UE8M0 ``q_scale`` is consumed separately by the paged MQA logits kernel);
4. optionally the paged index-key cache (uint8 ``[pages, P, 1, 68]``, tokens contiguous within a
   page, any 4-byte aligned page stride): key ``t``'s 64 packed E2M1 bytes at the flat byte offset
   ``slot_mapping_fp4[t]`` and its 4 packed UE8M0 scale bytes at ``slot_mapping_scale[t]``, a flat
   offset ``f`` addressing byte ``(f // (P * 68)) * page_stride + f % (P * 68)``; a token with a
   negative key or scale slot is not written (``indexer_k_cache_scatter_op``'s rule);
5. optionally the MLA ``latent_cache = cat([compressed_kv, k_pe], -1)`` (bf16 ``[T, C + R]``), a
   16-byte vectorized copy.

Work split: a 128-wide row is read by 16 lanes (one 16-byte load of 8 bf16 values each), matching
``index_key_norm_row`` directly. Every group of 4 consecutive lanes holds one 32-element MXFP4
block, reducing its amax in two butterfly shuffles (offsets 2, 1), gathering the 4 UE8M0 bytes
across the 16-lane row via butterfly shuffles (offsets 4, 8, 12), and writing one coalesced 4-byte
word of 8 E2M1 nibbles per lane. A CTA of ``R`` rows (``16 * R`` threads, ``R`` even) handles
either ``R`` key rows (first ``ceil(T / R)`` CTAs), ``R`` query rows of one token (``T * H / R``
CTAs), or 16-byte chunks of the latent copy. Launches with PDL (``griddepcontrol.wait`` before the
first global read, followed immediately by ``griddepcontrol.launch_dependents``).
"""

from __future__ import annotations

import torch

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    from .dsa_index_key_norm import index_key_norm_row

    _HAS_CUTLASS = True
except ImportError:
    _HAS_CUTLASS = False

#: Logical elements per quantized row (the indexer head dim).
HEAD_DIM = 128
#: Packed E2M1 bytes per quantized row (two 4-bit codes per byte).
PACKED_HEAD_DIM = HEAD_DIM // 2
#: Elements per MXFP4 UE8M0 scale group.
FP4_BLOCK_SIZE = 32
#: Bytes of one token's FP4 index-key cache slot: 64 packed E2M1 bytes + 4 packed UE8M0 bytes.
BYTES_PER_TOKEN = PACKED_HEAD_DIM + 4
#: Lanes per row: 16 bytes (8 bf16 values) each; 4 lanes = 32 elements = 1 MXFP4 block.
_LANES_PER_ROW = 16

#: PTX fp32 literals matching ``fusedCatFp4.cu`` bit for bit.
_MIN_AMAX = "0f2B8CBCCC"  # 1e-12f
_INV_E2M1_MAX = "0f3E2AAAAB"  # fp32(1.0 / 6.0)
_FP4_MAX = "0f40C00000"  # 6.0f
_E2M1_THRESHOLDS = (
    "0f3E800000",  # 0.25f
    "0f3F400000",  # 0.75f
    "0f3FA00000",  # 1.25f
    "0f3FE00000",  # 1.75f
    "0f40200000",  # 2.5f
    "0f40600000",  # 3.5f
    "0f40A00000",  # 5.0f
)


def default_rows_per_cta(n_heads: int) -> int:
    """Pick the default even ``rows_per_cta`` dividing ``n_heads`` (8 for K3.1's H=32 / 64)."""
    for r in (8, 4, 2):
        if n_heads % r == 0:
            return r
    raise ValueError(f"n_heads={n_heads} must be a positive even integer")


def supports_cache_layout(k_cache: torch.Tensor) -> bool:
    """Whether ``k_cache`` is a uint8 ``[pages, P, 1, 68]`` view with contiguous tokens within a
    page (any 4-byte aligned page stride)."""
    return (
        k_cache.dim() == 4
        and k_cache.dtype == torch.uint8
        and k_cache.shape[2] == 1
        and k_cache.shape[3] == BYTES_PER_TOKEN
        and k_cache.stride(3) == 1
        and k_cache.stride(1) == BYTES_PER_TOKEN
        and k_cache.stride(0) % 4 == 0
        and k_cache.data_ptr() % 4 == 0
    )


def _rows_16b(t: torch.Tensor) -> bool:
    """bf16 rows with a unit inner stride, each 16-byte aligned."""
    return (
        t.dtype == torch.bfloat16
        and t.stride(-1) == 1
        and t.stride(0) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _norm_params_ok(weight: torch.Tensor, bias: torch.Tensor) -> bool:
    """fp32 ``[128]`` LayerNorm weight and bias, contiguous and 16-byte aligned."""
    return all(
        p.dtype == torch.float32
        and p.numel() == HEAD_DIM
        and p.is_contiguous()
        and p.data_ptr() % 16 == 0
        for p in (weight, bias)
    )


def supports_latent_inputs(compressed_kv: torch.Tensor, k_pe: torch.Tensor) -> bool:
    """Whether ``compressed_kv`` and ``k_pe`` can ride along in the prologue's latent copy."""
    return (
        compressed_kv.dim() == 2
        and k_pe.dim() == 2
        and _rows_16b(compressed_kv)
        and _rows_16b(k_pe)
        and compressed_kv.shape[-1] % 8 == 0
        and k_pe.shape[-1] % 8 == 0
        and compressed_kv.shape[-1] > 0
        and k_pe.shape[-1] > 0
    )


def supports_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_bf16: torch.Tensor,
    k_norm_weight: torch.Tensor | None = None,
    k_norm_bias: torch.Tensor | None = None,
    rows_per_cta: int | None = None,
) -> bool:
    """Whether ``(q, k, weights_bf16)`` and optional LayerNorm params satisfy the kernel's layout
    and alignment preconditions."""
    if not (
        q.dim() == 3
        and q.shape[2] == HEAD_DIM
        and q.stride(1) == HEAD_DIM
        and _rows_16b(q)
        and k.dim() == 2
        and k.shape[1] == HEAD_DIM
        and _rows_16b(k)
        and weights_bf16.dim() == 2
        and weights_bf16.shape[1] == q.shape[1]
        and weights_bf16.dtype == torch.bfloat16
        and weights_bf16.stride(-1) == 1
    ):
        return False
    n_heads = q.shape[1]
    if n_heads < 2 or n_heads % 2 != 0:
        return False
    if rows_per_cta is not None and (
        rows_per_cta < 2 or rows_per_cta % 2 != 0 or n_heads % rows_per_cta != 0
    ):
        return False
    if k_norm_weight is not None or k_norm_bias is not None:
        if k_norm_weight is None or k_norm_bias is None:
            return False
        if not _norm_params_ok(k_norm_weight, k_norm_bias):
            return False
    return True


# ---------------------------------------------------------------------------
# Pure-PyTorch CPU / GPU bit-exact reference
# ---------------------------------------------------------------------------


def _row_sum_16lane_ref(x_16x8: torch.Tensor) -> torch.Tensor:
    """16-lane reduction order of ``index_key_norm_row`` on ``[..., 16, 8]`` fp32."""
    a0 = x_16x8[..., 0] + x_16x8[..., 2]
    a1 = x_16x8[..., 1] + x_16x8[..., 3]
    a2 = x_16x8[..., 4] + x_16x8[..., 6]
    a3 = x_16x8[..., 5] + x_16x8[..., 7]
    s = (a0 + a2) + (a1 + a3)  # [..., 16]
    # Four butterfly stages (offsets 8, 4, 2, 1) across the 16 lanes.
    s = s[..., :8] + s[..., 8:]
    s = s[..., :4] + s[..., 4:]
    s = s[..., :2] + s[..., 2:]
    return s[..., 0] + s[..., 1]


def index_key_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    num_tokens: int | None = None,
) -> torch.Tensor:
    """Reference for ``index_key_norm_row`` on bf16 ``[>= T, 128]`` rows (matches its fixed
    16-lane reduction order and rounds to bf16)."""
    n = x.shape[0] if num_tokens is None else num_tokens
    if n == 0:
        return torch.empty((0, HEAD_DIM), dtype=torch.bfloat16, device=x.device)
    xf = x[:n].to(torch.bfloat16).float()
    inv_dim = float(1.0 / HEAD_DIM)
    mean = _row_sum_16lane_ref(xf.view(n, _LANES_PER_ROW, 8)) * inv_dim
    d = xf - mean.unsqueeze(-1)
    var = _row_sum_16lane_ref((d * d).view(n, _LANES_PER_ROW, 8)) * inv_dim + float(eps)
    rstd = torch.rsqrt(var)
    y = d * rstd.unsqueeze(-1) * weight.float() + bias.float()
    return y.to(torch.bfloat16)


def quant_mxfp4_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact reference for ``fusedCatFp4``'s MXFP4 E2M1 + UE8M0 group-32 quantization.

    Args:
        x: BF16 tensor of shape ``[..., 128]`` (flattened to ``[M, 128]``).

    Returns:
        ``(packed_i8 [M, 64] int8, packed_scale [M, 1] int32)``.
    """
    if x.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected last dim {HEAD_DIM}, got {x.shape[-1]}")
    rows = x.reshape(-1, HEAD_DIM)
    m = rows.shape[0]
    if m == 0:
        return (
            torch.empty((0, PACKED_HEAD_DIM), dtype=torch.int8, device=x.device),
            torch.empty((0, 1), dtype=torch.int32, device=x.device),
        )
    xf = rows.to(torch.bfloat16).float().view(m, HEAD_DIM // FP4_BLOCK_SIZE, FP4_BLOCK_SIZE)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-12)  # [M, 4]
    inv_max = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=x.device)
    ratio = amax * inv_max
    bits = ratio.view(torch.int32)
    exp_bits = bits & 0x7F800000
    mant = bits & 0x007FFFFF
    exp_bits = torch.where(mant != 0, exp_bits + 0x00800000, exp_bits)
    scale = exp_bits.view(torch.float32)  # exact power of 2, [M, 4]

    scaled = xf / scale.unsqueeze(-1)
    ax = torch.minimum(scaled.abs(), torch.tensor(6.0, dtype=torch.float32, device=x.device))
    idx = (
        (ax > 0.25).to(torch.int32)
        + (ax > 0.75).to(torch.int32)
        + (ax > 1.25).to(torch.int32)
        + (ax > 1.75).to(torch.int32)
        + (ax > 2.5).to(torch.int32)
        + (ax > 3.5).to(torch.int32)
        + (ax > 5.0).to(torch.int32)
    )
    sign = ((scaled < 0.0) & (idx != 0)).to(torch.int32)
    codes = (idx | (sign << 3)).reshape(m, PACKED_HEAD_DIM, 2)
    packed_u8 = (codes[..., 0] | (codes[..., 1] << 4)).to(torch.uint8)
    packed_i8 = packed_u8.view(torch.int8).contiguous()

    exp_bytes = ((exp_bits >> 23) & 0xFF).to(torch.int32)  # [M, 4]
    packed_scale = (
        exp_bytes[:, 0] | (exp_bytes[:, 1] << 8) | (exp_bytes[:, 2] << 16) | (exp_bytes[:, 3] << 24)
    ).to(torch.int32)
    return packed_i8, packed_scale.unsqueeze(-1).contiguous()


def _unravel_cache_bytes(flat: torch.Tensor, shape: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    i3 = flat % shape[3]
    flat = flat // shape[3]
    i2 = flat % shape[2]
    flat = flat // shape[2]
    i1 = flat % shape[1]
    return flat // shape[1], i1, i2, i3


def dsa_fp4_decode_prologue_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    weights_bf16: torch.Tensor,
    weight_scale: float,
    num_tokens: int,
    k_cache: torch.Tensor | None = None,
    slot_mapping_fp4: torch.Tensor | None = None,
    slot_mapping_scale: torch.Tensor | None = None,
    compressed_kv: torch.Tensor | None = None,
    k_pe: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    k_norm_bias: torch.Tensor | None = None,
    k_norm_eps: float = 1e-6,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Pure-PyTorch reference matching :func:`dsa_fp4_decode_prologue_into` bit for bit.

    Scatters into ``k_cache`` in place when ``k_cache`` is provided (honoring padded page strides
    and skipping tokens whose key or scale slot is negative).
    """
    n_heads = q.shape[1]
    device = q.device
    if num_tokens == 0:
        latent = (
            None
            if compressed_kv is None
            else torch.empty(
                (0, compressed_kv.shape[-1] + k_pe.shape[-1]),
                dtype=compressed_kv.dtype,
                device=device,
            )
        )
        return (
            torch.empty((0, PACKED_HEAD_DIM), dtype=torch.int8, device=device),
            torch.empty((0, 1), dtype=torch.int32, device=device),
            torch.empty((0, n_heads), dtype=torch.float32, device=device),
            torch.empty((0, PACKED_HEAD_DIM), dtype=torch.int8, device=device),
            torch.empty((0, 1), dtype=torch.int32, device=device),
            latent,
        )
    k_in = (
        index_key_norm_ref(k, k_norm_weight, k_norm_bias, k_norm_eps, num_tokens)
        if k_norm_weight is not None
        else k[:num_tokens]
    )
    k_fp4, k_scale = quant_mxfp4_ref(k_in)
    q_fp4, q_scale = quant_mxfp4_ref(q[:num_tokens].reshape(num_tokens * n_heads, HEAD_DIM))
    ws = torch.tensor(float(weight_scale), dtype=torch.float32, device=device)
    weights = weights_bf16[:num_tokens].to(torch.bfloat16).float() * ws

    if k_cache is not None:
        assert slot_mapping_fp4 is not None and slot_mapping_scale is not None
        sf4 = slot_mapping_fp4[:num_tokens]
        ssc = slot_mapping_scale[:num_tokens]
        valid = (sf4 >= 0) & (ssc >= 0)
        if valid.any():
            data_u8 = k_fp4[valid].contiguous().view(torch.uint8)
            flat_d = sf4[valid, None] + torch.arange(PACKED_HEAD_DIM, device=device)
            k_cache[_unravel_cache_bytes(flat_d, tuple(k_cache.shape))] = data_u8
            scale_u8 = k_scale[valid].contiguous().view(torch.uint8).reshape(-1, 4)
            flat_s = ssc[valid, None] + torch.arange(4, device=device)
            k_cache[_unravel_cache_bytes(flat_s, tuple(k_cache.shape))] = scale_u8

    latent_cache = None
    if compressed_kv is not None:
        assert k_pe is not None
        latent_cache = torch.cat([compressed_kv[:num_tokens], k_pe[:num_tokens]], dim=-1)

    return q_fp4, q_scale, weights, k_fp4, k_scale, latent_cache


# ---------------------------------------------------------------------------
# CuTe DSL kernel & inline PTX
# ---------------------------------------------------------------------------

if _HAS_CUTLASS:

    def _asm(res, operands, text, constraints, *, loc=None, ip=None):
        return llvm.inline_asm(
            res,
            operands,
            text,
            constraints,
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _iv(value, *, loc=None, ip=None):
        return Int32(value).ir_value(loc=loc, ip=ip)

    def _lv(value, *, loc=None, ip=None):
        return Int64(value).ir_value(loc=loc, ip=ip)

    def _fv(value, *, loc=None, ip=None):
        return Float32(value).ir_value(loc=loc, ip=ip)

    @dsl_user_op
    def _ld_v4_b32(addr, *, loc=None, ip=None):
        res = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            loc=loc,
            ip=ip,
        )
        return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))

    @dsl_user_op
    def _ld_bf16_as_f32(addr, *, loc=None, ip=None):
        """The bf16 at ``addr`` widened to fp32 (exact)."""
        return Float32(
            _asm(
                T.f32(),
                [_lv(addr, loc=loc, ip=ip)],
                "{\n.reg .b32 r;\nld.global.u16 r, [$1];\nshl.b32 r, r, 16;\nmov.b32 $0, r;\n}",
                "=f,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _ld_relaxed_s64(addr, *, loc=None, ip=None):
        """Relaxed GPU-scope load kept ahead of branches by ptxas so it overlaps row loads."""
        return Int64(
            _asm(
                T.i64(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.relaxed.gpu.global.s64 $0, [$1];",
                "=l,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_v4_b32(addr, words, *, loc=None, ip=None):
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in words],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_b32(addr, value, *, loc=None, ip=None):
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
            "st.global.b32 [$0], $1;",
            "l,r",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _st_f32(addr, value, *, loc=None, ip=None):
        _asm(
            None,
            [_lv(addr, loc=loc, ip=ip), _fv(value, loc=loc, ip=ip)],
            "st.global.f32 [$0], $1;",
            "l,f",
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _weight_fp4(w, weight_scale, *, loc=None, ip=None):
        """``w * weight_scale``: one IEEE fp32 round-to-nearest multiply (no flush)."""
        return Float32(
            _asm(
                T.f32(),
                [_fv(w, loc=loc, ip=ip), _fv(weight_scale, loc=loc, ip=ip)],
                "mul.rn.f32 $0, $1, $2;",
                "=f,f,f",
                loc=loc,
                ip=ip,
            )
        )

    def _quant_row_fp4_ptx() -> str:
        """PTX of :func:`_quant_row_fp4`: group-32 UE8M0 scales + ties-toward-zero E2M1 codes."""
        lines = [
            ".reg .b32 r, e, m, exp_u, b1, b2, b3, c, pack;",
            ".reg .f32 f<8>, a, t, sc, inv, ax;",
            ".reg .pred p;",
        ]
        # Unpack 4 bf16x2 words ($2..$5) into fp32 f0..f7 (low half = even, high half = odd).
        for i in range(4):
            lines += [
                f"shl.b32 r, ${2 + i}, 16;",
                f"mov.b32 f{2 * i}, r;",
                f"and.b32 r, ${2 + i}, 0xFFFF0000;",
                f"mov.b32 f{2 * i + 1}, r;",
            ]
        # Local amax over this lane's 8 elements.
        lines.append("abs.f32 a, f0;")
        for i in range(1, 8):
            lines += [f"abs.f32 t, f{i};", "max.f32 a, a, t;"]
        # Reduce amax across the 4 lanes (= 32 elements) of this MXFP4 block.
        for offset in (2, 1):
            lines += [
                f"shfl.sync.bfly.b32 t, a, {offset}, 0x1f, 0xffffffff;",
                "max.f32 a, a, t;",
            ]
        # UE8M0 scale: ceil_pow2(max(amax, 1e-12) * (1 / 6)).
        lines += [
            f"max.f32 a, a, {_MIN_AMAX};",
            f"mul.rn.f32 sc, a, {_INV_E2M1_MAX};",
            "mov.b32 r, sc;",
            "and.b32 e, r, 0x7F800000;",
            "and.b32 m, r, 0x007FFFFF;",
            "setp.ne.u32 p, m, 0;",
            "@p add.u32 e, e, 0x00800000;",
            # Exact power-of-2 reciprocal: 2^(127 - exp) = (254 - exp) << 23 = 0x7F000000 - e.
            # All finite bf16 values have exp in [85, 253]; clamp prevents wrap on Inf.
            "min.u32 r, e, 0x7E800000;",
            "sub.u32 r, 0x7F000000, r;",
            "mov.b32 inv, r;",
            # Gather the 4 UE8M0 bytes onto row-lane 0 (warp lanes 0 and 16) via XOR 4, 8, 12.
            "shr.u32 exp_u, e, 23;",
            "and.b32 exp_u, exp_u, 0xFF;",
            "shfl.sync.bfly.b32 b1, exp_u, 4, 0x1f, 0xffffffff;",
            "shfl.sync.bfly.b32 b2, exp_u, 8, 0x1f, 0xffffffff;",
            "shfl.sync.bfly.b32 b3, exp_u, 12, 0x1f, 0xffffffff;",
            "shl.b32 b1, b1, 8;",
            "shl.b32 b2, b2, 16;",
            "shl.b32 b3, b3, 24;",
            "or.b32 r, exp_u, b1;",
            "or.b32 r, r, b2;",
            "or.b32 $0, r, b3;",
        ]
        # Quantize f0..f7 to ties-toward-zero E2M1 and pack 8 nibbles little-endian into $1.
        for i in range(8):
            lines += [
                f"mul.rn.f32 t, f{i}, inv;",
                "abs.f32 ax, t;",
                f"min.f32 ax, ax, {_FP4_MAX};",
                "mov.b32 c, 0;",
            ]
            for thr in _E2M1_THRESHOLDS:
                lines += [f"setp.gt.f32 p, ax, {thr};", "@p add.u32 c, c, 1;"]
            lines += [
                "setp.lt.f32 p, t, 0f00000000;",
                "setp.ne.and.u32 p, c, 0, p;",
                "@p or.b32 c, c, 8;",
            ]
            if i == 0:
                lines.append("mov.b32 pack, c;")
            else:
                lines += [f"shl.b32 c, c, {4 * i};", "or.b32 pack, pack, c;"]
        lines.append("mov.b32 $1, pack;")
        return "{\n" + "\n".join(lines) + "\n}"

    _QUANT_ROW_FP4_PTX = _quant_row_fp4_ptx()

    @dsl_user_op
    def _quant_row_fp4(words, *, loc=None, ip=None):
        """``(packed_scale, packed_fp4)`` for this lane's 8 bf16 values (four 32-bit words) of a
        128-wide row held by 16 consecutive lanes. ``packed_scale`` holds the row's four little-
        endian UE8M0 bytes on row-lane 0; ``packed_fp4`` holds this lane's 4 packed E2M1 bytes.
        All 32 lanes of the warp must execute it (butterfly shuffles)."""
        res = _asm(
            llvm.StructType.get_literal([T.i32(), T.i32()]),
            [_iv(w, loc=loc, ip=ip) for w in words],
            _QUANT_ROW_FP4_PTX,
            "=r,=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
        return (
            Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
            Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        )

    class DsaFp4DecodePrologueKernel:
        """See the module docstring.

        Args:
            n_heads: H, query rows per token.
            tokens_per_block: P, tokens per index-key cache page (0 when ``with_cache=False``).
            rows_per_cta: R, even rows per CTA dividing ``n_heads``.
            with_k_norm: Fuse ``index_key_norm_row`` LayerNorm onto raw BF16 K before FP4 quant.
            with_cache: Scatter quantized K bytes and packed UE8M0 scale into paged ``k_cache``.
            latent_dims: ``(kv_lora_rank, rope_dim)`` to also write
                ``latent_cache = cat([compressed_kv, k_pe], -1)`` (bf16, multiples of 8), or None.
        """

        def __init__(
            self,
            n_heads: int,
            tokens_per_block: int,
            rows_per_cta: int,
            with_k_norm: bool = False,
            with_cache: bool = True,
            latent_dims: tuple[int, int] | None = None,
        ):
            if rows_per_cta < 2 or rows_per_cta % 2 or n_heads % rows_per_cta:
                raise ValueError(
                    f"rows_per_cta={rows_per_cta} must be an even divisor of n_heads={n_heads}"
                )
            if with_cache and tokens_per_block <= 0:
                raise ValueError(
                    f"tokens_per_block must be positive when with_cache=True, got {tokens_per_block}"
                )
            if latent_dims is not None and (latent_dims[0] % 8 or latent_dims[1] % 8):
                raise ValueError(f"latent dims must be multiples of 8, got {latent_dims}")
            self.n_heads = n_heads
            self.page_bytes = tokens_per_block * BYTES_PER_TOKEN if with_cache else 0
            self.rows = rows_per_cta
            self.threads = rows_per_cta * _LANES_PER_ROW
            self.with_k_norm = with_k_norm
            self.with_cache = with_cache
            self.with_latent = latent_dims is not None
            self.latent_chunks = (
                0 if latent_dims is None else (latent_dims[0] + latent_dims[1]) // 8
            )
            self.ckv_chunks = 0 if latent_dims is None else latent_dims[0] // 8

        @cute.jit
        def __call__(
            self,
            q: Int64,
            q_row_stride: Int64,
            k: Int64,
            k_row_stride: Int64,
            w: Int64,
            w_row_stride: Int64,
            k_norm_w: Int64,
            k_norm_b: Int64,
            q_fp4: Int64,
            q_scale: Int64,
            weights: cute.Tensor,
            k_fp4: Int64,
            k_scale: Int64,
            cache: Int64,
            page_stride: Int64,
            slot_fp4: Int64,
            slot_scale: Int64,
            ckv: Int64,
            ckv_row_stride: Int64,
            k_pe: Int64,
            k_pe_row_stride: Int64,
            latent: Int64,
            num_tokens: Int32,
            weight_scale: Float32,
            k_norm_eps: Float32,
            stream,
        ):
            k_ctas = (num_tokens + (self.rows - 1)) // self.rows
            q_ctas = num_tokens * (self.n_heads // self.rows)
            l_ctas = (
                (num_tokens * self.latent_chunks + (self.threads - 1)) // self.threads
                if cutlass.const_expr(self.with_latent)
                else Int32(0)
            )
            self.kernel(
                q,
                q_row_stride,
                k,
                k_row_stride,
                w,
                w_row_stride,
                k_norm_w,
                k_norm_b,
                q_fp4,
                q_scale,
                weights,
                k_fp4,
                k_scale,
                cache,
                page_stride,
                slot_fp4,
                slot_scale,
                ckv,
                ckv_row_stride,
                k_pe,
                k_pe_row_stride,
                latent,
                num_tokens,
                weight_scale,
                k_norm_eps,
            ).launch(
                grid=(k_ctas + q_ctas + l_ctas, 1, 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            q: Int64,
            q_row_stride: Int64,
            k: Int64,
            k_row_stride: Int64,
            w: Int64,
            w_row_stride: Int64,
            k_norm_w: Int64,
            k_norm_b: Int64,
            q_fp4: Int64,
            q_scale: Int64,
            weights: cute.Tensor,
            k_fp4: Int64,
            k_scale: Int64,
            cache: Int64,
            page_stride: Int64,
            slot_fp4: Int64,
            slot_scale: Int64,
            ckv: Int64,
            ckv_row_stride: Int64,
            k_pe: Int64,
            k_pe_row_stride: Int64,
            latent: Int64,
            num_tokens: Int32,
            weight_scale: Float32,
            k_norm_eps: Float32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            row = tidx // _LANES_PER_ROW
            lane = tidx - row * _LANES_PER_ROW
            col_bytes = Int64(lane * 16)
            out_col = Int64(lane * 4)
            k_ctas = (num_tokens + (self.rows - 1)) // self.rows
            kq_ctas = k_ctas + num_tokens * (self.n_heads // self.rows)
            weights_out = weights.iterator.toint()

            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

            if bid < k_ctas:
                token = bid * self.rows + row
                # Out-of-bounds rows quantize a valid row so every warp lane joins the shuffles,
                # and store nothing.
                src_token = token
                if token >= num_tokens:
                    src_token = num_tokens - 1
                t = Int64(src_token)
                words = _ld_v4_b32(k + t * k_row_stride * 2 + col_bytes)
                if cutlass.const_expr(self.with_cache):
                    fp4_slot = _ld_relaxed_s64(slot_fp4 + t * 8)
                    scale_slot = _ld_relaxed_s64(slot_scale + t * 8)
                if cutlass.const_expr(self.with_k_norm):
                    words = index_key_norm_row(
                        words,
                        k_norm_w + Int64(lane * 32),
                        k_norm_b + Int64(lane * 32),
                        k_norm_eps,
                    )
                packed_scale, packed_fp4 = _quant_row_fp4(words)
                if token < num_tokens:
                    _st_b32(k_fp4 + t * PACKED_HEAD_DIM + out_col, packed_fp4)
                    if lane == 0:
                        _st_b32(k_scale + t * 4, packed_scale)
                    if cutlass.const_expr(self.with_cache):
                        if fp4_slot >= Int64(0):
                            if scale_slot >= Int64(0):
                                page = fp4_slot // self.page_bytes
                                dst = (
                                    cache
                                    + page * page_stride
                                    + (fp4_slot - page * self.page_bytes)
                                    + out_col
                                )
                                _st_b32(dst, packed_fp4)
                                if lane == 0:
                                    scale_page = scale_slot // self.page_bytes
                                    scale_dst = (
                                        cache
                                        + scale_page * page_stride
                                        + (scale_slot - scale_page * self.page_bytes)
                                    )
                                    _st_b32(scale_dst, packed_scale)
            elif bid < kq_ctas:
                q_row = (bid - k_ctas) * self.rows + row
                token = q_row // self.n_heads
                head = q_row - token * self.n_heads
                t = Int64(token)
                words = _ld_v4_b32(q + (t * q_row_stride + Int64(head * HEAD_DIM)) * 2 + col_bytes)
                w_value = _ld_bf16_as_f32(w + (t * w_row_stride + Int64(head)) * 2)
                packed_scale, packed_fp4 = _quant_row_fp4(words)
                r = Int64(q_row)
                _st_b32(q_fp4 + r * PACKED_HEAD_DIM + out_col, packed_fp4)
                if lane == 0:
                    _st_b32(q_scale + r * 4, packed_scale)
                    _st_f32(weights_out + r * 4, _weight_fp4(w_value, weight_scale))
            else:
                if cutlass.const_expr(self.with_latent):
                    chunk = (bid - kq_ctas) * self.threads + tidx
                    if chunk < num_tokens * self.latent_chunks:
                        token = chunk // self.latent_chunks
                        j = chunk - token * self.latent_chunks
                        t = Int64(token)
                        src = ckv + t * ckv_row_stride * 2 + Int64(j * 16)
                        if j >= self.ckv_chunks:
                            src = k_pe + t * k_pe_row_stride * 2 + Int64((j - self.ckv_chunks) * 16)
                        v = _ld_v4_b32(src)
                        _st_v4_b32(latent + (t * self.latent_chunks + Int64(j)) * 16, v)

    DsaFp4DecodePrologueKernel.kernel.set_name_prefix(
        DsaFp4DecodePrologueKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    _COMPILED: dict = {}

    def _cache_key(
        n_heads: int,
        tokens_per_block: int,
        rows_per_cta: int,
        with_k_norm: bool,
        with_cache: bool,
        latent_dims: tuple[int, int] | None,
    ) -> tuple:
        return (
            n_heads,
            tokens_per_block if with_cache else 0,
            rows_per_cta,
            bool(with_k_norm),
            bool(with_cache),
            latent_dims,
        )

    def is_compiled(
        n_heads: int,
        tokens_per_block: int = 0,
        *,
        rows_per_cta: int | None = None,
        with_k_norm: bool = False,
        with_cache: bool = True,
        latent_dims: tuple[int, int] | None = None,
    ) -> bool:
        """Whether the specialization for this configuration is already compiled."""
        r = default_rows_per_cta(n_heads) if rows_per_cta is None else rows_per_cta
        key = _cache_key(n_heads, tokens_per_block, r, with_k_norm, with_cache, latent_dims)
        return key in _COMPILED

    def compile_kernel(
        n_heads: int,
        tokens_per_block: int,
        rows_per_cta: int,
        with_k_norm: bool = False,
        with_cache: bool = True,
        latent_dims: tuple[int, int] | None = None,
        *,
        options: str = "--opt-level 2 --enable-tvm-ffi",
    ):
        """Compile :class:`DsaFp4DecodePrologueKernel` for one configuration."""
        kernel = DsaFp4DecodePrologueKernel(
            n_heads, tokens_per_block, rows_per_cta, with_k_norm, with_cache, latent_dims
        )
        a = Int64(1 << 20)
        weights_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (cute.sym_int(), n_heads), stride_order=(1, 0)
        )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return cute.compile(
            kernel,
            *([a] * 10),
            weights_fake,
            *([a] * 11),
            Int32(1),
            Float32(1.0),
            Float32(1e-6),
            stream,
            options=options,
        )

    def _compiled(
        n_heads: int,
        tokens_per_block: int,
        rows_per_cta: int,
        with_k_norm: bool,
        with_cache: bool,
        latent_dims: tuple[int, int] | None,
    ):
        key = _cache_key(
            n_heads, tokens_per_block, rows_per_cta, with_k_norm, with_cache, latent_dims
        )
        compiled = _COMPILED.get(key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "dsa_fp4_decode_prologue compiles on its first call for a configuration; "
                    "make that call before CUDA graph capture"
                )
            compiled = compile_kernel(*key)
            _COMPILED[key] = compiled
        return compiled

    def dsa_fp4_decode_prologue_into(
        q: torch.Tensor,
        k: torch.Tensor,
        weights_bf16: torch.Tensor,
        weight_scale: float,
        num_tokens: int,
        q_fp4: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        k_fp4: torch.Tensor,
        k_scale: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        slot_mapping_fp4: torch.Tensor | None = None,
        slot_mapping_scale: torch.Tensor | None = None,
        compressed_kv: torch.Tensor | None = None,
        k_pe: torch.Tensor | None = None,
        latent_cache: torch.Tensor | None = None,
        k_norm_weight: torch.Tensor | None = None,
        k_norm_bias: torch.Tensor | None = None,
        k_norm_eps: float = 1e-6,
        rows_per_cta: int | None = None,
    ) -> None:
        """Launch the fused MXFP4 prologue on the current stream for the first ``num_tokens`` rows.

        Inputs: ``q`` bf16 ``[>= T, H, 128]`` (contiguous heads, 16-byte aligned rows), ``k`` bf16
        ``[>= T, 128]`` (16-byte aligned rows), ``weights_bf16`` bf16 ``[>= T, H]`` (unit inner
        stride). Optional fused LayerNorm on ``k`` when ``k_norm_weight`` / ``k_norm_bias`` (fp32
        ``[128]``, contiguous, 16-byte aligned) are provided. Optional paged cache scatter when
        ``k_cache`` (``supports_cache_layout``) and int64 ``slot_mapping_fp4`` /
        ``slot_mapping_scale`` are provided. Optional MLA latent concat when ``compressed_kv``,
        ``k_pe`` and ``latent_cache`` are provided.

        Outputs (contiguous): ``q_fp4`` int8 ``[T * H, 64]``, ``q_scale`` int32 ``[T * H, 1]``,
        ``weights`` fp32 ``[T, H]``, ``k_fp4`` int8 ``[T, 64]``, ``k_scale`` int32 ``[T, 1]``.
        """
        if num_tokens == 0:
            return
        n_heads = q.shape[1]
        r = default_rows_per_cta(n_heads) if rows_per_cta is None else rows_per_cta
        if not supports_inputs(q, k, weights_bf16, k_norm_weight, k_norm_bias, r):
            raise ValueError(
                "dsa_fp4_decode_prologue takes bf16 q [T, H, 128] with contiguous heads, "
                "bf16 k [T, 128] with 16-byte aligned rows, bf16 weights [T, H] with unit inner "
                "stride, and optional contiguous 16-byte aligned fp32 [128] k_norm weight/bias"
            )
        with_k_norm = k_norm_weight is not None
        knw_ptr = k_norm_weight.data_ptr() if with_k_norm else 0
        knb_ptr = k_norm_bias.data_ptr() if with_k_norm else 0

        with_cache = k_cache is not None
        tokens_per_block = 0
        cache_ptr = page_stride = slot_fp4_ptr = slot_scale_ptr = 0
        if with_cache:
            if (
                slot_mapping_fp4 is None
                or slot_mapping_scale is None
                or not supports_cache_layout(k_cache)
            ):
                raise ValueError(
                    "dsa_fp4_decode_prologue cache scatter takes uint8 [pages, P, 1, 68] cache "
                    "with contiguous tokens within a page and int64 slot mappings"
                )
            tokens_per_block = k_cache.shape[1]
            cache_ptr = k_cache.data_ptr()
            page_stride = k_cache.stride(0)
            slot_fp4_ptr = slot_mapping_fp4.data_ptr()
            slot_scale_ptr = slot_mapping_scale.data_ptr()

        latent_dims = None
        ckv_ptr = ckv_stride = pe_ptr = pe_stride = latent_ptr = 0
        if latent_cache is not None:
            if (
                compressed_kv is None
                or k_pe is None
                or not supports_latent_inputs(compressed_kv, k_pe)
            ):
                raise ValueError(
                    "the latent_cache copy takes bf16 compressed_kv and k_pe rows (16-byte "
                    "aligned, widths multiples of 8)"
                )
            latent_dims = (compressed_kv.shape[-1], k_pe.shape[-1])
            if not (
                latent_cache.is_contiguous()
                and latent_cache.dtype == torch.bfloat16
                and latent_cache.data_ptr() % 16 == 0
                and latent_cache.shape[-1] == latent_dims[0] + latent_dims[1]
            ):
                raise ValueError(
                    "latent_cache must be contiguous, 16-byte aligned bf16 of joint width"
                )
            ckv_ptr, ckv_stride = compressed_kv.data_ptr(), compressed_kv.stride(0)
            pe_ptr, pe_stride = k_pe.data_ptr(), k_pe.stride(0)
            latent_ptr = latent_cache.data_ptr()

        compiled = _compiled(n_heads, tokens_per_block, r, with_k_norm, with_cache, latent_dims)
        compiled(
            q.data_ptr(),
            q.stride(0),
            k.data_ptr(),
            k.stride(0),
            weights_bf16.data_ptr(),
            weights_bf16.stride(0),
            knw_ptr,
            knb_ptr,
            q_fp4.data_ptr(),
            q_scale.data_ptr(),
            weights,
            k_fp4.data_ptr(),
            k_scale.data_ptr(),
            cache_ptr,
            page_stride,
            slot_fp4_ptr,
            slot_scale_ptr,
            ckv_ptr,
            ckv_stride,
            pe_ptr,
            pe_stride,
            latent_ptr,
            num_tokens,
            float(weight_scale),
            float(k_norm_eps),
        )


__all__ = [
    "BYTES_PER_TOKEN",
    "FP4_BLOCK_SIZE",
    "HEAD_DIM",
    "PACKED_HEAD_DIM",
    "default_rows_per_cta",
    "dsa_fp4_decode_prologue_ref",
    "index_key_norm_ref",
    "quant_mxfp4_ref",
    "supports_cache_layout",
    "supports_inputs",
    "supports_latent_inputs",
]
if _HAS_CUTLASS:
    __all__ += [
        "DsaFp4DecodePrologueKernel",
        "compile_kernel",
        "dsa_fp4_decode_prologue_into",
        "is_compiled",
    ]
