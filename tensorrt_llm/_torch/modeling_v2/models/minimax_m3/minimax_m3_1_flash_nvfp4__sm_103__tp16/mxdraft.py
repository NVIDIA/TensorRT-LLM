# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXDRAFT: the DSpark drafter's decode projections on this target's MXFP8 GEMV.

The drafter checkpoint ships its linears as MXFP8 (E4M3 codes, one UE8M0 scale per 32 columns) and the stock drafter
dequantizes them to BF16 at load, so every decode pass streams twice the bytes it needs. MXDRAFT recovers the MXFP8
form of each BF16 weight (exactly: the recovery is checked to dequantize back to the same BF16 bits, else the
projection is left alone) and routes the projection's GEMM to ``m3_mx_gemv_bf16`` for decode inputs it serves; any
other call runs the Linear unchanged. The activation is quantized to MXFP8 inside the GEMV, so the output is not the
stock BF16 GEMM's: drafter-only precision, gated on natural AL. Row-parallel projections keep
their all-reduce (only the Linear's GEMM is replaced).
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch

from .ops.comm.m3_mc_allreduce_norm import swizzle_sf
from .ops.mx_gemv import op as _gemv

E4M3_MAX = 448.0
BLOCK = 32


def mxfp8_from_bf16(weight: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The MXFP8 form (E4M3 codes [N, K], UE8M0 scale bytes [N, K / 32]) of a BF16 weight that is exactly an MXFP8
    dequantization, or None. Each block takes the smallest power-of-two scale that fits its amax in E4M3, which is at
    most the shipped scale, so the codes are exact whenever the weight came from MXFP8."""
    if weight.dtype != torch.bfloat16 or weight.dim() != 2 or weight.shape[1] % BLOCK != 0:
        return None
    n, k = weight.shape
    blocks = weight.float().view(n, k // BLOCK, BLOCK)
    amax = blocks.abs().amax(-1)
    exp = torch.ceil(torch.log2(amax.clamp_min(2.0**-126) / E4M3_MAX)).clamp(-127, 127)
    scale = torch.exp2(exp).unsqueeze(-1)
    codes = (blocks / scale).to(torch.float8_e4m3fn)
    back = (codes.float() * scale).view(n, k).to(torch.bfloat16)
    if not torch.equal(back, weight):
        return None
    return codes.view(n, k).contiguous(), (exp + 127).to(torch.uint8).contiguous()


def _projections(draft_model) -> Iterable[torch.nn.Module]:
    for layer in getattr(getattr(draft_model, "model", None), "layers", []) or []:
        attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
        for lin in (
            getattr(attn, "qkv_proj", None),
            getattr(attn, "o_proj", None),
            getattr(mlp, "gate_up_proj", None),
            getattr(mlp, "down_proj", None),
        ):
            if lin is not None:
                yield lin


def route_mx_linears(draft_model, rows: Iterable[int]) -> int:
    """Route each drafter projection whose BF16 weight is an exact MXFP8 dequantization to the MXFP8 GEMV for 2-D
    contiguous bf16 inputs of the given row counts (the decode passes'); compiles those kernels now (outside capture).
    Returns how many projections were routed."""
    rows = sorted({int(m) for m in rows if 0 < int(m) <= _gemv.MAX_TOKENS})
    n_routed = 0
    for lin in _projections(draft_model):
        weight = getattr(lin, "weight", None)
        if (
            weight is None
            or getattr(lin, "bias", None) is not None
            or getattr(lin, "_m31_mxdraft", None) is not None
        ):
            continue
        rec = mxfp8_from_bf16(weight.data)
        if rec is None:
            continue
        n, k = weight.shape
        served = tuple(m for m in rows if _gemv.serves(n, k, m, True))
        if not served:
            continue
        w8, sf = rec[0], swizzle_sf(rec[1])
        for m in served:
            _gemv.precompile(w8, sf, m, True)
        original = lin.apply_linear

        def apply_linear(
            input,
            bias,
            lora_params=None,
            layer_idx=None,
            *,
            _o=original,
            _w8=w8,
            _sf=sf,
            _served=served,
        ):
            if (
                bias is None
                and not lora_params
                and isinstance(input, torch.Tensor)
                and input.dtype == torch.bfloat16
                and input.dim() == 2
                and input.shape[0] in _served
                and input.is_contiguous()
            ):
                out = _gemv.m3_mx_gemv_bf16(input, _w8, _sf)
                if out is not None:
                    return out
            return _o(input, bias, lora_params, layer_idx)

        lin._m31_mxdraft = (w8, sf, served)
        lin.apply_linear = apply_linear
        n_routed += 1
    return n_routed


# The swigluoai constants the gate_up epilogue's activation compiles in (m3_mx_gemv_kernel._swiglu_oai_bf16x2).
_SWIGLU_OAI = (7.0, 1.702, 1.0)  # (limit, alpha, beta)
_EPI_TAKEN: set = set()


def _epi_log_once(what: str) -> None:
    if what not in _EPI_TAKEN:
        _EPI_TAKEN.add(what)
        from tensorrt_llm.logger import logger

        logger.info(f"[M3 dispatch] {what} taken")


def _layers(draft_model):
    return getattr(getattr(draft_model, "model", None), "layers", []) or []


def route_mx_swiglu(draft_model) -> int:
    """DRAFT_SWIGLU_EPI: each drafter MLP whose gate_up runs on the MXFP8 GEMV (``route_mx_linears`` first) and whose
    activation is the bf16 swigluoai (limit 7, alpha 1.702, beta 1) takes, for the row counts that GEMV serves, one
    launch for gate_up + activation: the GEMV over the gate_up rows in ``swiglu_row_order`` with the activation in its
    owner epilogue (bit for bit the GEMV's bf16 rows through the Triton silu_and_mul), then down_proj as before. Every
    other call runs the MLP unchanged. Compiles the kernels now (outside capture); returns how many MLPs were routed.
    Keeps a reordered copy of each gate_up's E4M3 rows and scales (N x K + N x K / 32 bytes per layer)."""
    import torch.nn.functional as F

    n_routed = 0
    for layer in _layers(draft_model):
        mlp = getattr(layer, "mlp", None)
        lin = getattr(mlp, "gate_up_proj", None)
        rec = getattr(lin, "_m31_mxdraft", None)
        down = getattr(mlp, "down_proj", None)
        if (
            rec is None
            or down is None
            or getattr(mlp, "_m31_swiglu_epi", None) is not None
            or getattr(mlp, "activation", None) is not F.silu
            or getattr(mlp, "split_gate_up", True)
            or (mlp.swiglu_limit, mlp.swiglu_alpha, mlp.swiglu_beta) != _SWIGLU_OAI
            or getattr(down, "has_fp8_qdq", False)
            or getattr(down, "has_w4a8_nvfp4_fp8", False)
        ):
            continue
        full = mxfp8_from_bf16(lin.weight.data)
        if full is None:
            continue
        n = full[0].shape[0]
        order = _gemv.swiglu_row_order(n, full[0].device)
        w8 = full[0][order].contiguous()
        sf = swizzle_sf(full[1][order].contiguous())
        served = tuple(
            m for m in rec[2] if _gemv.precompile(w8, sf, m, True, epi=_gemv.EPI_SWIGLU) is not None
        )
        if not served:
            continue
        original = mlp.forward

        def forward(
            x,
            all_rank_num_tokens=None,
            final_all_reduce_params=None,
            lora_params=None,
            *args,
            _o=original,
            _mlp=mlp,
            _w8=w8,
            _sf=sf,
            _served=served,
            **kwargs,
        ):
            if (
                not lora_params
                and not args
                and not kwargs
                and isinstance(x, torch.Tensor)
                and x.dtype == torch.bfloat16
                and x.dim() == 2
                and x.shape[0] in _served
                and x.is_contiguous()
            ):
                h2 = _gemv.m3_mx_gemv_bf16_swiglu(x, _w8, _sf)
                if h2 is not None:
                    _epi_log_once(
                        "DRAFT_SWIGLU_EPI: drafter gate_up GEMV writes the swigluoai activation"
                    )
                    return _mlp.down_proj(
                        h2, all_reduce_params=final_all_reduce_params, layer_idx=_mlp.layer_idx
                    )
            return _o(x, all_rank_num_tokens, final_all_reduce_params, lora_params, *args, **kwargs)

        mlp._m31_swiglu_epi = (w8, sf, served)
        mlp.forward = forward
        n_routed += 1
    return n_routed


def route_mx_qk_norm_rope(draft_model) -> int:
    """DRAFT_QK_NORM_ROPE_EPI: compile, for the row counts each routed drafter qkv_proj's GEMV serves, its variant whose
    owner epilogue also runs the q / k norm + RoPE + K / V append (``qkv_norm_rope_append``). Returns how many
    projections are ready."""
    n_ready = 0
    for layer in _layers(draft_model):
        lin = getattr(getattr(layer, "self_attn", None), "qkv_proj", None)
        rec = getattr(lin, "_m31_mxdraft", None)
        if rec is None or getattr(lin, "_m31_qk_epi", None) is not None:
            continue
        w8, sf, rows = rec
        served = tuple(
            m
            for m in rows
            if _gemv.precompile(w8, sf, m, True, epi=_gemv.EPI_QK_NORM_ROPE) is not None
        )
        if served:
            lin._m31_qk_epi = served
            n_ready += 1
    return n_ready


def qkv_norm_rope_append(qkv_proj, x, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox,
                         paged_kv_cache, batch_indices, append_positions, kv_indices, kv_indptr):  # fmt: skip
    """The drafter's ``qkv_proj(x)`` followed by catalog ``qk_norm_rope_append`` on its output, as one GEMV launch with
    the norm, RoPE and K / V append in its owner epilogue: (qkv, q, k) with the same bits (and the same cache writes),
    or None (nothing launched) where it does not reproduce them; the caller then runs the stock lines."""
    from .ops.dspark import dspark_qk_norm_rope as _qknr

    served = getattr(qkv_proj, "_m31_qk_epi", None)
    if (
        served is None
        or not is_neox
        or head_dim != _gemv.QK_HEAD_DIM
        or not isinstance(x, torch.Tensor)
        or x.dim() != 2
        or x.shape[0] not in served
        or not _qknr._plain_rmsnorm(q_norm)
        or not _qknr._plain_rmsnorm(k_norm)
        or float(q_norm.variance_epsilon) != float(k_norm.variance_epsilon)
        or getattr(qkv_proj, "bias", None) is not None
    ):
        return None
    w8, sf, _ = qkv_proj._m31_mxdraft
    out = _gemv.m3_mx_gemv_bf16_qk_norm_rope(
        x, w8, sf, q_size, kv_size, float(q_norm.variance_epsilon), q_norm.weight, k_norm.weight, positions,
        cos_sin_cache, (paged_kv_cache, batch_indices, append_positions, kv_indices, kv_indptr),
    )  # fmt: skip
    if out is not None:
        _epi_log_once(
            "DRAFT_QK_NORM_ROPE_EPI: drafter qkv GEMV runs the q / k norm + RoPE + K / V append"
        )
    elif "qk_decline" not in _EPI_TAKEN:
        _EPI_TAKEN.add("qk_decline")
        from tensorrt_llm.logger import logger

        logger.warning(
            "[M3 dispatch] DRAFT_QK_NORM_ROPE_EPI declined (stock qkv + qk_norm_rope_append run): x "
            f"{tuple(x.shape)} {x.dtype}, positions {positions.dtype}, cos_sin {tuple(cos_sin_cache.shape)} "
            f"{cos_sin_cache.dtype}, cache {paged_kv_cache.dtype} {tuple(paged_kv_cache.shape)}, index dtypes "
            f"{[t.dtype for t in (batch_indices, append_positions, kv_indices, kv_indptr)]}"
        )
    return out
