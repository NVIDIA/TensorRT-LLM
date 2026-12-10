# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hy4-Flash 4-stream signed-sqrt gated Engram combine + masked residual add.

Adapted from `deepseek_v41/ops/residual/engram_gate.py` and
`tensorrt_llm/_torch/modules/engram/functional.py` (Apache-2.0, NVIDIA), extended to
match HuggingFace `HYV4FlashEngramLayer.forward` + `HYV4FlashDecoderLayer.forward`
residual add (`modeling_hy_v4_flash.py`) for `HYV4FlashForConditionalGeneration`:

- Consumes the 4-stream residual `hidden_states` (`[T, hc_mult, D]` BF16) and the
  keys-first fused KV projection output `kv` (`[T, (hc_mult + 1) * D]` BF16,
  containing `[key_0, ..., key_{hc_mult-1}, value]`).
- Applies per-stream key/query RMSNorm with `eps = torch.finfo(torch.float32).eps`
  (`1.1920928955078125e-07`, verified bit-exact against PyTorch
  `nn.RMSNorm(3072, eps=None)` on BF16 inputs), scaled dot product `D**-0.5`,
  signed-sqrt `sqrt(max(|dot|, 1e-6)) * sign(dot)`, and sigmoid gating.
- Computes `main_signal = unified_pre_gamma * unified_rmsnorm(value)` with
  unweighted RMSNorm (`nn.RMSNorm(3072, eps=None, elementwise_affine=False)`),
  combines `(gate + unified_per_hc_scales[c]) * main_signal`, and adds into
  `hidden_states[:, c, :]` in FP32 with a single BF16 round on store.
- When `token_mask` (`[T]` bool, matching HF `ple_mask` and `engram_hash_lookback`'s
  `engram_mask`) is provided, rows with `token_mask[t] == False` skip `kv`/weight
  loads and copy `hidden_states[t]` through bit-identically (safe even if masked
  `kv` rows contain non-finite values).
- All row/stream pointer arithmetic runs in `int64` so addressing stays overflow-free
  well beyond `2^31 / 15360 = 139,810` rows.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Hy4-Flash checkpoint Engram combine geometry (verified against config.json & safetensors).
HC_MULT: int = 4
HIDDEN_SIZE: int = 3072
MAX_HIDDEN_SIZE: int = 4096
#: Exact epsilon used by PyTorch `nn.RMSNorm(3072, eps=None)` (affine & unweighted) on BF16 inputs.
DEFAULT_EPS: float = float(torch.finfo(torch.float32).eps)


@triton.jit(
    do_not_specialize=[
        "stride_h_t",
        "stride_h_c",
        "stride_kv_t",
        "stride_wk_c",
        "stride_wq_c",
        "stride_sc_c",
        "stride_out_t",
        "stride_out_c",
        "eps",
        "inv_sqrt_d",
    ]
)
def _engram_gated_combine_kernel(
    h_ptr,  # [T, HC, D] bfloat16 (unit last stride)
    kv_ptr,  # [T, (HC + 1) * D] bfloat16 (unit last stride; keys 0..HC-1 then value)
    wk_ptr,  # [HC, D] bfloat16 (unit last stride)
    wq_ptr,  # [HC, D] bfloat16 (unit last stride)
    gamma_ptr,  # [D] bfloat16 contiguous
    scales_ptr,  # [HC, D] bfloat16 (unit last stride)
    mask_ptr,  # [T] bool contiguous (unused when HAS_MASK=False)
    out_ptr,  # [T, HC, D] bfloat16 contiguous
    stride_h_t,
    stride_h_c,
    stride_kv_t,
    stride_wk_c,
    stride_wq_c,
    stride_sc_c,
    stride_out_t,
    stride_out_c,
    eps,
    inv_sqrt_d,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """One program per `(token t, stream c)`: masked passthrough or fused RMSNorm + signed-sqrt
    sigmoid gate + unified value norm + branch scale + FP32 residual add."""
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)

    stride_h_t_i64 = tl.zeros((), dtype=tl.int64) + stride_h_t
    stride_h_c_i64 = tl.zeros((), dtype=tl.int64) + stride_h_c
    stride_kv_t_i64 = tl.zeros((), dtype=tl.int64) + stride_kv_t
    stride_wk_c_i64 = tl.zeros((), dtype=tl.int64) + stride_wk_c
    stride_wq_c_i64 = tl.zeros((), dtype=tl.int64) + stride_wq_c
    stride_sc_c_i64 = tl.zeros((), dtype=tl.int64) + stride_sc_c
    stride_out_t_i64 = tl.zeros((), dtype=tl.int64) + stride_out_t
    stride_out_c_i64 = tl.zeros((), dtype=tl.int64) + stride_out_c

    d = tl.arange(0, BLOCK_D)
    d_i64 = d.to(tl.int64)
    d_mask = d < D

    h_row = h_ptr + t * stride_h_t_i64 + c * stride_h_c_i64 + d_i64
    out_row = out_ptr + t * stride_out_t_i64 + c * stride_out_c_i64 + d_i64

    if HAS_MASK:
        active = tl.load(mask_ptr + t).to(tl.int1)
        if not active:
            h_raw = tl.load(h_row, mask=d_mask, other=0.0)
            tl.store(out_row, h_raw, mask=d_mask)
            return

    eps_f32 = tl.zeros((), dtype=tl.float32) + eps
    inv_sqrt_d_f32 = tl.zeros((), dtype=tl.float32) + inv_sqrt_d

    h = tl.load(h_row, mask=d_mask, other=0.0).to(tl.float32)
    kv_base = kv_ptr + t * stride_kv_t_i64
    k = tl.load(kv_base + c * D + d_i64, mask=d_mask, other=0.0).to(tl.float32)
    wk = tl.load(wk_ptr + c * stride_wk_c_i64 + d_i64, mask=d_mask, other=0.0).to(tl.float32)
    wq = tl.load(wq_ptr + c * stride_wq_c_i64 + d_i64, mask=d_mask, other=0.0).to(tl.float32)

    h_mean_sq = tl.sum(tl.where(d_mask, h * h, 0.0), axis=0) / D
    k_mean_sq = tl.sum(tl.where(d_mask, k * k, 0.0), axis=0) / D
    h_rstd = libdevice.rsqrt(h_mean_sq + eps_f32)
    k_rstd = libdevice.rsqrt(k_mean_sq + eps_f32)
    dot = (
        tl.sum(tl.where(d_mask, (k * wk) * (h * wq), 0.0), axis=0)
        * (k_rstd * h_rstd)
        * inv_sqrt_d_f32
    )

    # Exact match to PyTorch `gate.sign()` (including `sign(+/-0.0) == 0.0`).
    sign = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
    signed_root = tl.sqrt(tl.maximum(tl.abs(dot), 1.0e-6)) * sign
    gate = 1.0 / (1.0 + libdevice.exp(-signed_root))

    v = tl.load(kv_base + HC * D + d_i64, mask=d_mask, other=0.0).to(tl.float32)
    v_mean_sq = tl.sum(tl.where(d_mask, v * v, 0.0), axis=0) / D
    v_rstd = libdevice.rsqrt(v_mean_sq + eps_f32)
    gamma = tl.load(gamma_ptr + d_i64, mask=d_mask, other=0.0).to(tl.float32)
    scale = tl.load(scales_ptr + c * stride_sc_c_i64 + d_i64, mask=d_mask, other=0.0).to(tl.float32)

    main_signal = gamma * (v * v_rstd)
    out = tl.fma(gate + scale, main_signal, h)
    tl.store(out_row, out.to(out_ptr.dtype.element_ty), mask=d_mask)


class EngramGatedCombine(OpWrapper):
    """Fused Hy4-Flash 4-stream signed-sqrt gated Engram combine + masked residual add.

    Takes explicit tensor arguments with no instance state:
    - ``hidden_states``: ``[T, hc_mult, hidden_size]`` ``bfloat16`` residual streams (unit last
      stride).
    - ``kv``: ``[T, (hc_mult + 1) * hidden_size]`` ``bfloat16`` fused KV projection output with
      keys ``0..hc_mult-1`` first and shared ``value`` last (unit last stride).
    - ``norm_key_weight``: ``[hc_mult, hidden_size]`` ``bfloat16`` per-stream key RMSNorm weights.
    - ``norm_query_weight``: ``[hc_mult, hidden_size]`` ``bfloat16`` per-stream query RMSNorm
      weights.
    - ``unified_pre_gamma``: ``[hidden_size]`` ``bfloat16`` contiguous post-norm value scale.
    - ``unified_per_hc_scales``: ``[hc_mult, hidden_size]`` ``bfloat16`` per-stream branch scales.
    - ``token_mask``: optional ``[T]`` ``bool`` contiguous mask (``True`` applies the Engram update;
      ``False`` passes ``hidden_states[t]`` through unchanged; ``None`` treats all tokens active).
    - ``eps``: RMSNorm epsilon (default ``torch.finfo(torch.float32).eps``, matching PyTorch
      ``nn.RMSNorm(3072, eps=None)`` on BF16 inputs).

    Returns contiguous ``[T, hc_mult, hidden_size]`` ``bfloat16``.
    """

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode single token (T=1), hc_mult=4, hidden=3072, unmasked (token_mask=None)",
            spec=dict(tokens=1, hc_mult=4, hidden_size=3072, masked=False),
        ),
        Cell(
            why="decode single token (T=1), all-masked passthrough (pad/visual token)",
            spec=dict(tokens=1, hc_mult=4, hidden_size=3072, masked=True, mask_mode="all_false"),
        ),
        Cell(
            why="dflash single-request verify (T=6), hc_mult=4, hidden=3072, mixed token mask",
            spec=dict(tokens=6, hc_mult=4, hidden_size=3072, masked=True, mask_mode="mixed"),
        ),
        Cell(
            why="decode max captured batch (T=64), hc_mult=4, hidden=3072, mixed mask + CUDA graph",
            spec=dict(
                tokens=64,
                hc_mult=4,
                hidden_size=3072,
                masked=True,
                mask_mode="mixed",
                capture=True,
            ),
        ),
        Cell(
            why="dflash max captured verify (T=384), hc_mult=4, hidden=3072, mixed mask + CUDA graph",
            spec=dict(
                tokens=384,
                hc_mult=4,
                hidden_size=3072,
                masked=True,
                mask_mode="mixed",
                capture=True,
            ),
        ),
        Cell(
            why="chunked prefill step (T=512), hc_mult=4, hidden=3072, mixed token mask",
            spec=dict(tokens=512, hc_mult=4, hidden_size=3072, masked=True, mask_mode="mixed"),
        ),
        Cell(
            why="max_seq_len prefill (T=5120), hc_mult=4, hidden=3072, multimodal masked spans",
            spec=dict(tokens=5120, hc_mult=4, hidden_size=3072, masked=True, mask_mode="mixed"),
        ),
        Cell(
            why="envelope max prefill (T=8192), hc_mult=4, hidden=3072, mixed token mask",
            spec=dict(tokens=8192, hc_mult=4, hidden_size=3072, masked=True, mask_mode="mixed"),
        ),
        Cell(
            why="envelope max prefill (T=8192), hc_mult=4, hidden=3072, unmasked (token_mask=None)",
            spec=dict(tokens=8192, hc_mult=4, hidden_size=3072, masked=False),
        ),
        Cell(
            why="strided row views (T=64, stride_t > row width, unit last stride), mixed mask",
            spec=dict(
                tokens=64,
                hc_mult=4,
                hidden_size=3072,
                masked=True,
                mask_mode="mixed",
                non_contig_rows=True,
            ),
        ),
        Cell(
            why="numerical edge values (T=32): zero dot (sign=0), tiny 1e-3 scale, large dot, NaN masked kv",
            spec=dict(
                tokens=32,
                hc_mult=4,
                hidden_size=3072,
                masked=True,
                mask_mode="edge_values",
            ),
        ),
    )

    note = """
    Tier 5 JIT-compiled single-launch Triton kernel (`_engram_gated_combine_kernel`, 2D grid
    `(T, hc_mult)`, `num_warps=4`, `BLOCK_D=4096` for `hidden_size=3072`, using
    `libdevice.rsqrt` and `libdevice.exp`) compiled for sm_103.

    Exact HF eps semantics: PyTorch `nn.RMSNorm(3072, eps=None)` (both affine `norm_key` /
    `norm_query` and unweighted `unified_rmsnorm`) promotes BF16 inputs to FP32 and adds
    `torch.finfo(torch.float32).eps` (`2**-23 = 1.1920928955078125e-07`), NOT
    `torch.finfo(torch.bfloat16).eps` (`2**-7 = 0.0078125`). Verified bit-exact (`0.0` max
    diff) on SM_103 across input scales `1e-3..1.0`. Against FP64 `reference`, all 11 cells
    match within `element_ulp=1.0`, `rms_ulp=0.1` (`rel_l2 <= 5e-5`, `cos = 1.000000`). Against
    verbatim HuggingFace `HYV4FlashEngramLayer.forward` + residual add on real checkpoint
    weights across all 4 Engram layers (`model.layers.{1,11,21,31}`), `rel_l2 = 2.57e-3..4.67e-3`
    and `cos >= 0.999989` (purely from HF's 4 intermediate BF16 roundings; wrong `bf16_eps`
    diverges to `rel_l2 = 0.903` on 0.01-scale inputs). Measured SM_103 latency: `9.3-10.8 us`
    at `T=1..64`, `16.4 us` at `T=384`, `17.5 us` at `T=512`, `108.1 us` at `T=5120`, and
    `165.3 us` at `T=8192` (~3.96 TB/s).

    Index boundaries: at `T=8192`, `hidden_states` holds `100,663,296` elements and `kv` holds
    `125,829,120` elements (both well below `2^31`; `2^31 / 15360 = 139,810` tokens). All
    row/stream pointer math uses `int64` to remain overflow-free past `2^31`.

    Preconditions (guarded by `is_valid`):
    - `hidden_states` (`[T, hc_mult, D]`), `kv` (`[T, (hc_mult + 1) * D]`), `norm_key_weight`
      (`[hc_mult, D]`), `norm_query_weight` (`[hc_mult, D]`), `unified_per_hc_scales`
      (`[hc_mult, D]`), and `unified_pre_gamma` (`[D]`) must be `bfloat16` on the same CUDA
      device with unit last stride (`unified_pre_gamma` contiguous), `hc_mult >= 1`, and
      `1 <= D <= 4096`.
    - Optional `token_mask` must be 1D contiguous `bool` of shape `(T,)` on the same device.
    - `eps > 0.0` (non-positive `eps` produces NaNs on zero rows).
    - CUDA-graph capture verified for both masked and unmasked paths across `T in {1, 6, 64, 384}`.

    Uncertified: architectures other than `sm_103`, `hc_mult != 4`, `hidden_size != 3072`
    (kernel supports `1 <= hidden_size <= 4096`), non-BF16 dtypes, and `T > 8192` tokens per step.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        unified_pre_gamma: torch.Tensor,
        unified_per_hc_scales: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        eps: float = DEFAULT_EPS,
    ) -> torch.Tensor:
        num_tokens, hc_mult, hidden_size = hidden_states.shape
        out = torch.empty(
            (num_tokens, hc_mult, hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        if num_tokens == 0:
            return out
        block_d = triton.next_power_of_2(hidden_size)
        has_mask = token_mask is not None
        mask_arg = token_mask if has_mask else hidden_states
        with torch.cuda.device(hidden_states.device):
            _engram_gated_combine_kernel[(num_tokens, hc_mult)](
                hidden_states,
                kv,
                norm_key_weight,
                norm_query_weight,
                unified_pre_gamma,
                unified_per_hc_scales,
                mask_arg,
                out,
                hidden_states.stride(0),
                hidden_states.stride(1),
                kv.stride(0),
                norm_key_weight.stride(0),
                norm_query_weight.stride(0),
                unified_per_hc_scales.stride(0),
                out.stride(0),
                out.stride(1),
                float(eps),
                hidden_size**-0.5,
                HC=hc_mult,
                D=hidden_size,
                BLOCK_D=block_d,
                HAS_MASK=has_mask,
                num_warps=4,
            )
        return out

    def reference(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        unified_pre_gamma: torch.Tensor,
        unified_per_hc_scales: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        eps: float = DEFAULT_EPS,
    ) -> torch.Tensor:
        """Plain PyTorch FP64-accumulating reference matching HF `HYV4FlashEngramLayer.forward`
        plus residual add, rounding once to `hidden_states.dtype`."""
        num_tokens, hc_mult, hidden_size = hidden_states.shape
        if num_tokens == 0:
            return torch.empty(
                (0, hc_mult, hidden_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
        h = hidden_states.to(torch.float64)
        kv_view = kv.reshape(num_tokens, hc_mult + 1, hidden_size).to(torch.float64)
        keys = kv_view[:, :hc_mult, :]
        value = kv_view[:, hc_mult, :]

        wk = norm_key_weight.to(torch.float64).unsqueeze(0)
        wq = norm_query_weight.to(torch.float64).unsqueeze(0)
        gamma = unified_pre_gamma.to(torch.float64).unsqueeze(0)
        scales = unified_per_hc_scales.to(torch.float64).unsqueeze(0)

        eps_f = float(eps)
        k_rstd = torch.rsqrt(keys.square().mean(dim=-1, keepdim=True) + eps_f)
        h_rstd = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps_f)
        dot = (
            ((keys * wk) * (h * wq)).sum(dim=-1)
            * (k_rstd.squeeze(-1) * h_rstd.squeeze(-1))
            * (hidden_size**-0.5)
        )
        signed_root = dot.abs().clamp_min(1e-6).sqrt() * dot.sign()
        gates = torch.sigmoid(signed_root).unsqueeze(-1)

        v_rstd = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps_f)
        main_signal = gamma * (value * v_rstd)
        updated = (h + (gates + scales) * main_signal.unsqueeze(1)).to(hidden_states.dtype)
        if token_mask is not None:
            updated = torch.where(token_mask.view(num_tokens, 1, 1), updated, hidden_states)
        return updated.contiguous()

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        kv: torch.Tensor,
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        unified_pre_gamma: torch.Tensor,
        unified_per_hc_scales: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        eps: float = DEFAULT_EPS,
    ) -> None:
        assert hidden_states.ndim == 3, (
            f"hidden_states must be 3D [T, hc_mult, D], got {tuple(hidden_states.shape)}"
        )
        num_tokens, hc_mult, hidden_size = hidden_states.shape
        assert hc_mult >= 1, f"hc_mult must be >= 1, got {hc_mult}"
        assert 1 <= hidden_size <= MAX_HIDDEN_SIZE, (
            f"hidden_size must be in [1, {MAX_HIDDEN_SIZE}], got {hidden_size}"
        )
        assert hidden_states.dtype == torch.bfloat16, (
            f"hidden_states must be bfloat16, got {hidden_states.dtype}"
        )
        assert hidden_states.stride(2) == 1, (
            f"hidden_states must have unit last stride, got {hidden_states.stride()}"
        )
        assert hidden_states.is_cuda, "hidden_states must be on CUDA"
        dev = hidden_states.device

        expected_kv = (num_tokens, (hc_mult + 1) * hidden_size)
        assert kv.ndim == 2 and kv.shape == expected_kv, (
            f"kv must have shape {expected_kv}, got {tuple(kv.shape)}"
        )
        assert kv.dtype == torch.bfloat16, f"kv must be bfloat16, got {kv.dtype}"
        assert kv.stride(1) == 1, f"kv must have unit last stride, got {kv.stride()}"
        assert kv.device == dev, f"kv device {kv.device} != hidden_states device {dev}"

        expected_hc_w = (hc_mult, hidden_size)
        for name, w in (
            ("norm_key_weight", norm_key_weight),
            ("norm_query_weight", norm_query_weight),
            ("unified_per_hc_scales", unified_per_hc_scales),
        ):
            assert w.ndim == 2 and w.shape == expected_hc_w, (
                f"{name} must have shape {expected_hc_w}, got {tuple(w.shape)}"
            )
            assert w.dtype == torch.bfloat16, f"{name} must be bfloat16, got {w.dtype}"
            assert w.stride(1) == 1, f"{name} must have unit last stride, got {w.stride()}"
            assert w.device == dev, f"{name} device {w.device} != hidden_states device {dev}"

        assert unified_pre_gamma.ndim == 1 and unified_pre_gamma.shape == (hidden_size,), (
            f"unified_pre_gamma must have shape {(hidden_size,)}, got {tuple(unified_pre_gamma.shape)}"
        )
        assert unified_pre_gamma.dtype == torch.bfloat16, (
            f"unified_pre_gamma must be bfloat16, got {unified_pre_gamma.dtype}"
        )
        assert unified_pre_gamma.is_contiguous(), (
            f"unified_pre_gamma must be contiguous, got stride {unified_pre_gamma.stride()}"
        )
        assert unified_pre_gamma.device == dev, (
            f"unified_pre_gamma device {unified_pre_gamma.device} != hidden_states device {dev}"
        )

        if token_mask is not None:
            assert token_mask.ndim == 1 and token_mask.shape == (num_tokens,), (
                f"token_mask must have shape {(num_tokens,)}, got {tuple(token_mask.shape)}"
            )
            assert token_mask.dtype == torch.bool, (
                f"token_mask must be bool, got {token_mask.dtype}"
            )
            assert token_mask.is_contiguous(), (
                f"token_mask must be contiguous, got stride {token_mask.stride()}"
            )
            assert token_mask.device == dev, (
                f"token_mask device {token_mask.device} != hidden_states device {dev}"
            )

        assert eps > 0.0, f"eps must be > 0, got {eps}"


engram_gated_combine = EngramGatedCombine()
