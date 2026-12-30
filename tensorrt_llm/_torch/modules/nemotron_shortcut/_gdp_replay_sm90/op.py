# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gdp_conv_replay`` for SM90: the replay decode step of a GDP layer as Triton kernels.

Same signature and memory contract as ``gdp_conv_replay_kernels.op.gdp_conv_replay`` (read its
docstring for the arguments), restricted to what the SM90 backend implements:

  - banked history buffers only (``hist_layout="banked"``);
  - an FP32 checkpoint only; an FP16 or BF16 one raises ValueError (stochastic rounding is not
    implemented on SM90), so ``rand_seed`` is accepted and ignored, and ``stochastic_rounding`` is
    validated and ignored;
  - the conv -> GDP pair only (``fused=True`` raises NotImplementedError, as for an FP32 state on
    SM100);
  - ``enable_pdl`` and ``launch_dependents`` are accepted and ignored: the kernels launch in plain
    stream order, which satisfies the PDL contract a fortiori;
  - one SiLU form for both ``silu`` values (z / (1 + exp(-z)) in FP32);
  - ``gated_norm_placement="standalone"`` writes BF16 readouts and normalizes them in place; any other
    placement normalizes in the GDP epilogue from the FP32 readouts.

The kernels: ``conv.run_conv`` (conv, gates, K ring, Q / V workspace, conv-state rows), then
``gdp.gdp_replay`` (rebuild, solve, readout, U / g rings, fold), then, for the standalone
placement, ``norm.launch_gated_rmsnorm``. The workspace has the SM100 pair's layout and size, so a
buffer sized by either backend's ``workspace_bytes`` serves both. Every call checks the shapes,
dtypes and options on the host; device-resident metadata is not checked (as on SM100).
"""

from __future__ import annotations

import math

import torch

from .conv import C_HEAD, DK, DV, NU, run_conv
from .gdp import SOLVES, gdp_replay
from .norm import gdp_gated_rmsnorm, launch_gated_rmsnorm

__all__ = [
    "gdp_conv_replay",
    "gdp_gated_rmsnorm",
    "conv_state_rows",
    "hist_slots",
    "ring_start_modulus",
    "workspace_bytes",
    "HIST_LAYOUTS",
    "DEFAULT_HIST_LAYOUT",
]

HIST_LAYOUTS = ("banked", "canonical")
DEFAULT_HIST_LAYOUT = "banked"
DEFAULT_FLUSH_MIN = 9
# The conv-state ring rows per T: the SM100 dispatch tables' sizes (gdp_conv_replay_kernels
# dispatch.CONV_STATE_ROWS), so both backends allocate the same rings.
_CONV_STATE_ROWS = {1: 4, 2: 4, 3: 8, 4: 8, 5: 8, 6: 8, 7: 12, 8: 12}
MAX_CONV_ROWS = _CONV_STATE_ROWS[8]
_WORKSPACE_ALIGN = 256
_STOCHASTIC_MODES = (None, "shared_value", "none")
_SILU_MODES = ("tanh", "ex2rcp")
_PLACEMENTS = ("epilogue_lanes", "epilogue_smem_rows", "standalone")


def _hist_layout(name):
    if name not in HIST_LAYOUTS:
        raise ValueError(f"hist_layout: one of {HIST_LAYOUTS}")
    return name


def hist_slots(tokens: int, hist_layout: str = DEFAULT_HIST_LAYOUT) -> int:
    """History slots per bank (banked, 8 + T) or per ring (canonical, 8 + 2T), as on SM100."""
    hist_layout = _hist_layout(hist_layout)
    if not 1 <= int(tokens) <= 8:
        raise ValueError("tokens 1..8")
    return 8 + int(tokens) if hist_layout == "banked" else 8 + 2 * int(tokens)


def ring_start_modulus(
    hist_slots: int, conv_rows: int, hist_layout: str = DEFAULT_HIST_LAYOUT
) -> int:
    """The modulus ring_start wraps at: R_c (banked) or lcm(R, R_c) (canonical), as on SM100."""
    hist_layout = _hist_layout(hist_layout)
    return int(conv_rows) if hist_layout == "banked" else math.lcm(int(hist_slots), int(conv_rows))


def conv_state_rows(tokens: int) -> int:
    """Conv-state ring rows for drafts of T tokens: 4 at T1-2, 8 at T3-6, 12 at T7-8, as on SM100."""
    if int(tokens) not in _CONV_STATE_ROWS:
        raise ValueError("tokens 1..8")
    return _CONV_STATE_ROWS[int(tokens)]


def _region_bytes(tokens, heads):
    # Per request: q [H, T, 128] FP16, v [H, T, 3, 64] FP16, log_alpha [T, H] FP32, beta [T, H, 3] FP32.
    return (
        tokens * heads * DK * 2,
        tokens * heads * NU * DV * 2,
        tokens * heads * 4,
        tokens * heads * NU * 4,
    )


def _workspace_layout(batch_size, tokens, heads):
    offsets, total = [], 0
    for size in _region_bytes(tokens, heads):
        offsets.append(total)
        total += -(-(batch_size * size) // _WORKSPACE_ALIGN) * _WORKSPACE_ALIGN
    return tuple(offsets), total


def workspace_bytes(tokens: int, batch_size: int, heads: int) -> int:
    """Bytes of the optional workspace of a step (a multiple of 256; the SM100 pair's size)."""
    if not 1 <= int(tokens) <= 8:
        raise ValueError("tokens 1..8")
    return _workspace_layout(int(batch_size), int(tokens), int(heads))[1]


def _workspace_views(workspace, batch_size, tokens, heads):
    """q [B, T, H, 128] and v [B, T, H, 3, 64] FP16 (head-major storage, as on SM100), log_alpha
    [B, T, H] and beta [B, T, H, 3] FP32."""
    (q_at, v_at, la_at, beta_at), _ = _workspace_layout(batch_size, tokens, heads)

    def region(at, dtype, shape):
        count = math.prod(shape)
        return workspace[at : at + count * dtype.itemsize].view(dtype).view(shape)

    q = region(q_at, torch.float16, (batch_size, heads, tokens, DK)).permute(0, 2, 1, 3)
    v = region(v_at, torch.float16, (batch_size, heads, tokens, NU, DV)).permute(0, 2, 1, 3, 4)
    la = region(la_at, torch.float32, (batch_size, tokens, heads))
    beta = region(beta_at, torch.float32, (batch_size, tokens, heads, NU))
    return q, v, la, beta


def _check_device(x):
    """x on the current CUDA device: the kernels launch on the current device's stream."""
    if x.device.type != "cuda":
        raise ValueError("x must be a CUDA tensor")
    if x.device.index != torch.cuda.current_device():
        raise ValueError(
            f"x is on {x.device}, the current CUDA device is {torch.cuda.current_device()}: call "
            "under torch.cuda.device(x.device)"
        )


def _int32_vector(name, t, batch_size, device):
    if (
        not isinstance(t, torch.Tensor)
        or t.dtype != torch.int32
        or tuple(t.shape) != (batch_size,)
        or not t.is_contiguous()
        or t.device != device
    ):
        raise ValueError(f"{name} must be a contiguous int32 [B] tensor on x's device")


def _check_pool(name, t, dtype, inner, device):
    if (
        not isinstance(t, torch.Tensor)
        or t.dtype != dtype
        or tuple(t.shape[1:]) != inner
        or t.device != device
        or t.shape[0] < 1
    ):
        raise ValueError(
            f"{name} must be {dtype} [pool, {', '.join(map(str, inner))}] on x's device"
        )


def gdp_conv_replay(
    x: torch.Tensor,
    ab: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    gate_params: torch.Tensor,
    state: torch.Tensor,
    k_hist: torch.Tensor,
    u_hist: torch.Tensor,
    g_hist: torch.Tensor,
    state_indices: torch.Tensor,
    ring_start: torch.Tensor,
    hist_len: torch.Tensor,
    valid_len: torch.Tensor,
    rand_seed: torch.Tensor | None = None,
    *,
    scale: float,
    flush_min: int = DEFAULT_FLUSH_MIN,
    stochastic_rounding: str | None = None,
    out: torch.Tensor | None = None,
    zero_inactive_out: bool = False,
    fused: bool | None = None,
    silu: str = "tanh",
    enable_pdl: bool = False,
    hist_layout: str = DEFAULT_HIST_LAYOUT,
    hist_bank: torch.Tensor | None = None,
    null_block_id: int = -1,
    workspace: torch.Tensor | None = None,
    gated_norm: tuple | None = None,
    gated_norm_placement: str | None = None,
    launch_dependents: bool = False,
    lower_bound: float | None = None,
    solve: str = "forward",
) -> torch.Tensor:
    """One speculative-decode step of a GDP layer after in_proj on SM90 (module docstring).

    ``solve`` (not in the SM100 signature) picks the replay's triangular solve; see ``gdp.py``.
    Returns out, BF16 [B, T, H, 64].
    """
    del rand_seed, enable_pdl
    if stochastic_rounding is not None and not isinstance(stochastic_rounding, str):
        raise TypeError("stochastic_rounding: a str or None")
    if stochastic_rounding not in _STOCHASTIC_MODES:
        raise ValueError(f"stochastic_rounding: one of {_STOCHASTIC_MODES}")
    if isinstance(flush_min, bool) or not isinstance(flush_min, int):
        raise TypeError("flush_min: an int")
    if lower_bound is not None and (
        isinstance(lower_bound, bool) or not isinstance(lower_bound, (int, float))
    ):
        raise TypeError("lower_bound: None or a number")
    if lower_bound is not None and math.isinf(lower_bound) and lower_bound < 0:
        lower_bound = None
    if lower_bound is not None and not (math.isfinite(lower_bound) and lower_bound < 0):
        raise ValueError("lower_bound: a negative finite float, -inf or None")
    if not isinstance(launch_dependents, bool):
        raise ValueError("launch_dependents: a bool")
    if silu not in _SILU_MODES:
        raise ValueError(f"silu: one of {_SILU_MODES}")
    if solve not in SOLVES:
        raise ValueError(f"solve must be one of {SOLVES}")
    if fused not in (None, False, True):
        raise ValueError("fused: None, False or True")
    if isinstance(null_block_id, bool) or not isinstance(null_block_id, int) or null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    if _hist_layout(hist_layout) != "banked":
        raise ValueError("the SM90 replay backend takes hist_layout='banked' only")
    if not isinstance(state, torch.Tensor) or state.dtype != torch.float32:
        raise ValueError(
            "the SM90 replay backend folds an FP32 checkpoint only (FP16 / BF16 need stochastic "
            "rounding, which it does not implement)"
        )
    if fused:
        raise NotImplementedError(
            "fused=True: a float32 state runs the separate conv -> GDP pair only"
        )
    if (
        not isinstance(x, torch.Tensor)
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
    ):
        raise ValueError("x must be a BF16 [B*T, >= 704*H] view with unit column stride")
    _check_device(x)
    device = x.device
    batch_size = state_indices.shape[0] if isinstance(state_indices, torch.Tensor) else 0
    if batch_size == 0:
        raise ValueError("empty batch")
    if (
        not isinstance(gate_params, torch.Tensor)
        or gate_params.dim() != 2
        or gate_params.shape[0] != 2
        or gate_params.dtype != torch.float32
        or not gate_params.is_contiguous()
        or gate_params.device != device
    ):
        raise ValueError(
            "gate_params must be contiguous FP32 [2, H] = (A_log; dt_bias) on x's device"
        )
    heads = gate_params.shape[1]
    if x.shape[0] % batch_size:
        raise ValueError("x must be [B*T, >= 704*H]")
    tokens = x.shape[0] // batch_size
    if not 1 <= tokens <= 8:
        raise ValueError("T must be 1..8 (x has B*T rows)")
    if x.shape[1] < C_HEAD * heads:
        raise ValueError("x must be [B*T, >= 704*H]")
    if not 1 <= flush_min <= 9 or flush_min + tokens - 1 > 16:
        raise ValueError("flush_min: 1..9 with flush_min + T - 1 <= 16")
    if (
        not isinstance(ab, torch.Tensor)
        or tuple(ab.shape) != (batch_size * tokens, (NU + 1) * heads)
        or ab.dtype != torch.bfloat16
        or ab.stride(1) != 1
        or ab.device != device
    ):
        raise ValueError("ab must be a BF16 [B*T, 4*H] tensor with unit column stride")
    if (
        not isinstance(conv_weight, torch.Tensor)
        or tuple(conv_weight.shape) != (C_HEAD * heads, 4)
        or conv_weight.dtype != torch.bfloat16
        or conv_weight.device != device
    ):
        raise ValueError("conv_weight must be BF16 [704*H, 4]")
    if (
        not isinstance(conv_state, torch.Tensor)
        or conv_state.dim() != 3
        or conv_state.dtype != torch.bfloat16
        or conv_state.shape[2] != C_HEAD * heads
        or conv_state.stride(2) != 1
        or conv_state.device != device
        or not tokens + 2 <= conv_state.shape[1] <= MAX_CONV_ROWS
    ):
        raise ValueError(
            f"conv_state must be BF16 [lines, R_c, 704*H] with T + 2 = {tokens + 2} <= R_c <= "
            f"{MAX_CONV_ROWS} and unit channel stride"
        )
    _check_pool("state", state, torch.float32, (heads, DV, DK), device)
    if state.stride(3) != 1 or state.stride(2) != DK or state.stride(1) != DV * DK:
        raise ValueError("state: each slot's [H, 64, 128] block must be dense")
    pool = state.shape[0]
    rings = (
        ("k_hist", k_hist, torch.float16, (NU, DK)),
        ("u_hist", u_hist, torch.float16, (NU, DV)),
        ("g_hist", g_hist, torch.float32, ()),
    )
    for name, t, dtype, tail in rings:
        if not isinstance(t, torch.Tensor) or t.dim() != 4 + len(tail) or t.shape[2] != 2:
            raise ValueError(
                "hist_layout='banked': k_hist / u_hist / g_hist must be [pool, H, 2, S, 3, 128] / "
                "[pool, H, 2, S, 3, 64] / [pool, H, 2, S] (two banks of S slots)"
            )
        _check_pool(name, t, dtype, (heads, 2, t.shape[3], *tail), device)
        if (
            t.shape[0] != pool
            or t.stride(2) != t.shape[3] * t.stride(3)
            or (tail and t.stride(-1) != 1)
        ):
            raise ValueError(f"{name}: the checkpoint's pool, adjacent banks and unit inner stride")
    slots = k_hist.shape[3]
    if (
        u_hist.shape[3] != slots
        or g_hist.shape[3] != slots
        or not hist_slots(tokens) <= slots <= hist_slots(8)
    ):
        raise ValueError(
            f"k_hist / u_hist / g_hist: S = {slots} slots per bank, need the same S in all three, "
            f">= hist_slots(T={tokens}) = {hist_slots(tokens)} and <= {hist_slots(8)}"
        )
    for name, t in (
        ("state_indices", state_indices),
        ("conv_state_indices", conv_state_indices),
        ("ring_start", ring_start),
        ("hist_len", hist_len),
        ("valid_len", valid_len),
    ):
        _int32_vector(name, t, batch_size, device)
    if hist_bank is None:
        raise ValueError(
            "hist_layout='banked': hist_bank must be a contiguous int32 [B] tensor on x's device"
        )
    _int32_vector("hist_bank", hist_bank, batch_size, device)
    if out is None:
        out = torch.empty((batch_size, tokens, heads, DV), dtype=torch.bfloat16, device=device)
    elif (
        not isinstance(out, torch.Tensor)
        or out.dtype != torch.bfloat16
        or tuple(out.shape) != (batch_size, tokens, heads, DV)
        or not out.is_contiguous()
        or out.device != device
    ):
        raise ValueError("out must be a contiguous BF16 [B, T, H, 64] tensor on x's device")
    need = workspace_bytes(tokens, batch_size, heads)
    if workspace is None:
        workspace = torch.empty(need, dtype=torch.uint8, device=device)
    elif (
        not isinstance(workspace, torch.Tensor)
        or workspace.dtype != torch.uint8
        or workspace.dim() != 1
        or workspace.stride(0) != 1
        or workspace.shape[0] < need
        or workspace.device != device
        or workspace.data_ptr() % 128
    ):
        raise ValueError(
            f"workspace must be a contiguous 128-B aligned uint8 tensor of >= workspace_bytes(T, B, H) = "
            f"{need} bytes on x's device"
        )
    norm = None
    if gated_norm is not None:
        if not isinstance(gated_norm, tuple) or len(gated_norm) != 3:
            raise ValueError("gated_norm: (z, weight, eps)")
        z, weight, eps = gated_norm
        if (
            not isinstance(z, torch.Tensor)
            or z.dtype != torch.bfloat16
            or tuple(z.shape) != (batch_size * tokens, DV * heads)
            or z.stride(1) != 1
            or z.device != device
            or not isinstance(weight, torch.Tensor)
            or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (DV * heads,)
            or not weight.is_contiguous()
            or weight.device != device
        ):
            raise ValueError(
                "gated_norm: z BF16 [B*T, 64*H] with unit column stride and a contiguous BF16 [64*H] weight"
            )
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(eps)
            or eps < 0
        ):
            raise ValueError("gated_norm eps must be a finite float >= 0")
        norm = (z, weight, float(eps))
    if gated_norm_placement is not None and (
        norm is None or gated_norm_placement not in _PLACEMENTS
    ):
        raise ValueError(f"gated_norm_placement: None or one of {_PLACEMENTS}, with gated_norm")

    q_buf, v_buf, log_alpha, beta = _workspace_views(workspace, batch_size, tokens, heads)
    run_conv(
        x,
        ab,
        conv_weight,
        conv_state,
        conv_state_indices,
        gate_params,
        k_hist,
        q_buf,
        v_buf,
        log_alpha,
        beta,
        state_indices,
        ring_start,
        hist_len,
        hist_bank,
        valid_len,
        tokens=tokens,
        heads=heads,
        scale=scale,
        flush_min=flush_min,
        lower_bound=lower_bound,
        null_block_id=null_block_id,
    )
    standalone = norm is not None and gated_norm_placement == "standalone"
    gdp_replay(
        q_buf,
        v_buf,
        log_alpha,
        beta,
        state,
        k_hist,
        u_hist,
        g_hist,
        state_indices,
        hist_len,
        hist_bank,
        valid_len,
        flush_min=flush_min,
        out=out,
        null_block_id=null_block_id,
        zero_inactive_out=zero_inactive_out,
        gated_norm=None if standalone else norm,
        solve=solve,
    )
    if standalone:
        flat = out.view(batch_size * tokens, DV * heads)
        launch_gated_rmsnorm(
            flat,
            norm[0],
            norm[1],
            flat,
            norm[2],
            heads,
            rows_of=(state_indices, valid_len, tokens, null_block_id)
            if zero_inactive_out
            else None,
        )
    return out
