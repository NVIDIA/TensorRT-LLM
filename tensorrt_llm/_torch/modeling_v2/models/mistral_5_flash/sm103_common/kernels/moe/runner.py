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
"""High-level SM103 CuTe-DSL W4A8 clamped-ReLU2 MoE runner, tile selector & workspace cache.

Provides :func:`run_sm103_w4a8_clamped_relu2_moe`, a drop-in CUDA-graph-safe, host-sync-free
backend ready to plug directly into ``mxfp4__sm_103__{tep,dep}`` decoders without touching
``mxfp4__sm_10x__default/`` or ``ops/moe/mxfp4_clamped_relu2.py``.

Pipeline (zero host D2H syncs on both decode AND prefill, PDL overlapped):
1. Optional fused routing (:func:`fused_sigmoid_logit_bias_router`) or :func:`pad_topk_to_12`
   producing 16B-aligned ``topk_ids_pad [M, 12]`` int32 + ``topk_weights_pad [M, 12]`` fp32.
2. ``flashinfer.mxfp8_quantize(x, is_sf_swizzled_layout=False, alignment=32)`` -> linear
   MXFP8 activations ``x_fp8 [M, 1536]`` + ``x_sf [M, 48]`` (zero Triton 128x4 swizzle!).
3. ``RunnerSort512Kernel`` -> deterministic permutation ``(e2p, p2t, total, t2e, t2l, nt)``.
4. Ungated W4A8 FC1 (1-CTA or 2-CTA) with zero-SMEM register ``clamped_relu2`` + MXFP8 requant.
5. Ungated W4A8 FC2 (1-CTA or 2-CTA) with zero-SMEM register BF16 epilogue.
6. ``MoeFinalizeFp32Kernel`` -> FP32-weighted BF16 ``out [M, 1536]``.

For ``num_tokens > CLUSTER_MAX_ROWS`` (16,384), tokens are chunked into 16,384-token slabs
still with zero D2H host syncs.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from ....ops.moe.mxfp4_clamped_relu2 import (
    MX_BLOCK_SIZE,
    PackedMxfp4Experts,
    run_mxfp4_clamped_relu2_moe,
)
from .moe_finalize import run_moe_finalize_fp32, run_moe_finalize_fp32_lamport_tail_push
from .prefill_group_gemm import (
    DEFAULT_PREFILL_CHUNK_TOKENS,
    DEFAULT_PREFILL_MIN_TOKENS,
    VALID_PREFILL_BACKENDS,
    probe_flashinfer_cutedsl_prefill,
    probe_flashinfer_group_gemm_prefill,
    run_sm103_prefill_flashinfer_group_gemm,
    select_group_gemm_tiling,
    sm103_moe_prefill_backend,
    sm103_moe_prefill_chunk_tokens,
    sm103_moe_prefill_min_tokens,
)
from .router_and_sort import (
    CLUSTER_MAX_ROWS,
    MAX_LOCAL,
    NUM_EXPERTS,
    TOP_K_ACTUAL,
    TOP_K_PAD,
    fused_sigmoid_logit_bias_router,
    max_tiles_for,
    pad_topk_to_12,
    run_runner_sort_512,
)
from .w4a8_clamped_relu2_1cta import (
    MMA_M,
    SUPPORTED_1CTA_N_TILES,
    num_sms,
    run_w4a8_clamped_relu2_1cta,
    workspace_bytes_1cta,
)
from .w4a8_clamped_relu2_2cta import PAIR_M, SUPPORTED_2CTA_N_TILES, run_w4a8_clamped_relu2_2cta

#: Primary backend kill-switch env var for SM103 MoE dispatch: ``auto`` (default), ``cutedsl``, or ``baseline``.
#: Legacy boolean opt-in / opt-out env flag for the custom SM103 CuTe-DSL MoE backend.
_VALID_MOE_BACKENDS = ("auto", "cutedsl", "baseline")
#: Rows up to which 1-CTA FC1 releases FC2 early under PDL.
EARLY_RELEASE_MAX_ROWS = 32
#: Maximum Stream-K workspace n_tile (1-CTA Stream-K only activates up to n_tile=16).
_STREAMK_WORKSPACE_MAX_N_TILE = 16

# Per-device zero-initialized Stream-K workspace cache (reused across CUDA graph captures/replays).
_STREAMK_WORKSPACES: dict[int, torch.Tensor] = {}
# Cached capability probe for runtime cutlass + flashinfer.mxfp8_quantize.
_CAPABILITY_CACHE: dict[str, Any] = {}


def sm103_moe_backend() -> str:
    """Return calibrated SM103 MoE backend selector (auto -> CuTe-DSL with fallback)."""
    return "auto"


def sm103_cutedsl_moe_enabled(*, default: bool = True) -> bool:
    """Return True (SM103 CuTe-DSL W4A8 clamped-ReLU2 MoE backend is enabled)."""
    return True


def _probe_runtime() -> tuple[bool, Any | None]:
    """Return ``(cutedsl_ready, mxfp8_quantize_fn)``."""
    cached = _CAPABILITY_CACHE.get("runtime")
    if cached is not None:
        return cached
    ok = False
    quant_fn = None
    try:
        import cutlass.cute  # noqa: F401
        import flashinfer

        quant_fn = getattr(flashinfer, "mxfp8_quantize", None)
        ok = quant_fn is not None
    except (ImportError, AttributeError):
        ok = False
        quant_fn = None
    result = (ok, quant_fn)
    _CAPABILITY_CACHE["runtime"] = result
    return result


_DEVICE_CAP_MAJOR_CACHE: dict[int, int] = {}


def is_sm103_cutedsl_moe_available(
    device: torch.device | str | None = None,
    packed: Optional[PackedMxfp4Experts] = None,
) -> bool:
    """Return True if the custom SM103 CuTe-DSL MoE kernel can run on ``device`` and ``packed``."""
    if not torch.cuda.is_available():
        return False
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda", torch.cuda.current_device())
    )
    if dev.type != "cuda":
        return False
    dev_idx = int(torch.cuda.current_device()) if dev.index is None else int(dev.index)
    major = _DEVICE_CAP_MAJOR_CACHE.get(dev_idx)
    if major is None:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        _DEVICE_CAP_MAJOR_CACHE[dev_idx] = int(major)
    if major < 10:
        return False
    ok, _ = _probe_runtime()
    if not ok:
        return False
    if packed is not None:
        if (
            packed.hidden_size != packed.hidden_size_padded
            or packed.intermediate_size_local != packed.intermediate_size_padded
        ):
            return False
        if packed.hidden_size % MMA_M != 0 or packed.intermediate_size_local % MMA_M != 0:
            return False
        if not 1 <= packed.num_local_experts <= MAX_LOCAL:
            return False
    return True


def choose_n_tile(
    num_tokens: int,
    e_local: int,
    inter_local: int,
    *,
    hidden: int = 1536,
    top_k: int = TOP_K_ACTUAL,
    ep_size: int = 1,
    force_mode: Optional[str] = None,
    force_n_tile: Optional[int] = None,
) -> tuple[int, bool]:
    """Select ``(n_tile, use_2cta)`` for ``(num_tokens, e_local, inter_local)``.

    Heuristic calibrated on GB300 (``sm_103``, 152 SMs) from expected rows per local expert
    ``avg_m = (num_tokens * top_k) / (e_local * ep_size)`` (1-CTA beats 2-CTA by 3.9%–7.4%
    up to ``avg_m = 160``):
    - ``avg_m <= 6`` (TEP4 c=1..16, TEP8 c=1..32): 1-CTA ``n_tile = 8``
    - ``6 < avg_m <= 45`` (DEP4 c=16..64, TEP4 T=128, TEP8 T=128..256): 1-CTA ``n_tile = 16``
    - ``45 < avg_m <= 160`` (TEP4/DEP4 T=1024, TEP8 T=1024): 1-CTA ``n_tile = 64`` when
      ``e_local >= 128`` (better wave balance across 152 SMs) else 1-CTA ``n_tile = 32``
    - ``160 < avg_m <= 240`` (prefill chunks): 2-CTA ``n_tile = 64`` (if 2-CTA eligible, else 1-CTA 64)
    - ``240 < avg_m <= 400``: 2-CTA ``n_tile = 128`` (if 2-CTA eligible, else 1-CTA 64; ``acc_stages = 3``)
    - ``avg_m > 400``: 2-CTA ``n_tile = 128`` (``acc_stages = 3`` pipelined overlap beats
      ``n_tile = 256``'s ``acc_stages = 1`` serialization on SM103's 512-col TMEM; pass
      ``force_n_tile=256`` explicitly when benchmarking ``n_tile=256``).

    2-CTA requires ``inter_local % 256 == 0`` and ``hidden % 256 == 0`` (satisfied for ML5
    ``hidden=1536`` and ``inter_local in {1792, 3584, 7168}``; ``inter_local=896`` uses 1-CTA).
    """
    can_2cta = (inter_local % PAIR_M == 0) and (hidden % PAIR_M == 0)

    if force_mode is not None:
        if force_mode not in ("1cta", "2cta"):
            raise ValueError(f"force_mode must be '1cta', '2cta', or None; got {force_mode!r}")
        use_2cta = force_mode == "2cta"
        if use_2cta and not can_2cta:
            raise ValueError(
                f"2-CTA mode requires inter_local ({inter_local}) and hidden ({hidden}) divisible by {PAIR_M}"
            )
        if force_n_tile is not None:
            valid = SUPPORTED_2CTA_N_TILES if use_2cta else SUPPORTED_1CTA_N_TILES
            if force_n_tile not in valid:
                raise ValueError(
                    f"n_tile={force_n_tile} not supported for {force_mode}; expected one of {valid}"
                )
            return int(force_n_tile), use_2cta
        return (128 if use_2cta else 16), use_2cta

    if force_n_tile is not None:
        if force_n_tile in SUPPORTED_1CTA_N_TILES:
            return int(force_n_tile), False
        if force_n_tile in SUPPORTED_2CTA_N_TILES and can_2cta:
            return int(force_n_tile), True
        raise ValueError(
            f"force_n_tile={force_n_tile} incompatible with inter_local={inter_local}, hidden={hidden}"
        )

    avg_m = (max(1, num_tokens) * top_k) / max(1, e_local * max(1, ep_size))
    if avg_m <= 6.0:
        return 8, False
    if avg_m <= 45.0:
        return 16, False
    if avg_m <= 160.0:
        return (64 if e_local >= 128 else 32), False
    if not can_2cta:
        return 64, False
    if avg_m <= 240.0:
        return 64, True
    if ep_size == 1 and avg_m > 400.0:
        return 256, True
    return 128, True


def get_streamk_workspace(
    device: torch.device,
    *,
    n_tile: int = _STREAMK_WORKSPACE_MAX_N_TILE,
) -> torch.Tensor:
    """Return a reusable, zero-initialized per-device Stream-K workspace tensor.

    Because ``W4A8ClampedRelu2Kernel1Cta`` resets every release flag it consumes back to 0 before
    exiting, one static buffer per device can be safely reused across eager calls and CUDA graphs.
    """
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    needed = workspace_bytes_1cta(max(n_tile, _STREAMK_WORKSPACE_MAX_N_TILE), num_sms(device))
    buf = _STREAMK_WORKSPACES.get(dev_idx)
    if buf is None or buf.numel() < needed:
        if torch.cuda.is_current_stream_capturing():
            # During CUDA graph capture, allocate a graph-private zeroed buffer if none was warmed.
            return torch.zeros(needed, dtype=torch.uint8, device=device)
        buf = torch.zeros(needed, dtype=torch.uint8, device=device)
        _STREAMK_WORKSPACES[dev_idx] = buf
    return buf


class Sm103MoeWorkspace:
    """Reusable static per-call workspace for CUDA-graph-safe MoE execution (zero allocator churn)."""

    def __init__(
        self,
        max_tokens: int,
        e_local: int,
        inter_local: int,
        hidden: int,
        n_tile: int,
        device: torch.device,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.e_local = int(e_local)
        self.inter_local = int(inter_local)
        self.hidden = int(hidden)
        self.n_tile = int(n_tile)
        self.device = device
        self.max_tiles = max_tiles_for(self.max_tokens, self.e_local, self.n_tile, TOP_K_PAD)
        self.max_perm = self.max_tiles * self.n_tile

        i32 = dict(dtype=torch.int32, device=device)
        self.ids_pad = torch.empty((self.max_tokens, TOP_K_PAD), **i32)
        self.weights_pad = torch.empty(
            (self.max_tokens, TOP_K_PAD), dtype=torch.float32, device=device
        )
        self.e2p = torch.empty(self.max_tokens * TOP_K_PAD, **i32)
        self.p2t = torch.empty(self.max_perm, **i32)
        self.total = torch.empty(1, **i32)
        self.t2e = torch.empty(self.max_tiles, **i32)
        self.t2l = torch.empty(self.max_tiles, **i32)
        self.nt = torch.empty(1, **i32)
        self.h = torch.empty(
            (self.max_perm, self.inter_local), dtype=torch.float8_e4m3fn, device=device
        )
        self.h_sf = torch.empty(
            (self.max_perm, self.inter_local // MX_BLOCK_SIZE), dtype=torch.uint8, device=device
        )
        self.y = torch.empty((self.max_perm, self.hidden), dtype=torch.bfloat16, device=device)
        self.streamk_ws = get_streamk_workspace(device, n_tile=self.n_tile)


def _run_slab(
    latent_in: torch.Tensor,
    packed: PackedMxfp4Experts,
    ids_pad: torch.Tensor,
    weights_pad: torch.Tensor,
    *,
    clamp_value: float,
    ep_rank: int,
    ep_size: int = 1,
    n_tile: int,
    use_2cta: bool,
    mxfp8_quantize_fn: Any,
    output: Optional[torch.Tensor],
    workspace: Optional[Sm103MoeWorkspace],
    use_streamk: Optional[bool],
    top_k: int = TOP_K_ACTUAL,
    prequant_x_fp8: Optional[torch.Tensor] = None,
    prequant_x_sf: Optional[torch.Tensor] = None,
    lamport_tail_push: Optional[dict[str, Any]] = None,
) -> Optional[torch.Tensor]:
    """Execute one <= 16384-token slab through Quant -> Sort -> FC1 -> FC2 -> Finalize."""
    rows, hidden = latent_in.shape
    device = latent_in.device
    e_local = packed.num_local_experts
    inter_local = packed.intermediate_size_local
    local_offset = ep_rank * e_local

    # 1. Quantize BF16 latent input -> MXFP8 E4M3 with linear UE8M0 scales (no 128x4 swizzle!),
    #    or directly reuse caller-provided fused router+quant outputs when shapes/dtypes match.
    if (
        prequant_x_fp8 is not None
        and prequant_x_sf is not None
        and prequant_x_fp8.shape == (rows, hidden)
        and prequant_x_fp8.dtype == torch.float8_e4m3fn
        and prequant_x_fp8.is_contiguous()
        and prequant_x_fp8.device == device
        and prequant_x_sf.shape == (rows, hidden // MX_BLOCK_SIZE)
        and prequant_x_sf.dtype == torch.uint8
        and prequant_x_sf.is_contiguous()
        and prequant_x_sf.device == device
    ):
        x_fp8 = prequant_x_fp8
        x_sf = prequant_x_sf
    else:
        x_bf16 = latent_in.to(torch.bfloat16).contiguous()
        x_fp8, x_sf_raw = mxfp8_quantize_fn(
            x_bf16, is_sf_swizzled_layout=False, alignment=MX_BLOCK_SIZE
        )
        x_sf = x_sf_raw.view(torch.uint8).reshape(rows, hidden // MX_BLOCK_SIZE).contiguous()

    # 2. Allocate / slice sort & intermediate buffers.
    max_tiles = max_tiles_for(rows, e_local, n_tile, TOP_K_PAD)
    max_perm = max_tiles * n_tile
    use_static = (
        workspace is not None
        and workspace.device == device
        and workspace.max_tokens >= rows
        and workspace.max_tiles >= max_tiles
        and workspace.max_perm >= max_perm
        and workspace.inter_local == inter_local
        and workspace.hidden == hidden
    )
    if use_static:
        assert workspace is not None
        e2p = workspace.e2p[: rows * TOP_K_PAD]
        p2t = workspace.p2t[:max_perm]
        total = workspace.total
        t2e = workspace.t2e[:max_tiles]
        t2l = workspace.t2l[:max_tiles]
        nt = workspace.nt
        h = workspace.h[:max_perm]
        h_sf = workspace.h_sf[:max_perm]
        y = workspace.y[:max_perm]
        sk_ws = workspace.streamk_ws
    else:
        i32 = dict(dtype=torch.int32, device=device)
        e2p = torch.empty(rows * TOP_K_PAD, **i32)
        p2t = torch.empty(max_perm, **i32)
        total = torch.empty(1, **i32)
        t2e = torch.empty(max_tiles, **i32)
        t2l = torch.empty(max_tiles, **i32)
        nt = torch.empty(1, **i32)
        h = torch.empty((max_perm, inter_local), dtype=torch.float8_e4m3fn, device=device)
        h_sf = torch.empty(
            (max_perm, inter_local // MX_BLOCK_SIZE), dtype=torch.uint8, device=device
        )
        y = torch.empty((max_perm, hidden), dtype=torch.bfloat16, device=device)
        sk_ws = None if use_2cta else get_streamk_workspace(device, n_tile=n_tile)

    # 3. Deterministic host-sync-free RunnerSort512 (early_release overlaps 1-CTA FC1 setup).
    run_runner_sort_512(
        ids_pad,
        local_offset,
        e_local,
        n_tile,
        e2p,
        p2t,
        total,
        t2e,
        t2l,
        nt,
        early_release=not use_2cta,
    )

    # Zero-copy views of unshuffled PackedMxfp4Experts weights and 128x4 swizzled scales.
    w1_sf = packed.w1_scale_swizzled
    w2_sf = packed.w2_scale_swizzled

    # 4 & 5. Ungated W4A8 FC1 (clamped_relu2 + MXFP8) and FC2 (BF16).
    if use_2cta:
        # When expected rows/expert exceed one n_tile, multiple concurrent tiles share each
        # expert's W1/W2 weights -> keep weights resident in GB300's 128 MB L2 (EVICT_NORMAL).
        avg_m = (max(1, rows) * top_k) / max(1, e_local * max(1, ep_size))
        reuse_weights_l2 = avg_m > float(n_tile)
        run_w4a8_clamped_relu2_2cta(
            packed.w1_weight,
            w1_sf,
            None,
            None,
            x_fp8,
            x_sf,
            h,
            h_sf,
            None,
            t2e,
            t2l,
            p2t,
            nt,
            n_tile=n_tile,
            clamp_value=clamp_value,
            max_acc_stages=3,
            reuse_weights_l2=reuse_weights_l2,
        )
        run_w4a8_clamped_relu2_2cta(
            None,
            None,
            packed.w2_weight,
            w2_sf,
            None,
            None,
            h,
            h_sf,
            y,
            t2e,
            t2l,
            p2t,
            nt,
            n_tile=n_tile,
            clamp_value=clamp_value,
            max_acc_stages=3,
            early_weights=True,
            reuse_weights_l2=reuse_weights_l2,
        )
    else:
        run_w4a8_clamped_relu2_1cta(
            packed.w1_weight,
            w1_sf,
            None,
            None,
            x_fp8,
            x_sf,
            h,
            h_sf,
            None,
            t2e,
            t2l,
            p2t,
            nt,
            sk_ws,
            n_tile=n_tile,
            max_tiles=max_tiles,
            clamp_value=clamp_value,
            early_release=(rows <= EARLY_RELEASE_MAX_ROWS),
            use_streamk=use_streamk,
        )
        run_w4a8_clamped_relu2_1cta(
            None,
            None,
            packed.w2_weight,
            w2_sf,
            None,
            None,
            h,
            h_sf,
            y,
            t2e,
            t2l,
            p2t,
            nt,
            sk_ws,
            n_tile=n_tile,
            max_tiles=max_tiles,
            clamp_value=clamp_value,
            early_weights=True,
        )

    # 6. FP32-weighted BF16 finalize (+ optional SM103 fused TEP Lamport tail push!).
    if lamport_tail_push is not None:
        run_moe_finalize_fp32_lamport_tail_push(
            y,
            e2p,
            weights_pad,
            lamport_tail_push["workspace"],
            bool(lamport_tail_push["one_shot"]),
            col_offset=int(lamport_tail_push.get("col_offset", 5632)),
            row_stride=int(lamport_tail_push.get("row_stride", 7168)),
            use_pdl=bool(lamport_tail_push.get("use_pdl", True)),
        )
        return None
    out = (
        output
        if output is not None
        else torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
    )
    run_moe_finalize_fp32(y, e2p, weights_pad, out)
    return out


def resolve_prefill_moe_backend(
    num_tokens: int,
    device: torch.device,
    packed: PackedMxfp4Experts,
    *,
    force_mode: Optional[str] = None,
    force_n_tile: Optional[int] = None,
    use_streamk: Optional[bool] = None,
    workspace: Optional[Sm103MoeWorkspace] = None,
    is_capturing: Optional[bool] = None,
) -> Optional[str]:
    """Return the selected large-M prefill backend, or ``None`` to stay on the decode CuTe-DSL path.

    Guarantees zero impact on decode (``num_tokens < min_tokens``) and CUDA graph capture
    (``torch.cuda.is_current_stream_capturing()``), as well as explicit CuTe-DSL / baseline overrides
    (``force_mode``, ``force_n_tile``, ``use_streamk``, ``workspace``, or
    ``sm103_moe`` in ``{"cutedsl", "baseline"}``).
    """
    if (
        force_mode is not None
        or force_n_tile is not None
        or use_streamk is not None
        or workspace is not None
    ):
        return None
    if sm103_moe_backend() in ("cutedsl", "baseline"):
        return None
    if num_tokens < sm103_moe_prefill_min_tokens():
        return None
    if device.type != "cuda":
        return None
    if is_capturing is None:
        is_capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if is_capturing:
        return None

    prefill_cfg = sm103_moe_prefill_backend()
    if prefill_cfg == "cutedsl_sm103":
        return None

    fi_cdsl_fn, _, _ = probe_flashinfer_cutedsl_prefill()
    fi_cdsl_ok = (
        fi_cdsl_fn is not None
        and packed.hidden_size == packed.hidden_size_padded
        and packed.intermediate_size_local == packed.intermediate_size_padded
    )
    fi_gg_fn, fi_q_fn, _ = probe_flashinfer_group_gemm_prefill()
    fi_gg_ok = fi_gg_fn is not None and fi_q_fn is not None

    if prefill_cfg == "flashinfer_cutedsl":
        if fi_cdsl_ok:
            return "flashinfer_cutedsl"
        if fi_gg_ok:
            return "flashinfer_group_gemm"
        return None

    if prefill_cfg == "flashinfer_group_gemm":
        return "flashinfer_group_gemm" if fi_gg_ok else None

    # prefill_cfg == "auto": prefer native FlashInfer CuTe-DSL clamped_relu2 when available
    # (future FlashInfer >= 0.7.7), otherwise use our high-SOL fused 2-SM FlashInfer group GEMM.
    if fi_cdsl_ok:
        return "flashinfer_cutedsl"
    if fi_gg_ok:
        return "flashinfer_group_gemm"
    return None


def _run_prefill_backend(
    prefill_backend: str,
    hidden_states_latent: torch.Tensor,
    packed_experts: PackedMxfp4Experts,
    token_selected_experts: Optional[torch.Tensor],
    token_final_scales: Optional[torch.Tensor],
    *,
    use_fused_router: bool,
    router_logits: Optional[torch.Tensor],
    router_bias: Optional[torch.Tensor],
    topk: int,
    effective_topk: int,
    routed_scale: float,
    bias_space: str,
    clamp_value: float,
    ep_rank: int,
    ep_size: int,
    tp_rank: int,
    tp_size: int,
    output: Optional[torch.Tensor],
    prequant_x_fp8: Optional[torch.Tensor] = None,
    prequant_x_sf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dispatch large-M eager prefill to the resolved Blackwell FlashInfer backend (mapping=None)."""
    if use_fused_router:
        assert router_logits is not None and router_bias is not None
        ids_pad, weights_pad = fused_sigmoid_logit_bias_router(
            router_logits,
            router_bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
        )
        sel_ids = ids_pad[:, :effective_topk]
        sel_w = weights_pad[:, :effective_topk]
    else:
        assert token_selected_experts is not None and token_final_scales is not None
        # Challenger [L2] defense-in-depth: strip any pad-to-12 sentinel columns before FlashInfer prefill!
        sel_ids = (
            token_selected_experts[:, :effective_topk].contiguous()
            if token_selected_experts.shape[1] > effective_topk
            else token_selected_experts
        )
        sel_w = (
            token_final_scales[:, :effective_topk].contiguous()
            if token_final_scales.shape[1] > effective_topk
            else token_final_scales
        )

    if prefill_backend == "flashinfer_group_gemm":
        return run_sm103_prefill_flashinfer_group_gemm(
            hidden_states_latent,
            packed_experts,
            sel_ids,
            sel_w,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            output=output,
            prequant_x_fp8=prequant_x_fp8,
            prequant_x_sf=prequant_x_sf,
        )

    # prefill_backend == "flashinfer_cutedsl": delegate with mapping=None (never internal allreduce).
    out_fi = run_mxfp4_clamped_relu2_moe(
        hidden_states_latent,
        packed_experts,
        sel_ids,
        sel_w,
        clamp_value=clamp_value,
        ep_rank=ep_rank,
        ep_size=ep_size,
        tp_rank=tp_rank,
        tp_size=tp_size,
        mapping=None,
        backend="flashinfer_cutedsl",
    )
    if output is not None:
        output.copy_(out_fi.to(output.dtype))
        return output
    return out_fi


def run_sm103_w4a8_clamped_relu2_moe(
    hidden_states_latent: torch.Tensor,
    packed_experts: PackedMxfp4Experts,
    token_selected_experts: Optional[torch.Tensor] = None,
    token_final_scales: Optional[torch.Tensor] = None,
    *,
    router_logits: Optional[torch.Tensor] = None,
    router_bias: Optional[torch.Tensor] = None,
    topk: int = TOP_K_ACTUAL,
    routed_scale: float = 3.16,
    bias_space: str = "logit",
    clamp_value: float = 16.0,
    ep_rank: int = 0,
    ep_size: int = 1,
    tp_rank: int = 0,
    tp_size: int = 1,
    force_mode: Optional[str] = None,
    force_n_tile: Optional[int] = None,
    use_streamk: Optional[bool] = None,
    output: Optional[torch.Tensor] = None,
    workspace: Optional[Sm103MoeWorkspace] = None,
    fallback_on_unsupported: bool = True,
    prequant_x_fp8: Optional[torch.Tensor] = None,
    prequant_x_sf: Optional[torch.Tensor] = None,
    lamport_tail_push: Optional[dict[str, Any]] = None,
) -> Optional[torch.Tensor]:
    """Run SM103 CuTe-DSL ungated W4A8 MXFP4 ``clamped_relu2`` routed experts for Mistral 5 Flash.

    Supports two calling conventions (ready to plug directly into ``mxfp4__sm_103__{tep,dep}``):
    1. **Pre-routed** (matches ``_run_local_mxfp4_moe`` signature): pass
       ``token_selected_experts [T, K]`` (``K <= 12``) and ``token_final_scales [T, K]``.
    2. **Fused router**: omit ``token_selected_experts``/``token_final_scales`` and pass
       ``router_logits [T, 512]`` + ``router_bias [512]`` to run the single-launch fused
       sigmoid+bias top-10 router directly into 16B-aligned ``[T, 12]`` buffers.

    Zero host D2H syncs on both decode and prefill; 100% CUDA-graph safe.
    """
    if hidden_states_latent.ndim != 2:
        raise ValueError(
            f"hidden_states_latent must be 2D [T, hidden], got {tuple(hidden_states_latent.shape)}"
        )
    num_tokens, hidden = hidden_states_latent.shape
    if hidden != packed_experts.hidden_size:
        raise ValueError(
            f"hidden_states_latent hidden ({hidden}) != packed_experts.hidden_size ({packed_experts.hidden_size})"
        )
    if ep_size < 1 or not 0 <= ep_rank < ep_size:
        raise ValueError(
            f"Expected 0 <= ep_rank < ep_size, got ep_rank={ep_rank}, ep_size={ep_size}"
        )
    if tp_rank != packed_experts.tp_rank or tp_size != packed_experts.tp_size:
        raise ValueError(
            f"TP metadata (rank={tp_rank}, size={tp_size}) != packed_experts "
            f"(rank={packed_experts.tp_rank}, size={packed_experts.tp_size})"
        )
    if clamp_value <= 0.0:
        raise ValueError(f"clamp_value must be positive, got {clamp_value}")

    # Zero-token fast path (no kernel launch, matches Sm103BaseDecoder idle-rank contract).
    if num_tokens == 0:
        if lamport_tail_push is not None:
            return None
        if output is not None:
            return output
        return hidden_states_latent.new_empty((0, hidden))

    use_fused_router = token_selected_experts is None and token_final_scales is None
    if use_fused_router:
        if router_logits is None or router_bias is None:
            raise ValueError(
                "Provide either (token_selected_experts, token_final_scales) or (router_logits, router_bias)"
            )
        effective_topk = topk
    else:
        if token_selected_experts is None or token_final_scales is None:
            raise ValueError(
                "Both token_selected_experts and token_final_scales must be provided together"
            )
        if token_selected_experts.shape[0] != num_tokens:
            raise ValueError(
                f"Token count mismatch: hidden_states={num_tokens} vs routing={token_selected_experts.shape[0]}"
            )
        effective_topk = min(TOP_K_ACTUAL, token_selected_experts.shape[1])

    # Large-M eager prefill fast path (NEVER inside CUDA graph capture or decode T < min_tokens,
    # and NEVER when lamport_tail_push is requested):
    prefill_backend = (
        None
        if lamport_tail_push is not None
        else resolve_prefill_moe_backend(
            num_tokens,
            hidden_states_latent.device,
            packed_experts,
            force_mode=force_mode,
            force_n_tile=force_n_tile,
            use_streamk=use_streamk,
            workspace=workspace,
        )
    )
    if prefill_backend is not None:
        return _run_prefill_backend(
            prefill_backend,
            hidden_states_latent,
            packed_experts,
            token_selected_experts,
            token_final_scales,
            use_fused_router=use_fused_router,
            router_logits=router_logits,
            router_bias=router_bias,
            topk=topk,
            effective_topk=effective_topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            output=output,
            prequant_x_fp8=prequant_x_fp8,
            prequant_x_sf=prequant_x_sf,
        )

    # Check device, geometry, and top-k eligibility BEFORE launching padding/sort kernels so
    # unsupported shapes (CPU, top_k > 12, unaligned dims, total experts > 512) fall back cleanly.
    topk_supported = (
        1 <= (topk if use_fused_router else token_selected_experts.shape[1]) <= TOP_K_PAD
    )
    cutedsl_eligible = (
        topk_supported
        and is_sm103_cutedsl_moe_available(hidden_states_latent.device, packed_experts)
        and (packed_experts.num_local_experts * ep_size <= NUM_EXPERTS)
    )
    if not cutedsl_eligible:
        if lamport_tail_push is not None:
            raise RuntimeError(
                "lamport_tail_push requires SM103 CuTe-DSL W4A8 clamped_relu2 MoE eligibility "
                "(cannot fall back to unfused MoE without pushing Lamport tail slots)."
            )
        if not fallback_on_unsupported:
            raise RuntimeError(
                "SM103 CuTe-DSL W4A8 clamped_relu2 MoE requires SM100+/SM103 CUDA, cutlass CuTe-DSL, "
                "flashinfer.mxfp8_quantize, 128-aligned unpadded dimensions, top_k <= 12, and total experts <= 512."
            )
        if use_fused_router:
            assert router_logits is not None and router_bias is not None
            ids_pad, weights_pad = fused_sigmoid_logit_bias_router(
                router_logits,
                router_bias,
                topk=topk,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
            sel_ids = ids_pad[:, :effective_topk]
            sel_w = weights_pad[:, :effective_topk]
        else:
            sel_ids = token_selected_experts
            sel_w = token_final_scales
        assert sel_ids is not None and sel_w is not None
        out_fb = run_mxfp4_clamped_relu2_moe(
            hidden_states_latent,
            packed_experts,
            sel_ids,
            sel_w,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            mapping=None,
            backend="auto",
        )
        if output is not None:
            output.copy_(out_fb)
            return output
        return out_fb

    # Obtain padded [T, 12] routing tensors (or fuse router).
    ws_pad_ok = (
        workspace is not None
        and workspace.device == hidden_states_latent.device
        and workspace.max_tokens >= num_tokens
    )
    if use_fused_router:
        assert router_logits is not None and router_bias is not None
        ids_out = workspace.ids_pad[:num_tokens] if ws_pad_ok else None
        w_out = workspace.weights_pad[:num_tokens] if ws_pad_ok else None
        ids_pad, weights_pad = fused_sigmoid_logit_bias_router(
            router_logits,
            router_bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
            out_ids_pad=ids_out,
            out_weights_pad=w_out,
        )
    else:
        assert token_selected_experts is not None and token_final_scales is not None
        ids_out = workspace.ids_pad[:num_tokens] if ws_pad_ok else None
        w_out = workspace.weights_pad[:num_tokens] if ws_pad_ok else None
        ids_pad, weights_pad = pad_topk_to_12(
            token_selected_experts,
            token_final_scales,
            out_ids_pad=ids_out,
            out_weights_pad=w_out,
        )

    _, mxfp8_quantize_fn = _probe_runtime()
    assert mxfp8_quantize_fn is not None

    out_dtype = hidden_states_latent.dtype
    e_local = packed_experts.num_local_experts
    inter_local = packed_experts.intermediate_size_local

    # Fast single-slab path for M <= CLUSTER_MAX_ROWS (16,384).
    if num_tokens <= CLUSTER_MAX_ROWS:
        n_tile, use_2cta = choose_n_tile(
            num_tokens,
            e_local,
            inter_local,
            hidden=hidden,
            top_k=effective_topk,
            ep_size=ep_size,
            force_mode=force_mode,
            force_n_tile=force_n_tile,
        )
        out_bf16 = _run_slab(
            hidden_states_latent,
            packed_experts,
            ids_pad,
            weights_pad,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            n_tile=n_tile,
            use_2cta=use_2cta,
            mxfp8_quantize_fn=mxfp8_quantize_fn,
            output=output if (output is not None and output.dtype == torch.bfloat16) else None,
            workspace=workspace,
            use_streamk=use_streamk,
            top_k=effective_topk,
            prequant_x_fp8=prequant_x_fp8,
            prequant_x_sf=prequant_x_sf,
            lamport_tail_push=lamport_tail_push,
        )
        if lamport_tail_push is not None:
            return None
        assert out_bf16 is not None
        if output is not None and output.dtype != torch.bfloat16:
            output.copy_(out_bf16.to(output.dtype))
            return output
        return out_bf16 if out_dtype == torch.bfloat16 else out_bf16.to(out_dtype)

    # Multi-slab path for ultra-long prefill chunks (M > 16,384): zero host syncs!
    out_buf = (
        output
        if (output is not None and output.dtype == torch.bfloat16)
        else torch.empty(
            (num_tokens, hidden), dtype=torch.bfloat16, device=hidden_states_latent.device
        )
    )
    for start in range(0, num_tokens, CLUSTER_MAX_ROWS):
        end = min(start + CLUSTER_MAX_ROWS, num_tokens)
        slab_tokens = end - start
        n_tile, use_2cta = choose_n_tile(
            slab_tokens,
            e_local,
            inter_local,
            hidden=hidden,
            top_k=effective_topk,
            ep_size=ep_size,
            force_mode=force_mode,
            force_n_tile=force_n_tile,
        )
        _run_slab(
            hidden_states_latent[start:end],
            packed_experts,
            ids_pad[start:end],
            weights_pad[start:end],
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            n_tile=n_tile,
            use_2cta=use_2cta,
            mxfp8_quantize_fn=mxfp8_quantize_fn,
            output=out_buf[start:end],
            workspace=workspace,
            use_streamk=use_streamk,
            top_k=effective_topk,
            prequant_x_fp8=prequant_x_fp8[start:end] if prequant_x_fp8 is not None else None,
            prequant_x_sf=prequant_x_sf[start:end] if prequant_x_sf is not None else None,
        )
    if output is not None and output.dtype != torch.bfloat16:
        output.copy_(out_buf.to(output.dtype))
        return output
    return out_buf if out_dtype == torch.bfloat16 else out_buf.to(out_dtype)


__all__ = [
    "DEFAULT_PREFILL_CHUNK_TOKENS",
    "DEFAULT_PREFILL_MIN_TOKENS",
    "EARLY_RELEASE_MAX_ROWS",
    "VALID_PREFILL_BACKENDS",
    "Sm103MoeWorkspace",
    "choose_n_tile",
    "get_streamk_workspace",
    "is_sm103_cutedsl_moe_available",
    "resolve_prefill_moe_backend",
    "run_sm103_prefill_flashinfer_group_gemm",
    "run_sm103_w4a8_clamped_relu2_moe",
    "select_group_gemm_tiling",
    "sm103_cutedsl_moe_enabled",
    "sm103_moe_backend",
    "sm103_moe_prefill_backend",
    "sm103_moe_prefill_chunk_tokens",
    "sm103_moe_prefill_min_tokens",
]
