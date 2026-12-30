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
"""SM103: SM103 DEP CTX Prefill MNNVL Direct-P2P Gather & ReduceScatter op wrapper.

Orchestrates the zero-NCCL, zero-padding DEP CTX prefill MoE transport around
``prefill_group_gemm`` (keeping ``GroupProblemShape`` 2-SM CUTLASS TMA W4A8 grouped GEMM
100% intact!):

  1. Local MXFP8 quantization on ``T_r`` tokens ONLY (1x work instead of Wx redundant
     post-AllGather quantization; cuts gather NVLink payload ~1.90x from 3,152 B/tok to
     1,664 B/tok!).
  2. Single-launch ``Ml5PrefillMnnvlGatherKernel`` (replaces ALL 3x ``AllGatherV_RING_LL``
     calls per MoE layer = 111 -> 37 launches; zero ragged padding; supports ``T_r == 0``).
  3. Existing ``prefill_group_gemm`` (``local_moe_fn``) consuming zero-copy symmetric views
     ``(x_fp8, x_sf, ids, scales)`` and writing its ``[T_all, L]`` BF16 partial directly into
     symmetric ``ws.partial_view(T_all)`` (ZERO intermediate copy!).
  4. Single-launch ``Ml5PrefillMnnvlReduceScatterKernel`` (replaces 37x NCCL ``ReduceScatter``
     ``RING_LL`` calls; 128-bit coalesced peer-pull + deterministic FP32 accumulation -> BF16
     direct to ``local_out``).

Automatically tiles along ``T_all`` into synchronized super-slabs of ``<= ws.max_total_rows``
when ``sum(dp_sizes) > ws.max_total_rows`` (e.g., 8N/16N huge chunks) so persistent symmetric
memory stays strictly ``<= 160 MiB/GPU`` (well under the 256 MiB budget!).

Gated by ``sm103_dep_prefill_a2a`` (default ``"1"`` on sm_103 DEP prefill
when MNNVL symmetric memory is available and ``ep_size in {4, 8, 16}``; ``"0"`` cleanly
restores the exact ``SM103 default`` NCCL path). NEVER activates on decode or inside CUDA-graph
capture!
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Optional

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...ops.moe.mxfp4_clamped_relu2 import MX_BLOCK_SIZE, PackedMxfp4Experts
from ...sm103_common.kernels.moe.prefill_group_gemm import probe_flashinfer_group_gemm_prefill
from ...sm103_common.kernels.moe.runner import (
    is_sm103_cutedsl_moe_available,
    resolve_prefill_moe_backend,
    sm103_moe_backend,
)
from ..kernels.comm import prefill_mnnvl_a2a as _pm

#: Re-exported env toggle name for callers and tests.
#: Group-synchronized minimum ``max(dp_sizes)`` threshold above which SM103 DEP prefill
#: MNNVL A2A activates (all steps with ``max(dp_sizes) <= 1024`` belong to SM103 push-A2A /
#: decode / small-batch paths, preventing any rank-local ``is_decode`` collective divergence!).
DEFAULT_PREFILL_MNNVL_MIN_MAX_DP_ROWS = 1024


def dep_prefill_mnnvl_a2a_enabled() -> bool:
    """Whether SM103 MNNVL Direct-P2P DEP CTX Prefill Gather & ReduceScatter is enabled."""
    return _pm.dep_prefill_mnnvl_a2a_enabled()


def ctx_mnnvl_multimem_gather_mode() -> str:
    """Resolved mode (``'auto'``, ``'on'``, ``'off'``) for SM103 NVLS Gather."""
    return _pm.ctx_mnnvl_multimem_gather_mode()


def ctx_mnnvl_multimem_rs_mode() -> str:
    """Resolved mode (``'auto'``, ``'on'``, ``'off'``) for SM103 NVLS SHARP ReduceScatter."""
    return _pm.ctx_mnnvl_multimem_rs_mode()


def ctx_mnnvl_multimem_gather_enabled() -> bool:
    """Whether SM103 NVLS ``multimem.st`` Gather is enabled (default ``'auto'``, ragged W=4)."""
    return _pm.ctx_mnnvl_multimem_gather_enabled()


def ctx_mnnvl_multimem_rs_enabled() -> bool:
    """Whether SM103 NVLS SHARP ReduceScatter is enabled (default ``'auto'``, ragged/low-CTA W=4)."""
    return _pm.ctx_mnnvl_multimem_rs_enabled()


class Ml5DepPrefillMnnvlA2A:
    """Lifecycle manager and tiled runner for SM103 DEP CTX prefill MNNVL A2A.

    Strictly isolated from decode / CUDA-graph paths:
      - NEVER allocates or runs during ``torch.cuda.is_current_stream_capturing()``.
      - Allocates ONE reusable symmetric workspace (<= 160 MiB/GPU default for 32,768 global
        rows) shared sequentially across all 37 MoE layers in a prefill forward pass.
      - Fails closed uniformly across all ranks (via collective ``prefill_mnnvl_a2a_serves``)
        back to existing NCCL whenever MNNVL is unavailable, ``ep_size not in {4, 8, 16}``,
        or toggle ``sm103_dep_prefill_a2a``.
    """

    def __init__(
        self,
        mapping: Mapping,
        *,
        hidden: int = _pm.ML5_LATENT_HIDDEN,
        top_k: int = _pm.ML5_TOP_K_ACTUAL,
        max_total_rows: int | None = None,
    ) -> None:
        self.mapping = mapping
        self.world = int(getattr(mapping, "moe_ep_size", 1))
        self.rank = int(getattr(mapping, "tp_rank", 0))
        self.hidden = int(hidden)
        self.top_k = int(top_k)
        self.max_total_rows = (
            _pm.default_prefill_mnnvl_max_total_rows(
                self.world, hidden=self.hidden, top_k=self.top_k
            )
            if max_total_rows is None
            else int(max_total_rows)
        )
        self._workspace: _pm.Ml5PrefillMnnvlWorkspace | None = None
        self._probed: bool = False
        self._supported: bool = False

    @property
    def workspace(self) -> _pm.Ml5PrefillMnnvlWorkspace | None:
        return self._workspace

    @property
    def is_ready(self) -> bool:
        return self._workspace is not None

    def ensure_workspace(
        self, device: torch.device | None = None
    ) -> _pm.Ml5PrefillMnnvlWorkspace | None:
        """Collectively probe MNNVL support and allocate the reusable symmetric prefill pool.

        Must be called outside CUDA-graph capture in identical order across all EP ranks.
        """
        if not dep_prefill_mnnvl_a2a_enabled() or sm103_moe_backend() == "baseline":
            return None
        if self._workspace is not None:
            return self._workspace
        if device is not None and device.type != "cuda":
            return None
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return None
        if self._probed and not self._supported:
            return None

        existing = _pm.peek_prefill_mnnvl_workspace(
            self.mapping, hidden=self.hidden, top_k=self.top_k
        )
        if existing is not None and existing.max_total_rows >= self.max_total_rows:
            self._workspace = existing
            self._probed = True
            self._supported = True
            return existing

        self._probed = True
        if not _pm.prefill_mnnvl_a2a_serves(self.mapping, hidden=self.hidden, top_k=self.top_k):
            self._supported = False
            return None

        try:
            ws = _pm.get_prefill_mnnvl_workspace(
                self.mapping,
                self.max_total_rows,
                hidden=self.hidden,
                top_k=self.top_k,
            )
        except Exception as exc:
            logger.warning(
                f"ML5 SM103 DEP prefill MNNVL A2A workspace declined; falling back to NCCL: {exc}"
            )
            self._supported = False
            return None

        self._workspace = ws
        self._supported = True
        logger.info(
            f"ML5 SM103 DEP prefill MNNVL A2A workspace ready: "
            f"{ws.total_bytes / (1024 * 1024):.2f} MiB/GPU "
            f"(world={ws.world}, max_total_rows={ws.max_total_rows}, "
            f"hidden={ws.hidden}, top_k={ws.top_k}, "
            f"nvls_mc={bool(getattr(ws, 'mc_base', 0))}, "
            f"multimem_gather={ctx_mnnvl_multimem_gather_mode()}, "
            f"multimem_rs={ctx_mnnvl_multimem_rs_mode()})"
        )
        return ws

    def can_serve_step(
        self,
        dp_sizes: Sequence[int] | None,
        packed: PackedMxfp4Experts | None,
        latent_in: torch.Tensor,
        *,
        top_k: int,
    ) -> tuple[bool, bool, Any]:
        """Group-synchronized predicate returning ``(can_serve, use_mxfp8_gather, mxfp8_quant_fn)``.

        CRITICAL ADP COLLECTIVE-AGREEMENT INVARIANT:
        Every checked input MUST be strictly identical across ALL EP ranks so no rank ever enters
        MNNVL Gather while a peer falls through to NCCL ``allgather``! Specifically:
          - **NEVER gate on rank-local ``is_decode`` / ``attn_metadata.num_contexts``**: on
            asymmetric ADP steps (e.g. ``dp_sizes=[8192, 0, 0, 0]`` or ``[8192, 4, 0, 1]`` during
            async request arrival or mixed decode+prefill), active prefill rank(s) have
            ``num_contexts > 0`` while idle/decode ranks have ``num_contexts == 0``.
          - Instead, gate strictly on group-synchronized ``dp_sizes`` (``max(dp_sizes) > 1024``,
            since SM103 ``Ml5EpMoeFused`` / decode path handles all ``max(dp_sizes) <= 1024``
            steps), ``packed`` geometry, ``latent_in.dtype``/``shape[1]``, ``top_k``, env toggle,
            ``not torch.cuda.is_current_stream_capturing()``, and static MNNVL readiness.
        """
        if not dep_prefill_mnnvl_a2a_enabled():
            return False, False, None
        if sm103_moe_backend() == "baseline":
            return False, False, None
        if dp_sizes is None or len(dp_sizes) != self.world:
            return False, False, None
        sizes = [int(s) for s in dp_sizes]
        if any(s < 0 for s in sizes):
            return False, False, None
        max_dp_rows = max(sizes)
        if max_dp_rows <= DEFAULT_PREFILL_MNNVL_MIN_MAX_DP_ROWS:
            return False, False, None
        total_rows = sum(sizes)
        if total_rows <= 0:
            return False, False, None
        if packed is None:
            return False, False, None
        if int(latent_in.shape[1]) != self.hidden or int(top_k) != self.top_k:
            return False, False, None
        if latent_in.dtype != torch.bfloat16:
            return False, False, None
        if not latent_in.is_cuda:
            return False, False, None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False, False, None
        if not _pm.prefill_mnnvl_a2a_geometry_serves(
            self.mapping, hidden=self.hidden, top_k=self.top_k
        ):
            return False, False, None

        ws = self._workspace
        if ws is None:
            ws = self.ensure_workspace(latent_in.device)
        if ws is None:
            return False, False, None

        # Decide whether local MoE accepts prequant_x_fp8 / prequant_x_sf directly (cuts Gather
        # NVLink payload 1.90x AND skips (W-1)x redundant remote token quantization!).
        # Guard against multi-tile tail tiles where a small tail tile might resolve to a different
        # backend than the full tile, and never drop BF16 if flashinfer_cutedsl would be picked.
        use_mxfp8 = False
        mxfp8_q = None
        if is_sm103_cutedsl_moe_available(latent_in.device, packed):
            tiles = _pm.plan_prefill_mnnvl_tiles(sizes, ws.max_total_rows)
            tile_row_counts = {t_tot for _, _, t_tot in tiles} if tiles else {total_rows}
            if all(
                resolve_prefill_moe_backend(t_tot, latent_in.device, packed) != "flashinfer_cutedsl"
                for t_tot in tile_row_counts
            ):
                _, probed_q, _ = probe_flashinfer_group_gemm_prefill()
                if probed_q is not None:
                    use_mxfp8 = True
                    mxfp8_q = probed_q

        return True, use_mxfp8, mxfp8_q

    def run(
        self,
        latent_in: torch.Tensor,
        selected_experts: torch.Tensor,
        final_scales: torch.Tensor,
        dp_sizes: Sequence[int],
        *,
        local_moe_fn: Callable[..., torch.Tensor],
        use_mxfp8_gather: bool = True,
        mxfp8_quantize_fn: Any = None,
        output: Optional[torch.Tensor] = None,
        max_ctas: Optional[int] = None,
    ) -> torch.Tensor:
        """Execute Direct-P2P MNNVL Gather -> ``local_moe_fn`` -> Direct-P2P MNNVL ReduceScatter.

        Cleanly handles:
          - Single-pass execution for all ``sum(dp_sizes) <= ws.max_total_rows`` (default 32,768),
          - Automatic synchronized super-slab tiling when ``sum(dp_sizes) > ws.max_total_rows``,
          - Empty ADP ranks (``dp_sizes[r] == 0``) participating in all barriers with 0 rows,
          - Wildly ragged sizes (e.g. ``[8192, 0, 17, 4095]``) with ZERO row padding,
          - Optional pre-allocated ``output [local_rows, hidden]`` BF16 buffer (e.g., from
            :class:`Ml5CtxScratchArena`) for zero-copy ReduceScatter writes,
          - Optional ``max_ctas`` cap (``None`` = full ``num_sms``, default per live Run ``e2f89656``).
        """
        ws = self._workspace
        assert ws is not None, "Ml5DepPrefillMnnvlA2A.run() requires an initialized workspace"
        sizes = [int(s) for s in dp_sizes]
        local_rows = sizes[ws.rank]
        device = latent_in.device
        hidden = self.hidden

        if int(latent_in.shape[0]) != local_rows:
            raise ValueError(
                f"latent_in rows={latent_in.shape[0]} != dp_sizes[{ws.rank}]={local_rows}"
            )

        out_valid: Optional[torch.Tensor] = (
            output
            if (
                output is not None
                and output.shape == (local_rows, hidden)
                and output.dtype == torch.bfloat16
                and output.is_contiguous()
                and output.device == device
            )
            else None
        )

        tiles = _pm.plan_prefill_mnnvl_tiles(sizes, ws.max_total_rows)
        if not tiles:
            if out_valid is not None:
                return out_valid
            return latent_in.new_empty((0, hidden), dtype=torch.bfloat16)

        # Quantize local rows ONCE upfront (zero per-tile launch overhead when tiled, and
        # cuts total MXFP8 quantize work across the EP group by W!).
        local_fp8: Optional[torch.Tensor] = None
        local_sf: Optional[torch.Tensor] = None
        if use_mxfp8_gather:
            if local_rows > 0:
                assert mxfp8_quantize_fn is not None
                x_bf16 = latent_in if latent_in.is_contiguous() else latent_in.contiguous()
                q_fp8, q_sf_raw = mxfp8_quantize_fn(
                    x_bf16, is_sf_swizzled_layout=False, alignment=MX_BLOCK_SIZE
                )
                local_fp8 = q_fp8.contiguous()
                local_sf = (
                    q_sf_raw.view(torch.uint8)
                    .reshape(local_rows, hidden // MX_BLOCK_SIZE)
                    .contiguous()
                )
            else:
                local_fp8 = torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device=device)
                local_sf = torch.empty(
                    (0, hidden // MX_BLOCK_SIZE), dtype=torch.uint8, device=device
                )

        ids_i32 = selected_experts.to(torch.int32).contiguous()
        sc_f32 = final_scales.to(torch.float32).contiguous()

        if len(tiles) == 1:
            _, tile_sizes, tile_total = tiles[0]
            return self._run_single_tile(
                ws=ws,
                latent_slice=latent_in,
                fp8_slice=local_fp8,
                sf_slice=local_sf,
                ids_slice=ids_i32,
                scales_slice=sc_f32,
                tile_sizes=tile_sizes,
                tile_total=tile_total,
                local_moe_fn=local_moe_fn,
                use_mxfp8_gather=use_mxfp8_gather,
                experts_dtype=selected_experts.dtype,
                scales_dtype=final_scales.dtype,
                out_slice=out_valid,
                max_ctas=max_ctas,
            )

        out_full = (
            out_valid
            if out_valid is not None
            else torch.empty((local_rows, hidden), dtype=torch.bfloat16, device=device)
        )
        for local_starts, tile_sizes, tile_total in tiles:
            s_r = local_starts[ws.rank]
            n_r = tile_sizes[ws.rank]
            e_r = s_r + n_r
            self._run_single_tile(
                ws=ws,
                latent_slice=latent_in[s_r:e_r],
                fp8_slice=local_fp8[s_r:e_r] if local_fp8 is not None else None,
                sf_slice=local_sf[s_r:e_r] if local_sf is not None else None,
                ids_slice=ids_i32[s_r:e_r],
                scales_slice=sc_f32[s_r:e_r],
                tile_sizes=tile_sizes,
                tile_total=tile_total,
                local_moe_fn=local_moe_fn,
                use_mxfp8_gather=use_mxfp8_gather,
                experts_dtype=selected_experts.dtype,
                scales_dtype=final_scales.dtype,
                out_slice=out_full[s_r:e_r],
                max_ctas=max_ctas,
            )
        return out_full

    def _run_single_tile(
        self,
        *,
        ws: _pm.Ml5PrefillMnnvlWorkspace,
        latent_slice: torch.Tensor,
        fp8_slice: Optional[torch.Tensor],
        sf_slice: Optional[torch.Tensor],
        ids_slice: torch.Tensor,
        scales_slice: torch.Tensor,
        tile_sizes: list[int],
        tile_total: int,
        local_moe_fn: Callable[..., torch.Tensor],
        use_mxfp8_gather: bool,
        experts_dtype: torch.dtype,
        scales_dtype: torch.dtype,
        out_slice: Optional[torch.Tensor],
        max_ctas: Optional[int] = None,
    ) -> torch.Tensor:
        partial_buf = ws.partial_view(tile_total)
        cta_kw: dict[str, Any] = {} if max_ctas is None else {"max_ctas": max_ctas}
        if use_mxfp8_gather:
            assert fp8_slice is not None and sf_slice is not None
            g_fp8, g_sf, g_ids, g_scales = _pm.run_prefill_mnnvl_gather(
                fp8_slice,
                sf_slice,
                ids_slice,
                scales_slice,
                ws,
                tile_sizes,
                bf16_mode=False,
                **cta_kw,
            )
            g_ids_use = g_ids if g_ids.dtype == experts_dtype else g_ids.to(experts_dtype)
            g_sc_use = g_scales if g_scales.dtype == scales_dtype else g_scales.to(scales_dtype)
            # Zero-copy shape/dtype carrier (0-byte backing via expand on 1-element tensor;
            # never read by prefill_group_gemm when prequant_x_fp8/prequant_x_sf are supplied!).
            dummy_latent = latent_slice.new_empty((1, 1)).expand(tile_total, self.hidden)
            moe_out = local_moe_fn(
                dummy_latent,
                g_ids_use,
                g_sc_use,
                prequant_x_fp8=g_fp8,
                prequant_x_sf=g_sf,
                output=partial_buf,
            )
            # If local_moe_fn wrote into a different buffer (e.g. fallback backend), stage once.
            if moe_out is not partial_buf and moe_out.data_ptr() != partial_buf.data_ptr():
                partial_buf.copy_(moe_out)
        else:
            # BF16 Gather mode: gather into partial_buf, clone so local_moe_fn never aliases
            # input & output, then stage output into partial_buf for direct-P2P ReduceScatter.
            g_lat_view, _, g_ids, g_scales = _pm.run_prefill_mnnvl_gather(
                latent_slice,
                None,
                ids_slice,
                scales_slice,
                ws,
                tile_sizes,
                bf16_mode=True,
                **cta_kw,
            )
            g_lat = g_lat_view.clone()
            g_ids_use = g_ids if g_ids.dtype == experts_dtype else g_ids.to(experts_dtype)
            g_sc_use = g_scales if g_scales.dtype == scales_dtype else g_scales.to(scales_dtype)
            moe_out = local_moe_fn(g_lat, g_ids_use, g_sc_use, output=partial_buf)
            if moe_out is not partial_buf and moe_out.data_ptr() != partial_buf.data_ptr():
                partial_buf.copy_(moe_out)

        return _pm.run_prefill_mnnvl_reducescatter(ws, tile_sizes, output=out_slice, **cta_kw)


__all__ = [
    "DEFAULT_PREFILL_MNNVL_MIN_MAX_DP_ROWS",
    "Ml5DepPrefillMnnvlA2A",
    "ctx_mnnvl_multimem_gather_enabled",
    "ctx_mnnvl_multimem_rs_enabled",
    "dep_prefill_mnnvl_a2a_enabled",
]
