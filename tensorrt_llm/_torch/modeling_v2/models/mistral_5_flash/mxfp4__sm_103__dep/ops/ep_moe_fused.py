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
"""SM103 DEP one-sided MXFP8 A2A + zero-SMEM FC2-epilogue push combine op (SM103).

Orchestrates the 5-kernel zero-host-sync, CUDA-graph-capturable, PDL-overlapped DEP MoE pipeline:
  1. Local prologue on ``T_rank`` tokens ONLY (cuts quantization work by ``W``):
     - ``pad_topk_to_12`` (or ``fused_sigmoid_logit_bias_router``) -> ``topk_ids_pad [T_rank, 12]``
       int32 + ``topk_weights_pad [T_rank, 12]`` FP32.
     - ``flashinfer.mxfp8_quantize(latent_in, is_sf_swizzled_layout=False, alignment=32)`` ->
       ``xq [T_rank, 1536]`` E4M3 + ``xsf [T_rank, 48]`` uint8.
  2. ``Ml5EpDispatchKernel`` -> pushes ``xq / xsf / ids`` ONLY to destination ranks via
     ``s >> epr_log2`` (ZERO weight bytes over NVLink, skips tail ``real_rows`` padding).
  3. ``RunnerSort512Kernel(..., expanded=True)`` -> ``p2x = (t_global << 4) | slot_k``.
  4. FC1 (``w4a8_clamped_relu2_{1cta,2cta}`` with ``p2t_shift=4``) + FC2 Push
     (``Ml5EpFc2Push{1Cta,2Cta}Kernel`` pushing 8-BF16 vectors directly into owner slot buffer
     ``[tmax, 10, 1536]`` under the FC2 weight stream, publishing ``DONE_FLAGS``).
  5. ``Ml5EpCombineReduceKernel`` (192 threads, zero SMEM, deterministic FP32 slot order over
     local FP32 ``topk_weights_pad``, exact bit match vs single-GPU ``moe_finalize_fp32_ref``).

GB300 (152-SM) tile selection:
  - Prefers 1-CTA up to ``avg_m <= 160`` (keeps 152 SMs saturated without 2-CTA pairing loss on
    low/mid-batch DEP4/DEP8/DEP16 decode!), switching to 2-CTA power-of-two tiles
    ``n_tile in (64, 128, 256)`` ONLY (never 192!) above ``avg_m > 160``.

Kill switch & fallback:
  - Controlled by ``sm103_dep_ep_moe`` (default ON; set ``=0`` for clean A/B
    isolation back to NCCL allgather + reducescatter).
  - Cleanly falls back to NCCL for non-MNNVL clusters, CPU tests, unsupported shapes, or large
    prefill steps where ``tmax > ws.max_tokens`` or ``W * tmax > CLUSTER_MAX_ROWS (16384)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...ops.moe.mxfp4_clamped_relu2 import MX_BLOCK_SIZE, PackedMxfp4Experts
from ...sm103_common.kernels.moe.router_and_sort import (
    CLUSTER_MAX_ROWS,
    NUM_EXPERTS,
    TOP_K_ACTUAL,
    TOP_K_PAD,
    fused_sigmoid_logit_bias_router,
    max_tiles_for,
    pad_topk_to_12,
    run_runner_sort_512,
)
from ...sm103_common.kernels.moe.runner import (
    EARLY_RELEASE_MAX_ROWS,
    get_streamk_workspace,
    is_sm103_cutedsl_moe_available,
)
from ...sm103_common.kernels.moe.w4a8_clamped_relu2_1cta import (
    MMA_M,
    SUPPORTED_1CTA_N_TILES,
    run_w4a8_clamped_relu2_1cta,
)
from ...sm103_common.kernels.moe.w4a8_clamped_relu2_2cta import (
    PAIR_M,
    SUPPORTED_2CTA_N_TILES,
    run_w4a8_clamped_relu2_2cta,
)
from ...sm103_common.ops.mxfp8_layout import swizzled_sf_numel
from ..kernels.comm import moe_a2a as _a2a
from ..kernels.moe.ep_moe_fused import (
    EXPANDED_SLOT_SHIFT,
    run_ml5_ep_combine_reduce,
    run_ml5_ep_dispatch,
    run_ml5_ep_fc2_push_1cta,
    run_ml5_ep_fc2_push_2cta,
)

DEFAULT_DEP_EP_A2A_V2_MAX_EP = _a2a.DEFAULT_DEP_EP_A2A_V2_MAX_EP
#: Default maximum per-rank token capacity of the symmetric MNNVL workspace.
#: - DEP2 / DEP4: 1024 tokens/rank (22.1 MiB/GPU MXFP8 / 36.6 MiB BF16 on DEP4)
#: - DEP8 / DEP16: 512 tokens/rank (14.4 MiB MXFP8 on DEP8, 20.8 MiB MXFP8 on DEP16)
DEFAULT_MAX_TOKENS_SMALL_WORLD = 1024
DEFAULT_MAX_TOKENS_LARGE_WORLD = 512

#: Maximum total dispatched rows ``W * tmax`` served by a single RunnerSort512 launch.
MAX_DISPATCH_ROWS = CLUSTER_MAX_ROWS  # 16384

#: GB300 152-SM 1-CTA preference threshold: keep 1-CTA up to ``avg_m <= 160`` (proven on live GB300).
GB300_1CTA_MAX_AVG_M = 160.0

_QUANT_CACHE: dict[str, Any] = {}
_PADDED_STEPS_LOGGED = 0


def dep_push_a2a_enabled() -> bool:
    """Return True (one-sided MNNVL MXFP8 Push-A2A is enabled on SM103 DEP)."""
    return True


def dep_combine_mxfp8_enabled() -> bool:
    """Return False (BF16 FC2-Push Combine A2A is the certified lossless SM103 DEP path)."""
    return False


def dep_ep_a2a_v2_max_ep() -> int:
    """Return max ``ep_size`` eligible for v2 high-SOL DEP MNNVL EP dispatch (``8``)."""
    return _a2a.dep_ep_a2a_v2_max_ep()


def dep_ep_a2a_v2_enabled(ep_size: int | None = None) -> bool:
    """Return True for ``ep_size <= 8`` (v2 dispatch) and False for ``ep_size >= 16``."""
    return _a2a.dep_ep_a2a_v2_enabled(ep_size=ep_size)


def dep_combine_fused_norm_mxfp8_enabled() -> bool:
    """Return False (dense BF16 fc2_latent uses standard BF16 combine output)."""
    return False


def dep_prefill_a2a_enabled() -> bool:
    """Return False (large prefill steps use MNNVL Prefill Gather + ReduceScatter)."""
    return False


def dep_prefill_a2a_chunk_size(world: int, ws_max_tokens: int) -> int:
    """Compute synchronized per-rank chunk size bounded by workspace capacity."""
    if world < 2 or ws_max_tokens <= 0:
        return 0
    return max(1, min(int(ws_max_tokens), MAX_DISPATCH_ROWS // int(world)))


def plan_prefill_a2a_chunks(
    dp_sizes: Sequence[int],
    chunk_cap: int,
) -> list[tuple[int, int, list[int]]]:
    """Partition per-rank prefill token counts into synchronized MNNVL Push-A2A chunks.

    Each returned tuple ``(start, chunk_tmax, chunk_dp_sizes)`` covers global chunk slice
    ``[start, start + chunk_tmax)`` where:
      - ``chunk_tmax = min(chunk_cap, max_dp - start)`` is strictly in ``[1, chunk_cap]``
      - ``chunk_dp_sizes[r] = max(0, min(dp_sizes[r] - start, chunk_tmax))``
      - ``sum(chunk_dp_sizes[r] for all chunks) == dp_sizes[r]`` for every rank ``r``
      - Every rank executes the exact same number of chunks ``ceil(max(dp_sizes) / chunk_cap)``
        in lockstep, with ranks that finished earlier cleanly participating with 0 local rows.
    """
    if chunk_cap <= 0:
        raise ValueError(f"chunk_cap must be positive, got {chunk_cap}")
    sizes = [int(s) for s in dp_sizes]
    if not sizes:
        return []
    if any(s < 0 for s in sizes):
        raise ValueError(f"dp_sizes must be non-negative, got {sizes}")
    tmax = max(sizes)
    if tmax <= 0:
        return []
    plan: list[tuple[int, int, list[int]]] = []
    for start in range(0, tmax, chunk_cap):
        c_tmax = min(chunk_cap, tmax - start)
        c_sizes = [max(0, min(s - start, c_tmax)) for s in sizes]
        plan.append((start, c_tmax, c_sizes))
    return plan


def _get_mxfp8_quantize() -> Any | None:
    if "fn" not in _QUANT_CACHE:
        try:
            import flashinfer

            _QUANT_CACHE["fn"] = getattr(flashinfer, "mxfp8_quantize", None)
        except Exception:
            _QUANT_CACHE["fn"] = None
    return _QUANT_CACHE["fn"]


def default_push_a2a_max_tokens(world: int, model_max_num_tokens: int | None = None) -> int:
    """Compute bounded per-rank workspace capacity ``tmax`` for ``world`` ranks."""
    if world < 2:
        return 0
    hard_cap = MAX_DISPATCH_ROWS // world
    cap = DEFAULT_MAX_TOKENS_SMALL_WORLD if world <= 4 else DEFAULT_MAX_TOKENS_LARGE_WORLD
    if model_max_num_tokens is not None and int(model_max_num_tokens) > 0:
        cap = min(cap, int(model_max_num_tokens))
    return max(1, min(cap, hard_cap))


def choose_dep_push_n_tile(
    total_rows: int,
    e_local: int,
    inter_local: int,
    *,
    hidden: int = _a2a.ML5_LATENT_HIDDEN,
    top_k: int = TOP_K_ACTUAL,
    force_mode: Optional[str] = None,
    force_n_tile: Optional[int] = None,
) -> tuple[int, bool]:
    """GB300 152-SM tile selector for SM103 DEP fused FC1 + FC2-Push.

    CRITICAL GB300 RULES (calibrated to live ``nsc-lhr`` GB300 152-SM sweep ``3eea3dce``):
      - Prefer 1-CTA up to ``avg_m <= 160`` so 152 SMs stay fully saturated without 2-CTA pairing
        under-occupancy on decode / verify batches:
          * ``avg_m <= 6``    -> 1-CTA ``n_tile = 8``
          * ``avg_m <= 45``   -> 1-CTA ``n_tile = 16``
          * ``avg_m <= 160``  -> 1-CTA ``n_tile = 64`` if ``e_local >= 128`` else ``32``
            (DEP8 ``e_local=64`` / DEP16 ``e_local=32`` beat 64 by 3.9%-6.9% with ``n_tile=32``)
      - Above ``avg_m > 160`` (large prefill / high-concurrency DEP16), use 2-CTA with strictly
        power-of-two ``n_tile in (64, 128, 256)`` ONLY (never 192!):
          * ``160 < avg_m <= 240`` -> 2-CTA ``n_tile = 128`` (if 2-CTA eligible, else 1-CTA)
          * ``avg_m > 240``        -> 2-CTA ``n_tile = 256`` (if 2-CTA eligible, else 1-CTA)
    """
    can_2cta = (inter_local % PAIR_M == 0) and (hidden % PAIR_M == 0)

    if force_mode is not None:
        if force_mode not in ("1cta", "2cta"):
            raise ValueError(f"force_mode must be '1cta', '2cta', or None; got {force_mode!r}")
        use_2cta = force_mode == "2cta"
        if use_2cta and not can_2cta:
            raise ValueError(
                f"2-CTA requires inter_local ({inter_local}) and hidden ({hidden}) divisible by {PAIR_M}"
            )
        if force_n_tile is not None:
            valid = SUPPORTED_2CTA_N_TILES if use_2cta else SUPPORTED_1CTA_N_TILES
            if force_n_tile not in valid:
                raise ValueError(
                    f"n_tile={force_n_tile} invalid for {force_mode}; expected one of {valid}"
                )
            return int(force_n_tile), use_2cta
        return (128 if use_2cta else 32), use_2cta

    if force_n_tile is not None:
        if force_n_tile in SUPPORTED_1CTA_N_TILES:
            return int(force_n_tile), False
        if force_n_tile in SUPPORTED_2CTA_N_TILES and can_2cta:
            return int(force_n_tile), True
        raise ValueError(
            f"force_n_tile={force_n_tile} incompatible with inter_local={inter_local}, hidden={hidden}"
        )

    avg_m = (max(1, int(total_rows)) * int(top_k)) / max(1, int(e_local))
    if avg_m <= 6.0:
        return 8, False
    if avg_m <= 45.0:
        return 16, False
    if avg_m <= GB300_1CTA_MAX_AVG_M or not can_2cta:
        return (64 if int(e_local) >= 128 else 32), False
    if avg_m <= 240.0:
        return 128, True
    return 256, True


def publish_step_real_rows(
    num_tokens: int,
    num_generations: int,
    num_ctx_tokens: int,
    request_ids: Any,
    dummy_id_floor: int,
    real_rows: torch.Tensor,
) -> int:
    """Wrapper around :func:`moe_a2a.publish_real_rows` with bounded diagnostic logging."""
    rows = _a2a.publish_real_rows(
        num_tokens,
        num_generations,
        num_ctx_tokens,
        request_ids,
        dummy_id_floor,
        real_rows,
    )
    global _PADDED_STEPS_LOGGED
    if rows < num_tokens and _PADDED_STEPS_LOGGED < 16:
        _PADDED_STEPS_LOGGED += 1
        logger.info(
            f"ML5 SM103 DEP push A2A: step of {num_tokens} rows, {rows} real "
            f"({num_tokens - rows} CUDA-graph padding rows skipped)"
        )
    return rows


class Ml5EpMoeFused:
    """Lifecycle manager and runner for SM103 DEP one-sided MXFP8 A2A + FC2 push MoE.

    Holds the EP group's symmetric ``Ml5MoeA2AWorkspace`` (allocated collectively outside
    CUDA-graph capture) and the static ``real_rows`` int32 device word for CUDA-graph padding skip.
    """

    def __init__(
        self,
        mapping: Mapping,
        *,
        hidden: int = _a2a.ML5_LATENT_HIDDEN,
        num_experts: int = NUM_EXPERTS,
        top_k_actual: int = TOP_K_ACTUAL,
        top_k_pad: int = TOP_K_PAD,
        max_num_tokens: int | None = None,
    ) -> None:
        self.mapping = mapping
        self.world = int(getattr(mapping, "moe_ep_size", 1))
        self.rank = int(getattr(mapping, "tp_rank", 0))
        self.hidden = int(hidden)
        self.num_experts = int(num_experts)
        self.top_k_actual = int(top_k_actual)
        self.top_k_pad = int(top_k_pad)
        self.max_tokens = default_push_a2a_max_tokens(self.world, max_num_tokens)

        self._workspace: _a2a.Ml5MoeA2AWorkspace | None = None
        self._probed: bool = False
        self._supported: bool = False
        self._real_rows_word: torch.Tensor | None = None
        # SM103 Component B: zero-allocation pinned real_rows publisher (folds into StepInputPack).
        self._fast_real_rows_publisher: Any = None
        # Reusable per-device scratch tensors (shared sequentially across all 36+ MoE layers
        # on the same stream) to avoid per-layer CUDA-graph allocator growth on `_side_stream`.
        self._scratch: dict[str, Any] = {}
        self._captured_scratch_keys: set[str] = set()
        self._retired_scratch: list[torch.Tensor] = []

    def _get_scratch(
        self,
        device: torch.device,
        total_rows: int,
        max_tiles: int,
        max_perm: int,
        inter_local: int,
        *,
        capturing: bool | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return reusable (or grown) sort + FC1 scratch views for this MoE call.

        Grows lazily outside CUDA-graph capture; during capture, if an existing buffer is too
        small, allocates a fresh graph-local tensor without mutating ``self._scratch`` so
        previously captured graphs never lose references to their static backing storage.
        Only buffers actually reused during capture are retained in ``_retired_scratch``
        when later superseded outside capture.
        """
        e2p_need = total_rows * TOP_K_PAD
        h_need = max_perm * inter_local
        h_sf_need = max_perm * (inter_local // MX_BLOCK_SIZE)
        if capturing is None:
            capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()

        s = self._scratch
        if s.get("device") != device:
            if capturing:
                i32 = dict(dtype=torch.int32, device=device)
                return (
                    torch.empty(e2p_need, **i32),
                    torch.empty(max_perm, **i32),
                    torch.empty(1, **i32),
                    torch.empty(max_tiles, **i32),
                    torch.empty(max_tiles, **i32),
                    torch.empty(1, **i32),
                    torch.empty((max_perm, inter_local), dtype=torch.float8_e4m3fn, device=device),
                    torch.empty(
                        (max_perm, inter_local // MX_BLOCK_SIZE), dtype=torch.uint8, device=device
                    ),
                )
            for key, val in s.items():
                if key in self._captured_scratch_keys and isinstance(val, torch.Tensor):
                    self._retired_scratch.append(val)
            self._captured_scratch_keys.clear()
            s.clear()
            s["device"] = device

        def _ensure_1d(key: str, need: int, dtype: torch.dtype) -> torch.Tensor:
            buf = s.get(key)
            if buf is None or buf.numel() < need:
                fresh = torch.empty((need,), dtype=dtype, device=device)
                if not capturing:
                    if key in self._captured_scratch_keys and isinstance(buf, torch.Tensor):
                        self._retired_scratch.append(buf)
                        self._captured_scratch_keys.discard(key)
                    s[key] = fresh
                return fresh
            if capturing:
                self._captured_scratch_keys.add(key)
            return buf[:need]

        e2p = _ensure_1d("e2p", e2p_need, torch.int32)
        p2x = _ensure_1d("p2x", max_perm, torch.int32)
        total = _ensure_1d("total", 1, torch.int32)
        t2e = _ensure_1d("t2e", max_tiles, torch.int32)
        t2l = _ensure_1d("t2l", max_tiles, torch.int32)
        nt = _ensure_1d("nt", 1, torch.int32)
        h = _ensure_1d("h", h_need, torch.float8_e4m3fn).view(max_perm, inter_local)
        h_sf = _ensure_1d("h_sf", h_sf_need, torch.uint8).view(
            max_perm, inter_local // MX_BLOCK_SIZE
        )
        return e2p, p2x, total, t2e, t2l, nt, h, h_sf

    @property
    def workspace(self) -> _a2a.Ml5MoeA2AWorkspace | None:
        return self._workspace

    @property
    def max_dispatch_rows(self) -> int:
        return MAX_DISPATCH_ROWS

    @property
    def is_ready(self) -> bool:
        return self._workspace is not None

    @property
    def real_rows_word(self) -> torch.Tensor | None:
        return self._real_rows_word

    def ensure_real_rows_word(self, device: torch.device) -> torch.Tensor:
        """Return (or lazily create) the static int32 device word holding ``real_rows``."""
        if self._real_rows_word is None or self._real_rows_word.device != device:
            self._real_rows_word = torch.full((4,), 2**31 - 1, dtype=torch.int32, device=device)
        return self._real_rows_word

    def reset_real_rows(self) -> None:
        """Disable real-row capping (default: every token row up to ``ntok`` is real)."""
        if self._fast_real_rows_publisher is not None:
            self._fast_real_rows_publisher.invalidate()
        if self._real_rows_word is not None and not (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        ):
            self._real_rows_word[0].fill_(2**31 - 1)

    def publish_real_rows(
        self,
        num_tokens: int,
        num_generations: int,
        num_ctx_tokens: int,
        request_ids: Any,
        dummy_id_floor: int,
        *,
        device: torch.device | None = None,
    ) -> int:
        """Publish this step's real token row count before eager / capture / replay execution."""
        dev = device
        if dev is None:
            if self._workspace is not None:
                dev = self._workspace.device
            elif torch.cuda.is_available():
                dev = torch.device("cuda", torch.cuda.current_device())
            else:
                dev = torch.device("cpu")
        word = self.ensure_real_rows_word(dev)
        from ...sm103_common.dep_fast_step_prep import (
            FastRealRowsPublisher,
            sm103_dep_fast_step_prep_enabled,
        )

        if sm103_dep_fast_step_prep_enabled():
            pub = self._fast_real_rows_publisher
            if pub is None:
                pub = FastRealRowsPublisher()
                self._fast_real_rows_publisher = pub
            rows = pub.publish(
                num_tokens,
                num_generations,
                num_ctx_tokens,
                request_ids,
                dummy_id_floor,
                word,
            )
            global _PADDED_STEPS_LOGGED
            if rows < num_tokens and _PADDED_STEPS_LOGGED < 16:
                _PADDED_STEPS_LOGGED += 1
                logger.info(
                    f"ML5 SM103 DEP push A2A: step of {num_tokens} rows, {rows} real "
                    f"({num_tokens - rows} CUDA-graph padding rows skipped)"
                )
            return rows
        return publish_step_real_rows(
            num_tokens,
            num_generations,
            num_ctx_tokens,
            request_ids,
            dummy_id_floor,
            word,
        )

    def ensure_workspace(
        self, device: torch.device | None = None
    ) -> _a2a.Ml5MoeA2AWorkspace | None:
        """Collectively probe MNNVL support and allocate the symmetric workspace outside capture.

        Every rank in the EP group MUST invoke this in the same order (e.g. from
        ``post_load_weights`` / ``cache_derived_state`` or first eager step).
        """
        if not dep_push_a2a_enabled():
            return None
        if self._workspace is not None:
            return self._workspace
        if device is not None and device.type != "cuda":
            return None
        if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
            return None
        if self._probed and not self._supported:
            return None

        combine_mxfp8 = dep_combine_mxfp8_enabled()
        existing = _a2a.peek_workspace(
            self.mapping,
            hidden=self.hidden,
            top_k_actual=self.top_k_actual,
            top_k_pad=self.top_k_pad,
            combine_mxfp8=combine_mxfp8,
        )
        if existing is not None and existing.max_tokens >= self.max_tokens:
            self._workspace = existing
            self._probed = True
            self._supported = True
            self.ensure_real_rows_word(existing.device)
            return existing

        self._probed = True
        if not _a2a.push_a2a_serves(
            self.mapping,
            num_experts=self.num_experts,
            top_k_actual=self.top_k_actual,
            top_k_pad=self.top_k_pad,
            hidden=self.hidden,
        ):
            self._supported = False
            return None
        if _get_mxfp8_quantize() is None:
            self._supported = False
            return None

        try:
            ws = _a2a.get_workspace(
                self.mapping,
                self.max_tokens,
                hidden=self.hidden,
                top_k_actual=self.top_k_actual,
                top_k_pad=self.top_k_pad,
                combine_mxfp8=combine_mxfp8,
            )
        except Exception as exc:
            logger.warning(
                f"ML5 SM103 DEP push A2A workspace setup declined; falling back to NCCL: {exc}"
            )
            self._supported = False
            return None

        self._workspace = ws
        self._supported = True
        self.ensure_real_rows_word(ws.device)
        logger.info(
            f"ML5 SM103 DEP push A2A workspace ready: {ws.total_bytes / (1024 * 1024):.1f} MiB/GPU "
            f"(world={ws.world}, max_tokens={ws.max_tokens}, hidden={ws.hidden}, "
            f"top_k={ws.top_k_actual}/{ws.top_k_pad}, combine_mxfp8={ws.combine_mxfp8})"
        )
        return ws

    def can_serve_step(
        self,
        dp_sizes: Sequence[int] | None,
        packed: PackedMxfp4Experts,
        device: torch.device,
    ) -> bool:
        """Group-synchronized decision: True iff ALL EP ranks should take the push-A2A path.

        Every checked input (env toggle, workspace availability, ``dp_sizes``, ``packed`` shapes,
        device type) is identical across all EP ranks, so every rank agrees without communication.
        When ``tmax > ws.max_tokens`` or ``W * tmax > MAX_DISPATCH_ROWS`` (prefill steps), returns
        True iff chunked prefill push-A2A is enabled (``sm103_dep_ep_moe``).
        """
        if not dep_push_a2a_enabled():
            return False
        if dp_sizes is None or len(dp_sizes) != self.world:
            return False
        tmax = max(int(s) for s in dp_sizes)
        if tmax <= 0:
            return False
        ws = self._workspace
        if ws is None:
            ws = self.ensure_workspace(device)
        if ws is None:
            return False
        if tmax > ws.max_tokens or self.world * tmax > MAX_DISPATCH_ROWS:
            # Challenger M1: never enter multi-chunk Push-A2A during CUDA-graph capture
            # (preserves single-chunk decode real_rows skip + SM103 overlap invariants).
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return False
            if not dep_prefill_a2a_enabled():
                return False
            if dep_prefill_a2a_chunk_size(self.world, ws.max_tokens) <= 0:
                return False
        if (
            packed.hidden_size != self.hidden
            or packed.hidden_size_padded != self.hidden
            or packed.intermediate_size_local != packed.intermediate_size_padded
            or packed.intermediate_size_local % MMA_M != 0
            or packed.num_local_experts * self.world != self.num_experts
        ):
            return False
        if not is_sm103_cutedsl_moe_available(device, packed):
            return False
        return _get_mxfp8_quantize() is not None

    def _run_chunk_from_prepared(
        self,
        ws: _a2a.Ml5MoeA2AWorkspace,
        packed: PackedMxfp4Experts,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        ids_pad: torch.Tensor,
        weights_pad: torch.Tensor,
        out_buf: torch.Tensor,
        *,
        tmax: int,
        active_rows: int | None = None,
        clamp_value: float,
        real_rows: Optional[torch.Tensor],
        force_mode: Optional[str],
        force_n_tile: Optional[int],
        use_streamk: Optional[bool],
        out_sf: Optional[torch.Tensor] = None,
        fc2_norm_w: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
    ) -> None:
        """Execute one synchronized MNNVL Push-A2A chunk ``1 <= tmax <= ws.max_tokens``."""
        device = out_buf.device
        world = ws.world
        total_rows = world * tmax
        tile_rows = total_rows if active_rows is None else max(1, min(total_rows, int(active_rows)))
        e_local = packed.num_local_experts
        inter_local = packed.intermediate_size_local
        local_offset = ws.rank * e_local
        combine_mxfp8 = bool(getattr(ws, "combine_mxfp8", False))
        slot_sf_off = int(getattr(ws, "slot_sf_off", 0)) if combine_mxfp8 else 0

        assert 1 <= tmax <= ws.max_tokens and total_rows <= MAX_DISPATCH_ROWS

        # 2. One-Sided MXFP8 Push Dispatch (ZERO dispatch weight bytes).
        # Live-validated SM103 Component C polish (-33 us/39L): keep v2 ON for Dispatch
        # (and fused router/quant in modeling.py), while keeping FC2Push + Combine on v1!
        run_ml5_ep_dispatch(
            xq,
            xsf,
            ids_pad,
            ws.peers,
            ws.base,
            ws.offs,
            tmax,
            ws.rank,
            world,
            num_experts=self.num_experts,
            real_rows=real_rows,
            use_v2=dep_ep_a2a_v2_enabled(ep_size=world),
        )

        # Views of the symmetric workspace's receive buffers [W * tmax, ...].
        x_recv = ws.recv_xq(tmax)
        xsf_recv = ws.recv_xsf(tmax)
        ids_recv = ws.recv_ids(tmax)

        # 3. Deterministic RunnerSort512 with expanded=True -> p2x = (t_global << 4) | k.
        n_tile, use_2cta = choose_dep_push_n_tile(
            tile_rows,
            e_local,
            inter_local,
            hidden=self.hidden,
            top_k=self.top_k_actual,
            force_mode=force_mode,
            force_n_tile=force_n_tile,
        )
        max_tiles = max_tiles_for(total_rows, e_local, n_tile, TOP_K_PAD)
        max_perm = max_tiles * n_tile
        e2p, p2x, total, t2e, t2l, nt, h, h_sf = self._get_scratch(
            device, total_rows, max_tiles, max_perm, inter_local
        )
        run_runner_sort_512(
            ids_recv,
            local_offset,
            e_local,
            n_tile,
            e2p,
            p2x,
            total,
            t2e,
            t2l,
            nt,
            early_release=not use_2cta,
            expanded=True,
        )

        # 4. Ungated W4A8 FC1 (p2t_shift=4) + Zero-SMEM FC2 Push Epilogue (BF16 or MXFP8).
        w1_sf = packed.w1_scale_swizzled
        w2_sf = packed.w2_scale_swizzled

        if use_2cta:
            run_w4a8_clamped_relu2_2cta(
                packed.w1_weight,
                w1_sf,
                None,
                None,
                x_recv,
                xsf_recv,
                h,
                h_sf,
                None,
                t2e,
                t2l,
                p2x,
                nt,
                n_tile=n_tile,
                clamp_value=clamp_value,
                max_acc_stages=3,
                p2t_shift=EXPANDED_SLOT_SHIFT,
            )
            run_ml5_ep_fc2_push_2cta(
                packed.w2_weight,
                w2_sf,
                h,
                h_sf,
                t2e,
                t2l,
                p2x,
                nt,
                ws.peers,
                ws.base,
                ws.slot_off,
                tmax,
                ws.rank,
                world,
                n_tile=n_tile,
                top_k_actual=self.top_k_actual,
                max_acc_stages=3,
                combine_mxfp8=combine_mxfp8,
                slot_sf_off=slot_sf_off,
                use_v2=False,
            )
        else:
            sk_ws = None if use_streamk is False else get_streamk_workspace(device, n_tile=n_tile)
            run_w4a8_clamped_relu2_1cta(
                packed.w1_weight,
                w1_sf,
                None,
                None,
                x_recv,
                xsf_recv,
                h,
                h_sf,
                None,
                t2e,
                t2l,
                p2x,
                nt,
                sk_ws,
                n_tile=n_tile,
                max_tiles=max_tiles,
                clamp_value=clamp_value,
                early_release=(total_rows <= EARLY_RELEASE_MAX_ROWS),
                use_streamk=use_streamk,
                p2t_shift=EXPANDED_SLOT_SHIFT,
            )
            run_ml5_ep_fc2_push_1cta(
                packed.w2_weight,
                w2_sf,
                h,
                h_sf,
                t2e,
                t2l,
                p2x,
                nt,
                ws.peers,
                ws.base,
                ws.slot_off,
                tmax,
                ws.rank,
                world,
                n_tile=n_tile,
                top_k_actual=self.top_k_actual,
                combine_mxfp8=combine_mxfp8,
                slot_sf_off=slot_sf_off,
                use_v2=False,
            )

        # 5. Local Deterministic FP32 Combine Reduce (+ optional fused fc2_norm + 128x4 MXFP8 quant).
        run_ml5_ep_combine_reduce(
            weights_pad,
            out_buf,
            ws.base,
            ws.slot_off,
            world,
            top_k_actual=self.top_k_actual,
            real_rows=real_rows,
            combine_mxfp8=combine_mxfp8,
            slot_sf_off=slot_sf_off,
            out_sf=out_sf,
            fc2_norm_w=fc2_norm_w,
            eps=eps,
            use_v2=False,
        )

    def run(
        self,
        latent_in: torch.Tensor,
        packed: PackedMxfp4Experts,
        dp_sizes: Sequence[int],
        *,
        selected_experts: Optional[torch.Tensor] = None,
        final_scales: Optional[torch.Tensor] = None,
        router_logits: Optional[torch.Tensor] = None,
        router_bias: Optional[torch.Tensor] = None,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        clamp_value: float = 16.0,
        real_rows: Optional[torch.Tensor] = None,
        force_mode: Optional[str] = None,
        force_n_tile: Optional[int] = None,
        use_streamk: Optional[bool] = None,
        output: Optional[torch.Tensor] = None,
        fc2_norm_w: Optional[torch.Tensor] = None,
        fc2_norm_eps: float = 1e-6,
        return_mxfp8: bool = False,
        prequant_x_fp8: Optional[torch.Tensor] = None,
        prequant_x_sf: Optional[torch.Tensor] = None,
    ) -> Any:
        """Execute the full 5-kernel DEP one-sided MXFP8 A2A + FC2-push MoE pipeline.

        When ``return_mxfp8=True`` and ``fc2_norm_w`` is supplied on single-chunk steps
        (``1 <= tmax <= ws.max_tokens`` and ``W * tmax <= MAX_DISPATCH_ROWS``), executes the
        SM103 fused ``Combine + fc2_norm + 128x4 MXFP8 quant`` row epilogue directly inside
        ``Ml5EpCombineReduceKernel`` and returns ``(out_fp8 [T, L], out_sf [pad_up(T,128)*(L//32)])``
        for direct consumption by ``mxfp8_linear_prequantized(..., fc2_latent_mxfp8)`` (eliminating
        78 standalone kernel launches/step + intermediate BF16 HBM round-trip!).

        When ``return_mxfp8=False`` (default), returns ``[T, L]`` BF16 identically to SM103.
        """
        ws = self._workspace
        assert ws is not None, "Ml5EpMoeFused.run() requires an initialized workspace"
        ntok = int(latent_in.shape[0])
        device = latent_in.device
        world = ws.world
        tmax = max(int(s) for s in dp_sizes)
        total_rows = world * tmax

        # 1. Local Prologue on T_rank tokens ONLY (single launch even for multi-chunk prefill!).
        if selected_experts is None and final_scales is None:
            assert router_logits is not None and router_bias is not None
            if ntok > 0:
                ids_pad, weights_pad = fused_sigmoid_logit_bias_router(
                    router_logits,
                    router_bias,
                    topk=self.top_k_actual,
                    routed_scale=routed_scale,
                    bias_space=bias_space,
                )
            else:
                ids_pad = torch.empty((0, self.top_k_pad), dtype=torch.int32, device=device)
                weights_pad = torch.empty((0, self.top_k_pad), dtype=torch.float32, device=device)
        else:
            assert selected_experts is not None and final_scales is not None
            if ntok > 0:
                ids_pad, weights_pad = pad_topk_to_12(selected_experts, final_scales)
            else:
                ids_pad = torch.empty((0, self.top_k_pad), dtype=torch.int32, device=device)
                weights_pad = torch.empty((0, self.top_k_pad), dtype=torch.float32, device=device)

        if (
            ntok > 0
            and prequant_x_fp8 is not None
            and prequant_x_sf is not None
            and prequant_x_fp8.shape == (ntok, self.hidden)
            and prequant_x_fp8.dtype == torch.float8_e4m3fn
            and prequant_x_fp8.is_contiguous()
            and prequant_x_fp8.device == device
            and prequant_x_sf.shape == (ntok, self.hidden // MX_BLOCK_SIZE)
            and prequant_x_sf.dtype == torch.uint8
            and prequant_x_sf.is_contiguous()
            and prequant_x_sf.device == device
        ):
            xq = prequant_x_fp8
            xsf = prequant_x_sf
        elif ntok > 0:
            quant_fn = _get_mxfp8_quantize()
            assert quant_fn is not None
            x_bf16 = latent_in.to(torch.bfloat16).contiguous()
            xq, xsf_raw = quant_fn(x_bf16, is_sf_swizzled_layout=False, alignment=MX_BLOCK_SIZE)
            xsf = xsf_raw.view(torch.uint8).reshape(ntok, self.hidden // MX_BLOCK_SIZE).contiguous()
        else:
            xq = torch.empty((0, self.hidden), dtype=torch.float8_e4m3fn, device=device)
            xsf = torch.empty((0, self.hidden // MX_BLOCK_SIZE), dtype=torch.uint8, device=device)

        is_single_chunk = 1 <= tmax <= ws.max_tokens and total_rows <= MAX_DISPATCH_ROWS
        if (
            return_mxfp8
            and is_single_chunk
            and fc2_norm_w is not None
            and dep_combine_fused_norm_mxfp8_enabled()
        ):
            out_fp8 = torch.empty((ntok, self.hidden), dtype=torch.float8_e4m3fn, device=device)
            sf_len = swizzled_sf_numel(ntok, self.hidden) if ntok > 0 else 0
            out_sf = torch.empty((sf_len,), dtype=torch.uint8, device=device)
            norm_w_c = fc2_norm_w.to(torch.bfloat16).contiguous()
            self._run_chunk_from_prepared(
                ws,
                packed,
                xq,
                xsf,
                ids_pad,
                weights_pad,
                out_fp8,
                tmax=tmax,
                active_rows=None,
                clamp_value=clamp_value,
                real_rows=real_rows,
                force_mode=force_mode,
                force_n_tile=force_n_tile,
                use_streamk=use_streamk,
                out_sf=out_sf,
                fc2_norm_w=norm_w_c,
                eps=fc2_norm_eps,
            )
            return out_fp8, out_sf

        out = (
            output
            if (output is not None and output.dtype == torch.bfloat16)
            else torch.empty((ntok, self.hidden), dtype=torch.bfloat16, device=device)
        )

        # Single-chunk fast path (BF16 output).
        if is_single_chunk:
            self._run_chunk_from_prepared(
                ws,
                packed,
                xq,
                xsf,
                ids_pad,
                weights_pad,
                out,
                tmax=tmax,
                active_rows=None,
                clamp_value=clamp_value,
                real_rows=real_rows,
                force_mode=force_mode,
                force_n_tile=force_n_tile,
                use_streamk=use_streamk,
            )
        else:
            # Multi-chunk prefill MNNVL MXFP8 Push-A2A path:
            # Every rank executes the exact same chunk schedule ``ceil(tmax / chunk_cap)``.
            # Ranks with fewer tokens cleanly participate with 0-row slices on tail chunks so
            # dispatch/combine epochs stay strictly synchronized across active and idle ranks.
            chunk_cap = dep_prefill_a2a_chunk_size(world, ws.max_tokens)
            assert chunk_cap > 0, "Invalid chunk_cap for chunked prefill push-A2A"
            chunks = plan_prefill_a2a_chunks(dp_sizes, chunk_cap)
            # Prefill chunks are never CUDA-graph-padded; if a caller ever passes a real_rows
            # device word on a multi-chunk call, never pass an unshifted step-level count into
            # chunk[start:end] (chunk boundaries already slice exact real rows per rank).
            empty_xq = xq[:0]
            empty_xsf = xsf[:0]
            empty_ids = ids_pad[:0]
            empty_wts = weights_pad[:0]
            empty_out = out[:0]
            for start, c_tmax, c_sizes in chunks:
                end = min(ntok, start + c_tmax)
                if start < end:
                    c_xq = xq[start:end]
                    c_xsf = xsf[start:end]
                    c_ids = ids_pad[start:end]
                    c_wts = weights_pad[start:end]
                    c_out = out[start:end]
                else:
                    c_xq = empty_xq
                    c_xsf = empty_xsf
                    c_ids = empty_ids
                    c_wts = empty_wts
                    c_out = empty_out
                self._run_chunk_from_prepared(
                    ws,
                    packed,
                    c_xq,
                    c_xsf,
                    c_ids,
                    c_wts,
                    c_out,
                    tmax=c_tmax,
                    active_rows=sum(c_sizes),
                    clamp_value=clamp_value,
                    real_rows=None,
                    force_mode=force_mode,
                    force_n_tile=force_n_tile,
                    use_streamk=use_streamk,
                )

        if output is not None and output.dtype != torch.bfloat16:
            output.copy_(out.to(output.dtype))
            return output
        return out if latent_in.dtype == torch.bfloat16 else out.to(latent_in.dtype)


__all__ = [
    "DEFAULT_DEP_EP_A2A_V2_MAX_EP",
    "DEFAULT_MAX_TOKENS_LARGE_WORLD",
    "DEFAULT_MAX_TOKENS_SMALL_WORLD",
    "GB300_1CTA_MAX_AVG_M",
    "MAX_DISPATCH_ROWS",
    "Ml5EpMoeFused",
    "choose_dep_push_n_tile",
    "default_push_a2a_max_tokens",
    "dep_combine_fused_norm_mxfp8_enabled",
    "dep_combine_mxfp8_enabled",
    "dep_ep_a2a_v2_enabled",
    "dep_ep_a2a_v2_max_ep",
    "dep_prefill_a2a_chunk_size",
    "dep_prefill_a2a_enabled",
    "dep_push_a2a_enabled",
    "plan_prefill_a2a_chunks",
    "publish_step_real_rows",
]
