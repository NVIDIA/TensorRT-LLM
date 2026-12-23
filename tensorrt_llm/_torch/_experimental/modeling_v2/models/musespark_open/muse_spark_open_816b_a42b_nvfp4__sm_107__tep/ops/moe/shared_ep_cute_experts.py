# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The shared-EP expert call on CuteDSL's NVFP4 grouped GEMMs at 128-row tiles (default off).

``MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE=<rows>`` (unset or 0: off): a step of at least ``rows`` rows per group
runs the expert call as two CuteDSL kernels in place of ``fp4_block_scale_moe_prerouted``:

- FC1: ``Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner`` on TRTLLM-gen's gated FC1 weights
  (``trtllm_gen_gated_layout``): the call rows gathered through the placement's ``p2t``, SwiGLU and the NVFP4
  requantization in TRTLLM-gen's arithmetic;
- FC2: ``Sm100BlockScaledContiguousGroupedGemmRunner`` on TRTLLM-gen's n-shuffled FC2 weights, BF16 rows.

The placement writes 128-row tiles (``meta_tile`` 128; its split costs stay at the 32-row call's tile, so the rows each
rank serves do not change). One CTA covers up to 128 rows of an expert and streams each weight tile once for them,
where the 32-row call streams it once per 32 rows. Both kernels use the same K-ordered block-scaled MMA and epilogue
arithmetic as TRTLLM-gen, so every (token, slot) row is bit-identical to the prerouted call's; the finalize reads the
rows through ``e2p`` as before.

On SM 107 (Rubin) the call runs the image's Rubin counterparts of the two kernels (the Blackwell runners refuse SM 107):

- FC1: ``Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner`` in its ``trtllm_gen_gated_layout`` mode;
- FC2: ``Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner`` in its ``store_permuted`` +
  ``trtllm_gen_n_shuffle`` + ``mma_k64`` mode: one BF16 row per permuted row (no token scale, no scatter), accumulated
  with the 64-deep MMA of the SM100-family NVFP4 GEMMs,

both at 128-row M tiles, 128-wide N tiles, one-CTA clusters, no PDL (stream-ordered behind the placement). The same
pair serves the target's prefill CuteDSL experts (``prefill_cutedsl_experts``). The chained form is Blackwell-only.

On SM 100 / 103 both kernels are persistent (one CTA per SM) and launch with PDL (the image's ``TRTLLM_ENABLE_PDL``,
default on).
``prepare`` compiles them outside graph capture (a call over zero tiles).

``MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE_CHAIN=1`` (default off) chains them (``_cute_chain``): FC1 triggers
FC2's launch once all its CTAs run and counts each finished N-tile per 128-row block; FC2 waits per tile for its
block's count instead of for FC1's grid, so FC2 runs on the SMs FC1 leaves during its last tiles. FC1 reads the gate
and output scales in place (no alpha copy before it, so it launches right behind the placement). Same kernels and
arithmetic otherwise (bitwise).

Reading each weight tile once per 128 rows shortens the slowest rank's expert call most at the larger steps; with
EPLB-balanced ranks the call behaves like the mean rank. A row gate of 128 rows per group is the natural setting.

On SM 107 ``CHAIN=1`` selects ``SharedEpCuteExpertsSm107Chain`` (``make``): the same Rubin pair at the same tactics in
the M-tile hand-off mode: FC1 ``mtile_handoff`` + ``early_launch_dependents`` (it releases FC2's launch right after its
own dependency wait and publishes each finished M tile on a ready counter), FC2 ``mtile_handoff`` + ``use_pdl`` (a PDL
dependent that acquires each M tile's counter instead of one grid-dependency wait and resets the counters it consumed,
so the buffer is zero again after every pair). The counters are allocated by ``prepare`` (outside graph capture). Same
kernels, loads, MMAs and stores: bitwise the plain pair's. Its per-expert scales are gathered per layer on the module's
own stream, forked by the caller before the layer's pool branch (``early_alphas``), so nothing runs on the caller's
stream between the placement and FC1. ``MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_KF01C71=1`` (default off; needs CHAIN on
SM 107) runs the tuned pair of ``ops/moe/tuned_pair`` instead (FC1: 256-column N tile, persistent grid capped at 160 CTAs
at <= 128 rows per group, else 184; FC2: dynamic tile scheduler); same arithmetic (bitwise).
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch

READONCE_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE"
CHAIN_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE_CHAIN"
TILE = 128
#: MMA (128, 128), one-CTA clusters, N-major raster
FC1_TACTIC = ((TILE, 128), (1, 1), False)
FC2_TACTIC = ((TILE, 128), (1, 1))
#: SM 107: FC1 (mma_tiler, mma_inst_shape, cluster_shape_mn, raster_along_m, a_path), FC2 the same without a_path
SM107_FC1_TACTIC = ((TILE, 128, 256), (TILE, 128, 128), (1, 1), False, "cpasync")
SM107_FC2_TACTIC = ((TILE, 128, 256), (TILE, 128, 128), (1, 1), False)
EXPERTS = 256
HIDDEN = 4096
KF01C71_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_KF01C71"
#: SM 107 hand-off runner options (FC1 ``mtile_handoff`` needs ``early_launch_dependents``)
SM107_FC1_CHAIN_OPTIONS = {"mtile_handoff": True, "early_launch_dependents": True}
SM107_FC2_CHAIN_OPTIONS = {"mtile_handoff": True, "use_pdl": True}
#: rows per request of a decode step (the K = 7 verify width + 1)
TOKENS_PER_REQUEST = 8
#: buffer rows of per-layer scales (more NVFP4 layers than this share rows round-robin; still stream-ordered)
ALPHA_SLOTS = 128


def min_rows() -> int:
    """The knob's row gate (0: off)."""
    raw = os.environ.get(READONCE_ENV, "").strip()
    return max(int(raw), 0) if raw else 0


def _flag(name: str) -> bool:
    raw = os.environ.get(name, "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


def make(window: int, intermediate: int, call_rows: int, device: torch.device):
    """The expert call for this device and the knobs: ``SharedEpCuteExpertsSm107Chain`` on SM 107 with ``CHAIN=1``,
    else ``SharedEpCuteExperts``."""
    from tensorrt_llm._utils import get_sm_version

    chain = _flag(CHAIN_ENV)
    if _flag(KF01C71_ENV) and not (chain and get_sm_version() == 107):
        raise ValueError(
            f"{KF01C71_ENV}=1 needs {CHAIN_ENV}=1 on SM 107 (the tuned kernels are the hand-off pair)"
        )
    if chain and get_sm_version() == 107:
        return SharedEpCuteExpertsSm107Chain(window, intermediate, call_rows, device)
    return SharedEpCuteExperts(window, intermediate, call_rows, device)


class SharedEpCuteExperts:
    """The expert call over one rank's ``window`` stack rows (shared by every layer: the buffers hold one call)."""

    #: the caller gathers the scales after the placement (``alphas`` on its stream)
    early_alphas = False

    def __init__(
        self,
        window: int,
        intermediate: int,
        call_rows: int,
        device: torch.device,
        chain: Optional[bool] = None,
    ):
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as _cute
        from tensorrt_llm._utils import get_sm_version

        from .ring_buddy_assign import meta_sizes

        self.window = int(window)
        self.intermediate = int(intermediate)
        m = meta_sizes(call_rows, self.window, TILE)["c2b"] * TILE
        if chain is None:
            chain = os.environ.get(CHAIN_ENV, "").strip() == "1"
        self.sm107 = get_sm_version() == 107
        if self.sm107:
            if chain:
                raise ValueError(
                    f"{CHAIN_ENV}=1: the chained expert call is written for SM 100 / 103 only"
                )
            fc1_cls = getattr(
                _cute, "Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner", None
            )
            fc2_cls = getattr(
                _cute, "Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner", None
            )
            if fc1_cls is None or fc2_cls is None:
                raise ValueError(f"{READONCE_ENV} on SM 107 needs the CuTe DSL Rubin MoE runners")
            self.fc1 = fc1_cls(EXPERTS, 1, self.window, 0, TILE, trtllm_gen_gated_layout=True)
            self.fc2 = fc2_cls(
                EXPERTS,
                1,
                self.window,
                0,
                TILE,
                torch.bfloat16,
                store_permuted=True,
                trtllm_gen_n_shuffle=True,
                mma_k64=True,
            )
            # FC2's rows (one per permuted row, sliced per call) and its token-scale operand (unread in this mode)
            self.out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)
            self.unread_scales = torch.zeros((1, 1), dtype=torch.float32, device=device)
        else:
            self.fc1 = _cute.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
                EXPERTS, 1, self.window, 0, TILE, trtllm_gen_gated_layout=True
            )
            self.fc2 = _cute.Sm100BlockScaledContiguousGroupedGemmRunner(
                EXPERTS, 1, self.window, 0, TILE, torch.bfloat16, 16, trtllm_gen_n_shuffle=True
            )
        self.c = torch.empty(m * self.intermediate // 2, dtype=torch.uint8, device=device)
        self.c_sf = torch.empty(m * self.intermediate // 16, dtype=torch.uint8, device=device)
        # FC1's alpha in the gated layout: [gate scales (fc31_alpha) | output scales (fc31_scale_c)]
        self.alpha1 = torch.empty(2 * self.window, dtype=torch.float32, device=device)
        self.global_sf = torch.ones(1, dtype=torch.float32, device=device)
        self.chain = None
        if chain:
            from ._cute_chain.gemms import ChainedGemms

            self.chain = ChainedGemms(self.window, HIDDEN, self.intermediate, device)

    def alphas(self, stack: Dict[str, torch.Tensor]) -> None:
        """FC1's alpha from this layer's stack (stream-ordered; EPLB rewrites the stack rows between steps). The
        chained FC1 reads the two scale vectors in place: nothing to do."""
        if self.chain is not None:
            return
        w = self.window
        torch.cat(
            [stack["fc31_alpha"].reshape(w), stack["fc31_scale_c"].reshape(w)], out=self.alpha1
        )

    def __call__(
        self,
        fp4: torch.Tensor,
        scale: torch.Tensor,
        stack: Dict[str, torch.Tensor],
        meta,
        step_rows: Optional[int] = None,
    ) -> torch.Tensor:
        """``[ctas * 128, HIDDEN]`` BF16 rows (``meta["e2p"]`` indexes them) of the call on ``fp4`` / ``scale``
        (``[rows, HIDDEN / 2]`` E2M1, ``[rows, HIDDEN / 16]`` row-major E4M3), after ``alphas(stack)``."""
        w, inter = self.window, self.intermediate
        rows = fp4.shape[0]
        m = meta["c2b"].numel() * TILE
        fp4x2 = torch.float4_e2m1fn_x2
        a = fp4.view(torch.uint8).reshape(rows, HIDDEN // 2).view(fp4x2)
        a_sf = scale.view(torch.uint8).reshape(-1)[: rows * (HIDDEN // 16)].view(rows, HIDDEN // 16)
        w1 = stack["w3_w1_weight"].view(torch.uint8).reshape(w, 2 * inter, HIDDEN // 2).view(fp4x2)
        w1_sf = stack["w3_w1_weight_scale"].view(torch.uint8).reshape(w, 2 * inter, -1)
        w2 = stack["w2_weight"].view(torch.uint8).reshape(w, HIDDEN, inter // 2).view(fp4x2)
        w2_sf = stack["w2_weight_scale"].view(torch.uint8).reshape(w, HIDDEN, -1)
        if self.sm107:
            p2t = meta["p2t"][:m]
            c, c_sf = self.fc1.forward(
                [
                    a,
                    w1,
                    a_sf,
                    w1_sf,
                    self.alpha1,
                    meta["c2b"],
                    meta["c2m"],
                    p2t,
                    meta["nnc"],
                    self.global_sf,
                    None,
                    None,
                ],
                tactic=SM107_FC1_TACTIC,
            )
            out = self.out[:m]
            self.fc2.forward(
                [
                    c,
                    w2,
                    c_sf,
                    w2_sf,
                    stack["fc2_alpha"].reshape(w),
                    out,
                    meta["c2b"],
                    meta["c2m"],
                    p2t,
                    meta["nnc"],
                    self.unread_scales,
                ],
                tactic=SM107_FC2_TACTIC,
            )
            return out
        if self.chain is not None:
            c = self.c[: m * inter // 2].view(fp4x2).view(m, inter // 2)
            c_sf = self.c_sf[: m * inter // 16]
            self.chain.fc1(
                a,
                w1,
                a_sf,
                w1_sf,
                stack["fc31_alpha"].reshape(w),
                stack["fc31_scale_c"].reshape(w),
                meta["c2b"],
                meta["c2m"],
                meta["p2t"][:m],
                meta["nnc"],
                self.global_sf,
                c,
                c_sf,
            )
            return self.chain.fc2(
                c, w2, c_sf, w2_sf, stack["fc2_alpha"].reshape(w), meta["c2b"], meta["nnc"]
            )
        c, c_sf = self.fc1.forward(
            [
                a,
                w1,
                a_sf,
                w1_sf,
                self.alpha1,
                meta["c2b"],
                meta["c2m"],
                meta["p2t"][:m],
                meta["nnc"],
                self.global_sf,
            ],
            tactic=FC1_TACTIC,
            out=(self.c, self.c_sf),
        )
        return self.fc2.forward(
            [
                c,
                w2,
                c_sf.view(torch.uint8).reshape(-1),
                w2_sf,
                stack["fc2_alpha"].reshape(w),
                meta["c2b"],
                meta["nnc"],
            ],
            tactic=FC2_TACTIC,
        )

    def prepare(self, stack: Dict[str, torch.Tensor], call_rows: int) -> None:
        """Compile both kernels (outside graph capture): one call over zero tiles."""
        dev = self.c.device
        m = TILE
        meta = dict(
            c2b=torch.zeros(1, dtype=torch.int32, device=dev),
            c2m=torch.zeros(1, dtype=torch.int32, device=dev),
            p2t=torch.zeros(m, dtype=torch.int32, device=dev),
            nnc=torch.zeros(1, dtype=torch.int32, device=dev),
        )
        fp4 = torch.zeros((call_rows, HIDDEN // 2), dtype=torch.uint8, device=dev)
        scale = torch.zeros((call_rows, HIDDEN // 16), dtype=torch.uint8, device=dev)
        self.alphas(stack)
        self(fp4, scale, stack, meta)
        torch.cuda.synchronize(dev)


class SharedEpCuteExpertsSm107Chain:
    """SM 107, ``CHAIN=1``: the Rubin pair in the M-tile hand-off mode, or the tuned pair (``KF01C71_ENV``); the
    interface of ``SharedEpCuteExperts`` (one call at a time, shared by every layer)."""

    #: the caller forks ``alphas`` before the layer's pool branch; ``__call__`` joins it before FC1
    early_alphas = True

    def __init__(self, window: int, intermediate: int, call_rows: int, device: torch.device):
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as _cute
        from tensorrt_llm.logger import logger

        from .ring_buddy_assign import meta_sizes

        self.window = int(window)
        self.intermediate = int(intermediate)
        self.device = torch.device(device)
        self._logged_rows = set()
        self.kf = None
        self.counters_buf: Optional[torch.Tensor] = None
        if _flag(KF01C71_ENV):
            from .tuned_pair import launch as _kf

            self.kf = _kf
            logger.info(
                f"[musespark_open] shared_ep READONCE KF01C71 on: FC1 {_kf.FC1_TACTIC} (CTAs {_kf.FC1_CTAS_SMALL} at "
                f"<= 128 rows per group, {_kf.FC1_CTAS_LARGE} above), FC2 {_kf.FC2_TACTIC_NARROW} dynamic scheduler, "
                f"{_kf.SCHED_WORDS} scheduler words before the hand-off counters"
            )
        fc1_cls = getattr(_cute, "Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner", None)
        fc2_cls = getattr(_cute, "Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner", None)
        if fc1_cls is None or fc2_cls is None:
            raise ValueError(f"{READONCE_ENV} on SM 107 needs the CuTe DSL Rubin MoE runners")
        # top_k 1: the placement's p2t holds token (call row) indices, not expanded slots
        self.fc1 = fc1_cls(
            EXPERTS,
            1,
            self.window,
            0,
            TILE,
            trtllm_gen_gated_layout=True,
            **SM107_FC1_CHAIN_OPTIONS,
        )
        self.fc2 = fc2_cls(
            EXPERTS,
            1,
            self.window,
            0,
            TILE,
            torch.bfloat16,
            store_permuted=True,
            trtllm_gen_n_shuffle=True,
            mma_k64=True,
            **SM107_FC2_CHAIN_OPTIONS,
        )
        # the permuted rows of the largest call's tables (m = c2b.numel() * TILE)
        self.max_rows = int(meta_sizes(int(call_rows), self.window, TILE)["c2b"]) * TILE
        self.counters: Optional[torch.Tensor] = None
        # required operands the kernels do not read in these modes
        self.global_sf = torch.ones(1, dtype=torch.float32, device=self.device)
        self.token_scales = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
        self.stream = torch.cuda.Stream(device=self.device)
        # per layer: [fc31_alpha | fc31_scale_c | fc2_alpha]
        self._alpha = torch.zeros(
            (ALPHA_SLOTS, 3 * self.window), dtype=torch.float32, device=self.device
        )
        self._slots: Dict[int, int] = {}
        self._ready: Optional[Tuple[int, int]] = None

    def _slot_of(self, stack: Dict[str, torch.Tensor]) -> int:
        key = id(stack)
        slot = self._slots.get(key)
        if slot is None:
            slot = len(self._slots) % ALPHA_SLOTS
            self._slots[key] = slot
        return slot

    def alphas(self, stack: Dict[str, torch.Tensor]) -> None:
        """This layer's per-expert scales into its buffer row, on this module's stream forked from the current one
        (stream-ordered after everything the caller's stream holds now, EPLB's row copies included)."""
        w = self.window
        slot = self._slot_of(stack)
        buf = self._alpha[slot]
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream):
            parts = [stack[name].reshape(w) for name in ("fc31_alpha", "fc31_scale_c", "fc2_alpha")]
            if all(p.dtype == torch.float32 for p in parts):
                torch.cat(parts, out=buf)
            else:
                for i, p in enumerate(parts):
                    buf[i * w : (i + 1) * w].copy_(p)
        self._ready = (id(stack), slot)

    def _join(self, stack: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """(FC1 alpha [2 * window], FC2 alpha [window]) of ``stack``, the caller's stream joined to their writes."""
        if self._ready is None or self._ready[0] != id(stack):
            self.alphas(stack)
        slot = self._ready[1]
        self._ready = None
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        buf = self._alpha[slot]
        return buf[: 2 * self.window], buf[2 * self.window :]

    def _bind(self, m: int, fc1_n_tile: int) -> None:
        """The hand-off counters (allocated zeroed by an eager call: ``prepare``) and FC2's FC1 tile count."""
        if m % TILE or not 0 < m <= self.max_rows:
            raise ValueError(
                f"shared_ep READONCE chain: {m} permuted rows (tiles of {TILE}, at most {self.max_rows})"
            )
        if self.counters is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "shared_ep READONCE chain: the hand-off counters must be allocated by prepare()"
                )
            tiles = 2 * (self.max_rows // TILE)
            if self.kf is not None:
                # KF01C71: FC2's dynamic tile counter lives SCHED_WORDS words below the hand-off counters
                self.counters_buf = torch.zeros(
                    self.kf.SCHED_WORDS + tiles, dtype=torch.int32, device=self.device
                )
                self.counters = self.counters_buf[self.kf.SCHED_WORDS :]
            else:
                self.counters = torch.zeros(tiles, dtype=torch.int32, device=self.device)
        self.fc1.handoff_counters = self.counters
        self.fc2.handoff_counters = self.counters
        self.fc2.handoff_fc1_n_tiles = -(-2 * self.intermediate // fc1_n_tile)

    def _operands(self, fp4, scale, stack):
        w, inter = self.window, self.intermediate
        rows = fp4.shape[0]
        fp4x2 = torch.float4_e2m1fn_x2
        a = fp4.view(torch.uint8).reshape(rows, HIDDEN // 2).view(fp4x2)
        a_sf = scale.view(torch.uint8).reshape(-1)[: rows * (HIDDEN // 16)].view(rows, HIDDEN // 16)
        w1 = stack["w3_w1_weight"].view(torch.uint8).reshape(w, 2 * inter, HIDDEN // 2).view(fp4x2)
        w1_sf = stack["w3_w1_weight_scale"].view(torch.uint8).reshape(w, 2 * inter, -1)
        w2 = stack["w2_weight"].view(torch.uint8).reshape(w, HIDDEN, inter // 2).view(fp4x2)
        w2_sf = stack["w2_weight_scale"].view(torch.uint8).reshape(w, HIDDEN, -1)
        return a, a_sf, w1, w1_sf, w2, w2_sf

    def __call__(
        self,
        fp4: torch.Tensor,
        scale: torch.Tensor,
        stack: Dict[str, torch.Tensor],
        meta,
        step_rows: Optional[int] = None,
    ) -> torch.Tensor:
        """``[ctas * 128, HIDDEN]`` BF16 rows (``meta["e2p"]`` indexes them) of the call on ``fp4`` / ``scale``
        (``[rows, HIDDEN / 2]`` E2M1, ``[rows, HIDDEN / 16]`` row-major E4M3); ``step_rows``: the step's rows per
        group (static per captured graph; the tuned pair's FC1 CTA cap)."""
        if int(meta.get("tile", TILE)) != TILE:
            raise ValueError(
                f"shared_ep READONCE: tables of {meta.get('tile')}-row tiles, the kernels' M tile is {TILE}"
            )
        a, a_sf, w1, w1_sf, w2, w2_sf = self._operands(fp4, scale, stack)
        c2b, c2m, nnc = meta["c2b"], meta["c2m"], meta["nnc"]
        m = c2b.numel() * TILE
        p2t = meta["p2t"][:m]
        if self.kf is not None:
            kf = self.kf
            ctas = kf.fc1_ctas_for(step_rows)
            if step_rows is not None and int(step_rows) not in self._logged_rows:
                self._logged_rows.add(int(step_rows))
                from tensorrt_llm.logger import logger

                logger.info(
                    f"[musespark_open] shared_ep READONCE KF01C71 rows {int(step_rows)}: fc1_ctas {ctas}"
                )
            alpha1, alpha2 = self._join(stack)
            # FC2 writes ``out`` while FC1 runs, so it is allocated while every FC1 operand is referenced (no alias)
            out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=fp4.device)
            self._bind(m, kf.FC1_TACTIC[0][1])
            h, h_sf = kf._fc1(
                a,
                w1,
                a_sf,
                w1_sf,
                alpha1,
                c2b,
                c2m,
                p2t,
                nnc,
                self.global_sf,
                self.counters,
                w2,
                w2_sf,
                ctas,
            )
            kf._fc2(
                h,
                w2,
                h_sf,
                w2_sf,
                alpha2,
                out,
                c2b,
                c2m,
                p2t,
                nnc,
                self.token_scales,
                self.counters,
                kf.fc1_n_tiles(2 * self.intermediate),
            )
            return out
        alpha1, alpha2 = self._join(stack)
        # FC2 writes ``out`` while FC1 runs, so it is allocated while every FC1 operand is referenced (no alias)
        out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=fp4.device)
        self._bind(m, SM107_FC1_TACTIC[0][1])
        h, h_sf = self.fc1(
            [a, w1, a_sf, w1_sf, alpha1, c2b, c2m, p2t, nnc, self.global_sf, None, None],
            tactic=SM107_FC1_TACTIC,
        )
        self.fc2(
            [h, w2, h_sf, w2_sf, alpha2, out, c2b, c2m, p2t, nnc, self.token_scales],
            tactic=SM107_FC2_TACTIC,
        )
        return out

    def counters_clear(self) -> bool:
        """Whether every hand-off counter (and the tuned pair's scheduler words) is zero (synchronizes; outside
        capture)."""
        buf = self.counters_buf if self.counters_buf is not None else self.counters
        return buf is None or int(buf.abs().sum().item()) == 0

    def prepare(self, stack: Dict[str, torch.Tensor], call_rows: int) -> None:
        """Compile the kernels (outside graph capture) and allocate the hand-off counters: one call over zero tiles
        (with the tuned pair, one per FC1 CTA cap: both run in captured graphs)."""
        dev = self.device
        meta = dict(
            c2b=torch.zeros(1, dtype=torch.int32, device=dev),
            c2m=torch.zeros(1, dtype=torch.int32, device=dev),
            p2t=torch.zeros(TILE, dtype=torch.int32, device=dev),
            nnc=torch.zeros(1, dtype=torch.int32, device=dev),
        )
        fp4 = torch.zeros((call_rows, HIDDEN // 2), dtype=torch.uint8, device=dev)
        scale = torch.zeros((call_rows, HIDDEN // 16), dtype=torch.uint8, device=dev)
        self.alphas(stack)
        self(fp4, scale, stack, meta)
        if self.kf is not None:
            self.alphas(stack)
            self(fp4, scale, stack, meta, step_rows=TOKENS_PER_REQUEST)
        torch.cuda.synchronize(dev)
        if not self.counters_clear():
            raise RuntimeError(
                "shared_ep READONCE chain: hand-off counters not zero after the compile call"
            )
