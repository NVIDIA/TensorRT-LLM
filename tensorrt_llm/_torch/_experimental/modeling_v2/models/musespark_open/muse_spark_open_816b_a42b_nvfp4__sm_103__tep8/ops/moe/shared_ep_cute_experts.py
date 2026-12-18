# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

Both kernels are persistent (one CTA per SM) and launch with PDL (the image's ``TRTLLM_ENABLE_PDL``, default on).
``prepare`` compiles them outside graph capture (a call over zero tiles).

``MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE_CHAIN=1`` (default off) chains them (``_cute_chain``): FC1 triggers
FC2's launch once all its CTAs run and counts each finished N-tile per 128-row block; FC2 waits per tile for its
block's count instead of for FC1's grid, so FC2 runs on the SMs FC1 leaves during its last tiles. FC1 reads the gate
and output scales in place (no alpha copy before it, so it launches right behind the placement). Same kernels and
arithmetic otherwise (bitwise).

EP32 (DP4, real routing, every rank's call emulated on one node, chained, us, today -> this, slowest rank /
mean rank): b8 37.9-43.0 -> 33.6-34.9 / 28.0-30.9 -> 28.4-31.1, b16 44.4-49.0 -> 38.7-39.7 / 34.6-35.0 -> 34.3-34.9,
b24 68.6-72.7 -> 45.7-47.4 / 37.9-38.2 -> 34.2-35.1, b31 62.5-65.5 -> 45.7-48.2 / 46.4 -> 39.4-41.5. In model
(EPLB-balanced ranks) the call behaves like the mean rank: b24 / b31 steps -1.3 / -1.9%. Row gate: 128
(b16 at 8 rows per request) unless an A/B at the smaller steps says otherwise.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch

READONCE_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE"
CHAIN_ENV = "MUSESPARK_OPEN_TEP8_SHARED_EP_EXPERT_READONCE_CHAIN"
TILE = 128
#: MMA (128, 128), one-CTA clusters, N-major raster (EP32 op bench, b8..b31: the best or within 1 us of it)
FC1_TACTIC = ((TILE, 128), (1, 1), False)
FC2_TACTIC = ((TILE, 128), (1, 1))
EXPERTS = 256
HIDDEN = 4096


def min_rows() -> int:
    """The knob's row gate (0: off)."""
    raw = os.environ.get(READONCE_ENV, "").strip()
    return max(int(raw), 0) if raw else 0


class SharedEpCuteExperts:
    """The expert call over one rank's ``window`` stack rows (shared by every layer: the buffers hold one call)."""

    def __init__(
        self,
        window: int,
        intermediate: int,
        call_rows: int,
        device: torch.device,
        chain: Optional[bool] = None,
    ):
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as _cute

        from .ring_buddy_assign import meta_sizes

        self.window = int(window)
        self.intermediate = int(intermediate)
        self.fc1 = _cute.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
            EXPERTS, 1, self.window, 0, TILE, trtllm_gen_gated_layout=True
        )
        self.fc2 = _cute.Sm100BlockScaledContiguousGroupedGemmRunner(
            EXPERTS, 1, self.window, 0, TILE, torch.bfloat16, 16, trtllm_gen_n_shuffle=True
        )
        m = meta_sizes(call_rows, self.window, TILE)["c2b"] * TILE
        self.c = torch.empty(m * self.intermediate // 2, dtype=torch.uint8, device=device)
        self.c_sf = torch.empty(m * self.intermediate // 16, dtype=torch.uint8, device=device)
        # FC1's alpha in the gated layout: [gate scales (fc31_alpha) | output scales (fc31_scale_c)]
        self.alpha1 = torch.empty(2 * self.window, dtype=torch.float32, device=device)
        self.global_sf = torch.ones(1, dtype=torch.float32, device=device)
        if chain is None:
            chain = os.environ.get(CHAIN_ENV, "").strip() == "1"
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
        self, fp4: torch.Tensor, scale: torch.Tensor, stack: Dict[str, torch.Tensor], meta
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
