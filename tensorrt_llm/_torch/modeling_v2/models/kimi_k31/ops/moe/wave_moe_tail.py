# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-kernel MoE tail and publishing routed experts for the helix8 decode steps of up to 8 rows.

``K31WaveMoETail`` serves the MoE tail of a step of up to ``WAVE_MOE_MAX_ROWS`` rows (one request: 6 rows
at draft length 5) with the one-kernel wave tail of ``tensorrt_llm._torch.modules.kimi_k3_moe_tail``
(TP 8, SM103): the routed top-16 sum, both all-reduces, the RMSNorm, the up projection and the
all-gather store in one launch. On those steps the routed experts run as the CuTe DSL W4A8 GEMMs that
write this rank's latent fragment straight into that tail (``k31_w4a8_route`` + ``k31_w4a8_moe_fc12``:
FC1 and FC2 in one launch), and the shared-expert partial is pushed to the tail behind the shared
expert. Larger steps keep the model's own tail (``ops/moe/latent_moe_tail``) and routed experts: there
the wave tail measured slower.
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modules.kimi_k3_moe_tail import latent_moe_tail as _wave_tail_mod
from tensorrt_llm._torch.modules.kimi_k3_moe_tail.routed_output import (
    UnfinalizedRoutedOutput as WaveRoutedOutput,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

#: The largest step, in rows, that the wave tail and the publishing routed experts serve.
WAVE_MOE_MAX_ROWS = 8

_PUBLISHED_TILE = 8
_PUBLISHED_STAGES = 16
#: Row variants whose publishing launch ran once outside capture (so a capture may record it), and the
#: buffers of the publishing experts per device and shape.
_PUBLISHED: dict = {"ready": set(), "buffers": {}}


def _to_wave_routed(routed_partial: object) -> object:
    """The model's unfinalized routed output as the wave tail's type; other inputs pass through."""
    if isinstance(routed_partial, WaveRoutedOutput):
        return routed_partial
    if isinstance(routed_partial, tuple) and len(routed_partial) == 3:
        rows, weights, slots = routed_partial
        return WaveRoutedOutput(rows, weights, slots)
    return routed_partial


class K31WaveMoETail:
    """The wave tail behind the interface the model's MoE tail calls (``KimiK3LatentMoETail`` of
    ``ops/moe/latent_moe_tail``), for the steps of up to ``WAVE_MOE_MAX_ROWS`` rows."""

    def __init__(self, tail: _wave_tail_mod.KimiK3LatentMoETail) -> None:
        self._tail = tail
        self.max_num_tokens = tail.max_num_tokens
        self.hidden_size = tail.hidden_size

    @classmethod
    def get(
        cls,
        mapping: Mapping,
        hidden_size: int,
        latent_size: int,
        rms_eps: float,
        max_num_tokens: Optional[int] = None,
    ) -> Optional[K31WaveMoETail]:
        """Build (or reuse) the tail for ``mapping``, with the publishing form of its wave kernel.

        Returns ``None`` when the one-kernel tail is not built. The ranks take this decision together.
        The model's own tail then serves all steps.
        """
        tail = _wave_tail_mod.KimiK3LatentMoETail.get(
            mapping,
            hidden_size=hidden_size,
            latent_size=latent_size,
            rms_eps=rms_eps,
            max_num_tokens=max_num_tokens,
            published=True,
        )
        built = tail.publish_dest(1) is not None
        logger.info_once(
            f"Kimi K3.1 helix8: one-kernel MoE tail up to {WAVE_MOE_MAX_ROWS} rows (built: {built})",
            key="k31_helix8_wave_moe_tail",
        )
        return cls(tail) if built else None

    def can_run(self, num_tokens: int) -> bool:
        return num_tokens <= WAVE_MOE_MAX_ROWS and self._tail.can_run(num_tokens)

    def pushes_shared_early(self, num_tokens: int) -> bool:
        return False

    def can_reduce_shared_ahead(self, m: int) -> bool:
        return False

    def publish_dest(self, m: int) -> Optional[dict]:
        return self._tail.publish_dest(m)

    def push_shared(self, shared_partial: torch.Tensor) -> None:
        self._tail.push_shared(shared_partial)

    def __call__(
        self,
        routed_partial: object,
        shared_partial: Optional[torch.Tensor],
        rms_weight: torch.Tensor,
        up_weight: torch.Tensor,
        shared_pushed: bool = False,
    ) -> torch.Tensor:
        return self._tail(_to_wave_routed(routed_partial), shared_partial, rms_weight, up_weight)

    def forward_to_mailbox(
        self,
        routed_partial: object,
        shared_partial: Optional[torch.Tensor],
        rms_weight: torch.Tensor,
        up_weight: torch.Tensor,
        shared_pushed: bool = False,
        next_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._tail.forward_to_mailbox(
            _to_wave_routed(routed_partial), shared_partial, rms_weight, up_weight
        )

    def copy_out(self, mailbox: torch.Tensor, m: int) -> torch.Tensor:
        return self._tail.copy_out(mailbox, m)


def published_serves(tail: object, m: int) -> bool:
    """Whether an ``m``-row step runs the publishing routed experts (the shared partial is then pushed
    to the tail behind the shared expert)."""
    if not isinstance(tail, K31WaveMoETail):
        return False
    if not 1 <= m <= WAVE_MOE_MAX_ROWS or tail.publish_dest(m) is None:
        return False
    if torch.cuda.is_current_stream_capturing():
        from tensorrt_llm._torch.moe.kernels.blackwell import k31_w4a8_route

        max_rows = max(k31_w4a8_route.MAX_ROWS, WAVE_MOE_MAX_ROWS)
        return k31_w4a8_route.variant_rows(m, max_rows) in _PUBLISHED["ready"]
    return True


def _published_buffers(device: torch.device, inter: int, hidden: int, tiles: int) -> Optional[dict]:
    """Buffers of the publishing experts on ``device``; ``None`` during a capture before they exist."""
    key = (device.index, inter, hidden, tiles)
    buffers = _PUBLISHED["buffers"].get(key)
    if buffers is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from tensorrt_llm._torch.moe.kernels.blackwell import k31_w4a8_moe_gemm

        rows = tiles * _PUBLISHED_TILE
        y = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        y.view(torch.int32).fill_(-0x80000000)
        buffers = dict(
            h=torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=device),
            h_sf=torch.empty(rows, inter // 32, dtype=torch.uint8, device=device),
            y=y,
            workspace=torch.zeros(
                k31_w4a8_moe_gemm.workspace_bytes(tiles, inter, hidden, _PUBLISHED_TILE),
                dtype=torch.uint8,
                device=device,
            ),
        )
        _PUBLISHED["buffers"][key] = buffers
    return buffers


def published_routed_experts(
    experts: torch.nn.Module,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    tail: K31WaveMoETail,
    gate_cap: float,
    linear_cap: float,
) -> Optional[WaveRoutedOutput]:
    """The publishing routed experts on the MoE front's top-16, or ``None`` where they do not serve the
    step (the caller then runs the model's own routed experts)."""
    m = topk_weights.shape[0]
    if not 1 <= m <= WAVE_MOE_MAX_ROWS:
        return None
    dest = tail.publish_dest(m)
    if dest is None:
        return None
    from tensorrt_llm._torch.moe.kernels.blackwell import k31_w4a8_moe_fc12, k31_w4a8_route

    max_rows = max(k31_w4a8_route.MAX_ROWS, WAVE_MOE_MAX_ROWS)
    variant = k31_w4a8_route.variant_rows(m, max_rows)
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and variant not in _PUBLISHED["ready"]:
        return None
    inter = experts.w3_w1_weight.shape[1] // 2
    hidden = 2 * experts.w3_w1_weight.shape[2]
    local_num = experts.expert_size_per_partition
    buffers = _published_buffers(
        x_fp8.device, inter, hidden, k31_w4a8_route.buffer_tiles(max_rows, local_num)
    )
    if buffers is None:
        return None
    e2p, p2t, t2e, t2l, num_tiles = k31_w4a8_route.route_tables(
        topk_ids, experts.slot_start, local_num, max_rows
    )
    k31_w4a8_moe_fc12.run_w4a8_moe_fc12(
        experts.w3_w1_weight, experts.w3_w1_weight_scale, experts.w2_weight, experts.w2_weight_scale,
        x_fp8, x_sf.view(m, -1), buffers["h"], buffers["h_sf"], buffers["y"],
        t2e, t2l, p2t, num_tiles, buffers["workspace"],
        publish=dict(dest, e2p=e2p, weights=topk_weights, rows=m),
        n_tile=_PUBLISHED_TILE, max_tiles=t2e.shape[0], gate_cap=gate_cap, linear_cap=linear_cap,
        max_stages=_PUBLISHED_STAGES,
    )  # fmt: skip
    _PUBLISHED["ready"].add(variant)
    logger.info_once(
        f"Kimi K3.1 helix8: publishing routed experts at {m} rows{' (captured)' if capturing else ''}",
        key=f"k31_helix8_published_{m}_{capturing}",
    )
    return WaveRoutedOutput(buffers["y"], topk_weights, e2p.view(m, -1), published=True)
