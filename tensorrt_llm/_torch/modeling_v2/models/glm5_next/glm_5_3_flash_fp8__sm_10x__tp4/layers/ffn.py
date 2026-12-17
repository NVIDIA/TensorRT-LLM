# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FFN side: the three leading dense MLPs and the 288-expert MoE (top-8 plus one shared
expert), block-FP8 throughout. The dense and shared MLPs split their intermediate
over four ranks. Each rank holds a quarter of each routed expert or 72 whole experts.

Every projection is a 128 x 128 block-FP8 weight with FP32 block scales read as the
checkpoint stores them (``weight_scale_inv``, a dequantization multiplier), and every input
of it is the 1 x 128 block-FP8 quantization of its rows: ``fp8_quantize_1x128`` then
``fp8_blockwise_gemm``. The SwiGLU is clamped: ``min(gate, 10)`` and ``clamp(up, +-10)``.

Layouts. A gated MLP (the dense layers and the shared expert) keeps its gate and up rows
stacked ``[gate; up]`` (the activation reads ``[gate | up]``). The routed experts are
``[E, 2I, H]`` with ``[up; gate]`` rows and ``[E, H, I]`` down weights, the plain layout the
TRTLLM-gen FP8 block-scale runner, ``decode_moe`` and ``prefill_moe`` all read; the decode
kernel also takes the shared expert in that layout, so the shared expert is kept in both.

EP4 uses the grouped runner with a local expert window for every step. TP4 takes
one of four paths by row count:

* up to four rows, or with MTP rejection sampling seven (eight without ``decode_moe_engine``):
  ``decode_moe``, routing, the routed experts and the shared expert in persistent launches of
  up to four rows on the BF16 rows.
* up to 128 rows: ``decode_moe_engine``, the same in one persistent launch on tcgen05 tensor
  cores whose experts run on only the rows that select them, from the rows' 1 x 128 FP8
  quantization.
* more rows in a generation step: the router GEMM, the TRTLLM-gen runner (routing in the
  kernel) and the shared expert's two GEMMs, summed after the two branches join.
* sequence-parallel prefill: each rank routes the rows it owns (``prefill_routes``), and
  ``prefill_experts`` runs on the rows and routes the caller quantized and gathered; the caller
  combines them with the shared expert's output as the addend in its reduce-scatter. Under
  expert parallelism, and in the autotuner's warmup, the caller gathers the router logits
  instead (``prefill_partial``).

The caller reduces the routed and shared partials once over the TP group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm._torch.autotuner import AutoTuner

from ..checkpoint import BLOCK, Checkpoint, cols, rows, share
from ..dims import Dims
from ..ops.activation.silu_and_mul import silu_and_mul
from ..ops.gemm.dsv3_router_gemm import dsv3_router_gemm
from ..ops.gemm.fp8_blockwise_gemm import fp8_blockwise_gemm
from ..ops.moe.decode_moe import MAX_ROWS as DECODE_MOE_ROWS
from ..ops.moe.decode_moe import decode_moe
from ..ops.moe.decode_moe_engine import MAX_ROWS as DECODE_MOE_ENGINE_ROWS
from ..ops.moe.decode_moe_engine import decode_moe_engine
from ..ops.moe.fp8_block_scale_moe_runner import ROUTING_DEEPSEEK_V3, fp8_block_scale_moe_runner
from ..ops.moe.prefill_moe import PrefillMoeWorkspace, prefill_experts, prefill_moe, route_rows
from ..ops.quantization.fp8_quantize_1x128 import fp8_quantize_1x128
from .streams import AuxStream

# Above this many rows the routed experts leave too little capacity to overlap
# the shared expert. Verification counts every row of the draft window.
_OVERLAP_MAX_ROWS = 256


@dataclass
class GatedWeights:
    """One TP-split gated MLP (a dense layer, or the shared expert)."""

    gate_up: torch.Tensor  # [2 * I_local, H] e4m3, rows [gate; up]
    gate_up_scale: torch.Tensor  # [2 * I_local / 128, H / 128] fp32
    down: torch.Tensor  # [H, I_local] e4m3
    down_scale: torch.Tensor  # [H / 128, I_local / 128] fp32


@dataclass
class DenseMlpWeights:
    mlp: GatedWeights


@dataclass
class MoeWeights:
    router: torch.Tensor  # [E, H] bf16
    bias: torch.Tensor  # [E] fp32, e_score_correction_bias
    w31: torch.Tensor  # [E, 2 * I_local, H] e4m3, rows [up; gate]
    s31: torch.Tensor  # [E, 2 * I_local / 128, H / 128] fp32
    w2: torch.Tensor  # [E, H, I_local] e4m3
    s2: torch.Tensor  # [E, H / 128, I_local / 128] fp32
    shared: GatedWeights
    #: The shared expert in the routed experts' layout, decode_moe's ninth slot:
    #: (w31 [2 * I_local, H] [up; gate], s31, w2 [H, I_local], s2).
    shared_decode: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _load_gated(ck: Checkpoint, prefix: str, intermediate: int, dims: Dims) -> GatedWeights:
    """``prefix``'s gate / up / down projections at this rank's intermediate share: gate and up
    rows, down columns, and the matching 128-blocks of their scales."""
    start, end = share(intermediate, dims.tp_size, dims.tp_rank)
    sb, se = start // BLOCK, end // BLOCK
    gate = ck.read(f"{prefix}gate_proj.weight", cut=rows(start, end))
    gate_s = ck.read(f"{prefix}gate_proj.weight_scale_inv", cut=rows(sb, se), dtype=torch.float32)
    up = ck.read(f"{prefix}up_proj.weight", cut=rows(start, end))
    up_s = ck.read(f"{prefix}up_proj.weight_scale_inv", cut=rows(sb, se), dtype=torch.float32)
    down = ck.read(f"{prefix}down_proj.weight", cut=cols(start, end))
    down_s = ck.read(f"{prefix}down_proj.weight_scale_inv", cut=cols(sb, se), dtype=torch.float32)
    for t in (gate, up, down):
        assert t.dtype == torch.float8_e4m3fn, (
            f"{prefix}: expected block-FP8 weights, got {t.dtype}"
        )
    return GatedWeights(
        gate_up=torch.cat([gate, up]).contiguous(),
        gate_up_scale=torch.cat([gate_s, up_s]).contiguous(),
        down=down,
        down_scale=down_s,
    )


def load_dense_mlp(ck: Checkpoint, dims: Dims, layer: int) -> DenseMlpWeights:
    return DenseMlpWeights(
        _load_gated(ck, f"{dims.layer_prefix(layer)}mlp.", dims.intermediate, dims)
    )


def load_moe(ck: Checkpoint, dims: Dims, layer: int) -> MoeWeights:
    prefix = f"{dims.layer_prefix(layer)}mlp."
    expert_ids = dims.expert_ids
    num_experts, hidden = len(expert_ids), dims.hidden
    inter = dims.moe_intermediate_local
    start = dims.tp_rank * inter if dims.moe_ep_size == 1 else 0
    end = start + inter
    sb, se = start // BLOCK, end // BLOCK
    device = ck.device
    w31 = torch.empty((num_experts, 2 * inter, hidden), dtype=torch.float8_e4m3fn, device=device)
    s31 = torch.empty(
        (num_experts, 2 * inter // BLOCK, hidden // BLOCK), dtype=torch.float32, device=device
    )
    w2 = torch.empty((num_experts, hidden, inter), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.empty(
        (num_experts, hidden // BLOCK, inter // BLOCK), dtype=torch.float32, device=device
    )
    half = inter // BLOCK
    for e, expert_id in enumerate(expert_ids):
        ep = f"{prefix}experts.{expert_id}."
        w31[e, :inter] = ck.read(f"{ep}up_proj.weight", cut=rows(start, end))
        w31[e, inter:] = ck.read(f"{ep}gate_proj.weight", cut=rows(start, end))
        s31[e, :half] = ck.read(f"{ep}up_proj.weight_scale_inv", cut=rows(sb, se))
        s31[e, half:] = ck.read(f"{ep}gate_proj.weight_scale_inv", cut=rows(sb, se))
        w2[e] = ck.read(f"{ep}down_proj.weight", cut=cols(start, end))
        s2[e] = ck.read(f"{ep}down_proj.weight_scale_inv", cut=cols(sb, se))
    shared = _load_gated(ck, f"{prefix}shared_experts.", dims.moe_intermediate, dims)
    gate, up = shared.gate_up.chunk(2, dim=0)
    gate_s, up_s = shared.gate_up_scale.chunk(2, dim=0)
    return MoeWeights(
        router=ck.read(f"{prefix}gate.weight", dtype=torch.bfloat16),
        bias=ck.read(f"{prefix}gate.e_score_correction_bias", dtype=torch.float32),
        w31=w31,
        s31=s31,
        w2=w2,
        s2=s2,
        shared=shared,
        shared_decode=(
            torch.cat([up, gate]).contiguous(),
            torch.cat([up_s, gate_s]).contiguous(),
            shared.down,
            shared.down_scale,
        ),
    )


def _gated_from_fp8(
    w: GatedWeights, x_fp8: torch.Tensor, x_scale: torch.Tensor, limit: float
) -> torch.Tensor:
    """A gated MLP's partial on rows already quantized 1 x 128 (``x_scale`` K-block-major):
    gate_up, clamped SwiGLU, the activation's own 1 x 128 quantization, down."""
    h = fp8_blockwise_gemm(x_fp8, w.gate_up, x_scale, w.gate_up_scale)
    act = silu_and_mul(h, swiglu_limit=limit)
    a_fp8, a_scale = fp8_quantize_1x128(act)
    return fp8_blockwise_gemm(a_fp8, w.down, a_scale, w.down_scale)


class DenseMlp:
    def __init__(self, w: DenseMlpWeights, dims: Dims, layer_idx: int) -> None:
        self.w = w.mlp
        self.limit = dims.swiglu_limit
        self.hidden = dims.hidden
        self.layer_idx = layer_idx

    def partial(self, x: torch.Tensor, unreduced: bool = False) -> torch.Tensor:
        """This rank's BF16 partial (``unreduced`` is MoeLayer.partial's; a dense layer's partial is the same
        either way)."""
        flat = x.reshape(-1, self.hidden)
        x_fp8, x_scale = fp8_quantize_1x128(flat)
        return _gated_from_fp8(self.w, x_fp8, x_scale, self.limit).view_as(x)

    def partial_from_fp8(self, x_fp8: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        return _gated_from_fp8(self.w, x_fp8, x_scale, self.limit)


class MoeLayer:
    def __init__(
        self,
        w: MoeWeights,
        dims: Dims,
        layer_idx: int,
        aux: AuxStream,
        *,
        engine_workspace: Optional[torch.Tensor],
        use_rejection_sampling: bool = False,
    ) -> None:
        self.expert_ids = dims.expert_ids
        self._expert_parallel = len(self.expert_ids) != dims.num_experts
        # decode_moe_engine's scratch, one for every MoE layer of the model (its calls run in
        # stream order); None under expert parallelism, which does not run it. Without it, steps
        # past decode_moe's rows run on the TRTLLM-gen runner.
        self.engine_workspace = engine_workspace
        # Rows for decode_moe (BF16 rows, the most accurate path): one launch of four, or two with
        # rejection sampling, except that eight rows take one engine launch when it exists.
        self._decode_rows = DECODE_MOE_ROWS
        if use_rejection_sampling:
            self._decode_rows = 2 * DECODE_MOE_ROWS
            if engine_workspace is not None:
                self._decode_rows -= 1
        self.aux = aux
        self.w = w
        self.hidden = dims.hidden
        self.limit = dims.swiglu_limit
        self.scaling = dims.routed_scaling
        self.num_experts = dims.num_experts
        self.top_k = dims.top_k
        self.inter_local = dims.moe_intermediate_local
        self.tune_max_num_tokens = dims.max_num_tokens
        self.layer_idx = layer_idx

    def router_logits(self, x: torch.Tensor) -> torch.Tensor:
        """FP32 ``[rows, E]`` router logits: the BF16 router GEMM with FP32 output."""
        return dsv3_router_gemm(x, self.w.router.t(), None, torch.float32)

    def partial(self, x: torch.Tensor, unreduced: bool = False) -> torch.Tensor:
        """Routed experts plus the shared expert, this rank's partial, for a generation step.

        With ``unreduced``, a step on ``decode_moe_engine`` returns the partial before its last sum: the experts'
        FP32 ``[rows, 9, hidden]`` slots, a view of the engine's workspace that the next MoE call overwrites,
        which ``mhc_ar_boundary`` takes as its partial (and sums in the engine's order). Other steps return the
        BF16 partial either way."""
        w = self.w
        flat = x.reshape(-1, self.hidden)
        rows = flat.shape[0]
        # The persistent decode kernels assume 288 experts of local width 512.
        engine = (
            not self._expert_parallel
            and self._decode_rows < rows <= DECODE_MOE_ENGINE_ROWS
            and self.engine_workspace is not None
        )
        logits = self.router_logits(flat)
        if not self._expert_parallel and (rows <= self._decode_rows or engine):
            operands = (
                flat.contiguous(),
                logits,
                w.bias,
                self.scaling,
                self.limit,
                w.w31,
                w.s31,
                w.w2,
                w.s2,
                *w.shared_decode,
            )
            if rows <= self._decode_rows:
                return decode_moe(*operands).view_as(x)
            out = decode_moe_engine(*operands, self.engine_workspace, combine=not unreduced)
            return out if unreduced else out.view_as(x)
        x_fp8, x_scale = fp8_quantize_1x128(flat)
        if rows <= _OVERLAP_MAX_ROWS:
            routed, shared = self.aux.fork_join(
                lambda: self._runner(logits, x_fp8, x_scale),
                lambda: _gated_from_fp8(w.shared, x_fp8, x_scale, self.limit),
            )
        else:
            routed = self._runner(logits, x_fp8, x_scale)
            shared = _gated_from_fp8(w.shared, x_fp8, x_scale, self.limit)
        return (routed + shared).view_as(x)

    def precompile_decode_engine(self) -> None:
        """Compile ``decode_moe_engine`` (one kernel serves every row count) with one call on zero
        rows, before any CUDA graph capture; nothing to do without its workspace."""
        if self._expert_parallel or self.engine_workspace is None:
            return
        w = self.w
        rows = self._decode_rows + 1
        x = torch.zeros(rows, self.hidden, dtype=torch.bfloat16, device=w.w31.device)
        logits = torch.zeros(rows, self.num_experts, dtype=torch.float32, device=w.w31.device)
        decode_moe_engine(
            x,
            logits,
            w.bias,
            self.scaling,
            self.limit,
            w.w31,
            w.s31,
            w.w2,
            w.s2,
            *w.shared_decode,
            self.engine_workspace,
        )

    def _runner(
        self, logits: torch.Tensor, x_fp8: torch.Tensor, x_scale: torch.Tensor
    ) -> torch.Tensor:
        """The routed experts of rows quantized 1 x 128 on the TRTLLM-gen runner (routing in
        the kernel), this rank's partial."""
        w = self.w
        return fp8_block_scale_moe_runner(
            logits,
            w.bias,
            x_fp8,
            x_scale,
            w.w31,
            w.s31,
            w.w2,
            w.s2,
            self.num_experts,
            self.top_k,
            0,  # no shared expert fused into the routed weights
            1,  # n_group
            1,  # topk_group
            self.inter_local,
            self.expert_ids.start,
            len(self.expert_ids),
            self.scaling,
            ROUTING_DEEPSEEK_V3,
            gemm1_clamp_limit=self.limit,
            tune_max_num_tokens=self.tune_max_num_tokens,
        )

    def routes_before_gather(self) -> bool:
        """Whether a sequence-parallel prefill step routes each row on the rank that owns it and
        gathers the routes (``prefill_routes``, ``prefill_experts_routed``) rather than the router
        logits (``prefill_partial``). Expert parallelism runs the TRTLLM-gen runner on the logits,
        and the autotuner's warmup tunes it on them. The answer is the same on every rank."""
        return not self._expert_parallel and not AutoTuner.get().is_tuning_mode

    def prefill_routes(
        self, x: torch.Tensor, live: Optional[torch.Tensor], first_row: int
    ) -> torch.Tensor:
        """This rank's rows ``x`` (step rows ``first_row`` on) routed: ``route_rows`` on the
        router logits. Rows at or past the device count ``live`` get no experts."""
        return route_rows(self.router_logits(x), self.w.bias, self.scaling, live, first_row)

    def prefill_experts_routed(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        routes: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Every row of a sequence-parallel prefill step, from the gathered quantized rows and
        routes, before the combine: ``prefill_experts``' ``(y, dest, wts)`` and the shared expert's
        output, the combine's addend."""
        w = self.w
        shared = _gated_from_fp8(w.shared, x_fp8, x_scale, self.limit)
        y, dest, wts = prefill_experts(
            x_fp8, x_scale, routes, self.limit, w.w31, w.s31, w.w2, w.s2, workspace
        )
        return y, dest, wts, shared

    def prefill_partial(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        logits: torch.Tensor,
        workspace: PrefillMoeWorkspace,
    ) -> torch.Tensor:
        """Every row of a sequence-parallel prefill step, from the gathered quantized rows and
        router logits: the routed experts with the shared expert's output as the addend."""
        w = self.w
        if self._expert_parallel:
            routed = self._runner(logits, x_fp8, x_scale)
            return routed + _gated_from_fp8(w.shared, x_fp8, x_scale, self.limit)
        if AutoTuner.get().is_tuning_mode:
            # The engine's small generation warmup fits decode_moe and does not reach
            # the TRTLLM-gen runner used by larger batches.
            # One call here tunes the runner for every row bucket up to the step token budget.
            self._runner(logits, x_fp8, x_scale)
        shared = _gated_from_fp8(w.shared, x_fp8, x_scale, self.limit)
        return prefill_moe(
            x_fp8,
            x_scale,
            logits,
            w.bias,
            self.scaling,
            self.limit,
            w.w31,
            w.s31,
            w.w2,
            w.s2,
            shared,
            workspace,
        )
