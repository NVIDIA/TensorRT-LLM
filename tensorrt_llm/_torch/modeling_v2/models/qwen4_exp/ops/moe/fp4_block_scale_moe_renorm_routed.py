# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 MoE layer entered with router logits: the trtllm-gen runner's own
Renormalize routing (top-k over the raw logits, softmax over those k) + grouped
FC1 GEMM + SwiGLU + NVFP4 requantization + grouped FC2 GEMM + routing-weighted
combine, in one trtllm-gen call.

It runs over an expert window (`local_expert_offset`, `local_num_experts`; the whole routing
space by default) at the intermediate width a rank holds: the window of a tep4 / dep4 / tep2 /
dep2 / dep8 rank, every expert at a tp4 or tp2 rank's padded slice, every expert at tp1. A decode
call over a whole layer of a pinned geometry runs its pinned tactic (`DECODE_TACTICS` for the
512-expert layer at I 640, `QWEN4_DECODE_TACTICS` for the 256-expert layer at I 512), every
other call the AutoTuner's."""

from __future__ import annotations

from functools import cache

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (  # noqa: E501
    fp4_block_scale_moe_runner as _pre_routed,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.renorm_moe_routing_op import (
    renorm_moe_routing_op as _renorm,
)
from tensorrt_llm._torch.utils import last_positive_power_of_2
from tensorrt_llm.logger import logger

#: `RoutingMethodType::Renormalize`: NoOp preprocess, top-k, softmax over the k.
ROUTING_RENORMALIZE = 1
#: `act_type` SwiGlu.
ACT_SWIGLU = 0

#: The (num_experts, top_k) pairs this entry certifies. The Renormalize routing
#: policy dispatches on a compiled tier list, and a pair outside every tier is a
#: logged error with no exception and **no routing launch** -- the GEMMs then
#: read stale routing buffers. So the guard admits what was measured, not what
#: the tier list might also cover.
CERTIFIED_PAIRS = frozenset({(512, 10), (256, 8)})

#: The geometry `DECODE_TACTICS` was measured on: (num_experts, top_k, hidden, intermediate).
DECODE_TACTICS_GEOMETRY = (512, 10, 2560, 640)

#: trtllm-gen tactic `(tileN, FC1 x FC2 config index)` per nearest power-of-two bucket
#: (geometric midpoint) for the decode row counts, at `DECODE_TACTICS_GEOMETRY`.
#: Each is the fastest valid tactic of its bucket on GB300 over a 48-layer chain of distinct
#: expert stacks (HBM-cold weights, as a decode step streams them), with router logits whose
#: distinct experts per layer match serving's routing skew, in one CUDA graph with PDL. The
#: tactics compared per bucket (the fastest few, the runner's default, the AutoTuner's picks)
#: all gave bitwise the same output, so the choice moves time only; the entry's test holds
#: each pinned tactic bitwise to the AutoTuner path.
#:
#: A call outside AutoTuner tuning mode whose bucket is listed runs its tactic directly; any
#: other call goes through `torch.ops.trtllm.fp4_block_scale_moe_runner` (the AutoTuner), so
#: the larger buckets are still profiled at warmup. The config index addresses the runner's
#: compiled cubin list: a tactic the runner does not list as valid is not run; its bucket goes
#: through the AutoTuner instead, with one warning.
DECODE_TACTICS: dict[int, tuple[int, int]] = {
    1: (8, 55),
    2: (8, 53),
    4: (8, 44),
    8: (8, 0),
    16: (8, 44),
    32: (8, 44),
    64: (16, 38),
    128: (16, 36),
    256: (32, 32),
    512: (32, 32),
    1024: (64, 5),
}


#: Qwen4-35B-A3B's whole layer (256 experts, top-8, H 2048, I 512, a tp1 rank): the buckets where
#: the AutoTuner's warm-L2 pick is slower than the fastest valid tactic over a 40-layer HBM-cold
#: chain in one CUDA graph on GB300 (us a layer, AutoTuner -> pinned): 64 rows 34.76 -> 33.55,
#: 128 rows 43.37 -> 39.58, 256 rows 53.25 -> 47.90, 512 rows 57.91 -> 56.32. Every tactic of a
#: bucket gave bitwise the same output. The other buckets keep the AutoTuner's pick, which was
#: within 0.1 % of the fastest.
QWEN4_DECODE_TACTICS_GEOMETRY = (256, 8, 2048, 512)
QWEN4_DECODE_TACTICS: dict[int, tuple[int, int]] = {
    64: (16, 32),
    128: (32, 36),
    256: (32, 48),
    512: (64, 6),
}

#: Pinned tactics by geometry `(num_experts, top_k, hidden, intermediate)`.
_TACTIC_TABLES: dict[tuple[int, int, int, int], dict[int, tuple[int, int]]] = {
    DECODE_TACTICS_GEOMETRY: DECODE_TACTICS,
    QWEN4_DECODE_TACTICS_GEOMETRY: QWEN4_DECODE_TACTICS,
}


@cache
def _runner():
    """The SwiGlu trtllm-gen runner object the AutoTuner path also uses (one per act type;
    the other constructor arguments only shape the AutoTuner's tuning config)."""
    num_experts, top_k, _, intermediate = DECODE_TACTICS_GEOMETRY
    return FP4BlockScaleMoERunner(
        num_experts=num_experts,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=intermediate,
        local_expert_offset=0,
        local_num_experts=num_experts,
        routed_scaling_factor=None,
        routing_method_type=ROUTING_RENORMALIZE,
        do_finalize=True,
        act_type=ACT_SWIGLU,
    ).get_runner()


def _tactic_bucket(num_tokens: int) -> int:
    """Map `num_tokens` to the nearest power-of-two bucket by geometric midpoint."""
    if num_tokens <= 1:
        return 1
    lo = last_positive_power_of_2(num_tokens)
    hi = lo * 2
    return hi if num_tokens * num_tokens >= lo * hi else lo


@cache
def _checked_tactic(
    geometry: tuple[int, int, int, int], bucket: int, num_tokens: int
) -> tuple[int, int] | None:
    """Return the pinned tactic of `geometry` at `bucket` if valid for `num_tokens` rows.

    Return None to use the AutoTuner path, and log one warning per `(geometry, bucket,
    num_tokens)` when the runner does not list the tactic as valid."""
    tactic = _TACTIC_TABLES[geometry][bucket]
    num_experts, top_k, hidden, intermediate = geometry
    valid = _runner().get_valid_configs(top_k, hidden, intermediate, num_experts, num_tokens)
    if list(tactic) not in [list(t) for t in valid]:
        logger.warning(
            f"pinned tactic {tactic} for bucket {bucket} ({num_tokens} rows) at {geometry} is "
            "not a valid config of this build's trtllm-gen FP4 MoE runner; using the AutoTuner "
            "for this row count. Re-measure the pinned tactics."
        )
        return None
    return tactic


def _pinned_tactic(
    num_tokens: int, num_experts: int, top_k: int, hidden: int, intermediate: int
) -> tuple[int, int] | None:
    """Return the pinned tactic for this call, or None for the AutoTuner path."""
    if num_tokens < 1:
        return None
    geometry = (num_experts, top_k, hidden, intermediate)
    table = _TACTIC_TABLES.get(geometry)
    if table is None:
        return None
    bucket = _tactic_bucket(num_tokens)
    if bucket not in table or AutoTuner.get().is_tuning_mode:
        return None
    return _checked_tactic(geometry, bucket, num_tokens)


def run_renorm_moe(
    routing_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    output1_scale_scalar: torch.Tensor,
    output1_scale_gate_scalar: torch.Tensor,
    output2_scale_scalar: torch.Tensor,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    do_finalize: bool,
    local_expert_offset: int = 0,
    local_num_experts: int | None = None,
) -> list[torch.Tensor]:
    """One logits-routed trtllm-gen FP4 MoE call (Renormalize, SwiGlu) over the expert window
    `[local_expert_offset, local_expert_offset + local_num_experts)` (all experts when
    `local_num_experts` is None): `[out]` with `do_finalize`, else `[rows, topk_weights,
    topk_rows]`. A `DECODE_TACTICS` bucket of the whole layer runs its pinned tactic; any other
    call is the AutoTuner's."""
    if local_num_experts is None:
        local_num_experts = num_experts
    whole = local_expert_offset == 0 and local_num_experts == num_experts
    tactic = (
        _pinned_tactic(
            hidden_states.shape[0],
            num_experts,
            top_k,
            hidden_states.shape[1] * 2,
            intermediate_size,
        )
        if whole
        else None
    )
    if tactic is None:
        return _pre_routed(
            routing_logits,
            None,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            None,
            None,
            None,
            None,
            gemm2_weights,
            gemm2_weights_scale,
            None,
            output1_scale_scalar,
            output1_scale_gate_scalar,
            output2_scale_scalar,
            num_experts,
            top_k,
            None,
            None,
            intermediate_size,
            local_expert_offset,
            local_num_experts,
            None,
            ROUTING_RENORMALIZE,
            do_finalize,
            ACT_SWIGLU,
        )
    return _runner().run_moe(
        routing_logits,
        None,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        None,
        None,
        None,
        None,
        gemm2_weights,
        gemm2_weights_scale,
        None,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts,
        top_k,
        None,
        None,
        intermediate_size,
        0,
        num_experts,
        None,
        ROUTING_RENORMALIZE,
        do_finalize,
        list(tactic),
        None,
        None,
        None,
    )


def _ckpt(tokens: int, dist: str = "randn") -> dict:
    """qwen4_exp's routed geometry: 512 experts, top-10, H 2560 / I 640."""
    return dict(
        tokens=tokens,
        hidden=2560,
        intermediate=640,
        num_experts=512,
        top_k=10,
        logits_dtype=torch.bfloat16,
        dist=dist,
    )


def _layer(tokens: int, off: int, local: int, inter: int = 640) -> dict:
    """qwen4_exp's routed geometry (512 experts, top-10, H 2560, bf16 logits) at one rank's
    window `[off, off + local)` and intermediate width `inter`."""
    return dict(
        tokens=tokens,
        hidden=2560,
        intermediate=inter,
        num_experts=512,
        top_k=10,
        local_expert_offset=off,
        local_num_experts=local,
        logits_dtype=torch.bfloat16,
        dist="randn",
    )


class Fp4BlockScaleMoeRenormRouted(OpWrapper):
    """One NVFP4 MoE layer whose routing happens inside the call, over an expert window.

    `routing_logits` is the router GEMM's `[T, num_experts]` output over the whole routing
    space. Per token the kernel picks the `top_k` largest logits (ties to the LOWER expert
    index) and weights them by an fp32 softmax over just those `top_k`, rounded to bf16;
    slots routed outside `[local_expert_offset, local_expert_offset + local_num_experts)` add
    nothing. The same function as `ops/moe/renorm_moe_routing_op` followed by the pre-routed
    `catalog/moe/fp4_block_scale_moe_runner` over the same window, and bitwise equal to that
    composition at every cell. Returns the combined `[T, H]` bf16 rows (the window's partial).

    Fixed, not arguments: no routing bias, Renormalize routing, SwiGlu, `do_finalize=True`.
    The weight layout (row shuffle + 128x4 scale swizzle), the window's weight stacks and the
    three per-expert scalars are exactly the pre-routed entry's.
    """

    ARCHS = SERVED_ARCHS

    # One cell per routing kernel the call picks by row count: block, single-cluster
    # and the multi-kernel histogram path.
    CELLS: tuple[Cell, ...] = (
        Cell(why="_moe_block decode: one token; the block routing kernel", spec=_ckpt(1)),
        Cell(why="128 rows: the con=128 decode batch; the cluster routing kernel", spec=_ckpt(128)),
        Cell(
            why="16384 rows: max_num_tokens of the tuned config; past the 8192 tuning bucket",
            spec=_ckpt(16384),
        ),
        Cell(
            why="24576 rows: a CTX's max_num_tokens of 24576 stepped in one launch",
            spec=_ckpt(24576),
        ),
        # The windows: tep4 / dep4 a 128-expert window at I 640, tep2 / dep2 a 256-expert window,
        # dep8 a 64-expert window, tp4 all 512 experts at its 160-wide slice padded to 256, tp2 at
        # its 320-wide slice padded to 384. Rows: 1 (decode), 4 (an MTP-3 verify step), 5 (past
        # the block routing kernel), 128 (dep4's 4 x 32 gathered rows), 1024 (MTP-7 verify of 128
        # requests) and 8192 (a prefill chunk); at dep8 8 (the group's 8 x 1 gathered decode rows)
        # and 256 (8 x 32). Offsets cover every rank of the 128- and 256-expert splits and ranks
        # 0, 3 and 7 of dep8's.
        Cell(why="tep4 decode: one token, rank 0's 128-expert window", spec=_layer(1, 0, 128)),
        Cell(why="tep4 MTP-3 verify at con1: 4 rows, rank 1's window", spec=_layer(4, 128, 128)),
        Cell(why="ep4 at 5 rows, rank 2's window: past the block kernel", spec=_layer(5, 256, 128)),
        Cell(
            why="dep4 gathered decode 4 x 32 = 128 rows, rank 3's window",
            spec=_layer(128, 384, 128),
        ),
        Cell(why="tep4 MTP-7 verify of 128 requests: 1024 rows", spec=_layer(1024, 0, 128)),
        Cell(why="ep4 prefill chunk at 8192 rows, rank 3's window", spec=_layer(8192, 384, 128)),
        Cell(why="tp4 MTP-3 verify: 4 rows, 512 experts at I 256", spec=_layer(4, 0, 512, 256)),
        Cell(why="tp4 at 128 rows, 512 experts at I 256", spec=_layer(128, 0, 512, 256)),
        Cell(
            why="tp4 prefill chunk 8192 rows, 512 experts at I 256", spec=_layer(8192, 0, 512, 256)
        ),
        Cell(
            why="dep2 gathered decode: 2 rows, rank 1's 256-expert window", spec=_layer(2, 256, 256)
        ),
        Cell(
            why="dep2 prefill chunk at 8192 rows, rank 0's 256-expert window",
            spec=_layer(8192, 0, 256),
        ),
        Cell(why="tp2 MTP-3 verify: 4 rows, 512 experts at I 384", spec=_layer(4, 0, 512, 384)),
        Cell(why="tp2 at 128 rows, 512 experts at I 384", spec=_layer(128, 0, 512, 384)),
        Cell(
            why="tp2 prefill chunk 8192 rows, 512 experts at I 384", spec=_layer(8192, 0, 512, 384)
        ),
        Cell(
            why="dep8 gathered decode 8 x 1 = 8 rows, rank 0's 64-expert window",
            spec=_layer(8, 0, 64),
        ),
        Cell(
            why="dep8 gathered decode 8 x 32 = 256 rows, rank 3's 64-expert window",
            spec=_layer(256, 192, 64),
        ),
        Cell(
            why="dep8 prefill chunk at 8192 rows, rank 7's 64-expert window",
            spec=_layer(8192, 448, 64),
        ),
    )

    note = """
    Routing semantics, measured against the two-entry composition
    (`renorm_moe_routing_op` -> pre-routed runner): bitwise-equal finalized
    output at every cell (the test re-drives this), and at bring-up on randn /
    coarse / large-magnitude / all-equal logits, bf16 and fp32 logits,
    1..24576 rows. Both kernels rank by a packed
    (twiddled value, 65535 - index) key (ties to the lower expert index), take
    an fp32 `expf` softmax over the k with the same 32-lane warp reduction, and
    round the weight to bf16 once.

    Kernel choice inside the call is by row count (block kernel up to a small
    count, single-cluster up to the cluster cap, then the multi-kernel
    histogram path); every one of them shares the top-k and softmax code.
    `routing_bias` is None (the thop defaults the bias dtype to bf16 and never
    reads it on this policy). PDL (`TRTLLM_ENABLE_PDL`) is read by the routing
    launch.

    Silent, refused by `is_valid`: a non-contiguous operand (raw pointers,
    dense layout assumed) and a (num_experts, top_k) pair outside
    `CERTIFIED_PAIRS` (a tier-list miss logs and launches nothing; the test
    holds this refusal).

    Not certified: fp32 logits (the runner's other accepted logits dtype).

    Tactics: outside AutoTuner tuning mode, a call whose nearest power-of-two bucket
    (by geometric midpoint) is in `_TACTIC_TABLES` runs that bucket's pinned tactic
    (1..1448 rows for `DECODE_TACTICS`, 46..724 rows for `QWEN4_DECODE_TACTICS`,
    measured HBM-cold with serving's routing skew) when valid for the call's row count.
    The AutoTuner, which profiles one layer's experts warm in L2 under uniform routing,
    takes the rest and the warmup's tuning pass. The test holds each pinned tactic
    bitwise to the AutoTuner path.

    Windows: a window's weight stacks are its own experts only (the op compares the scales'
    expert dimension with `local_num_experts`; the whole stack beside a window's scales would be
    read as its first experts, refused by `is_valid`; the windows test holds this refusal).
    Not certified: windows of the padded I 256 and I 384 stacks (tp4 and tp2 do not split
    experts); a 64-expert window at an offset no cell names (dep8 ranks 1, 2, 4, 5 and 6); window
    rows past 8192 (the caller chunks).

    Hard limits
      window       the whole 512 at I 640 (tp1), 128 of 512 at I 640 (every offset), 256 of
                   512 at I 640 (both offsets), 64 of 512 at I 640 (offsets 0, 192 and 448),
                   512 at I 256 (tp4) and at I 384 (tp2)
      T            the whole layer certified at 1, 128, 16384 (max_num_tokens of the tuned
                   config) and 24576, the windows at their cells' rows, 1 to 8192.
                   Autotuner buckets stop at 8192, the op's
                   `tune_max_num_tokens` default, which this entry does not
                   pass: a call past 8192 rows runs the 8192 bucket's tactic
      num_experts  512, top_k 10 (CERTIFIED_PAIRS)
    """

    def __call__(
        self,
        routing_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
    ) -> torch.Tensor:
        return run_renorm_moe(
            routing_logits,
            hidden_states,
            hidden_states_scale,
            gemm1_weights,
            gemm1_weights_scale,
            gemm2_weights,
            gemm2_weights_scale,
            output1_scale_scalar,
            output1_scale_gate_scalar,
            output2_scale_scalar,
            num_experts,
            top_k,
            intermediate_size,
            True,
            local_expert_offset,
            local_num_experts,
        )[0]

    def reference(
        self,
        routing_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        top_k: int,
        up: tuple,
        gate: tuple,
        down: tuple,
        fc2_global_scale: float,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
    ) -> torch.Tensor:
        """The routing, then the window's layer, both by their own entries' references.

        Routing: `renorm_moe_routing_op.reference` (stable descending sort in the
        logits' dtype, fp32 softmax over the k, bf16 weights -- the dtype the
        runner's routing writes). The layer: the pre-routed runner entry's fp32
        reference over the dequantized `(codes, scales)` per-expert operands, as
        that entry documents (`hidden_states` is the exact fp32 value of the
        NVFP4 activation). Returns fp32 `[T, H]`.
        """
        ids, weights = _renorm.reference(routing_logits, top_k, torch.bfloat16)
        return _pre_routed.reference(
            hidden_states,
            ids,
            weights,
            up,
            gate,
            down,
            fc2_global_scale,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
        )

    def is_valid(
        self,
        routing_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        local_expert_offset: int = 0,
        local_num_experts: int | None = None,
    ) -> None:
        # Raw data pointers, dense row-major assumed: a strided view is read as
        # if dense. A router GEMM output written into a wider buffer is the
        # realistic way to get here.
        for name, tensor in (
            ("routing_logits", routing_logits),
            ("hidden_states", hidden_states),
            ("hidden_states_scale", hidden_states_scale),
            ("gemm1_weights", gemm1_weights),
            ("gemm1_weights_scale", gemm1_weights_scale),
            ("gemm2_weights", gemm2_weights),
            ("gemm2_weights_scale", gemm2_weights_scale),
            ("output1_scale_scalar", output1_scale_scalar),
            ("output1_scale_gate_scalar", output1_scale_gate_scalar),
            ("output2_scale_scalar", output2_scale_scalar),
        ):
            assert tensor.is_contiguous(), (
                f"{name} must be contiguous; a strided view is read as if dense "
                "and silently produces wrong results"
            )
        # A tier-list miss in the Renormalize routing policy logs an error and
        # launches nothing; the GEMMs then consume stale routing buffers.
        assert (num_experts, top_k) in CERTIFIED_PAIRS, (
            f"(num_experts, top_k) = ({num_experts}, {top_k}) is not a certified "
            f"Renormalize routing pair {sorted(CERTIFIED_PAIRS)}"
        )
        # Same layout rule as the pre-routed entry: the prepared block-scale
        # layout is silently misread below a hidden multiple of 256.
        assert gemm1_weights.shape[-1] * 2 % 256 == 0, (
            "hidden size (gemm1_weights.shape[-1] * 2) must be a multiple of 256"
        )
        # The op checks the scales' expert dimension, not the weights'.
        local = num_experts if local_num_experts is None else local_num_experts
        for name, tensor in (("gemm1_weights", gemm1_weights), ("gemm2_weights", gemm2_weights)):
            assert tensor.shape[0] == local, (
                f"{name} holds {tensor.shape[0]} experts but the window has {local}; pass the "
                "window's own weights"
            )


fp4_block_scale_moe_renorm_routed = Fp4BlockScaleMoeRenormRouted()
