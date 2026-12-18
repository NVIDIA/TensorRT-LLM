# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ctx levers: prefill-step speed levers of the dep8 target, each on only when named.

A ctx lever is not a fast path (the contract of ``gen_levers`` and of ``levers``' lossy levers): it is in no
``dispatch.FAST_PATHS`` entry, no ``TARGET_PATHS`` composition and no ``Plan``, so the plan, the composition log
line and every gate of the accepted compositions are the same with or without it. It is on only for a deployment
whose environment names it::

    MUSESPARK_OPEN_DEP8_CTX_LEVERS=<lever>[,<lever>...]   unset or empty: no ctx lever

Every ctx lever is bitwise, except context_mi_fmha, which is census-certified at built-in accuracy on its domain: a
bitwise lever changes which kernel or kernel configuration computes a result, never the result
(each is gated by a bitwise unit cell before it is used).

* ``bf16_expert_tactics``: the two BF16-expert layers (0 and 61: the checkpoint's quantization exclusions, which keep
  the built-in MoE call through FlashInfer's TRTLLM-Gen BF16 MoE) run the FlashInfer BF16 MoE op with the tactic
  ``BF16_EXPERT_TACTICS`` names for the call's dispatched rows instead of the one FlashInfer's autotuner returns.
  Untuned, that autotuner falls back to the tile-64 kernel (``bmm_Bfloat16_..._t128x64x128...``, 1.6-1.8 PF/s at the
  64,000-row prefill call); tile 128, config 0 computes the same products in the same K order (no
  split-K) and is bitwise equal to it (every band from 2,048 to 8,192 tokens
  per rank, uniform and 1.42-hot routing, 0 differing elements, deterministic; the fastest of the 8 tactics the runner
  lists at every band from 16,384 dispatched rows: 64,000 rows 4,733 -> 2,588 us uniform, 6,448 -> 4,009 hot; [128, 0]
  fastest in 8 of 10 cells, within 0.7 % in the other 2). The tactic is named only inside the two layers' own
  ``run_moe`` (a scoped answer of FlashInfer's ``AutoTuner.choose_one`` for the op ``flashinfer::trtllm_bf16_moe``), so
  no other op and no other layer sees it. A named tactic the runner does not list for the call raises. GB300 (sm103,
  measured): the runner lists the same 8 tactics ([64, 0..3], [128, 0..3]); every one is bitwise equal to
  the autotuner's default and deterministic at 2,048 / 3,648 / 4,096 / 5,000 / 8,192 tokens per rank (16,384 .. 65,536
  dispatched rows; 4,096 also 1.42-hot routing), and [128, 0] is the fastest in all 6 cells: -21.7 .. -25.0 % per call
  (e.g. 5,000 tokens: 3,889 -> 2,916 us). The same table serves sm103.
* ``ctx_cute_experts`` (GB300 sm103): every flat-chain layer's expert call of a round of 1,024 .. 8,192 tokens per rank
  (agreed from the dispatched rows) runs the SM100-family CuTe DSL chain ``ops/moe/cute_experts_sm103`` -- moe_sort at
  tile 256, the gather + FC1 + SwiGLU + NVFP4 kernel and the grouped FC2 in TRTLLM-Gen's layout modes (engine
  edit), FC1 / FC2 tiler 256 x 256 cluster 2 x 1 (``t256_fc1n256_fc2n256c1``) -- instead of the TRTLLM-Gen runner;
  every other round keeps the runner. Bitwise per (token, slot) row (every chain; the entry's op cells
  at EP8 and EP4), with the same local slots (index -1 otherwise), so ``finalize_c14`` / ``finalize_skip`` read the
  same rows. Measured 0.923x the [256, 0] chain at 58,979 local rows, 0.930x at 74,175 (1.27x hot); the threshold is the
  measured crossover (512 tokens per rank 1.092x, 1,024 tokens per rank 0.960x = 8,236 local rows). Kernels compiled
  and buffers allocated at construction with the dispatch modes off (``MetaInitMode``), agreed over the TP group;
  32 (EP8) or 64 (EP4) local experts. An install line, per-layer first-use lines (CuTe / TRTLLM-Gen, rows) and a
  per-rank 60-s call counter (``kernels/ctx_cute_experts``).
* ``finalize_c14``: the MoE finalize of the prefill call (``finalize_in_workspace``'s sparse band, above 512
  dispatched rows) runs the C14 CUDA kernel (``ops/moe/finalize_c14``: more rows in
  flight per SM, the same arithmetic operation for operation) instead of the Triton sparse kernel; every other band
  and layout stays ``finalize_bf16``. Bitwise (against this tree's Triton kernel); in
  the lab 89-92 vs 170-174 us per 64,000-row call. Installed where ``finalize_in_workspace`` installed
  ``finalize_bf16`` (the flat chain's ``_d8_finalize`` and the BF16-expert layers' ``WorkspaceFinalize.op``); named
  without that fast path, it raises. Its library is built and checked at construction, agreed over the TP group.
* ``finalize_skip`` (needs ``finalize_c14``): in a flat-chain round the stock one-sided dispatch took (no round
  protocol) whose finalize writes the combine payload in place, the C14 finalize does not store the rows of tokens
  without a local slot (its SKIP kernel). Such a row is an unfilled receive slot: a dispatched row
  reached this rank because one of its ids is in this rank's window, so it has a local slot (the router's top-8 kernel
  writes ids in [0, 256) by construction, the placement permutes the router's rows, the zero-token and graph padding
  rows are routed normally). Every combine (the stock one, ``a2a_context_combine``, the v2 pull) reads only rows at
  ``topk_send_indices >= 0``, i.e. filled slots, so no combine output changes (bitwise). About 40 % of the 65,536 rows
  of an 8k-token step. Not the protocol's ``recv_counters`` word: its value at finalize time is -1 in every other round
  (measured) -- a protocol-internal word is not an API. The BF16-expert layers keep every row. One
  INFO line per layer at its first eager use (rows, rows not stored).
* ``mi_head_split`` (needs ``context_mi_fmha`` and ``ctx_head_split`` named, refuses to arm otherwise):
  MI also runs the head split's call forms -- a split owner's call on a kept-head plan of MI's served build (the split
  request keeps KV heads 0 .. K - 1, K in the certified {2, 4, ..., 12}; K = 14 runs FUSE: no compile, no copy) and
  every helper's 2-KV-head share on MI's (16, 2) build, compiled and warmed here with its merge. Its algorithm (split,
  plan, push) is unchanged; any other form runs FUSE as before, counted with its reason. Not bitwise (MI's class C);
  certified per form before it arms.
* ``context_mi_fmha``: the 16 global layers' context route (``context_fuse_fmha``'s) runs the multi-instance
  paged context FMHA (``kernels/context_mi_fmha``: four heads of one KV group per CTA,
  stream-K with an fp32 merge) on a call whose every chunk has at least 32 new tokens where its cost model predicts it
  at least 1.5 % faster than what the route runs otherwise; every other call is the route's own choice. Not bitwise (P
  is rounded on the kernel's own grid): certified by the paired accuracy censuses ``context_mi_fmha.CERTIFICATION``
  on that domain, which the installer's line prints. sm103 only; needs the ``context_fuse_fmha``
  fast path. With ``ctx_head_split`` a split owner's call and the helpers' shares stay on FUSE (the owner pushes from
  inside its FUSE call; ``helper_run`` calls the FUSE op); every other call is MI's where it qualifies. The head-split
  plan charges a split owner's remaining FA at max(1, its call's FUSE ratio); with MI the sink's ratio of a call MI
  would take unsplit is FUSE's term over MI's (``kernels/head_split.install``), so a split pays for losing MI on the
  owner (otherwise marginal splits would look better than they are). Compiled and warmed at construction, its workspace
  (about 40 MiB) reserved there, agreed over the TP group.
* ``fuse_regbal``: the K = 64 build of the ``context_fuse_fmha`` library (the 16 global layers' owned FMHA) carries
  the REGBAL register split (``ops/attention/_fuse_fmha/library.py`` ``REGBAL_DEFINES``; ``setmaxnreg`` 224 / 56):
  the same instructions and math, bitwise equal to the served build (78 rows). The library reads the
  name itself when it is built (``library.regbal_named``); this module only checks, at construction, that the
  composition has ``context_fuse_fmha`` (named without it, it raises).
* ``prep_vec``: every attention module that runs the catalog ``preattn_prep`` (``install_preattn_prep``'s
  ``Dep8Attention._d8_prep``) runs ``ops/attention/preattn_prep_vec`` instead: the same call, whose rows above the op's
  kernel switch (the context steps) run ``_preattn_prep_rows_vec_kernel`` (each lane's eight elements one 16-byte load
  and store instead of eight 2-byte ones; the same arithmetic in the same order), the catalog op itself at or below it,
  with the rows per program its ``PREP_VEC_BANDS`` names (context steps 32 x 4; the gen lever prep_rows' 33..512-row
  verify steps 16 x 2). Bitwise (448 / 448 cells; the gen band's: 2,112 / 2,112); 8,000
  rows 107.0 -> 62.9 us RoPE, 94.9 -> 59.7 us NoPE. Named without the ``preattn_prep`` fast path, it raises.
* ``prep_gate_inplace`` (needs ``prep_vec``): above ``preattn_prep_vec``'s kernel switch the prep writes no gate copy;
  the norm-gate reads the gate from the QKV projection itself (a strided view of its gate columns; the image RmsNormGate
  and the built-in output gate take a 3-D gate by its strides). The catalog gate output is a pure copy of those columns,
  so every bit is unchanged. The projection stays alive until the norm-gate, which costs no memory: the attention
  forward holds it in a local until it returns anyway. GB300, measured: 8,192 rows prep 104.5 -> 60.0 us
  RoPE, 94.7 -> 52.7 NoPE; norm-gate 63.7 -> 64.1 us; all bitwise. Named without ``prep_vec``, it raises.

* ``router_tail_ctx`` (GB300): where the large router's served split is 4 (rows >= 1,921 at 152 SMs) and the routing is
  the image's Torch-order fused kernel (the gen lever ``route_fused`` on this worker), ``Dep8MoE._d8_route`` takes the
  GEMM's split-K partials (``router_bf16x3_tiles.partials``: the router_tiles arm when that lever is installed, else
  the served build) and runs ``ops/moe/router_tail_ctx``: the split-K sum in the served reduce's association
  ``(p0 + p2) + (p1 + p3)``, the scale, gen router_tail's Torch-order PICK body and the BF16 cast in one launch, bitwise
  the served 4-kernel chain. Every other call keeps that chain. Measured: 18 / 18 cells
  bitwise; 8,192 rows 51.6 -> 14.0 us.
* ``router_tiles`` (GB300): the flat MoE layers' large router (``router_bf16x3_large``, the image CuTe BF16x3 GEMM at a
  128-token tile and 2 stages) runs ``ops/moe/router_bf16x3_tiles`` at 2,048 rows and above: the same kernel class built
  at the token tile / stage count (128, 2), (112, 3) or (96, 3) that its measured cost model predicts fastest for the
  call's rows. The split-K partition, the MMA chain per output, the reduction and the scale are unchanged: bitwise.
  Measured: 8,192 rows 143.9 -> 106.8 us, 5,120 rows 107.4 -> 75.5 us; ~-28 us per call at the served
  token mix. Every arm compiles when the lever installs. Off sm103, or when no layer runs the large op, it raises.

The image's fused Torch-order routing above 128 rows is the gen lever ``route_fused`` (``gen_levers``); a ctx
deployment that wants it names it in ``MUSESPARK_OPEN_DEP8_GEN_LEVERS`` (it reads no role).

An unknown lever raises; nothing is silently ignored. A process with no ctx lever named runs no ctx lever code.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

ENV = "MUSESPARK_OPEN_DEP8_CTX_LEVERS"

#: Every ctx lever, in install order.
LEVERS: Tuple[str, ...] = (
    "bf16_expert_tactics",
    "ctx_cute_experts",
    "finalize_c14",
    "finalize_skip",
    "fuse_regbal",
    "prep_vec",
    "prep_gate_inplace",
    "router_tiles",
    "router_tail_ctx",
    "ctx_head_split",
    "context_mi_fmha",
    "mi_head_split",
    "dwdp_kf_moe",
)

#: FlashInfer's op name of the BF16 MoE call (``flashinfer.fused_moe.core.trtllm_bf16_moe_op``'s ``choose_one``).
BF16_MOE_OP = "flashinfer::trtllm_bf16_moe"
#: (fewest dispatched rows, (tile, config)): the first entry whose bound the call reaches names its tactic; a call
#: below every bound keeps the autotuner's answer. Entries are admitted only where the lab cell measured the tactic
#: bitwise and faster than the default at the band's ends. 16,384 = 8 ranks x 2,048 tokens.
BF16_EXPERT_TACTICS: Tuple[Tuple[int, Tuple[int, int]], ...] = ((16384, (128, 0)),)
#: The GPUs ``BF16_EXPERT_TACTICS`` was measured on: a tactic indexes the runner's per-GPU cubin list, so its bitwise
#: and speed cells are per GPU: VR (sm107) and GB300 (sm103); on any other GPU
#: the lever refuses.
BF16_EXPERT_TACTICS_MEASURED_ON: Tuple[Tuple[int, int], ...] = ((10, 7), (10, 3))
#: The EP sizes ``BF16_EXPERT_TACTICS`` was measured at: EP8 (32 local experts, 8 x the tokens per rank dispatched
#: rows) and EP4 (64 local experts, 4 x the tokens per rank; measured on
#: GB300: every tactic bitwise vs the autotuner default, (128, 0) 2,760 vs 3,369 us at 16,384 dispatched rows and
#: 5,180 vs 6,608 at 32,768, so the same entry holds); any other EP size is another runner geometry and refuses.
BF16_EXPERT_TACTICS_MEASURED_EP: Tuple[int, ...] = (8, 4)
#: The hidden width of the two layers' expert input (the pooled 4,096).
BF16_EXPERT_HIDDEN = 4096


def _items(value) -> Tuple[str, ...]:
    return tuple(
        dict.fromkeys(part.strip().lower() for part in (value or "").split(",") if part.strip())
    )


def requested(environ: Mapping[str, str] = os.environ) -> Tuple[str, ...]:
    """The ctx levers ``ENV`` names, in ``LEVERS`` order.

    Raises:
        ValueError: for a name that is not a ctx lever.
    """
    names = _items(environ.get(ENV))
    unknown = sorted(set(names) - set(LEVERS))
    if unknown:
        raise ValueError(
            f"{_dispatch.TAG} dep8 {ENV}: not ctx levers {unknown}; the ctx levers are {list(LEVERS)}"
        )
    return tuple(name for name in LEVERS if name in names)


def enabled(name: str, environ: Mapping[str, str] = os.environ) -> bool:
    """Whether ``ENV`` names the ctx lever ``name``."""
    if name not in LEVERS:
        raise ValueError(
            f"{_dispatch.TAG} dep8 ctx lever {name!r} does not exist; the ctx levers are {list(LEVERS)}"
        )
    return name in requested(environ)


# ----------------------------------------------------------------------------------------------- bf16_expert_tactics


def bf16_tactic_for(
    rows: int, table: Sequence[Tuple[int, Tuple[int, int]]] = BF16_EXPERT_TACTICS
) -> Optional[Tuple[int, int]]:
    """The tactic the table names for a BF16 MoE call of ``rows`` dispatched rows, or None (the autotuner's)."""
    for low, tactic in sorted(table, reverse=True):
        if rows >= low:
            return tactic
    return None


def _call_rows(inputs: Sequence[Any]) -> int:
    """The dispatched rows of a FlashInfer BF16 MoE call: its 2-D BF16 hidden states (``BF16_EXPERT_HIDDEN`` wide)."""
    for tensor in inputs:
        if (
            isinstance(tensor, torch.Tensor)
            and tensor.dim() == 2
            and tensor.dtype == torch.bfloat16
            and tensor.shape[-1] == BF16_EXPERT_HIDDEN
        ):
            return int(tensor.shape[0])
    raise RuntimeError(
        f"{_dispatch.TAG} dep8 bf16_expert_tactics: no [rows, {BF16_EXPERT_HIDDEN}] "
        f"BF16 input in the call"
    )


class Bf16ExpertTactics:
    """The scoped tactic of one BF16-expert layer's FlashInfer MoE call (ctx lever ``bf16_expert_tactics``; the gen
    lever ``bf16_expert_tactics_gen`` builds the same wrapper with its own table).

    ``check`` (0 = off, the ctx lever's default): for the first ``check`` eager calls that run the table's
    tactic, the call also runs the fallback (the autotuner's answer) on the same inputs and every routed (token, slot)
    row of the two must be bitwise equal; a difference raises. One INFO line per checked call.

    ``strict`` (default True, the ctx lever): a call the table names a tactic for, whose runner does not list that
    tactic, raises. ``strict=False`` (the gen lever): such a call keeps the autotuner's answer -- the runner lists
    tiles by the call's rows (a 16-row warm-up / profiling call only has tile 8), so outside the measured decode
    regime the call is exactly the one without the lever. One INFO line per row count that falls back."""

    def __init__(
        self,
        leaf: Any,
        table: Sequence[Tuple[int, Tuple[int, int]]] = BF16_EXPERT_TACTICS,
        check: int = 0,
        label: str = "bf16_expert_tactics",
        layer: Optional[int] = None,
        strict: bool = True,
    ):
        self.leaf = leaf
        self.table = tuple(table)
        self.run_moe = leaf.run_moe  # the leaf's own bound method
        self.checked: Dict[Tuple[int, Tuple[int, int]], bool] = {}
        self.check_left = max(0, int(check))
        self.check_count = 0
        self.label = label
        self.layer = layer
        self.strict = bool(strict)
        self.unlisted_rows: Dict[
            int, bool
        ] = {}  # row counts whose runner did not list the tactic (strict=False)
        self.applied = False  # whether the last call ran the table's tactic

    def __call__(self, ctx: Any, **kwargs: Any) -> Any:
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if self.check_left > 0 and not capturing and self._named(ctx):
            return self._call_checked(ctx, **kwargs)
        return self._call(ctx, **kwargs)

    def _named(self, ctx: Any) -> bool:
        """Whether the table names a tactic for this call (rows = the call's 2-D BF16 hidden states)."""
        x = getattr(ctx, "x", None)
        rows = int(x.shape[0]) if isinstance(x, torch.Tensor) and x.dim() == 2 else -1
        return rows >= 0 and bf16_tactic_for(rows, self.table) is not None

    def _call_checked(self, ctx: Any, **kwargs: Any) -> Any:
        ref = _clone_tree(self.run_moe(ctx, **kwargs))  # the fallback tactic on the same inputs
        out = self._call(ctx, **kwargs)
        if (
            not self.applied
        ):  # strict=False and the runner did not list the tactic: nothing to check
            return out
        same, routed = _same_routed_rows(out, ref)
        self.check_left -= 1
        self.check_count += 1
        x = getattr(ctx, "x", None)
        rows = int(x.shape[0]) if isinstance(x, torch.Tensor) else -1
        msg = (
            f"{_dispatch.TAG} dep8 {self.label} check {self.check_count}: layer {self.layer}, {rows} rows, {routed} "
            f"routed (token, slot) rows: "
            f"{'bitwise the fallback tactic' if same else 'DIFFER from the fallback tactic'}"
        )
        logger.info(msg)
        if not same:
            raise RuntimeError(msg)
        return out

    def _call(self, ctx: Any, **kwargs: Any) -> Any:
        from flashinfer.autotuner import AutoTuner

        tuner = AutoTuner.get()
        saved = tuner.__dict__.get(
            "choose_one"
        )  # an instance-level answer someone else set, or None
        base = tuner.choose_one

        def choose_one(custom_op, runners, tuning_config, inputs, **kw):
            if custom_op == BF16_MOE_OP:
                rows = _call_rows(inputs)
                tactic = bf16_tactic_for(rows, self.table)
                if tactic is not None and self._check(runners[0], inputs, rows, tactic):
                    self.applied = True
                    return runners[0], list(tactic)
            return base(custom_op, runners, tuning_config, inputs, **kw)

        self.applied = False
        tuner.choose_one = choose_one
        try:
            return self.run_moe(ctx, **kwargs)
        finally:
            if saved is None:
                tuner.__dict__.pop("choose_one", None)
            else:
                tuner.choose_one = saved

    def _check(
        self, runner: Any, inputs: Sequence[Any], rows: int, tactic: Tuple[int, int]
    ) -> bool:
        """Whether the runner lists ``tactic`` for this call (cached per (rows, tactic)). Not listed: raises when
        ``strict``, else False (the caller keeps the autotuner's answer)."""
        key = (rows, tactic)
        if key in self.checked:
            return self.checked[key]
        listed = {tuple(int(v) for v in t) for t in runner.get_valid_tactics(list(inputs), None)}
        ok = tuple(tactic) in listed
        if not ok:
            msg = (
                f"{_dispatch.TAG} dep8 {self.label}: the FlashInfer BF16 MoE runner does not list tactic "
                f"{list(tactic)} for a {rows}-row call (it lists {sorted(listed)})"
            )
            if self.strict:
                raise RuntimeError(msg)
            logger.info(msg + "; this call keeps the autotuner's answer")
        self.checked[key] = ok
        return ok


def _clone_tree(value: Any) -> Any:
    """A copy of a MoE call's result (a tensor, or the un-finalized list / tuple of tensors)."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, (list, tuple)):
        return type(value)(_clone_tree(v) for v in value)
    return value


def _same_routed_rows(out: Any, ref: Any) -> Tuple[bool, int]:
    """Whether two results of the same call are bitwise equal on every routed row, and how many routed rows.

    A finalized result (one tensor) is compared whole. An un-finalized one (TRTLLM-Gen: ``[gemm2_output [padded, H],
    expert weights [T, k], expanded_idx_to_permuted_idx [T, k]]``) is compared row by row through each result's own
    map: the permuted layout pads every expert to the tactic's tile, so the same (token, slot) row can sit at another
    permuted position under another tile. The routed (token, slot) set and the weights must be equal too."""
    if isinstance(out, torch.Tensor) and isinstance(ref, torch.Tensor):
        return bool(
            out.shape == ref.shape
            and torch.equal(
                out.view(torch.int16) if out.dtype == torch.bfloat16 else out,
                ref.view(torch.int16) if ref.dtype == torch.bfloat16 else ref,
            )
        ), int(out.shape[0])
    if not (
        isinstance(out, (list, tuple))
        and isinstance(ref, (list, tuple))
        and len(out) == len(ref) == 3
    ):
        return False, 0
    g_o, w_o, p_o = out
    g_r, w_r, p_r = ref
    valid_o, valid_r = p_o >= 0, p_r >= 0
    if not torch.equal(valid_o, valid_r) or not torch.equal(w_o, w_r):
        return False, int(valid_r.sum().item())
    rows_o = g_o[p_o[valid_o].long()]
    rows_r = g_r[p_r[valid_r].long()]
    return bool(torch.equal(rows_o.view(torch.int16), rows_r.view(torch.int16))), int(
        valid_r.sum().item()
    )


def install_bf16_expert_tactics(
    text_model: Any,
    quant_config: Any,
    table: Sequence[Tuple[int, Tuple[int, int]]] = BF16_EXPERT_TACTICS,
    measured_ep: Sequence[int] = BF16_EXPERT_TACTICS_MEASURED_EP,
    label: str = "ctx lever bf16_expert_tactics",
    check: int = 0,
    strict: bool = True,
) -> Tuple[int, ...]:
    """``bf16_expert_tactics``: the BF16-expert layers' leaf ``run_moe`` runs inside ``Bf16ExpertTactics``. Returns
    the layer indices. Every layer is checked before any changes; the refusal is agreed over the TP group.
    ``table`` / ``measured_ep`` / ``label`` / ``check`` / ``strict``: the gen lever ``bf16_expert_tactics_gen``
    installs the same wrapper with its own measured table and ``strict=False`` (the defaults are the ctx lever's).

    Raises:
        ValueError: on a GPU ``BF16_EXPERT_TACTICS_MEASURED_ON`` does not list, at an EP size
            ``BF16_EXPERT_TACTICS_MEASURED_EP`` does not list, when no BF16-expert layer exists, or
            when one's leaf is not FlashInfer's TRTLLM-Gen BF16 MoE.
    """
    from .kernels.flat_moe import bf16_expert_layer
    from .layers import _mapping

    layers = [
        (index, layer.feed_forward)
        for index, layer in enumerate(getattr(text_model, "layers", ()))
        if bf16_expert_layer(index, quant_config)
    ]

    def install():
        refusals = []
        if torch.cuda.is_available():
            capability = tuple(torch.cuda.get_device_capability())
            if capability not in BF16_EXPERT_TACTICS_MEASURED_ON:
                refusals.append(
                    f"the tactic table is measured on {['sm%d%d' % c for c in BF16_EXPERT_TACTICS_MEASURED_ON]}, "
                    f"not sm{capability[0]}{capability[1]}"
                )
        ep_size = int(getattr(_mapping(text_model), "moe_ep_size", 8) or 8)
        if ep_size not in tuple(measured_ep):
            measured = list(measured_ep)
            refusals.append(f"the tactic table is measured at EP {measured}, not EP {ep_size}")
        if not layers:
            refusals.append("the model has no BF16-expert layer")
        for index, moe in layers:
            leaf = getattr(getattr(moe, "experts", None), "backend", None)
            if type(leaf).__name__ != "FlashinferTrtllmGenBf16Impl":
                refusals.append(
                    f"layer {index}'s expert leaf is {type(leaf).__name__}, not "
                    f"FlashinferTrtllmGenBf16Impl"
                )
        try:
            from flashinfer.autotuner import AutoTuner  # noqa: F401
        except Exception as exc:  # pragma: no cover - image dependency
            refusals.append(f"flashinfer.autotuner is not importable ({exc})")
        if refusals:
            raise ValueError(f"{_dispatch.TAG} dep8 {label} cannot serve: " + "; ".join(refusals))
        for index, moe in layers:
            leaf = moe.experts.backend
            if not isinstance(leaf.__dict__.get("run_moe"), Bf16ExpertTactics):
                leaf.run_moe = Bf16ExpertTactics(
                    leaf, table, check=check, label=label.split()[-1], layer=index, strict=strict
                )
        return tuple(index for index, _ in layers)

    return _dispatch.agreed_install(_mapping(text_model), install)


# -------------------------------------------------------------------------------------------------- ctx_cute_experts


def install_ctx_cute_experts(text_model: Any) -> Tuple[int, int]:
    """``ctx_cute_experts``: every flat-chain layer (``Dep8MoE``) gets a ``kernels.ctx_cute_experts.CtxCuteCall`` as its
    ``_d8_cute``. Returns (layers, local experts). Kernels compiled and buffers allocated first (dispatch modes off);
    the refusal is agreed over the TP group.

    Raises:
        ValueError: on a GPU other than sm103, without a flat-chain layer, for a layer whose geometry the chain does not
            serve (32 / 64 local experts of 256 at EP8 / EP4, the leaf's NVFP4 shapes, an aligned window, no CuTe call
            already), or when the kernels do not build.
    """
    from .kernels import ctx_cute_experts as _cute
    from .layers import _mapping
    from .moe import Dep8MoE

    mapping = _mapping(text_model)
    ep_size = int(getattr(mapping, "moe_ep_size", 8) or 8)
    moes = [
        (index, layer.feed_forward)
        for index, layer in enumerate(getattr(text_model, "layers", ()))
        if isinstance(getattr(layer, "feed_forward", None), Dep8MoE)
    ]
    built = _cute.install(moes, mapping, ep_size, logger.info)
    return len(built["calls"]), int(built["local_experts"])


# ------------------------------------------------------------------------------------------------------ finalize_c14


def install_finalize_c14(text_model: Any) -> int:
    """``finalize_c14``: ``finalize_c14`` replaces ``finalize_bf16`` on every layer ``finalize_in_workspace`` gave it
    (the flat chain's ``_d8_finalize``, the BF16-expert layers' ``WorkspaceFinalize.op``). Returns how many. The library
    is built, loaded and checked (``check_kernel``) on every rank first; the refusal is agreed over the TP group.

    Raises:
        ValueError: when no layer runs ``finalize_bf16`` (``finalize_in_workspace`` is not composed) or the loaded
            kernel is not the measured build.
    """
    from .layers import _mapping
    from .moe import WorkspaceFinalize
    from .ops.moe._finalize_c14 import library as _library
    from .ops.moe.finalize_bf16 import finalize_bf16
    from .ops.moe.finalize_c14 import finalize_c14

    mapping = _mapping(text_model)
    lib = _library.load_agreed(mapping)
    sites = []
    for layer in getattr(text_model, "layers", ()):
        moe = getattr(layer, "feed_forward", None)
        if getattr(moe, "_d8_finalize", None) is finalize_bf16:
            sites.append((moe, "_d8_finalize"))
        hook = getattr(getattr(moe, "experts", None), "unfinalized_combine_fn", None)
        if isinstance(hook, WorkspaceFinalize) and hook.op is finalize_bf16:
            sites.append((hook, "op"))

    def install():
        refusals = []
        if not sites:
            refusals.append(
                "no layer runs finalize_bf16 (the finalize_in_workspace fast path is not composed)"
            )
        why = _library.check_kernel(lib)
        if why is not None:
            refusals.append(why)
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever finalize_c14 cannot serve: " + "; ".join(refusals)
            )
        for obj, attr in sites:
            setattr(obj, attr, finalize_c14)
        return len(sites)

    return _dispatch.agreed_install(mapping, install)


# ----------------------------------------------------------------------------------------------------- finalize_skip


class FinalizeSkip:
    """``finalize_skip``: a flat-chain layer's ``_d8_finalize_skip``. True for an in-workspace round the stock protocol
    dispatched (no d8 protocol took it): the C14 finalize then skips the rows without a local slot. Logs one INFO line
    per layer at its first eager call (one device sync there)."""

    def __init__(self) -> None:
        #: Layers that logged their first eager use.
        self.logged: set = set()

    def __call__(self, comm: Any, index: torch.Tensor, gemm2_rows: int, layer: int) -> bool:
        state = getattr(comm, "_dispatch_state", None)
        if (
            not isinstance(state, dict)
            or state.get("phase") != "dispatched"
            or state.get("d8_protocol") is not None
        ):
            return False
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if layer not in self.logged and not capturing:
            from .ops.moe.finalize_c14 import unrouted_rows

            self.logged.add(layer)
            rows = index.numel() // 8
            skipped = int(unrouted_rows(index, gemm2_rows).sum())
            logger.info(
                f"{_dispatch.TAG} dep8 ctx lever finalize_skip: layer {layer} first use: {rows} rows, {skipped} rows "
                f"without a local slot not stored ({100.0 * skipped / max(rows, 1):.1f} %)"
            )
        return True


def install_finalize_skip(text_model: Any) -> int:
    """``finalize_skip``: every flat-chain layer whose finalize is ``finalize_c14`` gets a ``FinalizeSkip`` as its
    ``_d8_finalize_skip``. Returns how many. The refusal is agreed over the TP group.

    Raises:
        ValueError: when no flat-chain layer runs ``finalize_c14``, or the loaded SKIP kernel is not the measured
            build's resources.
    """
    from .layers import _mapping
    from .ops.moe._finalize_c14 import library as _library
    from .ops.moe.finalize_c14 import finalize_c14

    mapping = _mapping(text_model)
    lib = _library.load_agreed(mapping)
    flat = [
        moe
        for moe in (
            getattr(layer, "feed_forward", None) for layer in getattr(text_model, "layers", ())
        )
        if getattr(moe, "_d8_finalize", None) is not None
    ]
    moes = [moe for moe in flat if moe._d8_finalize is finalize_c14]

    def install():
        refusals = []
        if not moes:
            refusals.append(
                "no flat-chain layer runs finalize_c14 (name finalize_c14 with finalize_skip)"
            )
        why = _library.check_kernel(lib, skip=True)
        if why is not None:
            refusals.append(why)
        if refusals:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever finalize_skip cannot serve: " + "; ".join(refusals)
            )
        state = FinalizeSkip()
        for moe in moes:
            moe._d8_finalize_skip = state
        return len(moes)

    return _dispatch.agreed_install(mapping, install)


# ---------------------------------------------------------------------------------------------------------- prep_vec


def install_prep_vec(text_model: Any) -> int:
    """``prep_vec``: ``preattn_prep_vec`` replaces the catalog ``preattn_prep`` on every attention module that runs it
    (``Dep8Attention._d8_prep``). Returns how many. The refusal is agreed over the TP group.

    Raises:
        ValueError: when no attention module runs the catalog op (the ``preattn_prep`` fast path is not composed).
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.attention.preattn_prep import (
        preattn_prep,
    )

    from .layers import _mapping
    from .ops.attention.preattn_prep_vec import preattn_prep_vec

    attentions = [
        attention
        for attention in (
            getattr(layer, "self_attn", None) for layer in getattr(text_model, "layers", ())
        )
        if getattr(attention, "_d8_prep", None) is preattn_prep
    ]

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever prep_vec cannot serve: no attention module runs the catalog "
                "preattn_prep (the preattn_prep fast path is not composed)"
            )
        for attention in attentions:
            attention._d8_prep = preattn_prep_vec
        return len(attentions)

    return _dispatch.agreed_install(_mapping(text_model), install)


# ------------------------------------------------------------------------------------------------- prep_gate_inplace


def install_prep_gate_inplace(text_model: Any) -> int:
    """``prep_gate_inplace``: every attention module whose ``_d8_prep`` is ``preattn_prep_vec`` (``install_prep_vec``)
    asks it for the gate in place (``Dep8Attention._d8_prep_gate_inplace``). Returns how many. The refusal is agreed
    over the TP group.

    Raises:
        ValueError: when no attention module runs ``preattn_prep_vec`` (``prep_vec`` not installed first).
    """
    from .layers import _mapping
    from .ops.attention.preattn_prep_vec import preattn_prep_vec

    attentions = [
        attention
        for attention in (
            getattr(layer, "self_attn", None) for layer in getattr(text_model, "layers", ())
        )
        if getattr(attention, "_d8_prep", None) is preattn_prep_vec
    ]

    def install():
        if not attentions:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever prep_gate_inplace cannot serve: no attention module runs "
                "preattn_prep_vec (name prep_vec with it)"
            )
        for attention in attentions:
            attention._d8_prep_gate_inplace = True
        return len(attentions)

    return _dispatch.agreed_install(_mapping(text_model), install)


# ----------------------------------------------------------------------------------------------------- router_tiles


def install_router_tiles(text_model: Any) -> int:
    """``router_tiles``: every flat MoE layer whose large router op is ``router_bf16x3_large`` runs
    ``router_bf16x3_tiles`` instead (``Dep8MoE._d8_router_ops``), and every arm is compiled here. Returns how many
    layers. The refusal is agreed over the TP group.

    Raises:
        ValueError: off the GPU the costs were measured on, or when no layer runs ``router_bf16x3_large``.
    """
    from .layers import _mapping
    from .ops.moe import router_bf16x3_tiles as _tiles
    from .ops.moe.router_bf16x3_large import router_bf16x3_large

    moes = [
        moe
        for moe in (
            getattr(layer, "feed_forward", None) for layer in getattr(text_model, "layers", ())
        )
        if isinstance(getattr(moe, "_d8_router_ops", None), tuple)
        and moe._d8_router_ops[1] is router_bf16x3_large
    ]
    sm = _device_sm()

    def install():
        if sm != _tiles.SM:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever router_tiles: its costs are GB300's "
                f"(sm{_tiles.SM}), this is sm{sm}"
            )
        if not moes:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever router_tiles cannot serve: no flat MoE layer runs router_bf16x3_large"
            )
        _tiles.set_sms(
            torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        )
        for arm in _tiles.ARMS:
            _tiles.compiled(*arm)
        for moe in moes:
            moe._d8_router_ops = (moe._d8_router_ops[0], _tiles.router_bf16x3_tiles)
        return len(moes)

    return _dispatch.agreed_install(_mapping(text_model), install)


# -------------------------------------------------------------------------------------------------- router_tail_ctx


class RouterTailCtxRoute:
    """``Dep8MoE._d8_route``'s ctx tail: ``route`` returns ``(logits, ids, scales)`` from the GEMM's partials and
    ``router_tail_ctx`` when the call is in its domain, else None (the served chain runs). Host reads only.

    Engagement: one INFO line per layer at its first fused call and at the first call of each fallback
    reason, and every ``REPORT_S`` seconds per rank one INFO line with the fused / fallback counts since the last one
    (fallbacks by reason, and how many fell back at >= ``DOMAIN_ROWS`` rows, which the served steps should never do)."""

    REPORT_S = 60.0
    #: The first row count of the served split-4 domain at 152 SMs (bf16x3_router_gemm's split formula).
    DOMAIN_ROWS = 1921

    def __init__(self) -> None:
        import time

        from .ops.moe import router_bf16x3_tiles as tiles
        from .ops.moe.router_tail_ctx import SPLITS, router_tail_ctx

        self.tiles, self.op, self.splits = tiles, router_tail_ctx, SPLITS
        self._clock = time.monotonic
        self._t0 = self._clock()
        self._seen = set()
        self._fused = 0
        self._fallback: Dict[str, int] = {}
        self._fallback_in_domain = 0

    def reason(self, moe: Any, hidden_states: torch.Tensor) -> Optional[str]:
        """None when the call is in the fused domain, else why the served chain runs."""
        from .ops.moe.router_bf16x3_large import router_bf16x3_large

        ops = getattr(moe, "_d8_router_ops", None)
        rows = hidden_states.shape[0]
        if not isinstance(ops, tuple) or ops[1] not in (
            router_bf16x3_large,
            self.tiles.router_bf16x3_tiles,
        ):
            return "router_op"
        if rows <= moe._d8_router_large_above or rows <= 128:
            return "rows_below_band"
        if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
            return "operand_layout"
        if self.tiles.SMS is None:
            return "sms_unset"
        if self.tiles.served_split(rows, self.tiles.SMS) != self.splits:
            return f"split_{self.tiles.served_split(rows, self.tiles.SMS)}"
        routing = moe.experts.routing_method
        if not (
            bool(getattr(routing, "_full_routing_all_batches", False))
            and bool(getattr(routing, "_full_routing_torch_order", False))
        ):
            return "routing_not_torch_order_fused"
        if moe.experts.backend.input_requirement.routing_scales_dtype != torch.bfloat16:
            return "scales_not_bf16"
        return None

    def takes(self, moe: Any, hidden_states: torch.Tensor) -> bool:
        return self.reason(moe, hidden_states) is None

    def _record(self, moe: Any, rows: int, why: Optional[str]) -> None:
        layer = getattr(moe, "layer_idx", -1)
        key = (layer, why or "fused")
        if key not in self._seen:
            self._seen.add(key)
            logger.info(
                f"{_dispatch.TAG} dep8 router_tail_ctx: layer {layer} first "
                + (
                    f"fused call ({rows} rows)"
                    if why is None
                    else f"served-chain call, reason={why} ({rows} rows)"
                )
            )
        if why is None:
            self._fused += 1
        else:
            self._fallback[why] = self._fallback.get(why, 0) + 1
            if rows >= self.DOMAIN_ROWS:
                self._fallback_in_domain += 1
        now = self._clock()
        if now - self._t0 >= self.REPORT_S:
            logger.info(
                f"{_dispatch.TAG} dep8 router_tail_ctx: last {now - self._t0:.0f} s fused {self._fused}, served-chain "
                f"{sum(self._fallback.values())} {dict(sorted(self._fallback.items()))}, served-chain at >= "
                f"{self.DOMAIN_ROWS} rows {self._fallback_in_domain}"
            )
            self._t0, self._fused, self._fallback, self._fallback_in_domain = now, 0, {}, 0

    def route(self, moe: Any, hidden_states: torch.Tensor):
        why = self.reason(moe, hidden_states)
        self._record(moe, hidden_states.shape[0], why)
        if why is not None:
            return None
        routing = moe.experts.routing_method
        tiled = moe._d8_router_ops[1] is self.tiles.router_bf16x3_tiles
        partials = self.tiles.router_bf16x3_tiles.partials(hidden_states, moe.router.weight, tiled)
        ids, scales, logits = self.op(
            partials, moe.metap_multiplier, routing.e_score_correction_bias, routing.renorm_eps
        )
        return logits, ids, scales


def install_router_tail_ctx(text_model: Any) -> int:
    """``router_tail_ctx``: every flat MoE layer whose large router op is ``router_bf16x3_large`` or
    ``router_bf16x3_tiles`` gets the ctx tail route (``Dep8MoE._d8_router_tail_ctx``). Returns how many layers. The SM
    count is read here, once. The refusal is agreed over the TP group.

    Raises:
        ValueError: off sm103, or when no layer runs the large router op.
    """
    from .layers import _mapping
    from .ops.moe import router_bf16x3_tiles as _tiles
    from .ops.moe.router_bf16x3_large import router_bf16x3_large

    moes = [
        moe
        for moe in (
            getattr(layer, "feed_forward", None) for layer in getattr(text_model, "layers", ())
        )
        if isinstance(getattr(moe, "_d8_router_ops", None), tuple)
        and moe._d8_router_ops[1] in (router_bf16x3_large, _tiles.router_bf16x3_tiles)
    ]
    sm = _device_sm()

    def install():
        if sm != _tiles.SM:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever router_tail_ctx is measured on "
                f"sm{_tiles.SM}, this is sm{sm}"
            )
        if not moes:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever router_tail_ctx cannot serve: no flat MoE layer "
                f"runs the large router op"
            )
        _tiles.set_sms(
            torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        )
        route = RouterTailCtxRoute()
        for moe in moes:
            moe._d8_router_tail_ctx = route
        return len(moes)

    return _dispatch.agreed_install(_mapping(text_model), install)


# ------------------------------------------------------------------------------------------------------- construct


def _device_sm() -> int:
    """The current GPU's SM number (``(10, 3)`` -> 103)."""
    major, minor = torch.cuda.get_device_capability()
    return 10 * major + minor


def construct_ctx_levers(
    text_model: Any, model_config: Any, plan: Any, environ: Mapping[str, str] = os.environ
) -> Tuple[str, ...]:
    """The ctx levers ``ENV`` names, on the adopted text model (after the plan's construct installers). Returns the
    names it installed or checked; logs one INFO line when any is named.

    Raises:
        ValueError: for an unknown lever, ``fuse_regbal`` named without ``context_fuse_fmha`` in the plan or on a GPU
            that does not serve the MMA K 64 build, or an installer's (agreed) refusal.
    """
    names = requested(environ)
    if not names:
        return ()
    if "finalize_skip" in names:  # refused before any lever installs
        if "finalize_c14" not in names:
            raise ValueError(f"{_dispatch.TAG} dep8 ctx lever finalize_skip needs finalize_c14")
    if "mi_head_split" in names and not ("context_mi_fmha" in names and "ctx_head_split" in names):
        raise ValueError(
            f"{_dispatch.TAG} dep8 ctx lever mi_head_split runs MI on ctx_head_split's owner and "
            f"helper calls: it needs "
            f"both context_mi_fmha and ctx_head_split named in {ENV} (named: {list(names)})"
        )
    done = []
    if "bf16_expert_tactics" in names:
        quant_config = getattr(model_config, "quant_config", None)
        indices = install_bf16_expert_tactics(text_model, quant_config)
        done.append("bf16_expert_tactics")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever bf16_expert_tactics: BF16-expert layers "
            f"{list(indices)} name the FlashInfer "
            f"BF16 MoE tactic {[(low, list(t)) for low, t in BF16_EXPERT_TACTICS]} (fewest dispatched rows, tactic)"
        )
    if "ctx_cute_experts" in names:
        from .kernels import ctx_cute_experts as _cute
        from .ops.moe import cute_experts_sm103 as _sm103

        count, local = install_ctx_cute_experts(text_model)
        done.append("ctx_cute_experts")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever ctx_cute_experts: {count} flat-chain layers ({local} "
            f"local experts) run the "
            f"CuTe chain {_sm103.ENTRY} (moe_sort tile {_sm103.TILE}, FC1 {list(_sm103.FC1_TACTIC)}, FC2 "
            f"{list(_sm103.FC2_TACTIC)}) at "
            f"{_cute.min_tokens_per_rank(256 // local)}..{_cute.MAX_TOKENS_PER_RANK} tokens per rank "
            + (
                f"(measured crossover {_cute.CROSSOVER_LOCAL_ROWS} local rows = "
                f"{_cute.MIN_TOKENS_PER_RANK} tokens per rank); "
                if 256 // local == 8
                else f"(EP{256 // local} measured crossover "
                f"{_cute.min_tokens_per_rank(256 // local)} tokens per rank); "
            )
            + "TRTLLM-Gen below; kernels compiled at construction"
        )
    if "finalize_c14" in names:
        count = install_finalize_c14(text_model)
        done.append("finalize_c14")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever finalize_c14: {count} finalize sites run the "
            f"C14 kernel in the sparse band"
        )
    if "finalize_skip" in names:
        count = install_finalize_skip(text_model)
        done.append("finalize_skip")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever finalize_skip: {count} flat-chain layers do not store the finalize rows "
            "without a local slot in stock-dispatched rounds (unfilled receive slots; every combine reads only "
            "topk_send_indices >= 0)"
        )
    if "fuse_regbal" in names:
        if "context_fuse_fmha" not in tuple(getattr(plan, "paths", ()) or ()):
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever fuse_regbal needs the context_fuse_fmha fast path"
            )
        from .kernels.context_fuse_fmha import route as _fuse_route

        served = _fuse_route.constants(_device_sm()).served_mma_k
        if served != 64:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever fuse_regbal is a register split of the MMA K 64 build; "
                f"sm{_device_sm()} serves MMA K {served}"
            )
        done.append("fuse_regbal")
    if "prep_vec" in names:
        count = install_prep_vec(text_model)
        done.append("prep_vec")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever prep_vec: {count} attention modules run "
            f"preattn_prep_vec (16-byte accesses "
            "above the kernel switch, bitwise the catalog preattn_prep)"
        )
    if "prep_gate_inplace" in names:
        if "prep_vec" not in names:
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever prep_gate_inplace needs the ctx lever prep_vec"
            )
        count = install_prep_gate_inplace(text_model)
        done.append("prep_gate_inplace")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever prep_gate_inplace: {count} attention modules hand the "
            f"norm-gate the gate in "
            "place (a view of the QKV projection; preattn_prep_vec writes no gate copy above its kernel switch)"
        )
    if "router_tiles" in names:
        from .ops.moe import router_bf16x3_tiles as _tiles

        count = install_router_tiles(text_model)
        done.append("router_tiles")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever router_tiles: the large router of {count} flat MoE layers runs "
            f"router_bf16x3_tiles at >= {_tiles.MIN_ROWS} rows (arms {list(_tiles.ARMS)} compiled; bitwise "
            "router_bf16x3_large)"
        )
    if "router_tail_ctx" in names:
        count = install_router_tail_ctx(text_model)
        done.append("router_tail_ctx")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever router_tail_ctx: {count} flat MoE layers run the router's split-K sum, "
            "scale, Torch-order top-8 and BF16 cast in one launch where the served split is 4 "
            "(bitwise the served chain)"
        )
    if "ctx_head_split" in names:
        install_ctx_head_split(text_model, model_config, plan)
        done.append("ctx_head_split")
    if "context_mi_fmha" in names:
        described = install_context_mi_fmha(text_model, plan)
        done.append("context_mi_fmha")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever context_mi_fmha: the global layers' context route runs the multi-instance "
            f"context FMHA on its certified domain where its cost model predicts a gain; {described}"
        )
    if "mi_head_split" in names:
        described = install_mi_head_split(text_model)
        done.append("mi_head_split")
        logger.info(f"{_dispatch.TAG} dep8 ctx lever mi_head_split: {described}")
    if "dwdp_kf_moe" in names:
        # ops/moe/kf_moe_dwdp (the kf_prefill_moe35 kernel at
        # 256 local experts with the served CUTEDSL FC1 arithmetic; bitwise per (token, slot) row; weights relaid at
        # load)
        from .ops.moe import kf_moe_dwdp as _kfm

        count = _kfm.install(text_model)
        done.append("dwdp_kf_moe")
        logger.info(
            f"{_dispatch.TAG} dep8 ctx lever dwdp_kf_moe: {count} CUTEDSL expert modules; eligible "
            f"NVFP4 SwiGLU layers are "
            "relaid into kf35p row order at load and run kf35p (moe_sort tile 256 + the kf_prefill_moe35 kernel "
            "with the served FC1 arithmetic) on every call; the BF16 expert layers keep their path"
        )
    logger.info(
        f"{_dispatch.TAG} dep8 ctx levers ({ENV}): named {list(names)}; installed / "
        f"checked {done} (CTX LEVER, not a fast path)"
    )
    return tuple(done)


# --------------------------------------------------------------------------------------------------- context_mi_fmha


def install_context_mi_fmha(text_model: Any, plan: Any) -> str:
    """``context_mi_fmha``: one ``kernels.context_mi_fmha.MiKernel`` (compiled, warmed, workspace reserved) on every
    global layer's FUSE context route; agreed over the TP group. Returns the installer's description (it names the
    certification).

    Raises:
        ValueError: without the context_fuse_fmha fast path, on a GPU MI is not certified for, or an agreed refusal.
    """
    if "context_fuse_fmha" not in tuple(getattr(plan, "paths", ()) or ()):
        raise ValueError(
            f"{_dispatch.TAG} dep8 ctx lever context_mi_fmha needs the context_fuse_fmha fast path"
        )
    from .kernels import context_mi_fmha as _mi
    from .layers import _attentions, _mapping

    attentions = [a for a in _attentions(text_model) if not a.is_sliding]
    sm = _device_sm()

    def install():
        try:
            return _mi.install(attentions, sm)
        except ValueError:
            raise
        except Exception as error:  # a compile / launch failure on this rank, agreed below
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever context_mi_fmha: the kernel did not "
                f"build or run: {error!r}"
            )

    return _dispatch.agreed_install(_mapping(text_model), install)


# ----------------------------------------------------------------------------------------------------- mi_head_split


def install_mi_head_split(text_model: Any) -> str:
    """``mi_head_split``: arm MI on ``ctx_head_split``'s owner and helper calls
    (``context_mi_fmha.install_head_split``: the helper form compiled and warmed with the dispatch modes off), agreed
    over the TP group. Needs both levers installed first (``construct_ctx_levers`` refuses the name otherwise)."""
    from .kernels import context_mi_fmha as _mi
    from .layers import _attentions, _mapping

    routes = [getattr(a, "_d8_ctx_fmha", None) for a in _attentions(text_model) if not a.is_sliding]
    kernels = {id(getattr(r, "mi", None)) for r in routes}
    runtime = getattr(text_model, "_d8_head_split", None)
    if (
        not routes
        or None in [getattr(r, "mi", None) for r in routes]
        or len(kernels) != 1
        or runtime is None
    ):
        raise ValueError(
            f"{_dispatch.TAG} dep8 ctx lever mi_head_split: context_mi_fmha / "
            f"ctx_head_split are not installed"
        )
    kernel = routes[0].mi

    def install():
        try:
            return _mi.install_head_split(kernel, runtime)
        except ValueError:
            raise
        except Exception as error:  # a compile / launch failure on this rank, agreed below
            raise ValueError(
                f"{_dispatch.TAG} dep8 ctx lever mi_head_split: the helper form did "
                f"not build or run: {error!r}"
            )

    return _dispatch.agreed_install(_mapping(text_model), install)


# ---------------------------------------------------------------------------------------------------- ctx_head_split


def install_ctx_head_split(text_model: Any, model_config: Any, plan: Any) -> Any:
    """``ctx_head_split``: the executor's per-step head-split plan
    (``RuntimeHooks.head_split``) runs on the 16 global layers' FUSE calls -- an owner keeps the KV heads 0 .. 15 - 2k
    of its split chunk and ships 2-head shares to helpers, which run them on a copy of the K / V and return O. Whole
    heads move through the same kernel, so the output is bitwise the unsplit call. Allocates
    the fabric receive / O buffers and the local gather staging here, at construction (before the KV memory profiling).
    Without a plan, or with a refused one, every step is today's path.

    Raises:
        ValueError: without the context_fuse_fmha fast path, attention DP, or MNNVL fabric memory.
    """
    if "context_fuse_fmha" not in tuple(getattr(plan, "paths", ()) or ()):
        raise ValueError(
            f"{_dispatch.TAG} dep8 ctx lever ctx_head_split needs the context_fuse_fmha fast path"
        )
    mapping = getattr(model_config, "mapping", None)
    if mapping is None or not getattr(mapping, "enable_attention_dp", False):
        raise ValueError(f"{_dispatch.TAG} dep8 ctx lever ctx_head_split needs attention DP")
    from . import toolchain as _toolchain

    if not _toolchain.mnnvl_available():
        raise ValueError(f"{_dispatch.TAG} dep8 ctx lever ctx_head_split needs MNNVL fabric memory")
    from .kernels.head_split import install as _install

    return _install(text_model, mapping)
