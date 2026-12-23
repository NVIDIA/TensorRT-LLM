# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's changes to the DFlash drafter's GEMMs and to the DFlash worker (``drafter_fc_shard``,
``fused_accept``, ``drafter_fixed_gemms``).

The drafter (``llm.draft_model``, a built-in ``DFlashForCausalLM``) and the
worker (``llm.spec_worker``, a built-in ``DFlashWorker``) are built by the
built-in speculative causal LM; the drafter's ``fc``, ``hidden_norm`` and
DFlash 2 convolutions exist only once its checkpoint has loaded. The shell
therefore calls ``install`` from ``load_draft_weights``, after the built-in
load returns and before any forward is captured. Every install changes
methods or re-classes modules in place; the module tree, the parameters and
their names stay the built-in ones, and nothing changes the drafter's
``dflash_forward`` (which another fast path may replace).

Each fast path reproduces a few lines of a built-in method:
``DFlashForCausalLM.project_target_hidden`` (``drafter_fc_shard``),
``DFlashWorker._sample_and_accept_draft_tokens_base`` and
``DFlashWorker._apply_force_accepted_tokens`` (``fused_accept``), and
``DFlashForCausalLM.precompute_context_kv`` (``drafter_fixed_gemms``). Installs check that the
class still runs those built-ins (no subclass overrides them) and that no
other fast path has already replaced the same method on the instance; a fast
path that finds either declines, leaving the built-in in place, and ``install``
raises with the reason: a selected fast path never runs as the built-in under
its name. The shell calls
``install`` from every load hook, so ``install`` logs a fast path only on the
call that changed something.

``drafter_fc_shard`` -- sharded ``fc``. ``project_target_hidden`` (``fc`` then
``hidden_norm``) runs on the rows of the five tapped target layers,
``[rows, 5 * 8192]``, which every rank holds: the ``K + 1`` rows per request of
a decode step, and every token of a prefill chunk. The built-in multiplies
them by the whole replicated ``[8192, 40960]`` BF16 weight on every rank
(671 MB per rank per call). Here each of the TP ranks multiplies by its own
``8192 / TP`` output rows of that weight (a view of the current ``fc.weight``
taken on every call, no copy) and the slices are gathered in rank order;
then the built-in ``hidden_norm``. The gather depends on the TP width:

* TP8 (two nodes of four): the eight ``[rows, 1024]`` slices go over the
  NVLink fabric with the built-in projection-gather kernel
  (``musespark_open_projection_gather.py``) on a workspace of its own. It is
  written for decode steps at batch 1, so calls of more than
  ``FC_SHARD_MAX_ROWS`` rows run the built-in method.
* TP4 (one node of four): the four ``[rows, 2048]`` slices are joined by the
  built-in NCCL all-gather (``tensorrt_llm._torch.distributed.allgather``),
  which takes any row count, so every call is sharded. With ``drafter_fc_inbox``
  calls of at most ``FC_INBOX_MAX_ROWS`` rows are gathered over the tray's
  NVLink by the built-in projection-gather kernel on a workspace of their own
  (``InboxGatherColumns``) instead, larger ones by the NCCL all-gather: the
  same bytes in the same order, and no queueing behind the step's other NCCL
  collectives on the shared communicator. ``drafter_fc_inbox_wide`` sizes that
  workspace for more rows and sets its program count (``WideProjectionGather``:
  the same kernel and inbox protocol on a larger allocation), so the decode steps
  of up to that many rows skip the NCCL all-gather too.

The rank's GEMM runs on the fixed low-M tactic listed for its shape
(``ops/gemm/fixed_low_m_gemm.py``) whether or not ``drafter_fixed_gemms`` is
selected, and on ``F.linear`` for the shapes no tactic lists. Each output
element is still one full-K dot product accumulated in fp32 and rounded
once, but possibly in another kernel's K order, so it can differ from the
built-in in the last bf16 place. Only the draft tokens can change: the
target model verifies every draft.

``fused_accept`` -- fused acceptance. The worker's
``_sample_and_accept_draft_tokens_base`` keeps the built-in target-token
sampler and replaces the torch chain behind it (strict acceptance plus the
``TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS`` override) with
``ops/spec/dflash_accept.py``: one launch instead of about twenty, bitwise
the same tokens and counts. It composes with another fast path's ``DFlashWorker``
subclass as long as that subclass leaves the acceptance methods alone.

``drafter_fixed_gemms`` -- the drafter's small GEMMs on fixed low-M tactics
(``ops/gemm/fixed_low_m_gemm.py``): the ten replicated convolution
coefficient projections (plain ``nn.Linear``, cuBLAS split-K plus a reduce
kernel), the fused context K/V projection (``F.linear``), and the TP-sharded
``qkv_proj`` / ``o_proj`` / ``gate_up_proj`` / ``down_proj`` (whose per-rank
autotuner choices differ between ranks). Same tactic on every rank; drafter
numerics only. The install reports every candidate call site it left
built-in, and why.
"""

from __future__ import annotations

import os
import types
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.models.modeling_dflash import DFlash2BlockConv, DFlashForCausalLM
from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod
from tensorrt_llm._torch.speculative import interface as _spec_interface
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.logger import logger

from .dispatch import LAUNCH_PDL
from .ops.gemm.fixed_low_m_gemm import (
    deep_stage_tactics,
    fixed_low_m_gemm,
    splitk_tactics,
    tactic_for,
    takes,
    wide_launch_tactics,
)
from .ops.spec.dflash_accept import (
    COUNTER_STRIDE,
    FORCE_FIXED,
    FORCE_FRACTIONAL,
    FORCE_NONE,
    MAX_REQUESTS,
    SLOT_STRIDE,
    dflash_accept,
)

#: The sharded ``fc`` path's row bound at TP8, where the fabric projection
#: gather serves decode steps at batch 1 (K + 1 <= 8 rows); larger calls
#: (prefill chunks, batched decode) run the built-in. TP4 has no row bound.
#: ``fc_shard_wide`` (``configure``) raises the TP8 bound to 64 rows (decode steps of up to eight
#: requests at K + 1 = 8). The fabric projection gather's workspace already allocates 128 rows per
#: call at TP8 (``_MAX_TOKENS``), so steps of 2..8 requests multiply each rank's [1024, 40960]
#: block of ``fc`` (84 MB) and gather the slices, instead of the whole replicated weight (671 MB,
#: 53-61 us on cuBLAS at the head of the context-K/V side chain). The rank's GEMM runs the fixed
#: low-M tactic listed for its row count (``fixed_low_m_gemm``, whose ``tep8_fc_wide`` entries keep
#: the 8-row cell's split_k, so a row's bits are its one-request bits), else ``F.linear`` on the
#: block. Not bitwise against the replicated cuBLAS GEMM (another K split); only draft tokens can
#: move. Larger calls (prefill chunks) still run the built-in.
FC_SHARD_MAX_ROWS = 8

#: ``fc_gather_programs`` (``configure``): N > 0 launches the TP8 fc gather (the built-in
#: ``_gather_columns`` kernel on the fc's own workspace) with N programs instead of the built-in's
#: 32, so a call of up to N * 256 / 512 rows is one tile per program (the kernel polls each peer's
#: slot once per tile, in sequence). The same bytes in the same places; every rank is configured
#: alike before the workspace's first call. 0 (the default) keeps the built-in's count.
TEP8_FC_GATHER_PROGRAMS = 0

#: ``fc_shard_prewarm`` (``configure``): ``install_sharded_fc`` prewarms the shard's BLAS handles
#: (``_prewarm_sharded_fc``). Off by default.
FC_SHARD_PREWARM = False


#: The most rows ``fc_shard_wide_rows`` may set: the fabric projection gather's per-call token
#: capacity at TP8 (``musespark_open_projection_gather._MAX_TOKENS``).
FC_SHARD_WIDE_MAX_ROWS = 128

#: LOWDENSE FCW512: ``MUSESPARK_OPEN_LOWDENSE_FC_TP8_ROWS`` (default 0 = off). With
#: ``tep8_fc_shard_wide`` on, TP8 calls of up to that many rows (136..512) take the sharded fc,
#: gathered on a ``WideProjectionGather`` of that many rows (TP8 opened under the knob only).
#: Same numerics class as the sharded fc below 128 rows (only draft tokens can move).
FC_TP8_WIDE_ROWS = int(os.environ.get("MUSESPARK_OPEN_LOWDENSE_FC_TP8_ROWS", "0") or 0)
if FC_TP8_WIDE_ROWS and not (136 <= FC_TP8_WIDE_ROWS <= 512 and FC_TP8_WIDE_ROWS % 8 == 0):
    raise ValueError(
        f"MUSESPARK_OPEN_LOWDENSE_FC_TP8_ROWS is 0 or 136..512 (multiple of 8), got {FC_TP8_WIDE_ROWS}"
    )


def configure(
    *,
    fc_shard_wide: bool = False,
    fc_shard_wide_rows: int = 64,
    fc_gather_programs: int = 0,
    fc_shard_prewarm: bool = False,
) -> None:
    """Set the sharded ``fc``'s TP8 row bound, its TP8 gather's program count and its prewarm.

    ``lever_settings.apply`` sets them from the model's plan before any install.

    Args:
        fc_shard_wide: TP8 calls of up to ``fc_shard_wide_rows`` rows take the sharded ``fc``
            (``FC_SHARD_MAX_ROWS``; off: 8).
        fc_shard_wide_rows: that bound (the lever's MAX_ROWS, 64 by default; up to
            ``FC_SHARD_WIDE_MAX_ROWS``). Above 64 rows (9..16 requests at K = 7) the rank's GEMM
            runs ``F.linear`` on its block (no fixed low-M tactic lists those rows), so a row's
            bits are not its one-request bits there; only draft tokens can move.
        fc_gather_programs: programs of the TP8 fc gather (``TEP8_FC_GATHER_PROGRAMS``; 0: the
            built-in's).
        fc_shard_prewarm: create the shard GEMM's BLAS handles (and at TP4 connect the gather) at
            install (``FC_SHARD_PREWARM``).

    Raises:
        ValueError: for a ``fc_shard_wide_rows`` outside 8..``FC_SHARD_WIDE_MAX_ROWS``.
    """
    global FC_SHARD_MAX_ROWS, TEP8_FC_GATHER_PROGRAMS, FC_SHARD_PREWARM
    rows = int(fc_shard_wide_rows)
    if not 8 <= rows <= FC_SHARD_WIDE_MAX_ROWS:
        raise ValueError(
            f"spec_worker: fc_shard_wide_rows {rows} is outside 8..{FC_SHARD_WIDE_MAX_ROWS}"
        )
    FC_SHARD_MAX_ROWS = rows if fc_shard_wide else 8
    if fc_shard_wide and FC_TP8_WIDE_ROWS:
        FC_SHARD_MAX_ROWS = FC_TP8_WIDE_ROWS
    TEP8_FC_GATHER_PROGRAMS = int(fc_gather_programs or 0)
    FC_SHARD_PREWARM = bool(fc_shard_prewarm)


#: The TP widths the sharded ``fc`` is written for: 8 gathers over the fabric
#: projection-gather workspace, 4 with the built-in NCCL all-gather.
FC_SHARD_WORLDS = (4, 8)

#: Output rows of ``fc`` per rank that the TP8 projection gather takes.
FC_SHARD_TP8_ROWS = 1024


def _gemm(
    x: torch.Tensor, weight: torch.Tensor, enable_pdl: bool, tactics: Optional[dict] = None
) -> torch.Tensor:
    """``x @ weight.T`` on the fixed low-M tactic ``tactics`` lists for the shape, else ``F.linear``.

    ``tactics`` is the table of the drafter's TP size (``splitk_tactics``); the
    device's TP8 one when None.
    """
    if takes(x, weight):
        tactic = tactic_for(x.shape[0], x.shape[1], weight.shape[0], tactics)
        if tactic is not None:
            return fixed_low_m_gemm(x, weight, tactic, enable_pdl)
    return F.linear(x, weight)


def _listed(in_features: int, out_features: int, tactics: dict) -> bool:
    """Whether ``tactics`` lists a tactic for a ``[out_features, in_features]`` weight."""
    return any((k, n) == (in_features, out_features) for _, k, n in tactics)


def _bound_to(bound, function: Callable) -> bool:
    """Whether ``bound`` (an instance attribute, or None) is ``function`` bound as a method."""
    return isinstance(bound, types.MethodType) and bound.__func__ is function


def _describe(bound) -> str:
    function = getattr(bound, "__func__", bound)
    module = getattr(function, "__module__", None) or "?"
    return f"{module}.{getattr(function, '__qualname__', type(function).__name__)}"


# --------------------------------------------------------------------------
# drafter_fc_shard: sharded fc
# --------------------------------------------------------------------------
@dataclass
class ShardedFc:
    """What the sharded ``fc`` path holds: this rank's block of ``fc`` output rows and its gather.

    The weight rows themselves are taken from the drafter's ``fc`` on every
    call, as the built-in reads ``self.fc``: the DFlash loader builds a new
    ``fc`` on each load, so a stored view would outlive a reload.
    """

    rank: int
    rows: int
    gather: object
    enable_pdl: bool
    #: TP width the ``fc`` is sharded over.
    world: int = 8
    #: Largest call the gather takes, or None for any row count (default: the configured bound).
    max_rows: Optional[int] = field(default_factory=lambda: FC_SHARD_MAX_ROWS)


class AllGatherColumns:
    """The TP4 gather of the sharded ``fc``: the built-in NCCL all-gather, slices joined by columns.

    Takes any row count. Every rank of the TP group makes the matching call
    with the same row count, as for every other collective of the step.
    """

    def __init__(self, mapping) -> None:
        self.mapping = mapping

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        from tensorrt_llm._torch.distributed import allgather

        return allgather(local, self.mapping, dim=-1)


#: Rows a TP4 ``drafter_fc_inbox`` call gathers over the projection-gather workspace (its
#: allocation's token capacity); larger calls take the NCCL all-gather.
FC_INBOX_MAX_ROWS = 128
#: The most rows a ``drafter_fc_inbox_wide`` workspace may hold: 64 requests at K = 7.
FC_INBOX_WIDE_MAX_ROWS = 512


class WideProjectionGather:
    """The built-in projection-gather kernel and inbox protocol on a workspace of
    ``max_rows`` rows (the built-in allocation holds 128) and ``programs`` CTAs.

    The kernel (``musespark_open_projection_gather._gather_columns``) takes the inbox
    size (``SLOT_WORDS``) and the program count as arguments: every program stores its
    words of the rank's slice into slot ``rank`` of every peer's inbox, tagged with the
    program's epoch, polls the same words of every peer's slot in its own inbox, writes
    them to the output in rank order and retires them. A program waits only on the same
    program of the peers, which publishes before it polls, so with programs dispatched in
    grid order every call completes; the double-buffered slots alternate per program as
    in the built-in workspace. The output is the slices joined by columns in rank order,
    the bytes of the NCCL all-gather. Calls must form one ordered chain on every rank with
    the same shapes, as for the built-in workspace.
    """

    def __init__(self, mapping, max_rows: int, programs: Optional[int] = None) -> None:
        from tensorrt_llm._mnnvl_utils import MnnvlMemory
        from tensorrt_llm._torch.distributed.communicator import Distributed
        from tensorrt_llm._torch.models import musespark_open_projection_gather as _pg

        worlds = (4, 8) if FC_TP8_WIDE_ROWS else (4,)
        if mapping.tp_size not in worlds or mapping.enable_attention_dp or mapping.cp_size != 1:
            raise ValueError("WideProjectionGather serves TP4 without attention DP or CP")
        if not all(Distributed.get(mapping).tp_allgather(MnnvlMemory.supports_mnnvl())):
            raise ValueError("WideProjectionGather requires NVLink on every TP rank")
        MnnvlMemory.initialize()
        self._kernel = _pg._gather_columns
        self.mapping = mapping
        self.world = mapping.tp_size
        self.max_rows = int(max_rows)
        self.device = torch.cuda.current_device()
        self.programs = int(programs or _pg._PROGRAMS)
        self.slot_words = self.max_rows * (_pg._MAX_COLUMNS // self.world) // 2
        self.data_owner = _pg._ProjectionMnnvlMemory(
            mapping, 2 * self.world * self.slot_words * _pg._PAYLOAD_WORD_BYTES
        )
        record = type(self.data_owner).allocated_map[self.data_owner.ptr]
        if record.comm_size != self.world or record.comm_rank != mapping.tp_rank:
            raise RuntimeError("WideProjectionGather allocation does not match the TP group")
        self.data = self.data_owner.as_torch_strided_tensor(torch.int64)
        self.data[mapping.tp_rank].zero_()
        self.counters = torch.zeros(self.programs, dtype=torch.uint64, device="cuda")
        torch.cuda.synchronize()
        Distributed.get(mapping).tp_allgather(True)

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """Gather contiguous BF16 ``[M, N / TP]`` columns (``M <= max_rows``) in rank order."""
        if not (
            local.is_cuda
            and local.device.index == self.device
            and local.dtype == torch.bfloat16
            and local.ndim == 2
            and local.is_contiguous()
            and 1 <= local.shape[0] <= self.max_rows
            and local.shape[1] in (4096 // self.world, 8192 // self.world)
        ):
            raise ValueError("Unsupported projection gather tensor contract")
        output = torch.empty(
            (local.shape[0], local.shape[1] * self.world), dtype=local.dtype, device=local.device
        )
        self._kernel[(self.programs,)](
            local.view(torch.int32),
            self.data,
            self.counters,
            output.view(torch.int32),
            self.data.stride(0),
            self.slot_words,
            self.mapping.tp_rank,
            self.world,
            local.shape[1] // 2,
            local.numel() // 2,
            self.programs,
            256,
            num_warps=4,
        )
        return output


class InboxGatherColumns:
    """The TP4 gather of the sharded ``fc`` over the tray's NVLink (``drafter_fc_inbox``).

    Calls of 1..``max_rows`` contiguous BF16 rows (``FC_INBOX_MAX_ROWS``, or
    ``drafter_fc_inbox_wide``'s MAX_ROWS) go through the built-in projection-gather kernel
    on this gather's own workspace, any other call through the NCCL all-gather
    (``AllGatherColumns``). Both join the slices by columns in rank order, so the output
    is the same bytes. Every rank makes the same calls with the same row counts, and the
    drafter's calls are ordered on the CUDA streams (the context-K/V fork's side chain
    joins the main stream before the next call), as the workspace requires.
    """

    def __init__(
        self, mapping, max_rows: Optional[int] = None, programs: Optional[int] = None
    ) -> None:
        from tensorrt_llm._torch.models.musespark_open_projection_gather import (
            ProjectionGatherWorkspace,
        )

        self.max_rows = FC_INBOX_MAX_ROWS if max_rows is None else int(max_rows)
        if not FC_INBOX_MAX_ROWS <= self.max_rows <= FC_INBOX_WIDE_MAX_ROWS:
            raise ValueError(
                f"[musespark_open] drafter_fc_inbox holds {FC_INBOX_MAX_ROWS}.."
                f"{FC_INBOX_WIDE_MAX_ROWS} rows, not {self.max_rows}"
            )
        if self.max_rows > FC_INBOX_MAX_ROWS or programs is not None:
            self.workspace = WideProjectionGather(mapping, self.max_rows, programs)
        else:
            self.workspace = ProjectionGatherWorkspace(mapping)
        self.fallback = AllGatherColumns(mapping)

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        if (
            local.dim() == 2
            and 1 <= local.shape[0] <= self.max_rows
            and local.dtype == torch.bfloat16
            and local.is_contiguous()
        ):
            return self.workspace.gather(local)
        return self.fallback.gather(local)


def sharded_project_target_hidden(
    self: DFlashForCausalLM, hidden_states: torch.Tensor
) -> torch.Tensor:
    """The built-in ``project_target_hidden`` with ``fc`` column-sharded over the TP group.

    Bound to the drafter as ``project_target_hidden`` by ``install_sharded_fc``.
    Calls of more rows than the gather takes (``ShardedFc.max_rows``), or
    operands it does not take, run the built-in method. Every rank sees the
    same row count and holds the same ``fc`` shapes, so every rank takes the
    same branch and the gather's call order stays identical across ranks.
    """
    state: Optional[ShardedFc] = self.__dict__.get("_fc_shard")
    weight = self.fc.weight
    x = hidden_states.to(weight.dtype)
    if (
        state is None
        or self.fc.bias is not None
        or x.dim() != 2
        or x.shape[0] < 1
        or (state.max_rows is not None and x.shape[0] > state.max_rows)
        or x.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or tuple(weight.shape) != (state.rows * state.world, x.shape[1])
    ):
        return DFlashForCausalLM.project_target_hidden(self, hidden_states)
    begin = state.rank * state.rows
    shard = weight.detach()[begin : begin + state.rows]
    local = _gemm(x.contiguous(), shard, state.enable_pdl)
    return self.hidden_norm(state.gather.gather(local))


def sharded_fc_unsupported_reason(draft_model: nn.Module, mapping) -> Optional[str]:
    """Why the sharded ``fc`` cannot stand in for this drafter's projection, or None."""
    if not isinstance(draft_model, DFlashForCausalLM):
        return f"not a DFlashForCausalLM ({type(draft_model).__name__})"
    if type(draft_model).project_target_hidden is not DFlashForCausalLM.project_target_hidden:
        return f"{type(draft_model).__name__} overrides project_target_hidden"
    fc = getattr(draft_model, "fc", None)
    if (
        not isinstance(fc, nn.Linear)
        or fc.bias is not None
        or not hasattr(draft_model, "hidden_norm")
    ):
        return "the drafter has no bias-free fc + hidden_norm"
    if fc.weight.dtype != torch.bfloat16 or not fc.weight.is_contiguous():
        return f"fc.weight is {fc.weight.dtype}, contiguous={fc.weight.is_contiguous()}"
    world = getattr(mapping, "tp_size", None)
    if mapping is None or world not in FC_SHARD_WORLDS:
        widths = " or ".join(map(str, FC_SHARD_WORLDS))
        return f"TP size is {world}, the gathers are written for {widths}"
    if getattr(mapping, "enable_attention_dp", False) or getattr(mapping, "cp_size", 1) != 1:
        return "attention DP or context parallelism"
    if fc.weight.shape[0] % world:
        return f"fc has {fc.weight.shape[0]} outputs, not a multiple of TP {world}"
    if world == 8 and fc.weight.shape[0] // world != FC_SHARD_TP8_ROWS:
        return (
            f"fc has {fc.weight.shape[0]} outputs; "
            f"the TP8 gather takes {FC_SHARD_TP8_ROWS} per rank"
        )
    return None


def sharded_fc_installed(draft_model: nn.Module) -> bool:
    """Whether ``install_sharded_fc`` has bound the sharded path, with its state, on ``draft_model``."""
    return _bound_to(
        draft_model.__dict__.get("project_target_hidden"), sharded_project_target_hidden
    ) and isinstance(draft_model.__dict__.get("_fc_shard"), ShardedFc)


def install_sharded_fc(
    draft_model: nn.Module, mapping, enable_pdl: bool, gather=None
) -> Optional[str]:
    """Bind ``sharded_project_target_hidden`` on the drafter; return None when installed, else why not.

    ``gather`` is the projection-gather workspace to use; by default one is
    built here (a TP-collective allocation: every rank must call this).
    Idempotent: a repeated install (the shell installs after every drafter
    load) keeps the bound method and its workspace, and the next call reads
    the newly loaded ``fc``. If a reload left a drafter this path does not
    cover, the built-in method is put back. Declines when another feature has
    already replaced ``project_target_hidden`` on the instance.
    """
    reason = sharded_fc_unsupported_reason(draft_model, mapping)
    bound = draft_model.__dict__.get("project_target_hidden")
    ours = _bound_to(bound, sharded_project_target_hidden)
    if reason is not None:
        if ours:
            del draft_model.project_target_hidden
            draft_model.__dict__.pop("_fc_shard", None)
        return reason
    if bound is not None and not ours:
        return f"project_target_hidden is already replaced on this drafter by {_describe(bound)}"
    state: Optional[ShardedFc] = draft_model.__dict__.get("_fc_shard")
    if ours and state is not None:
        state.enable_pdl = enable_pdl
        return None
    world = mapping.tp_size
    if gather is None and world == 8 and FC_TP8_WIDE_ROWS and FC_SHARD_MAX_ROWS > 128:
        try:
            gather = WideProjectionGather(
                mapping, FC_SHARD_MAX_ROWS, TEP8_FC_GATHER_PROGRAMS or 128
            )
        except ValueError as exc:  # raised alike on every rank (it all-gathers the check)
            return f"wide TP8 projection gather unavailable: {exc}"
        logger.info(
            f"[musespark_open] LOWDENSE FCW512: TP8 sharded fc up to {FC_SHARD_MAX_ROWS} rows, "
            f"gather WideProjectionGather({FC_SHARD_MAX_ROWS} rows, {gather.programs} programs) "
            f"rank {mapping.tp_rank}"
        )
    if gather is None and world == 8:
        from tensorrt_llm._torch.models.musespark_open_projection_gather import (
            ProjectionGatherWorkspace,
        )

        try:
            gather = ProjectionGatherWorkspace(mapping)
        except ValueError as exc:  # raised alike on every rank (it all-gathers the check)
            return f"projection gather unavailable: {exc}"
        if TEP8_FC_GATHER_PROGRAMS > 0 and TEP8_FC_GATHER_PROGRAMS != gather.programs:
            # Per-program epochs and slots: a fresh counter per program, before the workspace's first call.
            gather.programs = TEP8_FC_GATHER_PROGRAMS
            gather.counters = torch.zeros(
                TEP8_FC_GATHER_PROGRAMS, dtype=torch.uint64, device="cuda"
            )
    elif gather is None:
        gather = AllGatherColumns(mapping)
    draft_model._fc_shard = ShardedFc(
        rank=mapping.tp_rank,
        rows=draft_model.fc.weight.shape[0] // world,
        gather=gather,
        enable_pdl=enable_pdl,
        world=world,
        max_rows=FC_SHARD_MAX_ROWS if world == 8 else None,
    )
    draft_model.project_target_hidden = types.MethodType(sharded_project_target_hidden, draft_model)
    if FC_SHARD_PREWARM:
        _prewarm_sharded_fc(draft_model._fc_shard, draft_model.fc.weight)
    return None


#: The prewarm (``fc_shard_prewarm``) prevents a context-worker hang: the sharded ``fc``'s
#: ``F.linear`` was the first cuBLAS call of the executor's worker thread, which PyTorch serves with
#: a thread-local handle created lazily (``cublasCreate``, device memory outside the caching
#: allocator). On a disaggregated context worker that first call came after the KV pool (0.8 of the
#: free memory) and the transceiver's 2 x 5120 MiB kv-bounce buffers had left rank 0 without room
#: for it: CUBLAS_STATUS_ALLOC_FAILED on rank 0 only, the step diverged and HangDetector killed the
#: ranks. With it on, the install (model build: before the memory profile, the KV pool and the
#: transceiver) runs the shard's GEMM on a short-lived thread -- creating the cuBLAS and cuBLASLt
#: handles, which PyTorch returns to its per-device pool when that thread exits, so the worker
#: thread later reserves them instead of calling cublasCreate -- and, where the gather takes any
#: row count (TP4: ``max_rows`` None), one 1024-row gather (collective: every rank installs), so
#: the NCCL all-gather's lazily connected resources exist too. TP8's fabric gather takes at most
#: ``max_rows`` rows and connects nothing lazily; larger TP8 calls run the built-in ``fc``. Same
#: kernels, same values: nothing the step computes changes.
def _prewarm_sharded_fc(state: "ShardedFc", weight: torch.Tensor) -> None:
    import threading

    device = weight.device
    k = weight.shape[1]
    errors = []

    def work() -> None:
        try:
            torch.cuda.set_device(device)
            w = torch.zeros(state.rows, k, dtype=weight.dtype, device=device)
            bias = torch.zeros(state.rows, dtype=weight.dtype, device=device)
            for rows in (1, 8, 128, 1024):
                x = torch.zeros(rows, k, dtype=weight.dtype, device=device)
                F.linear(x, w)  # the shard GEMM's cuBLAS path (handle + this stream's workspace)
                F.linear(x, w, bias)  # the cuBLASLt (bias epilogue) path's handle
            torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=work, name="musespark-fc-shard-prewarm", daemon=True)
    thread.start()
    thread.join()
    if errors:
        logger.warning(f"[musespark_open] fc shard prewarm: BLAS prewarm failed: {errors[0]!r}")
    connected = state.max_rows is None
    if connected:
        try:
            # above the NVLink inbox's 128 rows: the NCCL all-gather the prefill chunks take (its runtime connect)
            state.gather.gather(torch.zeros(1024, state.rows, dtype=weight.dtype, device=device))
            torch.cuda.synchronize(device)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[musespark_open] fc shard prewarm: gather prewarm failed: {exc!r}")
    gathered = (
        " and the gather connected"
        if connected
        else f" (the gather takes at most {state.max_rows} rows: none to connect)"
    )
    logger.info(
        "[musespark_open] fc shard prewarm: cuBLAS / cuBLASLt handles created on a pooled thread"
        f"{gathered} at install (rank {state.rank}, shard [{state.rows}, {k}], {type(state.gather).__name__})"
    )


# --------------------------------------------------------------------------
# fused_accept: fused acceptance
# --------------------------------------------------------------------------
class FusedAcceptDFlashWorker(DFlashWorker):
    """The built-in ``DFlashWorker`` with strict acceptance + forced override in one launch.

    Never constructed: ``install_fused_accept`` re-classes the worker, as this
    class or as a class derived from this one and the worker's own
    ``DFlashWorker`` subclass. Only ``_sample_and_accept_draft_tokens_base``
    changes, and only for uniform verify blocks of at most ``MAX_REQUESTS``
    requests; anything else runs the built-in method.
    """

    def _force_plan(self, runtime_draft_len: int, spec_metadata) -> tuple[int, int, int, float]:
        """The built-in ``_apply_force_accepted_tokens`` branches, as (mode, base, max, frac)."""
        rate = self.force_num_accepted_tokens
        if rate == 0.0:
            return FORCE_NONE, 0, 0, 0.0
        if spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing():
            return FORCE_NONE, 0, 0, 0.0  # eager warmup: no override
        int_part = int(rate)
        frac_part = rate - int_part
        max_total = runtime_draft_len + 1
        base_total = min(int_part + 1, max_total)
        if frac_part > 0.0 and base_total < max_total:
            return FORCE_FRACTIONAL, base_total, max_total, frac_part
        return FORCE_FIXED, base_total, max_total, 0.0

    def _sample_and_accept_draft_tokens_base(
        self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ):
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        num_gens = batch_size - num_contexts
        if (
            spec_metadata is None
            or spec_metadata.is_ragged_verify
            or not logits.is_cuda
            or draft_tokens.dim() != 2
            or draft_tokens.shape[0] != num_gens
            or not 1 <= draft_tokens.shape[1] <= 63
            or draft_tokens.stride(-1) != 1
            or draft_tokens.dtype.is_floating_point
            or batch_size > MAX_REQUESTS
            or logits.shape[0] != num_contexts + num_gens * (draft_tokens.shape[1] + 1)
        ):
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        runtime_draft_len = draft_tokens.shape[1]
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        mode, base_total, max_total, frac = self._force_plan(runtime_draft_len, spec_metadata)
        pool = counter = None
        if mode == FORCE_FRACTIONAL:
            self._ensure_force_accept_rng_state(logits.device)
            pool, counter = self._force_accept_rng_pool, self._force_accept_rng_counter
        return dflash_accept(
            target_tokens.reshape(-1),
            draft_tokens,
            num_contexts,
            mode,
            base_total,
            max_total,
            frac,
            pool,
            counter,
        )


#: Worker methods ``FusedAcceptDFlashWorker`` reproduces or relies on; a worker
#: class that overrides any of them is left alone.
ACCEPT_METHODS = (
    "_sample_and_accept_draft_tokens_base",
    "_apply_force_accepted_tokens",
    "_ensure_force_accept_rng_state",
)

#: ``FusedAcceptDFlashWorker`` combined with another feature's worker class, by that class.
_COMPOSED_WORKERS: dict[type, type] = {}


def fused_accept_unsupported_reason(spec_worker) -> Optional[str]:
    """Why ``FusedAcceptDFlashWorker`` cannot stand in for this worker's acceptance, or None."""
    if not isinstance(spec_worker, DFlashWorker):
        return f"the spec worker is {type(spec_worker).__name__}, not a DFlashWorker"
    cls = type(spec_worker)
    for name in ACCEPT_METHODS:
        if getattr(cls, name) is not getattr(DFlashWorker, name):
            return f"the spec worker class {cls.__name__} overrides {name}"
        if name in vars(spec_worker):
            return (
                f"{name} is already replaced on this worker by {_describe(vars(spec_worker)[name])}"
            )
    builtin = (
        _spec_interface._FORCE_ACCEPT_RNG_COUNTER_STRIDE,
        _spec_interface._FORCE_ACCEPT_RNG_SLOT_STRIDE,
    )
    if builtin != (COUNTER_STRIDE, SLOT_STRIDE):
        return f"the built-in forced-acceptance strides are {builtin}, not {(COUNTER_STRIDE, SLOT_STRIDE)}"
    return None


def install_fused_accept(spec_worker) -> Optional[str]:
    """Re-class the DFlash worker to run ``FusedAcceptDFlashWorker``'s acceptance; None when installed.

    A built-in ``DFlashWorker`` becomes a ``FusedAcceptDFlashWorker``. A
    worker another feature has already re-classed to its own ``DFlashWorker``
    subclass becomes a class derived from both (this one first), provided
    that subclass overrides none of ``ACCEPT_METHODS``. Idempotent.
    """
    if isinstance(spec_worker, FusedAcceptDFlashWorker):
        return None
    reason = fused_accept_unsupported_reason(spec_worker)
    if reason is not None:
        return reason
    cls = type(spec_worker)
    if cls is DFlashWorker:
        spec_worker.__class__ = FusedAcceptDFlashWorker
        return None
    composed = _COMPOSED_WORKERS.get(cls)
    if composed is None:
        composed = type(
            f"FusedAccept{cls.__name__}",
            (FusedAcceptDFlashWorker, cls),
            {
                "__module__": __name__,
                "__doc__": f"``{cls.__qualname__}`` with ``FusedAcceptDFlashWorker``'s acceptance.",
            },
        )
        _COMPOSED_WORKERS[cls] = composed
    spec_worker.__class__ = composed
    return None


# --------------------------------------------------------------------------
# drafter_fixed_gemms: fixed-tactic drafter GEMMs
# --------------------------------------------------------------------------
class FixedTacticProjection(nn.Linear):
    """A plain ``nn.Linear`` (no bias) whose listed shapes run ``fixed_low_m_gemm``.

    Never constructed: ``install_fixed_tactic_gemms`` re-classes the
    convolutions' built-in ``kernel_projection``. ``_fixed_gemm_pdl`` and
    ``_fixed_gemm_tactics`` (the drafter TP size's table) are set then.
    """

    #: ``drafter_gemm_pin``: the pins its install attached, or None.
    _drafter_gemm_pins = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.bias is None and input.dim() == 2:
            pins = self._drafter_gemm_pins
            if pins is not None:
                out = pins.run(input, self.weight)
                if out is not None:
                    return out
            return _gemm(input, self.weight, self._fixed_gemm_pdl, self._fixed_gemm_tactics)
        return super().forward(input)


class FixedTacticLinearMethod(UnquantizedLinearMethod):
    """The built-in unquantized linear method; bias-free listed shapes run ``fixed_low_m_gemm``.

    Installed per module (a fresh instance each) on the drafter's BF16 TP
    ``Linear`` modules. The fixed GEMM takes the slot of the built-in's low-M
    dispatcher, and like it stays out of the way of a module on the custom
    cuBLAS GEMM (whose output may have to live in an NCCL symmetric-memory
    window). Every other path (weights, bias, unlisted shapes, more than 32
    rows) is the built-in method's.
    """

    #: ``drafter_gemm_pin``: the pins its install attached, or None.
    _drafter_gemm_pins = None

    def __init__(self, enable_pdl: bool, tactics: Optional[dict] = None) -> None:
        super().__init__()
        self.enable_pdl = enable_pdl
        #: The tactic table of the drafter's TP size (``splitk_tactics``; the device's
        #: TP8 one when None).
        self.tactics = splitk_tactics() if tactics is None else tactics

    def tactic_for(self, m: int, k: int, n: int):
        """The fixed tactic this method runs a ``[m, k] x [n, k]^T`` call on, or None."""
        return tactic_for(m, k, n, self.tactics)

    def apply(self, module, input, bias):
        if (
            bias is None
            and isinstance(input, torch.Tensor)
            and input.dim() >= 2
            and not getattr(module, "use_custom_cublas_mm", False)
        ):
            x = input.reshape(-1, input.shape[-1])
            if takes(x, module.weight):
                tactic = self.tactic_for(x.shape[0], x.shape[1], module.weight.shape[0])
                if tactic is not None:
                    out = fixed_low_m_gemm(x, module.weight, tactic, self.enable_pdl)
                    return out.view(*input.shape[:-1], module.weight.shape[0])
            pins = self._drafter_gemm_pins
            # The pins match the built-in F.linear only; a module on the CuTe DSL BF16 GEMM
            # keeps its own kernel.
            if pins is not None and not getattr(module, "use_cute_dsl_bf16_gemm", False):
                out = pins.run(x, module.weight)
                if out is not None:
                    return out.view(*input.shape[:-1], module.weight.shape[0])
        return super().apply(module, input, bias)


def fixed_tactic_precompute_context_kv(
    self: DFlashForCausalLM, projected_hidden: torch.Tensor, positions: torch.Tensor
):
    """The built-in ``precompute_context_kv`` with its fused K/V GEMM on the fixed tactic.

    Bound to the drafter as ``precompute_context_kv`` by
    ``install_fixed_tactic_gemms``; written out line for line from the
    built-in ``DFlashForCausalLM.precompute_context_kv``, the GEMM call being
    the one change.
    """
    if self._fused_kv_weight is None:
        self._build_fused_kv_buffers()
    if self._fused_kv_bias is not None:
        return DFlashForCausalLM.precompute_context_kv(self, projected_hidden, positions)
    N = projected_hidden.shape[0]
    L = self._num_attn_layers
    nkv = self._num_kv_heads
    hd = self._head_dim
    weight_dtype = self._fused_kv_weight.dtype
    if getattr(self, "_input_ln_eps", None) is not None:
        ph = projected_hidden.float()
        ph = ph * torch.rsqrt(ph.pow(2).mean(-1, keepdim=True) + self._input_ln_eps)
        projected_hidden = ph.to(weight_dtype)
    elif projected_hidden.dtype != weight_dtype:
        projected_hidden = projected_hidden.to(weight_dtype)

    kv_flat = _gemm(
        projected_hidden, self._fused_kv_weight, self._fixed_gemm_pdl, self._fixed_gemm_tactics
    )
    kv = kv_flat.view(N, L, 2, nkv, hd)
    k = kv[:, :, 0].contiguous()
    v = kv[:, :, 1].contiguous()

    if self._k_norm_stacked is not None:
        k = F.rms_norm(k, (hd,), eps=self._k_norm_eps)
        k = k * self._k_norm_stacked.view(1, L, 1, hd)

    self._fused_rope_inplace(k.view(N * L, nkv * hd), positions, N, L)
    return k, v


@dataclass(frozen=True)
class FixedTacticSites:
    """What ``install_fixed_tactic_gemms`` found: call sites on fixed tactics, and why the rest are not.

    ``changed`` counts the sites this call moved onto a fixed tactic (0 on a
    repeated install); it is left out of the comparison, which describes the
    drafter's state.
    """

    installed: int
    declined: tuple[str, ...] = ()
    changed: int = field(default=0, compare=False)


def _projection_reason(proj: nn.Module, tactics: dict) -> Optional[str]:
    if type(proj) not in (nn.Linear, FixedTacticProjection):
        return f"is {type(proj).__name__}, not a plain nn.Linear"
    if proj.bias is not None:
        return "has a bias"
    if proj.weight.dtype != torch.bfloat16:
        return f"weight is {proj.weight.dtype}"
    if not _listed(proj.in_features, proj.out_features, tactics):
        return f"no fixed tactic for a [{proj.out_features}, {proj.in_features}] weight"
    return None


def _linear_reason(module: Linear, tactics: dict) -> Optional[str]:
    method = module.quant_method
    if type(method) is not UnquantizedLinearMethod:
        return f"quant method is {type(method).__name__}"
    if module.weight.dtype != torch.bfloat16:
        return f"weight is {module.weight.dtype}"
    if module.bias is not None:
        return "has a bias"
    if getattr(module, "use_custom_cublas_mm", False):
        return "runs the custom cuBLAS GEMM (output may live in an NCCL window)"
    out_features, in_features = module.weight.shape
    if not _listed(in_features, out_features, tactics):
        return f"no fixed tactic for a [{out_features}, {in_features}] weight"
    return None


def _context_kv_reason(draft_model: DFlashForCausalLM) -> Optional[str]:
    if type(draft_model).precompute_context_kv is not DFlashForCausalLM.precompute_context_kv:
        return f"{type(draft_model).__name__} overrides precompute_context_kv"
    bound = draft_model.__dict__.get("precompute_context_kv")
    if bound is not None and not _bound_to(bound, fixed_tactic_precompute_context_kv):
        return f"precompute_context_kv is already replaced on this drafter by {_describe(bound)}"
    return None


def install_fixed_tactic_gemms(
    draft_model: nn.Module, enable_pdl: bool, tactics: Optional[dict] = None
) -> FixedTacticSites:
    """Put the drafter's small GEMMs on fixed tactics; return which call sites changed and which not.

    ``tactics`` is the table of the drafter's TP size (``splitk_tactics``; the
    device's TP8 one when None). Idempotent. The candidates are the DFlash 2 convolutions'
    ``kernel_projection`` (``nn.Linear``), the decoder layers' ``Linear``
    modules, and the fused context K/V GEMM of ``precompute_context_kv``. A
    candidate changes only if it is still the built-in (class, quant method,
    method binding), bias-free BF16, and its shape has a listed tactic;
    every other candidate is reported in ``declined`` with the reason.
    """
    tactics = splitk_tactics() if tactics is None else tactics
    if not isinstance(draft_model, DFlashForCausalLM):
        return FixedTacticSites(0, (f"not a DFlashForCausalLM ({type(draft_model).__name__})",))
    installed, changed, declined = 0, 0, []
    for kind in ("attention_convs", "mlp_convs"):
        for index, conv in enumerate(getattr(draft_model, kind, None) or ()):
            where = f"{kind}.{index}"
            if not isinstance(conv, DFlash2BlockConv):
                declined.append(f"{where} is {type(conv).__name__}, not a DFlash2BlockConv")
                continue
            proj = conv.kernel_projection
            reason = _projection_reason(proj, tactics)
            if reason is not None:
                declined.append(f"{where}.kernel_projection {reason}")
                continue
            if type(proj) is nn.Linear:
                proj.__class__ = FixedTacticProjection
                changed += 1
            proj._fixed_gemm_pdl = enable_pdl
            proj._fixed_gemm_tactics = tactics
            installed += 1
    for name, module in draft_model.model.layers.named_modules():
        if not isinstance(module, Linear):
            continue
        method = module.quant_method
        if type(method) is FixedTacticLinearMethod:
            method.enable_pdl = enable_pdl
            method.tactics = tactics
            installed += 1
            continue
        reason = _linear_reason(module, tactics)
        if reason is not None:
            declined.append(f"model.layers.{name} {reason}")
            continue
        module.quant_method = FixedTacticLinearMethod(enable_pdl, tactics)
        installed += 1
        changed += 1
    reason = _context_kv_reason(draft_model)
    if reason is not None:
        declined.append(f"context K/V GEMM: {reason}")
    else:
        draft_model._fixed_gemm_pdl = enable_pdl
        draft_model._fixed_gemm_tactics = tactics
        if not _bound_to(
            draft_model.__dict__.get("precompute_context_kv"), fixed_tactic_precompute_context_kv
        ):
            draft_model.precompute_context_kv = types.MethodType(
                fixed_tactic_precompute_context_kv, draft_model
            )
            changed += 1
        installed += 1
    return FixedTacticSites(installed, tuple(declined), changed)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def install(
    draft_model: Optional[nn.Module],
    spec_worker,
    mapping,
    fc_shard: bool,
    fused_accept: bool,
    fixed_gemms: bool,
    fc_inbox: bool = False,
    fc_inbox_rows: Optional[int] = None,
    fc_inbox_programs: Optional[int] = None,
) -> None:
    """Install the drafter worker fast paths asked for on the drafter and the worker.

    ``fc_shard`` (``drafter_fc_shard``) column-shards the drafter's fc (at TP4 with
    ``fc_inbox``, ``drafter_fc_inbox``, its decode-size calls gathered over the tray's
    NVLink: ``InboxGatherColumns``, on ``fc_inbox_rows`` rows and ``fc_inbox_programs``
    programs with ``drafter_fc_inbox_wide``, else the built-in workspace), ``fused_accept``
    fuses the worker's acceptance, ``fixed_gemms`` (``drafter_fixed_gemms``) puts
    the drafter's GEMM call sites on fixed low-M tactics.

    The shell calls this from every load hook, so on all but the first call a
    fast path is usually in place already: a fast path is logged only by the call
    that changed something (a reload that rebuilt the drafter's modules logs
    again).

    Raises:
        ValueError: if ``fc_shard`` or ``fused_accept`` is asked for and cannot be installed
            (no drafter / worker, or the reason its install declined), or
            ``fixed_gemms`` is asked for on a TP size without a tactic table
            (``splitk_tactics``: 4 and 8) or some drafter GEMM call site takes no fixed
            tactic -- running the built-in path under the fast path's name would
            misreport what runs.
    """
    enable_pdl = LAUNCH_PDL
    if fc_shard:
        if draft_model is None:
            raise ValueError("[musespark_open] drafter_fc_shard cannot run here: no drafter")
        was_installed = sharded_fc_installed(draft_model)
        gather = None
        if fc_inbox and not was_installed:
            if getattr(mapping, "tp_size", None) != 4:
                raise ValueError(
                    "[musespark_open] drafter_fc_inbox is the TP4 gather of the sharded fc, not TP"
                    f"{getattr(mapping, 'tp_size', None)}"
                )
            gather = InboxGatherColumns(mapping, fc_inbox_rows, fc_inbox_programs)
        extra = {"gather": gather} if gather is not None else {}
        reason = install_sharded_fc(draft_model, mapping, enable_pdl, **extra)
        if reason is not None:
            raise ValueError(f"[musespark_open] drafter_fc_shard cannot run here: {reason}")
        if not was_installed:
            if draft_model._fc_shard.world == 8:
                gather = f"a fabric gather up to {draft_model._fc_shard.max_rows} rows"
                if TEP8_FC_GATHER_PROGRAMS > 0:
                    gather += f" ({TEP8_FC_GATHER_PROGRAMS} programs)"
            elif isinstance(draft_model._fc_shard.gather, InboxGatherColumns):
                inbox = draft_model._fc_shard.gather
                gather = (
                    f"the tray's projection gather up to {inbox.max_rows} rows "
                    f"({inbox.workspace.programs} programs; drafter_fc_inbox), an NCCL "
                    "all-gather above"
                )
            else:
                gather = "an NCCL all-gather, any row count"
            logger.info(
                f"[musespark_open] drafter_fc_shard: DFlash fc column-sharded over "
                f"TP{draft_model._fc_shard.world} with {gather}"
            )
    if fused_accept:
        if spec_worker is None:
            raise ValueError("[musespark_open] fused_accept cannot run here: no spec worker")
        was_installed = isinstance(spec_worker, FusedAcceptDFlashWorker)
        reason = install_fused_accept(spec_worker)
        if reason is not None:
            raise ValueError(f"[musespark_open] fused_accept cannot run here: {reason}")
        if not was_installed:
            logger.info(
                "[musespark_open] fused_accept: DFlash acceptance + forced override in one launch "
                f"(worker class {type(spec_worker).__name__})"
            )
    if fixed_gemms:
        if draft_model is None:
            raise ValueError("[musespark_open] drafter_fixed_gemms cannot run here: no drafter")
        tp_size = getattr(mapping, "tp_size", None)
        try:
            tactics = splitk_tactics(tp_size)
        except ValueError as error:
            raise ValueError(
                f"[musespark_open] drafter_fixed_gemms cannot run here: {error}"
            ) from error
        sites = install_fixed_tactic_gemms(draft_model, enable_pdl, tactics)
        total = sites.installed + len(sites.declined)
        if not sites.installed or sites.declined:
            # The sites follow from the drafter's structure, the same on every rank.
            raise ValueError(
                "[musespark_open] drafter_fixed_gemms cannot run here: "
                f"{len(sites.declined)} of {total} drafter GEMM call sites take no fixed "
                f"tactic ({'; '.join(sites.declined) or 'the drafter has none'})"
            )
        # tep8_drafter_wide_gemms__MAX_ROWS: resolve (and check) the 65..MAX_ROWS-row one-launch
        # tactics here, not at a step. Empty at the default (64).
        try:
            wide = wide_launch_tactics(tactics)
            # tep8_drafter_wide_gemms__DEEP_STAGES: the deepened 16..64-row entries fit (checked here).
            deep = deep_stage_tactics(tactics)
        except ValueError as error:
            raise ValueError(
                f"[musespark_open] drafter_fixed_gemms cannot run here: {error}"
            ) from error
        if deep:
            logger.info(
                f"[musespark_open] drafter_fixed_gemms: {len(deep)} drafter GEMM entries of 16..64 rows at deeper "
                "A/B pipelines, the same tiles and K splits (tep8_drafter_wide_gemms__DEEP_STAGES): "
                + ", ".join(
                    f"{m}x[{n}, {k}] s{t.ab_stages}" for (m, k, n), t in sorted(deep.items())
                )
            )
        if sites.changed:
            logger.info(
                f"[musespark_open] drafter_fixed_gemms: {sites.installed} of {total} drafter GEMM call sites "
                f"on fixed low-M tactics (the TP{tp_size} table)"
            )
            if wide:
                launches = ", ".join(
                    f"[{n}, {k}] splitk:{t.mma_m},{t.mma_n},{t.split_k},{t.ab_stages}"
                    for (k, n), t in sorted(wide.items())
                )
                logger.info(
                    f"[musespark_open] drafter_fixed_gemms: 65..{max(m for m, _, _ in tactics)}-row "
                    f"drafter GEMMs in one launch of the 64-row split-K tactic (each row's "
                    f"one-request bits): {launches}"
                )
