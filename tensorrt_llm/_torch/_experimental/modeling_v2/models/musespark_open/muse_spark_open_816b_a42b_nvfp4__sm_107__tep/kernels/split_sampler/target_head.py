# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's head and verify sampler (fast paths ``split_sampler`` and ``lm_head_inbox``).

The built-in step ends with the target logits processor
(``MuseSparkOpenLogitsProcessor``: LM-head GEMM, NCCL all-gather + ``cat``,
``.float()``, soft cap in four elementwise kernels) and the DFlash worker's
target-token sampler (``fused_sample_from_logits`` on the FP32 capped row).
The fast paths change both ends, and nothing in between:

* ``split_sampler`` -- the processor returns the gathered **BF16** row (the built-in
  ``lm_head`` call, no ``.float()``, no cap) and the worker samples it with
  ``ops/spec/head_sampler.split_sample`` (the cap in registers, the shipped
  sampler's arithmetic split over two kernels).
* ``lm_head_inbox`` -- ``split_sampler``, and on steps of 8 rows the LM-head GEMM writes its
  ``[8, shard]`` output straight into this rank's slot of the multicast inbox
  (``HeadGatherWorkspace``) and the sampler's first kernel gathers the row
  from the inbox (``gather_split_sample``), instead of the NCCL all-gather.
* ``vocab_parallel_head`` -- on decode steps of ``head_sampler.VP_MIN_ROWS`` (16) rows or more,
  no gather at all: the processor runs only the local LM-head GEMM and leaves a
  ``[rows, vocab]`` BF16 placeholder pending (allocated, not written); the worker samples
  the step from the ranks' shards (``head_sampler.vocab_parallel_sample``: each rank folds
  its own shard onto the previous rank's per-virtual-thread states and continues its walk,
  over a multicast buffer, so the states and tokens are the built-in's) and argmaxes greedy
  batches the same way
  (``vocab_parallel_argmax``, ``torch.argmax``'s token exactly). Every other consumer
  gathers the shards with the built-in all-gather first (``materialize``).

The processor instance is re-classed as ``SplitSamplerLogitsProcessor`` (only the
target's: the drafter has its own processor), and the worker as a class
derived from ``TargetHeadDFlashWorker`` and its current class. Both share one
``TargetHead``, which holds the step's pending BF16 row between the two:

* the processor produces the row on decode steps (no context rows) of at most
  ``TargetHead.max_rows`` rows -- ``head_sampler.MAX_ROWS`` (128), or
  ``head_sampler.WIDE_MAX_ROWS`` (1024) once ``wide_split_sampler`` widened the
  head (``widen``; the scratch above 128 rows is allocated at the first such
  step outside a CUDA graph capture, and a capture that comes first keeps the
  built-in path) -- when no guided decoder is attached -- facts every rank
  shares, so every rank takes the same path for the same call; only steps of
  exactly 8 rows use the ``lm_head_inbox`` gather, the others the built-in
  all-gather;
* the worker's ``_sample_tokens_for_batch`` samples it on non-greedy batches
  with the fused sampling mode; every other consumer first **materializes**
  the built-in FP32 capped logits from it with the built-in processor's
  one-pass soft cap (``soft_capped_logits``) --
  ``_accept_draft_tokens`` before occurrence penalties or rejection sampling
  read the logits, ``_sample_tokens_for_batch`` for greedy batches and a
  non-fused sampling mode -- then runs the built-in code;
* a forward hook on the worker (``always_call``: it also runs when the
  forward raises) drains a row nothing consumed, so every inbox write is read
  and reset exactly once, within the step that wrote it.

Composition with other fast paths' worker classes. ``TargetHeadDFlashWorker``
overrides only ``_execute_guided_decoder_if_present``, ``_accept_draft_tokens``
and ``_sample_tokens_for_batch`` (``WORKER_METHODS``); an install refuses a
current worker class that overrides one of them, or the two built-in bodies
between the worker's entry and them that it relies on passing the logits
through (``_reshape_logits_for_accept``, ``_apply_occurrence_penalties``).
The methods other fast paths re-class the worker for -- ``_forward_impl``,
``sample_and_accept_draft_tokens``, ``_sample_and_accept_draft_tokens_base``,
``_ensure_spec_dec_state_restored``, ``prepare_1st_drafter_inputs`` (``fused_accept``,
``context_kv_fork``, ``verify_fold``) -- are left to them, so the head composes with
those classes in either install order, and their own refusal checks never see
an override of these methods from here. Such an override must hand the
logits object on unchanged: while a row is pending, ``_accept_draft_tokens``
and ``_sample_tokens_for_batch`` raise when they receive any other tensor
(a copy, view or re-wrap would otherwise be sampled as the uncapped BF16 row
by the built-in sampler).

The step's ``logits`` output is the pending row: the gathered BF16 logits
before the soft cap (the built-in returns them capped, in FP32). One-model
speculation rejects logprobs and generation / context logits at admission;
the remaining readers (logits post-processors, the executor's guided
decoder) see BF16 uncapped values under these fast paths.

The ``lm_head_inbox`` GEMM call reproduces the built-in low-M dispatcher's choice
(``LowMGemmDispatcher.apply``: the same autotuner query, the same runner and
tactic per rank, the same fallback of an incompatible cached direct tactic)
with ``out`` the multicast slot; it bypasses ``Linear.apply_linear``, so an
LM head whose ``apply_linear`` another fast path replaced on the instance is
refused under ``lm_head_inbox`` (``split_sampler`` keeps the built-in call). The one
replacement admitted is ``context_kv_fork``'s head fork point (``context_kv_fork._head_apply_linear``:
``Linear.apply_linear``, then ``fork.fire("head")``): the inbox path fires that
fork itself right after its GEMM, at the same point of the step, before the
gather.

The built-in bodies reproduced or relied on here: the LM-head GEMM's kernel
choice (``LowMGemmDispatcher.apply``, ``UnquantizedLinearMethod.apply``,
``Linear.forward``); the processor chain the materialize path and the sampler's
cap reproduce (``LogitsProcessor.forward``,
``MuseSparkOpenLogitsProcessor.forward``); the worker's sampling call and the
acceptance branches that read the logits first
(``SpecWorkerBase._sample_tokens_for_batch``,
``SpecWorkerBase.sample_and_accept_draft_tokens``,
``SpecWorkerBase._accept_draft_tokens``, ``SpecWorkerBase._rng_state_per_token``);
the bodies between the worker's entry and those that hand the pending row on
unchanged (``SpecWorkerBase._reshape_logits_for_accept``,
``SpecWorkerBase._apply_occurrence_penalties``); and the processor and worker
calls of ``SpecDecOneEngineForCausalLM.forward``.
"""

from __future__ import annotations

import os
import socket
import time
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor
from tensorrt_llm._torch.modules import low_m_gemm as _low_m
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.modules.linear import Linear, TensorParallelMode
from tensorrt_llm._torch.modules.logit_soft_cap import soft_capped_logits
from tensorrt_llm._torch.speculative.compact_draft_probs import mark_private_verify_logits
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm.logger import logger

from ... import dispatch as _tp_agreement
from ...dispatch import LAUNCH_PDL
from ...ops.spec import head_sampler as _hs
from ..pv_logits import gather as _pv_logits
from ..rs_sampler import rs_common as _rs_common
from . import sparse_rs as _sparse_rs
from .head_gemm_report import HeadGemmReport

#: The feature ids this module installs.

#: Rows the inbox gather runs on: the K = 7 verify block of one request.
GATHER_ROWS = _hs.INBOX_ROWS
#: TP widths the inbox is validated on: one tray of 4 and two trays of 4. The layout
#: (``HeadGatherWorkspace``) and the gather kernel take the rank count from the group.
GATHER_WORLDS = (4, 8)


def lm_head_gemm_into(lm_head: Linear, x: torch.Tensor, out: torch.Tensor) -> None:
    """``lm_head``'s local GEMM ``x @ W.T`` into ``out``, with the kernel the built-in path picks.

    The built-in ``UnquantizedLinearMethod.apply`` takes the low-M dispatcher
    first; ``LowMGemmDispatcher.apply`` asks the autotuner for the shape's
    runner and tactic (cuBLAS, the split-K kernel or the direct kernel), falls
    back to cuBLAS when a cached direct tactic does not fit the rows, and runs
    the result into a buffer of its own. This asks the same question, applies
    the same fallback and runs the same runner and tactic into ``out``. Every
    one of those producers stores each output element once with its final
    value at this shape, which the inbox protocol needs: a poller started
    before the GEMM checks all of them (``test_every_lm_head_producer_publishes_each_word_once``),
    and the 8-rank job (``--producers``) runs each through the multicast slot.

    Raises:
        RuntimeError: if the LM-head call does not take the low-M dispatcher
            (the same model and environment on every rank, so every rank
            raises alike).
    """
    weight = lm_head.weight
    dispatcher = getattr(lm_head, "_low_m_gemm_dispatcher", _low_m._DISPATCHER)
    if not dispatcher._prepared:
        dispatcher._force = False
        dispatcher._init_runners()
    if not (
        _low_m._should_apply_low_m_gemm(x)
        and not getattr(lm_head, "use_custom_cublas_mm", False)
        and dispatcher._is_candidate_shape(x, weight, None)
    ):
        raise RuntimeError(
            "[musespark_open] lm_head_inbox: the LM-head call does not take the low-M dispatcher on this rank"
        )
    x2d = x.view(-1, x.shape[-1])
    weight_t = weight.detach().t()
    cublas = dispatcher._cublas_no_bias
    runners = [cublas, dispatcher._runner_no_bias, dispatcher._direct]
    from tensorrt_llm._torch.autotuner import AutoTuner

    runner, tactic = AutoTuner.get().choose_one(
        _low_m._AUTOTUNER_OP_NAME, runners, dispatcher._tuning_config, [x2d, weight_t], bias=None
    )
    if runner is dispatcher._direct and not dispatcher._direct.is_tactic_compatible(
        [x2d, weight_t], tactic
    ):
        runner, tactic = cublas, -1
    runner([x2d, weight_t], tactic=tactic, bias=None, out=out)


#: ``MUSESPARK_OPEN_SM107_TEP_DIST_CHUNKS`` (default 2): with ``wide_split_sampler``'s DIST_CHUNK, the most
#: distributed-sampler calls one decode step is split into, i.e. steps of up to this many times the distributed
#: sampler's rows take it (2: 129..256 rows at 128; 3: up to 384). Every call keeps at most its rows, so each row
#: samples as it does at <= 256 rows.
DIST_CHUNKS = int(os.environ.get("MUSESPARK_OPEN_SM107_TEP_DIST_CHUNKS", "2"))
if not 2 <= DIST_CHUNKS <= 8:
    raise ValueError(f"MUSESPARK_OPEN_SM107_TEP_DIST_CHUNKS is 2..8, got {DIST_CHUNKS}")


def _chunkable(lm_head) -> bool:
    """Whether ``lm_head``'s forward is the built-in column-parallel gathered GEMM (``Linear`` / ``LMHead``)
    that ``TargetHead.produce``'s HEAD_CHUNK_ROWS path reproduces with the GEMM in chunks."""
    return (
        type(lm_head).forward in (Linear.forward, LMHead.forward)
        and lm_head.tp_mode == TensorParallelMode.COLUMN
        and lm_head.gather_output
        and lm_head.tp_size > 1
    )


def low_m_head_choice(lm_head: Linear, x: torch.Tensor) -> Tuple[bool, str]:
    """Whether the autotuner's cache holds ``lm_head``'s GEMM at ``x``'s rows on this rank, and
    the GEMM the built-in low-M dispatcher runs for it, in words.

    Read from the autotuner's cache as ``LowMGemmDispatcher.apply`` reads it, with its direct-kernel
    fallback: nothing is profiled or launched. The race is per rank and per process, so ranks can
    differ (cuBLAS, the split-K kernel at some split_k and stage count, or the direct kernel). A
    call that takes no low-M race counts as decided.
    """
    dispatcher = getattr(lm_head, "_low_m_gemm_dispatcher", _low_m._DISPATCHER)
    weight = lm_head.weight
    if not (
        dispatcher._prepared
        and _low_m._should_apply_low_m_gemm(x)
        and not getattr(lm_head, "use_custom_cublas_mm", False)
        and dispatcher._is_candidate_shape(x, weight, lm_head.bias)
    ):
        return True, "the built-in GEMM (no low-M race for this call)"
    from tensorrt_llm._torch.autotuner import AutoTuner

    x2d = x.view(-1, x.shape[-1])
    weight_t = weight.detach().t()
    has_bias = lm_head.bias is not None
    cublas = dispatcher._cublas_with_bias if has_bias else dispatcher._cublas_no_bias
    splitk = dispatcher._runner_with_bias if has_bias else dispatcher._runner_no_bias
    runners = [cublas, splitk] + ([] if has_bias else [dispatcher._direct])
    tuner = AutoTuner.get()
    hit, index, tactic, _ = tuner.profiling_cache.search_cache(
        _low_m._AUTOTUNER_OP_NAME,
        runners,
        tuple(tuner._get_input_sizes([x2d, weight_t])),
        dispatcher._tuning_config,
    )
    runner = runners[index]
    if runner is dispatcher._direct and not dispatcher._direct.is_tactic_compatible(
        [x2d, weight_t], tactic
    ):
        runner, tactic = cublas, -1
    source = "tuned" if hit else "cache miss, fallback"
    if runner is cublas:
        return hit, f"cuBLAS ({source})"
    if runner is splitk:
        if tactic == -1:
            import dataclasses

            from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import default_tactic

            m, k, n = int(x2d.shape[0]), int(x2d.shape[1]), int(weight_t.shape[1])
            tactic = dataclasses.astuple(default_tactic(m, n, k))
        mma_m, mma_n, split_k, stages = tactic
        return hit, (
            f"split-K split_k {split_k} (mma_m {mma_m}, mma_n {mma_n}, {stages} stages; {source})"
        )
    return hit, f"direct kernel {tuple(tactic) if tactic != -1 else 'default'} ({source})"


def context_kv_head_fork(lm_head) -> tuple:
    """``(admitted, fork)`` for ``lm_head``'s instance ``apply_linear``.

    Not replaced: ``(True, None)``. Replaced by ``context_kv_fork``'s head fork point
    (``context_kv_fork._head_apply_linear`` bound to this LM head):
    ``(True, fork)`` with the fork that binding fires (``None`` until ``context_kv_fork``
    attached it). Replaced by anything else: ``(False, None)``. Imports
    ``context_kv_fork`` only when a replacement carries that function's name.
    """
    bound = vars(lm_head).get("apply_linear")
    if bound is None:
        return True, None
    function = getattr(bound, "__func__", None)
    if getattr(bound, "__self__", None) is not lm_head or (
        getattr(function, "__name__", None) != "_head_apply_linear"
    ):
        return False, None
    from ..context_kv_fork import fork as context_kv_fork

    if function is not context_kv_fork._head_apply_linear:
        return False, None
    return True, vars(lm_head).get("_context_kv_fork")


# ---- The logits all-gather over MULTIMEM (``head_multimem_gather``) ----
#: With ``head_multimem_gather`` (and no ``lm_head_inbox``), ``TargetHead`` gathers the LM
#: head's shards of a ``MULTIMEM_GATHER_ROWS``-row call with
#: ``torch.ops.symm_mem.multimem_all_gather_out`` (one kernel, NVSwitch multicast stores, a
#: barrier before and after) into a symmetric-memory buffer instead of the NCCL ring, then
#: joins the shards with the built-in gather's own ``cat`` statement. A copy of the same bytes:
#: the logits are the built-in ones bit for bit.
MULTIMEM_GATHER_ROWS = GATHER_ROWS


def _torch_dist_world(mapping) -> None:
    """A ``torch.distributed`` WORLD group over the MPI ranks, created once if none exists.

    Collective over the TP group (the host all-gather of rank 0's rendezvous address). Only
    a group whose TP group is the whole MPI world is supported (``MultimemGather.reason``).
    """
    import torch.distributed as dist

    from ... import dispatch as _dispatch

    if dist.is_initialized():
        return
    # Rank 0's host and a port free on it right now (an inherited MASTER_PORT may be taken).
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = int(sock.getsockname()[1])
    try:
        addr = socket.gethostbyname(socket.gethostname())
    except OSError:
        addr = "127.0.0.1"
    everyone = _dispatch.Distributed.get(mapping).tp_allgather((addr, port), small_payload=True)
    addr, port = everyone[0]
    dist.init_process_group(
        backend="cuda:nccl,cpu:gloo",
        init_method=f"tcp://{addr}:{port}",
        rank=mapping.tp_rank,
        world_size=mapping.tp_size,
        device_id=torch.device("cuda", torch.cuda.current_device()),
    )


class MultimemGather:
    """This rank's MULTIMEM gather of the LM head's ``[MULTIMEM_GATHER_ROWS, shard]`` BF16 shard."""

    @staticmethod
    def reason(mapping, lm_head) -> Optional[str]:
        """Why the MULTIMEM gather cannot stand in for the head's all-gather here, or None (rank-local)."""
        try:
            import torch.distributed._symmetric_memory  # noqa: F401
        except ImportError as e:
            return f"no torch symmetric memory ({e})"
        if not hasattr(torch.ops.symm_mem, "multimem_all_gather_out"):
            return "torch has no symm_mem.multimem_all_gather_out"
        from tensorrt_llm._utils import mpi_world_size

        if mpi_world_size() != mapping.tp_size or list(mapping.tp_group) != list(
            range(mapping.tp_size)
        ):
            return "the TP group is not the whole MPI world"
        if lm_head.lora is not None:
            return "the LM head has LoRA"
        if (int(lm_head.weight.shape[0]) * 2) % 4:
            return "a shard row is not a whole number of 4-byte words"
        return None

    def __init__(self, mapping, shard: int, device: torch.device) -> None:
        """Collective over the TP group: the process group, the buffer and its rendezvous."""
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        _torch_dist_world(mapping)
        self.world = int(mapping.tp_size)
        self.shard = int(shard)
        self.group_name = str(dist.group.WORLD.group_name)
        try:
            symm_mem.enable_symm_mem_for_group(self.group_name)
        except (AttributeError, RuntimeError):
            pass  # torch builds that enable it implicitly
        self.buffer = symm_mem.empty(
            (self.world * MULTIMEM_GATHER_ROWS, self.shard), dtype=torch.bfloat16, device=device
        )
        handle = symm_mem.rendezvous(self.buffer, self.group_name)
        self.multicast = bool(handle.multicast_ptr)

    def takes(self, hidden_states: torch.Tensor, lm_head) -> bool:
        return (
            self.multicast
            and hidden_states.shape[0] == MULTIMEM_GATHER_ROWS
            and int(lm_head.weight.shape[0]) == self.shard
        )

    def __call__(self, lm_head: Linear, hidden_states: torch.Tensor) -> torch.Tensor:
        """``Linear.forward`` of the column-parallel gathered head, with the MULTIMEM gather.

        ``apply_linear`` as the built-in forward calls it (so a fork point bound on the
        instance fires), then ``_allgather``'s statements with the transport swapped:
        ``view(-1, numel_base)``, the gather into ``[world * rows, shard]``, ``chunk`` and
        ``cat`` along the last dim.
        """
        from tensorrt_llm._torch.distributed.ops import get_output_info

        local = lm_head.apply_linear(hidden_states, lm_head.bias, None, None)
        info = get_output_info(local, -1)
        flat = local.contiguous().view(-1, info["numel_base"])
        # The NCCL op gathers ``flat`` along its dim 0: the ranks' blocks back to back.
        out = self.buffer.view(-1)[: self.world * flat.numel()].view(
            self.world * flat.shape[0], flat.shape[1]
        )
        torch.ops.symm_mem.multimem_all_gather_out(flat, self.group_name, out)
        return torch.cat([x.reshape(info["output_shape"]) for x in out.chunk(self.world)], dim=-1)


def topp_setup(rounds: int, device: torch.device) -> tuple:
    """``(rounds, records, partials)`` of the multi-CTA top-p test (``head_sampler.TOPP_ROUNDS``).

    0 rounds: ``(0, None, None)``. Otherwise the loaded head sampler library must register
    ``draw_topp`` (the knob never falls back to kernel B's in-CTA test).

    Raises:
        RuntimeError: when the knob is set and the library has no ``draw_topp`` op.
    """
    if rounds <= 0:
        return 0, None, None
    if not hasattr(torch.ops.musespark_open_sm107_head_sampler, "draw_topp"):
        raise RuntimeError(
            f"[musespark_open] head_sampler_coop_fold TOPP_ROUNDS={rounds}: the head sampler library has "
            "no draw_topp op (multi-CTA top-p test unavailable)"
        )
    records, partials = _hs.new_topp_scratch(device)
    logger.info(
        f"[musespark_open] head_sampler_coop_fold TOPP_ROUNDS={rounds}: split_sampler calls of at most "
        f"{_hs.MAX_ROWS} rows decide top-p-only rows with the multi-CTA top-p test "
        f"({(records.numel() + partials.numel()) * 4 / 2**20:.2f} MiB of scratch)"
    )
    return int(rounds), records, partials


def dist_setup(min_rows: int, mapping, shard: int, vocab_parallel: bool) -> tuple:
    """``(min_rows, workspace)`` of the distributed sampler (``head_sampler.DIST_MIN_ROWS``); ``(0, None)`` when off.

    Collective over the TP group when on (``DistWorkspace``). Every rank decides alike (the same plan).

    Raises:
        ValueError: when ``vocab_parallel_head`` is on too (both take the same decode steps).
        RuntimeError: when the sampler cannot run on some rank (on every rank alike).
    """
    if min_rows <= 0:
        return 0, None
    if vocab_parallel:
        raise ValueError(
            f"[musespark_open] head_sampler_coop_fold DIST_MIN_ROWS={min_rows}: vocab_parallel_head samples the same "
            "decode steps without the all-gather; turn one of them off"
        )
    workspace = _hs.DistWorkspace(
        mapping, shard, _hs.DIST_MAX_ROWS, ll_staging=bool(_hs.DIST_FABRIC)
    )
    logger.info(
        f"[musespark_open] head_sampler_coop_fold DIST_MIN_ROWS={min_rows}: decode steps of {min_rows}.."
        f"{workspace.max_rows} rows sample the ranks' own LM-head shards (ds_sample, no logits all-gather), "
        f"{workspace.nbytes() / 2**20:.1f} MiB of fabric buffers on this rank"
        + (
            "; DIST_FABRIC=1: LL staging (no fence / ready flag), 24-byte states"
            if _hs.DIST_FABRIC
            else ""
        )
    )
    return int(min_rows), workspace


def sparse_rs_setup(row_on_ranks: bool) -> int:
    """``MUSESPARK_OPEN_SPARSE_RS``'s top-k cap (0: off), checked against the head's paths.

    Raises:
        ValueError: when the knob is on and no head path leaves a decode step's row on the ranks (neither
            ``head_sampler_coop_fold``'s DIST_MIN_ROWS nor ``vocab_parallel_head``).
    """
    k_cap = _sparse_rs.requested_k_cap()
    if not k_cap:
        return 0
    if not row_on_ranks:
        raise ValueError(
            f"[musespark_open] {_sparse_rs.ENV}={k_cap}: needs a head path that keeps the decode row on the ranks "
            "(head_sampler_coop_fold DIST_MIN_ROWS or vocab_parallel_head)"
        )
    logger.info(
        f"[musespark_open] {_sparse_rs.ENV}={k_cap}: sampled decode steps whose row stays on the ranks verify their "
        f"drafts on the top-k candidates (1 <= top_k <= {k_cap}; min-p and top-p on the kept set; "
        f"{k_cap + _sparse_rs.SLACK} candidates "
        "per rank all-gathered; no logits all-gather, no dense target / draft probabilities)"
    )
    return k_cap


class TargetHead:
    """The state the re-classed processor and worker share: the step's pending BF16 row."""

    #: ``vocab_parallel_head``'s fabric buffers (None: the head gathers every row).
    vp: Optional[_hs.VocabParallelWorkspace] = None
    #: This rank's ``[rows, shard]`` LM-head output while a vocab-parallel row is pending.
    pending_local: Optional[torch.Tensor] = None

    #: ``head_multimem_gather``'s MULTIMEM gather, when every rank built it.
    multimem: Optional["MultimemGather"] = None
    #: Why ``head_multimem_gather`` asked for the gather and has none (agreed), or None.
    multimem_refusal: Optional[str] = None
    #: ``head_sampler_coop_fold``'s MAX_ROWS: head calls of at most this many rows run kernel A
    #: with the soft cap computed by the whole CTA (0: never).
    coop_max_rows: int = 0
    #: ``distributed_head_sampler``'s one-shot logits gather into the final layout (built in
    #: ``__init__``), or None.
    pv_gather: Optional["_pv_logits.PvLogitsGather"] = None
    #: ``distributed_head_sampler``'s interleaved-vocabulary head (``kernels/s2_sampler.sampler.install``
    #: attaches it); it takes the 8-row decode calls ahead of the one-shot gather once armed.
    s2 = None
    #: Whether the samplers' kernel B releases its dependent right after its wait, so the verify
    #: fold launches under it (``distributed_head_sampler``).
    verify_pdl = False
    #: Whether the pending row was produced by ``s2`` (its local shard only; the full row is
    #: gathered on demand).
    pending_s2 = False
    #: fused rejection sampling's state (``kernels/rs_sampler.rs.install`` attaches it, the
    #: ``rejection_sampler`` fast path); its verify rows run on ``s2``.
    rs = None
    #: the ``RsVerifyArgs`` of the verify this step routed to ``sample_rejection`` (set by the worker's
    #: ``_accept_draft_tokens``, consumed by its ``_sample_tokens_for_batch``).
    rs_pending = None
    #: ``head_sampler_coop_fold``'s DIST_MIN_ROWS: the distributed sampler's fabric buffers (None: off).
    dist: Optional[_hs.DistWorkspace] = None
    #: Whether the pending row is a distributed-sampler step's (``pending_local`` holds this rank's shard).
    pending_dist = False
    #: ``lm_head_row_owner``'s owner head (``kernels/lm_head_row_owner/owner.install`` attaches it),
    #: or None.
    row_owner = None
    #: Whether the pending row's LM-head output sits in the owners' pages (``row_owner``): the
    #: pending tensor is a placeholder until the owner verify consumes the pages, a consumer
    #: gathers the row into it (``RowOwnerHead.gather_into``) or the drain resets them.
    pending_row_owner = False
    #: When this rank logs its LM-head GEMM choice (``_report_head_gemm``); built at the first call.
    head_gemm_report: Optional[HeadGemmReport] = None

    def __init__(
        self,
        processor: MuseSparkOpenLogitsProcessor,
        lm_head: Linear,
        worker: DFlashWorker,
        mapping,
        gather: bool,
        vocab_parallel: bool = False,
        multimem_gather: bool = False,
        coop_max_rows: int = 0,
        distributed: bool = False,
    ) -> None:
        self.multiplier = float(processor.logit_multiplier)
        self.soft_cap = float(processor.soft_cap)
        self.worker = worker
        self.gather = gather
        self.pdl = LAUNCH_PDL
        self.verify_pdl = bool(distributed)
        self.device = lm_head.weight.device
        self.coop_max_rows = int(coop_max_rows)
        start = time.perf_counter()
        # Both loads are collective: every rank loads the library, then the group agrees,
        # so a rank whose load fails cannot leave the others waiting.
        if gather:
            self.workspace = _hs.shared_gather_workspace(mapping, int(lm_head.weight.shape[0]))
            self.library = self.workspace.library
        else:
            self.workspace = None
            self.library = _hs.load_library_agreed(mapping)
        # Kernel A's states for ``split_sample`` at up to MAX_ROWS rows (the inbox path
        # uses the workspace's own, sized to its slot), and above MAX_ROWS once widened.
        self.max_rows = _hs.MAX_ROWS
        self.states = _hs.new_states(self.max_rows, self.device)
        self.wide_states: Optional[torch.Tensor] = None
        # head_sampler_coop_fold TOPP_ROUNDS: the multi-CTA top-p test's scratch (split_sample
        # calls of at most MAX_ROWS rows), allocated here, before any capture.
        self.topp_rounds, self.topp_records, self.topp_partials = topp_setup(
            _hs.TOPP_ROUNDS, self.device
        )
        self._topp_logged = False
        # vocab_parallel_head: the fabric buffers for steps of VP_MIN_ROWS..max_rows rows
        # (collective; rebuilt for the wider steps by ``widen``).
        self.mapping = mapping
        self.lm_head = lm_head
        self.vp = None
        if vocab_parallel:
            self.vp = _hs.VocabParallelWorkspace(
                mapping, int(lm_head.weight.shape[0]), self.max_rows
            )
        # head_sampler_coop_fold DIST_MIN_ROWS: the distributed sampler's fabric buffers (collective).
        self.dist_min_rows, self.dist = dist_setup(
            _hs.DIST_MIN_ROWS, mapping, int(lm_head.weight.shape[0]), vocab_parallel
        )
        self.pending_dist = False
        self._dist_logged = False
        # MUSESPARK_OPEN_SPARSE_RS: the rejection verify of a sampled step whose row stays on the ranks (the
        # distributed sampler's or the vocabulary-parallel head's) on the top-k candidates (``sparse_rs``).
        self.sparse_k_cap = sparse_rs_setup(self.dist is not None or self.vp is not None)
        # The rank's candidates (top-k of the shard, soft cap, pack) in two launches (``sparse_rs_select``), the
        # same words as the torch statements.
        self.sparse_select = None
        if self.sparse_k_cap:
            from . import sparse_rs_select

            self.sparse_select = sparse_rs_select
            logger.info(
                "[musespark_open] sparse_rs: the sparse verify's per-rank candidates are selected, soft-capped and "
                "packed in two launches"
            )
        # The candidates' all-gather on an MNNVL inbox (``sparse_rs_mnnvl``) with the fast select / verify; the
        # NCCL all-gather where the TP group has no MNNVL.
        self.sparse_mnnvl = None
        if self.sparse_k_cap:
            from . import sparse_rs_mnnvl

            try:
                self.sparse_mnnvl = sparse_rs_mnnvl.SparseRsMnnvlGather(self.lm_head.mapping)
                logger.info(
                    "[musespark_open] sparse_rs: MNNVL inbox gather + fast select/verify "
                    f"(TP{self.sparse_mnnvl.world}, max_rows={self.sparse_mnnvl.max_rows})"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    f"[musespark_open] sparse_rs: MNNVL gather unavailable ({exc!r}), "
                    "falling back to NCCL allgather"
                )
        self.sparse_armed = False
        self._sparse_logged = False
        self.sparse_counts = (
            torch.zeros(3, dtype=torch.int64, device=self.device) if self.sparse_k_cap else None
        )
        # ``widen``'s HEAD_CHUNK_ROWS (0: off): the local LM-head GEMM of a call above MAX_ROWS rows as
        # GEMMs of at most this many rows (each row gets the bits of its <= MAX_ROWS-row call's shape).
        self.head_chunk_rows = 0
        self._chunk_logged = False
        # ``widen``'s DIST_CHUNK (False: off): calls of MAX_ROWS + 1..2 x the distributed sampler's
        # rows sample on it in consecutive calls of at most its rows (each row the tokens of the
        # 1024-thread block, as at <= 128 rows; the 512-thread block's otherwise).
        self.dist_chunk = False
        # head_multimem_gather: the MULTIMEM logits gather of MULTIMEM_GATHER_ROWS-row steps,
        # when every rank can build it (collective). Its row band (8) is below
        # vocab_parallel_head's (VP_MIN_ROWS..max_rows), so the two never take the same step
        # (``produce``); the inbox gathers the same steps, so the plan never carries both.
        self.multimem = None
        self.multimem_refusal = None
        if multimem_gather:
            if gather:
                raise ValueError(
                    "[musespark_open] head_multimem_gather: lm_head_inbox gathers the same steps"
                )
            if self.vp is not None and MULTIMEM_GATHER_ROWS >= _hs.VP_MIN_ROWS:
                raise ValueError(
                    "[musespark_open] head_multimem_gather: its row band overlaps "
                    "vocab_parallel_head's"
                )
            refusal = _tp_agreement.agreed_refusal(mapping, MultimemGather.reason(mapping, lm_head))
            if refusal is None:
                self.multimem = MultimemGather(mapping, int(lm_head.weight.shape[0]), self.device)
                refusal = _tp_agreement.agreed_refusal(
                    mapping, None if self.multimem.multicast else "no multicast pointer"
                )
                if refusal is not None:
                    self.multimem = None
            self.multimem_refusal = refusal
        # distributed_head_sampler: the one-shot logits gather into the final layout, when every
        # rank can build it (collective); it takes the 8-row calls ahead of the MULTIMEM gather.
        self.pv_gather = None
        if distributed and not gather:
            refusal = _tp_agreement.agreed_refusal(
                mapping, _pv_logits.PvLogitsGather.reason(mapping, lm_head)
            )
            if refusal is None:
                self.pv_gather = _pv_logits.PvLogitsGather(
                    mapping, int(lm_head.weight.shape[0]), self.device
                )
            logger.info(
                "[musespark_open] distributed_head_sampler: one-shot logits gather "
                + ("into the final layout" if self.pv_gather else f"off ({refusal})")
            )
        self.load_seconds = time.perf_counter() - start
        self.pending: Optional[torch.Tensor] = None
        self.pending_inbox = False
        self.pending_local = None
        self.pending_s2 = False
        self.row_owner = None
        self.pending_row_owner = False
        self._bypass_logged = False
        self._wide_capture_logged = False
        self.hook_handle = None

    def takes(
        self, hidden_states: torch.Tensor, attn_metadata, return_context_logits: bool
    ) -> bool:
        """Whether this call produces the pending row. Rank-uniform facts only."""
        step = (
            return_context_logits
            and attn_metadata is not None
            and attn_metadata.num_contexts == 0
            and hidden_states.dim() == 2
            and hidden_states.dtype == torch.bfloat16
            and 1 <= hidden_states.shape[0] <= self.max_rows
        )
        if not step:
            return False
        if hidden_states.shape[0] > _hs.MAX_ROWS and not self._has_wide_states():
            return False
        if getattr(self.worker, "guided_decoder", None) is not None:
            if not self._bypass_logged:
                self._bypass_logged = True
                logger.warning(
                    "[musespark_open] split_sampler: a guided decoder is attached to the DFlash worker; the head "
                    "fast paths are bypassed (built-in LM head, gather, soft cap and sampler)"
                )
            return False
        return True

    def _has_wide_states(self) -> bool:
        """Whether the scratch above ``MAX_ROWS`` rows exists, allocating it outside a capture.

        Allocated once, at the first call above ``MAX_ROWS`` rows, so a deployment
        that never reaches one allocates nothing; the CUDA-graph runner's eager
        warmup of a batch size precedes its capture. Inside a capture it is not
        allocated (it would live in that graph's pool): the call keeps the
        built-in path, and the first such call logs a warning, since that graph
        then runs the built-in processor chain and sampler on every replay.
        Every rank makes the same calls, so every rank agrees.
        """
        if self.wide_states is not None:
            return True
        if torch.cuda.is_current_stream_capturing():
            if not self._wide_capture_logged:
                self._wide_capture_logged = True
                logger.warning(
                    "[musespark_open] wide_split_sampler: a CUDA graph of more than "
                    f"{_hs.MAX_ROWS} rows was captured before any eager step of that size; "
                    "it keeps the built-in head and sampler"
                )
            return False
        self.wide_states = _hs.new_states(_hs.WIDE_MAX_ROWS, self.device)
        logger.info(
            f"[musespark_open] wide_split_sampler: {self.wide_states.numel() * 4 / 2**20:.1f} MiB "
            f"of state scratch for decode steps of {_hs.MAX_ROWS + 1}..{_hs.WIDE_MAX_ROWS} rows"
        )
        return True

    def local_gemm(self, hidden_states: torch.Tensor, lm_head: Linear) -> torch.Tensor:
        """The built-in Linear.forward's local GEMM (``apply_linear``); above ``MAX_ROWS`` rows with
        ``head_chunk_rows`` set, as ``apply_linear`` calls of at most that many rows, concatenated."""
        rows, chunk = hidden_states.shape[0], self.head_chunk_rows
        # An instance apply_linear (context_kv_fork's head fork point) fires once per call: no chunks.
        if not chunk or rows <= _hs.MAX_ROWS or "apply_linear" in vars(lm_head):
            return lm_head.apply_linear(hidden_states, lm_head.bias, None, None)
        if not self._chunk_logged:
            self._chunk_logged = True
            logger.info(
                f"[musespark_open] wide_split_sampler HEAD_CHUNK_ROWS={chunk}: a {rows}-row LM-head GEMM as "
                f"{-(-rows // chunk)} calls of at most {chunk} rows"
            )
        return torch.cat(
            [
                lm_head.apply_linear(hidden_states[i : i + chunk], lm_head.bias, None, None)
                for i in range(0, rows, chunk)
            ]
        )

    def produce(
        self, hidden_states: torch.Tensor, lm_head: Linear, attn_metadata=None
    ) -> torch.Tensor:
        """The LM head of this call, left pending as BF16 (gathered by NCCL, or into the inbox).

        With ``lm_head_row_owner`` (``row_owner``), a call it takes (``attn_metadata``'s request
        count) writes into the owners' pages instead and leaves a placeholder pending.

        Raises:
            RuntimeError: if the previous call's row is still pending. It is
                consumed or drained within the step that produced it, so this
                means a call path outside that contract; draining it here
                would be unsafe (this rank has already joined the next step's
                collectives, so a peer may already have written its next
                shard into this rank's inbox copy).
        """
        if self.pending is not None:
            raise RuntimeError(
                "[musespark_open] split_sampler: the previous head call's logits row was neither sampled nor "
                "drained within its step"
            )
        rows = hidden_states.shape[0]
        if self.dist is not None and (
            self.dist_min_rows <= rows <= self.dist.max_rows
            or (self.dist_chunk and _hs.MAX_ROWS < rows <= DIST_CHUNKS * self.dist.max_rows)
        ):
            # head_sampler_coop_fold DIST_MIN_ROWS: the built-in Linear.forward's local GEMM, no all-gather; the
            # distributed sampler reads the shards (vocab_parallel_head's statements).
            local = self.local_gemm(hidden_states, lm_head)
            logits = torch.empty(
                (rows, self.dist.vocab), dtype=torch.bfloat16, device=hidden_states.device
            )
            self.pending_local = local
            self.pending_inbox = False
            self.pending_dist = True
            self.pending = logits
            return logits
        if self.vp is not None and _hs.VP_MIN_ROWS <= rows <= self.vp.max_rows:
            # The built-in Linear.forward's local GEMM (column-parallel: apply_linear, then the
            # all-gather this path leaves out), through the instance's apply_linear.
            local = self.local_gemm(hidden_states, lm_head)
            logits = torch.empty(
                (rows, self.vp.vocab), dtype=torch.bfloat16, device=hidden_states.device
            )
            self.pending_local = local
            self.pending_inbox = False
            self.pending = logits
            return logits
        if self.workspace is not None and rows == GATHER_ROWS:
            admitted, fork = context_kv_head_fork(lm_head)
            if not admitted:
                raise RuntimeError(
                    "[musespark_open] lm_head_inbox: the LM head's apply_linear was replaced on the instance after "
                    "lm_head_inbox was installed by something other than context_kv_fork's head fork point; "
                    "lm_head_inbox "
                    "runs the LM-head GEMM itself and would bypass it"
                )
            lm_head_gemm_into(lm_head, hidden_states, self.workspace.slot(rows))
            if fork is not None:
                # What context_kv_fork's apply_linear does right after the GEMM: fork its side chain.
                fork.fire("head")
            logits = self.workspace.gathered[:rows]
            self.pending_inbox = True
        elif self.s2 is not None and self.s2.takes(hidden_states, lm_head):
            # distributed_head_sampler: the GEMM on the interleaved copy; the row stays on the
            # ranks (sample / materialize read it).
            logits = self.s2.produce(lm_head, hidden_states)
            self.pending_inbox = False
            self.pending_s2 = True
        elif self.pv_gather is not None and self.pv_gather.takes(hidden_states, lm_head):
            logits = self.pv_gather(lm_head, hidden_states)
            self.pending_inbox = False
        elif self.multimem is not None and self.multimem.takes(hidden_states, lm_head):
            logits = self.multimem(lm_head, hidden_states)
            self.pending_inbox = False
        elif self.row_owner is not None and self.row_owner.takes(hidden_states, attn_metadata):
            # lm_head_row_owner: the GEMM into the owners' pages, then the instance's head fork
            # point as the built-in apply_linear fires it, then the gather fork point.
            _, fork = context_kv_head_fork(lm_head)
            logits = self.row_owner.produce(lm_head, hidden_states)
            if fork is not None:
                fork.fire("head")
            self.pending_inbox = False
            self.pending_row_owner = True
            fork = vars(lm_head).get("_context_kv_fork")
            if fork is not None and fork.paged_wide_max_requests is not None:
                from ..context_kv_fork.fork import GATHER_POINT

                fork.fire(GATHER_POINT)
        elif (
            self.head_chunk_rows
            and hidden_states.shape[0] > _hs.MAX_ROWS
            and _chunkable(lm_head)
            and "apply_linear" not in vars(lm_head)
        ):
            # HEAD_CHUNK_ROWS: the built-in LMHead / Linear forward (column-parallel GEMM, its
            # all-gather, LMHead's padding slice), the GEMM in chunks.
            from tensorrt_llm._torch.distributed import allgather

            logits = allgather(
                self.local_gemm(hidden_states, lm_head),
                lm_head.mapping,
                sizes=lm_head.gather_output_sizes,
            )
            if type(lm_head).forward is LMHead.forward and lm_head.padding_size > 0:
                logits = logits[..., : -lm_head.padding_size]
            self.pending_inbox = False
        else:
            logits = lm_head(hidden_states)
            self.pending_inbox = False
            fork = vars(lm_head).get("_context_kv_fork")
            if fork is not None and fork.paged_wide_max_requests is not None:
                # context_kv_fork_paged_wide: the fork point behind the head's logits gather.
                from ..context_kv_fork.fork import GATHER_POINT

                fork.fire(GATHER_POINT)
        self.pending = logits
        self._report_head_gemm(lm_head, hidden_states)
        return logits

    def _report_head_gemm(self, lm_head: Linear, hidden_states: torch.Tensor) -> None:
        """Log which GEMM this rank's LM head runs at this row count, once the autotuner's choice
        is final, and again if it changes (``HeadGemmReport``). For decode steps the first such
        call is the batch size's graph warmup or capture, after the autotuner's warmup."""
        from tensorrt_llm._torch.autotuner import AutoTuner

        if self.head_gemm_report is None:
            self.head_gemm_report = HeadGemmReport()
        tuner = AutoTuner.get()
        cache = getattr(getattr(tuner, "profiling_cache", None), "cache", None)
        message = self.head_gemm_report.observe(
            int(hidden_states.shape[0]),
            bool(tuner.is_tuning_mode),
            -1 if cache is None else len(cache),
            lambda: self._head_gemm_choice(lm_head, hidden_states),
        )
        if message is not None:
            logger.info(
                f"[musespark_open] lm_head: rank {getattr(self.mapping, 'tp_rank', '?')} runs its "
                f"{int(hidden_states.shape[0])}-row LM-head GEMM on {message}"
            )

    def _head_gemm_choice(self, lm_head: Linear, hidden_states: torch.Tensor) -> Tuple[bool, str]:
        """``low_m_head_choice`` for this call, or the pinned tactic of the distributed sampler."""
        if self.pending_s2:
            return True, "the distributed head sampler's pinned split-K tactic"
        try:
            return low_m_head_choice(lm_head, hidden_states)
        except (AttributeError, KeyError, TypeError, ValueError, ImportError) as error:
            return True, f"not read ({type(error).__name__}: {error})"

    def owns(self, logits) -> bool:
        return self.pending is not None and logits is self.pending

    def release_row_owner(self) -> None:
        """The owner verify consumed the pending row-owned row (``lm_head_row_owner``)."""
        self.pending = None
        self.pending_row_owner = False

    def row_owner_verifies(self, worker, spec_metadata, num_contexts: int, batch_size: int) -> bool:
        """Whether the pending row-owned row goes to the rejection verify unmaterialized.

        The worker's built-in acceptance then hands it to ``RowOwnerVerifyDFlashWorker``'s
        rejection body (the owner verify, or its own gather when it declines). False whenever
        no row-owned row is pending.
        """
        return (
            self.pending_row_owner
            and spec_metadata is not None
            and not getattr(spec_metadata, "enable_penalty", False)
            and batch_size > num_contexts
            and worker._can_use_rejection_sampling(spec_metadata)
        )

    def check_routed(self, logits, where: str) -> None:
        """Raise when a row is pending and a different tensor reached ``where`` as the logits.

        Every body between the worker's entry and ``where`` must hand the
        pending object on unchanged; anything else would be read as the
        uncapped BF16 row by the built-in code.
        """
        if self.pending is not None and logits is not self.pending:
            raise RuntimeError(
                f"[musespark_open] split_sampler: {where} received logits other than the pending head row "
                f"({tuple(getattr(logits, 'shape', ()))} {getattr(logits, 'dtype', None)}); "
                "a worker method between the head and the sampler copied or re-wrapped them"
            )

    def sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: Optional[torch.Tensor],
        offset: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """The fused sampler's tokens for the pending row; consumes it."""
        self.sparse_armed = False
        if self.pending_row_owner:
            # lm_head_row_owner: the whole row from the pages first.
            self.row_owner.gather_into(logits)
            self.pending_row_owner = False
        local = self.pending_local
        inbox = self.pending_inbox
        s2_row = self.pending_s2
        dist_row = self.pending_dist
        self.pending = None
        self.pending_inbox = False
        self.pending_local = None
        self.pending_s2 = False
        self.pending_dist = False
        if dist_row:
            if not self._dist_logged:
                self._dist_logged = True
                logger.info(
                    f"[musespark_open] head_sampler_coop_fold DIST_MIN_ROWS={self.dist_min_rows}: engaged on a "
                    f"{local.shape[0]}-row decode step (ds_sample: no logits all-gather)"
                )
            rows, step = local.shape[0], self.dist.max_rows
            calls = [
                _hs.dist_sample(
                    self.dist.view,
                    logits[i : i + step],
                    local[i : i + step],
                    temperatures[i : i + step],
                    top_ks[i : i + step],
                    top_ps[i : i + step],
                    min_ps[i : i + step],
                    None if seed is None else seed[i : i + step],
                    None if offset is None else offset[i : i + step],
                    self.multiplier,
                    self.soft_cap,
                    self.pdl,
                    self.verify_pdl and self.pdl and i + step >= rows,
                    fabric=_hs.DIST_FABRIC,
                )
                for i in range(0, rows, step)
            ]
            return calls[0] if len(calls) == 1 else torch.cat(calls)
        if s2_row:
            return self.s2.sample(
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed,
                offset,
                self.multiplier,
                self.soft_cap,
                self.pdl,
                verify_pdl=self.verify_pdl,
            )
        if local is not None:
            return _hs.vocab_parallel_sample(
                self.vp.view,
                logits,
                local,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed,
                offset,
                self.multiplier,
                self.soft_cap,
                self.pdl,
            )
        if inbox:
            ws = self.workspace
            return _hs.gather_split_sample(
                ws.inbox,
                logits,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                seed,
                offset,
                self.multiplier,
                self.soft_cap,
                ws.states,
                ws.status,
                ws.shard,
                _hs.INBOX_ROWS,
                True,
                self.pdl,
                verify_pdl=self.verify_pdl,
            )
        rows = logits.shape[0]
        if not self._topp_logged and _hs.topp_takes(rows, self.topp_rounds):
            self._topp_logged = True
            logger.info(
                f"[musespark_open] head_sampler_coop_fold TOPP_ROUNDS={self.topp_rounds}: engaged on a "
                f"{rows}-row split_sampler call (draw_topp: top-p-only rows decided by the multi-CTA "
                "top-p test)"
            )
        return _hs.split_sample(
            logits,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed,
            offset,
            self.multiplier,
            self.soft_cap,
            self.states if rows <= _hs.MAX_ROWS else self.wide_states,
            self.pdl,
            coop_max_rows=self.coop_max_rows,
            verify_pdl=self.verify_pdl,
            topp_rounds=self.topp_rounds,
            topp_records=self.topp_records,
            topp_partials=self.topp_partials,
        )

    def sparse_takes(
        self, worker, logits, draft_tokens, num_contexts: int, batch_size: int, spec_metadata
    ) -> bool:
        """Whether the rejection verify of this step runs on the top-k candidates (``MUSESPARK_OPEN_SPARSE_RS``).

        Host facts only, the same on every rank: the pending row stays on the ranks, a decode-only step of
        ``batch_size`` requests x (K + 1) rows, no penalties, no ragged or block verification, and the compact
        draft records (``TRTLLM_RS_COMPACT_DRAFT_PROBS``) hold the draft rows.
        """
        from tensorrt_llm._torch.speculative.block_verification import block_verification_enabled

        return (
            self.sparse_k_cap > 0
            and self.owns(logits)
            and self.pending_local is not None
            and not self.pending_s2
            and not self.pending_row_owner
            and spec_metadata is not None
            and num_contexts == 0
            and batch_size > 0
            and draft_tokens is not None
            and draft_tokens.dim() == 2
            and draft_tokens.shape[0] == batch_size
            and self.pending_local.shape[0] == batch_size * (draft_tokens.shape[1] + 1)
            and not getattr(spec_metadata, "enable_penalty", False)
            and not spec_metadata.is_ragged_verify
            and getattr(spec_metadata, "compact_draft_probs", None) is not None
            and spec_metadata.batch_slot_ids is not None
            and getattr(worker, "_d2t", None) is None
            and not block_verification_enabled()
            and worker._can_use_rejection_sampling(spec_metadata)
        )

    def sparse_verify(self, worker, draft_tokens, batch_size: int, spec_metadata):
        """The built-in rejection verify's (accepted tokens, accepted counts) of the armed step, on the top-k
        candidates (``sparse_rs``), with the built-in forced-acceptance tail; consumes the pending row.

        Collective over the TP group (an all-gather of the candidates); every rank verifies alike.
        """
        from tensorrt_llm._torch.distributed import allgather

        self.sparse_armed = False
        local = self.pending_local
        self.pending = None
        self.pending_local = None
        self.pending_dist = False
        mapping = self.lm_head.mapping
        rows = local.shape[0]
        kk = draft_tokens.shape[1]
        k_cap = self.sparse_k_cap
        k_local = min(k_cap + _sparse_rs.SLACK, local.shape[1])
        if not self._sparse_logged:
            self._sparse_logged = True
            logger.info(
                f"[musespark_open] {_sparse_rs.ENV}={k_cap}: engaged on a {rows}-row sampled decode step "
                f"({batch_size} requests, {k_local} candidates per rank)"
            )
        select = self.sparse_select
        use_fast = self.sparse_mnnvl is not None
        if select is not None and select.supported(local, k_local):
            packed = select.fused_local_pack(
                local, k_local, mapping.tp_rank, self.multiplier, self.soft_cap, fast=use_fast
            )
        else:
            packed = _sparse_rs.pack(
                *_sparse_rs.local_candidates(
                    local, k_local, mapping.tp_rank, self.multiplier, self.soft_cap
                )
            )
        if use_fast and self.sparse_mnnvl.supports(packed):
            gathered = self.sparse_mnnvl.gather(packed)
        else:
            gathered = allgather(packed, mapping, dim=0)
        min_ps = spec_metadata.min_ps[:rows] if spec_metadata.min_ps is not None else None
        top_ps = spec_metadata.top_ps[:rows] if spec_metadata.top_ps is not None else None
        compact = spec_metadata.compact_draft_probs
        slots = spec_metadata.batch_slot_ids[:batch_size]
        seed, offset = worker._rng_state_per_request(
            spec_metadata, 0, batch_size, slot=spec_metadata.rng_accept_slot
        )
        counts = self.sparse_counts
        if gathered.is_cuda:
            # One launch: support, uniforms and chain test per request (``sparse_rs_kernel``).
            from .sparse_rs_kernel import fused_verify

            if not use_fast:
                counts[0].add_(1)
            accepted, num_accepted = fused_verify(
                gathered.contiguous(),
                mapping.tp_size,
                rows,
                spec_metadata.temperatures[:rows],
                spec_metadata.top_ks[:rows],
                top_ps,
                min_ps,
                k_cap,
                draft_tokens,
                compact.ids,
                compact.vals,
                slots,
                seed,
                offset,
                counts,
                _sparse_rs.U_BITS,
                inc_step_count=use_fast,
                num_warps=8 if use_fast else 4,
            )
        else:
            counts[0].add_(1)
            vals, cand_ids, last = _sparse_rs.unpack(gathered, mapping.tp_size, rows)
            probs, overflow, outside = _sparse_rs.target_support(
                vals,
                last,
                spec_metadata.temperatures[:rows],
                spec_metadata.top_ks[:rows],
                top_ps,
                min_ps,
                k_cap,
            )
            u = _sparse_rs.uniforms(seed, offset, kk + 1)
            accepted, num_accepted = _sparse_rs.chain_verify(
                probs, cand_ids, draft_tokens, compact.ids[slots, :kk], compact.vals[slots, :kk], u
            )
            counts[1].add_(overflow.sum())
            counts[2].add_(outside.sum())
        # The built-in method's forced-acceptance tail.
        if worker.force_num_accepted_tokens != 0.0:
            accepted[:, 1 : kk + 1].copy_(draft_tokens.to(torch.int32))
        num_accepted = worker._apply_force_accepted_tokens(
            num_accepted, 0, kk, spec_metadata=spec_metadata
        )
        return accepted, num_accepted

    def sparse_report(self) -> str:
        """The sparse verify's counters (steps, rows that may miss tied candidates, rows outside the contract)."""
        if self.sparse_counts is None:
            return ""
        steps, overflow, outside = (int(x) for x in self.sparse_counts.tolist())
        return (
            f"[musespark_open] {_sparse_rs.ENV}={self.sparse_k_cap}: {steps} sparse verifies, "
            f"{overflow} rows with possibly unsent tied candidates, {outside} rows outside the contract"
        )

    def vocab_parallel(self, logits) -> bool:
        """Whether ``logits`` is the pending row of a vocab-parallel step."""
        return self.owns(logits) and self.pending_local is not None and not self.pending_dist

    def argmax(self, logits: torch.Tensor) -> torch.Tensor:
        """``torch.argmax`` of the built-in capped row of a vocab-parallel pending row (int64); consumes it."""
        local = self.pending_local
        self.pending = None
        self.pending_local = None
        return _hs.vocab_parallel_argmax(
            self.vp.view, local, self.multiplier, self.soft_cap, self.pdl
        )

    def sample_rejection(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        seed: Optional[torch.Tensor],
        offset: Optional[torch.Tensor],
        rs_args,
    ) -> torch.Tensor:
        """The fused rejection-sampling verify tokens for the pending s2 row (``S2Head.sample_rejection``: each
        draft row's chain test against the slot's q record, its residual or plain race; the bonus row's race);
        consumes it.

        Raises:
            RuntimeError: if the pending row is not an s2 row (the routing requires one).
        """
        if not self.pending_s2:
            raise RuntimeError(
                "[musespark_open] rs: a rejection-sampling verify was routed to a head row that s2 did not produce"
            )
        self.pending = None
        self.pending_inbox = False
        self.pending_s2 = False
        return self.s2.sample_rejection(
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            seed,
            offset,
            self.multiplier,
            self.soft_cap,
            self.pdl,
            rs_args,
            verify_pdl=self.verify_pdl,
        )

    def _gather_now(self, logits: torch.Tensor) -> Optional[torch.Tensor]:
        """Consume the pending row; returns the gathered BF16 row of a vocab-parallel one."""
        if self.pending_row_owner:
            # lm_head_row_owner: the whole row from the pages, into the pending object.
            self.row_owner.gather_into(logits)
            self.pending = None
            self.pending_row_owner = False
            return None
        if self.pending_s2:
            # distributed_head_sampler: the row in vocabulary order, into the pending object
            # (the one-shot gather + inverse permutation).
            self.s2.full_row(self.pv_gather)
            self.pending = None
            self.pending_s2 = False
            return None
        if self.pending_local is not None:
            from tensorrt_llm._torch.distributed import allgather

            local = self.pending_local
            self.pending = None
            self.pending_local = None
            self.pending_dist = False
            # The built-in Linear.forward's gather of the column-parallel output.
            return allgather(local, self.lm_head.mapping, sizes=self.lm_head.gather_output_sizes)
        if self.pending_inbox:
            ws = self.workspace
            empty = ws.status  # unread by the gather-only kernel
            _hs.gather_split_sample(
                ws.inbox,
                logits,
                empty,
                empty,
                empty,
                empty,
                None,
                None,
                self.multiplier,
                self.soft_cap,
                ws.states,
                ws.status,
                ws.shard,
                _hs.INBOX_ROWS,
                False,
                self.pdl,
            )
        self.pending = None
        self.pending_inbox = False
        return None

    def materialize(self, logits: torch.Tensor) -> torch.Tensor:
        """The built-in processor's FP32 capped logits for the pending row; consumes it.

        The result is a new tensor only its caller reads (the step's ``logits`` output
        is the pending row), so it is marked private to the verify that receives it:
        under ``TRTLLM_RS_COMPACT_DRAFT_PROBS`` that verify rebuilds the draft rows in
        its storage once the target probabilities exist.
        """
        self.sparse_armed = False
        gathered = self._gather_now(logits)
        return mark_private_verify_logits(
            soft_capped_logits(
                logits if gathered is None else gathered, self.multiplier, self.soft_cap
            )
        )

    def drain(self) -> None:
        """Consume a pending row nothing sampled (resets its inbox words; a vocab-parallel or an
        ``s2`` row has none, and is dropped without a gather)."""
        self.rs_pending = None
        self.sparse_armed = False
        if self.pending_s2:
            # An s2 row's exchanges run only in sample / materialize, on every rank alike.
            self.pending = None
            self.pending_s2 = False
        elif self.pending_local is not None:
            self.pending = None
            self.pending_local = None
            self.pending_dist = False
        elif self.pending_row_owner:
            # Each owner polls and resets its rows; nobody reads them.
            self.row_owner.drain(int(self.pending.shape[0]))
            self.pending = None
            self.pending_row_owner = False
        elif self.pending is not None:
            self._gather_now(self.pending)


class SplitSamplerLogitsProcessor(MuseSparkOpenLogitsProcessor):
    """The target processor, leaving decode steps' logits pending as BF16 (``TargetHead``)."""

    _split_head: TargetHead

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head,
        attn_metadata,
        return_context_logits: bool = False,
    ) -> torch.Tensor:
        head = self._split_head
        if head.takes(hidden_states, attn_metadata, return_context_logits):
            return head.produce(hidden_states, lm_head, attn_metadata)
        return super().forward(hidden_states, lm_head, attn_metadata, return_context_logits)


def _rs_verify(worker, head, rs, logits, draft_tokens, num_contexts, batch_size, spec_metadata):
    """A fused rejection-sampling verify: the worker's strict acceptance base on the RS draw's tokens.

    ``head.rs_pending`` routes the base's ``_sample_tokens_for_batch`` call to ``TargetHead.sample_rejection``.
    Occurrence penalties are off (``RsState.verify_step``), so the built-in body's penalty and count-commit calls
    would be no-ops; the base is called directly.

    Raises:
        RuntimeError: if the base returned without sampling the verify row.
    """
    from ..rs_sampler import rs as _rs

    head.rs_pending = _rs.RsVerifyArgs.of(rs, spec_metadata, draft_tokens)
    try:
        accepted = worker._sample_and_accept_draft_tokens_base(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        )
    except BaseException:
        head.rs_pending = None
        raise
    if head.rs_pending is not None:
        head.rs_pending = None
        raise RuntimeError("[musespark_open] rs: the rejection-sampling verify row was not sampled")
    return accepted


class TargetHeadDFlashWorker(DFlashWorker):
    """The DFlash worker sampling a pending head row with the split sampler (``TargetHead``).

    Never constructed: ``install`` re-classes the worker as a class derived
    from this one and the worker's current class. Overrides exactly
    ``WORKER_METHODS``.
    """

    _split_sampler_head: TargetHead

    def _execute_guided_decoder_if_present(self, logits):
        if self.guided_decoder is not None and self._split_sampler_head.owns(logits):
            raise RuntimeError(
                "[musespark_open] split_sampler: a guided decoder was attached after the head left this step's "
                "logits pending"
            )
        return super()._execute_guided_decoder_if_present(logits)

    def _accept_draft_tokens(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata):
        # The built-in body reads the logits before sampling them when occurrence
        # penalties are enabled (a penalized copy) or rejection sampling applies.
        head = self._split_sampler_head
        head.check_routed(logits, "_accept_draft_tokens")
        _rs_common.check_forced_inert_metadata(spec_metadata, "_accept_draft_tokens")
        rs = head.rs
        if rs is not None:
            if not torch.cuda.is_current_stream_capturing():
                # The q records are allocated by the first eager forward, before any capture.
                rs.ready(spec_metadata)
            if rs.verify_step(
                self, spec_metadata, num_contexts, batch_size, draft_tokens, head, logits
            ):
                return _rs_verify(
                    self, head, rs, logits, draft_tokens, num_contexts, batch_size, spec_metadata
                )
            if (
                spec_metadata is not None
                and batch_size > num_contexts
                and self._can_use_rejection_sampling(spec_metadata)
                and rs.ready(spec_metadata)
            ):
                # Before any ownership test: a mixed step has no pending row but may verify a fused step's drafts.
                rs.densify(spec_metadata, num_contexts, batch_size)
        if (
            head.owns(logits)
            and (
                spec_metadata is None
                or getattr(spec_metadata, "enable_penalty", False)
                or (batch_size > num_contexts and self._can_use_rejection_sampling(spec_metadata))
            )
            and not head.row_owner_verifies(self, spec_metadata, num_contexts, batch_size)
        ):
            if head.sparse_takes(
                self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
            ):
                # MUSESPARK_OPEN_SPARSE_RS: the row stays on the ranks; the built-in rejection method hands the step
                # to ``_sparse_rejection_verify``.
                head.sparse_armed = True
            else:
                logits = head.materialize(logits)
        return super()._accept_draft_tokens(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        )

    def _sparse_rejection_verify(
        self, logits, draft_tokens, draft_probs, num_contexts, batch_size, spec_metadata
    ):
        """The built-in rejection method's result on the top-k candidates for a step ``_accept_draft_tokens`` armed
        (``MUSESPARK_OPEN_SPARSE_RS``); None otherwise (the built-in body runs)."""
        head = self._split_sampler_head
        if not head.sparse_armed:
            return None
        if not head.owns(logits) or num_contexts != 0:
            head.sparse_armed = False
            raise RuntimeError(
                "[musespark_open] sparse_rs: the armed verify received other logits or a context row"
            )
        return head.sparse_verify(self, draft_tokens, batch_size, spec_metadata)

    def _sample_tokens_for_batch(self, logits, spec_metadata, num_contexts, batch_size):
        head = self._split_sampler_head
        head.check_routed(logits, "_sample_tokens_for_batch")
        if head.owns(logits) and head.rs_pending is not None:
            rs_args, head.rs_pending = head.rs_pending, None
            num_tokens = logits.shape[0]
            seed, offset = self._rng_state_per_token(spec_metadata, num_tokens)
            return head.sample_rejection(
                logits,
                spec_metadata.temperatures[:num_tokens],
                spec_metadata.top_ks[:num_tokens],
                spec_metadata.top_ps[:num_tokens],
                spec_metadata.min_ps[:num_tokens],
                seed,
                offset,
                rs_args,
            )
        if head.owns(logits):
            if (
                spec_metadata is not None
                and spec_metadata.is_all_greedy_sample
                and head.vocab_parallel(logits)
            ):
                # The built-in greedy branch: torch.argmax of the capped row.
                return head.argmax(logits)
            if (
                spec_metadata is not None
                and not spec_metadata.is_all_greedy_sample
                and spec_metadata.advanced_sampling_mode.is_fused
            ):
                num_tokens = logits.shape[0]
                seed, offset = self._rng_state_per_token(spec_metadata, num_tokens)
                return head.sample(
                    logits,
                    spec_metadata.temperatures[:num_tokens],
                    spec_metadata.top_ks[:num_tokens],
                    spec_metadata.top_ps[:num_tokens],
                    spec_metadata.min_ps[:num_tokens],
                    seed,
                    offset,
                )
            logits = head.materialize(logits)
        return super()._sample_tokens_for_batch(logits, spec_metadata, num_contexts, batch_size)


#: The worker methods ``TargetHeadDFlashWorker`` overrides (each calls the next body in
#: the MRO). None of them is one another feature re-classes the worker for, so the
#: composed class passes those features' refusal checks in either install order.
WORKER_METHODS = (
    "_execute_guided_decoder_if_present",
    "_accept_draft_tokens",
    "_sample_tokens_for_batch",
)

#: Built-in bodies between the worker's entry and ``WORKER_METHODS`` that must hand the
#: pending row on unchanged.
PASS_THROUGH_METHODS = ("_reshape_logits_for_accept", "_apply_occurrence_penalties")

_COMPOSED: dict[type, type] = {}


def worker_unsupported_reason(worker) -> Optional[str]:
    """Why the head cannot compose with this DFlash worker's class, or None.

    Refused: a class that overrides one of ``WORKER_METHODS`` (it would sit
    behind or in front of the head's sampling) or ``PASS_THROUGH_METHODS``
    (it could hand the sampler other logits than the pending row). Overrides
    of ``_forward_impl``, ``sample_and_accept_draft_tokens``,
    ``_sample_and_accept_draft_tokens_base`` or the drafter-side methods are
    admitted; ``TargetHead.check_routed`` raises at run time if one of them
    does not pass the logits object on.
    """
    if not isinstance(worker, DFlashWorker):
        return f"the spec worker is {type(worker).__name__}, not a DFlashWorker"
    cls = type(worker)
    for name in WORKER_METHODS + PASS_THROUGH_METHODS:
        if getattr(cls, name) is not getattr(DFlashWorker, name):
            return f"the spec worker class {cls.__name__} overrides {name}"
        if name in vars(worker):
            return f"{name} is replaced on the spec worker instance"
    return None


def unsupported_reason(llm, mapping, gather: bool) -> Optional[str]:
    """Why ``install`` cannot install the head features on this model, or None."""
    processor = getattr(llm, "logits_processor", None)
    worker = getattr(llm, "spec_worker", None)
    lm_head = getattr(llm, "lm_head", None)
    if type(processor) is not MuseSparkOpenLogitsProcessor:
        return f"the target logits processor is {type(processor).__name__}"
    reason = worker_unsupported_reason(worker)
    if reason is not None:
        return reason
    if getattr(getattr(llm, "draft_model", None), "logits_processor", None) is processor:
        return "the drafter shares the target logits processor"
    if not isinstance(lm_head, Linear) or lm_head.tp_mode != TensorParallelMode.COLUMN:
        return "the LM head is not a column-parallel Linear"
    if not lm_head.gather_output or lm_head.gather_output_sizes is not None:
        return "the LM head does not all-gather equal vocabulary shards"
    if lm_head.bias is not None or lm_head.weight.dtype != torch.bfloat16:
        return "the LM head is not an unbiased BF16 projection"
    shard = int(lm_head.weight.shape[0])
    if shard % 4 or (shard * lm_head.tp_size) // 4 > _hs.WALK_VECTORS * _hs.VIRTUAL_THREADS:
        return f"vocabulary shards of {shard} do not fit the split sampler"
    if getattr(mapping, "enable_attention_dp", False):
        return "attention data parallelism"
    if gather:
        if lm_head.tp_size != mapping.tp_size:
            return f"the LM head is on TP{lm_head.tp_size}, the model on TP{mapping.tp_size}"
        if mapping.tp_size not in GATHER_WORLDS:
            return f"the inbox is validated at TP{' and TP'.join(map(str, GATHER_WORLDS))} only"
        if not _low_m.LOW_M_GEMM_ACTIVE or getattr(lm_head, "use_custom_cublas_mm", False):
            return "the LM head does not take the low-M dispatcher (TRTLLM_LOW_M_GEMM_BACKEND)"
        if (
            type(lm_head).apply_linear is not Linear.apply_linear
            or not context_kv_head_fork(lm_head)[0]
        ):
            return (
                "the LM head's apply_linear is replaced by something other than context_kv_fork's head "
                "fork point (which the head fires itself); lm_head_inbox runs the LM-head GEMM itself and "
                "would bypass it"
            )
    return None


def composed_worker_class(cls: type) -> type:
    """The class derived from ``TargetHeadDFlashWorker`` and ``cls`` (one per ``cls``)."""
    composed = _COMPOSED.get(cls)
    if composed is None:
        composed = type(
            f"TargetHead{cls.__name__}",
            (TargetHeadDFlashWorker, cls),
            {
                "__module__": __name__,
                "__doc__": f"``{cls.__qualname__}`` with ``TargetHeadDFlashWorker``'s sampling.",
            },
        )
        _COMPOSED[cls] = composed
    return composed


def _drain_after_forward(worker, args, output):
    """Forward hook (``always_call``): drain a row the step did not consume, also when it raised."""
    head = getattr(worker, "_split_sampler_head", None)
    if head is not None:
        head.drain()


def attach_worker(worker, head: TargetHead) -> type:
    """Re-class ``worker`` for ``head`` and register the drain hook; returns the new class."""
    composed = composed_worker_class(type(worker))
    worker.__class__ = composed
    worker._split_sampler_head = head
    head.hook_handle = worker.register_forward_hook(_drain_after_forward, always_call=True)
    return composed


def installed(llm) -> bool:
    return isinstance(
        getattr(llm, "logits_processor", None), SplitSamplerLogitsProcessor
    ) and isinstance(getattr(llm, "spec_worker", None), TargetHeadDFlashWorker)


def widen(llm, vp_max_rows: int = 0, head_chunk_rows: int = 0, dist_chunk: bool = False) -> bool:
    """``wide_split_sampler``: let the installed head take decode steps of up to ``WIDE_MAX_ROWS`` rows.

    Wide steps (TEP8, both default 0: off; only calls above ``MAX_ROWS`` rows change): ``vp_max_rows``
    (VP_MAX_ROWS) builds the vocabulary-parallel head's workspace for calls of ``MAX_ROWS + 1``..
    ``vp_max_rows`` rows next to the distributed sampler (DIST_MIN_ROWS..MAX_ROWS): no logits
    all-gather there, the same tokens (``vocab_parallel_sample`` reproduces the 512-thread block);
    ``head_chunk_rows`` (HEAD_CHUNK_ROWS) runs the local LM-head GEMM of such calls as GEMMs of at
    most that many rows (order-only: each row gets its <= MAX_ROWS-row call's bits).

    The split sampler reproduces the shipped sampler's 512-thread block above 128
    rows bit for bit (``head_sampler``), so steps of 129..1024 rows (17 to 128
    requests at K = 7) keep their BF16 row and the split sampler instead of the
    built-in processor chain and sampler. Idempotent; returns whether this call
    changed the head. Call after ``install``.

    Raises:
        ValueError: when the head fast path is not installed on this model.
    """
    if not installed(llm):
        raise ValueError(
            "[musespark_open] wide_split_sampler cannot run here: the split_sampler head is not installed"
        )
    head = llm.logits_processor._split_head
    if not 0 <= head_chunk_rows <= _hs.MAX_ROWS:
        raise ValueError(
            f"[musespark_open] wide_split_sampler HEAD_CHUNK_ROWS is 0..{_hs.MAX_ROWS}, got {head_chunk_rows}"
        )
    head.head_chunk_rows = int(head_chunk_rows)
    if dist_chunk:
        if head.dist is None:
            raise ValueError(
                "[musespark_open] wide_split_sampler DIST_CHUNK: needs head_sampler_coop_fold's distributed sampler"
            )
        head.dist_chunk = True
        logger.info(
            f"[musespark_open] wide_split_sampler DIST_CHUNK: decode steps of {_hs.MAX_ROWS + 1}.."
            f"{DIST_CHUNKS * head.dist.max_rows} rows on the distributed sampler in calls of at most "
            f"{head.dist.max_rows} rows"
        )
    if head.max_rows == _hs.WIDE_MAX_ROWS:
        return False
    if head.pending is not None:
        raise RuntimeError("[musespark_open] wide_split_sampler: a head row is pending")
    head.max_rows = _hs.WIDE_MAX_ROWS
    if head.vp is not None:
        # Collective: every rank widens at the same point of the load.
        head.vp = _hs.VocabParallelWorkspace(head.mapping, head.vp.layout.shard, head.max_rows)
        logger.info(
            f"[musespark_open] vocab_parallel_head: decode steps of {_hs.VP_MIN_ROWS}..{head.max_rows} "
            f"rows; {head.vp.nbytes() / 2**20:.1f} MiB of fabric buffers on this rank"
        )
    elif vp_max_rows > _hs.MAX_ROWS:
        if head.dist is None or head.s2 is not None:
            raise ValueError(
                "[musespark_open] wide_split_sampler VP_MAX_ROWS: needs head_sampler_coop_fold's distributed sampler "
                "(DIST_MIN_ROWS) and no distributed_head_sampler"
            )
        if vp_max_rows > _hs.WIDE_MAX_ROWS:
            raise ValueError(
                f"[musespark_open] wide_split_sampler VP_MAX_ROWS is at most {_hs.WIDE_MAX_ROWS}"
            )
        # Collective (every rank at the same point of the load). ``produce`` checks the distributed
        # sampler's band (..MAX_ROWS) first, so this workspace takes MAX_ROWS + 1..vp_max_rows only.
        head.vp = _hs.VocabParallelWorkspace(
            head.mapping, int(head.lm_head.weight.shape[0]), int(vp_max_rows)
        )
        logger.info(
            f"[musespark_open] wide_split_sampler VP_MAX_ROWS={vp_max_rows}: decode steps of {_hs.MAX_ROWS + 1}.."
            f"{vp_max_rows} rows on the vocabulary-parallel head (no logits all-gather); "
            f"{head.vp.nbytes() / 2**20:.1f} MiB of fabric buffers on this rank"
        )
    logger.info(
        f"[musespark_open] wide_split_sampler: the split sampler takes decode steps of up to "
        f"{head.max_rows} rows (the shipped 512-thread block above {_hs.MAX_ROWS}); its state "
        "scratch is allocated at the first such step"
    )
    return True


def install(
    llm,
    mapping,
    gather: bool,
    vocab_parallel: bool = False,
    multimem_gather: bool = False,
    coop_max_rows: int = 0,
    distributed: bool = False,
) -> "TargetHead":
    """Install the split sampler on the target's processor and DFlash worker; returns the head.

    Idempotent. With ``gather`` (``lm_head_inbox``) the LM-head GEMM also writes into the
    multicast inbox the sampler gathers; without it (``split_sampler``) the sampler takes
    the built-in all-gather's logits, or, with ``multimem_gather``
    (``head_multimem_gather``), the 8-row steps' logits gathered over MULTIMEM (the head's
    ``multimem``, or its ``multimem_refusal``). ``coop_max_rows``
    (``head_sampler_coop_fold``'s MAX_ROWS, 0 for off) is the largest head call whose
    kernel A computes the soft cap with the whole CTA. With ``distributed``
    (``distributed_head_sampler``) and without ``gather`` the head also builds the one-shot
    logits gather (``s2_sampler.install`` then attaches the interleaved head), and its
    samplers release the verify fold early (``verify_pdl``).

    Call after the drafter fast paths (``draft_head`` re-classes only the built-in worker
    class; ``fused_accept`` composes with a class derived from it). A fast path that
    re-classes the worker afterwards composes on top (the head's methods are
    not among the ones such fast paths override). Collective over the TP group:
    the refusal's agreement, the library load and its agreement, and for
    ``lm_head_inbox`` the inbox allocation.

    Raises:
        ValueError: if the head cannot be installed on some rank (on every rank
            alike, before any other collective).
    """
    if installed(llm):
        return llm.logits_processor._split_head
    name = "lm_head_inbox" if gather else "split_sampler"
    reason = unsupported_reason(llm, mapping, gather)
    reason = _tp_agreement.agreed_refusal(
        mapping, None if reason is None else f"[musespark_open] {name} cannot run here: {reason}"
    )
    if reason is not None:
        raise ValueError(reason)
    processor, worker, lm_head = llm.logits_processor, llm.spec_worker, llm.lm_head
    head = TargetHead(
        processor,
        lm_head,
        worker,
        mapping,
        gather,
        vocab_parallel,
        multimem_gather=multimem_gather,
        coop_max_rows=coop_max_rows,
        distributed=distributed,
    )
    processor.__class__ = SplitSamplerLogitsProcessor
    processor._split_head = head
    composed = attach_worker(worker, head)
    logger.info(
        f"[musespark_open] {name}: target head split sampler (soft cap in registers)"
        + (
            ", LM-head GEMM into a multicast inbox gathered by the sampler "
            f"(poll timeout {_hs.POLL_TIMEOUT_S} s)"
            if gather
            else ""
        )
        + (
            f"; head_multimem_gather: the {MULTIMEM_GATHER_ROWS}-row steps' logits all-gathered "
            "over MULTIMEM"
            if head.multimem is not None
            else ""
        )
        + (
            f"; head_sampler_coop_fold: kernel A's soft cap by the whole CTA up to "
            f"{head.coop_max_rows} rows"
            if head.coop_max_rows
            else ""
        )
        + (
            f"; vocab_parallel_head: decode steps of {_hs.VP_MIN_ROWS}..{head.max_rows} rows sample "
            f"each rank's own shard (no logits all-gather), {head.vp.nbytes() / 2**20:.1f} MiB of "
            "fabric buffers on this rank"
            if head.vp is not None
            else ""
        )
        + f"; library {head.library} (load {head.load_seconds:.2f} s); "
        + f"worker class {composed.__name__}"
    )
    return head
