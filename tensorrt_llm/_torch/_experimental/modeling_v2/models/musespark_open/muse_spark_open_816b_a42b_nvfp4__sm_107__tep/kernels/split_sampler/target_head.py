# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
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
from . import rs_fast_settings as _rsf_settings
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


# ---- rs_fast (default off): MUSESPARK_OPEN_RSOPT_FAST = off | on | shadow -----------------------------------------
# On a pure decode step (no context rows, no ragged verify, draft vocabulary == target vocabulary, fused sampling mode)
# SpecWorkerBase._sample_and_accept_draft_tokens_rejection is replaced by
#   rsx_b1.row_params(strict=True): the stock fused_compute_probs_from_logits row parameters (maxScaled / totalMass and
#     keptMass by the stock family's exact per-thread folds + block reductions; the top-p threshold by the stock
#     findThreshold code on the stock CTA shape) without the dense [rows, vocab] write; filtered batches (the graph key's
#     has_sampling_filters) take rsx_b1.row_params_f, which adds the rows' top_k / min_p (the body's passes 2 / 3 on its
#     CTA shape: strictFilterKernel);
#   rsx_chain.chain_b1: flashinfer 0.6.18 ChainSpeculativeSampling's arithmetic, residual mass tile-parallel, the target
#     probability computed on the fly (the stock statement as non-ftz PTX), q read from the dense rows as given;
# then the built-in tail (forced draft copy, _apply_force_accepted_tokens). shadow: the built-in result is returned and
# the pre-force tokens / counts of both paths are compared on the device; a daemon thread logs the counters.
# The CUDA sources are rsf/rsx_b1.cu and rsf/rsx_chain.cu next to this module, JIT-built from there with
# torch.utils.cpp_extension; rsx_b1.cu includes the head sampler's fusedSampling headers (ops/spec/_head_sampler).
import hashlib as _rsf_hash  # noqa: E402
import os as _rsf_os  # noqa: E402
import threading as _rsf_thr  # noqa: E402
import time as _rsf_time  # noqa: E402

_RSF_MODE = _rsf_os.environ.get("MUSESPARK_OPEN_RSOPT_FAST", "off").strip().lower()


# B1 runs B1-strict on every row (the stock findThreshold code on the stock CTA shape for top_p < 1 rows).
def _rsf_strict(rows):
    return True


_RSF = {"orig": None, "counters": None, "refusals": {}, "snap": None, "snap_t": 0.0}
# A3 (section below); read here for _rsf_diag_on.
_RSF_CQ_MODE = _rsf_os.environ.get("MUSESPARK_OPEN_RSOPT_COMPACT_Q", "off").strip().lower()


#: rs_fast's CUDA sources (this package's rsf/) and the fusedSampling headers rsx_b1.cu includes, which are the head
#: sampler's (ops/spec/_head_sampler; the shipped fusedSampling library's copies).
_RSF_DIR = _rsf_os.path.join(_rsf_os.path.dirname(_rsf_os.path.abspath(__file__)), "rsf")
_RSF_INCLUDE_DIR = _rsf_os.path.join(
    _rsf_os.path.dirname(
        _rsf_os.path.dirname(_rsf_os.path.dirname(_rsf_os.path.abspath(__file__)))
    ),
    "ops",
    "spec",
    "_head_sampler",
)
_RSF_SOURCE_FILES = ("rsx_b1.cu", "rsx_chain.cu")
_RSF_INCLUDE_FILES = (
    "fusedSamplingKernels.h",
    "fusedSamplingKernelsCommon.cuh",
    "fusedSamplingKernelsInternal.h",
)


def _rsf_sources_digest():
    """12 hex digits of SHA-256 over the compiled sources and the included headers (the JIT build names)."""
    h = _rsf_hash.sha256()
    for d, names in ((_RSF_DIR, _RSF_SOURCE_FILES), (_RSF_INCLUDE_DIR, _RSF_INCLUDE_FILES)):
        for name in names:
            with open(_rsf_os.path.join(d, name), "rb") as f:
                h.update(name.encode() + b"\0" + f.read() + b"\0")
    return h.hexdigest()[:12]


def _rsf_build():
    import flashinfer
    from torch.utils.cpp_extension import load

    digest = _rsf_sources_digest()
    gen = ["-gencode=arch=compute_107a,code=sm_107a"]
    load(
        name=f"rsx_b1_{digest}",
        sources=[_rsf_os.path.join(_RSF_DIR, "rsx_b1.cu")],
        extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-lineinfo"]
        + gen,
        extra_include_paths=[_RSF_INCLUDE_DIR],
        is_python_module=False,
    )
    fi_inc = _rsf_os.path.join(_rsf_os.path.dirname(flashinfer.__file__), "data", "include")
    load(
        name=f"rsx_chain_{digest}",
        sources=[_rsf_os.path.join(_RSF_DIR, "rsx_chain.cu")],
        extra_cuda_cflags=[
            "-use_fast_math",
            "-DFLASHINFER_ENABLE_F16",
            "-DFLASHINFER_ENABLE_BF16",
            "-DNDEBUG",
            "-O3",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ]
        + gen,
        extra_include_paths=[fi_inc],
        is_python_module=False,
    )
    return digest


def _rsf_a4_plain(logits):
    """The rows a fallback consumer gets: as given (E2 rebinds this for its marked pending row)."""
    return logits


# Diagnostics (off by default): the device counters, their main-thread snapshots and the logger thread
# exist only in a check mode (shadow, MUSESPARK_OPEN_RSOPT_COMPACT_Q=check), which needs the counters. Default: no counter
# tensor, no counter kernels, no snapshot syncs, no thread.


class _RsfNoCounters:
    """The counters when diagnostics are off: every 'c[i] += x' is a no-op on the host (no tensor, no kernel)."""

    def __getitem__(self, i):
        return self

    def __setitem__(self, i, v):
        pass

    def __iadd__(self, v):
        return self


_RSF_NO_COUNTERS = _RsfNoCounters()


def _rsf_diag_on():
    return _RSF_MODE == "shadow" or _RSF_CQ_MODE == "check"


def _rsf_counters(device):
    if not _rsf_diag_on():
        return _RSF_NO_COUNTERS
    if _RSF["counters"] is None:
        _RSF["counters"] = torch.zeros(16, dtype=torch.int64, device=device)
    return _RSF["counters"]


def _rsf_target(self, logits, spec_metadata, batch_size, k):
    """The B1 target side: (rowp, chain(store, slots, tok, seed, offset, out, acc, emit, cq_ids, cq_p, cq_valid)).
    FP32 materialized rows (the stock zero fill of padding rows, in place)."""
    rows = batch_size * (k + 1)
    temps, tps = spec_metadata.temperatures[:rows], spec_metadata.top_ps[:rows]
    strict = _rsf_strict(rows)
    gen = self._zero_padding_rows(
        logits[:rows], spec_metadata, 0, batch_size, k + 1, packed_verify=True, inplace=True
    )
    gen = gen.contiguous()
    if getattr(spec_metadata, "has_sampling_filters", False):
        # A filtered graph (has_sampling_filters is a graph-key field): the rows' top_k / min_p join the row
        # parameters (row_params_f: the stock body's passes 2 / 3 on its CTA shape; with FAST_TOP_K, rows with
        # top_k alone take the count descent over many CTAs per row, same bits). Unfiltered graphs launch
        # exactly row_params' kernels, as before.
        rowp = torch.ops.rsx_b1.row_params_f(
            gen,
            temps,
            spec_metadata.top_ks[:rows],
            tps,
            spec_metadata.min_ps[:rows],
            rows,
            strict,
            True,
            _rsf_settings.FAST_TOP_K,
        )
        if _rsf_diag_on():
            # Diagnostics only (no tensor work with diagnostics off): rows of filtered calls, rows with top_k in
            # effect, rows with min_p in effect, and rows that took the top-k grid descent (top_k alone).
            c = _rsf_counters(gen.device)
            vocab = gen.shape[1]
            tk = spec_metadata.top_ks[:rows]
            mp = spec_metadata.min_ps[:rows]
            has_k = (tk > 0) & (tk < vocab)
            has_mp = mp > 0
            c[6] += rows
            c[7] += has_k.sum()
            c[8] += has_mp.sum()
            if _rsf_settings.FAST_TOP_K:
                c[9] += (has_k & ~has_mp & (tps >= 1.0)).sum()
    else:
        rowp = torch.ops.rsx_b1.row_params(gen, temps, tps, rows, strict)

    def chain(store, slots, tok, seed, offset, out, acc, emit, ci=None, cp=None, cv=None):
        torch.ops.rsx_chain.chain_b1(
            store, slots, tok, gen, rowp, seed, offset, out, acc, emit, ci, cp, cv
        )

    return rowp, chain


def _rsf_block_verification():
    """Whether the built-in body verifies drafted blocks jointly (TRTLLM_SPEC_BLOCK_VERIFICATION=1, default off).

    rs_fast implements the token-level rule only, so it leaves those steps to the built-in body.
    """
    from tensorrt_llm._torch.speculative.block_verification import block_verification_enabled

    return block_verification_enabled()


def _rsf_filter_refusal(spec_metadata):
    """Why rs_fast leaves this step to the built-in body for its sampling filters, or None.

    rs_fast applies each target row's temperature, top_k, min_p and top_p with the built-in body's statements
    (rsx_b1 row_params_f for filtered batches). Which row-parameter op runs is a host choice made from
    SpecMetadata.has_sampling_filters, so that flag must be a CUDA graph key field (rs_fast's install sets it,
    interface.set_sampling_filters_in_graph_key(True, count_top_p=False)): then a captured graph's choice holds on
    every replay, and filtered and unfiltered batches replay different graphs. Without the key field, or with an
    interface.py that lacks the flag, every step is refused.
    """
    from tensorrt_llm._torch.speculative.interface import sampling_filters_in_graph_key

    if not sampling_filters_in_graph_key():
        return "sampling filters not keyed"
    if not hasattr(spec_metadata, "has_sampling_filters"):  # older interface.py: refuse
        return "sampling filters"
    return None


def _rsf_refusal(logits, draft_tokens, draft_probs, num_contexts, batch_size, spec_metadata):
    # Built-in options rs_fast does not implement (both default off) go to the built-in body: joint block
    # verification, and draft rows that are not a dense tensor (TRTLLM_RS_COMPACT_DRAFT_PROBS's DeferredDraftProbs,
    # which has no strides), checked before any tensor method is called on them.
    if _rsf_block_verification():
        return "block_verification"
    if not isinstance(draft_probs, torch.Tensor):
        return "deferred_draft_probs"
    if num_contexts != 0:
        return "context rows"
    if batch_size <= 0:
        return "no gen rows"
    if getattr(spec_metadata, "is_ragged_verify", False):
        return "ragged verify"
    mode = getattr(spec_metadata, "advanced_sampling_mode", None)
    if mode is None or not mode.is_fused:
        return "sampling mode not fused"
    why = _rsf_filter_refusal(spec_metadata)
    if why is not None:
        return why
    want = torch.float32
    if logits.dim() != 2 or logits.dtype != want or not logits.is_contiguous():
        return "logits not fp32 2D contiguous"
    k = draft_tokens.shape[1]
    vocab = logits.shape[1]
    if logits.shape[0] < batch_size * (k + 1) or vocab % 4 or vocab < 65536:
        return "logits shape"
    if (
        draft_probs.dim() != 3
        or draft_probs.shape[-1] != vocab
        or draft_probs.stride(-1) != 1
        or draft_probs.shape[0] != batch_size
        or draft_probs.shape[1] != k
    ):
        return "draft probs shape / vocab"
    return None


def _rsf_rejection_deferred(
    self, logits, draft_tokens, dq, num_contexts, batch_size, spec_metadata
):
    """A3 verify: q from the compact records (valid slots) or the dense rows (the rest), no gather."""
    if _rsf_block_verification():
        _RSF["refusals"]["block_verification"] = _RSF["refusals"].get("block_verification", 0) + 1
        return _RSF["orig"](
            self,
            _rsf_a4_plain(logits),
            draft_tokens,
            dq.gather(),
            num_contexts,
            batch_size,
            spec_metadata,
        )
    why = _rsf_filter_refusal(spec_metadata)
    if why is not None:
        _RSF["refusals"][why] = _RSF["refusals"].get(why, 0) + 1
        return _RSF["orig"](
            self,
            _rsf_a4_plain(logits),
            draft_tokens,
            dq.gather(),
            num_contexts,
            batch_size,
            spec_metadata,
        )
    k = draft_tokens.shape[1]
    vocab = logits.shape[1] if logits.dim() == 2 else -1
    want = torch.float32
    if (
        num_contexts != 0
        or getattr(spec_metadata, "is_ragged_verify", False)
        or dq.vocab != vocab
        or not getattr(spec_metadata, "advanced_sampling_mode", None).is_fused
        or logits.dtype != want
        or not logits.is_contiguous()
        or vocab % 4
        or vocab < 65536
        or dq.draft_len != k
        or logits.shape[0] < batch_size * (k + 1)
    ):
        _RSF["refusals"]["deferred refused"] = _RSF["refusals"].get("deferred refused", 0) + 1
        return _RSF["orig"](
            self,
            _rsf_a4_plain(logits),
            draft_tokens,
            dq.gather(),
            num_contexts,
            batch_size,
            spec_metadata,
        )
    c = _rsf_counters(logits.device)
    _rowp, chain = _rsf_target(self, logits, spec_metadata, batch_size, k)
    seed, offset = self._rng_state_per_request(
        spec_metadata, 0, batch_size, slot=spec_metadata.rng_accept_slot
    )
    slots = dq.slots.to(torch.int64).contiguous()
    tok = draft_tokens.to(torch.int32).contiguous()
    out = torch.empty((batch_size, k + 1), dtype=torch.int32, device=logits.device)
    acc = torch.zeros(batch_size, dtype=torch.int32, device=logits.device)
    emit = torch.zeros(batch_size, dtype=torch.int32, device=logits.device)
    chain(
        dq.store,
        slots,
        tok,
        seed.contiguous(),
        offset.contiguous(),
        out,
        acc,
        emit,
        _CQ["ids"],
        _CQ["p"],
        _CQ["valid"],
    )
    if _RSF_CQ_MODE == "check":
        out2 = torch.empty_like(out)
        acc2 = torch.zeros_like(acc)
        emit2 = torch.zeros_like(emit)
        chain(
            dq.store,
            slots,
            tok,
            seed.contiguous(),
            offset.contiguous(),
            out2,
            acc2,
            emit2,
            _CQ["ids"],
            _CQ["p"],
            _CQ["would"],
        )
        c[4] += ((out2 != out).any(dim=1) | (emit2 != emit)).sum()
    num = emit + 1
    if self.force_num_accepted_tokens != 0.0:
        out[:, 1 : k + 1].copy_(tok)
    num = self._apply_force_accepted_tokens(num, 0, k, spec_metadata=spec_metadata)
    c[0] += 1
    c[1] += batch_size
    c[5] += 1
    return out, num


def _rsf_fast(self, logits, draft_tokens, draft_probs, batch_size, spec_metadata):
    """Pre-force (tokens [B, K + 1] int32, emitted + 1 [B] int32, draft tokens int32): the stock
    rejection_sampling_one_model outputs."""
    k = draft_tokens.shape[1]
    _rowp, chain = _rsf_target(self, logits, spec_metadata, batch_size, k)
    seed, offset = self._rng_state_per_request(
        spec_metadata, 0, batch_size, slot=spec_metadata.rng_accept_slot
    )
    slots = torch.arange(batch_size, dtype=torch.int64, device=logits.device)
    tok = draft_tokens.to(torch.int32).contiguous()
    out = torch.empty((batch_size, k + 1), dtype=torch.int32, device=logits.device)
    acc = torch.zeros(batch_size, dtype=torch.int32, device=logits.device)
    emit = torch.zeros(batch_size, dtype=torch.int32, device=logits.device)
    chain(draft_probs, slots, tok, seed.contiguous(), offset.contiguous(), out, acc, emit)
    return out, emit + 1, tok


def _rsf_snapshot():
    """Main-thread safe point (eager, not capturing): copy the device counters to the host, at most once
    per 60 s. The logger thread must not read the device counters itself: a read during the main
    thread's CUDA graph capture (global capture mode) fails the capture ('operation not permitted when
    stream is capturing') and kills the server. The thread touches no CUDA; it prints this snapshot."""
    c = _RSF["counters"]
    now = _rsf_time.time()
    if (
        not _rsf_diag_on()
        or c is None
        or now - _RSF["snap_t"] < 60.0
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    _RSF["snap"] = c.tolist()
    _RSF["snap_t"] = now


def _rsf_log_loop():
    while True:
        _rsf_time.sleep(120)
        v = _RSF["snap"]  # host-side snapshot only (no CUDA call from this thread)
        if v is None:
            continue
        logger.info(
            f"[musespark_open] rs_fast {_RSF_MODE}: calls {v[0]} requests {v[1]} token_mismatch {v[2]} "
            f"emit_mismatch {v[3]} cq_check_mismatch {v[4]} deferred_calls {v[5]} refusals {_RSF['refusals']} "
            f"cq_capture_refusals {_CQ['capture_refusals']} "
            f"filtered_rows {v[6]} topk_rows {v[7]} minp_rows {v[8]} fast_topk_rows {v[9]}"
        )


def _rsf_rejection(
    self, logits, draft_tokens, draft_probs, num_contexts, batch_size, spec_metadata
):
    _rsf_snapshot()
    orig = _RSF["orig"]
    if isinstance(draft_probs, _RsfDeferredQ):
        return _rsf_rejection_deferred(
            self, logits, draft_tokens, draft_probs, num_contexts, batch_size, spec_metadata
        )
    why = _rsf_refusal(logits, draft_tokens, draft_probs, num_contexts, batch_size, spec_metadata)
    if why is not None:
        _RSF["refusals"][why] = _RSF["refusals"].get(why, 0) + 1
        return orig(
            self,
            _rsf_a4_plain(logits),
            draft_tokens,
            draft_probs,
            num_contexts,
            batch_size,
            spec_metadata,
        )
    c = _rsf_counters(logits.device)
    k = draft_tokens.shape[1]
    if _RSF_MODE == "shadow":
        from tensorrt_llm._torch.speculative.interface import rejection_sampling_one_model

        ref = orig(self, logits, draft_tokens, draft_probs, num_contexts, batch_size, spec_metadata)
        rows = batch_size * (k + 1)
        out, num, tok = _rsf_fast(
            self, logits, draft_tokens, draft_probs, batch_size, spec_metadata
        )
        target = self._compute_probs_from_logits(
            spec_metadata.advanced_sampling_mode,
            logits[:rows],
            spec_metadata.temperatures[:rows],
            spec_metadata.top_ks[:rows],
            spec_metadata.top_ps[:rows],
            spec_metadata.min_ps[:rows],
        )
        seed, offset = self._rng_state_per_request(
            spec_metadata, 0, batch_size, slot=spec_metadata.rng_accept_slot
        )
        s_tok, s_num = rejection_sampling_one_model(
            draft_probs,
            tok,
            target.reshape(batch_size, k + 1, -1),
            deterministic=True,
            seed=seed,
            offset=offset,
        )
        c[0] += 1
        c[1] += batch_size
        c[2] += (out != s_tok.to(torch.int32)).any(dim=1).sum()
        c[3] += (num != s_num.to(torch.int32)).sum()
        return ref
    out, num, tok = _rsf_fast(self, logits, draft_tokens, draft_probs, batch_size, spec_metadata)
    if self.force_num_accepted_tokens != 0.0:
        out[:, 1 : k + 1].copy_(tok)
    num = self._apply_force_accepted_tokens(num, 0, k, spec_metadata=spec_metadata)
    c[0] += 1
    c[1] += batch_size
    return out, num


if _RSF_MODE in ("on", "shadow"):
    from tensorrt_llm._torch.speculative import interface as _rsf_itf

    if (
        "TargetHead" in globals()
    ):  # target_head.py (the unit test execs this block without the model classes)
        _rsf_orig_head_init = TargetHead.__init__

        def _rsf_head_init(self, *a, **kw):
            _rsf_orig_head_init(self, *a, **kw)
            if _rsf_diag_on():
                _rsf_counters(
                    self.device
                )  # eagerly, at model construction (before any CUDA graph capture)

        TargetHead.__init__ = _rsf_head_init

    _rsf_digest = _rsf_build()
    # Key the CUDA graphs on top_k / min_p (filtered batches take row_params_f); see _rsf_filter_refusal.
    _rsf_itf.set_sampling_filters_in_graph_key(True, count_top_p=False)
    _RSF["orig"] = _rsf_itf.SpecWorkerBase._sample_and_accept_draft_tokens_rejection
    _rsf_itf.SpecWorkerBase._sample_and_accept_draft_tokens_rejection = _rsf_rejection
    if _rsf_diag_on():  # diagnostics only (a gate mode); the shipping default starts no thread
        _rsf_thr.Thread(target=_rsf_log_loop, name="rs_fast_log", daemon=True).start()
    logger.warning(
        f"[musespark_open] rs_fast installed: MUSESPARK_OPEN_RSOPT_FAST={_RSF_MODE} sources {_rsf_digest} "
        f"draft_path_block {_rsf_os.environ.get('MUSESPARK_OPEN_DRAFT_PATH_SAMPLE_BLOCK', 'stock')} "
        f"diag {'on' if _rsf_diag_on() else 'off'} "
        f"top_k grid {'on' if _rsf_settings.FAST_TOP_K else 'off'}"
    )


# ---- A3 (MUSESPARK_OPEN_RSOPT_COMPACT_Q = off | on | check; needs MUSESPARK_OPEN_RSOPT_FAST=on) ----------------------------------
# The draft distributions are kept as the draft path's 16-lane (id, p) records per slot and position
# instead of the dense [slots, K, vocab] rows (dense zeroing + scatter + verify gather dropped). A
# slot's record stands for the dense row the stock would hold (zeros except the 16 candidate ids,
# which are distinct); valid[slot] = 1 means the record is authoritative and the dense row stale.
# Every other writer of draft_probs (context / padding one-hot, the built-in walk,
# advanced_sample_draft*) marks its slots dense-authoritative (valid 0), and any verify that falls back
# to the stock body first rebuilds the stale dense rows (densify). check: the stock dense path keeps
# running and the record path is compared on the device (token mismatches counted, logged with the
# rs_fast counters).
# would: check mode only, the validity the on mode would hold (set by the draft hook, cleared by every
# invalidation / densify); the check compares the dense path with the record path under exactly that
# validity (forcing all slots valid would compare stale records of slots whose q is the context
# one-hot).
_CQ = {"key": None, "ids": None, "p": None, "valid": None, "would": None, "capture_refusals": 0}


class _RsfDeferredQ:
    """The verify's draft distributions as (dense store, gen slot ids): the stock gather, deferred."""

    def __init__(self, store, slots, draft_len, vocab):
        self.store, self.slots, self.draft_len, self.vocab = store, slots, draft_len, vocab
        self.shape = (slots.shape[0], draft_len, vocab)

    def dim(self):
        return 3

    def gather(self):
        _rsf_cq_densify(self.store, self.slots)
        return self.store[self.slots, : self.draft_len, : self.vocab]


#: Largest request count of the lattice walk that writes the compact-q records (head sampler kWideBlockMaxRows).
_CQ_FOLD_MAX_REQUESTS = 128


def _rsf_cq_store(dp):
    key = (dp.data_ptr(), dp.shape[0], dp.shape[1])
    if _CQ["key"] != key:
        if torch.cuda.is_current_stream_capturing():
            return None
        s, k = dp.shape[0], dp.shape[1]
        _CQ.update(
            key=key,
            ids=torch.zeros(s, k, 16, dtype=torch.int32, device=dp.device),
            p=torch.zeros(s, k, 16, dtype=torch.float32, device=dp.device),
            valid=torch.zeros(s, dtype=torch.int32, device=dp.device),
        )
        if _RSF_CQ_MODE == "check":  # check harness only
            _CQ["would"] = torch.zeros(s, dtype=torch.int32, device=dp.device)
    return _CQ


def _rsf_cq_invalidate(slots=None):
    if _CQ["valid"] is None:
        return
    if slots is None:
        _CQ["valid"].zero_()
    else:
        _CQ["valid"].index_fill_(0, slots.to(torch.long), 0)
    if _RSF_CQ_MODE == "check":  # check harness only: the on mode's validity, cleared the same way
        if slots is None:
            _CQ["would"].zero_()
        else:
            _CQ["would"].index_fill_(0, slots.to(torch.long), 0)


def _rsf_cq_densify(dp, slots):
    """Rebuild the dense rows of the stale slots among ``slots`` (the stock zero + scatter), then mark them dense."""
    if _CQ["valid"] is None or _CQ["key"] != (dp.data_ptr(), dp.shape[0], dp.shape[1]):
        return
    slots = slots.to(torch.long)
    v = _CQ["valid"][slots].to(torch.bool)
    keep = (~v).to(dp.dtype)[:, None, None]
    k = _CQ["ids"].shape[1]
    rows = dp[slots, :k] * keep
    ids = _CQ["ids"][slots].to(torch.long)
    vals = torch.where(v[:, None, None], _CQ["p"][slots], rows.gather(2, ids))
    rows.scatter_(2, ids, vals)
    dp[slots, :k] = rows
    _CQ["valid"].index_fill_(0, slots, 0)
    if _RSF_CQ_MODE == "check":
        _CQ["would"].index_fill_(0, slots, 0)  # the on mode densifies these slots here


def _rsf_install_cq():
    from tensorrt_llm._torch.speculative import interface as itf
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    from ..draft_head import head as H

    def wrap_invalidate_all(cls, name):
        orig = getattr(cls, name)

        def f(self, *a, **k):
            out = orig(self, *a, **k)
            _rsf_cq_invalidate()
            return out

        setattr(cls, name, f)

    for name in ("advanced_sample_draft", "advanced_sample_draft_block"):
        if hasattr(itf.SpecWorkerBase, name):
            wrap_invalidate_all(itf.SpecWorkerBase, name)
    wrap_invalidate_all(DFlashWorker, "_sample_dflash2_block")

    orig_ctx = itf.SpecWorkerBase.write_context_onehot_draft_probs

    def ctx(self, spec_metadata, num_contexts, num_gens, draft_len, gen_vocab=None):
        orig_ctx(self, spec_metadata, num_contexts, num_gens, draft_len, gen_vocab)
        if num_contexts > 0 and getattr(spec_metadata, "draft_probs", None) is not None:
            _rsf_cq_invalidate(spec_metadata.batch_slot_ids[:num_contexts])

    itf.SpecWorkerBase.write_context_onehot_draft_probs = ctx
    orig_pad = itf.SpecMetadata.write_padding_onehot_draft_probs

    def pad(self, padding_slot_ids, draft_len):
        orig_pad(self, padding_slot_ids, draft_len)
        if padding_slot_ids and _CQ["valid"] is not None:
            _rsf_cq_invalidate(
                torch.tensor(padding_slot_ids, dtype=torch.long).to(_CQ["valid"].device)
            )

    itf.SpecMetadata.write_padding_onehot_draft_probs = pad

    orig_draft = H.ShardedDraftHeadDFlashWorker._sample_dflash2_block

    def draft(
        self,
        draft_model,
        gen_logits,
        block_hidden_states,
        anchor_tokens,
        spec_metadata,
        num_contexts,
        batch_size,
    ):
        dp = getattr(spec_metadata, "draft_probs", None)
        selector = draft_model.candidate_selector
        full_vocab = selector.predecessor_codebook.shape[0]
        cq = _rsf_cq_store(dp) if dp is not None else None
        if (
            cq is None
            or gen_logits.shape[-1] == full_vocab
            or not self._draft_head_takes(draft_model, gen_logits, spec_metadata, full_vocab)
        ):
            if dp is not None and cq is None and torch.cuda.is_current_stream_capturing():
                _CQ["capture_refusals"] += 1
            out = orig_draft(
                self,
                draft_model,
                gen_logits,
                block_hidden_states,
                anchor_tokens,
                spec_metadata,
                num_contexts,
                batch_size,
            )
            _rsf_cq_invalidate()
            return out
        edges, unary, ids = H.selector_lattice(
            gen_logits,
            block_hidden_states,
            anchor_tokens,
            selector,
            self.mapping,
            self.__dict__.get("_draft_head_allreduce"),
            transform=self._draft_head_transform_for(draft_model, gen_logits),
        )
        gen = slice(num_contexts, batch_size)
        slots = spec_metadata.batch_slot_ids[gen]
        steps = unary.shape[1]
        check = _RSF_CQ_MODE == "check"
        if check:
            dp[slots, :steps, :full_vocab] = dp.new_zeros(())
        spec_metadata.draft_probs_last_dim = full_vocab
        if (
            not check
            and H.draft_path_sample.force_lattice
            and unary.shape[0] <= _CQ_FOLD_MAX_REQUESTS
            and cq["ids"].shape[2] == unary.shape[2]
        ):
            # MUSESPARK_OPEN_DRAFT_HEAD_TAIL=1: the lattice walk writes the compact-q records below itself.
            tokens, _ = H.draft_path_sample.lattice_cq(
                edges,
                unary,
                ids,
                spec_metadata.request_temperatures[gen],
                spec_metadata.request_top_ks[gen],
                spec_metadata.request_top_ps[gen],
                spec_metadata.request_min_ps[gen],
                spec_metadata.request_seeds[gen],
                spec_metadata.request_offsets[gen],
                spec_metadata.rng_draft_slot(0),
                H._RNG_SLOT_SPAN,
                cq["ids"],
                cq["p"],
                cq["valid"],
                slots.to(torch.long),
                H.DRAFT_PATH_SAMPLE_BLOCK,
            )
            return tokens, full_vocab
        tokens, probs = H.draft_path_sample(
            edges,
            unary,
            ids,
            spec_metadata.request_temperatures[gen],
            spec_metadata.request_top_ks[gen],
            spec_metadata.request_top_ps[gen],
            spec_metadata.request_min_ps[gen],
            spec_metadata.request_seeds[gen],
            spec_metadata.request_offsets[gen],
            spec_metadata.rng_draft_slot(0),
            H._RNG_SLOT_SPAN,
            dp if check else None,
            slots if check else None,
            H.DRAFT_PATH_SAMPLE_BLOCK,
        )
        sl = slots.to(torch.long)
        cq["ids"][sl, :steps] = ids.to(torch.int32)
        cq["p"][sl, :steps] = probs.contiguous()
        cq["valid"].index_fill_(0, sl, 0 if check else 1)
        if check:
            cq["would"].index_fill_(0, sl, 1)
        return tokens, full_vocab

    H.ShardedDraftHeadDFlashWorker._sample_dflash2_block = draft

    orig_accept = itf.SpecWorkerBase._accept_draft_tokens

    def accept(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata):
        dp = getattr(spec_metadata, "draft_probs", None) if spec_metadata is not None else None
        num_gens = batch_size - num_contexts
        if (
            dp is None
            or _CQ["valid"] is None
            or num_gens <= 0
            or not self._can_use_rejection_sampling(spec_metadata)
        ):
            return orig_accept(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata)
        if num_contexts == 0 and not spec_metadata.is_ragged_verify:
            logits = self._apply_occurrence_penalties(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
            draft_len = draft_tokens.shape[1]
            stored_vocab = (
                spec_metadata.draft_probs_last_dim
                if spec_metadata.draft_probs_last_dim > 0
                else spec_metadata.draft_probs_vocab_size
            )
            if self._rejection_buffers_valid(
                draft_tokens,
                draft_len,
                stored_vocab,
                num_contexts,
                batch_size,
                logits,
                spec_metadata,
            ):
                dq = _RsfDeferredQ(
                    dp,
                    spec_metadata.batch_slot_ids[num_contexts:batch_size],
                    draft_len,
                    stored_vocab,
                )
                accepted = self._sample_and_accept_draft_tokens_rejection(
                    logits, draft_tokens, dq, num_contexts, batch_size, spec_metadata
                )
                return self._commit_occurrence_counts(accepted, batch_size, spec_metadata)
        _rsf_cq_densify(dp, spec_metadata.batch_slot_ids[num_contexts:batch_size])
        return orig_accept(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata)

    itf.SpecWorkerBase._accept_draft_tokens = accept


if _RSF_MODE == "on" and _RSF_CQ_MODE in ("on", "check"):
    _rsf_install_cq()
    logger.warning(
        f"[musespark_open] rs_fast compact q installed: MUSESPARK_OPEN_RSOPT_COMPACT_Q={_RSF_CQ_MODE}"
    )


# ---- E2 (default OFF): MUSESPARK_OPEN_RSOPT_E2 = off | on | shadow -----------------------------------------------------------------
# A fused rejection-sampling verify for pure decode steps of up to MUSESPARK_OPEN_RSOPT_E2_MAX_ROWS (256: bs <= 32, K = 7) rows. It has the
# same law as the stock body, the same p (soft-capped BF16 target logits, FP32) and the same q (rs_fast A3's compact
# records), but a different Philox stream: each row's target-row window slot (SpecMetadata.seeds / offsets), not the
# acceptance slot. It never sets worker._rs or head.rs (MUSESPARK_OPEN_LEVER_REJECTION_SAMPLER stays off).
#   K1 rs_mr.fold     this rank's logits columns -> 24 words per row {M, Z, the race winner, the candidates' x, digests}
#   exchange          words [rows, 24] all-gathered over the LM head's TP group (TRT-LLM's NCCL allgather; ~25 KB at bs 32)
#   K2 rs_mr.decide   every rank, the same gathered words -> out int32 [B, 8], emit int32 [B]
# Sources:
#   shard  the head left the row resident as this rank's [rows, shard] BF16 LM-head output (head.pending_local: the
#          coop-fold DIST branch, DIST_CHUNK above 128 rows, vocab_parallel_head); W = TP size.
#   full   any other pending head row, gathered as the head gathers it (_gather_now); W = 1, no exchange.
# Hook: TargetHeadDFlashWorker._accept_draft_tokens (outermost) decides on the host. A refused step is handed to the
# previous accept (rs_fast / A4 / B2a exactly as without E2). A taken step passes the still-pending row object down the
# worker MRO to rs_fast A3's compact-q accept, whose rejection body (_rsf_rejection -> _rsf_rejection_deferred, rebound
# here) runs E2 and then the forced-acceptance tail with the same statements as rs_fast's (_e2_force_tail: the draft
# copy, ONE _apply_force_accepted_tokens). verify_fold's rejection_fold then takes (out, num) as given. Any other consumer
# that receives the pending row (a fallback inside the built-in body) gets the stock FP32 rows (head.materialize).
# on: E2's output is used; the kernels are the trap build (an impossible state traps: draft_not_in_record, candidate
# ownership). A NaN target row the chain reaches is counted (nonfinite_reached) and gets a deterministic in-range token;
# the count reaches the log as a rate-limited ERROR line. shadow: rs_fast's output is used; E2 runs after it on the same
# step with the counter build (refusals counted, never sampled) for the counters, the rank-agreement check and the
# natural-acceptance comparison (pre-force emits of both paths).
# Filters (P7): SpecMetadata.has_sampling_filters joins the CUDA graph key (interface.set_sampling_filters_in_graph_key,
# set at setup), and the runner captures the unfiltered advanced graphs separately (its advanced warmup params filter:
# top_k 50 / top_p 0.9 / min_p 0.05). With MUSESPARK_OPEN_RSOPT_E2_KCAP > 0 (default 64) E2 decides filtered rows whose
# top_k is in [1, kcap] (any min_p / top_p on top) by the stock filtered law: filtered graphs run the fold with the
# filters, the word exchange, rs_mr.collect (each rank's ids that can be kept), a second exchange, and the decision
# with the kept set. SpecMetadata.has_wide_sampling_filters (a second graph-key bit, interface
# set_wide_sampling_filters_kcap) marks batches with a row outside that contract; E2 refuses those on the host, so a
# wide graph never contains E2. Unfiltered graphs run exactly the kernels and exchange they ran without filters.
# KCAP 0 (or a failed setup self-test, rs_mr.self_test): E2 refuses every filtered batch, as before.
# A batch E2 hands back reaches rs_fast, which applies top_k / min_p / top_p itself (row_params_f, the built-in
# body's statements; with E2 set up the key counts top_p too, so top_p-only batches also take the filtered graphs).
# Diagnostics: off in on mode, on in shadow. The device counters reach the
# host through an async copy into pinned memory, issued and read on the executor thread at most once per 60 s from the
# interface's per-iteration hook. Never during a capture, no sync, no helper thread.
# Stale records: _CQ["valid"] == 2 means "this slot's record was not written for the
# drafts being verified" (it holds an older step's or the slot's previous occupant's ids / q). _e2_mark_stale turns 1
# into 2 (never 0: a slot without a record stays strict) on the gen slots of every draft step that skips the record
# write: (a) the greedy draft branch (sample_draft_tokens without wants_advanced_draft_sampling, including the draft
# head's TOKENS_ATTR early return), (b) the K = 0 skip_drafting step, (c) a partial-K block (fewer than 7 positions
# written); and (d) at input preparation, on the slots of disaggregated generation requests on their FIRST step on
# this server (runner.py RS_E2_MARK_FIRST_STEP -> SpecMetadata.rs_e2_mark_first): they verify the ctx server's drafts
# (the [0] * K dummy fill) against the previous occupant's record, since no context phase ran here; a first-step slot
# without a record (valid 0) gets an empty one (16 placeholder ids at q 0) and valid 2, so every first step takes
# stock's q_d = 0 rule. The next record write clears
# it (rs_fast's draft hook: 1; densify / invalidations: 0; E2's ctx / pad one-hot hooks, at the next input preparation:
# 1). K2 decides a stale row whose draft is not among the ids by stock's rule (q_d = 0: accepted iff p_d >= FLT_MIN, as
# stock's fast-math chain flushes a denormal p_d; else the residual race), counted stale_first_rows / _rejects / _requests and logged at INFO in every mode; valid 1 without the
# draft still traps. rs_fast reads valid != 0 (rsx_chain.cu, densify .to(bool)): 2 is the record it reads already
# (stock's stale dense row). The hooks are installed by the setup (on and shadow), so off mode is untouched.
# First steps under the stock fix (TLLM_SPEC_DISAGG_FIRST_STEP_NO_DRAFT, on unless a forced acceptance is set or the
# knob is 0): the receipt flags every disaggregated first step with placeholder drafts (greedy included), the runner
# puts its slot in the padding one-hot write (E2's pad hook: the one-hot record, valid 1), and rs_e2_mark_first keeps
# that record (counted "first_step no_draft"). E2 then verifies the placeholders against q = e_0 at every position: the
# placeholder at k is accepted w.p. p_k(0) (in-record q = 1), else the residual max(p_k - e_0, 0) races; speculative
# sampling with a deterministic proposal, the stock-with-fix law (not bitwise: E2's Philox stream). The stale /
# empty-record marks above remain for the first steps the fix leaves alone (a forced acceptance, the knob at 0,
# rejection sampling off), where they reproduce the stock body as before.
# MUSESPARK_OPEN_RSOPT_E2=off: nothing below the knob parse runs. No rs_fast function, class attribute, hook or graph key changes.
#: The kernel sources (rs_mr.cu, rs_mr_kernels.cuh) and their wrapper (rs_mr.py) live in this package's e2/; the wrapper
#: is imported as a module of the package and JIT-builds the kernels (rs_mr.build) at TargetHead construction.
_E2_SOURCE_FILES = ("rs_mr.py", "rs_mr.cu", "rs_mr_kernels.cuh")
#: md5 of each embedded file (integrity check of the embedded sources).
#: Remap padding requests' slots to -1 (strict rows, never a record) and pass an explicit pad mask. Needed while the
#: kernel applies the draft-in-record check to padding requests (the CUDA-graph dummies share one slot whose record is
#: the last writer's); off once the kernel makes padding rows strict itself.
_E2_PAD_SLOT_REMAP = False
#: The base commit the E2 sources were generated against, and the head sampler's source digest (its JIT build name)
#: in that base: head_sampler.cu is the one base file that differs between the supported bases and that E2 does not
#: replace. E2 refuses to set up on a build with another digest, so sources generated for one base never run
#: silently on another.
_E2_BASE_COMMIT = "0f8abe44fa"
_E2_BASE_HEAD_SAMPLER_DIGEST = "fddfc7a0b9a8"
#: Head sampler digests E2 sets up on: the base's, and the base's sources plus head-sampler-only changes on its line
#: that leave every op rs_fast / E2 call byte-identical in source and every draft-step output (tokens, proposal,
#: draft_probs / compact-q rows) bit for bit, with their knobs off or on:
#: a973ec5c1a4f = + MUSESPARK_OPEN_DRAFT_PATH_LATTICE: draft_path_sample's lattice form
#: (draftPathLatticeKernel + draftPathWalkKernel, knob-gated in draftPathSample only);
#: 4780470e1e1d = + the draft_path_sample_lattice op (the fused draft-head tail's last stage, MUSESPARK_OPEN_DRAFT_HEAD_TAIL).
#: fdb1c0555221 = + draft_path_sample_lattice_cq (the lattice walk also writes rs_fast's compact-q records, same values).
#: 90667ecf3c42 = + plain coherent loads of the predecessor-written logits rows in place of __ldg (a read-only
#: load can be hoisted above griddepcontrol.wait by ptxas; the load qualifier changes no value).
#: 1c3e02ae2a63 = 90667ecf3c42 on this release's head sampler: + draft_path_sample's block argument
#: (MUSESPARK_OPEN_DRAFT_PATH_SAMPLE_BLOCK, the same bits at every block; it replaces MUSESPARK_OPEN_RSOPT_DRAFT_PATH_BLOCK) on the
#: serial, lattice and compact-q launches, and the warp / table draft-path kernels.
_E2_HEAD_SAMPLER_DIGESTS = (
    _E2_BASE_HEAD_SAMPLER_DIGEST,
    "a973ec5c1a4f",
    "4780470e1e1d",
    "fdb1c0555221",
    "90667ecf3c42",
    "1c3e02ae2a63",
)
_E2_K = 7
_E2_ROWS_PER_REQUEST = _E2_K + 1
#: MUSESPARK_OPEN_RSOPT_E2_MAX_ROWS: unset = 256 (bs <= 32 at K = 7, the served scope); up to 1024 (bs <= 128, head_sampler.WIDE_MAX_ROWS).
#: Above 256 rows E2 decides with the same law and Philox-slot rule as at <= 256 (exact rejection sampling; not bitwise vs
#: the rs_fast chain it replaces there, as at <= 256). Its per-row kernels and the NCCL word exchange take any row count;
#: the hash table is sized by max_rows. Pair it with wide_split_sampler VP_MAX_ROWS so 257.. -row heads stay sharded.
_E2_MAX_ROWS_DEFAULT = 256
_E2_MAX_ROWS_LIMIT = 1024
#: Host refusal reasons, in device-counter order (diagnostics); "late" covers the checks inside the rejection body.
_E2_REASONS = (
    "block_verification",
    "deferred_draft_probs",
    "context rows",
    "ragged verify",
    "penalties",
    "sampling mode not fused",
    "sampling filters",
    "wide sampling filters",
    "draft len != 7",
    "d2t / draft vocab",
    "rows > max",
    "head.rs set",
    "guided decoding",
    "paged_wide_max_requests",
    "attention dp",
    "cq store missing (capture before setup)",
    "not a pending head row",
    "s2 / row-owner row",
    "source layout",
    "shard width",
    "rejection buffers",
    "late",
)
_E2_REASON_INDEX = {why: i for i, why in enumerate(_E2_REASONS)}
#: Glue counters (device, diagnostics; after the kernel's 32 words).
_E2_G = {
    "verifies": 0,
    "requests": 1,
    "shard_steps": 2,
    "full_steps": 3,
    "rank_disagree": 4,
    "rank_checks": 5,
    "strict_dense_q": 6,
    "real_requests": 7,
    "e2_emit_sum": 8,
    "rsf_emit_sum": 9,
}
_E2_GLUE_WORDS = 16
#: The stale-record INFO line: its counters (rs_mr.STALE_COUNTERS) and its fixed prefix, which a log
#: guard may require (one line per report at most, when stale_first_rows rose).
_E2_STALE_COUNTERS = ("stale_first_rows", "stale_first_rejects", "stale_first_requests")
_E2_STALE_LINE = "[musespark_open] rs_e2: stale-record first steps"
#: The filtered-law line's fixed prefix (WARNING level so it shows at the default log level; one line per report at most,
#: when E2 verified a step since the last report, i.e. at most once per 60 s).
_E2_FILTER_LINE = "[musespark_open] rs_e2 filters:"


def _e2_parse_knobs(env):
    """(mode, max_rows, diag, refusal) from the environment; refusal is None when E2 may install (or mode is off)."""
    mode = env.get("MUSESPARK_OPEN_RSOPT_E2", "off").strip().lower()
    diag = mode == "shadow"
    if mode not in ("off", "on", "shadow"):
        return mode, 0, False, f"MUSESPARK_OPEN_RSOPT_E2={mode!r} is not off | on | shadow"
    if mode == "off":
        return mode, 0, False, None
    fast = env.get("MUSESPARK_OPEN_RSOPT_FAST", "off").strip().lower()
    if fast != "on":
        return (
            mode,
            0,
            diag,
            f"needs MUSESPARK_OPEN_RSOPT_FAST=on (MUSESPARK_OPEN_RSOPT_FAST={fast})",
        )
    cq = env.get("MUSESPARK_OPEN_RSOPT_COMPACT_Q", "off").strip().lower()
    if cq != "on":
        return (
            mode,
            0,
            diag,
            f"needs MUSESPARK_OPEN_RSOPT_COMPACT_Q=on (MUSESPARK_OPEN_RSOPT_COMPACT_Q={cq})",
        )
    xchg = env.get("MUSESPARK_OPEN_RSOPT_E2_XCHG", "nccl").strip().lower()
    if xchg not in ("nccl", "fabric", "check"):
        return mode, 0, diag, f"MUSESPARK_OPEN_RSOPT_E2_XCHG={xchg!r}: nccl | fabric | check"
    raw = env.get("MUSESPARK_OPEN_RSOPT_E2_MAX_ROWS", str(_E2_MAX_ROWS_DEFAULT)).strip()
    try:
        max_rows = int(raw)
    except ValueError:
        return mode, 0, diag, f"MUSESPARK_OPEN_RSOPT_E2_MAX_ROWS={raw!r} is not an integer"
    if (
        not (_E2_ROWS_PER_REQUEST <= max_rows <= _E2_MAX_ROWS_LIMIT)
        or max_rows % _E2_ROWS_PER_REQUEST
    ):
        return (
            mode,
            0,
            diag,
            (
                f"MUSESPARK_OPEN_RSOPT_E2_MAX_ROWS={max_rows}: a multiple of {_E2_ROWS_PER_REQUEST} in "
                f"[{_E2_ROWS_PER_REQUEST}, {_E2_MAX_ROWS_LIMIT}]"
            ),
        )
    lever = env.get("MUSESPARK_OPEN_LEVER_REJECTION_SAMPLER", "off").strip().lower()
    if lever not in ("off", ""):
        return mode, 0, diag, f"MUSESPARK_OPEN_LEVER_REJECTION_SAMPLER={lever} (E2 needs it off)"
    return mode, max_rows, diag, None


_E2_MODE, _E2_MAX_ROWS, _E2_DIAG, _E2_KNOB_REFUSAL = _e2_parse_knobs(_rsf_os.environ)
#: Most top_k the filtered law takes (rs_mr.MAX_KCAP).
_E2_KCAP_DEFAULT = 64
_E2_KCAP_LIMIT = 128


def _e2_parse_kcap(env):
    """(kcap, error): MUSESPARK_OPEN_RSOPT_E2_KCAP, the largest top_k E2 decides filtered rows for (0: E2 refuses every
    filtered batch). An invalid value turns the filtered law off (error says why)."""
    raw = env.get("MUSESPARK_OPEN_RSOPT_E2_KCAP", str(_E2_KCAP_DEFAULT)).strip()
    try:
        kcap = int(raw)
    except ValueError:
        return 0, f"MUSESPARK_OPEN_RSOPT_E2_KCAP={raw!r} is not an integer"
    if not 0 <= kcap <= _E2_KCAP_LIMIT:
        return 0, f"MUSESPARK_OPEN_RSOPT_E2_KCAP={kcap}: 0..{_E2_KCAP_LIMIT}"
    return kcap, None


_E2_KCAP_KNOB, _E2_KCAP_ERROR = _e2_parse_kcap(_rsf_os.environ)
#: The word exchange's transport (nccl = TRT-LLM's NCCL all-gather; fabric = the model's one-shot projection-gather
#: kernel on an own NVLink-fabric workspace, the same bytes; check = both, NCCL's used, mismatches counted).
_E2_XCHG = _rsf_os.environ.get("MUSESPARK_OPEN_RSOPT_E2_XCHG", "nccl").strip().lower()
#: Fabric gather launch shape: programs x block words per tile (rows * 24 words; 32 rows = 768 words, 128 rows = 3072).
_E2_FX_PROGRAMS = 8
_E2_FX_BLOCK = 256
#: Row counts the setup self-tests (and pre-compiles: ELEMENTS is a Triton constexpr): every E2 step size the
#: knob can serve, i.e. each multiple of _E2_ROWS_PER_REQUEST up to MUSESPARK_OPEN_RSOPT_E2_MAX_ROWS (the loop stops at _E2["max_rows"]);
#: the fabric exchange's rows 8..128 (mbs <= 16) keep 3 calls each, larger row counts (mbs 17..128) 1 call each.
_E2_FX_TEST_ROWS = tuple(range(_E2_ROWS_PER_REQUEST, _E2_MAX_ROWS_LIMIT + 1, _E2_ROWS_PER_REQUEST))
_E2_FX_TEST_REPS_ROWS = 128
_E2 = {
    "ready": False,
    "ops": None,
    "mr": None,
    "cap": None,
    "mapping": None,
    "digest": None,
    "ns": None,
    "max_rows": _E2_MAX_ROWS,
    "diag": _E2_DIAG,
    "step": None,
    "shadow": None,
    "tap": None,
    "prev_accept": None,
    "orig_deferred": None,
    "orig_plain": None,
    "orig_target": None,
    "orig_head_init": None,
    "dev": None,
    "kc": None,
    "gc": None,
    "rc": None,
    "host": None,
    "snap_ev": None,
    "snap_t": 0.0,
    "logged": None,
    "onehot_ids": None,
    "onehot_p": None,
    "pos": None,
    "hash_mul": None,
    "refusals": {},
    "sources": {},
    "marks": {},
    "mark_depth": 0,
    "empty_ids": None,
    "kcap": 0,
    "filt_logged": None,
}


def _e2_refuse(why, detail=None):
    """Count a refusal on the host (eager calls and captures) and, with diagnostics, on the device (every replay)."""
    key = why if detail is None else f"{why} {detail}"
    _E2["refusals"][key] = _E2["refusals"].get(key, 0) + 1
    if _E2["diag"] and _E2["rc"] is not None:
        _E2["rc"].narrow(0, _E2_REASON_INDEX.get(why, _E2_REASON_INDEX["late"]), 1).add_(1)


def _e2_gadd(name, value):
    """Add ``value`` (an int or a device scalar) to glue counter ``name`` (one kernel, captured with the step)."""
    _E2["gc"].narrow(0, _E2_G[name], 1).add_(value)


def _e2_rs_step(self, spec_metadata, num_contexts, batch_size):
    """Whether the built-in acceptance verifies this step by rejection sampling at all (else E2 has nothing to take)."""
    return (
        spec_metadata is not None
        and batch_size > num_contexts
        and self._can_use_rejection_sampling(spec_metadata)
    )


def _e2_stored_vocab(spec_metadata):
    return (
        spec_metadata.draft_probs_last_dim
        if spec_metadata.draft_probs_last_dim > 0
        else spec_metadata.draft_probs_vocab_size
    )


def _e2_host_refusal(self, head, logits, draft_tokens, num_contexts, batch_size, spec_metadata):
    """Why E2 leaves this rejection-sampling step to the previous accept (rs_fast), or None. Rank-uniform facts only, all
    fixed by the CUDA graph key or the deployment, so a captured graph's choice holds on every replay."""
    if _rsf_block_verification():
        return "block_verification"
    if (
        getattr(spec_metadata, "compact_draft_probs", None) is not None
        or getattr(spec_metadata, "draft_probs", None) is None
    ):
        return "deferred_draft_probs"
    if num_contexts != 0:
        return "context rows"
    if getattr(spec_metadata, "is_ragged_verify", False):
        return "ragged verify"
    if getattr(spec_metadata, "enable_penalty", False):
        return "penalties"
    mode = getattr(spec_metadata, "advanced_sampling_mode", None)
    if mode is None or not mode.is_fused:
        return "sampling mode not fused"
    if _E2["kcap"] > 0:
        # Filtered rows with 1 <= top_k <= kcap are E2's; a batch with any other filtered row is wide (missing: refuse).
        if getattr(spec_metadata, "has_wide_sampling_filters", True):
            return "wide sampling filters"
    elif getattr(
        spec_metadata, "has_sampling_filters", True
    ):  # missing (older interface.py): refuse
        return "sampling filters"
    if draft_tokens.dim() != 2 or draft_tokens.shape[1] != _E2_K:
        return "draft len != 7"
    vocab = logits.shape[-1]
    vocab_size = getattr(spec_metadata, "vocab_size", 0)
    if (
        getattr(self, "_d2t", None) is not None
        or _e2_stored_vocab(spec_metadata) != vocab
        or vocab_size not in (0, vocab)
    ):
        return "d2t / draft vocab"
    rows = batch_size * _E2_ROWS_PER_REQUEST
    if rows > _E2["max_rows"]:
        return "rows > max"
    if head.rs is not None:
        return "head.rs set"
    if getattr(self, "guided_decoder", None) is not None:
        return "guided decoding"
    fork = vars(head.lm_head).get("_context_kv_fork")
    if fork is not None and getattr(fork, "paged_wide_max_requests", None) is not None:
        return "paged_wide_max_requests"
    if getattr(head.mapping, "enable_attention_dp", False):
        return "attention dp"
    if _CQ["valid"] is None:
        return "cq store missing (capture before setup)"
    if not head.owns(logits):
        return "not a pending head row"
    if head.pending_s2 or head.pending_row_owner or head.row_owner is not None:
        return "s2 / row-owner row"
    if (
        logits.dim() != 2
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
        or logits.shape[0] < rows
        or vocab % 4
        or vocab < 65536
    ):
        return "source layout"
    local = head.pending_local
    if local is not None:
        world, shard = int(head.lm_head.mapping.tp_size), int(local.shape[-1])
        if (
            local.dim() != 2
            or local.dtype != torch.bfloat16
            or local.stride(1) != 1
            or local.shape[0] < rows
            or not 1 <= world <= 32
            or not (world - 1) * shard < vocab <= world * shard
        ):
            return "shard width"
    if not self._rejection_buffers_valid(
        draft_tokens,
        _E2_K,
        _e2_stored_vocab(spec_metadata),
        num_contexts,
        batch_size,
        logits,
        spec_metadata,
    ):
        return "rejection buffers"
    return None


def _e2_late_refusal(logits, draft_tokens, dq, batch_size):
    """The rejection body's own checks (the host refusal covers them; a hit here is counted as "late")."""
    if _rsf_block_verification():
        return "block_verification"
    if draft_tokens.shape[1] != _E2_K or dq.draft_len != _E2_K:
        return "draft len"
    if dq.vocab != logits.shape[-1]:
        return "draft vocab"
    if logits.shape[0] < batch_size * _E2_ROWS_PER_REQUEST:
        return "rows"
    return None


def _e2_source_of(head, logits):
    """The step's E2 source as the head holds it now (nothing consumed): this rank's shard, or the full row."""
    local = head.pending_local
    vocab = int(logits.shape[-1])
    if local is not None:
        mapping = head.lm_head.mapping
        return {
            "local": local,
            "base": int(mapping.tp_rank) * int(local.shape[-1]),
            "world": int(mapping.tp_size),
            "vocab": vocab,
            "kind": "shard",
        }
    return {"local": logits, "base": 0, "world": 1, "vocab": vocab, "kind": "full"}


def _e2_take_source(head, logits):
    """Consume the pending row for E2: a resident shard is taken as is (no all-gather; _gather_now's state reset),
    any other row is gathered into the pending object as the head gathers it."""
    src = _e2_source_of(head, logits)
    if src["kind"] == "shard":
        head.pending = None
        head.pending_inbox = False
        head.pending_local = None
        head.pending_dist = False
    else:
        gathered = head._gather_now(logits)
        if (
            gathered is not None
        ):  # (a resident shard is handled above; kept for a head that returns a new tensor)
            src = {
                "local": gathered,
                "base": 0,
                "world": 1,
                "vocab": int(logits.shape[-1]),
                "kind": "full",
            }
    _e2_count_source(src["kind"])
    return src


def _e2_count_source(kind):
    """Host count of E2 verifies by source and phase: "eager" calls run their kernels once, "capture" calls record
    them into a graph whose replays only the device counters see (replayed verifies = device verifies - eager)."""
    key = f"{kind} {'capture' if torch.cuda.is_current_stream_capturing() else 'eager'}"
    _E2["sources"][key] = _E2["sources"].get(key, 0) + 1


def _e2_exchange(words, world):
    """The words of every rank of the LM head's TP group, [world, rows, cols] in rank order: the NCCL all-gather the
    head's own logits gather uses (tensorrt_llm._torch.distributed.allgather over lm_head.mapping, the model's
    MPI-bootstrapped communicator, captured in CUDA graphs like that gather). No torch.distributed process group or
    rendezvous."""
    from tensorrt_llm._torch.distributed import allgather

    if _E2_XCHG == "nccl" or _E2.get("fx") is None:
        return allgather(words, _E2["mapping"], dim=0).view(world, words.shape[0], words.shape[1])
    fab = _e2_fabric_gather(words, world)
    if _E2_XCHG == "check":
        ref = allgather(words, _E2["mapping"], dim=0).view(world, words.shape[0], words.shape[1])
        bad = (ref.view(torch.int32) != fab.view(torch.int32)).any().to(torch.int64)
        _E2["fxc"][0:1].add_(1)
        _E2["fxc"][1:2].add_(bad)
        return ref
    return fab


def _e2_fabric_gather(words, world):
    """E2's words of every rank, [world, rows, cols] FP32 in rank order, gathered one-shot over the NVLink fabric
    by the served projection-gather kernel on E2's own workspace (calls form one ordered chain on every rank, as the NCCL
    collective's already do). LOCAL_COLUMNS = ELEMENTS = rows * 24 makes the kernel's column join a dim-0 concatenation."""
    fx = _E2["fx"]
    rows, cols = words.shape
    n = rows * cols
    if n > fx["slot_words"]:
        raise RuntimeError(
            f"[musespark_open] rs_e2 fabric xchg: {rows} rows exceed the workspace ({fx['slot_words']} words)"
        )
    src = words.contiguous().view(torch.int32).view(-1)
    out = torch.empty((world * n,), dtype=torch.int32, device=words.device)
    fx["kernel"][(_E2_FX_PROGRAMS,)](
        src,
        fx["data"],
        fx["counters"],
        out,
        fx["data"].stride(0),
        fx["slot_words"],
        fx["rank"],
        world,
        n,
        n,
        _E2_FX_PROGRAMS,
        _E2_FX_BLOCK,
        num_warps=4,
    )
    return out.view(torch.float32).view(world, rows, cols)


def _e2_fabric_setup(dev):
    """The fabric exchange's workspace (collective over the LM head's TP group, at E2's setup) and its self-test:
    every row count of _E2_FX_TEST_ROWS, rank-specific bit patterns (NaN / inf / denormal words included), fabric vs the NCCL
    gather word for word; any mismatch on any rank raises on every rank."""
    from tensorrt_llm._mnnvl_utils import MnnvlMemory
    from tensorrt_llm._torch.distributed import allgather
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.models import musespark_open_projection_gather as _pg

    m = _E2["mapping"]
    world = m.tp_size
    if not all(Distributed.get(m).tp_allgather(MnnvlMemory.supports_mnnvl())):
        raise RuntimeError("[musespark_open] rs_e2 fabric xchg requires NVLink on every TP rank")
    MnnvlMemory.initialize()
    # The widest call: the first round's 24 words, or the collect round's words in filtered graphs.
    cols = max(24, _E2["mr"].collect_words(_E2["kcap"])) if _E2["kcap"] > 0 else 24
    slot_words = _E2["max_rows"] * cols
    owner = _pg._ProjectionMnnvlMemory(m, 2 * world * slot_words * _pg._PAYLOAD_WORD_BYTES)
    record = type(owner).allocated_map[owner.ptr]
    if record.comm_size != world or record.comm_rank != m.tp_rank:
        raise RuntimeError(
            "[musespark_open] rs_e2 fabric xchg allocation does not match the TP group"
        )
    data = owner.as_torch_strided_tensor(torch.int64)
    data[m.tp_rank].zero_()
    counters = torch.zeros(_E2_FX_PROGRAMS, dtype=torch.uint64, device=dev)
    torch.cuda.synchronize(dev)
    Distributed.get(m).tp_allgather(True)
    _E2["fx"] = {
        "owner": owner,
        "data": data,
        "counters": counters,
        "slot_words": slot_words,
        "rank": m.tp_rank,
        "kernel": _pg._gather_columns,
    }
    _E2["fxc"] = torch.zeros(2, dtype=torch.int64, device=dev)
    from tensorrt_llm._utils import prefer_pinned

    _E2["fxh"] = torch.zeros(2, dtype=torch.int64, pin_memory=prefer_pinned())
    _E2["fx_logged"] = [0, 0]
    bad = torch.zeros(1, dtype=torch.int64, device=dev)
    # NaN 0x7FC00000, -inf 0xFF800000, min denormal 0x00000001, -0.0 0x80000000, FLT_MAX 0x7F7FFFFF, 0xFFFFFFFF (signed int32)
    special = torch.tensor(
        [2143289344, -8388608, 1, -2147483648, 2139095039, -1], dtype=torch.int32, device=dev
    )
    tested = 0
    for rows in _E2_FX_TEST_ROWS:
        if rows > _E2["max_rows"]:
            break
        for rep_ in range(3 if rows <= _E2_FX_TEST_REPS_ROWS else 1):
            n = rows * 24
            k = torch.arange(n, dtype=torch.int64, device=dev)
            bits = (k * 2654435761 + (m.tp_rank + 1) * 97531 + rows * 7 + rep_ * 13) & 0xFFFFFFFF
            bits = torch.where(bits >= (1 << 31), bits - (1 << 32), bits).to(torch.int32)
            bits[: special.numel()] = special
            words = bits.view(torch.float32).view(rows, 24)
            fab = _e2_fabric_gather(words, world)
            ref = allgather(words, m, dim=0).view(world, rows, 24)
            bad += (ref.view(torch.int32) != fab.view(torch.int32)).sum()
            tested += 1
        if _E2["kcap"] > 0:
            # The collect round's width (every row count a filtered graph can capture; compiles its kernel too).
            n = rows * cols
            k = torch.arange(n, dtype=torch.int64, device=dev)
            bits = (k * 2654435761 + (m.tp_rank + 1) * 97531 + rows * 11) & 0xFFFFFFFF
            bits = torch.where(bits >= (1 << 31), bits - (1 << 32), bits).to(torch.int32)
            bits[: special.numel()] = special
            words = bits.view(torch.float32).view(rows, cols)
            fab = _e2_fabric_gather(words, world)
            ref = allgather(words, m, dim=0).view(world, rows, cols)
            bad += (ref.view(torch.int32) != fab.view(torch.int32)).sum()
            tested += 1
    everyone = allgather(bad.view(torch.float32), m, dim=0).view(
        torch.int64
    )  # [W] (bytes as fp32 words, as _e2_diag_step)
    torch.cuda.synchronize(dev)
    total = int(everyone.sum().item())
    if total != 0:
        raise RuntimeError(
            f"[musespark_open] rs_e2 fabric xchg SELFTEST FAIL: {total} words differ from the NCCL gather "
            f"(per rank {everyone.tolist()})"
        )
    logger.warning(
        f"[musespark_open] rs_e2 fabric xchg SELFTEST PASS: {tested} calls, rows "
        f"{_E2_FX_TEST_ROWS[0]}..{min(_E2_FX_TEST_ROWS[-1], _E2['max_rows'])}, W {world}, 0 words differ "
        f"(mode {_E2_XCHG})"
    )


def _e2_fx_report():
    if _E2.get("fxh") is None:
        return
    calls, bad = _E2["fxh"].tolist()
    if (calls, bad) != tuple(_E2["fx_logged"]):
        msg = f"[musespark_open] rs_e2 xchg check: calls {calls} mismatching {bad}"
        (logger.error if bad else logger.warning)(msg)
        _E2["fx_logged"] = [calls, bad]


def _e2_verify(self, src, draft_tokens, dq, batch_size, spec_metadata):
    """E2 on a step: pre-force (out int32 [B, 8], emit int32 [B], tok int32 [B, 7], slots int64 [B], pad int32 [B] or
    None). K1 on this rank's columns, the exchange (W > 1), K2 on every rank."""
    mr, ops = _E2["mr"], _E2["ops"]
    rows = batch_size * _E2_ROWS_PER_REQUEST
    tok = draft_tokens.to(torch.int32).contiguous()
    slots = dq.slots.to(torch.int64).contiguous()
    dummy = int(getattr(spec_metadata, "dummy_slot_row", 0))
    pad = None
    if dummy > 0:
        # interface.py _zero_padding_rows' rule: a request routed to the dummy slot is padding (zero logits, never kept).
        is_pad = slots == dummy
        pad = is_pad.to(torch.int32)
        if _E2_PAD_SLOT_REMAP:
            slots = slots.masked_fill(is_pad, -1)
    rsrc = mr.RowSource.from_store(
        _CQ["ids"],
        _CQ["p"],
        _CQ["valid"],
        slots,
        tok,
        dummy_slot=dummy if dummy > 0 else -1,
        pad=pad,
    )
    seeds, offsets = self._rng_state_per_token(spec_metadata, rows)
    top_ks, top_ps, min_ps = (
        spec_metadata.top_ks[:rows],
        spec_metadata.top_ps[:rows],
        spec_metadata.min_ps[:rows],
    )
    # A filtered graph (has_sampling_filters is a graph-key field) takes the filtered law's collect round.
    kcap = _E2["kcap"] if getattr(spec_metadata, "has_sampling_filters", False) else 0
    local = src["local"][:rows]
    temps = spec_metadata.temperatures[:rows]
    world = src["world"]
    if kcap:
        words = mr.fold(
            ops,
            local,
            src["base"],
            src["vocab"],
            _E2["cap"],
            temps,
            seeds,
            offsets,
            rsrc,
            top_ks=top_ks,
            top_ps=top_ps,
            min_ps=min_ps,
            kcap=kcap,
        )
    else:
        words = mr.fold(
            ops, local, src["base"], src["vocab"], _E2["cap"], temps, seeds, offsets, rsrc
        )
    gathered = _e2_exchange(words, world) if world > 1 else words.view(1, rows, words.shape[1])
    gathered2 = None
    if kcap:
        cwords = mr.collect(
            ops,
            local,
            src["base"],
            src["vocab"],
            _E2["cap"],
            temps,
            seeds,
            offsets,
            rsrc,
            top_ks,
            top_ps,
            min_ps,
            kcap,
            gathered,
        )
        gathered2 = (
            _e2_exchange(cwords, world) if world > 1 else cwords.view(1, rows, cwords.shape[1])
        )
    out, emit, _ = mr.decide(
        ops,
        gathered,
        src["vocab"],
        rsrc,
        seeds,
        offsets,
        top_ks,
        top_ps,
        min_ps,
        counters=_E2["kc"],
        gathered2=gathered2,
        kcap=kcap,
    )
    return out, emit, tok, slots, pad


def _e2_force_tail(self, out, emit, tok, k, spec_metadata):
    """rs_fast _rsf_rejection_deferred's tail, statement for statement (glue_tests pin it): (out, emit + 1), the forced
    draft copy, ONE _apply_force_accepted_tokens. verify_fold's rejection_fold then takes the pair as given."""
    num = emit + 1
    if self.force_num_accepted_tokens != 0.0:
        out[:, 1 : k + 1].copy_(tok)
    num = self._apply_force_accepted_tokens(num, 0, k, spec_metadata=spec_metadata)
    return out, num


def _e2_hash(out, emit):
    """A per-step signature of (tokens, emits): sum_i (v_i + 2) m_i with fixed odd m_i < 2^31 (each term < 2^62; the
    int64 sum wraps mod 2^64, the same on every rank and in any reduction order)."""
    v = torch.cat((out.reshape(-1), emit)).to(torch.int64) + 2
    return (v * _E2["hash_mul"][: v.numel()]).sum().view(1)


def _e2_diag_step(src, out, emit, tok, slots, pad, dq, batch_size, spec_metadata):
    """Diagnostics of one E2 verify (device ops only, captured with the step): the source, the rank agreement of the
    outputs over the LM head's TP group and the strict rows whose dense q is not one-hot at the draft (inexact)."""
    from tensorrt_llm._torch.distributed import allgather

    _e2_gadd("verifies", 1)
    _e2_gadd("requests", batch_size)
    _e2_gadd("shard_steps" if src["kind"] == "shard" else "full_steps", 1)
    h = _e2_hash(out, emit)
    everyone = allgather(h.view(torch.float32), _E2["mapping"], dim=0).view(
        torch.int64
    )  # [W] (bytes as fp32 words)
    _e2_gadd("rank_disagree", (everyone.max() != everyone.min()).to(torch.int64))
    _e2_gadd("rank_checks", 1)
    dp = getattr(spec_metadata, "draft_probs", None)
    if dp is not None:
        sl = dq.slots.to(torch.long)
        strict = _CQ["valid"][sl] == 0
        if pad is not None:
            strict = strict & (pad == 0)
        qd = dp[
            sl[:, None], _E2["pos"][None, :_E2_K], tok.to(torch.long).clamp(0, dp.shape[-1] - 1)
        ]
        _e2_gadd("strict_dense_q", (strict[:, None] & (qd != 1.0)).sum())


def _e2_on_verify(self, st, logits, draft_tokens, dq, num_contexts, batch_size, spec_metadata):
    """The on-mode rejection body of a step the accept marked: E2, then the forced-acceptance tail."""
    why = _e2_late_refusal(logits, draft_tokens, dq, batch_size)
    if why is not None:
        _e2_refuse("late", why)
        return _E2["orig_deferred"](
            self,
            st["head"].materialize(logits),
            draft_tokens,
            dq,
            num_contexts,
            batch_size,
            spec_metadata,
        )
    src = _e2_take_source(st["head"], logits)
    out, emit, tok, slots, pad = _e2_verify(self, src, draft_tokens, dq, batch_size, spec_metadata)
    if _E2["diag"]:
        _e2_diag_step(src, out, emit, tok, slots, pad, dq, batch_size, spec_metadata)
    return _e2_force_tail(self, out, emit, tok, draft_tokens.shape[1], spec_metadata)


def _e2_shadow_verify(self, sh, draft_tokens, dq, batch_size, spec_metadata):
    """Shadow: E2 on the step rs_fast just verified (its source kept by the accept), counters only."""
    _e2_count_source(sh["src"]["kind"])
    out, emit, tok, slots, pad = _e2_verify(
        self, sh["src"], draft_tokens, dq, batch_size, spec_metadata
    )
    _e2_diag_step(sh["src"], out, emit, tok, slots, pad, dq, batch_size, spec_metadata)
    real = emit >= 0  # the counter build refuses with emit -1
    if pad is not None:
        real = real & (pad == 0)
    _e2_gadd("real_requests", real.sum())
    _e2_gadd("e2_emit_sum", emit.masked_fill(~real, 0).sum())
    rsf_emit = sh.get("rsf_emit")
    if rsf_emit is not None:
        _e2_gadd("rsf_emit_sum", rsf_emit.masked_fill(~real, 0).sum())


def _e2_rejection_deferred(self, logits, draft_tokens, dq, num_contexts, batch_size, spec_metadata):
    """rs_fast's A3 rejection body (rebound): E2 on the step the accept marked; shadow: rs_fast, then E2 alongside."""
    st = _E2["step"]
    if st is not None and logits is st["x"]:
        _E2["step"] = None  # consumed once
        return _e2_on_verify(
            self, st, logits, draft_tokens, dq, num_contexts, batch_size, spec_metadata
        )
    sh = _E2["shadow"]
    if sh is not None:
        _E2["shadow"] = None
        _E2["tap"] = sh
        try:
            result = _E2["orig_deferred"](
                self, logits, draft_tokens, dq, num_contexts, batch_size, spec_metadata
            )
        finally:
            _E2["tap"] = None
        _e2_shadow_verify(self, sh, draft_tokens, dq, batch_size, spec_metadata)
        return result
    return _E2["orig_deferred"](
        self, logits, draft_tokens, dq, num_contexts, batch_size, spec_metadata
    )


def _e2_plain(logits):
    """rs_fast's _rsf_a4_plain (rebound): a fallback consumer handed the marked pending row gets the stock FP32 rows."""
    st = _E2["step"]
    if st is not None and logits is st["x"]:
        _E2["step"] = None
        _e2_refuse("late", "plain")
        return st["head"].materialize(logits)
    return _E2["orig_plain"](logits)


def _e2_tap_target(self, logits, spec_metadata, batch_size, k):
    """rs_fast's _rsf_target (rebound in shadow): its chain, recording the pre-force emits of the shadowed step."""
    rowp, chain = _E2["orig_target"](self, logits, spec_metadata, batch_size, k)
    tap = _E2["tap"]
    if tap is None:
        return rowp, chain

    def chain_tap(store, slots, tok, seed, offset, out, acc, emit, ci=None, cp=None, cv=None):
        chain(store, slots, tok, seed, offset, out, acc, emit, ci, cp, cv)
        if tap.get("rsf_emit") is None:
            tap["rsf_emit"] = emit

    return rowp, chain_tap


def _e2_accept(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata):
    """TargetHeadDFlashWorker._accept_draft_tokens with E2 in front (installed outermost)."""
    prev = _E2["prev_accept"]
    if not _E2["ready"] or not _e2_rs_step(self, spec_metadata, num_contexts, batch_size):
        return prev(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata)
    head = self._split_sampler_head
    why = _e2_host_refusal(
        self, head, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    )
    if why is not None:
        _e2_refuse(why)
        return prev(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata)
    if _E2_MODE == "shadow":
        # rs_fast verifies the step as without E2; E2 reads the same row afterwards (the shard stays referenced; a
        # gathered row is in the pending object once the stock materialize gathered it).
        _E2["shadow"] = {"src": _e2_source_of(head, logits), "rsf_emit": None}
        try:
            return prev(self, logits, draft_tokens, num_contexts, batch_size, spec_metadata)
        finally:
            _E2["shadow"] = None
    # The built-in body with the lever's rs off up to its materialize (skipped: E2 reads the pending row), then the next
    # body in the MRO with the pending object as given (A4's statements).
    head.check_routed(logits, "_accept_draft_tokens")
    _rs_common.check_forced_inert_metadata(spec_metadata, "_accept_draft_tokens")
    _E2["step"] = {"head": head, "x": logits}
    try:
        return super(TargetHeadDFlashWorker, self)._accept_draft_tokens(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        )
    finally:
        _E2["step"] = None


def _e2_write_onehot(slots, draft_len):
    """One-hot records for slots whose dense rows the stock writes one-hot at token 0 (context and padding slots, whose
    placeholder draft is token 0): lane 0 = id 0 at q 1, lanes 1..15 = ids 1..15 at q 0 (distinct, in range; densify
    rebuilds the same dense row), valid 1. The verify then reads them as records (the stock law exactly)."""
    sl = slots.to(torch.long)
    k = min(int(draft_len), _CQ["ids"].shape[1])
    _CQ["ids"][sl, :k] = _E2["onehot_ids"]
    _CQ["p"][sl, :k] = _E2["onehot_p"]
    _CQ["valid"].index_fill_(0, sl, 1)


def _e2_install_onehot_hooks():
    """On mode: after rs_fast's ctx / pad hooks (dense one-hot written, slots invalidated), the one-hot records."""
    from tensorrt_llm._torch.speculative import interface as itf

    prev_ctx = itf.SpecWorkerBase.write_context_onehot_draft_probs

    def ctx(self, spec_metadata, num_contexts, num_gens, draft_len, gen_vocab=None):
        prev_ctx(self, spec_metadata, num_contexts, num_gens, draft_len, gen_vocab)
        if (
            _E2["ready"]
            and num_contexts > 0
            and getattr(spec_metadata, "draft_probs", None) is not None
            and getattr(spec_metadata, "use_rejection_sampling", False)
            and _CQ["valid"] is not None
        ):
            _e2_write_onehot(spec_metadata.batch_slot_ids[:num_contexts], draft_len)

    itf.SpecWorkerBase.write_context_onehot_draft_probs = ctx
    prev_pad = itf.SpecMetadata.write_padding_onehot_draft_probs

    def pad(self, padding_slot_ids, draft_len):
        prev_pad(self, padding_slot_ids, draft_len)
        if (
            _E2["ready"]
            and padding_slot_ids
            and getattr(self, "use_rejection_sampling", False)
            and self.draft_probs is not None
            and _CQ["valid"] is not None
        ):
            dev = _CQ["valid"].device
            ids = torch.tensor(
                list(padding_slot_ids), dtype=torch.long, pin_memory=torch.cuda.is_available()
            )
            _e2_write_onehot(ids.to(dev, non_blocking=True), draft_len)

    itf.SpecMetadata.write_padding_onehot_draft_probs = pad


def _e2_mark_stale(slots):
    """valid 1 -> 2 on ``slots`` (a device int tensor of compact-store slots, e.g. a spec_metadata.batch_slot_ids
    slice): "the latest draft step did not write this slot's record". 0 (no record) and 2 stay as they are. Device ops
    only (index_select, compare, add, index_copy_; equal values for a repeated slot): no host sync, capture-safe. A no-op
    before the setup or before rs_fast allocated the store."""
    valid = _CQ["valid"]
    if not _E2["ready"] or valid is None or slots is None or slots.numel() == 0:
        return
    sl = slots.to(torch.long)
    cur = valid.index_select(0, sl)
    valid.index_copy_(0, sl, cur + (cur == 1).to(cur.dtype))


def _e2_mark_count(kind):
    """Host count of mark calls by branch and phase ("capture" calls record the mark into a graph: its replays mark
    without a host count)."""
    key = f"{kind} {'capture' if torch.cuda.is_current_stream_capturing() else 'eager'}"
    _E2["marks"][key] = _E2["marks"].get(key, 0) + 1


#: The empty stale record (v6): 16 placeholder ids, the vocabulary's last 16 (distinct, in range and >= 0: rs_fast's
#: densify gathers / scatters the dense row at the record's ids, so -1 would be a device-side index error), all at q 0.
_E2_EMPTY_RECORD_LANES = 16


def _e2_empty_ids(vocab, device):
    """int32 [16]: the empty record's placeholder ids (vocab - 16 .. vocab - 1), built once per (vocab, device)."""
    key = (int(vocab), str(device))
    got = _E2.get("empty_ids")
    if got is None or got[0] != key:
        got = (
            key,
            torch.arange(
                int(vocab) - _E2_EMPTY_RECORD_LANES, int(vocab), dtype=torch.int32, device=device
            ),
        )
        _E2["empty_ids"] = got
    return got[1]


def _e2_mark_first(self, slots, padding_slot_ids=()):
    """SpecMetadata.rs_e2_mark_first (the setup installs it, the runner calls it in _prepare_tp_inputs right after
    write_padding_onehot_draft_probs when RS_E2_MARK_FIRST_STEP): every slot of this step's generation requests on their
    first step on this server (host ints) becomes a stale record (valid 2), whatever its state, so E2 applies stock's
    q_d = 0 rule on it:
      valid 1 (the previous occupant's record): kept, marked 2;
      valid 0 (no record: never written, invalidated or densified; v6): an EMPTY record, 16 placeholder ids at q 0 on
        every position (_e2_empty_ids), marked 2. Left at 0, E2's strict race would accept a [0] * 7 draft only
        w.p. p_0 per position while stock, reading a zero q row, accepts all seven;
      valid 2: stays.
    The empty record means q = 0 to every consumer: E2 (the draft is not among the placeholders -> the stale rule; a
    rejection's residual races the whole vocabulary on e^x, stock's max(p - 0, 0)), rs_fast's chain (q 0 at every id)
    and rs_fast's densify (an all-zero dense row). A slot the padding hook one-hot'ed in this same step
    (``padding_slot_ids``: valid 1, the placeholder record) keeps it: with the stock fix (interface.py) that is every
    first step with placeholder drafts (counted "first_step no_draft"); the stale / empty-record mark covers the first
    steps the fix leaves alone (a forced acceptance, the knob at 0). Eager (the input preparation): a pinned
    non-blocking upload, as the padding hook does, then device ops only (no host sync); never inside a capture (a graph
    would bake the slots in)."""
    valid = _CQ["valid"]
    if not _E2["ready"] or valid is None or not slots:
        return
    if torch.cuda.is_current_stream_capturing():
        _e2_mark_count("first_step skipped")
        return
    skip = {int(s) for s in padding_slot_ids or ()}
    keep = [int(s) for s in slots if s is not None and int(s) not in skip]
    if len(keep) < sum(1 for s in slots if s is not None):
        # first steps already one-hot'ed (the stock fix): their one-hot record stays
        _e2_mark_count("first_step no_draft")
    if not keep:
        return
    ids = torch.tensor(keep, dtype=torch.long, pin_memory=torch.cuda.is_available())
    sl = ids.to(valid.device, non_blocking=True)
    vocab = int(_e2_stored_vocab(self))
    if vocab < _E2_EMPTY_RECORD_LANES:
        # no room for the placeholders (never at MuseSpark's vocabulary): v5's mark, 1 -> 2 only
        _e2_mark_count("first_step 1->2 only")
        _e2_mark_stale(sl)
        return
    _e2_mark_count("first_step")
    fresh = (valid.index_select(0, sl) == 0).view(-1, 1, 1)
    _CQ["ids"].index_copy_(
        0,
        sl,
        torch.where(fresh, _e2_empty_ids(vocab, valid.device), _CQ["ids"].index_select(0, sl)),
    )
    _CQ["p"].index_copy_(0, sl, torch.where(fresh, 0.0, _CQ["p"].index_select(0, sl)))
    valid.index_fill_(0, sl, 2)


def _e2_draft_head_module():
    """kernels/draft_head/head.py (ShardedDraftHeadDFlashWorker), imported as rs_fast's compact-q install imports it."""
    from ..draft_head import head as H

    return H


#: The draft-step methods the stale-record mark wraps: (module key, class name, method).
_E2_MARK_HOOKS = (
    ("itf", "SpecWorkerBase", "sample_draft_tokens"),
    ("itf", "SpecWorkerBase", "skip_drafting"),
    ("H", "ShardedDraftHeadDFlashWorker", "sample_draft_tokens"),
    ("H", "ShardedDraftHeadDFlashWorker", "_sample_dflash2_block"),
)


def _e2_install_stale_marks(itf, H):
    """The stale-record mark after each draft step that skips the record write (the setup, once; on and shadow):
    (a) the greedy branch: SpecWorkerBase.sample_draft_tokens (interface.py, the not-advanced branch) and
        ShardedDraftHeadDFlashWorker.sample_draft_tokens (draft_head/head.py: its TOKENS_ATTR early return never
        reaches the base method), when not spec_metadata.wants_advanced_draft_sampling; a depth count marks once per
        call chain, at the outermost return (the draft head's method calls the base one through super());
    (b) SpecWorkerBase.skip_drafting (runtime draft len 0): every gen slot of the step;
    (c) a partial-K block: ShardedDraftHeadDFlashWorker._sample_dflash2_block (rs_fast's compact-q hook: positions :K
        of the record and valid 1; its fallback invalidates instead) when K < 7: positions K..6 hold an older step's.
    Each mark follows the wrapped body on the stream, so it lands after any write that body made. The advanced
    branch's own record write (rs_fast's hook at K = 7) sets valid 1 again; E2's ctx / pad one-hot hooks write valid 1
    at the next input preparation."""

    def wrap_sample(cls):
        orig = cls.sample_draft_tokens

        def sample_draft_tokens(self, logits, spec_metadata, batch_size, **kwargs):
            _E2["mark_depth"] += 1
            try:
                tokens = orig(self, logits, spec_metadata, batch_size, **kwargs)
            finally:
                _E2["mark_depth"] -= 1
            if (
                _E2["mark_depth"] == 0
                and _E2["ready"]
                and spec_metadata is not None
                and not getattr(spec_metadata, "wants_advanced_draft_sampling", True)
            ):
                _e2_mark_count("greedy")
                _e2_mark_stale(
                    spec_metadata.batch_slot_ids[kwargs.get("num_contexts", 0) : batch_size]
                )
            return tokens

        cls.sample_draft_tokens = sample_draft_tokens

    wrap_sample(itf.SpecWorkerBase)
    wrap_sample(H.ShardedDraftHeadDFlashWorker)
    orig_skip = itf.SpecWorkerBase.skip_drafting

    def skip_drafting(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
    ):
        out = orig_skip(
            self,
            input_ids,
            position_ids,
            hidden_states,
            logits,
            attn_metadata,
            spec_metadata,
            draft_model,
        )
        if _E2["ready"] and spec_metadata is not None:
            _e2_mark_count("skip_drafting")
            _e2_mark_stale(
                spec_metadata.batch_slot_ids[attn_metadata.num_contexts : attn_metadata.num_seqs]
            )
        return out

    itf.SpecWorkerBase.skip_drafting = skip_drafting
    orig_block = H.ShardedDraftHeadDFlashWorker._sample_dflash2_block

    def sample_block(
        self,
        draft_model,
        gen_logits,
        block_hidden_states,
        anchor_tokens,
        spec_metadata,
        num_contexts,
        batch_size,
    ):
        out = orig_block(
            self,
            draft_model,
            gen_logits,
            block_hidden_states,
            anchor_tokens,
            spec_metadata,
            num_contexts,
            batch_size,
        )
        # gen_logits [num_gens, K, vocab shard]: the block's K is the positions rs_fast's hook writes (unary.shape[1])
        if _E2["ready"] and gen_logits.dim() == 3 and int(gen_logits.shape[1]) < _E2_K:
            _e2_mark_count("partial_k")
            _e2_mark_stale(spec_metadata.batch_slot_ids[num_contexts:batch_size])
        return out

    H.ShardedDraftHeadDFlashWorker._sample_dflash2_block = sample_block


def _e2_load_wrapper():
    """(rs_mr module, sources digest): e2/rs_mr.py imported as a module of this package (its build reads its sources
    next to it); the digest is 12 hex digits of SHA-256 over the three files, for the logs and the rank agreement."""
    from .e2 import rs_mr as module

    here = _rsf_os.path.dirname(_rsf_os.path.abspath(module.__file__))
    h = _rsf_hash.sha256()
    for name in _E2_SOURCE_FILES:
        with open(_rsf_os.path.join(here, name), encoding="utf-8", newline="") as f:
            h.update(f"\n@@FILE@@ {name}\n{f.read()}".encode())
    return module, h.hexdigest()[:12]


def _e2_static_refusal(head):
    """Why E2 cannot run on this rank at all (before the build), or None."""
    from tensorrt_llm._torch.pyexecutor import cuda_graph_runner as cgr
    from tensorrt_llm._torch.speculative import interface as itf

    if (
        not hasattr(itf, "set_sampling_filters_in_graph_key")
        or "has_sampling_filters" not in cgr.KeyType._fields
    ):
        return "interface.py / cuda_graph_runner.py without the has_sampling_filters graph key (E2 needs both)"
    try:
        from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import runner as _runner
    except Exception as e:  # noqa: BLE001
        return f"decoder runner not importable ({type(e).__name__}: {e})"
    if not hasattr(_runner, "NON_GREEDY_NO_FILTER_CAPTURE_SAMPLING_PARAMS"):
        return "runner.py without the unfiltered advanced capture pass (E2 needs it)"
    if not hasattr(_runner, "RS_E2_MARK_FIRST_STEP"):
        return "runner.py without RS_E2_MARK_FIRST_STEP (the first-step stale mark E2 needs)"
    if _RSF["orig"] is None:
        return "rs_fast not installed"
    found = _hs.source_digest()
    if found not in _E2_HEAD_SAMPLER_DIGESTS:
        return (
            f"head sampler sources differ from the E2 build's (base {_E2_BASE_COMMIT}, head sampler sources "
            f"{_E2_BASE_HEAD_SAMPLER_DIGEST}; accepted: {', '.join(_E2_HEAD_SAMPLER_DIGESTS)}); this build has {found}: "
            "E2 stays off"
        )
    mapping = head.lm_head.mapping
    if getattr(head.mapping, "enable_attention_dp", False):
        return "attention dp"
    if not 1 <= int(mapping.tp_size) <= 32 or len(list(mapping.tp_group)) != int(mapping.tp_size):
        return f"LM-head TP group of {mapping.tp_size} ranks"
    if head.rs is not None:
        return "head.rs set (rejection_sampler lever)"
    try:
        H = _e2_draft_head_module()
    except Exception as e:  # noqa: BLE001
        return f"draft head module not importable ({type(e).__name__}: {e}): the stale-record mark wraps it"
    mods = {"itf": itf, "H": H}
    for mod, cls_name, name in _E2_MARK_HOOKS:
        cls = getattr(mods[mod], cls_name, None)
        if cls is None or not callable(vars(cls).get(name)):
            return f"{cls_name}.{name} not found (a hook of the stale-record mark)"
    return None


def _e2_filter_setup(mr, ops, cap, dev):
    """(kcap, note): the filtered law's top_k cap after the knob and the setup self-test (rs_mr.self_test: capOf and
    __expf non-decreasing, __expf(0) == 1, the facts the collect relies on); note says why it is 0 when it is."""
    from tensorrt_llm._torch.speculative import interface as itf

    if _E2_KCAP_ERROR is not None:
        return 0, _E2_KCAP_ERROR
    if _E2_KCAP_KNOB == 0:
        return 0, None
    if not hasattr(itf, "set_wide_sampling_filters_kcap"):
        return 0, "interface.py without the wide sampling-filter graph key"
    with torch.cuda.device(dev):
        bad = mr.self_test(ops, cap)
    logger.info(
        f"[musespark_open] rs_e2 filters self-test: capOf violations {bad[0]}, __expf violations {bad[1]}, "
        f"__expf(0) != 1: {bad[2]}"
    )
    if any(bad):
        return 0, f"self-test failed {bad}"
    return _E2_KCAP_KNOB, None


def _e2_setup(head):
    """Collective over the TP group, at TargetHead construction (before any capture): the build, the agreement, the
    device state and the exchange's communicator, then the graph-key flag."""
    if _E2["ready"] or _E2["ops"] is not None:
        return
    from tensorrt_llm._torch.modules.logit_soft_cap import soft_cap_constants

    reason = _e2_static_refusal(head)
    digest = ns = None
    kcap, kcap_note = 0, None
    if reason is None:
        try:
            mr, digest = _e2_load_wrapper()
            ops = mr.build(
                trap=_E2_MODE == "on", include_dir=_rsf_os.path.dirname(_rs_common.__file__)
            )
            if mr.trap_mode(ops) != (_E2_MODE == "on"):
                reason = "kernel build mode differs from MUSESPARK_OPEN_RSOPT_E2"
            if tuple(getattr(mr, "STALE_COUNTERS", ())) != _E2_STALE_COUNTERS:
                reason = "kernel wrapper without the stale-record counters (embedded sources older than v6)"
            cap = tuple(soft_cap_constants(head.multiplier, head.soft_cap))
            if cap != tuple(mr.soft_cap_constants(head.multiplier, head.soft_cap)):
                reason = f"soft-cap constants {cap} differ from rs_mr's mirror"
            ns = getattr(ops, "name", None) or str(ops)
            _E2.update(mr=mr, ops=ops, cap=cap)
            if reason is None:
                kcap, kcap_note = _e2_filter_setup(mr, ops, cap, head.device)
        except Exception as e:  # noqa: BLE001 (a build failure refuses E2 on every rank; rs_fast keeps the steps)
            reason = f"kernel build failed ({type(e).__name__}: {e})"
    facts = (_E2_MODE, _E2["max_rows"], _E2["diag"], digest, _E2_PAD_SLOT_REMAP, kcap)
    reason = _tp_agreement.agreed_refusal(head.mapping, reason, facts=facts)
    if reason is not None:
        _E2.update(mr=None, ops=None)
        logger.error(
            f"[musespark_open] rs_e2 NOT installed (MUSESPARK_OPEN_RSOPT_E2={_E2_MODE}): {reason}; rs_fast verifies every step"
        )
        return
    from tensorrt_llm._torch.distributed import allgather
    from tensorrt_llm._torch.speculative import interface as itf

    dev = head.device
    _E2["kcap"] = kcap
    n = 32 + _E2_GLUE_WORDS + len(_E2_REASONS)
    _E2["dev"] = torch.zeros(n, dtype=torch.int64, device=dev)
    _E2["kc"], _E2["gc"], _E2["rc"] = (
        _E2["dev"][:32],
        _E2["dev"][32 : 32 + _E2_GLUE_WORDS],
        _E2["dev"][32 + _E2_GLUE_WORDS :],
    )
    from tensorrt_llm._utils import prefer_pinned

    _E2["host"] = torch.zeros(n, dtype=torch.int64, pin_memory=prefer_pinned())
    _E2["logged"] = [0] * n
    _E2["onehot_ids"] = torch.arange(16, dtype=torch.int32, device=dev)
    _E2["onehot_p"] = torch.tensor([1.0] + [0.0] * 15, dtype=torch.float32).to(dev)
    _E2["pos"] = torch.arange(_E2_K, dtype=torch.long, device=dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(0x5EED_E2)
    words = _E2["max_rows"] // _E2_ROWS_PER_REQUEST * (_E2_ROWS_PER_REQUEST + 1)
    _E2["hash_mul"] = (
        torch.randint(1 << 20, 1 << 30, (words,), generator=gen, dtype=torch.int64) * 2 + 1
    ).to(dev)
    _E2["mapping"] = head.lm_head.mapping
    # The exchange's NCCL communicator, created here (every rank at this point) and not inside a capture.
    allgather(
        torch.zeros((_E2_ROWS_PER_REQUEST, 24), dtype=torch.float32, device=dev),
        _E2["mapping"],
        dim=0,
    )
    torch.cuda.synchronize(dev)
    if _E2_XCHG in ("fabric", "check") and _E2["mapping"].tp_size > 1:
        _e2_fabric_setup(dev)
    _e2_install_stale_marks(itf, _e2_draft_head_module())
    # (d) the first-step mark: the method the runner calls, then the runner's flag (its input preparation reads it)
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import runner as _runner

    itf.SpecMetadata.rs_e2_mark_first = _e2_mark_first
    _runner.RS_E2_MARK_FIRST_STEP = True
    _E2.update(digest=digest, ns=ns, ready=True)
    itf.set_sampling_filters_in_graph_key(True, step_hook=_e2_snapshot)
    if kcap > 0:
        itf.set_wide_sampling_filters_kcap(kcap)
    if kcap_note is not None:
        logger.error(
            f"[musespark_open] rs_e2 filtered rows OFF: {kcap_note}; every filtered batch goes to rs_fast"
        )
    logger.warning(
        f"[musespark_open] rs_e2 filters: kcap {kcap} ("
        + (
            f"rows with 1 <= top_k <= {kcap} decided by E2, wide batches to rs_fast; self-test PASS"
            if kcap > 0
            else "every filtered batch to rs_fast"
        )
        + ")"
    )
    logger.warning(
        f"[musespark_open] rs_e2 installed: MUSESPARK_OPEN_RSOPT_E2={_E2_MODE} sources {digest} xchg {_E2_XCHG} "
        f"max_rows {_E2['max_rows']}"
    )
    logger.info(
        f"[musespark_open] rs_e2: kernels {ns} ({'trap' if _E2_MODE == 'on' else 'counter'} build); "
        f"diag {'on' if _E2['diag'] else 'off'}; pad slot remap {'on' if _E2_PAD_SLOT_REMAP else 'off'}; "
        f"LM-head TP {_E2['mapping'].tp_size}; has_sampling_filters joins the CUDA graph key; E2 base "
        f"{_E2_BASE_COMMIT} (head sampler {_E2_BASE_HEAD_SAMPLER_DIGEST}); stale-record mark on (greedy draft, "
        f"skip_drafting, partial-K, first step on this server); disaggregated first-step placeholder verify "
        f"{'on' if itf.disagg_first_step_no_draft_enabled() else 'off'} "
        f"({itf.DISAGG_FIRST_STEP_NO_DRAFT_ENV_VAR})"
    )


def _e2_report(vals):
    """Log the counters a snapshot brought back (executor thread). A rise of nonfinite_reached (or, with diagnostics, of
    rank_disagree / draft_not_in_record) since the last report is an ERROR line; the rest an INFO line (diagnostics)."""
    mr = _E2["mr"]
    kc, gc = vals[:32], vals[32 : 32 + _E2_GLUE_WORDS]
    rc = vals[32 + _E2_GLUE_WORDS :]
    last = _E2["logged"]
    kcl, gcl = last[:32], last[32 : 32 + _E2_GLUE_WORDS]
    nf = mr.COUNTERS["nonfinite_reached"]
    if kc[nf] > kcl[nf]:
        logger.error(
            f"[musespark_open] rs_e2: {kc[nf] - kcl[nf]} request(s) reached a non-finite target logits row "
            f"since the last report ({kc[nf]} in total); each got a deterministic in-range token"
        )
    # Stale-record rows (valid 2, draft outside the record): stock's rule, in every mode (a data condition, not a bug).
    sr, sj, sq = (mr.COUNTERS[n] for n in _E2_STALE_COUNTERS)
    if kc[sr] > kcl[sr]:
        logger.info(
            f"{_E2_STALE_LINE} +{kc[sr] - kcl[sr]} rows ({kc[sr]} total, rejects {kc[sj]}, requests "
            f"{kc[sq]}): stock rule (q_d = 0)"
        )
    # Filtered law (every mode): steps of filtered / unfiltered graphs E2 verified (device, replays included), rows it
    # decided, and the host's filter refusals (eager calls + captures; a refused graph replays without E2).
    st, fs, fr, fsl, fb = (
        mr.COUNTERS[n] for n in ("steps", "filt_steps", "filt_rows", "filt_slow", "filt_bad")
    )
    if kc[st] > kcl[st]:
        ref = _E2["refusals"]
        logger.warning(
            f"{_E2_FILTER_LINE} steps filtered {kc[fs]} unfiltered {kc[st] - kc[fs]}; filtered rows "
            f"{kc[fr]} (slow collect {kc[fsl]}, inconsistent {kc[fb]}); host refusals wide "
            f"{ref.get('wide sampling filters', 0)} filters {ref.get('sampling filters', 0)} (eager + capture); "
            f"kcap {_E2['kcap']}"
        )
    if kc[fb] > kcl[fb]:
        logger.error(
            f"[musespark_open] rs_e2: {kc[fb] - kcl[fb]} filtered row(s) with an inconsistent collect "
            f"({kc[fb]} in total)"
        )
    rd, dn = _E2_G["rank_disagree"], mr.COUNTERS["draft_not_in_record"]
    if _E2["diag"] and (gc[rd] > gcl[rd] or kc[dn] > kcl[dn]):
        logger.error(
            f"[musespark_open] rs_e2 {_E2_MODE}: rank_disagree +{gc[rd] - gcl[rd]} ({gc[rd]} in total), "
            f"draft_not_in_record +{kc[dn] - kcl[dn]} ({kc[dn]} in total)"
        )
    if _E2["diag"]:
        k = {name: kc[i] for name, i in mr.COUNTERS.items()}
        dev_refusals = {w: rc[i] for i, w in enumerate(_E2_REASONS) if rc[i]}
        real = max(gc[_E2_G["real_requests"]], 1)
        al = ""
        if _E2_MODE == "shadow":
            al = (
                f" natural AL (pre-force) e2 {1 + gc[_E2_G['e2_emit_sum']] / real:.4f} rs_fast "
                f"{1 + gc[_E2_G['rsf_emit_sum']] / real:.4f} over {gc[_E2_G['real_requests']]} requests;"
            )
        eager = sum(v for key, v in _E2["sources"].items() if key.endswith(" eager"))
        logger.info(
            f"[musespark_open] rs_e2 {_E2_MODE}: verifies {gc[_E2_G['verifies']]} (replayed "
            f"{gc[_E2_G['verifies']] - eager}) requests {gc[_E2_G['requests']]} "
            f"shard_steps {gc[_E2_G['shard_steps']]} full_steps {gc[_E2_G['full_steps']]} rank_checks "
            f"{gc[_E2_G['rank_checks']]} rank_disagree {gc[rd]} strict_dense_q {gc[_E2_G['strict_dense_q']]};{al} "
            f"kernel {k}; device refusals {dev_refusals}; host refusals "
            f"(eager + capture) {_E2['refusals']}; host sources {_E2['sources']}; stale marks (host, eager + capture) "
            f"{_E2['marks']}"
        )
    _E2["logged"] = list(vals)


def _e2_snapshot():
    """The interface's per-iteration hook (executor thread, before the graph key): at most every 60 s an async copy of the
    device counters into pinned memory; once its event has completed (queried, never waited on), the report."""
    if _E2["dev"] is None or torch.cuda.is_current_stream_capturing():
        return
    ev = _E2["snap_ev"]
    if ev is not None:
        if ev.query():
            _E2["snap_ev"] = None
            _e2_report(_E2["host"].tolist())
            if _E2_XCHG == "check":
                _e2_fx_report()
        return
    now = _rsf_time.time()
    if now - _E2["snap_t"] < 60.0:
        return
    _E2["snap_t"] = now
    _E2["host"].copy_(_E2["dev"], non_blocking=True)
    if _E2_XCHG == "check" and _E2.get("fxc") is not None:
        _E2["fxh"].copy_(_E2["fxc"], non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    _E2["snap_ev"] = ev


def _e2_head_init(self, *a, **kw):
    _E2["orig_head_init"](self, *a, **kw)
    _e2_setup(self)


def _e2_install():
    """Module import with MUSESPARK_OPEN_RSOPT_E2 = on | shadow and valid knobs: rebind rs_fast's verify entry points, put the accept in
    front, wrap TargetHead construction for the (collective) setup; the wrappers stay inert until the setup succeeds."""
    g = globals()
    _E2["orig_deferred"] = g["_rsf_rejection_deferred"]
    g["_rsf_rejection_deferred"] = _e2_rejection_deferred
    _E2["orig_plain"] = g["_rsf_a4_plain"]
    g["_rsf_a4_plain"] = _e2_plain
    if _E2_MODE == "shadow":
        _E2["orig_target"] = g["_rsf_target"]
        g["_rsf_target"] = _e2_tap_target
    _E2["prev_accept"] = TargetHeadDFlashWorker._accept_draft_tokens
    TargetHeadDFlashWorker._accept_draft_tokens = _e2_accept
    _E2["orig_head_init"] = TargetHead.__init__
    TargetHead.__init__ = _e2_head_init
    if _E2_MODE == "on":
        _e2_install_onehot_hooks()


if _E2_MODE != "off":
    if _E2_KNOB_REFUSAL is not None:
        logger.error(
            f"[musespark_open] rs_e2 NOT installed (MUSESPARK_OPEN_RSOPT_E2={_E2_MODE}): {_E2_KNOB_REFUSAL}"
        )
    elif (
        "TargetHead" in globals()
    ):  # target_head.py (glue tests exec this block without the model classes)
        _e2_install()
