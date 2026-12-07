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
"""indexer_topk_shard: the indexer_topk region with the requests sharded over the TP ranks.

The indexer projections and the indexer K cache are replicated over the tensor-parallel
ranks, so on the unsharded path every rank scores and selects the same rows. Here rank ``r``
scores and selects only its contiguous share ``[lo, hi)`` of the requests
(``policy.owned_requests``), and one multicast all-gather (``shard_exchange``) gives every
rank every row:

1. logits: indexer_topk's all-rows kernel (``logits_runner.paged_mqa_logits_rows``, the same
   compiled kernel and configuration) over the rank's requests only, written to their rows
   of the full-batch logits arena. Its per-element arithmetic does not depend on which
   requests one launch holds or how the schedule splits them, so each row's logits are the
   unsharded launch's bit for bit;
2. selection: the layer's native ``TopK`` over the full-batch arena with the KV lengths of
   the other ranks' requests replaced by ``next_n``. It is the same launch as the unsharded
   path's (same launcher key: row count, row stride, ``index_topk``, envelope, ``next_n``,
   hence the same family, template and grid), and every row still re-derives its own plan
   from its own KV length; the other ranks' rows become short rows (identity and ``-1``)
   that read no logits;
3. exchange: the rank's rows to every rank, in place in the caller's top-k rows.

The self-sampling GVR selection keeps no per-request state (``policy`` declines the temporal
GVR, whose prior the caller keeps); every rank then holds the same rows and the caller's
follow-ups (MTP shared rows, cache append, the top-k bridge) read them as before.

Per step, the first sharded layer writes the rank's KV lengths for the selection and the
logits schedule of its requests (DeepGEMM's partition, reproduced by draft_loop's
``_write_schedule``) in one launch; the other layers of the step reuse them.

Diagnostics (``TRTLLM_MODELING_V2_VALIDATE=1``): after the exchange each rank also runs the
unsharded indexer_topk region on all rows into a scratch buffer, twice, and counts on the
device the rows whose gathered selection equals the first unsharded one exactly and as a
set, and the rows whose two unsharded runs agree (the GVR selection orders its output with
shared-memory atomics and resolves exact ties at the threshold the same way, so neither its
order nor its tied members repeat from run to run), with fingerprints of the rank's inputs.
The counters are printed by the next eager call, at the end of serving and at exit.
"""

import atexit
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ..draft_loop.draft_step import _write_schedule
from . import policy

__all__ = ["SHARD_DECISION_COUNTS", "shard_decode_topk", "try_shard_indexer_decode"]

PATH = "indexer_topk_shard"
_NUM_WARPS = 4

SHARD_DECISION_COUNTS: Dict[str, int] = {}


def _record_decision(decision: policy.Decision) -> None:
    key = "engaged" if decision.eligible else decision.reason
    count = SHARD_DECISION_COUNTS.get(key, 0)
    SHARD_DECISION_COUNTS[key] = count + 1
    if count == 0:
        state = "engaged" if decision.eligible else f"unsharded ({decision.reason})"
        logger.info(f"[glm_moe_dsa] {PATH}/shard_decode: first '{state}' decision on this rank")


@triton.jit
def _shard_step_kernel(
    ctx_ptr,  # int32 [>= B] indexer (score-column) KV lengths of the generation requests
    kv_ptr,  # int32 [>= B] logical KV lengths of the generation requests
    kv_sel_ptr,  # int32 [>= B] (out) KV lengths of the selection
    ctx_own_ptr,  # int32 [>= hi - lo] (out) indexer KV lengths of requests [lo, hi)
    sched_ptr,  # int32 [(NUM_SMS + 1) * 2] (out) logits schedule of requests [lo, hi)
    B,
    lo,
    hi,
    NEXT_N: tl.constexpr,
    NUM_SMS: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_SM: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_B)
    live = offs < B
    kv = tl.load(kv_ptr + offs, mask=live, other=0)
    own = (offs >= lo) & (offs < hi)
    # Another rank's request: a short row of NEXT_N tokens (identity and -1, no logits read).
    tl.store(kv_sel_ptr + offs, tl.where(own, kv, NEXT_N), mask=live)
    n = hi - lo
    rmask = offs < n
    ctx = tl.load(ctx_ptr + lo + offs, mask=rmask, other=0)
    tl.store(ctx_own_ptr + offs, ctx, mask=rmask)
    # The schedule ``get_paged_mqa_logits_metadata(ctx[lo:hi].view(-1, 1), 64, NUM_SMS)``.
    _write_schedule(ctx, rmask, n, sched_ptr, 1, NUM_SMS, SPLIT_KV, BLOCK_SM)


@dataclass
class _StepBuffers:
    """Per-device persistent outputs of the per-step launch (stable across graph replays)."""

    kv_sel: torch.Tensor
    ctx_own: torch.Tensor
    schedule: torch.Tensor
    # The dispatch step whose launch last wrote them, and its inputs.
    serial: int = -1
    key: tuple = ()


_STEP_BUFFERS: Dict[int, _StepBuffers] = {}


def _step_buffers(device: torch.device, num_sms: int) -> _StepBuffers:
    index = device.index if device.index is not None else torch.cuda.current_device()
    buffers = _STEP_BUFFERS.get(index)
    if buffers is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"{PATH} step buffers must be created before capture")
        buffers = _StepBuffers(
            kv_sel=torch.zeros((policy.MAX_SHARD_GENERATIONS,), dtype=torch.int32, device=device),
            ctx_own=torch.zeros((policy.MAX_SHARD_GENERATIONS,), dtype=torch.int32, device=device),
            schedule=torch.zeros((num_sms + 1, 2), dtype=torch.int32, device=device),
        )
        _STEP_BUFFERS[index] = buffers
    return buffers


def _prepare_step(
    buffers: _StepBuffers,
    serial: int,
    context_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    lo: int,
    hi: int,
    next_n: int,
    num_sms: int,
    split_kv: int,
) -> None:
    """Write the selection lengths and the logits schedule once per dispatch step."""
    key = (
        context_lens.data_ptr(),
        kv_lens.data_ptr(),
        context_lens.shape[0],
        lo,
        hi,
        next_n,
        num_sms,
        split_kv,
    )
    if buffers.serial == serial and buffers.key == key:
        return
    num_generations = context_lens.shape[0]
    _shard_step_kernel[(1,)](
        context_lens,
        kv_lens,
        buffers.kv_sel,
        buffers.ctx_own,
        buffers.schedule,
        num_generations,
        lo,
        hi,
        NEXT_N=next_n,
        NUM_SMS=num_sms,
        SPLIT_KV=split_kv,
        BLOCK_B=max(2, triton.next_power_of_2(policy.MAX_SHARD_GENERATIONS)),
        BLOCK_SM=triton.next_power_of_2(num_sms + 1),
        num_warps=_NUM_WARPS,
    )
    buffers.serial = serial
    buffers.key = key


def shard_decode_topk(
    *,
    q: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    max_seq_len: int,
    top_k: torch.nn.Module,
    out: torch.Tensor,
    radix_aux_indices: Optional[torch.Tensor],
    radix_aux_logits: Optional[torch.Tensor],
    workspace,
    serial: int,
    split_kv: int,
) -> torch.Tensor:
    """Run the sharded logits + selection and gather every rank's rows into ``out``.

    Args:
        q: ``[B, next_n, H, D]`` float8_e4m3fn indexer queries (all requests).
        weights: ``[B * next_n, H]`` float32 per-head weights.
        k_cache: Fused indexer K page view of this layer.
        block_table: ``[B, max_blocks]`` int32 page table.
        context_lens: ``[B]`` int32 indexer (score-column) KV lengths.
        kv_lens: ``[B]`` int32 logical KV lengths.
        max_seq_len: Capture-stable indexer max sequence length.
        top_k: The layer's native ``TopK`` module.
        out: ``[B * next_n, index_topk]`` int32 caller-owned output (contiguous).
        radix_aux_indices: Native radix scratch (used only by its fallback).
        radix_aux_logits: Native radix scratch (used only by its fallback).
        workspace: ``shard_exchange.ShardExchangeWorkspace`` of the group.
        serial: The dispatch step serial (``dispatch.step_serial``).
        split_kv: DeepGEMM's schedule split for the device SM count.

    Returns:
        ``out`` with every request's rows, identical on every rank.
    """
    from .logits_runner import DEFAULT_CONFIG, _num_sms, paged_mqa_logits_rows

    batch, next_n = q.shape[0], q.shape[1]
    lo, hi = policy.owned_requests(batch, workspace.world, workspace.rank)
    if hi > lo:
        num_sms = _num_sms(q.device)
        buffers = _step_buffers(q.device, num_sms)
        _prepare_step(buffers, serial, context_lens, kv_lens, lo, hi, next_n, num_sms, split_kv)
        rows = slice(lo * next_n, hi * next_n)
        logits = paged_mqa_logits_rows(
            q[lo:hi],
            k_cache,
            weights[rows],
            buffers.ctx_own[: hi - lo],
            block_table[lo:hi],
            buffers.schedule,
            max_seq_len,
            config=DEFAULT_CONFIG,
            total_rows=batch * next_n,
            row_offset=lo * next_n,
        )
        kv_sel = buffers.kv_sel[:batch]
        top_k(
            logits,
            out,
            is_prefill=False,
            sequence_lengths=kv_sel,
            scan_lengths=kv_sel,
            row_kv_lens=None,
            next_n=next_n,
            max_seq_len=max_seq_len,
            gvr_ext_kwargs=None,
            radix_aux_indices=radix_aux_indices,
            radix_aux_logits=radix_aux_logits,
        )
    workspace.all_gather_rows(out, lo * next_n, hi * next_n)
    return out


def _split_kv(device: torch.device) -> Optional[int]:
    from ..draft_loop import draft_step
    from .logits_runner import _num_sms

    return draft_step.schedule_self_check(_num_sms(device), device)


def try_shard_indexer_decode(
    indexer,
    metadata,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    token_offset: int,
    num_gen_tokens: int,
    out: torch.Tensor,
) -> bool:
    """Adapter entry: run the GEN region of ``Indexer.sparse_attn_indexer`` sharded.

    The decision reads only host state identical on every rank of the tensor-parallel group
    (the shapes of the step, the group size, the workspace that every rank created or failed
    together), all before any device work, so a ``False`` return leaves no side effect and
    every rank runs the unsharded path alike.

    Args/Returns: as ``indexer_decode.try_indexer_decode``.
    """
    from ... import dispatch
    from .logits_runner import ensure_compiled
    from .shard_exchange import ShardExchangeWorkspace

    num_contexts = metadata.num_contexts
    num_generations = metadata.num_generations
    gen_seq_lens = metadata.seq_lens[num_contexts : num_contexts + num_generations]
    uniform = num_generations > 0 and bool(
        (gen_seq_lens == num_gen_tokens // num_generations).all()
    )
    top_k = indexer.top_k
    k_cache = metadata.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx)
    block_table = metadata.indexer_k_cache_block_offsets
    mapping = getattr(metadata, "mapping", None)
    max_seq_len = metadata.get_indexer_max_seq_len()
    world = mapping.tp_size if mapping is not None else 1
    decision = policy.decide_shard(
        world_size=world,
        sm_version=get_sm_version(),
        cute_dsl_available=IS_CUTLASS_DSL_AVAILABLE,
        native_uses_cute_dsl_logits=indexer.use_cute_dsl_paged_mqa_logits,
        use_fp4_indexer=indexer.use_fp4,
        use_gvr_emission=indexer.use_gvr_emission,
        needs_gvr_prior=top_k.needs_gvr_prior,
        is_ragged_verify=metadata.is_ragged_verify,
        expanded_mtp_buffers=metadata.use_expanded_buffers_for_mtp,
        in_mtp_draft_loop=metadata.in_mtp_draft_loop,
        attention_dp=bool(mapping is not None and mapping.enable_attention_dp),
        topk_decode_impl=top_k.decode_implementation.value,
        topk_self_sampling=top_k.gvr_self_sampling,
        index_topk=top_k.top_k,
        compress_ratio=top_k.compress_ratio,
        num_heads=indexer.n_heads,
        head_dim=indexer.head_dim,
        query_dtype=str(q_fp8.dtype),
        query_shape=tuple(q_fp8.shape),
        query_contiguous=q_fp8.is_contiguous(),
        weights_dtype=str(weights.dtype),
        weights_shape=tuple(weights.shape),
        weights_contiguous=weights.is_contiguous(),
        k_cache_dtype=str(k_cache.dtype),
        k_cache_shape=tuple(k_cache.shape),
        block_table_cols=block_table.shape[1],
        max_seq_len=max_seq_len,
        num_contexts=num_contexts,
        token_offset=token_offset,
        num_gen_tokens=num_gen_tokens,
        num_generations=num_generations,
        uniform_verify_width=uniform,
    )
    if decision.eligible and (not out.is_contiguous() or out.data_ptr() % 16):
        decision = policy.Decision(False, "top-k rows are not contiguous 16-byte aligned rows")
    workspace = None
    split_kv = None
    if decision.eligible:
        row_words = top_k.top_k
        max_rows = policy.MAX_SHARD_GENERATIONS * policy.SUPPORTED_NEXT_N
        local_reason = ""
        split_kv = _split_kv(q_fp8.device)
        if split_kv is None:
            local_reason = "DeepGEMM schedule not reproduced"
        # The logits kernel compiles before the group agrees on the workspace, so no rank
        # waits in an exchange while a peer compiles.
        workspace = ShardExchangeWorkspace.get_or_create(
            mapping,
            row_words,
            max_rows,
            local_reason=local_reason,
            prepare=lambda: ensure_compiled(
                q_fp8.device,
                k_cache.shape[1],
                indexer.n_heads,
                indexer.head_dim,
                num_gen_tokens // num_generations,
            ),
        )
        if workspace is None:
            reason = ShardExchangeWorkspace.failure_reason(mapping, row_words, max_rows)
            decision = policy.Decision(
                False,
                f"workspace unavailable: {reason or 'not created before CUDA-graph capture'}",
            )
    dispatch.log_capability(PATH, "shard_decode", decision.eligible, decision.reason)
    _record_decision(decision)
    if not decision.eligible:
        return False

    next_n = num_gen_tokens // num_generations
    gen_rows = slice(token_offset, token_offset + num_gen_tokens)
    gen_reqs = slice(num_contexts, num_contexts + num_generations)
    context_lens = metadata.gen_indexer_kv_lens_cuda_runtime
    assert context_lens is not None
    q = q_fp8[gen_rows].view(num_generations, next_n, indexer.n_heads, indexer.head_dim)
    kv_lens = metadata.kv_lens_cuda_runtime[gen_reqs]
    shard_decode_topk(
        q=q,
        weights=weights[gen_rows],
        k_cache=k_cache,
        block_table=block_table[gen_reqs],
        context_lens=context_lens,
        kv_lens=kv_lens,
        max_seq_len=max_seq_len,
        top_k=top_k,
        out=out,
        radix_aux_indices=metadata.radix_aux_indices,
        radix_aux_logits=metadata.radix_aux_logits,
        workspace=workspace,
        serial=dispatch.step_serial(),
        split_kv=split_kv,
    )
    if dispatch.validate_mode():
        _CHECK.compare(
            out,
            q=q,
            weights=weights[gen_rows],
            k_cache=k_cache,
            block_table=block_table[gen_reqs],
            context_lens=context_lens,
            kv_lens=kv_lens,
            schedule_meta=metadata.scheduler_metadata_buffer,
            max_seq_len=max_seq_len,
            top_k=top_k,
            radix_aux_indices=metadata.radix_aux_indices,
            radix_aux_logits=metadata.radix_aux_logits,
        )
    return True


class _SelfCheck:
    """Validate-mode comparison of the gathered rows with the unsharded region on this rank.

    Device counters (int64, ``NAMES``): rows compared; rows equal to the first unsharded run
    exactly and as a set; rows whose two unsharded runs agree exactly and as a set; rows that
    differ where the unsharded runs agreed; and bit-sum fingerprints of this rank's queries,
    weights, logits and selections, which are equal on every rank exactly when the ranks'
    indexer inputs are replicas. The comparison is ordinary stream work, captured into CUDA
    graphs and evaluated on every replay.
    """

    NAMES = (
        "rows",
        "exact",
        "same_set",
        "unsharded_repeat_exact",
        "unsharded_repeat_same_set",
        "exact_differs_where_repeat_exact",
        "set_differs_where_repeat_same_set",
        # Fingerprints of this rank's own inputs and results (bit sums; equal on every rank
        # exactly when the ranks' indexer inputs are replicas): queries, weights, the first
        # 2048 logit columns of every row (valid columns only), the unsharded selection set,
        # and the gathered selection set.
        "fp_q",
        "fp_weights",
        "fp_logits2048",
        "fp_unsharded_set",
        "fp_gathered_set",
    )

    def __init__(self) -> None:
        self.counters: Optional[torch.Tensor] = None
        self.scratch: Dict[tuple, torch.Tensor] = {}
        self.registered = False
        self.last_report: Optional[Dict[str, int]] = None

    def _buffers(self, out: torch.Tensor):
        if self.counters is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"{PATH} validate counters must be created before capture")
            self.counters = torch.zeros((len(self.NAMES),), dtype=torch.int64, device=out.device)
        key = tuple(out.shape)
        if key not in self.scratch:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"{PATH} validate scratch for {key} created under capture")
            self.scratch[key] = torch.empty((2,) + key, dtype=out.dtype, device=out.device)
        if not self.registered:
            atexit.register(self.report, "exit")
            self.registered = True
        return self.counters, self.scratch[key]

    def compare(self, out: torch.Tensor, **region) -> None:
        from .indexer_decode import decode_topk, paged_mqa_logits

        if not torch.cuda.is_current_stream_capturing() and self.counters is not None:
            self.report("eager call")
        counters, scratch = self._buffers(out)
        q, weights = region["q"], region["weights"]
        next_n = q.shape[1]
        logits = paged_mqa_logits(
            q,
            region["k_cache"],
            weights,
            region["context_lens"],
            region["block_table"],
            region["schedule_meta"],
            region["max_seq_len"],
        )
        cols = min(2048, logits.shape[1])
        row = torch.arange(out.shape[0], device=out.device)
        valid = region["context_lens"].repeat_interleave(next_n) - next_n + row % next_n + 1
        mask = torch.arange(cols, device=out.device)[None, :] < valid[:, None]
        fp_logits = torch.where(mask, logits[:, :cols].view(torch.int32).to(torch.int64), 0).sum()
        fp_q = q.reshape(-1).view(torch.uint8).to(torch.int64).sum()
        fp_w = weights.reshape(-1).view(torch.int32).to(torch.int64).sum()
        for i in range(2):
            decode_topk(
                q=region["q"],
                weights=region["weights"],
                k_cache=region["k_cache"],
                block_table=region["block_table"],
                context_lens=region["context_lens"],
                kv_lens=region["kv_lens"],
                schedule_meta=region["schedule_meta"],
                max_seq_len=region["max_seq_len"],
                top_k=region["top_k"],
                out=scratch[i],
                radix_aux_indices=region["radix_aux_indices"],
                radix_aux_logits=region["radix_aux_logits"],
            )
        base, again = scratch[0], scratch[1]
        base_sorted = base.sort(dim=1).values
        exact = (out == base).all(dim=1)
        same_set = (out.sort(dim=1).values == base_sorted).all(dim=1)
        repeat = (again == base).all(dim=1)
        repeat_set = (again.sort(dim=1).values == base_sorted).all(dim=1)
        counters[0].add_(out.shape[0])
        counters[1].add_(exact.sum())
        counters[2].add_(same_set.sum())
        counters[3].add_(repeat.sum())
        counters[4].add_(repeat_set.sum())
        counters[7].add_(fp_q)
        counters[8].add_(fp_w)
        counters[9].add_(fp_logits)
        counters[10].add_(base_sorted.to(torch.int64).sum())
        counters[11].add_(out.to(torch.int64).sum())
        # Rows where the unsharded region reproduced itself but the gathered row differs.
        counters[5].add_((repeat & ~exact).sum())
        counters[6].add_((repeat_set & ~same_set).sum())

    def report(self, when: str) -> Optional[Dict[str, int]]:
        if self.counters is None:
            return None
        try:
            values = dict(zip(self.NAMES, self.counters.tolist()))
        except Exception:  # noqa: BLE001 - at exit the context may be gone
            return None
        if values != self.last_report or when != "eager call":
            self.last_report = values
            # Diagnostics are printed (as draft_loop's verify counters are), whatever the log level.
            from tensorrt_llm._utils import mpi_rank

            rank = mpi_rank()
            print(f"[glm_moe_dsa] {PATH}/validate rank {rank} ({when}): {values}", flush=True)
        return values


_CHECK = _SelfCheck()


def validate_counters() -> Optional[Dict[str, int]]:
    """The validate-mode counters of this rank (synchronizes), or None outside validate mode."""
    return _CHECK.report("query")
