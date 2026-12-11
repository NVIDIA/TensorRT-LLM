# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-model standalone DSpark on this target: the in-tree DSpark drafter with this target's worker.

The target keeps its own forward; the shell hands the step to ``M3DSparkTailWorker``, the in-tree ``DSparkWorker``
plus the calls the shell makes on its worker (``capture_hidden_states``, ``arm_capture_norm``, ``tail_eligible``,
``prebuild``, ``__call__``) and these exact replacements of in-tree steps, each taking only what it reproduces bit for
bit and handing every other call to the in-tree method:

* the drafter's step glue through the DSpark worker's drafter hooks (``prebuild``): the lean strided-view glue, the
  context K / V store, the step inputs, the context advance + read view (one wide launch from 4096 read-view columns
  up), the block-table refresh (on a 2-D grid), the block-decode index prelude and the q / k RMSNorm + partial RoPE,
  each in one launch; the drafter's linears on this target's MXFP8 GEMV (``mxdraft``); * the one-launch Markov chain
  draft head (``dspark_s4.S4WorkerMixin``); * the strict acceptance and the next-step input tokens in one launch each,
  the draft-forward KV rewind in one launch; * the verify rows' target logits without the gather_ids copy, all-gathered
  and cast in one launch over a multicast workspace (``ops/comm/allgather_cast``); * in a captured decode-only step, the
  layer captures as a copy kernel, the drafter's residual clone as a PDL copy kernel and the post-verify bookkeeping in
  one launch (``ops/m3_verify_bookkeep``); * the drafter's fc as this rank's column shard plus a one-trip all-gather at
  one request (``ops/gemm/m31_fc_shard``).

The drafter's context K/V lives in the separate draft KV cache, which must keep the drafter's projection dtype (BF16):
a pool of another dtype is not bound and the worker falls back to a private arena sized by the served sequence length.
So the drafter never takes the target's KV quantization (NVFP4 under ``kv_cache_config.dtype="nvfp4"``).
"""

from __future__ import annotations

import time
from typing import Tuple

import torch
from torch import nn

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_speculative import (
    external_drafter_config_kwargs,
    get_draft_model,
)
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    should_use_separate_draft_kv_cache,
)
from tensorrt_llm.logger import logger

from .dspark_s4 import MAX_FAST_BATCH, S4WorkerMixin
from .mxdraft import route_mx_linears
from .ops import m3_step_nodes as _step_nodes
from .ops.comm import allgather_cast as _allgather_cast
from .ops.dspark import strict_accept as _strict_accept
from .ops.dspark.dspark_block_tables import enable_parallel_refresh, refresh_block_tables
from .ops.dspark.dspark_ctx_advance import advance_ctx_and_read_view, enable_wide_advance
from .ops.dspark.dspark_ctx_store import fused_ctx_store
from .ops.dspark.dspark_drafter_inputs import drafter_inputs as _drafter_inputs
from .ops.dspark.dspark_forward_indices import forward_indices
from .ops.dspark.dspark_qk_norm_rope import qk_norm_rope
from .ops.embedding.m3_embedding import m3_embedding

# The DSpark worker's drafter hooks ``prebuild`` arms (engine side, the DFlash / DSpark worker's ``enable_*``). The
# target needs every one of them; prebuild refuses a worker without them.
_WORKER_HOOKS = (
    "enable_fused_block_refresh",
    "enable_fused_ctx_advance",
    "enable_fused_ctx_store",
    "enable_fused_drafter_inputs",
    "enable_fused_forward_indices",
    "enable_fused_kv_rewind",
    "enable_fused_qk_norm_rope",
    "enable_lean_glue",
)

_CAPTURE_COPY_LOGGED = [False]


def _capture_copy(spec_metadata, layer_id: int, hidden_states) -> bool:
    """DSparkSpecMetadata.maybe_capture_hidden_states for a residual-free [tokens, hidden]
    tap of the buffer's dtype (its ``destination[:num_tokens].copy_(to_save)``) as one copy kernel; False (the in-tree
    capture runs) for anything else."""
    buf = getattr(spec_metadata, "captured_hidden_states", None)
    layer_to_idx = getattr(spec_metadata, "_layer_to_idx", None)
    hidden_size = getattr(spec_metadata, "hidden_size", None)
    if buf is None or layer_to_idx is None or hidden_size is None:
        return False
    i = layer_to_idx.get(layer_id)
    if (
        i is None
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dim() != 2
        or hidden_states.shape[-1] != hidden_size
        or hidden_states.dtype != buf.dtype
        or buf.dim() != 2
        or hidden_states.shape[0] > buf.shape[0]
    ):
        return False
    dst = buf[: hidden_states.shape[0], i * hidden_size : (i + 1) * hidden_size]
    # No PDL on the kernel's own launch: its edge from the boundary all-reduce stays a full one, as the memcpy node's.
    if not _step_nodes.rows_copy(dst, hidden_states, pdl=False):
        return False
    if not _CAPTURE_COPY_LOGGED[0]:
        _CAPTURE_COPY_LOGGED[0] = True
        logger.info(
            "[M3 dispatch] capture copy kernel taken: drafter layer captures as a copy kernel in the step graph"
        )
    return True


def is_standalone_dspark(spec_config) -> bool:
    """Whether the run speculates with a standalone DSpark drafter (its own checkpoint, ``decoding_type: DSpark``)."""
    return bool(
        spec_config is not None
        and spec_config.spec_dec_mode.use_one_engine()
        and spec_config.spec_dec_mode.is_dspark()
        and not getattr(spec_config, "draft_is_embedded_in_target", False)
    )


class M3EmbedTokens(nn.Module):
    """The target's token embedding as the module the in-tree drafter borrows (``load_weights_from_target_model``).

    The drafter embeds the bonus and mask tokens through ``embed_tokens(ids)``; the target keeps its replicated
    table as a raw tensor and gathers it with ``m3_embedding``, so this module calls the same gather on the same
    table (an exact gather, so the drafter sees the rows the target embeds).
    """

    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self._core = [core]  # not a submodule: the table belongs to the target

    @property
    def weight(self) -> torch.Tensor:
        return self._core[0].w["embed"]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return m3_embedding(ids, self.weight)


def s10c_c_drafter_inputs(
    embed_tokens,
    accepted,
    num_accepted,
    slots,
    ctx_len,
    max_ctx,
    mask_token_id,
    trained_mask_embedding,
    block_size,
    tokens_per_request,
):
    """The drafter's step inputs in one launch (ops/dspark/dspark_drafter_inputs), for this target's
    embedding only: ``M3EmbedTokens`` is an exact gather of the replicated table, so the noise block is table rows (the
    trained mask row if the drafter keeps one). None for any other embedding: the stock path runs."""
    if not isinstance(embed_tokens, M3EmbedTokens):
        return None
    table = embed_tokens.weight
    mask_row = (
        trained_mask_embedding if trained_mask_embedding is not None else table[int(mask_token_id)]
    )
    return _drafter_inputs(
        accepted,
        num_accepted,
        slots,
        ctx_len,
        max_ctx,
        table,
        mask_row,
        block_size,
        tokens_per_request,
    )


# The verify logits' vocab all-gather, concat and fp32 cast run in one launch over a multicast NVLink workspace
# (ops/comm/allgather_cast), bitwise to the NCCL all-gather + strided copy, for verify rows B x (K + 1) up to this many.
A1_MAX_ROWS = 64  # capacity: fixed: allgather_cast.MAX_ROWS
_n3a_logged = False


def _n3a_log_once() -> None:
    global _n3a_logged
    if not _n3a_logged:
        _n3a_logged = True
        logger.info(
            "[M3 dispatch] n3_strict_accept taken: fused strict acceptance + next-step input tokens"
        )


_n3p_logged = False
_n3a_kv_logged = False


def _n3a_kv_log_once() -> None:
    global _n3a_kv_logged
    if not _n3a_kv_logged:
        _n3a_kv_logged = True
        logger.info(
            "[M3 dispatch] n3a_kv_rewind taken: draft-forward KV rewind + kv_lens bump in one launch"
        )


_a1_logged = set()


def _a1_log_once(key, message: str) -> None:
    if key not in _a1_logged:
        _a1_logged.add(key)
        logger.info(message)


def _n3p_log_once() -> None:
    global _n3p_logged
    if not _n3p_logged:
        _n3p_logged = True
        logger.info(
            "[M3 dispatch] n3p_target_logits taken: verify-row logits without the gather_ids copy and the concat"
        )


class M3DSparkWorker(S4WorkerMixin, DSparkWorker):
    """The in-tree ``DSparkWorker`` with the calls this target's shell makes on its worker: the one-launch Markov chain
    (``S4WorkerMixin``), the drafter hooks armed in ``prebuild``, the strict acceptance and the next-step input tokens
    in one launch each, and the verify rows' target logits (``target_logits``). Everything else is the in-tree path."""

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None
    ) -> None:
        """The in-tree DFlash capture: layer output (hidden + residual) into the static capture buffer (in a captured
        step, the same bytes by a copy kernel)."""
        if (
            residual is None
            and torch.cuda.is_current_stream_capturing()
            and _capture_copy(spec_metadata, layer_id, hidden_states)
        ):
            return
        spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)

    def arm_capture_norm(
        self, attn_metadata, spec_metadata, lm_head: nn.Module, draft_model
    ) -> None:
        """No capture norm: DSpark's fc reads the raw captured layers."""
        return None

    def tail_eligible(self, attn_metadata, spec_metadata, lm_head: nn.Module) -> bool:
        """Never: the target logits always go through the logits processor and the in-tree strict accept."""
        return False

    _a1 = None  # the verify all-gather's workspace (allgather_cast's arguments) once set up

    def prebuild(self, lm_head: nn.Module, draft_model) -> None:
        """Outside capture, every rank, in this order: the drafter's residual clone as a PDL copy kernel and the step
        node compiles; the drafter hooks (glue, context store, step inputs, context advance, block-table refresh,
        forward indices, q / k norm + RoPE); the drafter's MXFP8 GEMVs; the one-launch Markov chain's shards, buffers,
        exchange workspace and compiles; the strict-accept compiles (rank-local); the verify all-gather's workspace and
        compiles (collective); the draft-forward KV rewind."""
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        missing = [name for name in _WORKER_HOOKS if not hasattr(self, name)]
        if missing:
            raise RuntimeError(
                f"this MiniMax-M3.1 target needs the DSpark worker's drafter hooks; the worker has no {missing}"
            )
        self._prebuild_step_nodes(lm_head, rank)
        # The drafter's strided-view glue (bitwise).
        self.enable_lean_glue(draft_model, True)
        k = getattr(getattr(self, "spec_config", None), "max_draft_len", 0) or 0
        # The drafter's context K / V epilogue + accept mask + paged store in one launch after the K / V GEMM.
        ctx_store = self.enable_fused_ctx_store(fused_ctx_store)
        # The drafter's step inputs (bonus, positions, noise block) in one launch (integers and row copies).
        inputs = self.enable_fused_drafter_inputs(s10c_c_drafter_inputs)
        # The drafter's context advance + read view in one launch, one wide launch from 4096 read-view columns up.
        advance = self.enable_fused_ctx_advance(advance_ctx_and_read_view)
        advance_wide = enable_wide_advance(bool(advance))
        # The drafter's block-table refresh (decode + placeholder count) in one launch on a (row, column-chunk) grid.
        refresh = self.enable_fused_block_refresh(refresh_block_tables)
        refresh_2d = enable_parallel_refresh(bool(refresh))
        # The draft model's paged block-decode index prelude in one launch.
        indices = self.enable_fused_forward_indices(draft_model, forward_indices)
        # The drafter block's q / k RMSNorm + partial RoPE in one launch (bitwise to flashinfer's three).
        qk = self.enable_fused_qk_norm_rope(draft_model, qk_norm_rope)
        logger.info(
            f"M3.1 DSpark drafter glue on rank {rank}: lean glue on, ctx store {'on' if ctx_store else 'off'}, "
            f"step inputs {'on' if inputs else 'off'}, ctx advance {'on' if advance else 'off'} (wide "
            f"{'on' if advance_wide else 'off'}), block refresh {'on' if refresh else 'off'} (2-D "
            f"{'on' if refresh_2d else 'off'}), forward indices {'on' if indices else 'off'}, q/k norm + RoPE "
            f"{'on' if qk else 'off'}"
        )
        # The drafter's qkv / o / gate_up / down GEMMs on this target's MXFP8 GEMV for the decode passes' rows
        # (B x K, B <= MAX_FAST_BATCH), from the exact MXFP8 form of the shipped weights (drafter-only precision).
        mx = (
            0
            if k <= 0
            else route_mx_linears(draft_model, [b * k for b in range(1, MAX_FAST_BATCH + 1)])
        )
        logger.info(f"M3.1 DSpark: MXFP8 drafter GEMV on {mx} projections on rank {rank}")
        self.prebuild_s4(lm_head, draft_model)
        if lm_head is not None:
            _strict_accept.precompile((self.max_draft_len,), lm_head.weight.device)
        self._a1 = self._prebuild_a1(lm_head) if lm_head is not None else None
        kv_rewind = False
        if lm_head is not None:
            _strict_accept.precompile_kv_rewind(lm_head.weight.device)
            self._n3a_kv_buf = torch.empty(
                _strict_accept.max_requests(), dtype=torch.int32, device=lm_head.weight.device
            )
            kv_rewind = self.enable_fused_kv_rewind(self._n3a_kv_rewind)
        logger.info(
            f"M3.1 DSpark: one-launch draft-forward KV bookkeeping {'on' if kv_rewind else 'off'} on rank {rank}"
        )

    def _prebuild_step_nodes(self, lm_head: nn.Module, rank) -> None:
        """Arm the drafter's captured-step residual clone as a PDL copy kernel, then compile ops/m3_step_nodes'
        kernels (outside capture)."""
        from tensorrt_llm._torch.models import modeling_dflash

        arm = getattr(modeling_dflash, "arm_residual_clone", None)
        if arm is None:
            raise RuntimeError(
                "this MiniMax-M3.1 target needs modeling_dflash.arm_residual_clone (the drafter's residual clone hook)"
            )
        arm(_step_nodes.pdl_clone)
        logger.info(f"M3.1 DSpark: drafter residual clone as a PDL copy kernel on rank {rank}")
        if lm_head is not None:
            _step_nodes.warm_up(lm_head.weight.device, int(lm_head.weight.shape[-1]), 1)

    _n3a_kv_buf = None  # the persistent rewind amounts of the draft-forward KV bookkeeping (int32, MAX_REQUESTS)

    def _n3a_kv_rewind(self, num_accepted, kv_lens, nc: int, bs: int):
        """The DFlash hook's draft-forward KV bookkeeping: ``1 - num_accepted[nc:bs]`` (a view of the persistent buffer)
        with ``kv_lens[nc:bs] += 1`` in one launch, or None (the stock lines) for operands or a variant it does not
        take."""
        n = bs - nc
        buf = self._n3a_kv_buf
        if buf is None or not _strict_accept.supports_kv_rewind(num_accepted, kv_lens, buf, nc, n):
            return None
        if not _strict_accept.is_compiled_kv_rewind(num_accepted, kv_lens):
            return None
        _n3a_kv_log_once()
        return _strict_accept.spec_kv_rewind(num_accepted, kv_lens, buf, nc, n)

    def _a1_all_ok(self, local: bool) -> bool:
        """Whether ``local`` holds on every rank of the TP group: the verify all-gather is set up on every rank or on
        none (a rank that is not eligible, or whose compile failed, turns it off everywhere)."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        return _mnnvl_workspace_all_succeeded(_get_mnnvl_workspace_comm(self.mapping), local)

    def _prebuild_a1(self, lm_head: nn.Module):
        """The verify all-gather's workspace and its verify-row compiles, or None (every rank alike): without a
        column-parallel bf16 head over a TP group, past its rows, or when a compile fails on any rank."""
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        mapping = self.mapping
        if mapping.tp_size <= 1 or mapping.enable_attention_dp:
            return None
        cols = int(getattr(lm_head, "out_features", 0))
        sms = torch.cuda.get_device_properties(lm_head.weight.device).multi_processor_count
        # Why this rank would not set the verify all-gather up (empty: it would). The grid is a function of rows and the
        # SM count: requiring every SM up to the workspace's MAX_GRID makes it a function of rows alone, the same on
        # every rank.
        off = [
            why
            for why, bad in (
                (
                    f"draft length {int(self.max_draft_len)}: more than {A1_MAX_ROWS} verify rows at batch 1",
                    int(self.max_draft_len) + 1 > A1_MAX_ROWS,
                ),
                (
                    "not a column-parallel, gathered, unpadded, bias-free head",
                    getattr(lm_head, "tp_mode", None) != TensorParallelMode.COLUMN
                    or not getattr(lm_head, "gather_output", False)
                    or getattr(lm_head, "padding_size", 0) != 0
                    or getattr(lm_head, "bias", None) is not None,
                ),
                (f"head dtype {lm_head.weight.dtype}", lm_head.weight.dtype != torch.bfloat16),
                (
                    f"{cols} shard columns (whole 16-byte vectors needed)",
                    cols <= 0 or cols % 8 != 0,
                ),
                (
                    f"{sms} SMs (fewer than {_allgather_cast.MAX_GRID})",
                    sms < _allgather_cast.MAX_GRID,
                ),
            )
            if bad
        ]
        if not self._a1_all_ok(not off):
            logger.info(
                f"M3.1 verify all-gather: off on rank {mapping.tp_rank} ({'; '.join(off) or 'off on another rank'}); "
                "the verify logits use the NCCL all-gather"
            )
            return None
        k1 = int(self.max_draft_len) + 1
        rows = tuple(b * k1 for b in range(1, A1_MAX_ROWS // k1 + 1))
        start = time.perf_counter()
        if not _allgather_cast.precompile(
            lm_head.mapping, cols, rows, lm_head.weight.device, agree=self._a1_all_ok
        ):
            logger.warning(
                "M3.1 verify all-gather: a compile failed on some rank; every rank keeps the NCCL all-gather"
            )
            return None
        ws = _allgather_cast.workspace_args(lm_head.mapping, cols)
        # The engagement line: one per rank, at server start.
        logger.info(
            f"M3.1 verify all-gather: one launch set up on rank {mapping.tp_rank}/{mapping.tp_size} "
            f"(shard {cols} columns, rows {rows}, workspace {ws['ws_uc'].numel() * 4} bytes/rank, "
            f"set-up {time.perf_counter() - start:.2f} s)"
        )
        return ws

    def _n3a_eligible(
        self, logits, draft_tokens, num_contexts: int, batch_size: int, spec_metadata
    ) -> bool:
        """Whether this step's strict acceptance takes the fused op: a decode-only, non-ragged step whose logits hold
        exactly batch_size x (D + 1) verify rows and whose drafts the op takes. Host state and shapes only, so it is
        fixed per captured graph and the same on every rank. Decided before the target tokens are sampled, so the
        sampler runs exactly once either way."""
        if spec_metadata is None or spec_metadata.is_ragged_verify:
            return False
        if num_contexts != 0 or batch_size <= 0 or draft_tokens.dim() != 2:
            return False
        n_req, draft_len = draft_tokens.shape
        if n_req != batch_size or draft_len <= 0 or n_req > _strict_accept.max_requests():
            return False
        rows = logits.shape[0] if logits.dim() > 1 else 1
        return rows == batch_size * (draft_len + 1) and draft_tokens.is_contiguous()

    def _sample_and_accept_draft_tokens_base(
        self, logits, draft_tokens, num_contexts, batch_size, spec_metadata
    ):
        """The in-tree strict acceptance with its epilogue in one launch: the same target tokens (the in-tree
        sampler, called once), the same accepted tokens and counts, then the in-tree forced-acceptance override (its
        RNG pool and counters advance as on an in-tree step)."""
        if not self._n3a_eligible(logits, draft_tokens, num_contexts, batch_size, spec_metadata):
            return super()._sample_and_accept_draft_tokens_base(
                logits, draft_tokens, num_contexts, batch_size, spec_metadata
            )
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        target_tokens = self._sample_tokens_for_batch(
            logits, spec_metadata, num_contexts, batch_size
        )
        if _strict_accept.supports_strict_accept(
            target_tokens, draft_tokens
        ) and _strict_accept.is_compiled_strict_accept(target_tokens, draft_tokens):
            accepted, num_accepted = _strict_accept.spec_strict_accept(target_tokens, draft_tokens)
            _n3a_log_once()
        else:
            # The sampler already ran: finish with the in-tree epilogue (the op's reference is that code).
            accepted, num_accepted = _strict_accept.spec_strict_accept.reference(
                target_tokens, draft_tokens
            )
        num_accepted = self._apply_force_accepted_tokens(
            num_accepted, num_contexts, draft_tokens.shape[-1], spec_metadata=spec_metadata
        )
        return accepted, num_accepted

    def target_logits(self, hidden_states, attn_metadata, spec_metadata, lm_head: nn.Module):
        """The verify rows' gathered fp32 target logits, or None for the logits processor.

        On a decode-only, non-ragged step every row is a verify row and ``gather_ids`` is ``arange(num_tokens)`` (each
        generation request extends it with the next ``1 + D`` row indices), so the rows are a slice, not a gather.
        The processor's head is the column-parallel BF16 GEMM, an all-gather along the vocab (NCCL, then a concat)
        and ``.float()``; here the same all-gather runs along dim 0 (no concat) and one strided copy writes the
        rank-major shards into the fp32 output: the same bytes, an exact widening. Shapes and host state only, so
        the decision is fixed per captured graph and the same on every rank."""
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        if spec_metadata is None or getattr(spec_metadata, "is_ragged_verify", False):
            return None
        if attn_metadata.num_contexts != 0 or spec_metadata.gather_ids is None:
            return None
        rows = hidden_states.shape[0]
        if spec_metadata.gather_ids.shape[0] != rows or rows == 0:
            return None
        if (
            getattr(lm_head, "tp_mode", None) != TensorParallelMode.COLUMN
            or not getattr(lm_head, "gather_output", False)
            or getattr(lm_head, "padding_size", 0) != 0
            or getattr(lm_head, "bias", None) is not None
        ):
            return None
        shard = lm_head.apply_linear(hidden_states, None)
        _n3p_log_once()
        tp = lm_head.tp_size
        if tp == 1:
            return shard.float()
        # One launch for the all-gather, the concat and the cast. The decision depends on the rows and the
        # set-up only (the same on every rank, fixed per captured graph).
        if self._a1 is not None:
            if rows <= A1_MAX_ROWS and _allgather_cast.is_compiled(
                rows, shard.shape[-1], tp, 0, shard.device
            ):
                _a1_log_once(
                    "taken",
                    "[M3 dispatch] n3_a1 allgather_cast taken: verify logits gathered in one launch",
                )
                return _allgather_cast.allgather_cast(shard, **self._a1)
            _a1_log_once(
                rows,
                f"[M3 dispatch] n3_a1 allgather_cast not taken: {rows} verify rows (compiled: verify rows up to "
                f"{A1_MAX_ROWS}); NCCL all-gather",
            )
        gathered = allgather(shard, lm_head.mapping, dim=0)
        vocab_shard = shard.shape[-1]
        out = torch.empty((rows, tp * vocab_shard), dtype=torch.float32, device=shard.device)
        out.view(rows, tp, vocab_shard).copy_(gathered.view(tp, rows, vocab_shard).transpose(0, 1))
        return out

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        """The next step's input tokens in one launch, else the in-tree index + concat."""
        batch_idx = batch_indices_cuda[:batch_size]
        if (
            next_draft_tokens.dim() == 2
            and next_draft_tokens.shape[0] == batch_size
            and _strict_accept.supports_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
            and _strict_accept.is_compiled_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
        ):
            return _strict_accept.spec_next_new_tokens(
                accepted_tokens, num_accepted_tokens, batch_idx, next_draft_tokens
            )
        return super()._prepare_next_new_tokens(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )


class M3DSparkTailWorker(M3DSparkWorker):
    """``M3DSparkWorker`` plus two bitwise spec-tail items. Each override takes only what it reproduces bit for bit and
    hands every other call to the in-tree method.

    * The post-verify bookkeeping: in a captured decode-only step the forced-acceptance override is deferred from the
      strict accept to ``_prepare_kv_for_draft_forward``, which writes it, the draft-forward KV rewind amount and
      kv_lens increment and the drafter's resumed context lengths (the stored-context block of
      ``prepare_1st_drafter_inputs``) in one launch; ``_ctx_len_resumed_on_device`` then tells that block it is done.
      Nothing reads the counts between the deferral and the launch: the deferral declines when occurrence penalties are
      on (their count update reads them right after the accept) and under ragged verification (the accept clamps the
      forced counts to verify_lens right after the override).
    * The drafter's fc shard: ``prebuild`` arms the drafter's fc shard hook (``modeling_dflash.project_target_hidden``)
      with this rank's ``ops/gemm/m31_fc_shard.FcShard`` (collective; rows 1..8: one request with 7 draft tokens; other
      row counts keep the stock fc), gathered over the multicast workspace as one-trip tagged words.
    """

    # The post-verify bookkeeping's state: set up by prebuild; one step's deferred forced acceptance and whether its
    # resumed context lengths were written by the fused launch (both reset at every step's start and end).
    _vbk_op = (
        None  # ops/m3_verify_bookkeep, imported and compiled by prebuild (never inside a capture)
    )
    _vbk_ready = False
    _vbk_force = None
    _vbk_ctx_done = False
    _vbk_position_ids = None
    _vbk_logged = False

    def prebuild(self, lm_head: nn.Module, draft_model) -> None:
        """The parent's prebuild, then, outside capture on every rank in this order: the post-verify bookkeeping's
        compiles (rank-local) and the fc shard, its device self-check and its gather workspaces (collective)."""
        super().prebuild(lm_head, draft_model)
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        self._prebuild_verify_fused(lm_head, rank)
        self._prebuild_fc_shard(draft_model, rank)

    def _prebuild_verify_fused(self, lm_head: nn.Module, rank) -> None:
        """The post-verify bookkeeping needs the draft-forward KV rewind (its buffer and hook, set up by the parent
        prebuild); it compiles every (force mode x ctx) variant of the operand dtypes the launch takes (rank-local)."""
        kv_rewind = (
            getattr(self, "_fused_kv_rewind", None) is not None and self._n3a_kv_buf is not None
        )
        self._vbk_ready = bool(kv_rewind) and lm_head is not None
        if self._vbk_ready:
            from .ops import m3_verify_bookkeep

            m3_verify_bookkeep.warm_up(lm_head.weight.device)
            self._vbk_op = m3_verify_bookkeep
        logger.info(
            "M3.1 DSpark: post-verify bookkeeping (forced acceptance, KV rewind, resumed context lengths) in one "
            f"launch: {'on' if self._vbk_ready else 'off (needs the draft-forward KV rewind)'} (rank {rank})"
        )

    def _prebuild_fc_shard(self, draft_model, rank) -> None:
        """The drafter's fc shard (collective: every rank builds or every rank declines, FcShard.build's agreement; the
        gathers' set-up is collective too)."""
        if not hasattr(draft_model, "_dflash_fc_shard"):
            raise RuntimeError(
                "this MiniMax-M3.1 target needs the DSpark drafter's fc shard hook (_dflash_fc_shard)"
            )
        from .ops.gemm.m31_fc_shard import FcShard

        shard = None
        if getattr(draft_model, "_dflash_fc_split", None) is None:
            shard = FcShard.build(getattr(draft_model, "fc", None), self.mapping)
        mc = shard.set_multicast_gather(True) if shard is not None else False
        ll = shard.set_ll_gather(True) if mc else False
        draft_model._dflash_fc_shard = shard
        logger.info(
            f"M3.1 DSpark fc shard: drafter fc column shards {'on' if shard is not None else 'off'} (gather "
            f"{('tagged-word' if ll else 'multicast') if mc else 'NCCL'}) on rank {rank}"
        )

    @staticmethod
    def _aligned16(*tensors) -> bool:
        return all(t.data_ptr() % 16 == 0 for t in tensors)

    def _apply_force_accepted_tokens(
        self, num_accepted_tokens, num_contexts, runtime_draft_len: int, spec_metadata=None
    ):
        """In a captured decode-only step the forced-acceptance override is deferred to the fused
        post-verify launch (``_prepare_kv_for_draft_forward``), which writes the same counts into the same tensor before
        anything reads them; any other step runs the in-tree override."""
        if (
            self._vbk_ready
            and self.force_num_accepted_tokens != 0.0
            and spec_metadata is not None
            and not getattr(spec_metadata, "enable_penalty", False)
            and not getattr(spec_metadata, "is_ragged_verify", False)
            and num_contexts == 0
            and torch.cuda.is_current_stream_capturing()
            and num_accepted_tokens.dtype == torch.int32
            and num_accepted_tokens.dim() == 1
            and num_accepted_tokens.is_contiguous()
            and 0 < num_accepted_tokens.numel() <= self._vbk_op.MAX_ROWS
        ):
            self._vbk_force = (num_contexts, runtime_draft_len, spec_metadata)
            return num_accepted_tokens
        return super()._apply_force_accepted_tokens(
            num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata=spec_metadata
        )

    def _vbk_force_args(self, runtime_draft_len: int, device):
        """The fused launch's forced-acceptance arguments, drawn as _apply_force_accepted_tokens draws."""
        op = self._vbk_op
        int_part = int(self.force_num_accepted_tokens)
        frac_part = self.force_num_accepted_tokens - int_part
        max_total = runtime_draft_len + 1
        base_total = min(int_part + 1, max_total)
        if frac_part > 0.0 and base_total < max_total:
            self._ensure_force_accept_rng_state(device)
            return (
                op.FORCE_FRAC,
                self._force_accept_rng_pool,
                self._force_accept_rng_counter,
                base_total,
                max_total,
                float(frac_part),
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_SLOT_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            )
        return (op.FORCE_INT, base_total)

    def _vbk_ctx_args(self, attn_metadata, n: int):
        """The resumed-context-length part (``prepare_1st_drafter_inputs``' block over the stored context), or None
        (the in-tree lines run there). Only the operand dtypes ``warm_up`` compiled (int32 positions, int64 slots)."""
        if self._ctx_block_tables is None or self._ctx_len is None or self._ctx_stored is None:
            return None
        position_ids = self._vbk_position_ids
        if position_ids is None:
            return None
        position_ids = position_ids[0, 0] if position_ids.ndim == 3 else position_ids.squeeze(0)
        slots = self._batch_to_slot[0:n]
        if (
            position_ids.dtype != torch.int32
            or slots.dtype != torch.int64
            or not self._vbk_op.supports_ctx(
                position_ids, slots, self._ctx_stored, self._ctx_len, n
            )
            or not self._aligned16(position_ids, slots, self._ctx_stored, self._ctx_len)
        ):
            return None
        return (
            position_ids,
            int(attn_metadata.num_ctx_tokens),
            int(self._draft_tokens_per_req),
            slots,
            self._ctx_stored,
            self._ctx_len,
            int(self._max_ctx),
        )

    def _prepare_kv_for_draft_forward(
        self, attn_metadata, num_accepted_tokens, num_contexts: int, batch_size: int
    ):
        """In a captured decode-only step, the deferred forced acceptance, the draft-forward KV rewind amount and
        kv_lens increment, and the drafter's resumed context lengths in one launch; the bookkeeping after them is the
        in-tree one. Any other step (or operands the launch does not take) runs the in-tree lines, the deferred
        override first."""
        force, self._vbk_force = self._vbk_force, None
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        buf = self._n3a_kv_buf
        n = batch_size - num_contexts
        op = self._vbk_op
        if (
            self._vbk_ready
            and kv_lens is not None
            and kv_lens.dtype == torch.int32
            and buf is not None
            and getattr(self, "_fused_kv_rewind", None) is not None
            and num_contexts == 0
            and n > 0
            and torch.cuda.is_current_stream_capturing()
            and op.supports(num_accepted_tokens, kv_lens, buf, 0, n)
            and self._aligned16(num_accepted_tokens, kv_lens, buf)
        ):
            fargs = (
                self._vbk_force_args(force[1], num_accepted_tokens.device)
                if force is not None
                else None
            )
            ctx = self._vbk_ctx_args(attn_metadata, n)
            self._kv_rewind_amount = op.verify_bookkeep(
                num_accepted_tokens, kv_lens, buf, 0, n, force=fargs, ctx=ctx
            )
            self._vbk_ctx_done = ctx is not None
            self._kv_rewind_nc = 0
            self._kv_rewind_bs = batch_size
            self._kv_rewind_pending = True
            attn_metadata.update_for_spec_dec()
            if not self._vbk_logged:
                self._vbk_logged = True
                logger.info(
                    "[M3 dispatch] DSpark post-verify bookkeeping: one launch (forced acceptance "
                    f"{'on' if fargs is not None else 'off'}, resumed context lengths {'on' if ctx else 'off'}) "
                    f"on rank {getattr(getattr(self, 'mapping', None), 'tp_rank', None)}"
                )
            return
        if force is not None:
            super()._apply_force_accepted_tokens(
                num_accepted_tokens, force[0], force[1], spec_metadata=force[2]
            )
        return super()._prepare_kv_for_draft_forward(
            attn_metadata, num_accepted_tokens, num_contexts, batch_size
        )

    def _ctx_len_resumed_on_device(self) -> bool:
        """Whether this step's fused post-verify launch already wrote the resumed context lengths (consumed once)."""
        done, self._vbk_ctx_done = self._vbk_ctx_done, False
        return done

    def _forward_impl(self, *args, **kwargs):
        """The step's position ids for the fused launch's resumed context lengths, and the per-step state cleared at the
        step's start and end; without the bookkeeping, the in-tree step as is."""
        if not self._vbk_ready:
            return super()._forward_impl(*args, **kwargs)
        self._vbk_force = None
        self._vbk_ctx_done = False
        self._vbk_position_ids = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
        try:
            return super()._forward_impl(*args, **kwargs)
        finally:
            self._vbk_force = None
            self._vbk_ctx_done = False
            self._vbk_position_ids = None


def build_dspark(
    shell, model_config: ModelConfig
) -> Tuple[ModelConfig, nn.Module, M3DSparkWorker, bool]:
    """The drafter config, the drafter and the worker of one-model standalone DSpark (mirrors
    ``SpecDecOneEngineForCausalLM`` for an external drafter)."""
    spec = model_config.spec_config
    if not is_standalone_dspark(spec):
        raise ValueError("build_dspark serves the standalone DSpark drafter only")
    draft_config = ModelConfig.from_pretrained(
        spec.speculative_model, **external_drafter_config_kwargs(model_config, spec)
    )
    # The drop is safe only because draft_config owns its QuantConfig: from_pretrained reads the drafter checkpoint
    # and takes no quant_config from the target. Never pass the target's quant_config in here.
    keep_drafter_kv_dtype(draft_config)
    draft_config.extra_attrs = model_config.extra_attrs
    use_separate = should_use_separate_draft_kv_cache(spec)
    draft = get_draft_model(model_config, draft_config, shell.lm_head, shell.model)
    # A parallel drafter (DSpark) projects its block rows through the target's logits processor, as the one-engine
    # construction sets it.
    draft.logits_processor = shell.logits_processor
    worker = M3DSparkTailWorker(
        spec, model_config.mapping, use_separate_draft_kv_cache=use_separate
    )
    worker.set_draft_model(draft)
    shell.epilogue.append(draft)
    shell.epilogue.append(worker)
    logger.info(
        f"M3.1 target DSpark: {type(worker).__name__} over {type(draft).__name__}, K={spec.max_draft_len}, "
        f"separate draft KV cache={use_separate}"
    )
    return draft_config, draft, worker, use_separate


def load_dspark_draft_weights(shell, weights, weight_mapper=None) -> None:
    """The drafter's own checkpoint, then the target's embedding and head (mirrors
    ``SpecDecOneEngineForCausalLM.load_draft_weights`` for DSpark).

    The drafter borrows the target's embedding and head, and ``M3EmbedTokens.weight`` IS the target's table, so a
    drafter checkpoint that ships either would load into a module the target owns or be shadowed by it: refused.
    """
    borrowed = sorted(
        k for k in weights.keys() if "embed_tokens." in k or k.split(".")[-2:-1] == ["lm_head"]
    )
    if borrowed:
        raise ValueError(
            f"the DSpark drafter checkpoint ships tensors this target lends it (embedding / head): {borrowed[:4]}"
        )
    shell.draft_model.load_weights(weights=weights, weight_mapper=weight_mapper)
    shell.draft_model.load_weights_from_target_model(shell)
    if shell.draft_model.lm_head is not shell.lm_head or (
        shell.draft_model.draft_model_full.model.embed_tokens is not shell.model.embed_tokens
    ):
        raise RuntimeError("the DSpark drafter does not borrow this target's embedding and head")
    own = sorted(
        n for n, _ in shell.named_parameters() if not n.startswith(("model.w.", "draft_model."))
    )
    logger.info(f"M3.1 target DSpark: shell parameters outside the core and the drafter: {own}")


def keep_drafter_kv_dtype(draft_config: ModelConfig) -> None:
    """Drop any KV quantization from the drafter's config, so its context pool is allocated in its projection dtype.

    The one-engine construction copies the target's KV algo onto the drafter; on this target that is NVFP4, which
    allocates a packed int8 pool the worker refuses to bind (it falls back to its private arena, and a reused
    prefix's drafter K/V is lost). The cached quant modes are dropped with it, as the draft KV budget does.
    """
    for quant in [draft_config.quant_config, *(draft_config.quant_config_dict or {}).values()]:
        quant.kv_cache_quant_algo = None
        quant.__dict__.pop("quant_mode", None)
        quant.__dict__.pop("layer_quant_mode", None)


__all__ = [
    "M3DSparkTailWorker",
    "M3DSparkWorker",
    "M3EmbedTokens",
    "build_dspark",
    "is_standalone_dspark",
    "keep_drafter_kv_dtype",
    "load_dspark_draft_weights",
]
