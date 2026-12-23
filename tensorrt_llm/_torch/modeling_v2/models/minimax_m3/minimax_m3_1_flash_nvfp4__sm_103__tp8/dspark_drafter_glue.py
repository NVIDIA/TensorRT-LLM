# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""This target's pieces of the DSpark drafter step, installed through the DFlash worker's and drafter's hooks.

Every piece computes what the stock lines compute, bit for bit; only the launch count, the launch overlap and the
stream a kernel runs on change. Each is installed once at load (outside CUDA-graph capture) and declines, by shapes,
dtypes and host state only, to the stock path for operands it does not take.

* `DrafterPrep` (the generation step's drafter prep, fewer launches):
  - the step-inputs launch (`dspark_drafter_inputs`) writes the noise block twice inside a captured step; the
    second copy is the first drafter layer's residual (`residual_clone`), so no clone launch;
  - the context advance (`fold`) also stores the step's seq_lens and computes the drafter forward's index prelude
    in its launch (`dspark_ctx_advance.advance_ctx_fold`); `forward_indices` hands that prelude to the forward
    when the forward asks for exactly the operands it was computed from. It is taken only when the fused context
    store will take the step: that launch starts right after the step inputs on a side stream, beside the projection
    and the store (it reads and writes none of their tensors; the fused store derives its columns from the positions
    and never reads the context lengths the advance moves), and the main stream waits for it where the advance runs;
    otherwise the engine's fused advance runs there;
  - the fused context store and advance take the accepted counts as int32 (no widening launch);
  - a residual clone the step inputs did not write runs as one PDL copy kernel (the family's
    `ops/step_copy.pdl_clone`).
* `PrepOverlap`: in a decode-only step, the drafter prep that reads neither the accepted counts nor the draft cache
  (the fc column GEMM, its tagged-word all-gather, hidden_norm, the context K / V GEMM and k_norm) runs on a side
  stream beside the verify instead of after it, in two stages ordered against the main stream so that no two kernels
  that wait on other CTAs share the GPU: (1) at the step's start, the fc column GEMM (a finite kernel) and, at the
  fc's largest row count, the push of this rank's columns into the peers' tagged-word workspace
  (`allgather_ll_split.push`, finite); (2) after the verify's last kernel, the gather (or the collect of the pushed
  words), hidden_norm, the K / V GEMM and k_norm. The projection hook and the context store join it. The same
  kernels on the same inputs, so the same bits.
* `merge_later_keys_`: the windowed block decode's later-key merge in one PDL launch (the family's
  `ops/dspark/later_key_merge`), the drafter's `_dflash_merge_future_op`.
* `DrafterMlp`: each drafter layer's MLP: the MXFP8 gate_up GEMV with the swigluoai activation in its epilogue at
  the row counts `mxdraft.route_mx_swiglu` routed, else gate_up, `trtllm::silu_and_mul` as one PDL launch
  (the family's `ops/activation/m31_silu_and_mul_pdl`) and down_proj.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from tensorrt_llm.logger import logger

from ..ops.activation.m31_silu_and_mul_pdl import silu_and_mul_pdl
from ..ops.comm import allgather_ll_split as _ll_split
from ..ops.dspark import later_key_merge as _later_key_merge
from ..ops.step_copy import pdl_clone
from .mxdraft import mx_swiglu_mlp
from .ops.gemm import m31_fc_shard as _fc_shard
from .ops.spec_decode import dspark_ctx_store as _ctx_store
from .ops.spec_decode.dspark_ctx_advance import advance_ctx_fold
from .ops.spec_decode.dspark_drafter_inputs import drafter_inputs as _drafter_inputs
from .ops.spec_decode.dspark_forward_indices import forward_indices as _forward_indices

__all__ = [
    "DrafterMlp",
    "DrafterPrep",
    "PrepOverlap",
    "merge_later_keys_",
]

_LOGGED: set = set()


def merge_later_keys_(out, lse_log2, query, block_key, block_value, scale, window_right) -> bool:
    """`DFlashForCausalLM._dflash_merge_future_op`: the family's later-key merge as a programmatic dependent of the
    block attention; False (nothing written) for operands it does not take."""
    return _later_key_merge.merge_later_keys_(
        out, lse_log2, query, block_key, block_value, scale, window_right, pdl=True
    )


def _log_once(key: str, what: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"[M3 dispatch] {what} taken")


def _version(t: torch.Tensor):
    """`t`'s in-place version counter, or None for an inference tensor (torch keeps none for those; the records then
    rest on holding their tensors and on the step's order)."""
    return None if t.is_inference() else t._version


def _same(a: torch.Tensor, b: torch.Tensor, version) -> bool:
    return (
        a.data_ptr() == b.data_ptr()
        and a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and a.stride() == b.stride()
        and _version(a) == version
    )


class DrafterPrep:
    """The drafter step prep's folded launches for one worker (see the module docstring). Each record below holds its
    tensors, so a matching data pointer is the same storage (no reuse while it is held), and is consumed by its one
    reader in the same step.

    `embed_type`: the target's embedding module the step-inputs launch reproduces (an exact row gather of a
    replicated table with a `weight`); any other embedding keeps the stock step inputs.
    """

    def __init__(self, embed_type: type) -> None:
        self._embed_type = embed_type
        self._resid = (
            None  # (noise, its copy, noise's version) from the last captured step-inputs launch
        )
        self._idx = (
            None  # the last folded advance's index prelude and the operands it was computed for
        )
        self._side: Optional[torch.cuda.Stream] = None  # the early advance's stream (install)

    def install(self, worker, draft_model) -> bool:
        """Install every piece on `worker` / `draft_model` (at load, after the fused context store and advance
        are installed and before any capture). Returns whether the folded advance is installed."""
        inputs = worker.enable_fused_drafter_inputs(self.drafter_inputs)
        self._side = torch.cuda.Stream(device=torch.cuda.current_device())
        fold = worker.enable_fused_prep_fold(self.fold)
        indices = worker.enable_fused_forward_indices(draft_model, self.forward_indices)
        counts = worker.enable_int32_accept_counts("MiniMax-M3.1 sm_103 tp8")
        clone = worker.enable_residual_clone(draft_model, self.residual_clone)
        rank = getattr(getattr(worker, "mapping", None), "tp_rank", None)
        logger.info(
            f"M3.1 DSpark drafter prep: step inputs with the residual copy {'on' if inputs else 'off'}, context "
            f"advance with the seq_lens store and the forward index prelude {'on' if fold and indices else 'off'} "
            f"(on a side stream beside the projection and the store when that store takes the step), "
            f"int32 accepted counts {'on' if counts else 'off'}, residual clone (else a PDL copy) "
            f"{'on' if clone else 'off'} on rank {rank}"
        )
        return fold

    def drafter_inputs(
        self,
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
        """`DFlashWorker.enable_fused_drafter_inputs`' op: the step inputs in one launch for this target's
        embedding, with the noise block's second copy inside a captured step; None for any other embedding."""
        if not isinstance(embed_tokens, self._embed_type):
            return None
        table = embed_tokens.weight
        mask_row = (
            trained_mask_embedding
            if trained_mask_embedding is not None
            else table[int(mask_token_id)]
        )
        copy = torch.cuda.is_current_stream_capturing()
        out = _drafter_inputs(
            accepted,
            num_accepted,
            slots,
            ctx_len,
            max_ctx,
            table,
            mask_row,
            block_size,
            tokens_per_request,
            noise_copy=copy,
        )
        if out is not None and copy:
            self._resid = (out[3], out[4], _version(out[3]))
            out = out[:4]
        return out

    def residual_clone(self, t: torch.Tensor) -> Optional[torch.Tensor]:
        """`DFlashWorker.enable_residual_clone`'s op (called only while capturing): the step-inputs launch's second
        copy when `t` is that launch's noise block, unmodified since; else `t.clone()` as one PDL copy kernel
        (None: the stock clone)."""
        rec, self._resid = self._resid, None
        if rec is not None:
            noise, copy, version = rec
            if (
                t.data_ptr() == noise.data_ptr()
                and t.dtype == noise.dtype
                and t.numel() == noise.numel()
                and t.is_contiguous()
                and _version(t) == version
            ):
                _log_once("resid", "first drafter layer residual from the step-inputs launch")
                return copy.view(t.shape)
        return pdl_clone(t)

    def fold(
        self,
        slots,
        rows,
        num_accepted,
        ctx_len,
        max_ctx,
        dummy_slot,
        block_counts,
        base_pages,
        tables,
        tables_read,
        page_size,
        block_size,
        *,
        seq_lens,
        seq_len_value,
        query_positions,
        early,
    ):
        """`DFlashWorker.enable_fused_prep_fold`'s op, called right after the step's drafter inputs with `early`
        (draft_model, ctx kv buffer): the fused advance with the seq_lens store and the forward's index prelude in its
        launch, on the side stream, taken only when the fused context store takes the step (shapes, dtypes and host
        state); (context lengths, True, join), or None (nothing launched)."""
        self._idx = None
        draft_model, kv_buf = early
        if self._side is None:
            return None
        why = (
            "no draft pool"
            if kv_buf is None
            else "the block-table capacities are not int64"
            if block_counts.dtype != torch.int64
            else _ctx_store.ctx_store_decline(draft_model, kv_buf)
        )
        if why is None and _ctx_store._cache_arg(kv_buf) is None:
            why = "the draft pool's layer address array is first seen inside a CUDA graph capture"
        if why is not None:
            _ctx_store.log_decline("drafter context advance on a side stream", why)
            return None
        side = self._side
        main = torch.cuda.current_stream()
        res = advance_ctx_fold(
            slots, rows, num_accepted, ctx_len, max_ctx, dummy_slot, block_counts, base_pages, tables, tables_read,
            page_size, block_size, seq_lens, seq_len_value, query_positions, side=side,
        )  # fmt: skip
        if res is None:
            return None
        out, idx = res
        self._idx = (
            out,
            _version(out),
            rows,
            _version(rows),
            query_positions,
            _version(query_positions),
            int(block_size),
            int(tables_read.shape[1]),
            int(page_size),
            idx,
        )
        _log_once(
            "fold-side",
            "drafter context advance on a side stream beside the projection and the store",
        )
        return out, True, (lambda: main.wait_stream(side))

    def forward_indices(
        self, num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size
    ):
        """`DFlashWorker.enable_fused_forward_indices`' op: the index prelude the folded advance computed for exactly
        these operands (the lengths it returned, its request rows and query positions, unmodified since), else
        `forward_indices`' launch."""
        rec, self._idx = self._idx, None
        if rec is not None:
            out, out_v, rows, rows_v, qpos, qpos_v, blk, pps, page, idx = rec
            if (
                isinstance(num_ctx, torch.Tensor)
                and _same(num_ctx, out, out_v)
                and _same(batch_idx, rows, rows_v)
                and _same(query_positions, qpos, qpos_v)
                and int(block_size) == blk
                and int(pages_per_slot) == pps
                and int(page_size) == page
            ):
                _log_once("idx", "drafter forward index prelude from the context advance's launch")
                return idx
        return _forward_indices(
            num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size
        )


class _StepOverlap:
    """One step's drafter prep on `side`: `start` (stage 1), `finish` (stage 2, once), `take` (join; the
    projected rows and their (kv_flat, k), or None for rows it did not compute). Every launch is the stock call's:
    `project_target_hidden`'s `hidden_norm(shard.gather(shard.partial(rows)))` and the store's
    `ctx_kv_project`."""

    def __init__(self, side, draft_model, shard, rows: torch.Tensor, kv: bool, split) -> None:
        self.side = side
        self.main = torch.cuda.current_stream()
        self.draft_model = draft_model
        self.shard = shard
        self.rows = rows
        self.kv_on = kv
        self.split = (
            split  # the tagged-word workspace when the gather runs as push + collect, else None
        )
        self.partial = None
        self.pushed = False
        self.out = None  # (projected, (kv_flat, k) or None)
        self.stage2 = False  # stage 2's gather or collect was issued (at most once per step)
        self.joined = False

    def start(self) -> "_StepOverlap":
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            self.partial = self.shard.partial(self.rows.to(self.draft_model.fc.weight.dtype))
            if self.split is not None and int(self.partial.shape[0]) == _fc_shard.MAX_ROWS:
                _ll_split.push(self.partial, **self.split)
                self.pushed = True
        return self

    def finish(self) -> None:
        if self.stage2 or self.joined:
            return
        self.stage2 = True
        dm = self.draft_model
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            gathered = (
                _ll_split.collect(self.partial, **self.split)
                if self.pushed
                else self.shard.gather(self.partial)
            )
            projected = dm.hidden_norm(gathered)
            kv = _ctx_store.ctx_kv_project(dm, projected) if self.kv_on else None
        self.partial = None
        for t in (projected, *(kv or ())):
            if t is not None:
                t.record_stream(self.main)
        self.out = (projected, kv)

    def join(self) -> None:
        if not self.joined:
            self.finish()
            self.main.wait_stream(self.side)
            self.joined = True

    def abort(self) -> None:
        """Cleanup of a step that raised: order the main stream after the side stream's queued work without starting
        a gather. A pushed shard is still collected (every rank pushed at its step's start), so the tagged-word
        workspace's epoch advances as after a normal step."""
        if self.joined:
            return
        if not self.stage2 and self.pushed:
            self.stage2 = True
            self.side.wait_stream(self.main)
            with torch.cuda.stream(self.side):
                _ll_split.collect(self.partial, **self.split)
        self.partial = None
        self.main.wait_stream(self.side)
        self.joined = True

    def take(self, rows: torch.Tensor):
        self.join()
        if (
            self.out is None
            or rows.data_ptr() != self.rows.data_ptr()
            or tuple(rows.shape) != tuple(self.rows.shape)
            or rows.stride() != self.rows.stride()
            or rows.dtype != self.rows.dtype
        ):
            return None
        out, self.out = self.out, None
        return out


class PrepOverlap:
    """The drafter prep beside the verify (see the module docstring) for one worker. `build` decides at load; the
    worker then calls `begin` at its step's start, `finish` after the verify, `join` at the end of its drafter
    inputs and `end` at the end of its step; the projection hook (`project`) and the context store
    (`ctx_store`) take its results."""

    def __init__(self, side, kv: bool, split) -> None:
        self._side = side
        self._kv = kv
        self._split = split
        self._step: Optional[_StepOverlap] = None
        self._kv_rec = None  # (projected, (kv_flat, k)) of the joined step, for the store that reads that projected

    @classmethod
    def build(cls, worker, draft_model, store: bool) -> Optional["PrepOverlap"]:
        """At load, after the drafter fc's column shards (whose every-rank agreement it rests on) and the fused context
        store: the side stream, the store that takes the precomputed K / V (`store`: the fused store is installed),
        and the push + collect split of the fc gather. Collective over the drafter's group when the shard gathers on
        the tagged-word kernel (every rank reaches it). None when the drafter's projection is not the sharded fc +
        hidden_norm."""
        from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM

        rank = getattr(getattr(worker, "mapping", None), "tp_rank", None)
        shard = getattr(draft_model, "_dflash_fc_shard", None)
        ll = getattr(shard, "_ll", None) if shard is not None else None
        why = None
        if ll is None:
            why = "needs the drafter fc column shards with the tagged-word gather"
        elif (
            getattr(draft_model, "_dflash_fc_split", None) is not None
            or getattr(draft_model, "_fc_input_slice", None) is not None
        ):
            why = "the fc is split over the ranks"
        elif (
            getattr(type(draft_model), "project_target_hidden", None)
            is not DFlashForCausalLM.project_target_hidden
        ):
            why = "the drafter projects its target rows its own way"
        elif getattr(draft_model, "hidden_norm", None) is None:
            why = "the drafter has no hidden_norm"
        split = None
        if ll is not None:
            from tensorrt_llm._torch.distributed.ops import (
                _get_mnnvl_workspace_comm,
                _mnnvl_workspace_all_succeeded,
            )

            comm = _get_mnnvl_workspace_comm(shard.mapping)
            agree = lambda local: _mnnvl_workspace_all_succeeded(comm, local)  # noqa: E731
            if agree(why is None) and _ll_split.precompile(
                ll, int(shard.w_shard.shape[0]), (_fc_shard.MAX_ROWS,), shard.w_shard.device, agree
            ):
                split = ll
            logger.info(
                f"M3.1 DSpark: drafter fc columns pushed at the step's start, the gather after the verify only "
                f"collects: {'on' if split is not None else 'off'} on rank {rank}"
            )
        if why is not None:
            logger.info(f"M3.1 DSpark: drafter prep beside the verify off ({why}) on rank {rank}")
            return None
        side = torch.cuda.Stream(device=torch.cuda.current_device())
        ov = cls(side, False, split)
        ov._kv = bool(store) and worker.enable_fused_ctx_store(ov.ctx_store)
        worker.enable_target_rows_projection(ov.project)
        logger.info(
            f"M3.1 DSpark: drafter fc / gather / hidden_norm{' / context K / V GEMM / k_norm' if ov._kv else ''} "
            f"on a side stream beside the verify on rank {rank}"
        )
        return ov

    def begin(self, worker, input_ids, attn_metadata, spec_metadata, draft_model) -> None:
        """At the step's start: stage 1, when the step is decode-only and the drafter inputs will project exactly
        these rows on the sharded fc; else nothing. Host state only (the same on every rank)."""
        self._step = None
        self._kv_rec = None
        if (
            input_ids is None
            or attn_metadata is None
            or spec_metadata is None
            or draft_model is None
            or attn_metadata.num_contexts != 0
            or attn_metadata.num_seqs <= 0
            or (getattr(spec_metadata, "runtime_draft_len", 0) or 0) <= 0
            or getattr(spec_metadata, "is_ragged_verify", False)
            or not hasattr(spec_metadata, "get_hidden_states")
        ):
            return
        captured = spec_metadata.get_hidden_states(input_ids.shape[0])
        if captured is None:
            return
        n = attn_metadata.num_seqs * worker._draft_tokens_per_req
        start = attn_metadata.num_ctx_tokens
        rows = captured[start : start + n]
        rows = rows.reshape(-1, rows.shape[-1])
        shard = getattr(draft_model, "_dflash_fc_shard", None)
        fc = getattr(draft_model, "fc", None)
        if (
            rows.shape[0] != n
            or fc is None
            or shard is None
            or getattr(draft_model, "_dflash_fc_split", None) is not None
            or not shard.applies(fc, n)
        ):
            return
        buf = getattr(worker, "_ctx_kv_buf", None)
        kv = (
            self._kv and buf is not None
        )  # the draft pool binds at the drafter's first forward, after this
        if kv:
            why = (
                "the drafter context cache is not paged"
                if not getattr(worker, "_ctx_paged", False)
                else f"a {buf[0].dtype} draft pool under a {fc.weight.dtype} fc"
                if buf[0].dtype != fc.weight.dtype
                else "the drafter's fused K / V weight is not built"
                if getattr(draft_model, "_fused_kv_weight", None) is None
                else _ctx_store.ctx_store_decline(draft_model, buf)
            )
            if why is not None:
                _ctx_store.log_decline("context K / V GEMM + k_norm on the side stream", why)
                kv = False
        self._step = _StepOverlap(self._side, draft_model, shard, rows, kv, self._split).start()
        _log_once("overlap", "drafter prep on a side stream beside the verify")

    def finish(self) -> None:
        """After the verify's last kernel: stage 2."""
        if self._step is not None:
            self._step.finish()

    def join(self) -> None:
        """Order the main stream after the side stream's work (before any drafter collective)."""
        if self._step is not None:
            self._step.join()
        self._kv_rec = None

    def end(self, failed: bool = False) -> None:
        """At the step's end: join and drop the step; `failed` (the step raised): abort it instead, so no new
        gather starts while unwinding."""
        step, self._step = self._step, None
        self._kv_rec = None
        if step is not None:
            if failed:
                step.abort()
            else:
                step.join()

    def project(self, draft_model, rows: torch.Tensor) -> Optional[torch.Tensor]:
        """`DFlashWorker.enable_target_rows_projection`'s op: the side stream's projected rows (joined here) when it
        computed exactly these rows; else None (the stock projection)."""
        step = self._step
        if step is None:
            return None
        got = step.take(rows)
        if got is None:
            return None
        projected, kv = got
        self._kv_rec = (projected, kv) if kv is not None else None
        return projected

    def ctx_store(self, draft_model, projected, *args, **kwargs) -> bool:
        """`fused_ctx_store`, with the K / V GEMM and k_norm the side stream already ran for this very
        `projected`."""
        rec, self._kv_rec = self._kv_rec, None
        if rec is not None and rec[0] is projected:
            return _ctx_store.fused_ctx_store(draft_model, projected, *args, kv=rec[1], **kwargs)
        return _ctx_store.fused_ctx_store(draft_model, projected, *args, **kwargs)


def _plain_bf16_swiglu(mlp) -> bool:
    """Whether `mlp`'s stock forward is `down_proj(trtllm::silu_and_mul(gate_up_proj(x)))` with no scale on
    the activation (the dispatch of `GatedMLP.forward` for this MLP; fixed at load)."""
    down = getattr(mlp, "down_proj", None)
    gate_up = getattr(mlp, "gate_up_proj", None)
    if down is None or gate_up is None or getattr(mlp, "activation", None) is not F.silu:
        return False
    if getattr(mlp, "split_gate_up", True) or getattr(down, "has_fp8_qdq", False):
        return False
    if getattr(down, "has_w4a8_nvfp4_fp8", False):
        return False
    checks = (
        "_can_fuse_gate_up_swiglu_fp4out",
        "_can_fuse_gate_up_swiglu",
        "_can_fuse_swiglu_fp8_quant",
        "_can_fuse_swiglu_nvfp4_quant",
    )
    return all(callable(getattr(mlp, c, None)) and not getattr(mlp, c)() for c in checks)


class DrafterMlp:
    """`DFlashWorker.enable_drafter_mlp`'s op for this target's drafter (see the module docstring)."""

    def __init__(self, mlps) -> None:
        self._pdl = frozenset(id(m) for m in mlps)

    @classmethod
    def install(cls, worker, draft_model) -> bool:
        """At load, after `route_mx_swiglu`: the MLPs whose stock forward is the plain bf16 SwiGLU take the PDL
        activation; the kernel is compiled now (outside capture)."""
        layers = getattr(getattr(draft_model, "model", None), "layers", []) or []
        mlps = [layer.mlp for layer in layers if _plain_bf16_swiglu(getattr(layer, "mlp", None))]
        for mlp in mlps[:1]:
            width = int(mlp.gate_up_proj.weight.shape[0])
            x = torch.zeros(1, width, dtype=torch.bfloat16, device=mlp.gate_up_proj.weight.device)
            silu_and_mul_pdl(x, mlp.swiglu_limit, mlp.swiglu_alpha, mlp.swiglu_beta)
        on = worker.enable_drafter_mlp(draft_model, cls(mlps))
        rank = getattr(getattr(worker, "mapping", None), "tp_rank", None)
        logger.info(
            f"M3.1 DSpark: drafter MLP (MXFP8 SwiGLU epilogue where routed, else a PDL silu_and_mul on "
            f"{len(mlps)} layers) {'on' if on else 'off'} on rank {rank}"
        )
        return on

    def __call__(self, mlp, x, final_all_reduce_params=None) -> Optional[torch.Tensor]:
        out = mx_swiglu_mlp(mlp, x, final_all_reduce_params)
        if out is not None:
            return out
        if (
            id(mlp) not in self._pdl
            or not isinstance(x, torch.Tensor)
            or x.dtype != torch.bfloat16
            or x.dim() != 2
            or x.shape[0] == 0
        ):
            return None
        # A bf16 2-D gate_up output with rows: the PDL kernel's contract.
        h1 = mlp.gate_up_proj(x)
        h2 = silu_and_mul_pdl(h1, mlp.swiglu_limit, mlp.swiglu_alpha, mlp.swiglu_beta)
        _log_once("mlp-pdl", "drafter silu_and_mul as a PDL launch")
        return mlp.down_proj(h2, all_reduce_params=final_all_reduce_params, layer_idx=mlp.layer_idx)
