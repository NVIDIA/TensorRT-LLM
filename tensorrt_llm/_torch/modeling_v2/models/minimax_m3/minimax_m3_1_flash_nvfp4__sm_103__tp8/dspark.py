# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 TP8 implementation."""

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
from tensorrt_llm._torch.speculative import dspark as _spec_dspark
from tensorrt_llm._torch.speculative.dspark import DSparkWorker
from tensorrt_llm._torch.speculative.interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    _RNG_SLOT_SPAN,
    _force_accept_params,
    _real_draft_rows,
    should_use_separate_draft_kv_cache,
    tail_bookkeep_draft_len,
    tail_bookkeep_log_once,
)
from tensorrt_llm.logger import logger

from .. import m31_dspark_norms as _dspark_norms
from ..ops import m31_block_verify_fast as _fast_block_verify
from ..ops.step_copy import rows_copy
from .dspark_drafter_glue import DrafterMlp, DrafterPrep, PrepOverlap, merge_later_keys_
from .dspark_s4 import MAX_FAST_BATCH, S4WorkerMixin
from .mxdraft import route_mx_linears
from .ops import m3_step_nodes as _step_nodes
from .ops import m3_verify_bookkeep as _verify_bookkeep
from .ops.comm import allgather_cast as _allgather_cast
from .ops.embedding.m3_embedding import m3_embedding
from .ops.gemm.m31_fc_shard import FcShard
from .ops.spec_decode import strict_accept as _strict_accept
from .ops.spec_decode.dspark_block_tables import enable_parallel_refresh, refresh_block_tables
from .ops.spec_decode.dspark_ctx_advance import advance_ctx_and_read_view, enable_wide_advance
from .ops.spec_decode.dspark_ctx_store import (
    enable_in_place_k_norm,
    fold_k_norm_weight,
    fused_ctx_store,
)
from .ops.spec_decode.dspark_qk_norm_rope import qk_norm_rope, qk_norm_rope_append

# The engine DSpark worker's optional drafter hooks that prebuild arms; without any of them prebuild arms nothing
# and the in-tree DSpark paths run.
_WORKER_HOOKS = (
    "enable_lean_glue",
    "enable_fused_ctx_store",
    "enable_fused_ctx_advance",
    "enable_fused_block_refresh",
    "enable_fused_qk_norm_rope",
    "enable_fused_qk_norm_rope_append",
    "enable_attention_pdl",
    "enable_fused_ar_norm",
    "enable_fused_ar_norm_op",
    "enable_draft_logits_gather_op",
    "enable_fused_kv_rewind",
    # Armed by `DrafterPrep.install`.
    "enable_fused_drafter_inputs",
    "enable_fused_prep_fold",
    "enable_fused_forward_indices",
    "enable_int32_accept_counts",
    "enable_residual_clone",
    # Armed by `DrafterMlp.install`.
    "enable_drafter_mlp",
    # Armed by `dspark_drafter_attn.install`.
    "enable_fused_qkv_norm_rope_append",
    "enable_block_attention",
    # Armed by `PrepOverlap.build`.
    "enable_target_rows_projection",
    # Armed by `m31_block_verify_fast.install`.
    "enable_block_verify_override",
)

_CAPTURE_COPY_LOGGED = [False]


def _capture_copy(spec_metadata, layer_id: int, hidden_states) -> bool:
    """DSparkSpecMetadata.maybe_capture_hidden_states for a residual-free [tokens, hidden] tap of the buffer's dtype
    (its `destination[:num_tokens].copy_(to_save)`) as one copy kernel; False (the in-tree capture runs) for anything
    else.
    """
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
    # The copy launches as a programmatic dependent of the boundary all-reduce and releases its own dependent (the next
    # layer's QKV GEMV) at entry, before its grid wait, so that GEMV stages its weight during the all-reduce as it does
    # on every other layer. The copy waits for the all-reduce before it reads, and the GEMV waits for the copy before it
    # reads anything else.
    if not rows_copy(dst, hidden_states, pdl=True, early_release=True):
        return False
    if not _CAPTURE_COPY_LOGGED[0]:
        _CAPTURE_COPY_LOGGED[0] = True
        logger.info(
            "[M3 dispatch] capture copy kernel taken: drafter layer captures as a copy kernel in the step graph "
            "(programmatic launch, next GEMV released at the copy's entry)"
        )
    return True


_AR_NORM_TAKEN: set = set()


def _ar_norm_log_once(what: str) -> None:
    """Log the first taken call of a drafter all-reduce + norm piece in this process (a host call: eager or
    captured).
    """
    if what not in _AR_NORM_TAKEN:
        _AR_NORM_TAKEN.add(what)
        logger.info(f"[M3 dispatch] drafter all-reduce + norm taken: {what}")


def _od_take_pushed(partial) -> int:
    from .ops.gemm.m3_draft_od_seq import take_pushed

    return take_pushed(partial)


def _drafter_ar_norm_op(mapping):
    """The drafter's fused all-reduce + add + RMSNorm on the target's ordered multicast kernel (one launch instead of
    the all-reduce and the flashinfer add + RMSNorm; the all-reduce sums in another order, so not bitwise):
    (normed, residual + reduced), or None (the Linear's own fused all-reduce runs) for operands it does not take.
    Shapes and the collectively created workspace decide, so every TP rank agrees.
    """
    from .ops import m3_mc_allreduce
    from .ops.comm import m3_mc_allreduce_b1

    def op(partial, residual, norm_weight, eps):
        # The GEMV that produced `partial` may already have pushed its rows into this all-reduce's exchange (its
        # checks mirror the ordered build's below, so a pushed call is always taken there).
        prepushed = _od_take_pushed(partial)
        if partial.dim() != 2 or not 1 <= partial.shape[0] <= m3_mc_allreduce.max_rows():
            assert not prepushed
            return None
        workspace = m3_mc_allreduce.get_workspace(mapping, partial.shape[-1])
        if workspace is None:
            assert not prepushed
            return None
        out = m3_mc_allreduce_b1.m3_mc_allreduce_norm_ordered(
            partial.contiguous(),
            residual.contiguous(),
            norm_weight,
            eps,
            workspace,
            use_pdl=True,
            prepushed=prepushed,
        )
        if out is None:
            if prepushed:
                raise RuntimeError(
                    "the ordered all-reduce declined a call whose rows the GEMV pushed"
                )
            return None
        _ar_norm_log_once(
            "drafter all-reduce + add + RMSNorm on the multicast kernel"
            + (", rows pushed by the GEMV" if prepushed else "")
        )
        return out

    return op


def _enable_tail_pdl(rank) -> None:
    """The spec tail's process-wide launch settings (before any capture and before the kernels compile), logged
    once: the drafter step kernels and the sharded draw's main-stream launches take PDL.
    """
    from . import dspark_sharded_draw
    from .ops.spec_decode import enable_launch_pdl

    enable_launch_pdl(True)
    dspark_sharded_draw.LAUNCH_PDL[0] = True
    logger.info(
        f"M3.1 spec tail PDL: drafter step kernels and the sharded draw's main-stream launches on rank {rank}"
    )


def is_standalone_dspark(spec_config) -> bool:
    """Whether the deployment speculates with a standalone DSpark drafter (own checkpoint, `decoding_type: DSpark`)."""
    return bool(
        spec_config is not None
        and spec_config.spec_dec_mode.use_one_engine()
        and spec_config.spec_dec_mode.is_dspark()
        and (not getattr(spec_config, "draft_is_embedded_in_target", False))
    )


class M3EmbedTokens(nn.Module):
    """The target's token embedding as the module the in-tree drafter borrows (`load_weights_from_target_model`).

    The drafter embeds the bonus and mask tokens through `embed_tokens(ids)`; the target keeps its replicated
    table as a raw tensor and gathers it with `m3_embedding`, so this module calls the same gather on the same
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


_PREP_LOGGED: set = set()


def _prep_log_once(key: str, what: str) -> None:
    if key not in _PREP_LOGGED:
        _PREP_LOGGED.add(key)
        logger.info(f"[M3 dispatch] drafter step prep taken: {what}")


# The verify-logits multicast all-gather serves batches of whole requests up to this many verify rows.
VERIFY_GATHER_MAX_ROWS = 64
_strict_accept_logged = False


def _strict_accept_log_once() -> None:
    global _strict_accept_logged
    if not _strict_accept_logged:
        _strict_accept_logged = True
        logger.info(
            "[M3 dispatch] strict accept taken: fused strict acceptance + next-step input tokens"
        )


_target_logits_logged = False
_kv_rewind_logged = False


def _kv_rewind_log_once() -> None:
    global _kv_rewind_logged
    if not _kv_rewind_logged:
        _kv_rewind_logged = True
        logger.info(
            "[M3 dispatch] KV rewind taken: draft-forward KV rewind + kv_lens bump in one launch"
        )


_gather_logged = set()


def _gather_log_once(key, message: str) -> None:
    if key not in _gather_logged:
        _gather_logged.add(key)
        logger.info(message)


def _target_logits_log_once() -> None:
    global _target_logits_logged
    if not _target_logits_logged:
        _target_logits_logged = True
        logger.info(
            "[M3 dispatch] target logits taken: verify-row logits without the gather_ids copy and the concat"
        )


class M3DSparkWorker(S4WorkerMixin, DSparkWorker):
    """The in-tree `DSparkWorker` with the calls this target's shell makes on its worker: the one-launch Markov
    chain; the strict acceptance and the next-step input tokens in one launch each; at one decode request, the Philox
    rows from the per-token window, and no padding-row zeroing or padding-row probs fill in captured batch-1 graphs
    (bitwise). Everything else is the in-tree path.
    """

    def capture_hidden_states(
        self, spec_metadata, layer_id: int, hidden_states, residual=None
    ) -> None:
        """The in-tree DFlash capture: layer output (hidden + residual) into the static capture buffer (in a captured
        step, the same bytes by a copy kernel).
        """
        if (
            residual is None
            and torch.cuda.is_current_stream_capturing()
            and _capture_copy(spec_metadata, layer_id, hidden_states)
        ):
            return
        spec_metadata.maybe_capture_hidden_states(layer_id, hidden_states, residual)

    _gather_ws = None
    _draft_gather_cols = 0

    def prebuild(self, lm_head: nn.Module, draft_model) -> None:
        """The one-launch Markov chain's shards, buffers, exchange workspace and compiles, then the fused strict-accept
        compiles (rank-local) and the verify-logits gather's workspace and compiles (collective), outside capture,
        every rank, in this order; no fused verify, no coded target head, no fused draft loop.
        """
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        missing = [name for name in _WORKER_HOOKS if not hasattr(self, name)]
        if missing:
            logger.info(
                f"M3.1 DSpark: prebuild skipped on rank {rank}: the DSpark worker has no {missing[0]} hook "
                f"({len(missing)} of {len(_WORKER_HOOKS)} missing); the in-tree DSpark paths run"
            )
            return
        _enable_tail_pdl(rank)
        if lm_head is not None:
            _step_nodes.warm_up(lm_head.weight.device, int(lm_head.weight.shape[-1]), 1)
        self.enable_lean_glue(draft_model, True)
        k = getattr(getattr(self, "spec_config", None), "max_draft_len", 0) or 0
        logger.info(f"M3.1 DSpark: lean drafter glue on rank {rank}")
        fused_store = self.enable_fused_ctx_store(fused_ctx_store)
        folded_k_norm = fold_k_norm_weight(bool(fused_store))
        logger.info(
            (
                "M3.1 DSpark: fused drafter ctx store "
                f"{('on' if fused_store else 'off')}"
                "; k_norm weight in the store kernel "
                f"{('on' if folded_k_norm else 'off')}"
                " on rank "
                f"{rank}"
            )
        )
        fused_advance = self.enable_fused_ctx_advance(advance_ctx_and_read_view)
        adv_wide = enable_wide_advance(bool(fused_advance))
        logger.info(
            f"M3.1 DSpark: fused drafter context advance {('on' if fused_advance else 'off')} "
            f"(one-launch wide copy {('on' if adv_wide else 'off')}) on rank {rank}"
        )
        fused_refresh = self.enable_fused_block_refresh(refresh_block_tables)
        parallel_refresh = enable_parallel_refresh(fused_refresh)
        logger.info(
            (
                "M3.1 DSpark: fused drafter block-table refresh "
                f"{('on' if fused_refresh else 'off')}"
                " on rank "
                f"{rank}"
                " (2-D grid "
                f"{('on' if parallel_refresh else 'off')}"
                ")"
            )
        )
        DrafterPrep(M3EmbedTokens).install(self, draft_model)
        self._prebuild_k_norm(draft_model, bool(fused_store))
        if fused_store:
            self._prebuild_prep_splitk_kv(draft_model)
        fused_qk_norm_rope = self.enable_fused_qk_norm_rope(draft_model, qk_norm_rope)
        logger.info(
            f"M3.1 DSpark: fused drafter q/k norm + RoPE {('on' if fused_qk_norm_rope else 'off')} on rank {rank}"
        )
        append_fuse = self.enable_fused_qk_norm_rope_append(
            draft_model, qk_norm_rope_append if fused_qk_norm_rope else None
        )
        logger.info(
            (
                "M3.1 DSpark: drafter K / V append in the q/k norm + RoPE launch "
                f"{('on' if append_fuse else 'off')}"
                " on rank "
                f"{rank}"
            )
        )
        attn_pdl = self.enable_attention_pdl(draft_model, True)
        logger.info(
            f"M3.1 DSpark: drafter attention PDL {('on' if attn_pdl else 'off')} on rank {rank}"
        )
        mx = (
            0
            if k <= 0
            else route_mx_linears(draft_model, [b * k for b in range(1, MAX_FAST_BATCH + 1)])
        )
        logger.info(f"M3.1 DSpark: MXFP8 drafter GEMV on {mx} projections on rank {rank}")
        from .mxdraft import route_mx_swiglu

        n_sw = route_mx_swiglu(draft_model) if mx else 0
        logger.info(
            f"M3.1 DSpark: gate_up GEMV + activation in one launch on {n_sw} layers on rank {rank}"
        )
        DrafterMlp.install(self, draft_model)
        draft_model._dflash_merge_future_op = merge_later_keys_
        from .dspark_drafter_attn import install as _install_drafter_attn

        _install_drafter_attn(self, draft_model, k)
        self._prebuild_drafter_ar_norm(draft_model)
        self._prebuild_fc_shard(draft_model)
        self._prep_overlap = PrepOverlap.build(self, draft_model, bool(fused_store))
        self.prebuild_s4(lm_head, draft_model)
        if lm_head is not None:
            _strict_accept.precompile((self.max_draft_len,), lm_head.weight.device)
        self._gather_ws = self._prebuild_verify_gather(lm_head) if lm_head is not None else None
        self._draft_gather_cols = (
            self._prebuild_draft_gather(lm_head) if self._gather_ws is not None else 0
        )
        draft_gather = self.enable_draft_logits_gather_op(
            self._draft_logits_gather if self._draft_gather_cols else None
        )
        logger.info(
            f"M3.1 DSpark: draft-logits all-gather on the multicast kernel {('on' if draft_gather else 'off')} "
            f"on rank {rank}"
        )
        self._sharded_draw = self._prebuild_sharded_draw(lm_head, draft_model)
        if self._sharded_draw is not None:
            _spec_dspark.set_ancestral_block_override(_sharded_block_draw)
        verify = _fast_block_verify.install(self)
        logger.info(
            f"M3.1 DSpark: four-launch block verification {'on' if verify else 'off'} on rank {rank}"
        )
        fused_kv_rewind = False
        if lm_head is not None:
            _strict_accept.precompile_kv_rewind(lm_head.weight.device)
            self._kv_rewind_buf = torch.empty(
                _strict_accept.max_requests(), dtype=torch.int32, device=lm_head.weight.device
            )
            fused_kv_rewind = self.enable_fused_kv_rewind(self._kv_rewind_op)
        logger.info(
            (
                "M3.1 DSpark: one-launch draft-forward KV bookkeeping "
                f"{('on' if fused_kv_rewind else 'off')}"
                " on rank "
                f"{getattr(getattr(self, 'mapping', None), 'tp_rank', None)}"
            )
        )
        self._vbk_ready = bool(fused_kv_rewind)
        if self._vbk_ready:
            _verify_bookkeep.warm_up(lm_head.weight.device)
        logger.info(
            "M3.1 DSpark: post-verify bookkeeping (forced acceptance, KV rewind) "
            f"in one launch: {('on' if self._vbk_ready else 'off (needs the one-launch KV bookkeeping)')} "
            f"(rank {rank})"
        )

    # Post-verify bookkeeping state: set up by prebuild; one step's deferred forced acceptance (reset at every step's
    # start and end).
    _vbk_ready = False
    _vbk_force = None
    _vbk_logged = False
    # Step-tail state: the model's boundary-pack fold (set by arm_step_tail_fold) and this step's deferred rewind / next
    # input tokens for its graph tail, or None.
    _step_tail_fold = None
    _step_tail = None

    @staticmethod
    def _aligned16(*tensors) -> bool:
        return all(t.data_ptr() % 16 == 0 for t in tensors)

    def _apply_force_accepted_tokens(
        self, num_accepted_tokens, num_contexts, runtime_draft_len: int, spec_metadata=None
    ):
        """In a captured decode-only step the forced-acceptance override is deferred to the fused post-verify
        launch (`_prepare_kv_for_draft_forward`), which writes the same counts into the same tensor
        before anything reads them; any other step runs the in-tree override. Not deferred when
        occurrence penalties are on (`_commit_occurrence_counts` reads the forced counts right after the accept) or
        under ragged verification (the accept clamps the forced counts to `verify_lens` right after the override):
        there the in-tree override runs here and the fused launch does the rest.
        """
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
            and 0 < num_accepted_tokens.numel() <= _verify_bookkeep.MAX_ROWS
        ):
            self._vbk_force = (num_contexts, runtime_draft_len, spec_metadata)
            return num_accepted_tokens
        return super()._apply_force_accepted_tokens(
            num_accepted_tokens, num_contexts, runtime_draft_len, spec_metadata=spec_metadata
        )

    def _vbk_force_args(self, runtime_draft_len: int, spec_metadata, device):
        """The one-launch bookkeeping's forced-acceptance arguments, drawn as `_apply_force_accepted_tokens` draws, or
        None where that method leaves the counts unchanged."""
        params = _force_accept_params(self, runtime_draft_len, spec_metadata, device)
        if params is None:
            return None
        base_total, max_total, frac_part = params
        if frac_part > 0.0:
            return (
                _verify_bookkeep.FORCE_FRAC,
                self._force_accept_rng_pool,
                self._force_accept_rng_counter,
                base_total,
                max_total,
                float(frac_part),
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_SLOT_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            )
        return (_verify_bookkeep.FORCE_INT, base_total)

    def _prepare_kv_for_draft_forward(
        self, attn_metadata, num_accepted_tokens, num_contexts: int, batch_size: int
    ):
        """In a captured decode-only step, the deferred forced acceptance and the draft-forward KV rewind amount and
        kv_lens increment in one launch; the bookkeeping after them is the in-tree one. Any other step (or operands the
        launch does not take) runs the in-tree lines, the deferred override first.
        """
        force, self._vbk_force = self._vbk_force, None
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        buf = self._kv_rewind_buf
        n = batch_size - num_contexts
        real = _real_draft_rows(force[2], n) if force is not None else None
        if (
            self._vbk_ready
            and kv_lens is not None
            and buf is not None
            and self._fused_kv_rewind is not None
            and num_contexts == 0
            and n > 0
            and torch.cuda.is_current_stream_capturing()
            and _verify_bookkeep.supports(num_accepted_tokens, kv_lens, buf, 0, n, real_rows=real)
            and self._aligned16(num_accepted_tokens, kv_lens, buf)
        ):
            fargs = (
                self._vbk_force_args(force[1], force[2], num_accepted_tokens.device)
                if force is not None
                else None
            )
            self._kv_rewind_amount = _verify_bookkeep.verify_bookkeep(
                num_accepted_tokens, kv_lens, buf, 0, n, force=fargs, real_rows=real
            )
            self._kv_rewind_nc = 0
            self._kv_rewind_bs = batch_size
            self._kv_rewind_pending = True
            attn_metadata.update_for_spec_dec()
            if not self._vbk_logged:
                self._vbk_logged = True
                logger.info(
                    "[M3 dispatch] post-verify bookkeeping in one launch (forced acceptance "
                    f"{'on' if fargs is not None else 'off'}) "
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

    def arm_step_tail_fold(self, fold) -> None:
        """The model's boundary-pack fold whose graph tail takes this worker's last two lines."""
        self._step_tail_fold = fold

    def take_step_tail(self):
        """The step's deferred tail work for the graph tail (`graph_tail`), or None; cleared."""
        tail, self._step_tail = self._step_tail, None
        return tail

    def flush_step_tail(self, tail) -> None:
        """The deferred tail work as the in-tree lines, for a graph tail that did not fold it."""
        if not tail:
            return
        rewind = tail.pop("rewind", None)
        if rewind is not None:
            kv, amount = rewind
            kv -= amount
            kv.clamp_(min=0)
        nnew = tail.pop("nnew", None)
        if nnew is not None:
            accepted, num_accepted, batch_idx, next_draft, out = nnew
            out.copy_(self._next_new_tokens_now(accepted, next_draft, batch_idx, 1, num_accepted))

    def _step_tail_armed(self, attn_metadata) -> bool:
        fold = self._step_tail_fold
        return (
            fold is not None
            and attn_metadata.num_contexts == 0
            and attn_metadata.num_seqs == 1
            and torch.cuda.is_current_stream_capturing()
            and fold.tail_fold_ready()
        )

    def _apply_kv_rewind_after_draft(self, attn_metadata, spec_metadata):
        """In an armed step, the one row's post-draft rewind (`kv_lens -= amount`, clamped at 0) is left to the graph
        tail's launch; any other step, or a rewind the chain already applied, runs the in-tree lines.
        """
        tail = self._step_tail
        amount = getattr(self, "_kv_rewind_amount", None)
        kv_lens = getattr(attn_metadata, "kv_lens_cuda", None)
        if (
            tail is not None
            and not getattr(self, "_chain_rewound", False)
            and amount is not None
            and kv_lens is not None
            and getattr(self, "_kv_rewind_nc", None) == 0
            and getattr(self, "_kv_rewind_bs", None) == 1
            and amount.numel() == 1
            and torch.cuda.is_current_stream_capturing()
        ):
            self._kv_rewind_pending = False
            tail["rewind"] = (kv_lens[0:1], amount)
            return
        return super()._apply_kv_rewind_after_draft(attn_metadata, spec_metadata)

    def _prebuild_k_norm(self, draft_model, store: bool) -> None:
        """The fused context store's in-place context k_norm (with the fused store, a one-KV-head drafter), outside
        capture; logged once.
        """
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        knorm = False
        if store and getattr(draft_model, "_build_fused_kv_buffers", None) is not None:
            if getattr(draft_model, "_fused_kv_weight", None) is None:
                draft_model._build_fused_kv_buffers()
            eps = getattr(draft_model, "_k_norm_eps", None)
            if eps is not None and getattr(draft_model, "_num_kv_heads", 0) == 1:
                knorm = enable_in_place_k_norm(True)
        logger.info(
            f"M3.1 DSpark in-place context k_norm {'on' if knorm else 'off'} on rank {rank}"
        )

    def _prebuild_prep_splitk_kv(self, draft_model) -> None:
        """The fused ctx store's K / V GEMM (a cuBLAS split-K GEMM + splitKreduce) on ops/gemm/m3_draft_splitk_seq:
        cuBLAS's split points, per-split k16 MMA order and in-order reduce, with the reduce in the GEMM's launch; routed
        at every row count up to `MAX_ROWS` when `serves` admits the weight (rank-local; outside capture); logged once.
        No load-time comparison with F.linear runs.
        """
        from .ops.gemm import m3_draft_splitk_seq as _sk
        from .ops.spec_decode.dspark_ctx_store import set_kv_gemm

        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        if getattr(draft_model, "_fused_kv_weight", None) is None and hasattr(
            draft_model, "_build_fused_kv_buffers"
        ):
            draft_model._build_fused_kv_buffers()
        weight = getattr(draft_model, "_fused_kv_weight", None)
        split = 2048  # cuBLAS's 3 splits of K 6144 (nvjet ..._4x1_v_bz_splitK)
        rows = ()
        why = "not served"
        if (
            weight is not None
            and getattr(draft_model, "_fused_kv_bias", None) is None
            and _sk.serves(int(weight.shape[0]), int(weight.shape[1]), 1, split)
        ):
            rows = tuple(range(1, _sk.MAX_ROWS + 1))
            why = ""
        if rows:
            ok_rows = frozenset(rows)

            def kv_gemm(x, w, _w=weight, _rows=ok_rows):
                if w is not _w or x.shape[0] not in _rows:
                    return None
                y = _sk.gemm(x, w, split, True)
                if y is not None:
                    _prep_log_once(
                        "splitk-kv",
                        "context K / V GEMM + split-K reduce in one launch (cuBLAS's order)",
                    )
                return y

            set_kv_gemm(kv_gemm)
        logger.info(
            "M3.1 DSpark: context K / V GEMM + split-K reduce in one launch "
            f"{f'on at rows {sorted(rows)}' if rows else 'off'}"
            f"{'' if not why else f' ({why})'} on rank {rank}"
        )

    def _prebuild_drafter_ar_norm(self, draft_model) -> None:
        """The drafter's fused all-reduce + norm op (it declines per call to the stock path) and the drafter's o_proj /
        down projections on ops/gemm/m3_draft_od_seq (cuBLAS's k16 MMA steps in cuBLAS's order, the same bits, with the
        weight staged before the grid wait), which also pushes its rows into that all-reduce, outside capture.
        """
        rank = getattr(getattr(self, "mapping", None), "tp_rank", None)
        ar = self.enable_fused_ar_norm(draft_model, True) and self.enable_fused_ar_norm_op(
            draft_model, _drafter_ar_norm_op(self.mapping)
        )
        od = ""
        if ar:
            from .ops.gemm.m3_draft_od_seq import route as _od_route

            n_od = _od_route(draft_model, self.mapping, True, True)
            od = f", o_proj / down_proj GEMV pushing into it on {n_od} projections"
        else:
            od = (
                " (the DSpark worker declined it: it needs a TP group, no block convolutions, plain RMSNorms "
                "and Linears that own their all-reduce)"
            )
        logger.info(
            f"M3.1 DSpark: drafter multicast all-reduce + norm {'on' if ar else 'off'}{od} on rank {rank}"
        )

    _kv_rewind_buf = None

    def _kv_rewind_op(self, num_accepted, kv_lens, nc: int, bs: int):
        """The DFlash KV-rewind hook: `1 - num_accepted[nc:bs]` (a view of the persistent buffer) with
        `kv_lens[nc:bs] += 1` in one launch, or None (the stock lines) for operands or a variant it does not take.
        """
        n = bs - nc
        buf = self._kv_rewind_buf
        if buf is None or not _strict_accept.supports_kv_rewind(num_accepted, kv_lens, buf, nc, n):
            return None
        if not _strict_accept.is_compiled_kv_rewind(num_accepted, kv_lens):
            return None
        _kv_rewind_log_once()
        return _strict_accept.spec_kv_rewind(num_accepted, kv_lens, buf, nc, n)

    def _all_ranks_ok(self, local: bool) -> bool:
        """Whether `local` holds on every rank of the TP group: the multicast gathers are set up on every rank or on
        none (a rank that is not eligible, or whose compile failed, turns them off everywhere).
        """
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _mnnvl_workspace_all_succeeded,
        )

        return _mnnvl_workspace_all_succeeded(_get_mnnvl_workspace_comm(self.mapping), local)

    def _prebuild_verify_gather(self, lm_head: nn.Module):
        """The verify-logits multicast gather's workspace and its verify-row compiles, or None (every rank alike): at a
        draft length with too many verify rows, without a column-parallel bf16 head over a TP group, or when a compile
        fails on any rank.
        """
        from tensorrt_llm._torch.modules.linear import TensorParallelMode

        mapping = self.mapping
        if mapping.tp_size <= 1 or mapping.enable_attention_dp:
            return None
        cols = int(getattr(lm_head, "out_features", 0))
        sms = torch.cuda.get_device_properties(lm_head.weight.device).multi_processor_count
        off = [
            why
            for why, bad in (
                (
                    f"draft length {int(self.max_draft_len)}: more than {VERIFY_GATHER_MAX_ROWS} verify rows "
                    "at batch 1",
                    int(self.max_draft_len) + 1 > VERIFY_GATHER_MAX_ROWS,
                ),
                (
                    "not a column-parallel, gathered, unpadded, bias-free head",
                    getattr(lm_head, "tp_mode", None) != TensorParallelMode.COLUMN
                    or not getattr(lm_head, "gather_output", False)
                    or getattr(lm_head, "padding_size", 0) != 0
                    or (getattr(lm_head, "bias", None) is not None),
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
        if not self._all_ranks_ok(not off):
            logger.info(
                (
                    "M3.1 DSpark verify-logits gather: off on rank "
                    f"{mapping.tp_rank}"
                    " ("
                    f"{'; '.join(off) or 'off on another rank'}"
                    "); the verify logits use the NCCL all-gather"
                )
            )
            return None
        k1 = int(self.max_draft_len) + 1
        rows = tuple((b * k1 for b in range(1, VERIFY_GATHER_MAX_ROWS // k1 + 1)))
        start = time.perf_counter()
        try:
            # The workspace set-up raises on every rank when it fails on any.
            ready = _allgather_cast.precompile(
                lm_head.mapping, cols, rows, lm_head.weight.device, agree=self._all_ranks_ok
            )
            ws = _allgather_cast.workspace_args(lm_head.mapping, cols) if ready else None
        except RuntimeError as exc:
            logger.warning(
                f"M3.1 DSpark verify-logits gather: workspace set-up failed ({exc}); every rank keeps the NCCL "
                "all-gather"
            )
            return None
        if ws is None:
            logger.warning(
                "M3.1 DSpark verify-logits gather: a compile failed on some rank; every rank keeps the NCCL all-gather"
            )
            return None
        logger.info(
            (
                "M3.1 DSpark: one-launch verify all-gather set up on rank "
                f"{mapping.tp_rank}"
                "/"
                f"{mapping.tp_size}"
                " (shard "
                f"{cols}"
                " columns, rows "
                f"{rows}"
                ", workspace "
                f"{ws['ws_uc'].numel() * 4}"
                " bytes/rank, set-up "
                f"{time.perf_counter() - start:.2f}"
                " s)"
            )
        )
        return ws

    def _prebuild_draft_gather(self, lm_head: nn.Module) -> int:
        """Compile the fp32 draft-logits gather for B * K rows up to its capacity, on every rank (the verify gather's
        workspace and agreement); its shard columns, or 0 (every rank alike) when a compile fails anywhere.
        """
        cols = int(getattr(lm_head, "out_features", 0))
        k = int(self.max_draft_len)
        if k <= 0 or cols % 4 != 0:
            return 0
        rows = tuple((b * k for b in range(1, _allgather_cast.MAX_ROWS_FP32 // k + 1)))
        if not _allgather_cast.precompile_f32(
            lm_head.mapping, cols, rows, lm_head.weight.device, agree=self._all_ranks_ok
        ):
            logger.warning(
                "M3.1 DSpark draft-logits gather: a compile failed on some rank; every rank keeps the NCCL all-gather"
            )
            return 0
        return cols

    def _draft_logits_gather(self, logits: torch.Tensor):
        """The draft logits gathered in one launch on the verify gather's workspace, or None (the stock all-gather) for
        a shape that is not compiled; the decision depends on the shape only, the same on every rank.
        """
        rows = logits.numel() // max(int(logits.shape[-1]), 1)
        if (
            logits.dtype != torch.float32
            or int(logits.shape[-1]) != self._draft_gather_cols
            or (
                not _allgather_cast.is_compiled(
                    rows,
                    self._draft_gather_cols,
                    self._gather_ws["world"],
                    device=logits.device,
                    fp32=True,
                )
            )
        ):
            _gather_log_once(
                ("draft-gather", rows, logits.dtype),
                f"[M3 dispatch] draft-logits all-gather not taken: {rows} rows {logits.dtype}; NCCL all-gather",
            )
            return None
        _gather_log_once(
            "draft-gather",
            "[M3 dispatch] draft-logits all-gather taken: one launch on the verify gather's workspace",
        )
        return _allgather_cast.gather_last_dim_f32(logits.contiguous(), **self._gather_ws)

    def _prebuild_fc_shard(self, draft_model) -> None:
        """The drafter fc as column shards (the full fc's cuBLASLt algo, bitwise) + a multicast all-gather of tagged
        bf16 words (collective: every rank builds or every rank declines, FcShard.build's agreement).
        """
        rank = getattr(self.mapping, "tp_rank", None)
        if not hasattr(draft_model, "_dflash_fc_shard"):
            return
        fc = getattr(draft_model, "fc", None)
        shard = None
        if getattr(draft_model, "_dflash_fc_split", None) is None:
            shard = FcShard.build(fc, self.mapping)
        mc = shard.set_multicast_gather(True) if shard is not None else False
        ll = shard.set_ll_gather(True) if mc else False
        draft_model._dflash_fc_shard = shard
        logger.info(
            f"M3.1 DSpark: drafter fc column shards {'on' if shard is not None else 'off'} (gather "
            f"{('tagged-word' if ll else 'multicast') if mc else 'NCCL'}) on rank {rank}"
        )

    def _head_shard(self, lm_head: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's TP8 vocab shard of the head's logits: the head's own GEMM."""
        return lm_head.apply_linear(hidden_states, None)

    _sharded_draw = None
    _sharded_draw_logged = False

    def _prebuild_sharded_draw(self, lm_head: nn.Module, draft_model):
        """The sampled-mode Markov draw on this rank's vocab shard (no all-gather of the draft logits; bitwise the
        in-tree draw), set up and compiled on every rank or on none; None when off.
        """
        from .dspark_sharded_draw import BMAX, KMAX, ShardedMarkovDraw

        mapping = self.mapping
        rank = getattr(mapping, "tp_rank", None)
        w1 = getattr(draft_model, "markov_w1", None)
        w2 = getattr(draft_model, "markov_w2", None)
        k = int(self.max_draft_len)
        tp = mapping.tp_size
        off = [
            why
            for why, bad in (
                ("no Markov head", w1 is None or w2 is None),
                ("TP 1 or attention DP", tp <= 1 or mapping.enable_attention_dp),
                (
                    "Markov weights not bf16 [vocab, 256]",
                    w1 is not None
                    and w2 is not None
                    and (
                        w1.dtype != torch.bfloat16
                        or w2.dtype != torch.bfloat16
                        or tuple(w1.shape) != tuple(w2.shape)
                        or w1.shape[1] != 256
                    ),
                ),
                (
                    "vocab does not split over the TP ranks",
                    w1 is not None and w1.shape[0] % tp != 0,
                ),
                (f"draft length {k} outside 1..{KMAX}", not 1 <= k <= KMAX),
                (
                    "the drafter head's logits are not this rank's shard (sharded logits off)",
                    self._s4 is None or not getattr(self, "_s4_logits_on", False),
                ),
            )
            if bad
        ]
        if not self._all_ranks_ok(not off):
            logger.info(
                f"M3.1 DSpark sharded draw: off on rank {rank} ({'; '.join(off) or 'off on another rank'})"
            )
            return None
        vocab = int(w1.shape[0])
        # The q-push buffers are a collective allocation: every rank agrees before any allocates.
        qpush = self._all_ranks_ok(True)
        draw = ShardedMarkovDraw.create(mapping, vocab, int(w1.shape[1]), w1.device, qpush=qpush)
        # Compile and run once on every rank together (outside capture): no rank waits on a peer's compile later.
        dev = w1.device
        shard = vocab // tp
        probs = torch.zeros(2, k, vocab, dtype=torch.float32, device=dev)
        one = torch.ones(1, dtype=torch.int64, device=dev)
        draw(
            torch.zeros(1, k, shard, dtype=torch.bfloat16, device=dev), one.clone(), w1, w2,
            torch.ones(1, dtype=torch.float32, device=dev), one.clone(), one.clone(), _RNG_SLOT_SPAN, probs,
            one.clone(), -1, self._sharded_draw_gather,
        )  # fmt: skip
        torch.cuda.synchronize()
        g = draw.geo
        cluster_txt = "; cluster step " + (
            "on, " + draw.cluster_info if draw._cluster else draw.cluster_info
        )
        logger.info(
            (
                f"M3.1 DSpark: sampled Markov draw on the vocab shard set up on rank {rank}/{tp} (shard "
                f"{shard} columns, chunks {g['C0']}..{g['C0'] + g['N_OWNED'] - 1}, prefix {g['PREFIX']}, halo "
                f"{g['HALO']}, batches 1..{BMAX}, K={k}; q gather "
                f"{'multicast' if self._draft_gather_cols == shard else 'NCCL'}; q push per position "
                f"{'on (one request)' if qpush else 'off'}; chunk draw over quarter tiles on (one request)"
                f"{cluster_txt})"
            )
        )
        return draw

    def s4_skips_logits_copy(self, mode, spec_metadata, draft_model) -> bool:
        """With the sharded draw, an ancestrally sampled step never reaches the chain's _refine_block_logits, the only
        reader of its padded copy of the shard logits; host state only, fixed per captured graph.
        """
        return (
            self._sharded_draw is not None
            and mode == "logits"
            and self._samples_block_ancestrally(draft_model, spec_metadata)
        )

    def _sharded_draw_gather(self, q: torch.Tensor) -> torch.Tensor:
        """`torch.cat(all_gather(q), -1)` of the fp32 [B, K, S] proposal shard: the multicast gather when compiled
        for the shape, else NCCL (both copies; shapes decide, the same on every rank).
        """
        if self._draft_gather_cols == q.shape[-1] and self._gather_ws is not None:
            rows = q.numel() // q.shape[-1]
            if _allgather_cast.is_compiled(
                rows, q.shape[-1], self._gather_ws["world"], device=q.device, fp32=True
            ):
                out = _allgather_cast.gather_last_dim_f32(q.contiguous(), **self._gather_ws)
                if out is not None:
                    return out
        return allgather(q.contiguous(), self.mapping, dim=-1)

    def sharded_block_draw(
        self, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
    ):
        """The stock ancestral draw (`sample_markov_block` over the all-gathered draft logits) run on
        this rank's vocab shard, the same tokens and proposal bits; (tokens, vocab), or None for a step it does not
        take (shapes and host state only, the same on every rank), which then runs the stock path.
        """
        draw = self._sharded_draw
        if (
            draw is None
            or spec_metadata is None
            or spec_metadata.is_all_greedy_sample
            or not self._draft_logits_are_sharded(gen_logits, spec_metadata)
            or not draw.supports(gen_logits, int(self.max_draft_len))
        ):
            return None
        seed, offset = self._rng_state_per_request(
            spec_metadata, num_contexts, batch_size, slot=spec_metadata.rng_draft_slot(0)
        )
        # A dummy_slot_row of 0 is not published yet: row 0 is then a live request's, not padding.
        padding_slot = getattr(spec_metadata, "dummy_slot_row", 0)
        tokens = draw(
            gen_logits,
            inputs["first_prev_tokens"],
            draft_model.markov_w1,
            draft_model.markov_w2,
            spec_metadata.request_temperatures[num_contexts:batch_size],
            seed,
            offset,
            _RNG_SLOT_SPAN,
            spec_metadata.draft_probs,
            spec_metadata.batch_slot_ids[num_contexts:batch_size],
            padding_slot if padding_slot > 0 else -1,
            self._sharded_draw_gather,
        )
        if spec_metadata.draft_probs is not None:
            spec_metadata.draft_probs_last_dim = draw.vocab
        if not self._sharded_draw_logged:
            self._sharded_draw_logged = True
            logger.info(
                (
                    "[M3 dispatch] sharded draw taken: sampled Markov draw on the vocab shard, no draft-logits "
                    f"all-gather (batch {gen_logits.shape[0]}) on rank {self.mapping.tp_rank}"
                )
            )
        return tokens, draw.vocab

    def _strict_accept_eligible(
        self, logits, draft_tokens, num_contexts: int, batch_size: int, spec_metadata
    ) -> bool:
        """Whether this step's strict acceptance takes the fused op: a decode-only, non-ragged step whose logits hold
        exactly batch_size x (D + 1) verify rows and whose drafts the op takes. Host state and shapes only, so it is
        fixed per captured graph and the same on every rank. Decided before the target tokens are sampled, so the
        sampler runs exactly once either way.
        """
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
        RNG pool and counters advance as on an in-tree step).
        """
        if not self._strict_accept_eligible(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        ):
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
            _strict_accept_log_once()
        else:
            accepted, num_accepted = _strict_accept.spec_strict_accept.reference(
                target_tokens, draft_tokens
            )
        num_accepted = self._apply_force_accepted_tokens(
            num_accepted, num_contexts, draft_tokens.shape[-1], spec_metadata=spec_metadata
        )
        return (accepted, num_accepted)

    def target_logits(self, hidden_states, attn_metadata, spec_metadata, lm_head: nn.Module):
        """The verify rows' gathered fp32 target logits (no gather_ids copy, no concat), or None for the logits
        processor.

        On a decode-only, non-ragged step every row is a verify row and `gather_ids` is `arange(num_tokens)` (each
        generation request extends it with the next `1 + D` row indices), so the rows are a slice, not a gather.
        The processor's head is the column-parallel BF16 GEMM, an all-gather along the vocab (NCCL, then a concat)
        and `.float()`; here the same all-gather runs along dim 0 (no concat) and one strided copy writes the
        rank-major shards into the fp32 output: the same bytes, an exact widening. Shapes and host state only, so
        the decision is fixed per captured graph and the same on every rank.
        """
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
            or (getattr(lm_head, "bias", None) is not None)
        ):
            return None
        shard = self._head_shard(lm_head, hidden_states)
        _target_logits_log_once()
        tp = lm_head.tp_size
        if tp == 1:
            return shard.float()
        if self._gather_ws is not None:
            if rows <= VERIFY_GATHER_MAX_ROWS and _allgather_cast.is_compiled(
                rows, shard.shape[-1], tp, 0, shard.device
            ):
                _gather_log_once(
                    "taken",
                    "[M3 dispatch] verify-logits allgather_cast taken: verify logits gathered in one launch",
                )
                return _allgather_cast.allgather_cast(shard, **self._gather_ws)
            _gather_log_once(
                rows,
                (
                    "[M3 dispatch] verify-logits allgather_cast not taken: "
                    f"{rows}"
                    " verify rows (compiled: verify rows up to "
                    f"{VERIFY_GATHER_MAX_ROWS}"
                    "); NCCL all-gather"
                ),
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
        """For the one row of an armed step, an int32 output the graph tail's launch fills (the same
        values); else `_next_new_tokens_now`.
        """
        tail = self._step_tail
        if (
            tail is not None
            and batch_size == 1
            and accepted_tokens.dtype == torch.int32
            and accepted_tokens.dim() == 2
            and accepted_tokens.stride(1) == 1
            and num_accepted_tokens.dtype == torch.int32
            and next_draft_tokens.dtype == torch.int32
            and next_draft_tokens.dim() == 2
            and next_draft_tokens.shape[0] == 1
            and next_draft_tokens.stride(1) == 1
        ):
            out = torch.empty(
                (1, next_draft_tokens.shape[1] + 1),
                dtype=torch.int32,
                device=next_draft_tokens.device,
            )
            tail["nnew"] = (
                accepted_tokens,
                num_accepted_tokens,
                batch_indices_cuda[:1],
                next_draft_tokens,
                out,
            )
            return out
        return self._next_new_tokens_now(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, batch_size, num_accepted_tokens
        )

    def _next_new_tokens_now(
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
            and (next_draft_tokens.shape[0] == batch_size)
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

    _rng_win = None
    _prep_overlap = None

    def _forward_impl(self, *args, **kwargs):
        """The DFlash step (through the one-launch Markov chain mixin); the Philox offsets window lives for one step
        only (set by its accept call, read by its draft block), so a step whose accept did not stash one recomputes it.
        """
        self._rng_win = None
        self._vbk_force = None
        attn_metadata = kwargs.get("attn_metadata", args[4] if len(args) > 4 else None)
        self._step_tail = (
            {}
            if self._step_tail_fold is not None
            and attn_metadata is not None
            and self._step_tail_armed(attn_metadata)
            else None
        )
        overlap = self._prep_overlap
        done = False
        try:
            if overlap is not None:
                overlap.begin(
                    self,
                    kwargs.get("input_ids", args[0] if len(args) > 0 else None),
                    attn_metadata,
                    kwargs.get("spec_metadata", args[5] if len(args) > 5 else None),
                    kwargs.get("draft_model", args[6] if len(args) > 6 else None),
                )
            out = super()._forward_impl(*args, **kwargs)
            done = True
            return out
        finally:
            if overlap is not None:
                overlap.end(failed=not done)
            self._rng_win = None
            self._vbk_force = None

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        out = super().sample_and_accept_draft_tokens(logits, attn_metadata, spec_metadata)
        if self._prep_overlap is not None:
            self._prep_overlap.finish()
        return out

    def prepare_1st_drafter_inputs(self, *args, **kwargs):
        try:
            return super().prepare_1st_drafter_inputs(*args, **kwargs)
        finally:
            if self._prep_overlap is not None:
                self._prep_overlap.join()

    def _rng_state_per_request(self, spec_metadata, start=0, end=None, repeat=1, *, slot):
        """At one decode request, the accept and draft-block Philox (seed, offset) rows read from the
        per-token buffers (one int64 add per step instead of eight launches), else the in-tree expansion.

        `_populate_request_rng_state` writes row r (0..K) of the request's per-token window as
        `seeds[r] = seed` and `offsets[r] = o + r * SPAN` (o = `request_offsets[0]`; the host sum fits int64,
        or its upload would have raised), uploaded with `request_seeds` / `request_offsets` on every sampled step.
        The in-tree rows are `(o + slot * SPAN) + k * SPAN`: draft row k at slot K + 1 is `offsets[k] + (K + 1) *
        SPAN` and the accept row at slot 2K + 1 is `offsets[K] + (K + 1) * SPAN`. Integer addition is associative
        and commutative mod 2^64, so the window `offsets[0:K + 1] + (K + 1) * SPAN` holds exactly the in-tree
        offsets, even where they wrap, and the seeds are the request's seed by construction. The returned tensors are
        contiguous int64 views with one entry per row, as the in-tree ones. Preconditions are host state and shapes
        (`tail_bookkeep_draft_len`), so the choice is fixed per captured graph.
        """
        state = self._rng_window(spec_metadata, start, end, repeat, slot)
        if state is not None:
            return state
        return super()._rng_state_per_request(spec_metadata, start, end, repeat, slot=slot)

    def _rng_window(self, spec_metadata, start, end, repeat: int, slot: int):
        """The per-token window's (seed, offset) rows, or None (the in-tree expansion) outside its preconditions."""
        k = tail_bookkeep_draft_len(spec_metadata, start, end)
        if k == 0:
            return None
        first = spec_metadata.rng_draft_slot(0)
        if first != k + 1 or spec_metadata.rng_accept_slot != first + k:
            return None
        accept = repeat == 1 and slot == spec_metadata.rng_accept_slot
        block = repeat == k and slot == first
        if not (accept or block):
            return None
        stash = self._rng_win
        if block and stash is not None and (stash[0] is spec_metadata):
            win = stash[1]
        else:
            win = spec_metadata.offsets[: k + 1] + first * _RNG_SLOT_SPAN
        tail_bookkeep_log_once(
            "rng window", "Philox seeds / offsets from the per-token window (one add per step)"
        )
        if accept:
            self._rng_win = (spec_metadata, win)
            return (spec_metadata.request_seeds[0:1], win[k : k + 1])
        self._rng_win = None
        return (spec_metadata.seeds[:k], win[:k])

    def _zero_padding_rows(
        self,
        logits,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
        rows_per_request: int,
        *,
        packed_verify: bool = False,
    ):
        """No padding-row zeroing while a batch-1 decode graph is captured, else the in-tree zeroing.

        Why the in-tree result is a bitwise copy of `logits` on every replay of such a graph:
        (i) a batch-1 graph replays exactly one real request. `CUDAGraphRunner._get_padded_batch` only appends
            dummies after the batch's own requests, up to the graph's size, and the executor forwards no empty batch
            without attention DP (`_can_queue`: batch_size > 0), so a size-1 graph never holds a dummy. Under
            attention DP an empty rank does run a dummy, so attention DP is excluded.
        (ii) a real request's slot is its `py_seq_slot` in `[0, slot_capacity)` and the padding marker is
            `dummy_slot_row == slot_capacity` (`prepare_rejection_sampling_buffers`), so the padding mask is
            all-false and the in-tree `masked_fill` copies `logits` unchanged.
        (iii) every consumer is out-of-place (the non-fused probs: the softmax / top-k mask ops and the m31_softmax_mc
            override allocate their outputs, top-p reads probs), so returning `logits` itself instead of that copy
            exposes no write to the caller's verify logits. The fused modes are not audited and keep the copy.
        (iv) the consumers see the layout the copy would have: the skip needs contiguous logits at a 256-byte aligned
            address (the copy is a fresh contiguous allocation, which the caching allocator aligns at least that much),
            since the m31_softmax_mc override takes contiguous, 16-byte aligned inputs only.
        Eager steps (the graph warmup's dummy included) keep the in-tree zeroing; so do padded graphs (2..8), which
        can hold dummies, and ragged verification (its layout check). Host state only, fixed per captured graph.
        """
        if self._skips_padding_rows(logits, spec_metadata, num_contexts, batch_size):
            tail_bookkeep_log_once(
                "padding rows", "padding-row zeroing skipped in captured batch-1 graphs"
            )
            return logits
        return super()._zero_padding_rows(
            logits,
            spec_metadata,
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify,
        )

    def _uniform_padding_probs(
        self,
        probs,
        spec_metadata,
        num_contexts: int,
        batch_size: int,
        rows_per_request: int,
        *,
        packed_verify: bool = False,
    ):
        """No padding-row probs fill while a batch-1 decode graph is captured, else the in-tree fill. On
        `_zero_padding_rows`'s exact condition and by its argument (i)-(ii): a captured batch-1 graph
        replays exactly one real request, whose slot is never `dummy_slot_row`, so the in-tree mask is all false on
        every replay and its in-place fill (the row-masked kernel or `masked_fill_`) writes nothing; it returns the
        same tensor. Skipping it returns that tensor with the same bits, without the mask's compare and row-repeat
        launches or the fill. Eager steps, padded graphs (2..8) and ragged verification keep the in-tree fill.
        """
        if self._skips_padding_rows(probs, spec_metadata, num_contexts, batch_size):
            tail_bookkeep_log_once(
                "padding probs",
                "padding-row probs fill skipped in captured batch-1 graphs",
            )
            return probs
        return super()._uniform_padding_probs(
            probs,
            spec_metadata,
            num_contexts,
            batch_size,
            rows_per_request,
            packed_verify=packed_verify,
        )

    def _skips_padding_rows(
        self, logits, spec_metadata, num_contexts: int, batch_size: int
    ) -> bool:
        """The padding-row skips' exact condition: tail bookkeeping on, one generation request and no context rows
        (num_gens == 1), no ragged verification, a non-fused sampling mode, no attention DP, contiguous 256-byte aligned
        logits and a capturing stream.
        """
        if not getattr(spec_metadata, "tail_bookkeep", False):
            return False
        if not logits.is_contiguous() or logits.data_ptr() % 256 != 0:
            return False
        if num_contexts != 0 or batch_size != 1 or getattr(spec_metadata, "is_ragged_verify", True):
            return False
        mode = getattr(spec_metadata, "advanced_sampling_mode", None)
        if mode is None or mode.is_fused:
            return False
        mapping = getattr(self, "mapping", None)
        if mapping is None or getattr(mapping, "enable_attention_dp", True):
            return False
        return torch.cuda.is_current_stream_capturing()


def build_dspark(
    shell, model_config: ModelConfig
) -> Tuple[ModelConfig, nn.Module, M3DSparkWorker, bool]:
    """The drafter config, the drafter and the worker of one-model standalone DSpark (mirrors
    `SpecDecOneEngineForCausalLM` for an external drafter).
    """
    spec = model_config.spec_config
    if not is_standalone_dspark(spec):
        raise ValueError("build_dspark serves the standalone DSpark drafter only")
    draft_config = ModelConfig.from_pretrained(
        spec.speculative_model, **external_drafter_config_kwargs(model_config, spec)
    )
    keep_drafter_kv_dtype(draft_config)
    draft_config.extra_attrs = model_config.extra_attrs
    use_separate = should_use_separate_draft_kv_cache(spec)
    draft = get_draft_model(model_config, draft_config, shell.lm_head, shell.model)
    # The drafter's backbone norms run plain, their checkpoint weights folded at load (`load_dspark_draft_weights`).
    _dspark_norms.build_backbone_norms_plain(draft)
    draft.logits_processor = shell.logits_processor
    worker = M3DSparkWorker(spec, model_config.mapping, use_separate_draft_kv_cache=use_separate)
    worker.set_draft_model(draft)
    shell.epilogue.append(draft)
    shell.epilogue.append(worker)
    logger.info(
        (
            "M3.1 target DSpark: "
            f"{type(worker).__name__}"
            " over "
            f"{type(draft).__name__}"
            ", K="
            f"{spec.max_draft_len}"
            ", separate draft KV cache="
            f"{use_separate}"
        )
    )
    return (draft_config, draft, worker, use_separate)


def load_dspark_draft_weights(shell, weights, weight_mapper=None) -> None:
    """The drafter's own checkpoint, then the target's embedding and head (mirrors
    `SpecDecOneEngineForCausalLM.load_draft_weights` for DSpark).

    The drafter borrows the target's embedding and head, and `M3EmbedTokens.weight` IS the target's table, so a
    drafter checkpoint that ships either would load into a module the target owns or be shadowed by it: refused.
    """
    borrowed = sorted(
        (k for k in weights.keys() if "embed_tokens." in k or k.split(".")[-2:-1] == ["lm_head"])
    )
    if borrowed:
        raise ValueError(
            f"the DSpark drafter checkpoint ships tensors this target lends it (embedding / head): {borrowed[:4]}"
        )
    shell.draft_model.load_weights(
        weights=_dspark_norms.fold_backbone_norm_weights(weights), weight_mapper=weight_mapper
    )
    shell.draft_model.load_weights_from_target_model(shell)
    if (
        shell.draft_model.lm_head is not shell.lm_head
        or shell.draft_model.draft_model_full.model.embed_tokens is not shell.model.embed_tokens
    ):
        raise RuntimeError("the DSpark drafter does not borrow this target's embedding and head")
    own = sorted(
        (n for n, _ in shell.named_parameters() if not n.startswith(("model.w.", "draft_model.")))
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


def draft_kv_override_applies(spec_config) -> bool:
    """The target's FP8 draft-KV override is an Eagle3 need; a DSpark drafter keeps its BF16 context pool."""
    return not is_standalone_dspark(spec_config)


__all__ = [
    "M3DSparkWorker",
    "M3EmbedTokens",
    "build_dspark",
    "draft_kv_override_applies",
    "is_standalone_dspark",
    "keep_drafter_kv_dtype",
    "load_dspark_draft_weights",
]


def _sharded_block_draw(
    worker, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
):
    """The DSpark worker's ancestral block override: this target's sharded draw (`M3DSparkWorker.sharded_block_draw`)
    or None (the stock draw).
    """
    if not isinstance(worker, M3DSparkWorker):
        return None
    return worker.sharded_block_draw(
        draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
    )
