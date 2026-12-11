# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP DSpark step tail of this target, installed on its own spec worker, drafter and heads.

Every item is an exact replacement of the lines it stands for (the same tokens, KV / draft-KV / state bytes and
next-step inputs), installed on this model's instances only:

* Heads. The target verify head and the drafter head run, in this order of preference: the node vocab-parallel head
  inside captured decode graphs (`lmhead_tp`), the fused fp32-output head for small steps (`fused_lmhead`), the
  stock head.
* TARGET_ARGMAX. In a captured decode-only graph of a greedy batch (no penalties, no logits edits, no guided decoder,
  no watermark, a uniform verify) the verify head returns the greedy tokens instead of fp32 logits: from the
  vocab-parallel head's shard-argmax keys, or the argmax of the replicated head's output. The head returns a
  zero-stride stub in place of the logits; the worker's sampler returns the tokens. The tokens equal
  torch.argmax(lm_head(x).float(), -1). Sampled batches keep the stock logits and the stock rejection sampling.
* DRAFT_ARGMAX. For greedy drafting with the vanilla Markov head the drafter head stays bf16 and the Markov chain and
  draft argmax run fused (`tail_kernels.chain_tokens`); the [B, K] draft tokens equal the stock chain's. Sampled
  drafting keeps the stock path.
* MARKOV_FUSED. The drafter's Markov chain, where the step still computes it, runs in two launches per position
  (`markov_fused`).
* VERIFY. The strict acceptance of a decode-only, uniform, greedy step (with the forced acceptance and, in a captured
  step, the draft-forward KV rewind amount and kv_lens increment) in one launch.
* POST. The post-draft KV rewind deferred into the next-input-tokens launch (captured step).
* REFRESH, ADVANCE, INPUTS, DRAFT_QKNR (with the paged K / V append), DRAFT_LEAN and DRAFT_MERGE through the DFlash
  worker's drafter-glue hooks.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tensorrt_llm.logger import logger

from ..limits import DepLimits
from . import drafter_mxfp8, fused_lmhead, markov_fused, qk_norm_rope
from . import tail_kernels as _tk
from .lmhead_tp import NodeVocabHead

_TAG = _tk.TAG
_BB = 256  # requests per step the one-CTA verify / post kernels take
_KB = 16  # K + 1 bound of the verify / post kernels

_NAN: Dict[int, torch.Tensor] = {}


def _stub(shape, dev) -> torch.Tensor:
    """A zero-stride fp32 view of `shape` over one NaN element of this device (no storage of its own)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    base = _NAN.get(idx)
    if base is None:
        base = torch.full((1,), float("nan"), dtype=torch.float32, device=dev)
        if not torch.cuda.is_current_stream_capturing():
            _NAN[idx] = base
    return base.expand(*shape)


def _is_stub(t, base: Optional[torch.Tensor]) -> bool:
    return (
        base is not None
        and isinstance(t, torch.Tensor)
        and t.data_ptr() == base.data_ptr()
        and all(s == 0 for s in t.stride())
    )


def _capturing_decode(attn_metadata) -> bool:
    return (
        attn_metadata is not None
        and bool(getattr(attn_metadata, "is_cuda_graph", False))
        and getattr(attn_metadata, "num_contexts", 1) == 0
        and torch.cuda.is_current_stream_capturing()
    )


def _watermark_active(spec_metadata) -> bool:
    return getattr(spec_metadata, "watermark_ready", False) is True


class SpecTail:
    """The installed tail of one model: its heads, its stashes, the wrappers' state."""

    def __init__(self, worker, draft_model, limits: DepLimits, rank: int):
        self.worker = worker
        self.draft_model = draft_model
        self.rank = rank
        self.head = NodeVocabHead(limits.lmhead_tp_max_rows, with_partials=True)
        # The (stub, tokens) the last head call handed out, read by the sampler or the draft-token selection.
        self.target_tokens = None
        self.draft_tokens = None
        # The spec metadata and drafter inputs of the forward in flight (the drafter head reads them).
        self.spec_metadata = None
        self.drafter_inputs = None
        # The fused KV rewind of the step's verify, read by the worker's kv_rewind hook.
        self.kv_stash = None
        self.post_stash = None
        # One bound method, so the worker's installed hook can be recognized by identity.
        self.kv_hook = self._kv_hook

    # ------------------------------------------------------------------------------------------------------------------
    # Heads
    # ------------------------------------------------------------------------------------------------------------------

    def _replicated(self, x: torch.Tensor, lm_head) -> torch.Tensor:
        """The replicated head as the stock head computes it, without the widening copy: the fused head's fp32 output
        where it serves the call, else lm_head(x) in bf16 (the stock head widens that; same values)."""
        out = fused_lmhead.logits(x, lm_head)
        return out if out is not None else lm_head(x)

    def head_logits(
        self, x: torch.Tensor, lm_head, attn_metadata, role: str
    ) -> Optional[torch.Tensor]:
        """fp32 logits from the vocab-parallel head or the fused head, or None (the stock head)."""
        out = self.head.logits(x, lm_head, attn_metadata, role)
        if out is None:
            out = fused_lmhead.logits(x, lm_head)
        if x.is_cuda and not torch.cuda.is_current_stream_capturing():
            _tk.warm_up(x.device)
        return out

    def _target_decline(self, x, logits_processor, spec_metadata) -> str:
        from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor
        from tensorrt_llm._torch.speculative.dspark import DSparkWorker

        worker = self.worker
        if type(worker) is not DSparkWorker:
            return f"worker {type(worker).__name__}"
        if type(logits_processor) is not LogitsProcessor:
            return f"logits processor {type(logits_processor).__name__}"
        if spec_metadata is None or not bool(getattr(spec_metadata, "is_all_greedy_sample", False)):
            return "non-greedy batch"
        if getattr(spec_metadata, "enable_penalty", False):
            return "occurrence penalties or logits edits"
        if getattr(spec_metadata, "is_ragged_verify", False):
            return "ragged verify"
        if _watermark_active(spec_metadata):
            return "watermark"
        if getattr(worker, "guided_decoder", None) is not None:
            return "guided decoder"
        k1 = int(worker.max_draft_len) + 1
        rows = int(x.shape[0])
        if rows % k1 or not 0 < rows // k1 <= _BB or k1 > _KB:
            return f"{rows} rows are not a uniform verify of at most {_BB} requests"
        return ""

    def target_logits(
        self,
        orig,
        hidden_states,
        lm_head,
        logits_processor,
        attn_metadata,
        spec_metadata,
        draft_model,
    ):
        """The worker's target_logits: TARGET_ARGMAX's stub, the vocab-parallel or fused head, or the stock call."""
        x = hidden_states
        self.target_tokens = None
        self.head.maybe_setup(lm_head, attn_metadata)
        if (
            _capturing_decode(attn_metadata)
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.is_cuda
        ):
            out = self._target_head(x, lm_head, logits_processor, attn_metadata, spec_metadata)
            if out is not None:
                return out
        from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

        if type(logits_processor) is LogitsProcessor and x.dim() == 2:
            out = self.head_logits(x, lm_head, attn_metadata, "target")
            if out is not None:
                return out
        return orig(
            hidden_states, lm_head, logits_processor, attn_metadata, spec_metadata, draft_model
        )

    def _target_head(self, x, lm_head, logits_processor, attn_metadata, spec_metadata):
        why = self._target_decline(x, logits_processor, spec_metadata)
        m = int(x.shape[0])
        s = self.head.eligible(x, lm_head, attn_metadata)
        if s is not None and self.head.partials is None:
            _tk.log_once(
                "nopart",
                "TARGET_ARGMAX: vocab-parallel head without key buffers; stock pull",
                warn=True,
            )
            return None
        if why:
            if s is None:
                _tk.log_once(("tgt_no", m, why), f"TARGET_ARGMAX rows={m}: stock head ({why})")
                return None
            # A vocab-parallel graph that keeps the fp32 logits still writes its keys (a peer may combine this step).
            _, logits = self.head.run_tokens(x, s, also_pull=True)
            _tk.log_once(
                ("tgt_pull", m, why), f"TARGET_ARGMAX rows={m}: vocab-parallel pull kept ({why})"
            )
            return logits
        if s is not None:
            tokens, _ = self.head.run_tokens(x, s)
            form = f"vocab-parallel shard argmax (group {s.group})"
        else:
            tokens = _tk.argmax_rows_bf16(self._replicated(x, lm_head))
            form = "replicated head + argmax"
        _tk.log_once(
            ("tgt", m), f"TARGET_ARGMAX taken rows={m}: {form}, verify tokens without fp32 logits"
        )
        stub = _stub((m, int(lm_head.weight.shape[0])), x.device)
        self.target_tokens = (stub, tokens)
        return stub

    def sample_tokens(self, orig, logits, spec_metadata, num_contexts, batch_size):
        """The worker's _sample_tokens_for_batch: TARGET_ARGMAX's tokens for its stub, else the stock sampler."""
        held = self.target_tokens
        if held is not None and _is_stub(logits, held[0]):
            if not spec_metadata.is_all_greedy_sample:
                raise RuntimeError(
                    f"{_TAG} TARGET_ARGMAX: greedy verify tokens reached a sampled batch"
                )
            return held[1]
        return orig(logits, spec_metadata, num_contexts, batch_size)

    # ------------------------------------------------------------------------------------------------------------------
    # The drafter head
    # ------------------------------------------------------------------------------------------------------------------

    def _draft_decline(self, draft_model, spec_metadata) -> str:
        from tensorrt_llm._torch.speculative.dspark import DSparkWorker

        worker = self.worker
        if type(worker) is not DSparkWorker:
            return f"worker {type(worker).__name__}"
        if spec_metadata is None or getattr(spec_metadata, "wants_advanced_draft_sampling", True):
            return "sampled drafting"
        if not getattr(draft_model, "has_markov_head", False):
            return "no Markov head"
        if (
            getattr(draft_model, "markov_w1", None) is None
            or getattr(draft_model, "markov_w2", None) is None
        ):
            return "no Markov weights"
        if getattr(worker, "_d2t", None) is not None:
            return "d2t vocab map"
        if getattr(draft_model, "lilicorr", None) is not None or getattr(
            draft_model, "has_candidate_selector", False
        ):
            return "DFlash 2 selector"
        if getattr(worker, "guided_decoder", None) is not None:
            return "guided decoder"
        if getattr(draft_model, "logit_multiplier", 1.0) != 1.0 or getattr(
            draft_model, "logit_softcap", None
        ):
            return "drafter logit transform"
        return ""

    def draft_logits(self, x: torch.Tensor, lm_head, attn_metadata) -> Optional[torch.Tensor]:
        """The drafter head call: DRAFT_ARGMAX's stub, the vocab-parallel or fused head's logits, or None (stock)."""
        self.draft_tokens = None
        self.head.maybe_setup(lm_head, attn_metadata)
        out = self._draft_head_and_chain(x, lm_head, attn_metadata)
        if out is not None:
            return out
        return self.head_logits(x, lm_head, attn_metadata, "drafter")

    def _draft_head_and_chain(self, hidden, lm_head, attn_metadata) -> Optional[torch.Tensor]:
        draft_model = self.draft_model
        spec_metadata = self.spec_metadata
        why = self._draft_decline(draft_model, spec_metadata)
        if why:
            _tk.log_once(("drf_no", why), f"DRAFT_ARGMAX: stock drafter head + chain ({why})")
            return None
        inputs = self.drafter_inputs
        first_prev = None if not isinstance(inputs, dict) else inputs.get("first_prev_tokens")
        k = int(self.worker.max_draft_len)
        if (
            first_prev is None
            or hidden.dim() != 2
            or hidden.dtype != torch.bfloat16
            or k <= 0
            or hidden.shape[0] % k
            or hidden.shape[0] // k != first_prev.numel()
            or lm_head is not draft_model.lm_head
        ):
            return None
        num_gens = int(hidden.shape[0]) // k
        V = int(lm_head.weight.shape[0])
        if V != int(draft_model.markov_w2.shape[0]):
            return None
        m = int(hidden.shape[0])
        s = self.head.eligible(hidden, lm_head, attn_metadata)
        if s is not None:
            base = self.head.run_bf16(hidden, s)
            form = f"vocab-parallel bf16 pull (group {s.group})"
        else:
            _tk.warm_up(hidden.device)
            base = self._replicated(hidden, lm_head)
            form = "replicated head"
        tokens = _tk.chain_tokens(
            base.view(num_gens, k, V), first_prev, draft_model.markov_w1, draft_model.markov_w2
        )
        capturing = torch.cuda.is_current_stream_capturing()
        _tk.log_once(
            ("drf", m, capturing),
            f"DRAFT_ARGMAX taken rows={m} ({num_gens} x {k}): {form}, fused Markov chain argmax "
            f"({'graph' if capturing else 'eager'})",
        )
        stub = _stub((m, V), hidden.device)
        self.draft_tokens = (stub, tokens)
        return stub

    def sample_block_draft_tokens(self, orig, draft_model, gen_logits, *args, **kwargs):
        """The worker's _sample_block_draft_tokens: DRAFT_ARGMAX's tokens for its stub, else the stock selection."""
        held, self.draft_tokens = self.draft_tokens, None
        if held is not None and _is_stub(gen_logits, held[0]):
            return held[1], int(gen_logits.shape[-1])
        return orig(draft_model, gen_logits, *args, **kwargs)

    # ------------------------------------------------------------------------------------------------------------------
    # VERIFY / POST
    # ------------------------------------------------------------------------------------------------------------------

    def _force_args(self, spec_metadata, K: int):
        """(mode, base_total, max_total, frac) as the worker's forced acceptance decides them."""
        f = float(getattr(self.worker, "force_num_accepted_tokens", 0.0) or 0.0)
        if f == 0.0:
            return 0, 0, 0, 0.0
        if (
            spec_metadata is not None
            and spec_metadata.is_cuda_graph
            and not torch.cuda.is_current_stream_capturing()
        ):
            return 0, 0, 0, 0.0  # CUDA-graph warmup: no override
        int_part = int(f)
        frac_part = f - int_part
        max_total = K + 1
        base_total = min(int_part + 1, max_total)
        if frac_part > 0.0 and base_total < max_total:
            return 2, base_total, max_total, float(frac_part)
        return 1, base_total, max_total, 0.0

    def sample_and_accept(self, orig, logits, attn_metadata, spec_metadata):
        """The worker's sample_and_accept_draft_tokens: the one-launch verify, or the stock acceptance."""
        out = self._verify_step(logits, attn_metadata, spec_metadata)
        if out is not None:
            return out
        self.kv_stash = None
        held = self.target_tokens
        if held is not None and _is_stub(logits, held[0]):
            raise RuntimeError(
                f"{_TAG} TARGET_ARGMAX: verify tokens reached a step the one-launch verify declines"
            )
        return orig(logits, attn_metadata, spec_metadata)

    def _verify_step(self, logits, attn_metadata, spec_metadata):
        worker = self.worker
        n = int(attn_metadata.num_seqs)
        if attn_metadata.num_contexts != 0 or not 0 < n <= _BB:
            return None
        if spec_metadata.is_ragged_verify or getattr(spec_metadata, "enable_penalty", False):
            return None
        if not spec_metadata.is_all_greedy_sample or _watermark_active(spec_metadata):
            return None
        draft = worker._reshape_draft_tokens_for_accept(spec_metadata, n, logits.device)
        if (
            draft.dim() != 2
            or draft.shape[0] != n
            or draft.shape[1] + 1 > _KB
            or draft.stride(1) != 1
        ):
            return None
        K = int(draft.shape[1])
        lg = worker._reshape_logits_for_accept(logits, 0, n, spec_metadata)
        if lg.dim() == 1:
            lg = lg.unsqueeze(0)
        target = worker._sample_tokens_for_batch(lg, spec_metadata, 0, n)
        if target.dim() != 1 or target.numel() != n * (K + 1) or not target.is_contiguous():
            target = target.reshape(-1).contiguous()
        mode, base_total, max_total, frac = self._force_args(spec_metadata, K)
        pool = counter = None
        if mode == 2:
            worker._ensure_force_accept_rng_state(target.device)
            pool, counter = worker._force_accept_rng_pool, worker._force_accept_rng_counter
        kv = getattr(attn_metadata, "kv_lens_cuda", None)
        capturing = torch.cuda.is_current_stream_capturing()
        fuse_kv = (
            capturing
            and getattr(worker, "_fused_kv_rewind", None) is self.kv_hook
            and isinstance(kv, torch.Tensor)
            and kv.dtype == torch.int32
            and kv.dim() == 1
            and kv.is_contiguous()
            and kv.numel() >= n
        )
        accepted, nacc, amount = _tk.verify_accept(
            target,
            draft,
            n,
            K,
            mode,
            base_total,
            max_total,
            frac,
            pool,
            counter,
            kv if fuse_kv else None,
        )
        self.kv_stash = (nacc, kv, amount, n) if fuse_kv else None
        _tk.log_once(
            ("verify", capturing, mode, fuse_kv),
            f"VERIFY taken ({'graph' if capturing else 'eager'}, force mode {mode}"
            f"{', KV rewind fused' if fuse_kv else ''}): strict accept in one launch",
        )
        return accepted, nacc

    def _kv_hook(self, num_accepted, kv_lens, nc, bs):
        """The worker's fused KV rewind: the amount VERIFY already computed in its launch, or None (stock lines)."""
        st, self.kv_stash = self.kv_stash, None
        if st is None:
            return None
        if st[0] is num_accepted and st[1] is kv_lens and nc == 0 and bs == st[3]:
            return st[2]
        raise RuntimeError(
            f"{_TAG} VERIFY: the fused KV rewind of this step does not match its bookkeeping"
        )

    def apply_kv_rewind(self, orig, attn_metadata, spec_metadata):
        """The worker's _apply_kv_rewind_after_draft: deferred into the next-input-tokens launch in a captured
        decode-only step, else the stock lines."""
        worker = self.worker
        self.post_stash = None
        if torch.cuda.is_current_stream_capturing():
            amount = getattr(worker, "_kv_rewind_amount", None)
            kv = getattr(attn_metadata, "kv_lens_cuda", None)
            nc, bs = getattr(worker, "_kv_rewind_nc", None), getattr(worker, "_kv_rewind_bs", None)
            if (
                isinstance(amount, torch.Tensor)
                and isinstance(kv, torch.Tensor)
                and nc == 0
                and bs is not None
                and amount.dtype == torch.int32
                and amount.dim() == 1
                and amount.numel() == bs
                and amount.is_contiguous()
                and kv.dtype == torch.int32
                and kv.dim() == 1
                and kv.is_contiguous()
                and kv.numel() >= bs
                and 0 < bs <= _BB
            ):
                worker._kv_rewind_pending = False
                self.post_stash = (kv, amount, bs)
                return None
        return orig(attn_metadata, spec_metadata)

    def prepare_next_new_tokens(
        self,
        orig,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        """The worker's _prepare_next_new_tokens (with a deferred rewind) in one launch, else the stock lines."""
        st, self.post_stash = self.post_stash, None
        ok = (
            0 < batch_size <= _BB
            and accepted_tokens.dim() == 2
            and accepted_tokens.dtype == torch.int32
            and accepted_tokens.stride(1) == 1
            and next_draft_tokens.dim() == 2
            and next_draft_tokens.dtype == torch.int32
            and next_draft_tokens.stride(1) == 1
            and next_draft_tokens.shape[0] == batch_size
            and next_draft_tokens.shape[1] + 1 <= _KB
            and num_accepted_tokens.dtype == torch.int32
            and num_accepted_tokens.is_contiguous()
            and num_accepted_tokens.numel() >= batch_size
            and batch_indices_cuda.dtype == torch.int32
            and batch_indices_cuda.is_contiguous()
            and batch_indices_cuda.numel() >= batch_size
        )
        if st is not None and (not ok or st[2] != batch_size):
            kv, amount, bs = st  # the deferred rewind, applied as the stock lines would
            kv[0:bs] -= amount
            kv[0:bs].clamp_(min=0)
            st = None
        if not ok:
            return orig(
                accepted_tokens,
                next_draft_tokens,
                batch_indices_cuda,
                batch_size,
                num_accepted_tokens,
            )
        out = _tk.post_tokens(
            accepted_tokens,
            num_accepted_tokens,
            batch_indices_cuda,
            next_draft_tokens,
            batch_size,
            st[0] if st else None,
            st[1] if st else None,
        )
        capturing = torch.cuda.is_current_stream_capturing()
        _tk.log_once(
            ("post", capturing, st is not None),
            f"POST taken ({'graph' if capturing else 'eager'}{', KV rewind folded' if st else ''}): "
            "next input tokens in one launch",
        )
        return out

    # ------------------------------------------------------------------------------------------------------------------
    # The forward's context for the drafter head
    # ------------------------------------------------------------------------------------------------------------------

    def forward_impl(self, orig, *args, **kwargs):
        from tensorrt_llm._torch.speculative.interface import SpecMetadata

        spec_metadata = kwargs.get("spec_metadata")
        if spec_metadata is None:
            spec_metadata = next((a for a in args if isinstance(a, SpecMetadata)), None)
        self.spec_metadata, self.drafter_inputs = spec_metadata, None
        try:
            return orig(*args, **kwargs)
        finally:
            self.spec_metadata = self.drafter_inputs = None
            self.target_tokens = self.draft_tokens = None

    def prepare_drafter_inputs(self, orig, *args, **kwargs):
        out = orig(*args, **kwargs)
        self.drafter_inputs = out
        return out


def _bind(obj, name: str, fn) -> None:
    """Set `obj.name` (on the instance) to `fn` called with the class's own bound method first."""
    orig = getattr(obj, name)

    def call(*args, **kwargs):
        return fn(orig, *args, **kwargs)

    call.__doc__ = getattr(fn, "__doc__", None)
    setattr(obj, name, call)


def _draft_processor_class():
    from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

    class DraftHeadProcessor(LogitsProcessor):
        """The drafter's logits processor: the tail's drafter head for the block logits, the stock one otherwise."""

        def __init__(self, tail: SpecTail):
            super().__init__()
            self._tail = [tail]  # a list, so the tail is not registered as a submodule

        def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False, *,
                    keep_lm_head_dtype=False):  # fmt: skip
            if return_context_logits and not keep_lm_head_dtype and hidden_states.dim() == 2:
                out = self._tail[0].draft_logits(hidden_states, lm_head, attn_metadata)
                if out is not None:
                    return out
            return super().forward(
                hidden_states,
                lm_head,
                attn_metadata,
                return_context_logits,
                keep_lm_head_dtype=keep_lm_head_dtype,
            )

    return DraftHeadProcessor


def _hook(worker, name: str, *args) -> str:
    """Call the worker hook `name`; 'on', or 'off' when it declines."""
    out = getattr(worker, name)(*args)
    return "on" if out is None or out else "off"


def _arm_merge() -> str:
    """The DFlash windowed later-key merge in one launch, verified per shape against the compiled merge."""
    from tensorrt_llm._torch.speculative import dflash_later_key_merge

    return (
        "armed"
        if dflash_later_key_merge.arm_fused_merge(group_multiple=16, pdl=False)
        else "declined"
    )


def _install_markov(draft_model) -> str:
    """MARKOV_FUSED on this drafter's full-vocab greedy chain; the stock chain for a vocab shard."""
    orig = getattr(draft_model, "apply_markov_chain_logits", None)
    if orig is None or not getattr(draft_model, "has_markov_head", False):
        return "not installed (no Markov head)"

    def apply_markov_chain_logits(base_logits, first_prev_tokens, tp_exchange=None):
        if (
            tp_exchange is None
            and base_logits.dim() == 3
            and base_logits.stride(-1) == 1
            and base_logits.dtype in (torch.float32, torch.bfloat16)
            and base_logits.shape[-1] == draft_model.markov_w2.shape[0]
        ):
            _tk.log_once(("markov", tuple(base_logits.shape)),
                         f"MARKOV_FUSED taken (B, K, V) = {tuple(base_logits.shape)}")  # fmt: skip
            return markov_fused.fused_markov_chain_logits(
                base_logits, first_prev_tokens, draft_model.markov_w1, draft_model.markov_w2
            )
        return orig(base_logits, first_prev_tokens, tp_exchange)

    draft_model.apply_markov_chain_logits = apply_markov_chain_logits
    return "on"


def install(model, limits: DepLimits) -> Dict[str, str]:
    """Install the tail on `model`'s spec worker, drafter and heads; the engagement of each item."""
    from tensorrt_llm._torch.speculative.dspark import DSparkWorker

    worker = getattr(model, "spec_worker", None)
    draft_model = getattr(model, "draft_model", None)
    mapping = model.model_config.mapping
    if type(worker) is not DSparkWorker or draft_model is None:
        why = f"spec worker {type(worker).__name__}, drafter {type(draft_model).__name__}"
        logger.warning(
            f"{_TAG} not installed: {why} (needs the standalone DSpark worker and drafter)"
        )
        return {"tail": f"not installed ({why})"}
    out: Dict[str, str] = {}
    _, out["DRAFTER_MXFP8"] = drafter_mxfp8.install(
        draft_model, bool(mapping.enable_attention_dp), mapping.rank
    )
    tail = SpecTail(worker, draft_model, limits, mapping.rank)
    model._m31_sm103_dep_spec_tail = tail
    _bind(worker, "target_logits", tail.target_logits)
    _bind(worker, "_sample_tokens_for_batch", tail.sample_tokens)
    _bind(worker, "_sample_block_draft_tokens", tail.sample_block_draft_tokens)
    _bind(worker, "sample_and_accept_draft_tokens", tail.sample_and_accept)
    _bind(worker, "_apply_kv_rewind_after_draft", tail.apply_kv_rewind)
    _bind(worker, "_prepare_next_new_tokens", tail.prepare_next_new_tokens)
    _bind(worker, "_forward_impl", tail.forward_impl)
    _bind(worker, "prepare_1st_drafter_inputs", tail.prepare_drafter_inputs)
    if (
        getattr(draft_model, "logit_multiplier", 1.0) == 1.0
        and getattr(draft_model, "logit_softcap", None) is None
    ):
        draft_model.logits_processor = _draft_processor_class()(tail)
        out["DRAFT_HEAD"] = "on (vocab-parallel / fused head, DRAFT_ARGMAX)"
    else:
        out["DRAFT_HEAD"] = "not installed (drafter logit transform)"
    out["TARGET_HEAD"] = (
        f"on (vocab-parallel head over {limits.lmhead_tp_max_rows} rows per rank, fused head, TARGET_ARGMAX)"
    )
    out["MARKOV_FUSED"] = _install_markov(draft_model)
    out["VERIFY_KV_REWIND"] = _hook(worker, "enable_fused_kv_rewind", tail.kv_hook)
    out["REFRESH"] = _hook(worker, "enable_fused_block_refresh", _tk.refresh_tables)
    out["ADVANCE"] = _hook(worker, "enable_fused_ctx_advance", _tk.advance_ctx)
    out["INPUTS"] = _hook(worker, "enable_fused_drafter_inputs", _tk.drafter_inputs)
    out["DRAFT_LEAN"] = _hook(worker, "enable_lean_glue", draft_model, True)
    out["DRAFT_QKNR"] = _hook(worker, "enable_fused_qk_norm_rope", draft_model, _qknr)
    out["DRAFT_QKNR_APPEND"] = _hook(
        worker, "enable_fused_qk_norm_rope_append", draft_model, _qknr_append
    )
    out["DRAFT_MERGE"] = _arm_merge()
    logger.info(f"{_TAG} rank {mapping.rank}: " + "; ".join(f"{k} {v}" for k, v in out.items()))
    return out


def _qknr(qkv, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox):
    out = qk_norm_rope.qk_norm_rope(
        qkv, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox
    )
    if out is not None:
        _tk.log_once(
            ("qknr", torch.cuda.is_current_stream_capturing()),
            f"DRAFT_QKNR taken: q / k RMSNorm + RoPE in one launch (rows {qkv.shape[0]})",
        )
    return out


def _qknr_append(qkv, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox, paged_kv_cache,
                 append_batch_indices, append_positions, kv_indices, kv_indptr):  # fmt: skip
    out = qk_norm_rope.qk_norm_rope_append(
        qkv, q_size, kv_size, head_dim, q_norm, k_norm, positions, cos_sin_cache, is_neox, paged_kv_cache,
        append_batch_indices, append_positions, kv_indices, kv_indptr,
    )  # fmt: skip
    if out is not None:
        _tk.log_once(
            ("qknr_app", torch.cuda.is_current_stream_capturing()),
            f"DRAFT_QKNR taken: q / k RMSNorm + RoPE + K / V append in one launch (rows {qkv.shape[0]})",
        )
    return out
