# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The head, sampler and rejection-sampling tail of a DEP rank (the attention-DP T path).

Under attention DP every rank holds the whole LM head (``lm_head.tp_size == 1``) and runs
the head, the verify sampler, the drafter's head and its sampled walk on its own requests.
The built-in tail then runs the drafter head over the full vocabulary with ``torch.topk``
on its FP32 transformed logits and samples each draft position with a separate launch
chain, and the target head widens the BF16 logits to FP32 before the soft cap. The TEP
target's head paths refuse attention DP: they are written for vocabulary shards spread
over a tensor-parallel group. This module puts the TEP target's kernels on a world-1 head
instead, and installs nothing a TEP rank runs:

* ``split_sampler``: the TEP target's split sampler (``kernels/split_sampler/target_head``)
  with no gather. The processor leaves the BF16 row pending; a non-greedy batch in the
  fused sampling mode samples it with ``head_sampler.split_sample``, any other consumer
  (rejection sampling, penalties, greedy) first materializes the built-in FP32 capped
  logits with the built-in one-pass soft cap. ``wide_split_sampler``'s width is set too:
  a DEP rank's decode steps have ``8 n`` rows, above the split sampler's 128-row default
  from 17 requests.
* ``draft_head``: the drafter's top-k candidates from the BF16 full-vocabulary logits on
  ``VIRTUAL_WORLD`` virtual vocabulary shards: one ``draft_shard_topk`` launch over the
  ``[rows * VIRTUAL_WORLD, shard]`` view of the logits, the keys reordered into the
  all-gather layout, and ``draft_topk_merge`` at ``VIRTUAL_WORLD`` ranks, then the
  built-in projection and einsum and ``draft_path_walk``. No collective. The candidates
  are ``torch.topk``'s over the drafter's transformed FP32 logits, bit for bit (checked at
  install on the TEP target's tie-order probes); the drafter's logit transform is applied
  after the top-k through the TEP target's deferring transform and tables.
* ``draft_head_sampled``: rejection-sampled drafts (a non-greedy batch) take the same
  lattice and ``draft_path_sample``, the built-in sampled walk in one launch, bit for bit;
  its draft distributions go to the compact records (``TRTLLM_RS_COMPACT_DRAFT_PROBS``) or
  the dense rows, as the built-in method writes them.

Rejection sampling stays the engine's (``SpecWorkerBase._accept_draft_tokens``). The TEP
target's fused rejection sampler serves one-request steps of 8 rows on the interleaved
head of a TP8 group only; a DEP rank has no such head. The forced-acceptance policy
(``rs_common``) switches rejection sampling off only on the deployment that fused sampler
is built for, keyed there on ``mapping.tp_size``; a DEP8 mapping also has ``tp_size`` 8, so
this module keys it on the attention tensor-parallel size instead (``attention_tp``): 1 on
every DEP rank, so the engine's rejection sampling runs and a forced acceptance count
applies after it, as on a TEP1 or TEP4 rank.

Selected by ``MUSESPARK_OPEN_DEP_T_PATH`` (``KNOB``): a comma-separated subset of ``PARTS``,
or ``all``; unset or empty installs nothing. The selection is agreed over the attention-DP
ranks at install, and every install is collective over them (the head sampler library
load, the refusals), so ranks that select different parts refuse on every rank. The knob
must be set on every rank or on none, as a launcher's environment is: a rank with it unset
makes no collective call, and its peers would wait for it.

``install`` is the one entry: the shell calls it once the drafter has loaded
(``load_draft_weights``) and again from its post-load hook (load paths that never load the
drafter); a second call changes nothing. It first installs the drafter block decode parts
``drafter.KNOB`` selects (``drafter.install``), which act on the drafter's own modules.
"""

from __future__ import annotations

import contextlib
import os
import weakref
from importlib import import_module
from types import ModuleType
from typing import Callable, Mapping, Optional, Tuple

import torch

from . import _tep

#: The environment variable that selects the T-path parts of this target.
KNOB = "MUSESPARK_OPEN_DEP_T_PATH"

#: The parts ``KNOB`` selects, in install order.
PARTS: Tuple[str, ...] = ("draft_head", "draft_head_sampled", "split_sampler")

#: Parts each part builds on.
REQUIRES: Mapping[str, Tuple[str, ...]] = {
    "draft_head": (),
    "draft_head_sampled": ("draft_head",),
    "split_sampler": (),
}

#: Virtual vocabulary shards of the world-1 draft head: the TEP4 shard (202048 / 4 = 50512
#: columns), the smallest count whose shard fits the keys' 16-bit column field.
VIRTUAL_WORLD = 4

#: The log tag of this module.
TAG = "[musespark_open dep] t_path:"

#: The TEP target modules this module reads (relative to ``_tep.TEP_PACKAGE``), and what for.
TEP_MODULES: Mapping[str, str] = {
    "kernels.split_sampler.target_head": "the split sampler's head, processor and worker class",
    "kernels.draft_head.head": "the draft head's worker class, deferring transform and probes",
    "kernels.draft_head.logit_transform": "the drafter logit transform's tables",
    "kernels.rs_sampler.rs_common": "the forced-acceptance policy",
    "dispatch": "the agreement over the attention-DP ranks",
}


def tep(name: str) -> ModuleType:
    """The TEP target's module ``name`` (a key of ``TEP_MODULES``), imported on first use.

    Raises:
        KeyError: for a module this target does not declare it reads.
    """
    if name not in TEP_MODULES:
        raise KeyError(f"{TAG} the dep target does not read the TEP module {name!r}")
    return import_module(f"{_tep.TEP_PACKAGE}.{name}")


# ---- selection ---------------------------------------------------------------------------


def selected_parts(environ: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The parts ``KNOB`` selects, in ``PARTS`` order; () when it is unset or empty.

    Raises:
        ValueError: an unknown part, or a part without the part it builds on.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(KNOB, "").strip().lower()
    if not raw:
        return ()
    if raw == "all":
        return PARTS
    names = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(names) - set(PARTS))
    if unknown:
        raise ValueError(f"{TAG} {KNOB}={raw!r}: unknown parts {unknown}; expected {list(PARTS)}")
    chosen = frozenset(names)
    for name in chosen:
        missing = [need for need in REQUIRES[name] if need not in chosen]
        if missing:
            raise ValueError(f"{TAG} {KNOB}={raw!r}: {name} needs {missing}")
    return tuple(name for name in PARTS if name in chosen)


# ---- the forced-acceptance policy, keyed on the attention TP size --------------------------


def attention_tp(mapping) -> int:
    """The tensor-parallel size of attention: 1 on an attention-DP rank, else ``tp_size``."""
    if getattr(mapping, "enable_attention_dp", False):
        return 1
    return int(getattr(mapping, "tp_size", 1) or 1)


def forced_policy_applies(sm: int, mapping, snapshot: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the forced-acceptance policy switches rejection sampling off on this deployment.

    ``rs_common.policy_applies`` at the attention TP size: True only for sm107 TEP8 with the
    ``rejection_sampler`` lever not off; False on every DEP rank, whose ``tp_size`` (4, 8, 16)
    is the attention-DP size, not a head the fused sampler shards over.
    """
    return bool(
        tep("kernels.rs_sampler.rs_common").policy_applies(sm, attention_tp(mapping), snapshot)
    )


def apply_forced_policy_to_spec_config(spec_config, sm: int, mapping):
    """``rs_common.apply_forced_policy_to_spec_config`` at the attention TP size.

    For the model loader's route to call on a DEP mapping in place of the TEP route's
    ``mapping.tp_size`` call; on every DEP rank it switches nothing.
    """
    rs_common = tep("kernels.rs_sampler.rs_common")
    return rs_common.apply_forced_policy_to_spec_config(spec_config, sm, attention_tp(mapping))


def rejection_route(sm: int, mapping, forced: bool, wanted: bool) -> str:
    """Which rejection sampling a verify of this deployment runs, by name.

    ``"off"`` when the speculative config does not ask for it (``wanted``), ``"inert"`` when a
    forced acceptance count (``forced``) switches it off on a deployment the policy applies to
    (``forced_policy_applies``), else ``"engine"``: the engine's rejection sampling, with a
    forced count applied after it.
    """
    if not wanted:
        return "off"
    if forced and forced_policy_applies(sm, mapping):
        return "inert"
    return "engine"


def forced_state_reason(sm: int, mapping) -> Optional[str]:
    """Why this process's forced-acceptance state contradicts the attention-TP policy, or None.

    A process in which some call switched rejection sampling off (``rs_common.FORCED_INERT``)
    on a deployment the attention-TP policy does not apply to was keyed on ``mapping.tp_size``.
    """
    rs_common = tep("kernels.rs_sampler.rs_common")
    if rs_common.FORCED_INERT is not None and not forced_policy_applies(sm, mapping):
        return (
            "rejection sampling was switched off under forced acceptance by a policy keyed on "
            f"tp_size {getattr(mapping, 'tp_size', None)}; the attention TP size is "
            f"{attention_tp(mapping)}"
        )
    return None


# ---- split sampler (target head at world 1) ------------------------------------------------


def split_sampler_reason(llm, mapping) -> Optional[str]:
    """Why the world-1 split sampler cannot install on ``llm``, or None.

    ``target_head.unsupported_reason``'s checks for a head without a gather, with attention
    DP required instead of refused and the LM head on one rank.
    """
    from tensorrt_llm._torch.models.modeling_musespark_open import MuseSparkOpenLogitsProcessor
    from tensorrt_llm._torch.modules.linear import Linear

    head = tep("kernels.split_sampler.target_head")
    hs = head._hs
    if not getattr(mapping, "enable_attention_dp", False):
        return "no attention data parallelism"
    processor = getattr(llm, "logits_processor", None)
    if type(processor) is not MuseSparkOpenLogitsProcessor:
        return f"the target logits processor is {type(processor).__name__}"
    reason = head.worker_unsupported_reason(getattr(llm, "spec_worker", None))
    if reason is not None:
        return reason
    if getattr(getattr(llm, "draft_model", None), "logits_processor", None) is processor:
        return "the drafter shares the target logits processor"
    lm_head = getattr(llm, "lm_head", None)
    if not isinstance(lm_head, Linear) or not _unsharded_mode(lm_head):
        return "the LM head is not an unsplit or column-parallel Linear"
    if int(lm_head.tp_size) != 1:
        return f"the LM head is on TP{lm_head.tp_size}, not on one rank"
    if lm_head.bias is not None or lm_head.weight.dtype != torch.bfloat16:
        return "the LM head is not an unbiased BF16 projection"
    vocab = int(lm_head.weight.shape[0])
    if vocab % 4 or vocab // 4 > hs.WALK_VECTORS * hs.VIRTUAL_THREADS:
        return f"a vocabulary of {vocab} does not fit the split sampler"
    return None


def install_split_sampler(llm, mapping):
    """The world-1 split sampler on ``llm``'s processor and DFlash worker; returns the head.

    Idempotent. Collective over the attention-DP ranks (the refusal's agreement and the
    head sampler library load). Call after the draft head (the head re-classes the worker
    as a class derived from its current one).

    Raises:
        ValueError: the head cannot install on some rank (every rank alike).
    """
    head = tep("kernels.split_sampler.target_head")
    agreement = tep("dispatch")
    if head.installed(llm):
        return llm.logits_processor._split_head
    reason = agreement.agreed_refusal(mapping, split_sampler_reason(llm, mapping))
    if reason is not None:
        raise ValueError(f"{TAG} split_sampler cannot run here: {reason}")
    processor, worker, lm_head = llm.logits_processor, llm.spec_worker, llm.lm_head
    state = head.TargetHead(processor, lm_head, worker, mapping, False)
    processor.__class__ = head.SplitSamplerLogitsProcessor
    processor._split_head = state
    composed = head.attach_worker(worker, state)
    head.widen(llm)
    from tensorrt_llm.logger import logger

    logger.info(
        f"{TAG} split_sampler: the target head's BF16 row sampled by the split sampler at world 1 "
        f"(no gather, decode steps up to {state.max_rows} rows; library {state.library}); "
        f"worker class {composed.__name__}"
    )
    return state


# ---- draft head on virtual vocabulary shards -----------------------------------------------

# ---- dep_mk_glue begin ----
#: The draft head's shard top-k when the megakernel glue region serves it (``mk_glue.py``:
#: the same int32 keys from one exact threshold-select kernel), else None (the TEP op).
GLUE_SHARD_TOPK = None
# ---- dep_mk_glue end ----


def virtual_shard_keys(flat: torch.Tensor, world: int, top_k: int, shard_topk, canon: dict):
    """The draft keys of ``world`` vocabulary shards of ``flat`` in the all-gather layout.

    ``flat`` is ``[M, world * shard]`` BF16, unit column stride, contiguous rows. One
    ``shard_topk`` call on the ``[M * world, shard]`` view gives row ``m * world + r`` the
    keys of shard ``r`` of row ``m``; the all-gather layout ``draft_topk_merge`` reads is
    shard-major (row ``r * M + m``), so the keys are reordered once. Returns
    ``[world * M, keys]`` int32.
    """
    rows, vocab = flat.shape
    if vocab % world:
        raise ValueError(f"{TAG} a vocabulary of {vocab} does not split into {world} shards")
    shard = vocab // world
    head = tep("kernels.draft_head.head")
    keys = shard_topk(flat.reshape(rows * world, shard), top_k, head.CHUNK, head.NUM_WARPS, **canon)
    return keys.view(rows, world, -1).transpose(0, 1).reshape(world * rows, -1)


def virtual_shard_lattice(
    logits: torch.Tensor,
    block_hidden_states: torch.Tensor,
    anchor_tokens: torch.Tensor,
    selector,
    world: int,
    *,
    transform,
    shard_topk=None,
    topk_merge=None,
):
    """The DFlash 2 selector's lattice ``(edges, unary, ids)`` from ``[B, K, vocab]`` BF16 logits.

    ``head.selector_lattice`` on ``world`` virtual shards of one rank's full-vocabulary
    logits: no exchange, the keys of every shard come from this rank
    (``virtual_shard_keys``). ``transform`` is the drafter's logit transform when the logits
    are untransformed (keys canonical, unary values from its table), else None.
    ``shard_topk`` / ``topk_merge`` stand in for the TEP ops (tests pass their references).
    """
    head = tep("kernels.draft_head.head")
    if shard_topk is None:
        shard_topk = GLUE_SHARD_TOPK or head.draft_shard_topk  # dep_mk_glue
    topk_merge = head.draft_topk_merge if topk_merge is None else topk_merge
    requests, positions, vocab = logits.shape
    flat = logits.reshape(requests * positions, vocab)
    keys = virtual_shard_keys(flat, world, selector.top_k, shard_topk, head.canon_kwargs(transform))
    gate = selector.hidden_projection(
        block_hidden_states.to(selector.hidden_projection.weight.dtype)
    )
    ids, unary, predecessors, successors = topk_merge(
        keys,
        vocab // world,
        requests,
        positions,
        anchor_tokens.reshape(-1),
        gate,
        selector.predecessor_codebook,
        selector.successor_codebook,
        selector.top_k,
        world,
        **head.values_kwargs(transform),
    )
    # dflash2_score_edges' einsum on tensors of its shapes and strides: the same kernel.
    edges = torch.einsum("blpr,blcr->blpc", predecessors, successors)
    return edges, unary, ids


def _unsharded_mode(lm_head) -> bool:
    """Whether ``lm_head``'s tensor-parallel mode is one a head on one rank has."""
    from tensorrt_llm._torch.modules.linear import TensorParallelMode

    mode = getattr(lm_head, "tp_mode", None)
    return mode is None or mode == TensorParallelMode.COLUMN


def world1_head(lm_head) -> bool:
    """Whether ``lm_head`` is an unsharded unbiased BF16 Linear (an attention-DP rank's head).

    Under attention DP the model builds its LM head without a mapping: no tensor-parallel
    mode, a group of one. A column-parallel head over a group of one is the same head.
    """
    return (
        _unsharded_mode(lm_head)
        and int(getattr(lm_head, "tp_size", 0) or 0) == 1
        and getattr(lm_head, "padding_size", 0) == 0
        and getattr(lm_head, "lora", None) is None
        and getattr(lm_head, "bias", None) is None
        and getattr(getattr(lm_head, "weight", None), "dtype", None) == torch.bfloat16
    )


_CLASSES: dict = {}


def world1_classes(head: Optional[ModuleType] = None) -> Tuple[type, type]:
    """``(processor class, worker class)`` of the world-1 draft head, built once per ``head``.

    The worker derives from the TEP target's ``ShardedDraftHeadDFlashWorker`` and keeps its
    refinement (``_refine_block_logits``, which defers the drafter's transform), its slot-id
    cache, its sampled-step bookkeeping and ``sample_draft_tokens``; it replaces only what
    reads vocabulary shards: which steps it takes (``_shard_reason``), the greedy selector
    and the sampled walk. The processor derives from ``ShardDraftLogitsProcessor`` (which the
    deferring transform requires) and returns the world-1 head's BF16 output.
    """
    head = tep("kernels.draft_head.head") if head is None else head
    built = _CLASSES.get(id(head))
    if built is not None and built[0] is head:
        return built[1], built[2]

    class World1DraftLogitsProcessor(head.ShardDraftLogitsProcessor):
        """The drafter's processor, returning the world-1 LM head's BF16 output for DFlash."""

        def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False):
            self.__dict__.pop(head.SHARD_ATTR, None)
            if return_context_logits and world1_head(lm_head):
                out = lm_head.apply_linear(hidden_states, lm_head.bias)
                self.__dict__[head.SHARD_ATTR] = weakref.ref(out)
                return out
            return self.inner(hidden_states, lm_head, attn_metadata, return_context_logits)

    class World1DraftHeadDFlashWorker(head.ShardedDraftHeadDFlashWorker):
        """The DFlash worker with the draft head on virtual vocabulary shards of one rank."""

        #: Its ``_apply_dflash2_selector`` applies a deferred drafter transform.
        _draft_transform_aware = True

        def _shard_reason(self, gen_logits, spec_metadata, full_vocab) -> Optional[str]:
            if gen_logits.dtype != torch.bfloat16:
                return f"{gen_logits.dtype} draft logits"
            if (
                gen_logits.dim() != 3
                or gen_logits.stride(-1) != 1
                or not gen_logits.is_contiguous()
                or gen_logits.shape[-1] != full_vocab
            ):
                return "draft logits outside the [B, K, vocab] layout"
            if spec_metadata.wants_advanced_draft_sampling:
                if not self.__dict__.get(head.SAMPLED_ATTR):
                    return head.SAMPLED_DRAFTS
                if not spec_metadata.advanced_sampling_mode.is_fused:
                    return head.SAMPLED_OTHER_MODE
            if self._d2t is not None:
                return "a d2t draft vocab map"
            return None

        def _builtin_logits(self, draft_model, gen_logits):
            """The logits the built-in worker would hand its selector: transformed, FP32."""
            logits = self._draft_head_transformed(draft_model, gen_logits)
            return logits.float() if logits.dtype == torch.bfloat16 else logits

        def _apply_dflash2_selector(
            self, draft_model, gen_logits, block_hidden_states, anchor_tokens, spec_metadata
        ):
            selector = draft_model.candidate_selector
            full_vocab = selector.predecessor_codebook.shape[0]
            if not self._draft_head_takes(draft_model, gen_logits, spec_metadata, full_vocab):
                return head.DFlashWorker._apply_dflash2_selector(
                    self,
                    draft_model,
                    self._builtin_logits(draft_model, gen_logits),
                    block_hidden_states,
                    anchor_tokens,
                    spec_metadata,
                )
            edges, unary, ids = virtual_shard_lattice(
                gen_logits,
                block_hidden_states,
                anchor_tokens,
                selector,
                VIRTUAL_WORLD,
                transform=self._draft_head_transform_for(draft_model, gen_logits),
            )
            tokens = head.draft_path_walk(edges, unary, ids)
            stand_in = tokens.unsqueeze(-1).expand(*tokens.shape, full_vocab)
            setattr(stand_in, head.TOKENS_ATTR, tokens)
            return stand_in

        def _sample_dflash2_block(
            self,
            draft_model,
            gen_logits,
            block_hidden_states,
            anchor_tokens,
            spec_metadata,
            num_contexts,
            batch_size,
        ):
            selector = draft_model.candidate_selector
            full_vocab = selector.predecessor_codebook.shape[0]
            if not self._draft_head_takes(draft_model, gen_logits, spec_metadata, full_vocab):
                return head.DFlashWorker._sample_dflash2_block(
                    self,
                    draft_model,
                    self._builtin_logits(draft_model, gen_logits),
                    block_hidden_states,
                    anchor_tokens,
                    spec_metadata,
                    num_contexts,
                    batch_size,
                )
            edges, unary, ids = virtual_shard_lattice(
                gen_logits,
                block_hidden_states,
                anchor_tokens,
                selector,
                VIRTUAL_WORLD,
                transform=self._draft_head_transform_for(draft_model, gen_logits),
            )
            gen = slice(num_contexts, batch_size)
            draft_probs = spec_metadata.draft_probs
            slots = None
            if draft_probs is not None:
                slots = spec_metadata.batch_slot_ids[gen]
                # The built-in zeroing of the rows the walk writes, as the built-in method runs it.
                draft_probs[slots, : unary.shape[1], :full_vocab] = draft_probs.new_zeros(())
                spec_metadata.draft_probs_last_dim = full_vocab
            tokens, proposal = head.draft_path_sample(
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
                head._RNG_SLOT_SPAN,
                draft_probs,
                slots,
            )
            compact = getattr(spec_metadata, "compact_draft_probs", None)
            if compact is not None:
                compact.write_rows(spec_metadata.batch_slot_ids[gen], ids, proposal, full_vocab)
                spec_metadata.draft_probs_last_dim = full_vocab
            return tokens, full_vocab

    _CLASSES[id(head)] = (head, World1DraftLogitsProcessor, World1DraftHeadDFlashWorker)
    return World1DraftLogitsProcessor, World1DraftHeadDFlashWorker


def draft_head_reason(worker, draft_model, mapping) -> Optional[str]:
    """Why the world-1 draft head cannot install on this drafter, or None."""
    head = tep("kernels.draft_head.head")
    processor_cls, worker_cls = world1_classes(head)
    if not getattr(mapping, "enable_attention_dp", False):
        return "no attention data parallelism"
    if type(worker) not in (head.DFlashWorker, worker_cls):
        return f"the spec worker is {type(worker).__name__}, not the built-in DFlashWorker"
    selector = getattr(draft_model, "candidate_selector", None)
    if selector is None:
        return "the drafter has no DFlash 2 candidate selector"
    processor = getattr(draft_model, "logits_processor", None)
    if type(processor) not in (head.LogitsProcessor, processor_cls):
        return f"the drafter's logits processor is {type(processor).__name__}"
    lm_head = getattr(draft_model, "lm_head", None)
    if not world1_head(lm_head):
        return "the draft LM head is not an unsharded unbiased BF16 head"
    full_vocab = int(selector.predecessor_codebook.shape[0])
    if int(lm_head.out_features) != full_vocab:
        return f"draft LM head of {lm_head.out_features} rows != selector vocab {full_vocab}"
    if full_vocab % VIRTUAL_WORLD or full_vocab // VIRTUAL_WORLD > head.MAX_SHARD:
        return f"a vocabulary of {full_vocab} does not split into {VIRTUAL_WORLD} shards of <= {head.MAX_SHARD}"
    top_k = int(selector.top_k)
    if top_k > head.SORT_SLOTS or top_k & (top_k - 1):
        return f"selector_top_k {top_k} is not a power of two <= {head.SORT_SLOTS}"
    for name in ("predecessor_codebook", "successor_codebook"):
        if getattr(selector, name).dtype != torch.bfloat16:
            return f"selector {name} is not bf16"
    if selector.hidden_projection.weight.dtype != torch.bfloat16:
        return "selector hidden_projection is not bf16"
    shadow = getattr(draft_model, "__dict__", {}).get(head.TRANSFORM_METHOD)
    if shadow is not None and not isinstance(shadow, head._DeferredTransform):
        return f"the drafter's {head.TRANSFORM_METHOD} is replaced on the instance"
    return None


def tie_order_probes(head: ModuleType, vocab: int, shard: int, transform, device) -> list:
    """The probe logits of ``tie_order_reason``: the TEP install's, covering wide steps.

    ``head.tie_order_probes``, plus, without a transform, its tie-heavy probe repeated to
    ``head.WIDE_PROBE_ROWS`` rows (with a transform the TEP probes include one of that
    size). ``torch.topk`` over this vocabulary leaves its multi-block path above 20 rows,
    and a world-1 draft step of three or more requests has more, so both of its paths
    are probed.
    """
    probes = list(head.tie_order_probes(vocab, shard, transform, device))
    if transform is None:
        plain = probes[0]
        repeats = -(-head.WIDE_PROBE_ROWS // plain.shape[0])
        probes.append(plain.repeat(repeats, 1)[: head.WIDE_PROBE_ROWS].contiguous())
    return probes


def tie_order_reason(
    selector, world: int, transform=None, topk=torch.topk, shard_topk=None, topk_merge=None
) -> Optional[str]:
    """Why the virtual-shard candidates would differ from ``torch.topk``'s, or None.

    The probes of ``tie_order_probes`` (tie-heavy logits at the narrow and the wide row
    counts, and with a transform its tie groups) through ``virtual_shard_keys`` and the
    merge, against ``topk`` as the built-in selector runs it; ids and values bit for bit.
    ``shard_topk`` / ``topk_merge`` stand in for the TEP ops (tests pass their references).
    """
    head = tep("kernels.draft_head.head")
    shard_topk = head.draft_shard_topk if shard_topk is None else shard_topk
    topk_merge = head.draft_topk_merge if topk_merge is None else topk_merge
    codebook = selector.predecessor_codebook
    vocab, rank_dim = codebook.shape
    shard = vocab // world
    device = codebook.device
    canon = head.canon_kwargs(transform)
    on_device = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with on_device:
        for probe, full in enumerate(tie_order_probes(head, vocab, shard, transform, device)):
            rows = full.shape[0]
            ref_values, ref_ids = head.probe_reference(full, selector.top_k, transform, topk)
            keys = virtual_shard_keys(full, world, selector.top_k, shard_topk, canon)
            gate = torch.zeros(1, rows, rank_dim, dtype=torch.bfloat16, device=device)
            anchor = torch.zeros(1, dtype=torch.int64, device=device)
            ids, values, _, _ = topk_merge(
                keys,
                shard,
                1,
                rows,
                anchor,
                gate,
                codebook,
                selector.successor_codebook,
                selector.top_k,
                world,
                **head.values_kwargs(transform),
            )
            if not (torch.equal(ids, ref_ids) and head._same_bits(values, ref_values)):
                differ = (ids != ref_ids).any(dim=-1).view(-1).nonzero().view(-1).tolist()
                return (
                    f"torch {torch.__version__} orders top-k ties differently from the "
                    f"virtual-shard merge (probe {probe} rows {differ} differ)"
                )
    return None


def install_draft_head(llm, mapping, probe: Callable = tie_order_reason) -> bool:
    """Put the world-1 draft head on ``llm``'s DFlash worker and drafter; return True.

    Idempotent. Everything is built and checked before anything changes; the refusal is
    agreed over the attention-DP ranks, with the transform tables compared
    (``head.agreed_reason``), so a refusing install leaves every rank as it was.

    Raises:
        ValueError: no DFlash 2 drafter, a head layout or transform the path does not take,
            or this torch's ``torch.topk`` ties differ from the merge (every rank alike).
    """
    head = tep("kernels.draft_head.head")
    logit_transform = tep("kernels.draft_head.logit_transform")
    processor_cls, worker_cls = world1_classes(head)
    worker = getattr(llm, "spec_worker", None)
    draft_model = getattr(llm, "draft_model", None)
    if isinstance(worker, worker_cls):
        return True
    if worker is None or getattr(draft_model, "candidate_selector", None) is None:
        raise ValueError(f"{TAG} draft_head cannot run here: there is no DFlash 2 drafter")
    selector = draft_model.candidate_selector
    transform = None
    reason = draft_head_reason(worker, draft_model, mapping)
    if reason is None:
        transform = logit_transform.build(draft_model, selector.predecessor_codebook.device)
        if transform is not None:
            reason = logit_transform.unsupported_reason(
                transform, int(draft_model.lm_head.out_features) // VIRTUAL_WORLD
            )
    if reason is None:
        reason = probe(selector, VIRTUAL_WORLD, transform=transform)
    reason = head.agreed_reason(mapping, reason, transform)
    if reason is not None:
        raise ValueError(f"{TAG} draft_head cannot run here: {reason}")
    worker.__class__ = worker_cls
    if type(draft_model.logits_processor) is head.LogitsProcessor:
        draft_model.logits_processor = processor_cls(draft_model.logits_processor)
    if transform is not None:
        worker.__dict__[head.TRANSFORM_ATTR] = transform
        draft_model.__dict__[head.TRANSFORM_METHOD] = head._DeferredTransform(worker, draft_model)
    from tensorrt_llm.logger import logger

    logger.info(
        f"{TAG} draft_head: DFlash 2 draft head on {VIRTUAL_WORLD} virtual vocabulary shards of "
        f"{selector.predecessor_codebook.shape[0] // VIRTUAL_WORLD} columns at world 1 (no exchange, "
        f"top_k {selector.top_k}, tie order checked against torch {torch.__version__}"
        + (
            ""
            if transform is None
            else f", drafter logit transform after the top-k ([{transform.lo:#06x}, {transform.hi:#06x}])"
        )
        + ")"
    )
    return True


def install_draft_head_sampled(llm, mapping) -> bool:
    """Rejection-sampled drafts of the world-1 draft head on ``draft_path_sample``; return True.

    Needs ``install_draft_head`` first. Collective over the attention-DP ranks (the head
    sampler library load and the agreement on its ``draft_path_sample`` binding).

    Raises:
        ValueError: the world-1 draft head is not installed, or the drafter samples its walk
            other than the built-in class does (every rank alike).
        RuntimeError: the library fails to load, or lacks the op, on some rank.
    """
    head = tep("kernels.draft_head.head")
    _, worker_cls = world1_classes(head)
    worker = getattr(llm, "spec_worker", None)
    if not isinstance(worker, worker_cls):
        raise ValueError(
            f"{TAG} draft_head_sampled cannot run here: the draft head is not installed"
        )
    if worker.__dict__.get(head.SAMPLED_ATTR):
        return True
    from tensorrt_llm._torch.models.modeling_dflash import DFlashForCausalLM

    draft_model = llm.draft_model
    reason = None
    if head._owner(type(draft_model), "sample_candidate_path") is not DFlashForCausalLM:
        reason = f"the drafter class {type(draft_model).__name__} overrides sample_candidate_path"
    elif "sample_candidate_path" in getattr(draft_model, "__dict__", {}):
        reason = "the drafter's sample_candidate_path is replaced on the instance"
    reason = head.agreed_refusal(mapping, reason)
    if reason is not None:
        raise ValueError(f"{TAG} draft_head_sampled cannot run here: {reason}")
    path = head.head_sampler.load_library_agreed(mapping)
    missing = None
    if not hasattr(getattr(torch.ops, head.head_sampler.LIBRARY_NAME), head.SAMPLED_OP):
        missing = f"the head sampler library ({path}) has no {head.SAMPLED_OP} op"
    missing = head.agreed_refusal(mapping, missing)
    if missing is not None:
        raise RuntimeError(f"{TAG} draft_head_sampled cannot run here: {missing}")
    worker.__dict__[head.SAMPLED_ATTR] = True
    from tensorrt_llm.logger import logger

    logger.info(
        f"{TAG} draft_head_sampled: sampled DFlash 2 drafts walked in one launch (library {path})"
    )
    return True


# ---- the entry ---------------------------------------------------------------------------


def device_sm() -> Optional[int]:
    """``10 * major + minor`` of this rank's device, or None without one."""
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return 10 * major + minor


def install(shell, environ: Optional[Mapping[str, str]] = None, sm: Optional[int] = None):
    """Install the parts ``KNOB`` selects on ``shell.llm``; returns the parts installed.

    First the drafter parts ``drafter.KNOB`` selects (``drafter.install``, which returns ()
    and touches nothing when that knob is unset), returned ahead of this module's parts.
    Unset or empty ``KNOB``: installs none of this module's parts (no import, no collective), so
    the knob must be set on every rank or on none. Otherwise collective over the
    attention-DP ranks: the selection is agreed first (ranks that select differently refuse
    alike), the forced-acceptance state is checked against
    the attention-TP policy, then each part installs in ``PARTS`` order. Idempotent.

    Raises:
        ValueError: a selection error, ranks that disagree, a forced-acceptance state keyed
            on ``tp_size``, or a part that cannot install (every rank alike).
    """
    from . import drafter as _drafter

    drafted = _drafter.install(shell, environ)
    parts = selected_parts(environ)
    if not parts:
        return drafted
    llm = shell.llm
    mapping = llm.model.model_config.mapping
    agreement = tep("dispatch")
    sm = device_sm() if sm is None else sm
    local = forced_state_reason(sm, mapping) if sm is not None else "no CUDA device"
    reason = agreement.agreed_refusal(mapping, local, facts=parts)
    if reason is not None:
        raise ValueError(f"{TAG} {KNOB} cannot install {list(parts)}: {reason}")
    if "draft_head" in parts:
        install_draft_head(llm, mapping)
    if "draft_head_sampled" in parts:
        install_draft_head_sampled(llm, mapping)
    if "split_sampler" in parts:
        install_split_sampler(llm, mapping)
    return drafted + parts
