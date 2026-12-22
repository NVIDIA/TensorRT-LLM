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
#
# DSpark worker / metadata mirror the DFlash plumbing (capture target-layer
# hidden states, accept the previous block with standard verification, draft a
# new block in one backbone forward), adapted to DSpark's draft model which
# produces the whole block and fixed-shape confidence scores inside a single
# ``DSv4DSparkDraftModel.forward`` rather than via mask-token cross-attention.

import itertools
import json
import math
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, List, Optional, cast

import torch
from torch import nn
from typing_extensions import NotRequired, TypedDict

from tensorrt_llm._utils import env_switch, is_blackwell_datacenter, prefer_pinned
from tensorrt_llm.llmapi.llm_args import AdvancedSamplingMode
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ..distributed import AllReduceStrategy
from ..modules.linear import Linear, TensorParallelMode
from ..modules.multi_stream_utils import do_multi_stream, private_stream
from ..pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from .dflash import DFlashWorker, VocabParallelDraftTokens, dflash_draft_slot_ids
from .dspark_schedule import NEUTRAL_CONFIDENCE_LOGIT
from .interface import (
    _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
    _FORCE_ACCEPT_RNG_POOL_SIZE,
    _FORCE_ACCEPT_RNG_SLOT_STRIDE,
    SpecMetadata,
    SpecWorkerBase,
    _force_accept_params,
    _real_draft_rows,
)
from .vocab_parallel import markov_sampled_chain, tp_pair_exchange

if TYPE_CHECKING:
    from ...llmapi.llm_args import DSparkDecodingConfig
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.sampler.penalties import PenaltyState
    from .filtered_markov import FilteredMarkovSampler
    from .group_sharded_sampling import GroupShardedVerify
    from .logit_edits import LogitEditState
    from .sharded_sampling import VocabShardedSampler

# Verify rows per rank up to which a group shares the LM head; the replicated head wins above it.
_GROUP_VERIFY_MAX_ROWS = 256

# Widest draft the one-warp acceptance and next-token kernels serve: a lane per verified token.
_ONE_WARP_MAX_DRAFT_LEN = 31


# Unscored-slot fill: sigmoid saturates to 1.0, so an unwritten row schedules
# as "verify the whole block" (fail-safe).
_NEUTRAL_CONFIDENCE_LOGIT = NEUTRAL_CONFIDENCE_LOGIT

# A target's replacement of the ancestral draft loop's per-position glue,
# installed at load time: an object whose
#   step_bias(prev_tokens, markov_w1, markov_w2)  -> bias or None
#   biased_logits(gen_logits, step, bias)         -> logits or None
#   store_probs(draft_probs, slots, step, probs)  -> bool
# each give exactly the stock line's result (``dspark_markov_step_bias``;
# ``gen_logits[:, step] + bias.to(gen_logits.dtype)``;
# ``draft_probs[slots, step, :vocab] = probs``) or decline (None / False), and
# the stock line then runs. It acts on the per-position loop only (not the
# fused chain). None (the default) keeps the stock lines.
_ANCESTRAL_GLUE_OVERRIDE = None


# MV2-EXCEPTION(op): set_ancestral_glue_override / set_ancestral_block_override - the M3.1 targets install their
# ancestral draft glue and block sampler ops for the DSpark worker's sampled draft loop; the worker is built by the
# shared one-model speculative model and the loop has no protected method a model-owned worker could override. None
# keeps the stock loop.
def set_ancestral_glue_override(glue) -> None:
    """Install (or, with None, remove) the ancestral glue override used by
    ``DSparkWorker._sample_block_draft_tokens``."""
    global _ANCESTRAL_GLUE_OVERRIDE
    _ANCESTRAL_GLUE_OVERRIDE = glue


# A target's replacement of the whole ancestral draft block, installed at load
# time: a callable
#   (worker, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size)
#       -> (int32 tokens [num_gens, K], stored vocab width) or None
# that draws each position ancestrally under the request's temperature (not the
# built-in RNG stream) and stores each position's proposal, or declines (None)
# and the built-in fused chain or loop then runs. None (the default) keeps them.
_ANCESTRAL_BLOCK_OVERRIDE = None


def set_ancestral_block_override(draw_block) -> None:
    """Install (or, with None, remove) the ancestral block override used by
    ``DSparkWorker._sample_block_draft_tokens``."""
    global _ANCESTRAL_BLOCK_OVERRIDE
    _ANCESTRAL_BLOCK_OVERRIDE = draw_block


def load_sts_temperatures_from_path(path: str) -> list[float]:
    """Read per-position calibration temperatures from an STS artifact."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for key in ("sts_temperatures", "temperatures"):
        if key in payload:
            temps = payload[key]
            break
    else:
        raise KeyError(
            f"{path} has neither 'sts_temperatures' nor 'temperatures'; "
            f"found keys {sorted(payload)}"
        )
    if not isinstance(temps, list) or not temps:
        raise ValueError(f"{path} must contain a non-empty temperature list")
    temperatures = [float(t) for t in temps]
    if any(not math.isfinite(value) or value <= 0.0 for value in temperatures):
        raise ValueError("STS temperatures must be a finite positive numeric vector")
    return temperatures


def resolve_confidence_head(draft_model: torch.nn.Module) -> Optional[torch.nn.Module]:
    """Return the confidence head of a bare or wrapped drafter.

    An embedded draft keeps it on its last stage, a standalone drafter on itself.
    """
    inner = getattr(draft_model, "dspark_model", draft_model)
    stages = getattr(inner, "mtp_layers", None)
    if stages:
        return getattr(stages[-1], "confidence_head", None)
    return getattr(inner, "confidence_head", None)


def validate_confidence_request(spec_config: "DSparkDecodingConfig", request: "LlmRequest") -> None:
    """Reject unsupported request controls before confidence-policy admission."""
    if not spec_config.enable_confidence_scheduling:
        return
    if getattr(request, "py_logits_post_processors", None):
        raise ValueError(
            "DSpark confidence scheduling does not support per-request logits post-processors"
        )
    sampling = request.sampling_config
    if not spec_config.use_rejection_sampling or sampling is None:
        return
    from tensorrt_llm.sampling_params import SamplingParams

    # Match SpecMetadata's actual draft-sampler classification; temperature
    # alone is insufficient (for example, top_k=1 remains greedy).
    greedy = SamplingParams.params_imply_greedy_decoding(
        temperature=sampling.temperature,
        top_k=sampling.top_k,
        top_p=sampling.top_p,
        min_p=sampling.min_p,
        use_beam_search=False,
    )
    if not greedy:
        raise ValueError(
            "DSpark confidence scheduling does not support advanced rejection draft sampling: "
            "confidence is conditioned on the greedy proposal prefix"
        )


def _dspark_position_ceiling(max_ctx: int, block_size: int, max_draft_len: int) -> int:
    """Return the number of RoPE entries needed by the DSv4 block drafter.

    ``start_pos`` is a FRAME index, one above the absolute token position: the
    prompt token at position p occupies frame p+1 (``_seed_context_windows``), so a
    request served to ``max_ctx`` bootstraps at ``max_ctx + 1``. A verification then
    accepts up to ``max_draft_len + 1`` tokens and the block drafter indexes
    ``block_size`` further positions, making the largest index
    ``max_ctx + 1 + max_draft_len + 1 + block_size``; the length is one greater.

    The frame +1 is load-bearing: without it the drafter reached start_pos 4112 at
    max_ctx 4105 and max_draft_len 5, one past the table [measured job 3097207].
    """
    return int(max_ctx) + int(max_draft_len) + int(block_size) + 3


class _PolicyWindowOutput(TypedDict):
    new_tokens: torch.Tensor
    new_tokens_lens: torch.Tensor
    next_draft_tokens: torch.Tensor
    next_new_tokens: torch.Tensor
    verify_lens: NotRequired[torch.Tensor]
    verify_lens_in_output_order: NotRequired[bool]
    host_policy_windows_snapshot: NotRequired[bool]
    native_uniform_verify: NotRequired[bool]


def _publish_policy_window_output(
    outputs: _PolicyWindowOutput,
    verify_lens: Optional[torch.Tensor],
    *,
    num_contexts: int,
    num_generations: int,
    output_verify_lens: Optional[torch.Tensor],
) -> None:
    """Publish executed token windows in full output-row order.

    ``verify_lens`` is generation-ordered, including graph-padding generations.
    ``output_verify_lens`` is persistent int32 device storage sized at warmup.
    Context rows have one anchor and no verified drafts. The sampler removes
    skipped context rows and snapshots the remaining view through its D2H path.
    """
    batch_size = num_contexts + num_generations
    if num_contexts < 0 or num_generations < 0:
        raise ValueError("verification output row counts must be nonnegative")
    for name in ("new_tokens", "new_tokens_lens", "next_draft_tokens", "next_new_tokens"):
        if outputs[name].shape[0] != batch_size:
            raise ValueError("verification output row counts must match every worker output")

    if verify_lens is None:
        outputs.pop("verify_lens", None)
        outputs.pop("verify_lens_in_output_order", None)
        outputs.pop("host_policy_windows_snapshot", None)
        outputs["native_uniform_verify"] = True
        return
    if (
        verify_lens.dim() != 1
        or verify_lens.shape[0] != num_generations
        or verify_lens.dtype != torch.int32
        or verify_lens.device != outputs["new_tokens_lens"].device
    ):
        raise ValueError("verify_lens must contain exactly one int32 window per generation row")
    if (
        output_verify_lens is None
        or output_verify_lens.dim() != 1
        or output_verify_lens.shape[0] < batch_size
        or output_verify_lens.dtype != torch.int32
        or output_verify_lens.device != verify_lens.device
    ):
        raise ValueError("executed-window output storage must cover the full batch on device")

    output_view = output_verify_lens[:batch_size]
    output_view[:num_contexts].fill_(1)
    output_view[num_contexts:].copy_(verify_lens)
    outputs.pop("native_uniform_verify", None)
    outputs.pop("host_policy_windows_snapshot", None)
    outputs["verify_lens"] = output_view
    outputs["verify_lens_in_output_order"] = True


@dataclass
class DSparkSpecMetadata(SpecMetadata):
    """Metadata for DSpark speculative decoding.

    Captures hidden states from the target model's ``layers_to_capture`` during
    the target forward pass. DSpark captures the *mean over the multi-head
    (mHC) residual streams* at each captured layer (handled by the target-side
    capture hook), concatenated across layers, and feeds them to the draft
    model's ``main_proj`` + ``main_norm`` (inside ``DSv4DSparkDraftModel.forward``)
    as the captured-context attention input (``main_x``).

    Mirrors :class:`DFlashSpecMetadata`; the only DSpark-specific detail is that
    the per-layer captured width is the model hidden size (post hc-mean), so the
    buffer is ``[max_num_tokens, hidden_size * num_capture_layers]``.
    """

    batch_indices_cuda: Optional[torch.Tensor] = None

    # Owns the request->slot map that prepare() maintains.
    _dspark_worker: Optional["DSv4DSparkWorker"] = field(default=None, init=False, repr=False)

    # The engine sets this only for the duration of a target forward. Its
    # return_context_logits flag also serves sparse speculative gather and is
    # not itself evidence that every context row is needed. None means the
    # caller has not supplied that distinction; pruning must stay conservative.
    _requires_all_context_logits: bool | None = field(default=None, init=False, repr=False)

    # Valid suffix rows per context in the original target batch. None keeps
    # the ordinary full-capture contract; zero means this chunk has no capture.
    context_capture_lens: tuple[int, ...] | None = field(default=None, init=False, repr=False)
    context_chunking_ids: frozenset[int] = field(default_factory=frozenset, init=False, repr=False)

    # Hidden state capture fields
    layers_to_capture: Optional[List[int]] = None
    hidden_size: int = 0
    max_num_tokens: int = 0
    dtype: torch.dtype = torch.bfloat16
    captured_hidden_states: Optional[torch.Tensor] = None

    def __post_init__(self):
        # Keep the full slot capacity across CUDA graph copies, whose
        # max_num_requests is narrowed to the captured graph bucket.
        self.num_seq_slots = self.num_seq_slots or self.max_num_requests
        self.batch_indices_cuda = torch.empty(
            [self.max_num_requests],
            dtype=torch.int,
            device="cuda",
        )
        torch.arange(self.max_num_requests, out=self.batch_indices_cuda)

        self.is_spec_dec_tree = False
        self.is_spec_dec_dynamic_tree = False

        # Set up hidden state capture buffer
        if self.layers_to_capture is not None and len(self.layers_to_capture) > 0:
            self.layers_to_capture = sorted(list(self.layers_to_capture))
            self.num_capture_layers = len(self.layers_to_capture)
            # O(1) lookups for is_layer_capture() and maybe_capture_hidden_states()
            self._capture_layer_set = frozenset(self.layers_to_capture)
            self._layer_to_idx = {lid: i for i, lid in enumerate(self.layers_to_capture)}
            # As in DFlash, graph buckets share full token-budget scratch
            # storage because forwards and consumers use one execution stream.
            expected_shape = (self.max_num_tokens, self.hidden_size * self.num_capture_layers)
            if (
                self.captured_hidden_states is None
                or self.captured_hidden_states.shape != expected_shape
                or self.captured_hidden_states.dtype != self.dtype
                or self.captured_hidden_states.device != self.batch_indices_cuda.device
            ):
                self.captured_hidden_states = torch.empty(
                    expected_shape, dtype=self.dtype, device=self.batch_indices_cuda.device
                )
                logger.info(
                    f"DSpark: capturing hidden states from layers {self.layers_to_capture}, "
                    f"buffer shape {self.captured_hidden_states.shape}"
                )
        else:
            self.num_capture_layers = 0
            self._capture_layer_set = frozenset()
            self._layer_to_idx = {}

    def prepare(self):
        self.context_capture_lens = None
        assert self.request_ids is not None

        # CUDA-graph-safe path: maintain the request->slot mapping on the host
        # (outside the captured region) and mirror it into ``_batch_to_slot`` so the
        # captured gen forward can index the rolling windows by tensor. Mirrors
        # ``DFlashSpecMetadata.prepare`` (dflash.py:96-113).
        worker = self._dspark_worker
        if worker is not None and worker._win_inited and worker._kv_windows is not None:
            req_to_slot = worker._req_to_slot
            # Unknown request IDs (synthetic warmup / CUDA-graph padding, ADP idle
            # requests, or disagg seed forwards without a real id) map to the
            # dedicated throwaway scratch row so they cannot overwrite a live
            # request's rolling window.
            scratch = worker._scratch_slot
            request_ids = self.request_ids
            slots = list(map(req_to_slot.get, request_ids, itertools.repeat(scratch)))
            unknown = slots.count(scratch)
            # Live slots not referenced by this batch belong to finished requests, except
            # those of requests paused in place (GEN slot preemption), which keep their
            # window. Freed and newly assigned slots are cleared together below.
            resets = []
            if len(req_to_slot) > len(slots) - unknown:
                paused = getattr(self, "paused_in_place_ids", frozenset())
                for rid in req_to_slot.keys() - set(request_ids) - paused:
                    slot = req_to_slot.pop(rid)
                    worker._free_slots.append(slot)
                    resets.append(slot)
            # Assign a persistent rolling-window slot to every real generation
            # request that never ran a context/seed forward on this worker. In
            # disaggregated serving the prompt is prefilled (and the window
            # seeded) on the *context* server, so ``_seed_context_windows`` never
            # runs on the generation server and ``_req_to_slot`` stays empty;
            # without this, all concurrent gen requests fall through to the shared
            # scratch row below and corrupt each other's draft window at batch
            # size > 1 (GitHub #16767). Context-prefix entries are left to
            # ``_seed_context_windows``. Real generation requests acquire a
            # persistent slot only once; prepare()
            # runs before every replay, so it must never reset a live slot.
            # ADP-idle (id 0) and high-ID CUDA-graph padding dummies use scratch.
            num_contexts = max(0, len(slots) - self.num_generations)
            if unknown:
                for i in range(num_contexts, len(slots)):
                    rid = request_ids[i]
                    if (
                        slots[i] == scratch
                        and rid != ATTENTION_DP_DUMMY_REQUEST_ID
                        and rid < worker._graph_dummy_id_floor
                    ):
                        slots[i] = worker._assign_slot(rid, reset=False, resets=resets)
            # The scratch slot's decode state is reset in every forward
            # (_advance_generation_state).
            if resets:
                cleared = torch.tensor(resets, dtype=torch.long, pin_memory=prefer_pinned()).to(
                    worker._kv_windows.device, non_blocking=True
                )
                worker._kv_windows.index_fill_(0, cleared, 0)
                worker._ctx_len.index_fill_(0, cleared, 0)
                worker._valid_len.index_fill_(0, cleared, 0)
                worker._position_initialized.index_fill_(0, cleared, False)
            # Steady decode repeats the mapping already on the device.
            if slots != worker._host_batch_to_slot:
                worker._batch_to_slot[: len(slots)].copy_(
                    torch.tensor(slots, dtype=torch.long, pin_memory=prefer_pinned()),
                    non_blocking=True,
                )
                worker._host_batch_to_slot = slots

    def is_layer_capture(self, layer_id: int) -> bool:
        return layer_id in self._capture_layer_set

    def maybe_capture_hidden_states(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        *,
        row_indices: Optional[torch.Tensor] = None,
    ) -> None:
        """Capture hidden states from a target model layer into the buffer.

        DeepSeek-V4 keeps the multi-head (mHC) residual stream flattened as
        ``[num_tokens, hc_mult * hidden]``; DSpark captures the *mean over the hc
        streams* (reference ``h.mean(dim=2)`` with ``h`` shaped
        ``[*, hc_mult, hidden]``). We reduce here so the V4 decoder layer's
        existing capture call is unchanged. A ``[num_tokens, hidden]`` input
        (already reduced / non-mHC) is stored as-is. During CED replay,
        ``row_indices`` maps compacted query rows back into the original target
        batch. The draft worker seeds its rolling window using those original
        offsets, including when context and generation requests are mixed.
        """
        if self.captured_hidden_states is None:
            return
        i = self._layer_to_idx.get(layer_id)
        if i is not None:
            num_tokens = hidden_states.shape[0]
            to_save = hidden_states + residual if residual is not None else hidden_states
            destination = self.captured_hidden_states[
                :, i * self.hidden_size : (i + 1) * self.hidden_size
            ]
            # mHC residual -> mean over the hc_mult streams.
            if to_save.shape[-1] != self.hidden_size:
                hc_mult = to_save.shape[-1] // self.hidden_size
                if row_indices is None:
                    from ..attention.kernels.blackwell.dspark.generation_prepare import (
                        dspark_capture_mean,
                    )

                    dspark_capture_mean(to_save, destination[:num_tokens])
                    self._after_capture(i, num_tokens)
                    return
                to_save = to_save.reshape(num_tokens, hc_mult, self.hidden_size)
                to_save = to_save.mean(dim=1)
            if row_indices is None:
                destination[:num_tokens].copy_(to_save, non_blocking=True)
                self._after_capture(i, num_tokens)
            else:
                if row_indices.ndim != 1 or row_indices.shape[0] != num_tokens:
                    raise ValueError("DSpark capture row_indices must map every replay query row")
                destination.index_copy_(0, row_indices, to_save)

    def _after_capture(self, i: int, num_tokens: int) -> None:
        """Once the last captured layer is stored every captured row is final, so the draft's
        back-fill projection may start (``DSv4DSparkWorker._fork_backfill_projection``)."""
        if i == self.num_capture_layers - 1 and self._dspark_worker is not None:
            self._dspark_worker._fork_backfill_projection(self, num_tokens)

    def capture_on_side_stream(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        row_indices: Optional[torch.Tensor] = None,
    ) -> Optional[torch.cuda.Event]:
        """:meth:`maybe_capture_hidden_states` on a side stream in a multi-stream forward; the caller
        waits for the returned event within the same forward (None: captured on this stream)."""
        if not do_multi_stream() or self.captured_hidden_states is None:
            self.maybe_capture_hidden_states(layer_id, hidden_states, row_indices=row_indices)
            return None
        side = private_stream(hidden_states.device.index, "dspark_capture")
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.maybe_capture_hidden_states(layer_id, hidden_states, row_indices=row_indices)
        done = torch.cuda.Event()
        done.record(side)
        return done

    def get_hidden_states(self, num_tokens: int) -> Optional[torch.Tensor]:
        """Get captured hidden states (all layers concatenated)."""
        if self.captured_hidden_states is None:
            return None
        return self.captured_hidden_states[
            :num_tokens, : self.hidden_size * self.num_capture_layers
        ]


def _fused_accept_applies(
    worker: "DSv4DSparkWorker", attn_metadata, spec_metadata: "DSparkSpecMetadata", rows: int
) -> bool:
    """Whether ``worker`` accepts a generation-only batch of ``rows`` target rows in one fused
    launch: a uniform verify window one warp covers and strict acceptance (no rejection sampling,
    guided decoding or occurrence penalties)."""
    num_gens = attn_metadata.num_seqs
    K = spec_metadata.runtime_draft_len
    return not (
        attn_metadata.num_contexts != 0
        or num_gens == 0
        or not 0 < K <= _ONE_WARP_MAX_DRAFT_LEN
        or spec_metadata.is_ragged_verify
        or worker._can_use_rejection_sampling(spec_metadata)
        or getattr(spec_metadata, "enable_penalty", False)
        or worker.guided_decoder is not None
        or rows != num_gens * (K + 1)
    )


class DSparkConfidenceMixin:
    """Confidence-scheduling state of a DSpark worker.

    The executor and the verify planner reach a worker through this surface
    only, so every deployment form schedules verification the same way. The
    worker supplies ``spec_config`` and the slot bookkeeping: ``_req_to_slot``
    (request id -> confidence row) and :meth:`_batch_slot_buffer` (batch
    position -> row).
    """

    spec_config: "DSparkDecodingConfig"
    _req_to_slot: dict[int, int]

    def _init_confidence_state(self) -> None:
        # ``return_confidence`` is read once here (never per step) so the
        # captured draft graph cannot diverge. ``_confidence_logits`` is the
        # slot-indexed handoff to the verification scheduler.
        self.return_confidence = bool(
            getattr(self.spec_config, "enable_confidence_scheduling", False)
        )
        self._confidence_logits: Optional[torch.Tensor] = None  # [rows + 1, block]
        # Draft-pass stamps for the buffer above.
        self._confidence_stamp: Optional[torch.Tensor] = None
        self._draft_seq_host = 0
        self._draft_seq_cuda: Optional[torch.Tensor] = None
        # Row index of the permanently-neutral confidence row.
        self._neutral_conf_row = 0
        # Executed verify windows in output-row order (_publish_policy_window_output).
        self._output_verify_lens: Optional[torch.Tensor] = None
        # Host-side planner turning the confidence snapshot into this
        # iteration's verify windows.
        self.verify_planner = None

    def _allocate_confidence_state(self, draft_model, num_rows: int, block_size: int) -> None:
        """Allocate the confidence rows of ``num_rows`` draft slots and build the planner.

        Neutral fill = large positive logit (sigmoid ~ 1.0): unscored slots
        fail safe by verifying the full block. The neutral row sits one past
        the draft slots and is never used as a draft-output destination.
        """
        self._neutral_conf_row = num_rows
        self._confidence_logits = torch.full(
            (num_rows + 1, block_size),
            _NEUTRAL_CONFIDENCE_LOGIT,
            dtype=torch.float32,
            device="cuda",
        )
        self._confidence_stamp = torch.zeros((num_rows + 1,), dtype=torch.int32, device="cuda")
        self._draft_seq_host = 0
        # The executor updates this scalar outside inference mode;
        # inference tensors reject that in-place host-side update.
        with torch.inference_mode(False):
            self._draft_seq_cuda = torch.zeros((), dtype=torch.int32, device="cuda")
        self._build_verify_planner(draft_model, block_size)

    def _batch_slot_buffer(self) -> Optional[torch.Tensor]:
        """The staged batch-position -> confidence-row map, or None before it exists."""
        raise NotImplementedError

    def _store_confidence(self, slots: torch.Tensor, confidence: torch.Tensor) -> None:
        """Stash a draft pass's ``[G, K]`` confidence for the verification scheduler.

        Slot-indexed (survives batch reshuffles), written in place (a captured
        graph keeps the same storage), and scattered through ``slots`` so a
        replay lands on the current batch's slots. Padding may write the same
        scratch slot repeatedly; its content is undefined and must never be
        consumed as a real confidence row.
        """
        self._confidence_logits[slots] = confidence.detach()
        # Same slots, same capture region: content-only update, graph-safe.
        self._confidence_stamp[slots] = self._draft_seq_cuda

    def _reset_confidence_row(self, slot: int) -> None:
        """Make ``slot`` neutral: a recycled slot still holds the previous occupant's scores."""
        if self._confidence_logits is not None:
            self._confidence_logits[slot].fill_(_NEUTRAL_CONFIDENCE_LOGIT)

    def _reset_confidence_for_forward_hot_reload(self) -> None:
        """Make every confidence row neutral and forget staged snapshots, in place.

        Captured graphs hold the confidence and stamp addresses. The draft
        sequence counter stays monotonic, so zeroed stamps read as stale and
        fall back to neutral.
        """
        if self._confidence_logits is not None:
            self._confidence_logits.fill_(_NEUTRAL_CONFIDENCE_LOGIT)
            self._confidence_stamp.zero_()
        if self.verify_planner is not None:
            self.verify_planner.reset_forward_hot_reload_state()

    def _snapshot_confidence(self) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Copy of the confidence state, so a warmup forward's scores never reach the planner."""
        if self._confidence_logits is None:
            return None
        return self._confidence_logits.clone(), self._confidence_stamp.clone()

    def _restore_confidence(self, snapshot: Optional[tuple[torch.Tensor, torch.Tensor]]) -> None:
        if snapshot is not None:
            self._confidence_logits.copy_(snapshot[0])
            self._confidence_stamp.copy_(snapshot[1])

    def staged_confidence_buffer(self) -> Optional[torch.Tensor]:
        """The whole slot-indexed confidence buffer, or None when disabled.

        The whole buffer, not the current batch's rows: the planner reads it
        back by slot across the one-iteration lag.
        """
        return self._confidence_logits

    def confidence_stamp_buffer(self) -> Optional[torch.Tensor]:
        """The slot-indexed draft-pass stamps, or None before allocation."""
        return self._confidence_stamp

    def bump_draft_seq(self) -> int:
        """Advance the draft-pass sequence and return the PREVIOUS value.

        Must be called once per step from the executor's host path before the
        step's forward is enqueued; the returned previous value is the
        sequence of the last completed draft.
        """
        prev = self._draft_seq_host
        self._draft_seq_host = (prev + 1) & ((1 << 31) - 1)
        if self._draft_seq_host == 0:
            # Recycled stamps must not authenticate an ancient score. The
            # wrap step sees expected=-1 and uses neutral confidence; later
            # steps can consume only newly produced scores or neutral rows.
            if self._confidence_stamp is not None:
                self._confidence_stamp.zero_()
            if self._confidence_logits is not None:
                self._confidence_logits.fill_(_NEUTRAL_CONFIDENCE_LOGIT)
        if self._draft_seq_cuda is not None:
            self._draft_seq_cuda.fill_(self._draft_seq_host)
        return prev

    def confidence_row_for(self, req_id: int) -> int:
        """Buffer row holding ``req_id``'s confidence, host-side.

        Falls back to the permanently-neutral row ("verify the full block" --
        fail-safe). Keyed by slot, not batch position, so the one-iteration-
        lagged snapshot survives batch reshuffles.
        """
        if self._confidence_logits is None:
            return self._neutral_conf_row
        return self._req_to_slot.get(req_id, self._neutral_conf_row)

    def verified_draft_seq_cuda(self) -> Optional[torch.Tensor]:
        """The verified draft sequence as a device scalar for the prologue.

        ``_draft_seq_cuda`` already holds the CURRENT step's sequence by
        launch time (``bump_draft_seq`` fills it before the forward is
        enqueued), so the pass that stamped the block being verified is one
        less. Passing the buffer itself would make every fresh row read as
        stale and silently degrade the whole batch to neutral.
        """
        if self._draft_seq_cuda is None:
            return None
        return self._draft_seq_cuda - 1

    def batch_slot_view(self, num_rows: int) -> Optional[torch.Tensor]:
        """The batch-position -> confidence-row map staged this step.

        ``[num_rows]`` int64 on device; rows past the real batch point at the
        scratch row (their survival is zeroed by the prologue's ``num_real``
        mask, so the content never matters).
        """
        slots = self._batch_slot_buffer()
        if slots is None:
            return None
        return slots[:num_rows]

    def _build_verify_planner(self, draft_model, block_size: int) -> None:
        """Construct the host-side verify planner (once, with the confidence rows).

        ModelEngine owns and authenticates the deployment cost table. The
        worker creates only the policy state and calibration, then receives
        that exact runtime object before its first decision.
        """
        from .dspark_schedule import DSparkScheduleConfig
        from .dspark_verify import DSparkVerifyPlanner

        cfg = DSparkScheduleConfig(block_size=block_size, min_verify_len=1)

        # Calibration lives on the draft's confidence head; fall back to a plain
        # sigmoid when the head is absent (no confidence to calibrate anyway).
        head = resolve_confidence_head(draft_model)
        if head is None:
            logger.warning(
                "DSpark confidence scheduling is enabled, but the checkpoint has no "
                "confidence-head weights; every step verifies the full draft block."
            )
        apply_calibration = head.apply_sts if head is not None else None
        calibration_path = self.spec_config.confidence_calibration_path
        if calibration_path and head is None:
            # Refuse rather than degrade: a configured calibration that cannot
            # be attached is a wiring bug, never a preference.
            raise ValueError(
                f"confidence_calibration_path is set but no confidence head was found "
                f"on {type(draft_model).__name__}; calibration cannot be "
                f"applied, so the planner would schedule on raw sigmoid "
                f"survivals. This is a model-wiring bug, not a config choice."
            )
        if calibration_path and head is not None:
            # Accepts either key spelling ("sts_temperatures" here,
            # "temperatures" in SGLang); the vectors are interchangeable.
            temps = load_sts_temperatures_from_path(calibration_path)
            num_positions = int(head.sts_temperatures.numel())
            if len(temps) < num_positions:
                raise ValueError(
                    f"{calibration_path} has {len(temps)} temperatures but the "
                    f"confidence head scores {num_positions} draft positions"
                )
            # Temperatures are per draft position, so a calibration fitted at a
            # larger K serves every smaller K through its leading entries.
            head.load_sts_temperatures(torch.tensor(temps[:num_positions], dtype=torch.float32))
            logger.info(f"DSpark: loaded confidence calibration from {calibration_path}")

        self.verify_planner = DSparkVerifyPlanner(
            cfg=cfg,
            apply_calibration=apply_calibration,
            device_windows=bool(
                getattr(self.spec_config, "enable_fused_confidence_scheduler", False)
            ),
        )
        logger.info(
            f"DSpark verify planner: max_verify_len={self.verify_planner.max_verify_len}, "
            f"device_windows={self.verify_planner.device_windows}"
        )


class DSv4DSparkWorker(DSparkConfidenceMixin, SpecWorkerBase):
    """Worker for DSpark speculative decoding.

    DSpark drafts a whole block of ``block_size`` tokens in one backbone forward
    (``DSv4DSparkDraftModel.forward``): it projects the captured target-layer hidden
    states (``main_proj`` + ``main_norm``) into the draft's captured-context
    attention, runs the ``num_stages`` DSpark blocks over a rolling captured
    window, refines the per-position logits with the Markov head, and predicts a
    per-position acceptance confidence used by the verification scheduler.

    DeepSeek-V4 stores projected captured context in a worker-owned rolling
    window. The V4.1 worker stores it in the target's CSA2 draft pages.
    Acceptance of the previous block goes through the unified
    :meth:`SpecWorkerBase.sample_and_accept_draft_tokens` (strict target-verify,
    or rejection sampling for a non-greedy batch), so greedy parity with no-spec
    is preserved regardless of draft quality.

    The rolling window is kept consistent across the whole decode: it is seeded
    from the prompt's captured context at prefill and back-filled with the
    intermediate accepted tokens of a multi-accept step (both via
    ``DSv4DSparkDraftModel.write_context_windows``), in addition to the per-step bonus
    write done by the generation path. These affect draft acceptance rate only,
    not correctness, which the standard target verify guarantees.

    Naming: workers are classified by *deployment form*, not by draft
    backbone (see :class:`DSparkWorker`). This one is form-specific
    because it owns a rolling captured-context window and drives the draft
    through attributes only an embedded DeepSeek-V4-Pro draft has --
    ``num_stages``, ``_attn_params``, ``write_context_windows``,
    ``write_context_windows_batched`` and ``forward_batched``. A standalone
    drafter has none of them and is served by :class:`DSparkWorker`.

    Reference: DeepSeek DeepSpec (https://github.com/deepseek-ai/DeepSpec).
    """

    # The target logits only feed the guided-decoder bitmask, the acceptance helpers
    # and the ``logits`` output; the draft computes its own.
    reads_lm_head_dtype_logits = True
    # Whether the back-fill projection may fork (set_target_model), and the draft model whose
    # derived weights cache_derived_state builds (set_draft_model).
    _forks_backfill = True
    _draft_model_ref: Optional[weakref.ref] = None

    def __init__(
        self,
        spec_config: "DSparkDecodingConfig",
        mapping: Mapping,
        use_separate_draft_kv_cache: bool = False,
    ):
        super().__init__(use_separate_draft_kv_cache)
        self.spec_config = spec_config
        self.mapping = mapping

        # Per-slot rolling captured-context KV windows, built lazily on the
        # first forward (fixed-size for slot-indexed reads/writes).
        self._win_inited = False
        self._attention_warmup_attempted = False
        self._kv_windows: Optional[torch.Tensor] = None  # [max_batch, num_stages, win, hd]
        self._ctx_len: Optional[torch.Tensor] = None  # [max_batch] abs decode position
        self._valid_len: Optional[torch.Tensor] = None  # [max_batch] written window entries
        self._position_initialized: Optional[torch.Tensor] = None  # [max_batch] bool
        self._win = 0
        # Set in _lazy_init from the RoPE table the drafter will build; None
        # leaves positions unbounded (direct construction in tests).
        self._position_cap: Optional[int] = None

        # Slot management. ``_req_to_slot`` (python dict) + ``_free_slots`` are the
        # source of truth, updated in prepare()/forward(); ``_batch_to_slot`` is the
        # CUDA mirror (request-order -> slot) read by the CUDA-graph-safe batched
        # gen path (set on the host in prepare(), so the captured forward indexes
        # the rolling windows through a tensor instead of a python dict lookup).
        self._req_to_slot = {}  # request_id -> slot index
        self._free_slots = deque()  # available slot indices
        self._batch_to_slot: Optional[torch.Tensor] = None  # [max_batch] long, cuda
        # Index of the throwaway "scratch" window row that absorbs padded /
        # unknown request IDs (set in ``_lazy_init`` to ``max_batch``); it is
        # never handed out through ``_free_slots``.
        self._scratch_slot = 0
        # Greedy target sampling from this rank's LM-head columns, set up after load.
        self._vocab_sharded_sampler: Optional["VocabShardedSampler"] = None
        # Fused target tokens cached by ``fused_target_head`` and consumed by ``_fused_accept``.
        self._fused_target_tokens: Optional[torch.Tensor] = None
        # Whether this replicated BF16 head can capture the temperature-only Gumbel-Max graph.
        self._supports_fused_target_gumbel: bool = False
        # Instance-owned key workspace for fused target verification (isolated from other streams).
        self._sm103_argmax_rows = 0
        self._fused_target_keys: Optional[torch.Tensor] = None
        self._retired_fused_target_keys: list[torch.Tensor] = []
        # The draft model of the last forward, boxed so it is not registered as a submodule, and the
        # back-fill projection forked in this forward (_fork_backfill_projection).
        self._prep_fork_model: tuple = ()
        self._prep_fork: Optional[tuple] = None

        # Confidence rows and the verify planner are allocated in ``_lazy_init``.
        self._init_confidence_state()

        # The generation draft path is the batched, host-sync-free
        # ``_draft_gen_block_batched`` + ``DSv4DSparkDraftModel.forward_batched`` +
        # ``dspark_attention_forward_batched``: it is correct in eager mode AND safe
        # to capture into the target's CUDA graph (DSpark is a one-engine drafter —
        # its worker forward runs inside that graph, so the draft path MUST be
        # capture-safe whenever ``cuda_graph_config`` is set).

        logger.info(
            f"DSv4DSparkWorker initialized with "
            f"use_separate_draft_kv_cache={use_separate_draft_kv_cache}"
        )

    def _batch_slot_buffer(self) -> Optional[torch.Tensor]:
        return self._batch_to_slot

    def reset_forward_hot_reload_state(self) -> None:
        """Drop every request's rolling window for a drained forward hot reload.

        Clears in place: captured graphs hold the window, slot-map and
        confidence tensor addresses. Called by the forward hot reload adapter
        (``pyexecutor/forward_hot_reload.py``) at a drained, synchronized boundary.
        """
        self._prep_fork = None
        self._fused_target_tokens = None
        draft_ref = getattr(self, "_draft_model_ref", None)
        draft_model = draft_ref() if draft_ref is not None else None
        take_next = getattr(draft_model, "take_next_new_tokens", None)
        if callable(take_next):
            take_next()
        if not self._win_inited:
            return
        self._req_to_slot.clear()
        self._free_slots = deque(range(self._scratch_slot))
        self._host_batch_to_slot = []
        self._batch_to_slot.fill_(self._scratch_slot)
        if self._kv_windows is not None:
            self._kv_windows.zero_()
        self._ctx_len.zero_()
        self._valid_len.zero_()
        self._position_initialized.zero_()
        self._reset_confidence_for_forward_hot_reload()

    @property
    def max_draft_len(self) -> int:
        return self.spec_config.max_draft_len

    def set_draft_model(self, draft_model) -> None:
        super().set_draft_model(draft_model)
        self._draft_model_ref = None if draft_model is None else weakref.ref(draft_model)

    def set_target_model(self, target_model: nn.Module) -> None:
        # The forked back-fill all-reduce spins until every rank joins it, and a MegaMoE kernel holds
        # every SM until its peers' kernels run: on one stream each, they could wait on each other.
        backend = getattr(getattr(target_model, "model_config", None), "moe_backend", None)
        self._forks_backfill = not str(backend).upper().startswith("MEGAMOE")

    def cache_derived_state(self) -> None:
        super().cache_derived_state()
        draft_model = None if self._draft_model_ref is None else self._draft_model_ref()
        # Reused greedy proposals read a head copy built here, after load, so that KV-cache sizing
        # accounts for it; rejection sampling never reuses them.
        prepare = getattr(draft_model, "prepare_greedy_proposals", None)
        if prepare is not None and not self.spec_config.use_rejection_sampling:
            prepare()

    def prepare_vocab_sharded_sampling(self, lm_head: nn.Module) -> None:
        """Exchange buffers for greedy target sampling from a column-parallel ``lm_head``, or, with
        ``enable_lm_head_tp_in_adp``, from attention DP's replicated BF16 head shared by the
        attention-DP ranks of a node (:class:`GroupShardedVerify`). Collective over the TP group."""
        from ..modules.embedding import LMHead
        from .group_sharded_sampling import GroupShardedVerify
        from .sharded_sampling import VocabShardedSampler

        # VocabShardedSampler.create (sharded_sampling.py) and GroupShardedVerify.create
        # (group_sharded_sampling.py) already return None under PP. Returning early here avoids
        # touching stripped LMHead weights on non-last PP stages and keeps
        # samples_fused_target_temperature symmetric (False) across all PP stages.
        if self.mapping is not None and self.mapping.has_pp():
            return
        if self._vocab_sharded_sampler is not None or not isinstance(lm_head, LMHead):
            return
        if lm_head.mapping.enable_attention_dp:
            spec, mapping = self.spec_config, lm_head.mapping
            if mapping.enable_lm_head_tp_in_adp:
                group_size = min(mapping.gpus_per_node, mapping.tp_size)
                # Only where target rows are sampled from shards (samples_from_vocab_shards) and every
                # rank keeps its draft length: the acceptance-rate gate can stop one rank alone. The
                # group head computes BF16 logits, so a head with another output dtype stays replicated.
                if not (
                    group_size not in (2, 4, 8)
                    or spec.use_rejection_sampling
                    or spec.enable_penalty
                    or (
                        spec.acceptance_rate_window_size
                        and spec.acceptance_rate_threshold is not None
                    )
                    or lm_head.output_dtype not in (None, torch.bfloat16)
                ):
                    self._vocab_sharded_sampler = GroupShardedVerify.create(
                        mapping, lm_head.weight, group_size, _GROUP_VERIFY_MAX_ROWS
                    )
                logger.info(
                    "DSpark verify head: "
                    + (f"groups of {group_size}" if self._vocab_sharded_sampler else "replicated")
                )
            self._supports_fused_target_gumbel = self._can_capture_fused_target_gumbel(lm_head)
            if self._supports_fused_target_gumbel:
                logger.info("DSpark verify head: fused Blackwell BF16 argmax/Gumbel-Max enabled")
            return
        if not (
            lm_head.tp_mode == TensorParallelMode.COLUMN
            and lm_head.gather_output
            and lm_head.tp_size > 1
        ):
            self._supports_fused_target_gumbel = self._can_capture_fused_target_gumbel(lm_head)
            if self._supports_fused_target_gumbel:
                logger.info("DSpark verify head: fused Blackwell BF16 argmax/Gumbel-Max enabled")
            return
        self._vocab_sharded_sampler = VocabShardedSampler.create(
            lm_head.mapping, lm_head.out_features, lm_head.num_embeddings
        )
        self._supports_fused_target_gumbel = self._can_capture_fused_target_gumbel(lm_head)

    def _supports_replicated_bf16_head(self, lm_head: nn.Module) -> bool:
        from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
        from ..modules.embedding import LMHead

        # Check pipeline stage first: non-last PP stages strip LMHead weights/bias via remove_weights.
        if self.mapping is not None and not self.mapping.is_last_pp_rank():
            return False
        if (
            not IS_CUTLASS_DSL_AVAILABLE
            or not isinstance(lm_head, LMHead)
            or lm_head.has_any_quant
            or lm_head.bias is not None
            or lm_head.lora is not None
            or lm_head.output_dtype not in (None, torch.bfloat16)
            or lm_head.tp_mode == TensorParallelMode.ROW
            or (lm_head.tp_mode == TensorParallelMode.COLUMN and lm_head.tp_size > 1)
        ):
            return False
        from ..kernels.blackwell.argmax_epilogue import supports_blackwell_fused_argmax

        weight = lm_head.weight
        return (
            supports_blackwell_fused_argmax(weight.device)
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and weight.data_ptr() % 16 == 0
            and weight.shape[0] >= lm_head.num_embeddings
            and weight.shape[1] % 8 == 0
        )

    def _can_capture_fused_target_gumbel(self, lm_head: nn.Module) -> bool:
        return (
            self._vocab_sharded_sampler is None
            and not self.spec_config.use_rejection_sampling
            and not self.spec_config.enable_penalty
            and self._supports_replicated_bf16_head(lm_head)
        )

    @property
    def samples_fused_target_temperature(self) -> bool:
        """Whether replicated temperature-only decode graphs should capture the fused Gumbel head."""
        return self._supports_fused_target_gumbel

    @property
    def group_verify(self) -> Optional["GroupShardedVerify"]:
        """The attention-DP group's sharded verify head, if this worker samples from one."""
        from .group_sharded_sampling import GroupShardedVerify

        sampler = self._vocab_sharded_sampler
        return sampler if isinstance(sampler, GroupShardedVerify) else None

    @property
    def samples_from_vocab_shards(self) -> bool:
        """Greedy and temperature-only rows are sampled from this rank's columns unless the
        drafts are drawn (rejection sampling) or the target logits penalized."""
        return (
            self._vocab_sharded_sampler is not None
            and not self.spec_config.use_rejection_sampling
            and not self.spec_config.enable_penalty
        )

    def takes_vocab_sharded_target_logits(self, attn_metadata, spec_metadata) -> bool:
        """Greedy and temperature-only fused-acceptance steps sample the target from this rank's
        LM-head columns."""
        from .sharded_sampling import MAX_ROWS

        self._fused_target_tokens = None
        if not self.samples_from_vocab_shards or not (
            spec_metadata.is_all_greedy_sample or spec_metadata.is_all_temperature_only
        ):
            return False
        rows = spec_metadata.gather_ids.shape[0]
        group = self.group_verify
        if group is not None:
            # Every member must take this path with the same rows: decode CUDA graphs only, whose
            # attention-DP ranks agreed on one batch and (by the group sync) one sampling variant.
            return (
                spec_metadata.is_cuda_graph
                and group.supports(rows, attn_metadata.all_rank_num_tokens)
                and _fused_accept_applies(self, attn_metadata, spec_metadata, rows)
            )
        return rows <= MAX_ROWS and _fused_accept_applies(self, attn_metadata, spec_metadata, rows)

    def takes_fused_target_head(
        self, lm_head: nn.Module, attn_metadata: Any, spec_metadata: SpecMetadata
    ) -> bool:
        """Whether this replicated BF16 verify step skips logits materialization via fused
        BF16 argmax (greedy) or exact Block-32/64 Gumbel-Max (temperature-only)."""
        self._fused_target_tokens = None
        if not self._supports_replicated_bf16_head(lm_head):
            return False
        weight = lm_head.weight
        gather_ids = spec_metadata.gather_ids
        if gather_ids is None:
            return False
        rows = gather_ids.shape[0]
        if rows <= 0 or not _fused_accept_applies(self, attn_metadata, spec_metadata, rows):
            return False
        is_greedy = bool(spec_metadata.is_all_greedy_sample)
        in_graph = bool(
            getattr(spec_metadata, "is_cuda_graph", False)
            or torch.cuda.is_current_stream_capturing()
        )
        # In CUDA-graph mode, only select Gumbel-Max when the graph key separates temperature-only
        # from advanced sampling so seeded/filtered batches can never replay a Gumbel-only graph.
        # In eager mode, any qualifying unseeded temperature-only batch may take the fused head.
        temp_only_flag = bool(
            spec_metadata.is_all_temperature_only
            or spec_metadata.temperature_only
            or (not in_graph and spec_metadata.local_all_temperature_only)
        )
        is_temp_only = (
            not is_greedy
            and temp_only_flag
            and not getattr(spec_metadata, "watermark_ready", False)
            and spec_metadata.temperatures is not None
            and spec_metadata.seeds is not None
            and spec_metadata.offsets is not None
        )
        if not (is_greedy or is_temp_only):
            return False
        if torch.cuda.is_current_stream_capturing():
            from ..kernels.blackwell.argmax_epilogue import is_bf16_argmax_ready

            if (
                self._fused_target_keys is None
                or self._fused_target_keys.device != weight.device
                or self._fused_target_keys.numel() < rows
                or (
                    (is_temp_only or rows > self._sm103_argmax_rows)
                    and not is_bf16_argmax_ready(
                        rows, lm_head.num_embeddings, weight.device, gumbel=is_temp_only
                    )
                )
            ):
                return False
        return True

    def prewarm_fused_heads(
        self, lm_head: nn.Module, max_rows: int, max_requests: Optional[int] = None
    ) -> int:
        """Pre-compile reachable Blackwell fused verify and K=1 draft kernels up to capacity."""
        if max_rows <= 0:
            return 0
        compiled = 0
        group = self.group_verify
        if group is not None:
            try:
                compiled += group.prewarm_fused_argmax(max_rows)
            except Exception as e:
                logger.warning(f"GroupShardedVerify fused argmax prewarm skipped: {e}")
        draft_model = None if self._draft_model_ref is None else self._draft_model_ref()
        prewarm_k1 = getattr(draft_model, "prewarm_greedy_proposals", None)
        if (
            callable(prewarm_k1)
            and not self.return_confidence
            and not self.spec_config.use_rejection_sampling
            and self.guided_decoder is None
            and self._d2t is None
            and self.mapping is not None
            and (
                self.mapping.enable_attention_dp
                or (self.mapping.pp_size == 1 and self.mapping.cp_size == 1)
            )
        ):
            try:
                compiled += prewarm_k1(max_rows if max_requests is None else max_requests)
            except Exception as e:
                logger.warning(f"Fused K=1 draft head prewarm skipped: {e}")
        if not self._supports_replicated_bf16_head(lm_head) or self.spec_config.enable_penalty:
            return compiled
        from ..kernels.blackwell.argmax_epilogue import (
            bf16_argmax_bucket_rows,
            bf16_head_argmax,
            bf16_head_gumbel,
            is_bf16_argmax_ready,
        )

        weight = lm_head.weight
        device = weight.device
        vocab = lm_head.num_embeddings
        hidden = weight.shape[1]
        reps = bf16_argmax_bucket_rows(max_rows, vocab)
        if not reps:
            return compiled
        key_buf = self._ensure_fused_target_keys(max_rows, device)
        modes = [False]
        if not self.spec_config.use_rejection_sampling:
            modes.append(True)
        with torch.cuda.device(device):
            for is_gumbel in modes:
                try:
                    for rep_m in reps:
                        if is_bf16_argmax_ready(rep_m, vocab, device, gumbel=is_gumbel):
                            continue
                        x_zero = torch.zeros((rep_m, hidden), dtype=torch.bfloat16, device=device)
                        if is_gumbel:
                            temps = torch.ones((rep_m,), dtype=torch.float32, device=device)
                            seeds = torch.zeros((rep_m,), dtype=torch.int64, device=device)
                            offsets = torch.zeros((rep_m,), dtype=torch.int64, device=device)
                            bf16_head_gumbel(
                                x_zero,
                                weight,
                                temps,
                                seeds,
                                offsets,
                                valid_n=vocab,
                                keys=key_buf,
                            )
                        else:
                            bf16_head_argmax(x_zero, weight, valid_n=vocab, keys=key_buf)
                        compiled += 1
                except Exception as e:
                    mode_name = "gumbel" if is_gumbel else "argmax"
                    logger.warning(f"DSpark fused {mode_name} prewarm skipped: {e}")
        return compiled

    def _ensure_fused_target_keys(self, rows: int, device: torch.device) -> torch.Tensor:
        keys = self._fused_target_keys
        if keys is None or keys.device != device or keys.numel() < rows:
            prev = keys.numel() if (keys is not None and keys.device == device) else 0
            if keys is not None:
                self._retired_fused_target_keys.append(keys)
            cap = max(rows, prev * 2, 4096)
            keys = self._fused_target_keys = torch.zeros((cap,), dtype=torch.int64, device=device)
        return keys

    def fused_target_head(
        self, lm_head: nn.Module, spec_metadata: SpecMetadata
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return a callable that computes BF16 target tokens in the GEMM epilogue with zero
        logits writeback and caches them for :meth:`_fused_accept`.

        Contract: the caller's ``logits_processor`` must invoke the returned callable once on a
        2-D ``[rows, hidden]`` tensor and return its output untouched (no post-projection edits
        such as soft-capping or logit multipliers).
        """
        gather_ids = spec_metadata.gather_ids
        assert gather_ids is not None
        rows = gather_ids.shape[0]
        is_temp_only = not spec_metadata.is_all_greedy_sample
        if is_temp_only:
            seeds, offsets = self._rng_state_per_token(spec_metadata, rows)
            seeds = seeds.contiguous()
            offsets = offsets.contiguous()
            assert spec_metadata.temperatures is not None
            temps = spec_metadata.temperatures[:rows].contiguous()
        else:
            temps = seeds = offsets = None

        def _head_fn(normalized: torch.Tensor) -> torch.Tensor:
            from ..kernels.blackwell.argmax_epilogue import (
                bf16_head_argmax,
                bf16_head_gumbel,
                supports_bf16_argmax_head,
            )

            valid_n = lm_head.num_embeddings
            if (
                normalized.dim() != 2
                or normalized.shape[0] != rows
                or not supports_bf16_argmax_head(
                    rows, valid_n, normalized.shape[1], normalized, lm_head.weight
                )
            ):
                self._fused_target_tokens = None
                return lm_head(normalized)
            key_buf = self._ensure_fused_target_keys(rows, lm_head.weight.device)
            if is_temp_only:
                tokens = bf16_head_gumbel(
                    normalized,
                    lm_head.weight,
                    temps,
                    seeds,
                    offsets,
                    valid_n=valid_n,
                    keys=key_buf,
                )
            elif rows <= self._sm103_argmax_rows:
                from ..kernels.blackwell.argmax_epilogue import (
                    _ensure_bf16_aligned,
                    argmax_tokens_from_keys,
                )

                torch.ops.trtllm.bf16_head_argmax_keys_sm103(
                    _ensure_bf16_aligned(normalized), lm_head.weight, valid_n, 0, key_buf
                )
                tokens = argmax_tokens_from_keys(key_buf[:rows])
            else:
                tokens = bf16_head_argmax(normalized, lm_head.weight, valid_n=valid_n, keys=key_buf)
            self._fused_target_tokens = tokens
            return normalized.new_empty((rows, 0))

        return _head_fn

    def vocab_sharded_head(self, lm_head: nn.Module, spec_metadata):
        """With a group verify head, its logits: this rank's slice of the vocabulary for the rows of
        every member, gathered with their sampling parameters."""
        group = self.group_verify
        if group is None:
            return super().vocab_sharded_head(lm_head, spec_metadata)
        params = (None, None, None)
        if spec_metadata.is_all_temperature_only:
            rows = spec_metadata.gather_ids.shape[0]
            seeds, offsets = self._rng_state_per_token(spec_metadata, rows)
            params = (spec_metadata.temperatures[:rows], seeds, offsets)
        return lambda normalized: group.logits(normalized, *params)

    def _publish_position_ceiling(self, draft_model, attn_metadata, block_size: int) -> None:
        """Size the drafter's RoPE table from the runtime bound, and bound positions by it.

        Runs on EVERY forward, not once behind ``_win_inited``. The first forward can
        land on a KV-estimation probe manager whose ``max_seq_len`` is below the real
        one, and a table pinned to that probe would index out of range for the rest
        of the process; ``DFlashWorker._lazy_init_ctx_buffers`` re-publishes for that
        reason. Grows only, and the table cache is keyed on the cap.

        Two bounds exist and neither dominates: ``attn_metadata`` carries the KV
        manager's ``max_seq_len`` while ``_freqs_cap`` carries the user's, and
        ``DummyRequestFactory.create_cuda_graph_warmup_request`` sizes its dummy
        request at whichever is larger. Covering both is what keeps warmup off
        the end of the table.
        """
        inner_model = getattr(draft_model, "dspark_model", None) or draft_model
        config_cap = int(getattr(inner_model, "_freqs_cap", 0) or 0)
        # _freqs_cap is max_seq_len + block_size + 2; undo that so the config
        # bound and the KV manager's go through one formula.
        config_ctx = max(0, config_cap - block_size - 2)
        max_ctx = getattr(attn_metadata, "max_seq_len", None)
        if max_ctx is not None:
            ceiling = max(
                _dspark_position_ceiling(
                    max(int(max_ctx), config_ctx), block_size, self.max_draft_len
                ),
                int(getattr(inner_model, "_runtime_position_ceiling", 0) or 0),
            )
            draft_model._runtime_position_ceiling = ceiling
            if inner_model is not draft_model:
                inner_model._runtime_position_ceiling = ceiling
        # Largest absolute position the block drafter may hold: forward_batched
        # gathers ``freqs[start_pos + block_size]`` and the interim back-fill
        # ``freqs[old + block_size]``, so keep one block of headroom.
        table_len = int(getattr(inner_model, "_runtime_position_ceiling", 0) or config_cap)
        self._position_cap = (table_len - 1 - block_size) if table_len else None

    def _allocate_context_storage(
        self, rows: int, stages: int, window: int, head_dim: int
    ) -> torch.Tensor | None:
        return torch.zeros((rows, stages, window, head_dim), dtype=torch.bfloat16, device="cuda")

    def _lazy_init(self, draft_model, spec_metadata, attn_metadata=None) -> None:
        block_size = int(draft_model.block_size)
        if block_size != self.max_draft_len:
            raise ValueError(
                "DSpark draft model block_size must equal worker max_draft_len; "
                f"got block_size={block_size} and max_draft_len={self.max_draft_len}"
            )

        self._publish_position_ceiling(draft_model, attn_metadata, block_size)

        if not self._win_inited:
            # Allocated once and reused for every later batch shape, so the
            # slots span the executor's whole seq-slot pool, which already
            # counts requests paused in place by GEN slot preemption and, under
            # pipeline parallelism or overlap headroom, more than one
            # micro-batch. max_num_requests is no bound: it is the captured
            # bucket on CUDA graph metadata.
            num_slots = spec_metadata.num_seq_slots
            self._output_verify_lens = torch.empty(num_slots, dtype=torch.int32, device="cuda")
            num_stages = draft_model.num_stages
            self._win = int(draft_model._attn_params["window_size"])
            head_dim = int(draft_model._attn_params["head_dim"])

            # Real requests occupy slots ``[0, num_slots)``; one extra "scratch"
            # row at index ``num_slots`` absorbs padded / unknown request IDs (CUDA-graph
            # padding, ADP idle requests, or disagg seed forwards that arrive without
            # a real request id) so they can never overwrite a live request's rolling
            # window. Previously such IDs aliased to slot 0 and corrupted whichever
            # real request occupied it. The scratch row is never handed out through
            # ``_free_slots`` and its contents are throwaway.
            self._scratch_slot = num_slots
            num_rows = num_slots + 1

            # Both CUDA-graph padding variants, each with K+1 runtime widths,
            # use ``[CUDA_GRAPH_DUMMY_REQUEST_ID - 2*(K+1) + 1,
            # CUDA_GRAPH_DUMMY_REQUEST_ID]``, where K is the physical draft cap,
            # while real request ids start at ``max_batch_size`` and grow, so a simple
            # floor cleanly separates them. Together with ``ATTENTION_DP_DUMMY_REQUEST_ID``
            # (0) these dummies must route to the scratch row (see ``prepare()``) and
            # never consume a real slot. Imported lazily to break the
            # dspark -> cuda_graph_runner -> speculative.utils -> dspark import cycle.
            from ..pyexecutor.cuda_graph_runner import CUDA_GRAPH_DUMMY_REQUEST_ID

            self._graph_dummy_id_floor = (
                CUDA_GRAPH_DUMMY_REQUEST_ID - 2 * (self.max_draft_len + 1) + 1
            )

            self._kv_windows = self._allocate_context_storage(
                num_rows, num_stages, self._win, head_dim
            )
            self._ctx_len = torch.zeros(num_rows, dtype=torch.long, device="cuda")
            self._valid_len = torch.zeros(num_rows, dtype=torch.long, device="cuda")
            self._position_initialized = torch.zeros(num_rows, dtype=torch.bool, device="cuda")
            self._batch_to_slot = torch.full(
                (num_slots,), self._scratch_slot, dtype=torch.long, device="cuda"
            )
            # The prefix of _batch_to_slot that prepare() last wrote.
            self._host_batch_to_slot = []
            if self.return_confidence:
                # Request slots plus the scratch row; the neutral row follows.
                self._allocate_confidence_state(draft_model, num_rows, block_size)
            self._free_slots = deque(range(num_slots))
            self._req_to_slot = {}
            if self._kv_windows is not None:
                logger.info(
                    f"DSpark: allocated rolling KV windows "
                    f"[{num_rows}, {num_stages}, {self._win}, {head_dim}] "
                    f"({num_slots} request slots + 1 scratch row)"
                )
            else:
                logger.info(f"DSpark: initialized {num_slots} managed-page request slots")
            # Buffer state is complete independently of CuTe DSL prewarming.
            # A failed prewarm must not cause the next forward to recreate the
            # windows or reset the live slot maps.
            self._win_inited = True

        if self._kv_windows is None or self._attention_warmup_attempted:
            return

        # Prewarm the same self-JIT ops used by production before CUDA graph
        # capture. This is best-effort inside the named warmup entry; the ops
        # remain able to compile themselves on a later eager first use.
        from ..cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

        if IS_CUTLASS_DSL_AVAILABLE:
            from ..custom_ops.dspark_attention_custom_op import (
                is_dsv4_dspark_attention_config_supported,
                warmup_fused_dsv4_dspark_attention,
            )

            if is_dsv4_dspark_attention_config_supported(
                block_size,
                int(draft_model._attn_params["n_heads"]),
                int(draft_model._attn_params["head_dim"]),
                int(draft_model._attn_params["window_size"]),
            ):
                warmup_fused_dsv4_dspark_attention(
                    block_size,
                    eps=float(draft_model._attn_params["eps"]),
                    num_heads=int(draft_model._attn_params["n_heads"]),
                )
        self._attention_warmup_attempted = True

    def _assign_slot(self, req_id: int, reset: bool, resets: Optional[list] = None) -> int:
        """Get (or refresh) the slot for a request; reset clears its window.

        With ``resets``, a newly assigned slot is appended to it for the caller to clear.
        """
        if reset and req_id in self._req_to_slot:
            old = self._req_to_slot.pop(req_id)
            self._clear_slot(old)
            self._free_slots.append(old)
        if req_id not in self._req_to_slot:
            if not self._free_slots:
                raise RuntimeError(
                    "DSpark has no free rolling-window slots for request "
                    f"{req_id}: all {len(self._req_to_slot)} slots of the executor's "
                    "seq-slot pool are in use; increase max_batch_size"
                )
            slot = self._free_slots.popleft()
            self._req_to_slot[req_id] = slot
            if resets is not None:
                resets.append(slot)
            else:
                self._clear_slot(slot)
            # The first scheduling decision of a recycled slot verifies the full block.
            self._reset_confidence_row(slot)
        return self._req_to_slot[req_id]

    def _clear_slot(self, slot: int) -> None:
        """Zero a slot's window and decode state with in-place fills.

        ``tensor[slot] = 0`` would be a blocking H2D copy that drains the overlap scheduler.
        """
        self._ctx_len[slot].zero_()
        self._valid_len[slot].zero_()
        self._position_initialized[slot].zero_()
        if self._kv_windows is not None:
            self._kv_windows[slot].zero_()

    def _seed_context_windows(
        self,
        draft_model,
        spec_metadata: "DSparkSpecMetadata",
        attn_metadata,
        position_ids: torch.Tensor,
        total_target_tokens: int,
    ) -> None:
        """Seed context chunks using their absolute positions.

        A request can arrive in multiple prefill chunks. Only its first chunk
        starts at position zero and resets the persistent rolling window;
        continuation chunks append to the same request slot.
        """
        captured = spec_metadata.get_hidden_states(total_target_tokens)
        capture_lens = getattr(spec_metadata, "context_capture_lens", None)
        if capture_lens is not None and len(capture_lens) != attn_metadata.num_contexts:
            raise ValueError("DSpark capture lengths must match the context requests")
        flat_position_ids = position_ids.reshape(-1)
        context_offset = 0
        for i in range(attn_metadata.num_contexts):
            chunk_len = int(attn_metadata._seq_lens[i])
            capture_len = chunk_len if capture_lens is None else capture_lens[i]
            if not 0 <= capture_len <= chunk_len:
                raise ValueError("DSpark capture length must be a suffix of its context chunk")
            chunk_positions = flat_position_ids[context_offset : context_offset + chunk_len].long()
            if chunk_len == 0:
                context_offset += chunk_len
                continue

            req_id = spec_metadata.request_ids[i]
            first_position = int(chunk_positions[0].item())
            slot = self._assign_slot(req_id, reset=first_position == 0)
            self._ctx_len[slot] = chunk_positions[-1] + 1
            self._position_initialized[slot] = True

            if captured is not None and capture_len:
                self._valid_len[slot] = torch.clamp(
                    self._valid_len[slot] + capture_len, max=self._win
                )
                keep = min(self._win, capture_len)
                hidden = captured[context_offset + chunk_len - keep : context_offset + chunk_len]
                # A prompt token at absolute position p is stored in frame p+1,
                # matching the generation path's start_pos convention.
                window_positions = chunk_positions[-keep:] + 1
                draft_model.write_context_windows(hidden, window_positions, self._kv_windows[slot])
            context_offset += chunk_len

    def _advance_generation_state(
        self,
        slots: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        position_ids: torch.Tensor,
        gen_start: int,
        num_rows: int,
    ) -> tuple[torch.Tensor, ...]:
        """Bootstrap and advance per-slot decode state without host synchronization.

        One launch resets the scratch slot (many padding / ADP-idle rows share it
        within a single forward, so its position has to restart from the input
        positions rather than accumulate across capture shapes), advances every
        slot and derives the draft block inputs; see ``dspark_generation_prepare``.
        Positions are bounded by ``_position_cap`` inside the graph because
        prepare() cannot tell a synthetic warmup request from a real one.
        """
        from ..attention.kernels.blackwell.dspark.generation_prepare import (
            dspark_generation_prepare,
        )

        return dspark_generation_prepare(
            accepted_tokens,
            num_accepted_tokens,
            position_ids,
            slots,
            self._ctx_len,
            self._valid_len,
            self._position_initialized,
            gen_start=gen_start,
            num_rows=num_rows,
            scratch_slot=self._scratch_slot,
            draft_len=self.max_draft_len,
            window=self._win,
            position_cap=self._position_cap,
        )

    def _advance_unprepared_generation_state(
        self,
        spec_metadata: DSparkSpecMetadata,
        slots: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        position_ids: torch.Tensor,
        gen_start: int,
        num_rows: int,
    ) -> tuple[torch.Tensor, ...]:
        """Advance draft history when acceptance did not prepare it."""
        qo_indptr = spec_metadata.qo_indptr
        if spec_metadata.verify_lens is not None and qo_indptr is not None:
            base = gen_start + qo_indptr[: slots.shape[0]].to(device=slots.device, dtype=torch.long)
            return self._advance_ragged_generation_state(
                slots, accepted_tokens, num_accepted_tokens, position_ids, base, num_rows
            )
        return self._advance_generation_state(
            slots, accepted_tokens, num_accepted_tokens, position_ids, gen_start, num_rows
        )

    def _advance_ragged_generation_state(
        self,
        slots: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        position_ids: torch.Tensor,
        base: torch.Tensor,
        num_rows: int,
    ) -> tuple[torch.Tensor, ...]:
        """``_advance_generation_state`` for requests whose target rows start at ``base`` ``[G]``.

        Graph-padding rows own only scratch state and may lie beyond the captured
        token extent, so they read row 0; an invalid real-request offset must not
        silently read another row.
        """
        scratch = self._scratch_slot
        self._ctx_len[scratch].zero_()
        self._valid_len[scratch].zero_()
        self._position_initialized[scratch].zero_()
        nacc = num_accepted_tokens.long()
        gidx = nacc - 1  # index of the bonus within each verified prefix
        bonus = accepted_tokens.gather(1, gidx.unsqueeze(1)).squeeze(1).long()
        is_scratch = slots == scratch
        base = torch.where(is_scratch, torch.zeros_like(base), base)
        main_rows = torch.where(is_scratch, torch.zeros_like(base), base + gidx)
        input_positions = position_ids.index_select(0, base).long()
        old = torch.where(self._position_initialized[slots], self._ctx_len[slots], input_positions)
        start_pos = old + nacc
        if self._position_cap is not None:
            old = torch.clamp(old, max=self._position_cap)
            start_pos = torch.clamp(start_pos, max=self._position_cap)
        self._ctx_len[slots] = start_pos
        self._valid_len[slots] = torch.clamp(self._valid_len[slots] + nacc, max=self._win)
        self._position_initialized[slots] = torch.ones_like(slots, dtype=torch.bool)
        j = torch.arange(self.max_draft_len, device=slots.device)
        interim_rows = (base.unsqueeze(1) + j).clamp(min=0, max=num_rows - 1)
        interim_pos = old.unsqueeze(1) + 1 + j
        interim_valid = j < (nacc.unsqueeze(1) - 1)
        return (
            bonus,
            main_rows,
            start_pos,
            self._valid_len[slots],
            interim_rows,
            interim_pos,
            interim_valid,
        )

    def _fused_accept(
        self,
        logits: torch.Tensor,
        attn_metadata,
        spec_metadata: "DSparkSpecMetadata",
        vocab_sharded: bool = False,
        prepare: Optional[tuple] = None,
    ):
        """``sample_and_accept_draft_tokens`` through ``dspark_strict_accept`` (which also takes
        the greedy argmax), or None where it does not apply (``_fused_accept_applies``).

        With ``vocab_sharded`` the logits are this rank's LM-head columns. With ``prepare``
        (``(position_ids, num_rows)`` of the step) the same launch also runs
        ``_advance_generation_state``, whose results follow the acceptance's.
        """
        fused_tokens = getattr(self, "_fused_target_tokens", None)
        if fused_tokens is not None:
            self._fused_target_tokens = None
        num_gens = attn_metadata.num_seqs
        K = spec_metadata.runtime_draft_len
        # A group's slice holds the rows of every member of the group.
        group = self.group_verify if vocab_sharded else None
        rows = logits.shape[0] // group.group_size if group is not None else logits.shape[0]
        if (
            not _fused_accept_applies(self, attn_metadata, spec_metadata, rows)
            or not logits.is_cuda
            or logits.dim() != 2
        ):
            return None
        from ..attention.kernels.blackwell.dspark.generation_prepare import (
            dspark_accept_prepare,
            dspark_strict_accept,
        )

        device = logits.device
        draft_tokens = self._reshape_draft_tokens_for_accept(spec_metadata, num_gens, device)
        if fused_tokens is not None and logits.shape[1] == 0 and not vocab_sharded:
            target_tokens = fused_tokens
        elif group is not None:
            target_tokens = group.sample(logits)
        elif vocab_sharded and spec_metadata.is_all_temperature_only:
            seeds, offsets = self._rng_state_per_token(spec_metadata, rows)
            target_tokens = self._vocab_sharded_sampler.sample(
                logits, spec_metadata.temperatures[:rows], seeds, offsets
            )
        elif vocab_sharded:
            target_tokens = self._vocab_sharded_sampler.sample(logits)
        elif spec_metadata.is_all_greedy_sample and logits.stride(1) == 1:
            target_tokens = logits
        else:
            target_tokens = self._sample_tokens_for_batch(logits, spec_metadata, 0, num_gens)
            target_tokens = target_tokens.reshape(-1).contiguous()
        # Compile the forced specialization during graph warmup, but still
        # return natural counts and leave the first RNG draw for replay.
        params = _force_accept_params(self, K, None, device)
        force_base, force_frac = None, 0.0
        warmup_force = False
        if params is not None:
            force_base, _, force_frac = params
            warmup_force = (
                spec_metadata.is_cuda_graph and not torch.cuda.is_current_stream_capturing()
            )
            if force_frac > 0.0 and not warmup_force:
                self._force_accept_rng_counter += 1
        force = dict(
            warmup_force=warmup_force,
            force_base=force_base,
            force_frac=force_frac,
            real_draft_rows=_real_draft_rows(spec_metadata, num_gens),
            rng_pool=self._force_accept_rng_pool,
            rng_counter=self._force_accept_rng_counter,
            rng=(
                _FORCE_ACCEPT_RNG_COUNTER_STRIDE,
                _FORCE_ACCEPT_RNG_SLOT_STRIDE,
                _FORCE_ACCEPT_RNG_POOL_SIZE - 1,
            ),
        )
        if prepare is None:
            return dspark_strict_accept(target_tokens, draft_tokens, **force)
        position_ids, num_rows = prepare
        return dspark_accept_prepare(
            target_tokens,
            draft_tokens,
            position_ids.reshape(-1),
            self._batch_to_slot[:num_gens],
            self._ctx_len,
            self._valid_len,
            self._position_initialized,
            gen_start=attn_metadata.num_ctx_tokens,
            num_rows=num_rows,
            scratch_slot=self._scratch_slot,
            window=self._win,
            position_cap=self._position_cap,
            **force,
        )

    def _prepare_next_new_tokens(
        self,
        accepted_tokens,
        next_draft_tokens,
        batch_indices_cuda,
        batch_size,
        num_accepted_tokens,
    ):
        """The base class's result, in one launch (``dspark_next_new_tokens``) for drafts one warp
        covers."""
        if next_draft_tokens.shape[-1] > _ONE_WARP_MAX_DRAFT_LEN:
            return super()._prepare_next_new_tokens(
                accepted_tokens,
                next_draft_tokens,
                batch_indices_cuda,
                batch_size,
                num_accepted_tokens,
            )
        from ..attention.kernels.blackwell.dspark.generation_prepare import dspark_next_new_tokens

        return dspark_next_new_tokens(
            accepted_tokens, next_draft_tokens, batch_indices_cuda, num_accepted_tokens
        )

    def _can_reuse_draft_tokens(self, draft_model, spec_metadata: "DSparkSpecMetadata") -> bool:
        """Reuse the draft's greedy proposals unless rejection sampling draws the drafts.

        Without it only the target samples, so greedy and sampled batches alike draft the
        argmax of the corrected logits: the tokens the draft's Markov chain proposed.
        """
        return (
            (
                self.mapping.enable_attention_dp
                or (self.mapping.pp_size == 1 and self.mapping.cp_size == 1)
            )
            and self.guided_decoder is None
            and self._d2t is None
            and not spec_metadata.use_rejection_sampling
            and draft_model.supports_greedy_token_reuse
        )

    def _can_backfill_main_kv(self, draft_model) -> bool:
        return is_blackwell_datacenter()

    def _fork_backfill_projection(
        self, spec_metadata: "DSparkSpecMetadata", num_tokens: int
    ) -> None:
        """Start the draft step's captured-row projection on a side stream once the target has
        written its last captured layer.

        In a generation-only step the projection of every captured row (``main_proj`` K-slice,
        its all-reduce with ``main_norm``, the back-fill ``wkv`` of the intermediate rows) does not
        depend on the acceptance, so it runs under the rest of the target forward, the LM head and
        the acceptance, its all-reduce on a workspace of its own. The decision reads only values
        every TP rank shares; :meth:`_draft_gen_block_batched` takes the result when its rows are
        these.
        """
        self._join_prep_fork()
        if not self._prep_fork_model or not self._forks_backfill or not do_multi_stream():
            return
        draft_model = self._prep_fork_model[0]
        num_gens = spec_metadata.num_generations
        width = spec_metadata.runtime_draft_len + 1
        if (
            # The draft step back-fills max_draft_len rows per request, so only
            # a full-length window projects exactly the rows it takes.
            spec_metadata.runtime_draft_len != self.max_draft_len
            or spec_metadata.is_ragged_verify
            or spec_metadata.request_ids is None
            or len(spec_metadata.request_ids) != num_gens
            or num_gens * width != num_tokens
        ):
            return
        captured = spec_metadata.get_hidden_states(num_tokens)
        if captured is None or not draft_model.forks_backfill(captured, num_gens, width):
            return
        side = private_stream(captured.device.index, "dspark_prep_fork")
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            rows = torch.arange(num_tokens, device=captured.device).view(num_gens, width)
            if self._can_backfill_main_kv(draft_model):
                main_x, kv = draft_model.project_backfill_rows(captured, rows, all_rows=True)
            else:
                main_x, kv = draft_model.project_backfill_rows(captured, rows)
            done = torch.cuda.Event()
            done.record(side)
        self._prep_fork = (spec_metadata, num_gens, width, main_x, kv, done)

    def _join_prep_fork(self) -> None:
        """Make the current stream wait for a pending forked projection and drop it."""
        fork = self._prep_fork
        if fork is not None:
            self._prep_fork = None
            torch.cuda.current_stream().wait_event(fork[5])
            for tensor in fork[3:5]:
                tensor.record_stream(torch.cuda.current_stream())

    def _take_prep_fork(
        self,
        spec_metadata: "DSparkSpecMetadata",
        gen_start: int,
        stride: int,
        num_gens: int,
        num_captured: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """The forked ``(main_x, kv)``, joined, if it covers this draft step's captured rows: a
        step starting at ``gen_start`` with ``stride`` rows per request of ``num_gens`` requests."""
        fork = self._prep_fork
        if fork is None or fork[0] is not spec_metadata:
            return None
        _, gens, width, main_x, kv, _ = fork
        if gen_start != 0 or stride != width or num_gens != gens or num_captured < gens * width:
            return None
        self._join_prep_fork()
        return main_x, kv

    def _draft_gen_block_batched(
        self,
        draft_model,
        spec_metadata: "DSparkSpecMetadata",
        attn_metadata,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        total_target_tokens: int,
        position_ids: torch.Tensor,
        all_rank_num_tokens: Optional[List[int]] = None,
        return_tokens: bool = False,
        prepared: Optional[tuple] = None,
        next_tokens: bool = False,
    ) -> Optional[torch.Tensor]:
        """CUDA-graph-safe batched gen draft (all gen requests in one forward).

        Free of host syncs and data-dependent shapes: per-request quantities
        (``nacc``, the bonus, ``main_hidden``, ``start_pos``, the multi-accept
        back-fill) are gathered as tensors, slots come from the host-built
        ``_batch_to_slot`` mirror, and the backbone runs once via
        ``DSv4DSparkDraftModel.forward_batched``. Returns the per-position corrected
        block logits ``[num_gens, K, vocab]`` (or ``None`` when there is nothing to
        draft); the worker feeds them to ``SpecWorkerBase.sample_draft_tokens``.
        With ``return_tokens``, returns the model's greedy ``[num_gens, K]``
        int32 proposals instead; the caller must first check sampler eligibility.
        Confidence truncation stays disabled — the full block is proposed. When
        enabled, fixed-shape confidence scores are stored separately for
        verification scheduling; they never truncate the proposal.
        ``prepared`` is ``_advance_generation_state``'s result when the acceptance launch ran it.
        ``next_tokens``: a fused Markov chain writes the next inputs too (``take_next_new_tokens``).
        """
        num_gens = batch_size - num_contexts

        if num_gens == 0:
            return None
        captured = spec_metadata.get_hidden_states(total_target_tokens)
        if captured is None:
            raise RuntimeError(
                "DSpark generation requires captured target hidden states; "
                "check target_layer_ids and the target model's capture hooks. "
                "Refusing to substitute zero draft tokens for a missing capture buffer."
            )

        # gen-only graph batches have num_ctx_tokens == 0; mixed eager batches put
        # the gen tokens after the context tokens.
        gen_start = attn_metadata.num_ctx_tokens
        slots = self._batch_to_slot[num_contexts:batch_size]  # [G]
        # Bootstrap iterations can process one target token per request, while
        # normal speculative verification processes K+1. Use the actual accepted
        # row width to index both captured hidden states and position IDs.
        # A disaggregated generation worker never sees prompt prefill, so a new
        # slot has no absolute decode position. Bootstrap it once from the first
        # target input position; locally-prefilled and existing slots keep their
        # monotonically advanced position.
        if prepared is None:
            prepared = self._advance_unprepared_generation_state(
                spec_metadata,
                slots,
                accepted_tokens[num_contexts:batch_size],
                num_accepted_tokens[num_contexts:batch_size],
                position_ids.reshape(-1),
                gen_start,
                captured.shape[0],
            )
        bonus, main_rows, start_pos, valid_len, interim_rows, interim_pos, interim_valid = prepared
        # Fixed-size ([G, K]) masked back-fill of the intermediate accepted tokens
        # (everything but the bonus) into the rolling window — same frames as the
        # eager path (old+1 .. old+nacc-1), with j >= nacc-1 masked out. The back-fill
        # rows and the bonus row are projected in one GEMM.
        K = interim_rows.shape[1]
        fork = self._take_prep_fork(
            spec_metadata, gen_start, accepted_tokens.shape[1], num_gens, captured.shape[0]
        )
        windows_ready = None
        main_kv_written = False
        window_write_stream = None
        try:
            if fork is not None:
                # Projected on the side stream: request g's interim rows are its first K rows.
                main_x, kv = fork
                if kv.shape[1] > K:
                    # The fork projected all rows: the bonus rows' frames are back-filled too.
                    from .dspark_backfill_inputs import ring_main_kv_backfill_inputs

                    main = torch.cuda.current_stream()
                    side = private_stream(kv.device.index, "dspark_prep_fork")
                    draft_model.dspark_model._dspark_freqs_table(start_pos.device)
                    window_write_stream = side
                    side.wait_stream(main)
                    for tensor in (num_accepted_tokens, start_pos, slots, kv, main_x, main_rows):
                        tensor.record_stream(side)
                    with torch.cuda.stream(side):
                        positions, valid, bonus_x = ring_main_kv_backfill_inputs(
                            start_pos,
                            num_accepted_tokens[num_contexts:batch_size],
                            main_rows,
                            main_x.flatten(0, 1),
                            kv.shape[1],
                        )
                        draft_model.write_context_windows_batched(
                            None, positions, slots, valid, self._kv_windows, kv=kv
                        )
                        windows_ready = torch.cuda.Event()
                        windows_ready.record(side)
                    bonus_x.record_stream(main)
                    main_kv_written = True
                else:
                    draft_model.write_context_windows_batched(
                        None, interim_pos, slots, interim_valid, self._kv_windows, kv=kv
                    )
                    # index_select: a vectorized gather; advanced indexing runs the generic kernel.
                    bonus_x = main_x.flatten(0, 1).index_select(0, main_rows)
            else:
                row_index = torch.cat((interim_rows, main_rows.unsqueeze(1)), dim=1)
                projected = draft_model.project_captured_rows(
                    captured, row_index
                )  # [G, K + 1, hidden]
                draft_model.write_context_windows_batched(
                    None,
                    interim_pos,
                    slots,
                    interim_valid,
                    self._kv_windows,
                    main_x=projected[:, :K],
                )
                bonus_x = projected[:, K]

            # Keep the full padded generation batch and all window updates in either
            # path. Token reuse bypasses only corrected-logit collection and sampling.
            draft_output = draft_model.forward_batched(
                None,
                bonus,
                start_pos,
                kv_windows=self._kv_windows,
                slots=slots,
                valid_len=valid_len,
                temperature=0.0,
                return_confidence=self.return_confidence,
                return_logits=not return_tokens,
                all_rank_num_tokens=all_rank_num_tokens,
                main_x=bonus_x,
                next_tokens=next_tokens and return_tokens,
                windows_ready=windows_ready,
                main_kv_written=main_kv_written,
            )
        except BaseException:
            # A failed eager forward may leave the worker alive before stage zero
            # has joined the window writer. Drain it before slots can be reused.
            if window_write_stream is not None and not torch.cuda.is_current_stream_capturing():
                window_write_stream.synchronize()
            raise
        confidence = draft_output[1]
        if confidence is not None:
            self._store_confidence(slots, confidence)
        return draft_output[0].to(torch.int32) if return_tokens else draft_output[2]

    def _snapshot_persistent_state(self) -> tuple:
        """Copies of the state a forward advances, for a warmup pass to put back."""
        return (
            self._ctx_len.clone(),
            self._valid_len.clone(),
            self._position_initialized.clone(),
            None if self._kv_windows is None else self._kv_windows.clone(),
            # The confidence buffer is persistent state too; warmup scores
            # must not reach the verification planner.
            self._snapshot_confidence(),
        )

    def _restore_persistent_state(self, saved: tuple) -> None:
        ctx_len, valid_len, position_initialized, windows, confidence = saved
        self._ctx_len.copy_(ctx_len)
        self._valid_len.copy_(valid_len)
        self._position_initialized.copy_(position_initialized)
        if windows is not None:
            self._kv_windows.copy_(windows)
        self._restore_confidence(confidence)

    @staticmethod
    def _all_rank_draft_tokens(
        spec_metadata: "DSparkSpecMetadata", draft_model
    ) -> Optional[List[int]]:
        """Draft-MoE token count of every EP rank, or None without a cross-rank barrier.

        A rank with zero local gen requests still has to cross the draft MoE's
        cross-rank barrier, but DeepseekV4MoE's router / shared-expert dense
        GEMMs reject a 0-row input (cuBLAS CUBLAS_STATUS_INVALID_VALUE), so such
        a rank runs a single 1-row dummy through the MoE (like ADP padding).
        Encode that as ``1`` in the globally-shared per-rank token list so every
        rank agrees on the FUSED_COMM chunk count and per-rank slice.
        """
        all_rank_num_gens = getattr(spec_metadata, "all_rank_num_gens", None)
        if all_rank_num_gens is None:
            return None
        block = int(draft_model.block_size)
        return [max(1, int(g) * block) for g in all_rank_num_gens]

    def _follow_target_step(
        self,
        draft_model,
        spec_metadata: "DSparkSpecMetadata",
        attn_metadata,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        position_ids: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        total_target_tokens: int,
    ) -> None:
        """Advance the rolling windows by the one token each generation request committed.

        Writes the frame the block forward writes for its bonus token -- the
        captured target hidden state of the request's input token, one position
        past the request's previous extent -- without running the block. Same
        fixed shapes and tensor-only indexing as ``_draft_gen_block_batched``,
        so it is CUDA-graph-safe.
        """
        captured = spec_metadata.get_hidden_states(total_target_tokens)
        if captured is None:
            raise RuntimeError(
                "DSpark generation requires captured target hidden states; "
                "check target_layer_ids and the target model's capture hooks."
            )
        num_gens = batch_size - num_contexts
        slots = self._batch_to_slot[num_contexts:batch_size]  # [G]
        # Without drafts every generation request submits exactly one token.
        base = attn_metadata.num_ctx_tokens + torch.arange(num_gens, device=slots.device)
        # Graph-padding rows own only scratch state and may lie beyond the
        # captured token extent; the per-request advance reads row 0 for them.
        _bonus, rows, start_pos, *_ = self._advance_ragged_generation_state(
            slots,
            accepted_tokens[num_contexts:batch_size],
            num_accepted_tokens[num_contexts:batch_size],
            position_ids.reshape(-1),
            base,
            captured.shape[0],
        )
        draft_model.write_context_windows_batched(
            None,
            start_pos.unsqueeze(1),
            slots,
            (slots != self._scratch_slot).unsqueeze(1),
            self._kv_windows,
            main_x=draft_model.project_captured_rows(captured, rows.unsqueeze(1)),
        )

    def _forward_without_drafting(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
    ):
        """Run a step the draft length schedule leaves without speculation.

        The target still commits one token per generation request, so the
        rolling windows follow it: the next block a request drafts, once the
        schedule turns speculation back on, attends to an unbroken context at
        the right absolute positions.

        Ranks that share the draft MoE's cross-rank barrier still run the
        block and drop its proposal while a peer drafts. Attention-DP ranks
        pick the draft length from their own batch size, so a peer may be
        drafting this step, and every rank has to make the same draft MoE calls.
        """
        outputs = self.skip_drafting(
            input_ids,
            position_ids,
            hidden_states,
            logits,
            attn_metadata,
            spec_metadata,
            draft_model,
        )
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts
        total_target_tokens = input_ids.shape[0]

        # Same warmup guard as the drafting path: synthetic warmup batches
        # must not advance the persistent rolling-window state.
        is_warmup = (
            getattr(spec_metadata, "is_cuda_graph", False)
            and not torch.cuda.is_current_stream_capturing()
        )
        saved_state = self._snapshot_persistent_state() if is_warmup else None

        if num_contexts > 0:
            self._seed_context_windows(
                draft_model,
                spec_metadata,
                attn_metadata,
                position_ids,
                total_target_tokens,
            )

        all_rank_draft_tokens = self._all_rank_draft_tokens(spec_metadata, draft_model)
        # A captured graph freezes this choice. Graphs exist only for the
        # schedule's own (batch size, draft length) pairs and replay only when
        # every rank runs the same batch size, so the ranks replaying one
        # share a draft length.
        if all_rank_draft_tokens is None:
            peer_drafts = False
        else:
            assert spec_metadata.all_rank_draft_lens is not None, (
                "per-rank draft lengths are gathered together with the per-rank gen counts"
            )
            peer_drafts = max(spec_metadata.all_rank_draft_lens) > 0
        if not peer_drafts:
            if num_gens > 0:
                self._follow_target_step(
                    draft_model,
                    spec_metadata,
                    attn_metadata,
                    outputs["new_tokens"],
                    outputs["new_tokens_lens"],
                    position_ids,
                    num_contexts,
                    batch_size,
                    total_target_tokens,
                )
        elif num_gens > 0:
            self._draft_gen_block_batched(
                draft_model,
                spec_metadata,
                attn_metadata,
                outputs["new_tokens"],
                outputs["new_tokens_lens"],
                num_contexts,
                batch_size,
                total_target_tokens,
                position_ids,
                all_rank_num_tokens=all_rank_draft_tokens,
                # Draft length is rank-local. Use the same head eligibility as
                # peers that draft, so the split head's exchange stays matched.
                return_tokens=self._can_reuse_draft_tokens(draft_model, spec_metadata),
            )
        elif max(spec_metadata.all_rank_num_gens) > 0:
            draft_model.run_moe_lockstep_noop(all_rank_draft_tokens, logits.device)

        if saved_state is not None:
            self._restore_persistent_state(saved_state)

        # No drafts were verified, so every request ran a one-token window.
        _publish_policy_window_output(
            outputs,
            None,
            num_contexts=num_contexts,
            num_generations=num_gens,
            output_verify_lens=self._output_verify_lens,
        )
        return outputs

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
        vocab_sharded_logits: bool = False,
    ):
        batch_size = attn_metadata.num_seqs
        num_contexts = attn_metadata.num_contexts
        num_gens = batch_size - num_contexts
        raw_logits = logits
        K = self.max_draft_len

        self._lazy_init(draft_model, spec_metadata, attn_metadata)
        # Backref so DSparkSpecMetadata.prepare() can maintain the host slot map
        # and mirror it into _batch_to_slot for the CUDA-graph-safe gen path; the
        # next forward's last capture also forks the back-fill projection from it.
        spec_metadata._dspark_worker = self
        self._prep_fork_model = (draft_model,)

        # A draft length schedule only narrows how many of the block's tokens
        # the target verifies: the block is always drafted K wide. At zero the
        # target verifies nothing, so no block is proposed either.
        if spec_metadata.runtime_draft_len == 0:
            return self._forward_without_drafting(
                input_ids,
                position_ids,
                hidden_states,
                logits,
                attn_metadata,
                spec_metadata,
                draft_model,
            )

        self._execute_guided_decoder_if_present(logits)

        total_target_tokens = input_ids.shape[0]

        # CUDA-graph warmup guard: the warmup forwards (is_cuda_graph set, stream
        # NOT yet capturing) run synthetic gen batches that would otherwise advance
        # the persistent rolling-window state. Snapshot and restore it so warmup is
        # side-effect-free. (During the capture pass itself the stream IS capturing,
        # so we skip the save/restore and let the ops be recorded. Capture-time
        # mutation stays on dummy/scratch state: a locally-prefilled request
        # resets its slot at position zero, while a disaggregated generation-only
        # request receives a freshly zeroed slot.)
        is_warmup = (
            getattr(spec_metadata, "is_cuda_graph", False)
            and not torch.cuda.is_current_stream_capturing()
        )
        saved_state = self._snapshot_persistent_state() if is_warmup else None

        # Target-verify acceptance via the unified SpecWorkerBase entry: it
        # reshapes the stored draft tokens (default (num_gens, runtime_draft_len)
        # hook), then routes to strict or rejection sampling. Greedy parity with
        # the previous hand-rolled path is preserved (rejection only engages for a
        # non-greedy batch with valid draft_probs). At the full draft length the
        # fused launch also advances the generation state.
        captured = spec_metadata.get_hidden_states(total_target_tokens)
        prepare = (
            None
            if spec_metadata.runtime_draft_len != K or captured is None
            else (position_ids, captured.shape[0])
        )
        accepted = self._fused_accept(
            logits,
            attn_metadata,
            spec_metadata,
            vocab_sharded=vocab_sharded_logits,
            prepare=prepare,
        )
        if accepted is None:
            if vocab_sharded_logits:
                raise RuntimeError("Vocabulary-sharded target logits need the fused acceptance")
            if logits.dim() == 2 and logits.shape[1] == 0:
                raise RuntimeError(
                    "Fused target head emitted zero-width logits without fused acceptance"
                )
            accepted = self.sample_and_accept_draft_tokens(logits, attn_metadata, spec_metadata)
        accepted_tokens, num_accepted_tokens = accepted[:2]
        prepared = accepted[2:] or None

        # Assign / reset window slots for context (prefill) requests and seed each
        # request's rolling KV window from its prompt's captured context, so the
        # first generation step drafts against real context instead of an all-zero
        # window (acceptance-rate only; verified decoding keeps output correct).
        if num_contexts > 0:
            self._seed_context_windows(
                draft_model,
                spec_metadata,
                attn_metadata,
                position_ids,
                total_target_tokens,
            )

        # FUSED_COMM MoE backends (DeepGEMM MegaMoE) synchronize EP ranks with an
        # in-kernel phase-flip NVLink barrier that flips on every kernel call, so
        # every rank must invoke the draft MoE the same number of times and with
        # the same globally-gathered per-rank token list, or the barrier desyncs
        # (hang / "unspecified launch failure"). The draft runs over generation
        # requests only, each expanded to ``block`` positions, so the per-rank
        # draft-MoE token count is ``num_gens * block``. ``all_rank_num_gens`` is
        # gathered at metadata-prep time (model_engine, outside any CUDA-graph
        # capture region); it is None for non-ADP / single-rank runs, where the
        # local ``[num_tokens]`` fallback in ``_forward_stage`` is correct.
        all_rank_num_gens = getattr(spec_metadata, "all_rank_num_gens", None)
        all_rank_draft_tokens = self._all_rank_draft_tokens(spec_metadata, draft_model)
        global_has_gen = (
            max(all_rank_num_gens) > 0 if all_rank_num_gens is not None else num_gens > 0
        )

        # Gen-only batches (arange batch indices) take [bonus, drafts] from the fused Markov chain.
        markov_next = (
            num_contexts == 0
            and num_gens > 0
            and is_blackwell_datacenter()
            and hasattr(draft_model, "take_next_new_tokens")
        )
        if num_gens > 0:
            reuse_draft_tokens = self._can_reuse_draft_tokens(draft_model, spec_metadata)
            draft_output = self._draft_gen_block_batched(
                draft_model,
                spec_metadata,
                attn_metadata,
                accepted_tokens,
                num_accepted_tokens,
                num_contexts,
                batch_size,
                total_target_tokens,
                position_ids,
                all_rank_num_tokens=all_rank_draft_tokens,
                return_tokens=reuse_draft_tokens,
                prepared=prepared,
                next_tokens=markov_next,
            )
            if reuse_draft_tokens:
                gen_draft_tokens = draft_output
                gen_vocab = None
            elif draft_output is not None:
                gen_logits = draft_output
                # SpecWorkerBase samples the draft tokens, unmasked: the target verification
                # applies the grammar, and the matcher is rolled back after it.
                gen_draft_tokens = self.sample_draft_tokens(
                    gen_logits, spec_metadata, batch_size, num_contexts=num_contexts
                )
                # The context one-hot must match the width the gen scatter just
                # published to draft_probs, NOT gen_logits.shape[-1]: under TP the
                # draft logits are vocab-sharded and sample_draft_tokens gathers
                # them to full vocab before scattering, so the pre-gather shard
                # width would leave stale columns and corrupt rejection.
                gen_vocab = spec_metadata.draft_probs_last_dim
            else:
                gen_draft_tokens = torch.zeros((num_gens, K), dtype=torch.int32, device="cuda")
                gen_vocab = None
        else:
            # No local generation requests: if any peer EP rank has some, we must
            # still cross the draft MoE's cross-rank barrier the same number of
            # times (zero-token) so a FUSED_COMM phase-flip barrier stays lockstep.
            if global_has_gen:
                draft_model.run_moe_lockstep_noop(all_rank_draft_tokens, accepted_tokens.device)
            gen_draft_tokens = torch.empty((0, K), dtype=torch.int32, device="cuda")
            gen_vocab = None

        # Context requests are not drafted by the block worker (zero placeholder
        # token); fill their draft-prob slot rows with a legal one-hot so they are
        # a valid distribution when they become gen requests next iteration.
        self.write_context_onehot_draft_probs(spec_metadata, num_contexts, num_gens, K, gen_vocab)

        if num_contexts > 0:
            ctx_draft_tokens = torch.zeros((num_contexts, K), dtype=torch.int32, device="cuda")
            next_draft_tokens = torch.cat([ctx_draft_tokens, gen_draft_tokens], dim=0)
        else:
            next_draft_tokens = gen_draft_tokens

        self._rollback_guided_decoder_after_verify(num_accepted_tokens)

        next_new_tokens = draft_model.take_next_new_tokens() if markov_next else None
        if next_new_tokens is None or next_new_tokens.shape != (
            batch_size,
            next_draft_tokens.shape[1] + 1,
        ):
            next_new_tokens = self._prepare_next_new_tokens(
                accepted_tokens,
                next_draft_tokens,
                spec_metadata.batch_indices_cuda,
                batch_size,
                num_accepted_tokens,
            )
        # A forked projection this forward did not take (no graph may end with side-stream work).
        self._join_prep_fork()

        if saved_state is not None:
            self._restore_persistent_state(saved_state)

        outputs = {
            "logits": raw_logits,
            "new_tokens": accepted_tokens,
            "new_tokens_lens": num_accepted_tokens,
            "next_draft_tokens": next_draft_tokens,
            "next_new_tokens": next_new_tokens,
        }
        _publish_policy_window_output(
            outputs,
            spec_metadata.verify_lens,
            num_contexts=num_contexts,
            num_generations=num_gens,
            output_verify_lens=self._output_verify_lens,
        )
        return outputs


def _tp_leader_rows(values: torch.Tensor, mapping: Mapping) -> torch.Tensor:
    """Take one TP rank's sampled rows without a host synchronization."""
    from ..distributed.ops import allgather

    gathered = allgather(values, mapping, dim=0)
    assert isinstance(gathered, torch.Tensor)
    return gathered[: values.shape[0]]


def _tp_leader_accepted(
    tokens: torch.Tensor, lengths: torch.Tensor, mapping: Mapping
) -> tuple[torch.Tensor, torch.Tensor]:
    """Share the token block and its lengths in a single collective."""
    packed = torch.cat((tokens.flatten(), lengths))
    leader = _tp_leader_rows(packed, mapping)
    return leader[: tokens.numel()].view_as(tokens), leader[tokens.numel() :]


class DSparkWorker(DSparkConfidenceMixin, DFlashWorker):
    """Worker for a *standalone* DSpark drafter (DFlash lineage).

    DSpark is DFlash plus the DSpark heads, so the drafting plumbing is
    inherited wholesale from :class:`DFlashWorker` -- paged context K/V,
    slot management, the mask-token block forward -- and only the
    head-driven policies are overridden here: the block-output slot
    convention (``shift_label``), the Markov intra-block logit bias and the
    confidence scores handed to the verification scheduler
    (:class:`DSparkConfidenceMixin`).

    Mirrors the model side, where ``GQADSparkForCausalLM`` extends
    ``DFlashForCausalLM`` with the same heads.

    Naming: this is the unqualified DSpark worker because a separately
    shipped drafter is the ordinary case; :class:`DSv4DSparkWorker` carries
    the qualifier because a draft embedded in the target checkpoint is the
    special one. Workers are classified by *deployment form*, never by draft
    backbone -- so there is no ``Qwen3DSparkWorker``. Note the name meant the
    embedded worker before this split; both the rebind and the rename to
    ``DSv4DSparkWorker`` land in one commit so the swap reads as a unit.

    A worker is agnostic to the draft backbone: everything backbone-shaped is
    supplied by the draft model, which reports its own shapes
    (``_num_attn_layers``, ``_num_heads``, ``_num_kv_heads``, ``_head_dim``)
    and owns the operators (``_build_fused_kv_buffers``,
    ``precompute_context_kv``, ``dflash_forward``,
    ``apply_markov_chain_logits``, ``project_target_hidden``). The worker only
    allocates against the reported shapes and sequences the calls. An MLA
    drafter therefore reuses this class unchanged; its differences (fused-QKV
    assumptions, a 576-latent K/V layout) land in its own draft-model
    subclass. Naming workers by backbone would produce N classes with
    identical bodies.

    Deployment form is the axis the runtime state actually splits on: paged
    draft K/V here, a worker-owned rolling window in
    :class:`DSv4DSparkWorker`.
    """

    _tp_sample_mapping: Mapping | None = None
    _ancestral_sampler: "FilteredMarkovSampler | None" = None

    def enable_fused_ancestral_sampling(self, draft_model: nn.Module) -> bool:
        """Prepare a filtered Markov sampler after loading the draft head on all TP ranks."""
        spec_config = cast("DSparkDecodingConfig", self.spec_config)
        if (
            self.mapping is None
            or self.mapping.tp_size != 16
            or self.mapping.enable_attention_dp
            or self._tp_sample_mapping is not None
            or not spec_config.use_ancestral_draft_sampling
            or spec_config.max_draft_len != 8
            or not draft_model.has_markov_head
        ):
            return False
        from .filtered_markov import FilteredMarkovSampler

        self._ancestral_sampler = FilteredMarkovSampler.prepare(
            self.mapping, draft_model.markov_w1, draft_model.markov_w2
        )
        return self._ancestral_sampler is not None

    def enable_tp_sample_sync(self) -> None:
        """Share sampled blocks only across ranks serving the same requests."""
        if self.mapping.tp_size <= 1 or not self.mapping.tp_group_shares_requests:
            raise ValueError("Sample synchronization requires a TP group with shared requests")
        self._tp_sample_mapping = self.mapping

    def _commit_accepted_tokens(
        self,
        accepted: tuple[torch.Tensor, torch.Tensor],
        batch_size: int,
        spec_metadata: SpecMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # skip_drafting commits a single token for its side effects and returns the local sample.
        if (
            self._tp_sample_mapping is not None
            and not spec_metadata.is_all_greedy_sample
            and accepted[0].shape[1] > 1
        ):
            # Seeded floating-point sampling can differ across ranks. Agree before
            # updating penalties, advancing draft KV or finishing requests.
            accepted = _tp_leader_accepted(*accepted, self._tp_sample_mapping)
        return super()._commit_accepted_tokens(accepted, batch_size, spec_metadata)

    _single_request_edit: (
        Callable[
            [
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                "PenaltyState | None",
                "LogitEditState | None",
            ],
            torch.Tensor | None,
        ]
        | None
    ) = None

    def enable_fused_logit_edits(self) -> None:
        """Bind the linear verification editor for this worker at load."""
        from .fused_logit_edits import edit_single_request

        self._single_request_edit = edit_single_request

    def _edit_target_logits(
        self,
        logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_contexts: int,
        batch_size: int,
        spec_metadata: SpecMetadata,
    ) -> torch.Tensor:
        edit = self._single_request_edit
        if (
            edit is not None
            and num_contexts == 0
            and batch_size == 1
            and logits.is_cuda
            and draft_tokens.shape == (1, 8)
            and isinstance(spec_metadata, SpecMetadata)
            and spec_metadata.enable_penalty
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
            and spec_metadata.batch_slot_ids is not None
        ):
            slots = spec_metadata.batch_slot_ids
            state = spec_metadata.logit_edit_state
            edited = edit(logits, draft_tokens, slots, spec_metadata.penalty_state, state)
            if edited is not None:
                return self._shift_edited_logits(edited, state, slots[:1])
        return super()._edit_target_logits(
            logits, draft_tokens, num_contexts, batch_size, spec_metadata
        )

    # Whether this worker draws sampled drafts through an installed ancestral block or glue
    # override (enable_ancestral_override); off unless the model opts in.
    _ancestral_override_enabled = False

    # MV2-EXCEPTION(modelcore): DSparkWorker.enable_ancestral_override - the engine calls it when a model sets
    # RuntimeHooks.dspark_ancestral_override (see that field); off by default.
    def enable_ancestral_override(self, enabled: bool = True) -> bool:
        """Let this worker draw sampled Markov-head drafts through the installed ancestral block or
        glue override, even when ``use_ancestral_draft_sampling`` is unset; returns whether it is on.

        ``TRTLLM_DSPARK_DISABLE_ANCESTRAL_OVERRIDE=1`` or an explicit
        ``use_ancestral_draft_sampling=False`` keeps it off.
        """
        explicit_off = (
            "use_ancestral_draft_sampling" in getattr(self.spec_config, "model_fields_set", ())
            and not self.spec_config.use_ancestral_draft_sampling
        )
        killed = env_switch("TRTLLM_DSPARK_DISABLE_ANCESTRAL_OVERRIDE") is True
        self._ancestral_override_enabled = bool(enabled) and not explicit_off and not killed
        return self._ancestral_override_enabled

    def __init__(
        self,
        spec_config: "DSparkDecodingConfig",
        mapping: Mapping,
        use_separate_draft_kv_cache: bool = False,
    ) -> None:
        super().__init__(spec_config, mapping, use_separate_draft_kv_cache)
        # Confidence rows and the verify planner follow the context buffers.
        self._init_confidence_state()
        self._warmup_confidence: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def _batch_slot_buffer(self) -> Optional[torch.Tensor]:
        buffer = self._batch_to_slot_buffer
        return None if buffer is None else buffer.tensor

    def _lazy_init_ctx_buffers(
        self, draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager=None
    ) -> None:
        super()._lazy_init_ctx_buffers(
            draft_model, spec_metadata, attn_metadata, draft_kv_cache_manager
        )
        # One confidence row per context slot, the dummy slot included; the
        # neutral row follows. Rebuilt only when the slot count moves.
        num_rows = self._dummy_slot + 1
        if self.return_confidence and (
            self._confidence_logits is None or self._neutral_conf_row != num_rows
        ):
            self._allocate_confidence_state(draft_model, num_rows, self.max_draft_len)
            # One executed window per output row. Sized by the slots, which bound every
            # batch; max_num_requests is the captured bucket on CUDA graph metadata.
            self._output_verify_lens = torch.empty(num_rows, dtype=torch.int32, device="cuda")

    def _assign_slot(
        self,
        req_id: int,
        reset: bool = False,
        updates: Optional[dict] = None,
        bases: Optional[dict] = None,
    ) -> Optional[int]:
        previous = None if reset else self._req_to_slot.get(req_id)
        slot = super()._assign_slot(req_id, reset, updates, bases)
        if slot is not None and slot != previous:
            # The first scheduling decision of a recycled slot verifies the full block.
            self._reset_confidence_row(slot)
        return slot

    def _on_block_drafted(
        self,
        draft_model,
        num_contexts: int,
        block_hidden: torch.Tensor,
        first_prev_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        if self._confidence_logits is None or resolve_confidence_head(draft_model) is None:
            return
        num_gens = draft_tokens.shape[0]
        slots = self._batch_to_slot_buffer.tensor[num_contexts : num_contexts + num_gens]
        self._store_confidence(
            slots,
            draft_model.draft_confidence_logits(block_hidden, first_prev_tokens, draft_tokens),
        )

    def _save_warmup_state(self) -> None:
        # A warmup forward's scores must not reach the verification planner.
        self._warmup_confidence = self._snapshot_confidence()

    def _restore_warmup_state(self) -> None:
        self._restore_confidence(self._warmup_confidence)
        self._warmup_confidence = None

    def _forward_impl(
        self,
        input_ids,
        position_ids,
        hidden_states,
        logits,
        attn_metadata,
        spec_metadata,
        draft_model,
        resource_manager=None,
    ):
        outputs = super()._forward_impl(
            input_ids,
            position_ids,
            hidden_states,
            logits,
            attn_metadata,
            spec_metadata,
            draft_model,
            resource_manager,
        )
        if self.return_confidence:
            _publish_policy_window_output(
                outputs,
                spec_metadata.verify_lens,
                num_contexts=attn_metadata.num_contexts,
                num_generations=attn_metadata.num_seqs - attn_metadata.num_contexts,
                output_verify_lens=self._output_verify_lens,
            )
        return outputs

    def set_draft_model(self, draft_model) -> None:
        """Reject an unsupported vocab mapping here rather than mid-decode.

        ``d2t`` is model-static, so a config mistake should surface at load and
        not as a ``NotImplementedError`` raised per decode step, possibly during
        CUDA-graph capture.
        """
        super().set_draft_model(draft_model)
        if self._d2t is not None and getattr(draft_model, "has_markov_head", False):
            raise NotImplementedError(
                "DSpark Markov head requires a shared draft/target vocab "
                "(d2t vocab mapping is not supported); drafter "
                f"{type(draft_model).__name__} declares one."
            )
        # Built by bind_draft_lm_head when the drafter's head is known.
        self._markov_tp_exchange = None

    def bind_draft_lm_head(self, draft_model) -> None:
        """Also build the Markov chain's TP exchange where it is used.

        A Markov drafter with its own column-parallel LM head that does not
        gather its output drafts from vocab-shard logits; its chain exchanges
        each step's argmax over the TP group (see _apply_dspark_markov_bias).
        NCCL: the path is rare and needs no all-reduce workspace.
        """
        super().bind_draft_lm_head(draft_model)
        head = draft_model.lm_head
        mapping = self.mapping
        if (
            self._markov_tp_exchange is None
            and getattr(draft_model, "has_markov_head", False)
            and isinstance(head, Linear)
            and head.tp_mode == TensorParallelMode.COLUMN
            and not head.gather_output
            and mapping is not None
            and mapping.tp_size > 1
            and not mapping.enable_attention_dp
        ):
            self._markov_tp_exchange = tp_pair_exchange(mapping, AllReduceStrategy.NCCL)

    @staticmethod
    def block_width_for(spec_config, *, shift_label: bool = True) -> int:
        """Block slots a DSpark worker computes for ``spec_config``.

        The ``shift_label`` convention reads slots 0..K-1; a checkpoint that
        turns it off reads slots 1..K and needs K+1 positions.
        """
        return spec_config.max_draft_len + (0 if shift_label else 1)

    def _draft_block_width(self, draft_model) -> int:
        """Block width under the dspark ``shift_label`` convention.

        shift_label reads slots 0..K-1, so K draft tokens fit in K slots and
        the base class' K+1 over-demands by one -- enough to reject a block-7
        checkpoint at max_draft_len=7, which is how both published DSpark
        drafters are meant to run.
        """
        return self.block_width_for(self.spec_config, shift_label=draft_model.shift_label)

    def _draft_slot_ids(
        self, draft_model, num_gens: int, block_size: int, num_draft_tokens: int
    ) -> torch.Tensor:
        """Block-output slots under the dspark ``shift_label`` convention.

        The drafter checkpoint declares the convention, so it is read off the
        draft model rather than assumed: a DSpark drafter trained with the
        legacy DFlash slot layout keeps the base class' slots 1..K.
        """
        return dflash_draft_slot_ids(
            num_gens, block_size, num_draft_tokens, draft_model.shift_label, device="cuda"
        )

    def _draft_slots_are_identity(
        self, draft_model, block_size: int, num_draft_tokens: int
    ) -> bool:
        """Under ``shift_label`` with ``block_size == K`` the slots are ``arange(num_gens * K)``."""
        return block_size == num_draft_tokens and bool(draft_model.shift_label)

    def _vocab_parallel_draft_tokens(self, draft_model) -> Optional[VocabParallelDraftTokens]:
        """A drafter with a Markov head chains the greedy block through it."""
        draft_tokens = super()._vocab_parallel_draft_tokens(draft_model)
        if draft_tokens is None or not getattr(draft_model, "has_markov_head", False):
            return draft_tokens
        return self._markov_block_tokens

    def _markov_block_tokens(
        self, draft_model, local_block: torch.Tensor, inputs: dict
    ) -> torch.Tensor:
        return self._vocab_parallel.head.markov_tokens(
            local_block, inputs["first_prev_tokens"], draft_model.markov_w1, draft_model.markov_w2
        )

    def _samples_block_ancestrally(self, draft_model, spec_metadata) -> bool:
        """Whether this step's sampled drafts may be drawn ancestrally through the Markov head.

        True for a drafter with a Markov head and no DFlash 2 candidate scorer
        (LiLiCorr or the selector) under advanced draft sampling. A model's
        worker may narrow it to keep its own route through
        :meth:`_refine_block_logits`. :meth:`_sample_block_draft_tokens` then
        draws ancestrally only for the fused chain, ``use_ancestral_draft_sampling``
        or an installed ancestral override on a worker that opted in
        (:meth:`enable_ancestral_override`).
        """
        has_candidate_scorer = getattr(draft_model, "lilicorr", None) is not None or getattr(
            draft_model, "has_candidate_selector", False
        )
        return bool(
            getattr(draft_model, "has_markov_head", False)
            and spec_metadata.wants_advanced_draft_sampling
            and not has_candidate_scorer
        )

    def _sample_block_draft_tokens(
        self,
        draft_model: torch.nn.Module,
        gen_logits: torch.Tensor,
        gen_hidden_states: torch.Tensor,
        inputs: dict,
        spec_metadata: SpecMetadata,
        num_contexts: int,
        batch_size: int,
        logits_refined: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Draw sampled drafts ancestrally through the Markov head.

        Position k is drawn by the seeded draft sampler from
        ``base_k + bias(d_{k-1})`` under the request's draft sampling
        parameters (:meth:`_draft_sampling_params`), ``d_{k-1}`` being the
        token drawn before it (the anchor for k = 0), and that distribution is
        stored as the position's proposal in ``draft_probs``. ``gen_logits`` are the
        raw ``[num_gens, K, vocab]`` block logits. Returns the ``[num_gens, K]``
        int32 draft tokens and the stored vocab width. When the deployment drops
        the sampling filters (the ``NO_TOPK_NO_TOPP`` sampling mode) drafts take the fused
        :func:`markov_sampled_chain`; other sampled drafts take a per-position
        sampler loop and only with ``use_ancestral_draft_sampling``. Otherwise,
        without a Markov head, for argmax drafts, or for a drafter that also
        carries a DFlash 2 candidate scorer (LiLiCorr or the selector), the DFlash path
        (greedy-chained :meth:`_refine_block_logits`, then the scorer and the
        block sampler) applies.
        """
        # Deploy-time unfiltered drafts take the fused chain, which costs no more
        # than the block sampler, so they are drawn ancestrally without the option.
        fused_chain = (
            gen_logits.is_cuda
            and spec_metadata.advanced_sampling_mode is AdvancedSamplingMode.NO_TOPK_NO_TOPP
        )
        overrides_on = self._ancestral_override_enabled
        override_installed = overrides_on and (
            _ANCESTRAL_BLOCK_OVERRIDE is not None or _ANCESTRAL_GLUE_OVERRIDE is not None
        )
        if not (
            (self.spec_config.use_ancestral_draft_sampling or fused_chain or override_installed)
            and self._samples_block_ancestrally(draft_model, spec_metadata)
        ):
            return super()._sample_block_draft_tokens(
                draft_model,
                gen_logits,
                gen_hidden_states,
                inputs,
                spec_metadata,
                num_contexts,
                batch_size,
                logits_refined=logits_refined,
            )
        from ..models.modeling_speculative import dspark_markov_step_bias, markov_prev_embeddings

        if overrides_on and _ANCESTRAL_BLOCK_OVERRIDE is not None:
            drawn = _ANCESTRAL_BLOCK_OVERRIDE(
                self, draft_model, gen_logits, inputs, spec_metadata, num_contexts, batch_size
            )
            if drawn is not None:
                return drawn
        num_gens, num_drafts, _ = gen_logits.shape
        # The chain indexes the full Markov table, and verification reads
        # full-vocab proposals.
        gen_logits = self.maybe_gather_sharded_draft_logits(gen_logits, spec_metadata)
        vocab = gen_logits.shape[-1]
        sampler = self._ancestral_sampler
        if (
            sampler is not None
            and not overrides_on
            and self._tp_sample_mapping is None
            and num_contexts == 0
            and batch_size == 1
            and spec_metadata.advanced_sampling_mode.is_fused
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
        ):
            tokens = sampler.sample(
                gen_logits,
                inputs["first_prev_tokens"],
                draft_model.markov_w1,
                draft_model.markov_w2,
                spec_metadata,
                self._draft_sampling_params(spec_metadata, 0, 1),
            )
            if tokens is not None:
                spec_metadata.draft_probs_last_dim = vocab
                return tokens, vocab
        # CUDA-graph padding requests decode from uninitialized state; zero their
        # rows, as advanced_sample_draft_block does, so every draw is legal.
        gen_logits = self._zero_padding_rows(
            gen_logits.reshape(num_gens * num_drafts, vocab),
            spec_metadata,
            num_contexts,
            batch_size,
            num_drafts,
        ).reshape(num_gens, num_drafts, vocab)
        sampling_params = self._draft_sampling_params(spec_metadata, num_contexts, batch_size)
        draft_probs = spec_metadata.draft_probs
        slots = (
            None if draft_probs is None else spec_metadata.batch_slot_ids[num_contexts:batch_size]
        )

        markov_w1, markov_w2 = draft_model.markov_w1, draft_model.markov_w2
        # The K positions draw from consecutive RNG slots (rng_draft_slot(k)):
        # one RNG-state call returns all K offsets, laid out [K, num_gens],
        # rather than one call per step.
        seed = spec_metadata.request_seeds[num_contexts:batch_size]
        offsets = self._rng_state_per_request(
            spec_metadata,
            num_contexts,
            batch_size,
            repeat=num_drafts,
            slot=spec_metadata.rng_draft_slot(0),
        )[1]
        offsets = offsets.view(num_gens, num_drafts).t().contiguous()
        if fused_chain:
            # No filter applies: the fused Gumbel-max chain draws every
            # position and stores its softmax in a few launches per position.
            probs_out = (
                gen_logits.new_empty((num_gens, num_drafts, vocab), dtype=torch.float32)
                if draft_probs is None
                else draft_probs
            )
            tokens = markov_sampled_chain(
                gen_logits,
                inputs["first_prev_tokens"],
                markov_w1,
                markov_w2,
                sampling_params[0],
                seed,
                offsets,
                probs_out,
                slots,
            )
            if draft_probs is not None:
                spec_metadata.draft_probs_last_dim = vocab
            return tokens, vocab
        # A model's ancestral glue override (set_ancestral_glue_override) replaces the
        # per-position bias, add and store below where it takes them.
        glue = _ANCESTRAL_GLUE_OVERRIDE if overrides_on else None
        prev_tokens = inputs["first_prev_tokens"]
        # Only the anchor can be out of vocab (-1 for a row with no accepted
        # token); every token drawn below is a valid row of the table.
        if glue is None:
            emb = markov_prev_embeddings(inputs["first_prev_tokens"], markov_w1)
        drawn = []
        for step in range(num_drafts):
            if glue is not None:
                bias = glue.step_bias(prev_tokens, markov_w1, markov_w2)
                if bias is None:
                    bias = dspark_markov_step_bias(prev_tokens, markov_w1, markov_w2)
                step_logits = glue.biased_logits(gen_logits, step, bias)
                if step_logits is None:
                    step_logits = gen_logits[:, step] + bias.to(gen_logits.dtype)
            else:
                # The add promotes the Markov head's (bf16) bias to the float32
                # logits itself; the trailing cast only acts on a head wider than
                # the logits, so no separate cast kernel runs otherwise.
                step_logits = (gen_logits[:, step] + torch.nn.functional.linear(emb, markov_w2)).to(
                    gen_logits.dtype
                )
            tokens, probs = self._sample_from_logits_with_probs(
                spec_metadata.advanced_sampling_mode,
                step_logits,
                *sampling_params,
                seed=seed,
                offset=offsets[step],
            )
            if slots is not None and (
                glue is None or not glue.store_probs(draft_probs, slots, step, probs)
            ):
                draft_probs[slots, step, :vocab] = probs
            drawn.append(tokens)
            prev_tokens = tokens
            if glue is None and step + 1 < num_drafts:
                emb = torch.nn.functional.embedding(tokens, markov_w1)
        if draft_probs is not None:
            spec_metadata.draft_probs_last_dim = vocab
        proposals = torch.stack(drawn, dim=1).to(torch.int32)
        if self._tp_sample_mapping is not None:
            # The same rank supplies the proposals and verifies them against its stored probabilities.
            proposals = _tp_leader_rows(proposals, self._tp_sample_mapping)
        return proposals, vocab

    def _refine_block_logits(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        inputs: dict,
        spec_metadata,
    ) -> torch.Tensor:
        """Add the greedy-chained Markov intra-block bias to the block logits.

        A DSpark drafter checkpoint may omit the Markov head (``markov_rank``
        0), which loads as a drafter without one; that case falls through to
        the unmodified backbone logits.
        """
        if not getattr(draft_model, "has_markov_head", False):
            return gen_logits
        return self._apply_dspark_markov_bias(draft_model, gen_logits, inputs["first_prev_tokens"])

    _single_block_verify: (
        Callable[
            [
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                Callable[[torch.Tensor], torch.Tensor],
            ],
            tuple[torch.Tensor, torch.Tensor] | None,
        ]
        | None
    ) = None

    def enable_fused_block_verify(self) -> None:
        """Bind the verifier for single-request linear decode blocks at load."""
        from .linear_block_verify import verify_single_block

        self._single_block_verify = verify_single_block

    def _block_verify(
        self,
        spec_metadata: SpecMetadata,
        draft_tokens: torch.Tensor,
        draft_probs: torch.Tensor,
        target_probs: torch.Tensor,
        seed: torch.Tensor,
        offset: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        verify = self._single_block_verify
        if (
            verify is not None
            and spec_metadata.advanced_sampling_mode.is_fused
            and not spec_metadata.is_ragged_verify
            and not spec_metadata.is_spec_dec_tree
            and not spec_metadata.is_spec_dec_dynamic_tree
        ):
            sample_emitted = self._block_emission_sampler(spec_metadata, seed, offset)
            result = verify(draft_tokens, draft_probs, target_probs, seed, offset, sample_emitted)
            if result is not None:
                return result
        return super()._block_verify(
            spec_metadata, draft_tokens, draft_probs, target_probs, seed, offset
        )

    def _apply_dspark_markov_bias(
        self,
        draft_model,
        gen_logits: torch.Tensor,
        first_prev_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the dspark vanilla-Markov intra-block bias to block logits.

        Reference (DeepSpec VanillaMarkov.sample_block_tokens, temperature 0):
        step i adds bias = markov_w2 @ markov_w1[prev_i] to the shared-lm_head
        logits, where prev_0 is the anchor (last accepted) token and prev_{i>0}
        is the greedy token from step i-1's biased logits. Greedy per-position
        argmax of the returned logits therefore reproduces the reference
        chain.

        A TP vocab-sharded draft lm_head yields this rank's vocab shard of the
        logits; the chain then takes each step's global argmax over the TP
        group.
        """
        # The d2t guard lives in set_draft_model: it is model-static, so raising
        # it here would surface a load-time config error per decode step.
        # Unlike the d2t guard this one cannot move to set_draft_model: it
        # keys on the runtime logits width, and reproducing that at init would
        # duplicate the draft head's sharding rules. A standalone drafter
        # borrows the target lm_head, whose gather_output defaults to True, so
        # the logits normally arrive full-vocab.
        full_vocab = draft_model.markov_w2.shape[0]
        shard = gen_logits.shape[-1]
        if shard == full_vocab:
            return draft_model.apply_markov_chain_logits(gen_logits, first_prev_tokens)
        exchange = self._markov_tp_exchange
        if exchange is None or shard * exchange.tp_size != full_vocab:
            raise NotImplementedError(
                f"DSpark Markov head: draft logits width {shard} does not "
                f"match the drafter vocab {full_vocab} and is not a plain "
                "TP column shard of it."
            )
        return draft_model.apply_markov_chain_logits(
            gen_logits, first_prev_tokens, tp_exchange=exchange
        )
