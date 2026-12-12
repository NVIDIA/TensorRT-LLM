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
"""Grammar jump-forward drafts for SA speculative decoding under JSON guided decoding.

Under a JSON schema much of an answer is forced by the grammar: after ``{`` comes the first required key, after a
value comes ``,`` and the next key. The suffix automaton predicts such text only when it has seen it before. This
module drafts it directly: after each verification, for every request with a JSON or JSON-schema guide, it asks the
grammar for the string that must follow the committed tokens and the token the target just sampled (xgrammar's
``find_jump_forward_string``), tokenizes it, and uses it as the next draft in place of the suffix automaton's draft.
Requests where the grammar forces nothing keep the suffix automaton's draft.

The guided decoder's grammar allows any whitespace between JSON tokens, so it forces almost nothing after ``{`` or
``,``. Models do not use that freedom: they write compact JSON or JSON indented by a fixed step. So each request keeps
shadow matchers of strict formatting styles (``JSON_STYLES``), fed with the committed tokens; a style the model leaves
is dropped, and the first remaining style supplies the forced string. Drafts only change what is verified: the target
verifies every drafted token and the guided decoder masks it as before.

Drafting runs as a host function on the guided decoder's stream after the guided rollback, inside the captured
forward, so CUDA graphs and the overlap scheduler keep working. The drafts depend only on the committed tokens and on
grammars whose compilation is waited for at a fixed generation step, so every tensor-parallel rank drafts the same
tokens.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import torch
import xgrammar

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.bindings.executor import GuidedDecodingParams

from ..hostfunc import hostfunc

if TYPE_CHECKING:
    from ..pyexecutor.guided_decoder import CapturableGuidedDecoder, GuidedRequest

JSON_STYLES: tuple[dict, ...] = (
    dict(separators=(", ", ": ")),
    dict(separators=(",", ":")),
    dict(indent=2, separators=(",", ": ")),
    dict(indent=4, separators=(",", ": ")),
    dict(indent=1, separators=(",", ": ")),
    dict(indent=2, separators=(", ", ": ")),
)
"""Strict JSON formatting styles, as keyword arguments of ``GrammarCompiler.compile_json_schema``.

When several styles still fit the committed tokens, the first one drafts."""

_ANY_JSON_OBJECT_SCHEMA = '{"type": "object"}'


class _RequestState:
    __slots__ = ("grammars", "matchers", "pending_tokens", "num_generation_steps", "last_seen")

    def __init__(self, grammars: Future, step: int) -> None:
        self.grammars: Future | None = grammars
        self.matchers: list[xgrammar.GrammarMatcher] | None = None
        # Tokens committed before the matchers exist.
        self.pending_tokens: list[int] = []
        self.num_generation_steps = 0
        self.last_seen = step


class JumpForwardDrafter:
    """Host side: follows each request's committed tokens and proposes the tokens its JSON grammar forces next.

    Args:
        compiler: The xgrammar compiler of the guided decoder, so the shadow matchers share its vocabulary.
        encode: Tokenizes a string without adding special tokens.
        styles: Strict JSON formatting styles to follow, see ``JSON_STYLES``.
        ready_at_step: Generation step of a request from which it drafts; its style grammars are waited for there.
            A fixed step keeps the drafts the same on every rank.
        stale_after_steps: Forget a request that has not been seen for this many steps.
    """

    def __init__(
        self,
        compiler: xgrammar.GrammarCompiler,
        encode: Callable[[str], list[int]],
        styles: Sequence[dict] = JSON_STYLES,
        ready_at_step: int = 2,
        stale_after_steps: int = 4096,
    ) -> None:
        self._compiler = compiler
        self._encode_fn = encode
        self._styles = tuple(styles)
        self._ready_at_step = ready_at_step
        self._stale_after_steps = stale_after_steps
        self._compile_pool: ThreadPoolExecutor | None = self._new_compile_pool()
        self._grammar_cache: dict[str, Future] = {}
        self._encode_cache: dict[str, list[int]] = {}
        self._states: dict[int, _RequestState] = {}
        self._step = 0
        self.stats = dict(requests=0, proposals=0, drafted_tokens=0)

    @staticmethod
    def json_schema_of(guided_decoding_params: GuidedDecodingParams | None) -> str | None:
        """The schema the shadow matchers follow, or None for guides that are not JSON."""
        if guided_decoding_params is None:
            return None
        guide_type = guided_decoding_params.guide_type
        if guide_type == GuidedDecodingParams.GuideType.JSON_SCHEMA:
            return guided_decoding_params.guide
        if guide_type == GuidedDecodingParams.GuideType.JSON:
            return _ANY_JSON_OBJECT_SCHEMA
        return None

    @property
    def num_requests(self) -> int:
        """Number of requests the drafter currently follows."""
        return len(self._states)

    def _compile(self, schema: str) -> list[xgrammar.CompiledGrammar]:
        grammars = []
        for style in self._styles:
            try:
                grammars.append(
                    self._compiler.compile_json_schema(schema, any_whitespace=False, **style)
                )
            except RuntimeError:
                # The schema cannot be written in this style; the other styles still draft.
                continue
        return grammars

    @staticmethod
    def _new_compile_pool() -> ThreadPoolExecutor:
        return ThreadPoolExecutor(max_workers=2, thread_name_prefix="grammar-jf")

    def _grammars(self, schema: str) -> Future:
        future = self._grammar_cache.get(schema)
        if future is None:
            if len(self._grammar_cache) >= 4096:
                self._grammar_cache.clear()
            if self._compile_pool is None:
                self._compile_pool = self._new_compile_pool()
            future = self._grammar_cache[schema] = self._compile_pool.submit(self._compile, schema)
        return future

    def _encode(self, text: str) -> list[int]:
        token_ids = self._encode_cache.get(text)
        if token_ids is None:
            if len(self._encode_cache) >= 65536:
                self._encode_cache.clear()
            token_ids = self._encode_cache[text] = list(self._encode_fn(text))
        return token_ids

    @staticmethod
    def _feed(state: _RequestState, tokens: list[int]) -> None:
        for token in tokens:
            state.matchers = [m for m in state.matchers if m.accept_token(token)]
            if not state.matchers:
                return

    def _ready(self, state: _RequestState) -> bool:
        """Whether the request drafts at this step.

        Waits for its grammars at the first drafting step from the fixed one on. The wait does not depend on how fast
        a rank compiles, so every tensor parallel rank drafts the same tokens.
        """
        if state.matchers is not None:
            return True
        if state.num_generation_steps < self._ready_at_step:
            return False
        state.matchers = [
            xgrammar.GrammarMatcher(grammar, max_rollback_tokens=1)
            for grammar in state.grammars.result()
        ]
        state.grammars = None
        self._feed(state, state.pending_tokens)
        state.pending_tokens = []
        return True

    def _jump_forward(self, state: _RequestState, sampled_token: int, max_len: int) -> list[int]:
        for matcher in state.matchers:
            if matcher.is_terminated() or not matcher.accept_token(sampled_token):
                continue
            try:
                text = "" if matcher.is_terminated() else matcher.find_jump_forward_string()
            except UnicodeDecodeError:
                # The forced bytes start inside a multi-byte character (xgrammar < 0.2.9 raises here).
                text = ""
            finally:
                matcher.rollback(1)
            return self._encode(text)[:max_len] if text else []
        return []

    def propose(
        self,
        requests: Sequence["GuidedRequest"],
        sampled_tokens: Sequence[int],
        num_accepted_tokens: Sequence[int],
        draft_len: int,
    ) -> list[list[int]]:
        """Propose the drafts of one step.

        Args:
            requests: The guided requests of the step in batch order. A request's ``new_token`` and
                ``draft_tokens`` are the tokens verified at this step.
            sampled_tokens: Per row, the token the target sampled at this step (the last accepted one).
            num_accepted_tokens: Per row, the number of accepted tokens, the sampled one included.
            draft_len: Maximum number of draft tokens per row. At zero the step drafts nothing, but the requests
                still follow their committed tokens. A request whose prompt completes at such a step is not
                followed, so no grammar is compiled while drafting is off.

        Returns:
            Per row, the tokens the grammar forces next (at most ``draft_len``); empty where it forces none.
        """
        self._step += 1
        drafts: list[list[int]] = [[] for _ in range(len(sampled_tokens))]
        for i, request in enumerate(requests[: len(sampled_tokens)]):
            num_accepted = num_accepted_tokens[i]
            if request.guided_decoding_params is None or num_accepted < 1:
                continue
            if request.is_context_init_state:
                if not request.is_last_context_chunk or draft_len == 0:
                    continue
                schema = self.json_schema_of(request.guided_decoding_params)
                if schema is None:
                    continue
                state = _RequestState(self._grammars(schema), self._step)
                self._states[request.request_id] = state
                self.stats["requests"] += 1
            elif request.is_generation_in_progress_state:
                state = self._states.get(request.request_id)
                if state is None:
                    continue
                # Committed at this step: the input token (sampled at the previous step) and the accepted drafts.
                # The token sampled at this step is committed at the next one.
                committed = [request.new_token] + list(request.draft_tokens or [])[
                    : num_accepted - 1
                ]
                state.num_generation_steps += 1
                if state.matchers is None:
                    state.pending_tokens.extend(committed)
                else:
                    self._feed(state, committed)
            else:
                continue
            state.last_seen = self._step
            if draft_len == 0 or not self._ready(state) or not state.matchers:
                continue
            drafts[i] = self._jump_forward(state, sampled_tokens[i], draft_len)
            if drafts[i]:
                self.stats["proposals"] += 1
                self.stats["drafted_tokens"] += len(drafts[i])
        if self._step % 1024 == 0:
            stale = [
                request_id
                for request_id, state in self._states.items()
                if self._step - state.last_seen > self._stale_after_steps
            ]
            for request_id in stale:
                del self._states[request_id]
        return drafts

    def shutdown(self) -> None:
        """Stop the compile threads and forget the followed requests.

        The executor also calls this when it releases its resources after KV cache estimation and then keeps
        serving, so the next request that needs a grammar starts new compile threads.
        """
        if self._compile_pool is not None:
            self._compile_pool.shutdown(wait=False, cancel_futures=True)
            self._compile_pool = None
        # Cancelled compiles never finish, so nothing may wait for them.
        self._grammar_cache.clear()
        self._states.clear()


class GrammarJumpForward:
    """Device side: runs ``JumpForwardDrafter`` as a host function and replaces SA draft tokens with its drafts.

    Args:
        compiler: The xgrammar compiler of the guided decoder.
        encode: Tokenizes a string without adding special tokens.
        max_num_sequences: Maximum number of rows of a batch.
        max_draft_len: Maximum number of draft tokens per request.
    """

    def __init__(
        self,
        compiler: xgrammar.GrammarCompiler,
        encode: Callable[[str], list[int]],
        max_num_sequences: int,
        max_draft_len: int,
    ) -> None:
        self.drafter = JumpForwardDrafter(compiler, encode)
        self.max_num_sequences = max_num_sequences
        self.max_draft_len = max_draft_len
        pinned = prefer_pinned()
        # Flat buffers: the first ``rows * width`` elements are a contiguous [rows, width] view for any batch.
        self._accepted_host = torch.zeros(
            max_num_sequences * (max_draft_len + 1), dtype=torch.int32, pin_memory=pinned
        )
        self._num_accepted_host = torch.zeros(
            max_num_sequences, dtype=torch.int32, pin_memory=pinned
        )
        self._drafts_host = torch.zeros(
            max_num_sequences * max_draft_len, dtype=torch.int32, pin_memory=pinned
        )
        self._lens_host = torch.zeros(max_num_sequences, dtype=torch.int32, pin_memory=pinned)
        self._drafts_cuda = torch.zeros(
            max_num_sequences * max_draft_len, dtype=torch.int32, device="cuda"
        )
        self._lens_cuda = torch.zeros(max_num_sequences, dtype=torch.int32, device="cuda")
        self._inputs_ready = torch.cuda.Event()
        self._drafts_ready = torch.cuda.Event()

    @hostfunc
    def _propose_hostfunc(
        self, guided_decoder: "CapturableGuidedDecoder", batch_size: int, draft_len: int
    ) -> None:
        # The CUDA runtime runs host functions on its own thread, where inference mode is off.
        with torch.inference_mode():
            drafts_host = self._drafts_host[: batch_size * draft_len].view(batch_size, draft_len)
            lens_host = self._lens_host[:batch_size]
            drafts_host.zero_()
            lens_host.zero_()
            requests = guided_decoder.requests_hostfunc
            if requests is None:
                return
            accepted = (
                self._accepted_host[: batch_size * (draft_len + 1)]
                .view(batch_size, draft_len + 1)
                .tolist()
            )
            num_accepted = self._num_accepted_host[:batch_size].tolist()
            sampled = [row[max(n, 1) - 1] for row, n in zip(accepted, num_accepted)]
            drafts = self.drafter.propose(requests.requests, sampled, num_accepted, draft_len)
            for i, tokens in enumerate(drafts):
                if tokens:
                    drafts_host[i, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
                    lens_host[i] = len(tokens)

    def override_draft_tokens(
        self,
        guided_decoder: "CapturableGuidedDecoder",
        next_draft_tokens: torch.Tensor,
        accepted_tokens: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
    ) -> None:
        """Replace, in place, the rows of ``next_draft_tokens`` where the grammar forces tokens.

        Runs after ``CapturableGuidedDecoder.rollback_rejected_batch`` of the same step. Steps without drafts
        (``draft_len`` 0) still run the drafter, so its grammar state follows every committed token.

        Args:
            guided_decoder: The guided decoder of the step.
            next_draft_tokens: [batch_size, draft_len] int32 draft tokens of the next step.
            accepted_tokens: [batch_size, >= draft_len + 1] tokens accepted at this step.
            num_accepted_tokens: [batch_size] number of accepted tokens, the sampled one included.
        """
        batch_size, draft_len = next_draft_tokens.shape
        if batch_size == 0:
            return
        if batch_size > self.max_num_sequences or draft_len > self.max_draft_len:
            raise ValueError(
                f"Grammar jump-forward holds {self.max_num_sequences} rows of {self.max_draft_len} "
                f"drafts, got {batch_size} rows of {draft_len}."
            )
        self._accepted_host[: batch_size * (draft_len + 1)].view(batch_size, draft_len + 1).copy_(
            accepted_tokens[:batch_size, : draft_len + 1], non_blocking=True
        )
        self._num_accepted_host[:batch_size].copy_(
            num_accepted_tokens[:batch_size], non_blocking=True
        )
        self._inputs_ready.record()
        drafts = self._drafts_cuda[: batch_size * draft_len].view(batch_size, draft_len)
        lens = self._lens_cuda[:batch_size]
        with torch.cuda.stream(guided_decoder.stream):
            torch.cuda.current_stream().wait_event(self._inputs_ready)
            self._propose_hostfunc(guided_decoder, batch_size, draft_len)
            if draft_len > 0:
                drafts.copy_(
                    self._drafts_host[: batch_size * draft_len].view(batch_size, draft_len),
                    non_blocking=True,
                )
                lens.copy_(self._lens_host[:batch_size], non_blocking=True)
            self._drafts_ready.record()
        torch.cuda.current_stream().wait_event(self._drafts_ready)
        if draft_len > 0:
            forced = (lens > 0).unsqueeze(1)
            next_draft_tokens.copy_(
                torch.where(forced, drafts.to(next_draft_tokens.dtype), next_draft_tokens)
            )
        if not torch.cuda.is_current_stream_capturing():
            # A pending host function deadlocks a later native call that holds the GIL while it waits on the device
            # (see CapturableGuidedDecoder._drain_host_functions).
            self._drafts_ready.synchronize()

    def shutdown(self) -> None:
        """Stop the compile threads."""
        self.drafter.shutdown()
