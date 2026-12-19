# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
from abc import ABC, abstractmethod
from importlib.metadata import version as _package_version
from typing import Callable, Dict, List, Optional, cast

import llguidance
import llguidance.torch
import torch
import xgrammar
from packaging.version import Version

from tensorrt_llm.llmapi.llm_args import GuidedDecodingConfig

from ...bindings.executor import GuidedDecodingParams
from ...logger import logger

# llguidance 1.5 and later (checked up to 1.9.1) leave a matcher in a wrong state when a token is consumed straight
# after a rollback (see LLGuidanceMatcher.accept_token). There is no upstream report to link; the first release that
# fixes it makes test_llguidance_still_needs_the_rollback_workaround fail, which is the cue to delete the workaround.
_LLGUIDANCE_STALE_AFTER_ROLLBACK = Version(
    _package_version("llguidance")) >= Version("1.5")


class GrammarMatcher(ABC):
    # Whether filling a row changes what the matcher accepts afterwards, so that a build which skips fills (the native
    # batch fill, or a rank that fills only its own rows) can end in another state than one that fills every row. True
    # for xgrammar grammars with a token budget (``max_tokens``), which the fill enforces.
    fill_changes_state: bool = False

    @abstractmethod
    def accept_token(self, token_id: int) -> bool:
        pass

    @abstractmethod
    def rollback(self, num_tokens: int) -> None:
        pass

    @abstractmethod
    def fill_next_token_bitmask(self, next_token_bitmask: torch.Tensor,
                                index: int) -> None:
        pass

    @abstractmethod
    def is_terminated(self) -> bool:
        pass

    def fork(self) -> "GrammarMatcher":
        """An independent copy of this matcher in its current state (needed for the native batch fill)."""
        raise NotImplementedError


class GrammarMatcherFactory(ABC):
    # Seconds one more thread adds to a call of the backend's native batch fill; None if it has none.
    batch_thread_cost_s: Optional[float] = None

    @abstractmethod
    def create(self,
               guided_decoding_params: GuidedDecodingParams) -> GrammarMatcher:
        pass

    def fill_next_token_bitmask_batch(self, matchers: List[GrammarMatcher],
                                      next_token_bitmask: torch.Tensor,
                                      indices: List[int],
                                      num_threads: int) -> None:
        """Fill row ``indices[i]`` of the bitmask for ``matchers[i]`` with the backend's own multi-threaded fill,
        which runs without the GIL. Raises if any matcher fails, without saying which."""
        raise NotImplementedError

    def close(self) -> None:
        """Release what the factory keeps between calls (threads of the native batch fill)."""


class XGrammarMatcher(GrammarMatcher):

    def __init__(self,
                 matcher: xgrammar.GrammarMatcher,
                 fill_changes_state: bool = False):
        super().__init__()
        self._matcher = matcher
        self.fill_changes_state = fill_changes_state

    def accept_token(self, token_id: int) -> bool:
        return self._matcher.accept_token(token_id)

    def rollback(self, num_tokens: int) -> None:
        self._matcher.rollback(num_tokens)

    def fill_next_token_bitmask(self, next_token_bitmask: torch.Tensor,
                                index: int) -> None:
        self._matcher.fill_next_token_bitmask(next_token_bitmask, index)

    def is_terminated(self) -> bool:
        return self._matcher.is_terminated()

    def fork(self) -> "XGrammarMatcher":
        return XGrammarMatcher(self._matcher.fork(), self.fill_changes_state)


class XGrammarMatcherFactory(GrammarMatcherFactory):
    # xgrammar starts its threads again on every batch call (measured: ~35 us per thread on aarch64).
    batch_thread_cost_s = 35e-6

    def __init__(self,
                 guided_decoding_config: GuidedDecodingConfig,
                 vocab_size_padded: int,
                 max_num_draft_tokens: int = 0):
        super().__init__()
        vocab_type = xgrammar.VocabType.RAW
        add_prefix_space = False
        if guided_decoding_config.tokenizer_str is not None:
            metadata = xgrammar.TokenizerInfo._detect_metadata_from_hf(
                guided_decoding_config.tokenizer_str)
            vocab_type = metadata["vocab_type"]
            add_prefix_space = metadata["add_prefix_space"]
        elif guided_decoding_config.vocab_type is not None:
            vocab_type = xgrammar.VocabType[
                guided_decoding_config.vocab_type.upper()]

        tokenizer_info = xgrammar.TokenizerInfo(
            guided_decoding_config.encoded_vocab,
            vocab_type=vocab_type,
            vocab_size=vocab_size_padded,
            stop_token_ids=guided_decoding_config.stop_token_ids,
            add_prefix_space=add_prefix_space)

        # Default cache limit is 1GB.
        cache_limit_gb = float(os.getenv("XGRAMMAR_CACHE_LIMIT_GB", "1"))
        cache_limit_bytes = int(cache_limit_gb * 1024 * 1024 * 1024)
        self._xgrammar_compiler = xgrammar.GrammarCompiler(
            tokenizer_info,
            cache_enabled=True,
            cache_limit_bytes=cache_limit_bytes,
        )
        self.max_num_draft_tokens = max_num_draft_tokens
        self._batch_matchers: Dict[int, xgrammar.BatchGrammarMatcher] = {}

    @property
    def compiler(self) -> xgrammar.GrammarCompiler:
        """The grammar compiler, which holds the tokenizer vocabulary."""
        return self._xgrammar_compiler

    def fill_next_token_bitmask_batch(self, matchers: List[GrammarMatcher],
                                      next_token_bitmask: torch.Tensor,
                                      indices: List[int],
                                      num_threads: int) -> None:
        batch = self._batch_matchers.get(num_threads)
        if batch is None:
            batch = self._batch_matchers[
                num_threads] = xgrammar.BatchGrammarMatcher(num_threads)
        native = cast(List[XGrammarMatcher], matchers)
        batch.batch_fill_next_token_bitmask([m._matcher for m in native],
                                            next_token_bitmask, indices)

    def close(self) -> None:
        self._batch_matchers.clear()

    def create(self,
               guided_decoding_params: GuidedDecodingParams) -> XGrammarMatcher:
        guide_type = guided_decoding_params.guide_type
        guide = guided_decoding_params.guide
        match guide_type:
            case GuidedDecodingParams.GuideType.JSON:
                compiled_grammar = self._xgrammar_compiler.compile_builtin_json_grammar(
                )
            case GuidedDecodingParams.GuideType.JSON_SCHEMA:
                compiled_grammar = self._xgrammar_compiler.compile_json_schema(
                    guide)
            case GuidedDecodingParams.GuideType.REGEX:
                compiled_grammar = self._xgrammar_compiler.compile_regex(guide)
            case GuidedDecodingParams.GuideType.EBNF_GRAMMAR:
                compiled_grammar = self._xgrammar_compiler.compile_grammar(
                    guide)
            case GuidedDecodingParams.GuideType.STRUCTURAL_TAG:
                compiled_grammar = self._xgrammar_compiler.compile_structural_tag(
                    guide)
            case _:
                raise ValueError(f"Unsupported guide type: {guide_type}.")

        matcher = xgrammar.GrammarMatcher(
            compiled_grammar, max_rollback_tokens=self.max_num_draft_tokens)
        # A token budget is enforced while the mask is filled. Do not parse the guide: xgrammar accepts guides that
        # json.loads rejects, and a unicode escape is the only other way to spell the key. A false positive (for example
        # ``"max_tokens": null`` in a tool schema) only makes that request build row by row, as without the native
        # fill.
        fill_changes_state = (guide_type
                              in (GuidedDecodingParams.GuideType.STRUCTURAL_TAG,
                                  GuidedDecodingParams.GuideType.EBNF_GRAMMAR)
                              and guide is not None
                              and ("max_tokens" in guide or "\\u" in guide))
        return XGrammarMatcher(matcher, fill_changes_state)


class LLGuidanceMatcher(GrammarMatcher):

    def __init__(self, matcher: llguidance.LLMatcher, eos_token: int,
                 vocab_size: int):
        super().__init__()
        self._matcher = matcher
        self._eos_token = eos_token
        self._vocab_size = vocab_size
        self._is_terminated = False
        # Set by a rollback, cleared by the next mask computation; see accept_token.
        self._stale_after_rollback = False
        self._scratch_mask: Optional[torch.Tensor] = None

    def accept_token(self, token_id: int) -> bool:
        # llguidance puts the matcher into a permanent error state on an id
        # outside the vocabulary; reject it like xgrammar does.
        if not 0 <= token_id < self._vocab_size:
            logger.warning(
                f"The token id {token_id} is out of range [0, {self._vocab_size}). Rejecting the token."
            )
            return False
        if self._stale_after_rollback:
            # llguidance 1.5 and later (up to 1.9.1) leave the matcher in a
            # wrong state when a token is consumed straight after a rollback:
            # its next masks allow tokens the grammar does not, so the sampled
            # token is later refused. Computing the mask once before consuming
            # restores the state (checked against a fresh matcher fed the same
            # tokens). The speculative decoding loop rolls back after every
            # verification, so this costs one mask computation per rolled-back
            # request and step.
            if self._scratch_mask is None:
                self._scratch_mask = torch.zeros(
                    (1, (self._vocab_size + 31) // 32), dtype=torch.int32)
            llguidance.torch.fill_next_token_bitmask(self._matcher,
                                                     self._scratch_mask, 0)
            self._stale_after_rollback = False
            # llguidance records a failed mask computation (e.g. a resource limit) without raising, and an error state
            # also reports is_stopped(): without this check, accepting EOS below would return True and hide the error.
            self._check_err()
        if self._matcher.is_stopped():
            # Accept EOS token only if the matcher is stopped.
            if token_id == self._eos_token:
                self._is_terminated = True
                return True
            else:
                return False

        num_accepted = self._matcher.try_consume_tokens([token_id])
        self._check_err()
        return num_accepted > 0

    def rollback(self, num_tokens: int) -> None:
        if num_tokens == 0:
            return
        if self._is_terminated:
            self._is_terminated = False
            num_tokens -= 1
        self._matcher.rollback(num_tokens)
        if num_tokens > 0 and _LLGUIDANCE_STALE_AFTER_ROLLBACK:
            self._stale_after_rollback = True
        self._check_err()

    def fill_next_token_bitmask(self, next_token_bitmask: torch.Tensor,
                                index: int) -> None:
        llguidance.torch.fill_next_token_bitmask(self._matcher,
                                                 next_token_bitmask, index)
        self.mask_filled()

    def mask_filled(self) -> None:
        """The mask was just computed (also by a batch fill): the matcher is in a sound state, or in error."""
        self._stale_after_rollback = False
        self._check_err()

    def is_terminated(self) -> bool:
        return self._is_terminated

    def fork(self) -> "LLGuidanceMatcher":
        copy = LLGuidanceMatcher(self._matcher.deep_copy(), self._eos_token,
                                 self._vocab_size)
        copy._is_terminated = self._is_terminated
        copy._stale_after_rollback = self._stale_after_rollback
        return copy

    def _check_err(self) -> None:
        if self._matcher.is_error():
            raise ValueError(
                f"LLGuidance matcher error: {self._matcher.get_error()}")


class LLGuidanceMatcherFactory(GrammarMatcherFactory):
    # Measured: about 2 us per thread and call on aarch64; llguidance keeps its threads between calls.
    batch_thread_cost_s = 3e-6

    def __init__(self,
                 guided_decoding_config: GuidedDecodingConfig,
                 vocab_size_padded: int,
                 tokenizer: Optional[llguidance.LLTokenizer] = None,
                 json_schema_lark: Optional[Callable[[str], str]] = None):
        """Build the factory's llguidance tokenizer.

        Args:
            guided_decoding_config: The guided decoding config; its
                `tokenizer_str` is the Hugging Face tokenizer JSON to build the
                llguidance tokenizer from, unless `tokenizer` is given.
            vocab_size_padded: The vocabulary size the token bitmask covers.
            tokenizer: A ready llguidance tokenizer, for vocabularies with no
                Hugging Face tokenizer JSON (Tekken).
            json_schema_lark: Renders the Lark grammar of a JSON response from
                its serialized schema, for models whose structured responses
                may open with a reasoning section (Mistral-Large-4). Without
                it, a JSON response is constrained from its first token.
        """
        super().__init__()
        self._json_schema_lark = json_schema_lark
        self._vocab_size = vocab_size_padded
        # One executor, as large as the largest batch fill asked for so far (it keeps its threads until dropped).
        self._executor: Optional[llguidance.LLExecutor] = None
        self._executor_threads = 0
        if tokenizer is not None:
            self._tokenizer = tokenizer
            return
        tokenizer_str = guided_decoding_config.tokenizer_str
        stop_token_ids = guided_decoding_config.stop_token_ids

        if tokenizer_str is None:
            raise ValueError("tokenizer_str is required")

        eos_token = None
        if stop_token_ids is not None:
            if len(stop_token_ids) != 1:
                raise ValueError("expected stop_token_ids size to be 1")
            eos_token = stop_token_ids[0]

        self._tokenizer = llguidance.LLTokenizer(tokenizer_str,
                                                 n_vocab=vocab_size_padded,
                                                 eos_token=eos_token)

    def fill_next_token_bitmask_batch(self, matchers: List[GrammarMatcher],
                                      next_token_bitmask: torch.Tensor,
                                      indices: List[int],
                                      num_threads: int) -> None:
        if self._executor is None or num_threads > self._executor_threads:
            self._executor = llguidance.LLExecutor(num_threads)
            self._executor_threads = num_threads
        native = cast(List[LLGuidanceMatcher], matchers)
        llguidance.torch.fill_next_token_bitmask_par(
            self._executor, [(m._matcher, i) for m, i in zip(native, indices)],
            next_token_bitmask)
        for m in native:
            m.mask_filled()  # raises the error of a matcher whose mask failed

    def close(self) -> None:
        self._executor = None
        self._executor_threads = 0

    def create(
            self,
            guided_decoding_params: GuidedDecodingParams) -> LLGuidanceMatcher:
        guide_type = guided_decoding_params.guide_type
        guide = guided_decoding_params.guide

        grammar = None
        match guide_type:
            case GuidedDecodingParams.GuideType.JSON:
                grammar = self._json_grammar('{"type": "object"}')
            case GuidedDecodingParams.GuideType.JSON_SCHEMA:
                grammar = self._json_grammar(guide)
            case GuidedDecodingParams.GuideType.REGEX:
                grammar = llguidance.LLMatcher.grammar_from_regex(guide)
            case GuidedDecodingParams.GuideType.EBNF_GRAMMAR:
                # Note: LLGuidance expects Lark grammar format, not standard EBNF.
                # When using LLGuidance backend with EBNF_GRAMMAR type, users must
                # provide Lark-formatted grammar instead of standard EBNF.
                grammar = llguidance.LLMatcher.grammar_from_lark(guide)
            case _:
                raise ValueError(f"Unsupported guide type: {guide_type}.")

        matcher = llguidance.LLMatcher(self._tokenizer, grammar)
        if matcher.is_error():
            raise ValueError(f"LLGuidance matcher error: {matcher.get_error()}")

        return LLGuidanceMatcher(matcher, self._tokenizer.eos_token,
                                 self._vocab_size)

    def _json_grammar(self, json_schema: str) -> str:
        if self._json_schema_lark is None:
            return llguidance.LLMatcher.grammar_from_json_schema(json_schema)
        return llguidance.LLMatcher.grammar_from_lark(
            self._json_schema_lark(json_schema))
