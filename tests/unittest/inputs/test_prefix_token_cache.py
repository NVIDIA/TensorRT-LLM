# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for tensorrt_llm.inputs.prefix_token_cache.

The cache splices a cached prefix's token ids with a freshly tokenized tail, so
the property that matters is that its output is identical to tokenizing the
whole prompt. The stub tokenizers below have context-sensitive boundaries, so
the seam-straddling case a char-level stub could never expose is exercised.
"""

from __future__ import annotations

import copy
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm.inputs import prefix_token_cache, registry
from tensorrt_llm.inputs.prefix_token_cache import (
    BoundaryPrefixTokenCache,
    PrefixTokenCache,
    PrefixTokenCacheConfig,
    _common_prefix_len,
    create_prefix_token_cache,
)
from tensorrt_llm.inputs.registry import DefaultInputProcessor, enable_cache_split_encode
from tensorrt_llm.inputs.tokenization import MediaTokenizer
from tensorrt_llm.sampling_params import SamplingParams

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast, ProcessorMixin

pytestmark = pytest.mark.cpu_only


def _tok_id(token: str) -> int:
    """Stable across processes, unlike hash() on str."""
    return int.from_bytes(token.encode(), "big") % 100_000 + 1


class _MergeTokenizer:
    """Char-level tokenizer with two-char merges.

    Merges make tokenization context-sensitive at a split point: a tail
    beginning mid-merge tokenizes differently than the same characters do
    inside the whole string. That is the BPE property the cache must survive.
    """

    is_fast = True
    MERGES = frozenset({"ab", "cd", "th", "he", "in", "er"})

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        ids, offsets, i = [], [], 0
        while i < len(text):
            pair = text[i : i + 2]
            token, width = (pair, 2) if pair in self.MERGES else (text[i], 1)
            ids.append(_tok_id(token))
            offsets.append((i, i + width))
            i += width
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        return self(text)["input_ids"]


class _UnsyncableTokenizer:
    """Pathological: every id encodes the token's absolute position.

    A tail tokenized in isolation restarts its position counter, so its ids can
    never equal the cached prefix's ids over the resync span. The cache must
    detect this and tokenize the prompt in full.
    """

    is_fast = True

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        ids, offsets = [], []
        for i in range(0, len(text), 2):
            token = text[i : i + 2]
            ids.append(_tok_id(token) + 1000 * len(ids))
            offsets.append((i, i + len(token)))
        return {"input_ids": ids, "offset_mapping": offsets}


class _ExpandingTokenizer:
    """Char-level, except that "ﬀ" becomes two equal tokens with the same offsets.

    As with a byte-fallback character or an NFKC ligature, a split can land on
    the second token of the character, and a long run of them makes the tail
    agree with the cached ids however it is misaligned.
    """

    is_fast = True

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        ids, offsets = [], []
        for i, char in enumerate(text):
            for _ in range(2 if char == "ﬀ" else 1):
                ids.append(_tok_id(char))
                offsets.append((i, i + 1))
        return {"input_ids": ids, "offset_mapping": offsets}


class _PrependingTokenizer:
    """Prepends a space to every text, as a ``Prepend("▁")`` normalizer does.

    Runs of spaces become tokens of up to four spaces, counted from the start
    of the run, so a tail split inside a run is shifted by the prepended space
    and still agrees with the cached ids until the end of the run.
    """

    is_fast = True

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        normalized = " " + text
        ids, offsets, i = [], [], 0
        while i < len(normalized):
            j = i + 1
            if normalized[i] == " ":
                while j < len(normalized) and j - i < 4 and normalized[j] == " ":
                    j += 1
            ids.append(_tok_id(normalized[i:j]))
            # The prepended space maps to the start of the text.
            offsets.append((max(i - 1, 0), j - 1))
            i = j
        return {"input_ids": ids, "offset_mapping": offsets}


class _RejectingTokenizer(_MergeTokenizer):
    """Rejects a lone surrogate, as HF tokenizers do."""

    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        if "\ud800" in text:
            raise TypeError("cannot tokenize a lone surrogate")
        return super().__call__(text, **kwargs)


_MIN_CHARS = 16
# A shared opening longer than min_chars, so growing prompts land in the same
# bucket and the prefix lookup can find them.
_PREAMBLE = "the cabinet had inner thread. " * 4


def _cache(**overrides: int) -> PrefixTokenCache:
    config = dict(max_entries=64, overlap=4, resync=2, min_chars=_MIN_CHARS, checkpoint_tokens=8)
    return PrefixTokenCache(PrefixTokenCacheConfig(**{**config, **overrides}))


def _turns(n: int = 12, preamble: str = _PREAMBLE) -> list[str]:
    """Prompts that grow by a small delta, as multi-turn serving does."""
    text = preamble
    out = []
    for i in range(n):
        # Includes non-ASCII so character offsets are exercised too.
        text += f"turn {i}: thé cd inner answer aber {i} thereabouts. "
        out.append(text)
    return out


def _assert_checkpoints_are_valid(cache: PrefixTokenCache, tokenizer: Any) -> None:
    """Checkpoint i is the first token of the character holding token i * step."""
    step = cache._config.checkpoint_tokens
    for entry in cache._entries.values():
        enc = tokenizer(entry.text)
        assert entry.ids.tolist() == enc["input_ids"]
        starts = [start for start, _ in enc["offset_mapping"]]
        tokens = entry.checkpoint_token_indices.tolist()
        chars = entry.checkpoint_chars.tolist()
        assert len(tokens) == len(chars) == -(-len(starts) // step)
        assert tokens == sorted(tokens) and chars == sorted(chars)
        for i, (token, char) in enumerate(zip(tokens, chars)):
            assert token <= i * step
            assert starts[token] == starts[i * step] == char
            assert token == 0 or starts[token - 1] != char


def _conversations(n: int) -> list[str]:
    """First turns of ``n`` unrelated conversations."""
    return [_turns(1, preamble=f"conversation {i:03d}: {_PREAMBLE}")[0] for i in range(n)]


def test_multi_turn_growth_is_identical_to_full_tokenization() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    for prompt in _turns():
        assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
    # The whole point: later turns must actually reuse a cached prefix.
    assert cache.hits > 0
    assert cache.resync_failures == 0
    # Each turn replaces the entry it extended, so the conversation is one entry.
    assert len(cache._entries) == 1


def test_interleaved_unrelated_prompts_are_correct() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    unrelated = "a wholly different opening that shares no prefix at all. " * 3
    for prompt in _turns(6):
        assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
        assert cache.encode(tokenizer, unrelated) == tokenizer(unrelated)["input_ids"]


def test_resync_failure_falls_back_to_full_tokenization() -> None:
    tokenizer, cache = _UnsyncableTokenizer(), _cache()
    for prompt in _turns():
        assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
    # The fallback must have been exercised, else this proves nothing.
    assert cache.resync_failures > 0


@pytest.mark.parametrize("tokenizer", [_MergeTokenizer(), _UnsyncableTokenizer()])
def test_rewritten_history_is_identical_to_full_tokenization(tokenizer: Any) -> None:
    """A turn that rewrites the end of the history splices from the common prefix."""
    cache = _cache()
    turns = _turns(8)
    for i, prompt in enumerate(turns):
        assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
        # Trim the last message and append a different one, as agents do.
        rewritten = prompt[: len(prompt) - 20] + f"rewritten tail {i} there. "
        hits, failures = cache.hits, cache.resync_failures
        assert cache.encode(tokenizer, rewritten) == tokenizer(rewritten)["input_ids"]
        if isinstance(tokenizer, _MergeTokenizer):
            assert cache.hits == hits + 1
        else:
            # Spliced from the history and rejected at the seam.
            assert cache.resync_failures == failures + 1
    if isinstance(tokenizer, _MergeTokenizer):
        assert cache.divergent_hits >= len(turns)
        # The rewritten branch does not evict the history it diverged from.
        assert any(entry.text == turns[-1] for entry in cache._entries.values())
    else:
        assert cache.divergent_hits == 0
    assert not cache.disabled
    _assert_checkpoints_are_valid(cache, tokenizer)


def test_a_deep_edit_splices_from_a_late_checkpoint() -> None:
    """A long history edited deep inside is spliced across several compare blocks."""
    tokenizer, cache = _MergeTokenizer(), _cache()
    history = _turns(400)[-1][:10_000]
    assert cache.encode(tokenizer, history) == tokenizer(history)["input_ids"]
    edited = history[:7000] + "#" + history[7001:]
    found = cache._lookup(edited)
    assert found is not None and not found.extends
    # One checkpoint interval (8 tokens of at most 2 chars) before the edit, at most.
    assert 7000 - 3 * 2 * 8 <= found.split_char < 7000
    assert cache.encode(tokenizer, edited) == tokenizer(edited)["input_ids"]
    assert cache.divergent_hits == 1 and cache.resync_failures == 0
    assert not cache.disabled
    _assert_checkpoints_are_valid(cache, tokenizer)


def test_a_rewritten_turn_splices_from_its_history_not_a_shorter_shared_opening() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    opening = _PREAMBLE
    history = _turns(20)[-1]
    # Another conversation that so far holds only the shared opening.
    for prompt in (history, opening):
        assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
    rewritten = history[:-20] + "a rewritten ending. "
    # The rewritten turn extends the opening's entry too.
    assert any(entry.text == opening for entry in cache._entries.values())
    found = cache._lookup(rewritten)
    assert found is not None and found.entry.text == history and not found.extends
    divergent_hits = cache.divergent_hits
    assert cache.encode(tokenizer, rewritten) == tokenizer(rewritten)["input_ids"]
    assert cache.divergent_hits == divergent_hits + 1


def test_a_tail_shifted_inside_a_run_of_spaces_is_rejected() -> None:
    """A shift the resync span cannot see is caught at the next checkpoint."""
    tokenizer, cache = _PrependingTokenizer(), _cache()
    run_end = len(_PREAMBLE) + 400
    history = _PREAMBLE + " " * 400 + "end of the padded tool output. " * 4
    for kept in range(12):
        cache = _cache()
        assert cache.encode(tokenizer, history) == tokenizer(history)["input_ids"]
        # Diverge just after the run, so the split lands inside it.
        rewritten = history[: run_end + kept] + "#rewritten"
        found = cache._lookup(rewritten)
        assert found is not None and run_end - 100 < found.split_char < run_end
        assert cache.encode(tokenizer, rewritten) == tokenizer(rewritten)["input_ids"]
        assert cache.resync_failures == 1
        assert not cache.disabled


def test_a_tokenizer_that_shifts_every_tail_gets_no_cache() -> None:
    assert create_prefix_token_cache(_PrependingTokenizer()) is None
    for tokenizer in (_MergeTokenizer(), _ExpandingTokenizer(), _UnsyncableTokenizer()):
        assert create_prefix_token_cache(tokenizer) is not None


@pytest.mark.parametrize("mismatch", [0, 1, 4095, 4096, 4097, 6000, 8191, None])
def test_common_prefix_len_finds_the_first_mismatch(mismatch: int | None) -> None:
    a = "".join(chr(97 + (i * 7) % 26) for i in range(8192))
    b = a if mismatch is None else a[:mismatch] + "#" + a[mismatch + 1 :]
    expected = len(a) if mismatch is None else mismatch
    assert _common_prefix_len(a, b) == _common_prefix_len(b, a) == expected


@pytest.mark.parametrize("n", [0, 4095, 4096, 4097, 8192])
def test_common_prefix_len_of_a_prefix_is_its_length(n: int) -> None:
    a = "".join(chr(97 + (i * 7) % 26) for i in range(8192))
    assert _common_prefix_len(a, a[:n]) == _common_prefix_len(a[:n], a) == n


def test_a_split_is_moved_to_the_first_token_of_a_multi_token_character() -> None:
    tokenizer, cache = _ExpandingTokenizer(), _cache()
    text = _PREAMBLE
    for i in range(12):
        # The odd character shifts every later split onto the other token of a pair.
        text += "ﬀ" * 40 + "." * (i % 2)
        assert cache.encode(tokenizer, text) == tokenizer(text)["input_ids"]
        rewritten = text[:-10] + "rewritten. "
        assert cache.encode(tokenizer, rewritten) == tokenizer(rewritten)["input_ids"]
    # The splits are usable, not rejected at the seam.
    assert cache.resync_failures == 0
    assert cache.divergent_hits > 0
    assert not cache.disabled
    _assert_checkpoints_are_valid(cache, tokenizer)


def test_short_prompts_are_tokenized_but_not_cached() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    prompt = "the cab"
    assert len(prompt) < _MIN_CHARS
    assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
    assert not cache._entries
    assert cache.hits == cache.misses == 0


def test_repeated_prompt_is_not_stored_twice() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    prompt = _turns(1)[0]
    cache.encode(tokenizer, prompt)
    cache.encode(tokenizer, prompt)
    assert len(cache._entries) == 1
    assert cache.hits == 1


def test_conversations_sharing_a_long_preamble_find_their_own_entry() -> None:
    """The probe must tell apart entries the bucket key and last char cannot.

    Agentic prompts share a system preamble far longer than min_chars and end
    with the same chat-template suffix.
    """
    tokenizer, cache = _MergeTokenizer(), _cache()
    preamble = "shared system prompt and tool schema. " * 40
    suffix = "<|assistant|>\n"
    turns = {i: preamble + f"user {i} says hi.{suffix}" for i in range(16)}
    for prompt in turns.values():
        cache.encode(tokenizer, prompt)
    assert len(cache._buckets) == 1
    hits_before = cache.hits
    for i, prompt in turns.items():
        # The next turn keeps the previous prompt, generation suffix included.
        extended = prompt + f"reply to {i}.<|user|>\nmore from {i}.{suffix}"
        found = cache._lookup(extended)
        assert found is not None and found[1].text == prompt
        assert cache.encode(tokenizer, extended) == tokenizer(extended)["input_ids"]
    assert cache.hits - hits_before == 16 and cache.resync_failures == 0


def test_rewritten_end_of_cached_prompt_reuses_its_prefix() -> None:
    """A chat template may replace the previous turn's generation prefix."""
    tokenizer, cache = _MergeTokenizer(), _cache()
    turn = _turns(1)[0]
    previous = turn + "<ge>"
    current = turn + "<gex reply text>"
    assert not current.startswith(previous)
    assert cache.encode(tokenizer, previous) == tokenizer(previous)["input_ids"]
    assert cache.encode(tokenizer, current) == tokenizer(current)["input_ids"]
    assert cache.hits == 1 and cache.resync_failures == 0


def test_eviction_bounds_entry_count() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache(max_entries=8)
    for prompt in _conversations(40):
        cache.encode(tokenizer, prompt)
    assert len(cache._entries) == 8
    assert sum(len(b) for b in cache._buckets.values()) == 8


def test_eviction_bounds_total_chars() -> None:
    prompts = _conversations(40)
    budget = len(prompts[0]) * 3
    tokenizer, cache = _MergeTokenizer(), _cache(max_total_chars=budget)
    for prompt in prompts:
        cache.encode(tokenizer, prompt)
        assert cache._total_chars <= budget
    assert len(cache._entries) == 3


def test_eviction_is_least_recently_used() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache(max_entries=2)
    hot, cold, unrelated = _conversations(3)
    cache.encode(tokenizer, hot)
    cache.encode(tokenizer, cold)
    # Touch the older entry, then insert a third: the untouched one must go.
    assert cache.encode(tokenizer, hot) == tokenizer(hot)["input_ids"]
    cache.encode(tokenizer, unrelated)
    texts = {entry.text for entry in cache._entries.values()}
    assert hot in texts
    assert cold not in texts


def test_concurrent_encode_is_correct() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    prompts = _turns(16)
    expected = {p: tokenizer(p)["input_ids"] for p in prompts}
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            for prompt in prompts:
                assert cache.encode(tokenizer, prompt) == expected[prompt]
        except BaseException as exc:  # surface in the main thread
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_hit_rate_is_logged_periodically() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    prompts = _turns(8)
    with (
        patch.object(prefix_token_cache, "LOG_EVERY_REQUESTS", 4),
        patch.object(prefix_token_cache.logger, "info") as info,
    ):
        for prompt in prompts:
            cache.encode(tokenizer, prompt)
    assert info.call_count == 2
    assert "hits (" in info.call_args.args[0]
    assert "resync fallbacks" in cache.summary()


def test_error_disables_cache_and_still_returns_ids() -> None:
    tokenizer, cache = _MergeTokenizer(), _cache()
    prompt = _turns(1)[0]
    with patch.object(PrefixTokenCache, "_encode", side_effect=RuntimeError("boom")):
        assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
    assert cache.disabled
    assert cache.encode(tokenizer, prompt) == tokenizer(prompt)["input_ids"]
    assert not cache._entries


def test_a_prompt_the_tokenizer_rejects_fails_without_disabling_the_cache() -> None:
    tokenizer, cache = _RejectingTokenizer(), _cache()
    turns = _turns(3)
    cache.encode(tokenizer, turns[0])
    with pytest.raises(TypeError):
        cache.encode(tokenizer, turns[1] + "\ud800")
    assert not cache.disabled
    assert cache.encode(tokenizer, turns[2]) == tokenizer(turns[2])["input_ids"]
    assert cache.hits == 1


def test_checkpoints_must_be_wider_than_the_resync_span() -> None:
    with pytest.raises(ValueError, match="checkpoint_tokens"):
        PrefixTokenCacheConfig(resync=32, checkpoint_tokens=32)


def test_config_from_env_reads_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_ENTRIES", "7")
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "100")
    config = PrefixTokenCacheConfig.from_env()
    assert config.max_entries == 7
    assert config.min_chars == 100
    assert config.overlap == PrefixTokenCacheConfig.overlap


@pytest.mark.parametrize("value", ["abc", "-1", "0", ""])
def test_config_from_env_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_ENTRIES", value)
    with pytest.raises(ValueError, match="TLLM_PREFIX_TOKEN_CACHE_ENTRIES"):
        PrefixTokenCacheConfig.from_env()


def test_create_returns_none_for_slow_tokenizer() -> None:
    class Slow:
        is_fast = False

    assert create_prefix_token_cache(Slow()) is None
    assert create_prefix_token_cache(None) is None


def test_create_raises_on_invalid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_ENTRIES", "many")
    with pytest.raises(ValueError):
        create_prefix_token_cache(_MergeTokenizer())


# --- DefaultInputProcessor integration --------------------------------------


def _processor(monkeypatch: pytest.MonkeyPatch, enabled: bool = True) -> DefaultInputProcessor:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", str(_MIN_CHARS))
    return DefaultInputProcessor(None, None, _MergeTokenizer(), enable_tokenization_cache=enabled)


def test_processor_uses_cache_for_eligible_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    processor = _processor(monkeypatch)
    cache = processor._prefix_token_cache
    assert cache is not None
    params = SamplingParams(add_special_tokens=False)
    for prompt in _turns(4):
        ids, extra = processor({"prompt": prompt}, params)
        assert ids == _MergeTokenizer()(prompt)["input_ids"]
        assert extra is None
    assert cache.hits > 0


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(add_special_tokens=True),
        SamplingParams(add_special_tokens=False, truncate_prompt_tokens=8),
    ],
)
def test_processor_bypasses_cache_when_arguments_alter_tokenization(
    monkeypatch: pytest.MonkeyPatch, params: SamplingParams
) -> None:
    processor = _processor(monkeypatch)
    cache = processor._prefix_token_cache
    prompt = _turns(1)[0]
    ids, _ = processor({"prompt": prompt}, params)
    assert ids == _MergeTokenizer().encode(prompt)
    assert cache.hits == cache.misses == 0


def test_processor_bypasses_cache_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    processor = _processor(monkeypatch, enabled=False)
    assert processor._prefix_token_cache is None
    prompt = _turns(1)[0]
    ids, _ = processor({"prompt": prompt}, SamplingParams(add_special_tokens=False))
    assert ids == _MergeTokenizer().encode(prompt)


def test_musespark_reuses_text_prefix_with_special_tokens_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
    from tensorrt_llm._torch.models.modeling_musespark_open_omni import MuseSparkInputProcessor

    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", str(_MIN_CHARS))
    tokenizer = _MergeTokenizer()
    processor = MuseSparkInputProcessor(
        "unused", MuseSparkOpenConfig(), tokenizer, enable_tokenization_cache=True
    )
    assert processor.supports_tokenization_cache
    cache = processor._prefix_token_cache
    assert cache is not None
    params = SamplingParams(add_special_tokens=True)
    for prompt in _turns(2):
        ids, extra = processor.call_with_text_prompt({"prompt": prompt}, params)
        assert ids == tokenizer.encode(prompt, add_special_tokens=False)
        assert extra is None
    assert cache.hits == 1


# --- Qwen2-VL family (Qwen3-VL, Qwen3.5) text-only path ----------------------


class _NoSpecialTokensMergeTokenizer(_MergeTokenizer):
    def __init__(self, num_special: int = 0) -> None:
        self.num_special = num_special

    def num_special_tokens_to_add(self) -> int:
        return self.num_special


def _qwen2vl_processor(monkeypatch: pytest.MonkeyPatch, tokenizer: Any):
    from types import SimpleNamespace

    from tensorrt_llm._torch.models import modeling_qwen2vl

    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", str(_MIN_CHARS))
    monkeypatch.setattr(
        modeling_qwen2vl.AutoProcessor, "from_pretrained", lambda *args, **kwargs: object()
    )
    config = SimpleNamespace(torch_dtype=None, vision_config=SimpleNamespace(temporal_patch_size=2))
    return modeling_qwen2vl.Qwen2VLInputProcessorBase(
        "unused", config, tokenizer, enable_tokenization_cache=True
    )


# Default SamplingParams add special tokens, a no-op for this tokenizer.
@pytest.mark.parametrize("add_special_tokens", [True, False])
def test_qwen2vl_processor_text_prompts_use_the_cache(
    monkeypatch: pytest.MonkeyPatch, add_special_tokens: bool
) -> None:
    processor = _qwen2vl_processor(monkeypatch, _NoSpecialTokensMergeTokenizer())
    assert type(processor).supports_tokenization_cache
    cache = processor._prefix_token_cache
    assert cache is not None
    params = SamplingParams() if add_special_tokens else SamplingParams(add_special_tokens=False)
    for prompt in _turns(4):
        ids, extra = processor.call_with_text_prompt({"prompt": prompt}, params)
        assert ids == _MergeTokenizer()(prompt)["input_ids"]
        assert extra is None
    assert cache.hits > 0


def test_qwen2vl_processor_skips_the_cache_for_special_token_tokenizers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = _qwen2vl_processor(monkeypatch, _NoSpecialTokensMergeTokenizer(num_special=1))
    assert processor._prefix_token_cache is None


def _fast_tokenizer(
    bos_token: str | None = "<s>",
    corpus: tuple[str, ...] | list[str] = ("the cat sat on the mat", "user assistant tool result"),
    tokenizer_cls: type[PreTrainedTokenizerFast] | None = None,
) -> PreTrainedTokenizerFast:
    """A small byte-level BPE fast tokenizer, trained in process, with bos_token added."""
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    backend = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = tokenizers.trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["[UNK]"],
        initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(list(corpus) * 20, trainer)
    tokenizer_cls = tokenizer_cls or PreTrainedTokenizerFast
    return tokenizer_cls(tokenizer_object=backend, bos_token=bos_token)


def _chat_turns(n: int = 10) -> list[str]:
    """Growing chat prompts whose messages start with the BOS token."""
    text, out = "<s>system\nthe cat sat on the mat. " * 3, []
    for i in range(n):
        text += f"<s>user\nthé cat {i} sat on the mat  \n<s>assistant\ntool result {i}. "
        out.append(text)
    return out


def test_split_encode_is_identical_to_full_tokenization() -> None:
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    assert cache.enable_split_encode(tokenizer)
    for prompt in _chat_turns():
        full = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        assert cache.encode(tokenizer, prompt) == full
    assert cache._split_encoder is not None and cache._split_verified
    assert cache.split_encodes > 0 and cache.hits > 0
    _assert_checkpoints_are_valid(
        cache, lambda text: tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    )


def test_split_encode_offsets_match_full_tokenization() -> None:
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    assert cache.enable_split_encode(tokenizer)
    text = _chat_turns(40)[-1]
    full = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = cache._split_encoder(text)
    assert len(cache._split_encoder.cuts(text)) > 1
    assert ids == full["input_ids"]
    assert list(offsets) == [tuple(o) for o in full["offset_mapping"]]
    assert offsets[-1] == tuple(full["offset_mapping"][-1])
    assert offsets[2:5] == [tuple(o) for o in full["offset_mapping"][2:5]]


def test_split_encode_cuts_into_at_most_max_pieces() -> None:
    cache = _cache(min_chars=64)
    assert cache.enable_split_encode(_fast_tokenizer())
    text = _chat_turns(40)[-1]
    cuts = cache._split_encoder.cuts(text)
    assert cuts[0] == 0 and 1 < len(cuts) <= prefix_token_cache.SPLIT_ENCODE_MAX_PIECES
    assert all(text.startswith("<s>", cut) for cut in cuts[1:])


def test_split_encode_counts_only_texts_cut_into_pieces() -> None:
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    assert cache.enable_split_encode(tokenizer)
    text = "<s>system\n" + "the cat sat on the mat. " * 20
    for prompt in (text, text + "user one", text + "user two"):
        assert (
            cache.encode(tokenizer, prompt)
            == tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
    assert cache._split_verified and cache.split_encodes == 0
    assert "0 texts cut into pieces (no text was cut)" in cache.summary()


def test_split_encode_needs_a_bos_added_token() -> None:
    assert not _cache().enable_split_encode(_fast_tokenizer(bos_token=None))
    assert not _cache().enable_split_encode(_MergeTokenizer())


@pytest.mark.parametrize(
    "added, flags",
    [
        ("x<s>y", {}),
        ("ab<", {}),
        ("<s>foo", {"lstrip": True}),
        ("<s>foo", {"single_word": True}),
        ("foo", {"lstrip": True}),
        ("foo", {"rstrip": True}),
        ("foo", {"single_word": True}),
    ],
    ids=[
        "contains_bos",
        "ends_with_bos_start",
        "bos_prefix_lstrip",
        "bos_prefix_single_word",
        "lstrip",
        "rstrip",
        "single_word",
    ],
)
def test_split_encode_refuses_an_added_token_that_spans_a_cut(
    added: str, flags: dict[str, bool]
) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    tokenizer.add_tokens([tokenizers.AddedToken(added, **flags)])
    assert not cache.enable_split_encode(tokenizer)
    for prompt in _chat_turns(4):
        assert (
            cache.encode(tokenizer, prompt)
            == tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
    assert cache.hits > 0 and cache.split_encodes == 0


def test_split_encode_probe_cuts_before_every_bos_token() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    # "eot" matches as a single word at the end of a piece, but not before "BOS>".
    tokenizer, cache = _fast_tokenizer(bos_token="BOS>"), _cache(min_chars=64)
    tokenizer.add_tokens([tokenizers.AddedToken("eot", single_word=True, normalized=False)])
    assert not cache.enable_split_encode(tokenizer)


def test_split_encode_refuses_a_single_word_token_before_a_bos_cut() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    # Whole, "!" is followed by "B" and is not a single word, so "?!" merges.
    # In a piece that ends at "!", it is one.
    tokenizer = _fast_tokenizer(bos_token="BOS>", corpus=["what?!", "the cat sat on the mat"])
    tokenizer.add_tokens([tokenizers.AddedToken("!", single_word=True, normalized=False)])
    cache = _cache(min_chars=64)
    assert not cache.enable_split_encode(tokenizer)
    preamble = "BOS>system the cat sat on the mat. " * 8
    for prompt in (preamble + "BOS>user hi", preamble + "what?!BOS>tail"):
        assert (
            cache.encode(tokenizer, prompt)
            == tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
    assert cache.split_encodes == 0


@pytest.mark.parametrize(
    "set_state",
    [
        lambda backend: backend.enable_truncation(max_length=8),
        lambda backend: backend.enable_padding(length=4096),
        lambda backend: setattr(backend, "encode_special_tokens", True),
    ],
    ids=["truncation", "padding", "encode_special_tokens"],
)
def test_split_encode_ignores_state_left_on_the_shared_backend(
    set_state: Callable[[Any], None],
) -> None:
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    set_state(tokenizer.backend_tokenizer)
    assert cache.enable_split_encode(tokenizer)
    for prompt in _chat_turns(4):
        # Another caller left the state set; the tokenizer's own call resets it.
        set_state(tokenizer.backend_tokenizer)
        ids = cache.encode(tokenizer, prompt)
        assert ids == tokenizer(prompt, add_special_tokens=False)["input_ids"]
    assert cache._split_verified and cache.split_encodes > 0


def test_split_encode_probe_leaves_the_shared_tokenizer_unchanged() -> None:
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import PreTrainedTokenizerFast

    class _InfillingTokenizer(PreTrainedTokenizerFast):
        """Replaces its normalizer when a text holds one of its added tokens."""

        def _encode_plus(self, text: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(text, str) and "<FILL_ME>" in text:
                self._tokenizer.normalizer = tokenizers.normalizers.Prepend("_")
            return super()._encode_plus(text, *args, **kwargs)

    base = _fast_tokenizer()
    tokenizer = _InfillingTokenizer(tokenizer_object=base.backend_tokenizer, bos_token="<s>")
    tokenizer.add_tokens(["<FILL_ME>"])
    before = tokenizer.backend_tokenizer.to_str()
    # Run the probe although the class overrides _encode_plus.
    with patch.object(prefix_token_cache, "_overridden", return_value=[]):
        _cache().enable_split_encode(tokenizer)
    assert tokenizer.backend_tokenizer.to_str() == before


def _nbsp_tokenizer_cls() -> type[PreTrainedTokenizerFast]:
    from transformers import PreTrainedTokenizerFast

    class _NbspTokenizer(PreTrainedTokenizerFast):
        """Replaces non-breaking spaces before its backend sees the text."""

        def _encode_plus(self, text: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(text, str):
                text = text.replace("\u00a0", " ")
            return super()._encode_plus(text, *args, **kwargs)

    return _NbspTokenizer


def test_split_encode_refuses_a_tokenizer_that_overrides_its_call_path() -> None:
    tokenizer = _fast_tokenizer(tokenizer_cls=_nbsp_tokenizer_cls())
    cache = _cache(min_chars=64)
    with patch.object(prefix_token_cache.logger, "warning") as warning:
        assert not cache.enable_split_encode(tokenizer)
    assert "overrides _encode_plus" in warning.call_args.args[0]
    for prompt in _chat_turns(4):
        prompt = prompt.replace(" ", "\u00a0")
        assert (
            cache.encode(tokenizer, prompt)
            == tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )


def test_split_encode_tokenizes_a_single_piece_with_the_tokenizer() -> None:
    tokenizer = _fast_tokenizer(tokenizer_cls=_nbsp_tokenizer_cls())
    cache = _cache(min_chars=64)
    # Enable it although the class overrides _encode_plus, so only the
    # single-piece path keeps the tokenizer's preprocessing.
    with patch.object(prefix_token_cache, "_overridden", return_value=[]):
        assert cache.enable_split_encode(tokenizer)
    text = "<s>system\n" + "the cat sat on the mat. " * 20
    for prompt in (text, text + "user\u00a0one", "<s>user\u00a0" + "the\u00a0cat\u00a0sat " * 10):
        assert len(cache._split_encoder.cuts(prompt)) == 1
        assert (
            cache.encode(tokenizer, prompt)
            == tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
    assert cache._split_verified and cache.split_encodes == 0


def test_split_encode_refuses_a_wrapper_that_overrides_its_call() -> None:
    from tensorrt_llm.tokenizer.tokenizer import TransformersTokenizer

    class _RewritingWrapper(TransformersTokenizer):
        def __call__(self, text: str, *args: Any, **kwargs: Any) -> Any:
            return super().__call__(text.lower(), *args, **kwargs)

    assert _cache().enable_split_encode(TransformersTokenizer(_fast_tokenizer()))
    with patch.object(prefix_token_cache.logger, "warning") as warning:
        assert not _cache().enable_split_encode(_RewritingWrapper(_fast_tokenizer()))
    assert "_RewritingWrapper may change the text" in warning.call_args.args[0]


def test_split_encode_is_off_for_a_backend_it_cannot_copy() -> None:
    tokenizers = pytest.importorskip("tokenizers")

    class _Words:
        def pre_tokenize(self, pretok: Any) -> None:
            pretok.split(lambda _i, s: s.split(" "))

    tokenizer = _fast_tokenizer()
    tokenizer.backend_tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.PreTokenizer.custom(
        _Words()
    )
    with patch.object(prefix_token_cache.logger, "warning") as warning:
        assert not _cache().enable_split_encode(tokenizer)
    assert "could not copy or probe" in warning.call_args.args[0]


def test_split_encode_is_off_when_the_startup_probe_mismatches() -> None:
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    with patch.object(prefix_token_cache._SplitEncoder, "matches", return_value=False):
        assert not cache.enable_split_encode(tokenizer)
    assert cache._split_encoder is None
    for prompt in _chat_turns(4):
        assert (
            cache.encode(tokenizer, prompt)
            == tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
    assert cache.hits > 0 and cache.split_encodes == 0


def test_split_encode_is_off_when_the_first_prompt_mismatches() -> None:
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    assert cache.enable_split_encode(tokenizer)
    with patch.object(prefix_token_cache._SplitEncoder, "matches", return_value=False):
        turns = _chat_turns(4)
        for prompt in turns:
            ids = cache.encode(tokenizer, prompt)
            assert ids == tokenizer(prompt, add_special_tokens=False)["input_ids"]
    assert cache._split_encoder is None and not cache._split_verified
    assert cache.hits > 0 and cache.split_encodes == 0


def test_split_encode_is_verified_after_a_prompt_the_tokenizer_rejects() -> None:
    tokenizer, cache = _fast_tokenizer(), _cache(min_chars=64)
    assert cache.enable_split_encode(tokenizer)
    turns = _chat_turns(3)
    with patch.object(PrefixTokenCache, "_tokenize", side_effect=TypeError("rejected")):
        with pytest.raises(TypeError):
            cache.encode(tokenizer, turns[0])
    assert not cache.disabled and not cache._split_verified
    for prompt in turns[1:]:
        assert (
            cache.encode(tokenizer, prompt)
            == tokenizer(prompt, add_special_tokens=False)["input_ids"]
        )
    assert cache._split_verified and cache.split_encodes > 0


@pytest.mark.parametrize("split_encode", [True, False])
def test_processor_split_encode_option(monkeypatch: pytest.MonkeyPatch, split_encode: bool) -> None:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "64")
    processor = DefaultInputProcessor(None, None, _fast_tokenizer(), enable_tokenization_cache=True)
    if split_encode:
        assert enable_cache_split_encode(processor)
    cache = processor._prefix_token_cache
    params = SamplingParams(add_special_tokens=False)
    for prompt in _chat_turns(4):
        processor({"prompt": prompt}, params)
    assert (cache._split_encoder is not None) == split_encode
    assert (cache.split_encodes > 0) == split_encode


def test_processor_split_encode_option_without_a_cache_warns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = _processor(monkeypatch, enabled=False)
    with patch.object(registry.logger, "warning") as warning:
        assert not enable_cache_split_encode(processor)
    assert "enable_tokenization_cache_split_encode is ignored" in warning.call_args.args[0]


class _MediaAdapter(MediaTokenizer):
    _markers = ("[INST]",)

    @staticmethod
    def _supports(processor: ProcessorMixin) -> bool:
        return True

    def _try_encode(self, prompt: str, kwargs: dict[str, Any]) -> dict[str, list[list[int]]] | None:
        return None if kwargs else self._encode(prompt)


def _media_tokenizer(marker: str = "[INST]") -> PreTrainedTokenizerFast:
    from tokenizers import pre_tokenizers, processors

    tokenizer = _fast_tokenizer(bos_token=marker)
    backend = tokenizer.backend_tokenizer
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(" ", "isolated"), backend.pre_tokenizer]
    )
    tokenizer.add_special_tokens(
        {"pad_token": "[image_token]", "additional_special_tokens": ["[xy]"]}
    )
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    return tokenizer


def _media_cache(limit: int) -> BoundaryPrefixTokenCache:
    config = PrefixTokenCacheConfig(max_entries=1, min_chars=1, max_total_chars=limit)
    return BoundaryPrefixTokenCache(config, _MediaAdapter._markers)


def test_media_cache_eviction() -> None:
    tokenizer = _media_tokenizer()
    first, second = "system A[INST]", "system B[INST]"
    tail = "A" * 64
    prompts = (first + tail, second + "b")
    probe = _media_cache(4096)
    for text in prompts:
        probe.encode(tokenizer, text)
    # Fit both conversations. Adding one segment must evict the first tail.
    limit = (probe._total_bytes + 1) // 2
    for rounds in (1, 2):
        cache = _media_cache(limit)
        for text in prompts * rounds + ("c", first, second, "b", "c", tail):
            assert cache.encode(tokenizer, text) == tokenizer.encode(text, add_special_tokens=False)
            assert cache._total_bytes <= 2 * limit
        assert (cache.hits, cache.misses) == (2 * rounds + 2, 4)

    # Repeated pads reach the character limit before the byte limit.
    cache = _media_cache(4096)
    pad = "[image_token]"
    pad_id = tokenizer.convert_tokens_to_ids(pad)
    for count in (140, 80, 60, 240):
        assert cache.encode(tokenizer, pad * count) == [pad_id] * count
    # Neither an oversized string nor an oversized ID array may displace the two survivors.
    for text in (pad * 320, "A" * 2000, pad * 60, pad * 240):
        assert cache.encode(tokenizer, text) == tokenizer.encode(text, add_special_tokens=False)
        assert cache._total_bytes <= 8192
    assert (cache.hits, cache.misses) == (2, 6)
    # Admit the smaller displaced segment on its first return.
    for _ in range(2):
        assert cache.encode(tokenizer, pad * 80) == [pad_id] * 80
    assert (cache.hits, cache.misses) == (3, 7)

    tiny = _media_cache(128)
    for _ in range(2):
        assert tiny.encode(tokenizer, "A") == tokenizer.encode("A", add_special_tokens=False)
        assert tiny._total_bytes <= 256
    assert (tiny.hits, tiny.misses) == (0, 2)


@pytest.mark.parametrize(("turns", "tokens"), [(400, 22_500), (85, 24_302)])
def test_media_cache_near_budget(turns: int, tokens: int) -> None:
    tokenizer = _media_tokenizer()
    cache = _media_cache(100_000)
    history = "".join(f"turn {i}[INST]" for i in range(turns))
    # The segment exceeds the budget with the index. Inserting entry 86 grows the index.
    large = "[xy]" * tokens
    for text in (history, large, history):
        assert cache.encode(tokenizer, text) == tokenizer.encode(text, add_special_tokens=False)
        assert cache._total_bytes <= 200_000
    assert (cache.hits, cache.misses) == (1, 2)
    assert f"{turns}/{2 * turns + 1} segments reused" in cache.summary()


def test_media_cache_last_segment() -> None:
    # A new history record must not displace the last segment that fits.
    tokenizer = _media_tokenizer()
    cache = _media_cache(100_000)
    large = "[xy]" * 24_920
    # Repeated rejected inserts can grow the index even with one resident entry.
    rejected = "[xy]" * 24_931
    for text in ("A" * 1000, large, large, *([rejected] * 5), large):
        assert cache.encode(tokenizer, text) == tokenizer.encode(text, add_special_tokens=False)
        assert cache._total_bytes <= 200_000
    assert (cache.hits, cache.misses) == (2, 7)


@pytest.mark.parametrize(("sessions", "min_hits"), [("XY", 2), ("ABCDE", 3), ("ABCDEF" * 2, 8)])
def test_media_cache_rotation(sessions: str, min_hits: int) -> None:
    tokenizer = _media_tokenizer()
    cache = _media_cache(12_000)

    def rotate(order: str) -> int:
        hits = cache.hits
        for session in order:
            text = session * 1000 + "[INST]"
            assert cache.encode(tokenizer, text) == tokenizer.encode(text, add_special_tokens=False)
            assert cache._total_bytes <= 24_000
        return cache.hits - hits

    # Four histories fit. Admit new sessions without losing all hits in a larger rotation.
    rotate("ABCD")
    rotate(sessions)
    assert rotate(sessions) >= min_hits
    rotate("AB" * 3)
    assert rotate("AB") == 2


def test_media_cache_log() -> None:
    tokenizer = _media_tokenizer()
    cache = _media_cache(4096)
    with (
        patch.object(prefix_token_cache, "LOG_EVERY_REQUESTS", 3),
        patch.object(prefix_token_cache.logger, "info") as info,
    ):
        for text in ("[INST]one", "[INST]two", "[INST]two"):
            cache.encode(tokenizer, text)
    # The leading marker alone must not count as reuse.
    assert (cache.hits, cache.misses) == (1, 2)
    info.assert_called_once_with(f"Media token cache: {cache.summary()}")
    assert "1/3 segments reused" in cache.summary()


def _install_media_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_MediaAdapter, PreTrainedTokenizerFast]:
    monkeypatch.setenv("TLLM_PREFIX_TOKEN_CACHE_MIN_CHARS", "1")
    tokenizer = _media_tokenizer()
    processor = Mock(tokenizer=tokenizer)
    assert _MediaAdapter.install(processor) is None
    assert isinstance(processor.tokenizer, _MediaAdapter)
    return processor.tokenizer, tokenizer


def test_media_cache_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    media_adapter, tokenizer = _install_media_adapter(monkeypatch)
    text = ["system[INST][image_token]"]
    expected = dict(tokenizer(text))
    assert media_adapter(text) == expected
    for restored in (copy.deepcopy(media_adapter), pickle.loads(pickle.dumps(media_adapter))):
        assert isinstance(restored, MediaTokenizer)
        assert restored(text) == expected
        assert (restored._cache.hits, restored._cache.misses) == (0, 1)
    assert media_adapter._cache.requests == 1


def test_media_cache_concurrent_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    media_adapter, tokenizer = _install_media_adapter(monkeypatch)
    prompts = [["first[INST]one"], ["second[INST]two"], ["truncated[INST]three"]]
    expected = [dict(tokenizer(text)) for text in prompts[:2]]
    expected.append(dict(tokenizer(prompts[2], truncation=True, max_length=3)))
    configured = threading.Event()
    ready = threading.Barrier(3, timeout=10)
    configure = type(tokenizer).set_truncation_and_padding

    def synchronize(instance: PreTrainedTokenizerFast, **options: Any) -> None:
        # Let both misses configure their backend after the third request enables truncation.
        if options["max_length"] is None:
            assert configured.wait(timeout=10)
        configure(instance, **options)
        configured.set()
        ready.wait()

    with (
        patch.object(type(tokenizer), "set_truncation_and_padding", synchronize),
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        calls = [pool.submit(media_adapter, text) for text in prompts[:2]]
        calls.append(pool.submit(media_adapter, prompts[2], truncation=True, max_length=3))
        assert [dict(call.result(timeout=15)) for call in calls] == expected
    assert media_adapter._cache.misses == 2 and not media_adapter._cache.disabled


def test_media_cache_error_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    media_adapter, tokenizer = _install_media_adapter(monkeypatch)
    with patch.object(
        BoundaryPrefixTokenCache, "_encode", side_effect=RuntimeError("boom")
    ) as fail:
        for text in (["first[INST]one"], ["second[INST]two"]):
            assert media_adapter(text) == dict(tokenizer(text))
    fail.assert_called_once()
    assert media_adapter._cache.disabled


@pytest.mark.parametrize("added", ["[INST]x", "x[INST]y", "x[IN"])
def test_media_adapter_rejects_overlapping_tokens(added: str) -> None:
    from tokenizers import AddedToken

    tokenizer = _media_tokenizer()
    tokenizer.add_tokens([AddedToken(added, normalized=False)])
    processor = Mock(tokenizer=tokenizer)
    reason = _MediaAdapter.install(processor)
    assert reason and "overlaps" in reason
    assert processor.tokenizer is tokenizer


def test_media_adapter_rejects_unsafe_tokenizers() -> None:
    from tokenizers import AddedToken, normalizers, pre_tokenizers
    from tokenizers.models import WordLevel
    from tokenizers.processors import TemplateProcessing

    base = _media_tokenizer()

    def reject(tokenizer: PreTrainedTokenizerFast) -> None:
        processor = Mock(tokenizer=tokenizer)
        assert _MediaAdapter.install(processor)
        assert processor.tokenizer is tokenizer

    extra = copy.deepcopy(base)
    extra.add_tokens([AddedToken("<extra>suffix", normalized=False)])
    reject(extra)
    with patch.object(type(base), "is_fast", False):
        reject(base)
    words = copy.deepcopy(base)
    words.backend_tokenizer.model = WordLevel(words.get_vocab(), unk_token="[UNK]")
    reject(words)
    stochastic = copy.deepcopy(base)
    stochastic.backend_tokenizer.model.dropout = 0.1
    reject(stochastic)
    extra_input = copy.deepcopy(base)
    extra_input.model_input_names = ["input_ids", "attention_mask", "token_type_ids"]
    reject(extra_input)
    bos = copy.deepcopy(base)
    bos.backend_tokenizer.post_processor = TemplateProcessing(
        single="[INST] $A", special_tokens=[("[INST]", bos.convert_tokens_to_ids("[INST]"))]
    )
    reject(bos)
    template = copy.deepcopy(base)
    template.backend_tokenizer.post_processor = TemplateProcessing(single="$A $A")
    reject(template)
    with patch.object(base, "num_special_tokens_to_add", return_value=1):
        reject(base)
    positional = copy.deepcopy(base)
    positional.backend_tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="first")
    reject(positional)
    split, byte_level = base.backend_tokenizer.pre_tokenizer
    for parts in (
        [pre_tokenizers.Whitespace(), byte_level],
        [split, pre_tokenizers.Whitespace()],
        [split, pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=False)],
    ):
        changed = copy.deepcopy(base)
        changed.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(parts)
        reject(changed)
    normalized = copy.deepcopy(base)
    normalized.backend_tokenizer.normalizer = normalizers.Lowercase()
    reject(normalized)
    reject(_media_tokenizer("[OTHER]"))
    with patch.object(_MediaAdapter, "_markers", ()):
        reject(base)
    for flag in ("normalized", "single_word", "lstrip", "rstrip"):
        extra = copy.deepcopy(base)
        extra.add_tokens([AddedToken("<extra>", special=True, **{flag: True})])
        reject(extra)
    for name, value in (
        ("pad_token", None),
        ("add_prefix_space", True),
        ("split_special_tokens", True),
    ):
        changed = copy.deepcopy(base)
        setattr(changed, name, value)
        reject(changed)
