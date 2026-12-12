# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The batches an E2E breakdown measures, and the engine settings they imply."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import yaml

_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_REQUIRED = ("name", "batch_size", "input_len")
_FIELDS = _REQUIRED + ("kv_len", "iterations", "sampling")
#: The sampling params a case's requests can set (``BreakdownCase.sampling``).
SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "min_p")

#: The environment variable that pins the draft tokens a speculative decoding step accepts.
FORCE_ACCEPTED_TOKENS_ENV = "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"

#: The layers of each kind whose modules a breakdown probes (:func:`module_layers`).
DEFAULT_MODULE_LAYERS_PER_KIND = 6


def module_layers(kinds: Mapping[int, str], per_kind: Optional[int]) -> Optional[FrozenSet[int]]:
    """The decoder layers whose modules a breakdown probes; every other layer gets its time only.

    Of each kind's layers (``kinds`` is the ModelCore's ``breakdown_layer_kinds()``) they are the
    middle layers of ``per_kind`` equal runs, or all of a kind with no more layers. None, every
    layer, when ``per_kind`` is None or the ModelCore names no kinds.
    """
    if per_kind is None or not kinds:
        return None
    if per_kind < 1:
        raise ValueError(f"the module layers per kind must be >= 1, not {per_kind}")
    by_kind: Dict[str, List[int]] = defaultdict(list)
    for layer in sorted(kinds):
        by_kind[kinds[layer]].append(layer)
    chosen = set()
    for layers in by_kind.values():
        count = len(layers)
        if count <= per_kind:
            chosen.update(layers)
        else:
            chosen.update(layers[(2 * i + 1) * count // (2 * per_kind)] for i in range(per_kind))
    return frozenset(chosen)


@dataclass(frozen=True)
class BreakdownCase:
    """One measured forward: ``batch_size`` requests of ``input_len`` new tokens each.

    Each request has ``kv_len`` tokens already in the KV cache. ``input_len == 1`` is a decode
    step: a CUDA graph replay, with the speculative decoding draft tokens the engine verifies per
    step riding along. ``input_len > 1`` is a prefill chunk, run eagerly; with ``kv_len > 0`` it
    continues a ``kv_len``-token prefix. Every cached token is synthesized: the cache pools hold
    seeded random bytes, not the KV of an earlier forward. ``iterations`` overrides the tool's
    timed iterations for this case. The requests decode greedily, or sample with ``sampling``,
    (name, value) pairs of :data:`SAMPLING_FIELDS`: those of the requests whose steps the case
    stands for, as the server resolves them.
    """

    name: str
    batch_size: int
    input_len: int
    kv_len: int = 0
    iterations: Optional[int] = None
    sampling: Tuple[Tuple[str, float], ...] = ()

    @property
    def is_decode(self) -> bool:
        return self.input_len == 1

    @property
    def phase(self) -> str:
        return "decode" if self.is_decode else "prefill"

    def num_tokens(self, tokens_per_decode_step: int) -> int:
        """The tokens the forward runs.

        They are ``tokens_per_decode_step`` per request in decode and ``input_len`` per request in
        prefill.
        """
        per_request = tokens_per_decode_step if self.is_decode else self.input_len
        return self.batch_size * per_request

    def seq_len(self, tokens_per_decode_step: int) -> int:
        """A bound on the sequence length a request reaches.

        It counts the cached tokens, this step's tokens and the draft tokens of the step after.
        """
        return self.kv_len + self.input_len + tokens_per_decode_step


def _parse_sampling(case: str, sampling: Any) -> Tuple[Tuple[str, float], ...]:
    """A case's ``sampling``, a mapping of :data:`SAMPLING_FIELDS` to numbers, as sorted pairs."""
    if sampling is None:
        return ()
    if not isinstance(sampling, Mapping) or not sampling:
        raise ValueError(
            f"breakdown case {case}: sampling must be a non-empty mapping of {SAMPLING_FIELDS}"
        )
    unknown = sorted(set(sampling) - set(SAMPLING_FIELDS))
    if unknown:
        raise ValueError(
            f"breakdown case {case}: unknown sampling params {unknown}; known: {SAMPLING_FIELDS}"
        )
    for key, value in sampling.items():
        kind = int if key == "top_k" else (int, float)
        if isinstance(value, bool) or not isinstance(value, kind) or value < 0:
            raise ValueError(
                f"breakdown case {case}: sampling {key} must be a non-negative "
                f"{'integer' if key == 'top_k' else 'number'}"
            )
    return tuple(sorted(sampling.items()))


def parse_cases(entries: Any) -> List[BreakdownCase]:
    """The cases of ``entries``, a list of mappings with the :class:`BreakdownCase` fields."""
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
        raise ValueError("breakdown cases: a non-empty list of mappings")
    cases: List[BreakdownCase] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"breakdown case {index}: a mapping, not {type(entry).__name__}")
        unknown = sorted(set(entry) - set(_FIELDS))
        if unknown:
            raise ValueError(f"breakdown case {index}: unknown fields {unknown}; known: {_FIELDS}")
        missing = [key for key in _REQUIRED if key not in entry]
        if missing:
            raise ValueError(f"breakdown case {index}: missing {missing}")
        name = entry["name"]
        if not isinstance(name, str) or not _NAME.match(name):
            raise ValueError(f"breakdown case {index}: name {name!r} must match {_NAME.pattern}")

        def integer(key: str, minimum: int, default: Optional[int] = None) -> int:
            value = entry.get(key, default)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"breakdown case {name}: {key} must be an integer >= {minimum}")
            return value

        cases.append(
            BreakdownCase(
                name=name,
                batch_size=integer("batch_size", 1),
                input_len=integer("input_len", 1),
                kv_len=integer("kv_len", 0, 0),
                # Without one, the case runs the tool's iteration count.
                iterations=None if entry.get("iterations") is None else integer("iterations", 1),
                sampling=_parse_sampling(name, entry.get("sampling")),
            )
        )
    names = [case.name for case in cases]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"breakdown cases: duplicate names {duplicates}")
    return cases


def load_cases(path: str) -> List[BreakdownCase]:
    """The cases in the YAML (or JSON) file ``path``: a list of :class:`BreakdownCase` mappings."""
    with open(path) as f:
        return parse_cases(yaml.safe_load(f))


def forced_acceptance(environ: Mapping[str, str]) -> float:
    """The acceptance ``environ`` pins (:data:`FORCE_ACCEPTED_TOKENS_ENV`), 0 when unset."""
    value = environ.get(FORCE_ACCEPTED_TOKENS_ENV, "0")
    try:
        forced = float(value)
    except ValueError:
        raise ValueError(f"{FORCE_ACCEPTED_TOKENS_ENV}={value!r} is not a number") from None
    if forced < 0:
        raise ValueError(f"{FORCE_ACCEPTED_TOKENS_ENV}={value!r} is negative")
    return forced


def pinned_tokens_per_step(forced: float, draft_len: int) -> Tuple[int, ...]:
    """The tokens a generation request can emit in a step whose acceptance is pinned to ``forced``.

    One-engine speculative decoding forces the count: of the step's ``draft_len`` drafts it accepts
    ``int(forced)``, and one more with probability ``forced - int(forced)``, at most ``draft_len``;
    the request emits them and the target's own token.
    """
    if forced <= 0:
        raise ValueError(f"a pinned acceptance is positive, not {forced}")
    tokens = min(int(forced) + 1, draft_len + 1)
    if forced > int(forced) and tokens < draft_len + 1:
        return (tokens, tokens + 1)
    return (tokens,)


def check_pinned_acceptance(
    cases: Sequence[BreakdownCase], *, one_engine_spec_decode: bool, forced: float
) -> None:
    """Raise unless the decode cases of one-engine speculative decoding run a pinned acceptance.

    Their requests verify random draft tokens, which the target's tokens do not match: unpinned,
    their steps would accept no draft, as a served step does not.
    """
    if one_engine_spec_decode and forced <= 0 and any(case.is_decode for case in cases):
        raise ValueError(
            "the decode cases of speculative decoding verify random draft tokens: pin the "
            f"acceptance of their steps with {FORCE_ACCEPTED_TOKENS_ENV}"
        )


def engine_llm_args(
    llm_args: Mapping[str, Any],
    cases: Sequence[BreakdownCase],
    *,
    tokens_per_decode_step: int,
    load_format: str,
    greedy_graphs_only: bool = False,
) -> Dict[str, Any]:
    """``llm_args``, a serving configuration, as the breakdown builds its engine from it.

    The weights come in ``load_format``; the batch and token bounds just fit the cases; the decode
    CUDA graphs are those of the decode cases' batch sizes (none without a decode case) and
    prefill runs eagerly. ``max_seq_len`` keeps the serving value, which sizes the attention
    workspaces of the decode graphs, unless a case needs more. With ``greedy_graphs_only``
    (one-engine speculative decoding, which captures a graph per sampling variant) only the greedy
    graphs are captured when every decode case decodes greedily, unless the serving configuration
    lists sampling variants without them; when a decode case samples, the graphs are those of the
    serving configuration's variants.
    """
    args = dict(llm_args)
    args["load_format"] = load_format
    args["max_batch_size"] = max(case.batch_size for case in cases)
    args["max_num_tokens"] = max(case.num_tokens(tokens_per_decode_step) for case in cases)
    longest = max(case.seq_len(tokens_per_decode_step) for case in cases)
    if args.get("max_seq_len") is None or args["max_seq_len"] < longest:
        args["max_seq_len"] = longest
    decode_batch_sizes = sorted({case.batch_size for case in cases if case.is_decode})
    if decode_batch_sizes:
        if "cuda_graph_config" in args and args["cuda_graph_config"] is None:
            raise ValueError(
                "decode cases replay CUDA graphs, and this configuration disables them "
                "(cuda_graph_config: null)"
            )
        graphs = dict(args.get("cuda_graph_config") or {})
        graphs.pop("max_batch_size", None)
        graphs["batch_sizes"] = decode_batch_sizes
        decode_samples = any(case.sampling for case in cases if case.is_decode)
        if (
            greedy_graphs_only
            and not decode_samples
            and "greedy" in (graphs.get("sampling_variants") or ["greedy"])
        ):
            graphs["sampling_variants"] = ["greedy"]
        args["cuda_graph_config"] = graphs
    else:
        args["cuda_graph_config"] = None
    args["prefill_cuda_graph_backend"] = "disabled"
    return args
