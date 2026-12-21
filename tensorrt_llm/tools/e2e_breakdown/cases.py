# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The batches an E2E breakdown measures, and the engine settings they imply."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import yaml

from tensorrt_llm.sampling_params import SamplingParams

_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_REQUIRED = ("name", "batch_size", "input_len")
_FIELDS = _REQUIRED + (
    "kv_len",
    "iterations",
    "samples",
    "sampling",
    "cache_fill",
    "decode_inputs",
    "prompt_ids",
)
#: The sampling params a case's requests can set (``BreakdownCase.sampling``).
SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "min_p")
#: What the cache pools of a case hold (``BreakdownCase.cache_fill``).
CACHE_FILLS = ("random", "zeros", "prefill")
#: The cache fill in which the model writes the caches with its own prefill.
PREFILL_FILL = "prefill"
#: The token ids of a decode step (``BreakdownCase.decode_inputs``).
DECODE_INPUTS = ("random", "model")
#: The decode inputs that the model makes in the replay before.
MODEL_INPUTS = "model"
#: The token ids of the prompts that a case's forwards run (``BreakdownCase.prompt_ids``).
PROMPT_IDS = ("random", "consecutive")
#: The prompt ids that count up from a random start, as the serving benchmark's random dataset makes them.
CONSECUTIVE_IDS = "consecutive"

#: The environment variable that pins the draft tokens a speculative decoding step accepts.
FORCE_ACCEPTED_TOKENS_ENV = "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"

#: The layers of each kind whose modules a breakdown probes (:func:`module_layers`).
DEFAULT_MODULE_LAYERS_PER_KIND = 6


def module_layers(
    kinds: Mapping[int, str], per_kind: Optional[int], whole_kinds: Collection[str] = ()
) -> Optional[FrozenSet[int]]:
    """The decoder layers whose modules a breakdown probes. Each other layer gets its time only.

    ``kinds`` holds the layer kinds of the breakdown spec. The result holds no layer of a kind in
    ``whole_kinds``. For each other kind, it holds the middle layers of ``per_kind`` equal runs of
    the layers of the kind. A kind with no more than ``per_kind`` layers, or each kind if
    ``per_kind`` is None, gives all its layers. The result is None, which means each layer, when
    ``kinds`` is empty, or when ``per_kind`` is None and ``whole_kinds`` is empty.
    """
    if not kinds or (per_kind is None and not whole_kinds):
        return None
    if per_kind is not None and per_kind < 1:
        raise ValueError(f"the module layers per kind must be >= 1, not {per_kind}")
    by_kind: Dict[str, List[int]] = defaultdict(list)
    for layer in sorted(kinds):
        if kinds[layer] not in whole_kinds:
            by_kind[kinds[layer]].append(layer)
    chosen = set()
    for layers in by_kind.values():
        count = len(layers)
        if per_kind is None or count <= per_kind:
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
    continues a ``kv_len``-token prefix. ``cache_fill`` sets what the caches hold for the cached
    tokens. With ``random``, the default, the cache pools hold seeded random values. With ``zeros``,
    they hold zeros. A generation server that receives no KV cache from a context server decodes on
    prompt tokens whose KV cache no forward wrote. ``zeros`` stands for this KV cache. With
    ``prefill``, the model writes the caches itself: the tool runs the prefill of a seeded random
    prompt over the cached tokens, as a server does for a prompt of random token ids. This fill
    needs checkpoint weights. ``decode_inputs`` sets the token ids of a decode step. With
    ``random``, the default, they are seeded random ids. With ``model``, each untimed warmup replay
    feeds the tokens that the model made in the replay before: the last token that the target
    accepted, and the drafts of the drafter. The timed replays then run the tokens of the last
    warmup replay. These tokens also need checkpoint weights. ``prompt_ids`` sets the token ids of
    the prompts that the forwards run: the prompts of a prefill case, and the prompts of the
    ``prefill`` fill. With ``random``, the default, each id is a seeded random id. With
    ``consecutive``, each prompt counts up by one from a seeded random id, modulo the vocabulary.
    The random dataset of the serving benchmark (``--random-ids``) makes its prompts in this way.
    Data files (``data_files``) can replace the lengths, the token ids and the cache contents that
    these fields set. ``samples`` is the number of input sets of the case. Each set has its own
    token ids, prompts and cache contents. ``iterations`` overrides the tool's timed iterations of
    each set.
    ``sampling`` holds the requests' sampling params, (name, value) pairs of
    :data:`SAMPLING_FIELDS`: those of the requests whose steps the case stands for. Without them the
    requests decode greedily; :attr:`decodes_greedily` resolves them as the server does.
    """

    name: str
    batch_size: int
    input_len: int
    kv_len: int = 0
    iterations: Optional[int] = None
    samples: int = 1
    sampling: Tuple[Tuple[str, float], ...] = ()
    cache_fill: str = "random"
    decode_inputs: str = "random"
    prompt_ids: str = "random"

    @property
    def is_decode(self) -> bool:
        return self.input_len == 1

    @property
    def decodes_greedily(self) -> bool:
        """Whether the requests decode greedily, as the server resolves ``sampling``."""
        params = dict(self.sampling)
        return SamplingParams.params_imply_greedy_decoding(
            temperature=params.get("temperature"),
            top_p=params.get("top_p"),
            top_k=params.get("top_k"),
            use_beam_search=False,
            min_p=params.get("min_p"),
        )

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

        cache_fill = entry.get("cache_fill", "random")
        if cache_fill not in CACHE_FILLS:
            raise ValueError(f"breakdown case {name}: cache_fill must be one of {CACHE_FILLS}")
        decode_inputs = entry.get("decode_inputs", "random")
        if decode_inputs not in DECODE_INPUTS:
            raise ValueError(f"breakdown case {name}: decode_inputs must be one of {DECODE_INPUTS}")
        if decode_inputs == MODEL_INPUTS and integer("input_len", 1) != 1:
            raise ValueError(
                f"breakdown case {name}: decode_inputs {MODEL_INPUTS} applies to a decode case "
                "(input_len 1) only"
            )
        prompt_ids = entry.get("prompt_ids", "random")
        if prompt_ids not in PROMPT_IDS:
            raise ValueError(f"breakdown case {name}: prompt_ids must be one of {PROMPT_IDS}")
        if prompt_ids != "random" and integer("input_len", 1) == 1 and cache_fill != PREFILL_FILL:
            raise ValueError(
                f"breakdown case {name}: prompt_ids {prompt_ids} needs prompts that a forward "
                f"runs: a prefill case, or a decode case with cache_fill {PREFILL_FILL}"
            )
        cases.append(
            BreakdownCase(
                name=name,
                batch_size=integer("batch_size", 1),
                input_len=integer("input_len", 1),
                kv_len=integer("kv_len", 0, 0),
                # Without one, the case runs the tool's iteration count.
                iterations=None if entry.get("iterations") is None else integer("iterations", 1),
                samples=integer("samples", 1, 1),
                sampling=_parse_sampling(name, entry.get("sampling")),
                cache_fill=cache_fill,
                decode_inputs=decode_inputs,
                prompt_ids=prompt_ids,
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

    One-engine speculative decoding forces the count. Of the ``draft_len`` drafts of the step, it
    accepts ``int(forced)``, and one more with the probability ``forced - int(forced)``. It accepts
    no more than ``draft_len``. The request emits the accepted drafts and the token of the target.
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

    Their requests verify random draft tokens, which the tokens of the target do not match. Without
    a pinned acceptance, their steps accept no draft, which a served step does not do.
    """
    if one_engine_spec_decode and forced <= 0 and any(case.is_decode for case in cases):
        raise ValueError(
            "the decode cases of speculative decoding verify random draft tokens: pin the "
            f"acceptance of their steps with {FORCE_ACCEPTED_TOKENS_ENV}"
        )


def check_model_data(
    cases: Sequence[BreakdownCase],
    *,
    load_format: str,
    input_files: bool = False,
    cache_files: bool = False,
) -> None:
    """Raise if a case uses data that the model makes, and the weights are dummy weights.

    These are the caches that the model's prefill writes (``cache_fill: prefill``) and the decode
    tokens that the model makes (``decode_inputs: model``). Dummy weights make data that no
    checkpoint makes. KV cache files (``cache_files``) replace the caches of each case, and input
    files (``input_files``) replace its token ids.
    """
    made = [
        case.name
        for case in cases
        if (case.cache_fill == PREFILL_FILL and not cache_files)
        or (case.decode_inputs == MODEL_INPUTS and not input_files)
    ]
    if made and str(load_format).lower() == "dummy":
        raise ValueError(
            f"cases {made} use caches or decode tokens that the model makes (cache_fill: "
            f"{PREFILL_FILL}, decode_inputs: {MODEL_INPUTS}), which need the checkpoint's "
            "weights: use load_format auto"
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

    The weights come in ``load_format``. ``max_batch_size``, ``max_num_tokens`` and ``max_seq_len``
    keep the serving values, unless a case needs more. The startup autotuning of the engine tunes
    the kernels for token counts up to ``max_num_tokens``. ``max_seq_len`` sets the size of the
    attention workspaces of the decode graphs. Thus the engine runs the kernels of the serving
    engine. The decode CUDA graphs are the graphs of the batch sizes of the decode cases, and none
    without a decode case. Prefill runs eagerly.

    ``greedy_graphs_only`` applies to one-engine speculative decoding, which captures a graph for
    each sampling variant. With it, the engine captures only the greedy graphs when each decode
    case decodes greedily. This does not apply if the sampling variants of the serving
    configuration have no greedy graphs. When a decode case samples, the engine captures the graphs
    of the sampling variants of the serving configuration.
    """
    args = dict(llm_args)
    args["load_format"] = load_format
    needs = {
        "max_batch_size": max(case.batch_size for case in cases),
        "max_num_tokens": max(case.num_tokens(tokens_per_decode_step) for case in cases),
        "max_seq_len": max(case.seq_len(tokens_per_decode_step) for case in cases),
    }
    for key, need in needs.items():
        if args.get(key) is None or args[key] < need:
            args[key] = need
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
        decode_samples = any(not case.decodes_greedily for case in cases if case.is_decode)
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
