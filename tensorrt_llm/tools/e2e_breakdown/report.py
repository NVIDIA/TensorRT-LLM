# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The breakdown of each case from every rank's measurements, and its summary metrics.

A case's forward times are means over its timed iterations and its ranks. The ranks start every
timed forward after a barrier across their GPUs (the runner's start barrier).

A segment's time is its time on the critical path of the ranks, the mean over the iterations. Each
rank measures its probe times from the start of its own forward. A collective ends at almost the
same time on all its ranks. Thus at the probes after collectives, the times of two ranks differ by
one constant offset. These probes give the offsets of the ranks in each iteration
(``_rank_offsets``), and put the times of all ranks on one clock. A segment's time is then the time
from the last rank at its start to the last rank at its end. This is the time by which the segment
delayed the forward. The wait of a rank for a slower rank thus goes to the segment that made the
slower rank late, not to the collective. The segments add up to the forward from the last rank to
start to the last rank to end. This differs from the mean probed forward by the skews of the ranks
at the start and at the end.

Every decoder layer has its time. A layer kind's module times are their means in the layers of the
kind whose modules were probed (``cases.module_layers``). A module's time over all layers splits
each kind's time by the module's share of those layers. Thus the modules add up to the layers of
the kinds whose modules were probed. A kind in the ``whole_kinds`` of the spec has no modules.

The model segments are the segments that the model marks of the spec name. :data:`OTHER` holds the
other work outside the layers, which includes the segment that ends the forward. It has no summary
metric.

A case of more than one input set (``samples``) times the same number of iterations in each set.
Thus its times are the means over its sets, and the modules still add up to the layers. The
summary metrics of each set, and their median, minimum and maximum, show the spread of the sets.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .cases import FORCE_ACCEPTED_TOKENS_ENV, MODEL_INPUTS, BreakdownCase
from .spec import FORWARD_END, OTHER

#: The kind of the layers that have no kind in the breakdown spec of the ModelCore.
DEFAULT_LAYER_KIND = "layer"

#: Two probes agree on the offsets of the ranks when the offsets differ by this time or less (ms).
_AGREE_MS = 0.002
#: The smallest share of a forward's probes that gives the offsets of the ranks.
_ALIGN_SHARE = 0.1
#: A forward with this number of probes or fewer has no probes to align the ranks at.
_MIN_ALIGN_PROBES = 3


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _rank_offsets(times: np.ndarray) -> Optional[np.ndarray]:
    """The offsets of the ranks' probe times from those of rank 0 in one forward, or None.

    ``times`` holds the probe times of each rank in milliseconds, ``[ranks, probes]``. The offsets
    are the medians of the time differences to rank 0 over one group of probes. A group is all the
    probes near one probe, its center: on every rank, their differences are within a radius of the
    center's. The radius is ``_AGREE_MS``, or the distance that holds ``_ALIGN_SHARE`` of the probes
    when that is larger, as after a large eager all-reduce. The center has the smallest radius, and
    of equal radii, the largest group. None when the forward has ``_MIN_ALIGN_PROBES`` probes or
    fewer.
    """
    differences = (times - times[0]).T
    probes, ranks = differences.shape
    if ranks == 1:
        return np.zeros(1)
    if probes <= _MIN_ALIGN_PROBES:
        return None
    group = max(_MIN_ALIGN_PROBES, math.ceil(_ALIGN_SHARE * probes))
    # The largest difference of two probes' offsets over the ranks.
    distance = np.zeros((probes, probes))
    for rank in range(1, ranks):
        column = differences[:, rank]
        np.maximum(distance, np.abs(column[:, None] - column[None, :]), out=distance)
    radius = np.maximum(np.partition(distance, group - 1, axis=1)[:, group - 1], _AGREE_MS)
    members = distance <= radius[:, None]
    centers = np.flatnonzero(radius == radius.min())
    center = centers[np.argmax(members[centers].sum(axis=1))]
    return np.median(differences[members[center]], axis=0)


def _critical_path_ms(measured: Sequence[Mapping[str, Any]]) -> List[float]:
    """The time of each segment on the critical path of the ranks, the mean over the iterations.

    In each iteration, the offsets of the ranks (``_rank_offsets``) put their probe times on the
    clock of rank 0. A segment's time is then the time from the last rank at its start to the last
    rank at its end. Without offsets, a segment's time is its mean over the ranks.
    """
    # [ranks, segments, iterations]
    ms = np.array(
        [[segment["ms"] for segment in result["segments"]] for result in measured], dtype=np.float64
    )
    ranks, _, iterations = ms.shape
    # Each rank's probe times from the start of its forward.
    stamps = np.concatenate([np.zeros((ranks, 1, iterations)), np.cumsum(ms, axis=1)], axis=1)
    critical = []
    for iteration in range(iterations):
        times = stamps[:, :, iteration]
        offsets = _rank_offsets(times)
        if offsets is None:
            critical.append(ms[:, :, iteration].mean(axis=0))
        else:
            critical.append(np.diff((times - offsets[:, None]).max(axis=0)))
    return np.mean(critical, axis=0).tolist()


def aggregate(
    cases: Sequence[BreakdownCase], rank_results: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    """The breakdown of every case from the ranks' results (``runner.run_rank``)."""
    ranks = sorted(rank_results, key=lambda result: result["rank"])
    if not ranks:
        raise ValueError("no rank results")
    kinds = {int(layer): kind for layer, kind in ranks[0]["layer_kinds"].items()}
    tokens_per_decode_step = ranks[0]["tokens_per_decode_step"]
    forced = [result.get("forced_acceptance") for result in ranks]
    if any(value != forced[0] for value in forced):
        raise RuntimeError(f"the ranks pinned different acceptances: {forced}")
    module_layers = [result.get("module_layers") for result in ranks]
    if any(value != module_layers[0] for value in module_layers):
        raise RuntimeError("the ranks probed the modules of different layers")
    return {
        "world_size": len(ranks),
        "tokens_per_decode_step": tokens_per_decode_step,
        "forced_acceptance": forced[0],
        "module_layers": module_layers[0],
        "cases": {
            case.name: _aggregate_case(
                case,
                [result["rank"] for result in ranks],
                [result["cases"][case.name] for result in ranks],
                kinds,
                tokens_per_decode_step,
                module_layers[0],
            )
            for case in cases
        },
    }


def _aggregate_case(
    case: BreakdownCase,
    rank_ids: Sequence[int],
    measured: Sequence[Mapping[str, Any]],
    kinds: Mapping[int, str],
    tokens_per_decode_step: int,
    module_layers: Optional[Sequence[int]],
) -> Dict[str, Any]:
    layout = [(segment["name"], segment["layer"]) for segment in measured[0]["segments"]]
    timed = len(measured[0]["probed_forward_ms"])
    samples = int(measured[0].get("samples", 1))
    for result in measured[1:]:
        if [(segment["name"], segment["layer"]) for segment in result["segments"]] != layout:
            raise RuntimeError(f"case {case.name}: the ranks fired different probes")
        if len(result["probed_forward_ms"]) != timed:
            raise RuntimeError(f"case {case.name}: the ranks timed different numbers of forwards")
        if int(result.get("samples", 1)) != samples:
            raise RuntimeError(f"case {case.name}: the ranks ran different numbers of input sets")
    if timed % samples or len(measured[0]["forward_ms"]) % samples:
        raise RuntimeError(
            f"case {case.name}: the timed forwards are not the same number for each of the "
            f"{samples} input sets"
        )
    forward = _mean([_mean(result["forward_ms"]) for result in measured])
    probed = _mean([_mean(result["probed_forward_ms"]) for result in measured])
    segment_ms = _critical_path_ms(measured)

    model_segments: Dict[str, float] = defaultdict(float)
    layers: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for (name, layer), ms in zip(layout, segment_ms):
        if layer is None:
            model_segments[OTHER if name == FORWARD_END else name] += ms
        else:
            layers[layer][name] += ms
    # The other work is the last model segment of the report.
    if OTHER in model_segments:
        model_segments[OTHER] = model_segments.pop(OTHER)
    silent = sorted(set(kinds) - set(layers))
    if silent:
        raise RuntimeError(
            f"case {case.name}: decoder layers {silent} fired no probe; the forward must call each "
            "decoder layer of the breakdown spec through its layer methods"
        )
    unnamed = sorted(set(layers) - set(kinds)) if kinds else []
    if unnamed:
        raise RuntimeError(
            f"case {case.name}: decoder layers {unnamed} have no kind in the breakdown spec of the "
            "ModelCore"
        )
    probed_modules = None if module_layers is None else set(module_layers)

    def modules_probed(layer: int) -> bool:
        return probed_modules is None or layer in probed_modules

    groups: Dict[str, List[int]] = defaultdict(list)
    for layer in sorted(layers):
        groups[kinds.get(layer, DEFAULT_LAYER_KIND)].append(layer)
    by_kind: Dict[str, Dict[str, Any]] = {}
    modules: Dict[str, float] = defaultdict(float)
    for kind, members in groups.items():
        times = [sum(layers[layer].values()) for layer in members]
        with_modules = [layer for layer in members if modules_probed(layer)]
        names: List[str] = []
        for layer in with_modules:
            names += [name for name in layers[layer] if name not in names]
        segments = {
            name: _mean([layers[layer].get(name, 0.0) for layer in with_modules]) for name in names
        }
        # The kind's time, split by its modules' shares of the module-probed layers.
        probed_layer_ms = sum(segments.values())
        for name, ms in segments.items():
            modules[name] += sum(times) * ms / probed_layer_ms if probed_layer_ms else 0.0
        slowest = max(range(len(members)), key=times.__getitem__)
        by_kind[kind] = {
            "layers": len(members),
            "module_layers": with_modules,
            "total_ms": sum(times),
            "layer_ms": _mean(times),
            "slowest_layer": members[slowest],
            "slowest_ms": times[slowest],
            "segments_ms": segments,
        }
    ranks = [
        {
            "rank": rank,
            "forward_ms": _mean(result["forward_ms"]),
            "probed_forward_ms": _mean(result["probed_forward_ms"]),
        }
        for rank, result in zip(rank_ids, measured)
    ]
    # The tokens a request emitted per step, under one-engine speculative decoding.
    tokens: Dict[str, Any] = {}
    if all(result.get("tokens_per_step") for result in measured):
        for entry, result in zip(ranks, measured):
            entry["tokens_per_step"] = _mean(result["tokens_per_step"])
        tokens["tokens_per_step"] = _mean([entry["tokens_per_step"] for entry in ranks])
    extra: Dict[str, Any] = {}
    # The time of the model fills of the slowest rank (cache_fill: prefill).
    fills = [result["cache_fill_s"] for result in measured if "cache_fill_s" in result]
    if fills:
        extra["cache_fill_s"] = max(fills)
    if samples > 1:
        extra["input_sets"] = _input_set_spread(
            case, rank_ids, measured, kinds, tokens_per_decode_step, module_layers, samples
        )
    return {
        "phase": case.phase,
        "batch_size": case.batch_size,
        "input_len": case.input_len,
        "kv_len": case.kv_len,
        # The requests' sampling params as the case sets them; none when it sets none.
        "sampling": dict(case.sampling),
        "cache_fill": case.cache_fill,
        "decode_inputs": case.decode_inputs,
        "prompt_ids": case.prompt_ids,
        "num_tokens": case.num_tokens(tokens_per_decode_step),
        "samples": samples,
        # The timed forwards of each input set.
        "iterations": timed // samples,
        **tokens,
        "forward_ms": forward,
        "probed_forward_ms": probed,
        "probe_overhead_ms": probed - forward,
        "model_segments_ms": dict(model_segments),
        "layers_ms": sum(sum(segments.values()) for segments in layers.values()),
        "modules_ms": dict(modules),
        "layer_kinds": by_kind,
        "layers": [
            {
                "layer": layer,
                "kind": kinds.get(layer, DEFAULT_LAYER_KIND),
                "ms": sum(layers[layer].values()),
                **({"segments_ms": dict(layers[layer])} if modules_probed(layer) else {}),
            }
            for layer in sorted(layers)
        ],
        "ranks": ranks,
        **extra,
    }


def _input_set(result: Mapping[str, Any], index: int, samples: int) -> Dict[str, Any]:
    """Input set ``index`` of the ``samples`` sets of a rank's case result, as a result of one set."""

    def part(values: Sequence[Any]) -> List[Any]:
        size = len(values) // samples
        return list(values[index * size : (index + 1) * size])

    one = {
        **result,
        "samples": 1,
        "forward_ms": part(result["forward_ms"]),
        "probed_forward_ms": part(result["probed_forward_ms"]),
        "segments": [{**segment, "ms": part(segment["ms"])} for segment in result["segments"]],
    }
    if result.get("tokens_per_step"):
        one["tokens_per_step"] = part(result["tokens_per_step"])
    return one


def _input_set_spread(
    case: BreakdownCase,
    rank_ids: Sequence[int],
    measured: Sequence[Mapping[str, Any]],
    kinds: Mapping[int, str],
    tokens_per_decode_step: int,
    module_layers: Optional[Sequence[int]],
    samples: int,
) -> Dict[str, Any]:
    """The summary metrics of each input set of a case, and their median, minimum and maximum.

    Each set's breakdown comes from the iterations of that set on every rank.
    """
    per_set = [
        summary_metrics(
            _aggregate_case(
                case,
                rank_ids,
                [_input_set(result, index, samples) for result in measured],
                kinds,
                tokens_per_decode_step,
                module_layers,
            )
        )
        for index in range(samples)
    ]
    names = list(per_set[0])
    return {
        "metrics": per_set,
        "median": {name: float(np.median([m[name] for m in per_set])) for name in names},
        "min": {name: min(m[name] for m in per_set) for name in names},
        "max": {name: max(m[name] for m in per_set) for name in names},
    }


def summary_metrics(case_result: Mapping[str, Any]) -> Dict[str, float]:
    """A case's summary metrics in milliseconds, in report order.

    The metrics are these:

    * ``forward`` (the reference without probes), ``probed_forward`` and ``probe_overhead``;
    * the model segments by name, but not :data:`OTHER`;
    * ``layers``: all the decoder layers;
    * ``layers_<segment>``: the time of each module over the layers of the kinds whose modules were probed. These
      times add up to the time of these layers.
    * ``<kind>``: for each layer kind, the mean time of its layers;
    * ``<kind>_slowest``: the time of the slowest layer of a kind that has more than one layer;
    * ``<kind>_<segment>``: the mean time of each module in the probed layers of the kind.
    """
    metrics = {
        "forward": case_result["forward_ms"],
        "probed_forward": case_result["probed_forward_ms"],
        "probe_overhead": case_result["probe_overhead_ms"],
    }

    def add(name: str, ms: float) -> None:
        metric = _metric_name(name)
        if metric in metrics:
            raise ValueError(
                f"two summary metrics are named {metric!r}; rename a probe or a layer kind"
            )
        metrics[metric] = ms

    for name, ms in case_result["model_segments_ms"].items():
        if name != OTHER:
            add(name, ms)
    add("layers", case_result["layers_ms"])
    for name, ms in case_result["modules_ms"].items():
        add(f"layers_{name}", ms)
    for kind, summary in case_result["layer_kinds"].items():
        add(kind, summary["layer_ms"])
        if summary["layers"] > 1:
            add(f"{kind}_slowest", summary["slowest_ms"])
        for name, ms in summary["segments_ms"].items():
            add(f"{kind}_{name}", ms)
    return metrics


def _metric_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def metric_lines(result: Mapping[str, Any]) -> List[str]:
    """Every case's summary metrics, one ``E2E Breakdown <case> <metric> (ms): <value>`` line each."""
    return [
        f"E2E Breakdown {case} {metric} (ms): {value:.4f}"
        for case, case_result in result["cases"].items()
        for metric, value in summary_metrics(case_result).items()
    ]


def format_table(result: Mapping[str, Any], case: Optional[str] = None) -> str:
    """A readable table of the breakdown of ``case`` (every case when None).

    The ``inputs`` and ``kv_cache`` of ``result`` are the directories of the data files that
    replace the lengths, the token ids and the cache fill of the cases (``data_files``).
    """
    lines = []
    input_files, cache_files = result.get("inputs"), result.get("kv_cache")
    for name, case_result in result["cases"].items():
        if case is not None and name != case:
            continue
        forward = case_result["forward_ms"]
        sampling = case_result.get("sampling")
        samples = case_result.get("samples", 1)
        fill = "the KV cache files" if cache_files else case_result.get("cache_fill", "random")
        if "cache_fill_s" in case_result:
            fill += f" ({case_result['cache_fill_s']:.1f} s of model fills)"
        if input_files:
            requests = "requests of the input files"
        else:
            cached = (
                "the cached tokens of the KV cache files"
                if cache_files
                else f"{case_result['kv_len']} cached"
            )
            requests = f"requests x {case_result['input_len']} new tokens on {cached}"
        lines.append(
            f"{name}: {case_result['phase']}, {case_result['batch_size']} {requests}, "
            + (
                "sampling " + ", ".join(f"{key}={value}" for key, value in sampling.items())
                if sampling
                else "greedy"
            )
            + f", cache fill {fill}, "
            + (
                "the model's decode tokens, "
                if case_result.get("decode_inputs") == MODEL_INPUTS and not input_files
                else ""
            )
            + (f"{samples} input sets x " if samples > 1 else "")
            + f"{case_result['iterations']} iterations x {result['world_size']} ranks"
        )
        sets = case_result.get("input_sets")

        def spread(metric: str) -> str:
            """The range and the median of ``metric`` over the input sets, or nothing."""
            if sets is None or metric not in sets["median"]:
                return ""
            return (
                f"  sets {sets['min'][metric]:.3f}..{sets['max'][metric]:.3f}, "
                f"median {sets['median'][metric]:.3f}"
            )

        if sets is not None:
            lines.append(f"  times: the means over the {samples} input sets")
        lines.append(f"  {'forward (unprobed)':<28}{forward:>10.3f} ms{spread('forward')}")
        lines.append(
            f"  {'forward (probed)':<28}{case_result['probed_forward_ms']:>10.3f} ms"
            f"  (+{case_result['probe_overhead_ms']:.3f}){spread('probed_forward')}"
        )
        if "tokens_per_step" in case_result:
            lines.append(
                f"  {'tokens per request, step':<28}{case_result['tokens_per_step']:>10.3f}"
                f"     ({FORCE_ACCEPTED_TOKENS_ENV}={result['forced_acceptance']})"
            )
        probed = case_result["probed_forward_ms"] or 1.0
        for segment, ms in case_result["model_segments_ms"].items():
            label = "other, not split" if segment == OTHER else segment
            metric = "" if segment == OTHER else _metric_name(segment)
            lines.append(f"  {label:<28}{ms:>10.3f} ms {100 * ms / probed:>6.1f}%{spread(metric)}")
        layers_ms = case_result["layers_ms"]
        lines.append(
            f"  {'layers':<28}{layers_ms:>10.3f} ms {100 * layers_ms / probed:>6.1f}%"
            f"{spread('layers')}"
        )
        lines.append("  layers, by module: each kind's time split by its probed modules' shares")
        for segment, ms in case_result["modules_ms"].items():
            lines.append(
                f"    {segment:<26}{ms:>10.3f} ms {100 * ms / probed:>6.1f}%"
                f"{spread(_metric_name(f'layers_{segment}'))}"
            )
        whole_ms = sum(
            summary["total_ms"]
            for summary in case_result["layer_kinds"].values()
            if not summary["module_layers"]
        )
        if whole_ms:
            lines.append(
                f"    {'kinds timed whole':<26}{whole_ms:>10.3f} ms {100 * whole_ms / probed:>6.1f}%"
            )
        lines.append("  layers, by kind: the mean layer, and the modules of the probed layers")
        for kind, summary in case_result["layer_kinds"].items():
            share = 100 * summary["total_ms"] / probed
            slowest = (
                f", slowest L{summary['slowest_layer']} {summary['slowest_ms']:.3f} ms"
                if summary["layers"] > 1
                else ""
            )
            lines.append(
                f"    {kind + ' x' + str(summary['layers']):<26}{summary['layer_ms']:>10.3f} ms "
                f"{share:>6.1f}%{slowest}{spread(_metric_name(kind))}"
            )
            if not summary["module_layers"]:
                continue
            # The module means add up to the probed layers' mean.
            probed_layer_ms = sum(summary["segments_ms"].values())
            probed_layers = " ".join(f"L{layer}" for layer in summary["module_layers"])
            lines.append(f"      modules of {probed_layers}: {probed_layer_ms:.3f} ms")
            for segment, ms in summary["segments_ms"].items():
                lines.append(
                    f"      {segment:<24}{ms:>10.3f} ms {100 * ms / (probed_layer_ms or 1.0):>6.1f}%"
                    f"{spread(_metric_name(f'{kind}_{segment}'))}"
                )
    return "\n".join(lines)
