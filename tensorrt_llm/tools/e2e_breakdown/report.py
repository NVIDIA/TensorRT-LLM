# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The breakdown of each case from every rank's measurements, and its summary metrics.

A case's times are means: over its timed iterations on each rank, then over the ranks. Means
keep the segments adding up to the probed forward. The ranks start every timed forward after a
barrier across their GPUs (the runner's start barrier). The segment of a rank holds all the work
that the main stream of that rank waited for. This includes the wait of a collective for a slower
rank. Thus the segments of the ranks are different even where their forwards agree.

Every decoder layer has its time. A layer kind's module times are their means in the layers of the
kind whose modules were probed (``cases.module_layers``). A module's time over all layers splits
each kind's time by the module's share of those layers. Thus the modules add up to the layers of
the kinds whose modules were probed. A kind in the ``whole_kinds`` of the spec has no modules.

The model segments are the segments that the model marks of the spec name. :data:`OTHER` holds the
other work outside the layers, which includes the segment that ends the forward. It has no summary
metric.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .cases import FORCE_ACCEPTED_TOKENS_ENV, BreakdownCase
from .spec import FORWARD_END, OTHER

#: The kind of the layers that have no kind in the breakdown spec of the ModelCore.
DEFAULT_LAYER_KIND = "layer"


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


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
    for result in measured[1:]:
        if [(segment["name"], segment["layer"]) for segment in result["segments"]] != layout:
            raise RuntimeError(f"case {case.name}: the ranks fired different probes")
    forward = _mean([_mean(result["forward_ms"]) for result in measured])
    probed = _mean([_mean(result["probed_forward_ms"]) for result in measured])
    segment_ms = [
        _mean([_mean(result["segments"][i]["ms"]) for result in measured])
        for i in range(len(layout))
    ]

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
    return {
        "phase": case.phase,
        "batch_size": case.batch_size,
        "input_len": case.input_len,
        "kv_len": case.kv_len,
        # The requests' sampling params as the case sets them; none when it sets none.
        "sampling": dict(case.sampling),
        "num_tokens": case.num_tokens(tokens_per_decode_step),
        "iterations": len(measured[0]["probed_forward_ms"]),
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
    """A readable table of the breakdown of ``case`` (every case when None)."""
    lines = []
    for name, case_result in result["cases"].items():
        if case is not None and name != case:
            continue
        forward = case_result["forward_ms"]
        sampling = case_result.get("sampling")
        lines.append(
            f"{name}: {case_result['phase']}, {case_result['batch_size']} requests x "
            f"{case_result['input_len']} new tokens on {case_result['kv_len']} cached, "
            + (
                "sampling " + ", ".join(f"{key}={value}" for key, value in sampling.items())
                if sampling
                else "greedy"
            )
            + f", {case_result['iterations']} iterations x {result['world_size']} ranks"
        )
        lines.append(f"  {'forward (unprobed)':<28}{forward:>10.3f} ms")
        lines.append(
            f"  {'forward (probed)':<28}{case_result['probed_forward_ms']:>10.3f} ms"
            f"  (+{case_result['probe_overhead_ms']:.3f})"
        )
        if "tokens_per_step" in case_result:
            lines.append(
                f"  {'tokens per request, step':<28}{case_result['tokens_per_step']:>10.3f}"
                f"     ({FORCE_ACCEPTED_TOKENS_ENV}={result['forced_acceptance']})"
            )
        probed = case_result["probed_forward_ms"] or 1.0
        for segment, ms in case_result["model_segments_ms"].items():
            label = "other, not split" if segment == OTHER else segment
            lines.append(f"  {label:<28}{ms:>10.3f} ms {100 * ms / probed:>6.1f}%")
        layers_ms = case_result["layers_ms"]
        lines.append(f"  {'layers':<28}{layers_ms:>10.3f} ms {100 * layers_ms / probed:>6.1f}%")
        lines.append("  layers, by module: each kind's time split by its probed modules' shares")
        for segment, ms in case_result["modules_ms"].items():
            lines.append(f"    {segment:<26}{ms:>10.3f} ms {100 * ms / probed:>6.1f}%")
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
                f"{share:>6.1f}%{slowest}"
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
                )
    return "\n".join(lines)
