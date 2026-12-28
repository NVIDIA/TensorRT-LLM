# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Print generation attention timings as CSV, one row per probe and module variant.

    target=glm_5_3_flash_fp8__sm_10x__tp4
    gpu='NVIDIA GB300'
    python compare_attention.py breakdown.json forest.json --gpu "$gpu" --target "$target"
    python compare_attention.py breakdown.json */results.json --gpu "$gpu" --target "$target"

Use one breakdown per invocation. Set --gpu to the device name in the module report.
When the breakdown records a checkpoint path, supply its exact ModelCore ID with
--target. Missing GPU or target information leaves the timing deltas empty.
Forest timings use the median of the latest run. Raw timings use the moduleperf score.
The breakdown reports a mean. Probe boundaries and statistics can differ, so the report
shows descriptive deltas relative to the breakdown. A reference layer identifies the
production recipe, not a measured layer number in the synthetic workload.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from statistics import median

if __package__:
    from . import specs
else:
    import specs

# Reference layers in recipes/production/{deepseek_v41,kimi_k31,glm5_next}_attention.py.
_REFERENCE = {
    "inkling_2_small_nvfp4__sm_103__tep4": ("inkling2", None),
    "flash_nvfp4__sm_103__dep": ("deepseek_v41", 2),
    "kimi_k31_pro_mxfp4__sm_10x__default": ("kimi_k31", 0),
    "kimi_k31_pro_nvfp4__sm_107__helix8": ("kimi_k31", 0),
    "glm_5_3_flash_fp8__sm_10x__tp4": ("glm5_next", 1),
}
_METRIC = "gpu_time_median_ms"


def _family(model: str) -> str | None:
    if model in _REFERENCE:
        return _REFERENCE[model][0]
    name = re.sub(r"[^a-z0-9]", "", model.lower())
    for token, family in (
        ("inkling2", "inkling2"),
        ("deepseekv41", "deepseek_v41"),
        ("kimik31", "kimi_k31"),
        ("glm53", "glm5_next"),
        ("glm5next", "glm5_next"),
    ):
        if token in name:
            return family
    return None


@cache
def _catalog() -> dict[str, Mapping]:
    # Forest truncates shape JSON. Only the full candidate hash identifies a local case.
    configs = {}
    for path in sorted(Path(__file__).with_name("cases").rglob("*attention*.csv")):
        for record in specs.load_case_rows(path)[1]:
            if record.row["model"] in _REFERENCE:
                run = specs.make_run_spec(specs.case_spec_from_attention_row(record.row))
                configs[run.candidate_id] = run.requested_config
    return configs


def _forest(row: dict) -> dict | None:
    candidate = row["test_name"]
    parts = candidate.split("__")
    if parts[0] != "attention" or len(parts) < 7:
        return None
    model = "__".join(parts[2:-4])
    if model not in _REFERENCE or parts[1] not in ("v2_module", "v2_faked"):
        return None
    config = _catalog().get(candidate)
    issues = []
    if not config:
        issues.append("unknown_candidate")
    if row.get("historical"):
        issues.append("historical")
    if row.get("primary_metric") != _METRIC:
        issues.append("unexpected_metric")
    values = row.get("sparkline_values") or []
    run_ids = row.get("sparkline_run_ids") or []
    latest = values[-1:]
    if run_ids and run_ids[-1] and len(run_ids) == len(values):
        latest = [value for value, run in zip(values, run_ids) if run == run_ids[-1]]
    versions = row.get("sparkline_versions") or []
    return dict(
        config=config or {"model": model, "impl": parts[1]},
        candidate=candidate,
        gpu=row.get("gpu"),
        phase=row.get("phase"),
        issues=issues,
        ms=median(latest)
        if latest and all(_time(v) for v in latest) and row.get("primary_metric") == _METRIC
        else None,
        statistic=f"forest.latest_run_median.{_METRIC}",
        version=versions[-1] if versions else None,
    )


def _modules(path: Path) -> Iterator[dict]:
    payload = json.loads(path.read_text())
    if "rows" in payload:
        for row in payload["rows"]:
            module = _forest(row)
            if module:
                yield module
        return
    for row in payload["results"]:
        config = row["requested_config"]
        if config.get("module") != "attention" or config.get("impl") not in (
            "v2_module",
            "v2_faked",
        ):
            continue
        if config.get("model") not in _REFERENCE:
            continue
        latency = row.get("latency_ms") or {}
        success = row.get("status") == "success"
        yield dict(
            config=config,
            candidate=row.get("candidate_id"),
            phase=config.get("phase"),
            gpu=(row.get("environment") or payload.get("environment") or {}).get("device_name"),
            issues=[] if success else [f"status:{row.get('status')}"],
            ms=latency.get("score") if success else None,
            statistic=latency.get("score_type"),
            version=row.get("version_id") or payload.get("version_id"),
        )


def _time(value: float | None) -> float | None:
    if (
        not isinstance(value, bool)
        and isinstance(value, (float, int))
        and math.isfinite(value)
        and value > 0
    ):
        return value
    return None


def _compare(probe: dict, module: dict) -> dict:
    config = module.get("config", {})
    model = config.get("model")
    reference = _REFERENCE[model][1] if model else None
    issues = list(module.get("issues", []))
    family = _family(model or "")
    if family == "inkling2":
        reference = 0 if config.get("attention_window_size") else 1
        issues.append("eager_vs_graph")
    if family == "glm5_next":
        issues.append("staggered_module_history")
    if not module:
        issues.append("no_module")
    elif module.get("phase") != "generation":
        issues.append("missing_phase" if not module.get("phase") else "phase_mismatch")
    if not probe["model"]:
        issues.append("missing_model")
    quant = re.search(r"nvfp4|mxfp4|fp8", Path(probe["model"]).name.lower())
    if model and quant and quant.group() not in model:
        issues.append("quant_mismatch")
    variant = config.get("index_pattern") or config.get("kv_page_pattern")
    if config.get("impl") == "v2_faked" and not variant:
        issues.append("missing_pattern")
    dimensions = dict(
        target=model,
        layer=reference,
        batch_size=config.get("batch_size"),
        kv_len=config.get("num_cached_tokens"),
        tokens=config.get("predicted_tokens_per_seq"),
        gpu=module.get("gpu"),
        world_size=config.get("world_size"),
    )
    for key, value in dimensions.items():
        if key == "layer" and family in ("inkling2", "kimi_k31", "glm5_next"):
            # The isolated holder assigns its own layer numbers.
            continue
        if (
            key == "world_size"
            and family in ("deepseek_v41", "kimi_k31", "glm5_next")
            and value == 1
        ):
            if probe[key] != 1:
                issues.append("isolated_rank")
            continue
        if probe[key] in (None, "") or value in (None, ""):
            issues.append(f"missing_{key}")
        elif probe[key] != value:
            issues.append(f"{key}_mismatch")
    for metadata in ("version", "statistic", "candidate"):
        if module and not module.get(metadata):
            issues.append(f"missing_{metadata}")
    ms = _time(module.get("ms"))
    if ms is None:
        issues.append("missing_module_ms")
    if probe["attn_ms"] is None:
        issues.append("missing_attn_ms")
    delta = None
    if (
        ms
        and probe["attn_ms"]
        and not any(
            issue.endswith("_mismatch")
            and issue != "target_mismatch"
            or issue.startswith(("missing_", "unknown_"))
            for issue in issues
        )
    ):
        delta = ms - probe["attn_ms"]
    return {
        **probe,
        "delta_ms": delta,
        "delta_pct": 100 * delta / probe["attn_ms"] if delta is not None else None,
        "impl": config.get("impl"),
        "pattern": variant,
        **{f"module_{key}": value for key, value in dimensions.items()},
        "module_ms": ms,
        "statistic": module.get("statistic"),
        "version": module.get("version"),
        "candidate_id": module.get("candidate"),
        "issues": ";".join(issues),
    }


def main() -> None:
    """Compare one perf-sanity breakdown to local Forest Trends or moduleperf reports."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("breakdown", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--target", help="Actual ModelCore ID of the breakdown, not the module ID")
    parser.add_argument(
        "--family",
        choices=sorted({family for family, _ in _REFERENCE.values()}),
        help="Family for an opaque checkpoint path",
    )
    parser.add_argument("--gpu", help="GPU name of the breakdown")
    args = parser.parse_args()
    report = json.loads(args.breakdown.read_text())
    model = report.get("model") or ""
    target = args.target or (model if model in _REFERENCE else None)
    families = {args.family, _family(model), _family(target or "")} - {None}
    if len(families) != 1:
        parser.error("Supply a --family consistent with the breakdown model and --target")
    family = families.pop()
    modules = [
        item
        for path in args.reports
        for item in _modules(path)
        if _family(item["config"]["model"]) == family
    ]
    modules.sort(key=lambda item: (item["config"]["model"], item["candidate"] or ""))
    writer = None
    for name, case in report["cases"].items():
        if case["phase"] != "decode":
            continue
        layers = [layer for layer in case["layers"] if "segments_ms" in layer]
        for layer in layers or [{}]:
            kind = layer.get("kind")
            if kind and family in ("glm5_next", "kimi_k31") and not kind.startswith("mla"):
                continue
            if (
                kind
                and family == "deepseek_v41"
                and (layer.get("layer") != 2 or not kind.startswith("ratio2_kv_index"))
            ):
                continue
            probe = dict(
                cache_fill=case.get("cache_fill"),
                decode_mode=report.get("decode_mode"),
                model=model,
                target=target,
                case=name,
                batch_size=case.get("batch_size"),
                kv_len=case.get("kv_len"),
                tokens=report.get("tokens_per_decode_step"),
                gpu=args.gpu,
                world_size=report.get("world_size"),
                layer=layer.get("layer"),
                kind=layer.get("kind"),
                attn_ms=_time(layer.get("segments_ms", {}).get("attn")),
            )
            eligible = modules
            if family == "inkling2" and kind:
                eligible = [
                    item
                    for item in modules
                    if bool(item["config"].get("attention_window_size")) == (kind == "sliding")
                ]
            for module in eligible or [{}]:
                result = _compare(probe, module)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
    if writer is None:
        parser.error("No decode cases in the breakdown")


if __name__ == "__main__":
    main()
