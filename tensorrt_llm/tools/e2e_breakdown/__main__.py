# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time the forward breakdown of a modeling_v2 target.

The engine is the one a serving configuration builds (see ``tensorrt_llm.tools.e2e_breakdown``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

import yaml

from tensorrt_llm.logger import severity_map

from .cases import DEFAULT_MODULE_LAYERS_PER_KIND, load_cases

#: The weights of the engine: ``dummy`` (random values of the checkpoint's shapes) or ``auto``.
LOAD_FORMATS = ("dummy", "auto")


def _layers_per_kind(value: str) -> Optional[int]:
    if value == "all":
        return None
    try:
        count = int(value)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError(f"{value!r} is neither 'all' nor an integer >= 1")
    return count


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tensorrt_llm.tools.e2e_breakdown", description=__doc__
    )
    parser.add_argument(
        "--model",
        required=True,
        help="checkpoint directory; with --load-format dummy only its configuration is read",
    )
    parser.add_argument(
        "--config", help="serving configuration YAML, as trtllm-serve --config reads it"
    )
    parser.add_argument(
        "--cases",
        required=True,
        help="YAML or JSON list of cases: name, batch_size, input_len, and optionally kv_len, "
        "iterations, samples, sampling, cache_fill, decode_inputs and prompt_ids",
    )
    parser.add_argument(
        "--breakdown-dir",
        help="directory of the breakdown modules of the targets, <dir>/<family>/<target>.py; "
        "without one for the target, the tool times only whole forwards",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="timed forwards per case, input set and probe mode",
    )
    parser.add_argument("--warmup", type=int, default=3, help="untimed forwards before them")
    parser.add_argument(
        "--seed", type=int, default=0, help="seed of the cache contents and the token ids"
    )
    parser.add_argument(
        "--load-format",
        choices=LOAD_FORMATS,
        help="dummy: random weights of the checkpoint's shapes; auto: the checkpoint's weights. "
        "The default is the load_format of the --config file, else dummy",
    )
    parser.add_argument(
        "--module-layers-per-kind",
        type=_layers_per_kind,
        default=DEFAULT_MODULE_LAYERS_PER_KIND,
        help="decoder layers of each layer kind whose modules are probed, evenly spaced, or 'all'; "
        "every layer is timed",
    )
    parser.add_argument(
        "--output", help="write the full breakdown, every layer included, to this JSON file"
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=tuple(severity_map),
        help="log level of this process and of rank 0, unless TLLM_LOG_LEVEL sets it",
    )
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.warmup < 0:
        parser.error("--iterations must be >= 1 and --warmup >= 0")
    if not os.path.isdir(args.model):
        parser.error(f"--model {args.model}: not a checkpoint directory")
    if args.breakdown_dir is not None and not os.path.isdir(args.breakdown_dir):
        parser.error(f"--breakdown-dir {args.breakdown_dir}: not a directory")
    config = {}
    if args.config is not None:
        with open(args.config) as f:
            config = yaml.safe_load(f) or {}
        if not isinstance(config, dict):
            parser.error(f"--config {args.config}: the configuration must be a mapping")
    load_format = args.load_format or str(config.get("load_format") or "dummy").lower()
    if load_format not in LOAD_FORMATS:
        parser.error(
            f"--config {args.config}: load_format {config.get('load_format')!r} is not one of "
            f"{', '.join(LOAD_FORMATS)}"
        )
    cases = load_cases(args.cases)

    from .report import aggregate, format_table, metric_lines
    from .runner import run_breakdown

    rank_results = run_breakdown(
        args.model,
        config,
        cases,
        iterations=args.iterations,
        warmup=args.warmup,
        seed=args.seed,
        load_format=load_format,
        log_level=args.log_level,
        module_layers_per_kind=args.module_layers_per_kind,
        breakdown_dir=None if args.breakdown_dir is None else os.path.abspath(args.breakdown_dir),
    )
    breakdown = aggregate(cases, rank_results)
    result = {
        "model": args.model,
        "seed": args.seed,
        "load_format": load_format,
        "decode_mode": "eager" if config.get("cuda_graph_config", {}) is None else "graph",
        **breakdown,
    }
    for name, case_result in breakdown["cases"].items():
        attention = [
            layer for layer in case_result["layers"] if "attn" in layer.get("segments_ms", {})
        ]
        if (
            args.breakdown_dir
            and case_result["phase"] == "decode"
            and case_result["cache_fill"] == "prefill"
        ):
            if not attention or "cache_fill_s" not in case_result:
                raise RuntimeError(f"{name}: missing attention probes or model prefill")
            print(f"Decode attention {name}: {json.dumps(attention)}")
    print(format_table(result))
    for line in metric_lines(result):
        print(line)
    sys.stdout.flush()
    if args.output is not None:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
