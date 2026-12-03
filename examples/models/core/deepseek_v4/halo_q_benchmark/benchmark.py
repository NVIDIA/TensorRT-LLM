# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure context-only DeepSeek-V4-Pro NVFP4 throughput with HALO-Q on 16 GB200s."""

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

REPEATS = 64
CONCURRENCY = 12288
CONFIG = Path(__file__).resolve().with_name("dep16.yaml")


def prepare(model: Path, corpus: Path, output: Path) -> None:
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    prompts = []
    for split in ("train", "test"):
        table = pq.read_table(corpus / f"{split}-00000-of-00001.parquet", columns=["question"])
        prompts.extend(item.ids for item in tokenizer.encode_batch(table["question"].to_pylist()))
    if not prompts or not all(prompts):
        raise ValueError("Expected nonempty tokenized questions")
    with output.open("x") as stream:
        for repeat in range(REPEATS):
            for index, ids in enumerate(prompts):
                entry = {
                    "task_id": repeat * len(prompts) + index,
                    "input_ids": ids,
                    "output_tokens": 1,
                }
                stream.write(json.dumps(entry, separators=(",", ":")) + "\n")


def measure(model: Path, dataset: Path, output: Path, build_id: str) -> None:
    # Hash the actual input and count requests so a partial report cannot pass.
    checksum = hashlib.sha256()
    num_requests = 0
    with dataset.open("rb") as stream:
        for num_requests, line in enumerate(stream, 1):
            checksum.update(line)
    if not num_requests:
        raise ValueError("Empty benchmark dataset")
    if os.getenv("MEGAMOE_TACTIC_AUTOTUNE") != "1" or "TLLM_AUTOTUNER_CACHE_PATH" in os.environ:
        raise ValueError("Enable MegaMoE tactic tuning with no persistent autotuner cache")
    if os.getenv("ENABLE_PERFECT_ROUTER"):
        raise ValueError("Unset ENABLE_PERFECT_ROUTER to exercise routing on the prompts")

    workload = {
        "build_id": build_id,
        "nodes": os.environ["SLURM_STEP_NODELIST"],
        "checkpoint": str(model.resolve(strict=True)),
        "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "dataset_sha256": checksum.hexdigest(),
        "num_requests": num_requests,
        "concurrency": CONCURRENCY,
    }
    output.mkdir(parents=True, exist_ok=False)
    gc.disable()
    from tensorrt_llm.commands.bench import main as bench

    # Keep paths as individual arguments; the fixed options match the DEP16 recipe.
    args = [
        "--model",
        str(model),
        "--model_path",
        str(model),
        "--workspace",
        str(output / "workspace"),
    ]
    args += "throughput --backend pytorch --tp 16 --pp 1 --ep 16".split()
    args += "--max_batch_size 256 --max_num_tokens 8192 --max_seq_len 8192".split()
    args += "--enable_chunked_context --kv_cache_free_gpu_mem_fraction 0.8 --scheduler_policy max_utilization".split()
    args += ["--config", str(CONFIG), "--dataset", str(dataset), "--concurrency", str(CONCURRENCY)]
    args += ["--report_json", str(output / "report.json")]
    bench.main(args=args, standalone_mode=False)
    (output / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")


def sample(directory: Path) -> tuple[str, dict, float]:
    workload = json.loads((directory / "workload.json").read_text())
    report = json.loads((directory / "report.json").read_text())
    build = workload.pop("build_id")
    identity = ("nodes", "checkpoint", "config_sha256", "dataset_sha256", "concurrency")
    requests = report["request_info"]
    if not build or not all(workload.get(key) for key in identity):
        raise ValueError(f"{directory}: incomplete workload identity")
    if (
        workload["num_requests"] <= 0
        or requests["num_requests"] != workload["num_requests"]
        or requests["avg_output_length"] != 1
    ):
        raise ValueError(f"{directory}: incomplete run or requests with multiple output tokens")
    world = report["world_info"]
    gpu = report["machine"]["name"]
    if not gpu or any(world[key] != 16 for key in ("ep_size", "tp_size", "world_size")):
        raise ValueError(f"{directory}: missing GPU identity or unexpected DEP16 topology")
    rate = report["performance"]["output_throughput_per_gpu_tok_s"]
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{directory}: invalid output throughput {rate}")
    return build, workload | {"gpu": gpu}, rate


def compare(reference: list[Path], candidate: list[Path], max_drop_pct: float | None) -> bool:
    if not reference or len(reference) != len(candidate):
        raise ValueError("Provide one candidate run for each reference run")
    if max_drop_pct is not None:
        if len(reference) < 3:
            raise ValueError("A regression budget requires at least three pairs")
        if not 0 < max_drop_pct < 100:
            raise ValueError("The maximum percentage drop must be between zero and 100")
    if len({path.resolve() for path in reference + candidate}) != len(reference) + len(candidate):
        raise ValueError("Each sample must come from a distinct run directory")

    ratios = []
    run_identity = None
    for ref_dir, cand_dir in zip(reference, candidate):
        ref_build, ref, ref_rate = sample(ref_dir)
        cand_build, cand, cand_rate = sample(cand_dir)
        if ref != cand:
            raise ValueError(f"Incompatible runs: {ref_dir} and {cand_dir}")
        # Node sets may vary between pairs. Each pair uses the same nodes.
        identity = (ref_build, cand_build, {k: v for k, v in ref.items() if k != "nodes"})
        if run_identity is not None and run_identity != identity:
            raise ValueError("All pairs must use the same builds, hardware type, and workload")
        run_identity = identity
        ratios.append(cand_rate / ref_rate)
        print(
            f"{ref_build} {ref_rate:.2f} -> {cand_build} {cand_rate:.2f} req/s/GPU ({100 * (ratios[-1] - 1):+.2f}%)"
        )
    median = statistics.median(ratios)
    change = 100 * (median - 1)
    print(f"Median paired throughput change {change:+.2f}%")
    if max_drop_pct is None:
        print("Report only (no regression budget supplied).")
        return True
    print(f"Allowed throughput drop {max_drop_pct:g}%")
    return median >= 1 - max_drop_pct / 100


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Build the one-token GSM8K workload")
    prep.add_argument("model", type=Path)
    prep.add_argument(
        "corpus", type=Path, help="GSM8K main directory containing its two parquet files"
    )
    prep.add_argument("output", type=Path)
    run = commands.add_parser("measure", help="Run once under trtllm-llmapi-launch")
    run.add_argument("model", type=Path)
    run.add_argument("dataset", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument(
        "--build-id", required=True, help="Commit or image digest of the installed build"
    )
    check = commands.add_parser("compare", help="Compare paired known-good and candidate runs")
    check.add_argument("--reference", nargs="+", type=Path, required=True)
    check.add_argument("--candidate", nargs="+", type=Path, required=True)
    check.add_argument("--max-drop-pct", type=float, help="Fail on a larger median drop")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.model, args.corpus, args.output)
    elif args.command == "measure":
        measure(args.model, args.dataset, args.output, args.build_id)
    elif not compare(args.reference, args.candidate, args.max_drop_pct):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
