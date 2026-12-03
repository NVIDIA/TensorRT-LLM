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

QUESTIONS = 8792
REPEATS = 64
REQUESTS = QUESTIONS * REPEATS
CONCURRENCY = 12288
CONFIG = Path(__file__).resolve().with_name("dep16.yaml")
# Digest of the complete JSONL generated from the GSM8K main splits and NVFP4 tokenizer.
DATASET_SHA256 = "fb98caed5683f155cd3f5f0afaf64a2621d75a8af4d1148435e68270be5e4c5b"


def prepare(model: Path, corpus: Path, output: Path) -> None:
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    prompts = []
    for split in ("train", "test"):
        table = pq.read_table(corpus / f"{split}-00000-of-00001.parquet", columns=["question"])
        prompts.extend(item.ids for item in tokenizer.encode_batch(table["question"].to_pylist()))
    if len(prompts) != QUESTIONS or not all(prompts):
        raise ValueError(f"Expected {QUESTIONS} nonempty GSM8K questions")
    with output.open("x") as stream:
        for repeat in range(REPEATS):
            for index, ids in enumerate(prompts):
                entry = {
                    "task_id": repeat * QUESTIONS + index,
                    "input_ids": ids,
                    "output_tokens": 1,
                }
                stream.write(json.dumps(entry, separators=(",", ":")) + "\n")


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def measure(model: Path, dataset: Path, output: Path, build_id: str) -> None:
    model = model.resolve(strict=True)
    config_json = model / "config.json"
    config = json.loads(config_json.read_text())
    if (
        "DeepseekV4ForCausalLM" not in config.get("architectures", [])
        or config.get("n_routed_experts") != 384
        or config.get("quantization_config", {}).get("moe_quant_algo") != "NVFP4"
    ):
        raise ValueError("This workload requires the DeepSeek-V4-Pro NVFP4 checkpoint")
    if (
        os.environ.get("SLURM_STEP_NUM_NODES") != "4"
        or os.environ.get("SLURM_STEP_NUM_TASKS") != "16"
    ):
        raise ValueError("Launch with a four-node Slurm step, four MPI ranks per node")

    workload = {
        "build_id": build_id,
        "nodes": os.environ["SLURM_STEP_NODELIST"],
        "checkpoint": str(model),
        "config_sha256": digest(CONFIG),
        "model_config_sha256": digest(config_json),
        "tokenizer_sha256": digest(model / "tokenizer.json"),
        "dataset_sha256": digest(dataset),
        "concurrency": CONCURRENCY,
    }
    # The launcher starts the other ranks before it runs this process.
    for key, value in {
        "CUDA_SCALE_LAUNCH_QUEUES": "4x",
        "MEGAMOE_TACTIC_AUTOTUNE": "1",
        "MEGAMOE_COMBINE_FORMAT": "16e2m1xbf16",
        "TRTLLM_WORKER_DISABLE_GC": "1",
        "TRTLLM_PROXY_BATCH_REQUESTS": "1",
    }.items():
        if os.environ.get(key) != value:
            raise ValueError(f"Export {key}={value} before launching the workers")
    if os.environ.get("ENABLE_PERFECT_ROUTER"):
        raise ValueError("Unset ENABLE_PERFECT_ROUTER to measure routing on the prompts")
    if "TLLM_AUTOTUNER_CACHE_PATH" in os.environ:
        raise ValueError("Unset TLLM_AUTOTUNER_CACHE_PATH so each run tunes from scratch")
    if workload["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("Generate the pinned GSM8K input with the prepare command")

    gc.disable()
    from tensorrt_llm.commands.bench import main as bench
    from tensorrt_llm.llmapi.llm_args import MoePerLayerDynamicLoadBalancerConfig

    planner = MoePerLayerDynamicLoadBalancerConfig.model_fields.get("planner")
    if planner is not None and planner.default != "halo_q":
        raise ValueError("This workload requires the default dynamic EPLB planner to be HALO-Q")

    output.mkdir(parents=True, exist_ok=False)
    bench.main(
        args=[
            "--model",
            str(model),
            "--model_path",
            str(model),
            "--workspace",
            str(output / "workspace"),
            "throughput",
            "--backend",
            "pytorch",
            "--config",
            str(CONFIG),
            "--tp",
            "16",
            "--pp",
            "1",
            "--ep",
            "16",
            "--max_batch_size",
            "256",
            "--max_num_tokens",
            "8192",
            "--max_seq_len",
            "8192",
            "--enable_chunked_context",
            "--kv_cache_free_gpu_mem_fraction",
            "0.8",
            "--scheduler_policy",
            "max_utilization",
            "--dataset",
            str(dataset),
            "--num_requests",
            str(REQUESTS),
            "--concurrency",
            str(CONCURRENCY),
            "--report_json",
            str(output / "report.json"),
        ],
        standalone_mode=False,
    )
    (output / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")


def sample(directory: Path) -> tuple[str, dict, float]:
    workload = json.loads((directory / "workload.json").read_text())
    build_id = workload.pop("build_id")
    identity = (
        "nodes",
        "checkpoint",
        "config_sha256",
        "model_config_sha256",
        "tokenizer_sha256",
        "dataset_sha256",
    )
    if (
        not build_id
        or not all(workload.get(key) for key in identity)
        or workload.get("concurrency") != CONCURRENCY
        or workload["dataset_sha256"] != DATASET_SHA256
    ):
        raise ValueError(f"{directory}: incomplete workload identity")
    report = json.loads((directory / "report.json").read_text())
    world = report["world_info"]
    expected = {
        "tp_size": 16,
        "ep_size": 16,
        "pp_size": 1,
        "world_size": 16,
        "max_batch_size": 256,
        "max_num_tokens": 8192,
    }
    requests = report["request_info"]
    # The 8,792 tokenized questions contribute 506,184 input tokens per pass.
    if (
        any(world[key] != value for key, value in expected.items())
        or requests["num_requests"] != REQUESTS
        or requests["avg_output_length"] != 1
        or not math.isclose(requests["avg_input_length"], 506184 / QUESTIONS, abs_tol=1e-6)
    ):
        raise ValueError(f"{directory}: incomplete run or unexpected model workload")
    gpu = report["machine"]["name"]
    if "GB200" not in gpu.upper():
        raise ValueError(f"{directory}: expected GB200, found {gpu}")
    throughput = report["performance"]["output_throughput_per_gpu_tok_s"]
    if not math.isfinite(throughput) or throughput <= 0:
        raise ValueError(f"{directory}: invalid output throughput {throughput}")
    return build_id, workload | {"gpu": gpu}, throughput


def compare(reference: list[Path], candidate: list[Path], max_drop_pct: float) -> bool:
    if len(reference) != len(candidate) or len(reference) < 3:
        raise ValueError("Provide at least three paired reference and candidate runs")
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
    change = 100 * (statistics.median(ratios) - 1)
    print(f"Median paired throughput change {change:+.2f}%  |  allowed drop {max_drop_pct:g}%")
    return statistics.median(ratios) >= 1 - max_drop_pct / 100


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
    check.add_argument("--max-drop-pct", type=float, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.model, args.corpus, args.output)
    elif args.command == "measure":
        measure(args.model, args.dataset, args.output, args.build_id)
    elif not compare(args.reference, args.candidate, args.max_drop_pct):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
