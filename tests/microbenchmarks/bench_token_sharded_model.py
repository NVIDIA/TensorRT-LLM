# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure request latency and CUDA-event denoise time for token-sharded Wan TP."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import time
from contextlib import ExitStack, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline

import torch
import torch.distributed as dist

os.environ.setdefault("TLLM_DISABLE_MPI", "1")

import tensorrt_llm
from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest, _request_completion_rendezvous
from tensorrt_llm._torch.visual_gen.parallel.token_sharded_ce_reduce_scatter import CHUNK_ROWS
from tensorrt_llm._torch.visual_gen.pipeline import (
    request_ce_use_count,
    token_sharded_ce_workspaces,
)
from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
from tensorrt_llm.visual_gen.args import VisualGenArgs
from tensorrt_llm.visual_gen.params import VisualGenParams


def file_sha256(path: Path) -> str:
    """Hash one native library without retaining an open file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(source: Path) -> dict:
    """Record the checkout and installed native files; reject the known mixed-version setup."""
    package = Path(tensorrt_llm.__file__).resolve().parent
    installed = importlib.metadata.version("tensorrt_llm")
    if installed != tensorrt_llm.__version__:
        raise RuntimeError(
            "Installed wheel and imported Python versions differ; use a matching build."
        )
    registration = Path("_torch/custom_ops/cpp_custom_ops.py")
    if (package / registration).read_bytes() != (
        source / "tensorrt_llm" / registration
    ).read_bytes():
        raise RuntimeError(
            "Native registration differs from the build checkout; remove the overlay."
        )
    if subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD"], timeout=60).returncode:
        raise RuntimeError(
            "The build checkout has tracked edits; archive and benchmark a clean revision."
        )
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    files = sorted(path for path in package.rglob("*.so*") if path.is_file())
    if not files:
        raise RuntimeError("No native libraries were found; install the matching wheel.")
    return {
        "source_commit": revision,
        "benchmark_sha256": file_sha256(Path(__file__).resolve()),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_path": str(package),
        "package_version": installed,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "native_sha256": {str(path.relative_to(package)): file_sha256(path) for path in files},
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--build-source", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("nccl", "copy_engine"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--frames", type=int, default=61)
    parser.add_argument("--shapes", nargs="+", default=["512x512", "720x1280"])
    parser.add_argument("--execution", choices=("both", "eager", "cuda_graph"), default="both")
    parser.add_argument("--seed", type=int, default=41)
    options = parser.parse_args()
    if min(options.steps, options.samples, options.warmup_requests, options.frames) < 1:
        parser.error("Steps, samples, warmup requests, and frames must be positive.")
    try:
        shapes = [tuple(map(int, shape.split("x"))) for shape in options.shapes]
        if any(len(shape) != 2 or min(shape) < 1 for shape in shapes):
            raise ValueError
    except ValueError:
        parser.error("Shapes must have the form HEIGHTxWIDTH with positive dimensions.")
    metadata = provenance(options.build_source)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="cuda:nccl,cpu:gloo", device_id=torch.device("cuda", rank))
    world_size = dist.get_world_size()
    metadata["gpu_names"] = [
        torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
    ]
    args = VisualGenArgs(
        model=options.model,
        quant_config={"quant_algo": "FP8_BLOCK_SCALES", "dynamic": True},
        parallel_config={
            "tp_size": world_size,
            "tp_layout": "token_sharded",
            "tp_gather_mode": options.backend,
            "tp_reduce_scatter_mode": options.backend,
        },
        attention_config={"backend": "VANILLA"},
        torch_compile_config={"enable": False, "enable_autotune": False},
        cuda_graph_config={"enable": options.execution != "eager"},
        compilation_config={"resolutions": shapes, "num_frames": [options.frames]},
    )
    pipeline = None
    rows = []
    try:
        pipeline = PipelineLoader(args, device=f"cuda:{rank}").load()
        # The completion context uses the same configured modes as the request executor.
        executor = SimpleNamespace(pipeline=pipeline, visual_gen_args=args, world_size=world_size)
        executions = (
            ("eager", "cuda_graph") if options.execution == "both" else (options.execution,)
        )
        for execution in executions:
            for height, width in shapes:
                for index in range(-options.warmup_requests, options.samples):
                    workspaces = token_sharded_ce_workspaces(pipeline)
                    before = {w: (w.ce_use_count, w._replays) for w in workspaces}
                    request = DiffusionRequest(
                        request_id=index,
                        prompt=["A sailboat crosses a quiet bay at dawn."],
                        params=VisualGenParams(
                            height=height,
                            width=width,
                            num_frames=options.frames,
                            num_inference_steps=options.steps,
                            guidance_scale=5.0,
                            max_sequence_length=512,
                            seed=options.seed + index,
                        ),
                    )
                    with (
                        nullcontext() if execution == "cuda_graph" else patch_runners(pipeline),
                        ExitStack() as replay_probe,
                    ):
                        probes = (
                            [
                                replay_probe.enter_context(
                                    patch.object(runner, "replay", wraps=runner.replay)
                                )
                                for runner in pipeline._cuda_graph_runners.values()
                            ]
                            if index < 0
                            else []
                        )
                        dist.barrier()
                        torch.cuda.synchronize(rank)
                        started = time.perf_counter()
                        with _request_completion_rendezvous(
                            executor, request_ce_use_count(pipeline)
                        ):
                            for workspace in workspaces:
                                workspace.drain()
                            pipeline.prepare_request(request)
                            output = pipeline.run_inference(request)
                        torch.cuda.synchronize(rank)
                        seconds = time.perf_counter() - started
                    if index < 0:
                        assert any(probe.call_count for probe in probes) == (
                            execution == "cuda_graph"
                        ), "Warmup must confirm the requested graph execution mode."
                    assert output.denoise > 0, (
                        "The pipeline did not report CUDA-event denoise timing."
                    )
                    used = {type(w).__name__ for w in workspaces if w.ce_use_count > before[w][0]}
                    expected = (
                        {"CeAllGather", "CeReduceScatter"}
                        if options.backend == "copy_engine"
                        else set()
                    )
                    assert used == expected, (execution, used)
                    if options.backend == "copy_engine":
                        assert all(
                            (w._replays > before[w][1]) == (execution == "cuda_graph")
                            for w in workspaces
                        )
                    local = {
                        "rank": dist.get_rank(),
                        "request_seconds": seconds,
                        "pre_denoise_seconds": output.pre_denoise,
                        "denoise_seconds": output.denoise,
                        "post_denoise_seconds": output.post_denoise,
                    }
                    peers = [None] * world_size
                    dist.all_gather_object(peers, local)
                    if index >= 0 and dist.get_rank() == 0:
                        denoise = max(peer["denoise_seconds"] for peer in peers)
                        row = {
                            "execution": execution,
                            "height": height,
                            "width": width,
                            "frames": options.frames,
                            "steps": options.steps,
                            "sample": index,
                            "seed": options.seed + index,
                            "request_seconds": max(peer["request_seconds"] for peer in peers),
                            "denoise_seconds": denoise,
                            "denoise_ms_per_step": denoise * 1000 / options.steps,
                            "ranks": peers,
                        }
                        helpers = [
                            model.sharder._tp for _, model in pipeline.transformer_quant_models()
                        ]
                        row["local_rows"] = max(helper.plan.local_rows for helper in helpers)
                        row["reduce_scatter_rounds"] = (
                            math.ceil(row["local_rows"] / CHUNK_ROWS) if workspaces else None
                        )
                        rows.append(row)
                        options.output.parent.mkdir(parents=True, exist_ok=True)
                        options.output.write_text(
                            json.dumps(
                                {
                                    "provenance": metadata,
                                    "backend": options.backend,
                                    "tp": world_size,
                                    "samples": rows,
                                },
                                indent=2,
                            )
                            + "\n"
                        )
                        print(json.dumps(row), flush=True)
                    del output
        if dist.get_rank() == 0:
            for execution in executions:
                for height, width in shapes:
                    selected = [
                        row["denoise_ms_per_step"]
                        for row in rows
                        if (row["execution"], row["height"], row["width"])
                        == (execution, height, width)
                    ]
                    print(
                        json.dumps(
                            {
                                "execution": execution,
                                "shape": [height, width],
                                "samples": len(selected),
                                "median_denoise_ms_per_step": statistics.median(selected),
                                "min_denoise_ms_per_step": min(selected),
                                "max_denoise_ms_per_step": max(selected),
                                "stdev_denoise_ms_per_step": statistics.stdev(selected)
                                if len(selected) > 1
                                else 0,
                            }
                        ),
                        flush=True,
                    )
    finally:
        try:
            if pipeline is not None:
                pipeline.cleanup()
        finally:
            dist.destroy_process_group()


def patch_runners(pipeline: "BasePipeline") -> ExitStack:
    """Disable replay as well as capture while measuring the eager arm."""
    stack = ExitStack()
    for runner in pipeline._cuda_graph_runners.values():
        stack.enter_context(patch.object(runner, "enabled", False))
    return stack


if __name__ == "__main__":
    main()
