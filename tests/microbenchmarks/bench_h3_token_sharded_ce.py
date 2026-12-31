# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""B300 MiniMax-H3 full-generation NCCL/CE comparison for token-sharded TP4.

Run ``--matrix`` with a checkpoint-backed H3 source overlay. The matrix checks graph
rejection, smokes every supported arm, then times complete requests with the same seed.
"""

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

os.environ["TLLM_DISABLE_MPI"] = "1"
os.environ["TLLM_VISUALGEN_MODELING2_H3"] = "1"

MODES = ("eager", "graph", "compile", "compile_graph")
TRANSPORTS = ("nccl", "ce")
PROMPT = "A woman smiles and waves in a sunlit park, with birds chirping."


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--phase", choices=("graph_probe", "smoke", "bench"), default="smoke")
    parser.add_argument("--transport", choices=TRANSPORTS, default="nccl")
    parser.add_argument("--mode", choices=MODES, default="eager")
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error(f"H3 checkpoint directory missing: {args.model}")
    if args.samples < 1:
        parser.error("--samples must be positive")
    return args


def case_name(phase, transport, mode):
    return f"{phase}_{transport}_{mode}"


def run_case(args, phase, transport, mode):
    name = case_name(phase, transport, mode)
    output = args.out_dir / f"{name}.json"
    log = args.out_dir / f"{name}.log"
    command = [
        "torchrun",
        "--standalone",
        "--nproc-per-node=4",
        str(Path(__file__).resolve()),
        "--model",
        str(args.model.resolve()),
        "--out-dir",
        str(args.out_dir.resolve()),
        "--phase",
        phase,
        "--transport",
        transport,
        "--mode",
        mode,
        "--samples",
        str(args.samples),
    ]
    print(f"Running {name}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode or not output.is_file():
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-35:])
        raise RuntimeError(f"{name} failed; log: {log}\n{tail}")
    return json.loads(output.read_text())


def compare_media(left, right):
    video_mae = (left["video"].float() - right["video"].float()).abs().mean().item()
    audio_delta = left["audio"].float() - right["audio"].float()
    audio_rmse = audio_delta.square().mean().sqrt().item()
    audio_nrmse = audio_rmse / max(left["audio"].float().std().item(), 1e-3)
    return video_mae, audio_nrmse, audio_rmse


def require_media_parity(label, left, right):
    video_mae, audio_nrmse, audio_rmse = compare_media(left, right)
    if video_mae > 25 or (audio_nrmse > 0.5 and audio_rmse > 0.01):
        raise RuntimeError(
            f"{label} decoded media differ: video MAE={video_mae:.3f}/255, "
            f"audio NRMSE={audio_nrmse:.3f}, audio RMSE={audio_rmse:.4f}"
        )
    return video_mae, audio_nrmse, audio_rmse


def matrix(args):
    import torch

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("graph", "compile_graph"):
        result = run_case(args, "graph_probe", "nccl", mode)
        if result["status"] != "unsupported":
            raise RuntimeError(f"{mode} unexpectedly accepted H3 full-generation capture")
    for mode in ("eager", "compile"):
        for transport in TRANSPORTS:
            run_case(args, "smoke", transport, mode)
    accuracy = {}
    for mode in ("eager", "compile"):
        nccl = torch.load(args.out_dir / f"smoke_nccl_{mode}.pt", weights_only=True)
        ce = torch.load(args.out_dir / f"smoke_ce_{mode}.pt", weights_only=True)
        accuracy[mode] = require_media_parity(f"{mode} smoke CE/NCCL", nccl, ce)
    rows = {}
    for mode in ("eager", "compile"):
        for transport in TRANSPORTS:
            result = run_case(args, "bench", transport, mode)
            rows[(mode, transport)] = statistics.median(result["seconds"])
    full_media = {
        (mode, transport): torch.load(
            args.out_dir / f"bench_{transport}_{mode}.pt", weights_only=True
        )
        for mode in ("eager", "compile")
        for transport in TRANSPORTS
    }
    full_accuracy = {
        mode: require_media_parity(
            f"50-step {mode} CE/NCCL", full_media[(mode, "nccl")], full_media[(mode, "ce")]
        )
        for mode in ("eager", "compile")
    }
    for transport in TRANSPORTS:
        require_media_parity(
            f"50-step {transport} eager/compile",
            full_media[("eager", transport)],
            full_media[("compile", transport)],
        )
    lines = [
        "# MiniMax-H3 token-sharded TP4 on B300",
        "",
        f"Source: {os.environ.get('H3_SOURCE_SHA', 'local PR #22855 plus H3 diff')}.",
        f"Checkpoint: {args.model.resolve()}.",
        "Dynamic FP8_BLOCK_SCALES projection weights, VANILLA BF16 attention; "
        "124 frames at 768 × 1344, 50 steps, seed 42, full video and audio decode.",
        f"One untimed request and {args.samples} timed complete requests per arm. "
        "Latency is the median of the maximum synchronized rank duration; "
        "loading and compilation are excluded.",
        "Graph and compile_graph are tested for H3 pipeline rejection; packed-input "
        "CUDA graph capture is unsupported, as in PR #22788.",
        "",
        "Parity thresholds: video MAE ≤25/255; audio NRMSE ≤0.5 or absolute RMSE ≤0.01 "
        "for nearly silent audio.",
        "Smoke decoded media comparison (same seed; video sampled every 16 frames and pixels; "
        "audio every 32 samples):",
        *(
            f"- {mode}: video MAE {values[0]:.3f}/255, audio NRMSE {values[1]:.3f}, "
            f"audio RMSE {values[2]:.4f}"
            for mode, values in accuracy.items()
        ),
        "Full 50-step decoded media comparison (same seed and sampling):",
        *(
            f"- {mode} CE/NCCL: video MAE {values[0]:.3f}/255, audio NRMSE {values[1]:.3f}, "
            f"audio RMSE {values[2]:.4f}"
            for mode, values in full_accuracy.items()
        ),
        "",
        "| Model | Projection | GPUs | Mode | TP NCCL | TP CE | Speedup |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for mode in MODES:
        if mode in ("graph", "compile_graph"):
            lines.append(
                f"| MiniMax-H3 v2 | FP8 block | 4 | {mode} | unsupported | unsupported | — |"
            )
        else:
            nccl, ce = rows[(mode, "nccl")], rows[(mode, "ce")]
            lines.append(
                f"| MiniMax-H3 v2 | FP8 block | 4 | {mode} | {nccl:.3f} s | "
                f"{ce:.3f} s | {nccl / ce:.3f}× |"
            )
    report = args.out_dir / "summary.md"
    report.write_text("\n".join(lines) + "\n")
    try:
        report.chmod(0o644)
    except PermissionError:
        # Some shared benchmark mounts own the file via a service account.
        if report.stat().st_mode & 0o444 != 0o444:
            raise
    print(report.read_text(), flush=True)


def worker(args):
    import torch
    import torch.distributed as dist
    from torch._dynamo.utils import counters

    from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
    from tensorrt_llm.visual_gen.args import VisualGenArgs

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 4:
        raise RuntimeError("H3 TP benchmark requires four GPU ranks")
    torch.cuda.set_device(local_rank)
    gpu = torch.cuda.get_device_name(local_rank)
    if torch.cuda.get_device_capability(local_rank) != (10, 3):
        raise RuntimeError(f"Rank {rank}: expected B300/GB300 SM103, got {gpu}")
    dist.init_process_group("nccl")

    def run_on_rank_zero(action):
        error = None
        if rank == 0:
            try:
                action()
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
        errors = [error]
        dist.broadcast_object_list(errors, src=0)
        if errors[0] is not None:
            raise RuntimeError(f"Rank 0 H3 result validation failed: {errors[0]}")

    pipeline = None
    block_handle = None
    try:
        compiled = args.mode in ("compile", "compile_graph")
        graphed = args.mode in ("graph", "compile_graph")
        ce = args.transport == "ce"
        height, width, steps = (544, 960, 2) if args.phase == "smoke" else (768, 1344, 50)
        config = VisualGenArgs(
            model=str(args.model),
            quant_config={"quant_algo": "FP8_BLOCK_SCALES", "dynamic": True},
            parallel_config={
                "tp_size": 4,
                "tp_layout": "token_sharded",
                "tp_gather_mode": "copy_engine" if ce else "nccl",
                "tp_reduce_scatter_mode": "copy_engine" if ce else "nccl",
            },
            attention_config={"backend": "VANILLA"},
            torch_compile_config={
                "enable": compiled,
                "enable_fullgraph": False,
                "enable_autotune": False,
            },
            cuda_graph_config={"enable": graphed},
            compilation_config={"skip_warmup": True},
        )
        if args.phase == "graph_probe":
            try:
                PipelineLoader(config, device=f"cuda:{local_rank}").load(skip_warmup=True)
            except NotImplementedError as error:
                reason = str(error)
                if "CUDA graphs are not yet supported" not in reason:
                    raise

                def record_unsupported():
                    output = (
                        args.out_dir / f"{case_name(args.phase, args.transport, args.mode)}.json"
                    )
                    output.write_text(
                        json.dumps({"status": "unsupported", "reason": reason}) + "\n"
                    )

                run_on_rank_zero(record_unsupported)
                return
            raise RuntimeError("H3 full-generation CUDA graphs unexpectedly enabled")
        pipeline = PipelineLoader(config, device=f"cuda:{local_rank}").load(skip_warmup=True)
        helper = pipeline.transformer._token_tp
        if helper is None or pipeline.transformer.sharder.token_tp is not helper:
            raise RuntimeError("H3 transformer did not select token-sharded TP")
        if pipeline.pipeline_config.torch_compile.enable != compiled:
            raise RuntimeError("H3 torch.compile setting changed during load")
        blocks = pipeline.transformer.transformer_blocks
        if compiled and (not blocks or not hasattr(blocks[0], "_orig_mod")):
            raise RuntimeError("H3 transformer blocks were not wrapped by torch.compile")
        block_calls = [0]
        first_block_graphs = [None]
        graphs_before = counters["stats"]["unique_graphs"]

        def record_block(_module, _inputs, _output):
            block_calls[0] += 1
            if first_block_graphs[0] is None:
                first_block_graphs[0] = counters["stats"]["unique_graphs"] - graphs_before

        if blocks:
            block_handle = blocks[0].register_forward_hook(record_block)
        request = dict(
            prompt=PROMPT,
            seed=42,
            height=height,
            width=width,
            num_frames=124,
            frame_rate=24.0,
            num_inference_steps=steps,
        )
        if args.phase == "bench":
            pipeline.forward(**request)
            torch.cuda.synchronize()
        timed_graphs_before = counters["stats"]["unique_graphs"]
        seconds = []
        video_std = None
        for sample_index in range(1 if args.phase == "smoke" else args.samples):
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = pipeline.forward(**request)
            torch.cuda.synchronize()
            elapsed = torch.tensor(time.perf_counter() - start, device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            seconds.append(elapsed.item())

            def validate_output():
                nonlocal video_std
                if result.video is None or result.audio is None:
                    raise RuntimeError("H3 full generation returned no video or audio")
                if not torch.isfinite(result.audio).all():
                    raise RuntimeError("H3 full generation returned nonfinite audio")
                video_std = result.video.float().std().item()
                if video_std <= 0:
                    raise RuntimeError("H3 generated constant video")
                if sample_index == 0:
                    torch.save(
                        {
                            "video": result.video[:, ::16, ::16, ::16].cpu(),
                            "audio": result.audio[..., ::32].cpu(),
                        },
                        args.out_dir / f"{args.phase}_{args.transport}_{args.mode}.pt",
                    )

            run_on_rank_zero(validate_output)
        expected = "copy_engine" if ce else "nccl"
        local_failure = None
        if (helper.effective_gather_mode, helper.effective_reduce_scatter_mode) != (
            expected,
            expected,
        ):
            local_failure = f"Expected H3 {expected} gather and reduce-scatter"
        elif ce and (helper._ce_state._counter == 0 or helper._rs_state._counter == 0):
            local_failure = "H3 did not execute both CE projection collectives"
        elif compiled and (block_calls[0] == 0 or not first_block_graphs[0]):
            local_failure = "H3 torch.compile did not execute a compiled transformer block"
        elif (
            compiled
            and args.phase == "bench"
            and counters["stats"]["unique_graphs"] != timed_graphs_before
        ):
            local_failure = "New Dynamo graph compiled during measured requests"
        failures = [None] * dist.get_world_size()
        dist.all_gather_object(failures, local_failure)
        if any(failures):
            raise RuntimeError(f"H3 mode validation failed by rank: {failures}")

        def write_result():
            output = args.out_dir / f"{case_name(args.phase, args.transport, args.mode)}.json"
            output.write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "gpu": gpu,
                        "mode": args.mode,
                        "transport": args.transport,
                        "seconds": seconds,
                        "video_std": video_std,
                        "compiled_graphs": counters["stats"]["unique_graphs"],
                        "h3_block_calls": block_calls[0],
                        "h3_graphs_by_first_block": first_block_graphs[0],
                    },
                    indent=2,
                )
                + "\n"
            )

        run_on_rank_zero(write_result)
    finally:
        if block_handle is not None:
            block_handle.remove()
        if pipeline is not None:
            pipeline.cleanup()
        dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    matrix(args) if args.matrix else worker(args)
