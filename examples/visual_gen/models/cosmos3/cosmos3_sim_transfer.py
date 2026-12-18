#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline Sim-Transfer using a precomputed depth, segmentation, edge, or blur clip."""

import argparse
import json
from pathlib import Path

from tensorrt_llm import VisualGen, VisualGenArgs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="nvidia/Cosmos3-Nano-Sim-Transfer")
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--hint", choices=["depth", "seg", "edge", "blur"], required=True)
    parser.add_argument(
        "--prompt", type=Path, required=True, help="Text or official JSON prompt file"
    )
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--num-frames", "--num_frames", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kv_cache_inference_size", type=int)
    parser.add_argument("--attention_sink_size", type=int)
    parser.add_argument("--no-emphasize-control", action="store_true")
    parser.add_argument("--output_path", "--output", default="sim_transfer.mp4")
    parser.add_argument("--visual_gen_args", type=Path)
    args = parser.parse_args()
    prompt = args.prompt.read_text()
    try:
        metadata = json.loads(prompt)
    except ValueError:
        metadata = None
    if isinstance(metadata, dict):
        prompt = metadata.get("prompt", json.dumps(metadata))
    config = (
        VisualGenArgs.from_yaml(str(args.visual_gen_args))
        if args.visual_gen_args
        else VisualGenArgs(
            torch_compile_config={"enable": False},
            cuda_graph_config={"enable": False},
            compilation_config={"skip_warmup": True},
            attention_config={"backend": "TRTLLM"},
        )
    )
    for name in ("kv_cache_inference_size", "attention_sink_size"):
        if getattr(args, name) is not None:
            config.pipeline_config[name] = getattr(args, name)
    engine = VisualGen(model=args.model, args=config)
    params = engine.default_params
    for name, value in (
        ("height", args.height),
        ("width", args.width),
        ("num_frames", args.num_frames),
        ("frame_rate", args.fps),
        ("seed", args.seed),
    ):
        if value is not None:
            setattr(params, name, value)
    params.extra_params = {
        args.hint: args.control.read_bytes(),
        "emphasize_control_in_prompt": not args.no_emphasize_control,
    }
    try:
        engine.generate(inputs=prompt, params=params).save(args.output_path)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
