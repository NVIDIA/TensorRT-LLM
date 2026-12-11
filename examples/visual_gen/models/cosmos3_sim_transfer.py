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
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=121)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-frames", type=int, default=30)
    parser.add_argument("--sink-frames", type=int, default=3)
    parser.add_argument("--no-emphasize-control", action="store_true")
    parser.add_argument("--output", default="sim_transfer.mp4")
    args = parser.parse_args()
    prompt = args.prompt.read_text()
    try:
        metadata = json.loads(prompt)
    except ValueError:
        metadata = None
    if isinstance(metadata, dict):
        prompt = metadata.get("prompt", json.dumps(metadata))
    engine = VisualGen(
        model=args.model,
        args=VisualGenArgs(
            torch_compile_config={"enable": False},
            cuda_graph_config={"enable": False},
            compilation_config={"skip_warmup": True},
            attention_config={"backend": "VANILLA"},
        ),
    )
    params = engine.default_params
    params.height, params.width = args.height, args.width
    params.num_frames, params.frame_rate, params.seed = args.num_frames, args.fps, args.seed
    params.extra_params = {
        args.hint: args.control.read_bytes(),
        "window_frames": args.window_frames,
        "sink_frames": args.sink_frames,
        "max_prompt_tokens": 4096,
        "emphasize_control_in_prompt": not args.no_emphasize_control,
    }
    engine.generate(inputs=prompt, params=params).save(args.output)
    engine.shutdown()


if __name__ == "__main__":
    main()
