# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream frames from a LongLive 2.0 text-to-video session."""

import argparse
import time

import torch

from tensorrt_llm.visual_gen import StreamingVisualGen, VisualGenParams
from tensorrt_llm.visual_gen.output import VisualGenOutput


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Efficient-Large-Model/LongLive-2.0-5B")
    parser.add_argument(
        "--prompt", default="A small silver robot walks through a bright laboratory."
    )
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--num-frames", type=int, default=61)
    parser.add_argument("--output", default="longlive2.mp4")
    args = parser.parse_args()

    params = VisualGenParams(
        height=args.height, width=args.width, num_frames=args.num_frames, seed=0
    )
    chunks = []
    with StreamingVisualGen(args.model) as engine:
        start = time.perf_counter()
        with engine.open_session(args.prompt, params) as session, session.results() as results:
            fps = session.capabilities.stream("video").rate
            for result in results:
                if result.error:
                    raise RuntimeError(result.error)
                if result.done:
                    break
                # Copy each slot before advancing the iterator.
                chunk = result.video.cpu()
                chunks.append(chunk)
                print(f"Received {chunk.shape[1]} frames at {time.perf_counter() - start:.2f} s")

    video = torch.cat(chunks, dim=1)
    VisualGenOutput(video=video[0], frame_rate=fps).save(args.output)


if __name__ == "__main__":
    main()
