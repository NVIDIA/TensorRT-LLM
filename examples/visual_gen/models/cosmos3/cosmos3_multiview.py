#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cosmos3 multiview (camera-rig) transfer, e.g. ``nvidia/Cosmos3-Nano-Transfer-Auto``.

A multiview request generates one video per camera of a rig in a single pass. It carries
no prompt: every camera brings its own caption, its own control video (WSM) and, for
``image2video`` / ``video2video``, its own conditioning video. They travel in
``extra_params["multiview"]``; see the ``multiview`` entry of the pipeline's
``extra_param_specs`` for the field reference.

The per-camera flags (``--cameras``, ``--captions``, ``--control_videos`` and
``--vision_videos``) take one value per camera, in the same order. The script writes
``<output_dir>/<camera>.mp4`` per camera.
"""

import argparse
import dataclasses
import json
import secrets
import time
from pathlib import Path

from tensorrt_llm import VisualGen, VisualGenArgs
from tensorrt_llm.media.encoding import resolve_video_format


def read_caption(path: Path) -> str:
    """A camera caption from a text file or a structured caption JSON.

    A structured caption JSON (``{"caption_structured": {chunk_id: {"caption", "start_frame",
    "end_frame"}}}``, as shipped in the checkpoint's sample data) yields the caption of its
    first chunk: the lowest ``(start_frame, end_frame, chunk_id)``. Every chunk needs a string
    ``caption`` and integers ``0 <= start_frame < end_frame``. Any other JSON object, a
    malformed ``caption_structured`` and a JSON list (the legacy list-of-chunks caption
    schema) raise ``ValueError``. A file that is not JSON, or is a JSON scalar, is used as
    plain text.
    """
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, list):
        raise ValueError(
            f"{path}: the legacy list-of-chunks caption schema is not supported; "
            "use a 'caption_structured' JSON or a plain-text caption."
        )
    if not isinstance(payload, dict):
        return text.strip()
    chunks = payload.get("caption_structured")
    if not isinstance(chunks, dict) or not chunks:
        raise ValueError(
            f"{path}: a caption JSON object must contain a non-empty 'caption_structured' "
            "object of chunks."
        )
    for chunk_id, chunk in chunks.items():
        if not isinstance(chunk, dict) or not isinstance(chunk.get("caption"), str):
            raise ValueError(
                f"{path}: caption chunk {chunk_id!r} must be an object with a string 'caption'."
            )
        start, end = chunk.get("start_frame"), chunk.get("end_frame")
        # type() rather than isinstance(): a JSON true/false is a bool, not a frame index.
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ValueError(
                f"{path}: caption chunk {chunk_id!r} must have integer "
                f"0 <= start_frame < end_frame, got start_frame={start!r}, end_frame={end!r}."
            )
    first = min(
        chunks.items(),
        key=lambda item: (item[1]["start_frame"], item[1]["end_frame"], item[0]),
    )
    return first[1]["caption"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cosmos3 multiview (camera-rig) transfer example")
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/Cosmos3-Nano-Transfer-Auto",
        help="Model path or HuggingFace Hub ID",
    )
    parser.add_argument(
        "--visual_gen_args",
        type=str,
        default=None,
        help="Path to YAML config (same as trtllm-serve --visual_gen_args)",
    )
    parser.add_argument("--cameras", nargs="+", required=True, help="Camera keys")
    parser.add_argument(
        "--captions",
        nargs="+",
        type=Path,
        required=True,
        help="Caption file per camera: plain text, or a structured caption JSON",
    )
    parser.add_argument(
        "--control_videos", nargs="+", type=Path, required=True, help="Control video per camera"
    )
    parser.add_argument(
        "--vision_videos",
        nargs="+",
        type=Path,
        default=None,
        help="Conditioning video per camera (image2video / video2video)",
    )
    parser.add_argument(
        "--negative_prompt_file",
        type=Path,
        default=None,
        help="Text file with the negative prompt applied to every camera",
    )
    parser.add_argument(
        "--model_mode",
        choices=("text2video", "image2video", "video2video"),
        default="image2video",
    )
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("cosmos3_multiview_output"),
        help="Directory for the per-camera videos (<camera>.mp4)",
    )
    parser.add_argument(
        "--disable_guardrails",
        action="store_true",
        help=(
            "NOT RECOMMENDED: skip the guardrail screening of this request. The guardrail "
            "checker is still loaded; set TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1 to skip loading it."
        ),
    )
    parser.add_argument(
        "--num_runs",
        type=int,
        default=1,
        help=(
            "Run the same request this many times and print each run's timing; the videos of "
            "the last run are saved. Later runs repeat the identical request, so they exclude "
            "first-request costs such as torch.compile (when enabled), kernel JIT and "
            "CUDA-graph capture (when enabled)."
        ),
    )
    args = parser.parse_args()
    if args.num_runs < 1:
        parser.error("--num_runs must be >= 1.")

    per_camera = [args.captions, args.control_videos]
    if args.vision_videos is not None:
        per_camera.append(args.vision_videos)
    if any(len(values) != len(args.cameras) for values in per_camera):
        parser.error("Give one caption, control video and vision video per camera.")
    if args.model_mode != "text2video" and args.vision_videos is None:
        parser.error(f"--model_mode {args.model_mode} needs --vision_videos (one per camera).")
    if args.model_mode == "text2video" and args.vision_videos is not None:
        parser.error("--model_mode text2video does not use --vision_videos.")

    views = []
    for index, camera in enumerate(args.cameras):
        caption = read_caption(args.captions[index])
        if not caption:
            parser.error(f"{args.captions[index]}: the caption for camera {camera!r} is empty.")
        view = {
            "camera_key": camera,
            "caption": caption,
            # Media travel as encoded bytes, so the server needs no access to local files.
            "control": args.control_videos[index].read_bytes(),
        }
        if args.vision_videos is not None:
            view["vision"] = args.vision_videos[index].read_bytes()
        views.append(view)
    multiview = {"model_mode": args.model_mode, "views": views}
    if args.negative_prompt_file is not None:
        negative_prompt = args.negative_prompt_file.read_text(encoding="utf-8").strip()
        multiview["per_view_negative_prompt"] = negative_prompt

    # The videos are saved as MP4, which needs ffmpeg; fail before loading the model.
    resolve_video_format("mp4")
    extra_args = VisualGenArgs.from_yaml(args.visual_gen_args) if args.visual_gen_args else None
    visual_gen = VisualGen(model=args.model, args=extra_args)
    try:
        # Start from the pipeline defaults; flags that are given override them.
        params = visual_gen.default_params
        for key in (
            "height",
            "width",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "seed",
        ):
            if getattr(args, key) is not None:
                setattr(params, key, getattr(args, key))
        if params.seed is None:
            # Draw the seed once so that every run generates from the same noise.
            params.seed = secrets.randbits(63)
            print(f"Seed: {params.seed} (pass --seed to choose it)")
        params.extra_params["multiview"] = multiview
        params.extra_params["use_guardrails"] = not args.disable_guardrails

        for run in range(1, args.num_runs + 1):
            start = time.perf_counter()
            # The cameras carry their own captions, so the prompt is empty.
            output = visual_gen.generate(inputs="", params=params)
            wall = time.perf_counter() - start
            # A request blocked by the guardrails returns no video and prints no timing.
            if output.video is not None:
                # metrics.denoise is the CUDA-event elapsed time of the whole denoising loop
                # on rank 0's stream, so it includes GPU idle gaps when the loop is host-bound.
                step = output.metrics.denoise / params.num_inference_steps
                print(
                    f"Run {run}/{args.num_runs}: generate {wall:.1f} s, denoise "
                    f"{output.metrics.denoise:.1f} s ({step:.3f} s/step over "
                    f"{params.num_inference_steps} steps)"
                )
            else:
                print(f"Run {run}/{args.num_runs}: blocked by the guardrails (no video)")
    finally:
        visual_gen.shutdown()

    if output.video is None:
        raise SystemExit("No video was generated (the request was blocked by the guardrails).")
    # output.video is [1, V * T, H, W, 3]: the cameras' frames concatenated along time in
    # camera order. Split it into one batch item per camera and save one file each.
    video = output.video[0]
    per_camera_video = video.reshape(
        len(args.cameras), video.shape[0] // len(args.cameras), *video.shape[1:]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = dataclasses.replace(output, video=per_camera_video).save(
        [args.output_dir / f"{camera}.mp4" for camera in args.cameras]
    )
    for path in paths:
        print(f"Saved: {path}")
    print(output.metrics)


if __name__ == "__main__":
    main()
