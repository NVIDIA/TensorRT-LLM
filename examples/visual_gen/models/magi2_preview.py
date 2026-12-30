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

"""MAGI-2-preview text-to-video and first-frame image-to-video generation.

The model needs at least two GPUs. The output has no sound track: the generated
audio latents are not decoded.
"""

import argparse

from tensorrt_llm import VisualGen, VisualGenArgs
from tensorrt_llm.visual_gen.params import MediaRef


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="sand-ai/MAGI-2-preview",
        help="Checkpoint path or Hugging Face model ID.",
    )
    parser.add_argument(
        "--visual_gen_args",
        required=True,
        help="Path to YAML config (same as trtllm-serve --visual_gen_args).",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "A red paper boat floats down a rain-filled gutter beside a cobblestone street at "
            "dusk. The camera glides at water level and follows the boat."
        ),
        help="Prompt: plain text, or the model's structured JSON prompt.",
    )
    parser.add_argument("--image", help="First-frame image path for image-to-video.")
    parser.add_argument("--output_path", default="magi2_preview_output.mp4")
    args = parser.parse_args()

    visual_gen = VisualGen(model=args.model, args=VisualGenArgs.from_yaml(args.visual_gen_args))
    params = visual_gen.default_params
    params.seed = 42
    if args.image:
        params.image_reference = [MediaRef(content=args.image, format="path", role="first_frame")]

    output = visual_gen.generate(inputs=args.prompt, params=params)
    print(f"Saved: {output.save(args.output_path)}")


if __name__ == "__main__":
    main()
