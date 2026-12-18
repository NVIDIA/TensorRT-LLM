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
"""FLUX 3 Klein text-to-image and reference-image generation.

Usage:
    python flux3.py
    python flux3.py --model black-forest-labs/flux-3-image-klein-base
    python flux3.py --visual_gen_args ../configs/flux3-fp4-1gpu.yaml
    python flux3.py --image lighthouse.png --prompt "<full caption of the edited image>"
    python flux3.py --image subject.png --image style.png
    TLLM_LOG_LEVEL=info python flux3.py --enhance_prompt --prompt_upsampler_path /path/to/flux-3-image-klein-pup
"""

import argparse

from tensorrt_llm import VisualGen, VisualGenArgs
from tensorrt_llm.visual_gen import MediaRef

_DEFAULT_CAPTION = (
    "A red fox stands alert in a wide field of fresh powder snow at sunrise, its thick orange coat "
    "dusted with snowflakes. Low golden light rims its fur, a soft pink and amber sky glows behind "
    "a distant tree line, and the shallow depth of field blurs the background. Photorealistic "
    "wildlife photograph, sharp focus on the fox's eyes."
)
# A short request for the prompt upsampler to expand into a caption like _DEFAULT_CAPTION.
_DEFAULT_REQUEST = "A red fox in fresh snow at sunrise"


def main():
    parser = argparse.ArgumentParser(
        description="FLUX 3 Klein text-to-image and reference-image generation example"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="black-forest-labs/flux-3-image-klein",
        help="Model path or HuggingFace Hub ID (flux-3-image-klein or flux-3-image-klein-base)",
    )
    parser.add_argument(
        "--visual_gen_args",
        dest="visual_gen_args",
        type=str,
        default=None,
        help="Path to YAML config (same as trtllm-serve --visual_gen_args)",
    )
    parser.add_argument(
        "--variant",
        choices=["nvfp4", "fp8r"],
        default=None,
        help="Load BFL's pre-quantized transformer weights (sets pipeline_config.variant)",
    )
    parser.add_argument(
        "--prompt_upsampler_path",
        type=str,
        default=None,
        help="Path or HuggingFace Hub ID of BFL's prompt upsampler, "
        "black-forest-labs/flux-3-image-klein-pup (sets pipeline_config.prompt_upsampler_path)",
    )
    parser.add_argument(
        "--enhance_prompt",
        action="store_true",
        help="Rewrite the prompt with the prompt upsampler "
        "(needs pipeline_config.prompt_upsampler_path)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Text prompt; FLUX 3 encodes it as given, so pass a full scene caption, or a short "
        "request with --enhance_prompt",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=None,
        help="Reference image path; repeat for up to 10 references",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output height; with references, omitted uses the first processed reference",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Output width; with references, omitted uses the first processed reference",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=None,
        help="Number of denoising steps; omitted uses the model default",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale (Klein Base only); omitted uses the model default",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed; omitted selects a fresh random seed",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="flux3_output.png",
        help="Path to save the output image",
    )
    args = parser.parse_args()
    if args.prompt is None:
        args.prompt = _DEFAULT_REQUEST if args.enhance_prompt else _DEFAULT_CAPTION

    # Engine config from shared YAML (optional); model-specific defaults apply otherwise.
    extra_args = VisualGenArgs.from_yaml(args.visual_gen_args) if args.visual_gen_args else None
    if args.variant is not None:
        extra_args = extra_args or VisualGenArgs()
        extra_args.pipeline_config = {**extra_args.pipeline_config, "variant": args.variant}
    if args.prompt_upsampler_path is not None:
        extra_args = extra_args or VisualGenArgs()
        extra_args.pipeline_config = {
            **extra_args.pipeline_config,
            "prompt_upsampler_path": args.prompt_upsampler_path,
        }
    visual_gen = VisualGen(model=args.model, args=extra_args)

    # Start from per-model defaults and override only user-provided request fields.
    params = visual_gen.default_params
    params.image_reference = (
        [MediaRef(content=path, format="path") for path in args.image] if args.image else None
    )
    if args.image:
        # Let FLUX 3 derive omitted dimensions from the first processed reference.
        params.height = args.height
        params.width = args.width
    else:
        if args.height is not None:
            params.height = args.height
        if args.width is not None:
            params.width = args.width
    if args.num_inference_steps is not None:
        params.num_inference_steps = args.num_inference_steps
    if args.guidance_scale is not None:
        params.guidance_scale = args.guidance_scale
    if args.seed is not None:
        params.seed = args.seed
    if args.enhance_prompt:
        params.extra_params["enhance_prompt"] = True

    output = visual_gen.generate(inputs=args.prompt, params=params)

    saved = output.save(args.output_path)
    print(f"Saved: {saved}")


if __name__ == "__main__":
    main()
