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
"""Single-device GLM-Image visual-quality regression tests."""

import pytest
import torch
from defs.examples.visual_gen.visual_gen_test_utils import (
    _assert_lpips_below_threshold,
    _cleanup_cuda,
    _disable_inductor_compile_worker_quiesce,
    _golden_media_path,
    _lpips_deterministic_algorithms,
    _lpips_model_path,
    _require_exists,
    _run_lpips_eval,
)

GLM_IMAGE_CHECKPOINT_SUBDIR = "GLM-Image"
GLM_IMAGE_LPIPS_PROMPT = "a tiny astronaut hatching from an egg on the moon"
# GLM's native resolution; the AR prior stage degrades badly below it.
GLM_IMAGE_LPIPS_HEIGHT = 1024
GLM_IMAGE_LPIPS_WIDTH = 1024
GLM_IMAGE_LPIPS_NUM_INFERENCE_STEPS = 30
GLM_IMAGE_LPIPS_GUIDANCE_SCALE = 1.5
GLM_IMAGE_LPIPS_SEED = 42
GLM_IMAGE_LPIPS_THRESHOLD = 0.25


def _glm_image_generator(device):
    # GlmImagePipeline.forward takes a generator rather than a seed
    return torch.Generator(device=device).manual_seed(GLM_IMAGE_LPIPS_SEED)


def _generate_glm_image_lpips_image(model_path, output_path):
    from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader
    from tensorrt_llm.media.encoding import save_image
    from tensorrt_llm.visual_gen.args import TorchCompileConfig, VisualGenArgs

    _require_exists(model_path, "GLM-Image checkpoint", is_dir=True)
    _disable_inductor_compile_worker_quiesce()
    with _lpips_deterministic_algorithms():
        args = VisualGenArgs(
            model=model_path,
            torch_compile_config=TorchCompileConfig(enable=False),
        )
        pipeline = PipelineLoader(args).load(skip_warmup=True)
        try:
            result = pipeline.forward(
                prompt=GLM_IMAGE_LPIPS_PROMPT,
                height=GLM_IMAGE_LPIPS_HEIGHT,
                width=GLM_IMAGE_LPIPS_WIDTH,
                num_inference_steps=GLM_IMAGE_LPIPS_NUM_INFERENCE_STEPS,
                guidance_scale=GLM_IMAGE_LPIPS_GUIDANCE_SCALE,
                generator=_glm_image_generator(pipeline.device),
            )
            generated_image = result.image[0].detach().cpu()
        finally:
            del pipeline
            _cleanup_cuda()

    save_image(generated_image, output_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_glm_image_lpips_against_golden(tmp_path):
    generated_path = tmp_path / "glm_image_generated.png"
    golden_path = _golden_media_path(
        tmp_path, "glm_image_lpips_golden.png", "GLM-Image LPIPS golden image"
    )
    _generate_glm_image_lpips_image(_lpips_model_path(GLM_IMAGE_CHECKPOINT_SUBDIR), generated_path)
    score = _run_lpips_eval(
        tmp_path,
        "glm_image",
        "image",
        GLM_IMAGE_LPIPS_PROMPT,
        golden_path,
        generated_path,
    )
    _assert_lpips_below_threshold(score, GLM_IMAGE_LPIPS_THRESHOLD)
