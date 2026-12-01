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
"""E2E quality gate of the FLUX.3-klein NVFP4 sm_120 Modeling V2 target against V1.

The V1 pipeline (``variants/nvfp4``, the example config) and the V2 target
(``TLLM_VISUALGEN_MODELING2_FLUX3=require``) each run the FLUX 3 example script in their own
process on the same prompt, reference and seed; the V2 images must stay within an LPIPS
threshold of V1's for text-to-image and for a single-reference edit (the reference is V1's
text-to-image output).
"""

import os

import numpy as np
import PIL.Image
import pytest
import torch
from test_common.llm_data import get_checkpoint

from defs.common import venv_check_output
from defs.examples.visual_gen.visual_gen_test_utils import (
    ReusableLPIPSScorer,
    _assert_lpips_below_threshold,
    _run_reusable_image_lpips_eval,
)

#: Reduced from the 1024^2 / 16-step default to keep the gate cheap.
SIZE = 512
STEPS = 4
SEED = 42
PROMPT = (
    "A red fox stands alert in a wide field of fresh powder snow at sunrise, its thick orange "
    "coat dusted with snowflakes. Photorealistic wildlife photograph."
)
EDIT_PROMPT = (
    "The same red fox in the same snowy field, now at dusk under a deep blue sky with the first "
    "stars visible. Photorealistic wildlife photograph."
)
#: LPIPS (AlexNet) bound between V2 and V1 NVFP4. Both quantize the same checkpoint; V2 adds
#: per-tensor FP8 attention, NVFP4 for single_blocks.24-27, FP8 row-wise image.0 and the fp8
#: VAE. Measured at these settings: 0.083 / 0.031 (text-to-image / edit) on RTX PRO 6000,
#: 0.117 / 0.041 on RTX PRO 4500.
T2I_THRESHOLD = 0.2
EDIT_THRESHOLD = 0.1

V2_CONFIG = """\
pipeline_config:
  variant: nvfp4
attention_config:
  backend: FLASHINFER
  quant_attention_config:
    qk_dtype: fp8
    v_dtype: fp8
torch_compile_config:
  enable: true
cuda_graph_config:
  enable: false
"""

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="The FLUX.3-klein NVFP4 Modeling V2 target runs on sm_120",
)


def _generate(llm_venv, llm_root, model_path, config_path, output_path, *, v2, image=None, prompt):
    script_path = os.path.join(llm_root, "examples", "visual_gen", "models", "flux3.py")
    env = {**os.environ, "TLLM_LOG_LEVEL": "INFO"}
    env.pop("TLLM_VISUALGEN_MODELING2_FLUX3", None)
    if v2:
        env["TLLM_VISUALGEN_MODELING2_FLUX3"] = "require"
    command = [
        script_path,
        "--model",
        model_path,
        "--visual_gen_args",
        config_path,
        "--prompt",
        prompt,
        "--height",
        str(SIZE),
        "--width",
        str(SIZE),
        "--num_inference_steps",
        str(STEPS),
        "--seed",
        str(SEED),
        "--output_path",
        output_path,
    ]
    if image is not None:
        command += ["--image", image]
    output = venv_check_output(llm_venv, command, env=env)
    log = output.decode() if isinstance(output, bytes) else output
    if v2:
        assert "building the V2 target" in log, "the FLUX.3 V2 target was not built"
    with PIL.Image.open(output_path) as generated:
        assert generated.size == (SIZE, SIZE), f"unexpected output size {generated.size}"
        assert np.asarray(generated.convert("RGB"), dtype=np.float32).std() > 5.0, (
            f"{output_path} is blank"
        )


def test_flux3_modeling_v2_lpips_against_v1(llm_root, llm_venv, tmp_path):
    model_path = get_checkpoint("flux-3-image-klein")
    v1_config = os.path.join(llm_root, "examples", "visual_gen", "configs", "flux3-fp4-1gpu.yaml")
    v2_config = tmp_path / "flux3-v2-target.yaml"
    v2_config.write_text(V2_CONFIG)

    outputs = {}
    for mode, config in (("v1", v1_config), ("v2", str(v2_config))):
        t2i = str(tmp_path / f"{mode}_t2i.png")
        _generate(llm_venv, llm_root, model_path, config, t2i, v2=mode == "v2", prompt=PROMPT)
        outputs[f"{mode}_t2i"] = t2i
    for mode, config in (("v1", v1_config), ("v2", str(v2_config))):
        edit = str(tmp_path / f"{mode}_edit.png")
        _generate(
            llm_venv,
            llm_root,
            model_path,
            config,
            edit,
            v2=mode == "v2",
            image=outputs["v1_t2i"],
            prompt=EDIT_PROMPT,
        )
        outputs[f"{mode}_edit"] = edit

    scorer = ReusableLPIPSScorer()
    try:
        t2i = _run_reusable_image_lpips_eval(
            "flux3_v2_t2i", outputs["v1_t2i"], outputs["v2_t2i"], scorer
        )
        edit = _run_reusable_image_lpips_eval(
            "flux3_v2_edit", outputs["v1_edit"], outputs["v2_edit"], scorer
        )
    finally:
        scorer.close()
    _assert_lpips_below_threshold(t2i, T2I_THRESHOLD, "FLUX.3 V2 vs V1 text-to-image")
    _assert_lpips_below_threshold(edit, EDIT_THRESHOLD, "FLUX.3 V2 vs V1 edit")
