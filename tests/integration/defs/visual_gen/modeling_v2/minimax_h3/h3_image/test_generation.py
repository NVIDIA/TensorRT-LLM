# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the public text-to-image example with locally provisioned weights."""

import json
from pathlib import Path

import pytest
import yaml
from defs.common import venv_check_call
from defs.examples.visual_gen.visual_gen_test_utils import (
    VISUAL_GEN_LPIPS_GOLDEN_DIR,
    _assert_lpips_below_threshold,
    _golden_media_path,
    _run_lpips_eval,
)
from PIL import Image
from test_common.llm_data import get_checkpoint


@pytest.mark.parametrize("precision", ["bf16", "fp8-blockwise", "nvfp4"])
def test_minimax_h3_image_example(llm_root, llm_venv, tmp_path, monkeypatch, precision):
    model = Path(get_checkpoint("MiniMax-H3-Image"))
    golden = json.loads(
        (Path(VISUAL_GEN_LPIPS_GOLDEN_DIR) / "minimax_h3_image_lpips_golden.json").read_text()
    )
    # A partially populated Hub cache can contain the index but not the tokenizer
    # or the converted image partitions. Diagnose that before starting a GPU worker.
    required = (
        "modular_model_index.json",
        "transformer/config.json",
        "tokenizer/tokenizer_config.json",
        "text_encoder/config.json",
        "transformer_diffusers/config.json",
        "vae_diffusers/config.json",
    )
    missing = [name for name in required if not (model / name).is_file()]
    assert not missing, f"Incomplete image checkpoint at {model}; missing: {', '.join(missing)}"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    example_dir = Path(llm_root) / "examples/visual_gen"
    config_path = example_dir / f"configs/minimax-h3-image-{precision}-1gpu.yaml"
    if precision == "bf16":
        config = yaml.safe_load(config_path.read_text())
        config["torch_compile_config"]["enable"] = True
        config["compilation_config"] = {"skip_warmup": False}
        config_path = tmp_path / "bf16-compiled.yaml"
        config_path.write_text(yaml.safe_dump(config))
    output = tmp_path / "minimax_h3_image.png"
    venv_check_call(
        llm_venv,
        [
            str(example_dir / "models/minimax_h3_image.py"),
            "--model",
            str(model),
            "--visual_gen_args",
            str(config_path),
            "--prompt",
            golden["prompt"],
            "--seed",
            str(golden["seed"]),
            "--output_path",
            str(output),
        ],
    )
    with Image.open(output) as image:
        assert image.format == "PNG" and image.mode == "RGB"
        assert image.size == (2048, 2048)
        assert any(low < high for low, high in image.getextrema()), "Constant output image"
    if precision == "bf16":
        reference = _golden_media_path(tmp_path, golden["image"], "H3 image Diffusers reference")
        score = _run_lpips_eval(
            tmp_path, "h3_image_bf16", "image", golden["prompt"], reference, output
        )
        _assert_lpips_below_threshold(score, golden["lpips_threshold"])
