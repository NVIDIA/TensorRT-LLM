# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the public text-to-image example with locally provisioned weights."""

import json
import time
from pathlib import Path

import pytest
import requests
import yaml
from defs.common import venv_check_call
from defs.examples.visual_gen.visual_gen_test_utils import (
    VISUAL_GEN_LPIPS_GOLDEN_DIR,
    _assert_lpips_below_threshold,
    _golden_media_path,
    _run_lpips_eval,
)
from defs.visual_gen.test_visual_gen_benchmark import RemoteVisualGenServer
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
    reference = _golden_media_path(tmp_path, golden["image"], "H3 image Diffusers reference")
    score = _run_lpips_eval(
        tmp_path, f"h3_image_{precision}", "image", golden["prompt"], reference, output
    )
    if precision == "bf16":
        _assert_lpips_below_threshold(score, golden["lpips_threshold"])


def test_minimax_h3_image_serve(llm_root, tmp_path, monkeypatch):
    """Exercise compiled HTTP generation, request validation, and the BF16 reference gate."""
    model = get_checkpoint("MiniMax-H3-Image")
    golden = json.loads(
        (Path(VISUAL_GEN_LPIPS_GOLDEN_DIR) / "minimax_h3_image_lpips_golden.json").read_text()
    )
    config_path = Path(llm_root) / "examples/visual_gen/configs/minimax-h3-image-bf16-1gpu.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["torch_compile_config"]["enable"] = True
    config["compilation_config"] = {"skip_warmup": False}
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    payload = dict(
        prompt=golden["prompt"],
        seed=golden["seed"],
        size="2048x2048",
        num_inference_steps=6,
        guidance_scale=1.0,
        n=1,
        response_format="url",
        format="png",
    )
    start = time.perf_counter()
    with RemoteVisualGenServer(model=str(model), visual_gen_args=config) as server:
        load_seconds = time.perf_counter() - start
        endpoint = f"http://{server.host}:{server.port}/v1/images/generations"
        invalid = requests.post(endpoint, json={**payload, "num_inference_steps": 5}, timeout=60)
        assert invalid.status_code == 400, invalid.text
        assert "six learned PDD heads" in invalid.text
        start = time.perf_counter()
        response = requests.post(endpoint, json=payload, timeout=600)
        generation_seconds = time.perf_counter() - start
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["size"] == "2048x2048" and data["output_format"] == "png"
        assert len(data["data"]) == 1
        content = requests.get(data["data"][0]["url"], timeout=30)
        assert content.status_code == 200, content.text
        output = tmp_path / "served.png"
        output.write_bytes(content.content)
        with Image.open(output) as image:
            assert image.format == "PNG" and image.size == (2048, 2048)
    (tmp_path / "serve_timings.json").write_text(
        json.dumps(
            {
                "load_and_warmup_seconds": load_seconds,
                "generation_http_seconds": generation_seconds,
                "gpu_count": 1,
            }
        )
    )
    reference = _golden_media_path(tmp_path, golden["image"], "H3 image Diffusers reference")
    score = _run_lpips_eval(
        tmp_path, "h3_image_serve", "image", golden["prompt"], reference, output
    )
    _assert_lpips_below_threshold(score, golden["lpips_threshold"])
