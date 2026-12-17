# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-merge, single-GPU public-example parity across the first eviction boundary."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from defs.common import venv_check_call
from defs.examples.visual_gen.visual_gen_test_utils import (
    _golden_media_path,
    _lpips_model_path,
    _preserve_lpips_candidate_on_failure,
    _require_exists,
    _run_reusable_image_lpips_eval,
)
from PIL import Image


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_sim_transfer_example_parity(
    _visual_gen_deps,
    llm_root: str,
    llm_venv,
    _visual_gen_lpips_scorer,
    tmp_path: Path,
    request: pytest.FixtureRequest,
):
    import av
    from huggingface_hub import hf_hub_download

    # 121 pixel frames = 31 latent frames: this exercises eviction with W=30.
    # The small CPU unit tests check exact retained-token identities separately.
    model = _lpips_model_path("Cosmos3-Nano-Sim-Transfer")
    _require_exists(model, "Cosmos3-Nano-Sim-Transfer checkpoint", is_dir=True)

    provenance = json.loads(
        (Path(__file__).parent / "test_data/sim_transfer/provenance.json").read_text()
    )

    def sample(name: str) -> str:
        path = Path(model) / "assets/sample_data/example2" / name
        if not path.is_file():
            path = Path(
                hf_hub_download(
                    "nvidia/Cosmos3-Nano-Sim-Transfer",
                    f"assets/sample_data/example2/{name}",
                    revision=provenance["revision"],
                )
            )
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == provenance["official_inputs_sha256"][name]
        )
        return str(path)

    output = tmp_path / "generated.mp4"
    script = Path(llm_root) / "examples/visual_gen/models/cosmos3/cosmos3_sim_transfer.py"
    venv_check_call(
        llm_venv,
        [
            str(script),
            "--model",
            model,
            "--control",
            sample("example2_edge.mp4"),
            "--hint",
            "edge",
            "--prompt",
            sample("example2_upsampled_prompt.json"),
            "--height",
            "480",
            "--width",
            "832",
            "--num-frames",
            "121",
            "--fps",
            "30",
            "--kv_cache_inference_size",
            "30",
            "--attention_sink_size",
            "3",
            "--seed",
            "2025",
            "--output",
            str(output),
        ],
        env={"TRTLLM_DISABLE_COSMOS3_GUARDRAILS": "1"},
    )
    count = 0
    with av.open(str(output)) as container:
        stream = container.streams.video[0]
        assert (stream.width, stream.height, float(stream.average_rate)) == (832, 480, 30)
        for index, frame in enumerate(container.decode(video=0)):
            count += 1
            if index in (0, 60, 120):
                Image.fromarray(frame.to_ndarray(format="rgb24")).save(
                    tmp_path / f"frame_{index}.png"
                )
    assert count == 121
    scores = [
        _run_reusable_image_lpips_eval(
            f"sim-transfer-{index}",
            _golden_media_path(
                tmp_path, f"cosmos3_sim_transfer_{index}.png", "Sim-Transfer reference"
            ),
            tmp_path / f"frame_{index}.png",
            _visual_gen_lpips_scorer,
        )
        for index in (0, 60, 120)
    ]
    # Allow headroom for different GPU steppings while catching semantic regressions.
    for index, score in zip((0, 60, 120), scores, strict=True):
        _preserve_lpips_candidate_on_failure(
            request, score, 0.10, tmp_path / f"frame_{index}.png", f"sim_transfer_{index}.png"
        )
    assert sum(scores) / len(scores) <= 0.10, scores
    assert max(scores) <= 0.15, scores
