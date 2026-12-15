# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the public GSM8K evaluator on the Beam DFlash2 recipe and check acceptance on the same replies."""

import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import yaml

from .....conftest import get_device_count, get_llm_root, llm_models_root
from ....accuracy_core import assert_acceptance_length

EXAMPLES_DIR = Path(__file__).resolve().parents[7] / "examples" / "llm-api"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))
from gsm8k_eval import protocol, records, runner  # noqa: E402

RECIPE = "beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml"
STAGING = "beam/nvfp4-dflash2-fp8kv"
MANIFEST_SHA256 = "3d4d297f47dc9538a45042135a59215c956fd85d390d13cd382b95694b1b899e"
MIN_CORRECT = 95


def _asset(root: Path, name: str, default: str) -> Path:
    value = os.environ.get(name, f"{STAGING}/{default}")
    path = Path(value)
    if not value or path.is_absolute() or ".." in path.parts:
        pytest.fail(f"{name} must be relative to LLM_MODELS_ROOT")
    return root / path


def _checkpoint(directory: Path, *, target: bool) -> dict:
    """Bind resumable results to metadata and shard sizes without hashing the weights."""
    names = ["config.json"]
    index = directory / "model.safetensors.index.json"
    if target:
        names.extend(["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"])
        names.extend(
            n
            for n in ("generation_config.json", "hf_quant_config.json")
            if (directory / n).is_file()
        )
    if target or index.is_file():
        names.append(index.name)
        weights = json.loads(index.read_text())["weight_map"]
        assert isinstance(weights, dict) and weights, f"Empty weight map in {index}"
        shards = sorted(set(weights.values()))
    else:
        shards = ["model.safetensors"]
    sizes = {}
    for shard in shards:
        path = directory / shard
        assert path.is_file(), f"Missing checkpoint shard {path}"
        sizes[shard] = path.stat().st_size
    return {
        "files": {name: protocol.sha256_file(directory / name) for name in names},
        "weights": protocol.sha256_text(protocol.canonical_json(sizes)),
        "layers": json.loads((directory / "config.json").read_text()).get("num_hidden_layers"),
    }


def _check_scales(path: Path, target: dict, draft: dict) -> None:
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.weights import (
        scale_section,
    )

    table = json.loads(path.read_text())
    assert isinstance(table, dict), f"Expected a scale table in {path}"
    for name, checkpoint in (("target", target), ("draft", draft)):
        scales = scale_section(table, name, str(path))
        assert scales is not None, f"Missing {name} scales in {path}"
        if checkpoint["layers"] is not None:
            assert len(scales) == checkpoint["layers"], f"Wrong number of {name} scales in {path}"


def _build_id(root: Path) -> str:
    """Do not resume replies from a different or unidentified build."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, timeout=30
        ).strip()
    except (OSError, subprocess.SubprocessError):
        try:
            files = importlib.metadata.files("tensorrt_llm") or ()
        except importlib.metadata.PackageNotFoundError:
            files = ()
        hashes = {str(p): p.hash.value for p in files if p.parts[0] == "tensorrt_llm" and p.hash}
        return protocol.sha256_text(protocol.canonical_json(hashes)) if hashes else uuid.uuid4().hex


def _gpu_ids() -> tuple[str, ...]:
    """Give the memory monitor the same physical GPU indices as the server."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,compute_cap", "--format=csv,noheader"],
        text=True,
        timeout=60,
    )
    devices = {}
    for line in output.splitlines():
        index, uid, name, capability = (field.strip() for field in line.split(","))
        devices[index] = devices[uid] = (index, name, capability)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected = (
        [devices[i.strip()] for i in visible.split(",")]
        if visible
        else list(dict.fromkeys(devices.values()))[:4]
    )
    assert len(selected) == len(set(selected)) == 4 and all(
        "GB300" in name and cap == "10.3" for _, name, cap in selected
    ), selected
    return tuple(index for index, _, _ in selected)


@pytest.mark.skip_less_device(4)
@pytest.mark.skip_device_not_contain(["GB300"])
def test_gsm8k_first100(request, tmp_path, timeout_from_marker, timeout_from_command_line):
    enabled = os.environ.get("TRTLLM_RUN_NVFP4_SERVING_GSM8K100", "1")
    if enabled in ("", "0") or int(get_device_count()) != 4:
        pytest.skip("Beam qualification requires an enabled run on four GB300 GPUs")
    assert enabled == "1", "Set TRTLLM_RUN_NVFP4_SERVING_GSM8K100 to 0 or 1"
    timeout = timeout_from_marker if timeout_from_marker is not None else timeout_from_command_line
    assert timeout is not None and math.isfinite(timeout) and timeout > 360, (
        "Set a finite timeout above 360 seconds"
    )
    assert protocol.PROTOCOL_ID == "beam-gsm8k-first100-public-v1"
    assert protocol.sha256_file(protocol.MANIFEST_PATH) == MANIFEST_SHA256

    root, repo = Path(llm_models_root()), Path(get_llm_root())
    target = _asset(root, "TRTLLM_TEST_TARGET_RELATIVE_PATH", "target")
    draft = _asset(root, "TRTLLM_TEST_DRAFTER_RELATIVE_PATH", "drafter")
    dataset = root / "datasets/openai/gsm8k"
    assert dataset.is_dir(), f"Missing GSM8K dataset {dataset}"
    recipe = repo / "examples/configs/curated" / RECIPE
    config = yaml.safe_load(recipe.read_text())
    spec = config["speculative_config"]
    assert spec["speculative_model"] == "<DRAFTER_CHECKPOINT>"
    spec["speculative_model"] = str(draft)
    assert config["reasoning_parser"] == "beam_harmony_text"
    assert config["kv_cache_config"]["dtype"] == "fp8"
    assert config["max_seq_len"] > protocol.MAX_TOKENS
    scale_env = "TRTLLM_TEST_KV_SCALES_RELATIVE_PATH"
    scales = _asset(root, scale_env, "kv_cache_scales.json")
    if scale_env not in os.environ and not os.path.lexists(scales):
        scales = recipe.parent / config["beam_kv_cache_scale_file"]
    target_info = _checkpoint(target, target=True)
    draft_info = _checkpoint(draft, target=False)
    _check_scales(scales, target_info, draft_info)
    # The evaluator writes the YAML in a different directory.
    config["beam_kv_cache_scale_file"] = str(scales.absolute())
    config["per_request_spec_decode_stats"] = True
    rendered = yaml.safe_dump(config, sort_keys=False)
    assert not re.search(r"<[A-Z][A-Z0-9_]*>", rendered)
    env = dict(
        os.environ,
        TRTLLM_SKIP_KV_CACHE_ESTIMATION="1",
        TRTLLM_MODELING_V2_KV_CACHE_SCALES=str(scales),
    )
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    try:
        version = importlib.metadata.version("tensorrt_llm")
    except importlib.metadata.PackageNotFoundError:
        version = None
    output = Path(request.config.getoption("--output-dir") or tmp_path)
    summary = runner.run(
        dataset_dir=dataset,
        output_dir=output / "nvfp4_serving_gsm8k_first100",
        num_questions=100,
        concurrency=config["max_batch_size"],
        chat_template_kwargs=protocol.BEAM_CHAT_TEMPLATE_KWARGS,
        time_budget_s=timeout - 300,  # Reserve five minutes for shutdown and reporting.
        max_seq_len=config["max_seq_len"],
        min_correct=MIN_CORRECT,
        managed=runner.ManagedServer(
            argv=(
                "trtllm-serve",
                str(target),
                "--chat_template",
                str(target / "chat_template.jinja"),
            ),
            env=env,
            gpu_ids=_gpu_ids(),
            generated_config=rendered,
            settings=config,
        ),
        identity_extra={
            "target": target_info,
            "drafter": draft_info,
            "build": _build_id(repo),
            "tensorrt_llm": version,
            "skip_kv_cache_estimation": env["TRTLLM_SKIP_KV_CACHE_ESTIMATION"],
            "kv_scales": protocol.sha256_file(scales),
            "recipe": protocol.sha256_file(recipe),
        },
    )
    problems = list(summary["verdict"]["problems"])
    try:
        acceptance_length = records.measured_acceptance_length(summary)
        print(f"Beam DFlash2 mean acceptance length: {acceptance_length:.6f}")
        assert_acceptance_length("BeamNVFP4TP4::dflash2_fp8kv_gsm8k_first100", acceptance_length)
    except (ValueError, AssertionError) as error:
        problems.append(str(error))
    if problems:
        pytest.fail("; ".join(problems) + f" (results: {summary['results_dir']})", pytrace=False)
