# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve a single native LTX-2.3 checkpoint before pipeline configuration/loading."""

from pathlib import Path

from tensorrt_llm.llmapi.utils import download_hf_partial

LTX23_MODEL_ID = "Lightricks/LTX-2.3"

_WORKFLOW_CHECKPOINTS = {
    "generation": "ltx-2.3-22b-dev.safetensors",
    "retake": "ltx-2.3-22b-distilled-1.1.safetensors",
}


def ltx23_two_stage_paths(
    pipeline_config: dict, workflow: str, cache_backend: str | None
) -> dict[str, str]:
    """Validate the same explicit two-stage request for Hub downloads and routing.

    Args:
        pipeline_config: Model options with optional auxiliary paths.
        workflow: Selected LTX-2.3 workflow.
        cache_backend: Active cache backend, if any.
    """
    if workflow not in _WORKFLOW_CHECKPOINTS:
        raise ValueError(f"Unsupported LTX-2.3 workflow: {workflow!r}")
    paths = {
        key: str(pipeline_config[key])
        for key in ("spatial_upsampler_path", "distilled_lora_path")
        if pipeline_config.get(key)
    }
    if paths and workflow == "retake":
        raise ValueError("LTX-2.3 two-stage auxiliary paths are not supported for retake.")
    if len(paths) == 1:
        raise ValueError(
            "LTX-2.3 two-stage requires both pipeline_config.spatial_upsampler_path "
            "and pipeline_config.distilled_lora_path."
        )
    if paths and cache_backend is not None:
        raise ValueError(
            "LTX-2.3 explicit two-stage paths cannot be combined with "
            f"cache_backend={cache_backend!r}."
        )
    return paths


def ltx23_auxiliary_filenames(paths: dict[str, str]) -> dict[str, str]:
    """Return only exact filenames relative to the checkpoint.

    Args:
        paths: Validated two-stage paths, including local files or directories.
    """
    filenames = {}
    for key, name in paths.items():
        if Path(name).name != name or "\\" in name or not name.endswith(".safetensors"):
            continue
        if any(char in name for char in "*?["):
            raise ValueError(f"pipeline_config.{key}: expected an exact filename, not a pattern")
        filenames[key] = name
    return filenames


def resolve_ltx23_checkpoint(
    model: str,
    *,
    workflow: str,
    revision: str | None = None,
    pipeline_config: dict | None = None,
    cache_backend: str | None = None,
) -> str:
    """Resolve a local file, directory, or Hub ID to one workflow's checkpoint.

    Explicit safetensors files are preserved. Directories and Hub repositories
    must contain the canonical filename for the requested workflow; no fallback
    to another checkpoint variant is allowed. Hub downloads use the shared
    file-lock-protected utility, including its offline-cache behavior.

    Args:
        model: Local file, directory, or Hub repository ID.
        workflow: Select the generation or retake checkpoint.
        revision: Hub revision for all requested files.
        pipeline_config: Model options with optional two-stage paths.
        cache_backend: Active cache backend, if any.
    """
    paths = ltx23_two_stage_paths(pipeline_config or {}, workflow, cache_backend)
    filename = _WORKFLOW_CHECKPOINTS[workflow]
    path = Path(model)
    if path.is_file():
        if path.suffix != ".safetensors":
            raise ValueError(f"LTX-2.3 checkpoint must be a .safetensors file: {model}")
        return str(path)
    if path.is_dir():
        checkpoint = path / filename
    elif path.suffix == ".safetensors" or path.is_absolute() or model.startswith((".", "~")):
        raise FileNotFoundError(f"LTX-2.3 checkpoint path not found: {model}")
    else:
        # Download the main and auxiliary files from the same snapshot, even for a moving ref.
        filenames = [filename, *ltx23_auxiliary_filenames(paths).values()]
        checkpoint = (
            Path(download_hf_partial(model, allow_patterns=filenames, revision=revision)) / filename
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"LTX-2.3 {workflow} checkpoint not found: {checkpoint}")
    return str(checkpoint)
