# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from zipfile import BadZipFile, ZipFile

import torch

HF_ID = "Efficient-Large-Model/LongLive-2.0-5B"
HF_REVISION = "8521079b863720a57c1a8d9b19c8d9e6ccb04c0f"
PIPELINE_NAME = "LongLive2Pipeline"
CHECKPOINT_FILE = "model_bf16.pt"
WAN_COMPONENTS_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
# Use only the matching base VAE and text encoder.
WAN_COMPONENTS_REVISION = "b8fff7315c768468a5333511427288870b2e9635"


def is_longlive2_checkpoint(directory: Path) -> bool:
    """Recognize the official torch archive without deserializing its contents."""
    path = directory / CHECKPOINT_FILE
    if not path.is_file():
        return False
    try:
        with ZipFile(path) as archive:
            return "longlive2_merged_generator/data.pkl" in archive.namelist()
    except BadZipFile:
        return False


def load_denoiser_weights(directory: str) -> dict[str, torch.Tensor]:
    """Load the merged generator weights from the checkpoint directory."""
    checkpoint = torch.load(
        Path(directory) / CHECKPOINT_FILE, map_location="cpu", weights_only=True, mmap=True
    )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{CHECKPOINT_FILE} must contain a checkpoint dictionary.")
    for field, expected in (
        ("checkpoint_format", "longlive_generator_merged_lora"),
        ("model_name", "Wan2.2-TI2V-5B"),
        ("dtype", "bfloat16"),
    ):
        value = checkpoint.get(field)
        if not isinstance(value, str) or value != expected:
            raise ValueError(f"{CHECKPOINT_FILE} requires {field}={expected!r}.")
    generator = checkpoint.get("generator")
    if not isinstance(generator, dict) or not generator:
        raise ValueError(f"{CHECKPOINT_FILE} requires a non-empty generator dictionary.")
    for name, weight in generator.items():
        if not isinstance(name, str) or not name.startswith("model."):
            raise ValueError(f"{CHECKPOINT_FILE} generator keys must start with 'model.'.")
        if not isinstance(weight, torch.Tensor):
            raise ValueError(f"{CHECKPOINT_FILE} generator entry {name!r} must be a tensor.")
    return {name.removeprefix("model."): weight for name, weight in generator.items()}
