# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the SM107 conversion scope for a release-image test overlay, before pytest.

Run inside the target container with its CUDA compiler, Ninja, C++ compiler and
installed torch. Pass scratch directories explicitly; no inference-time build is
installed. The normal wheel build continues to use add_visual_gen_native.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--libs-dir", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    build = args.build_dir.resolve()
    libs = args.libs_dir.resolve()
    source = repo / "tensorrt_llm/_torch/visual_gen/modeling_v2/models/minimax_h3/fp8_u1/csrc"
    build.mkdir(parents=True, exist_ok=True)
    libs.mkdir(parents=True, exist_ok=True)
    definitions = [
        "-DTRTLLM_VG_TORCH_NS=vg_minimax_h3_fp8_u1",
        "-DTRTLLM_VG_SCOPE=models::family_minimax_h3::target_fp8_u1",
    ]
    # The explicit architecture also prevents cpp_extension from deriving a
    # different target from CUDA_VISIBLE_DEVICES or TORCH_CUDA_ARCH_LIST.
    artifact = load(
        name="h3_recipe_conversions",
        sources=[
            str(source / name)
            for name in ("staticQuant.cu", "sharedCast.cu", "conversionBindings.cpp")
        ],
        extra_cflags=["-O3", *definitions],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_107a,code=sm_107a", *definitions],
        extra_include_paths=[str(repo / "cpp"), str(repo / "cpp/include")],
        build_directory=str(build),
        is_python_module=False,
        verbose=True,
    )
    namespace = torch.ops.vg_minimax_h3_fp8_u1
    for name in ("quantize_config", "quant_out_config", "factors", "cast", "cast_out"):
        getattr(namespace, name)
    artifact = Path(artifact)
    destination = libs / artifact.name
    if artifact.resolve() != destination.resolve():
        shutil.copy2(artifact, destination)
    manifest = libs / "visual_gen_native.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else {}
    entries["models/minimax_h3/fp8_u1"] = {
        "library": artifact.name,
        "namespace": "vg_minimax_h3_fp8_u1",
    }
    temporary = manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(entries, indent=2) + "\n")
    temporary.replace(manifest)
    print(f"Installed SM107 conversion scope: {destination}; manifest: {manifest}")


if __name__ == "__main__":
    main()
