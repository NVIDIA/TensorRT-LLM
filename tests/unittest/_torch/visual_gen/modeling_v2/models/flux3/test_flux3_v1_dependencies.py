# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every import the VisualGen Modeling V2 tree makes from outside itself in ``visual_gen``.

The Modeling V2 rules treat an import from a V1 model or backend as a reviewed exception: each
one is listed here with its V2 caller and the reason, and the test fails on any import that is
added, moved or dropped without updating the list (lazy imports inside functions included).
VisualGen runtime services (the pipeline base class, registry, outputs, CUDA graph runner,
config) are listed separately; V2 uses them as every pipeline does.
"""

import ast
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[7] / "tensorrt_llm/_torch/visual_gen/modeling_v2"
_VG = "tensorrt_llm._torch.visual_gen"
_PF = f"{_VG}.models.flux3.pipeline_flux3"
_TARGET = "models/flux3/flux3_klein_nvfp4__sm_120__tp1"
_FAST_VAE = f"{_VG}.models.flux3.fast_vae"

#: V1 model / backend exceptions: (V2 caller, V1 module, symbol) -> why it is reused.
V1_EXCEPTIONS = {
    (
        f"{_TARGET}/pipeline.py",
        f"{_VG}.models.flux3.packed",
        "pack",
    ): "V1's packed layout of image / reference / text tokens and position ids",
    (
        f"{_TARGET}/transformer.py",
        f"{_VG}.models.flux3.packed",
        "Layout",
    ): "the packed layout type (the CUDA graph's t2i / i2i key)",
    (f"{_TARGET}/pipeline.py", _PF, "DEFAULT_SIZE"): "request contract: default output side",
    (f"{_TARGET}/pipeline.py", _PF, "MAX_REFERENCES"): "request contract: reference limit",
    (f"{_TARGET}/pipeline.py", _PF, "PATCH_SIZE"): "pixels per token side",
    (f"{_TARGET}/pipeline.py", _PF, "Flux3References"): "preprocessed references and crop box",
    (f"{_TARGET}/pipeline.py", _PF, "ReferenceInput"): "reference input type",
    (f"{_TARGET}/pipeline.py", _PF, "load_reference_images"): "reference decoding (EXIF, RGB)",
    (
        f"{_TARGET}/pipeline.py",
        _PF,
        "preprocess_references",
    ): "single-reference canvas padding and multi-reference cropping",
    (f"{_TARGET}/pipeline.py", _PF, "flux3_scheduler"): "the constant-shift Euler scheduler",
    (f"{_TARGET}/pipeline.py", _PF, "set_flux3_timesteps"): "linear sigmas 1 .. 1/N",
    (
        f"{_TARGET}/pipeline.py",
        _PF,
        "_prepare_image_ids",
    ): "(t, h, w, l) ids of image and reference tokens (private)",
    (f"{_TARGET}/pipeline.py", _PF, "_prepare_text_ids"): "text token ids (private)",
    (
        f"{_TARGET}/pipeline.py",
        _PF,
        "_patchify_latents",
    ): "VAE latents to packed latents, references (private)",
    (
        f"{_TARGET}/pipeline.py",
        _PF,
        "_unpatchify_latents",
    ): "packed latents to VAE latents, decode (private)",
    (f"{_TARGET}/text_encoder.py", _PF, "HIDDEN_STATE_LAYERS"): "the stacked Qwen3-VL layers",
    (f"{_TARGET}/text_encoder.py", _PF, "PADDING_POSITION_ID"): "padding tokens' position id",
    (f"{_TARGET}/text_encoder.py", _PF, "TEXT_MAX_TOKENS"): "prompt token cap",
    (f"{_TARGET}/text_encoder.py", _PF, "TEXT_PAD_MULTIPLE"): "prompt window multiple",
    (f"{_TARGET}/text_encoder.py", _PF, "padded_text_length"): "prompt window length",
    (f"{_TARGET}/text_encoder.py", _PF, "trim_for_text"): "Qwen3-VL trimming",
    (f"{_TARGET}/pipeline.py", _FAST_VAE, "build_flux3_vae"): "the FLUX 3 VAE modes; fp8 here",
    (f"{_TARGET}/pipeline.py", _FAST_VAE, "Flux3VAE"): "the mode-independent VAE interface",
    (f"{_TARGET}/pipeline.py", _FAST_VAE, "DEFAULT_VAE_MODE"): "V1's default mode, replaced",
    (
        "models/flux3/routing.py",
        _PF,
        "Flux3DistilledPipeline",
    ): "the V1 pipeline routing falls back to (imported lazily)",
    (
        "models/flux3/ops/gemm/_prepare.py",
        f"{_VG}.quantization.ops",
        "quantize_nvfp4",
    ): "ModelOpt's NVFP4 weight recipe for single_blocks.24-27, as V1 quantizes them",
}

#: VisualGen runtime services every pipeline uses.
RUNTIME_SERVICES = {
    (f"{_TARGET}/pipeline.py", f"{_VG}.cuda_graph_runner", "CUDAGraphRunner"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.cuda_graph_runner", "CUDAGraphRunnerConfig"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.output", "CudaPhaseTimer"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.output", "PipelineOutput"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.pipeline", "BasePipeline"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.pipeline", "RefSlotSpec"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.pipeline", "RoleSpec"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.pipeline_registry", "PipelineComponent"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.utils", "classify_worker_error"),
    (f"{_TARGET}/pipeline.py", f"{_VG}.utils", "make_noise_generator"),
    ("models/flux3/routing.py", f"{_VG}.config", "DiffusionPipelineConfig"),
    ("models/flux3/routing.py", f"{_VG}.pipeline", "BasePipeline"),
}


def _outside_imports() -> set:
    found = set()
    for path in sorted(_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text())
        caller = str(path.relative_to(_ROOT))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    # Relative imports must stay inside modeling_v2: at most as deep as the file.
                    depth = len(path.relative_to(_ROOT).parts) - 1
                    assert node.level <= depth + 1, f"{caller} imports outside modeling_v2"
                    continue
                module = node.module or ""
                if module.startswith(_VG) and not module.startswith(f"{_VG}.modeling_v2"):
                    found |= {(caller, module, alias.name) for alias in node.names}
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name.startswith(_VG) and not name.startswith(f"{_VG}.modeling_v2"):
                        found.add((caller, name, "*"))
    return found


def test_every_v1_import_is_listed() -> None:
    found = _outside_imports()
    listed = set(V1_EXCEPTIONS) | RUNTIME_SERVICES
    assert not (found - listed), f"unlisted imports from V1 VisualGen: {sorted(found - listed)}"
    assert not (listed - found), f"listed imports no longer made: {sorted(listed - found)}"


@pytest.mark.parametrize("key", sorted(V1_EXCEPTIONS), ids=lambda k: f"{k[0]}:{k[2]}")
def test_v1_exceptions_resolve(key) -> None:
    """Each listed V1 symbol still exists where the V2 caller imports it from."""
    import importlib

    _, module, name = key
    assert hasattr(importlib.import_module(module), name), f"{module}.{name} is gone"


def test_catalog_imports_no_model_code() -> None:
    """Catalog entries are model-agnostic: nothing under catalog/ imports a family or V1."""
    for caller, module, _ in _outside_imports():
        assert not caller.startswith("catalog/"), f"{caller} imports {module}"
    for path in (_ROOT / "catalog").rglob("*.py"):
        assert "models.flux3" not in path.read_text(), f"{path} names the flux3 family"
