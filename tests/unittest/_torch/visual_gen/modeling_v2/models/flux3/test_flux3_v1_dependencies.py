# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every import the VisualGen Modeling V2 tree makes from outside itself in ``visual_gen``.

The Modeling V2 rules treat an import from a V1 model or backend as a reviewed exception: each
one is listed here with its V2 caller and the reason, and the test fails on any import that is
added, moved or dropped without updating the list (lazy imports inside functions included).
VisualGen runtime services (the pipeline base class, registry, outputs, CUDA graph runner,
config) are listed separately; V2 uses them as every pipeline does.

The sm_107 target computes what V1 computes on SM107, so it reads V1's helpers, constants and
Prims-TS plumbing wherever V1 exposes them; each is listed below with the part of V1's
computation it carries. Its imports from the rest of TensorRT-LLM are listed too
(``SM107_TRTLLM_IMPORTS``): the TRT-LLM modules V1's blocks compute with, and those its own ops
(``ops/``) and the text-mode overlap build on.
"""

import ast
import pathlib
import platform

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = pathlib.Path(__file__).resolve().parents[7] / "tensorrt_llm/_torch/visual_gen/modeling_v2"
_VG = "tensorrt_llm._torch.visual_gen"
_PF = f"{_VG}.models.flux3.pipeline_flux3"
_TARGET = "models/flux3/flux3_klein_nvfp4__sm_120__tp1"
_SM107 = "models/flux3/flux3_klein_nvfp4__sm_107__tp1"
_FAST_VAE = f"{_VG}.models.flux3.fast_vae"
_TF = f"{_VG}.models.flux3.transformer_flux3"
_PRIMS_TS = f"{_VG}.prims_ts"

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
        "models/flux3/routing.py",
        _PF,
        "Flux3Pipeline",
    ): "the V1 pipeline Klein Base routing (route_base) falls back to (imported lazily)",
    (
        "models/flux3/ops/gemm/_prepare.py",
        f"{_VG}.quantization.ops",
        "quantize_nvfp4",
    ): "ModelOpt's NVFP4 weight recipe for single_blocks.24-27, as V1 quantizes them",
    # The sm_107 target: V1's computation on SM107.
    (f"{_SM107}/pipeline.py", _VG, "prims_ts"): "V1's Prims-TS tactic contexts (warmup, denoise)",
    (f"{_SM107}/pipeline.py", _FAST_VAE, "DEFAULT_VAE_MODE"): "V1's default VAE mode, kept",
    (f"{_SM107}/pipeline.py", _FAST_VAE, "Flux3VAE"): "the eager VAE runner (vae_runner)",
    (f"{_SM107}/pipeline.py", _FAST_VAE, "build_flux3_vae"): "the VAE modes, built as in V1",
    (f"{_SM107}/pipeline.py", _FAST_VAE, "check_vae_mode"): "V1's device check of vae_mode",
    (f"{_SM107}/pipeline.py", f"{_VG}.models.flux3.packed", "pack"): "V1's packed layout",
    (f"{_SM107}/pipeline.py", _PF, "DEFAULT_SIZE"): "request contract: default output side",
    (f"{_SM107}/pipeline.py", _PF, "MAX_REFERENCES"): "request contract: reference limit",
    (f"{_SM107}/pipeline.py", _PF, "PATCH_SIZE"): "pixels per token side",
    (f"{_SM107}/pipeline.py", _PF, "WARMUP_TEXT_WINDOWS"): "V1's warmup text windows",
    (f"{_SM107}/pipeline.py", _PF, "Flux3References"): "preprocessed references and crop box",
    (f"{_SM107}/pipeline.py", _PF, "ReferenceInput"): "reference input type",
    (f"{_SM107}/pipeline.py", _PF, "load_reference_images"): "reference decoding (EXIF, RGB)",
    (
        f"{_SM107}/pipeline.py",
        _PF,
        "preprocess_references",
    ): "single-reference canvas padding and multi-reference cropping",
    (f"{_SM107}/pipeline.py", _PF, "flux3_scheduler"): "the constant-shift Euler scheduler",
    (f"{_SM107}/pipeline.py", _PF, "set_flux3_timesteps"): "linear sigmas 1 .. 1/N",
    (f"{_SM107}/pipeline.py", _PF, "_prepare_image_ids"): "image / reference ids (private)",
    (f"{_SM107}/pipeline.py", _PF, "_prepare_text_ids"): "text token ids (private)",
    (f"{_SM107}/pipeline.py", _PF, "_patchify_latents"): "reference latents packing (private)",
    (f"{_SM107}/pipeline.py", _PF, "_unpatchify_latents"): "decode latents unpacking (private)",
    (f"{_SM107}/pipeline.py", _TF, "Flux3TransformerConfig"): "V1's strict config.json reader",
    (f"{_SM107}/text_encoder.py", _PF, "HIDDEN_STATE_LAYERS"): "the stacked Qwen3-VL layers",
    (f"{_SM107}/text_encoder.py", _PF, "PADDING_POSITION_ID"): "padding tokens' position id",
    (f"{_SM107}/text_encoder.py", _PF, "TEXT_MAX_TOKENS"): "prompt token cap",
    (f"{_SM107}/text_encoder.py", _PF, "padded_text_length"): "prompt window length",
    (f"{_SM107}/text_encoder.py", _PF, "trim_for_text"): "Qwen3-VL trimming",
    (
        f"{_SM107}/transformer.py",
        f"{_VG}.attention.attention",
        "apply_rotary_emb",
    ): "the RoPE rotation of V1's three-GEMM NVFP4 QKV fallback",
    (
        f"{_SM107}/transformer.py",
        f"{_VG}.models.flux.pos_embed_flux",
        "FluxPosEmbed",
    ): "V1's FP64 RoPE tables",
    (
        f"{_SM107}/transformer.py",
        f"{_VG}.models.flux3",
        "fused_gemm_common",
    ): "V1's fused-GEMM switch, eligibility, RoPE table and scale layout; registers V1's "
    "Prims-TS tactic table",
    (f"{_SM107}/transformer.py", f"{_VG}.models.flux3.packed", "Bounds"): "packed sample bounds",
    (f"{_SM107}/transformer.py", f"{_VG}.models.flux3.packed", "Layout"): "the packed layout type",
    (f"{_SM107}/transformer.py", f"{_VG}.models.flux3.packed", "bounds"): "packed sample bounds",
    (f"{_SM107}/transformer.py", _TF, "_expand_rows"): "per-sample conditioning rows (private)",
    (f"{_SM107}/transformer.py", _TF, "_select_rows"): "per-sample conditioning rows (private)",
    (f"{_SM107}/transformer.py", _TF, "flux3_timestep_embedding"): "the timestep embedding",
    (f"{_SM107}/transformer.py", _PRIMS_TS, "config_for"): "V1's Prims-TS tactic per M bucket",
    (f"{_SM107}/transformer.py", _PRIMS_TS, "device_supported"): "Prims-TS GPU check",
    (f"{_SM107}/transformer.py", _PRIMS_TS, "m_bucket"): "Prims-TS M buckets",
    (f"{_SM107}/transformer.py", _PRIMS_TS, "nvfp4_qkv_available"): "Prims-TS NVFP4 QKV check",
    (f"{_SM107}/transformer.py", _PRIMS_TS, "token_positions"): "Prims-TS RoPE positions",
    (f"{_SM107}/weights.py", _TF, "swap_norm_out_halves"): "BFL -> V1 output-norm row order",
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
    (f"{_SM107}/pipeline.py", f"{_VG}.output", "CudaPhaseTimer"),
    (f"{_SM107}/pipeline.py", f"{_VG}.output", "PipelineOutput"),
    (f"{_SM107}/pipeline.py", f"{_VG}.pipeline", "BasePipeline"),
    (f"{_SM107}/pipeline.py", f"{_VG}.pipeline", "RefSlotSpec"),
    (f"{_SM107}/pipeline.py", f"{_VG}.pipeline", "RoleSpec"),
    (f"{_SM107}/pipeline.py", f"{_VG}.pipeline_registry", "PipelineComponent"),
    (f"{_SM107}/pipeline.py", f"{_VG}.utils", "classify_worker_error"),
    (f"{_SM107}/pipeline.py", f"{_VG}.utils", "make_noise_generator"),
}

#: The sm_107 target's imports from TensorRT-LLM outside ``visual_gen``: (file relative to the
#: target directory, module, symbol) -> the part of V1's computation it carries.
SM107_TRTLLM_IMPORTS = {
    (
        "pipeline.py",
        "tensorrt_llm._torch.autotuner",
        "AutoTuner",
    ): "the tuning pass V1's warmup runs the Prims-TS tuning context in",
    ("pipeline.py", "tensorrt_llm.logger", "logger"): "logging",
    (
        "transformer.py",
        "tensorrt_llm._torch.modules.layer_norm",
        "LayerNorm",
    ): "the blocks' and output norm's LayerNorm, V1's module",
    (
        "transformer.py",
        "tensorrt_llm._torch.modules.low_m_gemm",
        "_should_apply_low_m_gemm",
    ): "the low-M GEMM gate of V1's unquantized Linear, for the eager BF16 projections (private)",
    (
        "transformer.py",
        "tensorrt_llm._torch.modules.low_m_gemm",
        "apply_low_m_gemm",
    ): "the low-M GEMM dispatcher V1's unquantized Linear calls for few-row eager projections",
    ("transformer.py", "tensorrt_llm._torch.modules.swiglu", "swiglu"): "V1's BF16 SwiGLU",
    ("transformer.py", "tensorrt_llm.logger", "logger"): "logging",
    (
        "transformer.py",
        "tensorrt_llm._torch.modules.multi_stream_utils",
        "forks_now",
    ): "the text-mode overlap: TRT-LLM's eager fork gate (False under autotune's no_eager_forks)",
    (
        "transformer.py",
        "tensorrt_llm._torch.modules.multi_stream_utils",
        "private_stream",
    ): "the text-mode overlap: TRT-LLM's per-device side stream for one purpose",
    (
        "transformer.py",
        "tensorrt_llm._torch.modules.multi_stream_utils",
        "_record_stream",
    ): "the text-mode overlap: TRT-LLM's record_stream walk of the joined results (private)",
    ("ops/gate_up_swiglu_nvfp4.py", "tensorrt_llm.logger", "logger"): "logging",
    (
        "ops/gate_up_swiglu_nvfp4.py",
        "tensorrt_llm._torch.cute_dsl_utils",
        "IS_CUTLASS_DSL_RUBIN_AVAILABLE",
    ): "the fused gate_up kernel's gate: CuTe DSL with the Rubin kernels",
    (
        "ops/gate_up_swiglu_nvfp4.py",
        "tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops",
        "get_max_activate_clusters",
    ): "the max-active-clusters value TRT-LLM's CuTe DSL GEMM runners pass",
    (
        "ops/gate_up_swiglu_nvfp4.py",
        "tensorrt_llm._torch.kernels.blackwell.utils",
        "make_ptr",
    ): "CuTe DSL pointer arguments, as TRT-LLM's CuTe DSL GEMM runners build them",
    (
        "ops/_gate_up_swiglu_nvfp4_kernel.py",
        "tensorrt_llm._torch.kernels.rubin.dense_blockscaled_gemm_persistent",
        "Sm107BlockScaledPersistentDenseGemmKernel",
    ): "the SM107 CuTe DSL NVFP4 GEMM V1's gate_up runs; the fused kernel changes its epilogue",
    ("ops/qk_norm_rope_bf16.py", "tensorrt_llm.logger", "logger"): "logging",
    ("ops/adaln_nvfp4.py", "tensorrt_llm.logger", "logger"): "logging",
}

#: Listed modules that exist only with CuTe DSL (``cute_dsl_utils.IS_CUTLASS_DSL_AVAILABLE``)
#: or only with its Rubin kernels (``IS_CUTLASS_DSL_RUBIN_AVAILABLE``); the target imports them
#: lazily, behind those flags.
_CUTE_DSL_ONLY = {
    "tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops": "IS_CUTLASS_DSL_AVAILABLE",
    "tensorrt_llm._torch.kernels.blackwell.utils": "IS_CUTLASS_DSL_AVAILABLE",
    "tensorrt_llm._torch.kernels.rubin.dense_blockscaled_gemm_persistent": (
        "IS_CUTLASS_DSL_RUBIN_AVAILABLE"
    ),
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


def test_sm107_trtllm_imports_are_listed() -> None:
    """The sm_107 target's imports from TensorRT-LLM outside ``visual_gen``, exactly."""
    found = set()
    for path in sorted((_ROOT / _SM107).rglob("*.py")):
        caller = path.relative_to(_ROOT / _SM107).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and not node.level:
                module = node.module or ""
                if module.startswith("tensorrt_llm") and not module.startswith(_VG):
                    found |= {(caller, module, alias.name) for alias in node.names}
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("tensorrt_llm") and not alias.name.startswith(_VG):
                        found.add((caller, alias.name, "*"))
    assert found == set(SM107_TRTLLM_IMPORTS), sorted(found ^ set(SM107_TRTLLM_IMPORTS))


@pytest.mark.parametrize("key", sorted(SM107_TRTLLM_IMPORTS), ids=lambda k: f"{k[0]}:{k[2]}")
def test_sm107_trtllm_imports_resolve(key) -> None:
    import importlib

    _, module, name = key
    if module in _CUTE_DSL_ONLY:
        from tensorrt_llm._torch import cute_dsl_utils

        if not getattr(cute_dsl_utils, _CUTE_DSL_ONLY[module]):
            # The target imports these lazily behind the same flag. CuTe DSL (nvidia-cutlass-dsl)
            # is a required dependency; cute_dsl_utils leaves the flag False only on Windows or
            # when that import fails. Skip the platform gate, fail the rest
            # (tests/unittest/_torch/visual_gen/AGENTS.md, skip policy).
            if platform.system() == "Windows":
                pytest.skip(f"{module} needs CuTe DSL, which is not supported on Windows")
            pytest.fail(
                f"{module} needs {_CUTE_DSL_ONLY[module]}: CuTe DSL (a required dependency) "
                "or its Rubin helpers did not import"
            )
    assert hasattr(importlib.import_module(module), name), f"{module}.{name} is gone"


def test_catalog_imports_no_model_code() -> None:
    """Catalog entries are model-agnostic: nothing under catalog/ imports a family or V1."""
    for caller, module, _ in _outside_imports():
        assert not caller.startswith("catalog/"), f"{caller} imports {module}"
    for path in (_ROOT / "catalog").rglob("*.py"):
        assert "models.flux3" not in path.read_text(), f"{path} names the flux3 family"
