# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the Praxis-1 family uses from outside itself, pinned file by file.

The Dependencies section of the family README gives the reason for each entry. The standard library,
torch and numpy are not pinned.
"""

import ast
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[7]
_TORCH = "tensorrt_llm._torch"
_VG = f"{_TORCH}.visual_gen"
_PRAXIS = f"{_VG}.modeling_v2.models.praxis"
_UNPINNED = {"numpy", "torch"}
# Calls whose string argument names a module, such as a probe for an optional package.
_IMPORT_CALLS = {"__import__", "find_spec", "import_module"}

# VisualGen runtime services and TensorRT-LLM utilities.
_SERVICES = {
    "ops/moe.py": {"tensorrt_llm._utils.get_sm_version"},
    "ops/window_attention.py": {f"{_TORCH}.cute_dsl_utils.load_flash_attn_cute_forward"},
    "pipeline_registry.py": {
        "tensorrt_llm._utils.get_sm_version",
        f"{_VG}.config.DiffusionPipelineConfig",
        f"{_VG}.pipeline.BasePipeline",
    },
    "policy/episode.py": {"tensorrt_llm._utils.maybe_pin_memory"},
    "praxis1/pipeline.py": {
        f"{_TORCH}.autotuner.autotune",
        "tensorrt_llm.llmapi.utils.download_hf_model",
        "tensorrt_llm.logger.logger",
        f"{_VG}.action_policy.IMAGES_PARAM",
        f"{_VG}.action_policy.ActionPolicySpec",
        f"{_VG}.action_policy.action_observation_param_specs",
        f"{_VG}.output.CudaPhaseTimer",
        f"{_VG}.output.PipelineOutput",
        f"{_VG}.pipeline.BasePipeline",
        f"{_VG}.pipeline.ExtraParamSchema",
        f"{_VG}.pipeline_registry.PipelineComponent",
        f"{_VG}.pipeline_registry.register_pipeline",
    },
}
# V1 backend exceptions: the MoE runners of the LLM PyTorch backend and their weight layout.
_V1_BACKEND = {
    "ops/moe_cutlass.py": {f"{_TORCH}.custom_ops"},
    "ops/moe_trtllm_gen.py": {
        f"{_TORCH}.custom_ops",
        f"{_TORCH}.moe.fused_moe.quantization.trtllmgen_maybe_get_cached_w2_permute_indices",
        f"{_TORCH}.moe.fused_moe.quantization.trtllmgen_maybe_get_cached_w3_w1_permute_indices",
        f"{_TORCH}.moe.fused_moe.routing.RoutingMethodType",
    },
}
# Public third-party APIs.
_THIRD_PARTY = {
    "checkpoint.py": {"safetensors.safe_open"},
    "components/text_encoder.py": {
        "safetensors.safe_open",
        "transformers.AutoConfig",
        "transformers.AutoTokenizer",
        "transformers.Qwen3_5TextModel",
    },
    "components/vae.py": {"diffusers.AutoencoderKLWan", "safetensors.torch.load_file"},
}
# Native ops and classes, ``torch.ops.<namespace>.<name>`` or ``torch.classes.<namespace>.<name>``.
_NATIVE_OPS = {
    "ops/moe_cutlass.py": {"torch.ops.trtllm.fused_moe"},
    "ops/moe_trtllm_gen.py": {"torch.ops.trtllm.bf16_moe_runner"},
}
# Importing this package registers the native ops the family calls.
_CUSTOM_OPS = _REPO / "tensorrt_llm" / "_torch" / "custom_ops"
# How it registers an op: torch.library.custom_op, or fast_custom_op (custom_ops/fast_custom_op.py),
# the drop-in it uses for the hot ops.
_OP_REGISTRARS = {"torch.library.custom_op", "fast_custom_op"}


def _family_files() -> Iterator[tuple[str, ast.AST, str]]:
    """``(path relative to the family, syntax tree, package)`` of every family source file."""
    root = _REPO.joinpath(*_PRAXIS.split("."))
    assert root.is_dir(), f"Missing source package: {_PRAXIS}"
    for path in sorted(root.rglob("*.py")):
        package = ".".join(path.parent.relative_to(_REPO).parts)
        yield path.relative_to(root).as_posix(), ast.parse(path.read_text()), package


def _dotted(node: ast.AST) -> str | None:
    """``a.b.c`` of a chain of attribute accesses on a name, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _imports(tree: ast.AST, package: str) -> Iterator[tuple[int, str]]:
    """``(line, name)`` of every import; ``from`` imports name ``module.symbol``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            arg = node.args[0]
            if (
                name in _IMPORT_CALLS
                and isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
            ):
                yield node.lineno, arg.value


def _outside_family(name: str) -> bool:
    if name == _PRAXIS or name.startswith(f"{_PRAXIS}."):
        return False
    top = name.split(".")[0]
    return top not in sys.stdlib_module_names and top not in _UNPINNED


def _native_ops(tree: ast.AST) -> dict[str, int]:
    """Native ops and classes a file references, by name, with the line of the first reference."""
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        parts = (_dotted(node) or "").split(".")
        if len(parts) >= 4 and parts[0] == "torch" and parts[1] in ("ops", "classes"):
            name = ".".join(parts[:4])
            found[name] = min(found.get(name, node.lineno), node.lineno)
    return found


def _differences(path: str, found: dict[str, int], expected: set[str]) -> list[str]:
    added = [f"{name} (line {found[name]})" for name in sorted(set(found) - expected)]
    removed = sorted(expected - set(found))
    problems = [f"{path} uses unlisted {', '.join(added)}"] if added else []
    if removed:
        problems.append(f"{path} no longer uses {', '.join(removed)}")
    return problems


def test_imports_from_outside_the_family() -> None:
    expected: dict[str, set[str]] = {}
    for listing in (_SERVICES, _V1_BACKEND, _THIRD_PARTY):
        for path, names in listing.items():
            expected.setdefault(path, set()).update(names)
    problems = []
    seen = set()
    for path, tree, package in _family_files():
        seen.add(path)
        found: dict[str, int] = {}
        for lineno, name in _imports(tree, package):
            if _outside_family(name):
                found[name] = min(found.get(name, lineno), lineno)
        problems += _differences(path, found, expected.get(path, set()))
    problems += [f"{path} is listed but missing" for path in sorted(set(expected) - seen)]
    assert not problems, "\n".join(problems)


def test_native_ops() -> None:
    problems = []
    seen = set()
    for path, tree, _ in _family_files():
        seen.add(path)
        problems += _differences(path, _native_ops(tree), _NATIVE_OPS.get(path, set()))
    problems += [f"{path} is listed but missing" for path in sorted(set(_NATIVE_OPS) - seen)]
    assert not problems, "\n".join(problems)


def test_custom_ops_register_the_native_ops() -> None:
    registered = set()
    for path in sorted(_CUSTOM_OPS.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Call)
                and _dotted(node.func) in _OP_REGISTRARS
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                registered.add(f"torch.ops.{str(node.args[0].value).replace('::', '.')}")
    used = set().union(*_NATIVE_OPS.values())
    assert used <= registered, f"not registered in {_CUSTOM_OPS}: {sorted(used - registered)}"
