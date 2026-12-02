# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import types
from pathlib import Path

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


@pytest.fixture
def make_m3_config():
    def make_config(
        tp: int,
        *,
        moe_layers: tuple[int, ...] = (0, 1),
        sparse_layers: tuple[int, ...] = (0, 1),
        head_dim: int = 128,
        fused_projection: bool = False,
    ) -> ModelConfig[PretrainedConfig]:
        return ModelConfig(
            pretrained_config=PretrainedConfig(
                dtype=torch.bfloat16,
                vocab_size=128,
                hidden_size=128,
                num_hidden_layers=len(moe_layers),
                num_attention_heads=tp,
                num_key_value_heads=tp,
                head_dim=head_dim,
                max_position_embeddings=32,
                dense_intermediate_size=256,
                shared_intermediate_size=256,
                intermediate_size=256,
                num_local_experts=8,
                num_experts_per_tok=2,
                n_shared_experts=1,
                rms_norm_eps=1e-6,
                moe_layer_freq=moe_layers,
                sparse_attention_config={
                    "sparse_attention_freq": sparse_layers,
                    "sparse_num_index_heads": tp,
                    "sparse_index_dim": 128,
                },
            ),
            mapping=Mapping(world_size=tp, tp_size=tp),
            quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
            sparse_attention_config=MiniMaxM3SparseAttentionConfig(
                implementation="msa",
                indexer_kv_dtype="fp8",
                sparse_num_index_heads=tp,
                fuse_qkv_index_projection=fused_projection,
            ),
            allreduce_strategy="NCCL",
            max_num_tokens=32,
        )

    return make_config


@pytest.fixture
def make_cuda_m3_config(make_m3_config):
    if not torch.cuda.is_available():
        pytest.skip("MiniMax-M3 constructors allocate CUDA resources")
    return make_m3_config


_FAMILY_TESTS = Path(__file__).resolve().parent
_FAMILY_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_MODEL_CORE_ARCH = re.compile(r"__(sm_\d+)__")


def _current_arch() -> str | None:
    """The visible GPU's architecture as an ``Arch`` value (``sm_103``), or None without a GPU."""
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}"


def _op_class(value: object) -> type | None:
    """The minimax_m3 op class ``value`` is (an op instance or an op class), else None."""
    if isinstance(value, OpWrapper):
        value = type(value)
    if (
        isinstance(value, type)
        and issubclass(value, OpWrapper)
        and value.__module__.startswith(_FAMILY_PACKAGE)
    ):
        return value
    return None


def _family_ops(module: types.ModuleType, names: frozenset[str] | None = None) -> set[type]:
    """The minimax_m3 ops a test module binds, or, with ``names``, the ones those names reach.

    A module-level name bound to an op instance or class counts when it is in ``names``; a family module bound to
    a name in ``names`` contributes the ops of its attributes that are in ``names`` too (``mod.op_x``), or all its
    ops when none of them is named.
    """
    ops = set()
    for name, value in vars(module).items():
        if names is not None and name not in names:
            continue
        op = _op_class(value)
        if op is not None:
            ops.add(op)
        elif isinstance(value, types.ModuleType) and value.__name__.startswith(_FAMILY_PACKAGE):
            members = {
                attr: _op_class(member)
                for attr, member in vars(value).items()
                if _op_class(member) is not None and _op_class(member).__module__ == value.__name__
            }
            named = {op for attr, op in members.items() if names is not None and attr in names}
            ops |= named or set(members.values())
    return ops


def _archs_of(ops: set[type]) -> frozenset[str]:
    """Where every op of ``ops`` is certified; where any is, if they share no architecture."""
    archs = [frozenset(a.value for a in op.ARCHS) for op in ops if op.ARCHS]
    if not archs:
        return frozenset()
    return frozenset.intersection(*archs) or frozenset.union(*archs)


def _test_archs(item: pytest.Item) -> tuple[frozenset[str], str]:
    """Where a test can run, and why: its ModelCore's architecture, else the ``ARCHS`` of the ops it drives.

    A test under ``<model_core>/`` (``..._nvfp4__sm_107__tp2``) runs on that ModelCore's architecture. A
    family-level test runs where the family ops its function names are all certified (the intersection of their
    ``ARCHS``; their union if they share none); a function that names no op takes the ops its module binds.
    An empty set means no architecture restriction from here.
    """
    path = Path(str(item.path)).resolve()
    rel = path.relative_to(_FAMILY_TESTS)
    for part in rel.parts[:-1]:
        m = _MODEL_CORE_ARCH.search(part)
        if m:
            return frozenset({m.group(1)}), f"ModelCore {part}"
    module = getattr(item, "module", None)
    if module is None:
        return frozenset(), ""
    function = getattr(item, "function", None)
    code = getattr(function, "__code__", None)
    if code is not None:
        archs = _archs_of(_family_ops(module, frozenset(code.co_names)))
        if archs:
            return archs, "ARCHS of the ops it drives"
    return _archs_of(_family_ops(module)), "ARCHS of the ops its module drives"


def _model_core_arch(path: Path) -> tuple[str, str] | None:
    """(architecture, ModelCore directory) of a file under ``<model_core>/``, else None."""
    try:
        rel = Path(str(path)).resolve().relative_to(_FAMILY_TESTS)
    except ValueError:
        return None
    for part in rel.parts[:-1]:
        m = _MODEL_CORE_ARCH.search(part)
        if m:
            return m.group(1), part
    return None


class _OffArchModule(pytest.Module):
    """A ModelCore's test module on another architecture: skipped whole, without importing it (its module-level code
    may build kernels for its own architecture)."""

    def _getobj(self):
        pytest.skip(self.m3_skip_reason, allow_module_level=True)


def pytest_pycollect_makemodule(module_path, parent):
    """Collect a test module of a ModelCore of another architecture as one skip, before it is imported."""
    arch = _current_arch()
    owner = _model_core_arch(module_path) if arch is not None else None
    if owner is None or owner[0] == arch or not module_path.name.startswith("test_"):
        return None
    module = _OffArchModule.from_parent(parent, path=module_path)
    module.m3_skip_reason = f"{arch}: certified on {owner[0]} only (ModelCore {owner[1]})"
    return module


def pytest_collection_modifyitems(config, items):
    """Skip every minimax_m3 test on a GPU its ModelCore or its ops are not certified on (rule 6).

    One place for the architecture gate: a test needs no architecture check of its own. CPU-only tests are
    not gated. This hook sees the whole session's items, so it only touches the ones under this directory.
    """
    arch = _current_arch()
    if arch is None:
        return
    for item in items:
        try:
            Path(str(item.path)).resolve().relative_to(_FAMILY_TESTS)
        except ValueError:
            continue
        if item.get_closest_marker("cpu_only") is not None:
            continue
        archs, why = _test_archs(item)
        if archs and arch not in archs:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"{arch}: certified on {', '.join(sorted(archs))} only ({why})"
                )
            )
