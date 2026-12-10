# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""kimi_k3_nvfp4__sm_107__dep16: its constants are the dep16 generation profile, it reads no
environment variable, and its class declares no model defaults (the recipe carries the engine
settings)."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl"
_TARGET = "kimi_k3_nvfp4__sm_107__dep16"
_CLASS = "ModelingV2KimiK3Nvfp4Sm107Dep16"
_TARGET_DIR = Path(__file__).resolve().parents[7] / _FAMILY.replace(".", "/") / _TARGET

_EXPECTED = {
    "spec_head_fusion": False,
    "fuse_moe_residual": True,
    "fp8w_lowm_gemm": True,
    "ld_fused": False,
    "shared_sm": 0,
    "fc12_die_major": False,
    # The MegaMoE module class, compared by name.
    "megamoe_experts": "K3MegaMoE",
    "router_exact_kda": False,
    "router_bf16_gate": False,
    "fp8_weight_read_moe_mlp": True,
    "latent_ar_own_ws": False,
    "attn_res_pdl": True,
    "attn_res_pdl_max_m": 64,
    "attn_res_mxfp8": False,
    "attn_res_early_trigger": False,
    "kda_prepad_prefill": False,
    "kda_fused_conv_prefill": False,
    "kda_l2_prefetch": False,
    "mla_q_norm_pdl": False,
    "fp4_mla_page_plan": False,
    "fp4_mla_reduce_pdl": False,
    "spec_tail_fusion": True,
    "dspark_tail_v2": False,
    "dspark_context_kv_only": False,
    "torch_mem_safety_margin": 4 * 1024**3,
}


def test_constants_are_the_reference_profile():
    import importlib

    CONSTANTS = importlib.import_module(f"{_FAMILY}.{_TARGET}.modeling").CONSTANTS

    got = dataclasses.asdict(CONSTANTS)
    megamoe = got["megamoe_experts"]
    assert megamoe.__module__ == f"{_FAMILY}.{_TARGET}.modeling", megamoe.__module__
    got["megamoe_experts"] = megamoe.__qualname__
    assert got == _EXPECTED


def test_target_reads_no_environment_variable():
    assert (_TARGET_DIR / "modeling.py").is_file(), _TARGET_DIR
    readers = re.compile(r"os\.environ|getenv\(")
    hits = [
        f"{path.name}:{lineno}"
        for path in sorted(_TARGET_DIR.rglob("*.py"))
        for lineno, line in enumerate(path.read_text().splitlines(), 1)
        if readers.search(line)
    ]
    assert not hits, hits


def test_target_class_declares_its_constants_and_no_model_defaults():
    import importlib

    module = importlib.import_module(f"{_FAMILY}.{_TARGET}.modeling")
    cls = getattr(module, _CLASS)
    # The target owns its model: no class of another SM107 target's glue in its bases.
    others = (
        ".kimi_k3_nvfp4__sm_107__tp1.",
        ".kimi_k3_nvfp4__sm_107__helix8_",
    )
    assert not any(o in base.__module__ for base in cls.__mro__ for o in others), cls.__mro__
    assert cls.K3_CONSTANTS is importlib.import_module(f"{_FAMILY}.{_TARGET}.modeling").CONSTANTS
    # The model loader applies the model defaults of the checkpoint's built-in class before it
    # routes a Modeling V2 target, so a target's get_model_defaults would never run: the recipe
    # carries the engine settings.
    assert not hasattr(cls, "get_model_defaults")


@pytest.mark.parametrize("sm_version,cap", [(107, 4096), (107, 32768), (100, 32768)])
def test_bucket_ladder_is_the_generic_megamoe_ladder(monkeypatch, sm_version, cap):
    """The runner keeps no copy of the MegaMoE bucket rungs: it builds the generic ladder."""
    import importlib

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    module = importlib.import_module(f"{_FAMILY}.{_TARGET}.modeling")
    monkeypatch.setattr(module, "get_sm_version", lambda: sm_version)
    assert module.resolve_buckets(cap) == op.megamoe_ladder(sm_version, cap)


def test_bucket_allocation_follows_the_generic_ladder_plan(monkeypatch):
    """The runner allocates its buckets through the generic ladder plan: a rung whose launches take
    more tmp buffer than the cap's leaves the ladder, and the largest kept bucket's tmp size is noted
    for the device's shared tmp buffer."""
    import importlib
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from tensorrt_llm._torch.moe.custom_ops import cute_dsl_megamoe_custom_op as op

    if not op.IS_MEGAMOE_OP_AVAILABLE:
        pytest.skip("Requires the MegaMoE CuTe DSL op")
    module = importlib.import_module(f"{_FAMILY}.{_TARGET}.modeling")
    tmp_by_bucket = {1024: 0, 4096: 5 << 20, 16384: 21 << 20, 32768: 12 << 20}

    def properties(**kwargs):
        bucket = kwargs["max_tokens_per_rank"]
        return op.MegaMoeKernelProperties(
            128 + bucket, bucket <= 1024, False, tmp_by_bucket[bucket]
        )

    query = Mock(side_effect=properties)
    provider = Mock()
    noted = []
    monkeypatch.setattr(op, "query_megamoe_kernel_properties", query)
    monkeypatch.setattr(op, "get_megamoe_symm_provider", provider)
    monkeypatch.setattr(op, "note_megamoe_tmp_arena_bytes", lambda *args: noted.append(args))
    runner = SimpleNamespace(
        backend=SimpleNamespace(expert_size_per_partition=56),
        ep_size=16,
        ep_rank=0,
        top_k=16,
        hidden_size=3584,
        intermediate_size=3072,
        situ_beta=4.0,
        situ_linear_beta=25.0,
        dtype=torch.bfloat16,
        _ep_pg=object(),
        _buckets=sorted(tmp_by_bucket),
        _direct_input_buckets=set(),
        _symm_providers={},
    )
    module.K3MegaMoE._alloc_symm_providers(runner)
    kept = [1024, 4096, 32768]
    assert runner._buckets == kept and sorted(runner._symm_providers) == kept
    assert [call.kwargs["max_tokens_per_rank"] for call in query.call_args_list] == sorted(
        tmp_by_bucket
    )
    assert [call.kwargs["max_tokens_per_rank"] for call in provider.call_args_list] == kept
    assert [call.kwargs["shared_workspace_bytes"] for call in provider.call_args_list] == [
        128 + bucket for bucket in kept
    ]
    assert runner._direct_input_buckets == {1024}
    assert noted == [(12 << 20, "cuda")]
