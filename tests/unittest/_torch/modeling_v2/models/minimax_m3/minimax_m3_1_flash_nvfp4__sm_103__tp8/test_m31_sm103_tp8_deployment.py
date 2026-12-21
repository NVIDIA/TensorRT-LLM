# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deployment the MiniMax-M3.1-Flash sm_103 tp8 ModelCore admits (`deployment.refused`), CPU only."""

import importlib
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._native import NoTarget

pytestmark = pytest.mark.cpu_only

_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp8"


@pytest.fixture(scope="module")
def deployment():
    try:
        return importlib.import_module(f"{_PKG}.deployment")
    except NoTarget as no_target:
        pytest.skip(str(no_target))


def _mapping(**overrides):
    fields = dict(
        world_size=8,
        tp_size=8,
        pp_size=1,
        cp_size=1,
        moe_tp_size=8,
        moe_ep_size=1,
        enable_attention_dp=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _sparse(**overrides):
    fields = dict(
        implementation="msa",
        indexer_kv_dtype="nvfp4",
        fuse_qkv_index_projection=True,
        sparse_topk_blocks=16,
        sparse_init_blocks=0,
        sparse_local_blocks=1,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _refused(deployment, **overrides):
    args = dict(
        compute_capability=(10, 3),
        mapping=_mapping(),
        moe_backend="TRTLLM",
        kv_cache_is_nvfp4=True,
        sparse=_sparse(),
        spec_config=SimpleNamespace(max_draft_len=7),
        speculation_miss=None,
        max_batch_size=1,
    )
    args.update(overrides)
    return deployment.refused(**args)


def test_the_run_deployment_is_admitted(deployment):
    assert _refused(deployment) == []


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(compute_capability=(10, 7)), "not sm103"),
        (dict(compute_capability=(10, 0)), "not sm103"),
        (dict(mapping=_mapping(enable_attention_dp=True)), "8 ranks of tensor-parallel"),
        (dict(mapping=_mapping(moe_tp_size=1, moe_ep_size=8)), "8 ranks of tensor-parallel"),
        (
            dict(mapping=_mapping(world_size=4, tp_size=4, moe_tp_size=4)),
            "8 ranks of tensor-parallel",
        ),
        (
            dict(mapping=_mapping(world_size=16, tp_size=8, pp_size=2)),
            "8 ranks of tensor-parallel",
        ),
        (dict(mapping=_mapping(world_size=16, cp_size=2)), "8 ranks of tensor-parallel"),
        (dict(moe_backend="CUTLASS"), "MoE backend CUTLASS"),
        (dict(moe_backend=None), "MoE backend unset"),
        (dict(kv_cache_is_nvfp4=False), "KV cache other than NVFP4"),
        (dict(sparse=_sparse(implementation="triton")), "implementation other than msa"),
        (dict(sparse=_sparse(indexer_kv_dtype="fp8")), "index-K cache other than NVFP4"),
        (dict(sparse=_sparse(fuse_qkv_index_projection=False)), "fused QKV and index projection"),
        (dict(sparse=_sparse(sparse_init_blocks=1)), "1 / 1, not 16 / 0 / 1"),
        (dict(sparse=None), "implementation other than msa"),
        (dict(spec_config=None), "no speculative decoding"),
        (dict(speculation_miss="speculative decoding EAGLE3, not standalone DSpark"), "EAGLE3"),
        (dict(spec_config=SimpleNamespace(max_draft_len=3)), "max_draft_len 3, not 7"),
        (dict(max_batch_size=2), "max_batch_size 2, not 1..1"),
    ],
)
def test_each_unmet_requirement_is_named(deployment, overrides, reason):
    refused = _refused(deployment, **overrides)
    assert refused, overrides
    assert any(reason in why for why in refused), refused


def test_a_speculation_mismatch_skips_the_draft_length_check(deployment):
    """The family's drafter check names the mismatch; the draft length of another drafter is not reported."""
    refused = _refused(
        deployment,
        spec_config=SimpleNamespace(max_draft_len=3),
        speculation_miss="drafter architecture ['Other'], not DSparkMiniMaxDraftModel",
    )
    assert refused == ["drafter architecture ['Other'], not DSparkMiniMaxDraftModel"]
