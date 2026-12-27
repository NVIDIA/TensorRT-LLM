# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deployment the MiniMax-M3.1-Flash sm_103 tp4 ModelCore admits (`deployment.refused`, which the family's
`route` calls): the decode worker on 4 GB300 ranks of tensor-parallel attention and experts, the TRTLLM MoE backend,
an NVFP4 KV cache with an NVFP4 index-K cache and the fused QKV + index projection, the standalone DSpark drafter at 7
draft tokens without a draft-length schedule or acceptance gate, at most two requests on decode CUDA graphs.

CPU only.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4 import (  # noqa: E501
        deployment,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

pytestmark = pytest.mark.cpu_only


def _mapping(**overrides):
    fields = dict(
        world_size=4,
        tp_size=4,
        pp_size=1,
        cp_size=1,
        moe_tp_size=4,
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


def _spec(**overrides):
    fields = dict(
        max_draft_len=7,
        draft_len_schedule=None,
        acceptance_rate_window_size=None,
        acceptance_rate_threshold=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _text_config(index_heads=4, kv_heads=4):
    return SimpleNamespace(
        num_key_value_heads=kv_heads,
        sparse_attention_config={"sparse_num_index_heads": index_heads},
    )


def _refused(**overrides):
    args = dict(
        compute_capability=(10, 3),
        mapping=_mapping(),
        moe_backend="TRTLLM",
        kv_cache_is_nvfp4=True,
        sparse=_sparse(),
        spec_config=_spec(),
        speculation_miss=None,
        max_batch_size=2,
        cuda_graph_config=SimpleNamespace(batch_sizes=[1, 2]),
        text_config=_text_config(),
    )
    args.update(overrides)
    return deployment.refused(**args)


def test_admits_the_decode_worker():
    assert _refused() == []
    assert _refused(max_batch_size=1, cuda_graph_config=SimpleNamespace(batch_sizes=[1])) == []
    # The engine derives the graph batch sizes from max_batch_size when they are not given.
    assert _refused(cuda_graph_config=SimpleNamespace(batch_sizes=None)) == []


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (dict(compute_capability=(10, 7)), "not sm103"),
        (dict(mapping=_mapping(world_size=8, tp_size=8, moe_tp_size=8)), "not 4 ranks"),
        (dict(moe_backend="MEGAMOE_CUTEDSL"), "MoE backend MEGAMOE_CUTEDSL"),
        (dict(text_config=_text_config(index_heads=8)), "index head(s) over"),
        (dict(text_config=SimpleNamespace()), "no index-head or KV-head count"),
        (dict(kv_cache_is_nvfp4=False), "a KV cache other than NVFP4"),
        (dict(sparse=_sparse(implementation="dsa")), "implementation other than msa"),
        (dict(sparse=_sparse(indexer_kv_dtype="fp8")), "index-K cache other than NVFP4"),
        (dict(sparse=_sparse(fuse_qkv_index_projection=False)), "fused QKV and index projection"),
        (dict(sparse=_sparse(sparse_init_blocks=1)), "1 / 1, not 16 / 0 / 1"),
        (dict(max_batch_size=4), "max_batch_size 4"),
        (dict(cuda_graph_config=None), "no decode CUDA graphs"),
        (dict(cuda_graph_config=SimpleNamespace(batch_sizes=[1])), "do not cover"),
        (dict(spec_config=None), "no speculative decoding"),
        (
            dict(speculation_miss="speculative decoding MTP, not standalone DSpark"),
            "not standalone",
        ),
        (dict(spec_config=_spec(max_draft_len=3)), "max_draft_len 3"),
        (dict(spec_config=_spec(draft_len_schedule={1: 7, 2: 3})), "draft length schedule"),
        (
            dict(spec_config=_spec(acceptance_rate_window_size=16, acceptance_rate_threshold=0.5)),
            "acceptance-rate gate",
        ),
    ],
)
def test_declines_with_the_unmet_requirement(overrides, reason):
    refused = _refused(**overrides)
    assert refused, overrides
    assert any(reason in why for why in refused), refused


def test_a_drafter_mismatch_is_the_only_speculation_reason():
    # The family's drafter check already explains a foreign drafter; the draft-length checks would only repeat it.
    refused = _refused(speculation_miss="drafter architecture ['X'], not DSparkMiniMaxDraftModel")
    assert refused == ["drafter architecture ['X'], not DSparkMiniMaxDraftModel"]
