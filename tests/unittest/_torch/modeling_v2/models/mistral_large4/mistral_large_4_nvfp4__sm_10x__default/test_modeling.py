# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for ML4 configuration, text admission, step selection and expert routing."""

from contextlib import nullcontext
from inspect import signature
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default import (
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modules.context_logits import ContextLogitsWorkspace, context_logits_scope
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._torch.pyexecutor.context_logits_plan import ContextLogitsPlan
from tensorrt_llm._torch.pyexecutor.llm_request import PyResult

from ._tiny import LAYERS, LAYOUTS, tiny_model

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_and_dummy_weights(layout):
    shell = tiny_model(layout, rank=1)
    core = shell.model
    assert shell.runtime_hooks.kv_cache_manager_cls is MistralLarge4CacheManager
    assert shell.spec_worker is None and shell.draft_model is None
    assert shell.multimodal_token_ids is None
    assert shell.set_guided_decoder(None) is False
    is_dp = layout in ("dep4", "dep4_lm_head_tp")
    assert core.enable_attention_dp is is_dp
    assert core.heads == (8 if is_dp else 2)

    # initialize_dummy_state fills int32 packed scales with UE8M0 1.0 (0x7F7F7F7F).
    core.initialize_dummy_state(-1.0, 1.0, 0)
    int32_params = [p for p in core.w.values() if p.dtype == torch.int32]
    assert int32_params
    assert all(bool((p.data == 0x7F7F7F7F).all()) for p in int32_params)

    # Layer views match per-rank heads and MoE shapes.
    views = M._layer_views(core)
    assert len(views) == LAYERS
    assert views[0].moe is None and views[1].moe is not None
    assert views[7].owner is False and views[7].kv_source == 3
    assert views[0].k_b.shape == (core.heads, 64, 128)
    assert views[3].k_b.shape == (core.heads, 128, 128)
    assert views[0].v_b_t.shape == (core.heads, 128, 128)


def test_validate_request_refuses_media_and_admits_text():
    shell = tiny_model("tep4")
    # Text-only requests (None, empty dict, or empty nested dict) pass admission.
    for data in (None, {}, {"image": None}, {"image": {}}, {"mrope_config": {"a": 1}}):
        shell.validate_request(SimpleNamespace(py_multimodal_data=data))
    # Image / video / multimodal embeddings fail admission with ValueError.
    for media in (
        {"image": {"pixel_values": torch.zeros(1)}},
        {"image": {"image_sizes": [[56, 84]]}},
        {"video": {"pixel_values_videos": torch.zeros(1)}},
        {"multimodal_embedding": torch.zeros(1, 8)},
    ):
        with pytest.raises(ValueError, match="serves text only"):
            shell.validate_request(SimpleNamespace(py_multimodal_data=media))


def test_forward_refuses_multimodal_params_and_speculation():
    shell = tiny_model("tep4")
    with pytest.raises(ValueError, match="speculative decoding"):
        shell.forward(None, spec_metadata=object())
    with pytest.raises(ValueError, match="serves text only"):
        shell.forward(
            None,
            multimodal_params=[
                SimpleNamespace(multimodal_data={"image": {"pixel_values": torch.zeros(1)}})
            ],
        )
    with pytest.raises(ValueError, match="speculative decoding"):
        tiny_model("tep4", spec_config=SimpleNamespace(max_draft_len=3))


def test_derive_first_step_rejects_wrong_cache_manager():
    core = tiny_model("tep4").model
    core._rope = SimpleNamespace(rows=256)
    bad_mgr = SimpleNamespace(latent_layout="fp8", kv_source_layers=core.kv_source)
    md = SimpleNamespace(kv_cache_manager=bad_mgr, max_seq_len=256)
    with pytest.raises(RuntimeError, match="fp8_ds_mla"):
        core._derive_first_step(md)

    bad_src_mgr = SimpleNamespace(latent_layout="fp8_ds_mla", kv_source_layers=list(range(LAYERS)))
    with pytest.raises(RuntimeError, match="kv_source_layers"):
        core._derive_first_step(SimpleNamespace(kv_cache_manager=bad_src_mgr, max_seq_len=256))


def test_step_selection_and_logit_softcap(monkeypatch):
    """A mixed batch takes the context path. Both steps return soft-capped logits."""
    shell = tiny_model("tep4")
    core = shell.model
    monkeypatch.setattr(core, "_derive_first_step", lambda md: None)
    core._prefill = SimpleNamespace(forward=lambda *args, **kw: torch.tensor([[60.0]]))
    core._decode = SimpleNamespace(forward=lambda *args, **kw: torch.tensor([[-60.0]]))
    monkeypatch.setattr(shell.logits_processor, "forward", lambda hidden, *args, **kw: hidden)
    for contexts, value in ((0, -60.0), (1, 60.0), (2, 60.0)):
        md = SimpleNamespace(num_contexts=contexts, num_seqs=2)
        logits = shell.forward(md, input_ids=torch.arange(2, dtype=torch.int32))
        torch.testing.assert_close(logits, M.tanh_softcap.reference(torch.tensor([[value]]), 30.0))


@torch.inference_mode()
def test_context_logits_and_prompt_logprobs_with_active_plan(monkeypatch):
    """Context storage and sampling must see the same soft-cap as the full-row path."""
    shell = tiny_model("tp4_moetp2_ep2")
    hidden = torch.tensor([[60.0, 15.0, -30.0], [-60.0, 45.0, 0.0], [0.0, -15.0, 60.0]])
    monkeypatch.setattr(shell.model, "forward", lambda **kwargs: hidden)
    # Use an unsharded CPU head to exercise both projections without a TP collective.
    head = shell.lm_head = LMHead(3, 3, dtype=torch.float32)
    head.weight.copy_(torch.eye(3))
    head.context_logits_workspace = ContextLogitsWorkspace(head)
    full = shell.forward(None, return_context_logits=True)
    torch.testing.assert_close(full, M.tanh_softcap.reference(hidden, 30.0))

    tokens = [0, 1, 2]
    result = PyResult(prompt_len=len(tokens), max_new_tokens=1, return_context_logits=True)
    result.prepare_context_logits(head.num_embeddings, hidden.device)
    request = SimpleNamespace(
        py_result=result,
        py_return_context_logits=True,
        py_context_logits_explicit=True,
        py_prompt_logprobs=0,
        py_prompt_logprobs_simple_format=False,
        py_prompt_len=len(tokens),
        get_tokens=lambda beam: tokens,
        prepopulated_prompt_len=0,
        context_current_position=0,
        context_chunk_size=len(tokens),
        is_last_context_chunk=True,
    )
    plan = ContextLogitsPlan(SimpleNamespace(context_requests=[request]))
    with context_logits_scope(plan):
        logits = shell.forward(None, return_context_logits=True)
    sampling = logits if plan.handled else plan.store_full_logits(logits)

    torch.testing.assert_close(result.context_logits, full)
    torch.testing.assert_close(sampling, full[-1:])
    logprobs = full.log_softmax(dim=-1)
    assert result.context_prompt_logprob_rows is not None
    scores = torch.cat(result.context_prompt_logprob_rows)[:, 0].float()
    torch.testing.assert_close(scores, logprobs[torch.arange(len(tokens) - 1), tokens[1:]])
    torch.testing.assert_close(result.context_prompt_last_logprobs, logprobs[-1:])


@pytest.mark.parametrize(
    "layout,width,offset,experts",
    [
        ("tp4", 128, 0, 8),
        ("tep4", 512, 2, 2),
        ("tp4_moetp2_ep2", 256, 4, 4),
        ("dep4", 512, 2, 2),
        ("dep4_lm_head_tp", 512, 2, 2),
    ],
)
def test_routed_and_shared_experts(monkeypatch, layout, width, offset, experts):
    """Check rank 1's expert slice, DP padding mask and returned rows with CPU stand-ins."""
    core = tiny_model(layout, rank=1).model
    target = M.PrefillTarget(core)
    layer = target._layers[1]
    rows = torch.arange(1, 4, dtype=torch.bfloat16)[:, None].expand(3, core.hidden).contiguous()
    monkeypatch.setattr(target, "_dense_mlp", lambda x, layer: x * 2)
    monkeypatch.setattr(M, "cublas_mm", lambda x, *args: x[:, : core.num_experts].float())
    monkeypatch.setattr(M, "fp4_quantize", lambda x, *args: (x, torch.empty(0, dtype=torch.uint8)))

    def route(logits, topk, dtype):
        shape = (len(logits), topk)
        return torch.full(shape, offset, dtype=torch.int32), torch.full(
            shape, 1 / topk, dtype=dtype
        )

    runner = signature(M.fp4_block_scale_moe_runner)

    def experts_on_rank(*args, **kwargs):
        call = runner.bind(*args, **kwargs).arguments
        x, topk_ids = call["hidden_states"], call["topk_ids"]
        assert call["intermediate_size"] == width
        assert call["local_expert_offset"] == offset
        assert call["local_num_experts"] == experts
        # Only padding is zero. Every slot there must be masked, all live slots preserved.
        expected = torch.where(x[:, :1] == 0, -1, offset).expand_as(topk_ids)
        assert torch.equal(topk_ids, expected)
        return [x * 3]

    monkeypatch.setattr(M, "renorm_moe_routing_op", route)
    monkeypatch.setattr(M, "fp4_block_scale_moe_runner", experts_on_rank)
    if not core.enable_attention_dp:
        torch.testing.assert_close(target._mlp_tp(rows, layer), rows * 5)
        return

    stream = SimpleNamespace(wait_stream=lambda other: None)
    core._side_stream = stream
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(M, "reducescatter", lambda x, *args: x.chunk(4)[1])

    for counts, chunk in (([3, 3, 3, 3], 12), ([5, 3, 2, 4], 7)):
        # Distinct rank inputs, including a chunk boundary inside our rank's padded block.
        padded = max(counts)
        gathered = torch.zeros(4, padded, core.hidden, dtype=rows.dtype)
        for rank, count in enumerate(counts):
            gathered[rank, :count] = rank + 1
        gathered[1, : len(rows)] = rows

        def gather(x, *args, gathered=gathered):
            torch.testing.assert_close(x, gathered[1])
            return gathered.flatten(0, 1)

        monkeypatch.setattr(M, "allgather", gather)
        core.expert_call_tokens = chunk
        mask = M._padding_rows(counts, padded, rows.device)
        result = target._moe_dp(rows, layer, padded, mask)
        torch.testing.assert_close(result, rows * 5)
