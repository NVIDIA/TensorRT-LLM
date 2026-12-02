# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Declarations and grouped vision encoding shared by both Qwen3.8-Flash-Next targets."""

from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.helpers import check_breakable_prefill_startup, make_breakable_prefill_runner
from _torch.pyexecutor.executor_test_utils import make_partial_executor

from tensorrt_llm._torch.configs import Qwen4ExpVisionConfig
from tensorrt_llm._torch.modeling_v2.multimodal import MultimodalModelForCausalLM
from tensorrt_llm._torch.models.modeling_multimodal_mixin import EncoderGroup
from tensorrt_llm._torch.pyexecutor.engine.multimodal import mm_item_scheduling_enabled
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks, runtime_hooks_of
from tensorrt_llm._utils import get_sm_version

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="The Qwen4-Exp vision component requires a supported Blackwell GPU.",
)


# Qwen3.8-Flash-Next's vision config, one block deep.
_VISION = dict(
    deepstack_visual_indexes=[],
    depth=1,
    dtype="bfloat16",
    hidden_act="gelu_pytorch_tanh",
    hidden_size=1152,
    in_channels=3,
    intermediate_size=4304,
    num_heads=16,
    num_position_embeddings=2304,
    out_hidden_size=2560,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
)


def one_block_tower(vision: ModuleType) -> torch.nn.Module:
    vcfg = Qwen4ExpVisionConfig(**_VISION)
    with torch.device("cuda"):
        tower = vision.VisionTower(vcfg, torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(7)
    for param in tower.w.values():
        param.data.copy_(torch.randn(param.shape, generator=gen, device="cuda") * 0.02)
    tower._w = vision._vision_views(tower.w, tower.depth)
    return tower


def check_declarations(
    model: type[MultimodalModelForCausalLM], llm: type, body: type, tower: type
) -> None:
    assert issubclass(model, MultimodalModelForCausalLM)
    assert model.llm_class is llm
    spec = model.mm_encoder_specs["vision"]
    assert spec.cls is tower
    assert spec.weight_prefix == "model.visual." and spec.modalities == ("image", "video")
    assert model.supports_encoder_cache
    assert not model.supports_mm_encoder_item_scheduling
    assert model.supports_vision_gpu_normalize
    assert model.supported_encoder_attention_backends == {"vision": frozenset()}

    shell = model.__new__(model)
    torch.nn.Module.__init__(shell)
    decoder = llm.__new__(llm)
    torch.nn.Module.__init__(decoder)
    decoder.runtime_hooks = RuntimeHooks(loop_on_execution_stream=True)
    shell.llm = decoder
    shell.llm.model = body.__new__(body)
    torch.nn.Module.__init__(shell.llm.model)
    shell.llm.model.embed_tokens = torch.nn.Embedding.from_pretrained(torch.arange(4.0)[:, None])
    shell.llm.lm_head = shell.llm.model.embed_tokens
    with torch.device("meta"):
        shell.mm_encoders = torch.nn.ModuleDict(
            {"vision": tower(Qwen4ExpVisionConfig(**_VISION), torch.bfloat16)}
        )
    shell.model_config = SimpleNamespace(
        disable_mm_encoder=False, has_local_mm_encoder=True, extra_attrs={}
    )
    check_breakable_prefill_startup(shell)
    with patch.object(torch.cuda, "Stream"):
        runner = make_breakable_prefill_runner(shell, 4)
    assert runner.stages_inputs and runner.layer_model is shell.llm.model
    ids = torch.arange(4)
    fused = torch.full((4, 1), -1.0)
    text = runner._prepare_body_inputs((), {"attn_metadata": None, "input_ids": ids})
    media = runner._prepare_body_inputs((), {"attn_metadata": None, "inputs_embeds": fused})
    assert text["input_ids"] is media["input_ids"] is None
    assert torch.equal(text["inputs_embeds"], ids.float()[:, None])
    assert media["inputs_embeds"] is fused
    hooks = runtime_hooks_of(shell)
    assert hooks is decoder.runtime_hooks
    args = SimpleNamespace(disable_mm_encoder=False, pipeline_parallel_size=1)
    executor = make_partial_executor(
        model_engine=SimpleNamespace(model=shell),
        _execution_stream_loop_armed=hooks.loop_on_execution_stream,
        _mm_encoder_item_scheduling_enabled=mm_item_scheduling_enabled(args, shell),
        drafter=None,
        guided_decoder=None,
        kv_connector_manager=None,
    )
    with patch.object(torch.cuda, "stream") as stream, executor._overlap_loop_stream_scope():
        assert executor._loop_on_execution_stream
    stream.assert_called_once_with(executor.execution_stream)

    request = LlmRequest(
        request_id=1,
        max_new_tokens=1,
        input_tokens=[0],
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.py_multimodal_data = {"audio": {"input_audio_features": torch.zeros(1)}}
    with pytest.raises(ValueError, match=r"No local multimodal encoder supports \['audio'\]"):
        executor._validate_request(request)


def decoder_prompt_embeddings(cls, tower, params, num_mm_tokens, hidden_size):
    """Run the composite and decoder shell with two text tokens around the media placeholders."""
    shell = cls.__new__(cls)
    torch.nn.Module.__init__(shell)
    shell.mm_encoders = torch.nn.ModuleDict({"vision": tower})
    shell.mm_encoder_groups = (EncoderGroup(("image", "video"), tower, tower.build_batched_input),)
    llm = cls.llm_class.__new__(cls.llm_class)
    torch.nn.Module.__init__(llm)
    shell.llm = llm
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp._vision import QwenTokenEmbedding

    # The weight loader materializes the embedding after the core is built on meta.
    sample = next(tower.parameters(), torch.empty(0))
    table = sample.new_full((2, hidden_size), -1)
    table[1].fill_(-2)
    weights = torch.nn.ParameterDict({"embed": torch.empty_like(table, device="meta")})
    llm.model = Mock(embed_tokens=QwenTokenEmbedding(weights))
    weights["embed"] = table
    llm._mm_token_ids_cache = torch.tensor([1], device=sample.device)
    num_tokens = num_mm_tokens + 2
    ids = torch.zeros(num_tokens + 2, dtype=torch.int32, device=sample.device)
    ids[1 : 1 + num_mm_tokens] = 1
    positions = torch.arange(len(ids), device=ids.device)
    metadata = SimpleNamespace(
        num_contexts=1, num_generations=0, num_tokens=num_tokens, padded_num_tokens=len(ids)
    )
    spec = SimpleNamespace(gather_ids=positions[:1])
    resource_manager = object()
    llm.one_rank = True
    llm.model.split_spec_output.return_value = (table, table.new_empty((len(ids), 1)))
    llm.logits_processor = Mock()
    llm.lm_head = torch.nn.Identity()
    llm.draft_model = SimpleNamespace(mtp_layers=[SimpleNamespace()])
    llm.spec_worker = Mock(key_exchange=None)
    shell(
        metadata,
        ids,
        position_ids=positions,
        spec_metadata=spec,
        resource_manager=resource_manager,
        mrope_delta_write_seq_slots=positions[:1],
        mrope_delta_read_seq_slots=positions[1:2],
        multimodal_params=[params],
        text_token_indices=positions[ids == 0],
        mm_token_indices=positions[ids == 1],
    )
    assert llm.model.begin_step.call_args.args[1] is ids
    draft = llm.spec_worker.call_args.kwargs
    assert draft["resource_manager"] is resource_manager and draft["spec_metadata"] is spec
    torch.testing.assert_close(draft["input_ids"], ids[:num_tokens], rtol=0, atol=0)
    body = llm.model.call_args.kwargs
    assert set(body) == {
        "attn_metadata",
        "input_ids",
        "position_ids",
        "inputs_embeds",
        "lora_params",
        "spec_metadata",
    }
    assert body["spec_metadata"] is spec
    if num_mm_tokens == 0:
        assert body["input_ids"] is ids and body["inputs_embeds"] is None
        return None
    assert body["input_ids"] is None
    fused = body["inputs_embeds"]
    assert torch.all(fused[ids == 0] == -1)
    return fused[1 : 1 + num_mm_tokens]


@torch.inference_mode()
def check_grouped_tower(vision: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    tower = one_block_tower(vision)
    # The final video frame shares a call with the next image.
    monkeypatch.setattr(vision, "VISION_CALL_MAX_PATCHES", 96)
    grid = [(4, 4, 8), (1, 8, 8), (1, 12, 8)]
    rng = torch.Generator(device="cuda").manual_seed(17)
    pixels = [
        torch.randn(t * h * w, tower.pixel_width, dtype=tower.dtype, device="cuda", generator=rng)
        for t, h, w in grid
    ]
    independent = torch.cat(
        [tower(item, torch.tensor([shape])) for item, shape in zip(pixels, grid, strict=True)]
    )
    with (
        patch.object(vision, "thop_attention", wraps=vision.thop_attention) as attention,
        patch.object(vision, "cublas_mm", wraps=vision.cublas_mm) as projection,
    ):
        grouped = tower(torch.cat(pixels), torch.tensor(grid))
    # Three physical calls: the video's first three frames, its last frame plus the image,
    # and the final image. Each call uses one attention per block and two merger projections.
    assert attention.call_count == 3 * tower.depth, attention.call_count
    assert projection.call_count == 3 * (4 * tower.depth + 2), projection.call_count
    num_tokens = sum(t * h * w for t, h, w in grid) // _VISION["spatial_merge_size"] ** 2
    assert grouped.shape == independent.shape == (num_tokens, _VISION["out_hidden_size"])
    assert torch.isfinite(independent).all()
    # Changing the BF16 GEMM batch shape can change accumulation order.
    torch.testing.assert_close(grouped, independent, rtol=0.016, atol=0.001)
