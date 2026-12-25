# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical-shape and graph-cache contracts for Qwen request batching."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from transformers import BatchEncoding

from tensorrt_llm._torch.visual_gen.batching import BatchInfo
from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunner, CUDAGraphRunnerConfig
from tensorrt_llm._torch.visual_gen.models.qwen_image import QwenImagePipeline
from tensorrt_llm._torch.visual_gen.models.qwen_image.pipeline_qwen_image import (
    _PROMPT_TEMPLATE_START_IDX,
)
from tensorrt_llm._torch.visual_gen.models.qwen_image.pipeline_qwen_image_edit import (
    QwenImageEditPlusPipeline,
)
from tensorrt_llm._torch.visual_gen.models.qwen_image.request_batch import (
    QwenImageBatchLayout,
    collate_prompt_encodings,
)
from tensorrt_llm._torch.visual_gen.models.qwen_image.transformer_qwen_image import (
    QwenImageTransformer2DModel,
)
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BatchingConfig,
    TeaCacheConfig,
    TorchCompileConfig,
    VisualGenArgs,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("max_sequence_length", [1, 4])
def test_prompt_encoding_preserves_masked_selection_and_truncation(max_sequence_length):
    pipe = QwenImagePipeline.__new__(QwenImagePipeline)
    torch.nn.Module.__init__(pipe)
    pipe.pipeline_config = SimpleNamespace(torch_dtype=torch.float32)
    pipe.tokenizer_max_length = 8
    drop = _PROMPT_TEMPLATE_START_IDX
    seq_len = drop + 4
    # Include both left and right padding, so lengths alone cannot pick the tokens.
    mask = torch.ones(2, seq_len, dtype=torch.long)
    mask[0, :2] = 0
    mask[1, -1] = 0
    tokens = BatchEncoding({"input_ids": torch.zeros_like(mask), "attention_mask": mask})
    hidden = torch.arange(2 * seq_len * 4, dtype=torch.float32).reshape(2, seq_len, 4)
    pipe.tokenizer = Mock(return_value=tokens)
    pipe.text_encoder = Mock(return_value=SimpleNamespace(hidden_states=[hidden]))
    actual, actual_mask = pipe._encode_prompt(["a", "b"], torch.device("cpu"), max_sequence_length)
    expected_parts = [row[row_mask.bool()][drop:] for row, row_mask in zip(hidden, mask)]
    expected = torch.zeros(2, 3, 4)
    expected_mask = torch.zeros(2, 3, dtype=torch.long)
    for i, part in enumerate(expected_parts):
        expected[i, : len(part)] = part
        expected_mask[i, : len(part)] = 1
    torch.testing.assert_close(actual, expected[:, :max_sequence_length])
    if max_sequence_length == 1:
        assert actual_mask is None
    else:
        torch.testing.assert_close(actual_mask, expected_mask)


def test_prompt_encoding_preserves_each_request_padding():
    pipe = QwenImagePipeline.__new__(QwenImagePipeline)
    calls = []

    def encode(prompts, device, max_sequence_length):
        calls.append(prompts)
        length = max(map(len, prompts))
        embeddings = torch.ones(len(prompts), length, 4)
        mask = torch.tensor([[i < len(p) for i in range(length)] for p in prompts])
        return embeddings, None if mask.all() else mask

    pipe._encode_prompt = encode
    embeddings, mask, layout = pipe._encode_prompt_for_requests(
        ["ab", "c", "def"], torch.device("cpu"), 64, BatchInfo((1, 2), (1, 2), (42, 17))
    )
    assert calls == [["ab"], ["c", "def"]]
    assert embeddings.shape == (3, 3, 4)
    assert layout == QwenImageBatchLayout((1, 2), (2, 3), (True, False))
    assert mask.tolist() == [[True, True, False], [True, False, False], [True, True, True]]


def test_collation_preserves_explicit_all_valid_mask():
    a = torch.ones(1, 2, 4)
    _, mask, layout = collate_prompt_encodings(
        [(a, None), (a, torch.ones(1, 2, dtype=torch.bool))], (1, 1)
    )
    assert mask.all()
    assert layout.mask_is_none == (True, False)
    _, mask, _ = collate_prompt_encodings([(a, None), (a, None)], (1, 1))
    assert mask is None


@pytest.mark.parametrize("packed", [False, True])
def test_attention_matches_original_shapes_masks_and_strides(packed):
    torch.manual_seed(0)
    layout = QwenImageBatchLayout((1, 2), (2, 3), (True, False))
    # Three padded text tokens followed by two image tokens.
    q, k, v = torch.randn(3, 5, 24).split(8, dim=-1)
    if not packed:
        q, k, v = [x.contiguous() for x in (q, k, v)]
    mask = torch.tensor([[1, 1, 0, 1, 1], [1, 0, 0, 1, 1], [1, 1, 1, 1, 1]]).bool()
    calls = []

    def attention(q, k, v, *, timestep, token_tags, key_padding_mask=None):
        calls.append((q.shape, q.stride(1), key_padding_mask, timestep, token_tags))
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if key_padding_mask is None else key_padding_mask[:, None]
        )

    timesteps = torch.tensor([7, 8, 9])
    actual = layout.attention(attention, q, k, v, attention_mask=mask, timestep=timesteps)
    first = [torch.cat([x[:1, :2], x[:1, 3:]], dim=1) for x in (q, k, v)]
    expected_first = F.scaled_dot_product_attention(*first)
    expected_second = F.scaled_dot_product_attention(q[1:], k[1:], v[1:], attn_mask=mask[1:, None])
    torch.testing.assert_close(actual[:1, :2], expected_first[:, :2])
    torch.testing.assert_close(actual[:1, 3:], expected_first[:, 2:])
    torch.testing.assert_close(actual[1:], expected_second)
    assert actual[:1, 2].count_nonzero() == 0
    assert [c[0] for c in calls] == [torch.Size((1, 4, 8)), torch.Size((2, 5, 8))]
    assert [c[1] for c in calls] == [24 if packed else 8] * 2
    assert calls[0][2] is None
    assert torch.equal(calls[1][2], mask[1:])
    assert calls[0][3].tolist() == [7]
    assert calls[1][3].tolist() == [8, 9]
    assert [c[4].tolist() for c in calls] == [[1, 1, 0, 0], [1, 1, 1, 0, 0]]
    assert [c[4].dtype for c in calls] == [torch.int32] * 2


def test_sensitive_projections_receive_original_shapes():
    layout = QwenImageBatchLayout((1, 2), (2, 3), (True, True))
    shapes = []

    def projection(value):
        shapes.append(tuple(value.shape))
        assert value.is_contiguous()
        return value + 1

    text = torch.zeros(3, 3, 4)
    result = layout.apply_to_text(projection, text)
    assert shapes == [(1, 2, 4), (2, 3, 4)]
    assert result[0, 2].count_nonzero() == 0
    shapes.clear()
    image = torch.zeros(3, 5, 4)
    assert torch.equal(layout.apply_to_images(projection, image), image + 1)
    assert shapes == [(1, 5, 4), (2, 5, 4)]


def test_graph_keys_distinguish_request_layout_at_same_tensor_shape():
    model = QwenImageTransformer2DModel.__new__(QwenImageTransformer2DModel)
    torch.nn.Module.__init__(model)
    model.model_config = SimpleNamespace(attention=AttentionConfig())
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    model.register_cuda_graph_extra_key_fns(runner)
    assert runner.get_graph_key() == ()
    assert runner._extra_key_capture_limits == {"request_batch": 16}
    layouts = [
        QwenImageBatchLayout((1, 2), (2, 3), (True, True)),
        QwenImageBatchLayout((2, 1), (2, 3), (True, True)),
        QwenImageBatchLayout((1, 2), (3, 2), (True, True)),
        QwenImageBatchLayout((1, 2), (2, 3), (False, True)),
    ]
    assert len({runner.get_graph_key(request_batch=layout) for layout in layouts}) == len(layouts)


def test_request_batch_cannot_bypass_graph_key_with_positional_argument():
    model = QwenImageTransformer2DModel.__new__(QwenImageTransformer2DModel)
    with pytest.raises(TypeError, match="positional"):
        model.forward(*([None] * 8))


@pytest.mark.parametrize(
    "world_size,backend,quant,quant_dict,dynamic,stochastic,expected",
    [
        (1, "VANILLA", None, {}, False, False, True),
        (1, "VANILLA", None, {}, False, True, False),
        (2, "VANILLA", None, {}, False, False, False),
        (1, "FLASH_ATTN", None, {}, False, False, False),
        (1, "VANILLA", "FP8", {}, False, False, False),
        (1, "VANILLA", None, {"transformer": "FP8"}, False, False, False),
        (1, "VANILLA", None, {}, True, False, False),
    ],
)
def test_batching_capability_scope(
    world_size, backend, quant, quant_dict, dynamic, stochastic, expected
):
    pipe = QwenImagePipeline.__new__(QwenImagePipeline)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(stochastic_sampling=stochastic)
    pipe.pipeline_config = SimpleNamespace(
        mapping=SimpleNamespace(world_size=world_size),
        attention=SimpleNamespace(backend=backend),
        quant_config=SimpleNamespace(quant_algo=quant),
        quant_config_dict=quant_dict,
        dynamic_weight_quant=dynamic,
    )
    assert pipe.supports_dynamic_batching is expected
    assert not QwenImageEditPlusPipeline.supports_dynamic_batching


def test_latents_match_original_request_rng_shapes():
    pipe = QwenImagePipeline.__new__(QwenImagePipeline)
    pipe.vae_scale_factor = 8
    kwargs = dict(
        num_channels_latents=16,
        height=64,
        width=64,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    expected = torch.cat(
        [
            pipe._prepare_latents(
                batch_size=count, generator=torch.Generator().manual_seed(seed), **kwargs
            )
            for count, seed in [(2, 42), (1, 17)]
        ]
    )
    actual = pipe._prepare_latents(
        batch_size=3,
        generator=torch.Generator().manual_seed(0),
        batch_info=BatchInfo((1, 2), (2, 1), (42, 17)),
        **kwargs,
    )
    assert torch.equal(actual, expected)


def test_transformer_forward_preserves_txt_in_request_shapes() -> None:
    torch.manual_seed(0)
    model = (
        QwenImageTransformer2DModel(
            model_config=DiffusionModelConfig(device="cpu", attention={"backend": "VANILLA"}),
            patch_size=2,
            in_channels=16,
            out_channels=4,
            num_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=16,
            axes_dims_rope=(4, 6, 6),
        )
        .to_inference_dtype()
        .eval()
    )
    # Replace only the CUDA-only RMSNorm kernel so forward runs on CPU.
    model.txt_norm = torch.nn.RMSNorm(16, eps=1e-6, dtype=torch.bfloat16)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.05)

    txt_in_shapes: list[tuple[int, ...]] = []
    handle = model.txt_in.register_forward_pre_hook(
        lambda _mod, args: txt_in_shapes.append(tuple(args[0].shape))
    )
    try:
        dtype = torch.bfloat16
        img_a = torch.randn(1, 4, 16, dtype=dtype)
        img_b = torch.randn(2, 4, 16, dtype=dtype)
        txt_a = torch.randn(1, 2, 16, dtype=dtype)
        txt_b = torch.randn(2, 3, 16, dtype=dtype)
        t_a = torch.full((1,), 0.5, dtype=dtype)
        t_b = torch.full((2,), 0.5, dtype=dtype)

        with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
            out_a = model(
                hidden_states=img_a,
                encoder_hidden_states=txt_a,
                timestep=t_a,
                img_shapes=[[(1, 2, 2)]],
                return_dict=False,
            )[0]
            assert txt_in_shapes == [(1, 2, 16)]

            txt_in_shapes.clear()
            out_b = model(
                hidden_states=img_b,
                encoder_hidden_states=txt_b,
                timestep=t_b,
                img_shapes=[[(1, 2, 2)]] * 2,
                return_dict=False,
            )[0]
            assert txt_in_shapes == [(2, 3, 16)]

            txt_in_shapes.clear()
            embeds, mask, layout = collate_prompt_encodings([(txt_a, None), (txt_b, None)], (1, 2))
            out_merged = model(
                hidden_states=torch.cat([img_a, img_b]),
                encoder_hidden_states=embeds,
                encoder_hidden_states_mask=mask,
                timestep=torch.cat([t_a, t_b]),
                img_shapes=[[(1, 2, 2)]] * 3,
                return_dict=False,
                request_batch=layout,
            )[0]
            assert txt_in_shapes == [(1, 2, 16), (2, 3, 16)]
            torch.testing.assert_close(out_merged[:1], out_a, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(out_merged[1:], out_b, rtol=1e-2, atol=1e-2)
    finally:
        handle.remove()


@pytest.mark.parametrize(
    ("pipeline_cls", "max_batch_size", "cache", "expect_batch_invariant"),
    [
        pytest.param(QwenImagePipeline, 4, None, True, id="active-batching"),
        pytest.param(QwenImagePipeline, 1, None, False, id="default-max-batch-1"),
        pytest.param(QwenImagePipeline, 4, TeaCacheConfig(), False, id="cached-disables-batching"),
        pytest.param(QwenImageEditPlusPipeline, 4, None, False, id="edit-opts-out"),
    ],
)
def test_qwen_compile_policy_enables_batch_invariance_only_when_batching_active(
    monkeypatch: pytest.MonkeyPatch,
    pipeline_cls: type[QwenImagePipeline],
    max_batch_size: int,
    cache: TeaCacheConfig | None,
    expect_batch_invariant: bool,
) -> None:
    import torch._inductor.compile_fx as compile_fx_mod

    from tensorrt_llm._torch.visual_gen.cache import teacache

    monkeypatch.setattr(teacache, "_EXTRACTORS", dict(teacache._EXTRACTORS))
    pretrained = SimpleNamespace(
        _name_or_path="qwen-image",
        patch_size=2,
        in_channels=16,
        out_channels=4,
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(4, 6, 6),
    )
    pipeline_config = DiffusionPipelineConfig(
        device="cpu",
        batching=BatchingConfig(max_batch_size=max_batch_size),
        cache=cache,
        attention=AttentionConfig(backend="VANILLA"),
        torch_compile=TorchCompileConfig(enable=True, enable_fullgraph=False),
        model_configs={
            "transformer": DiffusionModelConfig(
                device="cpu",
                pretrained_config=pretrained,
                attention=AttentionConfig(backend="VANILLA"),
            ),
        },
    )
    pipeline = pipeline_cls(pipeline_config)
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler()
    assert isinstance(pipeline.transformer, QwenImageTransformer2DModel)
    transformer = pipeline.transformer
    transformer.to_inference_dtype().eval()
    with torch.no_grad():
        for param in transformer.norm_out.parameters():
            param.normal_(std=0.05)

    pipeline.post_load_weights()

    recorded_kwargs: list[dict[str, Any]] = []

    def fake_compile(module: torch.nn.Module, **kwargs: Any) -> torch.nn.Module:
        recorded_kwargs.append(kwargs)
        return module

    with patch("torch.compile", side_effect=fake_compile):
        pipeline.torch_compile()

    assert recorded_kwargs
    for kwargs in recorded_kwargs:
        opts = kwargs.get("options") or {}
        if expect_batch_invariant:
            assert opts.get("batch_invariant") is True
            assert "mode" not in kwargs
        else:
            assert not opts.get("batch_invariant")
            assert not opts.get("deterministic")

    seen_patches: list[dict[str, Any]] = []

    def fake_compile_fx(
        gm: torch.fx.GraphModule,
        example_inputs: list[Any],
        config_patches: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        seen_patches.append(dict(config_patches or {}))
        return gm.forward

    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    cond = torch.randn(2, 32, dtype=torch.bfloat16)
    torch._dynamo.reset()
    try:
        with (
            torch.inference_mode(),
            patch.object(compile_fx_mod, "compile_fx", side_effect=fake_compile_fx),
        ):
            out = pipeline.transformer.norm_out(x, cond)
    finally:
        torch._dynamo.reset()

    assert seen_patches
    if expect_batch_invariant:
        assert all(p.get("batch_invariant") is True for p in seen_patches)
    else:
        assert all(
            not p.get("batch_invariant") and not p.get("deterministic") for p in seen_patches
        )
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_ada_layer_norm_continuous_deepcopy_uses_clone_weights() -> None:
    torch.manual_seed(0)
    model = (
        QwenImageTransformer2DModel(
            model_config=DiffusionModelConfig(device="cpu", attention={"backend": "VANILLA"}),
            patch_size=2,
            in_channels=16,
            out_channels=4,
            num_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=16,
            axes_dims_rope=(4, 6, 6),
        )
        .to_inference_dtype()
        .eval()
    )
    norm = model.norm_out
    with torch.no_grad():
        for param in norm.parameters():
            param.normal_(std=0.05)

    norm.set_batch_invariant_compile(True)
    clone = copy.deepcopy(norm)
    with torch.no_grad():
        assert clone.linear.bias is not None
        clone.linear.bias[32:].add_(5.0)

    x = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    cond = torch.randn(2, 32, dtype=torch.bfloat16)

    with torch.inference_mode():
        with torch.compiler.set_stance("force_eager"):
            eager_src = norm(x, cond)
            eager_clone = clone(x, cond)
        torch.testing.assert_close(eager_clone - eager_src, torch.full_like(eager_src, 5.0))

        torch._dynamo.reset()
        try:
            import torch._inductor.compile_fx as compile_fx_mod

            with patch.object(
                compile_fx_mod, "compile_fx", side_effect=lambda gm, *_a, **_k: gm.forward
            ):
                compiled_src = norm(x, cond)
                compiled_clone = clone(x, cond)
        finally:
            torch._dynamo.reset()
        torch.testing.assert_close(compiled_src, eager_src)
        torch.testing.assert_close(compiled_clone, eager_clone)
        torch.testing.assert_close(compiled_clone - compiled_src, torch.full_like(eager_src, 5.0))


def test_pipeline_config_from_pretrained_propagates_batching_config(tmp_path: Path) -> None:
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImagePipeline", "transformer": ["diffusers", "Qwen"]})
    )
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    (transformer_dir / "config.json").write_text(json.dumps({"num_layers": 1}))

    default_cfg = DiffusionPipelineConfig.from_pretrained(str(tmp_path))
    assert default_cfg.batching.max_batch_size == 1

    args = VisualGenArgs(
        model=str(tmp_path),
        batching_config={"max_batch_size": 4, "max_queue_delay_ms": 25},
    )
    batched_cfg = DiffusionPipelineConfig.from_pretrained(str(tmp_path), args=args)
    assert batched_cfg.batching.max_batch_size == 4
    assert batched_cfg.batching.max_queue_delay_ms == 25
