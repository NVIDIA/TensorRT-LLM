# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import weakref
from unittest import mock

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch import model_config as model_config_lib
from tensorrt_llm._torch.models import modeling_radio
from tensorrt_llm._torch.models.modeling_multimodal_encoder import MultimodalEncoderMixin
from tensorrt_llm._torch.models.modeling_radio import RADIOVisionModel, VisionTransformer
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import enable_breakable_cuda_graph
from tensorrt_llm._torch.pyexecutor.model_loader import initialize_dummy_weights
from tensorrt_llm._torch.utils import is_torch_compiling, model_extra_attrs, torch_compiling
from tensorrt_llm.llmapi.llm_args import MultimodalEncoderCudaGraphConfig
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

_TINY_VIT = modeling_radio.VITTIMMConfig(
    embed_dim=64,
    depth=2,
    num_attention_heads=2,
    intermediate_size=128,
    img_size=32,
)

# Mirror the engine's ``encoder_max_num_tokens`` runtime budget. The encoder
# ``AttentionMetadata`` is sized once at load to this maximum; each forward
# re-preps it with the real per-image sequence lengths.
_ENCODER_TEST_MAX_NUM_TOKENS = 8192


def _setup_encoder_attn_metadata(model: torch.nn.Module) -> None:
    """Build the encoder attention metadata the way the engine does after load.

    The engine walks `model.modules()` for `MultimodalEncoderMixin` instances (the mixin lives on
    the inner `VisionTransformer`, not the `RADIOVisionModel` wrapper); standalone tests must
    mirror that themselves.
    """
    for module in model.modules():
        if isinstance(module, MultimodalEncoderMixin):
            module.setup_attn_metadata(max_num_tokens=_ENCODER_TEST_MAX_NUM_TOKENS)


def _make_vision_config():
    """Minimal PretrainedConfig mimicking Nemotron-Nano-V3's `vision_config`.

    Patterned on the `vision_config` block of config.json shipped with newer nemotron nano
    multimodal models; fields pared down to what RADIOVisionModel reads.
    """
    config = PretrainedConfig()
    config.patch_size = 16
    config.adaptor_names = None
    config.feature_normalizer_config = None
    config.inter_feature_normalizer_config = None
    config.max_resolution = 64
    config.vitdet_window_size = None
    config.preferred_resolution = (32, 32)
    config.video_temporal_patch_size = 1
    config.separate_video_embedder = True
    config.torch_dtype = torch.bfloat16
    config.args = {
        "model": "vit_tiny_test",
        "in_chans": None,
        "input_size": None,
        "drop": 0.0,
        "cpe_max_size": 64,
        "cls_token_per_teacher": False,
        "teachers": [{"name": "dummy"}],
        "register_multiple": None,
        "cpe_num_registers": None,
    }
    return config


@pytest.fixture
def tiny_vit_config():
    with mock.patch.dict(
        modeling_radio.VIT_TIMM_CONFIG_BY_NAME,
        {"vit_tiny_test": _TINY_VIT},
    ):
        yield


def _make_fp8_model_config():
    vision_config = _make_vision_config()
    quant_config = QuantConfig(
        quant_algo=QuantAlgo.FP8,
        kv_cache_quant_algo=QuantAlgo.FP8,
    )
    return model_config_lib.ModelConfig(
        pretrained_config=vision_config,
        quant_config=quant_config,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_radio_fp8_parent_kv_cache_does_not_leak_into_vit(tiny_vit_config):
    """When the parent LLM uses FP8 KV cache, the RADIO vision encoder must not inherit it.

    A ViT has no KV cache (kv_cache_manager=None). If `kv_cache_quant_algo=FP8` leaks into the
    vision tower, FlashInfer raises at forward time about it not being supported.
    """
    vision_model = RADIOVisionModel(_make_fp8_model_config(), disable_quantization=True)
    _setup_encoder_attn_metadata(vision_model)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    vision_model = vision_model.to(device).to(dtype)

    # 32x32 image: multiple of `patch_size=16`, so `min_resolution_step` is satisfied.
    pixel_values = torch.randn(1, 3, 32, 32, device=device, dtype=dtype)

    with torch.inference_mode():
        features = vision_model.forward(pixel_values)

    assert features.shape[0] == 1
    assert features.shape[-1] == _TINY_VIT.embed_dim


def _make_bf16_model_config():
    """Plain bf16 ModelConfig — keeps the runner's metadata factory simple."""
    return model_config_lib.ModelConfig(
        pretrained_config=_make_vision_config(),
        quant_config=QuantConfig(),
    )


def _init_finite_weights(model: torch.nn.Module) -> None:
    """Re-initialize all parameters so the toy ViT produces finite outputs.

    The tiny config in this file uses random PyTorch init which routinely produces NaN/inf through
    the attention kernel on bf16. A small-std normal init + zero bias makes the eager forward
    numerically stable so the graph-vs-eager comparison below can do a bit-exact check.
    """
    with torch.no_grad():
        for param in model.parameters():
            if param.dim() >= 2:
                torch.nn.init.normal_(param, std=0.02)
            else:
                param.zero_()


def test_radio_run_blocks_lowers_torch_compiling_for_eager_fallback():
    """A graph miss must keep RADIO attention off the compiled LM path."""
    x = torch.zeros(1, 4)
    attn_metadata = mock.Mock()
    attn_metadata.seq_lens.tolist.return_value = [1]

    observed = []
    vision_tower = mock.Mock()
    vision_tower._blocks_graph_runner.maybe_run.side_effect = lambda **_: observed.append(
        is_torch_compiling()
    )
    vision_tower._run_blocks_eager.side_effect = (
        lambda x, _: observed.append(is_torch_compiling()) or x
    )

    with torch_compiling(True):
        output = VisionTransformer._run_blocks(vision_tower, x, attn_metadata)
        assert is_torch_compiling(), "RADIO must restore the engine's compile flag"

    assert output is x
    assert observed == [False, False]
    assert not is_torch_compiling()


def test_clear_blocks_cuda_graph_releases_only_at_explicit_boundary():
    runner = mock.Mock()
    tower = mock.Mock(_blocks_graph_runner=runner)

    VisionTransformer.clear_blocks_cuda_graph(tower)
    VisionTransformer.clear_blocks_cuda_graph(tower)

    runner.clear.assert_called_once_with(release_nccl_window_owners=True)
    assert tower._blocks_graph_runner is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("automatic", [False, True], ids=["explicit", "automatic"])
def test_radio_blocks_cuda_graph_matches_eager(tiny_vit_config, automatic):
    """Block-loop CUDA graph wiring must produce the same output as eager.

    Runs the tiny ViT once in eager mode to capture a reference, then enables the encoder graph
    runner and re-runs the same input. The post-merger output must match bit-exactly: capture /
    replay just records the same kernel launches the eager path runs.
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16

    torch.manual_seed(0)
    pixel_values = torch.randn(1, 3, 32, 32, device=device, dtype=dtype)

    model = (
        RADIOVisionModel(
            _make_bf16_model_config(),
            disable_quantization=True,
            encoder_cuda_graph_config=(
                MultimodalEncoderCudaGraphConfig(max_batch_size=2, max_num_tokens=16)
                if automatic
                else MultimodalEncoderCudaGraphConfig(
                    buckets=[(16, 1)],
                    enable_padding=True,
                    warmup_steps=2,
                )
            ),
        )
        .to(device)
        .to(dtype)
    )
    model.eval()
    _init_finite_weights(model)
    assert model.model_config.attn_backend == "FLASHINFER"
    if automatic:
        from tensorrt_llm._torch.pyexecutor.engine.multimodal import setup_mm_encoder_attn_metadata

        setup_mm_encoder_attn_metadata(model, object(), 16, None)

    with torch.no_grad():
        eager_out = model.forward(pixel_values).clone()
    assert not eager_out.isnan().any(), "eager fixture produced NaN; tighten init"

    # Bucket sized comfortably above the toy seq_lengths so dummy-context padding is exercised: a
    # 32x32 image with patch_size=16 yields four patches plus the CLS token, so 16 tokens leaves
    # ample room.
    model.enable_blocks_cuda_graph(device=device)
    vision_tower = model.radio_model.model
    runner = vision_tower._blocks_graph_runner
    assert runner is not None
    assert runner._captured

    with (
        mock.patch.object(runner, "maybe_run", wraps=runner.maybe_run) as maybe_run,
        mock.patch.object(
            vision_tower,
            "_run_blocks_eager",
            side_effect=AssertionError("CUDA graph replay fell back to the eager block loop."),
        ),
        torch.no_grad(),
    ):
        graph_out = model.forward(pixel_values)

    maybe_run.assert_called_once()

    torch.testing.assert_close(graph_out, eager_out, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_radio_blocks_cuda_graph_falls_back_when_no_bucket(tiny_vit_config):
    """A configured-but-unmatched request must take the eager fallback path.

    When no bucket has enough capacity, `maybe_run` returns `None` and
    the existing eager block loop runs against `self.attn_metadata`.
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16
    pixel_values = torch.randn(1, 3, 32, 32, device=device, dtype=dtype)

    model = (
        RADIOVisionModel(
            _make_bf16_model_config(),
            disable_quantization=True,
            encoder_cuda_graph_config=MultimodalEncoderCudaGraphConfig(
                buckets=[(1, 1)],
                enable_padding=False,
            ),
        )
        .to(device)
        .to(dtype)
    )
    model.eval()

    # Bucket too small for even a single real token — every request falls back.
    model.enable_blocks_cuda_graph(device=device)
    with torch.no_grad():
        features = model.forward(pixel_values)

    assert features.shape[0] == 1
    assert features.shape[-1] == _TINY_VIT.embed_dim
    # The runner is installed and the configured bucket is captured at
    # startup, but the request shape did not match any bucket, so the
    # no-bucket-match fallback warning fired.
    runner = model.radio_model.model._blocks_graph_runner
    assert runner is not None
    assert runner._warned_no_bucket_match


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_radio_blocks_cuda_graph_matches_eager_multi_context(tiny_vit_config):
    """Dynamic-resolution inputs must replay through the graph runner with multiple contexts."""
    device = torch.device("cuda")
    dtype = torch.bfloat16

    image_sizes = [(32, 32), (16, 16)]
    patch_dim = 3 * 16 * 16
    total_patches = sum(modeling_radio.calc_seq_len(size, patch_size=16) for size in image_sizes)

    torch.manual_seed(0)
    pixel_values = torch.randn(1, total_patches, patch_dim, device=device, dtype=dtype)

    model = (
        RADIOVisionModel(
            _make_bf16_model_config(),
            disable_quantization=True,
            encoder_cuda_graph_config=MultimodalEncoderCudaGraphConfig(
                buckets=[(16, 2)],
                enable_padding=True,
                warmup_steps=2,
            ),
        )
        .to(device)
        .to(dtype)
    )
    model.eval()
    _init_finite_weights(model)

    with torch.no_grad():
        eager_out = model.forward(pixel_values, image_sizes=image_sizes).clone()
    assert not eager_out.isnan().any(), "eager fixture produced NaN; tighten init"

    model.enable_blocks_cuda_graph(device=device)
    vision_tower = model.radio_model.model
    runner = vision_tower._blocks_graph_runner
    assert runner is not None
    assert runner._captured

    with (
        mock.patch.object(runner, "maybe_run", wraps=runner.maybe_run) as maybe_run,
        mock.patch.object(
            vision_tower,
            "_run_blocks_eager",
            side_effect=AssertionError("CUDA graph replay fell back to the eager block loop."),
        ),
        torch.no_grad(),
    ):
        graph_out = model.forward(pixel_values, image_sizes=image_sizes)

    maybe_run.assert_called_once()

    torch.testing.assert_close(graph_out, eager_out, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_apply_pos_enc_dynamic_concatenates_per_image_encodings():
    """Verify apply_pos_enc_dynamic uses a single torch.cat, deduplicates get_pos_enc by size,
    preserves trailing rows, and handles empty image_sizes on CPU."""
    patch_gen = modeling_radio.ViTPatchGenerator(
        patch_size=16, embed_dim=64, input_dims=32, max_input_dims=64
    )
    image_sizes = [(32, 32), (16, 16), (32, 32)]
    seq_len = sum(modeling_radio.calc_seq_lens(image_sizes, 16))
    patches = torch.randn(1, seq_len, 64)
    with (
        torch.no_grad(),
        mock.patch.object(torch, "cat", wraps=torch.cat) as cat_spy,
        mock.patch.object(patch_gen, "get_pos_enc", wraps=patch_gen.get_pos_enc) as pos_spy,
    ):
        out_patches, full_pos = patch_gen.apply_pos_enc_dynamic(patches, image_sizes)
    assert cat_spy.call_count == 1
    assert pos_spy.call_count == 2  # (32, 32) computed once despite appearing twice
    assert full_pos is not None
    expected_pos = torch.cat([patch_gen.get_pos_enc(input_size=s) for s in image_sizes], dim=1)
    torch.testing.assert_close(full_pos, expected_pos, rtol=0, atol=0)
    torch.testing.assert_close(out_patches, patches + expected_pos, rtol=0, atol=0)

    # Trailing-patch fallback (patches.shape[1] > pos_len): only the prefix rows
    # receive positional encodings, trailing rows stay untouched, and two
    # torch.cat calls occur (one for full_pos_enc, one for the padded output).
    trailing = torch.randn(1, 2, 64)
    padded_patches = torch.cat([patches, trailing], dim=1)
    with torch.no_grad(), mock.patch.object(torch, "cat", wraps=torch.cat) as pad_cat_spy:
        pad_out, pad_full_pos = patch_gen.apply_pos_enc_dynamic(padded_patches, image_sizes)
    assert pad_cat_spy.call_count == 2
    assert pad_full_pos is not None
    assert pad_full_pos.shape[1] == seq_len
    torch.testing.assert_close(pad_full_pos, expected_pos, rtol=0, atol=0)
    torch.testing.assert_close(pad_out[:, :seq_len, :], patches + expected_pos, rtol=0, atol=0)
    torch.testing.assert_close(pad_out[:, seq_len:, :], trailing, rtol=0, atol=0)

    # Empty image_sizes should return patches untouched without allocating.
    empty_out, empty_pos = patch_gen.apply_pos_enc_dynamic(patches, [])
    assert empty_out is patches
    assert empty_pos is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("vision_attn_backend", ["FLASHINFER", "TRTLLM"])
def test_radio_forward_under_breakable_cuda_graph_uses_tower_metadata(
    tiny_vit_config, vision_attn_backend
):
    """An inline RADIO tower under the breakable graph flag keeps its own metadata.

    The decoder's forward installs its metadata for registered attention layers;
    RADIO attention must not pick it up.
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16

    torch.manual_seed(0)
    pixel_values = torch.randn(1, 3, 32, 32, device=device, dtype=dtype)

    def build():
        model = RADIOVisionModel(
            _make_bf16_model_config(),
            disable_quantization=True,
            vision_attn_backend=vision_attn_backend,
        )
        return model.to(device).to(dtype).eval()

    model = build()
    # Its attention layers left the attention layer map.
    assert not model.model_config.extra_attrs.get("attn_layers")
    _init_finite_weights(model)
    # Stand-in for the decoder's metadata: same backend, different length.
    other_tower = build().radio_model.model
    decoder_metadata = other_tower.prepare_attn_metadata(1, [4], other_tower.attn_metadata)
    attrs = {
        **model.model_config.extra_attrs,
        "attention_metadata": weakref.ref(decoder_metadata),
    }

    with torch.inference_mode():
        expected = model.forward(pixel_values).clone()
        with model_extra_attrs(attrs), enable_breakable_cuda_graph():
            actual = model.forward(pixel_values)
    assert not expected.isnan().any(), "eager fixture produced NaN; tighten init"

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _make_temporal_model_config() -> model_config_lib.ModelConfig:
    """bf16 ModelConfig whose vision config groups video frames in pairs (tubelets)."""
    vision_config = _make_vision_config()
    vision_config.video_temporal_patch_size = 2
    return model_config_lib.ModelConfig(
        pretrained_config=vision_config,
        quant_config=QuantConfig(),
    )


@pytest.mark.usefixtures("tiny_vit_config")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_radio_video_forward_after_dummy_weight_init() -> None:
    """A video forward runs on the weights the dummy loader fills.

    ``load_format="dummy"`` fills every parameter, ``video_embedder`` included, with
    ``initialize_dummy_weights`` and never calls ``load_weights``.
    """
    device = torch.device("cuda")
    model = RADIOVisionModel(_make_temporal_model_config(), disable_quantization=True)
    _setup_encoder_attn_metadata(model)
    model = model.to(device).to(torch.bfloat16)
    model.eval()
    initialize_dummy_weights(model)

    # Three frames make two tubelets; the second one repeats the last frame.
    num_frames = 3
    frames = torch.randn(num_frames, 3, 32, 32, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        features = model.forward(frames, num_frames=num_frames)

    num_patches = (32 // 16) ** 2
    assert features.shape == (2, num_patches, _TINY_VIT.embed_dim)
    assert features.isfinite().all()


@pytest.mark.usefixtures("tiny_vit_config")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_radio_load_weights_requires_video_embedder_weights() -> None:
    """A checkpoint without ``video_embedder`` weights is refused when it is loaded."""
    model = RADIOVisionModel(_make_temporal_model_config(), disable_quantization=True)
    weights = {
        f"radio_model.{name}": tensor
        for name, tensor in model.radio_model.state_dict().items()
        if ".video_embedder." not in name
    }

    with pytest.raises(ValueError, match="requires video_embedder weights"):
        model.load_weights(weights)


def _make_stub_radio_loader(
    *,
    fused_qkv: bool = False,
    wrap_orig_mod: bool = False,
    include_fp8_scales: bool = False,
    include_fused_weight_scale: bool = False,
):
    from types import SimpleNamespace

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if fused_qkv:
                self.qkv_proj = torch.nn.Linear(2, 6, bias=False)
                with torch.no_grad():
                    self.qkv_proj.weight.fill_(1.0)
                if include_fused_weight_scale:
                    self.qkv_proj.weight_scale = torch.nn.Parameter(torch.tensor(1.0))
            else:
                self.q_proj = torch.nn.Linear(2, 2, bias=False)
                self.k_proj = torch.nn.Linear(2, 2, bias=False)
                self.v_proj = torch.nn.Linear(2, 2, bias=False)
                with torch.no_grad():
                    self.q_proj.weight.fill_(1.0)
                    self.k_proj.weight.fill_(2.0)
                    self.v_proj.weight.fill_(3.0)
            self.o_proj = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.o_proj.weight.fill_(4.0)
            if include_fp8_scales:
                self.o_proj.weight_scale = torch.nn.Parameter(torch.tensor(1.0))
                self.o_proj.input_scale = torch.nn.Parameter(torch.tensor(1.0))
                self.o_proj.inv_input_scale = torch.nn.Parameter(torch.tensor(1.0))
                self.o_proj.kv_scales = torch.nn.Parameter(torch.ones(3))
                self.o_proj.inv_kv_scales = torch.nn.Parameter(torch.ones(3))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.LayerNorm(2)
            self.attn = Attn()

    class WrappedBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._orig_mod = Block()

    class DummyVision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [WrappedBlock() if wrap_orig_mod else Block()]
            )
            self.config = SimpleNamespace(num_attention_heads=1)
            self.model_config = SimpleNamespace(
                pretrained_config=self.config,
                mapping=SimpleNamespace(enable_attention_dp=False, tp_size=1),
            )

    loader = RADIOVisionModel.__new__(RADIOVisionModel)
    torch.nn.Module.__init__(loader)
    loader.radio_model = torch.nn.Module()
    loader.radio_model.model = DummyVision()
    return loader


@pytest.mark.cpu_only
def test_radio_load_weights_rejects_missing_block_qkv_and_loads_present():
    loader = _make_stub_radio_loader(fused_qkv=False)
    base_weights = {
        "radio_model.model.blocks.0.norm1.weight": torch.ones(2),
        "radio_model.model.blocks.0.norm1.bias": torch.zeros(2),
        "radio_model.model.blocks.0.attn.proj.weight": torch.full((2, 2), 9.0),
    }

    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(
            ValueError,
            match=(
                r"model\.blocks\.0\.attn\.k_proj\.weight.*"
                r"model\.blocks\.0\.attn\.q_proj\.weight.*"
                r"model\.blocks\.0\.attn\.v_proj\.weight"
            ),
        ):
            loader.load_weights(base_weights)
        impl.assert_not_called()

    attn = loader.radio_model.model.blocks[0].attn
    assert torch.equal(attn.q_proj.weight, torch.full((2, 2), 1.0))

    qkv = torch.tensor(
        [
            [10.0, 11.0],
            [12.0, 13.0],
            [20.0, 21.0],
            [22.0, 23.0],
            [30.0, 31.0],
            [32.0, 33.0],
        ]
    )
    full_weights = {**base_weights, "radio_model.model.blocks.0.attn.qkv.weight": qkv}
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        loader.load_weights(full_weights)
        impl.assert_called_once()
        renamed = impl.call_args.args[1]
        assert torch.equal(renamed["blocks.0.attn.q_proj.weight"], qkv[:2])
        assert torch.equal(renamed["blocks.0.attn.k_proj.weight"], qkv[2:4])
        assert torch.equal(renamed["blocks.0.attn.v_proj.weight"], qkv[4:6])
        assert torch.equal(renamed["blocks.0.attn.o_proj.weight"], torch.full((2, 2), 9.0))


@pytest.mark.cpu_only
def test_radio_load_weights_rejects_missing_fused_qkv_and_renamed_or_norm_keys():
    fused_loader = _make_stub_radio_loader(fused_qkv=True)
    base_weights = {
        "radio_model.model.blocks.0.norm1.weight": torch.ones(2),
        "radio_model.model.blocks.0.norm1.bias": torch.zeros(2),
        "radio_model.model.blocks.0.attn.proj.weight": torch.full((2, 2), 9.0),
    }

    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(ValueError, match=r"model\.blocks\.0\.attn\.qkv_proj\.weight"):
            fused_loader.load_weights(base_weights)
        impl.assert_not_called()

    # Partial fused projection: missing v_proj must still fail loudly.
    partial_qkv = {
        **base_weights,
        "radio_model.model.blocks.0.attn.q_proj.weight": torch.ones(2, 2),
        "radio_model.model.blocks.0.attn.k_proj.weight": torch.ones(2, 2),
    }
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(ValueError, match=r"model\.blocks\.0\.attn\.qkv_proj\.weight"):
            fused_loader.load_weights(partial_qkv)
        impl.assert_not_called()

    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        fused_loader.load_weights(
            {
                **partial_qkv,
                "radio_model.model.blocks.0.attn.v_proj.weight": torch.ones(2, 2),
            }
        )
        impl.assert_called_once()

    qkv = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        fused_loader.load_weights(
            {**base_weights, "radio_model.model.blocks.0.attn.qkv.weight": qkv}
        )
        impl.assert_called_once()

    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(ValueError, match=r"model\.blocks\.0\.attn\.o_proj\.weight"):
            fused_loader.load_weights(
                {
                    "radio_model.model.blocks.0.norm1.weight": torch.ones(2),
                    "radio_model.model.blocks.0.norm1.bias": torch.zeros(2),
                    "radio_model.model.blocks.0.attn.qkv.weight": qkv,
                }
            )
        impl.assert_not_called()

    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(ValueError, match=r"model\.blocks\.0\.norm1\.weight"):
            fused_loader.load_weights(
                {
                    "radio_model.model.blocks.0.norm1.bias": torch.zeros(2),
                    "radio_model.model.blocks.0.attn.proj.weight": torch.full((2, 2), 9.0),
                    "radio_model.model.blocks.0.attn.qkv.weight": qkv,
                }
            )
        impl.assert_not_called()


@pytest.mark.cpu_only
def test_radio_load_weights_strips_orig_mod_wrapper_keys():
    loader = _make_stub_radio_loader(fused_qkv=True, wrap_orig_mod=True)
    base_weights = {
        "radio_model.model.blocks.0.norm1.weight": torch.ones(2),
        "radio_model.model.blocks.0.norm1.bias": torch.zeros(2),
        "radio_model.model.blocks.0.attn.proj.weight": torch.full((2, 2), 9.0),
    }
    qkv = torch.arange(12, dtype=torch.float32).reshape(6, 2)

    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(
            ValueError, match=r"model\.blocks\.0\._orig_mod\.attn\.qkv_proj\.weight"
        ):
            loader.load_weights(base_weights)
        impl.assert_not_called()

    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        loader.load_weights(
            {**base_weights, "radio_model.model.blocks.0.attn.qkv.weight": qkv}
        )
        impl.assert_called_once()


@pytest.mark.cpu_only
def test_radio_load_weights_allows_omitted_fp8_derived_and_optional_scales():
    loader = _make_stub_radio_loader(fused_qkv=True, include_fp8_scales=True)
    qkv = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    base_weights = {
        "radio_model.model.blocks.0.norm1.weight": torch.ones(2),
        "radio_model.model.blocks.0.norm1.bias": torch.zeros(2),
        "radio_model.model.blocks.0.attn.qkv.weight": qkv,
        "radio_model.model.blocks.0.attn.proj.weight": torch.full((2, 2), 9.0),
    }

    # Omitting inv_input_scale (with input_scale supplied) is valid.
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        loader.load_weights(
            {
                **base_weights,
                "radio_model.model.blocks.0.attn.proj.weight_scale": torch.tensor(1.0),
                "radio_model.model.blocks.0.attn.proj.input_scale": torch.tensor(1.0),
            }
        )
        impl.assert_called_once()

    # Omitting input_scale (and inv_input_scale / kv_scales / inv_kv_scales) is valid.
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        loader.load_weights(
            {
                **base_weights,
                "radio_model.model.blocks.0.attn.proj.weight_scale": torch.tensor(1.0),
            }
        )
        impl.assert_called_once()

    # weight_scale remains required when registered.
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(
            ValueError, match=r"model\.blocks\.0\.attn\.o_proj\.weight_scale"
        ):
            loader.load_weights(base_weights)
        impl.assert_not_called()


@pytest.mark.cpu_only
def test_radio_load_weights_accepts_weight_scale_inv_alias():
    loader = _make_stub_radio_loader(
        fused_qkv=True, include_fp8_scales=True, include_fused_weight_scale=True
    )
    qkv = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    base_weights = {
        "radio_model.model.blocks.0.norm1.weight": torch.ones(2),
        "radio_model.model.blocks.0.norm1.bias": torch.zeros(2),
        "radio_model.model.blocks.0.attn.qkv.weight": qkv,
        "radio_model.model.blocks.0.attn.proj.weight": torch.full((2, 2), 9.0),
    }

    # Alias-only weight_scale_inv satisfies both standalone and fused weight_scale.
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        loader.load_weights(
            {
                **base_weights,
                "radio_model.model.blocks.0.attn.proj.weight_scale_inv": torch.tensor(1.0),
                "radio_model.model.blocks.0.attn.q_proj.weight_scale_inv": torch.tensor(1.0),
                "radio_model.model.blocks.0.attn.k_proj.weight_scale_inv": torch.tensor(1.0),
                "radio_model.model.blocks.0.attn.v_proj.weight_scale_inv": torch.tensor(1.0),
            }
        )
        impl.assert_called_once()

    # Partial fused weight_scale_inv (missing v_proj scale) must still fail loudly.
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(
            ValueError, match=r"model\.blocks\.0\.attn\.qkv_proj\.weight_scale"
        ):
            loader.load_weights(
                {
                    **base_weights,
                    "radio_model.model.blocks.0.attn.proj.weight_scale_inv": torch.tensor(1.0),
                    "radio_model.model.blocks.0.attn.q_proj.weight_scale_inv": torch.tensor(1.0),
                    "radio_model.model.blocks.0.attn.k_proj.weight_scale_inv": torch.tensor(1.0),
                }
            )
        impl.assert_not_called()

    # Omitting both weight_scale and weight_scale_inv on standalone o_proj must fail.
    with mock.patch.object(modeling_radio.modeling_utils, "_load_weights_impl") as impl:
        with pytest.raises(
            ValueError, match=r"model\.blocks\.0\.attn\.o_proj\.weight_scale"
        ):
            loader.load_weights(
                {
                    **base_weights,
                    "radio_model.model.blocks.0.attn.q_proj.weight_scale_inv": torch.tensor(1.0),
                    "radio_model.model.blocks.0.attn.k_proj.weight_scale_inv": torch.tensor(1.0),
                    "radio_model.model.blocks.0.attn.v_proj.weight_scale_inv": torch.tensor(1.0),
                }
            )
        impl.assert_not_called()
