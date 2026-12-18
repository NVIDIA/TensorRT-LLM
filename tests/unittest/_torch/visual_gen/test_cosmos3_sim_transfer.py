# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for causal history bounds and Sim-Transfer conditioning."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_sim_transfer import (
    Cosmos3NanoSimTransferPipeline,
    control_video_info,
    decode_control,
    format_transfer_prompt,
    resolve_control_size,
    validate_transfer_control,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_sim_transfer import TransferHistory

pytestmark = [pytest.mark.cpu_only, pytest.mark.cosmos3]


@pytest.mark.parametrize("explicit_shapes", [False, True])
def test_warmup_skips_synthetic_inference(explicit_shapes: bool) -> None:
    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm.visual_gen.args import CompilationConfig

    compilation = CompilationConfig(
        resolutions=[(480, 832)] if explicit_shapes else None,
        num_frames=[121] if explicit_shapes else None,
    )
    pipeline = object.__new__(Cosmos3NanoSimTransferPipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig.model_construct(compilation=compilation)
    # Startup must return before touching model components or creating dummy inputs.
    assert pipeline.resolve_warmup_plan()[0] == []
    pipeline.warmup()


@pytest.mark.parametrize(
    "window,sinks,max_frames",
    [(2, 0, None), (4, 0, None), (4, 2, None), (4, 2, 1), (4, 2, 2), (4, 2, 4), (4, 2, 6)],
)
def test_history_preserves_paired_sinks_and_recent_frames(
    window: int, sinks: int, max_frames: int | None
) -> None:
    history = TransferHistory(window, sinks, tokens_per_frame=2, max_frames=max_frames)
    count = 50 if max_frames is None else max_frames
    capacity = 4 * min(window, count)
    text = (torch.full((1, 3, 1, 1), -100), torch.full((1, 3, 1, 1), 100))
    retained_frames = []
    for frame in range(count):
        history.trim()
        # Independent semantic oracle: first sink frames, then latest W-S-1.
        previous = list(range(frame))
        expected = previous[:sinks]
        recent_count = window - sinks - 1
        if recent_count:
            expected += [i for i in previous[-recent_count:] if i not in expected]
        if history.layers is not None:
            actual = history.layers[0][0][0, :, 0, 0].tolist()
            assert actual == [
                value for f in expected for value in [2 * f, 2 * f, 2 * f + 1, 2 * f + 1]
            ]
        for modality in (0, 1):
            current = torch.full((1, 2, 1, 1), 2 * frame + modality)
            keys, values = history.keys_values(0, text, (current, -current))
            assert keys.untyped_storage().nbytes() == (3 + capacity) * keys.element_size()
            torch.testing.assert_close(keys[:, :3], text[0])
            torch.testing.assert_close(values, -keys)
            history.append([(current, -current)])
            assert history.layers[0][0].shape[1] <= window * 4
            torch.testing.assert_close(history.layers[0][1], -history.layers[0][0])
        retained_frames.append(history.layers[0][0].shape[1])
    assert max(retained_frames) == capacity


@pytest.mark.parametrize(
    "window,sinks", [(0, 0), (3, -1), (3, 3), (2, 3), (1, 0), (4, 3), (True, 0), (None, 0)]
)
def test_invalid_history_contract(window: int, sinks: int) -> None:
    with pytest.raises(ValueError):
        TransferHistory(window, sinks, 1)


@pytest.mark.parametrize("max_frames", [0, -1, True, 1.5])
def test_invalid_history_request_length(max_frames: int) -> None:
    with pytest.raises(ValueError, match="max_frames"):
        TransferHistory(4, 1, 1, max_frames=max_frames)


def test_prompt_uses_full_clip_metadata_and_canonical_aspect() -> None:
    prompt = json.dumps({"caption": "robot", "duration": "wrong", "resolution": "wrong"})
    output = format_transfer_prompt(prompt, "seg", 600, 30, 640, 640, False)
    assert json.loads(output) == {
        "caption": "robot",
        "duration": "20s",
        "fps": 30.0,
        "resolution": {"H": 640, "W": 640},
        "aspect_ratio": "1,1",
    }
    output = format_transfer_prompt("{}", "edge", 121, 30, 480, 832, True)
    assert '"aspect_ratio": "16,9"' in output
    assert output.endswith("signal at every frame.")
    assert "Follow the edge control video precisely" in output


def _lossless_video(count: int = 1, rate: int = 30) -> bytes:
    import av

    buffer = BytesIO()
    with av.open(buffer, "w", format="avi") as container:
        stream = container.add_stream("ffv1", rate=rate)
        stream.width, stream.height = 4, 4
        stream.pix_fmt = "bgr0"
        pixels = np.zeros((4, 4, 3), dtype=np.uint8)
        pixels[:, 2:] = 255
        for _ in range(count):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def test_control_resize_preserves_labels_and_fractional_depth() -> None:
    data = _lossless_video()
    segmentation = decode_control(data, "seg", 7, 9, 1)
    depth = decode_control(data, "depth", 7, 9, 1)
    assert set(segmentation.unique().tolist()) == {0, 255}
    assert depth.dtype == torch.float32
    assert ((depth > 0) & (depth < 255)).any()
    assert (depth != depth.round()).any()
    with pytest.raises(ValueError, match="need 2"):
        decode_control(data, "depth", 7, 9, 2)


def test_checkpoint_routes_to_causal_pipeline(tmp_path: Path) -> None:
    from tensorrt_llm._torch.visual_gen.pipeline_registry import AutoPipeline

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "Cosmos3NanoSimTransferPipeline"})
    )
    # Without registration the generic Cosmos3 substring fallback would select
    # the bidirectional model, which loads these weights but samples incorrectly.
    assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == "Cosmos3NanoSimTransferPipeline"


@pytest.mark.parametrize(
    "control", [True, {"control": b"x", "control_weight": 0.5}, {"control_path": "control.mp4"}]
)
def test_reject_unsupported_control_requests(control: object) -> None:
    with pytest.raises(ValueError):
        validate_transfer_control(control)


@pytest.mark.parametrize(
    "mode,requested,expected",
    [
        ("control_video", "TRTLLM", "CUDNN"),
        ("control_video", "VANILLA", "VANILLA"),
        ("control_video", "CUDNN", "CUDNN"),
        ("robot_action", "TRTLLM", "TRTLLM"),
    ],
)
def test_control_video_selects_compatible_attention(monkeypatch, mode, requested, expected):
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
    from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3 as module
    from tensorrt_llm.visual_gen.args import AttentionConfig

    selected = []

    def init_attention(self, **kwargs):
        torch.nn.Module.__init__(self)
        selected.append(kwargs["config"].attention.backend)
        self._attn = object()
        self._bf16_attn = None

    monkeypatch.setattr(module.Attention, "__init__", init_attention)
    monkeypatch.setattr(module, "NemotronRMSNorm", lambda **kwargs: torch.nn.Identity())
    config = DiffusionModelConfig(
        pretrained_config=SimpleNamespace(
            rms_norm_eps=1e-6,
            **{module.SIM_CONFIG_KEY: {"conditioning": {"mode": mode}}},
        ),
        attention=AttentionConfig(backend=requested),
    )
    module.Cosmos3CrossAttention(64, 1, 1, 64, config, module.QWEN3_RECIPE)
    assert selected == [expected]
    # Generation backend selection must not change text attention or the caller's config.
    assert config.attention.backend == requested


@pytest.mark.parametrize(
    "w,h",
    [
        (384, 512),
        (512, 384),
        (384, 384),
        (1920, 1080),
        (720, 480),
        (800, 500),
        (640, 512),
        (704, 640),
        (496, 480),
        (640, 704),
        (66, 64),
        (64, 66),
    ],
)
def test_control_geometry(w, h):
    height, width = resolve_control_size(w, h, None, None)
    assert height % 32 == width % 32 == 0
    assert abs((width / height) / (w / h) - 1) <= 0.03
    with pytest.raises(ValueError, match="both"):
        resolve_control_size(w, h, 480, None)
    with pytest.raises(ValueError, match="distort"):
        resolve_control_size(384, 384, 480, 832)


def test_real_header_preserves_fps():
    assert control_video_info(_lossless_video(rate=24)) == (4, 4, 24.0)
    result = json.loads(
        format_transfer_prompt('{"aspect_ratio":"wrong"}', "seg", 24, 24, 480, 736, False)
    )
    assert result["aspect_ratio"] != "wrong"


def test_control_weight_and_unknown_options():
    validate_transfer_control({"control": _lossless_video(), "control_weight": 1.0})
    with pytest.raises(ValueError, match="weight must equal 1.0"):
        validate_transfer_control({"control": _lossless_video(), "control_weight": 0.5})
    with pytest.raises(ValueError, match="Unsupported precomputed-control options"):
        validate_transfer_control({"control": _lossless_video(), "unknown": True})


def test_history_scratch_does_not_commit_noisy_tokens():
    history = TransferHistory(4, 1, 1)
    text = (torch.full((1, 2, 1, 1), -10), torch.full((1, 2, 1, 1), -20))
    pointers = []
    for frame in range(10):
        history.trim()
        for modality in (0, 1):
            value = torch.full((1, 1, 1, 1), 2 * frame + modality)
            keys, _ = history.keys_values(0, text, (value, value))
            pointers.append(keys.data_ptr())
            assert keys[0, :2, 0, 0].tolist() == [-10, -10]
            history.append([(value, value)])
        noise = torch.full((1, 1, 1, 1), 999)
        # Denoising scratch must fit after trim, before committing RGB.
        if frame < 3:
            history.keys_values(0, text, (noise, noise))
        assert 999 not in history.layers[0][0].flatten().tolist()
    assert len(set(pointers)) == 1


@pytest.mark.parametrize("tokens,limit,accepted", [(2, 4, True), (3, 4, False), (0, 1, False)])
def test_prompt_limit_includes_closing_tokens(tokens, limit, accepted):
    from types import SimpleNamespace

    pipeline = object.__new__(Cosmos3NanoSimTransferPipeline)
    pipeline.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: list(range(tokens)),
        eos_token_id=100,
        convert_tokens_to_ids=lambda value: 101,
    )
    if accepted:
        assert pipeline._prompt_token_ids("prompt", limit, truncate=False) == list(
            range(tokens)
        ) + [100, 101]
    else:
        with pytest.raises(ValueError):
            pipeline._prompt_token_ids("prompt", limit, truncate=False)


@pytest.fixture
def cpu_transfer_pipeline(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from diffusers import FlowMatchEulerDiscreteScheduler

    from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
    from tensorrt_llm._torch.visual_gen.models.cosmos3 import pipeline_sim_transfer as module
    from tensorrt_llm._torch.visual_gen.models.cosmos3.parameter_resolver import (
        Cosmos3TransferSettings,
    )
    from tensorrt_llm._torch.visual_gen.models.cosmos3.sampling import Cosmos3SamplingPolicy

    monkeypatch.setenv("TLLM_VISUALGEN_CPU_RNG", "1")
    pipeline = object.__new__(Cosmos3NanoSimTransferPipeline)
    pipeline.pipeline_config = DiffusionPipelineConfig()
    pipeline._device = torch.device("cpu")
    pipeline.transfer_settings = Cosmos3TransferSettings(3, 1, 32, True, True)
    pipeline.window_frames, pipeline.sink_frames = 3, 1
    pipeline.vae_scale_factor_temporal = 4
    pipeline.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **k: [1], eos_token_id=2, convert_tokens_to_ids=lambda v: 3
    )
    pipeline._is_text_blocked = lambda *a: False
    pipeline.offloader = SimpleNamespace(context_if_requested=lambda *a: nullcontext())
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)
    pipeline.sampling = Cosmos3SamplingPolicy.from_scheduler(
        pipeline.scheduler, fixed_sigmas=(1.0, 0.5)
    )
    monkeypatch.setattr(
        module,
        "CudaPhaseTimer",
        lambda: SimpleNamespace(
            mark_pre_start=lambda: None,
            mark_denoise_start=lambda: None,
            mark_post_start=lambda: None,
            mark_end=lambda: None,
            fill=lambda x: x,
        ),
    )
    encoded = []
    calls = []

    def encode(frames):
        encoded.append(frames.shape[2])
        return torch.zeros(1, 1, (frames.shape[2] - 1) // 4 + 1, 1, 1, dtype=torch.bfloat16)

    pipeline._encode_video_tensor = encode
    pipeline._decode_latents = lambda x: torch.zeros(3, (x.shape[2] - 1) * 4 + 1, 32, 32)

    def forward(latents, timestep, *, text_kv, history, frame_index, clean, **kwargs):
        from tensorrt_llm._torch.visual_gen.attention.backends.cudnn import CuDNNAttention

        assert CuDNNAttention._request_graph_cache.get() is not None
        latent_frames = (encoded[-1] - 1) // 4 + 1
        assert history.capacity == 2 * min(pipeline.window_frames, latent_frames)
        retained = [] if history.layers is None else history.layers[0][0].flatten().tolist()
        assert 999 not in retained
        assert len(retained) <= 5
        calls.append((frame_index, clean))
        tag = 2 * frame_index + (int(calls.count((frame_index, True)) == 2) if clean else 999)
        kv = torch.full((1, 1, 1, 1), tag if clean else 999)
        return (None if clean else torch.zeros_like(latents)), [(kv, kv)]

    pipeline.transformer = SimpleNamespace(
        encode_text=lambda ids: [], forward_frame=forward, frame_rope=lambda *a: None
    )
    return pipeline, encoded, calls


@pytest.mark.parametrize("count,window", [(1, 51), (2, 51), (5, 51), (21, 3)])
def test_forward_pads_trims_and_commits_only_clean_frames(cpu_transfer_pipeline, count, window):
    pipeline, encoded, calls = cpu_transfer_pipeline
    pipeline.window_frames = window
    result = pipeline.forward(
        "robot",
        seg=_lossless_video(count),
        num_frames=count,
        height=32,
        width=32,
        num_inference_steps=2,
        seed=2**64 - 1,
    )
    assert encoded == [((count - 1 + 3) // 4) * 4 + 1]
    assert result.video.shape[1] == count
    assert [frame for frame, clean in calls if not clean] == [
        i for i in range((count - 1 + 3) // 4 + 1) for _ in range(2)
    ]
    assert result.frame_rate == 30


@pytest.mark.parametrize(
    "timing,expected_frames,expected_fps",
    [
        ({}, 121, 24),
        ({"num_frames": 5}, 5, 30),
        ({"frame_rate": 12}, 121, 12),
        ({"num_frames": 5, "frame_rate": 12}, 5, 12),
    ],
)
def test_infer_preserves_timing_intent(
    cpu_transfer_pipeline, timing: dict[str, int], expected_frames: int, expected_fps: int
) -> None:
    from tensorrt_llm._torch.visual_gen.executor import DiffusionExecutor, DiffusionRequest
    from tensorrt_llm.visual_gen.params import VisualGenParams

    pipeline, _, _ = cpu_transfer_pipeline
    params = VisualGenParams(
        height=32,
        width=32,
        num_inference_steps=2,
        seed=0,
        extra_params={"seg": _lossless_video(expected_frames, rate=24)},
        **timing,
    )
    request = DiffusionRequest(request_id=1, prompt=["robot"], params=params)
    executor = object.__new__(DiffusionExecutor)
    executor.pipeline = pipeline
    executor._merge_defaults(request)
    assert params.model_fields_set & {"num_frames", "frame_rate"} == set(timing)

    output = pipeline.infer(request)
    assert output.frame_rate == expected_fps
    assert output.video.shape[1] == expected_frames


@pytest.mark.parametrize("tokens", [2, 3])
def test_forward_checks_prompt_limit_before_encoding(cpu_transfer_pipeline, tokens: int) -> None:
    from unittest.mock import Mock

    pipeline, _, _ = cpu_transfer_pipeline
    pipeline.tokenizer.apply_chat_template = lambda *args, **kwargs: list(range(tokens))
    encode_text = Mock(return_value=[])
    pipeline.transformer.encode_text = encode_text
    kwargs = dict(
        seg=_lossless_video(),
        height=32,
        width=32,
        num_frames=1,
        num_inference_steps=2,
        max_sequence_length=4,
    )
    if tokens == 2:
        pipeline.forward("robot", **kwargs)
        encode_text.assert_called_once()
        assert encode_text.call_args.args[0].shape == (1, 4)
    else:
        with pytest.raises(ValueError, match="Prompt has 5 tokens; limit is 4"):
            pipeline.forward("robot", **kwargs)
        encode_text.assert_not_called()


@pytest.mark.parametrize("controls", [{}, {"depth": b"x", "seg": b"x"}])
def test_exactly_one_control_before_tokenizer(controls):
    from tensorrt_llm._torch.visual_gen.models.cosmos3.sampling import Cosmos3SamplingPolicy

    pipeline = object.__new__(Cosmos3NanoSimTransferPipeline)
    pipeline.sampling = Cosmos3SamplingPolicy()
    with pytest.raises(ValueError, match="Exactly one"):
        pipeline.forward("prompt", **controls)


@pytest.mark.parametrize("feature", ["valid", "compile", "graphs", "quant", "parallel"])
def test_serving_contract_before_weights(feature):
    from types import SimpleNamespace

    from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig, DiffusionPipelineConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    config = DiffusionPipelineConfig(
        torch_compile={"enable": feature == "compile"},
        cuda_graph={"enable": feature == "graphs"},
        model_configs={"transformer": DiffusionModelConfig()},
    )
    if feature == "quant":
        config.model_configs["transformer"].quant_config = QuantConfig(quant_algo=QuantAlgo.FP8)
    if feature == "parallel":
        config.visual_gen_mapping = SimpleNamespace(world_size=2)
    if feature == "valid":
        Cosmos3NanoSimTransferPipeline._check_serving_config(config)
    else:
        with pytest.raises(ValueError):
            Cosmos3NanoSimTransferPipeline._check_serving_config(config)


@pytest.mark.parametrize("shape", [(4096, 2160, 480, 832, 121), (640, 640, 640, 640, 10000)])
def test_control_budget_rejects_before_decode(shape):
    from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_sim_transfer import (
        validate_control_budget,
    )

    with pytest.raises(ValueError):
        validate_control_budget(*shape)


def test_audio_only_control_has_clear_error():
    import av

    buffer = BytesIO()
    with av.open(buffer, "w", format="wav") as container:
        stream = container.add_stream("pcm_s16le", rate=24000)
        frame = av.AudioFrame.from_ndarray(
            np.zeros((1, 32), dtype=np.int16), format="s16", layout="mono"
        )
        frame.sample_rate = 24000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    for read in (
        lambda: control_video_info(buffer.getvalue()),
        lambda: decode_control(buffer.getvalue(), "seg", 32, 32, 1),
    ):
        with pytest.raises(ValueError, match="no video stream"):
            read()
