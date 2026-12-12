# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 prompt upsampler tests: CPU cases are marked cpu_only; one runs a tiny model on a GPU."""

import io
import json
import os
import pickle
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL.Image
import pytest
import torch
import transformers
from flux3_test_utils import patch_text_encoder_load
from test_flux3_pipeline import (
    PIPELINES,
    bare_pipeline,
    config_stub,
    cpu_pipeline,
    make_request,
    png_bytes,
)
from transformers import BatchFeature
from utils.llm_data import get_checkpoint

from tensorrt_llm._torch.visual_gen.models.flux3 import pipeline_flux3, prompt_upsampler
from tensorrt_llm._torch.visual_gen.models.flux3.pipeline_flux3 import (
    MAX_REFERENCES,
    Flux3DistilledPipeline,
    Flux3Pipeline,
)
from tensorrt_llm._torch.visual_gen.models.flux3.prompt_upsampler import (
    MAX_NEW_TOKENS,
    Flux3PromptUpsampler,
    _PresencePenalty,
    load_system_prompts,
    prepare_upsampler_reference,
    resolve_prompt_upsampler,
    upsampler_reference_size,
)
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm.visual_gen.params import VisualGenParams, validate_visual_gen_params

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
SYSTEM_PROMPTS = {"t2i": "Write a caption.", "i2i": "Write the caption of the edited image."}
CAPTION = "A red fox stands in fresh snow at sunrise, golden light on its fur."


# =============================================================================
# Helpers
# =============================================================================


def write_system_prompts(path: Path, prompts=None) -> None:
    prompts = {**SYSTEM_PROMPTS, "t2i_bbox": "Boxes."} if prompts is None else prompts
    (path / "system_prompts.json").write_text(json.dumps(prompts))


def jpeg_q92(image: PIL.Image.Image) -> np.ndarray:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return np.asarray(PIL.Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))


class RecordingProcessor:
    """Chat template and decoder of a fake upsampler: a 4-token prompt, then ``caption``."""

    def __init__(self, caption: str):
        self.caption = caption
        self.templates, self.decoded = [], []

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        input_ids = torch.tensor([[11, 12, 13, 14]])
        return BatchFeature({"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)})

    def decode(self, token_ids, **kwargs):
        self.decoded.append((token_ids.tolist(), kwargs))
        return self.caption


class RecordingModel(torch.nn.Module):
    """Stand-in Qwen3.5 whose generate records its arguments and appends three tokens."""

    def __init__(self):
        super().__init__()
        self.register_buffer("anchor", torch.zeros(()))
        self.calls = []

    @property
    def device(self) -> torch.device:
        return self.anchor.device

    def generate(self, input_ids, attention_mask, **kwargs):
        self.calls.append({**kwargs, "inference_mode": torch.is_inference_mode_enabled()})
        return torch.cat([input_ids, torch.tensor([[21, 22, 21]])], dim=1)


def recording_upsampler(caption: str = f"  {CAPTION}\n") -> Flux3PromptUpsampler:
    return Flux3PromptUpsampler(RecordingModel(), RecordingProcessor(caption), SYSTEM_PROMPTS)


class FakeUpsampler(torch.nn.Module):
    """Records each prompt and its references, and returns ``caption`` or raises ``error``."""

    def __init__(self, caption=CAPTION, error=None):
        super().__init__()
        self.caption, self.error = caption, error
        self.calls = []

    def upsample(self, prompt, images=()):
        self.calls.append((prompt, list(images)))
        if self.error is not None:
            raise self.error
        return self.caption


# =============================================================================
# Reference preparation
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "size, num_references, expected",
    [
        pytest.param((600, 400), 1, (608, 384), id="rounded"),
        pytest.param((1024, 1024), 1, (1024, 1024), id="at_budget"),
        pytest.param((4000, 3000), 1, (1152, 864), id="over_1mp"),
        pytest.param((10, 10), 1, (32, 32), id="tiny"),
        pytest.param((20, 4000), 1, (32, 4000), id="aspect_200"),
        pytest.param((2048, 2048), 2, (704, 704), id="two"),
        pytest.param((1920, 1080), 2, (960, 512), id="two_wide"),
        pytest.param((1920, 1080), 3, (672, 384), id="three"),
        pytest.param((1920, 1080), 10, (672, 384), id="ten"),
    ],
)
def test_reference_size_follows_bfl_budget(size, num_references, expected):
    """Sides round to 32 pixels within 1024^2, 724^2 or 512^2 pixels for 1, 2 or 3+ references."""
    assert upsampler_reference_size(*size, num_references) == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize("size", [(4001, 20), (20, 4001)])
def test_reference_aspect_ratio_over_200_is_rejected(size):
    with pytest.raises(ValueError, match="exceeds 200:1"):
        upsampler_reference_size(*size, 1)


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["RGBA", "LA", "P"])
def test_transparent_reference_is_composited_over_white_and_jpeg_encoded(mode):
    rgba = PIL.Image.new("RGBA", (600, 400), (255, 0, 0, 0))
    rgba.paste((0, 0, 255, 255), (300, 0, 600, 400))
    if mode == "P":
        image = rgba.convert("RGB").quantize(colors=2)
        transparent = image.getpixel((0, 0))
        image.info["transparency"] = transparent
    else:
        image = rgba if mode == "RGBA" else rgba.convert("LA")
    prepared = prepare_upsampler_reference(image, 1)

    white = PIL.Image.new("RGBA", image.size, (255, 255, 255, 255))
    expected = PIL.Image.alpha_composite(white, image.convert("RGBA")).convert("RGB")
    expected = expected.resize((608, 384), PIL.Image.Resampling.LANCZOS)
    assert prepared.mode == "RGB" and prepared.size == (608, 384)
    assert np.array_equal(np.asarray(prepared), jpeg_q92(expected))
    # The transparent half is white, not the color under the alpha.
    assert np.asarray(prepared)[:, :280].min() >= 250


@pytest.mark.cpu_only
def test_encoded_reference_is_decoded_with_its_exif_orientation():
    buffer = io.BytesIO()
    exif = PIL.Image.Exif()
    exif[0x0112] = 6  # Rotated 90 degrees.
    PIL.Image.new("RGB", (600, 400), (200, 10, 10)).save(buffer, format="JPEG", exif=exif)
    assert prepare_upsampler_reference(buffer.getvalue(), 1).size == (384, 608)


# =============================================================================
# Snapshot loading
# =============================================================================


@pytest.mark.cpu_only
def test_system_prompts_are_read_from_the_snapshot(tmp_path):
    write_system_prompts(tmp_path)
    assert load_system_prompts(str(tmp_path)) == SYSTEM_PROMPTS


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "contents, message",
    [
        pytest.param(None, "Could not read system_prompts.json", id="missing"),
        pytest.param("{not json", "Could not read system_prompts.json", id="not_json"),
        pytest.param(json.dumps({"t2i": "a"}), "needs 't2i' and 'i2i'", id="no_i2i"),
        pytest.param(json.dumps({"t2i": "a", "i2i": 3}), "needs 't2i' and 'i2i'", id="not_str"),
        pytest.param(json.dumps(["t2i", "i2i"]), "needs 't2i' and 'i2i'", id="not_dict"),
    ],
)
def test_missing_or_incomplete_system_prompts_are_rejected(tmp_path, contents, message):
    if contents is not None:
        (tmp_path / "system_prompts.json").write_text(contents)
    with pytest.raises(ValueError, match=message):
        load_system_prompts(str(tmp_path))


@pytest.mark.cpu_only
def test_resolve_keeps_local_directories_and_downloads_hub_ids(tmp_path, monkeypatch):
    downloads = []

    def download(model, revision=None):
        downloads.append(model)
        if model == "missing/repo":
            raise OSError("404")
        return tmp_path

    monkeypatch.setattr(prompt_upsampler, "download_hf_model", download)
    assert resolve_prompt_upsampler(str(tmp_path)) == str(tmp_path) and downloads == []
    assert resolve_prompt_upsampler("black-forest-labs/flux-3-image-klein-pup") == str(tmp_path)
    assert downloads == ["black-forest-labs/flux-3-image-klein-pup"]
    with pytest.raises(ValueError, match="prompt_upsampler_path 'missing/repo'"):
        resolve_prompt_upsampler("missing/repo")


@pytest.mark.cpu_only
def test_from_pretrained_loads_the_model_in_bf16_with_its_processor(tmp_path, monkeypatch):
    write_system_prompts(tmp_path)
    loaded = []

    class FakeQwen3_5:
        @staticmethod
        def from_pretrained(path, dtype):
            loaded.append(("model", path, dtype))
            return RecordingModel()

    monkeypatch.setattr(transformers, "Qwen3_5ForConditionalGeneration", FakeQwen3_5)
    monkeypatch.setattr(
        prompt_upsampler.AutoProcessor,
        "from_pretrained",
        lambda path: loaded.append(("processor", path)) or "processor",
    )
    upsampler = Flux3PromptUpsampler.from_pretrained(str(tmp_path), torch.device("cpu"))
    assert loaded == [("processor", str(tmp_path)), ("model", str(tmp_path), torch.bfloat16)]
    assert upsampler.processor == "processor" and not upsampler.model.training
    assert upsampler.system_prompts == SYSTEM_PROMPTS


# =============================================================================
# Decoding
# =============================================================================


@pytest.mark.cpu_only
def test_presence_penalty_counts_each_generated_token_once_and_skips_the_prompt():
    penalty = _PresencePenalty(1.5, prompt_length=3)
    # Prompt 0 1 2, then 3 twice and 1, which the prompt also holds.
    input_ids = torch.tensor([[0, 1, 2, 3, 3, 1]])
    assert penalty(input_ids, torch.zeros(1, 5)).tolist() == [[0.0, -1.5, 0.0, -1.5, 0.0]]
    assert penalty(input_ids[:, :3], torch.zeros(1, 5)).tolist() == [[0.0] * 5]


@pytest.mark.cpu_only
def test_text_to_image_decodes_greedily_with_the_t2i_prompt_and_presence_penalty():
    upsampler = recording_upsampler()
    assert upsampler.upsample("a red fox") == CAPTION

    ((messages, template_kwargs),) = upsampler.processor.templates
    assert messages == [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPTS["t2i"]}]},
        {"role": "user", "content": [{"type": "text", "text": "a red fox"}]},
    ]
    assert template_kwargs == dict(
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    (call,) = upsampler.model.calls
    assert call["do_sample"] is False and call["max_new_tokens"] == MAX_NEW_TOKENS
    assert call["inference_mode"]
    # The EOS tokens come from the snapshot's generation_config.
    assert "eos_token_id" not in call
    (penalty,) = call["logits_processor"]
    assert isinstance(penalty, _PresencePenalty)
    assert (penalty.penalty, penalty.prompt_length) == (1.5, 4)
    # Only the new tokens are decoded.
    assert upsampler.processor.decoded == [([21, 22, 21], {"skip_special_tokens": True})]


@pytest.mark.cpu_only
def test_edit_sends_the_prepared_references_first_then_the_request_without_a_penalty():
    upsampler = recording_upsampler()
    transparent = PIL.Image.new("RGBA", (600, 400), (0, 0, 255, 0))
    assert upsampler.upsample("make the sky purple", [png_bytes(1200, 900), transparent]) == CAPTION

    ((messages, _),) = upsampler.processor.templates
    assert messages[0] == {
        "role": "system",
        "content": [{"type": "text", "text": SYSTEM_PROMPTS["i2i"]}],
    }
    *images, text = messages[1]["content"]
    assert [part["type"] for part in images] == ["image", "image"]
    sizes = [upsampler_reference_size(1200, 900, 2), upsampler_reference_size(600, 400, 2)]
    assert [part["image"].size for part in images] == sizes
    assert np.asarray(images[1]["image"]).min() >= 250
    assert text == {
        "type": "text",
        "text": "Reference images follow in order (the first image, the second image, ...).\n"
        "User request: make the sky purple\nOutput the caption.",
    }
    assert upsampler.model.calls[0]["logits_processor"] is None


@pytest.mark.cpu_only
def test_empty_caption_raises():
    with pytest.raises(RuntimeError, match="empty caption"):
        recording_upsampler(" \n").upsample("a red fox")


# =============================================================================
# Pipeline
# =============================================================================


@pytest.mark.cpu_only
def test_prompt_upsampler_path_is_checked_before_loading():
    def check(path):
        config = config_stub(extra_attrs={"variant": None, "prompt_upsampler_path": path})
        Flux3Pipeline._check_pipeline_config(config)

    for path in (None, "black-forest-labs/flux-3-image-klein-pup", "/models/pup"):
        check(path)
    for path in (True, 3, "", ["black-forest-labs/flux-3-image-klein-pup"]):
        with pytest.raises(ValueError, match="prompt_upsampler_path must be null"):
            check(path)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "path, skip, loaded",
    [
        pytest.param(None, [], False, id="no_path"),
        pytest.param("pup", [PipelineComponent.TEXT_ENCODER], False, id="text_encoder_skipped"),
        pytest.param("pup", [], True, id="loaded"),
    ],
)
def test_upsampler_loads_with_the_text_encoder_when_configured(
    tmp_path, monkeypatch, path, skip, loaded
):
    patch_text_encoder_load(monkeypatch)
    calls = []

    class FakeLoader:
        @staticmethod
        def from_pretrained(path, device):
            calls.append(("load", path, device))
            return FakeUpsampler()

    monkeypatch.setattr(
        pipeline_flux3,
        "resolve_prompt_upsampler",
        lambda path: calls.append(("resolve", path)) or f"/snapshots/{path}",
    )
    monkeypatch.setattr(pipeline_flux3, "Flux3PromptUpsampler", FakeLoader)
    config = config_stub(extra_attrs={"variant": None, "prompt_upsampler_path": path})
    pipeline = bare_pipeline(Flux3Pipeline, config)
    skip = [PipelineComponent.VAE, PipelineComponent.SCHEDULER, *skip]
    pipeline.load_standard_components(str(tmp_path), torch.device("cpu"), skip)
    if loaded:
        assert calls == [("resolve", "pup"), ("load", "/snapshots/pup", torch.device("cpu"))]
        # A submodule, so the executor counts its weights.
        assert pipeline.get_submodule("prompt_upsampler") is pipeline.prompt_upsampler
        assert isinstance(pipeline.prompt_upsampler, FakeUpsampler)
        assert pipeline.extra_param_specs["enhance_prompt"].validator is None
    else:
        assert calls == [] and pipeline.prompt_upsampler is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("cls", PIPELINES)
def test_enhance_prompt_is_off_by_default_and_needs_an_upsampler(cls):
    pipeline = bare_pipeline(cls)

    def validate(enhance_prompt):
        validate_visual_gen_params(
            VisualGenParams(extra_params={"enhance_prompt": enhance_prompt}),
            declared_defaults=pipeline.default_generation_params,
            extra_param_specs=pipeline.extra_param_specs,
        )

    spec = pipeline.extra_param_specs["enhance_prompt"]
    assert spec.type == "bool" and spec.default is False
    # Specs are pickled to the coordinator, which runs the validator before queueing a request.
    assert pickle.loads(pickle.dumps(spec)).validator is spec.validator
    validate(False)
    with pytest.raises(ValueError, match="set pipeline_config.prompt_upsampler_path"):
        validate(True)
    # The worker rejects it too, before any reference is decoded.
    req = make_request(b"not an image", extra_params={"enhance_prompt": True})
    with pytest.raises(ValueError, match="set pipeline_config.prompt_upsampler_path") as error:
        pipeline.prepare_request(req)
    assert req.prepared_inputs == {} and pipeline.classify_request_failure(error.value) == "client"

    pipeline.prompt_upsampler = FakeUpsampler()
    validate(True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cls", PIPELINES)
def test_caption_replaces_the_prompt_before_encoding(cls):
    pipeline = cpu_pipeline(cls)
    pipeline.prompt_upsampler = upsampler = FakeUpsampler()
    req = make_request(height=64, width=48, extra_params={"enhance_prompt": True})
    req.prompt = ["a red fox"]
    negative_prompt = None if cls.flow_map else "blurry"
    req.params.negative_prompt = negative_prompt

    pipeline.prepare_request(req)
    assert upsampler.calls == [("a red fox", [])]
    assert req.prompt == [CAPTION]
    pipeline.infer(req)
    # The negative prompt is encoded as given.
    assert req.params.negative_prompt == negative_prompt
    expected = [CAPTION] if cls.flow_map else [CAPTION, "blurry"]
    assert pipeline.text_encoder.tokenized == expected


@pytest.mark.cpu_only
def test_without_enhance_prompt_the_prompt_is_encoded_as_given():
    pipeline = cpu_pipeline(Flux3DistilledPipeline)
    pipeline.prompt_upsampler = upsampler = FakeUpsampler()
    req = make_request(height=64, width=48, extra_params={"enhance_prompt": False})
    req.prompt = ["a red fox"]
    pipeline.prepare_request(req)
    pipeline.infer(req)
    assert upsampler.calls == [] and req.prompt == ["a red fox"]
    assert pipeline.text_encoder.tokenized == ["a red fox"]


@pytest.mark.cpu_only
def test_edit_upsamples_from_the_references_as_sent_and_keeps_their_preparation():
    references = [png_bytes(56, 40, seed=0), png_bytes(32, 48, seed=1)]
    plain = make_request(*references)
    bare_pipeline().prepare_request(plain)

    pipeline = bare_pipeline()
    pipeline.prompt_upsampler = upsampler = FakeUpsampler()
    req = make_request(*references, extra_params={"enhance_prompt": True})
    pipeline.prepare_request(req)
    assert upsampler.calls == [("edit this image", references)]
    assert req.prepared_inputs["references"].shapes == plain.prepared_inputs["references"].shapes
    assert (req.params.height, req.params.width) == (plain.params.height, plain.params.width)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "references, prompt, message",
    [
        pytest.param([b"not an image"], ["edit"], "Unable to decode", id="undecodable"),
        pytest.param(
            [png_bytes(32, 32, seed) for seed in range(MAX_REFERENCES + 1)],
            ["edit"],
            "at most 10 reference images",
            id="too_many",
        ),
        pytest.param([], ["a", "b"], "one prompt per request, got 2", id="two_prompts"),
    ],
)
def test_requests_the_upsampler_cannot_take_fail_before_it_runs(references, prompt, message):
    pipeline = bare_pipeline()
    pipeline.prompt_upsampler = upsampler = FakeUpsampler()
    req = make_request(*references, extra_params={"enhance_prompt": True})
    req.prompt = prompt
    with pytest.raises(ValueError, match=message) as error:
        pipeline.prepare_request(req)
    assert upsampler.calls == [] and req.prompt == prompt
    assert pipeline.classify_request_failure(error.value) == "client"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "cls, field, value, message",
    [
        pytest.param(
            Flux3DistilledPipeline,
            "negative_prompt",
            "blurry",
            "takes no negative prompt",
            id="klein_negative",
        ),
        pytest.param(
            Flux3DistilledPipeline,
            "guidance_scale",
            3.5,
            "omit guidance_scale",
            id="klein_guidance",
        ),
        pytest.param(Flux3Pipeline, "height", 72, "multiples of", id="size"),
        pytest.param(Flux3Pipeline, "num_inference_steps", 0, "must be positive", id="steps0"),
    ],
)
def test_requests_forward_would_reject_fail_before_the_upsampler_runs(cls, field, value, message):
    pipeline = bare_pipeline(cls)
    pipeline.prompt_upsampler = upsampler = FakeUpsampler()
    req = make_request(height=64, width=64, extra_params={"enhance_prompt": True})
    setattr(req.params, field, value)
    with pytest.raises(ValueError, match=message) as error:
        pipeline.prepare_request(req)
    assert upsampler.calls == []
    assert pipeline.classify_request_failure(error.value) == "client"


@pytest.mark.cpu_only
def test_sequence_parallel_token_counts_are_checked_before_the_upsampler_runs():
    mapping = SimpleNamespace(seq_size=2, cfg_size=1)
    pipeline = bare_pipeline(config=config_stub(visual_gen_mapping=mapping))
    pipeline.prompt_upsampler = upsampler = FakeUpsampler()
    # An 80 x 80 reference has 25 tokens, which two ranks cannot split; the target has 4096.
    req = make_request(
        png_bytes(80, 80), height=1024, width=1024, extra_params={"enhance_prompt": True}
    )
    with pytest.raises(ValueError, match="25 reference tokens") as error:
        pipeline.prepare_request(req)
    assert upsampler.calls == []
    assert pipeline.classify_request_failure(error.value) == "client"


@pytest.mark.cpu_only
def test_reference_over_200_to_1_is_a_client_error_before_generation():
    pipeline = bare_pipeline()
    pipeline.prompt_upsampler = upsampler = recording_upsampler()
    req = make_request(png_bytes(4020, 20), extra_params={"enhance_prompt": True})
    with pytest.raises(ValueError, match="exceeds 200:1") as error:
        pipeline.prepare_request(req)
    assert upsampler.model.calls == []
    assert pipeline.classify_request_failure(error.value) == "client"


@pytest.mark.cpu_only
def test_prompt_over_the_token_limit_is_a_client_error_before_generation(monkeypatch):
    # The fake chat template has 4 tokens.
    monkeypatch.setattr(prompt_upsampler, "MAX_PROMPT_TOKENS", 3)
    pipeline = bare_pipeline()
    pipeline.prompt_upsampler = upsampler = recording_upsampler()
    req = make_request(extra_params={"enhance_prompt": True})
    with pytest.raises(ValueError, match="at most 3 prompt tokens") as error:
        pipeline.prepare_request(req)
    assert upsampler.model.calls == []
    assert pipeline.classify_request_failure(error.value) == "client"


def _prepare_on_two_ranks(rank: int, init_file: str, results_dir: str, fail: bool) -> None:
    """Spawn target: prepare one enhanced request on each of two gloo ranks."""
    # Containers often have hostnames that don't resolve to a usable interface; pin gloo to
    # loopback or its rendezvous hangs.
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        pipeline = bare_pipeline()
        error = ValueError("no caption") if fail else None
        pipeline.prompt_upsampler = upsampler = FakeUpsampler(f"caption of rank {rank}", error)
        req = make_request(extra_params={"enhance_prompt": True})
        try:
            pipeline.prepare_request(req)
            outcome = {"prompt": req.prompt}
        except ValueError as exc:
            outcome = {"error": str(exc)}
        outcome["calls"] = len(upsampler.calls)
    finally:
        torch.distributed.destroy_process_group()
    Path(results_dir, f"rank{rank}.json").write_text(json.dumps(outcome))


@pytest.mark.cpu_only
@pytest.mark.parametrize("fail", [False, True], ids=["captions_differ", "rank0_fails"])
def test_rank_0_upsamples_for_every_rank(tmp_path, fail):
    import torch.multiprocessing as mp

    context = mp.spawn(
        _prepare_on_two_ranks,
        args=(str(tmp_path / "gloo_init"), str(tmp_path), fail),
        nprocs=2,
        join=False,
    )
    # ``ProcessContext.join`` returns False while any child still runs, so it is polled.
    deadline = time.monotonic() + 240
    converged = False
    while time.monotonic() < deadline:
        if context.join(timeout=deadline - time.monotonic()):
            converged = True
            break
    if not converged:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
    assert converged, "the ranks did not converge (hang)"
    rank0, rank1 = (json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1))
    if fail:
        assert rank0 == {"error": "no caption", "calls": 1}
        assert rank1 == {"error": "[rank 0] no caption", "calls": 0}
    else:
        assert rank0 == {"prompt": ["caption of rank 0"], "calls": 1}
        assert rank1 == {"prompt": ["caption of rank 0"], "calls": 0}


# =============================================================================
# GPU
# =============================================================================


# Files of the Qwen3.5-9B snapshot that the tiny upsampler shares: tokenizer, template, processors.
QWEN3_5_PROCESSOR_FILES = (
    "chat_template.jinja",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


def write_tiny_upsampler(path: Path) -> None:
    """A seeded two-layer Qwen3.5 VLM with the Qwen3.5-9B tokenizer, laid out as the upsampler."""
    from transformers import GenerationConfig, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    checkpoint = Path(get_checkpoint("Qwen3.5-9B"))
    config = json.loads((checkpoint / "config.json").read_text())
    config["text_config"].update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    # Rotary dims: a quarter of head_dim 32, split over (t, h, w).
    config["text_config"]["rope_parameters"]["mrope_section"] = [2, 1, 1]
    config["vision_config"].update(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=64,
        num_position_embeddings=16,
    )
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(Qwen3_5Config(**config)).save_pretrained(path)
    for name in QWEN3_5_PROCESSOR_FILES:
        shutil.copy(checkpoint / name, path / name)
    # The upsampler's EOS tokens. Random weights could stop at once or emit only special tokens,
    # which decode to nothing, so eight tokens are forced and special tokens suppressed.
    added_tokens = json.loads((path / "tokenizer.json").read_text())["added_tokens"]
    GenerationConfig(
        eos_token_id=[248046, 248044],
        min_new_tokens=8,
        suppress_tokens=[token["id"] for token in added_tokens],
    ).save_pretrained(path)
    write_system_prompts(path)


@requires_cuda
def test_tiny_upsampler_writes_the_same_caption_twice(tmp_path):
    write_tiny_upsampler(tmp_path)
    upsampler = Flux3PromptUpsampler.from_pretrained(str(tmp_path), torch.device("cuda"))
    assert upsampler.model.device.type == "cuda"
    assert upsampler.model.dtype == torch.bfloat16

    captions = [upsampler.upsample("a red fox", max_new_tokens=8) for _ in range(2)]
    assert captions[0] and captions[0] == captions[1]
    references = [png_bytes(96, 64), PIL.Image.new("RGBA", (64, 64), (0, 0, 255, 128))]
    edits = [upsampler.upsample("make it blue", references, max_new_tokens=8) for _ in range(2)]
    assert edits[0] and edits[0] == edits[1]
