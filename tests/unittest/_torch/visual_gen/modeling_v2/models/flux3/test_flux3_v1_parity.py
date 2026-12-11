# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU parity of the V2 FLUX.3-klein targets' glue against V1 (``pipeline_flux3``).

* The latent layout, for each target: the reference encode path (VAE latents -> patchify ->
  batch-norm normalize -> tokens and (t, h, w, l) ids, several references), the decode path
  (tokens -> denormalize -> unpatchify -> VAE -> crop -> uint8) and the noise draw are bitwise
  V1's, driven through both pipelines' methods with one stand-in VAE.
* The scheduler: V1's constant-shift Euler scheduler (``flux3_scheduler`` +
  ``set_flux3_timesteps``) against the alpha-shift schedule
  ``alpha * t / (1 + (alpha - 1) * t)`` over ``linspace(1, 0, N + 1)`` with the klein
  checkpoint's ``sampler.alpha = 6.93`` (``variants/nvfp4/config.json``).
* The sm_107 target, which runs V1's computation: its tokenization, prompt encoding and
  guidance checks are V1's; its denoise loop calls the transformer with V1's arguments at every
  step and steps the scheduler as V1 does; its RoPE tables are V1's (plus one prebuilt Prims-TS
  table per stream, bitwise ``rope_table``'s); its BF16 blocks are the ones routing requires.
* The sm_107 target's Klein Base mode, which runs V1 ``Flux3Pipeline``'s computation: its
  guidance resolution, defaults and guidance formula are V1's (bitwise); its ``forward``
  tokenizes and encodes the prompt and the negative prompt (empty when omitted) in V1's order
  and hands ``_denoise`` what V1 hands it; its denoise loop packs one sample per context
  (conditional first), prepares the static streams once, calls the transformer with V1's
  arguments at every step and guides and steps as V1 does; its transformer inputs drop a
  prepared stream's tables as V1's do; its RoPE tables for two packed samples are V1's.
"""

import contextlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3 import routing
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    pipeline as v2_sm107,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1 import (  # noqa: E501
    transformer as transformer_sm107,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_120__tp1 import (  # noqa: E501
    pipeline as v2,
)
from tensorrt_llm._torch.visual_gen.models.flux.pos_embed_flux import FluxPosEmbed
from tensorrt_llm._torch.visual_gen.models.flux3 import fused_gemm_common
from tensorrt_llm._torch.visual_gen.models.flux3 import pipeline_flux3 as v1
from tensorrt_llm._torch.visual_gen.models.flux3.fast_vae import Flux3VAE
from tensorrt_llm._torch.visual_gen.models.flux3.packed import pack
from tensorrt_llm._torch.visual_gen.models.flux3.transformer_flux3 import Flux3Transformer2DModel

pytestmark = pytest.mark.cpu_only

V1 = v1.Flux3DistilledPipeline
V2 = v2.Flux3KleinNvfp4Sm120Tp1Pipeline
V2_SM107 = v2_sm107.Flux3KleinNvfp4Sm107Tp1Pipeline
V1_BASE = v1.Flux3Pipeline
V2_SM107_BASE = v2_sm107.Flux3KleinBaseNvfp4Sm107Tp1Pipeline
DEVICE = torch.device("cpu")


class _LatentDist:
    def __init__(self, mean):
        self._mean = mean

    def mode(self):
        return self._mean


class _StandInVae(nn.Module):
    """A deterministic FP32 stand-in with the AutoencoderKLFlux2 surface the glue reads."""

    def __init__(self, latent_channels: int = 32):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.bn = nn.BatchNorm2d(4 * latent_channels)
        self.bn.running_mean.copy_(torch.randn(4 * latent_channels, generator=g))
        self.bn.running_var.copy_(torch.rand(4 * latent_channels, generator=g) + 0.5)
        self.config = SimpleNamespace(batch_norm_eps=1e-4)
        self.enc = nn.Conv2d(3, latent_channels, 8, stride=8)
        self.dec = nn.ConvTranspose2d(latent_channels, 3, 8, stride=8)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)

    @property
    def dtype(self):
        return torch.float32

    def encode(self, x):
        return SimpleNamespace(latent_dist=_LatentDist(self.enc(x)))

    def decode(self, z, return_dict=False):
        return (torch.tanh(self.dec(z)),)


def _selves(vae, target: str = "sm120"):
    """V1's self with the Diffusers-surface VAE, and the target's: sm_120 holds it behind the
    FLUX 3 VAE interface (``build_flux3_vae``) as ``vae``; sm_107 keeps V1's layout (the
    Diffusers VAE as ``vae``, the mode's runner as ``vae_runner``)."""
    one = SimpleNamespace(vae=vae, device=DEVICE, dtype=torch.bfloat16)
    one.vae_runner = Flux3VAE(vae)  # V1's fp32 VAE mode
    one.transformer = SimpleNamespace(content_channels={"image": 128})
    if target == "sm120":
        two = SimpleNamespace(vae=Flux3VAE(vae), device=DEVICE)
    else:
        two = SimpleNamespace(
            vae=vae, vae_runner=Flux3VAE(vae), device=DEVICE, dtype=torch.bfloat16
        )
    two.transformer = SimpleNamespace(in_channels={"image": 128})
    return one, two


#: Each target's pipeline class, by the name the tests are parametrized with.
_TARGETS = {"sm120": V2, "sm107": V2_SM107}


def _references(count: int):
    g = torch.Generator().manual_seed(count)
    sizes = [(64, 96), (128, 64), (96, 96)][:count]
    images = tuple(torch.rand(1, 3, h, w, generator=g) * 2 - 1 for h, w in sizes)
    return v1.Flux3References(images)


@pytest.mark.parametrize("target", sorted(_TARGETS))
@pytest.mark.parametrize("count", [1, 2, 3])
@torch.inference_mode()
def test_reference_encode_is_bitwise_v1(count, target) -> None:
    one, two = _selves(_StandInVae(), target)
    references = _references(count)
    tokens1, ids1 = V1._encode_references(one, references)
    tokens2, ids2 = _TARGETS[target]._encode_references(two, references)
    assert tokens1.dtype == tokens2.dtype == torch.bfloat16
    assert torch.equal(tokens1.view(torch.int16), tokens2.view(torch.int16))
    assert torch.equal(ids1, ids2)
    # Reference i sits at l = -1 - i.
    assert set(ids2[:, 3].tolist()) == {-1.0 - i for i in range(count)}


@pytest.mark.parametrize("target", sorted(_TARGETS))
@pytest.mark.parametrize("crop", [None, (8, 16, 56, 48)])
@torch.inference_mode()
def test_decode_is_bitwise_v1(crop, target) -> None:
    one, two = _selves(_StandInVae(), target)
    height, width = 64, 96
    g = torch.Generator().manual_seed(1)
    tokens = torch.randn((height // 16) * (width // 16), 128, generator=g).to(torch.bfloat16)
    image1 = V1._decode(one, tokens, height, width, crop)
    image2 = _TARGETS[target]._decode(two, tokens, height, width, crop)
    assert image1.dtype == torch.uint8 and torch.equal(image1, image2)


@pytest.mark.parametrize("target", sorted(_TARGETS))
@pytest.mark.parametrize("size", [(1024, 1024), (2048, 1536)])
def test_noise_and_ids_are_bitwise_v1(size, target) -> None:
    one, two = _selves(_StandInVae(), target)
    latents1, ids1 = V1._prepare_latents(one, *size, seed=0)
    latents2, ids2 = _TARGETS[target]._prepare_latents(two, *size, seed=0)
    assert torch.equal(latents1.view(torch.int16), latents2.view(torch.int16))
    assert torch.equal(ids1, ids2)


# --- Scheduler ----------------------------------------------------------------------------------

#: The klein checkpoint's variants/nvfp4/config.json sampler.alpha; V1 hard-codes the same value
#: as SCHEDULER_SHIFT.
KLEIN_ALPHA = 6.93


def _alpha_shift_sigmas(steps: int, alpha: float) -> torch.Tensor:
    """Sigmas of the alpha-shift schedule: ``alpha * t / (1 + (alpha - 1) * t)``, t from 1 to 0."""
    t = torch.linspace(1.0, 0.0, steps + 1)
    return alpha * t / (1.0 + (alpha - 1.0) * t)


def test_shift_is_the_klein_alpha() -> None:
    assert v1.SCHEDULER_SHIFT == KLEIN_ALPHA


@pytest.mark.parametrize("steps", [1, 2, 4, 16, 50])
def test_sigmas_match_the_alpha_scheduler(steps) -> None:
    scheduler = v1.flux3_scheduler()
    timesteps = v1.set_flux3_timesteps(scheduler, steps, DEVICE)
    alpha_shift = _alpha_shift_sigmas(steps, KLEIN_ALPHA)
    v1_sigmas = scheduler.sigmas.float()
    assert v1_sigmas.shape == alpha_shift.shape
    # The same shifted linear grid; the two compute it in float32 (torch) vs float64 -> float32
    # (numpy) and differ by at most a few float32 ulps.
    torch.testing.assert_close(v1_sigmas, alpha_shift, rtol=0, atol=2e-7)
    assert v1_sigmas[-1] == 0.0 and v1_sigmas[0] == 1.0
    # Timesteps are sigma * 1000 (V2 divides them by 1000 again, as V1's transformer call does).
    torch.testing.assert_close(timesteps.float() / 1000, alpha_shift[:-1], rtol=0, atol=2e-7)
    # The Euler step deltas of the alpha-shift schedule.
    torch.testing.assert_close(v1_sigmas.diff(), alpha_shift.diff(), rtol=0, atol=4e-7)


# --- The sm_107 target: V1's text conditioning, denoise loop and RoPE tables -------------------


class _FakeTokenizer:
    """Character ids, right-padded with 0 to ``max_length`` when asked."""

    def __call__(self, text, return_tensors, truncation, max_length, padding=None, **kwargs):
        ids = [2 + ord(c) % 997 for c in text][:max_length]
        mask = [1] * len(ids)
        if padding == "max_length":
            ids += [0] * (max_length - len(ids))
            mask += [0] * (max_length - len(mask))
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}


class _FakeProcessor:
    tokenizer = _FakeTokenizer()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<user>{messages[0]['content']}<assistant>"


class _FakeTextEncoder:
    """The Qwen3-VL surface V1's prompt encoding reads: ``device``, ``dtype`` and ``model``
    returning 37 hidden states that depend on the ids, the mask and the position ids."""

    device = DEVICE
    dtype = torch.bfloat16

    def __init__(self, hidden: int = 16):
        g = torch.Generator().manual_seed(2)
        self.table = torch.randn(1000, hidden, generator=g)

    def model(self, input_ids, attention_mask, position_ids, output_hidden_states, use_cache):
        x = self.table[input_ids] * attention_mask[..., None] + position_ids[..., None] / 7
        states = [(x * (1 + k / 3)).to(torch.bfloat16) for k in range(37)]
        return SimpleNamespace(hidden_states=states)


@pytest.mark.parametrize("words", [1, 30, 200])
@torch.inference_mode()
def test_sm107_text_conditioning_is_bitwise_v1(words) -> None:
    prompt = " ".join(["a red fox in the snow"] * words)
    one = SimpleNamespace(processor=_FakeProcessor(), text_encoder=_FakeTextEncoder())
    # The target reads ``self.levers``. No lever: the eager stack path, as with
    # TLLM_FLUX3_SM107_LEVERS=none. The default lever, text_rms_norm (the encoder's RMSNorms
    # swapped at load, its CUDA graphs replayed), is checked against V1 on a GPU
    # (flux3_klein_nvfp4__sm_107__tp1/test_flux3_klein_sm107_v1_parity.py).
    two = SimpleNamespace(
        processor=one.processor, text_encoder=one.text_encoder, levers=frozenset()
    )
    ids1, mask1 = V1._tokenize(one, prompt)
    ids2, mask2 = V2_SM107._tokenize(two, prompt)
    assert torch.equal(ids1, ids2) and torch.equal(mask1, mask2)
    assert ids1.shape[1] % v1.TEXT_PAD_MULTIPLE == 0
    context1 = V1._encode_prompt(one, ids1, mask1)
    context2 = V2_SM107._encode_prompt(two, ids2, mask2)
    assert context1.dtype == context2.dtype == torch.bfloat16
    assert torch.equal(context1.view(torch.int16), context2.view(torch.int16))


@pytest.mark.parametrize(
    "guidance_scale,negative_prompt",
    [(None, None), (1.0, None), (3.5, None), (None, "blurry"), (1.0, "")],
)
def test_sm107_guidance_checks_are_v1s(guidance_scale, negative_prompt) -> None:
    def outcome(check):
        try:
            check()
        except ValueError as error:
            return str(error)
        return None

    one = SimpleNamespace(flow_map=True)
    expected = outcome(lambda: V1._resolve_guidance(one, guidance_scale, negative_prompt))
    actual = outcome(lambda: V2_SM107._check_guidance(guidance_scale, negative_prompt))
    assert actual == expected


def test_sm107_default_generation_params_are_v1s() -> None:
    expected = V1.default_generation_params.fget(V1)
    assert V2_SM107.default_generation_params.fget(None) == expected


_CHANNELS = {"image": 128, "image_cond": 128, "text": 64}


class _RecordingTransformer:
    """Stands in for both DiTs: records every call and returns a velocity computed from it."""

    packed_channels = _CHANNELS

    def __init__(self):
        self.calls = []

    def prepare_static_inputs(self, *, layout, timestep=None, **inputs):
        return {
            f"_flux3_{name}_cos": inputs[f"x_{name}_ids"].sum(-1)
            for name, lengths in layout
            if any(lengths)
        }

    def __call__(self, **call):
        self.calls.append(
            {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in call.items()}
        )
        x = call["x_image"].float()
        velocity = x * call["timestep"] - call["target_timestep"] + call["x_text"].float().mean()
        return {"x_image": velocity.to(call["x_image"].dtype)}


def _denoise_inputs(edit: bool):
    g = torch.Generator().manual_seed(3)
    latents = torch.randn(64, 128, generator=g).to(torch.bfloat16)
    latent_ids = v1._prepare_image_ids(8, 8, DEVICE)
    context = torch.randn(80, _CHANNELS["text"], generator=g).to(torch.bfloat16)
    conditioning = None
    if edit:
        conditioning = (
            torch.randn(24, 128, generator=g).to(torch.bfloat16),
            v1._prepare_image_ids(4, 6, DEVICE, l_coord=-1),
        )
    return latents, latent_ids, context, conditioning


@pytest.mark.parametrize("steps", [1, 4])
@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
@torch.inference_mode()
def test_sm107_denoise_calls_the_transformer_as_v1(edit, steps) -> None:
    latents, latent_ids, context, conditioning = _denoise_inputs(edit)

    one = SimpleNamespace(
        transformer=_RecordingTransformer(),
        scheduler=v1.flux3_scheduler(),
        device=DEVICE,
        flow_map=True,
        rank=0,
        cache_accelerator=None,
        _profile_denoise_steps=enumerate,
    )
    one._guide = lambda *args: V1._guide(one, *args)
    two = SimpleNamespace(
        transformer=_RecordingTransformer(),
        scheduler=v1.flux3_scheduler(),
        device=DEVICE,
        _profile_denoise_steps=enumerate,
    )
    expected = V1._denoise(one, latents, latent_ids, [context], conditioning, steps, 1.0, False)
    actual = V2_SM107._denoise(two, latents, latent_ids, context, conditioning, steps)

    assert len(one.transformer.calls) == len(two.transformer.calls) == steps
    for step, (call1, call2) in enumerate(zip(one.transformer.calls, two.transformer.calls)):
        assert list(call1) == list(call2), f"step {step}"
        for key, value in call1.items():
            if isinstance(value, torch.Tensor):
                other = call2[key]
                assert value.dtype == other.dtype and value.shape == other.shape, (step, key)
                assert torch.equal(value, other), (step, key)
            else:
                assert value == call2[key], (step, key)
    assert expected.dtype == actual.dtype
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
def test_sm107_rope_tables_are_v1s(edit) -> None:
    latents, latent_ids, context, conditioning = _denoise_inputs(edit)
    sample = {"image": (latents, latent_ids), "text": (context, v1._prepare_text_ids(80, DEVICE))}
    if conditioning is not None:
        sample["image_cond"] = conditioning
    inputs = pack([sample], _CHANNELS).kwargs()
    layout = inputs.pop("layout")
    pos_embed = FluxPosEmbed(theta=10000, axes_dim=[32, 32, 32, 32])

    model = Flux3Transformer2DModel
    reference = SimpleNamespace(
        pos_embed=pos_embed,
        sharder=SimpleNamespace(is_active=False, size=1),
        _joint_chunks=model._joint_chunks,
    )
    reference._shard_packed = lambda *args: model._shard_packed(reference, *args)
    reference._local_layout = lambda *args: model._local_layout(reference, *args)
    expected = model._packed_positions(reference, inputs, layout)

    target = transformer_sm107.Flux3KleinTransformer
    actual = target.prepare_static_inputs(
        SimpleNamespace(
            pos_embed=pos_embed, _joint_chunks=target._joint_chunks, levers=frozenset()
        ),
        layout=layout,
        **inputs,
    )
    # The target adds one prebuilt Prims-TS RoPE table per stream (``_flux3_<stream>_ropetab``);
    # every other entry is V1's, in V1's order.
    suffix = "_" + transformer_sm107.ROPE_TABLE_KEY
    tables = {key: value for key, value in actual.items() if key.endswith(suffix)}
    assert [key for key in actual if key not in tables] == list(expected)
    for key, value in expected.items():
        assert actual[key].dtype == value.dtype and torch.equal(actual[key], value), key
    streams = [name for name, lengths in layout if any(lengths)] + ["joint"]
    assert sorted(tables) == sorted(f"_flux3_{name}{suffix}" for name in streams)
    for name in streams:
        cos, sin = expected[f"_flux3_{name}_cos"], expected[f"_flux3_{name}_sin"]
        x = torch.empty(1, cos.numel() // 128, 128)
        table = tables[f"_flux3_{name}{suffix}"]
        # The table every NVFP4 block call builds from (cos, sin) on the stock path.
        reference = fused_gemm_common.rope_table(x, cos, sin)
        assert table.dtype == torch.float32 and table.is_contiguous(), name
        assert table.shape == reference.shape, name
        assert torch.equal(table, reference), name


def test_sm107_bf16_blocks_are_the_routed_layout() -> None:
    blocks = (
        {f"content_mode_blocks.image.{i}" for i in transformer_sm107.BF16_IMAGE_BLOCKS}
        | {f"single_blocks.{i}" for i in transformer_sm107.BF16_SINGLE_BLOCKS}
        | {f"txt_mode_blocks.{i}" for i in range(5)}
    )
    assert blocks == routing._BF16_BLOCKS


# --- The sm_107 target's Klein Base mode: V1 Flux3Pipeline's guidance and denoise loop -------


@pytest.mark.parametrize(
    "guidance_scale,negative_prompt",
    [
        (None, None),
        (1.0, None),
        (3.5, None),
        (None, "blurry"),
        (1.0, "blurry"),
        (1.0, ""),
        (7.0, "low quality"),
    ],
)
def test_sm107_base_guidance_is_v1s(guidance_scale, negative_prompt, monkeypatch) -> None:
    warnings = []
    # V1 and the target log through the one TRT-LLM logger.
    assert v2_sm107.logger is v1.logger
    monkeypatch.setattr(v1.logger, "warning", lambda *message: warnings.append(message))
    one = SimpleNamespace(flow_map=False, default_guidance_scale=V1_BASE.default_guidance_scale)
    expected = V1_BASE._resolve_guidance(one, guidance_scale, negative_prompt)
    expected_warnings, warnings[:] = list(warnings), []
    actual = V2_SM107_BASE._resolve_guidance(guidance_scale, negative_prompt)
    assert actual == expected
    assert warnings == expected_warnings


def test_sm107_base_default_generation_params_are_v1s() -> None:
    expected = V1_BASE.default_generation_params.fget(V1_BASE)
    assert expected["num_inference_steps"] == 50 and expected["guidance_scale"] == 3.5
    assert V2_SM107_BASE.default_generation_params.fget(None) == expected


@pytest.mark.parametrize("guidance_scale", [1.0, 3.5, 7.25])
@pytest.mark.parametrize("num_samples", [1, 2])
def test_sm107_base_guide_is_v1s(num_samples, guidance_scale) -> None:
    g = torch.Generator().manual_seed(6)
    prediction = torch.randn(num_samples * 64, 128, generator=g).to(torch.bfloat16)
    expected = V1_BASE._guide(SimpleNamespace(), prediction, num_samples, guidance_scale, False)
    actual = V2_SM107_BASE._guide(prediction, num_samples, guidance_scale)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    if num_samples == 2:
        # Conditional first, then unconditional: uncond + scale * (cond - uncond).
        conditional, unconditional = prediction[:64], prediction[64:]
        formula = unconditional + guidance_scale * (conditional - unconditional)
        assert torch.equal(actual.view(torch.int16), formula.view(torch.int16))
    else:
        assert actual is prediction


class _Timer:
    """The ``CudaPhaseTimer`` surface ``forward`` calls, without CUDA events."""

    def mark_pre_start(self) -> None:
        pass

    mark_denoise_start = mark_post_start = mark_end = mark_pre_start

    def fill(self, output):
        return output


def _forward_self(record: dict) -> SimpleNamespace:
    """The helpers both Klein Base ``forward``s call, recording the prompts they tokenize and
    what they hand ``_denoise``."""

    def tokenize(text):
        record["prompts"].append(text)
        ids = torch.tensor([[2 + ord(c) % 97 for c in "<s>" + text]])
        return ids, torch.ones_like(ids)

    def denoise(latents, latent_ids, contexts, conditioning, steps, guidance, *cfg_parallel):
        record["denoise"] = (contexts, conditioning, steps, guidance)
        record["cfg_parallel"] = cfg_parallel
        return latents

    return SimpleNamespace(
        _prepare_references=lambda image, height, width: (None, height or 64, width or 64),
        validate_resolution=lambda height, width, num_frames: None,
        _tokenize=tokenize,
        _encode_prompt=lambda ids, mask: (ids[..., None] / 7.0).expand(-1, -1, 4),
        _prepare_latents=lambda height, width, seed: (torch.zeros(16, 8), torch.zeros(16, 4)),
        _temporarily_disable_cuda_graphs=lambda disable: contextlib.nullcontext(),
        _denoise=denoise,
        decode_latents=lambda latents, decode: latents,
        rank=1,
        device=DEVICE,
        dtype=torch.bfloat16,
        levers=frozenset(),
    )


@pytest.mark.parametrize(
    "guidance_scale,negative_prompt,steps",
    [
        (None, None, None),
        (None, "blurry", None),
        (1.0, "blurry", 3),
        (1.0, None, 3),
        (7.0, "", 2),
        (3.5, "low quality", 50),
    ],
)
def test_sm107_base_forward_hands_denoise_v1s_samples(
    guidance_scale, negative_prompt, steps, monkeypatch
) -> None:
    for module in (v1, v2_sm107):
        monkeypatch.setattr(module, "CudaPhaseTimer", _Timer)
        monkeypatch.setattr(
            module,
            "prims_ts",
            SimpleNamespace(autotune_context=lambda device: contextlib.nullcontext()),
        )
    record1, record2 = {"prompts": []}, {"prompts": []}
    one = _forward_self(record1)
    one.flow_map = False
    one.default_num_inference_steps = V1_BASE.default_num_inference_steps
    one.default_guidance_scale = V1_BASE.default_guidance_scale
    one.pipeline_config = SimpleNamespace(visual_gen_mapping=None)
    one._check_token_counts = lambda token_counts: None
    one._resolve_guidance = lambda *args: V1_BASE._resolve_guidance(one, *args)
    one._cfg_samples = lambda *args: V1_BASE._cfg_samples(one, *args)
    two = _forward_self(record2)
    two._resolve_guidance = V2_SM107_BASE._resolve_guidance

    request = dict(
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        seed=0,
    )
    V1_BASE.forward(one, "a red fox", **request)
    V2_SM107_BASE.forward(two, "a red fox", **request)

    # The conditional prompt first, then (with guidance) the negative prompt or "".
    assert record2["prompts"] == record1["prompts"]
    guided = guidance_scale is None or guidance_scale != 1.0
    assert record2["prompts"] == ["a red fox"] + ([negative_prompt or ""] if guided else [])
    contexts1, conditioning1, steps1, guidance1 = record1["denoise"]
    contexts2, conditioning2, steps2, guidance2 = record2["denoise"]
    assert len(contexts1) == len(contexts2) == len(record1["prompts"])
    for context1, context2 in zip(contexts1, contexts2):
        assert context1.dtype == context2.dtype == torch.bfloat16
        assert torch.equal(context1.view(torch.int16), context2.view(torch.int16))
    assert conditioning1 is None and conditioning2 is None
    assert steps2 == steps1 == (steps or 50)
    assert guidance2 == guidance1
    assert record1["cfg_parallel"] == (False,) and record2["cfg_parallel"] == ()


class _RecordingBaseTransformer(_RecordingTransformer):
    """Stands in for both Klein Base DiTs: prepares the text and reference streams once (a
    function of their tokens), as V1's does without a flow map, records every call and returns
    a velocity per sample that depends on that sample's prepared text, so the guidance mixes
    two different halves."""

    def prepare_static_inputs(self, *, layout, timestep=None, **inputs):
        self.static_inputs = {"layout": layout, **inputs}
        prepared = {}
        for name, lengths in layout:
            if not any(lengths):
                continue
            ids = inputs[f"x_{name}_ids"].sum(-1)
            prepared[f"_flux3_{name}_cos"] = ids
            prepared[f"_flux3_{name}_sin"] = ids + 1
        for name, lengths in layout:
            if name != "image" and any(lengths):
                tokens = inputs[f"x_{name}"].float()
                prepared[f"_flux3_{name}_tokens"] = tokens * 2 + 1
                prepared[f"_flux3_{name}_single_shift"] = tokens.sum(-1)
        return prepared

    def __call__(self, **call):
        self.calls.append(
            {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in call.items()}
        )
        lengths = dict(call["layout"])
        text = call["_flux3_text_tokens"].split(list(lengths["text"]))
        bias = torch.cat([chunk.mean().reshape(1) for chunk in text])
        rows = torch.tensor(lengths["image"])
        x = call["x_image"].float()
        velocity = x * call["timestep"] + bias.repeat_interleave(rows)[:, None]
        if "_flux3_image_cond_tokens" in call:
            velocity = velocity + call["_flux3_image_cond_tokens"].mean()
        return {"x_image": velocity.to(call["x_image"].dtype)}


def _contexts(text_lengths):
    g = torch.Generator().manual_seed(4)
    return [
        torch.randn(length, _CHANNELS["text"], generator=g).to(torch.bfloat16)
        for length in text_lengths
    ]


def _assert_same_calls(calls1, calls2) -> None:
    assert len(calls1) == len(calls2)
    for step, (call1, call2) in enumerate(zip(calls1, calls2)):
        assert list(call1) == list(call2), f"step {step}"
        for key, value in call1.items():
            if isinstance(value, torch.Tensor):
                other = call2[key]
                assert value.dtype == other.dtype and value.shape == other.shape, (step, key)
                assert torch.equal(value, other), (step, key)
            else:
                assert value == call2[key], (step, key)


@pytest.mark.parametrize(
    "guidance_scale,text_lengths",
    [(3.5, (80, 160)), (3.5, (80, 80)), (1.0, (80,))],
    ids=["cfg-unequal", "cfg-equal", "no-cfg"],
)
@pytest.mark.parametrize("steps", [1, 4])
@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
@torch.inference_mode()
def test_sm107_base_denoise_calls_the_transformer_as_v1(
    edit, steps, guidance_scale, text_lengths
) -> None:
    latents, latent_ids, _, conditioning = _denoise_inputs(edit)
    contexts = _contexts(text_lengths)

    one = SimpleNamespace(
        transformer=_RecordingBaseTransformer(),
        scheduler=v1.flux3_scheduler(),
        device=DEVICE,
        flow_map=False,
        rank=0,
        cache_accelerator=None,
        _profile_denoise_steps=enumerate,
    )
    one._guide = lambda *args: V1_BASE._guide(one, *args)
    two = SimpleNamespace(
        transformer=_RecordingBaseTransformer(),
        scheduler=v1.flux3_scheduler(),
        device=DEVICE,
        _profile_denoise_steps=enumerate,
        _guide=V2_SM107_BASE._guide,
    )
    args = (latents, latent_ids, contexts, conditioning, steps, guidance_scale)
    expected = V1_BASE._denoise(one, *args, False)
    actual = V2_SM107_BASE._denoise(two, *args)

    # One packed sample per context, conditional first, each with the edit's references.
    static1, static2 = one.transformer.static_inputs, two.transformer.static_inputs
    assert list(static1) == list(static2)
    for key, value in static1.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, static2[key]), key
        else:
            assert value == static2[key], key
    assert len(dict(static2["layout"])["image"]) == len(contexts)
    assert len(one.transformer.calls) == steps
    _assert_same_calls(one.transformer.calls, two.transformer.calls)
    for call in two.transformer.calls:
        # The prepared streams replace their tokens and tables; only the image stream is raw.
        assert "x_text" not in call and "_flux3_text_cos" not in call
        assert "target_timestep" not in call
        assert call["x_image"].shape[0] == len(contexts) * latents.shape[0]
    assert expected.dtype == actual.dtype
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))


@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
def test_sm107_base_transformer_inputs_are_v1s(edit) -> None:
    latents, latent_ids, _, conditioning = _denoise_inputs(edit)
    samples = []
    for context in _contexts((80, 160)):
        sample = {
            "image": (latents, latent_ids),
            "text": (context, v1._prepare_text_ids(context.shape[0], DEVICE)),
        }
        if conditioning is not None:
            sample["image_cond"] = conditioning
        samples.append(sample)
    inputs = pack(samples, _CHANNELS).kwargs()
    prepared = _RecordingBaseTransformer().prepare_static_inputs(**inputs)
    expected = v1._transformer_inputs(inputs, prepared)
    actual = v2_sm107._base_transformer_inputs(inputs, prepared)
    assert list(actual) == list(expected)
    assert all(actual[key] is value for key, value in expected.items())

    # This target's prebuilt Prims-TS tables: a prepared stream's goes with its cos and sin.
    suffix = "_" + transformer_sm107.ROPE_TABLE_KEY
    streams = [name for name, lengths in inputs["layout"] if any(lengths)] + ["joint"]
    tables = {f"_flux3_{name}{suffix}": torch.zeros(1) for name in streams}
    actual = v2_sm107._base_transformer_inputs(inputs, {**prepared, **tables})
    assert [key for key in actual if not key.endswith(suffix)] == list(expected)
    kept = sorted(key for key in actual if key.endswith(suffix))
    assert kept == sorted(f"_flux3_{name}{suffix}" for name in ("image", "joint"))


@pytest.mark.parametrize("text_lengths", [(80, 80), (80, 160)], ids=["equal", "unequal"])
@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "edit"])
def test_sm107_base_rope_tables_are_v1s_for_two_samples(edit, text_lengths) -> None:
    latents, latent_ids, _, conditioning = _denoise_inputs(edit)
    samples = []
    for context in _contexts(text_lengths):
        sample = {
            "image": (latents, latent_ids),
            "text": (context, v1._prepare_text_ids(context.shape[0], DEVICE)),
        }
        if conditioning is not None:
            sample["image_cond"] = conditioning
        samples.append(sample)
    inputs = pack(samples, _CHANNELS).kwargs()
    layout = inputs.pop("layout")
    pos_embed = FluxPosEmbed(theta=10000, axes_dim=[32, 32, 32, 32])

    model = Flux3Transformer2DModel
    reference = SimpleNamespace(
        pos_embed=pos_embed,
        sharder=SimpleNamespace(is_active=False, size=1),
        _joint_chunks=model._joint_chunks,
    )
    reference._shard_packed = lambda *args: model._shard_packed(reference, *args)
    reference._local_layout = lambda *args: model._local_layout(reference, *args)
    expected = model._packed_positions(reference, inputs, layout)

    # Klein Base's prepare_static_inputs starts from the distilled one's tables.
    target = transformer_sm107.Flux3KleinTransformer
    actual = target.prepare_static_inputs(
        SimpleNamespace(
            pos_embed=pos_embed, _joint_chunks=target._joint_chunks, levers=frozenset()
        ),
        layout=layout,
        **inputs,
    )
    suffix = "_" + transformer_sm107.ROPE_TABLE_KEY
    assert [key for key in actual if not key.endswith(suffix)] == list(expected)
    for key, value in expected.items():
        assert actual[key].dtype == value.dtype and torch.equal(actual[key], value), key
    for name in [name for name, lengths in layout if any(lengths)] + ["joint"]:
        cos, sin = expected[f"_flux3_{name}_cos"], expected[f"_flux3_{name}_sin"]
        x = torch.empty(1, cos.numel() // 128, 128)
        reference_table = fused_gemm_common.rope_table(x, cos, sin)
        assert torch.equal(actual[f"_flux3_{name}{suffix}"], reference_table), name
