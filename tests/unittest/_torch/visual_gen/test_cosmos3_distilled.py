# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Cosmos3 sampling policy (base vs distilled checkpoints)
and its pipeline wiring: scheduler loading, recipe validation, generation
defaults, mode resolution, and the guidance-1.0 denoise-loop contract."""

import dataclasses
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
import torch
from cosmos3_fixtures import bare_resolver, write_checkpoint_files
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

from tensorrt_llm._torch.visual_gen.models.cosmos3.defaults import COSMOS3_DEFAULTS
from tensorrt_llm._torch.visual_gen.models.cosmos3.parameter_resolver import (
    CONFIG_FILE,
    MODEL_INDEX_FILE,
    SCHEDULER_FILE,
    RequestParameters,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 import (
    Cosmos3OmniMoTPipeline,
    _validate_request_compatibility,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.sampling import (
    DISTILLED_GUIDANCE_SCALE,
    Cosmos3SamplingPolicy,
    SamplingSchedule,
    load_scheduler,
    resolve_sampling_schedule,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import QWEN3_RECIPE
from tensorrt_llm._torch.visual_gen.pipeline_registry import PIPELINE_REGISTRY, AutoPipeline
from tensorrt_llm._torch.visual_gen.profiler import VisualGenProfiler
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = [pytest.mark.cosmos3, pytest.mark.usefixtures("disable_cosmos3_guardrails")]

QWEN3_VIDEO_DEFAULTS = COSMOS3_DEFAULTS["base"]["video"]
QWEN3_IMAGE_DEFAULTS = COSMOS3_DEFAULTS["base"]["image"]

# The relevant subset of the 4-Step checkpoint's scheduler config
# (values verbatim; keys unrelated to distilled detection omitted).
DISTILLED_SIGMAS = (1.0, 0.9375, 0.8333333333333334, 0.625)
DISTILLED_SCHEDULER_CONFIG = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "stochastic_sampling": True,
    "use_karras_sigmas": False,
    "fixed_step_requires_explicit_sigmas": True,
    "fixed_step_sampler_config": {
        "sample_type": "sde",
        "t_list": list(DISTILLED_SIGMAS),
    },
}

UNIPC_SCHEDULER_CONFIG = {
    "_class_name": "UniPCMultistepScheduler",
    "num_train_timesteps": 1000,
    "flow_shift": 1.0,
    "prediction_type": "flow_prediction",
    "use_flow_sigmas": True,
    "solver_order": 2,
}

SKIP_NON_SCHEDULER = ["text_tokenizer", "tokenizer", "vae", "sound_tokenizer"]


def _write_scheduler_config(checkpoint_dir: Path, config: dict) -> None:
    write_checkpoint_files(checkpoint_dir, {SCHEDULER_FILE: config}, vae=True)


def _write_trained_config(checkpoint_dir: Path, use_system_prompt: Optional[bool]) -> None:
    """The training config's prompt flag; ``None`` writes a config without it."""
    vlm_config = {} if use_system_prompt is None else {"use_system_prompt": use_system_prompt}
    write_checkpoint_files(
        checkpoint_dir, {CONFIG_FILE: {"model": {"config": {"vlm_config": vlm_config}}}}
    )


def _load_scheduler(pipeline: Cosmos3OmniMoTPipeline, checkpoint_dir: Path) -> None:
    """Load the checkpoint's settings and its scheduler, in the loader's order."""
    pipeline._read_checkpoint_settings(str(checkpoint_dir))
    pipeline.load_standard_components(
        str(checkpoint_dir), torch.device("cpu"), skip_components=SKIP_NON_SCHEDULER
    )


# The schedule every request on a distilled checkpoint resolves to.
_FIXED = SamplingSchedule(grid="fixed", flow_shift=1.0)


def _distilled_policy() -> Cosmos3SamplingPolicy:
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(DISTILLED_SCHEDULER_CONFIG)
    return Cosmos3SamplingPolicy.from_scheduler(scheduler, fixed_sigmas=DISTILLED_SIGMAS)


def _base_scheduler() -> UniPCMultistepScheduler:
    return UniPCMultistepScheduler.from_config(UNIPC_SCHEDULER_CONFIG)


def _base_policy() -> Cosmos3SamplingPolicy:
    return Cosmos3SamplingPolicy.from_scheduler(_base_scheduler())


def _bare_pipeline(**attrs) -> Cosmos3OmniMoTPipeline:
    """A pipeline instance without heavyweight ``__init__``. ``default_use_system_prompt``
    goes into the resolver, as the checkpoint would put it; the resolver sees the distilled
    schedule of ``sampling``."""
    pipeline = object.__new__(Cosmos3OmniMoTPipeline)
    defaults = dict(
        _device=torch.device("cpu"),
        audio_gen=False,
        action_gen=False,
        has_action_weights=False,
        sampling=Cosmos3SamplingPolicy(),
        family=QWEN3_RECIPE.name,
        use_native_flow_schedule=False,
    )
    defaults.update(attrs)
    defaults.setdefault("_scheduler_cache", {})
    defaults.setdefault("_base_scheduler", defaults.get("scheduler"))
    use_system_prompt = defaults.pop("default_use_system_prompt", False)
    sigmas = getattr(defaults["sampling"], "fixed_sigmas", None)
    defaults.setdefault(
        "resolver",
        bare_resolver(
            defaults["family"],
            fixed_sigmas=sigmas,
            use_system_prompt=use_system_prompt,
        ),
    )
    for key, value in defaults.items():
        setattr(pipeline, key, value)
    return pipeline


def _fake_request(output_type: str = "video", **param_overrides) -> SimpleNamespace:
    """A DiffusionRequest look-alike carrying executor-merged params.

    Mirrors ``_merge_defaults``: mode-independent defaults are written in and
    then un-marked in ``model_fields_set``, so only ``param_overrides`` count
    as caller-supplied. Use ``_merged_request`` for values that arrived from
    the pipeline's default table rather than from the caller.
    """
    params = VisualGenParams(
        num_frames=QWEN3_VIDEO_DEFAULTS["num_frames"],
        max_sequence_length=QWEN3_VIDEO_DEFAULTS["max_sequence_length"],
        frame_rate=QWEN3_VIDEO_DEFAULTS["frame_rate"],
        seed=0,
        extra_params={"output_type": output_type},
    )
    # ``seed`` is materialized by generate(), not merged, so it stays marked.
    for key in ("num_frames", "max_sequence_length", "frame_rate"):
        params.model_fields_set.discard(key)
    for key, value in param_overrides.items():
        setattr(params, key, value)
    return SimpleNamespace(prompt="x", params=params)


def _merged_request(output_type: str = "video", **merged) -> SimpleNamespace:
    """Like ``_fake_request``, but the values arrive as executor-merged
    pipeline defaults (present, yet not marked caller-supplied)."""
    req = _fake_request(output_type, **merged)
    for key in merged:
        req.params.model_fields_set.discard(key)
    return req


class TestSchedulerLoading:
    def test_flow_match_declared(self, tmp_path):
        _write_scheduler_config(tmp_path, DISTILLED_SCHEDULER_CONFIG)
        assert isinstance(load_scheduler(str(tmp_path)), FlowMatchEulerDiscreteScheduler)

    def test_unipc_declared(self, tmp_path):
        _write_scheduler_config(tmp_path, UNIPC_SCHEDULER_CONFIG)
        assert isinstance(load_scheduler(str(tmp_path)), UniPCMultistepScheduler)

    def test_missing_class_name_defaults_to_unipc(self, tmp_path):
        config = {k: v for k, v in UNIPC_SCHEDULER_CONFIG.items() if k != "_class_name"}
        _write_scheduler_config(tmp_path, config)
        assert isinstance(load_scheduler(str(tmp_path)), UniPCMultistepScheduler)

    def test_unknown_class_name_raises(self, tmp_path):
        """Silently substituting UniPC for an unknown declared scheduler would
        sample the checkpoint with the wrong integrator."""
        _write_scheduler_config(tmp_path, {**UNIPC_SCHEDULER_CONFIG, "_class_name": "DDIM"})
        with pytest.raises(ValueError, match="DDIM"):
            load_scheduler(str(tmp_path))


class TestPolicyFacts:
    def test_is_distilled(self):
        assert _distilled_policy().is_distilled
        assert not _base_policy().is_distilled
        assert not Cosmos3SamplingPolicy().is_distilled

    def test_num_steps(self):
        assert _distilled_policy().num_steps(2) == 4
        assert _base_policy().num_steps(2) == 2

    def test_checkpoint_flow_shift(self):
        assert _base_policy().checkpoint_flow_shift == 1.0
        assert _distilled_policy().checkpoint_flow_shift == 1.0  # no UniPC config

    def test_scheduler_step_kwargs(self):
        generator = torch.Generator().manual_seed(7)
        assert _distilled_policy().scheduler_step_kwargs(generator) == {"generator": generator}
        assert _base_policy().scheduler_step_kwargs(generator) == {}


class TestMalformedRecipeValidation:
    """Only two recipes are valid; everything else must fail at load."""

    @pytest.mark.parametrize("broken_fixed_step", [None, {}, {"t_list": []}])
    def test_required_sigmas_missing_raises(self, tmp_path, broken_fixed_step):
        """Through the checkpoint files: every shape of a missing ``t_list`` resolves to
        no fixed sigmas, which a scheduler that requires them rejects at load."""
        config = {k: v for k, v in DISTILLED_SCHEDULER_CONFIG.items()}
        config.pop("fixed_step_sampler_config")
        if broken_fixed_step is not None:
            config["fixed_step_sampler_config"] = broken_fixed_step
        _write_scheduler_config(tmp_path, config)
        _write_trained_config(tmp_path, False)
        pipeline = _bare_pipeline(resolver=None)
        pipeline._read_checkpoint_settings(str(tmp_path))
        assert pipeline.resolver.config().sampling.fixed_sigmas is None

        with pytest.raises(ValueError, match="fixed_step_requires_explicit_sigmas"):
            pipeline.load_standard_components(
                str(tmp_path), torch.device("cpu"), skip_components=SKIP_NON_SCHEDULER
            )

    def test_diffusers_retains_unexpected_config_keys(self):
        """Canary: the policy reads keys diffusers does not know from ``scheduler.config``.
        If an upgrade drops unknown keys, the malformed-recipe checks stop firing."""
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(DISTILLED_SCHEDULER_CONFIG)
        assert isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
        assert scheduler.config["fixed_step_requires_explicit_sigmas"] is True
        assert scheduler.config["fixed_step_sampler_config"]["sample_type"] == "sde"
        assert scheduler.config["stochastic_sampling"] is True

    def test_t_list_on_unipc_raises(self):
        """UniPC cannot honor the distilled policy (no seeded step noise,
        no baked-in guidance) even though its set_timesteps accepts sigmas."""
        config = {
            **UNIPC_SCHEDULER_CONFIG,
            "fixed_step_sampler_config": DISTILLED_SCHEDULER_CONFIG["fixed_step_sampler_config"],
        }
        scheduler = UniPCMultistepScheduler.from_config(config)

        with pytest.raises(ValueError, match="Unsupported Cosmos3 sampling recipe"):
            Cosmos3SamplingPolicy.from_scheduler(scheduler, fixed_sigmas=DISTILLED_SIGMAS)

    def test_unipc_with_declared_requirement_but_no_sigmas_raises(self):
        config = {**UNIPC_SCHEDULER_CONFIG, "fixed_step_requires_explicit_sigmas": True}
        scheduler = UniPCMultistepScheduler.from_config(config)

        with pytest.raises(ValueError, match="fixed_step_requires_explicit_sigmas"):
            Cosmos3SamplingPolicy.from_scheduler(scheduler)

    def test_unipc_with_flag_and_sigmas_gets_unsupported_error(self):
        config = {
            **UNIPC_SCHEDULER_CONFIG,
            "fixed_step_requires_explicit_sigmas": True,
            "fixed_step_sampler_config": DISTILLED_SCHEDULER_CONFIG["fixed_step_sampler_config"],
        }
        scheduler = UniPCMultistepScheduler.from_config(config)

        with pytest.raises(ValueError, match="Unsupported Cosmos3 sampling recipe"):
            Cosmos3SamplingPolicy.from_scheduler(scheduler, fixed_sigmas=DISTILLED_SIGMAS)

    def test_flow_match_without_sigmas_raises(self):
        config = {k: v for k, v in DISTILLED_SCHEDULER_CONFIG.items()}
        config.pop("fixed_step_sampler_config")
        config.pop("fixed_step_requires_explicit_sigmas")
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)

        with pytest.raises(ValueError, match="Unsupported Cosmos3 sampling recipe"):
            Cosmos3SamplingPolicy.from_scheduler(scheduler)

    @pytest.mark.parametrize("stochastic", [False, "absent"])
    def test_non_stochastic_fixed_schedule_raises(self, stochastic):
        """The distilled policy assumes SDE noise every step (seeded generator);
        an ODE fixed-step recipe must not silently load as distilled."""
        config = dict(DISTILLED_SCHEDULER_CONFIG)
        if stochastic == "absent":
            config.pop("stochastic_sampling")  # diffusers defaults it to False
        else:
            config["stochastic_sampling"] = stochastic
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)

        with pytest.raises(ValueError, match="stochastic_sampling"):
            Cosmos3SamplingPolicy.from_scheduler(scheduler, fixed_sigmas=DISTILLED_SIGMAS)

    def test_declared_non_sde_sample_type_raises(self):
        config = {
            **DISTILLED_SCHEDULER_CONFIG,
            "fixed_step_sampler_config": {
                "sample_type": "ode",
                "t_list": list(DISTILLED_SIGMAS),
            },
        }
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)

        with pytest.raises(ValueError, match="sample_type"):
            Cosmos3SamplingPolicy.from_scheduler(scheduler, fixed_sigmas=DISTILLED_SIGMAS)


class TestValidateRequest:
    @pytest.mark.parametrize("steps", [None, 4])
    @pytest.mark.parametrize("guidance", [None, 1, 1.0])
    def test_valid_values_pass(self, steps, guidance):
        _distilled_policy().validate_request(steps, guidance)

    @pytest.mark.parametrize("bad_steps", [1, 10, 35, 50, 100])
    def test_explicit_steps_mismatch_raises(self, bad_steps):
        with pytest.raises(ValueError, match="distilled"):
            _distilled_policy().validate_request(bad_steps, None)

    @pytest.mark.parametrize("bad_guidance", [0.5, 3.5, 6.0, 7.0])
    def test_explicit_guidance_mismatch_raises(self, bad_guidance):
        with pytest.raises(ValueError, match="distilled"):
            _distilled_policy().validate_request(None, bad_guidance)

    def test_base_policy_accepts_anything(self):
        _base_policy().validate_request(17, 5.5)
        _base_policy().validate_request(None, None)


def _resolved(policy, flow_shift):
    return resolve_sampling_schedule(
        policy,
        sigma_grid=None,
        flow_shift=flow_shift,
        mode_flow_shift=1.0,
        mode_use_karras_sigmas=None,
    )


class TestFlowShift:
    def test_unipc_rebuilds_on_change(self):
        policy = _base_policy()
        scheduler = _base_scheduler()

        rebuilt = policy.set_flow_shift(scheduler, _resolved(policy, 3.0))
        assert rebuilt is not scheduler
        assert isinstance(rebuilt, UniPCMultistepScheduler)
        assert float(rebuilt.config["flow_shift"]) == 3.0

    def test_current_shift_read_from_scheduler_config(self):
        """No separate shift-tracking state: a second call with the same target
        on the rebuilt instance is a no-op; restoring rebuilds again."""
        policy = _base_policy()
        rebuilt = policy.set_flow_shift(_base_scheduler(), _resolved(policy, 3.0))
        assert policy.set_flow_shift(rebuilt, _resolved(policy, 3.0)) is rebuilt

        restored = policy.set_flow_shift(rebuilt, _resolved(policy, 1.0))
        assert restored is not rebuilt
        assert float(restored.config.flow_shift) == 1.0

    def test_distilled_is_structural_noop(self):
        policy = _distilled_policy()
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(DISTILLED_SCHEDULER_CONFIG)
        assert policy.set_flow_shift(scheduler, _resolved(policy, None)) is scheduler


class TestSetTimesteps:
    def test_distilled_programs_fixed_sigmas(self):
        policy = _distilled_policy()
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(DISTILLED_SCHEDULER_CONFIG)
        assert isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
        policy.set_timesteps(scheduler, num_inference_steps=4, device="cpu", schedule=_FIXED)
        expected = [s * 1000.0 for s in DISTILLED_SIGMAS]
        assert torch.allclose(scheduler.timesteps.float(), torch.tensor(expected), atol=1e-3)

    def test_base_programs_step_count(self):
        policy = _base_policy()
        scheduler = _base_scheduler()
        schedule = resolve_sampling_schedule(
            policy,
            sigma_grid=None,
            flow_shift=None,
            mode_flow_shift=1.0,
            mode_use_karras_sigmas=None,
        )
        policy.set_timesteps(scheduler, num_inference_steps=7, device="cpu", schedule=schedule)
        assert len(scheduler.timesteps) == 7


class TestStochasticStepDeterminism:
    """The seeded generator must fully determine the SDE noise trajectory."""

    def _run_steps(self, seed):
        policy = _distilled_policy()
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(DISTILLED_SCHEDULER_CONFIG)
        assert isinstance(scheduler, FlowMatchEulerDiscreteScheduler)
        policy.set_timesteps(scheduler, num_inference_steps=4, device="cpu", schedule=_FIXED)
        generator = torch.Generator().manual_seed(seed)
        kwargs = policy.scheduler_step_kwargs(generator)

        latents = torch.zeros(1, 4, 1, 2, 2)
        velocity = torch.full_like(latents, 0.5)
        for t in scheduler.timesteps:
            latents = scheduler.step(velocity, t, latents, return_dict=False, **kwargs)[0]
        return latents

    def test_same_seed_reproduces_sde_trajectory(self):
        assert torch.equal(self._run_steps(seed=123), self._run_steps(seed=123))

    def test_different_seeds_diverge(self):
        assert not torch.equal(self._run_steps(seed=123), self._run_steps(seed=456))


class TestGenerationDefaults:
    def test_distilled_defaults_report_checkpoint_truth(self):
        params = _bare_pipeline(sampling=_distilled_policy()).default_generation_params
        assert params["num_inference_steps"] == 4
        assert params["guidance_scale"] == DISTILLED_GUIDANCE_SCALE
        assert params["height"] == QWEN3_VIDEO_DEFAULTS["height"]
        assert params["num_frames"] == QWEN3_VIDEO_DEFAULTS["num_frames"]

    def test_base_defaults_report_the_video_table(self):
        """The declared defaults are concrete video-mode values, so
        ``VisualGen.default_params`` can show what an unmodified request runs.
        A request in another mode re-resolves them in ``infer()``."""
        params = _bare_pipeline().default_generation_params
        for field in ("height", "width", "num_inference_steps", "guidance_scale"):
            assert params[field] == QWEN3_VIDEO_DEFAULTS[field]
        assert params["num_frames"] == QWEN3_VIDEO_DEFAULTS["num_frames"]
        assert params["max_sequence_length"] == QWEN3_VIDEO_DEFAULTS["max_sequence_length"]
        assert "flow_shift" not in params


class TestInferModeResolution:
    def _captured_forward_kwargs(self, pipeline, req):
        captured = {}
        pipeline.forward = lambda **kwargs: captured.update(kwargs)
        pipeline.infer(req)
        return captured

    def test_video_unset_resolves_to_video_table(self):
        got = self._captured_forward_kwargs(_bare_pipeline(), _fake_request("video"))
        assert got["height"] == QWEN3_VIDEO_DEFAULTS["height"]
        assert got["width"] == QWEN3_VIDEO_DEFAULTS["width"]
        assert got["num_inference_steps"] == QWEN3_VIDEO_DEFAULTS["num_inference_steps"]
        assert got["guidance_scale"] == QWEN3_VIDEO_DEFAULTS["guidance_scale"]

    def test_t2i_unset_resolves_to_t2i_table(self):
        got = self._captured_forward_kwargs(_bare_pipeline(), _fake_request("image"))
        assert got["height"] == QWEN3_IMAGE_DEFAULTS["height"]
        assert got["width"] == QWEN3_IMAGE_DEFAULTS["width"]
        assert got["num_inference_steps"] == QWEN3_IMAGE_DEFAULTS["num_inference_steps"]
        assert got["guidance_scale"] == QWEN3_IMAGE_DEFAULTS["guidance_scale"]

    def test_prompt_sentence_flags_reach_forward_as_the_request_set_them(self):
        """``forward`` resolves an unset flag from the checkpoint's row, so ``infer``
        hands it over unset; a value the request set arrives as set."""
        pipeline = _bare_pipeline()
        specs = pipeline.extra_param_specs
        assert specs["use_duration_template"].default is None
        assert specs["use_resolution_template"].default is None
        assert not {"use_duration_template", "use_resolution_template"} & set(
            pipeline.default_generation_params
        )

        got = self._captured_forward_kwargs(pipeline, _fake_request("video"))
        assert (got["use_duration_template"], got["use_resolution_template"]) == (None, None)
        req = _fake_request("video")
        req.params.extra_params["use_duration_template"] = False
        req.params.extra_params["use_resolution_template"] = True
        got = self._captured_forward_kwargs(pipeline, req)
        assert (got["use_duration_template"], got["use_resolution_template"]) == (False, True)

    def test_explicit_values_pass_through(self):
        req = _fake_request("image", height=512, num_inference_steps=20)
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        assert got["height"] == 512
        assert got["num_inference_steps"] == 20
        assert got["width"] == QWEN3_IMAGE_DEFAULTS["width"]

    def test_action_keeps_every_mode_field_unset(self):
        """Action resolves its own canvas, length, steps, guidance and frame rate
        from the embodiment preset. Filling them from the video table here would run
        every action request at 720p, video length, 35 steps and guidance 6 (CFG on)."""
        req = _fake_request("video", extra_params={"action_mode": "policy"})
        assert req.params.num_frames == QWEN3_VIDEO_DEFAULTS["num_frames"]
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        for field in (
            "height",
            "width",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "frame_rate",
        ):
            assert got[field] is None, field

    def test_action_keeps_an_explicit_length(self):
        req = _fake_request(
            "video",
            num_frames=QWEN3_VIDEO_DEFAULTS["num_frames"],
            extra_params={"action_mode": "policy"},
        )
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        assert got["num_frames"] == QWEN3_VIDEO_DEFAULTS["num_frames"]

    def test_deprecated_view_point_warns_and_is_not_forwarded(self):
        req = _fake_request(
            "video",
            extra_params={"action_mode": "policy", "view_point": "ego_view"},
        )
        with patch(
            "tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3.logger.warning"
        ) as warning:
            got = self._captured_forward_kwargs(_bare_pipeline(), req)

        warning.assert_called_once()
        assert "deprecated and ignored" in warning.call_args.args[0]
        assert "view_point" not in got

    def test_video_keeps_its_materialised_frame_rate_and_length(self):
        """Only action drops them: the serve layer derives num_frames from
        seconds x frame_rate, so the video defaults have to stay materialised."""
        got = self._captured_forward_kwargs(_bare_pipeline(), _fake_request("video"))
        assert got["frame_rate"] == QWEN3_VIDEO_DEFAULTS["frame_rate"]
        assert got["num_frames"] == QWEN3_VIDEO_DEFAULTS["num_frames"]

    def test_action_keeps_an_explicit_frame_rate(self):
        """Dropping the materialised default is what lets the embodiment preset
        win; dropping a caller's own value would make it unsettable."""
        req = _fake_request("video", frame_rate=30.0, extra_params={"action_mode": "policy"})
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        assert got["frame_rate"] == 30.0

    def test_action_honors_an_explicit_frame_rate_equal_to_the_video_default(self):
        """The collision case: 24.0 is both a legal caller choice and the
        materialized video default. Value equality reads it as unset and hands
        back the embodiment preset; provenance keeps the caller's 24."""
        req = _fake_request("video", frame_rate=24.0, extra_params={"action_mode": "policy"})
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        assert got["frame_rate"] == 24.0

    def test_action_drops_a_frame_rate_the_caller_never_set(self):
        req = _fake_request("video", extra_params={"action_mode": "policy"})
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        assert got["frame_rate"] is None

    def test_action_honors_explicit_values_equal_to_their_defaults(self):
        """Same hazard for the other mode-dependent fields."""
        req = _fake_request(
            "video",
            height=QWEN3_VIDEO_DEFAULTS["height"],
            guidance_scale=QWEN3_VIDEO_DEFAULTS["guidance_scale"],
            extra_params={"action_mode": "policy"},
        )
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        assert got["height"] == QWEN3_VIDEO_DEFAULTS["height"]
        assert got["guidance_scale"] == QWEN3_VIDEO_DEFAULTS["guidance_scale"]
        assert got["width"] is None

    def test_distilled_merged_defaults_pass_through(self):
        req = _fake_request("image", num_inference_steps=4, guidance_scale=1.0)
        got = self._captured_forward_kwargs(_bare_pipeline(sampling=_distilled_policy()), req)
        assert got["num_inference_steps"] == 4
        assert got["guidance_scale"] == DISTILLED_GUIDANCE_SCALE
        assert got["height"] == QWEN3_IMAGE_DEFAULTS["height"]

    def test_merged_video_defaults_reresolve_for_t2i(self):
        """The regression this contract exists for: values merged from the
        video table must not be mistaken for caller intent when the request
        selects text-to-image."""
        req = _merged_request(
            "image",
            height=QWEN3_VIDEO_DEFAULTS["height"],
            width=QWEN3_VIDEO_DEFAULTS["width"],
            num_inference_steps=QWEN3_VIDEO_DEFAULTS["num_inference_steps"],
            guidance_scale=QWEN3_VIDEO_DEFAULTS["guidance_scale"],
        )
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        for field in ("height", "width", "num_inference_steps", "guidance_scale"):
            assert got[field] == QWEN3_IMAGE_DEFAULTS[field]

    def test_distilled_merged_steps_survive_reresolution(self):
        """Distilled steps/guidance are checkpoint facts, not mode defaults:
        re-resolution must keep them even though they are unmarked."""
        req = _merged_request("image", num_inference_steps=4, guidance_scale=1.0)
        got = self._captured_forward_kwargs(_bare_pipeline(sampling=_distilled_policy()), req)
        assert got["num_inference_steps"] == 4
        assert got["guidance_scale"] == DISTILLED_GUIDANCE_SCALE

    def test_caller_values_survive_a_mode_switch(self):
        """An explicitly assigned value outranks the mode table."""
        req = _merged_request("image", height=QWEN3_VIDEO_DEFAULTS["height"])
        req.params.width = 777  # caller assignment marks it
        got = self._captured_forward_kwargs(_bare_pipeline(), req)
        assert got["width"] == 777
        assert got["height"] == QWEN3_IMAGE_DEFAULTS["height"]


class TestDefaultMarksThroughRealPath:
    """The unmarking contract, exercised through the production functions.

    The fixtures above unmark fields by hand, so they would stay green if the
    ``model_fields_set`` bookkeeping were dropped from ``default_params`` or
    ``_merge_defaults``. These drive the real code instead.
    """

    MODE_FIELDS = ("height", "width", "num_inference_steps", "guidance_scale")

    def _visual_gen(self, pipeline):
        from tensorrt_llm.visual_gen import VisualGen

        with patch.object(VisualGen, "__init__", lambda self, *a, **kw: None):
            vg = VisualGen.__new__(VisualGen)
            vg.executor = MagicMock()
            vg.executor.default_generation_params = pipeline.default_generation_params
            vg.executor.extra_param_specs = pipeline.extra_param_specs
            return vg

    def _merge(self, pipeline, params):
        from tensorrt_llm._torch.visual_gen.executor import DiffusionExecutor, DiffusionRequest

        executor = MagicMock()
        executor.pipeline = pipeline  # real object: no stray truthy getattr results
        req = DiffusionRequest(request_id=0, prompt=["x"], params=params)
        DiffusionExecutor._merge_defaults(executor, req)
        return req

    def test_default_params_are_concrete_yet_unmarked(self):
        params = self._visual_gen(_bare_pipeline()).default_params
        for field in self.MODE_FIELDS:
            assert getattr(params, field) == QWEN3_VIDEO_DEFAULTS[field]
            assert field not in params.model_fields_set

    def test_merge_defaults_fills_without_marking(self):
        pipeline = _bare_pipeline()
        req = self._merge(pipeline, VisualGenParams())
        for field in self.MODE_FIELDS:
            assert getattr(req.params, field) == QWEN3_VIDEO_DEFAULTS[field]
            assert field not in req.params.model_fields_set

    def test_assignment_marks_the_field(self):
        req = self._merge(_bare_pipeline(), VisualGenParams())
        assert "height" not in req.params.model_fields_set
        req.params.height = 256
        assert "height" in req.params.model_fields_set

    def test_deep_copy_and_pickle_preserve_marks(self):
        params = self._visual_gen(_bare_pipeline()).default_params
        params.width = 640  # one marked, the rest not

        for label, clone in (
            ("model_copy", params.model_copy(deep=True)),
            ("pickle", pickle.loads(pickle.dumps(params))),  # noqa: S301 - test fixture
        ):
            assert "width" in clone.model_fields_set, label
            assert "height" not in clone.model_fields_set, label
            assert clone.height == QWEN3_VIDEO_DEFAULTS["height"], label

    def test_full_chain_mode_switch_resolves_to_t2i(self):
        """default_params -> switch mode -> deep copy -> pickle -> merge -> infer."""
        pipeline = _bare_pipeline()
        params = self._visual_gen(pipeline).default_params
        params.extra_params["output_type"] = "image"

        params = pickle.loads(pickle.dumps(params.model_copy(deep=True)))  # noqa: S301
        req = self._merge(pipeline, params)

        captured = {}
        pipeline.forward = lambda **kwargs: captured.update(kwargs)
        pipeline.infer(req)

        for field in self.MODE_FIELDS:
            assert captured[field] == QWEN3_IMAGE_DEFAULTS[field]

    def test_full_chain_action_drops_the_merged_length(self):
        """default_params -> action mode -> merge -> infer: the video table's
        ``num_frames`` is filled in but never set by the caller, so it is not
        forwarded as the action request's length."""
        pipeline = _bare_pipeline()
        params = self._visual_gen(pipeline).default_params
        params.extra_params["action_mode"] = "policy"
        req = self._merge(pipeline, params)
        assert req.params.num_frames == QWEN3_VIDEO_DEFAULTS["num_frames"]

        captured = {}
        pipeline.forward = lambda **kwargs: captured.update(kwargs)
        pipeline.infer(req)

        assert captured["num_frames"] is None


class TestPipelineSchedulerLoading:
    def test_distilled_checkpoint_loads_flow_match(self, tmp_path):
        _write_scheduler_config(tmp_path, DISTILLED_SCHEDULER_CONFIG)
        _write_trained_config(tmp_path, False)
        pipeline = _bare_pipeline()

        _load_scheduler(pipeline, tmp_path)

        assert isinstance(pipeline.scheduler, FlowMatchEulerDiscreteScheduler)
        assert pipeline.sampling.is_distilled
        assert pipeline.sampling.fixed_sigmas == DISTILLED_SIGMAS

    def test_base_checkpoint_loads_unipc(self, tmp_path):
        _write_scheduler_config(tmp_path, UNIPC_SCHEDULER_CONFIG)
        _write_trained_config(tmp_path, False)
        pipeline = _bare_pipeline()

        _load_scheduler(pipeline, tmp_path)

        assert isinstance(pipeline.scheduler, UniPCMultistepScheduler)
        assert not pipeline.sampling.is_distilled
        assert pipeline.sampling.checkpoint_flow_shift == 1.0

    def test_audio_scheduler_is_separate_same_class_instance(self, tmp_path):
        _write_scheduler_config(tmp_path, DISTILLED_SCHEDULER_CONFIG)
        _write_trained_config(tmp_path, False)
        pipeline = _bare_pipeline(audio_gen=True)

        _load_scheduler(pipeline, tmp_path)

        assert isinstance(pipeline.audio_scheduler, FlowMatchEulerDiscreteScheduler)
        assert pipeline.audio_scheduler is not pipeline.scheduler


class TestWarmupAndForwardValidation:
    def test_warmup_steps_follow_distilled_schedule(self):
        pipeline = _bare_pipeline(sampling=_distilled_policy(), transformer=SimpleNamespace())
        assert pipeline.default_warmup_steps == 4

    def test_warmup_steps_base_default(self):
        pipeline = _bare_pipeline(transformer=SimpleNamespace())
        assert pipeline.default_warmup_steps == 2  # BasePipeline default

    def test_warmup_steps_reach_the_middle_of_a_step_policy(self):
        """Both steps of a two-step warmup sit in a 3/3 policy's edge windows,
        so warmup would never run the FP8 path; one step past both windows does."""
        policy = SimpleNamespace(first_steps=3, last_steps=3)
        pipeline = _bare_pipeline(transformer=SimpleNamespace(step_precision_controller=policy))
        assert pipeline.default_warmup_steps == 7

        # A distilled checkpoint still runs only its fixed schedule length.
        pipeline = _bare_pipeline(
            sampling=_distilled_policy(),
            transformer=SimpleNamespace(step_precision_controller=policy),
        )
        assert pipeline.default_warmup_steps == 4

    @pytest.mark.parametrize(
        "policy_factory, expected_guidance",
        [(_distilled_policy, DISTILLED_GUIDANCE_SCALE), (_base_policy, 6.0)],
    )
    def test_warmup_guidance_uses_pipeline_defaults(self, policy_factory, expected_guidance):
        pipeline = _bare_pipeline(sampling=policy_factory())
        captured = {}
        pipeline.forward = lambda **kwargs: captured.update(kwargs)

        pipeline._run_warmup(height=720, width=1280, num_frames=9, steps=4)

        assert captured["guidance_scale"] == expected_guidance

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"num_inference_steps": 10, "guidance_scale": 1.0},
            {"num_inference_steps": 4, "guidance_scale": 3.5},
        ],
    )
    def test_forward_rejects_explicit_mismatch(self, bad_kwargs):
        pipeline = _bare_pipeline(sampling=_distilled_policy())
        with pytest.raises(ValueError, match="distilled"):
            pipeline.forward(prompt="x", seed=0, use_guardrails=False, **bad_kwargs)

    @pytest.mark.parametrize(
        "policy_factory, sampling_kwargs",
        [
            (_base_policy, {}),
            (
                _distilled_policy,
                {"num_inference_steps": 4, "guidance_scale": DISTILLED_GUIDANCE_SCALE},
            ),
        ],
    )
    def test_image_conditioning_passes_validation(self, policy_factory, sampling_kwargs):
        """No sampling policy rejects image conditioning by checkpoint kind.

        Distilled checkpoints keep the conditioned frame clean by re-anchoring
        it after every scheduler step (see TestDistilledConditioningAnchor)
        rather than by refusing the request. forward() therefore gets past
        validation for both policies and only fails later on the bare double.
        """
        pipeline = _bare_pipeline(sampling=policy_factory())
        with pytest.raises(AttributeError):
            pipeline.forward(
                prompt="x",
                seed=0,
                use_guardrails=False,
                image=torch.zeros(3, 32, 32),
                **sampling_kwargs,
            )

    @pytest.mark.parametrize("bad_output_type", ["imgae", "png", "", "both"])
    def test_invalid_output_type_raises(self, bad_output_type):
        pipeline = _bare_pipeline()
        with pytest.raises(ValueError, match="output_type"):
            pipeline.forward(prompt="x", seed=0, use_guardrails=False, output_type=bad_output_type)


class _AdditiveScheduler:
    """step(v, t, x) = x + v, so final latents are the exact sum of all
    predictions. The strict signature also pins that the loop passes no silent
    extra step kwargs unless the caller supplies them."""

    def __init__(self, timesteps):
        self.timesteps = timesteps

    def step(self, model_output, timestep, sample, return_dict=False):
        assert return_dict is False
        return (sample + model_output,)


class _GeneratorRecordingScheduler(_AdditiveScheduler):
    def __init__(self, timesteps):
        super().__init__(timesteps)
        self.generators = []

    def step(self, model_output, timestep, sample, return_dict=False, generator=None):
        self.generators.append(generator)
        return super().step(model_output, timestep, sample, return_dict)


def _denoise_ready_pipeline() -> Cosmos3OmniMoTPipeline:
    return _bare_pipeline(
        pipeline_config=SimpleNamespace(visual_gen_mapping=None),
        cache_accelerator=None,
        _is_warmup=False,
        _profiler=VisualGenProfiler(),
    )


class TestDistilledDenoiseLoop:
    POS_IDS = torch.arange(8).unsqueeze(0)
    NEG_IDS = torch.arange(8).unsqueeze(0) + 100
    POS_MASK = torch.ones(1, 8, dtype=torch.long)
    NEG_MASK = torch.zeros(1, 8, dtype=torch.long)

    def _run(self, scheduler=None, scheduler_step_kwargs=None):
        pipeline = _denoise_ready_pipeline()
        timesteps = torch.tensor([s * 1000.0 for s in DISTILLED_SIGMAS])
        scheduler = scheduler if scheduler is not None else _AdditiveScheduler(timesteps)
        calls = []

        def forward_fn(latent_input, extra_streams, step_index, timestep, embeds, extras):
            calls.append(
                {
                    "batch": latent_input.shape[0],
                    "timestep": float(timestep[0]),
                    "text_ids": extras["text_ids"],
                }
            )
            return torch.full_like(latent_input, 0.5)

        latents = torch.zeros(1, 4, 3, 2, 2)
        result = pipeline.denoise(
            latents=latents,
            scheduler=scheduler,
            prompt_embeds=self.POS_IDS,
            neg_prompt_embeds=self.NEG_IDS,
            guidance_scale=DISTILLED_GUIDANCE_SCALE,
            forward_fn=forward_fn,
            extra_cfg_tensors={
                "text_ids": (self.POS_IDS, self.NEG_IDS),
                "text_mask": (self.POS_MASK, self.NEG_MASK),
            },
            scheduler_step_kwargs=scheduler_step_kwargs,
        )
        return result, calls

    def test_guidance_one_single_forward_per_step(self):
        result, calls = self._run()

        assert len(calls) == 4, "one forward per distilled step, no CFG branch"
        assert all(c["batch"] == 1 for c in calls), "no CFG batch duplication"
        assert all(c["text_ids"] is self.POS_IDS for c in calls), "positive prompt only"
        assert [c["timestep"] for c in calls] == pytest.approx(
            [s * 1000.0 for s in DISTILLED_SIGMAS], abs=1e-3
        )
        assert torch.all(result == 2.0)  # 4 additive steps of +0.5 from 0

    def test_scheduler_step_kwargs_reach_every_step(self):
        generator = torch.Generator().manual_seed(7)
        timesteps = torch.tensor([s * 1000.0 for s in DISTILLED_SIGMAS])
        scheduler = _GeneratorRecordingScheduler(timesteps)

        result, calls = self._run(
            scheduler=scheduler,
            scheduler_step_kwargs=_distilled_policy().scheduler_step_kwargs(generator),
        )

        assert len(calls) == 4
        assert scheduler.generators == [generator] * 4
        assert torch.all(result == 2.0)


class _PerturbingScheduler(_AdditiveScheduler):
    """step(v, t, x) = x + v + 1.0 — every position moves every step even
    where the velocity is zero, emulating the distilled SDE step's
    re-noising. A conditioned frame stays clean only if something re-anchors
    it after each step."""

    def step(self, model_output, timestep, sample, return_dict=False):
        assert return_dict is False
        return (sample + model_output + 1.0,)


class TestDistilledConditioningAnchor:
    """Per-step re-anchoring of image-conditioned frames under SDE sampling."""

    CLEAN = 7.0  # conditioned-frame latent value; drift is detected against it

    def _clean_frame(self):
        return torch.full((1, 4, 1, 2, 2), self.CLEAN)

    def test_anchor_gating(self):
        image_latent = self._clean_frame()
        distilled = _bare_pipeline(sampling=_distilled_policy())
        assert callable(distilled._conditioning_anchor_post_step(image_latent))
        assert distilled._conditioning_anchor_post_step(None) is None
        assert (
            _bare_pipeline(sampling=_base_policy())._conditioning_anchor_post_step(image_latent)
            is None
        )
        assert _bare_pipeline()._conditioning_anchor_post_step(image_latent) is None

    def test_anchor_writes_only_frame_zero_in_place(self):
        pipeline = _bare_pipeline(sampling=_distilled_policy())
        post_step_fn = pipeline._conditioning_anchor_post_step(self._clean_frame())

        latents = torch.arange(48, dtype=torch.float32).reshape(1, 4, 3, 2, 2)
        untouched = latents[:, :, 1:].clone()
        returned, extra = post_step_fn(latents, None)

        assert returned is latents, "must write in place, not copy"
        assert extra is None, "extra-stream latents pass through untouched"
        assert torch.all(latents[:, :, 0:1] == self.CLEAN)
        assert torch.equal(latents[:, :, 1:], untouched)

    def test_anchor_rejects_dtype_mismatch(self):
        """Slice assignment would silently cast; the anchor must refuse instead,
        so a dtype drift surfaces as an error rather than a per-step conversion."""
        pipeline = _bare_pipeline(sampling=_distilled_policy())
        post_step_fn = pipeline._conditioning_anchor_post_step(
            self._clean_frame().to(torch.float16)
        )
        latents = torch.zeros(1, 4, 3, 2, 2, dtype=torch.float32)

        with pytest.raises(RuntimeError, match="must match the denoised latents"):
            post_step_fn(latents, None)

    def test_anchor_accepts_matching_dtype(self):
        pipeline = _bare_pipeline(sampling=_distilled_policy())
        post_step_fn = pipeline._conditioning_anchor_post_step(
            self._clean_frame().to(torch.bfloat16)
        )
        latents = torch.zeros(1, 4, 3, 2, 2, dtype=torch.bfloat16)

        post_step_fn(latents, None)
        assert torch.all(latents[:, :, 0:1] == self.CLEAN)

    def _run_denoise(self, with_anchor: bool):
        """Run the real BasePipeline.denoise loop with a perturbing scheduler,
        recording what the transformer receives at every step."""
        pipeline = _denoise_ready_pipeline()
        pipeline.sampling = _distilled_policy()
        timesteps = torch.tensor([s * 1000.0 for s in DISTILLED_SIGMAS])
        scheduler = _PerturbingScheduler(timesteps)

        seen = []

        def forward_fn(latent_input, extra_streams, step_index, timestep, embeds, extras):
            seen.append(latent_input.clone())
            return torch.full_like(latent_input, 0.5)

        latents = torch.zeros(1, 4, 3, 2, 2)
        latents[:, :, 0:1] = self.CLEAN  # frame 0 pinned clean, rest noise-like
        image_latent = self._clean_frame()

        post_step_fn = (
            pipeline._conditioning_anchor_post_step(image_latent) if with_anchor else None
        )
        result = pipeline.denoise(
            latents=latents,
            scheduler=scheduler,
            prompt_embeds=torch.arange(8).unsqueeze(0),
            neg_prompt_embeds=torch.arange(8).unsqueeze(0) + 100,
            guidance_scale=DISTILLED_GUIDANCE_SCALE,
            forward_fn=forward_fn,
            extra_cfg_tensors={},
            post_step_fn=post_step_fn,
        )
        return result, seen

    def test_every_forward_sees_clean_conditioned_frame(self):
        result, seen = self._run_denoise(with_anchor=True)

        assert len(seen) == 4
        for step, latent_input in enumerate(seen):
            assert torch.all(latent_input[:, :, 0:1] == self.CLEAN), (
                f"transformer input at step {step} lost the clean conditioning frame"
            )
        # The perturbing step really moved everything else: unconditioned
        # frames accumulate (velocity 0.5 + drift 1.0) per completed step.
        for step, latent_input in enumerate(seen):
            assert torch.all(latent_input[:, :, 1:] == step * 1.5)
        assert torch.all(result[:, :, 0:1] == self.CLEAN)
        assert torch.all(result[:, :, 1:] == 4 * 1.5)

    def test_without_anchor_the_conditioned_frame_drifts(self):
        """Control: the same loop without the anchor corrupts frame 0 from the
        second forward on — the exact failure mode the anchor exists for."""
        _, seen = self._run_denoise(with_anchor=False)

        assert torch.all(seen[0][:, :, 0:1] == self.CLEAN)
        for step, latent_input in enumerate(seen[1:], start=1):
            assert torch.all(latent_input[:, :, 0:1] == self.CLEAN + step * 1.5)


def _forward_ready_pipeline(**attrs) -> Cosmos3OmniMoTPipeline:
    """A pipeline stubbed just enough for forward() to run end to end."""
    defaults = dict(
        sampling=_distilled_policy(),
        pipeline_config=SimpleNamespace(torch_dtype=torch.float32, visual_gen_mapping=None),
        transformer=SimpleNamespace(
            latent_channel_size=4,
            reset_cache=lambda: None,
            device=torch.device("cpu"),
        ),
        vae_scale_factor_temporal=4,
        vae_scale_factor_spatial=16,
        scheduler=SimpleNamespace(
            set_timesteps=lambda *args, **kwargs: None,
            config=SimpleNamespace(num_train_timesteps=1000),
        ),
    )
    defaults.update(attrs)
    pipeline = _bare_pipeline(**defaults)
    pipeline._tokenize_prompt = lambda *args, **kwargs: (
        torch.ones(1, 4, dtype=torch.long),
        torch.ones(1, 4, dtype=torch.long),
    )
    return pipeline


class TestForwardConditioningWiring:
    """forward() must hand the denoise loop the anchor exactly when the
    checkpoint is distilled and the request carries image conditioning."""

    T_LAT, H_LAT, W_LAT = 2, 2, 2  # from num_frames=5, 32x32, scale 4/16
    CLEAN = 7.0

    def _wiring_pipeline(self):
        pipeline = _forward_ready_pipeline()
        pipeline._encode_conditioning_video = lambda *args, **kwargs: torch.full(
            (1, 4, self.T_LAT, self.H_LAT, self.W_LAT), self.CLEAN
        )
        pipeline.decode_latents = lambda latents, decode_fn: torch.zeros(1, 5, 32, 32, 3)

        captured = {}

        def denoise(**kwargs):
            captured.update(kwargs)
            return kwargs["latents"]

        pipeline.denoise = denoise
        return pipeline, captured

    def _forward(self, pipeline, image):
        return pipeline.forward(
            prompt="x",
            seed=0,
            image=image,
            height=32,
            width=32,
            num_frames=5,
            num_inference_steps=4,
            guidance_scale=DISTILLED_GUIDANCE_SCALE,
            use_guardrails=False,
            enable_audio=False,
        )

    def test_i2v_request_wires_anchor_and_seeded_steps(self):
        pipeline, captured = self._wiring_pipeline()
        self._forward(pipeline, image=torch.zeros(3, 32, 32))

        post_step_fn = captured["post_step_fn"]
        assert post_step_fn is not None
        latents = torch.zeros(1, 4, self.T_LAT, self.H_LAT, self.W_LAT)
        post_step_fn(latents, None)
        assert torch.all(latents[:, :, 0:1] == self.CLEAN)
        assert torch.all(latents[:, :, 1:] == 0.0)

        assert isinstance(captured["scheduler_step_kwargs"]["generator"], torch.Generator)
        # Initial latents enter the loop with the clean frame already pinned.
        assert torch.all(captured["latents"][:, :, 0:1] == self.CLEAN)

    def test_t2v_request_wires_no_anchor(self):
        pipeline, captured = self._wiring_pipeline()
        self._forward(pipeline, image=None)
        assert captured["post_step_fn"] is None

    def test_resolved_guidance_interval_reaches_denoise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline, captured = self._wiring_pipeline()
        original_request = pipeline.resolver.request
        expected_interval = (123.0, 456.0)

        def request_with_interval(params: RequestParameters) -> RequestParameters:
            assert params.guidance_interval is None
            return dataclasses.replace(
                original_request(params), guidance_interval=expected_interval
            )

        monkeypatch.setattr(pipeline.resolver, "request", request_with_interval)

        self._forward(pipeline, image=None)

        assert captured["guidance_interval"] == expected_interval


class TestSystemPromptDefault:
    """use_system_prompt default: config.json's vlm_config, else model_index.json."""

    def _write_model_index(self, checkpoint_dir: Path, content: dict) -> None:
        write_checkpoint_files(checkpoint_dir, {MODEL_INDEX_FILE: content})

    def _loaded_pipeline(self, tmp_path) -> Cosmos3OmniMoTPipeline:
        _write_scheduler_config(tmp_path, DISTILLED_SCHEDULER_CONFIG)
        pipeline = _bare_pipeline()
        _load_scheduler(pipeline, tmp_path)
        return pipeline

    def test_checkpoint_declared_true(self, tmp_path):
        self._write_model_index(tmp_path, {"default_use_system_prompt": True})
        pipeline = self._loaded_pipeline(tmp_path)

        assert pipeline.resolver.config().prompt.use_system_prompt is True
        # The published spec default stays None ("model decides"): the executor
        # materializes spec defaults into every request, so publishing the
        # checkpoint boolean here would destroy "unset" before forward() could
        # resolve it by mode. The checkpoint value lives in the resolver.
        assert pipeline.extra_param_specs["use_system_prompt"].default is None
        # The shared spec table must stay untouched.
        from tensorrt_llm._torch.visual_gen.models.cosmos3.defaults import COSMOS3_EXTRA_SPECS

        assert COSMOS3_EXTRA_SPECS["use_system_prompt"].default is None

    def test_undeclared_system_prompt_is_a_load_error(self, tmp_path):
        with pytest.raises(ValueError, match="cannot resolve prompt.use_system_prompt"):
            self._loaded_pipeline(tmp_path)
        self._write_model_index(tmp_path, {"_class_name": "Cosmos3OmniPipeline"})
        _write_trained_config(tmp_path, None)
        with pytest.raises(ValueError, match="cannot resolve prompt.use_system_prompt"):
            self._loaded_pipeline(tmp_path)

    def test_rejected_settings_fail_before_the_weights_are_read(self, tmp_path):
        # No transformer directory exists, so reaching the weights would raise
        # FileNotFoundError; the settings error comes first.
        _write_scheduler_config(tmp_path, DISTILLED_SCHEDULER_CONFIG)
        with pytest.raises(ValueError, match="cannot resolve prompt.use_system_prompt"):
            _bare_pipeline().load_transformer_weights(str(tmp_path))

    def test_components_need_the_settings_first(self, tmp_path):
        _write_scheduler_config(tmp_path, DISTILLED_SCHEDULER_CONFIG)
        _write_trained_config(tmp_path, False)
        with pytest.raises(RuntimeError, match="has not been loaded"):
            _bare_pipeline(resolver=None).load_standard_components(
                str(tmp_path), torch.device("cpu"), skip_components=SKIP_NON_SCHEDULER
            )

    @pytest.mark.parametrize("trained", [False, True])
    def test_trained_config_wins_over_model_index(self, tmp_path, trained):
        self._write_model_index(tmp_path, {"default_use_system_prompt": not trained})
        _write_trained_config(tmp_path, trained)
        pipeline = self._loaded_pipeline(tmp_path)
        assert pipeline.resolver.config().prompt.use_system_prompt is trained

    def test_trained_config_without_key_keeps_model_index(self, tmp_path):
        self._write_model_index(tmp_path, {"default_use_system_prompt": True})
        _write_trained_config(tmp_path, None)
        pipeline = self._loaded_pipeline(tmp_path)
        assert pipeline.resolver.config().prompt.use_system_prompt is True

    def _captured_use_system_prompt(self, pipeline, extra_params):
        captured = {}
        pipeline.forward = lambda **kwargs: captured.update(kwargs)
        pipeline.infer(_fake_request("video", extra_params=extra_params))
        return captured["use_system_prompt"]

    def test_infer_passes_unset_key_through_as_none(self):
        """forward() owns the resolution, so infer() must forward "unset"
        rather than pre-resolving it — otherwise the two entry points can
        drift apart again."""
        pipeline = _bare_pipeline(default_use_system_prompt=True)
        assert self._captured_use_system_prompt(pipeline, {"output_type": "video"}) is None

    def test_infer_passes_explicit_false_through(self):
        pipeline = _bare_pipeline(default_use_system_prompt=True)
        got = self._captured_use_system_prompt(
            pipeline, {"output_type": "video", "use_system_prompt": False}
        )
        assert got is False

    def _tokenized_use_system_prompt(self, pipeline, **forward_kwargs):
        """Run forward() far enough to observe what it hands the tokenizer."""
        seen = {}

        class _Stop(Exception):
            pass

        def fake_tokenize(prompt, max_sequence_length, use_system_prompt, system_prompt=None):
            seen["value"] = use_system_prompt
            raise _Stop

        pipeline._tokenize_prompt = fake_tokenize
        with pytest.raises(_Stop):
            pipeline.forward(
                prompt="x",
                seed=0,
                use_guardrails=False,
                num_inference_steps=4,
                guidance_scale=DISTILLED_GUIDANCE_SCALE,
                **forward_kwargs,
            )
        return seen["value"]

    def test_forward_unset_resolves_to_checkpoint_default(self):
        """Direct forward() callers (warmup included) must build the same
        prompt as served requests."""
        pipeline = _forward_ready_pipeline(default_use_system_prompt=True)
        assert self._tokenized_use_system_prompt(pipeline) is True

    def test_forward_explicit_false_overrides_checkpoint_default(self):
        pipeline = _forward_ready_pipeline(default_use_system_prompt=True)
        assert self._tokenized_use_system_prompt(pipeline, use_system_prompt=False) is False

    def test_forward_default_false_checkpoint_unchanged(self):
        pipeline = _forward_ready_pipeline(default_use_system_prompt=False)
        assert self._tokenized_use_system_prompt(pipeline) is False

    def test_warmup_leaves_system_prompt_unset(self):
        """_run_warmup must not pin the historical False: leaving it unset is
        what lets forward() resolve the checkpoint default."""
        pipeline = _bare_pipeline(sampling=_distilled_policy(), default_use_system_prompt=True)
        captured = {}
        pipeline.forward = lambda **kwargs: captured.update(kwargs)

        pipeline._run_warmup(height=720, width=1280, num_frames=9, steps=4)

        assert captured.get("use_system_prompt") is None


class TestSystemPromptResolution:
    @pytest.mark.parametrize(
        "requested,checkpoint_default,is_v2v,is_transfer,expected",
        [
            (None, False, False, False, False),
            (None, True, False, False, True),
            (None, False, True, False, True),
            (None, True, True, True, False),
            (True, False, False, True, True),
            (False, True, True, False, False),
        ],
    )
    def test_resolution_precedence(
        self, requested, checkpoint_default, is_v2v, is_transfer, expected
    ):
        resolver = bare_resolver(QWEN3_RECIPE.name, use_system_prompt=checkpoint_default)
        resolved = resolver.request(
            RequestParameters(is_v2v=is_v2v, is_transfer=is_transfer, use_system_prompt=requested)
        )
        assert resolved.use_system_prompt is expected


class TestRequestCompatibility:
    DEFAULTS = {
        "output_type": "video",
        "image": None,
        "video": None,
        "action_mode": None,
        "action_gen": False,
        "audio_gen": False,
        "enable_audio": False,
        "transfer_config": None,
    }

    @pytest.mark.parametrize(
        "overrides,error",
        [
            ({"action_mode": "policy"}, "does not enable action_gen"),
            (
                {"action_mode": "policy", "action_gen": True, "enable_audio": True},
                "joint action and audio",
            ),
            ({"image": object(), "video": b"video"}, "not both image and video"),
            ({"output_type": "image", "video": b"video"}, "supported only for video outputs"),
            (
                {"action_mode": "policy", "action_gen": True, "transfer_config": object()},
                "cannot be combined with transfer inference",
            ),
            (
                {"output_type": "image", "transfer_config": object()},
                "supported only for video outputs",
            ),
            (
                {"enable_audio": True, "transfer_config": object()},
                "cannot be combined with sound generation",
            ),
            (
                {"image": object(), "transfer_config": object()},
                "cannot be combined with an image reference",
            ),
            (
                {"output_type": "image", "image": object()},
                "does not accept an image input",
            ),
            (
                {"output_type": "image", "action_mode": "policy", "action_gen": True},
                "does not support output_type='image'",
            ),
            ({"enable_audio": True}, "no audio tower"),
            (
                {"image": torch.zeros(1), "action_mode": "policy", "action_gen": True},
                "does not support tensor image/video inputs",
            ),
            (
                {"video": torch.zeros(1), "action_mode": "policy", "action_gen": True},
                "does not support tensor image/video inputs",
            ),
            (
                {"video": "video.mp4", "action_mode": "inverse_dynamics", "action_gen": True},
                "inverse_dynamics requires encoded MP4/AVI bytes",
            ),
            ({"video": "video.mp4"}, "V2V reference must be encoded MP4/AVI bytes"),
            ({"image": object()}, "image.*must be a PIL.Image"),
        ],
    )
    def test_rejects_incompatible_workflows(self, overrides, error):
        values = {**self.DEFAULTS, **overrides}
        with pytest.raises(ValueError, match=error):
            _validate_request_compatibility(**values)

    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {"image": b"image"},
            {"image": torch.zeros(1)},
            {"video": b"video"},
            {"output_type": "image", "enable_audio": True},
            {"enable_audio": True, "audio_gen": True},
            {"image": b"image", "action_mode": "policy", "action_gen": True},
            {"video": b"video", "transfer_config": object()},
        ],
    )
    def test_accepts_supported_workflows(self, overrides):
        _validate_request_compatibility(**{**self.DEFAULTS, **overrides})

    def test_forward_rejects_action_with_transfer_before_preparation(self):
        pipeline = _bare_pipeline(action_gen=True)

        with pytest.raises(ValueError, match="cannot be combined with transfer inference"):
            pipeline.forward(
                prompt="x",
                action_mode="policy",
                transfer_config=object(),
                use_guardrails=False,
            )


class TestAudioWeightPresenceGuard:
    """enable_audio=True must fail loudly when the checkpoint ships no audio
    tower — a weight-presence guard, not a workflow restriction."""

    def _pipeline(self, **attrs):
        return _bare_pipeline(sampling=_distilled_policy(), scheduler=None, **attrs)

    def test_explicit_audio_on_audioless_checkpoint_raises(self):
        with pytest.raises(ValueError, match="audio tower"):
            self._pipeline().forward(
                prompt="x",
                seed=0,
                use_guardrails=False,
                enable_audio=True,
                num_inference_steps=4,
                guidance_scale=DISTILLED_GUIDANCE_SCALE,
            )

    def test_t2i_disables_audio_before_the_guard(self):
        """T2I force-disables audio for every checkpoint (existing semantics);
        the guard must not fire for it. The batch error proves forward got
        past the guard."""
        with pytest.raises(ValueError, match="Batch generation"):
            self._pipeline().forward(
                prompt=["a", "b"],
                seed=0,
                use_guardrails=False,
                enable_audio=True,
                output_type="image",
                num_inference_steps=4,
                guidance_scale=DISTILLED_GUIDANCE_SCALE,
            )

    def test_audio_capable_checkpoint_passes_the_guard(self):
        with pytest.raises(ValueError, match="Batch generation"):
            self._pipeline(audio_gen=True).forward(
                prompt=["a", "b"],
                seed=0,
                use_guardrails=False,
                enable_audio=True,
                num_inference_steps=4,
                guidance_scale=DISTILLED_GUIDANCE_SCALE,
            )


class TestRegistryDispatch:
    def test_model_index_class_name_dispatches(self, tmp_path):
        write_checkpoint_files(tmp_path, {MODEL_INDEX_FILE: {"_class_name": "Cosmos3OmniPipeline"}})
        assert AutoPipeline._detect_from_checkpoint(str(tmp_path)) == "Cosmos3OmniMoTPipeline"

    def test_hf_id_registered(self):
        entry = PIPELINE_REGISTRY["Cosmos3OmniMoTPipeline"]
        assert "nvidia/Cosmos3-Super-Text2Image-4Step" in entry.hf_ids
        assert "nvidia/Cosmos3-Super-Image2Video-4Step" in entry.hf_ids


class TestDistilledForwardDefaults:
    """A distilled checkpoint's step count and guidance are checkpoint facts.

    Requests through ``infer()`` carry them already, merged from
    ``default_generation_params``. A direct ``forward()`` leaving them unset
    passes ``validate_request`` (it only rejects *conflicting* values), so
    without checkpoint-first resolution it would fall through to the base mode
    tables and run CFG at 6.0 against weights with guidance baked in.
    """

    def _resolved_recipe(self, monkeypatch, **forward_kwargs):
        """Run forward() far enough to see the recipe it reports, then bail."""
        import tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 as mod

        pipeline = _bare_pipeline(sampling=_distilled_policy())
        pipeline.transformer = SimpleNamespace(device=torch.device("cpu"))
        pipeline.scheduler = SimpleNamespace(config=SimpleNamespace(flow_shift=1.0))

        class StopAfterDims(Exception):
            pass

        def stop(*args, **kwargs):
            raise StopAfterDims

        pipeline._tokenize_prompt = stop

        lines = []
        monkeypatch.setattr(mod, "logger", SimpleNamespace(info=lines.append, warning=print))

        with pytest.raises(StopAfterDims):
            pipeline.forward(
                prompt="a distilled render",
                negative_prompt="",
                num_frames=QWEN3_VIDEO_DEFAULTS["num_frames"],
                seed=1,
                max_sequence_length=8,
                frame_rate=QWEN3_VIDEO_DEFAULTS["frame_rate"],
                use_duration_template=False,
                use_resolution_template=False,
                use_system_prompt=False,
                use_guardrails=False,
                **forward_kwargs,
            )
        dims = next(line for line in lines if "Cosmos3 generation dims" in line)
        return dims

    def test_unset_resolves_to_checkpoint_not_base_table(self, monkeypatch):
        dims = self._resolved_recipe(monkeypatch, num_inference_steps=None, guidance_scale=None)
        assert f"num_inference_steps={len(DISTILLED_SIGMAS)}" in dims
        assert f"guidance_scale={DISTILLED_GUIDANCE_SCALE:.2f}" in dims
        # The base video table's values must not have been substituted.
        assert f"num_inference_steps={QWEN3_VIDEO_DEFAULTS['num_inference_steps']}" not in dims
        assert f"guidance_scale={QWEN3_VIDEO_DEFAULTS['guidance_scale']:.2f}" not in dims

    def test_base_checkpoint_still_uses_the_mode_table(self, monkeypatch):
        """The checkpoint-first step must be a no-op for a base checkpoint: there is no
        fixed schedule, so the mode tables win."""
        import tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 as mod

        pipeline = _bare_pipeline()
        pipeline.transformer = SimpleNamespace(device=torch.device("cpu"))
        pipeline.scheduler = SimpleNamespace(config=SimpleNamespace(flow_shift=1.0))

        class StopAfterDims(Exception):
            pass

        def stop(*args, **kwargs):
            raise StopAfterDims

        pipeline._tokenize_prompt = stop
        lines = []
        monkeypatch.setattr(mod, "logger", SimpleNamespace(info=lines.append, warning=print))

        with pytest.raises(StopAfterDims):
            pipeline.forward(
                prompt="a base render",
                negative_prompt="",
                num_frames=QWEN3_VIDEO_DEFAULTS["num_frames"],
                num_inference_steps=None,
                guidance_scale=None,
                seed=1,
                max_sequence_length=8,
                frame_rate=QWEN3_VIDEO_DEFAULTS["frame_rate"],
                use_duration_template=False,
                use_resolution_template=False,
                use_system_prompt=False,
                use_guardrails=False,
            )
        dims = next(line for line in lines if "Cosmos3 generation dims" in line)
        assert f"num_inference_steps={QWEN3_VIDEO_DEFAULTS['num_inference_steps']}" in dims
        assert f"guidance_scale={QWEN3_VIDEO_DEFAULTS['guidance_scale']:.2f}" in dims


class TestSystemPromptSurvivesDefaultMerge:
    """The executor materializes every extra-param spec default into the
    request before ``infer()`` runs. If Cosmos3 published a boolean default for
    ``use_system_prompt``, an omitted value would arrive at ``forward()`` as
    that boolean instead of ``None``, and the mode-dependent resolution (V2V
    uses the system prompt) would never run. Tests that call ``infer()`` or
    ``forward()`` directly skip this merge, so it needs covering here.
    """

    def _merged_extra_params(self, extra_params):
        from tensorrt_llm._torch.visual_gen.executor import DiffusionExecutor
        from tensorrt_llm.visual_gen.params import VisualGenParams

        pipeline = _bare_pipeline()  # base checkpoint: no system prompt
        pipeline.derive_output_size_from_reference = False
        executor = object.__new__(DiffusionExecutor)
        executor.pipeline = pipeline

        params = VisualGenParams()
        params.extra_params = dict(extra_params)
        req = SimpleNamespace(params=params, request_id=1)
        DiffusionExecutor._merge_defaults(executor, req)
        return req.params.extra_params

    def test_omitted_value_stays_unset_through_the_merge(self):
        merged = self._merged_extra_params({"video": b"fake"})
        assert merged["use_system_prompt"] is None

    def test_explicit_value_survives_the_merge(self):
        merged = self._merged_extra_params({"video": b"fake", "use_system_prompt": False})
        assert merged["use_system_prompt"] is False
