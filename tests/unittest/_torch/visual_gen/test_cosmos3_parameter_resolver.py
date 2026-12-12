# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The Cosmos3 parameter resolver: ``select`` and the checkpoint-file reader on
synthetic inputs, the checkpoint settings on synthetic files and on the published
checkpoints, and the per-request settings."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cosmos3_fixtures import VAE_CONFIG, bare_config, bare_resolver, write_checkpoint_files

from tensorrt_llm._torch.visual_gen.models.cosmos3.overrides import ParameterOverride
from tensorrt_llm._torch.visual_gen.models.cosmos3.parameter_resolver import (
    CHECKPOINT,
    CHECKPOINT_FILE,
    CONFIG_FILE,
    DEFAULT,
    MODEL_INDEX_FILE,
    OVERRIDE,
    REQUEST,
    SCHEDULER_FILE,
    TRANSFORMER_FILE,
    UNSET,
    VAE_FILE,
    CheckpointFiles,
    Conflict,
    Cosmos3CheckpointSettings,
    ParameterResolver,
    RequestParameters,
    fill_pretrained_config,
    resolve_checkpoint,
    select,
)
from tensorrt_llm.visual_gen.params import _MAX_NUM_FRAMES

pytestmark = pytest.mark.cpu_only

FIXTURE = Path(__file__).parent / "test_data" / "cosmos3_checkpoint_configs.json"
T_LIST = [1.0, 0.9375, 0.8333333333333334, 0.625]


def _files_on_disk(tmp_path: Path, files: dict) -> CheckpointFiles:
    write_checkpoint_files(tmp_path, files)
    return CheckpointFiles(str(tmp_path))


def _resolve(tmp_path: Path, files: dict) -> Cosmos3CheckpointSettings:
    write_checkpoint_files(tmp_path, files)
    return resolve_checkpoint(str(tmp_path))


class TestSelect:
    def test_request_over_checkpoint_over_default(self):
        assert select(1, 2, 3).origin == REQUEST
        assert select(None, 2, 3).origin == CHECKPOINT
        assert select(None, None, 3).origin == DEFAULT
        assert select(None, None, None) is None

    def test_an_override_sits_between_the_request_and_the_checkpoint(self):
        always = ParameterOverride(9)
        assert select(1, 2, 3, override=always).origin == REQUEST
        assert select(None, 2, 3, override=always) == select(None, None, None, override=always)
        assert select(None, 2, 3, override=always, where="row").source == "override (row)"
        assert select(None, 2, 3, override=always).value == 9

    def test_an_override_that_names_a_value_replaces_only_that_value(self):
        keyed = ParameterOverride(9, replaces=2)
        assert select(None, 2, 3, override=keyed).origin == OVERRIDE
        assert select(None, 5, 3, override=keyed).origin == CHECKPOINT
        assert select(None, None, 3, override=keyed).origin == DEFAULT
        assert select(None, None, None, override=keyed) is None

    def test_false_and_zero_are_values(self):
        assert select(False, True).value is False
        assert select(0, 5).value == 0


class TestCheckpointFiles:
    def test_first_file_holding_the_key_wins(self, tmp_path):
        files = _files_on_disk(tmp_path, {CONFIG_FILE: {"a": 1}, MODEL_INDEX_FILE: {"a": 1}})
        r = files.read("a", f"{CONFIG_FILE}:a", f"{MODEL_INDEX_FILE}:a")
        assert (r.value, r.where, r.disagreeing) == (1, "config.json:a", ())

    def test_missing_and_null_fall_through(self, tmp_path):
        files = _files_on_disk(tmp_path, {CONFIG_FILE: {"a": None}, MODEL_INDEX_FILE: {"a": 2}})
        r = files.read("a", f"{CONFIG_FILE}:a", f"{MODEL_INDEX_FILE}:a", f"{CHECKPOINT_FILE}:a")
        assert r.value == 2
        assert files.read("b", f"{CONFIG_FILE}:b") is None

    def test_conflict_policies(self, tmp_path):
        files = _files_on_disk(tmp_path, {CONFIG_FILE: {"a": 1}, MODEL_INDEX_FILE: {"a": 2}})
        keys = (f"{CONFIG_FILE}:a", f"{MODEL_INDEX_FILE}:a")
        with pytest.raises(ValueError, match="model_index.json:a=2"):
            files.read("a", *keys, conflict=Conflict.ERROR)
        warned = files.read("a", *keys, conflict=Conflict.WARN)
        assert warned.value == 1 and warned.disagreeing == ("model_index.json:a=2",)
        ignored = files.read("a", *keys)
        assert ignored.value == 1 and ignored.disagreeing == ("model_index.json:a=2",)

    @pytest.mark.parametrize("log", [True, False])
    def test_disagreement_warning_follows_the_log_flag(self, tmp_path, monkeypatch, log):
        from tensorrt_llm._torch.visual_gen.models.cosmos3 import parameter_resolver

        messages = []
        monkeypatch.setattr(parameter_resolver.logger, "warning", messages.append)
        write_checkpoint_files(tmp_path, {CONFIG_FILE: {"a": 1}, MODEL_INDEX_FILE: {"a": 2}})
        files = CheckpointFiles(str(tmp_path), log=log)
        files.read("a", f"{CONFIG_FILE}:a", f"{MODEL_INDEX_FILE}:a", conflict=Conflict.WARN)
        assert len(messages) == (1 if log else 0)

    def test_invalid_json_names_the_file(self, tmp_path):
        (tmp_path / CONFIG_FILE).write_text("{not json")
        with pytest.raises(ValueError, match=r"config\.json is not valid JSON"):
            CheckpointFiles(str(tmp_path)).value(f"{CONFIG_FILE}:a")


def _files() -> dict[str, dict]:
    """A distilled checkpoint whose training config and diffusers index disagree on
    the system prompt."""
    return {
        TRANSFORMER_FILE: {"temporal_compression_factor": 4},
        SCHEDULER_FILE: {"fixed_step_sampler_config": {"t_list": T_LIST}},
        CONFIG_FILE: {"model": {"config": {"vlm_config": {"use_system_prompt": False}}}},
        MODEL_INDEX_FILE: {"default_use_system_prompt": True},
        VAE_FILE: dict(VAE_CONFIG),
    }


class TestCheckpoint:
    def test_training_config_beats_the_diffusers_index(self, tmp_path):
        cfg = _resolve(tmp_path, _files())
        assert cfg.prompt.use_system_prompt is False
        assert cfg.resolved["prompt.use_system_prompt"].source == (
            "checkpoint (config.json:model.config.vlm_config.use_system_prompt)"
        )
        assert cfg.resolved["prompt.use_system_prompt"].disagreeing == (
            "model_index.json:default_use_system_prompt=True",
        )

    def test_sections(self, tmp_path):
        cfg = _resolve(tmp_path, _files())
        assert (cfg.vae.temporal_compression, cfg.vae.spatial_compression) == (4, 16)
        assert cfg.sampling.fixed_sigmas == tuple(T_LIST)
        assert cfg.sampling.native_flow_schedule is False
        assert cfg.resolved["sampling.native_flow_schedule"].source == DEFAULT
        assert cfg.action.policy is None

    def test_vae_compression_copies_must_agree(self, tmp_path):
        files = _files()
        files[TRANSFORMER_FILE]["temporal_compression_factor"] = 8
        with pytest.raises(ValueError, match="vae.temporal_compression"):
            _resolve(tmp_path, files)

    def test_schedule_must_decrease_within_unit_interval(self, tmp_path):
        files = _files()
        files[SCHEDULER_FILE]["fixed_step_sampler_config"]["t_list"] = [0.5, 1.0]
        with pytest.raises(ValueError, match="t_list must decrease"):
            _resolve(tmp_path, files)

    @pytest.mark.parametrize("shift", [0, -1.0, float("inf"), float("nan")])
    def test_scheduler_shift_must_be_positive_and_finite(self, tmp_path, shift):
        files = _files()
        files[SCHEDULER_FILE]["flow_shift"] = shift
        with pytest.raises(ValueError, match="flow_shift must be a positive finite number"):
            _resolve(tmp_path, files)

    def test_base_checkpoint_has_no_schedule(self, tmp_path):
        files = {k: v for k, v in _files().items() if k != SCHEDULER_FILE}
        assert _resolve(tmp_path, files).sampling.fixed_sigmas is None

    def test_system_prompt_must_be_declared(self, tmp_path):
        files = _files()
        del files[CONFIG_FILE]["model"]["config"]["vlm_config"]["use_system_prompt"]
        del files[MODEL_INDEX_FILE]["default_use_system_prompt"]
        with pytest.raises(ValueError, match="cannot resolve prompt.use_system_prompt") as error:
            _resolve(tmp_path, files)
        assert "config.json:model.config.vlm_config.use_system_prompt" in str(error.value)
        assert "model_index.json:default_use_system_prompt" in str(error.value)

    def test_vae_spatial_compression_is_optional(self, tmp_path):
        files = _files()
        del files[VAE_FILE]["scale_factor_spatial"]
        assert _resolve(tmp_path, files).vae.spatial_compression is None

    @pytest.mark.parametrize("key", ["scale_factor_temporal", "scale_factor_spatial"])
    def test_a_shipped_vae_must_declare_its_compression(self, tmp_path, key):
        files = _files()
        _resolve(tmp_path, files).require_vae_compression(str(tmp_path))
        del files[VAE_FILE][key]
        cfg = _resolve(tmp_path, files)
        with pytest.raises(ValueError, match=f"declares no {key}"):
            cfg.require_vae_compression(str(tmp_path))

    def test_sigmas_are_coerced_to_floats(self, tmp_path):
        files = _files()
        files[SCHEDULER_FILE]["fixed_step_sampler_config"]["t_list"] = [1, "0.5"]
        assert _resolve(tmp_path, files).sampling.fixed_sigmas == (1.0, 0.5)

    def test_fill_pretrained_config_sets_only_missing_attributes(self):
        declared = SimpleNamespace(temporal_compression_factor=8)
        fill_pretrained_config(declared)
        assert declared.temporal_compression_factor == 8
        assert declared.position_embedding_type == "unified_3d_mrope"
        assert declared.max_position_embeddings == 262144
        assert declared.temporal_compression_factor_sound == 1


# Disagreements between a checkpoint's own files that the resolver expects and resolves.
EXPECTED_DISAGREEMENTS = {
    "nvidia/Cosmos3-Nano-Sim-Bimanual": {"prompt.use_system_prompt"},
}

EXPECTED = {
    # repo: (use_system_prompt, native_flow_schedule, distilled, scheduler flow_shift)
    "nvidia/Cosmos3-Nano": (False, False, False, 1.0),
    "nvidia/Cosmos3-Super": (False, False, False, 1.0),
    "nvidia/Cosmos3-Edge": (False, True, False, 1.0),
    "nvidia/Cosmos3-Super-Image2Video": (False, False, False, 1.0),
    "nvidia/Cosmos3-Super-Image2Video-4Step": (False, False, True, None),
    "nvidia/Cosmos3-Super-Text2Image": (False, False, False, 3.0),
    "nvidia/Cosmos3-Super-Text2Image-4Step": (False, False, True, None),
    "nvidia/Cosmos3-Nano-Policy-DROID": (False, False, False, 1.0),
    "nvidia/Cosmos3-Edge-Policy-DROID": (False, True, False, 5.0),
    "nvidia/Cosmos3-Nano-Sim-Bimanual": (False, False, True, None),
}


@pytest.mark.parametrize("repo", sorted(EXPECTED))
def test_published_checkpoint_resolves(tmp_path, repo):
    files = json.loads(FIXTURE.read_text())[repo]
    cfg = _resolve(tmp_path, files)
    system_prompt, native, distilled, flow_shift = EXPECTED[repo]
    assert cfg.prompt.use_system_prompt is system_prompt
    assert cfg.sampling.native_flow_schedule is native
    assert (cfg.sampling.fixed_sigmas is not None) is distilled
    assert cfg.sampling.flow_shift == flow_shift
    assert (cfg.vae.temporal_compression, cfg.vae.spatial_compression) == (4, 16)
    disagreeing = {name for name, r in cfg.resolved.items() if r.disagreeing}
    assert disagreeing == EXPECTED_DISAGREEMENTS.get(repo, set())


def test_fixture_covers_every_expected_checkpoint():
    assert set(json.loads(FIXTURE.read_text())) == set(EXPECTED)


def _resolver(**facts: Any) -> ParameterResolver:
    return bare_resolver(facts.pop("family", "qwen3"), **facts)


class TestRequest:
    def test_generation_values_come_from_the_tables(self):
        r = _resolver().request(RequestParameters(mode="image", height=20))
        assert r.num_inference_steps == 50  # the image table
        assert r.num_frames == 189  # the image table has none: the video table
        assert r.height == 20  # the caller's

    def test_distilled_schedule_beats_the_tables(self):
        r = _resolver(fixed_sigmas=(1.0, 0.75, 0.5, 0.25)).request(RequestParameters())
        assert (r.num_inference_steps, r.guidance_scale) == (4, 1.0)

    def test_request_beats_the_distilled_schedule(self):
        r = _resolver(fixed_sigmas=(1.0, 0.75, 0.5, 0.25)).request(
            RequestParameters(num_inference_steps=8)
        )
        assert r.num_inference_steps == 8

    def test_origins(self):
        _, _, origins = _resolver(fixed_sigmas=(1.0, 0.75, 0.5, 0.25))._resolve(
            RequestParameters(height=20)
        )
        assert (origins["height"], origins["num_inference_steps"], origins["width"]) == (
            REQUEST,
            CHECKPOINT,
            DEFAULT,
        )

    def test_action_fields_stay_none_outside_action_mode(self):
        r = _resolver().request(RequestParameters(mode="video"))
        assert (r.raw_action_dim, r.action_chunk_size, r.action_resolution) == (None, None, None)
        assert (r.action_fps, r.use_state, r.policy_active, r.preset_key) == (
            None,
            None,
            False,
            None,
        )

    def test_policy_block_applies_only_to_its_domain(self):
        policy = {"domain_name": "droid_lerobot", "action_chunk_size": 32, "num_inference_steps": 4}
        resolver = _resolver(policy=policy)
        matched, _, origins = resolver._resolve(RequestParameters(action_mode="policy"))
        assert matched.domain_name == "droid_lerobot"
        assert matched.action_chunk_size == 32
        assert origins["action_chunk_size"] == CHECKPOINT
        other, warnings, origins = resolver._resolve(
            RequestParameters(action_mode="policy", domain_name="av")
        )
        assert other.action_chunk_size == 60
        assert origins["action_chunk_size"] == DEFAULT
        assert any("overrides checkpoint policy domain_name" in w for w in warnings)

    def test_policy_block_needs_policy_mode(self):
        policy = {"domain_name": "droid_lerobot", "action_chunk_size": 32, "num_inference_steps": 4}
        resolver = _resolver(family="nemotron_dense", policy=policy)
        in_policy = resolver.request(RequestParameters(action_mode="policy"))
        assert (
            in_policy.policy_active,
            in_policy.action_chunk_size,
            in_policy.num_inference_steps,
        ) == (True, 32, 4)
        dynamics = resolver.request(RequestParameters(action_mode="forward_dynamics"))
        assert dynamics.policy_active is False
        assert dynamics.num_inference_steps == 30  # the action table, not the block

    def test_caller_value_wins_and_the_recommendation_is_reported(self):
        params, warnings, origins = _resolver()._resolve(
            RequestParameters(
                action_mode="forward_dynamics", domain_name="av", action_chunk_size=16
            )
        )
        assert params.action_chunk_size == 16
        assert origins["action_chunk_size"] == REQUEST
        assert warnings == [
            "Cosmos3 action_chunk_size=16 differs from recommended 60 for domain 'av'."
        ]

    def test_table_values_are_not_recommendations(self):
        """A caller's height that differs from the video table is not a warning: only
        the policy block, the domain preset and the width table recommend."""
        _, warnings, _ = _resolver()._resolve(RequestParameters(height=20))
        assert warnings == []

    def test_explicit_none_in_a_mode_table_is_a_value(self):
        """Edge text-to-image switches the guidance window off with an explicit ``None``;
        that must not fall through to the video table."""
        resolver = _resolver(family="nemotron_dense")
        _, _, origins = resolver._resolve(RequestParameters(mode="image"))
        assert resolver.request(RequestParameters(mode="image")).guidance_interval is None
        assert origins["guidance_interval"] == UNSET

    def test_flow_shift_is_the_checkpoint_scheduler_unless_requested(self):
        resolver = _resolver(flow_shift=5.0)
        assert resolver.request(RequestParameters()).flow_shift == 5.0
        assert resolver.request(RequestParameters(mode="image")).flow_shift == 5.0
        assert resolver.request(RequestParameters(is_v2v=True)).flow_shift == 5.0
        assert resolver.request(RequestParameters(is_transfer=True)).flow_shift == 5.0
        assert resolver.request(RequestParameters(flow_shift=3.0)).flow_shift == 3.0
        assert _resolver().request(RequestParameters()).flow_shift is None  # no checkpoint shift

    def test_flow_shift_overrides_replace_the_unread_scheduler_shift(self):
        """The scheduler configs that ship a Karras or native grid carry flow_shift
        1.0; the requests that sample a linear grid run at the override instead."""
        nano = _resolver(flow_shift=1.0)
        assert nano.request(RequestParameters()).flow_shift == 1.0
        assert nano.request(RequestParameters(mode="image")).flow_shift == 3.0
        assert nano.request(RequestParameters(is_v2v=True)).flow_shift == 10.0
        assert nano.request(RequestParameters(is_transfer=True)).flow_shift == 10.0
        assert nano.request(RequestParameters(is_v2v=True, flow_shift=4.0)).flow_shift == 4.0
        edge = _resolver(family="nemotron_dense", flow_shift=1.0)
        assert edge.request(RequestParameters()).flow_shift == 3.0
        assert edge.request(RequestParameters(mode="image")).flow_shift == 3.0
        assert edge.request(RequestParameters(is_v2v=True)).flow_shift == 10.0
        _, _, origins = edge._resolve(RequestParameters())
        assert origins["flow_shift"] == OVERRIDE

    def test_only_the_kinds_of_request_pin_the_sigma_grid(self):
        resolver = _resolver(flow_shift=1.0)
        assert resolver.use_karras_sigmas() is None
        assert resolver.use_karras_sigmas(mode="image") is None
        assert resolver.use_karras_sigmas(is_v2v=True) is False
        assert resolver.use_karras_sigmas(is_transfer=True) is False

    def test_an_override_the_checkpoint_moved_off_is_reported_once(self, monkeypatch):
        from tensorrt_llm._torch.visual_gen.models.cosmos3 import parameter_resolver

        messages = []
        monkeypatch.setattr(parameter_resolver.logger, "warning", messages.append)
        resolver = ParameterResolver("qwen3", bare_config(flow_shift=5.0))
        for _ in range(2):
            assert resolver.flow_shift(is_v2v=True).value == 5.0
        assert len(messages) == 1 and "replaces checkpoint value 1.0" in messages[0]

    def test_system_prompt_rule(self):
        resolver = _resolver(use_system_prompt=True)
        assert resolver.request(RequestParameters()).use_system_prompt is True
        assert resolver.request(RequestParameters(is_transfer=True)).use_system_prompt is False
        assert _resolver().request(RequestParameters(is_v2v=True)).use_system_prompt is True
        assert (
            resolver.request(RequestParameters(use_system_prompt=False)).use_system_prompt is False
        )

    def test_unresolvable_field_is_an_error(self):
        with pytest.raises(ValueError, match="cannot resolve num_inference_steps"):
            _resolver(family="no-such-family").request(RequestParameters())

    def test_action_fps_follows_the_frame_rate(self):
        r = _resolver().request(RequestParameters(action_mode="forward_dynamics", domain_name="av"))
        assert (r.frame_rate, r.action_fps, r.num_frames) == (10.0, 10.0, 61)
        assert r.preset_key == "av"

    def test_action_length_follows_num_frames(self):
        """``num_frames`` alone sets the rows, and is what ``action_chunk_size`` one
        lower resolves to."""
        by_frames, warnings, origins = _resolver()._resolve(
            RequestParameters(action_mode="policy", domain_name="av", num_frames=9)
        )
        by_rows = _resolver().request(
            RequestParameters(action_mode="policy", domain_name="av", action_chunk_size=8)
        )
        assert (by_frames.num_frames, by_frames.action_chunk_size) == (9, 8)
        assert (by_rows.num_frames, by_rows.action_chunk_size) == (9, 8)
        assert (origins["num_frames"], origins["action_chunk_size"]) == (REQUEST, REQUEST)
        # The caller never sent ``action_chunk_size``: the warning names what it sent.
        assert warnings == [
            "Cosmos3 num_frames=9 gives 8 action rows; 60 are recommended for domain "
            "'av' (num_frames=61)."
        ]

    @pytest.mark.parametrize("rows", [8, 9])
    def test_action_rows_that_fit_num_frames_are_kept(self, rows):
        r = _resolver().request(
            RequestParameters(
                action_mode="inverse_dynamics",
                domain_name="av",
                num_frames=9,
                action_chunk_size=rows,
            )
        )
        assert (r.num_frames, r.action_chunk_size) == (9, rows)

    def test_num_frames_wins_over_action_rows_that_do_not_fit(self):
        r, warnings, _ = _resolver()._resolve(
            RequestParameters(
                action_mode="forward_dynamics",
                domain_name="av",
                num_frames=5,
                action_chunk_size=60,
                trajectory_rows=300,
            )
        )
        assert (r.num_frames, r.action_chunk_size) == (5, 4)
        assert warnings[0] == (
            "Cosmos3 action_chunk_size=60 does not fit num_frames=5, which takes 4 or 5 "
            "action rows; using action_chunk_size=4."
        )

    def test_a_state_row_leaves_one_row_count_per_length(self):
        """The state row sits on frame 0, so the action rows cannot start there."""
        r, warnings, _ = _resolver()._resolve(
            RequestParameters(
                action_mode="policy",
                domain_name="av",
                use_state=True,
                num_frames=9,
                action_chunk_size=9,
            )
        )
        assert (r.num_frames, r.action_chunk_size) == (9, 8)
        assert "which takes 8 action rows" in warnings[0]

    def test_action_length_follows_the_rows_sent(self):
        r, warnings, origins = _resolver()._resolve(
            RequestParameters(action_mode="forward_dynamics", domain_name="av", trajectory_rows=300)
        )
        assert (r.num_frames, r.action_chunk_size) == (301, 300)
        assert origins["action_chunk_size"] == REQUEST
        # The length follows the trajectory by design: nothing to warn about.
        assert warnings == []

    def test_action_chunk_size_beats_the_rows_sent(self):
        r = _resolver().request(
            RequestParameters(
                action_mode="forward_dynamics",
                domain_name="av",
                action_chunk_size=16,
                trajectory_rows=300,
            )
        )
        assert (r.num_frames, r.action_chunk_size) == (17, 16)

    @pytest.mark.parametrize(
        "length, expected",
        [
            # (num_frames, action_chunk_size, generated_frames)
            ({"num_frames": 17}, (17, 16, 17)),
            ({"num_frames": 11}, (11, 10, 13)),
            ({"num_frames": 2}, (2, 1, 5)),
            ({"action_chunk_size": 10}, (11, 10, 13)),
            ({"trajectory_rows": 10}, (11, 10, 13)),
            ({"num_frames": 10, "action_chunk_size": 10}, (10, 10, 13)),
            ({}, (61, 60, 61)),
        ],
    )
    def test_action_is_generated_at_a_length_the_vae_produces(self, length, expected):
        """Any length is returned as asked; only the generated length is rounded up."""
        r = _resolver().request(
            RequestParameters(action_mode="forward_dynamics", domain_name="av", **length)
        )
        assert (r.num_frames, r.action_chunk_size, r.generated_frames) == expected

    def test_video_has_no_generated_length(self):
        assert _resolver().request(RequestParameters(num_frames=11)).generated_frames is None

    def test_action_request_needs_a_frame_after_the_reference(self):
        with pytest.raises(ValueError, match="needs num_frames >= 2, got 1"):
            _resolver().request(
                RequestParameters(action_mode="policy", domain_name="av", num_frames=1)
            )

    @pytest.mark.parametrize(
        "length, source",
        [
            ({"num_frames": _MAX_NUM_FRAMES + 1}, ""),
            (
                {"action_chunk_size": _MAX_NUM_FRAMES},
                rf" \(action_chunk_size={_MAX_NUM_FRAMES} \+ 1\)",
            ),
            (
                {"trajectory_rows": _MAX_NUM_FRAMES},
                rf" \(the {_MAX_NUM_FRAMES} rows of the action trajectory \+ 1; .*\)",
            ),
        ],
    )
    def test_action_length_is_capped_however_it_is_stated(self, length, source):
        """The error names the input a derived length came from."""
        request = RequestParameters(action_mode="forward_dynamics", domain_name="av", **length)
        with pytest.raises(
            ValueError, match=f"resolves to {_MAX_NUM_FRAMES + 1} frames{source}; at most"
        ):
            _resolver().request(request)

    @pytest.mark.parametrize("rows", [0, -5])
    @pytest.mark.parametrize("length", [{}, {"num_frames": 9}])
    def test_rows_sent_must_be_positive_with_or_without_num_frames(self, rows, length):
        with pytest.raises(ValueError, match=f"action_chunk_size must be positive, got {rows}"):
            _resolver().request(
                RequestParameters(
                    action_mode="policy", domain_name="av", action_chunk_size=rows, **length
                )
            )

    def test_a_state_row_is_for_policy_only(self):
        with pytest.raises(ValueError, match="use_state is supported only for policy"):
            _resolver().request(
                RequestParameters(
                    action_mode="forward_dynamics",
                    domain_name="av",
                    use_state=True,
                    num_frames=17,
                    action_chunk_size=17,
                )
            )

    def test_the_longest_request_is_accepted(self):
        action = RequestParameters(
            action_mode="forward_dynamics", domain_name="av", trajectory_rows=_MAX_NUM_FRAMES - 1
        )
        assert _resolver().request(action).num_frames == _MAX_NUM_FRAMES
        video = RequestParameters(num_frames=_MAX_NUM_FRAMES)
        assert _resolver().request(video).num_frames == _MAX_NUM_FRAMES

    def test_video_length_is_capped(self):
        with pytest.raises(ValueError, match=f"at most {_MAX_NUM_FRAMES} frames are returned"):
            _resolver().request(RequestParameters(num_frames=_MAX_NUM_FRAMES + 1))

    def test_action_frame_size_follows_the_reference(self):
        """The bucket closest in shape to the reference, which is scaled down to fit it
        and never up."""
        r, _, origins = _resolver()._resolve(
            RequestParameters(action_mode="policy", domain_name="av", reference_size=(1080, 1920))
        )
        assert (r.height, r.width) == (480, 832)
        assert (r.action_content_height, r.action_content_width) == (468, 832)
        assert (origins["height"], origins["width"]) == (DEFAULT, DEFAULT)
        small = _resolver().request(
            RequestParameters(action_mode="policy", domain_name="av", reference_size=(240, 320))
        )
        assert (small.height, small.width) == (544, 736)
        assert (small.action_content_height, small.action_content_width) == (240, 320)

    def test_action_frame_size_keeps_the_request_values(self):
        r, _, origins = _resolver()._resolve(
            RequestParameters(
                action_mode="policy",
                domain_name="av",
                height=400,
                reference_size=(1080, 1920),
            )
        )
        assert (r.height, r.width) == (400, 832)
        assert (r.action_content_height, r.action_content_width) == (400, 711)
        assert (origins["height"], origins["width"]) == (REQUEST, DEFAULT)

    def test_action_frame_size_stays_as_given_without_a_reference(self):
        r = _resolver().request(RequestParameters(action_mode="policy", domain_name="av"))
        assert (r.height, r.width) == (None, None)
        assert (r.action_content_height, r.action_content_width) == (None, None)
        r = _resolver().request(
            RequestParameters(action_mode="policy", domain_name="av", height=400, width=600)
        )
        assert (r.height, r.width) == (400, 600)

    def test_overrides_are_tagged(self):
        _, _, origins = _resolver()._resolve(RequestParameters(is_transfer=True))
        assert origins["use_system_prompt"] == OVERRIDE
        _, _, origins = _resolver()._resolve(RequestParameters())
        assert origins["use_system_prompt"] == CHECKPOINT
