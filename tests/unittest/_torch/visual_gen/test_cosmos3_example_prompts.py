# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt and action-file resolution in the Cosmos3 example CLI.

``--prompt``/``--negative_prompt`` take literal text or a file path; the
``*_file`` variants take a path only. Passing a checkpoint's structured caption
file to ``--prompt`` used to silently generate from the path string itself.

``--action_json`` takes the trajectory itself, or an object that also names the
embodiment of each action row.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from cosmos3_fixtures import bare_resolver

from tensorrt_llm._torch.visual_gen.models.cosmos3.action import ACTION_MODE_POLICY
from tensorrt_llm._torch.visual_gen.models.cosmos3.defaults import (
    VIDEO_RES_SIZE_INFO,
    find_closest_target_size,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.parameter_resolver import RequestParameters

pytestmark = pytest.mark.cpu_only

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_EXAMPLE_DIR = _PROJECT_ROOT / "examples" / "visual_gen" / "models" / "cosmos3"


def _load_example_module():
    spec = importlib.util.spec_from_file_location(
        "cosmos3_example_cli", _EXAMPLE_DIR / "cosmos3.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cosmos3 = _load_example_module()


def _resolve(prompt=None, prompt_file=None, **kwargs):
    kwargs.setdefault("image_path", None)
    kwargs.setdefault("enable_audio", False)
    kwargs.setdefault("output_type", "video")
    return cosmos3.resolve_prompt_and_options(prompt=prompt, prompt_file=prompt_file, **kwargs)


class TestPromptAcceptsTextOrPath:
    def test_literal_text_is_used_verbatim(self):
        prompt, _, _, _ = _resolve(prompt="A cute puppy playing with a ball")
        assert prompt == "A cute puppy playing with a ball"

    def test_path_shaped_text_stays_literal_when_no_such_file(self):
        """A non-existent path is a prompt, not an error -- prompts may contain slashes."""
        prompt, _, _, _ = _resolve(prompt="assets/example_i2v_prompt.json")
        assert prompt == "assets/example_i2v_prompt.json"

    def test_structured_caption_file_becomes_the_prompt(self, tmp_path):
        """A checkpoint's assets/*_prompt.json has no 'prompt' key; the object *is* the caption."""
        caption = {"subjects": [{"description": "A car"}], "lighting": "overcast"}
        path = tmp_path / "example_i2v_prompt.json"
        path.write_text(json.dumps(caption), encoding="utf-8")

        prompt, _, _, _ = _resolve(prompt=str(path))

        assert json.loads(prompt) == caption

    def test_omni_prompt_file_supplies_options(self, tmp_path):
        path = tmp_path / "i2v.json"
        path.write_text(
            json.dumps(
                {
                    "model_mode": "text2image",
                    "prompt": "a lighthouse",
                    "vision_path": "frame.jpg",
                    "enable_audio": True,
                }
            ),
            encoding="utf-8",
        )

        prompt, image, enable_audio, output_type = _resolve(prompt=str(path))

        assert prompt == "a lighthouse"
        assert image == "frame.jpg"
        assert enable_audio is True
        assert output_type == "image"

    def test_nested_structured_prompt_is_serialized_at_request_boundary(self, tmp_path):
        """The client transports model-specific JSON; the pipeline does not create it."""
        caption = {
            "cinematography": {"framing": "concatenated robot camera views"},
            "actions": [{"time": "0:00-0:02", "description": "Pick up the cup."}],
            "fps": 15.0,
        }
        path = tmp_path / "policy.json"
        path.write_text(
            json.dumps(
                {
                    "prompt": caption,
                    "vision_path": "observation.png",
                }
            ),
            encoding="utf-8",
        )

        prompt, image, _, _ = _resolve(prompt=str(path))

        assert json.loads(prompt) == caption
        assert image == "observation.png"

    def test_plain_text_file(self, tmp_path):
        path = tmp_path / "prompt.txt"
        path.write_text("  the camera pans right  \n", encoding="utf-8")

        prompt, _, _, _ = _resolve(prompt=str(path))

        assert prompt == "the camera pans right"

    def test_prompt_file_path_overrides_prompt_file_flag(self, tmp_path):
        override = tmp_path / "override.json"
        override.write_text(json.dumps({"prompt": "from --prompt"}), encoding="utf-8")
        base = tmp_path / "base.json"
        base.write_text(json.dumps({"prompt": "from --prompt_file"}), encoding="utf-8")

        prompt, _, _, _ = _resolve(prompt=str(override), prompt_file=str(base))

        assert prompt == "from --prompt"

    def test_explicit_image_path_wins_over_prompt_file_vision_path(self, tmp_path):
        path = tmp_path / "i2v.json"
        path.write_text(
            json.dumps({"prompt": "a lighthouse", "vision_path": "from_file.jpg"}),
            encoding="utf-8",
        )

        _, image, _, _ = _resolve(prompt=str(path), image_path="from_cli.jpg")

        assert image == "from_cli.jpg"


class TestPromptFileIsStrict:
    def test_missing_file_raises(self):
        with pytest.raises(ValueError, match="does not exist"):
            cosmos3.load_prompt_file("no/such/prompt.json")

    def test_literal_text_raises(self):
        with pytest.raises(ValueError, match="does not exist"):
            cosmos3.load_prompt_file("The camera slowly pans right across the scene")

    def test_empty_prompt_field_raises(self, tmp_path):
        path = tmp_path / "empty.json"
        path.write_text(json.dumps({"prompt": ""}), encoding="utf-8")
        with pytest.raises(ValueError, match="non-empty 'prompt' field"):
            cosmos3.load_prompt_file(str(path))

    def test_empty_object_raises(self, tmp_path):
        path = tmp_path / "empty.json"
        path.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="empty JSON object"):
            cosmos3.load_prompt_file(str(path))

    def test_json_array_raises(self, tmp_path):
        path = tmp_path / "list.json"
        path.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object or text"):
            cosmos3.load_prompt_file(str(path))

    def test_nested_prompt_array_raises(self, tmp_path):
        path = tmp_path / "list-prompt.json"
        path.write_text(json.dumps({"prompt": ["not", "caption"]}), encoding="utf-8")
        with pytest.raises(ValueError, match="must be text or a JSON object"):
            cosmos3.load_prompt_file(str(path))

    def test_no_prompt_source_raises(self):
        with pytest.raises(ValueError, match="Provide --prompt or --prompt_file"):
            _resolve(prompt=None, prompt_file=None)


class TestNegativePromptResolution:
    def _resolve(self, negative_prompt=None, negative_prompt_file=None):
        return cosmos3.resolve_negative_prompt(
            negative_prompt=negative_prompt, negative_prompt_file=negative_prompt_file
        )

    def test_literal_text_is_used_verbatim(self):
        assert self._resolve(negative_prompt="blurry, low quality") == "blurry, low quality"

    def test_empty_string_disables_the_default(self):
        assert self._resolve(negative_prompt="") == ""

    def test_path_loads_the_file(self, tmp_path):
        path = tmp_path / "negative_prompt.json"
        path.write_text(json.dumps({"subjects": ["blurry"]}), encoding="utf-8")

        assert json.loads(self._resolve(negative_prompt=str(path))) == {"subjects": ["blurry"]}

    def test_negative_prompt_overrides_negative_prompt_file(self, tmp_path):
        path = tmp_path / "negative_prompt.json"
        path.write_text(json.dumps({"subjects": ["from file"]}), encoding="utf-8")

        assert self._resolve(negative_prompt="from flag", negative_prompt_file=str(path)) == (
            "from flag"
        )

    def test_negative_prompt_file_is_used_when_no_flag(self, tmp_path):
        path = tmp_path / "negative_prompt.json"
        path.write_text(json.dumps({"subjects": ["from file"]}), encoding="utf-8")

        assert json.loads(self._resolve(negative_prompt_file=str(path))) == {
            "subjects": ["from file"]
        }

    def test_falls_back_to_bundled_default(self):
        assert self._resolve() == cosmos3.load_negative_prompt_file(
            cosmos3.DEFAULT_NEGATIVE_PROMPT_FILE
        )

    def test_missing_negative_prompt_file_raises(self):
        with pytest.raises(ValueError, match="does not exist"):
            self._resolve(negative_prompt_file="no/such/negative.json")


class TestNegativePromptFile:
    def test_structured_object_is_serialized(self, tmp_path):
        payload = {"subjects": [{"description": "Blurry"}]}
        path = tmp_path / "negative_prompt.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        assert json.loads(cosmos3.load_negative_prompt_file(str(path))) == payload

    def test_plain_text_file(self, tmp_path):
        path = tmp_path / "negative.txt"
        path.write_text("blurry, low quality\n", encoding="utf-8")

        assert cosmos3.load_negative_prompt_file(str(path)) == "blurry, low quality"

    def test_missing_file_raises(self):
        with pytest.raises(ValueError, match="does not exist"):
            cosmos3.load_negative_prompt_file("no/such/negative.json")


class TestActionJson:
    """``--action_json`` holds the trajectory itself, or an object with the trajectory
    and the embodiment of each action row."""

    ROWS = [[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]]

    def _extra_params(self, tmp_path, payload):
        path = tmp_path / "action.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return cosmos3._action_extra_params(str(path))

    def test_bare_trajectory_is_the_action(self, tmp_path):
        assert self._extra_params(tmp_path, self.ROWS) == {"action": self.ROWS}

    def test_row_names_become_the_domain_name_list(self, tmp_path):
        """The names go out under the request's ``domain_name``; other keys are dropped."""
        names = ["agibotworld", "agibotworld", "abc_yam"]
        payload = {"action": self.ROWS, "domain_names": names, "fps": 30}

        assert self._extra_params(tmp_path, payload) == {"action": self.ROWS, "domain_name": names}

    @pytest.mark.parametrize("row_names", [{}, {"domain_names": []}, {"domain_names": None}])
    def test_object_without_row_names_sets_no_domain(self, tmp_path, row_names):
        """No ``domain_name`` entry, so one given on the command line stays in the request."""
        payload = {"action": self.ROWS, **row_names}

        assert self._extra_params(tmp_path, payload) == {"action": self.ROWS}

    def test_object_without_action_raises(self, tmp_path):
        payload = {"trajectory": self.ROWS, "domain_names": ["agibotworld"]}
        with pytest.raises(
            ValueError,
            match=r"without an 'action' or 'data' key \(keys: \['domain_names', 'trajectory'\]\)",
        ):
            self._extra_params(tmp_path, payload)

    @pytest.mark.parametrize(
        "command_line",
        [
            {"domain_id": 16},
            {"domain_name": "abc_yam"},
            {"domain_name": "abc_yam", "domain_id": 16},
        ],
    )
    @pytest.mark.parametrize(
        "in_file",
        [{"domain_names": ["agibotworld", "agibotworld", "abc_yam"]}, {"domain_id": 15}],
    )
    def test_file_embodiment_replaces_the_command_lines(self, tmp_path, command_line, in_file):
        """Whichever selector each source uses, the request ends with the file's alone."""
        path = tmp_path / "action.json"
        path.write_text(json.dumps({"action": self.ROWS, **in_file}), encoding="utf-8")
        extra_params = {"action_mode": "forward_dynamics", **command_line}
        cosmos3._apply_action_json(extra_params, str(path))
        expected = (
            {"domain_name": in_file["domain_names"]} if "domain_names" in in_file else in_file
        )
        assert extra_params == {"action_mode": "forward_dynamics", "action": self.ROWS, **expected}

    @staticmethod
    def _policy_args(action_json, **selectors):
        import argparse

        fields = dict(
            action_mode="policy",
            action_json=action_json,
            image_path=None,
            video_path=None,
            enable_audio=False,
            output_type="video",
            raw_action_dim=None,
            domain_name=None,
            domain_id=None,
        )
        return argparse.Namespace(**{**fields, **selectors})

    @pytest.mark.parametrize("in_file", [{"domain_name": "abc_yam"}, {"domain_id": 16}])
    @pytest.mark.parametrize("mode", ["policy", "inverse_dynamics"])
    def test_file_embodiment_satisfies_the_embodiment_requirement(self, tmp_path, mode, in_file):
        """A state file that names the embodiment needs no embodiment flag."""
        path = tmp_path / "state.json"
        path.write_text(json.dumps({"action": self.ROWS, **in_file}), encoding="utf-8")
        args = self._policy_args(str(path), action_mode=mode, video_path="clip.mp4")
        cosmos3._validate_action_args(args, resolved_image_path="first_frame.png")

    @pytest.mark.parametrize("state", [ROWS, {"action": ROWS}])
    def test_policy_without_any_embodiment_is_rejected(self, tmp_path, state):
        path = tmp_path / "state.json"
        path.write_text(json.dumps(state), encoding="utf-8")
        with pytest.raises(SystemExit, match="names the embodiment"):
            cosmos3._validate_action_args(
                self._policy_args(str(path)), resolved_image_path="first_frame.png"
            )

    def test_file_without_embodiment_keeps_the_command_lines(self, tmp_path):
        path = tmp_path / "action.json"
        path.write_text(json.dumps(self.ROWS), encoding="utf-8")
        extra_params = {"domain_name": "abc_yam", "domain_id": 16}
        cosmos3._apply_action_json(extra_params, str(path))
        assert extra_params == {"domain_name": "abc_yam", "domain_id": 16, "action": self.ROWS}

    def test_request_shaped_object_keeps_its_embodiment(self, tmp_path):
        """``domain_name`` (one name or one per row) and ``domain_id`` are request keys;
        a file that uses them keeps its embodiment."""
        assert self._extra_params(tmp_path, {"action": self.ROWS, "domain_name": "abc_yam"}) == {
            "action": self.ROWS,
            "domain_name": "abc_yam",
        }
        assert self._extra_params(tmp_path, {"action": self.ROWS, "domain_id": 16}) == {
            "action": self.ROWS,
            "domain_id": 16,
        }

    @pytest.mark.parametrize(
        "request_embodiment",
        [
            {"domain_name": ["agibotworld", "agibotworld", "abc_yam"]},
            {"domain_name": "agibotworld"},
            {"domain_id": 15},
            {"domain_name": "agibotworld", "domain_id": 15},
        ],
    )
    def test_saved_action_file_reads_back(self, tmp_path, request_embodiment):
        """What ``_save_action_output`` writes for a request, ``--action_json`` reads back
        as that request's trajectory and embodiment."""
        import torch

        path = tmp_path / "saved.json"
        output = type("Output", (), {"action": torch.tensor([self.ROWS])})()
        cosmos3._save_action_output(
            output, str(path), dict(request_embodiment), action_mode="forward_dynamics"
        )
        assert cosmos3._action_extra_params(str(path)) == {
            "action": self.ROWS,
            **request_embodiment,
        }


class TestShippedPromptFiles:
    """The files this README tells users to pass must actually load."""

    @pytest.mark.parametrize(
        "name",
        [
            "t2v",
            "t2i",
            "i2v",
            "v2v",
            "t2av",
            "action_policy",
            "action_forward_dynamics",
            "action_inverse_dynamics",
            "action_edge_policy_droid",
        ],
    )
    def test_bundled_prompt_files_load(self, name: str) -> None:
        data = cosmos3.load_prompt_file(f"prompts/{name}.json")
        assert data["prompt"]

    @pytest.mark.parametrize(
        ("name", "domain_name"),
        [
            ("action_policy", "bridge_orig_lerobot"),
            ("action_forward_dynamics", "av"),
            ("action_inverse_dynamics", "bridge_orig_lerobot"),
        ],
    )
    def test_action_prompt_matches_example_domain(self, name: str, domain_name: str) -> None:
        data = cosmos3.load_prompt_file(f"prompts/{name}.json")
        prompt = json.loads(data["prompt"])
        config = bare_resolver("qwen3").request(
            RequestParameters(action_mode="forward_dynamics", domain_name=domain_name)
        )

        assert list(prompt) == [
            "cinematography",
            "actions",
            "duration",
            "fps",
            "resolution",
            "aspect_ratio",
        ]
        assert prompt["cinematography"] == {
            "framing": "This video is captured from a first-person perspective looking at the scene."
        }
        duration_seconds = config.num_frames / config.frame_rate
        minutes, seconds = divmod(round(duration_seconds), 60)
        assert prompt["duration"] == f"{int(duration_seconds)}s"
        assert prompt["actions"][0]["time"] == f"0:00-{minutes}:{seconds:02d}"
        assert prompt["fps"] == config.frame_rate
        width, height = find_closest_target_size(720, 1280, config.action_resolution)
        assert prompt["resolution"] == {"H": height, "W": width}
        assert VIDEO_RES_SIZE_INFO[str(config.action_resolution)][prompt["aspect_ratio"]] == (
            width,
            height,
        )

    def test_edge_policy_prompt_matches_checkpoint_defaults(self):
        data = cosmos3.load_prompt_file("prompts/action_edge_policy_droid.json")
        prompt = json.loads(data["prompt"])
        policy = {"action_chunk_size": 32, "conditioning_fps": 15.0, "domain_name": "droid_lerobot"}
        config = bare_resolver("nemotron_dense", policy=policy).request(
            RequestParameters(action_mode=ACTION_MODE_POLICY)
        )

        duration_seconds = config.num_frames / config.frame_rate
        minutes, seconds = divmod(round(duration_seconds), 60)
        assert prompt["duration"] == f"{int(duration_seconds)}s"
        assert prompt["actions"][0]["time"] == f"0:00-{minutes}:{seconds:02d}"
        assert prompt["fps"] == config.frame_rate
        width, height = find_closest_target_size(544, 736, config.action_resolution)
        assert prompt["resolution"] == {"H": height, "W": width}
        width, height = VIDEO_RES_SIZE_INFO[str(config.action_resolution)][prompt["aspect_ratio"]]
        assert prompt["resolution"] == {"H": height, "W": width}

    def test_default_prompt_file(self):
        assert cosmos3.load_prompt_file(cosmos3.DEFAULT_PROMPT_FILE)["prompt"]

    def test_default_negative_prompt_file(self):
        assert cosmos3.load_negative_prompt_file(cosmos3.DEFAULT_NEGATIVE_PROMPT_FILE)
