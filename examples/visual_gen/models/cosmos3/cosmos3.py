#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Cosmos3 Text(+Image/Video)-to-Video(+Audio) generation.

One checkpoint serves T2V, T2I, I2V/TI2V, V2V, Transfer and T2AV;
``prompts/`` holds a prompt file per mode and ``--help`` lists the flags.
See ``README.md`` in this directory for the checkpoints, guardrail setup,
deployment configs, and a worked command line per mode.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from tensorrt_llm import VisualGen, VisualGenArgs
from tensorrt_llm._torch.visual_gen.models.cosmos3.transfer import TRANSFER_HINT_KEYS
from tensorrt_llm.visual_gen import MediaRef

_SCRIPT_DIR = Path(__file__).resolve().parent
_ACTION_MODES = ("policy", "forward_dynamics", "inverse_dynamics")
_TENSOR_OUTPUT_SUFFIXES = {".pt", ".safetensors"}

DEFAULT_PROMPT_FILE = "prompts/t2v.json"
DEFAULT_NEGATIVE_PROMPT_FILE = "cosmos3_negative_prompt.json"


def _resolve_path(path: str) -> str:
    candidate = Path(path)
    if candidate.is_file():
        return str(candidate.resolve())
    relative_to_script = _SCRIPT_DIR / path
    if relative_to_script.is_file():
        return str(relative_to_script.resolve())
    return path


def _load_transfer_controls(extra_params: dict[str, Any]) -> None:
    """Read precomputed transfer controls into ``control`` bytes, client-side.

    A hint may name a control file (``{"edge": "ctrl.mp4"}`` or
    ``{"edge": {"control_path": "ctrl.mp4"}}``); the worker only accepts encoded
    bytes, so the media is read here.
    """
    for key in TRANSFER_HINT_KEYS:
        hint = extra_params.get(key)
        if isinstance(hint, str):
            hint = {"control_path": hint}
        if not isinstance(hint, dict):
            continue
        control_path = hint.pop("control_path", None)
        if control_path is None:
            continue
        if not isinstance(control_path, str) or not control_path.strip():
            raise ValueError(
                f"--extra_params {key}.control_path must be a non-empty file path, "
                f"got {control_path!r}."
            )
        hint["control"] = Path(_resolve_path(control_path)).read_bytes()
        extra_params[key] = hint


def _action_extra_params(path: str) -> dict[str, Any]:
    """Read an ``--action_json`` file into ``extra_params`` entries.

    The file holds one of:

    - the trajectory (or state) itself;
    - an object ``{"action": [T, D], "domain_names": [T]}`` that also names the
      embodiment of each action row;
    - the action file this script writes (``--action_output_path``): the rows
      under ``data``, the embodiment under ``domain_name`` / ``domain_id``.

    Per-row names go out as a ``domain_name`` list, which the pipeline resolves
    against the checkpoint's embodiment table; a ``domain_name`` and a ``domain_id``
    the file gives are both kept, for the pipeline to check against each other. Other
    keys of the object are ignored.
    """
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        return {"action": payload}
    rows_key = next((key for key in ("action", "data") if key in payload), None)
    if rows_key is None:
        raise ValueError(
            f"--action_json {path!r} holds an object without an 'action' or 'data' key "
            f"(keys: {sorted(payload)})."
        )
    extra_params = {"action": payload[rows_key]}
    names = payload.get("domain_names") or payload.get("domain_name")
    if names:
        extra_params["domain_name"] = names
    if payload.get("domain_id") is not None:
        extra_params["domain_id"] = payload["domain_id"]
    return extra_params


def _apply_action_json(extra_params: dict[str, Any], path: str) -> None:
    """Put an ``--action_json`` file's entries into ``extra_params``.

    An embodiment the file names replaces the command line's ``domain_name`` and
    ``domain_id`` together, so the request never mixes the two sources.
    """
    from_file = _action_extra_params(path)
    if "domain_name" in from_file or "domain_id" in from_file:
        extra_params.pop("domain_name", None)
        extra_params.pop("domain_id", None)
    extra_params.update(from_file)


def _json_object(text: str) -> dict[str, Any]:
    """Argparse type for a JSON *object*.

    ``json.loads`` alone also accepts arrays, scalars and null, which then
    either fail deep in the merge or, for ``[]``, succeed while doing nothing.
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError(
            f"expected a JSON object, got {type(value).__name__}: {text!r}"
        )
    return value


def _is_prompt_file(value: str) -> bool:
    """Whether a ``--prompt``/``--negative_prompt`` value names an existing file."""
    return bool(value) and os.path.isfile(_resolve_path(value))


def _read_prompt_payload(path: str) -> Any:
    """Read a prompt file, decoding it as JSON when it parses and as text otherwise."""
    resolved = _resolve_path(path)
    if not os.path.isfile(resolved):
        raise ValueError(f"Prompt file {path!r} does not exist (resolved to {resolved!r}).")
    with open(resolved, encoding="utf-8") as f:
        raw = f.read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()


def load_prompt_file(path: str) -> Dict[str, Any]:
    """Load a Cosmos3 prompt file.

    Three shapes are accepted: an omni prompt object (``prompt`` plus optional
    ``vision_path`` / ``model_mode`` / ``enable_audio``), a structured caption
    object such as the ``assets/*_prompt.json`` files shipped with a checkpoint,
    or plain text. The latter two carry no options, so they yield ``prompt`` only.
    """
    data = _read_prompt_payload(path)
    if isinstance(data, str):
        if not data:
            raise ValueError(f"Prompt file {path!r} is empty.")
        return {"prompt": data}
    if not isinstance(data, dict):
        raise ValueError(
            f"Prompt file {path!r} must hold a JSON object or text, got {type(data).__name__}."
        )
    if "prompt" not in data:
        if not data:
            raise ValueError(f"Prompt file {path!r} is an empty JSON object.")
        return {"prompt": json.dumps(data)}
    if not data["prompt"]:
        raise ValueError(f"Prompt file {path!r} is missing a non-empty 'prompt' field.")
    if isinstance(data["prompt"], dict):
        data["prompt"] = json.dumps(data["prompt"])
    elif not isinstance(data["prompt"], str):
        raise ValueError(
            f"Prompt file {path!r} 'prompt' must be text or a JSON object, "
            f"got {type(data['prompt']).__name__}."
        )
    return data


def load_negative_prompt_file(path: str) -> str:
    """Load a negative prompt file (structured JSON object or plain text)."""
    data = _read_prompt_payload(path)
    if isinstance(data, dict):
        return json.dumps(data)
    if isinstance(data, str):
        return data
    raise ValueError(
        f"Negative prompt file {path!r} must hold a JSON object or text, got {type(data).__name__}."
    )


def resolve_negative_prompt(
    *,
    negative_prompt: Optional[str],
    negative_prompt_file: Optional[str],
) -> str:
    """Pick the negative prompt: ``--negative_prompt``, then the file, then the default."""
    if negative_prompt is not None:
        # --negative_prompt takes either literal text or a path to a prompt file.
        if _is_prompt_file(negative_prompt):
            return load_negative_prompt_file(negative_prompt)
        return negative_prompt
    return load_negative_prompt_file(negative_prompt_file or DEFAULT_NEGATIVE_PROMPT_FILE)


def resolve_prompt_and_options(
    *,
    prompt: str | None,
    prompt_file: str | None,
    image_path: str | None,
    enable_audio: bool,
    output_type: str,
) -> tuple[str, str | None, bool, str]:
    """Merge CLI args with optional prompt-file defaults."""
    prompt_data: dict[str, Any] = {}
    if prompt_file is not None:
        prompt_data = load_prompt_file(prompt_file)

    inline_prompt: Optional[str] = None
    if prompt is not None:
        # --prompt takes either literal text or a path to a prompt file.
        if _is_prompt_file(prompt):
            prompt_data = {**prompt_data, **load_prompt_file(prompt)}
        else:
            inline_prompt = prompt

    resolved_prompt = inline_prompt
    if resolved_prompt is None:
        resolved_prompt = prompt_data.get("prompt")
    if not resolved_prompt:
        raise ValueError("Provide --prompt or --prompt_file with a 'prompt' field.")

    resolved_image = image_path
    if resolved_image is None:
        resolved_image = prompt_data.get("vision_path") or prompt_data.get("image_path")

    resolved_enable_audio = enable_audio or bool(prompt_data.get("enable_audio", False))

    resolved_output_type = output_type
    model_mode = str(prompt_data.get("model_mode", "")).lower()
    if model_mode == "text2image" and output_type == "video":
        resolved_output_type = "image"

    return resolved_prompt, resolved_image, resolved_enable_audio, resolved_output_type


def _names_embodiment(args: argparse.Namespace) -> bool:
    """Whether the command line or the ``--action_json`` file selects an embodiment."""
    if (
        args.raw_action_dim is not None
        or args.domain_name is not None
        or args.domain_id is not None
    ):
        return True
    if args.action_json is None:
        return False
    from_file = _action_extra_params(args.action_json)
    return "domain_name" in from_file or "domain_id" in from_file


def _validate_action_args(
    args: argparse.Namespace, resolved_image_path: Optional[str] = None
) -> None:
    if args.action_mode is None:
        return

    # The first frame may come from --image_path or a prompt file's vision_path.
    has_first_frame = resolved_image_path is not None or args.video_path is not None

    mode = args.action_mode.strip().lower()
    if mode not in _ACTION_MODES:
        raise SystemExit(
            f"Invalid --action_mode {args.action_mode!r}; expected one of {list(_ACTION_MODES)}."
        )
    args.action_mode = mode
    if args.enable_audio:
        raise SystemExit("Cosmos3 does not support joint action and audio generation.")
    if args.output_type != "video":
        raise SystemExit("Action generation requires --output_type video.")

    if mode == "forward_dynamics":
        if args.action_json is None:
            raise SystemExit(f"{mode} requires --action_json.")
        if not has_first_frame:
            raise SystemExit(
                f"{mode} requires --image_path, a prompt-file vision_path, or --video_path "
                "for the first frame."
            )
    elif mode == "policy":
        if not has_first_frame:
            raise SystemExit(
                f"{mode} requires --image_path, a prompt-file vision_path, or --video_path "
                "for the first frame."
            )
        if not _names_embodiment(args):
            raise SystemExit(
                f"{mode} requires --raw_action_dim, --domain_name, --domain_id, or an "
                "--action_json that names the embodiment."
            )
    elif mode == "inverse_dynamics":
        if args.video_path is None:
            raise SystemExit(f"{mode} requires --video_path (an .mp4 or .avi file).")
        if not _names_embodiment(args):
            raise SystemExit(
                f"{mode} requires --raw_action_dim, --domain_name, --domain_id, or an "
                "--action_json that names the embodiment."
            )


def _resolved_output_path(path: str, action_requested: bool) -> str:
    if not action_requested:
        return path
    output_path = Path(path)
    if output_path.suffix.lower() in _TENSOR_OUTPUT_SUFFIXES:
        return str(output_path)
    return str(output_path.with_suffix(".safetensors"))


def _default_action_output_path(output_path: str) -> str:
    stem = Path(output_path)
    return str(stem.with_suffix(".action.json"))


def _save_action_output(
    output,
    path: str,
    extra_params: dict[str, Any],
    *,
    action_mode: str,
) -> None:
    """Write the trajectory plus the request that produced it.

    The mode and embodiment are request-side facts, so they are not echoed
    back through the output schema: the embodiment is read from the request's
    ``extra_params``. A policy manifest may supply ``action_mode``.
    """
    if output.action is None:
        return

    action = output.action
    if action.ndim == 3 and action.shape[0] == 1:
        action_data = action[0].tolist()
        shape = list(action.shape[1:])
    else:
        action_data = action.tolist()
        shape = list(action.shape)

    payload = {
        "action_mode": action_mode,
        "domain_name": extra_params.get("domain_name"),
        "domain_id": extra_params.get("domain_id"),
        "raw_action_dim": action.shape[-1],
        "shape": shape,
        "dtype": str(action.dtype).replace("torch.", ""),
        "data": action_data,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Cosmos3 Text(+Image)-to-Video(+Audio) example")
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/Cosmos3-Nano",
        help="Model path or HuggingFace Hub ID "
        "(nvidia/Cosmos3-Nano, nvidia/Cosmos3-Super, nvidia/Cosmos3-Edge, "
        "nvidia/Cosmos3-Edge-Policy-DROID, nvidia/Cosmos3-Nano-Sim-Bimanual)",
    )
    parser.add_argument(
        "--visual_gen_args",
        dest="visual_gen_args",
        type=str,
        default=None,
        help="Path to YAML config (same as trtllm-serve --visual_gen_args)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Prompt text, or a path to a prompt file (overrides --prompt_file when both are set)",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=DEFAULT_PROMPT_FILE,
        help=f"Path to a prompt file; must exist (default: {DEFAULT_PROMPT_FILE})",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=None,
        help="Negative prompt text, or a path to a negative prompt file "
        f"(overrides --negative_prompt_file; default: {DEFAULT_NEGATIVE_PROMPT_FILE})",
    )
    parser.add_argument(
        "--negative_prompt_file",
        type=str,
        default=None,
        help=f"Path to a negative prompt file; must exist "
        f"(default: {DEFAULT_NEGATIVE_PROMPT_FILE})",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default=None,
        help="Optional conditioning image path for I2V/TI2V",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="cosmos3_output.mp4",
        help="Path to save the output video",
    )
    parser.add_argument(
        "--disable_duration_template",
        action="store_true",
        help=(
            "Do not append the duration sentence to the prompt. When omitted, the "
            "checkpoint's default applies: appended for Nano, Super and Edge (matching "
            "the cosmos-framework CLI), not appended for Nano Sim and for transfer."
        ),
    )
    parser.add_argument(
        "--disable_resolution_template",
        action="store_true",
        help=(
            "Do not append the resolution sentence to the prompt. When omitted, the "
            "checkpoint's default applies: appended for Nano, Super and Edge (matching "
            "the cosmos-framework CLI), not appended for Nano Sim and for transfer."
        ),
    )
    parser.add_argument(
        "--use_system_prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Prepend the Cosmos3 system prompt (--no-use_system_prompt to disable). "
            "When omitted, V2V uses it and every other mode takes the checkpoint's "
            "declared default."
        ),
    )
    parser.add_argument("--enable_audio", action="store_true", help="Enable audio generation")
    parser.add_argument(
        "--action_mode",
        type=str,
        default=None,
        choices=list(_ACTION_MODES),
        help="Action mode: policy, forward_dynamics, or inverse_dynamics",
    )
    parser.add_argument(
        "--domain_name",
        type=str,
        default=None,
        help="Embodiment domain name (e.g. bridge_orig_lerobot, av, droid_lerobot)",
    )
    parser.add_argument(
        "--domain_id",
        type=int,
        default=None,
        help="Embodiment domain id (alternative to --domain_name)",
    )
    parser.add_argument(
        "--raw_action_dim",
        type=int,
        default=None,
        help="Raw action DOF for policy/inverse_dynamics",
    )
    parser.add_argument(
        "--action_chunk_size",
        type=int,
        default=None,
        help="Action rows; the rollout is one frame longer. Defaults to the rows of "
        "--action_json in forward_dynamics, else the domain preset or model default.",
    )
    parser.add_argument(
        "--action_json",
        type=str,
        default=None,
        help=(
            "JSON file with an action trajectory [T, D] for forward_dynamics, "
            "or current model-space state [D]/[1, D] for a state-conditioned policy. "
            'For Cosmos3-Nano-Sim-Bimanual it may be an object {"action": [T, D], '
            '"domain_names": [T]}; the name per action row replaces --domain_name. '
            "An action file this script wrote is read back too"
        ),
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help=(
            "Reference video (MP4/AVI, decoded on worker NVDEC): V2V conditioning, "
            "or the observation clip for action inverse_dynamics"
        ),
    )
    parser.add_argument(
        "--action_resolution",
        type=int,
        default=None,
        choices=[256, 480, 704, 720],
        help=("Resolution bucket for action image sizing. Defaults to the domain preset or 480."),
    )
    parser.add_argument(
        "--frame_rate",
        type=float,
        default=None,
        help="Output frame rate. Defaults to the mode or domain preset.",
    )
    parser.add_argument(
        "--action_fps",
        type=float,
        default=None,
        help="Action-token temporal rate for mRoPE (Hz). Defaults to frame_rate.",
    )
    parser.add_argument(
        "--view_point",
        type=str,
        default=None,
        choices=["ego_view", "third_person_view", "wrist_view", "concat_view"],
        help=(
            "Deprecated compatibility option; accepted and ignored. Supply the trained "
            "structured action caption through --prompt or --prompt_file."
        ),
    )
    parser.add_argument(
        "--action_output_path",
        type=str,
        default=None,
        help="Path to save predicted action JSON (default: <output_stem>.action.json)",
    )
    parser.add_argument(
        "--output_type", type=str, default="video", help="Output type (video, image)"
    )
    parser.add_argument(
        "--extra_params",
        type=_json_object,
        default=None,
        help=(
            "Model-specific extra params as a JSON object, merged last (overrides "
            "flag-derived values). Keys are validated against the pipeline's "
            "extra_param_specs. Transfer example: "
            '\'{"edge": true, "blur": true, "control_guidance": 1.5}\' with --video_path, '
            'or \'{"edge": "/path/control.mp4"}\' for a precomputed control (read here and '
            "sent as encoded bytes)."
        ),
    )

    parser.add_argument(
        "--revision",
        default=None,
        help="HuggingFace Hub revision (branch, tag or commit) to download. "
        "The static FP8 builds live on the 'fp8' branch of the Nano and Super "
        "repos, so pass --revision fp8 to serve those from the Hub. Ignored "
        "when --model is a local path.",
    )

    # Guardrails
    parser.add_argument(
        "--disable_guardrails", action="store_true", help="NOT RECOMMENDED: Disable guardrails"
    )
    args = parser.parse_args()

    prompt, image_path, enable_audio, output_type = resolve_prompt_and_options(
        prompt=args.prompt,
        prompt_file=args.prompt_file,
        image_path=args.image_path,
        enable_audio=args.enable_audio,
        output_type=args.output_type,
    )
    _validate_action_args(args, resolved_image_path=image_path)

    # Engine config from shared YAML (optional); model-specific defaults apply otherwise.
    extra_args = VisualGenArgs.from_yaml(args.visual_gen_args) if args.visual_gen_args else None
    if args.revision is not None:
        extra_args = extra_args or VisualGenArgs()
        extra_args.revision = args.revision
    visual_gen = VisualGen(model=args.model, args=extra_args)

    # --- Model-specific: T2V / TI2V request construction ---
    # Query per-model defaults (resolution, steps, guidance, seed, etc.).
    params = visual_gen.default_params
    if image_path is not None:
        params.image_reference = [MediaRef(content=image_path, format="path")]

    negative_prompt = resolve_negative_prompt(
        negative_prompt=args.negative_prompt,
        negative_prompt_file=args.negative_prompt_file,
    )

    if args.disable_duration_template:
        params.extra_params["use_duration_template"] = False
    if args.disable_resolution_template:
        params.extra_params["use_resolution_template"] = False
    if args.use_system_prompt is not None:
        params.extra_params["use_system_prompt"] = args.use_system_prompt
    params.extra_params["enable_audio"] = enable_audio
    params.extra_params["use_guardrails"] = not args.disable_guardrails
    params.extra_params["output_type"] = output_type

    if args.action_mode is not None:
        params.extra_params["action_mode"] = args.action_mode
    if args.domain_name is not None:
        params.extra_params["domain_name"] = args.domain_name
    if args.domain_id is not None:
        params.extra_params["domain_id"] = args.domain_id
    if args.raw_action_dim is not None:
        params.extra_params["raw_action_dim"] = args.raw_action_dim
    if args.action_chunk_size is not None:
        params.extra_params["action_chunk_size"] = args.action_chunk_size
    if args.action_resolution is not None:
        params.extra_params["action_resolution"] = args.action_resolution
    if args.action_fps is not None:
        params.extra_params["action_fps"] = args.action_fps
    if args.frame_rate is not None:
        params.frame_rate = args.frame_rate
    if args.view_point is not None:
        params.extra_params["view_point"] = args.view_point
    if args.action_json is not None:
        _apply_action_json(params.extra_params, args.action_json)
    if args.video_path is not None:
        params.video_reference = [MediaRef(content=args.video_path, format="path")]
    if args.extra_params:
        # Merged last: explicit JSON wins over flag-derived values.
        params.extra_params.update(args.extra_params)
    # The pipeline fits the output to the reference's aspect when height/width
    # are unset, so there is nothing to do client-side.
    _load_transfer_controls(params.extra_params)

    params.negative_prompt = negative_prompt

    output = visual_gen.generate(
        inputs=prompt,
        params=params,
    )

    has_action = output.action is not None
    action_requested = args.action_mode is not None or has_action
    output_path = _resolved_output_path(args.output_path, action_requested)
    output.save(output_path)
    print(f"Saved: {output_path}")

    if has_action:
        # A checkpoint policy manifest selects policy mode inside the pipeline,
        # so action output can be present even when the request omitted the
        # generic --action_mode discriminator.
        action_mode = args.action_mode or "policy"
        action_path = args.action_output_path or _default_action_output_path(output_path)
        _save_action_output(output, action_path, params.extra_params, action_mode=action_mode)
        print(f"Saved action: {action_path}")
        print(f"Action shape: {tuple(output.action.shape)}")
    elif args.action_mode is not None:
        print("Warning: action_mode was set but the output carried no action tensor.")

    print(output.metrics)


if __name__ == "__main__":
    main()
