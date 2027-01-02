# Copyright (c) 2026 SandAI. All Rights Reserved.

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
"""Prompt text of MAGI-2: structured prompts, the image reference and the default negative prompt."""

import json
from collections.abc import Callable
from typing import Any

# Names the conditioning image in the prompt. The transformer marks the image with its embedding.
FIGURE_MARK = "<Figure 1>"
_IMAGE_REFERENCE = f"The first frame refers to {FIGURE_MARK}"

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people in "
    "the background, walking backwards, low quality, worst quality, poor quality, noise, "
    "background noise, hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, "
    "digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, "
    "over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, "
    "tinny, thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring "
    "transition, sudden silence, looping artifact, music, instrumental, sirens, alarms, crowd "
    "noise, unrelated sound effects, chaotic, disorganized, messy, cheap sound, emotionless, flat "
    "delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, "
    "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, "
    "insincere, fake emotion, exaggerated, overly dramatic, melodramatic, cheesy, cringey, "
    "hesitant, unconfident, tired, weak voice, stuttering, stammering, mumbling, slurred speech, "
    "mispronounced, bad articulation, lisp, vocal fry, creaky voice, mouth clicks, lip smacks, "
    "wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, coughing, clearing "
    "throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural "
    "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background "
    "talking, out of tune, off-key, autotune artifacts"
)


def add_image_reference(prompt: str) -> str:
    """Mention the conditioning image: a field of a structured prompt, else a suffix."""
    try:
        parsed = json.loads(prompt)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return json.dumps(parsed | {"reference_layer": [_IMAGE_REFERENCE]}, ensure_ascii=False)
    return f"{prompt}reference_layer:{_IMAGE_REFERENCE}"


def _strip_empty(value: Any) -> Any:
    if isinstance(value, dict):
        items = ((key, _strip_empty(item)) for key, item in value.items())
        return {key: item for key, item in items if item is not None and item != [] and item != {}}
    if isinstance(value, list):
        return [_strip_empty(item) for item in value if item is not None]
    return value


def _line(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split())


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _dicts(value: Any) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _section(heading: str, items: Any, row: Callable[[dict], str]) -> list[str]:
    """One row per dict in ``items``. The official code prints the heading of any list with items."""
    return [heading, *map(row, _dicts(items))] if isinstance(items, list) and items else []


def _join(separator: str, *parts: str) -> str:
    return separator.join(part for part in parts if part)


def _labeled(**parts: Any) -> list[str]:
    return [f"{label}={_line(value)}" for label, value in parts.items() if _line(value)]


def _subject_row(subject: dict) -> str:
    row = " - " + _join(" | ", _line(subject.get("subject_id")), _line(subject.get("description")))
    if place := _join("; ", _line(subject.get("position")), _line(subject.get("orientation"))):
        row += f" ({place})"
    visual = _dict(subject.get("visual_attributes"))
    names = ("gender", "age_group", "ethnicity", "clothing", "appearance_details")
    if attributes := _labeled(**{name: visual.get(name) for name in names}):
        row += " :: " + "; ".join(attributes)
    return row


def _object_row(item: dict) -> str:
    row = " - " + _join(" | ", _line(item.get("object_id")), _line(item.get("description")))
    if details := _join("; ", _line(item.get("shape_and_color")), _line(item.get("position"))):
        row += " :: " + details
    return row


def _segment_rows(segment: dict) -> str:
    basic = _dict(segment.get("segment_basic_info"))
    times = _line(basic.get("timestamp_range"))
    rows = [_join(" ", " -", times, _line(basic.get("segment_description")))]
    for dialogue in _dicts(_dict(segment.get("audio")).get("dialogue_lines")):
        if text := _line(dialogue.get("text")):
            row = f"   - {_join(' ', 'dialogue', _line(dialogue.get('speaker')))}: {text}"
            times = _line(dialogue.get("timestamp"))
            rows.append(f"{row} ({times})" if times else row)
    for label, group, id_name, state_name, fields in (
        (
            "action",
            "alive_subjects",
            "subject_id",
            "action",
            ("primary_action", "interaction", "facial_expression"),
        ),
        ("objects", "objects", "object_id", "dynamic_state", ("state_change", "motion_detail")),
    ):
        for item in _dicts(segment.get(group)):
            state = _dict(item.get(state_name))
            if text := _join("; ", *(_line(state.get(field)) for field in fields)):
                rows.append(f"   - {label} {_line(item.get(id_name))}: {text}")
    return "\n".join(rows)


def prompt_to_text(prompt: str) -> str:
    """Lay out a structured JSON prompt as the text the model was trained on.

    Prompts that are not a JSON object with a ``global_layer`` are returned unchanged.
    """
    try:
        parsed = _strip_empty(json.loads(prompt))
    except json.JSONDecodeError:
        return prompt
    if not isinstance(parsed, dict) or "global_layer" not in parsed:
        return prompt
    scene = _dict(parsed["global_layer"])
    lines = []

    context, description = _line(scene.get("context")), _line(scene.get("description"))
    if context or description:
        lines += [f"context: {context}" if context else "context", description]

    aesthetics = _dict(scene.get("aesthetics"))
    if parts := _labeled(
        style=aesthetics.get("style"),
        mood=aesthetics.get("mood_atmosphere"),
        color=aesthetics.get("color_scheme"),
    ):
        lines.append("aesthetics: " + "; ".join(parts))

    audio = _dict(scene.get("audio_baseline"))
    dialogue = _dict(audio.get("dialogue"))
    parts = _labeled(language=dialogue.get("language"))
    speakers = dialogue.get("speaker_tags", [])
    if speakers := speakers if isinstance(speakers, list) else [speakers]:
        parts.append("speakers=" + ",".join(map(_line, speakers)))
    parts += _labeled(ambience=audio.get("ambience"))
    if parts:
        lines.append("audio: " + "; ".join(parts))

    lines += _section("subjects:", scene.get("alive_subjects_static"), _subject_row)
    lines += _section("objects:", scene.get("objects_static"), _object_row)
    segments = _dict(parsed.get("dynamic_layer")).get("timeline_segments")
    lines += _section("timeline:", segments, _segment_rows)

    references = parsed.get("reference_layer")
    if isinstance(references, list):
        lines += map(str, references)
    return "\n".join(line for line in lines if line.strip())
