# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.magi2.components.prompt import (
    add_image_reference,
    prompt_to_text,
)

pytestmark = pytest.mark.cpu_only

_STRUCTURED = {
    "global_layer": {
        "context": "A quiet harbor at dawn.",
        "aesthetics": {"style": "documentary", "mood_atmosphere": "calm"},
        "audio_baseline": {
            "dialogue": {"language": "English", "speaker_tags": ["S1"]},
            "ambience": "soft waves",
        },
        "alive_subjects_static": [
            {
                "subject_id": "S1",
                "description": "a fisher",
                "position": "left",
                "orientation": "facing right",
                "visual_attributes": {"clothing": "yellow coat"},
            }
        ],
        "objects_static": [
            {
                "object_id": "O1",
                "description": "a wooden boat",
                "shape_and_color": "blue hull",
            }
        ],
    },
    "dynamic_layer": {
        "timeline_segments": [
            {
                "segment_basic_info": {
                    "timestamp_range": "0-10s",
                    "segment_description": "The fisher unties the boat.",
                },
                "audio": {
                    "dialogue_lines": [
                        {"speaker": "S1", "text": "Time to go.", "timestamp": "2-4s"}
                    ]
                },
                "alive_subjects": [
                    {"subject_id": "S1", "action": {"primary_action": "pulls the rope"}}
                ],
                "objects": [
                    {"object_id": "O1", "dynamic_state": {"motion_detail": "rocks gently"}}
                ],
            }
        ]
    },
}
# The output of the official formatter for this prompt.
_EXPECTED = """\
context: A quiet harbor at dawn.
aesthetics: style=documentary; mood=calm
audio: language=English; speakers=S1; ambience=soft waves
subjects:
 - S1 | a fisher (left; facing right) :: clothing=yellow coat
objects:
 - O1 | a wooden boat :: blue hull
timeline:
 - 0-10s The fisher unties the boat.
   - dialogue S1: Time to go. (2-4s)
   - action S1: pulls the rope
   - objects O1: rocks gently"""
_REFERENCE = "The first frame refers to <Figure 1>"


def test_structured_prompt_matches_the_official_layout() -> None:
    prompt = json.dumps(_STRUCTURED)
    assert prompt_to_text(prompt) == _EXPECTED
    assert prompt_to_text(add_image_reference(prompt)) == f"{_EXPECTED}\n{_REFERENCE}"


def test_plain_prompt_is_kept() -> None:
    assert prompt_to_text("A boat.") == "A boat."
    assert add_image_reference("A boat.") == f"A boat.reference_layer:{_REFERENCE}"


def test_list_without_dicts_keeps_its_heading() -> None:
    prompt = json.dumps({"global_layer": {"context": "A harbor.", "objects_static": ["a boat"]}})
    assert prompt_to_text(prompt) == "context: A harbor.\nobjects:"
