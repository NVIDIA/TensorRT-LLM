# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from tensorrt_llm.inputs.model_config import resolve_top_level_model_type


def test_resolve_top_level_model_type_prefers_composite_class_attribute():
    class CompositeConfig:
        model_type = "top_level"

        def __init__(self):
            self.model_type = "text_model"

    assert resolve_top_level_model_type(CompositeConfig()) == "top_level"

    class FlattenedTextConfig:
        model_type = "text_model"
        media_model_type = "composite_media"

        def __init__(self, media_config=None):
            self.media_config = media_config

        def get_media_config(self):
            raise AssertionError("resolve_top_level_model_type must not rebuild the composite")

    assert resolve_top_level_model_type(FlattenedTextConfig({"vision_config": {}})) == (
        "composite_media"
    )
    assert resolve_top_level_model_type(FlattenedTextConfig(None)) == "text_model"


def test_resolve_top_level_model_type_uses_instance_fallback():
    assert resolve_top_level_model_type(SimpleNamespace(model_type="model")) == "model"
    assert resolve_top_level_model_type(SimpleNamespace(model_type=None)) == ""
