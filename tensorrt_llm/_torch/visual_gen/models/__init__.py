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
"""
Visual generation model pipelines.

Each model subdirectory contains:
- pipeline_*.py: Main pipeline implementation inheriting from BasePipeline
- __init__.py: Exports the pipeline class

TeaCache extractors are registered inline in each pipeline's load() method
using register_extractor_from_config().

Pipelines are registered in pipeline_registry.py's PipelineRegistry._REGISTRY dict.

Example structure:
    models/
        my_model/
            pipeline_my_model.py  # Pipeline class with inline extractor registration
            __init__.py           # Exports: __all__ = ["MyModelPipeline"]
"""

from ..modeling_v2 import register_pipelines
from ..pipeline import BasePipeline
from ..pipeline_registry import AutoPipeline, register_pipeline
from .cosmos3 import (
    Cosmos3MultiviewPipeline,
    Cosmos3OmniMoTPipeline,
    Cosmos3SimAutoPipeline,
    Cosmos3SimPipeline,
)
from .flux import Flux2Pipeline, FluxPipeline
from .flux3 import Flux3DistilledPipeline, Flux3Pipeline
from .glm_image import GlmImagePipeline
from .hunyuan_video1_5 import HunyuanVideo15Pipeline
from .ltx2 import LTX2Pipeline  # noqa: F401
from .ltx23 import LTX23Pipeline, LTX23RetakePipeline
from .qwen_image import QwenImageEditPlusPipeline, QwenImagePipeline
from .qwen_image_layered import QwenImageLayeredPipeline
from .wan import WanDMDPipeline, WanImageToVideoPipeline, WanPipeline

__all__ = [
    "AutoPipeline",
    "BasePipeline",
    "FluxPipeline",
    "Flux2Pipeline",
    "Flux3Pipeline",
    "Flux3DistilledPipeline",
    "GlmImagePipeline",
    "QwenImageEditPlusPipeline",
    "QwenImageLayeredPipeline",
    "QwenImagePipeline",
    "WanPipeline",
    "WanDMDPipeline",
    "WanImageToVideoPipeline",
    "Cosmos3OmniMoTPipeline",
    "Cosmos3SimPipeline",
    "Cosmos3MultiviewPipeline",
    "Cosmos3SimAutoPipeline",
    "LTX23Pipeline",
    "LTX23RetakePipeline",
    "register_pipeline",
    "HunyuanVideo15Pipeline",
]

register_pipelines()
