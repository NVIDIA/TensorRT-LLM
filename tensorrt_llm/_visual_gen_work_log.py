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
"""Format VisualGen work records from fields selected by each caller."""

import json
import math
from collections.abc import Mapping

SCHEMA_VERSION = 1
ARGS_TAG = "visual_gen_args"
ENGINE_TAG = "visual_gen_engine"
REQUEST_TAG = "visual_gen_request"
DENOISE_TAG = "visual_gen_denoise"


def _normalize_floats(value: object) -> object:
    """Keep non-finite numbers distinct from missing values in strict JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, Mapping):
        return {key: _normalize_floats(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_floats(item) for item in value]
    return value


def format_work_record(tag: str, fields: Mapping[str, object]) -> str:
    """Return a tagged JSON object on one line."""
    record = {**fields, "schema_version": SCHEMA_VERSION}
    payload = json.dumps(_normalize_floats(record), allow_nan=False, default=str, sort_keys=True)
    return tag + ": " + payload
