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
"""Generate Sphinx reStructuredText pages from `contracts/engine/**/*.proto` at doc-build time."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sphinx.application import Sphinx

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PLUGIN_PATH = _REPO_ROOT / "scripts" / "protoc_gen_trtllm_sphinx.py"


def _generate_contract_rst(app: Sphinx) -> None:
    proto_root = _REPO_ROOT / "contracts"
    if not (proto_root / "engine").is_dir():
        return
    spec = importlib.util.spec_from_file_location("protoc_gen_trtllm_sphinx", _PLUGIN_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load protoc Sphinx plugin from {_PLUGIN_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    rst_root = Path(app.srcdir) / "contracts"
    module.generate_proto_rst(proto_root, rst_root)


def setup(app: Sphinx) -> dict[str, object]:
    app.connect("builder-inited", _generate_contract_rst)
    return {"version": "0.1", "parallel_read_safe": True, "parallel_write_safe": True}
