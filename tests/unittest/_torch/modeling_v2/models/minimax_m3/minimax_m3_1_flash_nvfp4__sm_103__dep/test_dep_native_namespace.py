# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 DEP ModelCore registers its fakes in the namespace the family library builds its ops
in, whether or not the family's routing returns the ModelCore. CPU only."""

import importlib
import importlib.util
from pathlib import Path

import pytest

from tensorrt_llm._torch.modeling_v2 import _native
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

pytestmark = pytest.mark.cpu_only

_FAMILY = "minimax_m3"
_TARGET = "minimax_m3_1_flash_nvfp4__sm_103__dep"
_PACKAGE = f"tensorrt_llm._torch.modeling_v2.models.{_FAMILY}.{_TARGET}"


def _native_namespace_module():
    # Loaded from its file: importing the package would load the family library first.
    path = Path(_native.__file__).parent / "models" / _FAMILY / _TARGET / "_native_namespace.py"
    spec = importlib.util.spec_from_file_location("_dep_native_namespace", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fake_namespace_is_the_built_target_namespace():
    assert _native_namespace_module().NATIVE_NAMESPACE == _native._namespace(_FAMILY, _TARGET)


def test_package_import_is_a_target_or_no_target():
    # A library that carries the ModelCore opens and registers every fake; any other installation is a NoTarget.
    try:
        importlib.import_module(_PACKAGE)
    except NoTarget as exc:
        pytest.skip(str(exc))
