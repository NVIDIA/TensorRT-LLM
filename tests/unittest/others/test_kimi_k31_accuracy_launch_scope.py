# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep the TEP8 platform skip scoped to its requested MPI launch mode."""

__extra_import_path__ = ["~/tests/integration"]

import importlib
import platform

import pytest
from utils.spawn_process import spawn_process

pytestmark = pytest.mark.cpu_only


def _check_launch_scope(context, tmp_path, deployment, architecture, world_size, platform_skip):
    importlib.import_module("test_common.magic_import")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("LLM_MODELS_ROOT", str(tmp_path))
        from defs.accuracy.modeling_v2.kimi_k31.kimi_k31_pro_nvfp4__sm_10x__default import (
            test_accuracy as recipe,
        )

        case = recipe.TestModelingV2KimiK31ProNvfp4Sm10xDefault()
        model_path = tmp_path / "checkpoint"
        checkpoint_accesses = []

        def checkpoint_exists(path):
            checkpoint_accesses.append(path)
            return False

        monkeypatch.setattr(case, "MODEL_PATH", str(model_path))
        monkeypatch.setattr(platform, "machine", lambda: architecture)
        monkeypatch.setattr(recipe, "get_mpi_world_size", lambda: world_size, raising=False)
        monkeypatch.setattr(recipe.os.path, "exists", checkpoint_exists)

        with pytest.raises(pytest.skip.Exception):
            case.test_gsm8k(deployment)

        assert checkpoint_accesses == ([] if platform_skip else [str(model_path)])
    context.send("done")


@pytest.mark.parametrize(
    "deployment,architecture,world_size,platform_skip",
    [
        pytest.param("tep8", "x86_64", 8, True, id="mpi-tep8-x86_64"),
        pytest.param("tep8", "x86_64", 1, False, id="local-tep8-x86_64"),
        pytest.param("tep8", "aarch64", 8, False, id="mpi-tep8-aarch64"),
        pytest.param("dep16", "x86_64", 16, False, id="mpi-dep16-x86_64"),
    ],
)
def test_launch_scope(monkeypatch, tmp_path, deployment, architecture, world_size, platform_skip):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with spawn_process(
        _check_launch_scope, tmp_path, deployment, architecture, world_size, platform_skip
    ) as process:
        process.receive("done")
        assert process.wait() == 0
