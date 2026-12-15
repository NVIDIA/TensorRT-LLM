# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the loader reads off the routed shell classes before a model exists."""

import pytest

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4 import modeling
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of

pytestmark = pytest.mark.cpu_only

SHELLS = [modeling.ModelingV2Qwen3527BFp8Sm120Tp4, modeling.ModelingV2Qwen3527BFp8Sm120Tp4DFlash]


@pytest.mark.parametrize("shell", SHELLS)
def test_runtime_hooks_readable_from_class(shell):
    # `_validate_dflash_target` reads the hooks off the class; a property would read as a property object.
    hooks = runtime_hooks_of(shell)
    assert hooks.kv_cache_manager_cls is modeling.Qwen3527BSm120Tp4CacheManager


def test_dflash_shell_builds_no_builtin_drafter():
    # The built-in one-engine base would build its own drafter and worker for DFlash.
    assert not issubclass(
        modeling.ModelingV2Qwen3527BFp8Sm120Tp4DFlash, SpecDecOneEngineForCausalLM
    )
    assert issubclass(modeling.ModelingV2Qwen3527BFp8Sm120Tp4, SpecDecOneEngineForCausalLM)
