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

"""Guard the pinned FA4/QuACK/CuTe combination without runtime compatibility aliases."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.cpu_only


def test_fa4_and_quack_import_without_namespace_aliases() -> None:
    # A fresh process prevents another backend's compatibility setup from masking
    # an incompatible dependency pin. No GPU or kernel compilation is required.
    code = """
from cutlass import cute
before = (hasattr(cute.core, 'ThrMma'), hasattr(cute.core, 'ThrCopy'),
          hasattr(cute, 'make_fragment'))
from flash_attn.cute import flash_attn_func
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm_act, gemm_tuned
after = (hasattr(cute.core, 'ThrMma'), hasattr(cute.core, 'ThrCopy'),
         hasattr(cute, 'make_fragment'))
assert before == after, (before, after)
assert all(callable(item) for item in (flash_attn_func, GemmConfig, gemm_act, gemm_tuned))

# The private forward used by the existing generation libraries removed its
# num_threads argument. Check their launch options against the pinned API too.
import inspect
import torch
from unittest.mock import patch
from tensorrt_llm._torch.attention.backends.fmha import shared_prefix_fa4
from flash_attn.cute.interface import _flash_attn_fwd
from tensorrt_llm._torch.attention.backends.fmha.flash_attn4_kernels import fa4_generation_options
for sm in (90, 100):
    with patch('tensorrt_llm._torch.attention.backends.fmha.flash_attn4_kernels._fa4_sm', return_value=sm):
        options = fa4_generation_options()
    inspect.signature(_flash_attn_fwd).bind_partial(None, None, None, **options)

# Bind the actual shared-prefix call without launching a CUDA kernel.
prefix = shared_prefix_fa4.Fa4Prefix(1, 1, 64, 1, 1, 1, torch.bfloat16, "cpu", 128)
with patch.object(shared_prefix_fa4, "fa4_forward", return_value=inspect.signature(_flash_attn_fwd).bind):
    prefix.run(torch.empty(1, 2, 1, 128, 64, dtype=torch.bfloat16), 1.0)
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
