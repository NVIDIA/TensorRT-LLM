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
"""Guard that ``import tensorrt_llm`` stays GPU-free under ``CUDA_VISIBLE_DEVICES=""``.

A pure-client process -- most notably the ``benchmark_serving`` load generator --
runs with ``CUDA_VISIBLE_DEVICES=""`` (no visible GPU) yet still does
``import tensorrt_llm`` to reuse the tokenizer / API helpers. Several modules
probe the CUDA device at *import* time (device capability / properties,
``deep_gemm.set_pdl()``), which used to either raise or silently force a CUDA
context just from the import. Those probes are now guarded by
``torch.cuda.is_available()``; this test pins that contract -- dropping a guard
(or adding a new unguarded import-time probe) makes the subprocess crash or
report an initialized CUDA context.

The check runs in a *fresh* subprocess on purpose: ``CUDA_VISIBLE_DEVICES`` is
read once when the CUDA runtime first initializes, so it must be set before
``torch`` is imported -- which already happened in the pytest process.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.cpu_only

_SENTINEL = "GPU-FREE-OK"


def _run_gpu_free(body: str, timeout: int = 300) -> subprocess.CompletedProcess:
    """Run ``body`` in a fresh interpreter that sees no CUDA device.

    The wrapper asserts the GPU is hidden before ``body`` runs, asserts no CUDA
    context was created afterwards, and prints ``_SENTINEL`` on success so the
    caller can tell a clean run apart from one that exited early.
    """
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    precondition = textwrap.dedent("""\
        import torch

        assert not torch.cuda.is_available(), (
            "precondition failed: CUDA_VISIBLE_DEVICES='' did not hide the GPU"
        )
        """)
    postcondition = textwrap.dedent(f"""\

        assert not torch.cuda.is_initialized(), (
            "import forced a CUDA context with CUDA_VISIBLE_DEVICES='' "
            "(the GPU-free import contract was broken)"
        )
        print({_SENTINEL!r})
        """)
    script = precondition + textwrap.dedent(body) + postcondition

    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def test_import_tensorrt_llm_is_gpu_free():
    """``import tensorrt_llm`` must succeed without a visible GPU.

    This is the headline contract for pure-client processes (e.g. the
    ``benchmark_serving`` load generator): the import must neither require a GPU
    nor initialize a CUDA context.
    """
    result = _run_gpu_free("""\
        import os
        import tensorrt_llm
        from tensorrt_llm import deep_gemm

        # Observe only the native boundary: importing the engine must leave
        # configuration for startup, after its final environment is selected.
        configured = []
        deep_gemm.set_pdl = configured.append
        os.environ["TRTLLM_ENABLE_PDL"] = "1"
        from tensorrt_llm._torch.pyexecutor import model_engine
        from tensorrt_llm._torch.pyexecutor.engine import model_setup
        assert configured == [], "Engine-module import called the native PDL setter"
        os.environ["TRTLLM_ENABLE_PDL"] = "0"
        model_setup._configure_deep_gemm_pdl()
        assert configured == [False], (
            "Engine-module import configured DeepGEMM before startup settings were applied"
        )
        """)
    assert result.returncode == 0, (
        "`import tensorrt_llm` failed with CUDA_VISIBLE_DEVICES=''\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    assert _SENTINEL in result.stdout


def test_fa4_dependency_imports_and_launch_options() -> None:
    """Check FA4, QuACK and the SM90 and SM100 call signatures without a GPU."""
    result = _run_gpu_free("""\
        import inspect
        from unittest.mock import patch

        from cutlass import cute
        before = (hasattr(cute.core, "ThrMma"), hasattr(cute.core, "ThrCopy"),
                  hasattr(cute, "make_fragment"))
        from flash_attn.cute.interface import _flash_attn_fwd
        from quack import copy_utils, layout_utils
        from quack.compile_utils import make_fake_tensor
        from quack.cute_dsl_utils import ParamsBase
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_act, gemm_tuned
        after = (hasattr(cute.core, "ThrMma"), hasattr(cute.core, "ThrCopy"),
                 hasattr(cute, "make_fragment"))
        assert before == after, (before, after)
        assert all(callable(fn) for fn in (
            cute.arch.sub_packed_f32x2, copy_utils.tma_get_copy_fn,
            copy_utils.partition_D_position_independent, copy_utils.cvt_copy,
            copy_utils.offset_ragged_tensor, layout_utils.select, layout_utils.reshape_acc_to_mn,
            make_fake_tensor, ParamsBase, GemmConfig, gemm_act, gemm_tuned,
        ))

        from tensorrt_llm._torch.attention.backends.fmha import flash_attn4_kernels as fa4
        from tensorrt_llm._torch.attention.backends.fmha import shared_prefix_fa4 as prefix

        # Implicit devices can change between layers in the same process.
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", side_effect=[0, 1, 1, 0]),
            patch.object(torch.cuda, "get_device_capability", side_effect=[(10, 0), (10, 3)]),
        ):
            assert fa4.fa4_arch_supported()
            assert fa4.fa4_arch_supported(supported_sms=(103,))
            assert not fa4.fa4_arch_supported()
            assert not fa4.fa4_arch_supported(supported_sms=(103,))

        # Bind actual calls to the installed signature without launching kernels.
        bind = inspect.signature(_flash_attn_fwd).bind
        pool = torch.empty(1, 2, 1, 128, 64, dtype=torch.bfloat16)
        q = torch.empty(1, 1, 64, dtype=torch.bfloat16)
        pages = torch.zeros(1, 1, dtype=torch.int32)
        lens = torch.ones(1, dtype=torch.int32)
        for sm in (90, 100):
            with patch.object(fa4, "_fa4_sm", return_value=sm), patch.object(fa4, "fa4_forward", return_value=bind):
                fa4.fa4_paged_generation(pool, q, None, None, q.clone(), pages, lens, 1, 1.0)
        with patch.object(prefix, "fa4_forward", return_value=bind):
            prefix.Fa4Prefix(1, 1, 64, 1, 1, 1, torch.bfloat16, "cpu", 128).run(pool, 1.0)
        """)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _SENTINEL in result.stdout
