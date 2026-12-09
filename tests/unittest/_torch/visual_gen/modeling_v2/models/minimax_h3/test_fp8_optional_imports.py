# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise real family imports without optional Rubin dependencies in a fresh interpreter."""

import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("missing", ["cutlass", "cutlass.utils.rubin_helpers"])
def test_h3_import_without_rubin_helpers(missing):
    script = textwrap.dedent("""\
        import builtins
        import sys

        missing = sys.argv[1]
        original_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == missing or name.startswith(missing + "."):
                raise ImportError("Optional dependency intentionally hidden: " + name)
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded_import
        from tensorrt_llm._torch.visual_gen.modeling_v2.models import minimax_h3
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels import (
            fp8_u1_gate_up_swiglu, fp8_u1_projection_residual,
        )
        assert minimax_h3 is not None
        assert not fp8_u1_gate_up_swiglu.AVAILABLE
        assert not fp8_u1_projection_residual.AVAILABLE
        from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3 import scenarios

        def other_scenario(config):
            raise scenarios.NoScenario("not the U1 scenario under test")

        scenarios.check_nvfp4_sm_107_u1_u4 = other_scenario
        scenarios.check_fp8_sm_103_107_u4 = other_scenario
        # No CUDA probing or config access is needed to decline an unavailable U1 provider.
        assert scenarios.select_scenario(object()) is None
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, missing], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
