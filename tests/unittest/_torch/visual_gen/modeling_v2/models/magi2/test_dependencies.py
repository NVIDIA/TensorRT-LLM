# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import rules of the MAGI-2 family."""

import pytest
from _torch.visual_gen.modeling_v2.models.minimax_h3.test_dependencies import import_violations

pytestmark = pytest.mark.cpu_only

_TORCH = "tensorrt_llm._torch"
_VG = f"{_TORCH}.visual_gen"
_PROVIDERS = {
    "components/vae.py": {
        f"{_VG}.models.wan.wan_vae.WanVAE",
        f"{_VG}.models.wan.wan_vae.WanVAEConfig",
    },
    "preview/pipeline.py": {f"{_TORCH}.custom_ops.torch_custom_ops.MoERunner"},
}


def test_magi2_import_boundaries() -> None:
    violations = import_violations(f"{_VG}.modeling_v2.models.magi2", _PROVIDERS)
    assert not violations, "\n".join(violations)
