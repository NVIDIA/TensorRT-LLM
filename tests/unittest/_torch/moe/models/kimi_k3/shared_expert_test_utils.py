# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared Kimi K3 test configuration and auxiliary streams."""

import pytest
import torch

from tensorrt_llm._torch.utils import AuxStreamType

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


def _make_aux_stream_dict() -> dict[AuxStreamType, object]:
    return {
        AuxStreamType.Attention: object(),
        AuxStreamType.MoeShared: object(),
        AuxStreamType.MoeChunkingOverlap: object(),
        AuxStreamType.MoeBalancer: object(),
        AuxStreamType.MoeOutputMemset: object(),
    }
