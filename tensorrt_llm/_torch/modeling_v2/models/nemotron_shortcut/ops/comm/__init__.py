# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVLink P2P Lamport collective builders and OpWrappers for Nemotron Shortcut DEP."""

from ...kernels.comm.dep_lamport import (
    DepLamport,
    DepLamportRagged,
    DepLmHeadLamport,
    build_dep_lamport,
    build_dep_lamport_ragged,
    build_dep_lmhead_lamport,
)
from .dep_lamport_allgather import dep_lamport_allgather
from .dep_lamport_allgather_nvfp4 import dep_lamport_allgather_nvfp4
from .dep_lamport_allgather_ragged import dep_lamport_allgather_ragged
from .dep_lamport_allgather_ragged_nvfp4 import dep_lamport_allgather_ragged_nvfp4
from .dep_lamport_reducescatter import dep_lamport_reducescatter
from .dep_lamport_reducescatter_ragged import dep_lamport_reducescatter_ragged
from .dep_lamport_reducescatter_ragged_rmsnorm import dep_lamport_reducescatter_ragged_rmsnorm
from .dep_lamport_reducescatter_ragged_rmsnorm_fp8 import (
    dep_lamport_reducescatter_ragged_rmsnorm_fp8,
)
from .dep_lamport_reducescatter_ragged_rmsnorm_nvfp4 import (
    dep_lamport_reducescatter_ragged_rmsnorm_nvfp4,
)
from .dep_lamport_reducescatter_rmsnorm import dep_lamport_reducescatter_rmsnorm
from .dep_lamport_reducescatter_rmsnorm_fp8 import dep_lamport_reducescatter_rmsnorm_fp8
from .dep_lamport_reducescatter_rmsnorm_nvfp4 import dep_lamport_reducescatter_rmsnorm_nvfp4
from .dep_lmhead_allgather_fp8 import dep_lmhead_allgather_fp8
from .dep_lmhead_alltoall_transpose import dep_lmhead_alltoall_transpose
from .dep_lmhead_argmax_exchange import dep_lmhead_argmax_exchange

__all__ = [
    "DepLamport",
    "DepLamportRagged",
    "DepLmHeadLamport",
    "build_dep_lamport",
    "build_dep_lamport_ragged",
    "build_dep_lmhead_lamport",
    "dep_lamport_allgather",
    "dep_lamport_allgather_nvfp4",
    "dep_lamport_allgather_ragged",
    "dep_lamport_allgather_ragged_nvfp4",
    "dep_lamport_reducescatter",
    "dep_lamport_reducescatter_ragged",
    "dep_lamport_reducescatter_ragged_rmsnorm",
    "dep_lamport_reducescatter_ragged_rmsnorm_fp8",
    "dep_lamport_reducescatter_ragged_rmsnorm_nvfp4",
    "dep_lamport_reducescatter_rmsnorm",
    "dep_lamport_reducescatter_rmsnorm_fp8",
    "dep_lamport_reducescatter_rmsnorm_nvfp4",
    "dep_lmhead_allgather_fp8",
    "dep_lmhead_alltoall_transpose",
    "dep_lmhead_argmax_exchange",
]
