# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: muse-spark-open-816b-a42b-nvfp4 / sm_107 / dep8 (also on sm_103: ``SM103_PATHS``)."""

# Measurement lever (default off): BF16 dense projections on the 256x256 cuBLASLt algo.
from .ops.gemm import dense_lt as _dense_lt  # noqa: E402

_dense_lt.maybe_install()
