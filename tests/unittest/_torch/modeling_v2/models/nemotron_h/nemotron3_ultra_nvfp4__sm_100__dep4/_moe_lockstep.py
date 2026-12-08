# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load the shared collective runner in both pytest and its standalone MPI children."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

path = Path(__file__).resolve().parents[3] / "comm" / "_lockstep.py"
spec = spec_from_file_location("_modeling_v2_lockstep", path)
assert spec is not None and spec.loader is not None
lockstep = module_from_spec(spec)
spec.loader.exec_module(lockstep)
