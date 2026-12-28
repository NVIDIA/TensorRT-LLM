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


def launch_four(entry_file, options):
    """Re-exec exactly once so lockstep and mpirun see the same private mask."""
    import os
    import subprocess
    import sys

    import torch

    if options.world_size not in (None, 4):
        raise ValueError("Ultra needs exactly four MPI ranks")
    env = os.environ.copy()
    if options.launcher == "srun" or (
        "SLURM_PROCID" in env
        and int(env.get("SLURM_STEP_NUM_TASKS", env.get("SLURM_NTASKS", "1"))) > 1
    ):
        raise ValueError("Run the Ultra probe once outside a multi-task srun step")
    mask = env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    devices = [entry.strip() for entry in mask.split(",")[:4]]
    if (
        len(set(devices)) != 4
        or not all(devices)
        or torch.cuda.device_count() < 4
        or any(torch.cuda.get_device_capability(i) != (10, 0) for i in range(4))
    ):
        raise RuntimeError("Ultra requires four visible SM100 devices")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    subprocess.run(
        [
            sys.executable,
            str(Path(entry_file).resolve()),
            "--launch-child",
            "--world-size",
            "4",
            "--fabric-handle",
            options.fabric_handle,
        ],
        env=env,
        check=True,
    )
