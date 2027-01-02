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
"""A submit from inside another job must not hand that job's memory limit to the new one.

The gateway submits relays from inside its own Slurm job, and so does a keeper.
sbatch exports the submitter's environment into the job it creates, and every
srun step in that job reads SLURM_MEM_PER_NODE (or _PER_CPU / _PER_GPU) as its
--mem. On 2026-10-22 the gateway job held 96G. Relays it submitted were
granted 900G per node, but every worker step ran under 96G, and the context
ranks were OOM-killed while loading weights, attempt after attempt.
"""

import json
import os
import shutil
import subprocess

import yaml
from launcher_stubs import SERVE_SH, make_stub_bin, serve_sh, stub_env, write_deployment

SBATCH_ENV_RECORDER = r"""#!/usr/bin/env python3
import json, os
with open(os.environ["SBATCH_ENV_LOG"], "w") as handle:
    json.dump({k: v for k, v in os.environ.items() if k.startswith("SLURM_MEM")}, handle)
print("Submitted batch job 4343")
"""

SBATCH_ARGV_RECORDER = r"""#!/usr/bin/env python3
import json, os, sys
with open(os.environ["SBATCH_ARGV_LOG"], "w") as handle:
    json.dump(sys.argv[1:], handle)
print("Submitted batch job 4344")
"""


def test_submit_drops_the_enclosing_jobs_memory_variables(tmp_path):
    root = str(tmp_path)
    bin_dir, log = make_stub_bin(root)
    sbatch = os.path.join(bin_dir, "sbatch")
    with open(sbatch, "w") as handle:
        handle.write(SBATCH_ENV_RECORDER)
    os.chmod(sbatch, 0o755)
    recorded = os.path.join(root, "sbatch_env.json")
    env = stub_env(
        root,
        bin_dir,
        log,
        SBATCH_ENV_LOG=recorded,
        SLURM_MEM_PER_NODE="98304",
        SLURM_MEM_PER_CPU="4096",
        SLURM_MEM_PER_GPU="24576",
    )
    done = serve_sh(env, "submit", "--yaml", write_deployment(root))
    assert done.returncode == 0, done.stdout + done.stderr
    with open(recorded) as handle:
        assert json.load(handle) == {}, "sbatch saw the submitter's memory limit"


def test_gateway_submit_resolves_slurm_serve_sh_from_spool_copy(tmp_path):
    example_root = tmp_path / "example"
    deployments_dir = example_root / "deployments"
    slurm_dir = example_root / "slurm"
    deployments_dir.mkdir(parents=True)
    slurm_dir.mkdir(parents=True)

    # Mirror the shipped layout: gateway.py at example root, serve.sh under slurm/,
    # deployment YAML + users file under deployments/.
    gateway_py = example_root / "gateway.py"
    gateway_py.write_text("#!/usr/bin/env python3\n")
    stable_serve_sh = slurm_dir / "serve.sh"
    shutil.copy2(SERVE_SH, stable_serve_sh)
    os.chmod(stable_serve_sh, 0o755)
    users_file = deployments_dir / "gateway_users.txt"
    users_file.write_text("tester\n")

    yaml_path = write_deployment(str(deployments_dir))
    with open(yaml_path) as handle:
        cfg = yaml.safe_load(handle)
    cfg["gateway"] = {"account": "acct", "partition": "cpu"}
    with open(yaml_path, "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)

    # Invoke via a simulated Slurm spool copy outside example_root so $0 cannot be relied on.
    spool_dir = tmp_path / "var_spool_slurmd" / "job999"
    spool_dir.mkdir(parents=True)
    spool_copy = spool_dir / "slurm_script"
    shutil.copy2(SERVE_SH, spool_copy)
    os.chmod(spool_copy, 0o755)

    bin_dir, log = make_stub_bin(str(tmp_path))
    sbatch = os.path.join(bin_dir, "sbatch")
    with open(sbatch, "w") as handle:
        handle.write(SBATCH_ARGV_RECORDER)
    os.chmod(sbatch, 0o755)
    recorded_argv = str(tmp_path / "sbatch_argv.json")
    env = stub_env(str(tmp_path), bin_dir, log, SBATCH_ARGV_LOG=recorded_argv)

    done = subprocess.run(
        ["bash", str(spool_copy), "gateway", "--yaml", yaml_path, "--submit"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    with open(recorded_argv) as handle:
        argv = json.load(handle)
    assert "gateway" in argv
    script_arg = argv[argv.index("gateway") - 1]
    assert script_arg == str(stable_serve_sh)
    assert os.path.isfile(script_arg) and os.access(script_arg, os.X_OK)


def test_gateway_submit_custom_script_layouts_and_validation(tmp_path):
    example_root = tmp_path / "example"
    deployments_dir = example_root / "deployments"
    slurm_dir = example_root / "slurm"
    deployments_dir.mkdir(parents=True)
    slurm_dir.mkdir(parents=True)

    stable_serve_sh = slurm_dir / "serve.sh"
    shutil.copy2(SERVE_SH, stable_serve_sh)
    os.chmod(stable_serve_sh, 0o755)
    users_file = deployments_dir / "gateway_users.txt"
    users_file.write_text("tester\n")

    bin_dir, log = make_stub_bin(str(tmp_path))
    sbatch = os.path.join(bin_dir, "sbatch")
    with open(sbatch, "w") as handle:
        handle.write(SBATCH_ARGV_RECORDER)
    os.chmod(sbatch, 0o755)
    recorded_argv = str(tmp_path / "sbatch_argv.json")
    env = stub_env(str(tmp_path), bin_dir, log, SBATCH_ARGV_LOG=recorded_argv)

    # 1. Custom gateway.script with a sibling serve.sh keeps backwards compatibility.
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    custom_gateway = custom_dir / "gateway.py"
    custom_gateway.write_text("#!/usr/bin/env python3\n")
    sibling_serve_sh = custom_dir / "serve.sh"
    shutil.copy2(SERVE_SH, sibling_serve_sh)
    os.chmod(sibling_serve_sh, 0o755)

    yaml_path = write_deployment(str(deployments_dir))
    with open(yaml_path) as handle:
        cfg = yaml.safe_load(handle)
    cfg["gateway"] = {"account": "acct", "partition": "cpu", "script": str(custom_gateway)}
    with open(yaml_path, "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)

    done = subprocess.run(
        ["bash", str(stable_serve_sh), "gateway", "--yaml", yaml_path, "--submit"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    with open(recorded_argv) as handle:
        argv = json.load(handle)
    assert argv[argv.index("gateway") - 1] == str(sibling_serve_sh)

    # 2. Custom gateway.script without sibling serve.sh falls back to example_root/slurm/serve.sh.
    sibling_serve_sh.unlink()
    done = subprocess.run(
        ["bash", str(stable_serve_sh), "gateway", "--yaml", yaml_path, "--submit"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    with open(recorded_argv) as handle:
        argv = json.load(handle)
    assert argv[argv.index("gateway") - 1] == str(stable_serve_sh)

    # 3. Non-executable serve.sh fails fast before calling sbatch.
    os.chmod(stable_serve_sh, 0o644)
    try:
        done = subprocess.run(
            ["bash", str(stable_serve_sh), "gateway", "--yaml", yaml_path, "--submit"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert done.returncode != 0
        assert "launcher script not found or not executable" in (done.stdout + done.stderr)
    finally:
        os.chmod(stable_serve_sh, 0o755)
