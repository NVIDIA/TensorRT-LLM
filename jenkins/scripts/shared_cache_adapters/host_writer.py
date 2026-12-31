#!/usr/bin/env python3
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
"""Package a host writer once per trusted image.

Run `python3 -I host_writer.py OUTPUT.pyz DESTINATION [RUNTIME.py]` in the image.
Use a reviewed kernel_cache.py from the matching TRT-LLM revision.
Install under /opt/trtllm-ci/cache-writers/kernel_cache/<image>.sqsh.pyz as root,
or pin the shared bundle digest in the Jenkins library. See docs/shared-cache.md.
"""

import base64
import ctypes
import gzip
import json
import os
import re
import stat
import sys
import sysconfig
import tempfile
import time
import zipfile
from pathlib import Path


def package(output, destination, runtime_path=None):
    """Capture installed package metadata once at image preparation, outside the test job."""
    import importlib.util

    source = Path(__file__).resolve()
    path = (
        Path(runtime_path) if runtime_path else source.parents[3] / "tensorrt_llm/kernel_cache.py"
    )
    spec = importlib.util.spec_from_file_location("runtime", path)
    runtime = importlib.util.module_from_spec(spec)
    sys.modules["runtime"] = runtime
    spec.loader.exec_module(runtime)
    versions = dict(
        runtime._distribution_versions(),
        abi=sysconfig.get_config_var("SOABI"),
        cuda=runtime._cuda_version(),
        nvcc=runtime.nvcc_digest(os.environ),
    )
    for cache in runtime.CACHES:
        for name in cache.ninja_sources:
            versions[name + "-files"] = runtime._distribution_files(name)
    with zipfile.ZipFile(output, "x", strict_timestamps=False) as bundle:
        bundle.write(path, "runtime.py")
        bundle.write(source.with_name("kernel_cache.py"), "adapter.py")
        bundle.write(source, "__main__.py")
        bundle.writestr(
            "profile.json",
            json.dumps(
                dict(versions=versions, sources=runtime.source_digests(), destination=destination)
            ),
        )


def confine(local, root):
    """Apply Landlock before parsing handoff files. Fail closed on unsupported hosts."""
    if sys.platform != "linux" or os.uname().machine not in ("x86_64", "aarch64"):
        raise RuntimeError("Unsupported writer host")
    libc = ctypes.CDLL(None, use_errno=True)

    def check(value):
        if value < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        return value

    # Linux UAPI: landlock_create_ruleset, landlock_add_rule, landlock_restrict_self.
    abi = check(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("Landlock ABI 3 required for truncate protection")
    handled = ctypes.c_uint64((1 << 15) - 1)
    fd = check(libc.syscall(444, ctypes.byref(handled), ctypes.sizeof(handled), 0))

    def allow(path, rights):
        import struct

        parent = os.open(path, os.O_PATH | os.O_NOFOLLOW)
        try:
            check(libc.syscall(445, fd, 1, struct.pack("=Qi", rights, parent), 0))
        finally:
            os.close(parent)

    read = (1 << 2) | (1 << 3)
    # No execution from the handoff or shared store. Only the store accepts writes.
    allow("/usr", read | 1)
    allow(local, read)
    allow(root, read | (1 << 1) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 13) | (1 << 14))
    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    check(libc.syscall(446, fd, 0))
    os.close(fd)


def store(root, policy, workspace):
    import adapter
    import runtime

    start = time.monotonic()
    with zipfile.ZipFile(sys.argv[0]) as bundle:
        profile = json.loads(bundle.read("profile.json"))
    if root != profile["destination"]:
        raise ValueError("Unapproved cache destination")
    root = Path(root)
    # AI Hub exposes /scratch through the system /lustre alias. Never resolve
    # symlinks inside the project or the application tree.
    alias = Path("/lustre")
    if (
        root.is_relative_to(alias)
        and alias.is_symlink()
        and alias.lstat().st_uid == 0
        and alias.readlink() == Path("/scratch")
    ):
        root = Path("/scratch") / root.relative_to(alias)
    job = os.environ["SLURM_JOB_ID"]
    node = os.environ["SLURM_NODEID"]
    attempt = os.environ.get("SLURM_RESTART_COUNT", "0")
    if not all(re.fullmatch("[0-9]+", v) for v in (job, node, attempt)):
        raise ValueError("Invalid Slurm identity")
    handoff = Path(f"/tmp/trtllm-ci-{job}-{attempt}-kernel_cache")
    for path in (root, handoff, handoff / "data"):
        adapter.check_path(path, path)
    request = json.loads(base64.b64decode(policy, validate=True))
    app = request["app"]
    if request["api_version"] != 1 or app["name"] != "kernel_cache" or app["version"] != root.name:
        raise ValueError("Invalid writer policy")
    # Only GPU properties come from this host. Never import from the image or test workspace.
    os.environ.clear()
    os.environ.update(PATH="/usr/bin:/bin", SLURM_JOB_ID=job, SLURM_NODEID=node)
    gpu = runtime._query_gpu("compute_cap", "driver_version")
    if not gpu or not re.fullmatch(r"[0-9.]+", gpu[1]):
        raise ValueError("GPU unavailable")
    versions = profile["versions"]
    versions.update(architecture=runtime._gpu_architecture(gpu[0]), driver=gpu[1])
    if not versions["architecture"]:
        raise ValueError("Unknown GPU architecture")
    # Open only a new file before restricting filesystem access to the handoff and cache.
    report = None
    try:
        report = tempfile.NamedTemporaryFile(
            dir=workspace, prefix=f"cache_store_{job}_{node}_", suffix=".json.gz", delete=False
        )
    except OSError as error:
        print(f"[shared_cache] Cannot create store report: {error}", file=sys.stderr)
    confine(handoff, root)
    local = handoff / "data"
    for path in local.rglob("*"):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
            raise ValueError("Invalid handoff file")
    result = adapter.inspect_local(
        root, local, app, runtime, adapter.writer_identity(request), profile=profile
    )
    elapsed = round(1000 * (time.monotonic() - start))
    if report:
        event = dict(
            operation="store",
            status="ok" if any(v.get("published") for v in result.values()) else "skip",
            cluster=request["cluster"],
            app=app["name"],
            version=app["version"],
            job=request["job"],
            build=request["build"],
            stage=request["stage"],
            slurm_job=job,
            node=node,
            attempt=attempt,
            duration_ms=elapsed,
            result=result,
        )
        try:
            with report:
                report.write(gzip.compress(json.dumps(event).encode()))
        except OSError as error:
            print(f"[shared_cache] Cannot write store report: {error}", file=sys.stderr)
    for entry in result.values():
        entry.pop("published_hashes", None)
    print(
        "[shared_cache] host store",
        json.dumps(result),
        "duration_ms",
        elapsed,
    )


if __name__ == "__main__":
    if __loader__.__class__.__name__ == "zipimporter":
        store(*sys.argv[1:])
    else:
        package(*sys.argv[1:])
