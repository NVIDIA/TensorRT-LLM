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
"""Node-local kernel cache adapter for the Enroot pilot."""

import argparse
import base64
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
from pathlib import Path

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

ROOT = Path("/ci-cache/kernel_cache")
LOCAL = Path("/tmp/trtllm_shared/kernel_cache/data")
READY = ".loaded.json"


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def runtime():
    """Use the installed kernel runtime when available, without importing TensorRT-LLM."""
    spec = importlib.util.find_spec("tensorrt_llm")
    if spec and spec.origin:
        path = Path(spec.origin).with_name("kernel_cache.py")
        if path.is_file():
            module_spec = importlib.util.spec_from_file_location("_kernel_cache", path)
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[module_spec.name] = module
            module_spec.loader.exec_module(module)
            return module
    return None


def pools(module, root: Path, local: Path) -> dict:
    """Return compatibility and local directories keyed by sub-cache name."""
    # Do not take ownership of a per-worker or explicitly configured cache.
    if os.environ.get("TRTLLM_LOCAL_CACHE_DIR") or os.environ.get("TRITON_CACHE_DIR") not in (
        None,
        "",
        str(local / "triton"),
    ):
        return {}
    if module:
        versions = module.node_versions()
        if not versions:
            return {}
        # Use the runtime's compatibility key, but keep CI archives outside its CAS layout.
        # Triton keys individual kernels by source, compiler options and target.
        sources = module.source_digests()
        dirs = module.cache_dirs(local, sources, module.nvcc_digest(os.environ))
        kind = module.unit_types(root, versions, sources).get("TRITON_CACHE_DIR")
        if kind is None or "none" in kind.key.values():
            return {}
        rel = kind.path.relative_to(root / module.LAYOUT)
        return {"triton": (rel, dirs[kind.cache.env], kind.cache)}
    # Images without the optional runtime use the same Triton pool key.
    cuda = (
        os.environ.get("CUDA_VERSION")
        or json.loads(Path("/usr/local/cuda/version.json").read_text())["cuda"]["version"]
    )
    key = {"cuda": cuda, "triton": importlib.metadata.version("triton")}
    arch = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    if not re.fullmatch(r"[0-9]+\.[0-9]+", arch):
        return {}
    abi = sysconfig.get_config_var("SOABI")
    prefix = "sm" + arch.replace(".", "") + "-" + abi
    pool_key = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return {"triton": (Path(prefix, "triton", pool_key), local / "triton", None)}


def check_path(path: Path, root: Path) -> None:
    path.relative_to(root)
    if path.resolve() != path or path.stat().st_uid != os.geteuid() or path.stat().st_mode & 0o022:
        raise ValueError(f"Unsafe cache path {path}")


def unit(module, cache, name: str) -> str:
    if cache:
        return module.unit_key(cache, Path(name))
    return name.split("/")[0] + "/"


def unpack(pool, record, dest, module, cache, policy):
    """Validate the archive before making any of its files visible to the test."""
    check_path(record, pool)
    info = json.loads(record.read_text())
    name = info["name"]
    if not re.fullmatch(r"(base|delta)_[a-zA-Z0-9_.-]+\.tar\.zst", name):
        raise ValueError("Invalid archive name")
    archive = pool / name
    check_path(archive, pool)
    if archive.stat().st_size != info["size"] or digest(archive) != info["sha256"]:
        raise ValueError("Archive checksum mismatch")
    cutoff = time.time() - policy["max_ttl_days"] * 86400
    available = shutil.disk_usage(dest).free - (1 << 30)
    groups = {}
    excluded = set()
    with zstd.open(archive, "rb") as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
        for entry in tar:
            rel = Path(entry.name)
            if (
                not entry.isfile()
                or rel.is_absolute()
                or ".." in rel.parts
                or str(rel) != entry.name
                or entry.size > available
                or entry.size < 0
            ):
                raise ValueError("Invalid or oversized archive member")
            available -= entry.size
            path = dest / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                shutil.copyfileobj(tar.extractfile(entry), out)
            key = unit(module, cache, entry.name)
            checksum = digest(path)
            if entry.mtime < cutoff or (pool / "quarantine" / checksum).exists():
                excluded.add(key)
            os.utime(path, (entry.mtime, entry.mtime))
            groups.setdefault(key, {})[entry.name] = checksum
    return {k: v for k, v in groups.items() if k not in excluded}


def load(root: Path, local: Path, app: dict, module) -> dict:
    check_path(root, root)
    if local.exists():
        raise ValueError("Expected an unused local cache directory")
    loaded = {}
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local.parent) as work:
        stage = Path(work)
        for name, (rel, runtime_dir, cache) in pools(module, root, local).items():
            directory = stage / runtime_dir.relative_to(local)
            policy = app["sub_caches"][name]
            pool = root / rel
            if not policy["enabled"]:
                continue
            loaded[name] = {"pool": str(rel), "files": {}}
            records = pool / "records"
            if not records.exists():
                continue
            check_path(records, root)
            units = {}
            conflicts = set()
            for record in sorted(records.glob("*.json")):
                with tempfile.TemporaryDirectory(dir=local.parent) as tmp:
                    try:
                        groups = unpack(pool, record, Path(tmp), module, cache, policy)
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        EOFError,
                        tarfile.TarError,
                        zstd.ZstdError,
                    ) as err:
                        print(f"[shared_cache] skipped {record}: {err}", file=sys.stderr)
                        continue
                    for key, files in groups.items():
                        if key in units:
                            if units[key] != files:
                                conflicts.add(key)
                            continue
                        for item in files:
                            target = directory / item
                            target.parent.mkdir(parents=True, exist_ok=True)
                            os.rename(Path(tmp) / item, target)
                        units[key] = files
            for key, files in units.items():
                if key in conflicts:
                    print(f"[shared_cache] conflicting unit {key}", file=sys.stderr)
                    for item in files:
                        (directory / item).unlink()
                else:
                    loaded[name]["files"].update(files)
        if not loaded:
            return {"state": "cold"}
        count = sum(len(x["files"]) for x in loaded.values())
        (stage / READY).write_text(json.dumps(loaded))
        stage.rename(local)
    return {"state": "warm" if count else "cold", "files": count}


def capacity(root: Path, name: str, app: dict, size: int) -> bool:
    """Check headroom for the archive and record. Include archives retained for readers."""
    fs = os.statvfs(root)
    if fs.f_bavail * fs.f_frsize < size or fs.f_favail < 2:
        return False
    total = count = child_size = child_count = 0
    for path in root.rglob("*"):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            continue
        count += 1
        total += info.st_size
        if path.relative_to(root).parts[1:2] == (name,):
            child_count += 1
            child_size += info.st_size
    child = app["sub_caches"][name]
    return (
        count + 2 <= app["max_files"]
        and total + size <= app["quota_gb"] << 30
        and child_count + 2 <= child["max_files"]
        and child_size + size <= child["quota_gb"] << 30
    )


def publish(root, rel, app, name, files, identity):
    """Link the completed archive first, then publish its small visibility record."""
    pool = root / rel
    records = pool / "records"
    if records.resolve() != records:
        raise ValueError("Unsafe publication path")
    records.mkdir(parents=True, exist_ok=True)
    check_path(records, root)
    check_path(pool, root)
    target = pool / f"delta_{identity}.tar.zst"
    record = records / f"delta_{identity}.json"
    if record.exists():
        return False
    if not capacity(root, name, app, sum(p.stat().st_size + 1024 for p in files.values()) + 16384):
        raise OSError("Insufficient cache capacity")
    with tempfile.TemporaryDirectory(dir=pool) as tmp:
        archive = Path(tmp) / target.name
        with zstd.open(archive, "wb", level=1) as out, tarfile.open(fileobj=out, mode="w|") as tar:
            for item, path in files.items():
                info = tarfile.TarInfo(item)
                info.size = path.stat().st_size
                info.mtime = int(time.time())
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
        meta = Path(tmp) / "record"
        meta.write_text(
            json.dumps(
                {"name": target.name, "size": archive.stat().st_size, "sha256": digest(archive)}
            )
        )
        for src, dst in ((archive, target), (meta, record)):
            with src.open("rb") as stream:
                os.fsync(stream.fileno())
            os.link(src, dst)
    return True


def triton_units(directory: Path) -> dict:
    """Accept only finalized Triton groups with all their child files present."""
    units = {}
    for group in directory.glob("*/__grp__*.json"):
        if group.resolve() != group or not group.is_file():
            continue
        try:
            children = json.loads(group.read_text())["child_paths"]
        except (KeyError, TypeError, ValueError, OSError):
            continue
        if not isinstance(children, (dict, list)) or not children:
            continue
        names = [group.name, *children]
        if any(
            not isinstance(f, str)
            or not f
            or "\x00" in f
            or Path(f).name != f
            or f in (".", "..")
            or f.endswith((".tmp", ".lock", ".partial"))
            for f in names
        ):
            continue
        # Older Triton versions persist absolute paths. Newer versions store just names.
        if isinstance(children, dict) and any(
            path != str(group.parent / filename) for filename, path in children.items()
        ):
            continue
        files = {str(Path(group.parent.name) / n): group.parent / n for n in names}
        if all(p.resolve() == p and p.is_file() for p in files.values()):
            units.setdefault(group.parent.name, {}).update(files)
    return units


def inspect_local(root, local, app, module, identity=None):
    """Count observed reads separately from loaded files. Publish only new complete units."""
    marker = local / READY
    check_path(marker, local)
    loaded = json.loads(marker.read_text())
    result = {}
    for name, (rel, directory, cache) in pools(module, root, local).items():
        if (
            name not in loaded
            or loaded[name]["pool"] != str(rel)
            or not app["sub_caches"][name]["enabled"]
        ):
            continue
        if directory.resolve() != directory:
            continue
        old = loaded[name]["files"]
        used = [
            f
            for f in old
            if not Path(f).is_absolute()
            and ".." not in Path(f).parts
            and (directory / f).resolve() == directory / f
            and (directory / f).is_file()
            and (directory / f).stat().st_atime_ns > (directory / f).stat().st_mtime_ns
        ]
        result[name] = {
            "loaded": len(old),
            "observed_reads": len(used),
            "observed_units": len({unit(module, cache, f) for f in used}),
        }
        if not identity:
            if os.environ.get("jobWorkspace"):
                output = (
                    Path(os.environ["jobWorkspace"])
                    / f"cache_usage_{os.environ['SLURM_JOB_ID']}_{os.environ['SLURM_NODEID']}_{name}.json"
                )
                output.write_text(
                    json.dumps(
                        {"loaded": list(old.values()), "observed_reads": [old[f] for f in used]}
                    )
                )
            continue
        units = triton_units(directory)
        files = {}
        for group in units.values():
            if any(item in old for item in group):
                continue
            if all(
                p.resolve() == p
                and p.is_file()
                and not (root / rel / "quarantine" / digest(p)).exists()
                for p in group.values()
            ):
                files.update(group)
        if files and publish(root, rel, app, name, files, identity):
            result[name]["published"] = len(files)
            result[name]["bytes"] = sum(p.stat().st_size for p in files.values())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["load", "usage", "store"])
    parser.add_argument("--request", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    request = json.loads(
        args.request.read_text()
        if args.request
        else base64.b64decode(os.environ["TRTLLM_CACHE_POLICY"])
    )
    if request["api_version"] != 1 or request["app"]["name"] != "kernel_cache":
        raise ValueError("Unsupported adapter")
    app = request["app"]
    operation = args.operation
    start = time.time_ns() // 1000000
    if operation == "store":
        if (
            not os.statvfs(LOCAL.parent).f_flag & os.ST_RDONLY
            or os.statvfs(ROOT).f_flag & os.ST_RDONLY
        ):
            raise ValueError("Expected read-only local inputs and a writable shared cache")
    module = runtime()
    if operation == "load":
        result = load(ROOT, LOCAL, app, module)
    elif operation == "usage":
        result = inspect_local(ROOT, LOCAL, app, module)
    elif operation == "store" and re.fullmatch(r"[0-9]+", request["build"]):
        check_path(ROOT, ROOT)
        identity = "_".join(
            [
                request["build"],
                hashlib.sha256((request["job"] + "/" + request["stage"]).encode()).hexdigest()[:16],
                os.environ["SLURM_JOB_ID"],
                os.environ["SLURM_NODEID"],
            ]
        )
        if not re.fullmatch("[0-9a-f_]+", identity):
            raise ValueError("Invalid writer identity")
        result = inspect_local(ROOT, LOCAL, app, module, identity)
    else:
        raise ValueError("Invalid cache operation")
    event = {
        "v": 1,
        "layer": "L3",
        "kind": "phase",
        "phase_id": "shared_cache_" + operation,
        "start_ms": start,
        "end_ms": time.time_ns() // 1000000,
        "meta": result,
    }
    if args.result:
        pending = args.result.with_suffix(".tmp")
        pending.write_text(
            json.dumps({"status": "ok", "duration_ms": event["end_ms"] - start, **result})
        )
        pending.replace(args.result)
    print("[shared_cache]", json.dumps(event))
    if (
        operation != "store"
        and os.environ.get("SLURM_PROCID") == "0"
        and os.environ.get("jobWorkspace")
    ):
        with (Path(os.environ["jobWorkspace"]) / "phase_timeline.jsonl").open("a") as log:
            print(json.dumps(event), file=log)


if __name__ == "__main__":
    main()
