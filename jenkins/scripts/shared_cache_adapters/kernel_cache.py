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
import contextlib
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    try:
        from backports import zstd
    except ModuleNotFoundError:
        if not sys.flags.no_site:
            raise
        zstd = None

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


def pools(module, root: Path, local: Path, profile=None) -> dict:
    """Return compatibility and local directories keyed by sub-cache name."""

    def available(env, directory):
        if env in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR") and os.getenv(
            "TRTLLM_LOCAL_CACHE_DIR"
        ):
            return False
        return os.getenv(env) in (None, "", str(directory))

    if module:
        versions = profile["versions"] if profile else module.node_versions()
        if not versions:
            return {}
        # Use the runtime's compatibility key, but keep CI archives outside its CAS layout.
        # Triton keys individual kernels by source, compiler options and target.
        sources = profile["sources"] if profile else module.source_digests()
        dirs = module.cache_dirs(local, sources, versions["nvcc"])
        result = {}
        for env, kind in module.unit_types(root, versions, sources).items():
            if env not in dirs or not available(env, dirs[env]):
                continue
            if any(not v or (v == "none" and k != "nvcc") for k, v in kind.key.items()):
                continue
            rel = kind.path.relative_to(root / module.LAYOUT)
            result[rel.parts[1]] = (rel, dirs[env], kind.cache)
        return result
    if not available("TRITON_CACHE_DIR", local / "triton"):
        return {}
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


def snapshot(pool):
    # Capture deltas first. A concurrent compaction retains the old files for readers.
    records = pool / "records"
    deltas = sorted(records.glob("delta_*.json"))
    base = records / "base.json"
    if not base.exists():
        return deltas, {}
    check_path(base, pool)
    info = json.loads(base.read_text())
    retired = info["retired"]
    return [base, *(r for r in deltas if r.stem + ".tar.zst" not in retired)], info


def quarantine_hashes(pool):
    """Read the small denylist once per pool, not once per kernel file."""
    directory = pool / "quarantine"
    if directory.resolve() != directory:
        raise ValueError("Unsafe quarantine directory")
    try:
        return set(os.listdir(directory))
    except FileNotFoundError:
        return set()


def unpack(pool, record, dest, module, cache, policy, blocked=(), created_at=None):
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
    cutoff = time.time() - policy["max_ttl_days"] * 86400 if policy else 0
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
            key = entry.pax_headers.get("TRTLLM.unit") or unit(module, cache, entry.name)
            checksum = digest(path)
            if policy and (entry.mtime < cutoff or checksum in blocked):
                excluded.add(key)
            if created_at is not None:
                created_at[path] = entry.mtime
            # Ninja checks object mtimes against its dependency log at nanosecond precision.
            mtime_ns = int(entry.pax_headers.get("TRTLLM.mtime_ns", entry.mtime * 10**9))
            os.utime(path, ns=(mtime_ns, mtime_ns))
            groups.setdefault(key, {})[entry.name] = checksum
    return {k: v for k, v in groups.items() if k not in excluded}


def load(root: Path, local: Path, app: dict, module) -> dict:
    check_path(root, root)
    if local.exists():
        raise ValueError("Expected an unused local cache directory")
    loaded = {}
    exports = []
    size = 0
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=local.parent) as work:
        stage = Path(work)
        for name, (rel, runtime_dir, cache) in pools(module, root, local).items():
            directory = stage / runtime_dir.relative_to(local)
            policy = app["sub_caches"][name]
            pool = root / rel
            if not policy["enabled"]:
                continue
            env = cache.env if cache else "TRITON_CACHE_DIR"
            exports.append(f"{env} {runtime_dir.relative_to(local)}")
            if name == "flashinfer":
                token = module.mark_flashinfer_inputs(
                    dict(os.environ, TRTLLM_KERNEL_CACHE_DIR=str(local))
                )
                exports.append(f"FLASHINFER_INPUTS {token}")
            loaded[name] = {"pool": str(rel), "files": {}}
            records = pool / "records"
            if not records.exists():
                continue
            check_path(records, root)
            units = {}
            conflicts = set()
            blocked = quarantine_hashes(pool)
            for record in snapshot(pool)[0]:
                with tempfile.TemporaryDirectory(dir=local.parent) as tmp:
                    try:
                        groups = unpack(pool, record, Path(tmp), module, cache, policy, blocked)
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
                    size += sum((directory / item).stat().st_size for item in files)
        if not loaded:
            return {"state": "cold"}
        count = sum(len(x["files"]) for x in loaded.values())
        (stage / ".runtime-env").write_text("\n".join(exports) + "\n")
        (stage / READY).write_text(json.dumps(loaded))
        stage.rename(local)
    return {
        "state": "warm" if count else "cold",
        "files": count,
        "bytes": size,
        "loaded_caches": loaded,
    }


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


@contextlib.contextmanager
def compressed_archive(path):
    if zstd is not None:
        with zstd.open(path, "wb", level=1) as stream:
            yield stream
        return
    with (
        path.open("xb") as output,
        subprocess.Popen(
            ["/usr/bin/zstd", "-q", "-1", "-c"], stdin=subprocess.PIPE, stdout=output
        ) as process,
    ):
        with process.stdin as stream:
            yield stream
        if process.wait():
            raise OSError("Host compression failed")


def publish(root, rel, app, name, files, identity, *, keys=None, retired=None, created_at=None):
    """Link the completed archive first, then publish its small visibility record."""
    pool = root / rel
    records = pool / "records"
    if records.resolve() != records:
        raise ValueError("Unsafe publication path")
    records.mkdir(parents=True, exist_ok=True)
    check_path(records, root)
    check_path(pool, root)
    base = retired is not None
    stem = ("base_" if base else "delta_") + identity
    target = pool / (stem + ".tar.zst")
    record = records / ("base.json" if base else stem + ".json")
    if not base and (record.exists() or target.exists()):
        return False
    if not capacity(root, name, app, sum(p.stat().st_size + 1024 for p in files.values()) + 16384):
        raise OSError("Insufficient cache capacity")
    with tempfile.TemporaryDirectory(dir=pool) as tmp:
        archive = Path(tmp) / target.name
        with compressed_archive(archive) as out, tarfile.open(fileobj=out, mode="w|") as tar:
            for item, path in files.items():
                info = tarfile.TarInfo(item)
                info.size = path.stat().st_size
                info.mtime = int(created_at[path] if base else time.time())
                if name == "flashinfer":
                    info.pax_headers["TRTLLM.mtime_ns"] = str(path.stat().st_mtime_ns)
                if keys:
                    info.pax_headers["TRTLLM.unit"] = keys[item]
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
        meta = Path(tmp) / "record"
        meta.write_text(
            json.dumps(
                {
                    "name": target.name,
                    "size": archive.stat().st_size,
                    "sha256": digest(archive),
                    **({"retired": retired} if base else {}),
                }
            )
        )
        for src, dst in ((archive, target), (meta, record)):
            with src.open("rb") as stream:
                os.fsync(stream.fileno())
            if base and dst == record:
                os.replace(src, dst)
            else:
                os.link(src, dst)
    return True


def triton_units(directory: Path, original=None) -> dict:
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
            path != str((original or directory) / group.parent.name / filename)
            for filename, path in children.items()
        ):
            continue
        files = {str(Path(group.parent.name) / n): group.parent / n for n in names}
        if all(p.resolve() == p and p.is_file() for p in files.values()):
            units.setdefault(group.parent.name, {}).update(files)
    return units


def local_units(directory, module, cache, name, original=None):
    """Use the runtime's unit boundaries, then retain portable, finalized outputs."""
    if name == "triton":
        return triton_units(directory, original)
    if not directory.is_dir():
        return {}
    allowed = {
        "cuda": (".bin",),
        "trtllm_cute_dsl": (".mlir", ".facts"),
        "trtllm_gen": (".cache",),
        "inductor": (".py", ".cpp", ".so", ".cubin", ".json", ".h", ".best_config"),
        "flashinfer": (".so", ".cubin", ".mlir", ".facts", ".o", ".json", ".cu", ".cuh", ".inc"),
        "deep_gemm": (".cu", ".cubin", ".json", ".committed"),
    }
    units = {}
    nested = {}
    for key, group in module._cache_units(directory, cache).items():
        if name == "inductor" and key.startswith("triton/"):
            if len(Path(key).parts) == 3:
                parent = (directory / key).parent
                if parent not in nested:
                    nested[parent] = triton_units(
                        parent, original / parent.relative_to(directory) if original else None
                    )
                files = nested[parent].get(Path(key).name, {})
                if files:
                    units[key] = {str(p.relative_to(directory)): p for p in files.values()}
            continue
        files = {
            item: p
            for item, p in group.items()
            if (
                item.endswith(allowed[name])
                # Inductor stores extensionless AOT and FX graph results by hash.
                or (
                    name == "inductor"
                    and re.fullmatch(
                        r"(?:fxgraph/[a-z0-9]{2}/f|aotautograd/a)[a-z0-9]{51}/[a-z0-9]{51}", item
                    )
                )
                # Ninja validates command hashes and dependencies before using objects.
                # Regenerate build.ninja locally to avoid inheriting launcher paths.
                or (
                    name == "flashinfer"
                    and key.endswith("/")
                    and p.name in {".ninja_log", ".ninja_deps"}
                )
            )
            and not any(part.startswith(("tmp.", "tmp_")) for part in Path(item).parts)
        }
        names = {p.name for p in files.values()}
        if name == "deep_gemm" and not {".committed", "kernel.cubin", "meta.json"} <= names:
            continue
        if (
            name == "flashinfer"
            and key.endswith("/")
            and not (
                any(n.endswith(".so") for n in names)
                or ("meta.json" in names and any(n.endswith(".o") for n in names))
            )
        ):
            continue
        if files:
            units[key] = files
    return units


def inspect_local(root, local, app, module, identity=None, *, profile=None):
    """Count observed reads separately from loaded files. Publish only new complete units."""
    marker = local / READY
    check_path(marker, local)
    loaded = json.loads(marker.read_text())
    result = {}
    for name, (rel, directory, cache) in pools(module, root, local, profile).items():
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
        units = local_units(
            directory,
            module,
            cache,
            name,
            LOCAL / directory.relative_to(local) if profile else None,
        )
        new = {k: g for k, g in units.items() if g.keys().isdisjoint(old)}
        result[name].update(
            new_units=len(new),
            estimated_bytes=sum(p.stat().st_size for group in new.values() for p in group.values()),
        )
        if not identity:
            result[name].update(evidence="local_atime", used_hashes=[old[f] for f in used])
            continue
        files = {}
        keys = {}
        hashes = {}
        blocked = quarantine_hashes(root / rel)
        for key, group in new.items():
            if not all(p.resolve() == p and p.is_file() for p in group.values()):
                continue
            checksums = {item: digest(path) for item, path in group.items()}
            if blocked.isdisjoint(checksums.values()):
                hashes.update(checksums)
                files.update(group)
                keys.update(dict.fromkeys(group, key if name != "triton" else key + "/"))
        if files and publish(root, rel, app, name, files, identity, keys=keys):
            result[name]["published_hashes"] = hashes
            result[name]["published"] = len(files)
            result[name]["bytes"] = sum(p.stat().st_size for p in files.values())
    return result


MAINTENANCE = ("compact", "prune", "quarantine")


def maintain(root, operation, request):
    app = request["app"]
    rel = Path(request["pool"])
    if len(rel.parts) != 3 or any(
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part) for part in rel.parts
    ):
        raise ValueError("Invalid compatibility directory")
    name = rel.parts[1]
    policy = app["sub_caches"][name]
    pool = root / rel
    check_path(pool, root)
    check_path(pool / "records", root)
    dry = request.get("dry_run", False)
    if type(dry) is not bool:
        raise ValueError("Invalid dry_run")
    # Directory lock serializes maintenance only. Readers and writers never take it.
    fd = os.open(pool, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory() as tmp:
            return rebuild(root, rel, operation, request, policy, dry, Path(tmp))
    finally:
        os.close(fd)


def rebuild(root, rel, operation, request, policy, dry, work):
    pool = root / rel
    records, base = snapshot(pool)
    now = int(time.time())
    retired = base.get("retired", {})
    groups = {}
    conflicts = set()
    affected = set()
    quarantine = pool / "quarantine"
    blocked = quarantine_hashes(pool)
    created_at = {}
    for i, record in enumerate(records):
        dest = work / str(i)
        dest.mkdir()
        for key, hashes in unpack(
            pool, record, dest, None, None, None, created_at=created_at
        ).items():
            if operation == "quarantine":
                if request["sha256"] in hashes.values():
                    affected.add(key)
                continue
            if key in groups:
                previous, paths = groups[key]
                if previous != hashes:
                    conflicts.add(key)
                else:
                    for item, path in paths.items():
                        created_at[path] = min(created_at[path], created_at[dest / item])
            else:
                groups[key] = (hashes, {item: dest / item for item in hashes})
        if operation == "quarantine":
            shutil.rmtree(dest)
        retired[json.loads(record.read_text())["name"]] = now
    if operation == "quarantine":
        checksum = request["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", checksum) or not request["reason"].strip():
            raise ValueError("Expected SHA-256 and quarantine reason")
        if not dry:
            quarantine.mkdir(exist_ok=True)
            check_path(quarantine, pool)
            with tempfile.TemporaryDirectory(dir=quarantine) as tmp:
                marker = Path(tmp) / "marker"
                marker.write_text(json.dumps({"reason": request["reason"], "timestamp": now}))
                marker.replace(quarantine / checksum)
        return {"affected_units": sorted(affected), "dry_run": dry}
    files = {}
    keys = {}
    for key, (hashes, paths) in groups.items():
        if key in conflicts or not blocked.isdisjoint(hashes.values()):
            continue
        created = min(created_at[p] for p in paths.values())
        if operation == "prune":
            if now - created >= policy["max_ttl_days"] * 86400:
                continue
            if request.get("usage_complete") is True:
                last = max(request["last_used"].get(h, created) for h in hashes.values())
                if now - max(created, last) >= policy["idle_ttl_days"] * 86400:
                    continue
        files.update(paths)
        keys.update(dict.fromkeys(paths, key))
    reclaimed = count = 0
    if not dry and records:
        for archive, timestamp in list(retired.items()):
            if not re.fullmatch(r"(base|delta)_[a-zA-Z0-9_.-]+\.tar\.zst", archive):
                raise ValueError("Invalid retired archive")
            if now - timestamp < 86400:
                continue
            old = pool / archive
            targets = [old]
            if archive.startswith("delta_"):
                targets.insert(0, pool / "records" / (archive.removesuffix(".tar.zst") + ".json"))
            for target in targets:
                if target.exists():
                    check_path(target, pool)
                    size = target.stat().st_size
                    target.unlink()
                    reclaimed += size
                    count += 1
            del retired[archive]
        publish(
            root,
            rel,
            request["app"],
            rel.parts[1],
            files,
            uuid.uuid4().hex,
            keys=keys,
            retired=retired,
            created_at=created_at,
        )
    return {
        "dry_run": dry,
        "kept_files": len(files),
        "conflicts": sorted(conflicts),
        "reclaimed_bytes": reclaimed,
        "reclaimed_files": count,
    }


def writer_identity(request):
    if not re.fullmatch("[1-9][0-9]*", request["build"]):
        raise ValueError("Invalid build")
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
    return identity


def execute(operation, request):
    if request["api_version"] != 1 or request["app"]["name"] != "kernel_cache":
        raise ValueError("Unsupported adapter")
    app = request["app"]
    paths = request.get("paths", {})
    if paths.get("shared", str(ROOT)) != str(ROOT) or paths.get("local", str(LOCAL)) != str(LOCAL):
        raise ValueError("Unexpected mount path")
    if operation in MAINTENANCE:
        check_path(ROOT, ROOT)
        return maintain(ROOT, operation, request)
    if operation == "store":
        if (
            not os.statvfs(LOCAL.parent).f_flag & os.ST_RDONLY
            or os.statvfs(ROOT).f_flag & os.ST_RDONLY
        ):
            raise ValueError("Expected read-only local inputs and a writable shared cache")
    module = runtime()
    if module is None:
        missing = [
            name
            for name, policy in app["sub_caches"].items()
            if name != "triton" and policy["enabled"]
        ]
        if missing:
            print(
                f"[shared_cache] Missing kernel_cache runtime, skipping {missing}", file=sys.stderr
            )
            if not app["sub_caches"]["triton"]["enabled"]:
                return {"state": "cold"} if operation == "load" else {}
    if operation == "load":
        result = load(ROOT, LOCAL, app, module)
    elif operation == "usage":
        result = inspect_local(ROOT, LOCAL, app, module)
    elif operation == "store" and re.fullmatch(r"[0-9]+", request["build"]):
        check_path(ROOT, ROOT)
        identity = writer_identity(request)
        result = inspect_local(ROOT, LOCAL, app, module, identity)
    else:
        raise ValueError("Invalid cache operation")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["load", "usage", "store", *MAINTENANCE])
    parser.add_argument("--request", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    operation = args.operation
    start = time.time_ns() // 1000000
    result = {}
    status = "ok"
    reason = ""

    request = {}

    def timeout(signum, frame):
        raise TimeoutError("Cache deadline exceeded")

    try:
        request = json.loads(
            args.request.read_text()
            if args.request
            else base64.b64decode(os.environ["TRTLLM_CACHE_POLICY"])
        )
        if "deadline_ms" in request:
            seconds = (request["deadline_ms"] - time.time() * 1000) / 1000
            if seconds <= 0:
                raise TimeoutError("Cache deadline exceeded")
            signal.signal(signal.SIGALRM, timeout)
            signal.setitimer(signal.ITIMER_REAL, seconds)
        result = execute(operation, request)
        if operation == "load" and result["state"] == "cold":
            status, reason = "miss", "No compatible files"
        elif not result or (
            operation == "store" and not any(v.get("published") for v in result.values())
        ):
            status, reason = "skip", "No eligible units"
    except Exception as exc:
        status, reason = "error", str(exc)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        end = time.time_ns() // 1000000
        summary = {"status": status, "reason": reason, "duration_ms": end - start}
        if args.result:
            with tempfile.TemporaryDirectory(dir=args.result.parent) as tmp:
                pending = Path(tmp) / "result"
                context = (
                    {key: request.get(key) for key in ("cluster", "stage", "job", "build")}
                    if isinstance(request, dict)
                    else {}
                )
                app = request.get("app", {}) if isinstance(request, dict) else {}
                if not isinstance(app, dict):
                    app = {}
                context.update(
                    operation=operation,
                    app=app.get("name"),
                    version=app.get("version"),
                    node=os.environ.get("SLURM_NODEID"),
                    slurm_job=os.environ.get("SLURM_JOB_ID"),
                    attempt=os.environ.get("SLURM_RESTART_COUNT", "0"),
                )
                pending.write_text(json.dumps({**context, **summary, **result}))
                pending.replace(args.result)
    result.pop("loaded_caches", None)
    for data in result.values():
        if isinstance(data, dict):
            data.pop("used_hashes", None)
            data.pop("published_hashes", None)
    result.update(summary)
    event = {
        "v": 1,
        "layer": "L3",
        "kind": "phase",
        "phase_id": "shared_cache_" + operation,
        "start_ms": start,
        "end_ms": time.time_ns() // 1000000,
        "meta": result,
    }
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
