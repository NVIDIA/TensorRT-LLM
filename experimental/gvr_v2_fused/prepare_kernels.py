# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare the MXFP4 prefill kernels from a local FlashInfer source tree."""

import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

__all__ = ["FLASHINFER_REVISION", "prepare"]

FLASHINFER_REVISION = "204990ef9d824df47e6772bbfacf822d604f56d5"
_SOURCE_SHA256 = "2b9392ef110cb7a5d535204479e88c27eaa91defe495b3cbdedf9ea0fbb7d153"
_HERE = Path(__file__).resolve().parent
_ROOT = Path("flashinfer/experimental/attn_scores")
_TOPK = Path("kernels/selective_topk")
_PREFILL = _TOPK / "prefill"

# Only the MXFP4 path and its common imports are needed.
_HELPERS = (
    Path("kernels/__init__.py"),
    _TOPK / "__init__.py",
    _TOPK / "api.py",
    _TOPK / "mqa_logits_util.py",
    _TOPK / "ordering.py",
    _TOPK / "packed.py",
    _TOPK / "pdl.py",
    _PREFILL / "__init__.py",
    _PREFILL / "bank_local_index.py",
    _PREFILL / "candidate_blocks.py",
    _PREFILL / "candidate_publication.py",
    _PREFILL / "candidate_publication_sort.py",
    _PREFILL / "candidate_readiness.py",
    _PREFILL / "deterministic.py",
    _PREFILL / "fp4_queue_recovery.py",
    _PREFILL / "fused_recovery_emit.py",
    _PREFILL / "half_filter_boundary.py",
    _PREFILL / "integer_relu_fast.py",
    _PREFILL / "native_heads.py",
    _PREFILL / "native_lowp_math.py",
    _PREFILL / "qsa_publish.py",
    _PREFILL / "queue_recovery_compile.py",
    _PREFILL / "recovery_selection.py",
    _PREFILL / "recovery_streaming.py",
    _PREFILL / "selection.py",
    _PREFILL / "small_crossing.py",
    _PREFILL / "subset_barrier.py",
    _PREFILL / "weighted_heads.py",
)
_FILTER = {
    "compile.py": "ratchet.py",
    "filter.py": "fp4_safe_filter.py",
    "publish.py": "qsa_publish.py",
}
_VARIANTS = {
    "short16": _FILTER,
    "stream": {
        **_FILTER,
        "recovery.py": "fp4_queue_recovery.py",
        "recovery_compile.py": "queue_recovery_compile.py",
    },
}


def _read_sources(source: Path) -> dict[Path, bytes]:
    paths = set(_HELPERS)
    for mapping in _VARIANTS.values():
        paths.update(_PREFILL / name for name in mapping.values())
    # Verify the bytes that we will use. This also supports an unpacked source archive.
    files = {path: (source / _ROOT / path).read_bytes() for path in sorted(paths)}
    digest = hashlib.sha256()
    for path, data in files.items():
        digest.update(path.as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(data).digest())
    if digest.hexdigest() != _SOURCE_SHA256:
        raise ValueError(f"Expected the FlashInfer sources from commit {FLASHINFER_REVISION}")
    return files


def _compiler_source(data: bytes) -> bytes:
    # Keep the copyright header, imports and MXFP4 compiler only.
    lines = data.splitlines(keepends=True)
    return b"".join(lines[:28] + lines[301:411])


def prepare(source: Path, destination: Path) -> None:
    """Build an isolated Python package for the two prefill schedules.

    Args:
        source: Root of the pinned FlashInfer checkout or source archive.
        destination: Build directory. Its attn_scores subdirectory must be new.
    """
    files = _read_sources(source)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temporary:
        package = Path(temporary).resolve() / "attn_scores"
        for relative in _HELPERS:
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files[relative])
        (package / "__init__.py").touch()
        (package / "NOTICE").write_bytes((_HERE / "NOTICE").read_bytes())
        prefill = package / _PREFILL
        for variant, mapping in _VARIANTS.items():
            folder = prefill / variant
            folder.mkdir()
            (folder / "__init__.py").touch()
            for name, original in mapping.items():
                data = files[_PREFILL / original]
                if name == "compile.py":
                    data = _compiler_source(data)
                (folder / name).write_bytes(data)

        # Keep Git in the build directory even for builds inside another checkout.
        subprocess.run(
            ["git", "apply", "--unidiff-zero", "--whitespace=error", _HERE / "prefill.patch"],
            cwd=prefill,
            env={"PATH": os.environ["PATH"], "GIT_CEILING_DIRECTORIES": str(prefill.parent)},
            check=True,
        )
        for path in prefill.glob("*/*.py"):
            compile(path.read_bytes(), str(path), "exec")
        package.rename(destination / package.name)
