# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nvcc builds of the rs_fused kernels that copy the library's fused sampler (fusedSamplingKernelsCommon.cuh): the
library's own Release flags (``-O3``, no fast math: ``FAST_MATH`` is off in cpp/CMakeLists.txt) so that the copied
statements compile to the same arithmetic, a C ABI loaded with ctypes, one shared library per source set and SM in a
cache directory keyed by the sources and the flags (file-locked: the ranks of a node build it once)."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess  # nosec B404
import threading
from pathlib import Path
from typing import Dict, Sequence, Tuple

import torch

CACHE_ENV = "TRTLLM_RS_FUSED_CACHE"
HEADERS = (
    "fusedSamplingKernelsCommon.cuh",
    "fusedSamplingKernels.h",
    "fusedSamplingKernelsInternal.h",
)
#: nvcc flags of the build (part of the cache key).
NVCC_FLAGS = (
    "-O3",
    "-DNDEBUG",
    "-lineinfo",
    "-std=c++17",
    "--expt-extended-lambda",
    "--expt-relaxed-constexpr",
)
_HERE = Path(__file__).resolve().parent
_LOCK = threading.Lock()
_LIBS: Dict[Tuple[str, Tuple[int, int]], ctypes.CDLL] = {}


def _nvcc() -> str:
    for cand in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if cand and os.path.exists(os.path.join(cand, "bin", "nvcc")):
            return os.path.join(cand, "bin", "nvcc")
    return "nvcc"


def _cache_dir(source: str, cc: Tuple[int, int]) -> Path:
    h = hashlib.sha256(" ".join(NVCC_FLAGS).encode())
    for name in (source, *HEADERS):
        h.update((_HERE / name).read_bytes())
    base = os.environ.get(CACHE_ENV) or os.path.join(
        os.path.expanduser("~"), ".cache", "tensorrt_llm", "rs_fused"
    )
    return Path(base) / f"{Path(source).stem}-{h.hexdigest()[:16]}-sm{cc[0]}{cc[1]}"


def load(source: str, device: torch.device) -> ctypes.CDLL:
    """The built and loaded library of ``source`` (built on first use; never inside a CUDA-graph capture)."""
    cc = torch.cuda.get_device_capability(device)
    key = (source, cc)
    so = _LIBS.get(key)
    if so is not None:
        return so
    with _LOCK:
        so = _LIBS.get(key)
        if so is not None:
            return so
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"rs_fused: {source} first used inside a CUDA-graph capture (prepare it first)"
            )
        out_dir = _cache_dir(source, cc)
        out_dir.mkdir(parents=True, exist_ok=True)
        lib = out_dir / f"lib{Path(source).stem}.so"
        with open(out_dir / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not lib.exists():
                arch = f"{cc[0]}{cc[1]}a"
                tmp = out_dir / f"{lib.name}.{os.getpid()}.tmp"
                cmd = [
                    _nvcc(),
                    *NVCC_FLAGS,
                    f"-gencode=arch=compute_{arch},code=sm_{arch}",
                    "-Xcompiler",
                    "-fPIC",
                    "-shared",
                    "-o",
                    str(tmp),
                    str(_HERE / source),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"rs_fused: nvcc failed ({' '.join(cmd)}):\n{res.stderr[-4000:]}"
                    )
                os.replace(tmp, lib)
        so = _LIBS[key] = ctypes.CDLL(str(lib))
        return so


def bind(so: ctypes.CDLL, name: str, argtypes: Sequence) -> None:
    fn = getattr(so, name)
    fn.restype = ctypes.c_int
    fn.argtypes = list(argtypes)
