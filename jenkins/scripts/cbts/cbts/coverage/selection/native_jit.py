# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Runtime C++/CUDA compilation (JIT) system models with transitive include closure."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from cbts.coverage.selection.native_change_analysis import (
    NATIVE_SOURCE_SUFFIXES,
    TEST_ONLY,
    Seed,
    classify_native_path,
    is_native_path,
    mask_cpp,
)
from cbts.coverage.selection.native_prebuilt import git_paths

RUNTIME_COMPILER_APIS = (
    "nvrtcCreateProgram",
    "nvrtcCompileProgram",
    "nvJitLinkCreate",
    "cuLinkCreate",
    "nvPTXCompilerCreate",
)
RUNTIME_COMPILER_CALL_RE = re.compile(rf"\b({'|'.join(RUNTIME_COMPILER_APIS)})\s*\(")
_XQA_NVRTC_WRAPPER = (
    "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/"
    "decoderXQAImplJIT/nvrtcWrapper/src/nvrtcWrapper.cpp"
)
KNOWN_RUNTIME_COMPILER_CALLERS: dict[str, str] = {
    "cpp/include/tensorrt_llm/deep_gemm/compiler.cuh": "deep_gemm",
    "cpp/kernels/xqa/nvrtc/test_nvrtc.cpp": "test_only",
    "cpp/kernels/xqa/test/test.cpp": "test_only",
    "cpp/tensorrt_llm/common/cudaDriverWrapper.cpp": "driver_wrapper",
    "cpp/tensorrt_llm/common/cudaDriverWrapper.h": "driver_wrapper",
    _XQA_NVRTC_WRAPPER: "xqa_jit",
}
PENDING_JIT_CALLERS: dict[str, str] = {}


@dataclass(frozen=True)
class JitSystem:
    name: str
    root: str
    sources: frozenset[str] = frozenset()
    hosts: frozenset[str] = frozenset()
    generators: frozenset[str] = frozenset()
    entry_seeds: tuple[Seed, ...] = ()
    limitation: str = ""


def _include_closure_sources(
    roots: Iterable[str],
    include_closure: Callable[[str], frozenset[str] | None],
) -> frozenset[str]:
    """Return `roots` and every tracked C/C++ header they include transitively."""
    closed = set(roots)
    for path in list(closed):
        closure = include_closure(path)
        if closure is not None:
            closed.update(p for p in closure if p.endswith(NATIVE_SOURCE_SUFFIXES))
    return frozenset(closed)


def build_jit_systems(
    tracked_files: Iterable[str],
    include_closure: Callable[[str], frozenset[str] | None],
) -> tuple[JitSystem, ...]:
    """Construct the 4 modelled C++ runtime compilation systems with transitive header closure."""
    tracked = set(tracked_files)

    # 1. XQA NVRTC JIT system
    xqa_root = "cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/decoderXQAImplJIT/"
    xqa_files = {
        p for p in tracked if p.startswith(xqa_root) and p.endswith(NATIVE_SOURCE_SUFFIXES)
    }
    xqa_hosts = {
        p for p in xqa_files if "nvrtcWrapper/" not in p and p.endswith((".cpp", ".cu", ".h"))
    }
    xqa_sources = _include_closure_sources(xqa_files, include_closure)
    xqa_seeds = (
        Seed(
            name="compile",
            kind="member",
            origin=f"{xqa_root}compileEngine.cpp",
            class_name="CompileEngine",
            namespace="tensorrt_llm::kernels",
        ),
    )

    # 2. trtllm-gen FMHA JIT system
    tgen_root = "cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/"
    tgen_files = {
        p for p in tracked if p.startswith(tgen_root) and p.endswith(NATIVE_SOURCE_SUFFIXES)
    }
    tgen_sources = _include_closure_sources(tgen_files, include_closure)

    # 3. fmha_v2 JIT / generator system
    fmha2_root = "cpp/kernels/fmha_v2/"
    fmha2_cubin = "cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/cubin/"
    fmha2_files = {
        p
        for p in tracked
        if (p.startswith(fmha2_root) and p.endswith(NATIVE_SOURCE_SUFFIXES))
        or p.startswith(fmha2_cubin)
    }
    fmha2_gens = {p for p in tracked if p.startswith(fmha2_root) and p.endswith(".py")}

    # 4. DeepGEMM JIT wrapper
    dgemm_root = "cpp/include/tensorrt_llm/deep_gemm/"
    dgemm_files = {
        p
        for p in tracked
        if (p.startswith(dgemm_root) or p.startswith("cpp/tensorrt_llm/kernels/deepGemm/"))
        and p.endswith(NATIVE_SOURCE_SUFFIXES)
    }

    return (
        *(
            JitSystem(
                name="unmodelled_runtime_compiler",
                root=path,
                sources=_include_closure_sources({path}, include_closure),
                limitation=f"unmodelled runtime compiler ({api}) in {path}",
            )
            for path, api in sorted(PENDING_JIT_CALLERS.items())
            if path in tracked
        ),
        JitSystem(
            name="xqa_jit",
            root=xqa_root,
            sources=xqa_sources,
            hosts=frozenset(xqa_hosts),
            entry_seeds=xqa_seeds,
        ),
        JitSystem(
            name="trtllm_gen",
            root=tgen_root,
            sources=tgen_sources,
            hosts=frozenset(
                p for p in tgen_files if p.endswith(("fmhaRunner.cpp", "fmhaRunner.h"))
            ),
            entry_seeds=(
                Seed(
                    name="TllmGenFmhaRunner",
                    kind="type",
                    origin="cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/fmhaRunner.h",
                    namespace="tensorrt_llm::kernels",
                ),
            ),
        ),
        JitSystem(
            name="fmha_v2",
            root=fmha2_root,
            sources=_include_closure_sources(fmha2_files, include_closure),
            generators=frozenset(fmha2_gens),
            entry_seeds=(
                Seed(
                    name="FusedMHARunnerV2",
                    kind="type",
                    origin="cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/fmhaRunner.h",
                    namespace="tensorrt_llm::kernels",
                ),
            ),
        ),
        JitSystem(
            name="deep_gemm",
            root=dgemm_root,
            sources=_include_closure_sources(dgemm_files, include_closure),
            hosts=frozenset(dgemm_files),
        ),
    )


def probe_runtime_compilers(
    repo_root: Path,
    *,
    read_source: Callable[[str], str | None] | None = None,
    tracked_files: Iterable[str] | None = None,
) -> dict[str, str]:
    """Scan `cpp/` non-test sources for runtime compiler API calls (`path -> api_name`)."""
    raw_paths = (
        tracked_files
        if (tracked_files is not None and read_source is not None)
        else git_paths(
            [
                "grep",
                "-Ilw",
                "-E",
                "|".join(RUNTIME_COMPILER_APIS),
                "--",
                "cpp/",
                "tensorrt_llm/_torch/modeling_v2/",
            ],
            repo_root,
            allow_exit_1=True,
        )
    )
    candidates = [
        p
        for p in raw_paths
        if is_native_path(p)
        and p.endswith(NATIVE_SOURCE_SUFFIXES)
        and classify_native_path(p).kind != TEST_ONLY
    ]
    found: dict[str, str] = {}
    for path in sorted(candidates):
        src = (
            read_source(path)
            if read_source is not None
            else (repo_root / path).read_text(encoding="utf-8", errors="ignore")
            if (repo_root / path).is_file()
            else None
        )
        if not src:
            continue
        m = RUNTIME_COMPILER_CALL_RE.search(mask_cpp(src).code)
        if m:
            found[path] = m.group(1)
    return found


def check_jit_contract(
    repo_root: Path,
    *,
    read_source: Callable[[str], str | None] | None = None,
    tracked_files: Iterable[str] | None = None,
    known_callers: dict[str, str] | None = None,
    pending_callers: dict[str, str] | None = None,
) -> str | None:
    """Return a diagnostic with the `--fix` command when unmodelled runtime compilers appear."""
    known = KNOWN_RUNTIME_COMPILER_CALLERS if known_callers is None else known_callers
    pending = PENDING_JIT_CALLERS if pending_callers is None else pending_callers
    probed = probe_runtime_compilers(
        repo_root, read_source=read_source, tracked_files=tracked_files
    )
    unregistered = {
        p: api for p, api in sorted(probed.items()) if p not in known and p not in pending
    }
    if not unregistered:
        return None
    items = "\n  - ".join(f"{p} (calls {api})" for p, api in unregistered.items())
    return (
        f"CBTS runtime-compiler JIT contract mismatch — new unmodelled C++ runtime compiler(s):\n"
        f"  - {items}\n"
        "Either model its entry_seeds in build_jit_systems() and add it to KNOWN_RUNTIME_COMPILER_CALLERS,\n"
        "or auto-register it in PENDING_JIT_CALLERS (fail-closed decline) by running:\n"
        "  PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.coverage.selection.native_jit --fix"
    )


def fix_jit_contract(
    repo_root: Path,
    *,
    target_file: Path | None = None,
    read_source: Callable[[str], str | None] | None = None,
    tracked_files: Iterable[str] | None = None,
    known_callers: dict[str, str] | None = None,
) -> bool:
    """Auto-register new runtime compiler files into `PENDING_JIT_CALLERS` in `target_file`."""
    path = target_file or Path(__file__).resolve()
    known = KNOWN_RUNTIME_COMPILER_CALLERS if known_callers is None else known_callers
    probed = probe_runtime_compilers(
        repo_root, read_source=read_source, tracked_files=tracked_files
    )
    new_pending = {p: api for p, api in sorted(probed.items()) if p not in known}
    if new_pending:
        body = "\n".join(f'    "{k}": "{v}",' for k, v in sorted(new_pending.items()))
        replacement = f"PENDING_JIT_CALLERS: dict[str, str] = {{\n{body}\n}}"
    else:
        replacement = "PENDING_JIT_CALLERS: dict[str, str] = {}"
    text = path.read_text(encoding="utf-8")
    new_text = re.sub(
        r"PENDING_JIT_CALLERS:\s*dict\[str,\s*str\]\s*=\s*\{[^}]*\}",
        replacement,
        text,
    )
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[6]
    if "--fix" in sys.argv:
        changed = fix_jit_contract(root)
        print(
            "Updated PENDING_JIT_CALLERS in native_jit.py."
            if changed
            else "JIT contract already up to date."
        )
        sys.exit(0)
    err = check_jit_contract(root)
    if err:
        print(err, file=sys.stderr)
        sys.exit(1)
    print("CBTS runtime-compiler JIT contract OK.")
