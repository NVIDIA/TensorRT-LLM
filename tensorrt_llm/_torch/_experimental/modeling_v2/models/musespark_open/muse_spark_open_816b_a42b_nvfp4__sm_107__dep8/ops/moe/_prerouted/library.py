# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The prerouted MoE glue: the image's TRTLLM-Gen NVFP4 expert runner called with caller-supplied routing metadata.

``dep8_moe_prerouted.cpp`` (host code only) calls ``MoE::Runner::run`` -- the FC1 and FC2 kernels that
``torch.ops.trtllm.fp4_block_scale_moe_runner`` launches after its routing kernel -- on routing metadata the
caller already holds (the ``a2a_stack`` dispatch writes it), and ``Routing::Runner::run`` (that op's routing
kernel, for the tests' reference metadata). Both runners are exported by the installed ``libtensorrt_llm.so``;
their class layouts come from the image's own build-tree headers, copied under ``include/`` with their sha256 in
``include/MANIFEST.sha256`` (each digested into the library name with the source and the flags).

Built by ``ops/_jit`` (the target's shared JIT machinery) as a host-code library: the host compiler with the
image build's defines, the copied headers and the CUDA headers on the include path, linked to
``libtensorrt_llm.so`` of the installed package (rpath). The C ABI is bound with ``ctypes`` and checked against
the library's own report (ABI version, argument struct size).
"""

from __future__ import annotations

import ctypes
import functools
import pathlib
from types import SimpleNamespace
from typing import Any, Tuple

from ... import _jit

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
INCLUDE_DIR = SOURCE_DIR / "include"
MANIFEST = "include/MANIFEST.sha256"
#: ABI 2: ``dep8_moe_prerouted_run_gemm2`` / ``dep8_moe_prerouted_gemm2_config`` (FC2 alone, for a caller
#: that ran FC1 itself: gen lever ``cute_fc1``).
ABI = 2

#: The image build's preprocessor definitions for the TensorRT-LLM C++ sources the headers come from
#: (``cpp/build`` of the image's source tree: its compile commands for ``thop/moe``).
DEFINES = (
    "-DENABLE_BF16",
    "-DENABLE_FP4",
    "-DENABLE_FP8",
    "-DENABLE_MULTI_DEVICE=1",
    "-DENABLE_NVSHMEM=0",
    "-DTLLM_ENABLE_CUDA",
    "-DTLLM_GEN_EXPORT_INTERFACE",
    "-DTLLM_RUBIN_FEATURES",
    "-DTORCH_CUDA=1",
    "-DTRTLLM_ABI_NAMESPACE=_v1",
    "-DOMPI_SKIP_MPICXX",
    "-DCOMPILE_BLACKWELL_TMA_GEMMS",
    "-DCOMPILE_BLACKWELL_TMA_GROUPED_GEMMS",
    "-DCOMPILE_BLACKWELL_SM103_TMA_GEMMS",
    "-DCOMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS",
    "-DTLLM_FMHA_TRTLLM_COMPAT",
    "-DUSE_C10D_NCCL",
    "-DUSE_DISTRIBUTED",
)


def header_files() -> Tuple[str, ...]:
    """The copied headers, as ``MANIFEST.sha256`` lists them (paths relative to this directory)."""
    lines = (SOURCE_DIR / MANIFEST).read_text().splitlines()
    return tuple(
        "include/" + line.split(None, 1)[1].strip()
        for line in lines
        if line.strip() and not line.startswith("#")
    )


def _engine_library_dir() -> str:
    import tensorrt_llm

    return str(pathlib.Path(tensorrt_llm.__file__).resolve().parent / "libs")


def _cuda_include_dir() -> str:
    from torch.utils.cpp_extension import CUDA_HOME

    return str(pathlib.Path(CUDA_HOME or "/usr/local/cuda") / "include")


def jit_spec() -> _jit.Spec:
    """The build spec: the translation unit, the manifest and every copied header digested; the host
    compiler with the build's defines; linked to the installed ``libtensorrt_llm.so``."""
    libs = _engine_library_dir()
    return _jit.Spec(
        library_name="musespark_open_dep8_moe_prerouted",
        source_dir=SOURCE_DIR,
        sources=("dep8_moe_prerouted.cpp", MANIFEST) + header_files(),
        nvcc_flags=(),
        host_flags=(
            "-O2",
            "-std=c++20",
            "-w",
            f"-I{INCLUDE_DIR / 'cpp'}",
            f"-I{INCLUDE_DIR / 'cpp' / 'include'}",
            "-isystem",
            str(INCLUDE_DIR / "cpp" / "build" / "_deps" / "cutlass-src" / "include"),
            "-isystem",
            _cuda_include_dir(),
        )
        + DEFINES,
        ld_flags=(f"-L{libs}", "-ltensorrt_llm", f"-Wl,-rpath,{libs}"),
        include_source_dir=False,
        what="the dep8 prerouted MoE glue",
    )


def _bind(path: str) -> SimpleNamespace:
    c_vp, c_i, c_i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64

    class RunArgs(ctypes.Structure):
        _fields_ = (
            [
                (name, c_vp)
                for name in (
                    "hidden_states",
                    "hidden_states_scale",
                    "topk_weights",
                    "topk_ids",
                    "gemm1_weights",
                    "gemm1_weights_scale",
                    "gemm2_weights",
                    "gemm2_weights_scale",
                    "gemm1_bias",
                    "gemm1_alpha",
                    "gemm1_beta",
                    "gemm1_clamp_limit",
                    "gemm2_bias",
                    "output1_scales_scalar",
                    "output1_scales_gate_scalar",
                    "output2_scales_scalar",
                    "permuted_idx_size",
                    "expanded_idx_to_permuted_idx",
                    "permuted_idx_to_token_idx",
                    "cta_idx_xy_to_batch_idx",
                    "cta_idx_xy_to_mn_limit",
                    "num_non_exiting_ctas",
                    "gemm1_output",
                    "gemm1_output_scale",
                    "gemm2_output",
                    "bmm1_workspace",
                    "bmm2_workspace",
                )
            ]
            + [("config", c_i64)]
            + [
                (name, c_i)
                for name in (
                    "num_tokens",
                    "top_k",
                    "hidden_size",
                    "intermediate_size",
                    "num_experts",
                    "local_expert_offset",
                    "local_num_experts",
                    "total_max_padded_tokens",
                    "device",
                    "pad_",
                )
            ]
        )

    lib = ctypes.CDLL(path)
    lib.dep8_moe_prerouted_abi.restype = c_i
    lib.dep8_moe_prerouted_run_args_size.restype = c_i
    lib.dep8_moe_prerouted_fine_grained.restype = c_i
    lib.dep8_moe_prerouted_create.restype = c_vp
    lib.dep8_moe_prerouted_create.argtypes = [c_i, c_i]
    lib.dep8_moe_prerouted_sizes.restype = c_i
    lib.dep8_moe_prerouted_sizes.argtypes = [c_vp] + [c_i] * 7 + [c_i64, ctypes.POINTER(c_i64)]
    lib.dep8_moe_prerouted_valid.restype = c_i
    lib.dep8_moe_prerouted_valid.argtypes = [c_vp] + [c_i] * 5 + [c_i64, ctypes.POINTER(c_i64)]
    lib.dep8_moe_prerouted_run.restype = c_i
    lib.dep8_moe_prerouted_run.argtypes = [c_vp, ctypes.POINTER(RunArgs), c_vp]
    lib.dep8_moe_prerouted_run_gemm2.restype = c_i
    lib.dep8_moe_prerouted_run_gemm2.argtypes = [c_vp, ctypes.POINTER(RunArgs), c_vp]
    lib.dep8_moe_prerouted_gemm2_config.restype = c_i
    lib.dep8_moe_prerouted_gemm2_config.argtypes = [c_vp, c_i64]
    lib.dep8_moe_prerouted_routing.restype = c_i
    lib.dep8_moe_prerouted_routing.argtypes = [c_vp] + [c_i] * 6 + [c_vp] * 11 + [c_vp]
    if lib.dep8_moe_prerouted_abi() != ABI:
        raise RuntimeError(f"{path}: ABI version {lib.dep8_moe_prerouted_abi()}, expected {ABI}")
    if lib.dep8_moe_prerouted_run_args_size() != ctypes.sizeof(RunArgs):
        raise RuntimeError(
            f"{path}: RunArgs is {lib.dep8_moe_prerouted_run_args_size()} B, the binding "
            f"{ctypes.sizeof(RunArgs)} B"
        )

    @functools.lru_cache(maxsize=None)
    def runner(tile: int, act_type: int) -> int:
        """The non-fine-grained runner of ``tile`` for ``act_type`` (one per process and key)."""
        ctx = lib.dep8_moe_prerouted_create(int(tile), int(act_type))
        if not ctx:
            raise RuntimeError(
                f"dep8 prerouted MoE: no TRTLLM-Gen NVFP4 runner for tile {tile}, act_type {act_type}"
            )
        return ctx

    @functools.lru_cache(maxsize=None)
    def sizes(
        tile: int,
        act_type: int,
        tokens: int,
        top_k: int,
        hidden: int,
        inter: int,
        experts: int,
        loc_off: int,
        nloc: int,
        config: int,
    ) -> Tuple[int, ...]:
        """(max padded tokens, gemm1 rows, gemm2 rows, route-map count, max CTAs, gemm1 output bytes, gemm1
        output-scale bytes, gemm2 output bytes, FC1 workspace bytes, FC2 workspace bytes) for one call shape."""
        out = (c_i64 * 10)()
        rc = lib.dep8_moe_prerouted_sizes(
            runner(tile, act_type),
            tokens,
            top_k,
            hidden,
            inter,
            experts,
            loc_off,
            nloc,
            config,
            out,
        )
        if rc != 0:
            raise RuntimeError(
                f"dep8 prerouted MoE: sizes failed for {tokens} tokens, config {config}"
            )
        return tuple(int(v) for v in out)

    @functools.lru_cache(maxsize=None)
    def valid(
        tile: int,
        act_type: int,
        tokens: int,
        top_k: int,
        hidden: int,
        inter: int,
        nloc: int,
        config: int,
    ) -> Tuple[bool, int]:
        """(whether ``config`` is a valid config of the runner for the shape, the runner's default config)."""
        default = c_i64(-1)
        rc = lib.dep8_moe_prerouted_valid(
            runner(tile, act_type),
            tokens,
            top_k,
            hidden,
            inter,
            nloc,
            config,
            ctypes.byref(default),
        )
        if rc < 0:
            raise RuntimeError(f"dep8 prerouted MoE: config query failed for {tokens} tokens")
        return rc == 1, int(default.value)

    @functools.lru_cache(maxsize=None)
    def gemm2_config(tile: int, act_type: int, config: int) -> int:
        """The FC2 kernel config ``MoE::Runner::run`` launches for MoE config ``config`` (ABI 2)."""
        g2 = lib.dep8_moe_prerouted_gemm2_config(runner(tile, act_type), int(config))
        if g2 < 0:
            raise RuntimeError(
                f"dep8 prerouted MoE: MoE config {config} of tile {tile} has no FC2 config"
            )
        return int(g2)

    return SimpleNamespace(
        path=path,
        lib=lib,
        ctypes=ctypes,
        RunArgs=RunArgs,
        runner=runner,
        sizes=sizes,
        valid=valid,
        gemm2_config=gemm2_config,
        fine_grained=lambda: bool(lib.dep8_moe_prerouted_fine_grained()),
    )


_BOUND: dict = {}


def library() -> SimpleNamespace:
    """The prerouted MoE glue (built and bound on first use; one per process)."""
    lib = _BOUND.get("moe_prerouted")
    if lib is None:
        lib = _BOUND["moe_prerouted"] = _jit.load(jit_spec(), _bind)
    return lib


def load_agreed(mapping: Any) -> SimpleNamespace:
    """``library()`` on every rank of ``mapping``'s TP group, then an agreement (collective).

    Raises:
        RuntimeError: on every rank when the library failed to build or load on any rank.
    """
    return _jit.load_agreed(mapping, library, "dep8 prerouted MoE: the moe_prerouted library")
