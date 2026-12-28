# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import fcntl
import hashlib
import importlib
import importlib.util
import math
import os
import platform
import stat
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any

import torch
import triton

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE

from ..kernels.text_qk_norm_rope import text_qk_norm_rope_kernel
from ..kernels.text_swiglu import text_swiglu_kernel

_EXT_MODULE: Any = None
_EXT_MODULE_PATH: str | None = None


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _load_so_module(module_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create import spec for {so_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_build_key(source_path: Path) -> str:
    hasher = hashlib.sha256()
    hasher.update(source_path.read_bytes())
    hasher.update(f"|torch={torch.__version__}".encode("utf-8"))
    hasher.update(f"|py={sys.version_info.major}.{sys.version_info.minor}".encode("utf-8"))
    hasher.update(
        f"|abi={int(bool(getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', True)))}".encode("utf-8")
    )
    hasher.update(f"|arch={platform.machine()}".encode("utf-8"))
    return hasher.hexdigest()[:16]


def load_te_cpp_extension() -> Any:
    global _EXT_MODULE, _EXT_MODULE_PATH
    if _EXT_MODULE is not None:
        return _EXT_MODULE

    prebuilt_env = os.environ.get("H3_TE_CPP_PREBUILT_SO", "").strip()
    if prebuilt_env:
        prebuilt_path = Path(prebuilt_env)
        if not prebuilt_path.is_file():
            raise RuntimeError(f"H3_TE_CPP_PREBUILT_SO does not exist: {prebuilt_path}")
        module_name = prebuilt_path.name.split(".", 1)[0]
        _EXT_MODULE = _load_so_module(module_name, prebuilt_path)
        _EXT_MODULE_PATH = str(prebuilt_path)
        return _EXT_MODULE

    source_path = Path(__file__).resolve().parent / "csrc" / "te_cpp_runner.cpp"
    if not source_path.is_file():
        raise RuntimeError(f"Missing C++ runner source file: {source_path}")

    build_key = _source_build_key(source_path)
    module_name = f"h3_te_cpp_runner_{build_key}"
    env_cache = os.environ.get("H3_TE_CPP_BUILD_DIR", "").strip()
    uid = os.getuid() if hasattr(os, "getuid") else None
    default_root = Path(tempfile.gettempdir()) / (
        f"h3_te_cpp_ext_cache_{uid}" if uid is not None else "h3_te_cpp_ext_cache"
    )
    cache_root = Path(env_cache) if env_cache else default_root
    if not env_cache and uid is not None and cache_root.is_symlink():
        raise RuntimeError(f"Refusing symlinked TE C++ extension cache dir: {cache_root}")
    cache_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not env_cache and uid is not None:
        root_st = os.lstat(cache_root)
        if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
            raise RuntimeError(
                f"Refusing non-directory/symlinked TE C++ extension cache dir: {cache_root}"
            )
        if root_st.st_uid != uid:
            raise RuntimeError(
                f"Unsafe TE C++ extension cache owner on {cache_root}: uid={root_st.st_uid} != {uid}"
            )
        if (stat.S_IMODE(root_st.st_mode) & 0o077) != 0:
            os.chmod(cache_root, 0o700)
            root_st = os.lstat(cache_root)
            if (stat.S_IMODE(root_st.st_mode) & 0o077) != 0:
                raise RuntimeError(
                    f"Unsafe TE C++ extension cache permissions on {cache_root}: "
                    f"mode={oct(stat.S_IMODE(root_st.st_mode))}"
                )
    build_dir = cache_root / build_key
    if not env_cache and uid is not None and build_dir.is_symlink():
        raise RuntimeError(f"Refusing symlinked TE C++ extension build dir: {build_dir}")
    build_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not env_cache and uid is not None:
        b_st = os.lstat(build_dir)
        if stat.S_ISLNK(b_st.st_mode) or not stat.S_ISDIR(b_st.st_mode) or b_st.st_uid != uid:
            raise RuntimeError(f"Unsafe TE C++ extension build dir: {build_dir}")
        if (stat.S_IMODE(b_st.st_mode) & 0o077) != 0:
            os.chmod(build_dir, 0o700)
    lock_path = build_dir / "build.lock"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    expected_so_names = (f"{module_name}{ext_suffix}", f"{module_name}.so")

    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            for cand_name in expected_so_names:
                cand_so = build_dir / cand_name
                if cand_so.is_file() and not cand_so.is_symlink():
                    if uid is not None and cand_so.stat().st_uid != uid:
                        raise RuntimeError(
                            f"Refusing TE C++ extension owned by another user: {cand_so}"
                        )
                    _EXT_MODULE = _load_so_module(module_name, cand_so)
                    _EXT_MODULE_PATH = str(cand_so)
                    return _EXT_MODULE

            from torch.utils import cpp_extension

            module = cpp_extension.load(
                name=module_name,
                sources=[str(source_path)],
                build_directory=str(build_dir),
                extra_cflags=["-O3", "-std=c++20", "-fvisibility=hidden", "-Wno-unused-parameter"],
                extra_ldflags=["-ldl"],
                with_cuda=True,
                is_python_module=True,
                verbose=_env_flag("H3_TE_CPP_VERBOSE_BUILD", False),
            )
            _EXT_MODULE = module
            _EXT_MODULE_PATH = getattr(module, "__file__", None)
            return module
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _extract_triton_meta(compiled: Any, label: str) -> dict[str, Any]:
    launcher = compiled.run
    if getattr(launcher, "gsan_enabled", False):
        raise RuntimeError(
            f"{label} compiled with gsan instrumentation; direct C++ launch disabled"
        )
    metadata = compiled.metadata
    tensordesc_meta = getattr(metadata, "tensordesc_meta", None)
    if tensordesc_meta:
        raise RuntimeError(f"{label} requires TMA tensor descriptors; direct C++ launch disabled")
    global_scratch_size = int(getattr(metadata, "global_scratch_size", 0) or 0)
    profile_scratch_size = int(getattr(metadata, "profile_scratch_size", 0) or 0)
    if global_scratch_size != 0 or profile_scratch_size != 0:
        raise RuntimeError(
            f"{label} requires non-zero Triton scratch "
            f"(global={global_scratch_size}, profile={profile_scratch_size})"
        )
    func_handle = int(compiled.function)
    if func_handle == 0:
        raise RuntimeError(f"{label} CUfunction handle is zero")
    return {
        "func": func_handle,
        "num_warps": int(metadata.num_warps),
        "num_ctas": int(getattr(metadata, "num_ctas", 1) or 1),
        "shared_mem": int(metadata.shared),
        "coop": int(bool(getattr(metadata, "launch_cooperative_grid", False))),
        "pdl": int(bool(getattr(metadata, "launch_pdl", False))),
        "global_scratch": 0,
        "profile_scratch": 0,
    }


def _runtime_signature_items(compiled: Any) -> list[tuple[str, str]]:
    constants = getattr(compiled.src, "constants", None) or {}
    const_names = set()
    arg_names = list(getattr(compiled.src.fn, "arg_names", ()))
    for key in constants:
        if isinstance(key, int) and 0 <= key < len(arg_names):
            const_names.add(arg_names[key])
        elif isinstance(key, str):
            const_names.add(key)
    items: list[tuple[str, str]] = []
    for key, sig_type in compiled.src.signature.items():
        name = arg_names[key] if isinstance(key, int) and 0 <= key < len(arg_names) else str(key)
        if sig_type == "constexpr" or name in const_names:
            continue
        items.append((name, str(sig_type)))
    return items


def _extract_flashinfer_norm_handles(
    hidden_size: int, device: torch.device
) -> tuple[str, int, int, tuple[Any, Any]]:
    if not IS_FLASHINFER_AVAILABLE:
        raise RuntimeError("FlashInfer is not available")
    from flashinfer.norm import _use_cuda_norm, device_support_pdl
    from flashinfer.norm.kernels.fused_add_rmsnorm import _get_compiled_fused_add_rmsnorm_kernel
    from flashinfer.norm.kernels.rmsnorm import (
        _get_compiled_rmsnorm_kernel,
        _torch_dtype_to_str,
        get_sm_version,
    )
    from tvm_ffi.libinfo import find_libtvm_ffi

    if _use_cuda_norm(device):
        raise RuntimeError("FLASHINFER_USE_CUDA_NORM is active; CuTe TVM-FFI path unavailable")

    pdl_env = os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"
    enable_pdl = device_support_pdl(device) if (pdl_env is None or pdl_env) else False
    dtype_str = _torch_dtype_to_str(torch.bfloat16)
    sm_version = get_sm_version(device)

    rmsnorm_fn = _get_compiled_rmsnorm_kernel(
        dtype_str, hidden_size, 0.0, enable_pdl, sm_version, contiguous=True
    )
    fused_add_fn = _get_compiled_fused_add_rmsnorm_kernel(
        dtype_str, hidden_size, 0.0, enable_pdl, sm_version, contiguous=True
    )

    def _unwrap_tvm_ffi_handle(fn: Any, label: str) -> tuple[int, Any]:
        ffi_obj = fn.__tvm_ffi_object__() if hasattr(fn, "__tvm_ffi_object__") else fn
        if not hasattr(ffi_obj, "__chandle__"):
            raise RuntimeError(f"{label} returned {type(ffi_obj).__name__} without __chandle__")
        handle = int(ffi_obj.__chandle__())
        if handle == 0:
            raise RuntimeError(f"{label} returned null TVM-FFI function handle")
        return handle, ffi_obj

    rmsnorm_handle, rmsnorm_ffi_obj = _unwrap_tvm_ffi_handle(rmsnorm_fn, "flashinfer_rmsnorm")
    fused_add_handle, fused_add_ffi_obj = _unwrap_tvm_ffi_handle(
        fused_add_fn, "flashinfer_fused_add_rmsnorm"
    )

    tvm_ffi_so_path = str(find_libtvm_ffi())
    return (
        tvm_ffi_so_path,
        rmsnorm_handle,
        fused_add_handle,
        (rmsnorm_fn, rmsnorm_ffi_obj, fused_add_fn, fused_add_ffi_obj),
    )


def _extract_qk_rope_handle(layer0: Any, device: torch.device) -> tuple[dict[str, Any], Any]:
    num_q = int(layer0.n_q)
    num_kv = int(layer0.n_kv)
    head_dim = int(layer0.dim)
    qkv_width = int(layer0.q_width + 2 * layer0.kv_width)
    dummy_qkv = torch.empty((1, qkv_width), dtype=torch.bfloat16, device=device)
    dummy_pos = torch.zeros((1,), dtype=torch.int32, device=device)
    heads_per_tile = 16
    grid = (1, triton.cdiv(num_q + num_kv, heads_per_tile))
    with torch.cuda.device(device):
        compiled = text_qk_norm_rope_kernel[grid](
            dummy_qkv,
            layer0.q_norm,
            layer0.k_norm,
            dummy_pos,
            num_q,
            num_kv,
            head_dim,
            int(layer0.rotary_dim),
            float(layer0.eps),
            float(layer0.theta),
            float(layer0.rope_factor),
            float(layer0.rope_low),
            float(layer0.rope_high),
            float(layer0.rope_attention_factor),
            HEADS_PER_TILE=heads_per_tile,
        )
    meta = _extract_triton_meta(compiled, "text_qk_norm_rope")
    runtime_sig = _runtime_signature_items(compiled)
    if len(runtime_sig) != 4 or not all(sig_type.startswith("*") for _, sig_type in runtime_sig):
        raise RuntimeError(f"Unexpected _text_qk_norm_rope runtime signature: {runtime_sig}")
    return meta, compiled


def _extract_swiglu_handle(local_ffn: int, device: torch.device) -> tuple[dict[str, Any], Any]:
    dummy_in = torch.empty((1, 2 * local_ffn), dtype=torch.bfloat16, device=device)
    dummy_out = torch.empty((1, local_ffn), dtype=torch.bfloat16, device=device)
    grid = (1, triton.cdiv(local_ffn, 1024))
    with torch.cuda.device(device):
        compiled = text_swiglu_kernel[grid](
            dummy_out,
            dummy_in,
            None,
            2 * local_ffn,
            local_ffn,
            False,
            1024,
        )
    meta = _extract_triton_meta(compiled, "swiglu")
    runtime_sig = _runtime_signature_items(compiled)
    if len(runtime_sig) == 4:
        has_scale_arg = False
        ptr_types = [runtime_sig[0][1], runtime_sig[1][1]]
        stride_sig = runtime_sig[2][1]
        width_sig = runtime_sig[3][1]
    elif len(runtime_sig) == 5:
        has_scale_arg = True
        ptr_types = [runtime_sig[0][1], runtime_sig[1][1], runtime_sig[2][1]]
        stride_sig = runtime_sig[3][1]
        width_sig = runtime_sig[4][1]
    else:
        raise RuntimeError(f"Unexpected _swiglu_kernel runtime signature: {runtime_sig}")

    if not all(sig_type.startswith("*") for sig_type in ptr_types):
        raise RuntimeError(f"Unexpected _swiglu_kernel pointer types: {runtime_sig}")
    if stride_sig not in ("i32", "i64") or width_sig not in ("i32", "i64"):
        raise RuntimeError(f"Unexpected _swiglu_kernel integer arg types: {runtime_sig}")

    meta["has_scale_arg"] = has_scale_arg
    meta["stride_is_i64"] = stride_sig == "i64"
    meta["width_is_i64"] = width_sig == "i64"
    return meta, compiled


class ConsolidatedTextEncoderRunner:
    """Owns the C++ TextEncoderRunner and pins all compiled kernel handles."""

    def __init__(
        self,
        encoder: Any,
        *,
        strided_qkv: bool = True,
    ) -> None:
        if len(encoder.layers) == 0:
            raise RuntimeError("Cannot build C++ runner for zero-layer text encoder")
        device = encoder.embedding.device
        if device.type != "cuda":
            raise RuntimeError("C++ text encoder runner requires CUDA tensors")
        if encoder._p2p_ar is not None:
            raise RuntimeError("C++ text encoder runner does not run with SymmMem P2P AllReduce")

        layer0 = encoder.layers[0]
        hidden_size = int(encoder.hidden_size)
        num_heads_q = int(layer0.n_q)
        num_heads_kv = int(layer0.n_kv)
        head_dim = int(layer0.dim)
        local_ffn = int(layer0.ff_slice.stop - layer0.ff_slice.start)
        fp32_partials = bool(layer0._fp32_tp_partials)
        attn_replicated = bool(getattr(layer0, "_attn_replicated", False))

        rope_key = (
            num_heads_q,
            num_heads_kv,
            head_dim,
            int(layer0.rotary_dim),
            float(layer0.eps),
            float(layer0.theta),
            float(layer0.rope_factor),
            float(layer0.rope_low),
            float(layer0.rope_high),
            float(layer0.rope_attention_factor),
            local_ffn,
            fp32_partials,
            attn_replicated,
        )
        for layer_idx, block in enumerate(encoder.layers):
            block_key = (
                int(block.n_q),
                int(block.n_kv),
                int(block.dim),
                int(block.rotary_dim),
                float(block.eps),
                float(block.theta),
                float(block.rope_factor),
                float(block.rope_low),
                float(block.rope_high),
                float(block.rope_attention_factor),
                int(block.ff_slice.stop - block.ff_slice.start),
                bool(block._fp32_tp_partials),
                bool(getattr(block, "_attn_replicated", False)),
            )
            if block_key != rope_key:
                raise RuntimeError(f"Heterogeneous layer {layer_idx} geometry is not supported")

        pg_name = ""
        if encoder.mapping.tp_size > 1:
            if (
                encoder.reduce is None
                or (
                    getattr(encoder.reduce, "process_group", None)
                    or getattr(encoder.reduce, "_process_group", None)
                )
                is None
            ):
                raise RuntimeError("C++ runner requires a c10d ProcessGroup for tp_size > 1")
            pg_name = str(
                (
                    getattr(encoder.reduce, "process_group", None)
                    or getattr(encoder.reduce, "_process_group", None)
                ).group_name
            )
        elif fp32_partials:
            raise RuntimeError("fp32_partials requires tp_size > 1")

        flash_attn_2_cuda = importlib.import_module("flash_attn_2_cuda")

        flash_attn_so_path = str(flash_attn_2_cuda.__file__)
        tvm_ffi_so_path, rmsnorm_handle, fused_add_handle, pinned_norms = (
            _extract_flashinfer_norm_handles(hidden_size, device)
        )
        qk_meta, pinned_qk = _extract_qk_rope_handle(layer0, device)
        swiglu_meta, pinned_swiglu = _extract_swiglu_handle(local_ffn, device)

        ext = load_te_cpp_extension()
        device_index = int(
            device.index if device.index is not None else torch.cuda.current_device()
        )
        softmax_scale = float(1.0 / math.sqrt(head_dim))

        runner = ext.TextEncoderRunner(
            hidden_size=hidden_size,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            local_ffn=local_ffn,
            softmax_scale=softmax_scale,
            fp32_partials=fp32_partials,
            strided_qkv=bool(strided_qkv),
            device_index=device_index,
            pg_name=pg_name,
            tvm_ffi_so_path=tvm_ffi_so_path,
            flash_attn_so_path=flash_attn_so_path,
            rmsnorm_handle=rmsnorm_handle,
            fused_add_rmsnorm_handle=fused_add_handle,
            qk_rope_func=qk_meta["func"],
            qk_rope_num_warps=qk_meta["num_warps"],
            qk_rope_num_ctas=qk_meta["num_ctas"],
            qk_rope_shared_mem=qk_meta["shared_mem"],
            qk_rope_coop=qk_meta["coop"],
            qk_rope_pdl=qk_meta["pdl"],
            qk_rope_global_scratch=qk_meta["global_scratch"],
            qk_rope_profile_scratch=qk_meta["profile_scratch"],
            swiglu_func=swiglu_meta["func"],
            swiglu_num_warps=swiglu_meta["num_warps"],
            swiglu_num_ctas=swiglu_meta["num_ctas"],
            swiglu_shared_mem=swiglu_meta["shared_mem"],
            swiglu_coop=swiglu_meta["coop"],
            swiglu_pdl=swiglu_meta["pdl"],
            swiglu_global_scratch=swiglu_meta["global_scratch"],
            swiglu_profile_scratch=swiglu_meta["profile_scratch"],
            swiglu_has_scale_arg=swiglu_meta["has_scale_arg"],
            swiglu_stride_is_i64=swiglu_meta["stride_is_i64"],
            swiglu_width_is_i64=swiglu_meta["width_is_i64"],
            attn_replicated=attn_replicated,
        )

        weight_ptrs: list[int] = []
        for block in encoder.layers:
            o_bias = block.o_proj.bias
            down_bias = block.down_proj.bias
            runner.add_layer(
                qkv_weight_t=block.qkv_proj.weight.t(),
                qkv_bias=block.qkv_proj.bias,
                o_weight_t=block.o_proj.weight.t(),
                o_bias_bf16=o_bias,
                o_bias_fp32=(
                    o_bias.float()
                    if (fp32_partials and not attn_replicated and o_bias is not None)
                    else None
                ),
                gate_up_weight_t=block.gate_up_proj.weight.t(),
                gate_up_bias=block.gate_up_proj.bias,
                down_weight_t=block.down_proj.weight.t(),
                down_bias_bf16=down_bias,
                down_bias_fp32=(
                    down_bias.float() if (fp32_partials and down_bias is not None) else None
                ),
                input_norm=block.input_norm,
                q_norm=block.q_norm,
                k_norm=block.k_norm,
                post_attn_norm=block.post_attn_norm,
                eps=float(block.eps),
            )
            weight_ptrs.extend(
                (
                    int(block.qkv_proj.weight.data_ptr()),
                    int(block.o_proj.weight.data_ptr()),
                    int(block.gate_up_proj.weight.data_ptr()),
                    int(block.down_proj.weight.data_ptr()),
                )
            )

        self._runner = runner
        self._pinned_handles = (pinned_norms, pinned_qk, pinned_swiglu)
        self._weight_ptrs = tuple(weight_ptrs)
        self._pg_name = pg_name
        self._ext_so_path = _EXT_MODULE_PATH
        self._fp32_partials = bool(fp32_partials)
        self._qk_meta = qk_meta
        self._swiglu_meta = swiglu_meta

    def matches_encoder(self, encoder: Any) -> bool:
        if len(encoder.layers) != int(self._runner.num_layers):
            return False
        pg_name = ""
        if (
            encoder.mapping.tp_size > 1
            and encoder.reduce is not None
            and (
                getattr(encoder.reduce, "process_group", None)
                or getattr(encoder.reduce, "_process_group", None)
            )
            is not None
        ):
            pg_name = str(
                (
                    getattr(encoder.reduce, "process_group", None)
                    or getattr(encoder.reduce, "_process_group", None)
                ).group_name
            )
        if pg_name != self._pg_name:
            return False
        first_layer = encoder.layers[0]
        last_layer = encoder.layers[-1]
        if bool(getattr(first_layer, "_attn_replicated", False)) != bool(
            self._runner.attn_replicated
        ):
            return False
        if (
            int(first_layer.qkv_proj.weight.data_ptr()) != self._weight_ptrs[0]
            or int(last_layer.down_proj.weight.data_ptr()) != self._weight_ptrs[-1]
        ):
            return False
        return True

    def forward(
        self,
        input_hidden: torch.Tensor,
        positions: torch.Tensor,
        offsets: torch.Tensor,
        *,
        strided_qkv: bool,
    ) -> torch.Tensor:
        if bool(self._runner.strided_qkv) != bool(strided_qkv):
            self._runner.set_strided_qkv(bool(strided_qkv))
        return self._runner.forward(input_hidden, positions, offsets)

    def warmup_gemm_buckets(
        self,
        buckets: tuple[int, ...] = (64, 128, 192, 256, 320, 384, 512),
    ) -> list[int]:
        if not hasattr(self._runner, "warmup_gemm_buckets"):
            return []
        return [
            int(val) for val in self._runner.warmup_gemm_buckets([int(item) for item in buckets])
        ]

    def reset_workspaces(self) -> None:
        self._runner.reset_workspaces()

    def stats(self) -> dict[str, Any]:
        return {
            "ext_so_path": self._ext_so_path,
            "num_layers": int(self._runner.num_layers),
            "strided_qkv": bool(self._runner.strided_qkv),
            "attn_replicated": bool(self._runner.attn_replicated),
            "workspace_capacity": int(self._runner.workspace_capacity),
            "calls_count": int(self._runner.calls_count),
            "dispatch_marker": str(self._runner.dispatch_marker),
            "fp32_partials": bool(self._fp32_partials),
            "last_call_allreduce_count": int(self._runner.last_call_allreduce_count),
            "cublaslt_enabled": bool(getattr(self._runner, "cublaslt_enabled", False)),
            "gemm_m_bucket": int(getattr(self._runner, "gemm_m_bucket", 0)),
            "cublaslt_hits": int(getattr(self._runner, "cublaslt_hits", 0)),
            "cublaslt_fallbacks": int(getattr(self._runner, "cublaslt_fallbacks", 0)),
            "cublaslt_cached_algos": int(getattr(self._runner, "cublaslt_cached_algos", 0)),
            "pg_name": self._pg_name,
            "qk_rope_meta": dict(self._qk_meta),
            "swiglu_meta": dict(self._swiglu_meta),
        }
