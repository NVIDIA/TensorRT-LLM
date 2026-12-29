# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paged DSpark attention and Rubin FP8 projection operators."""

from collections.abc import Callable
from dataclasses import replace
from typing import Tuple

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass.base_dsl.common import DSLBaseError
from cutlass.cute.typing import Numeric, Pointer, Type

from ..._utils import env_switch, get_sm_version
from ...logger import logger
from ..attention.kernels.blackwell.dspark.attention import DSparkAttention
from ..attention.kernels.blackwell.dspark.split_kv_attention import (
    dspark_split_kv_applies,
    dspark_split_kv_attention,
)
from ..autotuner import AutoTuner, DynamicTensorSpec
from ..cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE, sm_reserve
from ..kernels.blackwell.utils import make_ptr
from ..utils import next_positive_power_of_2
from .dspark_rmsnorm_rope_custom_op import (
    _DSV4_DSPARK_BLOCK_SIZES,
    _DSV4_DSPARK_DRAFT_BLOCK_STORAGE_SIZE,
    _DSV4_DSPARK_HEAD_DIM,
    _DSV4_DSPARK_ROPE_DIM,
    _DSV4_DSPARK_WINDOW_SIZE,
    _compile_dspark_paged_backfill,
    _compile_dspark_rmsnorm_rope_draft_block,
    _compile_dspark_rmsnorm_rope_page_write,
    _get_dspark_arch_str,
    cute_dsl_dspark_rmsnorm_rope_cache_write,
    cute_dsl_dspark_rmsnorm_rope_draft_block,
)

_DSPARK_CONTEXT_WKV_MIN_M_BUCKET = 128


def _map_dspark_context_wkv_m_profile(m: int) -> int:
    """Bucket CTX seed and batched backfill rows without changing kernel shapes."""
    return max(_DSPARK_CONTEXT_WKV_MIN_M_BUCKET, next_positive_power_of_2(m))


def _gen_dspark_context_wkv_m_profiles(max_m: int) -> Tuple[int, ...]:
    max_bucket = _map_dspark_context_wkv_m_profile(max_m)
    buckets = []
    bucket = _DSPARK_CONTEXT_WKV_MIN_M_BUCKET
    while bucket <= max_bucket:
        buckets.append(bucket)
        bucket *= 2
    return tuple(buckets)


# Attention-only limits; the shared DSpark shape contract (head and RoPE dims, window,
# draft block sizes and storage) comes from dspark_rmsnorm_rope_custom_op.
_DSV4_DSPARK_SUPPORTED_NUM_HEADS = (8, 16, 32, 64, 128)
_DSV4_DSPARK_PAGE_SIZES = (16, 32, 64, 128, 256)


_K64_SHAPE = (1, 64, 128, "sm_103")
_dspark_k64_cache: dict[tuple[int, bool], Callable[..., None] | None] = {}
_dspark_attention_kernel_cache: dict[tuple[int, int, int, str, bool], Callable[..., None]] = {}


def _fold_draft_for_arch(arch_str: str) -> bool:
    """One softmax pass over the window and draft keys on SM107; two passes elsewhere."""
    return arch_str == "sm_107"


def _attention_pdl(pdl: bool, arch_str: str) -> bool:
    """Whether the attention launch is a programmatic dependent (SM100/103/107); only its setup runs before the wait.
    `TRTLLM_ENABLE_PDL` as read once at import, not per launch."""
    from ..kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    return pdl and arch_str in ("sm_100", "sm_103", "sm_107") and TRTLLM_ENABLE_PDL


def _get_dspark_h8_op(
    device: torch.device, heads: int, batch: int
) -> Callable[..., torch.Tensor | None] | None:
    if heads != 8 or not (0 < batch <= 4 or batch >= 8):
        return None
    native = getattr(torch.ops.trtllm, "try_dspark_attention_h8_sm103", None)
    if native is None or torch.cuda.get_device_capability(device) != (10, 3):
        return None
    if env_switch("TRTLLM_ENABLE_DSPARK_SM103_H8") is False:
        return None
    return native


def _make_compile_gmem_pointer(dtype: Type[Numeric], assumed_align: int) -> Pointer:
    """Create a compile-only pointer specimen without allocating device memory."""
    return make_ptr(
        dtype,
        0,
        cute.AddressSpace.gmem,
        assumed_align=assumed_align,
    )


def _compile_dspark_attention(
    block_size: int,
    arch_str: str,
    page_size: int,
    num_heads: int,
    use_pdl: bool = False,
    fold_draft: bool = False,
    *,
    k64_ctas: int = 0,
) -> Callable[..., None]:
    """Compile the pointer host wrapper without runtime tensor specimens."""
    head_dim = _DSV4_DSPARK_HEAD_DIM
    batch = cute.sym_int()
    output_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (batch, block_size, num_heads, head_dim),
        stride_order=(3, 2, 1, 0),
        assumed_align=16,
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    # Real tensor specimens used to make PyTorch's primary CUDA context current
    # implicitly. Fake-only compilation must do so before querying occupancy;
    # the returned stream is not part of the compiled TVM-FFI launch ABI.
    torch.cuda.current_stream()
    if k64_ctas:
        assert (block_size, num_heads, page_size, arch_str) == _K64_SHAPE
        from ..attention.kernels.blackwell.dspark.attention_sm103_k64 import DSparkAttentionSM103K64

        wrapper = DSparkAttentionSM103K64(use_pdl, k64_ctas)
    else:
        hardware_info = cutlass_utils.HardwareInfo()
        max_active_clusters = hardware_info.get_max_active_clusters(2)
        kernel = DSparkAttention(
            cutlass.Float32,
            (128, 128),
            (128, 256),
            max_active_clusters,
            _DSV4_DSPARK_DRAFT_BLOCK_STORAGE_SIZE,
            _DSV4_DSPARK_WINDOW_SIZE,
            0.0,
            seq_len_q=block_size,
            mma_qk_tiler_k=128,
            inverse_rope_dim=_DSV4_DSPARK_ROPE_DIM,
            arch_str=arch_str,
            history_page_size=page_size,
            num_heads=num_heads,
            use_pdl=use_pdl,
            fold_draft=fold_draft,
        )
        wrapper = kernel.wrapper
    # Scalars and typed, aligned compile-only pointers define the runtime ABI.
    # ``output_fake`` keeps one tensor argument for TVM-FFI environment-stream
    # detection without tying compilation to a real worker buffer.
    compiled = cute.compile(
        wrapper,
        1,
        1,
        page_size * head_dim,
        1,
        1,
        _make_compile_gmem_pointer(cutlass.BFloat16, 16),
        _make_compile_gmem_pointer(cutlass.BFloat16, 16),
        _make_compile_gmem_pointer(cutlass.BFloat16, 16),
        _make_compile_gmem_pointer(cutlass.Int32, 4),
        _make_compile_gmem_pointer(cutlass.Int64, 8),
        _make_compile_gmem_pointer(cutlass.Int64, 8),
        _make_compile_gmem_pointer(cutlass.Int64, 8),
        _make_compile_gmem_pointer(cutlass.Float32, 4),
        _make_compile_gmem_pointer(cutlass.Float32, 4),
        output_fake,
        cutlass.Float32(1.0),
        stream_fake,
        options="--opt-level 2 --enable-tvm-ffi",
    )
    logger.info(
        f"DSpark Attention enabled: k64_ctas={k64_ctas}, "
        f"block={block_size}, heads={num_heads}, head_dim={head_dim}, pdl={use_pdl}"
    )
    return compiled


@torch.library.custom_op(
    "trtllm::fused_dsv4_dspark_attention", mutates_args=(), device_types="cuda"
)
def fused_dsv4_dspark_attention(
    q: torch.Tensor,
    draft_block: torch.Tensor,
    kv_pages: torch.Tensor,
    block_tables: torch.Tensor,
    positions: torch.Tensor,
    valid_lengths: torch.Tensor,
    capacities: torch.Tensor,
    attn_sink: torch.Tensor,
    inverse_rope_freqs: torch.Tensor,
    softmax_scale: float,
    pdl: bool = False,
    early_release: bool = False,
) -> torch.Tensor:
    """Attend to a 128-token context window and fuse the inverse-RoPE epilogue.

    PDL takes effect on SM100 and SM103 when enabled. ``early_release`` (SM103 native kernel with PDL): the launch
    releases its dependents right after its own dependency wait, so the next launch must wait before reading the
    output. On SM107 a few heads of a small batch (at most
    ``split_kv_attention.MAX_CLUSTERS`` clusters of (request, token, 8 heads)) take the split-KV kernel: one 8-CTA
    cluster per (request, token, 8 heads), each CTA a slice of the keys; only the order of the softmax sums differs.

    Every page intersecting the live context interval
    ``[max(0, position - valid_length), min(position, capacity))`` must be mapped.
    ``BAD_PAGE_INDEX`` is allowed outside that interval.
    """
    batch, block, heads, dim = q.shape
    if block not in _DSV4_DSPARK_BLOCK_SIZES:
        raise ValueError(
            f"DSpark block size must be one of {_DSV4_DSPARK_BLOCK_SIZES}, got {block}"
        )
    if heads not in _DSV4_DSPARK_SUPPORTED_NUM_HEADS:
        raise ValueError(
            f"DSpark num_heads must be one of {_DSV4_DSPARK_SUPPORTED_NUM_HEADS}, got {heads}"
        )
    if dim != _DSV4_DSPARK_HEAD_DIM:
        raise ValueError(f"DSpark head_dim must be {_DSV4_DSPARK_HEAD_DIM}, got {dim}")
    if kv_pages.ndim != 3 or kv_pages.shape[2] != dim:
        raise ValueError(
            f"DSpark pages must have shape [pages, page_size, {dim}], got {tuple(kv_pages.shape)}"
        )
    page_size = kv_pages.shape[1]
    if page_size not in _DSV4_DSPARK_PAGE_SIZES:
        raise ValueError(
            f"DSpark page size must be one of {_DSV4_DSPARK_PAGE_SIZES}, got {page_size}"
        )
    for name, value in (("Q", q), ("draft KV", draft_block), ("pages", kv_pages)):
        if value.dtype != torch.bfloat16:
            raise ValueError(f"DSpark {name} must use BF16, got {value.dtype}")
    expected_draft_shape = (batch, _DSV4_DSPARK_DRAFT_BLOCK_STORAGE_SIZE, dim)
    if draft_block.shape != expected_draft_shape:
        raise ValueError(
            f"DSpark draft KV must have shape {expected_draft_shape}, got {tuple(draft_block.shape)}"
        )
    if block_tables.dtype != torch.int32 or block_tables.stride(1) != 1:
        raise ValueError(
            "DSpark page tables must have contiguous INT32 rows, got "
            f"{block_tables.dtype} with strides {block_tables.stride()}"
        )
    if block_tables.shape[0] != batch:
        raise ValueError(f"DSpark page tables must have {batch} rows, got {block_tables.shape[0]}")
    for name, value in (
        ("positions", positions),
        ("valid lengths", valid_lengths),
        ("capacities", capacities),
    ):
        if value.dtype != torch.int64 or value.shape != (batch,) or not value.is_contiguous():
            raise ValueError(
                f"DSpark {name} must be a contiguous INT64 [{batch}] vector, got "
                f"{value.dtype} {tuple(value.shape)} with strides {value.stride()}"
            )
    if attn_sink.dtype != torch.float32 or attn_sink.shape != (heads,):
        raise ValueError(
            f"DSpark attention sink must be FP32 [{heads}], got "
            f"{attn_sink.dtype} {tuple(attn_sink.shape)}"
        )
    expected_freqs_shape = (batch, block, _DSV4_DSPARK_ROPE_DIM // 2, 2)
    if (
        inverse_rope_freqs.dtype != torch.float32
        or inverse_rope_freqs.shape != expected_freqs_shape
    ):
        raise ValueError(
            f"DSpark inverse RoPE frequencies must be FP32 {list(expected_freqs_shape)}, got "
            f"{inverse_rope_freqs.dtype} {tuple(inverse_rope_freqs.shape)}"
        )
    if (
        kv_pages.stride(0) <= 0
        or kv_pages.stride(0) % 8
        or kv_pages.stride(1) != dim
        or kv_pages.stride(2) != 1
    ):
        raise ValueError(
            "DSpark pages require contiguous tokens and a positive 16-byte-aligned page "
            f"stride, got strides {kv_pages.stride()}"
        )
    for value in (q, draft_block, attn_sink, inverse_rope_freqs):
        if not value.is_contiguous():
            raise ValueError("DSpark query, draft, sink and frequencies must be contiguous")
    if not all(
        value.is_cuda and value.device == q.device
        for value in (
            q,
            draft_block,
            kv_pages,
            block_tables,
            positions,
            valid_lengths,
            capacities,
            attn_sink,
            inverse_rope_freqs,
        )
    ):
        raise ValueError("All DSpark attention inputs must be on the same CUDA device")
    q_ptr, draft_ptr, pages_ptr = q.data_ptr(), draft_block.data_ptr(), kv_pages.data_ptr()
    if any(ptr % 16 for ptr in (q_ptr, draft_ptr, pages_ptr)):
        raise ValueError("DSpark query, draft and pages must have 16-byte-aligned base addresses")
    if dspark_split_kv_applies(batch, block, heads, q.device):
        return dspark_split_kv_attention(
            q,
            draft_block,
            kv_pages,
            block_tables,
            positions,
            valid_lengths,
            capacities,
            attn_sink,
            inverse_rope_freqs,
            softmax_scale,
            use_pdl=_attention_pdl(pdl, "sm_107"),
        )
    native = _get_dspark_h8_op(q.device, heads, batch)
    if native is not None:
        release = early_release and _attention_pdl(pdl, "sm_103")
        result = native(
            q,
            draft_block,
            kv_pages,
            block_tables,
            positions,
            valid_lengths,
            capacities,
            attn_sink,
            inverse_rope_freqs,
            softmax_scale,
            _attention_pdl(pdl, "sm_103"),
            # passed only when set, so libraries without the flag keep the default call
            *((True,) if release else ()),
        )
        if result is not None:
            if release and torch.cuda.is_current_stream_capturing():
                logger.info_once(
                    f"SM103 captured the DSpark draft attention ({batch * block} rows) releasing its dependents "
                    "at its dependency wait",
                    key=f"dspark_h8_early_release_{batch * block}",
                )
            return result
    arch_str = _get_dspark_arch_str()
    if arch_str is None:
        raise RuntimeError("Embedded DSpark attention requires SM100, SM103, or SM107")
    # The ordinary kernel uses two CTAs per request. Switch past one wave.
    if (block, heads, page_size, arch_str) == _K64_SHAPE and batch > (
        ctas := _k64_grid_size(q.device)
    ) // 2:
        compiled = _get_dspark_k64_kernel(ctas=ctas, pdl=pdl)
    else:
        compiled = _get_dspark_attention_kernel(block, heads, page_size, arch_str, pdl=pdl)
    output = torch.empty_like(q)
    compiled(
        batch,
        kv_pages.shape[0],
        kv_pages.stride(0),
        block_tables.shape[1],
        block_tables.stride(0),
        q_ptr,
        pages_ptr,
        draft_ptr,
        block_tables.data_ptr(),
        positions.data_ptr(),
        valid_lengths.data_ptr(),
        capacities.data_ptr(),
        attn_sink.data_ptr(),
        inverse_rope_freqs.data_ptr(),
        output,
        softmax_scale,
    )
    return output


@torch.library.register_fake("trtllm::fused_dsv4_dspark_attention")
def _(
    q: torch.Tensor,
    draft_block: torch.Tensor,
    kv_pages: torch.Tensor,
    block_tables: torch.Tensor,
    positions: torch.Tensor,
    valid_lengths: torch.Tensor,
    capacities: torch.Tensor,
    attn_sink: torch.Tensor,
    inverse_rope_freqs: torch.Tensor,
    softmax_scale: float,
    pdl: bool = False,
    early_release: bool = False,
) -> torch.Tensor:
    return torch.empty_like(q)


if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
    from .cute_dsl_custom_ops import CuteDSLMXFP8RubinLinear, _get_mxfp8_gemm_alpha

    _DSPARK_CONTEXT_WKV_TUNING_CONFIG = replace(
        CuteDSLMXFP8RubinLinear.tuning_config,
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                0,
                0,
                _gen_dspark_context_wkv_m_profiles,
                _map_dspark_context_wkv_m_profile,
            ),
        ),
    )

    @torch.library.custom_op(
        "trtllm::cute_dsl_dspark_context_wkv_gemm_rubin",
        mutates_args=(),
        device_types="cuda",
    )
    def cute_dsl_dspark_context_wkv_gemm_rubin(
        input: torch.Tensor,
        weight: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        """Run stacked DSpark CTX WKV with operator-owned M buckets."""
        if output_dtype != torch.bfloat16:
            raise ValueError(
                f"DSpark context WKV GEMM only supports bfloat16 output, got {output_dtype}"
            )
        if (sm_version := get_sm_version()) != 107:
            raise ValueError(f"DSpark context WKV GEMM requires SM107, got SM{sm_version}.")
        alpha = _get_mxfp8_gemm_alpha(input.device)
        runner = CuteDSLMXFP8RubinLinear(output_dtype=output_dtype, use_tvm_ffi=use_tvm_ffi)
        inputs = [input, weight, input_scale, weight_scale, alpha]
        _, best_tactic = AutoTuner.get().choose_one(
            "trtllm::cute_dsl_dspark_context_wkv_gemm_rubin",
            [runner],
            _DSPARK_CONTEXT_WKV_TUNING_CONFIG,
            inputs,
        )
        return runner(inputs, tactic=best_tactic)

    @torch.library.register_fake("trtllm::cute_dsl_dspark_context_wkv_gemm_rubin")
    def _(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        input_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output_dtype: torch.dtype = torch.bfloat16,
        use_tvm_ffi: bool = True,
    ) -> torch.Tensor:
        shape = list(mat_a.shape)
        shape[-1] = mat_b.shape[-2]
        return mat_a.new_empty(shape, dtype=torch.bfloat16)


def _log_unsupported(reason: str, key: str) -> bool:
    logger.debug_once(
        f"Falling back from fused DSV4 DSpark attention: {reason}",
        key=("fused_dsv4_dspark_attention_unsupported", key),
    )
    return False


def is_dsv4_dspark_attention_config_supported(
    block_size: int,
    num_heads: int,
    head_dim: int,
    window_size: int,
) -> bool:
    """Return whether static model geometry matches the DSV4 specialization."""
    return (
        block_size in _DSV4_DSPARK_BLOCK_SIZES
        and num_heads in _DSV4_DSPARK_SUPPORTED_NUM_HEADS
        and head_dim == _DSV4_DSPARK_HEAD_DIM
        and window_size == _DSV4_DSPARK_WINDOW_SIZE
    )


def is_fused_dsv4_dspark_attention_supported(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    valid_len: torch.Tensor,
    attn_sink: torch.Tensor,
    inverse_rope_freqs: torch.Tensor,
    *,
    block_tables: torch.Tensor | None = None,
    window_size: int = _DSV4_DSPARK_WINDOW_SIZE,
) -> bool:
    """Return whether tensors can use the fused DSV4 DSpark attention kernel."""
    if _get_dspark_arch_str() is None:
        return _log_unsupported(
            f"SM {get_sm_version()} is not SM100, SM103, or SM107", "sm_version"
        )
    if not all(t.is_cuda for t in (q, kv_cache, valid_len, attn_sink, inverse_rope_freqs)):
        return _log_unsupported("all inputs must be CUDA tensors", "device")
    if q.dtype != torch.bfloat16:
        return _log_unsupported(f"q dtype must be BF16, got {q.dtype}", "q_dtype")
    if kv_cache.dtype != q.dtype:
        return _log_unsupported(
            f"kv_cache dtype must match q, got {kv_cache.dtype}", "kv_cache_dtype"
        )
    if valid_len.dtype != torch.int64:
        return _log_unsupported(
            f"valid_len must use INT64, got {valid_len.dtype}", "valid_len_dtype"
        )
    if attn_sink.dtype != torch.float32 or inverse_rope_freqs.dtype != torch.float32:
        return _log_unsupported(
            "attn_sink and inverse_rope_freqs must be FP32; "
            f"got {attn_sink.dtype} and {inverse_rope_freqs.dtype}",
            "aux_dtype",
        )
    if q.ndim != 4 or kv_cache.ndim != 3:
        return _log_unsupported(
            f"expected q/kv_cache ranks 4/3, got {q.ndim}/{kv_cache.ndim}", "tensor_ranks"
        )
    if window_size != _DSV4_DSPARK_WINDOW_SIZE:
        return _log_unsupported(f"attention window must be 128, got {window_size}", "window_size")
    if q.shape[0] == 0:
        return _log_unsupported("batch must be nonempty", "batch_size")
    if q.shape[1] not in _DSV4_DSPARK_BLOCK_SIZES:
        return _log_unsupported(f"draft block size must be 1 to 8, got {q.shape[1]}", "block_size")
    if q.shape[2] not in _DSV4_DSPARK_SUPPORTED_NUM_HEADS or q.shape[3] != _DSV4_DSPARK_HEAD_DIM:
        return _log_unsupported(
            f"q must have {_DSV4_DSPARK_SUPPORTED_NUM_HEADS} heads and head_dim 512; "
            f"got {q.shape[2]} heads and head_dim {q.shape[3]}",
            "q_shape",
        )
    page_sizes = (
        _DSV4_DSPARK_PAGE_SIZES if block_tables is not None else (_DSV4_DSPARK_WINDOW_SIZE,)
    )
    if kv_cache.shape[1] not in page_sizes or kv_cache.shape[2] != _DSV4_DSPARK_HEAD_DIM:
        return _log_unsupported(
            f"kv_cache must have page size in {page_sizes} and width 512, "
            f"got {tuple(kv_cache.shape[1:])}",
            "kv_cache_shape",
        )
    if (
        kv_cache.stride(0) <= 0
        or kv_cache.stride(0) % 8 != 0
        or kv_cache.stride(1) != _DSV4_DSPARK_HEAD_DIM
        or kv_cache.stride(2) != 1
    ):
        return _log_unsupported(
            "kv_cache strides must have a positive 16-byte-aligned page stride "
            f"and trailing strides (512, 1), got {kv_cache.stride()}",
            "kv_cache_layout",
        )
    if any(value.storage_offset() % 8 for value in (q, kv_cache)):
        return _log_unsupported("q and kv_cache must be 16-byte aligned", "kv_base_alignment")
    if valid_len.shape != (q.shape[0],):
        return _log_unsupported(
            f"valid_len shape must be {(q.shape[0],)}, got {tuple(valid_len.shape)}",
            "valid_len_shape",
        )
    if attn_sink.shape != (q.shape[2],):
        return _log_unsupported(
            f"attn_sink shape must be {(q.shape[2],)}, got {tuple(attn_sink.shape)}",
            "attn_sink_shape",
        )
    expected_freqs_shape = (q.shape[0], q.shape[1], _DSV4_DSPARK_ROPE_DIM // 2, 2)
    if inverse_rope_freqs.shape != expected_freqs_shape:
        return _log_unsupported(
            f"inverse_rope_freqs shape must be {expected_freqs_shape}, "
            f"got {tuple(inverse_rope_freqs.shape)}",
            "inverse_rope_freqs_shape",
        )
    for name, tensor in (
        ("q", q),
        ("valid_len", valid_len),
        ("attn_sink", attn_sink),
        ("inverse_rope_freqs", inverse_rope_freqs),
    ):
        if not tensor.is_contiguous():
            return _log_unsupported(f"{name} must be contiguous", f"{name}_layout")
    if block_tables is not None and not (
        block_tables.ndim == 2
        and block_tables.shape[0] == q.shape[0]
        and block_tables.dtype == torch.int32
        and block_tables.stride(1) == 1
        and all(
            t.device == q.device
            for t in (block_tables, kv_cache, valid_len, attn_sink, inverse_rope_freqs)
        )
    ):
        return _log_unsupported("invalid page-table layout or device", "paged_layout")
    return True


def _k64_grid_size(device: torch.device) -> int:
    """Assign one persistent CTA to each available SM."""
    return max(1, torch.cuda.get_device_properties(device).multi_processor_count - sm_reserve())


def _get_dspark_k64_kernel(*, ctas: int, pdl: bool = False) -> Callable[..., None]:
    block, heads, page, arch = _K64_SHAPE
    use_pdl = _attention_pdl(pdl, arch)
    key = (ctas, use_pdl)
    # Cache failed specializations per PDL mode. A cold graph capture must
    # leave the entry absent so the next eager call can still compile it.
    if key not in _dspark_k64_cache and not torch.cuda.is_current_stream_capturing():
        try:
            compiled = _compile_dspark_attention(block, arch, page, heads, use_pdl, k64_ctas=ctas)
        except (DSLBaseError, OSError, RuntimeError, ValueError) as error:
            logger.warning(
                f"DSpark K64 compilation failed (PDL={use_pdl}), using ordinary attention: {error}"
            )
            compiled = None
        _dspark_k64_cache[key] = compiled
    compiled = _dspark_k64_cache.get(key)
    if compiled is None:
        return _get_dspark_attention_kernel(*_K64_SHAPE, pdl=use_pdl)
    return compiled


def _get_dspark_attention_kernel(
    block: int, heads: int, page_size: int, arch_str: str, *, pdl: bool = False
) -> Callable[..., None]:
    use_pdl = _attention_pdl(pdl, arch_str)
    fold_draft = _fold_draft_for_arch(arch_str)
    cache_key = (block, heads, page_size, arch_str, use_pdl, fold_draft)
    compiled = _dspark_attention_kernel_cache.get(cache_key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DSpark paged attention must run eagerly before graph capture")
        compiled = _compile_dspark_attention(block, arch_str, page_size, heads, use_pdl, fold_draft)
        _dspark_attention_kernel_cache[cache_key] = compiled
    return compiled


def warmup_paged_dspark(
    device: torch.device,
    page_size: int,
    stages: int,
    eps: float,
    block_size: int,
    heads: set[int],
    *,
    tp_heads: set[int] | None = None,
) -> None:
    """Compile the paged operators needed by this worker before graph capture."""
    if page_size not in _DSV4_DSPARK_PAGE_SIZES:
        return
    with torch.cuda.device(device):
        arch = _get_dspark_arch_str()
        if arch is None:
            return
        try:
            if page_size in (128, 256):
                _compile_dspark_paged_backfill(stages, page_size, eps, device.index)
            supported_heads = heads.intersection(_DSV4_DSPARK_SUPPORTED_NUM_HEADS)
            if supported_heads and block_size in _DSV4_DSPARK_BLOCK_SIZES:
                _compile_dspark_rmsnorm_rope_page_write(page_size, eps, device.index)
                _compile_dspark_rmsnorm_rope_draft_block(block_size, eps)
                for num_heads in sorted(supported_heads):
                    _get_dspark_attention_kernel(block_size, num_heads, page_size, arch)
                for num_heads in sorted(supported_heads.intersection(tp_heads or ())):
                    _get_dspark_attention_kernel(block_size, num_heads, page_size, arch, pdl=True)
                # Capture can use the matching ordinary kernel if K64 compilation fails.
                if (block_size, 64, page_size, arch) == _K64_SHAPE and 64 in supported_heads:
                    _get_dspark_k64_kernel(ctas=_k64_grid_size(device))
                    if tp_heads and 64 in tp_heads:
                        _get_dspark_k64_kernel(ctas=_k64_grid_size(device), pdl=True)
        except RuntimeError as e:
            logger.warning(
                "DSpark paged CuTe DSL prewarm failed. The operators will self-JIT on "
                f"first eager use. {type(e).__name__}: {e}"
            )


def warmup_fused_dsv4_dspark_attention(block_size: int, eps: float, num_heads: int) -> None:
    """Prewarm fused attention. Failed K64 specializations reuse ordinary attention."""
    if not torch.cuda.is_available():
        return
    arch = _get_dspark_arch_str()
    if (
        block_size not in _DSV4_DSPARK_BLOCK_SIZES
        or num_heads not in _DSV4_DSPARK_SUPPORTED_NUM_HEADS
    ):
        return

    batch = 1
    device = torch.device("cuda")
    native = _get_dspark_h8_op(device, num_heads, batch)
    if arch is None and native is None:
        return
    try:
        with torch.inference_mode():
            q = torch.zeros(
                (batch, block_size, num_heads, _DSV4_DSPARK_HEAD_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            main_x = torch.zeros(
                (batch, 1, _DSV4_DSPARK_HEAD_DIM), dtype=torch.bfloat16, device=device
            )
            block_x = torch.zeros(
                (batch, block_size, _DSV4_DSPARK_HEAD_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            weight = torch.ones((_DSV4_DSPARK_HEAD_DIM,), dtype=torch.bfloat16, device=device)
            main_freqs = torch.zeros(
                (batch, _DSV4_DSPARK_ROPE_DIM // 2, 2),
                dtype=torch.float32,
                device=device,
            )
            block_freqs = torch.zeros(
                (batch * block_size, _DSV4_DSPARK_ROPE_DIM // 2, 2),
                dtype=torch.float32,
                device=device,
            )
            kv_cache = torch.zeros(
                (batch, _DSV4_DSPARK_WINDOW_SIZE, _DSV4_DSPARK_HEAD_DIM),
                dtype=torch.bfloat16,
                device=device,
            )
            slots = torch.zeros((batch,), dtype=torch.int64, device=device)
            start_pos = torch.zeros((batch,), dtype=torch.int64, device=device)
            slots_i32, cache_seqs = cute_dsl_dspark_rmsnorm_rope_cache_write(
                main_x,
                weight,
                main_freqs,
                kv_cache,
                slots,
                start_pos,
                eps,
            )
            draft_block = cute_dsl_dspark_rmsnorm_rope_draft_block(
                block_x,
                weight,
                block_freqs,
                eps,
            )
            args = (
                q,
                draft_block,
                kv_cache,
                slots_i32[:, None],
                cache_seqs.to(torch.int64),
                torch.zeros((batch,), dtype=torch.int64, device=device),
                torch.full((batch,), _DSV4_DSPARK_WINDOW_SIZE, dtype=torch.int64, device=device),
                torch.zeros((num_heads,), dtype=torch.float32, device=device),
                block_freqs.view(
                    batch,
                    block_size,
                    _DSV4_DSPARK_ROPE_DIM // 2,
                    2,
                ),
                1.0,
            )
            if native is None:
                fused_dsv4_dspark_attention(*args)
                # The one-request warmup only exercises the ordinary kernel.
                if (block_size, num_heads, _DSV4_DSPARK_WINDOW_SIZE, arch) == _K64_SHAPE:
                    _get_dspark_k64_kernel(ctas=_k64_grid_size(device))
                torch.cuda.synchronize(device)
            elif arch is not None:
                # Batch five still needs CuTe DSL during graph capture.
                _get_dspark_attention_kernel(block_size, num_heads, _DSV4_DSPARK_WINDOW_SIZE, arch)
    except RuntimeError as e:
        logger.warning(
            "DSV4 DSpark CuTe DSL attention prewarm failed; the op will "
            f"self-JIT on first use. {type(e).__name__}: {e}"
        )
        return
    if native is not None:
        # A native CUDA fault must surface to the worker even during warmup.
        with torch.inference_mode():
            native(*args, False)
        torch.cuda.synchronize(device)
