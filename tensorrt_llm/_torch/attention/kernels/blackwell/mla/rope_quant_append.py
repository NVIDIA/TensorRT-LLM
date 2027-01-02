# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply MLA generation RoPE, quantize Q and append latent KV at unit scale.

Adjacent BF16 pairs rotate in FP32 and round back to BF16 before E4M3
conversion. Token j of each request writes to position kv_len - n + j.
The Q absorption BMM can already supply the first 512 bytes of each head.
Alternatively, indexer preparation can supply the rotated bytes and KV.
"""

import math
import os
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from torch._subclasses.fake_tensor import FakeTensor

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends import TrtllmAttentionMetadata
    from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
    from tensorrt_llm._torch.attention.mla import MLA

    from .v_absorb import VAbsorbRunner

LAT = 512
ROPE = 64
D = LAT + ROPE
HEADS_PER_CTA = 4
VECS = D // 8  # 16-byte bf16 vectors per row


class DecodeOptions(NamedTuple):
    """Layer-constant choices and read-only FMHA scales, resolved before graph capture."""

    v_absorb: "type[VAbsorbRunner] | None"
    bmm_fp8_q: bool
    rope_quant: bool
    dsa_prep: bool
    pdl: bool
    bmm1_scale: torch.Tensor | None
    bmm2_scale: torch.Tensor | None

    def prewarm(self, mla: "MLA", max_tokens: int) -> int:
        """Warm only the configured weights, head count and PDL mode."""
        w = getattr(mla, "v_b_proj", None)
        if not isinstance(w, torch.Tensor) or not w.is_cuda or max_tokens < 1:
            return 0
        count = 0
        if (
            self.v_absorb is not None
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and getattr(mla, "v_b_proj_scale", None) is None
        ):
            count += self.v_absorb.prewarm(w, max_tokens, self.pdl)
        if self.rope_quant:
            before = len(RopeQuantAppendRunner.cache)
            folded = self.dsa_prep and max_tokens >= 8 and mla.num_heads_tp in (64, 128)
            _prewarm_rope(w.device, mla.num_heads_tp, self.bmm_fp8_q, folded, self.pdl)
            count += len(RopeQuantAppendRunner.cache) - before
        return count

    def for_generation(
        self,
        mla: "MLA",
        md: "TrtllmAttentionMetadata",
        q: torch.Tensor,
        latent_cache: torch.Tensor | None,
        sparse_args: "SparseBackendForwardArgs | None" = None,
    ) -> tuple[
        Callable[["MLA", torch.Tensor, torch.Tensor], bool] | None,
        "GenerationQ | None",
        "type[VAbsorbRunner] | None",
    ]:
        """Select the Q, RoPE and V paths for this batch."""
        if not is_uniform_decode(md, q):
            return None, None, None
        # A replacement writer needs the full BF16 projection, even after indexer preparation.
        if (self.bmm_fp8_q or self.rope_quant) and not _supports_decode_append(mla):
            return None, None, self.v_absorb
        folded = getattr(sparse_args, "folded_q", None) if self.dsa_prep else None
        rope = prepare_generation_q(mla, md, q, latent_cache, folded) if self.rope_quant else None
        return bmm_fp8_q if self.bmm_fp8_q else None, rope, self.v_absorb


class RopeInputs(NamedTuple):
    """Device views shared by standalone and folded MLA generation RoPE."""

    q: torch.Tensor
    latent: torch.Tensor
    cos_sin: torch.Tensor
    kv_lens: torch.Tensor
    block_table: torch.Tensor
    pool: torch.Tensor
    n: int
    tokens_per_block: int
    block_scale: int
    block_offset: int


def _supports_decode_append(mla: "MLA") -> bool:
    can_append = getattr(mla.mqa, "supports_mla_decode_append", None)
    return can_append is not None and can_append()


def resolve_decode_options(mla: "MLA") -> DecodeOptions | None:
    """Resolve layer-constant decode choices and scales outside graph capture."""
    from tensorrt_llm._torch.attention.mla import _is_cute_dsl_fp8_bmm_available
    from tensorrt_llm._torch.attention.mla_rope_hadamard import mla_rope_hadamard_enabled
    from tensorrt_llm._utils import get_sm_version

    mqa = getattr(mla, "mqa", None)
    if (
        mqa is None
        or mla.layer_idx is None
        or mla.mapping.cp_size != 1
        or mla.kv_lora_rank != LAT
        or (mla.num_hidden_layers is not None and mla.layer_idx >= mla.num_hidden_layers)
    ):
        return None
    if not torch.cuda.is_available():
        return None
    sm = get_sm_version()
    worker = torch.cuda.current_device()
    target = os.getenv("CUTE_DSL_ARCH")
    if (
        sm not in (100, 103)
        or target not in (None, f"sm_{sm}a", "sm_100f")
        or torch.cuda.get_device_capability(worker) != divmod(sm, 10)
        or os.getenv("FORCE_DETERMINISTIC") == "1"
        or os.getenv("FORCE_ATTENTION_KERNEL_DETERMINISTIC") == "1"
    ):
        return None
    indexer = getattr(mqa, "indexer", None)
    if (
        mla.apply_rotary_emb
        or mla.kv_cache_dtype == "fp8_ds_mla"
        or getattr(mqa, "has_fp4_kv_cache", False)
        or getattr(indexer, "use_fp4", False)
        or getattr(getattr(mqa, "sparse_params", None), "enable_kv_cache_offload", False)
    ):
        return None

    fp8 = getattr(mqa, "has_fp8_kv_cache", False)
    scale = getattr(mqa, "kv_scale_orig_quant", None)
    weight = getattr(mla, "k_b_proj_trans", None)
    v_weight = getattr(mla, "v_b_proj", None)
    for tensor in (weight, v_weight, scale):
        if isinstance(tensor, torch.Tensor) and (
            tensor.is_meta or (tensor.is_cuda and tensor.device.index != worker)
        ):
            return None
    if fp8 and (not isinstance(scale, torch.Tensor) or scale.numel() != 1 or scale.item() != 1.0):
        return None

    cute = _is_cute_dsl_fp8_bmm_available(sm)
    v_runner = None
    if (
        cute
        and (v_weight is None or v_weight.dtype == torch.bfloat16)
        and getattr(mla, "v_b_proj_scale", None) is None
    ):
        from .v_absorb import VAbsorbRunner

        if VAbsorbRunner.supports(mla.num_heads_tp, mla.v_head_dim):
            v_runner = VAbsorbRunner

    standard = fp8 and mqa.supports_mla_rope_mixing()
    can_append = cute and standard and _supports_decode_append(mla)
    bmm = (
        can_append
        and mla.qk_nope_head_dim == 128
        and os.getenv("TRTLLM_DISABLE_FUSED_Q_FP8_QUANT") != "1"
    )
    q_scaling = getattr(mqa, "q_scaling", None)
    rope = (
        can_append
        and mla.num_heads_tp % HEADS_PER_CTA == 0
        and mla.qk_nope_head_dim % 8 == 0
        and getattr(getattr(mqa, "rope_params", None), "duplicate_data", False)
        and bool(q_scaling)
        and not mla_rope_hadamard_enabled()
    )
    prep = standard and indexer is not None
    if not (v_runner or bmm or rope or prep):
        return None
    bmm1 = bmm2 = None
    if rope:
        # Match dsv3RopeOp's float sqrt, double division and float log2(e) product.
        root = float(np.sqrt(np.float32(mla.qk_head_dim)))
        s = np.float32(1.0 / (q_scaling * root))
        # Captured graphs keep these addresses across same-device weight updates.
        scales = getattr(mla, "_blackwell_decode_scales", None)
        if scales is None or scales.device != scale.device:
            scales = mla._blackwell_decode_scales = torch.empty(
                3, dtype=torch.float32, device=scale.device
            )
        values = [s, s * np.float32(math.log2(math.e)), 1.0]
        scales.copy_(torch.tensor(values, dtype=torch.float32, device="cpu"))
        bmm1, bmm2 = scales[:2], scales[2:]
    return DecodeOptions(
        v_runner, bmm, rope, prep, os.getenv("TRTLLM_ENABLE_PDL", "1") == "1", bmm1, bmm2
    )


def _is_cuda_tensor(x: object) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and not isinstance(x, FakeTensor)
        and x.device.index == torch.cuda.current_device()
    )


def _is_contiguous_16b(*tensors: torch.Tensor) -> bool:
    return all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in tensors)


_NON_UNIFORM_FLAGS = (
    "in_mtp_draft_loop",
    "has_mixed_precision_high_rows",
    "is_spec_dec_tree",
    "is_spec_dec_dynamic_tree",
    "is_ragged_verify",
    "sparse_offload_state",
)


def is_uniform_decode(md: "TrtllmAttentionMetadata", q: torch.Tensor) -> bool:
    """Only request-major, single-beam target generation with ordinary paged KV."""
    rows = getattr(md, "num_generations", 0) or 0
    if not (
        _is_cuda_tensor(q)
        and q.dtype == torch.bfloat16
        and getattr(md, "num_contexts", -1) == 0
        and rows > 0
        and getattr(md, "num_tokens", 0) == q.shape[0] > 0
        and q.shape[0] % rows == 0
    ):
        return False
    return (
        getattr(md, "beam_width", 0) == 1
        and getattr(md, "kv_cache_manager", None) is not None
        and not any(getattr(md, flag, False) for flag in _NON_UNIFORM_FLAGS)
    )


def _scheduler_buffers(
    mla: "MLA", md: "TrtllmAttentionMetadata"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build prefixes only for consumers that read them."""
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen import TrtllmGenFmha

    # The native op requires a Q pointer. TRTLLM-Gen derives Q width and reads KV lengths.
    libs = getattr(getattr(mla.mqa, "_fmha_manager", None), "fmha_libs", ())
    if libs and all(type(lib) is TrtllmGenFmha for lib in libs):
        return md.mla_cu_q_rows, md.mla_cu_kv_seqlens

    if torch.cuda.is_current_stream_capturing():
        from cuda.bindings import runtime

        from tensorrt_llm._utils import CUASSERT

        # Warmup and capture share metadata. A valid eager prefix does not
        # put its cumsum in the graph, so replay would reuse warmup lengths.
        stream = torch.cuda.current_stream().cuda_stream
        _, capture_id, *_ = CUASSERT(runtime.cudaStreamGetCaptureInfo(stream))
        if getattr(md, "_mla_prefix_capture_id", None) != capture_id:
            md._mla_scheduler_buffers_valid = False
            md._mla_prefix_capture_id = capture_id
    return md.mla_prepare_scheduler_buffers(mla.num_heads_tp)


def _resolve_kv_pool(
    mla: "MLA", md: "TrtllmAttentionMetadata", mqa: object, manager: object, rows: int, page: int
) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Resolve the flat FP8 pool view, per-request block table and page affine map."""
    get_params = getattr(manager, "get_primary_pool_page_index_params", None)
    if callable(get_params):
        layer = mqa.get_local_layer_idx(md)
        params = get_params(layer)
        if not (isinstance(params, tuple) and len(params) == 2 and 0 <= params[1] < params[0]):
            return None
        scale, offset = params
        md._ensure_pool_view_cached(layer)
        table = getattr(md, "_cached_block_table_gen", None)
        pool = getattr(md, "_cached_pool_view", None)
    else:
        pointers = getattr(manager, "kv_cache_pool_pointers", None)
        mapping = getattr(manager, "kv_cache_pool_mapping", None)
        offsets = getattr(md, "kv_cache_block_offsets", None)
        if not (
            isinstance(pointers, torch.Tensor)
            and isinstance(mapping, torch.Tensor)
            and isinstance(offsets, torch.Tensor)
        ):
            return None
        if pointers.ndim != 2 or mapping.ndim != 2 or offsets.ndim != 4:
            return None
        pool_id, layer_offset = mapping[mqa.get_local_layer_idx(md)].tolist()
        table = offsets[pool_id, :rows, 0, :]
        pages = manager.get_buffers(mla.layer_idx)
        base = int(pointers[pool_id, 0]) + layer_offset * page * D
        if (
            pages.shape[1:] != (1, page, 1, D)
            or not pages[0].is_contiguous()
            or pages.stride(0) % (page * D)
            or pages.data_ptr() != base
        ):
            return None
        pool_rows = (pages.shape[0] - 1) * (pages.stride(0) // D) + page
        pool = pages.as_strided((pool_rows, D), (D, 1))
        scale, offset = 1, 0

    if not (
        isinstance(pool, torch.Tensor)
        and isinstance(table, torch.Tensor)
        and table.ndim == 2
        and pool.ndim >= 2
        and pool.shape[-1] == D
        and table.shape[0] == rows
        and table.shape[1] > 0
    ):
        return None
    return pool, table, scale, offset


def resolve_rope_inputs(
    mla: "MLA", md: "TrtllmAttentionMetadata", q: torch.Tensor, latent: torch.Tensor | None
) -> RopeInputs | None:
    """Resolve page indices for an eligible uniform decode, without reading GPU values."""
    mqa, manager = mla.mqa, getattr(md, "kv_cache_manager", None)
    page = getattr(manager, "tokens_per_block", None)
    lens = getattr(md, "kv_lens_cuda_runtime", None)
    if (
        not is_uniform_decode(md, q)
        or latent is None
        or q.numel() != q.shape[0] * mla.num_heads_tp * mla.qk_head_dim
        or page not in (32, 64, 128)
        or getattr(manager, "mla_kv_cache_residual_dim", 0)
        or not isinstance(lens, torch.Tensor)
    ):
        return None
    if (
        not getattr(getattr(mqa, "rope_params", None), "duplicate_data", False)
        or getattr(manager, "num_locality_domains", 1) != 1
        or not _supports_decode_append(mla)
    ):
        return None

    rows = md.num_generations
    resolved = _resolve_kv_pool(mla, md, mqa, manager, rows, page)
    if resolved is None:
        return None
    pool, table, scale, offset = resolved
    mqa._ensure_rope_table_size(md.max_seq_len)
    cs = getattr(mqa, "rotary_cos_sin", None)
    if (
        not isinstance(cs, torch.Tensor)
        or cs.numel() < md.max_seq_len * 128
        or not _is_contiguous_16b(q, latent, pool, cs)
    ):
        return None
    return RopeInputs(
        q.view(q.shape[0], mla.num_heads_tp, mla.qk_head_dim),
        latent,
        cs.view(-1, 128),
        lens[:rows],
        table,
        pool.view(-1, D),
        q.shape[0] // rows,
        page,
        scale,
        offset,
    )


def bmm_fp8_q(mla: "MLA", q: torch.Tensor, quant_q: torch.Tensor) -> bool:
    """Write the absorbed Q prefix directly into a unit-scale E4M3 buffer."""
    w = getattr(mla, "k_b_proj_trans", None)
    if isinstance(w, torch.Tensor) and w.dtype == torch.float8_e4m3fn:
        w = getattr(mla, "k_b_proj_trans_dequant", None)
    if (
        not isinstance(w, torch.Tensor)
        or w.dtype != torch.bfloat16
        or not _is_cuda_tensor(q)
        or q.dtype != torch.bfloat16
        or not _is_contiguous_16b(q, w, quant_q)
    ):
        return False
    a = q.view(-1, mla.num_heads_tp, mla.qk_head_dim)[..., :128].transpose(0, 1)
    out = quant_q.view(torch.float8_e4m3fn)[..., :512].transpose(0, 1)
    torch.ops.trtllm.cute_dsl_bf16_bmm_fp8out_blackwell(
        a, w, out, use_m64_fallback=q.shape[0] <= 64
    )
    return True


class GenerationQ(NamedTuple):
    """FP8 generation buffer and inputs for the remaining RoPE and cache work."""

    inputs: RopeInputs
    quant_q: torch.Tensor
    cu_seqlens: tuple[torch.Tensor, torch.Tensor]
    rope_done: bool

    def run(
        self,
        fused_q: torch.Tensor | None,
        q_pe: torch.Tensor,
        *,
        pdl: bool,
        scheduler_counter: torch.Tensor | None = None,
    ) -> None:
        x = self.inputs
        RopeQuantAppendRunner.run(
            fused_q,
            q_pe,
            x.latent,
            x.cos_sin,
            x.kv_lens,
            x.block_table,
            self.quant_q,
            x.pool,
            x.n,
            x.tokens_per_block,
            x.block_scale,
            x.block_offset,
            rope_done=self.rope_done,
            pdl=pdl,
            scheduler_counter=scheduler_counter,
        )


def prepare_generation_q(
    mla: "MLA",
    md: "TrtllmAttentionMetadata",
    q: torch.Tensor,
    latent_cache: torch.Tensor | None,
    folded: tuple[torch.Tensor, RopeInputs] | None = None,
) -> GenerationQ | None:
    """Use the rotated suffix from this call's indexer, if available."""
    if not callable(getattr(md, "mla_prepare_scheduler_buffers", None)):
        return None
    rope_done = folded is not None
    if folded is not None:
        quant_q, inputs = folded
    else:
        inputs = resolve_rope_inputs(mla, md, q, latent_cache)
        if inputs is None:
            return None
        quant_q = q.new_empty((q.shape[0], mla.num_heads_tp, D), dtype=torch.uint8)
    return GenerationQ(inputs, quant_q, _scheduler_buffers(mla, md), rope_done)


@cache
def _rope_kernel() -> type:
    """Defer CuTe imports and JIT decorators until the first kernel compilation."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import dsl_user_op

    from .v_absorb import _asm

    @dsl_user_op
    def clear_counter(addr, *, loc=None, ip=None) -> None:
        _asm(None, [cutlass.Int64(addr)], "st.global.u32 [$0], 0;", "l", loc, ip)

    @dsl_user_op
    def bf16_lo(word, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(Float32.mlir_type, [Int32(word)], "shl.b32 $0, $1, 16;", "=f,r", loc, ip)
        )

    @dsl_user_op
    def bf16_hi(word, *, loc=None, ip=None) -> Float32:
        return Float32(
            _asm(Float32.mlir_type, [Int32(word)], "and.b32 $0, $1, 0xffff0000;", "=f,r", loc, ip)
        )

    @dsl_user_op
    def ld_global_s32(addr, *, loc=None, ip=None) -> cutlass.Int32:
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.global.nc.s32 $0, [$1];",
                "=r, l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def ld_global_v4(addr, *, loc=None, ip=None) -> list[cutlass.Int32]:
        """Four 32-bit words at global ``addr`` (16-byte aligned)."""
        res = llvm.inline_asm(
            llvm.StructType.get_literal([cutlass.Int32.mlir_type] * 4),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
            "=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return [
            cutlass.Int32(llvm.extractvalue(cutlass.Int32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(4)
        ]

    @dsl_user_op
    def cvt_e4m3x4(a, b, c, d, *, loc=None, ip=None) -> cutlass.Int32:
        """Four fp32 values as four packed e4m3 bytes (``a`` in the lowest byte), saturating."""
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
                "{ .reg .b16 lo, hi;\n"
                "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
                "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
                "mov.b32 $0, {lo, hi}; }",
                "=r, f, f, f, f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_global_v2(addr, w0, w1, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)]
            + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (w0, w1)],
            "st.global.v2.b32 [$0], {$1, $2};",
            "l,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_global_f32x2(addr, *, loc=None, ip=None) -> list[cutlass.Float32]:
        res = llvm.inline_asm(
            llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 2),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.v2.f32 {$0, $1}, [$2];",
            "=f,=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return [
            cutlass.Float32(llvm.extractvalue(cutlass.Float32.mlir_type, res, [i], loc=loc, ip=ip))
            for i in range(2)
        ]

    @dsl_user_op
    def rope_pair_bf16(x, y, c, s, *, loc=None, ip=None) -> cutlass.Int32:
        """``bf16x2(c x - s y, c y + s x)`` as one word (first value low), rounded as nvcc compiles
        ``rotary_embedding_transform``: ``fma(c, x, -rn(s y))`` and ``fma(s, x, rn(c y))``."""
        return cutlass.Int32(
            llvm.inline_asm(
                cutlass.Int32.mlir_type,
                [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (x, y, c, s)],
                "{ .reg .f32 a, b, t; mul.rn.f32 t, $4, $2; neg.f32 t, t; fma.rn.f32 a, $3, $1, t; "
                "mul.rn.f32 t, $3, $2; fma.rn.f32 b, $4, $1, t; cvt.rn.bf16x2.f32 $0, b, a; }",
                "=r,f,f,f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    class RopeQuantAppend:
        """Each CTA handles four Q heads or the token’s latent KV row."""

        def __init__(
            self, num_heads: int, tokens_per_block: int, direct: bool, rope_done: bool, pdl: bool
        ) -> None:
            assert num_heads % HEADS_PER_CTA == 0
            self.h = num_heads
            self.tpb = tokens_per_block
            self.direct = direct
            self.rope_done = rope_done
            self.pdl = pdl
            self.threads = HEADS_PER_CTA * VECS

        @cute.jit
        def __call__(
            self,
            fused_q: cute.Tensor
            | None,  # [T * H, 576] bf16 (the first 512 columns hold q_nope absorbed)
            q_pe: cute.Tensor,  # [T, H, 64] bf16, any token / head stride
            latent: cute.Tensor,  # [T, 576] bf16
            cos_sin: cute.Tensor,  # [positions, 128] fp32: (cos, sin) of pair p at 2 p
            kv_lens: cute.Tensor,  # [B] int32, keys of each request including this step's
            block_table: cute.Tensor,  # [B, max_blocks] int32
            quant_q: cute.Tensor,  # [T * H, 576] fp8 (as uint8)
            pool: cute.Tensor,  # [rows, 576] fp8 (as uint8): the layer's pool view
            scheduler_counter: cute.Tensor | None,
            tokens: cutlass.Int32,
            n: cutlass.Int32,
            block_scale: cutlass.Int32,
            block_offset: cutlass.Int32,
            stream: cuda.CUstream,
        ) -> None:
            self.kernel(
                fused_q,
                q_pe,
                latent,
                cos_sin,
                kv_lens,
                block_table,
                quant_q,
                pool,
                scheduler_counter,
                scheduler_counter is not None,
                n,
                block_scale,
                block_offset,
            ).launch(
                grid=(tokens, self.h // HEADS_PER_CTA + int(not self.rope_done), 1),
                block=(self.threads, 1, 1),
                stream=stream,
                use_pdl=self.pdl,
            )

        @cute.jit
        def _rope_vec(self, src, cs_row, d0) -> tuple[cutlass.Int32, cutlass.Int32]:
            """Four rotated bf16 pairs (dims ``d0 .. d0 + 7`` of a 64-dim rope vector at ``src``) as
            eight e4m3 bytes in two words."""
            w = ld_global_v4(src)
            r = []
            for e in cutlass.range_constexpr(4):
                cs = ld_global_f32x2(cs_row + (d0 // 2 + e) * 8)
                r.append(rope_pair_bf16(bf16_lo(w[e]), bf16_hi(w[e]), cs[0], cs[1]))
            return (
                cvt_e4m3x4(bf16_lo(r[0]), bf16_hi(r[0]), bf16_lo(r[1]), bf16_hi(r[1])),
                cvt_e4m3x4(bf16_lo(r[2]), bf16_hi(r[2]), bf16_lo(r[3]), bf16_hi(r[3])),
            )

        @cute.jit
        def _quant_vec(self, src) -> tuple[cutlass.Int32, cutlass.Int32]:
            """Eight bf16 values at ``src`` as eight e4m3 bytes in two words."""
            w = ld_global_v4(src)
            return (
                cvt_e4m3x4(bf16_lo(w[0]), bf16_hi(w[0]), bf16_lo(w[1]), bf16_hi(w[1])),
                cvt_e4m3x4(bf16_lo(w[2]), bf16_hi(w[2]), bf16_lo(w[3]), bf16_hi(w[3])),
            )

        @cute.kernel
        def kernel(
            self,
            fused_q: cute.Tensor | None,
            q_pe: cute.Tensor,
            latent: cute.Tensor,
            cos_sin: cute.Tensor,
            kv_lens: cute.Tensor,
            block_table: cute.Tensor,
            quant_q: cute.Tensor,
            pool: cute.Tensor,
            scheduler_counter: cute.Tensor | None,
            has_counter: cutlass.Constexpr[bool],
            n: cutlass.Int32,
            block_scale: cutlass.Int32,
            block_offset: cutlass.Int32,
        ) -> None:
            tidx, _, _ = cute.arch.thread_idx()
            tok, col, _ = cute.arch.block_idx()
            if cutlass.const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(has_counter):
                if (tok | col | tidx) == 0:
                    clear_counter(scheduler_counter.iterator.toint())
            req = tok // n
            pos = ld_global_s32(kv_lens.iterator.toint() + cutlass.Int64(req) * 4) - n + tok % n
            if col < self.h // HEADS_PER_CTA:
                head = col * HEADS_PER_CTA + tidx // VECS
                v = tidx % VECS
                dst = quant_q.iterator.toint() + cutlass.Int64(tok * self.h + head) * D + v * 8
                if v < LAT // 8:
                    if cutlass.const_expr(not self.direct):
                        src = (
                            fused_q.iterator.toint()
                            + (cutlass.Int64(tok * self.h + head) * D + v * 8) * 2
                        )
                        w = self._quant_vec(src)
                        st_global_v2(dst, w[0], w[1])
                elif cutlass.const_expr(not self.rope_done):
                    if pos >= 0:
                        cs_row = cos_sin.iterator.toint() + cutlass.Int64(pos) * (
                            cos_sin.stride[0] * 4
                        )
                        d0 = (v - LAT // 8) * 8
                        src = (
                            q_pe.iterator.toint()
                            + (
                                cutlass.Int64(tok) * q_pe.stride[0]
                                + cutlass.Int64(head) * q_pe.stride[1]
                                + d0
                            )
                            * 2
                        )
                        w = self._rope_vec(src, cs_row, d0)
                        st_global_v2(dst, w[0], w[1])
                    else:
                        st_global_v2(dst, cutlass.Int32(0), cutlass.Int32(0))
            elif cutlass.const_expr(not self.rope_done):
                if (tidx < VECS) & (pos >= 0):
                    v = tidx
                    blk = ld_global_s32(
                        block_table.iterator.toint()
                        + (cutlass.Int64(req) * block_table.stride[0] + pos // self.tpb) * 4
                    )
                    if blk >= 0:
                        cs_row = cos_sin.iterator.toint() + cutlass.Int64(pos) * (
                            cos_sin.stride[0] * 4
                        )
                        row = (
                            cutlass.Int64(blk) * block_scale + block_offset
                        ) * self.tpb + pos % self.tpb
                        dst = pool.iterator.toint() + row * D + v * 8
                        src_row = (
                            latent.iterator.toint() + cutlass.Int64(tok) * latent.stride[0] * 2
                        )
                        if v < LAT // 8:
                            w = self._quant_vec(src_row + v * 16)
                            st_global_v2(dst, w[0], w[1])
                        else:
                            d0 = (v - LAT // 8) * 8
                            w = self._rope_vec(src_row + (LAT + d0) * 2, cs_row, d0)
                            st_global_v2(dst, w[0], w[1])

    RopeQuantAppend.kernel.set_name_prefix(
        RopeQuantAppend.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )
    return RopeQuantAppend


class RopeQuantAppendRunner:
    """Launch the missing Q and KV work on the current stream."""

    cache: dict[tuple, Callable] = {}

    @classmethod
    def run(
        cls,
        fused_q: torch.Tensor | None,  # [T, H, 576] bf16
        q_pe: torch.Tensor,  # [T, H, 64] bf16
        latent: torch.Tensor,  # [T, 576] bf16
        cos_sin: torch.Tensor,  # [positions, 128] (or flat) fp32
        kv_lens: torch.Tensor,  # [B] int32
        block_table: torch.Tensor,  # [B, max_blocks] int32
        quant_q: torch.Tensor,  # [T, H, 576] fp8 / uint8
        pool: torch.Tensor,  # [rows, 576] fp8 / uint8
        n: int,
        tokens_per_block: int,
        block_scale: int,
        block_offset: int,
        *,
        rope_done: bool = False,
        pdl: bool = True,
        scheduler_counter: torch.Tensor | None = None,
    ) -> None:
        """Write FP8 Q and paged KV for n consecutive generation tokens per request.

        Vector operands require 16-byte aligned bases and outer byte strides.
        Padded positions get zero rotary bytes and do not update the cache.
        Pass fused_q=None if Q absorption wrote FP8 directly. Set rope_done
        when indexer preparation already wrote both rotary Q and latent KV.
        The optional FMHA scheduler counter holds one aligned uint32 on the Q device.
        """
        direct = fused_q is None
        if scheduler_counter is not None and (
            scheduler_counter.dtype != torch.uint32
            or scheduler_counter.shape != (1,)
            or not scheduler_counter.is_cuda
            or scheduler_counter.device != quant_q.device
            or scheduler_counter.data_ptr() % 4
        ):
            raise ValueError("Expected one 4-byte aligned CUDA uint32 on the Q device")
        if direct and rope_done:
            if scheduler_counter is not None:
                scheduler_counter.zero_()
            return
        import cuda.bindings.driver as cuda

        from .v_absorb import check_vector_alignment

        t, h, _ = quant_q.shape
        assert n > 0 and t == n * kv_lens.numel()
        assert kv_lens.dtype == block_table.dtype == torch.int32
        assert kv_lens.is_contiguous() and block_table.stride(-1) == 1
        assert q_pe.dtype == latent.dtype == torch.bfloat16
        assert q_pe.shape == (t, h, ROPE) and latent.shape == (t, D)
        assert q_pe.stride(-1) == latent.stride(-1) == 1
        assert cos_sin.dtype == torch.float32 and cos_sin.is_contiguous()
        assert quant_q.is_contiguous() and pool.is_contiguous()
        assert quant_q.element_size() == pool.element_size() == 1
        assert fused_q is None or (fused_q.dtype == torch.bfloat16 and fused_q.is_contiguous())
        cs = cos_sin.view(-1, 2 * ROPE)
        qq = quant_q.view(torch.uint8).view(t * h, D)
        pl = pool.view(torch.uint8).view(-1, D)
        fq = None if direct else fused_q.view(t * h, D)
        check_vector_alignment(fq, q_pe, latent, cs, qq, pl)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        has_counter = scheduler_counter is not None
        key = (quant_q.device, h, tokens_per_block, direct, rope_done, pdl, has_counter)

        import cutlass.cute as cute

        # Both strides are one for a single request with one page.
        table = block_table
        if block_table.shape == (1, 1) and block_table.stride() == (1, 1):
            table = cute.runtime.from_dlpack(block_table, assumed_align=4).mark_layout_dynamic(
                leading_dim=1
            )
        if key not in cls.cache:

            def dyn(x: torch.Tensor, lead: int, align: int = 16) -> cute.Tensor:
                return cute.runtime.from_dlpack(x, assumed_align=align).mark_layout_dynamic(
                    leading_dim=lead
                )

            k = _rope_kernel()(h, tokens_per_block, direct, rope_done, pdl)
            args = [
                None if direct else dyn(fq, 1),
                dyn(q_pe, 2),
                dyn(latent, 1),
                dyn(cs, 1, 8),
                dyn(kv_lens, 0, 4),
                dyn(block_table, 1, 4) if table is block_table else table,
                dyn(qq, 1),
                dyn(pl, 1),
                dyn(scheduler_counter, 0, 4) if has_counter else None,
                t,
                n,
                block_scale,
                block_offset,
                stream,
            ]
            cls.cache[key] = cute.compile(k, *args, options="--opt-level 2")
        cls.cache[key](
            fq,
            q_pe,
            latent,
            cs,
            kv_lens,
            table,
            qq,
            pl,
            scheduler_counter,
            t,
            n,
            block_scale,
            block_offset,
            stream,
        )


@cache
def _prewarm_rope(device: torch.device, heads: int, direct: bool, folded: bool, pdl: bool) -> None:
    """Page size is an executor setting. Warm each supported size once per device."""
    q = torch.zeros((2, heads, D), dtype=torch.bfloat16, device=device)
    latent = q.new_zeros(2, D)
    cs = q.new_zeros(2, 2 * ROPE, dtype=torch.float32)
    lens = q.new_ones(2, dtype=torch.int32)
    table = torch.arange(2, dtype=torch.int32, device=device)[:, None].repeat(1, 2)
    out = torch.empty_like(q, dtype=torch.uint8)
    pool = out.new_empty(2 * 128, D)
    counter = q.new_empty(1, dtype=torch.uint32)
    modes = [(False, False)]
    if direct:
        modes.append((True, False))
    if folded:
        modes.append((False, True))
    for page in (32, 64, 128):
        for skip_q, skip_rope in modes:
            RopeQuantAppendRunner.run(
                None if skip_q else q,
                q[..., LAT:],
                latent,
                cs,
                lens,
                table,
                out,
                pool,
                1,
                page,
                1,
                0,
                rope_done=skip_rope,
                pdl=pdl,
                scheduler_counter=counter,
            )


__all__ = [
    "DecodeOptions",
    "GenerationQ",
    "RopeInputs",
    "RopeQuantAppendRunner",
    "bmm_fp8_q",
    "is_uniform_decode",
    "prepare_generation_q",
    "resolve_decode_options",
    "resolve_rope_inputs",
]
