# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MTP draft layer's input in one launch: ``cat([enorm(embed(ids)), hnorm(hidden)], -1)``.

Every MTP draft pass (five per decode step) begins with the token embedding, ``enorm`` on the main stream, ``hnorm``
on the aux stream, a stream join and ``torch.cat`` into the ``eh_proj`` input: four to five launches plus a fork / join
in the graph, ~12-17 us per pass on DEP32 c2 (b2) before ``eh_proj`` can start. Here one kernel writes the
``[rows, 2 * H]`` input directly: CTA ``c < rows`` takes embedding row ``ids[c]`` (zeros for an id outside the table,
as the built-in masked lookup and ``embedding_gather``) through ``enorm`` into columns ``[0, H)`` of row ``c``; CTA
``rows + c`` takes ``hidden[c]`` through ``hnorm`` into columns ``[H, 2H)``.

Numerics: FlashInfer's CuTe DSL ``RMSNormKernel`` (what ``RMSNorm.forward`` runs for a plain BF16 norm at H = 6144):
``y = bf16(x * rsqrt(sum(x * x) / H + eps) * (w + 0))`` with the sum of squares reduced as that kernel reduces it
(64 threads per row, thread ``l`` holding the 8-element vectors ``l, l + 64, ...``, FlashInfer's
``row_reduce_sum_multirow``) and ``rsqrt`` in fast-math, as ``add_rmsnorm.py`` does for the add variant. The
embedding values are copied, so the output is bit for bit the built-in chain's. One CTA per row with one vector per
thread (768 threads), the norm weight loaded before the PDL wait, the dependents released after the last store.
"""

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from flashinfer.norm.utils import row_reduce_sum_multirow

_VEC = 8  # BF16 elements per 16-byte vector


def _aligned(tensor, byte_alignment: int):
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment
        ),
        tensor.layout,
    )


class MtpInputKernel:
    """``out[r, :H] = enorm(embed[ids[r]])``, ``out[r, H:] = hnorm(hidden[r])``, FlashInfer RMSNorm numerics."""

    def __init__(self, hidden_size: int, num_threads: int):
        from flashinfer.norm.kernels.rmsnorm import RMSNormKernel

        reference = RMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
        if reference.cluster_n != 1 or reference.vec_size != _VEC:
            raise ValueError(
                f"hidden size {hidden_size}: RMSNormKernel is not one CTA per row with 8-element vectors"
            )
        if reference.threads_per_row * reference.num_vec_blocks * _VEC != hidden_size:
            raise ValueError("RMSNormKernel does not cover the row exactly")
        num_vectors = hidden_size // _VEC
        if num_vectors % num_threads or num_threads % 32 or reference.threads_per_row > num_threads:
            raise ValueError(f"{num_threads} threads do not tile the row")
        self.H = hidden_size
        self.num_threads = num_threads
        self.vectors_per_thread = num_vectors // num_threads
        self.weight_bias = reference.weight_bias
        self.ref_threads_per_row = reference.threads_per_row
        self.ref_warps_per_row = max(reference.threads_per_row // 32, 1)
        self.ref_vec_blocks = reference.num_vec_blocks

    def _smem_size_in_bytes(self) -> int:
        return self.H * 4 + self.ref_warps_per_row * 4 + 16

    @cute.jit
    def __call__(
        self,
        mIds: cute.Tensor,
        mTable: cute.Tensor,
        mHidden: cute.Tensor,
        mWe: cute.Tensor,
        mWh: cute.Tensor,
        mOut: cute.Tensor,
        rows: Int32,
        num_embeddings: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mIds, mTable, mHidden, mWe, mWh, mOut, rows, num_embeddings, eps, enable_pdl
        ).launch(
            grid=[2 * rows, 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mIds: cute.Tensor,
        mTable: cute.Tensor,
        mHidden: cute.Tensor,
        mWe: cute.Tensor,
        mWh: cute.Tensor,
        mOut: cute.Tensor,
        rows: Int32,
        num_embeddings: Int32,
        eps: Float32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        H = self.H
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        ref_threads_per_row: cutlass.Constexpr[int] = self.ref_threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.ref_warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.ref_vec_blocks
        weight_bias = self.weight_bias

        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((1, ref_warps_per_row)), byte_alignment=4
        )
        sRstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=4)
        vX = cute.zipped_divide(sX, (_VEC,))

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        # CTA c < rows: embedding row c through enorm; CTA rows + c: hidden row c through hnorm.
        half = cta // rows
        row = cta - half * rows

        # The norm weights are parameters, written before any forward: load them before the wait.
        gWe = cute.zipped_divide(mWe, (_VEC,))
        gWh = cute.zipped_divide(mWh, (_VEC,))
        w_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            if half == 0:
                cute.copy(bf16_atom, _aligned(gWe[(None,), v], vec_bytes), w_vec[None, i])
            else:
                cute.copy(bf16_atom, _aligned(gWh[(None,), v], vec_bytes), w_vec[None, i])

        # PDL: the ids and the hidden rows come from earlier grids.
        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()

        x_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        if half == 0:
            tok = Int64(mIds[row])
            x_vec.fill(0.0)
            if tok >= Int64(0):
                if tok < Int64(num_embeddings):
                    gE = cute.zipped_divide(mTable[tok, None], (_VEC,))
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        cute.copy(bf16_atom, _aligned(gE[(None,), v], vec_bytes), x_vec[None, i])
        else:
            gH = cute.zipped_divide(mHidden[row, None], (_VEC,))
            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                cute.copy(bf16_atom, _aligned(gH[(None,), v], vec_bytes), x_vec[None, i])

        x32 = cute.make_rmem_tensor((_VEC, vectors_per_thread), Float32)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            x = x_vec[None, i].load().to(Float32)
            x32[None, i].store(x)
            cute.autovec_copy(x32[None, i], vX[(None,), v])

        cute.arch.barrier()

        # Sum of squares as RMSNormKernel computes it: thread t of the first ref_threads_per_row threads holds
        # FlashInfer thread t's columns, vector blocks in order.
        if warp_idx < ref_warps_per_row:
            fragment = cute.make_rmem_tensor((_VEC, ref_vec_blocks), Float32)
            for b in cutlass.range_constexpr(ref_vec_blocks):
                cute.autovec_copy(vX[(None,), tidx + b * ref_threads_per_row], fragment[None, b])
            x_rows = fragment.load()
            x_sq = x_rows * x_rows
            sum_sq = row_reduce_sum_multirow(x_sq, ref_threads_per_row, reduction_buffer, None, 1)
            mean_sq = sum_sq / Float32(H)
            rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
            if tidx == 0:
                sRstd[0] = rstd
        else:
            if cutlass.const_expr(ref_warps_per_row > 1):
                cute.arch.barrier()

        cute.arch.barrier()
        rstd = sRstd[0]

        col0 = half * H
        gO = cute.zipped_divide(mOut[row, None], (_VEC,))
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            w = w_vec[None, i].load().to(Float32)
            y = x32[None, i].load() * rstd * (w + Float32(weight_bias))
            out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
            out.store(y.to(cutlass.BFloat16))
            cute.copy(bf16_atom, out, _aligned(gO[(None,), v + col0 // _VEC], vec_bytes))
        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


def _num_threads(hidden_size: int, ref_threads_per_row: int) -> int:
    num_vectors = hidden_size // _VEC
    for warps in range(32, 0, -1):
        threads = warps * 32
        if num_vectors % threads == 0 and threads >= ref_threads_per_row:
            return threads
    return 0


@functools.cache
def mtp_input_matches_flashinfer(device_index: int, hidden_size: int) -> bool:
    """Whether ``flashinfer.norm.rmsnorm`` runs the CuTe DSL kernel whose numerics this one copies."""
    import flashinfer.norm
    from flashinfer.norm.kernels.rmsnorm import RMSNormKernel

    use_cuda_norm = getattr(flashinfer.norm, "_use_cuda_norm", None)
    device = torch.device("cuda", device_index)
    if use_cuda_norm is None or use_cuda_norm(device) or hidden_size % _VEC:
        return False
    with torch.cuda.device(device):
        reference = RMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    return (
        reference.cluster_n == 1
        and reference.vec_size == _VEC
        and reference.weight_bias == 0.0
        and reference.threads_per_row * reference.num_vec_blocks * _VEC == hidden_size
        and _num_threads(hidden_size, reference.threads_per_row) > 0
    )


@functools.cache
def _compile(hidden_size: int, ids_dtype: torch.dtype, enable_pdl: bool):
    from flashinfer.norm.kernels.rmsnorm import RMSNormKernel

    reference = RMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
    kernel_obj = MtpInputKernel(hidden_size, _num_threads(hidden_size, reference.threads_per_row))
    sym_m = cute.sym_int(64)
    sym_v = cute.sym_int()
    id_type = cutlass.Int64 if ids_dtype == torch.int64 else cutlass.Int32
    ids_fake = cute.runtime.make_fake_compact_tensor(id_type, (sym_m,), assumed_align=4)
    table_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_v, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    hidden_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    w_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (hidden_size,), assumed_align=16
    )
    out_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, 2 * hidden_size), stride_order=(1, 0), assumed_align=16
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kernel_obj,
        ids_fake,
        table_fake,
        hidden_fake,
        w_fake,
        w_fake,
        out_fake,
        Int32(1),
        Int32(1),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )


def mtp_input(
    ids: torch.Tensor,
    table: torch.Tensor,
    hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    enable_pdl: bool,
) -> torch.Tensor:
    """``torch.cat([rmsnorm(embedding(ids), enorm_weight), rmsnorm(hidden, hnorm_weight)], -1)`` in one launch,
    FlashInfer's bits (see the module docstring). ``ids`` [R] int32 / int64; ``table`` [V, H], ``hidden`` [R, H],
    weights [H]: BF16 contiguous."""
    rows = ids.shape[0]
    hidden_size = table.shape[1]
    out = torch.empty((rows, 2 * hidden_size), dtype=torch.bfloat16, device=hidden.device)
    if rows:
        _compile(hidden_size, ids.dtype, bool(enable_pdl))(
            ids, table, hidden, enorm_weight, hnorm_weight, out, rows, table.shape[0], eps
        )
    return out


__all__ = ["MtpInputKernel", "mtp_input", "mtp_input_matches_flashinfer"]


_MAX_ROWS = 256
_logged = False


def _fusable(layer, input_ids, hidden_states, embed_tokens) -> bool:
    """Whether this MTP forward's input may run ``mtp_input``: attention DP (no column chunk of the concat), a plain
    BF16 table looked up whole, both norms FlashInfer's plain BF16 RMSNorm with one eps, decode-sized BF16 rows."""
    from tensorrt_llm._torch.modules.embedding import Embedding
    from tensorrt_llm._torch.utils import is_torch_compiling

    static_ok = layer.__dict__.get("_lt_mtp_input_ok")
    if static_ok is None:
        is_plain = layer.__dict__["_lt_is_plain"]
        static_ok = bool(
            is_plain(layer.enorm)
            and is_plain(layer.hnorm)
            and layer.enorm.variance_epsilon == layer.hnorm.variance_epsilon
            and layer.enorm.weight.is_contiguous()
            and layer.hnorm.weight.is_contiguous()
            and mtp_input_matches_flashinfer(layer.enorm.weight.device.index, layer.hidden_dim)
            and not (
                layer.model_config.mapping.tp_size > 1
                and not layer.model_config.mapping.enable_attention_dp
            )
        )
        layer._lt_mtp_input_ok = static_ok
    return (
        static_ok
        and type(embed_tokens) is Embedding
        and embed_tokens.tp_size == 1
        and embed_tokens.weight.dtype == torch.bfloat16
        and embed_tokens.weight.dim() == 2
        and embed_tokens.weight.is_contiguous()
        and isinstance(hidden_states, torch.Tensor)
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.dim() == 2
        and hidden_states.shape[1] == layer.hidden_dim
        and 0 < hidden_states.shape[0] <= _MAX_ROWS
        and hidden_states.is_contiguous()
        and isinstance(input_ids, torch.Tensor)
        and input_ids.dtype in (torch.int32, torch.int64)
        and input_ids.numel() == hidden_states.shape[0]
        and input_ids.is_contiguous()
        and not is_torch_compiling()
    )


def _lt_mtp_forward(
    self,
    input_ids,
    position_ids,
    hidden_states,
    embed_tokens,
    attn_metadata,
    all_rank_num_tokens=None,
    spec_metadata=None,
    pick_rows=None,
    **kwargs,
):
    """``DeepseekV3MTP.forward`` with ``cat([enorm(embed(ids)), hnorm(hidden)])`` in one launch where it is exact; the
    rest of the layer is the built-in forward's, line for line."""
    if not _fusable(self, input_ids, hidden_states, embed_tokens):
        return self._lt_builtin_forward(
            input_ids,
            position_ids,
            hidden_states,
            embed_tokens,
            attn_metadata,
            all_rank_num_tokens=all_rank_num_tokens,
            spec_metadata=spec_metadata,
            pick_rows=pick_rows,
            **kwargs,
        )
    from tensorrt_llm._torch.distributed import AllReduceFusionOp, AllReduceParams
    from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

    global _logged
    if not _logged:
        _logged = True
        from tensorrt_llm.logger import logger

        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP: MTP input (embedding + enorm + hnorm + cat) in one launch, "
            f"{hidden_states.shape[0]} rows"
        )
    hidden_states = mtp_input(
        input_ids.view(-1),
        embed_tokens.weight,
        hidden_states,
        self.enorm.weight,
        self.hnorm.weight,
        self.enorm.variance_epsilon,
        enable_pdl=get_env_enable_pdl(),
    )
    hidden_states = self.eh_proj(hidden_states)

    # Input layer norm
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    # Self Attention
    hidden_states = self.self_attn(
        position_ids=position_ids,
        hidden_states=hidden_states,
        attn_metadata=attn_metadata,
        all_reduce_params=AllReduceParams(enable_allreduce=not (self.disable_attn_allreduce)),
        **kwargs,
    )
    if pick_rows is not None:
        hidden_states = hidden_states[pick_rows]
        residual = residual[pick_rows]

    # MTP Layer Must have sparse MOE
    if self.fusion_config.PRE_MOE_FUSION:
        hidden_states, residual = self.allreduce(
            hidden_states,
            all_reduce_params=AllReduceParams(
                fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                residual=residual,
                norm_weight=self.post_attention_layernorm.weight,
                eps=self.post_attention_layernorm.variance_epsilon,
            ),
        )
    else:
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)

    # MoE
    hidden_states = self.mlp(
        hidden_states,
        all_rank_num_tokens=all_rank_num_tokens,
        final_all_reduce_params=AllReduceParams(
            enable_allreduce=not (self.fusion_config.POST_MOE_FUSION or self.mapping.tp_size == 1)
        ),
    )

    if self.fusion_config.POST_MOE_FUSION:
        hidden_states, residual = self.allreduce(
            hidden_states,
            all_reduce_params=AllReduceParams(
                fusion_op=AllReduceFusionOp.RESIDUAL_RMS_NORM,
                residual=residual,
                norm_weight=self.shared_head.norm.weight,
                eps=self.shared_head.norm.variance_epsilon,
            ),
        )
    else:
        hidden_states, _ = self.shared_head.norm(hidden_states, residual)

    if spec_metadata is not None:
        spec_metadata.maybe_capture_hidden_states(0, hidden_states, None)

    return hidden_states


def enable_mtp_input_fusion(model, is_plain) -> int:
    """Route every built-in ``DeepseekV3MTP`` layer's input through ``mtp_input`` (decode-sized calls where it is
    exact; checked per call). ``is_plain(norm)``: whether a norm runs FlashInfer's plain BF16 kernel. Returns the
    number of layers routed."""
    import types

    from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3MTP

    count = 0
    for layer in model.modules():
        if type(layer) is not DeepseekV3MTP or "forward" in layer.__dict__:
            continue
        layer._lt_is_plain = is_plain
        layer._lt_builtin_forward = layer.forward
        layer.forward = types.MethodType(_lt_mtp_forward, layer)
        count += 1
    return count
