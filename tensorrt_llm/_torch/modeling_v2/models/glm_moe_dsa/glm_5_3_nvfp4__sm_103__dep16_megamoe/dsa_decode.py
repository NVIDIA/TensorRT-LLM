# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSA MLA projection of GLM-5.3 generation steps with the attention-side small kernels fused (SM103).

The built-in DSA projection (``dsa.module.forward_dsa_proj``) of a generation step runs, after ``fused_a``:
FlashInfer's ``RMSNormKernel`` on ``q_a`` (main stream) and on ``kv_a`` (aux stream, joined by an event), PyTorch's
``cat`` of the normalized ``kv_a`` with ``k_pe``, ``q_b``, and on a full-indexer layer the indexer projection. This
target's projection runs the same GEMMs and replaces the two norms and the ``cat`` by one kernel
(``mla_a_norm.mla_a_norm``), bit for bit their outputs, on one stream: one launch and one cross-stream join fewer per
layer, and the kernel releases ``q_b`` right after its PDL wait. Where cuBLAS runs the A projection as an equal-slice
split-K GEMM (17-32 rows), the projection runs as cuBLAS's strided-batched FP32 partials instead and that kernel sums
them in split order (``split_k_partials``), bit for bit the split-K output without its reduce launch. FA: at three
slices those partials come from ``stream_gemm`` on 64-row weight tiles (``attn_gemm.fused_a_partials``, 6.1 vs 7.3 us),
bit for bit the strided-batched ones (checked on eager calls). On a full-indexer layer it keeps the indexer's GEMMs and
key LayerNorm and replaces the rest of ``Indexer.pre_indexer_proj`` (FlashInfer RoPE on the query heads and the key,
``fused_cat_fp8`` on each on two streams, the inductor head-weight scaling) and ``Indexer._update_k_cache`` (the key's
K-cache scatter) by one kernel (``indexer_qk_quant.indexer_qk_quant``), bit for bit their outputs and cache bytes. Key
LayerNorm fold: where the eager checks find the process's inductor key LayerNorm reproduced bit for bit, that kernel
also takes the pre-norm key and normalizes it (``ln_tree``), so the LayerNorm launch goes (``_key_ln_tree``).

Where it applies (``_applies``): a pure generation batch (no context requests) outside ``torch.compile``, the module
running the DSA hooks' eager path, plain BF16 FlashInfer norms on ``q_a`` and ``kv_a`` (no fused NVFP4/FP8 output
quantization), a BF16 A-projection row of ``q_lora_rank + kv_lora_rank + qk_rope_head_dim``. Every other forward runs
the built-in projection. MTP draft layers are DSA MLA modules too and take the same path.
"""

import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.custom_ops import _extract_extra_attrs
from tensorrt_llm._torch.attention.backends.sparse.dsa.module import (
    DSAHooks,
    forward_generation_sparse_attn,
    forward_sparse_attn,
)
from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from tensorrt_llm._torch.modules.multi_stream_utils import (
    do_multi_stream,
    maybe_execute_in_parallel,
)
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.breakable_cuda_graph import (
    _current_capture,
)
from tensorrt_llm._torch.utils import Fp4QuantizedTensor, is_torch_compiling
from tensorrt_llm.logger import logger

from .indexer_qk_quant import (
    HEAD_DIM,
    HEADS,
    LN_TREE_16,
    LN_TREE_64,
    LN_TREE_NONE,
    ROPE_DIM,
    indexer_qk_quant,
)
from .mla_a_norm import mla_a_norm, mla_a_norm_matches_flashinfer
from .mla_qrope import fork_kv_half
from .split_k_partials import SplitKPartials, strided_partials

_engaged = {"a_norm": 0, "indexer_qk": 0, "fused_a_partials": 0, "key_ln": 0, "kfork": 0}
#: K fork: on a full-indexer layer the indexer's wk | weights_proj GEMM (cuBLAS split-K + its reduce, ~5 us on the
#: chain in a DEP32 nsys capture) reads only the layer input, so it runs on the aux stream beside fused_a -> a_norm ->
#: q_b -> wq_b and joins before the Q/K kernel. Same kernels on the same data (stream placement only): bit for bit.
#: Microbenchmark (GB300): -4.0..-4.2 us per indexer layer at 6-16 rows, -3.0..-3.3 at 18-30.
_KFORK_ENABLED = True
_KFORK_MAX_ROWS = 32


def _plain_norm(norm) -> bool:
    """Whether ``norm(x)`` runs FlashInfer's BF16 ``rmsnorm`` (``RMSNorm.forward`` without a residual)."""
    return (
        type(norm) is RMSNorm
        and IS_FLASHINFER_AVAILABLE
        and norm.nvfp4_scale is None
        and norm.fp8_scale is None
        and not norm.fp8_per_token_out
        and not norm.return_hp_output
        and not norm.use_cuda_tile
        and not norm.use_gemma
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.is_contiguous()
    )


def _static_ok(mla) -> bool:
    ok = mla.__dict__.get("_d32a_a_norm_ok")
    if ok is None:
        q_norm = getattr(mla, "q_a_layernorm", None)
        kv_norm = getattr(mla, "kv_a_layernorm", None)
        ok = (
            not mla.is_lite
            and not mla.apply_rotary_emb  # RoPE in the cache-append kernel (k_pe read through the latent row)
            and mla.fuse_qkv_a_proj
            and q_norm is not None
            and kv_norm is not None
            and _plain_norm(q_norm)
            and _plain_norm(kv_norm)
            and tuple(q_norm.weight.shape) == (mla.q_lora_rank,)
            and tuple(kv_norm.weight.shape) == (mla.kv_lora_rank,)
            and mla.q_lora_rank % 256 == 0
            and mla.kv_lora_rank % 256 == 0
            and mla.qk_rope_head_dim % 8 == 0
            and mla_a_norm_matches_flashinfer(
                q_norm.weight.device.index, mla.q_lora_rank, mla.kv_lora_rank
            )
        )
        mla._d32a_a_norm_ok = ok
    return ok


def _applies(mla, attn_metadata) -> bool:
    return (
        _static_ok(mla)
        and not is_torch_compiling()
        and attn_metadata is not None
        and attn_metadata.num_contexts == 0
        and attn_metadata.num_generations > 0
        # A quantizing q_a norm (fused NVFP4 q_b input) is not the plain one.
        and mla._resolve_qa_fused_scale() is None
        and _plain_norm(mla.q_a_layernorm)
        and _plain_norm(mla.kv_a_layernorm)
    )


_FUSED_A_SPLITS = {}  # (N, K) -> SplitKPartials
_LEARN_CALLS = 3  # eager calls per row count that (re)check the split-K decision
#: FA: rows -> eager calls whose stream_gemm partials matched cuBLAS's strided-batched ones bit for bit, or False.
_FA_STREAM = {}
#: FA is off: in the DEP32 engine it measured +0.028..+0.066 ms per step at b3-b5 (two ABAB pairs vs the same code
#: with cuBLAS's strided-batched partials; microbenchmark -0.2..-0.8 us per call in the chain). The code stays.
_FA_ENABLED = False


def _partials(hidden_states, weight, slices):
    """The A projection's split-K partials: on ``stream_gemm``'s 64-row tiles where that is checked bit for bit
    cuBLAS's strided-batched partials (FA), else those."""
    from . import attn_gemm as _ag

    rows = hidden_states.shape[0]
    if (
        not _FA_ENABLED
        or slices != _ag.FA_SPLITS
        or tuple(weight.shape) != _ag.FUSED_A
        or not (_ag.FA_ROWS[0] <= rows <= _ag.FA_ROWS[1])
        or hidden_states.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return strided_partials(hidden_states, weight, slices)
    state = _FA_STREAM.get(rows, 0)
    if state is False:
        return strided_partials(hidden_states, weight, slices)
    if not torch.cuda.is_current_stream_capturing() and state < _LEARN_CALLS:
        stream = _ag.fused_a_partials(hidden_states, weight)
        ref = strided_partials(hidden_states, weight, slices)
        if torch.equal(stream.view(torch.int32), ref.view(torch.int32)):
            _FA_STREAM[rows] = state + 1
            if state == 0:
                logger.info(
                    f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: A projection split-K partials on stream_gemm "
                    f"64-row tiles at {rows} rows, schedule {_ag.fa_schedule(rows)}"
                )
            return stream
        _FA_STREAM[rows] = False
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: stream_gemm A-projection partials differ from cuBLAS's at "
            f"{rows} rows; using cuBLAS's"
        )
        return ref
    if state == 0:
        # Never checked (first seen inside a capture): cuBLAS's.
        return strided_partials(hidden_states, weight, slices)
    return _ag.fused_a_partials(hidden_states, weight)


def _fused_a(mla, hidden_states):
    """The A projection as ``(rows, None)`` (the module's own GEMM) or ``(None, partials)``: where cuBLAS runs it as
    an equal-slice split-K GEMM, its FP32 partials (``split_k_partials``), whose in-order sum the norm kernel rounds
    once, bit for bit the module's output without the split-K reduce launch."""
    proj = mla.kv_a_proj_with_mqa
    weight = getattr(proj, "weight", None)
    if (
        not isinstance(hidden_states, torch.Tensor)
        or weight is None
        or proj.tp_mode is not None
        or proj.bias is not None
        or proj.lora is not None
        or proj.has_any_quant
        or getattr(proj, "_locality_domain_weight_shards", None) is not None
        or hidden_states.shape[0] <= 16  # the dsv3 fused-A kernel, not cuBLAS
    ):
        return proj(hidden_states), None
    from . import attn_gemm as _ag

    # 33-96 rows on the cluster split-K weight-streaming GEMM (not bitwise: numerics gate).
    wsg = _ag.wsg_fused_a(hidden_states, weight, proj)
    if wsg is not None:
        return wsg, None
    split = _FUSED_A_SPLITS.get(tuple(weight.shape))
    if split is None:
        split = _FUSED_A_SPLITS[tuple(weight.shape)] = SplitKPartials(*weight.shape)
    if not split.eligible(hidden_states, weight):
        return proj(hidden_states), None
    rows = hidden_states.shape[0]
    if not torch.cuda.is_current_stream_capturing():
        calls = split.__dict__.setdefault("calls", {})
        calls[rows] = calls.get(rows, 0) + 1
        if calls[rows] <= _LEARN_CALLS:
            a = proj(hidden_states)
            if not split.learn(hidden_states, weight, a):
                return a, None
    slices = split.decided.get(rows, 0)
    if not slices:
        return proj(hidden_states), None
    _engaged["fused_a_partials"] += 1
    if _engaged["fused_a_partials"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: A projection as {slices} cuBLAS FP32 split-K partials for "
            f"{rows} rows, reduced in the norm kernel"
        )
    return None, _partials(hidden_states, weight, slices)


def _kfork_ok(indexer, hidden_states_bf) -> bool:
    """K fork: whether the indexer's wk | weights_proj GEMM runs on the aux stream beside the projection front."""
    return (
        _KFORK_ENABLED
        and isinstance(hidden_states_bf, torch.Tensor)
        and hidden_states_bf.dim() == 2
        and hidden_states_bf.shape[0] <= _KFORK_MAX_ROWS
        and getattr(indexer, "aux_stream", None) is not None
        and len(getattr(indexer, "ln_events", ())) == 2
    )


def _forward_dsa_proj_fused(mla, position_ids, hidden_states, attn_metadata):
    """``dsa.module.forward_dsa_proj`` with the q_a / kv_a norms and the latent ``cat`` in one kernel (fed the A
    projection's split-K partials where cuBLAS splits it), and on full-indexer layers the indexer Q/K preparation and
    K-cache write in one kernel. K fork: on full-indexer layers at <= 32 rows the indexer's wk | weights_proj GEMM
    (which reads only the layer input) runs on the aux stream beside fused_a -> a_norm -> q_b -> wq_b and joins before
    the Q/K kernel (``maybe_execute_in_parallel``; serial outside multi-stream captures)."""
    indexer = mla.mqa.indexer
    hidden_states_bf = hidden_states
    if isinstance(hidden_states, Fp4QuantizedTensor):
        hidden_states_bf = hidden_states.unquantized_hidden_states
    full = indexer is not None and _indexer_ok(indexer) and position_ids is not None
    if full and _kfork_ok(indexer, hidden_states_bf):
        (front, iq), fused_out = maybe_execute_in_parallel(
            lambda: _proj_front(mla, hidden_states, indexer, attn_metadata),
            lambda: indexer._project_k_and_weights(hidden_states_bf),
            indexer.ln_events[0],
            indexer.ln_events[1],
            indexer.aux_stream,
        )
        if do_multi_stream():
            _engaged["kfork"] += 1
            if _engaged["kfork"] == 1:
                # warning level: the one line that shows the fork engaged in runs logging at WARNING
                logger.warning(
                    f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer wk | weights_proj on the aux stream beside "
                    f"fused_a / q_b / wq_b at layer {mla.layer_idx}, {hidden_states_bf.shape[0]} rows"
                )
    else:
        front, iq = _proj_front(mla, hidden_states, None, attn_metadata)
    q, compressed_kv, k_pe, latent_cache, qr = front
    if indexer is None:
        return [q, compressed_kv, k_pe, latent_cache], False
    if not full:
        return [
            q,
            compressed_kv,
            k_pe,
            latent_cache,
            *indexer.pre_indexer_proj(qr, hidden_states, position_ids),
        ], False
    # Indexer.pre_indexer_proj up to the key LayerNorm, unchanged (GEMMs, LayerNorm).
    if iq is None:
        fused_out = indexer._project_k_and_weights(hidden_states_bf)
    return _indexer_qk(
        mla, indexer, qr, fused_out, iq, hidden_states_bf, position_ids, attn_metadata, front
    )


def _proj_front(mla, hidden_states, indexer, attn_metadata):
    """fused_a -> a_norm -> q_b (and the indexer's wq_b when ``indexer`` is given): (q, compressed_kv, k_pe,
    latent_cache, qr), plus wq_b's output or None."""
    a, partials = _fused_a(mla, hidden_states)
    q_width, kv_width, rope_width = mla.q_lora_rank, mla.kv_lora_rank, mla.qk_rope_head_dim
    if a is not None and (
        a.dtype != torch.bfloat16
        or a.dim() != 2
        or a.shape[1] != q_width + kv_width + rope_width
        or a.stride(1) != 1
        or a.stride(0) % 8 != 0
        or a.data_ptr() % 16 != 0
    ):
        raise RuntimeError(
            f"GLM-5.3 DSA projection: fused A rows {a.dtype} {tuple(a.shape)} {a.stride()} are not BF16 rows of "
            f"{q_width + kv_width + rope_width}"
        )
    qr, latent_cache = mla_a_norm(
        a,
        mla.q_a_layernorm.weight,
        mla.kv_a_layernorm.weight,
        mla.q_a_layernorm.variance_epsilon,
        mla.kv_a_layernorm.variance_epsilon,
        rope_width,
        enable_pdl=get_env_enable_pdl(),
        partials=partials,
    )
    _engaged["a_norm"] += 1
    if _engaged["a_norm"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: q_a / kv_a RMSNorm + latent row in one kernel at layer "
            f"{mla.layer_idx}, {qr.shape[0]} rows"
        )
    compressed_kv = latent_cache[:, :kv_width]
    # Generation reads k_pe only through the latent row (RoPE happens in the cache-append kernel); the view has the
    # same values as the A projection's k_pe columns.
    k_pe = latent_cache[:, kv_width:]
    # The MLA RoPE's KV half (cache append, bmm scales) on the aux stream now, beside q_b (mla_qrope.py).
    fork_kv_half(mla, latent_cache, attn_metadata)

    q = mla.q_b_proj(qr)
    iq = indexer.wq_b(qr) if indexer is not None else None
    return (q, compressed_kv, k_pe, latent_cache, qr), iq


def _indexer_qk(
    mla, indexer, qr, fused_out, iq, hidden_states_bf, position_ids, attn_metadata, front
):
    """The indexer's key LayerNorm decision, wq_b (unless already run) and the Q/K kernel; the projection's outputs."""
    q, compressed_kv, k_pe, latent_cache, _ = front
    indexer_k, weights = fused_out.split([indexer.head_dim, indexer.n_heads], dim=-1)
    indexer_k = indexer_k.to(hidden_states_bf.dtype)
    if weights.dtype != torch.bfloat16 or indexer_k.dtype != torch.bfloat16:
        raise RuntimeError(f"GLM-5.3 DSA indexer: BF16 projection expected, got {fused_out.dtype}")
    ln_tree = _key_ln_tree(indexer, indexer_k)
    if iq is None:
        iq = indexer.wq_b(qr)
    if ln_tree:
        # Key LayerNorm fold: the key LayerNorm runs inside the Q/K kernel (same bits as the process's inductor kernel).
        ik = indexer_k
        ln_w, ln_b = _key_ln_params(indexer.k_norm)
    else:
        ik = indexer.k_norm(indexer_k)
        ln_w = ln_b = None
    # RoPE + FP8 Q/K + head weights + the key's K-cache write in one kernel.
    k_cache, slots, slots_scale, cache_rows = None, None, None, 0
    if attn_metadata.kv_cache_manager is not None and attn_metadata.slot_mapping_fp8 is not None:
        k_cache = attn_metadata.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx)
        slots, slots_scale = attn_metadata.slot_mapping_fp8, attn_metadata.slot_mapping_scale
        cache_rows = attn_metadata.num_tokens
    rope = indexer.rotary_emb
    q_fp8, q_scale, weights, k_fp8, k_scale = indexer_qk_quant(
        iq,
        ik,
        weights,
        position_ids.view(-1),
        rope.rotary_cos_sin.view(rope.max_positions, -1),
        indexer.weight_scale_factor,
        indexer.scale_fmt == "ue8m0",
        k_cache=k_cache,
        slot_mapping_fp8=slots,
        slot_mapping_scale=slots_scale,
        cache_rows=cache_rows,
        enable_pdl=get_env_enable_pdl(),
        ln_tree=ln_tree,
        k_norm_weight=ln_w,
        k_norm_bias=ln_b,
    )
    _engaged["indexer_qk"] += 1
    if ln_tree:
        _engaged["key_ln"] += 1
        if _engaged["key_ln"] == 1:
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer key LayerNorm folded into the Q/K kernel at layer "
                f"{indexer.layer_idx}, {iq.shape[0]} rows (inductor tree {ln_tree})"
            )
    if _engaged["indexer_qk"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer RoPE + FP8 Q/K + head weights + K-cache write in one "
            f"kernel at layer {indexer.layer_idx}, {iq.shape[0]} rows ({cache_rows} written)"
        )
    return [q, compressed_kv, k_pe, latent_cache, q_fp8, k_fp8, k_scale, weights, q_scale], True


# Key LayerNorm fold: rows -> [tree, eager calls checked] (tree False: the fold differs, keep the LayerNorm).
_KEY_LN = {}
#: Synthetic wide-exponent key batches at the first check per row count (same shape and strides as the call). The trees
#: differ in ~1 % of such rows (microbenchmark), so 32 batches catch a wrong tree with high probability even at 6 rows;
#: the kept inductor config decides the tree, this is the check on it.
_KEY_LN_SYNTHETIC = 32
#: 2 ** e for e in [-20, 20] (the synthetic keys' exponents), built on the host: the check must not run a jiterator op
#: (``torch.exp2`` NVRTC-compiles at its first call, ~100+ ms with PyTorch's kernel cache unwritable).
_POW2 = {}


def _pow2(device):
    t = _POW2.get(device)
    if t is None:
        t = _POW2[device] = torch.tensor([2.0**i for i in range(-20, 21)], dtype=torch.float32).to(
            device
        )
    return t


def _ln_checks_allowed() -> bool:
    """The fold's eager checks (and the inductor scan, LayerNorm and Q/K calls they make) run only inside the
    engine's warmup: a served step never checks or compiles. A row count first seen outside warmup keeps the
    LayerNorm launch (the built-in path, no check)."""
    try:
        from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import _DEFAULT_GUARD
    except (
        Exception
    ):  # pragma: no cover - older trees without the guard: never check after the first capture
        return not _KEY_LN_CAPTURED
    return bool(_DEFAULT_GUARD.in_warmup)


#: Set at the first capture that asks for a tree (only consulted where the warmup flag is unavailable).
_KEY_LN_CAPTURED = False


def _key_ln_static_ok(norm) -> bool:
    ok = norm.__dict__.get("_la4_key_ln_ok")
    if ok is None:
        from tensorrt_llm._torch.modules.layer_norm import LayerNorm

        weight, bias = getattr(norm, "weight", None), getattr(norm, "bias", None)
        ok = (
            type(norm) is LayerNorm
            and weight is not None
            and bias is not None
            and tuple(weight.shape) == (HEAD_DIM,)
            and tuple(bias.shape) == (HEAD_DIM,)
            and weight.dtype in (torch.float32, torch.bfloat16)
            and bias.dtype in (torch.float32, torch.bfloat16)
            and float(norm.variance_epsilon) == 1e-6
        )
        norm._la4_key_ln_ok = ok
    return ok


def _key_ln_params(norm):
    """The LayerNorm's weight / bias as contiguous FP32 (the inductor kernel converts them the same, exactly)."""
    p = norm.__dict__.get("_la4_key_ln_params")
    if p is None:
        p = (
            norm.weight.detach().to(torch.float32).contiguous(),
            norm.bias.detach().to(torch.float32).contiguous(),
        )
        norm.__dict__["_la4_key_ln_params"] = p
    return p


def _inductor_ln_trees(rows: int):
    """The reduction trees of the inductor LayerNorm(128) kernels this process kept: the static one-row graph's for
    ``rows == 1``, else the dynamic graphs' (XBLOCK 1 -> 64-thread tree, 8 / 32 -> 16-thread tree, 2 warps)."""
    try:
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except Exception:
        return set(), "inductor runtime unavailable"
    trees, seen = set(), []
    for mod in list(PyCodeCache.modules):
        for name, obj in list(vars(mod).items()):
            if (
                not isinstance(obj, CachingAutotuner)
                or "native_layer_norm" not in name
                or "backward" in name
            ):
                continue
            hints = obj.size_hints or {}
            if hints.get("r0_") != HEAD_DIM or (hints.get("x", 1) == 1) != (rows == 1):
                continue
            if len(obj.launchers) != 1:
                continue
            cfg = obj.launchers[0].config
            xb, nw = cfg.kwargs.get("XBLOCK"), cfg.num_warps
            seen.append(f"XB{xb}/w{nw}")
            if nw == 2 and xb == 1:
                trees.add(LN_TREE_64)
            elif nw == 2 and xb in (8, 32):
                trees.add(LN_TREE_16)
            else:
                trees.add(None)
    return trees, ",".join(seen) or "none"


def _key_ln_tree(indexer, indexer_k) -> int:
    """The LayerNorm tree under which the Q/K kernel may normalize ``indexer_k`` itself at this row count, or 0.

    Decided on the first eager calls per row count: the kept inductor kernel's config (one tree, from its
    autotuner), then the folded key equal bit for bit to ``indexer.k_norm`` on this call's key and on synthetic
    wide-exponent keys of the same shape and strides. A row count first seen inside a capture keeps the LayerNorm.
    """
    norm = indexer.k_norm
    if (
        not _key_ln_static_ok(norm)
        or indexer_k.dtype != torch.bfloat16
        or indexer_k.dim() != 2
        or indexer_k.shape[1] != HEAD_DIM
        or indexer_k.stride(1) != 1
        or indexer_k.stride(0) % 4 != 0
        or indexer_k.data_ptr() % 8 != 0
    ):
        return LN_TREE_NONE
    rows = indexer_k.shape[0]
    state = _KEY_LN.get(rows)
    if torch.cuda.is_current_stream_capturing():
        global _KEY_LN_CAPTURED
        _KEY_LN_CAPTURED = True
        return state[0] if state and state[0] else LN_TREE_NONE
    if state is not None and (state[0] is False or state[1] >= _LEARN_CALLS):
        return state[0] or LN_TREE_NONE
    if not _ln_checks_allowed():
        # Served step: no check, no compile. A row count checked in warmup keeps its tree; any other keeps the
        # LayerNorm launch.
        return state[0] if state is not None and state[0] and state[1] > 0 else LN_TREE_NONE
    ref = norm(indexer_k)
    if state is None:
        trees, seen = _inductor_ln_trees(rows)
        if len(trees) != 1 or None in trees:
            _KEY_LN[rows] = [False, 0]
            logger.warning(
                f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer key LayerNorm at {rows} rows runs inductor "
                f"config(s) {seen}: not one known reduction tree; keeping the LayerNorm launch"
            )
            return LN_TREE_NONE
        state = _KEY_LN[rows] = [trees.pop(), 0]
        state.append(seen)
    tree = state[0]
    w32, b32 = _key_ln_params(norm)
    ok = _key_ln_same(indexer, indexer_k, ref, tree, w32, b32)
    if ok and state[1] == 0:
        gen = torch.Generator(device=indexer_k.device).manual_seed(1234 + rows + 7 * state[1])
        scratch = torch.empty(
            (rows, indexer_k.stride(0)), dtype=torch.bfloat16, device=indexer_k.device
        )
        for _ in range(_KEY_LN_SYNTHETIC):
            x = torch.randn(scratch.shape, device=scratch.device, generator=gen)
            e = torch.randint(0, 41, scratch.shape, device=scratch.device, generator=gen)
            scratch.copy_(x * _pow2(scratch.device)[e])
            k = scratch[:, :HEAD_DIM]
            if not _key_ln_same(indexer, k, norm(k), tree, w32, b32):
                ok = False
                break
    if not ok:
        _KEY_LN[rows] = [False, 0]
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: folded indexer key LayerNorm (tree {tree}, inductor "
            f"{state[2] if len(state) > 2 else '?'}) differs from the module at {rows} rows; keeping the LayerNorm"
        )
        return LN_TREE_NONE
    if state[1] == 0:
        # warning level: the one line per row count that shows the fold engaged in runs logging at WARNING
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer key LayerNorm at {rows} rows = inductor "
            f"{state[2] if len(state) > 2 else '?'} -> folded with reduction tree {tree}"
        )
    state[1] += 1
    return tree


def _key_ln_same(indexer, k, ref, tree, w32, b32) -> bool:
    """Whether the Q/K kernel's in-kernel LayerNorm of ``k`` equals ``ref`` (the module's output) bit for bit."""
    rows = k.shape[0]
    key_out = torch.empty((rows, HEAD_DIM), dtype=torch.bfloat16, device=k.device)
    dummy_q = torch.zeros((rows, HEADS * HEAD_DIM), dtype=torch.bfloat16, device=k.device)
    dummy_w = torch.zeros((rows, HEADS), dtype=torch.bfloat16, device=k.device)
    dummy_pos = torch.zeros((rows,), dtype=torch.int32, device=k.device)
    rope = indexer.rotary_emb
    indexer_qk_quant(
        dummy_q,
        k,
        dummy_w,
        dummy_pos,
        rope.rotary_cos_sin.view(rope.max_positions, -1),
        1.0,
        True,
        enable_pdl=False,
        ln_tree=tree,
        k_norm_weight=w32,
        k_norm_bias=b32,
        key_out=key_out,
    )
    return torch.equal(key_out.view(torch.int16), ref.contiguous().view(torch.int16))


def _indexer_ok(indexer) -> bool:
    ok = indexer.__dict__.get("_d32a_qk_ok")
    if ok is None:
        rope = indexer.rotary_emb
        ok = (
            not indexer.projection_free
            and not indexer.use_fp4
            # BF16 wk | weights_proj GEMM (TRTLLM_DSA_INDEXER_BF16): the head weights reach the scaling as BF16.
            and getattr(indexer, "_indexer_bf16", False)
            and not getattr(indexer, "_deterministic_projection", False)
            and indexer.head_dim == HEAD_DIM
            and indexer.n_heads == HEADS
            and indexer.rope_dim == ROPE_DIM
            and rope is not None
            and IS_FLASHINFER_AVAILABLE  # the built-in RoPE is FlashInfer's two-target in-place kernel
            and not rope.is_neox  # interleaved rotary pairs
            and not rope.inverse
            and rope.head_dim == ROPE_DIM
            and rope.rotary_cos_sin.dtype == torch.float32
            and rope.rotary_cos_sin.is_contiguous()
            and indexer.k_norm is not None
            and indexer.wq_b is not None
        )
        indexer._d32a_qk_ok = ok
    return ok


def _forward_dsa_attn_generation(
    mla,
    q,
    compressed_kv,
    k_pe,
    latent_cache,
    indexer_intermediates,
    position_ids,
    attn_metadata,
    output,
    k_cache_written,
):
    """``dsa.module._forward_dsa_attn`` for a pure generation batch; skips the indexer K-cache scatter when the
    projection already wrote it (``k_cache_written``)."""
    mla.mqa.prepare_sparse_write(attn_metadata)
    num_tokens = attn_metadata.num_tokens
    q = q[:num_tokens, ...]
    compressed_kv = compressed_kv[:num_tokens, ...]
    k_pe = k_pe[:num_tokens, ...]
    latent_cache = latent_cache[:num_tokens, ...]
    if position_ids is not None:
        position_ids = position_ids[..., :num_tokens]
    indexer = mla.mqa.indexer
    if indexer is not None:
        q_fp8, k_fp8, k_scale, weights, q_scale = indexer_intermediates
        indexer_intermediates = [
            q_fp8[:num_tokens, ...],
            k_fp8[:num_tokens, ...],
            k_scale[:num_tokens, ...],
            weights[:num_tokens, ...],
            q_scale[:num_tokens, ...],
        ]
        if not k_cache_written:
            indexer._update_k_cache(
                indexer_intermediates[1], indexer_intermediates[2], attn_metadata
            )
    else:
        indexer_intermediates = None
    if mla.apply_rotary_emb:
        assert position_ids is not None
        k_pe = mla.apply_rope(q, k_pe, position_ids)
    forward_generation_sparse_attn(
        mla,
        q,
        compressed_kv,
        k_pe,
        attn_metadata,
        output[:num_tokens, :],
        latent_cache=latent_cache,
        position_ids=position_ids,
        indexer_intermediates=indexer_intermediates,
    )
    if indexer is not None:
        indexer.maybe_join_prev_topk_copy()
    mla.mqa.prefetch_next_sparse_history(attn_metadata)


class FusedProjectionDSAHooks(DSAHooks):
    """``DSAHooks`` whose generation-step forward fuses the attention-side small kernels where exact.

    Model layers register with the model config, so ``MLA.forward`` dispatches through ``forward_custom_op``
    (``trtllm::mla_dsa_proj`` + ``mla_dsa_attn_inplace``, the split ``torch.compile`` needs). Outside
    ``torch.compile`` and a breakable CUDA-graph capture those ops only call ``forward_dsa_proj`` and
    ``_forward_dsa_attn``, so where the fused path applies this runs it directly instead.
    """

    def forward_custom_op(
        self, mla, hidden_states, position_ids, attn_output, latent_cache_gen
    ) -> bool:
        if not is_torch_compiling() and _current_capture.get() is None:
            attn_metadata, _ = _extract_extra_attrs(mla.layer_idx_str)
            if _applies(mla, attn_metadata):
                self.forward(mla, position_ids, hidden_states, attn_metadata, attn_output)
                return True
        return super().forward_custom_op(
            mla, hidden_states, position_ids, attn_output, latent_cache_gen
        )

    def forward(self, mla, position_ids, hidden_states, attn_metadata, attn_output) -> None:
        if not _applies(mla, attn_metadata):
            forward_sparse_attn(mla, position_ids, hidden_states, attn_metadata, attn_output)
            return
        mla.mqa.prepare_sparse_write(attn_metadata)
        proj_outputs, k_cache_written = _forward_dsa_proj_fused(
            mla, position_ids, hidden_states, attn_metadata
        )
        q, compressed_kv, k_pe, latent_cache = proj_outputs[:4]
        _forward_dsa_attn_generation(
            mla,
            q,
            compressed_kv,
            k_pe,
            latent_cache,
            proj_outputs[4:],
            position_ids,
            attn_metadata,
            attn_output[0],
            k_cache_written,
        )


def enable_fused_dsa_projection(model: torch.nn.Module) -> int:
    """Switch every DSA MLA module of ``model`` (MTP layers included) to ``FusedProjectionDSAHooks``; returns how
    many modules were switched. The static checks (``_static_ok``) run at the first forward, once weights are on the
    device."""
    count = 0
    for module in model.modules():
        hooks = getattr(module, "sparse_attn_hooks", None)
        if type(hooks) is not DSAHooks:
            continue
        hooks.__class__ = FusedProjectionDSAHooks
        count += 1
    return count


__all__ = ["FusedProjectionDSAHooks", "enable_fused_dsa_projection"]
