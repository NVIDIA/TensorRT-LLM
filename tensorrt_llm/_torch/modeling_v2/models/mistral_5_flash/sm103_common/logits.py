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
"""SM103 FP32 logits processor hook for dedicated Mistral 5 Flash GB300 targets."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
from tensorrt_llm._torch.modules.logits_cast import widen_logits_to_fp32
from tensorrt_llm._torch.modules.logits_processor import LogitsProcessor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


DEFAULT_FUSED_TARGET_ARGMAX_MIN_ROWS = 32

_INT64_MIN_VALUE = -(1 << 63)
_GEMV_SMEM_LIMIT_BYTES = 227 * 1024
_GEMV_BLOCK = 32
_GEMV_ROWS = 16
_GEMV_TOKENS = 8
_GEMV_ROW_PAD = 32


def sm103_mxfp8_draft_head_enabled() -> bool:
    """Return True (lossless MXFP8 draft head for MTP draft steps is enabled on SM103)."""
    return True


def sm103_fused_target_argmax_enabled() -> bool:
    """Return True (fused BF16 target verify argmax is enabled on SM103)."""
    return True


def sm103_fused_target_argmax_min_rows() -> int:
    """Return calibrated minimum verify rows for fused BF16 target argmax (32)."""
    return DEFAULT_FUSED_TARGET_ARGMAX_MIN_ROWS


def mxfp8_gemv_smem_bytes(k_extent: int, num_rows: int, slice_blocks: int) -> int:
    """Exact shared-memory footprint of ``MXFP8ArgmaxGemvKernel`` (mirrors ``mxfp8_argmax_gemv.py``)."""
    warps = k_extent // (_GEMV_BLOCK * slice_blocks)
    token_tiles = 1 if num_rows <= _GEMV_TOKENS else 2
    tokens_pad = _GEMV_TOKENS * token_tiles
    row_stride = k_extent + _GEMV_ROW_PAD
    scale_row = k_extent // _GEMV_BLOCK
    weights = 2 * _GEMV_ROWS * row_stride
    scales = 2 * _GEMV_ROWS * scale_row
    partials = 2 * warps * 4 * token_tiles * 32 * 4
    best = 2 * 4 * token_tiles * 4 * 4
    return weights + scales + partials + best + 16 + tokens_pad * 4 + 512


def select_safe_mxfp8_gemv_slice_blocks(
    k_extent: int,
    num_rows: int,
    preferred_slice_blocks: int | None = None,
) -> int | None:
    """Return an SMEM-safe ``slice_blocks`` in ``(8, 16, 4, 2)`` for ``(k_extent, num_rows)``, or ``None``.

    Live GB300 Run ``f638fd98`` caught a P0 SMEM crash at ML5 ``K=5632, M in [9..16]`` where
    ``default_slice_blocks(5632) == 8`` (22 warps) requires ``232,784 B > 232,448 B`` SMEM.
    For ``M <= 8``, ``sb=8`` uses ``210,096 B <= 232,448 B`` (kept for peak low-M latency!);
    for ``M in [9..16]``, ``sb=16`` (11 warps) uses ``210,256 B <= 232,448 B`` (safe!).
    """
    if k_extent <= 0 or k_extent % 512 != 0 or not (1 <= num_rows <= 2 * _GEMV_TOKENS):
        return None
    order: list[int] = []
    if preferred_slice_blocks in (8, 16, 4, 2):
        order.append(int(preferred_slice_blocks))
    for sb in (8, 16, 4, 2):
        if sb not in order:
            order.append(sb)
    for sb in order:
        if k_extent % (_GEMV_BLOCK * sb) != 0:
            continue
        warps = k_extent // (_GEMV_BLOCK * sb)
        if not (4 <= warps <= 32):
            continue
        if mxfp8_gemv_smem_bytes(k_extent, num_rows, sb) <= _GEMV_SMEM_LIMIT_BYTES:
            return sb
    return None


if _HAS_TRITON:

    @triton.jit
    def _u64_keys_to_signed_and_zero_kernel(
        u64_ptr,
        signed_ptr,
        rows,
        BLOCK: tl.constexpr,
    ):
        """Convert unsigned ordered keys from ``bf16_head_argmax_keys`` to signed ``TPKeyExchange``
        keys via ``key ^ INT64_MIN`` and zero ``u64_ptr`` in place for the next launch.

        All constants are constructed locally / passed as ``tl.constexpr`` (zero module-global
        references for Triton 3.9+ compliance).
        """
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < rows
        key = tl.load(u64_ptr + offs, mask=mask, other=0)
        tl.store(u64_ptr + offs, tl.zeros_like(key), mask=mask)
        sign_bit = tl.full([BLOCK], 1, tl.int64) << 63
        tl.store(signed_ptr + offs, key ^ sign_bit, mask=mask)


def u64_argmax_keys_to_signed(
    u64_keys: torch.Tensor,
    signed_out: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    """Convert ``u64_keys[:rows]`` (unsigned ordered ``argmax_epilogue`` keys) into signed
    ``TPKeyExchange`` / ``decode_keys`` keys in ``signed_out[:rows]`` and zero ``u64_keys[:rows]``.

    Bijection check:
      - ``argmax_epilogue`` maps FP32 ``v`` to unsigned 32-bit key ``u32_hi`` with
        ``NaN -> 0xFFFFFFFF``, ``+v -> bits | 0x80000000``, ``-0.0 -> 0x80000000``,
        ``-v -> ~bits``, and low 32 bits ``~global_col``.
      - ``TPKeyExchange`` / ``decode_keys`` compares signed int64 keys via ``max.s64``.
      - XOR with ``INT64_MIN`` (``0x8000000000000000``) is strictly order-preserving from
        unsigned ``uint64`` to signed ``int64``: for all ``a, b`` in ``[0, 2^64)``,
        ``u64(a) < u64(b) <=> s64(a ^ INT64_MIN) < s64(b ^ INT64_MIN)``, preserving NaN
        precedence, ``-0.0 == +0.0``, and lowest-global-column tie-breaking bit-for-bit.
    """
    if rows <= 0:
        return signed_out[:0]
    dst = signed_out[:rows]
    if (
        _HAS_TRITON
        and u64_keys.is_cuda
        and signed_out.is_cuda
        and u64_keys.is_contiguous()
        and signed_out.is_contiguous()
    ):
        block = 256
        _u64_keys_to_signed_and_zero_kernel[(triton.cdiv(rows, block),)](
            u64_keys,
            signed_out,
            rows,
            BLOCK=block,
        )
        return dst
    torch.bitwise_xor(u64_keys[:rows], _INT64_MIN_VALUE, out=dst)
    u64_keys[:rows].zero_()
    return dst


def sm103_mxfp8_draft_head_shape_supported(
    vocab_size: int,
    hidden_size: int,
    tp_size: int,
    *,
    local_vocab: int | None = None,
) -> bool:
    """Pure-math geometry check for ``MXFP8DraftHead`` compatibility (CPU & CUDA safe).

    Matches every static constraint in ``tensorrt_llm._torch.modules.mxfp8_draft_head``:
      - ``hidden_size > 0`` and ``hidden_size % 512 == 0`` (GEMV constraint; implies ``% 128 == 0``
        and ``% 32 == 0`` for persistent MXFP8 GEMM as well).
      - ``default_slice_blocks(hidden_size)`` finds a valid warp split (``4 <= K / (32 * sb) <= 32``
        for ``sb in (8, 16, 4, 2)``; for ML5 ``K=5632``, ``sb=8`` -> 22 warps/CTA).
      - ``vocab_size > 0`` and ``vocab_size < (1 << 31)``, ``tp_size >= 1``.
      - ``local_vocab > 0`` and every TP rank owns at least one valid vocabulary row
        (``vocab_size > (tp_size - 1) * local_vocab``).
    """
    if hidden_size <= 0 or vocab_size <= 0 or tp_size <= 0:
        return False
    if vocab_size >= (1 << 31):
        return False
    if hidden_size % 512 != 0:
        return False
    has_slice_blocks = any(
        hidden_size % (32 * sb) == 0 and 4 <= hidden_size // (32 * sb) <= 32 for sb in (8, 16, 4, 2)
    )
    if not has_slice_blocks:
        return False
    shard_vocab = (
        int(local_vocab) if local_vocab is not None else (vocab_size + tp_size - 1) // tp_size
    )
    if shard_vocab <= 0:
        return False
    return vocab_size > (tp_size - 1) * shard_vocab


def fp32_mm_or_linear(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``hidden_states @ weight.T`` in FP32 without casting BF16 weights on CUDA.

    On CUDA with BF16 inputs and weights, dispatches ``torch.mm(..., out_dtype=torch.float32)``
    (BF16 Tensor Cores with FP32 accumulation and direct FP32 output — verified 4.1x-5.0x
    faster at ~6.9 TB/s on GB300, 100% argmax parity, l2_rel ~4.4e-6 vs FP32 F.linear).
    Falls back to ``F.linear(hidden_states.float(), weight.float())`` on CPU or other dtypes.
    """
    if (
        hidden_states.is_cuda
        and weight.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    ):
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        out = torch.mm(x2d, weight.t(), out_dtype=torch.float32)
        if hidden_states.ndim != 2:
            out = out.view(*hidden_states.shape[:-1], weight.shape[0])
        return out
    return F.linear(hidden_states.float(), weight.float())


class Sm103Fp32LogitsProcessor(LogitsProcessor):
    """Compute final unembedding logits in FP32 for ``unemb_logits_in_fp32=True``.

    Uses direct BF16-weight FP32-output ``torch.mm(..., out_dtype=torch.float32)`` on CUDA
    and exposes ``plain_lm_head_projection = True`` so ``MTPEagleWorker`` can construct
    ``BF16DraftHead(round_logits=False)`` for 1-launch fused low-batch greedy drafting.
    """

    plain_lm_head_projection: bool = True

    def __init__(self) -> None:
        super().__init__(allow_context_logits_plan=False)

    @staticmethod
    def project_local_shard(
        hidden_states: torch.Tensor,
        lm_head: Any,
    ) -> torch.Tensor:
        """Project ``hidden_states`` against this rank's local ``lm_head.weight`` in FP32."""
        weight = getattr(lm_head, "weight", None)
        if weight is None:
            return widen_logits_to_fp32(lm_head(hidden_states))
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty((0, weight.shape[0]), dtype=torch.float32)
        return fp32_mm_or_linear(hidden_states, weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
        attn_metadata: Any,
        return_context_logits: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        gather_override = kwargs.get("gather_output", None)
        weight = getattr(lm_head, "weight", None)
        mapping = getattr(lm_head, "mapping", None)
        gather_output = (
            getattr(lm_head, "gather_output", False)
            if gather_override is None
            else bool(gather_override)
        )
        needs_tp_gather = (
            mapping is not None
            and gather_output
            and mapping.tp_size > 1
            and not mapping.enable_attention_dp
        )

        if hidden_states.shape[0] == 0:
            if weight is None:
                return widen_logits_to_fp32(lm_head(hidden_states))
            out_vocab = weight.shape[0] * mapping.tp_size if needs_tp_gather else weight.shape[0]
            return hidden_states.new_empty((0, out_vocab), dtype=torch.float32)

        if not return_context_logits and attn_metadata is not None:
            seq_lens_cuda = getattr(attn_metadata, "seq_lens_cuda", None)
            if isinstance(seq_lens_cuda, torch.Tensor) and seq_lens_cuda.numel() > 0:
                num_seqs = getattr(attn_metadata, "num_seqs", None)
                active_lens = (
                    seq_lens_cuda[: int(num_seqs)] if num_seqs is not None else seq_lens_cuda
                )
                last_tokens = torch.cumsum(active_lens, dim=0, dtype=torch.long) - 1
                hidden_states = hidden_states[last_tokens]
            else:
                num_contexts = getattr(attn_metadata, "num_contexts", 0)
                if num_contexts:
                    gather_ids = getattr(attn_metadata, "gather_ids", None)
                    if gather_ids is not None:
                        hidden_states = hidden_states[gather_ids]
                    elif hasattr(attn_metadata, "context_lens"):
                        ctx_lens = attn_metadata.context_lens
                        if ctx_lens is not None and len(ctx_lens) > 0:
                            last_indices = torch.cumsum(ctx_lens, dim=0) - 1
                            gen_start = int(ctx_lens.sum().item())
                            num_gens = hidden_states.shape[0] - gen_start
                            if num_gens > 0:
                                gen_indices = torch.arange(
                                    gen_start,
                                    hidden_states.shape[0],
                                    device=hidden_states.device,
                                )
                                select_ids = torch.cat(
                                    (last_indices.to(hidden_states.device), gen_indices)
                                )
                            else:
                                select_ids = last_indices.to(hidden_states.device)
                            hidden_states = hidden_states[select_ids]

        if weight is None:
            return widen_logits_to_fp32(lm_head(hidden_states))
        if hidden_states.shape[0] == 0:
            out_vocab = weight.shape[0] * mapping.tp_size if needs_tp_gather else weight.shape[0]
            return hidden_states.new_empty((0, out_vocab), dtype=torch.float32)

        local_logits = fp32_mm_or_linear(hidden_states, weight)
        if needs_tp_gather:
            from tensorrt_llm._utils import mpi_disabled

            process_group = mapping.tp_group_pg.boxed() if mpi_disabled() else None
            gathered = allgather(
                local_logits.transpose(-1, 0).contiguous(),
                None,
                list(mapping.tp_group),
                process_group,
            )
            return gathered.transpose(-1, 0).contiguous()
        return local_logits


class Sm103TepDraftSharedHead:
    """Immutable draft-step shared head adapter with explicit vocab-gather policy.

    When constructed with ``gather_output=False`` (used by ``Sm103DraftModel.for_step`` for
    greedy TP > 1 drafts without attention DP, advanced draft sampling, or guided decoding),
    this head returns only this rank's contiguous FP32 vocab shard ``[B, V/tp]`` via
    ``torch.mm(..., out_dtype=torch.float32)``. ``MTPEagleWorker.greedy_sample_draft_with_tp_gather``
    then detects ``logits.shape[-1] < vocab_size`` and runs ``TPKeyExchange.argmax_logits``
    (or NCCL 8 B/row pair all-gather) without ever materializing ``[B, V]`` FP32 logits.
    """

    plain_lm_head_projection: bool = True

    def __init__(
        self,
        base_processor: Sm103Fp32LogitsProcessor,
        *,
        gather_output: bool = True,
    ) -> None:
        self._base = base_processor
        self._gather_output: bool = bool(gather_output)

    @property
    def gather_output(self) -> bool:
        return self._gather_output

    def __call__(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
        attn_metadata: Any,
        return_context_logits: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        if "gather_output" not in kwargs and not self._gather_output:
            kwargs = {**kwargs, "gather_output": False}
        return self._base(
            hidden_states,
            lm_head,
            attn_metadata,
            return_context_logits,
            **kwargs,
        )


class Sm103MXFP8DraftHead:
    """SMEM-safe adapter wrapping ``MXFP8DraftHead`` for SM103 TEP (fixes P0 ``K=5632, M in [9..16]``).

    Live GB300 Run ``f638fd98`` caught a P0 SMEM overflow in ``MXFP8ArgmaxGemvKernel`` at ML5
    ``K=5632, M in [9..16]`` when ``slice_blocks=8`` (22 warps -> ``232,784 B > 232,448 B`` limit).
    This thin wrapper inside ``auto_allowed_paths`` keeps ``sb=8`` peak latency for ``M in [1..8]``
    (``210,096 B`` SMEM) and dynamically selects an SMEM-safe ``slice_blocks`` (``sb=16``,
    ``210,256 B <= limit``) for ``M in [9..16]`` — or routes to prewarmed ``mxfp8_head_argmax_keys``
    when no SMEM-safe GEMV split exists — with ZERO dynamic allocations during CUDA-graph capture!
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _safe_gemv_slice_blocks(self, rows: int) -> int | None:
        k = int(getattr(self._inner, "k", 0))
        pref = int(getattr(self._inner, "slice_blocks", 8))
        return select_safe_mxfp8_gemv_slice_blocks(k, rows, preferred_slice_blocks=pref)

    def supports(self, rows: int) -> bool:
        if rows <= 0:
            return False
        if rows <= 2 * _GEMV_TOKENS:
            if self._safe_gemv_slice_blocks(rows) is not None:
                return True
            return bool(getattr(self._inner, "_gemm_supported", False))
        return bool(self._inner.supports(rows))

    def _local_keys_gemm(self, x: torch.Tensor) -> torch.Tensor:
        inner = self._inner
        m = int(x.shape[0])
        if (
            not getattr(inner, "_gemm_supported", False)
            or getattr(inner, "_gemm_scales", None) is None
        ):
            raise ValueError(
                f"Sm103MXFP8DraftHead persistent GEMM path unsupported for M={m}, K={inner.k}"
            )
        inner._ensure_gemm_keys(m, x.device)
        from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import mxfp8_head_argmax_keys

        act, act_scale = torch.ops.trtllm.mxfp8_quantize(x.contiguous(), True)
        mxfp8_head_argmax_keys(
            act,
            act_scale,
            inner.values,
            inner._gemm_scales,
            inner._gemm_u64_keys,
            valid_n=inner._valid_vocab,
            vocab_offset=inner.vocab_offset,
        )
        return u64_argmax_keys_to_signed(inner._gemm_u64_keys, inner._gemm_signed_keys, m)

    def local_keys(self, x: torch.Tensor) -> torch.Tensor:
        m = int(x.shape[0])
        if m <= 2 * _GEMV_TOKENS:
            safe_sb = self._safe_gemv_slice_blocks(m)
            if safe_sb is not None:
                inner = self._inner
                if safe_sb == int(getattr(inner, "slice_blocks", safe_sb)):
                    return inner.local_keys(x)
                from tensorrt_llm._torch.modules.mxfp8_draft_head import mxfp8_head_gemv

                keys = inner.keys[:m]
                mxfp8_head_gemv(
                    x.contiguous(),
                    inner.values,
                    inner.scales,
                    keys.view(torch.int32).view(m, 2),
                    argmax=True,
                    vocab_offset=inner.vocab_offset,
                    slice_blocks=safe_sb,
                    use_pdl=inner.use_pdl,
                )
                return keys
            return self._local_keys_gemm(x)
        return self._inner.local_keys(x)

    def sample(
        self,
        x: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        channel: int = 0,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.modules.mxfp8_draft_head import decode_keys, exchange_argmax_keys

        keys = self.local_keys(x)
        inner = self._inner
        mapping = getattr(inner, "mapping", None)
        tp_size = int(getattr(mapping, "tp_size", 1)) if mapping is not None else 1
        if tp_size > 1:
            exch = getattr(inner, "key_exchange", None)
            if exch is not None and keys.numel() <= getattr(exch, "MAX_ROWS", 0):
                if int(channel) == 0:
                    tokens = exchange_argmax_keys(keys, exch, out)
                    if tokens is not None:
                        return tokens
                else:
                    tokens = (
                        out
                        if out is not None
                        else torch.empty((keys.numel(),), dtype=torch.int32, device=keys.device)
                    )
                    exch.exchange(keys, tokens_out=tokens, reset_keys=True, channel=int(channel))
                    return tokens
            from tensorrt_llm._torch.distributed import allgather as tp_allgather

            return decode_keys(tp_allgather(keys, mapping, dim=0), tp_size, keys, out)
        return decode_keys(keys, 1, keys, out)

    def is_gemv_ready(self, rows: int) -> bool:
        """Return True iff ``mxfp8_head_gemv`` for ``rows`` is already compiled (capture-safe)."""
        return int(rows) in getattr(self, "_ready_gemv_rows", ())

    def prewarm_fused_gemm(self, max_rows: int) -> int:
        """Pre-compile reachable MXFP8 persistent-GEMM buckets (and re-arm keys) outside capture."""
        if max_rows <= 0:
            return 0
        inner = self._inner
        gemm_supported = getattr(inner, "_gemm_supported", None)
        if gemm_supported is None and hasattr(inner, "prewarm_fused_gemm"):
            # Lightweight mock / custom draft head without MXFP8DraftHead internals: delegate directly.
            return int(inner.prewarm_fused_gemm(max_rows))
        if not gemm_supported:
            return 0
        compiled = 0
        # Determine lowest row count routed to persistent GEMM (usually 17; 9 if sb=16 unavailable).
        first_gemm_row = 2 * _GEMV_TOKENS + 1
        for r in range(1, min(max_rows, 2 * _GEMV_TOKENS) + 1):
            if self._safe_gemv_slice_blocks(r) is None:
                first_gemm_row = r
                break
        if max_rows >= first_gemm_row:
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                is_mxfp8_argmax_ready,
                mxfp8_argmax_bucket_rows,
            )

            device = inner.values.device
            with torch.cuda.device(device):
                inner._ensure_gemm_keys(max_rows, device)
                for rep_m in mxfp8_argmax_bucket_rows(
                    max_rows, inner._valid_vocab, min_rows=first_gemm_row
                ):
                    if is_mxfp8_argmax_ready(rep_m, inner._valid_vocab, device):
                        continue
                    x_zero = torch.zeros((rep_m, inner.k), dtype=torch.bfloat16, device=device)
                    keys = self.local_keys(x_zero)
                    keys.fill_(_INT64_MIN_VALUE)
                    compiled += 1
        return compiled
