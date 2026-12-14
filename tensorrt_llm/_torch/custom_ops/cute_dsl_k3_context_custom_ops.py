# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import math
import os
from dataclasses import dataclass
from typing import ClassVar, Optional, Tuple

import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

IS_K3_CONTEXT_FMHA_AVAILABLE = False
K3_CONTEXT_FMHA_IMPORT_ERROR: Optional[ImportError] = None


@dataclass(frozen=True)
class K3ContextFmhaKnobs:
    """Opt-in A/B knobs of the K3 context FMHA (all default off = the production kernel).

    Classes vs the gates-off kernel: [bit-exact] same output bits; [lossless] same math in a
    different accumulation order, not bit-exact; [approx] an approximation.

    TRTLLM_K3_CTX_FMHA_PERSISTENT=1            [bit-exact] persistent tile scheduler
    TRTLLM_K3_CTX_FMHA_SKIP_CORRECTION=1       [approx] skip O rescale below a max increase of 8 (log2);
                                               changes the FP8 P pre-scale from 2^8 to 2^0
    TRTLLM_K3_CTX_FMHA_EX2_EMULATION=1         [approx] polynomial exp2 for part of each row
    TRTLLM_K3_CTX_FMHA_KV_STAGE=<n>            [bit-exact] K/V shared-memory stages (default 6)
    TRTLLM_K3_CTX_FMHA_REGS=<s>,<c>,<o>        [bit-exact] softmax/correction/other register split
                                               (default 192,96,32)
    TRTLLM_K3_CTX_FMHA_MMA_TILER=<m>,<n>       [lossless] MMA tiler (default 128,128)
    TRTLLM_K3_CTX_FMHA_CORR_DOUBLE_BUFFER=1    [bit-exact] double-buffered correction rescale
    TRTLLM_K3_CTX_FMHA_NO_SEQ_BARRIER=1        [bit-exact] no softmax0/softmax1 exp sequence barrier
    TRTLLM_K3_CTX_FMHA_SPLIT_KV=<n>|auto       [lossless] split each non-causal partition's KV range over
                                               n >= 2 CTAs (FP16 partials + merge kernel); unset, 0 or 1 =
                                               off. Reserves a persistent SPLIT_KV_MAX_MB workspace per
                                               GPU at the first op call.
    TRTLLM_K3_CTX_FMHA_SPLIT_KV_MIN_KV=<n>     minimum KV tokens per split for auto (default 4096)
    TRTLLM_K3_CTX_FMHA_SPLIT_KV_MAX_MB=<n>     split-KV workspace in MiB (default 512; at most 4096, so
                                               each workspace tensor has < 2^31 elements); 0 = no splits
    TRTLLM_K3_CTX_FMHA_TVM_FFI=1               [bit-exact] compile with TVM-FFI (torch tensors passed
                                               natively, less host time per launch)
    """

    is_persistent: bool = False
    enable_skip_correction: bool = False
    enable_ex2_emulation: bool = False
    kv_stage: Optional[int] = None
    num_regs: Optional[Tuple[int, int, int]] = None
    mma_tiler: Tuple[int, int] = (128, 128)
    correction_double_buffer: bool = False
    sequence_barrier: bool = True
    # 0 = off, -1 = auto, n >= 2 = fixed split count.
    split_kv: int = 0
    split_kv_min_kv: int = 4096
    split_kv_max_mb: int = 512
    tvm_ffi: bool = False

    def kernel_key(self) -> tuple:
        """Fields that change the compiled kernel."""
        return (
            self.is_persistent,
            self.enable_skip_correction,
            self.enable_ex2_emulation,
            self.kv_stage,
            self.num_regs,
            self.mma_tiler,
            self.correction_double_buffer,
            self.sequence_barrier,
            self.tvm_ffi,
        )


_DEFAULT_K3_CONTEXT_FMHA_KNOBS = K3ContextFmhaKnobs()


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _env_ints(name: str, count: int) -> Optional[Tuple[int, ...]]:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    parts = tuple(int(x) for x in value.split(","))
    if len(parts) != count:
        raise ValueError(f"{name} needs {count} comma-separated integers, got {value!r}")
    return parts


def _env_uint(name: str, default: int, maximum: Optional[int] = None) -> int:
    """Non-negative integer gate (``default`` when unset or empty); anything else raises."""
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    if not (value.isascii() and value.isdigit()) or (maximum is not None and int(value) > maximum):
        expected = "a non-negative integer" if maximum is None else f"an integer in [0, {maximum}]"
        raise ValueError(f"{name} must be {expected}, got {value!r}.")
    return int(value)


def _env_split_kv() -> int:
    """TRTLLM_K3_CTX_FMHA_SPLIT_KV: unset, 0 or 1 -> 0 (off); ``auto`` -> -1; n >= 2 -> n."""
    name = "TRTLLM_K3_CTX_FMHA_SPLIT_KV"
    value = os.environ.get(name, "").strip().lower()
    if value == "auto":
        return -1
    if value and not (value.isascii() and value.isdigit()):
        raise ValueError(f"{name} must be 'auto' or a non-negative integer, got {value!r}.")
    splits = int(value or 0)
    # One split is the unsplit kernel.
    return splits if splits > 1 else 0


# Every TRTLLM_K3_CTX_FMHA_* variable this build reads. Reading the gates rejects any other one,
# so a gate this build does not have is never silently ignored.
_K3_CONTEXT_FMHA_GATES = frozenset(
    f"TRTLLM_K3_CTX_FMHA_{name}"
    for name in (
        "PERSISTENT",
        "SKIP_CORRECTION",
        "EX2_EMULATION",
        "KV_STAGE",
        "REGS",
        "MMA_TILER",
        "CORR_DOUBLE_BUFFER",
        "NO_SEQ_BARRIER",
        "SPLIT_KV",
        "SPLIT_KV_MIN_KV",
        "SPLIT_KV_MAX_MB",
        "TVM_FFI",
    )
)


@functools.lru_cache(maxsize=1)
def k3_context_fmha_knobs() -> K3ContextFmhaKnobs:
    """Read the TRTLLM_K3_CTX_FMHA_* knobs once (``k3_context_fmha_knobs.cache_clear()`` re-reads)."""
    unknown = sorted(
        name
        for name in os.environ
        if name.startswith("TRTLLM_K3_CTX_FMHA_") and name not in _K3_CONTEXT_FMHA_GATES
    )
    if unknown:
        raise ValueError(
            f"{', '.join(unknown)}: not a TRTLLM_K3_CTX_FMHA_* gate of this build; unset it."
        )
    kv_stage = _env_ints("TRTLLM_K3_CTX_FMHA_KV_STAGE", 1)
    return K3ContextFmhaKnobs(
        is_persistent=_env_flag("TRTLLM_K3_CTX_FMHA_PERSISTENT"),
        enable_skip_correction=_env_flag("TRTLLM_K3_CTX_FMHA_SKIP_CORRECTION"),
        enable_ex2_emulation=_env_flag("TRTLLM_K3_CTX_FMHA_EX2_EMULATION"),
        kv_stage=kv_stage[0] if kv_stage else None,
        num_regs=_env_ints("TRTLLM_K3_CTX_FMHA_REGS", 3),
        mma_tiler=_env_ints("TRTLLM_K3_CTX_FMHA_MMA_TILER", 2) or (128, 128),
        correction_double_buffer=_env_flag("TRTLLM_K3_CTX_FMHA_CORR_DOUBLE_BUFFER"),
        sequence_barrier=not _env_flag("TRTLLM_K3_CTX_FMHA_NO_SEQ_BARRIER"),
        split_kv=_env_split_kv(),
        split_kv_min_kv=_env_uint("TRTLLM_K3_CTX_FMHA_SPLIT_KV_MIN_KV", 4096),
        split_kv_max_mb=_env_uint("TRTLLM_K3_CTX_FMHA_SPLIT_KV_MAX_MB", 512, 4096),
        tvm_ffi=_env_flag("TRTLLM_K3_CTX_FMHA_TVM_FFI"),
    )


try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch
    from cutlass.cute.runtime import from_dlpack
    from cutlass.cute.typing import Float32, Int32

    from tensorrt_llm._torch.cute_dsl_kernels.rubin import k3_context_fmha_helpers as fmha_utils
    from tensorrt_llm._torch.cute_dsl_kernels.rubin.k3_context_fmha import (
        RubinFusedMultiHeadAttentionForward,
    )

    IS_K3_CONTEXT_FMHA_AVAILABLE = bool(
        getattr(
            RubinFusedMultiHeadAttentionForward,
            "supports_split_k_epilogue_merge",
            False,
        )
    )
except ImportError as error:
    K3_CONTEXT_FMHA_IMPORT_ERROR = error


if IS_K3_CONTEXT_FMHA_AVAILABLE:
    import triton
    import triton.language as tl

    # The split kernels compile once per head count (and cu_kv dtype), at the first op call (see
    # _prepare_split_kv). Nothing that varies between served calls may specialize them: the
    # split count, the batch size, and the 16-byte alignment of the metadata rows (the chunked
    # prefill passes rows of its [loops, requests] cu_kv / merge-op tables, which start at
    # 8-byte multiples). The data pointers keep their 16-byte alignment specialization (vector
    # access): the workspace always has it, and so do the served Q / output / stats.
    @triton.jit(do_not_specialize=["cu_q_ptr", "cu_kv_ptr", "batch_size", "splits"])
    def _k3_split_kv_setup_kernel(
        q_ptr,
        q_part_ptr,
        cu_q_ptr,
        cu_kv_ptr,
        cu_q_part_ptr,
        cu_kv_part_ptr,
        op_part_ptr,
        batch_size,
        splits,
        ROW_WORDS: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_WORDS: tl.constexpr,
    ):
        """Build the split-KV virtual batch of request r (one launch for the whole partition).

        Virtual request r * splits + j gets its own copy of request r's Q rows (rows
        splits * cu_q[r] + j * n_r + i), KV tiles [tiles * j // splits, tiles * (j + 1) // splits)
        of request r (consecutive pieces stay contiguous, so the cumulative KV offsets stay valid)
        and merge op 2 (write a fresh partial).
        """
        # grid = (row blocks, requests): the row-block count can exceed the 65535 limit of grid y.
        blk = tl.program_id(0)
        r = tl.program_id(1)
        q0 = tl.load(cu_q_ptr + r).to(tl.int64)
        n_r = tl.load(cu_q_ptr + r + 1).to(tl.int64) - q0
        kv0 = tl.load(cu_kv_ptr + r).to(tl.int64)
        kv_len = tl.load(cu_kv_ptr + r + 1).to(tl.int64) - kv0
        if blk == 0:
            tiles = (kv_len + 127) // 128
            for j in range(splits):
                lo = tl.minimum((tiles * j // splits) * 128, kv_len)
                tl.store(cu_kv_part_ptr + r * splits + j, kv0 + lo)
                tl.store(cu_q_part_ptr + r * splits + j, (splits * q0 + j * n_r).to(tl.int32))
                tl.store(op_part_ptr + r * splits + j, 2)
            if r == batch_size - 1:
                tl.store(cu_kv_part_ptr + batch_size * splits, kv0 + kv_len)
                tl.store(cu_q_part_ptr + batch_size * splits, (splits * (q0 + n_r)).to(tl.int32))
        rows = blk * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        # Requests without KV in this partition keep no Q copy (the FMHA skips them).
        row_ok = (rows < n_r) & (kv_len > 0)
        for w0 in tl.static_range(0, ROW_WORDS, BLOCK_WORDS):
            words = w0 + tl.arange(0, BLOCK_WORDS)
            mask = row_ok[:, None] & (words < ROW_WORDS)[None, :]
            src = (q0 + rows)[:, None] * ROW_WORDS + words[None, :]
            vals = tl.load(q_ptr + src, mask=mask)
            for j in range(splits):
                dst = (splits * q0 + j * n_r + rows)[:, None] * ROW_WORDS + words[None, :]
                tl.store(q_part_ptr + dst, vals, mask=mask)

    @triton.jit(do_not_specialize=["cu_q_ptr", "op_ptr", "splits"])
    def _k3_split_kv_merge_kernel(
        o_part_ptr,
        st_part_ptr,
        out_ptr,
        stats_ptr,
        cu_q_ptr,
        cu_kv_part_ptr,
        op_ptr,
        splits,
        NUM_HEADS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Merge the FP16 per-split partial outputs of BLOCK_ROWS rows of request r into output/stats.

        Same merge semantics as the kernel epilogue: stats are (max, sum) in natural-log
        units of the scaled scores; op 0 skips, 1 merges with the old output/stats, 2 writes.
        Rows of requests without KV stay untouched, as in the unsplit kernel.
        """
        # grid = (row blocks, requests): the row-block count can exceed the 65535 limit of grid y.
        blk = tl.program_id(0)
        r = tl.program_id(1)
        op = tl.load(op_ptr + r)
        kv_total = tl.load(cu_kv_part_ptr + (r + 1) * splits) - tl.load(cu_kv_part_ptr + r * splits)
        q0 = tl.load(cu_q_ptr + r).to(tl.int64)
        n_r = tl.load(cu_q_ptr + r + 1).to(tl.int64) - q0
        if (op != 0) & (kv_total > 0) & (blk * BLOCK_ROWS < n_r):
            # One (row, head) pair per lane row of the tile.
            pairs = tl.arange(0, BLOCK_ROWS * BLOCK_H)
            i = blk * BLOCK_ROWS + pairs // BLOCK_H
            heads = pairs % BLOCK_H
            hmask = (heads < NUM_HEADS) & (i < n_r)
            dims = tl.arange(0, HEAD_DIM)
            omask = hmask[:, None] & (dims < HEAD_DIM)[None, :]
            row = (q0 + i) * NUM_HEADS + heads
            m_run = tl.full((BLOCK_ROWS * BLOCK_H,), -float("inf"), tl.float32)
            l_run = tl.zeros((BLOCK_ROWS * BLOCK_H,), tl.float32)
            acc = tl.zeros((BLOCK_ROWS * BLOCK_H, HEAD_DIM), tl.float32)
            if op == 1:
                m_run = tl.load(stats_ptr + row * 2, mask=hmask, other=0.0)
                l_run = tl.load(stats_ptr + row * 2 + 1, mask=hmask, other=1.0)
                old = tl.load(
                    out_ptr + row[:, None] * HEAD_DIM + dims[None, :], mask=omask, other=0.0
                )
                acc = old.to(tl.float32) * l_run[:, None]
            for j in range(splits):
                e = r * splits + j
                kv_len = tl.load(cu_kv_part_ptr + e + 1) - tl.load(cu_kv_part_ptr + e)
                valid = kv_len > 0
                prow = (splits * q0 + j * n_r + i) * NUM_HEADS + heads
                pmask = hmask & valid
                m_j = tl.load(st_part_ptr + prow * 2, mask=pmask, other=-float("inf"))
                l_j = tl.load(st_part_ptr + prow * 2 + 1, mask=pmask, other=0.0)
                o_j = tl.load(
                    o_part_ptr + prow[:, None] * HEAD_DIM + dims[None, :],
                    mask=pmask[:, None] & omask,
                    other=0.0,
                ).to(tl.float32)
                m_new = tl.maximum(m_run, m_j)
                a = tl.where(m_run == m_new, 1.0, tl.exp(m_run - m_new))
                b = tl.where(pmask & (m_j == m_new), 1.0, tl.exp(m_j - m_new))
                b = tl.where(pmask, b, 0.0)
                acc = acc * a[:, None] + o_j * (l_j * b)[:, None]
                l_run = l_run * a + l_j * b
                m_run = m_new
            res = acc / l_run[:, None]
            tl.store(
                out_ptr + row[:, None] * HEAD_DIM + dims[None, :],
                res.to(out_ptr.dtype.element_ty),
                mask=omask,
            )
            tl.store(stats_ptr + row * 2, m_run, mask=hmask)
            tl.store(stats_ptr + row * 2 + 1, l_run, mask=hmask)

    # Split-KV workspace bytes beyond the per-split rows: six 256-byte aligned buffers plus the
    # closing cu_kv (int64) and cu_q (int32) entries.
    _SPLIT_KV_FIXED_BYTES = 6 * 256 + 8 + 4
    # Split-KV metadata bytes per split and request: cu_kv (int64), merge op (int64), cu_q (int32).
    _SPLIT_KV_META_BYTES = 8 + 8 + 4

    class CuteDSLK3ContextFmhaRunner:
        """Compile and launch the Rubin FP8 split-K context FMHA."""

        kernel_cache: ClassVar[dict] = {}
        _num_sms: ClassVar[Optional[int]] = None
        # CUDA grid z limit. The non-persistent kernel launches one grid z slice per request,
        # so a split partition's virtual batch (requests x splits) must stay within it.
        _max_grid_z: ClassVar[int] = 65535
        # Split-KV state per device index: the persistent workspace, the stream that used it
        # last, and per head count the knobs it was prepared for (_prepare_split_kv).
        _split_kv_workspaces: ClassVar[dict] = {}
        _split_kv_streams: ClassVar[dict] = {}
        _split_kv_ready: ClassVar[dict] = {}

        @classmethod
        def _kv_splits(
            cls,
            knobs: "K3ContextFmhaKnobs",
            num_tokens_q: int,
            num_heads: int,
            head_dim: int,
            num_tokens_kv: int,
            max_q_len: int,
            max_kv_len: int,
            batch_size: int,
        ) -> int:
            """KV splits per (request, Q tile, head) of one non-causal partition (1 = unsplit)."""
            # The virtual batch must fit the workspace: per split a Q copy, an FP16 partial
            # output and stats for every Q row, plus its metadata (_split_kv_layout).
            split_bytes = (
                num_tokens_q * num_heads * (head_dim + 128 * 2 + 2 * 4)
                + batch_size * _SPLIT_KV_META_BYTES
            )
            by_mem = max((knobs.split_kv_max_mb << 20) - _SPLIT_KV_FIXED_BYTES, 0) // max(
                split_bytes, 1
            )
            # The persistent kernel folds the virtual batch into a linear work index instead.
            by_grid = by_mem if knobs.is_persistent else cls._max_grid_z // max(batch_size, 1)
            limit = min(by_mem, by_grid)
            if knobs.split_kv > 0:
                splits = min(knobs.split_kv, limit)
            else:
                if cls._num_sms is None:
                    cls._num_sms = torch.cuda.get_device_properties(
                        torch.cuda.current_device()
                    ).multi_processor_count
                # Chunked prefill fills its KV buffer request by request, so a partition holds
                # about num_tokens_kv / max_kv_len requests' worth of KV. Split only when that
                # leaves most SMs idle, then size the splits so the longest request alone fills
                # one wave (shorter requests' pieces fill the gaps).
                q_ctas = math.ceil(max_q_len / 256) * num_heads
                if num_tokens_kv * q_ctas >= 0.9 * cls._num_sms * max(max_kv_len, 1):
                    return 1
                by_fill = cls._num_sms // max(q_ctas, 1)
                by_len = max_kv_len // max(knobs.split_kv_min_kv, 128)
                splits = min(by_fill, by_len, limit, 16)
            # Below two splits (a cap binds), the unsplit kernel runs.
            return splits if splits > 1 else 1

        @staticmethod
        def _split_kv_layout(
            num_tokens_q: int,
            num_heads: int,
            head_dim: int,
            q_dtype: torch.dtype,
            batch_size: int,
            splits: int,
        ) -> tuple:
            """(name, dtype, shape) of each buffer of the split-KV virtual batch."""
            num_rows = splits * num_tokens_q
            num_virtual = batch_size * splits
            return (
                ("o_part", torch.float16, (num_rows, num_heads, 128)),
                ("st_part", torch.float32, (num_rows, num_heads, 2)),
                ("q_part", q_dtype, (num_rows, num_heads, head_dim)),
                ("cu_kv_part", torch.int64, (num_virtual + 1,)),
                ("op_part", torch.int64, (num_virtual,)),
                ("cu_q_part", torch.int32, (num_virtual + 1,)),
            )

        @classmethod
        def _split_kv_workspace(cls, device: int, knobs: "K3ContextFmhaKnobs") -> torch.Tensor:
            """The persistent SPLIT_KV_MAX_MB workspace of ``device`` (replaced if the cap changes)."""
            nbytes = knobs.split_kv_max_mb << 20
            workspace = cls._split_kv_workspaces.get(device)
            if workspace is None or workspace.numel() != nbytes:
                last_stream = cls._split_kv_streams.get(device)
                if workspace is not None and last_stream is not None:
                    # Work queued on the stream that used it last may still read the old buffer.
                    workspace.record_stream(last_stream)
                workspace = torch.empty(
                    nbytes, dtype=torch.uint8, device=torch.device("cuda", device)
                )
                cls._split_kv_workspaces[device] = workspace
            return workspace

        @classmethod
        def _prepare_split_kv(cls, q: torch.Tensor, knobs: "K3ContextFmhaKnobs") -> None:
            """Reserve the split-KV workspace and compile the split path (once per device, heads, gates).

            Runs inside the first op call. In the engine that is the split-K context warmup of
            the first context forward (mla.py), which runs before the KV cache is sized: the
            memory profiling counts the workspace, and no split-path kernel compiles while
            serving. A forced 2-way split of a one-token dummy partition per cu_kv dtype
            compiles exactly the served variants: the FP16-output FMHA, and the Triton setup
            and merge kernels, which do not specialize on anything else that varies per call.
            """
            device, num_heads = q.get_device(), q.shape[1]
            if cls._split_kv_ready.get((device, num_heads)) is knobs:
                return
            if torch.cuda.is_current_stream_capturing():
                # Keep the dummy launches out of the graph; the next eager call prepares.
                return
            cls._split_kv_workspace(device, knobs)
            if knobs.split_kv_max_mb > 0:
                # Two KV tiles: both pieces of the 2-way split hold keys. Device-side
                # metadata (arange/full), so preparing needs no host sync either.
                kv_tokens = 256
                zeros = functools.partial(torch.zeros, dtype=q.dtype, device=q.device)
                k_nope, v = zeros((kv_tokens, num_heads, 128)), zeros((kv_tokens, num_heads, 128))
                cu_q = torch.arange(2, dtype=torch.int32, device=q.device)
                for cu_kv_dtype in (torch.int32, torch.int64):
                    cls._run_split_kv(
                        zeros((1, num_heads, q.shape[2])),
                        k_nope,
                        zeros((kv_tokens, 1, 64)),
                        v,
                        torch.empty((1, num_heads, 128), dtype=torch.bfloat16, device=q.device),
                        cu_q,
                        torch.arange(2, dtype=cu_kv_dtype, device=q.device) * kv_tokens,
                        torch.empty((1, num_heads, 2), dtype=torch.float32, device=q.device),
                        torch.full((1,), 2, dtype=torch.int64, device=q.device),
                        1,
                        kv_tokens,
                        1.0,
                        2,
                        knobs,
                    )
            cls._split_kv_ready[(device, num_heads)] = knobs

        @classmethod
        def run(
            cls,
            q: torch.Tensor,
            k_nope: torch.Tensor,
            k_pe: torch.Tensor,
            v: torch.Tensor,
            output: torch.Tensor,
            cu_q_seqlens: torch.Tensor,
            cu_kv_seqlens: torch.Tensor,
            merge_stats: torch.Tensor,
            merge_op: torch.Tensor,
            max_q_len: int,
            max_kv_len: int,
            softmax_scale: float,
            is_causal: bool,
        ) -> None:
            knobs = k3_context_fmha_knobs()
            if knobs.split_kv:
                cls._prepare_split_kv(q, knobs)
            if knobs.split_kv and not is_causal:
                splits = cls._kv_splits(
                    knobs, *q.shape, k_nope.shape[0], max_q_len, max_kv_len, merge_op.numel()
                )
                if splits > 1:
                    cls._run_split_kv(
                        q,
                        k_nope,
                        k_pe,
                        v,
                        output,
                        cu_q_seqlens,
                        cu_kv_seqlens,
                        merge_stats,
                        merge_op,
                        max_q_len,
                        max_kv_len,
                        softmax_scale,
                        splits,
                        knobs,
                    )
                    return
            cls._launch(
                q,
                k_nope,
                k_pe,
                v,
                output,
                cu_q_seqlens,
                cu_kv_seqlens,
                merge_stats,
                merge_op,
                max_q_len,
                max_kv_len,
                softmax_scale,
                is_causal,
                knobs,
            )

        @classmethod
        def _run_split_kv(
            cls,
            q: torch.Tensor,
            k_nope: torch.Tensor,
            k_pe: torch.Tensor,
            v: torch.Tensor,
            output: torch.Tensor,
            cu_q_seqlens: torch.Tensor,
            cu_kv_seqlens: torch.Tensor,
            merge_stats: torch.Tensor,
            merge_op: torch.Tensor,
            max_q_len: int,
            max_kv_len: int,
            softmax_scale: float,
            splits: int,
            knobs: "K3ContextFmhaKnobs",
        ) -> None:
            """Split every request's KV range into ``splits`` tile-aligned pieces.

            Piece j of request r becomes virtual request r * splits + j: its own copy of the
            request's Q rows, its KV sub-range (consecutive pieces stay contiguous in K/V),
            and FP16 partial output + stats written fresh (merge op 2). A merge kernel then
            folds the pieces into ``output``/``merge_stats`` with the original merge ops.
            """
            num_tokens_q, num_heads, head_dim = q.shape
            batch_size = merge_op.numel()
            layout = cls._split_kv_layout(
                num_tokens_q, num_heads, head_dim, q.dtype, batch_size, splits
            )
            spans, nbytes = [], 0
            for _, dtype, shape in layout:
                size = math.prod(shape) * dtype.itemsize
                spans.append((nbytes, size))
                nbytes += (size + 255) // 256 * 256
            if torch.cuda.is_current_stream_capturing():
                # A captured graph gets graph-private memory: replays must not share the
                # workspace with eager calls.
                workspace = torch.empty(nbytes, dtype=torch.uint8, device=q.device)
            else:
                # The persistent workspace that the memory profiling counted (_prepare_split_kv).
                device = q.get_device()
                workspace = cls._split_kv_workspace(device, knobs)
                stream = torch.cuda.current_stream()
                last_stream = cls._split_kv_streams.get(device)
                if last_stream is not None and last_stream != stream:
                    # Order this call after the work already queued on the last user's stream.
                    stream.wait_stream(last_stream)
                cls._split_kv_streams[device] = stream
            if nbytes > workspace.numel():
                raise RuntimeError(
                    f"K3 split-KV workspace overflow: {nbytes} bytes for {splits} splits, "
                    f"{workspace.numel()} reserved."
                )
            part = {
                name: workspace[offset : offset + size].view(dtype).view(shape)
                for (name, dtype, shape), (offset, size) in zip(layout, spans)
            }
            row_words = num_heads * head_dim // 4
            block_rows = 4
            _k3_split_kv_setup_kernel[(triton.cdiv(max(max_q_len, 1), block_rows), batch_size)](
                q.view(torch.int32),
                part["q_part"].view(torch.int32),
                cu_q_seqlens,
                cu_kv_seqlens,
                part["cu_q_part"],
                part["cu_kv_part"],
                part["op_part"],
                batch_size,
                splits,
                ROW_WORDS=row_words,
                BLOCK_ROWS=block_rows,
                BLOCK_WORDS=triton.next_power_of_2(min(row_words, 256)),
            )
            cls._launch(
                part["q_part"],
                k_nope,
                k_pe,
                v,
                part["o_part"],
                part["cu_q_part"],
                part["cu_kv_part"],
                part["st_part"],
                part["op_part"],
                max_q_len,
                max_kv_len,
                softmax_scale,
                False,
                knobs,
            )
            # One row (all heads) per program: the fastest merge shape measured (1-2 active
            # requests per partition, 2-16 splits).
            _k3_split_kv_merge_kernel[(max(max_q_len, 1), batch_size)](
                part["o_part"],
                part["st_part"],
                output,
                merge_stats,
                cu_q_seqlens,
                part["cu_kv_part"],
                merge_op,
                splits,
                NUM_HEADS=num_heads,
                BLOCK_H=triton.next_power_of_2(num_heads),
                BLOCK_ROWS=1,
                HEAD_DIM=128,
                num_warps=4,
            )

        @classmethod
        def _launch(
            cls,
            q: torch.Tensor,
            k_nope: torch.Tensor,
            k_pe: torch.Tensor,
            v: torch.Tensor,
            output: torch.Tensor,
            cu_q_seqlens: torch.Tensor,
            cu_kv_seqlens: torch.Tensor,
            merge_stats: torch.Tensor,
            merge_op: torch.Tensor,
            max_q_len: int,
            max_kv_len: int,
            softmax_scale: float,
            is_causal: bool,
            knobs: "K3ContextFmhaKnobs",
        ) -> None:
            num_tokens_q, num_heads, head_dim = q.shape
            num_tokens_kv = k_nope.shape[0]
            batch_size = merge_op.numel()

            q_5d = q.view(1, num_tokens_q, num_heads, 1, head_dim)
            k_nope_5d = k_nope.view(1, num_tokens_kv, num_heads, 1, 128)
            k_pe_5d = k_pe.view(1, num_tokens_kv, 1, 1, 64)
            v_5d = v.view(1, num_tokens_kv, num_heads, 1, 128)
            output_5d = output.view(1, num_tokens_q, num_heads, 1, 128)

            cache_key = (q.dtype, num_heads, is_causal, cu_kv_seqlens.dtype)
            if output.dtype != torch.bfloat16:
                cache_key += (output.dtype,)
            if knobs.kernel_key() != _DEFAULT_K3_CONTEXT_FMHA_KNOBS.kernel_key():
                cache_key += knobs.kernel_key()
            compiled_fmha = cls.kernel_cache.get(cache_key)
            problem_size = (
                batch_size,
                max_q_len,
                num_tokens_q,
                max_kv_len,
                num_heads,
                num_heads,
                192,
                128,
            )
            if knobs.tvm_ffi:
                # TVM-FFI launches on the current torch stream (environment stream).
                stream = None
            else:
                stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

            if compiled_fmha is None:
                logger.info(
                    "Compiling Rubin K3 FP8 context FMHA: split K=(128,64), epilogue merge, "
                    f"causal={is_causal}, output={output.dtype}, knobs={knobs.kernel_key()}"
                )
                mask_type = (
                    fmha_utils.MaskEnum.WINDOW_MASK
                    if is_causal
                    else fmha_utils.MaskEnum.RESIDUAL_MASK
                )
                fmha = RubinFusedMultiHeadAttentionForward(
                    cutlass.Float32,
                    cutlass.Float32,
                    knobs.mma_tiler,
                    (192, 128),
                    knobs.is_persistent,
                    mask_type,
                    knobs.enable_ex2_emulation,
                    knobs.enable_skip_correction,
                    use_tma_store=False,
                    split_k_dims=(128, 64),
                    kv_stage=knobs.kv_stage,
                    num_regs=knobs.num_regs,
                    allow_ex2_emulation=knobs.enable_ex2_emulation,
                    enable_correction_double_buffer=knobs.correction_double_buffer,
                    enable_sequence_barrier=knobs.sequence_barrier,
                )

                def as_dynamic_tensor(tensor: torch.Tensor, align: int = 16):
                    return from_dlpack(tensor, assumed_align=align).mark_layout_dynamic(
                        leading_dim=cutlass_torch.get_leading_dim(tensor)
                    )

                compiled_fmha = cute.compile(
                    fmha,
                    as_dynamic_tensor(q_5d),
                    as_dynamic_tensor(k_nope_5d),
                    as_dynamic_tensor(k_pe_5d),
                    as_dynamic_tensor(v_5d),
                    as_dynamic_tensor(output_5d),
                    problem_size,
                    as_dynamic_tensor(cu_q_seqlens, 4),
                    as_dynamic_tensor(cu_kv_seqlens, 4),
                    None,
                    None,
                    as_dynamic_tensor(merge_stats),
                    as_dynamic_tensor(merge_op, 8),
                    Float32(softmax_scale * math.log2(math.e)),
                    Float32(softmax_scale),
                    Float32(1.0),
                    None,
                    None,
                    Int32(0) if is_causal else None,
                    None,
                    None,
                    cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
                    if knobs.tvm_ffi
                    else stream,
                    False,
                    options="--opt-level=2 --ptxas-options '--uumn'"
                    + (" --enable-tvm-ffi" if knobs.tvm_ffi else ""),
                )
                cls.kernel_cache[cache_key] = compiled_fmha

            runtime_args = (
                q_5d,
                k_nope_5d,
                k_pe_5d,
                v_5d,
                output_5d,
                problem_size,
                cu_q_seqlens,
                cu_kv_seqlens,
                None,
                None,
                merge_stats,
                merge_op,
                softmax_scale * math.log2(math.e),
                softmax_scale,
                1.0,
                None,
                None,
                0 if is_causal else None,
                None,
                None,
            )
            if knobs.tvm_ffi:
                compiled_fmha(*runtime_args, False)
            else:
                compiled_fmha(*runtime_args, stream, False)

    def _validate_k3_context_fmha_inputs(
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        output: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        merge_stats: torch.Tensor,
        merge_op: torch.Tensor,
    ) -> None:
        if get_sm_version() != 107:
            raise ValueError("K3 context FMHA requires Rubin SM107.")
        if any(tensor.dtype != torch.float8_e4m3fn for tensor in (q, k_nope, k_pe, v)):
            raise ValueError("K3 context FMHA requires FP8 E4M3 Q/K/V inputs.")
        if output.dtype != torch.bfloat16:
            raise ValueError("K3 context FMHA requires BF16 output.")
        if q.dim() != 3 or q.shape[1] <= 0 or q.shape[2] != 192:
            raise ValueError(f"Expected q [T, H, 192] with H > 0, got {tuple(q.shape)}.")
        num_heads = q.shape[1]
        if k_nope.dim() != 3 or k_nope.shape[1:] != (num_heads, 128):
            raise ValueError(f"Expected k_nope [T, {num_heads}, 128], got {tuple(k_nope.shape)}.")
        if k_pe.dim() != 3 or k_pe.shape[1:] != (1, 64):
            raise ValueError(f"Expected k_pe [T, 1, 64], got {tuple(k_pe.shape)}.")
        if v.dim() != 3 or v.shape[1:] != (num_heads, 128):
            raise ValueError(f"Expected v [T, {num_heads}, 128], got {tuple(v.shape)}.")
        if output.shape != (q.shape[0], num_heads, 128):
            raise ValueError(
                f"Expected output {(q.shape[0], num_heads, 128)}, got {tuple(output.shape)}."
            )
        if merge_stats.shape != (q.shape[0], num_heads, 2):
            raise ValueError(
                f"Expected merge_stats {(q.shape[0], num_heads, 2)}, got {tuple(merge_stats.shape)}."
            )
        if merge_stats.dtype != torch.float32:
            raise ValueError("merge_stats must be float32.")
        if merge_op.dtype != torch.int64 or merge_op.dim() != 1:
            raise ValueError("merge_op must be a one-dimensional int64 tensor.")
        expected_cu_shape = (merge_op.numel() + 1,)
        for name, cu_seqlens, dtypes in (
            ("cu_q_seqlens", cu_q_seqlens, (torch.int32,)),
            ("cu_kv_seqlens", cu_kv_seqlens, (torch.int32, torch.int64)),
        ):
            if cu_seqlens.dtype not in dtypes or cu_seqlens.shape != expected_cu_shape:
                raise ValueError(
                    f"{name} must have dtype in {dtypes} and shape {expected_cu_shape}, got "
                    f"dtype={cu_seqlens.dtype}, shape={tuple(cu_seqlens.shape)}."
                )
        if k_nope.shape[0] != k_pe.shape[0] or k_nope.shape[0] != v.shape[0]:
            raise ValueError("K-nope, K-pe, and V token counts must match.")
        for name, tensor in (("k_nope", k_nope), ("v", v)):
            if tensor.stride()[1:] != (128, 1):
                raise ValueError(
                    f"{name} must have contiguous head dimensions, got stride {tensor.stride()}."
                )
        if k_pe.stride(2) != 1:
            raise ValueError(
                f"k_pe must have a contiguous head dimension, got stride {k_pe.stride()}."
            )
        for name, tensor in (
            ("q", q),
            ("output", output),
            ("merge_stats", merge_stats),
        ):
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous.")

    @torch.library.custom_op(
        "trtllm::cute_dsl_k3_context_fmha_rubin",
        mutates_args=("output", "merge_stats"),
        device_types="cuda",
    )
    def cute_dsl_k3_context_fmha_rubin(
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        output: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        merge_stats: torch.Tensor,
        merge_op: torch.Tensor,
        max_q_len: int,
        max_kv_len: int,
        softmax_scale: float,
        is_causal: bool,
    ) -> None:
        _validate_k3_context_fmha_inputs(
            q,
            k_nope,
            k_pe,
            v,
            output,
            cu_q_seqlens,
            cu_kv_seqlens,
            merge_stats,
            merge_op,
        )
        CuteDSLK3ContextFmhaRunner.run(
            q,
            k_nope,
            k_pe,
            v,
            output,
            cu_q_seqlens,
            cu_kv_seqlens,
            merge_stats,
            merge_op,
            max_q_len,
            max_kv_len,
            softmax_scale,
            is_causal,
        )

    @torch.library.register_fake("trtllm::cute_dsl_k3_context_fmha_rubin")
    def _(
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        output: torch.Tensor,
        cu_q_seqlens: torch.Tensor,
        cu_kv_seqlens: torch.Tensor,
        merge_stats: torch.Tensor,
        merge_op: torch.Tensor,
        max_q_len: int,
        max_kv_len: int,
        softmax_scale: float,
        is_causal: bool,
    ) -> None:
        return None
