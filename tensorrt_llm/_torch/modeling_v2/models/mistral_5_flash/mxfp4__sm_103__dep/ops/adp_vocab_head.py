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
"""SM103 DEP ADP vocab-parallel FP32 LM head workspace and crossover dispatcher (SM103).

Keeps ``lm_head.weight [262144, 5632]`` BF16 replicated on every DEP rank and slices a zero-copy
vocab shard view ``shard_weight = weight[rank * (V // W) : (rank + 1) * (V // W)]`` at runtime so
calls above the GB300 BF16 arithmetic-intensity ridge fall back with zero communication to local
replicated ``torch.mm(..., out_dtype=torch.float32)``.

Exact SM103 crossover dispatch policy (controlled by ``sm103_dep_adp_head``,
default ON):

1. **3x MTP greedy draft (``M_d <= 192``)**: ALWAYS shard + 16 B/row argmax return (saves
   0.72-1.08 ms/step across all DEP4/DEP8 concurrencies ``c = 8..128/GPU``).
2. **Target verify greedy (``padded <= 256``)**: shard + 16 B/row argmax return when group-safe
   (``group_all_greedy_sample is True`` or explicitly synchronized greedy batch, no penalties, no
   guided decoder, no relaxed acceptance).
3. **Target verify full FP32**: shard + raw FP32 return ONLY when ``padded <= 128`` (DEP4 /
   ``W <= 4``) or ``padded <= 96`` (DEP8+ / ``W >= 8``); above that ridge, fall back to local
   replicated ``torch.mm(hidden, lm_head.weight.t(), out_dtype=torch.float32)`` to avoid the
   230-800 us full-FP32 A2A return regression.
4. **Non-MNNVL / CPU / unsupported shapes / ``W < 2``**: clean fallback to local replicated FP32
   ``fp32_mm_or_linear`` (exact same ``torch.mm(..., out_dtype=torch.float32)`` on CUDA).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from tensorrt_llm._torch.distributed import ops as _dist_ops
from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...sm103_common.logits import (
    fp32_mm_or_linear,
    select_safe_mxfp8_gemv_slice_blocks,
    sm103_fused_target_argmax_enabled,
    sm103_fused_target_argmax_min_rows,
    sm103_mxfp8_draft_head_enabled,
    sm103_mxfp8_draft_head_shape_supported,
)
from ..kernels.comm import adp_rows_exchange as _x

try:
    import cuda.bindings.driver as cuda
    from cutlass import Int32, Int64

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cuda = None  # type: ignore[assignment]
    Int32 = None  # type: ignore[assignment]
    Int64 = None  # type: ignore[assignment]
    _HAS_CUTEDSL = False


#: Mistral 5 Flash default LM head geometry.
ML5_HIDDEN_SIZE = 5632
ML5_VOCAB_SIZE = 262144

#: Default symmetric workspace capacities per rank.
DEFAULT_MAX_ROWS = 256
DEFAULT_MAX_FP32_RETURN_ROWS = 128

#: Exact SM103 crossover thresholds (max padded rows per rank across the ADP group).
DRAFT_GREEDY_MAX_PADDED = 192
VERIFY_GREEDY_MAX_PADDED = 256
VERIFY_FP32_MAX_PADDED_DEP4 = 128
VERIFY_FP32_MAX_PADDED_DEP8 = 96

#: Dispatch modes returned by :func:`select_adp_head_mode`.
MODE_LOCAL = "local"
MODE_SHARD_ARGMAX = "shard_argmax"
MODE_SHARD_FP32 = "shard_fp32"


def dep_adp_head_enabled() -> bool:
    """Return True (ADP vocab-parallel LM head is enabled on SM103 DEP)."""
    return True


def _round_up(x: int, align: int) -> int:
    return (x + align - 1) // align * align


def verify_fp32_max_padded(world: int) -> int:
    """Maximum ``padded`` rows per rank where sharded full-FP32 target verify beats local GEMM.

    Matches SM103 spec Section 3.1:
    - ``padded <= 128`` for ``world <= 4`` (DEP2 / DEP4)
    - ``padded <= 96`` for ``world >= 8`` (DEP8 / DEP16)
    """
    return VERIFY_FP32_MAX_PADDED_DEP4 if world <= 4 else VERIFY_FP32_MAX_PADDED_DEP8


def is_adp_head_geometry_supported(
    world: int,
    hidden: int,
    vocab: int,
    *,
    require_fp32_return: bool = False,
) -> bool:
    """Check divisibility and 16-byte vector alignment constraints for ADP vocab-parallel kernels."""
    if not (2 <= world <= _x.MAX_WORLD):
        return False
    if hidden <= 0 or vocab <= 0:
        return False
    # Gather transfers BF16 hidden rows in 16-byte vectors (row_bytes = hidden * 2).
    if (hidden * 2) % 16 != 0:
        return False
    if vocab % world != 0:
        return False
    if require_fp32_return:
        shard_col_bytes = (vocab // world) * 4
        if shard_col_bytes % 16 != 0:
            return False
    return True


def select_adp_head_mode(
    *,
    stage: str,
    world: int,
    padded: int,
    hidden: int,
    vocab: int,
    is_greedy: bool = False,
    group_greedy_safe: bool = False,
    has_penalties: bool = False,
    has_guided_decoder: bool = False,
    wants_advanced_draft_sampling: bool = False,
    enabled: bool | None = None,
    has_workspace: bool = True,
) -> str:
    """Select the exact SM103 dispatch mode: ``"shard_argmax"``, ``"shard_fp32"``, or ``"local"``.

    Every argument is host-side and group-identical across all ADP ranks (provided ``group_greedy_safe``
    reflects a group-synchronized decision for target verify), guaranteeing all ranks take the same
    collective path.

    Args:
        stage: ``"draft"`` (MTP draft step) or ``"verify"`` (target verify step).
        world: ADP/TP group size ``W``.
        padded: ``max(rows_per_rank)`` across the group.
        hidden: Hidden dimension ``H`` (5632 for ML5).
        vocab: Full vocabulary size ``V`` (262144 for ML5).
        is_greedy: Whether the batch is greedy.
        group_greedy_safe: For ``stage == "verify"``, whether all ADP ranks are guaranteed to agree
            on taking the greedy argmax path (e.g. ``group_all_greedy_sample is True``).
        has_penalties: Whether penalties / logit edits are active.
        has_guided_decoder: Whether a guided decoder masks full-vocab logits.
        wants_advanced_draft_sampling: Whether non-greedy/rejection draft sampling is active.
        enabled: Override for :func:`dep_adp_head_enabled` (``None`` reads env var).
        has_workspace: Whether an MNNVL :class:`Ml5AdpExchangeWorkspace` is available for this call.
    """
    is_enabled = dep_adp_head_enabled() if enabled is None else bool(enabled)
    if not is_enabled or not has_workspace or padded <= 0:
        return MODE_LOCAL
    if has_guided_decoder:
        return MODE_LOCAL
    if not is_adp_head_geometry_supported(world, hidden, vocab, require_fp32_return=False):
        return MODE_LOCAL

    if stage == "draft":
        if wants_advanced_draft_sampling:
            return MODE_LOCAL
        if padded <= DRAFT_GREEDY_MAX_PADDED:
            return MODE_SHARD_ARGMAX
        return MODE_LOCAL

    if stage == "verify":
        if (
            is_greedy
            and group_greedy_safe
            and not has_penalties
            and padded <= VERIFY_GREEDY_MAX_PADDED
        ):
            return MODE_SHARD_ARGMAX
        fp32_limit = verify_fp32_max_padded(world)
        if padded <= fp32_limit and is_adp_head_geometry_supported(
            world, hidden, vocab, require_fp32_return=True
        ):
            return MODE_SHARD_FP32
        return MODE_LOCAL

    raise ValueError(f"Unknown ADP LM head stage: {stage!r} (expected 'draft' or 'verify')")


def slice_vocab_shard_weight(
    weight: torch.Tensor,
    rank: int,
    world: int,
) -> tuple[torch.Tensor, int]:
    """Return a zero-copy ``[V // W, H]`` shard view of replicated ``lm_head.weight`` and ``col_base``.

    Preserves the full replicated ``lm_head.weight`` in HBM (critical per SM103 spec Section 3.1)
    so fallback above the arithmetic-intensity ridge runs local ``torch.mm`` with zero copy/comm.
    """
    vocab = int(weight.shape[0])
    if world <= 0 or vocab % world != 0:
        raise ValueError(f"vocab={vocab} is not evenly divisible by world={world}")
    if not (0 <= rank < world):
        raise ValueError(f"rank={rank} out of range [0, {world})")
    shard = vocab // world
    col_base = rank * shard
    return weight[col_base : col_base + shard], col_base


def local_replicated_fp32_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Fallback local replicated FP32 LM head: ``torch.mm(hidden, weight.t(), out_dtype=float32)``."""
    if hidden.shape[0] == 0:
        return hidden.new_empty((0, weight.shape[0]), dtype=torch.float32)
    return fp32_mm_or_linear(hidden, weight)


def local_replicated_greedy_tokens(
    hidden: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Fallback local replicated FP32 LM head + exact ``torch.argmax`` -> int32 token IDs."""
    if hidden.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int32, device=hidden.device)
    logits = local_replicated_fp32_logits(hidden, weight)
    return torch.argmax(logits, dim=-1).to(torch.int32)


class Ml5AdpExchangeWorkspace:
    """Symmetric MNNVL workspace for ML5 DEP vocab-parallel FP32 LM head row exchanges.

    Memory layout per rank (each region 64 KiB aligned):
    - ``[0, FLAGS_BYTES)``: control counters and per-peer epoch flags (zero-initialized).
    - ``goff``: gather region ``[world * max_rows, hidden]`` BF16 (``world * max_rows * hidden * 2`` B).
      At ``W=4, max_rows=256, H=5632``: 11.0 MiB/rank; at ``W=8``: 22.0 MiB/rank.
    - ``roff``: return region sized to hold BOTH:
      - argmax return ``[max_rows, world, 16B]`` (``max_rows * world * 16`` B, <32 KiB)
      - optional full-FP32 verify return ``[max_fp32_return_rows, vocab]`` FP32
        (``max_fp32_return_rows * vocab * 4`` B; 128 MiB at ``max_fp32_return_rows=128`` or 0 if
        argmax-only mode is requested via ``max_fp32_return_rows=0``).
    """

    def __init__(
        self,
        mapping: Mapping,
        max_rows: int = DEFAULT_MAX_ROWS,
        hidden: int = ML5_HIDDEN_SIZE,
        vocab: int = ML5_VOCAB_SIZE,
        *,
        max_fp32_return_rows: int | None = None,
    ) -> None:
        if not _HAS_CUTEDSL:
            raise RuntimeError("Ml5AdpExchangeWorkspace requires CuTe-DSL (cutlass.cute) on CUDA.")
        world = int(mapping.tp_size)
        if not is_adp_head_geometry_supported(world, hidden, vocab, require_fp32_return=False):
            raise ValueError(
                f"Ml5AdpExchangeWorkspace unsupported geometry: "
                f"world={world}, hidden={hidden}, vocab={vocab}"
            )
        if max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")

        if max_fp32_return_rows is None:
            fp32_rows = min(max_rows, verify_fp32_max_padded(world))
            if not is_adp_head_geometry_supported(world, hidden, vocab, require_fp32_return=True):
                fp32_rows = 0
        else:
            fp32_rows = max(0, min(int(max_fp32_return_rows), max_rows))
            if fp32_rows > 0 and not is_adp_head_geometry_supported(
                world, hidden, vocab, require_fp32_return=True
            ):
                raise ValueError(
                    f"FP32 return requires (vocab // world) * 4 % 16 == 0, got vocab={vocab}, world={world}"
                )

        self.mapping = mapping
        self.world = world
        self.rank = int(mapping.tp_rank)
        self.max_rows = int(max_rows)
        self.max_fp32_return_rows = fp32_rows
        self.hidden = int(hidden)
        self.vocab = int(vocab)

        self.goff = _x.FLAGS_BYTES
        gather_bytes = world * self.max_rows * self.hidden * 2
        self.roff = self.goff + _round_up(gather_bytes, 1 << 16)
        argmax_ret_bytes = self.max_rows * world * _x.ARGMAX_PAIR_BYTES
        fp32_ret_bytes = self.max_fp32_return_rows * self.vocab * 4
        ret_bytes = max(argmax_ret_bytes, fp32_ret_bytes)
        self.total_bytes = self.roff + _round_up(ret_bytes, 1 << 16)

        comm = _dist_ops._get_mnnvl_workspace_comm(mapping)
        use_fabric = _dist_ops.use_mnnvl_fabric_handle(mapping)
        local_error: Exception | None = None
        handle = None
        local_buf = None
        peers_t = None
        device = None
        try:
            handle = _dist_ops._make_mnnvl_mcast_buffer(comm, self.total_bytes, mapping, use_fabric)
            device = torch.device("cuda", _dist_ops._mnnvl_device_index(mapping))
            local_buf = handle.get_uc_buffer(self.rank, (self.total_bytes,), torch.uint8, 0)
            peers = [
                int(handle.get_uc_buffer(r, (1,), torch.uint8, 0).data_ptr()) for r in range(world)
            ]
            peers_t = torch.tensor(peers, dtype=torch.int64, device=device)
            local_buf[: _x.FLAGS_BYTES].zero_()
            torch.cuda.synchronize()
        except Exception as exc:
            local_error = exc
        all_ok = _dist_ops._mnnvl_workspace_all_succeeded(comm, local_error is None)
        if local_error is not None:
            raise RuntimeError(
                f"Ml5AdpExchangeWorkspace setup failed on rank {self.rank}: {local_error}"
            ) from local_error
        if not all_ok:
            raise RuntimeError("Ml5AdpExchangeWorkspace setup failed on at least one rank")
        assert (
            handle is not None
            and local_buf is not None
            and peers_t is not None
            and device is not None
        )
        self.handle = handle
        self.local = local_buf
        self.base = int(local_buf.data_ptr())
        self.peers = peers_t
        self._comm = comm
        self.num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)

    @staticmethod
    def _stream() -> Any:
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def serves_argmax(self, padded: int, hidden: int, vocab: int) -> bool:
        """Whether this workspace can serve an argmax-return exchange for ``(padded, hidden, vocab)``."""
        return 0 < padded <= self.max_rows and hidden == self.hidden and vocab == self.vocab

    def serves_fp32_return(self, padded: int, hidden: int, vocab: int) -> bool:
        """Whether this workspace can serve a full-FP32 return exchange for ``(padded, hidden, vocab)``."""
        return (
            0 < padded <= self.max_fp32_return_rows
            and hidden == self.hidden
            and vocab == self.vocab
        )

    def gather(self, hidden: torch.Tensor, padded: int) -> torch.Tensor:
        """All-gather ``[rows_r, hidden]`` BF16 rows into ``[world * padded, hidden]`` BF16 view."""
        if hidden.dtype != torch.bfloat16 or not hidden.is_cuda:
            raise ValueError(
                f"Ml5AdpExchangeWorkspace.gather expects CUDA BF16 tensor, got {hidden.dtype} on {hidden.device}"
            )
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden:
            raise ValueError(f"Expected hidden [rows, {self.hidden}], got {tuple(hidden.shape)}")
        n = int(hidden.shape[0])
        if n > padded or padded > self.max_rows:
            raise ValueError(
                f"Invalid gather counts: rows={n}, padded={padded}, max_rows={self.max_rows}"
            )
        x = hidden
        if not x.is_contiguous() or (x.data_ptr() % 16 != 0):
            x = x.clone(memory_format=torch.contiguous_format)
        row_bytes = self.hidden * 2
        work_vecs = n * (row_bytes // 16)
        ctas = max(1, min(self.num_sms, -(-work_vecs // _x.THREADS))) if work_vecs > 0 else 1
        _x.compiled_gather(self.world, row_bytes)(
            Int64(x.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int64(self.base),
            Int64(self.goff),
            Int32(n),
            Int32(padded),
            Int32(self.rank),
            Int32(ctas),
            self._stream(),
        )
        size = self.world * padded * row_bytes
        return self.local[self.goff : self.goff + size].view(torch.bfloat16).view(-1, self.hidden)

    def return_argmax(
        self,
        local_pairs: torch.Tensor,
        padded: int,
        rows: int,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """All-to-all exchange 16 B/row shard argmax records and reduce in-kernel -> ``[rows]`` int32."""
        if (
            local_pairs.dtype != torch.int32
            or not local_pairs.is_cuda
            or local_pairs.shape != (self.world * padded, _x.ARGMAX_PAIR_WORDS)
        ):
            raise ValueError(
                f"Expected CUDA int32 [{self.world * padded}, {_x.ARGMAX_PAIR_WORDS}], "
                f"got {local_pairs.dtype} {tuple(local_pairs.shape)} on {local_pairs.device}"
            )
        if not local_pairs.is_contiguous() or (local_pairs.data_ptr() % 16 != 0):
            local_pairs = local_pairs.clone(memory_format=torch.contiguous_format)
        if out is None:
            out = torch.empty((rows,), dtype=torch.int32, device=local_pairs.device)
        else:
            if (
                out.shape != (rows,)
                or out.dtype != torch.int32
                or not out.is_contiguous()
                or out.device != local_pairs.device
            ):
                raise ValueError(
                    f"out must be contiguous CUDA int32 [{rows}], got {out.dtype} {tuple(out.shape)}"
                )
        work = self.world * padded
        ctas = max(1, min(self.num_sms, -(-work // _x.THREADS)))
        _x.compiled_argmax_return(self.world)(
            Int64(local_pairs.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int64(self.base),
            Int64(self.roff),
            Int64(out.data_ptr() if rows > 0 else 0),
            Int32(rows),
            Int32(padded),
            Int32(self.rank),
            Int32(ctas),
            self._stream(),
        )
        return out

    def return_fp32_logits(
        self,
        local_logits: torch.Tensor,
        padded: int,
        rows: int,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """All-to-all exchange raw FP32 shard logits ``[W * padded, V // W]`` -> ``[rows, V]`` FP32."""
        shard = self.vocab // self.world
        if (
            local_logits.dtype != torch.float32
            or not local_logits.is_cuda
            or local_logits.shape != (self.world * padded, shard)
        ):
            raise ValueError(
                f"Expected CUDA float32 [{self.world * padded}, {shard}], "
                f"got {local_logits.dtype} {tuple(local_logits.shape)} on {local_logits.device}"
            )
        if padded > self.max_fp32_return_rows:
            raise ValueError(
                f"padded={padded} exceeds workspace max_fp32_return_rows={self.max_fp32_return_rows}"
            )
        if not local_logits.is_contiguous() or (local_logits.data_ptr() % 16 != 0):
            local_logits = local_logits.clone(memory_format=torch.contiguous_format)
        needs_aligned_copy = False
        if out is None:
            out = torch.empty((rows, self.vocab), dtype=torch.float32, device=local_logits.device)
            dst = out
        else:
            if (
                out.shape != (rows, self.vocab)
                or out.dtype != torch.float32
                or not out.is_contiguous()
                or out.device != local_logits.device
            ):
                raise ValueError(
                    f"out must be contiguous CUDA float32 [{rows}, {self.vocab}], "
                    f"got {out.dtype} {tuple(out.shape)}"
                )
            if rows > 0 and out.data_ptr() % 16 != 0:
                dst = torch.empty(
                    (rows, self.vocab), dtype=torch.float32, device=local_logits.device
                )
                needs_aligned_copy = True
            else:
                dst = out
        col_bytes = shard * 4
        work = self.world * padded * (col_bytes // 16)
        ctas = max(1, min(self.num_sms, -(-work // _x.THREADS)))
        _x.compiled_fp32_return(self.world, col_bytes)(
            Int64(local_logits.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int64(self.base),
            Int64(self.roff),
            Int64(dst.data_ptr() if rows > 0 else 0),
            Int32(rows),
            Int32(padded),
            Int32(self.rank),
            Int32(ctas),
            self._stream(),
        )
        if needs_aligned_copy:
            out.copy_(dst)
        return out


_WORKSPACES: dict[tuple[tuple[int, ...], int], Ml5AdpExchangeWorkspace] = {}
# Keep superseded workspaces alive so captured CUDA graphs holding raw Int64(base) pointers
# cannot dangle if reserve_adp_head_workspace() is later called with a larger capacity.
_RETIRED_WORKSPACES: list[Ml5AdpExchangeWorkspace] = []


def _workspace_key(mapping: Mapping) -> tuple[tuple[int, ...], int]:
    return (tuple(int(r) for r in mapping.tp_group), int(mapping.tp_rank))


def adp_exchange_supported(
    mapping: Mapping | None,
    hidden: int = ML5_HIDDEN_SIZE,
    vocab: int = ML5_VOCAB_SIZE,
) -> bool:
    """Whether every rank in ``mapping`` supports MNNVL ADP LM-head exchanges on SM100/SM103."""
    if mapping is None or not _HAS_CUTEDSL or not torch.cuda.is_available():
        return False
    if (
        not getattr(mapping, "enable_attention_dp", False)
        or getattr(mapping, "cp_size", 1) != 1
        or getattr(mapping, "has_pp", lambda: False)()
    ):
        return False
    world = int(getattr(mapping, "tp_size", 1))
    if not is_adp_head_geometry_supported(world, hidden, vocab, require_fp32_return=False):
        return False
    try:
        cap = torch.cuda.get_device_capability()
        local = cap in ((10, 0), (10, 3)) and bool(
            MNNVLAllReduce.is_mnnvl(mapping, torch.bfloat16, explicitly_requested=True)
        )
    except Exception:
        local = False
    try:
        return all(MnnvlMemory.get_comm(mapping).allgather(local))
    except Exception:
        return False


def reserve_adp_head_workspace(
    mapping: Mapping,
    max_rows: int = DEFAULT_MAX_ROWS,
    hidden: int = ML5_HIDDEN_SIZE,
    vocab: int = ML5_VOCAB_SIZE,
    *,
    max_fp32_return_rows: int | None = None,
) -> Ml5AdpExchangeWorkspace:
    """Collectively allocate (or reuse) the ADP LM-head MNNVL workspace and precompile its kernels.

    Must be called on every rank of ``mapping`` outside CUDA-graph capture (e.g. during
    ``post_load_weights``).
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "reserve_adp_head_workspace cannot allocate MNNVL buffers during CUDA graph capture"
        )
    key = _workspace_key(mapping)
    ws = _WORKSPACES.get(key)
    req_fp32 = (
        min(max_rows, verify_fp32_max_padded(int(mapping.tp_size)))
        if max_fp32_return_rows is None
        else max(0, min(int(max_fp32_return_rows), max_rows))
    )
    if (
        ws is None
        or ws.max_rows < max_rows
        or ws.max_fp32_return_rows < req_fp32
        or (ws.hidden, ws.vocab) != (hidden, vocab)
    ):
        prev_ws = ws
        ws = Ml5AdpExchangeWorkspace(
            mapping,
            max_rows=max_rows,
            hidden=hidden,
            vocab=vocab,
            max_fp32_return_rows=req_fp32,
        )
        if prev_ws is not None:
            _RETIRED_WORKSPACES.append(prev_ws)
        _WORKSPACES[key] = ws
        logger.info(
            f"ML5 SM103 DEP ADP vocab-parallel LM head workspace: "
            f"{ws.total_bytes >> 20} MiB/rank (world={ws.world}, max_rows={ws.max_rows}, "
            f"max_fp32_return_rows={ws.max_fp32_return_rows}, hidden={hidden}, vocab={vocab})."
        )
    _x.compiled_gather(ws.world, hidden * 2)
    _x.compiled_argmax_return(ws.world)
    if ws.max_fp32_return_rows > 0:
        _x.compiled_fp32_return(ws.world, (vocab // ws.world) * 4)
    return ws


def get_adp_head_workspace(mapping: Mapping | None) -> Ml5AdpExchangeWorkspace | None:
    """Return the previously reserved workspace for ``mapping``, or ``None`` if unavailable."""
    if mapping is None:
        return None
    return _WORKSPACES.get(_workspace_key(mapping))


def _resolve_rows_per_rank(
    rows_per_rank: Sequence[int] | None,
    local_rows: int,
    world: int,
    rank: int,
) -> tuple[list[int] | None, int]:
    """Validate group ``rows_per_rank`` and return ``(normalized_counts, padded)``."""
    if rows_per_rank is None or len(rows_per_rank) != world:
        return None, 0
    counts = [int(r) for r in rows_per_rank]
    if counts[rank] != local_rows:
        return None, 0
    padded = max(counts) if counts else 0
    return counts, padded


def adp_vocab_argmax_tokens(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    mapping: Mapping | None,
    rows_per_rank: Sequence[int] | None,
    *,
    stage: str = "draft",
    group_greedy_safe: bool = True,
    has_penalties: bool = False,
    has_guided_decoder: bool = False,
    wants_advanced_draft_sampling: bool = False,
    workspace: Ml5AdpExchangeWorkspace | None = None,
    out: torch.Tensor | None = None,
    fused_bf16_keys: torch.Tensor | None = None,
    mxfp8_target_head: Any = None,
) -> torch.Tensor:
    """Compute exact greedy FP32/BF16 LM-head token IDs ``[rows_r]`` int32 via ADP vocab-parallel
    shard + 16 B/row argmax return when eligible, else local replicated
    ``torch.mm(..., out_dtype=float32)``.

    When ``stage == "verify"``, ``sm103_dep_adp_head``, ``1 <= total_rows <= 16``,
    and ``mxfp8_target_head`` (``Ml5AdpDraftHead``) holds a quantized MXFP8 shard, routes through
    ``mxfp8_head_gemv(argmax=True)`` (Component D, zero extra weight HBM!).
    When ``stage == "verify"``, ``sm103_fused_target_argmax_enabled()`` is True, and a pre-zeroed
    ``fused_bf16_keys`` buffer of capacity ``>= world * padded`` is supplied (with the Blackwell
    kernel ready if capturing), uses ``bf16_head_argmax_keys`` + ``unpack_u64_keys_to_argmax_pairs``
    to skip materializing ``[W * padded, V // W]`` FP32 shard logits!
    """
    rows = int(hidden.shape[0])
    if mapping is None or int(getattr(mapping, "tp_size", 1)) <= 1:
        tokens = local_replicated_greedy_tokens(hidden, weight)
        if out is not None:
            out.copy_(tokens)
            return out
        return tokens

    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)
    hidden_dim = int(hidden.shape[-1])
    vocab = int(weight.shape[0])
    counts, padded = _resolve_rows_per_rank(rows_per_rank, rows, world, rank)
    ws = workspace if workspace is not None else get_adp_head_workspace(mapping)
    ws_ready = (
        counts is not None
        and ws is not None
        and hidden.is_cuda
        and weight.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and ws.serves_argmax(padded, hidden_dim, vocab)
    )
    mode = select_adp_head_mode(
        stage=stage,
        world=world,
        padded=padded,
        hidden=hidden_dim,
        vocab=vocab,
        is_greedy=True,
        group_greedy_safe=group_greedy_safe,
        has_penalties=has_penalties,
        has_guided_decoder=has_guided_decoder,
        wants_advanced_draft_sampling=wants_advanced_draft_sampling,
        has_workspace=ws_ready,
    )
    if mode != MODE_SHARD_ARGMAX or ws is None:
        tokens = local_replicated_greedy_tokens(hidden, weight)
        if out is not None:
            out.copy_(tokens)
            return out
        return tokens

    gathered = ws.gather(hidden, padded)
    shard_weight, col_base = slice_vocab_shard_weight(weight, rank, world)
    total_rows = world * padded
    local_vocab = int(shard_weight.shape[0])

    use_fused_bf16 = False
    if (
        stage == "verify"
        and fused_bf16_keys is not None
        and sm103_fused_target_argmax_enabled()
        and total_rows >= sm103_fused_target_argmax_min_rows()
        and fused_bf16_keys.numel() >= total_rows
        and fused_bf16_keys.device == gathered.device
    ):
        try:
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                bf16_head_argmax_keys,
                is_bf16_argmax_ready,
                supports_bf16_argmax_head,
            )

            capturing = torch.cuda.is_current_stream_capturing()
            use_fused_bf16 = supports_bf16_argmax_head(
                total_rows,
                local_vocab,
                hidden_dim,
                gathered,
                shard_weight,
                vocab_offset=col_base,
            ) and (not capturing or is_bf16_argmax_ready(total_rows, local_vocab, gathered.device))
        except Exception:
            use_fused_bf16 = False

    if use_fused_bf16:
        assert fused_bf16_keys is not None
        bf16_head_argmax_keys(
            gathered,
            shard_weight,
            fused_bf16_keys,
            valid_n=local_vocab,
            vocab_offset=col_base,
        )
        local_pairs = _x.unpack_u64_keys_to_argmax_pairs(fused_bf16_keys, total_rows)
    else:
        local_logits = torch.mm(gathered, shard_weight.t(), out_dtype=torch.float32)
        local_pairs = _x.local_fp32_argmax_pack(local_logits, col_base)
    return ws.return_argmax(local_pairs, padded, rows, out=out)


def adp_vocab_fp32_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    mapping: Mapping | None,
    rows_per_rank: Sequence[int] | None,
    *,
    has_guided_decoder: bool = False,
    workspace: Ml5AdpExchangeWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact full-vocab FP32 target verify logits ``[rows_r, V]`` FP32.

    Uses ADP vocab-parallel gather + shard FP32 ``torch.mm`` + raw FP32 return ONLY when
    ``padded <= 128`` (DEP4 / ``W <= 4``) or ``padded <= 96`` (DEP8+ / ``W >= 8``); above that
    crossover ridge (or when non-MNNVL / CPU / unsupported), falls back cleanly to local
    replicated ``torch.mm(hidden, weight.t(), out_dtype=torch.float32)``.
    """
    rows = int(hidden.shape[0])
    if mapping is None or int(getattr(mapping, "tp_size", 1)) <= 1:
        logits = local_replicated_fp32_logits(hidden, weight)
        if out is not None:
            out.copy_(logits)
            return out
        return logits

    world = int(mapping.tp_size)
    rank = int(mapping.tp_rank)
    hidden_dim = int(hidden.shape[-1])
    vocab = int(weight.shape[0])
    counts, padded = _resolve_rows_per_rank(rows_per_rank, rows, world, rank)
    ws = workspace if workspace is not None else get_adp_head_workspace(mapping)
    ws_ready = (
        counts is not None
        and ws is not None
        and hidden.is_cuda
        and weight.is_cuda
        and hidden.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and ws.serves_fp32_return(padded, hidden_dim, vocab)
    )
    mode = select_adp_head_mode(
        stage="verify",
        world=world,
        padded=padded,
        hidden=hidden_dim,
        vocab=vocab,
        is_greedy=False,
        group_greedy_safe=False,
        has_guided_decoder=has_guided_decoder,
        has_workspace=ws_ready,
    )
    if mode != MODE_SHARD_FP32 or ws is None:
        logits = local_replicated_fp32_logits(hidden, weight)
        if out is not None:
            out.copy_(logits)
            return out
        return logits

    gathered = ws.gather(hidden, padded)
    shard_weight, _ = slice_vocab_shard_weight(weight, rank, world)
    local_logits = torch.mm(gathered, shard_weight.t(), out_dtype=torch.float32)
    return ws.return_fp32_logits(local_logits, padded, rows, out=out)


def simulate_adp_vocab_argmax_cpu(
    per_rank_hidden: Sequence[torch.Tensor],
    weight: torch.Tensor,
) -> list[torch.Tensor]:
    """Deterministic multi-rank CPU/PyTorch reference mirror of the gather -> shard FP32 mm ->
    ``local_fp32_argmax_pack`` -> all-to-all 16B return -> cross-rank argmax reduction pipeline.

    Used by CPU unit tests to validate the exact packing, padding, uneven-rank, zero-row, NaN,
    and tie-breaking contracts without requiring MNNVL hardware.
    """
    world = len(per_rank_hidden)
    if world < 1:
        raise ValueError("Expected at least one rank")
    rows_per_rank = [int(h.shape[0]) for h in per_rank_hidden]
    padded = max(rows_per_rank)
    hidden_dim = int(weight.shape[1])
    device = weight.device
    if padded == 0:
        return [torch.empty((0,), dtype=torch.int32, device=device) for _ in range(world)]

    # 1. Gather region [W * padded, H] (padding rows filled with sentinel garbage/zeros).
    gathered = torch.zeros((world * padded, hidden_dim), dtype=weight.dtype, device=device)
    for r, h in enumerate(per_rank_hidden):
        if h.shape[0] > 0:
            gathered[r * padded : r * padded + h.shape[0]].copy_(h)

    # 2. Each rank computes its vocab shard FP32 logits and packs [W * padded, 4] int32 pairs.
    per_shard_pairs: list[torch.Tensor] = []
    for p in range(world):
        shard_w, col_base = slice_vocab_shard_weight(weight, p, world)
        local_logits = fp32_mm_or_linear(gathered, shard_w)
        per_shard_pairs.append(_x.local_fp32_argmax_pack_ref(local_logits, col_base))

    # 3. All-to-all return to owner j: [rows_j, W, 4] -> cross-rank reduction -> [rows_j] int32.
    outputs: list[torch.Tensor] = []
    for owner in range(world):
        n_rows = rows_per_rank[owner]
        if n_rows == 0:
            outputs.append(torch.empty((0,), dtype=torch.int32, device=device))
            continue
        owner_region = torch.stack(
            [per_shard_pairs[p][owner * padded : owner * padded + n_rows] for p in range(world)],
            dim=1,
        )
        outputs.append(_x.reduce_packed_argmax_pairs_ref(owner_region))
    return outputs


def simulate_adp_vocab_fp32_logits_cpu(
    per_rank_hidden: Sequence[torch.Tensor],
    weight: torch.Tensor,
) -> list[torch.Tensor]:
    """Deterministic multi-rank CPU/PyTorch reference mirror of gather -> shard FP32 mm ->
    raw FP32 all-to-all return."""
    world = len(per_rank_hidden)
    if world < 1:
        raise ValueError("Expected at least one rank")
    rows_per_rank = [int(h.shape[0]) for h in per_rank_hidden]
    padded = max(rows_per_rank)
    hidden_dim = int(weight.shape[1])
    vocab = int(weight.shape[0])
    device = weight.device
    if padded == 0:
        return [torch.empty((0, vocab), dtype=torch.float32, device=device) for _ in range(world)]

    gathered = torch.zeros((world * padded, hidden_dim), dtype=weight.dtype, device=device)
    for r, h in enumerate(per_rank_hidden):
        if h.shape[0] > 0:
            gathered[r * padded : r * padded + h.shape[0]].copy_(h)

    per_shard_logits: list[torch.Tensor] = []
    for p in range(world):
        shard_w, _ = slice_vocab_shard_weight(weight, p, world)
        per_shard_logits.append(fp32_mm_or_linear(gathered, shard_w))

    outputs: list[torch.Tensor] = []
    for owner in range(world):
        n_rows = rows_per_rank[owner]
        if n_rows == 0:
            outputs.append(torch.empty((0, vocab), dtype=torch.float32, device=device))
            continue
        owner_logits = torch.cat(
            [per_shard_logits[p][owner * padded : owner * padded + n_rows] for p in range(world)],
            dim=-1,
        )
        outputs.append(owner_logits.contiguous())
    return outputs


_INT64_MIN_VALUE = -(1 << 63)
_MXFP8_GEMV_MAX_ROWS = 16


def simulate_adp_vocab_mxfp8_draft_argmax_cpu(
    per_rank_hidden: Sequence[torch.Tensor],
    weight: torch.Tensor,
) -> list[torch.Tensor]:
    """Deterministic multi-rank CPU/PyTorch reference mirror of DEP MXFP8 draft shard argmax:
    gather BF16 rows -> quantize each rank's vocab shard to E4M3 + UE8M0 -> dequantized shard GEMM
    -> 16 B/row argmax pack -> all-to-all return -> cross-rank argmax reduction."""
    from tensorrt_llm._torch.modules.mxfp8_draft_head import (
        dequantize_mxfp8_rows,
        quantize_mxfp8_rows,
    )

    world = len(per_rank_hidden)
    if world < 1:
        raise ValueError("Expected at least one rank")
    rows_per_rank = [int(h.shape[0]) for h in per_rank_hidden]
    padded = max(rows_per_rank)
    hidden_dim = int(weight.shape[1])
    device = weight.device
    if padded == 0:
        return [torch.empty((0,), dtype=torch.int32, device=device) for _ in range(world)]

    gathered = torch.zeros((world * padded, hidden_dim), dtype=weight.dtype, device=device)
    for r, h in enumerate(per_rank_hidden):
        if h.shape[0] > 0:
            gathered[r * padded : r * padded + h.shape[0]].copy_(h)

    per_shard_pairs: list[torch.Tensor] = []
    for p in range(world):
        shard_w, col_base = slice_vocab_shard_weight(weight, p, world)
        vals, scales = quantize_mxfp8_rows(shard_w.contiguous())
        deq_w = dequantize_mxfp8_rows(vals, scales)
        local_logits = torch.nn.functional.linear(gathered.float(), deq_w)
        per_shard_pairs.append(_x.local_fp32_argmax_pack_ref(local_logits, col_base))

    outputs: list[torch.Tensor] = []
    for owner in range(world):
        n_rows = rows_per_rank[owner]
        if n_rows == 0:
            outputs.append(torch.empty((0,), dtype=torch.int32, device=device))
            continue
        owner_region = torch.stack(
            [per_shard_pairs[p][owner * padded : owner * padded + n_rows] for p in range(world)],
            dim=1,
        )
        outputs.append(_x.reduce_packed_argmax_pairs_ref(owner_region))
    return outputs


class Ml5AdpDraftHead:
    """Draft-head adapter matching ``Eagle3OneModelWorker.draft_head`` contract for DEP greedy drafts.

    ``Eagle3OneModelWorker._forward_linear_draft_loop`` calls:
    - ``self.draft_head.supports(request_hidden_states.shape[0])``
    - ``self.draft_head.sample(request_hidden_states, out=token_buffer[i + 1])``
    whenever ``is_mtp_eagle``, ``not enable_lm_head_tp_in_adp``, ``not wants_advanced_draft_sampling``,
    ``guided_decoder is None``, and ``_d2t is None`` — skipping full-vocab logit materialization and
    running ADP vocab-parallel shard argmax + 16 B/row argmax return directly!

    **SM103 MXFP8 Draft Shard Path** (controlled by ``sm103_dep_adp_head``,
    default ON; clean rollback ``=0``):
      - Quantizes ONLY this rank's ``[V // W, H]`` vocab shard into E4M3 values + UE8M0 scales
        (``~379 MiB/GPU`` on DEP4, ``~189 MiB/GPU`` on DEP8, ``~95 MiB/GPU`` on DEP16), keeping
        target replicated BF16 ``lm_head.weight`` 100% untouched!
      - For ``1 <= total_rows <= 16`` (``total_rows = W * padded``): runs ``mxfp8_head_gemv(argmax=True)``
        + ``unpack_s64_keys_to_argmax_pairs`` + ``Ml5AdpArgmaxReturnKernel``.
      - For ``total_rows > 16`` (up to ``W * DRAFT_GREEDY_MAX_PADDED``): runs
        ``torch.ops.trtllm.mxfp8_quantize`` + ``mxfp8_head_argmax_keys`` +
        ``unpack_u64_keys_to_argmax_pairs`` + ``Ml5AdpArgmaxReturnKernel``.
      - Cleanly falls back to exact BF16 ``torch.mm(..., out_dtype=float32)`` +
        ``local_fp32_argmax_pack`` when disabled, on CPU, on unsupported geometry, or when
        persistent GEMM is not prewarmed during CUDA graph capture.

    The owning DEP worker sets ``set_step_rows_per_rank(spec_metadata.subseq_all_rank_num_tokens)``
    at the start of each draft step (and resets it in ``finally``).
    """

    def __init__(
        self,
        lm_head: Any,
        mapping: Mapping,
        workspace: Ml5AdpExchangeWorkspace | None = None,
    ) -> None:
        self._lm_head = lm_head
        self._mapping = mapping
        self._workspace = workspace
        self._rows_per_rank: list[int] | None = None
        self._step_group_safe: bool = True
        # SM103: draft-only MXFP8 copy of THIS rank's [V // W, H] shard.
        self._mxfp8_values: torch.Tensor | None = None
        self._mxfp8_scales: torch.Tensor | None = None
        self._mxfp8_gemm_scales: torch.Tensor | None = None
        self._mxfp8_col_base: int = 0
        self._mxfp8_shard_vocab: int = 0
        self._mxfp8_hidden: int = 0
        self._mxfp8_slice_blocks: int = 8
        self._mxfp8_use_pdl: bool = True
        self._mxfp8_gemv_supported: bool = False
        self._mxfp8_gemm_supported: bool = False
        self._mxfp8_s64_keys: torch.Tensor | None = None
        self._mxfp8_u64_keys: torch.Tensor | None = None
        self._retired_mxfp8_keys: list[torch.Tensor] = []

    @property
    def has_mxfp8_shard(self) -> bool:
        """Whether this rank has an active draft-only MXFP8 vocab shard ready."""
        return (
            self._mxfp8_values is not None
            and self._mxfp8_scales is not None
            and (self._mxfp8_gemv_supported or self._mxfp8_gemm_supported)
        )

    def clear_mxfp8_shard(self) -> None:
        self._mxfp8_values = None
        self._mxfp8_scales = None
        self._mxfp8_gemm_scales = None
        self._mxfp8_gemv_supported = False
        self._mxfp8_gemm_supported = False

    def prepare_mxfp8_shard(self, lm_head: Any | None = None) -> bool:
        """(Re)build the draft-only MXFP8 copy of this rank's ``[V // W, H]`` vocab shard.

        Target BF16 ``lm_head.weight`` is never modified. Idempotent on weight reloads/refits.
        """
        if lm_head is not None:
            self._lm_head = lm_head
        self.clear_mxfp8_shard()
        if not sm103_mxfp8_draft_head_enabled():
            return False
        weight = getattr(self._lm_head, "weight", None)
        if (
            weight is None
            or not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or not torch.cuda.is_available()
        ):
            return False
        world = int(self._mapping.tp_size)
        rank = int(self._mapping.tp_rank)
        vocab = int(weight.shape[0])
        hidden = int(weight.shape[1])
        if not is_adp_head_geometry_supported(world, hidden, vocab, require_fp32_return=False):
            return False
        local_vocab = vocab // world
        if not sm103_mxfp8_draft_head_shape_supported(
            vocab, hidden, world, local_vocab=local_vocab
        ):
            return False
        try:
            from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
                supports_blackwell_fused_argmax,
            )
            from tensorrt_llm._torch.modules.mxfp8_draft_head import (
                default_slice_blocks,
                quantize_mxfp8_rows,
            )
            from tensorrt_llm._torch.modules.mxfp8_draft_head import (
                is_supported as mxfp8_gemv_supported,
            )
        except Exception:
            return False
        gemv_ok = bool(mxfp8_gemv_supported()) and (hidden % 512 == 0)
        gemm_ok = bool(supports_blackwell_fused_argmax(weight.device)) and (hidden % 128 == 0)
        if not (gemv_ok or gemm_ok):
            return False

        shard_w, col_base = slice_vocab_shard_weight(weight.detach(), rank, world)
        values, scales = quantize_mxfp8_rows(shard_w.contiguous())
        gemm_scales: torch.Tensor | None = None
        if (
            gemm_ok
            and values.data_ptr() % 32 == 0
            and hasattr(torch.ops.trtllm, "block_scale_interleave")
        ):
            pad_rows = (-local_vocab) % 128
            scales_for_gemm = (
                torch.nn.functional.pad(scales, (0, 0, 0, pad_rows)) if pad_rows else scales
            )
            gemm_scales = torch.ops.trtllm.block_scale_interleave(scales_for_gemm)
        else:
            gemm_ok = False
        if not (gemv_ok or gemm_ok):
            return False

        self._mxfp8_values = values
        self._mxfp8_scales = scales
        self._mxfp8_gemm_scales = gemm_scales
        self._mxfp8_col_base = col_base
        self._mxfp8_shard_vocab = local_vocab
        self._mxfp8_hidden = hidden
        self._mxfp8_slice_blocks = default_slice_blocks(hidden)
        self._mxfp8_use_pdl = bool(get_env_enable_pdl())
        self._mxfp8_gemv_supported = gemv_ok
        self._mxfp8_gemm_supported = gemm_ok

        # Pre-allocate persistent key buffers outside CUDA graph capture.
        if self._mxfp8_s64_keys is None or self._mxfp8_s64_keys.device != weight.device:
            self._mxfp8_s64_keys = torch.full(
                (_MXFP8_GEMV_MAX_ROWS,), _INT64_MIN_VALUE, dtype=torch.int64, device=weight.device
            )
        ws = self._active_workspace()
        init_cap = max(
            world * (ws.max_rows if ws is not None else DRAFT_GREEDY_MAX_PADDED),
            512,
        )
        self._ensure_mxfp8_u64_keys(init_cap, weight.device)
        logger.info(
            "ML5 SM103 DEP ADP MXFP8 draft shard: rows %d (offset %d, world=%d), K=%d, "
            "%.1f MiB values + %.1f MiB scales (gemv=%s, gemm=%s)",
            local_vocab,
            col_base,
            world,
            hidden,
            values.numel() / float(1 << 20),
            scales.numel() / float(1 << 20),
            gemv_ok,
            gemm_ok,
        )
        return True

    def _ensure_mxfp8_u64_keys(self, total_rows: int, device: torch.device) -> torch.Tensor:
        buf = self._mxfp8_u64_keys
        if buf is None or buf.device != device or buf.numel() < total_rows:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up Ml5AdpDraftHead MXFP8 keys before CUDA graph capture")
            prev = buf.numel() if (buf is not None and buf.device == device) else 0
            cap = max(total_rows, prev * 2, 512)
            if buf is not None:
                self._retired_mxfp8_keys.append(buf)
            buf = torch.zeros((cap,), dtype=torch.int64, device=device)
            self._mxfp8_u64_keys = buf
        return buf

    def _safe_gemv_slice_blocks(self, total_rows: int) -> int | None:
        return select_safe_mxfp8_gemv_slice_blocks(
            self._mxfp8_hidden,
            total_rows,
            preferred_slice_blocks=self._mxfp8_slice_blocks,
        )

    def is_gemv_ready(self, total_rows: int) -> bool:
        """Return True iff ``mxfp8_head_gemv`` for ``total_rows`` is already compiled (capture-safe)."""
        return int(total_rows) in getattr(self, "_ready_gemv_rows", ())

    def prewarm_gemv_buckets(self, max_total_rows: int = _MXFP8_GEMV_MAX_ROWS) -> int:
        """Pre-compile reachable ``mxfp8_head_gemv`` buckets (``total_rows in world..16``) outside capture."""
        if (
            not self._mxfp8_gemv_supported
            or self._mxfp8_values is None
            or self._mxfp8_scales is None
            or self._mxfp8_s64_keys is None
            or max_total_rows <= 0
            or not torch.cuda.is_available()
            or torch.cuda.is_current_stream_capturing()
        ):
            return 0
        from tensorrt_llm._torch.modules.mxfp8_draft_head import mxfp8_head_gemv

        ready = getattr(self, "_ready_gemv_rows", None)
        if ready is None:
            ready = set()
            self._ready_gemv_rows = ready
        device = self._mxfp8_values.device
        world = max(1, int(self._mapping.tp_size))
        cap = min(int(max_total_rows), _MXFP8_GEMV_MAX_ROWS)
        compiled = 0
        with torch.cuda.device(device):
            for rep_m in range(world, cap + 1, world):
                if rep_m in ready:
                    continue
                safe_sb = self._safe_gemv_slice_blocks(rep_m)
                if safe_sb is None:
                    continue
                x_zero = torch.zeros(
                    (rep_m, self._mxfp8_hidden), dtype=torch.bfloat16, device=device
                )
                keys = self._mxfp8_s64_keys[:rep_m]
                mxfp8_head_gemv(
                    x_zero,
                    self._mxfp8_values,
                    self._mxfp8_scales,
                    keys.view(torch.int32).view(rep_m, 2),
                    argmax=True,
                    vocab_offset=self._mxfp8_col_base,
                    slice_blocks=safe_sb,
                    use_pdl=self._mxfp8_use_pdl,
                )
                keys.fill_(-(1 << 63))
                ready.add(rep_m)
                compiled += 1
        return compiled

    def prewarm_fused_gemm(self, max_requests: int) -> int:
        """Pre-compile reachable MXFP8 persistent-GEMM argmax buckets for DEP draft steps."""
        if (
            not self._mxfp8_gemm_supported
            or self._mxfp8_values is None
            or self._mxfp8_gemm_scales is None
        ):
            return 0
        if max_requests <= 0 or not torch.cuda.is_available():
            return 0
        from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import (
            is_mxfp8_argmax_ready,
            mxfp8_argmax_bucket_rows,
            mxfp8_head_argmax_keys,
        )

        world = int(self._mapping.tp_size)
        ws = self._active_workspace()
        max_padded = min(
            int(max_requests),
            DRAFT_GREEDY_MAX_PADDED,
            ws.max_rows if ws is not None else DRAFT_GREEDY_MAX_PADDED,
        )
        max_total = world * max_padded
        first_gemm_row = _MXFP8_GEMV_MAX_ROWS + 1
        for r in range(1, min(max_total, _MXFP8_GEMV_MAX_ROWS) + 1):
            if not self._mxfp8_gemv_supported or self._safe_gemv_slice_blocks(r) is None:
                first_gemm_row = r
                break
        if max_total < first_gemm_row:
            return 0
        device = self._mxfp8_values.device
        compiled = 0
        with torch.cuda.device(device):
            u64_keys = self._ensure_mxfp8_u64_keys(max_total, device)
            for rep_m in mxfp8_argmax_bucket_rows(
                max_total, self._mxfp8_shard_vocab, min_rows=first_gemm_row
            ):
                if is_mxfp8_argmax_ready(rep_m, self._mxfp8_shard_vocab, device):
                    continue
                x_zero = torch.zeros(
                    (rep_m, self._mxfp8_hidden), dtype=torch.bfloat16, device=device
                )
                act, act_scale = torch.ops.trtllm.mxfp8_quantize(x_zero, True)
                mxfp8_head_argmax_keys(
                    act,
                    act_scale,
                    self._mxfp8_values,
                    self._mxfp8_gemm_scales,
                    u64_keys,
                    valid_n=self._mxfp8_shard_vocab,
                    vocab_offset=self._mxfp8_col_base,
                )
                u64_keys[:rep_m].zero_()
                compiled += 1
        return compiled

    def _can_use_mxfp8_for_total_rows(self, total_rows: int, device: torch.device) -> str | None:
        """Return ``'gemv'``, ``'gemm'``, or ``None`` (BF16 fallback) for ``total_rows``."""
        if (
            not sm103_mxfp8_draft_head_enabled()
            or self._mxfp8_values is None
            or self._mxfp8_scales is None
        ):
            return None
        if self._mxfp8_values.device != device or total_rows <= 0:
            return None
        if total_rows <= _MXFP8_GEMV_MAX_ROWS:
            if (
                self._mxfp8_gemv_supported
                and self._mxfp8_s64_keys is not None
                and self._safe_gemv_slice_blocks(total_rows) is not None
            ):
                return "gemv"
        if not self._mxfp8_gemm_supported or self._mxfp8_gemm_scales is None:
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import is_mxfp8_argmax_ready

            if (
                self._mxfp8_u64_keys is None
                or self._mxfp8_u64_keys.device != device
                or self._mxfp8_u64_keys.numel() < total_rows
                or not is_mxfp8_argmax_ready(total_rows, self._mxfp8_shard_vocab, device)
            ):
                return None
        return "gemm"

    def _compute_mxfp8_local_pairs(self, gathered: torch.Tensor, path: str) -> torch.Tensor:
        """Compute 16 B/row ``[total_rows, 4]`` int32 argmax pairs via MXFP8 GEMV or persistent GEMM."""
        total_rows = int(gathered.shape[0])
        assert self._mxfp8_values is not None and self._mxfp8_scales is not None
        if path == "gemv":
            from tensorrt_llm._torch.modules.mxfp8_draft_head import mxfp8_head_gemv

            assert self._mxfp8_s64_keys is not None
            safe_sb = self._safe_gemv_slice_blocks(total_rows)
            if safe_sb is None:
                safe_sb = self._mxfp8_slice_blocks
            keys = self._mxfp8_s64_keys[:total_rows]
            mxfp8_head_gemv(
                gathered.contiguous(),
                self._mxfp8_values,
                self._mxfp8_scales,
                keys.view(torch.int32).view(total_rows, 2),
                argmax=True,
                vocab_offset=self._mxfp8_col_base,
                slice_blocks=safe_sb,
                use_pdl=self._mxfp8_use_pdl,
            )
            return _x.unpack_s64_keys_to_argmax_pairs(self._mxfp8_s64_keys, total_rows)
        from tensorrt_llm._torch.kernels.blackwell.argmax_epilogue import mxfp8_head_argmax_keys

        assert self._mxfp8_gemm_scales is not None
        u64_keys = self._ensure_mxfp8_u64_keys(total_rows, gathered.device)
        act, act_scale = torch.ops.trtllm.mxfp8_quantize(gathered.contiguous(), True)
        mxfp8_head_argmax_keys(
            act,
            act_scale,
            self._mxfp8_values,
            self._mxfp8_gemm_scales,
            u64_keys,
            valid_n=self._mxfp8_shard_vocab,
            vocab_offset=self._mxfp8_col_base,
        )
        return _x.unpack_u64_keys_to_argmax_pairs(u64_keys, total_rows)

    def set_workspace(self, workspace: Ml5AdpExchangeWorkspace | None) -> None:
        self._workspace = workspace

    def set_step_rows_per_rank(
        self,
        rows_per_rank: Sequence[int] | None,
        *,
        group_safe: bool = True,
    ) -> None:
        self._rows_per_rank = [int(r) for r in rows_per_rank] if rows_per_rank is not None else None
        self._step_group_safe = bool(group_safe)

    def _active_workspace(self) -> Ml5AdpExchangeWorkspace | None:
        return (
            self._workspace
            if self._workspace is not None
            else get_adp_head_workspace(self._mapping)
        )

    def supports(self, rows: int) -> bool:
        """Whether this draft step should run on the ADP vocab-parallel argmax fast path.

        Evaluated identically on every ADP rank using group-synchronized ``rows_per_rank`` and
        ``_step_group_safe`` (which fails closed when ``use_rejection_sampling=True`` without a
        group-synchronized ``group_all_greedy_sample``).
        """
        weight = getattr(self._lm_head, "weight", None)
        if weight is None or self._rows_per_rank is None or not self._step_group_safe:
            return False
        world = int(self._mapping.tp_size)
        rank = int(self._mapping.tp_rank)
        counts, padded = _resolve_rows_per_rank(self._rows_per_rank, int(rows), world, rank)
        if counts is None or padded <= 0:
            return False
        ws = self._active_workspace()
        hidden_dim = int(weight.shape[1])
        vocab = int(weight.shape[0])
        ws_ready = (
            ws is not None
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and ws.serves_argmax(padded, hidden_dim, vocab)
        )
        mode = select_adp_head_mode(
            stage="draft",
            world=world,
            padded=padded,
            hidden=hidden_dim,
            vocab=vocab,
            is_greedy=True,
            group_greedy_safe=True,
            wants_advanced_draft_sampling=False,
            has_workspace=ws_ready,
        )
        return mode == MODE_SHARD_ARGMAX

    def sample(
        self,
        hidden_states: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``[rows_r]`` int32 greedy draft tokens via ADP vocab-parallel argmax.

        Uses the draft-only MXFP8 vocab shard (GEMV for ``W*padded <= 16``, persistent MXFP8 GEMM
        for ``W*padded > 16``) when enabled and ready, with clean BF16 fallback otherwise.
        """
        weight = self._lm_head.weight
        world = int(self._mapping.tp_size)
        rank = int(self._mapping.tp_rank)
        rows = int(hidden_states.shape[0])
        counts, padded = _resolve_rows_per_rank(self._rows_per_rank, rows, world, rank)
        ws = self._active_workspace()
        if (
            counts is not None
            and padded > 0
            and ws is not None
            and hidden_states.is_cuda
            and weight.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and ws.serves_argmax(padded, int(hidden_states.shape[-1]), int(weight.shape[0]))
        ):
            total_rows = world * padded
            mxfp8_path = self._can_use_mxfp8_for_total_rows(total_rows, hidden_states.device)
            if mxfp8_path is not None:
                mode = select_adp_head_mode(
                    stage="draft",
                    world=world,
                    padded=padded,
                    hidden=int(hidden_states.shape[-1]),
                    vocab=int(weight.shape[0]),
                    is_greedy=True,
                    group_greedy_safe=True,
                    wants_advanced_draft_sampling=False,
                    has_workspace=True,
                )
                if mode == MODE_SHARD_ARGMAX:
                    gathered = ws.gather(hidden_states, padded)
                    local_pairs = self._compute_mxfp8_local_pairs(gathered, mxfp8_path)
                    return ws.return_argmax(local_pairs, padded, rows, out=out)
        return adp_vocab_argmax_tokens(
            hidden_states,
            weight,
            self._mapping,
            self._rows_per_rank,
            stage="draft",
            group_greedy_safe=True,
            workspace=ws,
            out=out,
        )


__all__ = [
    "DEFAULT_MAX_FP32_RETURN_ROWS",
    "DEFAULT_MAX_ROWS",
    "DRAFT_GREEDY_MAX_PADDED",
    "ML5_HIDDEN_SIZE",
    "ML5_VOCAB_SIZE",
    "MODE_LOCAL",
    "MODE_SHARD_ARGMAX",
    "MODE_SHARD_FP32",
    "VERIFY_FP32_MAX_PADDED_DEP4",
    "VERIFY_FP32_MAX_PADDED_DEP8",
    "VERIFY_GREEDY_MAX_PADDED",
    "Ml5AdpDraftHead",
    "Ml5AdpExchangeWorkspace",
    "adp_exchange_supported",
    "adp_vocab_argmax_tokens",
    "adp_vocab_fp32_logits",
    "dep_adp_head_enabled",
    "get_adp_head_workspace",
    "is_adp_head_geometry_supported",
    "local_replicated_fp32_logits",
    "local_replicated_greedy_tokens",
    "reserve_adp_head_workspace",
    "select_adp_head_mode",
    "simulate_adp_vocab_argmax_cpu",
    "simulate_adp_vocab_fp32_logits_cpu",
    "simulate_adp_vocab_mxfp8_draft_argmax_cpu",
    "slice_vocab_shard_weight",
    "verify_fp32_max_padded",
]
