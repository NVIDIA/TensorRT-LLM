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

"""MiniMax-H3 spatial tiling with lossless batching, zero-SM CE P2P, and fused single-pass stitching.

Wave-6 Post-Stage Upgrades (``F9 / I4: post:vae_recv``):
  Motivation for zero-SM Copy-Engine peer transfer:
    Rank 0 posted early NCCL ``irecv``s on ``stitch_stream`` BEFORE decoding its own local tiles.
    Because NCCL ``SendRecv`` launches persistent SM-spinning kernels while waiting for Rank 1 to
    finish decoding (~128 ms/clip across Clips 1..6 = 771.03 ms total overlap vs 2.99 ms of actual
    Rank-1 sends), Rank 0's QuACK SwiGLU slowed by +12.8% and cuDNN SDPA by +16.5%, causing a
    22.39 ms Rank-0 lag behind Rank 1.

  Benchmarkable 2-rank transfer & split modes (all bit-exact at matching tile splits):
    1. ``TRTLLM_H3_VAE_RECV_MODE=ce_p2p`` (default):
       Zero-SM Copy-Engine peer DMA over ``torch.distributed._symmetric_memory`` (native
       ``cudart.cudaMemcpyAsync`` D2D on Rank 1's dedicated ``ce_stream``, falling back to
       contiguous peer ``copy_``) + lightweight 4-channel ``put_signal``/``wait_signal`` ring
       handshake (``DATA_READY`` R1->R0, ``SLOT_FREE`` R0->R1). On Rank 0, ``stitch_stream``
       hardware-waits on ``local_done`` BEFORE calling ``wait_signal(DATA_READY)``, ensuring
       zero SM contention with Rank 0's local decoder while Rank 1's Copy Engine pushes tiles in
       the background with 0 SMs. Falls back collectively and cleanly to ``delayed_nccl`` whenever
       single-node SymmMem / P2P is unavailable.
    2. ``TRTLLM_H3_VAE_RECV_MODE=delayed_nccl``:
       Posts NCCL ``irecv`` on ``compute_stream`` AFTER Rank 0's local ``decoder(...)`` finishes
       (0.00 ms NCCL-vs-decoder SM overlap), while still overlapping fused Triton stitching on
       ``stitch_stream`` behind the next clip's decode.
    3. ``TRTLLM_H3_VAE_RECV_MODE=incumbent_early_nccl``:
       Legacy early NCCL control (early NCCL ``irecv`` posted on ``stitch_stream`` before
       Rank 0's local decode).
    4. Parameterizable tile split rebalancing via ``TRTLLM_H3_VAE_TILE_SPLIT`` (e.g.
       ``14,14``, ``13,15`` / ``rebalance_13_15``, or per-clip ``13,15;14,14``) and legacy
       ``TRTLLM_H3_VAE_CLIP_SHIFT`` (now honored regardless of ``TRTLLM_H3_AUDIO_VAE_RANK``).
"""

from __future__ import annotations

import math
import os
import statistics
from collections.abc import Callable

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLMiniMaxH3

from tensorrt_llm.logger import logger

from ..kernels.fused_vae import VaeStitchPlan, build_vae_stitch_plan, launch_vae_fused_stitch_clip

# Share of the memory available at decode time that the tiles of one decoder call may occupy.
TILE_DECODE_MEMORY_FRACTION = 0.75

# Copy-Engine SymmMem ring constants (2-slot ping-pong, 4 signal channels: 0/1 DATA, 2/3 FREE).
_VAE_CE_ALIGN = 256
_VAE_CE_LARGE_BUCKET = (
    16 * 1024 * 1024
)  # 16 MiB bucket fits both 14-tile (147 MiB) & 15-tile (157.5 MiB)
_VAE_CE_RING_SLOTS = 2
_VAE_CE_SIGNAL_BYTES = 4
_VAE_CE_MIN_CHANNELS = 4
_VAE_CE_TIMEOUT_MS = 600_000

try:
    from cuda.bindings import runtime as _cudart_runtime

    _CUDART_MEMCPY_ASYNC = getattr(_cudart_runtime, "cudaMemcpyAsync", None)
    _CUDART_MEMCPY_KIND = getattr(_cudart_runtime, "cudaMemcpyKind", None)
    _CUDART_D2D = (
        getattr(_CUDART_MEMCPY_KIND, "cudaMemcpyDeviceToDevice", None)
        if _CUDART_MEMCPY_KIND is not None
        else None
    )
except Exception:  # noqa: BLE001
    _cudart_runtime = None
    _CUDART_MEMCPY_ASYNC = None
    _CUDART_D2D = None

_VAE_RECV_MODE_ALIASES: dict[str, str] = {
    "ce_p2p": "ce_p2p",
    "ce": "ce_p2p",
    "symm_mem": "ce_p2p",
    "p2p": "ce_p2p",
    "copy_engine": "ce_p2p",
    "delayed_nccl": "delayed_nccl",
    "delayed": "delayed_nccl",
    "post_decode_nccl": "delayed_nccl",
    "nccl_delayed": "delayed_nccl",
    "incumbent_early_nccl": "incumbent_early_nccl",
    "incumbent": "incumbent_early_nccl",
    "early_nccl": "incumbent_early_nccl",
    "early": "incumbent_early_nccl",
    "nccl_early": "incumbent_early_nccl",
    "w5": "incumbent_early_nccl",
}


def available_device_bytes(device: torch.device) -> int:
    """Memory a decoder call can grow into: free on the device plus idle blocks the allocator holds."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def resolve_vae_recv_mode(override: str | None = None) -> str:
    """Resolve 2-rank VAE tile receive mode from ``override`` or ``TRTLLM_H3_VAE_RECV_MODE``.

    Canonical modes:
      - ``"ce_p2p"`` (default): Zero-SM Copy-Engine peer DMA + lightweight signal handshake
        (falls back cleanly to ``"delayed_nccl"`` if SymmMem P2P is unavailable).
      - ``"delayed_nccl"``: Post NCCL ``irecv`` on ``compute_stream`` after local decode finishes.
      - ``"incumbent_early_nccl"``: Legacy early NCCL ``irecv`` on ``stitch_stream``.
    """
    raw = override if override is not None else os.environ.get("TRTLLM_H3_VAE_RECV_MODE", "ce_p2p")
    key = raw.strip().lower()
    if not key:
        return "ce_p2p"
    mode = _VAE_RECV_MODE_ALIASES.get(key)
    if mode is None:
        raise ValueError(
            f"Unsupported TRTLLM_H3_VAE_RECV_MODE={raw!r}; expected one of "
            "'ce_p2p', 'delayed_nccl', or 'incumbent_early_nccl'."
        )
    return mode


# Wave-8 SP3 multi-clip adaptive VAE tile balancing & Audio VAE placement constants.
# Audio VAE contention on Clips 0..2 adds tile-equivalent load to whichever rank hosts Audio VAE
# (~3.00 clean tile-equivalents at 7.89 ms/tile) to whichever rank hosts Audio VAE.
DEFAULT_AUDIO_TILE_EQUIV: float = 0.5
DEFAULT_ADAPTIVE_HYSTERESIS: float = 0.20
_ADAPTIVE_SPLIT_ALIASES: frozenset[str] = frozenset(
    {
        "b4",
        "b5",
        "b5b",
        "b5_adapt",
        "b5_r0_adapt",
        "adaptive",
        "auto_adaptive",
        "binning_adaptive",
    }
)
# Master post-stage preset profiles (TRTLLM_H3_VAE_POST_PROFILE -> (tile_split, audio_rank)).
# Wave-8 promoted default: B5b ("b5_adapt" = adaptive tile splitting + Audio@auto_fast + ce_p2p).
DEFAULT_VAE_POST_PROFILE: str = "b5_r0_adapt"
_VAE_POST_PROFILES: dict[str, tuple[str, str]] = {
    "b0": ("audio_clip0_15_13", "1"),
    "b1": ("audio_clips0_2_15_13", "1"),
    "b2": ("audio_clips0_3_15_13", "1"),
    "b3": ("audio_clips0_4_15_13", "1"),
    "b4": ("adaptive", "1"),
    "b5_sym": ("14,14", "auto_fast"),
    "b5a": ("14,14", "auto_fast"),
    "b5_adapt": ("adaptive", "auto_fast"),
    "b5b": ("adaptive", "auto_fast"),
    "b5": ("adaptive", "auto_fast"),
    "b5_r0_sym": ("14,14", "0"),
    "b5_r0_adapt": ("adaptive", "0"),
}


def resolve_vae_post_profile_defaults() -> tuple[str | None, str | None]:
    """Return ``(tile_split_default, audio_rank_default)`` for ``TRTLLM_H3_VAE_POST_PROFILE``.

    Defaults to ``DEFAULT_VAE_POST_PROFILE`` (``"b5_adapt"`` -> ``("adaptive", "auto_fast")``)
    when ``TRTLLM_H3_VAE_POST_PROFILE`` is unset or empty. Set ``TRTLLM_H3_VAE_POST_PROFILE=off``
    (or ``b0``) as a zero-edit kill-switch back to static defaults.
    """
    raw = os.environ.get("TRTLLM_H3_VAE_POST_PROFILE", "").strip().lower()
    if not raw:
        raw = DEFAULT_VAE_POST_PROFILE
    if raw in ("off", "none", "w7", "legacy", "0", "false"):
        return None, None
    entry = _VAE_POST_PROFILES.get(raw)
    if entry is None:
        raise ValueError(
            f"Unsupported TRTLLM_H3_VAE_POST_PROFILE={raw!r}; expected one of "
            f"{sorted(_VAE_POST_PROFILES.keys())} or 'off'."
        )
    return entry


def resolve_effective_tile_split_env() -> str:
    """Resolve effective ``TRTLLM_H3_VAE_TILE_SPLIT`` honoring explicit env over profile."""
    explicit = os.environ.get("TRTLLM_H3_VAE_TILE_SPLIT", "").strip()
    if explicit:
        return explicit
    prof_split, _ = resolve_vae_post_profile_defaults()
    return prof_split or ""


def is_adaptive_tile_split_spec(raw: str | None = None) -> bool:
    """Return True when the active tile split policy uses binning-aware adaptive rebalancing."""
    spec = (resolve_effective_tile_split_env() if raw is None else raw).strip().lower()
    return spec in _ADAPTIVE_SPLIT_ALIASES


def _place_shifted_clips(
    num_chunks: int,
    base_n0: int,
    base_n1: int,
    shift_k: int,
    audio_rank: int | None,
) -> list[tuple[int, int]]:
    """Assign ``|shift_k|`` clips to ``±1`` tile while keeping every clip in ``{base-1, base, base+1}``.

    Placement minimizes mid-video rank skew and Rank-0 ``stitch_stream`` wait_signal duration:
      - When ``shift_k`` relieves the Audio host rank (``shift_k > 0`` with Audio@R1, or
        ``shift_k < 0`` with Audio@R0), shift **early Clips ``0..|k|-1``** first so Audio
        contention across Clips 0..2 is immediately offset.
      - When ``shift_k`` adds load to the Audio host rank (e.g. ``shift_k > 0`` with Audio@R0 on
        strongly binned R0>>R1), shift **late Clips ``N-|k|..N-1``** AFTER Audio finishes.
      - Without Audio (``audio_rank is None``), distribute shifted clips evenly (Bresenham).
    """
    if shift_k == 0 or num_chunks <= 0:
        return [(base_n0, base_n1)] * num_chunks
    delta = 1 if shift_k > 0 else -1
    k_abs = min(abs(int(shift_k)), num_chunks)
    shifted_pair = (base_n0 + delta, base_n1 - delta)
    base_pair = (base_n0, base_n1)

    if (delta > 0 and audio_rank == 1) or (delta < 0 and audio_rank == 0):
        indices = set(range(k_abs))
    elif (delta > 0 and audio_rank == 0) or (delta < 0 and audio_rank == 1):
        indices = set(range(num_chunks - k_abs, num_chunks))
    else:
        # Evenly spread across clips via deterministic Bresenham rounding.
        indices = {
            int((j * num_chunks + (num_chunks // 2)) // k_abs) % num_chunks for j in range(k_abs)
        }
        if len(indices) < k_abs:
            for c in range(num_chunks):
                if c not in indices:
                    indices.add(c)
                    if len(indices) == k_abs:
                        break
    return [shifted_pair if idx in indices else base_pair for idx in range(num_chunks)]


def compute_adaptive_2rank_clip_splits(
    num_tiles: int,
    num_chunks: int,
    count: int,
    *,
    speed_ratio_r0_over_r1: float = 1.0,
    audio_rank: int | None = 1,
    audio_tile_equiv: float = DEFAULT_AUDIO_TILE_EQUIV,
    prev_shift_k: int | None = None,
    hysteresis: float = DEFAULT_ADAPTIVE_HYSTERESIS,
    max_abs_k: int | None = None,
) -> tuple[list[tuple[int, int]], int, float]:
    """Closed-form deterministic per-clip ``(n0, n1)`` solver for 2-rank Video + Audio VAE.

    Solves for total tile shift ``k`` (from Rank 1 to Rank 0) minimizing total makespan:
        ``T0(k) = (N_c * n0 + k) + A0``,  ``T1(k) = (N_c * n1 - k) * s + A1``,
    where ``s = speed_R0 / speed_R1 = t_R1_per_tile / t_R0_per_tile`` (>1 when R0 is faster,
    =1 on symmetric nodes, <1 on reversed-binning nodes where R1 is faster) and ``A_r`` is the
    Audio VAE tile-equivalent contention on host rank ``r``.

    Every clip stays strictly within ``{base_n0 - 1, base_n0, base_n0 + 1}`` (``{13, 14, 15}``
    for 28 tiles), ensuring zero new compiled tile batch shapes beyond ``{13, 14, 15}``.

    Returns ``(clip_splits, chosen_k, k_star)``.
    """
    base_n0 = (num_tiles + 1) // 2
    base_n1 = num_tiles - base_n0
    if num_chunks <= 0 or num_tiles < 2:
        return [(base_n0, base_n1)] * max(0, num_chunks), 0, 0.0

    s = max(0.75, min(1.35, float(speed_ratio_r0_over_r1)))
    alpha = max(0.0, min(8.0, float(audio_tile_equiv)))
    a0 = alpha if audio_rank == 0 else 0.0
    a1 = (alpha * s) if audio_rank == 1 else 0.0

    k_star = (float(num_chunks) * (float(base_n1) * s - float(base_n0)) + (a1 - a0)) / (1.0 + s)

    can_inc_r0 = (base_n0 + 1 <= count) and (base_n1 - 1 >= 1)
    can_inc_r1 = (base_n1 + 1 <= count) and (base_n0 - 1 >= 1)
    k_max = num_chunks if can_inc_r0 else 0
    k_min = -num_chunks if can_inc_r1 else 0
    if max_abs_k is not None:
        lim = max(0, int(max_abs_k))
        k_max = min(k_max, lim)
        k_min = max(k_min, -lim)

    def _makespan(k_cand: int) -> float:
        t0 = float(num_chunks * base_n0 + k_cand) + a0
        t1 = float(num_chunks * base_n1 - k_cand) * s + a1
        return max(t0, t1)

    if (
        prev_shift_k is not None
        and k_min <= prev_shift_k <= k_max
        and abs(k_star - float(prev_shift_k)) <= (0.5 + max(0.0, float(hysteresis)))
    ):
        chosen_k = int(prev_shift_k)
    else:
        k_lo = max(k_min, min(k_max, math.floor(k_star)))
        k_hi = max(k_min, min(k_max, math.ceil(k_star)))
        if k_lo == k_hi:
            chosen_k = k_lo
        else:
            m_lo = _makespan(k_lo)
            m_hi = _makespan(k_hi)
            if abs(m_lo - m_hi) <= 1e-6:
                chosen_k = k_lo if abs(k_lo) <= abs(k_hi) else k_hi
            else:
                chosen_k = k_lo if m_lo < m_hi else k_hi

    splits = _place_shifted_clips(num_chunks, base_n0, base_n1, chosen_k, audio_rank)
    return splits, chosen_k, k_star


def _parse_clip_tile_shifts(num_chunks: int) -> list[int]:
    """Parse ``TRTLLM_H3_VAE_CLIP_SHIFT`` into per-clip Rank0->Rank1 tile shifts.

    Positive ``s`` shifts ``s`` tiles from Rank 0 to Rank 1 (e.g. ``1`` -> ``13/15`` for 28 tiles);
    negative ``s`` shifts from Rank 1 to Rank 0. Defaults to ``"0"`` (symmetric ``14/14``).
    """
    raw = os.environ.get("TRTLLM_H3_VAE_CLIP_SHIFT", "0").strip().lower()
    if raw in ("", "0", "off", "false", "none", "sym", "symmetric"):
        return [0] * num_chunks
    shifts: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        shifts.append(int(tok))
    if len(shifts) < num_chunks:
        shifts.extend([0] * (num_chunks - len(shifts)))
    return shifts[:num_chunks]


def _parse_tile_split_spec(
    raw: str,
    num_tiles: int,
    num_chunks: int,
    count: int,
) -> list[tuple[int, int]] | None:
    """Parse ``TRTLLM_H3_VAE_TILE_SPLIT`` into deterministic per-clip ``(n0, n1)`` pairs.

    Accepted forms:
      - ``""`` / ``"auto"`` / ``"default"`` -> returns ``None`` (fall back to ``CLIP_SHIFT``)
      - ``"sym"`` / ``"symmetric"`` -> symmetric ``(ceil(N/2), floor(N/2))`` for all clips
      - ``"rebalance_13_15"`` -> ``(13, 15)`` for 28 tiles (or shift +1 for other ``num_tiles``)
      - ``"13,15"`` or ``"13/15"`` -> applied to all clips
      - ``"13,15;14,14"`` -> per-clip list; trailing clips repeat the final entry
    """
    spec = raw.strip().lower()
    if not spec or spec in ("auto", "default") or spec in _ADAPTIVE_SPLIT_ALIASES:
        return None
    base_n0 = (num_tiles + 1) // 2
    base_n1 = num_tiles - base_n0
    if spec in ("sym", "symmetric", "b5_sym", "b5a", "b5_r0_sym"):
        return [(base_n0, base_n1)] * num_chunks
    if spec in ("rebalance_13_15", "13_15", "13-15"):
        spec = "13,15"
    elif spec in ("b0", "audio_clip0_15_13", "clip0_15_13", "15_13_clip0"):
        spec = "15,13;14,14"
    elif spec in ("audio_clips0_1_15_13", "clips0_1_15_13", "2clips_15_13"):
        spec = "15,13;15,13;14,14"
    elif spec in ("b1", "audio_clips0_2_15_13", "clips0_2_15_13", "3clips_15_13"):
        spec = "15,13;15,13;15,13;14,14"
    elif spec in ("b2", "audio_clips0_3_15_13", "clips0_3_15_13", "4clips_15_13"):
        spec = "15,13;15,13;15,13;15,13;14,14"
    elif spec in ("b3", "audio_clips0_4_15_13", "clips0_4_15_13", "5clips_15_13"):
        spec = "15,13;15,13;15,13;15,13;15,13;14,14"

    def _clamp_pair(n0_req: int, n1_req: int) -> tuple[int, int]:
        if n0_req + n1_req == num_tiles:
            n0_c, _ = n0_req, n1_req
        else:
            # Preserve requested rank asymmetry delta when num_tiles differs from 28.
            shift = (n1_req - n0_req) // 2
            n0_c = base_n0 - shift
        lo = max(1, num_tiles - count)
        hi = min(count, num_tiles - 1)
        if lo > hi:
            return base_n0, base_n1
        n0_c = min(max(n0_c, lo), hi)
        return n0_c, num_tiles - n0_c

    pairs: list[tuple[int, int]] = []
    for seg in spec.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        sep = "/" if "/" in seg else ","
        parts = [p.strip() for p in seg.split(sep) if p.strip()]
        if len(parts) != 2:
            raise ValueError(
                f"Invalid TRTLLM_H3_VAE_TILE_SPLIT token {seg!r}; expected 'n0,n1' or 'n0/n1'."
            )
        n0_v, n1_v = int(parts[0]), int(parts[1])
        if n0_v <= 0 or n1_v <= 0:
            raise ValueError(
                f"TRTLLM_H3_VAE_TILE_SPLIT counts must be positive, got ({n0_v}, {n1_v})."
            )
        pairs.append(_clamp_pair(n0_v, n1_v))

    if not pairs:
        return None
    if len(pairs) < num_chunks:
        pairs.extend([pairs[-1]] * (num_chunks - len(pairs)))
    return pairs[:num_chunks]


def _async_stitch_enabled() -> bool:
    raw = os.environ.get("TRTLLM_H3_VAE_ASYNC_STITCH", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _fused_stitch_enabled() -> bool:
    raw = os.environ.get("TRTLLM_H3_VAE_FUSED_STITCH", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


# ---------------------------------------------------------------------------
# Zero-SM Copy-Engine Peer DMA Pool (SymmMem + Hardware cudaMemcpyAsync)
# ---------------------------------------------------------------------------


def _align_up(val: int, align: int) -> int:
    return ((int(val) + align - 1) // align) * align


def _bucket_vae_slot_bytes(req_bytes: int, prev_cap: int = 0) -> int:
    target = max(int(req_bytes), _VAE_CE_ALIGN)
    if prev_cap > 0 and target > prev_cap:
        target = max(target, prev_cap + (prev_cap >> 3))
    if target >= _VAE_CE_LARGE_BUCKET:
        return _align_up(target, _VAE_CE_LARGE_BUCKET)
    return _align_up(target, _VAE_CE_ALIGN)


def _try_cudart_memcpy_d2d_async(
    dst_u8: torch.Tensor,
    src_contig: torch.Tensor,
    nbytes: int,
    stream: torch.cuda.Stream,
) -> bool:
    """Issue native hardware Copy-Engine ``cudaMemcpyAsync(..., cudaMemcpyDeviceToDevice, stream)``."""
    if _CUDART_MEMCPY_ASYNC is None or _CUDART_D2D is None:
        return False
    try:
        res = _CUDART_MEMCPY_ASYNC(
            int(dst_u8.data_ptr()),
            int(src_contig.data_ptr()),
            int(nbytes),
            _CUDART_D2D,
            int(stream.cuda_stream),
        )
        err = res[0] if isinstance(res, tuple) else res
        return int(err) == 0
    except Exception:  # noqa: BLE001
        return False


def _vae_ce_agree(
    group: dist.ProcessGroup,
    ok: bool,
    reason: str,
    *,
    same: tuple[str, int] | None = None,
) -> tuple[bool, str]:
    verdicts: list[tuple[bool, str, int | None] | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(
        verdicts, (bool(ok), reason, same[1] if same is not None else None), group=group
    )
    failures = [
        f"rank {r}: {entry[1]}"
        for r, entry in enumerate(verdicts)
        if entry is not None and not entry[0]
    ]
    if not failures and same is not None:
        values = [entry[2] for entry in verdicts if entry is not None]
        if len(set(values)) > 1:
            failures = [f"ranks differ on {same[0]}: {values}"]
    return (True, "") if not failures else (False, "; ".join(failures))


def _vae_ce_peer_atomics_error(group: dist.ProcessGroup, device: torch.device) -> str:
    """Verify both ranks are distinct locally visible GPUs supporting native peer atomics."""
    world_size = dist.get_world_size(group)
    members: list[str] = [""] * world_size
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
    except (AttributeError, RuntimeError):
        uuid = ""
    dist.all_gather_object(members, uuid, group=group)
    if not all(members) or len(set(members)) != len(members):
        return "group does not identify distinct CUDA devices"
    try:
        from cuda.bindings import runtime as cudart

        visible = {
            str(torch.cuda.get_device_properties(i).uuid): i
            for i in range(torch.cuda.device_count())
        }
        src = torch.cuda.current_device()
        for rank, peer_uuid in enumerate(members):
            dst = visible.get(peer_uuid)
            if dst is None:
                return f"rank {rank} GPU not visible locally; CE P2P requires single-node P2P"
            if src != dst:
                err, supported = cudart.cudaDeviceGetP2PAttribute(
                    cudart.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, src, dst
                )
                if int(err) != 0 or not supported:
                    return f"native peer atomics unavailable to rank {rank}"
    except (ImportError, AttributeError, RuntimeError, ValueError) as exc:
        return f"cannot query native peer atomics: {exc}"
    return ""


def _vae_ce_local_preconditions(group: dist.ProcessGroup, device: torch.device) -> list[str]:
    reasons: list[str] = []
    if not dist.is_initialized():
        reasons.append("torch.distributed is not initialized")
        return reasons
    if dist.get_world_size(group) != 2:
        reasons.append(f"world_size={dist.get_world_size(group)} != 2")
    if device.type != "cuda" or not torch.cuda.is_available():
        reasons.append(f"device {device} is not CUDA")
    else:
        current = torch.cuda.current_device()
        idx = current if device.index is None else device.index
        if idx != current:
            reasons.append(f"device {device} is not current CUDA device cuda:{current}")
    try:
        import torch.distributed._symmetric_memory as symm_mem

        if device.type == "cuda" and torch.cuda.is_available():
            backend = symm_mem.get_backend(device)
            if backend != "CUDA":
                reasons.append(f"symmetric-memory backend is {backend!r}, need 'CUDA'")
    except ImportError as exc:
        reasons.append(f"torch.distributed._symmetric_memory unavailable ({exc})")
    pg_nccl = getattr(dist, "ProcessGroupNCCL", None)
    if pg_nccl is not None and hasattr(group, "_get_backend"):
        try:
            pg_backend = group._get_backend(device)
            if not isinstance(pg_backend, pg_nccl):
                reasons.append(
                    f"group backend is {type(pg_backend).__name__}, need ProcessGroupNCCL"
                )
        except RuntimeError as exc:
            reasons.append(f"group has no backend for {device}: {exc}")
    return reasons


class _VaeCeP2pPool:
    """Single-node 2-rank SymmMem Copy-Engine ring for zero-SM VAE tile transfers (R1 -> R0).

    Layout (identical on both ranks, 256-byte aligned):
      - ``ring_slots = 2`` contiguous byte slots of ``slot_bytes`` each.
      - Signal channels ``0, 1``: ``DATA_READY`` (Rank 1 ``put_signal`` -> Rank 0 ``wait_signal``).
      - Signal channels ``2, 3``: ``SLOT_FREE``  (Rank 0 ``put_signal`` -> Rank 1 ``wait_signal``).

    Back-pressure invariant across arbitrary sequences of requests (even with odd clip counts):
      - At pool creation/reallocation, all signal words are ``0`` and
        ``r1_slot_needs_free_sig = [False, False]``.
      - Rank 1 waits on ``SLOT_FREE[slot]`` before overwriting ``peer_slot[slot]`` whenever
        ``r1_slot_needs_free_sig[slot]`` is ``True``, pushes via Copy Engine ``cudaMemcpyAsync``
        on ``ce_stream``, signals ``DATA_READY[slot]``, and sets ``r1_slot_needs_free_sig[slot] = True``.
      - Rank 0 always signals ``SLOT_FREE[slot]`` on ``stitch_stream`` AFTER completing the clip's
        stitch kernel on ``local_slot[slot]``.
      - Therefore every ``DATA_READY`` and ``SLOT_FREE`` pair matches 1-to-1 across all clips and
        across back-to-back requests with zero races and zero deadlocks.
    """

    def __init__(self, group: dist.ProcessGroup, device: torch.device) -> None:
        self.group = group
        self.group_name = getattr(group, "group_name", str(id(group)))
        self.rank = dist.get_rank(group)
        self.peer = 1 - self.rank
        self.device = torch.device(device)
        self.timeout_ms = _VAE_CE_TIMEOUT_MS

        self._declined = False
        self._probed = False
        self._generation = 0

        self._buf: torch.Tensor | None = None
        self._handle = None
        self._peer_buf: torch.Tensor | None = None
        self._slot_bytes = 0
        self._use_cudart_memcpy = False
        self._r1_slot_needs_free_sig: list[bool] = [False] * _VAE_CE_RING_SLOTS

        # Dedicated high-priority stream on Rank 1 for asynchronous hardware CE DMA pushes.
        self.ce_stream = torch.cuda.Stream(device=self.device, priority=-1)

    @property
    def slot_bytes(self) -> int:
        return self._slot_bytes

    @property
    def copy_kind(self) -> str:
        if self._handle is None:
            return "none"
        return "cudart_memcpy_d2d_async" if self._use_cudart_memcpy else "tensor_copy_"

    @staticmethod
    def data_channel(slot: int) -> int:
        return int(slot) & 1

    @staticmethod
    def free_channel(slot: int) -> int:
        return 2 + (int(slot) & 1)

    def _drop_buffers(self) -> None:
        self._peer_buf = None
        self._handle = None
        self._buf = None
        self._slot_bytes = 0
        self._use_cudart_memcpy = False
        self._r1_slot_needs_free_sig = [False] * _VAE_CE_RING_SLOTS

    def ensure_capacity(self, req_slot_bytes: int) -> bool:
        """Collectively ensure the 2-slot SymmMem ring can hold ``req_slot_bytes`` per slot."""
        if self._declined:
            return False
        if self._handle is not None and req_slot_bytes <= self._slot_bytes:
            return True
        if torch.cuda.is_current_stream_capturing():
            return False

        with torch.inference_mode(False), torch.no_grad():
            if not self._probed:
                reasons = _vae_ce_local_preconditions(self.group, self.device)
                ok, why = _vae_ce_agree(self.group, not reasons, "; ".join(reasons))
                if ok:
                    atomics_err = _vae_ce_peer_atomics_error(self.group, self.device)
                    ok, why = _vae_ce_agree(self.group, not atomics_err, atomics_err)
                self._probed = True
                if not ok:
                    self._declined = True
                    logger.warning(
                        f"MiniMax-H3 VAE CE P2P disabled for {self.group_name} ({why}); "
                        "falling back to delayed_nccl."
                    )
                    return False

            req_list: list[int | None] = [None, None]
            dist.all_gather_object(req_list, int(req_slot_bytes), group=self.group)
            req_max = max(max(int(x) for x in req_list if x is not None), _VAE_CE_ALIGN)
            aligned_slot = _bucket_vae_slot_bytes(req_max, self._slot_bytes)

            if self._handle is not None:
                if req_max <= self._slot_bytes:
                    return True
                torch.cuda.synchronize(self.device)
                dist.barrier(group=self.group)
                self._drop_buffers()
                dist.barrier(group=self.group)

            return self._allocate(aligned_slot)

    def _allocate(self, slot_bytes: int) -> bool:
        import torch.distributed._symmetric_memory as symm_mem

        total_bytes = _VAE_CE_RING_SLOTS * slot_bytes
        buf = None
        detail = ""
        try:
            buf = symm_mem.empty(total_bytes, dtype=torch.uint8, device=self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"symm_mem.empty({total_bytes}) failed: {type(exc).__name__}: {exc}"
        ok, why = _vae_ce_agree(self.group, not detail, detail)
        if not ok:
            del buf
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(
                f"MiniMax-H3 VAE CE P2P alloc declined ({why}); falling back to delayed_nccl."
            )
            return False

        handle = None
        pad_nbytes = 0
        base_offset = 0
        detail = ""
        try:
            handle = symm_mem.rendezvous(buf, self.group)
            pad_nbytes = int(handle.signal_pad_size)
            base_offset = int(handle.offset)
            channels = pad_nbytes // (_VAE_CE_SIGNAL_BYTES * 2)
            has_sig = callable(getattr(handle, "put_signal", None)) and callable(
                getattr(handle, "wait_signal", None)
            )
            if handle.world_size != 2 or handle.rank != self.rank:
                detail = f"unexpected handle rank {handle.rank}/{handle.world_size}"
            elif base_offset < 0 or (base_offset % 16) != 0 or (buf.data_ptr() & 15) != 0:
                detail = f"unaligned symm_mem base offset {base_offset}"
            elif base_offset + total_bytes > int(handle.buffer_size):
                detail = f"symm_mem buffer_size {handle.buffer_size} < {base_offset + total_bytes}"
            elif not has_sig:
                detail = "symm_mem handle lacks put_signal/wait_signal"
            elif channels < _VAE_CE_MIN_CHANNELS:
                detail = f"signal pad offers {channels} channels, need {_VAE_CE_MIN_CHANNELS}"
            else:
                handle.get_signal_pad(self.rank, (pad_nbytes,), torch.uint8).zero_()
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            detail = f"symm_mem.rendezvous failed: {type(exc).__name__}: {exc}"

        ok, why = _vae_ce_agree(
            self.group, not detail, detail, same=("signal_pad_size", pad_nbytes)
        )
        if not ok:
            del handle, buf
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(
                f"MiniMax-H3 VAE CE P2P rendezvous declined ({why}); falling back to delayed_nccl."
            )
            return False

        assert buf is not None and handle is not None
        peer_buf = None
        detail = ""
        use_cudart_local = False
        gen = self._generation + 1
        marker_mine = (self.rank + 1) * 1_000_033 + gen
        marker_peer = (self.peer + 1) * 1_000_033 + gen
        try:
            peer_buf = handle.get_buffer(self.peer, (total_bytes,), torch.uint8, base_offset)
            src_marker = torch.tensor([marker_mine], dtype=torch.int64, device=self.device).view(
                torch.uint8
            )
            with torch.cuda.stream(self.ce_stream):
                if _try_cudart_memcpy_d2d_async(peer_buf[:8], src_marker, 8, self.ce_stream):
                    use_cudart_local = True
                else:
                    peer_buf[:8].copy_(src_marker)
            self.ce_stream.synchronize()
        except Exception as exc:  # noqa: BLE001
            detail = f"peer CE marker push failed: {type(exc).__name__}: {exc}"

        ok, why = _vae_ce_agree(self.group, not detail, detail)
        if not ok:
            del peer_buf, handle, buf
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(
                f"MiniMax-H3 VAE CE P2P peer check declined ({why}); falling back to delayed_nccl."
            )
            return False

        dist.barrier(group=self.group)
        detail = ""
        try:
            seen = int(buf[:8].view(torch.int64).item())
            if seen != marker_peer:
                detail = f"peer marker mismatch: got {seen}, expected {marker_peer}"
        except Exception as exc:  # noqa: BLE001
            detail = f"peer marker read failed: {type(exc).__name__}: {exc}"
        ok, why = _vae_ce_agree(self.group, not detail, detail)
        buf[:8].zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        if not ok:
            del peer_buf, handle, buf
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(
                f"MiniMax-H3 VAE CE P2P addressing check declined ({why}); "
                "falling back to delayed_nccl."
            )
            return False

        # One-time unidirectional put_signal/wait_signal self-test (R1->R0 ch 0, R0->R1 ch 2).
        sig_detail = ""
        selftest_timeout_ms = 5_000
        try:
            with torch.cuda.stream(self.ce_stream):
                if self.rank == 1:
                    handle.put_signal(self.peer, 0, selftest_timeout_ms)
                    handle.wait_signal(self.peer, 2, selftest_timeout_ms)
                else:
                    handle.wait_signal(self.peer, 0, selftest_timeout_ms)
                    handle.put_signal(self.peer, 2, selftest_timeout_ms)
            self.ce_stream.synchronize()
        except Exception as exc:  # noqa: BLE001
            sig_detail = f"put_signal/wait_signal self-test failed: {type(exc).__name__}: {exc}"
        ok, why = _vae_ce_agree(self.group, not sig_detail, sig_detail)
        dist.barrier(group=self.group)
        if not ok:
            del peer_buf, handle, buf
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._declined = True
            logger.warning(
                f"MiniMax-H3 VAE CE P2P signal self-test declined ({why}); "
                "falling back to delayed_nccl."
            )
            return False

        self._buf = buf
        self._handle = handle
        self._peer_buf = peer_buf
        self._slot_bytes = slot_bytes
        self._use_cudart_memcpy = use_cudart_local
        self._generation = gen
        self._r1_slot_needs_free_sig = [False] * _VAE_CE_RING_SLOTS
        logger.info(
            f"MiniMax-H3 VAE CE P2P pool ready on {self.group_name} "
            f"(2x {slot_bytes / 2**20:.1f} MiB = {total_bytes / 2**20:.1f} MiB symm_mem, "
            f"copy={self.copy_kind})."
        )
        return True

    def local_slot_u8(self, slot: int, nbytes: int) -> torch.Tensor:
        assert self._buf is not None
        start = (int(slot) & 1) * self._slot_bytes
        return self._buf[start : start + nbytes]

    def peer_slot_u8(self, slot: int, nbytes: int) -> torch.Tensor:
        assert self._peer_buf is not None
        start = (int(slot) & 1) * self._slot_bytes
        return self._peer_buf[start : start + nbytes]

    def local_slot_view(
        self, slot: int, shape: tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        elem_size = getattr(dtype, "itemsize", None)
        if elem_size is None:
            elem_size = torch.empty((), dtype=dtype).element_size()
        numel = 1
        for d in shape:
            numel *= int(d)
        nbytes = numel * int(elem_size)
        return self.local_slot_u8(slot, nbytes).view(dtype).view(shape)

    def push_clip_async(self, slot: int, src_contig: torch.Tensor, nbytes: int) -> None:
        """Issue zero-SM hardware Copy-Engine peer DMA into peer's ``slot`` on ``self.ce_stream``."""
        dst_u8 = self.peer_slot_u8(slot, nbytes)
        if self._use_cudart_memcpy and _try_cudart_memcpy_d2d_async(
            dst_u8, src_contig, nbytes, self.ce_stream
        ):
            return
        src_u8 = src_contig.detach().reshape(-1).view(torch.uint8)
        dst_u8.copy_(src_u8)

    def put_signal(self, channel: int) -> None:
        assert self._handle is not None
        self._handle.put_signal(self.peer, int(channel), self.timeout_ms)

    def wait_signal(self, channel: int) -> None:
        assert self._handle is not None
        self._handle.wait_signal(self.peer, int(channel), self.timeout_ms)


_VAE_CE_POOLS: dict[tuple[str, int], _VaeCeP2pPool] = {}


def _get_vae_ce_pool(group: dist.ProcessGroup, device: torch.device) -> _VaeCeP2pPool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    group_key = getattr(group, "group_name", str(id(group)))
    key = (group_key, idx)
    pool = _VAE_CE_POOLS.get(key)
    if pool is None or pool.group is not group:
        pool = _VaeCeP2pPool(group, torch.device("cuda", idx))
        _VAE_CE_POOLS[key] = pool
    return pool


class TiledAutoencoderKLMiniMaxH3(AutoencoderKLMiniMaxH3):
    """Decode spatial tiles in batches on one rank, or distributed over a process group.

    In 2-rank serving mode (``world_size == 2`` and ``rank0_only_output == True``), supports:
      - ``ce_p2p`` (default): Zero-SM Copy-Engine peer DMA via SymmMem + lightweight
        ``put_signal``/``wait_signal`` ring (clean collective fallback to ``delayed_nccl``).
      - ``delayed_nccl``: Post-decode NCCL ``irecv`` on ``compute_stream`` (0% SM contention
        with Rank 0's local decoder) + overlapped fused Triton stitch on ``stitch_stream``.
      - ``incumbent_early_nccl``: Legacy early NCCL ``irecv`` control.
      - Parameterizable tile split rebalancing (``TRTLLM_H3_VAE_TILE_SPLIT=13,15`` etc.).
    """

    tile_parallel_group: dist.ProcessGroup | None = None
    rank0_only_output: bool = False
    # Decoder activations grow linearly with the tiles per call; this bounds them
    # independently of the free memory.
    max_tiles_per_decoder_call: int = 16
    # Peak decoder bytes per latent element of a tile, from calibrate_tile_decode_memory.
    _decode_bytes_per_latent: float | None = None
    # Diagnostic / Stage-A telemetry (zero overhead when _w6_record_clip_events is False).
    _w6_record_clip_events: bool = False
    last_recv_transport: str = "uninitialized"
    last_ce_copy_kind: str = "none"
    last_clip_splits: list[tuple[int, int]] | None = None

    def configure_parallel(
        self,
        group: dist.ProcessGroup | None = None,
        *,
        rank0_only_output: bool = False,
    ) -> None:
        """Enable tile parallelism using the loaded VAE's spatial geometry."""
        if group is None:
            self.tile_parallel_group = None
            self.rank0_only_output = False
            return
        for size, overlap in (
            (self.tile_sample_min_height, self.tile_sample_min_overlap_height),
            (self.tile_sample_min_width, self.tile_sample_min_overlap_width),
        ):
            if size <= 0 or overlap <= 0 or overlap >= size:
                raise ValueError("VAE tile overlap must be positive and smaller than tile size.")
            if size % self.spatial_compression_ratio or overlap % self.spatial_compression_ratio:
                raise ValueError("VAE tile geometry must align to the spatial compression ratio.")
        self.use_tiling = True
        self.tile_parallel_group = group
        self.rank0_only_output = bool(rank0_only_output)

    def _get_stitch_stream(self, device: torch.device) -> torch.cuda.Stream:
        """Return a dedicated CUDA stream for overlapping receive/wait + fused stitching."""
        cache = getattr(self, "_w5_stitch_streams", None)
        if cache is None:
            cache = {}
            self._w5_stitch_streams = cache
        dev = torch.device(device)
        stream = cache.get(dev)
        if stream is None:
            stream = torch.cuda.Stream(device=dev)
            cache[dev] = stream
        return stream

    def _extract_blend_weights(
        self, overlap: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract and cache exact 1D ``(w_a, w_b)`` blend weights directly from ``self._blend``.

        Guarantees 100% agreement with the installed Diffusers ``AutoencoderKLMiniMaxH3._blend``
        formula across FP16 and BF16 without hardcoding weight conventions.
        """
        cache = getattr(self, "_w5_blend_weight_cache", None)
        if cache is None:
            cache = {}
            self._w5_blend_weight_cache = cache
        dev = torch.device(device)
        key = (int(overlap), dtype, dev)
        entry = cache.get(key)
        if entry is not None:
            return entry
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            ones = torch.ones((1, 1, 1, 1, overlap), dtype=dtype, device=dev)
            zeros = torch.zeros((1, 1, 1, 1, overlap), dtype=dtype, device=dev)
            w_a = self._blend(ones, zeros, overlap, dim=-1).reshape(overlap).to(dtype).contiguous()
            w_b = self._blend(zeros, ones, overlap, dim=-1).reshape(overlap).to(dtype).contiguous()
        entry = (w_a, w_b)
        if len(cache) >= 32:
            cache.clear()
        cache[key] = entry
        return entry

    def _get_stitch_plan(
        self,
        *,
        rows: int,
        cols: int,
        tile_h: int,
        tile_w: int,
        y_overlaps: list[int],
        x_overlaps: list[int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> VaeStitchPlan | None:
        """Build and cache a ``VaeStitchPlan`` for ``(rows, cols, tile_h, tile_w, overlaps, dtype)``."""
        if dtype not in (torch.float16, torch.bfloat16) or device.type != "cuda":
            return None
        cache = getattr(self, "_w5_stitch_plan_cache", None)
        if cache is None:
            cache = {}
            self._w5_stitch_plan_cache = cache
        dev = torch.device(device)
        key = (rows, cols, tile_h, tile_w, tuple(y_overlaps), tuple(x_overlaps), dtype, dev)
        if key in cache:
            return cache[key]
        try:
            plan = build_vae_stitch_plan(
                rows=rows,
                cols=cols,
                tile_h=tile_h,
                tile_w=tile_w,
                y_overlaps=y_overlaps,
                x_overlaps=x_overlaps,
                weight_provider=self._extract_blend_weights,
                dtype=dtype,
                device=dev,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"MiniMax-H3 VAE fused stitch plan unavailable ({exc}); falling back to eager stitch."
            )
            plan = None
        if len(cache) >= 16:
            cache.clear()
        cache[key] = plan
        return plan

    def _get_contiguous_tile_map(
        self, num_tiles: int, n0: int, device: torch.device
    ) -> torch.Tensor:
        """Cache ``[num_tiles, 2]`` int32 map ``[is_recv, slot]`` for contiguous ``[:n0] / [n0:]``."""
        cache = getattr(self, "_w5_tile_map_cache", None)
        if cache is None:
            cache = {}
            self._w5_tile_map_cache = cache
        dev = torch.device(device)
        key = (num_tiles, n0, dev)
        tmap = cache.get(key)
        if tmap is None:
            rows_list = [(0, idx) if idx < n0 else (1, idx - n0) for idx in range(num_tiles)]
            tmap = torch.tensor(rows_list, dtype=torch.int32, device=dev).contiguous()
            if len(cache) >= 32:
                cache.clear()
            cache[key] = tmap
        return tmap

    def _get_recv_ring(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return persistent 2-slot double-buffered NCCL receive ring (zero per-req cudaMalloc)."""
        cache = getattr(self, "_w5_recv_ring_cache", None)
        if cache is None:
            cache = {}
            self._w5_recv_ring_cache = cache
        dev = torch.device(device)
        key = (shape, dtype, dev)
        ring = cache.get(key)
        if ring is None:
            cache.clear()
            ring = (
                torch.empty(shape, dtype=dtype, device=dev),
                torch.empty(shape, dtype=dtype, device=dev),
            )
            cache[key] = ring
        return ring

    def _get_overlap_ring(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return persistent 2-slot temporal overlap ping-pong ring (zero per-req cudaMalloc)."""
        cache = getattr(self, "_w5_overlap_ring_cache", None)
        if cache is None:
            cache = {}
            self._w5_overlap_ring_cache = cache
        dev = torch.device(device)
        key = (shape, dtype, dev)
        ring = cache.get(key)
        if ring is None:
            cache.clear()
            ring = (
                torch.empty(shape, dtype=dtype, device=dev),
                torch.empty(shape, dtype=dtype, device=dev),
            )
            cache[key] = ring
        return ring

    def _alloc_out_video(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        *,
        reuse_out_buffer: bool,
    ) -> torch.Tensor:
        """Allocate final video output buffer, optionally reusing a persistent workspace."""
        if not reuse_out_buffer:
            return torch.empty(shape, dtype=dtype, device=device)
        dev = torch.device(device)
        key = (shape, dtype, dev)
        cached_key = getattr(self, "_w5_out_buf_key", None)
        cached_buf = getattr(self, "_w5_out_buf", None)
        if cached_key == key and cached_buf is not None:
            return cached_buf
        buf = torch.empty(shape, dtype=dtype, device=dev)
        self._w5_out_buf_key = key
        self._w5_out_buf = buf
        return buf

    @torch.inference_mode()
    def calibrate_tile_decode_memory(self, *, autocast_dtype: torch.dtype = torch.float16) -> None:
        """Measure the decoder's peak memory for one tile of this VAE's tile geometry."""
        device = next(self.decoder.parameters()).device
        if device.type != "cuda":
            return
        ratio = self.spatial_compression_ratio
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        tile = torch.zeros(
            (
                1,
                self.config.latent_channels,
                self.tokens_chunk_size + self.token_overlap,
                self.tile_sample_min_height // ratio,
                self.tile_sample_min_width // ratio,
            ),
            device=device,
        )
        with torch.autocast(device_type="cuda", dtype=autocast_dtype):
            self.decoder(self.post_quant_conv(tile))
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - allocated
        self._decode_bytes_per_latent = peak / tile.numel()
        logger.info(
            f"MiniMax-H3 VAE decode: one {tuple(tile.shape[2:])} latent tile peaks at "
            f"{peak / 2**20:.0f} MiB, {available_device_bytes(device) / 2**30:.1f} GiB available "
            f"at load; up to {self.max_tiles_per_decoder_call} tiles per call."
        )

    def _tiles_per_decoder_call(
        self,
        tile: torch.Tensor,
        remaining: int,
        *,
        reserve_bytes: int = 0,
    ) -> int:
        count = min(self.max_tiles_per_decoder_call, remaining)
        if self._decode_bytes_per_latent and tile.device.type == "cuda":
            per_tile = self._decode_bytes_per_latent * tile.numel()
            free_bytes = max(0, available_device_bytes(tile.device) - reserve_bytes)
            budget = free_bytes * TILE_DECODE_MEMORY_FRACTION
            count = min(count, int(budget // per_tile))
        return max(1, count)

    def _group_tiles_per_decoder_call(
        self,
        tile: torch.Tensor,
        remaining: int,
        group: dist.ProcessGroup,
        *,
        reserve_bytes: int = 0,
    ) -> int:
        """Return the minimum tiles per decoder call across ``group`` for balanced gathers."""
        count = torch.tensor(
            self._tiles_per_decoder_call(tile, remaining, reserve_bytes=reserve_bytes),
            device=tile.device,
        )
        dist.all_reduce(count, op=dist.ReduceOp.MIN, group=group)
        return int(count.item())

    def set_w8_post_context(
        self,
        *,
        denoise_speed_ratio: float | None = None,
        audio_rank: int | None = None,
        telemetry_source: str = "",
    ) -> None:
        """Attach bit-identical denoise telemetry & Audio VAE placement for the upcoming decode."""
        self._w8_denoise_speed_ratio = (
            None if denoise_speed_ratio is None else float(denoise_speed_ratio)
        )
        self._w8_active_audio_rank = None if audio_rank is None else int(audio_rank)
        self._w8_telemetry_source = str(telemetry_source or "")

    def reset_w8_adaptive_state(self) -> None:
        """Reset Wave-8 self-measured VAE EMA telemetry and hysteresis state."""
        self._w8_vae_speed_ratio_ema = None
        self._w8_audio_tile_equiv_ema = None
        self._w8_prev_shift_k = None
        self._w8_prev_clip_events = None
        self._w8_prev_clip_splits = None
        self._w8_prev_audio_rank = None
        self._w8_prev_decode_was_warm = False
        self._w8_decode_calls = 0

    def _collect_local_prev_vae_telemetry(self, rank: int) -> tuple[int, int, int]:
        """Extract ``(clean_tile_us, audio_extra_us, audio_flag)`` from completed previous decode events.

        Uses ``event.query()`` only — NEVER synchronizes or stalls the GPU stream. Clean per-tile
        time is computed from Clips ``3..N-1`` when ``N >= 5`` so both Audio VAE overlap (Clips
        0..2) and warmup Clip-0/1 JIT startup jitter are cleanly excluded.
        """
        prev_events = getattr(self, "_w8_prev_clip_events", None)
        prev_splits = getattr(self, "_w8_prev_clip_splits", None)
        if not prev_events or not prev_splits or len(prev_events) != len(prev_splits):
            return 0, 0, 0
        try:
            if not all(ev1.query() for _, ev1 in prev_events):
                return 0, 0, 0
            clip_ms = [float(ev0.elapsed_time(ev1)) for ev0, ev1 in prev_events]
        except Exception:  # noqa: BLE001
            return 0, 0, 0

        local_counts = [int(n0 if rank == 0 else n1) for n0, n1 in prev_splits]
        n_clips = len(clip_ms)
        # Skip Clips 0..2 when >= 5 clips exist to exclude both Audio VAE overlap and cold JIT.
        clean_indices = range(3, n_clips) if n_clips >= 5 else range(n_clips)
        per_tile_ms = [
            clip_ms[idx] / float(local_counts[idx])
            for idx in clean_indices
            if local_counts[idx] > 0 and clip_ms[idx] > 0.0
        ]
        if not per_tile_ms:
            return 0, 0, 0
        clean_tile_ms = float(statistics.median(per_tile_ms))
        clean_tile_us = max(1, int(round(clean_tile_ms * 1000.0)))

        prev_audio_rank = getattr(self, "_w8_prev_audio_rank", None)
        prev_was_warm = bool(getattr(self, "_w8_prev_decode_was_warm", False))
        audio_extra_us = 0
        audio_flag = 0
        if prev_was_warm and prev_audio_rank == rank and n_clips >= 5:
            extra_ms = sum(
                clip_ms[idx] - float(local_counts[idx]) * clean_tile_ms for idx in range(3)
            )
            audio_extra_us = max(0, int(round(extra_ms * 1000.0)))
            audio_flag = 1
        return clean_tile_us, audio_extra_us, audio_flag

    def _group_tiles_and_exchange_telemetry_2rank(
        self,
        tile: torch.Tensor,
        remaining: int,
        group: dist.ProcessGroup,
        *,
        rank: int,
        reserve_bytes: int = 0,
    ) -> int:
        """Piggyback 2-rank previous-request VAE telemetry onto the single hoisted collective.

        Replaces the 8-byte ``all_reduce(count, MIN)`` with one 32-byte ``all_gather_into_tensor``
        of ``[local_count, clean_tile_us, audio_extra_us, audio_flag]`` — zero extra collectives,
        zero extra host syncs, and bit-identical adaptive EMA state on both ranks.
        """
        local_count = int(
            self._tiles_per_decoder_call(tile, remaining, reserve_bytes=reserve_bytes)
        )
        clean_us, audio_extra_us, audio_flag = self._collect_local_prev_vae_telemetry(rank)

        bufs = getattr(self, "_w8_telem_bufs", None)
        if bufs is None or bufs[0].device != tile.device:
            with torch.inference_mode(False), torch.no_grad():
                send_t = torch.empty((4,), dtype=torch.int64, device=tile.device)
                recv_t = torch.empty((2, 4), dtype=torch.int64, device=tile.device)
            bufs = (send_t, recv_t)
            self._w8_telem_bufs = bufs
        send_t, recv_t = bufs

        _all_gather_fn = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        with torch.inference_mode(False), torch.no_grad():
            send_t[0] = local_count
            send_t[1] = clean_us
            send_t[2] = audio_extra_us
            send_t[3] = audio_flag
            _all_gather_fn(recv_t, send_t, group=group)
            rows = recv_t.tolist()

        r0_cnt, r0_tile_us, r0_aud_us, r0_aud_flag = (int(x) for x in rows[0])
        r1_cnt, r1_tile_us, r1_aud_us, r1_aud_flag = (int(x) for x in rows[1])
        agreed_count = min(r0_cnt, r1_cnt)

        # Update bit-identical EMA of measured Video VAE speed ratio s = t_R1_tile / t_R0_tile.
        if r0_tile_us > 0 and r1_tile_us > 0:
            meas_ratio = max(0.75, min(1.35, float(r1_tile_us) / float(r0_tile_us)))
            prev_ema = getattr(self, "_w8_vae_speed_ratio_ema", None)
            self._w8_vae_speed_ratio_ema = (
                meas_ratio if prev_ema is None else (0.5 * meas_ratio + 0.5 * float(prev_ema))
            )

        # Update bit-identical EMA of measured Audio VAE contention in tile-equivalents.
        meas_audio_tiles: float | None = None
        if r1_aud_flag == 1 and r1_tile_us > 0:
            meas_audio_tiles = float(r1_aud_us) / float(r1_tile_us)
        elif r0_aud_flag == 1 and r0_tile_us > 0:
            meas_audio_tiles = float(r0_aud_us) / float(r0_tile_us)
        if meas_audio_tiles is not None:
            clamped_tiles = max(1.0, min(5.0, meas_audio_tiles))
            prev_a_ema = getattr(self, "_w8_audio_tile_equiv_ema", None)
            self._w8_audio_tile_equiv_ema = (
                clamped_tiles
                if prev_a_ema is None
                else (0.5 * clamped_tiles + 0.5 * float(prev_a_ema))
            )

        # Consume previous events so they are never double-counted.
        self._w8_prev_clip_events = None
        return agreed_count

    @torch.inference_mode()
    def prewarm_adaptive_tile_counts(
        self,
        tile_counts: tuple[int, ...] = (13, 14, 15),
        *,
        clip_t: int | None = None,
        tile_hw: tuple[int, int] | None = None,
        autocast_dtype: torch.dtype | None = None,
    ) -> list[int]:
        """Pre-warm ``torch.compile``, CuTe-DSL QKV, QuACK, and cuDNN caches for unseen ``B`` values.

        Ensures dynamic adaptive switching among ``(15, 13)``, ``(14, 14)``, and ``(13, 15)``
        incurs **zero** cold compile misses on measured serving requests (``V00..V19``).
        Returns the list of newly warmed batch sizes on this rank.
        """
        device = next(self.decoder.parameters()).device
        if device.type != "cuda":
            return []
        seen: set[int] = set(getattr(self, "_w8_seen_local_tile_counts", set()))
        missing = [int(b) for b in tile_counts if int(b) > 0 and int(b) not in seen]
        if not missing:
            return []

        eff_clip_t = int(
            clip_t
            if clip_t is not None
            else (
                getattr(self, "_w8_last_clip_t", None)
                or (self.tokens_chunk_size + self.token_overlap)
            )
        )
        ratio = int(self.spatial_compression_ratio)
        if tile_hw is not None:
            th, tw = int(tile_hw[0]), int(tile_hw[1])
        else:
            last_hw = getattr(self, "_w8_last_tile_hw", None)
            if last_hw is not None:
                th, tw = int(last_hw[0]), int(last_hw[1])
            else:
                th = int(self.tile_sample_min_height) // ratio
                tw = int(self.tile_sample_min_width) // ratio

        dtype = (
            autocast_dtype
            if autocast_dtype is not None
            else getattr(self, "_vae_compute_dtype", torch.bfloat16)
        )
        warmed: list[int] = []
        max_b = max(missing)
        dummy_base = torch.zeros(
            (max_b, int(self.config.latent_channels), eff_clip_t, th, tw),
            device=device,
            dtype=torch.float32,
        )
        with torch.autocast(device_type="cuda", dtype=dtype):
            for b in missing:
                _ = self.decoder(self.post_quant_conv(dummy_base[:b]))
                seen.add(b)
                warmed.append(b)
        del dummy_base
        self._w8_seen_local_tile_counts = seen
        return warmed

    def _tile_geometry(
        self, z: torch.Tensor
    ) -> tuple[list[tuple[int, int, int, int]], int, list[int], list[int]]:
        """Latent tile boxes (y, h, x, w) in row-major order, the column count and the overlaps."""
        ratio = self.spatial_compression_ratio
        height, width = z.shape[-2] * ratio, z.shape[-1] * ratio
        y_starts, y_lengths, y_overlaps = self._split_tiles(
            height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_starts, x_lengths, x_overlaps = self._split_tiles(
            width, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = [
            (y // ratio, h // ratio, x // ratio, w // ratio)
            for y, h in zip(y_starts, y_lengths)
            for x, w in zip(x_starts, x_lengths)
        ]
        return tiles, len(x_starts), y_overlaps, x_overlaps

    def decode(
        self,
        z: torch.Tensor,
        *args,
        on_allreduce_done: Callable[[], None] | None = None,
        reuse_out_buffer: bool = False,
        **kwargs,
    ):
        """Decode ``z``, invoking ``on_allreduce_done`` after the hoisted AllReduce.

        Set ``reuse_out_buffer=True`` only when the caller immediately consumes the returned
        tensor before any subsequent ``decode()`` call (e.g. ``decode_video`` converting to
        ``uint8`` NHWC).
        """
        if on_allreduce_done is None and not reuse_out_buffer:
            return super().decode(z, *args, **kwargs)
        prev_cb = getattr(self, "_active_on_allreduce_done", None)
        prev_reuse = getattr(self, "_active_reuse_out_buffer", False)
        if on_allreduce_done is not None:
            self._active_on_allreduce_done = on_allreduce_done
        self._active_reuse_out_buffer = bool(reuse_out_buffer)
        try:
            return super().decode(z, *args, **kwargs)
        finally:
            self._active_on_allreduce_done = prev_cb
            self._active_reuse_out_buffer = prev_reuse

    def _resolve_effective_audio_rank(self) -> int | None:
        """Return active Audio VAE host rank (``0``, ``1``, or ``None`` for video-only)."""
        ctx_rank = getattr(self, "_w8_active_audio_rank", None)
        if ctx_rank is not None:
            return int(ctx_rank)
        raw = os.environ.get("TRTLLM_H3_AUDIO_VAE_RANK", "").strip().lower()
        if not raw:
            _, prof_audio = resolve_vae_post_profile_defaults()
            raw = (prof_audio or "1").strip().lower()
        if raw in ("none", "off", "skip", "-1"):
            return None
        if raw in ("0", "rank0"):
            return 0
        if raw in ("1", "rank1"):
            return 1
        # auto_fast fallback when called directly without Pipeline context
        # Tie-break symmetric nodes (|s - 1| <= 0.5%) to Rank 0 to eliminate Audio P2P.
        ratio_env = os.environ.get("TRTLLM_H3_VAE_ADAPTIVE_SPEED_RATIO", "").strip()
        if ratio_env:
            return 0 if float(ratio_env) >= 0.995 else 1
        ema_ratio = getattr(self, "_w8_vae_speed_ratio_ema", None)
        if ema_ratio is not None:
            return 0 if float(ema_ratio) >= 0.995 else 1
        den_ratio = getattr(self, "_w8_denoise_speed_ratio", None)
        if den_ratio is not None:
            return 0 if float(den_ratio) >= 0.995 else 1
        return 0

    def _compute_2rank_clip_splits(
        self,
        num_tiles: int,
        num_chunks: int,
        count: int,
        tiles: list[tuple[int, int, int, int]],
    ) -> list[tuple[int, int]]:
        """Deterministic per-clip ``(n0, n1)`` tile split identical on both ranks.

        Priority:
          1. Explicit ``TRTLLM_H3_VAE_TILE_SPLIT`` or ``TRTLLM_H3_VAE_POST_PROFILE``:
             - Static presets: ``b0`` (``15,13;14,14``), ``b1`` (Clips 0..2 ``15,13``),
               ``b2`` (Clips 0..3 ``15,13``), ``b3`` (Clips 0..4 ``15,13``), ``14,14``, etc.
             - Adaptive binning-aware solver: ``adaptive`` / ``b4`` / ``b5`` / ``b5_adapt`` ->
               uses bit-identical live speed ratio (env override > self-measured VAE EMA >
               denoise ``OnlineTokenRebalancer``/``U2AsymPlan`` ratio > 1.0) and active
               ``audio_rank`` to place ``|k|`` shifted clips strictly within ``{13, 14, 15}``.
          2. ``TRTLLM_H3_VAE_CLIP_SHIFT`` (signed per-clip Rank0->Rank1 shifts).
          3. Default static fallback: ``audio_clip0_15_13`` when Rank 1
             hosts Audio VAE, else symmetric ``(14, 14)``.
        Applies only when all tiles share shape and clamps cleanly within ``[1, count]``.
        """
        base_n0 = (num_tiles + 1) // 2
        base_n1 = num_tiles - base_n0
        uniform_shape = len({(h, w) for _, h, _, w in tiles}) == 1
        if not uniform_shape:
            self.last_adaptive_meta = {"mode": "non_uniform_sym"}
            return [(base_n0, base_n1)] * num_chunks

        effective_split_raw = resolve_effective_tile_split_env()
        if is_adaptive_tile_split_spec(effective_split_raw):
            audio_rank = self._resolve_effective_audio_rank()
            env_ratio_raw = os.environ.get("TRTLLM_H3_VAE_ADAPTIVE_SPEED_RATIO", "").strip()
            use_self_vae = os.environ.get(
                "TRTLLM_H3_VAE_ADAPTIVE_SELF_TELEMETRY", "1"
            ).strip().lower() not in ("0", "false", "off", "no")
            vae_ema = getattr(self, "_w8_vae_speed_ratio_ema", None) if use_self_vae else None
            denoise_ratio = getattr(self, "_w8_denoise_speed_ratio", None)
            if env_ratio_raw:
                speed_ratio = float(env_ratio_raw)
                ratio_source = "env_override"
            elif vae_ema is not None:
                speed_ratio = float(vae_ema)
                ratio_source = "vae_self_ema"
            elif denoise_ratio is not None:
                speed_ratio = float(denoise_ratio)
                ratio_source = getattr(self, "_w8_telemetry_source", "") or "denoise_prior"
            else:
                speed_ratio = 1.0
                ratio_source = "default_sym"

            env_alpha_raw = os.environ.get("TRTLLM_H3_VAE_AUDIO_TILE_EQUIV", "").strip()
            if env_alpha_raw:
                audio_equiv = float(env_alpha_raw)
            else:
                a_ema = getattr(self, "_w8_audio_tile_equiv_ema", None) if use_self_vae else None
                audio_equiv = float(a_ema) if a_ema is not None else DEFAULT_AUDIO_TILE_EQUIV

            # Do not apply hysteresis when an explicit env speed-ratio override is active (probe/tests).
            prev_k = None if env_ratio_raw else getattr(self, "_w8_prev_shift_k", None)
            splits, chosen_k, k_star = compute_adaptive_2rank_clip_splits(
                num_tiles,
                num_chunks,
                count,
                speed_ratio_r0_over_r1=speed_ratio,
                audio_rank=audio_rank,
                audio_tile_equiv=audio_equiv,
                prev_shift_k=prev_k,
            )
            if not env_ratio_raw:
                self._w8_prev_shift_k = chosen_k
            self.last_adaptive_meta = {
                "mode": "adaptive",
                "speed_ratio_r0_over_r1": round(speed_ratio, 5),
                "ratio_source": ratio_source,
                "audio_rank": audio_rank,
                "audio_tile_equiv": round(audio_equiv, 4),
                "k_star": round(k_star, 4),
                "chosen_k": chosen_k,
            }
            return splits

        explicit_splits = _parse_tile_split_spec(effective_split_raw, num_tiles, num_chunks, count)
        if explicit_splits is not None:
            self.last_adaptive_meta = {
                "mode": "static_explicit",
                "spec": effective_split_raw,
                "audio_rank": self._resolve_effective_audio_rank(),
            }
            return explicit_splits

        # Default when Rank 1 runs Audio VAE concurrently on Clip 0: shift 1 tile
        # from Rank 1 to Rank 0 on Clip 0 only (`15,13;14,14` -> 99/97 tiles across
        # 7 clips), equalizing Clip 0 without unbalancing Clips 1..end.
        if "TRTLLM_H3_VAE_CLIP_SHIFT" not in os.environ:
            audio_rank = self._resolve_effective_audio_rank()
            if audio_rank == 1 and num_chunks >= 2 and num_tiles >= 4:
                default_splits = _parse_tile_split_spec(
                    "audio_clip0_15_13", num_tiles, num_chunks, count
                )
                if default_splits is not None:
                    self.last_adaptive_meta = {
                        "mode": "default_b0_clip0_15_13",
                        "audio_rank": audio_rank,
                    }
                    return default_splits

        raw_shifts = _parse_clip_tile_shifts(num_chunks)
        max_pos_shift = max(0, min(count - base_n1, base_n0 - 1))
        max_neg_shift = max(0, min(count - base_n0, base_n1 - 1))
        splits: list[tuple[int, int]] = []
        for s in raw_shifts:
            if s >= 0:
                eff = min(s, max_pos_shift)
            else:
                eff = -min(-s, max_neg_shift)
            splits.append((base_n0 - eff, base_n1 + eff))
        self.last_adaptive_meta = {"mode": "clip_shift", "shifts": raw_shifts}
        return splits

    def _compute_pad_frames(
        self,
        *,
        num_tokens_with_pad: int,
        pad_tokens: int,
        tokens_chunk_size: int,
        temporal_ratio: int,
    ) -> int:
        if pad_tokens <= 0:
            return 0
        intra_tail = self.config.clip_length % temporal_ratio
        num_tokens_before_pad = num_tokens_with_pad - pad_tokens
        return sum(
            intra_tail
            if intra_tail and (num_tokens_before_pad + k) % tokens_chunk_size == 0
            else temporal_ratio
            for k in range(pad_tokens)
        )

    def _eager_stitch_and_append(
        self,
        local: torch.Tensor,
        recv_buf: torch.Tensor,
        *,
        batch: int,
        num_tiles: int,
        columns: int,
        y_overlaps: list[int],
        x_overlaps: list[int],
        token_drop: int,
        chunk_num_frames: int,
        decoded_chunks: list[torch.Tensor],
        overlap: torch.Tensor | None,
    ) -> torch.Tensor | None:
        decoded = list(local.split(batch, dim=0)) + list(recv_buf.split(batch, dim=0))
        rows = [decoded[k : k + columns] for k in range(0, num_tiles, columns)]
        clip = self._stitch_tiles(rows, y_overlaps, x_overlaps)
        for j in range(int(token_drop > 0) + 1):
            frame_start = j * chunk_num_frames
            chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
            chunk = chunk[:, :, self.frame_pre_padding :]
            if j == 0:
                if overlap is not None:
                    chunk = self._blend(overlap, chunk, self.frame_overlap, dim=-3)
                decoded_chunks.append(chunk)
            else:
                overlap = chunk
        return overlap

    def _estimate_ce_slot_bytes(
        self,
        z: torch.Tensor,
        tiles: list[tuple[int, int, int, int]],
        clip_splits: list[tuple[int, int]],
        clip_t: int,
    ) -> int:
        """Estimate exact max per-clip Rank-1 tile payload bytes before Clip 0 starts.

        When adaptive splitting is active, reserves at least ``floor(N/2) + 1`` tiles (15 for
        28 tiles) so dynamic transitions among ``(15,13)``, ``(14,14)``, and ``(13,15)`` never
        trigger a SymmMem ring reallocation.
        """
        batch = int(z.shape[0])
        max_n1 = max(n1 for _, n1 in clip_splits)
        if is_adaptive_tile_split_spec() and len(tiles) >= 4:
            base_n1 = len(tiles) - ((len(tiles) + 1) // 2)
            max_n1 = max(max_n1, min(len(tiles) - 1, base_n1 + 1))
        c_out = int(self.config.out_channels)
        t_est = max(
            int(getattr(self.config, "clip_length", 0) or 0),
            int(clip_t) * int(self.temporal_compression_ratio),
        )
        tile_h = int(tiles[0][1]) * int(self.spatial_compression_ratio)
        tile_w = int(tiles[0][3]) * int(self.spatial_compression_ratio)
        vae_dtype = getattr(self, "_vae_compute_dtype", None)
        if z.device.type == "cuda" and (
            torch.is_autocast_enabled() or vae_dtype in (torch.float16, torch.bfloat16)
        ):
            dtype_bytes = 2
        else:
            dtype_bytes = int(z.element_size())
        return max_n1 * batch * c_out * t_est * tile_h * tile_w * dtype_bytes

    def _decode_2rank_pipelined(
        self,
        z: torch.Tensor,
        tiles: list[tuple[int, int, int, int]],
        columns: int,
        y_overlaps: list[int],
        x_overlaps: list[int],
        group: dist.ProcessGroup,
        *,
        num_chunks: int,
        tokens_chunk_size: int,
        token_drop: int,
        chunk_num_frames: int,
        clip_t: int,
        pad_frames: int,
        rank: int,
        skip_output: bool,
        clip_splits: list[tuple[int, int]],
        reuse_out_buffer: bool,
    ) -> torch.Tensor:
        """2-rank pipelined decode supporting ``ce_p2p``, ``delayed_nccl``, and ``incumbent_early_nccl``."""
        batch = z.shape[0]
        is_cuda = z.device.type == "cuda"
        use_async = is_cuda and _async_stitch_enabled()
        use_fused = is_cuda and _fused_stitch_enabled()
        compute_stream = torch.cuda.current_stream(z.device) if is_cuda else None
        probe_record_events = bool(is_cuda and getattr(self, "_w6_record_clip_events", False))
        adaptive_self_telem = bool(
            is_cuda
            and is_adaptive_tile_split_spec()
            and os.environ.get("TRTLLM_H3_VAE_ADAPTIVE_SELF_TELEMETRY", "1").strip().lower()
            not in ("0", "false", "off", "no")
        )
        record_events = probe_record_events or adaptive_self_telem
        clip_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        r0_wait_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        overall_start: torch.cuda.Event | None = None
        if record_events:
            assert compute_stream is not None
            overall_start = torch.cuda.Event(enable_timing=True)
            overall_start.record(compute_stream)

        # Track seen local tile batch counts & exact tile geometry for zero-cold-compile prewarm.
        seen_local = getattr(self, "_w8_seen_local_tile_counts", None)
        if seen_local is None:
            seen_local = set()
            self._w8_seen_local_tile_counts = seen_local
        for n0_c, n1_c in clip_splits:
            seen_local.add(int(n1_c if skip_output else n0_c))
        self._w8_last_clip_t = int(clip_t)
        if tiles:
            self._w8_last_tile_hw = (int(tiles[0][1]), int(tiles[0][3]))

        # Resolve transfer mode collectively before entering the clip loop.
        req_mode = resolve_vae_recv_mode() if use_async else "sync_nccl"
        active_mode = req_mode
        ce_pool: _VaeCeP2pPool | None = None
        if active_mode == "ce_p2p":
            est_slot_bytes = self._estimate_ce_slot_bytes(z, tiles, clip_splits, clip_t)
            pool = _get_vae_ce_pool(group, z.device)
            if pool.ensure_capacity(est_slot_bytes):
                ce_pool = pool
            else:
                active_mode = "delayed_nccl"

        self.last_recv_transport = active_mode
        self.last_ce_copy_kind = ce_pool.copy_kind if ce_pool is not None else "none"
        self.last_clip_splits = list(clip_splits)

        def _record_and_decode(chunk_in: list[torch.Tensor]) -> torch.Tensor:
            if not record_events:
                return self.decoder(self.post_quant_conv(torch.cat(chunk_in, dim=0))).contiguous()
            assert compute_stream is not None
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(compute_stream)
            out_t = self.decoder(self.post_quant_conv(torch.cat(chunk_in, dim=0))).contiguous()
            ev1.record(compute_stream)
            clip_events.append((ev0, ev1))
            return out_t

        def _finalize_events() -> None:
            decode_calls = int(getattr(self, "_w8_decode_calls", 0))
            self._w8_decode_calls = decode_calls + 1
            if not record_events:
                return
            assert compute_stream is not None and overall_start is not None
            overall_end = torch.cuda.Event(enable_timing=True)
            overall_end.record(compute_stream)
            if probe_record_events:
                self._w6_last_clip_events = clip_events
                self._w6_last_decode_events = (overall_start, overall_end)
                self._w8_last_r0_wait_events = r0_wait_events
            if adaptive_self_telem:
                self._w8_prev_clip_events = clip_events
                self._w8_prev_clip_splits = list(clip_splits)
                self._w8_prev_audio_rank = self._resolve_effective_audio_rank()
                self._w8_prev_decode_was_warm = decode_calls >= 1

        max_n1 = max(n1 for _, n1 in clip_splits)

        # ------------------------------------------------------------------
        # Rank 1 (sender, skip_output=True)
        # ------------------------------------------------------------------
        if skip_output:
            dst_global_rank = dist.get_global_rank(group, 0)
            pending_sends: list[tuple[list[dist.Work], torch.Tensor]] = []
            for i in range(num_chunks):
                n0, n1 = clip_splits[i]
                start = i * tokens_chunk_size
                clip_z = z[:, :, start : start + clip_t]
                own_tiles = tiles[n0 : n0 + n1]
                chunk = [clip_z[..., y : y + h, x : x + w] for y, h, x, w in own_tiles]
                local = _record_and_decode(chunk)

                # On Clip 0, verify actual decoded tile size fits the SymmMem ring slot
                # (identical computation on both ranks even when n0 != n1).
                if i == 0 and active_mode == "ce_p2p" and ce_pool is not None:
                    tile_bytes = (int(local.numel()) // n1) * int(local.element_size())
                    actual_max_slot_bytes = max_n1 * tile_bytes
                    if actual_max_slot_bytes > ce_pool.slot_bytes:
                        if not ce_pool.ensure_capacity(actual_max_slot_bytes):
                            active_mode = "delayed_nccl"
                            ce_pool = None
                            self.last_recv_transport = active_mode
                            self.last_ce_copy_kind = "none"

                if active_mode == "ce_p2p" and ce_pool is not None:
                    assert compute_stream is not None
                    slot = i & 1
                    clip_bytes = int(local.numel()) * int(local.element_size())
                    r1_done = torch.cuda.Event()
                    r1_done.record(compute_stream)
                    ce_stream = ce_pool.ce_stream
                    with (
                        torch.inference_mode(False),
                        torch.no_grad(),
                        torch.cuda.stream(ce_stream),
                    ):
                        ce_stream.wait_event(r1_done)
                        if ce_pool._r1_slot_needs_free_sig[slot]:
                            ce_pool.wait_signal(ce_pool.free_channel(slot))
                        ce_pool.push_clip_async(slot, local, clip_bytes)
                        ce_pool.put_signal(ce_pool.data_channel(slot))
                    ce_pool._r1_slot_needs_free_sig[slot] = True
                    local.record_stream(ce_stream)
                else:
                    reqs = dist.batch_isend_irecv(
                        [dist.P2POp(dist.isend, local, dst_global_rank, group=group)]
                    )
                    if use_async:
                        pending_sends.append((reqs, local))
                        if len(pending_sends) >= 2:
                            old_reqs, _ = pending_sends.pop(0)
                            for req in old_reqs:
                                req.wait()
                    else:
                        for req in reqs:
                            req.wait()

            if active_mode == "ce_p2p" and ce_pool is not None:
                assert compute_stream is not None
                ce_done = torch.cuda.Event()
                ce_done.record(ce_pool.ce_stream)
                compute_stream.wait_event(ce_done)
            else:
                for old_reqs, _ in pending_sends:
                    for req in old_reqs:
                        req.wait()

            _finalize_events()
            return z.new_empty((z.shape[0], self.config.out_channels, 0, 0, 0))

        # ------------------------------------------------------------------
        # Rank 0 (receiver + stitcher)
        # ------------------------------------------------------------------
        peer_rank = dist.get_global_rank(group, 1)
        stitch_stream = self._get_stitch_stream(z.device) if use_async else None
        num_tiles = len(tiles)
        rows_count = num_tiles // columns
        all_same_n1 = len({n1 for _, n1 in clip_splits}) == 1

        # Lazily initialized from Clip 0 decoded tile shape/dtype (zero hardcoding).
        tile_tail_shape: tuple[int, ...] | None = None
        tile_dtype: torch.dtype | None = None
        recv_ring: tuple[torch.Tensor, torch.Tensor] | None = None
        stitch_plan: VaeStitchPlan | None = None
        out_video: torch.Tensor | None = None
        overlap_ring: tuple[torch.Tensor, torch.Tensor] | None = None
        t_w_a: torch.Tensor | None = None
        t_w_b: torch.Tensor | None = None
        t0_start = 0
        n0_frames = 0
        t1_start = 0
        n1_frames = 0
        blend_t = 0
        fused_active = False

        # Fallback state when fused stitch is disabled or unsupported by geometry.
        decoded_chunks: list[torch.Tensor] = []
        overlap: torch.Tensor | None = None
        fallback_live_refs: list[tuple[torch.Tensor, torch.Tensor]] = []
        # Per-slot stitch completion events used by delayed_nccl to guard recv_ring[slot] reuse.
        delayed_stitch_done: list[torch.cuda.Event | None] = [None, None]

        def _dispatch_clip_stitch(
            clip_idx: int,
            slot_idx: int,
            n0_val: int,
            local_t: torch.Tensor,
            recv_t: torch.Tensor,
            *,
            on_stitch_stream: bool,
        ) -> None:
            nonlocal overlap
            if fused_active:
                assert stitch_plan is not None and out_video is not None
                if on_stitch_stream:
                    assert stitch_stream is not None
                    out_video.record_stream(stitch_stream)
                tile_map = self._get_contiguous_tile_map(num_tiles, n0_val, local_t.device)
                prev_ov = (
                    overlap_ring[(clip_idx - 1) & 1]
                    if (clip_idx > 0 and overlap_ring is not None)
                    else None
                )
                next_ov = (
                    overlap_ring[slot_idx]
                    if (clip_idx < num_chunks - 1 and overlap_ring is not None)
                    else None
                )
                if on_stitch_stream:
                    assert stitch_stream is not None
                    if prev_ov is not None:
                        prev_ov.record_stream(stitch_stream)
                    if next_ov is not None:
                        next_ov.record_stream(stitch_stream)
                launch_vae_fused_stitch_clip(
                    stitch_plan,
                    local_t,
                    recv_t,
                    tile_map,
                    out_video,
                    batch=batch,
                    t0_start=t0_start,
                    n0_frames=n0_frames,
                    t1_start=t1_start,
                    n1_frames=n1_frames,
                    out_frame_offset=clip_idx * n0_frames,
                    is_last_clip=(clip_idx == num_chunks - 1),
                    prev_overlap=prev_ov,
                    next_overlap=next_ov,
                    blend_t=blend_t if clip_idx > 0 else 0,
                    t_w_a=t_w_a,
                    t_w_b=t_w_b,
                )
            else:
                overlap = self._eager_stitch_and_append(
                    local_t,
                    recv_t,
                    batch=batch,
                    num_tiles=num_tiles,
                    columns=columns,
                    y_overlaps=y_overlaps,
                    x_overlaps=x_overlaps,
                    token_drop=token_drop,
                    chunk_num_frames=chunk_num_frames,
                    decoded_chunks=decoded_chunks,
                    overlap=overlap,
                )
                if on_stitch_stream:
                    fallback_live_refs.append((local_t, recv_t))

        for i in range(num_chunks):
            n0, n1 = clip_splits[i]
            start = i * tokens_chunk_size
            clip_z = z[:, :, start : start + clip_t]
            own_tiles = tiles[:n0]
            chunk_in = [clip_z[..., y : y + h, x : x + w] for y, h, x, w in own_tiles]
            slot = i & 1

            # Mode: incumbent_early_nccl (legacy early-NCCL control) posts non-blocking irecv
            # on stitch_stream BEFORE Rank 0 decodes Clip i (i >= 1).
            early_recv_buf: torch.Tensor | None = None
            early_recv_reqs: list[dist.Work] | None = None
            if (
                active_mode == "incumbent_early_nccl"
                and use_async
                and tile_tail_shape is not None
                and tile_dtype is not None
            ):
                assert stitch_stream is not None
                with torch.cuda.stream(stitch_stream):
                    if recv_ring is not None and all_same_n1:
                        early_recv_buf = recv_ring[slot]
                    else:
                        early_recv_buf = torch.empty(
                            (n1 * batch, *tile_tail_shape), dtype=tile_dtype, device=z.device
                        )
                    early_recv_reqs = dist.batch_isend_irecv(
                        [dist.P2POp(dist.irecv, early_recv_buf, peer_rank, group=group)]
                    )

            local = _record_and_decode(chunk_in)

            # On Clip 0, verify actual decoded tile size fits the SymmMem ring slot
            # (identical computation on both ranks even when n0 != n1).
            if i == 0 and active_mode == "ce_p2p" and ce_pool is not None:
                tile_bytes = (int(local.numel()) // n0) * int(local.element_size())
                actual_max_slot_bytes = max_n1 * tile_bytes
                if actual_max_slot_bytes > ce_pool.slot_bytes:
                    if not ce_pool.ensure_capacity(actual_max_slot_bytes):
                        active_mode = "delayed_nccl"
                        ce_pool = None
                        self.last_recv_transport = active_mode
                        self.last_ce_copy_kind = "none"

            # Initialize persistent rings, stitch plan, and final output buffer once on Clip 0.
            if tile_tail_shape is None:
                tile_tail_shape = tuple(local.shape[1:])
                tile_dtype = local.dtype
                if active_mode != "ce_p2p" and all_same_n1:
                    recv_ring = self._get_recv_ring(
                        (n1 * batch, *tile_tail_shape), tile_dtype, local.device
                    )
                if use_fused:
                    c_out, t_clip_out, tile_h, tile_w = (
                        int(local.shape[1]),
                        int(local.shape[2]),
                        int(local.shape[3]),
                        int(local.shape[4]),
                    )
                    stitch_plan = self._get_stitch_plan(
                        rows=rows_count,
                        cols=columns,
                        tile_h=tile_h,
                        tile_w=tile_w,
                        y_overlaps=y_overlaps,
                        x_overlaps=x_overlaps,
                        dtype=tile_dtype,
                        device=local.device,
                    )
                    if stitch_plan is not None:
                        t0_lim = min(t_clip_out, chunk_num_frames)
                        t0_start = min(self.frame_pre_padding, t0_lim)
                        n0_frames = max(0, t0_lim - t0_start)
                        if token_drop > 0:
                            t1_base = min(t_clip_out, chunk_num_frames)
                            t1_lim = min(t_clip_out, 2 * chunk_num_frames)
                            t1_start = min(t1_base + self.frame_pre_padding, t1_lim)
                            n1_frames = max(0, t1_lim - t1_start)
                        else:
                            t1_start = 0
                            n1_frames = 0
                        total_raw_frames = num_chunks * n0_frames + n1_frames
                        final_frames = max(0, total_raw_frames - pad_frames)
                        blend_t = (
                            min(n1_frames, n0_frames, self.frame_overlap) if n1_frames > 0 else 0
                        )
                        if blend_t > 0:
                            t_w_a, t_w_b = self._extract_blend_weights(
                                blend_t, tile_dtype, local.device
                            )
                        out_video = self._alloc_out_video(
                            (batch, c_out, final_frames, stitch_plan.out_h, stitch_plan.out_w),
                            tile_dtype,
                            local.device,
                            reuse_out_buffer=reuse_out_buffer,
                        )
                        if n1_frames > 0 and num_chunks > 1:
                            overlap_ring = self._get_overlap_ring(
                                (batch, c_out, n1_frames, stitch_plan.out_h, stitch_plan.out_w),
                                tile_dtype,
                                local.device,
                            )
                        fused_active = True

            # Mode 1: Zero-SM Copy-Engine P2P (SymmMem + lightweight completion signal)
            if active_mode == "ce_p2p" and ce_pool is not None:
                assert compute_stream is not None and stitch_stream is not None
                local_done = torch.cuda.Event()
                local_done.record(compute_stream)
                recv_shape = (n1 * batch, *local.shape[1:])
                with torch.cuda.stream(stitch_stream):
                    # Hardware-wait for Rank 0 local decode FIRST so wait_signal never runs
                    # concurrently with Rank 0's SwiGLU / cuDNN SDPA decode of Clip i.
                    stitch_stream.wait_event(local_done)
                    w_ev0: torch.cuda.Event | None = None
                    w_ev1: torch.cuda.Event | None = None
                    if probe_record_events:
                        w_ev0 = torch.cuda.Event(enable_timing=True)
                        w_ev1 = torch.cuda.Event(enable_timing=True)
                        w_ev0.record(stitch_stream)
                    with torch.inference_mode(False), torch.no_grad():
                        ce_pool.wait_signal(ce_pool.data_channel(slot))
                        recv_buf = ce_pool.local_slot_view(slot, recv_shape, local.dtype)
                    if probe_record_events and w_ev0 is not None and w_ev1 is not None:
                        w_ev1.record(stitch_stream)
                        r0_wait_events.append((w_ev0, w_ev1))
                    local.record_stream(stitch_stream)
                    _dispatch_clip_stitch(i, slot, n0, local, recv_buf, on_stitch_stream=True)
                    with torch.inference_mode(False), torch.no_grad():
                        ce_pool.put_signal(ce_pool.free_channel(slot))

            # Mode 2: Delayed NCCL (post irecv on compute_stream AFTER local decode finishes ->
            # 0.00 ms NCCL-vs-decoder SM contention; still overlaps fused stitch on stitch_stream)
            elif active_mode == "delayed_nccl" and use_async:
                assert compute_stream is not None and stitch_stream is not None
                if recv_ring is not None and all_same_n1:
                    recv_buf = recv_ring[slot]
                    prev_sd = delayed_stitch_done[slot]
                    if prev_sd is not None:
                        compute_stream.wait_event(prev_sd)
                else:
                    recv_buf = torch.empty(
                        (n1 * batch, *local.shape[1:]),
                        dtype=local.dtype,
                        device=local.device,
                    )
                for req in dist.batch_isend_irecv(
                    [dist.P2POp(dist.irecv, recv_buf, peer_rank, group=group)]
                ):
                    req.wait()
                ready_ev = torch.cuda.Event()
                ready_ev.record(compute_stream)
                with torch.cuda.stream(stitch_stream):
                    stitch_stream.wait_event(ready_ev)
                    local.record_stream(stitch_stream)
                    recv_buf.record_stream(stitch_stream)
                    _dispatch_clip_stitch(i, slot, n0, local, recv_buf, on_stitch_stream=True)
                    sd_ev = torch.cuda.Event()
                    sd_ev.record(stitch_stream)
                    delayed_stitch_done[slot] = sd_ev

            # Mode 3: Legacy early NCCL
            elif active_mode == "incumbent_early_nccl" and use_async:
                assert compute_stream is not None and stitch_stream is not None
                local_done = torch.cuda.Event()
                local_done.record(compute_stream)
                with torch.cuda.stream(stitch_stream):
                    if early_recv_buf is not None and early_recv_reqs is not None:
                        recv_buf = early_recv_buf
                        for req in early_recv_reqs:
                            req.wait()
                    else:
                        if recv_ring is not None and all_same_n1:
                            recv_buf = recv_ring[slot]
                        else:
                            recv_buf = torch.empty(
                                (n1 * batch, *local.shape[1:]),
                                dtype=local.dtype,
                                device=local.device,
                            )
                        for req in dist.batch_isend_irecv(
                            [dist.P2POp(dist.irecv, recv_buf, peer_rank, group=group)]
                        ):
                            req.wait()
                    stitch_stream.wait_event(local_done)
                    local.record_stream(stitch_stream)
                    recv_buf.record_stream(stitch_stream)
                    _dispatch_clip_stitch(i, slot, n0, local, recv_buf, on_stitch_stream=True)

            # Sync fallback (TRTLLM_H3_VAE_ASYNC_STITCH=0 or non-CUDA)
            else:
                if recv_ring is not None and all_same_n1:
                    recv_buf = recv_ring[slot]
                else:
                    recv_buf = torch.empty(
                        (n1 * batch, *local.shape[1:]), dtype=local.dtype, device=local.device
                    )
                for req in dist.batch_isend_irecv(
                    [dist.P2POp(dist.irecv, recv_buf, peer_rank, group=group)]
                ):
                    req.wait()
                _dispatch_clip_stitch(i, slot, n0, local, recv_buf, on_stitch_stream=False)

        if fused_active:
            assert out_video is not None
            if use_async:
                assert compute_stream is not None and stitch_stream is not None
                stitch_done = torch.cuda.Event()
                stitch_done.record(stitch_stream)
                compute_stream.wait_event(stitch_done)
                out_video.record_stream(compute_stream)
            _finalize_events()
            return out_video

        if overlap is not None:
            decoded_chunks.append(overlap)

        if use_async:
            assert compute_stream is not None and stitch_stream is not None
            stitch_done = torch.cuda.Event()
            stitch_done.record(stitch_stream)
            compute_stream.wait_event(stitch_done)
            for chunk in decoded_chunks:
                if chunk.is_cuda:
                    chunk.record_stream(compute_stream)

        dec = torch.cat(decoded_chunks, dim=2)
        if pad_frames > 0:
            dec = dec[:, :, :-pad_frames]
        _finalize_events()
        return dec

    def _decode(
        self,
        z: torch.Tensor,
        *,
        on_allreduce_done: Callable[[], None] | None = None,
        reuse_out_buffer: bool | None = None,
    ) -> torch.Tensor:
        """Decode a latent video over clips, hoisting group batch sizing once per video."""
        callback = (
            on_allreduce_done
            if on_allreduce_done is not None
            else getattr(self, "_active_on_allreduce_done", None)
        )
        reuse_buf = (
            bool(reuse_out_buffer)
            if reuse_out_buffer is not None
            else bool(getattr(self, "_active_reuse_out_buffer", False))
        )
        group = self.tile_parallel_group
        if not self.use_tiling or group is None:
            if callback is not None:
                callback()
            return super()._decode(z)
        world_size = dist.get_world_size(group)
        if world_size == 1:
            if callback is not None:
                callback()
            return super()._decode(z)

        tiles, columns, y_overlaps, x_overlaps = self._tile_geometry(z)
        if len(tiles) < world_size:
            if callback is not None:
                callback()
            return super()._decode(z)

        tokens_chunk_size = self.tokens_chunk_size
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        chunk_num_frames = tokens_chunk_size * temporal_ratio

        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
        if num_chunks <= 0:
            if callback is not None:
                callback()
            return super()._decode(z)
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
        pad_frames = self._compute_pad_frames(
            num_tokens_with_pad=int(z.shape[2]),
            pad_tokens=pad_tokens,
            tokens_chunk_size=tokens_chunk_size,
            temporal_ratio=temporal_ratio,
        )

        rank = dist.get_rank(group)
        skip_output = self.rank0_only_output and rank != 0

        # Agree on tile batch size ONCE at the start of the video decode instead of
        # executing an AllReduce + .item() host sync before each temporal clip.
        clip_t = tokens_chunk_size + self.token_overlap
        y0, h0, x0, w0 = tiles[0]
        sample_tile = z[:, :, :clip_t, y0 : y0 + h0, x0 : x0 + w0]
        waves = (len(tiles) + world_size - 1) // world_size
        max_requested = (
            min(self.max_tiles_per_decoder_call, len(tiles) - 1)
            if (world_size == 2 and self.rank0_only_output)
            else waves
        )
        output_reserve = 0
        if not skip_output and z.device.type == "cuda":
            dtype_bytes = 2 if torch.is_autocast_enabled() else z.element_size()
            out_h = z.shape[-2] * self.spatial_compression_ratio
            out_w = z.shape[-1] * self.spatial_compression_ratio
            out_frames = (num_chunks + int(token_drop > 0)) * chunk_num_frames
            output_reserve = (
                z.shape[0] * self.config.out_channels * out_frames * out_h * out_w * dtype_bytes
            )
        if (
            world_size == 2
            and self.rank0_only_output
            and z.device.type == "cuda"
            and is_adaptive_tile_split_spec()
            and os.environ.get("TRTLLM_H3_VAE_ADAPTIVE_SELF_TELEMETRY", "1").strip().lower()
            not in ("0", "false", "off", "no")
        ):
            count = self._group_tiles_and_exchange_telemetry_2rank(
                sample_tile, max_requested, group, rank=rank, reserve_bytes=output_reserve
            )
        else:
            count = self._group_tiles_per_decoder_call(
                sample_tile, max_requested, group, reserve_bytes=output_reserve
            )
        # Notify whichever rank registered on_allreduce_done immediately after the single hoisted
        # AllReduce completes and BEFORE clips 0..num_chunks-1 fill the CUDA launch ring.
        if callback is not None:
            callback()

        # Fast 2-rank serving path: CE P2P / delayed NCCL / incumbent early NCCL +
        # parameterizable tile split + single-pass fused Triton stitch/blend.
        if world_size == 2 and self.rank0_only_output and count >= waves:
            clip_splits = self._compute_2rank_clip_splits(len(tiles), num_chunks, count, tiles)
            if all(max(n0, n1) <= count for n0, n1 in clip_splits):
                return self._decode_2rank_pipelined(
                    z,
                    tiles,
                    columns,
                    y_overlaps,
                    x_overlaps,
                    group,
                    num_chunks=num_chunks,
                    tokens_chunk_size=tokens_chunk_size,
                    token_drop=token_drop,
                    chunk_num_frames=chunk_num_frames,
                    clip_t=clip_t,
                    pad_frames=pad_frames,
                    rank=rank,
                    skip_output=skip_output,
                    clip_splits=clip_splits,
                    reuse_out_buffer=reuse_buf,
                )

        if skip_output:
            for i in range(num_chunks):
                start = i * tokens_chunk_size
                clip_z = z[:, :, start : start + clip_t]
                self._decode_tiles_distributed(clip_z, tiles, group, count=count)
            return z.new_empty((z.shape[0], self.config.out_channels, 0, 0, 0))

        decoded_chunks = []
        overlap = None
        for i in range(num_chunks):
            start = i * tokens_chunk_size
            clip_z = z[:, :, start : start + clip_t]
            decoded = self._decode_tiles_distributed(clip_z, tiles, group, count=count)
            rows = [decoded[k : k + columns] for k in range(0, len(tiles), columns)]
            clip = self._stitch_tiles(rows, y_overlaps, x_overlaps)
            for j in range(int(token_drop > 0) + 1):
                frame_start = j * chunk_num_frames
                chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
                chunk = chunk[:, :, self.frame_pre_padding :]
                if j == 0:
                    if overlap is not None:
                        chunk = self._blend(overlap, chunk, self.frame_overlap, dim=-3)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)

        dec = torch.cat(decoded_chunks, dim=2)
        if pad_frames > 0:
            dec = dec[:, :, :-pad_frames]
        return dec

    def _decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        if not self.use_tiling:
            return super()._decode_clip(z)
        tiles, columns, y_overlaps, x_overlaps = self._tile_geometry(z)
        group = self.tile_parallel_group
        world_size = 1 if group is None else dist.get_world_size(group)
        if world_size == 1 or len(tiles) < world_size:
            decoded = self._decode_tiles_batched(z, tiles)
        else:
            decoded = self._decode_tiles_distributed(z, tiles, group)
            if self.rank0_only_output and dist.get_rank(group) != 0:
                out_channels = getattr(getattr(self, "config", None), "out_channels", z.shape[1])
                return z.new_empty((z.shape[0], out_channels, 0, 0, 0))
        rows = [decoded[i : i + columns] for i in range(0, len(tiles), columns)]
        return self._stitch_tiles(rows, y_overlaps, x_overlaps)

    def _decode_tiles_batched(
        self, z: torch.Tensor, tiles: list[tuple[int, int, int, int]]
    ) -> list[torch.Tensor]:
        latents = [z[..., y : y + h, x : x + w] for y, h, x, w in tiles]
        if len({tuple(t.shape) for t in latents}) != 1:
            return [self.decoder(self.post_quant_conv(t)) for t in latents]
        batch = z.shape[0]
        decoded: list[torch.Tensor] = []
        start = 0
        while start < len(latents):
            count = self._tiles_per_decoder_call(latents[0], len(latents) - start)
            chunk = torch.cat(latents[start : start + count], dim=0)
            decoded.extend(self.decoder(self.post_quant_conv(chunk)).split(batch, dim=0))
            start += count
        return decoded

    def _decode_tiles_distributed(
        self,
        z: torch.Tensor,
        tiles: list[tuple[int, int, int, int]],
        group: dist.ProcessGroup,
        *,
        count: int | None = None,
    ) -> list[torch.Tensor]:
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        own = [z[..., y : y + h, x : x + w] for y, h, x, w in tiles[rank::world_size]]
        waves = (len(tiles) + world_size - 1) // world_size
        if count is None:
            count = self._group_tiles_per_decoder_call(own[0], waves, group)
        batch = z.shape[0]
        rank0_only = self.rank0_only_output
        need_output = (not rank0_only) or (rank == 0)
        decoded_tiles: list[torch.Tensor] = [z.new_empty(0)] * len(tiles) if need_output else []

        peer_ranks: list[int] = []
        dst_global_rank = 0
        if rank0_only:
            if rank == 0:
                peer_ranks = [dist.get_global_rank(group, src) for src in range(1, world_size)]
            else:
                dst_global_rank = dist.get_global_rank(group, 0)

        local: torch.Tensor | None = None
        for start in range(0, waves, count):
            chunk = own[start : start + count]
            if chunk:
                local = self.decoder(self.post_quant_conv(torch.cat(chunk, dim=0))).contiguous()
            else:
                assert local is not None
                local = local[:0]
            pad = (min(count, waves - start) - len(chunk)) * batch
            if pad:
                local = torch.cat([local, local.new_zeros((pad, *local.shape[1:]))], dim=0)

            if rank0_only:
                if rank == 0:
                    gathered = [local] + [torch.empty_like(local) for _ in range(1, world_size)]
                    ops = [
                        dist.P2POp(dist.irecv, gathered[src], peer_ranks[src - 1], group=group)
                        for src in range(1, world_size)
                    ]
                    for req in dist.batch_isend_irecv(ops):
                        req.wait()
                else:
                    ops = [dist.P2POp(dist.isend, local, dst_global_rank, group=group)]
                    for req in dist.batch_isend_irecv(ops):
                        req.wait()
                    continue
            else:
                gathered = [torch.empty_like(local) for _ in range(world_size)]
                dist.all_gather(gathered, local, group=group)

            for offset, received in enumerate(gathered):
                for wave, tile in enumerate(received.split(batch, dim=0), start=start):
                    index = wave * world_size + offset
                    if index < len(tiles):
                        decoded_tiles[index] = tile
        return decoded_tiles
