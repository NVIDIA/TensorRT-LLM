# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DSA indexer on Rubin: the per-step schedule of the die-aware FP8 paged MQA logits.

Rubin has two dies, each with its own half of the HBM; a read of the other half crosses the
die-to-die link. The logits scan streams every key of every request, so with the index-K pages
spread over both halves about half of its bytes cross the link. The KV cache places 256-key split
s of request r (keys ``256 s`` to ``256 s + 255``) on die ``(s + home[r]) % 2``, ``home[r]`` being
the request's locality domain. ``rubin_fp8_paged_mqa_logits`` with a ``die_schedule`` lets each die
walk its own splits of every request through the plain block table. This entry builds what that
launch needs besides the block table: each die's whole splits per request and DeepGEMM's partition
of them over the die's SMs.

The lengths and homes are the step's, so one schedule serves every indexer layer of a step.
``die_logits_schedule_of_step`` decides whether a step takes the die-aware launch and builds its
schedule. A CUDA graph's decode cannot decide on the step's keys, so the decode graphs are keyed
by the ``die_logits`` graph variant (``die_logits_graph_variant``, declared by the family DSA
backend): each graph shape that can pass the gate is captured plain (0) and die-aware (1).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch

from tensorrt_llm._torch.attention.backends.interface import GraphVariant
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._utils import maybe_pin_memory
from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata as _deep_gemm_paged_metadata

from ...kernels.moe.rubin_die_locality import pack_sm_die_words, sm_die_table

#: The block_kv the logits schedule is built with, whatever the KV page size.
SCHEDULE_BLOCK_KV = 64
#: Keys of one unit of the logits schedule and of the placement rule: two 128-key compute tiles.
SPLIT_KV = 256
#: Keys per launch (the sum of the context lengths) from which the die-aware launch and its
#: schedule beat the plain kernel on one VR200; below it the plain kernel runs.
DIE_LOGITS_MIN_KEYS = 1 << 20
#: The widest verify window (query rows per request) the die-aware launch gains at.
DIE_LOGITS_MAX_NEXT_N = 4
#: The decode graph variant whose value 1 is a graph captured with the die-aware launch.
DIE_LOGITS_VARIANT = "die_logits"


@dataclass
class RubinDieLogitsSchedule:
    """The die-aware logits launch's operands besides the plain block table and context lengths.

    home          int32 [max requests]: request b's home die (0 or 1), written by the caller in
                  the block table's row order before the schedule is built.
    schedule_meta int32 [2, max die SMs + 1, 2]: die d's schedule, over its own SMs, of each
                  request's whole splits on d.
    die_state     int32 [2, 8]: two sets of the kernel's ticket counters (0, 1) and finished CTAs
                  (2); the last CTA of a launch rearms its set. Consecutive launches take
                  alternate sets, so a PDL launch never takes a ticket before the previous launch
                  has rearmed.
    die_sms       the SM count of each die.
    die_sm_words  the die of every ``%smid`` (bit s % 32 of word s // 32), compiled into the kernel.
    split_kv      keys of one placement split, a multiple of the 256-key schedule unit; compiled
                  into the kernel.
    """

    home: torch.Tensor
    schedule_meta: torch.Tensor
    die_state: torch.Tensor
    die_sms: tuple[int, int]
    die_sm_words: tuple[int, ...]
    split_kv: int = SPLIT_KV


def die_sm_words(device_index: int) -> tuple[tuple[int, ...], tuple[int, int]]:
    """The die of every ``%smid`` of ``device_index`` as 32-bit words and each die's SM count,
    from the family's measured SM -> die table. Call before CUDA graph capture."""
    table = sm_die_table(device_index)
    if table is None:
        raise RuntimeError(f"device {device_index} has no measured SM -> die table")
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    counts = (table.count(0), table.count(1))
    assert sum(counts) == sms, f"SM -> die table covers {sum(counts)} of {sms} SMs"
    return pack_sm_die_words(table), counts


def allocate_die_logits_schedule(
    max_requests: int, device_index: int, split_kv: int = SPLIT_KV
) -> RubinDieLogitsSchedule:
    """Persistent schedule buffers for up to ``max_requests`` requests (fixed addresses for CUDA
    graphs); every request's home is die 0 until the caller writes ``home``."""
    assert split_kv > 0 and split_kv % SPLIT_KV == 0, f"split_kv={split_kv}"
    device = torch.device("cuda", device_index)
    words, die_sms = die_sm_words(device_index)
    return RubinDieLogitsSchedule(
        home=torch.zeros(max_requests, dtype=torch.int32, device=device),
        schedule_meta=torch.zeros(2, max(die_sms) + 1, 2, dtype=torch.int32, device=device),
        die_state=torch.zeros(2, 8, dtype=torch.int32, device=device),
        die_sms=die_sms,
        die_sm_words=words,
        split_kv=split_kv,
    )


def use_die_logits(num_domains: int, next_n: int, keys: int | None) -> bool:
    """Whether a decode step's indexer logits take the die-aware launch: two locality domains, a
    verify window of at most ``DIE_LOGITS_MAX_NEXT_N`` rows and at least ``DIE_LOGITS_MIN_KEYS``
    keys per launch. ``keys`` None (not known on the host) keeps the plain kernel."""
    return (
        num_domains == 2
        and next_n <= DIE_LOGITS_MAX_NEXT_N
        and keys is not None
        and keys >= DIE_LOGITS_MIN_KEYS
    )


def die_logits_calibrated(device_index: int) -> bool:
    """Whether the device's SM -> die table is measured; without it the plain kernel runs."""
    return sm_die_table(device_index) is not None


def die_logits_graph_variant(num_domains: int, max_seq_len: int) -> GraphVariant | None:
    """The ``die_logits`` decode graph variant, or None without two locality domains.

    A shape (batch size, draft length) whose largest step passes ``use_die_logits`` is captured for
    0 and 1, any other shape for 0 alone. A step's value is ``use_die_logits`` on the KV lengths its
    rows read. Either graph gives the same logits for any step, so a step whose value was not
    captured, or ranks agreeing on the larger value, replay the other one.

    The variant and its values depend only on facts every rank shares, so the ranks capture the
    same passes and exchange the same number of variant values. A rank without an SM -> die table
    still captures value 1, which then runs the plain kernel (``die_logits_schedule_of_step``).
    """
    if num_domains != 2:
        return None

    def values(batch_size: int, draft_len: int) -> tuple[int, ...]:
        return (0, 1) if use_die_logits(2, draft_len + 1, batch_size * max_seq_len) else (0,)

    def of_step(batch_size: int, draft_len: int, kv_lens: list[int]) -> int:
        return int(use_die_logits(2, draft_len + 1, sum(kv_lens)))

    def replayable(value: int, captured) -> int:
        return value if value in captured or not captured else captured[0]

    return GraphVariant(
        name=DIE_LOGITS_VARIANT, values=values, of_step=of_step, replayable=replayable
    )


def prepare_die_home(md: Any) -> None:
    """Write each generation request's home locality domain into ``md.die_home`` (int32 [max
    requests], allocated by the first call), in block-table row order.

    The homes are the KV cache manager's (``get_locality_domains``), the domains it placed the
    requests' index-K splits by. A CUDA graph's padding rows are dummy requests with KV caches of
    their own, so they read their own homes too.
    """
    if md.die_home is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "the die-aware homes must exist before the first CUDA graph capture"
        )
        md.die_home = torch.zeros(
            md.max_num_requests, dtype=torch.int32, device=md.kv_lens_cuda.device
        )
    if not md.request_ids:
        return
    homes = md.kv_cache_manager.get_locality_domains(md.request_ids[md.num_contexts : md.num_seqs])
    if homes:
        md.die_home[: len(homes)].copy_(
            maybe_pin_memory(torch.tensor(homes, dtype=torch.int32)), non_blocking=True
        )


def die_logits_schedule_of_step(
    md: Any, pools: Any, nc: int, ng: int, next_n: int
) -> RubinDieLogitsSchedule | None:
    """The step's die-aware decode-logits schedule, built, or None for the plain kernel.

    A CUDA graph's warmup or capture takes the die-aware launch when the graph serves value 1 of
    the ``die_logits`` variant, and ``md.prepare`` refreshes the homes before every replay. An
    eager step takes it when it passes ``use_die_logits`` on its keys, and writes its homes here.
    Either takes the plain kernel when the device's SM -> die table is not measured. ``pools`` is
    the target's DSA pools: its locality domains, request limit and the schedule, allocated by the
    first step that takes the launch.
    """
    if not ng or md.skip_indexer_for_gen_reqs:
        return None
    if md.is_cuda_graph:
        die = md.decode_graph_variant(DIE_LOGITS_VARIANT) == 1
    else:
        keys = int(md.get_indexer_kv_lens(md.kv_lens[nc : nc + ng]).sum())
        die = use_die_logits(pools.num_domains, next_n, keys)
    if not die or not die_logits_calibrated(torch.cuda.current_device()):
        return None
    if not md.is_cuda_graph:
        prepare_die_home(md)
    schedule = pools.die_logits
    if schedule is None:
        assert not torch.cuda.is_current_stream_capturing(), (
            "the die-aware logits schedule must exist before the first CUDA graph capture"
        )
        requests = pools.gen_requests or md.max_num_requests
        schedule = allocate_die_logits_schedule(requests, torch.cuda.current_device())
        pools.die_logits = schedule
    return build_rubin_die_logits_schedule(
        md.gen_indexer_kv_lens_cuda_runtime, dataclasses.replace(schedule, home=md.die_home)
    )


def die_split_lens(
    context_lens: torch.Tensor, home: torch.Tensor, die: int, split_kv: int = SPLIT_KV
) -> torch.Tensor:
    """The keys of each request's whole ``split_kv``-key splits on ``die`` (int32, the shape of
    ``context_lens``): request b's splits ``2j + p`` with ``p = (die + home[b]) % 2``, or split 0
    on both dies when it has only one."""
    splits = (context_lens + split_kv - 1) // split_kv
    parity = torch.where(splits <= 1, 0, (home & 1) ^ die)
    return ((splits + 1 - parity) // 2 * split_kv).to(torch.int32)


def _spec(batch, lens, home="random", **overrides) -> dict:
    """``lens``: (low, high) key counts per request. ``home``: ``random``, ``zeros`` or ``ones``."""
    spec = dict(batch=batch, lens=tuple(lens), home=home)
    spec.update(overrides)
    return spec


class BuildRubinDieLogitsSchedule(OpWrapper):
    """Fills ``schedule.schedule_meta`` (``allocate_die_logits_schedule``) for requests of
    ``context_lens`` (int32 [B]) keys whose homes are ``schedule.home[:B]``, and returns it.

    Request b has ``n_b = ceil(len_b / 256)`` splits; die d holds splits ``2j + p`` with
    ``p = (d + home[b]) % 2``, that is ``(n_b + 1 - p) // 2`` whole splits. A request of one split
    takes ``p = 0`` on both dies: each die scores it, as the kernel does. ``schedule_meta[d]`` is
    DeepGEMM's partition of those whole splits over die d's SMs.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one-split requests: both dies take split 0 of each", spec=_spec(4, (1, 256))),
        Cell(
            why="TEP8 GEN verify b1: one long context split over both dies",
            spec=_spec(1, (200000, 262144), home="ones"),
        ),
        Cell(
            why="DEP16 GEN verify b12, mixed homes, odd and even split counts",
            spec=_spec(12, (24000, 64000)),
        ),
        Cell(
            why="two-split boundary: 257 to 512 keys, every home on die 0",
            spec=_spec(16, (257, 512), home="zeros"),
        ),
    )
    note = """
    ARCHS lists what was driven: sm_107 (VR200).

    The schedule is built once per step and read by every indexer layer's logits launch, which takes
    it as ``die_schedule``. ``home`` must be the homes the KV cache placed the requests' splits by;
    any other ``home`` still gives the plain kernel's logits, with the misplaced splits read across
    the link. The schedule builder is DeepGEMM's (the same partition as
    ``get_paged_mqa_logits_metadata``), over each die's SM count rather than the device's.

    Three elementwise ops and one DeepGEMM call per die on fixed-address buffers: no host
    synchronization, so the build may be captured in a CUDA graph.
    """

    def __call__(
        self, context_lens: torch.Tensor, schedule: RubinDieLogitsSchedule
    ) -> RubinDieLogitsSchedule:
        home = schedule.home[: context_lens.shape[0]]
        for d, sms in enumerate(schedule.die_sms):
            lens = die_split_lens(context_lens, home, d, schedule.split_kv)
            meta = _deep_gemm_paged_metadata(lens.reshape(-1, 1), SCHEDULE_BLOCK_KV, sms)
            schedule.schedule_meta[d, : sms + 1].copy_(meta, non_blocking=True)
        return schedule

    def reference(self, context_lens: torch.Tensor, schedule: RubinDieLogitsSchedule) -> dict:
        """Each die's key count per request and its schedule, in Python integers."""
        lens, homes = context_lens.tolist(), schedule.home.tolist()
        out = dict(context_lens=[], schedule_meta=[])
        for d, sms in enumerate(schedule.die_sms):
            counts = []
            for b, length in enumerate(lens):
                splits = -(-length // schedule.split_kv)
                parity = 0 if splits <= 1 else (d + homes[b]) % 2
                counts.append(len(range(parity, splits, 2)) * schedule.split_kv)
            out["context_lens"].append(counts)
            out["schedule_meta"].append(_schedule_reference(counts, sms))
        return out

    def is_valid(self, context_lens: torch.Tensor, schedule: RubinDieLogitsSchedule) -> None:
        assert context_lens.dtype == torch.int32, "context_lens must be int32"
        assert context_lens.shape[0] <= schedule.home.shape[0], (
            "more requests than the schedule holds"
        )
        home = schedule.home[: context_lens.shape[0]]
        assert bool(((home == 0) | (home == 1)).all()), "home must be 0 or 1"
        assert schedule.schedule_meta.shape[1] == max(schedule.die_sms) + 1


def _schedule_reference(counts: list[int], num_sms: int) -> list[tuple[int, int]]:
    """DeepGEMM's partition of ceil(count / 256) units per request over ``num_sms`` CTAs."""
    prefix, total = [], 0
    for count in counts:
        total += -(-count // SPLIT_KV)
        prefix.append(total)
    quota, rem = divmod(total, num_sms)
    rows = []
    for sm in range(num_sms + 1):
        w = sm * quota + min(sm, rem)
        r = next((i for i, p in enumerate(prefix) if p > w), len(counts))
        rows.append((r, w - (prefix[r - 1] if r else 0)) if r < len(counts) else (len(counts), 0))
    return rows


build_rubin_die_logits_schedule = BuildRubinDieLogitsSchedule()
