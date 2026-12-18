# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``expert_tactics``: the expert runner's kernel configuration named per tuning bucket.

The built-in leaf calls the autotuned ``trtllm::fp4_block_scale_moe_runner`` custom op, whose
tactic is whatever the autotuner's cache holds for the call's bucket on that rank -- and the
ranks' caches disagree (each tuned alone). The flat MoE chain instead names the tactic: the
catalog ``fp4_block_scale_moe_runner`` with ``tactic=`` calls the same C++ runner with exactly
that configuration, the same on every rank.

* ``EXPERT_TACTICS`` maps the autotuner's own bucket of the call (``bucket_rule``: the engine's
  ``map_to_tuning_buckets`` for this call -- under attention DP the dispatched rows divided by
  the EP size, then the largest power of two, capped at 8192) to the tactic rank 0 picked in a
  tuned autotuner cache for this geometry, every bucket 1..8192 (bucket 32 is ``[32, 236]``,
  pinned on every rank there by a 928-tactic sweep on real skewed routing).
* ``EXPERT_TACTICS_ABOVE_8192`` holds the bucket the rule returns above 8192 tokens per rank: the
  call's ``tune_max_num_tokens`` itself, when that exceeds 8192 (``max_num_tokens`` 12288 on the ctx
  role). A layer's table takes such an entry only when its rule's top bucket is that value, so at a
  ``max_num_tokens`` of at most 8192 the table is ``EXPERT_TACTICS`` unchanged.

The table is checked once, at load (``check_table``), on every rank, and the refusal is agreed:
it must hold every bucket the layer's rule can return (``missing_buckets``: 1, 2, 4, .. up to the
rule's top bucket, which is the call's ``tune_max_num_tokens`` when that exceeds 8192), and each
entry must be inside the catalog entry's declared domain. On sm107: listed by the runner at the
bucket's profiled row count, and admitted by the entry's guard at the bucket's first and last
dispatched row count. On sm103 (``DISPATCHED_ROWS_ONLY_SMS``: no certified Muse dep8 domain):
listed by the runner at every row count the rule maps to the bucket (every integer, not only the
multiples of the EP size), the profiled row count not required. So a served call always finds its
bucket's tactic; there is no per-rank or agreed
autotuner fallback to fall into.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, List, Tuple

#: (tuning bucket -> (tile, config)) of the Muse dep8 expert call (top-8, intermediate 4096,
#: 32 local experts, SwiGLU): rank 0's picks in a tuned autotuner cache of this geometry.
EXPERT_TACTICS: Dict[int, Tuple[int, int]] = {
    1: (8, 284),
    2: (8, 312),
    4: (8, 187),
    8: (8, 317),
    16: (8, 145),
    32: (32, 236),
    64: (16, 136),
    128: (128, 23),
    256: (128, 20),
    512: (128, 22),
    1024: (128, 11),
    2048: (128, 11),
    4096: (256, 7),
    8192: (256, 5),
}

#: (top tuning bucket above 8192 -> (tile, config)): the bucket the rule returns for a call of more
#: than 8192 rows per rank when its ``tune_max_num_tokens`` exceeds 8192 (dispatched rows
#: 8 x 8193 .. 8 x 12288 at ``max_num_tokens`` 12288). The entry is the pair with the lowest mean
#: time over the bucket's served ends (65544 and 98304 dispatched rows, uniform / moderately /
#: strongly skewed routing) among the pairs the runner lists at 12288, 65544 and 98304 rows and that
#: are bitwise the runner's own choice ``[-1, -1]`` there: (256, 7), 2.6 % below the runner's own
#: choice (all 32 listed pairs are bitwise it). The autotuner's profile point (12288 rows) is a
#: bucket-1024 call under this rule; its fastest pair (128, 11) is 15.9 % slower at the served rows
#: (measured).
EXPERT_TACTICS_ABOVE_8192: Dict[int, Tuple[int, int]] = {
    12288: (256, 7),
}

#: sm103 (GB300): the same geometry's entries on the sm103 runner (config indices are per architecture: the sm107
#: table's are not sm103's, and sm103 has no certified Muse dep8 attention-DP domain, so every entry must be LISTED by
#: the runner at every row count of its bucket, every integer: ``check_table``'s sm103 rule). Measured
#: with the catalog op, cold weights, CUDA graph, mean of the bucket's
#: lower / middle / upper dispatched rows; the FC2 rows in (token, slot) order are bitwise equal across EVERY pair
#: listed at a bucket's rows and equal to the served cache's picks (buckets 1..64).
#: * buckets 1..8: the fastest pair listed at the bucket's profiled rows and at every dispatched row; the
#:   wider every-dispatched-row sets hold nothing more than 1.7 % faster (0.5 us at bucket 1).
#: * buckets 16, 32, 64: [128, 4], the fastest pair listed at every dispatched row (145.0 / 146.8 / 149.3 us
#:   mean; 16: (32, 22) 151.5; 32: (128, 5) 147.2, the served (8, 75) 160.3 unlisted; 64: (128, 5) 149.5). No pair
#:   is listed at both the profiled rows (32 / 64) and every dispatched row of buckets 32 / 64, and an attention-DP
#:   call of bucket b never runs at b rows (it dispatches 8 b .. 8 (2 b - 1)): the sm103 rule does not require them.
#:   Tile 128 is a stack tile (a2a_stack ``transport.TILES``): every round of the stack's band 20..256 tokens per rank
#:   (buckets 16..256) names [128, 4].
#: * buckets 128..8192: rank 0 of the served GB300 autotuner cache;
#:   128 / 256 hold [128, 4] on every rank; listed at every dispatched row.
EXPERT_TACTICS_SM103: Dict[int, Tuple[int, int]] = {
    1: (16, 22),
    2: (8, 9),
    4: (8, 4),
    8: (16, 22),
    16: (128, 4),
    32: (128, 4),
    64: (128, 4),
    128: (128, 4),
    256: (128, 4),
    512: (128, 4),
    1024: (128, 5),
    2048: (256, 1),
    4096: (256, 1),
    8192: (256, 1),
}

#: sm103 at 16 local experts (EP16). The 32-local entries of buckets 2..64 are not listed by the
#: runner at every dispatched row of the 16-local geometry (catalog op,
#: every pair listed at every dispatched row, timed at the bucket's lower / middle / upper rows), so this geometry has
#: its own entries: buckets 1..256 = the fastest pair of a stack tile at the dispatched rows (FC2 rows bitwise the
#: served autotuner's pick and the first listed pair at every bucket); 512..8192 = the sm103 entries, listed at every
#: dispatched row of this geometry too.
EXPERT_TACTICS_SM103_L16: Dict[int, Tuple[int, int]] = {
    1: (8, 4),
    2: (16, 22),
    4: (128, 4),
    8: (128, 4),
    16: (128, 4),
    32: (128, 4),
    64: (128, 4),
    128: (128, 5),
    256: (128, 5),
    512: (128, 4),
    1024: (128, 5),
    2048: (256, 1),
    4096: (256, 1),
    8192: (256, 1),
}

#: sm103 at 8 local experts (EP32). Derived on one GB300: per
#: bucket of the EP32 attention-DP rule, the first candidate the runner LISTS at EVERY dispatched row of the bucket's
#: span, candidates in order the 16-local entry, the 32-local entry, then the runner's own list at the span's first row.
#: Buckets 4..8192 keep the 16-local entries; buckets 1 and 2 (1..127 dispatched rows, fewer than 4 tokens per rank)
#: take the runner's first listed pair (the 16- / 32-local pairs are not listed there). Valid, NOT timed (to be tuned
#: like the 16-local table).
EXPERT_TACTICS_SM103_L8: Dict[int, Tuple[int, int]] = {
    1: (32, 0),
    2: (128, 0),
    4: (128, 4),
    8: (128, 4),
    16: (128, 4),
    32: (128, 4),
    64: (128, 4),
    128: (128, 5),
    256: (128, 5),
    512: (128, 4),
    1024: (128, 5),
    2048: (256, 1),
    4096: (256, 1),
    8192: (256, 1),
}

#: Tables of an (SM, local experts) geometry that differs from the SM's 32-local table (``ExpertTactics.for_call``).
EXPERT_TACTICS_BY_SM_LOCAL: Dict[Tuple[int, int], Dict[int, Tuple[int, int]]] = {
    (103, 16): EXPERT_TACTICS_SM103_L16,
    (103, 8): EXPERT_TACTICS_SM103_L8,
}

#: The tables per SM number (``dispatch.sm_of``). sm103 has no entry above 8192 tokens per rank yet: a layer whose
#: rule's top bucket exceeds 8192 (the ctx role's ``max_num_tokens`` 12288) misses it and ``check_table`` refuses.
EXPERT_TACTICS_BY_SM: Dict[int, Dict[int, Tuple[int, int]]] = {
    107: EXPERT_TACTICS,
    103: EXPERT_TACTICS_SM103,
}
EXPERT_TACTICS_ABOVE_8192_BY_SM: Dict[int, Dict[int, Tuple[int, int]]] = {
    107: EXPERT_TACTICS_ABOVE_8192,
    103: {},
}

#: The SMs whose entries ``check_table`` checks on the dispatched rows only : no certified Muse
#: dep8 attention-DP domain there (the catalog's ``MUSE_DEP8_DP_UNLISTED`` pairs are sm107 config indices, so
#: ``muse_dep8_dp_admits`` is not consulted), so an entry must be LISTED by the runner at EVERY row count the layer's
#: rule maps to its bucket (``bucket_spans``: every integer 1 .. EP size x the top bucket -- no assumption that the
#: dispatch pads to a multiple of the EP size); the bucket's profiled row count (b rows: the autotuner's profile
#: point, which an attention-DP call of bucket b never runs at) is not required. One runner query per row count,
#: ~0.012 ms each (65,536 counts at EP8: ~0.8 s), once per geometry at load.
DISPATCHED_ROWS_ONLY_SMS = frozenset({103})


def device_sm() -> int:
    """The current CUDA device's SM number (``(10, 3)`` -> 103)."""
    import torch

    major, minor = torch.cuda.get_device_capability()
    return 10 * int(major) + int(minor)


def expert_tactics_for(sm: int) -> Dict[int, Tuple[int, int]]:
    """The bucket table of SM ``sm``.

    Raises:
        KeyError: on an SM without a table.
    """
    if sm not in EXPERT_TACTICS_BY_SM:
        raise KeyError(
            f"expert_tactics: no table for sm{sm} (tables: {sorted(EXPERT_TACTICS_BY_SM)})"
        )
    return EXPERT_TACTICS_BY_SM[sm]


def bucket_rule(ep_size: int, tune_max_num_tokens: int, use_dp: bool) -> Callable[[int], int]:
    """The autotuner's bucket of a call's row count, read off the engine's own tuning spec for the
    expert runner (never re-derived here)."""
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

    spec = FP4BlockScaleMoERunner.get_dynamic_tensor_specs(ep_size, tune_max_num_tokens, use_dp)[0]
    return spec.map_to_tuning_buckets


#: The environment value of the gen lever ``expert_tactic_rows``: ``<first>-<last>:<tile>,<config>`` spans of
#: dispatched rows, ``;``-separated (e.g. ``832-1016:128,23``).
ROW_OVERRIDES_ENV = "MUSESPARK_OPEN_DEP8_EXPERT_TACTIC_ROWS"

#: A named span: (first dispatched row, last dispatched row, (tile, config)).
RowOverride = Tuple[int, int, Tuple[int, int]]


def parse_row_overrides(text: str) -> Tuple[RowOverride, ...]:
    """``ROW_OVERRIDES_ENV``'s value as sorted spans.

    Raises:
        ValueError: a malformed span, first > last, first < 1, or overlapping spans.
    """
    spans = []
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        try:
            span, pair = part.split(":")
            first, last = (int(x) for x in span.split("-"))
            tile, config = (int(x) for x in pair.split(","))
        except ValueError:
            raise ValueError(
                f"expert_tactics {ROW_OVERRIDES_ENV}: {part!r} is not "
                f"<first>-<last>:<tile>,<config>"
            ) from None
        if not 1 <= first <= last:
            raise ValueError(
                f"expert_tactics {ROW_OVERRIDES_ENV}: span {first}-{last} is empty or starts below 1"
            )
        spans.append((first, last, (tile, config)))
    spans.sort()
    for (_, last, _), (first, _, _) in zip(spans, spans[1:]):
        if first <= last:
            raise ValueError(f"expert_tactics {ROW_OVERRIDES_ENV}: spans overlap at row {first}")
    return tuple(spans)


@dataclasses.dataclass(frozen=True)
class ExpertTactics:
    """One layer's table: its call's bucket rule and the tactic per bucket, (gen lever
    ``expert_tactic_rows``, default none) named row spans whose tactic overrides their bucket's, and
    the SM whose table and ``check_table`` rule it is (0: the current device's)."""

    rule: Callable[[int], int]
    table: Dict[int, Tuple[int, int]]
    overrides: Tuple[RowOverride, ...] = ()
    sm: int = 0

    @classmethod
    def for_call(cls, arguments: Dict[str, Any], sm: int = 0) -> "ExpertTactics":
        """The table for a layer whose expert call takes ``arguments`` (``flat_moe.expert_arguments``), on SM ``sm``
        (0: the current device's)."""
        sm = sm or device_sm()
        ep_size = arguments["num_experts"] // arguments["local_num_experts"]
        rule = bucket_rule(ep_size, arguments["tune_max_num_tokens"], arguments["use_dp"])
        local = EXPERT_TACTICS_BY_SM_LOCAL.get((sm, int(arguments["local_num_experts"])))
        table = dict(local if local is not None else expert_tactics_for(sm))
        above = EXPERT_TACTICS_ABOVE_8192_BY_SM.get(sm, {})
        top = rule(ep_size << 40)  # the bucket every larger call falls into
        if top in above:
            table[top] = above[top]
        return cls(rule=rule, table=table, sm=sm)

    def tactic(self, rows: int) -> Tuple[int, int]:
        """The named tactic of a call with ``rows`` dispatched rows.

        Raises:
            KeyError: if the rule's bucket is not in the table (``check_table`` refuses such a
                table at load, so a served layer never gets here).
        """
        for first, last, tactic in self.overrides:
            if first <= rows <= last:
                return tactic
        bucket = self.rule(rows)
        if bucket not in self.table:
            raise KeyError(
                f"expert_tactics: no tactic for bucket {bucket} ({rows} dispatched rows)"
            )
        return self.table[bucket]


def missing_buckets(rule: Callable[[int], int], buckets, ep_size: int) -> List[int]:
    """The buckets ``rule`` can return for some dispatched row count that ``buckets`` lacks.

    The rule deflates the rows by the EP size and takes the largest power of two, at least 1, up
    to its top bucket ``rule(ep_size << 40)`` (8192, or the call's ``tune_max_num_tokens`` when
    that is larger): so it returns 1, 2, 4, .. 8192 and the top bucket, and nothing else."""
    top = rule(ep_size << 40)
    reachable = {rule(ep_size * (1 << i)) for i in range(max(top, 1).bit_length())} | {rule(1), top}
    return sorted(reachable - set(buckets))


def _runner(arguments: Dict[str, Any], top_k: int):
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import FP4BlockScaleMoERunner

    a = arguments
    return FP4BlockScaleMoERunner(
        a["num_experts"],
        top_k,
        None,
        None,
        a["intermediate_size"],
        a["local_expert_offset"],
        a["local_num_experts"],
        None,
        a["routing_method_type"],
        False,
        a["act_type"],
        tune_max_num_tokens=a["tune_max_num_tokens"],
        use_dp=a["use_dp"],
    )


def bucket_spans(
    rule: Callable[[int], int], ep_size: int, top_bucket: int
) -> Dict[int, Tuple[int, int]]:
    """``bucket -> (first, last)`` row count the rule maps to it, over EVERY integer row count 1 .. ``ep_size x
    top_bucket`` (a dep8 call's rows end at ``ep_size x`` its per-rank ``max_num_tokens``, at most the top bucket).
    Read off the rule itself, not re-derived; the rule is non-decreasing in the rows, so each bucket's counts are
    one span (checked: a bucket returned again after another one raises).

    Raises:
        ValueError: if the rule returns a bucket again after a different one.
    """
    spans: Dict[int, Tuple[int, int]] = {}
    previous = None
    for rows in range(1, ep_size * top_bucket + 1):
        bucket = rule(rows)
        if bucket != previous:
            if bucket in spans:
                raise ValueError(
                    f"expert_tactics: the bucket rule returns bucket {bucket} again at {rows} rows"
                )
            spans[bucket] = (rows, rows)
            previous = bucket
        else:
            spans[bucket] = (spans[bucket][0], rows)
    return spans


def dispatched_row_ends(bucket: int, ep_size: int, top_bucket: int) -> Tuple[int, int]:
    """The first and the last dispatched row count of a tuning bucket under attention DP:
    ``ep_size x bucket`` .. ``ep_size x (2 bucket - 1)`` (the rule deflates the rows by the EP
    size, then takes the largest power of two). The rule's top bucket (``top_bucket``, 8192)
    takes every larger call too; a dep8 step's rows end at ``ep_size x`` 8192 (the per-rank
    ``max_num_tokens``), so its range is that one count."""
    last = ep_size * bucket if bucket == top_bucket else ep_size * (2 * bucket - 1)
    return ep_size * bucket, last


def check_row_overrides(
    arguments: Dict[str, Any],
    hidden_size: int,
    top_k: int,
    overrides: Tuple[RowOverride, ...],
    tiles: Tuple[int, ...],
) -> List[str]:
    """The named spans outside what the served call can take (empty: every span is servable).

    Every dispatched row count of a span that a dep8 step can produce (the multiples of the EP size in it) must
    have the span's pair LISTED by the runner at that count (stricter than ``check_table``'s certified unlisted
    spans: an override never relies on ``muse_dep8_dp_admits``), and the pair's tile must be one whose routing
    metadata the one-hop dispatch writes (``tiles``: ``a2a_stack.transport.TILES``).
    """
    a = arguments
    runner = _runner(arguments, top_k).get_runner()
    ep_size = a["num_experts"] // a["local_num_experts"]
    bad = []
    for first, last, tactic in overrides:
        if tactic[0] not in tiles:
            bad.append(
                f"rows {first}-{last}: tile {tactic[0]} is not one of the dispatch's tiles {list(tiles)}"
            )
        start = -(-first // ep_size) * ep_size
        for rows in range(start, last + 1, ep_size):
            valid = runner.get_valid_configs(
                top_k, hidden_size, a["intermediate_size"], a["local_num_experts"], rows
            )
            if list(tactic) not in [list(v) for v in valid]:
                bad.append(
                    f"rows {first}-{last}: {list(tactic)} is not listed by the runner at {rows} rows"
                )
                break
    return bad


def domain_text(sm: int) -> str:
    """What ``check_table`` checks for a table of SM ``sm``, in words (the installer's log line)."""
    if sm in DISPATCHED_ROWS_ONLY_SMS:
        return f"listed by the sm{sm} runner at every row count of its bucket; sm{sm} has no certified pair"
    return "listed by the runner, or a certified Muse dep8 attention-DP pair"


def check_table(
    arguments: Dict[str, Any], hidden_size: int, top_k: int, tactics: ExpertTactics
) -> List[str]:
    """The table entries outside the catalog ``fp4_block_scale_moe_runner``'s declared domain for
    this layer's geometry, and buckets the rule does not produce (empty: every entry is inside).
    The rule is the table's SM's (``tactics.sm``; 0: the current device's).

    sm107: each entry must be a configuration the runner lists at the row count the autotuner
    profiled its bucket with (the bucket value itself: the entry is the autotuner's pick there),
    and at the first and the last dispatched row count of its bucket (``dispatched_row_ends``) the
    entry's guard must admit it: listed by the runner at that count, or a pair of the entry's
    certified Muse dep8 attention-DP domain (``muse_dep8_dp_admits``). Under attention DP the
    runner's tile-selection heuristic leaves the pairs of buckets 8, 16, 32 and 64 out of its list
    at the upper rows of those buckets; the v1 serving ran them there through the autotuner
    cache, as this target does, and the entry certifies them on exactly those spans. The row
    counts between the two ends are checked by the target's test (one runner query each), not
    at load.

    ``DISPATCHED_ROWS_ONLY_SMS`` (sm103): each entry must be listed by the runner at EVERY row
    count the rule maps to its bucket (``bucket_spans``: every integer, checked here); the profiled
    row count is not required (an attention-DP call never runs there) and no certified pair is
    admitted (the sm107 domain's config indices are not this runner's). The first unlisted count
    of an entry is reported.
    """
    from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
        muse_dep8_dp_admits,
    )

    a = arguments
    runner = _runner(arguments, top_k).get_runner()
    ep_size = a["num_experts"] // a["local_num_experts"]
    top_bucket = tactics.rule(ep_size << 40)  # the bucket every larger call falls into
    sm = tactics.sm or device_sm()
    spans = (
        bucket_spans(tactics.rule, ep_size, top_bucket) if sm in DISPATCHED_ROWS_ONLY_SMS else {}
    )

    def listed(tactic, rows: int) -> bool:
        valid = runner.get_valid_configs(
            top_k, hidden_size, a["intermediate_size"], a["local_num_experts"], rows
        )
        return list(tactic) in [list(v) for v in valid]

    bad = [
        f"bucket {bucket}: the layer's rule returns it (from {ep_size * bucket} dispatched rows) and the "
        "table names no tactic for it"
        for bucket in missing_buckets(tactics.rule, tactics.table, ep_size)
    ]
    for bucket, tactic in sorted(tactics.table.items()):
        if tactics.rule(ep_size * bucket) != bucket:
            bad.append(
                f"bucket {bucket}: {ep_size * bucket} rows map to bucket {tactics.rule(ep_size * bucket)}"
            )
        if sm in DISPATCHED_ROWS_ONLY_SMS:
            first, last = spans.get(bucket, (1, 0))
            unlisted = next(
                (rows for rows in range(first, last + 1) if not listed(tactic, rows)), None
            )
            if unlisted is not None:
                bad.append(
                    f"bucket {bucket}: {list(tactic)} at {unlisted} dispatched rows is not listed by the sm{sm} runner "
                    f"(sm{sm} has no certified Muse dep8 pair: every row count of the bucket must be listed)"
                )
            continue
        if not listed(tactic, bucket):
            bad.append(f"bucket {bucket}: {list(tactic)} is not valid at {bucket} rows")
        for rows in sorted(set(dispatched_row_ends(bucket, ep_size, top_bucket))):
            if not (
                listed(tactic, rows)
                or muse_dep8_dp_admits(
                    tactic,
                    rows,
                    hidden=hidden_size,
                    num_experts=a["num_experts"],
                    top_k=top_k,
                    intermediate_size=a["intermediate_size"],
                    local_expert_offset=a["local_expert_offset"],
                    local_num_experts=a["local_num_experts"],
                    do_finalize=False,
                    act_type=a["act_type"],
                    use_dp=a["use_dp"],
                    pre_routed=True,
                )
            ):
                bad.append(
                    f"bucket {bucket}: {list(tactic)} at {rows} dispatched rows is outside the catalog "
                    "entry's domain (not listed by the runner, not a certified Muse dep8 pair)"
                )
    return bad
