# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0.
"""Sparse MLA selection: choose a schedule, size buffers, then fill the SM grid.

``rows`` is planned B*Q, ``query_length`` is planned Q, and ``capacity`` counts
selected slots (each source rounded to 128, at least 256 in total), not raw KV
context. Live lengths and indices remain runtime inputs. A query/head grid has
rows*ceil(heads/tile_Q) work tiles; a 2CTA tile consumes two CTAs.

Selection tries qualified schedules before the small-grid defaults, then
sizes buffers and fills the remaining grid with KV/V partitions. Row-to-SM
ratios estimate available work, not achieved occupancy. Head/capacity/Q and
wave cutoffs are measured crossovers (GB300 unless a rule names other
devices), not hardware or model limits;
resource and layout eligibility is checked separately by the kernel config.
"""

from dataclasses import dataclass, replace
from math import ceil


QUALIFIED_POLICY_HEADS = (8, 16, 32, 64, 128)


# D576 (DSA) sparse MLA: one CTA per (query token, 64 heads) on the 1CTA
# keeps-MMA-AB q64 schedule with four Gather4 issue warps and the uniform quad
# cache (fixed by the D576 1CTA config). Only the split varies with the plan:
# below D576_SPLIT_KV_MIN_CTAS CTAs most SMs would idle, so every token's top-k
# list is split into S contiguous tile ranges (one CTA each) and the 1CTA GMEM
# reducer merges the partials, following trtllm-gen's MLA generation rule.
D576_SPLIT_KV_MIN_CTAS = 96
D576_SPLIT_KV_CHOICES = (16, 8, 4, 2)


@dataclass(frozen=True)
class SparseMlaProfile:
    """Kernel schedule; zero tile/split/V-partition values are resolved below."""

    family: str
    tile_size_q: int = 0
    split_kv: int = 1
    scheduler: str = "nonpersistent"
    reduction: str = "gmem_separate"
    head_dim_ctas: int = 1
    gather_issue_warps: int = 4
    balanced_registers: bool = False
    reuse_kv: bool = False
    reuse_kv_stages: int = 0
    paired_correction: bool = False
    single_kv_stream: bool = False
    defer_max_update: bool = False
    uniform_offset_cache: bool = False
    kv_pipeline_stages: int = 0
    # Native FP8 2CTA split K/V: K stages within kv_pipeline_stages.
    k_pipeline_stages: int = 2
    # Native FP8 2CTA fused quantized output: store rows from registers
    # instead of the staged output tile, whose SMEM then holds a V stage.
    quantized_output_from_registers: bool = False
    # Native FP8 2CTA fused quantized output: fold the row normalization into
    # the quantization multiplier (one multiply per value instead of two).
    fold_output_norm: bool = False
    kv_tile_size: int = 128
    page_pipeline_stages: int = 0
    whole_kv_tile: bool = False
    # Keep-AB with retained FP8 K: warp-specialized M64 QK/PV (Layout E), P in
    # shared memory and one N=256 PV pass per two D128 slices.
    ws_mma: bool = False
    # With ws_mma: columns per SMEM-transposed output chunk (32 or 64), 0 = direct.
    ws_store_cols: int = 0
    # With ws_store_cols=64: store each output chunk with a TMA tensor store.
    ws_tma_store: bool = False
    # With ws_tma_store and a quantized output: how many of each lane's eight
    # 32-channel tail stripes are only read and rounded to BF16 before the tail
    # releases O, and quantized after it, overlapping the next tile (0..8).
    ws_tail_staged_stripes: int = 0
    # Keep-AB WS FP8: stage a tile's Q in the next two K/V ring slices instead of a
    # dedicated 32 KB stage (the MMA warp still copies it to TMEM), so the ring
    # can retain more K/V slices.
    ws_q_in_kv: bool = False


def base_bf16_profile(rows, heads, capacity, sm_count):
    """Small-grid tile and split selection for BF16."""
    # BF16 BK128 cannot retain two complete D512 tiles in SMEM. A narrow
    # grid favors more small-Q tasks; a large grid amortizes M64's padding
    # and benefits from retaining one tile instead of reloading V.
    throughput_h32 = heads == 32 and rows * 2 >= sm_count and capacity >= 512
    throughput_bf16 = (
        heads >= 32 and (rows >= sm_count or throughput_h32) and (capacity >= 512)
    )
    short_list = capacity <= 256 and heads <= 64
    tile = (8 if heads <= 16 else 16) if short_list else 16 if heads <= 32 else 64
    if throughput_bf16:
        tile = 64
    profile = SparseMlaProfile(
        family="swap" if tile < 64 else "keep",
        tile_size_q=tile,
        split_kv=1 if short_list or throughput_bf16 else 0,
        head_dim_ctas=1 if throughput_bf16 else 0,
        balanced_registers=tile < 64,
        reuse_kv=throughput_bf16,
        reuse_kv_stages=4 if throughput_bf16 else 0,
        uniform_offset_cache=throughput_bf16
        and rows >= sm_count
        and (
            capacity >= 2048
            or (capacity >= 1024 and rows >= 2 * sm_count)
            or rows >= 8 * sm_count
        ),
    )
    cluster_splits = 1 << ((capacity + 255) // 256 - 1).bit_length()
    m16_work = rows * ((heads + 15) // 16)
    if (
        not short_list
        and tile == 16
        and (1 < cluster_splits <= 4)
        and (heads % 16 == 0)
        and (m16_work * cluster_splits <= sm_count // 2)
    ):
        # Same small-grid tradeoff as FP8: cluster fusion saves a launch, but
        # only the qualified two/four-split M16 layouts justify its overhead.
        profile = replace(profile, split_kv=cluster_splits, reduction="cluster")
    return profile


def base_fp8_profile(rows, heads, capacity, sm_count, rope_dim):
    """Small-grid tile and split selection for FP8.

    ``rope_dim`` is the QK-only RoPE width (64 for D576). Rules gated on
    ``rope_dim == 64`` are D576 crossovers measured on GB300 with top-k 2048;
    D512 plans use the remaining rules.
    """
    # M64 shares KV across more heads but can leave a small grid underfilled.
    # M16 exposes more tasks at the cost of repeating KV work for head tiles.
    throughput_h32 = heads == 32 and rows * 2 >= sm_count and (capacity >= 512)
    long_list = capacity >= 8192
    m16_work = rows * ((heads + 15) // 16)
    m16_one_step_work = m16_work * ((capacity + 255) // 256)
    use_keep = heads >= 64 and (
        capacity > 1024 and m16_one_step_work > sm_count or m16_work >= sm_count // 2
    )
    use_keep = use_keep or (long_list and heads >= 16 and (rows >= 8))
    use_keep = use_keep or (capacity <= 256 and heads >= 16)
    use_keep = use_keep or throughput_h32
    base_clusters = rows * ((heads + 127) // 128)
    keep_work = rows * ((heads + 63) // 64)
    kv_tiles = (capacity + 127) // 128
    split_limit = min(kv_tiles, max(1, sm_count // 4 // keep_work))
    kv_steps = (kv_tiles + split_limit - 1) // split_limit
    keep_splits = (kv_tiles + kv_steps - 1) // kv_steps
    prefer_wide_q = (
        heads >= 64
        and capacity >= 512
        and (kv_steps <= 2)
        and (keep_work * keep_splits * 4 >= sm_count // 2)
    )
    cluster_splits = 1 << ((capacity + 255) // 256 - 1).bit_length()
    m8_work = rows * ((heads + 7) // 8)
    one_tile_splits = (capacity + 127) // 128
    if heads == 32 and capacity >= 512 and rows >= sm_count:
        # Enough query rows amortize padded M64 work. Retaining two FP8 K
        # tiles saves V reloads; uniform coordinates amortize repeated D slices.
        # D576 prefill-sized grids over long lists use the H64 issuer budget
        # (GB300 top-k 2048, H24 prefill 8k: 1669 -> 1511 us).
        prefill = rope_dim == 64 and capacity >= 2048 and rows >= 8 * sm_count
        return SparseMlaProfile(
            family="keep",
            gather_issue_warps=8 if prefill else 4,
            reuse_kv=True,
            reuse_kv_stages=10,
            uniform_offset_cache=True,
            paired_correction=prefill,
            scheduler="clc",
        )
    if (
        heads >= 64
        and 512 <= capacity <= 1024
        and (sm_count // 2 <= keep_work * one_tile_splits <= sm_count)
    ):
        # One K tile per split fills about half to one device wave. Further
        # splitting cannot shorten the tile and only increases merge traffic.
        return SparseMlaProfile(
            family="keep", split_kv=one_tile_splits, reuse_kv=True, reuse_kv_stages=10
        )
    if heads == 32 and 32 <= rows <= sm_count // 2 and (capacity >= 512):
        # This intermediate grid favors M64 reuse, with a second split only
        # for longer lists; additional splits lose to their merge overhead.
        if rope_dim != 64 or capacity <= 1024:
            return SparseMlaProfile(
                family="keep",
                split_kv=1 if capacity <= 1024 else 2,
                reuse_kv=True,
                reuse_kv_stages=10,
            )
        # D576 long lists split KV up to one resident wave: four splits at
        # 32-37 rows (GB300 top-k 2048, 29.6 -> 21.8 us), otherwise two. They
        # use eight issuers; four splits finish their short K loops faster by
        # streaming V than by retaining K (22.9 -> 20.7 us), two-split grids
        # retain K with uniform coordinates (37.8 -> 36.3 us).
        wave_splits = 1 << ((sm_count // rows).bit_length() - 1)
        splits = min(4, max(2, wave_splits))
        retain = splits < 4
        return SparseMlaProfile(
            family="keep",
            split_kv=splits,
            gather_issue_warps=8,
            reuse_kv=retain,
            reuse_kv_stages=10 if retain else 0,
            uniform_offset_cache=retain,
        )
    if rope_dim == 64 and heads == 32 and 8 <= rows < 16 and capacity >= 2048:
        # Few D576 rows: M16 Swap-AB with resident-wave KV splits; retaining K
        # through PV beats reloading V (GB300 top-k 2048, B1 Sq8: 13.1 ->
        # 12.2 us).
        return SparseMlaProfile(
            family="swap", split_kv=0, reuse_kv=True, reuse_kv_stages=10
        )
    if heads <= 16 and rows * 4 >= sm_count and (capacity >= 512):
        # Narrow Q tiles avoid padded heads; twelve stages retain two FP8
        # tiles plus four prefetched D slices (four slices per D512 tile).
        return SparseMlaProfile(
            family="swap",
            tile_size_q=8 if heads <= 8 else 16,
            split_kv=2 if capacity > 1024 and rows * 2 <= sm_count else 1,
            balanced_registers=True,
            reuse_kv=True,
            reuse_kv_stages=12,
        )
    if capacity <= 256 and heads >= 16 and (m8_work * 4 <= sm_count // 2):
        # Short lists offer little KV parallelism. V partitions expose work
        # despite repeating QK/softmax, while M8 limits padded arithmetic.
        return SparseMlaProfile(
            family="swap", tile_size_q=8, head_dim_ctas=4, balanced_registers=True
        )
    # Partition V when the wide tile alone cannot fill a resident wave.
    if prefer_wide_q:
        return SparseMlaProfile(family="keep", split_kv=keep_splits, head_dim_ctas=4)
    elif (
        1 < cluster_splits <= 4
        and heads % 16 == 0
        and (m16_work * cluster_splits <= sm_count // 2)
    ):
        # A small two/four-split cluster avoids a standalone GMEM finisher.
        # Its coordination/residency cost loses for larger grids or split sets.
        return SparseMlaProfile(
            family="swap",
            split_kv=cluster_splits,
            reduction="cluster",
            head_dim_ctas=0,
            balanced_registers=True,
        )
    if (
        long_list
        and heads >= 128
        and (rows >= 8)
        and (base_clusters * 2 <= sm_count // 2)
    ):
        # Wide heads amortize the 2CTA layout; long lists provide enough KV
        # work to split when the query grid alone is small.
        return SparseMlaProfile(family="2cta", split_kv=0, gather_issue_warps=1)
    elif heads >= 128 and capacity >= 512 and (base_clusters * 2 >= sm_count // 2):
        return SparseMlaProfile(family="2cta", gather_issue_warps=1)
    return SparseMlaProfile(
        family="keep" if use_keep else "swap",
        split_kv=1 if throughput_h32 or (use_keep and capacity <= 1024) else 0,
        head_dim_ctas=1 if throughput_h32 else 0,
        balanced_registers=not use_keep,
        reuse_kv=capacity >= 512 and use_keep,
        reuse_kv_stages=10 if capacity >= 512 and use_keep else 0,
    )


def choose_bf16_profile(rows, heads, query_length, capacity, sm_count):
    """Prefer resident split grids or sustained-throughput schedules when eligible."""
    # Small-head workloads can retain one BK128 tile with five/six 32-KiB
    # stages: four hold D512, the rest prefetch. PV must release that tile
    # before next QK; this favors a single stream in the measured regions.
    if (
        heads <= 16
        and capacity >= 512
        and (rows * 2 >= sm_count)
        and (
            query_length <= 8
            or (
                heads <= 8
                and capacity <= 1024
                and (query_length >= 128)
                and (rows >= 8 * sm_count)
            )
        )
    ):
        return SparseMlaProfile(
            family="swap",
            tile_size_q=8 if heads <= 8 else 16,
            balanced_registers=True,
            reuse_kv=True,
            reuse_kv_stages=6
            if heads > 8 or (query_length <= 8 and rows >= 4 * sm_count)
            else 5,
            single_kv_stream=True,
            defer_max_update=True,
            scheduler="clc",
        )
    if (
        heads in (8, 16, 32, 64)
        and capacity >= 512
        and (query_length >= 128)
        and (rows >= 8 * sm_count)
    ):
        # Long-Q grids have ample tasks. Static persistence amortizes CTA
        # setup here; wider heads favor M64 reuse, narrow heads avoid padding.
        keep = heads >= 32
        return SparseMlaProfile(
            family="keep" if keep else "swap",
            tile_size_q=64 if keep else 8 if heads <= 8 else 16,
            balanced_registers=not keep,
            reuse_kv=True,
            reuse_kv_stages=5 if keep else 6,
            uniform_offset_cache=keep,
            scheduler="static",
        )
    if (
        heads in (32, 64)
        and rows * 2 >= sm_count
        and (query_length <= 8)
        and (capacity >= 512)
    ):
        # Decode with enough rows favors M64 reuse. Buffer sizing below
        # supplies its qualified gather/cache budget and scheduler crossover.
        return SparseMlaProfile(
            family="keep",
            reuse_kv=True,
            reuse_kv_stages=5,
            uniform_offset_cache=capacity >= 2048
            and rows >= sm_count
            or (capacity >= 1024 and rows >= 4 * sm_count)
            or rows >= 8 * sm_count,
        )
    if heads <= 16 and rows * 2 >= sm_count and (capacity >= 512):
        return SparseMlaProfile(
            family="swap",
            tile_size_q=8 if heads <= 8 else 16,
            balanced_registers=True,
            reuse_kv=True,
            reuse_kv_stages=6,
        )
    if heads == 128 and 2 <= sm_count // (2 * rows) <= 4 and (capacity >= 512):
        # Two M64 head tiles with BK64 reuse and a few KV splits fill this
        # small H128 grid. Larger grids favor the wide 2CTA path below.
        wave_splits = max(1, sm_count // 2 // rows)
        return SparseMlaProfile(
            family="keep",
            split_kv=wave_splits,
            gather_issue_warps=8,
            uniform_offset_cache=True,
            reuse_kv=True,
            reuse_kv_stages=10,
            kv_tile_size=64,
            page_pipeline_stages=2,
            defer_max_update=True,
        )
    if (
        capacity >= 512
        and rows * 4 >= sm_count
        and (heads == 128 or (heads in (32, 64) and rows * 2 <= sm_count))
    ):
        # BF16 2CTA amortizes wide-head work once enough clusters are present.
        # More K/V stages overlap gathers; coordinate caching costs registers,
        # so it is enabled only for the qualified H128 configuration.
        return SparseMlaProfile(
            family="2cta",
            kv_pipeline_stages=8,
            uniform_offset_cache=heads == 128,
            scheduler="clc" if heads == 128 and rows >= sm_count else "nonpersistent",
        )
    return base_bf16_profile(rows, heads, capacity, sm_count)


def choose_fp8_profile(
    rows,
    heads,
    query_length,
    capacity,
    sm_count,
    rope_dim,
    kv_cache_format="native",
    compute_capability=None,
    packed_query=False,
):
    """Prefer resident split grids or sustained-throughput schedules when eligible.

    Falls back to :func:`base_fp8_profile`; ``rope_dim`` has the same meaning.
    ``compute_capability`` and ``packed_query`` have the meaning of
    :func:`select_sparse_mla_profile`.
    """
    if (
        rope_dim == 64
        and heads == 32
        and query_length <= 8
        and capacity >= 2048
        and 16 <= rows <= sm_count // 8
    ):
        # D576: one M64 tile per row with a resident wave of KV splits beats
        # the one-stream M16 split below (GB300 top-k 2048, B4 Sq4: 17.2 ->
        # 15.6 us).
        wave_splits = 1 << ((sm_count // rows).bit_length() - 1)
        return SparseMlaProfile(
            family="keep",
            split_kv=min(wave_splits, capacity // 256),
            reuse_kv=True,
            reuse_kv_stages=10,
            paired_correction=True,
            page_pipeline_stages=2,
        )
    if (
        rope_dim == 64
        and 8 < heads <= 16
        and capacity >= 2048
        and (rows >= 8 * sm_count or query_length <= 8 and rows * 4 > sm_count)
    ):
        # Long D576 lists keep M16 Swap-AB with eight issuers, twelve retained
        # stages and separate K/V streams once each CTA owns a long KV range:
        # on prefill-sized grids (GB300 top-k 2048, H12 prefill 8k:
        # 1637 -> 1374 us) and on decode grids from a quarter wave up, where
        # the one-stream schedule below would split at most twice. Each row is
        # one M16 head tile. Up to one wave, split by the whole number of CTAs
        # per SM left over; just past one wave, split twice so the tail wave
        # is half as long; beyond that, CLC persistence balances the waves.
        # H12 top-k 2048, 32k context, one query per request, us:
        #   GB300 (152 SMs) rows 64: 41.8 -> 38.0, 128: 65.6 -> 56.5,
        #                   160: 92.3 -> 81.1, 320: 132.2 -> 123.0
        #   VR200 (212 SMs) rows 64: 30.8 -> 27.5, 128: 45.4 -> 38.6,
        #                   224: 73.3 -> 67.7, 424: 81.8 -> 76.6
        if rows <= sm_count:
            splits, scheduler = sm_count // rows, "nonpersistent"
        elif rows * 2 < 3 * sm_count:
            splits, scheduler = 2, "nonpersistent"
        else:
            splits, scheduler = 1, "clc"
        return SparseMlaProfile(
            family="swap",
            split_kv=splits,
            scheduler=scheduler,
            gather_issue_warps=8,
            balanced_registers=True,
            reuse_kv=True,
            reuse_kv_stages=12,
        )
    # These short-Q regions favor one KV stream with retained tiles and a
    # split grid near one device wave. The Q<=8 cutoff is empirical; the
    # kernel also supports prefill. Powers of two are policy, not a KV ABI.
    if (
        query_length <= 8
        and capacity >= 512
        and (
            heads <= 16
            and 32 <= rows <= sm_count
            and (not (heads <= 8 and capacity >= 2048 and (rows * 2 >= sm_count)))
            or (heads == 32 and 16 <= rows <= sm_count // 8 and (capacity >= 2048))
        )
    ):
        base_ctas = rows * ((heads + 15) // 16)
        wave_splits = max(1, sm_count // base_ctas)
        wave_splits = 1 << (wave_splits.bit_length() - 1)
        return SparseMlaProfile(
            family="swap",
            split_kv=wave_splits,
            balanced_registers=True,
            reuse_kv=True,
            reuse_kv_stages=10,
            single_kv_stream=True,
        )
    # Native FP8 D512 lists of 9-15 KV tiles (1024 < capacity < 2048, e.g. a
    # 128-row primary list plus 1024 extra rows). The crossovers below were
    # measured on unpacked rows; packed plans keep the general picks, since
    # their rows only bound the live tokens.
    mid_list = (
        1024 < capacity < 2048
        and kv_cache_format == "native"
        and not rope_dim
        and not packed_query
    )
    if heads == 128 and query_length <= 8 and rows == 1 and mid_list:
        # One row: one M64 tile per KV tile with four V partitions (resolved
        # below) beats the M16 Swap-AB split grid picked when the M64 grid
        # fills less than half the SMs. Capacity 1152, us: B200 10.88 ->
        # 10.14, GB300 10.18 -> 9.15, R100 11.42 -> 10.00 (CUDA events). Five
        # tiles keep Swap-AB (B200 capacity 640: 8.70 vs 9.06 us).
        return SparseMlaProfile(family="keep", split_kv=0, head_dim_ctas=0)
    if (
        heads == 128
        and query_length <= 8
        and (capacity >= 512)
        and (
            (8 if capacity <= 6 * 128 else 9 if mid_list else 16)
            <= rows
            <= sm_count // 4
        )
    ):
        # Two CTAs cover H128 without repeating KV loads across M64 tiles.
        # Up to six KV tiles, avoiding the separate split-KV merge wins from
        # eight query rows. Lists of 9-15 native tiles switch from nine rows,
        # where the M64 grid can no longer give each KV tile its own split on
        # SM100/SM103 (capacity 1152, M64 -> 2CTA us: B200 T=9 15.04 ->
        # 14.69, T=12 15.71 -> 14.75; GB300 T=10 14.78 -> 13.34; R100 T=10
        # 15.49 -> 14.85; T=8: B200 14.24 vs 14.75, GB300 13.25 vs 13.31).
        # Longer lists keep the sixteen-row crossover (B200 capacity 2176:
        # M64 faster through T=14). These are latency crossovers, not
        # kernel limits. Four splits help only the small, long-list grid
        # measured here.
        small_long_grid = capacity >= 2048 and rows <= sm_count // 8
        return SparseMlaProfile(
            family="2cta", split_kv=4 if small_long_grid else 1, gather_issue_warps=1
        )
    if (
        heads == 128
        and query_length <= 8
        and capacity < 512
        and kv_cache_format == "native"
        and not rope_dim
        and not packed_query
        and rows * 2 < sm_count
        and (
            rows * 4 >= sm_count
            or (
                compute_capability in ((10, 0), (10, 3))
                and (rows * 8 > sm_count or (capacity > 256 and rows >= 8))
            )
        )
    ):
        # Two or three KV tiles (capacity 256 / 384) give each CTA of the M64
        # grid below little work. That grid fills the device by
        # partitioning V, which repeats QK/softmax per partition. One 2CTA
        # cluster per row (one wave; the full-wave rule below takes over) is
        # faster once four V partitions no longer fit on SM100/SM103, from
        # eight rows with three tiles (replacing the M16 split-2 pick below
        # ten rows), and once two partitions fill the device elsewhere
        # (measured on SM107, where the one-wave 2CTA kernel has a higher
        # fixed latency). These are measured crossovers, not kernel limits.
        # Native FP8, Q1, rows = T, BF16 output, M64 -> 2CTA us (B200/GB300:
        # CUPTI, cold L2; R100: CUDA events, L2-resident):
        #   B200  (148 SMs) cap 256: T=19 9.98 -> 9.47, 38 11.82 -> 9.81,
        #                            73 12.83 -> 10.64; T=18 9.49 vs 9.57
        #                   cap 384: T=8 11.78 -> 10.05, 38 14.13 -> 10.56
        #   GB300 (152 SMs) cap 256: T=20 9.18 -> 8.67, 40 11.17 -> 9.07;
        #                            T=19 8.67 vs 8.70
        #                   cap 384: T=8 10.83 -> 9.17, 40 13.41 -> 9.60
        #   R100  (216 SMs) cap 256: T=54 13.73 -> 10.22, 107 15.90 -> 11.37;
        #                            T=53 9.73 vs 10.22
        # The fused FP8 output widens the gap (B200 capacity 256, T=32: 11.62
        # -> 9.89, T=12: 9.92 -> 9.66), and so do token-flattened multi-token
        # rows (Sq6, 24 rows: 9.98 -> 9.28). On SM107, rows below the
        # threshold disagree by L2 state (cold inputs favor 2CTA from ~40 R100
        # rows, L2-resident ones M64 by 5-12%), and three tiles below 14 rows
        # keep the M16 split-2 pick (R100 T=8: 13.4 us; 2CTA 10.7, M64 not
        # measured).
        return SparseMlaProfile(family="2cta", gather_issue_warps=1)
    if (
        heads == 64
        and kv_cache_format == "native"
        and rope_dim == 0
        and query_length <= 8
        and 512 <= capacity < 2048
        and rows >= 16
        and rows * 2 < sm_count
    ):
        # DSv4 SWA128 + top-k 512/1024 (capacity 640/1152) below one M64 wave:
        # one 2CTA cluster per row, padded to 128 heads, shares each row's KV
        # gather across two SMs without a KV split or GMEM merge. Every M64
        # alternative either idles half the device (one split per row) or
        # pays a standalone merge (GB300 top-k 1024, 64 rows: 22.4 -> 17.4 us,
        # 24 rows: 17.1 -> 14.8 us; top-k 512, 24 rows: 14.9 -> 11.5 us).
        # Below 16 rows the split M64 grids win (top-k 1024, 8 rows: 11.3 vs
        # 14.1 us), and from one wave of rows the 1CTA throughput schedule
        # does (96 rows: 25.4 vs 27.1 us).
        return SparseMlaProfile(family="2cta", scheduler="static", gather_issue_warps=1)
    if heads == 64 and capacity >= 512 and (rows * 2 >= sm_count):
        # Sustained M64 work amortizes eight issuers, expanded coordinate
        # registers and CLC setup. Paired correction reduces stats traffic.
        return SparseMlaProfile(
            family="keep",
            gather_issue_warps=8,
            reuse_kv=True,
            reuse_kv_stages=10,
            uniform_offset_cache=True,
            scheduler="clc",
            paired_correction=True,
        )
    if heads == 128 and rows * 2 >= sm_count:
        # Planned capacity is at least 256. Once the two-CTA grid fills a
        # device wave, share KV across H128 even for short selected lists.
        # BF16's CLC choice below is a separately qualified schedule. Short-Q
        # rows gather distinct, mostly HBM-resident lists; a third D512 V stage
        # hides that latency, while L2-resident prefill gathers gain nothing
        # from it. tune_native_fp8_2cta_schedule refines these stages on SM103/SM107.
        return SparseMlaProfile(
            family="2cta",
            scheduler="static",
            gather_issue_warps=1,
            kv_pipeline_stages=5 if query_length <= 8 and not rope_dim else 0,
        )
    if (
        heads <= 16
        and capacity >= 512
        and (
            capacity <= 1024
            and rows >= (sm_count if heads > 8 else 2 * sm_count)
            or rows >= 8 * sm_count
        )
    ):
        # At high row counts, saved KV traffic outweighs M64 head padding.
        # Smaller grids retain M8/M16 to preserve independent work.
        return SparseMlaProfile(
            family="keep",
            reuse_kv=True,
            reuse_kv_stages=10,
            uniform_offset_cache=True,
            scheduler="clc",
        )
    return base_fp8_profile(rows, heads, capacity, sm_count, rope_dim)


def tune_native_fp8_2cta_schedule(
    profile: SparseMlaProfile,
    *,
    compute_capability,
    fused_output_quant: bool,
    q_is_fp8: bool,
    native_kv: bool,
    rope_dim: int,
    max_q_len: int,
    capacity: int,
    rows: int,
    packed_query: bool,
    output_block_size: int,
    heads: int,
    sm_count: int,
) -> SparseMlaProfile:
    """Select Dv panels, stages and output stores for H128 native FP8 D512 2CTA sparse MLA.

    Structural requirements, enforced when the kernel's configuration is
    built (``make_mla_decode_config`` and ``MlaDecodeTs.make_config``): Dv
    panels need the native FP8 D512 loaders, BF16 output, a nonpersistent
    single-split grid and N256 PV tiles (grid Z names the panel);
    register-stored quantized output needs a fused quantized output on the
    native FP8 split K/V pipeline; a third K stage needs that pipeline with
    five stages. Every other condition below is a measured scope (measured
    with H128 D512 native FP8 Q/KV and skip-correction threshold 8 on SM100,
    SM103 and SM107; the rules do not key on the threshold): outside it a plan
    keeps ``profile``, which means unmeasured, not unsupported. A fused
    quantized output arrives here with the staged output tile and K2V2.
    """
    if not (
        profile.family == "2cta"
        and heads == 128
        and q_is_fp8
        and native_kv
        and not rope_dim
    ):
        return profile
    if compute_capability == (10, 0):
        # Q1 decode with two or nine KV tiles: give each D256 panel a 2CTA
        # cluster while both fit in one wave. Measured scope: SM100, unpacked
        # plans, capacity 256 and 1152. A second wave repeats the KV scan
        # (capacity 1152, 38 rows: 1.76x slower), so the bound assumes every SM
        # pair can host a cluster; co-resident kernels or SM-limited contexts
        # that leave fewer resident clusters push rows near it into that wave.
        if (
            max_q_len == 1
            and capacity in (256, 1152)
            and 4 * rows <= sm_count
            and profile.scheduler == "nonpersistent"
            and profile.split_kv == 1
            and not fused_output_quant
            and not packed_query
        ):
            return replace(profile, head_dim_ctas=2)
        return profile
    if compute_capability not in ((10, 3), (10, 7)):
        return profile
    if fused_output_quant:
        # Plans of many rows with at most two KV tiles are bound by the per-row
        # epilogue. Storing the quantized rows from registers instead of the
        # staged output tile, and giving its SMEM to a third V stage, is faster
        # (capacity 256, 32K / 64K / 128K unpacked rows of 8K-token requests:
        # GB300 1858 -> 1710, 3720 -> 3413, 7425 -> 6824 us; VR200 1595 ->
        # 1461, 3187 -> 2914, 6372 -> 5826 us). The gain follows the row count,
        # not the query layout: on VR200, token-flattened plans (max_q_len = 1)
        # of 1024 / 2048 / 8192 rows run 1.07 / 1.13 / 1.16x faster (with the
        # fold below), while 384 rows run 1.4% slower (GB300: 2.9%). Measured
        # scope: rows >= 1024 (the smallest token-flattened size measured; 576
        # unpacked rows, VR200 1.026, are left out); capacity <= 256 (capacity
        # 1152 prefill, GB300 32K rows: 1.9% slower); unpacked plans (packed
        # rows only bound the live tokens, so a packed batch of short requests
        # can be decode-sized); SM107 in any query layout and SM103 with
        # max_q_len > 8 (GB300 was measured on unpacked prefill, >= 32K rows).
        if (
            rows >= 1024
            and not packed_query
            and capacity <= 256
            and (compute_capability == (10, 7) or max_q_len > 8)
        ):
            # The register-store epilogue is issue bound on VR200: folding the
            # row normalization into the quantizer multiplier saves 2 of 8
            # instructions per 4 values (VR200 capacity 256, 32K / 128K rows:
            # 1462 -> 1393, 5822 -> 5530 us). Measured scope: SM107 with
            # 128-value quantization blocks (smaller blocks run the overflow
            # guard per block); GB300 was not measured.
            # The staged tile keeps the separate normalization (measured): there
            # the finite-multiplier guard costs more than the fold saves (VR200
            # capacity 256, 384 decode rows: 3% slower), and capacity-1152
            # prefill rows gain nothing (8K / 32K rows: 2.1% / 1.3% slower).
            return replace(
                profile,
                kv_pipeline_stages=5,
                quantized_output_from_registers=True,
                fold_output_norm=compute_capability == (10, 7)
                and output_block_size == 128,
            )
        return profile
    if (
        compute_capability == (10, 3)
        and max_q_len <= 8
        and rows < 1024
        and not packed_query
        and capacity >= 1024
        and profile.kv_pipeline_stages == 5
    ):
        # Long decode lists gather mostly HBM-resident K rows; on GB300 a third
        # K stage (instead of a third V stage) hides that latency on the QK path
        # (capacity 1152, 384 rows, lists drawn from 32K / 128K / 256K-token
        # caches: 57.6 -> 56.3, 60.0 -> 58.5, 60.5 -> 58.1 us). Measured scope:
        # SM103, BF16 output, max_q_len <= 8, fewer than 1024 unpacked rows
        # (measured at 384), capacity 1152 (faster) and 2176 with short live
        # lists (0.985-1.003x the K2V3 speed, kept); other capacities from 1024
        # up were not measured. Larger plans (token-flattened prefill, large
        # decode batches) and packed plans were not measured and keep K2V3.
        # VR200 keeps K2V3 (K3V2 there: 8K-128K 0.2-1.4% slower, 256K 1.0%
        # faster).
        return replace(profile, k_pipeline_stages=3)
    return profile


def d576_v_split(total_ctas: int, sm_count: int) -> int:
    """V head-dim split of a split launch of ``total_ctas`` CTAs: 4 / 2 while the
    grid fills at most a quarter / half of the SMs, else 1."""
    if total_ctas * 4 <= sm_count:
        return 4
    if total_ctas * 2 <= sm_count:
        return 2
    return 1


def prefer_sparse_d576_reload(
    *, rows, heads, query_length, capacity, sm_count, general_profile
):
    """Choose native FP8 reload versus the general retained-KV/2CTA pipeline.

    ``capacity`` is the primary top-k slot count and ``rows`` is B*Q. H128
    benefits from sharing KV in 2CTA beyond the measured four-or-more native
    KV-partition region. For H64, small grids and short lists favor early K
    release. Longer queries increase within-request reuse; measured GB300
    crossovers keep q<=16 on reload, q<=32 through four SM-sized row groups,
    and larger query grids on retained KV. These are schedule crossovers, not
    supported-shape limits. ``general_profile`` is the existing alternative:
    its narrow-Q/V partitions and cluster finish beat a separate native merge
    on short lists. The native reload launch alone uses grid-z per row.
    """
    if rows > 65535:
        return False
    if capacity <= 512 and general_profile.family == "swap":
        return False
    if heads == 128:
        return select_sparse_mla_d576_split(rows * 2, capacity, sm_count)[0] >= 4
    if heads != 64:
        return False
    return (
        capacity <= 256
        or rows <= sm_count
        or query_length <= 16
        or (query_length <= 32 and rows <= 4 * sm_count)
    )


def resolve_sparse_mla_profile(
    *,
    rows,
    heads,
    query_length,
    capacity,
    dtype,
    sm_count,
    rope_dim=0,
    kv_cache_format="native",
    compute_capability=None,
    packed_query=False,
):
    """Choose, size and grid-fill the schedule for exactly ``heads`` heads.

    :func:`select_sparse_mla_profile` is the planning entry point; it maps
    unmeasured head counts before calling this.
    """
    if (
        kv_cache_format in ("nvfp4", "nvfp4.fp8rope", "fp8")
        and dtype == "fp8"
        and rope_dim in (0, 64)
        and heads <= 32
        and capacity >= 512
        and (rows * 2 >= sm_count or heads >= 16)
    ):
        # Retain complete converted tiles even when the query grid is small.
        # Fill one resident wave with power-of-two KV partitions, preserving
        # at least two tiles per split for the eight-issuer steady-state loop.
        # D512 NVFP4 goes down to one tile per split: at DSv4 capacities
        # (640/1152) two tiles per split left B1 on two CTAs (GB300 H16 B1
        # top-k 512: 12.0 -> 11.1 us, H32: 13.6 -> 12.5 us). Keep-AB takes
        # exactly one tile per split when every tile fits in the wave, since a
        # power-of-two count leaves a two-tile CTA on the critical path (H32
        # top-k 512, B2: 12.0 -> 10.0 us; top-k 1024, B1: 12.5 -> 10.9 us);
        # eight-issuer Swap-AB needs a multi-tile steady-state loop.
        # Persistent 1CTA queues do not enumerate KV splits, so small grids
        # use the same reuse resources with a nonpersistent split schedule.
        persistent = rows * 2 >= sm_count
        # Above sixteen heads, WS M64 wins on GB300: its N256 PV consumes
        # Dv512 in two passes, whereas the narrow Swap-AB path needs four.
        keep = heads > 16
        d512_nvfp4 = kv_cache_format == "nvfp4" and rope_dim == 0
        min_split_tiles = 1 if d512_nvfp4 else 2
        tiles = capacity // 128
        split_limit = min(tiles // min_split_tiles, max(1, sm_count // rows))
        if not keep:
            # Every Swap-AB split needs a second tile for its steady-state loop:
            # fewer splits than tiles (H16 top-k 512 takes two, not four).
            split_limit = min(split_limit, tiles - 1)
        splits = 1 if persistent else 1 << (split_limit.bit_length() - 1)
        if (
            d512_nvfp4
            and keep
            and not persistent
            and capacity // 128 * rows <= sm_count
        ):
            splits = capacity // 128
        return SparseMlaProfile(
            family="keep" if keep else "swap",
            tile_size_q=64 if keep else 8 if heads <= 8 else 16,
            split_kv=splits,
            gather_issue_warps=8,
            reuse_kv=True,
            whole_kv_tile=True,
            single_kv_stream=not keep,
            uniform_offset_cache=keep,
            paired_correction=keep,
            scheduler="clc" if persistent else "nonpersistent",
        )
    if dtype == "fp8":
        profile = choose_fp8_profile(
            rows,
            heads,
            query_length,
            capacity,
            sm_count,
            rope_dim,
            kv_cache_format,
            compute_capability,
            packed_query,
        )
        if (
            compute_capability == (10, 0)
            and kv_cache_format == "native"
            and not rope_dim
            and heads == 128
            and query_length == 1
            and capacity == 1152
            and rows <= 8
            and not packed_query
            and profile.family == "keep"
        ):
            # Q1 lists of nine KV tiles, any output: divide each M64 CTA's sparse
            # gathers among eight issuer warps; the KV splits and Dv ownership
            # stay the same. Measured scope: SM100, capacity 1152, unpacked,
            # 1-8 rows (1.004-1.039x); other capacities were not measured.
            profile = replace(profile, gather_issue_warps=8)
        if kv_cache_format != "native" and profile.family == "2cta":
            # The third V stage was measured only for native E4M3 pools;
            # converted pools keep their loader stages.
            profile = replace(profile, kv_pipeline_stages=0)
        elif (
            rope_dim
            and profile.family == "2cta"
            and profile.scheduler == "static"
            and query_length <= 8
            and compute_capability == (10, 7)
        ):
            # D576 wave grids take the same third V stage on SM107 only:
            # VR200 top-k 2048, H128 1024 rows: 132.3 -> 129.4 us, H96:
            # 131.0 -> 128.4 us (1-2.3% from one wave of rows). GB300 gains
            # at most 1% on H128 and nothing on H96.
            profile = replace(profile, kv_pipeline_stages=5)
    else:
        profile = choose_bf16_profile(rows, heads, query_length, capacity, sm_count)
    # Converted KV keeps this schedule down to one row: the general small-grid
    # choice partitions V over head_dim CTAs that each repeat the K conversion
    # (GB300 H64 top-k 2048, B1 Sq4: 32.3 -> 13.1 us; Sq8: 18.0 -> 14.2 us).
    # This holds at DSv4 SWA128 + top-k 512/1024 capacities too (D512 NVFP4,
    # GB300 H64 32 rows: 58.8 -> 15.2 us, 64 rows: 71.2 -> 18.6 us; H128
    # 4 rows: 27.8 -> 13.3 us), one V owner per KV tile as in cake's NVFP4
    # small-grid plan.
    if (
        kv_cache_format != "native"
        and dtype == "fp8"
        and query_length <= 8
        and rows * 2 < sm_count
        and (
            (capacity >= 2048 and rows >= (1 if rope_dim == 64 else 16))
            or (kv_cache_format == "nvfp4" and rope_dim == 0 and capacity >= 512)
        )
    ):

        def wave_splits(work):
            """Largest power-of-two KV split that keeps ``work`` CTAs per split in one wave."""
            split_limit = min(capacity // 128, max(1, sm_count // work))
            return 1 << (split_limit.bit_length() - 1)

        if (
            heads == 64
            or (heads == 128 and kv_cache_format == "fp8" and rows * 4 < sm_count)
            # D512 NVFP4 H128: two whole-tile M64 heads repeat the conversion
            # twice instead of four V partitions (GB300 top-k 512, 4 rows:
            # 27.8 -> 13.3 us; 64 rows: 20.9 -> 17.5 us). Above 16 tiles per
            # split the repeated conversion dominates and the 2CTA split wins
            # (GB300 48 rows, top-k 2048 + 128: 44.2 -> 41.1 us; 64 rows, top-k
            # 4096: 65.7 -> 59.5 us).
            or (
                heads == 128
                and kv_cache_format == "nvfp4"
                and rope_dim == 0
                and capacity // 128 <= 16 * wave_splits(rows * 2)
            )
            # D576 NVFP4 H128 below 16 rows: two whole-tile M64 heads beat the
            # 2CTA split (GB300 top-k 2048, H96 B1 Sq8: 27.3 -> 16.8 us).
            or (heads == 128 and rope_dim == 64 and rows < 16)
        ):
            # Small packed grids still benefit from whole-record gathers and
            # retained WS tiles. At low row counts, two M64 head tiles also
            # beat group-2 mixed-pool startup despite repeating KV conversion.
            # Power-of-two splits fill most of a resident wave without adding
            # a short split for a source-boundary tile. Short D512 NVFP4 lists
            # take one tile per split when all tiles fit in the wave: four
            # splits of five tiles leave a two-tile CTA on the critical path
            # (GB300 top-k 512, H64 B1: 13.3 -> 11.8 us; H128 B1: 14.0 -> 12.3
            # us). Nine single-tile splits do not beat eight for top-k 1024
            # (H64 B1: 13.2 -> 14.4 us), so longer lists keep powers of two.
            work = rows * ceil(heads / 64)
            splits = wave_splits(work)
            if (
                kv_cache_format == "nvfp4"
                and rope_dim == 0
                and capacity // 128 <= 8
                and capacity // 128 * work <= sm_count
            ):
                splits = capacity // 128
            profile = SparseMlaProfile(
                family="keep",
                split_kv=splits,
                gather_issue_warps=8,
                reuse_kv=True,
                reuse_kv_stages=10,
                whole_kv_tile=True,
                uniform_offset_cache=True,
                paired_correction=True,
            )
        elif profile.family == "2cta":
            # Conversion makes longer per-cluster loops costly. Use the same
            # resident-wave split sizing below, with two SMs per cluster.
            # SM107 D576 retains three converted K/V tiles, so once the wave
            # fill would split only twice, one unsplit wave beats the split
            # plus its GMEM merge (Rubin, 208 SMs, H96 top-k 2048, 48 rows:
            # 27.1 -> 25.6 us; 32 rows keep three splits: 22.9 vs 25.3 us).
            unsplit = (
                compute_capability == (10, 7)
                and rope_dim == 64
                and rows * 3 > sm_count // 2
            )
            profile = replace(profile, split_kv=1 if unsplit else 0)
    profile = size_profile_buffers(
        profile,
        rows=rows,
        heads=heads,
        query_length=query_length,
        capacity=capacity,
        dtype=dtype,
        sm_count=sm_count,
    )
    if (
        rope_dim
        and dtype == "bf16"
        and profile.family == "2cta"
        and profile.kv_pipeline_stages
    ):
        # Each CTA's Q RoPE tail needs 64*rope_dim BF16 elements. A combined
        # K/V stage holds 64*128, so trade whole prefetch stages for that storage.
        profile = replace(
            profile,
            kv_pipeline_stages=max(
                4, profile.kv_pipeline_stages - ceil(rope_dim / 128)
            ),
        )
    if rope_dim and profile.reuse_kv:
        if dtype == "bf16" and profile.family == "keep":
            # A D576 M64 query plus a retained BK128 BF16 tile exceeds SMEM.
            # BK64 retains one five-slice K tile plus one prefetched slice;
            # its pipeline serializes PV before the next complete QK tile.
            profile = replace(profile, kv_tile_size=64, reuse_kv_stages=6)
        else:
            retained_tiles = 2 if dtype == "fp8" else 1
            profile = replace(
                profile,
                reuse_kv_stages=max(profile.reuse_kv_stages, retained_tiles * 5),
            )
    tile = profile.tile_size_q or {"swap": 16, "keep": 64, "2cta": 128}[profile.family]
    work = rows * ceil(heads / tile)
    splits = profile.split_kv
    if splits == 0:
        # Fill a resident wave using instruction-aligned KV partitions.
        # More splits shorten each CTA's work but increase partial-O/LSE merge
        # traffic. Two-CTA work targets half as many cluster tasks as SMs.
        step = 128 if tile >= 64 else 256
        steps = max(1, ceil(capacity / step))
        target = sm_count // 2 if profile.family == "2cta" else sm_count
        partitions = min(steps, max(1, target // work), 128)
        splits = ceil(steps / ceil(steps / partitions))
    v_ctas = profile.head_dim_ctas
    if v_ctas == 0:
        # V partitioning exposes more tasks but repeats QK/softmax across them.
        # Prefer it only while the query/KV grid still lacks enough work.
        remaining = work * splits
        v_ctas = (
            1
            if profile.family == "2cta" or remaining * 2 > sm_count
            else 4
            if remaining * 4 <= sm_count
            else 2
        )
    # This policy retains K through PV only with one V owner. configure_sparse_mla
    # also accepts non-WS Keep-AB V owners reading their own slices of a retained
    # K tile (the DS4.1 decode uses that), but no generic shape has been measured
    # with it; Swap-AB and the WS NVFP4 retained schedule need one owner.
    reuse = profile.reuse_kv and v_ctas == 1
    if profile.family == "2cta" and kv_cache_format != "native":
        # Convert each CTA's64 K rows once, then exchange the peer's V
        # features through DSMEM. Buffering depends on the QK width.
        profile = replace(profile, balanced_registers=True)
    return replace(
        profile,
        tile_size_q=tile,
        split_kv=splits,
        head_dim_ctas=v_ctas,
        reuse_kv=reuse,
        reuse_kv_stages=profile.reuse_kv_stages if reuse else 0,
    )


def select_sparse_mla_d576_split(
    num_ctas: int, sparse_mla_top_k: int, sm_count: int
) -> tuple[int, int]:
    """Return ``(split_kv, head_dim_split)`` for an E4M3 launch of ``num_ctas`` CTAs.

    trtllm-gen's MLA generation rule: split the top-k list so every CTA keeps
    at least two 128-key tiles within one wave (a top-k of one tile pair:
    one tile, if the V split then applies), then, while fewer than half the
    SMs have work, split the 512 V columns over 4 (or 2) CTAs.  Each V
    slice repeats the QK / softmax of its tiles, but a one- or two-tile CTA is
    bound by its fixed latency (Q load, first gather, the single QK-softmax-PV
    chain, the partial-O store), which the slice cuts.  B200, K=2048: B1 is
    8 x 4 = 32 CTAs instead of 16 x 1.
    """
    if num_ctas >= D576_SPLIT_KV_MIN_CTAS:
        return 1, 1
    pairs = -(-sparse_mla_top_k // 256)
    limit = min(pairs, sm_count // num_ctas)
    split = next((s for s in D576_SPLIT_KV_CHOICES if s <= limit), 1)
    if split == 1 and sparse_mla_top_k > 128 and num_ctas * 4 <= sm_count:
        # A single tile pair (top-k <= 256): one tile per CTA, so the V split
        # below can apply.  B200, top-k 256: B1 9.77 -> 7.52 us (trtllm-gen
        # 8.13), B32 9.78 -> 9.35; without the V split (B64) one-tile CTAs
        # are slower (10.6 -> 12.0), hence the quarter-wave bound.
        split = 2
    if split == 1:
        return 1, 1
    return split, d576_v_split(num_ctas * split, sm_count)


def select_sparse_mla_profile(
    *,
    rows,
    heads,
    query_length,
    capacity,
    dtype,
    sm_count,
    rope_dim=0,
    kv_cache_format="native",
    compute_capability=None,
    packed_query=False,
):
    """Resolve one complete schedule from the validated public plan bounds.

    ``heads`` is first mapped by :func:`sparse_policy_heads`. A mapped
    schedule with cluster reduction is replaced by the raw-count schedule when
    ``heads`` is not a multiple of 16: the cluster finisher needs whole M16
    head tiles, a kernel constraint rather than a measured crossover.
    ``compute_capability`` is the device's ``(major, minor)``; it enables
    architecture-specific choices (SM107 NVFP4 D576 unsplit waves, the
    D576 native FP8 third V stage, the SM100/SM103 short-list H128 2CTA
    crossover and the SM100 eight-issuer M64 gathers at capacity 1152), and
    ``None`` keeps the architecture-independent schedule. ``packed_query``
    plans keep the general schedule: no H128 short- or mid-list pick,
    eight-issuer gathers or SM103 K3V2. Output-dependent
    choices (Dv panels, register stores, K/V stages) follow in
    :func:`tune_native_fp8_2cta_schedule`.
    """
    kwargs = dict(
        rows=rows,
        query_length=query_length,
        capacity=capacity,
        dtype=dtype,
        sm_count=sm_count,
        rope_dim=rope_dim,
        kv_cache_format=kv_cache_format,
        compute_capability=compute_capability,
        packed_query=packed_query,
    )
    policy_heads = sparse_policy_heads(heads, dtype=dtype, rope_dim=rope_dim)
    profile = resolve_sparse_mla_profile(heads=policy_heads, **kwargs)
    if policy_heads != heads and profile.reduction == "cluster" and heads % 16:
        profile = resolve_sparse_mla_profile(heads=heads, **kwargs)
    return profile


def size_profile_buffers(
    profile, *, rows, heads, query_length, capacity, dtype, sm_count
):
    """Set register-budget and KV/page stage counts for a chosen schedule."""
    # These are coupled measured budgets, not independent universal wins:
    # issuer/cache registers compete with softmax/correction, and extra KV
    # stages compete with Q, P, metadata and scheduler SMEM.
    if (
        dtype == "fp8"
        and heads == 128
        and (capacity >= 2048)
        and (query_length <= 8)
        and (rows >= 4 * sm_count)
    ):
        profile = replace(profile, balanced_registers=True)
    if (
        dtype == "bf16"
        and profile.family == "keep"
        and (profile.reuse_kv_stages == 5)
        and (heads in (32, 64))
    ):
        # Both prefill and decode wide-BF16 reuse schedules share this budget.
        profile = replace(
            profile,
            gather_issue_warps=8,
            uniform_offset_cache=True,
            defer_max_update=True,
        )
        if query_length <= 8 and rows >= 2 * sm_count:
            profile = replace(profile, scheduler="clc")
        if (
            heads == 32
            and query_length <= 8
            and (rows >= 4 * sm_count)
            and (capacity >= 1024)
        ):
            # BK64 halves each BF16 stage to 16 KiB: ten stages retain two
            # four-slice K tiles plus two slices ahead. This restores QK/PV
            # overlap, at the cost of twice as many token-tile iterations.
            profile = replace(
                profile, kv_tile_size=64, reuse_kv_stages=10, page_pipeline_stages=2
            )
    if (
        dtype == "bf16"
        and profile.family == "keep"
        and (heads == 64)
        and (rows >= sm_count)
        and (capacity >= 512)
        and (profile.split_kv == 1)
    ):
        # The qualified H64 BK64 schedule serves both prefill and decode.
        # Two metadata stages let preparation advance while issuers reuse
        # current coordinates. The bounded maximum update is BF16-only.
        profile = replace(
            profile,
            kv_tile_size=64,
            reuse_kv=True,
            reuse_kv_stages=10,
            page_pipeline_stages=2,
            gather_issue_warps=8,
            uniform_offset_cache=True,
            scheduler="clc",
            defer_max_update=True,
        )
    return profile


def sparse_policy_heads(heads, *, dtype, rope_dim):
    """Return the head count whose measured schedule serves ``heads``.

    The crossovers are measured for H8/16/32/64/128. For D576 FP8-MMA plans,
    other counts (e.g. 12/24/48/96) use the next qualified count's schedule:
    its Q tile already pads that count and the kernel masks the extra rows.
    Matching them on their raw count instead falls through to a default M16
    Swap-AB grid that repeats every KV tile once per 16-head tile (three times
    for H48, six for H96).
    BF16 and D512 plans keep their raw count until measured the same way.
    """
    if dtype != "fp8" or rope_dim != 64:
        return heads
    return next((h for h in QUALIFIED_POLICY_HEADS if heads <= h), heads)
