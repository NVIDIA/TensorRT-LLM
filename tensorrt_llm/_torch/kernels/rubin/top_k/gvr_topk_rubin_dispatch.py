# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shape-based FP32, FP16 and BF16 GVR tuning for Rubin, K=512/1024/2048.

Reuse shared Blackwell GVR kernels; host options preserve the actual device target.
"""

import math
from collections.abc import Callable
from typing import NamedTuple

from tensorrt_llm._torch.kernels.blackwell.top_k import gvr_topk_decode_self_sampling_host as gvr
from tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host import (
    PCW_API_ROW_ELEMENTS,
    PCW_DEFAULT_ROW_ELEMENTS,
)

from .gvr_topk_locality_policy import is_rubin_sm


def use_persistent_rows(rows: int, n: int, k: int, sms: int, dtype: str) -> bool:
    """Overlap streaming long rows with selection in a persistent CTA."""
    if k not in (512, 1024, 2048) or rows < 1 or sms < 1:
        return False
    rows_per_cta = (rows + sms - 1) // sms
    grid = (rows + rows_per_cta - 1) // rows_per_cta
    if dtype == "f32" and k == 2048 and n >= 65536:
        # With only one or two rows per CTA, prefetch cannot offset an underfilled grid.
        return 5 * grid >= (3 if rows_per_cta >= 3 else 4) * sms
    if 5 * grid < 4 * sms:
        return False
    if dtype == "f32":
        return rows_per_cta >= 5 and 32768 <= n < 196608
    return (rows_per_cta >= 3 and n >= 131072) or (
        rows_per_cta >= 5 and (k <= 1024 or dtype == "f16") and n >= 65536
    )


def bf16_radix_cluster(
    rows: int, n: int, k: int, sms: int, device: int, family: str | None = None
) -> tuple[int, int, int, bool] | None:
    """Keep BF16 rows in registers while all their cluster ranks fit in one wave."""
    block = 512
    clusters = (16, 8, 4) if n > 65536 + block else (8, 4, 3)
    for cluster in clusters:
        minimum = 24576 if cluster == 4 or (k == 2048 and cluster != 3) else 16384
        vectors = (
            4
            if (cluster == 16 and k == 512) or (cluster == 4 and k == 2048 and family != "main")
            else 8
        )
        if rows * cluster > sms or not minimum <= n <= 4 * block * cluster * vectors + block:
            continue
        if cluster == 3:
            # Use three ranks when four ranks would require another wave.
            if rubin_cluster_fits(device, 4, rows, sms):
                continue
            # A register row that fits one CTA already has a two-part output path.
            if family == "reg" and 4 * rows > sms and n <= 4 * block * vectors + block:
                continue
        if rubin_cluster_fits(device, cluster, rows, sms):
            vpt = (n - block + 4 * block * cluster - 1) // (4 * block * cluster)
            if cluster == 8 and k == 4 * block and vpt > 4 and 2 * rows * cluster <= sms:
                # The full-width cluster did not fit this device. Eight ranks leave at
                # least half the SMs idle while each thread scans a long register tile.
                return None
            return block, vpt, cluster, False
    return None


def cluster_capacity(device: int, cluster: int) -> int:
    """Query the shared occupancy cache for this device."""
    return gvr.cluster_capacity(device, cluster)


def rubin_cluster_fits(device: int | None, cluster: int, rows: int, sms: int) -> bool:
    """Bound a wave by both the planning budget and the available GPC clusters."""
    return rows * cluster <= sms and (device is None or rows <= cluster_capacity(device, cluster))


class _LowpTuning(NamedTuple):
    reference_rows: int
    widen_crc: bool
    three_rank_fp16: bool
    cr2: bool
    pcw_aligned: bool
    unsplit_aim: int | None
    stream_wave: int | None
    stage_survivors: bool
    stream_evict_first: bool

    def crc_geometry(self, block: int, vpt: int, cluster: int) -> tuple[int, int]:
        if self.widen_crc and block == 512 and cluster == 16:
            return 1024, vpt // 2
        return block, vpt


def select_lowp_tuning(
    rows: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int,
    sm_version: int,
    *,
    device_index: int | None = None,
) -> _LowpTuning | None:
    """Select native low-precision host options without changing the device target."""
    if not is_rubin_sm(sm_version) or k not in (512, 1024, 2048):
        return None
    medium_batch = 3 * num_sms <= 4 * rows <= 8 * num_sms
    physical_wave = medium_batch and n >= 65536
    stage = physical_wave and n >= max(131072, 72 * k)
    aim = None
    if physical_wave and k == 512 and n >= 131072:
        aim = min(4 * k, max(2 * k, (n + 64) // 128))
    elif k == 1024:
        if physical_wave and rows <= num_sms and n >= 131072:
            aim = 2 * k
        elif rows > num_sms and n >= 65536:
            aim = 4 * k
    return _LowpTuning(
        reference_rows=reference_batch_size(rows, num_sms),
        widen_crc=rows * 32 <= num_sms,
        three_rank_fp16=(
            32768 <= n <= 65536 + 512
            and not rubin_cluster_fits(device_index, 4, rows, num_sms)
            and rubin_cluster_fits(device_index, 3, rows, num_sms)
        ),
        cr2=k != 2048 or rows > num_sms,
        stream_wave=num_sms if medium_batch and n >= 16384 else None,
        stage_survivors=stage,
        stream_evict_first=stage
        or (2 * rows >= num_sms and 4 * rows < 3 * num_sms and n >= 196608),
        # Extra sampling headroom avoids retries on long unsplit rows.
        unsplit_aim=aim,
        # Longer rows can use PCW at the public API's 16-byte alignment.
        pcw_aligned=npad % PCW_DEFAULT_ROW_ELEMENTS == 0
        or (n > 2048 and npad % PCW_API_ROW_ELEMENTS == 0),
    )


class _Tuning(NamedTuple):
    family: str
    block: int = 0
    min_blocks: int = 1
    unroll: int = 1
    cluster: int = 1
    parts: int = 1
    bins: int = 1024
    options: tuple[tuple[str, int | bool], ...] = ()
    expected_family: str = ""


# Unit for the row and split fractions in _REGIONS. Device capacity comes from the caller.
_REFERENCE_SMS = 208


def reference_batch_size(rows: int, sms: int) -> int:
    """Batch on the tuning device with the same fraction of a physical wave."""
    return (rows * _REFERENCE_SMS + sms - 1) // sms


_MAIN_1024_AIM4 = _Tuning(family="main", block=1024, unroll=4, options=(("aim_num", 4),))
# Inclusive (K, N minimum, N maximum, reference rows minimum/maximum, tuning).
_REGIONS: tuple[tuple[int, int, int, int, int, _Tuning], ...] = (
    (512, 513, 2047, 3, 4, _Tuning(family="reg", block=256, min_blocks=3, bins=1024)),
    (512, 2048, 4095, 3, 4, _Tuning(family="reg", block=512, min_blocks=2, bins=1024)),
    (512, 4096, 65535, 3, 256, _Tuning(family="blackwell_options")),
    (512, 65536, 260095, 3, 16, _Tuning(family="reg_clus", cluster=8)),
    (
        512,
        260096,
        262143,
        3,
        16,
        _Tuning(
            family="main", block=1024, min_blocks=1, unroll=4, parts=16, options=(("amin_num", 4),)
        ),
    ),
    (
        512,
        65536,
        262143,
        65,
        128,
        _Tuning(
            family="main",
            block=1024,
            min_blocks=1,
            unroll=4,
            parts=1,
            options=(("warp_rank", True),),
        ),
    ),
    (
        512,
        65536,
        262143,
        129,
        256,
        _Tuning(
            family="main", block=512, min_blocks=2, unroll=4, parts=1, options=(("aim_num", 4),)
        ),
    ),
    (512, 513, 2047, 257, 1024, _Tuning(family="default", options=(("bins", 512),))),
    (
        512,
        2048,
        8191,
        257,
        1024,
        _Tuning(family="reg", block=256, min_blocks=4, bins=1024, options=(("warp_rank", True),)),
    ),
    (
        512,
        8192,
        131071,
        257,
        512,
        _Tuning(family="main", block=256, min_blocks=4, unroll=8, parts=1),
    ),
    (512, 8192, 32767, 513, 1024, _Tuning(family="blackwell_options")),
    (
        512,
        32768,
        131071,
        513,
        1024,
        _Tuning(
            family="main", block=512, min_blocks=2, unroll=4, parts=1, options=(("aim_num", 4),)
        ),
    ),
    (512, 131072, 262143, 257, 512, _Tuning(family="default", options=(("aim_num", 8),))),
    (
        512,
        131072,
        262143,
        513,
        1024,
        _Tuning(
            family="main", block=1024, min_blocks=1, unroll=4, parts=1, options=(("aim_num", 8),)
        ),
    ),
    (1024, 1025, 2047, 1, 4, _Tuning(family="blackwell_options", options=(("bins", 512),))),
    (1024, 1025, 2047, 5, 1024, _Tuning(family="blackwell_options", options=(("bins", 256),))),
    (1024, 2048, 16383, 1, 128, _Tuning(family="blackwell_options", options=(("QC", 80),))),
    (
        1024,
        2048,
        4095,
        129,
        256,
        _Tuning(family="blackwell_options", options=(("bracket_sample_lanes", 8),)),
    ),
    (
        1024,
        4096,
        8191,
        129,
        256,
        _Tuning(family="reg", block=512, min_blocks=2, bins=1024, options=(("static_npad", True),)),
    ),
    (
        1024,
        2048,
        8191,
        257,
        1024,
        _Tuning(family="reg", block=256, min_blocks=4, bins=1024, options=(("warp_rank", True),)),
    ),
    (
        1024,
        8192,
        16383,
        129,
        512,
        _Tuning(family="blackwell_options", options=(("stage_output", False),)),
    ),
    (
        1024,
        8192,
        4 * 512 * 6 + 3,  # Six float4 loads per thread plus the scalar tail.
        513,
        1024,
        _Tuning(
            "reg", block=512, min_blocks=2, options=(("warp_rank", True), ("static_npad", True))
        ),
    ),
    (
        1024,
        16384,
        32767,
        1,
        128,
        _Tuning(family="blackwell_options", options=(("stage_output", True),)),
    ),
    (1024, 32768, 260095, 1, 16, _Tuning(family="reg_clus", cluster=8)),
    (
        1024,
        260096,
        262143,
        1,
        16,
        _Tuning(
            family="main",
            block=1024,
            min_blocks=1,
            unroll=2,
            parts=52,
            options=(("warp_rank", True),),
        ),
    ),
    (1024, 32768, 65535, 65, 128, _MAIN_1024_AIM4._replace(expected_family="main")),
    (1024, 65536, 262143, 65, 128, _MAIN_1024_AIM4),
    (
        1024,
        16384,
        262143,
        129,
        256,
        _Tuning(family="main", block=512, min_blocks=2, unroll=4, parts=1),
    ),
    (1024, 65536, 260095, 257, 512, _Tuning(family="default", options=(("sfac", 48),))),
    (
        1024,
        65536,
        131071,
        513,
        1024,
        _Tuning(family="main", block=512, min_blocks=2, unroll=4, parts=1, options=(("sfac", 48),)),
    ),
    (
        1024,
        131072,
        260095,
        513,
        1024,
        _Tuning(
            family="main", block=1024, min_blocks=1, unroll=4, parts=1, options=(("sfac", 48),)
        ),
    ),
    (
        1024,
        260096,
        262143,
        257,
        1024,
        _Tuning(
            family="main", block=1024, min_blocks=1, unroll=4, parts=1, options=(("aim_num", 8),)
        ),
    ),
    (
        2048,
        4096,
        16383,
        1,
        1024,
        _Tuning(family="blackwell_options", options=(("warp_rank", True),)),
    ),
    (2048, 16384, 163839, 1, 1, _Tuning(family="blackwell_options")),
    (
        2048,
        16384,
        24575,
        2,
        128,
        _Tuning(
            family="reg", block=1024, min_blocks=1, bins=1024, options=(("static_npad", True),)
        ),
    ),
    (
        2048,
        24576,
        32767,
        33,
        128,
        _Tuning(
            family="reg", block=1024, min_blocks=1, bins=1024, options=(("static_npad", True),)
        ),
    ),
    (2048, 32768, 131071, 2, 16, _Tuning(family="reg_clus", cluster=8)),
    (
        2048,
        131072,
        161791,
        2,
        16,
        _Tuning(family="main", block=1024, min_blocks=1, unroll=2, parts=_REFERENCE_SMS),
    ),
    (2048, 32768, 161791, 17, 32, _Tuning(family="blackwell_options")),
    (
        2048,
        161792,
        163839,
        2,
        32,
        _Tuning(
            family="main", block=1024, min_blocks=1, unroll=2, parts=40, options=(("amin_num", 2),)
        ),
    ),
    (
        2048,
        32768,
        65535,
        33,
        128,
        _Tuning(
            family="main", block=512, min_blocks=1, unroll=8, parts=1, options=(("aim_num", 3),)
        ),
    ),
    (
        2048,
        65536,
        131071,
        33,
        _REFERENCE_SMS,
        _MAIN_1024_AIM4,
    ),
    (
        2048,
        131072,
        163839,
        33,
        128,
        _Tuning(
            family="main", block=1024, min_blocks=1, unroll=4, parts=1, options=(("aim_num", 3),)
        ),
    ),
    (2048, 16384, 65535, 129, 512, _Tuning(family="blackwell_options")),
    # One 1024-thread CTA uses the SM thread budget. Two 512-thread CTAs can share it.
    (
        2048,
        131072,
        163839,
        129,
        _REFERENCE_SMS,
        _MAIN_1024_AIM4,
    ),
    (
        2048,
        65536,
        131071,
        _REFERENCE_SMS + 1,
        2 * _REFERENCE_SMS,
        _Tuning(
            family="main", block=512, min_blocks=2, unroll=4, parts=1, options=(("aim_num", 4),)
        ),
    ),
    (
        2048,
        131072,
        163839,
        _REFERENCE_SMS + 1,
        2 * _REFERENCE_SMS,
        _Tuning(
            family="main",
            block=512,
            min_blocks=2,
            unroll=4,
            parts=1,
            options=(("aim_num", 3), ("l2ef", True)),
        ),
    ),
    (2048, 65536, 163839, 2 * _REFERENCE_SMS + 1, 512, _Tuning(family="blackwell_options")),
    (
        2048,
        16384,
        163839,
        513,
        1024,
        _Tuning(family="main", block=512, min_blocks=2, unroll=4, parts=1),
    ),
)


def select_tuning(
    rows: int, n: int, k: int, num_sms: int, sm_version: int, *, device_index: int | None = None
) -> _Tuning | None:
    """Select continuous resource-normalized regions independently of allocation."""
    if not is_rubin_sm(sm_version) or n <= k or rows < 1 or num_sms < 1:
        return None
    # Eight ranks cover up to 32K float4 loads. A two-slot K=2048 hint benefits
    # from the wider cluster once the row occupies more than 16K float4s.
    min_vectors = 16384 if k == 2048 else 32768
    if (
        k in (1024, 2048)
        and min_vectors < (n >> 2) <= 65536
        and 16 * rows <= num_sms
        and device_index is not None
        and rubin_cluster_fits(device_index, 16, rows, num_sms)
    ):
        return _Tuning("reg_clus", cluster=16)
    if (
        k in (512, 1024)
        and 131072 <= n <= 262144
        and num_sms < 3 * rows
        and rubin_cluster_fits(device_index, 2, rows, num_sms)
    ):
        # Two ranks per row fit in one wave, while a larger cluster would need a second.
        return _Tuning("clus", unroll=8, cluster=2)
    if k == 1024 and 65536 <= n <= 262144 and 3 * num_sms <= 4 * rows <= 8 * num_sms:
        # Keep sampled lines resident while streaming the row. Two CTAs per SM
        # cover the second wave without splitting a row across blocks.
        block = 1024 if rows <= num_sms else 512
        return _Tuning(
            "main",
            block=block,
            min_blocks=1024 // block,
            unroll=4,
            options=(("aim_num", 4), ("l2ef", True)),
        )
    reference_rows = reference_batch_size(rows, num_sms)
    tuning = next(
        (
            t
            for kk, lo, hi, blo, bhi, t in _REGIONS
            if kk == k and lo <= n <= hi and blo <= reference_rows <= bhi
        ),
        None,
    )
    if tuning is None:
        return None
    if tuning.family == "reg":
        vpt = max(1, ((n >> 2) + tuning.block - 1) // tuning.block)
        if vpt > 8 or k > 4 * tuning.block:
            return None
    if tuning.cluster > 1 and not rubin_cluster_fits(device_index, tuning.cluster, rows, num_sms):
        return None
    if tuning.family == "reg_clus" and (n >> 2) > 4 * 1024 * tuning.cluster:
        return None
    if tuning.family in ("main", "clus") and n <= 4096:
        return None
    if tuning.family == "clus" and k > 1024:
        return None
    if tuning.family == "main" and tuning.parts > 1 and rows > 160:
        return None
    return tuning


def fit_streaming_wave(
    plan: dict, rows: int, n: int, sms: int, *, device_index: int | None = None
) -> _Tuning | None:
    """Use the widest single-CTA row that still runs the batch in one wave."""
    if plan["kernel"] != "main" or plan["rt"].get("R", 1) != 1 or n < 8192:
        return None
    if (
        4096 < (n >> 2) <= 8192
        and sms < 4 * rows
        and rubin_cluster_fits(device_index, 2, rows, sms)
    ):
        return _Tuning("reg_clus", cluster=2)
    block = 1024 if rows <= sms else 512 if rows <= 2 * sms else 256
    if block > plan["block"]:
        return _Tuning("main", block=block, min_blocks=1024 // block, unroll=4)
    return None


def make_plan(
    tuning: _Tuning,
    rows: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int,
    baseline_route: Callable,
    streaming_route: Callable,
    dynamic_route: Callable,
    *,
    device_index: int | None = None,
) -> dict:
    """Build one existing GVR plan and capture-stable option overrides."""
    family = tuning.family
    if family in ("default", "blackwell_options"):
        plan = baseline_route(
            rows,
            n,
            npad,
            k,
            num_sms,
            107,
            device_index=device_index,
            use_tuned_register_routes=family == "blackwell_options",
        )
        if (tuning.expected_family and plan["kernel"] != tuning.expected_family) or (
            family == "blackwell_options"
            and plan["cluster"] > 1
            and not rubin_cluster_fits(device_index, plan["cluster"], rows, num_sms)
        ):
            return baseline_route(rows, n, npad, k, num_sms, 107, device_index=device_index)
    elif family == "reg":
        block = tuning.block
        vpt = max(1, ((n >> 2) + block - 1) // block)
        degenerate = n <= 4 * k + 64
        cmp_ = n if degenerate else min(n, 2560)
        kpt = 1 if degenerate or k <= block else 2 if k <= 2 * block else 4
        plan = dict(
            kernel="reg",
            tpl=(
                block,
                vpt,
                tuning.min_blocks,
                kpt,
                not (n < 2 * k and rows > num_sms),
                degenerate,
                False,
                tuning.bins,
            ),
            rt=dict(n=n, npad=npad, k=k, CMP=cmp_, IMGOFF=tuning.bins, QC=160),
            grid=(rows, 1),
            cluster=1,
            block=block,
            smem=4 * (tuning.bins + 2 * cmp_),
            ws=False,
        )
    elif family == "reg_clus":
        need = max(1, math.ceil((n >> 2) / (1024 * tuning.cluster)))
        vpt = next(v for v in (1, 2, 4) if v >= need)
        plan = dict(
            kernel="reg_clus",
            tpl=(1024, vpt, tuning.cluster, k),
            rt=dict(n=n, npad=npad, k=k),
            grid=(tuning.cluster, rows),
            cluster=tuning.cluster,
            block=1024,
            smem=(3 * 1024 + 2 * 4096) * 4,
            ws=False,
        )
    elif family == "clus":
        plan = dict(
            kernel="clus",
            tpl=(1024, tuning.unroll, 1, 256, tuning.cluster),
            rt=dict(n=n, npad=npad, k=k, SCAP=8192, CMP=2048),
            grid=(tuning.cluster, rows),
            cluster=tuning.cluster,
            block=1024,
            smem=256 * 8 + (8192 + 4) * 8 + 2048 * 8,
            ws=False,
        )
    else:
        assert family == "main"
        if tuning.expected_family:
            native = baseline_route(rows, n, npad, k, num_sms, 107, device_index=device_index)
            if native["kernel"] != tuning.expected_family:
                return native
        plan = streaming_route(
            rows,
            n,
            npad,
            k,
            force_main=True,
            num_sms=num_sms,
            sm_version=107,
            device_index=device_index,
        )
        block = tuning.block
        parts = tuning.parts
        # Bound split geometry by the supplied planning budget (full device for local_preserve).
        if parts > 1:
            target_parts = (parts * num_sms + _REFERENCE_SMS - 1) // _REFERENCE_SMS
            parts = max(1, min(target_parts, num_sms // rows, math.ceil(n / 4096)))
        kpt = 1 if k <= block else 2 if k <= 2 * block else 4 if k <= 4 * block else 8
        scap = (16384 if parts == 1 else 8192) if block == 1024 else 8192 if k >= 2048 else 4096
        cmp_ = (4096 if k >= 2048 else 2048) if block == 1024 else 1024
        plan.update(
            tpl=(block, tuning.unroll, tuning.min_blocks, 256, kpt, parts > 1, False),
            block=block,
            grid=(parts, rows),
            smem=(scap + 4) * (8 if parts > 1 or block >= 512 else 4) + (cmp_ + 1) * 8,
        )
        plan["rt"].update(R=parts, SCAP_=scap, CMP_=cmp_)
    for name, value in tuning.options:
        register_options = {
            "stage_output",
            "static_npad",
            "rematerialize_bins",
            "dense_bracket",
            "bracket_sample_lanes",
            "QC",
            "bins",
        }
        streaming_options = {"staged_k", "l2ef", "aim_num", "sfac", "amin_num", "sd_en", "tsh_en"}
        if (
            (name in register_options and plan["kernel"] not in ("reg", "regimg"))
            or (name in streaming_options and plan["kernel"] != "main")
            or (name in ("scap", "cmp_") and plan["kernel"] != "clus")
            or (name == "warp_rank" and plan["kernel"] not in ("reg", "regimg", "main"))
        ):
            return baseline_route(rows, n, npad, k, num_sms, 107, device_index=device_index)
        if name == "bins" and (value < plan["block"] or value % plan["block"]):
            return baseline_route(rows, n, npad, k, num_sms, 107, device_index=device_index)
        if name == "staged_k" and value and plan["rt"].get("R") != 1:
            return baseline_route(rows, n, npad, k, num_sms, 107, device_index=device_index)
    compile_options = {}
    runtime_options = {}
    for name, value in tuning.options:
        if name == "QC":
            plan["rt"]["QC"] = value
        elif name == "bins":
            tpl = list(plan["tpl"])
            plan["smem"] += 4 * (value - tpl[7])
            tpl[7] = value
            plan["tpl"] = tuple(tpl)
            plan["rt"]["IMGOFF"] = value
        elif name in ("scap", "cmp_"):
            plan["rt"]["SCAP" if name == "scap" else "CMP"] = value
        elif name in ("aim_num", "sfac", "amin_num", "sd_en", "tsh_en"):
            runtime_options[name] = value
        elif name == "static_npad":
            compile_options[name] = npad if value else None
        else:
            compile_options[name] = value
    if plan["kernel"] in ("main", "clus"):
        if plan["kernel"] == "clus":
            plan["smem"] = 256 * 8 + (plan["rt"]["SCAP"] + 4) * 8 + plan["rt"]["CMP"] * 8
        dynamic, _ = dynamic_route(plan, n, num_sms)
        plan["rt"].update(dynamic)
    plan.update(
        _rubin_tuning=True,
        _rubin_options=compile_options,
        _rubin_runtime=runtime_options,
        _rubin_blackwell_options=family == "blackwell_options",
    )
    return plan
