# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Self-sampling GVR top-K decode — host side (dispatch, workspace, entry).

Companion to ``gvr_topk_decode_self_sampling.py`` (the device module).
Three sections:

1. dispatch — the CUDA host dispatch as a pure function
   ``route(b, n, npad, k, num_sms=148, sm_version=100)``;
2. workspace — one zero-initialised per-device slab (20,973,568 B) via the
   torch caching allocator, with keep-alive + double-checked locking;
3. operator entry — ``run(logits, pre_idx, n_valid, indices)`` /
   ``run_ws(..., workspace)`` DPS forms with input hardening and a
   bind-once launch cache keyed on shape plus a packed device route profile.

OPERATOR CONTRACT (batch-uniform entries): ``n_valid`` is one host python
int for the whole batch — every row shares the same valid prefix, in
COMPRESSED index space (the caller applies any ``compressRatio`` division).
``pre_idx`` is consumed as-is — raw prev-step top-K indices, uniformly for
DSv3.2 / DSv4 Flash / Pro. The +1 temporal shift ``heuristicTopKDecode.cu``
applies for cr==1 is deliberately dropped: hints only steer the sampling
ladder (exactness never depends on them), and raw prev-step hints overlap
the current top-K at least as well as +1-shifted ones on real decode data,
so one offset-free hint convention serves all three models. The production
per-row contract (per-request ``kv_lens`` read on-device, per-row MTP
offsets — sync-free and CUDA-graph-replay safe with growing KV) is
implemented by ``run_varlen``, which is the entry the opt-in DSA dispatch
seam calls. The batch-uniform ``run``/``run_ws`` entries keep the simpler
contract (one host-side ``n_valid`` for the whole batch), are exercised for
unit tests and benchmarking only, and must not be substituted for
``run_varlen`` under continuous batching, MTP (``next_n > 1``), or
CUDA-graph capture.
"""

import math
import operator
import struct
import threading
from collections.abc import Sequence

import torch

_dev_mod = None


def _device():
    """Lazy import of the merged device module (first routed shape compiles;
    a broken/absent device module only fails when actually reached)."""
    global _dev_mod
    if _dev_mod is None:
        try:
            from . import gvr_topk_decode_self_sampling as _m  # in-tree
        except ImportError:  # standalone dir
            import gvr_topk_decode_self_sampling as _m
        _dev_mod = _m
    return _dev_mod


TALL_WS_CONSUMER_THREADS = 512
_tallws_mod = None


def _tallws():
    """Lazy import of the tall-batch engine module (reached only by the batches it serves)."""
    global _tallws_mod
    if _tallws_mod is None:
        from . import gvr_topk_decode_tall_ws as _m

        _tallws_mod = _m
    return _tallws_mod


_DET_SORTING = (None, "ascending")


def _check_det_args(deterministic, sorting) -> bool:
    if sorting not in _DET_SORTING:
        raise ValueError(f"sorting must be one of {_DET_SORTING}, got {sorting!r}")
    if sorting is not None and not deterministic:
        raise ValueError("sorting requires deterministic=True")
    return bool(deterministic)


def _sort_rows(indices: torch.Tensor) -> None:
    """Ascending in-place row sort; the -1 pads of short rows stay at the tail."""
    pad = indices < 0
    tmp = indices.masked_fill(pad, torch.iinfo(_I32).max).sort(dim=1).values
    indices.copy_(tmp.masked_fill_(tmp == torch.iinfo(_I32).max, -1))


# ===========================================================================
# ==== dispatch =============================================================
# ===========================================================================
"""Pure-Python mirror of the GVR CUDA host dispatch (gvr_topk_launch).

route(b, n, npad, k, num_sms, sm_version) supports host-only planning. Passing a device index also
checks hardware occupancy and memory bandwidth. Offline Hopper plans estimate occupancy from the
SM budget and portable cluster ranks.  It returns the kernel family, its compile-time
template tuple, the runtime scalar pack `rt`, grid/cluster/block geometry,
smem size, and whether the family needs the workspace.

rt carries the FULL runtime scalar list each kernel receives, in signature
order, always starting with (n, npad, k).

Dead ABI-parity args: gvr_main's `int SCAP_, int CMP_` params are NEVER read
by the kernel body -- it recomputes them as constexprs that mirror the host
formulas bit-identically.  They are kept in rt purely for ABI parity.
gvr_clus's SCAP/CMP are LIVE runtime args.  `aim` and `SFAC` are host-side
intermediates only (never cross the ABI), so they do not appear in rt.

C-semantics notes encoded here:
  * every `/` on ints is C truncating division -> Python `//` (all operands
    are non-negative on every reachable path);
  * `sel = (long long)SFAC * n / aim` and the TGT/TGT2 products are 64-bit in C;
    Python ints are exact, so `//` reproduces them;
  * `int r = (int)(0.5 + sqrt((double)(6LL*n)))` truncates toward zero after
    the +0.5 -> `int(0.5 + math.sqrt(float(6*n)))`;
  * `IMGW = (n + 3) & ~3` four-element float4 round-up;
  * the reg-block CMP (possibly widened to n by DEGE) is scoped to the
    register-resident block; the streaming path re-derives its own CMP.
"""


# ---- dispatch constants (must match the device kernels) ---------------------
NB = 1024  # register-path histogram bins
QUADC = 96  # crossing-bin O(mc^2) rank gate for streaming paths
SNB = 256  # streaming-path bin count
CMPC = 4096  # crossing-bin slots per CTA, clustered register path
BLKC = 1024  # CTA size of the clustered register path

# ---- device targets ----------------------------------------------------------
# GVR V2 runs on Hopper, datacenter Blackwell and Rubin (sm_90/100/103/107), which have
# thread-block clusters, distributed shared memory and st.async, and the device module
# compiles for either. The dispatch reads the device as (num_sms, sm_version):
#   - ``num_sms`` sizes the register-resident waves on every target;
#   - ``wave_sms`` uses the physical SM budget on Hopper and Rubin and 148 SMs on Blackwell;
#   - ``cluster_fits`` keeps clustered plans to the clusters a Hopper GPU co-schedules.
SUPPORTED_SM_VERSIONS = (90, 100, 103, 107)
# BF16 elements per 8-byte PCW load.
F16_DENSE_BIN_MULT__main = 8
PCW_VECTOR_ELEMENTS = 4
# Public GVR row alignment in BF16 elements.
PCW_API_ROW_ELEMENTS = 16 // 2
# Default PCW dispatch alignment in BF16 elements.
PCW_DEFAULT_ROW_ELEMENTS = 64
_BLACKWELL_SM_VERSIONS = (100, 103, 107)
_BLACKWELL_WAVE_SMS = 148
# Targets that take the register rungs and compile options below measured on hardware
# (tuned on datacenter Blackwell, measured on Hopper H100 and H200 SXM and H20).
_TUNED_SM_VERSIONS = (90, 100, 103)


def is_rubin_sm(sm_version: int) -> bool:
    # Blackwell and Hopper host-only planning works without importing the Rubin package.
    if sm_version in _TUNED_SM_VERSIONS:
        return False
    from tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_locality_policy import (
        is_rubin_sm as supported,
    )

    return supported(sm_version)


def wave_sms(num_sms: int, sm_version: int) -> int:
    """SM budget of the decode streaming and clustered-register wave arithmetic."""
    return _BLACKWELL_WAVE_SMS if sm_version in (100, 103) else num_sms


def _prefill_wave_sms(num_sms: int, sm_version: int) -> int:
    """Prefill and decode share the per-target physical wave budget."""
    return wave_sms(num_sms, sm_version)


_CLUSTER_CAPACITIES: dict[tuple[int, int], int] = {}


def cluster_capacity(device: int, cluster: int) -> int:
    """Cache positive one-CTA-per-SM occupancy results for the requested device."""
    key = (device, cluster)
    if key in _CLUSTER_CAPACITIES:
        return _CLUSTER_CAPACITIES[key]
    from cutlass.utils.hardware_info import HardwareInfo

    try:
        with torch.cuda.device(device):
            capacity = HardwareInfo(device).get_max_active_clusters(cluster)
    except RuntimeError:
        return 0
    if capacity > 0:
        _CLUSTER_CAPACITIES[key] = capacity
    return capacity


def hopper_cluster_rows(cluster_size: int, num_sms: int, device_index: int | None = None) -> int:
    """Resident clusters on a device, or a portable-rank estimate for offline planning."""
    if device_index is None:
        return num_sms // cluster_size if 1 <= cluster_size <= 8 else 0
    return min(num_sms // cluster_size, cluster_capacity(device_index, cluster_size))


def cluster_fits(
    cluster_size: int, rows: int, num_sms: int, sm_version: int, *, device_index: int | None = None
) -> bool:
    """Whether ``rows`` clusters of ``cluster_size`` CTAs, one CTA per SM, run in one wave.

    Blackwell's clustered rungs carry their own tuned row limits, so this holds there, and a
    single CTA is no cluster.
    """
    if is_rubin_sm(sm_version) and cluster_size > 1:
        from tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_rubin_dispatch import (
            rubin_cluster_fits,
        )

        return rubin_cluster_fits(device_index, cluster_size, rows, num_sms)
    if sm_version in _BLACKWELL_SM_VERSIONS or cluster_size < 2:
        return True
    return rows <= hopper_cluster_rows(cluster_size, num_sms, device_index)


def _regsel_rows(dtype: torch.dtype, num_rows: int, num_sms: int) -> bool:
    """Whether a BF16 batch reads its survivors back from the tile registers (``regsel``).

    Only the 256-thread slab holds the tile that long; the 512-thread slab spends those registers
    on its load prefetch.
    """
    return dtype is torch.bfloat16 and num_rows > 4 * num_sms


_DRAM_BYTES_PER_GPU_CLOCK: dict[int, float] = {}


def _high_bandwidth_hopper(num_sms: int, sm_version: int, device_index: int | None) -> bool:
    """Select the bandwidth-oriented path at 24 peak DRAM bytes per SM per clock."""
    if sm_version != 90 or device_index is None or num_sms <= 0:
        return False
    device_rate = _DRAM_BYTES_PER_GPU_CLOCK.get(device_index)
    if device_rate is None:
        try:
            from cuda.bindings import driver
        except ImportError:
            return False

        attrs = driver.CUdevice_attribute
        values = []
        for attr in (
            attrs.CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
            attrs.CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
            attrs.CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
        ):
            status, value = driver.cuDeviceGetAttribute(attr, device_index)
            if status != driver.CUresult.CUDA_SUCCESS or value <= 0:
                return False
            values.append(value)
        sm_clock, memory_clock, bus_bits = values
        # DDR transfers twice per memory clock. Both clock rates use kHz.
        device_rate = 2 * memory_clock * bus_bits / (8 * sm_clock)
        _DRAM_BYTES_PER_GPU_CLOCK[device_index] = device_rate
    return device_rate >= 24 * num_sms


def _wide_slab(
    b: int,
    n: int,
    k: int,
    wave: int,
    sm_version: int,
    regsel: bool = False,
    fp16: bool = False,
    *,
    device_index: int | None = None,
) -> bool:
    """Whether a main slab that is not ``big`` runs 512-thread CTAs (two per SM) rather than 256.

    Batches of up to two waves do on every target. Hopper also streams long K <= 1024 rows of
    taller batches with them, whose register prefetch pays off from 64K scores per row (128K on
    the H20); at K = 1024 rows below 128K scores whose survivors are read from registers
    (``regsel``) stay on 256 threads. FP16 K = 2048 rows take them as well: the 256-thread slab
    stages those rows' survivors as indices and re-reads their values, which Hopper's L2 no longer
    holds, while the 512-thread slab stages the values.
    """
    if b <= 2 * wave:
        return True
    if (
        sm_version in _BLACKWELL_SM_VERSIONS
        or k > (2048 if fp16 else 1024)
        or n < (131072 if _high_bandwidth_hopper(wave, sm_version, device_index) else 65536)
    ):
        return False
    return not (regsel and k == 1024 and n < 131072)


def _three_cta_clusters(
    b: int, num_sms: int, sm_version: int, *, device_index: int | None = None
) -> bool:
    """Whether ``b`` rows whose 4-CTA clusters a Hopper GPU cannot co-schedule take 3-CTA ones.

    The 132-SM parts co-schedule 39 clusters of three CTAs but only 30 of four, so this holds for
    31-39 rows there. The streaming rungs split rows over four CTAs only in batches of up to 32
    rows, so their 31- and 32-row batches can split a row over three CTAs rather than two (each
    rung adds its own row conditions); FP16 K=2048 code-radix clusters just above 32K and 64K
    scores take three CTAs at 31-39 rows. The 2-CTA plan remains available if three ranks do not fit.
    """
    return (
        sm_version not in _BLACKWELL_SM_VERSIONS
        and not cluster_fits(4, b, num_sms, sm_version, device_index=device_index)
        and cluster_fits(3, b, num_sms, sm_version, device_index=device_index)
    )


# Tall decode batches on Hopper can run the persistent
# warp-specialized engine of ``gvr_topk_decode_tall_ws``, which streams a CTA's next row while it
# selects the current one. A launch of R = ceil(rows / SMs) rows per CTA on G = ceil(rows / R) CTAs
# runs it when a band (min R, min G per 132 SMs, min n, n bound) of its (K, logits element bytes) admits it, n
# being the envelope clamped to the row stride. Fewer CTAs stream slower than the one-row plans'
# waves, and 16-bit rows stage so many survivors per streamed byte that they gain only on longer
# rows or with more rows per CTA.
_TALLWS_BANDS = {
    (2048, 4): ((1, 64, 32768, math.inf),),
    (2048, 2): ((1, 128, 65536, math.inf),),
    (1024, 4): ((1, 128, 24576, math.inf), (3, 110, 24576, math.inf)),
    (1024, 2): ((2, 128, 98304, math.inf), (3, 110, 98304, math.inf), (4, 110, 49152, math.inf)),
    (512, 4): ((2, 128, 24576, 196608), (3, 110, 24576, 196608)),
    (512, 2): ((2, 128, 98304, math.inf), (3, 110, 98304, math.inf), (4, 110, 49152, math.inf)),
}


def _tallws_gate(
    num_rows: int,
    n_kernel: int,
    k: int,
    num_sms: int,
    sm_version: int,
    dtype: torch.dtype,
    det: bool,
    *,
    device_index: int | None = None,
) -> bool:
    """Whether a varlen decode launch runs the tall-batch engine (``n_kernel``: the launch
    envelope clamped to the row stride)."""
    if det or num_rows < 1:
        return False
    if is_rubin_sm(sm_version):
        from tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_rubin_dispatch import (
            use_persistent_rows,
        )

        return use_persistent_rows(num_rows, n_kernel, k, num_sms, _DTYPE_TAG[dtype])
    if sm_version != 90 or num_sms < 1 or _high_bandwidth_hopper(num_sms, sm_version, device_index):
        return False
    per_cta = -(-num_rows // num_sms)
    grid = -(-num_rows // per_cta)
    bands = _TALLWS_BANDS.get((k, 4 if dtype is torch.float32 else 2), ())
    return any(
        per_cta >= r and 132 * grid >= g * num_sms and lo <= n_kernel < hi for r, g, lo, hi in bands
    )


def _even_chunk_u(vectors: int, u: int) -> int:
    """U of a 3-CTA ``clus`` plan over rows of ``vectors`` 4-element vectors.

    ``gvr_clus`` deals a row's chunks of 1024 * U vectors to the cluster ranks in turn, so with
    three ranks one rank can stream up to 1.5x an even third of a row of three or more chunks.
    ``u`` halves (down to 1) while the most loaded rank holds more than 5/4 of an even third. The
    16-bit arms then halve U for their 8-element vectors, which keeps the same chunks.
    """
    while u > 1:
        step = 1024 * u
        loads = [0, 0, 0]
        for chunk in range(-(-vectors // step)):
            loads[chunk % 3] += min(step, vectors - chunk * step)
        if 12 * max(loads) <= 5 * vectors:
            break
        u //= 2
    return u


def route(
    b: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int = 148,
    sm_version: int = 100,
    det: bool = False,
    r_cap: int = 0,
    *,
    device_index: int | None = None,
    use_tuned_register_routes: bool = False,
) -> dict[str, object]:
    """Select a kernel and launch resources from the shape and device properties; ``r_cap`` > 0
    caps the streaming split's CTAs per row (a split of 2..8 takes the cluster family)."""
    if b < 1:
        raise RuntimeError(f"route requires b >= 1, got {b}")
    if num_sms < 1:
        raise RuntimeError(f"route requires num_sms >= 1, got {num_sms}")
    # The register-resident rungs scale with the available SM count, the streaming
    # and clustered-register paths with the target's wave budget.
    tuned_registers = use_tuned_register_routes or sm_version in _TUNED_SM_VERSIONS
    wide = b <= num_sms
    wave = wave_sms(num_sms, sm_version)

    # ======================= register-resident block ========================
    n4 = n >> 2
    CMP = n if n < 2560 else 2560
    QC = 160
    CURE = not (n < 2 * k and b > num_sms)
    if not wide and k == 2048 and tuned_registers and 512 < n4 <= 1024:
        CURE = True
    DEGE = (n <= 3 * k) or (n <= 4 * k + 64)
    if DEGE and CMP < n:
        CMP = n
    long_register = (
        not wide
        and tuned_registers
        and n4 > 2048
        and ((k == 2048 and n4 <= 3072) or (512 < k <= 1024 and n4 <= 5 * 512))
    )
    short_wide = wide and k == 2048 and tuned_registers and 512 < n4 <= 1024
    NBSEL = (2 * NB) if (n4 > 512 and not (n4 <= 2048 and not wide)) else NB
    if long_register or short_wide:
        NBSEL = NB
    IMGOFF = NBSEL

    def _reg(BLK, VPT, MINB, NBH):
        # Deterministic emitters pack one bit per scalar into a 32-bit mask.
        if det and VPT > 8:
            BLK *= 2
            VPT = (VPT + 1) // 2
        # DEG wins over the CUR flag; DEG forces KPT=1, else KPT ladder 1/2/4.
        if DEGE:
            tpl = (BLK, VPT, MINB, 1, CURE, True, False, NBH)
        else:
            kpt = 1 if k <= BLK else (2 if k <= 2 * BLK else 4)
            tpl = (BLK, VPT, MINB, kpt, CURE, False, False, NBH)
        return {
            "kernel": "reg",
            "tpl": tpl,
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,  # full ABI
                "CMP": CMP,
                "IMGOFF": NBH,
                "QC": QC,
            },
            "grid": (b, 1),
            "cluster": 1,
            "block": BLK,
            "smem": (NBH + 2 * CMP) * 4,
            "ws": False,
        }

    IMGW = (n + 3) & ~3
    smi = (NBSEL + (2 * CMP if 2 * CMP > IMGW else IMGW)) * 4
    IMGE = wide and (not DEGE) and k <= 1024

    if n4 <= 256:
        return _reg(256, 1, 8, NB)
    if n4 <= 512:
        return _reg(512, 1, 4, NB)
    if n4 <= 1024:
        if wide:
            if short_wide:
                return _reg(512, 2, 1, NB)
            if IMGE:
                # regimg launch: gvr_topk_reg<1024,1,2,1,true,false,true,2048>
                return {
                    "kernel": "regimg",
                    "tpl": (1024, 1, 2, 1, True, False, True, 2 * NB),
                    "rt": {
                        "n": n,
                        "npad": npad,
                        "k": k,  # full ABI
                        "CMP": CMP,
                        "IMGOFF": IMGOFF,
                        "QC": QC,
                    },
                    "grid": (b, 1),
                    "cluster": 1,
                    "block": 1024,
                    "smem": smi,
                    "ws": False,
                }
            return _reg(1024, 1, 1, 2 * NB)
        if tuned_registers and k == 2048 and n4 <= 768:
            return _reg(256, 3, 4, NB)
        return _reg(512, 2, 4, NB)

    if k == 1024 and b in (512, 1024) and 1024 < n4 <= 1536 and tuned_registers:
        return _reg(256, (n4 + 255) // 256, 4, NB)

    # Seven/eight resident fragments use rematerialized bins in the varlen launcher.
    if k == 1024 and b in (512, 1024) and 1536 < n4 <= 2048 and tuned_registers:
        return _reg(256, (n4 + 255) // 256, 4, NB)

    if k == 512 and tuned_registers:
        if b > 6 * num_sms and 1024 < n4 <= 2560:
            if n4 <= 2048:
                return _reg(512, (n4 + 511) // 512, 4, NB)
            return _reg(256, (n4 + 255) // 256, 4, NB)
        if num_sms < b <= 2 * num_sms and 2048 < n4 <= 3072:
            return _reg(512, (n4 + 511) // 512, 2, NB)

    # Wide K=2048 rows that fit one wave of register CTAs (<= 4 streaming splits).
    k2048_reg_rung = False
    if wide and k == 2048 and tuned_registers and n4 <= 8192:
        streaming_splits = min(wave // b, (n4 + 1023) // 1024) if b <= 32 else 1
        k2048_reg_rung = streaming_splits <= 4 or (b <= 16 and n == 32768)

    # ---- clustered register-resident path ----
    # K=2048 runs with two hint slots per thread (tuple slot KH); the one-wave rung keeps its rows.
    if n4 > 4096 and n4 <= 8 * BLKC * 4 and (k <= BLKC or (k == 2 * BLKC and not k2048_reg_rung)):
        av = wave // (b if b > 0 else 1)  # truncating
        amax = 1
        while (amax << 1) <= av and amax < 8:
            amax <<= 1
        vsel = 0
        cs = 0
        if amax >= 2:
            # cs=8 co-residency veto: an 8-CTA cluster with b > 15 exceeds
            # GPC packing; such shapes fall through to the streaming path.
            for v in (1, 2, 4):
                c = 1  # 64-bit product in C
                while c * BLKC * v < n4:
                    c <<= 1
                if c == 8 and b > 15:  # the veto
                    continue
                if c <= amax and cluster_fits(c, b, num_sms, sm_version, device_index=device_index):
                    vsel = v
                    cs = c
                    break
        if vsel and cs >= 2:
            smc = (3 * NB + 2 * CMPC) * 4
            return {
                "kernel": "reg_clus",
                "tpl": (BLKC, vsel, cs, k),
                "rt": {"n": n, "npad": npad, "k": k},  # dims only
                "grid": (cs, b),
                "cluster": cs,
                "block": BLKC,
                "smem": smc,
                "ws": False,
            }

    # 4K < n <= 8K: select register geometry from the row count and K.
    if n4 <= 2048:
        if wide:
            if k == 2048 and tuned_registers and n4 <= 1536:
                return _reg(512, 3, 1, 2 * NB)
            return _reg(1024, 2, 1, 2 * NB)
        # Large-batch K=2048 register rung on Hopper and datacenter Blackwell.
        large_batch_k2048 = tuned_registers and 512 <= b <= 1024 and k == 2048
        if b <= 2 * num_sms or large_batch_k2048:
            if n4 <= 1536:
                if tuned_registers and k == 2048 and n4 <= 1280 and b > 2 * num_sms:
                    sparse_final_slot = n4 <= 4 * 256 + 128
                    if b <= 4 * num_sms or (b > 6 * num_sms and sparse_final_slot):
                        return _reg(256, 5, 4, NB)
                    if b > 5 * num_sms:
                        return _reg(256, 5, 3, NB)
                return _reg(512, 3, 2, NB)
            return _reg(512, 4, 2, NB)

    if n4 <= 4096 and wide:
        vpt = 3 if n4 <= 3072 else 4
        return _reg(1024, vpt, 1, 2 * NB)

    if long_register:
        return _reg(512, 5 if n4 <= 2560 else 6, 2, NB)

    if k2048_reg_rung:
        return _reg(1024, (n4 + 1023) // 1024, 1, 2 * NB)

    if n <= 12288:
        return _reg(512, (n4 + 511) // 512, 2, NBSEL)

    # ====================== streaming / collect path ========================
    R = 1
    if b <= 32:
        r1 = wave // b
        if r1 < 1:
            r1 = 1
        r2 = ((n >> 2) + 1023) // 1024
        if r2 < 1:
            r2 = 1
        R = r1 if r1 < r2 else r2
        if R < 1:
            R = 1
    elif b <= min(_MAXC, wave // 2) and (n >> 2) >= 16384 and k <= 1024:  # shallow R=2 split
        R = 2
    if r_cap > 0 and R > r_cap:
        R = r_cap

    useclus = False
    if 2 <= R <= 8 and k <= 1024:
        p2 = 1
        while (p2 << 1) <= R:
            p2 <<= 1
        # gvr_clus cs=8 hits the same GPC packing wall as the clustered
        # register path; same veto, same b > 15 threshold.
        if p2 == 8 and b > 15:
            p2 = 4
        while p2 > 2 and not cluster_fits(p2, b, num_sms, sm_version, device_index=device_index):
            p2 >>= 1
        # FP32 rows take 3-CTA clusters where U=8 chunks split evenly over them: sm_90a spills the
        # U=4 builds, and the smaller-U builds of the batch-uniform deterministic arm
        if (
            p2 == 2
            and R >= 3
            and _three_cta_clusters(b, num_sms, sm_version, device_index=device_index)
            and ((n >> 2) + 2) // 3 >= 8 * 1024
            and _even_chunk_u(n >> 2, 8) == 8
        ):
            p2 = 3
        if cluster_fits(p2, b, num_sms, sm_version, device_index=device_index):
            R = p2
            useclus = True

    big = b * R <= wave
    SCAP = (16384 if R == 1 else 8192) if big else (8192 if k > 1024 else 4096)
    CMP = (4096 if k > 1024 else 2048) if big else 1024

    aim = (
        ((4 * k if k >= 1024 else 2 * k) if R == 1 else 2 * k)
        if big
        else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
    )
    q = 6 * n  # 6LL * n
    r = int(0.5 + math.sqrt(float(q)))  # C cast trunc
    if r > aim:
        aim = r
    SFAC = (32 if R == 2 else (48 if k > 1024 else 16)) if R > 1 else (64 if k >= 1024 else 32)
    amin = 3 * k if R == 2 else (7 * k) // 2
    if R > 1 and aim < amin:
        aim = amin
    if aim > (SCAP >> 1):
        aim = SCAP >> 1
    if aim < k:
        aim = k

    n4s = n >> 2
    SMP, SS2, TGT, TGT2 = 0, 1, 0, 0
    small_dense = (k > 1024) and (not big) and n <= SCAP and n > 2 * k
    if (n > SCAP or small_dense) and n4s >= 4:  # PAIR sample
        sel = SFAC * n // aim  # 64-bit
        if sel < 256:
            sel = 256
        if sel > n // 2:
            sel = n // 2
        pairs = sel >> 3
        if pairs < 1:
            pairs = 1
        half = n4s >> 1
        if half < 1:
            half = 1
        if pairs > half:
            pairs = half
        SS2 = half // pairs
        if SS2 < 1:
            SS2 = 1
        SMP = half // SS2
        if SMP < 1:
            SMP = 1
        TGT = (aim * (SMP * 8)) // n  # 64-bit
        if TGT < 1:
            TGT = 1
        TGT2 = (k * (SMP * 8)) // n  # 64-bit
        if TGT2 < 1:
            TGT2 = 1
    Q = (n4s + R - 1) // R

    if useclus:
        if n > SCAP and n4s >= 4:  # QUAD override
            sel = SFAC * n // aim
            sel_floor = 3072 if R == 3 else 256  # the kernel's 3-CTA sample floor
            if sel < sel_floor:
                sel = sel_floor
            if sel > n // 2:
                sel = n // 2
            quads = sel >> 4
            if quads < 1:
                quads = 1
            quarter = n4s >> 2
            if quarter < 1:
                quarter = 1
            if quads > quarter:
                quads = quarter
            SS2 = quarter // quads
            if SS2 < 1:
                SS2 = 1
            SMP = quarter // SS2
            if SMP < 1:
                SMP = 1
            TGT = (aim * (SMP * 16)) // n
            if TGT < 1:
                TGT = 1
            TGT2 = (k * (SMP * 16)) // n
            if TGT2 < 1:
                TGT2 = 1
        smc = SNB * 8 + (SCAP + 4) * 8 + CMP * 8
        per = Q >> 10
        U = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
        if R == 3:
            U = _even_chunk_u(n4s, U)
        CS = R if R in (2, 3, 4) else 8
        return {
            "kernel": "clus",
            "tpl": (1024, U, 1, SNB, CS),
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,  # ABI (live)
                "SCAP": SCAP,
                "CMP": CMP,
                "SMP": SMP,
                "TGT": TGT,
                "Q": Q,
                "SS2": SS2,
                "TGT2": TGT2,
            },
            "grid": (CS, b),
            "cluster": CS,
            "block": 1024,
            "smem": smc,
            "ws": False,
        }

    wide_slab = _wide_slab(b, n, k, wave, sm_version, device_index=device_index)
    smem_main = (SCAP + 4) * (8 if (R > 1 or wide_slab) else 4) + (CMP + 1) * 8

    def _main(BLK, MINB, U, SPLIT):
        # KPT ladder 1/2/4/8; grid = (R, b).
        kpt = 1 if k <= BLK else (2 if k <= 2 * BLK else (4 if k <= 4 * BLK else 8))
        # TSH-floor staging gate.  The CUDA form is a grid-uniform RUNTIME
        # gate (gridDim.y > 15 && k <= 1024 && (n >> 2) <= 32768); here it
        # is a compile-time key -- per-launch semantics are identical
        # because the gate is uniform over the grid.
        tshg = bool(SPLIT) and b > 15 and k <= 1024 and (n >> 2) <= 32768
        return {
            "kernel": "main",
            "tpl": (BLK, U, MINB, SNB, kpt, SPLIT, tshg),
            # SCAP_/CMP_ are dead ABI-parity args: gvr_main never reads them
            # (it recomputes them as constexprs).
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,  # full ABI
                "SCAP_": SCAP,
                "CMP_": CMP,
                "R": R,
                "SMP": SMP,
                "TGT": TGT,
                "Q": Q,
                "SS2": SS2,
                "TGT2": TGT2,
            },
            "grid": (R, b),
            "cluster": 1,
            "block": BLK,
            "smem": smem_main,
            "ws": True,
        }

    if big:
        per = Q >> 10
        U = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
        return _main(1024, 1, U, R > 1)  # SPLIT iff R>1
    if wide_slab:
        return _main(512, 2, 8, False)
    return _main(256, 4, 8, False)


if __name__ == "__main__":
    smoke = [
        # (b, n, npad, k)                          expected family
        (64, 1024, 1024, 512),  # reg   n4<=256 rung (DEG: n<=3k)
        (64, 2048, 2048, 512),  # reg   n4<=512 rung
        (1024, 4096, 4096, 1024),  # reg   n4<=1024, b>148 -> (512,2,4)
        (64, 4096, 4096, 512),  # regimg wide !DEGE k<=1024
        (64, 4096, 4096, 1024),  # reg   wide but DEGE (n<=4k+64)
        (8, 65536, 65536, 1024),  # reg_clus (vsel=2, cs=8; b<=15 no veto)
        (16, 131072, 131072, 512),  # main  cs=8 veto fall-through -> SPLIT slab, tshg=True
        (64, 8192, 8192, 512),  # reg   wide 4K<n<=8K rung (1024,2,1)
        (256, 8192, 8192, 1024),  # reg   148<b<=296, 4K<n<=8K rung (512,4,2)
        (64, 16384, 16384, 1024),  # reg   wide 4k fallback (1024,4,1)
        (64, 262144, 262144, 1024),  # clus  R=2 shallow cluster split
        (1, 1048576, 1048576, 1024),  # main  deep slab SPLIT R=148
        (20, 262144, 262144, 2048),  # main  k>1024 split (no useclus)
        (512, 131072, 131072, 1024),  # main  b>296 BLK=256
        (512, 6144, 6144, 2048),  # main  small_dense sample gate (b > 296)
        (256, 262144, 262144, 2048),  # main  KBIG-domain (k>1024), BLK=512 KPT=4
    ]
    for shp in smoke:
        print(shp, "->", route(*shp))


# ---------------------------------------------------------------------------
# two-time-scale dispatch split (per-row varlen / CUDA-graph groundwork)
# ---------------------------------------------------------------------------
# route(b, n, npad, k, num_sms, sm_version) factored into
#   route_static(...) — everything frozen per launch:
#       family, compile tuple, grid, cluster, block, and the rt scalars that
#       change only at discrete n-thresholds;
#   route_dynamic(static, n)     — the n-continuous scalars a per-row kernel
#       recomputes from its own row length (the device code will mirror these
#       formulas): n, CMP (reg families), the sampling ladder
#       SMP/TGT/SS2/TGT2/Q (streaming families), and the reg-family smem
#       footprint.
# INVARIANT: merging route_dynamic back into route_static reproduces
# route() EXACTLY for every n. The policy of which n to freeze the static
# half at (e.g. max_seq_len) is a perf-only choice — the factorization
# itself is lossless.

_DYN_RT = {
    "reg": ("n", "CMP"),
    "regimg": ("n", "CMP"),
    "reg_clus": ("n",),
    "clus": ("n", "SMP", "TGT", "Q", "SS2", "TGT2"),
    "main": ("n", "SMP", "TGT", "Q", "SS2", "TGT2"),
}
_DYN_SMEM = ("reg", "regimg")  # smem depends on CMP/IMGW -> recomputed per n


def route_static(
    b: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int = 148,
    sm_version: int = 100,
    *,
    device_index: int | None = None,
) -> dict[str, object]:
    """route() with the n-continuous fields redacted (see _DYN_RT/_DYN_SMEM).
    Constant on maximal n-intervals ("bands"); every redacted field is
    reconstructible from (static, n) by route_dynamic."""
    plan = route(b, n, npad, k, num_sms, sm_version, device_index=device_index)
    st = {key: (dict(val) if isinstance(val, dict) else val) for key, val in plan.items()}
    for f in _DYN_RT[st["kernel"]]:
        st["rt"].pop(f)
    if st["kernel"] in _DYN_SMEM:
        st.pop("smem")
    return st


def route_dynamic(
    static: dict[str, object], n: int, wave: int = _BLACKWELL_WAVE_SMS
) -> tuple[dict[str, object], int]:
    """Recompute the redacted n-continuous scalars from (static, n) for wave budget ``wave``.
    Returns (rt_updates, smem). Must stay equivalent to route(); the
    device-side per-row engine mirrors exactly these formulas."""
    fam = static["kernel"]
    k = static["rt"]["k"]
    if fam in ("reg", "regimg"):
        dege = static["tpl"][5]
        cmp_ = n if dege else (n if n < 2560 else 2560)
        nbsel = static["rt"]["IMGOFF"]
        if fam == "regimg":
            imgw = (n + 3) & ~3
            smem = (nbsel + (2 * cmp_ if 2 * cmp_ > imgw else imgw)) * 4
        else:
            smem = (nbsel + 2 * cmp_) * 4
        return {"n": n, "CMP": cmp_}, smem
    if fam == "reg_clus":
        return {"n": n}, static["smem"]

    # streaming families (main / clus): the sampling-ladder scalars
    b = static["grid"][1]
    if fam == "clus":
        R = static["cluster"]
        scap = static["rt"]["SCAP"]
    else:
        R = static["rt"]["R"]
        scap = static["rt"]["SCAP_"]
    big = b * R <= wave
    aim = (
        ((4 * k if k >= 1024 else 2 * k) if R == 1 else 2 * k)
        if big
        else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
    )
    r_ = int(0.5 + math.sqrt(float(6 * n)))
    if r_ > aim:
        aim = r_
    sfac = (32 if R == 2 else (48 if k > 1024 else 16)) if R > 1 else (64 if k >= 1024 else 32)
    amin = 3 * k if R == 2 else (7 * k) // 2
    if R > 1 and aim < amin:
        aim = amin
    if aim > (scap >> 1):
        aim = scap >> 1
    if aim < k:
        aim = k

    n4s = n >> 2
    smp, ss2, tgt, tgt2 = 0, 1, 0, 0
    small_dense = (k > 1024) and (not big) and n <= scap and n > 2 * k
    if (n > scap or small_dense) and n4s >= 4:
        sel = sfac * n // aim
        sel = 256 if sel < 256 else sel
        sel = n // 2 if sel > n // 2 else sel
        pairs = max(sel >> 3, 1)
        half = max(n4s >> 1, 1)
        pairs = half if pairs > half else pairs
        ss2 = max(half // pairs, 1)
        smp = max(half // ss2, 1)
        tgt = max((aim * (smp * 8)) // n, 1)
        tgt2 = max((k * (smp * 8)) // n, 1)
    q_ = (n4s + R - 1) // R
    if fam == "clus" and n > scap and n4s >= 4:
        sel = sfac * n // aim
        sel_floor = 3072 if R == 3 else 256
        sel = sel_floor if sel < sel_floor else sel
        sel = n // 2 if sel > n // 2 else sel
        quads = max(sel >> 4, 1)
        quarter = max(n4s >> 2, 1)
        quads = quarter if quads > quarter else quads
        ss2 = max(quarter // quads, 1)
        smp = max(quarter // ss2, 1)
        tgt = max((aim * (smp * 16)) // n, 1)
        tgt2 = max((k * (smp * 16)) // n, 1)
    return (
        {"n": n, "SMP": smp, "TGT": tgt, "Q": q_, "SS2": ss2, "TGT2": tgt2},
        static["smem"],
    )


def route_split(
    b: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int = 148,
    sm_version: int = 100,
    *,
    device_index: int | None = None,
) -> dict[str, object]:
    """route_static + route_dynamic recombined — must equal route() exactly
    (the factorization fuzz in the unit tests asserts this)."""
    st = route_static(b, n, npad, k, num_sms, sm_version, device_index=device_index)
    dyn, smem = route_dynamic(st, n, wave_sms(num_sms, sm_version))
    plan = {key: (dict(val) if isinstance(val, dict) else val) for key, val in st.items()}
    plan["rt"].update(dyn)
    plan["smem"] = smem
    return plan


def route_streaming(
    b: int,
    n: int,
    npad: int,
    k: int,
    force_main: bool = False,
    num_sms: int = 148,
    sm_version: int = 100,
    regsel: bool = False,
    fp16: bool = False,
    *,
    wave_budget: int | None = None,
    r_cap: int = 0,
    device_index: int | None = None,
) -> dict[str, object]:
    """route() restricted to its STREAMING half (main / clus) — the varlen
    capture policy: per-row kernels must be picked from the families that are
    correct for ANY row length, so the register-resident specialists are
    skipped even when the envelope n would normally land on them.  Where
    route() itself lands on main/clus this is IDENTICAL to route().
    force_main additionally skips the clus rounding, so the raw
    min(r1, r2) R matches the CUDA else-branch exactly. regsel: the rows read
    their survivors back from registers (BF16, see ``_regsel_rows``). fp16: FP16
    logits (their K = 2048 rows take Hopper's 512-thread slab, see ``_wide_slab``)."""
    if b < 1:
        raise RuntimeError(f"route_streaming requires b >= 1, got {b}")
    wave = wave_sms(num_sms, sm_version) if wave_budget is None else wave_budget
    R = 1
    if b <= 32:
        r1 = max(wave // b, 1)
        r2 = max(((n >> 2) + 1023) // 1024, 1)
        R = max(min(r1, r2), 1)
    elif b <= min(_MAXC, wave // 2) and (n >> 2) >= 16384 and k <= 1024:
        R = 2
    if r_cap > 0:
        R = min(R, r_cap)
    useclus = False
    if not force_main and 2 <= R <= 8 and k <= 1024:
        p2 = 1
        while (p2 << 1) <= R:
            p2 <<= 1
        if p2 == 8 and b > 15:
            p2 = 4
        while p2 > 2 and not cluster_fits(p2, b, num_sms, sm_version, device_index=device_index):
            p2 >>= 1
        # FP32 rows take 3-CTA clusters where U=8 chunks split evenly over them: sm_90a spills the
        # U=4 builds, and the smaller-U builds of the batch-uniform deterministic arm
        if (
            p2 == 2
            and R >= 3
            and _three_cta_clusters(b, num_sms, sm_version, device_index=device_index)
            and ((n >> 2) + 2) // 3 >= 8 * 1024
            and _even_chunk_u(n >> 2, 8) == 8
        ):
            p2 = 3
        if cluster_fits(p2, b, num_sms, sm_version, device_index=device_index):
            R = p2
            useclus = True
    big = b * R <= wave
    scap = (16384 if R == 1 else 8192) if big else (8192 if k > 1024 else 4096)
    cmp_ = (4096 if k > 1024 else 2048) if big else 1024
    aim = (
        ((4 * k if k >= 1024 else 2 * k) if R == 1 else 2 * k)
        if big
        else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
    )
    r_ = int(0.5 + math.sqrt(float(6 * n)))
    if r_ > aim:
        aim = r_
    sfac = (32 if R == 2 else (48 if k > 1024 else 16)) if R > 1 else (64 if k >= 1024 else 32)
    amin = 3 * k if R == 2 else (7 * k) // 2
    if R > 1 and aim < amin:
        aim = amin
    if aim > (scap >> 1):
        aim = scap >> 1
    if aim < k:
        aim = k
    n4s = n >> 2
    smp, ss2, tgt, tgt2 = 0, 1, 0, 0
    small_dense = (k > 1024) and (not big) and n <= scap and n > 2 * k
    if (n > scap or small_dense) and n4s >= 4:
        sel = min(max(sfac * n // aim, 256), n // 2)
        pairs = min(max(sel >> 3, 1), max(n4s >> 1, 1))
        half = max(n4s >> 1, 1)
        ss2 = max(half // pairs, 1)
        smp = max(half // ss2, 1)
        tgt = max((aim * (smp * 8)) // n, 1)
        tgt2 = max((k * (smp * 8)) // n, 1)
    q_ = (n4s + R - 1) // R
    if useclus:
        if n > scap and n4s >= 4:
            sel = min(max(sfac * n // aim, 3072 if R == 3 else 256), n // 2)
            quads = min(max(sel >> 4, 1), max(n4s >> 2, 1))
            quarter = max(n4s >> 2, 1)
            ss2 = max(quarter // quads, 1)
            smp = max(quarter // ss2, 1)
            tgt = max((aim * (smp * 16)) // n, 1)
            tgt2 = max((k * (smp * 16)) // n, 1)
        smc = SNB * 8 + (scap + 4) * 8 + cmp_ * 8
        per = q_ >> 10
        u_ = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
        if R == 3:
            u_ = _even_chunk_u(n4s, u_)
        cs = R if R in (2, 3, 4) else 8
        return {
            "kernel": "clus",
            "tpl": (1024, u_, 1, SNB, cs),
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,
                "SCAP": scap,
                "CMP": cmp_,
                "SMP": smp,
                "TGT": tgt,
                "Q": q_,
                "SS2": ss2,
                "TGT2": tgt2,
            },
            "grid": (cs, b),
            "cluster": cs,
            "block": 1024,
            "smem": smc,
            "ws": False,
        }
    wide_slab = _wide_slab(b, n, k, wave, sm_version, regsel, fp16, device_index=device_index)
    smem_main = (scap + 4) * (8 if (R > 1 or wide_slab) else 4) + (cmp_ + 1) * 8

    def _main(blk_, minb_, u_, split_):
        kpt = 1 if k <= blk_ else (2 if k <= 2 * blk_ else (4 if k <= 4 * blk_ else 8))
        tshg = bool(split_) and b > 15 and k <= 1024 and (n >> 2) <= 32768
        return {
            "kernel": "main",
            "tpl": (blk_, u_, minb_, SNB, kpt, split_, tshg),
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,
                "SCAP_": scap,
                "CMP_": cmp_,
                "R": R,
                "SMP": smp,
                "TGT": tgt,
                "Q": q_,
                "SS2": ss2,
                "TGT2": tgt2,
            },
            "grid": (R, b),
            "cluster": 1,
            "block": blk_,
            "smem": smem_main,
            "ws": True,
        }

    if big:
        per = q_ >> 10
        u_ = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
        return _main(1024, 1, u_, R > 1)
    if wide_slab:
        return _main(512, 2, 8, False)
    return _main(256, 4, 8, False)


def _halve_u_16bit(plan: dict) -> dict:
    """Halve the per-thread vector batch (tuple slot 1, floor 1) of a 16-bit plan in place.

    Slot 1 is U on main/clus plans and VPT on reg_clus plans. A 16-bit arm reads 8-element 16-byte
    vectors, so one vector covers two FP32 float4s; halving U keeps the per-tile element count and
    the 32-bit classify mask while halving the load instructions. Returns the same plan dict.
    """
    tpl = list(plan["tpl"])
    tpl[1] = max(int(tpl[1]) // 2, 1)
    plan["tpl"] = tuple(tpl)
    return plan


def _halve_u_streaming_16bit(plan: dict, b: int = 0, n: int = 0, k: int = 0) -> dict:
    """U halving for the 16-bit streaming arms, except main plans at U = 8 on the long-row, many-row shapes
    where 64-element tiles (two-word classify mask) win; shorter rows or fewer rows keep 32-element tiles."""
    if (
        plan["kernel"] == "main"
        and int(plan["tpl"][1]) == 8
        and (
            (b >= 512 and n >= 65536 and not (k == 1024 and b == 512 and n > 200000))
            or (b == 256 and n >= 131072 and k <= 1024)
        )
    ):
        return plan
    return _halve_u_16bit(plan)


def _fp16_dense_sampling_capacity(capacity: int, nbs: int, staged_k: int) -> int:
    """Resident 8-byte survivor slots after reserving the dense histogram and staged indices."""
    extra_bins = nbs * (F16_DENSE_BIN_MULT__main - 1)
    return capacity - 4 * ((extra_bins + 7) // 8 + (staged_k + 7) // 8)


def _gvr_main_gate(blk: int, kpt: int, split: bool = True) -> tuple[int, int]:
    """(SCPB, CMPB) constexpr mirror of GvrMainKernel.__init__.
    Kept here so a route rung can check what it does to the
    in-kernel degeneracy gate before changing BLK/KPT."""
    kbig = kpt >= 2 and kpt * blk >= 2048
    scpb = (8192 if split else 16384) if blk >= 1024 else 8192 if kbig else 4096
    cmpb = (4096 if kbig else 2048) if blk >= 1024 else 1024
    return (scpb, cmpb)


def _degen_gate_ok(blk_old: int, kpt_old: int, blk_new: int, kpt_new: int) -> bool:
    """True iff moving (blk_old, kpt_old) -> (blk_new, kpt_new) does not shrink
    either half of the degeneracy gate."""
    s_o, c_o = _gvr_main_gate(blk_old, kpt_old)
    s_n, c_n = _gvr_main_gate(blk_new, kpt_new)
    return s_n >= s_o and c_n >= c_o


def _route_table_16bit(
    b: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int = 148,
    sm_version: int = 100,
    *,
    device_index: int | None = None,
) -> dict[str, object]:
    """Base plan of ``_route_16bit``: an FP32-style dispatch table kept separate from ``route``.

    It lacks several of ``route``'s register rungs, and keeping it separate stops FP32 re-tunes of
    ``route`` from moving 16-bit plans. Pure; see the module doc. Deviations from the CUDA reference
    (self-sampling only): the 4K < n <= 8K register rungs and NB bins for the not-wide register
    plans up to n4 <= 2048.
    """
    if b < 1:
        raise RuntimeError(f"route requires b >= 1, got {b}")
    if num_sms < 1:
        raise RuntimeError(f"route requires num_sms >= 1, got {num_sms}")
    # The register-resident rungs scale with the available SM count, the streaming
    # and clustered-register paths with the target's wave budget.
    wide = b <= num_sms
    wave = wave_sms(num_sms, sm_version)

    # ======================= register-resident block ========================
    n4 = n >> 2
    CMP = n if n < 2560 else 2560
    # QC gates the O(mc^2) rank loop, which runs only for mc <= QC. 160 is the
    # register-plan gate of route (QUADC = 96 gates the streaming paths).
    QC = 160
    CURE = not (n < 2 * k and b > num_sms)
    DEGE = (n <= 3 * k) or (n <= 4 * k + 64)
    if DEGE and CMP < n:
        CMP = n
    # NB bins for the not-wide register plans up to n4 <= 2048 (incl. the
    # (512, 4, 2) rung below) so IMGOFF == NBH holds at every reg site.
    NBSEL = (2 * NB) if (n4 > 512 and not (n4 <= 2048 and not wide)) else NB
    IMGOFF = NBSEL
    smem_reg = (NBSEL + 2 * CMP) * 4

    def _reg(BLK, VPT, MINB, NBH):
        # DEG wins over the CUR flag; DEG forces KPT=1, else KPT ladder 1/2/4.
        if DEGE:
            tpl = (BLK, VPT, MINB, 1, CURE, True, False, NBH)
        else:
            kpt = 1 if k <= BLK else (2 if k <= 2 * BLK else 4)
            tpl = (BLK, VPT, MINB, kpt, CURE, False, False, NBH)
        return {
            "kernel": "reg",
            "tpl": tpl,
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,  # full ABI
                "CMP": CMP,
                "IMGOFF": IMGOFF,
                "QC": QC,
            },
            "grid": (b, 1),
            "cluster": 1,
            "block": BLK,
            "smem": smem_reg,
            "ws": False,
        }

    IMGW = (n + 3) & ~3
    smi = (NBSEL + (2 * CMP if 2 * CMP > IMGW else IMGW)) * 4
    IMGE = wide and (not DEGE) and k <= 1024

    if n4 <= 256:
        return _reg(256, 1, 8, NB)
    if n4 <= 512:
        return _reg(512, 1, 4, NB)
    if n4 <= 1024:
        if wide:
            if IMGE:
                # regimg launch: gvr_topk_reg<1024,1,2,1,true,false,true,2048>
                return {
                    "kernel": "regimg",
                    "tpl": (1024, 1, 2, 1, True, False, True, 2 * NB),
                    "rt": {
                        "n": n,
                        "npad": npad,
                        "k": k,  # full ABI
                        "CMP": CMP,
                        "IMGOFF": IMGOFF,
                        "QC": QC,
                    },
                    "grid": (b, 1),
                    "cluster": 1,
                    "block": 1024,
                    "smem": smi,
                    "ws": False,
                }
            return _reg(1024, 1, 2, 2 * NB)
        return _reg(512, 2, 4, NB)

    # ---- clustered register-resident path ----
    if n4 > 4096 and n4 <= 8 * BLKC * 4 and k <= BLKC:
        av = wave // (b if b > 0 else 1)  # truncating
        amax = 1
        while (amax << 1) <= av and amax < 8:
            amax <<= 1
        vsel = 0
        cs = 0
        if amax >= 2:
            # cs=8 co-residency veto: an 8-CTA cluster with b > 15 exceeds
            # GPC packing; such shapes fall through to the streaming path.
            for v in (1, 2, 4):
                c = 1  # 64-bit product in C
                while c * BLKC * v < n4:
                    c <<= 1
                if c == 8 and b > 15:  # the veto
                    continue
                if c <= amax and cluster_fits(c, b, num_sms, sm_version, device_index=device_index):
                    vsel = v
                    cs = c
                    break
        if vsel and cs >= 2:
            smc = (3 * NB + 2 * CMPC) * 4
            return {
                "kernel": "reg_clus",
                "tpl": (BLKC, vsel, cs, k),
                "rt": {"n": n, "npad": npad, "k": k},  # dims only
                "grid": (cs, b),
                "cluster": cs,
                "block": BLKC,
                "smem": smc,
                "ws": False,
            }

    # 4K < n <= 8K (n4 in (1024, 2048]): one-wave register rungs. Wide rows:
    # BLK=1024 x VPT=2 covers n4 <= 2048 exactly (the VPT=4 plan below carries
    # two empty float4 slots per thread). num_sms < b <= 2*num_sms: two
    # BLK=512 CTAs per SM form one wave; taller batches keep the main slab.
    if n4 <= 2048:
        if wide:
            return _reg(1024, 2, 1, 2 * NB)
        # On SM103, k=2048 rows at b=512..1024 also keep the register plan;
        # every other batch above 2 * num_sms takes the streaming path.
        sm103_large_batch_k2048 = sm_version == 103 and 512 <= b <= 1024 and k == 2048
        if b <= 2 * num_sms or sm103_large_batch_k2048:
            return _reg(512, 4, 2, NB)

    if n4 <= 4096 and wide:
        return _reg(1024, 4, 1, 2 * NB)

    # ====================== streaming / collect path ========================
    R = 1
    if b <= 32:
        r1 = wave // b
        if r1 < 1:
            r1 = 1
        r2 = ((n >> 2) + 1023) // 1024
        if r2 < 1:
            r2 = 1
        R = r1 if r1 < r2 else r2
        if R < 1:
            R = 1
    elif b <= min(_MAXC, wave // 2) and (n >> 2) >= 16384 and k <= 1024:  # shallow R=2 split
        R = 2

    useclus = False
    if 2 <= R <= 8 and k <= 1024:
        p2 = 1
        while (p2 << 1) <= R:
            p2 <<= 1
        # gvr_clus cs=8 hits the same GPC packing wall as the clustered
        # register path; same veto, same b > 15 threshold.
        if p2 == 8 and b > 15:
            p2 = 4
        while p2 > 2 and not cluster_fits(p2, b, num_sms, sm_version, device_index=device_index):
            p2 >>= 1
        if (
            p2 == 2
            and R >= 3
            and _three_cta_clusters(b, num_sms, sm_version, device_index=device_index)
            and n > 3 * 65536
        ):
            # rows of more than 192K scores: each of the three ranks still streams 64K or more
            p2 = 3
        if cluster_fits(p2, b, num_sms, sm_version, device_index=device_index):
            R = p2
            useclus = True

    big = b * R <= wave
    SCAP = (16384 if R == 1 else 8192) if big else (8192 if k > 1024 else 4096)
    CMP = (4096 if k > 1024 else 2048) if big else 1024

    aim = (
        ((4 * k if k >= 1024 else 2 * k) if R == 1 else 2 * k)
        if big
        else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
    )
    q = 6 * n  # 6LL * n
    r = int(0.5 + math.sqrt(float(q)))  # C cast trunc
    if r > aim:
        aim = r
    SFAC = (32 if R == 2 else (48 if k > 1024 else 16)) if R > 1 else (64 if k >= 1024 else 32)
    amin = 3 * k if R == 2 else (7 * k) // 2
    if R > 1 and aim < amin:
        aim = amin
    if aim > (SCAP >> 1):
        aim = SCAP >> 1
    if aim < k:
        aim = k

    n4s = n >> 2
    SMP, SS2, TGT, TGT2 = 0, 1, 0, 0
    small_dense = (k > 1024) and (not big) and n <= SCAP and n > 2 * k
    if (n > SCAP or small_dense) and n4s >= 4:  # PAIR sample
        sel = SFAC * n // aim  # 64-bit
        if sel < 256:
            sel = 256
        if sel > n // 2:
            sel = n // 2
        pairs = sel >> 3
        if pairs < 1:
            pairs = 1
        half = n4s >> 1
        if half < 1:
            half = 1
        if pairs > half:
            pairs = half
        SS2 = half // pairs
        if SS2 < 1:
            SS2 = 1
        SMP = half // SS2
        if SMP < 1:
            SMP = 1
        TGT = (aim * (SMP * 8)) // n  # 64-bit
        if TGT < 1:
            TGT = 1
        TGT2 = (k * (SMP * 8)) // n  # 64-bit
        if TGT2 < 1:
            TGT2 = 1
    Q = (n4s + R - 1) // R

    if useclus:
        if n > SCAP and n4s >= 4:  # QUAD override
            sel = SFAC * n // aim
            sel_floor = 3072 if R == 3 else 256  # the kernel's 3-CTA sample floor
            if sel < sel_floor:
                sel = sel_floor
            if sel > n // 2:
                sel = n // 2
            quads = sel >> 4
            if quads < 1:
                quads = 1
            quarter = n4s >> 2
            if quarter < 1:
                quarter = 1
            if quads > quarter:
                quads = quarter
            SS2 = quarter // quads
            if SS2 < 1:
                SS2 = 1
            SMP = quarter // SS2
            if SMP < 1:
                SMP = 1
            TGT = (aim * (SMP * 16)) // n
            if TGT < 1:
                TGT = 1
            TGT2 = (k * (SMP * 16)) // n
            if TGT2 < 1:
                TGT2 = 1
        smc = SNB * 8 + (SCAP + 4) * 8 + CMP * 8
        per = Q >> 10
        U = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
        if R == 3:
            U = _even_chunk_u(n4s, U)
        CS = R if R in (2, 3, 4) else 8
        return {
            "kernel": "clus",
            "tpl": (1024, U, 1, SNB, CS),
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,  # ABI (live)
                "SCAP": SCAP,
                "CMP": CMP,
                "SMP": SMP,
                "TGT": TGT,
                "Q": Q,
                "SS2": SS2,
                "TGT2": TGT2,
            },
            "grid": (CS, b),
            "cluster": CS,
            "block": 1024,
            "smem": smc,
            "ws": False,
        }

    wide_slab = _wide_slab(b, n, k, wave, sm_version, device_index=device_index)
    smem_main = (SCAP + 4) * (8 if (R > 1 or wide_slab) else 4) + (CMP + 1) * 8

    def _main(BLK, MINB, U, SPLIT):
        # KPT ladder 1/2/4/8; grid = (R, b).
        kpt = 1 if k <= BLK else (2 if k <= 2 * BLK else (4 if k <= 4 * BLK else 8))
        # TSH-floor staging gate.  The CUDA form is a grid-uniform RUNTIME
        # gate (gridDim.y > 15 && k <= 1024 && (n >> 2) <= 32768); here it
        # is a compile-time key -- per-launch semantics are identical
        # because the gate is uniform over the grid.
        tshg = bool(SPLIT) and b > 15 and k <= 1024 and (n >> 2) <= 32768
        return {
            "kernel": "main",
            "tpl": (BLK, U, MINB, SNB, kpt, SPLIT, tshg),
            # SCAP_/CMP_ are dead ABI-parity args: gvr_main never reads them
            # (it recomputes them as constexprs).
            "rt": {
                "n": n,
                "npad": npad,
                "k": k,  # full ABI
                "SCAP_": SCAP,
                "CMP_": CMP,
                "R": R,
                "SMP": SMP,
                "TGT": TGT,
                "Q": Q,
                "SS2": SS2,
                "TGT2": TGT2,
            },
            "grid": (R, b),
            "cluster": 1,
            "block": BLK,
            "smem": smem_main,
            "ws": True,
        }

    if big:
        per = Q >> 10
        U = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
        return _main(1024, 1, U, R > 1)  # SPLIT iff R>1
    if wide_slab:
        return _main(512, 2, 8, False)
    return _main(256, 4, 8, False)


def _route_override_16bit(
    b: int,
    n: int,
    npad: int,
    k: int,
    kernel: str,
    dtype: torch.dtype,
    num_sms: int = 148,
    sm_version: int = 100,
    *,
    device_index: int | None = None,
) -> dict | None:
    """Shape-specific 16-bit plan that replaces the table plan of family ``kernel``; None keeps it.

    Some streaming and reg_clus shapes become reg_clus plans (``ab`` requests the bits-domain
    window) and some main and register shapes become register plans.
    """
    bf16 = dtype is not torch.float16
    if kernel in ("main", "clus", "reg_clus"):
        cluster = None
        if k == 2048 and 131000 < n <= 131100 and 16 <= b <= 32:
            cluster = (4, 4, False)
        elif k == 2048 and 163000 < n <= 164000 and b == 8:
            cluster = (4, 8, False)
        elif bf16 and k in (512, 1024) and 131000 < n <= 131100 and b == 16:
            # needs the single-code window: linear bins lose on this geometry
            cluster = (4, 4, True)
        if cluster is not None and cluster_fits(
            cluster[1], b, num_sms, sm_version, device_index=device_index
        ):
            vpt, cs, window = cluster
            return {
                "kernel": "reg_clus",
                "tpl": (BLKC, vpt, cs, k),
                "rt": {"n": n, "npad": npad, "k": k},
                "grid": (cs, b),
                "cluster": cs,
                "ab": window,
                "block": BLKC,
                "smem": (3 * NB + 2 * CMPC) * 4,
                "ws": False,
            }
    tpl = None
    if dtype is torch.bfloat16 and kernel == "main" and k == 2048 and n <= 16416:
        vectors = max(1, (max(0, n - 32) + 2047) // 2048)
        tpl = (512, vectors, 2, 4, True, False, False, 1024)
    elif bf16 and kernel == "main" and k == 1024 and 8190 < n <= 8200 and 512 <= b <= 1024:
        tpl = (256, 8, 4, 4, True, False, False, 1024)  # the FP32 register plan
    elif kernel in ("reg", "regimg") and 4098 < n <= 4100 and b <= 128:
        # 512 threads x 8 elements: half the per-warp fixed work of 1024 x 4
        if k == 1024:
            tpl = (512, 2, 2, 1, True, True, False, 1024)
        elif k == 512:
            tpl = (512, 2, 2, 1, True, False, False, 1024)
    if tpl is None:
        return None
    cmp = n if tpl[5] else min(n, 2560)
    pk16 = npad <= 65536 and n <= 65536 and b > 15
    return {
        "kernel": "reg",
        "tpl": tpl,
        "rt": {"n": n, "npad": npad, "k": k, "CMP": cmp, "IMGOFF": tpl[7], "QC": 160},
        "grid": (b, 1),
        "cluster": 1,
        "block": tpl[0],
        "smem": (tpl[7] + (cmp if pk16 else 2 * cmp)) * 4,
        "pk16": pk16,
        "ws": False,
    }


def _clus_plan_bf16(
    b: int, n: int, npad: int, k: int, R: int, wave: int = _BLACKWELL_WAVE_SMS
) -> dict:
    big = b * R <= wave
    scap = 8192 if big else 4096
    cmp_ = (4096 if k > 1024 else 2048) if big else 1024
    aim = 2 * k if big else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
    r_ = int(0.5 + math.sqrt(float(6 * n)))
    if r_ > aim:
        aim = r_
    amin = (7 * k) // 2
    if aim < amin:
        aim = amin
    if aim > (scap >> 1):
        aim = scap >> 1
    n4s = n >> 2
    sel = min(max(16 * n // aim, 256), n // 2)
    quads = max(sel >> 4, 1)
    quarter = max(n4s >> 2, 1)
    ss2 = max(quarter // min(quads, quarter), 1)
    smp = max(quarter // ss2, 1)
    tgt = max((aim * (smp * 16)) // n, 1)
    tgt2 = max((k * (smp * 16)) // n, 1)
    q_ = (n4s + R - 1) // R
    per = q_ >> 10
    u_ = 8 if per >= 8 else (4 if per >= 4 else (2 if per >= 2 else 1))
    if R == 3:
        u_ = _even_chunk_u(n4s, u_)
    return {
        "kernel": "clus",
        "tpl": (1024, u_, 1, SNB, R),
        "rt": {
            "n": n,
            "npad": npad,
            "k": k,
            "SCAP": scap,
            "CMP": cmp_,
            "SMP": smp,
            "TGT": tgt,
            "Q": q_,
            "SS2": ss2,
            "TGT2": tgt2,
        },
        "grid": (R, b),
        "cluster": R,
        "block": 1024,
        "smem": SNB * 8 + (scap + 4) * 8 + cmp_ * 8,
        "ws": False,
    }


def _route_16bit(
    b: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int = 148,
    sm_version: int = 100,
    dtype: torch.dtype = torch.bfloat16,
    *,
    device_index: int | None = None,
) -> dict[str, object]:
    """Dispatch plan for 16-bit logits; ``dtype`` is bfloat16 or float16.

    A few FP16 shapes return their own plan before the table is read. Otherwise the plan starts from
    ``_route_table_16bit``; shape-specific 16-bit plans, including ``_route_override_16bit``,
    replace it, and the remaining 16-bit adjustments (16-byte-vector U halving, register capacity
    fitting, histogram bin counts) edit it in place. Rules that differ by dtype test ``dtype``.
    """
    wave = wave_sms(num_sms, sm_version)
    if (
        dtype is torch.float16
        and k == 2048
        and 32768 < n <= 32768 + 64
        and 32 < b <= 64
        and cluster_fits(2, b, num_sms, sm_version, device_index=device_index)
    ):
        return {
            "kernel": "reg_clus",
            "tpl": (BLKC, 2, 2, k),
            "rt": {"n": n, "npad": npad, "k": k},
            "grid": (2, b),
            "cluster": 2,
            "block": BLKC,
            "smem": (3 * NB + 2 * CMPC) * 4,
            "ws": False,
        }
    if (
        dtype is torch.float16
        and k == 2048
        and 163000 < n <= 164000
        and b <= 8
        and cluster_fits(10, b, num_sms, sm_version, device_index=device_index)
    ):
        return {
            "kernel": "reg_clus",
            "tpl": (BLKC, 2, 10, k),
            "rt": {"n": n, "npad": npad, "k": k},
            "grid": (10, b),
            "cluster": 10,
            "block": BLKC,
            "smem": (3 * NB + 2 * CMPC) * 4,
            "ws": False,
        }
    if dtype is torch.float16 and k == 2048 and 16384 < n <= 16448 and b <= wave:
        cmp_r = n
        tpl = (512, 8, 1, 4, True, False, False, 1024)
        return {
            "kernel": "reg",
            "tpl": tpl,
            "rt": {"n": n, "npad": npad, "k": k, "CMP": cmp_r, "IMGOFF": 1024, "QC": 160},
            "grid": (b, 1),
            "cluster": 1,
            "block": 512,
            "smem": (1024 + 2 * cmp_r) * 4,
            "pk16": False,
            "ws": False,
        }
    plan = _route_table_16bit(b, n, npad, k, num_sms, sm_version, device_index=device_index)
    if dtype is torch.bfloat16:
        if (
            plan["kernel"] == "main"
            and plan["tpl"][5]
            and k in (512, 1024)
            and n >= 196608
            and b == 8
            and cluster_fits(8, b, num_sms, sm_version, device_index=device_index)
        ):
            return _halve_u_streaming_16bit(_clus_plan_bf16(b, n, npad, k, 8, wave), b, n, k)
        if (
            (
                b == 16
                and ((k == 512 and n >= 196608) or (k in (512, 1024) and 131070 < n <= 131080))
            )
            or (b in (8, 16) and k == 1024 and n >= 196608)
        ) and cluster_fits(4, b, num_sms, sm_version, device_index=device_index):
            return _halve_u_streaming_16bit(_clus_plan_bf16(b, n, npad, k, 4, wave), b, n, k)
        if (
            k == 2048
            and b in (16, 32)
            and n >= 163000
            and cluster_fits(4, b, num_sms, sm_version, device_index=device_index)
        ):
            return _halve_u_streaming_16bit(_clus_plan_bf16(b, n, npad, k, 4, wave), b, n, k)
    override = _route_override_16bit(
        b, n, npad, k, plan["kernel"], dtype, num_sms, sm_version, device_index=device_index
    )
    if override is not None:
        return override
    if plan["kernel"] in ("reg", "regimg") and k == 512 and (n <= 1280) and (b > wave):
        plan["tpl"] = (256, 1, 8, 1, True, True, False, 512)
        plan["block"] = 256
    pk16 = npad <= 65536 and n <= 65536 and (b > 15)
    if plan["kernel"] == "main" and (not plan["tpl"][5]) and (b > wave):
        n4q = n >> 2
        if 1152 < n4q <= 3072 and (
            b <= 256
            or (k == 512 and b >= (512 if dtype is torch.bfloat16 else 1024))
            or k == 2048
            or (dtype is torch.float16 and k == 1024 and 8190 < n <= 8200)
        ):
            # 512-thread register plan (as route's N <= 12K rung) for the big-batch rows the 16-bit
            # table keeps on the main kernel; K=2048 takes it at every large batch (the main
            # kernel's block64 sampling pays off only on the K <= 1024 rows there)
            CMP = n if n < 2560 else 2560
            QC = 160  # route's register-plan rank gate
            CURE = not (n < 2 * k and b > wave)
            vptx = (n4q + 511) // 512
            kpt = 1 if k <= 512 else 2
            nbins = 2048 if n4q > 2048 else 1024  # FP32's NBSEL for the not-wide register plans
            DEGE = n <= 3 * k or n <= 4 * k + 64
            if DEGE:
                nbins = (
                    1024  # DEG plans: the bits-domain window depth (FP32 uses 1024 here as well)
                )
                if CMP < n:
                    CMP = n
            tpl = (512, vptx, 4 if k == 512 else 2, kpt, CURE, DEGE, False, nbins)
            if dtype is torch.bfloat16 and k == 512 and 2 * vptx <= 8:
                tpl = (256, 2 * vptx, 4, 2, CURE, DEGE, False, nbins)
            return {
                "kernel": "reg",
                "tpl": tpl,
                "rt": {"n": n, "npad": npad, "k": k, "CMP": CMP, "IMGOFF": 2 * NB, "QC": QC},
                "grid": (b, 1),
                "cluster": 1,
                "block": tpl[0],
                "smem": (tpl[7] + (CMP if pk16 else 2 * CMP)) * 4,
                "pk16": pk16,
                "ws": False,
            }
        if 1024 < n4q <= 1152:
            CMP = n if n < 2560 else 2560
            QC = 160  # route's register-plan rank gate
            CURE = not (n < 2 * k and b > wave)
            DEGE = n <= 3 * k or n <= 4 * k + 64
            if DEGE and CMP < n:
                CMP = n
            vptx = 4
            while vptx > 1 and (512 * (vptx // 2) >= n4q or 512 * (vptx // 2) * 4 + 512 >= n):
                vptx //= 2
            if DEGE:
                tpl = (
                    512,
                    vptx,
                    4,
                    1,
                    CURE,
                    True,
                    False,
                    1024,
                )  # 1024 bins: depth for the bits-domain window
            else:
                kpt = 1 if k <= 512 else 2
                tpl = (512, vptx, 4, kpt, CURE, False, False, 512)
            if b > 2 * wave and 2 * vptx <= 4 and (k <= 1024):
                tpl = (256, 2 * vptx, 8) + tuple(tpl[3:])
            return {
                "kernel": "reg",
                "tpl": tpl,
                "rt": {"n": n, "npad": npad, "k": k, "CMP": CMP, "IMGOFF": 2 * NB, "QC": QC},
                "grid": (b, 1),
                "cluster": 1,
                "block": tpl[0],
                "smem": (tpl[7] + (CMP if pk16 else 2 * CMP)) * 4,
                "pk16": pk16,
                "ws": False,
            }
    if (
        plan["kernel"] == "main"
        and b <= wave
        and (1024 * 4 * 4 + 1024 >= n)
        and (n >> 2 > 1152)
        and (not (b <= 2 and k > BLKC and (2 * BLKC * 8 + BLKC >= n)))
    ):
        n4q = n >> 2
        CMP = n if n < 2560 else 2560
        QC = 160  # route's register-plan rank gate
        CURE = not (n < 2 * k and b > wave)
        DEGE = n <= 3 * k or n <= 4 * k + 64
        if DEGE and CMP < n:
            CMP = n
        kpt = 1 if k <= 1024 else 2
        vptx = 4
        while vptx > 1 and (1024 * (vptx // 2) >= n4q or 1024 * (vptx // 2) * 4 + 1024 >= n):
            vptx //= 2
        tpl = (1024, vptx, 1, kpt, CURE, DEGE, False, 1024)
        return {
            "kernel": "reg",
            "tpl": tpl,
            "rt": {"n": n, "npad": npad, "k": k, "CMP": CMP, "IMGOFF": 2 * NB, "QC": QC},
            "grid": (b, 1),
            "cluster": 1,
            "block": tpl[0],
            "smem": (tpl[7] + (CMP if pk16 else 2 * CMP)) * 4,
            "pk16": pk16,
            "ws": False,
        }
    if plan["kernel"] == "main" and plan["tpl"][5] and (b <= 32) and (k <= 2 * BLKC):
        av = wave // (b if b > 0 else 1)
        amax = 1
        while amax << 1 <= av and amax < 16:
            amax <<= 1
        vsel = 0
        cs = 0
        if amax >= 2:
            for v in (1, 2):
                c = 1
                while c * BLKC * v * 8 + BLKC < n:
                    c <<= 1
                if c == 8 and b > 15:
                    continue
                if c == 16 and (b > 8 or v < 2):
                    continue
                if c >= 16 and n >= 131072 and (b >= 8):
                    continue
                if c <= amax and cluster_fits(c, b, num_sms, sm_version, device_index=device_index):
                    vsel = v
                    cs = c
                    break
                if dtype is torch.bfloat16 and v == 2 and 8 <= c <= amax:
                    # A Hopper GPU that does not co-schedule these clusters (H20: 8 rows of 8 CTAs,
                    # any 16-CTA cluster): K=2048 rows take twice the vectors on half the CTAs,
                    # K <= 1024 rows stream through 4-CTA clusters; both beat the split main slab
                    if k == 2048 and cluster_fits(
                        c // 2, b, num_sms, sm_version, device_index=device_index
                    ):
                        vsel = 4
                        cs = c // 2
                        break
                    if k <= 1024 and cluster_fits(
                        4, b, num_sms, sm_version, device_index=device_index
                    ):
                        return _halve_u_streaming_16bit(
                            _clus_plan_bf16(b, n, npad, k, 4, wave), b, n, k
                        )
        if vsel and cs >= 2:
            return {
                "kernel": "reg_clus",
                "tpl": (BLKC, vsel, cs, k),
                "rt": {"n": n, "npad": npad, "k": k},
                "grid": (cs, b),
                "cluster": cs,
                "block": BLKC,
                "smem": (3 * NB + 2 * CMPC) * 4,
                "ws": False,
            }
        if (
            k == 2048
            and n <= 262144
            and sm_version not in _BLACKWELL_SM_VERSIONS
            and not cluster_fits(4, b, num_sms, sm_version, device_index=device_index)
            and cluster_fits(2, b, num_sms, sm_version, device_index=device_index)
        ):
            # Hopper K=2048 rows whose 4-CTA clusters do not co-reside (32 rows) stream through
            # 3-CTA clusters where those co-reside, else 2-CTA ones; both beat the split main slab
            ranks = (
                3 if _three_cta_clusters(b, num_sms, sm_version, device_index=device_index) else 2
            )
            return _halve_u_streaming_16bit(_clus_plan_bf16(b, n, npad, k, ranks, wave), b, n, k)
    if plan["kernel"] in ("main", "clus"):
        plan = _halve_u_streaming_16bit(plan, b, n, k)
    elif plan["kernel"] == "reg_clus":
        av = wave // (b if b > 0 else 1)
        amax = 1
        while amax << 1 <= av and amax < 8:
            amax <<= 1
        vsel = 0
        cs = 0
        if amax >= 2:
            for v in (1, 2, 4):
                c = 1
                while c * BLKC * v * 8 + BLKC < n:
                    c <<= 1
                if c == 8 and b > 15:
                    continue
                if c <= amax and cluster_fits(c, b, num_sms, sm_version, device_index=device_index):
                    vsel = v
                    cs = c
                    break
        if vsel and cs >= 2:
            plan["tpl"] = (BLKC, vsel, cs, k)
            plan["grid"] = (cs, b)
            plan["cluster"] = cs
        else:
            plan = _halve_u_16bit(plan)
    elif plan["kernel"] in ("reg", "regimg"):
        tpl = list(plan["tpl"])
        n4r = n >> 2
        while tpl[1] > 1 and (
            tpl[0] * (tpl[1] // 2) >= n4r or tpl[0] * (tpl[1] // 2) * 4 + tpl[0] >= n
        ):
            tpl[1] //= 2
        target_nbh = 512 if tpl[0] == 512 else 1024
        keep_fp32_bins = (
            k >= 1024
            and tpl[0] == 1024
            and (n >> 2) > 512
            and b <= num_sms
            and tpl[7] >= 2048
            and not tpl[5]
        )
        if keep_fp32_bins:
            tpl[2] = 1  # MINB 1 with FP32's 2048 bins
        elif tpl[7] > target_nbh:
            tpl[7] = target_nbh
        if (
            (
                b > 2 * wave
                or (dtype is torch.bfloat16 and b > wave and not (k == 1024 and tpl[1] == 2))
            )
            and k <= 1024
            and (tpl[0] == 512)
            and (tpl[2] == 4)
            and (tpl[1] <= 2)
        ):
            tpl[0] = 256
            tpl[1] *= 2
            tpl[2] = 8
            if tpl[1] <= 2 and k > 512:
                tpl[7] = 256
            plan["block"] = 256
        if (
            tpl[5] and tpl[7] < 1024
        ):  # DEG rows keep 1024 bins after the remap (bits-domain window depth)
            tpl[7] = 1024
        if (
            dtype is torch.float16
            and plan["kernel"] == "reg"
            and b > num_sms
            and k == 1024
            and 8190 < n <= 8200
            and b <= 2 * num_sms
            and tpl[7] < 1024
        ):
            tpl[7] = 1024
        plan["tpl"] = tuple(tpl)
        if pk16 and plan["kernel"] == "reg":
            plan["smem"] = (tpl[7] + plan["rt"]["CMP"]) * 4
            plan["pk16"] = True
        else:
            plan["smem"] = (tpl[7] + 2 * plan["rt"]["CMP"]) * 4
        if (
            dtype is torch.float16
            and plan["kernel"] == "reg"
            and k == 512
            and 4096 < n <= 4160
            and not plan["tpl"][5]
            and plan["tpl"][7] < 1024
        ):
            tpl = list(plan["tpl"])
            tpl[7] = 1024
            plan["tpl"] = tuple(tpl)
            plan["rt"]["IMGOFF"] = 1024
            cmp_w = plan["rt"]["CMP"] if plan.get("pk16", False) else 2 * plan["rt"]["CMP"]
            plan["smem"] = (1024 + cmp_w) * 4
        if (
            dtype is torch.float16
            and plan["kernel"] == "reg"
            and tuple(plan["tpl"]) == (512, 1, 4, 1, True, True, False, 1024)
            and plan.get("pk16", False)
            and b <= num_sms
        ):
            plan["tpl"] = (512, 1, 4, 1, True, True, False, 2048)
            plan["rt"]["IMGOFF"] = 2048
            plan["smem"] += 4 * 1024
    return plan


def _route_streaming_16bit(
    b: int,
    n: int,
    npad: int,
    k: int,
    force_main: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    num_sms: int = 148,
    sm_version: int = 100,
    *,
    wave_budget: int | None = None,
    device_index: int | None = None,
) -> dict[str, object]:
    """16-bit form of ``route_streaming``.

    Adjusts the FP32 streaming plan's block size, split count, vector width and U for 16-bit
    vectors; ``dtype`` only marks the BF16 batches that read their survivors from registers
    (``_regsel_rows``), which picks their slab. A 16-byte tile spans BLK*8 elements and cannot
    shrink below U == 1, so for K != 2048 a split main plan at U == 1 (n >= 16384, b*R < wave)
    whose chunk fills less than 3/4 of that tile takes the 8-byte-vector engine (``vec4``: FP32
    tile geometry, all threads active).
    """
    wave = wave_sms(num_sms, sm_version) if wave_budget is None else wave_budget
    regsel = _regsel_rows(dtype, b, num_sms)
    plan = route_streaming(
        b,
        n,
        npad,
        k,
        force_main,
        num_sms,
        sm_version,
        regsel,
        dtype is torch.float16,
        wave_budget=wave,
        device_index=device_index,
    )
    if plan["kernel"] in ("main", "clus"):
        tpl = plan["tpl"]
        if (
            plan["kernel"] == "main"
            and tpl[5]
            and (int(tpl[0]) == 1024)
            and (int(tpl[1]) == 1)
            and (n >= 65536)
            and (k <= 2048)
        ):
            r512 = ((n >> 2) + 511) // 512
            kpt = 1 if k <= 512 else 2 if k <= 1024 else 4
            g1_ok = k < 1024 or _degen_gate_ok(int(tpl[0]), int(tpl[4]), 512, kpt)
            if r512 > int(plan["rt"]["R"]) and b * r512 <= wave and g1_ok:
                tpl = (512, 1, 1, tpl[3], kpt, True, tpl[6])
                plan["tpl"] = tpl
                plan["grid"] = (r512, b)
                plan["block"] = 512
                plan["rt"]["R"] = r512
                plan["rt"]["Q"] = ((n >> 2) + r512 - 1) // r512
        if (
            plan["kernel"] == "main"
            and tpl[5]
            and (b <= 32)
            and (k <= 1024)
            and (int(tpl[1]) == 1)
            and ("rt" in plan)
            and (int(plan["rt"].get("R", 1)) > 1)
            and (b * int(plan["rt"].get("R", 1)) >= wave)
            and ((n + int(plan["rt"]["R"]) - 1) // int(plan["rt"]["R"]) < 6144)
        ):
            r1_8 = max(wave // b, 1)
            r2_8 = max(((n >> 3) + 1023) // 1024, 1)
            r_n8 = max(min(r1_8, r2_8), 1)
            if r_n8 > 1 and r_n8 != int(plan["rt"]["R"]):
                q8 = ((n >> 3) + r_n8 - 1) // r_n8
                per8 = q8 >> 10
                u8 = 8 if per8 >= 8 else 4 if per8 >= 4 else 2 if per8 >= 2 else 1
                if u8 > 4:
                    u8 = 4
                kpt8 = 1 if k <= 1024 else 2 if k <= 2048 else 4 if k <= 4096 else 8
                tshg8 = b > 15 and k <= 1024 and (n >> 2 <= 32768)
                plan["tpl"] = (1024, u8, 1, tpl[3], kpt8, True, tshg8)
                plan["rt"]["R"] = r_n8
                plan["rt"]["Q"] = ((n >> 2) + r_n8 - 1) // r_n8
                plan["grid"] = (r_n8, b)
                return plan
        if (
            plan["kernel"] == "main"
            and tpl[5]
            and (int(tpl[1]) == 1)
            and (n >= 16384)
            and ("rt" in plan)
            and (int(plan["rt"].get("R", 1)) > 1)
            and (b * int(plan["rt"].get("R", 1)) < wave)
        ):
            r_const = int(plan["rt"]["R"])
            chunk = (n + r_const - 1) // r_const
            if (
                k != 2048 and chunk < int(tpl[0]) * 8 * 3 // 4
            ):  # K=2048 keeps the 16-byte loads and the dense window
                plan["vec4"] = True
                return plan
        if plan["kernel"] == "main" and (not tpl[5]) and (int(tpl[1]) == 4):
            blk = int(tpl[0])
            rolls_full = -(-n // (blk * 4 * 8))
            rolls_half = -(-n // (blk * 2 * 8))
            if rolls_full < rolls_half:
                return plan
        if plan["kernel"] == "main" and tpl[5] and (int(tpl[1]) == 4) and ("rt" in plan):
            r_c = int(plan["rt"].get("R", 1))
            chunk = (n + r_c - 1) // r_c
            rolls_full_s = -(-chunk // (int(tpl[0]) * 4 * 8))
            rolls_half_s = -(-chunk // (int(tpl[0]) * 2 * 8))
            if rolls_full_s < rolls_half_s:
                return plan
        plan = _halve_u_streaming_16bit(plan, b, n, k)
        tpl = plan["tpl"]
        if plan["kernel"] == "main" and tpl[5] and (int(tpl[0]) == 1024) and (int(tpl[1]) < 4):
            r_const = int(plan["rt"]["R"])
            r_pow2 = 1 << r_const.bit_length() - 1
            u_const = int(tpl[1])
            u_pow2 = min(2 * u_const, 4)
            chunk_now = (n + r_const - 1) // r_const
            chunk_pow2 = (n + r_pow2 - 1) // r_pow2
            rolls_now = (chunk_now + 1024 * u_const * 8 - 1) // (1024 * u_const * 8)
            rolls_pow2 = (chunk_pow2 + 1024 * u_pow2 * 8 - 1) // (1024 * u_pow2 * 8)
            min_ctas = (128 * wave + 147) // 148 if is_rubin_sm(sm_version) else 128
            enough_ctas = b * r_pow2 >= min_ctas
            if r_pow2 < r_const and enough_ctas and rolls_pow2 < rolls_now:
                plan["tpl"] = (tpl[0], u_pow2) + tuple(tpl[2:])
                plan["rt"]["R"] = r_pow2
                plan["rt"]["Q"] = ((n >> 2) + r_pow2 - 1) // r_pow2
                plan["grid"] = (r_pow2, b)
    return plan


# Native 16-bit logits dtypes and the device-module dtype tags.
_DTYPES_16BIT = (torch.bfloat16, torch.float16)
_DTYPE_TAG = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}

# Code-radix switches (16-bit only; FP32 never reads them). The code-radix kernels find the exact
# K-th 16-bit code with 8-bit-digit histogram passes over the packed halfwords and emit by a counted
# cut. Clearing _REG_CODE_RADIX_16BIT turns them off for every plan; _REG_CODE_RADIX_FORCE is a test
# hook (None: the routing rules, True / False: force on / off).
_REG_CODE_RADIX_16BIT = True
_REG_CODE_RADIX_FORCE = None


# Launcher caches, one per logits dtype. FP32 key: (rows, npad, k, n_env, next_n, cr, packed
# device profile[, det]); the 16-bit keys insert the device index before the profile (cold
# compilation runs on that device). No key holds the code-radix switches; clear the 16-bit
# caches after changing them.
_VARLEN_CACHE = {}
_VARLEN_CACHE_BF16: dict[tuple[int, ...], tuple] = {}
_VARLEN_CACHE_FP16: dict[tuple[int, ...], tuple] = {}
_COMPILE_LOCK_16BIT = threading.RLock()


def _varlen_cache_for(dtype: torch.dtype) -> dict:
    """Launcher cache of one logits dtype; read from the module globals at call time (tests patch them)."""
    if dtype is torch.bfloat16:
        return _VARLEN_CACHE_BF16
    if dtype is torch.float16:
        return _VARLEN_CACHE_FP16
    return _VARLEN_CACHE


# With wide_cta_rows (caller opt-in), varlen decode batches of this many rows can run the
# non-split gvr_main as one 1,024-thread CTA per row: twice the loads in flight per row.
# Rubin's shorter envelopes retain the sampling slab. Same exact Top-K.
_WIDE_CTA_ROWS = (149, 296)


def _varlen_key_flags(det: bool, wide_cta_rows: bool, pdl: bool = False, r_cap: int = 0) -> tuple:
    """``_VARLEN_CACHE`` key suffix of the opt-in launch flags (empty for the default launch)."""
    return (
        ((True,) if det else ())
        + (("wide_cta_rows",) if wide_cta_rows else ())
        + (("pdl",) if pdl else ())
        + ((("r_cap", r_cap),) if r_cap else ())
    )


# ---- prefill launcher cache ------------------------------------------------
# Prefill forces R==1 (route_streaming gives R>1 only for b <= wave / 2). The compiled
# launcher depends only on the row tier, k, the envelope bucket, the dtype, (16-bit
# tier 2) whether npad fits 16-bit indices and the device wave budget — never on the
# exact row count or npad — so the cache stays bounded on a long-running server.
_PREFILL_CACHE = {}
_PREFILL_ROW_SLAB = 32768  # gridDim.y <= 65535; slab so keys stay bounded
# The tier-0 plan is the BLK=1024 non-split slab, whose compile-time pair-sample
# gate is n > 16384, so under an envelope <= 16384 every row runs the unsampled
# path. The tier-1 BLK=512 plan samples above its own gate (4096 for k <= 1024,
# 8192 for k > 1024); launches of at most ``wave`` rows take it when the envelope is above
# that gate by a margin (just above the gate the freshly sampling BLK=512 plan
# is slower than the unsampled BLK=1024 plan for b >= 32) and at most 16384
# (above that the BLK=1024 plan samples too and is the better slab).
_PREFILL_T1_MARGIN = 256
_PREFILL_T1_MAX = 16384
# 16-bit tier-2 (BLK=256) engines stage code16 << 16 | idx16 words (GvrMainKernel v16)
# when the row stride fits 16-bit indices; wider rows keep the 32-bit staging.
_PREFILL_V16_MAX_NPAD = 65536
# Row stride slack over the column count that warmup_prefill assumes when it has no
# row_stride (DeepGEMM prefill rows add 256 columns and a 1 KiB alignment).
_PREFILL_ROW_PAD = 1024


def _prefill_scpb_tier1(k: int) -> int:
    return 8192 if k > 1024 else 4096


def _prefill_tier_rows(wave: int) -> tuple[int, int, int]:
    """Representative row counts of the prefill tiers (rows <= wave, <= 2 * wave, above)."""
    return (wave // 2 + 1, wave + 1, 2 * wave + 1)


def _prefill_tier(rows: int, n_env: int, k: int, wave: int = _BLACKWELL_WAVE_SMS) -> int:
    tier = 0 if rows <= wave else 1 if rows <= 2 * wave else 2
    if tier == 0 and _prefill_scpb_tier1(k) + _PREFILL_T1_MARGIN < n_env <= _PREFILL_T1_MAX:
        tier = 1
    return tier


def _prefill_bucket(n_env: int) -> int:
    # pow2-quantize the envelope so a growing envelope reuses one plan; cap at
    # 32768 because U=8 for every n>=32768 on the tier-0 arm.
    return min(1 << max(int(n_env) - 1, 1).bit_length(), 32768)


def _prefill_v16(tier: int, dtype: torch.dtype, npad: int) -> bool:
    return dtype in _DTYPES_16BIT and tier == 2 and npad <= _PREFILL_V16_MAX_NPAD


def _prefill_cache_key(
    tier: int,
    k: int,
    n_bucket: int,
    dtype_tag: str = "f32",
    det: bool = False,
    v16: bool = False,
    wave: int = _BLACKWELL_WAVE_SMS,
):
    # tiers 1/2 fix U, so the bucket does not change their engine — collapse it
    # to one key so warmup covers them with a single launch.
    return (
        (tier, k, n_bucket if tier == 0 else 0, dtype_tag)
        + ((True,) if det else ())
        + (("v16",) if v16 else ())
        + ((("wave", wave),) if wave != _BLACKWELL_WAVE_SMS else ())
    )


def _prefill_launcher(
    tier: int,
    k: int,
    n_bucket: int,
    dtype: torch.dtype = torch.float32,
    det: bool = False,
    v16: bool = False,
    num_sms: int = 148,
    sm_version: int = 100,
) -> tuple:
    """Prefill plan + compiled launcher: ``_varlen_launcher``'s main branch with
    r_const=1, split=False and the prefill compile flag. SCAP_/CMP_ are envelope
    upper bounds; npad is filled per call in ``run_prefill``. The 16-bit dtypes
    (bfloat16, float16) take the 16-bit streaming plan (halved per-thread vector
    batch, 16-byte x8 loads) and the 16-bit r_const == 1 tuning scalars of
    ``_varlen_launcher`` without its decode-only BF16 aim_base rungs; ``v16``
    (``_prefill_v16``) adds the code16|idx16 staging to their BLK=256 engine."""
    low = dtype in _DTYPES_16BIT
    if low and det:
        raise RuntimeError("deterministic mode requires float32 logits")
    wave = _prefill_wave_sms(num_sms, sm_version)
    key = _prefill_cache_key(tier, k, n_bucket, _DTYPE_TAG[dtype], det, v16, wave)
    hit = _PREFILL_CACHE.get(key)
    if hit is not None:
        return hit
    b_route = _prefill_tier_rows(wave)[tier]
    n_route = max(n_bucket, k + 1)
    if low:
        plan = _route_streaming_16bit(
            b_route,
            n_route,
            n_route,
            k,
            True,
            dtype,
            num_sms,
            sm_version,
            wave_budget=wave,
        )
    else:
        plan = route_streaming(
            b_route, n_route, n_route, k, True, num_sms, sm_version, wave_budget=wave
        )
    if plan["kernel"] != "main":
        raise RuntimeError(f"prefill route did not land on gvr_main: {plan['kernel']}")
    rt = plan["rt"]
    if rt["R"] != 1:
        raise RuntimeError(f"prefill requires R==1 (got {rt['R']})")
    tpl = tuple(plan["tpl"])
    if v16 and (not low or int(tpl[0]) >= 512 or tpl[5]):
        raise RuntimeError(f"v16 staging needs a 16-bit BLK=256 non-split plan, got {tpl}")
    dev = _device()
    fn = dev.get_compiled(
        tpl[:6] + (False,) + (1, 0, 1),
        hint_free=True,
        prefill=True,
        det=det,
        fused_k=k,
        **({"dtype": _DTYPE_TAG[dtype]} if low else {}),
        **({"v16": True} if v16 else {}),
    )
    big = tier == 0
    if low:
        # r_const==1 branch of the 16-bit _varlen_launcher tuning scalars, without its
        # decode-only BF16 aim_base rungs (the prefill envelope is <= 32768, so the
        # n_env >= 131072 aim rung never applies)
        unsplit_aim = 3 * k // 2 if k == 1024 else 2 * k
        aim_base = unsplit_aim if big else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
        amin = 2 * k if k > 1024 else (7 * k) // 2
    else:
        # r_const==1 branch of the _varlen_launcher tuning scalars
        aim_base = (
            (4 * k if k >= 1024 else 2 * k)
            if big
            else ((11 * k) // 8 if k >= 1024 else (3 * k) // 2)
        )
        amin = (7 * k) // 2
    sfac = 64 if k >= 1024 else 32
    sd_en = 1 if (k > 1024 and not big) else 0
    tail = (aim_base, sfac, amin, sd_en, 0)  # tsh_en=0 (split=False)
    lc = ("main", fn, (rt["SCAP_"], rt["CMP_"]), tail)
    _PREFILL_CACHE[key] = lc
    return lc


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def _main_env_samples(n, k, aim_base, sfac, amin, sd_en, scpb, r_const):
    """Sampling schedule the main kernel derives for a row of exactly n valid columns."""
    x6 = 6 * n
    ri = math.isqrt(x6)
    r6 = ri + 1 if x6 - ri * ri > ri else ri
    aim = max(aim_base, r6)
    if r_const > 1:
        aim = max(aim, amin)
    aim = min(aim, scpb >> 1)
    aim = max(aim, k)
    n4w = n >> 2
    gate = n > scpb or (sd_en != 0 and 2 * k < n <= scpb)
    if n4w < 4 or not gate:
        return 0, 0, 1, 0
    sel = int(_f32(_f32(sfac * n) * _f32(1.0 / _f32(aim))))
    sel = min(max(sel, 256), n >> 1)
    half = max(n4w >> 1, 1)
    pairs = min(max(sel >> 3, 1), half)
    ss2 = max(int(_f32(_f32(half) * _f32(1.0 / _f32(pairs)))), 1)
    smp = int(_f32(_f32(half) * _f32(1.0 / _f32(ss2))))
    if smp * ss2 > half:
        smp -= 1
    smp = max(smp, 1)
    rn = _f32(1.0 / _f32(n))
    smp8f = _f32(smp * 8.0)
    tgt = max(int(_f32(_f32(_f32(aim) * smp8f) * rn)), 1)
    tgt2 = max(int(_f32(_f32(_f32(k) * smp8f) * rn)), 1)
    return smp, tgt, ss2, tgt2


def _clus_env_samples(n, k, cs, num_rows, scap, floor, wave=_BLACKWELL_WAVE_SMS):
    """Sampling schedule the clus kernel derives for a row of exactly n valid columns."""
    x6 = 6 * n
    ri = math.isqrt(x6)
    r6 = ri + 1 if x6 - ri * ri > ri else ri
    aim = 2 * k
    if num_rows * cs > wave:
        aim = (11 * k) >> 3 if k >= 1024 else (3 * k) >> 1
    aim = max(aim, r6)
    amin = 3 * k if cs == 2 else (7 * k) >> 1
    aim = max(aim, amin)
    aim = min(aim, scap >> 1)
    aim = max(aim, k)
    n4v = n >> 3
    sel = int(_f32(_f32(_f32(n) * (32.0 if cs == 2 else 16.0)) * _f32(1.0 / _f32(aim))))
    sel = max(sel, floor)
    sel = min(sel, n >> 1)
    quads = max(sel >> 4, 1)
    quarter = max(n4v >> 1, 1)
    quads = min(quads, quarter)
    ss2 = max(int(_f32(_f32(quarter) * _f32(1.0 / _f32(quads)))), 1)
    smp = int(_f32(_f32(quarter) * _f32(1.0 / _f32(ss2))))
    if smp * ss2 > quarter:
        smp -= 1
    smp = max(smp, 1)
    rn = _f32(1.0 / _f32(n))
    smp16f = _f32(smp * 16.0)
    tgt = max(int(_f32(_f32(_f32(aim) * smp16f) * rn)), 1)
    tgt2 = max(int(_f32(_f32(_f32(k) * smp16f) * rn)), 1)
    return smp, tgt, ss2, tgt2


def _reg_code_radix(
    k: int, n_kernel: int, num_rows: int, plan: dict, dtype=None, wave: int = _BLACKWELL_WAVE_SMS
) -> bool:
    """Code-radix choice for a 16-bit register plan, before the launcher's per-dtype overrides.

    ``_REG_CODE_RADIX_FORCE`` True forces it onto register plans with VPT <= 8; False, or clearing
    ``_REG_CODE_RADIX_16BIT``, turns it off. Otherwise FP16 first checks its own envelope windows,
    and both dtypes fall back to ``_reg_code_radix_base``.
    """
    if not _REG_CODE_RADIX_16BIT or _REG_CODE_RADIX_FORCE is False:
        return False
    if _REG_CODE_RADIX_FORCE is True:
        return plan["kernel"] in ("reg", "regimg") and plan["tpl"][1] <= 8
    if dtype is not torch.float16:
        return _reg_code_radix_base(k, n_kernel, num_rows, plan, wave)
    if (
        dtype is torch.float16
        and plan["kernel"] in ("reg", "regimg")
        and k in (512, 1024, 2048)
        and 1280 < n_kernel <= 8207
        and plan["tpl"][1] <= 8
        and plan["tpl"][7] >= 1024
        and not (k == 1024 and n_kernel <= 2 * k + 64 and num_rows <= wave)
    ):
        return True
    if (
        dtype is torch.float16
        and plan["kernel"] in ("reg", "regimg")
        and k == 1024
        and 16000 < n_kernel <= 16400
        and num_rows <= wave
        and plan["tpl"][1] <= 8
        and plan["tpl"][7] >= 1024
    ):
        return True
    if (
        dtype is torch.float16
        and plan["kernel"] in ("reg", "regimg")
        and k == 1024
        and 2048 < n_kernel <= 2 * k + 64
        and num_rows <= wave
        and plan["tpl"][1] <= 8
        and plan["tpl"][7] >= 1024
    ):
        return True
    if (
        dtype is torch.float16
        and plan["kernel"] == "reg"
        and k == 2048
        and 16384 < n_kernel <= 16448
        and num_rows <= wave
    ):
        return True
    if (
        dtype is torch.float16
        and plan["kernel"] in ("reg", "regimg")
        and k == 512
        and 16384 < n_kernel <= 16448
        and num_rows <= wave
        and plan["tpl"][1] <= 8
        and plan["tpl"][7] >= 1024
    ):
        return True
    return _reg_code_radix_base(k, n_kernel, num_rows, plan, wave)


def _reg_code_radix_base(
    k: int, n_kernel: int, num_rows: int, plan: dict, wave: int = _BLACKWELL_WAVE_SMS
) -> bool:
    """Base code-radix rule for a 16-bit register plan (geometry only, so capture-stable).

    True for K=512 rows with N <= 1280, or N <= 2051 at >= 512 rows, and for K=2048 rows with
    N <= 8207 at <= ``wave`` rows; False for other plans and while ``_REG_CODE_RADIX_16BIT`` is off.
    """
    if not _REG_CODE_RADIX_16BIT or plan["kernel"] not in ("reg", "regimg"):
        return False
    if k == 512:
        return n_kernel <= 1280 or (n_kernel <= 2051 and num_rows >= 512)
    return k == 2048 and num_rows <= wave and n_kernel <= 8207


def _main_samp_rounds_fp16(n, k, blk, kpt, split, r_const, aim_base, sfac, amin, sd_en):
    """FP16 main-kernel ``samp_rounds``: register sample-prefetch rounds for an n-column row.

    ceil(SMP / blk) of the pair-sample count the kernel derives, capped at 4; 0 when the row is
    unsampled or needs fewer than 2 rounds. A mismatch costs speed only: the kernel loads the
    remaining samples in its loop.
    """
    scap = _gvr_main_gate(blk, kpt, split)[0]
    x6 = 6 * n
    ri = math.isqrt(x6)
    r6 = ri + 1 if x6 - ri * ri > ri else ri
    aim = max(aim_base, r6)
    if r_const > 1 and aim < amin:
        aim = amin
    if aim > (scap >> 1):
        aim = scap >> 1
    if aim < k:
        aim = k
    n4w = n >> 2
    gate = n > scap or (sd_en and 2 * k < n <= scap)
    if n4w < 4 or not gate:
        return 0
    sel = min(max(int(sfac * n / aim), 256), n >> 1)
    pairs = min(max(sel >> 3, 1), max(n4w >> 1, 1))
    half = max(n4w >> 1, 1)
    ss2 = max(int(half / pairs), 1)
    smp = int(half / ss2)
    if smp * ss2 > half:
        smp -= 1
    rounds = -(-max(smp, 1) // blk)
    return min(rounds, 4) if rounds >= 2 else 0


def _code_radix_cluster_plans_fp16(
    k: int,
    n_kernel: int,
    num_rows: int,
    num_sms: int,
    sm_version: int = 100,
    *,
    device_index: int | None = None,
):
    """FP16 cluster code-radix geometries, preferred first.

    Each is ``(blk, vpt, cluster_size, candidate_list)``. Only envelopes just above 8K, 16K, 32K,
    64K and 128K, or just below 160K and 256K, have any; the choice depends on K and on how many
    rows fit the SMs (Hopper rows of 3-CTA clusters: ``_three_cta_clusters``).
    """
    reference_rows = num_rows
    if is_rubin_sm(sm_version):
        from tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_rubin_dispatch import (
            reference_batch_size,
        )

        reference_rows = reference_batch_size(num_rows, num_sms)

    def fits_half_wave(ranks: int, legacy_rows: int) -> bool:
        # A wide cluster trades parallel work within each row for fewer resident rows.
        if is_rubin_sm(sm_version):
            return 2 * num_rows * ranks <= num_sms
        return num_rows <= legacy_rows

    if 8192 < n_kernel <= 8192 + 64 and (
        (k == 512 and reference_rows <= 32) or (k == 2048 and reference_rows <= 2)
    ):
        yield (256, 2, 4, False)
    if k == 1024 and 8192 < n_kernel <= 8192 + 64:
        if num_rows * 4 <= num_sms:
            yield (256, 2, 4, False)
        if num_rows * 2 <= num_sms:
            yield (512, 2, 2, False)
    if 16384 < n_kernel <= 16384 + 512:
        if fits_half_wave(8, 8):
            yield (256, 2, 8, False)
        if num_rows * 4 <= num_sms:
            yield (512, 2, 4, False)
        if num_rows * 2 <= num_sms and k <= 1024:
            yield (512, 4, 2, False)
    if 32768 < n_kernel <= 32768 + 512:
        if fits_half_wave(8, 8):
            yield (512, 2, 8, False)
        if num_rows * 4 <= num_sms:
            yield (512, 4, 4, False)
        if k <= 1024 and num_rows * 2 <= num_sms:
            yield (512, 8, 2, True)
        if k == 2048 and _three_cta_clusters(
            num_rows, num_sms, sm_version, device_index=device_index
        ):
            yield (1024, 3, 3, True)
    if 65536 < n_kernel <= 65536 + 512:
        if fits_half_wave(8, 8) or (k == 2048 and reference_rows <= 18):
            yield (512, 4, 8, True)
        if num_rows * 4 <= num_sms:
            yield (512, 8, 4, True) if k <= 1024 else (1024, 4, 4, True)
        if reference_rows <= 64:
            yield (512, 8, 4, True)
        if k == 2048 and _three_cta_clusters(
            num_rows, num_sms, sm_version, device_index=device_index
        ):
            yield (1024, 6, 3, True)
        if num_rows * 2 <= num_sms:
            yield (1024, 8, 2, True)
    if 131072 < n_kernel <= 131072 + 512:
        if fits_half_wave(8, 8):
            yield (512, 8, 8, True)
        if num_rows * 4 <= num_sms:
            yield (1024, 8, 4, True)
    if 163840 - 128 < n_kernel <= 163840 and fits_half_wave(10, 8):
        yield (512, 8, 10, True)
    # On Rubin a 10-rank half wave can exceed the device's resident cluster capacity.
    if (
        k == 2048
        and 163840 - 128 < n_kernel <= 163840
        and fits_half_wave(6, 16)
        and (is_rubin_sm(sm_version) or num_rows > 8)
    ):
        yield (1024, 7, 6, True)
    if 163840 - 128 < n_kernel <= 163840 and num_rows * 5 <= num_sms and fits_half_wave(5, 16):
        yield (1024, 8, 5, True)
    if 262144 - 64 < n_kernel <= 262144 and fits_half_wave(16, 4):
        yield (512, 8, 16, True)
    if 262144 - 64 < n_kernel <= 262144 and fits_half_wave(8, 8):
        yield (1024, 8, 8, True)


def _code_radix_cluster_plan_fp16(
    k: int,
    n_kernel: int,
    num_rows: int,
    num_sms: int,
    sm_version: int = 100,
    *,
    device_index: int | None = None,
):
    """The first FP16 cluster code-radix geometry whose clusters run in one wave, or None."""
    return next(
        (
            plan
            for plan in _code_radix_cluster_plans_fp16(
                k, n_kernel, num_rows, num_sms, sm_version, device_index=device_index
            )
            if cluster_fits(plan[2], num_rows, num_sms, sm_version, device_index=device_index)
        ),
        None,
    )


def _row_window_16bit(blk: int, vpt: int, clus: int = 1) -> int:
    """Scores of a row a 16-bit register plan classifies: ``clus * blk * vpt`` four-score vectors
    and a scalar tail of at most ``blk`` scores (threads ``tid < tail`` of the last CTA)."""
    return 4 * clus * blk * vpt + blk


def _fit_row_window_16bit(
    blk: int, vpt: int, minb: int, n: int, clus: int = 1
) -> tuple[int, int, int]:
    """``(blk, vpt, minb)`` whose row window holds ``n`` scores; unchanged when it already does.

    Plans with several CTAs per SM (``minb`` > 1) keep BLK and take the smallest covering VPT up
    to 8. Others double BLK and halve VPT and MINB (same vector batch, more warps per CTA) while
    VPT is even and BLK < 1024, then take the smallest covering VPT.
    """
    if _row_window_16bit(blk, vpt, clus) >= n:
        return blk, vpt, minb
    covering_vpt = -(-(n - blk) // (4 * clus * blk))
    if minb > 1 and covering_vpt <= 8:
        return blk, covering_vpt, minb
    while _row_window_16bit(blk, vpt, clus) < n and blk < 1024 and vpt % 2 == 0:
        blk, vpt, minb = 2 * blk, vpt // 2, max(minb // 2, 1)
    if _row_window_16bit(blk, vpt, clus) < n:
        vpt = -(-(n - blk) // (4 * clus * blk))
    return blk, vpt, minb


def _tallws_launcher(
    num_rows: int,
    npad: int,
    k: int,
    next_n: int,
    cr_shift: int,
    num_sms: int,
    dtype: torch.dtype,
    *,
    rubin_reservations: bool = False,
) -> tuple:
    """Tall-batch engine launcher in the main-family ABI ``fn(logits, pre_idx, out, ws, *pre,
    kv_lens, *tail)`` with ``pre`` = (grid, npad, rows, aim_base, sfac, sd_en): one persistent
    launch of ``grid_of(rows, num_sms)`` CTAs with the sampling ladder of K, which reads neither
    the hints nor the workspace."""
    tall = _tallws()
    fn = tall.get_compiled__tallws(
        _DTYPE_TAG[dtype],
        k,
        next_n=next_n,
        cr_shift=cr_shift,
        rubin_reservations=rubin_reservations,
    )

    def launch(logits, pre_idx, out, workspace, grid, npad_, rows, aim_base, sfac, sd_en, kv_lens):
        fn(logits, out, kv_lens, grid, npad_, rows, aim_base, sfac, sd_en)

    pre = (tall.grid_of(num_rows, num_sms), npad, num_rows, *tall.WS_LADDER[k])
    return ("tallws", launch, pre, ())


# Minimum FP32 row length for SM103 clustered-streaming DSMEM histogram push + fused merge.
# Clusters of >= 4 CTAs on SM103 only enter the streaming clus family above 65,536 elements
# (shorter rows stay in reg / reg_clus), while 2-CTA clusters keep the default merge.
_SM103_FP32_CLUS_PUSH_FUSED_MIN_N = 65536


def _sm103_fp32_clus_push_fused(
    n_kernel: int,
    k: int,
    cluster_size: int,
    sm_version: int,
    dtype: torch.dtype,
    det: bool,
) -> bool:
    """Whether an SM103 FP32 clustered-streaming launch enables DSMEM push + fused merge."""
    return (
        sm_version == 103
        and dtype is torch.float32
        and not det
        and k <= 1024
        and cluster_size >= 4
        and n_kernel > _SM103_FP32_CLUS_PUSH_FUSED_MIN_N
    )


def _route_fp32_varlen(
    num_rows: int,
    n: int,
    npad: int,
    k: int,
    num_sms: int,
    sm_version: int,
    *,
    det: bool = False,
    r_cap: int = 0,
    device_index: int | None = None,
    use_rubin_tuning: bool = True,
) -> dict:
    """Apply Rubin tuning to FP32 variable-length dispatch."""
    if not is_rubin_sm(sm_version):
        return route(
            num_rows,
            n,
            npad,
            k,
            num_sms,
            sm_version,
            det=det,
            r_cap=r_cap,
            device_index=device_index,
        )
    from tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_rubin_dispatch import (
        fit_streaming_wave,
        make_plan,
        select_tuning,
    )

    tuned = use_rubin_tuning and not det and not r_cap and k in (512, 1024, 2048)
    tuning = (
        select_tuning(num_rows, n, k, num_sms, sm_version, device_index=device_index)
        if tuned
        else None
    )
    args = (num_rows, n, npad, k, num_sms, route, route_streaming, route_dynamic)
    plan = (
        make_plan(tuning, *args, device_index=device_index)
        if tuning
        else route(
            num_rows,
            n,
            npad,
            k,
            num_sms,
            sm_version,
            det=det,
            r_cap=r_cap,
            device_index=device_index,
        )
    )
    if not cluster_fits(plan["cluster"], num_rows, num_sms, sm_version, device_index=device_index):
        plan = route_streaming(
            num_rows, n, npad, k, True, num_sms, sm_version, r_cap=r_cap, device_index=device_index
        )
    if not tuned:
        return plan
    fit = fit_streaming_wave(plan, num_rows, n, num_sms, device_index=device_index)
    if fit is None:
        return plan
    fitted = make_plan(fit, *args, device_index=device_index)
    if fit.family == "main":
        fitted["_rubin_options"] = plan.get("_rubin_options", {})
        fitted["_rubin_runtime"] = plan.get("_rubin_runtime", {})
    return fitted


class _VarlenLauncher(tuple):
    """Tuple-compatible launcher carrying its actual CUDA cluster requirement."""

    cluster_size: int
    needs_workspace: bool

    def __new__(
        cls, launcher: tuple, cluster_size: int, needs_workspace: bool = False
    ) -> "_VarlenLauncher":
        result = super().__new__(cls, launcher)
        result.cluster_size = cluster_size
        result.needs_workspace = needs_workspace
        return result


def _varlen_launcher(
    num_rows: int,
    npad: int,
    k: int,
    n_env: int,
    next_n: int,
    cr: int,
    num_sms: int = 148,
    sm_version: int = 100,
    *,
    dtype: torch.dtype = torch.float32,
    device_index: int | None = None,
    det: bool = False,
    wide_cta_rows: bool = False,
    pdl: bool = False,
    r_cap: int = 0,
    use_rubin_tuning: bool = True,
    populate_cache: bool = True,
    domain_persistent_rows: bool | None = None,
) -> _VarlenLauncher:
    """Capture-time varlen plan + compiled launcher for one logits dtype.

    FP32 picks the family with ``_route_fp32_varlen``; the 16-bit dtypes pick it with ``_route_16bit`` and add
    their own plans, compile options and tuning scalars (many of them per dtype) and a near-K
    ``complement`` launcher. Eligible batches run the tall-batch engine if the caller
    allows persistent rows for its assigned resources. A domain may prefer the
    regular kernel even when the full device would stream. None denotes the full-device
    route. All choices are capture-stable.
    ``pdl`` (FP32): the main and clus families wait, then release.
    """
    if dtype not in _DTYPE_TAG:
        raise RuntimeError(f"decode launcher requires float32, bfloat16 or float16, got {dtype}")
    low = dtype in _DTYPES_16BIT
    if low and det:
        raise RuntimeError("deterministic mode requires float32 logits")
    profile = _pack_device_profile(num_sms, sm_version)
    wave = wave_sms(num_sms, sm_version)
    if low:
        if device_index is None:
            raise RuntimeError("16-bit launcher requires a device index")
        key = (num_rows, npad, k, n_env, next_n, cr, device_index, profile)
    else:
        if device_index is None:
            device_index = torch.cuda.current_device()
        key = (num_rows, npad, k, n_env, next_n, cr, device_index, profile) + _varlen_key_flags(
            det, wide_cta_rows, pdl, r_cap
        )
    if domain_persistent_rows is not None:
        key += (("domain_persistent_rows", domain_persistent_rows),)
    original_route = not use_rubin_tuning
    if original_route:
        key += ("original_route",)
    use_rubin_tuning = use_rubin_tuning and k in (512, 1024, 2048)
    rubin_fp32 = use_rubin_tuning and is_rubin_sm(sm_version) and not low and not det and not r_cap
    cache = _varlen_cache_for(dtype)
    hit = cache.get(key)
    if hit is not None:
        return hit

    def bind(arguments: tuple, cluster: int = 1, needs_workspace: bool = False) -> _VarlenLauncher:
        launcher = _VarlenLauncher(arguments, cluster, needs_workspace)
        if populate_cache:
            cache[key] = launcher
        return launcher

    lowp_tuning = None
    cluster_size = 1
    needs_workspace = False
    # The device envelope never exceeds the physical row stride. The router
    # needs a k+1 floor to select a family even when every row is short.
    n_kernel = min(n_env, npad)
    n_route = max(n_kernel, k + 1)
    if low and use_rubin_tuning and is_rubin_sm(sm_version):
        from tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_rubin_dispatch import (
            select_lowp_tuning,
        )

        lowp_tuning = select_lowp_tuning(
            num_rows, n_kernel, npad, k, num_sms, sm_version, device_index=device_index
        )
    tuned_lowp_options = sm_version in _TUNED_SM_VERSIONS or lowp_tuning is not None
    cr_shift = 0 if cr == 1 else 2
    if (
        domain_persistent_rows is not False
        and not (is_rubin_sm(sm_version) and (original_route or pdl or r_cap))
        and _tallws_gate(
            num_rows, n_kernel, k, num_sms, sm_version, dtype, det, device_index=device_index
        )
    ):
        lc = _tallws_launcher(
            num_rows,
            npad,
            k,
            next_n,
            cr_shift,
            num_sms,
            dtype,
            rubin_reservations=is_rubin_sm(sm_version),
        )
        return bind(lc)
    dev = _device()
    dtype_options = {"dtype": _DTYPE_TAG[dtype]} if low else {}
    if rubin_fp32 and not pdl and npad % 4 == 0 and 0 < n_kernel - k <= 3:
        fn = dev.get_compiled_complement(
            k,
            n_kernel,
            next_n,
            cr_shift,
            dtype="f32",
            block_threads=min(k // 4, 256) if num_rows < num_sms else 128,
        )
        return bind(("complement", fn, n_kernel))
    # Near-K envelopes (k < n <= k + 3): the complement kernel finds the at most three
    # excluded indices of each row and emits all the others.
    if low and k in (512, 1024, 2048) and 0 < n_kernel - k <= 3:
        if lowp_tuning is not None:
            fn = dev.get_compiled_complement(
                k,
                n_kernel,
                next_n,
                cr_shift,
                block_threads=max(128, k // 8),
                aligned_head=True,
                **dtype_options,
            )
        elif dtype is torch.bfloat16 and num_rows >= 256 and n_kernel == k + 3:
            fn = dev.get_compiled_complement(
                k, n_kernel, next_n, cr_shift, packed_bf16_keys=True, **dtype_options
            )
        else:
            complement_threads = 128 if dtype is torch.float16 and num_rows > num_sms else 256
            fn = dev.get_compiled_complement(
                k, n_kernel, next_n, cr_shift, block_threads=complement_threads, **dtype_options
            )
        return bind(("complement", fn, n_kernel))
    if low:
        plan_free = _route_16bit(
            num_rows, n_route, npad, k, num_sms, sm_version, dtype=dtype, device_index=device_index
        )
    else:
        plan_free = _route_fp32_varlen(
            num_rows,
            n_route,
            npad,
            k,
            num_sms,
            sm_version,
            det=det,
            r_cap=r_cap,
            device_index=device_index,
            use_rubin_tuning=use_rubin_tuning,
        )
    # Some Rubin plans reuse Blackwell tuning flags. Hardware checks and
    # fallback routing still use the target device architecture.
    options_sm = 100 if plan_free.get("_rubin_blackwell_options", False) else sm_version
    if (
        dtype is torch.float16
        and k == 2048
        and 0 < num_rows <= 2
        and 8207 < n_kernel <= 8 * BLKC * 2 + 512
    ):
        plan_free = {"kernel": "reg_clus", "tpl": (BLKC, 1, 2, k)}
    if (
        dtype is torch.float16
        and _REG_CODE_RADIX_16BIT
        and _REG_CODE_RADIX_FORCE is not False
        and plan_free["kernel"] == "main"
        and k == 512
        and 4100 < n_kernel <= 8207
        and 2 * num_sms < num_rows <= 4 * num_sms
    ):
        plan_free = {
            "kernel": "reg",
            "tpl": (512, 4, 4, 1, True, False, False, 1024),
            "rt": {"n": n_route, "npad": npad, "k": k, "CMP": 4, "IMGOFF": 1024, "QC": 160},
            "grid": (num_rows, 1),
            "cluster": 1,
            "block": 512,
            "smem": (1024 + 4) * 4,
            "pk16": False,
            "ws": False,
            "cr2_large": True,
        }
    if (
        dtype is torch.float16
        and _REG_CODE_RADIX_16BIT
        and _REG_CODE_RADIX_FORCE is not False
        and plan_free["kernel"] == "main"
        and num_rows > num_sms
        and 8448 < n_kernel <= 16448
        and (
            k in (1024, 2048) or (k == 512 and (num_rows <= 2 * num_sms or num_rows > 4 * num_sms))
        )
    ):
        plan_free = {
            "kernel": "reg",
            "tpl": (512, 8, 2, 1, True, False, False, 1024),
            "rt": {"n": n_route, "npad": npad, "k": k, "CMP": 4, "IMGOFF": 1024, "QC": 160},
            "grid": (num_rows, 1),
            "cluster": 1,
            "block": 512,
            "smem": (1024 + 4) * 4,
            "pk16": False,
            "ws": False,
            "cr2_large": True,
        }
    if (
        dtype is torch.float16
        and _REG_CODE_RADIX_16BIT
        and _REG_CODE_RADIX_FORCE is not False
        and plan_free["kernel"] == "main"
        and 32768 < n_kernel <= 33280
        and num_sms // 2 < num_rows <= num_sms
    ):
        plan_free = {
            "kernel": "reg",
            "tpl": (1024, 8, 1, 1, True, False, False, 1024),
            "rt": {"n": n_route, "npad": npad, "k": k, "CMP": 4, "IMGOFF": 1024, "QC": 160},
            "grid": (num_rows, 1),
            "cluster": 1,
            "block": 1024,
            "smem": (1024 + 4) * 4,
            "pk16": False,
            "ws": False,
            "cr2_large": True,
        }
    crc = None
    if (
        dtype is torch.float16
        and _REG_CODE_RADIX_16BIT
        and _REG_CODE_RADIX_FORCE is not False
        and plan_free["kernel"] in ("reg", "reg_clus", "main", "clus")
        and n_kernel > k
        and tuned_lowp_options
    ):
        if lowp_tuning is not None and lowp_tuning.three_rank_fp16:
            crc = (1024, 1, 3, True)
        if crc is None:
            crc = _code_radix_cluster_plan_fp16(
                k, n_kernel, num_rows, num_sms, sm_version, device_index=device_index
            )
    if (
        lowp_tuning is not None
        and dtype is torch.bfloat16
        and _REG_CODE_RADIX_16BIT
        and _REG_CODE_RADIX_FORCE is not False
    ):
        from tensorrt_llm._torch.kernels.rubin.top_k.gvr_topk_rubin_dispatch import (
            bf16_radix_cluster,
        )

        crc = bf16_radix_cluster(num_rows, n_kernel, k, num_sms, device_index, plan_free["kernel"])
    if crc is not None:
        crc_blk, crc_vpt, crc_cs, crc_list = crc
        if lowp_tuning is not None and dtype is torch.float16:
            crc_blk, crc_vpt = lowp_tuning.crc_geometry(crc_blk, crc_vpt, crc_cs)
        crc_blk, crc_vpt, _ = _fit_row_window_16bit(crc_blk, crc_vpt, 1, n_kernel, crc_cs)
        fn = dev.get_compiled__reg(
            (crc_blk, crc_vpt, 1, 1, True, False, False, 1024),
            varlen=True,
            next_n=next_n,
            cr_shift=cr_shift,
            hint_free=True,
            static_k=k,
            static_npad=npad,
            code_radix=True,
            static_n=n_kernel,
            clus=crc_cs,
            candidate_list=crc_list,
            **dtype_options,
        )
        crc_words = 1024 + 512 * crc_cs + (6 * crc_blk * crc_vpt + crc_blk if crc_list else 0)
        lc = ("reg", fn, (n_kernel, 0, 0, 4 * crc_words))
        return bind(lc, crc_cs)
    if low and is_rubin_sm(sm_version) and plan_free["kernel"] in ("reg_clus", "clus"):
        rank_slot = 2 if plan_free["kernel"] == "reg_clus" else 4
        if not cluster_fits(
            plan_free["tpl"][rank_slot], num_rows, num_sms, sm_version, device_index=device_index
        ):
            plan_free = _route_streaming_16bit(
                num_rows,
                n_route,
                npad,
                k,
                True,
                dtype,
                num_sms,
                sm_version,
                device_index=device_index,
            )
    if plan_free["kernel"] == "reg_clus":
        cluster_options = dict(dtype_options)
        if rubin_fp32:
            cluster_options["fused_scan_fp32"] = True
        if low:
            cluster_options["nbh"] = (
                512 if k > 1024 or (k in (512, 1024) and n_env >= 65536) else 1024
            )
            # The (BLK, 2, 4) geometry (N 33K-66K, BS >= 16) takes 1024 bins even at n_env >= 65536
            # (finer crossing bin, cheap 4-rank merge); cs >= 8 and vpt = 1 geometries keep 512.
            if k <= 1024 and tuple(plan_free["tpl"][:3]) == (BLKC, 2, 4):
                cluster_options["nbh"] = 1024
            if (
                dtype is torch.float16
                and k == 2048
                and tuple(plan_free["tpl"][1:3]) in ((1, 4), (1, 8), (2, 4))
            ):
                cluster_options["tailsamp"] = 193
            cluster_options["quadc"] = (
                96
                if k > 1024
                and num_rows > 1
                and plan_free["tpl"][2] >= 8
                and dtype is not torch.bfloat16
                else 384
            )
            if (
                (
                    dtype is torch.bfloat16
                    and k <= 1024
                    and num_rows <= 8
                    and n_env >= 65536
                    and int(plan_free["tpl"][2]) in (2, 8, 16)
                )
                or (
                    dtype is torch.bfloat16
                    and k <= 1024
                    and num_rows <= 64
                    and tuple(plan_free["tpl"][1:3]) in ((1, 4), (2, 4), (2, 2))
                )
                or (
                    dtype is torch.bfloat16
                    and k == 2048
                    and num_rows <= 64
                    and int(plan_free["tpl"][1]) <= 4
                    and int(plan_free["tpl"][2]) in (4, 8, 16)
                    and tuple(plan_free["tpl"][1:3]) != (1, 4)
                )
            ):
                cluster_options["fused_scan_bf16"] = True
            if dtype is torch.bfloat16 and k == 512 and n_kernel == 262127 and num_rows == 1:
                cluster_options["hint_samples"] = 128
            if (
                dtype is torch.bfloat16
                and k == 1024
                and num_rows <= 4
                and n_kernel >= 196608
                and int(plan_free["tpl"][2]) >= 16
            ):
                cluster_options["hint_samples"] = 256
        if low and (k == 2048 or plan_free.get("ab", False)):
            # bits-domain window (single-valued crossing bin): BF16 = the negative-side code window
            # at the sample minimum, FP16 = the fkey16 window at the sampled K-th anchor
            cluster_options["alignbins"] = True

        if (
            dtype is torch.bfloat16
            and k == 1024
            and num_rows <= 8
            and int(plan_free["tpl"][2]) >= 8
            and n_kernel >= 98304
        ):
            cluster_options["static_env_bf16"] = (n_kernel, npad, k)
        if (
            dtype is torch.bfloat16
            and k <= 1024
            and int(plan_free["tpl"][1]) <= 2
            and (
                int(plan_free["tpl"][2]) <= 4
                or int(plan_free["tpl"][2]) == 16
                or int(plan_free["tpl"][2]) == 8
            )
        ) or (dtype is torch.bfloat16 and k == 2048 and int(plan_free["tpl"][1]) == 1):
            cluster_options["async_refine_bf16"] = True
        if dtype is torch.bfloat16:
            cluster_options["push_merge_bf16"] = True
        cluster_tpl = tuple(plan_free["tpl"])
        if rubin_fp32 and cluster_tpl[2] != 16 and 8 * num_rows <= num_sms and n_kernel <= 131072:
            cluster_options["early_pf"] = True
        if dtype is torch.float16 and k == 512 and tuple(cluster_tpl[:3]) == (BLKC, 1, 4):
            cluster_options["nbh"] = 512
        if dtype is torch.float16 and k == 2048 and tuple(cluster_tpl[:3]) == (BLKC, 2, 8):
            cluster_options["wcenter"] = True
        fn = dev.get_compiled__regclus(
            cluster_tpl,
            varlen=True,
            next_n=next_n,
            cr_shift=cr_shift,
            hint_free=True,
            det=det,
            **cluster_options,
        )
        lc = ("reg_clus", fn, n_kernel)
        cluster_size = int(cluster_tpl[2])
    elif plan_free["kernel"] in ("reg", "regimg"):
        reg_options = dict(dtype_options)
        pcw = False
        if dtype is torch.bfloat16:
            reg_options["packed_signcount_bf16"] = num_rows <= 8
        if low:
            reg_options["pk16"] = bool(plan_free.get("pk16", False))
            if k == 2048 and num_rows <= wave and n_kernel > 2048:
                reg_options["binproof"] = True
                if plan_free["kernel"] == "reg" and plan_free["tpl"][4]:
                    tpl = list(plan_free["tpl"])
                    old_bins = tpl[7]
                    if old_bins < 1024:
                        tpl[7] = 1024
                        plan_free["tpl"] = tuple(tpl)
                        plan_free["smem"] += 4 * (1024 - old_bins)
            if n_kernel <= 2048:
                reg_options["packed_prefetch"] = False
            # BF16 bits-domain bracket: DEG rows, and non-DEG rows with >= 1024 bins outside
            # 4100 <= N <= 8200; never FP16, nor where the bin proof applies (K=2048, <= 148 rows,
            # N > 2048). Partitioned K=1024 rows reset it below.
            reg_options["alignbins"] = (
                dtype is not torch.float16
                and (
                    bool(plan_free["tpl"][5])
                    or (plan_free["tpl"][7] >= 1024 and not 4100 <= n_kernel <= 8200)
                )
                and not reg_options.get("binproof", False)
            )
            reg_options["code_radix"] = (
                bool(plan_free.get("cr2_large", False))
                or _reg_code_radix(k, n_kernel, num_rows, plan_free, dtype, wave)
                or (
                    dtype is torch.float16
                    and k == 512
                    and 4100 < n_kernel <= 8207
                    and num_sms < num_rows <= 2 * num_sms
                    and plan_free["kernel"] == "reg"
                    and plan_free["tpl"][1] <= 8
                )
            )
            if dtype is torch.float16 and (
                not _REG_CODE_RADIX_16BIT or _REG_CODE_RADIX_FORCE is False
            ):
                reg_options["code_radix"] = False
            if dtype is torch.float16 and reg_options["code_radix"] and num_rows <= num_sms:
                tpl = list(plan_free["tpl"])
                tpl[2] = 1
                plan_free["tpl"] = tuple(tpl)
            if (
                dtype is torch.float16
                and reg_options["code_radix"]
                and num_rows > 4 * num_sms
                and plan_free["tpl"][0] == 512
                and plan_free["tpl"][1] > 4
                and 8192 < n_kernel <= 8448
            ):
                tpl = list(plan_free["tpl"])
                tpl[0] = 256
                tpl[1] = 8
                tpl[2] = 4
                plan_free["tpl"] = tuple(tpl)
                plan_free["block"] = 256
            if (
                dtype is torch.float16
                and reg_options["code_radix"]
                and plan_free["kernel"] == "reg"
                and plan_free["tpl"][0] == 1024
                and plan_free["tpl"][1] * 2 <= 8
                and (k != 1024 or (16384 < n_kernel <= 16448 and num_rows <= num_sms))
            ):
                tpl = list(plan_free["tpl"])
                tpl[0] = 512
                tpl[1] *= 2
                plan_free["tpl"] = tuple(tpl)
                plan_free["block"] = 512
            if (
                dtype is torch.float16
                and k == 2048
                and n_kernel > 4096
                and plan_free["kernel"] == "reg"
                and plan_free["tpl"][0] == 1024
                and plan_free["tpl"][4]
                and plan_free["tpl"][7] == 1024
                and not reg_options["code_radix"]
            ):
                tpl = list(plan_free["tpl"])
                tpl[7] = 4096
                plan_free["tpl"] = tuple(tpl)
                plan_free["smem"] += 4 * 3072
                plan_free["rt"]["IMGOFF"] = 4096
                reg_options["binproof"] = True
        if dtype is torch.float16 and reg_options.get("code_radix", False):
            radix_tpl = list(plan_free["tpl"])
            tight_vectors = max(1, (n_kernel // 4) // radix_tpl[0])
            scalar_tail = n_kernel - 4 * radix_tpl[0] * tight_vectors
            if tight_vectors < radix_tpl[1] and 0 <= scalar_tail <= radix_tpl[0]:
                radix_tpl[1] = tight_vectors
                plan_free["tpl"] = tuple(radix_tpl)
        if (
            dtype is torch.float16
            and reg_options.get("code_radix", False)
            and (num_rows <= num_sms or k == 2048 or n_kernel > 8000)
        ):
            reg_options["lane_hash"] = True
        if low:
            reg_options["cr2"] = bool(
                dtype is torch.float16
                and (lowp_tuning is None or lowp_tuning.cr2)
                and reg_options["code_radix"]
                and tuned_lowp_options
                and (
                    n_kernel > 8448
                    or (num_rows > num_sms and not (n_kernel <= 2112 and num_rows <= 2 * num_sms))
                )
            )
            if reg_options["cr2"]:
                reg_options.pop("lane_hash", None)
                tpl_c = tuple(plan_free["tpl"])
                if (
                    num_rows > num_sms
                    and 4096 < n_kernel <= 8207
                    and tpl_c[0] == 512
                    and tpl_c[1] <= 4
                    and (n_kernel <= 6144 or num_rows > 2 * num_sms)
                ):
                    plan_free["tpl"] = (
                        256,
                        2 * tpl_c[1],
                        min(2 * tpl_c[2], 8 if tpl_c[1] <= 2 else 4),
                    ) + tpl_c[3:]
                    plan_free["block"] = 256
                tpl_d = tuple(plan_free["tpl"])
                if (tpl_d[:3] == (512, 8, 2) and num_rows > 2 * num_sms) or (
                    tpl_d[:3] == (256, 8, 4) and num_rows > 4 * num_sms
                ):
                    if (
                        dtype is torch.float16
                        and n_kernel <= 4 * tpl_d[0] * tpl_d[1] + tpl_d[0] // 2
                        and (tpl_d[0] == 512 or k <= 1024)
                    ):
                        plan_free["tpl"] = (tpl_d[0] // 2, 16, 2 * tpl_d[2]) + tpl_d[3:]
                        plan_free["block"] = tpl_d[0] // 2
                    else:
                        plan_free["tpl"] = (tpl_d[0], 8, tpl_d[2] + 1) + tpl_d[3:]
                tpl_e = tuple(plan_free["tpl"])
                if (
                    dtype is torch.float16
                    and num_rows > num_sms
                    and tpl_e[0] == 256
                    and tpl_e[1] <= 2
                    and tpl_e[2] == 8
                ):
                    plan_free["tpl"] = (128, 2 * tpl_e[1], 16) + tpl_e[3:]
                    plan_free["block"] = 128
            if dtype is torch.float16 and reg_options["code_radix"]:
                reg_options["static_n"] = n_kernel
            pcw = (
                dtype is torch.bfloat16
                and _REG_CODE_RADIX_FORCE is None
                and plan_free["kernel"] == "reg"
                and (
                    lowp_tuning.pcw_aligned
                    if lowp_tuning is not None
                    else npad % PCW_DEFAULT_ROW_ELEMENTS == 0
                )
                and num_rows <= 64
                and 2 * num_rows <= num_sms
                and (
                    (k == 1024 and 2048 < n_kernel <= 16400)
                    or (k == 512 and 2048 < n_kernel <= 2100)
                    or (k == 512 and 4096 < n_kernel <= 4100)
                    or (k == 512 and 16380 < n_kernel <= 16400)
                    or (k == 512 and 8190 < n_kernel <= 8200)
                    or (k == 512 and 1024 < n_kernel <= 1028 and num_rows <= 64)
                    or (k == 2048 and 16380 < n_kernel <= 16416)
                    or (k == 2048 and 4096 < n_kernel <= 4200 and 4 * num_rows <= num_sms)
                    or (k == 2048 and 8190 < n_kernel <= 8256 and num_rows <= 32)
                )
            )
            if pcw:
                if lowp_tuning is not None:
                    reg_options["pack_sample_pairs"] = True
                reg_options["code_radix"] = False
                if k == 2048 and n_kernel > 8256 and 8 * num_rows > num_sms:
                    plan_free["tpl"] = (512, 8, 1, 2, True, False, False, 1024)
                elif k == 2048 and n_kernel > 8256:
                    plan_free["tpl"] = (1024, 4, 1, 2, True, False, False, 1024)
                elif k == 2048 and 4096 < n_kernel <= 4200:
                    plan_free["tpl"] = (512, 2, 1, 1, True, True, False, 1024)
                elif k == 2048 and 8190 < n_kernel <= 8256:
                    plan_free["tpl"] = (512, 4, 1, 1, True, True, False, 1024)
                elif k == 1024 and 8190 < n_kernel <= 8200:
                    plan_free["tpl"] = (512, 4, 1, 1, True, False, False, 2048)
                elif k == 512 and 8190 < n_kernel <= 8200:
                    plan_free["tpl"] = (512, 4, 1, 1, True, False, False, 1024)
                elif (
                    k in (512, 1024)
                    and 16380 < n_kernel <= 16400
                    and (k == 1024 or 8 * num_rows > num_sms)
                ):
                    plan_free["tpl"] = (512, 8, 1, 1, True, False, False, plan_free["tpl"][7])
                elif k == 1024 and 2048 < n_kernel <= 2100 and num_rows < 64:
                    plan_free["tpl"] = (256, 2) + tuple(plan_free["tpl"][2:])
            keep_parts = (
                dtype is torch.bfloat16
                and plan_free["kernel"] == "reg"
                and not reg_options["code_radix"]
                and 2 * num_rows <= num_sms
                and (
                    (k == 1024 and n_kernel <= 4100)
                    or (k == 512 and 4096 < n_kernel <= 4100)
                    or (k == 512 and 16380 < n_kernel <= 16400)
                )
            )
            if (
                dtype is torch.bfloat16
                and _REG_CODE_RADIX_16BIT
                and _REG_CODE_RADIX_FORCE is None
                and k == 2048
                and n_kernel <= 16416
                and not pcw
            ):
                reg_options["code_radix"] = True
                if num_rows <= num_sms and tuple(plan_free["tpl"][:2]) == (1024, 1):
                    tpl = list(plan_free["tpl"])
                    tpl[0] = 512
                    tpl[1] *= 2
                    plan_free["tpl"] = tuple(tpl)
                if 64 < num_rows <= num_sms and tuple(plan_free["tpl"][:2]) == (512, 8):
                    plan_free["tpl"] = (
                        (1024, 4) + (plan_free["tpl"][2], 2) + tuple(plan_free["tpl"][4:])
                    )
            if (
                dtype is torch.bfloat16
                and _REG_CODE_RADIX_16BIT
                and _REG_CODE_RADIX_FORCE is None
                and not keep_parts
                and not pcw
                and plan_free["kernel"] == "reg"
                and k in (512, 1024)
                and n_kernel > (k + 3 if k == 512 else 2 * k)
                and 1 <= plan_free["tpl"][1] <= 8
                and plan_free["tpl"][0] * plan_free["tpl"][1] <= 4096
                and (k % plan_free["tpl"][0] == 0 or num_rows <= num_sms)
            ):
                tpl = list(plan_free["tpl"])
                old_bins = tpl[7]
                tpl[7] = max(old_bins, 512)
                plan_free["tpl"] = tuple(tpl)
                plan_free["smem"] += 4 * (tpl[7] - old_bins)
                reg_options["code_radix"] = True
            if dtype is torch.bfloat16 and k == 512 and reg_options["code_radix"]:
                tpl = list(plan_free["tpl"])
                old_bins = tpl[7]
                tpl[7] = max(old_bins, 1024)
                plan_free["tpl"] = tuple(tpl)
                plan_free["smem"] += 4 * (tpl[7] - old_bins)
            if dtype is torch.bfloat16 and reg_options["code_radix"] and num_rows <= num_sms:
                tpl = list(plan_free["tpl"])
                tpl[2] = 1
                plan_free["tpl"] = tuple(tpl)
            if (
                dtype is torch.bfloat16
                and reg_options["code_radix"]
                and k == 1024
                and 64 < num_rows <= num_sms
                and plan_free["tpl"][0] == 1024
                and 2 * plan_free["tpl"][1] <= 8
            ):
                tpl = list(plan_free["tpl"])
                tpl[0] //= 2
                tpl[1] *= 2
                plan_free["tpl"] = tuple(tpl)
            if (
                dtype is torch.bfloat16
                and reg_options["code_radix"]
                and num_sms < num_rows <= 4 * num_sms
                and (num_rows > 2 * num_sms or k == 1024)
            ):
                tpl = list(plan_free["tpl"])
                waves = (num_rows + num_sms - 1) // num_sms
                need = 1
                while need < waves:
                    need <<= 1
                if need < tpl[2]:
                    tpl[2] = need
                    plan_free["tpl"] = tuple(tpl)
            if (
                dtype is torch.bfloat16
                and reg_options["code_radix"]
                and k == 2048
                and num_rows >= 512
                and int(plan_free["tpl"][1]) <= 4
            ):
                tpl = list(plan_free["tpl"])
                tpl[2] = 3
                plan_free["tpl"] = tuple(tpl)
        if (
            dtype is torch.bfloat16
            and k == 2048
            and reg_options["code_radix"]
            and num_rows > 2 * num_sms
            and n_kernel <= 8256
        ):
            plan_free["tpl"] = (256, 4 if n_kernel <= 4200 else 8, 4, 1, True, True, False, 1024)
            plan_free["block"] = 256
        if low:
            # the BLK-halving remaps above can leave more than BLK scores past the vector batch
            fit = _fit_row_window_16bit(*plan_free["tpl"][:3], n_kernel)
            if fit != tuple(plan_free["tpl"][:3]):
                plan_free["tpl"] = fit + tuple(plan_free["tpl"][3:])
                plan_free["block"] = fit[0]
        stage_output = False
        reg_parts = 1
        tpl_r = tuple(plan_free["tpl"])
        if (
            dtype is torch.bfloat16
            and plan_free["kernel"] == "reg"
            and tpl_r[4]
            and not tpl_r[6]
            and not reg_options["code_radix"]
            and (tpl_r[2] * tpl_r[0] <= 1024 or tpl_r[1] == 1)
            # K=512 linear-bin rows (4100..8200, no bits-domain window) refine too often: partitioning loses
            and not (k == 512 and 4100 <= n_kernel <= 8200 and not pcw)
        ):
            if (
                pcw
                and 8 * num_rows <= num_sms
                and (tpl_r[1] >= 4 or (k == 2048 and tpl_r[1] >= 2))
                and not (k == 1024 and n_kernel > 16000 and tpl_r[0] == 512)
            ):
                reg_parts = 8
            elif 4 * num_rows <= num_sms:
                reg_parts = 4
            elif 2 * num_rows <= num_sms:
                reg_parts = 2
        if reg_parts > 1 and not pcw and is_rubin_sm(sm_version):
            while reg_parts > 1 and not cluster_fits(
                reg_parts, num_rows, num_sms, sm_version, device_index=device_index
            ):
                reg_parts //= 2
        if (
            dtype is torch.bfloat16
            and pcw
            and reg_parts > 1
            and (k == 1024 or (k == 512 and n_kernel <= 1028))
            and plan_free["tpl"][2] > 1
        ):
            tpl_m1 = list(plan_free["tpl"])
            tpl_m1[2] = 1
            plan_free["tpl"] = tuple(tpl_m1)
            tpl_r = tuple(plan_free["tpl"])
        if reg_parts > 1 and k == 1024 and not reg_options.get("binproof", False):
            # K=1024 linear-bin rows refine; partitioned rows take the bits-domain window
            reg_options["alignbins"] = tpl_r[7] >= 1024
        if low:
            # FP32's register-path option rules, then the 16-bit overrides
            small_k_resident_16bit = (
                k == 512 and num_rows > num_sms and n_kernel > 4096 and tuned_lowp_options
            )
            stage_output = num_rows > num_sms and not (
                k <= 512 and n_kernel <= 2 * k and num_rows <= 2 * num_sms
            )
            if k == 2048 and n_kernel > k and num_rows <= num_sms and tuned_lowp_options:
                stage_output = True
            if (
                dtype is torch.bfloat16
                and k == 1024
                and reg_options["code_radix"]
                and 64 < num_rows <= num_sms
            ):
                stage_output = True
            if (
                dtype is torch.float16
                and k == 1024
                and reg_options["code_radix"]
                and n_kernel > k
                and num_rows <= num_sms
                and tuned_lowp_options
            ):
                stage_output = True
            if reg_parts > 1:
                stage_output = False
            if reg_options.get("cr2", False):
                stage_output = True
            static_k_16bit = (
                None
                if k <= 512
                and tuple(plan_free["tpl"][:2]) == (1024, 1)
                and not (dtype is torch.bfloat16 and reg_options["code_radix"])
                and not reg_options.get("cr2", False)
                else k
            )
            static_npad_16bit = (
                npad
                if (
                    k in (1024, 2048)
                    or small_k_resident_16bit
                    or (k == 1024 and plan_free["tpl"][0] == 512 and plan_free["tpl"][1] >= 5)
                    or (k == 1024 and num_rows in (512, 1024) and 1536 < (n_kernel >> 2) <= 2048)
                )
                and n_kernel > k
                and tuned_lowp_options
                else None
            )
            if (
                dtype is torch.bfloat16
                and k == 1024
                and num_rows <= 64
                and not pcw
                and not reg_options["code_radix"]
            ):
                reg_options["static_env_bf16"] = (n_kernel, npad, k)
            if dtype is torch.bfloat16 and pcw and k == 1024 and num_rows <= 2:
                tpl = list(plan_free["tpl"])
                if (
                    tpl[0] >= 512
                    and tpl[0] * 4 * tpl[1] < 16384
                    and 2 * tpl[1] <= 10
                    and n_kernel <= tpl[0] * 4 * tpl[1] + tpl[0] // 2
                ):
                    tpl[0] //= 2
                    tpl[1] *= 2
                    plan_free["tpl"] = tuple(tpl)
            if (
                dtype is torch.float16
                and k <= 1024
                and (num_rows <= num_sms or n_kernel <= 2112)
                and (num_rows <= 2 * num_sms or n_kernel <= 1088)
                and (
                    (n_kernel <= 4160 and plan_free["tpl"][1] <= 2)
                    or (n_kernel <= 8448 and plan_free["tpl"][1] <= 4)
                )
                and reg_options.get("code_radix", False)
                and not reg_options.get("cr2", False)
            ):
                reg_options["fp16_radix_impl"] = 2
                if lowp_tuning is None:
                    reg_options.pop("static_n", None)
                if lowp_tuning is not None and k == 512 and not stage_output:
                    stage_output = True
                    reg_options["vector_output"] = True
            rubin_lookahead = lowp_tuning is not None and k == 2048
            prefetch_wave = num_sms if rubin_lookahead else wave
            if (
                dtype is torch.bfloat16
                and (rubin_lookahead or options_sm not in _BLACKWELL_SM_VERSIONS)
                and not _high_bandwidth_hopper(num_sms, sm_version, device_index)
                and reg_options.get("code_radix", False)
                and not pcw
                and int(plan_free["tpl"][0]) * int(plan_free["tpl"][2]) <= 1024
                and num_rows > prefetch_wave * int(plan_free["tpl"][2])
            ):
                # A batch taller than one wave of co-resident one-row CTAs runs kern_cr in lock-step
                # waves that alternate row loads with an SM-bound select: once its row has landed,
                # each CTA's BF16 window prefetches the row one wave ahead into L2, so the next
                # wave's loads overlap this wave's select. Plans at the 32-register wall (blk * minb
                # = 2048 threads per SM) keep it off: there it gained nothing (up to 5 % slower).
                reg_options["succ_la"] = prefetch_wave * int(plan_free["tpl"][2])
            pcw_cluster = (
                pcw
                and reg_parts > 1
                and (reg_parts < 8 or reg_parts * num_rows <= 64)
                and options_sm in _BLACKWELL_SM_VERSIONS
                and (
                    not is_rubin_sm(sm_version)
                    or cluster_fits(
                        reg_parts, num_rows, num_sms, sm_version, device_index=device_index
                    )
                )
            )
            fn = dev.get_compiled__reg(
                tuple(plan_free["tpl"]),
                varlen=True,
                next_n=next_n,
                cr_shift=cr_shift,
                hint_free=True,
                stage_output=stage_output,
                static_k=static_k_16bit,
                static_npad=static_npad_16bit,
                dense_bracket=k <= 512,
                dense_lower_bound=k > 512 and n_kernel < 2 * k,
                bracket_sample_lanes=32 if k == 1024 and 6144 < n_kernel <= 8256 else 1,
                warp_rank=n_kernel > k and tuned_lowp_options,
                parts=reg_parts,
                pcw=pcw,
                # the cluster only co-schedules a row's parts, which pays off on Blackwell only
                pcw_cluster=pcw_cluster,
                pcw_bins=512 if (pcw and dtype is torch.bfloat16 and k == 2048) else 1024,
                **reg_options,
            )
        else:
            stage_output = num_rows > num_sms and not (
                k <= 512 and n_kernel <= 2 * k and num_rows <= 2 * num_sms
            )
            if (
                k == 2048
                and n_kernel > k
                and num_rows <= num_sms
                and options_sm in _TUNED_SM_VERSIONS
            ):
                stage_output = True
            small_k_resident = (
                k == 512
                and num_rows > num_sms
                and n_kernel > 4096
                and options_sm in _TUNED_SM_VERSIONS
            )
            static_k = None if k <= 512 and tuple(plan_free["tpl"][:2]) == (1024, 1) else k
            # Hopper runs K=1024 batches beyond two waves of rows above 4K scores faster with the
            # row stride read at run time than compiled in
            runtime_npad = (
                options_sm not in _BLACKWELL_SM_VERSIONS
                and k == 1024
                and num_rows > 2 * num_sms
                and n_kernel > 4096
            )
            fp32_options = dict(
                varlen=True,
                next_n=next_n,
                cr_shift=cr_shift,
                hint_free=True,
                det=det,
                stage_output=stage_output,
                static_k=static_k,
                static_npad=npad
                if (
                    k in (1024, 2048)
                    or small_k_resident
                    or (k == 1024 and plan_free["tpl"][0] == 512 and plan_free["tpl"][1] >= 5)
                    or (k == 1024 and num_rows in (512, 1024) and 1536 < (n_kernel >> 2) <= 2048)
                )
                and n_kernel > k
                and options_sm in _TUNED_SM_VERSIONS
                and not runtime_npad
                else None,
                dense_bracket=k <= 512,
                dense_lower_bound=k > 512 and n_kernel < 2 * k,
                bracket_sample_lanes=32 if k == 1024 and 6144 < n_kernel <= 8192 else 1,
                warp_rank=(
                    ((k == 2048 and num_rows <= num_sms) or small_k_resident or k == 1024)
                    and n_kernel > k
                    and options_sm in _TUNED_SM_VERSIONS
                ),
                rematerialize_bins=(
                    small_k_resident and (num_rows > 2 * num_sms or n_kernel <= 8192)
                )
                or (k == 1024 and num_rows in (512, 1024) and 1536 < (n_kernel >> 2) <= 2048)
                or (
                    options_sm in _TUNED_SM_VERSIONS
                    and k == 2048
                    and num_rows > 6 * num_sms
                    and tuple(plan_free["tpl"][:3]) == (256, 5, 4)
                ),
            )
            fp32_options.update(plan_free.get("_rubin_options", {}))
            if rubin_fp32 and k == 512 and n_kernel <= 32768:
                fp32_options["early_pf"] = True
            stage_output = fp32_options["stage_output"]
            fn = dev.get_compiled__reg(tuple(plan_free["tpl"]), **fp32_options)
        rt_f = plan_free["rt"]
        lc = (
            "reg",
            fn,
            (
                n_kernel,
                rt_f["CMP"],
                rt_f["QC"],
                dev.STATIC_BYTES
                + plan_free["smem"]
                + (4 * k if stage_output else 0)
                + 4 * (reg_parts - 1) * tpl_r[7],
            ),
        )
        if dtype is torch.bfloat16 and reg_parts > 1:
            if not pcw or pcw_cluster:
                cluster_size = reg_parts
    elif plan_free["kernel"] == "clus":
        rt_f = plan_free["rt"]
        clus_options = dict(dtype_options)
        if (
            dtype is torch.bfloat16
            and int(plan_free["tpl"][4]) == 4
            and (k >= 1024 or n_kernel <= 196608)
        ):
            clus_options["sample_floor"] = 3072
        if (
            dtype is torch.bfloat16
            and int(plan_free["tpl"][4]) == 8
            and k == 1024
            and n_kernel > 196608
        ):
            clus_options["sample_floor"] = 3072
        if (
            low
            and int(plan_free["tpl"][4]) == 2
            and k == 2048
            and options_sm not in _BLACKWELL_SM_VERSIONS
        ):
            # the Hopper 2-CTA fallback of 32-row K=2048 batches samples like the 4-CTA K=2048 rung
            clus_options["sample_floor"] = 3072
        if int(plan_free["tpl"][4]) == 3:
            # 3-CTA clusters take the cs != 2 sampling factor with a row split over only three
            # CTAs; below 3072 samples their first attempt misses K on many rows
            clus_options["sample_floor"] = 3072
        rubin_half_cluster = lowp_tuning is not None and dtype is torch.float16 and k <= 1024
        if dtype is torch.bfloat16 or (
            (rubin_fp32 or rubin_half_cluster)
            and n_kernel >= 131072
            and 2 * num_rows <= num_sms
            and int(plan_free["tpl"][4]) in (2, 4)
        ):
            clus_options["envf"] = True
        if dtype is torch.bfloat16:
            clus_options["async_refine_bf16"] = True
        if dtype is torch.bfloat16 and int(plan_free["tpl"][4]) >= 3:
            clus_options["fused_merge"] = True
        if dtype is torch.bfloat16 and k <= 1024:
            clus_options["push_merge"] = True
        if _sm103_fp32_clus_push_fused(
            n_kernel, k, int(plan_free["tpl"][4]), sm_version, dtype, det
        ):
            clus_options["push_merge"] = True
            clus_options["fused_merge"] = True
        compile_kwargs = dict(
            scap=rt_f["SCAP"],
            cmp_=rt_f["CMP"],
            varlen=True,
            next_n=next_n,
            cr_shift=cr_shift,
            hint_free=True,
            det=det,
            wave_sms=wave,
            **clus_options,
            pdl=pdl and not det and not low,
        )
        fn = dev.get_compiled__clus(tuple(plan_free["tpl"]), **compile_kwargs)
        e_smp, e_tgt, e_ss2, e_tgt2 = 0, 0, 0, 0
        if clus_options.get("envf", False):
            e_smp, e_tgt, e_ss2, e_tgt2 = _clus_env_samples(
                n_kernel,
                k,
                int(plan_free["tpl"][4]),
                num_rows,
                rt_f["SCAP"],
                int(clus_options.get("sample_floor", 256)),
                wave,
            )
        lc = (
            "clus",
            fn,
            (n_kernel, npad, k, rt_f["SCAP"], rt_f["CMP"], e_smp, e_tgt, 0, e_ss2, e_tgt2),
            (tuple(plan_free["tpl"]), compile_kwargs),
        )
        cluster_size = int(plan_free["tpl"][4])
    else:
        physical_lowp_wave = lowp_tuning is not None and lowp_tuning.stream_wave is not None
        if low:
            stream_wave = lowp_tuning.stream_wave if lowp_tuning is not None else None
            if (
                lowp_tuning is not None
                and dtype is torch.float16
                and plan_free["rt"].get("R", 1) > 1
            ):
                stream_wave = num_sms
            plan = _route_streaming_16bit(
                num_rows,
                n_route,
                npad,
                k,
                True,
                dtype,
                num_sms,
                sm_version,
                wave_budget=stream_wave,
                device_index=device_index,
            )
        else:
            plan = (
                plan_free
                if plan_free.get("_rubin_tuning", False)
                else route_streaming(
                    num_rows,
                    n_route,
                    npad,
                    k,
                    True,
                    num_sms,
                    sm_version,
                    r_cap=r_cap,
                    device_index=device_index,
                )
            )
        tpl = tuple(plan["tpl"])  # (BLK, U, MINB, SNB, KPT, SPLIT, TSHG)
        rt = plan["rt"]
        r_const = rt["R"]
        main_options = dict(dtype_options)
        if domain_persistent_rows is not None and is_rubin_sm(sm_version) and not (det or tpl[5]):
            main_options["lane_reservations"] = True
        if low and dtype is torch.float16:
            l2_bytes = (
                getattr(_get_device_properties(device_index), "L2_cache_size", 0)
                if lowp_tuning is not None
                else 96 << 20
            )
            fp16_batch_fits_l2 = 2 * n_kernel * num_rows <= l2_bytes
        if low:
            if plan.get("vec4"):
                main_options["vector_elems"] = 4
            else:
                main_options["v16"] = not tpl[5] and int(tpl[0]) < 512 and npad <= 65536
                main_options["dense"] = k == 2048 or (
                    dtype is torch.bfloat16 and (k >= 1024 or int(tpl[0]) == 256)
                )
                tuning_rows = lowp_tuning.reference_rows if lowp_tuning is not None else num_rows
                if dtype is torch.bfloat16 and (
                    (
                        k == 512
                        and (
                            (8190 < n_kernel <= 8200 and tuning_rows == 512)
                            or (16380 < n_kernel <= 16400 and tuning_rows in (512, 1024))
                        )
                    )
                    or (
                        k == 1024
                        and (
                            (65530 < n_kernel <= 65545 and tuning_rows == 1024)
                            or (131070 < n_kernel <= 131080 and tuning_rows in (512, 1024))
                            or (262100 < n_kernel <= 262144 and tuning_rows in (8, 16))
                        )
                    )
                ):
                    main_options["dense"] = False
                if _regsel_rows(dtype, num_rows, num_sms):
                    main_options["regsel"] = True
                if dtype is torch.bfloat16:
                    main_options["envf"] = True
                if dtype is torch.bfloat16 and tuned_lowp_options:
                    main_options["warp_rank"] = True
                    # a compile-time K pays off on Hopper from K = 1024
                    if (
                        r_const == 1
                        and (k == 2048 or main_options["v16"])
                        and (k >= 1024 or options_sm in _BLACKWELL_SM_VERSIONS)
                    ):
                        main_options["staged_k"] = k
                if dtype is torch.float16 and not tpl[5]:
                    # 256-thread slabs of 132-SM Hopper parts skip the p2 pass, which re-reads
                    # the staged survivors' values after their L2 has dropped them
                    rereads_cheap = options_sm in _BLACKWELL_SM_VERSIONS or _high_bandwidth_hopper(
                        num_sms, sm_version, device_index
                    )
                    main_options["p2"] = (int(tpl[0]) < 512 and rereads_cheap) or (
                        int(tpl[0]) >= 512
                        and fp16_batch_fits_l2
                        and (
                            rereads_cheap
                            or num_rows > 2 * wave
                            or n_kernel * num_rows < 16 * 1024 * 1024
                        )
                    )
                    if not rereads_cheap and not (main_options["p2"] and num_rows > 2 * wave):
                        # ... and rank survivors per warp with a compile-time K, staging the output
                        # row in smem (16-B copy-out instead of scattered 4-B index stores), as BF16;
                        # batches beyond two waves that keep p2 lose with either option
                        main_options["warp_rank"] = True
                        if r_const == 1 and (
                            k == 2048 or main_options["v16"] or (k == 1024 and int(tpl[0]) == 512)
                        ):
                            main_options["staged_k"] = k
        else:
            if k == 512 and num_rows > 2 * num_sms and options_sm in _TUNED_SM_VERSIONS:
                n4 = n_route >> 2
                if 2048 < n4 <= 3072 or (num_rows <= 6 * num_sms and 1536 < n4 <= 2048):
                    tpl = (256, 4, 4, tpl[3], 2, False, False)
            wide_min, wide_max = (
                (num_sms + 1, 2 * num_sms) if is_rubin_sm(sm_version) else _WIDE_CTA_ROWS
            )
            if (
                wide_cta_rows
                and wide_min <= num_rows <= wide_max
                and tpl[0] < 1024
                and not tpl[5]
                # The 1,024-thread slab skips sampling up to 16K columns for K <= 1,024.
                # Rubin keeps the sampling slab for those shorter envelopes.
                and (not is_rubin_sm(sm_version) or k > 1024 or n_kernel > 16384)
            ):
                kpt = 1 if k <= 1024 else (2 if k <= 2048 else (4 if k <= 4096 else 8))
                tpl = (1024, tpl[1], 1, tpl[3], kpt, tpl[5], tpl[6])
            main_options.update(
                det=det,
                fused_k=k,
                warp_rank=k == 2048 and options_sm in _TUNED_SM_VERSIONS,
                staged_k=k
                if k == 2048 and r_const == 1 and options_sm in _TUNED_SM_VERSIONS
                else 0,
                pdl=pdl and not det,
            )
        sample_wave = num_sms if physical_lowp_wave and not tpl[5] else wave
        big = num_rows * r_const <= sample_wave
        if (
            options_sm not in _BLACKWELL_SM_VERSIONS
            and not _high_bandwidth_hopper(num_sms, sm_version, device_index)
            and not tpl[5]
            and not det
            and n_kernel >= 32 * k
            and (
                (
                    num_rows * r_const <= wave * int(tpl[2])
                    and k <= 4 * int(tpl[0])
                    and (n_kernel >= 128 * k if big else n_kernel * (2 if low else 4) <= 3 << 18)
                )
                or (main_options.get("regsel") and num_rows * r_const <= 2 * wave * int(tpl[2]))
            )
        ):
            # One wave of co-resident CTAs streams its rows past the other rows' sampled lines, which
            # a Hopper L2 then drops before their row pass reads them: the row-pass loads mark their
            # lines evict_first. Rows below 32 * K scores (128 * K at one CTA per SM), rows above
            # 768 KB at two or more CTAs per SM, 256-thread K = 2048 slabs and later waves re-read
            # streamed lines; BF16 rows that select from registers re-read none up to two waves
            main_options["l2ef"] = True
        if low:
            if lowp_tuning is not None and r_const == 1 and not tpl[5]:
                if (
                    physical_lowp_wave
                    and dtype is torch.float16
                    and not main_options.get("dense", False)
                ):
                    main_options["warp_rank"] = True
                long_regsel = k == 2048 and n_kernel >= 65536 and main_options.get("regsel", False)
                if lowp_tuning.stream_evict_first or long_regsel:
                    main_options["l2ef"] = True
                if lowp_tuning.stage_survivors:
                    main_options.update(warp_rank=True, staged_k=k)
                    if dtype is torch.float16:
                        main_options["p2"] = False
            if r_const > 2 and k > 1024:
                split_aim = 13 * k // 8 if num_rows > 8 else 7 * k // 4
                split_sfac = 48
            else:
                split_aim = 2 * k if k > 1024 or r_const == 2 else 7 * k // 2
                split_sfac = 32 if r_const == 2 else 48 if k > 1024 else 16
            unsplit_aim = 3 * k // 2 if k >= 1024 and (k == 1024 or n_env >= 131072) else 2 * k
            amin = 3 * k if r_const == 2 else split_aim
            tsh_en = 1 if tpl[5] else 0
        else:
            split_aim = 2 * k
            # Rows above K = 1024 sample with the same factor at every split; two parts (32-row
            # K=2048 batches on the 78-SM H20) took the K <= 1024 factor and some rows retried
            # for up to 9x the time
            split_sfac = 48 if k > 1024 else 32 if r_const == 2 else 16
            unsplit_aim = 4 * k if k >= 1024 else 2 * k
            amin = 3 * k if r_const == 2 and k <= 1024 else 7 * k // 2
            # TSH-floor staging: gate on SPLIT and K only. Gating additionally on
            # num_rows > 15 would strand small batches in SPLIT-main without the
            # staged floor (a distribution-dependent tail regression); the kernel
            # gates TSH per row at runtime anyway.
            tsh_en = 1 if tpl[5] and k <= 1024 else 0
        aim_base = (
            (unsplit_aim if r_const == 1 else split_aim)
            if big
            else 11 * k // 8
            if k >= 1024
            else 3 * k // 2
        )
        if low:
            # 16-bit rows at K = 1024 from 128K scores, or from 64K when their survivors are read
            # back from registers (regsel), where the extra staged survivors cost little
            long_row = k == 1024 and n_kernel >= (65536 if main_options.get("regsel") else 131072)
        else:
            long_row = k <= 1024 and n_kernel >= 65536
        if long_row and not big and options_sm not in _BLACKWELL_SM_VERSIONS:
            # A retried attempt re-reads the row from DRAM; Hopper's lower bandwidth makes long
            # rows sample with the full staging headroom (the kernel clamps aim to SCAP / 2).
            # Below 128K scores, rows at K < 1024 sample with 2k, the aim of their big batches.
            aim_base = 4 * k if k >= 1024 or n_kernel >= 131072 else 2 * k
        if (
            dtype is torch.bfloat16
            and k == 1024
            and r_const == 1
            and num_rows > num_sms
            and int(tpl[0]) == 256
            and 100000 < n_kernel <= 140000
        ):
            aim_base = 2 * k
        if (
            dtype is torch.bfloat16
            and k <= 512
            and r_const == 1
            and num_rows > num_sms
            and int(tpl[0]) == 256
            and not (16000 < n_kernel <= 16500)
        ):
            aim_base = 7 * k // 4 if (n_env <= 16400 or 65536 < n_env <= 131100) else 2 * k
        if lowp_tuning is not None and r_const == 1 and lowp_tuning.unsplit_aim is not None:
            aim_base = lowp_tuning.unsplit_aim
        sfac = split_sfac if r_const > 1 else 64 if k >= 1024 else 32
        sample_short_dense = (
            physical_lowp_wave
            and big
            and r_const == 1
            and dtype is torch.bfloat16
            and main_options.get("dense", False)
        )
        if (
            lowp_tuning is not None
            and dtype is torch.bfloat16
            and main_options.get("dense")
            and not tpl[5]
        ):
            main_options["dense_bounds"] = True
        if (
            lowp_tuning is not None
            and dtype is torch.float16
            and k == 2048
            and r_const == 1
            and not tpl[5]
            and main_options.get("dense")
            and main_options.get("p2")
            and tpl[:2] == (512, 4)
            and num_sms < num_rows <= 2 * num_sms
        ):
            # Reuse saved by the second scan matters when its active wave fits in L2,
            # while the traffic from both scans over the full batch exceeds capacity.
            l2_bytes = getattr(_get_device_properties(device_index), "L2_cache_size", 0)
            two_scans_per_row = 4 * n_kernel
            if two_scans_per_row * num_sms <= l2_bytes <= two_scans_per_row * num_rows:
                main_options["sampled_l2"] = True
        sd_en = int((k > 1024 and not big) or sample_short_dense)
        if dtype is torch.float16:
            main_options["samp_rounds"] = _main_samp_rounds_fp16(
                n_kernel,
                k,
                int(tpl[0]),
                int(tpl[4]),
                bool(tpl[5]),
                r_const,
                aim_base,
                sfac,
                amin,
                sd_en,
            )
            if int(tpl[0]) >= 512 and num_rows > 2 * wave:
                # Hopper's 512-thread slabs of batches beyond two waves (``_wide_slab``) issue
                # the sample loads first up to the batch size that takes p2
                env_first = fp16_batch_fits_l2
            else:
                env_first = int(tpl[0]) == 256 or (
                    k <= 1024
                    and 131072 < n_kernel <= 131584
                    and num_rows > num_sms
                    and int(tpl[0]) >= 512
                )
            if not tpl[5] and env_first:
                main_options["env_first"] = True
            if (
                not tpl[5]
                and int(tpl[0]) == 256
                and int(tpl[1]) == 8
                and num_rows > 4 * num_sms
                and k == 2048
            ):
                main_options["load_ahead"] = True

        if not low:
            main_options.update(plan_free.get("_rubin_options", {}))
            if rubin_fp32 and n_kernel >= 65536:
                if k <= 1024 and r_const == 1 and not tpl[5] and num_rows <= num_sms * int(tpl[2]):
                    cache_bytes = getattr(_get_device_properties(device_index), "L2_cache_size", 0)
                    input_bytes = num_rows * n_kernel * 4
                    if cache_bytes and cache_bytes <= 2 * input_bytes <= 4 * cache_bytes:
                        main_options["l2ef"] = True
            overrides = plan_free.get("_rubin_runtime", {})
            if "aim_num" in overrides:
                aim_base = overrides["aim_num"] * k // 2
            if "amin_num" in overrides:
                amin = overrides["amin_num"] * k // 2
            sfac = overrides.get("sfac", sfac)
            sd_en = overrides.get("sd_en", sd_en)
            tsh_en = overrides.get("tsh_en", tsh_en)
            if rubin_fp32 and r_const == 1 and k <= 1024 and n_kernel >= 65536:
                aim_base = max(aim_base, 2 * k)

        pre = (
            n_kernel if main_options.get("env_first", False) else 0,
            npad,
            k,
            rt["SCAP_"],
            rt["CMP_"],
            r_const,
            0,
            0,
            0,
            0,
            0,
        )
        if (
            lowp_tuning is not None
            and dtype is torch.float16
            and r_const == 1
            and not tpl[5]
            and main_options.get("p2")
        ):
            narrow_ctas = tpl[0] == 256 and tpl[2] == 4 and num_rows > 2 * num_sms
            single_wave = tpl[0] == 1024 and num_rows <= num_sms
            if main_options.get("dense") and (single_wave or narrow_ctas):
                # Coalesce the selected indices in shared memory before writing the output.
                main_options.update(staged_k=k, warp_rank=True)
            elif narrow_ctas and num_rows <= tpl[2] * num_sms:
                # Full-length rows reuse the host ladder. Short rows resolve their own length.
                main_options.update(envf=True, env_first=False)
        fp16_ladder = (
            lowp_tuning is not None
            and dtype is torch.float16
            and num_rows <= 2 * num_sms
            and main_options.get("vector_elems", 8) == 8
        )
        if rubin_fp32 or fp16_ladder or main_options.get("envf", False):
            blk_m, kpt_m, split_m = int(tpl[0]), int(tpl[4]), bool(tpl[5])
            scpb_m = _gvr_main_gate(blk_m, kpt_m, split_m)[0]
            if dtype is torch.float16 and blk_m >= 1024 and main_options.get("dense", False):
                # The dense FP16 histogram and staged output share the row's survivor storage.
                scpb_m = _fp16_dense_sampling_capacity(
                    scpb_m, int(tpl[3]), main_options.get("staged_k", 0)
                )
            e_smp, e_tgt, e_ss2, e_tgt2 = _main_env_samples(
                n_kernel, k, aim_base, sfac, amin, sd_en, scpb_m, r_const
            )
            if (
                lowp_tuning is not None
                and dtype is torch.bfloat16
                and k == 512
                and not split_m
                and main_options.get("staged_k")
                and not main_options.get("dense")
                and 2 * e_smp >= blk_m
            ):
                # Keep a margin above the second rung before trimming the staged survivor list.
                e_tgt = min(e_tgt, max(3 * e_tgt2 + 4, (3 * e_tgt + 2) // 4))
            if fp16_ladder and not split_m and e_smp:
                # Keep two sampled K-ranks of headroom and sample the center of each interval.
                target = max(2 * e_tgt2 + 2, (5 * e_tgt + 4) // 8)
                if target < e_tgt:
                    main_options["sample_center"] = True
                    e_tgt = target
            if (rubin_fp32 or fp16_ladder) and e_smp:
                main_options["envf"] = True
            if main_options.get("envf", False):
                vec_shift = 2 if dtype is torch.float32 else 3
                e_q = ((n_kernel >> vec_shift) + r_const - 1) // r_const if split_m else 0
                pre = (
                    n_kernel,
                    npad,
                    k,
                    rt["SCAP_"],
                    rt["CMP_"],
                    r_const,
                    e_smp,
                    e_tgt,
                    e_q,
                    e_ss2,
                    e_tgt2,
                )
        # TSHG (tpl[6]) is dead under varlen; normalize it out of the compile key.
        fn = dev.get_compiled(
            tpl[:6] + (False,) + (next_n, cr_shift, r_const),
            hint_free=True,
            **main_options,
        )
        tail = (aim_base, sfac, amin, sd_en, tsh_en)
        lc = ("main", fn, pre, tail)
        needs_workspace = r_const > 1
    return bind(lc, cluster_size, needs_workspace)


def route_bands(
    b: int,
    npad: int,
    k: int,
    n_lo: int | None = None,
    n_hi: int | None = None,
    num_sms: int = 148,
    sm_version: int = 100,
    *,
    device_index: int | None = None,
) -> list[tuple[int, int, dict[str, object]]]:
    """Enumerate maximal n-intervals on which route_static is constant.
    Dense O(n_hi - n_lo) scan of the pure host dispatch — an offline /
    engine-init tool (seconds for the 262144-token envelope), NOT a hot
    path. Returns [(n_lo, n_hi, static_plan), ...]."""
    lo = k + 1 if n_lo is None else max(n_lo, k + 1)
    hi = npad if n_hi is None else min(n_hi, npad)
    bands = []
    cur_key, cur_lo, cur_plan = None, lo, None
    for n in range(lo, hi + 1):
        st = route_static(b, n, npad, k, num_sms, sm_version, device_index=device_index)
        key = repr(st)
        if key != cur_key:
            if cur_key is not None:
                bands.append((cur_lo, n - 1, cur_plan))
            cur_key, cur_lo, cur_plan = key, n, st
    if cur_key is not None:
        bands.append((cur_lo, hi, cur_plan))
    return bands


# ===========================================================================
# ==== workspace ============================================================
# ===========================================================================
"""Per-device workspace slab for the multi-CTA SPLIT path.

Semantics:
  * ONE zero-initialised slab workspace per device, lazily allocated through
    the torch caching allocator;
  * keep-alive store: module dict `_ws_keep` (tensor refcount = keep-alive);
  * double-checked locking: lock-free hot-path load (a GIL-atomic dict get
    plays an acquire load), slow path re-checks under a mutex;
  * device index bounds `0 <= d < GVR_MAX_DEV` -- checked BEFORE the
    CUDA-ness of the tensor (run() resolves the default workspace before the
    input checks, so a CPU logits tensor dies here with "device index out of
    range: -1").

Concurrent STREAMS on one device that may both take the multi-CTA SPLIT path
must pass their own workspace via run_ws().

Size: workspace_bytes() = GVR_WS_BUF_OFF + MAXC*GCAP*sizeof(int2)
    = 2048 + 160*16384*8 = 20,973,568 B.

Kernel-facing view: the compiled main-family signature takes the workspace
as a 1-D contiguous int32 tensor (fake tensor dtype Int32, assumed_align=16
-- torch caching-allocator bases are 256B-aligned so the default slab always
satisfies it).  `kernel_view()` reproduces raw `workspace.data_ptr()`
semantics for arbitrary user tensors by aliasing the underlying storage at
the tensor's byte offset.
"""


# workspace geometry constants -- must match the device kernels
GVR_MAX_DEV = 64
_MAXC = 160
_GCAP = 16384
_GVR_WS_BUF_OFF = 2048
WS_BYTES = _GVR_WS_BUF_OFF + _MAXC * _GCAP * 8  # 20,973,568
assert WS_BYTES == 20_973_568

_mu = threading.Lock()  # slow-path mutex
_ws_keep = {}  # device index -> keep-alive int32 view


def workspace_bytes() -> int:
    """Workspace bytes required by the multi-CTA SPLIT path."""
    return WS_BYTES


def default_workspace(ref: torch.Tensor) -> torch.Tensor:
    """Per-device cached workspace slab.

    Returns the kernel-facing 1-D int32 view (zero-initialised on first use;
    the kernel restores the zeros it consumes, so one zeroing suffices for
    the lifetime of the cache entry)."""
    d = ref.get_device()
    if not (0 <= d < GVR_MAX_DEV):
        raise RuntimeError(f"device index out of range: {d}")
    ws = _ws_keep.get(d)  # hot path: one (GIL-atomic) load
    if ws is not None:
        return ws
    with _mu:  # slow path: double-checked
        ws = _ws_keep.get(d)
        if ws is not None:
            return ws
        # lazy zeros via the torch caching allocator, viewed int32 for the
        # DSL launch signature.
        buf = torch.zeros(WS_BYTES, dtype=torch.uint8, device=ref.device)
        ws = buf.view(torch.int32)
        _ws_keep[d] = ws  # keep-alive (ws_keep[d] = tensor)
        return ws


def validate_run_ws(workspace: torch.Tensor, logits: torch.Tensor) -> None:
    """Require contiguous, aligned scratch of sufficient size on the logits device."""
    if not (workspace.is_cuda and workspace.get_device() == logits.get_device()):
        raise RuntimeError("workspace must be a CUDA tensor on the same device")
    if not workspace.is_contiguous():
        raise RuntimeError("workspace must be contiguous")
    if workspace.numel() * workspace.element_size() < WS_BYTES:
        raise RuntimeError(f"workspace too small: need {WS_BYTES} bytes")
    if workspace.data_ptr() & 15:
        raise RuntimeError("workspace must be 16-byte aligned")


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    elements = tensor.numel()
    if not tensor.is_contiguous():
        elements = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return start, start + elements * tensor.element_size()


def _check_aliases(out: torch.Tensor, inputs: tuple[torch.Tensor, ...]) -> None:
    if not out.numel():
        return
    start, end = _byte_span(out)
    for tensor in inputs:
        if tensor.device == out.device and tensor.numel():
            other_start, other_end = _byte_span(tensor)
            if start < other_end and other_start < end:
                raise ValueError("output/workspace must not overlap other arguments")


def kernel_view(workspace: torch.Tensor) -> torch.Tensor:
    """Raw-pointer view of a user workspace tensor: alias the first WS_BYTES
    bytes at the tensor's data_ptr() as int32[WS_BYTES/4], ignoring
    dtype/shape.

    NOTE: the DSL-side fake tensor declares assumed_align=16, matching the
    validate_run_ws base-alignment check, so misaligned workspaces fail on
    the host with a clear message instead of at DSL conversion."""
    if (
        workspace.dtype is torch.int32
        and workspace.dim() == 1
        and workspace.is_contiguous()
        and workspace.storage_offset() == 0
        and workspace.numel() == WS_BYTES // 4
    ):
        return workspace  # already the canonical view
    off_bytes = workspace.storage_offset() * workspace.element_size()
    if off_bytes & 3:
        # unreachable past the 8B-alignment check for allocator-backed
        # storages; kept as a hard error rather than silent misalias.
        raise RuntimeError("workspace storage offset must be 4-byte aligned")
    t = torch.empty(0, dtype=torch.int32, device=workspace.device)
    t.set_(workspace.untyped_storage(), off_bytes // 4, (WS_BYTES // 4,))
    return t


def _reset_for_tests() -> None:
    """Drop cached slabs (tests only; NOT part of the C contract)."""
    with _mu:
        _ws_keep.clear()


# ===========================================================================
# ==== operator entry =======================================================
# ===========================================================================
"""Operator entry: input hardening, dispatch, and bind-once launch cache.

Hardening checks run in a fixed order with fixed predicates:
  1. all three tensors CUDA
  2. dtypes: logits f32, pre_idx i32, indices i32
  3. all 2-D
  4. all contiguous
  5. n_valid unwrap: python-int fast path (strict integral cast); Tensor
     path checks torch.cuda.is_current_stream_capturing() FIRST and fails
     loudly, else .item() (the D2H sync)
  6. b/npad from logits, k = pre_idx.size(1)
  7. b == 0 -> early no-op
  8. npad % 4 == 0 (float4 row loads)
  9. logits base 16-byte aligned
 10. pre_idx/indices batch dims match
 11. indices width >= k
 12. n_valid >= 0
 13. n = min(nv, npad) clamped in unbounded ints BEFORE any narrowing

Dispatch: route(b, n, npad, k, num_sms, sm_version) -> compile cache keyed on
(kernel family, constexpr tuple) in the device module -> bind-once launch
cache keyed on shape plus a packed device route profile: caches the compiled
callable + the prebuilt runtime-scalar arg pack as plain Python ints (never pre-wrapped
cutlass.Int32 -- the FFI per-argument cost is paid every call regardless;
pre-binding removes only route()/marshal-prep work).

Error contract: launch failures surface as exceptions WITH
(b, n, npad, k) context.

The device module is imported LAZILY (first shape that routes to it), so a
missing/broken module only fails when actually reached, with (b, n, npad, k)
context.  The per-family compiled ABIs are documented at each launcher
builder in _build_launcher; only the main family takes the workspace.
"""


# shape key (b, n, npad, k, packed device profile) -> (fn, args tuple, needs_ws)
_LAUNCH_CACHE = {}
_DUMMY_KV = {}
_DEVICE_PROFILE = {}
_DEVICE_PROFILE_SHIFT = 16
_DEVICE_NUM_SMS_MASK = (1 << _DEVICE_PROFILE_SHIFT) - 1


def _dummy_kv(dev_index, device):
    """Cached 1-element int32 tensor per device — the dead kv_lens slot of
    the extended gvr_main ABI in legacy (batch-uniform) mode."""
    t = _DUMMY_KV.get(dev_index)
    if t is None:
        t = torch.zeros(1, dtype=_I32, device=device)
        _DUMMY_KV[dev_index] = t
    return t


# hot-path local bindings: each torch.<attr> lookup costs ~0.1 us and the
# validation battery runs on EVERY call
_F32 = torch.float32
_I32 = torch.int32
_TENSOR = torch.Tensor
_is_capturing = torch.cuda.is_current_stream_capturing
_index = operator.index
_ws_hot = _ws_keep  # shared dict object (hot-path load)
_GVR_MAX_DEV = GVR_MAX_DEV
_get_device_properties = torch.cuda.get_device_properties


def _pack_device_profile(num_sms: int, sm_version: int) -> int:
    """Pack route topology into one cache-key integer."""
    if not 1 <= num_sms <= _DEVICE_NUM_SMS_MASK:
        raise RuntimeError(f"invalid SM count for device profile: {num_sms}")
    if sm_version < 1:
        raise RuntimeError(f"invalid SM version for device profile: {sm_version}")
    return (sm_version << _DEVICE_PROFILE_SHIFT) | num_sms


def _unpack_device_profile(profile: int) -> tuple[int, int]:
    """Return ``(SM count, SM version)`` from a packed cache key."""
    return profile & _DEVICE_NUM_SMS_MASK, profile >> _DEVICE_PROFILE_SHIFT


def _device_profile_key(dev_index: int) -> int:
    """Return the packed route profile, cached per CUDA device."""
    profile = _DEVICE_PROFILE.get(dev_index)
    if profile is None:
        properties = _get_device_properties(dev_index)
        num_sms = int(properties.multi_processor_count)
        sm_version = int(properties.major) * 10 + int(properties.minor)
        try:
            profile = _pack_device_profile(num_sms, sm_version)
        except RuntimeError as error:
            raise RuntimeError(f"device {dev_index} reports an invalid profile: {error}") from error
        _DEVICE_PROFILE[dev_index] = profile
    return profile


def _device_num_sms(dev_index: int) -> int:
    """Return the cached CUDA runtime-reported SM count."""
    return _unpack_device_profile(_device_profile_key(dev_index))[0]


def _device_prefill_wave_sms(dev_index: int) -> int:
    """Return the prefill tier budget of a CUDA device."""
    return _prefill_wave_sms(*_unpack_device_profile(_device_profile_key(dev_index)))


# ---------------------------------------------------------------------------
# per-family launcher builders (cold path: once per distinct shape key)
# ---------------------------------------------------------------------------
def _build_launcher(
    b, n, npad, k, num_sms, sm_version=100, det=False, *, device_index: int | None = None
):
    rd = route(b, n, npad, k, num_sms, sm_version, det=det, device_index=device_index)
    fam = rd["kernel"]
    tpl = tuple(rd["tpl"])
    rt = rd["rt"]
    if fam in ("reg", "regimg"):
        dev = _device()
        raw = dev.get_compiled__reg(tpl, det=det)

        # compiled ABI: (logits, pre_idx, kv_lens, out, n, CMP, QC,
        # smem_total) -- kv_lens is the dead varlen slot in batch-uniform
        # mode (cached dummy tensor)
        def fn(lg, pi, o, *a, _raw=raw):
            _raw(lg, pi, _dummy_kv(lg.get_device(), lg.device), o, *a)

        args = (rt["n"], rt["CMP"], rt["QC"], dev.STATIC_BYTES + rd["smem"])
        return (fn, args, False)
    if fam == "main":
        dev = _device()
        raw = dev.get_compiled(tpl, det=det, fused_k=k)

        # compiled ABI: (logits, pre_idx, out, ws, n, npad, k, SCAP_, CMP_,
        #                R, SMP, TGT, Q, SS2, TGT2,
        #                kv_lens, aim_base, sfac, amin, sd_en, tsh_en)
        # [SCAP_/CMP_ dead, ABI parity; the trailing varlen block is dead in
        #  legacy mode — a cached dummy kv_lens tensor + five zeros]
        def fn(lg, pi, o, w, *a, _raw=raw):
            _raw(lg, pi, o, w, *a, _dummy_kv(lg.get_device(), lg.device), 0, 0, 0, 0, 0)

        args = (
            rt["n"],
            rt["npad"],
            rt["k"],
            rt["SCAP_"],
            rt["CMP_"],
            rt["R"],
            rt["SMP"],
            rt["TGT"],
            rt["Q"],
            rt["SS2"],
            rt["TGT2"],
        )
        return (fn, args, True)
    if fam == "clus":
        dev = _device()
        # compile key carries the smem-extent scalars (scap/cmp_); compiled
        # ABI: (logits, pre_idx, kv_lens, out, n, npad, k, SCAP, CMP, SMP,
        #       TGT, Q, SS2, TGT2) -- NO workspace; kv_lens is the dead
        # varlen slot in batch-uniform mode (cached dummy tensor)
        fn = dev.get_compiled__clus(
            tpl, scap=rt["SCAP"], cmp_=rt["CMP"], det=det, wave_sms=wave_sms(num_sms, sm_version)
        )
        args = (
            rt["n"],
            rt["npad"],
            rt["k"],
            rt["SCAP"],
            rt["CMP"],
            rt["SMP"],
            rt["TGT"],
            rt["Q"],
            rt["SS2"],
            rt["TGT2"],
        )

        def _call(lg, pi, idx, _fn=fn, _args=args):
            _fn(lg, pi, _dummy_kv(lg.get_device(), lg.device), idx, *_args)

        return (_call, (), False)
    if fam == "reg_clus":
        dev = _device()
        # compiled ABI: (logits, pre_idx, kv_lens, out, n) -- kv_lens is the
        # dead varlen slot in batch-uniform mode (cached dummy tensor);
        # smem/k derived in-module
        fn = dev.get_compiled__regclus(tpl, det=det)
        n_arg = rt["n"]

        def _call(lg, pi, idx, _fn=fn, _n=n_arg):
            _fn(lg, pi, _dummy_kv(lg.get_device(), lg.device), idx, _n)

        return (_call, (), False)
    # unreachable: route() only emits the five families above
    raise RuntimeError(f"unknown dispatch family {fam!r}")


# ---------------------------------------------------------------------------
# shared implementation of the batch-uniform entries
# ---------------------------------------------------------------------------
def _run_impl(logits, pre_idx, n_valid, indices, ws, values=None, det=False, sorting=None):
    if not (logits.is_cuda and pre_idx.is_cuda and indices.is_cuda):
        raise RuntimeError("all tensors must be CUDA")
    if logits.dtype is not _F32:
        raise RuntimeError("logits must be float32")
    if pre_idx.dtype is not _I32:
        raise RuntimeError("pre_idx must be int32")
    if indices.dtype is not _I32:
        raise RuntimeError("indices must be int32")
    lsh, psh, ish = logits.shape, pre_idx.shape, indices.shape
    if not (len(lsh) == 2 and len(psh) == 2 and len(ish) == 2):
        raise RuntimeError("logits/pre_idx/indices must be 2-D")
    if not (logits.is_contiguous() and pre_idx.is_contiguous() and indices.is_contiguous()):
        raise RuntimeError("tensors must be contiguous")

    # n_valid unwrap: tensor path = D2H sync, illegal under CUDA graph
    # capture -- fail loudly instead of crashing the capture.
    if isinstance(n_valid, _TENSOR):
        if _is_capturing():
            raise RuntimeError(
                "tensor n_valid requires a D2H sync, illegal under CUDA "
                "graph capture — pass n_valid as a python int"
            )
        nv = int(n_valid.item())
    else:
        # strict integral cast (rejects floats/strings)
        nv = _index(n_valid)

    b, npad = lsh
    k = psh[1]
    if b == 0:  # empty batch: no-op
        return
    if npad & 3:
        raise RuntimeError(f"npad (logits stride) must be a multiple of 4, got {npad}")
    if logits.data_ptr() & 15:
        raise RuntimeError(
            "logits base must be 16-byte aligned (storage-offset views break the float4 row loads)"
        )
    if psh[0] != b or ish[0] != b:
        raise RuntimeError(f"batch dims must match: logits {b} pre_idx {psh[0]} indices {ish[0]}")
    if ish[1] < k:
        raise RuntimeError(f"indices width {ish[1]} < k={k} (k is pre_idx.size(1))")
    if nv < 0:
        raise RuntimeError(f"n_valid must be non-negative, got {nv}")
    # clamp BEFORE any narrowing (python ints are unbounded, so min() is the
    # exact 64-bit clamp)
    n = nv if nv < npad else npad

    # CUDA out-indexing mirror: every kernel derives O = out + row*k --
    # flat PACKED rows, ignoring the actual indices width.  The DSL kernels
    # index out[row, :] with the tensor's own row stride, so a wider
    # `indices` must be re-viewed packed (pure view, no copy; contiguity
    # already checked).
    if ish[1] != k:
        indices = indices.reshape(-1)[: b * k].view(b, k)

    # ---- optional values output (production parity, default OFF) ------------
    # dsa.py allocates the values scratch only for the non-CuTeDSL path, so
    # values stay opt-in. The indices are exact, so a gather epilogue
    # reproduces the in-kernel writeback bit-for-bit; the constexpr in-kernel
    # form rides the CUDA-graph per-row rewrite.
    if values is not None:
        if not values.is_cuda:
            raise RuntimeError("values must be CUDA")
        if values.dtype is not _F32:
            raise RuntimeError("values must be float32")
        vsh = values.shape
        if len(vsh) != 2 or not values.is_contiguous():
            raise RuntimeError("values must be 2-D contiguous")
        if vsh[0] != b:
            raise RuntimeError(f"batch dims must match: logits {b} values {vsh[0]}")
        if vsh[1] < k:
            raise RuntimeError(f"values width {vsh[1]} < k={k}")
        if vsh[1] != k:
            values = values.reshape(-1)[: b * k].view(b, k)

    # ---- n <= k short path (heuristicTopKDecode.cu parity) ------------------
    # Every valid position is in the top-K: emit identity indices and pad the
    # tail with -1 (the production pad convention; downstream treats -1 as
    # invalid). Order is contract-irrelevant — exactness is tie-interchangeable
    # SET semantics. Torch-op path for now; the CUDA-graph-safe per-row rewrite
    # moves this branch in-kernel (it cannot fall back per row inside a graph).
    if n <= k:
        if n > 0:
            indices[:, :n] = torch.arange(n, dtype=_I32, device=indices.device)
            if values is not None:
                values[:, :n] = logits[:, :n]
        if n < k:
            indices[:, n:] = -1
            if values is not None:
                values[:, n:] = torch.finfo(_F32).min  # -FLT_MAX pad
        return

    dev_index = logits.get_device()
    profile = _device_profile_key(dev_index)
    key = (b, n, npad, k, dev_index, profile) + ((True,) if det else ())
    lc = _LAUNCH_CACHE.get(key)
    if lc is None:
        num_sms, sm_version = _unpack_device_profile(profile)
        with torch.cuda.device(dev_index):
            lc = _build_launcher(
                b, n, npad, k, num_sms, sm_version, det=det, device_index=dev_index
            )
        _LAUNCH_CACHE[key] = lc
    fn, args, needs_ws = lc
    try:
        if needs_ws:
            fn(logits, pre_idx, indices, ws, *args)
        else:
            fn(logits, pre_idx, indices, *args)
    except Exception as e:
        raise RuntimeError(f"gvr_topk launch failed (b={b} n={n} npad={npad} k={k}): {e}") from e
    if sorting == "ascending":
        _sort_rows(indices)
    if values is not None:
        # same epilogue as run_varlen: a (never-expected) negative index
        # degrades to -FLT_MAX instead of a context-poisoning device assert
        idx64 = indices.to(torch.int64)
        values.copy_(logits.gather(1, idx64.clamp_min(0)))
        values.masked_fill_(indices < 0, torch.finfo(_F32).min)


# ---------------------------------------------------------------------------
# exports
# ---------------------------------------------------------------------------
def run(
    logits: torch.Tensor,
    pre_idx: torch.Tensor,
    n_valid: int,
    indices: torch.Tensor,
    values: torch.Tensor | None = None,
    deterministic: bool = False,
    sorting: str | None = None,
) -> None:
    """TESTING/BENCH ONLY — production callers must use ``run_varlen`` (per-request
    device kv_lens; this entry assumes one batch-uniform host ``n_valid``,
    which real serving batches do not satisfy).

    Fast 4-arg form.  ``values`` (optional DPS output, default None = OFF)
    mirrors the production values writeback; see _run_impl.
    The default per-device slab workspace is resolved FIRST (a CPU logits
    tensor therefore dies with 'device index out of range').
    Hot path inlines the device check + atomic load + cache hit; the slow
    path allocates under the workspace lock."""
    d = logits.get_device()
    if not 0 <= d < _GVR_MAX_DEV:  # checked on EVERY call
        raise RuntimeError(f"device index out of range: {d}")
    ws = _ws_hot.get(d)
    if ws is None:
        ws = default_workspace(logits)
    det = _check_det_args(deterministic, sorting)
    _run_impl(logits, pre_idx, n_valid, indices, ws, values, det, sorting)


def run_ws(
    logits: torch.Tensor,
    pre_idx: torch.Tensor,
    n_valid: int,
    indices: torch.Tensor,
    workspace: torch.Tensor,
    values: torch.Tensor | None = None,
    deterministic: bool = False,
    sorting: str | None = None,
) -> None:
    """TESTING/BENCH ONLY — production callers must use ``run_varlen(workspace=...)``.

    Explicit-workspace form for multi-stream callers."""
    validate_run_ws(workspace, logits)
    det = _check_det_args(deterministic, sorting)
    _run_impl(logits, pre_idx, n_valid, indices, kernel_view(workspace), values, det, sorting)


def _decode_pitch(logits: torch.Tensor) -> int:
    width = logits.shape[1]
    pitch = logits.stride(0)
    if logits.shape[0] == 1 and pitch != width:
        # PyTorch permits arbitrary outer strides on a singleton dimension.
        available = (
            logits.untyped_storage().nbytes() // logits.element_size() - logits.storage_offset()
        )
        if pitch < width or pitch > available:
            return width
    return pitch


def _decode_view(
    logits: torch.Tensor, pitch: int, *, error_type: type[Exception] = RuntimeError
) -> torch.Tensor:
    rows, width = logits.shape
    if pitch < width:
        raise error_type("logits row stride must cover the logical width")
    if pitch == width and logits.stride(0) == pitch:
        return logits
    need = logits.storage_offset() + rows * pitch
    if logits.untyped_storage().nbytes() // logits.element_size() < need:
        raise error_type("logits view storage too small to widen to its row stride")
    return logits.as_strided((rows, pitch), (pitch, 1))


def _decode_envelope(
    logits: torch.Tensor, kv_lens: torch.Tensor, max_seq_len: int | None, cr: int, pitch: int
) -> int:
    width = logits.shape[1]
    if max_seq_len is None:
        if _is_capturing():
            raise RuntimeError("run_varlen needs max_seq_len under CUDA graph capture")
        tokens = int(kv_lens.max().item())
    else:
        tokens = int(max_seq_len)
    # A wider pitch exposes padding; the logical width bounds valid reads.
    if pitch > width and tokens > width * cr:
        raise ValueError("decode envelope exceeds the logical scores width")
    columns = max(tokens // cr, 1)
    if max_seq_len is None:
        columns = 1 << max(columns - 1, 1).bit_length()
    return min(columns, width)


def run_varlen(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    next_n: int = 1,
    compress_ratio: int = 1,
    values: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    workspace: torch.Tensor | None = None,
    deterministic: bool = False,
    sorting: str | None = None,
    wide_cta_rows: bool = False,
    pdl: bool = False,
    r_cap: int = 0,
    finalize: dict | None = None,
) -> None:
    """Run hint-free self-sampling Top-K with per-request device KV lengths.

    ``deterministic=True`` selects the deterministic kernels (fixed selected set — ties broken by the
    smaller index — and a fixed per-route output order); ``sorting="ascending"`` additionally sorts
    every row (requires deterministic). The default path is the original kernel, unchanged.
    ``wide_cta_rows=True`` opts non-split gvr_main plans of ``_WIDE_CTA_ROWS``-row batches into
    1,024-thread CTAs; Rubin retains the sampling slab for envelopes <= 16K at K <= 1,024.
    FP32 only: ``pdl`` (see ``_varlen_launcher``), ``r_cap`` (see ``route``) and ``finalize``
    (CSA2's paged finalize, run by a clus launch that then sets ``finalize["done"]``).

    Row semantics (mirror of ``heuristicTopKDecode.cu`` and the in-tree
    ``cute_dsl_gvr_topk_decode`` runner):

      ``num_rows = logits.shape[0]``, ``batch = num_rows // next_n``;
      ``kv_lens`` int32 ``[batch]`` — per-request TOTAL cache length in
      UNCOMPRESSED token space (dsa.py ``metadata.kv_lens_cuda_runtime``,
      not new-token seq_lens); row ``r`` uses
      ``n_r = (kv_lens[r // next_n] - next_n + (r % next_n) + 1) //
      compress_ratio`` valid entries (cr 1 = DSv3.2, 4 = DSv4 Flash/Pro);
      the bracket is derived from the current row itself (register families
      use resident scores; streaming families do not consume a temporal
      hint on the accept path); ``k`` comes from
      ``indices.shape[1]``;
      per-row ``n_r <= k`` takes the short path (identity + ``-1`` tail).

    Optional FP32 ``values`` are packed in the first ``num_rows * k`` elements
    of the contiguous output buffer. Row ``r`` starts at element ``r * k``.

    The per-row in-kernel engine launches once for the whole batch. Each CTA
    reads its row's kv_len on device and re-derives the sampling ladder (route_dynamic
    formula mirror), so with ``max_seq_len`` given (a capture-stable engine
    constant, e.g. dsa.py's ``indexer_max_seq_len``) the call performs NO
    host reads.  Without ``max_seq_len`` the envelope comes from ONE
    ``kv_lens.max()`` host read (documented sync, refused under capture).

    The 16-bit dtypes (bfloat16, float16) use the shared kernel templates with 16-bit
    tuning; they require a row stride divisible by eight and a 16-byte aligned base;
    optional values remain FP32, and ``deterministic`` / ``sorting`` raise (float32 only).
    Input conversion, if needed, belongs to the caller.

    KNOWN LIMITATION: on rows containing NaN logits the selected index SET
    can differ from ``heuristicTopKDecode.cu`` (both kernels order NaNs
    implementation-specifically). Finite inputs — including +/-inf and
    denormals — are tie-aware exact.

    CONTRACT: correct and dispatched for any ``num_rows``
    (BS 1..1024+ x next_n) and any envelope up to 1M kv tokens.  Family
    selection (streaming main / clustered register-resident) is a pure
    function of the capture-stable launcher key.
    """
    if logits.dtype is not torch.float32:
        if logits.dtype in _DTYPES_16BIT:
            if deterministic or sorting is not None:
                raise RuntimeError("deterministic mode requires float32 logits")
            return _run_varlen_16bit(
                logits,
                kv_lens,
                indices,
                next_n=next_n,
                compress_ratio=compress_ratio,
                values=values,
                max_seq_len=max_seq_len,
                workspace=workspace,
            )
        raise RuntimeError(f"logits must be float32, bfloat16 or float16 (got {logits.dtype})")
    if not (isinstance(kv_lens, _TENSOR) and kv_lens.is_cuda):
        raise RuntimeError("kv_lens must be a CUDA tensor")
    if kv_lens.dtype is not _I32:
        raise RuntimeError("kv_lens must be int32")
    if kv_lens.dim() != 1:
        raise RuntimeError("kv_lens must be 1-D")
    nn = _index(next_n)
    cr = _index(compress_ratio)
    if nn < 1:
        raise RuntimeError(f"next_n must be >= 1, got {nn}")
    if cr not in (1, 4):
        raise RuntimeError(f"compress_ratio must be 1 (DSv3.2) or 4 (DSv4), got {cr}")
    if len(logits.shape) != 2:
        raise RuntimeError("logits must be 2-D")
    num_rows = logits.shape[0]
    if num_rows == 0:
        return
    if num_rows % nn:
        raise RuntimeError(f"num_rows {num_rows} not divisible by next_n {nn}")
    batch = num_rows // nn
    if kv_lens.shape[0] != batch:
        raise RuntimeError(f"kv_lens length {kv_lens.shape[0]} != num_rows/next_n = {batch}")
    d = logits.get_device()
    if not 0 <= d < _GVR_MAX_DEV:
        raise RuntimeError(f"device index out of range: {d}")
    if workspace is not None:
        # multi-stream escape hatch (run_ws parity): concurrent varlen
        # launches on one device must not share the SPLIT publish slab
        validate_run_ws(workspace, logits)
        ws = kernel_view(workspace)
    else:
        ws = _ws_hot.get(d)
        if ws is None:
            ws = default_workspace(logits)

    # ---- per-row in-kernel engine (gvr_main varlen port) ----------------
    # Full validation battery (the engine bypasses _run_impl — every
    # check the batch-uniform path enforces is replayed here; the
    # batch-dim check is CRITICAL: the kernel grid comes from
    # logits.shape[0], so a short indices/values tensor would be written
    # out of bounds).
    if not (logits.is_cuda and indices.is_cuda):
        raise RuntimeError("all tensors must be CUDA")
    if logits.dtype is not _F32 or indices.dtype is not _I32:
        raise RuntimeError("logits must be float32; indices must be int32")
    if len(indices.shape) != 2 or indices.shape[0] != num_rows:
        raise RuntimeError(
            f"indices must be [num_rows={num_rows}, >=k], got {tuple(indices.shape)}"
        )
    k = indices.shape[1]
    if not (indices.is_contiguous() and kv_lens.is_contiguous()):
        raise RuntimeError("indices/kv_lens must be contiguous")
    if indices.data_ptr() & 15:
        raise RuntimeError("indices base must be 16-byte aligned")
    # logits: accept row-major views with a wider row stride (the DSL
    # paged-MQA logits arena is 256-aligned and column-sliced — a legal
    # NON-contiguous view). The kernel only needs (base, row stride):
    # widen back to a compact [rows, stride] view over the same storage;
    # the tail columns are never classified (per-row n gates all reads).
    if logits.stride(1) != 1:
        raise RuntimeError("logits inner stride must be 1")
    npad = _decode_pitch(logits)
    lg = _decode_view(logits, npad)
    if npad & 3:
        raise RuntimeError(f"npad (logits row stride) must be a multiple of 4, got {npad}")
    if lg.data_ptr() & 15:
        raise RuntimeError("logits base must be 16-byte aligned")
    if values is not None:
        if not values.is_cuda or values.dtype is not _F32:
            raise RuntimeError("values must be CUDA float32")
        if (
            len(values.shape) != 2
            or values.shape[0] != num_rows
            or values.shape[1] < k
            or not values.is_contiguous()
        ):
            raise RuntimeError(
                f"values must be contiguous [num_rows={num_rows}, >=k], got {tuple(values.shape)}"
            )
    if kv_lens.device != logits.device or indices.device != logits.device:
        raise RuntimeError("logits, kv_lens and indices must be on the same CUDA device")
    if values is not None and values.device != logits.device:
        raise RuntimeError("values must be on the same CUDA device as logits")
    _check_aliases(indices, (lg, kv_lens))
    if values is not None:
        values = values.view(-1)[: indices.numel()].view_as(indices)
        _check_aliases(values, (lg, kv_lens, indices))
    if workspace is not None:
        _check_aliases(ws, (lg, kv_lens, indices) + (() if values is None else (values,)))
    n_env = _decode_envelope(logits, kv_lens, max_seq_len, cr, npad)
    det = _check_det_args(deterministic, sorting)
    pdl = bool(pdl) and not det
    r_cap = max(0, int(r_cap))
    profile = _device_profile_key(d)
    key = (num_rows, npad, k, n_env, nn, cr, d, profile) + _varlen_key_flags(
        det, wide_cta_rows, pdl, r_cap
    )
    lc = _VARLEN_CACHE.get(key)
    if lc is None:
        if _is_capturing():
            raise RuntimeError(
                "varlen launcher not compiled for this shape — warm up before CUDA graph capture"
            )
        num_sms, sm_version = _unpack_device_profile(profile)
        with torch.cuda.device(d):
            lc = _varlen_launcher(
                num_rows,
                npad,
                k,
                n_env,
                nn,
                cr,
                num_sms,
                sm_version,
                device_index=d,
                det=det,
                wide_cta_rows=wide_cta_rows,
                pdl=pdl,
                r_cap=r_cap,
            )
    idx = indices
    if idx.shape[1] != k:
        idx = idx.reshape(-1)[: num_rows * k].view(num_rows, k)
    # Hint-free engines do not read the compiled kernel's pre_idx ABI slot.
    pre_arg = idx
    if lc[0] in ("reg_clus", "complement"):
        # compiled ABI: (logits, pre_idx, kv_lens, out, n_envelope)
        lc[1](lg, pre_arg, kv_lens, idx, lc[2])
    elif lc[0] == "reg":
        # compiled ABI: (logits, pre_idx, kv_lens, out, n_env, CMP, QC, smem)
        lc[1](lg, pre_arg, kv_lens, idx, *lc[2])
    elif lc[0] == "clus":
        # compiled ABI: (logits, pre_idx, kv_lens, out, n_env, npad, k,
        #                SCAP, CMP, dead DYN x5)
        fn = None
        if finalize is not None and not det and k % 2 == 0 and k <= 1024:
            # Each row's rank-0 CTA also runs CSA2's paged finalize (not compiled in a capture).
            tpl, compile_kwargs = lc[3]
            fn = _device().get_compiled__clus(
                tpl,
                **compile_kwargs,
                fin_k=k,
                fin_page=int(finalize["page"]),
                cached_only=_is_capturing(),
            )
        if fn is not None:
            valid = finalize["valid"].view(torch.uint8)
            fn(
                lg,
                pre_arg,
                kv_lens,
                idx,
                *lc[2],
                valid.reshape(-1),
                finalize["visible"],
                int(finalize["width"]),
                int(valid.stride(0)),
            )
            finalize["done"] = True
        else:
            lc[1](lg, pre_arg, kv_lens, idx, *lc[2])
    else:
        _, fn, pre, tail = lc
        fn(lg, pre_arg, idx, ws, *pre, kv_lens, *tail)
    if sorting == "ascending":
        _sort_rows(idx)
    if values is not None:
        idx64 = idx.to(torch.int64)
        values.copy_(lg.gather(1, idx64.clamp_min(0)))
        values.masked_fill_(idx < 0, torch.finfo(_F32).min)
    return


def _run_varlen_16bit(
    logits: torch.Tensor,
    kv_lens: torch.Tensor,
    indices: torch.Tensor,
    next_n: int = 1,
    compress_ratio: int = 1,
    values: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    workspace: torch.Tensor | None = None,
) -> None:
    """16-bit (bfloat16 / float16) entry specialization preserving the FP32 hot path in ``run_varlen``.

    Same per-row varlen contract;
    16-bit logits read directly by the device code and widened only in
    registers. Optional values are CUDA float32, with the same flattened
    output view and -FLT_MAX padding as FP32 decode. Supplying
    max_seq_len avoids device-to-host reads; use the exact uncompressed
    envelope, not the padded storage width, to preserve dispatch."""
    if logits.dtype not in _DTYPES_16BIT:
        raise RuntimeError(
            f"logits must be bfloat16 or float16 (got {logits.dtype}); fp32 -> run_varlen"
        )
    if not (isinstance(kv_lens, _TENSOR) and kv_lens.is_cuda):
        raise RuntimeError("kv_lens must be a CUDA tensor")
    if kv_lens.dtype is not _I32:
        raise RuntimeError("kv_lens must be int32")
    if kv_lens.dim() != 1:
        raise RuntimeError("kv_lens must be 1-D")
    nn = _index(next_n)
    cr = _index(compress_ratio)
    if nn < 1:
        raise RuntimeError(f"next_n must be >= 1, got {nn}")
    if cr not in (1, 4):
        raise RuntimeError(f"compress_ratio must be 1 (DSv3.2) or 4 (DSv4), got {cr}")
    if len(logits.shape) != 2:
        raise RuntimeError("logits must be 2-D")
    num_rows = logits.shape[0]
    if num_rows == 0:
        return
    if not logits.is_cuda:
        raise RuntimeError("logits must be CUDA")
    if num_rows % nn:
        raise RuntimeError(f"num_rows {num_rows} not divisible by next_n {nn}")
    batch = num_rows // nn
    if kv_lens.shape[0] != batch:
        raise RuntimeError(f"kv_lens length {kv_lens.shape[0]} != num_rows/next_n = {batch}")
    if kv_lens.device != logits.device or indices.device != logits.device:
        raise RuntimeError("logits, kv_lens and indices must be on the same CUDA device")
    if values is not None and values.device != logits.device:
        raise RuntimeError("values must be on the same CUDA device as logits")
    d = logits.get_device()
    if not 0 <= d < _GVR_MAX_DEV:
        raise RuntimeError(f"device index out of range: {d}")
    if workspace is not None:
        validate_run_ws(workspace, logits)
        ws = kernel_view(workspace)
    else:
        ws = _ws_hot.get(d)
        if ws is None:
            ws = default_workspace(logits)
    if indices.dtype is not _I32:
        raise RuntimeError("indices must be int32")
    if len(indices.shape) != 2 or indices.shape[0] != num_rows:
        raise RuntimeError(
            f"indices must be [num_rows={num_rows}, >=k], got {tuple(indices.shape)}"
        )
    k = indices.shape[1]
    if not (indices.is_contiguous() and kv_lens.is_contiguous()):
        raise RuntimeError("indices/kv_lens must be contiguous")
    if indices.data_ptr() & 15:
        raise RuntimeError("indices base must be 16-byte aligned")
    if logits.stride(1) != 1:
        raise RuntimeError("logits inner stride must be 1")
    npad = _decode_pitch(logits)
    lg = _decode_view(logits, npad)
    if npad & 7:
        raise RuntimeError(f"npad (logits row stride) must be a multiple of 8, got {npad}")
    if lg.data_ptr() & 15:
        raise RuntimeError("logits base must be 16-byte aligned")
    if values is not None:
        if not values.is_cuda or values.dtype is not _F32:
            raise RuntimeError("values must be CUDA float32")
        if (
            len(values.shape) != 2
            or values.shape[0] != num_rows
            or values.shape[1] < k
            or (not values.is_contiguous())
        ):
            raise RuntimeError(
                f"values must be contiguous [num_rows={num_rows}, >=k], got {tuple(values.shape)}"
            )
    _check_aliases(indices, (lg, kv_lens))
    if values is not None:
        values = values.view(-1)[: indices.numel()].view_as(indices)
        _check_aliases(values, (lg, kv_lens, indices))
    if workspace is not None:
        _check_aliases(ws, (lg, kv_lens, indices) + (() if values is None else (values,)))
    n_env = _decode_envelope(logits, kv_lens, max_seq_len, cr, npad)
    profile = _device_profile_key(d)
    key = (num_rows, npad, k, n_env, nn, cr, d, profile)
    lc = _varlen_cache_for(logits.dtype).get(key)
    if lc is None:
        if _is_capturing():
            raise RuntimeError(
                "varlen launcher not compiled for this shape — warm up before CUDA graph capture"
            )
        # Serialize cold compilation across 16-bit families. Shared-memory layouts
        # are instance constants; warmed launches never take the lock.
        with _COMPILE_LOCK_16BIT, torch.cuda.device(d):
            num_sms, sm_version = _unpack_device_profile(profile)
            lc = _varlen_launcher(
                num_rows,
                npad,
                k,
                n_env,
                nn,
                cr,
                num_sms,
                sm_version,
                dtype=logits.dtype,
                device_index=d,
            )
    idx = indices
    if idx.shape[1] != k:
        idx = idx.reshape(-1)[: num_rows * k].view(num_rows, k)
    pre_arg = idx
    if lc[0] in ("reg_clus", "complement"):
        lc[1](lg, pre_arg, kv_lens, idx, lc[2])
    elif lc[0] == "reg":
        lc[1](lg, pre_arg, kv_lens, idx, *lc[2])
    elif lc[0] == "clus":
        lc[1](lg, pre_arg, kv_lens, idx, *lc[2])
    else:
        _, fn, pre, tail = lc
        fn(lg, pre_arg, idx, ws, *pre, kv_lens, *tail)
    if values is not None:
        idx64 = idx.to(torch.int64)
        values.copy_(lg.gather(1, idx64.clamp_min(0)))
        values.masked_fill_(idx < 0, torch.finfo(_F32).min)
    return


def run_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    max_row_len: int | None = None,
    workspace: torch.Tensor | None = None,
    deterministic: bool = False,
    sorting: str | None = None,
) -> None:
    """Hint-free self-sampling Top-K for prefill: row ``r`` selects the Top-K of
    ``logits[r, ks:ke]`` (compressed columns) into the local frame (column - ks)
    with a -1 pad; ``nv <= k`` rows get the identity, as ``indexer_topk_prefill``.
    Logits are float32 (row stride a multiple of 4) or 16-bit (bfloat16 / float16,
    row stride a multiple of 8, index_topk >= 8), 16-byte aligned base, unit inner stride. No device reads,
    never compiles under capture; trusts 0 <= ks <= ke <= shape[1].
    ``deterministic`` / ``sorting`` as in ``run_varlen`` (float32 only)."""
    det = _check_det_args(deterministic, sorting)
    if logits.dtype not in _DTYPE_TAG:
        raise RuntimeError(f"logits must be float32, bfloat16 or float16 (got {logits.dtype})")
    dtype_tag = _DTYPE_TAG[logits.dtype]
    if logits.dtype in _DTYPES_16BIT and det:
        raise RuntimeError("deterministic mode requires float32 logits")
    elems16 = 16 // logits.element_size()  # elements per 16-byte vector
    for _nm, _t in (("row_starts", row_starts), ("row_ends", row_ends)):
        if not (isinstance(_t, _TENSOR) and _t.is_cuda):
            raise RuntimeError(f"{_nm} must be a CUDA tensor")
        if _t.dtype is not _I32:
            raise RuntimeError(f"{_nm} must be int32")
        if _t.dim() != 1:
            raise RuntimeError(f"{_nm} must be 1-D")
        if not _t.is_contiguous():
            raise RuntimeError(f"{_nm} must be contiguous")
    if len(logits.shape) != 2:
        raise RuntimeError("logits must be 2-D")
    num_rows = logits.shape[0]
    if num_rows == 0:
        return
    if row_starts.shape[0] != num_rows or row_ends.shape[0] != num_rows:
        raise RuntimeError(
            f"row_starts/row_ends length must equal logits.shape[0]={num_rows}, "
            f"got {row_starts.shape[0]}/{row_ends.shape[0]}"
        )
    if not (logits.is_cuda and indices.is_cuda):
        raise RuntimeError("all tensors must be CUDA")
    if indices.dtype is not _I32:
        raise RuntimeError("indices must be int32")
    if len(indices.shape) != 2 or indices.shape[0] != num_rows:
        raise RuntimeError(f"indices must be [num_rows={num_rows}, k], got {tuple(indices.shape)}")
    if not indices.is_contiguous():
        raise RuntimeError("indices must be contiguous")
    k = indices.shape[1]
    if k < 4 or (k & 3):
        raise RuntimeError(f"index_topk must be a multiple of 4 and >= 4, got {k}")
    if logits.dtype in _DTYPES_16BIT and k < 8:
        # a 16-bit window shorter than one 8-element vector past its lead runs in the tail
        # loop, which does not mask the lead lanes
        raise RuntimeError(f"16-bit prefill requires index_topk >= 8, got {k}")
    if indices.data_ptr() & 15:
        raise RuntimeError("indices base must be 16-byte aligned")
    if logits.stride(1) != 1:
        raise RuntimeError("logits inner stride must be 1")
    # key on stride(0) for every row count: DeepGEMM prefill rows are 1024B-aligned
    # with slack, including single-row odd-width tiles.
    npad = logits.stride(0)
    if npad % elems16:
        raise RuntimeError(
            f"npad (logits row stride) must be a multiple of {elems16} for {logits.dtype}, got {npad}"
        )
    if logits.data_ptr() & 15:
        raise RuntimeError("logits base must be 16-byte aligned")
    d = logits.get_device()
    if not 0 <= d < _GVR_MAX_DEV:
        raise RuntimeError(f"device index out of range: {d}")
    lg = logits
    if logits.shape[1] != npad:
        need = logits.storage_offset() + num_rows * npad
        if logits.untyped_storage().size() // logits.element_size() < need:
            raise RuntimeError("logits view storage too small to widen to its row stride")
        lg = logits.as_strided((num_rows, npad), (npad, 1), logits.storage_offset())
    _check_aliases(indices, (lg, row_starts, row_ends))
    if workspace is not None:
        validate_run_ws(workspace, logits)
        ws = kernel_view(workspace)
        _check_aliases(ws, (lg, row_starts, row_ends, indices))
    else:
        ws = _ws_hot.get(d)
        if ws is None:
            ws = default_workspace(logits)
    n_env = _index(max_row_len) if max_row_len is not None else logits.shape[1]
    n_env = min(max(n_env, 1), npad)
    n_bucket = _prefill_bucket(n_env)
    num_sms, sm_version = _unpack_device_profile(_device_profile_key(d))
    wave = _prefill_wave_sms(num_sms, sm_version)
    for r0 in range(0, num_rows, _PREFILL_ROW_SLAB):
        r1 = min(r0 + _PREFILL_ROW_SLAB, num_rows)
        tier = _prefill_tier(r1 - r0, n_env, k, wave)
        v16 = _prefill_v16(tier, logits.dtype, npad)
        lc = _PREFILL_CACHE.get(_prefill_cache_key(tier, k, n_bucket, dtype_tag, det, v16, wave))
        if lc is None:
            if _is_capturing():
                raise RuntimeError(
                    "prefill launcher not compiled for this shape — warm up "
                    "before CUDA graph capture"
                )
            lc = _prefill_launcher(tier, k, n_bucket, logits.dtype, det, v16, num_sms, sm_version)
        _, fn, (scap, cmp_), tail = lc
        # varlen main ABI: pre_idx slot = row_ends, kv_lens slot = row_starts;
        # only npad / k / SCAP_ / CMP_ matter (R=1), the other scalars are dead.
        pre = (0, npad, k, scap, cmp_, 1, 0, 0, 0, 0, 0)
        fn(lg[r0:r1], row_ends[r0:r1], indices[r0:r1], ws, *pre, row_starts[r0:r1], *tail)
    if sorting is not None:
        _sort_rows(indices)
    return


def prefill_ready(
    logits: torch.Tensor,
    indices: torch.Tensor,
    max_row_len: int | None = None,
    deterministic: bool = False,
) -> bool:
    """True iff ``run_prefill(logits, ..., indices, max_row_len)`` would launch
    without compiling — the same (tier, k, envelope bucket, dtype) keys it looks up, so
    a caller can route around the engine under CUDA graph capture. Host-only.
    Pass the same ``max_row_len`` as the ``run_prefill`` call (the envelope
    bucket, and with it the tier, is derived from it)."""
    num_rows = logits.shape[0]
    if num_rows == 0:
        return True
    k = indices.shape[1]
    npad = logits.stride(0)
    dtype_tag = _DTYPE_TAG.get(logits.dtype)
    if dtype_tag is None:
        return False
    n_env = _index(max_row_len) if max_row_len is not None else logits.shape[1]
    n_env = min(max(n_env, 1), max(npad, 1))
    n_bucket = _prefill_bucket(n_env)
    wave = _device_prefill_wave_sms(logits.get_device())
    for r0 in range(0, num_rows, _PREFILL_ROW_SLAB):
        tier = _prefill_tier(min(r0 + _PREFILL_ROW_SLAB, num_rows) - r0, n_env, k, wave)
        v16 = _prefill_v16(tier, logits.dtype, npad)
        key = _prefill_cache_key(tier, k, n_bucket, dtype_tag, bool(deterministic), v16, wave)
        if key not in _PREFILL_CACHE:
            return False
    return True


def varlen_ready(
    logits: torch.Tensor,
    indices: torch.Tensor,
    next_n: int = 1,
    compress_ratio: int = 1,
    max_seq_len: int | None = None,
    deterministic: bool = False,
    wide_cta_rows: bool = False,
    pdl: bool = False,
    r_cap: int = 0,
) -> bool:
    """True iff ``run_varlen(logits, kv_lens, indices, next_n, compress_ratio,
    max_seq_len=max_seq_len, deterministic=deterministic, wide_cta_rows=wide_cta_rows, pdl=pdl,
    r_cap=r_cap)`` without a workspace would launch without compiling: the launcher key it looks
    up (rows, row stride, k, envelope, next_n, compression, device profile, dtype, det,
    wide_cta_rows, pdl, r_cap) is cached and the device's default workspace exists, so a caller
    can route around the engine under CUDA graph capture. Host-only. Without ``max_seq_len``
    run_varlen reads ``kv_lens.max()`` on the host, so the answer is False."""
    if logits.dim() != 2 or indices.dim() != 2:
        return False
    num_rows = logits.shape[0]
    if num_rows == 0:
        return True
    low = logits.dtype in _DTYPES_16BIT
    if max_seq_len is None or logits.dtype not in _DTYPE_TAG or (low and deterministic):
        return False
    nn = _index(next_n)
    cr = _index(compress_ratio)
    d = logits.get_device()
    if nn < 1 or num_rows % nn or cr not in (1, 4) or not 0 <= d < _GVR_MAX_DEV:
        return False
    npad = _decode_pitch(logits)
    if npad > logits.shape[1] and max_seq_len > logits.shape[1] * cr:
        return False
    n_env = min(max(int(max_seq_len) // cr, 1), logits.shape[1])
    k = indices.shape[1]
    profile = _device_profile_key(d)
    if low:
        key = (num_rows, npad, k, n_env, nn, cr, d, profile)
    else:
        key = (num_rows, npad, k, n_env, nn, cr, d, profile) + _varlen_key_flags(
            deterministic, wide_cta_rows, bool(pdl) and not deterministic, max(0, int(r_cap))
        )
    return key in _varlen_cache_for(logits.dtype) and d in _ws_hot


__all__ = [
    "route",
    "route_static",
    "route_dynamic",
    "route_split",
    "route_bands",
    "run",
    "run_ws",
    "run_varlen",
    "run_prefill",
    "prefill_ready",
    "varlen_ready",
    "warmup_varlen",
    "warmup_prefill",
    "workspace_bytes",
    "WS_BYTES",
    "default_workspace",
    "validate_run_ws",
    "kernel_view",
]


# --------------------------------------------------------------------------
# warmup: pre-compile the varlen engine for an engine envelope so no live
# request pays the first-touch DSL JIT (mirrors warmup_heuristic_topk_decode
# and warmup_cute_dsl_radix_topk). Idempotent per (device, geometry) key.
# CUDA-graph capture warmup naturally compiles the captured batch sizes;
# this covers the eager/first-touch path (num_rows defaults to (1,)).
_VARLEN_WARMUP_DONE: dict[tuple, int] = {}  # Largest successfully warmed FP32 row per geometry.
_VARLEN_WARMUP_DONE_BF16: set = set()
_VARLEN_WARMUP_DONE_FP16: set = set()
_VARLEN_WARMUP_LOCK = threading.Lock()


def _varlen_warmup_done_for(dtype: torch.dtype) -> set:
    """Warmup done-set of one 16-bit logits dtype; module globals read at call time (tests patch them)."""
    return _VARLEN_WARMUP_DONE_FP16 if dtype is torch.float16 else _VARLEN_WARMUP_DONE_BF16


def warmup_varlen(
    top_k: int,
    max_seq_len: int,
    compress_ratio: int = 1,
    next_n: int = 1,
    num_rows_list: Sequence[int] = (1,),
    row_stride: int | None = None,
    deterministic: bool = False,
    *,
    dtype: torch.dtype = torch.float32,
    wide_cta_rows: bool = False,
) -> None:
    """TESTING/INIT ONLY — compile the varlen engine's envelope tuples.

    One tiny real launch per requested ``num_rows`` (compile keys do not
    depend on tensor contents). Uses the current CUDA device. The done-key
    is recorded only after every launch succeeds, so a failed or interrupted
    warmup is retried on the next call instead of short-circuiting to an
    uncompiled engine.

    ``row_stride`` must be the logits row stride the serving producer will
    emit: the launcher key includes it, so a warmup at a different stride
    compiles a variant dispatch never looks up. Callers that know the
    producer layout (e.g. the DSL paged-MQA arena's 256-element rounding)
    must pass it; the 64-element default only matches producers that round
    the same way. ``deterministic`` and ``wide_cta_rows`` are launcher-key
    parts too and must match the dispatch's.

    ``dtype`` (keyword-only) selects the float32, bfloat16 or float16 engines. The 16-bit
    dtypes launch every requested row count (no band enumeration), need a row stride that is
    a multiple of 8 and reject ``deterministic``.
    """
    if dtype not in _DTYPE_TAG:
        raise RuntimeError(f"decode warmup requires float32, bfloat16 or float16, got {dtype}")
    low = dtype in _DTYPES_16BIT
    if low and deterministic:
        raise RuntimeError("deterministic mode requires float32 logits")
    dev = torch.cuda.current_device()
    profile = _device_profile_key(dev)
    num_sms, sm_version = _unpack_device_profile(profile)
    if low:
        k = operator.index(top_k)
        nn = operator.index(next_n)
        cr = operator.index(compress_ratio)
        envelope = operator.index(max_seq_len)
        if nn < 1 or cr not in (1, 4):
            raise RuntimeError("next_n must be positive and compress_ratio must be 1 or 4")
        if k < 1 or envelope < 0:
            raise RuntimeError("top_k must be positive and max_seq_len must be nonnegative")
        req_rows = sorted({max(operator.index(r) // nn * nn, nn) for r in num_rows_list})
        if not req_rows:
            return
        n_env = max(envelope // cr, 1)
        npad = (n_env + 63) // 64 * 64 if row_stride is None else operator.index(row_stride)
        if npad < n_env or npad % 8:
            raise RuntimeError(f"row_stride must be a multiple of 8 >= {n_env}, got {npad}")
        rows_list = []
        warmup_keys = []
        with _VARLEN_WARMUP_LOCK:
            for rows in req_rows:
                key = (rows, npad, k, n_env, nn, cr, dev, profile)
                if (
                    key in _varlen_warmup_done_for(dtype)
                    and key in _varlen_cache_for(dtype)
                    and dev in _ws_hot
                ):
                    continue
                rows_list.append(rows)
                warmup_keys.append(key)
        bands_done = not rows_list
    else:
        nn = max(1, int(next_n))
        # round each request down to a next_n multiple (min next_n) and dedup
        req_rows = sorted({max(int(r) - int(r) % nn, nn) for r in num_rows_list})
        if not req_rows:
            return
        # BAND-AWARE enumeration: the engine compile key depends on the plan's
        # constexpr tuple (+ r_const family axis), NOT on the exact row count, so
        # warming ONE representative row per distinct engine key covers every row
        # count up to the largest request. Representatives are the first row of
        # each band, which keeps the warmup allocation bounded (~a few hundred
        # rows) even when CUDA-graph batch lists reach thousands of rows.
        n_env_c = max(1, int(max_seq_len) // int(compress_ratio))
        npad_c = (n_env_c + 63) // 64 * 64 if row_stride is None else int(row_stride)
        if npad_c < n_env_c or npad_c % 4:
            raise RuntimeError(
                f"row_stride must be a float4-multiple >= n_env={n_env_c}, got {npad_c}"
            )
        npad = npad_c
        r_max = req_rows[-1]
        key = (
            dev,
            int(top_k),
            int(max_seq_len),
            int(compress_ratio),
            nn,
            npad,
            profile,
            bool(deterministic),
            bool(wide_cta_rows),
        )
        with _VARLEN_WARMUP_LOCK:
            warmed_rows = _VARLEN_WARMUP_DONE.get(key, 0) if dev in _ws_hot else 0
        rows_list = []
        seen_keys = set()
        # A completed warmup covers every band through warmed_rows. Extending
        # it launches only binaries whose first representative lies above that row.
        candidates = range(nn, r_max + 1, nn) if warmed_rows < r_max else ()
        for r in candidates:
            if is_rubin_sm(sm_version):
                # The executable identifies all compile options, including options chosen
                # after routing. Tallws wraps one binary in a new Python closure per row.
                lc = _varlen_launcher(
                    r,
                    npad_c,
                    int(top_k),
                    n_env_c,
                    nn,
                    int(compress_ratio),
                    num_sms,
                    sm_version,
                    device_index=dev,
                    det=deterministic,
                    wide_cta_rows=wide_cta_rows,
                    populate_cache=False,
                )
                if lc[0] == "tallws":
                    ekey = ("tallws",)
                elif lc[0] == "main":
                    ekey = ("main", lc[1], lc[3])
                else:
                    ekey = (lc[0], lc[1])
            else:
                plan_free = route(
                    r,
                    max(min(n_env_c, npad_c), int(top_k) + 1),
                    npad_c,
                    int(top_k),
                    num_sms,
                    sm_version,
                    det=bool(deterministic),
                    device_index=dev,
                )
                if _tallws_gate(
                    r,
                    min(n_env_c, npad_c),
                    int(top_k),
                    num_sms,
                    sm_version,
                    dtype,
                    bool(deterministic),
                    device_index=dev,
                ):
                    # one tall-batch engine per (K, next_n, compression): its first row count
                    ekey = ("tallws", int(top_k), nn, int(compress_ratio))
                elif plan_free["kernel"] == "reg_clus":
                    ekey = ("reg_clus", tuple(plan_free["tpl"]))
                elif plan_free["kernel"] in ("reg", "regimg"):
                    ekey = ("reg", tuple(plan_free["tpl"]))
                else:
                    p = route_streaming(
                        r,
                        max(min(n_env_c, npad_c), int(top_k) + 1),
                        npad_c,
                        int(top_k),
                        True,
                        num_sms,
                        sm_version,
                        device_index=dev,
                    )
                    ekey = ("main", tuple(p["tpl"][:6]), p["rt"]["R"])
            if ekey not in seen_keys:
                seen_keys.add(ekey)
                if r > warmed_rows:
                    rows_list.append(r)
        bands_done = not rows_list
    if not bands_done:
        rows_max = rows_list[-1]
        # one allocation at the largest geometry; smaller row counts run on
        # contiguous prefix views (compile keys depend on shapes only)
        logits = torch.zeros((rows_max, npad), dtype=dtype, device=dev)
        kv_lens = torch.full((rows_max // nn,), int(max_seq_len), dtype=torch.int32, device=dev)
        out = torch.empty((rows_max, int(top_k)), dtype=torch.int32, device=dev)
        for rows in rows_list:
            batch = rows // nn
            run_varlen(
                logits[:rows],
                kv_lens[:batch],
                out[:rows],
                next_n=nn,
                compress_ratio=int(compress_ratio),
                max_seq_len=int(max_seq_len),
                deterministic=deterministic,
                wide_cta_rows=wide_cta_rows,
            )
        del logits, kv_lens, out
        torch.cuda.synchronize()
    if low:
        with _VARLEN_WARMUP_LOCK:
            _varlen_warmup_done_for(dtype).update(warmup_keys)
        return
    # Band launches compile every FP32 engine. Populate exact requested rows
    # without additional launches so subsequent capture finds each cache key.
    n_env_l = min(max(int(max_seq_len) >> (0 if int(compress_ratio) == 1 else 2), 1), npad)
    for r in req_rows:
        _varlen_launcher(
            r,
            npad,
            int(top_k),
            n_env_l,
            nn,
            int(compress_ratio),
            num_sms,
            sm_version,
            device_index=dev,
            det=deterministic,
            wide_cta_rows=wide_cta_rows,
        )
    if r_max > warmed_rows:
        with _VARLEN_WARMUP_LOCK:
            _VARLEN_WARMUP_DONE[key] = max(r_max, _VARLEN_WARMUP_DONE.get(key, 0))


_PREFILL_WARMUP_DONE: set = set()
_PREFILL_WARMUP_LOCK = threading.Lock()


def warmup_prefill(
    top_k: int,
    max_cols: int,
    num_rows_list: Sequence[int] | None = None,
    row_stride: int | None = None,
    deterministic: bool = False,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Compile every prefill engine ``run_prefill`` can request before serving:
    the tier-0 arm per pow2 envelope bucket where a launch of at most the prefill wave's rows
    keeps it (``_prefill_tier`` is evaluated at both edges of every bucket), tiers 1/2
    one launch each. ``num_rows_list`` defaults to one row count per tier.
    ``max_cols`` is the compressed max column count;
    ``dtype`` selects the fp32, bf16 or fp16 engines (16-bit: the tier-2 engine
    with v16 staging and, when rows of ``max_cols`` columns can have a row stride
    above 65536, without it); idempotent per done-key."""
    if dtype not in _DTYPE_TAG:
        raise RuntimeError(f"warmup_prefill supports float32, bfloat16 or float16, got {dtype}")
    elems16 = 16 // dtype.itemsize
    if dtype in _DTYPES_16BIT and deterministic:
        raise RuntimeError("deterministic mode requires float32 logits")
    dev = torch.cuda.current_device()
    wave = _device_prefill_wave_sms(dev)
    if num_rows_list is None:
        num_rows_list = (1, wave + 1, 2 * wave + 1)
    k = int(top_k)
    max_cols = int(max_cols)
    lo = _prefill_bucket(k + 1)
    hi = _prefill_bucket(max_cols)
    buckets = []
    b = lo
    while b <= hi:
        buckets.append(b)
        b <<= 1
    if not buckets:
        buckets = [hi]
    keys = {}  # cache_key -> (tier, bucket, envelope, row stride) representative for the launch
    for rows in num_rows_list:
        for bk in buckets:
            stride = row_stride if row_stride is not None else ((bk + 256 + 255) // 256 * 256)
            if stride < bk or stride % elems16:
                stride = (max(stride, bk) + 256 + 255) // 256 * 256
            strides = [stride]
            if (
                dtype in _DTYPES_16BIT
                and row_stride is None
                and stride <= _PREFILL_V16_MAX_NPAD < max_cols + _PREFILL_ROW_PAD
            ):
                # rows whose stride exceeds 16-bit indices keep the 32-bit staging engine
                strides.append(_PREFILL_V16_MAX_NPAD + 256)
            for n_env in (bk // 2 + 1, bk):  # the tier can change inside a bucket
                tier = _prefill_tier(int(rows), n_env, k, wave)
                for s in strides:
                    v16 = _prefill_v16(tier, dtype, s)
                    keys.setdefault(
                        _prefill_cache_key(
                            tier, k, bk, _DTYPE_TAG[dtype], deterministic, v16, wave
                        ),
                        (tier, bk, n_env, s),
                    )
    done_key = (
        dev,
        k,
        max_cols,
        tuple(sorted(int(r) for r in num_rows_list)),
        row_stride,
        str(dtype),
        bool(deterministic),
    )
    with _PREFILL_WARMUP_LOCK:
        if done_key in _PREFILL_WARMUP_DONE:
            return
    for tier, bk, n_env, stride in keys.values():
        rows = _prefill_tier_rows(wave)[tier]
        logits = torch.zeros((rows, stride), dtype=dtype, device=dev)
        ks = torch.zeros((rows,), dtype=torch.int32, device=dev)
        ke = torch.full((rows,), n_env, dtype=torch.int32, device=dev)
        out = torch.empty((rows, k), dtype=torch.int32, device=dev)
        run_prefill(logits[:, :bk], ks, ke, out, max_row_len=n_env, deterministic=deterministic)
        del logits, ks, ke, out
    torch.cuda.synchronize()
    with _PREFILL_WARMUP_LOCK:
        _PREFILL_WARMUP_DONE.add(done_key)
