# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``dense_lt_algos``: the decode dense projections at full-batch rows on a pinned cuBLASLt algorithm.

At a DFlash verify step of 24 (29) requests per rank every decoder layer multiplies 192 (232) rows by the replicated
BF16 projections. Above 32 rows the served ``Linear`` reaches cuBLAS through ``torch.matmul`` / ``F.linear``, whose
heuristic leaves two of the four sites well above the HBM floor on GB300 (one GB300, graph replay over 62 cold weights,
measured): the fused QKV+gate ``[18432, 8192]`` 56.5 us vs 41.9, the MoE pooler ``[4096, 8192]`` 19.2 vs 9.3.
PyTorch's TunableOp, tuned once offline on GB300 at those shapes, names a cuBLASLt algorithm (``Gemm_Cublaslt_id_66``,
no split-K) that runs them at 52.1 / 15.5 us (192 rows) and 55.6 / 16.7 us (232 rows).
The table also covers to the rows of 25..31 requests per rank (unequal per-rank counts under a KV-weighted placement
pad every rank to the largest; the max-batch gen runs 29..31) and to two more BF16 GEMMs of the step: the DFlash
drafter's gate_up ``[57344, 8192]`` (5 per step) and the 202,048-row vocab head (graph replay
over cold weights): drafter gate_up 169.9 -> 150.0 (192), 179.7 -> 158.8 (232), 185.2 -> 161.3 us (240); head 576.8 ->
527.8 (192), 621.1 -> 564.1 (232), 628.9 -> 569.7 (240), 630.2 -> 584.5 us (248); pooler 19.4 -> 15.9 us at 216..248;
qkv+gate 58.3 -> 55.4 us at 240. At 200..224 rows the default is already within 2 % of the best for qkv+gate, the
drafter gate_up and the head, and on the o / unpool projections at every row count (no entry).

This lever serves those picks without any tuning at run time: TunableOp on, tuning OFF, untuned-shape recording off,
no results file written at exit, and ``RESULTS`` (the (shape, rows) picks plus TunableOp's validators: PyTorch,
cuBLASLt and device) loaded once. A GEMM whose signature is in the file runs the named algorithm; every other GEMM
finds no entry and runs TunableOp's default op, the very call the served path makes without it.

Numerics: lossless. Measured: with the file loaded, every case is BITWISE the
run without TunableOp -- the four sites at 8 / 64 / 128 / 192 / 232 / 256 rows (in-file and off-file), a drafter
8192 x 8192 and fc 40960 -> 8192 and the 202,048-row vocab head at 192 rows, through ``torch.matmul`` and ``F.linear``
-- and off-file timings are unchanged. The extended table (16 entries): every
in-file shape, its rows +- 8 and the off-file drafter / head shapes bitwise ON vs OFF (matmul and linear, 2 inputs).
The named algorithm accumulates each output in FP32 in the default's K order
(no split-K), which is why its bits equal the default's.

Gen lever ``dense_lt_rows`` loads ``RESULTS_ROWS`` on top (``install(rows=True)``): 17 more picks at the decode row
counts this table leaves to the heuristic, found by a cold-operand search over every row count a verify step pads to
and gated the same way (bitwise, >= 2 % and >= 1 us on cold weights); the measurement is at ``RESULTS_ROWS``.

Scope: GB300 (sm103) only -- the picks and the validators are GB300's; another device refuses at install. Process-wide
(TunableOp has one results table per process), so install it on the gen role only. CUDA-graph safe: the lookup is
host-side at capture, a replay runs the captured kernel.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, List, Tuple

#: The device this table was tuned on: (major, minor) compute capability.
CAPABILITY = (10, 3)

#: TunableOp results, GB300 (PyTorch 2.14.0a0+b2c75dd062.nv26.09, cuBLASLt 130800): target qkv+gate / pooler at
#: 192 / 232 rows; drafter gate_up 57344 x 8192 and the vocab head at 192 / 232;
#: then: qkv+gate at 240, pooler at 216 / 224 / 240 / 248, drafter gate_up at 240, head at 240 / 248
#: -- the rows a verify step of 27..31 requests per rank pads to; only picks faster than the default by >= 2 % and
#: >= 1 us in two measurement runs (the head picks at 216 / 224 were not) and bitwise it.
#: Later (tuned and gated the same way): pooler and head at 256 rows (32 requests per rank: the max
#: batch), o_proj at 152 and drafter gate_up / head at 152 / 168 (19 / 21 requests per rank); same rule.
RESULTS = """Validator,PT_VERSION,2.14.0
Validator,CUBLASLT_VERSION,130800
Validator,CUDA_DEVICE,10.3:NVIDIA GB300
GemmTunableOp_BFloat16_TN,tn_4096_192_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_26_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6,0.0164928
GemmTunableOp_BFloat16_TN,tn_4096_216_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5,0.0173096
GemmTunableOp_BFloat16_TN,tn_4096_224_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_321_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6,0.0175928
GemmTunableOp_BFloat16_TN,tn_4096_232_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_17_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6,0.0169555
GemmTunableOp_BFloat16_TN,tn_4096_240_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5,0.0175072
GemmTunableOp_BFloat16_TN,tn_4096_248_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5,0.0175248
GemmTunableOp_BFloat16_TN,tn_4096_256_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5,0.017491999873891474
GemmTunableOp_BFloat16_TN,tn_8192_152_8192_ld_8192_8192_8192,Gemm_Cublaslt_id_66_tile_326_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.029883199837058786
GemmTunableOp_BFloat16_TN,tn_18432_192_8192_ld_8192_8192_18432,Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.0573613
GemmTunableOp_BFloat16_TN,tn_18432_232_8192_ld_8192_8192_18432,Gemm_Cublaslt_id_66_tile_416_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.0609882
GemmTunableOp_BFloat16_TN,tn_18432_240_8192_ld_8192_8192_18432,Gemm_Cublaslt_id_66_tile_416_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.0608264
GemmTunableOp_BFloat16_TN,tn_57344_152_8192_ld_8192_8192_57344,Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.1487184002995491
GemmTunableOp_BFloat16_TN,tn_57344_168_8192_ld_8192_8192_57344,Gemm_Cublaslt_id_66_tile_409_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.15397200062870983
GemmTunableOp_BFloat16_TN,tn_57344_192_8192_ld_8192_8192_57344,Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.1551280
GemmTunableOp_BFloat16_TN,tn_57344_232_8192_ld_8192_8192_57344,Gemm_Cublaslt_id_66_tile_416_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.1629232
GemmTunableOp_BFloat16_TN,tn_57344_240_8192_ld_8192_8192_57344,Gemm_Cublaslt_id_66_tile_474_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.1657192
GemmTunableOp_BFloat16_TN,tn_202048_168_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_409_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5280063986778262
GemmTunableOp_BFloat16_TN,tn_202048_192_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5316952
GemmTunableOp_BFloat16_TN,tn_202048_232_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_416_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5546608
GemmTunableOp_BFloat16_TN,tn_202048_240_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_416_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5597512
GemmTunableOp_BFloat16_TN,tn_202048_248_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6,0.5643192
GemmTunableOp_BFloat16_TN,tn_202048_256_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6,0.5682728022336961
"""


#: Gen lever ``dense_lt_rows`` (on top of ``RESULTS``): picks at decode row counts the table
#: above leaves to the heuristic. Search: TunableOp on GB300 (PyTorch 2.14.0a0+b2c75dd062.nv26.09,
#: cuBLASLt 130800), rotating buffer 1 GiB so every timed call reads cold operands, every site at 8 x (16..32) rows
#: and the vocab head also at 7 x (16..32). Gate (same rule as above), run twice: a CUDA graph per arm over enough
#: weight copies to exceed L2, A B B A rounds, the served call (``RESULTS`` loaded) against the pick, kept only when the
#: pick is bitwise the served output on two inputs and faster by >= 2 % and >= 1 us; the second run (10 rounds) goes
#: through ``install(rows=False)`` / ``install(rows=True)`` themselves. Second run, per call (served -> pick, us):
#: qkv+gate 184 rows 58.7 -> 53.9, 128 rows 56.9 -> 50.0; pooler 184 rows 19.0 -> 15.1; o_proj / drafter o_proj (same
#: [8192, 8192]) 128 / 136 / 144 / 160 rows 26.8 -> 24.0, 27.2 -> 24.7, 27.2 -> 24.8, 27.4 -> 25.8; drafter qkv
#: [10240, 8192] 128 / 136 / 144 rows 33.2 -> 29.5, 35.5 -> 34.1, 35.4 -> 33.9; the 202,048-row head at the target's 184
#: rows 576.6 -> 527.3, the drafter's 182 / 189 rows (7 x 26 / 27) 587.7 -> 534.6, 589.2 -> 535.1, and 147 / 152 / 154 /
#: 160 rows 531.2 -> 515.7, 531.8 -> 515.5, 529.1 -> 512.2, 526.6 -> 511.0 (every pair's sample ranges disjoint). At
#: 184 rows (23 requests per rank) a step saves qkv 62 x 4.8 + pooler 62 x 3.9 + head
#: 49 us = 0.59 ms. Every other (site, rows) the search covered is the heuristic's own pick or misses the gate.
RESULTS_ROWS = """\
GemmTunableOp_BFloat16_TN,tn_18432_184_8192_ld_8192_8192_18432,Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.056952
GemmTunableOp_BFloat16_TN,tn_18432_128_8192_ld_8192_8192_18432,Gemm_Cublaslt_id_66_tile_20_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.0534405
GemmTunableOp_BFloat16_TN,tn_4096_184_8192_ld_8192_8192_4096,Gemm_Cublaslt_id_66_tile_26_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6,0.0203019
GemmTunableOp_BFloat16_TN,tn_8192_128_8192_ld_8192_8192_8192,Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5,0.0283344
GemmTunableOp_BFloat16_TN,tn_8192_136_8192_ld_8192_8192_8192,Gemm_Cublaslt_id_66_tile_324_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.0290155
GemmTunableOp_BFloat16_TN,tn_8192_144_8192_ld_8192_8192_8192,Gemm_Cublaslt_id_66_tile_324_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.0290437
GemmTunableOp_BFloat16_TN,tn_8192_160_8192_ld_8192_8192_8192,Gemm_Cublaslt_id_66_tile_326_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3,0.0298523
GemmTunableOp_BFloat16_TN,tn_10240_128_8192_ld_8192_8192_10240,Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6,0.0328928
GemmTunableOp_BFloat16_TN,tn_10240_136_8192_ld_8192_8192_10240,Gemm_Cublaslt_id_66_tile_184_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6,0.0376368
GemmTunableOp_BFloat16_TN,tn_10240_144_8192_ld_8192_8192_10240,Gemm_Cublaslt_id_66_tile_184_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6,0.0376283
GemmTunableOp_BFloat16_TN,tn_202048_184_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5368453323841093
GemmTunableOp_BFloat16_TN,tn_202048_182_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5338101327419282
GemmTunableOp_BFloat16_TN,tn_202048_189_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5404933363199235
GemmTunableOp_BFloat16_TN,tn_202048_147_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5114591956138612
GemmTunableOp_BFloat16_TN,tn_202048_152_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5112458636363345
GemmTunableOp_BFloat16_TN,tn_202048_154_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5104570706685385
GemmTunableOp_BFloat16_TN,tn_202048_160_8192_ld_8192_8192_202048,Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4,0.5136415918668115
"""


def entries(text: str = RESULTS) -> List[Tuple[str, str, str]]:
    """``(op signature, params signature, algorithm)`` of every result line of ``text`` (validators excluded)."""
    rows = []
    for line in text.splitlines():
        fields = line.strip().split(",")
        if len(fields) >= 3 and fields[0] != "Validator":
            rows.append((fields[0], fields[1], fields[2]))
    return rows


def install(
    tunable: Any = None, capability: Tuple[int, int] = None, rows: bool = False
) -> List[Tuple[str, str, str]]:
    """Load ``RESULTS`` (and ``RESULTS_ROWS`` with ``rows``: gen lever ``dense_lt_rows``) into TunableOp, lookup
    only. Returns the entries the results table now holds.

    Raises:
        ValueError: on a device other than ``CAPABILITY``, when TunableOp refuses the file (a validator mismatch:
            another PyTorch / cuBLASLt build), or when an entry is missing from the loaded table afterwards.
    """
    import torch

    if tunable is None:
        import torch.cuda.tunable as tunable
    if capability is None:
        capability = tuple(torch.cuda.get_device_capability())
    if tuple(capability) != CAPABILITY:
        raise ValueError(
            f"dense_lt_algos: the table is GB300's (sm{CAPABILITY[0]}{CAPABILITY[1]}); this device is "
            f"sm{capability[0]}{capability[1]}"
        )
    tunable.enable(True)
    tunable.tuning_enable(False)
    if hasattr(tunable, "record_untuned_enable"):
        tunable.record_untuned_enable(False)
    if hasattr(tunable, "write_file_on_exit"):
        tunable.write_file_on_exit(False)
    fd, path = tempfile.mkstemp(prefix="dep8_dense_lt_algos_", suffix=".csv")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(RESULTS + (RESULTS_ROWS if rows else ""))
        if not tunable.read_file(path):
            raise ValueError(
                "dense_lt_algos: TunableOp refused the GB300 results file (validator mismatch: another "
                "PyTorch / cuBLASLt build or device)"
            )
    finally:
        os.unlink(path)
    loaded = {(str(r[0]), str(r[1])): str(r[2]) for r in tunable.get_results()}
    want = entries() + (entries(RESULTS_ROWS) if rows else [])
    missing = [e for e in want if loaded.get((e[0], e[1])) != e[2]]
    if missing:
        raise ValueError(f"dense_lt_algos: entries not loaded: {missing}")
    return want
