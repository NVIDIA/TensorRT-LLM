# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MSA-v1 Q8KV4 decode indexer score kernel without its per-launch bubbles.

The MSA-v1 kernel (`msa_v1.indexer.decode.q8kv4`, see `msa_v1_indexer`) streams a request's NVFP4 index-K pages
through 8 shared-memory slots per CTA with TMA, dequantizes them to E4M3 in TMEM and scores them with UMMA. It
streams the pages efficiently; what it loses is latency around the stream:

* **Span boundaries.** A CTA whose page range crosses into the next request drains its TMA pipeline and only then
  reloads the query tile and issues that request's first pages, so every boundary costs a load latency plus a query
  load. With B requests about B of the CTAs cross one, and the slowest CTA sets the kernel's end.
* **Launch.** The kernel starts cold after its predecessor: scheduler reads, page-table reads and the first TMA
  round trip all sit on the critical path.

This module builds the same kernel source with three changes, applied as anchored edits to a private copy of the
MSA-v1 csrc (a missing anchor raises, so a changed MSA-v1 drop can never run a half-edited kernel):

1. The transport warp issues the next span's first pages as soon as it has issued the current span's last ones
   (the slot-reuse waits are the kernel's own), so the query reload overlaps loads already in flight.
2. Programmatic dependent launch: the kernel launches with programmatic stream serialization and waits on the grid
   dependency (`griddepcontrol.wait`) before it reads anything the predecessor may write. By default it does not
   trigger its own dependents early (a programmatic select launched at its start would have its waiting CTAs share
   the SMs with the stream), so they launch as its CTAs exit. With `trigger` set (only when the next kernel is the
   one-kernel select, which waits on the grid dependency before it reads a score), each CTA triggers once its
   transport warp has issued its last page load, after its own grid-dependency wait.
3. With `early` set (every sparse layer but the one that refreshes the plan this step), the transport warp reads
   the schedule and page table and issues the TMA loads of historical pages (pages before the one holding this
   step's first token, which earlier steps wrote) before the grid-dependency wait. Everything else, the index Q
   above all, is read after it. This relies on the usual PDL contract, which every kernel here keeps: a kernel
   triggers its dependents only after its own grid-dependency wait, so all kernels before the immediate predecessor
   have completed.

A target may also arm the index-Q polling build (`arm_qpoll_default`): its producer writes the index Q into a
NaN-filled buffer (`QPollState`) and the score kernel starts on the historical pages once that index Q is in
memory. Its two refinements, the early index-Q read and the double-buffered partial maxima, are part of that build
unless the target arms it without them.

Model math is untouched: the same dequantization, the same UMMA instruction sequence and the same per-page reduction
write the same score bits as the MSA-v1 kernel. Only the order in which TMA loads are issued and the launch
attributes change.
"""

from __future__ import annotations

import functools
import hashlib
import os
import time
from pathlib import Path
from typing import Optional

import torch

from tensorrt_llm.logger import logger

_NAMESPACE_OLD = "minimax::msa_v1::indexer::decode::q8kv4"
# Its own namespace: torch extensions may load RTLD_GLOBAL, and the MSA-v1 module instantiates the same kernel
# template; sharing its symbol would also share its once-per-process launch attribute.
_NAMESPACE_NEW = "m31_msa_indexer_v2::q8kv4"
_logged: set = set()

# The index-Q polling build, armed by a target (arm_qpoll_default) before any kernel is built.
_QPOLL = {"armed": False, "early_q": False, "maxima_dbuf": False}


def _log_once(key: str, message: str, warn: bool = False) -> None:
    if key not in _logged:
        _logged.add(key)
        (logger.warning if warn else logger.info)(f"[M31 msa indexer v2] {message}")


def requested() -> bool:
    """Whether the Q8KV4 plans score with this version (always: it is the only score kernel they run)."""
    return True


def arm_qpoll_default(*, early_q: bool = True, maxima_dbuf: bool = True) -> bool:
    """Called once, before any kernel is built, by a target whose decode producer writes the index Q into the
    polling buffer: from then on every Q8KV4 plan of a geometry the buffer holds runs the polling build.
    `early_q`: the build reads the index Q while its first pages are issued; `maxima_dbuf` (with `early_q`):
    its partial-maxima scratch is double-buffered. Returns the setting (True)."""
    _QPOLL["armed"] = True
    _QPOLL["early_q"] = bool(early_q)
    _QPOLL["maxima_dbuf"] = bool(early_q and maxima_dbuf)
    return True


def qpoll_requested() -> bool:
    """Whether a target armed the index-Q polling build (arm_qpoll_default)."""
    return _QPOLL["armed"]


def early_q_requested() -> bool:
    """Whether the polling build reads the index Q early (arm_qpoll_default's `early_q`)."""
    return _QPOLL["armed"] and _QPOLL["early_q"]


def maxima_dbuf_requested() -> bool:
    """Whether the early index-Q build double-buffers its partial maxima (arm_qpoll_default's `maxima_dbuf`)."""
    return early_q_requested() and _QPOLL["maxima_dbuf"]


# (file under csrc/, exact anchor, replacement). Every anchor must occur exactly once.
_EDITS = (
    # --- runtime flag `early`, plumbed from the binding to the kernel parameters ---
    (
        "include/sm100/common/indexer_gemm_params.hpp",
        "  int sm_count = 0;\n};",
        "  int sm_count = 0;\n  // M31: issue historical-page loads before the grid-dependency wait.\n"
        "  int early = 0;\n"
        "  // M31: release the dependent once the CTA has issued its last page load (after its grid wait).\n"
        "  int trigger = 0;\n};",
    ),
    (
        "include/sm100/common/indexer_gemm_arguments.hpp",
        "  int sm_count = 0;\n};",
        "  int sm_count = 0;\n  int early = 0;\n  int trigger = 0;\n};",
    ),
    (
        "include/sm100/device/indexer_gemm.hpp",
        "    params.sm_count = arguments.sm_count;\n\n    uint64_t packed_dimensions[3]",
        "    params.sm_count = arguments.sm_count;\n    params.early = arguments.early;\n"
        "    params.trigger = arguments.trigger;\n\n"
        "    uint64_t packed_dimensions[3]",
    ),
    (
        "include/sm100/device/indexer_gemm.hpp",
        "    cudaLaunchAttribute attributes[1]{};",
        "    cudaLaunchAttribute attributes[2]{};\n"
        "    // M31: programmatic dependent launch (the kernel waits on the grid dependency itself).\n"
        "    attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
        "    attributes[1].val.programmaticStreamSerializationAllowed = 1;",
    ),
    (
        "include/sm100/device/indexer_gemm.hpp",
        "    launch_config.numAttrs = 1;",
        "    launch_config.numAttrs = 2;",
    ),
    (
        "api/indexer_gemm_api.hpp",
        "torch::Tensor workspace, int64_t sm_count, torch::Tensor output);",
        "torch::Tensor workspace, int64_t sm_count, torch::Tensor output,\n"
        "                               int64_t early);",
    ),
    (
        "api/indexer_gemm_api.cpp",
        "torch::Tensor workspace, int64_t sm_count, torch::Tensor output) {",
        "torch::Tensor workspace, int64_t sm_count, torch::Tensor output,\n"
        "                               int64_t early) {",
    ),
    (
        "api/indexer_gemm_api.cpp",
        "  arguments.sm_count = static_cast<int>(sm_count);\n",
        "  arguments.sm_count = static_cast<int>(sm_count);\n  arguments.early = (early & 1) != 0 ? 1 : 0;\n"
        "  arguments.trigger = (early & 2) != 0 ? 1 : 0;\n",
    ),
    (
        "api/indexer_gemm_binding.cpp",
        'py::arg("out"), "Run SM100-family Q8KV4 decode indexer GEMM");',
        'py::arg("out"), py::arg("early"),\n             "Run SM100-family Q8KV4 decode indexer GEMM (M31 version)");',
    ),
    # --- prologue: the schedule is read before the dependency wait only with `early` ---
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "    if (thread_idx == kTransportWarp * cutlass::NumThreadsPerWarp) {\n"
        "      Base::initialize_work(params, storage);\n",
        "    if (thread_idx == kTransportWarp * cutlass::NumThreadsPerWarp) {\n"
        "      if (params.early) {\n"
        "        Base::initialize_work(params, storage);\n"
        "      }\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "    if (warp_idx == kTransportWarp) {\n"
        "      // Publish this warp's metadata and barrier initialization before first-page TMA.\n"
        "      __syncwarp();\n"
        "      if (lane_idx < min(storage.page_count, Traits::kMaxPagesPerCta)) {\n"
        "        int32_t const *table = params.page_table_ptr + size_t(storage.batch_idx) * params.max_pages;\n"
        "        Base::issue_page_load(params, storage, lane_idx,\n"
        "                              __ldg(table + storage.page_begin + lane_idx));\n"
        "      }\n"
        "    }\n"
        "    __syncthreads();\n",
        "    if (warp_idx == kTransportWarp) {\n"
        "      // Publish this warp's metadata and barrier initialization before first-page TMA.\n"
        "      __syncwarp();\n"
        "      bool deferred = false;\n"
        "      if (params.early) {\n"
        "        // M31: pages before the one holding this step's first token were written by earlier steps,\n"
        "        // so their loads may start before the predecessor kernel completes.\n"
        "        if (lane_idx < min(storage.page_count, Traits::kMaxPagesPerCta)) {\n"
        "          int32_t const *table = params.page_table_ptr + size_t(storage.batch_idx) * params.max_pages;\n"
        "          int const logical = storage.page_begin + lane_idx;\n"
        "          int const kv = __ldg(params.kv_lengths_ptr + storage.batch_idx);\n"
        "          if (logical < (kv - params.query_length) / Traits::kPageTokens) {\n"
        "            Base::issue_page_load(params, storage, lane_idx, __ldg(table + logical));\n"
        "          } else {\n"
        "            deferred = true;\n"
        "          }\n"
        "        }\n"
        '        asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "      } else {\n"
        '        asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "        if (cute::elect_one_sync()) {\n"
        "          Base::initialize_work(params, storage);\n"
        "        }\n"
        "        __syncwarp();\n"
        "        deferred = lane_idx < min(storage.page_count, Traits::kMaxPagesPerCta);\n"
        "      }\n"
        "      if (deferred) {\n"
        "        int32_t const *table = params.page_table_ptr + size_t(storage.batch_idx) * params.max_pages;\n"
        "        Base::issue_page_load(params, storage, lane_idx,\n"
        "                              __ldg(table + storage.page_begin + lane_idx));\n"
        "      }\n"
        "    } else {\n"
        '      asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "    }\n"
        "    __syncthreads();\n",
    ),
    # --- span boundaries: the next span's first pages are issued by the transport warp, not after the Q reload ---
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "      // Start page transport independently of the query loads on the first warps.\n"
        "      if (!first_span && warp_idx == kTransportWarp &&\n",
        "      // M31: the transport warp already issued this span's first pages (end of the previous span).\n"
        "      if (false && !first_span && warp_idx == kTransportWarp &&\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "        if (cute::elect_one_sync()) {\n"
        "          Base::next_work(params, storage);\n"
        "        }\n"
        "      } else if (warp_idx < kDequantGroups * kDequantWarps) {\n",
        "        if (cute::elect_one_sync()) {\n"
        "          Base::next_work(params, storage);\n"
        "        }\n"
        "        // M31: start the next span's first pages now; the slot waits are the ones the top of the next\n"
        "        // span would make, against pages of this span that the dequant groups consume without the transport.\n"  # noqa: E501
        "        __syncwarp();\n"
        "        int const next_count = storage.page_count;\n"
        "        if (params.trigger && next_count <= 0) {\n"
        "          // M31: every page load of this CTA is issued and its grid wait is behind it: let the dependent\n"
        "          // (a select that waits on the grid dependency before reading the scores) launch now.\n"
        '          asm volatile("griddepcontrol.launch_dependents;" :::);\n'
        "        }\n"
        "        if (next_count > 0 && lane_idx < min(next_count, Traits::kMaxPagesPerCta)) {\n"
        "          int32_t const *next_table =\n"
        "              params.page_table_ptr + size_t(storage.batch_idx) * params.max_pages;\n"
        "          int const ticket = ticket_base + page_count + lane_idx;\n"
        "          int const slot = ticket % Traits::kMaxPagesPerCta;\n"
        "          if (ticket >= Traits::kMaxPagesPerCta) {\n"
        "            Base::wait(storage.page_consumed_barriers + slot,\n"
        "                       ((ticket / Traits::kMaxPagesPerCta) - 1) & 1);\n"
        "          }\n"
        "          Base::issue_page_load(params, storage, slot,\n"
        "                                __ldg(next_table + storage.page_begin + lane_idx));\n"
        "        }\n"
        "      } else if (warp_idx < kDequantGroups * kDequantWarps) {\n",
    ),
)

# The index-Q polling build (arm_qpoll_default): a second build of the version above (applied on top of _EDITS, its
# own namespace) whose CTAs start scoring the historical pages as soon as the index Q is in memory instead of after the
# predecessor's completion. The index Q lives in a buffer that holds 0xFF (E4M3 NaN) in every byte between uses; the
# producer writes finite E4M3 bytes only, so a 16-byte vector without a NaN byte is final. The CTA that reads the
# index Q last restores the 0xFF bytes. Only the transport warp waits on the grid dependency, right before the first
# page it may not load early (one holding this step's tokens), and always before its trigger and its exit, so the
# kernel still completes after its predecessor. A poll that has not seen the index Q after a bounded wait falls back to
# the grid-dependency wait and reads it then (counted in words[1]).
_QPOLL_NAMESPACE = "m31_msa_indexer_v2_qpoll::q8kv4"
_QPOLL_TIMEOUT_NS = 200000
_QPOLL_EDITS = (
    # --- parameters: the poll flag (bit 4 of `early`), the restore words and the restored extent ---
    (
        "include/sm100/common/indexer_gemm_params.hpp",
        "  int trigger = 0;\n};",
        "  int trigger = 0;\n"
        "  // M31 q poll: poll the index Q instead of the grid wait (with `early`); q_words[0] counts the CTAs done\n"
        "  // reading it (the last one restores q_reset_vectors 16-byte NaN vectors and zeroes it), q_words[1] counts\n"
        "  // polls that timed out into the grid wait.\n"
        "  int qpoll = 0;\n  int *q_words = nullptr;\n  int q_reset_vectors = 0;\n};",
    ),
    (
        "include/sm100/common/indexer_gemm_arguments.hpp",
        "  int early = 0;\n  int trigger = 0;\n};",
        "  int early = 0;\n  int trigger = 0;\n  int qpoll = 0;\n  int *q_words = nullptr;\n"
        "  int q_reset_vectors = 0;\n};",
    ),
    (
        "include/sm100/device/indexer_gemm.hpp",
        "    params.trigger = arguments.trigger;\n",
        "    params.trigger = arguments.trigger;\n    params.qpoll = arguments.qpoll;\n"
        "    params.q_words = arguments.q_words;\n    params.q_reset_vectors = arguments.q_reset_vectors;\n",
    ),
    (
        "api/indexer_gemm_api.hpp",
        "                               int64_t early);",
        "                               int64_t early, int64_t q_words, int64_t q_reset_vectors);",
    ),
    (
        "api/indexer_gemm_api.cpp",
        "                               int64_t early) {",
        "                               int64_t early, int64_t q_words, int64_t q_reset_vectors) {",
    ),
    (
        "api/indexer_gemm_api.cpp",
        "  arguments.trigger = (early & 2) != 0 ? 1 : 0;\n",
        "  arguments.trigger = (early & 2) != 0 ? 1 : 0;\n"
        "  arguments.qpoll = (early & 4) != 0 ? 1 : 0;\n"
        "  arguments.q_words = reinterpret_cast<int *>(q_words);\n"
        "  arguments.q_reset_vectors = static_cast<int>(q_reset_vectors);\n"
        "  TORCH_CHECK(q_words != 0 && q_words % 16 == 0 && q_reset_vectors * 16 >= q.numel() &&\n"
        "                  q_reset_vectors <= std::numeric_limits<int>::max(),\n"
        '              "q poll: the restore words and the restored extent must cover the index Q");\n',
    ),
    (
        "api/indexer_gemm_binding.cpp",
        'py::arg("out"), py::arg("early"),',
        'py::arg("out"), py::arg("early"), py::arg("q_words"), py::arg("q_reset_vectors"),',
    ),
    # --- the poll ---
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "  static constexpr int kTransportWarp = kMmaWarp + 1;\n",
        "  static constexpr int kTransportWarp = kMmaWarp + 1;\n\n"
        "  // M31 q poll: an E4M3 byte is NaN iff its low seven bits are all set (bytes stay below 0x80 after the mask,\n"  # noqa: E501
        "  // so the +1 carries into bit 7 of exactly the NaN bytes).\n"
        "  CUTE_DEVICE static bool has_nan_byte(uint32_t word) {\n"
        "    uint32_t const low = word & 0x7f7f7f7fu;\n"
        "    return ((low + 0x01010101u) & 0x80808080u) != 0u;\n"
        "  }\n"
        "  CUTE_DEVICE static uint64_t global_ns() {\n"
        "    uint64_t t;\n"
        '    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));\n'
        "    return t;\n"
        "  }\n"
        "  CUTE_DEVICE static uint4 load_volatile(uint4 const *source) {\n"
        "    uint4 v;\n"
        '    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"\n'
        '                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)\n'
        '                 : "l"(source)\n'
        '                 : "memory");\n'
        "    return v;\n"
        "  }\n"
        "  // The 16 index-Q bytes at `source` once the producer has written them all (no NaN byte left), or, after\n"
        f"  // {_QPOLL_TIMEOUT_NS} ns, after the grid-dependency wait.\n"
        "  CUTE_DEVICE static uint4 poll_q(Params const &params, uint4 const *source, bool &grid_waited,\n"
        "                                 int sleep_ns = 32) {\n"
        "    uint64_t const start = global_ns();\n"
        "    while (true) {\n"
        "      uint4 const v = load_volatile(source);\n"
        "      if (!(has_nan_byte(v.x) || has_nan_byte(v.y) || has_nan_byte(v.z) || has_nan_byte(v.w))) {\n"
        "        return v;\n"
        "      }\n"
        f"      if (global_ns() - start > {_QPOLL_TIMEOUT_NS}ull) {{\n"
        '        asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "        grid_waited = true;\n"
        "        atomicAdd(params.q_words + 1, 1);\n"
        "        return load_volatile(source);\n"
        "      }\n"
        "      __nanosleep(sleep_ns);\n"
        "    }\n"
        "  }\n"
        "  // M31 q poll, on the transport warp once its CTA has read every index-Q row it scores (after the tile barrier):\n"  # noqa: E501
        "  // count the CTA in; the last one restores the NaN bytes for the next producer and zeroes the count. The\n"
        "  // acq_rel add orders the other CTAs' reads (each before its own add) before the restoring stores.\n"
        "  CUTE_DEVICE static void arrive_q(Params const &params, int lane_idx) {\n"
        "    int previous = 0;\n"
        "    if (lane_idx == 0) {\n"
        '      asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;"\n'
        '                   : "=r"(previous) : "l"(params.q_words) : "memory");\n'
        "    }\n"
        "    previous = __shfl_sync(0xffffffffu, previous, 0);\n"
        "    if (previous == int(gridDim.x) - 1) {\n"
        "      uint4 *q = reinterpret_cast<uint4 *>(const_cast<uint8_t *>(params.q_ptr));\n"
        "      for (int vector = lane_idx; vector < params.q_reset_vectors; vector += cutlass::NumThreadsPerWarp) {\n"
        "        q[vector] = uint4{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};\n"
        "      }\n"
        "      if (lane_idx == 0) {\n"
        "        params.q_words[0] = 0;\n"
        "      }\n"
        "    }\n"
        "  }\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "    if (warp_idx == kTransportWarp) {\n"
        "      // Publish this warp's metadata and barrier initialization before first-page TMA.\n"
        "      __syncwarp();\n"
        "      bool deferred = false;\n"
        "      if (params.early) {\n",
        "    // M31 q poll: with `early`, only the transport warp waits on the grid dependency, and only once it reaches a\n"  # noqa: E501
        "    // page it may not load early; the first pages it defers here are issued after that wait in the span loop.\n"  # noqa: E501
        "    bool const qpoll = params.qpoll != 0 && params.early != 0;\n"
        "    bool grid_waited = !qpoll;\n"
        "    bool pending_deferred = false;\n"
        "    bool q_arrived = false;\n"
        "    if (warp_idx == kTransportWarp) {\n"
        "      // Publish this warp's metadata and barrier initialization before first-page TMA.\n"
        "      __syncwarp();\n"
        "      bool deferred = false;\n"
        "      if (params.early) {\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "          } else {\n"
        "            deferred = true;\n"
        "          }\n"
        "        }\n"
        '        asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "      } else {\n",
        "          } else {\n"
        "            deferred = true;\n"
        "          }\n"
        "        }\n"
        "        if (!qpoll) {\n"
        '          asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "        }\n"
        "      } else {\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "      if (deferred) {\n"
        "        int32_t const *table = params.page_table_ptr + size_t(storage.batch_idx) * params.max_pages;\n"
        "        Base::issue_page_load(params, storage, lane_idx,\n"
        "                              __ldg(table + storage.page_begin + lane_idx));\n"
        "      }\n"
        "    } else {\n"
        '      asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "    }\n",
        "      if (qpoll) {\n"
        "        pending_deferred = deferred;\n"
        "      } else if (deferred) {\n"
        "        int32_t const *table = params.page_table_ptr + size_t(storage.batch_idx) * params.max_pages;\n"
        "        Base::issue_page_load(params, storage, lane_idx,\n"
        "                              __ldg(table + storage.page_begin + lane_idx));\n"
        "      }\n"
        "    } else if (!qpoll) {\n"
        '      asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "    }\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "      int const page_count = storage.page_count;\n"
        "      int32_t const *table = params.page_table_ptr + size_t(batch_idx) * params.max_pages;\n",
        "      int const page_count = storage.page_count;\n"
        "      // M31 q poll: the CTA's last span reads the last index-Q rows this CTA needs.\n"
        "      bool const last_span = storage.next_page >= storage.worker_end;\n"
        "      int32_t const *table = params.page_table_ptr + size_t(batch_idx) * params.max_pages;\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "        *reinterpret_cast<uint4 *>(storage.q_tile + fp8_offset(row, column)) =\n"
        "            row < params.query_length * Traits::kNumIndexHeads\n"
        "                ? reinterpret_cast<uint4 const *>(params.q_ptr + base)[vector]\n"
        "                : uint4{0, 0, 0, 0};\n",
        "        uint4 value = uint4{0, 0, 0, 0};\n"
        "        if (row < params.query_length * Traits::kNumIndexHeads) {\n"
        "          uint4 const *source = reinterpret_cast<uint4 const *>(params.q_ptr + base) + vector;\n"
        "          value = grid_waited ? *source : poll_q(params, source, grid_waited);\n"
        "        }\n"
        "        *reinterpret_cast<uint4 *>(storage.q_tile + fp8_offset(row, column)) = value;\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "      __syncthreads();\n"
        "      if (warp_idx == kTransportWarp) {\n"
        "        for (int page = Traits::kMaxPagesPerCta; page < page_count; ++page) {\n"
        "          int const ticket = ticket_base + page;\n"
        "          int const slot = ticket % Traits::kMaxPagesPerCta;\n"
        "          Base::wait(storage.page_consumed_barriers + slot,\n"
        "                     ((ticket / Traits::kMaxPagesPerCta) - 1) & 1);\n"
        "          if (cute::elect_one_sync()) {\n"
        "            Base::issue_page_load(params, storage, slot, __ldg(table + page_begin + page));\n"
        "          }\n"
        "        }\n",
        "      __syncthreads();\n"
        "      if (warp_idx == kTransportWarp) {\n"
        "        if (__any_sync(0xffffffffu, pending_deferred)) {\n"
        "          // M31 q poll: this span's first pages include this step's; load them after the grid wait.\n"
        '          asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "          grid_waited = true;\n"
        "          if (pending_deferred) {\n"
        "            Base::issue_page_load(params, storage, lane_idx, __ldg(table + page_begin + lane_idx));\n"
        "          }\n"
        "          pending_deferred = false;\n"
        "        }\n"
        "        int const historical_end = (kv_length - params.query_length) / Traits::kPageTokens;\n"
        "        for (int page = Traits::kMaxPagesPerCta; page < page_count; ++page) {\n"
        "          int const ticket = ticket_base + page;\n"
        "          int const slot = ticket % Traits::kMaxPagesPerCta;\n"
        "          Base::wait(storage.page_consumed_barriers + slot,\n"
        "                     ((ticket / Traits::kMaxPagesPerCta) - 1) & 1);\n"
        "          if (!grid_waited && page_begin + page >= historical_end) {\n"
        '            asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "            grid_waited = true;\n"
        "          }\n"
        "          if (cute::elect_one_sync()) {\n"
        "            Base::issue_page_load(params, storage, slot, __ldg(table + page_begin + page));\n"
        "          }\n"
        "        }\n"
        "        if (!grid_waited) {\n"
        "          // M31 q poll: every page of this span was historical; the wait still precedes the next span's\n"
        "          // loads, the trigger and the exit.\n"
        '          asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "          grid_waited = true;\n"
        "        }\n"
        "        if (last_span && params.q_words != nullptr) {\n"
        "          arrive_q(params, lane_idx);\n"
        "          q_arrived = true;\n"
        "        }\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "      __syncthreads();\n"
        "    }\n"
        "    __syncthreads();\n"
        "    if (warp_idx == 0) {\n"
        "      cute::TMEM::Allocator1Sm allocator;\n"
        "      allocator.free(tmem_base, kTmemColumns);\n"
        "    }\n",
        "      __syncthreads();\n"
        "    }\n"
        "    if (warp_idx == kTransportWarp) {\n"
        "      if (!grid_waited) {\n"
        "        // M31 q poll: a CTA without pages also completes after the predecessor.\n"
        '        asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "        grid_waited = true;\n"
        "      }\n"
        "      if (!q_arrived && params.q_words != nullptr) {\n"
        "        arrive_q(params, lane_idx);\n"
        "      }\n"
        "    }\n"
        "    if (warp_idx == 0) {\n"
        "      cute::TMEM::Allocator1Sm allocator;\n"
        "      allocator.free(tmem_base, kTmemColumns);\n"
        "    }\n",
    ),
)


# The early index-Q build (arm_qpoll_default's early_q): a build of the polling version (applied on top of _EDITS +
# _QPOLL_EDITS, its own
# namespace) whose CTAs read the index Q while the transport warp issues their first pages, instead of after it. In the
# polling version the schedule is read at the top (initialize_work runs before the barrier setup whenever `early` is
# set), so the CTA barrier that publishes it, the mbarriers and the TMEM base can be taken before the transport warp's
# page-table reads and first TMA issues; those then overlap the index-Q reads, and the first span's tile barrier, which
# every warp already crosses before it waits on a page, still orders them. Only the polling launch (`qpoll`, which
# implies `early`) moves the barrier; every other launch of this build runs the polling version's code path.
_EARLY_Q_NAMESPACE = "m31_msa_indexer_v2_qpoll_eq::q8kv4"
_EARLY_Q_EDITS = (
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "    bool q_arrived = false;\n    if (warp_idx == kTransportWarp) {\n",
        "    bool q_arrived = false;\n"
        "    // M31 early q: the schedule, the barriers and the TMEM base are published here, so the first span's\n"
        "    // index-Q reads overlap the transport warp's first page issue below.\n"
        "    if (qpoll) {\n"
        "      __syncthreads();\n"
        "    }\n"
        "    if (warp_idx == kTransportWarp) {\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "    } else if (!qpoll) {\n"
        '      asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "    }\n"
        "    __syncthreads();\n",
        "    } else if (!qpoll) {\n"
        '      asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "    }\n"
        "    if (!qpoll) {\n"
        "      __syncthreads();\n"
        "    }\n",
    ),
)


# The double-buffered partial maxima (arm_qpoll_default's maxima_dbuf): in reduce_page the four warps of a page-worker
# group publish their per-warp column
# maxima to the group's shared scratch, meet on the group's named barrier and each reads all four. A warp's next write
# to that scratch (its group's next page) is ordered after the slower warps' reads only through the next page's
# operand-ready barrier (all four warps arrive after their reads) and that page's MMA completion; any change to the
# group loop that lets a warp reach its next reduce without that chain (an operand slot dequantized ahead, a lead warp
# issuing the MMA) would let it overwrite partials a slower warp still reads. With the switch the scratch has two
# buffers per group and a group's pages alternate them (by the ticket's group round, so consecutive pages of a group
# always differ), which orders the reuse by the group barrier of the page in between. Same values, same reduction:
# the scores are the same bits; shared memory grows by one scratch (1 KB at 4 groups).
_MAXIMA_DBUF_NAMESPACE = "m31_msa_indexer_v2_qpoll_eq_db::q8kv4"
_MAXIMA_DBUF_EDITS = (
    (
        "include/sm100/collective/sm100_indexer_gemm_config.hpp",
        "    float query_maxima[Traits::kConsumerGroups][Traits::kConsumerWarpsPerGroup]\n",
        "    // M31 S2_MAXIMA_DBUF: two partial-maxima buffers per page-worker group, alternating per page.\n"
        "    float query_maxima[Traits::kConsumerGroups * 2][Traits::kConsumerWarpsPerGroup]\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "                                      uint32_t tmem_base) {\n    constexpr int kReductionColumns = 8;\n",
        "                                      uint32_t tmem_base, int maxima_buffer) {\n"
        "    // M31 S2_MAXIMA_DBUF: this page's partial-maxima buffer of the group.\n"
        "    int const maxima_row = consumer_group * 2 + maxima_buffer;\n"
        "    constexpr int kReductionColumns = 8;\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "              &storage.query_maxima[consumer_group][consumer_warp][group * kReductionColumns]);",
        "              &storage.query_maxima[maxima_row][consumer_warp][group * kReductionColumns]);",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "        float maximum = storage.query_maxima[consumer_group][0][column];",
        "        float maximum = storage.query_maxima[maxima_row][0][column];",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "          maximum = fmaxf(maximum, storage.query_maxima[consumer_group][partial][column]);",
        "          maximum = fmaxf(maximum, storage.query_maxima[maxima_row][partial][column]);",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "                      warp_idx % kConsumerWarps, lane_idx, accumulator_slot, dequant_group,\n"
        "                      tmem_base);\n",
        "                      warp_idx % kConsumerWarps, lane_idx, accumulator_slot, dequant_group,\n"
        "                      tmem_base, (ticket / kDequantGroups) & 1);\n",
    ),
)


def _variant(qpoll: bool, early_q: bool):
    """(edits, namespace, name) of a build: the version, its polling build or the polling build's early index-Q
    one (with the double-buffered partial maxima when armed so)."""
    if early_q and maxima_dbuf_requested():
        return (
            _EDITS + _QPOLL_EDITS + _EARLY_Q_EDITS + _MAXIMA_DBUF_EDITS,
            _MAXIMA_DBUF_NAMESPACE,
            "early index-Q polling build (double-buffered maxima)",
        )
    if early_q:
        return (
            _EDITS + _QPOLL_EDITS + _EARLY_Q_EDITS,
            _EARLY_Q_NAMESPACE,
            "early index-Q polling build",
        )
    if qpoll:
        return _EDITS + _QPOLL_EDITS, _QPOLL_NAMESPACE, "index-Q polling build"
    return _EDITS, _NAMESPACE_NEW, "low-latency build"


def _msa_jit():
    from .msa_v1_indexer import msa_v1_module

    return msa_v1_module("indexer.decode.q8kv4.jit")


def _edits_digest(qpoll: bool = False, early_q: bool = False) -> str:
    edits, namespace, _ = _variant(qpoll, early_q)
    digest = hashlib.sha256(namespace.encode())
    for path, old, new in edits:
        digest.update(path.encode() + b"\0" + old.encode() + b"\0" + new.encode() + b"\0")
    return digest.hexdigest()[:12]


def _write_atomic(path: Path, content: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def apply_edits(texts: dict, edits) -> dict:
    """`texts` ({csrc-relative path: source}) with every (path, anchor, replacement) of `edits` applied.

    Raises:
        RuntimeError: an anchor does not occur exactly once (the MSA-v1 source is not the one these edits target).
    """
    out = dict(texts)
    for rel, old, new in edits:
        text = out.get(rel)
        if text is None or text.count(old) != 1:
            raise RuntimeError(
                "MiniMax-M3 Q8KV4 decode indexer: the MSA-v1 indexer source differs from the one this version "
                f"edits ({rel})"
            )
        out[rel] = text.replace(old, new)
    return out


@functools.lru_cache(maxsize=4)
def _sources(qpoll: bool = False, early_q: bool = False) -> Path:
    """The edited private copy of the MSA-v1 csrc (`qpoll`: plus _QPOLL_EDITS; `early_q`: plus _EARLY_Q_EDITS
    too)."""
    jit = _msa_jit()
    edits, namespace, _ = _variant(qpoll, early_q)
    root = (
        jit._cache_root().parent
        / "m31_msa_indexer_v2"
        / f"{jit._source_digest()}_{_edits_digest(qpoll, early_q)}"
    )
    texts = {}
    for path in sorted(jit._CSRC.rglob("*")):
        if path.is_file():
            texts[str(path.relative_to(jit._CSRC))] = path.read_text(encoding="utf-8")
    for rel, text in apply_edits(texts, edits).items():
        _write_atomic(root / "csrc" / rel, text.replace(_NAMESPACE_OLD, namespace))
    return root / "csrc"


@functools.lru_cache(maxsize=None)
def _extension(
    arch: str,
    num_index_heads: int,
    query_columns: int,
    qpoll: bool = False,
    early_q: bool = False,
):
    """Build and load the version for one head count and MMA width (the MSA-v1 JitSpec's flags); `qpoll`: the
    index-Q polling build; `early_q` (with `qpoll`): its early index-Q variant."""
    early_q = bool(early_q and qpoll)
    csrc = _sources(bool(qpoll), early_q)
    import jinja2
    from torch.utils import cpp_extension

    jit = _msa_jit()
    mode = jit._dequant_mode(arch)
    uri = (
        f"m31_msa_idxv2{'qpe' if early_q else 'qp' if qpoll else ''}"
        f"_{mode}_{arch}_h{num_index_heads}_n{query_columns}_{csrc.parent.name}"
    )
    cache_dir = csrc.parent / uri
    cache_dir.mkdir(parents=True, exist_ok=True)
    template = jinja2.Template(
        (csrc / "templates" / "indexer_gemm_inst.cu.jinja").read_text(encoding="utf-8")
    )
    generated = cache_dir / "indexer_gemm_inst.cu"
    _write_atomic(
        generated,
        template.render(
            max_query_length=16,
            query_columns=query_columns,
            head_dim=128,
            page_tokens=128,
            scale_group_size=16,
            maximum_pages=16384,
        ),
    )
    defines = [
        f"-DMINIMAX_MSA_INDEX_HEADS={num_index_heads}",
        f"-DMINIMAX_MSA_QUERY_COLUMNS={query_columns}",
    ]
    started = time.time()
    previous_cuda_home = cpp_extension.CUDA_HOME
    previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    cpp_extension.CUDA_HOME = str(jit._cuda_home())
    os.environ["TORCH_CUDA_ARCH_LIST"] = jit._torch_arch(arch)
    try:
        ext = cpp_extension.load(
            name=uri,
            sources=[
                str(csrc / "api" / "indexer_gemm_api.cpp"),
                str(csrc / "api" / "indexer_gemm_binding.cpp"),
                str(generated),
            ],
            extra_include_paths=[
                str(csrc / "api"),
                str(csrc / "include"),
                str(jit._cutlass_root() / "include"),
                str(jit._cutlass_root() / "tools/util/include"),
            ],
            extra_cflags=["-O3", "-DNDEBUG", "-std=c++20", *defines],
            extra_cuda_cflags=[
                "-O3",
                *defines,
                "-DNDEBUG",
                "-lineinfo",
                "-std=c++20",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-static-global-template-stub=false",
                "-Xptxas=-O3",
                f"-DMINIMAX_MSA_Q8KV4_INDEXER_HAS_QMUL4={int(mode == jit._QMUL4_DEQUANT)}",
            ],
            extra_ldflags=["-lcuda", f"-Wl,-rpath,{jit._cuda_home() / 'lib64'}"],
            build_directory=str(cache_dir),
            verbose=False,
            with_cuda=True,
        )
    finally:
        cpp_extension.CUDA_HOME = previous_cuda_home
        if previous_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch_list
    logger.info(
        f"[M31 msa indexer v2] built the Q8KV4 indexer {_variant(bool(qpoll), early_q)[2]} {uri} in "
        f"{time.time() - started:.1f}s"
    )
    return ext


def _query_columns(num_index_heads: int, query_len: int) -> int:
    # The MSA-v1 gen_jit_spec's smallest legal TMEM-source MMA width.
    return ((query_len * num_index_heads + 15) // 16) * 16


def prepare(num_index_heads: int, query_len: int, device: torch.device) -> bool:
    """Build (outside capture) the version a plan of this geometry needs. Returns True."""
    arch = _msa_jit()._target_arch(device)
    _extension(arch, int(num_index_heads), _query_columns(int(num_index_heads), int(query_len)))
    _log_once(
        "engaged",
        "Q8KV4 decode indexer version engaged (cross-span page prefetch, programmatic dependent launch, "
        "historical-page loads before the dependency wait on all but the plan-refresh layer; first plan "
        f"{num_index_heads} index heads x {query_len} queries).",
    )
    return True


class QPollState:
    """The index-Q buffer of the polling build on one device (arm_qpoll_default).

    `index_q` [rows, 1, 128] float8_e4m3fn holds 0xFF in every byte between uses: a producer writes the step's index
    Q into it, the polling score kernel consumes it and its last CTA restores the 0xFF bytes. `pending` (host side,
    so also right while a CUDA graph is captured): a producer wrote it and no polling score kernel has consumed it
    yet; whoever ends the layer without that kernel calls `restore()`. `words` int32 [4]: [0] the kernel's
    arrival count (0 between launches), [1] polls that timed out into the grid-dependency wait (cumulative)."""

    rows = 64

    def __init__(self, device: torch.device):
        self.index_q = torch.full((self.rows, 1, 128), 0xFF, dtype=torch.uint8, device=device).view(
            torch.float8_e4m3fn
        )
        self.words = torch.zeros(4, dtype=torch.int32, device=device)
        self.pending = False
        # False: the polling build waits on the grid as the version without the poll does, and still restores the
        # buffer.
        self.poll = True

    def owns(self, t: torch.Tensor) -> bool:
        """Whether `t` starts at this buffer (the producer wrote into it)."""
        return t.data_ptr() == self.index_q.data_ptr()

    def restore(self) -> None:
        """Rewrite the 0xFF bytes in stream order (the layer ran without the polling score kernel)."""
        self.index_q.view(torch.uint8).fill_(0xFF)
        self.pending = False


_QPOLL_STATES: dict = {}


def _device_key(device: torch.device):
    return (device.type, device.index if device.index is not None else torch.cuda.current_device())


def prepare_qpoll(num_index_heads: int, query_len: int, device: torch.device) -> bool:
    """Build (outside capture) the polling build for a plan of this geometry and allocate the device's index-Q
    buffer; False when no target armed it or the geometry does not fit the buffer."""
    if not qpoll_requested():
        return False
    if int(num_index_heads) * int(query_len) > QPollState.rows:
        return False
    arch = _msa_jit()._target_arch(device)
    cols = _query_columns(int(num_index_heads), int(query_len))
    _extension(arch, int(num_index_heads), cols, True, early_q_requested())
    key = _device_key(device)
    if key not in _QPOLL_STATES:
        _QPOLL_STATES[key] = QPollState(device)
    return True


def qpoll_state(device: torch.device) -> Optional[QPollState]:
    """The device's index-Q buffer, if prepare_qpoll allocated it."""
    if not _QPOLL_STATES:
        return None
    return _QPOLL_STATES.get(_device_key(device))


def score(
    proxy,
    q: torch.Tensor,
    packed_k: torch.Tensor,
    k_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    early: bool,
    trigger: bool = False,
    q_poll: Optional[QPollState] = None,
) -> torch.Tensor:
    """The MSA-v1 `_BatchDecodeProxyScoreWrapper.run(q, packed_k, k_scale, out=out)` on the version.

    Args:
        proxy: A planned `_BatchDecodeProxyScoreWrapper` (its page table, lengths, scheduler and worker count).
        q: [batch, Q, H, 128] float8_e4m3fn.
        out: [H, batch * Q, max_pages] float32.
        early: Issue historical-page loads before the grid-dependency wait; False on the layer whose plan update is
            this kernel's predecessor in the step.
        trigger: Release the dependent once each CTA has issued its last page load; only for a dependent that waits
            on the grid dependency before it reads `out` (the one-kernel select).
        q_poll: `q` is this buffer's index Q and a producer wrote it (`pending`): the polling build scores the
            historical pages once `q` is in memory (with `early`) and restores the buffer; clears `pending`.
    """
    flags = (1 if early else 0) | (2 if trigger else 0)
    arch = _msa_jit()._target_arch(q.device)
    cols = _query_columns(proxy._num_index_heads, proxy._query_length)
    if q_poll is not None:
        if not qpoll_requested() or not q_poll.owns(q) or q.numel() > q_poll.index_q.numel():
            raise RuntimeError(
                "MiniMax-M3 Q8KV4 decode indexer: the polling build or its index-Q buffer is not in place"
            )
        early_q = early_q_requested()
        ext = _extension(arch, proxy._num_index_heads, cols, True, early_q)
        q_poll.pending = False
        _log_once(
            "qpoll",
            f"Q8KV4 decode indexer polls the index Q ({_variant(True, early_q)[2]}; historical pages scored before "
            f"the predecessor completes; first launch {proxy._num_index_heads} index heads x {proxy._query_length} "
            f"queries, early={bool(early)}).",
        )
        return ext._run(
            q,
            packed_k,
            k_scale,
            proxy._page_table,
            proxy._seq_lens,
            proxy._workspace_buffer,
            proxy._sm_count,
            out,
            flags | (4 if q_poll.poll else 0),
            q_poll.words.data_ptr(),
            q_poll.index_q.numel() // 16,
        )
    ext = _extension(arch, proxy._num_index_heads, cols)
    return ext._run(
        q,
        packed_k,
        k_scale,
        proxy._page_table,
        proxy._seq_lens,
        proxy._workspace_buffer,
        proxy._sm_count,
        out,
        flags,
    )


__all__ = [
    "QPollState",
    "apply_edits",
    "arm_qpoll_default",
    "early_q_requested",
    "maxima_dbuf_requested",
    "prepare",
    "prepare_qpoll",
    "qpoll_requested",
    "qpoll_state",
    "requested",
    "score",
]
