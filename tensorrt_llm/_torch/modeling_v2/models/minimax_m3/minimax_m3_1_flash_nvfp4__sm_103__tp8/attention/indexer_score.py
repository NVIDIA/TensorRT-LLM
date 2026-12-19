# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): the edits in _EDITS are the sm_103 TP4 ModelCore's attention/indexer_score.py ones; a ModelCore
# cannot import a sibling.
"""The score kernel of this ModelCore's Q8KV4 decode indexer: the MSA v1 indexer source with edits.

The edits are applied to a private copy of the indexer csrc (`indexer/decode/q8kv4/csrc` of MSA v1, `msa_v1_q8kv4`,
fetched from MiniMax-AI/MSA), under a namespace of their own per build, and built as a separate extension per (build,
architecture, index heads, MMA width). Two builds exist.

The plain build (`_EDITS`):

* a runtime `flags` argument: bit 0 issues the historical pages (written by earlier steps) before the
  grid-dependency wait, bit 1 releases the dependent launch once the CTA has issued its last page load;
* the schedule is read before the dependency wait only with bit 0;
* at a span boundary the transport warp issues the next span's first pages instead of waiting for the Q reload.

The polling build (`_EDITS` + `_POLL_EDITS`) adds flag bit 2: the index Q lives in a buffer that holds 0xFF
(E4M3 NaN) in every byte between uses, the producer writes finite E4M3 bytes only, so a 16-byte vector without a NaN
byte is final. With bits 0 and 2 the CTAs score the historical pages as soon as the index Q is in memory instead of
after the predecessor completes: only the transport warp waits on the grid dependency, right before the first page it
may not load early, and always before its release and its exit, so the kernel still completes after its predecessor.
A poll that has not seen the index Q after `_POLL_TIMEOUT_NS` falls back to the grid-dependency wait (counted in the
second restore word). The CTA that reads the index Q last restores the 0xFF bytes. On a polling launch the schedule,
the barriers and the TMEM base are published before the transport warp's first page issue, so the first span's
index-Q reads overlap it. Each page-worker group alternates two partial-maxima buffers per page, so a warp's next
write to that scratch is ordered after the slower warps' reads by the group barrier of the page in between.

The scores are those of the unedited kernel. Every anchor must apply exactly once; a family source that moved fails
the build instead of running the unedited kernel.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import tempfile
from pathlib import Path

import torch

_NAMESPACE_OLD = "minimax::msa_v1::indexer::decode::q8kv4"
_NAMESPACE_PLAIN = "mv2_m31_tp8_indexer_score::q8kv4"
_NAMESPACE_POLL = "mv2_m31_tp8_indexer_score_poll::q8kv4"
# How long a CTA polls the index Q before it falls back to the grid-dependency wait.
_POLL_TIMEOUT_NS = 200000

# (file under csrc/, exact anchor, replacement). Every anchor must occur exactly once.
_EDITS = (
    # --- runtime flag `early`, plumbed from the binding to the kernel parameters ---
    (
        "include/sm100/common/indexer_gemm_params.hpp",
        "  int sm_count = 0;\n};",
        "  int sm_count = 0;\n  // issue historical-page loads before the grid-dependency wait.\n"
        "  int early = 0;\n"
        "  // release the dependent once the CTA has issued its last page load (after its grid wait).\n"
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
        "    // programmatic dependent launch (the kernel waits on the grid dependency itself).\n"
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
        'py::arg("out"), py::arg("early"),\n             "Run SM100-family Q8KV4 decode indexer GEMM (edited score kernel)");',  # noqa: E501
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
        "        // pages before the one holding this step's first token were written by earlier steps,\n"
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
        "      // the transport warp already issued this span's first pages (end of the previous span).\n"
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
        "        // start the next span's first pages now; the slot waits are the ones the top of the next\n"
        "        // span would make, against pages of this span that the dequant groups consume without the transport.\n"  # noqa: E501
        "        __syncwarp();\n"
        "        int const next_count = storage.page_count;\n"
        "        if (params.trigger && next_count <= 0) {\n"
        "          // every page load of this CTA is issued and its grid wait is behind it: let the dependent\n"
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


# The polling build's edits, applied after _EDITS (see the module docstring).
_POLL_EDITS = (
    # --- parameters: the poll flag (bit 2 of `early`), the restore words and the restored extent ---
    (
        "include/sm100/common/indexer_gemm_params.hpp",
        "  int trigger = 0;\n};",
        "  int trigger = 0;\n"
        "  // poll the index Q instead of the grid wait (with `early`); q_words[0] counts the CTAs done\n"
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
        "  // An E4M3 byte is NaN iff its low seven bits are all set (bytes stay below 0x80 after the mask,\n"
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
        f"  // {_POLL_TIMEOUT_NS} ns, after the grid-dependency wait.\n"
        "  CUTE_DEVICE static uint4 poll_q(Params const &params, uint4 const *source, bool &grid_waited,\n"
        "                                 int sleep_ns = 32) {\n"
        "    uint64_t const start = global_ns();\n"
        "    while (true) {\n"
        "      uint4 const v = load_volatile(source);\n"
        "      if (!(has_nan_byte(v.x) || has_nan_byte(v.y) || has_nan_byte(v.z) || has_nan_byte(v.w))) {\n"
        "        return v;\n"
        "      }\n"
        f"      if (global_ns() - start > {_POLL_TIMEOUT_NS}ull) {{\n"
        '        asm volatile("griddepcontrol.wait;" ::: "memory");\n'
        "        grid_waited = true;\n"
        "        atomicAdd(params.q_words + 1, 1);\n"
        "        return load_volatile(source);\n"
        "      }\n"
        "      __nanosleep(sleep_ns);\n"
        "    }\n"
        "  }\n"
        "  // On the transport warp once its CTA has read every index-Q row it scores (after the tile barrier):\n"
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
        "    // With `early` and the poll, only the transport warp waits on the grid dependency, and only once\n"
        "    // it reaches a page it may not load early; the first pages it defers here are issued after that\n"
        "    // wait in the span loop.\n"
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
        "      // The CTA's last span reads the last index-Q rows this CTA needs.\n"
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
        "          // This span's first pages include this step's; load them after the grid wait.\n"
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
        "          // Every page of this span was historical; the wait still precedes the next span's\n"
        "          // loads, the release and the exit.\n"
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
        "        // A CTA without pages also completes after the predecessor.\n"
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
    # --- a polling launch publishes the schedule, the barriers and the TMEM base before its first page issue ---
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "    bool q_arrived = false;\n    if (warp_idx == kTransportWarp) {\n",
        "    bool q_arrived = false;\n"
        "    // The schedule, the barriers and the TMEM base are published here, so the first span's\n"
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
    # --- two partial-maxima buffers per page-worker group, alternating per page ---
    (
        "include/sm100/collective/sm100_indexer_gemm_config.hpp",
        "    float query_maxima[Traits::kConsumerGroups][Traits::kConsumerWarpsPerGroup]\n",
        "    // two partial-maxima buffers per page-worker group, alternating per page.\n"
        "    float query_maxima[Traits::kConsumerGroups * 2][Traits::kConsumerWarpsPerGroup]\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "                                      uint32_t tmem_base) {\n    constexpr int kReductionColumns = 8;\n",
        "                                      uint32_t tmem_base, int maxima_buffer) {\n"
        "    // this page's partial-maxima buffer of the group.\n"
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


def _jit():
    from msa_v1_q8kv4.indexer.decode.q8kv4 import jit

    return jit


def _variant(poll: bool):
    """(edits, namespace) of the plain or the polling build."""
    return (_EDITS + _POLL_EDITS, _NAMESPACE_POLL) if poll else (_EDITS, _NAMESPACE_PLAIN)


def _edits_digest(poll: bool) -> str:
    edits, namespace = _variant(poll)
    digest = hashlib.sha256(namespace.encode())
    for path, old, new in edits:
        digest.update(path.encode() + b"\0" + old.encode() + b"\0" + new.encode() + b"\0")
    return digest.hexdigest()[:12]


def _write_if_changed(path: Path, content: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # A temporary file of its own per writer (threads or ranks sharing the cache), published by an atomic rename.
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(content)
        os.replace(tmp_name, path)
    finally:
        # Gone after a successful rename; removed here when the write or the rename failed.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)


@functools.lru_cache(maxsize=None)
def _sources(poll: bool) -> Path:
    """The edited private copy of the family indexer csrc for the plain or the polling build."""
    jit = _jit()
    edits, namespace = _variant(poll)
    root = (
        jit._cache_root().parent.parent
        / "mv2_m31_tp8_indexer_score"
        / f"{jit._source_digest()}_{_edits_digest(poll)}"
    )
    texts = {
        str(path.relative_to(jit._CSRC)): path.read_text(encoding="utf-8")
        for path in sorted(jit._CSRC.rglob("*"))
        if path.is_file()
    }
    for rel, old, new in edits:
        text = texts.get(rel)
        if text is None or text.count(old) != 1:
            raise RuntimeError(
                f"the family Q8KV4 indexer source {rel} no longer holds an anchor of this ModelCore's score kernel"
            )
        texts[rel] = text.replace(old, new)
    for rel, text in texts.items():
        _write_if_changed(root / "csrc" / rel, text.replace(_NAMESPACE_OLD, namespace))
    return root / "csrc"


def query_columns(num_index_heads: int, query_length: int) -> int:
    """The family JIT's smallest legal TMEM-source MMA width for these rows."""
    return ((query_length * num_index_heads + 15) // 16) * 16


@functools.lru_cache(maxsize=None)
def _extension(arch: str, num_index_heads: int, columns: int, poll: bool):
    import jinja2
    from torch.utils import cpp_extension

    jit = _jit()
    csrc = _sources(poll)
    mode = jit._dequant_mode(arch)
    uri = (
        f"mv2_m31_tp8_indexer_score{'_poll' if poll else ''}_{mode}_{arch}_h{num_index_heads}_n{columns}_"
        f"{csrc.parent.name}"
    )
    cache_dir = csrc.parent / uri
    cache_dir.mkdir(parents=True, exist_ok=True)
    template = jinja2.Template(
        (csrc / "templates" / "indexer_gemm_inst.cu.jinja").read_text(encoding="utf-8")
    )
    generated = cache_dir / "indexer_gemm_inst.cu"
    _write_if_changed(
        generated,
        template.render(
            max_query_length=16,
            query_columns=columns,
            head_dim=128,
            page_tokens=128,
            scale_group_size=16,
            maximum_pages=16384,
        ),
    )
    defines = [
        f"-DMINIMAX_MSA_INDEX_HEADS={num_index_heads}",
        f"-DMINIMAX_MSA_QUERY_COLUMNS={columns}",
    ]
    return cpp_extension.load(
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
            # The target architecture; given here, the builder adds no arch flags of its own.
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        extra_ldflags=["-lcuda", f"-Wl,-rpath,{jit._cuda_home() / 'lib64'}"],
        build_directory=str(cache_dir),
        verbose=False,
        with_cuda=True,
    )


def extension(device: torch.device, *, num_index_heads: int, query_length: int, poll: bool):
    """Build (outside capture) and load the plain or the polling score kernel for this geometry on `device`."""
    return _extension(
        _jit()._target_arch(device),
        int(num_index_heads),
        query_columns(num_index_heads, query_length),
        bool(poll),
    )


__all__ = ["extension", "query_columns"]
