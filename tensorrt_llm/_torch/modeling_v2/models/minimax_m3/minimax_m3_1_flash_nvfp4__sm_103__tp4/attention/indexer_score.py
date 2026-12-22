# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The MiniMax-M3.1 sm_103 DEP ModelCore's attention/indexer_score.py plus the lean prologue (`_LEAN_PROLOGUE_EDITS`),
# built under a namespace of its own, and with the edited sources written through a per-process temporary file; a
# ModelCore cannot import a sibling, and the DEP ModelCore's kernel has no lean prologue.
"""The score kernel of this ModelCore's Q8KV4 decode indexer: the MSA v1 indexer source with edits.

The edits (`_EDITS`, then `_TABLE_PREFETCH_EDITS`, then `_LEAN_PROLOGUE_EDITS`) are applied to a private copy of the
indexer csrc (`indexer/decode/q8kv4/csrc` of MSA v1, `msa_v1_q8kv4`, fetched from MiniMax-AI/MSA), under a namespace
of their own, and built as a separate extension per (architecture, index heads, MMA width):

* a runtime `flags` argument: bit 0 issues the historical pages (written by earlier steps) before the
  grid-dependency wait, bit 1 releases the dependent launch once the CTA has issued its last page load;
* the schedule is read before the dependency wait only with bit 0;
* at a span boundary the transport warp issues the next span's first pages instead of waiting for the Q reload;
* the steady-state transport loop takes each page's physical index from a page-table chunk its lanes read 32 pages
  ahead (the same pages load into the same slots in the same order);
* lean prologue: with bit 0, the transport warp's lanes read the share's bounds, its first request and that request's
  first page in the share from the plan's per-worker fields (written next to the worker boundaries), then the
  request's page-prefix bounds, its length and the span's first page-table entries: two rounds of reads, in flight
  while the barriers are set up, where the scheduler walk makes five dependent ones before the first page load. Lane 0
  stores the walk's state when the fields agree with the page prefix (or the share is empty), else runs the walk, and
  the lanes use the length and table entries only when they agree; the transport warp also prefetches the two TMA
  descriptors at entry. Every page still loads into the same slot in the same order.

The scores are those of the unedited kernel. Every anchor must apply exactly once; a family source that moved
fails the build instead of running the unedited kernel.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import os
import tempfile
from pathlib import Path

import torch

from tensorrt_llm.logger import logger

_NAMESPACE_OLD = "minimax::msa_v1::indexer::decode::q8kv4"
_NAMESPACE_NEW = "mv2_m31_tp4_indexer_score::q8kv4"

# (file under csrc/, exact anchor, replacement).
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

_TABLE_PREFETCH_EDITS = (
    (
        "include/sm100/common/indexer_gemm_traits.hpp",
        "  static constexpr int kMaxPagesPerCta = 8;\n",
        "  static constexpr int kMaxPagesPerCta = 8;\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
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
        "      if (warp_idx == kTransportWarp) {\n"
        "        // Table prefetch: lane l holds the entry of page 32 c + l; chunk c + 1 is read while\n"
        "        // chunk c's pages are issued.\n"
        "        auto table_chunk = [&](int chunk) {\n"
        "          int const entry = chunk * cutlass::NumThreadsPerWarp + lane_idx;\n"
        "          return entry < page_count ? __ldg(table + page_begin + entry) : 0;\n"
        "        };\n"
        "        int current = table_chunk(Traits::kMaxPagesPerCta / cutlass::NumThreadsPerWarp);\n"
        "        int ahead = table_chunk(Traits::kMaxPagesPerCta / cutlass::NumThreadsPerWarp + 1);\n"
        "        for (int page = Traits::kMaxPagesPerCta; page < page_count; ++page) {\n"
        "          if (page % cutlass::NumThreadsPerWarp == 0) {\n"
        "            current = ahead;\n"
        "            ahead = table_chunk(page / cutlass::NumThreadsPerWarp + 1);\n"
        "          }\n"
        "          int const physical =\n"
        "              __shfl_sync(0xffffffffu, current, page % cutlass::NumThreadsPerWarp);\n"
        "          int const ticket = ticket_base + page;\n"
        "          int const slot = ticket % Traits::kMaxPagesPerCta;\n"
        "          Base::wait(storage.page_consumed_barriers + slot,\n"
        "                     ((ticket / Traits::kMaxPagesPerCta) - 1) & 1);\n"
        "          if (cute::elect_one_sync()) {\n"
        "            Base::issue_page_load(params, storage, slot, physical);\n"
        "          }\n"
        "        }\n",
    ),
)

# The lean prologue (see the module docstring), applied after the table prefetch: on an early layer every lane of the
# transport warp reads its share's bounds, its first request and that request's first page in the share (the plan's
# per-worker fields), then the request's page-prefix bounds, its length and the page-table entry of the lane's page,
# all issued before the barrier setup. The non-early layer keeps the walk after its grid-dependency wait.
_LEAN_PROLOGUE_EDITS = (
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "    int const lane_idx = thread_idx % 32;\n"
        "    // Work metadata is independent of barrier setup and TMEM allocation.\n"
        "    if (thread_idx == kTransportWarp * cutlass::NumThreadsPerWarp) {\n"
        "      if (params.early) {\n"
        "        Base::initialize_work(params, storage);\n"
        "      }\n"
        "      for (int slot = 0; slot < Traits::kMaxPagesPerCta; ++slot) {\n"
        "        Base::init_barrier(storage.page_barriers + slot, 1);\n"
        "      }\n"
        "    }\n",
        "    int const lane_idx = thread_idx % 32;\n"
        "    // The page loads' TMA descriptors are fetched while the first span is set up (CUTLASS's\n"
        "    // prefetch_tma_descriptor), so the first issue does not wait on them.\n"
        "    if (thread_idx == kTransportWarp * cutlass::NumThreadsPerWarp) {\n"
        '      asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&params.packed_k)) : "memory");\n'  # noqa: E501
        '      asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&params.k_scale)) : "memory");\n'  # noqa: E501
        "    }\n"
        "    // Lean prologue: on an early layer the transport warp's first-span reads, two rounds before the barrier\n"
        "    // setup (the plan's per-worker fields, then the request's prefix bounds, length and page-table entries).\n"  # noqa: E501
        "    int lean_begin = 0;\n"
        "    int lean_end = 0;\n"
        "    int lean_batch = -1;\n"
        "    int lean_page = -1;\n"
        "    int lean_request_begin = 0;\n"
        "    int lean_request_end = 0;\n"
        "    int lean_kv = 0;\n"
        "    int lean_physical = 0;\n"
        "    if (params.early && warp_idx == kTransportWarp) {\n"
        "      int const worker = int(blockIdx.x);\n"
        "      int32_t const *boundaries = params.scheduler_workspace_ptr + params.batch + 1;\n"
        "      int32_t const *first = params.scheduler_workspace_ptr + params.batch + params.sm_count + 2;\n"
        "      lean_begin = boundaries[worker];\n"
        "      lean_end = boundaries[worker + 1];\n"
        "      lean_batch = first[worker];\n"
        "      lean_page = first[params.sm_count + worker];\n"
        "      if (lean_begin < lean_end && lean_batch >= 0 && lean_batch < params.batch) {\n"
        "        lean_request_begin = params.scheduler_workspace_ptr[lean_batch];\n"
        "        lean_request_end = params.scheduler_workspace_ptr[lean_batch + 1];\n"
        "        lean_kv = __ldg(params.kv_lengths_ptr + lean_batch);\n"
        "        int const logical = lean_page + lane_idx;\n"
        "        if (lean_page >= 0 && logical < params.max_pages) {\n"
        "          lean_physical =\n"
        "              __ldg(params.page_table_ptr + size_t(lean_batch) * params.max_pages + logical);\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "    // The walk's state follows from these reads when the first request's prefix bounds hold the share's begin\n"  # noqa: E501
        "    // and the first page is begin minus that request's prefix (Base::next_work then stops at once). Evaluated\n"  # noqa: E501
        "    // where it is used, after the barrier setup, so the reads stay in flight meanwhile.\n"
        "    auto lean_agrees = [&]() {\n"
        "      return lean_begin < lean_end && lean_batch >= 0 && lean_batch < params.batch &&\n"
        "             lean_request_begin <= lean_begin && lean_begin < lean_request_end &&\n"
        "             lean_page == lean_begin - lean_request_begin;\n"
        "    };\n"
        "    // Work metadata is independent of barrier setup and TMEM allocation.\n"
        "    if (thread_idx == kTransportWarp * cutlass::NumThreadsPerWarp) {\n"
        "      for (int slot = 0; slot < Traits::kMaxPagesPerCta; ++slot) {\n"
        "        Base::init_barrier(storage.page_barriers + slot, 1);\n"
        "      }\n"
        "      if (params.early) {\n"
        "        if (lean_agrees()) {\n"
        "          int const span_end = min(lean_end, lean_request_end);\n"
        "          storage.worker_end = lean_end;\n"
        "          storage.batch_idx = lean_batch;\n"
        "          storage.page_begin = lean_page;\n"
        "          storage.page_count = span_end - lean_begin;\n"
        "          storage.next_page = span_end;\n"
        "        } else if (lean_begin >= lean_end) {\n"
        "          // An empty share: what Base::initialize_work stores (Base::next_work returns at once).\n"
        "          storage.next_page = lean_begin;\n"
        "          storage.worker_end = lean_end;\n"
        "          storage.batch_idx = lean_batch;\n"
        "          storage.page_count = 0;\n"
        "        } else {\n"
        "          Base::initialize_work(params, storage);\n"
        "        }\n"
        "      }\n"
        "    }\n",
    ),
    (
        "include/sm100/collective/sm100_indexer_gemm_umma.hpp",
        "          int const kv = __ldg(params.kv_lengths_ptr + storage.batch_idx);\n"
        "          if (logical < (kv - params.query_length) / Traits::kPageTokens) {\n"
        "            Base::issue_page_load(params, storage, lane_idx, __ldg(table + logical));\n"
        "          } else {\n",
        "          bool const lean_ok = lean_agrees();\n"
        "          int const kv = lean_ok ? lean_kv : __ldg(params.kv_lengths_ptr + storage.batch_idx);\n"
        "          if (logical < (kv - params.query_length) / Traits::kPageTokens) {\n"
        "            Base::issue_page_load(params, storage, lane_idx,\n"
        "                                  lean_ok ? lean_physical : __ldg(table + logical));\n"
        "          } else {\n",
    ),
)


def _jit():
    from msa_v1_q8kv4.indexer.decode.q8kv4 import jit

    return jit


def _edits_digest() -> str:
    digest = hashlib.sha256(_NAMESPACE_NEW.encode())
    for path, old, new in _EDITS + _TABLE_PREFETCH_EDITS + _LEAN_PROLOGUE_EDITS:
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


@functools.lru_cache(maxsize=1)
def _sources() -> Path:
    """The edited private copy of the family indexer csrc."""
    jit = _jit()
    root = (
        jit._cache_root().parent.parent
        / "mv2_m31_tp4_indexer_score"
        / f"{jit._source_digest()}_{_edits_digest()}"
    )
    texts = {
        str(path.relative_to(jit._CSRC)): path.read_text(encoding="utf-8")
        for path in sorted(jit._CSRC.rglob("*"))
        if path.is_file()
    }
    for rel, old, new in _EDITS + _TABLE_PREFETCH_EDITS + _LEAN_PROLOGUE_EDITS:
        text = texts.get(rel)
        if text is None or text.count(old) != 1:
            raise RuntimeError(
                f"the family Q8KV4 indexer source {rel} no longer holds an anchor of this ModelCore's score kernel"
            )
        texts[rel] = text.replace(old, new)
    for rel, text in texts.items():
        _write_if_changed(root / "csrc" / rel, text.replace(_NAMESPACE_OLD, _NAMESPACE_NEW))
    return root / "csrc"


def query_columns(num_index_heads: int, query_length: int) -> int:
    """The family JIT's smallest legal TMEM-source MMA width for these rows."""
    return ((query_length * num_index_heads + 15) // 16) * 16


@functools.lru_cache(maxsize=None)
def _extension(arch: str, num_index_heads: int, columns: int):
    import jinja2
    from torch.utils import cpp_extension

    jit = _jit()
    csrc = _sources()
    mode = jit._dequant_mode(arch)
    uri = (
        f"mv2_m31_tp4_indexer_score_{mode}_{arch}_h{num_index_heads}_n{columns}_{csrc.parent.name}"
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
    module = cpp_extension.load(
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
    logger.info(
        f"[M3.1 sm103 tp4] Q8KV4 indexer score kernel {uri}: lean prologue (early layers' first-span loads from the "
        "plan's per-worker fields), page table read a chunk ahead, next span's first pages issued at a span's end"
    )
    return module


def extension(device: torch.device, *, num_index_heads: int, query_length: int):
    """Build (outside capture) and load the edited score kernel for this geometry on `device`."""
    return _extension(
        _jit()._target_arch(device),
        int(num_index_heads),
        query_columns(num_index_heads, query_length),
    )


__all__ = ["extension", "query_columns"]
