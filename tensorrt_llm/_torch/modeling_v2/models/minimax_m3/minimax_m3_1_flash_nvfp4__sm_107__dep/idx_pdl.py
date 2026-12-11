# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_IDX_PDL: the index-K decode reader starts while the horizontal producer still runs (exact).

On a pure-decode step whose NVFP4 index-K pages the horizontal producer writes itself (DEP_IDXK_PRODUCER_NVFP4), the
producer (minimaxM3Nvfp4QKVIndexerNormRopeKVInsertKernel) fires its PDL launch_dependents trigger right after its own
grid-dependency wait instead of at exit, so the Q8KV4 decode reader that follows it launches early; the reader then
L2-prefetches the first PREWAIT_PREFETCH_PAGES pages of each CTA's range before its griddepcontrol.wait. Bitwise the
same: the reader still reads every producer output (q, index-Q, the new index-K rows) after its wait, which waits for
the whole producer grid; the prefetches are non-binding hints. vLLM's reader also starts before its producer ends.
"""

from __future__ import annotations

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k as _ik

from . import idxk_nvfp4 as _ikn

# Pages per reader CTA prefetched before the PDL wait: the depth of the reader's four-stage raw page ring (the chain
# microbenchmark measured four best). The prefetches are hints: a reader with a deeper ring reads the same values.
PREWAIT_PREFETCH_PAGES = 4


def install() -> bool:
    """Switch on the producer's early trigger and the reader's pre-wait prefetch; returns whether they are on.
    Process-wide, so call it before the first forward."""
    _ikn.set_idx_pdl_early_trigger(True)
    _ik.set_decode_prewait_prefetch(PREWAIT_PREFETCH_PAGES)
    return _ikn.idx_pdl_early_trigger()


def status(installed: bool) -> str:
    """The item's state for the rank's engagement line."""
    if installed:
        return f"on (reader prefetch {_ik.decode_prewait_prefetch()} pages)"
    return "not installed"
