# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading metrics files older than schema v5 (schema.STAGE_EVENTS): their stage rows under the v5 names."""
import numpy as np

from . import schema as S

# The service's landed, prefill_done and decode_done were its lease release, the prefill report and the request's end;
# a rank's first_chunk and prefill_done were the first and the last chunk's launches, its handoff_start a copy of
# prefill_done (dropped). A payload that stamped a rank's prefill_done where the host saw the forward done is read with
# prefill_done_means="gpu_done" (export --v4-prefill-done gpu_done). Simulator files older than v5: run it again.
LEGACY_STAGES = {
    "service": {"landed": "lease_released", "prefill_done": "prefill_reported", "decode_done": "decode_reported"},
    "rank": {"first_chunk": "first_chunk_launched", "prefill_done": "prefill_launched", "handoff_start": None},
}


def rename(meta, chunks, prefill_done_means):
    """Renames the stage rows of a file older than v5 in place (LEGACY_STAGES); drops the ones without a v5 name."""
    if int((meta.get("schema") or {}).get("version", S.SCHEMA_VERSION)) >= 5:
        return
    from .align import SVC, role_of

    svc = role_of(meta) == SVC
    names = dict(LEGACY_STAGES["service" if svc else "rank"])
    if not svc and prefill_done_means == "gpu_done":
        names["prefill_done"] = "prefill_gpu_done"
    old = {S.STAGES.index(a): (S.STAGES.index(b) if b else -1) for a, b in names.items()}
    for i, (h, cols) in enumerate(chunks):
        if h["tb"] != "stage":
            continue
        st = np.asarray(cols["stage"], np.int64)
        new = st.copy()
        for a, b in old.items():
            new[st == a] = b
        keep = new >= 0
        if not keep.all():
            cols = {k: (np.asarray(v)[keep] if isinstance(v, np.ndarray) else [x for x, k_ in zip(v, keep) if k_])
                    for k, v in cols.items()}
            h = dict(h, n=int(keep.sum()))
        cols["stage"] = new[keep]
        chunks[i] = (h, cols)
