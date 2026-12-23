# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The BF16 edge-layer stacked call as ONE persistent launch (bf16pex, served=1).
# ruff: noqa: E501
"""``call(stacks, x, local_ids, weights_bf16)`` -> ``[rows [M * 8, 4096] (row t * 8 + k), weights_bf16, index [M, 8]]``
(index = t * 8 + k for a local slot, else -1: the window-id row map the finalize reads) or None (the served call runs).

Reads the served stacks in place (TRTLLM-gen shuffled BlockMajorK, ``w3_w1_weight`` [64, 64, 8192, 64], ``w2_weight``
[64, 64, 4096, 64]): no weight copy. Bitwise to the served ``trtllm_bf16_routed_moe`` rows. Takes calls of
1..32 rows (ONE compiled kernel, the row count a runtime argument: per-row-count builds faulted at
1 row); everything else returns None. One workspace per device (16.6 MB, epoch
words per CTA; launches on one stream are sequential). Grid = SM count, one CTA per SM, claim queues (no co-residency
assumption). Knob: MUSESPARK_OPEN_EDGE_PEX=1 (hooked in ring_buddy); STAGES = 10.
"""

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if not __package__ and _HERE not in sys.path:  # run as a top-level module (out-of-tree directory)
    sys.path.insert(0, _HERE)

HIDDEN = 4096
INTER = 4096
TOP_K = 8
WIN = 64
#: ``MUSESPARK_OPEN_TOPK_EDGE40=1`` also takes 33..64-row calls on a 64-token-column build (columns are independent: every
#: routed row keeps its bits); 1..32 rows keep the 32-column build. Off: 1..32 rows only, as before.
EDGE40 = os.environ.get("MUSESPARK_OPEN_TOPK_EDGE40", "0") == "1"
MAX_ROWS = 64 if EDGE40 else 32
STAGES64 = 8
STAGES = 10
EARLY_TRIGGER = 1
_state = {}
_said = set()


def _log(key, msg):
    if key in _said:
        return
    _said.add(key)
    try:
        from tensorrt_llm.logger import logger

        logger.info(f"[EDGE_PEX] {msg}")
    except Exception:  # noqa
        print(f"[EDGE_PEX] {msg}", flush=True)


def _dev_state(device):
    st = _state.get(device)
    if st is None:
        if __package__:
            from . import bf16pex as BP
        else:
            import bf16pex as BP
        nsm = torch.cuda.get_device_properties(device).multi_processor_count
        st = dict(
            BP=BP,
            ctas=nsm,
            fns={},
            ws=torch.zeros(BP.ws_bytes(1, 1), dtype=torch.uint8, device=device),
        )
        _state[device] = st
        _log(
            ("ws", device),
            f"workspace {st['ws'].numel() / 1e6:.1f} MB on {device}, grid {nsm}, stages {STAGES}, early trigger {EARLY_TRIGGER}",
        )
    return st


def _fn(st, ntok=32):
    fn = st["fns"].get(ntok)
    if fn is None:
        import cutlass
        import cutlass.cute as cute
        from cuda.bindings import driver as cuda
        from cutlass.cute.runtime import make_ptr

        BP = st["BP"]
        kern = BP.Bf16Pex(
            st["ctas"],
            num_stages=STAGES if ntok == 32 else STAGES64,
            evict_first=1,
            served=1,
            early_trigger=EARLY_TRIGGER,
            ntok=ntok,
        )
        dummy = torch.empty(1024, dtype=torch.bfloat16, device="cuda")
        p = [
            make_ptr(cutlass.BFloat16, dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for _ in range(3)
        ]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        z = cutlass.Int64(0)
        fn = cute.compile(kern.run, *p, z, z, z, z, z, z, z, cutlass.Int32(1), stream)
        st["fns"][ntok] = fn
        _log(
            ("compiled", ntok),
            f"compiled the {ntok}-column build (calls up to {ntok} rows) ({'graph capture' if torch.cuda.is_current_stream_capturing() else 'eager'})",
        )
    return fn


def takes(stacks, x, local_ids):
    w13 = stacks.get("w3_w1_weight") if isinstance(stacks, dict) else None
    w2 = stacks.get("w2_weight") if isinstance(stacks, dict) else None
    if w13 is None or w2 is None or not isinstance(x, torch.Tensor):
        return False
    m = x.shape[0]
    return (
        0 < m <= MAX_ROWS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and tuple(x.shape) == (m, HIDDEN)
        and local_ids.dtype == torch.int32
        and local_ids.is_contiguous()
        and tuple(local_ids.shape) == (m, TOP_K)
        and w13.dtype == torch.bfloat16
        and tuple(w13.shape) == (WIN, HIDDEN // 64, 2 * INTER, 64)
        and w2.dtype == torch.bfloat16
        and tuple(w2.shape) == (WIN, INTER // 64, HIDDEN, 64)
        and w13.is_contiguous()
        and w2.is_contiguous()
    )


def call(stacks, x, local_ids, weights_bf16):
    if not takes(stacks, x, local_ids):
        if isinstance(x, torch.Tensor):
            _log(
                ("declined", tuple(x.shape)),
                f"declined call x {tuple(x.shape)} {x.dtype} (served call runs)",
            )
        return None
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    rows = x.shape[0]
    st = _dev_state(x.device)
    fn = _fn(st, 32 if rows <= 32 else 64)
    out = torch.empty((rows * TOP_K, HIDDEN), dtype=torch.bfloat16, device=x.device)
    index = torch.empty((rows, TOP_K), dtype=torch.int32, device=x.device)
    w13 = stacks["w3_w1_weight"]
    w2 = stacks["w2_weight"]
    fn(
        make_ptr(cutlass.BFloat16, w13.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, w2.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(local_ids.data_ptr()),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int64(st["ws"].data_ptr()),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(index.data_ptr()),
        cutlass.Int32(rows),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    _log(
        ("engaged", rows, torch.cuda.is_current_stream_capturing()),
        f"{'EDGE40 ' if rows > 32 else ''}engaged at {rows} rows ({'graph capture' if torch.cuda.is_current_stream_capturing() else 'eager'})",
    )
    return [out, weights_bf16, index]
