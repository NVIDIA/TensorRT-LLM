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

"""Exercise cutoff ties, changing inputs, private replay and externally captured handles."""

import os
import weakref

import torch
from tllm_gvr_v2_fused import clear_cache, graph_stats, make, prefill_topk


def inputs(rows: int, keys: int, seed: int) -> tuple[torch.Tensor, ...]:
    """Construct an exactly representable score for every choice of input seed."""
    rng = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.full((rows, 32, 64), 0x22, device="cuda", dtype=torch.int8)
    qs = torch.full((rows, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    w = torch.full((rows, 32), 1 / 4096, device="cuda", dtype=torch.float32)
    k = torch.randint(0, 2, (keys, 64), device="cuda", dtype=torch.int8, generator=rng) * 0x22
    ks = torch.full((keys,), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    ends = keys - (rows - torch.arange(rows, device="cuda", dtype=torch.int32)) // 2
    ends[:4] = torch.tensor([0, 1, 511, 512], device="cuda", dtype=torch.int32)
    return q, qs, w, k, ks, ends


def check_output(ids: torch.Tensor, args: tuple[torch.Tensor, ...]) -> None:
    k, ends = args[3], args[5]
    assert ids.shape == (len(ends), 512)
    scores = (k != 0).sum(dim=1).float() / 64
    mask = torch.arange(len(k), device="cuda")[None, :] >= ends[:, None]
    ref = scores.expand(len(ends), -1).masked_fill(mask, -torch.inf).topk(512).values
    selected = scores[ids.long().clamp_min(0)].masked_fill(ids < 0, -torch.inf)
    ordered = ids.sort(dim=1).values
    assert ((ids >= -1) & (ids < ends[:, None])).all()
    assert not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()
    torch.testing.assert_close((ids >= 0).sum(1).int(), ends.clamp_max(512))
    torch.testing.assert_close(selected.sort(descending=True).values, ref, atol=0, rtol=0)


def check_cutoff_ties() -> None:
    """Cover single/multi crossing-bin ties, all-equal ties, and short-row padding."""
    clear_cache()
    rows, keys = 16, 16384
    q = torch.full((rows, 32, 64), 0x22, device="cuda", dtype=torch.int8)
    qs = torch.full((rows, 32), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    w = torch.full((rows, 32), 1 / 4096, device="cuda", dtype=torch.float32)
    ks = torch.full((keys,), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    ends = torch.full((rows,), keys, device="cuda", dtype=torch.int32)
    ends[:5] = torch.tensor([0, 1, 17, 511, 512], device="cuda", dtype=torch.int32)
    ends[5] = 513

    # Case 1: Heavy tie cluster spanning the 512th cutoff (500 high keys + 1000 tied cutoff keys).
    k = torch.zeros((keys, 64), device="cuda", dtype=torch.int8)
    k[:500, :4] = 0x22
    k[500:1500, :2] = 0x22
    args = (q, qs, w, k, ks, ends)
    check_output(prefill_topk(*args), args)

    # Case 2: All keys tied (triggers bank overflow -> exact single-pass fallback).
    k_all_tied = torch.full((keys, 64), 0x22, device="cuda", dtype=torch.int8)
    args_tied = (q, qs, w, k_all_tied, ks, ends)
    check_output(prefill_topk(*args_tied), args_tied)
    print("Cutoff tie and short-row checks passed")
    clear_cache()


def check_private() -> None:
    clear_cache()
    graph = os.environ.get("TLLM_GVR_V2_FUSED_GRAPH", "1") == "1"
    for stage, expected in enumerate(("warm", "capture", "replay")):
        # Different request storage and logical shapes map to one padded geometry.
        args = inputs(49 + stage, 65537 + stage, seed=31 + stage)
        refs = [weakref.ref(arg) for arg in args]
        args[2].requires_grad_()
        with torch.inference_mode(stage == 0):
            ids = prefill_topk(*args)
        check_output(ids, args)
        del args
        assert all(ref() is None for ref in refs), "A plan retained an input tensor"
        stats = graph_stats()
        assert stats["last_mode"] == (expected if graph else "eager"), stats
    assert stats["hits"] == 2 and stats["plans"] == 1
    assert stats["captures"] == int(graph) and stats["replays"] == 2 * int(graph)
    print("Private graph checks passed", stats)
    clear_cache()


def check_external() -> None:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        args = inputs(73, 65543, seed=47)
        handle = make(*args)
        handle()
        outer = torch.cuda.CUDAGraph()
        outer.capture_begin(capture_error_mode="thread_local")
        try:
            ids = handle()
        finally:
            outer.capture_end()
        assert handle.last_mode == "external"
        # Handles keep static intermediates and all input addresses live.
        clear_cache()
        for seed in (55, 56):
            args[3].copy_(inputs(73, 65543, seed)[3])
            outer.replay()
            check_output(ids, args)
        del outer
    try:
        handle()
    except RuntimeError as exc:
        assert "stream" in str(exc)
    else:
        raise AssertionError("Cross-stream handle execution was accepted")
    print("External graph and stream isolation checks passed")


if __name__ == "__main__":
    check_cutoff_ties()
    check_private()
    check_external()
