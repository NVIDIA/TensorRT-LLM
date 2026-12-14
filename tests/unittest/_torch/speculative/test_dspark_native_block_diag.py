# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DIAGNOSTIC: why does the 7-slot block output differ between K=7 and K=3 (batch 4)?

Hypothesis: the context-latent projections run ``batch * (K + 1)`` rows (16 vs 32 at batch 4),
cuBLAS picks a different kernel / reduction order, and the stored latents differ in the last
bits; there is no logic dependence on K. Same harness as the old
``test_worker_block_output_independent_of_k`` (test_dspark_post_chain_bitwise.PostChain, block
fixed at 7, step inputs of the K=7 stream truncated to the K's width, <= 4 accepted tokens).

(a) block hidden states K=3/5 vs K=7: max abs diff and differing-element count (printed);
(b) the projection output and the context latents for the same tokens, K vs K=7 (printed);
(c) K's run with the K=7 run's latents injected: block outputs MUST be bitwise equal (asserted;
    a failure is a logic K-dependence, i.e. a blocker);
(d) one isolated GEMM, 16 vs 32 rows, same weights (printed).

Run with ``-s`` to see the numbers.
"""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

BLOCK = 7
STEPS = 4


def _sm10x() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(not _sm10x(), reason="needs an SM10x GPU (CuTe DSL MLA decode)")


def _harness():
    path = Path(__file__).with_name("test_dspark_post_chain_bitwise.py")
    spec = importlib.util.spec_from_file_location("_dspark_post_chain_harness_diag", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _first_rows(t, batch, full_width, width):
    """Rows ``[batch * full_width]`` along the one dim of that size -> first ``width`` per request."""
    dims = [d for d, n in enumerate(t.shape) if n == batch * full_width]
    assert dims, (tuple(t.shape), batch * full_width)
    d = dims[0]
    return t.unflatten(d, (batch, full_width)).narrow(d + 1, 0, width).flatten(d, d + 1).contiguous()


class Recorder:
    """Wraps the drafter's projection / latent producers: records (record) or replaces (inject)."""

    NAMES = ("project_target_hidden", "precompute_context_kv_layer_major", "precompute_context_kv")

    def __init__(self, drafter, batch, full_width, width, inject=None):
        self.drafter, self.batch, self.full_width, self.width = drafter, batch, full_width, width
        self.inject = inject  # {name: [per-call tensors/tuples, already first-`width`-rows]}
        self.records = {n: [] for n in self.NAMES}
        self.calls = {n: 0 for n in self.NAMES}
        self.names = [n for n in self.NAMES if hasattr(type(drafter), n) or hasattr(drafter, n)]

    def __enter__(self):
        for name in self.names:
            orig = getattr(self.drafter, name)
            setattr(self.drafter, name, self._wrap(name, orig))
        return self

    def __exit__(self, *exc):
        for name in self.names:
            self.drafter.__dict__.pop(name, None)

    def _wrap(self, name, orig):
        def fn(*args, **kwargs):
            out = orig(*args, **kwargs)
            idx = self.calls[name]
            self.calls[name] += 1
            if self.inject is not None and name != "project_target_hidden":
                rec = self.inject[name][idx]
                if rec is None:
                    return out  # the path did not produce this one
                if isinstance(rec, tuple):
                    return tuple(None if r is None else r.clone() for r in rec)
                return rec.clone()
            if isinstance(out, tuple):
                self.records[name].append(tuple(None if o is None else o.detach().clone() for o in out))
            else:
                self.records[name].append(None if out is None else out.detach().clone())
            return out

        return fn


def _run(h, drafter, k, batch, tail, inject_from=None):
    """Eager steps with block 7 and K drafts. Returns per-step hidden_out, the recorder, and the
    initial pool (sanity)."""
    base = h.step_inputs(BLOCK, batch, STEPS, seed=77)
    width = k + 1
    saved = os.environ.get(h.TAIL_ENV)
    os.environ[h.TAIL_ENV] = tail
    try:
        chain = h.PostChain(drafter, k, batch, 3000, STEPS + 2, seed=11)
        chain.worker._resolved_block_size = BLOCK
        pool0 = chain.storage.clone()
        inject = None
        if inject_from is not None:
            inject = {}
            for name, recs in inject_from.records.items():
                if name == "project_target_hidden":
                    continue
                inject[name] = [
                    None
                    if r is None
                    else tuple(
                        None if x is None else _first_rows(x, batch, BLOCK + 1, width) for x in r
                    )
                    if isinstance(r, tuple)
                    else _first_rows(r, batch, BLOCK + 1, width)
                    for r in recs
                ]
        outs = []
        with Recorder(drafter, batch, BLOCK + 1, width, inject=inject) as rec:
            for accepted, num_accepted, captured in base:
                captured = captured.view(batch, BLOCK + 1, -1)[:, :width].reshape(batch * width, -1)
                chain.load_inputs(
                    (accepted[:, :width], num_accepted.clamp(max=4).clamp(max=width), captured)
                )
                _, hidden_out, _ = chain.step()
                outs.append(hidden_out.detach().clone())
            torch.cuda.synchronize()
        return outs, rec, pool0, chain.storage.clone()
    finally:
        if saved is None:
            os.environ.pop(h.TAIL_ENV, None)
        else:
            os.environ[h.TAIL_ENV] = saved


def _diff(a, b):
    if a.is_floating_point():
        d = (a.float() - b.float()).abs()
        return float(d.max()), int((a.view(torch.int16) != b.view(torch.int16)).sum()) if a.element_size() == 2 else int((a != b).sum()), a.numel()
    return 0.0, int((a != b).sum()), a.numel()


_DRAFTER = {}


def _drafter(h):
    if "d" not in _DRAFTER:
        _DRAFTER["d"] = h.build_drafter(BLOCK, max_positions=1 << 16, fused_a=False)
    return _DRAFTER["d"]


@pytest.mark.parametrize("tail", ["1", "0"], ids=["tail_fusion", "eager_prepare"])
@pytest.mark.parametrize("batch", [4, 8])
@pytest.mark.parametrize("k", [3, 5])
@torch.inference_mode()
def test_diag_block_output_vs_k7(k, batch, tail):
    h = _harness()
    drafter = _drafter(h)
    tag = f"[K={k} batch={batch} {'tail' if tail == '1' else 'eager'}]"
    ref_out, ref_rec, ref_pool0, ref_pool = _run(h, drafter, 7, batch, tail)
    got_out, got_rec, got_pool0, got_pool = _run(h, drafter, k, batch, tail)
    assert torch.equal(ref_pool0, got_pool0), "harness pools differ before any step"

    # (a) block hidden states, plain K vs K=7
    for step, (a, b) in enumerate(zip(ref_out, got_out)):
        mx, nd, n = _diff(a, b)
        print(f"(a){tag} step {step}: block hidden max|d|={mx:.3e} differing {nd}/{n}")

    # (b) projection output + context latents of the same tokens
    for name in Recorder.NAMES:
        for step, (r7, rk) in enumerate(zip(ref_rec.records[name], got_rec.records[name])):
            if r7 is None or rk is None:
                continue
            t7 = r7 if isinstance(r7, tuple) else (r7,)
            tk = rk if isinstance(rk, tuple) else (rk,)
            for i, (x7, xk) in enumerate(zip(t7, tk)):
                if x7 is None or xk is None:
                    continue
                x7s = _first_rows(x7, batch, BLOCK + 1, k + 1)
                mx, nd, n = _diff(x7s, xk)
                print(
                    f"(b){tag} step {step} {name}[{i}] rows {batch * (BLOCK + 1)} vs "
                    f"{batch * (k + 1)}: max|d|={mx:.3e} differing {nd}/{n}"
                )

    # (c) inject K=7's latents into K's run: block outputs must be bitwise equal
    inj_out, _, _, inj_pool = _run(h, drafter, k, batch, tail, inject_from=ref_rec)
    assert len(ref_rec.records["precompute_context_kv_layer_major"]) + len(
        ref_rec.records["precompute_context_kv"]
    ), "no latent producer was called"
    for step, (a, b) in enumerate(zip(ref_out, inj_out)):
        mx, nd, n = _diff(a, b)
        print(f"(c){tag} step {step}: block hidden with injected latents max|d|={mx:.3e} differing {nd}/{n}")
    mx, nd, n = _diff(ref_pool, inj_pool)
    print(f"(c){tag} context pool after the steps, injected vs K=7: differing {nd}/{n}")
    for step, (a, b) in enumerate(zip(ref_out, inj_out)):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), (
            f"LOGIC K-DEPENDENCE {tag} step {step}: block output differs even with identical "
            "context latents"
        )


@torch.inference_mode()
def test_diag_single_gemm_row_count_invariance():
    """(d) The same weights, the first 16 rows of a 32-row GEMM vs a 16-row GEMM (informational)."""
    h = _harness()
    gen = torch.Generator(device="cuda").manual_seed(0)
    cases = {
        "fc (HIDDEN*N_CAPTURE -> HIDDEN)": (h.HIDDEN * h.N_CAPTURE, h.HIDDEN),
        "kv_a (HIDDEN -> LATENT)": (h.HIDDEN, h.LATENT),
    }
    for name, (kin, kout) in cases.items():
        w = (torch.randn(kout, kin, generator=gen, device="cuda") * 0.02).bfloat16()
        for rows_small, rows_big in ((16, 32), (32, 64), (4, 8), (8, 16), (28, 56)):
            x = torch.randn(rows_big, kin, generator=gen, device="cuda").bfloat16()
            big = torch.nn.functional.linear(x, w)[:rows_small]
            small = torch.nn.functional.linear(x[:rows_small].contiguous(), w)
            nd = int((big.view(torch.int16) != small.view(torch.int16)).sum())
            print(f"(d) {name}: {rows_small} vs {rows_big} rows: differing {nd}/{small.numel()}")
