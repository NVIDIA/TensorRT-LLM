# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix of this target's fused all-reduce + mHC boundary (`ops/comm/mhc_ar_boundary.py`).

Same shape as the catalog's collective matrices (`tests/unittest/_torch/modeling_v2/comm/`): run plainly, this
script is its own launcher. It spawns one rank per device named in CUDA_VISIBLE_DEVICES (the op is compiled for
4) and kills the whole process group on the first failure or at the deadline, because a broken collective hangs
rather than raising.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _mhc_ar_boundary_op_matrix.py

Every rank can regenerate every other rank's partial from the seed, so the reference is arithmetic rather than a
second collective. The IPC workspace's one host-side exchange of memory handles goes through a gloo group, as in
the catalog's allreduce matrix. The mHC inputs are the checkpoint-like ones of the target's mHC op tests
(`mhc/_glm53_mhc_inputs.py`).

Not a pytest module: the `check_*` bodies are one ordered sequence inside one job and read rank state that only
`_run_one_rank` binds.
"""

import os
import signal
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, List

import torch
import torch.distributed as dist

assert torch.cuda.is_available(), "the fused boundary requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900

# Bound inside the rank body, never in the launcher: importing the entry pulls in tensorrt_llm, and the launcher
# must carry no CUDA or MPI state.
entry: Any = None
library_allreduce: Any = None
assert_within_ulp: Any = None
mhc_inputs: Any = None
WORKSPACE: Any = None
HELD = 0  # the most rows the device's resident clusters take (``max_rows``)
RANK = 0
WORLD = 1
HOST_GROUP: Any = None
MAPPING: Any = None

MULT, HIDDEN, MIX = 4, 4096, 24
NORM_EPS, HC_EPS, SINKHORN_EPS, POST_MULT, LAYER_INPUT_EPS = 1e-6, 1e-6, 1e-6, 2.0, 1e-5

# The bands `_compare` and `_compare_unfused` gate on, and how they were measured, are in their docstrings.
STREAM_ELEMENT_ULP, STREAM_RMS_ULP, COEFF_ATOL, LAYER_ELEMENT_ULP, LAYER_RMS_ULP = (
    3.0,
    0.5,
    5e-3,
    4.0,
    1.0,
)
UNFUSED_COEFF_ATOL, UNFUSED_ELEMENT_ULP, UNFUSED_RMS_ULP = 1e-4, 3.0, 0.25
LOGIT_ATOL = 1e-2
OUTPUTS = ("residual_out", "post_out", "comb_out", "layer_input")
# 1: rank 0 prints each call's deviations in the band's units; 2: prints them and gates nothing.
REPORT = os.environ.get("MHC_AR_MATRIX_REPORT", "0")


class _HostExchange:
    """The one call `IpcMemory` makes on `Distributed`: a TP-group allgather of host objects."""

    def tp_allgather(self, obj: Any) -> List[Any]:
        gathered: List[Any] = [None] * WORLD
        dist.all_gather_object(gathered, obj, group=HOST_GROUP)
        return gathered


class _TunerExchange(_HostExchange):
    """The collectives the autotuner's distributed tuning makes, over the host group."""

    def tp_cp_allgather(self, obj: Any) -> List[Any]:
        return self.tp_allgather(obj)

    def tp_barrier(self) -> None:
        dist.barrier(group=HOST_GROUP)

    def tp_cp_broadcast(self, obj: Any, root: int = 0) -> Any:
        box = [obj]
        dist.broadcast_object_list(box, src=root, group=HOST_GROUP)
        return box[0]


def _cells() -> list:
    """The op's cells this device holds: every one on GB300 (7 clusters of 16 CTAs)."""
    return [cell for cell in entry.CELLS if cell.spec["rows"] <= HELD]


def _partial(rank: int, rows: int, seed: int) -> torch.Tensor:
    """One rank's share of a block output, at the scale an o_proj / MoE partial has."""
    gen = torch.Generator(device="cuda").manual_seed(seed * 977 + rank + 1)
    return (torch.randn(rows, HIDDEN, generator=gen, device="cuda") * 0.5).to(torch.bfloat16)


def _boundary_inputs(rows: int, seed: int) -> dict:
    """The streams, the previous block's coefficients and the next block's mixer and norm (shared by the ranks),
    as the target's mHC op tests draw them: BF16-representable mixer weights at the checkpoint's scale."""
    gen = mhc_inputs.generator(seed * 31 + 7)
    post, comb = mhc_inputs.coefficients(rows, gen)
    fn, scale, base = mhc_inputs.mixer(gen)
    return dict(
        residual=mhc_inputs.streams(rows, gen),
        post=post,
        comb=comb.contiguous(),
        fn=fn,
        scale=scale,
        base=base,
        norm_weight=mhc_inputs.norm_weight(gen),
    )


def _scalars(cell, logits_in: bool = False, logits_out: bool = False) -> dict:
    return dict(
        sinkhorn_iters=cell.spec["sinkhorn_iters"],
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
        sinkhorn_eps=SINKHORN_EPS,
        post_mult=POST_MULT,
        layer_input_eps=LAYER_INPUT_EPS,
        comb_logits_in=logits_in,
        comb_logits_out=logits_out,
    )


def _report(tag: str, out, ref) -> None:
    """Print each output's deviation in the units the bands gate on."""
    # Imported here, not at module scope: _validating imports tensorrt_llm, which the launcher must not, and the
    # rank body puts it on sys.path.
    from _validating import ULP

    ulp = ULP[torch.bfloat16]
    parts = []
    for name, o, r in zip(OUTPUTS, out, ref):
        d = o.float() - r.float()
        if r.dtype != torch.bfloat16:
            parts.append(f"{name} {d.abs().max().item():.3g} abs")
            continue
        flat_d, flat_r = d.reshape(-1, r.shape[-1]), r.float().reshape(-1, r.shape[-1])
        row_scale = flat_r.abs().amax(1, keepdim=True).clamp_min(1e-9)
        element = (flat_d.abs() / row_scale).max().item() / ulp
        rms = (flat_d.square().mean().sqrt() / flat_r.square().mean().sqrt()).item() / ulp
        parts.append(f"{name} {element:.2f} ulp {rms:.3f} rms")
    print(f"[report] {tag}: " + ", ".join(parts), flush=True)


def _compare(out, ref, tag: str = "") -> None:
    """Against the FP32 reference: the streams within 3 ulp per element of the row scale and 0.5 ulp relative RMS,
    ``post`` and ``comb`` within 5e-3 absolute, the layer input within 4 ulp per element and 1 ulp RMS -- the band
    of the unfused ``mhc_fused_hc`` op test (``mhc/test_modeling_v2_mhc_fused_hc.py``), whose CUDA-core tactics
    differ from the same reference in the same way.

    Measured on GB300 over the cells (3 seeds each): the streams are the reference's FP32 sums rounded once, apart
    from rare one-step flips. From 32 rows the mixer reads the BF16 streams like the reference and the coefficients
    differ only in summation order; below 32 rows it reads the FP32 streams before their rounding, which moves a
    mixer output by about 0.15% of its spread, as the unfused FMA tactics do. A reduction that drops a rank moves
    every output by tens to hundreds of times its band; `check_the_gate_discriminates_a_wrong_reduction` checks it.
    """
    if REPORT in ("1", "2") and RANK == 0:
        _report(tag or "reference", out, ref)
    if REPORT == "2":
        return
    residual_out, post_out, comb_out, layer_input = out
    ref_residual, ref_post, ref_comb, ref_layer_input = ref
    assert_within_ulp(
        residual_out, ref_residual, element_ulp=STREAM_ELEMENT_ULP, rms_ulp=STREAM_RMS_ULP
    )
    torch.testing.assert_close(post_out, ref_post, rtol=0.0, atol=COEFF_ATOL)
    torch.testing.assert_close(comb_out, ref_comb, rtol=0.0, atol=COEFF_ATOL)
    assert_within_ulp(
        layer_input, ref_layer_input, element_ulp=LAYER_ELEMENT_ULP, rms_ulp=LAYER_RMS_ULP
    )


def _compare_unfused(out, unfused, tag: str = "") -> None:
    """Against the unfused kernels at the tactic a decode step tunes: the streams bit for bit, ``post`` and
    ``comb`` within 1e-4 absolute, the layer input within 3 ulp per element and 0.25 ulp RMS.

    The all-reduced rows and the new streams are the same FP32 sums in the same order. The mixer, the sum of squares
    and the collapsed row's sum of squares (from the Gram matrix here) are summed in other orders, and the
    coefficients' arithmetic is BigFuse's; measured on GB300 over the cells: the coefficients within 2e-5, the
    layer input within 2.1 ulp per element and 0.15 ulp RMS (about 1% of its elements one step apart).
    """
    if REPORT in ("1", "2") and RANK == 0:
        _report(tag or "unfused", out, unfused)
    if REPORT == "2":
        return
    residual_out, post_out, comb_out, layer_input = out
    ref_residual, ref_post, ref_comb, ref_layer_input = unfused
    assert torch.equal(residual_out, ref_residual), (
        "the new streams differ from the unfused kernels' bits"
    )
    torch.testing.assert_close(post_out, ref_post, rtol=0.0, atol=UNFUSED_COEFF_ATOL)
    torch.testing.assert_close(comb_out, ref_comb, rtol=0.0, atol=UNFUSED_COEFF_ATOL)
    assert_within_ulp(
        layer_input, ref_layer_input, element_ulp=UNFUSED_ELEMENT_ULP, rms_ulp=UNFUSED_RMS_ULP
    )


def _run(rows: int, seed: int, cell, inputs: dict | None = None, logits_in=False, logits_out=False):
    inputs = _boundary_inputs(rows, seed) if inputs is None else inputs
    scalars = _scalars(cell, logits_in, logits_out)
    out = entry(_partial(RANK, rows, seed), WORKSPACE, RANK, **inputs, **scalars)
    ref = entry.reference(
        [_partial(r, rows, seed) for r in range(WORLD)], WORKSPACE, RANK, **inputs, **scalars
    )
    return out, ref


def _digest(tensors) -> int:
    torch.cuda.synchronize()
    return zlib.crc32(
        b"".join(t.contiguous().view(torch.uint8).cpu().numpy().tobytes() for t in tensors)
    )


def check_certified_cells() -> None:
    """Every cell, three seeds, against the entry's reference and the band; every rank returns the same bits."""
    for cell in _cells():
        rows = cell.spec["rows"]
        for seed in range(3):
            out, ref = _run(rows, seed, cell)
            _compare(out, ref, f"rows {rows} seed {seed}")
            digests = _HostExchange().tp_allgather(_digest(out))
            assert len(set(digests)) == 1, f"the ranks' outputs differ at {rows} rows: {digests}"


def check_fp32_weights() -> None:
    """Mixer weights that are not BF16 values (an FP32 refit), which the kernel multiplies as a BF16 high part plus
    a BF16 remainder, against the reference and the band."""
    cells = {c.spec["rows"]: c for c in _cells()}
    for rows in (4, 28, 32, 128):
        if rows not in cells:
            continue
        cell = cells[rows]
        inputs = _boundary_inputs(rows, 80)
        fn = (
            torch.randn(inputs["fn"].shape, device="cuda", generator=mhc_inputs.generator(81))
            * 0.03
        )
        assert not torch.equal(fn, fn.to(torch.bfloat16).float())
        inputs["fn"] = fn
        out, ref = _run(rows, 80, cell, inputs)
        _compare(out, ref, f"rows {rows} fp32 weights")


def check_logits_in_and_out() -> None:
    """A comb that holds the Sinkhorn input, and a returned comb that does, against the reference.

    The returned logits are compared after the reference's Sinkhorn normalization, in the band of a normalized comb,
    and as they are within 1e-2 absolute: they are the combination entries before their softmax, of magnitude up to
    about 6 at these inputs, and below 32 rows the FP32-stream mixer moves them by up to 5.1e-3 (measured on GB300).
    """
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.mhc.mhc_big_fuse import (  # noqa: E501
        sinkhorn,
    )

    for cell in _cells():
        rows = cell.spec["rows"]
        inputs = _boundary_inputs(rows, 60)
        inputs["comb"] = torch.randn(
            rows, MULT, MULT, device="cuda", generator=mhc_inputs.generator(61)
        )
        out, ref = _run(rows, 60, cell, inputs, logits_in=True, logits_out=True)
        iters = cell.spec["sinkhorn_iters"]
        normalized = [sinkhorn(t[2], iters, SINKHORN_EPS) for t in (out, ref)]
        _compare(
            (*out[:2], normalized[0], out[3]),
            (*ref[:2], normalized[1], ref[3]),
            f"rows {rows} logits",
        )
        if REPORT != "2":
            torch.testing.assert_close(out[2], ref[2], rtol=0.0, atol=LOGIT_ATOL)


def check_deferred_sinkhorn_is_bit_exact() -> None:
    """Two calls in a row give the same bits whether the second normalizes the first one's comb or the first does."""
    for cell in _cells():
        rows = cell.spec["rows"]
        first, second = _boundary_inputs(rows, 70), _boundary_inputs(rows, 71)
        scalars = _scalars(cell)
        site = {k: second[k] for k in ("fn", "scale", "base", "norm_weight")}
        runs = []
        for deferred in (False, True):
            a = entry(
                _partial(RANK, rows, 70),
                WORKSPACE,
                RANK,
                **first,
                **dict(scalars, comb_logits_out=deferred),
            )
            b = entry(
                _partial(RANK, rows, 71),
                WORKSPACE,
                RANK,
                residual=a[0],
                post=a[1],
                comb=a[2],
                **site,
                **dict(scalars, comb_logits_in=deferred),
            )
            runs.append((a, b))
        (a0, b0), (a1, b1) = runs
        assert torch.equal(a0[0], a1[0]) and torch.equal(a0[3], a1[3]) and torch.equal(a0[1], a1[1])
        for name, u, v in zip(OUTPUTS, b0, b1):
            assert torch.equal(u, v), f"{name} at {rows} rows differs with the Sinkhorn deferred"


def check_interleaves_with_the_library_allreduce() -> None:
    """The op and the library's one-shot all-reduce share the workspace's Lamport rotation: alternate them, with
    messages of different sizes so that each call clears what a different-sized one left."""
    cells = {c.spec["rows"]: c for c in _cells()}
    for seed, rows, lib_rows in ((0, 4, 8), (1, 128, 512), (2, 16, 1), (3, 64, 128), (4, 1, 8)):
        if rows not in cells:
            continue
        cell = cells[rows]
        out, ref = _run(rows, seed, cell)
        _compare(out, ref, f"interleaved rows {rows}")
        x = _partial(RANK, lib_rows, 100 + seed)
        summed = library_allreduce(x)
        expect = torch.stack([_partial(r, lib_rows, 100 + seed).float() for r in range(WORLD)]).sum(
            0
        )
        assert_within_ulp(
            summed,
            expect.to(torch.bfloat16),
            element_ulp=STREAM_ELEMENT_ULP,
            rms_ulp=STREAM_RMS_ULP,
        )


def check_cuda_graph_replay() -> None:
    """Captured once, replayed on new partials and streams written into the captured inputs."""
    cells = {c.spec["rows"]: c for c in _cells()}
    for rows in (4, 64):
        if rows not in cells:
            continue
        cell = cells[rows]
        inputs = _boundary_inputs(rows, 0)
        partial = _partial(RANK, rows, 0)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            entry(partial, WORKSPACE, RANK, **inputs, **_scalars(cell))
        torch.cuda.current_stream().wait_stream(side)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = entry(partial, WORKSPACE, RANK, **inputs, **_scalars(cell))
        for seed in (5, 6):
            fresh = _boundary_inputs(rows, seed)
            for name, tensor in fresh.items():
                inputs[name].copy_(tensor)
            partial.copy_(_partial(RANK, rows, seed))
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            ref = entry.reference(
                [_partial(r, rows, seed) for r in range(WORLD)],
                WORKSPACE,
                RANK,
                **inputs,
                **_scalars(cell),
            )
            _compare(out, ref, f"graph rows {rows} seed {seed}")


def check_the_gate_discriminates_a_wrong_reduction() -> None:
    """A reference that drops one rank's partial must fail the band."""
    cell = entry.CELLS[1]
    rows, seed = cell.spec["rows"], 9
    inputs = _boundary_inputs(rows, seed)
    out = entry(_partial(RANK, rows, seed), WORKSPACE, RANK, **inputs, **_scalars(cell))
    wrong = entry.reference(
        [_partial(r, rows, seed) for r in range(WORLD - 1)],
        WORKSPACE,
        RANK,
        **inputs,
        **_scalars(cell),
    )
    try:
        _compare(out, wrong, "wrong reduction")
    except AssertionError:
        return
    if REPORT != "2":
        raise AssertionError("the band accepted a reduction that dropped a rank")


def _partial_with_zero_words(rank: int, rows: int, seed: int) -> torch.Tensor:
    """``_partial`` with BF16 zero pairs in its first 192 columns: ``(+0.0, -0.0)`` pairs, whose 32-bit
    word is the Lamport protocol's empty-slot sentinel ``0x80000000``, then ``(+0.0, +0.0)`` and
    ``(-0.0, -0.0)`` pairs."""
    partial = _partial(rank, rows, seed)
    partial[:, 0:64:2] = 0.0
    partial[:, 1:64:2] = -0.0
    partial[:, 64:128] = 0.0
    partial[:, 128:192] = -0.0
    return partial


def check_zero_words_do_not_stall_the_exchange() -> None:
    """A partial whose 32-bit word equals the empty-slot sentinel is sent as +0.0, so the receivers'
    polling does not wait on it: the call completes and matches the reference."""
    for cell in _cells():
        rows, seed = cell.spec["rows"], 40
        inputs = _boundary_inputs(rows, seed)
        partial = _partial_with_zero_words(RANK, rows, seed)
        assert (
            partial[:, :64].view(torch.int32)
            == torch.tensor(-(2**31), dtype=torch.int32, device="cuda")
        ).all()
        out = entry(partial, WORKSPACE, RANK, **inputs, **_scalars(cell))
        ref = entry.reference(
            [_partial_with_zero_words(r, rows, seed) for r in range(WORLD)],
            WORKSPACE,
            RANK,
            **inputs,
            **_scalars(cell),
        )
        _compare(out, ref, f"zero words rows {rows}")


def check_tuned_fused_hc_tactic_is_shared() -> None:
    """A cold tuning pass of the decode boundary's ``mhc_fused_hc`` (the unfused path of steps above the op's
    rows) lands every TP rank on one tactic, so the ranks' replicated streams (and the router logits computed from
    them) stay bitwise equal."""
    from tensorrt_llm._torch.autotuner import AutoTuner, autotune
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.mhc.mhc_fused_hc import (  # noqa: E501
        fused_hc_scratch,
        fused_hc_tactic,
        mhc_fused_hc,
    )

    for name in ("FORCE_DETERMINISTIC", "FORCE_MHC_KERNEL_DETERMINISTIC"):
        os.environ.pop(name, None)
    rows, seed = 4, 50
    inputs = _boundary_inputs(rows, seed)
    x = library_allreduce(_partial(RANK, rows, seed))
    args = (
        x,
        inputs["residual"],
        inputs["post"].unsqueeze(-1),
        inputs["comb"],
        inputs["fn"],
        inputs["scale"],
        inputs["base"],
        inputs["norm_weight"],
        entry.CELLS[0].spec["sinkhorn_iters"],
        NORM_EPS,
        HC_EPS,
        SINKHORN_EPS,
        POST_MULT,
        LAYER_INPUT_EPS,
    )
    tuner = AutoTuner.get()
    tuner.clear_cache()
    tuner.setup_distributed_state(MAPPING, _TunerExchange())
    try:
        with autotune():
            tactic = fused_hc_tactic(*args)
        tactics = _HostExchange().tp_allgather(tuple(tactic))
        assert all(t == tactics[0] for t in tactics), (
            f"the ranks tuned different tactics: {tactics}"
        )
        out = mhc_fused_hc(*args, tactic, *fused_hc_scratch(rows, tactic, x.device))
        digests = _HostExchange().tp_allgather(_digest(out))
        assert len(set(digests)) == 1, f"the ranks' boundary outputs differ: {digests}"
    finally:
        tuner.clear_cache()
        tuner.setup_distributed_state(MAPPING, None)


def _decode_tactic(rows: int) -> tuple:
    """The ``mhc_fused_hc`` tactic a GB300 decode step's autotuner picks at this row count: the half-fused FMA
    kernel below 32 rows, the half-fused TF32 kernel from 32 rows."""
    if rows < 32:
        return ("fused_half_fma", 3, 4 if rows <= 4 else 2, 512, 1)
    return ("fused_half_mma", 0, 64, 512, 1)


def check_matches_the_unfused_boundary() -> None:
    """Against the path it replaces: the library one-shot all-reduce of the partials, then ``mhc_fused_hc`` at the
    tactic a decode step tunes (`_compare_unfused`); and the decode target's wiring of the op on a real ``Mhc``
    site against that site's ``fused_hc`` (`_compare`)."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.layers.mhc import (  # noqa: E501
        Mhc,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.modeling import (  # noqa: E501
        DecodeTarget,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.mhc.mhc_fused_hc import (  # noqa: E501
        fused_hc_mma_enabled,
        fused_hc_scratch,
        mhc_fused_hc,
    )

    for cell in _cells():
        rows, seed = cell.spec["rows"], 20
        inputs = _boundary_inputs(rows, seed)
        partial = _partial(RANK, rows, seed)
        out = entry(partial, WORKSPACE, RANK, **inputs, **_scalars(cell))
        tactic = _decode_tactic(rows)
        if tactic[0] == "fused_half_mma" and not fused_hc_mma_enabled():
            continue
        x = library_allreduce(partial)
        unfused = mhc_fused_hc(
            x,
            inputs["residual"],
            inputs["post"],
            inputs["comb"],
            inputs["fn"],
            inputs["scale"],
            inputs["base"],
            inputs["norm_weight"],
            cell.spec["sinkhorn_iters"],
            NORM_EPS,
            HC_EPS,
            SINKHORN_EPS,
            POST_MULT,
            LAYER_INPUT_EPS,
            tactic,
            *fused_hc_scratch(rows, tactic, x.device),
        )
        _compare_unfused(out, unfused, f"rows {rows} {tactic[0]}")

        dims = SimpleNamespace(
            hc_mult=MULT,
            hc_sinkhorn_iters=cell.spec["sinkhorn_iters"],
            rms_eps=NORM_EPS,
            hc_eps=HC_EPS,
        )
        hc = Mhc(SimpleNamespace(fn=inputs["fn"], scale=inputs["scale"], base=inputs["base"]), dims)
        target = SimpleNamespace(
            comm=SimpleNamespace(workspace=WORKSPACE, tp_rank=RANK),
            core=SimpleNamespace(dims=SimpleNamespace(rms_eps=LAYER_INPUT_EPS)),
        )
        streams = (inputs["residual"], inputs["post"], inputs["comb"])
        fused = DecodeTarget._fused_boundary(
            target, partial, *streams, hc, inputs["norm_weight"], False, False
        )
        site = hc.fused_hc(
            library_allreduce(partial), *streams, inputs["norm_weight"], LAYER_INPUT_EPS
        )
        _compare(fused, tuple(t.view_as(f) for t, f in zip(site, fused)), f"wiring rows {rows}")


def check_max_rows_is_the_devices() -> None:
    """Every rank's device holds the same rows; a call past them is refused before it launches."""
    held = _HostExchange().tp_allgather(HELD)
    assert len(set(held)) == 1, f"the ranks' devices hold different rows: {held}"
    if RANK == 0:
        print(
            f"[rank 0] the device holds {HELD} of {entry.CELLS[-1].spec['rows']} rows", flush=True
        )
    if HELD < entry.CELLS[-1].spec["rows"]:
        rows = HELD + 1
        inputs = _boundary_inputs(rows, 0)
        try:
            entry(_partial(RANK, rows, 0), WORKSPACE, RANK, **inputs, **_scalars(entry.CELLS[0]))
        except RuntimeError as error:
            assert "cannot hold every cluster" in str(error), error
            return
        raise AssertionError(f"a call of {rows} rows launched past the device's {HELD}")


def check_slotted_partial_is_its_sum() -> None:
    """A partial given as the decode MoE engine's FP32 slots gives the same bits on every output as the BF16 partial
    those slots sum to (``sum_slots``: slot 8, then slots 0 to 7, rounded once), in every cell and in a CUDA graph;
    the reference sums them the same way. Slot values span several binades and include exact zeros, so the order
    of the FP32 adds and the single rounding are what the bits test."""
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.comm.mhc_ar_boundary import (  # noqa: E501
        SLOTS,
        sum_slots,
    )

    def slots(rank: int, rows: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cuda").manual_seed(seed * 977 + rank + 1)
        mag = torch.exp2(
            torch.randint(-6, 3, (rows, SLOTS, 1), generator=gen, device="cuda").float()
        )
        out = torch.randn(rows, SLOTS, HIDDEN, generator=gen, device="cuda") * mag * 0.1
        out[:, 3, ::7] = 0.0
        return out.contiguous()

    for cell in _cells():
        rows = cell.spec["rows"]
        inputs = _boundary_inputs(rows, 90)
        scalars = _scalars(cell)
        mine = slots(RANK, rows, 90)
        out = entry(mine, WORKSPACE, RANK, **inputs, **scalars)
        flat = entry(sum_slots(mine), WORKSPACE, RANK, **inputs, **scalars)
        for name, u, v in zip(OUTPUTS, out, flat):
            assert torch.equal(u, v), f"{name} at {rows} rows: the slotted partial is not its sum"
        ref = entry.reference(
            [slots(r, rows, 90) for r in range(WORLD)], WORKSPACE, RANK, **inputs, **scalars
        )
        _compare(out, ref, f"rows {rows} slotted")
    cell = {c.spec["rows"]: c for c in _cells()}[max(c.spec["rows"] for c in _cells())]
    rows = cell.spec["rows"]
    inputs = _boundary_inputs(rows, 91)
    mine = slots(RANK, rows, 91)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = entry(mine, WORKSPACE, RANK, **inputs, **_scalars(cell))
    torch.cuda.current_stream().wait_stream(side)
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = entry(mine, WORKSPACE, RANK, **inputs, **_scalars(cell))
    dist.barrier()
    graph.replay()
    torch.cuda.synchronize()
    for name, u, v in zip(OUTPUTS, captured, eager):
        assert torch.equal(u, v), f"{name}: the slotted partial's replay differs from eager"


def check_is_valid_rejects_what_the_kernel_cannot_take() -> None:
    cell = entry.CELLS[0]
    rows = entry.CELLS[-1].spec["rows"] + 1
    inputs = _boundary_inputs(rows, 0)
    try:
        entry.is_valid(_partial(RANK, rows, 0), WORKSPACE, RANK, **inputs, **_scalars(cell))
    except AssertionError:
        return
    raise AssertionError(f"is_valid accepted {rows} rows")


CHECKS = (
    check_certified_cells,
    check_fp32_weights,
    check_logits_in_and_out,
    check_deferred_sinkhorn_is_bit_exact,
    check_interleaves_with_the_library_allreduce,
    check_cuda_graph_replay,
    check_the_gate_discriminates_a_wrong_reduction,
    check_zero_words_do_not_stall_the_exchange,
    check_tuned_fused_hc_tactic_is_shared,
    check_matches_the_unfused_boundary,
    check_max_rows_is_the_devices,
    check_slotted_partial_is_its_sum,
    check_is_valid_rejects_what_the_kernel_cannot_take,
)


def _run_one_rank() -> int:
    """Body of one spawned rank: run every check; a failing rank exits nonzero and the launcher kills its
    siblings."""
    global \
        RANK, \
        WORLD, \
        HOST_GROUP, \
        MAPPING, \
        WORKSPACE, \
        HELD, \
        entry, \
        library_allreduce, \
        assert_within_ulp
    global mhc_inputs
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cuda:nccl,cpu:gloo", init_method="env://", device_id=torch.device("cuda", rank)
    )
    RANK, WORLD = rank, world
    HOST_GROUP = dist.new_group(backend="gloo")

    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm._torch.modeling_v2.catalog.comm import allreduce as ar_entry
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.comm import (  # noqa: E501
        mhc_ar_boundary as boundary_module,
    )
    from tensorrt_llm._utils import torch_pybind11_abi
    from tensorrt_llm.bindings.internal.process_group import init_pg
    from tensorrt_llm.functional import AllReduceFusionOp, AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    assert world == boundary_module.WORLD, (
        f"the op is compiled for {boundary_module.WORLD} ranks, got {world}"
    )
    local_group = dist.new_group(ranks=list(range(world)), backend="cuda:nccl,cpu:gloo")
    init_pg(dist.group.WORLD, local_group, torch_pybind11_abi())
    communicator.Distributed.get = staticmethod(lambda mapping: _HostExchange())
    mapping = Mapping(world_size=world, rank=rank, gpus_per_node=world, tp_size=world)
    MAPPING = mapping

    entry = boundary_module.mhc_ar_boundary
    HELD = boundary_module.max_rows(torch.device("cuda", rank))
    group_args = ar_entry.allreduce_group_args(mapping, strategy=int(AllReduceStrategy.ONESHOT))
    WORKSPACE = group_args["workspace"]

    def library_allreduce(x):
        return ar_entry.allreduce(
            x,
            residual=None,
            norm_weight=None,
            scale=None,
            bias=None,
            op=int(AllReduceFusionOp.NONE),
            eps=1e-6,
            trigger_completion_at_end=False,
            **group_args,
        )

    # Spawned worker, not a pytest module: reach the modeling_v2 test helpers and the target's mHC inputs directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mhc"))
    import _glm53_mhc_inputs
    from _validating import assert_within_ulp as _assert_within_ulp

    assert_within_ulp = _assert_within_ulp
    mhc_inputs = _glm53_mhc_inputs

    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            # A rank that leaves a collective early wedges its siblings; exit hard so the launcher kills them.
            os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker per visible device, rendezvous over env://, all killed on the first nonzero exit or at the
    deadline."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the 4 devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    # The launcher hosts the rendezvous store, so the port stays bound until
    # the ranks are reaped. TORCHELASTIC_USE_AGENT_STORE makes every rank,
    # rank 0 included, join it as a client (the switch torchrun sets).
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
        TORCHELASTIC_USE_AGENT_STORE="True",
    )
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    print(f"[launcher] spawning {world_size} ranks, rendezvous on :{port}", flush=True)
    children = [
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
            env=dict(env, RANK=str(r)),
            start_new_session=True,
        )
        for r in range(world_size)
    ]

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    deadline = time.monotonic() + DEADLINE_S
    live = set(range(world_size))
    failure = None
    while live and failure is None:
        if time.monotonic() > deadline:
            failure = f"did not finish in {DEADLINE_S}s (wedged)"
            break
        for r in sorted(live):
            code = children[r].poll()
            if code is None:
                continue
            live.discard(r)
            if code != 0:
                failure = f"rank {r} exited {code}"
                break
        time.sleep(0.5)
    if failure is not None:
        _kill_all()
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")
