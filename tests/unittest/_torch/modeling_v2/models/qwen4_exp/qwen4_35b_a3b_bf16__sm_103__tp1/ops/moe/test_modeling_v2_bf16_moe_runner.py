# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen4_35b_a3b_bf16 target's bf16_moe_runner entry.

Every cell runs the entry against its own `reference`, once at the runner's default tactic (an empty
AutoTuner cache) and once at the tactic the AutoTuner serves after a warmup tuned as the engine's at
`max_num_tokens` 32768 (`tune_max_num_tokens` 32768). Un-finalized cells compare each slot's FC2 row
(`rows[topk_rows[t, k]]`) with the reference expert output of that slot, so the expert each slot
picked is checked as well as its value, and hold the routing weights to the reference's; a finalized
cell compares the combined rows and holds the un-finalized triple, finalized as fp32 FMAs in slot
order, bitwise to it (the form the next hyper-connection site folds). Beyond the cells: the weight
layout round-trips the checkpoint and its wrong variants miss the band by two orders, every tactic
the AutoTuner may pick passes the same band, and a CUDA-graph replay of the decode call answers new
inputs.
"""

import functools
import zlib

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import Bf16MoERunner as _TunableRunner
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.moe.bf16_moe_runner import (  # noqa: E501
    ACT_SWIGLU,
    ROUTING_RENORMALIZE,
    _block_major_k,
    down_from_gemm2_weights,
    gate_up_from_gemm1_weights,
    gemm1_weights_from_checkpoint,
    gemm2_weights_from_checkpoint,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.moe.bf16_moe_runner import (  # noqa: E501
    bf16_moe_runner as op,
)
from tensorrt_llm.quantization.utils.fp4_utils import get_shuffle_matrix_a_row_indices

__extra_import_path__ = ["../../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "bf16_moe_runner requires a CUDA device"

DEV = "cuda"
E, H, INTER, K = 256, 2048, 512, 8
_BF16_ULP = ULP[torch.bfloat16]
#: The release deployment's `max_num_tokens` (chunked prefill off): the AutoTuner bound the built-in
#: BF16 MoE passes there (`TrtllmTrtllmGenBf16Impl.run_moe`, `model_config.max_num_tokens`).
RELEASE_MAX_NUM_TOKENS = 32768
#: The op's last power-of-two tuning bucket (`Bf16MoERunner.get_dynamic_tensor_specs`).
LAST_POW2_BUCKET = 8192


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """The kernel against the fp32 reference, in bf16 ulp of each row's scale.

    The kernel rounds three times where the reference rounds none: the SwiGLU output it stores
    for FC2 (bf16), each FC2 row (bf16), and the combined output (bf16); the rest is fp32
    accumulation order. Measured worst over every cell: 1.98 ulp element-wise (32768 rows), 0.74 ulp
    relative RMS (1.79 / 0.74 over every tactic). The band is 4 / 1.5; a wrong weight layout or routing
    misses it by two orders (`test_wrong_layouts_miss_the_band`).
    """
    assert_within_ulp(out.float(), ref.float(), element_ulp=4.0, rms_ulp=1.5, ulp=_BF16_ULP)


def _finalize(
    rows: torch.Tensor, topk_weights: torch.Tensor, topk_rows: torch.Tensor
) -> torch.Tensor:
    """The runner's finalize, emulated: per token `sum_k w[t, k] * rows[topk_rows[t, k]]` as fp32
    FMAs in slot order from zero, each formed exactly in float64 and rounded to fp32, then rounded
    once to bf16."""
    acc = torch.zeros(topk_rows.shape[0], rows.shape[1], dtype=torch.float32, device=rows.device)
    for k in range(topk_rows.shape[1]):
        r = rows[topk_rows[:, k].long()].double()
        acc = (r * topk_weights[:, k].double().unsqueeze(-1) + acc.double()).float()
    return acc.to(rows.dtype)


@functools.cache
def _weights():
    """One layer's experts in the checkpoint layout (`gate_up_proj` `[E, 2I, H]` gate first,
    `down_proj` `[E, H, I]`), scaled so every activation is O(1), and in the kernel layout."""
    g = torch.Generator(device=DEV).manual_seed(20261203)
    gate_up = (torch.randn(E, 2 * INTER, H, generator=g, device=DEV) * H**-0.5).to(torch.bfloat16)
    down = (torch.randn(E, H, INTER, generator=g, device=DEV) * INTER**-0.5).to(torch.bfloat16)
    return (
        gate_up,
        down,
        gemm1_weights_from_checkpoint(gate_up),
        gemm2_weights_from_checkpoint(down),
    )


def _inputs(spec: dict, seed: int):
    """Router logits (randn, or `coarse_ties`: three levels, so ties decide most picks) and the
    hidden rows."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    tokens = spec["tokens"]
    if spec["logits"] == "coarse_ties":
        logits = torch.randint(0, 3, (tokens, spec["num_experts"]), generator=g, device=DEV) * 0.5
    else:
        logits = torch.randn(tokens, spec["num_experts"], generator=g, device=DEV)
    x = torch.randn(tokens, spec["hidden"], generator=g, device=DEV)
    return logits.to(spec["logits_dtype"]), x.to(torch.bfloat16)


def _check_unfinalized(out, ref, tokens: int) -> None:
    rows, topk_weights, topk_rows = out
    expert_out, ref_weights, _ = ref
    assert rows.dtype == torch.bfloat16 and rows.shape[1] == H
    assert topk_weights.shape == (tokens, K) and topk_weights.dtype == torch.bfloat16
    assert topk_rows.shape == (tokens, K) and topk_rows.dtype == torch.int32
    flat = topk_rows.flatten()
    assert int(flat.min()) >= 0 and int(flat.max()) < rows.shape[0], "row index out of range"
    assert flat.unique().numel() == flat.numel(), "two slots share an FC2 row"
    # The runner's softmax is fp32 expf over the k, rounded to bf16 once: measured bitwise equal
    # to the reference's at every cell.
    assert torch.equal(topk_weights, ref_weights), "routing weights differ from the reference"
    _compare(rows[topk_rows.long()], expert_out)


def _check(cell, tune_max_num_tokens: int) -> None:
    s = cell.spec
    _, _, w1, w2 = _weights()
    logits, x = _inputs(s, zlib.crc32(cell.why.encode()) % 2**31)
    args = (logits, x, w1, w2, s["num_experts"], s["top_k"], s["intermediate"])
    out = op(*args, s["do_finalize"], tune_max_num_tokens)
    ref = op.reference(*args, s["do_finalize"], tune_max_num_tokens)
    if not s["do_finalize"]:
        _check_unfinalized(out, ref, s["tokens"])
        return
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    _compare(out, ref)
    unfinalized = op(*args, False, tune_max_num_tokens)
    assert torch.equal(_finalize(*unfinalized), out), (
        "the un-finalized triple does not finalize to the output"
    )


def _served_tactic(rows: int, tune_max_num_tokens: int):
    """The (tile, config) the AutoTuner's cache serves the entry's call at `rows`, or None on a
    miss (the runner's default config): the lookup `torch.ops.trtllm.bf16_moe_runner` makes."""
    runner = _TunableRunner(
        E, K, None, None, INTER, 0, E, None, ROUTING_RENORMALIZE, True, ACT_SWIGLU,
        tune_max_num_tokens=tune_max_num_tokens,
    )  # fmt: skip
    none = torch.Size((0,))
    shapes = (torch.Size((rows, E)), none, torch.Size((rows, H)), *_kernel_shapes(), none, none)
    hit, _, tactic, _ = AutoTuner.get().profiling_cache.search_cache(
        "trtllm::bf16_moe_runner", [runner], shapes, runner.tuning_config
    )
    return list(tactic) if hit else None


def _kernel_shapes():
    _, _, w1, w2 = _weights()
    return w1.shape, w2.shape


def _valid_tactics(rows: int):
    """The runner's valid (tile, config) tactics at this geometry and row count."""
    return torch.classes.trtllm.Bf16MoERunner(ACT_SWIGLU).get_valid_configs(K, H, INTER, E, rows)


@pytest.fixture(scope="module")
def tuned_at_release_bound():
    """The AutoTuner's cache after one `max_num_tokens`-row call tuned as the engine's warmup
    tunes it at the release deployment (`autotune()`, `tune_max_num_tokens` 32768): every
    power-of-two bucket up to 8192 and the 32768 one. Returned as a copy; the shared cache is
    left empty so no other test runs a tuned tactic unasked."""
    tuner = AutoTuner.get()
    tuner.clear_cache()
    _, _, w1, w2 = _weights()
    spec = dict(
        tokens=RELEASE_MAX_NUM_TOKENS, num_experts=E, hidden=H, logits="randn",
        logits_dtype=torch.bfloat16,
    )  # fmt: skip
    logits, x = _inputs(spec, 5)
    with autotune():
        op(logits, x, w1, w2, E, K, INTER, True, RELEASE_MAX_NUM_TOKENS)
    torch.cuda.synchronize()
    snapshot = dict(tuner.profiling_cache.cache)
    tuner.clear_cache()
    assert snapshot, "the warmup tuned nothing"
    return snapshot


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    """Each cell at the runner's default tactic: nothing tuned (a call outside the engine's
    warmup-tuned buckets, or an engine that skips the warmup)."""
    AutoTuner.get().clear_cache()
    certifying(op)
    _check(cell, RELEASE_MAX_NUM_TOKENS)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells_tuned(cell, certifying, tuned_at_release_bound) -> None:  # noqa: F811
    """Each cell at the tactic the AutoTuner serves after the release deployment's warmup: a cache
    hit at every row count, one of the runner's valid tactics there (each driven by
    `test_every_valid_tactic`), and past 8192 rows the one tuned at 32768 rows."""
    tuner = AutoTuner.get()
    tuner.profiling_cache.merge_cache_data(tuned_at_release_bound)
    try:
        rows = cell.spec["tokens"]
        tactic = _served_tactic(rows, RELEASE_MAX_NUM_TOKENS)
        assert tactic is not None, f"no tuned tactic serves {rows} rows"
        valid = [list(t) for t in _valid_tactics(rows)]
        assert tactic in valid, f"tuned tactic {tactic} is not valid at {rows} rows"
        if rows > LAST_POW2_BUCKET:
            assert tactic == _served_tactic(RELEASE_MAX_NUM_TOKENS, RELEASE_MAX_NUM_TOKENS), (
                f"{rows} rows do not take the tactic tuned at {RELEASE_MAX_NUM_TOKENS} rows"
            )
        certifying(op)
        _check(cell, RELEASE_MAX_NUM_TOKENS)
    finally:
        tuner.clear_cache()


def test_layout_round_trips_the_checkpoint() -> None:
    gate_up, down, w1, w2 = _weights()
    assert w1.shape == (E, H // 64, 2 * INTER, 64) and w1.is_contiguous()
    assert w2.shape == (E, INTER // 64, H, 64) and w2.is_contiguous()
    assert torch.equal(gate_up_from_gemm1_weights(w1), gate_up)
    assert torch.equal(down_from_gemm2_weights(w2), down)
    # A loader may convert a layer's experts in slices: each expert's layout is its own.
    assert torch.equal(gemm1_weights_from_checkpoint(gate_up[5:9]), w1[5:9])
    assert torch.equal(gemm2_weights_from_checkpoint(down[5:9]), w2[5:9])


def test_wrong_layouts_miss_the_band() -> None:
    """Negative controls for `_compare`'s band, at 64 finalized rows. Measured relative RMS in bf16
    ulp: gate and up swapped 197, no gated row interleave 363, FC2 rows unshuffled 350, the k
    weights not renormalized (softmax over all experts) 1030, against 0.74 for the right layout."""
    gate_up, down, w1, w2 = _weights()
    logits, x = _inputs(
        dict(tokens=64, num_experts=E, hidden=H, logits="randn", logits_dtype=torch.bfloat16), 7
    )
    ref = op.reference(logits, x, w1, w2, E, K, INTER, True)
    gate, up = gate_up.chunk(2, dim=1)
    swapped = gemm1_weights_from_checkpoint(torch.cat((up, gate), dim=1))
    shuffle = get_shuffle_matrix_a_row_indices(torch.empty(2 * INTER, 1), epilogue_tile_m=128)
    not_interleaved = _block_major_k(torch.cat((up, gate), dim=1)[:, shuffle.to(DEV)])
    for name, a, b in (
        ("gate/up swapped", swapped, w2),
        ("no gated interleave", not_interleaved, w2),
        ("FC2 unshuffled", w1, _block_major_k(down)),
    ):
        out = op(logits, x, a, b, E, K, INTER, True)
        rel_rms = ((out.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert rel_rms > 50 * 1.5 * _BF16_ULP, (
            f"{name}: relative RMS {rel_rms:.3e} is inside the band"
        )
    expert_out, _, ids = op.reference(logits, x, w1, w2, E, K, INTER, False)
    unnormalized = torch.gather(torch.softmax(logits.float(), -1), 1, ids.long())
    wrong = (expert_out * unnormalized.unsqueeze(-1)).sum(1)
    out = op(logits, x, w1, w2, E, K, INTER, True)
    rel_rms = ((out.float() - wrong).pow(2).mean().sqrt() / wrong.pow(2).mean().sqrt()).item()
    assert rel_rms > 50 * 1.5 * _BF16_ULP, "un-renormalized weights are inside the band"


@pytest.mark.parametrize(
    "tokens, do_finalize",
    [
        (1, False),
        (4, False),
        (16, False),
        (64, False),
        (256, False),
        (37, True),
        (8192, True),
        (16384, True),
        (32768, True),
    ],
)
def test_every_valid_tactic(tokens: int, do_finalize: bool) -> None:
    """The AutoTuner picks one of the runner's valid (tile, config) tactics per row bucket at
    warmup, so the served tactic is not the default one a cell runs: every valid tactic of the
    runner the entry dispatches to passes the cell band (352 at 1..256 rows on tiles 8 / 16 / 32,
    the same 8 at 8192, 16384 and 32768 rows on tiles 64 / 128). Past 8192 rows a call takes the
    tactic tuned at 8192 rows, or at `tune_max_num_tokens` rows when that is larger, so each of
    the 8 runs at those row counts too."""
    _, _, w1, w2 = _weights()
    spec = dict(tokens=tokens, num_experts=E, hidden=H, logits="randn", logits_dtype=torch.bfloat16)
    logits, x = _inputs(spec, 1000 + tokens)
    ref = op.reference(logits, x, w1, w2, E, K, INTER, do_finalize)
    runner = torch.classes.trtllm.Bf16MoERunner(ACT_SWIGLU)
    tactics = runner.get_valid_configs(K, H, INTER, E, tokens)
    assert tactics, "no valid tactic at this geometry"
    if tokens >= LAST_POW2_BUCKET:
        assert sorted(map(list, tactics)) == sorted(map(list, _valid_tactics(LAST_POW2_BUCKET))), (
            "the tactics valid here differ from the 8192-row bucket's"
        )
    for tactic in tactics:
        out = runner.run_moe(
            logits, None, x, w1, w2, E, K, None, None, INTER, 0, E, None,
            ROUTING_RENORMALIZE, do_finalize, list(tactic), None, None, None,
        )  # fmt: skip
        try:
            if do_finalize:
                _compare(out[0], ref)
            else:
                _check_unfinalized(out, ref, tokens)
        except AssertionError as err:
            raise AssertionError(f"tactic {list(tactic)}: {err}") from err


def test_cuda_graph_replay() -> None:
    """The decode forward runs the un-finalized call inside a captured CUDA graph: captured once,
    the graph answers new logits and rows copied into its inputs."""
    _, _, w1, w2 = _weights()
    spec = dict(tokens=64, num_experts=E, hidden=H, logits="randn", logits_dtype=torch.bfloat16)
    logits, x = _inputs(spec, 1)
    op(logits, x, w1, w2, E, K, INTER, False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(logits, x, w1, w2, E, K, INTER, False)
    for seed in (2, 3):
        new_logits, new_x = _inputs(spec, seed)
        logits.copy_(new_logits)
        x.copy_(new_x)
        graph.replay()
        torch.cuda.synchronize()
        _check_unfinalized(out, op.reference(logits, x, w1, w2, E, K, INTER, False), 64)


def test_checkpoint_layout_weights_are_refused() -> None:
    """The likely caller mistake, the checkpoint's `[E, 2I, H]` stack passed as is, is refused by
    the op itself; no `is_valid` restates it."""
    gate_up, _, _, w2 = _weights()
    spec = dict(tokens=4, num_experts=E, hidden=H, logits="randn", logits_dtype=torch.bfloat16)
    logits, x = _inputs(spec, 4)
    with pytest.raises(RuntimeError, match="BlockMajorK"):
        op(logits, x, gate_up, w2, E, K, INTER, True)
