# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Qwen4-35B-A3B BF16 ModelCore's `bf16_moe_runner` op.

Each cell runs the op against its own `reference`, first at the runner's default tactic (an empty
AutoTuner cache: a call the engine's warmup did not tune), then at every (tile, config) tactic a
tuned engine can serve it: the ones the runner lists for the cell's window at the row bucket the
AutoTuner tunes the cell's rows at, and those it lists at the rows themselves. The two lists
differ between buckets: the runner offers the tiles around the one the average expert load picks
(`computeSelectedTileN`), so a call of 1000 rows may take a tactic tuned at 512 rows that the
runner would not offer at 1000; the sweep runs those at 1000 rows too.
"""

import functools
import zlib

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import Bf16MoERunner as _TunableRunner
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.bf16_moe_runner import (
    ACT_SWIGLU,
    ROUTING_RENORMALIZE,
    gemm1_weights_from_checkpoint,
    gemm2_weights_from_checkpoint,
    renormalize_topk,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.bf16_moe_runner import (
    bf16_moe_runner as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"bf16_moe_runner is certified on {archs.served_names()} only",
)

DEV = "cuda"
_BF16_ULP = ULP[torch.bfloat16]


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """The kernel against the fp32 reference, in bf16 ulp of each row's scale.

    The kernel rounds three times where the reference rounds none: the SwiGLU output it stores
    for FC2 (bf16), each FC2 row (bf16), and the combined output (bf16); the rest is fp32
    accumulation order. A token with no slot in the window is zero in the reference, so there the
    band holds the kernel to zero.
    """
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert_within_ulp(out.float(), ref.float(), element_ulp=4.0, rms_ulp=1.5, ulp=_BF16_ULP)


@functools.cache
def _weights(num_experts: int, hidden: int, inter: int):
    """One layer's experts in the kernel layout, from a checkpoint-layout stack (`gate_up_proj`
    `[E, 2I, H]` gate first, `down_proj` `[E, H, I]`) scaled so every activation is O(1)."""
    g = torch.Generator(device=DEV).manual_seed(20261203)
    gate_up = torch.randn(num_experts, 2 * inter, hidden, generator=g, device=DEV) * hidden**-0.5
    down = torch.randn(num_experts, hidden, inter, generator=g, device=DEV) * inter**-0.5
    return (
        gemm1_weights_from_checkpoint(gate_up.to(torch.bfloat16)),
        gemm2_weights_from_checkpoint(down.to(torch.bfloat16)),
    )


def _call(cell) -> tuple[tuple, dict]:
    """The op's arguments for `cell`: the window's experts, and the routing as its caller passes it
    (the router logits, or top-k ids and weights with the padding rows' ids -1)."""
    s = cell.spec
    g = torch.Generator(device=DEV).manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    tokens, experts = s["tokens"], s["num_experts"]
    if s["logits"] == "coarse_ties":
        logits = torch.randint(0, 3, (tokens, experts), generator=g, device=DEV) * 0.5
    else:
        logits = torch.randn(tokens, experts, generator=g, device=DEV)
    logits = logits.to(s["logits_dtype"])
    x = torch.randn(tokens, s["hidden"], generator=g, device=DEV).to(torch.bfloat16)
    offset, count = s["window"]
    w1, w2 = _weights(experts, s["hidden"], s["intermediate"])
    w1, w2 = w1[offset : offset + count], w2[offset : offset + count]
    routing = dict(local_expert_offset=offset, local_num_experts=count)
    if s["routing"] == "logits":
        routing.update(topk_weights=None, topk_ids=None)
    else:
        ids, weights = renormalize_topk(logits, s["top_k"])
        ids = ids.to(torch.int32)
        if s["pad_rows"]:
            ids[-s["pad_rows"] :] = -1
        routing.update(topk_weights=weights, topk_ids=ids)
        logits = None
    args = (logits, x, w1, w2, experts, s["top_k"], s["intermediate"], s["tune"])
    return args, routing


def _tuned_bucket(rows: int, count: int, num_experts: int, tune: int) -> int:
    """The row count the AutoTuner tunes a call of `rows` rows at (the op's `round_rule`)."""
    (spec,) = _TunableRunner.get_dynamic_tensor_specs(num_experts // count, tune)
    return spec.map_to_tuning_buckets(rows)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell, certifying, monkeypatch) -> None:  # noqa: F811 — fixture by name
    s = cell.spec
    args, routing = _call(cell)
    certifying(op)
    ref = op.reference(*args, **routing)
    with monkeypatch.context() as mp:
        mp.setattr(AutoTuner, "_instance", AutoTuner())
        _compare(op(*args, **routing), ref)

    logits, x, w1, w2, experts, top_k, inter, _ = args
    offset, count = s["window"]
    runner = torch.classes.trtllm.Bf16MoERunner(ACT_SWIGLU)

    def valid(rows: int) -> list[list[int]]:
        return [list(t) for t in runner.get_valid_configs(top_k, s["hidden"], inter, count, rows)]

    bucket = _tuned_bucket(s["tokens"], count, experts, s["tune"])
    tactics = valid(bucket) + [t for t in valid(s["tokens"]) if t not in valid(bucket)]
    assert tactics, "no valid tactic at this window and row count"
    for tactic in tactics:
        out = runner.run_moe(
            logits, None, x, w1, w2, experts, top_k, None, None, inter, offset, count, None,
            ROUTING_RENORMALIZE, True, tactic, routing["topk_weights"], routing["topk_ids"], None,
        )[0]  # fmt: skip
        try:
            _compare(out, ref)
        except AssertionError as err:
            raise AssertionError(f"tactic {tactic}: {err}") from err
