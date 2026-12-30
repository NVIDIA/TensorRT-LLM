# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Step-5 region selection against StepFun's reference with a BF16 KV cache.

The 6101-token `gsm8k_long` prompt exceeds the 512 complete 8-token regions and the
current region kept by sparse attention. Its final 64 prompt positions all require
pruning. Compare their median KL divergence and top-1 agreement with four short
prompts that retain every region. The median limits the influence of isolated logit
outliers. Also check the matching prefix of a 32-token greedy continuation.

The 512-token prefill chunks cross the pruning boundary at position 4104. The
8192-token budget fits the whole long prompt. Each case loads one engine and
generates all five prompts together.

Run one case from `tests/unittest` on four GB300 GPUs with `STEP5_PREVIEW_CHECKPOINT`
and `STEP5_PREVIEW_ORACLE` set to the checkpoint directory and `oracle_text.safetensors`
respectively. For example, select the pytest node
`test_long_prompt_within_the_all_inclusive_floor[tep4-8192]` through the multi-rank
launcher. Tests skip when the model, reference file or four GPUs are unavailable.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from utils.llm_data import llm_models_root

pytestmark = pytest.mark.large

_MEMBERS = {
    "tp4": dict(tensor_parallel_size=4),
    "tep4": dict(tensor_parallel_size=4, moe_expert_parallel_size=4),
    "dep4": dict(tensor_parallel_size=4, moe_expert_parallel_size=4, enable_attention_dp=True),
}
_MAX_NUM_TOKENS = (8192, 512)

_FLOOR = ("gsm8k0", "gsm8k1", "gsm8k2", "gsm8k3")
_LONG = "gsm8k_long"
#: The long prompt's length and where its pruning starts: 512 regions of 8 complete
#: before position 4104.
_LONG_TOKENS = 6101
_PRUNING_FROM = 512 * 8 + 8
_CONTINUATION = 32
#: Minimum matching prefix of the long prompt's greedy continuation.
_MIN_GREEDY_PREFIX = 12
#: Top-1 disagreements the long prompt may have beyond the floor's: one position.
_TOP1_SLACK = 1 / 64
#: Oracle positions a prompt must have computed (not reused) to enter the comparison.
_MIN_POSITIONS = 16


def _checkpoint_dir() -> Path | None:
    explicit = os.environ.get("STEP5_PREVIEW_CHECKPOINT")
    if explicit:
        return Path(explicit)
    root = llm_models_root()
    return None if root is None else root / "Step-5-Preview-NVFP4"


@pytest.fixture(scope="module")
def checkpoint() -> Path:
    path = _checkpoint_dir()
    if path is None or not (path / "config.json").is_file():
        pytest.skip(
            "no Step-5-Preview-NVFP4 checkpoint: set STEP5_PREVIEW_CHECKPOINT or stage "
            "Step-5-Preview-NVFP4 under LLM_MODELS_ROOT"
        )
    if torch.cuda.device_count() < 4:
        pytest.skip("needs a 4-GPU node")
    return path


@pytest.fixture(scope="module")
def oracle() -> dict:
    path = os.environ.get("STEP5_PREVIEW_ORACLE")
    if not path or not Path(path).is_file():
        pytest.skip("set STEP5_PREVIEW_ORACLE to the oracle's oracle_text.safetensors")
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def _prompt_metrics(name: str, out, oracle: dict) -> dict:
    """KL(oracle || target) and top-1 agreement at the oracle's last-64 positions, and the
    greedy prefix that agrees."""
    tokens = oracle[f"tokens.{name}"]
    positions = oracle[f"logits_last_positions.{name}"].long()
    ref = oracle[f"logits_last.{name}"].float()
    ctx = out.context_logits.float().cpu()
    # Block reuse leaves the reused prefix out of the context logits: the floor prompts
    # share their 8 shots, so one of them may compute only its tail. Compare the oracle
    # positions that were computed.
    skipped = tokens.numel() - ctx.shape[0]
    computed = positions >= skipped
    assert int(computed.sum()) >= _MIN_POSITIONS, (name, skipped, positions.min())
    positions, ref = positions[computed], ref[computed]
    mine = ctx[positions - skipped]
    lp_ref, lp_mine = torch.log_softmax(ref, -1), torch.log_softmax(mine, -1)
    kl = (lp_ref.exp() * (lp_ref - lp_mine)).sum(-1)
    greedy = list(out.outputs[0].token_ids)
    expected = oracle[f"greedy.{name}"].tolist()
    prefix = 0
    for a, b in zip(greedy, expected):
        if a != b:
            break
        prefix += 1
    return dict(
        kl_mean=float(kl.mean()),
        kl_median=float(kl.median()),
        kl_max=float(kl.max()),
        top1=float((mine.argmax(-1) == ref.argmax(-1)).float().mean()),
        greedy_prefix=prefix,
        positions=int(positions.numel()),
        min_position=int(positions.min()),
    )


@pytest.mark.parametrize("max_num_tokens", _MAX_NUM_TOKENS)
@pytest.mark.parametrize("member", sorted(_MEMBERS))
def test_long_prompt_within_the_all_inclusive_floor(
    member: str, max_num_tokens: int, checkpoint: Path, oracle: dict
) -> None:
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

    names = (*_FLOOR, _LONG)
    assert oracle[f"tokens.{_LONG}"].numel() == _LONG_TOKENS
    llm = LLM(
        str(checkpoint),
        modeling_v2="require",
        max_seq_len=9216,
        max_batch_size=128,
        max_num_tokens=max_num_tokens,
        kv_cache_config=KvCacheConfig(
            free_gpu_memory_fraction=0.7, enable_block_reuse=True, dtype="auto"
        ),
        enable_chunked_prefill=True,
        cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=128),
        **_MEMBERS[member],
    )
    try:
        outs = llm.generate(
            [oracle[f"tokens.{n}"].tolist() for n in names],
            SamplingParams(
                max_tokens=_CONTINUATION, top_k=1, ignore_eos=True, return_context_logits=True
            ),
        )
    finally:
        llm.shutdown()
    metrics = {n: _prompt_metrics(n, o, oracle) for n, o in zip(names, outs)}
    for n, m in metrics.items():
        print(f"{member}-{max_num_tokens} {n} {m}")

    long = metrics[_LONG]
    floor = [metrics[n] for n in _FLOOR]
    assert long["min_position"] >= _PRUNING_FROM and long["positions"] == 64, long
    kl_floor = max(m["kl_median"] for m in floor)
    top1_floor = min(m["top1"] for m in floor)
    assert long["kl_median"] <= kl_floor, (
        f"gsm8k_long median KL {long['kl_median']:.3e} above the all-inclusive floor "
        f"{kl_floor:.3e} ({metrics})"
    )
    assert long["top1"] >= top1_floor - _TOP1_SLACK, (
        f"gsm8k_long top-1 agreement {long['top1']:.3f} below the floor {top1_floor:.3f} "
        f"({metrics})"
    )
    assert long["greedy_prefix"] >= _MIN_GREEDY_PREFIX, metrics
