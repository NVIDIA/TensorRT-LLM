# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone layer/logit parity and single-node sanity helper for Mistral 5 Flash.

Usable both on CPU (to compare saved TensorRT-LLM vs reference logit dumps and validate
``sparse_topk_exceeded`` budgets) and on a Blackwell GPU node (to run a fast smoke +
long-context passkey check and optionally export top-k logprobs for reference comparison).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .._env import scoped_env_overrides
from .._extra_checks import sparse_topk_exceeded

DEFAULT_INDEX_TOPK = 2048
_PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
)


@dataclass(frozen=True)
class LogitComparisonReport:
    """Summary metrics comparing candidate logits against a reference tensor."""

    num_positions: int
    vocab_size: int
    top1_agreement: float
    top5_overlap: float
    cosine_similarity: float
    max_abs_diff: float
    mean_abs_diff: float
    kl_div_ref_to_cand: float


@dataclass(frozen=True)
class _LengthEntry:
    prompt: int
    total: int


class _LengthsResultAdapter:
    """Adapter exposing recorded request lengths to ``_extra_checks.sparse_topk_exceeded``."""

    def __init__(self, lengths: Sequence[_LengthEntry], index_topk: int) -> None:
        self.options = {"sparse_attention_config": {"index_topk": index_topk}}
        self._lengths = list(lengths)

    def model_config(self) -> dict[str, Any]:
        return {"index_topk": self.options["sparse_attention_config"]["index_topk"]}

    def lengths(self) -> list[_LengthEntry]:
        return list(self._lengths)


def compare_logits(
    candidate_logits: torch.Tensor,
    reference_logits: torch.Tensor,
) -> LogitComparisonReport:
    """Compare ``[N, V]`` (or ``[B, S, V]``) candidate logits against reference logits.

    Computes top-1 agreement, mean top-5 token overlap, cosine similarity, max/mean absolute
    difference, and mean KL divergence ``KL(softmax(ref) || softmax(cand))`` in FP32.
    """
    if candidate_logits.shape != reference_logits.shape:
        raise ValueError(
            f"Logit shapes do not match: candidate {tuple(candidate_logits.shape)} vs "
            f"reference {tuple(reference_logits.shape)}"
        )
    if candidate_logits.ndim < 2:
        raise ValueError(
            f"Expected at least 2D logits [..., V], got {tuple(candidate_logits.shape)}"
        )

    vocab_size = candidate_logits.shape[-1]
    cand = candidate_logits.detach().float().reshape(-1, vocab_size)
    ref = reference_logits.detach().float().reshape(-1, vocab_size)
    num_positions = cand.shape[0]
    if num_positions == 0:
        raise ValueError("Cannot compare empty logit tensors")

    top1_agree = (cand.argmax(dim=-1) == ref.argmax(dim=-1)).float().mean().item()
    k = min(5, vocab_size)
    cand_top = cand.topk(k, dim=-1).indices
    ref_top = ref.topk(k, dim=-1).indices
    overlaps = [
        len(set(c_row.tolist()) & set(r_row.tolist())) / k
        for c_row, r_row in zip(cand_top, ref_top)
    ]
    top5_overlap = sum(overlaps) / len(overlaps)

    diff = (cand - ref).abs()
    cos = F.cosine_similarity(cand, ref, dim=-1).mean().item()
    ref_probs = F.softmax(ref, dim=-1)
    cand_log_probs = F.log_softmax(cand, dim=-1)
    ref_log_probs = F.log_softmax(ref, dim=-1)
    kl = (ref_probs * (ref_log_probs - cand_log_probs)).sum(dim=-1).mean().item()

    return LogitComparisonReport(
        num_positions=num_positions,
        vocab_size=vocab_size,
        top1_agreement=top1_agree,
        top5_overlap=top5_overlap,
        cosine_similarity=cos,
        max_abs_diff=diff.max().item(),
        mean_abs_diff=diff.mean().item(),
        kl_div_ref_to_cand=kl,
    )


def check_sparse_topk_activation(
    prompt_lengths: Sequence[int],
    generated_lengths: Sequence[int],
    *,
    index_topk: int = DEFAULT_INDEX_TOPK,
) -> str:
    """Assert via ``_extra_checks.sparse_topk_exceeded`` that at least one request > ``index_topk``."""
    if len(prompt_lengths) != len(generated_lengths):
        raise ValueError("prompt_lengths and generated_lengths must have equal length")
    entries = [
        _LengthEntry(prompt=int(p), total=int(p) + int(g))
        for p, g in zip(prompt_lengths, generated_lengths)
    ]
    return sparse_topk_exceeded(_LengthsResultAdapter(entries, index_topk=index_topk))


def run_quick_sanity_check(
    checkpoint_dir: str,
    *,
    tp_size: int = 4,
    ep_size: int = 4,
    enable_attention_dp: bool = False,
    long_context_tokens: int = 4096,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Boot Mistral 5 Flash on a single node and run text smoke + >2048 passkey retrieval."""
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig

    prompts = [
        "Answer with the city name only. The capital of France is",
        "Compute 19 * 23 and give only the number:",
    ]
    passkey = "64829"
    with (
        scoped_env_overrides({}) as rank_env,
        LLM(
            checkpoint_dir,
            checkpoint_format="mistral",
            modeling_v2="require",
            tensor_parallel_size=tp_size,
            moe_expert_parallel_size=ep_size,
            enable_attention_dp=enable_attention_dp,
            max_batch_size=4,
            max_num_tokens=max(8192, long_context_tokens + 512),
            max_seq_len=max(8192, long_context_tokens + 512),
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.85),
            env_overrides=rank_env,
        ) as llm,
    ):
        smoke_outputs = llm.generate(
            prompts, SamplingParams(temperature=0.0, top_k=1, max_tokens=24, logprobs=5)
        )
        unit = max(1.0, len(llm.tokenizer.encode(_PASSKEY_FILLER * 10)) / 10.0)
        reps = max(int(long_context_tokens / unit), int((DEFAULT_INDEX_TOPK + 512) / unit))
        before = reps // 3
        long_prompt = (
            "There is an important piece of information hidden inside a lot of "
            "irrelevant text. Find it and memorize it. I will quiz you about it.\n\n"
            + _PASSKEY_FILLER * before
            + f"\nThe pass key is {passkey}. Remember it. {passkey} is the pass key.\n"
            + _PASSKEY_FILLER * (reps - before)
            + "\nWhat is the pass key? Reply with ONLY the 5-digit pass key number. The pass key is"
        )
        long_out = llm.generate(
            [long_prompt], SamplingParams(temperature=0.0, top_k=1, max_tokens=64)
        )[0]

    prompt_lens = [len(o.prompt_token_ids) for o in smoke_outputs] + [
        len(long_out.prompt_token_ids)
    ]
    gen_lens = [len(o.outputs[0].token_ids) for o in smoke_outputs] + [
        len(long_out.outputs[0].token_ids)
    ]
    sparse_evidence = check_sparse_topk_activation(
        prompt_lens, gen_lens, index_topk=DEFAULT_INDEX_TOPK
    )
    report = {
        "checkpoint_dir": checkpoint_dir,
        "tp_size": tp_size,
        "ep_size": ep_size,
        "enable_attention_dp": enable_attention_dp,
        "smoke_texts": [o.outputs[0].text for o in smoke_outputs],
        "passkey_prompt_tokens": len(long_out.prompt_token_ids),
        "passkey_text": long_out.outputs[0].text,
        "passkey_hit": passkey in long_out.outputs[0].text,
        "sparse_topk_evidence": sparse_evidence,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Mistral 5 Flash sanity and logit parity helper")
    parser.add_argument("--checkpoint", type=str, help="Path to Mistral 5 Flash checkpoint")
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--ep-size", type=int, default=4)
    parser.add_argument("--attention-dp", action="store_true")
    parser.add_argument("--long-context-tokens", type=int, default=4096)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument(
        "--cand-logits", type=Path, default=None, help="Path to candidate .pt logits"
    )
    parser.add_argument(
        "--ref-logits", type=Path, default=None, help="Path to reference .pt logits"
    )
    args = parser.parse_args()

    if args.cand_logits is not None and args.ref_logits is not None:
        cand = torch.load(args.cand_logits, map_location="cpu", weights_only=True)
        ref = torch.load(args.ref_logits, map_location="cpu", weights_only=True)
        print(json.dumps(asdict(compare_logits(cand, ref)), indent=2))
        return
    if not args.checkpoint:
        parser.error("Provide --checkpoint for engine sanity check or --cand-logits/--ref-logits")
    result = run_quick_sanity_check(
        args.checkpoint,
        tp_size=args.tp_size,
        ep_size=args.ep_size,
        enable_attention_dp=args.attention_dp,
        long_context_tokens=args.long_context_tokens,
        output_json=args.output_json,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _main()
