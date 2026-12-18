# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``cute_experts``: the flat MoE chain's expert call of a prefill round on the Rubin CuTe DSL GEMMs.

The flat chain's expert step (``moe.Dep8MoE._d8_experts``) at a round of ``MIN_TOKENS_PER_RANK``
..``MAX_TOKENS_PER_RANK`` tokens per rank runs ``ops/moe/cute_experts`` (moe_sort + the image's Rubin
gather / grouped GEMM / SwiGLU / NVFP4 FC1 + grouped GEMM FC2, both on the leaf's served tensors) and
hands the finalize the same ``(gemm2_output, -, expanded_idx_to_permuted_idx)`` triple; every other
round keeps the TRTLLM-Gen runner with ``expert_tactics``' named tactic.

* **Engagement** is a pure function of the round's dispatched rows (``ep_size x
  runtime_max_tokens_per_rank``: agreed by every rank, and the bucket under a prefill CUDA graph), so
  every rank engages together and a captured bucket replays what it captured. The band starts where
  the CuTe call is measured faster than the named TRTLLM-Gen tactic (``MIN_TOKENS_PER_RANK``,
  under uniform routing).
* **Instruction K form per bucket** (``BUCKET_K_FORMS``): the FC1 / FC2 MMA instruction K that the
  named tactic issues for the round's tuning bucket, so the CuTe call adds every product in the same
  instruction grouping as the served runner (identified bit for bit on wide-range block scales, where
  the two K forms round differently). On realistic NVFP4 data no row differed between any two forms.
* **Build, agreed.** The kernels are compiled at load (``prepare``, outside any CUDA-graph capture,
  before the KV cache is sized), once per K form in the table, on every rank; a rank that cannot build
  them refuses, and the refusal is agreed over the eight ranks (``dispatch.agreed_install``). The FC1
  K = 64 form, if a bucket names it, is the image's kernel module loaded a second time with the
  SM100-family tiled MMA (``ops/moe/cute_experts._fc1_k64_runner``).
* **Decline.** Rounds below the band (decode, small prefill buckets), the BF16-expert layers (they keep
  the built-in MoE call and never reach the chain) and every layer the installer refused keep the
  TRTLLM-Gen call.
* **Engagement marker** (log only): the first call of the path on a rank writes one INFO line,
  ``dep8 cute_experts in use: layer L, R dispatched rows (T tokens per rank), bucket B, K forms (FC1, FC2),
  eager | captured into a CUDA graph`` (once per rank, whichever layer and mode come first; a warm-up or
  KV-estimation forward in the band can be that call). It reads host ints only (no device read, no sync) and
  changes no kernel, argument or output.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

#: The band, in tokens per rank (``runtime_max_tokens_per_rank``): from the measured crossover
#: (between 512 and 768 tokens per rank on uniform routing) to the per-rank ``max_num_tokens``.
MIN_TOKENS_PER_RANK = 640
MAX_TOKENS_PER_RANK = 8192

#: Whether this rank has written its ``cute_experts in use`` line (the engagement marker; log only).
_FIRST_USE_LOGGED = False

#: (FC1 K, FC2 K) per tuning bucket of the band: the MMA instruction K the named tactic
#: (``kernels.expert_tactics.table.EXPERT_TACTICS``) issues in each GEMM, identified bit for bit on
#: wide-range block scales (2^-9 .. 2^8, where the two forms round differently in ~25 % of FC2 rows and
#: ~0.8 % of FC1 rows): [128, 22], [256, 7], [256, 5] issue K = 128 in both GEMMs; [128, 11] issues
#: K = 64 in FC1 and K = 128 in FC2 (identified bit for bit). So the CuTe call adds every
#: product in the served runner's instruction grouping and is bitwise it at every bucket.
BUCKET_K_FORMS: Dict[int, Tuple[int, int]] = {
    512: (128, 128),
    1024: (64, 128),
    2048: (64, 128),
    4096: (128, 128),
    8192: (128, 128),
}


def bucket_of(tokens_per_rank: int) -> int:
    """The expert runner's tuning bucket of a round (the autotuner's rule under attention DP: the
    largest power of two at most the tokens per rank, capped at 8192)."""
    b = 1
    while b * 2 <= min(int(tokens_per_rank), MAX_TOKENS_PER_RANK):
        b *= 2
    return b


def k_forms(tokens_per_rank: int) -> Optional[Tuple[int, int]]:
    """The K forms of a round in the band, or None outside it (an agreed fact)."""
    if not MIN_TOKENS_PER_RANK <= tokens_per_rank <= MAX_TOKENS_PER_RANK:
        return None
    return BUCKET_K_FORMS.get(bucket_of(tokens_per_rank))


class CuteExpertCall:
    """One NVFP4 layer's expert call on the CuTe DSL GEMMs (the leaf's tensors read per call, as
    views; the two fp32 alpha vectors built once at load from the leaf's final scales)."""

    def __init__(
        self,
        backend: Any,
        ep_size: int,
        op: Any,
        fc1_alpha: torch.Tensor,
        fc2_alpha: torch.Tensor,
        layer: int = -1,
    ):
        self.backend = backend
        #: The global layer index (for the engagement marker only).
        self.layer = int(layer)
        self.ep_size = int(ep_size)
        self.op = op
        self.offset = int(backend.slot_start)
        self.fc1_alpha = fc1_alpha
        self.fc2_alpha = fc2_alpha
        #: Calls served (host counter, eager calls only: for the tests and the smoke).
        self.calls = 0

    def forms(self, rows: int) -> Optional[Tuple[int, int]]:
        """The K forms when this round's ``rows`` dispatched rows engage the path, else None."""
        if rows <= 0 or rows % self.ep_size:
            return None
        return k_forms(rows // self.ep_size)

    def __call__(
        self, x_fp4, x_sf, ids, scales, forms: Tuple[int, int]
    ) -> List[Optional[torch.Tensor]]:
        be = self.backend
        gemm2_output, index = self.op(
            x_fp4,
            x_sf,
            ids,
            scales,
            be.w3_w1_weight,
            be.w3_w1_weight_scale,
            be.w2_weight,
            be.w2_weight_scale,
            self.fc1_alpha,
            self.fc2_alpha,
            self.offset,
            forms[0],
            forms[1],
        )
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            self.calls += 1
        if not _FIRST_USE_LOGGED:
            self._log_first_use(int(x_fp4.shape[0]), forms, capturing)
        return [gemm2_output, None, index]

    def _log_first_use(self, rows: int, forms: Tuple[int, int], capturing: bool) -> None:
        """The engagement marker: one INFO line per rank, on the path's first call (host ints only)."""
        global _FIRST_USE_LOGGED
        _FIRST_USE_LOGGED = True
        from tensorrt_llm.logger import logger

        from ...dispatch import TAG

        tokens = rows // self.ep_size
        mode = "captured into a CUDA graph" if capturing else "eager"
        logger.info_once(
            f"{TAG} dep8 cute_experts in use: layer {self.layer}, {rows} dispatched rows ({tokens} tokens per rank), "
            f"bucket {bucket_of(tokens)}, K forms (FC1 {forms[0]}, FC2 {forms[1]}), {mode}",
            key="musespark_open.dep8.cute_experts.first_use",
        )


def alphas(backend: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """``([fc31_alpha | fc31_scale_c], fc2_alpha)`` as dense fp32 vectors (the leaf's final scales)."""
    e = int(backend.expert_size_per_partition)
    fc1 = torch.cat(
        (backend.fc31_alpha.reshape(e).float(), backend.fc31_scale_c.reshape(e).float())
    ).contiguous()
    fc2 = backend.fc2_alpha.reshape(e).float().contiguous()
    return fc1, fc2


def refusal(moe: Any) -> Optional[str]:
    """Why this flat-chain layer cannot take the CuTe call, or None (construction facts only)."""
    from ...ops.moe.cute_experts import HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, NUM_EXPERTS, TOP_K

    be = moe.experts.backend
    reasons = []
    if (moe.expert_hidden_size, moe.top_k) != (HIDDEN, TOP_K):
        reasons.append(f"expert hidden {moe.expert_hidden_size} / top-{moe.top_k}")
    if (
        int(getattr(be, "num_slots", 0)) != NUM_EXPERTS
        or int(getattr(be, "expert_size_per_partition", 0)) != LOCAL_EXPERTS
    ):
        reasons.append(
            f"{getattr(be, 'num_slots', None)} slots / "
            f"{getattr(be, 'expert_size_per_partition', None)} local"
        )
    w1, w2 = getattr(be, "w3_w1_weight", None), getattr(be, "w2_weight", None)
    if w1 is None or tuple(w1.shape) != (LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2):
        reasons.append(f"FC1 weight {None if w1 is None else tuple(w1.shape)}")
    if w2 is None or tuple(w2.shape) != (LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 2):
        reasons.append(f"FC2 weight {None if w2 is None else tuple(w2.shape)}")
    for name in ("fc31_alpha", "fc31_scale_c", "fc2_alpha"):
        if getattr(be, name, None) is None:
            reasons.append(f"no {name}")
    if int(getattr(be, "slot_start", -1)) % LOCAL_EXPERTS:
        reasons.append(f"window at {getattr(be, 'slot_start', None)}")
    return "; ".join(reasons) or None


def install(moes: List[Tuple[int, Any]], mapping: Any) -> Dict[str, Any]:
    """Give every flat-chain layer its ``CuteExpertCall`` (``Dep8MoE._d8_cute``), the kernels of every
    K form in ``BUCKET_K_FORMS`` compiled on this rank first; collective (agreed over the TP group).

    Raises:
        ValueError: on every rank alike when some rank is not sm107, has no flat-chain layer, refuses a
            layer, or cannot build the kernels.
    """
    from ... import dispatch as _dispatch
    from ...ops.moe.cute_experts import cute_experts as op

    def build() -> Dict[str, Any]:
        if torch.cuda.get_device_capability() != (10, 7):
            raise ValueError(f"{_dispatch.TAG} dep8 cute_experts is written for sm107 only")
        if not moes:
            raise ValueError(f"{_dispatch.TAG} dep8 cute_experts: no layer runs the flat MoE chain")
        refused = [f"layer {i}: {r}" for i, m in moes for r in [refusal(m)] if r is not None]
        if refused:
            raise ValueError(
                f"{_dispatch.TAG} dep8 cute_experts cannot serve " + " | ".join(refused)
            )
        device = moes[0][1].experts.backend.w3_w1_weight.device
        try:
            for fc1_k, fc2_k in sorted(set(BUCKET_K_FORMS.values())):
                op.prepare(device, int(moes[0][1].experts.backend.slot_start), fc1_k, fc2_k)
            torch.cuda.synchronize()
            # Hand the compile calls' transient buffers back before the KV cache is sized.
            torch.cuda.empty_cache()
        except Exception as error:  # noqa: BLE001 - a build failure must reach the agreement
            raise ValueError(
                f"{_dispatch.TAG} dep8 cute_experts could not build its kernels: {error!r}"
            ) from error
        calls = []
        for index, moe in moes:
            be = moe.experts.backend
            fc1, fc2 = alphas(be)
            calls.append(
                (moe, CuteExpertCall(be, moe.experts.comm.ep_size, op, fc1, fc2, layer=index))
            )
        return {"calls": calls}

    built = _dispatch.agreed_install(mapping, build)
    for moe, call in built["calls"]:
        moe._d8_cute = call
    return built
