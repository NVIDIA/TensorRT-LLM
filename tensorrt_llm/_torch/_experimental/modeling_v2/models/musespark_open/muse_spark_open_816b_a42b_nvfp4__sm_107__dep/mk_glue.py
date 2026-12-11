# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The megakernel glue region's installer (``dep_mk_glue``, ``dep_mk_glue_draft``).

``dep_mk_glue`` (class V): the draft head's per-chunk top-k (``t_path``'s virtual-shard keys)
runs ``mk/glue``'s exact threshold-select kernel instead of the TEP ``draft_shard_topk``. At
install the two are run on the TEP head's tie-order probes (``head.tie_order_probes``, with the
drafter's transform: its tie groups and band edges), on random logits of the deployed shape and
on value layouts across the BF16 number line, with the drafter's canonical-key table when it
has one and without, and must give the same int32 words; otherwise the install refuses (on
every rank alike).

``dep_mk_glue_draft`` (class N): the built-in drafter's ``block_upper_triangle_fixup``
(``tensorrt_llm/_torch/models/modeling_dflash.py``) runs as ``mk/glue``'s one-launch fix-up.
The scores are BF16 MMAs with FP32 accumulators instead of the built-in TF32 einsum, and the
scores, the softmax sum and ``P V`` accumulate in other orders, so the drafts are not the
built-in drafter's bits: it needs the deployment's accuracy gates. At install the fix-up
is checked against the eager built-in arithmetic on random inputs of the deployed
shape (finite, within ``FIXUP_TOLERANCE``).

Both swap a function reference only (a ``t_path`` module attribute; the ``modeling_dflash``
module attribute the drafter's forward calls); nothing is re-classed, and every call the
kernels do not take runs the function they stand in for. The library is built (or loaded
prebuilt, ``mk/build.py``) at construction, before any capture.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from tensorrt_llm.logger import logger

from . import dispatch as _dispatch

#: The compile mode the installed kernels run (``mk/build.py``).
MODE = "lean"

#: The largest |difference| (in BF16 units of the reference's magnitude) the fix-up check
#: accepts against the eager built-in arithmetic on random inputs: the TF32 scores and the
#: P V accumulation order move the result by about one BF16 rounding.
FIXUP_TOLERANCE = 2.0**-6

_DFLASH_MODULE = "tensorrt_llm._torch.models.modeling_dflash"
_FIXUP_NAME = "block_upper_triangle_fixup"


def _glue():
    from .mk import glue

    return glue


def install(name: str, model: Any, plan: Any, compute_capability: Any, moe_config: Any) -> bool:
    """Construction: build (or load) the glue library so a build error refuses on every rank."""
    if name not in ("dep_mk_glue", "dep_mk_glue_draft"):
        raise ValueError(f"{_dispatch.TAG} {name}: not a glue lever")
    _glue().library(MODE)
    return True


# ---- dep_mk_glue: the draft head's shard top-k ----------------------------------------------


def _random_logits(rows: int, vocab: int, device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((rows, vocab), generator=gen) * 4.0
    return x.to(device=device, dtype=torch.bfloat16)


def shard_topk_reason(op, reference, shard: int, canon: dict, device, extra=()) -> Optional[str]:
    """Why ``op``'s keys differ from ``reference``'s (the TEP op), or None.

    Probes: random logits at 1, 7 and 216 rows; a row of one repeated value (every column a
    tie); a row of a few values (ties across the top-k boundary); +inf / -inf / NaN columns;
    rows centred below 0 and near 0 and integer-valued rows; then ``extra`` ([rows, shard]).
    """
    glue = _glue()
    probes = [_random_logits(rows, shard, device, 7 + rows) for rows in (1, 7, 216)]
    base = _random_logits(3, shard, device, 5).float()
    probes += [
        (base * 10.0 - 30.0).bfloat16(),
        (base * 0.01).bfloat16(),
        torch.round(base * 3.0).bfloat16(),
    ]
    tie = torch.full((2, shard), 1.5, dtype=torch.bfloat16, device=device)
    few = (torch.arange(shard, device=device) % 3).to(torch.bfloat16).reshape(1, shard)
    special = _random_logits(1, shard, device, 3)
    special[0, 5] = float("inf")
    special[0, 9] = float("-inf")
    special[0, 4097 % shard] = float("nan")
    probes += [tie, few, special, *extra]
    for index, logits in enumerate(probes):
        got = op(logits, 16, glue.CHUNK, 32, **canon)
        want = reference(logits, 16, glue.CHUNK, 32, **canon)
        if got.shape != want.shape or not torch.equal(got, want):
            bad = int((got != want).sum()) if got.shape == want.shape else -1
            return f"probe {index} ({tuple(logits.shape)}): {bad} keys differ from draft_shard_topk"
    return None


def _install_shard_topk(shell, plan) -> None:
    from . import t_path as _t_path

    if getattr(_t_path, "GLUE_SHARD_TOPK", None) is not None:
        return
    head = _t_path.tep("kernels.draft_head.head")
    glue = _glue()
    op = glue.ShardTopK(glue.library(MODE), head.draft_shard_topk)
    draft_model = getattr(shell.llm, "draft_model", None)
    selector = getattr(draft_model, "candidate_selector", None)
    if selector is None:
        raise ValueError(f"{_dispatch.TAG} dep_mk_glue: the drafter has no DFlash 2 selector")
    vocab = int(selector.predecessor_codebook.shape[0])
    device = selector.predecessor_codebook.device
    shard = vocab // _t_path.VIRTUAL_WORLD
    # The drafter's logit transform, as the draft head builds it: with one, the decode calls
    # carry its canonical-key table, so the check runs with and without it.
    transform = head._logit_transform.build(draft_model, device)
    extra = [p.reshape(-1, shard) for p in head.tie_order_probes(vocab, shard, transform, device)]
    for canon in ({}, head.canon_kwargs(transform)) if transform is not None else ({},):
        reason = shard_topk_reason(op, head.draft_shard_topk, shard, canon, device, extra)
        if reason is not None:
            raise ValueError(
                f"{_dispatch.TAG} dep_mk_glue: the shard top-k is not bitwise: {reason}"
            )
    _t_path.GLUE_SHARD_TOPK = op
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_mk_glue: the draft head's shard top-k runs the exact threshold-select "
            f"kernel (bitwise draft_shard_topk on {(9 + len(extra)) * (2 if transform is not None else 1)} probes "
            f"of {shard} columns{', with the canonical keys' if transform is not None else ''})"
        )


# ---- dep_mk_glue_draft: the drafter block fix-up --------------------------------------------


def fixup_reason(op, device, B: int = 27, S: int = 8, H: int = 8, G: int = 16) -> Optional[str]:
    """Why ``op`` is not within ``FIXUP_TOLERANCE`` of the eager built-in arithmetic, or None."""
    glue = _glue()
    gen = torch.Generator(device="cpu").manual_seed(11)
    D = glue.FIXUP_HEAD_DIM

    def rnd(*shape, scale=1.0):
        return (torch.randn(shape, generator=gen) * scale).to(device=device, dtype=torch.bfloat16)

    q = rnd(B, S, H, G, D)
    k = rnd(B, S, H, D)
    v = rnd(B, S, H, D)
    out = rnd(B, S, H, G, D, scale=0.5)
    lse = (torch.randn((B, S, H, G), generator=gen) * 2.0 + 3.0).to(device)
    offsets = torch.arange(S, device=device)
    later = offsets[None, :] > offsets[:, None]
    got = op(out, lse, q, k, v, D**-0.5, later)
    want = glue.fixup_reference(out, lse, q, k, v, D**-0.5, later)
    if not torch.isfinite(got.float()).all():
        return "non-finite output on finite inputs"
    err = (got.float() - want.float()).abs()
    bound = FIXUP_TOLERANCE * want.float().abs().clamp_min(1.0)
    if bool((err > bound).any()):
        return f"max |err| {float(err.max()):.3e} above {FIXUP_TOLERANCE:.3e} x max(1, |ref|)"
    last = got[:, S - 1]
    if not torch.equal(last, out[:, S - 1]):
        return "the last block position (no later key) does not return the paged result"
    return None


def _install_fixup(shell, plan) -> None:
    import importlib

    module = importlib.import_module(_DFLASH_MODULE)
    current = getattr(module, _FIXUP_NAME)
    glue = _glue()
    if isinstance(current, glue.Fixup):
        return
    op = glue.Fixup(glue.library(MODE), current)
    device = torch.device("cuda", torch.cuda.current_device())
    reason = fixup_reason(op, device)
    if reason is not None:
        raise ValueError(
            f"{_dispatch.TAG} dep_mk_glue_draft: the block fix-up check failed: {reason}"
        )
    setattr(module, _FIXUP_NAME, op)
    if plan.rank0:
        logger.info(
            f"{_dispatch.TAG} dep_mk_glue_draft: the drafter's block_upper_triangle_fixup runs as one "
            "launch (class N: BF16 MMA scores and P V, other accumulation orders; within "
            f"{FIXUP_TOLERANCE:.1e} of the built-in arithmetic on the install check)"
        )


def post_load(name: str, shell: Any, plan: Any) -> None:
    """Install ``name``'s function swap once the drafter has loaded (idempotent)."""
    draft_model = getattr(getattr(shell, "llm", None), "draft_model", None)
    if draft_model is None:
        # Load paths without a drafter (no draft weights yet): the later post-load call installs.
        return
    if name == "dep_mk_glue":
        _install_shard_topk(shell, plan)
    elif name == "dep_mk_glue_draft":
        _install_fixup(shell, plan)
