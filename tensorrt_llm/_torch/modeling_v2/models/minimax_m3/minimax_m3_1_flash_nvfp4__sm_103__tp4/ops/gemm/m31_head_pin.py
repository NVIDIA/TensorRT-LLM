# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark step's two LM heads (the target's verify rows and the drafter's block rows) on a pinned cuBLASLt config
per row count, bit for bit the stock head (GB300 TP4).

Each rank's head is its column-parallel vocab shard, `[rows, 6144] x [6144, 50016]` bf16 (fp32 accumulate), run by
`lm_head.apply_linear` (`F.linear`). cuBLAS's own pick at 16 rows is a 384x16 tile on 132 CTAs, less than one wave;
at 8 rows a 256x8 tile split three ways along K. Here the same GEMM runs through the family op
`minimax_m31_fc_shard_gemm` (a cuBLASLt matmul on a given config) on a config of the same algo whose output equals
`apply_linear`'s bit for bit:

* 14 / 16 rows: no split-K, as the stock config, on a narrow tile (782 CTAs, every SM busy);
* 7 / 8 rows: the stock split-K count (3, the same K slices and fp32 partial reduce), on a narrow tile.

Any other call (another row count, dtype or layout) keeps the stock head.
"""

from __future__ import annotations

import weakref
from typing import Dict, Optional

import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm.logger import logger

from .m31_fc_shard import fc_shard_op

# rows -> cuBLASLt config (ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID,
# INNER_SHAPE_ID, CLUSTER_SHAPE_ID) of the [rows, 6144] x [6144, 50016] head shard on GB300, each bitwise to the stock
# head: the drafter block (7 / 14 rows) and the verify rows (8 / 16) of one and two requests at draft length 7.
CFGS: Dict[int, tuple] = {
    7: (66, 10, 3, 2, 1, 1, 35, 0, 2),  # 64x8 tile, split-K 3 (2346 CTAs) + the stock reduce.
    8: (66, 10, 3, 2, 1, 1, 35, 0, 2),
    14: (66, 314, 1, 0, 0, 1, 35, 0, 3),  # 64x40 tile, no split-K (782 CTAs).
    16: (66, 314, 1, 0, 0, 1, 35, 0, 3),
}
VOCAB_SHARD = 50016  # The configs' N: the 200064-entry vocabulary over 4 ranks.
HIDDEN = 6144


class HeadPin:
    """One rank's head shard on its pinned configs; `__call__(x)` = `lm_head.apply_linear(x, None)`."""

    def __init__(self, weight: torch.Tensor, cfgs: Dict[int, tuple], op) -> None:
        # Held weakly: the head's module owns its weight, and the pin dies with it.
        self._weight = weakref.ref(weight)
        self.cfgs = {r: list(c) for r, c in cfgs.items()}
        self._op = op

    @classmethod
    def build(cls, lm_head, rank) -> Optional["HeadPin"]:
        """This rank's pin on every `CFGS` row count whose config cuBLASLt accepts for the head
        (`minimax_m31_fc_cfg_check`), or None (the stock head) when the family op is not built, the head is not the
        configs' shard or no config is accepted.

        Decided by the build, cuBLASLt and the head's shape alone, so the same on every rank.
        """
        op = fc_shard_op()
        w = getattr(lm_head, "weight", None)
        why = None
        if op is None:
            why = "the fc shard op is not built"
        elif (
            w is None
            or w.dtype != torch.bfloat16
            or w.dim() != 2
            or not w.is_cuda
            or not w.is_contiguous()
            or tuple(w.shape) != (VOCAB_SHARD, HIDDEN)
            or getattr(lm_head, "bias", None) is not None
        ):
            why = f"head shard {None if w is None else tuple(w.shape)} is not the configs' bf16 [50016, 6144]"
        if why is not None:
            logger.info(
                f"[M3 prebuild] pinned LM head configs declined on rank {rank} ({why}); the stock heads run"
            )
            return None
        # A config cuBLASLt rejects for this head makes the op raise; such a row count keeps the stock head.
        check = getattr(family_ops(), "minimax_m31_fc_cfg_check", None)
        cfgs = {r: c for r, c in CFGS.items() if check is not None and check(w, r, list(c))}
        declined = sorted(set(CFGS) - set(cfgs))
        if declined:
            logger.info(
                f"[M3 prebuild] pinned LM head configs declined on rank {rank} at rows {declined} (cuBLASLt rejects "
                "them for this head); the stock heads run there"
            )
        if not cfgs:
            return None
        return cls(w, cfgs, op)

    @property
    def weight(self) -> Optional[torch.Tensor]:
        """The head weight the configs serve, or None once its module released it."""
        return self._weight()

    def takes(self, lm_head, x: torch.Tensor) -> bool:
        """Whether the pin serves this call: this head's weight and a contiguous bf16 [rows, 6144] input at a `CFGS`
        row count. Shapes only, so the same on every rank and fixed per captured graph."""
        return (
            self.weight is not None
            and getattr(lm_head, "weight", None) is self.weight
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.is_contiguous()
            and x.shape[1] == HIDDEN
            and int(x.shape[0]) in self.cfgs
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._op(x, self.weight, self.cfgs[int(x.shape[0])])


_ACTIVE: Dict[int, HeadPin] = {}


def install(pin: Optional[HeadPin]) -> None:
    """Make `pin` the one the heads of its weight take (None: nothing installed). Pins whose weight was released
    are dropped."""
    for key in [key for key, held in _ACTIVE.items() if held.weight is None]:
        del _ACTIVE[key]
    if pin is not None:
        _ACTIVE[id(pin.weight)] = pin


def head(lm_head, x: torch.Tensor) -> torch.Tensor:
    """`lm_head.apply_linear(x, None)`: on the installed pin for a call it serves, else the stock head."""
    pin = _ACTIVE.get(id(getattr(lm_head, "weight", None)))
    if pin is not None and pin.takes(lm_head, x):
        return pin(x)
    return lm_head.apply_linear(x, None)
