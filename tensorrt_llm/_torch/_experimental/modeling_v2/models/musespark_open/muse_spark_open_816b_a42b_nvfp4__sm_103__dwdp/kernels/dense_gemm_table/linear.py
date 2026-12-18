# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``dense_gemm_table``: every layer's qkv / o_proj / pool / unpool ``Linear`` at <= 32 rows on a named kernel.

Where the built-in model chooses these GEMMs: ``Linear.apply_linear`` ->
``UnquantizedLinearMethod.apply`` -> ``apply_low_m_gemm``, an autotuner race whose winner
each rank keeps for itself, and only while ``TRTLLM_LOW_M_GEMM_BACKEND`` turns the low-M
dispatch on. ``install`` re-classes the four projections of every layer as
``Dep8DenseLinear``, whose ``apply_linear`` runs a call of 1..32 rows that fits -- BF16, no
bias, no LoRA, contiguous, 32-byte aligned, the site's weight -- on the kernel the table
names for (site, rows) (``table.DENSE_GEMM_TABLE``), the same on every rank and with no
autotuner and no environment switch; every other call, and every call above 32 rows, is
the built-in ``Linear.apply_linear`` unchanged. A call of <= 32 rows that does not fit, or
whose named low-M tactic the runner does not accept at that shape (``tactic_compatible``; no
cell of the current table), is logged once per site and runs the built-in ``Linear``.

The decision reads the rows of the call and construction facts only, so under breakable
prefill CUDA graphs it is a constant of each bucket: a 32-row decode step
replayed in a prefill bucket of 32 runs the kernel its decode graph runs.

The output is a fresh tensor per call (the built-in dispatcher writes into a per-module
buffer and clones it when not capturing; the bits are the kernel's either way).

``census`` lists the ``Linear`` modules of a model this table does not own that the
built-in low-M dispatch can reach (BF16 weight, K a multiple of 128): with this fast path
those are the only callers of ``trtllm::low_m_bf16_gemm`` left in the text model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm.logger import logger

from ...dispatch import TAG
from . import table as _table


def quantized(linear: Any) -> bool:
    """Whether ``linear`` carries a weight quantization (read off its config: the module's own
    ``has_any_quant`` asserts its weights exist, which they need not at construction)."""
    config = getattr(linear, "quant_config", None)
    if config is None:
        return False
    return bool(config.layer_quant_mode.has_any_quant(exclude_kv_cache=True))


class Dep8DenseLinear(Linear):
    """A built-in ``Linear`` whose 1..32-row calls run the table's kernel for its site.

    Never constructed directly: ``adopt`` re-classes a built-in ``Linear`` in place and sets
    two plain attributes, the site and the PDL launch flag.
    """

    _d8_site: str = ""
    _d8_pdl: bool = False

    @staticmethod
    def refusal(linear: Any, site: str) -> Any:
        """Why ``adopt`` would refuse ``linear`` as ``site``, or None.

        Reads construction facts only (the local ``out_features`` / ``in_features``, the
        dtype, the quantization), never the weight, which may not exist yet: under
        ``skip_create_weights_in_init`` the loader creates it after construction.
        """
        if type(linear) not in (Linear, Dep8DenseLinear):
            return f"not the built-in Linear ({type(linear).__name__})"
        if getattr(linear, "bias", None) is not None:
            return "carries a bias"
        if getattr(linear, "use_custom_cublas_mm", False):
            return "runs a custom cuBLAS GEMM"
        if quantized(linear):
            return "is quantized"
        shape = (int(getattr(linear, "out_features", -1)), int(getattr(linear, "in_features", -1)))
        if shape != _table.SITE_SHAPES[site]:
            return f"(N, K) {shape}, the table's {site} is {_table.SITE_SHAPES[site]}"
        dtype = getattr(linear, "dtype", None)
        if dtype is not None and dtype != torch.bfloat16:
            return f"dtype {dtype}"
        return None

    @classmethod
    def adopt(cls, linear: Linear, site: str, enable_pdl: bool) -> "Dep8DenseLinear":
        """Re-class one built-in ``Linear`` as ``site`` (idempotent)."""
        if type(linear) is not cls:
            linear.__class__ = cls
        linear._d8_site = site
        linear._d8_pdl = bool(enable_pdl)
        return linear

    def _d8_fits(self, input: torch.Tensor, bias: Any) -> bool:
        weight = self.weight
        if bias is not None or torch.is_grad_enabled() or torch.compiler.is_compiling():
            return False
        if not (
            isinstance(input, torch.Tensor)
            and input.is_cuda
            and input.dim() >= 1
            and input.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and int(input.shape[-1]) == int(weight.shape[1])
            and input.is_contiguous()
            and weight.is_contiguous()
            and input.data_ptr() % 32 == 0
            and weight.data_ptr() % 32 == 0
        ):
            return False
        return 1 <= input.numel() // int(weight.shape[1]) <= _table.MAX_ROWS

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        """The table's kernel for a fitting call of 1..32 rows; ``Linear.apply_linear`` otherwise."""
        if (getattr(self, "lora", None) is None or not lora_params) and self._d8_fits(input, bias):
            k, n = int(self.weight.shape[1]), int(self.weight.shape[0])
            x = input.view(-1, k)
            rows = int(x.shape[0])
            family, tactic = _table.entry(self._d8_site, rows)
            if family == _table.ROWK:
                from ...ops.gemm.rowk_gemm import rowk_gemm

                return rowk_gemm(x, self.weight, tactic, self._d8_pdl).view(*input.shape[:-1], n)
            from ...ops.gemm.low_m_named import low_m_named, tactic_compatible

            if tactic_compatible(family, tactic, rows, k, n):
                return low_m_named(x, self.weight, family, tactic, self._d8_pdl).view(
                    *input.shape[:-1], n
                )
            logger.warning_once(
                f"{TAG} dep8 dense_gemm_table: the {self._d8_site} cell at {rows} rows names "
                f"{family} tactic {tactic}, which the runner does not accept for [{rows}, {k}] x "
                f"[{k}, {n}]; it runs the built-in Linear",
                key=f"musespark_open.dep8.dense_gemm_table.incompatible_{self._d8_site}_{rows}",
            )
        elif (
            isinstance(input, torch.Tensor)
            and input.dim() >= 1
            and input.is_cuda
            and 1 <= input.numel() // max(int(input.shape[-1]), 1) <= _table.MAX_ROWS
        ):
            logger.warning_once(
                f"{TAG} dep8 dense_gemm_table: a {self._d8_site} call of "
                f"{input.numel() // max(int(input.shape[-1]), 1)} rows did not fit the table "
                f"(input {tuple(input.shape)} {input.dtype} contiguous={input.is_contiguous()}, "
                f"bias={bias is not None}); it runs the built-in Linear",
                key=f"musespark_open.dep8.dense_gemm_table.decline_{self._d8_site}",
            )
        return Linear.apply_linear(self, input, bias, lora_params, layer_idx)


def sites_of(model: Any) -> List[Tuple[int, str, Any]]:
    """``(layer index, site, Linear)`` of every layer's four projections."""
    found = []
    for index, layer in enumerate(model.layers):
        attention, moe = layer.self_attn, layer.feed_forward
        modules = {
            "qkv": getattr(attention, "qkv_proj", None),
            "o_proj": getattr(attention, "o_proj", None),
            "pool": getattr(moe, "pooler", None),
            "unpool": getattr(moe, "unpooler", None),
        }
        for site in _table.SITES:
            found.append((index, site, modules[site]))
    return found


def refusals(model: Any) -> List[str]:
    """Why each projection of ``model`` cannot be adopted (empty when every one can)."""
    out = []
    for index, site, linear in sites_of(model):
        why = "missing" if linear is None else Dep8DenseLinear.refusal(linear, site)
        if why is not None:
            out.append(f"layer {index} {site}: {why}")
    return out


def install(model: Any, enable_pdl: bool) -> int:
    """Re-class every layer's four projections; returns how many. Check before any re-class."""
    problems = refusals(model)
    if problems:
        raise ValueError(f"{TAG} dep8 dense_gemm_table cannot serve " + "; ".join(problems))
    count = 0
    for _, site, linear in sites_of(model):
        Dep8DenseLinear.adopt(linear, site, enable_pdl)
        count += 1
    return count


def census(model: Any) -> Dict[Tuple[int, int], List[str]]:
    """The modules of ``model`` outside the table that can call the built-in low-M dispatch, by
    ``(N, K)``: TRT-LLM ``Linear`` modules (only ``UnquantizedLinearMethod.apply`` asks the
    dispatcher; ``torch.nn.Linear`` never does), not a ``Dep8DenseLinear``, unquantized, BF16,
    K a multiple of 128 (the dispatcher's candidate check). Construction facts only."""
    found: Dict[Tuple[int, int], List[str]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, Linear) or isinstance(module, Dep8DenseLinear):
            continue
        if quantized(module) or getattr(module, "dtype", None) != torch.bfloat16:
            continue
        n, k = int(getattr(module, "out_features", 0)), int(getattr(module, "in_features", 0))
        if k <= 0 or k % 128:
            continue
        found.setdefault((n, k), []).append(name)
    return found


def describe_census(found: Dict[Tuple[int, int], List[str]]) -> str:
    if not found:
        return "none"
    return "; ".join(
        f"{len(names)} x {shape} ({names[0]}{', ...' if len(names) > 1 else ''})"
        for shape, names in sorted(found.items())
    )
