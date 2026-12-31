# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Use the paged MQA producer's row flags to tune deterministic GVR on long requests."""

import functools
import inspect
from types import FunctionType

import cutlass.cute as cute
import torch

from . import gvr_topk_decode as gvr
from . import gvr_topk_decode_host as host

_TOP_K = 2048
_NEXT_N = 6


def _private_gvr_kernel():
    # CuTe records the decorator kind and location on the Python function. Give the device
    # call its own metadata while sharing the original code object, globals and closure.
    native = inspect.unwrap(gvr.GvrMainKernel.kernel)
    entry = FunctionType(
        native.__code__,
        native.__globals__,
        native.__name__,
        native.__defaults__,
        native.__closure__,
    )
    entry.__kwdefaults__ = native.__kwdefaults__
    entry.__annotations__ = native.__annotations__.copy()
    return cute.kernel(entry)


class GuardedPagedTopKKernel(gvr.GvrMainKernel):
    guarded_score_flags = True
    kernel = _private_gvr_kernel()


GuardedPagedTopKKernel.kernel.set_name_prefix(
    GuardedPagedTopKKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class GuardedPagedTopKStagedFinalBinKernel(GuardedPagedTopKKernel):
    """Refine a complete finite crossing bin from the 512-thread split kernel's staged list."""

    staged_final_bin = True
    kernel = _private_gvr_kernel()


GuardedPagedTopKStagedFinalBinKernel.kernel.set_name_prefix(
    GuardedPagedTopKStagedFinalBinKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _prewarm_staged_final_bin(device: int, _early_release: bool) -> None:
    # The plan uses the supported long-KV pitch, but compilation uses only fake tensor layouts.
    with torch.cuda.device(device):
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        if torch.cuda.get_device_capability(device) != (10, 3) or sms != 152:
            return
        max_seq_len = (1 << 20) + 14
        plan = host._varlen_launcher(
            32 * _NEXT_N,
            (1 << 20) + 256,
            _TOP_K,
            max_seq_len,
            _NEXT_N,
            1,
            sms,
            103,
            remap=True,
            wide_main=True,
            split_long_rows=True,
            balance_page_samples=True,
            main_kernel=GuardedPagedTopKStagedFinalBinKernel,
        )
        assert plan[0] == "main_row_split" and plan[2][3] == 304
        plan[1](compile_only=True)

        # B32 clears the borrowed split counters in the score producer's initialization.
        from .fp8_paged_mqa_score_flags import _initialize_score_flags

        _initialize_score_flags.warmup(
            torch.int32,
            torch.int32,
            torch.int32,
            (1 << 20) + 256,
            32 * _NEXT_N,
            True,
            num_warps=4,
            grid=(1,),
        )


def prewarm_staged_final_bin() -> None:
    """B28 through B32 use the same 304-CTA kernel with a dynamic row count."""
    if not torch.cuda.is_available():
        return
    _prewarm_staged_final_bin(torch.cuda.current_device(), gvr._EARLY_RELEASE)


def guarded_paged_topk_into(
    logits,
    kv_lens,
    indices,
    max_seq_len,
    block_table,
    block_size,
    stride_factor,
    layer_id,
    radix_aux_indices,
    wide_k5,
    counters_initialized,
    split_workspace=None,
    page_balanced_k5=False,
    *,
    staged_final_bin=False,
):
    """The producer owns the last physical word of every pitched row."""
    rows = logits.shape[0]
    if rows == 0:
        return
    pitch = logits.stride(0)
    sms = torch.cuda.get_device_properties(logits.device).multi_processor_count
    borrowed = wide_k5 and split_workspace is not None
    plan_args = (rows, pitch, _TOP_K, max_seq_len, _NEXT_N, 1, sms, 103)

    def select_plan(split, kernel=GuardedPagedTopKKernel):
        return host._varlen_launcher(
            *plan_args,
            remap=True,
            wide_main=wide_k5,
            split_long_rows=split,
            balance_page_samples=wide_k5 or page_balanced_k5,
            main_kernel=kernel,
        )

    parent = select_plan(not wide_k5 or borrowed)
    if borrowed and parent[0] == "main_row_split" and split_workspace.numel() < parent[4]:
        parent = select_plan(False)
    elif (
        staged_final_bin
        and borrowed
        and rows in range(28 * _NEXT_N, 32 * _NEXT_N + 1, _NEXT_N)
        and sms == 152
        and max_seq_len == (1 << 20) + 14
        and pitch == (1 << 20) + 256
        and parent[0] == "main_row_split"
        and parent[2][3] == 304
    ):
        parent = select_plan(True, GuardedPagedTopKStagedFinalBinKernel)
    pre, tail = parent[2:4]
    if parent[0] == "main_row_split":
        if borrowed:
            workspace = split_workspace[: parent[4]].view(torch.int32)
        else:
            workspace = radix_aux_indices.view(-1)
            required = (parent[4] + workspace.element_size() - 1) // workspace.element_size()
            if required > workspace.numel():
                workspace = torch.empty(required, dtype=torch.int32, device=logits.device)
                counters_initialized = False
        if not counters_initialized:
            workspace[: gvr.PS_CNT_BYTES // 4].zero_()
    else:
        workspace = indices.view(-1)
    full_rows = logits.as_strided((rows, pitch), (pitch, 1), logits.storage_offset())
    remap = (stride_factor, layer_id * block_size, block_table.shape[1], pre[9], block_size)
    parent[1](full_rows, block_table, indices, workspace, *pre[:6], *remap, kv_lens, *tail)
