# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import from_dlpack


class K31DraftNextStepKernel:
    """Finish the C=1 drafter and stage its eight integer inputs when the next-step store is armed."""

    def __init__(self, rewind):
        self.rewind = rewind

    @cute.jit
    def __call__(self, operands: tuple, stream: cuda.CUstream):
        self.kernel(operands).launch(grid=(1, 1, 1), block=(128, 1, 1), use_pdl=True, stream=stream)

    @cute.kernel
    def kernel(self, operands: tuple):
        (
            accepted,
            batch,
            len_,
            draft,
            kv,
            rewind,
            out,
            control,
            dst_new,
            dst_next,
            dst_draft,
            dst_len,
            ids,
            draft_ids,
            pos_off,
            kv_off,
        ) = operands
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        lane, _, _ = cute.arch.thread_idx()
        length = Int32(len_[0])
        if lane == 0 and cutlass.const_expr(self.rewind):
            kv[0] = cutlass.max(Int32(kv[0]) - Int32(rewind[0]), Int32(0))
        value = Int32(0)
        proposal = Int32(0)
        if lane < 7:
            proposal = Int32(draft[0, lane])
        if lane == 0:
            idx = length - 1
            if idx < 0:
                idx += 8
            value = Int32(accepted[Int32(batch[0]), idx])
        elif lane < 8:
            value = Int32(draft[0, lane - 1])
        if lane < 8:
            out[0, lane] = value
        slot = Int64(control[0])
        if (slot >= 0) & (slot < dst_len.shape[0]):
            if lane < dst_new.shape[1]:
                token = Int32(0)
                if lane < 8:
                    token = accepted[0, lane]
                dst_new[slot, lane] = token
            if lane < dst_next.shape[1]:
                dst_next[slot, lane] = value
            if lane < dst_draft.shape[1]:
                dst_draft[slot, lane] = proposal
            if lane == 0:
                dst_len[slot] = length
                kv_off[0] = length - 8
            if lane < 8:
                ids[lane] = value if lane < dst_next.shape[1] else Int32(0)
                pos_off[lane] = length
            if lane < 7:
                draft_ids[lane] = proposal if lane < dst_draft.shape[1] else Int32(0)


K31DraftNextStepKernel.kernel.set_name_prefix(
    K31DraftNextStepKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

_compiled = {}


def launch(args, rewind):
    key = (
        args[0].device,
        rewind,
        tuple((v.dtype, tuple(v.shape), tuple(v.stride())) for v in args),
    )
    views = tuple(from_dlpack(v.detach(), assumed_align=v.element_size()) for v in args)
    stream = cuda.CUstream(torch.cuda.current_stream(args[0].device).cuda_stream)
    if key not in _compiled:
        _compiled[key] = cute.compile(K31DraftNextStepKernel(rewind), views, stream)
    _compiled[key](views, stream)
