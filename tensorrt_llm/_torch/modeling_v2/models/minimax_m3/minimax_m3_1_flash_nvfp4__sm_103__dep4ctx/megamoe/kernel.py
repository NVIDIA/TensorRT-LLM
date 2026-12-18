# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): subclasses the shared MegaMoE Blackwell kernel, epilogue and scheduler consumer to drop a
# CTA fence in the epilogue's work-tile handoff, which the shared library has no option for.
"""The MegaMoE kernel of the MiniMax-M3.1 sm_103 DEP4 context worker.

With a tactic `tactics.epilogue_handoff_unfenced` names, the epilogue warps take every work tile after their first
without the CTA fence between reading the scheduler slot and releasing it. The slot's mbarrier wait and arrive
already acquire and release at CTA scope, so only the timing of the handoff changes, never a value. Every other
tactic builds the shared kernel's code.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute

from tensorrt_llm._torch.moe.kernels import megamoe_kernels
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_fc12_epilogue import (  # noqa: E501
    SwapABGatedActEpilogue,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (  # noqa: E501
    BlockScaledSwapAbMegaMoeKernel,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.schedulers.base import (
    SchedulerConsumer,
)

from . import tactics

__all__ = ["Dep4ctxBlackwellMegaMoeKernel", "install_kernel_class"]

# Kernel name suffix, which keeps the unfenced variant apart in the compiled-kernel cache.
_HANDOFF_NAME_SUFFIX = "_epihandoff"


class _EpilogueSchedulerConsumer(SchedulerConsumer):
    """Scheduler consumer that fences only the first work tile it takes."""

    def consume_work(self):
        # Only the consumer the work loop starts with carries the flag; the loop's per-iteration copies do not.
        return self._consume_work(self.__dict__.pop("_fence_next", False))

    @cute.jit
    def _consume_work(self, fence: cutlass.Constexpr):
        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self._work_tile_type.storage_dtype, num_bits_per_copy=128
        )
        self._pipeline.consumer_wait(self._consumer_state)
        registers = cute.make_rmem_tensor(
            (self._work_tile_type.storage_field_count,), self._work_tile_type.storage_dtype
        )
        cute.copy(copy_atom, self._smem_buffer[(None, self._consumer_state.index)], registers)
        work_tile = self._work_tile_type.from_rmem(registers)
        if cutlass.const_expr(fence):
            cute.arch.fence_acq_rel_cta()
        self._pipeline.consumer_release(self._consumer_state)
        self._consumer_state.advance()
        return work_tile


class _HandoffEpilogue(SwapABGatedActEpilogue):
    """`SwapABGatedActEpilogue` taking its tiles through `_EpilogueSchedulerConsumer`; adds no state."""

    def run(
        self, smem_workspace, smem_base, tmem_ptr, acc_pipeline, sched_consumer, *args, **kwargs
    ):
        sched_consumer.__class__ = _EpilogueSchedulerConsumer
        sched_consumer._fence_next = True
        return SwapABGatedActEpilogue.run(
            self, smem_workspace, smem_base, tmem_ptr, acc_pipeline, sched_consumer, *args, **kwargs
        )


class Dep4ctxBlackwellMegaMoeKernel(BlockScaledSwapAbMegaMoeKernel):
    """The shared Blackwell MegaMoE kernel with the unfenced epilogue handoff (see the module docstring)."""

    def __init__(self, problem_desc, impl_desc) -> None:
        super().__init__(problem_desc, impl_desc)
        if tactics.epilogue_handoff_unfenced(self.schedule_mode, self.mma_tiler_mnk):
            if type(self.epilogue) is not SwapABGatedActEpilogue:
                raise TypeError(
                    f"the MegaMoE epilogue handoff applies to SwapABGatedActEpilogue, not "
                    f"{type(self.epilogue).__name__}"
                )
            self.epilogue.__class__ = _HandoffEpilogue

    def name(self) -> str:
        suffix = _HANDOFF_NAME_SUFFIX if isinstance(self.epilogue, _HandoffEpilogue) else ""
        return super().name() + suffix


def install_kernel_class() -> None:
    """Make the shared MegaMoE op build `Dep4ctxBlackwellMegaMoeKernel` for the process. Idempotent."""
    installed = megamoe_kernels.BlackwellInferenceMegaMoE
    if installed is Dep4ctxBlackwellMegaMoeKernel:
        return
    if installed is not BlockScaledSwapAbMegaMoeKernel:
        raise RuntimeError(
            f"the MegaMoE op builds {installed.__name__}, not the shared Blackwell kernel this ModelCore subclasses"
        )
    # MV2-EXCEPTION(kernel): process-wide install; the shared op reads this attribute each time it builds a kernel.
    megamoe_kernels.BlackwellInferenceMegaMoE = Dep4ctxBlackwellMegaMoeKernel
