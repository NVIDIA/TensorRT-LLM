# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TRTLLM-Gen NVFP4 experts (FC1 + SwiGLU + NVFP4 requant + FC2) on routing metadata the caller holds.

The catalog ``fp4_block_scale_moe_runner`` is one op call that runs TRTLLM-Gen's routing kernel (top-k ids ->
expanded-to-permuted index, permuted-to-token index, per-expert CTA tables) and then ``MoE::Runner::run`` (FC1 and
FC2) on buffers the caching allocator hands it. This entry is the second half alone, through the prerouted glue
(``_prerouted``): the routing metadata comes from the caller (the ``a2a_stack`` dispatch writes it while the rows
arrive) and every buffer is the caller's (one persistent set). Same runner class, tile, config, arguments and
kernels as that op for a non-fine-grained tactic, so a row's FC2 output is that op's; only where the row lands
(its permuted index) follows the caller's metadata.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The buffers the call writes: name -> (size index of the glue's ``sizes`` report, dtype). The metadata buffers
#: (e2p, p2t, CTA tables, non-exiting CTAs, permuted size) are the caller's routing metadata, read only.
BUFFERS: Dict[str, Tuple[int, torch.dtype]] = {
    "gemm1_output": (5, torch.uint8),
    "gemm1_output_scale": (6, torch.uint8),
    "gemm2_output": (7, torch.uint8),
    "bmm1_workspace": (8, torch.uint8),
    "bmm2_workspace": (9, torch.uint8),
}


class PreroutedExperts(OpWrapper):
    """FC1 + FC2 of this rank's experts over ``hidden_states [T, H/2]`` (NVFP4) with the caller's routing metadata;
    writes ``gemm2_output`` (``[gemm2 rows, H]`` BF16, row ``p`` = permuted row ``p``) and returns it.

    Fusion boundary: whatever wrote the rows and the metadata is before (the stack dispatch); the finalize reading
    ``gemm2_output`` through ``expanded_idx_to_permuted_idx`` is after.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    # The rows of the stack's band at EP8 at the tactic expert_tactics names for each (bucket 16: [8, 145], 32:
    # [32, 236], 64: [16, 136], 128: [128, 23]), the hot rank and rows without a local expert.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the smallest stack round at EP8 (160 rows: 20 tokens per rank), tile 8",
            spec=dict(rows=160),
        ),
        Cell(
            why="a decode step of 32 tokens per rank (256 rows, the served tactic [32, 236])",
            spec=dict(rows=256),
        ),
        Cell(
            why="the prefill-graph bucket of 64 tokens per rank (512 rows), tile 16",
            spec=dict(rows=512),
        ),
        Cell(why="128 tokens per rank (1,024 rows), tile 128", spec=dict(rows=1024)),
        Cell(
            why="a DFlash verify step of 32 requests x 8 rows per rank (2,048 rows: the envelope's edge), tile 128",
            spec=dict(rows=2048),
        ),
        Cell(
            why="every row's experts on this rank (the hot rank: all 32 local experts busy)",
            spec=dict(rows=256, routing="one_rank"),
        ),
        Cell(
            why="rows with no local expert among routed ones (empty experts, padded CTA tails)",
            spec=dict(rows=256, routing="sparse"),
        ),
    )

    note = """
    Bitwise the catalog op's FC2 rows for the same (row, expert) at the same (tile, config): each permuted row is
    an independent product over the same K order, so the permutation only moves rows. A fine-grained-sync tactic
    (``TLLM_USE_FINE_GRAINED_SYNC``) runs another runner in that op; the caller refuses it. The glue depends on the
    exact image build (``MoE::Runner``'s class and argument layouts from the copied headers).

    PDL: the TRTLLM-Gen kernels launch with the engine's PDL setting, as in the op; their pre-wait reads were not
    mapped statically (embedded cubins). The stack's dispatch triggers only after its metadata stores, so no FC1
    pre-wait read can see an older value of them; a positive control (early trigger, delayed stores) is a test.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        metadata: Sequence[torch.Tensor],
        arguments: Dict[str, Any],
        tile: int,
        config: int,
        buffers: Dict[str, torch.Tensor],
        total_max_padded_tokens: int,
        gemm2_rows: int,
    ) -> torch.Tensor:
        """``metadata`` = (expanded-to-permuted, permuted-to-token, CTA batch, CTA limit, non-exiting CTAs, permuted
        size); ``arguments`` = ``kernels.flat_moe.expert_arguments`` of the layer; ``buffers`` the persistent set
        (``BUFFERS``); ``total_max_padded_tokens`` / ``gemm2_rows`` the glue's sizes for ``T`` and ``config``."""
        from ._prerouted import library

        lib = library.library()
        a = _run_args(
            lib,
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            metadata,
            arguments,
            config,
            buffers,
            total_max_padded_tokens,
        )
        ctx = lib.runner(int(tile), int(arguments["act_type"]))
        rc = lib.lib.dep8_moe_prerouted_run(
            ctx, lib.ctypes.byref(a), torch.cuda.current_stream().cuda_stream
        )
        if rc != 0:
            raise RuntimeError("prerouted_experts: MoE::Runner::run failed (see stderr)")
        return (
            buffers["gemm2_output"]
            .view(torch.bfloat16)[: int(gemm2_rows) * a.hidden_size]
            .view(int(gemm2_rows), -1)
        )

    def reference(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        metadata: Sequence[torch.Tensor],
        arguments: Dict[str, Any],
        tile: int,
        config: int,
        buffers: Dict[str, torch.Tensor],
        total_max_padded_tokens: int,
        gemm2_rows: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The catalog op on the same rows with the same tactic (its own routing kernel and buffers): its
        ``(gemm2_output, expanded_idx_to_permuted_idx)``; compare rows gathered through each side's own index.
        ``metadata``, ``buffers`` and the sizes are ignored."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
            fp4_block_scale_moe_runner,
        )

        a = arguments
        out = fp4_block_scale_moe_runner(
            None,
            None,
            hidden_states,
            hidden_states_scale.flatten().view(torch.float8_e4m3fn),
            a["gemm1_weights"],
            a["gemm1_weights_scale"],
            a["gemm1_bias"],
            a["gemm1_alpha"],
            a["gemm1_beta"],
            a["gemm1_clamp_limit"],
            a["gemm2_weights"],
            a["gemm2_weights_scale"],
            a["gemm2_bias"],
            a["output1_scale_scalar"],
            a["output1_scale_gate_scalar"],
            a["output2_scale_scalar"],
            a["num_experts"],
            topk_ids.shape[-1],
            None,
            None,
            a["intermediate_size"],
            a["local_expert_offset"],
            a["local_num_experts"],
            None,
            a["routing_method_type"],
            False,
            a["act_type"],
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=None,
            tune_max_num_tokens=a["tune_max_num_tokens"],
            use_dp=a["use_dp"],
            tactic=[int(tile), int(config)],
        )
        return out[0], out[2]

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        metadata: Sequence[torch.Tensor],
        arguments: Dict[str, Any],
        tile: int,
        config: int,
        buffers: Dict[str, torch.Tensor],
        total_max_padded_tokens: int,
        gemm2_rows: int,
    ) -> None:
        """The glue checks nothing the runner would not: the shapes it is given are the shapes it uses."""
        from ._prerouted import library

        lib = library.library()
        rows = hidden_states.shape[0]
        hidden = hidden_states.shape[1] * 2
        sizes = lib.sizes(
            int(tile),
            int(arguments["act_type"]),
            rows,
            topk_ids.shape[-1],
            hidden,
            int(arguments["intermediate_size"]),
            int(arguments["num_experts"]),
            int(arguments["local_expert_offset"]),
            int(arguments["local_num_experts"]),
            int(config),
        )
        for name, (index, _dtype) in BUFFERS.items():
            assert buffers[name].numel() * buffers[name].element_size() >= sizes[index], (
                f"{name} holds {buffers[name].numel() * buffers[name].element_size()} B, the runner writes up to "
                f"{sizes[index]} B for {rows} rows"
            )
        assert (
            int(total_max_padded_tokens) == max(sizes[1], sizes[2]) and int(gemm2_rows) == sizes[2]
        ), (
            "total_max_padded_tokens / gemm2_rows must be the runner's sizes for this call (the op passes them so)"
        )
        assert hidden_states_scale.numel() == rows * hidden // 16, (
            "the block scales must be the linear [rows, hidden / 16] layout the op checks"
        )
        assert (
            metadata[0].numel() >= rows * topk_ids.shape[-1]
            and metadata[1].numel() >= sizes[3]
            and (metadata[2].numel() >= sizes[4] and metadata[3].numel() >= sizes[4])
        ), "the routing metadata buffers are smaller than the runner reads"
        assert not lib.fine_grained(), (
            "TLLM_USE_FINE_GRAINED_SYNC is on: the op would run the fine-grained runner, this glue the tuned one"
        )


def _run_args(
    lib,
    hidden_states,
    hidden_states_scale,
    topk_ids,
    topk_weights,
    metadata,
    arguments,
    config,
    buffers,
    total_max_padded_tokens,
):
    """The glue's ``RunArgs`` of one call (pointers and shape ints)."""
    a = lib.RunArgs()
    ptr = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
    a.hidden_states, a.hidden_states_scale = (
        hidden_states.data_ptr(),
        hidden_states_scale.data_ptr(),
    )
    a.topk_weights, a.topk_ids = topk_weights.data_ptr(), topk_ids.data_ptr()
    a.gemm1_weights, a.gemm1_weights_scale = (
        ptr(arguments["gemm1_weights"]),
        ptr(arguments["gemm1_weights_scale"]),
    )
    a.gemm2_weights, a.gemm2_weights_scale = (
        ptr(arguments["gemm2_weights"]),
        ptr(arguments["gemm2_weights_scale"]),
    )
    a.gemm1_bias, a.gemm1_alpha = ptr(arguments["gemm1_bias"]), ptr(arguments["gemm1_alpha"])
    a.gemm1_beta, a.gemm1_clamp_limit = (
        ptr(arguments["gemm1_beta"]),
        ptr(arguments["gemm1_clamp_limit"]),
    )
    a.gemm2_bias = ptr(arguments["gemm2_bias"])
    a.output1_scales_scalar = ptr(arguments["output1_scale_scalar"])
    a.output1_scales_gate_scalar = ptr(arguments["output1_scale_gate_scalar"])
    a.output2_scales_scalar = ptr(arguments["output2_scale_scalar"])
    a.expanded_idx_to_permuted_idx, a.permuted_idx_to_token_idx = (
        metadata[0].data_ptr(),
        metadata[1].data_ptr(),
    )
    a.cta_idx_xy_to_batch_idx, a.cta_idx_xy_to_mn_limit = (
        metadata[2].data_ptr(),
        metadata[3].data_ptr(),
    )
    a.num_non_exiting_ctas, a.permuted_idx_size = metadata[4].data_ptr(), metadata[5].data_ptr()
    a.gemm1_output, a.gemm1_output_scale = (
        buffers["gemm1_output"].data_ptr(),
        buffers["gemm1_output_scale"].data_ptr(),
    )
    a.gemm2_output = buffers["gemm2_output"].data_ptr()
    a.bmm1_workspace, a.bmm2_workspace = (
        buffers["bmm1_workspace"].data_ptr(),
        buffers["bmm2_workspace"].data_ptr(),
    )
    a.config = int(config)
    a.num_tokens, a.top_k = int(hidden_states.shape[0]), int(topk_ids.shape[-1])
    a.hidden_size = int(hidden_states.shape[1]) * 2
    a.intermediate_size, a.num_experts = (
        int(arguments["intermediate_size"]),
        int(arguments["num_experts"]),
    )
    a.local_expert_offset, a.local_num_experts = (
        int(arguments["local_expert_offset"]),
        int(arguments["local_num_experts"]),
    )
    a.total_max_padded_tokens, a.device = int(total_max_padded_tokens), torch.cuda.current_device()
    return a


def prerouted_gemm2(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    metadata: Sequence[torch.Tensor],
    arguments: Dict[str, Any],
    tile: int,
    config: int,
    buffers: Dict[str, torch.Tensor],
    total_max_padded_tokens: int,
    gemm2_rows: int,
) -> torch.Tensor:
    """FC2 alone (gen lever ``cute_fc1``): the TRTLLM-Gen FC2 kernel ``PreroutedExperts`` would launch for
    ``(tile, config)``, on the FC1 output the caller already wrote into ``buffers["gemm1_output"]`` /
    ``["gemm1_output_scale"]`` (TRTLLM-Gen's layouts). Same arguments as ``prerouted_experts`` (the glue's ABI 2
    ``dep8_moe_prerouted_run_gemm2``); writes and returns ``gemm2_output`` like it."""
    from ._prerouted import library

    lib = library.library()
    a = _run_args(
        lib,
        hidden_states,
        hidden_states_scale,
        topk_ids,
        topk_weights,
        metadata,
        arguments,
        config,
        buffers,
        total_max_padded_tokens,
    )
    ctx = lib.runner(int(tile), int(arguments["act_type"]))
    rc = lib.lib.dep8_moe_prerouted_run_gemm2(
        ctx, lib.ctypes.byref(a), torch.cuda.current_stream().cuda_stream
    )
    if rc != 0:
        raise RuntimeError("prerouted_gemm2: Gemm2::Runner::run failed (see stderr)")
    return (
        buffers["gemm2_output"]
        .view(torch.bfloat16)[: int(gemm2_rows) * a.hidden_size]
        .view(int(gemm2_rows), -1)
    )


prerouted_experts = PreroutedExperts()
