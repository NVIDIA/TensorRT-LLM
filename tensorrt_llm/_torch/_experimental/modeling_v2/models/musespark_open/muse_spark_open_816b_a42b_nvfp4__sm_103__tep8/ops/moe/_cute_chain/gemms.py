# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launches of the chained FC1 / FC2 (``fc1.py`` / ``fc2.py``): what the image's CuteDSL runners
(``Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(trtllm_gen_gated_layout)``,
``Sm100BlockScaledContiguousGroupedGemmRunner(trtllm_gen_n_shuffle)``) do in ``forward``, at one tactic, plus the
128-row-block words of the hand-off.

FC1 triggers the dependent launch once every CTA runs and counts each finished N-tile in its 128-row block's word;
FC2 skips the grid dependency wait and starts a tile's loads once that word holds all FC1 N-tiles. So FC2's CTAs take
the SMs FC1's CTAs leave, while FC1 still runs its last tiles. Deadlock-free: FC2 launches only after every FC1 CTA
has started (programmatic launch), and FC1 never waits for FC2. The words return to zero within each call (the last
FC2 tile of a block resets them), so every launch must run FC1 and FC2 as a pair, over the same tables.
"""

from __future__ import annotations

import math

import torch

TILE = 128
#: words of one call: [0, CHAIN_MAX_TILES) per-block FC1 counts, then as many per-block FC2 counts
CHAIN_MAX_TILES = 1024


class ChainedGemms:
    """FC1 + FC2 over ``window`` stack rows, MMA 128 x 128, one-CTA clusters."""

    def __init__(self, window: int, hidden: int, intermediate: int, device: torch.device):
        import cutlass

        from .fc1 import BlockScaledContiguousGatherGroupedGemmKernel as _Fc1
        from .fc2 import Sm100BlockScaledContiguousGroupedGemmKernel as _Fc2

        assert (
            _Fc1.chain_fc1_tiles == 2 * intermediate // TILE
            and _Fc2.chain_fc2_tiles == hidden // TILE
        )
        assert _Fc2.chain_done_offset == 4 * CHAIN_MAX_TILES
        self.window, self.hidden, self.intermediate = int(window), int(hidden), int(intermediate)
        self.words = torch.zeros(2 * CHAIN_MAX_TILES, dtype=torch.int32, device=device)
        self._k1 = _Fc1
        self._k2 = _Fc2
        self._c1 = self._c2 = None
        self._clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1)

    @staticmethod
    def _ptrs(*specs):
        import cutlass
        import cutlass.cute as cute

        from tensorrt_llm._torch.cute_dsl_kernels.blackwell.utils import make_ptr

        kinds = {
            "f4": (cutlass.Float4E2M1FN, 32),
            "sf": (cutlass.Float8E4M3FN, 16),
            "f32": (cutlass.Float32, None),
            "i32": (cutlass.Int32, None),
            "bf16": (cutlass.BFloat16, 16),
        }
        out = []
        for kind, t in specs:
            dt, align = kinds[kind]
            if align is None:
                out.append(make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem))
            else:
                out.append(make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align))
        return out

    def fc1(
        self, a, w1, a_sf, w1_sf, alpha_gate, alpha_out, c2b, c2m, p2t, nnc, global_sf, c, c_sf
    ):
        """FC1 rows ``[m, intermediate / 2]`` E2M1 into ``c`` and their scales into ``c_sf`` (``m = p2t.numel()``).
        ``alpha_gate`` / ``alpha_out``: the per-expert gate and output scales (fc31_alpha / fc31_scale_c), read in
        place."""
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute

        from tensorrt_llm._torch.utils import ActivationType

        orig_m, k = a.size(0), a.size(1) * 2
        m, n, l = p2t.size(0), w1.size(1), w1.size(0)  # noqa: E741
        assert (
            m % TILE == 0
            and c2b.numel() == m // TILE
            and l == self.window
            and n == 2 * self.intermediate
        )
        delta = alpha_out.data_ptr() - alpha_gate.data_ptr()
        assert delta % 4 == 0 and alpha_gate.is_contiguous() and alpha_out.is_contiguous()
        ptrs = self._ptrs(
            ("f4", a),
            ("f4", w1),
            ("sf", a_sf),
            ("sf", w1_sf),
            ("f4", c),
            ("sf", c_sf),
            ("f32", alpha_gate),
            ("i32", c2b),
            ("i32", c2m),
            ("i32", p2t),
            ("i32", nnc),
            ("f32", global_sf),
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        args = (*ptrs, orig_m, m, n, k, l, 0, self.words.data_ptr(), delta // 4)
        if self._c1 is None:
            gemm = self._k1(
                sf_vec_size=16,
                mma_tiler_mn=(TILE, 128),
                cluster_shape_mn=(1, 1),
                vectorized_f32=True,
                topk=1,
                raster_along_m=False,
                activation_type=ActivationType.Swiglu,
                swiglu_limit=math.inf,
                use_expert_counts=False,
                num_local_experts=l,
                situ_beta=None,
                situ_linear_beta=None,
                trtllm_gen_gated_layout=True,
            )
            self._c1 = cute.compile(
                gemm.wrapper,
                *args,
                tile_size=TILE,
                scaling_vector_size=16,
                max_active_clusters=self._clusters,
                stream=stream,
                activation_type=ActivationType.Swiglu,
            )
        self._c1(*args, stream=stream)

    def fc2(self, c, w2, c_sf, w2_sf, alpha, c2b, nnc):
        """FC2 rows ``[m, hidden]`` BF16 (a fresh tensor)."""
        import cuda.bindings.driver as cuda
        import cutlass.cute as cute

        m, k = c.size(0), c.size(1) * 2
        l, n = w2.size(0), w2.size(1)  # noqa: E741
        assert (
            m % TILE == 0
            and c2b.numel() == m // TILE
            and n == self.hidden
            and k == self.intermediate
        )
        out = torch.empty(m, n, dtype=torch.bfloat16, device=c.device)
        ptrs = self._ptrs(
            ("f4", c),
            ("f4", w2),
            ("sf", c_sf),
            ("sf", w2_sf),
            ("bf16", out),
            ("f32", alpha),
            ("i32", c2b),
            ("i32", nnc),
        )
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        args = (*ptrs, m, n, k, l, self.words.data_ptr())
        if self._c2 is None:
            gemm = self._k2(
                sf_vec_size=16,
                mma_tiler_mn=(TILE, 128),
                cluster_shape_mn=(1, 1),
                trtllm_gen_n_shuffle=True,
            )
            self._c2 = cute.compile(
                gemm.wrapper,
                *args,
                tile_size=TILE,
                scaling_vector_size=16,
                max_active_clusters=self._clusters,
                stream=stream,
            )
        self._c2(*args, stream=stream)
        return out
