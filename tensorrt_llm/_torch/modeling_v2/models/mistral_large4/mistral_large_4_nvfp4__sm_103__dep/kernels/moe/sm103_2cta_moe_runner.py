# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SM103a 2-CTA Ultra NVFP4 MoE runners (K=96+K=96+K=64 mixed-K MMA)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
    Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
    Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
)
from tensorrt_llm._torch.utils import ActivationType

from .sm103_2cta_fc1 import Sm103BlockScaledContiguousGatherGroupedGemmKernel
from .sm103_2cta_fc2 import Sm103BlockScaledContiguousGroupedGemmFinalizeFusionKernel


class Sm103Fc1Runner(Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner):
    """2-CTA SM103a gather grouped GEMM + SwiGLU + FP4 quant runner with explicit tactic control."""

    kernel_class = Sm103BlockScaledContiguousGatherGroupedGemmKernel
    kernel_cache = dict()
    tuning_config_cache = dict()

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int,
        tile_size: int = 256,
        scaling_vector_size: int = 16,
        activation_type: ActivationType = ActivationType.Swiglu,
        use_sm103_k96: bool = True,
        weight_evict_first: bool = False,
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tile_size=tile_size,
            scaling_vector_size=scaling_vector_size,
            activation_type=activation_type,
        )
        self.use_sm103_k96 = use_sm103_k96
        self.weight_evict_first_override = weight_evict_first
        self._max_active_clusters_cache: dict[Tuple[int, int], int] = {}

    def _get_max_active_clusters(self, cluster_shape_mn: Tuple[int, int]) -> int:
        val = self._max_active_clusters_cache.get(cluster_shape_mn)
        if val is None:
            hardware_info = cutlass.utils.HardwareInfo()
            val = int(
                hardware_info.get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])
            )
            self._max_active_clusters_cache[cluster_shape_mn] = val
        return val

    def run(
        self,
        inputs: List[torch.Tensor],
        tactic: Tuple[Tuple[int, int], Tuple[int, int], bool],
        *,
        zero_out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        (
            a,
            b,
            a_sf,
            b_sf,
            alpha,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            global_sf,
        ) = inputs

        orig_m, k = a.size(0), a.size(1) * 2
        m = permuted_idx_to_expanded_idx.size(0)
        l, n = b.size(0), b.size(1)  # noqa: E741
        interm_size = n // 2 if self.is_gated else n

        c = torch.empty(m, interm_size // 2, dtype=a.dtype, device=a.device)
        c_sf = torch.empty(
            m * interm_size // self.scaling_vector_size,
            dtype=a_sf.dtype,
            device=a_sf.device,
        )

        a_ptr = make_ptr(
            cutlass.Float4E2M1FN, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )
        b_ptr = make_ptr(
            cutlass.Float4E2M1FN, b.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )
        a_sf_ptr = make_ptr(
            cutlass.Float8E4M3FN, a_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        b_sf_ptr = make_ptr(
            cutlass.Float8E4M3FN, b_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        alpha_ptr = make_ptr(cutlass.Float32, alpha.data_ptr(), cute.AddressSpace.gmem)
        c_ptr = make_ptr(
            cutlass.Float4E2M1FN, c.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )
        c_sf_ptr = make_ptr(
            cutlass.Float8E4M3FN, c_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        tile_idx_to_group_idx_ptr = make_ptr(
            cutlass.Int32, tile_idx_to_group_idx.data_ptr(), cute.AddressSpace.gmem
        )
        tile_idx_to_mn_limit_ptr = make_ptr(
            cutlass.Int32, tile_idx_to_mn_limit.data_ptr(), cute.AddressSpace.gmem
        )
        permuted_idx_to_expanded_idx_ptr = make_ptr(
            cutlass.Int32, permuted_idx_to_expanded_idx.data_ptr(), cute.AddressSpace.gmem
        )
        num_non_exiting_tiles_ptr = make_ptr(
            cutlass.Int32, num_non_exiting_tiles.data_ptr(), cute.AddressSpace.gmem
        )
        global_sf_ptr = make_ptr(cutlass.Float32, global_sf.data_ptr(), cute.AddressSpace.gmem)

        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        mma_tiler_mn, cluster_shape_mn, raster_along_m = tactic
        if (
            not self.__class__.kernel_class.is_valid_mma_tiler_and_cluster_shape(
                mma_tiler_mn, cluster_shape_mn
            )
            or mma_tiler_mn[0] != self.tile_size
        ):
            raise ValueError(
                f"Invalid tactic for {self.__class__.kernel_class.__name__}: "
                f"mma_tiler_mn={mma_tiler_mn}, cluster_shape_mn={cluster_shape_mn}, "
                f"tile_size={self.tile_size}"
            )
        zero_fill = zero_out is not None
        zero_kwargs = {}
        if zero_fill:
            zero_kwargs = dict(
                zero_addr=cutlass.Int64(zero_out.data_ptr()),
                zero_bytes=cutlass.Int64(zero_out.numel() * zero_out.element_size()),
            )

        max_active_clusters = self._get_max_active_clusters(cluster_shape_mn)
        cache_key = (
            self.scaling_vector_size,
            self.tile_size,
            self.top_k,
            self.num_local_experts,
            max_active_clusters,
            mma_tiler_mn,
            cluster_shape_mn,
            raster_along_m,
            self.activation_type,
            self.weight_evict_first_override,
            self.use_sm103_k96,
            zero_fill,
        )
        if cache_key not in self.__class__.kernel_cache:
            gemm = self.__class__.kernel_class(
                sf_vec_size=self.scaling_vector_size,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                vectorized_f32=True,
                topk=self.top_k,
                raster_along_m=raster_along_m,
                activation_type=self.activation_type,
                swiglu_limit=self.swiglu_limit_scalar,
                use_expert_counts=False,
                num_local_experts=self.num_local_experts,
                zero_fill=zero_fill,
                weight_evict_first=self.weight_evict_first_override,
                use_sm103_k96=self.use_sm103_k96,
            )
            compile_args = [
                a_ptr,
                b_ptr,
                a_sf_ptr,
                b_sf_ptr,
                c_ptr,
                c_sf_ptr,
                alpha_ptr,
                tile_idx_to_group_idx_ptr,
                tile_idx_to_mn_limit_ptr,
                permuted_idx_to_expanded_idx_ptr,
                num_non_exiting_tiles_ptr,
                global_sf_ptr,
                orig_m,
                m,
                n,
                k,
                l,
                0,
            ]
            compiled = cute.compile(
                gemm.wrapper,
                *compile_args,
                tile_size=self.tile_size,
                scaling_vector_size=self.scaling_vector_size,
                max_active_clusters=max_active_clusters,
                stream=stream,
                **zero_kwargs,
            )
            self.__class__.kernel_cache[cache_key] = compiled
        else:
            compiled = self.__class__.kernel_cache[cache_key]

        exec_args = [
            a_ptr,
            b_ptr,
            a_sf_ptr,
            b_sf_ptr,
            c_ptr,
            c_sf_ptr,
            alpha_ptr,
            tile_idx_to_group_idx_ptr,
            tile_idx_to_mn_limit_ptr,
            permuted_idx_to_expanded_idx_ptr,
            num_non_exiting_tiles_ptr,
            global_sf_ptr,
            orig_m,
            m,
            n,
            k,
            l,
            0,
        ]
        compiled(*exec_args, stream=stream, **zero_kwargs)
        return c, c_sf


class Sm103Fc2Runner(Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner):
    """2-CTA SM103a grouped GEMM + finalize fusion runner with explicit tactic control."""

    kernel_class = Sm103BlockScaledContiguousGroupedGemmFinalizeFusionKernel
    kernel_cache = dict()
    tuning_config_cache = dict()

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int,
        tile_size: int = 256,
        output_dtype: torch.dtype = torch.bfloat16,
        scaling_vector_size: int = 16,
        use_sm103_k96: bool = True,
        weight_evict_first: bool = False,
    ):
        super().__init__(
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tile_size=tile_size,
            output_dtype=output_dtype,
            scaling_vector_size=scaling_vector_size,
            weights_evict_first=weight_evict_first,
        )
        self.use_sm103_k96 = use_sm103_k96
        self.weight_evict_first_override = weight_evict_first
        self._max_active_clusters_cache: dict[Tuple[int, int], int] = {}

    def _get_max_active_clusters(self, cluster_shape_mn: Tuple[int, int]) -> int:
        val = self._max_active_clusters_cache.get(cluster_shape_mn)
        if val is None:
            hardware_info = cutlass.utils.HardwareInfo()
            val = int(
                hardware_info.get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])
            )
            self._max_active_clusters_cache[cluster_shape_mn] = val
        return val

    def run(
        self,
        inputs: List[torch.Tensor],
        tactic: Tuple[Tuple[int, int], Tuple[int, int], bool],
    ) -> torch.Tensor:
        (
            a,
            b,
            a_sf,
            b_sf,
            alpha,
            c,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            token_final_scales,
        ) = inputs

        m, k = a.size(0), a.size(1) * 2
        l, n = b.size(0), b.size(1)  # noqa: E741
        num_tokens = c.size(0)

        a_ptr = make_ptr(
            cutlass.Float4E2M1FN, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )
        b_ptr = make_ptr(
            cutlass.Float4E2M1FN, b.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )
        a_sf_ptr = make_ptr(
            cutlass.Float8E4M3FN, a_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        b_sf_ptr = make_ptr(
            cutlass.Float8E4M3FN, b_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        )
        alpha_ptr = make_ptr(cutlass.Float32, alpha.data_ptr(), cute.AddressSpace.gmem)
        tile_idx_to_group_idx_ptr = make_ptr(
            cutlass.Int32, tile_idx_to_group_idx.data_ptr(), cute.AddressSpace.gmem
        )
        tile_idx_to_mn_limit_ptr = make_ptr(
            cutlass.Int32, tile_idx_to_mn_limit.data_ptr(), cute.AddressSpace.gmem
        )
        permuted_idx_to_expanded_idx_ptr = make_ptr(
            cutlass.Int32, permuted_idx_to_expanded_idx.data_ptr(), cute.AddressSpace.gmem
        )
        num_non_exiting_tiles_ptr = make_ptr(
            cutlass.Int32, num_non_exiting_tiles.data_ptr(), cute.AddressSpace.gmem
        )
        token_final_scales_ptr = make_ptr(
            cutlass.Float32, token_final_scales.data_ptr(), cute.AddressSpace.gmem
        )
        c_ptr = make_ptr(cutlass.BFloat16, c.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        mma_tiler_mn, cluster_shape_mn, raster_along_m = tactic
        if (
            not self.__class__.kernel_class.is_valid_mma_tiler_and_cluster_shape(
                mma_tiler_mn, cluster_shape_mn
            )
            or mma_tiler_mn[0] != self.tile_size
        ):
            raise ValueError(
                f"Invalid tactic for {self.__class__.kernel_class.__name__}: "
                f"mma_tiler_mn={mma_tiler_mn}, cluster_shape_mn={cluster_shape_mn}, "
                f"tile_size={self.tile_size}"
            )

        max_active_clusters = self._get_max_active_clusters(cluster_shape_mn)
        cache_key = (
            self.scaling_vector_size,
            self.tile_size,
            self.top_k,
            self.num_local_experts,
            max_active_clusters,
            mma_tiler_mn,
            cluster_shape_mn,
            raster_along_m,
            self.weight_evict_first_override,
            self.use_sm103_k96,
        )
        if cache_key not in self.__class__.kernel_cache:
            gemm = self.__class__.kernel_class(
                sf_vec_size=self.scaling_vector_size,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                raster_along_m=raster_along_m,
                use_expert_counts=False,
                num_local_experts=self.num_local_experts,
                weight_evict_first=self.weight_evict_first_override,
                use_sm103_k96=self.use_sm103_k96,
            )
            compile_args = [
                a_ptr,
                b_ptr,
                a_sf_ptr,
                b_sf_ptr,
                c_ptr,
                alpha_ptr,
                tile_idx_to_group_idx_ptr,
                tile_idx_to_mn_limit_ptr,
                permuted_idx_to_expanded_idx_ptr,
                num_non_exiting_tiles_ptr,
                token_final_scales_ptr,
                m,
                n,
                k,
                l,
                num_tokens,
                self.top_k,
                0,
            ]
            compiled = cute.compile(
                gemm.wrapper,
                *compile_args,
                tile_size=self.tile_size,
                scaling_vector_size=self.scaling_vector_size,
                max_active_clusters=max_active_clusters,
                stream=stream,
            )
            self.__class__.kernel_cache[cache_key] = compiled
        else:
            compiled = self.__class__.kernel_cache[cache_key]

        exec_args = [
            a_ptr,
            b_ptr,
            a_sf_ptr,
            b_sf_ptr,
            c_ptr,
            alpha_ptr,
            tile_idx_to_group_idx_ptr,
            tile_idx_to_mn_limit_ptr,
            permuted_idx_to_expanded_idx_ptr,
            num_non_exiting_tiles_ptr,
            token_final_scales_ptr,
            m,
            n,
            k,
            l,
            num_tokens,
            self.top_k,
            0,
        ]
        compiled(*exec_args, stream=stream)
        return c


_DEFAULT_FC1_TACTIC: Tuple[Tuple[int, int], Tuple[int, int], bool] = ((256, 256), (2, 1), False)
_DEFAULT_FC2_TACTIC: Tuple[Tuple[int, int], Tuple[int, int], bool] = ((256, 256), (2, 1), False)
_DEFAULT_TILE_SIZE = 256
_NVFP4_SF_VEC = 16


class Sm103UltraMoeExecutor:
    """Chunked 2-CTA SM103a Ultra NVFP4 MoE executor for disaggregated context workers."""

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        local_experts: int,
        expert_offset: int,
        *,
        tile_size: int = _DEFAULT_TILE_SIZE,
        fc1_tactic: Tuple[Tuple[int, int], Tuple[int, int], bool] = _DEFAULT_FC1_TACTIC,
        fc2_tactic: Tuple[Tuple[int, int], Tuple[int, int], bool] = _DEFAULT_FC2_TACTIC,
        use_sm103_k96: bool = True,
        weight_evict_first: bool = False,
    ) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.local_experts = local_experts
        self.expert_offset = expert_offset
        self.tile_size = tile_size
        self.fc1_tactic = fc1_tactic
        self.fc2_tactic = fc2_tactic
        self.fc1_runner = Sm103Fc1Runner(
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=local_experts,
            local_expert_offset=expert_offset,
            tile_size=tile_size,
            use_sm103_k96=use_sm103_k96,
            weight_evict_first=weight_evict_first,
        )
        self.fc2_runner = Sm103Fc2Runner(
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=local_experts,
            local_expert_offset=expert_offset,
            tile_size=tile_size,
            use_sm103_k96=use_sm103_k96,
            weight_evict_first=weight_evict_first,
        )

    def warmup(self, device: torch.device, hidden: int, moe_inter: int) -> None:
        """JIT-compile FC1 and FC2 kernels once at load using tiny dummy buffers."""
        rows = self.tile_size
        codes = torch.zeros((rows, hidden // 2), dtype=torch.uint8, device=device)
        scales = torch.zeros((rows * (hidden // _NVFP4_SF_VEC),), dtype=torch.uint8, device=device)
        ids = torch.full((rows, self.top_k), self.expert_offset, dtype=torch.int32, device=device)
        weights = torch.full(
            (rows, self.top_k), 1.0 / self.top_k, dtype=torch.bfloat16, device=device
        )
        fc1_w = torch.zeros(
            (self.local_experts, 2 * moe_inter, hidden // 2), dtype=torch.uint8, device=device
        )
        fc1_s = torch.zeros(
            (self.local_experts, 2 * moe_inter, hidden // _NVFP4_SF_VEC),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        fc2_w = torch.zeros(
            (self.local_experts, hidden, moe_inter // 2), dtype=torch.uint8, device=device
        )
        fc2_s = torch.zeros(
            (self.local_experts, hidden, moe_inter // _NVFP4_SF_VEC),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        ones_e = torch.ones((self.local_experts,), dtype=torch.float32, device=device)
        ones_1 = torch.ones((1,), dtype=torch.float32, device=device)
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        self.run(
            codes,
            scales,
            ids,
            weights,
            fc1_w,
            fc1_s,
            fc2_w,
            fc2_s,
            ones_e,
            ones_1,
            ones_e,
            out=out,
            call_tokens=rows,
        )
        torch.cuda.synchronize(device)

    def run(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        fc1_w: torch.Tensor,
        fc1_s: torch.Tensor,
        fc2_w: torch.Tensor,
        fc2_s: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_input_scale: torch.Tensor,
        fc2_alpha: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        call_tokens: int = 65536,
    ) -> torch.Tensor:
        """Execute chunked Gather+FC1+SwiGLU+FP4 and FC2+Finalize into ``out``."""
        total = codes.shape[0]
        hidden = codes.shape[1] * 2
        sf_row = hidden // _NVFP4_SF_VEC
        routed_all = codes.new_empty((total, hidden), dtype=torch.bfloat16) if out is None else out
        w31_fp4 = fc1_w.view(torch.float4_e2m1fn_x2)
        s31_u8 = fc1_s.view(torch.uint8)
        w2_fp4 = fc2_w.view(torch.float4_e2m1fn_x2)
        s2_u8 = fc2_s.view(torch.uint8)
        scales_2d = scales.view(total, sf_row)

        for lo in range(0, total, call_tokens):
            hi = min(lo + call_tokens, total)
            ids_c = ids[lo:hi]
            ids_clean = torch.where(ids_c < 0, self.num_experts, ids_c)
            w_c = weights[lo:hi]
            w_f32 = w_c if w_c.dtype == torch.float32 else w_c.to(torch.float32)
            out_c = routed_all[lo:hi]

            (
                t_exp,
                t_lim,
                e2p,
                p2e,
                tot_pad,
                n_tiles,
            ) = torch.ops.trtllm.moe_sort(
                token_selected_experts=ids_clean,
                token_final_scales=w_f32,
                num_experts=self.num_experts,
                top_k=self.top_k,
                local_expert_offset=self.expert_offset,
                local_num_experts=self.local_experts,
                tile_tokens_dim=self.tile_size,
            )
            if p2e.size(0) == 0:
                out_c.zero_()
                del t_exp, t_lim, e2p, p2e, tot_pad, n_tiles, ids_clean, w_f32
                continue
            c1, c1_sf = self.fc1_runner.run(
                [
                    codes[lo:hi].view(torch.float4_e2m1fn_x2),
                    w31_fp4,
                    scales_2d[lo:hi],
                    s31_u8,
                    fc1_alpha,
                    t_exp,
                    t_lim,
                    p2e,
                    n_tiles,
                    fc2_input_scale,
                ],
                self.fc1_tactic,
                zero_out=out_c,
            )
            self.fc2_runner.run(
                [
                    c1,
                    w2_fp4,
                    c1_sf,
                    s2_u8,
                    fc2_alpha,
                    out_c,
                    t_exp,
                    t_lim,
                    p2e,
                    n_tiles,
                    w_f32,
                ],
                self.fc2_tactic,
            )
            del c1, c1_sf, t_exp, t_lim, e2p, p2e, tot_pad, n_tiles, ids_clean, w_f32
        return routed_all
