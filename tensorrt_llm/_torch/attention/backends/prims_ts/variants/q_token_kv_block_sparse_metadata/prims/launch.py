# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Host-side TMA descriptor setup and launch dispatch for NVFP4 QToken-KvBlock-Sparse prims kernels."""

from __future__ import annotations

import math

import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cuda.bindings import driver as cuda_drv
from cutlass import Float32, Int32, Int64

from ....device.tensor_map import (
    create_tensor_map_tiled,
    create_tensor_map_tiled_from_view,
)
from .config import Nvfp4PrimsConfig
from .nvfp4_tcgen05_kernel import q_token_kv_block_nvfp4_tcgen05_kernel


@cute.jit
def launch_nvfp4_prims(
    q: cute.Tensor,
    k_cache: cute.Tensor,
    v_cache: cute.Tensor,
    k_sf_cache: cute.Tensor,
    v_sf_cache: cute.Tensor,
    out: cute.Tensor,
    seq_lens_kv: cute.Tensor,
    cu_seqlens_q: cute.Tensor,
    block_table: cute.Tensor,
    memberships: cute.Tensor,
    partial_o: cute.Tensor,
    partial_stats: cute.Tensor,
    split_kv_counter: cute.Tensor,
    num_physical_kv_pages: Int64,
    softmax_scale: Float32,
    output_scale: Float32,
    direct_q1_inputs: tuple,
    stream: cuda_drv.CUstream,
    prims_cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
    runtime_splits: Int32,
    runtime_q_cap_rows: Int32,
    runtime_max_kv_len: Int32,
) -> None:
    """Build Q and K/V TMA descriptors and enqueue ``q_token_kv_block_nvfp4_tcgen05_kernel``."""
    num_routes = Int32(cute.size(seq_lens_kv))
    total_q_tokens = Int32(q.shape[0])
    h_q = Int32(prims_cfg.heads_q_per_kv * prims_cfg.num_kv_heads)
    h_k = Int32(prims_cfg.num_kv_heads)

    # --- Q TMA Descriptor: [D=256, Hq, total_q_tokens] BF16 SW128 ---
    q_view = cute.make_tensor(
        q.iterator,
        cute.make_layout(
            (Int32(256), h_q, total_q_tokens), stride=(1, Int32(256), h_q * Int32(256))
        ),
    )
    tma_desc_q = create_tensor_map_tiled_from_view(
        q_view,
        box_dims=(64, prims_cfg.heads_q_per_kv, prims_cfg.q_tma_tokens),
        stride_order=(0, 1, 2),
        swizzle=cuda.TensorMapSwizzle.s128b,
    )

    # --- K / V / Scale TMA Descriptors ---
    kv_l2_promo = cuda.TensorMapL2Promotion.none
    frag_rows = Int32(
        num_physical_kv_pages
        * Int64(prims_cfg.subpages_per_page * prims_cfg.num_kv_heads)
    )
    total_toks_i32 = Int32(num_physical_kv_pages * Int64(prims_cfg.storage_page_size))
    if cutlass.const_expr(prims_cfg.is_nhd_kv):
        if cutlass.const_expr(prims_cfg.interleaved_kv):
            # NHD rows: [36 Int32 (144 B), H_kv, total_tokens], box=[36, 1, 4] = 576 B (1 fragment)
            tma_desc_k = create_tensor_map_tiled(
                global_address=k_cache.iterator.toint(),
                dtype=Int32,
                global_dims=[36, h_k, total_toks_i32],
                global_strides=[Int64(9), Int64(9 * prims_cfg.num_kv_heads)],
                box_dims=[36, 1, 4],
                swizzle=cuda.TensorMapSwizzle.none,
                l2_promotion=kv_l2_promo,
            )
            tma_desc_v = create_tensor_map_tiled(
                global_address=v_cache.iterator.toint(),
                dtype=Int32,
                global_dims=[36, h_k, total_toks_i32],
                global_strides=[Int64(9), Int64(9 * prims_cfg.num_kv_heads)],
                box_dims=[36, 1, 4],
                swizzle=cuda.TensorMapSwizzle.none,
                l2_promotion=kv_l2_promo,
            )
            tma_desc_k_sf = tma_desc_k
            tma_desc_v_sf = tma_desc_v
        else:
            # NHD sep: payload [32 Int32 (128 B), H_kv, total_tokens], scales [4 Int32 (16 B), H_kv, total_tokens]
            tma_desc_k = create_tensor_map_tiled(
                global_address=k_cache.iterator.toint(),
                dtype=Int32,
                global_dims=[32, h_k, total_toks_i32],
                global_strides=[Int64(8), Int64(8 * prims_cfg.num_kv_heads)],
                box_dims=[32, 1, 4],
                swizzle=cuda.TensorMapSwizzle.none,
                l2_promotion=kv_l2_promo,
            )
            tma_desc_v = create_tensor_map_tiled(
                global_address=v_cache.iterator.toint(),
                dtype=Int32,
                global_dims=[32, h_k, total_toks_i32],
                global_strides=[Int64(8), Int64(8 * prims_cfg.num_kv_heads)],
                box_dims=[32, 1, 4],
                swizzle=cuda.TensorMapSwizzle.none,
                l2_promotion=kv_l2_promo,
            )
            # NHD sep scales load via warp-wide 16-byte ld.global -> 16-byte st.shared in Warps 13 & 14.
            tma_desc_k_sf = tma_desc_k
            tma_desc_v_sf = tma_desc_v
    elif cutlass.const_expr(prims_cfg.interleaved_kv):
        # 576 B/fragment = 144 Int32 words; 2D gather4 map
        tma_desc_k = create_tensor_map_tiled(
            global_address=k_cache.iterator.toint(),
            dtype=Int32,
            global_dims=[144, frag_rows],
            global_strides=[36],
            box_dims=[144, 1],
            swizzle=cuda.TensorMapSwizzle.none,
            l2_promotion=kv_l2_promo,
        )
        tma_desc_v = create_tensor_map_tiled(
            global_address=v_cache.iterator.toint(),
            dtype=Int32,
            global_dims=[144, frag_rows],
            global_strides=[36],
            box_dims=[144, 1],
            swizzle=cuda.TensorMapSwizzle.none,
            l2_promotion=kv_l2_promo,
        )
        tma_desc_k_sf = tma_desc_k
        tma_desc_v_sf = tma_desc_v
    else:
        # 2D gather4 for BOTH payload (512 B = 128 Int32) and scales (64 B = 16 Int32)!
        tma_desc_k = create_tensor_map_tiled(
            global_address=k_cache.iterator.toint(),
            dtype=Int32,
            global_dims=[128, frag_rows],
            global_strides=[32],
            box_dims=[128, 1],
            swizzle=cuda.TensorMapSwizzle.none,
            l2_promotion=kv_l2_promo,
        )
        tma_desc_v = create_tensor_map_tiled(
            global_address=v_cache.iterator.toint(),
            dtype=Int32,
            global_dims=[128, frag_rows],
            global_strides=[32],
            box_dims=[128, 1],
            swizzle=cuda.TensorMapSwizzle.none,
            l2_promotion=kv_l2_promo,
        )
        tma_desc_k_sf = create_tensor_map_tiled(
            global_address=k_sf_cache.iterator.toint(),
            dtype=Int32,
            global_dims=[16, frag_rows],
            global_strides=[4],
            box_dims=[16, 1],
            swizzle=cuda.TensorMapSwizzle.none,
            l2_promotion=kv_l2_promo,
        )
        tma_desc_v_sf = create_tensor_map_tiled(
            global_address=v_sf_cache.iterator.toint(),
            dtype=Int32,
            global_dims=[16, frag_rows],
            global_strides=[4],
            box_dims=[16, 1],
            swizzle=cuda.TensorMapSwizzle.none,
            l2_promotion=kv_l2_promo,
        )

    # Direct Q1 pointers (or dummy pointers when grouped)
    null_i32 = cute.make_ptr(Int32, 0, mem_space=cutlass.AddressSpace.gmem)
    if cutlass.const_expr(prims_cfg.is_direct_q1):
        q1_block_ids = direct_q1_inputs[0]
        q1_block_table = direct_q1_inputs[1]
        q1_t2r = direct_q1_inputs[2]
        q1_pos = direct_q1_inputs[3]
        g_q1_block_ids = q1_block_ids.iterator
        q1_block_ids_stride = Int64(q1_block_ids.stride[0])
        q1_num_rows = Int32(q1_block_ids.shape[0])
        q1_block_topk = Int32(q1_block_ids.shape[-1])
        g_q1_block_table = q1_block_table.iterator
        q1_block_table_stride = Int64(q1_block_table.stride[0])
        q1_block_table_rows = Int32(q1_block_table.shape[0])
        q1_block_table_width = Int32(q1_block_table.shape[1])
        if cutlass.const_expr(prims_cfg.is_fixed_q1):
            g_q1_t2r = null_i32
        else:
            g_q1_t2r = q1_t2r.iterator
        g_q1_pos = q1_pos.iterator
        q1_pos_len = Int32(q1_pos.shape[0])
        q1_model_len = Int32(direct_q1_inputs[4])
        q1_fixed_query_len = Int32(direct_q1_inputs[6])
    else:
        g_q1_block_ids = null_i32
        q1_block_ids_stride = Int64(0)
        q1_num_rows = Int32(0)
        q1_block_topk = Int32(0)
        g_q1_block_table = null_i32
        q1_block_table_stride = Int64(0)
        q1_block_table_rows = Int32(0)
        q1_block_table_width = Int32(0)
        g_q1_t2r = null_i32
        g_q1_pos = null_i32
        q1_pos_len = Int32(0)
        q1_model_len = Int32(0)
        q1_fixed_query_len = Int32(0)

    softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))
    grid_x = runtime_splits if prims_cfg.use_split_kv else Int32(1)
    common_args = (
        tma_desc_q,
        tma_desc_k,
        tma_desc_v,
        tma_desc_k_sf,
        tma_desc_v_sf,
        k_sf_cache.iterator,
        v_sf_cache.iterator,
        out.iterator,
        partial_o.iterator,
        partial_stats.iterator,
        split_kv_counter.iterator,
        seq_lens_kv.iterator,
        cu_seqlens_q.iterator,
        block_table.iterator,
        Int64(block_table.stride[0]),
        memberships.iterator,
        Int32(memberships.stride[0]),
        g_q1_block_ids,
        q1_block_ids_stride,
        q1_num_rows,
        q1_block_topk,
        g_q1_block_table,
        q1_block_table_stride,
        q1_block_table_rows,
        q1_block_table_width,
        g_q1_t2r,
        g_q1_pos,
        q1_pos_len,
        q1_model_len,
        q1_fixed_query_len,
        softmax_scale_log2,
        output_scale,
        num_routes,
        runtime_q_cap_rows,
    )
    if cutlass.const_expr(
        prims_cfg.use_persistent
        and (not prims_cfg.use_split_kv)
        and (not prims_cfg.is_direct_q1)
        and (prims_cfg.tile_q in (64, 128))
    ):
        from dataclasses import replace

        total_logical = num_routes * h_k
        tail_rem = total_logical % Int32(prims_cfg.sm_count)
        if (
            (total_logical >= Int32(400))
            & ((total_logical + Int32(64)) <= Int32(65535))
            & (runtime_max_kv_len > Int32(4096))
            & (tail_rem > Int32(0))
            & (tail_rem <= Int32(prims_cfg.sm_count - 64))
        ):
            tail_n = Int32(64)
            tail_unsplit_n = total_logical - tail_n
            ts_cfg = replace(prims_cfg, enable_tail_split=True)
            q_token_kv_block_nvfp4_tcgen05_kernel(
                *common_args, tail_unsplit_n, Int32(1), ts_cfg
            ).launch(
                grid=(Int32(1), Int32(1), tail_unsplit_n + tail_n + tail_n),
                block=[512, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=prims_cfg.use_pdl,
            )
        else:
            q_token_kv_block_nvfp4_tcgen05_kernel(
                *common_args, Int32(0), Int32(1), prims_cfg
            ).launch(
                grid=(grid_x, h_k, num_routes),
                block=[512, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=prims_cfg.use_pdl,
            )
    elif cutlass.const_expr(prims_cfg.use_split_kv and (not prims_cfg.use_persistent)):
        from dataclasses import replace

        can_cluster = (runtime_splits >= Int32(2)) & (
            (runtime_splits <= Int32(8))
            | (cutlass.Boolean(prims_cfg.is_direct_q1) & (runtime_splits == Int32(16)))
        )
        if cutlass.const_expr(len(partial_o.shape) == 3):
            partial_slots = Int32(partial_o.shape[0])
        else:
            partial_slots = (
                Int32(partial_o.shape[0])
                * Int32(partial_o.shape[1])
                * Int32(partial_o.shape[2])
            )
        wf_budget = cute.math.min(Int32(prims_cfg.sm_count), partial_slots) // h_k
        if cutlass.const_expr(
            prims_cfg.interleaved_kv and (not prims_cfg.is_direct_q1)
        ) and (
            (num_routes * h_k == Int32(64))
            & (runtime_max_kv_len > Int32(2048))
            & (wf_budget >= num_routes)
        ):
            wf_cfg = replace(
                prims_cfg, enable_adaptive_wf=True, use_cluster_dsmem=False
            )
            q_token_kv_block_nvfp4_tcgen05_kernel(
                *common_args, wf_budget, runtime_splits, wf_cfg
            ).launch(
                grid=(Int32(1), h_k, wf_budget),
                block=[512, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=prims_cfg.use_pdl,
            )
        elif can_cluster:
            dsmem_cfg = replace(prims_cfg, use_cluster_dsmem=True)
            q_token_kv_block_nvfp4_tcgen05_kernel(
                *common_args, Int32(0), runtime_splits, dsmem_cfg
            ).launch(
                grid=(runtime_splits, h_k, num_routes),
                block=[512, 1, 1],
                cluster=(runtime_splits, Int32(1), Int32(1)),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=prims_cfg.use_pdl,
            )
        else:
            l2_cfg = replace(prims_cfg, use_cluster_dsmem=False)
            q_token_kv_block_nvfp4_tcgen05_kernel(
                *common_args, Int32(0), runtime_splits, l2_cfg
            ).launch(
                grid=(runtime_splits, h_k, num_routes),
                block=[512, 1, 1],
                cluster=[1, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=prims_cfg.use_pdl,
            )
    else:
        q_token_kv_block_nvfp4_tcgen05_kernel(
            *common_args, Int32(0), Int32(1), prims_cfg
        ).launch(
            grid=(grid_x, h_k, num_routes),
            block=[512, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=prims_cfg.use_pdl,
        )
