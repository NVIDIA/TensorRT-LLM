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

"""Kimi K3.1 Pro helix8 DSA sparse MLA decode through the production ``mla_generate``.

``chain()`` calls ``mla_generate(L, i, x, st, rt)`` of
``tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__helix8/modeling.py``
on each of the 8 helix CP ranks, as ``DecodeTarget.forward`` calls it for an MLA layer: the fused
``[q_a | kv_a]`` projection and norms, q_b, the DSA indexer keys / queries / weights, the
index-key insert, the key-sharded Top-K over this rank's pages with its CP merge, the absorbed
sparse MLA over this rank's FP8 latent pages, W_UV, the Helix combine (all-to-all of the 96
heads' partials over the 8 CP ranks, LSE merge, the helix mask), the sigmoid gate and this rank's
``o_proj`` partial.

Communication is the deployed one: the mapping carries the VR200 helix8 generation server's
``cp_config`` (``CP_CONFIG``: ``use_nccl_for_alltoall: false``, ``fifo_version: 2``,
``tokens_per_block: 128``), so the Helix combine runs the MNNVL FIFO all-to-all
(``HelixAllToAllNative.alltoall_native`` + ``helix_post_process_native``) and the decode Top-K takes
the key-sharded merge (``_helix_key_shard_served`` needs the MNNVL exchange).  ``build()`` creates
the FIFO's CP communicator (``init_helix_cp_comm``, as ``init_pp_comm`` does) and its MNNVL
workspace (``HelixAllToAllNative.get``) eagerly; the row's ``actual_config`` records
``helix_alltoall`` and the FIFO's version, communicator and workspace size.
``cp_config.tokens_per_block`` is the context-to-generation hand-off granularity, which a
generation step does not read; the KV pages stay at the row's 64 tokens, the key-shard page size.

The holder is the smallest production core: the target's ``weights.dims`` over a one-layer K3.1 text
config (its only layer, index ``LAYER_IDX`` = 0, is the MLA + DSA layer) with the helix mapping
(world 8, CP 8 HELIX, MoE TP2 x EP4), its MLA and mix rows of ``weights.w1_rows`` filled through the
production ``weights.fill_table`` from synthetic BF16 checkpoint tensors (Q-A / KV-A fusion, KV-B
regroup, the indexer's wk / weights_proj concatenation and FP32 casts), the production
``_layer_views`` / ``_build_runtime`` (the TP8 all-reduce / Lamport workspaces, the MoE latent
workspace under MPI, streams, identity RoPE table, the CP mapping) and the step state of
``DecodeTarget.forward``: ``rt.dsa_pools.bind``, ``_key_shard_ws`` and
``_build_step_args(decode=True)``.  The layer-0 MLP rows are left out (``moe_layers`` and
``dense_layers`` emptied), so no MLP weight is read.

The KV cache is the target's ``runtime_hooks.kv_cache_manager_cls``
(``RubinKdaDsaHybridCacheManager``) on the helix mapping with the target's ``_CACHE_ARGS``
(FP8 latent and index keys), ``add_dummy_requests`` generation requests, and the metadata is the
target's ``runtime_hooks.attention_backend_cls.Metadata`` (``RubinDSAHelixMetadata``) with the
engine's ``update_helix_param`` (global position, inactive-rank flag) and ``prepare()``.  The
cached history is synthetic (random FP8 latent rows and index keys).  Each rank holds its
round-robin share of the pages (page ``g`` on CP rank ``g % 8``).

Stages split ``mla_generate`` at its production sub-functions on prestaged intermediates:
``projection`` (``_mla_project``, q_b, ``_idx_keys``, ``_idx_queries``, ``_idx_insert``,
``rubin_idx_weights``), ``attention`` (``_mla_generation``: query absorption + RoPE, Top-K,
sparse MLA, W_UV, Helix combine) and ``output`` (``_mla_output``).

Launch: both launches are validated on GPU.  The weekly layout, ``torchrun`` 2 nodes x 4 ranks
with ``TLLM_DISABLE_MPI=1``, builds the FIFO communicator on the CP ``ProcessGroup``.  An MPI
launch (``srun --mpi=pmix``, ``TLLM_DISABLE_MPI`` unset, ``--launcher external``) takes the
``MpiTopology`` groups, an MPI-split FIFO communicator and the unmodified ``_build_runtime`` (with
the MoE latent workspace).  Under
torchrun the ``Mapping`` objects are ``DeviceMeshTopology``: the device mesh is built from the
repurposed TP8 mapping (pp 1 x MoE TP2 x EP4 x cp 1, the 8 ranks), the production ``TorchDist`` of
both mappings registers the host process groups for the C++ NCCL communicators (its Ray node
discovery replaced by a gather of the host names) and the CP mapping's ``cp`` / ``tp`` groups are
pinned to the 8-rank group and to this rank alone, the groups ``MpiTopology`` gives that mapping.
One device mesh cannot carry both views (CP8 x MoE TP2 x EP4 would be 64 ranks).  The MoE latent
all-reduce workspace (``rubin_latent_ar_workspace``) is MPI-only in production (``comm.py2f()``), so
under torchrun ``_build_runtime`` runs without it; attention never reads it.

CUDA graphs: a ``cuda_graph=true`` row prepares the engine's CUDA-graph metadata
(``create_cuda_graph_metadata`` on private ``Buffers``, as the graph runner's warm-up and capture
do), so ``st.cuda_graph`` is set and ``chain()`` runs ``mla_generate``'s graph-step stream plan
(the indexer on ``rt.idx_stream``, q_b on ``rt.fork_stream``) under the harness's graph capture.
``stages()`` call the sub-functions in the eager order on the current stream, so the stage sum
does not show the overlap.  A ``cuda_graph=false`` row measures the eager branch.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Mapping

from ..subgraph import ChainStage, SubgraphRecipe, case_value, register
from . import kimi_k31_attention as tp1_recipe
from .kimi_k31_attention import CompositionMismatch

MODEL = "kimi_k31_pro_nvfp4__sm_107__helix8"
_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
_TARGET = f"{_PACKAGE}.{MODEL}"
_TARGET_PATH = f"{_PACKAGE.replace('.', '/')}/{MODEL}"

#: The layout the target is written for (modeling.py ``_WORLD_SIZE`` / ``_HELIX_CP``).
WORLD_SIZE = 8
HELIX_CP = 8
MOE_TP_SIZE = 2
MOE_EP_SIZE = 4
ROLE = "generation"
LAYER_IDX = 0
#: Query heads every helix rank computes; the MLA kernel pads them to ``GEOMETRY["num_heads"]``.
MODEL_HEADS = 96
#: The deployed helix8 generation server's ``cp_config`` past ``cp_type`` (the VR200 Kimi K3 helix8
#: MoE TP2 x EP4 disaggregated config under ``tests/scripts/perf/disaggregated/``; no K3.1 helix8
#: serving config exists): the MNNVL FIFO all-to-all, version 2, not NCCL.
CP_CONFIG: Mapping[str, Any] = {
    "fifo_version": 2,
    "tokens_per_block": 128,
    "use_nccl_for_alltoall": False,
}

RECIPE = register(
    SubgraphRecipe(
        name="kimi_k31_helix8_attention_module",
        module="attention",
        model_core="kimi_k31",
        import_path="moduleperf.recipes.production.kimi_k31_helix8_attention",
        stages=("projection", "attention", "output"),
        weight_layout_source=(
            f"{_TARGET_PATH}/weights.py (w1_rows mla_* and the layer mix rows, fill_table); "
            "synthetic BF16 checkpoint tensors in the export's unsharded shapes"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)

#: The per-rank MLA kernel geometry: the same as the TP1 recipe row (every helix rank computes
#: all 96 heads, padded to 128, over its share of the KV).
GEOMETRY: Mapping[str, Any] = tp1_recipe.GEOMETRY

#: The mix rows ``_layer_views`` reads for every layer, besides the MLA rows.
_MIX_ROWS = (
    "attn_norm",
    "attn_res_proj",
    "attn_res_norm",
    "mlp_norm",
    "mlp_res_proj",
    "mlp_res_norm",
)

#: Production calls ``chain`` / ``stages`` rely on; build() fails loudly when one is renamed or
#: dropped.
_COMPOSITION = (
    ("DecodeTarget.forward", "rt.dsa_pools.bind("),
    ("DecodeTarget.forward", "_key_shard_ws("),
    ("DecodeTarget.forward", "_build_step_args("),
    ("DecodeTarget.forward", "mla_generate(L.mla, i, x, st, rt)"),
    ("mla_generate", "_mla_project(L, x, st, rt)"),
    ("mla_generate", "rubin_linear(qr, L.q_b, False)"),
    ("mla_generate", "_idx_keys(L, x)"),
    ("mla_generate", "_idx_queries(L, qr)"),
    ("mla_generate", "_idx_insert(i, k8[:n], ks[:n], n, st, rt)"),
    ("mla_generate", "rubin_idx_weights(w, qs, _IDX_WEIGHT_SCALE)"),
    ("mla_generate", "_mla_generation(L, i, x, q[:n], latent[:n], q8, w, bufs, st, rt)"),
    ("mla_generate", "_mla_output(L, x, out, n, gate)"),
    ("_mla_generation", "rubin_dflash2_helix_combine("),
    ("_mla_generation", "_mla_helix_mask("),
    # The holder build() replaces: the core's fields and its post-load runtime.
    ("KimiK31ProNvfp4Sm107Helix8Core.__init__", "_helix_tp_mapping(self.cp_mapping)"),
    ("KimiK31ProNvfp4Sm107Helix8Core.__init__", "_weights.dims(self)"),
    ("KimiK31ProNvfp4Sm107Helix8Core.__init__", "_ROPE_HEADROOM"),
    ("KimiK31ProNvfp4Sm107Helix8Core.post_load_weights", "_layer_views(self)"),
    ("KimiK31ProNvfp4Sm107Helix8Core.post_load_weights", "_build_runtime(self)"),
    ("_build_runtime", "rubin_latent_ar_workspace("),
)


def validate(case: Any) -> None:
    """Accept helix8 generation rows that state the per-rank MLA geometry."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times the helix8 decode path; phase must be generation")
    if case.world_size != WORLD_SIZE:
        raise ValueError(
            f"{RECIPE.name} runs the helix CP{HELIX_CP} group with world_size={WORLD_SIZE}, "
            f"got {case.world_size}"
        )
    for key in tp1_recipe._EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(
                f"{RECIPE.name} requires {key}={GEOMETRY[key]} (per rank), got {got!r}"
            )
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(case_value(case, "num_contexts") or 0) != 0:
        raise ValueError(f"{RECIPE.name}: helix8 is generation-only (num_contexts=0)")
    if int(case_value(case, "num_cached_tokens") or 0) < GEOMETRY["index_topk"]:
        raise ValueError(
            f"{RECIPE.name} needs num_cached_tokens >= {GEOMETRY['index_topk']} so the indexer "
            "selects the top-k"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's FP8 latent KV cache")
    if case_value(case, "dtype") not in (None, "bfloat16"):
        raise ValueError(f"{RECIPE.name} runs the BF16 attention projections; dtype=bfloat16")


def helix_local_len(global_len: int, tokens_per_block: int, cp_size: int, cp_rank: int) -> int:
    """Tokens of the first ``global_len`` owned by ``cp_rank`` (page ``g`` on rank ``g % cp``).

    The rule of ``tensorrt_llm._torch.utils.helix_local_len``, restated so the CPU lookup needs
    no TensorRT-LLM; ``build`` checks the two agree.
    """
    ledger = tokens_per_block * cp_size
    full, rem = divmod(global_len, ledger)
    return full * tokens_per_block + min(max(rem - cp_rank * tokens_per_block, 0), tokens_per_block)


def step_plan(case: Any, rank: int = 0) -> dict[str, Any]:
    """Host-side shape of one helix8 decode step on CP rank ``rank`` (CPU-only)."""
    batch = int(case_value(case, "batch_size"))
    cached = int(case_value(case, "num_cached_tokens"))
    kv_len = cached + 1
    tpb = GEOMETRY["tokens_per_block"]
    pages = -(-kv_len // tpb)
    owner = (cached // tpb) % HELIX_CP  # the CP rank whose page takes the new token
    active = rank == owner
    return {
        "batch": batch,
        "rows": batch,
        "kv_len": kv_len,
        "cached_tokens": cached,
        "position": cached,
        "pages_per_request": pages,
        "local_pages_per_request": -(-pages // HELIX_CP),
        "max_seq_len": pages * tpb,
        # Global ledger tokens; room for the requests' history and the step's pages.
        "max_tokens": batch * pages * tpb * 2,
        "active_rank": owner,
        "inactive": not active,
        # The engine's past_seen on this rank: its local history before the new token.
        "local_cached_tokens": helix_local_len(cached, tpb, HELIX_CP, rank),
    }


def check_composition(modeling: Any) -> None:
    """Raise when the production decode no longer makes the calls ``chain`` / ``stages`` rely on."""
    for qualname, call in _COMPOSITION:
        obj = modeling
        for part in qualname.split("."):
            obj = getattr(obj, part)
        source = inspect.getsource(obj)
        if call not in source:
            raise RuntimeError(f"{RECIPE.name}: production {qualname} no longer calls {call}")


def text_config(modeling: Any, max_position_embeddings: int) -> dict[str, Any]:
    """One-layer K3.1 text config whose only layer (``LAYER_IDX`` = 0) is MLA + DSA indexer.

    The values come from ``_K31`` / ``_K31_KDA`` / ``_K31_DSA`` of the target's modeling.py.
    ``full_attn_layers`` / ``dsa_layers`` number layers from 1, so they name it ``LAYER_IDX + 1``.
    """
    k31, kda, dsa = dict(modeling._K31), dict(modeling._K31_KDA), dict(modeling._K31_DSA)
    return {
        **k31,
        "num_hidden_layers": 1,
        "num_key_value_heads": k31["num_attention_heads"],
        "moe_layer_freq": 1,
        "max_position_embeddings": max_position_embeddings,
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "linear_attn_config": {
            "full_attn_layers": [LAYER_IDX + 1],
            "kda_layers": [],
            "head_dim": kda["head_dim"],
            "num_heads": kda["num_heads"],
            "short_conv_kernel_size": kda["short_conv_kernel_size"],
        },
        "dsa_config": {
            "dsa_layers": [LAYER_IDX + 1],
            "index_topk": dsa["index_topk"],
            "index_head_dim": dsa["index_head_dim"],
            "index_num_heads": dsa["index_num_heads"],
            "index_rope_dim": dsa["index_rope_dim"],
            "index_k_norm_type": "layernorm",
            "indexer_use_fp8": False,
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        },
    }


def checkpoint_shape(key: str, d: Any) -> tuple[int, ...]:
    """Unsharded export shape of one MLA / mix checkpoint key (the rows cut their rank's share)."""
    heads = MODEL_HEADS
    tail = key.split(".layers.", 1)[1].split(".", 1)[1]
    table = {
        "self_attn.q_a_proj.weight": (d.q_lora, d.hidden),
        "self_attn.kv_a_proj_with_mqa.weight": (d.kv_lora + d.rope, d.hidden),
        "self_attn.q_a_layernorm.weight": (d.q_lora,),
        "self_attn.kv_a_layernorm.weight": (d.kv_lora,),
        "self_attn.q_b_proj.weight": (heads * (d.nope + d.rope), d.q_lora),
        "self_attn.kv_b_proj.weight": (heads * (d.nope + d.v_dim), d.kv_lora),
        "self_attn.g_proj.weight": (heads * d.v_dim, d.hidden),
        "self_attn.o_proj.weight": (d.hidden, heads * d.v_dim),
        "self_attn.indexer.wq_b.weight": (d.index_heads * d.index_dim, d.q_lora),
        "self_attn.indexer.wk.weight": (d.index_dim, d.hidden),
        "self_attn.indexer.weights_proj.weight": (d.index_heads, d.hidden),
        "self_attn.indexer.k_norm.weight": (d.index_dim,),
        "self_attn.indexer.k_norm.bias": (d.index_dim,),
        "input_layernorm.weight": (d.hidden,),
        "self_attention_res_proj.weight": (1, d.hidden),
        "self_attention_res_norm.weight": (d.hidden,),
        "post_attention_layernorm.weight": (d.hidden,),
        "mlp_res_proj.weight": (1, d.hidden),
        "mlp_res_norm.weight": (d.hidden,),
    }
    if tail not in table:
        raise KeyError(f"{RECIPE.name}: no synthetic shape for checkpoint key {key!r}")
    return table[tail]


def synthetic_checkpoint(torch: Any, keys: Any, d: Any, gen: Any) -> dict[str, Any]:
    """BF16 tensors for ``keys`` in the export's unsharded shapes (rank-independent values)."""
    weights = {}
    for key in sorted(keys):
        shape = checkpoint_shape(key, d)
        values = torch.randn(shape, generator=gen, device=gen.device, dtype=torch.float32)
        if len(shape) == 1:
            values = values * 0.1 + (0.0 if key.endswith(".bias") else 1.0)
        else:
            values = values / shape[-1] ** 0.5
        weights[key] = values.to(torch.bfloat16)
    return weights


def _fill_cache(torch: Any, manager: Any, gen: Any) -> None:
    """Random FP8 latent rows and FP8 index keys (unit scales) for this rank's pages."""
    fp8 = torch.float8_e4m3fn
    tpb, ihd = GEOMETRY["tokens_per_block"], GEOMETRY["index_head_dim"]
    pool = manager.get_buffers(LAYER_IDX)
    for chunk in pool.view(pool.shape[0], -1).split(256):
        noise = torch.randn(chunk.shape, generator=gen, device=chunk.device)
        chunk.copy_(noise.to(fp8).view(chunk.dtype))
    index = manager.get_indexer_k_cache_buffers(LAYER_IDX)
    flat = index.reshape(index.shape[0], -1)
    keys = flat[:, : tpb * ihd]
    noise = torch.randn(keys.shape, generator=gen, device=keys.device)
    keys.copy_(noise.to(fp8).view(torch.uint8))
    scales = torch.ones(flat.shape[0], tpb, dtype=torch.float32, device=flat.device)
    flat[:, tpb * ihd :].copy_(scales.view(torch.uint8))


class _Core:
    """Attribute bag holding the production core fields the helix8 helpers read.

    ``weights.dims`` / ``fill_table`` / ``_layer_views`` / ``_build_runtime`` read the fields
    ``KimiK31ProNvfp4Sm107Helix8Core.__init__`` sets.
    """

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


def _helix_mapping(ctx: Any) -> Any:
    """The engine's helix8 mapping: CP 8 (HELIX) at TP 1, MoE TP2 x EP4 over the repurposed TP8."""
    import torch

    from tensorrt_llm.mapping import CpType
    from tensorrt_llm.mapping import Mapping as TrtMapping

    return TrtMapping(
        world_size=WORLD_SIZE,
        rank=int(ctx.rank),
        gpus_per_node=int(torch.cuda.device_count()),
        tp_size=1,
        pp_size=1,
        cp_size=HELIX_CP,
        cp_config={"cp_type": CpType.HELIX, **CP_CONFIG},
        moe_tp_size=MOE_TP_SIZE,
        moe_ep_size=MOE_EP_SIZE,
    )


def _helix_fifo(mapping: Any) -> dict[str, Any]:
    """Build the Helix FIFO all-to-all's communicator and MNNVL workspace as the engine does.

    ``init_pp_comm`` calls ``init_helix_cp_comm`` at model init; ``HelixAllToAllNative.get`` is the
    allocation the Helix combine's first call makes, done here eagerly so it is not inside the
    harness's graph capture.  Collective over the CP group.
    """
    import torch

    from tensorrt_llm._torch.distributed import HelixAllToAllNative
    from tensorrt_llm._torch.distributed.mnnvl_memory import HelixCpMnnvlMemory, init_helix_cp_comm

    if mapping.cp_config.get("use_nccl_for_alltoall", True):
        raise RuntimeError(f"{RECIPE.name}: the helix mapping selects the NCCL all-to-all")
    init_helix_cp_comm(mapping)
    helix = HelixAllToAllNative.get(mapping)
    comm = HelixCpMnnvlMemory.get_comm(mapping)
    if comm.Get_size() != HELIX_CP:
        raise RuntimeError(
            f"{RECIPE.name}: the helix FIFO communicator has {comm.Get_size()} ranks"
        )
    torch.cuda.synchronize()
    return {
        "transport": "fifo",
        "fifo_version": int(mapping.cp_config.get("fifo_version", 2)),
        "communicator": type(comm).__name__,
        "workspace_bytes": int(
            helix.workspace_tensor.numel() * helix.workspace_tensor.element_size()
        ),
    }


def _cluster_info(dist_self: Any) -> list[tuple[str, int]]:
    """``TorchDist._get_cluster_info`` without Ray: (host, CUDA device) of every rank."""
    import socket

    import torch
    import torch.distributed as dist

    if dist_self.cluster_info is None:
        info = [None] * dist.get_world_size()
        dist.all_gather_object(info, (socket.gethostname(), torch.cuda.current_device()))
        dist_self.cluster_info = info
    return dist_self.cluster_info


def _register_host_pg(torch: Any, *mappings: Any) -> None:
    """Build the production ``TorchDist`` of each mapping (``Distributed.get`` caches it).

    ``TorchDist`` registers the world / node-local host groups for the C++ NCCL communicators
    (``init_pg``) and is what the cache manager's collectives use under ``TLLM_DISABLE_MPI=1``.
    Its node discovery asks Ray (``ray.util.get_node_ip_address``), which torchrun does not
    start, so the hosts come from a gather of the host names instead.
    """
    from tensorrt_llm._torch.distributed.communicator import Distributed, TorchDist

    get_info = TorchDist._get_cluster_info
    TorchDist._get_cluster_info = _cluster_info
    try:
        for mapping in mappings:
            if not isinstance(Distributed.get(mapping), TorchDist):
                raise RuntimeError(f"{RECIPE.name}: Distributed.get is not TorchDist (torchrun)")
    finally:
        TorchDist._get_cluster_info = get_info


def _bind_torch_groups(torch: Any, cp_mapping: Any, tp_mapping: Any) -> dict[str, Any]:
    """Give the two helix mappings their MPI-topology groups under torchrun (no MPI).

    The device mesh is built from ``tp_mapping`` (the repurposed TP8: pp 1 x MoE TP2 x EP4 x cp 1),
    so its own groups resolve from the mesh.  ``cp_mapping`` (TP 1, CP 8) reads ``cp`` as the
    8-rank group and ``tp`` as this rank alone, pinned in the mapping's mesh-dim memo.
    """
    import torch.distributed as dist

    from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl, SingleProcessGroup

    if not dist.is_initialized() or dist.get_world_size() != WORLD_SIZE:
        raise RuntimeError(
            f"{RECIPE.name}: torchrun needs torch.distributed over {WORLD_SIZE} ranks"
        )
    prefix = getattr(DeviceMeshTopologyImpl, "_MESH_DIM_CACHE_PREFIX", None)
    if not isinstance(cp_mapping, DeviceMeshTopologyImpl) or prefix is None:
        raise RuntimeError(f"{RECIPE.name}: tensorrt_llm's DeviceMeshTopology changed")
    tp_mapping.build_mesh()
    group = (
        tp_mapping.tp_group_pg,
        tp_mapping.tp_rank,
        list(tp_mapping.tp_group),
        tp_mapping.tp_group_name,
    )
    if group[2] != list(range(WORLD_SIZE)) or group[1] != cp_mapping.rank:
        raise RuntimeError(f"{RECIPE.name}: the TP8 mesh group is {group[2]} at rank {group[1]}")
    setattr(cp_mapping, f"{prefix}cp", group)
    setattr(cp_mapping, f"{prefix}tp", (SingleProcessGroup(), 0, [cp_mapping.rank], ""))
    _register_host_pg(torch, tp_mapping, cp_mapping)
    return {
        "launcher": "torchrun (TLLM_DISABLE_MPI=1, DeviceMeshTopology)",
        "cp_group_name": cp_mapping.cp_group_name,
        "tp_group_name": tp_mapping.tp_group_name,
    }


#: ``mla_generate`` and its sub-functions; none may read the MoE latent all-reduce workspace.
_MLA_FUNCTIONS = (
    "mla_generate",
    "_mla_project",
    "_idx_keys",
    "_idx_queries",
    "_idx_insert",
    "_mla_generation",
    "_mla_output",
)


def _runtime_without_latent_ws(modeling: Any, core: Any) -> Any:
    """``_build_runtime`` under torchrun, with the MoE latent all-reduce workspace left out.

    ``rubin_latent_ar_workspace`` hands ``comm.py2f()`` and ``comm.Barrier()`` of an MPI
    communicator to ``McastGPUBuffer`` and has no ProcessGroup branch, so it cannot run with
    ``TLLM_DISABLE_MPI=1``.  Only the MoE reads ``moe_comm.latent_ws``; ``mla_generate`` and its
    sub-functions never do (checked on their source), and the holder has no MoE layer.
    """
    for name in _MLA_FUNCTIONS:
        if "latent_ws" in inspect.getsource(getattr(modeling, name)):
            raise RuntimeError(f"{RECIPE.name}: {name} now reads the MoE latent workspace")
    build_ws = modeling.rubin_latent_ar_workspace
    modeling.rubin_latent_ar_workspace = lambda *args, **kwargs: None
    try:
        rt = modeling._build_runtime(core)
    finally:
        modeling.rubin_latent_ar_workspace = build_ws
    if rt.moe_comm.latent_ws is not None:
        raise RuntimeError(f"{RECIPE.name}: _build_runtime built the latent workspace elsewhere")
    return rt


def _check_groups(cp_mapping: Any, tp_mapping: Any, *mappings: Any) -> None:
    """Raise unless every mapping the module reads has the helix8 CP / TP groups."""
    ranks = list(range(WORLD_SIZE))
    for m in (cp_mapping, *mappings):
        got = (list(m.cp_group), m.cp_rank, list(m.tp_group), m.tp_size)
        if got != (ranks, cp_mapping.rank, [cp_mapping.rank], 1):
            raise RuntimeError(f"{RECIPE.name}: CP mapping groups {got}")
    if list(tp_mapping.tp_group) != ranks or tp_mapping.tp_rank != cp_mapping.rank:
        raise RuntimeError(f"{RECIPE.name}: repurposed TP group {list(tp_mapping.tp_group)}")


def _prepare_decode_metadata(metadata: Any, plan: dict[str, Any]) -> None:
    metadata.update_helix_param(
        helix_position_offsets=[plan["position"]] * plan["batch"],
        helix_is_inactive_rank=[plan["inactive"]] * plan["batch"],
    )
    metadata.prepare()
    # Mirror the decoder's pre-forward refresh. It selects the key-sharded decode width.
    refresh = getattr(metadata, "on_update_kv_lens", None)
    if not callable(refresh):
        raise CompositionMismatch(f"{RECIPE.name}: missing callable metadata.on_update_kv_lens")
    try:
        inspect.signature(refresh).bind()
    except (TypeError, ValueError) as exc:
        raise CompositionMismatch(
            f"{RECIPE.name}: metadata.on_update_kv_lens must accept a call without arguments"
        ) from exc
    refresh()


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.attention.backends.interface import KVCacheParams
    from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
    from tensorrt_llm._torch.memory_buffer_utils import Buffers
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
    from tensorrt_llm._torch.utils import helix_local_len as trt_helix_local_len
    from tensorrt_llm._utils import mpi_disabled
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    from ...adapters.attention_module import torch_device, weight_seed
    from ...adapters.base import ModuleHandle

    if ctx.world_size != WORLD_SIZE:
        raise ValueError(f"{RECIPE.name} needs {WORLD_SIZE} real ranks, got {ctx.world_size}")
    modeling = importlib.import_module(f"{_TARGET}.modeling")
    weights = importlib.import_module(f"{_TARGET}.weights")
    config_module = importlib.import_module(f"{_PACKAGE}.config")
    check_composition(modeling)
    layout = (modeling._WORLD_SIZE, modeling._HELIX_CP, modeling._MLA_QUERY_HEADS)
    if layout != (WORLD_SIZE, HELIX_CP, MODEL_HEADS) or ROLE not in modeling._ROLES:
        raise RuntimeError(f"{RECIPE.name}: the target's layout changed: {layout}")
    hooks = modeling.ModelingV2KimiK31ProNvfp4Sm107Helix8.runtime_hooks

    device = torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    rank = int(ctx.rank)
    plan = step_plan(run.case, rank)
    tpb = GEOMETRY["tokens_per_block"]
    if plan["local_cached_tokens"] != trt_helix_local_len(
        plan["cached_tokens"], tpb, HELIX_CP, rank
    ):
        raise RuntimeError(f"{RECIPE.name}: helix_local_len disagrees with tensorrt_llm's")
    batch, kv_len = plan["batch"], plan["kv_len"]

    cfg = KimiLinearConfig(**text_config(modeling, plan["max_seq_len"]), torch_dtype=torch.bfloat16)
    cp_mapping = _helix_mapping(ctx)
    tp_mapping = modeling._helix_tp_mapping(cp_mapping)
    if mpi_disabled():
        launch = _bind_torch_groups(torch, cp_mapping, tp_mapping)
    else:
        launch = {"launcher": "mpi (MpiTopology)"}
    sparse = DeepSeekSparseAttentionConfig(
        **config_module.dsa_model_defaults()["sparse_attention_config"]
    )
    model_config = ModelConfig(
        pretrained_config=cfg,
        mapping=cp_mapping,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        attn_backend="TRTLLM",
        sparse_attention_config=sparse,
        max_seq_len=plan["max_seq_len"],
    )

    core = _Core(
        role=ROLE,
        model_config=model_config,
        eps=float(cfg.rms_norm_eps),
        cp_mapping=cp_mapping,
        tp_mapping=tp_mapping,
    )
    d = weights.dims(core)
    if d.mla_layers != (LAYER_IDX,) or d.mla_heads != MODEL_HEADS or d.helix_cp != HELIX_CP:
        raise RuntimeError(f"{RECIPE.name}: unexpected helix8 dims {d}")
    # Attention only: layer 0's MLP rows stay out of the table and of the views.
    core.dims = d = d._replace(moe_layers=(), dense_layers=(), kda_layers=())
    rows = tuple(r for r in weights.w1_rows(d) if r.name.startswith("mla_") or r.name in _MIX_ROWS)
    with torch.device(device):
        w = weights.declare(d, rows)
    seed = weight_seed(run, ctx, RECIPE)
    gen = torch.Generator(device=device).manual_seed(seed)
    manifest = weights.manifest(core, rows)
    keys = {
        k
        for sources in manifest.values()
        for key, _index, _cut, _transform in sources
        for k in (key if isinstance(key, tuple) else (key,))
    }
    checkpoint = synthetic_checkpoint(torch, keys, d, gen)
    consumed = weights.fill_table(core, checkpoint, rows, {f"w.{k}": p for k, p in w.items()})
    torch.cuda.synchronize(device)
    if set(keys) - consumed:
        raise RuntimeError(
            f"{RECIPE.name}: synthetic keys left unread: {sorted(set(keys) - consumed)[:4]}"
        )
    del checkpoint
    # _build_runtime reads only the embedding's device (the identity RoPE table's).
    w["embed"] = torch.nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16, device=device), requires_grad=False
    )
    core.w = w
    core.streams = modeling._Streams(
        *(torch.cuda.Stream(device) for _ in modeling._Streams._fields)
    )
    core.rope_positions = plan["max_seq_len"] + modeling._ROPE_HEADROOM
    layer = modeling._layer_views(core)[LAYER_IDX].mla
    if mpi_disabled():
        rt = _runtime_without_latent_ws(modeling, core)
        launch["moe_latent_ar_workspace"] = "not built (MPI-only rubin_latent_ar_workspace)"
    else:
        rt = modeling._build_runtime(core)
        launch["moe_latent_ar_workspace"] = "built"
    helix_fifo = _helix_fifo(rt.cp_mapping)
    launch["helix_alltoall"] = helix_fifo["transport"]
    launch.update({f"helix_fifo_{k}": v for k, v in helix_fifo.items() if k != "transport"})

    manager = hooks.kv_cache_manager_cls(
        # A placeholder KDA layer the attention never reads; its heads / groups split over the
        # helix ranks (``_mamba_effective_tp_size``), so they are a multiple of WORLD_SIZE.
        mamba_params=MambaKVCacheParams(
            state_size=8,
            conv_kernel=4,
            num_heads=WORLD_SIZE,
            n_groups=WORLD_SIZE,
            head_dim=8,
            mamba_layer_mask=[False, True],
            target_full_attention_layer_mask=[True, False],
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kv_cache_config=KvCacheConfig(
            max_tokens=plan["max_tokens"], enable_block_reuse=False, host_cache_size=0
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_kv_heads=GEOMETRY["num_kv_heads"],
        head_dim=GEOMETRY["head_dim"],
        tokens_per_block=tpb,
        max_seq_len=plan["max_seq_len"],
        max_batch_size=batch,
        mapping=cp_mapping,
        dtype=DataType.FP8,
        layer_mask=[True, False],
        sparse_attention_config=sparse,
        pretrained_config=cfg,
        **dict(modeling._CACHE_ARGS[ROLE]),
    )
    request_ids = list(range(batch))
    requests = manager.add_dummy_requests(request_ids, [kv_len] * batch, is_gen=True)
    if requests is None:
        manager.shutdown()
        raise RuntimeError(f"{RECIPE.name}: the KV cache could not place {batch} requests")
    _fill_cache(torch, manager, gen)

    local_cached = plan["local_cached_tokens"]
    metadata = hooks.attention_backend_cls.Metadata(
        seq_lens=torch.ones(batch, dtype=torch.int),
        request_ids=request_ids,
        max_num_requests=batch,
        num_contexts=0,
        prompt_lens=[plan["cached_tokens"]] * batch,
        max_num_tokens=batch,
        kv_cache_manager=manager,
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[local_cached] * batch
        ),
        mapping=cp_mapping,
        sparse_attention_config=sparse,
    )
    graph_step = bool(case_value(run.case, "cuda_graph"))
    if graph_step:
        metadata = metadata.create_cuda_graph_metadata(
            batch, False, 0, Buffers(), forward_scratch_buffers=Buffers()
        )
    _prepare_decode_metadata(metadata, plan)
    torch.cuda.synchronize(device)

    # DecodeTarget.forward's step prologue (once per forward, outside the layers).
    rt.dsa_pools.bind(metadata.kv_cache_manager)
    if rt.ks_ws is None and metadata.key_shard_world > 1:
        rt = rt._replace(ks_ws=modeling._key_shard_ws(core.tp_mapping, metadata))
    st = modeling._build_step_args(metadata, None, rt.dsa_pools, decode=True)
    if bool(st.cuda_graph) != graph_step:
        raise RuntimeError(
            f"{RECIPE.name}: st.cuda_graph={st.cuda_graph}, row cuda_graph={graph_step}"
        )
    _check_groups(
        cp_mapping, core.tp_mapping, rt.cp_mapping, getattr(metadata, "mapping", cp_mapping)
    )
    torch.cuda.synchronize(device)

    return ModuleHandle(
        module=modeling,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "device": device,
            "core": core,
            "layer": layer,
            "rt": rt,
            "st": st,
            "manager": manager,
            "requests": requests,
            "metadata": metadata,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {
                **plan,
                "cuda_graph_step": bool(st.cuda_graph),
                "measured_branch": "graph step (idx_stream / fork_stream)"
                if st.cuda_graph
                else "eager step",
                **{k: v for k, v in launch.items() if isinstance(v, (bool, int, float, str))},
            },
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": seed,
            "production_module": f"{_TARGET}.modeling.mla_generate",
            "kv_cache_manager": type(manager).__name__,
            "attention_metadata": type(metadata).__name__,
            "parallel_mapping": {
                "world_size": cp_mapping.world_size,
                "rank": cp_mapping.rank,
                "cp_size": cp_mapping.cp_size,
                "cp_rank": cp_mapping.cp_rank,
                "cp_type": "HELIX",
                "helix_alltoall": "nccl"
                if rt.cp_mapping.cp_config.get("use_nccl_for_alltoall", True)
                else "fifo",
                "cp_config": {k: str(v) for k, v in rt.cp_mapping.cp_config.items()},
                "helix_fifo": helix_fifo,
                "tp_size_repurposed": core.tp_mapping.tp_size,
                "cp_group": list(rt.cp_mapping.cp_group),
                **launch,
            },
            "key_shard_world": int(metadata.key_shard_world),
            "key_shard_next_n": int(st.dsa.ks_next_n),
            "cuda_graph_step": bool(st.cuda_graph),
            "measured_branch": "mla_generate graph step (idx_stream / fork_stream)"
            if st.cuda_graph
            else "mla_generate eager step",
        },
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import dataclasses

    import torch

    from ...adapters.attention_module import inputs_seed
    from ...adapters.base import InputPack

    s = handle.state
    device, plan = s["device"], s["plan"]
    # Every helix rank holds the step's whole rows: the rank-independent seed.
    seed = inputs_seed(run, dataclasses.replace(ctx, rank=0))
    gen = torch.Generator(device=device).manual_seed(seed)
    hidden = torch.randn(plan["batch"], GEOMETRY["hidden_size"], generator=gen, device=device).to(
        torch.bfloat16
    )
    torch.cuda.synchronize(device)
    check = _self_check(handle, hidden)
    if isinstance(handle.introspection, dict):
        handle.introspection["self_check"] = check
        actual = handle.introspection.get("actual_config")
        if isinstance(actual, dict):
            actual.update({f"self_check_{k}": v for k, v in check.items() if k != "shape"})
    return InputPack(
        tensors={"hidden_states": hidden},
        metadata={"rows": plan["batch"], "input_seed": seed, "self_check": check},
        seed=seed,
    )


def chain(handle: Any, inputs: Any) -> Any:
    """The production MLA decode of layer 0 (``mla_generate``) on one helix8 step."""
    modeling, s = handle.module, handle.state
    x = inputs.tensors["hidden_states"]
    layer, rt, st = s["layer"], s["rt"], s["st"]
    mla_generate = modeling.mla_generate
    return lambda: mla_generate(layer, LAYER_IDX, x, st, rt)


def _projection(modeling: Any, layer: Any, x: Any, st: Any, rt: Any) -> Any:
    """``mla_generate``'s eager steps up to the logits weights: ``(q, latent, q8, w)``."""
    n = st.num_tokens
    qr, latent = modeling._mla_project(layer, x, st, rt)
    q = modeling.rubin_linear(qr, layer.q_b, False)
    k8, ks, w = modeling._idx_keys(layer, x)
    q8, qs = modeling._idx_queries(layer, qr)
    modeling._idx_insert(LAYER_IDX, k8[:n], ks[:n], n, st, rt)
    w = modeling.rubin_idx_weights(w, qs, modeling._IDX_WEIGHT_SCALE)
    return q, latent, q8, w


def _rope_bufs(torch: Any, modeling: Any, x: Any, st: Any) -> tuple:
    """The RoPE kernel's outputs ``mla_generate`` allocates before ``_mla_generation``."""
    n, dev = st.num_tokens, x.device
    seqs = st.num_contexts + st.num_generations + 1
    return (
        torch.empty(seqs, dtype=torch.int32, device=dev),
        torch.empty(seqs, dtype=torch.int32, device=dev),
        torch.empty(1, dtype=torch.uint32, device=dev),
        torch.empty(2, dtype=torch.float32, device=dev),
        torch.empty(1, dtype=torch.float32, device=dev),
        torch.empty(
            n, modeling._MLA_PAD_HEADS, modeling._MLA_LATENT, dtype=torch.uint8, device=dev
        ),
    )


def _attention(torch: Any, modeling: Any, layer: Any, x: Any, staged: tuple, st: Any, rt: Any):
    """``_mla_generation`` after ``mla_generate``'s fork: graph steps join the fork stream first."""
    if st.cuda_graph:
        rt.fork_stream.wait_stream(torch.cuda.current_stream())
    return modeling._mla_generation(layer, LAYER_IDX, x, *staged, st, rt)


def _composed(handle: Any, x: Any) -> Any:
    import torch

    modeling, s = handle.module, handle.state
    layer, rt, st = s["layer"], s["rt"], s["st"]
    n = st.num_tokens
    q, latent, q8, w = _projection(modeling, layer, x, st, rt)
    bufs = _rope_bufs(torch, modeling, x, st)
    out, gate = _attention(torch, modeling, layer, x, (q[:n], latent[:n], q8, w, bufs), st, rt)
    return modeling._mla_output(layer, x, out, n, gate)


def _self_check(handle: Any, x: Any) -> dict[str, Any]:
    """``mla_generate`` against the stage composition on the same step (identical cache state)."""
    import torch

    modeling, s = handle.module, handle.state
    with torch.inference_mode():
        ref = modeling.mla_generate(s["layer"], LAYER_IDX, x, s["st"], s["rt"]).float()
        got = _composed(handle, x).float()
    torch.cuda.synchronize(s["device"])
    diff = (ref - got).abs()
    return {
        "compared": "mla_generate vs projection+attention+output stages",
        "shape": list(ref.shape),
        "finite": bool(torch.isfinite(ref).all().item()),
        "allclose": bool(torch.allclose(ref, got, rtol=1e-2, atol=1e-2)),
        "max_abs_diff": float(diff.max().item()),
        "ref_abs_mean": float(ref.abs().mean().item()),
    }


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """``mla_generate``'s production sub-functions on intermediates staged once here."""
    import torch

    modeling, s = handle.module, handle.state
    x = inputs.tensors["hidden_states"]
    layer, rt, st = s["layer"], s["rt"], s["st"]
    n = st.num_tokens

    def projection() -> Any:
        return _projection(modeling, layer, x, st, rt)

    with torch.inference_mode():
        q, latent, q8, w = projection()
        bufs = _rope_bufs(torch, modeling, x, st)
    staged = (q[:n], latent[:n], q8, w, bufs)

    def attention() -> Any:
        # A graph step leaves g on the fork stream: join it so a stage capture ends joined.
        out, gate = _attention(torch, modeling, layer, x, staged, st, rt)
        if gate is not None:
            gate[1].wait()
        return out, gate

    with torch.inference_mode():
        out, gate = attention()
    torch.cuda.synchronize(s["device"])
    # The staged g's event belongs to the staging step; the output stage records its own one, so
    # the gate's wait stays inside the stage's own launch (or capture).
    g_ready = None if gate is None else torch.cuda.Event()

    def output() -> Any:
        if g_ready is None:
            return modeling._mla_output(layer, x, out, n, None)
        g_ready.record()
        return modeling._mla_output(layer, x, out, n, (gate[0], g_ready))

    return (
        ChainStage("projection", projection),
        ChainStage("attention", attention),
        ChainStage("output", output),
    )


__all__ = [
    "GEOMETRY",
    "MODEL",
    "RECIPE",
    "build",
    "chain",
    "check_composition",
    "checkpoint_shape",
    "helix_local_len",
    "make_inputs",
    "stages",
    "step_plan",
    "text_config",
    "validate",
]
