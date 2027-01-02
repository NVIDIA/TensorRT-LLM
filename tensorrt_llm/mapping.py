# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import copy
from typing import TYPE_CHECKING, List

import torch
from strenum import StrEnum
from torch.distributed import ProcessGroup

from tensorrt_llm._torch.device_mesh import DeviceMeshTopologyImpl
from tensorrt_llm._utils import mpi_disabled


class CpType(StrEnum):
    # Ulysses splits token-wise work across CP ranks. During attention,
    # each rank processes the full sequence for its share of the heads.
    ULYSSES = "ULYSSES"
    # CP type for ring attention
    RING = "RING"
    # CP type for helix parallelism
    HELIX = "HELIX"


def _validate_moe_replica_size(size: int) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("moe_replica_size must be a positive integer")


class MappingBase:
    """Base class for distributed mapping configurations"""

    tp_rank: int
    pp_rank: int
    cp_rank: int
    # Physical MPI rank owning logical rank zero in this mapping's world.
    _mpi_rank_offset = 0

    def __init__(
            self,
            world_size=1,
            rank=0,
            gpus_per_node=8,
            *,
            cp_size=1,
            cp_config=None,
            tp_size=1,
            pp_size=1,
            pp_partition=None,
            moe_cluster_size=-1,  # -1 means no moe
            moe_tp_size=-1,  # -1 means no moe
            moe_ep_size=-1,  # -1 means no moe
            attn_tp_size=-1,
            attn_cp_size=-1,
            enable_attention_dp=False,
            enable_lm_head_tp_in_adp=False,
            dwdp_size=0,
            dwdp_rank=0,
            helix_repurposed_cp_size=1,
            helix_adp_local_tp: bool = False,
            moe_replica_size: int = 1):
        _validate_moe_replica_size(moe_replica_size)
        if moe_replica_size > 1 and (enable_attention_dp or dwdp_size > 1):
            raise ValueError(
                "MoE replication requires attention TP without DWDP")
        self.moe_replica_size = moe_replica_size
        # Validate and store DWDP configuration
        if dwdp_size < 0 or dwdp_size == 1:
            raise ValueError(
                f"dwdp_size must be 0 (disabled) or >= 2, got {dwdp_size}")
        if dwdp_size > 1 and (dwdp_rank < 0 or dwdp_rank >= dwdp_size):
            raise ValueError(
                f"dwdp_rank must be in [0, {dwdp_size}), got {dwdp_rank}")
        self._dwdp_size = dwdp_size
        self._dwdp_rank = dwdp_rank
        # CP size folded into tp by repurpose_helix_cp_to_tp(); 1 otherwise.
        self._helix_repurposed_cp_size = helix_repurposed_cp_size

        # set default values for non-moe cases
        # or where only one MOE parallelism size is specified
        if moe_cluster_size == -1:
            moe_cluster_size = 1

        # Set default cp_type to ULYSSES.
        cp_type = CpType.ULYSSES

        # Convert cp_type to CpType enum if it is a string.
        if cp_config is not None:
            if "cp_type" in cp_config and isinstance(cp_config["cp_type"], str):
                cp_type_str = cp_config["cp_type"].upper()
                if cp_type_str not in CpType.__members__:
                    raise ValueError(
                        f"Invalid cp_type: {cp_config['cp_type']}. "
                        f"Must be one of: {', '.join([t.name for t in CpType])}"
                    )
                cp_config["cp_type"] = CpType(cp_type_str)
            cp_type = cp_config.get("cp_type", CpType.ULYSSES)

        self._cp_type = cp_type
        if cp_size > 1 and cp_type == CpType.ULYSSES and enable_attention_dp:
            raise ValueError(
                "Ulysses context parallelism does not support attention DP. "
                "Set enable_attention_dp=False.")
        moe_world_size = tp_size * cp_size

        # DWDP override: when dwdp_size > 1, decouple the fused-MoE EP layout
        # from DWDP. Setting ``moe_ep_size = 1`` makes the fused MoE backend
        # see a single (full) expert table; the DWDP-specific layout
        # (``slot_start`` / ``slot_end`` / ``expert_size_per_partition``) of a
        # MoE layer DWDP manages is installed by ``_init_dwdp_expert_layout``,
        # which ``ConfigurableMoE`` calls once its backend exists, from this
        # rank's range of the DWDP group's ``ExpertPartition``
        # (``DwdpManager.expert_partition``), which defines the partition kinds.
        # Record whether the caller explicitly requested a MoE TP/EP split
        # (the -1 sentinels mean "auto"). Model code (e.g. Kimi K3) uses this
        # to distinguish an explicit ``moe_tensor_parallel_size`` /
        # ``moe_expert_parallel_size`` request from the auto default, which
        # resolves to the same ``(moe_tp=tp_size, moe_ep=1)`` values. Only
        # meaningful on mappings built from raw user args: ``to_dict()`` emits
        # resolved values, so a ``from_dict`` round-trip marks this True.
        self.moe_tp_ep_user_specified = (dwdp_size <= 1
                                         and (moe_tp_size != -1
                                              or moe_ep_size != -1))

        if dwdp_size > 1:
            moe_tp_size = 1
            moe_ep_size = 1
            moe_cluster_size = 1
            self._dwdp_moe_ep_rank = 0
        else:
            self._dwdp_moe_ep_rank = 0

            if moe_tp_size == -1 and moe_ep_size == -1:
                moe_tp_size = moe_world_size // moe_cluster_size
                moe_ep_size = 1

            elif moe_tp_size == -1:
                moe_tp_size = moe_world_size // (moe_ep_size * moe_cluster_size)

            elif moe_ep_size == -1:
                moe_ep_size = moe_world_size // (moe_tp_size * moe_cluster_size)

        if attn_tp_size == -1 and attn_cp_size == -1:
            if cp_type == CpType.ULYSSES:
                # fallback to ulysses
                attn_tp_size = tp_size * cp_size
                attn_cp_size = 1
            else:
                # fallback to helix
                attn_tp_size = tp_size
                attn_cp_size = cp_size

        elif attn_tp_size == -1:
            attn_tp_size = (tp_size * cp_size) // attn_cp_size

        elif attn_cp_size == -1:
            attn_cp_size = (tp_size * cp_size) // attn_tp_size

        if attn_cp_size != 1 and cp_type == CpType.ULYSSES:
            raise ValueError(
                f"attn_cp_size must be 1 for now for ulysses, but got {attn_tp_size}, {attn_cp_size}."
            )

        if tp_size * pp_size * cp_size * moe_replica_size != world_size:
            if moe_replica_size > 1:
                raise ValueError(
                    f"world_size must equal tp_size * pp_size * cp_size * moe_replica_size, "
                    f"got {world_size} != {tp_size} * {pp_size} * {cp_size} * {moe_replica_size}"
                )
            raise ValueError(
                "world_size must equal to tp_size * pp_size * cp_size, "
                f"but got {world_size} != {tp_size} * {pp_size} * {cp_size}.")

        moe_tp_ep_size = moe_tp_size * moe_ep_size
        if dwdp_size > 1:
            # DWDP: with moe_ep_size = 1, moe_tp_cluster_ep_size from the
            # fused-MoE perspective is just ``moe_cluster_size``.  The DWDP
            # group is orthogonal to MoE TP/EP world, so skip the legacy
            # equality check below.
            self.moe_tp_cluster_ep_size = moe_cluster_size
        else:
            self.moe_tp_cluster_ep_size = moe_tp_ep_size * moe_cluster_size
        if not (dwdp_size
                > 1) and self.moe_tp_cluster_ep_size != moe_world_size:
            raise ValueError(
                "moe_tp_size * moe_ep_size * moe_cluster_size must equal to moe_world_size "
                "(tp_size * cp_size), "
                f"but got {self.moe_tp_cluster_ep_size} != {moe_world_size}")

        attn_tp_cp_size = attn_tp_size * attn_cp_size
        if attn_tp_cp_size != tp_size * cp_size:
            raise ValueError(
                "tp_size * cp_size must equal to attn_tp_size * attn_cp_size, "
                f"but got {tp_size} * {cp_size} != {attn_tp_size} * {attn_cp_size}"
            )

        if moe_ep_size != 1 and cp_size > 1 and cp_type == CpType.RING:
            raise NotImplementedError(
                f"CP {cp_type} doesn't support MoE tp/ep yet")

        if moe_cluster_size > 1:
            assert moe_ep_size == 1

        self.tp_size = tp_size
        self.cp_size = cp_size
        self.cp_config = cp_config if cp_config is not None else {}
        self.pp_size = pp_size
        self.pp_partition = pp_partition
        self.moe_tp_size = moe_tp_size
        self.moe_ep_size = moe_ep_size
        self.moe_cluster_size = moe_cluster_size
        self.attn_tp_size = attn_tp_size
        self.attn_cp_size = attn_cp_size
        self.world_size = world_size
        self.enable_attention_dp = enable_attention_dp
        self.helix_adp_local_tp = helix_adp_local_tp
        if enable_lm_head_tp_in_adp:
            assert enable_attention_dp, "enable_lm_head_tp_in_adp requires enable_attention_dp"
        self.enable_lm_head_tp_in_adp = enable_lm_head_tp_in_adp
        self.rank = rank
        self.gpus_per_node = gpus_per_node

        self.pp_groups = []
        self.cp_groups = []
        self.tp_groups = []
        self.moe_cluster_groups = []
        self.moe_tp_groups = []
        self.moe_ep_groups = []

    def __eq__(self, other):
        if not isinstance(other, MappingBase):
            return NotImplemented

        return (self.world_size == other.world_size and self.rank == other.rank
                and self.gpus_per_node == other.gpus_per_node
                and self._mpi_rank_offset == other._mpi_rank_offset
                and self.cp_size == other.cp_size
                and self.tp_size == other.tp_size
                and self.moe_cluster_size == other.moe_cluster_size
                and self.pp_size == other.pp_size
                and self.pp_partition == other.pp_partition
                and self.moe_tp_size == other.moe_tp_size
                and self.moe_ep_size == other.moe_ep_size
                and self.attn_tp_size == other.attn_tp_size
                and self.attn_cp_size == other.attn_cp_size
                and self.cp_config == other.cp_config
                and self._dwdp_size == other._dwdp_size
                and self._dwdp_rank == other._dwdp_rank
                and self.moe_replica_size == other.moe_replica_size)

    def __hash__(self):
        return hash((
            self.world_size,
            self._mpi_rank_offset,
            self.rank,
            self.gpus_per_node,
            self.cp_size,
            self.tp_size,
            self.pp_size,
            self.moe_tp_size,
            self.moe_cluster_size,
            self.moe_ep_size,
            self.attn_tp_size,
            self.attn_cp_size,
            # note: we do not allow updating cp_config after initialization
            tuple(sorted(self.cp_config.items())),
            tuple(self.pp_partition) if self.pp_partition is not None else (),
            self._dwdp_size,
            self._dwdp_rank,
            self.moe_replica_size,
        ))

    @property
    def rank(self):
        return self._rank

    @rank.setter
    def rank(self, rank: int):
        # TODO(qijun): skip check for enable_attention_dp temporarily, will support attention_dp_size
        if not self.enable_attention_dp:
            start = self._mpi_rank_offset
            end = start + self.world_size
            if not isinstance(rank, int) or not start <= rank < end:
                raise ValueError(
                    f"Rank should be an integer between {start} and {end-1}, but got {rank}."
                )
        self._rank = rank

    @property
    def moe_group_rank(self) -> int:
        """This rank's index in its pipeline stage's MoE TP x cluster x EP group.

        The TP rank, except under Ulysses CP, whose MoE group spans the TP x CP
        ranks: there it is the TP-major, CP-minor flat rank.
        """
        if self.has_cp_ulysses():
            return self.tp_rank * self.cp_size + self.cp_rank
        return self.tp_rank

    @property
    def moe_tp_rank(self):
        return self.moe_group_rank // (self.moe_ep_size * self.moe_cluster_size)

    @property
    def moe_cluster_rank(self):
        return self.moe_group_rank % self.moe_cluster_size

    @property
    def moe_ep_rank(self):
        if self._dwdp_size > 1:
            return self._dwdp_moe_ep_rank
        return self.moe_group_rank % self.moe_ep_size

    @property
    def dwdp_size(self) -> int:
        return self._dwdp_size

    @property
    def dwdp_rank(self) -> int:
        return self._dwdp_rank

    @property
    def dwdp_enabled(self) -> bool:
        return self._dwdp_size > 1

    @property
    def moe_cluster_group(self):
        return self.moe_cluster_groups[self.pp_rank * self.moe_tp_size +
                                       self.moe_tp_rank]

    @property
    def node_rank(self):
        return self.rank // self.gpus_per_node

    @property
    def local_rank(self):
        return self.rank % self.gpus_per_node

    @property
    def _logical_rank(self) -> int:
        return self.rank - self._mpi_rank_offset

    @property
    def replica_world_size(self) -> int:
        return self.tp_size * self.pp_size * self.cp_size

    @property
    def moe_replica_rank(self) -> int:
        return self._logical_rank // self.replica_world_size if self.moe_replica_size > 1 else 0

    @property
    def moe_replica_group(self) -> list[int]:
        """World ranks holding the same partition in the other MoE replicas."""
        local_rank = self._logical_rank % self.replica_world_size
        return [
            self._mpi_rank_offset + local_rank + i * self.replica_world_size
            for i in range(self.moe_replica_size)
        ]

    @property
    def tp_group_index(self) -> int:
        return ((self.moe_replica_rank * self.pp_size + self.pp_rank) *
                self.cp_size + self.cp_rank)

    @property
    def dp_size(self):
        return self.tp_size if self.enable_attention_dp else 1

    @property
    def helix_repurposed_cp_size(self) -> int:
        return self._helix_repurposed_cp_size

    @property
    def tp_group_shares_requests(self) -> bool:
        """Whether every rank of the TP group serves the same requests.

        True without attention DP, and with it when the TP group is one helix
        CP group repurposed by repurpose_helix_cp_to_tp() (original tp_size 1).
        """
        return (not self.enable_attention_dp
                or 1 < self._helix_repurposed_cp_size == self.tp_size)

    def mapping_for_full_rows(self) -> "MappingBase":
        """Mapping for a module that runs on every row of its rank's batch.

        Under attention DP such a module is replicated, unless the TP group
        shares requests (helix + attention DP at tp_size 1): then it keeps
        TP sharding, and only token-sliced modules (FFN/MoE) use attention DP.
        """
        if not (self.enable_attention_dp and self.tp_group_shares_requests):
            return self
        mapping = copy.copy(self)
        mapping.enable_attention_dp = False
        mapping.enable_lm_head_tp_in_adp = False
        return mapping

    def has_cp_ulysses(self) -> bool:
        # cp_type defaults to ULYSSES when cp_config does not name one.
        return self.cp_size > 1 and self._cp_type == CpType.ULYSSES

    def has_cp_helix(self) -> bool:
        return self.cp_size > 1 and self._cp_type == CpType.HELIX

    def get_node_rank(self, rank: int):
        return rank // self.gpus_per_node

    def get_local_rank(self, rank: int):
        return rank % self.gpus_per_node

    def is_multi_node(self):
        return self.world_size > self.gpus_per_node

    def has_tp(self):
        return self.tp_size > 1

    def is_last_pp_rank(self):
        return self.pp_rank == self.pp_size - 1

    def is_second_last_pp_rank(self):
        return self.pp_rank == self.pp_size - 2

    def is_first_pp_rank(self):
        return self.pp_rank == 0

    def has_pp(self):
        return self.pp_size > 1

    def prev_pp_rank(self):
        return self._pp_neighbor(-1)

    def next_pp_rank(self):
        return self._pp_neighbor(1)

    def _pp_neighbor(self, direction: int) -> int:
        stride = self.tp_size * self.cp_size
        replica_base = (self._mpi_rank_offset +
                        self.moe_replica_rank * self.replica_world_size)
        return replica_base + (self.rank - replica_base +
                               direction * stride) % self.replica_world_size

    def is_last_cp_rank(self):
        return self.cp_rank == self.cp_size - 1

    def is_first_cp_rank(self):
        return self.cp_rank == 0

    def has_cp(self):
        return self.cp_size > 1

    def prev_cp_rank(self):
        # cp ranks are consecutive, so prev is rank - 1 with wraparound within cp group.
        if self.cp_rank == 0:
            return self.rank + self.cp_size - 1
        return self.rank - 1

    def next_cp_rank(self):
        # cp ranks are consecutive, so next is rank + 1 with wraparound within cp group.
        if self.cp_rank == self.cp_size - 1:
            return self.rank - self.cp_size + 1
        return self.rank + 1

    def has_moe_cluster(self):
        return self.moe_cluster_size > 1

    def has_moe_tp(self):
        return self.moe_tp_size > 1

    def has_moe_ep(self):
        return self.moe_ep_size > 1

    def pp_layers(self, num_layers: int) -> List[int]:
        if self.pp_partition is not None:
            if len(self.pp_partition) != self.pp_size:
                raise ValueError(
                    f"{len(self.pp_partition)=} does not match {self.pp_size=}."
                )
            if sum(self.pp_partition) != num_layers:
                raise ValueError(
                    f"{sum(self.pp_partition)=} does not match {num_layers=}.")
            return torch.arange(num_layers).split(
                self.pp_partition)[self.pp_rank].tolist()
        else:
            # If num_layers % pp_size = n != 0, first n ranks get one extra layer
            return torch.tensor_split(torch.arange(num_layers),
                                      self.pp_size)[self.pp_rank].tolist()

    def pp_rank_of_layer(self, layer_idx: int, num_layers: int) -> int:
        """Return pipeline-parallel rank that owns `layer_idx` for a model with `num_layers` layers.
        Mirrors the partitioning behavior in `pp_layers()`.
        """
        if layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(f"{layer_idx=} is out of range for {num_layers=}.")
        if not self.has_pp():
            return 0

        if self.pp_partition is not None:
            if len(self.pp_partition) != self.pp_size:
                raise ValueError(
                    f"{len(self.pp_partition)=} does not match {self.pp_size=}."
                )
            if sum(self.pp_partition) != num_layers:
                raise ValueError(
                    f"{sum(self.pp_partition)=} does not match {num_layers=}.")
            end = 0
            for pp_rank, n in enumerate(self.pp_partition):
                end += n
                if layer_idx < end:
                    return pp_rank
            raise RuntimeError("Unreachable: invalid pp_partition.")

        base, rem = divmod(num_layers, self.pp_size)
        if base == 0:
            # Matches torch.tensor_split: first `num_layers` ranks get one layer.
            return layer_idx
        cutoff = (base + 1) * rem
        if layer_idx < cutoff:
            return layer_idx // (base + 1)
        return rem + (layer_idx - cutoff) // base

    def ep_experts(self, num_experts: int) -> List[int]:
        assert self.cp_size == 1
        experts_per_rank = num_experts // self.moe_ep_size
        experts_range = range(self.moe_ep_rank * experts_per_rank,
                              (self.moe_ep_rank + 1) * experts_per_rank)
        return list(experts_range)

    @classmethod
    def from_dict(cls, mapping: dict):
        return cls(**mapping)

    def _world_args(self) -> dict:
        args = {
            'world_size': self.world_size,
            'rank': self.rank,
            'gpus_per_node': self.gpus_per_node,
        }
        if self._mpi_rank_offset:
            args['mpi_rank_offset'] = self._mpi_rank_offset
        if self.moe_replica_size != 1:
            args['moe_replica_size'] = self.moe_replica_size
        return args

    def to_dict(self):
        args = {
            **self._world_args(),
            'cp_size': self.cp_size,
            'tp_size': self.tp_size,
            'pp_size': self.pp_size,
            'moe_tp_size': self.moe_tp_size,
            'moe_cluster_size': self.moe_cluster_size,
            'moe_ep_size': self.moe_ep_size,
            'attn_tp_size': self.attn_tp_size,
            'attn_cp_size': self.attn_cp_size,
            'cp_config': self.cp_config,
            'enable_attention_dp': self.enable_attention_dp,
            'enable_lm_head_tp_in_adp': self.enable_lm_head_tp_in_adp,
            'dwdp_size': self._dwdp_size,
            'dwdp_rank': self._dwdp_rank,
            'helix_repurposed_cp_size': self._helix_repurposed_cp_size,
        }
        if self.helix_adp_local_tp:
            args['helix_adp_local_tp'] = True
        return args


class Mapping(MappingBase):
    """Map process ranks to parallel groups.

    With Helix and attention DP, set ``helix_adp_local_tp`` to shard recurrent
    state across the local CP group. When TP exceeds one, use the Python
    transceiver to transfer this state.

    A node with 8 GPUs, tp_size = 4, cp_size = 1, pp_size = 2

    2 tp groups:

    - [0, 1, 2, 3]
    - [4, 5, 6, 7]

    4 pp groups:

    - [0, 4]
    - [1, 5]
    - [2, 6]
    - [3, 7]

    A node with 8 GPUs, tp_size = 4, cp_size = 2, pp_size = 1

    4 cp groups:

    - [0, 1]
    - [2, 3]
    - [4, 5]
    - [6, 7]

    2 tp groups:

    - [0, 2, 4, 6]
    - [1, 3, 5, 7]

    A node with 8 GPUs, moe_tp_size = 2, moe_ep_size = 4

    4 moe_tp groups:

    - [0, 4]
    - [1, 5]
    - [2, 6]
    - [3, 7]

    2 moe_ep groups:

    - [0, 1, 2, 3]
    - [4, 5, 6, 7]

    2 nodes with 16 GPUs, moe_tp_size = 2, moe_ep_size = 4, pp_size = 2

    8 moe_tp groups:

    - [0 4]
    - [1 5]
    - [2 6]
    - [3 7]
    - [8 12]
    - [9 13]
    - [10 14]
    - [11 15]

    4 moe_ep groups:

    - [0, 1, 2, 3]
    - [4, 5, 6, 7]
    - [8, 9, 10, 11]
    - [12, 13, 14, 15]

    8 pp groups:

    - [0 8]
    - [1 9]
    - [2 10]
    - [3 11]
    - [4 12]
    - [5 13]
    - [6 14]
    - [7 15]

    2 nodes with 8 GPUs, tp_size 2, pp_size 2, cp_size 2

    4 cp groups:
    - [0, 1]
    - [2, 3]
    - [4, 5]
    - [6, 7]

    4 tp groups:
    - [0, 2]
    - [1, 3]
    - [4, 6]
    - [5, 7]

    4 pp groups:
    - [0, 4]
    - [1, 5]
    - [2, 6]
    - [3, 7]
    """

    moe_ep_group: list[int]

    def __new__(cls, *args, **kwargs):
        if mpi_disabled():
            return super().__new__(DeviceMeshTopology)
        else:
            return super().__new__(MpiTopology)

    # Intentionally repeated for type hints
    def __init__(
            self,
            world_size=1,
            rank=0,
            gpus_per_node=8,
            *,
            cp_size=1,
            cp_config=None,
            tp_size=1,
            pp_size=1,
            pp_partition=None,
            moe_cluster_size=-1,  # -1 means no moe
            moe_tp_size=-1,  # -1 means no moe
            moe_ep_size=-1,  # -1 means no moe
            attn_tp_size=-1,
            attn_cp_size=-1,
            enable_attention_dp=False,
            enable_lm_head_tp_in_adp=False,
            dwdp_size=0,
            dwdp_rank=0,
            helix_repurposed_cp_size=1,
            helix_adp_local_tp: bool = False,
            moe_replica_size: int = 1):
        super().__init__(world_size=world_size,
                         rank=rank,
                         gpus_per_node=gpus_per_node,
                         cp_size=cp_size,
                         cp_config=cp_config,
                         tp_size=tp_size,
                         pp_size=pp_size,
                         pp_partition=pp_partition,
                         moe_cluster_size=moe_cluster_size,
                         moe_tp_size=moe_tp_size,
                         moe_ep_size=moe_ep_size,
                         attn_tp_size=attn_tp_size,
                         attn_cp_size=attn_cp_size,
                         enable_attention_dp=enable_attention_dp,
                         enable_lm_head_tp_in_adp=enable_lm_head_tp_in_adp,
                         dwdp_size=dwdp_size,
                         dwdp_rank=dwdp_rank,
                         helix_repurposed_cp_size=helix_repurposed_cp_size,
                         helix_adp_local_tp=helix_adp_local_tp,
                         moe_replica_size=moe_replica_size)

    def repurpose_helix_cp_to_tp(self):
        # In helix parallelism, CP is relevant only for the attention layer. These ranks are repurposed to TP
        # for FFN layers.
        assert self.has_cp_helix()
        return Mapping(
            **self._world_args(),
            cp_size=1,
            cp_config={},
            tp_size=self.tp_size * self.cp_size,
            pp_size=self.pp_size,
            pp_partition=self.pp_partition,
            moe_cluster_size=self.moe_cluster_size,
            moe_tp_size=self.moe_tp_size,
            moe_ep_size=self.moe_ep_size,
            # attn_tp_size, attn_cp_size shall be set in the constructor of Mapping.
            enable_attention_dp=self.enable_attention_dp,
            enable_lm_head_tp_in_adp=self.enable_lm_head_tp_in_adp,
            dwdp_size=self._dwdp_size,
            dwdp_rank=self._dwdp_rank,
            helix_repurposed_cp_size=self.cp_size)

    def split_tp(self,
                 dp_size: int,
                 *,
                 enable_attention_dp: bool = False) -> "Mapping":
        """Split each TP group into ``dp_size`` groups of contiguous ranks.

        The returned mapping has TP size ``tp_size // dp_size``. Its PP
        dimension only counts the groups (``pp_size * dp_size`` of them), so
        collectives on its TP group stay inside one group. With CP, only a
        split into single ranks is allowed, and each CP rank is then its own
        group. CP config, PP partition and MoE settings are not copied.
        ``enable_attention_dp`` sets that flag on the returned mapping.
        """
        if dp_size <= 0 or self.tp_size % dp_size:
            raise ValueError(
                f"The split size must divide the tensor parallel size "
                f"({self.tp_size}), got {dp_size}.")
        tp_size = self.tp_size // dp_size
        if self.cp_size != 1 and tp_size != 1:
            # CP ranks sit between TP ranks, so a TP group is not contiguous.
            raise NotImplementedError(
                "Splitting the TP group with context parallel size > 1 "
                "requires one rank per group.")
        return Mapping(**self._world_args(),
                       tp_size=tp_size,
                       pp_size=self.replica_world_size // tp_size,
                       enable_attention_dp=enable_attention_dp)

    if TYPE_CHECKING:
        # Both concrete topologies provide these rank groups.
        @property
        def tp_group(self) -> list[int]:
            ...

        @property
        def pp_group(self) -> list[int]:
            ...

        @property
        def cp_group(self) -> list[int]:
            ...

        @property
        def moe_tp_group(self) -> list[int]:
            ...

        @property
        def moe_ep_group(self) -> list[int]:
            ...

        # DeviceMeshTopology supplies these names when MPI is disabled.
        @property
        def tp_group_name(self) -> str:
            ...

        @property
        def cp_group_name(self) -> str:
            ...

    # DeviceMesh specific methods
    @property
    def tp_group_pg(self) -> ProcessGroup:
        raise NotImplementedError("tp_group_pg is not implemented.")

    @property
    def pp_group_pg(self) -> ProcessGroup:
        raise NotImplementedError("pp_group_pg is not implemented.")

    @property
    def cp_group_pg(self) -> ProcessGroup:
        raise NotImplementedError("cp_group_pg is not implemented.")

    @property
    def moe_tp_group_pg(self) -> ProcessGroup:
        raise NotImplementedError("moe_tp_group_pg is not implemented.")

    @property
    def moe_ep_group_pg(self) -> ProcessGroup:
        raise NotImplementedError("moe_ep_group_pg is not implemented.")

    def build_mesh(self):
        raise NotImplementedError("build_mesh is not implemented.")


class MpiTopology(Mapping):
    """MPI mapping. ``mpi_rank_offset`` is the MPI rank of logical rank zero."""

    def __init__(self, *args, mpi_rank_offset: int = 0, **kwargs):
        self._mpi_rank_offset = mpi_rank_offset
        super().__init__(*args, **kwargs)
        self._init_parallel_groups()

    @property
    def tp_rank(self) -> int:
        return self._logical_rank // self.cp_size % self.tp_size

    @property
    def pp_rank(self) -> int:
        rank = self._logical_rank % self.replica_world_size
        return rank // (self.tp_size * self.cp_size)

    @property
    def cp_rank(self) -> int:
        return self._logical_rank % self.cp_size

    @property
    def tp_group(self) -> List[int]:
        return self.tp_groups[self.tp_group_index]

    @property
    def pp_group(self) -> List[int]:
        return self._replica_group(self.pp_groups,
                                   self.tp_rank * self.cp_size + self.cp_rank)

    @property
    def cp_group(self) -> List[int]:
        return self._replica_group(self.cp_groups,
                                   self.pp_rank * self.tp_size + self.tp_rank)

    @property
    def moe_tp_group(self) -> List[int]:
        return self._replica_group(
            self.moe_tp_groups,
            self.pp_rank * self.moe_cluster_size * self.moe_ep_size +
            self.moe_cluster_rank * self.moe_ep_size + self.moe_ep_rank)

    @property
    def moe_ep_group(self) -> List[int]:
        return self._replica_group(
            self.moe_ep_groups,
            self.pp_rank * self.moe_tp_size * self.moe_cluster_size +
            self.moe_tp_rank * self.moe_cluster_size + self.moe_cluster_rank)

    @property
    def moe_cluster_group(self) -> List[int]:
        return self._replica_group(
            self.moe_cluster_groups,
            self.pp_rank * self.moe_tp_size + self.moe_tp_rank)

    def _replica_group(self, groups: list[list[int]], index: int) -> list[int]:
        per_replica = len(groups) // self.moe_replica_size
        return groups[self.moe_replica_rank * per_replica + index]

    def _init_parallel_groups(self):
        # init pp group
        for i in range(self.tp_size * self.cp_size):
            ranks = range(i, self.replica_world_size,
                          self.tp_size * self.cp_size)
            self.pp_groups.append(list(ranks))

        # init cp group (consecutive ranks within each tp slice).
        for i in range(self.pp_size):
            for j in range(self.tp_size):
                ranks = range(
                    i * self.tp_size * self.cp_size + j * self.cp_size,
                    i * self.tp_size * self.cp_size + (j + 1) * self.cp_size)
                self.cp_groups.append(list(ranks))

        # init tp group (interleaved ranks with stride of cp_size).
        for i in range(self.pp_size):
            for j in range(self.cp_size):
                ranks = range(i * self.tp_size * self.cp_size + j,
                              (i + 1) * self.tp_size * self.cp_size + j,
                              self.cp_size)
                self.tp_groups.append(list(ranks))

        # init moe tp group
        for i in range(self.pp_size):
            for j in range(self.moe_cluster_size * self.moe_ep_size):
                ranks = range(i * self.moe_tp_cluster_ep_size + j,
                              (i + 1) * self.moe_tp_cluster_ep_size,
                              self.moe_cluster_size * self.moe_ep_size)
                self.moe_tp_groups.append(list(ranks))

        # init moe cluster group
        for i in range(self.pp_size):
            for j in range(self.moe_tp_size):
                ranks = range(
                    i * self.moe_tp_cluster_ep_size +
                    j * self.moe_cluster_size * self.moe_ep_size,
                    i * self.moe_tp_cluster_ep_size +
                    (j + 1) * self.moe_cluster_size * self.moe_ep_size)
                self.moe_cluster_groups.append(list(ranks))

        # init moe ep group
        for i in range(self.pp_size):
            for j in range(self.moe_tp_size):
                for k in range(self.moe_cluster_size):
                    ranks = range(
                        i * self.moe_tp_cluster_ep_size +
                        j * self.moe_cluster_size * self.moe_ep_size +
                        k * self.moe_ep_size, i * self.moe_tp_cluster_ep_size +
                        j * self.moe_cluster_size * self.moe_ep_size +
                        (k + 1) * self.moe_ep_size)
                    self.moe_ep_groups.append(list(ranks))

        if self._mpi_rank_offset or self.moe_replica_size > 1:
            for groups in (self.pp_groups, self.cp_groups, self.tp_groups,
                           self.moe_tp_groups, self.moe_cluster_groups,
                           self.moe_ep_groups):
                first_replica = tuple(groups)
                groups.clear()
                for replica in range(self.moe_replica_size):
                    offset = self._mpi_rank_offset + replica * self.replica_world_size
                    groups.extend([[rank + offset for rank in group]
                                   for group in first_replica])


class DeviceMeshTopology(DeviceMeshTopologyImpl, Mapping):
    """PyTorch DeviceMesh-based mapping implementation"""

    def __init__(self, *args, moe_replica_size: int = 1, **kwargs):
        _validate_moe_replica_size(moe_replica_size)
        if moe_replica_size != 1:
            raise ValueError("MoE replication currently requires MPI")
        assert mpi_disabled(
        ), "DeviceMeshTopology is only available in Ray orchestrator mode."

        super().__init__(*args, **kwargs)
