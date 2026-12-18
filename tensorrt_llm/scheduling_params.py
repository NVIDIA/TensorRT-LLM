# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

AgentHierarchy = List[Tuple[str, int]]


@dataclass(slots=True, kw_only=True)
class SchedulingParams:
    """Schedule parameters.

    Args:
        attention_dp_rank (int): The rank of target attention dp
        attention_dp_relax (bool): Whether to allow the request to be scheduled to other attention dp for better
            throughput. Defaults to True.
        agent_hierarchy (AgentHierarchy): Path of (agent_type, node_id) tuples
            identifying this request's position in an agent execution tree.
            Used by the batch scheduler for hierarchy-aware scheduling.
        subagent_affinity_id (str): Parent-session routing key supplied by the
            chat-completions server for conversation-aware attention-DP affinity.
        prefix_source (Dict[str, Any]): Advisory hint, set by the disaggregated
            orchestrator only on a context request it moved away from the
            server that computed the conversation's previous turn. Keys:
            ``owner_ctx_endpoint`` (str), ``owner_dp_rank`` (Optional[int]),
            ``owner_ctx_request_id`` (Optional[int]) and ``num_tokens`` (int,
            estimated prefix length held by that server).
        kv_l1_hint (dict): The disaggregated frontend's cross-worker donor hint
            of a context-only request ({"ep", "t", "w", "r"}; TRTLLM_KV_L1_GLOBAL):
            the side channel of the context rank of another worker that holds the
            longest cached prefix, and its estimated tokens.
    """

    attention_dp_rank: Optional[int] = None
    attention_dp_relax: bool = True
    agent_hierarchy: Optional[AgentHierarchy] = None
    subagent_affinity_id: Optional[str] = None
    prefix_source: Optional[Dict[str, Any]] = None
    kv_l1_hint: Optional[Dict[str, Any]] = None
