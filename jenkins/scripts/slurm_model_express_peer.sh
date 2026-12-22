#!/bin/bash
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

# The peer step of a two-node ModelExpress stage. It runs in the test container on the node
# without the test step. The job installs TensorRT-LLM in that container on both nodes in one
# step before this step starts. This step runs mx_peer_agent.py, which starts the donors that
# the cross-node tests request through the spool MX_E2E_PEER_DIR. mx_peer_start
# (slurm_model_express_services.sh) starts this step, and mx_peer_stop ends it.

set -xEeuo pipefail
trap 'rc=$?; echo "Error in file ${BASH_SOURCE[0]} on line $LINENO: $BASH_COMMAND (exit $rc)"; exit $rc' ERR

: "${MX_E2E_PEER_DIR:?MX_E2E_PEER_DIR is required}"

cd "$resourcePathNode"
llmSrcNode="$(realpath "$resourcePathNode/TensorRT-LLM/src")"

source "$llmSrcNode/jenkins/scripts/slurm_env_setup.sh"
slurm_setup_runtime_env
# The donors send the weights to the other node through NIXL.
slurm_apply_cluster_ucx_env

# Each donor starts its own MPI world, so the variables of this step's MPI and Slurm environment
# must not reach it. Unlike slurm_run.sh, this step keeps no SLURM_PROCID: nothing here reads it.
for v in ${!PMI@} ${!PMIX@} ${!MPI@} ${!OMPI@} ${!SLURM@}; do
    unset "$v"
done

modelExpressDefs="$llmSrcNode/tests/integration/defs/model_express"
cd "$modelExpressDefs"
exec python3 "$modelExpressDefs/mx_peer_agent.py" \
    --spool "$MX_E2E_PEER_DIR" \
    --worker "$modelExpressDefs/mx_e2e_worker.py"
