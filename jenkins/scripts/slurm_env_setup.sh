#!/bin/bash

# Shared runtime-environment setup for SLURM test steps. Sourced by
# slurm_run.sh (real test steps), by
# jenkins/scripts/perf/disaggregated/slurm_precheck_run.sh (the cache
# transceiver precheck), and by slurm_model_express_peer.sh (the peer step of a
# two-node ModelExpress job), so they run with IDENTICAL library paths and
# UCX/PMIx fixups -- the precheck must observe exactly the network
# environment the real disaggregated workers will use. Keep any change here
# valid for every caller.

slurm_setup_runtime_env() {
    # Prepend the installed tensorrt_llm wheel's libs to LD_LIBRARY_PATH.
    local containerPipLLMLibPath
    containerPipLLMLibPath=$(pip3 show tensorrt_llm | grep "Location" | awk -F ":" '{ gsub(/ /, "", $2); print $2"/tensorrt_llm/libs"}')
    containerPipLLMLibPath=$(echo "$containerPipLLMLibPath" | sed 's/[[:space:]]+/_/g')
    local containerLDLibPath="${LD_LIBRARY_PATH:-}"
    containerLDLibPath=$(echo "$containerLDLibPath" | sed 's/[[:space:]]+/_/g')
    if [[ "$containerLDLibPath" != *"$containerPipLLMLibPath"* ]]; then
        containerLDLibPath="$containerPipLLMLibPath:$containerLDLibPath"
        containerLDLibPath="${containerLDLibPath%:}"
    fi
    export LD_LIBRARY_PATH=$containerLDLibPath

    # Slurm ENROOT/pyxis may inject UCX_TLS=tcp from the host MPI stack
    # (intended for host-only MPI jobs). That disables CUDA transports and
    # breaks NIXL GPU memory registration. Unset it so UCX can auto-select.
    if [ "${UCX_TLS:-}" = "tcp" ]; then
        unset UCX_TLS
        echo "Unset UCX_TLS (cluster injected UCX_TLS=tcp)"
    fi

    # Some clusters (e.g. oci-ord) inject IB/RoCE UCX settings (UCX_NET_DEVICES=mlx5_*,
    # UCX_TLS=all, UCX_IB_TRAFFIC_CLASS=...) that fail ibv_create_ah for single-node
    # local MPI/UCX traffic. On single-node jobs, switch to local transports (matching
    # slurm_jenkins_agent_setup_enroot.sh and single_host_ucx_env()).
    if [ "${SLURM_JOB_NUM_NODES:-1}" -eq 1 ] && [[ "${UCX_NET_DEVICES:-}" == *mlx5_* ]]; then
        export UCX_TLS="sm,self,cuda_copy,cuda_ipc,tcp"
        export UCX_NET_DEVICES="lo"
        unset UCX_IB_TRAFFIC_CLASS UCX_IB_ROCE_LOCAL_SUBNET UCX_IB_NUM_PATHS UCX_MAX_EAGER_RAILS UCX_MAX_RNDV_RAILS
        echo "Overrode single-node IB UCX config to local transports (UCX_TLS=$UCX_TLS, UCX_NET_DEVICES=$UCX_NET_DEVICES)"
    fi

    # Force PMIx to use the in-memory hash GDS instead of ds12/ds21
    # shared-memory. Under `srun --mpi=pmix` with the DLFW 26.04 OpenMPI
    # build, the shared-memory GDS modes can fail to publish UCX worker
    # addresses across nodes, producing:
    #   pml_ucx.c:178  Error: Failed to receive UCX worker address: Not found (-13)
    #   pml_ucx.c:482  Error: Failed to resolve UCX endpoint for rank N
    # See https://github.com/open-mpi/ompi/issues/6981. Setting this is a
    # no-op when PMIx isn't used.
    export PMIX_MCA_gds=hash
}

# Applies the UCX rules of tests/test_common/cluster_env.py for the job's cluster and the GPU
# type of the stage, as the PerfSanity workers get them from get_ucx_tls_cmd(). The two steps of
# a two-node ModelExpress job call it, so that NIXL can send the weights between the nodes.
# Call it before SLURM_CLUSTER_NAME is cleared. Needs llmSrcNode and stageName.
slurm_apply_cluster_ucx_env() {
    local ucxCommand
    ucxCommand=$(python3 -c '
import sys
sys.path.insert(0, sys.argv[1])
from test_common.cluster_env import get_ucx_tls_cmd, gpu_type_from_stage_name
print(get_ucx_tls_cmd(sys.argv[2], gpu_type_from_stage_name(sys.argv[3])))
' "$llmSrcNode/tests" "${SLURM_CLUSTER_NAME:-}" "${stageName:-}")
    ucxCommand="${ucxCommand% &&}"
    echo "UCX settings of cluster '${SLURM_CLUSTER_NAME:-}': $ucxCommand"
    eval "$ucxCommand"
}
