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

# Shared runtime-environment setup for SLURM test steps. Sourced by
# slurm_run.sh (real test steps) AND by
# jenkins/scripts/perf/disaggregated/slurm_precheck_run.sh (the cache
# transceiver precheck), so both run with IDENTICAL library paths and
# UCX/PMIx fixups -- the precheck must observe exactly the network
# environment the real disaggregated workers will use. Keep any change here
# valid for both callers.

slurm_preload_system_nvrtc() {
    # Workaround for a wheel/PyTorch NVRTC packaging mismatch on bare Ubuntu sanity stages.
    # SANITY_EXTRA_TORCH_ARGS installs a public PyTorch wheel whose libtorch_cuda.so
    # DT_RPATH loads an older Python nvidia-cuda-nvrtc first.
    # DT_RPATH overrides LD_LIBRARY_PATH, so SM100 FMHA JIT compiles newer bundled CUDA
    # headers with the older NVRTC and fails.
    # Preload the system CUDA toolkit libnvrtc ahead of libtorch_cuda.so.
    # Remove this workaround after upgrading PyTorch to match the system CUDA toolkit
    # or fixing the FMHA packaging mismatch.
    if [[ "${SANITY_IS_DLFW:-false}" == "true" || -z "${SANITY_EXTRA_TORCH_ARGS:-}" ]]; then
        return 0
    fi

    local nvrtc_lib="" candidate
    for candidate in /usr/local/cuda/lib64/libnvrtc.so.[0-9]*; do
        if [[ "$candidate" =~ /libnvrtc\.so\.[0-9]+$ && -f "$candidate" ]]; then
            nvrtc_lib="$candidate"
            break
        fi
    done
    if [[ -z "$nvrtc_lib" ]]; then
        return 0
    fi

    local preload="${LD_PRELOAD:-}"
    local normalized=":${preload// /:}"
    normalized="${normalized}:"
    if [[ "$normalized" != *":$nvrtc_lib:"* ]]; then
        while [[ "$preload" == :* ]]; do preload="${preload#:}"; done
        while [[ "$preload" == *: ]]; do preload="${preload%:}"; done
        preload="${nvrtc_lib}${preload:+:$preload}"
        export LD_PRELOAD="$preload"
        echo "Preloaded system CUDA NVRTC ahead of PyTorch DT_RPATH: LD_PRELOAD=$LD_PRELOAD"
    fi
}

slurm_setup_runtime_env() {
    # Prepend the installed tensorrt_llm wheel's libs to LD_LIBRARY_PATH.
    local containerPipLLMLibPath
    containerPipLLMLibPath=$(pip3 show tensorrt_llm | grep "Location" | awk -F ":" '{ gsub(/ /, "", $2); print $2"/tensorrt_llm/libs"}')
    containerPipLLMLibPath=$(echo "$containerPipLLMLibPath" | sed 's/[[:space:]]+/_/g')
    local containerLDLibPath="${LD_LIBRARY_PATH:-}"
    containerLDLibPath=$(echo "$containerLDLibPath" | sed 's/[[:space:]]+/_/g')
    if [[ ":$containerLDLibPath:" != *":$containerPipLLMLibPath:"* ]]; then
        containerLDLibPath="$containerPipLLMLibPath:$containerLDLibPath"
        containerLDLibPath="${containerLDLibPath%:}"
    fi
    local imageUcxLibPath="${1:-/usr/local/ucx/lib}"
    local imageNixlPluginDir="${2:-/opt/nvidia/nvda_nixl/lib/$(uname -m)-linux-gnu/plugins}"
    local imageUcxModuleDir="$imageUcxLibPath/ucx"
    local wheelUcxLibPath="${containerPipLLMLibPath}/ucx"
    # Use the UCX installation that the image builds NIXL against.
    if [[ -d "$imageNixlPluginDir" && -d "$imageUcxModuleDir" ]]; then
        if [[ ":$containerLDLibPath:" != ":$imageUcxLibPath:"* ]]; then
            containerLDLibPath="$imageUcxLibPath${containerLDLibPath:+:$containerLDLibPath}"
        fi
        export UCX_MODULE_DIR="$imageUcxModuleDir"
        echo "Using image UCX for NIXL: $imageUcxLibPath"
    elif [[ -d "$wheelUcxLibPath" && ":$containerLDLibPath:" != *":$wheelUcxLibPath:"* ]]; then
        containerLDLibPath="$wheelUcxLibPath${containerLDLibPath:+:$containerLDLibPath}"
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

    slurm_preload_system_nvrtc
}
