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

# Set up error handling
set -xEeuo pipefail
trap 'rc=$?; echo "Error in file ${BASH_SOURCE[0]} on line $LINENO: $BASH_COMMAND (exit $rc)"; exit $rc' ERR

_run_phase_now_ms() {
    local ms
    ms=$(date +%s%3N 2>/dev/null || true)
    if [[ "$ms" =~ ^[0-9]{13,}$ ]]; then
        echo "$ms"
    else
        echo "$(date +%s)000"
    fi
}

_emit_run_phase_line() {
    if [ "${SLURM_PROCID:-0}" -ne 0 ] || [ -z "${jobWorkspace:-}" ]; then
        return 0
    fi
    mkdir -p "$jobWorkspace" 2>/dev/null || true
    printf '%s\n' "$1" >> "$jobWorkspace/phase_timeline.jsonl" 2>/dev/null || true
}

_emit_run_phase_line "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"script_start\",\"ts_ms\":$(_run_phase_now_ms)}"

cd $resourcePathNode
llmSrcNode=$resourcePathNode/TensorRT-LLM/src

# Only the first process will set the git config
if [ $SLURM_PROCID -eq 0 ]; then
    # Update HOME/.gitconfig
    if ! git config --global --get-all safe.directory | grep -Fxq "*"; then
        git config --global --add safe.directory "*"
    fi
fi

# Aggregated mode and infrastructure dry runs install in slurm_run.sh.
# Disaggregated mode will run install separately in slurm_install.sh
if [[ "${infraDryRun:-false}" == "true" || "$stageName" != *Disagg* ]]; then
    installScriptPath="$(dirname "${BASH_SOURCE[0]}")/$(basename "${BASH_SOURCE[0]}" | sed 's/slurm_run\.sh/slurm_install.sh/')"
    source "$installScriptPath"
    slurm_install_setup
fi

if [[ "$stageName" == *GB200* ]]; then
    echo "Checking Coherent GPU mapping (for GB200)..."
    grep Coherent /proc/driver/nvidia/params || echo "Unable to grep Coherent from /proc/driver/nvidia/params"
fi

llmapiLaunchScript="$llmSrcNode/tensorrt_llm/llmapi/trtllm-llmapi-launch"
chmod +x $llmapiLaunchScript
cd $llmSrcNode/tests/integration/defs

# Every rank needs the test sources importable, not just rank 0. Rank 0 runs
# pytest, whose pythonpath ini setting (tests/integration/defs/pytest.ini sets
# `pythonpath = ../../`, i.e. the tests/ root) plus rootdir handling puts both
# tests/ and tests/integration on sys.path; ranks 1..N run the mgmn_worker_node
# started by trtllm-llmapi-launch, a bare MPI worker that unpickles
# request-attached objects the tests define (for example the logits processors
# in `defs.accuracy.accuracy_core`) and otherwise dies with
# "ModuleNotFoundError: No module named 'defs'". tests/ is needed too:
# importing `defs.accuracy.accuracy_core` pulls in `defs.conftest`, which
# imports the `test_common` package that lives at tests/test_common.
# Single-node stages never see any of this because MpiPoolSession spawns its
# workers with rank 0's sys.path.
export PYTHONPATH="$llmSrcNode/tests/integration:$llmSrcNode/tests${PYTHONPATH:+:$PYTHONPATH}"

# Wheel path for the CBTS .coveragerc @TRTLLM_WHEEL_PATH@ substitution below.
trtllmWhlPath=$(pip3 show tensorrt_llm | grep Location | cut -d ' ' -f 2)
trtllmWhlPath=$(echo "$trtllmWhlPath" | sed 's/[[:space:]]+/_/g')
echo "TRTLLM WHEEL PATH: $trtllmWhlPath"

# Only the first process will save the coverage config file
if [ $SLURM_PROCID -eq 0 ]; then
    sed -i "s|@TRTLLM_WHEEL_PATH@|$trtllmWhlPath|g" "$coverageConfigFile"
else
    # Sleep 30 seconds to wait for the coverage config file to be saved
    sleep 30
fi

# Attach prebuilt CBTS native CUDA/Torch runtime hooks packaged in the main CI tarball
# (falling back to in-container compilation only when absent) when this stage rendered a
# non-empty .coveragerc (non-CBTS stages leave an empty file). Runs inside the srun
# container so image-defined LD_PRELOAD entries are preserved intact.
if [ -s "${coverageConfigFile:-}" ]; then
    mkdir -p /tmp/cbts_native 2>/dev/null || true
    cbtsPrebuiltDir=""
    for _cbts_cand in \
        "${resourcePathNode:-}/TensorRT-LLM/attribution/cbts_native" \
        "${llmSrcNode:-}/../attribution/cbts_native" \
        "${llmSrcNode:-}/attribution/cbts_native"; do
        if [ -n "$_cbts_cand" ] && [ -d "$_cbts_cand" ]; then
            cbtsPrebuiltDir="$_cbts_cand"
            break
        fi
    done
    if [ ! -f /tmp/cbts_native/libcbts_cuda_hook.so ] && [ -n "$cbtsPrebuiltDir" ] && [ -f "$cbtsPrebuiltDir/libcbts_cuda_hook.so" ]; then
        _cbts_tmp_cuda="/tmp/cbts_native/.tmp-libcbts_cuda_hook.so.$$.${SLURM_PROCID:-0}"
        if cp -f "$cbtsPrebuiltDir/libcbts_cuda_hook.so" "$_cbts_tmp_cuda" 2>/dev/null; then
            chmod 755 "$_cbts_tmp_cuda" 2>/dev/null || true
            mv -f "$_cbts_tmp_cuda" /tmp/cbts_native/libcbts_cuda_hook.so 2>/dev/null || rm -f "$_cbts_tmp_cuda"
        fi
    fi
    if [ ! -f /tmp/cbts_native/libcbts_cuda_hook.so ]; then
        PYTHONPATH="$llmSrcNode/jenkins/scripts/cbts${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
            'from cbts.coverage.collection.native_runtime import build_cuda_preload_hook; build_cuda_preload_hook("/tmp/cbts_native/libcbts_cuda_hook.so")' || true
    fi
    if [ ! -f /tmp/cbts_native/_cbts_torch_dispatch.so ] && [ -n "$cbtsPrebuiltDir" ] && [ -f "$cbtsPrebuiltDir/_cbts_torch_dispatch.so" ]; then
        _cbts_tmp_torch="/tmp/cbts_native/.tmp-_cbts_torch_dispatch.so.$$.${SLURM_PROCID:-0}"
        if cp -f "$cbtsPrebuiltDir/_cbts_torch_dispatch.so" "$_cbts_tmp_torch" 2>/dev/null; then
            chmod 755 "$_cbts_tmp_torch" 2>/dev/null || true
            mv -f "$_cbts_tmp_torch" /tmp/cbts_native/_cbts_torch_dispatch.so 2>/dev/null || rm -f "$_cbts_tmp_torch"
        fi
    fi
    if [ ! -f /tmp/cbts_native/_cbts_torch_dispatch.so ]; then
        PYTHONPATH="$llmSrcNode/jenkins/scripts/cbts${PYTHONPATH:+:$PYTHONPATH}" python3 -c \
            'from cbts.coverage.collection.native_runtime import build_torch_dispatch_hook; build_torch_dispatch_hook("/tmp/cbts_native/_cbts_torch_dispatch.so")' || true
    fi
    if [ -f /tmp/cbts_native/libcbts_cuda_hook.so ]; then
        case ":${LD_PRELOAD:-}:" in
            *":/tmp/cbts_native/libcbts_cuda_hook.so:"*) ;;
            *) export LD_PRELOAD="/tmp/cbts_native/libcbts_cuda_hook.so${LD_PRELOAD:+:$LD_PRELOAD}" ;;
        esac
    fi
    if [ -f /tmp/cbts_native/_cbts_torch_dispatch.so ]; then
        export CBTS_TORCH_DISPATCH_SO="/tmp/cbts_native/_cbts_torch_dispatch.so"
    fi
fi

# Library path + UCX/PMIx fixups shared with the disagg cache-transceiver
# precheck (slurm_precheck_run.sh) -- keeping them in one place guarantees the
# precheck observes the same network environment as the real test steps.
source "$llmSrcNode/jenkins/scripts/slurm_env_setup.sh"
slurm_setup_runtime_env
echo "Library Path:"
echo "$LD_LIBRARY_PATH"
# Redact secret values here so they do not leak into the job log
env | sort | sed -E 's/^([^=]*(TOKEN|SECRET|PASSWORD|CREDENTIALS)[^=]*)=.*/\1=<redacted>/'

echo "Full Command: $pytestCommand"

# For single-node test runs or disaggregated benchmark/server runs, clear all
# environment variables related to Slurm and MPI. This prevents test processes
# (e.g., pytest) from incorrectly initializing MPI when running under a
# single-node srun environment.
# TODO: check if we can take advantage of --export=None arg when execute srun instead
# of unset them in the script
if [ "${SLURM_JOB_NUM_NODES:-1}" -eq 1 ] || \
   [ "${DISAGG_SERVING_TYPE:-}" == "BENCHMARK" ] || \
   [ "${DISAGG_SERVING_TYPE:-}" == "DISAGG_SERVER" ]; then
    for v in ${!PMI@} ${!PMIX@} ${!MPI@} ${!OMPI@} ${!SLURM@}; do
        if [ "$v" != "SLURM_PROCID" ]; then
            unset "$v"
        fi
    done
fi

# The install lock in slurm_install.sh lives under $resourcePathNode (/tmp), so it
# is node-local: its wait loop only fences $SLURM_LOCALID peers on the same node,
# and a node can never observe another node's lock. Nothing else stops one node
# from reaching `eval $pytestCommand` below while another is still installing, and
# the per-rank work above skews the ranks further (non-zero ranks cover the
# coverage-config write with a blind `sleep 30`, and slurm_setup_runtime_env shells
# out to pip3). Pytest's first action is `import tensorrt_llm`, whose module-scope
# MPI collective must be entered by every rank; under --mpi=pmix -- added exactly
# when nodeCount > 1 -- that collective has a 300s fence timeout, so the skew
# aborts every rank instead of merely running late. Fence every rank on the shared
# $jobWorkspace so they enter pytest together.
slurm_wait_all_ranks() {
    local numRanks="${SLURM_NTASKS:-1}"
    if [ "$numRanks" -le 1 ] || [ -z "${jobWorkspace:-}" ]; then
        return 0
    fi

    # Keyed per job *and* per step: $jobWorkspace outlives a single step, so
    # markers from another job, or from an earlier step of this job, must not
    # satisfy the count. Slurm assigns one step id per step across all of its
    # nodes, so every rank of a step agrees on this path.
    local readyDir="$jobWorkspace/run_ready_job_${SLURM_JOB_ID:-local}_step_${SLURM_STEP_ID:-0}"
    mkdir -p "$readyDir"
    touch "$readyDir/rank_${SLURM_PROCID}.ready"

    # Bounded so a dead rank fails the stage loudly instead of hanging until the
    # partition walltime kills it. This bounds arrival skew between ranks (each
    # rank's deadline starts after its own install finished) -- comfortably above
    # the  ~10min skew seen in the bug -  not any single install-phase timeout;
    # in slurm_install.sh so a merely slow rank still releases the barrier.
    local timeoutSecs=3600
    local deadline=$((SECONDS + timeoutSecs))
    local markers ready
    while true; do
        # Counted with a glob rather than `ls | wc -l`: under `set -Eeuo pipefail` a
        # failing `ls` propagates into the assignment and fires the ERR trap. The
        # touch above guarantees at least one match, so no nullglob is needed.
        markers=("$readyDir"/*.ready)
        ready=${#markers[@]}
        if [ "$ready" -ge "$numRanks" ]; then
            return 0
        fi
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "ERROR: rank ${SLURM_PROCID} timed out after ${timeoutSecs}s waiting for" \
                 "all $numRanks ranks to be ready; ready: $ready/$numRanks"
            return 1
        fi
        echo "(Waiting for all $numRanks ranks to be ready) ready: $ready/$numRanks"
        sleep 10
    done
}

_sync_ntasks="${SLURM_NTASKS:-1}"
_sync_start_ms=$(_run_phase_now_ms)
slurm_wait_all_ranks
if [ "$_sync_ntasks" -gt 1 ]; then
    _emit_run_phase_line "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"rank_sync\",\"start_ms\":${_sync_start_ms},\"end_ms\":$(_run_phase_now_ms),\"meta\":{\"ntasks\":${_sync_ntasks}}}"
fi

# Turn off "exit on error" so the following lines always run
set +e

pytest_exit_code=0

if [ "${useRunTests:-false}" = "true" ]; then
    # Single-node stages: run_tests.py renders the shard and runs regular,
    # isolated and rerun pytest sessions, then merges the results.
    runTestsArgs=(
        python3 "$llmSrcNode/jenkins/scripts/run_tests.py"
        --test-db-list "$testListPathNode"
        --splits "${testSplits:-1}"
        --group "${testGroup:-1}"
        --pytest-base-cmd "$pytestCommand"
        --stage-name "$stageName"
        --output-dir "$jobWorkspace"
        --working-dir "$llmSrcNode/tests/integration/defs"
        --fail-signatures "${failSignaturesList:-}"
    )
    if [ -n "${testDurationsPath:-}" ]; then
        runTestsArgs+=(--durations-path "$testDurationsPath")
    fi
    for target in ${pytestTargets:-}; do
        runTestsArgs+=(--pytest-target "$target")
    done
    "${runTestsArgs[@]}" || pytest_exit_code=$?
else
    # Multi-node and perf-sanity launches: pytestCommand carries the test list,
    # shard and trtllm-llmapi-launch, so every rank runs it as a single session.
    eval "$pytestCommand || pytest_exit_code=\$?"
fi
echo "Rank${SLURM_PROCID} Pytest finished execution with exit code $pytest_exit_code"
if [ "${SLURM_PROCID:-0}" -eq 0 ]; then
    _drain_start_ms=$(_run_phase_now_ms)
    python3 "$llmSrcNode/tests/test_common/s3_output.py" \
        --drain-spool "$jobWorkspace" || true
    _emit_run_phase_line "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"post_pytest_drain\",\"start_ms\":${_drain_start_ms},\"end_ms\":$(_run_phase_now_ms),\"meta\":{\"pytest_exit_code\":${pytest_exit_code}}}"
fi

# Only single-task pytest failures are eligible for a TOT waive check. The refresh
# also verifies report completeness; this file carries the compute-node GPU SM.
if [ "${SLURM_PROCID:-0}" -eq 0 ] && [ "${SLURM_NTASKS:-1}" -eq 1 ] && \
        { [ "$pytest_exit_code" -eq 1 ] || \
          { [ "${useRunTests:-false}" = "true" ] && [ "$pytest_exit_code" -eq 4 ]; }; }; then
    timeout 10s nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 \
        > "$jobWorkspace/tot_waive_eligible.txt" || true
fi

echo "Rank${SLURM_PROCID} Final Slurm run finished execution with exit code $pytest_exit_code"
exit $pytest_exit_code
