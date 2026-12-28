
cleanup_on_failure() {
    echo "Error: $1"
    scancel ${SLURM_JOB_ID}
    exit 1
}

mkdir -p $jobWorkspace
mkdir -p "$testOutputDir"

# Remove stale worker addresses and benchmark status from a previous run or requeue.
rm -rf "${testOutputDir:?}"/hostnames-*
rm -f "${testOutputDir:?}"/benchmark_status.*.txt

chmod +x $runScript
chmod +x $installScript

# Run installation on all nodes
echo "Running installation on all nodes..."
if ! srun "${srunArgs[@]}" $installScript &> $jobWorkspace/install.log; then
    cleanup_on_failure "Failed to run installation. Check $jobWorkspace/install.log"
fi
echo "Installation completed on all nodes"

# Deterministic node slices per server: gen servers take the first nodes,
# then ctx servers (same order the steps are started in). Both the cache
# transceiver precheck and the real server steps pin to these slices with
# `srun -w`, so the precheck exercises exactly the node pairs / NICs the
# real disaggregated test will use.
mapfile -t allNodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodeCursor=0
genNodeLists=()
for i in $(seq 0 $((numGenServers - 1))); do
    slice=("${allNodes[@]:$nodeCursor:$nodesPerGenServer}")
    genNodeLists+=("$(IFS=,; echo "${slice[*]}")")
    nodeCursor=$((nodeCursor + nodesPerGenServer))
done
ctxNodeLists=()
dwdpCtxNodeList=""
if [ "${TRTLLM_DISAGG_BENCHMARK_GEN_ONLY:-0}" != "1" ]; then
    if [ "${dwdpCtxSize:-0}" -gt 0 ]; then
        # DWDP: the ctx servers are the ranks of one MPI step, packed
        # $gpusPerNode per node across $dwdpCtxNodes nodes.
        slice=("${allNodes[@]:$nodeCursor:$dwdpCtxNodes}")
        dwdpCtxNodeList="$(IFS=,; echo "${slice[*]}")"
        nodeCursor=$((nodeCursor + dwdpCtxNodes))
    else
        for i in $(seq 0 $((numCtxServers - 1))); do
            slice=("${allNodes[@]:$nodeCursor:$nodesPerCtxServer}")
            ctxNodeLists+=("$(IFS=,; echo "${slice[*]}")")
            nodeCursor=$((nodeCursor + nodesPerCtxServer))
        done
    fi
fi
if [ "$nodeCursor" -gt "${#allNodes[@]}" ]; then
    cleanup_on_failure "Node slicing needs $nodeCursor nodes but the job only has ${#allNodes[@]} ($SLURM_JOB_NODELIST)"
fi

# Cache transceiver network precheck: same instance count / node slices /
# MPI topology / UCX env as the real ctx+gen server steps. On failure the
# stage aborts HERE, with per-instance verdicts + a synthetic junit entry,
# before any model bring-up. Functions come from slurm_ct_precheck_gate.sh,
# spliced in above this draft by submit.py. No-op unless ctPrecheckEnabled=1.
run_cache_transceiver_precheck

# The processes that wait for the server steps, which end shortly after the benchmark.
serverPids=()

# Start gen servers
echo "Starting gen servers..."
for i in $(seq 0 $((numGenServers - 1))); do
    gen_world_size=$((nodesPerGenServer * gpusPerNodePerGenServer))
    export DISAGG_SERVING_TYPE="GEN_$i"
    export pytestCommand="$pytestCommandGENWorker"
    # End-of-write sentinel: gen_server_$i.log is the srun's &> aggregate of
    # every gen-worker rank (the per-iter prev_device_step_time lines the
    # benchmark parses live only here, not in trtllm-serve.GEN_*.log). The
    # file descriptor is owned by this srun, so the log is only guaranteed
    # fully flushed once the srun is reaped. Run srun in the foreground of a
    # backgrounded subshell and touch gen_server_$i.done immediately after it
    # returns: the benchmark srun blocks on that sentinel before parsing, so
    # it never reads a truncated / not-yet-flushed log (nvbugs 6487036 /
    # 6487040). A stale sentinel from a re-run output dir is removed first.
    # Note: srun is foreground inside the subshell (not `srun ... &` + a
    # `kill -0` poll) so `touch` runs strictly after reap, with no
    # late-zombie race that could either skip or prematurely fire the signal.
    rm -f "$testOutputDir/gen_server_$i.done"
    (
        srun "${srunArgs[@]}" --mpi=pmix --kill-on-bad-exit=1 \
            -N $nodesPerGenServer \
            -w "${genNodeLists[$i]}" \
            --ntasks=$gen_world_size \
            --ntasks-per-node=$gpusPerNodePerGenServer \
            $runScript &> $testOutputDir/gen_server_$i.log
        touch "$testOutputDir/gen_server_$i.done"
    ) &
    serverPids+=($!)
    echo "Started gen server $i on ${genNodeLists[$i]}"
    sleep 5  # Wait for pyxis container namespace initialization to avoid race condition
done

# Start ctx servers (skip if gen_only_no_context mode)
if [ "${TRTLLM_DISAGG_BENCHMARK_GEN_ONLY:-0}" != "1" ] && [ "${dwdpCtxSize:-0}" -gt 0 ]; then
    # One MPI world for all ctx servers: DWDP shares expert weights between
    # them over MPI. Rank r of this step is ctx server r and logs to
    # trtllm-serve.CTX_<r>.*.log; this file is the step's combined output.
    echo "Starting $numCtxServers DWDP ctx servers as one MPI step..."
    export DISAGG_SERVING_TYPE="CTX_MPI"
    export pytestCommand="$pytestCommandCTXWorker"
    srun "${srunArgs[@]}" --mpi=pmix --kill-on-bad-exit=1 \
        -N $dwdpCtxNodes \
        -w "$dwdpCtxNodeList" \
        --ntasks=$numCtxServers \
        --ntasks-per-node=$gpusPerNode \
        $runScript &> $testOutputDir/ctx_server_mpi.log &
    serverPids+=($!)
    echo "Started DWDP ctx servers on $dwdpCtxNodeList"
    sleep 5  # Wait for pyxis container namespace initialization to avoid race condition
elif [ "${TRTLLM_DISAGG_BENCHMARK_GEN_ONLY:-0}" != "1" ]; then
    echo "Starting ctx servers..."
    for i in $(seq 0 $((numCtxServers - 1))); do
        ctx_world_size=$((nodesPerCtxServer * gpusPerNodePerCtxServer))
        export DISAGG_SERVING_TYPE="CTX_$i"
        export pytestCommand="$pytestCommandCTXWorker"
        srun "${srunArgs[@]}" --mpi=pmix --kill-on-bad-exit=1 \
            -N $nodesPerCtxServer \
            -w "${ctxNodeLists[$i]}" \
        --ntasks=$ctx_world_size \
        --ntasks-per-node=$gpusPerNodePerCtxServer \
            $runScript &> $testOutputDir/ctx_server_$i.log &
        serverPids+=($!)
        echo "Started ctx server $i on ${ctxNodeLists[$i]}"
        sleep 5  # Wait for pyxis container namespace initialization to avoid race condition
    done
else
    echo "Skipping ctx servers (gen_only_no_context mode)"
fi

sleep 5  # Wait for pyxis container namespace initialization to avoid race condition

# Start disagg server
echo "Starting disagg server..."
export DISAGG_SERVING_TYPE="DISAGG_SERVER"
export pytestCommand="$pytestCommandDisaggServer"
srun "${srunArgs[@]}" --kill-on-bad-exit=1 --overlap \
    -N 1 \
    --ntasks=1 \
    --ntasks-per-node=1 \
    $runScript &> $testOutputDir/disagg_server.log &
serverPids+=($!)
echo "Started disagg server"
sleep 5  # Wait for pyxis container namespace initialization to avoid race condition

# Start benchmark
echo "Starting benchmark..."
export DISAGG_SERVING_TYPE="BENCHMARK"
export pytestCommand="$pytestCommandBenchmark"
# Heartbeat: keep the job log growing so CI's no-output watchdog doesn't cancel long runs.
(
    set +xeE +o pipefail
    trap - ERR
    while sleep 600; do
        echo "[heartbeat $(date '+%F %T')] $(tail -c 200 "$testOutputDir"/trtllm-benchmark.*.log 2>/dev/null | tr '\r' '\n' | tail -n 1)"
    done
) &
heartbeatPid=$!
if ! srun "${srunArgs[@]}" --kill-on-bad-exit=1 --overlap \
    -N 1 \
    --ntasks=1 \
    --ntasks-per-node=1 \
    $runScript; then
    kill $heartbeatPid 2>/dev/null || true
    cleanup_on_failure "Benchmark failed. See slurm-${SLURM_JOB_ID}.out"
fi
kill $heartbeatPid 2>/dev/null || true

echo "Disagg server and benchmark completed successfully"

# A post-merge run adds the kernels that its servers built to the kernel cache store
# (jenkins/scripts/slurm_kernel_cache.sh), on one task of each node. A server can still be writing
# a kernel until its step ends, so the store waits for every server step to end, 15 minutes at
# most. It adds nothing unless every server step ended with exit code 0.
if [ -n "${TRTLLM_CI_KERNEL_CACHE_NAME:-}" ]; then
    kernelCacheDeadline=$((SECONDS + 900))
    serversRunning=1
    while [ "$serversRunning" -eq 1 ] && [ "$SECONDS" -lt "$kernelCacheDeadline" ]; do
        serversRunning=0
        for serverPid in "${serverPids[@]}"; do
            if kill -0 "$serverPid" 2>/dev/null; then
                serversRunning=1
            fi
        done
        if [ "$serversRunning" -eq 1 ]; then
            sleep 5
        fi
    done
    serversFailed=0
    if [ "$serversRunning" -eq 0 ]; then
        for serverPid in "${serverPids[@]}"; do
            wait "$serverPid" || serversFailed=1
        done
    fi
    if [ "$serversRunning" -eq 1 ]; then
        echo "Not storing the kernels: a server step still runs 15 minutes after the benchmark"
    elif [ "$serversFailed" -eq 1 ]; then
        echo "Not storing the kernels: a server step ended with an exit code other than 0"
    else
        srun "${srunArgs[@]}" --overlap \
            -N "$SLURM_JOB_NUM_NODES" \
            --ntasks="$SLURM_JOB_NUM_NODES" \
            --ntasks-per-node=1 \
            bash -c 'source "$llmSrcNode/jenkins/scripts/slurm_kernel_cache.sh" && kernel_cache_store_node' ||
            echo "Storing the kernels failed"
    fi
fi
echo "Total runtime: $SECONDS seconds"
