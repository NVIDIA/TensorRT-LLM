
cleanup_on_failure() {
    echo "Error: $1"
    scancel ${SLURM_JOB_ID}
    exit 1
}

mkdir -p $jobWorkspace
mkdir -p "$testOutputDir"
chmod +x $runScript

# Run aggregated test
echo "Starting aggregated test..."
world_size=${world_size:-$((totalNodes * gpusPerNodePerServer))}

# Add --mpi=pmix only for multi-rank launches with no --mpi option already in srunArgs.
mpiArg=""
if [ "$world_size" -gt 1 ]; then
    mpiArg="--mpi=pmix"
    for srunArg in "${srunArgs[@]}"; do
        case "$srunArg" in
            --mpi=*) mpiArg="" ;;
        esac
    done
fi

run_aggregated_srun() {
    srun "${srunArgs[@]}" $mpiArg --kill-on-bad-exit=1 \
        -N $totalNodes \
        --ntasks=$world_size \
        --ntasks-per-node=$gpusPerNodePerServer \
        "$@"
}

if [ "${TRTLLM_DISAGG_BENCHMARK_GEN_ONLY:-0}" = "1" ]; then
    # test_perf_sanity.py reads the gen worker's per-iteration rows from
    # gen_server_0.log on task 0's node, inside this step, as soon as its
    # trtllm-serve exits. Rank 0's executor logs those rows from task 0's MPI
    # leader process, so task 0 appends its own output to gen_server_0.log
    # itself, on that node. srun would write it from the batch host, which need
    # not be task 0's node, and over NFS appends from another host are not
    # guaranteed to be visible to that read. The other tasks' output goes
    # through srun into its own file, so only task 0's node writes
    # gen_server_0.log.
    genWorkerLog="$testOutputDir/gen_server_0.log"
    genOtherTasksLog="$testOutputDir/gen_server_0.other_tasks.log"
    rm -f "$genWorkerLog" "$genOtherTasksLog"
    echo "gen_only_no_context: task 0 output -> $genWorkerLog, other tasks -> $genOtherTasksLog"
    if ! run_aggregated_srun /bin/sh -c \
            'if [ "${SLURM_PROCID:-0}" -eq 0 ]; then exec >> "$1" 2>&1; fi; exec "$2"' \
            sh "$genWorkerLog" "$runScript" >> "$genOtherTasksLog" 2>&1; then
        for log in "$genWorkerLog" "$genOtherTasksLog"; do
            echo "--- tail -n 200 $log ---"
            tail -n 200 "$log" || true
        done
        cleanup_on_failure "Aggregated test failed. See $genWorkerLog and $genOtherTasksLog"
    fi
elif ! run_aggregated_srun $runScript; then
    cleanup_on_failure "Aggregated test failed. See slurm-${SLURM_JOB_ID}.out"
fi

echo "Aggregated test completed successfully"
echo "Total runtime: $SECONDS seconds"
