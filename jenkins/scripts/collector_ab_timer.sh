#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Measure the launcher, including MGMN startup and teardown.
start_epoch=$(date +%s)
start_seconds=$SECONDS
record_elapsed() {
    command_status=$?
    trap - EXIT
    end_epoch=$(date +%s)
    elapsed=$((SECONDS - start_seconds))
    host=$(hostname)
    role=${DISAGG_SERVING_TYPE:-MGMN}
    rank=${SLURM_PROCID:-0}
    output="${jobWorkspace}/collector-ab-timing.${role}.rank${rank}.json"
    temporary="${output}.$$.tmp"
    printf '{"stage":"%s","role":"%s","host":"%s","rank":%s,"started_epoch":%s,"finished_epoch":%s,"elapsed_seconds":%s,"exit_status":%s}\n' \
        "$stageName" "$role" "$host" "$rank" "$start_epoch" "$end_epoch" "$elapsed" "$command_status" > "$temporary" &&
        mv "$temporary" "$output"
    printf 'COLLECTOR_AB_TIMING stage=%s role=%s rank=%s seconds=%s exit=%s\n' \
        "$stageName" "$role" "$rank" "$elapsed" "$command_status" >&2
    exit "$command_status"
}
trap record_elapsed EXIT
"$@"
exit $?
