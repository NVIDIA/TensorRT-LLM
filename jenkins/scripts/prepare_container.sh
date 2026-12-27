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
#
# Submits a CPU fat-sqsh builder sbatch job (if no fat sqsh is cached yet) and
# polls until it completes. Called from a thin generated wrapper that sets the
# following required environment variables:
#
#   FAT_SQSH_PATH           - fat .sqsh path, named by computeFatSqshPath() in L0_Test.groovy
#   FAT_BUILD_SBATCH_PATH   - path to the fat_build_sbatch.sh wrapper on the login node
#   FAT_BUILD_LOG_TEMPLATE  - SLURM log path template (may contain %j for job ID)
#   FAT_ENROOT_CONFIG_PATH  - private directory for the registry entry from stdin
#   FAT_ARTIFACTORY_NETRC   - netrc that the builder this stage submits reads the tarball with
#
# With FAT_BUILD_SUBMIT_ONLY=1 it makes the same decisions but does not poll: it submits a
# builder when none exists, prints one line
#   FAT_EARLY_SUBMIT_RESULT=<skipped|cached|own|waiting|submitted|failed> cpu_builder_job_id=<id|none>
# and exits. Initialize Test runs it that way, so the builder overlaps the rest of the stage;
# Prepare Container runs it again without the variable and waits for the builder it finds.

set -euo pipefail
SUBMIT_ONLY="${FAT_BUILD_SUBMIT_ONLY:-0}"
STAGE_TAG="Prepare Container"
if [ "$SUBMIT_ONLY" = "1" ]; then
    STAGE_TAG="Fat sqsh early submit"
fi
echo "=== [${STAGE_TAG}] STAGE START: $(date '+%Y-%m-%d %H:%M:%S') on $(hostname) ==="

# Ends a submit-only run. The EXIT trap still decides about the netrc.
finishSubmitOnly() {
    echo "FAT_EARLY_SUBMIT_RESULT=$1 cpu_builder_job_id=${2:-none}"
    echo "=== [${STAGE_TAG}] STAGE END ($1): $(date '+%Y-%m-%d %H:%M:%S') ==="
    exit 0
}

removeUnusedNetrc() {
    if [ -n "${FAT_ARTIFACTORY_NETRC:-}" ]; then
        rm -f "$FAT_ARTIFACTORY_NETRC"
    fi
}

removeBuilderConfig() {
    rm -f "${FAT_ENROOT_CONFIG_PATH:?}/.credentials"
    rmdir "$FAT_ENROOT_CONFIG_PATH" 2>/dev/null || [ ! -d "$FAT_ENROOT_CONFIG_PATH" ]
}

fatSqshPath="${FAT_SQSH_PATH}"

finishCached() {
    echo "Fat sqsh already cached: $fatSqshPath"
    touch -c "$fatSqshPath" 2>/dev/null || true
    if [ "$SUBMIT_ONLY" = "1" ]; then
        finishSubmitOnly cached
    fi
    echo "=== [Prepare Container] STAGE END (cache hit): $(date '+%Y-%m-%d %H:%M:%S') fat_sqsh=$fatSqshPath ==="
    exit 0
}

# A published image takes precedence over any earlier builder. Clean up
# this stage's netrc without waiting for Slurm to report ownership.
if [ -f "$fatSqshPath" ]; then
    trap removeUnusedNetrc EXIT
    finishCached
fi

BUILDER_ID=""
STATUS=""
actualFatBuildLogPath=""
FAT_BUILD_JOB_NAME="fat_build_$(basename "$fatSqshPath" .sqsh)"

# Use the default active queue. Filtering on PENDING,RUNNING can omit a
# builder with a state flag such as CONFIGURING.
lookupFatBuilders() {
    local jobs id state command watched_id="${1:-}" owner_known=true
    EXISTING=""
    OWN_BUILDER_ID=""
    jobs=$(squeue -h -n "$FAT_BUILD_JOB_NAME" -o "%i %T %o") || return 1
    while read -r id state command; do
        [ -n "$id" ] || continue
        if [ -z "$EXISTING" ] || [ "$state" = RUNNING ]; then
            EXISTING="$id"
        fi
        # During startup the command may be unavailable. Keep tracking a known ID.
        if [ "$id" = "$watched_id" ] || [ "$command" = "$FAT_BUILD_SBATCH_PATH" ]; then
            OWN_BUILDER_ID="$id"
        elif [[ "$command" != /* ]]; then
            # An incomplete command still identifies a job to follow, but not its owner.
            owner_known=false
        fi
    done <<< "$jobs"
    [ "$owner_known" = true ]
}

# Log file of a builder, whichever stage submitted it.
fatBuilderLogPath() {
    scontrol show job "$1" 2>/dev/null | grep -oP '(?<=StdOut=)\S+' || true
}

if ! mkdir -p "$(dirname "$fatSqshPath")" 2>&1; then
    trap removeUnusedNetrc EXIT
    echo "Warning: mkdir -p $(dirname "$fatSqshPath") failed; fat sqsh will not be built on this run."
    if [ "$SUBMIT_ONLY" = "1" ]; then
        finishSubmitOnly skipped
    fi
    echo "=== [Prepare Container] STAGE END (mkdir failed): $(date '+%Y-%m-%d %H:%M:%S') ==="
    exit 0
fi

# Serialize only the decision and sbatch, never the wait for CPU resources.
# Both submit-only and normal runs use the same path. A failed lock permits
# one last read for a peer, but never an unlocked submission.
if exec 9>"${fatSqshPath}.lock" && flock -w 60 9; then
    maySubmit=true
else
    echo "Warning: could not acquire fat sqsh submission lock (rc=$?). Checking for an existing builder."
    maySubmit=false
fi

# A peer may have published while we waited, even if the lock timed out.
if [ -f "$fatSqshPath" ]; then
    trap removeUnusedNetrc EXIT
    finishCached
fi

# On a miss, protect a previous invocation's builder until ownership is clear.
if ! lookupFatBuilders; then
    echo "Warning: could not confirm fat sqsh builder ownership. Skipping submission."
    maySubmit=false
elif [ -z "$OWN_BUILDER_ID" ]; then
    if [ -n "$EXISTING" ]; then
        removeUnusedNetrc
    elif [ "$maySubmit" = true ]; then
        # Without the lock, an earlier sbatch may still be invisible to squeue.
        trap removeUnusedNetrc EXIT
    fi
fi

# The wait loop checks for publication before polling and still cleans up
# this stage's pending builder if a peer published during the lookup.
if [ -n "$EXISTING" ]; then
    exec 9>&-
    echo "Fat sqsh builder already running as job $EXISTING, will wait for it"
    if [ -n "$OWN_BUILDER_ID" ]; then
        echo "This stage's own builder: $OWN_BUILDER_ID"
    fi
    if [ "$SUBMIT_ONLY" = "1" ]; then
        if [ -n "$OWN_BUILDER_ID" ]; then
            finishSubmitOnly own "$OWN_BUILDER_ID"
        fi
        finishSubmitOnly waiting "$EXISTING"
    fi
    BUILDER_ID="$EXISTING"
    actualFatBuildLogPath=$(fatBuilderLogPath "$BUILDER_ID")
elif [ -f "$fatSqshPath" ]; then
    # A builder can publish and leave the queue during the lookup.
    finishCached
else
    if [ "$maySubmit" = false ]; then
        if [ "$SUBMIT_ONLY" = "1" ]; then
            finishSubmitOnly failed
        fi
        echo "=== [Prepare Container] STAGE END (no builder confirmed). GPU job will fall back to base sqsh + full install ==="
        exit 0
    fi
    # A builder reads the package with FAT_ARTIFACTORY_NETRC, so without that file it could
    # only fail its download.
    if [ -n "${FAT_ARTIFACTORY_NETRC:-}" ] && [ ! -s "$FAT_ARTIFACTORY_NETRC" ]; then
        echo "No netrc for a new fat sqsh builder at $FAT_ARTIFACTORY_NETRC; GPU job will fall back to base sqsh + full install"
        if [ "$SUBMIT_ONLY" = "1" ]; then
            finishSubmitOnly failed
        fi
        echo "=== [Prepare Container] STAGE END (no builder netrc): $(date '+%Y-%m-%d %H:%M:%S') ==="
        exit 0
    fi
    # A lost reply and failed lookup can leave a previous attempt's directory.
    # We hold the submission lock and have confirmed that the queue is empty.
    if [ -d "$FAT_ENROOT_CONFIG_PATH" ] && [ ! -L "$FAT_ENROOT_CONFIG_PATH" ]; then
        removeBuilderConfig
    fi
    mkdir -m 700 "${FAT_ENROOT_CONFIG_PATH:?}"
    trap 'removeBuilderConfig; removeUnusedNetrc' EXIT
    (
        set +x
        umask 077
        IFS= read -r entry
        [ -n "$entry" ]
        printf '%s\n' "$entry" > "$FAT_ENROOT_CONFIG_PATH/.credentials"
    )

    # An interruption after Slurm accepts the job must not revoke its credential.
    trap - EXIT
    BUILDER_RC=0
    BUILDER_OUT=$(sbatch --parsable --job-name="$FAT_BUILD_JOB_NAME" --dependency=singleton "${FAT_BUILD_SBATCH_PATH}" 2>&1) || BUILDER_RC=$?
    exec 9>&-
    # sbatch may print unrelated WARNINGs to stderr (captured via 2>&1); --parsable's real
    # output is a line "<jobid>" or "<jobid>;<cluster>". Extract the numeric job id only.
    BUILDER_ID=$(printf '%s\n' "$BUILDER_OUT" | grep -oE '^[0-9]+' | tail -1 || true)

    # Both modes can recover a lost reply by matching this stage's exact wrapper.
    if [ -z "$BUILDER_ID" ] && lookupFatBuilders; then
        if [ -z "$OWN_BUILDER_ID" ]; then
            removeBuilderConfig
            removeUnusedNetrc
        else
            echo "Recovered fat sqsh builder $OWN_BUILDER_ID from the queue (sbatch rc=$BUILDER_RC)"
            BUILDER_ID="$OWN_BUILDER_ID"
            BUILDER_RC=0
        fi
    fi

    if [ "$BUILDER_RC" -eq 0 ] && [ -n "$BUILDER_ID" ]; then
        echo "Submitted fat sqsh builder as cpu_builder_job_id=$BUILDER_ID at $(date '+%Y-%m-%d %H:%M:%S')"
        OWN_BUILDER_ID="$BUILDER_ID"
        if [ "$SUBMIT_ONLY" = "1" ]; then
            finishSubmitOnly submitted "$BUILDER_ID"
        fi
        _fatLogTemplate="${FAT_BUILD_LOG_TEMPLATE}"
        actualFatBuildLogPath="${_fatLogTemplate//%j/$BUILDER_ID}"
    else
        echo "Fat sqsh builder submission failed (rc=$BUILDER_RC): $BUILDER_OUT"
        echo "GPU job will fall back to base sqsh + full install"
        if [ "$SUBMIT_ONLY" = "1" ]; then
            finishSubmitOnly failed
        fi
        echo "=== [Prepare Container] STAGE END (builder submission failed): $(date '+%Y-%m-%d %H:%M:%S') ==="
        exit 0
    fi
fi

# Poll until the builder job finishes (success or failure); tail the builder log live.
echo "Waiting for fat sqsh builder job $BUILDER_ID to complete..."
FAT_TAIL_PID=""
tailFatBuildLog() {
    [ -n "$FAT_TAIL_PID" ] && kill "$FAT_TAIL_PID" 2>/dev/null || true
    FAT_TAIL_PID=""
    if [ -n "$actualFatBuildLogPath" ]; then
        touch "$actualFatBuildLogPath" 2>/dev/null || true
        tail -F -n +1 "$actualFatBuildLogPath" &
        FAT_TAIL_PID=$!
    else
        echo "Warning: could not determine fat build log path; builder output will not be shown here"
    fi
}
tailFatBuildLog
trap '[ -n "$FAT_TAIL_PID" ] && kill "$FAT_TAIL_PID" 2>/dev/null || true' EXIT
MAX_WAIT_ITERS="${FAT_BUILD_MAX_WAIT_ITERS:-30}"   # 30 * 60s = 30min
# A builder stuck in the CPU queue falls back sooner than one that is building, so
# the GPU job does not idle on queue time it could spend on a full install.
MAX_PENDING_ITERS="${FAT_BUILD_MAX_PENDING_ITERS:-10}"
iters=0
pendingIters=0
gaveUp=false
while true; do
    # Any builder for this fat sqsh may publish the sqsh, not only the one being polled.
    if [ -f "$fatSqshPath" ]; then
        echo "Fat sqsh published while waiting on builder $BUILDER_ID"
        STATUS="PUBLISHED"
        break
    fi
    STATUS=$(sacct -j "$BUILDER_ID" --format=State -Pn --allocations 2>/dev/null | head -1 || true)
    # sacct prints "CANCELLED by <uid>" for cancelled jobs; strip the trailing words.
    STATUS="${STATUS%% *}"
    if [ -z "$STATUS" ]; then
        echo "Warning: sacct returned empty for job $BUILDER_ID, retrying in 60s..."
        iters=$((iters + 1))
        if [ "$iters" -ge "$MAX_WAIT_ITERS" ]; then
            echo "Giving up on fat sqsh builder $BUILDER_ID after ${iters} polls; GPU job will fall back to base sqsh + full install"
            gaveUp=true
            break
        fi
        sleep 60
        continue
    fi
    case "${STATUS}" in
        COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|DEADLINE|BOOT_FAIL)
            echo "Fat sqsh builder job $BUILDER_ID finished: $STATUS"
            break
            ;;
        PENDING)
            REASON=$(squeue -h -j "$BUILDER_ID" -o "%r" 2>/dev/null | head -1 || true)
            if [ "$REASON" = "Dependency" ]; then
                RUNNING_ID=$(squeue -h -n "$FAT_BUILD_JOB_NAME" -o "%i %T" 2>/dev/null |
                    awk '!id && ($2 == "RUNNING" || $2 == "CONFIGURING") {id=$1} END {print id}' || true)
                if [ -n "$RUNNING_ID" ] && [ "$RUNNING_ID" != "$BUILDER_ID" ]; then
                    echo "Fat sqsh builder job $BUILDER_ID is queued behind running builder $RUNNING_ID; following it instead"
                    BUILDER_ID="$RUNNING_ID"
                    actualFatBuildLogPath=$(fatBuilderLogPath "$BUILDER_ID")
                    tailFatBuildLog
                    continue
                fi
            fi
            echo "Fat sqsh builder job $BUILDER_ID state: PENDING (reason=${REASON:-unknown}), waiting..."
            iters=$((iters + 1))
            pendingIters=$((pendingIters + 1))
            if [ "$pendingIters" -ge "$MAX_PENDING_ITERS" ] || [ "$iters" -ge "$MAX_WAIT_ITERS" ]; then
                echo "Giving up on fat sqsh builder $BUILDER_ID (still PENDING after ${pendingIters} polls); GPU job will fall back to base sqsh + full install"
                gaveUp=true
                break
            fi
            sleep 60
            ;;
        *)
            echo "Fat sqsh builder job $BUILDER_ID state: ${STATUS}, waiting..."
            iters=$((iters + 1))
            if [ "$iters" -ge "$MAX_WAIT_ITERS" ]; then
                echo "Giving up on fat sqsh builder $BUILDER_ID (state=$STATUS) after ${iters} polls; GPU job will fall back to base sqsh + full install"
                gaveUp=true
                break
            fi
            sleep 60
            ;;
    esac
done
[ -n "$FAT_TAIL_PID" ] && kill "$FAT_TAIL_PID" 2>/dev/null || true
trap - EXIT

# This stage's builder must not outlive the wait while still queued: the stage's cleanup
# deletes the workspace that holds its scripts and netrc, and the GPU job, which mounts that
# workspace, would otherwise run beside the netrc. A running builder is left to finish.
if [ -n "$OWN_BUILDER_ID" ]; then
    ownState=$(squeue -h -j "$OWN_BUILDER_ID" -o "%T" 2>/dev/null | head -1 || true)
    if [ "$ownState" = "PENDING" ]; then
        echo "Cancelling fat sqsh builder $OWN_BUILDER_ID, still PENDING"
        # A peer may be following this builder. Let the controller check the
        # state again and keep the netrc if the builder started in the meantime.
        if scancel --ctld --state=PENDING "$OWN_BUILDER_ID" &&
            lookupFatBuilders "$OWN_BUILDER_ID" &&
            [ -z "$OWN_BUILDER_ID" ]; then
            removeBuilderConfig
            removeUnusedNetrc
        fi
    fi
fi

if [ -f "$fatSqshPath" ]; then
    echo "Fat sqsh ready: $fatSqshPath"
elif [ "$gaveUp" = false ]; then
    echo "Fat sqsh not found after builder completed (status=$STATUS); GPU job will fall back to base sqsh + full install"
fi
echo "=== [Prepare Container] STAGE END: $(date '+%Y-%m-%d %H:%M:%S') cpu_builder_job_id=$BUILDER_ID final_status=$STATUS ==="
