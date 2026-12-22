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

# Redis and ModelExpress server for the ModelExpress donor/receiver tests of a sbatch job of one
# or two nodes. Source this file from the sbatch launch script, after the job environment is
# exported and before the test step, then call `mx_services_start`. A two-node job then calls
# `mx_peer_start` to run `mx_peer_agent.py` on its other node.
#
# The two services run as `srun --overlap` steps beside the test step, from the same images as
# the Kubernetes sidecars, on the batch host. Redis listens on loopback only, and so does the
# ModelExpress server unless MX_SERVER_BIND is 0.0.0.0. The server has no authentication, so the
# service steps get no credential of the job, and the server downloads no models. A pyxis/enroot
# step shares the host network, so the ports are chosen per job from a range and checked to be
# free instead of using the fixed sidecar ports. This user's jobs that share a host and its /tmp
# pick their ports and start their services in turn, under a per-user lock, and a service counts
# as ready only while its own step runs and, where the host can tell, a process of this job
# listens on its port.
#
# Inputs (environment):
#   jobWorkspace            job workspace on the shared filesystem; the logs go under it
#   MX_REDIS_IMAGE          Redis image; `host#path:tag` form when MX_SERVICES_ENROOT=1
#   MX_SERVER_IMAGE         ModelExpress server image, in the same form
#   MX_SERVER_BIND          127.0.0.1 (default) for a ModelExpress server on loopback, or 0.0.0.0
#                           for one on every interface. With 0.0.0.0, MODEL_EXPRESS_URL names the
#                           IPv4 address of the batch host's default route, so that the other node
#                           of the job reaches it
#   MX_E2E_PEER_DIR         spool directory of `mx_peer_agent.py` on the shared filesystem
#                           (mx_peer_start only)
#   MX_PEER_STOP_TIMEOUT    seconds that the peer step gets to stop its workers and exit after the
#                           spool's shutdown file appears, before it gets SIGTERM; default 90
#   MX_PEER_DOWNLOAD_TIMEOUT seconds that mx_peer_start waits for the peer step to delete its copy
#                           of the netrc after its download; default 3600
#   MX_SERVICES_ENROOT      1 to import both images to squashfs files first, 0 to let pyxis pull
#   MX_CONTAINER_DIR        directory of the cached squashfs files (MX_SERVICES_ENROOT=1)
#   MX_ENROOT_CONFIG_PATH   enroot config directory with the registry credentials, if the job
#                           sent any (enroot pulls anonymously from a registry it has none for);
#                           removed once the images are imported, and on every earlier exit
#                           (MX_SERVICES_ENROOT=1)
#   MX_PORT_LOCK_DIR        directory of the port lock; default: a per-user directory in /tmp
#   MX_IMPORT_RETRY_DELAY   seconds between failed image import attempts; default 60
#   MX_STOP_TIMEOUT         seconds that the services get to exit after SIGTERM before they are
#                           killed; default 30
#   MX_READY_POLL_SECONDS   seconds between checks while a service starts; default 2
#   MX_READY_SETTLE_SECONDS seconds that a service must keep running once its port answers;
#                           default 5
#
# Outputs (exported): MODEL_EXPRESS_URL, TRTLLM_MX_E2E_REQUIRED, MX_METADATA_PORT,
# MX_WORKER_GRPC_PORT.
# Logs: $jobWorkspace/model_express_services/{redis,server,peer}.log and ports.env.

mxRedisPid=""
mxServerPid=""
mxPeerPid=""
mxPeerNetrc=""
mxPortLockDir="${MX_PORT_LOCK_DIR:-/tmp/trtllm-model-express-$(id -u)}"
# The credentials of the job environment. The service steps do not get them.
mxJobSecrets=(
    HF_TOKEN HUGGING_FACE_HUB_TOKEN GITHUB_CLONE_TOKEN S3_SECRET_KEY NGC_API_KEY NGC_CLI_API_KEY
)

# Prints the directory of the services' logs and state files.
mx_log_dir() {
    echo "$jobWorkspace/model_express_services"
}

# A connection to the port succeeds only while something listens on it.
mx_port_is_free() {
    ! (echo > "/dev/tcp/127.0.0.1/$1") > /dev/null 2>&1
}

# Takes the lock that a job holds from picking its ports until its services listen on them, so
# that two jobs on one host cannot both find a range free before either binds it. Only this user
# can write the lock's directory, so the lock orders this user's jobs that share /tmp. Best
# effort: without the lock, the ports are still checked to be free.
mx_port_lock() {
    mkdir -p -m 0700 "$mxPortLockDir" 2> /dev/null || true
    if [ -O "$mxPortLockDir" ] && exec 9>> "$mxPortLockDir/ports.lock"; then
        flock -w 900 9 || echo "WARNING: port lock in $mxPortLockDir not taken; going on without it"
    else
        echo "WARNING: $mxPortLockDir is not this user's directory; going on without the port lock"
    fi
}

mx_port_unlock() {
    flock -u 9 2> /dev/null || true
    exec 9>&- || true
}

# Succeeds when a process of this Slurm job listens on the port, judged from the per-job cgroups
# of the listening processes that `ss` names. Where the host cannot tell (no per-job cgroups, or
# `ss` names no listener), it succeeds too, and mx_wait_for_port relies on the step check alone.
mx_port_owned_by_job() {
    local port=$1
    local job="job_${SLURM_JOB_ID:-}/"
    local pids pid
    if [ -z "${SLURM_JOB_ID:-}" ] || ! grep -q "$job" /proc/self/cgroup 2> /dev/null; then
        return 0
    fi
    pids=$(ss -Hltnp "sport = :$port" 2> /dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2) || true
    if [ -z "$pids" ]; then
        return 0
    fi
    for pid in $pids; do
        if grep -q "$job" "/proc/$pid/cgroup" 2> /dev/null; then
            return 0
        fi
    done
    return 1
}

# Reserves sixteen consecutive ports starting at a job-derived base:
#   base       Redis
#   base+1     the ModelExpress server
#   base+2-9   the NIXL metadata bases (MX_METADATA_PORT): donor `base+2`, receiver
#              `base+2 + tp`, each binding one port per rank
#   base+10-15 the worker gRPC ports (MX_WORKER_GRPC_PORT): the modelexpress client (0.5.1)
#              reads this base, 6555 when it is unset, and each donor GPU serves its tensor
#              manifest on `base+10 + device index`
# Every block ends below 28672, where the 4096-port window that other CI tests probe below the
# default ephemeral range starts when CONTAINER_PORT_START is unset. Call it under mx_port_lock:
# a block whose Redis and server ports another job holds is skipped.
mx_pick_ports() {
    local attempt offset candidate ok
    for attempt in $(seq 0 49); do
        candidate=$((10000 + ((${SLURM_JOB_ID:-0} + attempt) % 1000) * 16))
        ok=1
        for offset in $(seq 0 15); do
            if ! mx_port_is_free $((candidate + offset)); then
                ok=0
                break
            fi
        done
        if [ "$ok" -eq 1 ]; then
            mxRedisPort=$candidate
            mxServerPort=$((candidate + 1))
            mxNixlPort=$((candidate + 2))
            mxWorkerGrpcPort=$((candidate + 10))
            return 0
        fi
    done
    echo "ERROR: no free ModelExpress port range found"
    return 1
}

# Imports a docker image to a squashfs file; a file that is already there is reused. As in the
# srun prologue's `importContainerWithRetries` (jenkins/L0_Test.groovy), the layers unpack in a
# job-private `.enroot-import.*` directory under this user's ENROOT_DATA_PATH, or under /tmp,
# which keeps the import away from directories that the prolog of a new job can chown to another
# user, and the same stale-directory sweep covers both.
mx_import_image() {
    local uri=$1
    local output=$2
    local maxAttempts=3
    local delay=${MX_IMPORT_RETRY_DELAY:-60}
    local attempt=1
    local tmpFile="${output}.${SLURM_JOB_ID:-0}.tmp"
    local importBase tmpDir

    mkdir -p "$(dirname "$output")"
    # Best-effort lock so racing jobs do not all import the same image.
    exec 8> "${output}.lock" || true
    flock 8 || true
    if [ -f "$output" ]; then
        echo "Reusing cached container image: $output"
        touch "$output" || true
        flock -u 8 || true
        return 0
    fi

    importBase=$(enroot info 2> /dev/null | sed -n 's/^[[:space:]]*ENROOT_DATA_PATH=//p' || true)
    if [ -z "$importBase" ] || [ ! -O "$importBase" ] || [ ! -w "$importBase" ]; then
        importBase=/tmp
    fi
    # Remove directories left behind by killed imports: ours, last changed more than a day ago.
    find "$importBase" -mindepth 1 -maxdepth 1 -type d -name '.enroot-import.*' -user "$(id -u)" \
        -mmin +1440 -exec rm -rf {} + 2> /dev/null || true
    tmpDir=$(mktemp -d "$importBase/.enroot-import.XXXXXX")
    # This runs in the subshell of `$(mx_resolve_image ...)`, so the trap is that subshell's own.
    # The paths are expanded now, because the locals are gone when the trap fires.
    trap "rm -rf '$tmpDir' '$tmpFile'" EXIT
    rm -f "$tmpFile"
    until ENROOT_CONFIG_PATH="$MX_ENROOT_CONFIG_PATH" ENROOT_TEMP_PATH="$tmpDir" \
        enroot import -o "$tmpFile" -- "docker://$uri"; do
        if [ "$attempt" -ge "$maxAttempts" ]; then
            echo "enroot import of $uri failed after $maxAttempts attempts"
            rm -rf "$tmpFile" "$tmpDir"
            trap - EXIT
            flock -u 8 || true
            return 1
        fi
        echo "enroot import of $uri failed (attempt $attempt of $maxAttempts), next in ${delay}s"
        rm -f "$tmpFile"
        sleep "$delay"
        attempt=$((attempt + 1))
    done
    rm -rf "$tmpDir"
    if ! mv -f "$tmpFile" "$output"; then
        echo "could not move the imported image of $uri to $output"
        rm -f "$tmpFile"
        trap - EXIT
        flock -u 8 || true
        return 1
    fi
    trap - EXIT
    flock -u 8 || true
}

# Prints the value for `--container-image`: the squashfs file of the imported image, or the
# image reference itself when pyxis pulls it.
mx_resolve_image() {
    local uri=$1
    local sqsh
    if [ "${MX_SERVICES_ENROOT:-0}" != "1" ]; then
        echo "$uri"
        return 0
    fi
    # The key includes the CPU architecture: a tag names one image per architecture.
    sqsh="$MX_CONTAINER_DIR/container-$(printf '%s %s' "$(uname -m)" "$uri" | sha256sum | cut -d' ' -f1).sqsh"
    mx_import_image "$uri" "$sqsh" >&2 || return 1
    echo "$sqsh"
}

# Waits until the service of the given step listens on the port. Fails when the step exits
# first, when the timeout passes, or when the step exits right after the port starts answering:
# a service that cannot bind its port exits at startup, so the listener then belongs to another
# process.
mx_wait_for_port() {
    local name=$1
    local port=$2
    local pid=$3
    local logFile=$4
    local deadline=$((SECONDS + ${5:-300}))
    while mx_port_is_free "$port" || ! mx_port_owned_by_job "$port"; do
        if ! kill -0 "$pid" 2> /dev/null; then
            echo "ERROR: the $name step exited before listening on port $port"
            tail -n 50 "$logFile" || true
            return 1
        fi
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "ERROR: the $name step did not listen on port $port in time"
            tail -n 50 "$logFile" || true
            return 1
        fi
        sleep "${MX_READY_POLL_SECONDS:-2}"
    done
    sleep "${MX_READY_SETTLE_SECONDS:-5}"
    if ! kill -0 "$pid" 2> /dev/null; then
        echo "ERROR: the $name step exited although port $port answers; another process holds it"
        tail -n 50 "$logFile" || true
        return 1
    fi
    echo "$name is listening on port $port"
}

# Stops the peer step, if any, and both services. It is the job's EXIT trap once the services are
# started, so it runs on every exit path and leaves the exit status alone. A step that still runs
# MX_STOP_TIMEOUT seconds after SIGTERM is killed, so that it cannot hold the job's GPUs until the
# time limit.
mx_services_stop() {
    mx_peer_stop
    local pid
    local deadline=$((SECONDS + ${MX_STOP_TIMEOUT:-30}))
    for pid in "$mxServerPid" "$mxRedisPid"; do
        if [ -n "$pid" ]; then
            kill "$pid" 2> /dev/null || true
        fi
    done
    for pid in "$mxServerPid" "$mxRedisPid"; do
        if [ -z "$pid" ]; then
            continue
        fi
        while kill -0 "$pid" 2> /dev/null && [ "$SECONDS" -lt "$deadline" ]; do
            sleep 1
        done
        if kill -0 "$pid" 2> /dev/null; then
            echo "WARNING: service step $pid still runs after SIGTERM; killing it"
            kill -KILL "$pid" 2> /dev/null || true
        fi
    done
    wait 2> /dev/null || true
}

# Prints the source IPv4 address of the default route of this host, the batch host.
mx_routable_ipv4() {
    local address
    address=$(ip -4 route get 192.0.2.1 2> /dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p' | head -n 1)
    if [ -z "$address" ]; then
        # `hostname -I` can list IPv6 addresses before the IPv4 ones.
        address=$(hostname -I 2> /dev/null | tr ' ' '\n' \
            | grep -m 1 -E '^[0-9]+(\.[0-9]+){3}$' || true)
    fi
    if [ -z "$address" ]; then
        echo "ERROR: no routable IPv4 address found for the ModelExpress server" >&2
        return 1
    fi
    echo "$address"
}

mx_services_start() {
    local logDir
    local serverBind="${MX_SERVER_BIND:-127.0.0.1}"
    local serverHost=127.0.0.1
    local redisImage serverImage secret
    # The service containers do not mount the job workspace, so the job's BASH_ENV file is not
    # there. The steps also get none of the job's credentials.
    local serviceEnv=(-u BASH_ENV)
    for secret in "${mxJobSecrets[@]}"; do
        serviceEnv+=(-u "$secret")
    done
    logDir=$(mx_log_dir)
    # The readiness checks probe the ports of the batch host, so the service steps run there.
    local nodeArgs=()
    if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
        nodeArgs=(--nodelist="$SLURMD_NODENAME")
    fi
    case "$serverBind" in
        127.0.0.1) ;;
        0.0.0.0) serverHost=$(mx_routable_ipv4) || return 1 ;;
        *)
            echo "ERROR: MX_SERVER_BIND must be 127.0.0.1 or 0.0.0.0, not $serverBind" >&2
            return 1
            ;;
    esac
    mkdir -p "$logDir"

    if [ "${MX_SERVICES_ENROOT:-0}" = "1" ]; then
        # The registry credentials go away on every exit path, a failed import included.
        trap 'rm -rf "$MX_ENROOT_CONFIG_PATH"' EXIT
    fi
    redisImage=$(mx_resolve_image "$MX_REDIS_IMAGE") || return 1
    serverImage=$(mx_resolve_image "$MX_SERVER_IMAGE") || return 1
    if [ "${MX_SERVICES_ENROOT:-0}" = "1" ]; then
        rm -rf "$MX_ENROOT_CONFIG_PATH"
    fi

    trap mx_services_stop EXIT

    # The service steps close the lock's descriptor, so the lock ends with mx_port_unlock.
    mx_port_lock
    mx_pick_ports || { mx_port_unlock; return 1; }

    echo "Starting Redis on 127.0.0.1:$mxRedisPort"
    env "${serviceEnv[@]}" srun --overlap --nodes=1 --ntasks=1 ${nodeArgs[@]+"${nodeArgs[@]}"} \
        --container-image="$redisImage" --no-container-mount-home \
        redis-server --bind 127.0.0.1 --port "$mxRedisPort" --save "" --appendonly no \
        > "$logDir/redis.log" 2>&1 9>&- &
    mxRedisPid=$!
    mx_wait_for_port redis "$mxRedisPort" "$mxRedisPid" "$logDir/redis.log" \
        || { mx_port_unlock; return 1; }

    echo "Starting the ModelExpress server on $serverBind:$mxServerPort"
    # The server only coordinates the transfers, so it does not need to download models.
    env "${serviceEnv[@]}" HF_HUB_OFFLINE=1 \
        srun --overlap --nodes=1 --ntasks=1 ${nodeArgs[@]+"${nodeArgs[@]}"} \
        --container-image="$serverImage" --container-workdir=/app --no-container-mount-home \
        /bin/bash -c 'MX_METADATA_BACKEND=redis REDIS_URL="redis://127.0.0.1:$1" exec /app/modelexpress-server --host "$2" --port "$3"' \
        _ "$mxRedisPort" "$serverBind" "$mxServerPort" \
        > "$logDir/server.log" 2>&1 9>&- &
    mxServerPid=$!
    mx_wait_for_port model-express-server "$mxServerPort" "$mxServerPid" "$logDir/server.log" \
        || { mx_port_unlock; return 1; }
    mx_port_unlock

    export MODEL_EXPRESS_URL="http://$serverHost:$mxServerPort"
    export TRTLLM_MX_E2E_REQUIRED=1
    export MX_METADATA_PORT="$mxNixlPort"
    export MX_WORKER_GRPC_PORT="$mxWorkerGrpcPort"
    {
        echo "MODEL_EXPRESS_URL=$MODEL_EXPRESS_URL"
        echo "MX_METADATA_PORT=$MX_METADATA_PORT"
        echo "MX_WORKER_GRPC_PORT=$MX_WORKER_GRPC_PORT"
        echo "REDIS_PORT=$mxRedisPort"
    } > "$logDir/ports.env"
}

# Starts the peer step of a two-node job on the node that is not the batch host. The arguments are
# the srun options and the command of the step: the test container's options and
# slurm_model_express_peer.sh, which runs `mx_peer_agent.py`. The step inherits the exports of
# mx_services_start and MX_E2E_PEER_DIR. Call it after mx_services_start, whose EXIT trap stops
# the step with mx_peer_stop. When the step ends, `peer_step.exit` in the spool holds its exit
# status, so that pytest stops waiting for an agent that cannot start.
#
# The peer step and the test step both download the package. slurm_install.sh deletes the netrc
# of a one-node step after its download. So the peer step gets its own copy of the netrc, which
# this function makes before the test step starts. No code of the package may run while a copy
# of the credential is left in the job workspace. So both downloads end, and both copies are
# deleted, before either step installs the package. This function returns only after the peer
# step has deleted its copy (mx_peer_wait_for_download). The peer step installs the package only
# after the test step has deleted the job's netrc (mx_peer_hold_install_for_job_netrc).
mx_peer_start() {
    local logDir
    local peerNode
    local peerEnv=()
    : "${MX_E2E_PEER_DIR:?MX_E2E_PEER_DIR is required}"
    peerNode=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | { grep -vxF "$SLURMD_NODENAME" || true; } | head -n 1)
    if [ -z "$peerNode" ]; then
        echo "ERROR: the job has no node besides $SLURMD_NODENAME for the ModelExpress peer step"
        return 1
    fi
    logDir=$(mx_log_dir)
    mkdir -p "$logDir"
    # A requeued job runs this script again in the same workspace. The spool of the earlier run
    # goes first. The harness then reads no state of the earlier agent, and the new agent starts
    # none of its requests.
    rm -rf -- "$MX_E2E_PEER_DIR"
    mkdir -p "$MX_E2E_PEER_DIR"
    rm -f "$logDir/peer_srun.pid"
    if [ -n "${ARTIFACTORY_NETRC:-}" ] && [ -f "$ARTIFACTORY_NETRC" ]; then
        mxPeerNetrc="$ARTIFACTORY_NETRC.peer"
        (umask 077 && cp "$ARTIFACTORY_NETRC" "$mxPeerNetrc") || return 1
        peerEnv=(ARTIFACTORY_NETRC="$mxPeerNetrc" MX_JOB_NETRC="$ARTIFACTORY_NETRC")
    fi
    echo "Starting the ModelExpress peer agent on $peerNode, spool $MX_E2E_PEER_DIR"
    # Unlike the service steps, the peer step keeps the job's BASH_ENV: it runs in the test
    # container, which mounts the job workspace.
    (
        env ${peerEnv[@]+"${peerEnv[@]}"} \
            srun --nodes=1 --ntasks=1 --nodelist="$peerNode" "$@" \
            > "$logDir/peer.log" 2>&1 &
        echo $! > "$logDir/peer_srun.pid"
        status=0
        wait $! || status=$?
        echo "$status" > "$MX_E2E_PEER_DIR/peer_step.exit"
        if [ "$status" -ne 0 ]; then
            echo "ERROR: the ModelExpress peer step on $peerNode ended with status $status;" \
                "the end of $logDir/peer.log:"
            tail -n 50 "$logDir/peer.log" || true
        fi
    ) &
    mxPeerPid=$!
    mx_peer_wait_for_download
}

# Waits until the peer step has deleted its copy of the netrc. slurm_install.sh deletes it when the
# download ends, also when the download fails. When the peer step ends first, or keeps the copy for
# MX_PEER_DOWNLOAD_TIMEOUT seconds, this function deletes the copy. A download that still runs
# then fails, and pytest fails the cross-node tests through `peer_step.exit`.
mx_peer_wait_for_download() {
    local deadline
    if [ -z "$mxPeerNetrc" ]; then
        return 0
    fi
    deadline=$((SECONDS + ${MX_PEER_DOWNLOAD_TIMEOUT:-3600}))
    while [ -e "$mxPeerNetrc" ] && kill -0 "$mxPeerPid" 2> /dev/null && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    if [ -e "$mxPeerNetrc" ]; then
        echo "WARNING: the ModelExpress peer step kept its netrc copy; deleting it before the test step"
        rm -f "$mxPeerNetrc"
    fi
}

# Runs in the peer step: waits until the test step has deleted the job's netrc (MX_JOB_NETRC) after
# its own download. Returns 1 when the spool's shutdown file appears first, as it does when the job
# ends before the test step's download.
mx_peer_wait_for_job_netrc() {
    : "${MX_E2E_PEER_DIR:?MX_E2E_PEER_DIR is required}"
    while [ -n "${MX_JOB_NETRC:-}" ] && [ -e "$MX_JOB_NETRC" ]; do
        if [ -e "$MX_E2E_PEER_DIR/shutdown" ]; then
            return 1
        fi
        sleep 1
    done
}

# Runs in the peer step, after it sources slurm_install.sh. slurm_install.sh deletes the step's
# netrc right after the download, and then installs the requirements of the package. This
# function makes that deletion wait until the test step's download has deleted the job's netrc
# too. No code of the package then runs while either netrc is left. When the job ends first, the
# step exits without the install.
mx_peer_hold_install_for_job_netrc() {
    eval "_mx_remove_peer_netrc() $(declare -f remove_artifactory_netrc | tail -n +2)"
    remove_artifactory_netrc() {
        _mx_remove_peer_netrc
        if ! mx_peer_wait_for_job_netrc; then
            echo "The job ended before the test step downloaded the package; the peer step stops"
            exit 0
        fi
    }
}

# Stops the peer step: the agent stops its workers and exits once the spool's shutdown file
# appears. When the step still runs after MX_PEER_STOP_TIMEOUT seconds, its srun gets SIGTERM,
# and SIGKILL after MX_STOP_TIMEOUT more seconds. The peer step's netrc copy goes too, if the step
# ended before its download deleted it.
mx_peer_stop() {
    local deadline srunPid
    if [ -z "$mxPeerPid" ]; then
        return 0
    fi
    touch "$MX_E2E_PEER_DIR/shutdown" 2> /dev/null || true
    deadline=$((SECONDS + ${MX_PEER_STOP_TIMEOUT:-90}))
    while kill -0 "$mxPeerPid" 2> /dev/null && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 1
    done
    srunPid=$(cat "$(mx_log_dir)/peer_srun.pid" 2> /dev/null || true)
    if kill -0 "$mxPeerPid" 2> /dev/null && [ -n "$srunPid" ]; then
        echo "WARNING: the ModelExpress peer step still runs after the shutdown file; stopping it"
        kill "$srunPid" 2> /dev/null || true
        deadline=$((SECONDS + ${MX_STOP_TIMEOUT:-30}))
        while kill -0 "$mxPeerPid" 2> /dev/null && [ "$SECONDS" -lt "$deadline" ]; do
            sleep 1
        done
        kill -KILL "$srunPid" 2> /dev/null || true
    fi
    wait "$mxPeerPid" 2> /dev/null || true
    mxPeerPid=""
    if [ -n "$mxPeerNetrc" ]; then
        rm -f "$mxPeerNetrc"
    fi
}
