#!/bin/bash
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --job-name=kv-l1-peer-smoke
#
# GPU smoke test of the intra-worker shared L1 (kv_l1_peer_smoke.py): one container task on one node, mpirun starts
# one process per GPU inside it.
#
#   L1_IMG=/path/image.sqsh L1_REPO=/path/TensorRT-LLM-l1peer sbatch [-A acct] [-p part] kv_l1_peer_smoke.sbatch
#
# env: L1_IMG (container image, required), L1_REPO (this checkout on storage the node mounts, required),
#      L1_NP (ranks, default 4), L1_ARGS (extra kv_l1_peer_smoke.py arguments), L1_OUT (results dir).
# The image needs no rebuild: the script grafts this checkout's l1_peer package onto the installed tensorrt_llm.
# Result: $L1_OUT/smoke.log ends with OVERALL PASS / OVERALL FAIL; $L1_OUT/r<rank>.json per rank.
set -uo pipefail
IMG=${L1_IMG:?set L1_IMG to the container image}
REPO=${L1_REPO:?set L1_REPO to the TensorRT-LLM checkout with connectors/l1_peer}
NP=${L1_NP:-4}
OUT=${L1_OUT:-$REPO/kv_l1_peer_smoke_runs/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
echo "job ${SLURM_JOB_ID:-} node ${SLURM_JOB_NODELIST:-$(hostname)} image $IMG repo $REPO ranks $NP out $OUT"

# mpirun runs as a singleton launcher inside the task: strip srun's variables so Open MPI does not mistake itself for a
# direct launch, and launch locally.
srun --mpi=none --ntasks=1 --cpu-bind=none --container-image="$IMG" --no-container-mount-home \
  --container-mounts="$REPO:$REPO,$OUT:$OUT" \
  bash -c 'for v in $(compgen -e); do case "$v" in SLURM_*|PMI_*|PMIX_*|OMPI_COMM_WORLD_*|OMPI_UNIVERSE_SIZE|PRTE_*) unset "$v";; esac; done
    ls -l /dev/nvidia-caps-imex-channels 2>&1 | head -3
    exec mpirun --allow-run-as-root --oversubscribe -np "$0" -x TLLM_LOG_LEVEL=warning \
      python3 "$1/tests/microbenchmarks/kv_l1_peer/kv_l1_peer_smoke.py" --src "$1" --out "$2" $3' \
  "$NP" "$REPO" "$OUT" "${L1_ARGS:-}" 2>&1 | tee "$OUT/smoke.log"
rc=${PIPESTATUS[0]}
grep -E "^OVERALL" "$OUT/smoke.log" || echo "no OVERALL line (crash or timeout; see $OUT/smoke.log)"
exit "$rc"
