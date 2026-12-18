#!/bin/bash
#SBATCH --partition=batch
#SBATCH --qos=interactive
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --job-name=kv-l1-global-smoke
#
# GPU smoke test of the cross-worker shared L1 (kv_l1_global_smoke.py): two nodes, one container task per node; in
# each, mpirun starts one MPI world of L1G_NP ranks -- one "context worker" per node, the two worlds independent.
#
#   L1_REPO=/path/TensorRT-LLM-l1global sbatch kv_l1_global_smoke.sbatch
#
# env: L1_REPO (this checkout on storage both nodes mount, required), L1_IMG (container image; default the
#      TRT-LLM image the run was validated with), L1G_NP (ranks per worker, default 2), L1G_ARGS (extra
#      kv_l1_global_smoke.py arguments), L1_OUT (results dir), TRTLLM_KV_L1_GLOBAL_HOST (advertised address or
#      interface; default eth0 when present), TRTLLM_KV_L1_GLOBAL_ALLOW (hint endpoint networks; default * here).
# The image needs no rebuild: the script grafts this checkout's l1_peer package in front of the installed one.
# Result: $L1_OUT/smoke.log ends with OVERALL PASS / OVERALL FAIL; $L1_OUT/node<i>.log per node,
#         $L1_OUT/results/worker<w>.json per worker.
set -uo pipefail
IMG=${L1_IMG:?set L1_IMG to the TensorRT-LLM container image (.sqsh)}
REPO=${L1_REPO:?set L1_REPO to the TensorRT-LLM checkout with connectors/l1_peer/global_service.py}
NP=${L1G_NP:-2}
OUT=${L1_OUT:-$REPO/kv_l1_global_smoke_runs/${SLURM_JOB_ID:-local}}
mkdir -p "$OUT/rdv" "$OUT/results"
echo "job ${SLURM_JOB_ID:-} nodes ${SLURM_JOB_NODELIST:-$(hostname)} image $IMG repo $REPO ranks/worker $NP out $OUT"
(cd "$REPO" && git log -1 --format='repo HEAD %H %s' 2>/dev/null) || true

# One task per node; the task's SLURM_PROCID is its worker index. mpirun then runs as a singleton launcher inside the
# task: srun's variables are stripped so Open MPI does not mistake itself for a direct launch (a lesson
# lesson), and each node's mpirun is a world of its own.
srun --mpi=none --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpu-bind=none --kill-on-bad-exit=0 \
  --container-image="$IMG" --no-container-mount-home --container-mounts="$REPO:$REPO,$OUT:$OUT" \
  bash -c 'W=${SLURM_PROCID:-0}
    for v in $(compgen -e); do case "$v" in SLURM_*|PMI_*|PMIX_*|OMPI_COMM_WORLD_*|OMPI_UNIVERSE_SIZE|PRTE_*) unset "$v";; esac; done
    { echo "== worker $W on $(hostname)"; ls -l /dev/nvidia-caps-imex-channels 2>&1 | head -3; ip -4 -o addr 2>/dev/null | head -8; } >&2
    exec mpirun --allow-run-as-root --oversubscribe -np "$0" -x TLLM_LOG_LEVEL=info \
      python3 "$1/tests/microbenchmarks/kv_l1_peer/kv_l1_global_smoke.py" --worker "$W" --workers 2 \
      --rdv "$2/rdv" --out "$2" --src "$1" $3 > "$2/node$W.log" 2>&1' \
  "$NP" "$REPO" "$OUT" "${L1G_ARGS:-}"
rc=$?
echo "srun exit $rc"
cat "$OUT/node0.log" > "$OUT/smoke.log" 2>/dev/null
sed -n '/=* kv-l1-global smoke summary/,$p' "$OUT/node0.log" 2>/dev/null
grep -h -E "^(FAIL|INFO) " "$OUT"/node1.log 2>/dev/null | head -40
if grep -q "^OVERALL PASS" "$OUT/node0.log" 2>/dev/null; then
  exit 0
fi
grep -E "^OVERALL" "$OUT/node0.log" || echo "no OVERALL line (crash or timeout; see $OUT/node0.log and $OUT/node1.log)"
exit 1
