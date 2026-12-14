#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Reproduction script for Gemma 4 26B-A4B on Vera Rubin with TensorRT-LLM (nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc5.dev202611240007). Required environment:
#   RUN_DIR          writable directory for this run (logs, aiperf artifacts, HF cache), created by scripts/run_point.sh
#   HF_HUB           Hugging Face hub cache that holds the checkpoint and drafter snapshots (mounted read-only into the container)
#   MODEL            checkpoint snapshot directory inside HF_HUB (default: $HF_HUB/models--nvidia--Gemma-4-26B-A4B-NVFP4/snapshots/a19cfe00be84568a6867111c9a68c9c44fdcffe6)
#   DRAFTER          MTP drafter snapshot directory inside HF_HUB (default: $HF_HUB/models--google--gemma-4-26B-A4B-it-assistant/snapshots/6e5aaaf4c42b98394530b8fda2e95cadd65c151c)
RUN_DIR=${RUN_DIR:?}; HF_HUB=${HF_HUB:?}; MODEL=${MODEL:-$HF_HUB/models--nvidia--Gemma-4-26B-A4B-NVFP4/snapshots/a19cfe00be84568a6867111c9a68c9c44fdcffe6}; DRAFTER=${DRAFTER:-$HF_HUB/models--google--gemma-4-26B-A4B-it-assistant/snapshots/6e5aaaf4c42b98394530b8fda2e95cadd65c151c}
# Waits for the server on port 8000, runs aiperf at concurrency 96 and writes one RESULT line
set -euo pipefail
export HF_HOME=$RUN_DIR/slot0/hf_cache
export HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$RUN_DIR/slot0/hf_modules
python3 - <<PY
import time, urllib.request
deadline=time.monotonic()+3000
while time.monotonic()<deadline:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health",timeout=3) as r:
            if r.status == 200: break
    except Exception: pass
    time.sleep(5)
else:
    raise SystemExit("Server on 8000 not healthy within 3000 s")
PY
pip install --quiet --no-cache-dir aiperf==0.8.0
pip install --quiet --no-cache-dir --target /tmp/tf516 transformers==5.16.0
export PYTHONPATH=/tmp/tf516
python3 -c 'import transformers,importlib.metadata as m; print("client transformers",transformers.__version__); print("aiperf",m.version("aiperf"))'
# Output-correctness probe: greedy chat completion of "17 x 19" must contain 323; the verdict is recorded in the RESULT line.
python3 - <<PY
import json, urllib.request
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps({"model": "$MODEL",
    "messages": [{"role": "user", "content": "What is 17 times 19? Answer with just the number."}], "max_tokens": 32, "temperature": 0}).encode(),
    headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    verdict = "PASS" if "323" in text else "FAIL"
    open("$RUN_DIR/slot0/correctness.txt", "w").write(f"{verdict} {text.strip()[:80]!r}\n")
    print("CORRECTNESS", verdict, repr(text.strip()[:80]))
except Exception as e:
    open("$RUN_DIR/slot0/correctness.txt", "w").write(f"ERROR {e}\n"); print("CORRECTNESS ERROR", e)
PY
rc=0
for CONC in 96; do
  REQ=$(( CONC * 4 ))
  ART="$RUN_DIR/slot0/aiperf_artifacts"
  echo "=== arm conc=$CONC requests=$REQ warmup=$CONC -> $ART"
  aiperf profile --model $MODEL --url 127.0.0.1:8000 \
    --streaming --endpoint-type completions --endpoint v1/completions --ui-type none \
    --no-gpu-telemetry --use-server-token-count --use-legacy-max-tokens \
    --synthetic-input-tokens-mean 131072 --synthetic-input-tokens-stddev 0 --output-tokens-mean 1024 \
    --extra-inputs ignore_eos:true --random-seed 42 --extra-inputs temperature:0 \
    --concurrency $CONC --request-count $REQ --warmup-request-count $CONC \
    --artifact-dir "$ART" || { echo "arm conc=$CONC aiperf FAILED"; rc=1; continue; }
  ART="$ART" CONC="$CONC" python3 - <<PY
import json, os
art, conc = os.environ["ART"], int(os.environ["CONC"])
d=json.load(open(art+"/profile_export_aiperf.json")); r=d.get("records",d)
def g(k,s="avg"):
    v=r.get(k,{}); return v.get(s) if isinstance(v,dict) else None
row=dict(conc=conc, gpus=1, layout="TP1", isl=131072, osl=1024, prec="nvfp4", platform="vr",
         correctness=open("$RUN_DIR/slot0/correctness.txt").read().strip() if os.path.exists("$RUN_DIR/slot0/correctness.txt") else "n/a",
         output_tok_s=g("output_token_throughput"), total_tok_s=g("total_token_throughput"),
         req_s=g("request_throughput"), ttft_p50_ms=g("time_to_first_token","p50"), itl_p50_ms=g("inter_token_latency","p50"),
         tok_s_user_p50=g("output_token_throughput_per_user","p50"), requests=g("request_count"), req_lat_p50_ms=g("request_latency","p50"))
print("RESULT "+json.dumps(row))
open("$RUN_DIR/slot0/summary.json","w").write(json.dumps(row,indent=2)+"\n")
PY
done
exit $rc
