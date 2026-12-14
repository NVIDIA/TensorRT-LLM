#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# FP8 post-training quantization of google/gemma-4-26B-A4B-it with NVIDIA Model Optimizer (ModelOpt). Produces the FP8 checkpoint
# used by the fp8-* recipes. Run inside the TensorRT-LLM container nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc1.dev202610190007 on one GPU, with internet
# access (ModelOpt streams the calibration data from the Hugging Face Hub). Required environment:
#   SRC        snapshot directory of google/gemma-4-26B-A4B-it (revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
#   OUT        output directory for the FP8 checkpoint (this is FP8_CKPT for the recipes)
#   MODELOPT   checkout of https://github.com/NVIDIA/Model-Optimizer at commit 90f560dce1c5c424b283aa172cb63dcb35f9587e
set -euo pipefail
SRC=${SRC:?}; OUT=${OUT:?}; MODELOPT=${MODELOPT:?}
export PYTHONPATH=$MODELOPT:${PYTHONPATH:-}
python3 -c 'import torch, transformers, modelopt; print("torch", torch.__version__, "transformers", transformers.__version__, "modelopt", modelopt.__version__)'
cd "$MODELOPT/examples/hf_ptq"
# FP8 weights and activations for the linear layers, FP8 KV cache; default calibration set of hf_ptq.py, 512 samples
CUDA_VISIBLE_DEVICES=0 python3 hf_ptq.py --pyt_ckpt_path "$SRC" --qformat fp8 --kv_cache_qformat fp8_cast --calib_size 512 --export_path "$OUT" --trust_remote_code
# tokenizer and template files that the export does not copy
for f in tokenizer.json tokenizer_config.json chat_template.jinja processor_config.json generation_config.json; do
  [ -e "$OUT/$f" ] || cp -v "$SRC/$f" "$OUT/" 2>/dev/null || true
done
ls -la "$OUT"
