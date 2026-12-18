<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
# Sim-Transfer reference

The test downloads `example2_edge.mp4` and `example2_upsampled_prompt.json` as the official
[NVIDIA sample inputs](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer/tree/3af18a4b0fd3dad879b7010c6145f01f5e25723e/assets/sample_data/example2).
The PNGs in `golden/visual_gen_lpips/visual_gen_lpips_golden_media_cosmos3_sim_transfer.zip` are RGB frames 0, 60, and 120 decoded from the vLLM-Omni result, not the
source RGB video. `provenance.json` records the model revision, runtime image
digest, generation settings, source-video SHA256, and fixture hashes.

The reference uses BF16, eager execution, one GB300 GPU, 121 frames at 832x480,
30 fps, seed 2025, a 30-latent-frame KV window, three sinks, 4096 maximum prompt
tokens, and the default control-emphasis directive. Guardrails are disabled.
The prompt is `json.dumps()` of the complete supplied JSON object. Each request
starts with `reset=True` and ends with `close_session=True`.

Pre-cache the pinned sample files when running with `HF_HUB_OFFLINE=1`.
