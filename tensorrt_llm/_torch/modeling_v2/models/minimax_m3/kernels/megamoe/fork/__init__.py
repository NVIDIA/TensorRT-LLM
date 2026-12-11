# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): a fork of the MegaMoE CuteDSL stack (kernels, levers, backend and torch op) for the
# MiniMax-M3.1 DEP decode. The shared copy (tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe and moe/fused_moe/mega_moe)
# lacks the M3.1 levers this decode is measured with (gen-phase specialization, token comm, route-quant fold,
# die-aware placement, fenceless combine, EP32 replicas, top-k reduce tail); merging them into the shared copy, which
# GLM / Kimi / DeepSeek-V4 also run, is a separate change. Only this family's local MegaMoE leaf
# (ops/moe/megamoe_local) builds on the fork; every other model keeps the shared copy. Each file names its origin in
# a FORKED_FROM line; the torch op is registered as m31_megamoe::cute_dsl_megamoe_nvfp4_blackwell so it does not
# collide with the shared trtllm:: op.
"""MegaMoE CuteDSL stack forked for the MiniMax-M3.1 DEP targets (see the MV2-EXCEPTION above)."""
