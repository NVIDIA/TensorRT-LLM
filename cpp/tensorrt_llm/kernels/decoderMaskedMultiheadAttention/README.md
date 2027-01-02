<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decode attention component

Consumers link `tllm::kernel_attention_decode`. The existing
`tllm::kernel_mmha` alias and `tllm_kernel_mmha` archive identify the same
launcher component. XQA host objects remain owned by `decoder_attention_src`.

On Linux, the component links two private shared backends,
`libdecoder_attention_0.so` and `libdecoder_attention_1.so`. The first owns
head dimensions 32, 64, and 128 and retains the cascade workspace exports.
The second owns the extra dimensions; `FAST_BUILD` selects only 256 there.
Windows uses the static instantiation backend and retains cascade in the facade.

The shard constructor applies CUDA settings and the GNU ELF payload layout to
every shared backend. It also registers each backend for the component and the
configuration-specific `tllm_decoder_libraries-<config>.txt` manifest. Wheel
staging consumes this manifest rather than reconstructing shard paths.

Private dependencies prevent implementation usage requirements from propagating
to consumers. They do not remove host support objects retained in each shared
library. Keep host-support consolidation and shard rebalancing separate from the
logical component boundary. Evaluate either using matched per-library and wheel
sizes, retained objects and exports, CUDA registration, and representative GPU
execution on production SM profiles for x86_64 and SBSA. A small host fixture or
an SM80 fast build does not establish payload balance or broad-profile link safety.
