# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The tuned pair's FC1 / FC2 kernels: copies of the two cute_dsl_kernels/rubin/moe kernel files with the launcher's
# tuning hooks (set in ../launch.py); every other module (utils, custom_pipeline, inline_ptx, the hand-off
# primitives, ActivationType) is imported from the in-tree package.
