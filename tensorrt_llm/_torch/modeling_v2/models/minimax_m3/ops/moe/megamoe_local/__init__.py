# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MegaMoE local backend of the MiniMax-M3.1 DEP targets (``local_impl``).

Its host planning is the fork's ``kernels/megamoe/fork/megamoe_local_plan``. The backend is imported on first use
(``local_impl``), which registers it with the MoE resolution.
"""
