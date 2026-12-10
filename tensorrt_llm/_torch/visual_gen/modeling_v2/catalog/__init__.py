# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic VisualGen ops: each entry states its inputs and results, has a reference,
a fake for torch.compile, a ``supports`` check and a test, and takes another family's tensors
unchanged."""
