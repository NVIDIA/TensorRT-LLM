// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Declaration of the entry point; torch.utils.cpp_extension.load_inline generates the binding from it.
void host_ar(torch::Tensor x, torch::Tensor out, int64_t mail, int64_t rank, int64_t world, int64_t slot_stride,
    int64_t rank_stride, torch::Tensor ctr, torch::Tensor done, int64_t blocks, int64_t max_spin);
