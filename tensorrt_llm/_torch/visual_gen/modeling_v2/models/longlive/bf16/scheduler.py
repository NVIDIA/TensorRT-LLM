# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch


class LongLiveScheduler:
    """Run the release's four-step flow UniPC schedule with upstream BF16 rounding."""

    def __init__(self) -> None:
        training_sigma = np.float32(0.999).item()
        base_sigmas = np.linspace(training_sigma, 0.0, 5)
        shifted = 5.0 * base_sigmas / (1.0 + 4.0 * base_sigmas)
        self.timesteps = torch.from_numpy((shifted[:-1] * 1000).astype(np.int64))
        self._sigmas = torch.from_numpy(shifted.astype(np.float32))
        self._alphas = 1.0 - self._sigmas
        self._log_ratios = self._alphas.log() - self._sigmas.log()
        self._step_index = 0
        self._last_sample: torch.Tensor | None = None
        self._last_clean: torch.Tensor | None = None
        self._earlier_clean: torch.Tensor | None = None

    def _coefficients(self, current: int, target: int) -> tuple[torch.Tensor, ...]:
        step = self._log_ratios[target] - self._log_ratios[current]
        phi = torch.expm1(-step)
        sample_weight = self._sigmas[target] / self._sigmas[current]
        clean_weight = self._alphas[target] * phi
        return step, phi, sample_weight, clean_weight

    def _correct(
        self,
        index: int,
        clean: torch.Tensor,
        last_sample: torch.Tensor,
        last_clean: torch.Tensor,
    ) -> torch.Tensor:
        step, phi, sample_weight, clean_weight = self._coefficients(index - 1, index)
        delta = clean - last_clean
        earlier_clean = self._earlier_clean
        if earlier_clean is None:
            correction = 0.5 * delta
        else:
            ratio = (self._log_ratios[index - 2] - self._log_ratios[index - 1]) / step
            r = torch.tensor([ratio, 1.0], device=clean.device)
            basis = torch.stack((torch.ones_like(r), r))
            second_phi = phi / -step - 1.0
            third_phi = second_phi / -step - 0.5
            coefficients = torch.tensor(
                [second_phi / phi, 2.0 * third_phi / phi], device=clean.device
            )
            weights = torch.linalg.solve(basis, coefficients).to(clean.dtype)
            previous_delta = (earlier_clean - last_clean) / ratio
            history = torch.einsum("k,bkc...->bc...", weights[:-1], previous_delta.unsqueeze(1))
            correction = history + weights[-1] * delta
        return sample_weight * last_sample - clean_weight * last_clean - clean_weight * correction

    def step(self, flow: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        """Update the sample from predicted flow at the next of four timesteps."""
        index = self._step_index
        # Preserve the upstream BF16 rounding with CPU scalar operands.
        clean = sample - self._sigmas[index] * flow
        last_clean = self._last_clean
        last_sample = self._last_sample
        if last_clean is not None and last_sample is not None:
            sample = self._correct(index, clean, last_sample, last_clean)

        step, _, sample_weight, clean_weight = self._coefficients(index, index + 1)
        updated = sample_weight * sample - clean_weight * clean
        if last_clean is not None and index + 1 < len(self.timesteps):
            ratio = (self._log_ratios[index - 1] - self._log_ratios[index]) / step
            previous_delta = (last_clean - clean) / ratio
            updated = updated - clean_weight * (0.5 * previous_delta)

        self._earlier_clean = last_clean
        self._last_clean = clean
        self._last_sample = sample
        self._step_index += 1
        return updated
