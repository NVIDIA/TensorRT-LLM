# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Flow-matching UniPC multistep sampler of the Cosmos3 multiview checkpoints.

UniPC with the B(h) = expm1(h) variant ("bh2"), data (x0) prediction from a flow velocity,
predictor-corrector, lower-order final steps, run on an explicit sigma grid that ends in 0
(:func:`multiview_inputs.flow_unipc_schedule`). One model evaluation per step.

Arithmetic follows the reference sampler operation for operation, including where each value
lives: the sigmas stay a float32 CPU tensor, the solver coefficients are computed from them,
and the sample keeps the dtype it was given while the velocity keeps its own.
"""

from typing import List, Optional, Tuple, Union

import torch


class FlowUniPCMultistepSampler:
    """Stateful sampler over one sigma grid; call :meth:`step` once per timestep."""

    def __init__(
        self, sigmas: torch.Tensor, timesteps: torch.Tensor, solver_order: int = 2
    ) -> None:
        sigmas = torch.as_tensor(sigmas)
        timesteps = torch.as_tensor(timesteps)
        if sigmas.dtype != torch.float32 or sigmas.dim() != 1:
            raise ValueError(f"sigmas must be a 1-D float32 tensor, got {sigmas.dtype}.")
        if timesteps.dim() != 1 or sigmas.numel() != timesteps.numel() + 1:
            raise ValueError(
                f"Expected num_steps + 1 sigmas for num_steps timesteps, got {sigmas.numel()} "
                f"sigmas and {timesteps.numel()} timesteps."
            )
        if solver_order < 1:
            raise ValueError(f"solver_order must be >= 1, got {solver_order}.")
        self.sigmas = sigmas.to("cpu")
        self.timesteps = timesteps
        self.solver_order = solver_order
        self.model_outputs: List[Optional[torch.Tensor]] = [None] * solver_order
        self.lower_order_nums = 0
        self.last_sample: Optional[torch.Tensor] = None
        self.this_order = 0
        self.step_index = 0

    @staticmethod
    def _alpha_sigma(sigma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return 1 - sigma, sigma

    def _lambda(self, index: int) -> torch.Tensor:
        alpha, sigma = self._alpha_sigma(self.sigmas[index])
        return torch.log(alpha) - torch.log(sigma)

    def _coefficients(
        self, h: torch.Tensor, order: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hh = -h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        b_h = torch.expm1(hh)
        b = []
        for i in range(1, order + 1):
            b.append(h_phi_k * factorial_i / b_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i
        return h_phi_1, b_h, torch.tensor(b, device=device)

    def _rks_and_d1s(
        self,
        m0: torch.Tensor,
        lambda_s0: torch.Tensor,
        h: torch.Tensor,
        order: int,
        first_history_index: int,
    ) -> Tuple[List[Union[torch.Tensor, float]], List[torch.Tensor]]:
        rks, d1s = [], []
        for i in range(1, order):
            si = first_history_index - (i - 1)
            mi = self.model_outputs[-(i + 1)]
            rk = (self._lambda(si) - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk)
        rks.append(1.0)
        return rks, d1s

    def _predictor(self, sample: torch.Tensor, order: int) -> torch.Tensor:
        m0 = self.model_outputs[-1]
        sigma_t, sigma_s0 = self.sigmas[self.step_index + 1], self.sigmas[self.step_index]
        alpha_t, sigma_t = self._alpha_sigma(sigma_t)
        _, sigma_s0 = self._alpha_sigma(sigma_s0)
        lambda_t = self._lambda(self.step_index + 1)
        lambda_s0 = self._lambda(self.step_index)
        h = lambda_t - lambda_s0
        device = sample.device
        rks, d1s = self._rks_and_d1s(m0, lambda_s0, h, order, self.step_index - 1)
        rks = torch.tensor(rks, device=device)
        h_phi_1, b_h, b = self._coefficients(h, order, device)
        if d1s:
            d1s = torch.stack(d1s, dim=1)
            if order == 2:
                rhos_p = torch.tensor([0.5], dtype=sample.dtype, device=device)
            else:
                r = torch.stack([torch.pow(rks, i - 1) for i in range(1, order + 1)])
                rhos_p = torch.linalg.solve(r[:-1, :-1], b[:-1]).to(device).to(sample.dtype)
            pred_res = torch.einsum("k,bkc...->bc...", rhos_p, d1s)
        else:
            pred_res = 0
        x_t_ = sigma_t / sigma_s0 * sample - alpha_t * h_phi_1 * m0
        x_t = x_t_ - alpha_t * b_h * pred_res
        return x_t.to(sample.dtype)

    def _corrector(
        self, this_model_output: torch.Tensor, last_sample: torch.Tensor, this_sample: torch.Tensor
    ) -> torch.Tensor:
        order = self.this_order
        m0 = self.model_outputs[-1]
        sigma_t, sigma_s0 = self.sigmas[self.step_index], self.sigmas[self.step_index - 1]
        alpha_t, sigma_t = self._alpha_sigma(sigma_t)
        _, sigma_s0 = self._alpha_sigma(sigma_s0)
        lambda_t = self._lambda(self.step_index)
        lambda_s0 = self._lambda(self.step_index - 1)
        h = lambda_t - lambda_s0
        device = this_sample.device
        rks, d1s = self._rks_and_d1s(m0, lambda_s0, h, order, self.step_index - 2)
        rks = torch.tensor(rks, device=device)
        h_phi_1, b_h, b = self._coefficients(h, order, device)
        d1s = torch.stack(d1s, dim=1) if d1s else None
        if order == 1:
            rhos_c = torch.tensor([0.5], dtype=last_sample.dtype, device=device)
        else:
            r = torch.stack([torch.pow(rks, i - 1) for i in range(1, order + 1)])
            rhos_c = torch.linalg.solve(r, b).to(device).to(last_sample.dtype)
        x_t_ = sigma_t / sigma_s0 * last_sample - alpha_t * h_phi_1 * m0
        corr_res = torch.einsum("k,bkc...->bc...", rhos_c[:-1], d1s) if d1s is not None else 0
        d1_t = this_model_output - m0
        x_t = x_t_ - alpha_t * b_h * (corr_res + rhos_c[-1] * d1_t)
        return x_t.to(last_sample.dtype)

    def step(self, velocity: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        """Advance ``sample`` ``[B, ...]`` by one step given the flow ``velocity`` at it."""
        if self.step_index >= self.timesteps.numel():
            raise RuntimeError("FlowUniPCMultistepSampler: every step has already been taken.")
        # Data prediction x0 = x - sigma * v.
        model_output = sample - self.sigmas[self.step_index] * velocity
        if self.step_index > 0 and self.last_sample is not None:
            sample = self._corrector(model_output, self.last_sample, sample)

        for i in range(self.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
        self.model_outputs[-1] = model_output

        this_order = min(self.solver_order, self.timesteps.numel() - self.step_index)
        self.this_order = min(this_order, self.lower_order_nums + 1)
        self.last_sample = sample
        prev_sample = self._predictor(sample, self.this_order)
        if self.lower_order_nums < self.solver_order:
            self.lower_order_nums += 1
        self.step_index += 1
        return prev_sample


__all__ = ["FlowUniPCMultistepSampler"]
