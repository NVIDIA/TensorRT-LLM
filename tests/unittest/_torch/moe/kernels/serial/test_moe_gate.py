# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


import pytest
import torch
import torch.nn.functional as F

import tensorrt_llm  # noqa: F401  # Import to load C++ extensions

# Constants from config (can be adjusted for testing)
N_EXPERTS = 256
N_EXPERTS_PRO = 384
TOPK = 6


def pytorch_gate_forward(
    scores: torch.Tensor,
    bias: torch.Tensor = None,
    input_ids: torch.Tensor = None,
    tid2eid: torch.Tensor = None,
    route_scale: float = 1.5,
    is_hash: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Reference PyTorch implementation of gate forward.

    Args:
        scores: [batch_size, n_experts] - pre-computed scores
        bias: [n_experts] - expert bias (used in non-hash mode)
        input_ids: [batch_size] - token IDs (used in hash mode)
        tid2eid: [vocab_size, topk] - token to expert mapping (used in hash mode)
        route_scale: scalar to multiply final weights
        is_hash: whether to use hash routing or topk routing

    Returns:
        weights: [batch_size, topk] - normalized routing weights
        indices: [batch_size, topk] - selected expert indices
    """

    # Apply score function: softplus + sqrt
    scores = F.softplus(scores).sqrt()
    original_scores = scores

    # Add bias for topk selection (non-hash mode)
    if not is_hash and bias is not None:
        scores = scores + bias.float()

    # Select experts
    if is_hash:
        # Hash mode: directly lookup from tid2eid
        indices = tid2eid[input_ids]  # [batch_size, topk]
    else:
        # Topk mode: select top-k experts
        indices = scores.topk(TOPK, dim=-1)[1]  # [batch_size, topk]

    # Gather original weights (without bias)
    weights = original_scores.gather(1, indices.long())

    # Normalize weights
    weights = weights / weights.sum(dim=-1, keepdim=True)

    # Apply route scale
    weights = weights * route_scale

    return weights, indices.int()


class TestMoeGate:
    """Test suite for MOE gate forward operation."""

    @pytest.mark.parametrize("batch_size", [1, 4, 32, 128])
    @pytest.mark.parametrize("route_scale", [1.0, 1.5, 2.0])
    def test_gate_forward_non_hash(self, batch_size, route_scale):
        """Test non-hash (topk) mode gate forward."""
        # Generate random scores
        scores = torch.randn(batch_size, N_EXPERTS, dtype=torch.float32, device="cuda")
        bias = torch.randn(N_EXPERTS, dtype=torch.float32, device="cuda")

        # Pre-allocate outputs
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        # Empty tensors for hash mode parameters
        input_ids_tensor = torch.empty(0, dtype=torch.int32, device="cuda")
        tid2eid_tensor = torch.empty(0, dtype=torch.int32, device="cuda")

        # Call CUDA kernel
        torch.ops.trtllm.gate_forward(
            scores,
            bias,
            input_ids_tensor,
            tid2eid_tensor,
            out_weights,
            out_indices,
            TOPK,
            route_scale,
            False,
        )

        # Compute reference
        ref_weights, ref_indices = pytorch_gate_forward(
            scores, bias=bias, route_scale=route_scale, is_hash=False
        )

        # Verify shapes
        assert out_weights.shape == (batch_size, TOPK), (
            f"weights shape mismatch: {out_weights.shape}"
        )
        assert out_indices.shape == (batch_size, TOPK), (
            f"indices shape mismatch: {out_indices.shape}"
        )

        # Verify values
        assert torch.equal(out_indices, ref_indices), (
            f"Indices mismatch:\nCUDA: {out_indices}\nRef:  {ref_indices}"
        )
        assert torch.allclose(out_weights, ref_weights, rtol=1e-4, atol=1e-5), (
            f"Weights mismatch (max diff: {(out_weights - ref_weights).abs().max():.6f})"
        )

    @pytest.mark.parametrize("batch_size", [1, 4, 32, 128])
    @pytest.mark.parametrize("route_scale", [1.0, 1.5, 2.0])
    @pytest.mark.parametrize("vocab_size", [1000, 10000])
    def test_gate_forward_hash(self, batch_size, route_scale, vocab_size):
        """Test hash mode gate forward."""
        # Generate random scores
        scores = torch.randn(batch_size, N_EXPERTS, dtype=torch.float32, device="cuda")
        input_ids = torch.randint(0, vocab_size, (batch_size,), dtype=torch.int32, device="cuda")
        tid2eid = torch.randint(0, N_EXPERTS, (vocab_size, TOPK), dtype=torch.int32, device="cuda")

        # Pre-allocate outputs
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        # Empty tensors for non-hash mode parameters
        bias = torch.empty(0, dtype=torch.float32, device="cuda")

        # Call CUDA kernel
        torch.ops.trtllm.gate_forward(
            scores, bias, input_ids, tid2eid, out_weights, out_indices, TOPK, route_scale, True
        )

        # Compute reference
        ref_weights, ref_indices = pytorch_gate_forward(
            scores, input_ids=input_ids, tid2eid=tid2eid, route_scale=route_scale, is_hash=True
        )

        # Verify shapes
        assert out_weights.shape == (batch_size, TOPK), (
            f"weights shape mismatch: {out_weights.shape}"
        )
        assert out_indices.shape == (batch_size, TOPK), (
            f"indices shape mismatch: {out_indices.shape}"
        )

        # Verify values
        assert torch.equal(out_indices, ref_indices), (
            f"Indices mismatch:\nCUDA: {out_indices}\nRef:  {ref_indices}"
        )
        assert torch.allclose(out_weights, ref_weights, rtol=1e-4, atol=1e-5), (
            f"Weights mismatch (max diff: {(out_weights - ref_weights).abs().max():.6f})"
        )

    @pytest.mark.parametrize("is_hash", [False, True])
    def test_gate_forward_384_experts(self, is_hash):
        """Test DeepSeek-V4-Pro expert count."""
        batch_size = 8
        route_scale = 1.5
        scores = torch.randn(batch_size, N_EXPERTS_PRO, dtype=torch.float32, device="cuda")
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        if is_hash:
            vocab_size = 1024
            input_ids = torch.randint(
                0, vocab_size, (batch_size,), dtype=torch.int32, device="cuda"
            )
            tid2eid = torch.randint(
                0, N_EXPERTS_PRO, (vocab_size, TOPK), dtype=torch.int32, device="cuda"
            )
            bias = torch.empty(0, dtype=torch.float32, device="cuda")
            ref_weights, ref_indices = pytorch_gate_forward(
                scores, input_ids=input_ids, tid2eid=tid2eid, route_scale=route_scale, is_hash=True
            )
        else:
            bias = torch.randn(N_EXPERTS_PRO, dtype=torch.float32, device="cuda")
            input_ids = torch.empty(0, dtype=torch.int32, device="cuda")
            tid2eid = torch.empty(0, dtype=torch.int32, device="cuda")
            ref_weights, ref_indices = pytorch_gate_forward(
                scores, bias=bias, route_scale=route_scale, is_hash=False
            )

        torch.ops.trtllm.gate_forward(
            scores, bias, input_ids, tid2eid, out_weights, out_indices, TOPK, route_scale, is_hash
        )

        assert torch.equal(out_indices, ref_indices)
        assert torch.allclose(out_weights, ref_weights, rtol=1e-4, atol=1e-5)

    def test_gate_forward_deterministic(self):
        """Test that gate forward is deterministic across multiple runs."""
        batch_size = 16
        scores = torch.randn(batch_size, N_EXPERTS, dtype=torch.float32, device="cuda")
        bias = torch.randn(N_EXPERTS, dtype=torch.float32, device="cuda")

        # Run multiple times
        results_weights = []
        results_indices = []
        for _ in range(5):
            out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
            out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

            torch.ops.trtllm.gate_forward(
                scores,
                bias,
                torch.empty(0, dtype=torch.int32, device="cuda"),
                torch.empty(0, dtype=torch.int32, device="cuda"),
                out_weights,
                out_indices,
                TOPK,
                1.5,
                False,
            )

            results_weights.append(out_weights.clone())
            results_indices.append(out_indices.clone())

        # Verify all results are identical
        for i in range(1, len(results_weights)):
            assert torch.equal(results_indices[0], results_indices[i]), (
                "Gate forward is not deterministic (indices differ)"
            )
            assert torch.equal(results_weights[0], results_weights[i]), (
                "Gate forward is not deterministic (weights differ)"
            )

    def test_gate_forward_edge_cases(self):
        """Test edge cases."""
        # Test with single token
        scores = torch.randn(1, N_EXPERTS, dtype=torch.float32, device="cuda")
        bias = torch.randn(N_EXPERTS, dtype=torch.float32, device="cuda")
        out_weights = torch.empty(1, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(1, TOPK, dtype=torch.int32, device="cuda")

        torch.ops.trtllm.gate_forward(
            scores,
            bias,
            torch.empty(0, dtype=torch.int32, device="cuda"),
            torch.empty(0, dtype=torch.int32, device="cuda"),
            out_weights,
            out_indices,
            TOPK,
            1.5,
            False,
        )

        # Verify weights sum to approximately route_scale
        assert torch.allclose(
            out_weights.sum(dim=-1), torch.tensor([1.5], device="cuda"), rtol=1e-4
        )

        # Test with all equal scores (tie-breaking should be deterministic)
        scores = torch.ones(4, N_EXPERTS, dtype=torch.float32, device="cuda")
        bias = torch.zeros(N_EXPERTS, dtype=torch.float32, device="cuda")
        out_weights = torch.empty(4, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(4, TOPK, dtype=torch.int32, device="cuda")

        torch.ops.trtllm.gate_forward(
            scores,
            bias,
            torch.empty(0, dtype=torch.int32, device="cuda"),
            torch.empty(0, dtype=torch.int32, device="cuda"),
            out_weights,
            out_indices,
            TOPK,
            1.0,
            False,
        )

        # With equal scores, weights should be equal
        assert torch.allclose(out_weights, out_weights[0:1].expand(4, TOPK), rtol=1e-4)

    @pytest.mark.parametrize("is_hash", [False, True])
    def test_gate_forward_without_tokens_launches_nothing(self, is_hash):
        """Regression: gate_forward launched an empty grid on an empty batch, leaving a launch
        error pending for the next op that checks its launches."""

        def pending_launch_error():
            # An op that checks its launches (route staging of one row) reports and clears it.
            ids = torch.zeros(1, TOPK, dtype=torch.int32, device="cuda")
            weights = torch.zeros(1, TOPK, device="cuda")
            try:
                torch.ops.trtllm.megamoe_stage_routes(ids, weights, ids.clone(), weights.clone())
            except RuntimeError as error:
                return repr(error)
            return None

        pending_launch_error()  # clear an error an earlier test may have left
        empty_ids = torch.empty(0, dtype=torch.int32, device="cuda")
        bias = torch.empty(0 if is_hash else N_EXPERTS, dtype=torch.float32, device="cuda")
        tid2eid = torch.zeros(16, TOPK, dtype=torch.int32, device="cuda") if is_hash else empty_ids
        torch.ops.trtllm.gate_forward(
            torch.empty(0, N_EXPERTS, dtype=torch.float32, device="cuda"),
            bias,
            empty_ids,
            tid2eid,
            torch.empty(0, TOPK, dtype=torch.float32, device="cuda"),
            torch.empty(0, TOPK, dtype=torch.int32, device="cuda"),
            TOPK,
            1.0,
            is_hash,
        )
        torch.cuda.synchronize()
        assert pending_launch_error() is None

    @pytest.mark.parametrize("batch_size", [32, 128, 256, 1024])
    def test_gate_forward_performance(self, batch_size):
        """Benchmark gate forward for different batch sizes."""
        scores = torch.randn(batch_size, N_EXPERTS, dtype=torch.float32, device="cuda")
        bias = torch.randn(N_EXPERTS, dtype=torch.float32, device="cuda")
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        # Warmup
        for _ in range(10):
            torch.ops.trtllm.gate_forward(
                scores,
                bias,
                torch.empty(0, dtype=torch.int32, device="cuda"),
                torch.empty(0, dtype=torch.int32, device="cuda"),
                out_weights,
                out_indices,
                TOPK,
                1.5,
                False,
            )

        torch.cuda.synchronize()

        # Benchmark
        import time

        n_runs = 100
        start = time.perf_counter()
        for _ in range(n_runs):
            torch.ops.trtllm.gate_forward(
                scores,
                bias,
                torch.empty(0, dtype=torch.int32, device="cuda"),
                torch.empty(0, dtype=torch.int32, device="cuda"),
                out_weights,
                out_indices,
                TOPK,
                1.5,
                False,
            )
        torch.cuda.synchronize()
        end = time.perf_counter()

        avg_time_ms = (end - start) * 1000.0 / n_runs
        print(f"\nBatch size {batch_size}: {avg_time_ms:.4f} ms per iteration")

        # Basic sanity check that it completed successfully
        assert out_weights.shape == (batch_size, TOPK)
        assert out_indices.shape == (batch_size, TOPK)


class TestMoeGateHashTid2EidBounds:
    """Hash-mode gate_forward must stay in bounds for any input_ids or tid2eid content.

    tid2eid is copied verbatim from the checkpoint (see DeepseekV4Gate.load_weights),
    so both input_ids row lookups and tid2eid expert entries must be bounded before
    indexing tid2eid or the per-warp score window, and host-side checks must enforce
    CUDA residency, device match, dtype, contiguity, and non-empty table shape.
    """

    @staticmethod
    def clamped_hash_reference(scores, input_ids, tid2eid, n_experts, vocab_size, route_scale=1.5):
        """Per-slot hash-mode routing weights computed from the clamped lookups.

        Mirrors gate_forward_kernel: each expert score is sqrt(softplus(score)),
        the topK selected scores are normalized by their sum and scaled by
        route_scale. The tid2eid row (token_id) and each tid2eid entry (expert_id)
        are clamped exactly as the kernel clamps them, so every individual weight
        and index is compared, not only the row sum.
        """
        clamped_experts = tid2eid[input_ids.clamp(0, vocab_size - 1).long()].clamp(0, n_experts - 1)
        expert_scores = torch.sqrt(torch.nn.functional.softplus(scores))
        values = expert_scores.gather(1, clamped_experts.long())
        ref_weights = values / (values.sum(dim=-1, keepdim=True) + 1e-20) * route_scale
        return ref_weights, clamped_experts

    @pytest.mark.parametrize("n_experts", [N_EXPERTS, N_EXPERTS_PRO])
    def test_valid_tid2eid_table_matches_reference(self, n_experts):
        """Benign control: valid tables route exactly as the reference does."""
        batch_size, vocab_size = 8, 128
        scores = torch.randn(batch_size, n_experts, dtype=torch.float32, device="cuda")
        input_ids = torch.randint(0, vocab_size, (batch_size,), dtype=torch.int32, device="cuda")
        tid2eid = torch.randint(0, n_experts, (vocab_size, TOPK), dtype=torch.int32, device="cuda")
        bias = torch.empty(0, dtype=torch.float32, device="cuda")
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        torch.ops.trtllm.gate_forward(
            scores, bias, input_ids, tid2eid, out_weights, out_indices, TOPK, 1.5, True
        )

        ref_weights, ref_indices = pytorch_gate_forward(
            scores, input_ids=input_ids, tid2eid=tid2eid, route_scale=1.5, is_hash=True
        )
        assert torch.equal(out_indices, ref_indices)
        assert torch.allclose(out_weights, ref_weights, rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize(
        ("n_experts", "bad_id"),
        [
            (N_EXPERTS, -1),
            (N_EXPERTS, N_EXPERTS),
            (N_EXPERTS, 1 << 30),
            (N_EXPERTS_PRO, -1),
            (N_EXPERTS_PRO, N_EXPERTS_PRO),
            (N_EXPERTS_PRO, 1 << 30),
        ],
    )
    def test_out_of_range_tid2eid_entries_stay_in_bounds(self, n_experts, bad_id):
        """An out-of-range tid2eid entry must clamp into [0, n_experts)."""
        batch_size, vocab_size = 8, 128
        scores = torch.randn(batch_size, n_experts, dtype=torch.float32, device="cuda")
        input_ids = torch.arange(batch_size, dtype=torch.int32, device="cuda")
        tid2eid = torch.randint(0, n_experts, (vocab_size, TOPK), dtype=torch.int32, device="cuda")
        tid2eid[:batch_size, 0] = bad_id
        bias = torch.empty(0, dtype=torch.float32, device="cuda")
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        torch.ops.trtllm.gate_forward(
            scores, bias, input_ids, tid2eid, out_weights, out_indices, TOPK, 1.5, True
        )

        expected_expert = 0 if bad_id < 0 else n_experts - 1
        assert torch.all(out_indices[:, 0] == expected_expert)
        assert out_indices.min() >= 0, f"out_indices has an entry below 0: {out_indices}"
        assert out_indices.max() < n_experts, f"out_indices has an entry >= {n_experts}: {out_indices}"
        # Each routing weight must be the normalized score of the clamped expert,
        # not merely one of many weight sets that happen to sum to route_scale.
        ref_weights, ref_indices = self.clamped_hash_reference(scores, input_ids, tid2eid, n_experts, vocab_size)
        assert torch.equal(out_indices, ref_indices)
        assert torch.allclose(out_weights, ref_weights, rtol=1e-4, atol=1e-5)
        assert torch.allclose(
            out_weights.sum(dim=-1),
            torch.full((batch_size,), 1.5, device="cuda", dtype=torch.float32),
            rtol=1e-4,
        )

    @pytest.mark.parametrize("n_experts", [N_EXPERTS, N_EXPERTS_PRO])
    @pytest.mark.parametrize("bad_token_kind", ["neg", "at_vocab", "large"])
    def test_out_of_range_input_ids_stay_in_bounds(self, n_experts, bad_token_kind):
        """A negative or oversized input_id must clamp to a valid tid2eid row."""
        batch_size, vocab_size = 8, 128
        scores = torch.randn(batch_size, n_experts, dtype=torch.float32, device="cuda")
        input_ids = torch.arange(batch_size, dtype=torch.int32, device="cuda")
        bad_token = -1 if bad_token_kind == "neg" else (vocab_size if bad_token_kind == "at_vocab" else 1 << 30)
        input_ids[0] = bad_token
        tid2eid = torch.randint(0, n_experts, (vocab_size, TOPK), dtype=torch.int32, device="cuda")
        tid2eid[0] = torch.arange(TOPK, dtype=torch.int32, device="cuda")
        tid2eid[vocab_size - 1] = torch.arange(n_experts - TOPK, n_experts, dtype=torch.int32, device="cuda")
        bias = torch.empty(0, dtype=torch.float32, device="cuda")
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        torch.ops.trtllm.gate_forward(
            scores, bias, input_ids, tid2eid, out_weights, out_indices, TOPK, 1.5, True
        )

        expected_row = 0 if bad_token < 0 else vocab_size - 1
        assert torch.equal(out_indices[0], tid2eid[expected_row])
        assert out_indices.min() >= 0
        assert out_indices.max() < n_experts
        # Each routing weight must be the normalized score of the clamped row's expert.
        ref_weights, ref_indices = self.clamped_hash_reference(scores, input_ids, tid2eid, n_experts, vocab_size)
        assert torch.equal(out_indices, ref_indices)
        assert torch.allclose(out_weights, ref_weights, rtol=1e-4, atol=1e-5)
        assert torch.allclose(
            out_weights.sum(dim=-1),
            torch.full((batch_size,), 1.5, device="cuda", dtype=torch.float32),
            rtol=1e-4,
        )

    @pytest.mark.parametrize(
        "case",
        [
            "input_ids_cpu",
            "tid2eid_cpu",
            "tid2eid_int64",
            "input_ids_int64",
            "input_ids_non_contiguous",
            "tid2eid_non_contiguous",
            "input_ids_wrong_numel",
            "tid2eid_wrong_dim",
            "tid2eid_empty_vocab",
            "tid2eid_wrong_last_dim",
        ],
    )
    def test_invalid_hash_mode_inputs_are_rejected(self, case):
        """Hash-mode device and layout violations fail fast before kernel launch."""
        batch_size, n_experts, vocab_size = 4, N_EXPERTS, 64
        scores = torch.randn(batch_size, n_experts, dtype=torch.float32, device="cuda")
        bias = torch.empty(0, dtype=torch.float32, device="cuda")
        input_ids = torch.arange(batch_size, dtype=torch.int32, device="cuda")
        tid2eid = torch.randint(0, n_experts, (vocab_size, TOPK), dtype=torch.int32, device="cuda")
        if case == "input_ids_cpu":
            input_ids = input_ids.cpu()
        elif case == "tid2eid_cpu":
            tid2eid = tid2eid.cpu()
        elif case == "tid2eid_int64":
            tid2eid = tid2eid.to(torch.int64)
        elif case == "input_ids_int64":
            input_ids = input_ids.to(torch.int64)
        elif case == "input_ids_non_contiguous":
            input_ids = torch.arange(2 * batch_size, dtype=torch.int32, device="cuda")[::2]
        elif case == "tid2eid_non_contiguous":
            tid2eid = torch.randint(0, n_experts, (vocab_size, 2 * TOPK), dtype=torch.int32, device="cuda")[
                :, ::2
            ]
        elif case == "input_ids_wrong_numel":
            input_ids = torch.arange(batch_size + 1, dtype=torch.int32, device="cuda")
        elif case == "tid2eid_wrong_dim":
            tid2eid = torch.randint(0, n_experts, (vocab_size * TOPK,), dtype=torch.int32, device="cuda")
        elif case == "tid2eid_empty_vocab":
            tid2eid = torch.empty((0, TOPK), dtype=torch.int32, device="cuda")
        elif case == "tid2eid_wrong_last_dim":
            tid2eid = torch.randint(0, n_experts, (vocab_size, TOPK + 1), dtype=torch.int32, device="cuda")
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda")

        with pytest.raises(RuntimeError, match="hash mode"):
            torch.ops.trtllm.gate_forward(
                scores, bias, input_ids, tid2eid, out_weights, out_indices, TOPK, 1.5, True
            )

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires at least 2 CUDA devices")
    @pytest.mark.parametrize("bad_tensor", ["input_ids", "tid2eid"])
    def test_cross_device_hash_mode_inputs_are_rejected(self, bad_tensor):
        """Hash-mode inputs on a different CUDA device fail fast before launch."""
        batch_size, n_experts, vocab_size = 4, N_EXPERTS, 64
        scores = torch.randn(batch_size, n_experts, dtype=torch.float32, device="cuda:0")
        bias = torch.empty(0, dtype=torch.float32, device="cuda:0")
        input_ids = torch.arange(batch_size, dtype=torch.int32, device="cuda:0")
        tid2eid = torch.randint(0, n_experts, (vocab_size, TOPK), dtype=torch.int32, device="cuda:0")
        if bad_tensor == "input_ids":
            input_ids = input_ids.to("cuda:1")
        else:
            tid2eid = tid2eid.to("cuda:1")
        out_weights = torch.empty(batch_size, TOPK, dtype=torch.float32, device="cuda:0")
        out_indices = torch.empty(batch_size, TOPK, dtype=torch.int32, device="cuda:0")

        with pytest.raises(RuntimeError, match="same device"):
            torch.ops.trtllm.gate_forward(
                scores, bias, input_ids, tid2eid, out_weights, out_indices, TOPK, 1.5, True
            )


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])
