# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from ...kernels.spec.dspark_next_step import launch
from ..attention.decode_page_copies import DecodePage


class K31DrafterStepFold:
    """A model-local DSpark handoff for one eight-token generation block."""

    @staticmethod
    def supports(model_config):
        spec = getattr(model_config, "spec_config", None)
        mapping = model_config.mapping
        return (
            get_env_enable_pdl()
            and mapping.tp_size == 16
            and mapping.pp_size == 1
            and not mapping.enable_attention_dp
            and getattr(model_config, "max_batch_size", None) == 1
            and getattr(spec, "max_draft_len", None) == 7
            and not getattr(spec, "enable_confidence_scheduling", False)
            and not getattr(spec, "draft_len_schedule", None)
        )

    def __init__(self):
        self.binding = 0
        self.store = None
        self.inputs = None
        self.control = None
        self.armed = None
        self.staged = None
        self.control_host = None
        self.completed = None
        self.store_copies_done = None

    def bind_engine_buffers(
        self, input_ids, draft_tokens, position_id_offsets, kv_lens_offsets, max_batch_size
    ):
        self.binding += 1
        self.inputs = (input_ids, draft_tokens, position_id_offsets, kv_lens_offsets)
        dev = input_ids.device
        self.control = device_copy.DeviceCopyBuffer(
            torch.full((1,), -1, dtype=torch.int32, device=dev),
            site=DecodePage.DRAFT_STORE_SLOT,
            pin_memory=prefer_pinned(),
        )
        self.control_host = None
        self.armed = self.staged = None
        self.completed = None
        self.store_copies_done = torch.cuda.Event(external=True)
        self.store_copies_done.record(torch.cuda.current_stream(dev))

    def bind_sampler_store(self, store):
        self.binding += 1
        self.store = store
        self.armed = self.staged = None

    def begin_step(self, seq_slots, num_rows):
        slot = None
        if self.store is not None and seq_slots is not None and num_rows == len(seq_slots) == 1:
            row = seq_slots[0]
            if isinstance(row, int) and 0 <= row < self.store.new_tokens_lens.numel():
                slot = row
        staged = slot is not None and self.staged == slot
        self.staged = None
        self.armed = slot
        value = -1 if slot is None else slot
        if self.control is not None:
            if self.control_host is None or self.control_host[0] != value:
                self.control_host = (value, torch.tensor([value], dtype=torch.int32, device="cpu"))
            self.control.update(self.control_host[1])
        if staged:
            logger.info_once(
                "Kimi K3.1 DSpark staged the next eight verification inputs in the previous model graph",
                key="k31_dspark_prior_inputs_staged",
            )
        return staged

    def gather(self, *args, **kwargs):
        return False

    def scatter(self, *args, **kwargs):
        return False

    def finish(self, kv, rewind, accepted, batch, num, draft, apply):
        if (
            self.control is None
            or self.store is None
            or self.inputs is None
            or accepted.shape != (1, 8)
            or draft.shape != (1, 7)
            or batch.shape != (1,)
            or num.shape != (1,)
        ):
            return None
        # A context-only batch can carry an empty generation rewind.
        if apply and (kv.shape != (1,) or rewind.shape != (1,)):
            return None
        if accepted.dtype != torch.int32 or batch.device != accepted.device:
            return None
        store = self.store
        a, b = store.new_tokens.squeeze(-1).T, store.next_new_tokens.squeeze(-1).T
        c, lengths = store.next_draft_tokens, store.new_tokens_lens
        if (
            any(
                v.ndim != 2 or not 0 < v.shape[1] <= 128 or v.shape[0] != lengths.numel()
                for v in (a, b, c)
            )
            or lengths.ndim != 1
        ):
            return None
        ids, di, pos, ko = self.inputs
        if (
            any(v.ndim != 1 or v.stride(0) != 1 for v in self.inputs)
            or min(ids.numel(), pos.numel()) < 8
            or di.numel() < 7
            or ko.numel() < 1
        ):
            return None
        if any(
            v.dtype != torch.int32 or v.device != accepted.device
            for v in (a, b, c, lengths, ids, di, pos, ko, num, draft, kv, rewind)
        ) or batch.dtype not in (torch.int32, torch.int64):
            return None
        out = accepted.new_empty((1, 8))
        if self.store_copies_done is not None:
            torch.cuda.current_stream(accepted.device).wait_event(self.store_copies_done)
        # The zero-length rewind operands are never accessed by the no-rewind specialization.
        operands = (
            accepted,
            batch,
            num,
            draft,
            kv if apply else num,
            rewind if apply else num,
            out,
            self.control.tensor,
            a,
            b,
            c,
            lengths,
            ids,
            di,
            pos,
            ko,
        )
        launch(operands, apply)
        self.completed = (accepted, num, draft, out)
        return out

    def tag_outputs(self, outputs):
        completed, self.completed = self.completed, None
        if completed is not None and all(
            outputs.get(key) is value
            for key, value in zip(
                ("new_tokens", "new_tokens_lens", "next_draft_tokens", "next_new_tokens"), completed
            )
        ):
            # The graph runner preserves scalar fields when it rebuilds tensor wrappers for replay.
            outputs["_k31_dspark_stored_rows"] = self.binding

    def sampler_rows_stored(self, outputs, num_skip, seq_slots):
        slot, self.armed = self.armed, None
        stored = (
            outputs.get("_k31_dspark_stored_rows") == self.binding
            and slot is not None
            and num_skip == 0
            and list(seq_slots) == [slot]
        )
        self.staged = slot if stored else None
        return stored
