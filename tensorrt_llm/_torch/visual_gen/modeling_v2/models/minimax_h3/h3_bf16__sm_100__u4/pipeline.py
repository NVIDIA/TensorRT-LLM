# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin Modeling V2 target for MiniMax-H3 BF16 on 4x SM100 (Ulysses=4, CUDA graphs off)."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from transformers import AutoConfig

from tensorrt_llm._torch.visual_gen.config import DiffusionPipelineConfig
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger

from .components.dense_attention import warm_small_dense_sdpa
from .components.hetero_fmha import calibrate_and_apply_hetero_fmha
from .components.sequence_sharder import prewarm_hetero_token_balance
from .components.vae import set_audio_vae_graph_off_compile_enabled
from .h3_pipeline.pipeline import MiniMaxH3Pipeline
from .packing import MINIMAX_H3_TEXT_TAG

_GRAPH_OFF_COMPILE_OPTIONS = {
    "triton.cudagraphs": False,
    "triton.cudagraph_trees": False,
    "autotune_cudagraph_benchmarking": False,
    "max_autotune": False,
    "max_autotune_gemm": False,
    "max_autotune_pointwise": False,
    "coordinate_descent_tuning": False,
}

_SM100_U4_PROJ_MS = (8848, 8856, 8931, 8960, 9216, 9240, 9460, 9472, 9728)
_SM100_U4_AUDIO_MS = (410, 414)
_SM100_U4_DIT_LOCAL_MS = (
    7680,
    7936,
    7968,
    8192,
    8224,
    8448,
    8480,
    8704,
    8736,
    8960,
    8992,
    9216,
    9248,
    9472,
    9504,
    9728,
    9760,
    9984,
    10016,
    10240,
    10272,
    10496,
    10528,
)
_SM100_U4_TE_WARM_LENGTHS = (
    128,
    129,
    130,
    132,
    136,
    144,
    160,
    176,
    192,
    208,
    224,
    240,
    256,
)


def _graph_off_compile_options() -> dict[str, bool]:
    """Return per-call torch.compile graph-off options without mutating global Inductor config."""
    return dict(_GRAPH_OFF_COMPILE_OPTIONS)


class MiniMaxH3Bf16Sm100U4Pipeline(MiniMaxH3Pipeline):
    """Deployment-specific thin target for MiniMax-H3 BF16 on 4x SM100 with Ulysses=4."""

    @staticmethod
    def _normalize_pipeline_config(
        pipeline_config: DiffusionPipelineConfig,
    ) -> DiffusionPipelineConfig:
        import copy
        from dataclasses import is_dataclass, replace

        cfg = copy.copy(pipeline_config)
        attn = getattr(cfg, "attention", None)
        if (
            attn is not None
            and str(getattr(attn, "backend", "") or "").upper() == "CUTEDSL"
            and getattr(attn, "quant_attention_config", None) is None
            and getattr(attn, "sparse_attention_config", None) is None
        ):
            cfg.attention = attn.model_copy(update={"backend": "FLASHINFER"})
        tc = getattr(cfg, "torch_compile", None)
        if tc is not None and getattr(tc, "enable_autotune", False):
            cfg.torch_compile = tc.model_copy(update={"enable_autotune": False})
        if getattr(cfg, "model_configs", None):
            new_mc = dict(cfg.model_configs)
            for k, v in new_mc.items():
                v_attn = getattr(v, "attention", None)
                if (
                    v_attn is not None
                    and str(getattr(v_attn, "backend", "") or "").upper() == "CUTEDSL"
                    and getattr(v_attn, "quant_attention_config", None) is None
                    and getattr(v_attn, "sparse_attention_config", None) is None
                ):
                    updated_attn = v_attn.model_copy(update={"backend": "FLASHINFER"})
                    if hasattr(v, "model_copy"):
                        new_mc[k] = v.model_copy(update={"attention": updated_attn})
                    elif is_dataclass(v):
                        new_mc[k] = replace(v, attention=updated_attn)
                    else:
                        v_copy = copy.copy(v)
                        v_copy.attention = updated_attn
                        new_mc[k] = v_copy
            cfg.model_configs = new_mc
        return cfg

    def __init__(self, pipeline_config: DiffusionPipelineConfig):
        pipeline_config = self._normalize_pipeline_config(pipeline_config)
        self._error_coord_gloo_group = None
        self._token_ids_pinned_buf: torch.Tensor | None = None
        self._token_ids_transfer_event: torch.cuda.Event | None = None
        self._text_encoder_checkpoint_dir: str | None = None
        self._text_encoder_hidden_size: int | None = None
        super().__init__(pipeline_config)
        self._setup_error_coord_group()

    def _setup_error_coord_group(self) -> None:
        """Create an optional CPU-only Gloo group for zero-GPU-stall Python error coordination."""
        self._error_coord_gloo_group = None
        if self.world_size <= 1 or not dist.is_initialized():
            return
        if os.environ.get("H3_GLOO_ERROR_COORD", "1").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return
        if not hasattr(dist, "is_gloo_available") or not dist.is_gloo_available():
            return

        agree_dev = self.device if self.device.type == "cuda" else torch.device("cpu")
        gloo_pg = None
        local_ok = 0
        try:
            gloo_pg = dist.new_group(backend="gloo", timeout=timedelta(seconds=30))
            local_ok = 1 if gloo_pg is not None else 0
        except Exception as exc:
            logger.info(
                "MiniMax-H3 CPU Gloo error-coordination group unavailable (%s); "
                "using NCCL error coordination.",
                exc,
            )
            gloo_pg = None
            local_ok = 0

        flag = torch.tensor([local_ok], dtype=torch.int32, device=agree_dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if int(flag.item()) != 1 or gloo_pg is None:
            return

        probe_ok = 0
        try:
            probe = torch.zeros(1, dtype=torch.int32)
            dist.all_reduce(probe, op=dist.ReduceOp.MAX, group=gloo_pg)
            probe_ok = 1
        except Exception as exc:
            logger.info(
                "MiniMax-H3 CPU Gloo error-coordination probe failed (%s); "
                "using NCCL error coordination.",
                exc,
            )
            probe_ok = 0

        flag.fill_(probe_ok)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if int(flag.item()) == 1:
            self._error_coord_gloo_group = gloo_pg

    def _stage_token_ids_pinned(self, token_ids: list[int]) -> torch.Tensor:
        """Stage prompt token IDs in a reusable pinned host buffer when explicitly enabled."""
        if os.environ.get("H3_PINNED_H2D_STAGING", "0").strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            return torch.tensor([token_ids], dtype=torch.long, device=self.device)
        num_tokens = len(token_ids)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return torch.tensor([token_ids], dtype=torch.long, device=self.device)
        prev_event = getattr(self, "_token_ids_transfer_event", None)
        if prev_event is not None:
            if not prev_event.query():
                prev_event.synchronize()
            self._token_ids_transfer_event = None
        with torch.inference_mode(False):
            buf = getattr(self, "_token_ids_pinned_buf", None)
            cap = max(512, num_tokens)
            if buf is None or buf.numel() < num_tokens or not buf.is_pinned():
                buf = torch.empty(cap, dtype=torch.long, pin_memory=prefer_pinned())
                self._token_ids_pinned_buf = buf
            view = buf[:num_tokens]
            if num_tokens > 0:
                view.copy_(torch.tensor(token_ids, dtype=torch.long))
        return view.unsqueeze(0)

    def _record_token_ids_transfer(self) -> None:
        if (
            getattr(self, "_token_ids_pinned_buf", None) is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
            self._token_ids_transfer_event = event

    def _release_token_ids_staging(self) -> None:
        self._token_ids_pinned_buf = None
        self._token_ids_transfer_event = None

    def sleep(self) -> None:
        self._release_token_ids_staging()
        super().sleep()

    def cleanup(self) -> None:
        self._release_token_ids_staging()
        super().cleanup()

    def _load_text_encoder(self, checkpoint_dir: str, device: torch.device, offloaded):
        self._text_encoder_checkpoint_dir = checkpoint_dir
        try:
            te_cfg = AutoConfig.from_pretrained(checkpoint_dir, subfolder="text_encoder")
            if hasattr(te_cfg, "text_config") and hasattr(te_cfg.text_config, "hidden_size"):
                self._text_encoder_hidden_size = int(te_cfg.text_config.hidden_size)
        except Exception as exc:
            logger.warning("Could not read text_encoder hidden_size from config: %s", exc)
            self._text_encoder_hidden_size = None
        return super()._load_text_encoder(checkpoint_dir, device, offloaded)

    def _load_tensor_parallel_text_encoder(
        self,
        checkpoint_dir: str,
        device: torch.device,
    ):
        text_encoder = super()._load_tensor_parallel_text_encoder(checkpoint_dir, device)
        text_encoder.set_cuda_graph_enabled(False)
        if hasattr(text_encoder, "set_compiled_tp1_enabled"):
            compile_tp1 = os.environ.get("TRTLLM_H3_TE_TP1_COMPILE", "1").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            )
            text_encoder.set_compiled_tp1_enabled(compile_tp1)
        return text_encoder

    def _encode_prompt(
        self,
        prompt: str,
        keyframes: list[Image.Image],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._uses_tensor_parallel_text_encoder and keyframes:
            raise NotImplementedError(
                "MiniMax-H3 tensor-parallel text encoder currently supports "
                "text-only prompts; set text_encoder_tp_size=1 for keyframe requests."
            )
        if self.world_size == 1:
            return self._encode_prompt_local(prompt, keyframes)

        if self.text_encoder_tp_size == 1 and not keyframes:
            local_hidden = (
                int(self._text_encoder_hidden_size)
                if self._text_encoder_hidden_size is not None
                and int(self._text_encoder_hidden_size) > 0
                else 0
            )
            prompt_ids: list[int] | None = None
            local_seq_len = 0
            if self.tokenizer is not None and local_hidden > 0:
                try:
                    prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
                    local_seq_len = len(prompt_ids)
                except Exception:
                    prompt_ids = None
                    local_seq_len = 0
            use_fast = False
            agreed_hidden = 0
            agreed_seq = 0
            if dist.is_initialized():
                gloo_pg = getattr(self, "_error_coord_gloo_group", None)
                if gloo_pg is not None:
                    agree = torch.tensor(
                        [local_hidden, -local_hidden, local_seq_len, -local_seq_len],
                        dtype=torch.int64,
                    )
                    dist.all_reduce(agree, op=dist.ReduceOp.MIN, group=gloo_pg)
                else:
                    agree_dev = (
                        self.device
                        if dist.get_backend() == "nccl" and self.device.type == "cuda"
                        else torch.device("cpu")
                    )
                    agree = torch.tensor(
                        [local_hidden, -local_hidden, local_seq_len, -local_seq_len],
                        dtype=torch.int64,
                        device=agree_dev,
                    )
                    dist.all_reduce(agree, op=dist.ReduceOp.MIN)
                min_hidden, max_hidden = int(agree[0].item()), -int(agree[1].item())
                min_seq, max_seq = int(agree[2].item()), -int(agree[3].item())
                if (
                    min_hidden > 0
                    and min_hidden == max_hidden
                    and min_seq > 0
                    and min_seq == max_seq
                ):
                    use_fast = True
                    agreed_hidden = min_hidden
                    agreed_seq = min_seq
            elif local_hidden > 0 and local_seq_len > 0:
                use_fast = True
                agreed_hidden = local_hidden
                agreed_seq = local_seq_len

            if use_fast:
                text_token_tags = torch.full((agreed_seq,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
                prompt_embeds: torch.Tensor | None = None
                with self._coordinate_text_encoder_errors():
                    if self._loads_text_encoder_on_this_rank:
                        assert prompt_ids is not None
                        prompt_embeds = self._encode_text_tokens(prompt_ids, {})
                        if tuple(prompt_embeds.shape) != (1, agreed_seq, agreed_hidden):
                            raise RuntimeError(
                                f"MiniMax-H3 text encoder returned shape {tuple(prompt_embeds.shape)}, "
                                f"expected (1, {agreed_seq}, {agreed_hidden})."
                            )
                if self.rank == 0:
                    assert prompt_embeds is not None
                    prompt_embeds = prompt_embeds.to(
                        device=self.device, dtype=self.dtype
                    ).contiguous()
                else:
                    prompt_embeds = torch.empty(
                        (1, agreed_seq, agreed_hidden),
                        dtype=self.dtype,
                        device=self.device,
                    )
                if dist.is_initialized():
                    dist.broadcast(prompt_embeds, src=0)
                return prompt_embeds, text_token_tags

        prompt_embeds = None
        text_token_tags = None
        with self._coordinate_text_encoder_errors():
            if self._loads_text_encoder_on_this_rank:
                prompt_embeds, text_token_tags = self._encode_prompt_local(prompt, keyframes)

        if self.text_encoder_tp_size == self.world_size:
            assert prompt_embeds is not None and text_token_tags is not None
            prompt_embeds = prompt_embeds.to(device=self.device, dtype=self.dtype).contiguous()
            if dist.is_initialized():
                dist.broadcast(prompt_embeds, src=0)
            return prompt_embeds, text_token_tags.cpu()

        prompt_embeds = self._broadcast_tensor_from_rank0(prompt_embeds, dtype=self.dtype)
        text_token_tags = self._broadcast_tensor_from_rank0(text_token_tags, dtype=torch.long)
        return prompt_embeds, text_token_tags.cpu()

    @contextmanager
    def _coordinate_text_encoder_errors(self) -> Iterator[None]:
        if self.world_size == 1 or not dist.is_initialized():
            yield
            return

        gloo_pg = getattr(self, "_error_coord_gloo_group", None)
        if gloo_pg is not None:
            failed_rank = torch.zeros(1, dtype=torch.int32)
        else:
            failed_rank = torch.zeros(1, dtype=torch.int32, device=self.device)
        local_error: Exception | None = None
        try:
            yield
        except Exception as error:
            local_error = error
            failed_rank.fill_(self.rank + 1)

        if gloo_pg is not None:
            dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX, group=gloo_pg)
        else:
            dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX)
        failed_rank_id = int(failed_rank.item()) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 text encoding failed on rank {failed_rank_id}"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error

    @contextmanager
    def _coordinate_startup_errors(self, phase: str) -> Iterator[None]:
        """Synchronize one-time startup/warmup work on the default process group while propagating rank errors."""
        if self.world_size == 1 or not dist.is_initialized():
            yield
            return

        coord_dev = (
            self.device
            if dist.get_backend() == "nccl" and self.device.type == "cuda"
            else torch.device("cpu")
        )
        failed_rank = torch.zeros(1, dtype=torch.int32, device=coord_dev)
        local_error: Exception | None = None
        try:
            yield
        except Exception as error:
            local_error = error
            failed_rank.fill_(self.rank + 1)

        dist.all_reduce(failed_rank, op=dist.ReduceOp.MAX)
        failed_rank_id = int(failed_rank.item()) - 1
        if failed_rank_id >= 0:
            message = f"MiniMax-H3 startup phase '{phase}' failed on rank {failed_rank_id}"
            if local_error is not None:
                message += f": {local_error}"
            raise RuntimeError(message) from local_error

    def _encode_text_tokens(
        self, token_ids: list[int], vision_inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if self._uses_tensor_parallel_text_encoder:
            if vision_inputs:
                raise NotImplementedError(
                    "MiniMax-H3 tensor-parallel text encoder currently supports "
                    "text-only prompts; set text_encoder_tp_size=1 for requests "
                    "with Qwen3-VL vision inputs."
                )
            input_ids = self._stage_token_ids_pinned(token_ids)
            with self.offloader.context_if_requested("text_encoder"):
                out = self.text_encoder.encode(input_ids).to(device=self.device, dtype=self.dtype)
            self._record_token_ids_transfer()
            return out
        if getattr(self, "_text_encoder_is_fused", False):
            if vision_inputs:
                return super()._encode_text_tokens(token_ids, vision_inputs)
            input_ids = self._stage_token_ids_pinned(token_ids)
            with self.offloader.context_if_requested("text_encoder"):
                out = self.text_encoder.encode(input_ids).to(device=self.device, dtype=self.dtype)
            self._record_token_ids_transfer()
            return out
        return super()._encode_text_tokens(token_ids, vision_inputs)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        if self.transformer is not None and self.device.type == "cuda":
            calibrate_and_apply_hetero_fmha(self.transformer)
            prewarm_hetero_token_balance(self.transformer)

    def torch_compile(self) -> None:
        compile_options = _graph_off_compile_options()
        if self.transformer is not None and self.device.type == "cuda":
            calibrate_and_apply_hetero_fmha(self.transformer)
            prewarm_hetero_token_balance(self.transformer)

        self._remove_nccl_window_tensor_scope_hooks()
        tc_config = self.pipeline_config.torch_compile
        compile_mode = "default"
        for name, model in self.transformer_quant_models():
            if model is None:
                logger.warning(f"torch.compile: component '{name}' not found, skipping")
                continue
            blocks_attr = self._find_transformer_blocks(model)
            if blocks_attr:
                for block_name in blocks_attr:
                    blocks = getattr(model, block_name)
                    logger.info(
                        f"torch.compile: {name}.{block_name} "
                        f"({len(blocks)} blocks, mode={compile_mode})"
                    )
                    compiled_blocks = [
                        torch.compile(
                            block,
                            options=compile_options,
                            dynamic=True,
                            fullgraph=tc_config.enable_fullgraph,
                        )
                        for block in blocks
                    ]
                    setattr(model, block_name, nn.ModuleList(compiled_blocks))
            else:
                logger.info(f"torch.compile: {name} (whole module, mode={compile_mode})")
                compiled = torch.compile(
                    model,
                    options=compile_options,
                    dynamic=True,
                    fullgraph=tc_config.enable_fullgraph,
                )
                self.set_submodule(name, compiled)
        self._publish_denoise_step(None)
        self._install_nccl_window_tensor_scope_hooks()

        if self.vae is not None:
            blocks = self.vae.decoder.transformer_blocks
            logger.info(
                f"torch.compile: vae.decoder.transformer_blocks ({len(blocks)} blocks, mode=default)"
            )
            self.vae.decoder.transformer_blocks = torch.nn.ModuleList(
                torch.compile(
                    block,
                    options=compile_options,
                    dynamic=True,
                    fullgraph=tc_config.enable_fullgraph,
                )
                for block in blocks
            )

        if self.audio_vae is not None:
            set_audio_vae_graph_off_compile_enabled(self.audio_vae, bool(tc_config.enable))

    def _run_warmup(self, height: int, width: int, num_frames: int, steps: int) -> None:
        if self.workflow != "ref2va":
            with self._coordinate_startup_errors("text_encoder_compile_warmup"):
                if (
                    self._loads_text_encoder_on_this_rank
                    and getattr(self, "_text_encoder_is_fused", False)
                    and self.text_encoder is not None
                    and hasattr(self.text_encoder, "warm_compiled_tp1")
                ):
                    with self.offloader.context_if_requested("text_encoder"):
                        self.text_encoder.warm_compiled_tp1(warm_lengths=_SM100_U4_TE_WARM_LENGTHS)
            super()._run_warmup(height, width, num_frames, steps)
            if self.device.type == "cuda":
                num_heads = 14
                head_dim = 128
                if self.transformer is not None:
                    cfg = getattr(self.transformer, "config", None)
                    refiner = getattr(self.transformer, "token_refiner", None)
                    sharder = getattr(refiner, "sharder", None) or getattr(
                        self.transformer, "sharder", None
                    )
                    if cfg is not None:
                        shard_sz = max(1, int(getattr(sharder, "size", 1)))
                        num_heads = max(1, int(getattr(cfg, "num_attention_heads", 56)) // shard_sz)
                        head_dim = int(getattr(cfg, "attention_head_dim", 128))
                warm_small_dense_sdpa(
                    self.device, self.dtype, num_heads=num_heads, head_dim=head_dim
                )
                if self.transformer is not None and hasattr(
                    self.transformer, "warm_pre_denoise_gemms"
                ):
                    with self.offloader.context_if_requested("transformer"):
                        self.transformer.warm_pre_denoise_gemms(
                            proj_ms=_SM100_U4_PROJ_MS,
                            audio_ms=_SM100_U4_AUDIO_MS,
                            dit_local_ms=_SM100_U4_DIT_LOCAL_MS,
                        )
