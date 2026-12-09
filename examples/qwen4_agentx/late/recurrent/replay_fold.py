# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone call adapter, not an implementation of the recurrent kernel or a model dispatch hook."""


def verify_step(
    ops,
    projected,
    conv_weight,
    conv_pool,
    window,
    window_rows,
    norm_weight,
    replay_args,
    *,
    fold=False,
):
    """One TP4 rank, a single four-row verify. Caller owns independent state for each arm.

    ops provides conv_fold_supported, conv, cached_replay_update and norm from a compatible public build.
    replay_args carries state_indices, recurrent/history state, accepted count, replay slots and gate parameters.
    This does not perform the accept/rollback or promotion that follows the layer.
    """
    if tuple(projected.shape) != (4, 3088) or norm_weight.numel() != 128:
        raise ValueError("not the four-row verify projection")
    if (
        replay_args.get("launch_with_pdl") is not True
        or replay_args.get("use_all_layer_commit") is not False
    ):
        raise ValueError("unexpected replay contract")
    qkv, z, decay, beta = projected.split((2048, 1024, 8, 8), dim=1)
    z = z.reshape(4, 8, 128)
    kwargs = dict(replay_args)
    if fold:
        if not ops.conv_fold_supported(qkv, conv_weight, conv_pool, window):
            raise ValueError("unsupported convolution storage")
        kwargs["conv_fold"] = dict(
            x=qkv, weight=conv_weight, pool=conv_pool, window=window, window_rows=window_rows
        )
        kwargs["gated_norm"] = dict(z=z, weight=norm_weight, eps=1e-6)
    else:
        qkv = ops.conv(
            qkv,
            1,
            conv_pool,
            conv_weight,
            kwargs["state_indices"],
            window,
            window_rows,
            -1,
            True,
            True,
        )
        kwargs["packed_qkv"] = qkv
    q, k, v = qkv.split((512, 512, 1024), dim=1)
    out = ops.cached_replay_update(
        q=q.reshape(1, 4, 4, 128),
        k=k.reshape(1, 4, 4, 128),
        v=v.reshape(1, 4, 8, 128),
        g=decay.reshape(1, 4, 8),
        beta=beta.reshape(1, 4, 8),
        **kwargs,
    )
    if not fold:
        out = ops.norm(
            out.reshape(-1, 128),
            z,
            weight=norm_weight,
            eps=1e-6,
            fp8_scale=None,
            gate_activation="sigmoid",
            direct_launch=True,
        )
    return out.reshape(4, 1024)
