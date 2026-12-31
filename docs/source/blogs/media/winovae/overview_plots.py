# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render decoder structure and measured WinoVAE workload profiles."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent
INK, GREY, GREEN, BLUE = "#203044", "#697586", "#507C0C", "#2563A6"


def save(fig: plt.Figure, name: str) -> None:
    rights = "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
    fig.savefig(
        ROOT / f"{name}.png",
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.16,
        facecolor="white",
        metadata={"Copyright": rights},
    )
    plt.close(fig)


def node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    color: str = "#EAF0F6",
    size: float = 13,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04",
            facecolor=color,
            edgecolor="#B3BFCA",
            linewidth=0.8,
        )
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax: plt.Axes, start: tuple, end: tuple) -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": GREY, "lw": 1.5})


def decoder_graph() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 8.8))
    ax.set(xlim=(0, 6.4), ylim=(0, 8.8))
    ax.axis("off")
    rows = [
        ("Input", "Latents", "48 ch · 1 frame\n45 × 80", 0.45),
        (
            "conv_in\n+ mid",
            "conv_in\nResBlock\nAttention\nResBlock",
            "1024 ch · 1 frame\n45 × 80",
            1.12,
        ),
        (
            "up0",
            "3 ResBlocks\nTime conv 3×1×1\nUpsample 2×\nSpatial conv 3×3",
            "1024 ch · 2 frames\n90 × 160",
            1.12,
        ),
        (
            "up1",
            "3 ResBlocks\nTime conv 3×1×1\nUpsample 2×\nSpatial conv 3×3",
            "1024 ch · 4 frames\n180 × 320",
            1.12,
        ),
        ("up2", "3 ResBlocks\nUpsample 2×\nSpatial conv 3×3", "512 ch · 4 frames\n360 × 640", 0.86),
        ("up3", "3 ResBlocks", "256 ch · 4 frames\n360 × 640", 0.45),
        ("Output", "RMSNorm\nSiLU\nconv_out\nUnpatchify", "3 ch · 4 frames\n720 × 1280", 1.12),
    ]
    y = 8.45
    for i, (name, label, dims, height) in enumerate(rows):
        y -= height
        ax.text(0.58, y + height / 2, name, ha="center", va="center", fontsize=12, weight="bold")
        node(ax, 1.3, y, 3.0, height, label, "#E3EFD3" if name in ("up2", "up3") else "#EAF0F6", 13)
        ax.text(4.55, y + height / 2, dims, va="center", fontsize=12, color=INK)
        if i != len(rows) - 1:
            arrow(ax, (2.8, y - 0.04), (2.8, y - 0.26))
        y -= 0.30
    save(fig, "decoder_graph")


def causal_first_frame() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    ax.set(xlim=(0, 6.4), ylim=(0, 5.8))
    ax.axis("off")
    for first, top in [(False, 5.65), (True, 2.80)]:
        ax.text(
            0.1,
            top,
            "First frame: zero history" if first else "With temporal history",
            fontsize=15,
            weight="bold",
            color=INK,
            va="top",
        )
        tile_y = top - 1.65
        line_y = tile_y - 0.60
        for k, x in enumerate([0.15, 1.62, 3.09]):
            zero = first and k < 2
            label = (
                [r"$x_{-2}=0$", r"$x_{-1}=0$", r"$x_0$"][k]
                if first
                else [r"$x_{t-2}$", r"$x_{t-1}$", r"$x_t$"][k]
            )
            ax.text(
                x + 0.45,
                tile_y + 1.08,
                label,
                ha="center",
                fontsize=14,
                color=GREY if zero else INK,
            )
            ax.add_patch(
                Rectangle(
                    (x, tile_y),
                    0.9,
                    0.9,
                    facecolor="#F0F2F4" if zero else "#EAF0F6",
                    edgecolor="#9AA7B3",
                    linewidth=0.8,
                )
            )
            if zero:
                ax.text(
                    x + 0.45,
                    tile_y + 0.45,
                    "0",
                    ha="center",
                    va="center",
                    fontsize=24,
                    color="#9AA7B3",
                )
            else:
                for n in range(1, 5):
                    ax.plot([x + n * 0.18] * 2, [tile_y, tile_y + 0.9], color="white", lw=0.7)
                    ax.plot([x, x + 0.9], [tile_y + n * 0.18] * 2, color="white", lw=0.7)
                ax.add_patch(
                    Rectangle(
                        (x + 0.18, tile_y + 0.18),
                        0.54,
                        0.54,
                        facecolor="#B5DC6A",
                        edgecolor=GREEN,
                        alpha=0.8,
                    )
                )
                ax.annotate(
                    "",
                    xy=(x + 0.45, line_y),
                    xytext=(x + 0.45, tile_y - 0.02),
                    arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.4},
                )
                ax.text(x + 0.56, tile_y - 0.28, rf"$W_{k}\ast$", fontsize=12, color=GREEN)
        start_x = 3.54 if first else 0.6
        ax.plot([start_x, 5.65], [line_y, line_y], color=GREEN, lw=1.4)
        ax.annotate(
            "",
            xy=(5.65, tile_y + 0.1),
            xytext=(5.65, line_y),
            arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.4},
        )
        ax.text(
            4.7,
            line_y,
            "+ b" if first else "Σ + b",
            ha="center",
            va="center",
            fontsize=13,
            color=GREEN,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
        node(ax, 5.2, tile_y + 0.1, 0.9, 0.7, r"$y_0$" if first else r"$y_t$", "#E3EFD3", 17)
    save(fig, "causal_first_frame")


def transform_stages() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.set(xlim=(0, 6.4), ylim=(-0.12, 3.1))
    ax.axis("off")
    for x, label, equation, color in [
        (0.12, "Input tile", r"$v=B^{T}d$", "#DCE9F7"),
        (3.81, "Filter", r"$u=Gg$", "#FBE5D3"),
    ]:
        ax.text(x + 1.22, 2.84, label, ha="center", va="center", fontsize=14)
        node(ax, x, 2.05, 2.44, 0.55, equation, color, 15)
    arrow(ax, (1.34, 2.00), (2.60, 1.54))
    arrow(ax, (5.03, 2.00), (3.80, 1.54))
    node(ax, 2.0, 0.95, 2.4, 0.5, r"$m_i=v_i u_i$", "#E3EFD3", 15)
    arrow(ax, (3.2, 0.90), (3.2, 0.54))
    node(ax, 2.0, 0.02, 2.4, 0.45, r"$y=A^{T}m$", "#EAF0F6", 15)
    save(fig, "transform_stages")


_CATEGORY_COLORS = ("#507C0C", "#2563A6", "#6D8EB1", "#A68C64", "#90644D", "#757779")


def _activity_bars(rows: dict, filename: str) -> None:
    categories = next(iter(rows.values())).keys()
    fig, ax = plt.subplots(figsize=(6.4, 0.65 * len(rows) + 1.6), layout="constrained")
    for row_index, (label, values) in enumerate(rows.items()):
        offset = 0.0
        for category, color in zip(categories, _CATEGORY_COLORS):
            seconds = values[category]
            ax.barh(
                row_index,
                seconds,
                height=0.52,
                left=offset,
                color=color,
                label=category if row_index == 0 else None,
            )
            offset += seconds
        ax.annotate(
            f"{offset:.2f} s",
            (offset, row_index),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set_yticks(range(len(rows)), rows.keys())
    ax.invert_yaxis()
    ax.set_xlabel("GPU activity (seconds)")
    ax.set_xlim(0, 1.16 * max(sum(values.values()) for values in rows.values()))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.54), ncol=2, frameon=False, fontsize=9)
    save(fig, filename)


def _profiles(data: dict) -> None:
    results = data["sim_bimanual"]["results"]
    activity = results["bf16_wan"]["rollout_gpu_activity_s"]
    _activity_bars(
        {
            "BF16 Wan VAE": {
                "Decode and output handoff": activity["decode_and_handoff"],
                "Other GPU activity": activity["remaining_gpu_activity"],
                "Conditioning encode": activity["vae_encode"],
            }
        },
        "motivation",
    )
    baseline = results["bf16_wan"]["decoder_figure_groups_s"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9), layout="constrained")
    for index, ((name, seconds), color) in enumerate(zip(baseline.items(), _CATEGORY_COLORS)):
        ax.barh(index, seconds, color=color, height=0.63)
        ax.annotate(
            f"{seconds:.2f} s",
            (seconds, index),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=10,
        )
    ax.set_yticks(range(len(baseline)), baseline.keys(), fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 4.6)
    ax.set_xlabel("Decoder GPU activity (seconds)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "decoder_breakdown")

    _activity_bars(
        {row["label"]: row["decoder_figure_groups_s"] for row in results.values()},
        "final_profile",
    )


def _incremental_latency(data: dict) -> None:
    names = [
        ("baseline", "Baseline"),
        ("fused_norm_cuda", "RMSNorm + SiLU"),
        ("fused_residual", "Fuse residual"),
        ("gather_v2", "Fold upsample"),
        ("fused_bias", "Defer bias"),
        ("cudnn_auto_convout_split", "cuDNN plan"),
        ("first_frame_conv2d", "First-frame 2D"),
        ("winograd_smem", "Winograd"),
        ("frame_ops", "Frame operations"),
    ]
    results = data["fusion_measurements"]["results"]
    series = {
        (row["op"], row["label"]): row["median_ms"] / 1000
        for row in results
        if row["backend"] == "winovae" and row["shape"] == "t2v_720p_189f"
    }

    fig, ax = plt.subplots(figsize=(7.3, 3.9), layout="constrained")
    steps = range(len(names))
    for op, color in (("decode", BLUE), ("encode", GREEN)):
        values = [series[op, key] for key, _ in names]
        (line,) = ax.plot(steps, values, marker="o", color=color, label=op.capitalize())
        ax.annotate(
            f"{values[0]:.2f}",
            (0, values[0]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=line.get_color(),
        )
        ax.annotate(
            f"{values[-1]:.2f}",
            (len(names) - 1, values[-1]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            color=line.get_color(),
        )
    later_decode = data["latency"]["median_ms"][1] / 1000
    ax.scatter(len(names), later_decode, edgecolors=BLUE, marker="D", facecolors="none", zorder=3)
    ax.set_xticks(
        range(len(names) + 1),
        [label for _, label in names] + ["Later decode"],
        rotation=35,
        ha="right",
    )
    ax.set_ylabel("Median GPU time (seconds)")
    ax.set_ylim(0, 6.65)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    save(fig, "incremental_latency")


def render(data: dict) -> None:
    """Render workflow diagrams and measured profiles from the saved data."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    decoder_graph()
    transform_stages()
    causal_first_frame()
    _profiles(data)
    _incremental_latency(data)


if __name__ == "__main__":
    render(json.loads((ROOT / "data.json").read_text()))
