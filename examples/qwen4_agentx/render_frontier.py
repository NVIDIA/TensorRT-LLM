# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the two views of the eight recorded hours from results/points.csv (stdlib only)."""

import csv
import math
from pathlib import Path

_DEPLOYMENTS = {
    "tp4-host64": ("ll", "TP4 / 64 GiB"),
    "tp1-host160": ("old", "TP1 / 160 GiB"),
    "tp1-host320-capped": ("new", "TP1 / 320 GiB, capped"),
}
_STYLE = """svg{color:#172b3a;background:#fff;font-family:Arial,sans-serif}
.bg,.panel{fill:#fff}.panel{stroke:#bdcbd5}.grid{stroke:#d8e1e9;stroke-width:1}
.axis{stroke:#42596c;fill:none}.frontier{stroke:#42596c;stroke-width:1.8;stroke-dasharray:4 4;fill:none}
text{fill:currentColor;font-size:13px}.label,.heading,.title{font-weight:bold}.heading{font-size:16px}.title{font-size:22px}
.ll{fill:#257de0}.old{fill:#f47230}.new{fill:#00b894}.ring{fill:none;stroke:currentColor;stroke-width:1.4}
.mark{stroke:#172b3a;stroke-width:.8}.label{paint-order:stroke;stroke:#fff;stroke-width:3;stroke-linejoin:round}
@media(prefers-color-scheme:dark){svg{color:#edf3f8;background:#17232d}.bg,.panel{fill:#17232d}
.panel,.grid{stroke:#405363}.axis,.frontier{stroke:#b8cbd9}.mark{stroke:#111a20}.label{stroke:#17232d}
.ll{fill:#338ced}.old{fill:#e76624}.new{fill:#00a888}}"""


def _mark(cls: str, x: float, y: float) -> str:
    attrs = f'class="{cls} mark"'
    if cls == "ll":
        return f'<circle {attrs} cx="{x:.2f}" cy="{y:.2f}" r="5"/>'
    if cls == "old":
        return f'<rect {attrs} x="{x - 4.5:.2f}" y="{y - 4.5:.2f}" width="9" height="9"/>'
    return f'<path {attrs} d="M{x:.2f} {y - 6:.2f}l6 6 -6 6 -6 -6Z"/>'


def _panel(rows: list[dict[str, str]], *, zoom: bool) -> str:
    left, right, top, bottom = (588, 998, 133, 330) if zoom else (77, 485, 133, 330)
    xmin, xmax, ymin, ymax = (30, 55, 470, 650) if zoom else (25, 1024, 0, 650)

    def xx(value: float) -> float:
        fraction = (
            (value - xmin) / (xmax - xmin)
            if zoom
            else math.log(value / xmin) / math.log(xmax / xmin)
        )
        return left + fraction * (right - left)

    def yy(value: float) -> float:
        return bottom - (value - ymin) * (bottom - top) / (ymax - ymin)

    title = "High-concurrency points" if zoom else "All measured hours"
    parts = [
        f'<rect class="panel" x="{left - 57}" y="77" width="488" height="319" rx="6"/>',
        f'<text class="heading" x="{left - 43}" y="102">{title}</text>',
        f'<text x="{left - 43}" y="122">Total throughput (thousand tok/s/GPU)</text>',
    ]
    for tick in (500, 550, 600, 650) if zoom else (0, 200, 400, 600):
        y = yy(tick)
        parts += [
            f'<path class="grid" d="M{left} {y:.2f}H{right}"/>',
            f'<text x="{left - 7}" y="{y + 4:.2f}" text-anchor="end">{tick}</text>',
        ]
    for tick in (30, 35, 40, 45, 50, 55) if zoom else (25, 50, 100, 200, 400, 800):
        x = xx(tick)
        parts += [
            f'<path class="grid" d="M{x:.2f} {top}V{bottom}"/>',
            f'<text x="{x:.2f}" y="{bottom + 21}" text-anchor="middle">{tick}</text>',
        ]
    scale = "linear" if zoom else "log"
    parts += [
        f'<path class="axis" d="M{left} {top}V{bottom}H{right}"/>',
        f'<text x="{(left + right) / 2}" y="378" text-anchor="middle">'
        f"Per-user speed (tok/s/user, {scale} scale)</text>",
    ]
    values = [(r, float(r["x_tok_s_user"]), float(r["y_total_tok_s_gpu"]) / 1000) for r in rows]
    visible = [(r, x, y) for r, x, y in values if xmin <= x <= xmax and ymin <= y <= ymax]
    coords = sorted((xx(x), yy(y)) for r, x, y in visible if r["on_final_frontier"] == "true")
    line = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
    parts.append(f'<polyline class="frontier" points="{line}"/>')
    offsets = {
        2: (9, 16),
        3: (-20, -7),
        4: (8, -8),
        5: (-11, -11),
        6: (8, 15),
        7: (-21, -5),
        8: (9, -8),
    }
    for r, x, y in visible:
        cx, cy, ordinal = xx(x), yy(y), int(r["point"])
        cls, desc = _DEPLOYMENTS[r["deployment"]]
        parts.append(
            f"<g><title>Point {ordinal}: {desc}, c{int(r['client_concurrency'])}, "
            f"{x:.2f} tok/s/user, {1000 * y:,.0f} total tok/s/GPU</title>"
        )
        if r["on_final_frontier"] == "true":
            parts.append(f'<circle class="ring" cx="{cx:.2f}" cy="{cy:.2f}" r="8.4"/>')
        parts.append(_mark(cls, cx, cy))
        if zoom or ordinal in (1, 8):
            dx, dy = offsets[ordinal] if zoom else ((-22, -10) if ordinal == 1 else (13, 3))
            parts.append(
                f'<text class="label" x="{cx + dx:.2f}" y="{cy + dy:.2f}">#{ordinal}</text>'
            )
        parts.append("</g>")
    return "\n".join(parts)


def render(root: Path) -> str:
    with (root / "points.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    legend = []
    for (cls, name), x in zip(_DEPLOYMENTS.values(), (27, 171, 340)):
        legend.extend((_mark(cls, x, 59), f'<text x="{x + 13}" y="64">{name}</text>'))
    stages = "   /   ".join(
        f"After #{r['point']}: {r['frontier_after'].replace(' ', ', ')}"
        for r in rows
        if int(r["point"]) in (2, 6, 7, 8)
    )
    return "\n".join(
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 452" role="img" aria-labelledby="title desc">',
            "<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION "
            "& AFFILIATES. All rights reserved. -->",
            "<!-- SPDX-License-Identifier: Apache-2.0 -->",
            '<title id="title">Qwen4 FP8 AgentX on GB300: eight measured hours</title>',
            '<desc id="desc">Both axes are maximized. Points 1, 2, 4 and 8 are non-dominated. '
            "There are no measurements between points.</desc>",
            "<style>" + _STYLE + "</style>",
            '<rect class="bg" width="1040" height="452"/>',
            '<text class="title" x="20" y="31">Qwen4 FP8 on GB300: eight AgentX hours</text>',
            *legend,
            '<text x="584" y="64">Ring: final frontier. Dashed segments do not imply interpolation.</text>',
            _panel(rows, zoom=False),
            _panel(rows, zoom=True),
            '<text class="heading" x="20" y="422">Frontier by measurement order</text>',
            '<text x="20" y="443">' + stages + "</text>",
            "</svg>\n",
        )
    )


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent / "results"
    (directory / "frontier.svg").write_text(render(directory), encoding="utf-8")
