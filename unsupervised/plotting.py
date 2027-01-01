"""Small PNG diagnostic plot using Pillow, with no interactive GUI required."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def save_stream_plot(X: np.ndarray, drift_at: int, path: Path) -> None:
    """Save both feature traces and their mean to a PNG file."""
    width, height = 1200, 700
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    left, right, top, bottom = 75, 30, 60, 55
    panel_height = (height - top - bottom - 50) // 2
    colors = ["#2878B5", "#D9534F"]
    n = len(X)
    stride = max(1, n // 1800)

    for panel, column in enumerate((0, 1)):
        y0 = top + panel * (panel_height + 50)
        y1 = y0 + panel_height
        values = X[:, column]
        low, high = float(values.min()), float(values.max())
        padding = max((high - low) * 0.08, 0.1)
        low, high = low - padding, high + padding

        def point(index: int, value: float) -> tuple[float, float]:
            x = left + index / max(n - 1, 1) * (width - left - right)
            y = y1 - (value - low) / (high - low) * panel_height
            return x, y

        draw.line((left, y0, left, y1, width - right, y1), fill="#555555", width=1)
        points = [point(i, float(values[i])) for i in range(0, n, stride)]
        if n and (n - 1) % stride:
            points.append(point(n - 1, float(values[-1])))
        if len(points) > 1:
            draw.line(points, fill=colors[column], width=2)
        if 0 <= drift_at < n:
            x_drift = point(drift_at, float(values[drift_at]))[0]
            draw.line((x_drift, y0, x_drift, y1), fill="#222222", width=2)
            draw.text((x_drift + 4, y0 + 4), "drift_at", fill="#222222", font=font)
        draw.text((left, y0 - 22), f"Feature {column + 1}", fill="#222222", font=font)
        draw.text((left, y1 + 8), "Sample index", fill="#444444", font=font)

    draw.text((left, 18), "Unsupervised Gaussian stream (observations only)", fill="#111111", font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
