"""Shared plot style for the course notebooks."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

TRUTH, FUSED, WHEEL, GPS, BAD = "#1f2937", "#2563eb", "#d97706", "#94a3b8", "#dc2626"


def style():
    plt.rcParams.update(
        {
            "figure.figsize": (9, 4),
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "font.size": 10.5,
        }
    )


def shade(ax, start, end, text):
    """Mark a stretch of time, for example a GPS outage."""
    ax.axvspan(start, end, color="#fde68a", alpha=0.45, lw=0)
    ax.text(0.5 * (start + end), 0.97, text, transform=ax.get_xaxis_transform(), ha="center", va="top")


def doubt_ellipse(ax, mean, cov, sigmas=2.0, **kwargs):
    """Draw the region a 2D belief considers plausible."""
    size, axes = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(axes[1, 1], axes[0, 1]))
    width, height = 2 * sigmas * np.sqrt(size[::-1])
    patch = Ellipse(mean, width, height, angle=angle, fill=False, **kwargs)
    ax.add_patch(patch)
    return patch
