"""Shared visual language: an engine condition monitoring display, not a notebook.

The palette is deliberately restrained and light. One alarm colour exists and is
reserved for a single meaning -- a crossed removal threshold -- so that status
colouring stays readable. Numerics are monospaced because they are read as
columns of figures, not as prose.
"""

from __future__ import annotations

PALETTE: dict[str, str] = {
    "paper": "#F3F2EE",      # display background
    "panel": "#FFFFFF",      # instrument face
    "ink": "#1B1F23",        # primary text
    "muted": "#6E7276",      # secondary text, annotations
    "grid": "#D8D5CD",       # rules and gridlines
    "trace": "#23566B",      # primary data trace
    "trace_alt": "#7A6A52",  # secondary trace / comparison series
    "band": "#B7C7CE",       # prediction interval fill
    "ok": "#37624A",         # serviceable
    "caution": "#B07D2B",    # advisory / approaching limit
    "alarm": "#B3261E",      # THE alarm colour -- crossed threshold only
}

# Ordered series colours for multi-line plots (never uses the alarm colour).
SERIES: tuple[str, ...] = (
    "#23566B", "#7A6A52", "#37624A", "#4E6E8E", "#8C6B7A", "#5F6B4E", "#2F4858",
)

MONO_STACK = ("DejaVu Sans Mono", "Menlo", "Consolas", "monospace")


def matplotlib_style() -> dict:
    """rcParams for every figure this project writes."""
    return {
        "figure.facecolor": PALETTE["paper"],
        "axes.facecolor": PALETTE["panel"],
        "axes.edgecolor": PALETTE["grid"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "text.color": PALETTE["ink"],
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "font.family": "monospace",
        "font.monospace": list(MONO_STACK),
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.2,
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
    }


def use_style() -> None:
    import matplotlib

    matplotlib.rcParams.update(matplotlib_style())
