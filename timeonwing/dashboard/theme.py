"""Display styling for the dashboard.

The reference is an engine condition monitoring page: a light instrument face,
dense monospace numerics, hairline rules, and exactly one alarm colour that
means one thing. The default dark-with-neon dashboard look is avoided
deliberately -- on a dark ground with six saturated series colours, a red status
line stops reading as a status line.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

from ..style import PALETTE, SERIES

MONO = "ui-monospace, 'DejaVu Sans Mono', 'SF Mono', Menlo, Consolas, monospace"

TEMPLATE_NAME = "timeonwing"


def register_template() -> None:
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor=PALETTE["paper"],
        plot_bgcolor=PALETTE["panel"],
        font=dict(family=MONO, size=11, color=PALETTE["ink"]),
        title=dict(font=dict(size=13, color=PALETTE["ink"]), x=0, xanchor="left"),
        xaxis=dict(
            gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"],
            linecolor=PALETTE["grid"], ticks="outside", tickcolor=PALETTE["grid"],
            title=dict(font=dict(size=10, color=PALETTE["muted"])),
        ),
        yaxis=dict(
            gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"],
            linecolor=PALETTE["grid"], ticks="outside", tickcolor=PALETTE["grid"],
            title=dict(font=dict(size=10, color=PALETTE["muted"])),
        ),
        colorway=list(SERIES),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        margin=dict(l=56, r=18, t=44, b=44),
        hoverlabel=dict(font=dict(family=MONO, size=11), bgcolor=PALETTE["panel"]),
    )
    pio.templates[TEMPLATE_NAME] = template
    pio.templates.default = TEMPLATE_NAME


CSS = f"""
<style>
  html, body, [class*="css"] {{ font-family: {MONO}; }}
  .block-container {{ padding-top: 1.6rem; max-width: 1500px; }}
  h1, h2, h3 {{ letter-spacing: .04em; text-transform: uppercase; font-weight: 700; }}
  h1 {{ font-size: 1.28rem; border-bottom: 2px solid {PALETTE['ink']}; padding-bottom: .35rem; }}
  h2 {{ font-size: .92rem; color: {PALETTE['muted']}; margin-top: 1.2rem; }}
  h3 {{ font-size: .8rem; color: {PALETTE['muted']}; }}
  [data-testid="stMetricValue"] {{ font-family: {MONO}; font-size: 1.35rem; }}
  [data-testid="stMetricLabel"] {{ text-transform: uppercase; letter-spacing: .06em;
      font-size: .68rem; color: {PALETTE['muted']}; }}
  [data-testid="stMetric"] {{ background: {PALETTE['panel']}; border: 1px solid {PALETTE['grid']};
      padding: .55rem .75rem; }}
  section[data-testid="stSidebar"] {{ background: {PALETTE['panel']};
      border-right: 1px solid {PALETTE['grid']}; }}
  .stDataFrame {{ font-size: .78rem; }}
  .tow-strip {{ display:flex; gap:0; border:1px solid {PALETTE['grid']};
      background:{PALETTE['panel']}; margin-bottom:.8rem; }}
  .tow-strip div {{ padding:.45rem .9rem; border-right:1px solid {PALETTE['grid']};
      font-size:.72rem; letter-spacing:.05em; }}
  .tow-strip div span {{ color:{PALETTE['muted']}; text-transform:uppercase; }}
  .tow-strip div b {{ font-weight:700; }}
  .tow-alarm {{ color:{PALETTE['alarm']}; }}
  .tow-ok {{ color:{PALETTE['ok']}; }}
</style>
"""


def status_strip(items: list[tuple[str, str, str]]) -> str:
    """A row of label/value chips, in the vocabulary of an exceedance strip."""
    cells = "".join(
        f"<div><span>{label}</span><br><b class='{css}'>{value}</b></div>"
        for label, value, css in items
    )
    return f"<div class='tow-strip'>{cells}</div>"
