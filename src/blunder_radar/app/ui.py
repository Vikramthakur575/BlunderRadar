"""Visual layer for the dashboard: stylesheet and small HTML components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

INK = "#1c211e"
MUTED = "#6b665a"
PAPER = "#f6f3ec"
CARD = "#fffdf8"
LINE = "#ddd6c6"
ACCENT = "#2f5d50"
UP = "#b3472b"      # factor raises risk
DOWN = "#3f7a5f"    # factor lowers risk

BAND_COLORS = {
    "low": "#5b8a72",
    "moderate": "#c9a227",
    "high": "#d9732b",
    "very high": "#b3261e",
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ background: {PAPER}; color: {INK}; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}

.br-mast {{ border-bottom: 1px solid {LINE}; padding-bottom: 14px; margin-bottom: 6px; }}
.br-word {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 34px; font-weight: 600;
           letter-spacing: -0.5px; color: {INK}; line-height: 1.1; }}
.br-word span {{ color: {ACCENT}; }}
.br-sub {{ color: {MUTED}; font-size: 14px; margin-top: 4px; }}

h1, h2, h3 {{ font-family: 'Source Serif 4', Georgia, serif !important; letter-spacing: -0.2px; color: {INK}; }}
h3 {{ font-size: 21px !important; font-weight: 600 !important; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 26px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding: 10px 2px; background: transparent; color: {MUTED};
                               font-weight: 500; font-size: 15px; }}
.stTabs [aria-selected="true"] {{ color: {INK}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {ACCENT}; height: 2px; }}

.stButton > button {{ border-radius: 6px; border: 1px solid {INK}; background: {INK}; color: {PAPER};
                     font-weight: 500; padding: 0.45rem 1.1rem; }}
.stButton > button:hover {{ background: {ACCENT}; border-color: {ACCENT}; color: #fff; }}
.stTextArea textarea, .stTextInput input, .stNumberInput input {{
    background: {CARD}; border: 1px solid {LINE}; border-radius: 6px; }}
div[data-testid="stExpander"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 8px; }}

.br-tiles {{ margin: 14px 0 10px 0; }}
.br-tile {{ display: inline-block; vertical-align: top; box-sizing: border-box; width: 24%;
           min-width: 150px; margin: 0 1% 10px 0; padding: 12px 14px; background: {CARD};
           border: 1px solid {LINE}; border-radius: 8px; }}
.br-tile .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.8px; color: {MUTED}; }}
.br-tile .v {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 26px; font-weight: 600;
              margin-top: 2px; color: {INK}; }}
.br-tile .n {{ font-size: 12px; color: {MUTED}; margin-top: 1px; }}

.br-card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; padding: 20px 22px; }}
.br-who {{ font-size: 13px; color: {MUTED}; margin-bottom: 2px; }}
.br-move {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 22px; font-weight: 600; }}
.br-pct {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 58px; font-weight: 600;
          line-height: 1; margin-top: 10px; }}
.br-band {{ display: inline-block; margin-left: 10px; font-family: 'Inter', sans-serif; font-size: 12px;
           font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; padding: 3px 9px;
           border-radius: 4px; color: #fff; vertical-align: middle; }}
.br-rel {{ color: {MUTED}; font-size: 13px; margin-top: 4px; }}

.br-meter {{ position: relative; height: 8px; margin: 18px 0 6px 0; border-radius: 4px; overflow: hidden;
            background: {LINE}; }}
.br-seg {{ position: absolute; top: 0; height: 8px; }}
.br-pin {{ position: relative; height: 0; }}
.br-pin i {{ position: absolute; top: -17px; width: 2px; height: 14px; background: {INK}; }}
.br-ticks {{ font-size: 11px; color: {MUTED}; margin-top: 8px; }}
.br-ticks span {{ display: inline-block; width: 24.5%; }}

.br-sec {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.9px; color: {MUTED};
          margin: 20px 0 6px 0; border-top: 1px solid {LINE}; padding-top: 14px; }}
.br-fac {{ padding: 6px 0; font-size: 14px; border-bottom: 1px dotted {LINE}; }}
.br-fac:last-child {{ border-bottom: none; }}
.br-fac .t {{ display: inline-block; width: 66%; vertical-align: middle; }}
.br-fac .b {{ display: inline-block; width: 30%; vertical-align: middle; text-align: right; }}
.br-fac .bar {{ display: inline-block; height: 6px; border-radius: 3px; vertical-align: middle; }}
.br-fac .a {{ font-size: 11px; margin-left: 6px; font-weight: 600; }}
.br-note {{ font-size: 13px; color: {MUTED}; margin-top: 14px; line-height: 1.5; }}
.br-verdict {{ margin-top: 14px; padding: 9px 12px; border-radius: 6px; font-size: 13px;
              background: {PAPER}; border: 1px solid {LINE}; }}

.br-foot {{ color: {MUTED}; font-size: 12px; margin-top: 36px; border-top: 1px solid {LINE};
           padding-top: 12px; }}
.br-cap {{ color: {MUTED}; font-size: 12px; text-align: center; margin-top: 4px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def masthead() -> str:
    return (
        '<div class="br-mast"><div class="br-word">Blunder<span>Radar</span></div>'
        '<div class="br-sub">How likely is the player to move to blunder, and what makes it likely.</div></div>'
    )


def stat_tiles(items: list[tuple[str, str, str]]) -> str:
    tiles = "".join(
        f'<div class="br-tile"><div class="k">{html.escape(k)}</div>'
        f'<div class="v">{html.escape(v)}</div><div class="n">{html.escape(n)}</div></div>'
        for k, v, n in items
    )
    return f'<div class="br-tiles">{tiles}</div>'


def meter_position(prob: float, base: float) -> float:
    """Map a probability to 0..100 on a four-band scale (0.5x, 2x, 4x the average rate)."""
    base = max(base, 1e-6)
    edges = [0.0, 0.5 * base, 2.0 * base, 4.0 * base, 8.0 * base]
    for i in range(4):
        if prob < edges[i + 1] or i == 3:
            span = edges[i + 1] - edges[i]
            frac = min(1.0, max(0.0, (prob - edges[i]) / span))
            return 25.0 * (i + frac)
    return 100.0


def _meter(prob: float, base: float) -> str:
    segs = ""
    for i, band in enumerate(("low", "moderate", "high", "very high")):
        segs += (
            f'<div class="br-seg" style="left:{25 * i}%;width:25%;'
            f'background:{BAND_COLORS[band]};opacity:0.85"></div>'
        )
    pos = meter_position(prob, base)
    return (
        f'<div class="br-meter">{segs}</div>'
        f'<div class="br-pin"><i style="left:calc({pos:.1f}% - 1px)"></i></div>'
        '<div class="br-ticks"><span>Low</span><span>Moderate</span><span>High</span>'
        "<span>Very high</span></div>"
    )


def _factors(factors: list[dict[str, Any]]) -> str:
    if not factors:
        return ""
    peak = max(abs(f["contribution"]) for f in factors) or 1.0
    rows = ""
    for f in factors:
        raises = f["direction"] == "raises risk"
        text = f["text"].split(": ", 1)[-1]
        text = text[:1].upper() + text[1:]
        width = max(6, int(100 * abs(f["contribution"]) / peak * 0.9))
        color = UP if raises else DOWN
        arrow = "adds risk" if raises else "reduces risk"
        rows += (
            f'<div class="br-fac"><span class="t">{html.escape(text)}</span>'
            f'<span class="b"><span class="bar" style="width:{width}px;background:{color}"></span>'
            f'<span class="a" style="color:{color}">{arrow}</span></span></div>'
        )
    return rows


def risk_card(
    prob: float,
    band: str,
    base_rate: float,
    factors: list[dict[str, Any]],
    heading: str,
    subheading: str = "",
    verdict: str | None = None,
) -> str:
    color = BAND_COLORS.get(band, INK)
    rel = prob / base_rate if base_rate else 0.0
    sub = f'<div class="br-who">{html.escape(subheading)}</div>' if subheading else ""
    verdict_html = f'<div class="br-verdict">{html.escape(verdict)}</div>' if verdict else ""
    return (
        '<div class="br-card">'
        f"{sub}<div class=\"br-move\">{html.escape(heading)}</div>"
        f'<div class="br-pct" style="color:{color}">{prob * 100:.1f}%'
        f'<span class="br-band" style="background:{color}">{html.escape(band)}</span></div>'
        f'<div class="br-rel">{rel:.1f}x the average chance of a blunder per move '
        f"({base_rate * 100:.1f}%)</div>"
        f"{_meter(prob, base_rate)}"
        '<div class="br-sec">What is driving this</div>'
        f"{_factors(factors)}"
        f"{verdict_html}"
        "</div>"
    )


def footer() -> str:
    return (
        '<div class="br-foot">Trained on rated Lichess games with engine analysis '
        "(database.lichess.org, CC0). A blunder is an engine-evaluation drop of 200 centipawns or "
        "more. The probability is a risk estimate, not a prediction of any single move.</div>"
    )
