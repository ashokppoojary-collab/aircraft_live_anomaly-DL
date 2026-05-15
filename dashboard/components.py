"""Reusable Streamlit / Plotly helpers for the dashboard."""
from __future__ import annotations

import platform
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def badge_html(label: str) -> str:
    cls_map = {
        "Stable": "badge-stable",
        "Caution": "badge-caution",
        "Unstable": "badge-unstable",
        "Crash Risk": "badge-crash-risk",
        "Crashed": "badge-crashed",
        "Ground": "badge-stable",
        "Collecting": "badge-caution",
    }
    cls = cls_map.get(label, "badge-stable")
    return f'<span class="status-badge {cls}">{label}</span>'


def cyber_badge_html(level: str) -> str:
    m = {"Low": "badge-cyber-low", "Medium": "badge-cyber-med", "High": "badge-cyber-high"}
    return f'<span class="status-badge {m.get(level, "badge-cyber-low")}">{level}</span>'


def score_color(score: float) -> str:
    if score >= 0.70:
        return "#4af0c4"
    if score >= 0.40:
        return "#f0c84a"
    return "#f04a4a"


def make_gauge(score: float) -> go.Figure:
    color = score_color(score)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score, 3),
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 0.40], "color": "#200808"},
                    {"range": [0.40, 0.70], "color": "#1e1900"},
                    {"range": [0.70, 1.00], "color": "#0a2018"},
                ],
            },
            title={"text": "STABILITY"},
        )
    )
    fig.update_layout(paper_bgcolor="#0c1520", plot_bgcolor="#0c1520", height=220, font_color="#ddeeff")
    return fig


def plot_theme(fig: go.Figure, height: int = 280) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#080c14",
        plot_bgcolor="#0c1220",
        font=dict(color="#ddeeff"),
        height=height,
        margin=dict(t=40, b=30, l=40, r=20),
        xaxis=dict(gridcolor="#1a2540"),
        yaxis=dict(gridcolor="#1a2540"),
    )
    return fig


def play_alarm(label: str) -> None:
    try:
        if platform.system() == "Windows":
            import winsound

            if label == "Crash Risk":
                winsound.Beep(1200, 500)
                winsound.Beep(1200, 500)
            elif label == "Crashed":
                for _ in range(3):
                    winsound.Beep(1500, 700)
            elif label == "Unstable":
                winsound.Beep(900, 400)
    except Exception:
        pass


LABEL_COLORS = {
    "Stable": "#4af0c4",
    "Caution": "#f0c84a",
    "Unstable": "#f07a4a",
    "Crash Risk": "#f04a4a",
    "Crashed": "#ff2222",
    "Ground": "#7a9ac8",
}


def ensure_optional_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    defaults = {
        "phase": "Unknown",
        "warning": "—",
        "ai_prediction": "",
        "ai_confidence": np.nan,
        "cyber_threat_level": "Low",
        "cyber_threat_score": 0.0,
        "cyber_alerts": "Nominal",
    }
    for k, v in defaults.items():
        if k not in df.columns:
            df[k] = v
    return df


def safe_latest(df: pd.DataFrame) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    return df.iloc[-1]
