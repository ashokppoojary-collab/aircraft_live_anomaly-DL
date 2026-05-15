"""Streamlit theme CSS for the flight monitor dashboard."""


def theme_css() -> str:
    return """
<style>
html, body, [data-testid="stAppViewContainer"] {
    background-color: #050b16 !important;
    color: #ffffff !important;
}
[data-testid="stSidebar"] { background-color: #0b1324 !important; }
h1, h2, h3, h4, h5, h6, p, span, label { color: #ffffff !important; }
.main-title {
    font-size: 2.2rem;
    font-weight: 900;
    color: #39ffb6 !important;
    border-bottom: 2px solid #1e3352;
    padding-bottom: 0.6rem;
    margin-bottom: 1rem;
}
.section-header {
    font-size: 0.92rem;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #8bc6ff !important;
    border-bottom: 1px solid #29476d;
    padding-bottom: 0.45rem;
    margin: 1.25rem 0 0.75rem 0;
}
[data-testid="metric-container"] {
    background: #0d1728;
    border: 1px solid #22395a;
    padding: 12px;
    border-radius: 12px;
}
[data-testid="metric-container"] label { color: #8bc6ff !important; font-weight: 700 !important; }
[data-testid="metric-container"] div { color: #ffffff !important; font-size: 30px !important; font-weight: 800 !important; }
.stButton button {
    background-color: #12325c !important;
    color: white !important;
    border-radius: 8px;
    border: 1px solid #2e5fa5;
    font-weight: 700;
}
.stDownloadButton button {
    background-color: #0d3d2f !important;
    color: #ffffff !important;
    border-radius: 8px;
    border: 1px solid #39ffb6;
    font-weight: 700;
}
[data-testid="stDataFrame"] { background-color: #ffffff !important; border-radius: 10px; }
[data-testid="stDataFrame"] * { color: #111827 !important; }
thead tr th {
    background-color: #f3f4f6 !important;
    color: #111827 !important;
    font-weight: 800 !important;
}
tbody tr td {
    background-color: #ffffff !important;
    color: #111827 !important;
}
.status-badge { padding: 0.35em 1em; border-radius: 6px; font-weight: 800; font-size: 14px; }
.badge-stable { background:#083a2d; color:#39ffb6 !important; border:1px solid #39ffb6; }
.badge-caution { background:#3a3208; color:#ffd84d !important; border:1px solid #ffd84d; }
.badge-unstable { background:#3a1908; color:#ff8b4d !important; border:1px solid #ff8b4d; }
.badge-crash-risk { background:#3a0808; color:#ff4d4d !important; border:1px solid #ff4d4d; }
.badge-crashed { background:#220000; color:#ff2222 !important; border:2px solid #ff2222; }
.badge-cyber-low { background:#08261d; color:#39ffb6 !important; border:1px solid #39ffb6; }
.badge-cyber-med { background:#2b2405; color:#ffd84d !important; border:1px solid #ffd84d; }
.badge-cyber-high { background:#2b0505; color:#ff4d4d !important; border:1px solid #ff4d4d; }
.alert-stable { background:#08261d; border-left:5px solid #39ffb6; padding:0.85rem; border-radius:6px; }
.alert-caution { background:#2b2405; border-left:5px solid #ffd84d; padding:0.85rem; border-radius:6px; }
.alert-danger { background:#2b0505; border-left:5px solid #ff4d4d; padding:0.85rem; border-radius:6px; }
.stCheckbox label, .stSlider label, .stSelectbox label { color: #ffffff !important; font-weight: 600; }
</style>
"""
