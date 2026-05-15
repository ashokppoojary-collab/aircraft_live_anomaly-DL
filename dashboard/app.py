"""
Flight Monitor — Streamlit dashboard (stability, AI, cybersecurity, telemetry).
Never calls ``st.stop()``; empty states render guidance instead of halting the app.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import load_model

from dashboard.components import (
    LABEL_COLORS,
    cyber_badge_html,
    badge_html,
    ensure_optional_columns,
    make_gauge,
    play_alarm,
    plot_theme,
    safe_latest,
    score_color,
)
from dashboard.styles import theme_css
from database.repository import initialize_database, read_dataframe
from training.constants import FEATURES, SEQUENCE_LENGTH
from training.preprocess import create_sequences_sliding
from utils.paths import DB_SYNTHETIC, ENCODER_FILE, MODEL_FILE, SCALER_FILE, resolve_live_db_path

st.set_page_config(
    page_title="Flight Monitor | AI + Cyber",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(theme_css(), unsafe_allow_html=True)


def _autorefresh(enabled: bool, seconds: float = 2.0) -> None:
    if not enabled:
        return
    try:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(interval=int(seconds * 1000), key="flight_monitor_refresh")
    except Exception:
        if st.button("Refresh data", key="manual_refresh"):
            st.rerun()


def _load_eval_frames() -> pd.DataFrame:
    frames = []
    if os.path.exists(DB_SYNTHETIC):
        d = read_dataframe(DB_SYNTHETIC)
        if not d.empty:
            d = d.copy()
            d["source"] = "synthetic"
            frames.append(d)
    live_path = resolve_live_db_path()
    if os.path.exists(live_path):
        d = read_dataframe(live_path)
        if not d.empty:
            d = d.copy()
            d["source"] = "live"
            frames.append(d)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _create_sequences(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return create_sequences_sliding(X, y, SEQUENCE_LENGTH)


def _specificity(cm: np.ndarray) -> float:
    specs = []
    for i in range(len(cm)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        specs.append(tn / (tn + fp) if (tn + fp) != 0 else 0.0)
    return float(np.mean(specs))


def render_evaluation_block(show: bool) -> None:
    if not show:
        return

    st.markdown('<div class="section-header">MODEL EVALUATION</div>', unsafe_allow_html=True)

    try:
        if not all(os.path.exists(p) for p in (MODEL_FILE, SCALER_FILE, ENCODER_FILE)):
            st.warning("Train the LSTM first using `python train_models.py`.")
            return

        eval_df = _load_eval_frames()

        if eval_df is None or eval_df.empty:
            st.info("No data available for model evaluation.")
            return

        needed_cols = FEATURES + ["label"]
        missing_cols = [c for c in needed_cols if c not in eval_df.columns]

        if missing_cols:
            st.warning(f"Evaluation skipped. Missing columns: {missing_cols}")
            return

        eval_df = eval_df.dropna(subset=needed_cols).copy()

        if eval_df.empty:
            st.info("Evaluation skipped. No valid rows after cleaning.")
            return

        vc = eval_df["label"].value_counts()
        valid_labels = vc[vc >= 10].index.tolist()
        eval_df = eval_df[eval_df["label"].isin(valid_labels)]

        if len(valid_labels) < 2:
            st.info("Need at least two labels with 10 or more rows for evaluation.")
            return

        with open(SCALER_FILE, "rb") as f:
            scaler = pickle.load(f)

        with open(ENCODER_FILE, "rb") as f:
            encoder = pickle.load(f)

        model = load_model(MODEL_FILE, compile=False)

        eval_df = eval_df[eval_df["label"].isin(encoder.classes_)]

        if len(eval_df) <= SEQUENCE_LENGTH + 20:
            st.info("Not enough rows for sequence evaluation.")
            return

        X = eval_df[FEATURES].values
        y = eval_df["label"].values

        Xs = scaler.transform(X)
        ye = encoder.transform(y)

        X_seq, y_seq = _create_sequences(Xs, ye)

        if X_seq is None or y_seq is None or len(X_seq) == 0:
            st.info("Evaluation skipped. Sequence data could not be created.")
            return

        unique_classes, class_counts = np.unique(y_seq, return_counts=True)
        valid_encoded = unique_classes[class_counts >= 2]

        mask = np.isin(y_seq, valid_encoded)
        X_seq = X_seq[mask]
        y_seq = y_seq[mask]

        if len(X_seq) == 0 or len(np.unique(y_seq)) < 2:
            st.info("Evaluation skipped. Not enough valid sequence classes.")
            return

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_seq,
                y_seq,
                test_size=0.2,
                random_state=42,
                stratify=y_seq
            )
        except ValueError:
            X_train, X_test, y_train, y_test = train_test_split(
                X_seq,
                y_seq,
                test_size=0.2,
                random_state=42
            )

        y_prob = model.predict(X_test, verbose=0)

        if y_prob is None:
            st.info("Evaluation skipped. Model prediction returned no output.")
            return

        y_prob = np.asarray(y_prob)

        if y_prob.ndim == 1:
            y_pred = (y_prob > 0.5).astype("int32")
        else:
            y_pred = np.argmax(y_prob, axis=1)

        used_labels = np.unique(np.concatenate([y_test, y_pred]))
        class_names = [encoder.classes_[i] for i in used_labels if i < len(encoder.classes_)]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        cm = confusion_matrix(y_test, y_pred, labels=used_labels)
        spec = _specificity(cm)

        roc = 0.0
        try:
            if y_prob.ndim == 2 and y_prob.shape[1] > 2:
                y_bin = label_binarize(y_test, classes=np.arange(y_prob.shape[1]))
                roc = roc_auc_score(y_bin, y_prob, average="weighted", multi_class="ovr")
            elif y_prob.ndim == 2 and y_prob.shape[1] == 2:
                roc = roc_auc_score(y_test, y_prob[:, 1])
        except Exception:
            roc = 0.0

        metrics_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "Specificity", "ROC-AUC"],
            "Value": [
                round(acc, 4),
                round(prec, 4),
                round(rec, 4),
                round(f1, 4),
                round(spec, 4),
                round(roc, 4),
            ],
        })

        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
        st.write("Confusion Matrix")
        st.dataframe(cm_df, use_container_width=True)

        report = classification_report(
            y_test,
            y_pred,
            labels=used_labels,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose().round(4)
        st.write("Classification Report")
        st.dataframe(report_df, use_container_width=True)

    except Exception as exc:
        st.warning(f"Evaluation skipped safely: {exc}")


def main() -> None:
    db_path = resolve_live_db_path()

    with st.sidebar:
        st.markdown("### Settings")
        st.caption(f"Live DB:\n`{db_path}`")
        refresh = st.checkbox("Auto refresh", value=True)
        sound = st.checkbox("Sound alarms", value=True)
        show_raw = st.checkbox("Raw telemetry table", value=True)
        show_eval = st.checkbox("Model evaluation", value=True)
        tail_n = st.slider("History window (rows)", 20, 800, 120, step=10)

    _autorefresh(refresh, 2.0)

    st.markdown('<div class="main-title">Flight Monitor — AI Stability & Cyber Defense</div>', unsafe_allow_html=True)

    if not os.path.exists(db_path):
        initialize_database(db_path)

    try:
        df = read_dataframe(db_path)
    except Exception as exc:
        st.error(f"Could not read telemetry database: {exc}")
        df = pd.DataFrame()

    df = ensure_optional_columns(df)

    altitude_col = "altitude_agl" if "altitude_agl" in df.columns else "altitude"
    required = [
        "timestamp",
        "speed",
        altitude_col,
        "vertical_speed",
        "alpha",
        "beta",
        "roll",
        "pitch",
        "yaw",
        "p_rate",
        "q_rate",
        "r_rate",
        "throttle",
        "stability_score",
        "label",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(
            f"Database schema mismatch (missing: {missing}). "
            "Run `python setup_database.py` and restart the receiver."
        )
        render_evaluation_block(show_eval)
        return

    if df.empty:
        st.info(
            "No telemetry rows yet. Workflow: `python setup_database.py` → "
            "`python generate_training_data.py` (optional) → `python live_xplane_receiver.py` with X-Plane."
        )
        render_evaluation_block(show_eval)
        st.markdown("---")
        st.caption("Flight Monitor | modular architecture")
        return

    numeric = [
        "speed",
        altitude_col,
        "vertical_speed",
        "alpha",
        "beta",
        "roll",
        "pitch",
        "yaw",
        "p_rate",
        "q_rate",
        "r_rate",
        "throttle",
        "stability_score",
    ]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=numeric)

    latest = safe_latest(df)
    if latest is None:
        st.info("No valid numeric rows after cleaning. Check incoming telemetry quality.")
        render_evaluation_block(show_eval)
        return

    df_win = df.tail(tail_n).copy()
    label = str(latest["label"])
    score = float(latest["stability_score"])
    phase = str(latest.get("phase", "—"))
    warning = str(latest.get("warning", "—"))
    ai_pred = str(latest.get("ai_prediction") or "—")
    try:
        ai_conf = float(latest["ai_confidence"]) if pd.notna(latest.get("ai_confidence")) else None
    except Exception:
        ai_conf = None
    cyber_level = str(latest.get("cyber_threat_level", "Low"))
    try:
        cyber_score = float(latest.get("cyber_threat_score", 0.0))
    except Exception:
        cyber_score = 0.0
    cyber_text = str(latest.get("cyber_alerts", "Nominal"))

    if sound and label in {"Crash Risk", "Crashed", "Unstable"}:
        play_alarm(label)

    st.markdown('<div class="section-header">Live aircraft & AI</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"**Stability** {badge_html(label)}", unsafe_allow_html=True)
    with c2:
        st.metric("Phase", phase)
    with c3:
        st.metric("Stability score", f"{score:.3f}")
    with c4:
        st.metric("AI class", ai_pred)
    with c5:
        st.metric("AI confidence", f"{ai_conf:.2f}" if ai_conf is not None else "—")

    cyber_html = (
        f'<div class="section-header">Cyber threat</div>'
        f'<p>Level {cyber_badge_html(cyber_level)} &nbsp; Score: <b>{cyber_score:.2f}</b> / 1.00</p>'
    )
    if cyber_level == "Low":
        cyber_html += f'<div class="alert-stable">{cyber_text}</div>'
    else:
        cyber_html += f'<div class="alert-danger">{cyber_text}</div>'
    st.markdown(cyber_html, unsafe_allow_html=True)

    if label == "Stable":
        st.markdown(f'<div class="alert-stable">{warning}</div>', unsafe_allow_html=True)
    elif label == "Caution":
        st.markdown(f'<div class="alert-caution">{warning}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="alert-danger">{warning}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">Flight parameters</div>', unsafe_allow_html=True)
    gcol, pcol = st.columns([1, 2])
    with gcol:
        st.plotly_chart(make_gauge(score), use_container_width=True)
    with pcol:
        r1 = st.columns(4)
        r1[0].metric("IAS", f"{latest['speed']:.1f}")
        r1[1].metric("AGL", f"{latest[altitude_col]:.1f}")
        r1[2].metric("Alpha", f"{latest['alpha']:.1f}")
        r1[3].metric("Beta", f"{latest['beta']:.1f}")
        r2 = st.columns(4)
        r2[0].metric("Roll", f"{latest['roll']:.1f}")
        r2[1].metric("Pitch", f"{latest['pitch']:.1f}")
        r2[2].metric("Yaw", f"{latest['yaw']:.1f}")
        r2[3].metric("Throttle", f"{latest['throttle']:.2f}")
        r3 = st.columns(3)
        r3[0].metric("P rate", f"{latest['p_rate']:.1f}")
        r3[1].metric("Q rate", f"{latest['q_rate']:.1f}")
        r3[2].metric("R rate", f"{latest['r_rate']:.1f}")

    st.markdown('<div class="section-header">Stability timeline</div>', unsafe_allow_html=True)
    fig_s = go.Figure()
    for lbl, color in LABEL_COLORS.items():
        seg = df_win[df_win["label"] == lbl]
        if not seg.empty:
            fig_s.add_trace(
                go.Scatter(
                    x=seg["timestamp"],
                    y=seg["stability_score"],
                    mode="lines+markers",
                    name=lbl,
                    line=dict(color=color, width=2),
                )
            )
    fig_s.add_hline(y=0.70, line_dash="dot", line_color="#4af0c4")
    fig_s.add_hline(y=0.40, line_dash="dot", line_color="#f0c84a")
    st.plotly_chart(plot_theme(fig_s, 300), use_container_width=True)

    st.markdown('<div class="section-header">Altitude / speed / vertical speed</div>', unsafe_allow_html=True)
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter(x=df_win["timestamp"], y=df_win[altitude_col], name="AGL"))
    fig_a.add_trace(go.Scatter(x=df_win["timestamp"], y=df_win["speed"], name="IAS"))
    fig_a.add_trace(go.Scatter(x=df_win["timestamp"], y=df_win["vertical_speed"], name="VS"))
    st.plotly_chart(plot_theme(fig_a, 300), use_container_width=True)

    if "cyber_threat_score" in df_win.columns:
        st.markdown('<div class="section-header">Cyber threat score timeline</div>', unsafe_allow_html=True)
        fig_c = go.Figure()
        fig_c.add_trace(
            go.Scatter(
                x=df_win["timestamp"],
                y=df_win["cyber_threat_score"],
                name="Threat",
                line=dict(color="#ff8b4d", width=2),
                fill="tozeroy",
            )
        )
        st.plotly_chart(plot_theme(fig_c, 260), use_container_width=True)

    st.markdown('<div class="section-header">Distribution</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        vc = df["label"].value_counts().reset_index()
        vc.columns = ["Status", "Count"]
        fig_b = go.Figure(go.Bar(x=vc["Status"], y=vc["Count"], text=vc["Count"], textposition="outside"))
        st.plotly_chart(plot_theme(fig_b, 280), use_container_width=True)
    with c2:
        pc = df["phase"].value_counts().reset_index()
        pc.columns = ["Phase", "Count"]
        fig_p = go.Figure(go.Pie(labels=pc["Phase"], values=pc["Count"], hole=0.45))
        fig_p.update_layout(paper_bgcolor="#080c14", plot_bgcolor="#0c1220", font=dict(color="#ddeeff"), height=280)
        st.plotly_chart(fig_p, use_container_width=True)

    render_evaluation_block(show_eval)

    st.markdown('<div class="section-header">Recent stability alerts</div>', unsafe_allow_html=True)
    alert_df = df[df["label"].isin(["Crash Risk", "Crashed", "Unstable", "Caution"])]
    if not alert_df.empty:
        cols = ["timestamp", "label", "phase", "warning", "speed", altitude_col, "vertical_speed", "alpha", "roll", "pitch"]
        st.dataframe(alert_df[cols].tail(25), use_container_width=True, hide_index=True)
    else:
        st.success("No stability alerts in the current buffer.")

    if show_raw:
        st.markdown('<div class="section-header">Raw telemetry (tail)</div>', unsafe_allow_html=True)
        st.dataframe(df.tail(60), use_container_width=True, hide_index=True)

    st.markdown("---")
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download telemetry CSV",
        data=csv_bytes,
        file_name="flight_telemetry_export.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
