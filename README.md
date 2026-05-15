# Flight Monitor — AI Stability & Cybersecurity

A **modular Python project** for **X-Plane flight telemetry**: data is written to **SQLite** (`data/xplane_live_data.db`), analyzed with **rule-based stability labels**, optional **LSTM predictions** (after training), and **cybersecurity-style anomaly checks** (spoofing / sensor mismatch / suspicious dynamics) with a **Low / Medium / High** threat level and a numeric threat score. The **Streamlit** dashboard (`dashboard/app.py`) visualizes live status, AI output, cyber alerts, charts, and exports.

**Python 3.10–3.12** is recommended for **TensorFlow** (training + inference). On newer Python releases, `pip` may skip TensorFlow until official wheels exist; the database, receiver, and dashboard still work.

---

## Repository layout

| Area | Path |
|------|------|
| Entry scripts | `main.py`, `setup_database.py`, `live_xplane_receiver.py`, `live_predict.py`, `train_models.py`, `generate_training_data.py`, `evaluate.py`, `run_workflow.py` |
| SQLite | `database/` — schema, migrations, `read_dataframe` / `insert_flight_row` |
| X-Plane UDP client | `data_collection/` — `receiver.py`, `xplane_connect.py`, `live_predict.py` |
| ML | `training/` — train, synthetic data, evaluation, `inference.py` |
| Cyber heuristics | `cybersecurity/` |
| UI | `dashboard/` — `app.py`, `components.py`, `styles.py` |
| Config | `utils/paths.py` — `data/`, `models/` |

Artifacts: **`data/*.db`**, **`models/*.keras`**, **`models/*.pkl`** (ignored by git in `.gitignore`).

**Override live DB path:** set environment variable `FLIGHT_MONITOR_DB` to an absolute `.db` path before starting the receiver or Streamlit; both call `resolve_live_db_path()` from `utils/paths.py`.

---

## Quick start (no simulator)

```powershell
cd "dl project"   # folder that contains main.py
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python setup_database.py
python generate_training_data.py --samples-per-class 400   # optional, for training
python train_models.py    # requires TensorFlow on supported Python
python main.py            # opens the Streamlit dashboard
```

Smoke pipeline: `python run_workflow.py` (creates DB, synthetic data, trains if TensorFlow is available).

---

## Getting live data from X-Plane (step by step)

1. **Install X-Plane** (desktop) and launch it at least once so preferences and plugins folders exist.

2. **Install the XPlaneConnect plugin** (UDP bridge between X-Plane and Python).  
   - Use the official **XPlaneConnect** / **NASA XPlaneConnect** distribution you already use for research; install its plugin files into X-Plane’s **`Resources/plugins/`** folder (follow that project’s README).  
   - Ensure the plugin is **enabled** in X-Plane’s plugin menu.

3. **Networking defaults**  
   - This repo’s client uses **UDP to `127.0.0.1:49009`** (XPlaneConnect default). X-Plane and Python must run on the **same machine** unless you change the host in `data_collection/receiver.py` / `xplane_connect.py`.

4. **Python environment** (from the project folder that contains `main.py`):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

5. **Create / migrate the SQLite database** (one-time or after schema updates):

   ```powershell
   python setup_database.py
   ```

6. **(Recommended) Train the LSTM** so the receiver can fill **AI prediction** columns (optional; rule-based stability still works without it):

   ```powershell
   python generate_training_data.py --samples-per-class 6000
   python train_models.py
   ```

7. **Start X-Plane** and load an aircraft. Fly (or sit on the ground with engines running); the receiver expects valid **DREF** traffic from the sim.

8. **Run the telemetry receiver** (separate terminal, venv activated):

   ```powershell
   python live_xplane_receiver.py
   ```

   You should see log lines like `Saved | … | label=… | cyber=…`. Rows are appended to **`data/xplane_live_data.db`** in table **`flight_data`**.

9. **Open the dashboard** (another terminal):

   ```powershell
   python main.py
   ```

   Turn on **Auto refresh** in the sidebar. Once rows exist in `xplane_live_data.db`, the blue “no telemetry yet” banner disappears and **live aircraft**, **AI**, and **cyber** panels populate.

10. **If nothing connects**  
    - Confirm the **XPlaneConnect** plugin is loaded and not blocked by a firewall.  
    - Confirm no other app has bound the same UDP port.  
    - Try running the receiver **as Administrator** only if your environment requires it (rare on localhost).

**Optional — CSV predictions instead of SQLite:**  
`python live_predict.py` writes **`data/live_dl_prediction.csv`** (needs trained `models/` artifacts).

---

## Dashboard behavior

- No hard **`st.stop()`** on empty data: you get onboarding text and optional model evaluation when synthetic DB exists.
- **Auto-refresh** uses `streamlit-autorefresh` when installed; otherwise use **Refresh data**.

---

## Security note

Cyber rules are **heuristic / educational** — not a certified aircraft intrusion detection system.

---

## Git

```bash
git init
git add .
git commit -m "Flight monitor modular architecture"
```

---

## License / trademarks

Educational and demonstration use. **X-Plane** is a trademark of Laminar Research.
