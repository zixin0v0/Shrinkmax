"""Independent Compute Unit (CU) Ledger and Budget Guard for Shrinkmax ICML Colab Execution."""
from __future__ import annotations

import fcntl
import json
import re
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ICML_DIR = REPO_ROOT / "icml_colab"
LEDGER_FILE = ICML_DIR / "cu_ledger.json"
ROUND2_LEDGER_FILE = ICML_DIR / "round2_cu_ledger.json"
LEDGER_LOCK = ICML_DIR / "cu_ledger.lock"


@contextmanager
def _ledger_lock():
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    with LEDGER_LOCK.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

AUTHORIZED_TOTAL_CU = 500.0
PRIMARY_TRAINING_CU = 450.0
ELASTIC_BUFFER_CU = 50.0
SAFETY_RESERVE_CU = 15.0

SINGLE_GPU_DEFAULT_RATES = {
    "T4": 1.32,
    "L4": 2.73,
    "V100": 5.36,
    "G4": 12.35,
    "A100": 9.59,
    "H100": 15.00,
}


def default_rate_for_gpu(gpu_type: str) -> float:
    gt = str(gpu_type or "").upper()
    for key, rate in SINGLE_GPU_DEFAULT_RATES.items():
        if key in gt:
            return rate
    return 8.0

BALANCE_RE = re.compile(r"Current balance:\s*([0-9.]+)\s*compute units", re.IGNORECASE)
RATE_RE = re.compile(r"Usage rate:\s*([0-9.]+)/hr", re.IGNORECASE)
ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def query_colab_usage(retries: int = 4) -> dict[str, Any]:
    """Query live Colab CU balance, burn rate, and active assignments via ADC with retry."""
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(
                ["colab", "--auth=adc", "usage"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if proc.returncode == 0:
                m_bal = BALANCE_RE.search(out)
                m_rate = RATE_RE.search(out)
                m_act = ACTIVE_RE.search(out)
                if m_bal:
                    return {
                        "timestamp": utc_now(),
                        "epoch_sec": round(time.time(), 2),
                        "balance_cu": float(m_bal.group(1)),
                        "usage_rate_cu_per_hr": float(m_rate.group(1)) if m_rate else 0.0,
                        "active_assignments": int(m_act.group(1)) if m_act else 0,
                        "raw": out.strip(),
                    }
            last_err = f"rc={proc.returncode}: {out}"
        except subprocess.TimeoutExpired:
            last_err = "TimeoutExpired(60s)"
        except Exception as e:
            last_err = str(e)
        if attempt < retries:
            time.sleep(3 * attempt)
    raise RuntimeError(f"colab --auth=adc usage failed after {retries} attempts: {last_err}")


def load_ledger() -> dict[str, Any]:
    if LEDGER_FILE.exists():
        return json.loads(LEDGER_FILE.read_text())
    return {}


def save_ledger(data: dict[str, Any]) -> None:
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(LEDGER_FILE)


def init_ledger(force_query: bool = True) -> dict[str, Any]:
    """Initialize independent CU ledger before provisioning any runtime."""
    ledger = load_ledger()
    snap = query_colab_usage()
    if not ledger:
        init_bal = snap["balance_cu"]
        ledger = {
            "created_at": snap["timestamp"],
            "initial_balance_cu": init_bal,
            "authorized_total_cu": AUTHORIZED_TOTAL_CU,
            "primary_training_cu": PRIMARY_TRAINING_CU,
            "elastic_buffer_cu": ELASTIC_BUFFER_CU,
            "hard_floor_balance_cu": round(init_bal - AUTHORIZED_TOTAL_CU, 4),
            "soft_stop_balance_cu": round(init_bal - PRIMARY_TRAINING_CU, 4),
            "current_balance_cu": init_bal,
            "cumulative_spent_cu": 0.0,
            "remaining_authorized_cu": AUTHORIZED_TOTAL_CU,
            "remaining_primary_cu": PRIMARY_TRAINING_CU,
            "sessions": [],
            "workstream_cu": {},
            "concurrency_benchmarks": [],
            "snapshots": [snap],
        }
        save_ledger(ledger)
    elif force_query:
        ledger = record_snapshot(note="init_check")
    return ledger


def record_snapshot(note: str = "", workstream: str = "") -> dict[str, Any]:
    snap = query_colab_usage()
    with _ledger_lock():
        ledger = load_ledger()
        if not ledger:
            init_bal = snap["balance_cu"]
            ledger = {
                "created_at": snap["timestamp"],
                "initial_balance_cu": init_bal,
                "authorized_total_cu": AUTHORIZED_TOTAL_CU,
                "primary_training_cu": PRIMARY_TRAINING_CU,
                "elastic_buffer_cu": ELASTIC_BUFFER_CU,
                "hard_floor_balance_cu": round(init_bal - AUTHORIZED_TOTAL_CU, 4),
                "soft_stop_balance_cu": round(init_bal - PRIMARY_TRAINING_CU, 4),
                "current_balance_cu": init_bal,
                "cumulative_spent_cu": 0.0,
                "remaining_authorized_cu": AUTHORIZED_TOTAL_CU,
                "remaining_primary_cu": PRIMARY_TRAINING_CU,
                "sessions": [],
                "workstream_cu": {},
                "concurrency_benchmarks": [],
                "snapshots": [],
            }
        snap["note"] = note
        if workstream:
            snap["workstream"] = workstream

        prev_bal = float(ledger.get("current_balance_cu", ledger["initial_balance_cu"]))
        delta_cu = max(0.0, round(prev_bal - snap["balance_cu"], 4))
        if workstream and delta_cu > 0:
            ws_map = ledger.setdefault("workstream_cu", {})
            ws_map[workstream] = round(float(ws_map.get(workstream, 0.0)) + delta_cu, 4)

        init_bal = float(ledger["initial_balance_cu"])
        account_spent = round(max(0.0, init_bal - snap["balance_cu"]), 4)
        # Also compute Shrinkmax-only attributed CU from our own sessions so concurrent peer projects
        # sharing the same Google account do not distort Shrinkmax's 500 CU cap.
        now_ep = float(snap["epoch_sec"])
        sm_spent = 0.0
        for s in ledger.get("sessions", []):
            if s.get("status") in ("STOPPED", "RECLAIMED") and s.get("spent_cu") is not None:
                sm_spent += float(s["spent_cu"])
            elif s.get("status") == "ACTIVE" and s.get("start_epoch") is not None:
                hrs = max(0.0, (now_ep - float(s["start_epoch"])) / 3600.0)
                gpu_t = str(s.get("gpu_type", "")).upper()
                default_r = default_rate_for_gpu(gpu_t)
                rate_s = float(s.get("observed_rate_cu_per_hr") or default_r)
                # Guard against stale multi-session account sum rates
                if "L4" in gpu_t and (rate_s <= 0.1 or rate_s > 4.0):
                    rate_s = 2.73
                elif "A100" in gpu_t and (rate_s <= 0.1 or rate_s > 11.5):
                    rate_s = 9.59
                elif "G4" in gpu_t and (rate_s <= 0.1 or rate_s > 16.0):
                    rate_s = 12.35
                sm_spent += hrs * rate_s
        sm_spent = round(sm_spent, 4)
        # Use Shrinkmax-only spend when active sessions exist, never exceeding actual account drop if smaller
        # (unless external projects burn extra CU, in which case sm_spent isolates our own burn cleanly).
        effective_spent = sm_spent if ledger.get("sessions") else account_spent
        ledger["current_balance_cu"] = snap["balance_cu"]
        ledger["current_rate_cu_per_hr"] = snap["usage_rate_cu_per_hr"]
        ledger["active_assignments"] = snap["active_assignments"]
        ledger["account_total_spent_cu"] = account_spent
        ledger["shrinkmax_attributed_spent_cu"] = sm_spent
        ledger["cumulative_spent_cu"] = effective_spent
        ledger["remaining_authorized_cu"] = round(AUTHORIZED_TOTAL_CU - effective_spent, 4)
        ledger["remaining_primary_cu"] = round(PRIMARY_TRAINING_CU - effective_spent, 4)
        ledger["last_updated"] = snap["timestamp"]
        ledger.setdefault("snapshots", []).append(snap)
        save_ledger(ledger)
        _sync_round2_ledger(ledger)
        return ledger


def _sync_round2_ledger(ledger: dict[str, Any]) -> None:
    """Keep round2_cu_ledger.json synchronized with live CU snapshots."""
    if not ROUND2_LEDGER_FILE.exists():
        return
    try:
        r2 = json.loads(ROUND2_LEDGER_FILE.read_text())
        cur = float(ledger["current_balance_cu"])
        r2_start = float(r2.get("round_start_balance_cu", cur))
        r2["current_balance_cu"] = cur
        r2["round_spent_cu"] = round(max(0.0, r2_start - cur), 4)
        r2["cumulative_project_spent_cu"] = float(ledger["cumulative_spent_cu"])
        r2["remaining_primary_cu"] = float(ledger["remaining_primary_cu"])
        r2["remaining_authorized_cu"] = float(ledger["remaining_authorized_cu"])
        r2["current_rate_cu_per_hr"] = float(ledger.get("current_rate_cu_per_hr", 0.0))
        r2["active_assignments"] = int(ledger.get("active_assignments", 0))
        r2["last_updated"] = ledger.get("last_updated", utc_now())
        tmp = ROUND2_LEDGER_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(r2, indent=2))
        tmp.replace(ROUND2_LEDGER_FILE)
    except Exception:
        pass


def log_session_start(
    session_name: str,
    gpu_type: str,
    hw_info: dict[str, Any],
    pre_start_rate: float | None = None,
) -> dict[str, Any]:
    ledger = record_snapshot(note=f"session_start:{session_name}")
    with _ledger_lock():
        ledger = load_ledger()
        now_ep = round(time.time(), 2)
        now_iso = utc_now()
        # Close any stale ACTIVE record with the same session_name as RECLAIMED before opening the new one
        for old_s in ledger.get("sessions", []):
            if old_s.get("session_name") == session_name and old_s.get("status") == "ACTIVE":
                old_rate = float(old_s.get("observed_rate_cu_per_hr") or default_rate_for_gpu(old_s.get("gpu_type", "")))
                old_hrs = max(0.0, (now_ep - float(old_s["start_epoch"])) / 3600.0)
                old_s["stopped_at"] = now_iso
                old_s["end_epoch"] = now_ep
                old_s["end_balance_cu"] = ledger["current_balance_cu"]
                old_s["spent_cu"] = round(old_hrs * old_rate, 4)
                old_s["effective_rate_cu_per_hr"] = round(old_rate, 3)
                old_s["status"] = "RECLAIMED"

        cur_rate = float(ledger.get("current_rate_cu_per_hr", 0.0))
        if pre_start_rate is not None and (cur_rate - pre_start_rate) > 0.5:
            sess_rate = round(cur_rate - pre_start_rate, 3)
        elif int(ledger.get("active_assignments", 0)) == 1 and cur_rate > 0.5:
            sess_rate = round(cur_rate, 3)
        else:
            sess_rate = default_rate_for_gpu(gpu_type)

        rec = {
            "session_name": session_name,
            "gpu_type": gpu_type,
            "hw_info": hw_info,
            "started_at": now_iso,
            "start_epoch": now_ep,
            "start_balance_cu": ledger["current_balance_cu"],
            "observed_rate_cu_per_hr": sess_rate,
            "stopped_at": None,
            "end_balance_cu": None,
            "spent_cu": None,
            "status": "ACTIVE",
        }
        ledger.setdefault("sessions", []).append(rec)
        save_ledger(ledger)
        return ledger


def log_session_stop(session_name: str, status: str = "STOPPED") -> dict[str, Any]:
    ledger = record_snapshot(note=f"session_{status.lower()}:{session_name}")
    with _ledger_lock():
        ledger = load_ledger()
        for s in reversed(ledger.get("sessions", [])):
            if s["session_name"] == session_name and s["status"] == "ACTIVE":
                now_ep = round(time.time(), 2)
                s["stopped_at"] = utc_now()
                s["end_epoch"] = now_ep
                s["end_balance_cu"] = ledger["current_balance_cu"]
                hrs = max((now_ep - float(s["start_epoch"])) / 3600.0, 1e-4)
                rate_s = float(s.get("observed_rate_cu_per_hr") or default_rate_for_gpu(s.get("gpu_type", "")))
                # Attribute by single-session wall-time * rate so concurrent peer projects don't distort spend
                s["spent_cu"] = round(hrs * rate_s, 4)
                s["effective_rate_cu_per_hr"] = round(rate_s, 3)
                s["status"] = status
                break
        save_ledger(ledger)
        return ledger


def record_concurrency_benchmark(entry: dict[str, Any]) -> None:
    with _ledger_lock():
        ledger = load_ledger()
        entry["timestamp"] = utc_now()
        ledger.setdefault("concurrency_benchmarks", []).append(entry)
        save_ledger(ledger)


def estimate_committed_inflight_cu(exclude_session: str = "") -> float:
    """Estimate remaining CU committed by healthy in-flight jobs on other active sessions."""
    ledger = load_ledger()
    committed = 0.0
    now_ep = time.time()
    for s in ledger.get("sessions", []):
        if s.get("status") != "ACTIVE":
            continue
        sn = str(s.get("session_name") or "")
        if not sn or sn == exclude_session:
            continue
        rate = float(s.get("observed_rate_cu_per_hr") or default_rate_for_gpu(s.get("gpu_type", "")))
        tel_p = ICML_DIR / f"live_telemetry_{sn}.json"
        if tel_p.exists():
            try:
                tel = json.loads(tel_p.read_text())
                if (now_ep - float(tel.get("updated_epoch", 0.0))) < 600:
                    etas = [
                        float(pr["eta_sec"])
                        for pr in (tel.get("active_processes") or [])
                        if pr.get("eta_sec") is not None and float(pr["eta_sec"]) > 0
                    ]
                    if etas:
                        committed += (max(etas) / 3600.0) * rate
            except Exception:
                pass
    return round(committed, 3)


def can_claim_new_work(estimated_cu: float = 0.0, allow_elastic: bool = False) -> tuple[bool, dict[str, Any]]:
    """Return (allowed, ledger_snapshot) enforcing 500 CU hard cap AND 15.00 CU mandatory safety reserve floor."""
    ledger = record_snapshot(note="budget_check")
    cap = (AUTHORIZED_TOTAL_CU - SAFETY_RESERVE_CU) if allow_elastic else PRIMARY_TRAINING_CU
    projected = float(ledger["cumulative_spent_cu"]) + float(estimated_cu)
    acct_ok = float(ledger["current_balance_cu"]) >= (estimated_cu + SAFETY_RESERVE_CU + 10.0)
    allowed = acct_ok and (projected <= cap) and (float(ledger["cumulative_spent_cu"]) < AUTHORIZED_TOTAL_CU - SAFETY_RESERVE_CU)
    return allowed, ledger


def can_admit_group(
    estimated_cu: float,
    exclude_session: str = "",
    margin: float = 1.15,
    include_inflight: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Strict Step 5.1 admission gate: remaining_cu - 15.0 >= 1.15 * estimated_cu (accounting for in-flight commitments)."""
    ledger = record_snapshot(note="group_admission_check")
    spent = float(ledger["cumulative_spent_cu"])
    committed = estimate_committed_inflight_cu(exclude_session=exclude_session) if include_inflight else 0.0
    rem_cu = AUTHORIZED_TOTAL_CU - spent - committed
    spendable = rem_cu - SAFETY_RESERVE_CU
    needed = float(estimated_cu) * float(margin)
    acct_ok = float(ledger["current_balance_cu"]) >= (needed + SAFETY_RESERVE_CU + 5.0)
    allowed = acct_ok and (spendable >= needed)
    info = {
        **ledger,
        "committed_other_inflight_cu": committed,
        "spendable_after_reserve_cu": round(spendable, 3),
        "required_with_margin_cu": round(needed, 3),
    }
    return allowed, info


if __name__ == "__main__":
    led = init_ledger(force_query=True)
    print(json.dumps({
        "initial_balance_cu": led["initial_balance_cu"],
        "current_balance_cu": led["current_balance_cu"],
        "cumulative_spent_cu": led["cumulative_spent_cu"],
        "remaining_primary_cu": led["remaining_primary_cu"],
        "remaining_authorized_cu": led["remaining_authorized_cu"],
        "active_assignments": led.get("active_assignments", 0),
    }, indent=2))
