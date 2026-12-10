"""Lightweight Real-Time Web Dashboard for Shrinkmax ICML Colab Training.

Zero heavy monitoring frameworks — uses only Python stdlib http.server + embedded HTML/CSS/SVG/JS.
Reuses existing telemetry (non-blocking `colab download` of live_telemetry.json), synced run logs,
CU ledger, and scheduler state. Never provisions GPUs and never interrupts active training.
"""
from __future__ import annotations

import argparse
import csv
import json
import socket
import subprocess
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ICML_DIR = REPO_ROOT / "icml_colab"
RUNS_DIR = ICML_DIR / "runs"
LEDGER_FILE = ICML_DIR / "cu_ledger.json"
PHASE1_FILE = ICML_DIR / "phase1_status.json"
SCHED_STATE_FILE = ICML_DIR / "scheduler_state.json"
LM_SCHED_STATE_FILE = ICML_DIR / "lm_scheduler_state.json"
LM_HI_SCHED_STATE_FILE = ICML_DIR / "lm_hi_scheduler_state.json"
LIVE_TEL_LOCAL = ICML_DIR / "live_telemetry.json"
VAL_SEL_FILE = ICML_DIR / "val_selections.json"

sys.path.insert(0, str(ICML_DIR))
import cu_ledger  # noqa: E402

_POLLER_LOCK = threading.Lock()
_POLLER_META: dict[str, Any] = {
    "last_download_utc": None,
    "last_download_ok": False,
    "last_download_err": "",
    "last_usage_utc": None,
    "active_sessions_polled": [],
}
_LIVE_BY_SESSION: dict[str, dict[str, Any]] = {}
_GPU_HISTORY: list[dict[str, Any]] = []
_LOSS_HISTORY: dict[str, list[list[float]]] = {}


def _read_json_safe(p: Path, default: Any = None) -> Any:
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def _get_active_session_names() -> list[str]:
    names: list[str] = []
    led = _read_json_safe(LEDGER_FILE, {}) or {}
    for s in led.get("sessions", []):
        if s.get("status") == "ACTIVE" and s.get("session_name"):
            sn = str(s["session_name"])
            if sn not in names:
                names.append(sn)
    for st_file in (SCHED_STATE_FILE, LM_SCHED_STATE_FILE, LM_HI_SCHED_STATE_FILE):
        st = _read_json_safe(st_file, {}) or {}
        if st.get("active_session") and st.get("status") in ("RUNNING", "STARTING"):
            sn = str(st["active_session"])
            if sn not in names and any(
                s.get("session_name") == sn and s.get("status") == "ACTIVE"
                for s in led.get("sessions", [])
            ):
                names.append(sn)
    return names


def _background_poller(tel_interval: int = 20, usage_interval: int = 90) -> None:
    """Non-blocking background poller across ALL active Colab sessions via `colab download`."""
    last_usage_t = 0.0
    while True:
        now = time.time()
        sessions = _get_active_session_names()
        polled_ok = []
        last_err = ""
        for sess in sessions:
            local_sess_file = ICML_DIR / f"live_telemetry_{sess}.json"
            tmp_path = local_sess_file.with_suffix(".dl.tmp")
            try:
                proc = subprocess.run(
                    [
                        "colab", "--auth=adc", "download",
                        "-s", sess,
                        "/content/workplace/a-Diffmax/icml_colab/live_telemetry.json",
                        str(tmp_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 10:
                    data = json.loads(tmp_path.read_text())
                    data["session_name"] = sess
                    tmp_path.replace(local_sess_file)
                    if sess == sessions[0]:
                        LIVE_TEL_LOCAL.write_text(json.dumps(data, indent=2))
                    with _POLLER_LOCK:
                        _LIVE_BY_SESSION[sess] = data
                        polled_ok.append(sess)
                        for proc_info in data.get("active_processes", []):
                            rid = proc_info.get("run_id")
                            curve = proc_info.get("loss_curve") or []
                            if rid and curve:
                                _LOSS_HISTORY[rid] = curve
                        if len(_LOSS_HISTORY) > 32:
                            keys = list(_LOSS_HISTORY.keys())[-32:]
                            for old_k in list(_LOSS_HISTORY.keys()):
                                if old_k not in keys:
                                    _LOSS_HISTORY.pop(old_k, None)
                else:
                    last_err = (proc.stderr or proc.stdout or "not ready")[:200]
            except Exception as e:
                last_err = str(e)[:200]
            finally:
                tmp_path.unlink(missing_ok=True)

        with _POLLER_LOCK:
            # Prune telemetry from reclaimed / stopped sessions so stale processes never linger!
            for old_s in list(_LIVE_BY_SESSION.keys()):
                if old_s not in sessions:
                    _LIVE_BY_SESSION.pop(old_s, None)
            if polled_ok:
                _POLLER_META["last_download_utc"] = cu_ledger.utc_now()
                _POLLER_META["last_download_ok"] = True
                _POLLER_META["last_download_err"] = ""
                _POLLER_META["active_sessions_polled"] = polled_ok
                utils = [
                    float(_LIVE_BY_SESSION[s].get("gpu", {}).get("gpu_util_pct", 0.0))
                    for s in polled_ok
                    if s in _LIVE_BY_SESSION
                ]
                if utils:
                    _GPU_HISTORY.append({
                        "t": cu_ledger.utc_now(),
                        "util": round(sum(utils) / len(utils), 1),
                    })
                    if len(_GPU_HISTORY) > 120:
                        del _GPU_HISTORY[:-120]
            elif sessions:
                _POLLER_META["last_download_ok"] = False
                _POLLER_META["last_download_err"] = last_err
            else:
                _POLLER_META["active_sessions_polled"] = []

        # Refresh CU usage periodically (read-only API call, no GPU allocation)
        if now - last_usage_t >= usage_interval:
            try:
                cu_ledger.record_snapshot(note="dashboard_poll")
                with _POLLER_LOCK:
                    _POLLER_META["last_usage_utc"] = cu_ledger.utc_now()
            except Exception:
                pass
            last_usage_t = now

        time.sleep(tel_interval)


def _summarize_workstream_matrix(active_procs: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute live progress matrix across WS1-WS8 combining reused local assets + Colab completed runs."""
    seen_ids: set[str] = set()
    colab_by_ws: dict[str, int] = defaultdict(int)
    colab_recent: list[dict[str, Any]] = []
    if RUNS_DIR.exists():
        for jf in sorted(RUNS_DIR.rglob("completed.jsonl")):
            for line in jf.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    rid = rec.get("run_id")
                    if not rid or rid in seen_ids:
                        continue
                    seen_ids.add(rid)
                    ws = rec.get("workstream") or "OTHER"
                    colab_by_ws[ws] += 1
                    colab_recent.append({
                        "run_id": rid,
                        "workstream": ws,
                        "kind": rec.get("kind"),
                        "label": rec.get("label"),
                        "seed": rec.get("seed"),
                        "wall_sec": rec.get("wall_sec"),
                        "val": rec.get("val_metric_value"),
                        "val_name": rec.get("val_metric_name"),
                        "k": rec.get("concurrency_k"),
                    })
                except Exception:
                    pass

    reused_tsf = 0
    tsf_lp = REPO_ROOT / "reproduction" / "forecasting" / "results" / "tsf_runs.jsonl"
    if tsf_lp.exists():
        for line in tsf_lp.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    if r.get("dataset") != "Weather":
                        reused_tsf += 1
                except Exception:
                    pass

    running_by_ws: dict[str, int] = defaultdict(int)
    for p in (active_procs or []):
        running_by_ws[p.get("workstream", "")] += 1

    specs = [
        ("WS1", "Histogram Counting 12k 公平对齐 (11方法 × 3 seeds)", 0, 33),
        ("WS2", "Trigger-Conditional Averaging 2L2H (10基线复用 + 3调参方法 × 3 seeds)", 30, 9),
        ("WS3", "零测试泄露验证集超参调优 (算法60 + 时序90 + 51M LM 30)", 0, 180),
        ("WS4", "核心多元时序预测 (ETTh1/ETTh2, 3 seeds, 跳过Weather & PEMS04)", reused_tsf, 327),
        ("WS5", "51M Causal LM (~160M tokens 调参与主表)", 0, 16),
        ("WS6", "124M Causal LM (380M–400M tokens 长训练)", 0, 19),
        ("WS7", "A1–A4 正交机制消融 (Counting/Trigger/ETTh2 H336/51M LM)", 0, 122),
        ("WS8", "带宽 h & 初始化 (β₀,α₀) 稳定性网格 (Counting 12k & ETTh2 H336)", 21, 117),
    ]
    rows = []
    for ws, desc, reused, colab_target in specs:
        done_c = colab_by_ws.get(ws, 0)
        run_c = running_by_ws.get(ws, 0)
        total = reused + max(colab_target, done_c)
        pct = round(100.0 * (reused + done_c) / max(total, 1), 1)
        rows.append({
            "ws": ws,
            "desc": desc,
            "reused_local": reused,
            "colab_done": done_c,
            "running": run_c,
            "colab_target": max(colab_target, done_c),
            "total": total,
            "pct": min(100.0, pct),
        })
    return rows, colab_recent[-25:][::-1]


def build_dashboard_state() -> dict[str, Any]:
    ledger = _read_json_safe(LEDGER_FILE, {}) or {}
    phase1 = _read_json_safe(PHASE1_FILE, {}) or {}
    sched = _read_json_safe(SCHED_STATE_FILE, {}) or {}
    lm_sched = _read_json_safe(LM_SCHED_STATE_FILE, {}) or {}
    lm_hi_sched = _read_json_safe(LM_HI_SCHED_STATE_FILE, {}) or {}
    val_sels = _read_json_safe(VAL_SEL_FILE, {}) or {}

    active_names = _get_active_session_names()
    with _POLLER_LOCK:
        poller = dict(_POLLER_META)
        gpu_hist = list(_GPU_HISTORY)
        loss_curves = dict(_LOSS_HISTORY)
        live_map = {k: v for k, v in _LIVE_BY_SESSION.items() if k in active_names}

    for sn in active_names:
        if sn not in live_map:
            disk_tel = _read_json_safe(ICML_DIR / f"live_telemetry_{sn}.json")
            if disk_tel and (time.time() - float(disk_tel.get("updated_epoch", 0.0))) < 300:
                live_map[sn] = disk_tel

    merged_procs: list[dict[str, Any]] = []
    tot_done = tot_total = tot_fail = tot_run = tot_pend = 0
    tot_k = tot_w = 0
    sum_jph = sum_jpcu = 0.0
    max_eta = None
    for sn, lv in live_map.items():
        for p in lv.get("active_processes", []):
            pc = dict(p)
            pc["session_name"] = sn
            merged_procs.append(pc)
            if p.get("run_id") and p.get("loss_curve"):
                loss_curves[p["run_id"]] = p["loss_curve"]
        bp = lv.get("batch_progress") or {}
        tot_done += int(bp.get("completed", 0))
        tot_total += int(bp.get("total", 0))
        tot_fail += int(bp.get("failed", 0))
        tot_run += int(bp.get("running", 0))
        tot_pend += int(bp.get("pending", 0))
        sum_jph += float(bp.get("jobs_per_hr", 0.0))
        sum_jpcu += float(bp.get("jobs_per_cu_est", 0.0))
        if bp.get("eta_sec") is not None:
            max_eta = max(max_eta or 0.0, float(bp["eta_sec"]))
        cc = lv.get("concurrency") or {}
        tot_k += int(cc.get("current_k", 0))
        tot_w += int(cc.get("active_workers", 0))

    ws_matrix, recent_synced = _summarize_workstream_matrix(merged_procs)

    live: dict[str, Any] = {
        "updated_utc": cu_ledger.utc_now(),
        "batch_name": ", ".join(f"{sn}:{lv.get('batch_name','')}" for sn, lv in live_map.items()) if live_map else "",
        "concurrency": {"current_k": tot_k, "active_workers": tot_w},
        "batch_progress": {
            "total": tot_total, "completed": tot_done, "failed": tot_fail,
            "running": tot_run, "pending": tot_pend,
            "jobs_per_hr": round(sum_jph, 2), "jobs_per_cu_est": round(sum_jpcu, 2),
            "eta_sec": max_eta,
        },
        "active_processes": merged_procs,
    }

    snaps = ledger.get("snapshots", [])
    init_bal = float(ledger.get("initial_balance_cu", 1022.94))
    cu_series = []
    step_s = max(1, len(snaps) // 60)
    for s in snaps[::step_s]:
        cu_series.append({
            "t": s.get("timestamp", "")[-9:-1],
            "spent": round(max(0.0, init_bal - float(s.get("balance_cu", init_bal))), 3),
            "rate": float(s.get("usage_rate_cu_per_hr", 0.0)),
        })
    if snaps and (not cu_series or cu_series[-1]["t"] != snaps[-1].get("timestamp", "")[-9:-1]):
        cu_series.append({
            "t": snaps[-1].get("timestamp", "")[-9:-1],
            "spent": round(max(0.0, init_bal - float(snaps[-1].get("balance_cu", init_bal))), 3),
            "rate": float(snaps[-1].get("usage_rate_cu_per_hr", 0.0)),
        })

    now_ep = time.time()
    runtimes = []
    sm_active_rate = 0.0
    sm_active_count = 0
    for s in ledger.get("sessions", []):
        sn = s.get("session_name")
        is_active = s.get("status") == "ACTIVE"
        lv_s = live_map.get(sn) if is_active else None
        rate_s = float(s.get("observed_rate_cu_per_hr") or cu_ledger.default_rate_for_gpu(s.get("gpu_type", "")))
        if is_active:
            sm_active_count += 1
            sm_active_rate += rate_s
            hrs_s = max(0.0, (now_ep - float(s.get("start_epoch", now_ep))) / 3600.0)
            spent_s = round(hrs_s * rate_s, 3)
        else:
            spent_s = round(float(s.get("spent_cu") or 0.0), 3)
        card = {
            "session_name": sn,
            "gpu_tier": s.get("gpu_type"),
            "status": s.get("status"),
            "started_at": s.get("started_at"),
            "stopped_at": s.get("stopped_at"),
            "rate_cu_hr": round(rate_s, 2),
            "spent_cu": spent_s,
            "hw_info": s.get("hw_info", {}),
            "live_gpu": lv_s.get("gpu") if lv_s else None,
            "live_concurrency": lv_s.get("concurrency") if lv_s else None,
            "live_host": lv_s.get("host") if lv_s else None,
        }
        runtimes.append(card)
    runtimes = [r for r in runtimes if r["status"] == "ACTIVE"] + [r for r in reversed(runtimes) if r["status"] != "ACTIVE"]

    return {
        "server_time_utc": cu_ledger.utc_now(),
        "poller": poller,
        "scheduler": sched,
        "lm_scheduler": lm_sched,
        "lm_hi_scheduler": lm_hi_sched,
        "phase1": phase1,
        "cu": {
            "initial_balance": ledger.get("initial_balance_cu", 1022.94),
            "current_balance": ledger.get("current_balance_cu", 1022.94),
            "spent": ledger.get("cumulative_spent_cu", 0.0),
            "authorized_total": ledger.get("authorized_total_cu", 500.0),
            "primary_cap": ledger.get("primary_training_cu", 450.0),
            "elastic_buffer": ledger.get("elastic_buffer_cu", 50.0),
            "remaining_primary": ledger.get("remaining_primary_cu", 450.0),
            "remaining_total": ledger.get("remaining_authorized_cu", 500.0),
            "rate_cu_hr": round(sm_active_rate, 2),
            "account_rate_cu_hr": ledger.get("current_rate_cu_per_hr", 0.0),
            "active_assignments": sm_active_count,
            "account_active_assignments": ledger.get("active_assignments", 0),
            "workstream_cu": ledger.get("workstream_cu", {}),
            "series": cu_series,
        },
        "runtimes": runtimes,
        "live": live,
        "gpu_history": gpu_hist,
        "loss_curves": loss_curves,
        "concurrency_benchmarks": ledger.get("concurrency_benchmarks", []),
        "workstream_matrix": ws_matrix,
        "recent_synced": recent_synced,
        "val_selections": {
            k: {
                "best_val": v.get("best_val_metric"),
                "metric": v.get("val_metric_name"),
                "params": v.get("selected_params"),
                "n_candidates": v.get("n_candidates"),
                "zero_leakage": v.get("zero_test_leakage_verified"),
            }
            for k, v in val_sels.items()
        },
    }


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Shrinkmax ICML · Colab 实时训练监控面板</title>
<style>
  :root {
    --bg: #0b1020; --card: #121932; --border: #233058; --text: #e6ecf8;
    --muted: #8b9cc4; --accent: #5eead4; --blue: #60a5fa; --amber: #fbbf24;
    --green: #4ade80; --red: #f87171; --purple: #c084fc;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif; font-size: 13px; line-height: 1.45; padding: 16px; }
  .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
  .title { font-size: 20px; font-weight: 700; letter-spacing: .3px; }
  .title span { color: var(--accent); }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1a2444; border: 1px solid var(--border); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.warn { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
  .dot.err { background: var(--red); box-shadow: 0 0 8px var(--red); }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin-bottom: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .6px; color: var(--muted); margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }
  .kpi { font-size: 24px; font-weight: 700; color: #fff; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-bg { width: 100%; height: 10px; background: #1b2547; border-radius: 6px; overflow: hidden; margin-top: 8px; position: relative; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--blue)); transition: width .4s ease; }
  .bar-fill.warn { background: linear-gradient(90deg, var(--amber), var(--red)); }
  .bar-mark { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--amber); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid #1d284a; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  tr:hover td { background: rgba(94, 234, 212, 0.04); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .tag { display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 600; }
  .tag-run { background: rgba(74, 222, 128, .15); color: var(--green); }
  .tag-ws { background: rgba(96, 165, 250, .15); color: var(--blue); }
  .tag-ok { background: rgba(94, 234, 212, .15); color: var(--accent); }
  .tag-stop { background: rgba(148, 163, 184, .15); color: var(--muted); }
  .svg-box { width: 100%; height: 220px; background: #0d1428; border-radius: 8px; border: 1px solid #1e2a4d; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; font-size: 11px; color: var(--muted); }
  .leg-item { display: inline-flex; align-items: center; gap: 5px; }
  .leg-swatch { width: 10px; height: 3px; border-radius: 2px; }
  .rt-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
  .rt-stat { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
  .rt-cell { background: #0d1428; border: 1px solid #1e2a4d; border-radius: 7px; padding: 8px; }
  .rt-cell .lbl { font-size: 11px; color: var(--muted); }
  .rt-cell .val { font-size: 15px; font-weight: 700; margin-top: 2px; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title"><span>Shrinkmax</span> ICML · Colab 实时训练监控面板</div>
      <div class="sub" id="subtitle">加载中...</div>
    </div>
    <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
      <span class="pill"><span class="dot" id="sched-dot"></span>TSF: <b id="sched-status">-</b> (<span id="sched-wave">-</span>)</span>
      <span class="pill"><span class="dot" id="lm-dot"></span>LM-L4: <b id="lm-status">-</b> (<span id="lm-stage">-</span>)</span>
      <span class="pill"><span class="dot" id="lmhi-dot"></span>LM-HI: <b id="lmhi-status">-</b> (<span id="lmhi-stage">-</span>)</span>
      <span class="pill">自动刷新: <b>5s</b> · <span id="sync-time" class="mono">--:--:--</span></span>
    </div>
  </div>

  <!-- Top KPI Row -->
  <div class="grid-4">
    <div class="card">
      <h2>本轮 500 CU 独立预算 <span id="cu-pct" class="mono">0%</span></h2>
      <div class="kpi"><span id="cu-spent">0.00</span> <span style="font-size:14px;color:var(--muted)">/ 500 CU</span></div>
      <div class="bar-bg">
        <div class="bar-fill" id="cu-bar" style="width:0%"></div>
        <div class="bar-mark" style="left:90%" title="450 CU 主训练上限"></div>
      </div>
      <div class="sub">账户余额 <b id="cu-bal">-</b> CU · 主训练余量 <b id="cu-rem-pri">-</b> CU · 弹性 50 CU</div>
    </div>
    <div class="card">
      <h2>实时消耗速率 & 预计可用</h2>
      <div class="kpi"><span id="cu-rate">0.00</span> <span style="font-size:14px;color:var(--muted)">CU/hr</span></div>
      <div class="sub">活跃 Runtime: <b id="active-rt">0</b> · 按当前费率剩余主训练约 <b id="cu-eta-hrs">-</b> 小时</div>
    </div>
    <div class="card">
      <h2>当前批次进度 & 吞吐</h2>
      <div class="kpi"><span id="batch-done">0</span> <span style="font-size:14px;color:var(--muted)">/ <span id="batch-total">0</span></span></div>
      <div class="bar-bg"><div class="bar-fill" id="batch-bar" style="width:0%"></div></div>
      <div class="sub">吞吐 <b id="batch-jph">0</b> jobs/hr (<b id="batch-jpcu">0</b> jobs/CU) · 批次 ETA <b id="batch-eta">-</b></div>
    </div>
    <div class="card">
      <h2>单卡动态并发 & 失败监控</h2>
      <div class="kpi">K = <span id="cur-k">-</span> <span style="font-size:14px;color:var(--muted)">(活跃 <span id="active-w">0</span>)</span></div>
      <div class="sub">批次失败数: <b id="batch-fail">0</b> · 遥测同步: <b id="tel-status">-</b></div>
    </div>
  </div>

  <!-- Colab Runtimes -->
  <div class="card" style="margin-bottom:14px;">
    <h2>Colab Runtime 实时硬件遥测 (GPU 利用率 / 显存 / 温度 / 功耗)</h2>
    <div class="rt-grid" id="runtimes-box"></div>
  </div>

  <!-- Active Processes Table -->
  <div class="card" style="margin-bottom:14px;">
    <h2>活跃并发训练进程 (实时进度 · Loss · 吞吐 · ETA)</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Session</th><th>Run ID</th><th>工作流</th><th>类型</th><th>进度</th><th>Step / Epoch</th><th>最新 Loss</th><th>吞吐</th><th>已运行</th><th>ETA</th>
          </tr>
        </thead>
        <tbody id="proc-tbody"></tbody>
      </table>
    </div>
  </div>

  <!-- Loss Curve + CU Spend Chart -->
  <div class="grid-2">
    <div class="card">
      <h2>实时训练 Loss 曲线 (多进程叠加)</h2>
      <svg class="svg-box" id="loss-svg" viewBox="0 0 600 220"></svg>
      <div class="legend" id="loss-legend"></div>
    </div>
    <div class="card">
      <h2>本轮 CU 累计消耗趋势 & GPU 利用率轨迹</h2>
      <svg class="svg-box" id="cu-svg" viewBox="0 0 600 220"></svg>
      <div class="legend" id="cu-legend">
        <span class="leg-item"><span class="leg-swatch" style="background:#5eead4"></span>累计 CU 消耗</span>
        <span class="leg-item"><span class="leg-swatch" style="background:#60a5fa"></span>GPU SM 利用率 (%)</span>
      </div>
    </div>
  </div>

  <!-- Workstream Matrix -->
  <div class="card" style="margin-bottom:14px;">
    <h2>ICML 实验任务矩阵进度 (WS1 – WS8)</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr><th>工作流</th><th>实验任务说明</th><th>本地复用</th><th>Colab 已完成</th><th>运行中</th><th>总进度</th><th style="width:160px">进度条</th></tr>
        </thead>
        <tbody id="ws-tbody"></tbody>
      </table>
    </div>
  </div>

  <!-- Val Selections + Recent Completed -->
  <div class="grid-2">
    <div class="card">
      <h2>WS3 零测试泄露验证集超参锁定 (Zero Test Leakage)</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>调参组</th><th>候选数</th><th>验证指标</th><th>锁定参数</th></tr></thead>
          <tbody id="val-tbody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>最近完成并已同步到本地的训练任务</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Run ID</th><th>WS</th><th>Val 指标</th><th>耗时</th><th>并发 K</th></tr></thead>
          <tbody id="done-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>

<script>
const COLORS = ['#5eead4','#60a5fa','#fbbf24','#c084fc','#4ade80','#f87171','#38bdf8','#fb923c'];

function fmtSec(s) {
  if (s === null || s === undefined || isNaN(s)) return '-';
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}
function fmtNum(v, d=4) {
  if (v === null || v === undefined || isNaN(v)) return '-';
  const a = Math.abs(v);
  if (a > 0 && a < 1e-3) return v.toExponential(2);
  return Number(v).toFixed(d);
}

function renderLossSVG(lossCurves) {
  const svg = document.getElementById('loss-svg');
  const leg = document.getElementById('loss-legend');
  const entries = Object.entries(lossCurves || {}).filter(([,pts]) => pts && pts.length >= 2).slice(-8);
  if (!entries.length) {
    svg.innerHTML = `<text x="300" y="115" fill="#8b9cc4" text-anchor="middle" font-size="13">等待活跃训练进程上报 Loss 数据点...</text>`;
    leg.innerHTML = '';
    return;
  }
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const [, pts] of entries) {
    for (const p of pts) {
      if (p[0] < minX) minX = p[0];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[1] > maxY) maxY = p[1];
    }
  }
  if (maxX <= minX) maxX = minX + 1;
  if (maxY <= minY) maxY = minY + 1e-4;
  const padL = 54, padR = 16, padT = 16, padB = 28, W = 600, H = 220;
  const sx = x => padL + (x - minX) / (maxX - minX) * (W - padL - padR);
  const sy = y => H - padB - (y - minY) / (maxY - minY) * (H - padT - padB);

  let html = '';
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (maxY - minY) * i / 4;
    const yp = sy(yv);
    html += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="#1c2748" stroke-dasharray="3,3"/>`;
    html += `<text x="${padL-6}" y="${yp+4}" fill="#8b9cc4" text-anchor="end" font-size="10">${fmtNum(yv, 3)}</text>`;
  }
  html += `<text x="${padL}" y="${H-8}" fill="#8b9cc4" font-size="10">step ${minX}</text>`;
  html += `<text x="${W-padR}" y="${H-8}" fill="#8b9cc4" text-anchor="end" font-size="10">step ${maxX}</text>`;

  let legHtml = '';
  entries.forEach(([rid, pts], idx) => {
    const c = COLORS[idx % COLORS.length];
    const d = pts.map((p, i) => `${i===0?'M':'L'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
    html += `<path d="${d}" fill="none" stroke="${c}" stroke-width="2" opacity="0.92"/>`;
    const last = pts[pts.length - 1];
    html += `<circle cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="3" fill="${c}"/>`;
    legHtml += `<span class="leg-item"><span class="leg-swatch" style="background:${c}"></span>${rid.slice(0,32)} (${fmtNum(last[1],3)})</span>`;
  });
  svg.innerHTML = html;
  leg.innerHTML = legHtml;
}

function renderCuGpuSVG(cuSeries, gpuHist) {
  const svg = document.getElementById('cu-svg');
  const padL = 48, padR = 42, padT = 16, padB = 28, W = 600, H = 220;
  let html = '';
  for (let i = 0; i <= 4; i++) {
    const yp = padT + (H - padT - padB) * i / 4;
    html += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="#1c2748" stroke-dasharray="3,3"/>`;
  }
  if (cuSeries && cuSeries.length >= 2) {
    const maxCu = Math.max(5, ...cuSeries.map(d => d.spent)) * 1.15;
    const d = cuSeries.map((pt, i) => {
      const x = padL + (i / (cuSeries.length - 1)) * (W - padL - padR);
      const y = H - padB - (pt.spent / maxCu) * (H - padT - padB);
      return `${i===0?'M':'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    html += `<path d="${d}" fill="none" stroke="#5eead4" stroke-width="2.2"/>`;
    html += `<text x="${padL-6}" y="${padT+8}" fill="#5eead4" text-anchor="end" font-size="10">${maxCu.toFixed(1)} CU</text>`;
    html += `<text x="${padL-6}" y="${H-padB+4}" fill="#5eead4" text-anchor="end" font-size="10">0</text>`;
  }
  if (gpuHist && gpuHist.length >= 2) {
    const d2 = gpuHist.map((pt, i) => {
      const x = padL + (i / (gpuHist.length - 1)) * (W - padL - padR);
      const y = H - padB - (Math.min(100, pt.util || 0) / 100.0) * (H - padT - padB);
      return `${i===0?'M':'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    html += `<path d="${d2}" fill="none" stroke="#60a5fa" stroke-width="1.8" opacity="0.85"/>`;
    html += `<text x="${W-padR+6}" y="${padT+8}" fill="#60a5fa" font-size="10">100%</text>`;
    html += `<text x="${W-padR+6}" y="${H-padB+4}" fill="#60a5fa" font-size="10">0%</text>`;
  }
  if (!html.includes('<path')) {
    html += `<text x="300" y="115" fill="#8b9cc4" text-anchor="middle" font-size="13">等待采样点积累...</text>`;
  }
  svg.innerHTML = html;
}

async function refresh() {
  try {
    const res = await fetch('/api/state', {cache:'no-store'});
    const s = await res.json();

    document.getElementById('sync-time').textContent = (s.server_time_utc || '').slice(11, 19) + 'Z';
    document.getElementById('subtitle').textContent = `项目: /home/caowenbo/workplace/a-Diffmax · 独立 tmux 调度器 (shrinkmax-train) · 严格 500 CU 预算守卫`;

    const st = (s.scheduler && s.scheduler.status) || 'IDLE';
    document.getElementById('sched-status').textContent = st;
    document.getElementById('sched-wave').textContent = (s.scheduler && s.scheduler.current_wave) || '-';
    const dot = document.getElementById('sched-dot');
    dot.className = 'dot' + (st === 'ERROR' ? ' err' : (st === 'RUNNING' ? '' : ' warn'));

    const lmSt = (s.lm_scheduler && s.lm_scheduler.status) || 'IDLE';
    document.getElementById('lm-status').textContent = lmSt;
    document.getElementById('lm-stage').textContent = (s.lm_scheduler && s.lm_scheduler.current_stage) || '-';
    const lmDot = document.getElementById('lm-dot');
    lmDot.className = 'dot' + (lmSt === 'ERROR' ? ' err' : (lmSt === 'RUNNING' ? '' : ' warn'));

    const lmhiSt = (s.lm_hi_scheduler && s.lm_hi_scheduler.status) || 'IDLE';
    document.getElementById('lmhi-status').textContent = lmhiSt;
    document.getElementById('lmhi-stage').textContent = (s.lm_hi_scheduler && s.lm_hi_scheduler.current_stage) || '-';
    const lmhiDot = document.getElementById('lmhi-dot');
    lmhiDot.className = 'dot' + (lmhiSt === 'ERROR' ? ' err' : (lmhiSt === 'RUNNING' ? '' : ' warn'));

    const cu = s.cu || {};
    const spent = Number(cu.spent || 0);
    const pct = Math.min(100, spent / 500.0 * 100);
    document.getElementById('cu-spent').textContent = spent.toFixed(2);
    document.getElementById('cu-pct').textContent = pct.toFixed(1) + '%';
    document.getElementById('cu-bal').textContent = Number(cu.current_balance || 0).toFixed(2);
    document.getElementById('cu-rem-pri').textContent = Number(cu.remaining_primary || 0).toFixed(2);
    const cuBar = document.getElementById('cu-bar');
    cuBar.style.width = pct.toFixed(1) + '%';
    cuBar.className = 'bar-fill' + (spent >= 420 ? ' warn' : '');

    const rate = Number(cu.rate_cu_hr || 0);
    document.getElementById('cu-rate').textContent = rate.toFixed(2);
    document.getElementById('active-rt').textContent = cu.active_assignments || 0;
    document.getElementById('cu-eta-hrs').textContent = rate > 0.05 ? (Math.max(0, Number(cu.remaining_primary || 0)) / rate).toFixed(1) : '∞';

    const bp = (s.live && s.live.batch_progress) || {};
    document.getElementById('batch-done').textContent = bp.completed || 0;
    document.getElementById('batch-total').textContent = bp.total || 0;
    document.getElementById('batch-bar').style.width = (bp.total ? (100 * (bp.completed || 0) / bp.total).toFixed(1) : 0) + '%';
    document.getElementById('batch-jph').textContent = bp.jobs_per_hr || 0;
    document.getElementById('batch-jpcu').textContent = bp.jobs_per_cu_est || 0;
    document.getElementById('batch-eta').textContent = fmtSec(bp.eta_sec);
    document.getElementById('batch-fail').textContent = bp.failed || 0;

    const cc = (s.live && s.live.concurrency) || {};
    document.getElementById('cur-k').textContent = cc.current_k || '-';
    document.getElementById('active-w').textContent = cc.active_workers || 0;
    document.getElementById('tel-status').textContent = s.poller && s.poller.last_download_ok ? `正常 (${(s.poller.last_download_utc||'').slice(11,19)}Z)` : (s.poller && s.poller.last_download_err ? '等待批次写入' : '待命');

    // Runtimes
    const rtBox = document.getElementById('runtimes-box');
    const rts = s.runtimes || [];
    rtBox.innerHTML = rts.length ? rts.map(rt => {
      const g = rt.live_gpu || {};
      const hw = rt.hw_info || {};
      const gpuName = g.gpu_name || hw.gpu_name || rt.gpu_tier || '-';
      const vUsed = g.vram_used_gib !== undefined ? g.vram_used_gib.toFixed(2) : '-';
      const vTot = g.vram_total_gib !== undefined ? g.vram_total_gib.toFixed(1) : (hw.vram_gib || '-');
      const vPct = g.vram_frac !== undefined ? (g.vram_frac * 100).toFixed(1) + '%' : '-';
      const pwr = g.power_draw_w !== null && g.power_draw_w !== undefined ? `${g.power_draw_w.toFixed(0)}/${(g.power_limit_w||0).toFixed(0)} W` : '-';
      const temp = g.temperature_c !== null && g.temperature_c !== undefined ? `${g.temperature_c.toFixed(0)} °C` : '-';
      return `<div style="background:#0e152b;border:1px solid var(--border);border-radius:8px;padding:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <div><b>${rt.session_name}</b> · <span style="color:var(--accent)">${gpuName}</span></div>
          <span class="tag ${rt.status==='ACTIVE'?'tag-run':'tag-stop'}">${rt.status}</span>
        </div>
        <div class="sub">费率 ${Number(rt.rate_cu_hr||0).toFixed(2)} CU/hr · 本会话消耗 ${Number(rt.spent_cu||0).toFixed(2)} CU · CPU ${hw.cpu_count||'-'}核 / RAM ${hw.ram_gib||'-'} GiB</div>
        <div class="rt-stat">
          <div class="rt-cell"><div class="lbl">GPU 利用率</div><div class="val" style="color:var(--green)">${g.gpu_util_pct !== undefined ? g.gpu_util_pct.toFixed(0)+'%' : '-'}</div></div>
          <div class="rt-cell"><div class="lbl">显存占用</div><div class="val" style="color:var(--blue)">${vUsed}/${vTot} GiB <span style="font-size:11px;color:var(--muted)">(${vPct})</span></div></div>
          <div class="rt-cell"><div class="lbl">温度 / 功耗</div><div class="val" style="color:var(--amber)">${temp} · ${pwr}</div></div>
        </div>
      </div>`;
    }).join('') : `<div class="sub">暂无 Runtime 记录</div>`;

    // Active processes
    const procs = (s.live && s.live.active_processes) || [];
    document.getElementById('proc-tbody').innerHTML = procs.length ? procs.map(p => `
      <tr>
        <td><span class="tag tag-ok">${p.session_name||'-'}</span></td>
        <td class="mono">${p.run_id}</td>
        <td><span class="tag tag-ws">${p.workstream||'-'}</span></td>
        <td>${p.kind}</td>
        <td>
          <div style="display:flex;align-items:center;gap:6px;">
            <div class="bar-bg" style="width:90px;margin:0;height:7px;"><div class="bar-fill" style="width:${p.progress_pct||0}%"></div></div>
            <span class="mono">${(p.progress_pct||0).toFixed(1)}%</span>
          </div>
        </td>
        <td class="mono">${p.step||0} / ${p.total_steps||'?'}</td>
        <td class="mono">${fmtNum(p.latest_loss, 4)}</td>
        <td class="mono">${p.throughput ? p.throughput + ' ' + (p.throughput_unit||'') : '-'}</td>
        <td class="mono">${fmtSec(p.wall_sec)}</td>
        <td class="mono">${fmtSec(p.eta_sec)}</td>
      </tr>
    `).join('') : `<tr><td colspan="10" style="color:var(--muted);text-align:center;padding:14px;">当前无活跃子进程（或正在批次同步/切换中）</td></tr>`;

    // Charts
    renderLossSVG(s.loss_curves);
    renderCuGpuSVG(cu.series, s.gpu_history);

    // Workstream matrix
    document.getElementById('ws-tbody').innerHTML = (s.workstream_matrix || []).map(r => `
      <tr>
        <td><span class="tag tag-ws">${r.ws}</span></td>
        <td>${r.desc}</td>
        <td class="mono">${r.reused_local}</td>
        <td class="mono" style="color:var(--green)">${r.colab_done}</td>
        <td class="mono" style="color:var(--amber)">${r.running}</td>
        <td class="mono">${r.reused_local + r.colab_done} / ${r.total} (${r.pct}%)</td>
        <td><div class="bar-bg" style="margin:0;height:8px;"><div class="bar-fill" style="width:${r.pct}%"></div></div></td>
      </tr>
    `).join('');

    // Val selections
    const vs = Object.entries(s.val_selections || {});
    document.getElementById('val-tbody').innerHTML = vs.length ? vs.map(([k, v]) => `
      <tr>
        <td class="mono">${k}</td>
        <td class="mono">${v.n_candidates}</td>
        <td class="mono">${v.metric}: <b>${fmtNum(v.best_val, 4)}</b></td>
        <td class="mono">${JSON.stringify(v.params)}</td>
      </tr>
    `).join('') : `<tr><td colspan="4" style="color:var(--muted)">暂无锁定记录</td></tr>`;

    // Recent done
    const rec = s.recent_synced || [];
    document.getElementById('done-tbody').innerHTML = rec.length ? rec.slice(0, 12).map(r => `
      <tr>
        <td class="mono">${r.run_id}</td>
        <td><span class="tag tag-ok">${r.workstream}</span></td>
        <td class="mono">${fmtNum(r.val, 4)}</td>
        <td class="mono">${fmtSec(r.wall_sec)}</td>
        <td class="mono">K=${r.k||'-'}</td>
      </tr>
    `).join('') : `<tr><td colspan="5" style="color:var(--muted)">暂无完成记录</td></tr>`;
  } catch (e) {
    console.error(e);
  }
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet access logs

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            self._send(200, DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path.startswith("/api/state"):
            payload = json.dumps(build_dashboard_state(), ensure_ascii=False).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
        elif self.path.startswith("/api/health"):
            self._send(200, b'{"ok":true}', "application/json")
        else:
            self._send(404, b"Not Found", "text/plain")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--tel_interval", type=int, default=20)
    p.add_argument("--usage_interval", type=int, default=90)
    args = p.parse_args()

    t = threading.Thread(
        target=_background_poller,
        args=(args.tel_interval, args.usage_interval),
        daemon=True,
    )
    t.start()

    srv = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"[DASHBOARD] Listening on http://{args.host}:{args.port} (hostname={socket.gethostname()})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
