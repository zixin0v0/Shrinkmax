"""Phase I Colab GPU Acquisition, Workspace Staging, Remote Exec, and Fault-Tolerant Sync."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import fcntl
import gzip
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TSLIB_ROOT = REPO_ROOT.parent / "Time-Series-Library-shrinkmax"
ICML_DIR = REPO_ROOT / "icml_colab"
STATUS_FILE = ICML_DIR / "phase1_status.json"
BUNDLE_PATH = ICML_DIR / "workspace_bundle.tar.gz"

sys.path.insert(0, str(ICML_DIR))
import cu_ledger  # noqa: E402


def colab_cmd(
    args: list[str],
    timeout: int = 300,
    check: bool = True,
    input_text: str | None = None,
    retries: int = 3,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    cmd = ["colab", "--auth=adc", *args]
    run_env = None
    if env_overrides:
        run_env = dict(os.environ)
        run_env.update(env_overrides)
    proc = None
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=run_env,
            )
        except subprocess.TimeoutExpired as te:
            proc = subprocess.CompletedProcess(
                cmd, returncode=124,
                stdout=(te.stdout.decode(errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")),
                stderr=f"TimeoutExpired after {timeout}s",
            )
            if check:
                if attempt < retries and args and args[0] != "new":
                    time.sleep(3 * attempt)
                    continue
                raise RuntimeError(f"Command timed out ({timeout}s): {' '.join(cmd)}")
            return proc
        if proc.returncode == 0:
            return proc
        err_blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
        # Retry only on transient ADC / network errors (not on explicit GPU quota 400 or remote python crash)
        transient = any(tok in err_blob for tok in ("No valid default credentials", "Connection", "EOF", "Timeout", "500", "502", "503", "504", "429"))
        if transient and attempt < retries and (not args or args[0] != "new"):
            time.sleep(3 * attempt)
            continue
        break
    assert proc is not None
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
    return proc


def build_workspace_bundle(include_tsf_data: bool = True) -> Path:
    """Create a lean reproducible tarball of a-Diffmax + Time-Series-Library-shrinkmax."""
    ICML_DIR.mkdir(parents=True, exist_ok=True)
    tmp_tar = BUNDLE_PATH.with_suffix(".tmp.tar.gz")

    def _add_path(tf: tarfile.TarFile, src: Path, arcname: str) -> None:
        if not src.exists():
            return
        if src.is_file():
            tf.add(src, arcname=arcname)
            return
        for p in sorted(src.rglob("*")):
            if p.is_dir():
                continue
            if any(part in ("__pycache__", ".git", ".venv", ".pytest_cache", "checkpoints", "checkpoints_default", "logs", "node_modules", "data", "results") for part in p.parts):
                continue
            if p.suffix in (".pyc", ".pt", ".pth", ".bin", ".log", ".tmp", ".zip", ".png", ".pdf"):
                continue
            rel = p.relative_to(src)
            tf.add(p, arcname=f"{arcname}/{rel}")

    with tarfile.open(tmp_tar, "w:gz") as tf:
        _add_path(tf, REPO_ROOT / "pyproject.toml", "a-Diffmax/pyproject.toml")
        _add_path(tf, REPO_ROOT / "README.md", "a-Diffmax/README.md")
        _add_path(tf, REPO_ROOT / "src", "a-Diffmax/src")
        _add_path(tf, REPO_ROOT / "reproduction" / "algorithmic", "a-Diffmax/reproduction/algorithmic")
        _add_path(tf, REPO_ROOT / "reproduction" / "lm", "a-Diffmax/reproduction/lm")
        _add_path(tf, REPO_ROOT / "reproduction" / "forecasting", "a-Diffmax/reproduction/forecasting")
        for py in ICML_DIR.glob("*.py"):
            tf.add(py, arcname=f"a-Diffmax/icml_colab/{py.name}")

        if TSLIB_ROOT.exists():
            for sub in ("run.py", "data_provider", "exp", "layers", "models", "utils"):
                _add_path(tf, TSLIB_ROOT / sub, f"Time-Series-Library-shrinkmax/{sub}")
            if include_tsf_data:
                for ds_rel in (
                    "dataset/ETT-small/ETTh1.csv",
                    "dataset/ETT-small/ETTh2.csv",
                ):
                    ds_file = TSLIB_ROOT / ds_rel
                    if ds_file.exists():
                        tf.add(ds_file, arcname=f"Time-Series-Library-shrinkmax/{ds_rel}")

    tmp_tar.replace(BUNDLE_PATH)
    size_mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    print(f"[STAGE] Built workspace bundle: {BUNDLE_PATH} ({size_mb:.2f} MB)", flush=True)
    return BUNDLE_PATH


def classify_acquire_error(err_text: str, rc: int) -> str:
    """Order-safe Colab allocation error classifier (aligned with NIPS27-RL colab_runner.py).

    Checks 503/stockout and concurrency/quota BEFORE auth so HTTP 503 HTML / --logtostderr
    timestamps or request IDs containing '401'/'403' never misclassify as AUTH_OR_ENTITLEMENT_ERROR.
    """
    low = err_text.lower()
    if rc == 124 or any(
        tok in low
        for tok in (
            "http 503", "<b>503.</b>", "unavailable", "stockout", "no backend",
            "capacity", "cannot assign", "failed to assign", "temporarily",
            "timeout", "connection", "http 502", "http 500", "http 429",
        )
    ):
        return "CAPACITY_STOCKOUT_OR_503"
    if any(
        tok in low
        for tok in (
            "too many", "concurrent", "quota", "assignment limit",
            "maximum number of", "insufficient compute", "compute units",
            "limit exceeded", "resource_exhausted",
        )
    ):
        return "ACCOUNT_CONCURRENCY_OR_CU_LIMIT"
    if any(tok in low for tok in ("http 400", "not available for your", "invalid accelerator")):
        return "TIER_UNSUPPORTED_OR_400"
    if re.search(r"\b(http\s+40[13]|status[=: ]+40[13])\b", low) or any(
        tok in low
        for tok in ("unauthorized", "forbidden", "invalid_grant", "missing scope", "unauthenticated", "no valid default credentials")
    ):
        return "AUTH_OR_ENTITLEMENT_ERROR"
    if "503" in low:
        return "CAPACITY_STOCKOUT_OR_503"
    return "UNKNOWN_ERROR"


def _write_acquire_status(session_name: str, payload: dict[str, Any]) -> None:
    p = ICML_DIR / f"acquire_{session_name}.status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(p)


def acquire_gpu_session(
    session_name: str,
    gpu_preference: list[str],
    high_mem: bool = False,
    max_rounds: int = 12,
    backoff_schedule: tuple[int, ...] = (60, 120, 180, 300, 300),
) -> tuple[str, dict[str, Any]]:
    """Acquire a Colab GPU runtime using NIPS27-RL fast-fail query pattern:
    `COLAB_CLI_ASSIGN_RETRIES=0` + `--logtostderr`, order-safe error classification,
    atomic `acquire_<session>.status.json`, and compliant jittered exponential backoff."""
    allowed, led = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=True)
    if not allowed:
        raise RuntimeError(f"Budget guard refused new session: spent={led['cumulative_spent_cu']} / 500 CU")

    # Check if session already exists and is alive
    sess_out = colab_cmd(["sessions"], check=False).stdout
    if f"[{session_name}]" in sess_out:
        print(f"[ACQUIRE] Session '{session_name}' already active on server.", flush=True)
        hw = probe_remote_hw(session_name)
        _write_acquire_status(session_name, {
            "status": "ACQUIRED_EXISTING",
            "session": session_name,
            "hardware": hw.get("gpu_name", gpu_preference[0]),
            "timestamp": cu_ledger.utc_now(),
            "cu_balance": led.get("current_balance_cu"),
        })
        return hw.get("gpu_name", gpu_preference[0]), hw

    last_err = ""
    last_err_cls = "UNKNOWN_ERROR"
    unsupported_tiers: set[str] = set()
    for rnd in range(1, max_rounds + 1):
        # Re-check if session appeared in server listing
        sess_out = colab_cmd(["sessions"], check=False).stdout
        if f"[{session_name}]" in sess_out:
            hw = probe_remote_hw(session_name)
            return hw.get("gpu_name", gpu_preference[0]), hw

        for gpu in gpu_preference:
            if gpu in unsupported_tiers:
                continue
            variants = [["--high-mem"], []] if (high_mem and gpu in ("A100", "T4")) else [[]]
            for extra in variants:
                pre_rate = float(cu_ledger.query_colab_usage(retries=2).get("usage_rate_cu_per_hr", 0.0))
                args = ["--logtostderr", "new", "-s", session_name, "--gpu", gpu, *extra]
                print(f"[{cu_ledger.utc_now()}] [acquire] attempt={rnd} session={session_name} tier={gpu} {extra}", flush=True)
                proc = colab_cmd(
                    args,
                    timeout=120,
                    check=False,
                    retries=1,
                    env_overrides={"COLAB_CLI_ASSIGN_RETRIES": "0"},
                )
                if proc.returncode == 0:
                    time.sleep(3)
                    hw = probe_remote_hw(session_name)
                    time.sleep(5)
                    led_after = cu_ledger.log_session_start(session_name, gpu, hw, pre_start_rate=pre_rate)
                    _write_acquire_status(session_name, {
                        "status": "ACQUIRED",
                        "session": session_name,
                        "hardware": hw.get("gpu_name", gpu),
                        "tier": gpu,
                        "attempts": rnd,
                        "timestamp": cu_ledger.utc_now(),
                        "cu_balance": led_after.get("current_balance_cu"),
                        "account_usage_rate_per_hr": led_after.get("current_rate_cu_per_hr"),
                        "shrinkmax_spent_cu": led_after.get("cumulative_spent_cu"),
                    })
                    print(f"[ACQUIRE] Acquired {gpu} {extra}: {hw}", flush=True)
                    return gpu, hw
                last_err = (proc.stdout + "\n" + proc.stderr).strip()
                err_cls = classify_acquire_error(last_err, proc.returncode)
                last_err_cls = err_cls
                print(f"[{cu_ledger.utc_now()}] [acquire] failed tier={gpu} class={err_cls} (rc={proc.returncode}): {last_err[-500:]}", flush=True)
                if proc.returncode == 124:
                    colab_cmd(["stop", "-s", session_name], timeout=45, check=False, retries=1)
                if err_cls == "AUTH_OR_ENTITLEMENT_ERROR":
                    _write_acquire_status(session_name, {
                        "status": "AUTH_BLOCKED",
                        "session": session_name,
                        "error_class": err_cls,
                        "error": last_err[-800:],
                        "attempts": rnd,
                        "timestamp": cu_ledger.utc_now(),
                    })
                    raise RuntimeError(f"AUTH_OR_ENTITLEMENT_ERROR acquiring {gpu}: {last_err[-500:]}")
                if err_cls == "TIER_UNSUPPORTED_OR_400":
                    unsupported_tiers.add(gpu)
                    break
        if all(g in unsupported_tiers for g in gpu_preference):
            break
        if rnd < max_rounds:
            base_wait = backoff_schedule[min(rnd - 1, len(backoff_schedule) - 1)]
            wait_s = max(45, int(round(base_wait * random.uniform(0.85, 1.15))))
            next_at = dt.datetime.fromtimestamp(time.time() + wait_s, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            led_w = cu_ledger.record_snapshot(note=f"wait_backoff:{session_name}")
            _write_acquire_status(session_name, {
                "status": "WAITING",
                "session": session_name,
                "tiers": gpu_preference,
                "attempts": rnd,
                "last_error_class": last_err_cls,
                "last_error": last_err[-600:],
                "sleep_seconds": wait_s,
                "next_attempt_utc": next_at,
                "cu_balance": led_w.get("current_balance_cu"),
                "account_active_assignments": led_w.get("active_assignments"),
                "updated_at": cu_ledger.utc_now(),
            })
            print(f"[{cu_ledger.utc_now()}] [acquire] backing off {wait_s}s (next={next_at}, class={last_err_cls})", flush=True)
            time.sleep(wait_s)

    _write_acquire_status(session_name, {
        "status": "MAX_ATTEMPTS_EXCEEDED",
        "session": session_name,
        "error_class": last_err_cls,
        "error": last_err[-800:],
        "attempts": max_rounds,
        "timestamp": cu_ledger.utc_now(),
    })
    raise RuntimeError(f"Failed to acquire any GPU in {gpu_preference} after {max_rounds} rounds. Last error:\n{last_err[-800:]}")


def probe_remote_hw(session_name: str) -> dict[str, Any]:
    code = r"""
import json, os, platform, subprocess
gpu_name = "NONE"
vram_gib = 0.0
bf16_ok = True
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip().splitlines()[0]
    parts = [x.strip() for x in out.split(",")]
    gpu_name = parts[0]
    vram_gib = round(float(parts[1]) / 1024.0, 2)
    bf16_ok = "T4" not in gpu_name.upper()
except Exception:
    pass
mem_kb = 0
with open("/proc/meminfo") as f:
    for line in f:
        if line.startswith("MemTotal:"):
            mem_kb = int(line.split()[1])
            break
info = {
    "gpu_name": gpu_name,
    "vram_gib": vram_gib,
    "bf16_supported": bf16_ok,
    "cpu_count": os.cpu_count(),
    "ram_gib": round(mem_kb / (1024**2), 2),
    "python_version": platform.python_version(),
    "workspace_ready": os.path.isdir("/content/workplace/a-Diffmax/src/shrinkmax"),
    "tslib_ready": os.path.isfile("/content/workplace/Time-Series-Library-shrinkmax/dataset/ETT-small/ETTh2.csv"),
}
print("HW_JSON:" + json.dumps(info))
"""
    proc = colab_cmd(["exec", "-s", session_name, "--timeout", "40"], input_text=code, timeout=60, retries=3)
    for line in proc.stdout.splitlines():
        if line.startswith("HW_JSON:"):
            return json.loads(line[len("HW_JSON:"):])
    raise RuntimeError(f"Could not parse HW_JSON from probe output:\n{proc.stdout}\n{proc.stderr}")


def setup_remote_env(session_name: str, include_tsf_data: bool = True) -> dict[str, Any]:
    """Upload bundle, extract, install shrinkmax editable + light deps, verify Triton CUDA backend."""
    bundle = build_workspace_bundle(include_tsf_data=include_tsf_data)
    print(f"[SETUP] Uploading bundle to /content/workspace_bundle.tar.gz...", flush=True)
    colab_cmd(["upload", "-s", session_name, str(bundle), "/content/workspace_bundle.tar.gz"], timeout=600)

    setup_py = r"""
import json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

root = Path("/content/workplace")
root.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/workspace_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(root)

# Ensure output sync dirs exist
(root / "sync_out").mkdir(parents=True, exist_ok=True)
(root / "a-Diffmax" / "reproduction" / "algorithmic" / "checkpoints").mkdir(parents=True, exist_ok=True)
(root / "a-Diffmax" / "reproduction" / "forecasting" / "checkpoints").mkdir(parents=True, exist_ok=True)
(root / "a-Diffmax" / "reproduction" / "lm" / "checkpoints").mkdir(parents=True, exist_ok=True)

# Install shrinkmax editable + missing light deps cleanly
pkgs = ["einops", "tiktoken", "datasets", "scikit-learn", "pandas", "scipy"]
missing = []
for mod_name, pkg_name in [("einops","einops"),("tiktoken","tiktoken"),("datasets","datasets"),("sklearn","scikit-learn"),("pandas","pandas"),("scipy","scipy")]:
    try:
        __import__(mod_name)
    except ImportError:
        missing.append(pkg_name)

if missing:
    print("Installing missing packages:", missing, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", "/content/workplace/a-Diffmax"], check=True)

# Verify shrinkmax CUDA Triton backend in a fresh subprocess so editable install is active
verify_code = '''
import json, torch, shrinkmax
x = torch.randn(2, 4, 32, 32, device='cuda', requires_grad=True)
y = shrinkmax.shrinkmax(x, beta=0.5, alpha=1.5, h=0.5, is_causal=True)
y.sum().backward()
assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
print("VERIFY_JSON:" + json.dumps(shrinkmax.get_backend_info()))
'''
verify = subprocess.run(
    [sys.executable, "-c", verify_code],
    capture_output=True,
    text=True,
    check=True,
)
print(verify.stdout.strip(), flush=True)
"""
    proc = colab_cmd(["exec", "-s", session_name, "--timeout", "600"], input_text=setup_py, timeout=660)
    backend_info = {}
    for line in proc.stdout.splitlines():
        if line.startswith("VERIFY_JSON:"):
            backend_info = json.loads(line[len("VERIFY_JSON:"):])
    if not backend_info.get("triton_available"):
        raise RuntimeError(f"Remote Shrinkmax Triton verification failed!\n{proc.stdout}\n{proc.stderr}")
    print(f"[SETUP] Remote environment verified: {backend_info}", flush=True)
    return backend_info


def sync_results_from_remote(session_name: str, remote_rel_paths: list[str], local_extract_root: Path = REPO_ROOT) -> int:
    """Incrementally pack only NEW/changed remote paths (skipping already-synced .pt/.pth weights),
    split into <=35MB chunks if large so proxy TCP never drops, download with retry, and extract locally."""
    existing_ckpts: list[str] = []
    for r in remote_rel_paths:
        lp = local_extract_root / r
        if lp.is_dir():
            for f in lp.rglob("*"):
                if f.is_file() and f.suffix in (".pt", ".pth") and f.stat().st_size > 1024:
                    existing_ckpts.append(str(f.relative_to(local_extract_root)))

    pack_py = f"""
import glob, json, os, tarfile
from pathlib import Path

base = Path("/content/workplace/a-Diffmax")
rels = {json.dumps(remote_rel_paths)}
skip_set = set({json.dumps(existing_ckpts)})
out_tar = Path("/content/sync_bundle.tar.gz")
for old_p in glob.glob("/content/sync_part_*"):
    try:
        os.remove(old_p)
    except OSError:
        pass
count = 0
with tarfile.open(out_tar, "w:gz") as tf:
    for r in rels:
        p = base / r
        if not p.exists():
            continue
        if p.is_file():
            tf.add(p, arcname=r)
            count += 1
        else:
            for f in sorted(p.rglob("*")):
                if f.is_file() and not f.name.endswith(".tmp") and not f.name.startswith("resume_") and f.name != "completed.jsonl":
                    rel_s = str(f.relative_to(base))
                    if rel_s in skip_set:
                        continue
                    tf.add(f, arcname=rel_s)
                    count += 1
size_bytes = out_tar.stat().st_size if out_tar.exists() else 0
chunk_size = 4 * 1024 * 1024
parts = []
if count > 0 and size_bytes > chunk_size:
    with out_tar.open("rb") as rf:
        idx = 0
        while True:
            buf = rf.read(chunk_size)
            if not buf:
                break
            pname = f"/content/sync_part_{{idx:03d}}"
            Path(pname).write_bytes(buf)
            parts.append(pname)
            idx += 1
print("SYNC_META:" + json.dumps({{"count": count, "size_bytes": size_bytes, "parts": parts}}))
"""
    proc = colab_cmd(["exec", "-s", session_name, "--timeout", "300"], input_text=pack_py, timeout=360)
    meta = {"count": 0, "size_bytes": 0, "parts": []}
    for line in proc.stdout.splitlines():
        if line.startswith("SYNC_META:"):
            meta = json.loads(line[len("SYNC_META:"):])
    count = int(meta["count"])
    if count == 0:
        print("[SYNC] No new files matched for sync.", flush=True)
        return 0

    local_tar = ICML_DIR / f"sync_bundle_{session_name}.tar.gz"
    parts = meta.get("parts") or []
    if parts:
        part_paths: dict[int, Path] = {}
        def _dl_part(item: tuple[int, str]) -> tuple[int, Path]:
            idx, rpart = item
            lpart = ICML_DIR / f"sync_part_{session_name}_{idx:03d}"
            for attempt in range(1, 5):
                try:
                    colab_cmd(["download", "-s", session_name, rpart, str(lpart)], timeout=180, retries=1)
                    if lpart.exists() and lpart.stat().st_size > 0:
                        return idx, lpart
                except Exception as e:
                    if attempt == 4:
                        raise
                    time.sleep(3 * attempt)
            raise RuntimeError(f"Failed downloading part {idx}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for idx, lp in pool.map(_dl_part, list(enumerate(parts))):
                part_paths[idx] = lp
        with local_tar.open("wb") as wf:
            for idx in range(len(parts)):
                lp = part_paths[idx]
                wf.write(lp.read_bytes())
                lp.unlink(missing_ok=True)
    else:
        for attempt in range(1, 5):
            try:
                colab_cmd(["download", "-s", session_name, "/content/sync_bundle.tar.gz", str(local_tar)], timeout=180, retries=1)
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"[SYNC RETRY {attempt}/4] bundle: {e}", flush=True)
                time.sleep(3 * attempt)

    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(local_extract_root)
    size_mb = local_tar.stat().st_size / (1024 * 1024)
    local_tar.unlink(missing_ok=True)
    print(f"[SYNC] Synced {count} new files ({size_mb:.2f} MB, parts={len(parts) or 1}) -> {local_extract_root}", flush=True)
    return count


def stop_gpu_session(session_name: str) -> None:
    print(f"[STOP] Stopping Colab session '{session_name}'...", flush=True)
    colab_cmd(["stop", "-s", session_name], check=False, timeout=120)
    time.sleep(3)
    cu_ledger.log_session_stop(session_name)
    # Also confirm active assignments
    led = cu_ledger.record_snapshot(note=f"post_stop_verify:{session_name}")
    print(f"[STOP] Balance={led['current_balance_cu']:.2f} CU | Spent={led['cumulative_spent_cu']:.2f} CU | Active={led.get('active_assignments')}", flush=True)


def session_is_listed(session_name: str) -> bool:
    proc = colab_cmd(["sessions"], timeout=60, check=False, retries=2)
    return proc.returncode == 0 and f"[{session_name}]" in (proc.stdout or "")


def launch_remote_batch_detached(
    session_name: str,
    local_chunk_file: Path,
    remote_chunk_json: str,
    remote_wave_dir: str,
    start_k: int,
    max_k: int,
    fixed_k: int,
    ramp_probe_sec: float,
    cu_rate_per_hr: float,
) -> dict[str, Any]:
    """Stage remote_runner.py + chunk JSON inline (immune to Jupyter Contents API upload 500s)
    and spawn remote_runner.py completely detached so the Jupyter kernel stays IDLE."""
    runner_gz_b64 = base64.b64encode(gzip.compress((ICML_DIR / "remote_runner.py").read_bytes())).decode("ascii")
    chunk_gz_b64 = base64.b64encode(gzip.compress(local_chunk_file.read_bytes())).decode("ascii")

    cfg_payload = {
        "out_dir": remote_wave_dir,
        "batch_file": remote_chunk_json,
        "start_k": str(start_k),
        "max_k": str(max_k),
        "fixed_k": str(fixed_k),
        "ramp_probe_sec": str(ramp_probe_sec),
        "cu_rate_per_hr": str(cu_rate_per_hr),
    }
    sup_body = (
        "import json, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "cfg = json.loads(Path(sys.argv[1]).read_text())\n"
        "out_dir = Path(cfg['out_dir'])\n"
        "state_path = out_dir / 'runner.state.json'\n"
        "cmd = [\n"
        "    sys.executable, '-u', '/content/workplace/a-Diffmax/icml_colab/remote_runner.py',\n"
        "    '--batch_file', cfg['batch_file'],\n"
        "    '--out_dir', cfg['out_dir'],\n"
        "    '--start_k', cfg['start_k'],\n"
        "    '--max_k', cfg['max_k'],\n"
        "    '--fixed_k', cfg['fixed_k'],\n"
        "    '--ramp_probe_sec', cfg['ramp_probe_sec'],\n"
        "    '--cu_rate_per_hr', cfg['cu_rate_per_hr'],\n"
        "]\n"
        "t0 = time.time()\n"
        "with (out_dir / 'runner.log').open('a') as lf:\n"
        "    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)\n"
        "    (out_dir / 'runner.pid').write_text(str(p.pid))\n"
        "    st = {\n"
        "        'status': 'RUNNING',\n"
        "        'pid': p.pid,\n"
        "        'batch_file': cfg['batch_file'],\n"
        "        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),\n"
        "        'started_epoch': round(t0, 2),\n"
        "    }\n"
        "    state_path.with_suffix('.tmp').write_text(json.dumps(st, indent=2))\n"
        "    state_path.with_suffix('.tmp').replace(state_path)\n"
        "    rc = p.wait()\n"
        "t1 = time.time()\n"
        "(out_dir / 'runner.exitcode').write_text(str(rc))\n"
        "st_done = {\n"
        "    'status': 'DONE' if rc == 0 else 'FAILED',\n"
        "    'pid': p.pid,\n"
        "    'exitcode': rc,\n"
        "    'batch_file': cfg['batch_file'],\n"
        "    'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),\n"
        "    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t1)),\n"
        "    'wall_sec': round(t1 - t0, 1),\n"
        "}\n"
        "state_path.with_suffix('.tmp').write_text(json.dumps(st_done, indent=2))\n"
        "state_path.with_suffix('.tmp').replace(state_path)\n"
    )

    launch_code = (
        "import base64, gzip, json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"cfg = {json.dumps(cfg_payload)}\n"
        f"sup_body = {json.dumps(sup_body)}\n"
        f"runner_gz_b64 = {json.dumps(runner_gz_b64)}\n"
        f"chunk_gz_b64 = {json.dumps(chunk_gz_b64)}\n"
        "out_dir = Path(cfg['out_dir'])\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "rr_path = Path('/content/workplace/a-Diffmax/icml_colab/remote_runner.py')\n"
        "rr_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "rr_path.write_bytes(gzip.decompress(base64.b64decode(runner_gz_b64)))\n"
        "bf_path = Path(cfg['batch_file'])\n"
        "bf_path.parent.mkdir(parents=True, exist_ok=True)\n"
        "bf_path.write_bytes(gzip.decompress(base64.b64decode(chunk_gz_b64)))\n"
        "pid_file = out_dir / 'runner.pid'\n"
        "state_path = out_dir / 'runner.state.json'\n"
        "if pid_file.exists():\n"
        "    try:\n"
        "        old_pid = int(pid_file.read_text().strip())\n"
        "        if old_pid > 1 and os.path.exists(f'/proc/{old_pid}'):\n"
        "            cmdline = Path(f'/proc/{old_pid}/cmdline').read_text(errors='replace')\n"
        "            if 'remote_runner.py' in cmdline:\n"
        "                st_ex = json.loads(state_path.read_text()) if state_path.exists() else {}\n"
        "                st_ex.update({'status': 'RUNNING', 'pid': old_pid, 'reattached': True})\n"
        "                state_path.write_text(json.dumps(st_ex, indent=2))\n"
        "                print('DETACHED_JSON:' + json.dumps(st_ex))\n"
        "                sys.exit(0)\n"
        "    except Exception:\n"
        "        pass\n"
        "for fname in ('STOP', 'TARGET_K', 'runner.exitcode'):\n"
        "    p = out_dir / fname\n"
        "    if p.exists():\n"
        "        p.unlink()\n"
        "cfg_path = out_dir / '_launch_cfg.json'\n"
        "cfg_path.write_text(json.dumps(cfg, indent=2))\n"
        "sup_path = out_dir / '_launch_sup.py'\n"
        "sup_path.write_text(sup_body)\n"
        "state_path.write_text(json.dumps({'status': 'STARTING', 'batch_file': cfg['batch_file']}))\n"
        "subprocess.Popen([sys.executable, str(sup_path), str(cfg_path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
        "time.sleep(2.5)\n"
        "print('DETACHED_JSON:' + state_path.read_text().replace('\\n', ' '))\n"
    )
    proc = colab_cmd(["exec", "-s", session_name, "--timeout", "120"], input_text=launch_code, timeout=180)
    for line in proc.stdout.splitlines():
        if line.startswith("DETACHED_JSON:"):
            return json.loads(line[len("DETACHED_JSON:"):])
    return {"status": "RUNNING"}


_LAST_KEEPALIVE_TS: dict[str, float] = {}


def poll_remote_batch(session_name: str, remote_wave_dir: str) -> dict[str, Any]:
    """Non-blocking poll of detached remote runner status & live telemetry via colab download,
    plus a lightweight 0.1s Jupyter kernel keep-alive every 10 minutes so Colab never mistakes
    a detached GPU workload for an idle notebook and reaps the VM after ~30 minutes!"""
    st_tmp = ICML_DIR / f".poll_state_{session_name}.json"
    tel_tmp = ICML_DIR / f".poll_tel_{session_name}.json"
    out: dict[str, Any] = {"vm_alive": True, "state": None, "telemetry": None}

    # Lightweight 10-minute Jupyter kernel keep-alive (prevents Colab ~30-min idle kernel reaper!)
    now_ka = time.time()
    if now_ka - _LAST_KEEPALIVE_TS.get(session_name, 0.0) >= 600.0:
        ka = colab_cmd(
            ["exec", "-s", session_name, "--timeout", "25"],
            input_text="print('KEEPALIVE_OK')",
            timeout=40, check=False, retries=1,
        )
        if ka.returncode == 0:
            _LAST_KEEPALIVE_TS[session_name] = now_ka

    p_st = colab_cmd(
        ["download", "-s", session_name, f"{remote_wave_dir}/runner.state.json", str(st_tmp)],
        timeout=60, check=False, retries=2,
    )
    if p_st.returncode == 0 and st_tmp.exists():
        try:
            out["state"] = json.loads(st_tmp.read_text())
        except Exception:
            pass
    else:
        # On ANY download failure for runner.state.json, verify whether the Colab session still exists!
        if not session_is_listed(session_name):
            try:
                cu_ledger.log_session_stop(session_name, status="RECLAIMED")
            except Exception:
                pass
            out["vm_alive"] = False
            return out

    p_tel = colab_cmd(
        ["download", "-s", session_name, "/content/workplace/a-Diffmax/icml_colab/live_telemetry.json", str(tel_tmp)],
        timeout=60, check=False, retries=1,
    )
    if p_tel.returncode == 0 and tel_tmp.exists():
        try:
            out["telemetry"] = json.loads(tel_tmp.read_text())
            # Also update per-session live telemetry for dashboard visibility
            dst = ICML_DIR / f"live_telemetry_{session_name}.json"
            dst.write_text(tel_tmp.read_text())
        except Exception:
            pass

    # If state says RUNNING, double-check PID liveness occasionally if telemetry is stale (>120s)
    st = out.get("state") or {}
    tel = out.get("telemetry") or {}
    if st.get("status") == "RUNNING" and tel.get("updated_epoch"):
        age = time.time() - float(tel["updated_epoch"])
        if age > 180 and st.get("pid"):
            chk = colab_cmd(
                ["exec", "-s", session_name, "--timeout", "45"],
                input_text=f"import os; print('ALIVE' if os.path.exists('/proc/{int(st['pid'])}') else 'DEAD')",
                timeout=60, check=False, retries=1,
            )
            if chk.returncode == 0 and "DEAD" in chk.stdout:
                out["state"]["status"] = "CRASHED_OR_EXITED"
    return out


def signal_remote_stop(session_name: str, remote_wave_dir: str) -> None:
    tmp = ICML_DIR / f".stop_flag_{session_name}"
    tmp.write_text("graceful_stop\n")
    colab_cmd(["upload", "-s", session_name, str(tmp), f"{remote_wave_dir}/STOP"], timeout=60, check=False, retries=2)
    tmp.unlink(missing_ok=True)


def merge_remote_completed(session_name: str, wave_name: str) -> int:
    """Download remote completed.jsonl non-blockingly and merge new records into local completed.jsonl."""
    local_dir = ICML_DIR / "runs" / wave_name
    local_dir.mkdir(parents=True, exist_ok=True)
    local_jsonl = local_dir / "completed.jsonl"
    remote_tmp = local_dir / f".remote_completed_{session_name}.jsonl"
    p = colab_cmd(
        ["download", "-s", session_name, f"/content/workplace/a-Diffmax/icml_colab/runs/{wave_name}/completed.jsonl", str(remote_tmp)],
        timeout=90, check=False, retries=2,
    )
    if p.returncode != 0 or not remote_tmp.exists():
        return 0
    lock_path = local_dir / ".merge.lock"
    with lock_path.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        merged: dict[str, dict[str, Any]] = {}
        if local_jsonl.exists():
            for line in local_jsonl.read_text().splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                        merged[rec["run_id"]] = rec
                    except Exception:
                        pass
        before = len(merged)
        for line in remote_tmp.read_text().splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    merged[rec["run_id"]] = rec
                except Exception:
                    pass
        remote_tmp.unlink(missing_ok=True)
        if len(merged) > before:
            tmp_out = local_dir / f".completed_{session_name}.tmp"
            tmp_out.write_text("\n".join(json.dumps(r) for r in merged.values()) + "\n")
            tmp_out.replace(local_jsonl)
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return len(merged) - before


def sync_lm_resume_checkpoints(session_name: str) -> int:
    """Sync any in-progress LM resume_*.pt checkpoints off ephemeral VM disk (chunked <=35MB)."""
    pack_py = r"""
import glob, json, os, tarfile
from pathlib import Path
base = Path("/content/workplace/a-Diffmax")
ckpt_dir = base / "reproduction/lm/checkpoints"
out_tar = Path("/content/resume_sync.tar.gz")
for old_p in glob.glob("/content/resume_part_*"):
    try: os.remove(old_p)
    except OSError: pass
count = 0
if ckpt_dir.exists():
    with tarfile.open(out_tar, "w:gz") as tf:
        for f in sorted(ckpt_dir.glob("resume_*.pt")):
            if f.is_file() and f.stat().st_size > 1024:
                tf.add(f, arcname=str(f.relative_to(base)))
                count += 1
size_bytes = out_tar.stat().st_size if (count > 0 and out_tar.exists()) else 0
chunk_size = 4 * 1024 * 1024
parts = []
if count > 0 and size_bytes > chunk_size:
    with out_tar.open("rb") as rf:
        idx = 0
        while True:
            buf = rf.read(chunk_size)
            if not buf: break
            pname = f"/content/resume_part_{idx:03d}"
            Path(pname).write_bytes(buf)
            parts.append(pname)
            idx += 1
print("RESUME_META:" + json.dumps({"count": count, "size_bytes": size_bytes, "parts": parts}))
"""
    proc = colab_cmd(["exec", "-s", session_name, "--timeout", "180"], input_text=pack_py, timeout=240, check=False)
    if proc.returncode != 0:
        return 0
    meta = {"count": 0, "size_bytes": 0, "parts": []}
    for line in proc.stdout.splitlines():
        if line.startswith("RESUME_META:"):
            meta = json.loads(line[len("RESUME_META:"):])
    if int(meta["count"]) == 0:
        return 0
    local_tar = ICML_DIR / f"resume_sync_{session_name}.tar.gz"
    parts = meta.get("parts") or []
    if parts:
        part_paths: dict[int, Path] = {}
        def _dl_rpart(item: tuple[int, str]) -> tuple[int, Path]:
            idx, rpart = item
            lpart = ICML_DIR / f"resume_part_{session_name}_{idx:03d}"
            for attempt in range(1, 5):
                try:
                    colab_cmd(["download", "-s", session_name, rpart, str(lpart)], timeout=180, retries=1)
                    if lpart.exists() and lpart.stat().st_size > 0:
                        return idx, lpart
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(3 * attempt)
            raise RuntimeError(f"Failed downloading resume part {idx}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for idx, lp in pool.map(_dl_rpart, list(enumerate(parts))):
                part_paths[idx] = lp
        with local_tar.open("wb") as wf:
            for idx in range(len(parts)):
                lp = part_paths[idx]
                wf.write(lp.read_bytes())
                lp.unlink(missing_ok=True)
    else:
        colab_cmd(["download", "-s", session_name, "/content/resume_sync.tar.gz", str(local_tar)], timeout=180, retries=2)
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(REPO_ROOT)
    local_tar.unlink(missing_ok=True)
    print(f"[RESUME-SYNC] Synced {meta['count']} in-progress LM resume checkpoint(s) from {session_name}", flush=True)
    return int(meta["count"])


def upload_lm_resume_checkpoints(session_name: str, tasks: list[dict[str, Any]]) -> int:
    """Re-upload any locally saved resume_*.pt checkpoints for pending LM tasks onto a newly acquired VM.
    Skips files already present remotely with matching size, and uses 8MB chunked upload so Colab proxy
    never hits HTTP 400 / timeout on 600MB+ optimizer checkpoints."""
    ckpt_dir = REPO_ROOT / "reproduction" / "lm" / "checkpoints"
    candidates = []
    for t in tasks:
        rp = ckpt_dir / f"resume_{t['run_id']}.pt"
        if rp.exists() and rp.stat().st_size > 1024:
            candidates.append(rp)
    if not candidates:
        return 0
    # Check which files already exist on remote VM with matching size
    chk_code = (
        "import json, os\n"
        f"names = {json.dumps([p.name for p in candidates])}\n"
        "base = '/content/workplace/a-Diffmax/reproduction/lm/checkpoints'\n"
        "os.makedirs(base, exist_ok=True)\n"
        "res = {n: (os.path.getsize(os.path.join(base, n)) if os.path.isfile(os.path.join(base, n)) else -1) for n in names}\n"
        "print('RCHK:' + json.dumps(res))\n"
    )
    remote_sizes: dict[str, int] = {}
    p_chk = colab_cmd(["exec", "-s", session_name, "--timeout", "45"], input_text=chk_code, timeout=60, check=False, retries=1)
    for line in (p_chk.stdout or "").splitlines():
        if line.startswith("RCHK:"):
            remote_sizes = json.loads(line[5:])

    uploaded = 0
    chunk_bytes = 8 * 1024 * 1024
    for rp in candidates:
        local_sz = rp.stat().st_size
        if remote_sizes.get(rp.name, -1) == local_sz:
            print(f"[RESUME-UPLOAD] {rp.name} already present on {session_name} ({local_sz/1e6:.1f} MB); skipping upload.", flush=True)
            continue
        try:
            parts_remote: list[str] = []
            with rp.open("rb") as rf:
                idx = 0
                while True:
                    buf = rf.read(chunk_bytes)
                    if not buf:
                        break
                    lpart = ICML_DIR / f".up_resume_{session_name}_{idx:03d}"
                    lpart.write_bytes(buf)
                    rpart = f"/content/_up_res_{idx:03d}"
                    colab_cmd(["upload", "-s", session_name, str(lpart), rpart], timeout=120, retries=3)
                    lpart.unlink(missing_ok=True)
                    parts_remote.append(rpart)
                    idx += 1
            join_code = (
                "import os\nfrom pathlib import Path\n"
                f"parts = {json.dumps(parts_remote)}\n"
                f"dst = Path('/content/workplace/a-Diffmax/reproduction/lm/checkpoints/{rp.name}')\n"
                "dst.parent.mkdir(parents=True, exist_ok=True)\n"
                "with dst.open('wb') as wf:\n"
                "    for p in parts:\n"
                "        wf.write(Path(p).read_bytes())\n"
                "        os.remove(p)\n"
                "print('JOIN_OK', dst.stat().st_size)\n"
            )
            colab_cmd(["exec", "-s", session_name, "--timeout", "120"], input_text=join_code, timeout=150, retries=2)
            uploaded += 1
            print(f"[RESUME-UPLOAD] Uploaded {rp.name} ({len(parts_remote)} parts) to {session_name}", flush=True)
        except Exception as e:
            print(f"[RESUME-UPLOAD WARN] Could not upload {rp.name} ({e}); task will train cleanly from step 0.", flush=True)
    return uploaded


def save_phase1_status(session_name: str, gpu_tier: str, hw_info: dict[str, Any], backend_info: dict[str, Any]) -> None:
    led = cu_ledger.record_snapshot(note="phase1_ready")
    payload = {
        "phase": "PHASE_I_COMPLETE",
        "updated_at": cu_ledger.utc_now(),
        "session_name": session_name,
        "gpu_tier": gpu_tier,
        "hw_info": hw_info,
        "backend_info": backend_info,
        "cu_snapshot": {
            "initial_balance_cu": led["initial_balance_cu"],
            "current_balance_cu": led["current_balance_cu"],
            "cumulative_spent_cu": led["cumulative_spent_cu"],
            "current_rate_cu_per_hr": led.get("current_rate_cu_per_hr", 0.0),
            "remaining_primary_cu": led["remaining_primary_cu"],
            "remaining_authorized_cu": led["remaining_authorized_cu"],
        },
        "remote_repo_root": "/content/workplace/a-Diffmax",
        "remote_tslib_root": "/content/workplace/Time-Series-Library-shrinkmax",
    }
    STATUS_FILE.write_text(json.dumps(payload, indent=2))
    print(f"[PHASE1] Saved {STATUS_FILE}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["init", "acquire", "setup", "probe", "stop", "usage"])
    p.add_argument("-s", "--session", default="shrinkmax-icml")
    p.add_argument("--gpus", nargs="+", default=["L4", "A100", "G4", "H100", "T4"])
    p.add_argument("--no_high_mem", action="store_true")
    args = p.parse_args()

    if args.action == "init":
        cu_ledger.init_ledger(force_query=True)
    elif args.action == "usage":
        print(json.dumps(cu_ledger.record_snapshot(note="cli_usage"), indent=2))
    elif args.action == "acquire":
        cu_ledger.init_ledger(force_query=True)
        gpu_tier, hw = acquire_gpu_session(args.session, args.gpus, high_mem=not args.no_high_mem)
        backend = setup_remote_env(args.session, include_tsf_data=True)
        save_phase1_status(args.session, gpu_tier, hw, backend)
    elif args.action == "setup":
        hw = probe_remote_hw(args.session)
        backend = setup_remote_env(args.session, include_tsf_data=True)
        save_phase1_status(args.session, hw.get("gpu_name", "UNKNOWN"), hw, backend)
    elif args.action == "probe":
        print(json.dumps(probe_remote_hw(args.session), indent=2))
    elif args.action == "stop":
        stop_gpu_session(args.session)


if __name__ == "__main__":
    main()
