"""Phase I Colab GPU Acquisition, Workspace Staging, Remote Exec, and Fault-Tolerant Sync."""
from __future__ import annotations

import argparse
import json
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


def colab_cmd(args: list[str], timeout: int = 300, check: bool = True, input_text: str | None = None, retries: int = 3) -> subprocess.CompletedProcess:
    cmd = ["colab", "--auth=adc", *args]
    proc = None
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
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
        transient = any(tok in err_blob for tok in ("No valid default credentials", "Connection", "EOF", "Timeout", "502", "503", "504", "429"))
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
            if any(part in ("__pycache__", ".git", ".venv", ".pytest_cache", "checkpoints", "checkpoints_default", "logs", "node_modules") for part in p.parts):
                continue
            if p.suffix in (".pyc", ".pt", ".pth", ".bin", ".log", ".tmp", ".zip"):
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
                    "dataset/PEMS/PEMS04.npz",
                ):
                    ds_file = TSLIB_ROOT / ds_rel
                    if ds_file.exists():
                        tf.add(ds_file, arcname=f"Time-Series-Library-shrinkmax/{ds_rel}")

    tmp_tar.replace(BUNDLE_PATH)
    size_mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    print(f"[STAGE] Built workspace bundle: {BUNDLE_PATH} ({size_mb:.2f} MB)", flush=True)
    return BUNDLE_PATH


def acquire_gpu_session(
    session_name: str,
    gpu_preference: list[str],
    high_mem: bool = True,
    max_rounds: int = 3,
    backoff_sec: int = 20,
) -> tuple[str, dict[str, Any]]:
    """Acquire a Colab GPU runtime with preference order and backoff on quota/capacity error."""
    allowed, led = cu_ledger.can_claim_new_work(estimated_cu=1.0, allow_elastic=True)
    if not allowed:
        raise RuntimeError(f"Budget guard refused new session: spent={led['cumulative_spent_cu']} / 500 CU")

    # Check if session already exists and is alive
    sess_out = colab_cmd(["sessions"], check=False).stdout
    if session_name in sess_out:
        print(f"[ACQUIRE] Session '{session_name}' already active on server.", flush=True)
        hw = probe_remote_hw(session_name)
        return hw.get("gpu_tier_guess", gpu_preference[0]), hw

    last_err = ""
    for rnd in range(1, max_rounds + 1):
        for gpu in gpu_preference:
            # Try standard shape first (allocates much faster), or high-mem if requested explicitly
            variants = (
                [[], ["--high-mem"]] if (high_mem and gpu in ("A100", "H100", "G4")) else [[]]
            )
            for extra in variants:
                args = ["new", "-s", session_name, "--gpu", gpu, *extra]
                print(f"[ACQUIRE rnd={rnd}] Requesting Colab GPU={gpu} {extra} as '{session_name}'...", flush=True)
                proc = colab_cmd(args, timeout=90, check=False)
                if proc.returncode == 0:
                    time.sleep(3)
                    hw = probe_remote_hw(session_name)
                    time.sleep(5)
                    cu_ledger.log_session_start(session_name, gpu, hw)
                    print(f"[ACQUIRE] Acquired {gpu} {extra}: {hw}", flush=True)
                    return gpu, hw
                last_err = (proc.stdout + "\n" + proc.stderr).strip()
                print(f"[ACQUIRE] GPU={gpu} {extra} failed (rc={proc.returncode}): {last_err[:300]}", flush=True)
                # Clean up any partial session allocation if timed out
                if proc.returncode == 124:
                    colab_cmd(["stop", "-s", session_name], timeout=45, check=False)
        if rnd < max_rounds:
            wait_s = backoff_sec * rnd
            print(f"[ACQUIRE] Backing off {wait_s}s before round {rnd+1}...", flush=True)
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to acquire any GPU in {gpu_preference} after {max_rounds} rounds. Last error:\n{last_err}")


def probe_remote_hw(session_name: str) -> dict[str, Any]:
    code = r"""
import json, os, platform, subprocess, torch
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"
vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
mem_kb = 0
with open("/proc/meminfo") as f:
    for line in f:
        if line.startswith("MemTotal:"):
            mem_kb = int(line.split()[1])
            break
try:
    import triton
    triton_ver = triton.__version__
except Exception:
    triton_ver = "MISSING"
info = {
    "gpu_name": gpu_name,
    "vram_gib": vram_gib,
    "bf16_supported": bf16_ok,
    "cpu_count": os.cpu_count(),
    "ram_gib": round(mem_kb / (1024**2), 2),
    "torch_version": torch.__version__,
    "cuda_version": torch.version.cuda,
    "triton_version": triton_ver,
    "python_version": platform.python_version(),
}
print("HW_JSON:" + json.dumps(info))
"""
    proc = colab_cmd(["exec", "-s", session_name, "--timeout", "120"], input_text=code)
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
                if f.is_file() and not f.name.endswith(".tmp") and not f.name.startswith("resume_"):
                    rel_s = str(f.relative_to(base))
                    if rel_s in skip_set:
                        continue
                    tf.add(f, arcname=rel_s)
                    count += 1
size_bytes = out_tar.stat().st_size if out_tar.exists() else 0
chunk_size = 35 * 1024 * 1024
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
        with local_tar.open("wb") as wf:
            for idx, rpart in enumerate(parts):
                lpart = ICML_DIR / f"sync_part_{session_name}_{idx:03d}"
                for attempt in range(1, 5):
                    try:
                        colab_cmd(["download", "-s", session_name, rpart, str(lpart)], timeout=420, retries=2)
                        break
                    except Exception as e:
                        if attempt == 4:
                            raise
                        print(f"[SYNC RETRY {attempt}/4] part {idx}: {e}", flush=True)
                        time.sleep(5 * attempt)
                wf.write(lpart.read_bytes())
                lpart.unlink(missing_ok=True)
    else:
        for attempt in range(1, 5):
            try:
                colab_cmd(["download", "-s", session_name, "/content/sync_bundle.tar.gz", str(local_tar)], timeout=600, retries=2)
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"[SYNC RETRY {attempt}/4] bundle: {e}", flush=True)
                time.sleep(5 * attempt)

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
    # Also confirm zero active assignments
    led = cu_ledger.record_snapshot(note=f"post_stop_verify:{session_name}")
    print(f"[STOP] Balance={led['current_balance_cu']:.2f} CU | Spent={led['cumulative_spent_cu']:.2f} CU | Active={led.get('active_assignments')}", flush=True)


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
