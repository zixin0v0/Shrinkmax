"""Record the software/hardware environment of a Shrinkmax GPU benchmark run as JSON."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys

import torch


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


def _src_digest(pkg_dir: pathlib.Path) -> str:
    h = hashlib.sha256()
    for f in sorted(pkg_dir.rglob("*.py")):
        h.update(f.relative_to(pkg_dir).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def main(out: str) -> None:
    import shrinkmax

    try:
        import triton

        triton_v = triton.__version__
    except Exception:
        triton_v = None

    pkg = pathlib.Path(shrinkmax.__file__).parent
    repo = pathlib.Path(__file__).resolve().parents[2]
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "triton": triton_v,
        "shrinkmax_version": shrinkmax.__version__,
        "shrinkmax_path": str(pkg),
        "shrinkmax_src_sha256": _src_digest(pkg),
        "git_commit": _sh(["git", "-C", str(repo), "rev-parse", "HEAD"]),
        "git_status_short": _sh(["git", "-C", str(repo), "status", "--short"]),
        "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "gpu_capability": [
            list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())
        ],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi": _sh(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.limit,persistence_mode,temperature.gpu",
                "--format=csv",
            ]
        ),
        "ncu_version": _sh(["ncu", "--version"]),
    }
    pathlib.Path(out).write_text(json.dumps(env, indent=2))
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "env.json")
