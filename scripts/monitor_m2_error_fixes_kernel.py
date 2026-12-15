"""Chờ kernel sửa lỗi M2 chạy xong rồi tải kết quả về results/.

Chạy: python scripts/monitor_m2_error_fixes_kernel.py
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNEL = "kichirou/bcb-m2-error-fixes-sliding-hnm-v2"
DOWNLOAD = ROOT / "kaggle_output" / "m2_error_fixes"
PREFIXES = {
    "exp_m2_dr_sliding": "exp_m2_dr_sliding_",
    "exp_m2_dr_hnm": "exp_m2_dr_hnm_",
}


def kaggle(*args: str) -> str:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True).stdout.strip()


def main() -> None:
    for attempt in range(240):  # tối đa 4h
        status = kaggle("kernels", "status", KERNEL)
        print(f"[{attempt:03d}] {status}", flush=True)
        if "COMPLETE" in status or "ERROR" in status:
            break
        time.sleep(60)
    else:
        print("Het thoi cho. Chay lai script de tiep tuc doi.", flush=True)
        return

    DOWNLOAD.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", KERNEL, "-p", str(DOWNLOAD), "--force"), flush=True)

    for exp, prefix in PREFIXES.items():
        target = ROOT / "results" / exp
        target.mkdir(parents=True, exist_ok=True)
        for f in DOWNLOAD.rglob(prefix + "*"):
            if f.is_file():
                shutil.copy2(f, target / f.name.replace(prefix, "", 1))
        metrics = target / "test_metrics.json"
        print(f"\n=== {exp} ===", flush=True)
        print(metrics.read_text(encoding="utf-8") if metrics.exists() else "MISSING", flush=True)


if __name__ == "__main__":
    main()
