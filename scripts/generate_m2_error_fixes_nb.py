"""Tạo notebook Kaggle huấn luyện 2 bản sửa lỗi của GraphCodeBERT-3 (M2 Best).

- exp_m2_dr_sliding.yaml : cửa sổ trượt + gộp CLS (sửa 103/114 FN do hàm dài)
- exp_m2_dr_hnm.yaml     : online hard negative mining (sửa 30 FP)

Chạy:
    python scripts/generate_m2_error_fixes_nb.py
    kaggle kernels push -p kaggle_deploy/m2_error_fixes
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent.parent
KERNEL_ID = "kichirou/bcb-m2-error-fixes-sliding-hnm-v2"
KERNEL_TITLE = "BCB M2 Error Fixes Sliding HNM V2"
NOTEBOOK_NAME = "bcb_m2_error_fixes_kaggle.ipynb"
DEPLOY_DIR = ROOT / "kaggle_deploy" / "m2_error_fixes"
DATASET = "kichirou/semanticcodeclonedetection-dataset-m4"
TIME_BUDGET = 18000  # 5h per config; early stopping usually cuts this short

RUNS = [
    ("SLIDING", "configs/tuning/exp_m2_dr_sliding.yaml", "exp_m2_dr_sliding", "c5-sliding"),
    ("HNM", "configs/tuning/exp_m2_dr_hnm.yaml", "exp_m2_dr_hnm", "c6-hnm"),
]


def build_repo_payload() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for folder in ("src", "scripts", "configs"):
            tar.add(
                ROOT / folder,
                arcname=folder,
                filter=lambda ti: None if "__pycache__" in ti.name else ti,
            )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def train_cell(label: str, cfg: str, result_name: str, cell_id: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            f"# ===== {label}: {cfg} =====\n",
            f"print('>>> BAT DAU {label} <<<', flush=True)\n",
            f"cfg = '{cfg}'\n",
            f"result_name = '{result_name}'\n",
            "t_run = time.perf_counter()\n",
            "try:\n",
            f"    sh(f'python -m src.experiments.bcb_runner --config {{cfg}} --mode preflight --device cuda')\n",
            f"    sh(f'python -m src.experiments.bcb_runner --config {{cfg}} --mode train --device cuda --time-budget-s {TIME_BUDGET}')\n",
            "    sh(f'python -m src.experiments.bcb_runner --config {cfg} --mode evaluate --device cuda')\n",
            "    status[result_name] = 'OK'\n",
            "except Exception as exc:\n",
            "    status[result_name] = f'ERROR: {exc}'\n",
            "    print(f'[LOI] {result_name}: {exc}', flush=True)\n",
            "finally:\n",
            "    res_dir = repo_root / 'results' / result_name\n",
            "    if res_dir.exists():\n",
            "        for p in res_dir.glob('*'):\n",
            "            if p.is_file() and p.suffix in ('.pt', '.json'):\n",
            "                name = result_name + '_' + p.name\n",
            "                shutil.copy2(p, CLEAN / name)\n",
            "                shutil.copy2(p, WORK / name)\n",
            "    print(f'>>> {label} ket thuc trong {(time.perf_counter()-t_run)/60:.1f} phut', flush=True)\n",
        ],
    }


def make_notebook(payload_b64: str) -> dict:
    cells = [
        {
            "cell_type": "markdown",
            "id": "md-title",
            "metadata": {},
            "source": [
                "# Sửa lỗi GraphCodeBERT-3 (M2 Best) trên BigCloneBench\n",
                "\n",
                "- **Sliding + CLS merge** (mean): sửa 103/114 FN do hàm dài bị cắt ở 512 token.\n",
                "- **Hard Negative Mining (OHEM)**: sửa 30 FP bằng cách chỉ giữ negative khó nhất trong batch.\n",
                "\n",
                "Giữ nguyên mọi siêu tham số của M2 Best (LR 2e-5, WD 0.05, dropout 0.3,\n",
                "label smoothing 0.05, batch hiệu dụng 32, AMP FP16, seed 42).\n",
                "Ngưỡng luôn được chọn lại trên validation; test chỉ đánh giá 1 lần.\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "c1-setup",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64, io, json, os, shutil, subprocess, sys, tarfile, time\n",
                "from pathlib import Path\n",
                "\n",
                "WORK = Path('/kaggle/working')\n",
                "CLEAN = WORK / 'clean_m2_fixes'\n",
                "CLEAN.mkdir(parents=True, exist_ok=True)\n",
                "status = {}\n",
                "\n",
                "def sh(cmd):\n",
                "    print(f'\\n$ {cmd}', flush=True)\n",
                "    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
                "    with (WORK / 'live_progress.log').open('a', encoding='utf-8') as lf:\n",
                "        for line in iter(proc.stdout.readline, ''):\n",
                "            print(line, end='', flush=True)\n",
                "            lf.write(line)\n",
                "            lf.flush()\n",
                "    proc.stdout.close()\n",
                "    rc = proc.wait()\n",
                "    if rc != 0:\n",
                "        raise RuntimeError(f'Lenh that bai (rc={rc}): {cmd}')\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "c2-unpack",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                f"payload = '{payload_b64}'\n",
                "repo_root = WORK / 'project'\n",
                "repo_root.mkdir(parents=True, exist_ok=True)\n",
                "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode='r:gz') as tar:\n",
                "    tar.extractall(repo_root)\n",
                "os.chdir(repo_root)\n",
                "print('Repo:', os.getcwd(), flush=True)\n",
                "sh('ls configs/tuning/exp_m2_dr_sliding.yaml configs/tuning/exp_m2_dr_hnm.yaml')\n",
            ],
        },
        {
            "cell_type": "code",
            "id": "c3-gpu",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import torch\n",
                "print('CUDA:', torch.cuda.is_available(), flush=True)\n",
                "if not torch.cuda.is_available():\n",
                "    raise SystemError('Kernel chua bat GPU!')\n",
                "print('GPU:', torch.cuda.get_device_name(0), flush=True)\n",
                "sh('pip install -q -U transformers datasets scikit-learn scipy pyarrow \\\"tree-sitter>=0.23.0\\\" \\\"tree-sitter-java>=0.23.5\\\"')",
            ],
        },
        {
            "cell_type": "code",
            "id": "c4-data",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "data_raw = repo_root / 'data/raw/bigclonebench'\n",
                "data_raw.mkdir(parents=True, exist_ok=True)\n",
                "for name in ('bcb_train.parquet', 'bcb_validation.parquet', 'bcb_test.parquet'):\n",
                "    cands = list(Path('/kaggle/input').rglob(name))\n",
                "    if cands and not (data_raw / name).exists():\n",
                "        sh(f'cp \\\"{cands[0]}\\\" \\\"{data_raw / name}\\\"')\n",
                "    print(name, 'exists=', (data_raw / name).exists(), flush=True)\n",
                "if any(not (data_raw / n).exists() for n in ('bcb_train.parquet', 'bcb_validation.parquet', 'bcb_test.parquet')):\n",
                "    print('Tai lai splits tu Hugging Face...', flush=True)\n",
                "    sh('python scripts/download_bcb_subsets.py --splits-custom --train-samples 30000 --val-samples 3000 --test-samples 5000')\n",
                "for n in ('bcb_train.parquet', 'bcb_validation.parquet', 'bcb_test.parquet'):\n",
                "    assert (data_raw / n).exists(), f'Thieu {n}'\n",
            ],
        },
        train_cell(*RUNS[0]),
        train_cell(*RUNS[1]),
        {
            "cell_type": "code",
            "id": "c7-collect",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print('=' * 70)\n",
                "print('TRANG THAI:', json.dumps(status, indent=2), flush=True)\n",
                "for name in status:\n",
                "    p = repo_root / 'results' / name / 'test_metrics.json'\n",
                "    print(name, p.read_text(encoding='utf-8') if p.exists() else 'MISSING', flush=True)\n",
                "\n",
                "with tarfile.open(WORK / 'm2_fixes_bundle.tar.gz', 'w:gz') as tar:\n",
                "    for f in CLEAN.glob('*'):\n",
                "        tar.add(f, arcname=f.name)\n",
                "print('>>> Bundle san sang.', flush=True)\n",
                "os.chdir(WORK)\n",
                "for junk in ('project', 'clean_m2_fixes'):\n",
                "    shutil.rmtree(WORK / junk, ignore_errors=True)\n",
                "print('>>> XONG 100%!', flush=True)\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
            "accelerator": "gpu",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    payload = build_repo_payload()
    print(f"Payload: {len(payload)/1024:.1f} KB base64")
    nb = make_notebook(payload)

    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    (DEPLOY_DIR / NOTEBOOK_NAME).write_text(json.dumps(nb), encoding="utf-8")
    (ROOT / "notebooks" / NOTEBOOK_NAME).write_text(json.dumps(nb), encoding="utf-8")

    meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [DATASET],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (DEPLOY_DIR / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print("deploy:", DEPLOY_DIR)


if __name__ == "__main__":
    main()
