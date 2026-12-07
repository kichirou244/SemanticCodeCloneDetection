#!/usr/bin/env python3
"""Chạy MOSS SERVICE thật (moss.stanford.edu) trên BCB test 5.000 cặp.

Protocol giữ nguyên EXP-014: nộp tập hàm unique (Java), report MOSS trả top-N
cặp khớp; điểm cặp = max(pct_a, pct_b)/100; rule vận hành `score > 0.01 => clone`.
Ngưỡng KHÔNG tune trên test.

    python scripts/eval_moss_bcb.py --user-id 954365299
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.moss_service import MossServiceClient  # noqa: E402

PAIRS_FILE = ROOT / "results/bcb_5k_test_pairs_kaggle.jsonl"
DEFAULT_OUT = ROOT / "results/exp_moss_service_bcb"
CACHE = ROOT / "artifacts/moss_cache_bcb"


def load_pairs():
    rows = []
    with PAIRS_FILE.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append({
                    "pair_id": str(r.get("id", "")),
                    "id1": str(r.get("id1", "")),
                    "id2": str(r.get("id2", "")),
                    "func1": r["func1"],
                    "func2": r["func2"],
                    "label": int(r["label"]),
                })
    return rows


def metrics(y: np.ndarray, s: np.ndarray, thr: float = 0.01) -> dict:
    pred = s > thr
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": thr,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": int(len(y)),
        "n_flagged": int(pred.sum()),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-id", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--show", type=int, default=1000)
    ap.add_argument("--language", default="java")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    rows = load_pairs()
    y = np.array([r["label"] for r in rows], dtype=int)
    # tập hàm unique: dùng id1/id2 (1 hàm = 1 id), fallback hash nội dung
    codes: dict[str, str] = {}
    for r in rows:
        for key, code in (("id1", r["func1"]), ("id2", r["func2"])):
            name = r[key] if r[key] else f"h{abs(hash(code))}"
            if name not in codes:
                codes[name] = code
    print(f"[moss] {len(rows)} pairs | {len(codes)} unique Java functions", flush=True)

    client = MossServiceClient(
        user_id=args.user_id,
        language=args.language,
        show=args.show,
        max_matches=args.show,
        cache_dir=CACHE,
        timeout_s=600.0,
    )
    t0 = time.time()
    report = client.submit(codes, with_details=False)
    print(f"[moss] {len(report.matches)} matches | {time.time()-t0:.1f}s | {report.url}", flush=True)

    scores = np.array([report.score(r["id1"], r["id2"]) for r in rows], dtype=float)
    m = metrics(y, scores)

    payload = {
        "protocol": "MOSS service (moss.stanford.edu), Java, score=max(pct_a,pct_b)/100, rule score>0.01 => clone",
        "moss_url": report.url,
        "n_unique_functions": len(codes),
        "n_matches": len(report.matches),
        "metrics": m,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with (out / "test_scores.jsonl").open("w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({
                "pair_id": r["pair_id"], "id1": r["id1"], "id2": r["id2"],
                "label": r["label"], "score": round(float(s), 4),
                "pred": int(s > 0.01),
            }, ensure_ascii=False) + "\n")

    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

