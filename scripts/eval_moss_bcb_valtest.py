#!/usr/bin/env python3
"""MOSS service (moss.stanford.edu) cho BCB: chọn ngưỡng trên VAL, áp lên TEST.

Protocol (giống M1/M2 ở `evaluate_bcb_5000_test.py::find_best_threshold`):
  1. Chấm điểm mọi cặp của val (1.000 cặp) và test (5.000 cặp).
  2. Quét ngưỡng th ∈ {0.01, 0.02, …, 0.99}, luật `score >= th => clone`,
     chọn th có F1 cao nhất trên VAL.
  3. Áp nguyên th đó lên TEST → kết quả báo cáo. (Oracle F1 trên test chỉ để
     tham khảo, không phải kết quả chính.)

Cách nộp: BCB là bài toán PHÂN LOẠI CẶP, điểm một cặp chỉ cần 2 hàm của cặp đó
nằm chung một lần nộp. Nộp gộp toàn bộ hàm thì MOSS chỉ trả top-N cặp của cả
tập (bản cũ: 912 hàm ≈ 415k cặp, chỉ hiện 1.000 → recall 1.5%) và tham số -m
còn bỏ qua đoạn code chung giữa nhiều hàm. Vì vậy:
  - mỗi lần nộp = K cặp = 2K file, tên file riêng theo cặp (`p<idx>_a/_b`);
  - `show` ≥ C(2K, 2) nên không cặp nào trong lô bị cắt;
  - `-m` rất lớn nên không đoạn code nào bị bỏ vì "xuất hiện ở nhiều file".
  Với K=1 là nộp từng cặp (chặt nhất); K=20 cho kết quả tương đương với ít lượt nộp hơn.

Điểm cặp = max(pct_a, pct_b)/100; pct_a/pct_b thô cũng được lưu.

    .venv/Scripts/python scripts/eval_moss_bcb_valtest.py --user-id <id>
    .venv/Scripts/python scripts/eval_moss_bcb_valtest.py --limit 40   # chạy thử
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.moss_service import MossServiceClient, MossServiceError  # noqa: E402

VAL_FILE = ROOT / "results/bcb_1k_val_pairs.jsonl"
TEST_FILE = ROOT / "results/bcb_5k_test_pairs_kaggle.jsonl"
DEFAULT_OUT = ROOT / "results/exp_moss_service_bcb_valtest"
CACHE = ROOT / "artifacts/moss_cache_bcb_pairs"
NO_IGNORE = 1_000_000  # -m: không bỏ đoạn code chung


def load_pairs(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rows.append({"idx": i, "pair_id": str(r.get("id", i)),
                         "func1": r["func1"], "func2": r["func2"],
                         "label": int(r["label"])})
            if limit and len(rows) >= limit:
                break
    return rows


def score_split(rows: list[dict], client: MossServiceClient, k: int,
                workers: int, tag: str, sleep_s: float = 0.0) -> list[dict]:
    """Nộp theo lô K cặp; trả về rows kèm pct_a, pct_b, score."""
    batches = [rows[i:i + k] for i in range(0, len(rows), k)]
    out: dict[int, dict] = {}

    def run(batch):
        files = {}
        for r in batch:
            files[f"p{r['idx']}_a"] = r["func1"]
            files[f"p{r['idx']}_b"] = r["func2"]
        cached = client._cache_path(files, False)
        fresh = not (cached and cached.exists())
        for attempt in range(6):
            try:
                rep = client.submit(files, with_details=False)
                if fresh and sleep_s > 0:
                    time.sleep(sleep_s)  # giãn lượt nộp thật để MOSS không chặn user id
                break
            except (MossServiceError, OSError) as exc:  # URLError/timeout là OSError
                if attempt == 5:
                    raise
                print(f"[{tag}] retry {attempt + 1}: {exc}", flush=True)
                time.sleep(30 * (attempt + 1))
        if len(rep.matches) >= client.show:
            print(f"[{tag}] CẢNH BÁO: lô chạm giới hạn show={client.show}", flush=True)
        res = []
        for r in batch:
            a, b = f"p{r['idx']}_a", f"p{r['idx']}_b"
            m = rep._by_pair.get(frozenset((a, b)))
            pa, pb = ((m.pct_a, m.pct_b) if m.name_a == a else (m.pct_b, m.pct_a)) if m else (0.0, 0.0)
            res.append({**r, "pct_a": pa, "pct_b": pb, "score": max(pa, pb) / 100.0,
                        "moss_url": rep.url})
        return res, fresh

    t0 = time.time()
    n_fresh = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run, b) for b in batches]
        for n, fut in enumerate(as_completed(futs), 1):
            res, fresh = fut.result()
            for r in res:
                out[r["idx"]] = r
            n_fresh += fresh
            if fresh:
                # In mỗi lô nộp thật: đã xong bao nhiêu, mỗi lô mất bao lâu, còn bao lâu.
                el = time.time() - t0
                per = el / n_fresh
                eta = per * (len(batches) - n)  # ước lượng thô: coi lô còn lại đều phải nộp
                hits = sum(r["score"] > 0 for r in res)
                print(f"[{tag}] {n}/{len(batches)} lô | {time.strftime('%H:%M:%S')} | "
                      f"{per:.0f}s/lô | còn ~{eta / 60:.0f} phút | {hits}/{len(res)} cặp có điểm",
                      flush=True)
            elif n % 25 == 0 or n == len(batches):
                print(f"[{tag}] {n}/{len(batches)} lô (cache)", flush=True)
    return [out[r["idx"]] for r in rows]


def metrics(y: np.ndarray, s: np.ndarray, th: float) -> dict:
    pred = s >= th
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"th": round(th, 2), "f1": round(100 * f1, 2), "prec": round(100 * p, 2),
            "rec": round(100 * r, 2), "acc": round(100 * (tp + tn) / len(y), 2),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def sweep(y, s):
    curve = [metrics(y, s, float(th)) for th in np.linspace(0.01, 0.99, 99)]
    best = max(curve, key=lambda m: m["f1"])  # hòa → ngưỡng nhỏ nhất (như M1/M2)
    return best, curve


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-id", type=int, default=None, help="mặc định đọc MOSS_USER_ID")
    ap.add_argument("--pairs-per-batch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--sleep", type=float, default=10.0,
                    help="giây nghỉ sau mỗi lượt nộp thật (lô đã cache không tính)")
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N cặp đầu mỗi split (chạy thử)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--language", default="java")
    args = ap.parse_args()

    k = args.pairs_per_batch
    show = max(1000, (2 * k) * (2 * k - 1) // 2 + 10)
    client = MossServiceClient(user_id=args.user_id, language=args.language,
                               show=show, max_matches=NO_IGNORE,
                               cache_dir=CACHE, timeout_s=600.0)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    splits = {"val": load_pairs(VAL_FILE, args.limit), "test": load_pairs(TEST_FILE, args.limit)}
    scored = {}
    for tag, rows in splits.items():
        print(f"[{tag}] {len(rows)} cặp, K={k} → {-(-len(rows) // k)} lần nộp", flush=True)
        scored[tag] = score_split(rows, client, k, args.workers, tag, args.sleep)
        with (out / f"{tag}_scores.jsonl").open("w", encoding="utf-8") as f:
            for r in scored[tag]:
                f.write(json.dumps({key: r[key] for key in
                                    ("pair_id", "label", "pct_a", "pct_b", "score", "moss_url")},
                                   ensure_ascii=False) + "\n")

    yv = np.array([r["label"] for r in scored["val"]])
    sv = np.array([r["score"] for r in scored["val"]])
    yt = np.array([r["label"] for r in scored["test"]])
    st = np.array([r["score"] for r in scored["test"]])

    val_best, val_curve = sweep(yv, sv)
    th = val_best["th"]
    test_final = metrics(yt, st, th)
    test_oracle, _ = sweep(yt, st)

    payload = {
        "protocol": ("MOSS service, Java; nộp theo lô K cặp (2K file, show>=C(2K,2), "
                     "-m=1e6); score=max(pct_a,pct_b)/100; th chọn max-F1 trên VAL "
                     "(grid 0.01..0.99, score>=th), áp nguyên lên TEST"),
        "pairs_per_batch": k, "show": show, "max_matches": NO_IGNORE,
        "n_val": len(yv), "n_test": len(yt),
        "coverage": {"val_nonzero": int((sv > 0).sum()), "test_nonzero": int((st > 0).sum())},
        "val_best": val_best,
        "test_at_val_th": test_final,
        "test_oracle_reference_only": test_oracle,
        "val_curve": val_curve,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("coverage", "val_best", "test_at_val_th", "test_oracle_reference_only")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

