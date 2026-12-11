"""Audit tách tập BigCloneBench (Java) theo đúng dữ liệu đang dùng huấn luyện/đánh giá.

Kiểm tra: số cặp/cân bằng, trùng cặp vô thứ tự trong từng tập, và giao nhau
giữa các tập theo (1) function ID, (2) mã nguồn sau normalize của loader,
(3) cặp vô thứ tự. Script chỉ đọc dữ liệu và ghi JSON báo cáo — KHÔNG sửa dataset.

Cách tạo tập con khớp experiment:
  train/val = lấy N cặp đầu tiên của mỗi nhãn trong shard tương ứng
              (giống scripts/check_func_ids_leakage.py), nối lại.
  test      = results/bcb_5k_test_pairs.jsonl (đã cân bằng sẵn).

Usage:
  python scripts/audit_bcb_leakage.py
  python scripts/audit_bcb_leakage.py --out results/bcb_leakage_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

TRAIN_SHARD = ROOT / "data/raw/bigclonebench/train_shard_0.parquet"
VAL_SHARD = ROOT / "data/raw/bigclonebench/validation_shard_0.parquet"
TEST_FILE = ROOT / "results/bcb_5k_test_pairs.jsonl"


def normalize_code(code: Any) -> str:
    """Khớp BigCloneBenchLoader.normalize_code."""
    if not code:
        return ""
    return str(code).replace("\r\n", "\n").replace("\r", "\n").strip()


def code_hash(code: Any) -> str:
    return hashlib.sha256(normalize_code(code).encode("utf-8")).hexdigest()


def load_balanced(df: pd.DataFrame, n_per_label: int) -> pd.DataFrame:
    pos = df[df["label"].astype(bool)].head(n_per_label)
    neg = df[~df["label"].astype(bool)].head(n_per_label)
    if len(pos) < n_per_label or len(neg) < n_per_label:
        raise ValueError(f"Không đủ {n_per_label} cặp cho mỗi nhãn (pos={len(pos)}, neg={len(neg)})")
    return pd.concat([pos, neg], ignore_index=True)


def load_test(path: Path, n: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return pd.DataFrame(rows[:n])


def summarize(name: str, df: pd.DataFrame) -> dict[str, Any]:
    labels = df["label"].astype(int)
    pairs = {
        tuple(sorted((str(a), str(b)))) for a, b in zip(df["id1"], df["id2"])
    }
    return {
        "name": name,
        "n_pairs": int(len(df)),
        "clone_pairs": int(labels.sum()),
        "nonclone_pairs": int((1 - labels).sum()),
        "unique_function_ids": len(set(df["id1"].astype(str)) | set(df["id2"].astype(str))),
        "duplicate_pairs_within_split": int(len(df) - len(pairs)),
    }


def code_hashes(df: pd.DataFrame) -> set[str]:
    return set(df["func1"].map(code_hash)) | set(df["func2"].map(code_hash))


def function_ids(df: pd.DataFrame) -> set[str]:
    return set(df["id1"].astype(str)) | set(df["id2"].astype(str))


def unordered_pairs(df: pd.DataFrame) -> set[tuple[str, str]]:
    return {tuple(sorted((str(a), str(b)))) for a, b in zip(df["id1"], df["id2"])}


def compare(a_name: str, a: pd.DataFrame, b_name: str, b: pd.DataFrame) -> dict[str, Any]:
    code_a, code_b = code_hashes(a), code_hashes(b)
    overlap_codes = sorted(code_a & code_b)
    return {
        "splits": [a_name, b_name],
        "function_id_overlap": len(function_ids(a) & function_ids(b)),
        "code_hash_overlap": len(overlap_codes),
        "code_hash_overlap_examples": overlap_codes[:5],
        "unordered_pair_overlap": len(unordered_pairs(a) & unordered_pairs(b)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-shard", type=Path, default=TRAIN_SHARD)
    parser.add_argument("--val-shard", type=Path, default=VAL_SHARD)
    parser.add_argument("--test-file", type=Path, default=TEST_FILE)
    parser.add_argument("--train-n", type=int, default=15000, help="Cặp mỗi nhãn trong train")
    parser.add_argument("--val-n", type=int, default=1500, help="Cặp mỗi nhãn trong validation")
    parser.add_argument("--test-n", type=int, default=2500, help="Cặp mỗi nhãn trong test")
    parser.add_argument("--out", type=Path, default=ROOT / "results/bcb_leakage_audit.json")
    args = parser.parse_args()

    train = load_balanced(pd.read_parquet(args.train_shard), args.train_n)
    val = load_balanced(pd.read_parquet(args.val_shard), args.val_n)
    test = load_test(args.test_file, args.test_n * 2)

    splits = {
        "train": summarize("Train", train),
        "validation": summarize("Validation", val),
        "test": summarize("Test", test),
    }
    comparisons = [
        compare("train", train, "validation", val),
        compare("train", train, "test", test),
        compare("validation", val, "test", test),
    ]

    hard_leak = any(
        c["function_id_overlap"] > 0 or c["unordered_pair_overlap"] > 0
        for c in comparisons
    )
    test_code_leak = any(
        ("test" in c["splits"]) and c["code_hash_overlap"] > 0 for c in comparisons
    )
    val_code_leak = comparisons[0]["code_hash_overlap"] > 0
    verdict = "FAIL" if (hard_leak or test_code_leak) else ("WARN" if val_code_leak else "PASS")

    report = {
        "protocol": "BigCloneBench Java; head(N) theo từng nhãn; code hash = sha256 sau normalize của loader; cặp vô thứ tự",
        "splits": splits,
        "cross_split": comparisons,
        "verdict": verdict,
        "notes": [
            "Function ID / cặp vô thứ tự giao nhau giữa các tập là rò rỉ cứng (FAIL).",
            "Mã trùng nhau nhưng ID khác nhau giữa train/validation là rò rỉ nội dung vào bước chọn ngưỡng/early stopping (WARN).",
            "Không tự động thay đổi dataset; cần quyết định nghiên cứu nếu muốn loại bỏ các cặp trùng mã.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
