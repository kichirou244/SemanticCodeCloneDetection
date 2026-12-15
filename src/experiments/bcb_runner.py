"""Trình điều phối thực nghiệm (Experiment Runner) thống nhất cho BigCloneBench Java.

Hỗ trợ cả 4 mô hình (M1..M4) với cùng một giao thức thực nghiệm chuẩn:
  - preflight: kiểm tra cấu hình, GPU, VRAM, tham số mô hình
  - smoke: chạy 1 batch nhỏ kiểm tra luồng code
  - diagnostic: kiểm tra học được 1 batch trên GPU (loss giảm)
  - train: huấn luyện đầy đủ kèm checkpointing, validation F1, early stopping và time budget
  - resume: tiếp tục huấn luyện từ last_checkpoint.pt
  - evaluate: đánh giá trên tập test với ngưỡng F1 tối ưu chốt từ validation
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.augmentation.code_augment import make_augmented_dataset
from src.common.config import load_config
from src.common.seed import set_global_seed
from src.data.loaders.base import ClonePairSample
from src.data.loaders.bigclonebench import BigCloneBenchLoader
from src.data.pairs.bcb_dataset import (
    BCBPairDataset,
    collate_ast_pairs,
    collate_cpg_pairs,
    collate_text_pairs,
)
from src.models.astnn.model import ASTNNPairClassifier
from src.models.losses import focal_bce_with_logits, ohem_bce_with_logits, supcon_loss
from src.models.transformer.chunking import collate_text_pairs_chunked
from src.models.transformer.dfg import collate_text_pairs_dfg
from src.models.transformer_pair import TransformerPairClassifier, load_tokenizer
from src.representations.ast.store import ASTTreeStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bcb_runner")


def find_feature_resource(resource_name: str) -> Path | None:
    """Tìm kiếm file hoặc thư mục đặc trưng trong các đường dẫn khả dĩ (local, Kaggle Dataset)."""
    search_paths = [
        Path(f"artifacts/bcb_features/{resource_name}"),
        Path(f"artifacts/{resource_name}"),
        Path(f"data/raw/bigclonebench/{resource_name}"),
        Path(f"/kaggle/input/semanticcodeclonedetection-dataset-m4/{resource_name}"),
        Path(f"/kaggle/input/bigclonebench-features/{resource_name}"),
    ]
    for p in search_paths:
        if p.exists():
            return p
    return None


def setup_cpg_export_dir() -> Path | None:
    """Chuẩn bị thư mục CPG JSON: nếu có file tar.gz thì tự động giải nén."""
    cpg_dir = find_feature_resource("cpg_export")
    if cpg_dir is not None and cpg_dir.is_dir() and any(cpg_dir.glob("*.json")):
        return cpg_dir

    tar_path = find_feature_resource("bcb_cpg_export.tar.gz")
    if tar_path is not None and tar_path.exists():
        extract_dir = Path("artifacts/cpg_export")
        extract_dir.mkdir(parents=True, exist_ok=True)
        if not any(extract_dir.glob("*.json")):
            logger.info("Đang giải nén %s vào %s...", tar_path, extract_dir)
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall("artifacts")
        return extract_dir

    return None


def build_model(cfg: dict[str, Any], device: torch.device) -> tuple[nn.Module, Any]:
    """Khởi tạo mô hình và tokenizer tương ứng dựa trên cấu hình."""
    model_cfg = cfg["model"]
    model_id = str(model_cfg.get("id", "")).upper()
    dropout = float(model_cfg.get("dropout", 0.1))

    if model_id in ("M1", "M2") or model_cfg.get("hf_id"):
        hf_id = model_cfg.get("hf_id", "microsoft/codebert-base")
        pair_architecture = model_cfg.get("pair_architecture", "concat_hA_hB_absdiff_mlp")
        tokenizer = load_tokenizer(hf_id)
        chunk_cfg = cfg.get("tokenizer", {}).get("chunking", {})
        chunk_merge = (
            str(chunk_cfg.get("merge", "mean")).lower()
            if bool(chunk_cfg.get("enabled", False))
            else "single"
        )
        model = TransformerPairClassifier(
            hf_id=hf_id,
            dropout=dropout,
            pair_architecture=pair_architecture,
            chunk_merge=chunk_merge,
        ).to(device)
        return model, tokenizer

    if model_id == "M3" or model_cfg.get("type") == "astnn":
        from src.representations.ast.extract import N_STMT

        hidden = int(model_cfg.get("hidden_size", 200))
        model = ASTNNPairClassifier(hidden=hidden, dropout=dropout, n_stmt=N_STMT).to(device)
        return model, None

    if model_id == "M4" or model_cfg.get("type") == "cpg_gnn":
        from src.models.cpg_gnn.model import CPGGNNPairClassifier

        hidden = int(model_cfg.get("hidden_dim", 128))
        num_layers = int(model_cfg.get("num_layers", 3))
        heads = int(model_cfg.get("heads", 4))
        model = CPGGNNPairClassifier(
            hidden=hidden, num_layers=num_layers, heads=heads, dropout=dropout
        ).to(device)
        return model, None

    raise ValueError(f"Không nhận diện được loại mô hình trong config: {model_cfg}")


def load_pairs_data(
    cfg: dict[str, Any], split: str = "train", max_samples: int | None = None
) -> list[ClonePairSample]:
    """Tải dữ liệu cặp cho một split cụ thể từ file local hoặc Hugging Face."""
    loader = BigCloneBenchLoader()
    d_cfg = cfg.get("dataset", {})
    data_dir = Path(d_cfg.get("data_dir", "data/raw/bigclonebench"))

    # Ưu tiên các file parquet đã sinh sẵn
    if split == "train":
        for target in [
            data_dir / "bcb_train.parquet",
            data_dir / "bcb_dev.parquet",
            data_dir / "bcb_smoke.parquet",
        ]:
            if target.exists():
                return loader.load_parquet(target, max_samples=max_samples)

    if split in ("val", "validation"):
        for target in [data_dir / "bcb_validation.parquet", data_dir / "bcb_smoke.parquet"]:
            if target.exists():
                return loader.load_parquet(target, max_samples=max_samples)

    if split == "test":
        if Path("results/bcb_5k_test_pairs.jsonl").exists():
            return loader.load_jsonl(
                Path("results/bcb_5k_test_pairs.jsonl"), max_samples=max_samples
            )
        for target in [data_dir / "bcb_test.parquet", data_dir / "bcb_smoke.parquet"]:
            if target.exists():
                return loader.load_parquet(target, max_samples=max_samples)

    # Fallback trực tiếp nạp từ Hugging Face
    logger.info("Chưa có file local, stream dữ liệu split '%s' từ Hugging Face...", split)
    hf_split = "validation" if split in ("val", "validation") else split
    fallback_count = max_samples or (
        30000 if split == "train" else (3000 if split in ("val", "validation") else 5000)
    )
    raw_samples = loader.load_from_hf(
        split=hf_split, max_samples=fallback_count * 2, streaming=True
    )
    return loader.sample_subset(raw_samples, n_samples=fallback_count, balance=True)


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Tính các chỉ số đánh giá phân loại nhị phân tại ngưỡng threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    p = float(precision_score(y_true, y_pred, zero_division=0))
    r = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.5

    return {
        "threshold": round(threshold, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
    }


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Quét tìm ngưỡng threshold tối ưu hóa F1 trên tập validation."""
    best_f1 = -1.0
    best_t = 0.5
    for t in np.arange(0.1, 0.95, 0.02):
        pred = (y_prob >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t, best_f1


def get_collate_fn(
    cfg: dict[str, Any],
    model_id: str,
    tokenizer: Any,
    device: torch.device,
    ast_store: Any | None = None,
    cpg_dir: Path | None = None,
):
    """Tạo collate function tối ưu tương ứng theo từng mô hình."""
    if model_id in ("M1", "M2"):
        tok_cfg = cfg.get("tokenizer", {})
        max_len = int(tok_cfg.get("max_length", 512))
        dfg_cfg = tok_cfg.get("dfg", {})
        if bool(dfg_cfg.get("enabled", False)):
            max_vars = int(dfg_cfg.get("max_vars", 32))
            return lambda b: collate_text_pairs_dfg(
                b,
                tokenizer,
                max_length=max_len,
                max_vars=max_vars,
                device=device,
            )
        chunk_cfg = tok_cfg.get("chunking", {})
        if bool(chunk_cfg.get("enabled", False)):
            stride = int(chunk_cfg.get("stride", 384))
            max_chunks = int(chunk_cfg.get("max_chunks", 8))
            return lambda b: collate_text_pairs_chunked(
                b,
                tokenizer,
                max_length=max_len,
                stride=stride,
                max_chunks=max_chunks,
                device=device,
            )
        return lambda b: collate_text_pairs(b, tokenizer, max_length=max_len, device=device)

    if model_id == "M3":
        return lambda b: collate_ast_pairs(b, language="java", device=device, ast_store=ast_store)

    if model_id == "M4":
        return lambda b: collate_cpg_pairs(b, cpg_store=cpg_dir, device=device)

    raise ValueError(f"Không nhận diện được collate_fn cho model_id: {model_id}")


def forward_batch(model: nn.Module, batch: Any, model_id: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Thực hiện forward pass theo đặc thù input từng kiến trúc."""
    if model_id in ("M1", "M2"):
        inputs_a, inputs_b, labels = batch
        logits = model(inputs_a, inputs_b)
        return logits, labels

    if model_id == "M3":
        batch_a, batch_b, labels = batch
        logits = model(batch_a, batch_b)
        return logits, labels

    if model_id == "M4":
        pyg_a, pyg_b, labels = batch
        logits = model(pyg_a, pyg_b)
        return logits, labels

    raise ValueError(f"Không hỗ trợ forward_batch cho model_id: {model_id}")


def forward_batch_with_embeddings(model: nn.Module, batch: Any, model_id: str):
    """Biến thể forward trả thêm (ha, hb) khi cần SupCon (chỉ M1/M2)."""
    if model_id in ("M1", "M2") and hasattr(model, "forward_with_embeddings"):
        inputs_a, inputs_b, labels = batch
        logits, ha, hb = model.forward_with_embeddings(inputs_a, inputs_b)
        return logits, labels, ha, hb
    logits, labels = forward_batch(model, batch, model_id)
    return logits, labels, None, None


def preflight(cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Kiểm tra môi trường phần cứng, GPU, VRAM và tham số mô hình."""
    model, _ = build_model(cfg, device)
    param_count = sum(p.numel() for p in model.parameters())
    vram_total = (
        round(torch.cuda.get_device_properties(device).total_memory / 1e9, 2)
        if device.type == "cuda"
        else 0.0
    )

    info = {
        "experiment_id": cfg.get("experiment", {}).get("id", "EXP-BCB"),
        "model_id": cfg.get("model", {}).get("id", "?"),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "vram_total_gb": vram_total,
        "param_count": param_count,
        "batch_size": cfg.get("training", {}).get("batch_size", 16),
        "status": "PASS",
    }
    print("\n" + "=" * 50)
    print("PREFLIGHT REPORT:")
    print("=" * 50)
    print(json.dumps(info, indent=2))
    return info


def diagnostic(cfg: dict[str, Any], device: torch.device) -> None:
    """Xác nhận mô hình học được và loss giảm trên 1 batch dữ liệu mẫu."""
    model, tokenizer = build_model(cfg, device)
    model.train()
    model_id = str(cfg.get("model", {}).get("id", "M1")).upper()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    logger.info("Chạy diagnostic trên dữ liệu mẫu...")
    pairs = load_pairs_data(cfg, split="train", max_samples=4)
    if not pairs:
        logger.warning("Không có dữ liệu mẫu để chạy diagnostic.")
        return

    # Chuẩn bị cache nếu có
    ast_store = None
    if model_id == "M3":
        cache_path = find_feature_resource("bcb_ast_cache.npz")
        if cache_path is not None:
            ast_store = ASTTreeStore.build({}, cache_path=cache_path, verbose=False)

    cpg_dir = setup_cpg_export_dir() if model_id == "M4" else None
    collate = get_collate_fn(cfg, model_id, tokenizer, device, ast_store=ast_store, cpg_dir=cpg_dir)
    batch = collate(pairs)

    loss_history = []
    for step in range(5):
        optimizer.zero_grad()
        logits, labels = forward_batch(model, batch, model_id)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    print(f"Diagnostic hoàn tất. Loss theo 5 bước: {loss_history}")
    if len(loss_history) >= 2:
        assert loss_history[-1] <= loss_history[0], "Loss không giảm trong quá trình diagnostic!"
    print("DIAGNOSTIC: PASS")


def train_model(
    cfg: dict[str, Any],
    device: torch.device,
    limit_train: int | None = None,
    limit_val: int | None = None,
    time_budget_s: int = 10 * 3600,
    resume: bool = False,
) -> dict[str, Any]:
    """Vòng lặp huấn luyện đầy đủ kèm checkpointing, validation và early stopping."""
    t_start = time.perf_counter()
    exp_id = cfg.get("experiment", {}).get("id", "EXP-BCB").lower().replace("-", "_")
    out_dir = Path("results") / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_cfg = cfg.get("training", {})
    epochs = int(tr_cfg.get("epochs", 5))
    batch_size = int(tr_cfg.get("batch_size", 32))
    lr = float(tr_cfg.get("learning_rate", 0.001))
    weight_decay = float(tr_cfg.get("weight_decay", 0.0001))
    grad_accum = int(tr_cfg.get("gradient_accumulation_steps", 1))

    model, tokenizer = build_model(cfg, device)
    model_id = str(cfg.get("model", {}).get("id", "M1")).upper()

    # B5: focal loss (giảm áp lực easy negatives). B6: augmentation + SupCon.
    loss_cfg = tr_cfg.get("loss", {})
    loss_type = str(loss_cfg.get("type", "bce")).lower()
    use_focal = loss_type == "focal"
    use_ohem = loss_type == "ohem"
    focal_gamma = float(loss_cfg.get("gamma", 2.0))
    focal_alpha = float(loss_cfg.get("alpha", 0.5))
    ohem_keep_ratio = float(loss_cfg.get("keep_ratio", 0.3))
    ohem_min_keep = int(loss_cfg.get("min_keep", 4))
    ohem_pos_weight = float(loss_cfg.get("positives_weight", 1.0))
    if use_ohem:
        logger.info(
            "OHEM (hard negative mining) bat dau: keep_ratio=%.2f, min_keep=%d, pos_weight=%.2f",
            ohem_keep_ratio,
            ohem_min_keep,
            ohem_pos_weight,
        )

    supcon_cfg = cfg.get("supcon", {})
    use_supcon = bool(supcon_cfg.get("enabled", False)) and model_id in ("M1", "M2")
    supcon_weight = float(supcon_cfg.get("weight", 0.1))
    supcon_temperature = float(supcon_cfg.get("temperature", 0.07))

    aug_cfg = cfg.get("augmentation", {})
    use_aug = bool(aug_cfg.get("enabled", False)) and model_id in ("M1", "M2")
    logger.info(
        "Loss config: focal=%s(gamma=%.2f, alpha=%.2f) | supcon=%s(w=%.3f, T=%.3f) | augmentation=%s",
        use_focal,
        focal_gamma,
        focal_alpha,
        use_supcon,
        supcon_weight,
        supcon_temperature,
        use_aug,
    )

    logger.info("Đang nạp dữ liệu train & validation...")
    train_pairs = load_pairs_data(cfg, split="train", max_samples=limit_train)
    val_pairs = load_pairs_data(cfg, split="val", max_samples=limit_val)
    logger.info(
        "Dữ liệu nạp xong: %d train pairs, %d validation pairs", len(train_pairs), len(val_pairs)
    )

    # Nạp cache AST hoặc CPG
    ast_store = None
    if model_id == "M3":
        cache_path = find_feature_resource("bcb_ast_cache.npz")
        if cache_path is not None:
            logger.info("Nạp AST cache từ %s...", cache_path)
            ast_store = ASTTreeStore.build({}, cache_path=cache_path, verbose=True)

    cpg_dir = setup_cpg_export_dir() if model_id == "M4" else None

    collate = get_collate_fn(cfg, model_id, tokenizer, device, ast_store=ast_store, cpg_dir=cpg_dir)
    train_dataset = BCBPairDataset(train_pairs)
    if use_aug:
        train_dataset = make_augmented_dataset(
            train_dataset,
            rename_prob=float(aug_cfg.get("rename_prob", 0.5)),
            strip_comments_prob=float(aug_cfg.get("strip_comments_prob", 0.5)),
            seed=int(aug_cfg.get("seed", 42)),
        )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(
        BCBPairDataset(val_pairs), batch_size=batch_size, shuffle=False, collate_fn=collate
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Cosine Annealing Learning Rate Scheduler: giảm dần từ lr -> eta_min theo từng epoch
    eta_min = float(tr_cfg.get("min_lr", 1e-6))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)
    logger.info(
        "Khởi tạo CosineAnnealingLR (T_max=%d, lr=%.6f -> eta_min=%.6f)", epochs, lr, eta_min
    )

    # Loss function với tùy chọn Label Smoothing (giảm sốc gradient)
    label_smoothing = float(tr_cfg.get("label_smoothing", 0.0))
    if label_smoothing > 0.0:
        logger.info("Kích hoạt Label Smoothing cho BCE: %.3f", label_smoothing)
    criterion = nn.BCEWithLogitsLoss()

    def classification_loss(
        logits: torch.Tensor,
        targets: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if use_focal:
            return focal_bce_with_logits(logits, targets, gamma=focal_gamma, alpha=focal_alpha)
        if use_ohem:
            if labels is None:
                return criterion(logits, targets)
            return ohem_bce_with_logits(
                logits,
                targets,
                labels,
                keep_ratio=ohem_keep_ratio,
                min_keep=ohem_min_keep,
                positives_weight=ohem_pos_weight,
            )
        return criterion(logits, targets)

    # Kích hoạt FP16 Mixed Precision trên GPU (tăng tốc 5-8x trên Tensor Cores của Tesla T4)
    use_amp = bool(tr_cfg.get("mixed_precision", True)) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    logger.info("Chế độ Mixed Precision (AMP FP16): %s (Device: %s)", use_amp, device)

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_threshold = 0.5
    best_epoch = -1

    es_cfg = cfg.get("early_stopping", {})
    es_enabled = bool(es_cfg.get("enabled", True))
    es_monitor = str(es_cfg.get("monitor", "val_loss")).lower()
    es_mode = str(es_cfg.get("mode", "min" if "loss" in es_monitor else "max")).lower()
    es_min_delta = float(es_cfg.get("min_delta", 0.0005))
    patience = int(es_cfg.get("patience", 10))
    patience_counter = 0

    history = []
    start_epoch = 1

    if resume and (out_dir / "last_checkpoint.pt").exists():
        ckpt_path = out_dir / "last_checkpoint.pt"
        logger.info("Chế độ RESUME: Đang khôi phục trạng thái từ %s...", ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception as e:
                logger.warning("Không thể khôi phục optimizer state: %s", e)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_f1 = float(ckpt.get("best_f1", -1.0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_threshold = float(ckpt.get("best_threshold", 0.5))
        best_epoch = int(ckpt.get("best_epoch", -1))
        if (out_dir / "training_summary.json").exists():
            try:
                old_summary = json.loads(
                    (out_dir / "training_summary.json").read_text(encoding="utf-8")
                )
                history = old_summary.get("history", [])
            except Exception:
                pass
        logger.info(
            "Tiếp tục huấn luyện từ epoch %d/%d (Best F1 trước đó: %.4f | Val Loss: %.4f)",
            start_epoch,
            epochs,
            best_f1,
            best_val_loss,
        )

    logger.info(
        "Cấu hình Early Stopping: enabled=%s, monitor=%s, mode=%s, min_delta=%.5f, patience=%d",
        es_enabled,
        es_monitor,
        es_mode,
        es_min_delta,
        patience,
    )
    logger.info("Bắt đầu huấn luyện từ epoch %d đến %d...", start_epoch, epochs)
    for epoch in range(start_epoch, epochs + 1):
        if (time.perf_counter() - t_start) > time_budget_s:
            logger.warning(
                "Đã chạm giới hạn thời gian (time budget %ds). Dừng train an toàn.", time_budget_s
            )
            break

        model.train()
        train_loss = 0.0
        n_batches = 0
        ep_t0 = time.perf_counter()

        optimizer.zero_grad()
        for b_idx, batch in enumerate(train_loader):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                if use_supcon:
                    logits, labels, ha, hb = forward_batch_with_embeddings(model, batch, model_id)
                    targets = (
                        labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
                        if label_smoothing > 0.0
                        else labels
                    )
                    cls_loss = classification_loss(logits, targets, labels)
                    s_loss = supcon_loss(ha, hb, labels, temperature=supcon_temperature)
                    loss = (cls_loss + supcon_weight * s_loss) / grad_accum
                else:
                    logits, labels = forward_batch(model, batch, model_id)
                    targets = (
                        labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
                        if label_smoothing > 0.0
                        else labels
                    )
                    loss = classification_loss(logits, targets, labels) / grad_accum

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(train_loader):
                max_norm = float(tr_cfg.get("max_grad_norm", 5.0))
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
                    optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * grad_accum
            n_batches += 1

            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == len(train_loader):
                pct = ((b_idx + 1) / len(train_loader)) * 100.0
                elapsed = time.perf_counter() - ep_t0
                speed = ((b_idx + 1) * batch_size) / max(elapsed, 1e-4)
                logger.info(
                    "Epoch %d/%d [%5.1f%%] | Batch %4d/%4d | Loss: %.4f | Speed: %.1f pairs/s",
                    epoch,
                    epochs,
                    pct,
                    b_idx + 1,
                    len(train_loader),
                    train_loss / n_batches,
                    speed,
                )
                sys.stdout.flush()

        train_loss /= max(n_batches, 1)

        # Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_trues = []

        with torch.no_grad():
            for batch in val_loader:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits, labels = forward_batch(model, batch, model_id)
                    if label_smoothing > 0.0:
                        smooth_labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
                        v_loss = criterion(logits, smooth_labels)
                    else:
                        v_loss = criterion(logits, labels)
                val_loss += v_loss.item()
                probs = torch.sigmoid(logits).cpu().numpy().tolist()
                val_preds.extend(probs)
                val_trues.extend(labels.cpu().numpy().tolist())

        val_loss /= max(len(val_loader), 1)
        val_preds_arr = np.array(val_preds)
        val_trues_arr = np.array(val_trues)

        opt_t, opt_f1 = find_optimal_threshold(val_trues_arr, val_preds_arr)
        metrics = compute_metrics(val_trues_arr, val_preds_arr, threshold=opt_t)
        ep_time = time.perf_counter() - ep_t0

        logger.info(
            "Epoch %d HOÀN TẤT (%.1fs) | Train Loss: %.4f | Val Loss: %.4f | Val F1: %.4f (threshold=%.2f)",
            epoch,
            ep_time,
            train_loss,
            val_loss,
            opt_f1,
            opt_t,
        )

        # Cập nhật Learning Rate Scheduler sau mỗi epoch
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        next_lr = optimizer.param_groups[0]["lr"]
        logger.info(
            "Learning Rate Epoch %d: %.6f -> Next Epoch LR: %.6f", epoch, current_lr, next_lr
        )

        ep_record = {
            "epoch": epoch,
            "lr": round(current_lr, 6),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_f1": round(opt_f1, 4),
            "optimal_threshold": round(opt_t, 4),
            "metrics": metrics,
            "elapsed_s": round(ep_time, 1),
        }
        history.append(ep_record)

        # Checkpointing
        last_ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_f1": best_f1,
            "best_val_loss": best_val_loss,
            "best_threshold": best_threshold,
            "cfg": cfg,
        }
        torch.save(last_ckpt, out_dir / "last_checkpoint.pt")

        # SWA snapshots (opt-in): lưu model_state mỗi epoch để averaging ở hậu xử lý.
        # Mặc định tắt nên không làm thay đổi hành vi các experiment hiện có.
        swa_cfg = cfg.get("swa", {})
        if bool(swa_cfg.get("enabled", False)) and epoch >= int(swa_cfg.get("start_epoch", 1)):
            swa_dir = out_dir / str(swa_cfg.get("dir", "swa"))
            swa_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict()},
                swa_dir / f"epoch_{epoch:03d}.pt",
            )

        # Đánh giá tiêu chí cải thiện Early Stopping
        improved = False
        if "loss" in es_monitor:
            if es_mode == "min":
                if (best_val_loss - val_loss) > es_min_delta:
                    improved = True
            else:
                if (val_loss - best_val_loss) > es_min_delta:
                    improved = True
        else:
            if (opt_f1 - best_f1) > es_min_delta:
                improved = True

        if val_loss < best_val_loss:
            best_val_loss = val_loss

        if opt_f1 > best_f1:
            best_f1 = opt_f1
            best_threshold = opt_t
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "best_f1": best_f1,
                    "best_val_loss": best_val_loss,
                    "best_threshold": best_threshold,
                    "metrics": metrics,
                    "cfg": cfg,
                },
                out_dir / "best_checkpoint.pt",
            )
            logger.info(
                ">>> Đã lưu BEST CHECKPOINT tại epoch %d (Val F1: %.4f | Val Loss: %.4f)",
                epoch,
                best_f1,
                val_loss,
            )

        if improved:
            patience_counter = 0
            logger.info("Tiêu chí %s cải thiện (patience reset về 0).", es_monitor)
        else:
            patience_counter += 1
            logger.info(
                "Tiêu chí %s không cải thiện rõ rệt (%d/%d epochs).",
                es_monitor,
                patience_counter,
                patience,
            )
            if es_enabled and patience_counter >= patience:
                logger.info(
                    "Early stopping kích hoạt sau %d epoch liên tiếp không cải thiện.", patience
                )
                break

    # Lưu training summary
    summary = {
        "experiment_id": exp_id,
        "model_id": model_id,
        "best_epoch": best_epoch,
        "best_f1": round(best_f1, 4),
        "best_threshold": round(best_threshold, 4),
        "total_training_time_s": round(time.perf_counter() - t_start, 1),
        "history": history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 50)
    print("TRAINING HOÀN TẤT!")
    print(
        f"Best Epoch: {best_epoch} | Best Val F1: {best_f1:.4f} (Threshold: {best_threshold:.4f})"
    )
    print(f"Checkpoint lưu tại: {out_dir / 'best_checkpoint.pt'}")
    print("=" * 50)
    return summary


def evaluate_model(
    cfg: dict[str, Any],
    device: torch.device,
    limit_test: int | None = None,
) -> dict[str, Any]:
    """Đánh giá mô hình tốt nhất trên tập test với ngưỡng threshold tối ưu."""
    exp_id = cfg.get("experiment", {}).get("id", "EXP-BCB").lower().replace("-", "_")
    out_dir = Path("results") / exp_id
    ckpt_path = out_dir / "best_checkpoint.pt"

    if not ckpt_path.exists():
        logger.warning("Không tìm thấy %s, thử dùng last_checkpoint.pt...", ckpt_path)
        ckpt_path = out_dir / "last_checkpoint.pt"

    assert ckpt_path.exists(), f"Không tìm thấy checkpoint tại {out_dir}"
    ckpt = torch.load(ckpt_path, map_location=device)
    threshold = float(ckpt.get("best_threshold", 0.5))

    model, tokenizer = build_model(cfg, device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model_id = str(cfg.get("model", {}).get("id", "M1")).upper()

    logger.info("Đang nạp tập test (limit=%s)...", limit_test)
    test_pairs = load_pairs_data(cfg, split="test", max_samples=limit_test)

    ast_store = None
    if model_id == "M3":
        cache_path = find_feature_resource("bcb_ast_cache.npz")
        if cache_path is not None:
            ast_store = ASTTreeStore.build({}, cache_path=cache_path, verbose=False)

    cpg_dir = setup_cpg_export_dir() if model_id == "M4" else None

    collate = get_collate_fn(cfg, model_id, tokenizer, device, ast_store=ast_store, cpg_dir=cpg_dir)
    eval_batch = 32
    if model_id in ("M1", "M2") and bool(
        cfg.get("tokenizer", {}).get("chunking", {}).get("enabled", False)
    ):
        eval_batch = int(cfg["tokenizer"]["chunking"].get("eval_batch_size", 8))
        logger.info("Chunking bat: giam eval batch size xuong %d de tranh OOM VRAM", eval_batch)
    test_loader = DataLoader(
        BCBPairDataset(test_pairs), batch_size=eval_batch, shuffle=False, collate_fn=collate
    )

    tr_cfg = cfg.get("training", {})
    use_amp = bool(tr_cfg.get("mixed_precision", False)) and (device.type == "cuda")

    preds, trues = [], []
    with torch.no_grad():
        for batch in test_loader:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, labels = forward_batch(model, batch, model_id)
            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            preds.extend(probs)
            trues.extend(labels.cpu().numpy().tolist())

    metrics = compute_metrics(np.array(trues), np.array(preds), threshold=threshold)
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n" + "=" * 50)
    print("KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST:")
    print("=" * 50)
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="BigCloneBench Unified Experiment Runner")
    parser.add_argument("--config", type=str, required=True, help="Đường dẫn file cấu hình YAML")
    parser.add_argument(
        "--mode",
        choices=["preflight", "smoke", "diagnostic", "train", "evaluate", "resume"],
        default="preflight",
        help="Chế độ thực thi",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--time-budget-s", type=int, default=10 * 3600, help="Giới hạn thời gian chạy (giây)"
    )
    parser.add_argument("--limit-train", type=int, default=None, help="Giới hạn số mẫu train")
    parser.add_argument("--limit-val", type=int, default=None, help="Giới hạn số mẫu validation")
    parser.add_argument("--limit-test", type=int, default=None, help="Giới hạn số mẫu test")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    set_global_seed(int(cfg.get("experiment", {}).get("seed", 42)))
    device = torch.device(args.device)

    logger.info("Chạy bcb_runner: mode=%s, device=%s", args.mode, device)

    if args.mode == "preflight":
        preflight(cfg, device)
    elif args.mode in ("smoke", "diagnostic"):
        diagnostic(cfg, device)
    elif args.mode in ("train", "resume"):
        train_model(
            cfg=cfg,
            device=device,
            limit_train=args.limit_train,
            limit_val=args.limit_val,
            time_budget_s=args.time_budget_s,
            resume=(args.mode == "resume"),
        )
    elif args.mode == "evaluate":
        evaluate_model(cfg=cfg, device=device, limit_test=args.limit_test)


if __name__ == "__main__":
    main()
