# Semantic Code Clone Detection — Phát hiện trùng lặp mã nguồn ngữ nghĩa

Dự án nghiên cứu và đánh giá thực nghiệm các phương pháp học sâu trong bài toán **phát hiện trùng lặp mã nguồn ngữ nghĩa (semantic code clone detection)**. Luồng công việc gồm hai giai đoạn:

1. **Khảo sát 4 phương pháp đại diện** (biểu diễn token, token+DFG, cây AST, đồ thị CPG) trên cùng một protocol.
2. **Chọn 2 phương pháp tốt nhất (M1 CodeBERT, M2 GraphCodeBERT)** để phân tích sâu: cơ chế tương tác cặp, hiệu chỉnh xác suất,选题 kỹ thuật nâng cao (focal loss, augmentation, SupCon, fusion) và kiểm chứng thống kê.

---

## 1. Tập dữ liệu

| Bộ dữ liệu | Ngôn ngữ | Vai trò | Quy mô |
| :--- | :--- | :--- | :--- |
| **BigCloneBench** (CodeXGLUE) | Java | Huấn luyện / kiểm định / kiểm thử chính | Train 30.000 cặp, Validation 3.000 cặp, Test 5.000 cặp (cân bằng 1:1 clone : non-clone) |
| **CODER HUSC** | C/C++ | Kiểm thử chéo ngôn ngữ (zero-shot) | 400 cặp bài nộp sinh viên, phân tầng Type-1/2/ST3 (50), MT3 (30), Type-4 (120), Non-clone (200) |
| **MOSS service** | Java | Baseline ngoài (fingerprint) | Cùng 5.000 cặp test BigCloneBench, nộp 912 hàm Java unique lên `moss.stanford.edu` |

Protocol dùng chung: chỉ lấy các cặp clone/non-clone đầu tiên theo thứ tự bản ghi đến khi đủ số lượng, xáo trộn bằng seed 42; token tối đa 512; ngưỡng quyết định luôn chọn trên validation, test chỉ đánh giá một lần.

---

## 2. Bốn phương pháp khảo sát

| Mã | Phương pháp | Biểu diễn | Kiến trúc | Đặc tả chính |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | CodeBERT | Chuỗi token | Transformer encoder (RoBERTa-base) siamese | BPE tokenizer, CLS pooling, head MLP |
| **M2** | GraphCodeBERT | Token + luồng dữ liệu (DFG) | Transformer + graph-guided masked attention | Tích hợp quan hệ "giá trị đến từ đâu" giữa các biến |
| **M3** | ASTNN | Cây cú pháp trừu tượng | RvNN + Bi-GRU | Cắt cây AST theo câu lệnh (statement trees) |
| **M4** | CPG-GNN | Đồ thị thuộc tính chương trình | GAT 3 tầng | AST + CFG + CDG + DDG từ Joern |

### 2.1. Kết quả sàng lọc trên BigCloneBench (5.000 cặp)

| Phiên bản | F1 | Precision | Recall | Ghi chú |
| :--- | ---: | ---: | ---: | :--- |
| M1 fine-tuning toàn bộ | 0,9293 | 0,9679 | 0,8936 | Trước tuning |
| M2 fine-tuning toàn bộ | 0,9272 | 0,9812 | 0,8788 | Trước tuning |
| M3 fine-tuning toàn bộ | 0,6561 | 0,5200 | 0,8888 | Bị hạn chế bởi cây AST sâu |
| M4 fine-tuning toàn bộ | 0,6667 | 0,5000 | 1,0000 | Dự đoán gần như toàn bộ là clone |

### 2.2. Quyết định chọn 2 phương pháp

M1 và M2 vượt trội rõ rệt (~0,93 so với 0,65–0,67 của M3/M4) và có cùng họ kiến trúc **Bi-Encoder siamese**, nên chúng được chọn để khảo sát chuyên sâu. M3/M4 vẫn được giữ lại trong repo để đối chiếu, nhưng không tiếp tục tối ưu trong giai đoạn 2. Trên tập CODER HUSC (C/C++), M3 có F1 0,7066 — cao hơn M1/M2 — nhưng protocol chính của đề tài là BigCloneBench nên không đổi lựa chọn.

---

## 3. Pipeline chuyên sâu cho M1 và M2

```
Cặp Java (func1, func2)
  → Tokenize (max 512, padding động)
  → Encoder siamese (CodeBERT hoặc GraphCodeBERT) → hA, hB (CLS, 768 chiều)
  → DiffMul: v = [|hA−hB|, hA⊙hB] (1536 chiều, đối xứng)
  → Head MLP: Linear(1536→768) → Tanh → Dropout → Linear(768→1) → logit
  → Huấn luyện: BCE + label smoothing 0,05, AdamW, CosineLR, AMP FP16
  → Calibration isotonic trên validation + ngưỡng 5-fold OOF
  → Đánh giá test: F1, Precision, Recall, AUC, bootstrap CI, McNemar
```

Các kỹ thuật đã thử trong giai đoạn 2:

| Kỹ thuật | Mô tả ngắn | Kết luận |
| :--- | :--- | :--- |
| **DiffMul** | Thay `[hA, hB, |hA−hB|]` bằng `[|hA−hB|, hA⊙hB]`, giảm 33,3% chiều đầu vào | M2 F1 0,9631 |
| **Calibration isotonic + OOF** | Hiệu chỉnh score và chọn ngưỡng 5-fold trên validation | Ổn định ngưỡng (ECE≈0), giữ nguyên F1 |
| **SWA** | Trung bình checkpoint best+last | Không cải thiện val OOF → bỏ qua |
| **Focal BCE** | Giảm trọng số negative dễ | Dùng trong các bản B5+B6 / Best+ |
| **Augmentation giữ nhãn** | Xóa comment, đổi tên identifier thành `v0`, `v1`, … | Giảm FN nhưng làm M1 tụt (mất tín hiệu lexical) |
| **SupCon** | Loss tương phản trên CLS: kéo clone lại gần, đẩy non-clone ra | M1 +0,0054 (thuần); M2 gần trung tính |
| **Ensemble xác suất** | `w·p1 + (1−w)·p2`, trọng số chọn trên OOF | Thua M2 đơn lẻ |
| **Fusion nối vector** | `v = [v_M1, v_M2] ∈ R^3072`, train head MLP mới, freeze 2 encoder | F1 0,9693, AUC 0,9881; không vượt M2 có ý nghĩa (p=0,40) |

### 3.1. Kết quả cuối cùng trên BigCloneBench test (5.000 cặp)

| Mô hình | Phương pháp | Ngưỡng | F1 | Precision | Recall | TP | TN | FP/FN | AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | Best (LR 1e-5, WD 0,05, dropout 0,2) | 0,10 | 0,9668 | 0,9717 | 0,9620 | 2405 | 2430 | 70/95 | 0,9846 |
| M1 | DiffMul | 0,12 | 0,9583 | 0,9759 | 0,9412 | 2353 | 2442 | 58/147 | 0,9753 |
| M1 | DiffMul + SupCon | 0,20 | 0,9637 | 0,9833 | 0,9448 | 2362 | 2460 | 40/138 | 0,9816 |
| M1 | DiffMul + Focal BCE + Augmentation + SupCon | 0,50 | 0,9549 | 0,9711 | 0,9392 | 2348 | 2430 | 70/152 | 0,9720 |
| M1 | Best + Focal BCE + Augmentation + SupCon | 0,58 | 0,9577 | 0,9791 | 0,9372 | 2343 | 2450 | 50/157 | 0,9699 |
| M2 | Best (LR 2e-5, WD 0,05, dropout 0,3) | 0,52 | **0,9707** | 0,9876 | 0,9544 | 2386 | 2470 | 30/114 | 0,9838 |
| M2 | DiffMul | 0,14 | 0,9631 | 0,9817 | 0,9452 | 2363 | 2456 | 44/137 | 0,9845 |
| M2 | DiffMul + SupCon | 0,44 | 0,9629 | 0,9874 | 0,9396 | 2349 | 2470 | 30/151 | 0,9838 |
| M2 | DiffMul + Focal BCE + Augmentation + SupCon | 0,46 | 0,9649 | 0,9778 | 0,9524 | 2381 | 2446 | 54/119 | 0,9783 |
| M2 | Best + Focal BCE + Augmentation + SupCon | 0,56 | 0,9568 | 0,9848 | 0,9304 | 2326 | 2464 | 36/174 | 0,9791 |
| M1+M2 | Fusion (nối vector, head MLP) | 0,16 | 0,9693 | 0,9804 | 0,9584 | 2396 | 2452 | 48/104 | **0,9881** |
| MOSS | Service Stanford, fingerprint (`score > 0,01`) | 0,01 | 0,0299 | 0,9268 | 0,0152 | 38 | 2497 | 3/2462 | — |

**Cấu hình tốt nhất: M2 Best — F1 0,9707.** Mức cải thiện của các kỹ thuật nâng cao chưa có ý nghĩa thống kê (McNemar p ≈ 0,29–0,40). MOSS chỉ bắt 38/2.500 clone, xác nhận fingerprint gần như không nhận diện được semantic clone Type-3/4.

### 3.2. Phân tích biểu diễn (SupCon)

Trực quan hóa cosine giữa hai vector CLS trên 5.000 cặp:

| Phiên bản | Cos clone | Cos non-clone | AUC (chỉ dùng cosine) |
| :--- | ---: | ---: | ---: |
| M1 DiffMul | 0,9108 | 0,0545 | 0,9515 |
| M1 DiffMul + SupCon | 0,9650 | 0,4674 | 0,9652 |
| M2 DiffMul | 0,9026 | 0,1542 | 0,9683 |
| M2 DiffMul + SupCon | 0,9703 | 0,5504 | 0,9761 |

SupCon kéo vector của cặp clone gần lại rõ rệt nhưng cũng làm non-clone gần hơn — giải thích vì sao recall tăng trong khi precision giảm.

---

## 4. Cấu trúc dự án

```text
SemanticCodeCloneDetection/
├── configs/                       # Cấu hình YAML
│   ├── tuning/                    # exp_m1/m2_diffmul.yaml, _b5b6.yaml,
│   │                              # _best_plus.yaml, _diffmul_supcon.yaml
│   └── datasets/, models/         # Cấu hình dataset/backbone
├── data/                          # Dữ liệu thô/đã xử lý (không commit bản lớn)
├── notebooks/                     # Notebook Kaggle mirror (train, postprocess, ablation, viz)
├── reports/                       # Báo cáo PDF/DOCX + figures (không commit theo .gitignore)
├── results/                       # JSON/MD metrics, logits (.npy), checkpoint (.pt bị ignore)
│   ├── exp_m1_*/ exp_m2_*/        # Kết quả từng phiên bản M1/M2
│   ├── exp_diffmul_postprocess*/  # Calibration + OOF + ensemble
│   ├── exp_fusion_m1m2/           # Fusion nối vector
│   ├── exp_selection_opt/         # Validation mở rộng 10k + stacking
│   ├── supcon_pure/               # Phân bố embedding SupCon thuần
│   └── exp_moss_service_bcb*/     # Baseline MOSS service
├── scripts/
│   ├── README.md                  # Hướng dẫn từng script
│   ├── postprocess_diffmul.py     # A1 calibration + A2 SWA + A3 ensemble
│   ├── optimize_selection.py      # Validation 10k + stacking
│   ├── run_fusion_m1m2.py         # Fusion feature-level
│   ├── analyze_supcon_pure.py     # Phân bố embedding có/không SupCon
│   ├── eval_moss_bcb.py           # Chạy MOSS service trên BCB test 5k
│   ├── generate_*_nb.py           # Sinh notebook Kaggle
│   └── monitor_*_kernel.py        # Theo dõi/tải output Kaggle
├── src/
│   ├── experiments/bcb_runner.py  # Trình điều phối huấn luyện (có cờ loss/aug/supcon/swa)
│   ├── models/                    # transformer_pair.py, astnn/, cpg_gnn/, losses.py, moss_service.py
│   ├── augmentation/              # Augmentation giữ nhãn (rename identifier, xóa comment)
│   ├── postprocess/               # calibration, inference, metrics, averaging, selection, fusion, embeddings
│   ├── data/                      # Loader BigCloneBench + dataset cặp
│   └── representations/           # Trích xuất AST/CPG
├── tests/                         # Unit tests
├── requirements.txt
└── README.md
```

---

## 5. Hướng dẫn chạy

```bash
# Môi trường
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tái hiện các bước chính (train nặng nên chạy trên Kaggle GPU qua notebook trong `notebooks/`):

```bash
# Huấn luyện một cấu hình mới
python -m src.experiments.bcb_runner --config configs/tuning/exp_m2_diff_mul.yaml --mode train --device cuda
python -m src.experiments.bcb_runner --config configs/tuning/exp_m2_diff_mul.yaml --mode evaluate --device cuda

# Hậu xử lý (calibration + SWA + ensemble)
python scripts/postprocess_diffmul.py --out-dir results/exp_diffmul_postprocess

# Fusion M1+M2 (cần embedding cache)
python scripts/run_fusion_m1m2.py

# Phân bố embedding có/không SupCon
python scripts/analyze_supcon_pure.py

# MOSS service (cần MOSS_USER_ID hoặc --user-id; KHÔNG hardcode trong repo)
python scripts/eval_moss_bcb.py --user-id <MOSS_USER_ID>
```

Notebook Kaggle được sinh bằng各 `scripts/generate_*_nb.py`, giải nén mã nguồn vào `/kaggle/working/project`, dùng dataset Kaggle đã upload cho parquet/checkpoint, và tự động bundle kết quả về `results/`.

---

## 6. Trạng thái và hướng tiếp theo

- **Đã hoàn tất:** sàng lọc 4 phương pháp; chọn M1/M2; DiffMul + calibration; SWA; ensemble/fusion; focal+augmentation+SupCon; ablation SupCon thuần; phân bố embedding; MOSS baseline.
- **Hạn chế:** validation 3k và test 5k chọn siêu tham số khác nhau (dù mở rộng validation lên 10k); augmentation làm M1 giảm; SupCon đánh đổi precision lấy recall; mọi cải tiến mới đều chưa vượt M2 Best có ý nghĩa thống kê.
- **Hướng tiếp theo:** hard negative mining (OHEM) để giảm FP; LoRA/PEFT cho M1; adapter cross-encoder để fusion ở mức biểu diễn; thu thập validation lớn hơn và đại diện hơn cho test.
