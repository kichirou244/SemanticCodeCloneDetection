"""Sliding-window tokenization + chunk CLS merging cho M1/M2.

Mục đích: hàm Java dài hơn 512 BPE token bị cắt ở collate thường, làm mất phần cuối
(nguồn gốc của phần lớn FN). Module này chia hàm thành nhiều cửa sổ chồng lấp,
encode từng cửa sổ bằng chung một encoder rồi gộp vector CLS lại thành 1 vector/hàm.

Thiết kế: giữ nguyên hợp đồng batch (inputs_a, inputs_b, labels) của bcb_runner;
tensor input có thêm chiều chunk [B, C, L]. Khi C == 1 và chunking tắt, đường cũ
(2-D) không đổi nên checkpoint exp_m2_dr vẫn load được.
"""

from __future__ import annotations

from typing import Any

import torch


def chunk_token_ids(
    ids: list[int],
    window: int,
    stride: int,
    max_chunks: int,
) -> list[list[int]]:
    """Chia dãy token id thành các cửa sổ chồng lấp, tối đa `max_chunks`.

    Với hàm ngắn hơn `window`: trả đúng 1 chunk = toàn bộ token (không có [CLS]/[SEP],
    hai token đó sẽ được tokenizer thêm khi encode từng chunk).
    """
    ids = list(ids)
    if not ids:
        return [[]]
    if len(ids) <= window:
        return [ids[:window]]

    n_full = (len(ids) - window) // stride + 1
    n = max(1, min(n_full, max_chunks))
    if n == 1:
        return [ids[:window]]
    # Chọn đều từ đầu đến cuối hàm để vẫn thấy được đoạn cuối.
    span = len(ids) - window
    starts = [round(i * span / (n - 1)) for i in range(n)]
    return [ids[s: s + window] for s in starts]


def _encode_chunks(
    code: str,
    tokenizer: Any,
    max_length: int,
    stride: int,
    max_chunks: int,
) -> list[dict]:
    """Encode từng chunk bằng public API của tokenizer (giữ mọi key, kể cả DFG)."""
    window = max_length - 2  # chỗ cho [CLS] và [SEP]
    ids = tokenizer.encode(code, add_special_tokens=False, truncation=False)
    chunks = chunk_token_ids(ids, window, stride, max_chunks)
    encs = []
    for ids_chunk in chunks:
        text = tokenizer.decode(
            ids_chunk, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        enc = tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors=None,
        )
        encs.append(enc)
    return encs


def _stack_chunks(encs: list[dict], max_length: int, pad_id: int) -> dict[str, torch.Tensor]:
    """Đóng gói danh sách dict của một cặp thành tensor [B, C, L] + chunk_mask."""
    batch = len(encs)
    max_chunks = max(len(e) for e in encs)
    flat_encs = [e for sample in encs for e in sample]
    keys = set().union(*(set(e.keys()) for e in flat_encs))
    out: dict[str, torch.Tensor] = {}

    for key in sorted(keys):
        fill = pad_id if key == "input_ids" else 0
        ten = torch.full((batch, max_chunks, max_length), fill, dtype=torch.long)
        for b, enc in enumerate(encs):
            for c, e in enumerate(enc):
                value = e.get(key, [])
                if isinstance(value, torch.Tensor):
                    vals = value.reshape(-1).tolist()
                else:
                    vals = list(value)
                vals = vals[:max_length]
                if vals:
                    ten[b, c, : len(vals)] = torch.tensor(vals, dtype=torch.long)
        out[key] = ten

    mask = torch.zeros(batch, max_chunks, dtype=torch.long)
    for b, enc in enumerate(encs):
        mask[b, : len(enc)] = 1
    out["chunk_mask"] = mask
    return out


def collate_text_pairs_chunked(
    batch: list[Any],
    tokenizer: Any,
    max_length: int = 512,
    stride: int = 384,
    max_chunks: int = 8,
    device: torch.device | None = None,
) -> tuple[dict, dict, torch.Tensor]:
    """Collate có sliding window. Trả cùng bộ 3 tuple với collate_text_pairs."""
    codes_a = [p.func1 for p in batch]
    codes_b = [p.func2 for p in batch]
    labels = torch.tensor([float(p.label) for p in batch], dtype=torch.float32)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0

    encs_a = [_encode_chunks(c, tokenizer, max_length, stride, max_chunks) for c in codes_a]
    encs_b = [_encode_chunks(c, tokenizer, max_length, stride, max_chunks) for c in codes_b]
    inputs_a = _stack_chunks(encs_a, max_length, pad_id)
    inputs_b = _stack_chunks(encs_b, max_length, pad_id)

    if device is not None:
        inputs_a = {k: v.to(device) for k, v in inputs_a.items()}
        inputs_b = {k: v.to(device) for k, v in inputs_b.items()}
        labels = labels.to(device)
    return inputs_a, inputs_b, labels
