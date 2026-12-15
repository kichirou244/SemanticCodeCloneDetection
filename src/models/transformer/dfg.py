"""DFG + Graph-Guided Masked Attention (GGMA) cho GraphCodeBERT.

Khác với bản `train_sota_pool_dfg.py` dùng ma trận 0/1 (thực ra KHÔNG mask được
gì vì Roberta cộng mask vào score), module này tạo **additive bias** âm:
- 0.0   = được phép attend
- -1e4  = bị chặn

Roberta/RoBERTa nhận attention_mask 4-D [B, 1, L, L]; ta tạo [B, L, L] rồi
`unsqueeze(1)` trong `encode_side()`. Cấu trúc bám theo GraphCodeBERT gốc:
[CLS] + code tokens + [SEP] + các node biến (DFG) + [SEP].
"""

from __future__ import annotations

import re
from typing import Any

import torch

JAVA_KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class",
    "const", "continue", "default", "do", "double", "else", "enum", "extends", "final",
    "finally", "float", "for", "goto", "if", "implements", "import", "instanceof", "int",
    "interface", "long", "native", "new", "package", "private", "protected", "public",
    "return", "short", "static", "strictfp", "super", "switch", "synchronized", "this",
    "throw", "throws", "transient", "try", "void", "volatile", "while", "true", "false",
    "null", "String", "System", "out", "println",
}
BLOCK = -1e4


def extract_dfg_java(code: str, max_vars: int = 32) -> tuple[list[str], list[tuple[int, int]]]:
    """Trích danh sách biến và cạnh luồng dữ liệu (cùng tên → cạnh)."""
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_java as tsjava

        parser = Parser(Language(tsjava.language()))
        tree = parser.parse(bytes(code, "utf8"))

        vars_found: list[str] = []
        var_to_id: dict[str, list[int]] = {}
        edges: set[tuple[int, int]] = set()

        def walk(node) -> None:
            if node.type == "identifier":
                name = code[node.start_byte: node.end_byte]
                if name not in JAVA_KEYWORDS and len(name) > 1 and len(vars_found) < max_vars:
                    idx = len(vars_found)
                    vars_found.append(name)
                    if name in var_to_id:
                        edges.add((var_to_id[name][-1], idx))
                        var_to_id[name].append(idx)
                    else:
                        var_to_id[name] = [idx]
            for child in node.children:
                walk(child)

        walk(tree.root_node)
        return vars_found, sorted(edges)
    except Exception:
        # Dự phòng regex nếu tree-sitter lỗi cú pháp Java.
        vars_found, edges = [], []
        seen: dict[str, int] = {}
        for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", code):
            if tok in JAVA_KEYWORDS or len(tok) <= 1 or len(vars_found) >= max_vars:
                continue
            idx = len(vars_found)
            vars_found.append(tok)
            if tok in seen:
                edges.append((seen[tok], idx))
            seen[tok] = idx
        return vars_found, edges


def build_dfg_inputs(
    code: str,
    tokenizer: Any,
    max_length: int = 512,
    max_vars: int = 32,
) -> dict[str, list[int] | list[list[float]]]:
    """Tạo input_ids + additive graph attention bias [L, L], đã pad tới max_length."""
    variables, edges = extract_dfg_java(code, max_vars=max_vars)
    n_vars = len(variables)

    code_tokens = tokenizer.tokenize(code)[: max_length - n_vars - 3]
    tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
    code_len = len(tokens)

    var_positions: list[int] = []
    for var in variables:
        sub = tokenizer.tokenize(var)
        tokens.append(sub[0] if sub else tokenizer.unk_token)
        var_positions.append(len(tokens) - 1)
    tokens.append(tokenizer.sep_token)

    ids = tokenizer.convert_tokens_to_ids(tokens)
    seq_len = len(ids)
    if seq_len > max_length:  # đề phòng
        ids = ids[:max_length]
        seq_len = max_length

    bias = [[BLOCK] * seq_len for _ in range(seq_len)]

    def allow(i: int, j: int) -> None:
        if 0 <= i < seq_len and 0 <= j < seq_len:
            bias[i][j] = 0.0

    # Code tokens nhìn nhau đầy đủ.
    for i in range(code_len):
        for j in range(code_len):
            allow(i, j)
    # [CLS] là node toàn cục: nhìn và được nhìn bởi mọi token thật.
    for k in range(seq_len):
        allow(0, k)
        allow(k, 0)
    # Node biến: self + token code cùng tên + hàng xóm DFG (hai chiều).
    for i, pos in enumerate(var_positions):
        allow(pos, pos)
        name = variables[i]
        for c_idx, ct in enumerate(code_tokens):
            if name in ct:
                allow(pos, c_idx + 1)
                allow(c_idx + 1, pos)
    for u, v in edges:
        if u < len(var_positions) and v < len(var_positions):
            allow(var_positions[u], var_positions[v])
            allow(var_positions[v], var_positions[u])
    # SEP cuối kết nối toàn bộ.
    for k in range(seq_len):
        allow(seq_len - 1, k)
        allow(k, seq_len - 1)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = ids + [pad_id] * (max_length - seq_len)
    attn = [1] * seq_len + [0] * (max_length - seq_len)
    padded_bias = [[BLOCK] * max_length for _ in range(max_length)]
    for i in range(seq_len):
        padded_bias[i][:seq_len] = bias[i]

    return {"input_ids": ids, "attention_mask": attn, "graph_bias": padded_bias}


def collate_text_pairs_dfg(
    batch: list[Any],
    tokenizer: Any,
    max_length: int = 512,
    max_vars: int = 32,
    device: torch.device | None = None,
) -> tuple[dict, dict, torch.Tensor]:
    """Collate cho M2 + DFG/GGMA; trả cùng bộ 3 tuple với runner."""
    inputs_a = [build_dfg_inputs(p.func1, tokenizer, max_length, max_vars) for p in batch]
    inputs_b = [build_dfg_inputs(p.func2, tokenizer, max_length, max_vars) for p in batch]
    labels = torch.tensor([float(p.label) for p in batch], dtype=torch.float32)

    def stack(seq: list[dict]) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor([x["input_ids"] for x in seq], dtype=torch.long),
            "attention_mask": torch.tensor([x["attention_mask"] for x in seq], dtype=torch.long),
            "graph_bias": torch.tensor([x["graph_bias"] for x in seq], dtype=torch.float32),
        }

    a, b = stack(inputs_a), stack(inputs_b)
    if device is not None:
        a = {k: v.to(device) for k, v in a.items()}
        b = {k: v.to(device) for k, v in b.items()}
        labels = labels.to(device)
    return a, b, labels
