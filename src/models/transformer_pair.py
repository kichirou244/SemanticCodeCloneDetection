from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TransformerPairClassifier(nn.Module):
    def __init__(
        self,
        hf_id: str,
        dropout: float = 0.1,
        encoder: nn.Module | None = None,
        freeze_backbone: bool = False,
        pair_architecture: str = "concat_hA_hB_absdiff_mlp",
        chunk_merge: str = "single",
    ):
        super().__init__()
        self.hf_id = hf_id
        self.freeze_backbone = freeze_backbone
        self.pair_architecture = pair_architecture
        # "single" = đường cũ 2-D; "mean"/"max" = gộp CLS của nhiều chunk (3-D).
        if chunk_merge not in ("single", "mean", "max"):
            raise ValueError(f"chunk_merge không hợp lệ: {chunk_merge}")
        self.chunk_merge = chunk_merge
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(hf_id)
        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False
        hidden = self.encoder.config.hidden_size
        self.hidden_size = hidden

        # Tùy biến số chiều vào dựa trên cơ chế tương tác cặp
        # diff_mul / absdiff_mul / hadamard: [|hA - hB|, hA ⊙ hB] -> 2 * hidden
        # concat_hA_hB_absdiff_mlp (mặc định): [hA, hB, |hA - hB|] -> 3 * hidden
        if pair_architecture in ("diff_mul", "absdiff_mul", "diff_prod", "hadamard_diff", "diff_hadamard"):
            in_features = 2 * hidden
        else:
            in_features = 3 * hidden

        self.head = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        key = prefix + "head.0.weight"
        if key in state_dict:
            in_features = state_dict[key].shape[1]
            if in_features != self.head[0].in_features:
                self.head[0] = nn.Linear(in_features, self.hidden_size).to(state_dict[key].device)
                if in_features == 2 * self.hidden_size:
                    self.pair_architecture = "diff_mul"
                elif in_features == 3 * self.hidden_size:
                    self.pair_architecture = "concat_hA_hB_absdiff_mlp"
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def encode_side(self, inputs: dict) -> torch.Tensor:
        """Một vector CLS cho mỗi hàm. Hỗ trợ input thường, chunking và DFG/GGMA."""
        if "graph_bias" in inputs:
            # GGMA: bias additive [B, 1, L, L] (0 = được attend, -1e4 = bị chặn).
            bias = inputs["graph_bias"]
            if bias.dim() == 3:
                bias = bias.unsqueeze(1)
            enc_inputs = {"input_ids": inputs["input_ids"], "attention_mask": bias}
            if "token_type_ids" in inputs:
                enc_inputs["token_type_ids"] = inputs["token_type_ids"]
            return self.encoder(**enc_inputs).last_hidden_state[:, 0, :]

        if "chunk_mask" not in inputs:
            return self.encoder(**inputs).last_hidden_state[:, 0, :]

        chunk_mask = inputs["chunk_mask"]
        enc_inputs = {k: v for k, v in inputs.items() if k != "chunk_mask"}
        if enc_inputs["input_ids"].dim() != 3:
            # mask được truyền nhưng input vẫn 2-D → bỏ qua mask, đi đường cũ.
            return self.encoder(**enc_inputs).last_hidden_state[:, 0, :]

        bsz, n_chunks, seq_len = enc_inputs["input_ids"].shape
        flat = {k: v.reshape(bsz * n_chunks, seq_len) for k, v in enc_inputs.items()}
        cls = self.encoder(**flat).last_hidden_state[:, 0, :].reshape(bsz, n_chunks, -1)

        valid = chunk_mask.to(dtype=cls.dtype).unsqueeze(-1)  # [B, C, 1]
        if self.chunk_merge == "max":
            neg = torch.full_like(cls, -1e4)
            merged = torch.where(valid > 0, cls, neg).max(dim=1).values
        else:  # mean
            merged = (cls * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return merged

    def pair_representation(self, ha: torch.Tensor, hb: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(ha - hb)
        if self.pair_architecture in ("diff_mul", "absdiff_mul", "diff_prod", "hadamard_diff", "diff_hadamard"):
            # Phiên bản tương tác: [|hA - hB|, hA ⊙ hB]
            prod = ha * hb
            return torch.cat([diff, prod], dim=-1)
        # Phiên bản gốc: [hA, hB, |hA - hB|]
        return torch.cat([ha, hb, diff], dim=-1)

    def forward_with_embeddings(
        self, inputs_a: dict, inputs_b: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trả về (logits, ha, hb) để huấn luyện SupCon mà không encode lại 2 lần."""
        ha = self.encode_side(inputs_a)
        hb = self.encode_side(inputs_b)
        logits = self.head(self.pair_representation(ha, hb)).squeeze(-1)
        return logits, ha, hb

    def forward(self, inputs_a: dict, inputs_b: dict) -> torch.Tensor:
        logits, _, _ = self.forward_with_embeddings(inputs_a, inputs_b)
        return logits

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_tokenizer(hf_id: str) -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(hf_id)


def tokenize_side(tokenizer: AutoTokenizer, codes: list[str], max_length: int) -> tuple[dict, int]:
    enc = tokenizer(
        codes,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    tokens = {k: v for k, v in enc.items()}
    actual = int(enc["attention_mask"].sum(dim=1).max().item()) if "attention_mask" in enc else max_length
    return tokens, min(actual, max_length)
