"""
Transformer architecture for 250-class ASL recognition.

Ported verbatim from the upstream ``src/live_demo_transformer.py`` /
``src/train_transformer.py`` so the shipped checkpoint loads without a key
mismatch:

    input_proj:  Linear(390 -> 256) + LayerNorm + Dropout(0.3)
    pos_encoder: sinusoidal positional encoding (max_len=200, dropout=0.3)
    transformer: TransformerEncoder(4 layers, 8 heads, dim_ff=512, GELU, batch_first)
    classifier:  Linear(512 -> 256) + GELU + Dropout(0.3) + Linear(256 -> 250)

Pooling concatenates masked mean and masked max over time, exactly as in training.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = MODEL_DIR / "sign_transformer_best.pth"
DEFAULT_LABEL_MAP = MODEL_DIR / "label_map_transformer.json"


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 200, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class SignTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dim_ff: int,
        n_classes: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        # A frame whose features are all zero is treated as padding / missing data,
        # exactly like the training pipeline.
        padding_mask = x.abs().sum(dim=-1) == 0  # (batch, seq_len)

        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        mask_expanded = (~padding_mask).unsqueeze(-1).float()
        x_masked = x * mask_expanded

        lengths = mask_expanded.sum(dim=1).clamp(min=1)
        x_mean = x_masked.sum(dim=1) / lengths

        x_for_max = x_masked.clone()
        x_for_max[padding_mask] = -1e9
        x_max = x_for_max.max(dim=1).values

        x_pooled = torch.cat([x_mean, x_max], dim=1)
        return self.classifier(x_pooled)


@dataclass(frozen=True)
class ModelConfig:
    """Hyper-parameters persisted next to the checkpoint (label_map_transformer.json)."""

    classes: list[str]
    input_dim: int
    seq_len: int
    d_model: int
    n_heads: int
    n_layers: int
    dim_ff: int
    n_classes: int
    dropout: float = 0.3

    @classmethod
    def from_json(cls, path: Path | str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(
            classes=list(raw["classes"]),
            input_dim=int(raw["input_dim"]),
            seq_len=int(raw["seq_len"]),
            d_model=int(raw["d_model"]),
            n_heads=int(raw["n_heads"]),
            n_layers=int(raw["n_layers"]),
            dim_ff=int(raw["dim_ff"]),
            n_classes=int(raw["n_classes"]),
            dropout=float(raw.get("dropout", 0.3)),
        )


def load_model(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
    label_map_path: Path | str = DEFAULT_LABEL_MAP,
    device: str | torch.device = "cpu",
) -> tuple[SignTransformer, ModelConfig]:
    """Build the architecture from the label map and load the checkpoint weights."""
    config = ModelConfig.from_json(label_map_path)

    model = SignTransformer(
        input_dim=config.input_dim,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        dim_ff=config.dim_ff,
        n_classes=config.n_classes,
        dropout=config.dropout,
    )

    state_dict = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config
