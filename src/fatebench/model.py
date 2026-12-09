"""A small BERT-style encoder over rank-encoded cells, plus the heads used on it.

Same recipe as Geneformer: gene tokens in rank order, learned position embeddings,
a pre-norm transformer encoder, masked gene prediction for pretraining, and a mean
of the output vectors as the cell embedding. Sized to train on two CPU cores.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .tokenizer import EMPTY, MASK, N_SPECIAL, PAD


@dataclass
class EncoderConfig:
    n_genes: int
    context_length: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.1

    @property
    def vocab_size(self) -> int:
        return self.n_genes + N_SPECIAL

    def to_dict(self) -> dict:
        return asdict(self)


class CellEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD)
        self.pos = nn.Embedding(cfg.context_length, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=cfg.n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[PAD].zero_()

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens: (batch, length) int64. Returns hidden states and the padding mask."""
        pad = tokens == PAD
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        h = self.tok(tokens) + self.pos(positions)[None, :, :]
        h = self.encoder(h, src_key_padding_mask=pad)
        return self.norm(h), pad

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Cell embedding: mean of output vectors over non-padding positions."""
        h, pad = self.forward(tokens)
        keep = (~pad).unsqueeze(-1).to(h.dtype)
        return (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)


class MaskedGeneHead(nn.Module):
    """Predicts which gene sits at a masked position. Output weights are tied to the
    input gene embeddings, as in BERT."""

    def __init__(self, encoder: CellEncoder):
        super().__init__()
        d = encoder.cfg.d_model
        self.transform = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.encoder = encoder
        self.bias = nn.Parameter(torch.zeros(encoder.cfg.n_genes))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        gene_weights = self.encoder.tok.weight[N_SPECIAL:]  # gene tokens only
        return self.transform(h) @ gene_weights.T + self.bias


class MaskedGeneModel(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.encoder = CellEncoder(cfg)
        self.head = MaskedGeneHead(self.encoder)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """targets: gene index (0..n_genes-1) at masked positions, -100 elsewhere."""
        h, _ = self.encoder(tokens)
        sel = targets != -100
        logits = self.head(h[sel])
        return nn.functional.cross_entropy(logits, targets[sel])


def mask_tokens(
    tokens: torch.Tensor, n_genes: int, rate: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT masking on gene positions: of the chosen positions, 80% become MASK,
    10% a random gene and 10% stay as they are. At least one position per cell."""
    is_gene = tokens >= N_SPECIAL
    u = torch.rand(tokens.shape, generator=generator)
    chosen = is_gene & (u < rate)
    # guarantee one masked position per cell that has any gene
    has_gene = is_gene.any(1)
    none_chosen = has_gene & ~chosen.any(1)
    if none_chosen.any():
        scores = torch.where(is_gene, u, torch.full_like(u, 2.0))
        first = scores.argmin(1)
        rows = torch.nonzero(none_chosen).squeeze(1)
        chosen[rows, first[rows]] = True
    targets = torch.full_like(tokens, -100)
    targets[chosen] = tokens[chosen] - N_SPECIAL
    corrupted = tokens.clone()
    action = torch.rand(tokens.shape, generator=generator)
    to_mask = chosen & (action < 0.8)
    to_random = chosen & (action >= 0.8) & (action < 0.9)
    corrupted[to_mask] = MASK
    n_rand = int(to_random.sum())
    if n_rand:
        corrupted[to_random] = (
            torch.randint(0, n_genes, (n_rand,), generator=generator) + N_SPECIAL
        ).to(corrupted.dtype)
    return corrupted, targets


class FateClassifier(nn.Module):
    """Encoder plus a linear head over the mean-pooled cell embedding."""

    def __init__(self, encoder: CellEncoder, n_fates: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.cfg.d_model, n_fates)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.encoder.embed(tokens)))


class GeneMLP(nn.Module):
    """Supervised baseline on standardized gene expression, no pretraining."""

    def __init__(self, n_inputs: int, n_fates: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(n_inputs, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_fates),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a target distribution (each row sums to 1)."""
    return -(target * torch.log_softmax(logits, dim=-1)).sum(-1).mean()


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


__all__ = [
    "EMPTY",
    "MASK",
    "PAD",
    "CellEncoder",
    "EncoderConfig",
    "FateClassifier",
    "GeneMLP",
    "MaskedGeneModel",
    "count_parameters",
    "mask_tokens",
    "soft_cross_entropy",
]
