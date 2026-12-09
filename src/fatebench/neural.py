"""Training loops: masked-gene pretraining and supervised fine-tuning.

Pretraining runs on a time budget. After the first 20 steps it measures its own speed
and plans how many steps fit, so the learning-rate schedule matches the run that
actually happens on whatever machine runs it. The number of steps and cells seen are
recorded with the results.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import time

import numpy as np
import torch

from .model import (
    CellEncoder,
    EncoderConfig,
    FateClassifier,
    GeneMLP,
    MaskedGeneModel,
    mask_tokens,
    soft_cross_entropy,
)
from .tokenizer import N_SPECIAL


def set_threads() -> int:
    n = int(os.environ.get("FATEBENCH_THREADS", os.cpu_count() or 1))
    torch.set_num_threads(n)
    return n


def heldout_rows(n: int, fraction: float, salt: str = "pretrain-heldout") -> np.ndarray:
    """Deterministic subset of reference cells kept out of pretraining updates."""
    keys = [int(hashlib.sha256(f"{salt}:{i}".encode()).hexdigest()[:8], 16) for i in range(n)]
    return (np.array(keys) % 10_000) < fraction * 10_000


@torch.no_grad()
def _masked_eval(model: MaskedGeneModel, tokens: torch.Tensor, n_genes: int, seed: int, batch: int = 256):
    """Held-out masked-gene loss and top-1 accuracy, with a fixed masking pattern."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    total_loss, total_n, correct = 0.0, 0, 0
    for i in range(0, tokens.shape[0], batch):
        x, y = mask_tokens(tokens[i : i + batch], n_genes, 0.15, g)
        h, _ = model.encoder(x)
        sel = y != -100
        logits = model.head(h[sel])
        total_loss += torch.nn.functional.cross_entropy(logits, y[sel], reduction="sum").item()
        correct += (logits.argmax(1) == y[sel]).sum().item()
        total_n += int(sel.sum())
    model.train()
    return total_loss / max(total_n, 1), correct / max(total_n, 1)


def _frequency_baselines(train_tokens: torch.Tensor, eval_tokens: torch.Tensor, n_genes: int, seed: int):
    """Top-1 accuracy of two trivial guessers on the same held-out masked positions:
    always the most common gene, and the most common gene at that rank position."""
    g = torch.Generator().manual_seed(seed)
    _, y = mask_tokens(eval_tokens, n_genes, 0.15, g)
    genes = train_tokens[train_tokens >= N_SPECIAL] - N_SPECIAL
    unigram = torch.bincount(genes, minlength=n_genes).argmax()
    L = train_tokens.shape[1]
    pos_best = torch.zeros(L, dtype=torch.long)
    for p in range(L):
        col = train_tokens[:, p]
        col = col[col >= N_SPECIAL] - N_SPECIAL
        pos_best[p] = torch.bincount(col, minlength=n_genes).argmax() if col.numel() else unigram
    sel = y != -100
    pos = torch.arange(L).expand_as(y)[sel]
    truth = y[sel]
    return {
        "most_common_gene_acc": float((truth == unigram).float().mean()),
        "most_common_gene_at_rank_acc": float((truth == pos_best[pos]).float().mean()),
    }


def pretrain(tokens: np.ndarray, enc_cfg: EncoderConfig, pcfg: dict, log=print) -> tuple[dict, dict]:
    seed = pcfg["seed"]
    torch.manual_seed(seed)
    held = heldout_rows(tokens.shape[0], pcfg["heldout_fraction"])
    train_tok = torch.from_numpy(tokens[~held]).long()
    eval_tok = torch.from_numpy(tokens[held][:4000]).long()
    model = MaskedGeneModel(enc_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=pcfg["lr"], weight_decay=pcfg["weight_decay"])
    g = torch.Generator().manual_seed(seed)
    budget = pcfg["max_minutes"] * 60.0
    planned = pcfg["max_steps"]
    warm = pcfg["warmup_steps"]
    bs = pcfg["batch_size"]
    n = train_tok.shape[0]
    history = []
    step, epoch, cells_seen = 0, 0, 0
    eval_every = max(planned // 10, 25)

    def lr_at(s: int) -> float:
        if s < warm:
            return pcfg["lr"] * (s + 1) / warm
        progress = min(1.0, (s - warm) / max(planned - warm, 1))
        return pcfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    t_eval = time.time()
    loss0, acc0 = _masked_eval(model, eval_tok, enc_cfg.n_genes, seed + 1)
    eval_seconds = time.time() - t_eval
    history.append({"step": 0, "seconds": 0.0, "heldout_loss": loss0, "heldout_acc": acc0})
    plans, stopped_by, t20 = [], "planned steps", None
    start = time.time()

    def replan(step: int, elapsed: float, per_step: float) -> int:
        # leave time for the ~10 held-out evaluations still to come
        remaining = budget - elapsed - 10 * eval_seconds
        return int(min(pcfg["max_steps"], max(step + remaining / per_step, step + 1)))

    done = False
    while not done:
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            x, y = mask_tokens(train_tok[perm[i : i + bs]], enc_cfg.n_genes, pcfg["mask_rate"], g)
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            loss = model(x, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            cells_seen += x.shape[0]
            elapsed = time.time() - start
            # Plan the step count from measured speed. The first steps run slower, so the
            # plan is redone at steps 100 and 250 from the speed since step 20. All of this
            # happens inside the warm-up, before the cosine schedule starts to decay.
            if step in (20, 100, min(250, warm - 1)) and (step == 20 or t20 is not None):
                if step == 20:
                    t20 = elapsed
                    per_step = elapsed / 20
                else:
                    per_step = (elapsed - t20) / (step - 20)
                planned = replan(step, elapsed, per_step)
                eval_every = max(planned // 10, 25)
                plans.append({"at_step": step, "ms_per_step": round(per_step * 1000, 1), "planned_steps": planned})
                log(f"pretrain: {per_step * 1000:.0f} ms/step at step {step}, planning {planned} steps")
            if elapsed > budget * 1.05:
                stopped_by = "time budget"
                planned = step
            if step % eval_every == 0 or step >= planned:
                hl, ha = _masked_eval(model, eval_tok, enc_cfg.n_genes, seed + 1)
                history.append(
                    {"step": step, "seconds": round(elapsed, 1), "train_loss": loss.item(),
                     "heldout_loss": hl, "heldout_acc": ha}
                )
                log(f"pretrain step {step}/{planned}: heldout loss {hl:.3f}, acc {ha:.3f}")
            if step >= planned:
                done = True
                break
        epoch += 1
    final_loss, final_acc = _masked_eval(model, eval_tok, enc_cfg.n_genes, seed + 1)
    info = {
        "steps": step,
        "planned_steps": planned,
        "epochs": round(cells_seen / n, 2),
        "cells_seen": cells_seen,
        "train_cells": int(n),
        "heldout_cells": int(eval_tok.shape[0]),
        "seconds": round(time.time() - start, 1),
        "budget_seconds": budget,
        "stopped_by": stopped_by,
        "plans": plans,
        "heldout_loss_start": loss0,
        "heldout_loss_end": final_loss,
        "heldout_acc_end": final_acc,
        "chance_acc": 1.0 / enc_cfg.n_genes,
        **_frequency_baselines(train_tok[:20000], eval_tok, enc_cfg.n_genes, seed + 1),
        "history": history,
    }
    return model.encoder.state_dict(), info


def fit_classifier(
    model: torch.nn.Module,
    param_groups: list[dict],
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    X_val: torch.Tensor,
    Y_val: torch.Tensor,
    batch_size: int,
    max_epochs: int,
    patience: int,
    weight_decay: float,
    seed: int,
) -> tuple[torch.nn.Module, dict]:
    """Soft-label training with early stopping on validation loss; keeps the best epoch."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    best, best_state, best_epoch, bad = math.inf, copy.deepcopy(model.state_dict()), 0, 0
    history = []
    n = X_train.shape[0]
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            loss = soft_cross_entropy(model(X_train[idx]), Y_train[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * idx.numel()
        val_loss = soft_cross_entropy(torch.from_numpy(predict_logits(model, X_val)), Y_val).item()
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss})
        if val_loss < best - 1e-4:
            best, best_state, best_epoch, bad = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {
        "best_val_loss": best,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "seconds": round(time.time() - start, 1),
        "history": history,
    }


@torch.no_grad()
def predict_logits(model: torch.nn.Module, X: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    out = [model(X[i : i + batch]) for i in range(0, X.shape[0], batch)]
    return torch.cat(out).numpy()


def predict_proba(model: torch.nn.Module, X: torch.Tensor) -> np.ndarray:
    return torch.softmax(torch.from_numpy(predict_logits(model, X)), dim=-1).numpy().astype(np.float64)


@torch.no_grad()
def embed(encoder: CellEncoder, tokens: torch.Tensor, batch: int = 256) -> np.ndarray:
    encoder.eval()
    out = [encoder.embed(tokens[i : i + batch]) for i in range(0, tokens.shape[0], batch)]
    return torch.cat(out).numpy()


def half_round_trip(model: torch.nn.Module) -> dict:
    """Store weights in float16 and load them back, so the reported numbers come from
    exactly the weights saved to disk. Returns the float16 state dict."""
    half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in half.items()})
    return half


def load_half(model: torch.nn.Module, state: dict) -> torch.nn.Module:
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model


def make_transformer(enc_cfg: EncoderConfig, n_fates: int, encoder_state: dict | None) -> FateClassifier:
    encoder = CellEncoder(enc_cfg)
    if encoder_state is not None:
        encoder.load_state_dict(encoder_state)
    return FateClassifier(encoder, n_fates, dropout=enc_cfg.dropout)


def transformer_groups(model: FateClassifier, encoder_lr: float, head_lr: float) -> list[dict]:
    return [
        {"params": model.encoder.parameters(), "lr": encoder_lr},
        {"params": model.head.parameters(), "lr": head_lr},
    ]


def make_mlp(n_inputs: int, n_fates: int, cfg: dict) -> GeneMLP:
    return GeneMLP(n_inputs, n_fates, hidden=cfg["hidden"], dropout=cfg["dropout"])


def gene_neighbors(encoder_state: dict, gene_names: list[str], markers: list[str], k: int = 5) -> dict:
    """Nearest genes by cosine similarity of learned input embeddings, for a fixed list
    of marker genes. A check of whether pretraining learned co-expression structure."""
    W = encoder_state["tok.weight"].float()[N_SPECIAL:]
    W = torch.nn.functional.normalize(W, dim=1)
    sims = W @ W.T
    out = {}
    for m in markers:
        if m not in gene_names:
            continue
        i = gene_names.index(m)
        s = sims[i].clone()
        s[i] = -2.0
        top = torch.topk(s, k).indices.tolist()
        out[m] = [[gene_names[j], round(float(sims[i, j]), 3)] for j in top]
    return out
