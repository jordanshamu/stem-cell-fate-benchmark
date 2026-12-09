"""The benchmark protocol.

Validation stage: every model is trained on training clones; its settings are chosen on
validation log loss from the grid in the config; the chosen settings, the saved weights
and their hashes are written to results/frozen.json.

Test stage: refuses to run unless the config, the splits and the saved weights match
frozen.json. Scores every model once on test clones. A second test run of the same model
needs a written reason, which is logged.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import baselines, metrics, neural, provenance
from .config import config_hash, sha256_file
from .features import Features, GeneScaler
from .labels import label_matrix
from .model import EncoderConfig
from .prepare import load_prepared
from .splits import reference_mask
from .tokenizer import rank_tokens

ARMS = [
    "prior",
    "knn_pca",
    "logreg_pca",
    "logreg_genes",
    "mlp_genes",
    "xfmr_probe",
    "xfmr_scratch",
    "xfmr_pretrained",
]
SIMPLE_BASELINES = ["knn_pca", "logreg_pca", "logreg_genes"]
SAVED_NEURAL = {"mlp_genes", "xfmr_scratch", "xfmr_pretrained"}
NEEDS_ENCODER = {"xfmr_probe", "xfmr_pretrained"}


class ProtocolError(RuntimeError):
    """Raised when a run would break the validation/test protocol."""


@dataclass
class Context:
    cfg: dict
    results_dir: Path
    models_dir: Path
    data: dict
    fates: list[str]
    i_neu: int
    i_mono: int
    rows: dict
    Y: dict
    clones: dict
    feats: Features
    ref_rows: np.ndarray
    enc_cfg: EncoderConfig
    log: callable = print
    _cache: dict = field(default_factory=dict)

    def pcs(self, split: str) -> np.ndarray:
        return self._cached(("pcs", split), lambda: self.feats.pcs(self.rows[split]))

    def genes(self, split: str) -> np.ndarray:
        return self._cached(("genes", split), lambda: self.feats.genes(self.rows[split]))

    def tokens(self, split: str) -> torch.Tensor:
        return self._cached(
            ("tok", split),
            lambda: torch.from_numpy(
                rank_tokens(self.data["X"][self.rows[split]], self.medians, self.enc_cfg.context_length)
            ).long(),
        )

    @property
    def medians(self) -> np.ndarray:
        return self.data["genes"]["nonzero_median"].to_numpy()

    def _cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]


def build_context(cfg: dict, results_dir: Path, models_dir: Path, log=print) -> Context:
    data = load_prepared(Path(cfg["data"]["processed_dir"]))
    table = data["labels"]
    fates = data["fates"]
    rows, Y, clones = {}, {}, {}
    for s in ("train", "val", "test"):
        t = table[table["split"] == s]
        rows[s] = t["cell"].to_numpy()
        Y[s] = label_matrix(t, fates)
        clones[s] = t["clone"].to_numpy()
    ref_rows = np.flatnonzero(reference_mask(data["obs"]["split"].to_numpy()))
    fc = cfg["features"]
    feats = Features(data["X"], ref_rows, fc["n_pcs"], fc["reference_sample"], fc["seed"])
    enc_cfg = EncoderConfig(
        n_genes=data["X"].shape[1], context_length=cfg["tokenizer"]["context_length"], **cfg["encoder"]
    )
    lc = cfg["labels"]
    return Context(
        cfg=cfg,
        results_dir=results_dir,
        models_dir=models_dir,
        data=data,
        fates=fates,
        i_neu=fates.index(lc["neutrophil_label"]),
        i_mono=fates.index(lc["monocyte_label"]),
        rows=rows,
        Y=Y,
        clones=clones,
        feats=feats,
        ref_rows=ref_rows,
        enc_cfg=enc_cfg,
        log=log,
    )


# ---------------------------------------------------------------- arms


def _select(candidates: list[dict]) -> dict:
    return min(candidates, key=lambda c: c["val_log_loss"])


def _logreg_arm(ctx: Context, Xtr, Xev, grid: list[float], stage: str, chosen: dict | None):
    mi = ctx.cfg["baselines"]["max_iter"]
    cands, fitted, search = None, {}, 0.0
    if stage == "val":
        cands = []
        for C in grid:
            t0 = time.time()
            model = baselines.SoftLogReg(C, mi).fit(Xtr, ctx.Y["train"])
            fitted[C] = (model, time.time() - t0)
            search += fitted[C][1]
            cands.append({"C": C, "val_log_loss": metrics.log_loss(model.predict(Xev), ctx.Y["val"]),
                          "converged": model.converged})
        chosen = {"C": _select(cands)["C"]}
    if chosen["C"] in fitted:
        model, train_seconds = fitted[chosen["C"]]
    else:
        t0 = time.time()
        model = baselines.SoftLogReg(chosen["C"], mi).fit(Xtr, ctx.Y["train"])
        train_seconds = time.time() - t0
    t1 = time.time()
    P = model.predict(Xev)
    return P, chosen, cands, {"train_seconds": train_seconds, "search_seconds": search or train_seconds,
                              "predict_seconds": time.time() - t1, "converged": model.converged}


def _encoder_state(ctx: Context) -> dict:
    path = ctx.models_dir / "encoder.pt"
    if not path.exists():
        raise ProtocolError("no pretrained encoder at models/encoder.pt; run the validation stage first")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v.float() if v.is_floating_point() else v for k, v in state.items()}


def _probe_features(ctx: Context, split: str) -> np.ndarray:
    def build():
        from .model import CellEncoder

        enc = CellEncoder(ctx.enc_cfg)
        enc.load_state_dict(_encoder_state(ctx))
        return neural.embed(enc, ctx.tokens(split))

    return ctx._cached(("emb", split), build)


def _neural_inputs(ctx: Context, arm: str, split: str) -> torch.Tensor:
    if arm == "mlp_genes":
        return torch.from_numpy(ctx.genes(split))
    return ctx.tokens(split)


def _new_neural(ctx: Context, arm: str):
    K = len(ctx.fates)
    if arm == "mlp_genes":
        return neural.make_mlp(ctx.feats.X.shape[1], K, ctx.cfg["mlp"])
    state = _encoder_state(ctx) if arm == "xfmr_pretrained" else None
    return neural.make_transformer(ctx.enc_cfg, K, state)


def _groups(ctx: Context, arm: str, model, lr: float):
    if arm == "mlp_genes":
        return [{"params": model.parameters(), "lr": lr}]
    return neural.transformer_groups(model, lr, ctx.cfg["finetune"]["head_lr"])


def _train_neural(ctx: Context, arm: str, lr: float, seed: int, train_idx: np.ndarray | None = None):
    tc = ctx.cfg["mlp"] if arm == "mlp_genes" else ctx.cfg["finetune"]
    torch.manual_seed(seed)
    model = _new_neural(ctx, arm)
    Xtr = _neural_inputs(ctx, arm, "train")
    Ytr = torch.from_numpy(ctx.Y["train"]).float()
    if train_idx is not None:
        Xtr, Ytr = Xtr[train_idx], Ytr[train_idx]
    Xva = _neural_inputs(ctx, arm, "val")
    Yva = torch.from_numpy(ctx.Y["val"]).float()
    return neural.fit_classifier(
        model, _groups(ctx, arm, model, lr), Xtr, Ytr, Xva, Yva,
        batch_size=tc["batch_size"], max_epochs=tc["max_epochs"], patience=tc["patience"],
        weight_decay=tc["weight_decay"], seed=seed,
    )


def _neural_arm(ctx: Context, arm: str, stage: str, chosen: dict | None):
    tc = ctx.cfg["mlp"] if arm == "mlp_genes" else ctx.cfg["finetune"]
    grid = tc["lr_grid"] if arm == "mlp_genes" else tc["encoder_lr_grid"]
    seeds = tc["seeds"]
    split = "val" if stage == "val" else "test"
    per_seed, cands, details = [], None, {"train_seconds": 0.0, "search_seconds": 0.0}
    if stage == "val":
        cands, trained = [], {}
        for lr in grid:
            model, info = _train_neural(ctx, arm, lr, seeds[0])
            cands.append({"lr": lr, "val_log_loss": info["best_val_loss"], "best_epoch": info["best_epoch"],
                          "epochs_run": info["epochs_run"], "seconds": info["seconds"]})
            trained[lr] = (model, info)
            details["search_seconds"] += info["seconds"]
        chosen = {"lr": _select(cands)["lr"], "seeds": seeds}
        runs = [trained[chosen["lr"]]]
        details["train_seconds"] += runs[0][1]["seconds"]
        for s in seeds[1:]:
            model, info = _train_neural(ctx, arm, chosen["lr"], s)
            runs.append((model, info))
            details["train_seconds"] += info["seconds"]
            details["search_seconds"] += info["seconds"]
        chosen["weights"] = {}
        for s, (model, info) in zip(seeds, runs, strict=True):
            half = neural.half_round_trip(model)
            path = ctx.models_dir / f"{arm}_seed{s}.pt"
            torch.save(half, path)
            chosen["weights"][str(s)] = {"file": path.name, "sha256": sha256_file(path)}
            per_seed.append({"seed": s, "best_epoch": info["best_epoch"], "model": model})
    else:
        for s in chosen["seeds"]:
            w = chosen["weights"][str(s)]
            path = ctx.models_dir / w["file"]
            model = neural.load_half(_new_neural(ctx, arm), torch.load(path, map_location="cpu", weights_only=True))
            per_seed.append({"seed": s, "model": model})
    X = _neural_inputs(ctx, arm, split)
    t0 = time.time()
    probs = [neural.predict_proba(r["model"], X) for r in per_seed]
    details["predict_seconds"] = time.time() - t0
    P = np.mean(probs, axis=0)
    details["per_seed"] = [
        {"seed": r["seed"], **metrics.compute_all(p, ctx.Y[split], ctx.i_neu, ctx.i_mono)}
        for r, p in zip(per_seed, probs, strict=True)
    ]
    return P, chosen, cands, details


def run_arm(ctx: Context, arm: str, stage: str, chosen: dict | None = None):
    split = "val" if stage == "val" else "test"
    if arm == "prior":
        t0 = time.time()
        P = baselines.prior_predict(ctx.Y["train"], len(ctx.rows[split]))
        return P, {}, None, {"train_seconds": time.time() - t0, "predict_seconds": 0.0}
    if arm == "knn_pca":
        Ztr, Zev = ctx.pcs("train"), ctx.pcs(split)
        cands = None
        if stage == "val":
            cands = [{"k": k, "val_log_loss": metrics.log_loss(
                baselines.knn_predict(Ztr, ctx.Y["train"], Zev, k), ctx.Y["val"])}
                for k in ctx.cfg["baselines"]["knn_k"]]
            chosen = {"k": _select(cands)["k"]}
        t0 = time.time()
        P = baselines.knn_predict(Ztr, ctx.Y["train"], Zev, chosen["k"])
        return P, chosen, cands, {"train_seconds": 0.0, "predict_seconds": time.time() - t0}
    if arm == "logreg_pca":
        return _logreg_arm(ctx, ctx.pcs("train"), ctx.pcs(split), ctx.cfg["baselines"]["logreg_pca_C"], stage, chosen)
    if arm == "logreg_genes":
        grid = ctx.cfg["baselines"]["logreg_genes_C"]
        return _logreg_arm(ctx, ctx.genes("train"), ctx.genes(split), grid, stage, chosen)
    if arm == "xfmr_probe":
        Etr, Eev = _probe_features(ctx, "train"), _probe_features(ctx, split)
        sc = GeneScaler().fit(Etr)
        return _logreg_arm(ctx, sc.transform(Etr), sc.transform(Eev), ctx.cfg["baselines"]["probe_C"], stage, chosen)
    if arm in SAVED_NEURAL:
        return _neural_arm(ctx, arm, stage, chosen)
    raise ValueError(f"unknown arm {arm}")


# ---------------------------------------------------------------- outputs


def _plan(ctx: Context, split: str) -> metrics.ClonePlan:
    ec = ctx.cfg["eval"]
    return ctx._cached(("plan", split), lambda: metrics.ClonePlan(ctx.clones[split], ec["bootstrap_reps"], ec["seed"]))


def _write_predictions(ctx: Context, split: str, arm: str, P: np.ndarray) -> None:
    out = ctx.results_dir / split / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(P, columns=[f"p_{f}" for f in ctx.fates])
    df.insert(0, "clone", ctx.clones[split])
    df.insert(0, "cell", ctx.rows[split])
    df.to_csv(out / f"{arm}.csv.gz", index=False, float_format="%.5f")


def _read_predictions(ctx: Context, split: str, arm: str) -> np.ndarray:
    df = pd.read_csv(ctx.results_dir / split / "predictions" / f"{arm}.csv.gz")
    if not np.array_equal(df["cell"].to_numpy(), ctx.rows[split]):
        raise ProtocolError(f"saved predictions for {arm} don't match the {split} cells")
    return df[[f"p_{f}" for f in ctx.fates]].to_numpy()


def _record(ctx, arm, stage, P, chosen, cands, details, started) -> dict:
    split = "val" if stage == "val" else "test"
    n = len(ctx.rows[split])
    d = dict(details)
    per_seed = d.pop("per_seed", None)
    rec = {
        "arm": arm,
        "stage": stage,
        "n_cells": int(n),
        "n_clones": int(np.unique(ctx.clones[split]).size),
        "chosen": {k: v for k, v in chosen.items() if k != "weights"},
        "candidates": cands,
        "metrics": metrics.with_intervals(P, ctx.Y[split], _plan(ctx, split), ctx.i_neu, ctx.i_mono),
        "per_seed": per_seed,
        "timing": {
            "train_seconds": round(float(d.get("train_seconds", 0.0)), 2),
            "search_seconds": round(float(d.get("search_seconds", d.get("train_seconds", 0.0))), 2),
            "predict_ms_per_1k_cells": round(1000 * float(d.get("predict_seconds", 0.0)) / max(n, 1) * 1000, 2),
            "note": "test-stage records load frozen weights; training time is in the validation record",
        },
        "notes": {k: v for k, v in d.items() if k not in ("train_seconds", "search_seconds", "predict_seconds")},
        "config_hash": config_hash(ctx.cfg),
        "provenance": provenance.collect(started),
    }
    out = ctx.results_dir / split
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{arm}.json").write_text(json.dumps(rec, indent=2, default=float))
    _write_predictions(ctx, split, arm, P)
    return rec


def _split_hash(ctx: Context) -> str:
    return hashlib.sha256(
        json.dumps(ctx.data["summary"]["split_manifest"], sort_keys=True).encode()
    ).hexdigest()


# ---------------------------------------------------------------- stages


def run_val(cfg: dict, results_dir: Path, models_dir: Path, arms: list[str] | None = None,
            rerun_reason: str | None = None, log=print) -> dict:
    arms = arms or ARMS
    if any((results_dir / "test").glob("*.json")) and not rerun_reason:
        raise ProtocolError(
            "test results already exist; re-running validation would re-select settings after "
            "the test set was seen. Pass --rerun-reason to do it anyway (it is logged)."
        )
    neural.set_threads()
    models_dir.mkdir(parents=True, exist_ok=True)
    ctx = build_context(cfg, results_dir, models_dir, log)
    frozen_path = results_dir / "frozen.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else {"arms": {}}
    if rerun_reason:
        _log_rerun(results_dir, "val", arms, rerun_reason)

    if NEEDS_ENCODER & set(arms):
        started = time.time()
        tokens = rank_tokens(ctx.data["X"][ctx.ref_rows], ctx.medians, ctx.enc_cfg.context_length)
        log(f"pretraining on {tokens.shape[0]} reference cells")
        state, info = neural.pretrain(tokens, ctx.enc_cfg, cfg["pretrain"], log=log)
        from .model import CellEncoder

        enc = CellEncoder(ctx.enc_cfg)
        enc.load_state_dict(state)
        half = neural.half_round_trip(enc)
        torch.save(half, models_dir / "encoder.pt")
        info["encoder"] = ctx.enc_cfg.to_dict()
        info["parameters"] = int(sum(v.numel() for v in half.values()))
        info["provenance"] = provenance.collect(started)
        (results_dir / "val").mkdir(parents=True, exist_ok=True)
        (results_dir / "val" / "pretrain.json").write_text(json.dumps(info, indent=2))
        genes = ctx.data["genes"]["gene"].tolist()
        neighbors = neural.gene_neighbors(half, genes, cfg.get("marker_genes", []))
        (results_dir / "val" / "gene_neighbors.json").write_text(json.dumps(neighbors, indent=2))
        frozen["encoder_sha256"] = sha256_file(models_dir / "encoder.pt")

    for arm in arms:
        started = time.time()
        log(f"[val] {arm}")
        P, chosen, cands, details = run_arm(ctx, arm, "val")
        rec = _record(ctx, arm, "val", P, chosen, cands, details, started)
        frozen["arms"][arm] = chosen
        m = rec["metrics"]
        log(f"[val] {arm}: acc {m['dominant_acc']['value']:.3f}, log loss {m['log_loss']['value']:.3f}, "
            f"N/M AUROC {m['nm_auroc']['value']:.3f}")

    done = [a for a in SIMPLE_BASELINES if (results_dir / "val" / f"{a}.json").exists()]
    if done:
        val_ll = {a: json.loads((results_dir / "val" / f"{a}.json").read_text())["metrics"]["log_loss"]["value"]
                  for a in done}
        frozen["reference_baseline"] = min(val_ll, key=val_ll.get)
    frozen.update({
        "config_hash": config_hash(cfg),
        "split_manifest_sha256": _split_hash(ctx),
        "data_summary_config_hash": ctx.data["summary"]["config_hash"],
        "frozen_by": provenance.collect(),
    })
    frozen_path.write_text(json.dumps(frozen, indent=2))
    return frozen


def _log_rerun(results_dir: Path, stage: str, arms: list[str], reason: str) -> None:
    path = results_dir / "RERUN_LOG.jsonl"
    entry = {"stage": stage, "arms": arms, "reason": reason, **provenance.collect()}
    with open(path, "a") as fh:
        fh.write(json.dumps(entry) + "\n")


def check_frozen(cfg: dict, ctx: Context) -> dict:
    path = ctx.results_dir / "frozen.json"
    if not path.exists():
        raise ProtocolError("results/frozen.json not found: run the validation stage first")
    frozen = json.loads(path.read_text())
    if frozen.get("config_hash") != config_hash(cfg):
        raise ProtocolError(
            f"config changed since the freeze ({frozen.get('config_hash')} -> {config_hash(cfg)}); "
            "the test stage only runs the frozen settings"
        )
    if frozen.get("split_manifest_sha256") != _split_hash(ctx):
        raise ProtocolError("the clone splits differ from the ones frozen at validation")
    if "encoder_sha256" in frozen:
        enc = ctx.models_dir / "encoder.pt"
        if not enc.exists() or sha256_file(enc) != frozen["encoder_sha256"]:
            raise ProtocolError("models/encoder.pt is missing or differs from the frozen encoder")
    for arm, chosen in frozen["arms"].items():
        for w in chosen.get("weights", {}).values():
            p = ctx.models_dir / w["file"]
            if not p.exists() or sha256_file(p) != w["sha256"]:
                raise ProtocolError(f"{p} is missing or differs from the frozen weights for {arm}")
    return frozen


def run_test(cfg: dict, results_dir: Path, models_dir: Path, arms: list[str] | None = None,
             rerun_reason: str | None = None, extras: bool = True, log=print) -> dict:
    neural.set_threads()
    ctx = build_context(cfg, results_dir, models_dir, log)
    frozen = check_frozen(cfg, ctx)
    arms = arms or [a for a in ARMS if a in frozen["arms"]]
    already = [a for a in arms if (results_dir / "test" / f"{a}.json").exists()]
    if already and not rerun_reason:
        raise ProtocolError(f"test results already exist for {already}; pass --rerun-reason to re-run")
    if rerun_reason:
        _log_rerun(results_dir, "test", arms, rerun_reason)
    out = {}
    for arm in arms:
        if arm not in frozen["arms"]:
            raise ProtocolError(f"{arm} has no frozen settings")
        started = time.time()
        log(f"[test] {arm}")
        P, _, _, details = run_arm(ctx, arm, "test", frozen["arms"][arm])
        out[arm] = _record(ctx, arm, "test", P, frozen["arms"][arm], None, details, started)
    if extras:
        comparisons(ctx, frozen)
        leakage(ctx, frozen)
        label_efficiency(ctx, frozen)
    return out


# ---------------------------------------------------------------- analyses on the frozen models


COMPARISONS = [
    ("xfmr_pretrained", "xfmr_scratch", "Does pretraining help the same network?"),
    ("xfmr_pretrained", "{reference}", "Does the pretrained transformer beat the best simple baseline?"),
    ("xfmr_probe", "logreg_pca", "Frozen transformer embeddings vs. PCA, same classifier"),
    ("{reference}", "prior", "Is there fate signal in the day-2 transcriptome at all?"),
]


def comparisons(ctx: Context, frozen: dict) -> list[dict]:
    ref = frozen.get("reference_baseline", "logreg_pca")
    plan = _plan(ctx, "test")
    out = []
    for a, b, question in COMPARISONS:
        a, b = a.format(reference=ref), b.format(reference=ref)
        test_dir = ctx.results_dir / "test"
        if not ((test_dir / f"{a}.json").exists() and (test_dir / f"{b}.json").exists()):
            continue
        PA, PB = _read_predictions(ctx, "test", a), _read_predictions(ctx, "test", b)
        out.append({
            "a": a, "b": b, "question": question,
            "results": [metrics.paired_difference(PA, PB, ctx.Y["test"], plan, m, ctx.i_neu, ctx.i_mono)
                        for m in ("dominant_acc", "log_loss", "nm_auroc")],
        })
    (ctx.results_dir / "test" / "comparisons.json").write_text(json.dumps(out, indent=2))
    return out


def _hash_unit(values, salt: str) -> np.ndarray:
    return np.array([int(hashlib.sha256(f"{salt}:{int(v)}".encode()).hexdigest()[:8], 16) % 100 for v in values])


def leakage(ctx: Context, frozen: dict) -> dict:
    """The same two baselines trained on a naive cell-level random split. Sister cells
    then sit on both sides, and the score goes up for reasons that won't hold on new clones."""
    rows = np.concatenate([ctx.rows[s] for s in ("train", "val", "test")])
    Y = np.concatenate([ctx.Y[s] for s in ("train", "val", "test")])
    clones = np.concatenate([ctx.clones[s] for s in ("train", "val", "test")])
    bucket = _hash_unit(rows, "random-cell-split")
    tr, te = bucket < 60, bucket >= 80
    Z = ctx.feats.pcs(rows)
    C = frozen["arms"]["logreg_pca"]["C"]
    k = frozen["arms"]["knn_pca"]["k"]
    plan = metrics.ClonePlan(clones[te], ctx.cfg["eval"]["bootstrap_reps"], ctx.cfg["eval"]["seed"])
    random_split = {
        "logreg_pca": metrics.with_intervals(
            baselines.SoftLogReg(C, ctx.cfg["baselines"]["max_iter"]).fit(Z[tr], Y[tr]).predict(Z[te]),
            Y[te], plan, ctx.i_neu, ctx.i_mono),
        "knn_pca": metrics.with_intervals(
            baselines.knn_predict(Z[tr], Y[tr], Z[te], k), Y[te], plan, ctx.i_neu, ctx.i_mono),
    }
    clone_split = {a: json.loads((ctx.results_dir / "test" / f"{a}.json").read_text())["metrics"]
                   for a in ("logreg_pca", "knn_pca") if (ctx.results_dir / "test" / f"{a}.json").exists()}
    out = {
        "random_split_test_cells": int(te.sum()),
        "share_of_random_test_cells_with_a_sister_in_train": float(np.isin(clones[te], clones[tr]).mean()),
        "random_split": random_split,
        "clone_split": clone_split,
    }
    (ctx.results_dir / "test" / "leakage.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def label_efficiency(ctx: Context, frozen: dict) -> dict:
    """Frozen settings, trained on nested subsets of training clones, scored on test."""
    fractions = ctx.cfg["eval"]["label_fractions"]
    train_clones = np.unique(ctx.clones["train"])
    order = train_clones[np.argsort(_hash_unit(train_clones, "label-fraction"), kind="stable")]
    plan = _plan(ctx, "test")
    rows = []
    for f in fractions:
        keep_clones = order[: max(1, int(round(f * order.size)))]
        idx = np.flatnonzero(np.isin(ctx.clones["train"], keep_clones))
        Ytr = ctx.Y["train"][idx]
        preds = {}
        C = frozen["arms"]["logreg_pca"]["C"]
        preds["logreg_pca"] = baselines.SoftLogReg(C, ctx.cfg["baselines"]["max_iter"]).fit(
            ctx.pcs("train")[idx], Ytr).predict(ctx.pcs("test"))
        k = frozen["arms"]["knn_pca"]["k"]
        preds["knn_pca"] = baselines.knn_predict(ctx.pcs("train")[idx], Ytr, ctx.pcs("test"), k)
        for arm in ("xfmr_pretrained", "xfmr_scratch"):
            if arm not in frozen["arms"]:
                continue
            seed = frozen["arms"][arm]["seeds"][0]
            if f == 1.0:
                w = frozen["arms"][arm]["weights"][str(seed)]
                state = torch.load(ctx.models_dir / w["file"], weights_only=True)
                model = neural.load_half(_new_neural(ctx, arm), state)
            else:
                model, _ = _train_neural(ctx, arm, frozen["arms"][arm]["lr"], seed, train_idx=idx)
            preds[arm] = neural.predict_proba(model, ctx.tokens("test"))
        for arm, P in preds.items():
            m = metrics.with_intervals(P, ctx.Y["test"], plan, ctx.i_neu, ctx.i_mono)
            rows.append({"fraction": f, "train_clones": int(keep_clones.size), "train_cells": int(idx.size),
                         "arm": arm, "dominant_acc": m["dominant_acc"], "log_loss": m["log_loss"],
                         "nm_auroc": m["nm_auroc"]})
        ctx.log(f"[label efficiency] fraction {f}: done")
    out = {"note": "one seed per transformer arm; frozen settings; scored on test", "rows": rows}
    (ctx.results_dir / "test" / "label_efficiency.json").write_text(json.dumps(out, indent=2, default=float))
    return out
