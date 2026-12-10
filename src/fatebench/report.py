"""Write the README results block and figures from the files in results/.

Nothing here computes a new number: it formats what the validation and test stages
wrote. `fatebench report --check` rebuilds the block in memory and fails if the README
differs, which CI runs on every push.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

NAMES = {
    "prior": "Prior",
    "knn_pca": "Nearest neighbors (PCA)",
    "logreg_pca": "Logistic regression (PCA)",
    "logreg_genes": "Logistic regression (genes)",
    "mlp_genes": "MLP (genes)",
    "xfmr_probe": "Pretrained transformer, frozen",
    "xfmr_scratch": "Transformer, no pretraining",
    "xfmr_pretrained": "Pretrained transformer, fine-tuned",
}
WHAT = {
    "prior": "training-set fate frequencies, same answer for every cell",
    "knn_pca": "average fate of the k most similar training cells in 50-PC space",
    "logreg_pca": "multinomial logistic regression on 50 principal components",
    "logreg_genes": "multinomial logistic regression on 2,000 standardized genes",
    "mlp_genes": "two-layer neural net on 2,000 genes, 3 seeds averaged",
    "xfmr_probe": "logistic regression on frozen embeddings from the pretrained encoder",
    "xfmr_scratch": "same transformer, random start, trained on labels only, 3 seeds",
    "xfmr_pretrained": "masked-gene pretraining on unlabeled cells, then fine-tuned, 3 seeds",
}
ORDER = list(NAMES)

# Chart palette: the reference instance from the dataviz method, light and dark steps.
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "muted": "#9c9c9c", "mid": "#efefef",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"],
              "dark_step": "#1757ac", "light_step": "#84b9f3"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747", "muted": "#666666", "mid": "#383838",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"],
             "dark_step": "#84b9f3", "light_step": "#1757ac"},
}
# Color follows the model, in every figure.
ENTITY_SLOT = {"xfmr_pretrained": 0, "logreg_pca": 1, "xfmr_scratch": 2, "knn_pca": 3,
               "logreg_genes": 4, "mlp_genes": 5, "xfmr_probe": 6}


# ---------------------------------------------------------------- loading


def _read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load(results_dir: Path) -> dict:
    out = {"data": _read(results_dir / "data_summary.json"), "frozen": _read(results_dir / "frozen.json")}
    for stage in ("val", "test"):
        d = results_dir / stage
        out[stage] = {a: _read(d / f"{a}.json") for a in ORDER if (d / f"{a}.json").exists()}
    out["pretrain"] = _read(results_dir / "val" / "pretrain.json")
    out["neighbors"] = _read(results_dir / "val" / "gene_neighbors.json")
    for name in ("comparisons", "leakage", "label_efficiency"):
        out[name] = _read(results_dir / "test" / f"{name}.json")
    return out


# ---------------------------------------------------------------- formatting


def _f(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _ci(m: dict, nd: int = 3) -> str:
    lo, hi = m["ci95"]
    if m["value"] is None or np.isnan(m["value"]):
        return "n/a"
    return f"{_f(m['value'], nd)} [{_f(lo, 2)}, {_f(hi, 2)}]"


def _signed(m: dict) -> str:
    d, (lo, hi) = m["difference"], m["ci95"]
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _metrics_table(records: dict) -> list[str]:
    lines = [
        "| Model | Dominant fate, accuracy | Macro-F1 | Log loss ↓ | Neutrophil vs. monocyte, AUROC "
        "| N/M bias, Pearson r | Calibration error ↓ |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in ORDER:
        if arm not in records:
            continue
        m = records[arm]["metrics"]
        lines.append(
            f"| {NAMES[arm]} | {_ci(m['dominant_acc'])} | {_ci(m['macro_f1'])} | {_ci(m['log_loss'])} "
            f"| {_ci(m['nm_auroc'])} | {_ci(m['nm_pearson'])} | {_ci(m['ece'])} |"
        )
    return lines


def _counts(data: dict, split: str) -> tuple[int, int]:
    return data["labeled_day2_cells"].get(split, 0), data["labeled_day2_clones"].get(split, 0)


def _cost_table(val: dict, test: dict, data: dict) -> list[str]:
    lines = ["| Model | Training time, final model | Including the settings search | "
             "Prediction, ms per 1,000 cells |", "|---|---|---|---|"]
    for arm in ORDER:
        if arm not in val:
            continue
        t = val[arm]["timing"]
        pred = (test.get(arm) or val[arm])["timing"]["predict_ms_per_1k_cells"]
        lines.append(f"| {NAMES[arm]} | {t['train_seconds']:.1f} s | {t.get('search_seconds', 0):.1f} s | {pred:.0f} |")
    return lines


def _picture(name: str, alt: str) -> list[str]:
    return [
        "<picture>",
        f'  <source media="(prefers-color-scheme: dark)" srcset="figures/{name}-dark.png">',
        f'  <img alt="{alt}" src="figures/{name}.png" width="100%">',
        "</picture>",
        "",
    ]


def _provenance(rec: dict) -> str:
    p = rec["provenance"]
    url = p.get("ci_run_url")
    commit = (p.get("git_commit") or "unknown")[:7]
    where = f"[CI run {p.get('ci_run_number')}]({url})" if url else "a local run"
    return f"{where}, commit `{commit}`, {p.get('cpu_count')} CPU cores, torch {p['packages'].get('torch')}"


def render_block(R: dict) -> str:
    data, val, test = R["data"], R["val"], R["test"]
    L = [START, "",
         "_Generated by `fatebench report` from the files in `results/`. CI fails if this block "
         "and those files disagree. Intervals are 95% bootstrap intervals over clones._", ""]
    if not data:
        L += ["Not run yet.", "", END]
        return "\n".join(L)

    n_test, c_test = _counts(data, "test")
    n_val, c_val = _counts(data, "val")
    n_tr, c_tr = _counts(data, "train")
    per_clone = (n_tr + n_val + n_test) / max(c_tr + c_val + c_test, 1)
    L += [f"**Data.** {data['n_cells']:,} cells, {data['n_clones']:,} clones. Labeled day-2 cells: "
          f"{n_tr:,} for training ({c_tr:,} clones), {n_val:,} for validation ({c_val:,} clones), "
          f"{n_test:,} for test ({c_test:,} clones), {per_clone:.2f} per clone on average. "
          f"Fates: {', '.join(data['fates'])}.", ""]

    if test:
        any_rec = next(iter(test.values()))
        L += ["### Test set", "",
              f"{n_test:,} day-2 cells from {c_test:,} clones that no model saw in any form, pretraining "
              "included. Each model was scored once, with the settings frozen on validation.", ""]
        L += _metrics_table(test) + [""]
        L += _picture("model_comparison", "Test-set accuracy and neutrophil-versus-monocyte AUROC for each "
                      "model, with 95% intervals over clones")
        if "xfmr_pretrained" in test:
            L += _picture("fate_landscape", "Cells on the paper's SPRING layout. Left: mature neutrophils, "
                          "monocytes and other types. Middle: day-2 test cells colored by what their sisters "
                          "became. Right: the same cells colored by the fine-tuned transformer's prediction")
        if R["comparisons"]:
            L += ["**Paired differences on test** (A minus B; the same clone resamples for both):", "",
                  "| Question | A − B | Accuracy | Log loss (negative favors A) | N/M AUROC |",
                  "|---|---|---|---|---|"]
            for c in R["comparisons"]:
                r = {x["metric"]: x for x in c["results"]}
                L.append(f"| {c['question']} | {NAMES[c['a']]} − {NAMES[c['b']]} | {_signed(r['dominant_acc'])} "
                         f"| {_signed(r['log_loss'])} | {_signed(r['nm_auroc'])} |")
            L.append("")
        lk = R["leakage"]
        if lk and lk.get("clone_split"):
            share = lk["share_of_random_test_cells_with_a_sister_in_train"]
            L += ["**What a cell-level random split would have reported.** Same two models, same "
                  "settings, trained on a random split of cells instead of clones (60% train, 20% test). "
                  f"{share:.0%} of "
                  "those test cells had a sister cell in training.", "",
                  "| Model | Accuracy, clone split (this benchmark) | Accuracy, random cell split "
                  "| N/M AUROC, clone split | N/M AUROC, random cell split |", "|---|---|---|---|---|"]
            for arm in ("logreg_pca", "knn_pca"):
                cs, rs = lk["clone_split"].get(arm), lk["random_split"].get(arm)
                if cs and rs:
                    L.append(f"| {NAMES[arm]} | {_ci(cs['dominant_acc'])} | {_ci(rs['dominant_acc'])} "
                             f"| {_ci(cs['nm_auroc'])} | {_ci(rs['nm_auroc'])} |")
            L.append("")
            L += _picture("leakage", "The same two models scored under the clone split and under a random cell split")
        le = R["label_efficiency"]
        if le:
            df = pd.DataFrame(le["rows"])
            fr = sorted(df["fraction"].unique())
            L += ["**Fewer labels.** Frozen settings, trained on nested subsets of the training clones "
                  "(one seed per transformer), scored on the same test cells. Dominant-fate accuracy:", "",
                  "| Model | " + " | ".join(
                      f"{f:.0%} of training clones ({int(df[df.fraction == f].train_clones.iloc[0]):,})" for f in fr)
                  + " |", "|---|" + "---|" * len(fr)]
            for arm in [a for a in ORDER if a in set(df["arm"])]:
                cells = [_ci(df[(df.arm == arm) & (df.fraction == f)].iloc[0]["dominant_acc"]) for f in fr]
                L.append(f"| {NAMES[arm]} | " + " | ".join(cells) + " |")
            L.append("")
            L += _picture("label_efficiency", "Test accuracy as the number of training clones shrinks")
        L += [f"Test run: {_provenance(any_rec)}.", ""]
    elif val:
        L += ["### Validation set (test not run yet)", "",
              f"{n_val:,} day-2 cells from {c_val:,} clones. These numbers chose the settings, so they are "
              "optimistic. The test stage has not run.", ""]
        L += _metrics_table(val) + [""]

    pt = R["pretrain"]
    if pt:
        L += ["### Pretraining", "",
              f"{pt['steps']:,} steps over {pt['cells_seen']:,} cells ({pt['epochs']} passes over "
              f"{pt['train_cells']:,} unlabeled cells) in {pt['seconds'] / 60:.0f} minutes, "
              f"{pt['parameters'] / 1e6:.2f}M parameters. On {pt['heldout_cells']:,} held-out cells the model "
              f"names a hidden gene correctly {pt['heldout_acc_end']:.1%} of the time, against "
              f"{pt['most_common_gene_at_rank_acc']:.1%} for guessing the most common gene at that rank "
              f"and {pt['chance_acc']:.2%} by chance. Held-out masked-gene loss: "
              f"{pt['heldout_loss_start']:.2f} at the start, {pt['heldout_loss_end']:.2f} at the end.", ""]
        L += _picture("pretraining", "Held-out masked-gene accuracy over pretraining steps")
    nb = R["neighbors"]
    if nb:
        L += ["Nearest genes to a few markers in the learned gene embeddings (cosine similarity; the list "
              "of markers was fixed before the run):", "",
              "| Marker | Five nearest genes |", "|---|---|"]
        for g, items in nb.items():
            L.append(f"| {g} | " + ", ".join(f"{n} ({s:.2f})" for n, s in items) + " |")
        L.append("")
    if val:
        cpu = next(iter(val.values()))["provenance"].get("cpu_count")
        L += [f"### Cost on {cpu} CPU cores", ""] + _cost_table(val, test or {}, data) + [""]
        if pt:
            L += [f"Training times leave out pretraining ({pt['seconds'] / 60:.0f} minutes, shared by both "
                  "pretrained models). Prediction times cover the model alone, not computing its inputs "
                  "(PCA projection, tokenization, or the frozen encoder's embeddings for the frozen model). "
                  "The transformers and the MLP average three seeds, so they predict three times.", ""]
        L += [f"Validation run: {_provenance(next(iter(val.values())))}.", ""]
    L.append(END)
    return "\n".join(L)


def update_readme(readme: Path, block: str, check: bool) -> bool:
    text = readme.read_text() if readme.exists() else f"# Results\n\n{START}\n{END}\n"
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} / {END} markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new = head + block + tail
    if check:
        return new == text
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(new)
    return True


# ---------------------------------------------------------------- figures


def _style(ax, T):
    ax.set_facecolor(T["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(T["axis"])
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(colors=T["ink2"], labelsize=8, length=0)
    ax.grid(axis="x", color=T["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, out: Path, name: str, mode: str, T) -> None:
    fig.patch.set_facecolor(T["surface"])
    suffix = "" if mode == "light" else "-dark"
    fig.savefig(out / f"{name}{suffix}.png", dpi=200, facecolor=T["surface"], bbox_inches="tight")


def fig_models(R: dict, out: Path, mode: str) -> None:
    import matplotlib.pyplot as plt

    T = THEMES[mode]
    test = R["test"]
    ref = (R["frozen"] or {}).get("reference_baseline")
    arms = [a for a in ORDER if a in test]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, key, title in zip(axes, ("dominant_acc", "nm_auroc"),
                              ("Dominant fate, accuracy", "Neutrophil vs. monocyte, AUROC"), strict=True):
        _style(ax, T)
        for y, arm in enumerate(arms):
            m = test[arm]["metrics"][key]
            key_arm = arm in ("xfmr_pretrained", ref)
            color = T["series"][ENTITY_SLOT[arm]] if key_arm else T["muted"]
            ax.plot(m["ci95"], [y, y], color=color, linewidth=1.4, solid_capstyle="round")
            ax.plot([m["value"]], [y], "o", color=color, markersize=6.5,
                    markeredgecolor=T["surface"], markeredgewidth=1.2)
            if key_arm:
                ax.annotate(f"{m['value']:.3f}", (m["ci95"][1], y), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=T["ink"])
        ax.set_title(title, loc="left", fontsize=9.5, color=T["ink"], pad=8)
        lo = min(test[a]["metrics"][key]["ci95"][0] for a in arms)
        hi = max(test[a]["metrics"][key]["ci95"][1] for a in arms)
        pad = (hi - lo) * 0.18
        ax.set_xlim(lo - pad * 0.3, hi + pad)
    axes[0].set_yticks(range(len(arms)), [NAMES[a] for a in arms], fontsize=8.5, color=T["ink"])
    axes[0].invert_yaxis()
    fig.text(0.0, -0.04, "Test set. Dots: point estimate. Lines: 95% bootstrap interval over clones. "
             "Highlighted: the pretrained transformer and the best simple baseline (chosen on validation).",
             fontsize=7.5, color=T["ink2"])
    fig.tight_layout()
    _save(fig, out, "model_comparison", mode, T)
    plt.close(fig)


def fig_leakage(R: dict, out: Path, mode: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    T = THEMES[mode]
    lk = R["leakage"]
    arms = [a for a in ("logreg_pca", "knn_pca") if a in lk["clone_split"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.2), sharey=True)
    for ax, key, title in zip(axes, ("dominant_acc", "nm_auroc"),
                              ("Dominant fate, accuracy", "Neutrophil vs. monocyte, AUROC"), strict=True):
        _style(ax, T)
        for y, arm in enumerate(arms):
            c = lk["clone_split"][arm][key]["value"]
            r = lk["random_split"][arm][key]["value"]
            ax.plot([c, r], [y, y], color=T["axis"], linewidth=1.4, zorder=1)
            ax.plot([c], [y], "o", color=T["dark_step"], markersize=7, markeredgecolor=T["surface"],
                    markeredgewidth=1.2, zorder=2, label="Clone split (this benchmark)" if y == 0 else None)
            ax.plot([r], [y], "o", color=T["light_step"], markersize=7, markeredgecolor=T["surface"],
                    markeredgewidth=1.2, zorder=2, label="Random cell split" if y == 0 else None)
            for v, dx, ha in ((c, -7, "right"), (r, 7, "left")) if r >= c else ((c, 7, "left"), (r, -7, "right")):
                ax.annotate(f"{v:.3f}", (v, y), xytext=(dx, 0), textcoords="offset points",
                            va="center", ha=ha, fontsize=8, color=T["ink"])
        ax.set_title(title, loc="left", fontsize=9.5, color=T["ink"], pad=8)
        vals = [lk[s][a][key]["value"] for s in ("clone_split", "random_split") for a in arms]
        span = max(max(vals) - min(vals), 0.04)
        ax.set_xlim(max(0.0, min(vals) - span * 0.7), min(1.0, max(vals)) + span * 0.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_ylim(len(arms) - 0.4, -0.6)
    axes[0].set_yticks(range(len(arms)), [NAMES[a] for a in arms], fontsize=8.5, color=T["ink"])
    leg = axes[1].legend(loc="upper center", bbox_to_anchor=(-0.1, -0.22), ncol=2, frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(T["ink2"])
    fig.tight_layout()
    _save(fig, out, "leakage", mode, T)
    plt.close(fig)


def fig_label_efficiency(R: dict, out: Path, mode: str) -> None:
    import matplotlib.pyplot as plt

    T = THEMES[mode]
    df = pd.DataFrame(R["label_efficiency"]["rows"])
    df["acc"] = df["dominant_acc"].map(lambda m: m["value"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    _style(ax, T)
    ax.grid(axis="y", color=T["grid"], linewidth=0.6)
    arms = [a for a in ORDER if a in set(df["arm"])]
    starts = []
    for arm in arms:
        d = df[df.arm == arm].sort_values("train_clones")
        color = T["series"][ENTITY_SLOT[arm]]
        ax.plot(d["train_clones"], d["acc"], color=color, linewidth=1.5, solid_capstyle="round",
                solid_joinstyle="round", label=NAMES[arm])
        ax.plot(d["train_clones"], d["acc"], "o", color=color, markersize=6,
                markeredgecolor=T["surface"], markeredgewidth=1.2)
        starts.append((float(d["acc"].iloc[0]), arm, float(d["train_clones"].iloc[0])))
    # the lines meet on the right, so label them on the left, where they sit apart
    starts.sort()
    placed = []
    gap = (df["acc"].max() - df["acc"].min()) * 0.07 or 0.01
    for v, arm, x in starts:
        y = v if not placed or v - placed[-1] >= gap else placed[-1] + gap
        placed.append(y)
        ax.annotate(NAMES[arm], (x, v), xytext=(x * 0.9, y), fontsize=8, color=T["ink"], va="center", ha="right")
    ax.set_xscale("log")
    xt = sorted(df["train_clones"].unique())
    ax.set_xticks(xt, [f"{int(v):,}" for v in xt])
    ax.minorticks_off()
    ax.set_xlim(min(xt) * 0.25, max(xt) * 1.15)
    ax.set_xlabel("Training clones (log scale)", fontsize=8.5, color=T["ink2"])
    ax.set_title("Dominant-fate accuracy on the test set as training labels shrink",
                 loc="left", fontsize=9.5, color=T["ink"], pad=8)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    for t in leg.get_texts():
        t.set_color(T["ink2"])
    fig.tight_layout()
    _save(fig, out, "label_efficiency", mode, T)
    plt.close(fig)


def fig_pretraining(R: dict, out: Path, mode: str) -> None:
    import matplotlib.pyplot as plt

    T = THEMES[mode]
    pt = R["pretrain"]
    h = pd.DataFrame(pt["history"])
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    _style(ax, T)
    ax.grid(axis="y", color=T["grid"], linewidth=0.6)
    ax.plot(h["step"], h["heldout_acc"], color=T["series"][0], linewidth=1.5, solid_capstyle="round")
    ax.plot(h["step"].iloc[-1:], h["heldout_acc"].iloc[-1:], "o", color=T["series"][0], markersize=6,
            markeredgecolor=T["surface"], markeredgewidth=1.2)
    ax.annotate(f"{h['heldout_acc'].iloc[-1]:.1%}", (h["step"].iloc[-1], h["heldout_acc"].iloc[-1]),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=T["ink"])
    b = pt["most_common_gene_at_rank_acc"]
    ax.axhline(b, color=T["muted"], linewidth=0.9)
    ax.annotate(f"guess the most common gene at that rank: {b:.1%}", (h["step"].iloc[-1], b),
                xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=T["ink2"], ha="right")
    ax.set_xlabel("Pretraining step", fontsize=8.5, color=T["ink2"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Held-out masked-gene accuracy during pretraining", loc="left", fontsize=9.5, color=T["ink"], pad=8)
    fig.tight_layout()
    _save(fig, out, "pretraining", mode, T)
    plt.close(fig)


def fig_landscape(R: dict, out: Path, mode: str, processed_dir: Path, results_dir: Path, cfg: dict) -> None:
    """All cells on the paper's SPRING layout, then day-2 test cells colored by their
    observed neutrophil-vs-monocyte bias and by the fine-tuned transformer's prediction."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    obs_path = processed_dir / "obs.csv.gz"
    pred_path = results_dir / "test" / "predictions" / "xfmr_pretrained.csv.gz"
    if not obs_path.exists() or not pred_path.exists():
        return
    T = THEMES[mode]
    obs = pd.read_csv(obs_path, index_col="cell")
    labels = pd.read_csv(processed_dir / "labels.csv.gz").set_index("cell")
    pred = pd.read_csv(pred_path).set_index("cell")
    lc = cfg["labels"]
    neu, mono = lc["neutrophil_label"], lc["monocyte_label"]
    p_bias = pred[f"p_{neu}"] / (pred[f"p_{neu}"] + pred[f"p_{mono}"])
    test = labels.loc[pred.index]
    keep = test["nm_bias"].notna()
    test, p_bias = test[keep], p_bias[keep]
    x, y = obs["spring_x"], obs["spring_y"]
    cmap = LinearSegmentedColormap.from_list("nm", [T["series"][1], T["mid"], T["series"][0]])

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax in axes:
        ax.set_facecolor(T["surface"])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.scatter(x, y, s=0.4, color=T["grid"], linewidths=0, rasterized=True)
    ann = obs["annotation"]
    groups = [(neu, T["series"][0], "Neutrophils"), (mono, T["series"][1], "Monocytes")]
    other = (ann != lc["undiff_label"]) & ~ann.isin([neu, mono])
    axes[0].scatter(x[other], y[other], s=0.6, color=T["series"][2], linewidths=0, rasterized=True,
                    label="Other mature types")
    for name, color, label in groups:
        sel = ann == name
        axes[0].scatter(x[sel], y[sel], s=0.6, color=color, linewidths=0, rasterized=True, label=label)
    axes[0].set_title("All cells, days 2 to 6 (paper's layout)", loc="left", fontsize=9.5, color=T["ink"])
    leg = axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
                         fontsize=7.5, markerscale=10, handletextpad=0.2, columnspacing=1.0)
    for t in leg.get_texts():
        t.set_color(T["ink2"])
    for ax, values, title in ((axes[1], test["nm_bias"], "Day-2 test cells: what their sisters became"),
                              (axes[2], p_bias, "Day-2 test cells: model prediction")):
        sc = ax.scatter(x[test.index], y[test.index], c=values, cmap=cmap, vmin=0, vmax=1, s=9,
                        edgecolors=T["surface"], linewidths=0.3, rasterized=True)
        ax.set_title(title, loc="left", fontsize=9.5, color=T["ink"])
    cb = fig.colorbar(sc, ax=axes[1:], fraction=0.025, pad=0.01)
    cb.set_label("Neutrophil share of neutrophil + monocyte output", fontsize=7.5, color=T["ink2"])
    cb.ax.tick_params(labelsize=7, colors=T["ink2"], length=0)
    cb.outline.set_visible(False)
    _save(fig, out, "fate_landscape", mode, T)
    plt.close(fig)


def make_figures(R: dict, cfg: dict, results_dir: Path, figures_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    figures_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for mode in ("light", "dark"):
        if R["test"]:
            fig_models(R, figures_dir, mode)
            made.append("model_comparison")
        if R["leakage"] and R["leakage"].get("clone_split"):
            fig_leakage(R, figures_dir, mode)
            made.append("leakage")
        if R["label_efficiency"]:
            fig_label_efficiency(R, figures_dir, mode)
            made.append("label_efficiency")
        if R["pretrain"]:
            fig_pretraining(R, figures_dir, mode)
            made.append("pretraining")
        fig_landscape(R, figures_dir, mode, Path(cfg["data"]["processed_dir"]), results_dir, cfg)
    return sorted(set(made))


def report(cfg: dict, results_dir: Path, figures_dir: Path, readme: Path, check: bool = False,
           figures: bool = True) -> bool:
    R = load(results_dir)
    block = render_block(R)
    ok = update_readme(readme, block, check)
    if not check and figures:
        make_figures(R, cfg, results_dir, figures_dir)
    return ok
