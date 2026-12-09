# Can AI tell what a blood stem cell will become?

[![ci](https://github.com/jordanshamu/stem-cell-fate-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/jordanshamu/stem-cell-fate-benchmark/actions/workflows/ci.yml)

A benchmark of one question: does a small transformer, pretrained the way single-cell
"foundation models" are, predict the fate of mouse blood progenitor cells better than
simple baselines? The answer key comes from DNA barcodes in a published lineage-tracing
experiment, not from a model or from hand labels. Everything runs on two CPU cores, with
no paid API, and every number below was written by a CI run you can open.

## The question

Blood stem and progenitor cells decide what to become (neutrophil, monocyte, red blood
cell and others) before they look different under a microscope. If a model could read
that decision from a cell's RNA early, it would help with problems like steering stem
cells toward a cell type for therapy.

Single-cell foundation models such as Geneformer and scGPT promise this kind of transfer:
pretrain on millions of unlabeled cells, then fine-tune on a small labeled set.
Independent evaluations have been less positive. Zero-shot embeddings from Geneformer and
scGPT were often outperformed by simpler methods ([Kedzierska et al., 2025](https://doi.org/10.1186/s13059-025-03574-x)),
and five foundation models did not beat linear baselines at predicting perturbation effects
([Ahlmann-Eltze et al., 2025](https://doi.org/10.1038/s41592-025-02772-6)). This project
asks the same question on a task where the truth was measured in the lab.

## Where the answer key comes from

[Weinreb et al. (Science, 2020)](https://doi.org/10.1126/science.aaw3381) gave mouse
blood progenitors heritable DNA barcodes (LARRY), let them divide, and sequenced the RNA
of about half the cells on day 2. They sequenced the rest after more days in culture, on
days 4 and 6, by which time many had matured. Cells that share a barcode are sisters from
one clone. So a day-2 cell's fate can be read off what its sisters became:

- A day-2 cell whose clone-mates turned into 2 neutrophils and 1 monocyte gets the target
  "2/3 neutrophil, 1/3 monocyte".
- Only day-2 cells that were still undifferentiated count, so the model has to predict
  the fate before it shows.
- The labels come from `labels.py`, using only barcodes and the authors' cell-type
  annotations. No model output is involved.

## What is compared

All models see the same 2,000 genes for each labeled day-2 cell and predict a probability
for each mature fate.

| Model | What it is |
|---|---|
| Prior | training-set fate frequencies, same answer for every cell |
| Nearest neighbors (PCA) | average fate of the k most similar training cells in 50-PC space |
| Logistic regression (PCA) | multinomial logistic regression on 50 principal components |
| Logistic regression (genes) | multinomial logistic regression on 2,000 standardized genes |
| MLP (genes) | two-layer neural net on the genes, 3 seeds averaged |
| Pretrained transformer, frozen | logistic regression on frozen embeddings from the pretrained encoder |
| Transformer, no pretraining | same network, random start, trained on the labels only, 3 seeds |
| Pretrained transformer, fine-tuned | masked-gene pretraining on unlabeled cells, then fine-tuned, 3 seeds |

The transformer follows the Geneformer recipe ([Theodoris et al., 2023](https://doi.org/10.1038/s41586-023-06139-9))
at laptop scale. Each cell becomes a list of its genes ranked by expression, each gene
scaled by its typical level across the corpus. During pretraining, 15% of the genes in each
list are hidden and the model learns to name them. Geneformer V1 has 10 million parameters
and was pretrained on about 30 million human cells. This model has about 1.1 million and
is pretrained for 75 minutes of CPU time on this dataset's own cells: every cell without a
barcode, plus the training clones. The exact counts are in the results.

## Rules that keep the numbers honest

- **Split by clone, not by cell.** Sister cells share their fate and much of their RNA. A
  random cell split puts near-copies of test cells into training. Every clone sits wholly
  in train (60%), validation (20%) or test (20%), set by a hash of the clone ID. The
  results show how much a random split would have inflated the scores.
- **Nothing from a held-out clone is ever used.** Gene selection, scaling, PCA and
  pretraining use only training clones and cells without a barcode.
- **Choose on validation, then freeze.** Each model's settings are picked by validation
  log loss from a grid fixed in [`configs/benchmark.yaml`](configs/benchmark.yaml). The
  choices, the saved weights and their SHA-256 hashes go into `results/frozen.json`.
- **Score the test set once.** The test stage refuses to run if the config, the splits or
  any saved weights differ from the freeze. It also refuses a second run without a written
  reason, which is logged. Re-running validation after the test has run needs a logged
  reason too.
- **Intervals resample clones**, since sister cells are not independent. Model-vs-model
  differences use the same resamples for both models (paired bootstrap).
- **The README can't drift.** The results block below is generated from `results/` by
  `fatebench report`, and CI fails if the two disagree.
- **Inputs are pinned.** Raw files are downloaded from the authors' page and checked
  against SHA-256 hashes in [`configs/data_manifest.json`](configs/data_manifest.json).

## Results

<!-- RESULTS:START -->

_Generated by `fatebench report` from the files in `results/`. CI fails if this block and those files disagree. Intervals are 95% bootstrap intervals over clones._

**Data.** 130,887 cells, 5,864 clones. Labeled day-2 cells: 1,207 for training (809 clones), 397 for validation (280 clones), 376 for test (267 clones). Fates: Baso, Ccr7_DC, Eos, Erythroid, Lymphoid, Mast, Meg, Monocyte, Neutrophil, pDC.

### Validation set (test not run yet)

397 day-2 cells from 280 clones. These numbers chose the settings, so they are optimistic. The test stage has not run.

| Model | Dominant fate, accuracy | Macro-F1 | Log loss ↓ | Neutrophil vs. monocyte, AUROC | N/M bias, Pearson r | Calibration error ↓ |
|---|---|---|---|---|---|---|
| Prior | 0.291 [0.23, 0.35] | 0.045 [0.04, 0.06] | 1.637 [1.52, 1.76] | 0.500 [0.50, 0.50] | -0.000 [-0.00, 0.00] | 0.087 [0.03, 0.15] |
| Nearest neighbors (PCA) | 0.648 [0.59, 0.70] | 0.297 [0.26, 0.39] | 1.041 [0.92, 1.18] | 0.875 [0.82, 0.92] | 0.637 [0.55, 0.72] | 0.068 [0.04, 0.13] |
| Logistic regression (PCA) | 0.688 [0.64, 0.74] | 0.338 [0.29, 0.45] | 0.993 [0.88, 1.12] | 0.866 [0.81, 0.92] | 0.633 [0.53, 0.73] | 0.062 [0.05, 0.12] |
| Logistic regression (genes) | 0.624 [0.57, 0.68] | 0.268 [0.24, 0.35] | 1.131 [1.03, 1.24] | 0.840 [0.78, 0.89] | 0.593 [0.50, 0.68] | 0.090 [0.05, 0.15] |
| MLP (genes) | 0.680 [0.63, 0.74] | 0.296 [0.27, 0.38] | 1.049 [0.92, 1.19] | 0.849 [0.79, 0.91] | 0.620 [0.53, 0.71] | 0.060 [0.04, 0.12] |
| Pretrained transformer, frozen | 0.624 [0.56, 0.68] | 0.283 [0.24, 0.37] | 1.160 [1.02, 1.32] | 0.831 [0.77, 0.89] | 0.568 [0.46, 0.68] | 0.061 [0.04, 0.12] |
| Transformer, no pretraining | 0.640 [0.58, 0.69] | 0.295 [0.26, 0.38] | 1.151 [1.02, 1.29] | 0.822 [0.76, 0.88] | 0.567 [0.47, 0.66] | 0.077 [0.06, 0.13] |
| Pretrained transformer, fine-tuned | 0.656 [0.60, 0.71] | 0.299 [0.26, 0.39] | 1.075 [0.95, 1.22] | 0.850 [0.79, 0.91] | 0.610 [0.50, 0.71] | 0.059 [0.05, 0.12] |

### Pretraining

2,186 steps over 139,848 cells (1.29 passes over 108,680 unlabeled cells) in 49 minutes, 1.07M parameters. On 2,318 held-out cells the model names a hidden gene correctly 8.4% of the time, against 0.6% for guessing the most common gene at that rank and 0.05% by chance. Held-out masked-gene loss: 7.62 at the start, 4.48 at the end.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pretraining-dark.png">
  <img alt="Held-out masked-gene accuracy over pretraining steps" src="figures/pretraining.png" width="100%">
</picture>

Nearest genes to a few markers in the learned gene embeddings (cosine similarity; the list of markers was fixed before the run):

| Marker | Five nearest genes |
|---|---|
| Gata1 | Prkca (0.84), Slc41a3 (0.83), Tcrg-C1 (0.81), Spns2 (0.80), Sept8 (0.79) |
| Pf4 | Alox5 (0.62), Itga2b (0.60), Ctsd (0.60), Rap1b (0.59), Id2 (0.59) |
| Itga2b | Slc7a8 (0.77), Ptprg (0.70), Cobl (0.68), Osm (0.68), Gem (0.67) |
| Mpo | Gstm1 (0.82), Elane (0.69), Prtn3 (0.68), Ctsg (0.63), Plac8 (0.61) |
| Elane | Gsr (0.76), Plac8 (0.74), Prtn3 (0.73), Ctsg (0.69), Mpo (0.69) |
| Csf1r | Klf4 (0.82), Spint1 (0.80), Myadm (0.79), Fgr (0.73), Ctsh (0.73) |
| Irf8 | Ddt (0.79), Il6ra (0.78), Rassf4 (0.78), Pou2f2 (0.77), 5031439G07Rik (0.76) |
| Prss34 | Cpa3 (0.79), Mcpt8 (0.76), Akr1c18 (0.75), Hdc (0.69), Cma1 (0.67) |
| Cpa3 | Prss34 (0.79), Hdc (0.76), Gzmb (0.74), Gata2 (0.72), Mcpt8 (0.71) |
| Dntt | Ly6d (0.75), Gzma (0.68), Ccr9 (0.67), Ccr7 (0.66), Cd83 (0.66) |

### Cost on 2 CPU cores

| Model | Training time, final model | Including the settings search | Prediction, ms per 1,000 cells |
|---|---|---|---|
| Prior | 0.0 s | 0.0 s | 0 |
| Nearest neighbors (PCA) | 0.0 s | 0.0 s | 19 |
| Logistic regression (PCA) | 1.2 s | 7.1 s | 1 |
| Logistic regression (genes) | 2.0 s | 8.1 s | 2 |
| MLP (genes) | 5.0 s | 6.1 s | 86 |
| Pretrained transformer, frozen | 0.5 s | 4.0 s | 1 |
| Transformer, no pretraining | 417.5 s | 551.0 s | 18827 |
| Pretrained transformer, fine-tuned | 422.1 s | 587.4 s | 17522 |

Validation run: [CI run 2](https://github.com/jordanshamu/stem-cell-fate-benchmark/actions/runs/48387261229), commit `e54ca2a`, 2 CPU cores, torch 2.15.0+cpu.

<!-- RESULTS:END -->

The validation stage ran twice. After the first run, pretraining's step planner was
fixed (it had used 49 of its 75 minutes), and every grid whose chosen value sat on an
edge got one more value beyond that edge. Both changes were made before the test set
was touched; details in [docs/DESIGN.md](docs/DESIGN.md#changes-after-the-first-validation-run).

## What the original paper found, for context

These come from Weinreb et al. (2020). Their task definitions and test sets differ from
this benchmark's, so they are context, not a head-to-head comparison.

- The best of their classifiers predicted a clone's dominant fate from a day-2 cell's
  transcriptome 60% of the time in vitro. Using sister cells sampled later raised that to 76%.
- Clones split between two wells produced identical combinations of fates 70% of the time,
  against 22% by chance. Much of a cell's fate is heritable, yet only part of it is
  visible in its RNA.
- On the neutrophil-versus-monocyte task, three trajectory-inference methods (PBA,
  WaddingtonOT, FateID) reached Pearson r < 0.26. Predictions from held-out clonal data
  reached r = 0.5.

## Design choices

Each choice and its reasoning is in [docs/DESIGN.md](docs/DESIGN.md). In short:

- **Fate as a distribution, not a label.** Many clones make more than one cell type.
  Models train on soft labels and are chosen on log loss, which scores the whole
  distribution. Accuracy on the dominant fate is reported because it's easy to read.
- **PCA is the baseline for pretraining.** PCA fitted on the same unlabeled cells is the
  classical version of "learn a representation without labels, then fit a classifier".
  The frozen-transformer probe is compared with it directly.
- **Compute is part of the result.** Pretraining runs on a time budget, plans its own step
  count from measured speed, and reports the steps it took. Training and prediction
  times on the same CPUs are reported for every model.
- **The reported weights are the saved weights.** Neural weights are stored in half
  precision, and every reported number is computed from those stored weights.

## Limits

- One dataset: mouse cells, in culture, from one lab. The fate labels are noisy for small
  clones, and some fates are rare.
- The transformer is small and briefly pretrained, with one pretraining seed. If it doesn't
  beat the baselines here, that doesn't show that large models fail. It shows what the
  recipe buys at this scale and with this much data.
- Only 2,000 genes, and the transformer reads each cell's top 128 genes.
- The test set holds only the clones that hash into it (counts are in the results), so
  differences of a few points can sit inside the intervals. The paired comparisons say
  which differences are clear.

## Run it

```bash
git clone https://github.com/jordanshamu/stem-cell-fate-benchmark && cd stem-cell-fate-benchmark
make install        # CPU-only PyTorch, then this package
make test           # unit and end-to-end tests, about 10 seconds
fatebench smoke     # the whole pipeline on a tiny synthetic fixture (tests only; its numbers mean nothing)

make data           # download the four raw files, check their hashes, build the dataset
make val            # pretrain, train every model, choose settings, freeze (hours on 2 cores)
make final          # score the frozen models once on the test clones
make report         # rebuild the results block and figures
```

Or run the **benchmark** workflow from the Actions tab (`stage: val`, then `stage: test`).
It runs on GitHub's free CPU runners and commits its results, figures and weights.

## Layout

```
configs/benchmark.yaml    every setting, written before any model saw the data
configs/data_manifest.json  SHA-256 of each raw file
src/fatebench/
  io.py                   streaming readers for the raw files (the matrix is never held whole)
  prepare.py              gene selection, log-normalized matrix, labels, splits
  labels.py               the answer key, from barcodes only
  splits.py               clone-level splits by hash
  tokenizer.py            rank-value encoding
  model.py                encoder, masked-gene head, classifier, MLP
  neural.py               time-budgeted pretraining, fine-tuning with early stopping
  baselines.py            prior, soft-label logistic regression, nearest neighbors
  metrics.py              metrics, clone bootstrap, paired differences
  evaluate.py             the validation/test protocol and its guards
  report.py               README block and figures from results/
results/                  JSON results, per-cell predictions, frozen settings (written by CI)
models/                   frozen weights (written by CI)
tests/                    unit tests and an end-to-end test of the protocol on the fixture
```

## Data and references

- Weinreb C, Rodriguez-Fraticelli A, Camargo FD, Klein AM. Lineage tracing on
  transcriptional landscapes links state to fate during differentiation. *Science* 367,
  eaaw3381 (2020). Data: the in vitro files from the Klein lab's
  [paper data page](https://github.com/AllonKleinLab/paper-data/tree/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation).
  The data is downloaded at run time and not stored in this repository.
- Theodoris CV et al. Transfer learning enables predictions in network biology. *Nature*
  618, 616–624 (2023).
- Kedzierska KZ et al. Zero-shot evaluation reveals limitations of single-cell foundation
  models. *Genome Biology* 26, 101 (2025).
- Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation effect
  prediction does not yet outperform simple linear baselines. *Nature Methods* 22,
  1657–1661 (2025).
