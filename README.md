# Can AI tell what a blood stem cell will become?

[![ci](https://github.com/jordanshamu/stem-cell-fate-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/jordanshamu/stem-cell-fate-benchmark/actions/workflows/ci.yml)

A benchmark of one question: does a small transformer, pretrained the way single-cell
"foundation models" are, predict the fate of mouse blood progenitor cells better than
simple baselines? The answer key comes from DNA barcodes in a published lineage-tracing
experiment, not from a model or from hand labels. Everything runs on two CPU cores, with
no paid API, and every number below was written by a CI run you can open.

**Short answer: not at this scale.** On clones no model had seen, logistic regression on
50 principal components matched the pretrained transformer's accuracy (66.2% vs. 65.7%).
It did slightly better on log loss and on neutrophil-versus-monocyte AUROC. It also
trains in about a second, while the transformer needs 75 minutes of pretraining.
Pretraining did help the transformer itself when only 10% of the labels were available.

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

**Data.** 130,887 cells, 5,864 clones. Labeled day-2 cells: 1,207 for training (809 clones), 397 for validation (280 clones), 376 for test (267 clones), 1.46 per clone on average. Fates: Baso, Ccr7_DC, Eos, Erythroid, Lymphoid, Mast, Meg, Monocyte, Neutrophil, pDC.

### Test set

376 day-2 cells from 267 clones that no model saw in any form, pretraining included. Each model was scored once, with the settings frozen on validation.

| Model | Dominant fate, accuracy | Macro-F1 | Log loss ↓ | Neutrophil vs. monocyte, AUROC | N/M bias, Pearson r | Calibration error ↓ |
|---|---|---|---|---|---|---|
| Prior | 0.446 [0.37, 0.52] | 0.062 [0.06, 0.09] | 1.418 [1.32, 1.52] | 0.500 [0.50, 0.50] | n/a | 0.068 [0.01, 0.14] |
| Nearest neighbors (PCA) | 0.657 [0.60, 0.71] | 0.299 [0.27, 0.45] | 0.887 [0.79, 0.99] | 0.835 [0.77, 0.89] | 0.584 [0.48, 0.67] | 0.053 [0.04, 0.11] |
| Logistic regression (PCA) | 0.662 [0.61, 0.71] | 0.354 [0.30, 0.54] | 0.889 [0.78, 1.02] | 0.838 [0.79, 0.89] | 0.596 [0.50, 0.68] | 0.062 [0.05, 0.12] |
| Logistic regression (genes) | 0.657 [0.60, 0.71] | 0.280 [0.25, 0.43] | 0.974 [0.89, 1.07] | 0.833 [0.77, 0.88] | 0.574 [0.47, 0.67] | 0.124 [0.08, 0.18] |
| MLP (genes) | 0.697 [0.64, 0.75] | 0.325 [0.29, 0.49] | 0.894 [0.78, 1.02] | 0.849 [0.79, 0.90] | 0.614 [0.51, 0.70] | 0.059 [0.05, 0.12] |
| Pretrained transformer, frozen | 0.649 [0.59, 0.70] | 0.302 [0.27, 0.45] | 0.987 [0.87, 1.13] | 0.804 [0.74, 0.86] | 0.528 [0.42, 0.62] | 0.075 [0.05, 0.13] |
| Transformer, no pretraining | 0.662 [0.60, 0.71] | 0.314 [0.26, 0.48] | 0.952 [0.84, 1.09] | 0.825 [0.77, 0.88] | 0.583 [0.47, 0.68] | 0.064 [0.04, 0.11] |
| Pretrained transformer, fine-tuned | 0.657 [0.60, 0.71] | 0.320 [0.29, 0.48] | 0.938 [0.82, 1.09] | 0.801 [0.74, 0.86] | 0.537 [0.42, 0.64] | 0.042 [0.03, 0.10] |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/model_comparison-dark.png">
  <img alt="Test-set accuracy and neutrophil-versus-monocyte AUROC for each model, with 95% intervals over clones" src="figures/model_comparison.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fate_landscape-dark.png">
  <img alt="Cells on the paper's SPRING layout. Left: mature neutrophils, monocytes and other types. Middle: day-2 test cells colored by what their sisters became. Right: the same cells colored by the fine-tuned transformer's prediction" src="figures/fate_landscape.png" width="100%">
</picture>

**Paired differences on test** (A minus B; the same clone resamples for both):

| Question | A − B | Accuracy | Log loss (negative favors A) | N/M AUROC |
|---|---|---|---|---|
| Does pretraining help the same network? | Pretrained transformer, fine-tuned − Transformer, no pretraining | -0.005 [-0.056, +0.042] | -0.014 [-0.073, +0.050] | -0.024 [-0.059, +0.009] |
| Does the pretrained transformer beat the best simple baseline? | Pretrained transformer, fine-tuned − Logistic regression (PCA) | -0.005 [-0.049, +0.038] | +0.049 [+0.001, +0.102] | -0.037 [-0.072, -0.007] |
| Frozen transformer embeddings vs. PCA, same classifier | Pretrained transformer, frozen − Logistic regression (PCA) | -0.014 [-0.060, +0.036] | +0.099 [+0.051, +0.147] | -0.034 [-0.073, +0.004] |
| Is there fate signal in the day-2 transcriptome at all? | Logistic regression (PCA) − Prior | +0.216 [+0.134, +0.302] | -0.529 [-0.645, -0.420] | +0.338 [+0.285, +0.387] |

**What a cell-level random split would have reported.** Same two models, same settings, trained on a random split of cells instead of clones (60% train, 20% test). 43% of those test cells had a sister cell in training.

| Model | Accuracy, clone split (this benchmark) | Accuracy, random cell split | N/M AUROC, clone split | N/M AUROC, random cell split |
|---|---|---|---|---|
| Logistic regression (PCA) | 0.662 [0.61, 0.71] | 0.668 [0.62, 0.71] | 0.838 [0.79, 0.89] | 0.851 [0.81, 0.89] |
| Nearest neighbors (PCA) | 0.657 [0.60, 0.71] | 0.646 [0.60, 0.69] | 0.835 [0.77, 0.89] | 0.863 [0.82, 0.90] |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/leakage-dark.png">
  <img alt="The same two models scored under the clone split and under a random cell split" src="figures/leakage.png" width="100%">
</picture>

**Fewer labels.** Frozen settings, trained on nested subsets of the training clones (one seed per transformer), scored on the same test cells. Dominant-fate accuracy:

| Model | 10% of training clones (81) | 25% of training clones (202) | 50% of training clones (404) | 100% of training clones (809) |
|---|---|---|---|---|
| Nearest neighbors (PCA) | 0.522 [0.45, 0.59] | 0.630 [0.57, 0.69] | 0.649 [0.59, 0.70] | 0.657 [0.60, 0.71] |
| Logistic regression (PCA) | 0.603 [0.54, 0.66] | 0.670 [0.62, 0.72] | 0.654 [0.60, 0.71] | 0.662 [0.61, 0.71] |
| Transformer, no pretraining | 0.432 [0.36, 0.50] | 0.578 [0.53, 0.63] | 0.619 [0.57, 0.67] | 0.662 [0.61, 0.72] |
| Pretrained transformer, fine-tuned | 0.546 [0.48, 0.60] | 0.627 [0.57, 0.68] | 0.659 [0.60, 0.71] | 0.657 [0.60, 0.71] |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/label_efficiency-dark.png">
  <img alt="Test accuracy as the number of training clones shrinks" src="figures/label_efficiency.png" width="100%">
</picture>

Test run: [CI run 4](https://github.com/jordanshamu/stem-cell-fate-benchmark/actions/runs/48434365103), commit `6fec674`, 2 CPU cores, torch 2.15.0+cpu.

### Pretraining

3,630 steps over 232,208 cells (2.14 passes over 108,680 unlabeled cells) in 75 minutes, 1.07M parameters. On 2,318 held-out cells the model names a hidden gene correctly 11.8% of the time, against 0.6% for guessing the most common gene at that rank and 0.05% by chance. Held-out masked-gene loss: 7.62 at the start, 4.04 at the end.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pretraining-dark.png">
  <img alt="Held-out masked-gene accuracy over pretraining steps" src="figures/pretraining.png" width="100%">
</picture>

Nearest genes to a few markers in the learned gene embeddings (cosine similarity; the list of markers was fixed before the run):

| Marker | Five nearest genes |
|---|---|
| Gata1 | Slc41a3 (0.85), Spns2 (0.82), Phlda2 (0.81), Tcrg-C1 (0.81), Prkca (0.81) |
| Pf4 | Id2 (0.64), Ctsd (0.63), Itga2b (0.62), Alox5 (0.60), Mcemp1 (0.59) |
| Itga2b | Slc7a8 (0.77), Cobl (0.70), Gem (0.70), Ptprg (0.66), Id2 (0.65) |
| Mpo | Gstm1 (0.77), Lgals1 (0.62), Prtn3 (0.60), Set (0.59), Elane (0.59) |
| Elane | Gsr (0.71), Prtn3 (0.63), Plac8 (0.62), S100a8 (0.62), S100a9 (0.60) |
| Csf1r | Klf4 (0.84), Myadm (0.80), Irf7 (0.75), Igsf6 (0.75), Fgr (0.73) |
| Irf8 | Rassf4 (0.82), Ddt (0.81), Il6ra (0.81), Bex6 (0.80), Gpr183 (0.80) |
| Prss34 | Cpa3 (0.77), Akr1c18 (0.77), Mcpt8 (0.74), Tpsg1 (0.62), Gzmb (0.60) |
| Cpa3 | Prss34 (0.77), Gzmb (0.73), Mcpt8 (0.69), Tpsg1 (0.69), Akr1c18 (0.68) |
| Dntt | Ly6d (0.75), Tcf7 (0.74), Ccr7 (0.72), Gzma (0.69), Trdc (0.68) |

### Cost on 2 CPU cores

| Model | Training time, final model | Including the settings search | Prediction, ms per 1,000 cells |
|---|---|---|---|
| Prior | 0.0 s | 0.0 s | 0 |
| Nearest neighbors (PCA) | 0.0 s | 0.0 s | 56 |
| Logistic regression (PCA) | 1.1 s | 6.7 s | 1 |
| Logistic regression (genes) | 1.7 s | 9.5 s | 3 |
| MLP (genes) | 6.7 s | 9.7 s | 31 |
| Pretrained transformer, frozen | 1.1 s | 6.4 s | 1 |
| Transformer, no pretraining | 384.1 s | 647.0 s | 13608 |
| Pretrained transformer, fine-tuned | 479.2 s | 743.6 s | 13726 |

Training times leave out pretraining (75 minutes, shared by both pretrained models). Prediction times cover the model alone, not computing its inputs (PCA projection, tokenization, or the frozen encoder's embeddings for the frozen model). The transformers and the MLP average three seeds, so they predict three times.

Validation run: [CI run 3](https://github.com/jordanshamu/stem-cell-fate-benchmark/actions/runs/48414210397), commit `542567b`, 2 CPU cores, torch 2.15.0+cpu.

<!-- RESULTS:END -->

## What the numbers say

- **A day-2 cell's RNA carries fate signal.** Logistic regression on PCA named the
  clone's dominant fate for 66.2% of test cells. Always guessing the most common fate
  gets 44.6% (difference +0.216, interval +0.134 to +0.302). It separated
  neutrophil-biased from monocyte-biased cells with an AUROC of 0.838.
- **The pretrained transformer did not beat that baseline.** Its accuracy was the same
  within noise (−0.005, interval −0.049 to +0.038). It was slightly worse on log loss
  (+0.049, interval +0.001 to +0.102) and on neutrophil-versus-monocyte AUROC (−0.037,
  interval −0.072 to −0.007).
- **With all the labels, pretraining didn't help the transformer either.** Starting from
  pretrained weights instead of random ones changed accuracy by −0.005 (interval −0.056
  to +0.042).
- **Pretraining did help when labels were scarce.** With 10% of the training clones
  (81 clones), the pretrained transformer reached 0.546 accuracy, against 0.432 from a
  random start. Logistic regression on PCA reached 0.603. PCA also learns from the
  unlabeled cells, and here it was the better use of them. Each transformer point is
  one seed.
- **The frozen embeddings were weaker features than PCA.** With the same classifier on
  top, log loss was worse by +0.099 (interval +0.051 to +0.147).
- **Pretraining learned real biology; it just added nothing PCA didn't already capture
  for this task.**
  - Held-out masked-gene accuracy reached 11.8%, against 0.6% for the best trivial
    guess.
  - In the learned gene embeddings, Elane sits with Prtn3, S100a8 and S100a9
    (neutrophil granule genes).
  - Prss34 sits with Cpa3 and Mcpt8 (basophil and mast cell genes), and Pf4 with
    Itga2b (megakaryocyte genes).
- **A random split would have changed little here.** 43% of the random split's test
  cells had a sister in training. Yet accuracy went only from 0.662 to 0.668 (logistic
  regression) and from 0.657 to 0.646 (nearest neighbors), and AUROC from 0.838 to
  0.851 and from 0.835 to 0.863. Both models average over many cells: logistic regression
  is strongly regularized over 50 components, and nearest neighbors averages 30 cells.
  So one sister has little pull. A model that memorizes individual cells could gain
  more from the leak; this benchmark didn't test one.
- **The MLP had the highest test accuracy, 0.697.** But its log loss matched logistic
  regression's (0.894 vs. 0.889), and it wasn't among the comparisons fixed before the
  test run. So I don't claim it's better.

**What I'd ship: logistic regression on PCA.**
- Its accuracy falls inside every other trained model's 95% interval.
- Nearest neighbors is as good on log loss (0.887 vs. 0.889), but it needs the whole
  training set at prediction time and has a lower macro-F1 (0.299 vs. 0.354).
- It still led with 10% of the labels.
- On two CPU cores it trains in about a second and scores 1,000 cells in about a
  millisecond. The pretrained transformer needs 75 minutes of pretraining plus 8
  minutes of fine-tuning, and about 14 seconds per 1,000 cells for its three-seed
  ensemble.

For pretraining to pay off here, it would have to beat a representation that PCA
learns from the same unlabeled cells in seconds. At this scale, it didn't.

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

## What I learned

- **Read the data, not the docs.** The data page says undifferentiated cells are labeled
  "undiff". The file says "Undifferentiated". A check that fails at startup caught it in
  the first minute, not after a two-hour run.
- **Check that every model got the budget you meant.** Pretraining quietly used 49 of
  its 75 minutes, because it planned its steps from its slowest ones. I only saw it by
  reading the steps and seconds the run had logged.
- **A setting on the edge of its grid is a warning sign.** In the first validation run,
  every tuned model chose an edge value. An under-tuned baseline is the most common
  objection to foundation-model comparisons, so I extended the grids with one rule for
  every model before touching the test set.
- **Learning real structure isn't the same as being useful.** The pretrained model's
  gene embeddings recover known lineage programs, yet they predicted fate worse than
  PCA. Both checks are needed.
- **On a small test set, most rankings are noise.** With 376 test cells from 267 clones,
  the accuracy gaps between trained models (half a point to a few points) mean nothing.
  Paired bootstrap over clones separated them from the differences that held, such as
  the transformer's lower neutrophil-versus-monocyte AUROC.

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
- The MLP and the pretrained transformer chose the lowest learning rate in their
  extended grids. For the pretrained transformer, the top two settings differed by
  less than 0.0001 in validation log loss. Grids were extended once, by rule, and not again.
- The label-efficiency curve uses one seed per transformer at each size.
- The leakage check used the two cheapest models, both of which average over many cells.
- The test set holds only the clones that hash into it (counts are in the results), so
  differences of a few points can sit inside the intervals. The paired comparisons say
  which differences are clear.

## Run it

```bash
git clone https://github.com/jordanshamu/stem-cell-fate-benchmark && cd stem-cell-fate-benchmark
make install        # CPU-only PyTorch, then this package
make test           # unit and end-to-end tests, about 10 seconds
fatebench smoke     # the whole pipeline on a tiny synthetic fixture (tests only; its numbers mean nothing)

make data           # download the four raw files (2.07 GB), check their hashes, build the dataset
make val            # pretrain, train every model, choose settings, freeze (1 h 40 min in CI run 3)
make final          # score the frozen models once on the test clones (under 5 min in CI run 4)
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
