# Design decisions

Each choice below has a reason and, where it matters, the alternative I rejected. These
are the questions I'd expect in a review of this project.

## The task

**Predict from day-2 cells that are still undifferentiated.** Some day-2 cells are already
annotated as mature. Keeping them would let a model score points by recognizing a
neutrophil, not by predicting one. `require_undiff_at_origin: true` drops them.

**The target is the clone's fate distribution.** A clone that made 2 neutrophils and
1 monocyte gives each of its day-2 cells the target (neutrophil 2/3, monocyte 1/3). The
alternative, taking the most common fate as a hard label, throws away the mixed clones'
information and treats a 2-1 clone the same as a 20-0 clone. Dominant-fate accuracy is
still reported, because it is easy to read and comparable in spirit to the paper's 60%.
Cells whose clone has a tie are left out of accuracy and macro-F1. They stay in log loss.

**One clone, one split.** The unit of independence is the clone. The split is
`sha256("fatebench-v1:<clone index>") mod 100`, so anyone can recompute it from the clone
index alone, and it can't be tuned after looking at results.

**Unlabeled data is used, but never from held-out clones.** Gene selection, gene medians
for the tokenizer, the scaler, PCA and pretraining all use reference cells: training
clones plus cells without a barcode. Using validation or test cells without their labels
("transductive" use) is common and arguably fine, but it is one more thing to defend. This
setup doesn't need the defense.

## The models

**Why these baselines.** The prior answers "is there any signal at all?" Nearest
neighbors is what most trajectory methods do in spirit: average the fates of similar
cells. Logistic regression on PCs and on genes are the standard strong baselines in
single-cell benchmarking. An MLP on genes separates "deep" from "pretrained".

**Soft labels for logistic regression.** scikit-learn's logistic regression takes hard
labels. Each cell is repeated once per fate its clone produced, weighted by that fate's
share. The multinomial loss over the expanded rows equals the soft cross-entropy, so it
is the same model the neural networks optimize. The weights per cell sum to 1, so the
regularization strength means the same thing as with hard labels.

**Rank-value encoding (Geneformer).** Raw counts vary with sequencing depth and capture
efficiency. Ranks don't. Dividing by each gene's non-zero median across the corpus first
moves ubiquitous genes down and cell-specific genes up. The model gets no values, only
order, so it can't latch onto library size.

**Masked gene prediction.** Hide 15% of a cell's genes (80% replaced by a mask token, 10%
by a random gene, 10% left in place, as in BERT) and predict which gene was there. To do
that, the model has to learn which genes appear together. The output layer reuses the input
gene embeddings, so the learned embeddings can be inspected directly. The report lists the
nearest genes to a few markers that were chosen before the run.

**Two trivial baselines for pretraining itself.** Held-out masked-gene accuracy alone
doesn't say whether anything was learned, because rank position strongly constrains which
gene sits there. The report compares it with guessing the most common gene overall and the
most common gene at that rank position.

**Size.** On two CPU threads, the 4-layer, 128-dimension encoder trained at about 30 cells
per second with a 256-gene context and about 90 with a 128-gene context. The 128 context
fits several passes over the unlabeled cells into the 75-minute budget, so it is the
setting in the config.

**Time-budgeted pretraining.** GitHub's runners vary in speed. Pretraining measures its
first 20 steps, then plans how many steps fit in the budget and sets the cosine schedule
for that many. The steps actually taken are reported. The alternative, a fixed step
count, either runs out of time or leaves budget unused.

**Fine-tuning.** The encoder and the classifier head get separate learning rates. The
encoder rate comes from a two-value grid, chosen on validation log loss with seed 0. Seeds
1 and 2 then train at the chosen rate, and the three models' probabilities are averaged.
Early stopping uses validation loss. The from-scratch transformer gets exactly the same
procedure, so the comparison isolates pretraining.

**Frozen probe.** Logistic regression on the frozen pretrained embeddings, with the same
regularization grid as the PCA model, answers whether pretraining produced a better
representation than PCA did on the same cells.

## The protocol

**Validation stage.** Trains everything on training clones, picks each model's settings
on validation log loss, saves neural weights in half precision, and writes
`results/frozen.json` with the choices, the SHA-256 of every saved file, the config hash and
the split hash. Validation metrics are computed from the half-precision weights after a
round trip, so the stored weights are the ones measured.

**Test stage.** Loads the frozen weights (retraining only the deterministic baselines) and
scores the test clones once. It refuses to run if the config hash, split hash or any weight
hash differs, or if a test result already exists, unless given a reason, which is appended
to `results/RERUN_LOG.jsonl`. Re-running validation after test results exist needs a reason
for the same purpose: choosing settings after seeing the test set is the leak this prevents.

**Which baseline is "the" baseline.** The best simple baseline for the headline comparison
is chosen on validation log loss before the test stage and recorded in `frozen.json`. That
keeps the comparison from being picked after the fact.

**Bootstrap over clones.** Resampling cells would treat sisters as independent and give
intervals that are too narrow. Each resample draws clones with replacement and takes all
their cells. All models share the same resamples, so differences are paired.

**Leakage check.** The two cheapest baselines are re-run on a cell-level random split, with
their frozen settings. The report gives the score inflation and the share of test cells that
had a sister in training.

## Changes after the first validation run

The validation stage ran twice. Both changes below were made before the test set was
touched, and they apply the same rule to every model. The first run's numbers are still
in git: commit `293e1fa`, `results/val/`.

1. **Pretraining used 49 of its 75 minutes.** It planned its step count from the first
   20 steps, at about 2.1 s per step. Those steps run slower than the steady pace of
   about 1.3 s per step, so it planned 2,186 steps and stopped while the held-out loss
   was still falling. Pretraining now re-plans at steps 100 and 250 from the speed
   measured since step 20, sets aside time for the remaining held-out evaluations, and
   stops hard at 105% of the budget. All of this happens inside the 300-step warm-up,
   so the learning-rate decay is planned once, from the measured speed.
2. **Every tuned model picked a value at the edge of its grid.** These were the three
   logistic regressions (smallest C), the MLP (smallest learning rate) and both
   fine-tuned transformers (largest learning rate). The best setting could lie beyond
   the grid, and an under-tuned baseline is the most common objection to
   foundation-model comparisons. Each grid got one more value beyond the edge it picked.
   Nearest neighbors had picked k = 30, inside its grid, so its grid didn't change.

The re-run's reason is logged in `results/RERUN_LOG.jsonl`.

## Engineering

- The raw expression matrix (about 130,000 cells by 25,000 genes) is read in chunks.
  Selected genes go into a sparse matrix, so memory stays well within a 7 GB runner.
- Raw files are pinned by SHA-256 in `configs/data_manifest.json`. A changed or truncated
  download fails loudly.
- The test suite uses hand-worked expected values, cross-checks against scikit-learn where
  one exists, and runs the whole protocol on a synthetic fixture in the real file formats.
  That includes every guard: a changed config, tampered weights, a second test run, and
  re-running validation after the test.
- CI runs lint, tests, the fixture pipeline and `fatebench report --check` on every push.
  The benchmark itself runs as a manual workflow on GitHub's CPU runners, which commit
  their own results.
