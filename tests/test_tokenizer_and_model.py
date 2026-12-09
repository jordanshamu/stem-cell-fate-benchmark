import numpy as np
import pytest
import scipy.sparse as sp
import torch

from fatebench.model import (
    CellEncoder,
    EncoderConfig,
    FateClassifier,
    MaskedGeneModel,
    mask_tokens,
    soft_cross_entropy,
)
from fatebench.prepare import select_hvg
from fatebench.tokenizer import EMPTY, N_SPECIAL, PAD, nonzero_medians, rank_tokens


def test_rank_tokens_by_hand():
    # cell 0 expression (not log) = [4, 1, 9, 0]; gene medians = [2, 1, 3, 1]
    # scores = [2, 1, 3, -] -> order gene2, gene0, gene1
    raw = np.array([[4.0, 1.0, 9.0, 0.0], [0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]])
    X = sp.csr_matrix(np.log1p(raw))
    med = np.array([2.0, 1.0, 3.0, 1.0])
    tok = rank_tokens(X, med, context_length=4)
    g = N_SPECIAL
    assert tok[0].tolist() == [g + 2, g + 0, g + 1, PAD]
    assert tok[1].tolist() == [EMPTY, PAD, PAD, PAD]
    # cell 2: scores gene0 = 2/2 = 1, gene1 = 2/1 = 2 -> gene1 first
    assert tok[2].tolist() == [g + 1, g + 0, PAD, PAD]
    assert rank_tokens(X, med, context_length=2)[0].tolist() == [g + 2, g + 0]


def test_rank_ties_break_by_gene_index():
    X = sp.csr_matrix(np.log1p(np.array([[3.0, 3.0, 3.0]])))
    tok = rank_tokens(X, np.ones(3), 3)
    assert tok[0].tolist() == [N_SPECIAL + 0, N_SPECIAL + 1, N_SPECIAL + 2]


def test_nonzero_medians():
    raw = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [0.0, 0.0]])
    med = nonzero_medians(sp.csr_matrix(np.log1p(raw)))
    assert med.tolist() == pytest.approx([3.0, 1.0])


def test_select_hvg_prefers_overdispersed_genes():
    mean = np.array([1.0, 1.0, 1.0, 1.0, 0.001])
    var = np.array([1.0, 1.0, 9.0, 1.0, 50.0])  # gene 2 is over-dispersed; gene 4 is below min_mean
    idx, z = select_hvg(mean, var, n_top=1, n_bins=1, min_mean=0.01)
    assert idx.tolist() == [2]
    assert np.isinf(z[4])


def small_cfg():
    return EncoderConfig(n_genes=20, context_length=8, d_model=16, n_layers=2, n_heads=2, d_ff=32, dropout=0.0)


def test_masking_only_touches_genes():
    g = torch.Generator().manual_seed(0)
    tokens = torch.tensor([[N_SPECIAL + 1, N_SPECIAL + 5, PAD, PAD], [N_SPECIAL + 3, PAD, PAD, PAD]])
    corrupted, targets = mask_tokens(tokens, 20, 0.15, g)
    assert ((targets != -100).sum(1) >= 1).all()  # at least one per cell
    assert (targets[tokens == PAD] == -100).all()
    sel = targets != -100
    assert torch.equal(targets[sel], tokens[sel] - N_SPECIAL)
    assert (corrupted[tokens == PAD] == PAD).all()


def test_masked_gene_model_trains_and_ties_weights():
    torch.manual_seed(0)
    m = MaskedGeneModel(small_cfg())
    assert m.head.encoder.tok is m.encoder.tok  # output layer reads the input embeddings
    tokens = torch.randint(N_SPECIAL, N_SPECIAL + 20, (6, 8))
    x, y = mask_tokens(tokens, 20, 0.3, torch.Generator().manual_seed(1))
    loss = m(x, y)
    loss.backward()
    assert torch.isfinite(loss) and m.encoder.tok.weight.grad is not None


def test_embedding_ignores_padding():
    torch.manual_seed(0)
    enc = CellEncoder(EncoderConfig(n_genes=20, context_length=8, d_model=16, n_layers=2, n_heads=2,
                                    d_ff=32, dropout=0.0)).eval()
    a = torch.tensor([[N_SPECIAL + 1, N_SPECIAL + 2, N_SPECIAL + 3, PAD]])
    b = torch.tensor([[N_SPECIAL + 1, N_SPECIAL + 2, N_SPECIAL + 3, PAD, PAD, PAD]])
    with torch.no_grad():
        assert torch.allclose(enc.embed(a), enc.embed(b), atol=1e-5)


def test_classifier_shape_and_soft_ce():
    torch.manual_seed(0)
    clf = FateClassifier(CellEncoder(small_cfg()), n_fates=4)
    logits = clf(torch.randint(N_SPECIAL, N_SPECIAL + 20, (3, 8)))
    assert logits.shape == (3, 4)
    target = torch.eye(4)[[0, 2, 3]]
    expected = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 2, 3]))
    assert torch.allclose(soft_cross_entropy(logits, target), expected)


def _pretrain_cfg(**over):
    cfg = dict(seed=0, heldout_fraction=0.1, lr=1e-3, weight_decay=0.0, max_minutes=10.0,
               max_steps=30, warmup_steps=5, batch_size=16, mask_rate=0.15)
    cfg.update(over)
    return cfg


def test_pretraining_runs_its_planned_steps():
    from fatebench.neural import pretrain

    tokens = np.random.default_rng(0).integers(N_SPECIAL, N_SPECIAL + 20, (200, 8)).astype(np.int32)
    _, info = pretrain(tokens, small_cfg(), _pretrain_cfg(), log=lambda *_: None)
    assert info["stopped_by"] == "planned steps"
    assert info["steps"] == 30 and info["plans"][0]["at_step"] == 20


def test_pretraining_stops_on_its_time_budget():
    from fatebench.neural import pretrain

    tokens = np.random.default_rng(0).integers(N_SPECIAL, N_SPECIAL + 20, (200, 8)).astype(np.int32)
    _, info = pretrain(tokens, small_cfg(), _pretrain_cfg(max_minutes=1e-5, max_steps=10_000),
                       log=lambda *_: None)
    assert info["stopped_by"] == "time budget"
    assert info["steps"] < 10_000
