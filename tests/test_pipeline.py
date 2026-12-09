"""The whole protocol on the synthetic fixture: stages, guards, report. The fixture's
numbers mean nothing; these tests check that the machinery behaves."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from fatebench.download import download
from fatebench.evaluate import ARMS, ProtocolError, run_test, run_val
from fatebench.report import report


@pytest.fixture(scope="module")
def ran(fixture_cfg, prepared):
    cfg = fixture_cfg
    res, mod = Path(cfg["paths"]["results"]), Path(cfg["paths"]["models"])
    run_val(cfg, res, mod, log=lambda *_: None)
    run_test(cfg, res, mod, log=lambda *_: None)
    return cfg, res, mod


def test_every_arm_frozen_and_scored(ran):
    _, res, _ = ran
    frozen = json.loads((res / "frozen.json").read_text())
    assert set(frozen["arms"]) == set(ARMS)
    assert frozen["reference_baseline"] in ("knn_pca", "logreg_pca", "logreg_genes")
    for arm in ARMS:
        rec = json.loads((res / "test" / f"{arm}.json").read_text())
        assert rec["stage"] == "test" and rec["provenance"]["python"]
        preds = pd.read_csv(res / "test" / "predictions" / f"{arm}.csv.gz")
        assert len(preds) == rec["n_cells"]
        assert preds.filter(like="p_").sum(axis=1).round(3).eq(1.0).all()


def test_planted_signal_is_found(ran):
    _, res, _ = ran
    ll = {a: json.loads((res / "test" / f"{a}.json").read_text())["metrics"]["log_loss"]["value"]
          for a in ("prior", "logreg_pca")}
    assert ll["logreg_pca"] < ll["prior"]


def test_test_stage_refuses_a_second_run(ran):
    cfg, res, mod = ran
    with pytest.raises(ProtocolError, match="already exist"):
        run_test(cfg, res, mod, log=lambda *_: None)


def test_test_stage_refuses_changed_config(ran):
    cfg, res, mod = ran
    changed = copy.deepcopy(cfg)
    changed["baselines"]["knn_k"] = [7]
    with pytest.raises(ProtocolError, match="config changed"):
        run_test(changed, res, mod, rerun_reason="test", log=lambda *_: None)


def test_test_stage_refuses_changed_weights(ran, tmp_path):
    cfg, res, mod = ran
    path = mod / "xfmr_scratch_seed0.pt"
    backup = tmp_path / "w.pt"
    backup.write_bytes(path.read_bytes())
    state = torch.load(path, weights_only=True)
    key = next(k for k, v in state.items() if v.is_floating_point())
    state[key] = state[key] + 1
    torch.save(state, path)
    try:
        with pytest.raises(ProtocolError, match="frozen weights"):
            run_test(cfg, res, mod, rerun_reason="test", log=lambda *_: None)
    finally:
        path.write_bytes(backup.read_bytes())


def test_validation_refuses_after_test(ran):
    cfg, res, mod = ran
    with pytest.raises(ProtocolError, match="re-select settings"):
        run_val(cfg, res, mod, arms=["prior"], log=lambda *_: None)


def test_report_check_detects_drift(ran):
    cfg, res, _ = ran
    readme = Path(cfg["paths"]["readme"])
    readme.write_text("# x\n\n<!-- RESULTS:START -->\n<!-- RESULTS:END -->\n")
    assert report(cfg, res, Path(cfg["paths"]["figures"]), readme, check=True) is False
    report(cfg, res, Path(cfg["paths"]["figures"]), readme, check=False)
    assert report(cfg, res, Path(cfg["paths"]["figures"]), readme, check=True) is True
    readme.write_text(readme.read_text().replace("Test set", "Test  set"))
    assert report(cfg, res, Path(cfg["paths"]["figures"]), readme, check=True) is False


def test_download_rejects_a_changed_file(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("hello")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {"a.txt": {"sha256": "0" * 64, "bytes": 5}}}))
    cfg = {"data": {"raw_dir": str(raw), "files": {"a": "a.txt"}, "manifest": str(manifest), "base_url": None}}
    with pytest.raises(ValueError, match="does not match the pinned"):
        download(cfg, log=lambda *_: None)
