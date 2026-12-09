from __future__ import annotations

import copy
from pathlib import Path

import pytest

from fatebench.config import load_config
from fatebench.fixture import write_fixture

ROOT = Path(__file__).resolve().parents[1]


def fixture_config(tmp: Path) -> dict:
    cfg = load_config(ROOT / "configs" / "fixture.yaml")
    cfg = copy.deepcopy(cfg)
    cfg["data"]["raw_dir"] = str(tmp / "raw")
    cfg["data"]["processed_dir"] = str(tmp / "processed")
    cfg["paths"] = {
        "results": str(tmp / "results"),
        "models": str(tmp / "models"),
        "figures": str(tmp / "figures"),
        "readme": str(tmp / "README.md"),
    }
    return cfg


@pytest.fixture(scope="session")
def fixture_cfg(tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("fixture")
    cfg = fixture_config(tmp)
    write_fixture(cfg["data"]["raw_dir"])
    return cfg


@pytest.fixture(scope="session")
def prepared(fixture_cfg) -> dict:
    from fatebench.prepare import load_prepared, prepare

    cfg = fixture_cfg
    prepare(cfg, Path(cfg["data"]["raw_dir"]), Path(cfg["data"]["processed_dir"]), Path(cfg["paths"]["results"]))
    return load_prepared(Path(cfg["data"]["processed_dir"]))
