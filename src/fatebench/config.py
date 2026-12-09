"""Load the benchmark config and fingerprint it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path("configs/benchmark.yaml")

# Sections that decide what the test numbers mean. A change to any of them after the
# freeze makes the test stage refuse to run.
FROZEN_SECTIONS = (
    "labels",
    "splits",
    "features",
    "tokenizer",
    "encoder",
    "pretrain",
    "finetune",
    "mlp",
    "baselines",
    "eval",
)


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(path)
    return cfg


def config_hash(cfg: dict, sections: tuple[str, ...] = FROZEN_SECTIONS) -> str:
    subset = {k: cfg[k] for k in sections if k in cfg}
    blob = json.dumps(subset, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()
