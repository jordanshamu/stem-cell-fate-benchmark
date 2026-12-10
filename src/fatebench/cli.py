"""Command line: fatebench <command>. Run `fatebench -h` for the list."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from .config import load_config


def _paths(cfg: dict) -> dict:
    p = cfg.get("paths", {})
    return {
        "results": Path(p.get("results", "results")),
        "models": Path(p.get("models", "models")),
        "figures": Path(p.get("figures", "figures")),
        "readme": Path(p.get("readme", "README.md")),
    }


def cmd_fixture(args) -> None:
    from .fixture import write_fixture

    out = write_fixture(args.out, seed=args.seed)
    print(f"wrote fixture files to {out}")


def cmd_download(args) -> None:
    from .download import download

    download(load_config(args.config), pin=args.pin)


def cmd_prepare(args) -> None:
    from .prepare import prepare

    cfg = load_config(args.config)
    s = prepare(cfg, Path(cfg["data"]["raw_dir"]), Path(cfg["data"]["processed_dir"]), _paths(cfg)["results"])
    keys = ["n_cells", "n_clones", "n_cells_in_a_clone", "n_reference_cells", "fates",
            "labeled_day2_cells", "labeled_day2_clones", "seconds"]
    print(json.dumps({k: s[k] for k in keys}, indent=2))


def cmd_run(args) -> None:
    from .evaluate import run_test, run_val

    cfg = load_config(args.config)
    p = _paths(cfg)
    arms = args.arms.split(",") if args.arms else None
    t0 = time.time()
    if args.stage == "val":
        run_val(cfg, p["results"], p["models"], arms=arms, rerun_reason=args.rerun_reason)
    else:
        run_test(cfg, p["results"], p["models"], arms=arms, rerun_reason=args.rerun_reason,
                 extras=not args.no_extras)
    print(f"{args.stage} stage finished in {time.time() - t0:.0f} s")


def cmd_report(args) -> None:
    from .report import report

    cfg = load_config(args.config)
    p = _paths(cfg)
    ok = report(cfg, p["results"], p["figures"], p["readme"], check=args.check, figures=not args.no_figures)
    if args.check and not ok:
        print("README results block is out of date: run `fatebench report`", file=sys.stderr)
        sys.exit(1)


def cmd_smoke(args) -> None:
    """Whole pipeline on the synthetic fixture, in a scratch folder. Proves the commands
    run end to end; its numbers mean nothing."""
    from .download import download
    from .evaluate import run_test, run_val
    from .fixture import write_fixture
    from .prepare import prepare
    from .report import report

    cfg = load_config(args.config)
    p = _paths(cfg)
    for d in (Path(cfg["data"]["processed_dir"]), p["results"], p["models"], p["figures"]):
        shutil.rmtree(d, ignore_errors=True)
    write_fixture(cfg["data"]["raw_dir"])
    download(cfg)
    prepare(cfg, Path(cfg["data"]["raw_dir"]), Path(cfg["data"]["processed_dir"]), p["results"])
    run_val(cfg, p["results"], p["models"])
    run_test(cfg, p["results"], p["models"])
    report(cfg, p["results"], p["figures"], p["readme"], check=False)
    print("smoke run finished")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fatebench", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--config", default="configs/benchmark.yaml")
        sp.set_defaults(fn=fn)
        return sp

    sp = add("fixture", cmd_fixture, "write the tiny synthetic fixture")
    sp.add_argument("--out", default="data/fixture/raw")
    sp.add_argument("--seed", type=int, default=0)
    sp = add("download", cmd_download, "download raw files and check their hashes")
    sp.add_argument("--pin", action="store_true", help="record the hashes in the manifest")
    add("prepare", cmd_prepare, "build the processed dataset, labels and splits")
    sp = add("run", cmd_run, "run the validation or test stage")
    sp.add_argument("--stage", choices=["val", "test"], required=True)
    sp.add_argument("--arms", default=None, help="comma-separated subset of models")
    sp.add_argument("--rerun-reason", default=None)
    sp.add_argument("--no-extras", action="store_true", help="skip leakage and label-efficiency analyses")
    sp = add("report", cmd_report, "write README tables and figures from results files")
    sp.add_argument("--check", action="store_true", help="fail if the README is out of date")
    sp.add_argument("--no-figures", action="store_true", help="update the README text only")
    sp = add("smoke", cmd_smoke, "run everything on the fixture")
    sp.set_defaults(config="configs/fixture.yaml")

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
