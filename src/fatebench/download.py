"""Download the raw files from the Klein lab's data page and check them against a
pinned manifest of SHA-256 hashes, so every run reads byte-identical inputs."""

from __future__ import annotations

import json
import shutil
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from .config import sha256_file


def _fetch(url: str, path: Path, retries: int = 3, log=print) -> None:
    tmp = path.with_name(path.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fatebench/0.1 (research benchmark)"})
            with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=1 << 20)
            tmp.replace(path)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            log(f"download failed ({attempt}/{retries}) for {url}: {err}")
            time.sleep(10 * attempt)
    raise RuntimeError(f"could not download {url}")


def download(cfg: dict, pin: bool = False, log=print) -> dict:
    dc = cfg["data"]
    raw_dir = Path(dc["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(dc["manifest"]) if dc.get("manifest") else None
    manifest = {"files": {}}
    if manifest_path and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    observed = {}
    for fname in dc["files"].values():
        path = raw_dir / fname
        if not path.exists():
            if not dc.get("base_url"):
                raise FileNotFoundError(f"{path} is missing and the config has no base_url")
            log(f"downloading {fname}")
            _fetch(dc["base_url"] + fname, path, log=log)
        digest = sha256_file(path)
        pinned = manifest["files"].get(fname)
        if pinned and pinned["sha256"] != digest:
            raise ValueError(
                f"{fname}: sha256 {digest} does not match the pinned {pinned['sha256']}; "
                "the source file changed or the download is corrupt"
            )
        observed[fname] = {"sha256": digest, "bytes": path.stat().st_size}
        log(f"{fname}: {observed[fname]['bytes'] / 1e6:.1f} MB, sha256 {digest[:12]}... "
            f"{'matches pin' if pinned else 'not pinned'}")
    if pin and manifest_path:
        manifest = {
            "source": dc["base_url"],
            "files": observed,
            "pinned_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        log(f"pinned {len(observed)} files in {manifest_path}")
    return observed
