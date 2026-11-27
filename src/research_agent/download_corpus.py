"""Download the 100 pinned arXiv PDFs for the lit-review eval corpus.

Reads corpus-versions-pinned.json (same folder), downloads the exact pinned
version of each paper from arXiv, and saves them to ./corpus/.

Usage:
    python3 download-corpus.py [--manifest corpus-versions-pinned.json] [--out corpus]
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path

DELAY_S = 3
MAX_RETRIES = 3
TIMEOUT_S = 120
MIN_PDF_BYTES = 50_000

# Repo root = two levels up from this file (src/research_agent/ -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]


def download_one(pinned_id: str, dest: Path) -> str:
    url = f"https://arxiv.org/pdf/{pinned_id}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "lit-review-eval-corpus/1.0 (research use)"},
    )
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                return f"not-a-pdf ({len(data)} bytes)"
            dest.write_bytes(data)
            return f"ok ({len(data) / 1e6:.1f} MB)"
        except Exception as e:  # noqa: BLE001 - retry whatever failed
            last_err = e
            time.sleep(DELAY_S * attempt)
    return f"failed: {last_err}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest", default=REPO_ROOT / "dataset" / "corpus-versions-pinned.json"
    )
    ap.add_argument("--out", default=REPO_ROOT / "dataset" / "corpus")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    papers = manifest["papers"]
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    log = {}
    for i, (pid, info) in enumerate(sorted(papers.items()), 1):
        pinned = info["pinned_id"]
        dest = outdir / f"{pinned}.pdf"
        if dest.exists() and dest.stat().st_size > MIN_PDF_BYTES:
            status = f"skipped (already have {dest.stat().st_size / 1e6:.1f} MB)"
        else:
            status = download_one(pinned, dest)
            time.sleep(DELAY_S)
        log[pid] = {"pinned_id": pinned, "status": status}
        print(f"[{i:3d}/100] {pinned}: {status}", flush=True)

    (outdir / "download-log.json").write_text(json.dumps(log, indent=2))
    ok = sum(1 for v in log.values() if v["status"].startswith("ok"))
    skipped = sum(1 for v in log.values() if v["status"].startswith("skipped"))
    failed = [
        k for k, v in log.items() if v["status"].startswith(("failed", "not-a-pdf"))
    ]
    total_mb = sum(p.stat().st_size for p in outdir.glob("*.pdf")) / 1e6
    print(
        f"\nDone: {ok} downloaded, {skipped} skipped, {len(failed)} failed, {total_mb:.0f} MB total"
    )
    if failed:
        print("Failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
