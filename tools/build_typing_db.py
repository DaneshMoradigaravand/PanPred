"""Rebuild panpred/typingdb from the public sources, reproducibly.

Run this to refresh the typing databases; it fetches each one from the
repository that redistributes it, packs it the way PanPred reads it, and
rewrites the manifest. Everything it fetches is public and small: the packed
result is about 1.7 MB, which is why these travel with the software while the
pan-genome panel has to be built from the study's own archive.

    python tools/build_typing_db.py

It overwrites the packed databases, so check the tests still pass afterwards:
tests/test_typing.py asserts against the shipped files, and a scheme update can
move a sequence type.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "panpred" / "typingdb"

MLST_REPO = "https://github.com/tseemann/mlst"
MLST_PATH = "db/pubmlst/ecoli_achtman_4"
CLERMONT_REPO = "https://github.com/A-BN/ClermonTyping"
ABRICATE_RAW = "https://raw.githubusercontent.com/tseemann/abricate/master/db"

LOCI = ("adk", "fumC", "gyrB", "icd", "mdh", "purA", "recA")


def run(command: list[str], cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def sparse_clone(repo: str, path: str, into: Path) -> Path:
    """Clone only the directory wanted; the mlst repo carries every scheme."""
    run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "-q", repo, str(into)])
    run(["git", "sparse-checkout", "set", path], cwd=into)
    return into / path


def fetch(url: str, into: Path) -> Path:
    with urllib.request.urlopen(url, timeout=300) as response, into.open("wb") as out:
        shutil.copyfileobj(response, out)
    return into


def pack(source: Path, target: Path) -> int:
    with source.open("rb") as handle, gzip.open(target, "wb", compresslevel=9) as out:
        shutil.copyfileobj(handle, out)
    return target.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", help="working directory to keep the downloads in")
    args = parser.parse_args()

    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="panpred-typingdb-"))
    work.mkdir(parents=True, exist_ok=True)
    (TARGET / "mlst").mkdir(parents=True, exist_ok=True)

    print(f"working in {work}")
    scheme = sparse_clone(MLST_REPO, MLST_PATH, work / "mlst")
    info = json.loads((scheme / "ecoli_achtman_4_info.json").read_text())
    for locus in LOCI:
        size = pack(scheme / f"{locus}.tfa", TARGET / "mlst" / f"{locus}.tfa.gz")
        print(f"  mlst {locus:6s} {size / 1024:6.0f} KB")
    pack(scheme / "ecoli_achtman_4.txt", TARGET / "mlst" / "profiles.tsv.gz")

    clermont = sparse_clone(CLERMONT_REPO, "data", work / "clermont")
    shutil.copy(clermont / "primers.fasta", TARGET / "clermont_primers.fasta")
    print("  clermont primers")

    for name, slug in (("card", "card"), ("virulence", "ecoli_vf")):
        raw = fetch(f"{ABRICATE_RAW}/{slug}/sequences", work / f"{slug}.fa")
        size = pack(raw, TARGET / f"{name}.fa.gz")
        print(f"  {name:10s} {size / 1024:6.0f} KB")

    manifest = json.loads((TARGET / "manifest.json").read_text())
    manifest["packed_on"] = datetime.date.today().isoformat()
    manifest["databases"]["mlst"]["scheme_last_updated"] = info.get("last_updated", "")
    (TARGET / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    total = sum(p.stat().st_size for p in TARGET.rglob("*") if p.is_file())
    print(f"packed {total / 1e6:.2f} MB into {TARGET}")
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
