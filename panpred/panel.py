"""Building a reference panel from Roary's per-cluster sequences.

Predicting from an assembly needs a FASTA of representative sequences, one per
gene cluster, whose names match the clusters a model was trained on. Roary
writes exactly that as ``pan_genome_reference.fa``, but the published data for
a study often carries the ``pan_genome_sequences`` directory instead: one
aligned FASTA per cluster, named after the cluster. This turns the second into
the first.

It is deliberately dependency-free and streams a file at a time, because the
directory holds one file per cluster -- seventeen thousand of them for the
collection in the paper.
"""

from __future__ import annotations

import gzip
import os
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from panpred.errors import InputError
from panpred.genecalling import iter_fasta

#: Roary writes one of these per cluster.
ALIGNMENT_SUFFIXES = (".fa.aln", ".aln", ".fa", ".fasta", ".fas")
#: Published archives are often gzipped a file at a time, inside the zip.
COMPRESSED_SUFFIX = ".gz"
#: Characters Roary replaces in a cluster name when it becomes a file name.
_FILENAME_SAFE = re.compile(r"[^A-Za-z0-9_.\-]")


def _strip_compression(name: str) -> tuple[str, bool]:
    """Drop a trailing ``.gz``, and say whether there was one."""
    if name.lower().endswith(COMPRESSED_SUFFIX):
        return name[: -len(COMPRESSED_SUFFIX)], True
    return name, False


def is_cluster_file(filename: str) -> bool:
    """True for a per-cluster FASTA, gzipped or not."""
    bare, _ = _strip_compression(Path(filename).name)
    return bare.lower().endswith(ALIGNMENT_SUFFIXES)


@dataclass
class PanelBuild:
    """What :func:`build` produced, and what it left out."""

    path: Path
    clusters: int = 0
    skipped_empty: int = 0
    sources: int = 0
    names: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "path": str(self.path),
            "clusters": self.clusters,
            "sources": self.sources,
            "skipped_empty": self.skipped_empty,
        }


def cluster_name(filename: str) -> str:
    """The cluster a per-cluster file belongs to, from its name.

    The data published with a study is usually gzipped a file at a time inside
    the archive, so ``group_4229.fa.gz`` has to give up ``group_4229`` and not
    ``group_4229.fa`` -- a cluster name that matches nothing a model was trained
    on, which is how this goes wrong quietly rather than loudly.
    """
    name, _ = _strip_compression(Path(filename).name)
    for suffix in sorted(ALIGNMENT_SUFFIXES, key=len, reverse=True):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def _ungap(sequence: str) -> str:
    """Drop alignment gaps; a representative is a sequence, not a column set."""
    return sequence.replace("-", "").replace(".", "").upper()


def _iter_members(source: Path) -> Iterator[tuple[str, Path | zipfile.ZipFile, str]]:
    """Yield (cluster, container, member) for every per-cluster file in source.

    A zip is opened once and the handle handed out with each member: these
    archives hold a file per cluster -- fifty thousand of them for the published
    collection -- and reopening one per member re-reads its central directory
    every time, which turns a minute into an hour.
    """
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and is_cluster_file(path.name):
                yield cluster_name(path.name), path, ""
        return
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            for info in sorted(archive.infolist(), key=lambda i: i.filename):
                if info.is_dir() or not is_cluster_file(info.filename):
                    continue
                yield cluster_name(info.filename), archive, info.filename
        return
    raise InputError(
        f"{source} is neither a directory of per-cluster FASTA files nor a .zip of one. "
        "Point --from-roary at Roary's pan_genome_sequences directory, or at the zip "
        "published with the data."
    )


def _first_record(text: str) -> tuple[str, str]:
    """The first FASTA record in ``text``, as (identifier, sequence)."""
    name = ""
    chunks: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name:
                break  # the second record; the first is the representative
            name = line[1:].split()[0] if len(line) > 1 else ""
            continue
        if name:
            chunks.append(line)
    return name, "".join(chunks)


def _first_sequence(container: Path | zipfile.ZipFile, member: str) -> tuple[str, str]:
    """The first record of a per-cluster file, as (identifier, sequence)."""
    if member:
        archive = container if isinstance(container, zipfile.ZipFile) else zipfile.ZipFile(container)
        raw = archive.read(member)
        if _strip_compression(member)[1]:
            raw = gzip.decompress(raw)
        return _first_record(raw.decode("utf-8", "replace"))
    for record in iter_fasta(container):
        return record.name, record.sequence
    return "", ""


def build(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    keep: set[str] | None = None,
) -> PanelBuild:
    """Write a ``pan_genome_reference.fa`` from Roary's per-cluster sequences.

    One representative per cluster -- the first sequence in its file, with
    alignment gaps removed. ``keep`` restricts the panel to the clusters a
    model actually uses, which is worth doing: a model's feature space is the
    accessory genome, and the directory holds the core genome too.
    """
    source_path = Path(source)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)

    result = PanelBuild(path=target)
    written: set[str] = set()
    with target.open("w", encoding="utf-8") as out:
        for cluster, container, member in _iter_members(source_path):
            result.sources += 1
            if keep is not None and cluster not in keep:
                continue
            if cluster in written:
                continue
            _, sequence = _first_sequence(container, member)
            sequence = _ungap(sequence)
            if not sequence:
                result.skipped_empty += 1
                continue
            out.write(f">{cluster} {cluster}\n")
            for start in range(0, len(sequence), 60):
                out.write(sequence[start : start + 60] + "\n")
            written.add(cluster)
            result.clusters += 1

    if not result.clusters:
        target.unlink(missing_ok=True)
        raise InputError(
            f"No cluster sequences were found in {source_path}. Expected one FASTA per "
            f"cluster, named after it (files ending {', '.join(ALIGNMENT_SUFFIXES)})."
        )
    result.names = sorted(written)
    return result
