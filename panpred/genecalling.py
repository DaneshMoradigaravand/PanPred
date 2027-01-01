"""Calling accessory gene presence/absence straight from an assembly FASTA.

PanPred's models are trained on Roary's pan-genome gene clusters, so a raw
assembly has to be turned into the same 0/1 vector before it can be predicted
on. The canonical route is Prokka + Roary, which needs a whole pipeline and a
cohort of genomes. For a single assembly this module takes the cheaper route
used by tools like mash/ariba: given a *reference panel* -- one representative
nucleotide sequence per gene cluster, which is exactly Roary's
``pan_genome_reference.fa`` -- a cluster is called present when enough of its
k-mers occur in the assembly.

The matching is exact k-mer containment, done with numpy, so it needs no BLAST
and no compiled dependency. k=31 with a 0.8 containment threshold tolerates a
few percent nucleotide divergence while still separating present from absent
genes; both are configurable.
"""

from __future__ import annotations

import gzip
import io
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from panpred.errors import InputError

DEFAULT_K = 31
DEFAULT_THRESHOLD = 0.8

#: Nucleotide identity at which a gene cluster is called present.
#:
#: Containment on its own is the wrong yardstick here, for the same reason it is
#: in :mod:`panpred.straintyping`: a single substitution destroys k consecutive
#: k-mers, so 0.8 containment at k=31 quietly demands about 99.3% identity --
#: far stricter than the 95% identity Roary itself clusters at, so members of a
#: cluster are missed rather than called. Measured against complete genomes it
#: inverts the biology: K-12 called 1,203 clusters and the larger, more
#: accessory-rich O157:H7 Sakai only 722. Thresholding on identity estimated as
#: ``containment ** (1/k)`` puts that right -- 2,886 against 3,500 -- and named
#: cluster recall flattens off just above 0.95, so the value sits past the knee
#: rather than reaching into noise.
DEFAULT_IDENTITY = 0.95

_FASTA_SUFFIXES = {".fa", ".fas", ".fasta", ".fna", ".ffn", ".seq", ".txt"}

# A..T -> 0..3, everything else -> 4 (invalid, breaks the k-mer window).
_CODES = np.full(256, 4, dtype=np.uint8)
for _base, _code in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
    _CODES[ord(_base)] = _code
    _CODES[ord(_base.lower())] = _code
_COMPLEMENT = bytes.maketrans(b"ACGTacgtRYKMrykmBVDHbvdh", b"TGCAtgcaYRMFyrmfVBHDvbhd")


@dataclass(frozen=True)
class SequenceRecord:
    """One FASTA record."""

    name: str
    description: str
    sequence: str

    @property
    def length(self) -> int:
        return len(self.sequence)


def _open_text(path: str | os.PathLike[str]) -> io.TextIOBase:
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return p.open("r", encoding="utf-8", errors="replace")


def parse_fasta(path: str | os.PathLike[str]) -> list[SequenceRecord]:
    """Read a (optionally gzipped) FASTA file."""
    p = Path(path)
    if not p.is_file():
        raise InputError(f"Sequence file not found: {p}")
    records = list(iter_fasta(path))
    if not records:
        raise InputError(
            f"{p.name} contains no FASTA records. PanPred expects a nucleotide "
            "assembly in FASTA format (optionally gzipped)."
        )
    return records


def iter_fasta(path: str | os.PathLike[str]) -> Iterator[SequenceRecord]:
    """Stream FASTA records so a large panel never has to be held twice."""
    header: str | None = None
    chunks: list[str] = []
    with _open_text(path) as handle:
        for line in handle:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield _make_record(header, chunks)
                header = line[1:].strip()
                chunks = []
            else:
                if header is None:
                    raise InputError(
                        f"{Path(path).name} does not start with a '>' header line; "
                        "it does not look like FASTA."
                    )
                chunks.append(line.strip())
    if header is not None:
        yield _make_record(header, chunks)


def _make_record(header: str, chunks: list[str]) -> SequenceRecord:
    name, _, description = header.partition(" ")
    return SequenceRecord(name=name or header, description=description.strip(), sequence="".join(chunks))


#: The panel shipped with PanPred, beside the models it serves.
DEFAULT_PANEL_NAME = "pan_genome_reference.fa.gz"


def default_panel_path() -> Path | None:
    """The reference panel shipped with PanPred, if it travelled with it.

    Built from the ``pan_genome_sequences`` archive published with the study,
    restricted to the clusters the shipped models actually use. Its presence is
    what lets ``panpred predict --fasta`` work on a bare assembly with nothing
    else supplied; ``--panel`` still overrides it, which is what you want when
    predicting with a model you trained on your own Roary run.
    """
    path = Path(__file__).resolve().parent / "pretrained" / DEFAULT_PANEL_NAME
    return path if path.is_file() else None


def looks_like_fasta(filename: str) -> bool:
    """True when a filename looks like a nucleotide FASTA PanPred can read."""
    name = filename.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return any(name.endswith(suffix) for suffix in _FASTA_SUFFIXES)


def _encode(sequence: str) -> np.ndarray:
    raw = np.frombuffer(sequence.encode("ascii", errors="replace"), dtype=np.uint8)
    return _CODES[raw]


def _kmers(codes: np.ndarray, k: int) -> np.ndarray:
    """2-bit pack every valid k-mer window of an encoded sequence."""
    n = codes.size
    if n < k:
        return np.empty(0, dtype=np.uint64)
    windows = n - k + 1
    values = np.zeros(windows, dtype=np.uint64)
    for offset in range(k):
        values = (values << np.uint64(2)) | codes[offset : offset + windows].astype(np.uint64)
    # Drop any window that contained a non-ACGT base.
    invalid = (codes == 4).astype(np.int32)
    if invalid.any():
        prefix = np.concatenate(([0], np.cumsum(invalid)))
        bad = (prefix[k:] - prefix[:-k]) > 0
        values = values[~bad[:windows]]
    return values


def _revcomp(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


def genome_kmers(records: Iterable[SequenceRecord], k: int = DEFAULT_K) -> np.ndarray:
    """Sorted, unique k-mers of an assembly, on both strands."""
    pieces: list[np.ndarray] = []
    for record in records:
        if record.length < k:
            continue
        pieces.append(_kmers(_encode(record.sequence), k))
        pieces.append(_kmers(_encode(_revcomp(record.sequence)), k))
    if not pieces:
        raise InputError(
            f"The assembly has no sequence at least {k} bases long; nothing to match."
        )
    return np.unique(np.concatenate(pieces))


@dataclass
class ReferencePanel:
    """Representative sequences for the gene clusters a model predicts from."""

    names: tuple[str, ...]
    kmers: list[np.ndarray]
    k: int = DEFAULT_K
    source: str = ""

    def __len__(self) -> int:
        return len(self.names)

    @classmethod
    def from_fasta(
        cls,
        path: str | os.PathLike[str],
        *,
        k: int = DEFAULT_K,
        keep: Iterable[str] | None = None,
    ) -> ReferencePanel:
        """Build a panel from a FASTA of cluster representatives.

        Roary's ``pan_genome_reference.fa`` writes headers as
        ``>SAMPLE_00123 cluster_name``, so both the identifier and the trailing
        description are considered when matching against ``keep`` -- the set of
        gene columns a model actually uses. Restricting the panel that way cuts
        both build time and memory by the ratio of core to accessory genes.
        """
        wanted = {str(name) for name in keep} if keep is not None else None
        names: list[str] = []
        kmers: list[np.ndarray] = []
        seen: set[str] = set()
        for record in iter_fasta(path):
            name = _panel_name(record, wanted)
            if name is None or name in seen:
                continue
            values = _kmers(_encode(record.sequence), k)
            if values.size == 0:
                continue
            seen.add(name)
            names.append(name)
            kmers.append(np.unique(values))
        if not names:
            hint = (
                " None of its sequence names matched the gene columns this model "
                "was trained on."
                if wanted
                else ""
            )
            raise InputError(f"The reference panel {Path(path).name} yielded no usable sequences.{hint}")
        return cls(names=tuple(names), kmers=kmers, k=k, source=str(path))

    def call(
        self,
        records: Iterable[SequenceRecord],
        *,
        threshold: float | None = None,
        identity: float = DEFAULT_IDENTITY,
    ) -> tuple[pd.Series, pd.Series]:
        """Call presence/absence for one assembly.

        A cluster is called present when the assembly matches its representative
        at ``identity`` or better. Pass ``threshold`` instead to cut on raw k-mer
        containment, which is what earlier versions did.

        Returns the 0/1 calls and the raw containment fraction per cluster, so
        the GUI can show how marginal a call was.
        """
        if threshold is None:
            if not 0.0 < identity <= 1.0:
                raise InputError("Identity must be greater than 0 and at most 1.")
            threshold = identity**self.k
        if not 0.0 < threshold <= 1.0:
            raise InputError("Containment threshold must be greater than 0 and at most 1.")
        reference = genome_kmers(records, self.k)
        fractions = np.empty(len(self.names), dtype=np.float64)
        for i, values in enumerate(self.kmers):
            positions = np.searchsorted(reference, values)
            positions[positions >= reference.size] = 0
            hits = reference[positions] == values
            fractions[i] = float(hits.mean()) if values.size else 0.0
        index = pd.Index(self.names, name="gene")
        calls = pd.Series((fractions >= threshold).astype(np.int8), index=index)
        return calls, pd.Series(fractions, index=index)


def _panel_name(record: SequenceRecord, wanted: set[str] | None) -> str | None:
    candidates = [record.name]
    if record.description:
        candidates.append(record.description.split()[0])
        candidates.append(record.description)
    if wanted is None:
        return candidates[-1] if len(candidates) > 1 else candidates[0]
    for candidate in candidates:
        if candidate in wanted:
            return candidate
    return None


def call_presence_absence(
    fasta_paths: Iterable[str | os.PathLike[str]],
    panel: ReferencePanel,
    *,
    threshold: float | None = None,
    identity: float = DEFAULT_IDENTITY,
    sample_names: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Call presence/absence for several assemblies at once."""
    paths = [Path(p) for p in fasta_paths]
    names = list(sample_names) if sample_names is not None else [p.name for p in paths]
    if len(names) != len(paths):
        raise InputError("sample_names must have one entry per FASTA file.")
    calls: dict[str, pd.Series] = {}
    fractions: dict[str, pd.Series] = {}
    for name, path in zip(names, paths):
        records = parse_fasta(path)
        call, fraction = panel.call(records, threshold=threshold, identity=identity)
        calls[name] = call
        fractions[name] = fraction
    return (
        pd.DataFrame(calls).transpose().astype(np.int8),
        pd.DataFrame(fractions).transpose(),
    )


def assembly_summary(records: list[SequenceRecord]) -> dict:
    """Basic assembly statistics, shown in the GUI so users can sanity-check."""
    lengths = sorted((r.length for r in records), reverse=True)
    total = sum(lengths)
    gc = 0
    for record in records:
        seq = record.sequence.upper()
        gc += seq.count("G") + seq.count("C")
    n50 = 0
    running = 0
    for length in lengths:
        running += length
        if running >= total / 2:
            n50 = length
            break
    return {
        "contigs": len(records),
        "total_length": total,
        "longest_contig": lengths[0] if lengths else 0,
        "n50": n50,
        "gc_content": round(gc / total, 4) if total else 0.0,
    }
