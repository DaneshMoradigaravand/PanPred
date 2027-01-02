"""Strain typing straight from an assembly: species, MLST, phylogroup, gene profiles.

A resistance prediction is only meaningful once you know what the genome *is*.
PanPred's models are trained on *Escherichia coli* and nothing in a gradient
boosted tree notices when it is handed a *Salmonella*: it returns a confident
probability either way. This module answers the four questions that put a
prediction in context, and it answers them from the assembly alone.

``species``
    Is this *E. coli* at all? Decided from the Clermont method's own internal
    control (the *trpA*/*trpBA* amplicons, present across *Escherichia* and
    absent outside it), the species-specific *chuA*-albertii and *citP*-fergusonii
    markers that separate the two close relatives, and whether the seven MLST
    housekeeping loci can be typed at all.

``mlst``
    The sequence type, under the PubMLST Achtman seven-locus scheme
    (*adk*, *fumC*, *gyrB*, *icd*, *mdh*, *purA*, *recA*). Alleles are called by
    exact match, which is what the scheme is defined on; a locus that matches no
    known allele is reported as novel rather than guessed at.

``phylogroup``
    The Clermont phylo-group (A, B1, B2, C, D, E, F, G and the cryptic clades),
    by in-silico PCR with the published primer set. This is the lineage label
    most of the *E. coli* literature is organised around, so it is the one that
    makes a prediction comparable with a paper.

``genes``
    Acquired resistance genes from CARD, and virulence genes from the VFDB
    *E. coli* set, called by the same k-mer containment PanPred already uses for
    its pan-genome clusters. No BLAST, no compiled dependency.

Everything needed is shipped inside the package (about 1.7 MB compressed), so
none of this needs a download or a reference panel -- unlike the pan-genome
clusters the models predict from, these databases are public and small enough
to travel with the software.

Sources, with the versions packed in ``panpred/typingdb/manifest.json``:
PubMLST *E. coli* Achtman scheme via Torsten Seemann's ``mlst``; the Clermont
primer set via ``ClermonTyping``; CARD and the VFDB *E. coli* subset via
``abricate``.

References
----------
Clermont O, Christenson JK, Denamur E, Gordon DM. The Clermont *Escherichia
coli* phylo-typing method revisited. Environ Microbiol Rep 5(1):58-65, 2013.

Beghain J, Bridier-Nahmias A, Le Nagard H, Denamur E, Clermont O. ClermonTyping:
an easy-to-use and accurate in silico method for *Escherichia* genus strain
phylotyping. Microb Genom 4(7):e000192, 2018.

Wirth T, Falush D, Lan R, et al. Sex and virulence in *Escherichia coli*.
Mol Microbiol 60(5):1136-1151, 2006.

Alcock BP, Huynh W, Chalil R, et al. CARD 2023. Nucleic Acids Res
51(D1):D690-D699, 2023.

Chen L, Zheng D, Liu B, Yang J, Jin Q. VFDB 2016. Nucleic Acids Res
44(D1):D694-D697, 2016.
"""

from __future__ import annotations

import gzip
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from panpred.errors import InputError
from panpred.genecalling import (
    SequenceRecord,
    _encode,
    _kmers,
    _revcomp,
    assembly_summary,
    genome_kmers,
    iter_fasta,
)

# --- where the packed databases live --------------------------------------

MLST_LOCI: tuple[str, ...] = ("adk", "fumC", "gyrB", "icd", "mdh", "purA", "recA")
MLST_SCHEME = "ecoli_achtman_4"

#: Expected amplicon length in bases for each Clermont primer pair.
PRIMER_SIZES: dict[str, int] = {
    "trpA": 783,
    "trpBA": 489,
    "chuAalbertii": 136,
    "citPferg": 300,
    "chuA": 288,
    "yjaA": 211,
    "TspE4.C2": 152,
    "arpA": 400,
    "ArpAgpE": 301,
    "trpAgpC": 219,
    "aesI": 315,
    "aesII": 125,
    "chuIII": 183,
    "chuIV": 461,
    "chuV": 600,
    "ybgD": 177,
}

#: The four quadruplex markers, in the order the Clermont profile is written.
QUADRUPLEX: tuple[str, ...] = ("arpA", "chuA", "yjaA", "TspE4.C2")

#: Amplicons that only ever resolve an ambiguity, never the quadruplex itself.
SPECIFIC_MARKERS: tuple[str, ...] = (
    "chuAalbertii",
    "citPferg",
    "aesI",
    "aesII",
    "chuIII",
    "chuIV",
    "chuV",
    "ArpAgpE",
    "trpAgpC",
    # ybgD separates G from B2/F. ClermonTyping 1.4.0 added it to the decision
    # tree but left it out of this list, so its own code can never call group G.
    # PanPred carries it, which is the only deliberate difference from theirs.
    "ybgD",
)

#: The internal control: these amplify across Escherichia and not outside it.
CONTROL_MARKERS: tuple[str, ...] = ("trpA", "trpBA")

DEFAULT_MAX_MISMATCHES = 2
DEFAULT_SIZE_TOLERANCE = 0.10
SEED_LENGTH = 12

#: Nucleotide identity at which an acquired gene is called present.
#:
#: Exact k-mer containment is a poor yardstick for this on its own: a single
#: substitution destroys k consecutive k-mers, so at k=31 the 0.80 containment
#: PanPred uses for pan-genome clusters quietly demands about 99.3% identity.
#: Measured on complete genomes, that threshold finds *acrB*, *tolC* and *ampC*
#: in K-12 and loses all three in O157:H7 Sakai, where they sit at 98-99%
#: identity and are plainly present. Identity estimated from containment as
#: ``containment ** (1/k)`` -- the standard mash/sourmash relation -- behaves
#: the way a gene screen should: at 0.95 the two E. coli genomes agree on 51
#: CARD genes each, while a Salmonella gives 8 and a Staphylococcus 4.
GENE_IDENTITY = 0.95

#: Below this many shared k-mers a match is too short to mean anything.
MIN_SHARED_KMERS = 40


def typingdb_dir() -> Path:
    """The typing databases shipped inside the package."""
    return Path(__file__).resolve().parent / "typingdb"


def manifest() -> dict:
    """Where each packed database came from, and when."""
    path = typingdb_dir() / "manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# --- in-silico PCR ---------------------------------------------------------


@dataclass(frozen=True)
class Amplicon:
    """One primer pair that would amplify, and the product it would give."""

    marker: str
    contig: str
    start: int
    end: int
    expected: int
    mismatches: int

    @property
    def size(self) -> int:
        return self.end - self.start


def _probe_hits(haystack: str, probe: str, *, anchor_at_start: bool, max_mismatches: int) -> list[tuple[int, int]]:
    """Every position where ``probe`` binds ``haystack``, with its mismatch count.

    A primer only extends when its 3' end is paired, so the bases at that end
    are required to match exactly and are used as the search seed; the rest of
    the primer may carry up to ``max_mismatches`` differences in total. When the
    probe is a reverse primer already flipped onto the forward strand its 3' end
    is at the *start* of the probe, which is what ``anchor_at_start`` says.
    """
    span = len(probe)
    if span == 0 or len(haystack) < span:
        return []
    seed_len = min(SEED_LENGTH, span)
    seed = probe[:seed_len] if anchor_at_start else probe[span - seed_len :]
    offset = 0 if anchor_at_start else span - seed_len

    hits: list[tuple[int, int]] = []
    at = haystack.find(seed)
    while at != -1:
        start = at - offset
        if 0 <= start and start + span <= len(haystack):
            window = haystack[start : start + span]
            mismatches = sum(1 for a, b in zip(window, probe) if a != b)
            if mismatches <= max_mismatches:
                hits.append((start, mismatches))
        at = haystack.find(seed, at + 1)
    return hits


def _amplify_one_strand(
    contig_name: str,
    sequence: str,
    pairs: dict[str, tuple[str, str]],
    *,
    max_mismatches: int,
    tolerance: float,
) -> list[Amplicon]:
    """Products the primer set would give on this sequence as written."""
    found: list[Amplicon] = []
    for marker, (forward, reverse) in pairs.items():
        expected = PRIMER_SIZES.get(marker)
        if expected is None:
            continue
        low = expected * (1.0 - tolerance)
        high = expected * (1.0 + tolerance)
        # The forward primer binds as written; the reverse primer binds the
        # other strand, which on this one reads as its reverse complement.
        left = _probe_hits(sequence, forward, anchor_at_start=False, max_mismatches=max_mismatches)
        if not left:
            continue
        flipped = _revcomp(reverse)
        right = _probe_hits(sequence, flipped, anchor_at_start=True, max_mismatches=max_mismatches)
        if not right:
            continue
        for start, left_mm in left:
            for at, right_mm in right:
                end = at + len(flipped)
                size = end - start
                if low <= size <= high:
                    found.append(
                        Amplicon(
                            marker=marker,
                            contig=contig_name,
                            start=start,
                            end=end,
                            expected=expected,
                            mismatches=left_mm + right_mm,
                        )
                    )
    return found


def insilico_pcr(
    records: Iterable[SequenceRecord],
    pairs: dict[str, tuple[str, str]] | None = None,
    *,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    tolerance: float = DEFAULT_SIZE_TOLERANCE,
    min_contig: int = 0,
) -> list[Amplicon]:
    """Run the Clermont primer set against an assembly.

    Each contig is tried as written and reverse complemented, because an
    assembler emits contigs in either orientation and a PCR does not care.
    """
    primer_pairs = pairs if pairs is not None else clermont_primers()
    products: dict[str, Amplicon] = {}
    for record in records:
        if record.length < min_contig:
            continue
        sequence = record.sequence.upper()
        for strand in (sequence, _revcomp(sequence)):
            for product in _amplify_one_strand(
                record.name,
                strand,
                primer_pairs,
                max_mismatches=max_mismatches,
                tolerance=tolerance,
            ):
                best = products.get(product.marker)
                if best is None or product.mismatches < best.mismatches:
                    products[product.marker] = product
    return sorted(products.values(), key=lambda p: p.marker)


@lru_cache(maxsize=1)
def clermont_primers() -> dict[str, tuple[str, str]]:
    """The published Clermont primer set, as ``marker -> (forward, reverse)``."""
    path = typingdb_dir() / "clermont_primers.fasta"
    if not path.is_file():
        raise InputError(
            f"The Clermont primer set is missing from {path.parent}. "
            "The typing databases did not travel with this installation."
        )
    halves: dict[str, dict[str, str]] = {}
    for record in iter_fasta(path):
        marker, _, side = record.name.rpartition("_")
        if side not in {"F", "R"} or not marker:
            continue
        halves.setdefault(marker, {})[side] = record.sequence.upper()
    pairs = {
        marker: (sides["F"], sides["R"])
        for marker, sides in halves.items()
        if "F" in sides and "R" in sides
    }
    if not pairs:
        raise InputError(f"No usable primer pairs in {path.name}.")
    return pairs


# --- phylo-group -----------------------------------------------------------


@dataclass
class PhyloGroupResult:
    """The Clermont phylo-group and the evidence behind it."""

    group: str
    profile: str
    markers: tuple[str, ...]
    amplicons: tuple[Amplicon, ...] = ()

    @property
    def is_escherichia(self) -> bool:
        return self.group != "Non Escherichia"

    def to_dict(self) -> dict:
        return {
            "phylogroup": self.group,
            "quadruplex_profile": self.profile,
            "markers": list(self.markers),
            "amplicons": [
                {"marker": a.marker, "contig": a.contig, "size": a.size, "expected": a.expected}
                for a in self.amplicons
            ],
        }


def _clermont_tree(markers: set[str]) -> str:
    """The Clermont assignment, as published and as ClermonTyping 1.4.0 codes it.

    Kept in the original nested shape rather than flattened into a table, so it
    can be read against their source line for line.
    """
    if "chuAalbertii" in markers:
        return "albertii"
    if "citPferg" in markers:
        return "fergusonii"
    if "arpA" in markers:
        if "chuA" in markers:
            if "yjaA" in markers:
                if "TspE4.C2" in markers:
                    return "Unknown"
                if "aesI" in markers:
                    return "cladeI"
                return "E" if "ArpAgpE" in markers else "E or cladeI"
            return "E" if "ArpAgpE" in markers else "D"
        if "yjaA" in markers:
            if "TspE4.C2" in markers:
                return "Unknown"
            if "aesI" in markers:
                return "cladeI"
            return "C" if "trpAgpC" in markers else "A"
        return "B1" if "TspE4.C2" in markers else "A"
    if "chuA" in markers:
        if "yjaA" in markers:
            return "B2"
        if "ybgD" in markers:
            return "G"
        return "B2" if "TspE4.C2" in markers else "F"
    if "yjaA" in markers:
        if "TspE4.C2" in markers:
            return "B2"
        if "aesI" in markers:
            return "cladeI"
        if "aesII" in markers:
            return "cladeII"
        return "Unknown"
    if "TspE4.C2" in markers:
        return "B1"
    clades = [
        name
        for marker, name in (
            ("aesII", "cladeII"),
            ("chuIII", "cladeIII"),
            ("chuIV", "cladeIV"),
            ("chuV", "cladeV"),
        )
        if marker in markers
    ]
    if clades:
        return " ".join(clades)
    if not markers & set(CONTROL_MARKERS):
        return "Non Escherichia"
    return "Unknown"


def phylogroup(
    records: Iterable[SequenceRecord],
    *,
    max_mismatches: int = DEFAULT_MAX_MISMATCHES,
    min_contig: int = 0,
) -> PhyloGroupResult:
    """Assign the Clermont phylo-group by in-silico PCR."""
    products = insilico_pcr(records, max_mismatches=max_mismatches, min_contig=min_contig)
    markers = {p.marker for p in products}
    profile = "".join("+" if name in markers else "-" for name in QUADRUPLEX)
    return PhyloGroupResult(
        group=_clermont_tree(markers),
        profile=profile,
        markers=tuple(sorted(markers)),
        amplicons=tuple(products),
    )


def describe_phylogroup(group: str) -> str:
    """One line on what a phylo-group usually means, for the interface."""
    return {
        "A": "commensal; common in human gut flora and in the laboratory K-12 lineage",
        "B1": "commensal and environmental; also the Shiga-toxin producing lineages",
        "B2": "extra-intestinal pathogens; most urinary and bloodstream isolates",
        "C": "close relative of B1, often animal-associated",
        "D": "extra-intestinal pathogens, less common than B2",
        "E": "includes O157:H7 and its enterohaemorrhagic relatives",
        "F": "sister group to B2; also extra-intestinal",
        "G": "recently recognised, between B2 and F; poultry and human isolates",
        "albertii": "Escherichia albertii, not E. coli",
        "fergusonii": "Escherichia fergusonii, not E. coli",
        "Non Escherichia": "no Escherichia control amplicon; this is not an Escherichia genome",
    }.get(group, "a cryptic Escherichia clade, or a profile the method cannot resolve")


# --- MLST ------------------------------------------------------------------


@dataclass
class LocusCall:
    """What one housekeeping locus matched."""

    locus: str
    allele: int | None
    exact: bool
    containment: float
    note: str = ""

    @property
    def label(self) -> str:
        """The allele as a profile writes it; ``~`` marks a nearest, not a match."""
        if self.allele is None:
            return "-"
        return str(self.allele) if self.exact else f"~{self.allele}"


@dataclass
class MlstResult:
    """The sequence type, and how confidently it was reached."""

    scheme: str
    sequence_type: int | None
    clonal_complex: str
    loci: tuple[LocusCall, ...]
    note: str = ""

    @property
    def profile(self) -> str:
        return "-".join(call.label for call in self.loci)

    @property
    def typed_loci(self) -> int:
        return sum(1 for call in self.loci if call.allele is not None and call.exact)

    @property
    def label(self) -> str:
        if self.sequence_type is not None:
            return f"ST{self.sequence_type}"
        if self.typed_loci == 0:
            return "untypable"
        return "novel"

    def to_dict(self) -> dict:
        return {
            "scheme": self.scheme,
            "sequence_type": self.sequence_type,
            "label": self.label,
            "clonal_complex": self.clonal_complex,
            "profile": self.profile,
            "typed_loci": self.typed_loci,
            "loci": [
                {
                    "locus": c.locus,
                    "allele": c.allele,
                    "exact": c.exact,
                    "containment": round(c.containment, 4),
                    "note": c.note,
                }
                for c in self.loci
            ],
            "note": self.note,
        }


@lru_cache(maxsize=1)
def _mlst_alleles() -> dict[str, list[tuple[int, str]]]:
    """Every known allele of every locus, as ``locus -> [(number, sequence)]``."""
    base = typingdb_dir() / "mlst"
    alleles: dict[str, list[tuple[int, str]]] = {}
    for locus in MLST_LOCI:
        path = base / f"{locus}.tfa.gz"
        if not path.is_file():
            raise InputError(
                f"The MLST scheme is missing {path.name}. The typing databases did "
                "not travel with this installation."
            )
        entries: list[tuple[int, str]] = []
        for record in iter_fasta(path):
            _, _, number = record.name.rpartition("_")
            if not number.isdigit():
                continue
            entries.append((int(number), record.sequence.upper()))
        alleles[locus] = sorted(entries)
    return alleles


@lru_cache(maxsize=1)
def _mlst_profiles() -> dict[tuple[int, ...], tuple[int, str]]:
    """The scheme's profile table, as ``allele tuple -> (ST, clonal complex)``."""
    path = typingdb_dir() / "mlst" / "profiles.tsv.gz"
    if not path.is_file():
        raise InputError(f"The MLST profile table is missing from {path.parent}.")
    table: dict[tuple[int, ...], tuple[int, str]] = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        try:
            columns = [header.index(locus) for locus in MLST_LOCI]
        except ValueError as exc:  # pragma: no cover - a malformed packed file
            raise InputError(f"{path.name} does not carry the {MLST_SCHEME} loci.") from exc
        complex_at = header.index("clonal_complex") if "clonal_complex" in header else None
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) <= max(columns):
                continue
            try:
                key = tuple(int(fields[i]) for i in columns)
                st = int(fields[0])
            except ValueError:
                continue
            cc = fields[complex_at].strip() if complex_at is not None and len(fields) > complex_at else ""
            table[key] = (st, cc)
    return table


def _searchable(records: Iterable[SequenceRecord], k: int) -> tuple[str, np.ndarray]:
    """One string to substring-search, plus the assembly's k-mer set.

    Contigs are joined by a run of ``N`` at least as long as a k-mer so that no
    match can straddle two of them, and the reverse complement is appended so a
    single pass covers both strands.
    """
    pieces: list[str] = []
    for record in records:
        sequence = record.sequence.upper()
        if not sequence:
            continue
        pieces.append(sequence)
        pieces.append(_revcomp(sequence))
    if not pieces:
        raise InputError("The assembly has no sequence to type.")
    joined = ("N" * k).join(pieces)
    kmers = np.unique(np.concatenate([_kmers(_encode(piece), k) for piece in pieces if len(piece) >= k]))
    return joined, kmers


def _containment(values: np.ndarray, reference: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    positions = np.searchsorted(reference, values)
    positions[positions >= reference.size] = 0
    return float((reference[positions] == values).mean())


def _nearest_allele(
    entries: list[tuple[int, str]], kmers: np.ndarray, k: int
) -> tuple[int | None, float]:
    """The known allele this locus resembles most, and how much."""
    best_number: int | None = None
    best_fraction = 0.0
    for number, sequence in entries:
        if len(sequence) < k:
            continue
        fraction = _containment(np.unique(_kmers(_encode(sequence), k)), kmers)
        if fraction > best_fraction:
            best_number, best_fraction = number, fraction
    # Below this the locus is absent rather than novel: unrelated sequence still
    # shares the odd k-mer by chance.
    return (best_number, best_fraction) if best_fraction >= 0.05 else (None, 0.0)


def mlst(records: Sequence[SequenceRecord] | Iterable[SequenceRecord], *, k: int = 31) -> MlstResult:
    """Call the seven-locus sequence type.

    Alleles are matched exactly, which is how the scheme is defined: a locus
    either is a known allele or it is novel, and calling the nearest one instead
    would invent a sequence type that nobody else would reproduce. k-mer
    containment is used only to narrow thousands of alleles down to the handful
    worth comparing in full, and the nearest allele is reported alongside a
    novel locus so the result still says something.
    """
    records = list(records)
    haystack, kmers = _searchable(records, k)
    alleles = _mlst_alleles()

    calls: list[LocusCall] = []
    for locus in MLST_LOCI:
        best_allele: int | None = None
        best_fraction = 0.0
        exact: int | None = None
        multiple = 0
        for number, sequence in alleles[locus]:
            if len(sequence) < k:
                continue
            values = np.unique(_kmers(_encode(sequence), k))
            # Cheap rejection first: a handful of spread-out k-mers decides
            # almost every allele, and there are thousands of them per locus.
            probe = values[:: max(1, values.size // 5)]
            if _containment(probe, kmers) < 1.0:
                continue
            fraction = _containment(values, kmers)
            if fraction > best_fraction:
                best_fraction, best_allele = fraction, number
            if fraction >= 1.0 and sequence in haystack:
                multiple += 1
                if exact is None:
                    exact = number
        if exact is None and best_allele is None:
            # A genuinely novel allele fails the probe, because a substitution
            # every thirty bases leaves no k-mer of it intact. Saying "locus not
            # found" then would be wrong twice over: the locus is there, and
            # which allele it is nearest to is the useful part. So when the
            # quick pass finds nothing, compare every allele properly. This only
            # ever runs for a locus that is novel or missing.
            best_allele, best_fraction = _nearest_allele(alleles[locus], kmers, k)
        if exact is not None:
            note = "more than one allele matched exactly" if multiple > 1 else ""
            calls.append(LocusCall(locus, exact, True, 1.0, note))
        elif best_allele is not None:
            calls.append(
                LocusCall(locus, best_allele, False, best_fraction, "no exact match; nearest allele shown")
            )
        else:
            calls.append(LocusCall(locus, None, False, 0.0, "locus not found"))

    key = tuple(call.allele for call in calls)
    sequence_type: int | None = None
    clonal_complex = ""
    note = ""
    if all(call.exact and call.allele is not None for call in calls):
        found = _mlst_profiles().get(tuple(int(a) for a in key if a is not None))
        if found is not None:
            sequence_type, clonal_complex = found
        else:
            note = "every locus is a known allele, but the combination is not a registered sequence type"
    else:
        missing = [c.locus for c in calls if not c.exact]
        note = "novel or missing at " + ", ".join(missing)
    return MlstResult(
        scheme=MLST_SCHEME,
        sequence_type=sequence_type,
        clonal_complex=clonal_complex,
        loci=tuple(calls),
        note=note,
    )


# --- acquired gene profiles ------------------------------------------------


@dataclass(frozen=True)
class GeneEntry:
    """One reference sequence in a screening database."""

    gene: str
    accession: str
    category: str
    description: str


@dataclass(frozen=True)
class GeneHit:
    """A database gene found in the assembly."""

    gene: str
    accession: str
    category: str
    description: str
    identity: float
    containment: float
    database: str

    def to_dict(self) -> dict:
        return {
            "gene": self.gene,
            "accession": self.accession,
            "category": self.category,
            "description": self.description,
            "identity": round(self.identity, 4),
            "containment": round(self.containment, 4),
            "database": self.database,
        }


#: A database name that is a locus tag rather than a gene name.
_LOCUS_TAG = re.compile(r"(?:[A-Za-z]{1,12}[0-9]{3,}|[A-Za-z0-9]+_[0-9]+)\Z")


def _is_locus_tag(name: str) -> bool:
    """True for ``ECs0229`` or ``ECH74115_5061``, false for ``stx2A`` or ``eae``.

    Only used for ordering: a truncated list should lead with the genes someone
    would recognise, not with whichever anonymous locus happened to match
    perfectly.
    """
    return bool(_LOCUS_TAG.match(name))


def _parse_abricate_header(header: str) -> GeneEntry:
    """Read one ``db~~~gene~~~accession~~~category description`` header."""
    fields = header.split("~~~")
    if len(fields) < 4:
        return GeneEntry(gene=header.split()[0], accession="", category="", description="")
    _, gene, accession, tail = fields[0], fields[1], fields[2], "~~~".join(fields[3:])
    tail = tail.strip()
    category, _, description = tail.partition(" ")
    # The VFDB entries carry no category, only a description.
    if category and not any(ch.isalpha() for ch in category):
        category, description = "", tail
    return GeneEntry(
        gene=gene.strip(),
        accession=accession.strip(),
        category=category.strip(),
        description=description.strip() or tail,
    )


@dataclass
class GeneDatabase:
    """A screening database held as k-mer sets, one per reference sequence."""

    name: str
    entries: tuple[GeneEntry, ...]
    kmers: tuple[np.ndarray, ...]
    k: int = 31

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(cls, name: str, path: Path, *, k: int = 31) -> GeneDatabase:
        entries: list[GeneEntry] = []
        kmers: list[np.ndarray] = []
        for record in iter_fasta(path):
            header = record.name if not record.description else f"{record.name} {record.description}"
            values = _kmers(_encode(record.sequence.upper()), k)
            if values.size == 0:
                continue
            entries.append(_parse_abricate_header(header))
            kmers.append(np.unique(values))
        if not entries:
            raise InputError(f"{path.name} yielded no usable sequences.")
        return cls(name=name, entries=tuple(entries), kmers=tuple(kmers), k=k)

    def screen(
        self,
        records: Iterable[SequenceRecord],
        *,
        identity: float = GENE_IDENTITY,
    ) -> list[GeneHit]:
        """Every gene present in the assembly at or above ``identity``.

        A database holds many alleles of the same gene, so only the best-matching
        allele of each is reported -- otherwise a single *bla*CTX-M would be
        announced a dozen times.
        """
        if not 0.0 < identity <= 1.0:
            raise InputError("Identity must be greater than 0 and at most 1.")
        reference = genome_kmers(records, self.k)
        floor = identity**self.k
        best: dict[str, GeneHit] = {}
        for entry, values in zip(self.entries, self.kmers):
            fraction = _containment(values, reference)
            if fraction < floor or fraction * values.size < MIN_SHARED_KMERS:
                continue
            estimated = fraction ** (1.0 / self.k)
            current = best.get(entry.gene)
            if current is None or estimated > current.identity:
                best[entry.gene] = GeneHit(
                    gene=entry.gene,
                    accession=entry.accession,
                    category=entry.category,
                    description=entry.description,
                    identity=estimated,
                    containment=fraction,
                    database=self.name,
                )
        return sorted(best.values(), key=lambda h: (-h.identity, _is_locus_tag(h.gene), h.gene))


@lru_cache(maxsize=4)
def _gene_database(name: str) -> GeneDatabase:
    filename = {"card": "card.fa.gz", "virulence": "virulence.fa.gz"}.get(name)
    if filename is None:
        raise InputError(f"Unknown screening database {name!r}.")
    path = typingdb_dir() / filename
    if not path.is_file():
        raise InputError(
            f"The {name} database is missing from {path.parent}. The typing "
            "databases did not travel with this installation."
        )
    return GeneDatabase.load(name, path)


def resistance_genes(
    records: Iterable[SequenceRecord], *, identity: float = GENE_IDENTITY
) -> list[GeneHit]:
    """Acquired resistance genes, screened against CARD.

    These are the genes an assembly carries, which is a different question from
    the one PanPred's models answer. A model predicts the phenotype from the
    whole accessory genome and can call an isolate resistant with no recognised
    gene present at all; this list says which recognised genes are there. Read
    together they explain each other, and when they disagree that disagreement
    is the interesting part.
    """
    return _gene_database("card").screen(records, identity=identity)


def virulence_genes(
    records: Iterable[SequenceRecord], *, identity: float = GENE_IDENTITY
) -> list[GeneHit]:
    """Virulence genes, screened against the VFDB *E. coli* set."""
    return _gene_database("virulence").screen(records, identity=identity)


# --- species ---------------------------------------------------------------

#: Ranges an *E. coli* assembly sits in. Shared with :mod:`panpred.qc`.
ECOLI_GC = (0.483, 0.525)
ECOLI_SIZE = (4_200_000, 5_900_000)


@dataclass
class SpeciesResult:
    """What the assembly looks like, and how sure that is."""

    species: str
    confident: bool
    evidence: list[str] = field(default_factory=list)
    against: list[str] = field(default_factory=list)

    @property
    def is_ecoli(self) -> bool:
        return self.species == "Escherichia coli"

    def to_dict(self) -> dict:
        return {
            "species": self.species,
            "is_ecoli": self.is_ecoli,
            "confident": self.confident,
            "evidence": list(self.evidence),
            "against": list(self.against),
        }


def identify_species(
    records: Sequence[SequenceRecord],
    *,
    markers: set[str] | None = None,
    mlst_result: MlstResult | None = None,
) -> SpeciesResult:
    """Decide whether this assembly is *E. coli*, and say why.

    Three independent lines of evidence, because no single one is decisive.
    The *trpA*/*trpBA* amplicons are the Clermont method's own internal control
    and mark the *Escherichia* genus. The *chuA*-albertii and *citP*-fergusonii
    amplicons pick out the two close relatives that would otherwise pass as
    *E. coli*. And the seven MLST housekeeping loci are defined on *E. coli*, so
    typing them at all is strong positive evidence -- *Shigella* types here too,
    which is correct rather than a flaw, since it sits inside *E. coli*
    phylogenetically.

    Size and GC are used only to support a verdict, never to reach one: a
    *Salmonella* assembly is 4.8 Mb at 52% GC and would sail through both.
    """
    if markers is None:
        markers = {p.marker for p in insilico_pcr(records)}
    if mlst_result is None:
        mlst_result = mlst(records)

    statistics = assembly_summary(list(records))
    gc = float(statistics.get("gc_content", 0.0))
    size = int(statistics.get("total_length", 0))
    typed = mlst_result.typed_loci

    evidence: list[str] = []
    against: list[str] = []

    if "chuAalbertii" in markers:
        return SpeciesResult(
            species="Escherichia albertii",
            confident=True,
            evidence=["the E. albertii-specific chuA amplicon is present"],
            against=["PanPred's models are trained on E. coli and do not apply"],
        )
    if "citPferg" in markers:
        return SpeciesResult(
            species="Escherichia fergusonii",
            confident=True,
            evidence=["the E. fergusonii-specific citP amplicon is present"],
            against=["PanPred's models are trained on E. coli and do not apply"],
        )

    control = sorted(markers & set(CONTROL_MARKERS))
    if control:
        evidence.append(f"the Escherichia control amplicon is present ({', '.join(control)})")
    else:
        against.append("neither trpA nor trpBA amplifies, which they do across Escherichia")

    if typed == len(MLST_LOCI):
        evidence.append("all seven E. coli MLST loci match known alleles exactly")
    elif typed >= 5:
        evidence.append(f"{typed} of seven E. coli MLST loci match known alleles exactly")
    elif typed > 0:
        against.append(f"only {typed} of seven E. coli MLST loci could be typed")
    else:
        against.append("none of the seven E. coli MLST loci could be typed")

    if ECOLI_GC[0] <= gc <= ECOLI_GC[1]:
        evidence.append(f"GC content {gc:.1%} is in the E. coli range")
    else:
        against.append(f"GC content {gc:.1%} is outside the E. coli range")
    if ECOLI_SIZE[0] <= size <= ECOLI_SIZE[1]:
        evidence.append(f"genome size {size / 1e6:.2f} Mb is in the E. coli range")
    else:
        against.append(f"genome size {size / 1e6:.2f} Mb is outside the E. coli range")

    strong = bool(control) and typed >= 5
    if strong:
        return SpeciesResult("Escherichia coli", True, evidence, against)
    if bool(control) or typed >= 3:
        return SpeciesResult(
            "Escherichia, species uncertain",
            False,
            evidence,
            against + ["some E. coli evidence is present, but not enough to be sure"],
        )
    return SpeciesResult("not Escherichia coli", True, evidence, against)


# --- everything at once ----------------------------------------------------


@dataclass
class TypingResult:
    """Species, sequence type, phylo-group and gene profiles for one assembly."""

    sample: str
    species: SpeciesResult
    mlst: MlstResult
    phylogroup: PhyloGroupResult
    resistance: list[GeneHit] = field(default_factory=list)
    virulence: list[GeneHit] = field(default_factory=list)
    statistics: dict = field(default_factory=dict)

    def headline(self) -> str:
        """One line, for a log or a terminal."""
        return (
            f"{self.sample}: {self.species.species}, {self.mlst.label}, "
            f"phylo-group {self.phylogroup.group}, "
            f"{len(self.resistance)} CARD and {len(self.virulence)} virulence genes"
        )

    def to_dict(self) -> dict:
        return {
            "sample": self.sample,
            "species": self.species.to_dict(),
            "mlst": self.mlst.to_dict(),
            "phylogroup": self.phylogroup.to_dict(),
            "phylogroup_means": describe_phylogroup(self.phylogroup.group),
            "resistance_genes": [h.to_dict() for h in self.resistance],
            "virulence_genes": [h.to_dict() for h in self.virulence],
            "statistics": self.statistics,
        }


def type_assembly(
    records: Sequence[SequenceRecord] | Iterable[SequenceRecord],
    *,
    sample: str = "sample",
    identity: float = GENE_IDENTITY,
    genes: bool = True,
) -> TypingResult:
    """Run every typing step over one assembly, reading it only once.

    ``genes=False`` skips the CARD and virulence screens, which are the slow
    part; species, sequence type and phylo-group come back in a few seconds.
    """
    records = list(records)
    products = insilico_pcr(records)
    markers = {p.marker for p in products}
    profile = "".join("+" if name in markers else "-" for name in QUADRUPLEX)
    group = PhyloGroupResult(
        group=_clermont_tree(markers),
        profile=profile,
        markers=tuple(sorted(markers)),
        amplicons=tuple(products),
    )
    sequence_type = mlst(records)
    species = identify_species(records, markers=markers, mlst_result=sequence_type)
    return TypingResult(
        sample=sample,
        species=species,
        mlst=sequence_type,
        phylogroup=group,
        resistance=resistance_genes(records, identity=identity) if genes else [],
        virulence=virulence_genes(records, identity=identity) if genes else [],
        statistics=assembly_summary(records),
    )
