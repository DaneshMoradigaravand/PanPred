"""Quality control on what the user hands PanPred.

PanPred predicts resistance in *Escherichia coli*, and every model it ships is
trained on *E. coli* genomes. A prediction made from a contaminated, truncated
or simply wrong-species assembly is not a wrong answer so much as a meaningless
one, and nothing in the model will say so: a gradient boosted tree still returns
a confident probability when the genome it was given is not the species it
knows. These checks exist so that the software, not the user, notices first.

Thresholds are for *Escherichia coli* short-read assemblies and come from the
values the species' own assemblies cluster around: a genome of roughly 5.0 Mb,
GC content of 50.5%, and a few hundred contigs at most from a modern Illumina
assembly. Each check reports ``pass``, ``warn`` or ``fail``:

``warn``
    Unusual, prediction proceeds, the warning travels with the result.
``fail``
    Prediction is refused unless ``--force`` is given, because the result would
    be misleading rather than merely uncertain.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from panpred.genecalling import SequenceRecord, assembly_summary

# --- E. coli expectations -------------------------------------------------
EXPECTED_GENOME_SIZE = 5_000_000
GENOME_SIZE_WARN = (4_200_000, 5_900_000)
GENOME_SIZE_FAIL = (3_700_000, 7_000_000)
GC_WARN = (0.483, 0.525)
GC_FAIL = (0.460, 0.545)
CONTIGS_WARN = 500
CONTIGS_FAIL = 2_000
N50_WARN = 20_000
N50_FAIL = 5_000
AMBIGUOUS_WARN = 0.001
AMBIGUOUS_FAIL = 0.02
MIN_GENE_COVERAGE_WARN = 0.7
MIN_GENE_COVERAGE_FAIL = 0.3


class Status(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"

    @property
    def rank(self) -> int:
        return {"pass": 0, "warn": 1, "fail": 2}[self.value]


@dataclass
class QCCheck:
    """One quality control check."""

    name: str
    status: Status
    value: object
    expected: str
    message: str

    def to_dict(self) -> dict:
        return {
            "check": self.name,
            "status": self.status.value,
            "value": self.value,
            "expected": self.expected,
            "message": self.message,
        }


@dataclass
class QCReport:
    """Every check run against one sample."""

    sample: str
    checks: list[QCCheck] = field(default_factory=list)
    statistics: dict = field(default_factory=dict)

    @property
    def status(self) -> Status:
        if not self.checks:
            return Status.PASS
        return max((c.status for c in self.checks), key=lambda s: s.rank)

    @property
    def passed(self) -> bool:
        return self.status is not Status.FAIL

    def problems(self) -> list[QCCheck]:
        return [c for c in self.checks if c.status is not Status.PASS]

    def to_dict(self) -> dict:
        return {
            "sample": self.sample,
            "status": self.status.value,
            "statistics": self.statistics,
            "checks": [c.to_dict() for c in self.checks],
        }

    def summary_line(self) -> str:
        problems = self.problems()
        if not problems:
            return f"{self.sample}: QC passed"
        detail = "; ".join(f"{c.name} [{c.status.value}] {c.message}" for c in problems)
        return f"{self.sample}: QC {self.status.value} - {detail}"


def _band(
    name: str,
    value: float,
    warn: tuple[float, float],
    fail: tuple[float, float],
    expected: str,
    unit: str = "",
    fmt: str = "{:,.0f}",
) -> QCCheck:
    """Check a value against a warn band nested inside a fail band."""
    shown = fmt.format(value) + unit
    if value < fail[0] or value > fail[1]:
        side = "below" if value < fail[0] else "above"
        return QCCheck(
            name,
            Status.FAIL,
            value,
            expected,
            f"{shown} is far {side} the range expected for an E. coli assembly.",
        )
    if value < warn[0] or value > warn[1]:
        side = "below" if value < warn[0] else "above"
        return QCCheck(
            name, Status.WARN, value, expected, f"{shown} is {side} the usual range."
        )
    return QCCheck(name, Status.PASS, value, expected, f"{shown}")


def check_species(records: list[SequenceRecord], sample: str = "sample") -> QCCheck:
    """Is this assembly actually *E. coli*?

    Size and GC cannot answer this. A *Salmonella* assembly is 4.8 Mb at 52% GC
    and passes both bands comfortably, and every model PanPred ships would then
    return a confident probability about a genome it has never seen the like of.
    The answer comes from :mod:`panpred.straintyping`: the *Escherichia* control
    amplicon, the two markers that separate *E. albertii* and *E. fergusonii*,
    and whether the seven *E. coli* MLST loci can be typed at all.
    """
    from panpred.straintyping import identify_species

    result = identify_species(records)
    detail = "; ".join(result.evidence if result.is_ecoli else result.against) or "no evidence either way"
    if result.is_ecoli:
        return QCCheck("species", Status.PASS, result.species, "Escherichia coli", detail)
    if result.confident:
        verdict = (
            "This is not E. coli"
            if result.species == "not Escherichia coli"
            else f"This looks like {result.species}, not E. coli"
        )
        return QCCheck(
            "species",
            Status.FAIL,
            result.species,
            "Escherichia coli",
            f"{verdict}, and every PanPred model is an E. coli model. {detail}",
        )
    return QCCheck(
        "species",
        Status.WARN,
        result.species,
        "Escherichia coli",
        f"Could not confirm this is E. coli. {detail}",
    )


def check_assembly(
    records: Iterable[SequenceRecord],
    sample: str = "sample",
    *,
    species: bool = False,
) -> QCReport:
    """Run every assembly-level check.

    ``species`` adds the *E. coli* confirmation, which costs a few seconds per
    assembly because it types the MLST loci; it is off by default so that a
    large batch is not slowed down without asking.
    """
    records = list(records)
    report = QCReport(sample=sample)
    if not records:
        report.checks.append(
            QCCheck("input", Status.FAIL, 0, "at least one contig", "The file contains no sequences.")
        )
        return report

    stats = assembly_summary(records)
    report.statistics = stats

    # --- is this even nucleotide sequence? --------------------------------
    joined = "".join(r.sequence for r in records[: min(len(records), 50)]).upper()
    sample_text = joined[:200_000]
    if sample_text:
        acgt = sum(sample_text.count(b) for b in "ACGT")
        fraction = acgt / len(sample_text)
        if fraction < 0.5:
            report.checks.append(
                QCCheck(
                    "sequence alphabet",
                    Status.FAIL,
                    round(fraction, 4),
                    ">= 0.90 A/C/G/T",
                    "Less than half the characters are A, C, G or T. This looks "
                    "like a protein FASTA or a corrupt file, not a nucleotide assembly.",
                )
            )
            return report
        if fraction < 0.9:
            report.checks.append(
                QCCheck(
                    "sequence alphabet",
                    Status.WARN,
                    round(fraction, 4),
                    ">= 0.90 A/C/G/T",
                    "An unusual number of non-ACGT characters.",
                )
            )

    # --- genome size ------------------------------------------------------
    report.checks.append(
        _band(
            "genome size",
            stats["total_length"],
            GENOME_SIZE_WARN,
            GENOME_SIZE_FAIL,
            f"{GENOME_SIZE_WARN[0]:,}-{GENOME_SIZE_WARN[1]:,} bp (E. coli ~5.0 Mb)",
            unit=" bp",
        )
    )

    # --- GC content -------------------------------------------------------
    report.checks.append(
        _band(
            "GC content",
            stats["gc_content"],
            GC_WARN,
            GC_FAIL,
            "48.3-52.5% (E. coli ~50.6%)",
            unit="",
            fmt="{:.1%}",
        )
    )
    if stats["gc_content"] < GC_FAIL[0] or stats["gc_content"] > GC_FAIL[1]:
        report.checks[-1].message += (
            " GC this far from 50.6% usually means the assembly is a different "
            "species, so the gene clusters this model knows will not apply."
        )

    # --- contiguity -------------------------------------------------------
    contigs = stats["contigs"]
    if contigs > CONTIGS_FAIL:
        status, message = Status.FAIL, "Too fragmented for reliable gene calling."
    elif contigs > CONTIGS_WARN:
        status, message = Status.WARN, "More fragmented than a typical short-read assembly."
    else:
        status, message = Status.PASS, f"{contigs} contigs"
    report.checks.append(
        QCCheck("contig count", status, contigs, f"<= {CONTIGS_WARN} contigs", message)
    )

    n50 = stats["n50"]
    if n50 < N50_FAIL:
        status, message = Status.FAIL, "N50 below 5 kb; genes will be split across contigs."
    elif n50 < N50_WARN:
        status, message = Status.WARN, "Low N50; some gene clusters may be missed."
    else:
        status, message = Status.PASS, f"{n50:,} bp"
    report.checks.append(QCCheck("N50", status, n50, f">= {N50_WARN:,} bp", message))

    # --- ambiguous bases --------------------------------------------------
    total = stats["total_length"]
    ambiguous = 0
    for record in records:
        seq = record.sequence.upper()
        ambiguous += len(seq) - sum(seq.count(b) for b in "ACGT")
    fraction = ambiguous / total if total else 0.0
    if fraction > AMBIGUOUS_FAIL:
        status, message = Status.FAIL, f"{fraction:.2%} of bases are ambiguous (N or IUPAC codes)."
    elif fraction > AMBIGUOUS_WARN:
        status, message = Status.WARN, f"{fraction:.2%} of bases are ambiguous."
    else:
        status, message = Status.PASS, f"{fraction:.3%}"
    report.checks.append(
        QCCheck("ambiguous bases", status, round(fraction, 5), f"<= {AMBIGUOUS_WARN:.1%}", message)
    )

    # --- duplicate contig names ------------------------------------------
    names = [r.name for r in records]
    duplicates = len(names) - len(set(names))
    report.checks.append(
        QCCheck(
            "contig names",
            Status.WARN if duplicates else Status.PASS,
            duplicates,
            "unique",
            f"{duplicates} duplicated contig names." if duplicates else "unique",
        )
    )

    # --- plausible gene content ------------------------------------------
    # A genome whose longest contig is most of the assembly is a closed genome
    # and perfectly fine; one where it is a tiny fraction is not.
    if total and stats["longest_contig"] / total < 0.005 and contigs > 200:
        report.checks.append(
            QCCheck(
                "assembly structure",
                Status.WARN,
                round(stats["longest_contig"] / total, 5),
                "longest contig >= 0.5% of the assembly",
                "No contig accounts for even 0.5% of the assembly; this looks like "
                "a read set or a very poor assembly.",
            )
        )

    if species:
        report.checks.append(check_species(records, sample=sample))

    return report


def check_gene_calls(
    calls: pd.Series | pd.DataFrame,
    *,
    sample: str = "sample",
    expected_features: int | None = None,
) -> QCReport:
    """Check the gene presence/absence vector that will be fed to a model."""
    report = QCReport(sample=sample)
    values = calls.to_numpy() if isinstance(calls, pd.Series) else calls.to_numpy().ravel()
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        report.checks.append(
            QCCheck("gene calls", Status.FAIL, 0, "> 0 clusters", "No gene clusters were called.")
        )
        return report

    present = float((values == 1).mean())
    report.statistics = {
        "n_clusters": int(values.size),
        "fraction_present": round(present, 4),
    }

    if present < 0.01:
        status = Status.FAIL
        message = (
            "Almost no gene cluster matched. The reference panel probably does "
            "not correspond to this assembly, or the containment threshold is too high."
        )
    elif present < 0.05:
        status = Status.WARN
        message = "Very few clusters matched; check the reference panel and -k."
    elif present > 0.98:
        status = Status.WARN
        message = "Nearly every cluster matched, which is implausible for an accessory genome."
    else:
        status = Status.PASS
        message = f"{present:.1%} of clusters present"
    report.checks.append(
        QCCheck("gene call rate", status, round(present, 4), "5-95% present", message)
    )

    unexpected = int(((values != 0) & (values != 1)).sum())
    if unexpected:
        report.checks.append(
            QCCheck(
                "gene call values",
                Status.FAIL,
                unexpected,
                "0 or 1",
                f"{unexpected} values are neither 0 nor 1; this is not a presence/absence table.",
            )
        )

    if expected_features:
        coverage = values.size / expected_features
        if coverage < MIN_GENE_COVERAGE_FAIL:
            status, message = Status.FAIL, (
                f"Only {coverage:.0%} of the features the model needs are present."
            )
        elif coverage < MIN_GENE_COVERAGE_WARN:
            status, message = Status.WARN, (
                f"{coverage:.0%} feature coverage; the prediction rests on a partial genome."
            )
        else:
            status, message = Status.PASS, f"{coverage:.0%} feature coverage"
        report.checks.append(
            QCCheck(
                "feature coverage",
                status,
                round(coverage, 4),
                f">= {MIN_GENE_COVERAGE_WARN:.0%}",
                message,
            )
        )
    return report


def check_feature_table(table: pd.DataFrame) -> QCReport:
    """Check a presence/absence table supplied directly by the user."""
    report = QCReport(sample="feature table")
    report.statistics = {"n_samples": int(table.shape[0]), "n_features": int(table.shape[1])}

    numeric = table.apply(pd.to_numeric, errors="coerce")
    non_numeric = int(numeric.isna().sum().sum())
    if non_numeric:
        report.checks.append(
            QCCheck(
                "numeric values",
                Status.WARN,
                non_numeric,
                "all numeric",
                f"{non_numeric} cells are not numeric and were read as 0.",
            )
        )

    duplicates = int(table.index.duplicated().sum())
    if duplicates:
        report.checks.append(
            QCCheck(
                "sample names",
                Status.WARN,
                duplicates,
                "unique",
                f"{duplicates} duplicated sample identifiers.",
            )
        )

    constant = int((numeric.nunique(dropna=False) <= 1).sum())
    if constant == table.shape[1] and table.shape[1] > 1:
        report.checks.append(
            QCCheck(
                "feature variation",
                Status.FAIL,
                constant,
                "some variation",
                "Every column has a single value; this table carries no information.",
            )
        )
    return report


def merge(reports: Iterable[QCReport]) -> Status:
    """Worst status across several reports."""
    statuses = [r.status for r in reports]
    if not statuses:
        return Status.PASS
    return max(statuses, key=lambda s: s.rank)
