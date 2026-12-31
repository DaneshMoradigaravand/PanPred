"""Readers for the tabular inputs PanPred works with.

Three kinds of table are involved:

``metadata``
    One row per isolate, an ``Isolate`` index, a ``Year`` column and one column
    per antibiotic holding ``S`` (susceptible), ``R`` (resistant) or blank.

``gene presence/absence``
    One row per isolate, one column per accessory gene cluster, values 0/1.
    This is Roary's ``gene_presence_absence.Rtab`` after transposition, which
    :func:`read_gene_table` will do for you when it sees a gene-major table.

``population structure``
    One row per isolate, one column per hierarchical BAPS/clustering cutoff.
    Values may be arbitrary labels; :func:`label_encode` turns them into ints.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from panpred import DRUGS
from panpred.errors import InputError

#: Values in a metadata antibiotic column that mean "resistant"/"susceptible".
_PHENOTYPE_MAP = {"R": 1, "r": 1, "1": 1, "S": 0, "s": 0, "0": 0}


def _check_exists(path: str | os.PathLike[str], what: str) -> Path:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"{what} not found: {p}")
    return p


def _sniff_separator(path: Path) -> str:
    """Return ``\\t`` for Rtab-style files and ``,`` for CSV.

    Roary writes ``.Rtab`` files tab separated and ``gene_presence_absence.csv``
    comma separated, and users mix the two up often enough that guessing from
    the first line is kinder than failing.
    """
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    if first.count("\t") > first.count(","):
        return "\t"
    return ","


def read_table(path: str | os.PathLike[str], what: str = "Table") -> pd.DataFrame:
    """Read a CSV/TSV table whose first column is the row index."""
    p = _check_exists(path, what)
    frame = pd.read_csv(p, index_col=0, sep=_sniff_separator(p), low_memory=False)
    if frame.empty:
        raise InputError(f"{what} has no rows: {p}")
    frame.index = frame.index.astype(str)
    return frame


def read_metadata(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the isolate metadata file."""
    return read_table(path, "Metadata file")


def available_drugs(metadata: pd.DataFrame) -> list[str]:
    """Return the antibiotic columns present in ``metadata``, in file order."""
    known = {d.upper() for d in DRUGS}
    return [c for c in metadata.columns if str(c).upper() in known]


def resolve_drug(metadata: pd.DataFrame, drug: str) -> str:
    """Map a user-supplied drug code or 0-based column number onto a column.

    Accepting the numeric form keeps scripts written against PanPred 0.1, where
    ``-d`` was an index into the metadata, working unchanged.
    """
    drugs = available_drugs(metadata)
    if not drugs:
        raise InputError(
            "The metadata file has no recognised antibiotic columns "
            f"(expected some of: {', '.join(DRUGS)})."
        )
    text = str(drug).strip()
    for column in drugs:
        if str(column).upper() == text.upper():
            return str(column)
    if text.isdigit():
        index = int(text)
        if 0 <= index < len(drugs):
            return str(drugs[index])
        raise InputError(
            f"Drug index {index} is out of range; this metadata file has "
            f"{len(drugs)} antibiotic columns ({', '.join(drugs)})."
        )
    raise InputError(
        f"Unknown antibiotic {drug!r}. This metadata file offers: {', '.join(drugs)}."
    )


def phenotype_series(metadata: pd.DataFrame, drug: str) -> pd.Series:
    """Return the 0/1 resistance label for ``drug``, dropping untested isolates."""
    column = resolve_drug(metadata, drug)
    raw = metadata[column]
    mapped = raw.map(lambda v: _PHENOTYPE_MAP.get(str(v).strip(), np.nan))
    mapped = mapped.dropna().astype(int)
    if mapped.empty:
        raise InputError(
            f"No isolate in the metadata has an S/R phenotype for {column}."
        )
    mapped.name = column
    return mapped


def read_gene_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read a gene presence/absence matrix as *isolates x genes*.

    Roary writes genes as rows; the curated inputs shipped with PanPred have
    isolates as rows. Both are accepted: if the table looks gene-major it is
    transposed. The heuristic is that gene-major tables are much taller than
    they are wide only in the gene direction, so we compare the fraction of
    column names that look like isolate identifiers.
    """
    frame = read_table(path, "Gene presence/absence file")

    # Roary's gene_presence_absence.csv carries 13 annotation columns before the
    # per-isolate 0/1 block; drop them so the table is purely numeric.
    annotation = [
        "Non-unique Gene name",
        "Annotation",
        "No. isolates",
        "No. sequences",
        "Avg sequences per isolate",
        "Genome Fragment",
        "Order within Fragment",
        "Accessory Fragment",
        "Accessory Order with Fragment",
        "QC",
        "Min group size nuc",
        "Max group size nuc",
        "Avg group size nuc",
    ]
    present = [c for c in annotation if c in frame.columns]
    if present:
        frame = frame.drop(columns=present)
        # Roary's csv holds the sequence ID rather than 0/1; presence is
        # "cell is not empty".
        frame = frame.notna().astype(np.int8)
        frame = frame.transpose()
        frame.index = frame.index.astype(str)
        return frame

    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().all().all():
        raise InputError(
            "The gene presence/absence file contains no numeric values. Expected "
            "a 0/1 matrix, Roary's gene_presence_absence.Rtab, or its .csv."
        )
    frame = numeric.fillna(0).astype(np.int8)

    if _looks_gene_major(frame, Path(path)):
        frame = frame.transpose()
    frame.index = frame.index.astype(str)
    return frame


_GROUP_PATTERN = re.compile(r"^group_\d+$")


def _looks_gene_major(frame: pd.DataFrame, path: Path | None = None) -> bool:
    """True when rows are genes and columns are isolates (Roary's layout).

    Three signals, in decreasing reliability: Roary names the first column of an
    Rtab ``Gene`` and writes the file with that extension; Roary's anonymous
    clusters are named ``group_<n>``, so whichever axis carries more of those is
    the gene axis; and failing both, a pan-genome has more gene clusters than
    isolates, so the longer axis is the gene axis.
    """
    if str(frame.index.name).strip().lower() == "gene":
        return True
    if path is not None and path.name.lower().endswith((".rtab", ".rtab.gz")):
        return True

    rows = sum(1 for v in frame.index.astype(str)[:500] if _GROUP_PATTERN.match(v))
    columns = sum(1 for v in frame.columns.astype(str)[:500] if _GROUP_PATTERN.match(v))
    if rows != columns:
        return rows > columns

    return bool(frame.shape[0] > frame.shape[1])


def read_structure_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the population structure table, label-encoding non-numeric columns."""
    frame = read_table(path, "Population structure file")
    return label_encode(frame)


def label_encode(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn every non-numeric column into contiguous integer codes.

    Each column is encoded independently, which is what PanPred 0.1 did with
    scikit-learn's ``LabelEncoder``; doing it with :func:`pandas.factorize`
    removes the scikit-learn dependency from preprocessing and is much faster on
    the thousand-column structure matrix.
    """
    out = {}
    for name, column in frame.items():
        numeric = pd.to_numeric(column, errors="coerce")
        if numeric.notna().all():
            out[name] = numeric.astype(np.int64)
        else:
            codes, _ = pd.factorize(column.astype(str), sort=True)
            out[name] = pd.Series(codes, index=frame.index, name=name)
    return pd.DataFrame(out, index=frame.index)


def read_year(metadata: pd.DataFrame) -> pd.Series:
    """Return the isolation year column as a float series."""
    for candidate in ("Year", "year", "YEAR"):
        if candidate in metadata.columns:
            return pd.to_numeric(metadata[candidate], errors="coerce").rename("Year")
    raise InputError("The metadata file has no 'Year' column.")
