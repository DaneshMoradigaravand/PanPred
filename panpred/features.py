"""Assembly of the design matrix, and alignment of new samples onto it.

The paper evaluates six predictor sets, written as combinations of

* ``G`` -- accessory gene presence/absence,
* ``Y`` -- year of isolation,
* ``S`` -- population structure.

A trained model is only meaningful against the exact column order it saw during
training, so a :class:`FeatureSpace` records that order and
:func:`align_features` re-indexes any new sample matrix onto it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from panpred.errors import InputError

#: The predictor sets from the paper. Keys are the ``-i``/``--input-model``
#: values; each entry says which blocks of features are used.
INPUT_MODELS: dict[str, tuple[bool, bool, bool]] = {
    # name: (gene, year, structure)
    "G": (True, False, False),
    "GY": (True, True, False),
    "GS": (True, False, True),
    "GYS": (True, True, True),
    "S": (False, False, True),
    "SY": (False, True, True),
    # Added with the growth models: the same gene block, but filled from an
    # ARIBA resistance-gene table rather than a Roary pan-genome. The shape is
    # identical, so alignment and prediction are unchanged; the name exists so
    # that a model can say which kind of table it expects.
    "R": (True, False, False),
}

YEAR_COLUMN = "Year"


def describe_input_model(name: str) -> str:
    """One-line description of a predictor set, for help text and the GUI."""
    gene, year, structure = INPUT_MODELS[name]
    if name == "R":
        return "resistance genes (ARIBA)"
    parts = []
    if gene:
        parts.append("accessory genes")
    if year:
        parts.append("year of isolation")
    if structure:
        parts.append("population structure")
    return " + ".join(parts)


@dataclass(frozen=True)
class FeatureSpace:
    """The ordered feature columns a model was trained on."""

    input_model: str
    gene_columns: tuple[str, ...] = ()
    structure_columns: tuple[str, ...] = ()
    uses_year: bool = False

    @property
    def columns(self) -> tuple[str, ...]:
        """Every feature column, in the order the model expects."""
        cols: list[str] = []
        if self.uses_year:
            cols.append(YEAR_COLUMN)
        cols.extend(self.structure_columns)
        cols.extend(self.gene_columns)
        return tuple(cols)

    def to_dict(self) -> dict:
        return {
            "input_model": self.input_model,
            "gene_columns": list(self.gene_columns),
            "structure_columns": list(self.structure_columns),
            "uses_year": self.uses_year,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> FeatureSpace:
        return cls(
            input_model=payload["input_model"],
            gene_columns=tuple(payload.get("gene_columns", ())),
            structure_columns=tuple(payload.get("structure_columns", ())),
            uses_year=bool(payload.get("uses_year", False)),
        )


@dataclass
class TrainingMatrix:
    """A design matrix plus its labels and the feature space it spans."""

    X: pd.DataFrame
    y: pd.Series
    space: FeatureSpace
    dropped: dict[str, int] = field(default_factory=dict)


def build_matrix(
    *,
    input_model: str,
    labels: pd.Series,
    genes: pd.DataFrame | None = None,
    structure: pd.DataFrame | None = None,
    year: pd.Series | None = None,
) -> TrainingMatrix:
    """Join the requested feature blocks on the isolate index.

    ``labels`` drives the row set: only isolates that have a phenotype and a row
    in every requested block are kept, which is the inner join PanPred 0.1 did.
    """
    if input_model not in INPUT_MODELS:
        raise InputError(
            f"Unknown input model {input_model!r}. Choose one of: "
            f"{', '.join(sorted(INPUT_MODELS))}."
        )
    use_gene, use_year, use_structure = INPUT_MODELS[input_model]

    if use_gene and genes is None:
        raise InputError(f"Input model {input_model} needs a gene presence/absence file.")
    if use_structure and structure is None:
        raise InputError(f"Input model {input_model} needs a population structure file.")
    if use_year and year is None:
        raise InputError(f"Input model {input_model} needs a Year column in the metadata.")

    blocks: list[pd.DataFrame] = []
    if use_year:
        blocks.append(year.to_frame(YEAR_COLUMN))
    if use_structure:
        blocks.append(structure)
    if use_gene:
        blocks.append(genes)

    frame = labels.to_frame("__label__")
    dropped = {}
    for block in blocks:
        before = len(frame)
        frame = frame.join(block, how="inner")
        lost = before - len(frame)
        if lost:
            dropped[_block_name(block)] = lost
    if frame.empty:
        raise InputError(
            "No isolate is present in every input file. Check that the isolate "
            "identifiers in the metadata match those in the other tables."
        )

    before = len(frame)
    frame = frame.dropna()
    if before - len(frame):
        dropped["missing values"] = before - len(frame)
    if frame.empty:
        raise InputError("Every isolate was dropped because of missing values.")

    y = frame["__label__"].astype(int)
    X = frame.drop(columns="__label__")

    space = FeatureSpace(
        input_model=input_model,
        gene_columns=tuple(str(c) for c in genes.columns) if use_gene else (),
        structure_columns=tuple(str(c) for c in structure.columns) if use_structure else (),
        uses_year=use_year,
    )
    X = X.reindex(columns=list(space.columns))
    return TrainingMatrix(X=X, y=y, space=space, dropped=dropped)


def _block_name(block: pd.DataFrame) -> str:
    if YEAR_COLUMN in block.columns and block.shape[1] == 1:
        return "year"
    if any(str(c).startswith("cutoff") for c in block.columns[:5]):
        return "population structure"
    return "gene presence/absence"


@dataclass
class AlignmentReport:
    """What happened when new samples were mapped onto a trained feature space."""

    n_samples: int
    n_features: int
    matched: int
    missing: int
    extra: int

    @property
    def coverage(self) -> float:
        """Fraction of the model's features the sample actually supplied."""
        return self.matched / self.n_features if self.n_features else 0.0

    def to_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "matched_features": self.matched,
            "missing_features": self.missing,
            "unused_input_columns": self.extra,
            "feature_coverage": round(self.coverage, 4),
        }


def align_features(
    space: FeatureSpace,
    *,
    genes: pd.DataFrame | None = None,
    structure: pd.DataFrame | None = None,
    year: pd.Series | None = None,
) -> tuple[pd.DataFrame, AlignmentReport]:
    """Re-index new samples onto ``space``.

    Features the model knows but the sample does not supply are filled with 0 --
    for gene presence/absence that is the correct reading ("this cluster was not
    found"), and it is why the gene block is the one input that can safely be
    partial. Columns the model never saw are discarded.
    """
    frames: list[pd.DataFrame] = []
    index: pd.Index | None = None
    for block in (genes, structure):
        if block is not None:
            frames.append(block)
            index = block.index if index is None else index.union(block.index)
    if year is not None:
        frames.append(year.to_frame(YEAR_COLUMN))
        index = year.index if index is None else index.union(year.index)
    if index is None or len(index) == 0:
        raise InputError("No sample data was supplied to predict from.")

    supplied = pd.concat([f.reindex(index) for f in frames], axis=1)
    supplied = supplied.loc[:, ~supplied.columns.duplicated()]

    wanted = list(space.columns)
    available = set(map(str, supplied.columns))
    matched = sum(1 for c in wanted if c in available)
    missing = len(wanted) - matched
    extra = len(available - set(wanted))

    supplied.columns = [str(c) for c in supplied.columns]
    aligned = supplied.reindex(columns=wanted)

    if space.uses_year and YEAR_COLUMN in aligned.columns:
        # A missing year cannot be read as zero; fall back to the median of the
        # samples that do have one, and to 0 only if none do.
        col = pd.to_numeric(aligned[YEAR_COLUMN], errors="coerce")
        aligned[YEAR_COLUMN] = col.fillna(col.median() if col.notna().any() else 0.0)

    aligned = aligned.fillna(0).astype(np.float64)
    report = AlignmentReport(
        n_samples=len(aligned),
        n_features=len(wanted),
        matched=matched,
        missing=missing,
        extra=extra,
    )
    return aligned, report
