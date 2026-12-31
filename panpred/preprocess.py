"""Turning Roary output into the tables the models train on.

These are the operations PanPred 0.1 exposed as ``preprocess -c create|encode|dedup``,
kept with the same meaning but with the bugs fixed: ``dedup`` was unreachable in
0.1 because it tested ``options.Accgene``, a name that never existed, and
``create`` wrote its output next to the inputs with no way to choose a name.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from panpred import data as _data
from panpred.errors import InputError
from panpred.features import INPUT_MODELS, YEAR_COLUMN


@dataclass
class PreprocessResult:
    output: Path
    rows: int
    columns: int
    notes: list[str]


def prepare_input(
    *,
    metadata: str | os.PathLike[str],
    drug: str,
    input_model: str,
    genes: str | os.PathLike[str] | None = None,
    structure: str | os.PathLike[str] | None = None,
    output: str | os.PathLike[str] | None = None,
) -> PreprocessResult:
    """Build a curated training table: label column first, then features."""
    if input_model not in INPUT_MODELS:
        raise InputError(
            f"Unknown input model {input_model!r}. Choose one of: {', '.join(INPUT_MODELS)}."
        )
    use_gene, use_year, use_structure = INPUT_MODELS[input_model]

    meta = _data.read_metadata(metadata)
    column = _data.resolve_drug(meta, drug)
    labels = _data.phenotype_series(meta, column)

    blocks = [labels.to_frame(column)]
    notes = [f"{len(labels)} isolates have an S/R phenotype for {column}."]

    if use_year:
        blocks.append(_data.read_year(meta).to_frame(YEAR_COLUMN))
    if use_structure:
        if structure is None:
            raise InputError(f"Input model {input_model} needs --structure.")
        structure_table = _data.read_structure_table(structure)
        notes.append(f"{structure_table.shape[1]} population structure columns.")
        blocks.append(structure_table)
    if use_gene:
        if genes is None:
            raise InputError(f"Input model {input_model} needs --genes.")
        gene_table = _data.read_gene_table(genes)
        notes.append(f"{gene_table.shape[1]} accessory gene clusters.")
        blocks.append(gene_table)

    frame = blocks[0]
    for block in blocks[1:]:
        frame = frame.join(block, how="inner")
    frame = frame.dropna()
    if frame.empty:
        raise InputError(
            "Joining the inputs left no isolates. Check that isolate identifiers "
            "agree across the metadata, gene and structure files."
        )

    target = Path(output) if output else Path(metadata).parent / f"curated_input_{input_model}.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target)
    notes.append(f"{len(frame)} isolates retained after the inner join.")
    return PreprocessResult(
        output=target, rows=frame.shape[0], columns=frame.shape[1], notes=notes
    )


def label_encode_file(
    structure: str | os.PathLike[str], output: str | os.PathLike[str] | None = None
) -> PreprocessResult:
    """Encode a population structure table's labels as integers."""
    frame = _data.read_table(structure, "Population structure file")
    encoded = _data.label_encode(frame)
    target = Path(output) if output else Path(str(structure) + "_labelencoded.csv")
    encoded.to_csv(target)
    return PreprocessResult(
        output=target,
        rows=encoded.shape[0],
        columns=encoded.shape[1],
        notes=[f"Encoded {encoded.shape[1]} clustering cutoffs."],
    )


def dedup_roary(
    *,
    rtab: str | os.PathLike[str],
    gene_presence_absence: str | os.PathLike[str] | None = None,
    output: str | os.PathLike[str] | None = None,
    drop_non_unique: bool = True,
) -> PreprocessResult:
    """Reduce Roary's Rtab to one column per distinct accessory gene pattern.

    Two reductions happen, both as in the paper: clusters that Roary gave a
    non-unique gene name are dropped, and clusters whose presence/absence
    pattern is identical across every isolate are collapsed to one, since they
    carry the same information and only slow the models down.
    """
    table = _data.read_table(rtab, "Rtab file")
    notes = [f"{table.shape[0]} gene clusters in the Rtab file."]

    if drop_non_unique:
        if gene_presence_absence is None:
            notes.append("No gene_presence_absence.csv given, so non-unique names were kept.")
        else:
            path = Path(gene_presence_absence)
            if not path.is_file():
                raise InputError(f"Gene presence/absence file not found: {path}")
            annotation = pd.read_csv(
                path, usecols=["Gene", "Non-unique Gene name"], low_memory=False
            )
            unique_genes = set(
                annotation.loc[annotation["Non-unique Gene name"].isna(), "Gene"].astype(str)
            )
            before = table.shape[0]
            table = table.loc[table.index.astype(str).isin(unique_genes)]
            notes.append(
                f"Dropped {before - table.shape[0]} clusters with a non-unique gene name."
            )
            if table.empty:
                raise InputError(
                    "Every cluster was dropped. Do the Rtab row names match the "
                    "'Gene' column of gene_presence_absence.csv?"
                )

    before = table.shape[0]
    table = table.drop_duplicates()
    notes.append(f"Collapsed {before - table.shape[0]} clusters with duplicate patterns.")

    curated = table.transpose().astype(np.int8)
    curated.index.name = "Isolate"
    target = Path(output) if output else Path(rtab).parent / "Curated_accessory_gene.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    curated.to_csv(target)
    return PreprocessResult(
        output=target,
        rows=curated.shape[0],
        columns=curated.shape[1],
        notes=notes,
    )
