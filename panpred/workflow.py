"""High-level operations shared by the command line and the graphical interface.

Keeping these here means the GUI runs exactly the same code path as the CLI, so
a result obtained by clicking is reproducible by typing.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from panpred import data as _data
from panpred import genecalling, growth, qc
from panpred.annotate import annotate_gene
from panpred.bundle import ModelBundle
from panpred.errors import InputError
from panpred.explain import build_report
from panpred.features import INPUT_MODELS, FeatureSpace, build_matrix
from panpred.models import (
    feature_importances,
    resolve_model,
    resolve_regressor,
    train,
    train_regression,
)


@dataclass
class TrainOutcome:
    bundle: ModelBundle
    bundle_path: Path | None
    metrics: dict[str, Any]
    important_features: list[dict] = field(default_factory=list)
    report: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)


def train_model(
    *,
    metadata: str | os.PathLike[str],
    drug: str,
    input_model: str = "G",
    model: str = "gb",
    genes: str | os.PathLike[str] | None = None,
    structure: str | os.PathLike[str] | None = None,
    curated: str | os.PathLike[str] | None = None,
    test_size: float = 0.3,
    cross_validate: int = 0,
    calibrate: str = "sigmoid",
    output: str | os.PathLike[str] | None = None,
    notes: str = "",
    explain: bool = False,
    importance_method: str = "auto",
    top_features: int = 25,
    roary_csv: str | os.PathLike[str] | None = None,
    **params: Any,
) -> TrainOutcome:
    """Train one model and, unless ``output`` is ``None``, save it as a bundle.

    Either give ``curated`` -- a table already produced by
    ``panpred preprocess create``, whose first column is the phenotype -- or the
    raw ``metadata``/``genes``/``structure`` files and let PanPred join them.
    """
    spec = resolve_model(model)
    messages: list[str] = []

    if curated is not None:
        matrix = _matrix_from_curated(curated, input_model)
        drug_label = str(matrix.y.name or drug)
    else:
        if metadata is None:
            raise InputError("Training needs either --curated or --metadata.")
        meta = _data.read_metadata(metadata)
        drug_label = _data.resolve_drug(meta, drug)
        labels = _data.phenotype_series(meta, drug_label)
        use_gene, use_year, use_structure = INPUT_MODELS[input_model]
        matrix = build_matrix(
            input_model=input_model,
            labels=labels,
            genes=_data.read_gene_table(genes) if (use_gene and genes) else None,
            structure=(
                _data.read_structure_table(structure) if (use_structure and structure) else None
            ),
            year=_data.read_year(meta) if use_year else None,
        )
        for reason, count in matrix.dropped.items():
            messages.append(f"Dropped {count} isolates missing from the {reason} input.")

    counts = matrix.y.value_counts().to_dict()
    messages.append(
        f"Training on {len(matrix.y)} isolates "
        f"({counts.get(1, 0)} resistant, {counts.get(0, 0)} susceptible) "
        f"and {matrix.X.shape[1]} features."
    )

    result = train(
        matrix.X,
        matrix.y,
        model=spec.key,
        test_size=test_size,
        cross_validate=cross_validate,
        calibrate=calibrate,
        **params,
    )

    bundle = ModelBundle(
        pipeline=result.pipeline,
        space=matrix.space,
        drug=drug_label,
        model=spec.key,
        metrics=result.metrics,
        params={k: v for k, v in params.items() if v is not None},
        n_train=result.n_train,
        n_test=result.n_test,
        notes=notes,
    )

    saved: Path | None = None
    if output is not None:
        target = Path(output)
        # A path is taken as a directory when it exists as one, ends with a
        # separator, or carries no file extension -- so "--output models/" and
        # "--output models" both put a sensibly named bundle inside it.
        if target.is_dir() or str(output).endswith(os.sep) or not target.suffix:
            target = target / f"{drug_label}_{spec.key}_{matrix.space.input_model}"
        saved = bundle.save(target)

    report: dict[str, Any] | None = None
    if explain:
        lineages = None
        if matrix.space.structure_columns:
            lineages = matrix.X[matrix.space.structure_columns[-1]].astype(str)
        report = build_report(
            pipeline=result.pipeline,
            X=matrix.X,
            y=matrix.y,
            drug=drug_label,
            top=top_features,
            importance_method=importance_method,
            lineages=lineages,
            roary_csv=roary_csv,
        )

    return TrainOutcome(
        bundle=bundle,
        bundle_path=saved,
        metrics=result.metrics,
        important_features=feature_importances(result.pipeline, list(matrix.X.columns)),
        report=report,
        notes=messages,
    )


def train_growth_model(
    *,
    outcomes: str | os.PathLike[str],
    assay: str,
    drug: str,
    level: str | None = None,
    genes: str | os.PathLike[str] | None = None,
    resistome: str | os.PathLike[str] | None = None,
    model: str = "gbr",
    named_genes_only: bool = True,
    min_prevalence: int = 5,
    test_size: float = 0.3,
    cross_validate: int = 0,
    output: str | os.PathLike[str] | None = None,
    notes: str = "",
    explain: bool = False,
    top_features: int = 25,
    **params: Any,
) -> TrainOutcome:
    """Train one growth model: how well isolates grow under one condition.

    The predictors are gene presence/absence, exactly as for the resistance
    models, so ``--genes`` takes the same Roary table ``panpred train`` takes.
    ``--resistome`` takes an ARIBA resistance-gene table instead, which is the
    other predictor set the 2021 paper compared.

    ``named_genes_only`` drops the ``group_NNNNN`` clusters. Those numbers are
    assigned by the Roary run that produced them and mean nothing in anyone
    else's run, so a model that depends on them cannot be applied to another
    collection. On the published data dropping them costs 0.003 Spearman and
    makes the model portable, which is why it is the default.
    """
    spec = resolve_regressor(model)
    messages: list[str] = []

    if genes is None and resistome is None:
        raise InputError(
            "Growth training needs predictors: --genes for a pan-genome table "
            "(the same one 'panpred train' takes) or --resistome for an ARIBA table."
        )
    if genes is not None and resistome is not None:
        raise InputError("Give either --genes or --resistome, not both.")

    if resistome is not None:
        features = growth.read_resistome(resistome)
        input_model = "R"
        messages.append(f"Read {features.shape[1]} resistance genes from {Path(resistome).name}.")
    else:
        features = _data.read_gene_table(genes)
        input_model = "G"
        messages.append(f"Read {features.shape[1]} genes from {Path(genes).name}.")
        if named_genes_only:
            keep = [c for c in features.columns if not str(c).startswith("group_")]
            dropped = features.shape[1] - len(keep)
            if keep and dropped:
                features = features[keep]
                messages.append(
                    f"Dropped {dropped} unnamed group_ clusters, whose numbering is "
                    "specific to one Roary run; kept the "
                    f"{len(keep)} named genes, which transfer to other collections."
                )

    measurements = growth.read_outcomes(outcomes)
    matrix = growth.build_growth_matrix(
        features,
        measurements,
        assay=assay,
        drug=drug,
        level=level,
        min_prevalence=min_prevalence,
    )
    for reason, count in matrix.dropped.items():
        if count:
            messages.append(f"Dropped {count} ({reason.replace('_', ' ')}).")
    messages.append(
        f"Training on {len(matrix.y)} isolates and {matrix.X.shape[1]} features "
        f"for {matrix.condition}."
    )

    result = train_regression(
        matrix.X,
        matrix.y,
        model=spec.key,
        test_size=test_size,
        cross_validate=cross_validate,
        **params,
    )
    # Recorded so a prediction can be reported as a percentile of the training
    # collection rather than as a bare normalised residual.
    result.metrics["outcome_quantiles"] = [
        round(float(v), 4) for v in matrix.y.quantile([i / 100 for i in range(101)])
    ]

    space = FeatureSpace(input_model=input_model, gene_columns=tuple(str(c) for c in matrix.X.columns))
    bundle = ModelBundle(
        pipeline=result.pipeline,
        space=space,
        drug=matrix.drug,
        model=spec.key,
        metrics=result.metrics,
        params={k: v for k, v in params.items() if v is not None},
        n_train=result.n_train,
        n_test=result.n_test,
        notes=notes,
        task="regression",
        assay=matrix.assay,
        level=matrix.level,
        extras=result.extras,
    )

    saved: Path | None = None
    if output is not None:
        target = Path(output)
        if target.is_dir() or str(output).endswith(os.sep) or not target.suffix:
            target = target / growth_model_filename(bundle)
        saved = bundle.save(target)

    report: dict[str, Any] | None = None
    if explain:
        report = build_report(
            pipeline=result.pipeline,
            X=matrix.X,
            y=matrix.y,
            drug=f"{matrix.condition}",
            top=top_features,
            importance_method="builtin",
            lineages=None,
            roary_csv=None,
        )

    return TrainOutcome(
        bundle=bundle,
        bundle_path=saved,
        metrics=result.metrics,
        important_features=feature_importances(result.pipeline, list(matrix.X.columns)),
        report=report,
        notes=messages,
    )


def growth_model_filename(bundle: ModelBundle) -> str:
    """A stable, readable file name for a growth model bundle."""
    parts = ["growth", bundle.assay, bundle.drug]
    if bundle.level:
        parts.append(bundle.level)
    parts.append(bundle.model)
    parts.append(bundle.space.input_model)
    return "_".join(parts)


def _matrix_from_curated(path: str | os.PathLike[str], input_model: str):
    """Rebuild a training matrix from a curated table written by preprocess."""
    frame = _data.read_table(path, "Curated input file")
    if frame.shape[1] < 2:
        raise InputError("A curated input file needs a phenotype column and at least one feature.")
    labels = frame.iloc[:, 0]
    mapped = labels.map(lambda v: {"R": 1, "S": 0}.get(str(v).strip(), v))
    labels = pd.to_numeric(mapped, errors="coerce").dropna().astype(int)
    features = frame.loc[labels.index].iloc[:, 1:]
    features = features.apply(pd.to_numeric, errors="coerce").dropna(axis=0)
    labels = labels.loc[features.index]

    columns = [str(c) for c in features.columns]
    uses_year = "Year" in columns
    structure_columns = tuple(c for c in columns if c.startswith("cutoff"))
    gene_columns = tuple(c for c in columns if c != "Year" and not c.startswith("cutoff"))
    space = FeatureSpace(
        input_model=input_model,
        gene_columns=gene_columns,
        structure_columns=structure_columns,
        uses_year=uses_year,
    )
    features.columns = columns
    features = features.reindex(columns=list(space.columns))

    class _Matrix:
        X = features
        y = labels
        dropped: dict[str, int] = {}

    matrix = _Matrix()
    matrix.space = space  # type: ignore[attr-defined]
    return matrix


@dataclass
class PredictionOutcome:
    table: pd.DataFrame
    reports: dict[str, dict] = field(default_factory=dict)
    gene_calls: pd.DataFrame | None = None
    containment: pd.DataFrame | None = None
    assemblies: dict[str, dict] = field(default_factory=dict)
    qc: list[dict] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    explanations: dict[str, list[dict]] = field(default_factory=dict)
    typing: dict[str, dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def predict(
    *,
    bundles: Sequence[ModelBundle],
    features: str | os.PathLike[str] | None = None,
    fasta: Iterable[str | os.PathLike[str]] | None = None,
    panel: str | os.PathLike[str] | None = None,
    structure: str | os.PathLike[str] | None = None,
    year: float | None = None,
    k: int = genecalling.DEFAULT_K,
    threshold: float | None = None,
    identity: float = genecalling.DEFAULT_IDENTITY,
    sample_names: Sequence[str] | None = None,
    qc_mode: str = "normal",
    force: bool = False,
    explain_samples_flag: bool = False,
    roary_csv: str | os.PathLike[str] | None = None,
    typing: bool = False,
) -> PredictionOutcome:
    """Predict with one or more model bundles.

    Samples can arrive either as a presence/absence table (``features``) or as
    assembly FASTA files, in which case a reference ``panel`` is needed to turn
    them into gene calls.
    """
    if not bundles:
        raise InputError("No model was given to predict with.")

    notes: list[str] = []
    qc_reports: list[qc.QCReport] = []
    skipped: dict[str, str] = {}
    gene_table: pd.DataFrame | None = None
    containment: pd.DataFrame | None = None
    assemblies: dict[str, dict] = {}
    typed: dict[str, dict] = {}

    fasta_paths = [Path(p) for p in (fasta or [])]
    if fasta_paths:
        shipped = genecalling.default_panel_path()
        if panel is None:
            panel = shipped
            if panel is None:
                raise InputError(
                    "Predicting from an assembly needs a reference panel of gene "
                    "cluster sequences (--panel), such as Roary's "
                    "pan_genome_reference.fa. PanPred ships one, but it did not "
                    "travel with this installation. Alternatively pass a "
                    "ready-made presence/absence table with --features."
                )
        if shipped is not None and Path(panel).resolve() == shipped.resolve():
            notes.append(
                f"Using the reference panel shipped with PanPred ({Path(panel).name})."
            )
        wanted: set[str] = set()
        for bundle in bundles:
            wanted.update(bundle.space.gene_columns)
        reference = genecalling.ReferencePanel.from_fasta(panel, k=k, keep=wanted or None)
        notes.append(
            f"Reference panel: {len(reference)} of {len(wanted)} gene clusters "
            "used by the model(s) had a representative sequence."
        )
        names = list(sample_names) if sample_names is not None else [p.name for p in fasta_paths]
        keep_paths: list[Path] = []
        keep_names: list[str] = []
        for path, name in zip(fasta_paths, names):
            records = genecalling.parse_fasta(path)
            assemblies[name] = genecalling.assembly_summary(records)
            if qc_mode != "off":
                report = qc.check_assembly(records, sample=name, species=True)
                qc_reports.append(report)
                notes.append(report.summary_line())
                blocked = not report.passed or (
                    qc_mode == "strict" and report.status is qc.Status.WARN
                )
                if blocked and not force:
                    skipped[name] = report.summary_line()
                    continue
            if typing:
                from panpred.straintyping import type_assembly

                typed[name] = type_assembly(records, sample=name).to_dict()
            keep_paths.append(path)
            keep_names.append(name)
        if not keep_paths:
            raise InputError(
                "Every assembly failed quality control:\n  "
                + "\n  ".join(skipped.values())
                + "\nRe-run with --force to predict anyway, or --qc off to skip the checks."
            )
        gene_table, containment = genecalling.call_presence_absence(
            keep_paths, reference, threshold=threshold, identity=identity, sample_names=keep_names
        )
        if qc_mode != "off":
            expected = max((len(b.space.gene_columns) for b in bundles), default=None)
            for name in gene_table.index:
                report = qc.check_gene_calls(
                    gene_table.loc[name], sample=str(name), expected_features=expected
                )
                qc_reports.append(report)
                if report.problems():
                    notes.append(report.summary_line())
        if threshold is None:
            notes.append(
                f"Called gene presence/absence with k={k}, at {identity:g} nucleotide identity."
            )
        else:
            notes.append(
                f"Called gene presence/absence with k={k} and a containment "
                f"threshold of {threshold:g}."
            )

    if features is not None:
        table = _data.read_gene_table(features)
        if qc_mode != "off":
            report = qc.check_feature_table(table)
            qc_reports.append(report)
            if report.problems():
                notes.append(report.summary_line())
            if not report.passed and not force:
                raise InputError(
                    report.summary_line()
                    + " Re-run with --force to predict anyway, or --qc off to skip the checks."
                )
        gene_table = table if gene_table is None else pd.concat([gene_table, table])

    if gene_table is None and structure is None:
        raise InputError("Nothing to predict from: give --features, --fasta or --structure.")

    structure_table = _data.read_structure_table(structure) if structure else None

    year_series: pd.Series | None = None
    if gene_table is not None or structure_table is not None:
        index = (gene_table if gene_table is not None else structure_table).index
        if year is not None:
            year_series = pd.Series(float(year), index=index, name="Year")
        elif any(b.space.uses_year for b in bundles):
            raise InputError(
                "This model uses year of isolation, so --year is required."
            )

    frames: list[pd.DataFrame] = []
    reports: dict[str, dict] = {}
    for bundle in bundles:
        frame, report = bundle.predict(
            genes=gene_table, structure=structure_table, year=year_series
        )
        frames.append(frame.reset_index())
        # Keyed by condition rather than by drug: several growth models can
        # predict for the same antimicrobial at different concentrations, and
        # keying by drug would let one overwrite the others.
        reports[bundle.condition] = report.to_dict()
        if report.coverage < 0.5:
            notes.append(
                f"Only {report.coverage:.0%} of the features {bundle.condition} was "
                "trained on were supplied; treat this prediction with caution."
            )

    table = pd.concat(frames, ignore_index=True)

    explanations: dict[str, list[dict]] = {}
    if explain_samples_flag and gene_table is not None:
        explanations = explain_samples(
            bundle=bundles[0], gene_calls=gene_table, roary_csv=roary_csv
        )

    return PredictionOutcome(
        table=table,
        reports=reports,
        gene_calls=gene_table,
        containment=containment,
        assemblies=assemblies,
        qc=[r.to_dict() for r in qc_reports],
        skipped=skipped,
        explanations=explanations,
        typing=typed,
        notes=notes,
    )


def explain_model(
    *,
    bundle: ModelBundle,
    metadata: str | os.PathLike[str] | None = None,
    genes: str | os.PathLike[str] | None = None,
    structure: str | os.PathLike[str] | None = None,
    curated: str | os.PathLike[str] | None = None,
    top: int = 25,
    importance_method: str = "auto",
    roary_csv: str | os.PathLike[str] | None = None,
    lineage_cutoff: str | None = None,
) -> dict[str, Any]:
    """Explain an already-trained bundle against the data it was trained on.

    The training matrix has to be rebuilt because a bundle stores the model, not
    the 70 MB of features behind it. The same inputs used for training must be
    given, and the feature space is checked rather than assumed.
    """
    if curated is not None:
        matrix = _matrix_from_curated(curated, bundle.space.input_model)
    else:
        if metadata is None:
            raise InputError("Explaining a model needs either --curated or --metadata.")
        meta = _data.read_metadata(metadata)
        labels = _data.phenotype_series(meta, bundle.drug)
        use_gene, use_year, use_structure = INPUT_MODELS[bundle.space.input_model]
        matrix = build_matrix(
            input_model=bundle.space.input_model,
            labels=labels,
            genes=_data.read_gene_table(genes) if (use_gene and genes) else None,
            structure=(
                _data.read_structure_table(structure) if (use_structure and structure) else None
            ),
            year=_data.read_year(meta) if use_year else None,
        )

    missing = [c for c in bundle.space.columns if c not in set(map(str, matrix.X.columns))]
    if len(missing) > len(bundle.space.columns) * 0.1:
        raise InputError(
            f"{len(missing)} of the {len(bundle.space.columns)} features this model "
            "was trained on are absent from the inputs given. Explaining it needs "
            "the same gene and structure files that were used to train it."
        )
    X = matrix.X.reindex(columns=list(bundle.space.columns)).fillna(0)

    lineages: pd.Series | None = None
    structure_source = (
        _data.read_structure_table(structure) if structure else None
    )
    if structure_source is not None:
        column = lineage_cutoff or _default_lineage_cutoff(structure_source)
        if column not in structure_source.columns:
            raise InputError(
                f"Population structure column {column!r} not found. Available "
                f"columns start with: {', '.join(map(str, structure_source.columns[:5]))}."
            )
        lineages = structure_source[column].astype(str)
    elif bundle.space.structure_columns:
        column = lineage_cutoff or bundle.space.structure_columns[-1]
        if column in X.columns:
            lineages = X[column].astype(str)

    report = build_report(
        pipeline=bundle.pipeline,
        X=X,
        y=matrix.y,
        drug=bundle.drug,
        top=top,
        importance_method=importance_method,
        lineages=lineages,
        roary_csv=roary_csv,
    )
    report["model"] = bundle.model
    report["input_model"] = bundle.space.input_model
    report["lineage_column"] = str(lineages.name) if lineages is not None else ""
    report["n_isolates"] = int(len(matrix.y))
    return report


#: How many *well-populated* lineages make "is this a lineage marker?" a useful
#: question: coarse enough that a group holds tens of isolates, fine enough to
#: separate clades that differ in resistance. Roughly sequence-type level.
TARGET_LINEAGE_COUNT = 40


def _default_lineage_cutoff(structure: pd.DataFrame) -> str:
    """Pick a clustering cutoff to call "lineage".

    The structure matrix holds a whole hierarchy of cutoffs, from a handful of
    deep splits to one group per isolate. At the fine end every gene is
    "lineage-associated" simply because every gene is specific to some group, so
    the cutoff is chosen by how many distinct lineages it produces rather than by
    its position in the file.
    """
    columns = list(structure.columns)
    if not columns:
        raise InputError("The population structure table has no columns.")

    total = len(structure)
    scored = []
    for column in columns:
        counts = structure[column].value_counts()
        if len(counts) < 2:
            continue
        # Counting distinct labels alone is misleading: a cutoff can show fifty
        # groups while one of them holds 90% of the collection. Count the groups
        # big enough to say anything about, and reject cutoffs dominated by a
        # single group.
        usable = int((counts >= 5).sum())
        dominance = float(counts.iloc[0] / total)
        # How much of the collection sits in a group big enough to reason about.
        # A cutoff that shatters the collection into singletons scores badly here
        # even though it has plenty of distinct labels.
        coverage = float(counts[counts >= 5].sum() / total) if usable else 0.0
        scored.append((column, usable, dominance, coverage))

    if not scored:
        return str(columns[0])

    balanced = [s for s in scored if s[2] <= 0.5 and s[3] >= 0.8 and s[1] >= 2]
    candidates = balanced or [s for s in scored if s[2] <= 0.5 and s[1] >= 2] or scored
    best = min(candidates, key=lambda s: (abs(s[1] - TARGET_LINEAGE_COUNT), s[2]))
    return str(best[0])


def explain_samples(
    *,
    bundle: ModelBundle,
    gene_calls: pd.DataFrame,
    top: int = 25,
    roary_csv: str | os.PathLike[str] | None = None,
) -> dict[str, list[dict]]:
    """Per-sample explanation: which influential genes this genome actually has.

    This is the question a user staring at a single prediction asks -- not "what
    does the model care about in general" but "what did it see in *mine*". It
    needs no training data, only the model's own importances and the sample's
    gene calls.
    """
    from panpred.explain import builtin_importance

    columns = list(bundle.space.columns)
    ranking = builtin_importance(bundle.pipeline, columns)
    if ranking.table.empty:
        return {}
    ordered = [str(f) for f in ranking.table["feature"].head(top * 4)]

    out: dict[str, list[dict]] = {}
    for sample in gene_calls.index:
        row = gene_calls.loc[sample]
        present = []
        for feature in ordered:
            if feature not in row.index:
                continue
            if int(row[feature]) != 1:
                continue
            annotation = annotate_gene(feature, roary_csv)
            entry = annotation.to_dict()
            entry["importance_rank"] = ordered.index(feature) + 1
            present.append(entry)
            if len(present) >= top:
                break
        out[str(sample)] = present
    return out
