"""The ``panpred`` command line interface.

Subcommands
-----------
``preprocess``  turn Roary output into training tables
``train``       fit a model and save it as a reusable bundle
``predict``     predict resistance for new genomes, from FASTA or a feature table
``explain``     which genes drive a model, with annotation and lineage context
``qc``          run the assembly quality checks on their own
``info``        describe saved models
``gui``         start the graphical interface

Every subcommand accepts ``--json`` so it can be driven from a script, and the
old ``PanPred.py predict_GB``-style invocations are still recognised.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from panpred import DRUG_NAMES, __version__
from panpred.errors import PanPredError

EPILOG = """\
examples:
  # one-off prediction from an assembly, using a model that ships with PanPred
  panpred predict --fasta isolate.fasta --panel pan_genome_reference.fa --model-file models/CIP_gb_G.panpred

  # train your own model for ciprofloxacin from the bundled data
  panpred train --metadata test_data/Metadata.csv --genes test_data/AccessoryGene.csv \\
      --drug CIP --input-model G --model gb --output models/

  # which genes is that model using, and are they lineage markers?
  panpred explain --model-file models/CIP_gb_G.panpred --metadata test_data/Metadata.csv \\
      --genes test_data/AccessoryGene.csv --structure test_data/PopulationStructure.csv --top 25

  # start the point-and-click interface
  panpred gui
"""


# --------------------------------------------------------------------- utils
def _print(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))


def _human(line: str = "", as_json: bool = False) -> None:
    if not as_json:
        print(line)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON only")
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="suppress progress messages"
    )


def _format_metrics(metrics: dict) -> str:
    lines = []
    accuracy = metrics.get("accuracy")
    if accuracy is not None:
        lines.append(f"  accuracy            {accuracy:.3f}")
    balanced = metrics.get("balanced_accuracy")
    if balanced is not None:
        lines.append(f"  balanced accuracy   {balanced:.3f}")
    auc = metrics.get("roc_auc")
    if auc is not None:
        lines.append(f"  ROC AUC             {auc:.3f}")
    ece = metrics.get("calibration_error")
    if ece is not None:
        lines.append(f"  calibration error   {ece:.3f} (0 is perfect)")
    oob = metrics.get("oob_accuracy")
    if oob is not None:
        lines.append(f"  out-of-bag accuracy {oob:.3f}")
    matrix = metrics.get("confusion_matrix")
    if matrix:
        lines.append(
            "  confusion matrix    TN={TN} FP={FP} FN={FN} TP={TP}".format(**matrix)
        )
    for label in ("susceptible", "resistant"):
        block = metrics.get(label)
        if block:
            lines.append(
                f"  {label:<12} precision {block['precision']:.3f}  "
                f"recall {block['recall']:.3f}  f1 {block['f1']:.3f}  n={block['support']}"
            )
    cv = metrics.get("cross_validation")
    if cv:
        lines.append(
            f"  {cv['folds']}-fold CV accuracy  {cv['accuracy_mean']:.3f} "
            f"+/- {cv['accuracy_std']:.3f}"
        )
    return "\n".join(lines)


# ----------------------------------------------------------------- subcommands
def cmd_preprocess(args: argparse.Namespace) -> int:
    from panpred import preprocess

    if args.action == "create":
        result = preprocess.prepare_input(
            metadata=args.metadata,
            drug=args.drug,
            input_model=args.input_model,
            genes=args.genes,
            structure=args.structure,
            output=args.output,
        )
    elif args.action == "encode":
        result = preprocess.label_encode_file(args.structure, args.output)
    else:
        result = preprocess.dedup_roary(
            rtab=args.rtab,
            gene_presence_absence=args.gene_presence_absence,
            output=args.output,
        )

    payload = {
        "output": str(result.output),
        "rows": result.rows,
        "columns": result.columns,
        "notes": result.notes,
    }
    _print(payload, args.json)
    if not args.json:
        for note in result.notes:
            print(note)
        print(f"Wrote {result.output} ({result.rows} rows x {result.columns} columns)")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from panpred import workflow

    if getattr(args, "task", "phenotype") == "growth":
        return _train_growth(args)

    outcome = workflow.train_model(
        metadata=args.metadata,
        drug=args.drug,
        input_model=args.input_model,
        model=args.model,
        genes=args.genes,
        structure=args.structure,
        curated=args.curated,
        test_size=args.test_size,
        cross_validate=args.cross_validate,
        calibrate=args.calibrate,
        output=args.output,
        notes=args.note or "",
        explain=args.explain,
        importance_method=args.importance,
        top_features=args.top,
        roary_csv=args.annotation,
        penalty_c=args.penalty,
        n_estimators=args.n_estimators,
        max_features=args.max_features,
        learning_rate=args.learning_rate,
        first_layer=args.first_layer,
        inter_layer=args.inter_layer,
        layers=args.layers,
        dropout=args.dropout,
    )

    payload: dict[str, Any] = {
        "model": outcome.bundle.summary(),
        "metrics": outcome.metrics,
        "bundle": str(outcome.bundle_path) if outcome.bundle_path else None,
        "notes": outcome.notes,
    }
    if outcome.report:
        payload["explanation"] = outcome.report
    _print(payload, args.json)

    if not args.json:
        for note in outcome.notes:
            print(note)
        print()
        print(f"{outcome.bundle.model} model for {outcome.bundle.drug} "
              f"({outcome.bundle.drug_name}), predictors: {outcome.bundle.space.input_model}")
        print(_format_metrics(outcome.metrics))
        if outcome.bundle_path:
            print(f"\nSaved model to {outcome.bundle_path}")
        if outcome.report:
            print()
            _print_explanation(outcome.report)
    return 0


def _train_growth(args: argparse.Namespace) -> int:
    """``panpred train --task growth``: one model for one growth condition."""
    from panpred import workflow
    from panpred.errors import InputError

    if not args.outcomes:
        raise InputError(
            "Growth training needs --outcomes, the table of growth measurements "
            "(the published one is SupplementalTableS1.csv)."
        )
    outcome = workflow.train_growth_model(
        outcomes=args.outcomes,
        assay=args.assay,
        drug=args.drug,
        level=args.concentration,
        genes=args.genes,
        resistome=args.resistome,
        model=args.model if args.model != "gb" else "gbr",
        named_genes_only=not args.keep_unnamed_clusters,
        min_prevalence=args.min_prevalence,
        test_size=args.test_size,
        cross_validate=args.cross_validate,
        output=args.output,
        notes=args.note or "",
        explain=args.explain,
        top_features=args.top,
        n_estimators=args.n_estimators,
        max_features=args.max_features,
        learning_rate=args.learning_rate,
        alpha=args.alpha,
    )
    payload: dict[str, Any] = {
        "model": outcome.bundle.summary(),
        "metrics": outcome.metrics,
        "bundle": str(outcome.bundle_path) if outcome.bundle_path else None,
        "notes": outcome.notes,
    }
    if outcome.report:
        payload["explanation"] = outcome.report
    _print(payload, args.json)

    if not args.json:
        for note in outcome.notes:
            print(note)
        print()
        print(f"{outcome.bundle.model} growth model: {outcome.bundle.describe()}")
        print(_format_growth_metrics(outcome.metrics))
        if outcome.bundle_path:
            print(f"\nSaved model to {outcome.bundle_path}")
        if outcome.report:
            print()
            _print_explanation(outcome.report)
    return 0


def _format_growth_metrics(metrics: dict[str, Any]) -> str:
    """Lay out regression metrics the way ``_format_metrics`` lays out the others."""
    lines = [
        f"  Spearman rho      {metrics.get('spearman')}   (how well it ranks isolates)",
        f"  Pearson r         {metrics.get('pearson')}",
        f"  MAE               {metrics.get('mae')}   (predicting the mean gives "
        f"{metrics.get('baseline_mae')})",
        f"  RMSE              {metrics.get('rmse')}",
        f"  R squared         {metrics.get('r2')}",
    ]
    interval = metrics.get("interval")
    if isinstance(interval, dict):
        lines.append(
            f"  90% interval      holds {interval.get('observed_coverage')} of held-out "
            f"isolates, median width {interval.get('median_width')}"
        )
    cv = metrics.get("cross_validation")
    if isinstance(cv, dict):
        lines.append(
            f"  {cv['folds']}-fold Spearman  {cv['spearman_mean']} +/- {cv['spearman_std']}"
        )
    return "\n".join(lines)


def cmd_predict(args: argparse.Namespace) -> int:
    from panpred import workflow
    from panpred.bundle import ModelBundle, default_model_dir, discover_models

    paths = list(args.model_file or [])
    if not paths:
        directory = args.model_dir or default_model_dir()
        paths = [str(p) for p in discover_models(directory)]
        if not paths:
            raise PanPredError(
                f"No model files found in {directory}. Train one with 'panpred train', "
                "or point at a bundle with --model-file."
            )
    bundles = [ModelBundle.load(p) for p in paths]
    bundles = _select_bundles(bundles, args)

    outcome = workflow.predict(
        bundles=bundles,
        features=args.features,
        fasta=args.fasta,
        panel=args.panel,
        structure=args.structure,
        year=args.year,
        k=args.kmer,
        threshold=args.threshold,
        identity=args.identity,
        qc_mode=args.qc,
        force=args.force,
        explain_samples_flag=args.explain,
        roary_csv=args.annotation,
        typing=args.typing,
    )

    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        outcome.table.to_csv(target, index=False)

    payload = {
        "predictions": outcome.table.to_dict(orient="records"),
        "feature_reports": outcome.reports,
        "assemblies": outcome.assemblies,
        "qc": outcome.qc,
        "skipped": outcome.skipped,
        "typing": outcome.typing,
        "notes": outcome.notes,
    }

    if outcome.explanations:
        payload["sample_explanations"] = outcome.explanations
    _print(payload, args.json)
    if outcome.typing and not args.json:
        for sample, typed in outcome.typing.items():
            print(f"\nTyping - {sample}")
            print(f"       species              {typed['species']['species']}")
            cc = typed["mlst"].get("clonal_complex") or ""
            print(f"       sequence type        {typed['mlst']['label']}{f' ({cc})' if cc else ''}")
            print(f"       phylo-group          {typed['phylogroup']['phylogroup']}  ({typed['phylogroup_means']})")
            print(f"       resistance genes     {len(typed['resistance_genes'])} found")
            print(f"       virulence genes      {len(typed['virulence_genes'])} found")

    if not args.json:
        for note in outcome.notes:
            print(note)
        if outcome.skipped:
            print("\nSkipped by QC:")
            for name, why in outcome.skipped.items():
                print(f"  {name}: {why}")
        print()
        print(_format_predictions(outcome.table))
        if outcome.explanations:
            print("\nInfluential genes found in each genome:")
            for sample, entries in outcome.explanations.items():
                print(f"  {sample}:")
                for entry in entries[:10]:
                    flag = " [canonical AMR]" if entry.get("canonical_resistance_gene") else ""
                    product = f" - {entry['product']}" if entry.get("product") else ""
                    print(f"    {entry['gene']}{flag}{product}")
        if args.output:
            print(f"\nWrote {args.output}")
    return 0


#: Columns shown for each kind of prediction, in the order they read best.
_PHENOTYPE_COLUMNS = (
    "sample",
    "antibiotic",
    "prediction",
    "probability_resistant",
    "probability_low",
    "probability_high",
    "confidence",
    "feature_coverage",
)
_GROWTH_COLUMNS = (
    "sample",
    "antibiotic",
    "concentration",
    "assay_label",
    "prediction",
    "prediction_low",
    "prediction_high",
    "percentile",
    "confidence",
    "feature_coverage",
)


def _select_bundles(bundles: list, args: argparse.Namespace) -> list:
    """Narrow the models by the filters given on the command line.

    ``--task`` picks resistance models or growth models, ``--drug`` an
    antimicrobial, and ``--assay``/``--concentration`` one growth measurement.
    With no filters every model found is used, which is what makes
    ``panpred predict --fasta genome.fa`` answer everything at once.
    """
    task = getattr(args, "task", None)
    if task and task != "all":
        wanted_task = "regression" if task == "growth" else "classification"
        bundles = [b for b in bundles if b.task == wanted_task]
        if not bundles:
            raise PanPredError(
                f"None of the models found are {task} models. "
                f"'panpred info' lists what is installed."
            )
    if getattr(args, "drug", None):
        wanted = {d.strip().upper() for d in args.drug.split(",")}
        narrowed = [b for b in bundles if b.drug.upper() in wanted]
        if not narrowed:
            raise PanPredError(f"None of the models cover {', '.join(sorted(wanted))}.")
        bundles = narrowed
    if getattr(args, "assay", None):
        from panpred.growth import resolve_assay

        assay = resolve_assay(args.assay)
        narrowed = [b for b in bundles if not b.is_regression or b.assay == assay]
        if not narrowed:
            raise PanPredError(f"No growth model measures {assay}.")
        bundles = narrowed
    if getattr(args, "concentration", None):
        level = str(args.concentration).strip().lower()
        narrowed = [b for b in bundles if not b.is_regression or b.level == level]
        if not narrowed:
            raise PanPredError(
                f"No growth model was trained at the {level} concentration."
            )
        bundles = narrowed
    return bundles


def _format_predictions(table) -> str:
    """Lay out the predictions, keeping the two kinds of answer apart.

    A resistance model answers with a label and a growth model with a number, so
    putting them in one table would stack "R" on top of "1.28" in the same
    column. They are printed as separate blocks instead.
    """
    if "task" not in table.columns:
        columns = [c for c in _PHENOTYPE_COLUMNS if c in table.columns]
        return table[columns].to_string(index=False)

    blocks = []
    for task, heading, wanted in (
        ("phenotype", "Resistance (susceptible or resistant)", _PHENOTYPE_COLUMNS),
        ("growth", "Growth under sub-inhibitory concentrations", _GROWTH_COLUMNS),
    ):
        part = table[table["task"] == task]
        if part.empty:
            continue
        columns = [c for c in wanted if c in part.columns]
        body = part[columns].dropna(axis=1, how="all").to_string(index=False)
        if len(table["task"].unique()) > 1:
            blocks.append(f"{heading}\n{body}")
        else:
            blocks.append(body)
    if not blocks:
        return "(no predictions)"
    return "\n\n".join(blocks)


def cmd_explain(args: argparse.Namespace) -> int:
    from panpred import workflow
    from panpred.bundle import ModelBundle

    bundle = ModelBundle.load(args.model_file)
    report = workflow.explain_model(
        bundle=bundle,
        metadata=args.metadata,
        genes=args.genes,
        structure=args.structure,
        curated=args.curated,
        top=args.top,
        importance_method=args.importance,
        roary_csv=args.annotation,
        lineage_cutoff=args.lineage_cutoff,
    )
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2, default=str))
    _print(report, args.json)
    if not args.json:
        _print_explanation(report)
        if args.output:
            print(f"\nWrote {args.output}")
    return 0


def _print_explanation(report: dict) -> None:
    print(f"Predictive features for {report.get('drug', '?')} "
          f"({DRUG_NAMES.get(str(report.get('drug', '')).upper(), '')})")
    print(f"Importance method: {report.get('importance_method')}")
    summary = report.get("summary", {})
    if summary:
        print(
            f"  {summary.get('top_features', 0)} features shown, "
            f"{summary.get('canonical_resistance_genes', 0)} are canonical resistance genes, "
            f"{summary.get('lineage_markers', 0)} look like lineage markers, "
            f"{summary.get('linkage_groups', 0)} linkage groups."
        )
    print()
    header = f"{'rank':>4}  {'gene':<22} {'import.':>8}  {'R/S prev.':>12}  {'lnk':>3}  flags"
    print(header)
    print("-" * len(header))
    for entry in report.get("features", []):
        prevalence = ""
        if "prevalence_resistant" in entry:
            prevalence = f"{entry['prevalence_resistant']:.2f}/{entry.get('prevalence_susceptible', 0):.2f}"
        flags = []
        if entry.get("canonical_resistance_gene"):
            flags.append("AMR")
        if entry.get("lineage_marker"):
            flags.append(f"lineage:{entry.get('top_lineage', '?')}")
        if entry.get("direction"):
            flags.append(entry["direction"].replace("towards ", "->"))
        if entry.get("family"):
            flags.append(entry["family"])
        print(
            f"{entry.get('rank', 0):>4}  {str(entry['feature'])[:22]:<22} "
            f"{entry.get('importance', 0):>8.4f}  {prevalence:>12}  "
            f"{entry.get('linkage_group', 0):>3}  {', '.join(flags)}"
        )
    groups = report.get("linkage", {}).get("groups", {})
    if groups:
        print("\nLinkage groups (presence/absence correlated above "
              f"{report['linkage']['threshold']}):")
        for number, members in sorted(groups.items(), key=lambda kv: int(kv[0])):
            print(f"  group {number}: {', '.join(members[:12])}"
                  + (" ..." if len(members) > 12 else ""))
    lineage = report.get("lineage_resistance", [])
    if lineage:
        print("\nResistance rate by lineage (largest first):")
        for row in lineage[:10]:
            print(
                f"  lineage {row['lineage']:<10} n={row['n_isolates']:<5} "
                f"resistant {row['resistance_rate']:.0%}"
            )
    for note in report.get("notes", []):
        print(f"note: {note}")


def cmd_qc(args: argparse.Namespace) -> int:
    from panpred import qc as qc_module
    from panpred.genecalling import parse_fasta

    reports = []
    for path in args.fasta:
        records = parse_fasta(path)
        reports.append(
            qc_module.check_assembly(records, sample=Path(path).name, species=not args.no_species)
        )

    payload = {"status": qc_module.merge(reports).value, "reports": [r.to_dict() for r in reports]}
    _print(payload, args.json)
    if not args.json:
        for report in reports:
            print(f"\n{report.sample}  [{report.status.value.upper()}]")
            for key, value in report.statistics.items():
                print(f"  {key:<16} {value}")
            for check in report.checks:
                marker = {"pass": "ok  ", "warn": "WARN", "fail": "FAIL"}[check.status.value]
                print(f"  {marker} {check.name:<20} {check.message}")
    return 1 if qc_module.merge(reports).value == "fail" else 0


def _format_typing(result, *, limit: int) -> list[str]:
    """The human-readable block for one typed assembly."""
    from panpred.straintyping import describe_phylogroup

    lines: list[str] = []
    species = result.species
    mark = "ok  " if species.is_ecoli else "FAIL"
    lines.append(f"  {mark} species              {species.species}")
    for reason in species.evidence:
        lines.append(f"         + {reason}")
    for reason in species.against:
        lines.append(f"         - {reason}")

    mlst = result.mlst
    detail = f" ({mlst.clonal_complex})" if mlst.clonal_complex else ""
    lines.append(f"       sequence type        {mlst.label}{detail}")
    lines.append(f"       profile              {mlst.profile}  [{', '.join(mlst.loci[i].locus for i in range(len(mlst.loci)))}]")
    if mlst.note:
        lines.append(f"         note: {mlst.note}")

    group = result.phylogroup
    lines.append(f"       phylo-group          {group.group}  ({describe_phylogroup(group.group)})")
    lines.append(f"       quadruplex           {group.profile}  [arpA, chuA, yjaA, TspE4.C2]")

    for label, hits in (("resistance genes", result.resistance), ("virulence genes", result.virulence)):
        lines.append(f"       {label:<20} {len(hits)} found")
        for hit in hits[:limit]:
            category = f"  [{hit.category}]" if hit.category else ""
            lines.append(f"         {hit.gene:<34} {hit.identity:.3f} identity{category}")
        if len(hits) > limit:
            lines.append(f"         ... and {len(hits) - limit} more (--json for all)")
    return lines


def cmd_type(args: argparse.Namespace) -> int:
    from panpred.genecalling import parse_fasta
    from panpred.straintyping import type_assembly

    results = []
    for path in args.fasta:
        if not args.quiet and not args.json:
            print(f"Typing {Path(path).name} ...", flush=True)
        results.append(
            type_assembly(
                parse_fasta(path),
                sample=Path(path).name,
                identity=args.identity,
                genes=not args.no_genes,
            )
        )

    _print({"results": [r.to_dict() for r in results]}, args.json)
    if not args.json:
        for result in results:
            print(f"\n{result.sample}")
            for line in _format_typing(result, limit=args.max_genes):
                print(line)
    return 0 if all(r.species.is_ecoli for r in results) else 1


def cmd_panel(args: argparse.Namespace) -> int:
    from panpred.bundle import ModelBundle, default_model_dir, discover_models
    from panpred.panel import build

    keep: set[str] | None = None
    matched_against = None
    if not args.all_clusters:
        # Restrict to the clusters the models actually use: the published
        # sequences include the core genome, which no model predicts from.
        paths = [Path(p) for p in (args.model_file or [])]
        if not paths:
            paths = discover_models(args.model_dir or default_model_dir())
        columns: set[str] = set()
        for path in paths:
            try:
                columns.update(ModelBundle.load(path).space.gene_columns)
            except PanPredError as exc:
                print(f"note: skipping {Path(path).name}: {exc}", file=sys.stderr)
        if columns:
            keep = columns
            matched_against = len(paths)

    result = build(args.source, args.output, keep=keep)
    payload = result.summary()
    if keep is not None:
        payload["model_clusters"] = len(keep)
        payload["covered"] = round(result.clusters / len(keep), 4) if keep else None
        payload["models_read"] = matched_against
    _print(payload, args.json)
    if not args.json:
        print(f"Wrote {result.path}")
        print(f"  {result.clusters} cluster representatives from {result.sources} files")
        if result.skipped_empty:
            print(f"  {result.skipped_empty} cluster(s) held no sequence and were skipped")
        if keep is not None:
            missing = len(keep) - result.clusters
            print(f"  covers {result.clusters} of {len(keep)} clusters the models use", end="")
            print(f" ({missing} not in the source)" if missing else "")
            if result.clusters < 0.5 * len(keep):
                print(
                    "  warning: less than half the model's clusters were found. Is this "
                    "the pan-genome the models were trained on?",
                    file=sys.stderr,
                )
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from panpred.annotate import catalogue_size
    from panpred.bundle import ModelBundle, default_model_dir, discover_models
    from panpred.explain import shap_available
    from panpred.features import INPUT_MODELS, describe_input_model
    from panpred.growth import ASSAYS, CONCENTRATIONS, GROWTH_DRUG_NAMES
    from panpred.models import MODELS, REGRESSORS

    paths = list(args.model_file or [])
    if not paths:
        paths = [str(p) for p in discover_models(args.model_dir or default_model_dir())]
    bundles = [ModelBundle.load(p) for p in paths]

    payload = {
        "panpred_version": __version__,
        "python": sys.version.split()[0],
        "model_directory": str(args.model_dir or default_model_dir()),
        "models": [b.summary() for b in bundles],
        "available_algorithms": {k: v.label for k, v in MODELS.items()},
        "available_regressors": {k: v.label for k, v in REGRESSORS.items()},
        "input_models": {k: describe_input_model(k) for k in INPUT_MODELS},
        "antibiotics": DRUG_NAMES,
        "growth_antibiotics": GROWTH_DRUG_NAMES,
        "growth_concentrations": {k: list(v) for k, v in CONCENTRATIONS.items()},
        "growth_assays": {k: v["label"] for k, v in ASSAYS.items()},
        "amr_catalogue_genes": catalogue_size(),
        "shap_available": shap_available(),
    }
    _print(payload, args.json)
    if not args.json:
        print(f"PanPred {__version__} (Python {sys.version.split()[0]})")
        print(f"AMR catalogue: {catalogue_size()} canonical resistance genes")
        print(f"SHAP explanations: {'available' if shap_available() else 'not installed'}")
        print(f"Model directory: {args.model_dir or default_model_dir()}")
        if not bundles:
            print("No trained models found. Train one with 'panpred train'.")
        phenotype = [(b, p) for b, p in zip(bundles, paths) if not b.is_regression]
        growth_models = [(b, p) for b, p in zip(bundles, paths) if b.is_regression]
        if phenotype:
            print(f"\nResistance models ({len(phenotype)}):")
        for bundle, path in phenotype:
            summary = bundle.summary()
            print(
                f"\n  {Path(path).name}\n"
                f"    antibiotic   {summary['drug']} ({summary['drug_name']})\n"
                f"    algorithm    {summary['model']}, predictors {summary['input_model']}\n"
                f"    features     {summary['n_features']:,}\n"
                f"    accuracy     {summary['accuracy']}\n"
                f"    trained      {summary['created']} with PanPred {summary['panpred_version']}"
            )
        if growth_models:
            print(f"\nGrowth models ({len(growth_models)}):")
            print("  sub-inhibitory growth, from Benkwitz-Bedford et al. 2021")
        for bundle, path in growth_models:
            summary = bundle.summary()
            print(
                f"\n  {Path(path).name}\n"
                f"    predicts     {summary['describes']}\n"
                f"    algorithm    {summary['model']}, predictors {summary['input_model']}\n"
                f"    features     {summary['n_features']:,}\n"
                f"    Spearman     {summary['spearman']}\n"
                f"    trained      {summary['created']} with PanPred {summary['panpred_version']}"
            )
        print("\nAlgorithms for resistance (--task phenotype):")
        for key, spec in MODELS.items():
            print(f"  {key:<5} {spec.label} - {spec.description}")
        print("\nAlgorithms for growth (--task growth):")
        for key, spec in REGRESSORS.items():
            print(f"  {key:<5} {spec.label} - {spec.description}")
        print("\nPredictor sets:")
        for key in INPUT_MODELS:
            print(f"  {key:<4} {describe_input_model(key)}")
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    from panpred.gui import launch

    return launch(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        model_dir=args.model_dir,
        panel=args.panel,
        native=not args.no_native,
    )


# --------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panpred",
        description=(
            "Predict antibiotic resistance in Escherichia coli from pan-genome data "
            "(Moradigaravand et al., PLoS Comput Biol 2018)."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"PanPred {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # ---- preprocess
    pre = subparsers.add_parser(
        "preprocess",
        help="turn Roary output into training tables",
        description="Build the tables the models train on, from Roary output.",
    )
    pre.add_argument(
        "action",
        choices=("create", "encode", "dedup"),
        help="create: join metadata/genes/structure into a training table; "
        "encode: integer-encode a population structure table; "
        "dedup: reduce a Roary Rtab to unique accessory gene patterns",
    )
    pre.add_argument("-m", "--metadata", help="isolate metadata CSV")
    pre.add_argument("-g", "--genes", help="gene presence/absence table")
    pre.add_argument("-s", "--structure", help="population structure table")
    pre.add_argument("-r", "--rtab", help="Roary gene_presence_absence.Rtab")
    pre.add_argument(
        "-a",
        "--gene-presence-absence",
        help="Roary gene_presence_absence.csv (used by dedup to drop non-unique names)",
    )
    pre.add_argument("-d", "--drug", help="antibiotic code (e.g. CIP) or column number")
    pre.add_argument(
        "-i",
        "--input-model",
        default="G",
        help="predictor set: G, GY, GS, GYS, S or SY (default: G)",
    )
    pre.add_argument("-o", "--output", help="output file (default: beside the input)")
    _add_common(pre)
    pre.set_defaults(func=cmd_preprocess)

    # ---- train
    train = subparsers.add_parser(
        "train",
        help="fit a model and save it for later prediction",
        description="Fit one model for one antibiotic and save it as a .panpred bundle.",
    )
    train.add_argument(
        "--task",
        default="phenotype",
        choices=("phenotype", "growth"),
        help=(
            "phenotype: resistant or susceptible at a clinical breakpoint (default). "
            "growth: how well isolates grow under a sub-inhibitory concentration."
        ),
    )
    train.add_argument("-m", "--metadata", help="isolate metadata CSV")
    train.add_argument("-g", "--genes", help="gene presence/absence table")
    train.add_argument("-s", "--structure", help="population structure table")
    train.add_argument("-c", "--curated", help="a table already built by 'preprocess create'")
    train.add_argument("-d", "--drug", default="CIP", help="antibiotic code (default: CIP)")
    train.add_argument("-i", "--input-model", default="G", help="predictor set (default: G)")
    train.add_argument(
        "--model", default="gb", help="lr, rf, gb or dl (default: gb, the paper's best)"
    )
    train.add_argument(
        "-r",
        "--test-size",
        type=float,
        default=0.3,
        dest="test_size",
        help="held-out fraction (default: 0.3)",
    )
    train.add_argument(
        "--cross-validate",
        type=int,
        default=0,
        metavar="K",
        help="also report K-fold cross-validated accuracy",
    )
    train.add_argument(
        "--calibrate",
        default="sigmoid",
        choices=("sigmoid", "isotonic", "none"),
        help="probability calibration method (default: sigmoid)",
    )
    train.add_argument("-o", "--output", help="output bundle path or directory")
    train.add_argument("--note", help="free-text note stored in the bundle")
    train.add_argument(
        "--explain", action="store_true", help="also report the most predictive genes"
    )
    train.add_argument(
        "--importance",
        default="auto",
        choices=("auto", "shap", "permutation", "builtin"),
        help="how to rank features when --explain is given (default: auto)",
    )
    train.add_argument("--top", type=int, default=25, help="features to report (default: 25)")
    train.add_argument(
        "--annotation", help="Roary gene_presence_absence.csv, for gene product annotation"
    )
    train.add_argument("-p", "--penalty", type=float, help="logistic regression C (lr only)")
    train.add_argument("--n-estimators", type=int, help="trees or boosting rounds (rf, gb)")
    train.add_argument("--max-features", help="features per split (rf, gb)")
    train.add_argument("--learning-rate", type=float, help="shrinkage (gb only)")
    train.add_argument("--first-layer", type=int, help="first layer width (dl only)")
    train.add_argument("--inter-layer", type=int, help="hidden layer width (dl only)")
    train.add_argument("--layers", type=int, help="number of layers (dl only)")
    train.add_argument("--dropout", type=float, help="dropout rate (dl only)")
    growth_group = train.add_argument_group(
        "growth models (--task growth)",
        "Predict growth under a sub-inhibitory concentration instead of S/R.",
    )
    growth_group.add_argument(
        "--outcomes", help="table of growth measurements (SupplementalTableS1.csv)"
    )
    growth_group.add_argument(
        "--assay",
        default="yield",
        help="yield (growth yield) or doubling (doubling time) (default: yield)",
    )
    growth_group.add_argument(
        "--concentration",
        help="low, medium or high, or the concentration in ug/ml",
    )
    growth_group.add_argument(
        "--resistome", help="ARIBA resistance-gene table, in place of --genes"
    )
    growth_group.add_argument(
        "--min-prevalence",
        type=int,
        default=5,
        dest="min_prevalence",
        help="drop genes present in fewer isolates than this (default: 5)",
    )
    growth_group.add_argument(
        "--keep-unnamed-clusters",
        action="store_true",
        dest="keep_unnamed_clusters",
        help=(
            "keep group_NNNNN clusters; their numbering belongs to one Roary run, "
            "so the model will not transfer to another collection"
        ),
    )
    growth_group.add_argument("--alpha", type=float, help="penalty (lasso, ridge only)")
    _add_common(train)
    train.set_defaults(func=cmd_train)

    # ---- predict
    predict = subparsers.add_parser(
        "predict",
        help="predict resistance for new genomes",
        description="Predict S/R for one or more genomes with saved models.",
    )
    predict.add_argument(
        "-f", "--fasta", nargs="+", help="assembly FASTA file(s), optionally gzipped"
    )
    predict.add_argument(
        "--panel",
        help="reference panel of gene cluster sequences (Roary's pan_genome_reference.fa), "
        "required with --fasta",
    )
    predict.add_argument(
        "--features", help="a ready-made gene presence/absence table instead of FASTA"
    )
    predict.add_argument("-s", "--structure", help="population structure table, if the model uses it")
    predict.add_argument("--year", type=float, help="year of isolation, if the model uses it")
    predict.add_argument(
        "--model-file", nargs="+", help="one or more .panpred bundles to predict with"
    )
    predict.add_argument("--model-dir", help="directory of bundles (default: PanPred's model dir)")
    predict.add_argument("-d", "--drug", help="restrict to these antibiotics, comma separated")
    predict.add_argument(
        "--task",
        default="all",
        choices=("all", "phenotype", "growth"),
        help=(
            "which question to answer: phenotype (resistant/susceptible), growth "
            "(growth under a sub-inhibitory concentration), or all (default)"
        ),
    )
    predict.add_argument(
        "--assay", help="growth models only: yield or doubling"
    )
    predict.add_argument(
        "--concentration", help="growth models only: low, medium or high"
    )
    predict.add_argument(
        "-k", "--kmer", type=int, default=31, help="k-mer length for gene calling (default: 31)"
    )
    predict.add_argument(
        "--identity",
        type=float,
        default=0.95,
        help="nucleotide identity needed to call a gene cluster present "
        "(default: 0.95)",
    )
    predict.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        help="cut on raw k-mer containment instead of identity, as versions "
        "before 1.3 did",
    )
    predict.add_argument(
        "--qc",
        default="normal",
        choices=("normal", "strict", "off"),
        help="quality control strictness (default: normal)",
    )
    predict.add_argument(
        "--force", action="store_true", help="predict even for samples that fail QC"
    )
    predict.add_argument(
        "--explain", action="store_true", help="list influential genes found in each genome"
    )
    predict.add_argument("--annotation", help="Roary gene_presence_absence.csv for annotation")
    predict.add_argument("-o", "--output", help="write predictions to this CSV")
    _add_common(predict)
    predict.add_argument(
        "--typing",
        action="store_true",
        help="also type each assembly: sequence type, phylo-group, CARD and "
        "virulence genes (FASTA input only)",
    )
    predict.set_defaults(func=cmd_predict)

    # ---- explain
    explain = subparsers.add_parser(
        "explain",
        help="report the genes a model relies on",
        description=(
            "Rank the features a saved model relies on, annotate them, group linked "
            "clusters and test each one for association with the population structure."
        ),
    )
    explain.add_argument("--model-file", required=True, help=".panpred bundle to explain")
    explain.add_argument("-m", "--metadata", help="the metadata used for training")
    explain.add_argument("-g", "--genes", help="the gene table used for training")
    explain.add_argument("-s", "--structure", help="population structure table, for lineages")
    explain.add_argument("-c", "--curated", help="curated training table, instead of the above")
    explain.add_argument("--top", type=int, default=25, help="features to report (default: 25)")
    explain.add_argument(
        "--importance",
        default="auto",
        choices=("auto", "shap", "permutation", "builtin"),
        help="importance method (default: auto, prefers SHAP)",
    )
    explain.add_argument(
        "--lineage-cutoff", help="population structure column to treat as the lineage"
    )
    explain.add_argument("--annotation", help="Roary gene_presence_absence.csv for gene products")
    explain.add_argument("-o", "--output", help="write the full report as JSON")
    _add_common(explain)
    explain.set_defaults(func=cmd_explain)

    # ---- qc
    qc = subparsers.add_parser(
        "qc",
        help="check assemblies before predicting",
        description="Run PanPred's assembly quality checks and report what they found.",
    )
    qc.add_argument("fasta", nargs="+", help="assembly FASTA file(s)")
    qc.add_argument(
        "--no-species",
        action="store_true",
        help="skip the E. coli confirmation, which types the MLST loci and takes "
        "a few seconds per assembly",
    )
    _add_common(qc)
    qc.set_defaults(func=cmd_qc)

    # ---- type
    typing = subparsers.add_parser(
        "type",
        help="species, sequence type, phylo-group and gene profiles from an assembly",
        description=(
            "Type an assembly: confirm it is Escherichia coli, call its MLST sequence "
            "type and Clermont phylo-group, and screen it against CARD and the VFDB "
            "E. coli virulence set. Everything needed ships with PanPred."
        ),
    )
    typing.add_argument("fasta", nargs="+", help="assembly FASTA file(s)")
    typing.add_argument(
        "--identity",
        type=float,
        default=0.95,
        help="nucleotide identity at which a CARD or virulence gene is called present "
        "(default 0.95)",
    )
    typing.add_argument(
        "--no-genes",
        action="store_true",
        help="skip the CARD and virulence screens; species, ST and phylo-group only",
    )
    typing.add_argument(
        "--max-genes",
        type=int,
        default=15,
        help="how many genes of each kind to print (default 15; --json prints all)",
    )
    _add_common(typing)
    typing.set_defaults(func=cmd_type)

    # ---- panel
    panel = subparsers.add_parser(
        "panel",
        help="build a reference panel from Roary's per-cluster sequences",
        description=(
            "Turn Roary's pan_genome_sequences (a directory, or the .zip published "
            "with a study) into the pan_genome_reference.fa that predicting from an "
            "assembly needs. One representative per cluster, alignment gaps removed."
        ),
    )
    panel.add_argument(
        "source",
        help="pan_genome_sequences directory, or a .zip of one",
    )
    panel.add_argument(
        "-o", "--output", default="pan_genome_reference.fa", help="panel to write"
    )
    panel.add_argument("--model-file", nargs="+", help="restrict to these models' clusters")
    panel.add_argument("--model-dir", help="restrict to the clusters of models in here")
    panel.add_argument(
        "--all-clusters",
        action="store_true",
        help="keep every cluster, not only the ones the models use",
    )
    _add_common(panel)
    panel.set_defaults(func=cmd_panel)

    # ---- info
    info = subparsers.add_parser(
        "info", help="describe saved models and this installation"
    )
    info.add_argument("--model-file", nargs="+", help="describe these bundles")
    info.add_argument("--model-dir", help="describe every bundle in this directory")
    _add_common(info)
    info.set_defaults(func=cmd_info)

    # ---- gui
    gui = subparsers.add_parser(
        "gui",
        help="start the graphical interface",
        description="Start PanPred's local web interface for uploading sequences.",
    )
    gui.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    gui.add_argument("--port", type=int, default=8711, help="port (default: 8711)")
    gui.add_argument("--model-dir", help="directory of .panpred bundles to offer")
    gui.add_argument("--panel", help="default reference panel for FASTA input")
    gui.add_argument("--no-browser", action="store_true", help="do not open a browser")
    gui.add_argument(
        "--no-native", action="store_true", help="always use the system browser, never a native window"
    )
    _add_common(gui)
    gui.set_defaults(func=cmd_gui)

    return parser


#: PanPred 0.1 command names, mapped onto the new CLI.
_LEGACY = {
    "predict_LR": ("train", "--model", "lr"),
    "predict_RF": ("train", "--model", "rf"),
    "predict_GB": ("train", "--model", "gb"),
    "predict_DL": ("train", "--model", "dl"),
}


def _translate_legacy(argv: list[str]) -> list[str]:
    """Rewrite a PanPred 0.1 invocation, telling the user what changed."""
    if not argv or argv[0] not in _LEGACY:
        return argv
    replacement = list(_LEGACY[argv[0]])
    print(
        f"note: '{argv[0]}' is the PanPred 0.1 spelling; it now means "
        f"'panpred {' '.join(replacement)}'. See 'panpred --help'.",
        file=sys.stderr,
    )
    rest = []
    for token in argv[1:]:
        rest.append({"-i": "-g", "-p": "--path-ignored"}.get(token, token))
    return replacement + rest


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = _translate_legacy(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    if getattr(args, "quiet", False):
        os.environ["PANPRED_QUIET"] = "1"
    try:
        return int(args.func(args) or 0)
    except PanPredError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
