"""End-to-end tests: train, save, reload, predict, explain."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from panpred import data, workflow
from panpred.bundle import ModelBundle
from panpred.errors import InputError
from panpred.features import FeatureSpace, align_features, build_matrix
from panpred.models import MODELS, train


# ------------------------------------------------------------------- data
def test_resolve_drug_by_name_and_index(collection):
    metadata = collection["metadata"]
    assert data.resolve_drug(metadata, "CIP") == "CIP"
    assert data.resolve_drug(metadata, "cip") == "CIP"
    # PanPred 0.1 addressed drugs by position; that still works.
    assert data.resolve_drug(metadata, "0") == "CIP"
    with pytest.raises(InputError, match="Unknown antibiotic"):
        data.resolve_drug(metadata, "VAN")


def test_phenotype_series_drops_untested(collection, tmp_path):
    metadata = collection["metadata"].copy()
    metadata.loc[metadata.index[:10], "CIP"] = ""
    path = tmp_path / "meta.csv"
    metadata.to_csv(path)
    labels = data.phenotype_series(data.read_metadata(path), "CIP")
    assert len(labels) == len(metadata) - 10
    assert set(labels.unique()) <= {0, 1}


def test_gene_table_transposes_roary_layout(collection, tmp_path):
    """A gene-major Rtab is recognised and turned into isolates x genes."""
    path = tmp_path / "genes.Rtab"
    collection["genes"].transpose().to_csv(path, sep="\t")
    frame = data.read_gene_table(path)
    assert frame.shape == collection["genes"].shape
    assert "blaTEM" in frame.columns


# --------------------------------------------------------------- features
def test_build_matrix_inner_joins_on_isolates(collection):
    labels = data.phenotype_series(collection["metadata"], "CIP")
    matrix = build_matrix(
        input_model="GYS",
        labels=labels,
        genes=collection["genes"],
        structure=data.label_encode(collection["structure"]),
        year=data.read_year(collection["metadata"]),
    )
    assert len(matrix.y) == len(labels)
    assert matrix.X.shape[1] == collection["genes"].shape[1] + collection["structure"].shape[1] + 1
    assert list(matrix.X.columns)[0] == "Year"


def test_align_features_fills_absent_genes_with_zero():
    space = FeatureSpace(input_model="G", gene_columns=("a", "b", "c"))
    supplied = pd.DataFrame({"a": [1], "z": [1]}, index=["s1"])
    aligned, report = align_features(space, genes=supplied)
    assert list(aligned.columns) == ["a", "b", "c"]
    assert aligned.loc["s1", "b"] == 0
    assert report.matched == 1
    assert report.missing == 2
    assert report.extra == 1
    assert report.coverage == pytest.approx(1 / 3)


def test_unknown_input_model_is_rejected(collection):
    labels = data.phenotype_series(collection["metadata"], "CIP")
    with pytest.raises(InputError, match="Unknown input model"):
        build_matrix(input_model="XY", labels=labels, genes=collection["genes"])


# ------------------------------------------------------------------ train
@pytest.fixture()
def trained(collection_files, tmp_path):
    return workflow.train_model(
        metadata=collection_files["metadata"],
        genes=collection_files["genes"],
        drug="CIP",
        input_model="G",
        model="rf",
        n_estimators=40,
        test_size=0.3,
        output=tmp_path / "model",
    )


def test_training_learns_the_signal(trained):
    # The phenotype is driven by two genes with 5% label noise, so anything
    # that has actually learned beats 0.8.
    assert trained.metrics["accuracy"] > 0.8
    assert trained.metrics["balanced_accuracy"] > 0.75
    assert trained.metrics["calibration"] == "sigmoid"
    assert 0.0 <= trained.metrics["calibration_error"] <= 1.0


def test_bundle_round_trip(trained):
    assert trained.bundle_path is not None
    assert trained.bundle_path.suffix == ".panpred"
    reloaded = ModelBundle.load(trained.bundle_path)
    assert reloaded.drug == "CIP"
    assert reloaded.space.columns == trained.bundle.space.columns
    assert reloaded.summary()["n_features"] == len(trained.bundle.space.columns)


def test_prediction_reports_uncertainty(trained, collection):
    genes = collection["genes"].iloc[:5]
    frame, report = trained.bundle.predict(genes=genes)
    assert list(frame["prediction"].unique()) != []
    assert set(frame["prediction"]) <= {"R", "S"}
    assert (frame["probability_low"] <= frame["probability_resistant"]).all()
    assert (frame["probability_resistant"] <= frame["probability_high"]).all()
    assert frame["confidence"].notna().all()
    assert report.coverage == 1.0


def test_prediction_flags_low_coverage(trained):
    """A sample supplying almost none of the model's genes is not trusted."""
    partial = pd.DataFrame({"blaTEM": [1]}, index=["mystery"])
    frame, report = trained.bundle.predict(genes=partial)
    assert report.coverage < 0.5
    assert frame.loc["mystery", "confidence"].startswith("unreliable")
    assert bool(frame.loc["mystery", "report_call"]) is False


def test_single_class_phenotype_is_refused(collection_files, collection, tmp_path):
    metadata = collection["metadata"].copy()
    metadata["CIP"] = "S"
    path = tmp_path / "flat.csv"
    metadata.to_csv(path)
    with pytest.raises(InputError, match="nothing to learn"):
        workflow.train_model(
            metadata=path,
            genes=collection_files["genes"],
            drug="CIP",
            input_model="G",
            model="rf",
            n_estimators=10,
            output=None,
        )


# ---------------------------------------------------------------- explain
def test_explain_reports_the_real_drivers(collection_files, trained):
    report = workflow.explain_model(
        bundle=trained.bundle,
        metadata=collection_files["metadata"],
        genes=collection_files["genes"],
        structure=collection_files["structure"],
        top=10,
        importance_method="builtin",
    )
    features = [entry["feature"] for entry in report["features"]]
    assert "blaTEM" in features or "group_0" in features
    assert "dfrA" in features

    by_name = {entry["feature"]: entry for entry in report["features"]}
    # blaTEM is in the bundled AMR catalogue, so it must be flagged as canonical.
    if "blaTEM" in by_name:
        assert by_name["blaTEM"]["canonical_resistance_gene"] is True
        assert "beta-lactam" in by_name["blaTEM"]["family"]

    # group_0 was built as a perfect copy of blaTEM, so the two must land in the
    # same linkage group.
    if "blaTEM" in by_name and "group_0" in by_name:
        assert by_name["blaTEM"]["linkage_group"] == by_name["group_0"]["linkage_group"]
        assert by_name["blaTEM"]["linkage_group"] != 0

    assert report["summary"]["canonical_resistance_genes"] >= 1
    assert report["lineage_resistance"]
    json.dumps(report, default=str)  # the report must survive serialisation


def test_lineage_markers_are_identified(collection, trained, collection_files):
    report = workflow.explain_model(
        bundle=trained.bundle,
        metadata=collection_files["metadata"],
        genes=collection_files["genes"],
        structure=collection_files["structure"],
        top=10,
        importance_method="builtin",
        lineage_cutoff="cutoff_2",
    )
    entries = {e["feature"]: e for e in report["features"]}
    # The resistance genes were seeded into lineage A only.
    marked = [e for e in entries.values() if e.get("lineage_marker")]
    assert marked, "no feature was flagged as lineage-associated"
    assert report["lineage_column"] == "cutoff_2"


@pytest.mark.parametrize("algorithm", sorted(MODELS))
def test_every_algorithm_trains_and_predicts(collection, algorithm):
    """Each algorithm PanPred offers must actually fit on the version of
    scikit-learn that is installed.

    Nothing exercised ``lr`` before, and scikit-learn 1.10 removed
    ``penalty`` and ``n_jobs`` from LogisticRegression, so ``panpred train
    --model lr`` raised a TypeError while every test still passed.
    """
    matrix = build_matrix(
        input_model="G",
        labels=data.phenotype_series(collection["metadata"], "CIP"),
        genes=collection["genes"],
    )
    params = {"n_estimators": 20} if algorithm in ("rf", "gb") else {}
    result = train(matrix.X, matrix.y, model=algorithm, test_size=0.3, **params)
    probabilities = result.pipeline.predict_proba(matrix.X.to_numpy(dtype="float32"))[:, 1]
    assert result.metrics["accuracy"] > 0.5
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
