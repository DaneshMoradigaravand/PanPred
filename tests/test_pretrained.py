"""The models that ship with PanPred.

These are what make the application useful without training anything, so they
are checked like code: every file the manifest promises exists, loads, and
predicts, and none of them is a model that only ever answers "susceptible".
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from panpred import DRUGS
from panpred.bundle import ModelBundle, discover_models, pretrained_dir
from panpred.features import align_features

MANIFEST = json.loads((pretrained_dir() / "models.json").read_text(encoding="utf-8"))
# The resistance models only. The growth models that were merged in alongside
# them answer a different question and are covered by tests/test_growth.py; the
# assertions here -- that every drug is one of PanPred's twelve, that every
# model beats calling everything susceptible -- do not apply to a regression.
ALL_SHIPPED = sorted(discover_models(pretrained_dir()))
SHIPPED = [p for p in ALL_SHIPPED if not p.name.startswith("growth_")]


@pytest.fixture(scope="module")
def example_genes():
    """The five isolates shipped in examples/, as a gene presence/absence table."""
    from panpred import data as _data

    return _data.read_gene_table("examples/example_gene_presence_absence.csv")


def test_models_are_shipped():
    assert SHIPPED, "no pretrained models are packaged"
    assert len(SHIPPED) == len(MANIFEST["models"])


def test_manifest_and_files_agree():
    on_disk = {path.name for path in SHIPPED}
    promised = {entry["file"] for entry in MANIFEST["models"]}
    assert on_disk == promised


def test_every_shipped_drug_is_a_drug_panpred_knows():
    for entry in MANIFEST["models"]:
        assert entry["drug"] in DRUGS
    for entry in MANIFEST["excluded"]:
        assert entry["drug"] in DRUGS
        assert entry["reason"].strip()


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_each_model_loads_and_predicts(path, example_genes):
    bundle = ModelBundle.load(path)
    assert bundle.space.columns, "the model carries no feature space"
    aligned, report = align_features(bundle.space, genes=example_genes)
    probabilities = bundle.pipeline.predict_proba(aligned.to_numpy(dtype="float32"))[:, 1]
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    assert report.coverage > 0.9, "the example does not cover the model's feature space"
    # The five example isolates differ, so the probabilities must differ too: a
    # model that answers the same whatever the genome carries is a broken file,
    # not a cautious model. The smallest real spread here is about 0.05.
    assert probabilities.max() - probabilities.min() > 0.01, (
        "the model gives the same answer for every isolate"
    )


@pytest.mark.parametrize("entry", MANIFEST["models"], ids=lambda e: e["drug"])
def test_each_model_beats_calling_everything_susceptible(entry):
    """A model that never predicts resistance is worse than no model at all,
    because the application reports its call as an answer."""
    assert entry["balanced_accuracy"] >= MANIFEST["selection"]["minimum_balanced_accuracy"]
    assert entry["resistant_recall"] > 0.0


def test_the_example_is_called_correctly(tmp_path):
    """End to end on the bundled example, with nothing trained and nothing configured."""
    from panpred import workflow

    bundles = [ModelBundle.load(path) for path in SHIPPED]
    result = workflow.predict(
        bundles=bundles,
        features="examples/example_gene_presence_absence.csv",
        qc_mode="off",
    )
    predictions = result.table
    truth = pd.read_csv("examples/example_known_phenotypes.csv").set_index("Isolate")

    compared = agreed = 0
    for _, row in predictions.iterrows():
        drug, sample = row["antibiotic"], row["sample"]
        if drug not in truth.columns or sample not in truth.index:
            continue
        actual = truth.loc[sample, drug]
        if not isinstance(actual, str) or actual not in ("R", "S"):
            continue
        compared += 1
        agreed += row["prediction"] == actual

    assert compared >= 40, f"only {compared} calls had a measured phenotype to check"
    # 49 of 50 agreed when the models were built; this guards against a model
    # file being swapped for one that does not work, not against normal drift.
    assert agreed / compared >= 0.90, f"only {agreed} of {compared} calls matched the laboratory"


def test_every_shipped_model_has_its_summary_beside_it():
    """Without these, the first page load unpickles eleven pipelines."""
    from panpred.bundle import summary_path

    for path in SHIPPED:
        sidecar = summary_path(path)
        assert sidecar.is_file(), f"{path.name} ships without its summary"
        assert sidecar.stat().st_mtime >= path.stat().st_mtime


def test_describing_the_models_does_not_unpickle_them(monkeypatch):
    """Listing the models must not cost a bundle load each.

    Loading all eleven took 34 seconds, which the interface paid on every page
    load; the summaries beside them bring it to milliseconds.
    """
    from panpred import bundle as bundle_module
    from panpred.bundle import summarise

    def refuse(*args, **kwargs):
        raise AssertionError("summarise() opened a bundle instead of reading its summary")

    monkeypatch.setattr(bundle_module.ModelBundle, "load", staticmethod(refuse))
    for path in SHIPPED:
        summary = summarise(path)
        assert summary["drug"] in DRUGS
        assert "accuracy" in summary


def test_a_bundle_without_a_summary_still_describes_itself(tmp_path):
    """The fast path is an optimisation, not a requirement."""
    import shutil

    from panpred.bundle import summarise, summary_path

    saved = tmp_path / SHIPPED[0].name
    shutil.copyfile(SHIPPED[0], saved)
    assert not summary_path(saved).exists()
    summary = summarise(saved)
    assert summary["drug"]
    assert summary_path(saved).is_file(), "the summary should be written on first use"


def test_a_model_from_another_sklearn_is_refused_in_plain_words(tmp_path):
    """The unpickler's own error names a Cython constructor, which helps nobody.

    scikit-learn pipelines do not load across versions, so a user who installs
    a newer scikit-learn has to be told that, and what to do instead.
    """
    import shutil

    from panpred.bundle import ModelBundle, summary_path
    from panpred.errors import ModelError

    broken = tmp_path / SHIPPED[0].name
    shutil.copyfile(SHIPPED[0], broken)
    # Keep a summary beside it, claiming a version this environment does not
    # have, and corrupt the bundle so loading it fails the way a version
    # mismatch fails.
    summary = json.loads((summary_path(SHIPPED[0])).read_text(encoding="utf-8"))
    summary["sklearn_version"] = "99.0.0"
    summary_path(broken).write_text(json.dumps(summary), encoding="utf-8")
    broken.write_bytes(b"not a pickle")

    with pytest.raises(ModelError) as caught:
        ModelBundle.load(broken)
    message = str(caught.value)
    assert "99.0.0" in message
    assert "panpred train" in message


def test_the_shipped_models_record_what_built_them():
    from panpred.bundle import summarise

    manifest_version = MANIFEST["selection"]["built_with"]
    for path in SHIPPED:
        recorded = summarise(path)["sklearn_version"]
        assert recorded in manifest_version, (
            f"{path.name} says scikit-learn {recorded}, the manifest says {manifest_version}"
        )
