"""The growth models: the regression side merged in from AMR_Prediction/TransPred_ML."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from panpred import growth
from panpred.bundle import ModelBundle, summarise
from panpred.errors import InputError
from panpred.features import FeatureSpace
from panpred.models import REGRESSORS, regression_interval, train_regression
from panpred.workflow import growth_model_filename, train_growth_model

PRETRAINED = Path(__file__).resolve().parent.parent / "panpred" / "pretrained"
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


# --------------------------------------------------------------- conditions


def test_conditions_cover_six_drugs_three_concentrations_and_two_assays():
    every = growth.every_condition()
    # 2 assays x (6 drugs x 3 concentrations + 1 control)
    assert len(every) == 2 * (6 * 3 + 1)
    assert len({growth.condition_key(*c) for c in every}) == len(every)


def test_a_concentration_can_be_named_or_given_in_micrograms():
    assert growth.resolve_level("high", "CIP") == "high"
    assert growth.resolve_level("0.008", "CIP") == "high"
    assert growth.resolve_level(0.008, "CIP") == "high"
    # The same number means a different level for a different drug, and nothing
    # at all for one where it was not used.
    assert growth.resolve_level("2", "CTX") == "high"
    with pytest.raises(InputError):
        growth.resolve_level("2", "CIP")


def test_the_control_takes_no_concentration():
    assert growth.resolve_drug("none") == "NONE"
    assert growth.condition_key("yield", "none", "") == "yield:NONE"
    assert growth.concentration_of("NONE", "") == ""


def test_an_assay_is_recognised_by_the_names_people_use():
    for name in ("yield", "GrowthYield", "growth_yield", "biomass"):
        assert growth.resolve_assay(name) == "yield"
    for name in ("doubling", "DoublingTime", "generation", "generation_time", "rate"):
        assert growth.resolve_assay(name) == "doubling"
    with pytest.raises(InputError):
        growth.resolve_assay("optical density")


def test_the_direction_of_each_assay_is_stated():
    # Getting this backwards would invert the meaning of every doubling-time
    # prediction, so it is asserted rather than assumed.
    assert "more growth" in growth.describe_assay("yield")
    assert "slower" in growth.describe_assay("doubling")


def test_an_outcome_column_maps_to_a_condition_and_back(tmp_path):
    for assay, drug, level in growth.every_condition():
        column = growth.outcome_column(assay, drug, level)
        assert growth._key_from_outcome_column(column) == growth.condition_key(
            assay, drug, level
        )


# ------------------------------------------------------------------- input


def _tiny_collection(n=60, genes=40, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"sample{i}" for i in range(n)]
    columns = [f"gene{i}" for i in range(genes)] + [f"group_{i}" for i in range(10)]
    frame = pd.DataFrame(
        rng.integers(0, 2, size=(n, len(columns))), index=names, columns=columns
    )
    frame.index.name = "sample"
    # A target that really depends on two of the genes, so a model that learns
    # nothing can be told apart from one that learns something.
    signal = 2.0 * frame["gene0"] + 1.5 * frame["gene1"] + rng.normal(0, 0.3, n)
    return frame, pd.Series(signal.to_numpy(), index=names)


def _outcome_table(target, path):
    frame = pd.DataFrame({"Sample_Identification": target.index})
    for assay, drug, level in growth.every_condition():
        frame[growth.outcome_column(assay, drug, level)] = target.to_numpy()
    frame.to_csv(path, index=False)
    return path


def test_the_published_outcome_table_is_read_into_condition_columns(tmp_path):
    _, target = _tiny_collection()
    table = _outcome_table(target, tmp_path / "outcomes.csv")
    read = growth.read_outcomes(str(table))
    assert read.shape[1] == len(growth.every_condition())
    assert "yield:CTX:high" in read.columns
    assert read.index.name == "sample"


def test_a_resistome_table_loses_its_match_suffix(tmp_path):
    path = tmp_path / "resistome.csv"
    pd.DataFrame(
        {"name": ["a", "b"], "blaTEM_1.match": [1, 0], "AcrE.match": [0, 1]}
    ).to_csv(path, index=False)
    read = growth.read_resistome(str(path))
    assert list(read.columns) == ["blaTEM_1", "AcrE"]
    assert read.loc["a", "blaTEM_1"] == 1


def test_a_table_that_is_not_a_growth_table_says_so(tmp_path):
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"sample": ["a"], "something": [1]}).to_csv(path, index=False)
    with pytest.raises(InputError, match="Median"):
        growth.read_outcomes(str(path))


def test_duplicate_identifiers_are_dropped_rather_than_guessed(tmp_path):
    """The published resistome table repeats 23 identifiers and the repeats
    disagree, so there is no defensible way to pick one of them."""
    features, target = _tiny_collection()
    doubled = pd.concat([features, features.iloc[[0]]])
    table = _outcome_table(target, tmp_path / "outcomes.csv")
    matrix = growth.build_growth_matrix(
        doubled, growth.read_outcomes(str(table)), assay="yield", drug="CTX", level="high"
    )
    assert matrix.dropped["ambiguous_samples"] == 1
    assert features.index[0] not in matrix.X.index
    assert len(matrix.X) == len(matrix.y)


def test_rare_genes_are_dropped(tmp_path):
    features, target = _tiny_collection()
    features["singleton"] = 0
    features.iloc[0, features.columns.get_loc("singleton")] = 1
    table = _outcome_table(target, tmp_path / "outcomes.csv")
    matrix = growth.build_growth_matrix(
        features, growth.read_outcomes(str(table)),
        assay="yield", drug="CTX", level="high", min_prevalence=5,
    )
    assert "singleton" not in matrix.X.columns
    assert matrix.dropped["rare_features"] >= 1


def test_samples_with_no_measurement_are_left_out(tmp_path):
    features, target = _tiny_collection()
    table = _outcome_table(target.iloc[:50], tmp_path / "outcomes.csv")
    matrix = growth.build_growth_matrix(
        features, growth.read_outcomes(str(table)), assay="yield", drug="CTX", level="high"
    )
    assert len(matrix.y) == 50
    assert matrix.dropped["no_measurement"] == 10


def test_predictors_and_measurements_that_share_no_sample_say_so(tmp_path):
    features, target = _tiny_collection()
    renamed = target.copy()
    renamed.index = [f"other{i}" for i in range(len(renamed))]
    table = _outcome_table(renamed, tmp_path / "outcomes.csv")
    with pytest.raises(InputError, match="No isolate appears in both"):
        growth.build_growth_matrix(
            features, growth.read_outcomes(str(table)),
            assay="yield", drug="CTX", level="high",
        )


# ---------------------------------------------------------------- training


@pytest.mark.parametrize("algorithm", sorted(REGRESSORS))
def test_every_regression_algorithm_trains_and_predicts(algorithm):
    features, target = _tiny_collection()
    result = train_regression(features, target, model=algorithm, test_size=0.3)
    assert result.metrics["spearman"] > 0.4, "should find the signal that is there"
    assert result.metrics["mae"] < result.metrics["baseline_mae"]
    predicted = result.pipeline.predict(features.to_numpy(dtype=np.float32))
    assert predicted.shape == (len(target),)


def test_a_constant_outcome_is_refused_rather_than_fitted():
    features, _ = _tiny_collection()
    flat = pd.Series(np.ones(len(features)), index=features.index)
    with pytest.raises(InputError, match="nothing to learn"):
        train_regression(features, flat)


def test_too_few_isolates_is_refused():
    features, target = _tiny_collection(n=8)
    with pytest.raises(InputError, match="at least 10"):
        train_regression(features, target)


def test_the_interval_is_per_sample_not_one_width_for_everybody():
    features, target = _tiny_collection()
    result = train_regression(features, target, model="gbr")
    bounds = regression_interval(
        result.pipeline, features.to_numpy(dtype=np.float32), extras=result.extras
    )
    assert bounds is not None
    low, high, source = bounds
    assert source == "quantile regression"
    assert (high >= low).all(), "the interval must not be inverted"
    assert np.std(high - low) > 0, "every sample got the same width"


def test_a_random_forest_gets_its_interval_from_its_own_trees():
    features, target = _tiny_collection()
    result = train_regression(features, target, model="rfr", intervals=False)
    bounds = regression_interval(result.pipeline, features.to_numpy(dtype=np.float32))
    assert bounds is not None
    assert "trees" in bounds[2]


def test_a_linear_model_has_no_interval_of_its_own():
    features, target = _tiny_collection()
    result = train_regression(features, target, model="ridge", intervals=False)
    assert regression_interval(result.pipeline, features.to_numpy(dtype=np.float32)) is None
    # which is why the flat residual width is recorded for it to fall back on
    assert result.metrics["residual_p90"] > 0


def test_training_through_the_workflow_writes_a_growth_bundle(tmp_path):
    features, target = _tiny_collection()
    genes = tmp_path / "genes.csv"
    features.to_csv(genes)
    table = _outcome_table(target, tmp_path / "outcomes.csv")

    outcome = train_growth_model(
        outcomes=str(table), genes=str(genes),
        assay="yield", drug="CTX", level="high",
        output=str(tmp_path / "models"),
    )
    assert outcome.bundle.task == "regression"
    assert outcome.bundle.assay == "yield"
    assert outcome.bundle.level == "high"
    assert outcome.bundle.concentration == "2"
    assert outcome.bundle_path.name == "growth_yield_CTX_high_gbr_G.panpred"
    assert "cefotaxime" in outcome.bundle.describe()
    assert outcome.metrics["outcome_quantiles"]


def test_unnamed_clusters_are_dropped_by_default_and_kept_on_request(tmp_path):
    """group_NNNNN numbering belongs to one Roary run, so a model that uses it
    cannot be applied to another collection even though the names appear to
    match -- which produces numbers rather than an error."""
    features, target = _tiny_collection()
    genes = tmp_path / "genes.csv"
    features.to_csv(genes)
    table = _outcome_table(target, tmp_path / "outcomes.csv")

    dropped = train_growth_model(
        outcomes=str(table), genes=str(genes), assay="yield", drug="CTX", level="high"
    )
    assert not any(c.startswith("group_") for c in dropped.bundle.space.gene_columns)
    assert any("group_" in note for note in dropped.notes)

    kept = train_growth_model(
        outcomes=str(table), genes=str(genes), assay="yield", drug="CTX",
        level="high", named_genes_only=False,
    )
    assert any(c.startswith("group_") for c in kept.bundle.space.gene_columns)


def test_growth_training_needs_predictors(tmp_path):
    _, target = _tiny_collection()
    table = _outcome_table(target, tmp_path / "outcomes.csv")
    with pytest.raises(InputError, match="needs predictors"):
        train_growth_model(outcomes=str(table), assay="yield", drug="CTX", level="high")


def test_growth_training_takes_genes_or_a_resistome_but_not_both(tmp_path):
    features, target = _tiny_collection()
    path = tmp_path / "genes.csv"
    features.to_csv(path)
    table = _outcome_table(target, tmp_path / "outcomes.csv")
    with pytest.raises(InputError, match="not both"):
        train_growth_model(
            outcomes=str(table), genes=str(path), resistome=str(path),
            assay="yield", drug="CTX", level="high",
        )


# --------------------------------------------------------------- predicting


def test_a_growth_bundle_predicts_a_number_with_an_interval_and_a_percentile(tmp_path):
    features, target = _tiny_collection()
    genes = tmp_path / "genes.csv"
    features.to_csv(genes)
    table = _outcome_table(target, tmp_path / "outcomes.csv")
    outcome = train_growth_model(
        outcomes=str(table), genes=str(genes), assay="yield", drug="CTX", level="high"
    )

    frame, report = outcome.bundle.predict(genes=features)
    assert list(frame["task"].unique()) == ["growth"]
    assert frame["antibiotic_name"].iloc[0] == "Cefotaxime"
    assert frame["concentration"].iloc[0] == "2"
    assert (frame["prediction_low"] <= frame["prediction"]).all()
    assert (frame["prediction"] <= frame["prediction_high"]).all()
    assert frame["percentile"].between(0, 100).all()
    assert report.coverage == 1.0


def test_a_prediction_from_almost_no_shared_genes_is_marked_unreliable(tmp_path):
    features, target = _tiny_collection()
    genes = tmp_path / "genes.csv"
    features.to_csv(genes)
    table = _outcome_table(target, tmp_path / "outcomes.csv")
    bundle = train_growth_model(
        outcomes=str(table), genes=str(genes), assay="yield", drug="CTX", level="high"
    ).bundle

    sparse = features.iloc[:3, :2]
    frame, report = bundle.predict(genes=sparse)
    assert report.coverage < 0.3
    assert (frame["confidence"] == "unreliable (low feature coverage)").all()
    assert not frame["report_call"].any()


# ----------------------------------------------------------- shipped models


def _shipped():
    return sorted(glob.glob(str(PRETRAINED / "growth_*.panpred")))


def test_growth_models_are_shipped():
    assert len(_shipped()) == 33


def test_every_shipped_growth_model_is_described_without_being_opened():
    """Listing models must not unpickle them: /api/status once took 34 seconds
    because it did."""
    for path in _shipped():
        summary = summarise(path)
        assert summary["task"] == "regression"
        assert summary["describes"]
        assert summary["spearman"] is not None


def test_no_shipped_growth_model_is_weaker_than_the_floor():
    """Below rho 0.3 the ranking a model gives is too close to arbitrary to put
    in front of a user; five conditions are excluded for that reason."""
    for path in _shipped():
        summary = summarise(path)
        assert summary["spearman"] >= 0.30, f"{Path(path).name} is too weak to ship"


def test_the_manifest_records_what_was_left_out_and_why():
    manifest = json.loads((PRETRAINED / "growth_models.json").read_text())
    assert len(manifest["shipped"]) == 33
    assert len(manifest["excluded"]) == 5
    for entry in manifest["excluded"]:
        assert entry["excluded_because"]
        assert entry["spearman"] < 0.30


def test_the_shipped_growth_example_is_covered_completely():
    """The example must exercise the models properly: the 2018 resistance
    example covers only 45% of the growth models' genes, which is why there is a
    second one."""
    genes = pd.read_csv(EXAMPLES / "example_growth_genes.csv", index_col=0)
    bundle = ModelBundle.load(_shipped()[0])
    _, report = bundle.predict(genes=genes)
    assert report.coverage == 1.0


def test_the_shipped_models_track_the_measured_growth_of_held_out_isolates():
    """Five isolates the growth models never saw, spanning the measured range."""
    genes = pd.read_csv(EXAMPLES / "example_growth_genes.csv", index_col=0)
    truth = pd.read_csv(EXAMPLES / "example_growth_measurements.csv", index_col=0)
    inside = total = 0
    agreeing = conditions = 0
    for path in _shipped():
        bundle = ModelBundle.load(path)
        frame, _ = bundle.predict(genes=genes)
        measured = truth[bundle.condition]
        for sample in frame.index:
            total += 1
            if frame.at[sample, "prediction_low"] <= measured[sample] <= frame.at[
                sample, "prediction_high"
            ]:
                inside += 1
        conditions += 1
        rho = frame["prediction"].corr(measured.loc[frame.index], method="spearman")
        if rho > 0:
            agreeing += 1
    assert total == 33 * 5
    assert inside / total > 0.6, "the intervals should usually contain the truth"
    assert agreeing / conditions > 0.7, "most conditions should rank in the right order"


def test_a_growth_bundle_survives_a_round_trip(tmp_path):
    bundle = ModelBundle.load(_shipped()[0])
    saved = bundle.save(tmp_path / "again")
    again = ModelBundle.load(saved)
    assert again.task == "regression"
    assert again.assay == bundle.assay
    assert again.level == bundle.level
    assert set(again.extras) == set(bundle.extras)
    genes = pd.read_csv(EXAMPLES / "example_growth_genes.csv", index_col=0)
    one, _ = bundle.predict(genes=genes)
    two, _ = again.predict(genes=genes)
    pd.testing.assert_series_equal(one["prediction"], two["prediction"])


def test_an_old_bundle_without_a_task_still_reads_as_a_classifier():
    """Format 2 bundles carry no task field; they must keep working."""
    resistance = sorted(glob.glob(str(PRETRAINED / "*_gb_G.panpred")))
    assert resistance, "the resistance models should still be here"
    bundle = ModelBundle.load(resistance[0])
    assert bundle.task == "classification"
    assert not bundle.is_regression
    assert bundle.condition == bundle.drug


def test_the_file_name_of_a_growth_model_says_what_it_predicts():
    bundle = ModelBundle(
        pipeline=None, space=FeatureSpace(input_model="G"), drug="CTX", model="gbr",
        task="regression", assay="yield", level="high",
    )
    assert growth_model_filename(bundle) == "growth_yield_CTX_high_gbr_G"
