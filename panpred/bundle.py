"""Saving and loading trained models.

PanPred 0.1 could only train and immediately throw the model away, which is why
it could not predict on a new genome at all. A *bundle* fixes that: one file
holding the fitted pipeline, the exact feature order it expects, which
antibiotic it predicts, and how it scored when it was trained.

A bundle holds one of two kinds of model, named by its ``task``:

``classification``
    Resistant or susceptible at a clinical breakpoint, the question from
    Moradigaravand et al. 2018. The answer is a label and a probability.

``regression``
    Growth under a named sub-inhibitory concentration of a named antimicrobial,
    the question from Benkwitz-Bedford et al. 2021. The answer is a number, with
    an interval around it.

Both read the same gene presence/absence input and both are applied with
``panpred predict``, so which question is being answered is a property of the
model rather than of the command.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from panpred import DRUG_CLASSES, DRUG_NAMES, __version__, growth, uncertainty
from panpred.errors import InputError, ModelError
from panpred.features import AlignmentReport, FeatureSpace, align_features

#: Bumped when the on-disk layout changes in a way old PanPred cannot read.
#: 3 added the ``task``/``assay``/``level`` fields for growth regression.
BUNDLE_FORMAT = 3
BUNDLE_SUFFIX = ".panpred"


@dataclass
class ModelBundle:
    """A trained model plus everything needed to apply it to new samples."""

    pipeline: Any
    space: FeatureSpace
    drug: str
    model: str
    metrics: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    n_train: int = 0
    n_test: int = 0
    created: str = ""
    panpred_version: str = __version__
    sklearn_version: str = sklearn.__version__
    notes: str = ""
    #: ``classification`` (resistant/susceptible) or ``regression`` (growth).
    task: str = "classification"
    #: Regression only: ``yield`` or ``doubling``.
    assay: str = ""
    #: Regression only: ``low``, ``medium`` or ``high``.
    level: str = ""
    #: Companion models: a growth bundle keeps its two quantile regressors here.
    extras: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ info
    @property
    def is_regression(self) -> bool:
        return self.task == "regression"

    @property
    def drug_name(self) -> str:
        if self.is_regression:
            return growth.GROWTH_DRUG_NAMES.get(self.drug.upper(), self.drug)
        return DRUG_NAMES.get(self.drug.upper(), self.drug)

    @property
    def drug_class(self) -> str:
        if self.is_regression:
            return growth.GROWTH_DRUG_CLASSES.get(self.drug.upper(), "")
        return DRUG_CLASSES.get(self.drug.upper(), "")

    @property
    def concentration(self) -> str:
        """The concentration in ug/ml, for a growth model."""
        if not self.is_regression:
            return ""
        return growth.concentration_of(self.drug.upper(), self.level)

    @property
    def condition(self) -> str:
        """The short name of what a growth model predicts, e.g. ``yield:CTX:high``."""
        if not self.is_regression:
            return self.drug
        return growth.condition_key(self.assay, self.drug, self.level)

    def describe(self) -> str:
        """One line saying what this model answers, for help text and the GUI."""
        if not self.is_regression:
            return f"{self.drug_name} ({self.drug}): resistant or susceptible"
        assay = growth.ASSAYS[self.assay]["label"].lower()
        if self.drug.upper() == growth.CONTROL_KEY:
            return f"{assay} with no antimicrobial"
        return (
            f"{assay} at {self.concentration} ug/ml {self.drug_name.lower()} "
            f"({self.level} concentration)"
        )

    def summary(self) -> dict[str, Any]:
        """A JSON-friendly description, used by ``panpred info`` and the GUI."""
        out = {
            "task": self.task,
            "drug": self.drug,
            "drug_name": self.drug_name,
            "drug_class": self.drug_class,
            "model": self.model,
            "input_model": self.space.input_model,
            "n_features": len(self.space.columns),
            "n_gene_features": len(self.space.gene_columns),
            "n_structure_features": len(self.space.structure_columns),
            "uses_year": self.space.uses_year,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "created": self.created,
            "panpred_version": self.panpred_version,
            "sklearn_version": self.sklearn_version,
            "accuracy": self.metrics.get("accuracy"),
            "balanced_accuracy": self.metrics.get("balanced_accuracy"),
            "roc_auc": self.metrics.get("roc_auc"),
            "notes": self.notes,
        }
        if self.is_regression:
            out.update(
                {
                    "assay": self.assay,
                    "assay_label": growth.ASSAYS[self.assay]["label"],
                    "direction": growth.ASSAYS[self.assay]["direction"],
                    "level": self.level,
                    "concentration": self.concentration,
                    "condition": self.condition,
                    "describes": self.describe(),
                    "spearman": self.metrics.get("spearman"),
                    "pearson": self.metrics.get("pearson"),
                    "mae": self.metrics.get("mae"),
                    "rmse": self.metrics.get("rmse"),
                    "r2": self.metrics.get("r2"),
                }
            )
        return out

    # ------------------------------------------------------------------ io
    def save(self, path: str | os.PathLike[str]) -> Path:
        target = Path(path)
        if target.suffix != BUNDLE_SUFFIX:
            target = target.with_name(target.name + BUNDLE_SUFFIX)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._write_summary(target)
        if not self.created:
            self.created = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        payload = {
            "format": BUNDLE_FORMAT,
            "pipeline": self.pipeline,
            "space": self.space.to_dict(),
            "drug": self.drug,
            "model": self.model,
            "metrics": self.metrics,
            "params": self.params,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "created": self.created,
            "panpred_version": self.panpred_version,
            "sklearn_version": self.sklearn_version,
            "notes": self.notes,
            "task": self.task,
            "assay": self.assay,
            "level": self.level,
            "extras": self.extras,
        }
        joblib.dump(payload, target, compress=3)
        return target

    def _write_summary(self, target: Path) -> None:
        """Write the JSON description that :func:`summarise` reads."""
        try:
            summary = self.summary()
            summary["file"] = target.name
            summary_path(target).write_text(
                json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
            )
        except OSError:  # pragma: no cover - a read-only directory is not fatal
            pass

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ModelBundle:
        source = Path(path)
        if not source.is_file():
            raise ModelError(f"Model file not found: {source}")
        try:
            payload = joblib.load(source)
        except Exception as exc:
            # A model is a pickled scikit-learn pipeline, and those do not move
            # between scikit-learn versions: the error from deep inside the
            # unpickler says nothing a user could act on, so say it here.
            built_with = _recorded_sklearn_version(source)
            detail = f"{source.name} could not be read as a PanPred model: {exc}"
            if built_with and built_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
                detail = (
                    f"{source.name} was built with scikit-learn {built_with} and this "
                    f"environment has {sklearn.__version__}. Trained models are pickled "
                    "scikit-learn pipelines, which do not transfer between versions. "
                    f"Install scikit-learn {built_with}, or train your own model with "
                    "'panpred train', which writes one for the version you have."
                )
            raise ModelError(detail) from exc
        if not isinstance(payload, dict) or "pipeline" not in payload:
            raise ModelError(f"{source.name} is not a PanPred model bundle.")
        fmt = int(payload.get("format", 0))
        if fmt > BUNDLE_FORMAT:
            raise ModelError(
                f"{source.name} was written by a newer PanPred (format {fmt}, this "
                f"build reads up to {BUNDLE_FORMAT}). Upgrade PanPred to use it."
            )
        return cls(
            pipeline=payload["pipeline"],
            space=FeatureSpace.from_dict(payload["space"]),
            drug=payload.get("drug", ""),
            model=payload.get("model", ""),
            metrics=payload.get("metrics", {}),
            params=payload.get("params", {}),
            n_train=int(payload.get("n_train", 0)),
            n_test=int(payload.get("n_test", 0)),
            created=payload.get("created", ""),
            panpred_version=payload.get("panpred_version", "unknown"),
            sklearn_version=payload.get("sklearn_version", "unknown"),
            notes=payload.get("notes", ""),
            task=payload.get("task", "classification"),
            assay=payload.get("assay", ""),
            level=payload.get("level", ""),
            extras=payload.get("extras", {}) or {},
        )

    # ------------------------------------------------------------------ use
    def predict(
        self,
        *,
        genes: pd.DataFrame | None = None,
        structure: pd.DataFrame | None = None,
        year: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, AlignmentReport]:
        """Predict for new samples, answering whichever question this model answers.

        A classification bundle returns a call and a probability; a growth
        bundle returns a number and an interval. Both take the same input, so
        callers do not have to know which they were handed.
        """
        if self.is_regression:
            return self.predict_growth(genes=genes, structure=structure, year=year)
        return self._predict_phenotype(genes=genes, structure=structure, year=year)

    def predict_growth(
        self,
        *,
        genes: pd.DataFrame | None = None,
        structure: pd.DataFrame | None = None,
        year: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, AlignmentReport]:
        """Predict growth under one sub-inhibitory condition.

        The prediction is on the scale of the published measurements, which are
        normalised residuals: the number on its own is hard to read, so the
        frame also carries the percentile the isolate falls at within the
        isolates the model was trained on, which is the form a user can act on.
        """
        from panpred.models import regression_interval

        X, report = align_features(self.space, genes=genes, structure=structure, year=year)
        values = X.to_numpy(dtype=np.float32)
        predicted = np.asarray(self.pipeline.predict(values), dtype=float).ravel()

        frame = pd.DataFrame(index=X.index)
        frame.index.name = "sample"
        frame["task"] = "growth"
        frame["antibiotic"] = self.drug
        frame["antibiotic_name"] = self.drug_name
        frame["concentration"] = self.concentration
        frame["level"] = self.level
        frame["assay"] = self.assay
        frame["assay_label"] = growth.ASSAYS[self.assay]["label"]
        frame["direction"] = growth.ASSAYS[self.assay]["direction"]
        frame["condition"] = self.condition
        frame["prediction"] = np.round(predicted, 4)

        bounds = None
        try:
            bounds = regression_interval(self.pipeline, values, extras=self.extras)
        except Exception:  # pragma: no cover - model without an interval
            bounds = None
        if bounds is not None:
            low, high, source = bounds
            # The interval brackets the outcome; the point prediction is the
            # conditional mean and can sit outside it on an unusual genome.
            # Widening the interval to contain it keeps the reported range
            # honest rather than self-contradictory.
            low = np.minimum(low, predicted)
            high = np.maximum(high, predicted)
            frame["prediction_low"] = np.round(low, 4)
            frame["prediction_high"] = np.round(high, 4)
            frame["interval_width"] = np.round(high - low, 4)
            frame["interval_source"] = source
            half = (high - low) / 2.0
        else:
            flat = self.metrics.get("residual_p90")
            half = None
            if flat is not None:
                half = np.full(len(predicted), float(flat))
                frame["prediction_low"] = np.round(predicted - float(flat), 4)
                frame["prediction_high"] = np.round(predicted + float(flat), 4)
                frame["interval_width"] = round(2 * float(flat), 4)
                frame["interval_source"] = "held-out residuals (same width for every sample)"

        frame["percentile"] = self._percentile(predicted)
        frame["confidence"] = self._growth_bands(half, report.coverage, n=len(predicted))
        frame["report_call"] = [
            band != "unreliable (low feature coverage)" for band in frame["confidence"]
        ]
        frame["feature_coverage"] = round(report.coverage, 4)
        frame["model"] = self.model
        frame["input_model"] = self.space.input_model
        return frame, report

    def _percentile(self, predicted: np.ndarray) -> list[float | None]:
        """Where each prediction falls in the distribution the model was trained on.

        A normalised growth residual of 0.42 means nothing by itself. "Grows
        better than 78% of the collection at this concentration" means
        something, so the training quantiles are recorded at training time and
        used here.
        """
        quantiles = self.metrics.get("outcome_quantiles")
        if not quantiles:
            return [None] * len(predicted)
        grid = np.asarray(quantiles, dtype=float)
        # searchsorted returns len(grid) for anything above the highest
        # quantile, which would report a 101st percentile. A genome that grows
        # better than every isolate in the training collection is at the 100th.
        positions = np.clip(np.searchsorted(grid, predicted, side="left"), 0, len(grid) - 1)
        return [round(float(p) / (len(grid) - 1) * 100.0, 1) for p in positions]

    def _growth_bands(self, half: np.ndarray | None, coverage: float, n: int = 1) -> list[str]:
        """How much to trust each growth prediction.

        Two things make one untrustworthy: the genome was described by only a
        fraction of the genes the model knows, or the interval around its
        prediction is so wide that the number says little. Width is judged
        against the spread of the measurements themselves, because half a unit
        is small for growth yield and large for doubling time.
        """
        count = n if half is None else len(np.atleast_1d(half))
        if coverage < 0.3:
            return ["unreliable (low feature coverage)"] * count
        if half is None:
            return ["moderate" if coverage < 0.7 else "high"] * count
        scale = float(self.metrics.get("outcome_sd") or 0.0)
        if scale <= 0:
            return ["moderate"] * count
        bands = []
        for value in np.atleast_1d(np.asarray(half, dtype=float)) / scale:
            if value < 0.75:
                bands.append("high")
            elif value < 1.5:
                bands.append("moderate")
            else:
                bands.append("low")
        if coverage < 0.7:
            bands = ["moderate" if b == "high" else b for b in bands]
        return bands

    def _predict_phenotype(
        self,
        *,
        genes: pd.DataFrame | None = None,
        structure: pd.DataFrame | None = None,
        year: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, AlignmentReport]:
        """Predict S/R for new samples.

        The returned frame has one row per sample with the call, the probability
        of resistance where the model provides one, and a confidence band that
        the GUI colours. Feature coverage is reported separately because a
        prediction made from a fraction of the model's genes should be read with
        care.
        """
        X, report = align_features(self.space, genes=genes, structure=structure, year=year)
        values = X.to_numpy(dtype=np.float32)
        calls = np.asarray(self.pipeline.predict(values)).astype(int).ravel()

        frame = pd.DataFrame(index=X.index)
        frame.index.name = "sample"
        frame["task"] = "phenotype"
        frame["antibiotic"] = self.drug
        frame["antibiotic_name"] = self.drug_name
        frame["prediction"] = ["R" if c == 1 else "S" for c in calls]

        if hasattr(self.pipeline, "predict_proba"):
            try:
                estimate = uncertainty.estimate(self.pipeline, values)
            except Exception:  # pragma: no cover - model without probabilities
                estimate = None
            if estimate is not None:
                frame["probability_resistant"] = np.round(estimate.probability, 4)
                frame["probability_low"] = np.round(estimate.lower, 4)
                frame["probability_high"] = np.round(estimate.upper, 4)
                frame["ensemble_spread"] = np.round(estimate.spread, 4)
                frame["ambiguity"] = np.round(estimate.ambiguity, 4)
                frame["confidence"] = estimate.bands(report.coverage)
                frame["uncertainty_source"] = estimate.source
                frame["report_call"] = [
                    band not in ("inconclusive", "unreliable (low feature coverage)")
                    for band in frame["confidence"]
                ]

        frame["feature_coverage"] = round(report.coverage, 4)
        frame["model"] = self.model
        frame["calibration"] = self.metrics.get("calibration", "unknown")
        frame["input_model"] = self.space.input_model
        return frame, report


def _recorded_sklearn_version(bundle_path: Path) -> str | None:
    """The scikit-learn a bundle was built with, from its summary file.

    Read from the JSON beside the bundle, because the bundle itself is what we
    have just failed to open.
    """
    sidecar = summary_path(bundle_path)
    if not sidecar.is_file():
        return None
    try:
        return json.loads(sidecar.read_text(encoding="utf-8")).get("sklearn_version")
    except (OSError, ValueError):
        return None


def summary_path(bundle_path: str | os.PathLike[str]) -> Path:
    """The small JSON file written beside a bundle, holding its description."""
    target = Path(bundle_path)
    return target.with_name(target.name + ".json")


def summarise(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Describe a bundle without unpickling its pipeline where possible.

    Reading a bundle means unpickling a calibrated ensemble, which takes about
    three seconds each; listing eleven of them took over half a minute, and the
    interface does that every time it loads. The description is therefore
    written beside the bundle when it is saved, and only a bundle without a
    current one is opened in full.
    """
    target = Path(path)
    sidecar = summary_path(target)
    if sidecar.is_file() and sidecar.stat().st_mtime >= target.stat().st_mtime:
        try:
            return json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass  # fall back to the bundle itself
    bundle = ModelBundle.load(target)
    summary = bundle.summary()
    bundle._write_summary(target)
    return summary


def discover_models(directory: str | os.PathLike[str]) -> list[Path]:
    """Every bundle in a directory, sorted by name."""
    folder = Path(directory)
    if not folder.is_dir():
        return []
    return sorted(folder.glob(f"*{BUNDLE_SUFFIX}"))


def pretrained_dir() -> Path:
    """The models shipped with PanPred itself.

    These are trained on the collection from the paper, one per antibiotic, and
    are what makes the application useful the moment it is installed: nobody
    has to train anything to get a prediction.
    """
    return Path(__file__).resolve().parent / "pretrained"


def default_model_dir() -> Path:
    """Where PanPred looks for models when none is given.

    In order: ``PANPRED_MODEL_DIR``, so the application bundle can point at the
    models inside it; ``./models`` in the working directory; the per-user data
    directory, once something has been trained into it; and finally the models
    shipped with PanPred. The first directory that actually holds a bundle
    wins, so a model you trained yourself takes precedence over the ones that
    came with the package, and the pretrained set is the floor rather than a
    thing you have to opt into.
    """
    env = os.environ.get("PANPRED_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    for candidate in (Path.cwd() / "models", user_data_dir() / "models", pretrained_dir()):
        if discover_models(candidate):
            return candidate
    # Nothing anywhere: name the per-user directory, which is where `panpred
    # train` writes and therefore where a model will appear next.
    return user_data_dir() / "models"


def user_data_dir() -> Path:
    """Per-user directory for models and settings, by platform convention."""
    import sys

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "PanPred"
    if os.name == "nt":  # pragma: no cover - windows
        base = os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
        return Path(base) / "PanPred"
    base = os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))
    return Path(base) / "panpred"


def load_many(paths: list[str | os.PathLike[str]]) -> list[ModelBundle]:
    """Load several bundles, reporting the first unreadable one clearly."""
    if not paths:
        raise InputError("No model files were given.")
    return [ModelBundle.load(p) for p in paths]


def dumps_summary(bundles: list[ModelBundle]) -> str:
    return json.dumps([b.summary() for b in bundles], indent=2)
