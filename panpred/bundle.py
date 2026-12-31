"""Saving and loading trained models.

PanPred 0.1 could only train and immediately throw the model away, which is why
it could not predict on a new genome at all. A *bundle* fixes that: one file
holding the fitted pipeline, the exact feature order it expects, which
antibiotic it predicts, and how it scored when it was trained.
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

from panpred import DRUG_CLASSES, DRUG_NAMES, __version__, uncertainty
from panpred.errors import InputError, ModelError
from panpred.features import AlignmentReport, FeatureSpace, align_features

#: Bumped when the on-disk layout changes in a way old PanPred cannot read.
BUNDLE_FORMAT = 2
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

    # ------------------------------------------------------------------ info
    @property
    def drug_name(self) -> str:
        return DRUG_NAMES.get(self.drug.upper(), self.drug)

    @property
    def drug_class(self) -> str:
        return DRUG_CLASSES.get(self.drug.upper(), "")

    def summary(self) -> dict[str, Any]:
        """A JSON-friendly description, used by ``panpred info`` and the GUI."""
        return {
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
        )

    # ------------------------------------------------------------------ use
    def predict(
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
