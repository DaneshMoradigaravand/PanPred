"""The machine learning models, their tuned defaults, and training.

The four model families are the ones compared in the paper: L2-regularised
logistic regression, random forests, gradient boosted decision trees and a
feed-forward neural network. Gradient boosting was the best performer there and
is PanPred's default.

Two things differ from PanPred 0.1 on purpose:

* Scaling happens inside a :class:`~sklearn.pipeline.Pipeline`, so the test fold
  is scaled with statistics learned on the training fold only. Scaling the whole
  matrix before splitting, as 0.1 did, leaks test information into training and
  inflates the reported scores.
* Training is stratified on the phenotype, which matters because several of the
  antibiotics are strongly imbalanced.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from panpred.errors import DependencyError, InputError

RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelSpec:
    """Metadata about one model family."""

    key: str
    label: str
    description: str
    needs_scaling: bool
    build: Callable[..., Any]
    defaults: dict[str, Any] = field(default_factory=dict)


def _build_lr(*, penalty_c: float = 1.0, max_iter: int = 2000, **_: Any):
    if penalty_c <= 0:
        raise InputError(
            "The L2 penalty (-g/--penalty) must be greater than 0; it is the "
            "inverse regularisation strength C of the logistic regression."
        )
    # scikit-learn 1.10 removed ``penalty`` and ``n_jobs`` from
    # LogisticRegression and deprecated ``C`` in favour of ``alpha = 1 / C``,
    # so the arguments are chosen from the signature rather than hard-coded.
    # Both spellings mean the same model: L2-penalised logistic regression.
    accepted = inspect.signature(LogisticRegression.__init__).parameters
    params: dict[str, Any] = {
        "solver": "lbfgs",
        "max_iter": int(max_iter),
        "class_weight": "balanced",
    }
    if "penalty" in accepted:
        params["penalty"] = "l2"
        params["C"] = float(penalty_c)
    else:
        params["l1_ratio"] = 0.0  # a pure L2 penalty
        params["alpha"] = 1.0 / float(penalty_c)
    return LogisticRegression(**params)


def _build_rf(*, n_estimators: int = 500, max_features: str | float = "sqrt", **_: Any):
    return RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_features=max_features,
        n_jobs=-1,
        oob_score=True,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
    )


def _build_gb(
    *,
    n_estimators: int = 500,
    max_features: str | float = "sqrt",
    learning_rate: float = 0.1,
    max_depth: int = 3,
    **_: Any,
):
    return GradientBoostingClassifier(
        n_estimators=int(n_estimators),
        max_features=max_features,
        learning_rate=learning_rate,
        max_depth=int(max_depth),
        random_state=RANDOM_STATE,
    )


def _build_dl(
    *,
    first_layer: int = 128,
    inter_layer: int = 64,
    layers: int = 3,
    dropout: float = 0.2,
    epochs: int = 50,
    **_: Any,
):
    """A dense network, on Keras when it is installed and scikit-learn otherwise.

    Keras is an optional dependency because it pulls in TensorFlow, which is a
    far larger download than the rest of PanPred put together and is not
    available for every platform the installer targets.
    """
    try:  # pragma: no cover - exercised only where keras is installed
        from scikeras.wrappers import KerasClassifier  # type: ignore

        from panpred._keras import build_keras_model

        return KerasClassifier(
            model=build_keras_model,
            model__first_layer=int(first_layer),
            model__inter_layer=int(inter_layer),
            model__layers=int(layers),
            model__dropout=float(dropout),
            epochs=int(epochs),
            batch_size=128,
            verbose=0,
        )
    except ImportError:
        from sklearn.neural_network import MLPClassifier

        hidden = tuple([int(first_layer)] + [int(inter_layer)] * max(int(layers) - 1, 0))
        return MLPClassifier(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            alpha=float(dropout),
            batch_size=128,
            max_iter=int(epochs) * 10,
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.2,
            random_state=RANDOM_STATE,
        )


MODELS: dict[str, ModelSpec] = {
    "lr": ModelSpec(
        key="lr",
        label="Logistic regression (L2)",
        description="Fast, linear, and gives interpretable per-gene coefficients.",
        needs_scaling=True,
        build=_build_lr,
        defaults={"penalty_c": 1.0},
    ),
    "rf": ModelSpec(
        key="rf",
        label="Random forest",
        description="Robust to noisy features; reports out-of-bag accuracy.",
        needs_scaling=False,
        build=_build_rf,
        defaults={"n_estimators": 500, "max_features": "sqrt"},
    ),
    "gb": ModelSpec(
        key="gb",
        label="Gradient boosted decision trees",
        description="Best performer in the paper (mean accuracy 0.91). The default.",
        needs_scaling=False,
        build=_build_gb,
        defaults={"n_estimators": 500, "max_features": "sqrt", "learning_rate": 0.1},
    ),
    "dl": ModelSpec(
        key="dl",
        label="Deep learning (dense network)",
        description="Feed-forward network; uses Keras when installed, scikit-learn otherwise.",
        needs_scaling=True,
        build=_build_dl,
        defaults={"first_layer": 128, "inter_layer": 64, "layers": 3, "dropout": 0.2},
    ),
}

#: Names accepted for each model, so ``predict_GB`` and ``gb`` both work.
MODEL_ALIASES = {
    **{key: key for key in MODELS},
    **{key.upper(): key for key in MODELS},
    **{f"predict_{key.upper()}": key for key in MODELS},
    "logistic": "lr",
    "logistic_regression": "lr",
    "randomforest": "rf",
    "random_forest": "rf",
    "gradientboosting": "gb",
    "gradient_boosting": "gb",
    "deeplearning": "dl",
    "deep_learning": "dl",
    "nn": "dl",
}


def resolve_model(name: str) -> ModelSpec:
    """Look a model up by any of its accepted names."""
    key = MODEL_ALIASES.get(str(name).strip())
    if key is None:
        key = MODEL_ALIASES.get(str(name).strip().lower().replace("-", "_"))
    if key is None:
        raise InputError(
            f"Unknown model {name!r}. Choose one of: {', '.join(MODELS)}."
        )
    return MODELS[key]


def build_estimator(
    spec: ModelSpec, *, calibrate: str = "sigmoid", calibration_folds: int = 5, **params: Any
) -> Pipeline:
    """Wrap a model in a pipeline, adding a scaler and probability calibration.

    Calibration is on by default: the raw probabilities of boosted trees and
    random forests are systematically over-confident, and PanPred now reports
    those probabilities to users rather than only a hard S/R call.
    """
    merged = {**spec.defaults, **{k: v for k, v in params.items() if v is not None}}
    estimator = spec.build(**merged)
    if calibrate and calibrate != "none":
        from panpred.uncertainty import wrap_calibrated

        estimator = wrap_calibrated(estimator, method=calibrate, folds=calibration_folds)
    steps = []
    if spec.needs_scaling:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


@dataclass
class TrainingResult:
    """A fitted pipeline together with how it scored on held-out data."""

    pipeline: Pipeline
    metrics: dict[str, Any]
    n_train: int
    n_test: int


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None) -> dict:
    labels = [0, 1]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
        "susceptible": {
            "precision": float(precision[0]),
            "recall": float(recall[0]),
            "f1": float(f1[0]),
            "support": int(support[0]),
        },
        "resistant": {
            "precision": float(precision[1]),
            "recall": float(recall[1]),
            "f1": float(f1[1]),
            "support": int(support[1]),
        },
    }
    if y_score is not None and len(set(y_true.tolist())) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return out


def _expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, bins: int = 10) -> float:
    """Mean gap between predicted probability and observed frequency.

    Reported so a user can see whether the probabilities mean what they say: 0
    is perfect, and anything above about 0.1 means the numbers should be read as
    a ranking rather than as a likelihood.
    """
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(y_score, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        total += mask.mean() * abs(float(y_true[mask].mean()) - float(y_score[mask].mean()))
    return round(total, 4)


def train(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model: str = "gb",
    test_size: float = 0.3,
    cross_validate: int = 0,
    calibrate: str = "sigmoid",
    **params: Any,
) -> TrainingResult:
    """Fit ``model`` on ``X``/``y`` and score it on a stratified held-out split.

    ``test_size`` is the *test* fraction. PanPred 0.1's ``-r/--ratio`` was
    documented as the train/test ratio but passed straight to ``test_size``, so
    the two agree in practice and old commands keep their old meaning.
    """
    spec = resolve_model(model)
    if not 0.0 < test_size < 1.0:
        raise InputError("--test-size must be between 0 and 1 (it is the held-out fraction).")
    classes = sorted(set(y.tolist()))
    if len(classes) < 2:
        raise InputError(
            "Every isolate has the same phenotype for this antibiotic, so there "
            "is nothing to learn. Pick a different antibiotic."
        )
    counts = y.value_counts()
    if counts.min() < 2:
        raise InputError(
            f"Only {int(counts.min())} isolate(s) in the minority class; at least "
            "2 are needed to split into train and test."
        )

    # Calibration needs at least one minority-class isolate per fold, so shrink
    # the fold count rather than failing on a rare phenotype.
    folds = int(min(5, max(2, counts.min() // 2)))
    if counts.min() < 10 and calibrate not in (None, "none", ""):
        calibrate = "sigmoid"  # isotonic needs far more data than this

    pipeline = build_estimator(spec, calibrate=calibrate, calibration_folds=folds, **params)
    X_train, X_test, y_train, y_test = train_test_split(
        X.to_numpy(dtype=np.float32),
        y.to_numpy(dtype=np.int64),
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y.to_numpy(),
    )
    started = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - started

    y_pred = np.asarray(pipeline.predict(X_test)).astype(int).ravel()
    y_score = None
    if hasattr(pipeline, "predict_proba"):
        try:
            y_score = np.asarray(pipeline.predict_proba(X_test))[:, 1]
        except Exception:  # pragma: no cover - model without probabilities
            y_score = None

    metrics = _metrics(y_test, y_pred, y_score)
    metrics["fit_seconds"] = round(elapsed, 2)
    metrics["test_size"] = test_size
    metrics["calibration"] = calibrate if calibrate else "none"
    if y_score is not None:
        metrics["calibration_error"] = _expected_calibration_error(y_test, y_score)

    oob = getattr(pipeline.named_steps["model"], "oob_score_", None)
    if oob is not None:
        metrics["oob_accuracy"] = float(oob)

    if cross_validate and cross_validate > 1:
        splitter = StratifiedKFold(
            n_splits=int(cross_validate), shuffle=True, random_state=RANDOM_STATE
        )
        scores = cross_val_score(
            build_estimator(spec, calibrate=calibrate, calibration_folds=folds, **params),
            X.to_numpy(dtype=np.float32),
            y.to_numpy(dtype=np.int64),
            cv=splitter,
            scoring="accuracy",
        )
        metrics["cross_validation"] = {
            "folds": int(cross_validate),
            "accuracy_mean": float(scores.mean()),
            "accuracy_std": float(scores.std()),
            "accuracy_folds": [float(s) for s in scores],
        }

    return TrainingResult(
        pipeline=pipeline,
        metrics=metrics,
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
    )


def feature_importances(pipeline: Pipeline, columns: list[str], top: int = 20) -> list[dict]:
    """Return the most influential features, where the model exposes them."""
    estimator = pipeline.named_steps.get("model")
    values: np.ndarray | None = None
    kind = ""
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        kind = "impurity decrease"
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
        kind = "absolute coefficient"
    if values is None or values.size != len(columns):
        return []
    order = np.argsort(values)[::-1][:top]
    return [
        {"feature": columns[i], "importance": float(values[i]), "kind": kind}
        for i in order
        if values[i] > 0
    ]


def require_keras() -> None:  # pragma: no cover - helper for clearer errors
    try:
        import keras  # noqa: F401
    except ImportError as exc:
        raise DependencyError(
            "Keras is not installed. Install the deep learning extra with "
            "'pip install panpred[deep]', or use --model gb."
        ) from exc
