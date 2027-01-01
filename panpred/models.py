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
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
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
    #: Companion models saved alongside the main one. Growth models keep their
    #: two quantile regressors here, which is what gives each isolate its own
    #: prediction interval rather than one width shared by all of them.
    extras: dict[str, Any] = field(default_factory=dict)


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


# ---------------------------------------------------------------------------
# Regression: growth under sub-inhibitory concentrations
#
# The classifiers above answer the 2018 question, "is this isolate resistant?".
# The regressors below answer the 2021 question, "how well does this isolate
# grow at a concentration *below* the inhibitory one?", which is a number, not a
# label. They come from Benkwitz-Bedford et al., mSystems 6(4): e00346-21, whose
# code and data were kept in the AMR_Prediction and TransPred_ML repositories
# and are now part of PanPred.
#
# The defaults mirror that work: gradient boosted trees with a small learning
# rate and shallow interactions, and Lasso as the linear comparator. Spearman's
# rho is the headline metric there, so it is the headline metric here too.
# ---------------------------------------------------------------------------


def _build_gbr(
    *,
    n_estimators: int = 400,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    subsample: float = 0.8,
    max_features: Any = "sqrt",
    min_samples_leaf: int = 5,
    **_: Any,
):
    return GradientBoostingRegressor(
        n_estimators=int(n_estimators),
        learning_rate=float(learning_rate),
        max_depth=int(max_depth),
        subsample=float(subsample),
        max_features=max_features,
        min_samples_leaf=int(min_samples_leaf),
        random_state=RANDOM_STATE,
    )


def _build_quantile_gbr(*, quantile: float, **params: Any):
    """A boosted model fitted to one quantile of the outcome rather than its mean.

    Two of these, at 5% and 95%, bracket 90% of the outcome for each individual
    genome. That is a real per-sample interval: it is wide where the model is
    unsure about this genome and narrow where it is not, unlike a single width
    taken from the held-out residuals and applied to everybody.
    """
    merged = {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.8,
        "max_features": "sqrt",
        "min_samples_leaf": 5,
    }
    merged.update({k: v for k, v in params.items() if v is not None and k in merged})
    return GradientBoostingRegressor(
        loss="quantile",
        alpha=float(quantile),
        n_estimators=int(merged["n_estimators"]),
        learning_rate=float(merged["learning_rate"]),
        max_depth=int(merged["max_depth"]),
        subsample=float(merged["subsample"]),
        max_features=merged["max_features"],
        min_samples_leaf=int(merged["min_samples_leaf"]),
        random_state=RANDOM_STATE,
    )


def _build_rfr(
    *,
    n_estimators: int = 500,
    max_features: Any = "sqrt",
    min_samples_leaf: int = 2,
    **_: Any,
):
    return RandomForestRegressor(
        n_estimators=int(n_estimators),
        max_features=max_features,
        min_samples_leaf=int(min_samples_leaf),
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _build_lasso(*, alpha: float = 0.01, max_iter: int = 5000, **_: Any):
    if alpha <= 0:
        raise InputError("--alpha must be greater than 0 for the lasso.")
    return Lasso(alpha=float(alpha), max_iter=int(max_iter), random_state=RANDOM_STATE)


def _build_ridge(*, alpha: float = 1.0, **_: Any):
    if alpha <= 0:
        raise InputError("--alpha must be greater than 0 for ridge regression.")
    return Ridge(alpha=float(alpha), random_state=RANDOM_STATE)


REGRESSORS: dict[str, ModelSpec] = {
    "gbr": ModelSpec(
        key="gbr",
        label="Gradient boosted regression trees",
        description="Best performer in the 2021 growth paper. The default.",
        needs_scaling=False,
        build=_build_gbr,
        defaults={"n_estimators": 400, "learning_rate": 0.05, "max_depth": 3},
    ),
    "rfr": ModelSpec(
        key="rfr",
        label="Random forest regression",
        description="Comparable accuracy, and every tree is a sample of the answer.",
        needs_scaling=False,
        build=_build_rfr,
        defaults={"n_estimators": 500, "max_features": "sqrt"},
    ),
    "lasso": ModelSpec(
        key="lasso",
        label="Lasso regression",
        description="Linear comparator from the paper; selects a sparse gene set.",
        needs_scaling=True,
        build=_build_lasso,
        defaults={"alpha": 0.01},
    ),
    "ridge": ModelSpec(
        key="ridge",
        label="Ridge regression",
        description="Linear, keeps every gene, useful when hits are collinear.",
        needs_scaling=True,
        build=_build_ridge,
        defaults={"alpha": 1.0},
    ),
}

#: Names accepted for each regressor.
REGRESSOR_ALIASES = {
    **{key: key for key in REGRESSORS},
    **{key.upper(): key for key in REGRESSORS},
    "gb": "gbr",
    "gbm": "gbr",
    "gradient_boosting": "gbr",
    "gradientboosting": "gbr",
    "boosted": "gbr",
    "rf": "rfr",
    "random_forest": "rfr",
    "randomforest": "rfr",
    "l1": "lasso",
    "l2": "ridge",
}


def resolve_regressor(name: str) -> ModelSpec:
    """Look a regressor up by any of its accepted names."""
    key = REGRESSOR_ALIASES.get(str(name).strip())
    if key is None:
        key = REGRESSOR_ALIASES.get(str(name).strip().lower().replace("-", "_"))
    if key is None:
        raise InputError(
            f"Unknown regression model {name!r}. Choose one of: {', '.join(REGRESSORS)}."
        )
    return REGRESSORS[key]


def build_regressor(spec: ModelSpec, **params: Any) -> Pipeline:
    """Wrap a regressor in a pipeline, adding a scaler where it needs one."""
    merged = {**spec.defaults, **{k: v for k, v in params.items() if v is not None}}
    estimator = spec.build(**merged)
    steps = []
    if spec.needs_scaling:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def _spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman's rho, computed from ranks so SciPy is not required."""
    if len(y_true) < 3:
        return float("nan")
    a = pd.Series(y_true).rank().to_numpy()
    b = pd.Series(y_pred).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    residuals = np.abs(y_true - y_pred)
    return {
        "spearman": round(_spearman(y_true, y_pred), 4),
        "pearson": round(_pearson(y_true, y_pred), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "residual_p90": round(float(np.quantile(residuals, 0.9)), 4),
        "residual_p50": round(float(np.quantile(residuals, 0.5)), 4),
        "outcome_sd": round(float(np.std(y_true)), 4),
    }


def train_regression(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    model: str = "gbr",
    test_size: float = 0.3,
    cross_validate: int = 0,
    intervals: bool = True,
    **params: Any,
) -> TrainingResult:
    """Fit a regressor on ``X``/``y`` and score it on a held-out split.

    The split is random rather than stratified, because the target is
    continuous. ``metrics`` carries Spearman's rho first: the growth values are
    normalised residuals whose absolute scale means little, so how well the
    model *ranks* isolates is what the paper reports and what a user can act on.
    """
    spec = resolve_regressor(model)
    if not 0.0 < test_size < 1.0:
        raise InputError("--test-size must be between 0 and 1 (it is the held-out fraction).")
    values = y.to_numpy(dtype=np.float64)
    if len(values) < 10:
        raise InputError(
            f"Only {len(values)} isolates have this measurement; at least 10 are "
            "needed to train and score a regression model."
        )
    if float(np.std(values)) == 0.0:
        raise InputError(
            "Every isolate has the same measurement for this condition, so there "
            "is nothing to learn."
        )

    pipeline = build_regressor(spec, **params)
    X_train, X_test, y_train, y_test = train_test_split(
        X.to_numpy(dtype=np.float32),
        values,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )
    started = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - started

    y_pred = np.asarray(pipeline.predict(X_test), dtype=np.float64).ravel()
    metrics = _regression_metrics(y_test, y_pred)
    metrics["fit_seconds"] = round(elapsed, 2)
    metrics["test_size"] = test_size
    metrics["baseline_mae"] = round(
        float(mean_absolute_error(y_test, np.full_like(y_test, float(np.mean(y_train))))), 4
    )

    extras: dict[str, Any] = {}
    if intervals and spec.key == "gbr":
        for name, quantile in (("q05", 0.05), ("q95", 0.95)):
            companion = Pipeline([("model", _build_quantile_gbr(quantile=quantile, **params))])
            companion.fit(X_train, y_train)
            extras[name] = companion
        low = np.asarray(extras["q05"].predict(X_test), dtype=float)
        high = np.asarray(extras["q95"].predict(X_test), dtype=float)
        inside = np.mean((y_test >= low) & (y_test <= high))
        metrics["interval"] = {
            "kind": "quantile regression (5th-95th percentile)",
            "nominal_coverage": 0.9,
            "observed_coverage": round(float(inside), 4),
            "median_width": round(float(np.median(high - low)), 4),
        }

    if cross_validate and cross_validate > 1:
        splitter = KFold(n_splits=int(cross_validate), shuffle=True, random_state=RANDOM_STATE)
        folds = []
        matrix = X.to_numpy(dtype=np.float32)
        for train_idx, test_idx in splitter.split(matrix):
            fold = build_regressor(spec, **params)
            fold.fit(matrix[train_idx], values[train_idx])
            folds.append(
                _spearman(values[test_idx], np.asarray(fold.predict(matrix[test_idx])).ravel())
            )
        metrics["cross_validation"] = {
            "folds": int(cross_validate),
            "spearman_mean": round(float(np.mean(folds)), 4),
            "spearman_std": round(float(np.std(folds)), 4),
            "spearman_folds": [round(float(s), 4) for s in folds],
        }

    return TrainingResult(
        pipeline=pipeline,
        metrics=metrics,
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        extras=extras,
    )


def regression_interval(
    pipeline: Pipeline,
    values: np.ndarray,
    *,
    extras: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """A per-sample prediction interval, by whichever means the model supports.

    In order of preference: the two quantile regressors trained beside a boosted
    model; the spread of a random forest's own trees, which are draws from the
    same distribution; nothing, in which case the caller falls back to the width
    of the held-out residuals.
    """
    if extras and "q05" in extras and "q95" in extras:
        low = np.asarray(extras["q05"].predict(values), dtype=float)
        high = np.asarray(extras["q95"].predict(values), dtype=float)
        # A quantile model is fitted independently of its partner, so on a few
        # genomes the two can cross. Ordering them keeps the interval an interval.
        return np.minimum(low, high), np.maximum(low, high), "quantile regression"
    estimator = pipeline.named_steps.get("model")
    if isinstance(estimator, RandomForestRegressor):
        prepared = values
        if "scale" in pipeline.named_steps:
            prepared = pipeline.named_steps["scale"].transform(values)
        per_tree = np.stack([tree.predict(prepared) for tree in estimator.estimators_])
        return (
            np.quantile(per_tree, 0.05, axis=0),
            np.quantile(per_tree, 0.95, axis=0),
            "spread across the forest's trees",
        )
    return None


def regression_spread(pipeline: Pipeline, values: np.ndarray) -> np.ndarray | None:
    """Per-sample disagreement between the members of an ensemble regressor.

    For a random forest this is the standard deviation across its trees. For a
    boosted model the trees are not interchangeable, so the spread is taken over
    the last fifth of the boosting stages, which shows how settled the
    prediction was by the end of training. Linear models have no members and get
    ``None``; their interval comes from the held-out residuals instead.
    """
    estimator = pipeline.named_steps.get("model")
    if estimator is None:
        return None
    prepared = values
    if "scale" in pipeline.named_steps:
        prepared = pipeline.named_steps["scale"].transform(values)
    if isinstance(estimator, RandomForestRegressor):
        per_tree = np.stack([tree.predict(prepared) for tree in estimator.estimators_])
        return np.std(per_tree, axis=0)
    if isinstance(estimator, GradientBoostingRegressor):
        stages = list(estimator.staged_predict(prepared))
        if len(stages) < 5:
            return None
        tail = np.stack(stages[-max(2, len(stages) // 5) :])
        return np.std(tail, axis=0)
    return None
