"""How sure is the model about one genome?

A single probability is not enough to act on in a clinical-adjacent setting, so
PanPred reports three different things that can make a call untrustworthy, and
keeps them separate because the remedies differ:

``ambiguity``
    The probability itself sits near 0.5. The model saw data like this and still
    cannot separate the classes.

``ensemble spread``
    Members of the ensemble disagree with each other. Where the model exposes its
    members -- the per-fold classifiers of a calibrated model, the trees of a
    random forest, the late stages of a boosted model -- their probabilities give
    an interval around the point estimate.

``feature coverage``
    The sample simply did not supply much of what the model was trained on, for
    instance because the reference panel covered few of its gene clusters. The
    probability may be confident and still meaningless.

Probabilities are also calibrated during training (see ``--calibrate``), because
the raw scores of boosted trees are famously over-confident and a number that is
going to be read as "87% likely resistant" should mean roughly that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

#: Below this feature coverage a prediction is flagged regardless of probability.
MIN_COVERAGE = 0.5
#: Within this distance of 0.5 a call is treated as "do not report".
ABSTAIN_MARGIN = 0.1


@dataclass
class UncertaintyEstimate:
    """Per-sample uncertainty, all arrays of length n_samples."""

    probability: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    spread: np.ndarray
    ambiguity: np.ndarray
    source: str
    n_members: int

    def bands(self, coverage: float) -> list[str]:
        """Plain-language confidence band per sample."""
        out = []
        for p, width in zip(self.probability, self.upper - self.lower):
            margin = abs(float(p) - 0.5)
            if coverage < MIN_COVERAGE:
                out.append("unreliable (low feature coverage)")
            elif margin < ABSTAIN_MARGIN:
                out.append("inconclusive")
            elif margin >= 0.35 and width <= 0.2:
                out.append("high")
            elif margin >= 0.2:
                out.append("moderate")
            else:
                out.append("low")
        return out


def _split_pipeline(pipeline) -> tuple[object, object]:
    """Return (transformer prefix, final estimator)."""
    if isinstance(pipeline, Pipeline):
        prefix = pipeline[:-1] if len(pipeline.steps) > 1 else None
        return prefix, pipeline.steps[-1][1]
    return None, pipeline


def member_probabilities(pipeline, X: np.ndarray) -> tuple[np.ndarray | None, str, int]:
    """Probabilities of resistance from each ensemble member, if available.

    Returns an ``(n_members, n_samples)`` array, a label naming where the
    members came from, and the member count.
    """
    prefix, estimator = _split_pipeline(pipeline)
    values = prefix.transform(X) if prefix is not None else X

    calibrated = getattr(estimator, "calibrated_classifiers_", None)
    if calibrated:
        members = []
        for member in calibrated:
            try:
                members.append(np.asarray(member.predict_proba(values))[:, 1])
            except Exception:  # pragma: no cover - defensive
                continue
        if members:
            return np.vstack(members), "calibration folds", len(members)

    trees = getattr(estimator, "estimators_", None)
    if trees is not None and hasattr(estimator, "n_estimators") and _is_forest(estimator):
        members = []
        for tree in np.ravel(trees)[:200]:
            try:
                members.append(np.asarray(tree.predict_proba(values))[:, 1])
            except Exception:  # pragma: no cover - defensive
                continue
        if members:
            return np.vstack(members), "forest trees", len(members)

    staged = getattr(estimator, "staged_predict_proba", None)
    if callable(staged):
        try:
            stages = [np.asarray(p)[:, 1] for p in staged(values)]
        except Exception:  # pragma: no cover - defensive
            stages = []
        if len(stages) >= 10:
            tail = stages[-max(10, len(stages) // 10) :]
            return np.vstack(tail), "late boosting stages", len(tail)

    return None, "", 0


def _is_forest(estimator) -> bool:
    name = type(estimator).__name__
    return "Forest" in name or "ExtraTrees" in name or "Bagging" in name


def estimate(pipeline, X: np.ndarray) -> UncertaintyEstimate:
    """Point probability plus an interval, for every sample in ``X``."""
    point = np.asarray(pipeline.predict_proba(X))[:, 1].astype(float)
    members, source, count = member_probabilities(pipeline, X)

    if members is not None and members.shape[0] >= 3:
        lower = np.percentile(members, 2.5, axis=0)
        upper = np.percentile(members, 97.5, axis=0)
        spread = members.std(axis=0)
    else:
        # With no ensemble to interrogate, fall back to the binomial standard
        # error of the point estimate over the training set size, which at least
        # widens the interval for small training sets.
        n = max(getattr(pipeline, "n_features_in_", 0), 1)
        se = np.sqrt(np.clip(point * (1 - point), 1e-9, None) / max(n, 1))
        lower = np.clip(point - 1.96 * se, 0.0, 1.0)
        upper = np.clip(point + 1.96 * se, 0.0, 1.0)
        spread = se
        source = source or "point estimate only"

    return UncertaintyEstimate(
        probability=point,
        lower=np.clip(lower, 0.0, 1.0),
        upper=np.clip(upper, 0.0, 1.0),
        spread=spread,
        ambiguity=1.0 - 2.0 * np.abs(point - 0.5),
        source=source,
        n_members=count,
    )


def wrap_calibrated(estimator, method: str = "sigmoid", folds: int = 5):
    """Wrap an estimator so its probabilities are calibrated by cross-validation.

    ``sigmoid`` (Platt scaling) is the default because it needs far fewer samples
    than isotonic regression, and several antibiotics here have only a few dozen
    isolates in the minority class.
    """
    if method in (None, "none", ""):
        return estimator
    if method not in ("sigmoid", "isotonic"):
        raise ValueError(f"Unknown calibration method {method!r}; use sigmoid, isotonic or none.")
    return CalibratedClassifierCV(estimator, method=method, cv=int(folds))
