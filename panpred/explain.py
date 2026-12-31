"""Which genes drive a prediction, and what do they travel with?

Three questions are answered here, each a separate concern:

**Which features matter?**
    SHAP values when the ``shap`` package is installed (``pip install
    panpred[explain]``), because for tree ensembles they are exact, additive and
    signed -- they say whether a gene pushed *towards* resistance, which
    impurity importance cannot. Without ``shap``, PanPred falls back to
    permutation importance, and to the model's built-in importance as a last
    resort. The report always records which method produced it.

**Do those features travel together?**
    Accessory genes on the same plasmid or integron are inherited as a block, so
    a model will spread credit across all of them and a naive top-20 list reads
    as twenty independent findings when it is really two. Features are therefore
    clustered by the correlation of their presence/absence across the training
    isolates, and each cluster gets a linkage-group number.

**Are they lineage markers or resistance genes?**
    A gene that is present in exactly one sequence cluster may be predictive
    only because that lineage happens to be resistant. Each feature is tested for
    association with the population structure (Cramer's V over the lineage
    labels) and the report says how concentrated it is in a single lineage.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from panpred.annotate import annotate_gene
from panpred.errors import InputError

#: Presence/absence correlation above which two clusters are called linked.
LINKAGE_THRESHOLD = 0.8
#: Cramer's V above which a feature is called lineage-associated.
LINEAGE_THRESHOLD = 0.5


# --------------------------------------------------------------------- SHAP
@dataclass
class ImportanceResult:
    """Ranked feature importances and how they were computed."""

    table: pd.DataFrame
    method: str
    notes: list[str] = field(default_factory=list)


def shap_available() -> bool:
    try:  # pragma: no cover - depends on the environment
        import shap  # noqa: F401

        return True
    except ImportError:
        return False


def _final_estimator(pipeline):
    from sklearn.pipeline import Pipeline

    if isinstance(pipeline, Pipeline):
        prefix = pipeline[:-1] if len(pipeline.steps) > 1 else None
        return prefix, pipeline.steps[-1][1]
    return None, pipeline


def _unwrap_calibrated(estimator):
    """Return the first base estimator inside a CalibratedClassifierCV."""
    calibrated = getattr(estimator, "calibrated_classifiers_", None)
    if calibrated:
        base = getattr(calibrated[0], "estimator", None)
        if base is not None:
            return base
    return estimator


def shap_importance(
    pipeline,
    X: pd.DataFrame,
    *,
    max_samples: int = 200,
) -> ImportanceResult | None:
    """Mean absolute SHAP value per feature, signed by mean effect direction."""
    try:  # pragma: no cover - optional dependency
        import shap
    except ImportError:
        return None

    prefix, estimator = _final_estimator(pipeline)
    estimator = _unwrap_calibrated(estimator)
    sample = X.sample(n=min(max_samples, len(X)), random_state=0) if len(X) > max_samples else X
    values_in = prefix.transform(sample.to_numpy(dtype=np.float32)) if prefix is not None else sample.to_numpy(dtype=np.float32)

    try:
        explainer = shap.TreeExplainer(estimator)
        raw = explainer.shap_values(values_in)
    except Exception:  # pragma: no cover - non-tree model
        try:
            explainer = shap.LinearExplainer(estimator, values_in)
            raw = explainer.shap_values(values_in)
        except Exception:
            return None

    array = np.asarray(raw)
    if array.ndim == 3:  # (samples, features, classes) or (classes, samples, features)
        array = array[..., -1] if array.shape[-1] <= 4 else array[-1]
    if array.ndim != 2 or array.shape[1] != X.shape[1]:
        return None

    mean_abs = np.abs(array).mean(axis=0)
    mean_signed = array.mean(axis=0)
    table = pd.DataFrame(
        {
            "feature": list(X.columns),
            "importance": mean_abs,
            "mean_shap": mean_signed,
            "direction": ["towards resistance" if v > 0 else "towards susceptibility" for v in mean_signed],
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    return ImportanceResult(
        table=table,
        method=f"SHAP (mean |value| over {len(sample)} isolates)",
        notes=[f"shap {shap.__version__}"],
    )


def permutation_importance_table(
    pipeline, X: pd.DataFrame, y: pd.Series, *, n_repeats: int = 5, top: int = 200
) -> ImportanceResult:
    """Permutation importance, restricted to the features the model already uses.

    Permuting 17,000 columns five times each is not affordable, so the candidate
    set is first narrowed with the model's built-in importance and only those
    columns are permuted.
    """
    from sklearn.inspection import permutation_importance

    builtin = builtin_importance(pipeline, list(X.columns))
    candidates = list(builtin.table["feature"].head(top)) if not builtin.table.empty else list(X.columns[:top])
    index = [X.columns.get_loc(c) for c in candidates]

    result = permutation_importance(
        pipeline,
        X.to_numpy(dtype=np.float32),
        y.to_numpy(dtype=np.int64),
        n_repeats=n_repeats,
        random_state=0,
        scoring="balanced_accuracy",
        n_jobs=1,
        max_samples=min(len(X), 400),
    )
    table = pd.DataFrame(
        {
            "feature": candidates,
            "importance": result.importances_mean[index],
            "importance_std": result.importances_std[index],
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    return ImportanceResult(
        table=table,
        method=f"permutation importance (balanced accuracy, {n_repeats} repeats)",
        notes=[f"candidates pre-screened to the top {len(candidates)} by built-in importance"],
    )


def builtin_importance(pipeline, columns: Sequence[str]) -> ImportanceResult:
    """The model's own importance measure, where it has one."""
    _, estimator = _final_estimator(pipeline)
    estimator = _unwrap_calibrated(estimator)
    values: np.ndarray | None = None
    method = ""
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        method = "impurity decrease"
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
        method = "absolute logistic coefficient"
    if values is None or values.size != len(columns):
        return ImportanceResult(table=pd.DataFrame(columns=["feature", "importance"]), method="unavailable")
    table = pd.DataFrame({"feature": list(columns), "importance": values}).sort_values(
        "importance", ascending=False, ignore_index=True
    )
    return ImportanceResult(table=table, method=method)


def rank_features(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    method: str = "auto",
) -> ImportanceResult:
    """Rank features by the best method available."""
    if method not in ("auto", "shap", "permutation", "builtin"):
        raise InputError("--importance must be auto, shap, permutation or builtin.")
    if method in ("auto", "shap"):
        result = shap_importance(pipeline, X)
        if result is not None:
            return result
        if method == "shap":
            raise InputError(
                "SHAP values were requested but the 'shap' package is not "
                "installed, or this model is not supported by it. Install with "
                "'pip install panpred[explain]' or use --importance permutation."
            )
    if method in ("auto", "permutation"):
        try:
            return permutation_importance_table(pipeline, X, y)
        except Exception as exc:  # pragma: no cover - fall through to builtin
            fallback = builtin_importance(pipeline, list(X.columns))
            fallback.notes.append(f"permutation importance failed: {exc}")
            return fallback
    return builtin_importance(pipeline, list(X.columns))


# ------------------------------------------------------------------ linkage
def linkage_groups(
    presence: pd.DataFrame, *, threshold: float = LINKAGE_THRESHOLD
) -> dict[str, int]:
    """Group features whose presence/absence patterns co-occur.

    Single-linkage over the absolute Pearson correlation. Groups are numbered
    from 1 in decreasing size; a feature that is linked to nothing gets 0.
    """
    columns = list(presence.columns)
    if len(columns) < 2:
        return {c: 0 for c in columns}

    matrix = presence.to_numpy(dtype=np.float64)
    # Constant columns have no correlation; exclude them up front.
    varying = matrix.std(axis=0) > 0
    correlation = np.zeros((len(columns), len(columns)))
    if varying.sum() > 1:
        sub = np.corrcoef(matrix[:, varying], rowvar=False)
        sub = np.nan_to_num(sub)
        idx = np.where(varying)[0]
        correlation[np.ix_(idx, idx)] = sub

    parent = list(range(len(columns)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            if abs(correlation[i, j]) >= threshold:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)

    members: dict[int, list[int]] = {}
    for i in range(len(columns)):
        members.setdefault(find(i), []).append(i)

    groups = {c: 0 for c in columns}
    ranked = sorted((m for m in members.values() if len(m) > 1), key=len, reverse=True)
    for number, group in enumerate(ranked, start=1):
        for i in group:
            groups[columns[i]] = number
    return groups


# ------------------------------------------------------------------ lineage
def _cramers_v(chi2: float, n: int, shape: tuple[int, int]) -> float:
    """Cramer's V with Bergsma's bias correction.

    The correction matters here: the population structure can hold hundreds of
    lineages, and uncorrected V rises with the number of categories, so every
    gene comes out "lineage-associated" whether or not it really is. The
    correction subtracts the association expected by chance for a table of this
    size.
    """
    if n <= 1:
        return 0.0
    rows, columns = shape
    phi2 = chi2 / n
    phi2_corrected = max(0.0, phi2 - ((columns - 1) * (rows - 1)) / (n - 1))
    rows_corrected = rows - ((rows - 1) ** 2) / (n - 1)
    columns_corrected = columns - ((columns - 1) ** 2) / (n - 1)
    denominator = min(rows_corrected - 1, columns_corrected - 1)
    if denominator <= 0:
        return 0.0
    return round(float(np.sqrt(phi2_corrected / denominator)), 4)


def lineage_association(
    presence: pd.DataFrame,
    lineages: pd.Series,
) -> pd.DataFrame:
    """Test each feature for association with the population structure.

    Returns Cramer's V, the chi-square p-value, the lineage that carries most of
    the feature's occurrences, and what fraction of them that lineage accounts
    for -- the quantity that actually matters when deciding whether a hit is a
    resistance determinant or a lineage marker.
    """
    from scipy.stats import chi2_contingency

    shared = presence.index.intersection(lineages.index)
    if len(shared) < 10:
        raise InputError(
            "Fewer than 10 isolates are shared between the feature table and the "
            "population structure file, which is too few to test association."
        )
    presence = presence.loc[shared]
    labels = lineages.loc[shared].astype(str)

    records = []
    for name in presence.columns:
        column = presence[name].astype(int)
        table = pd.crosstab(column, labels)
        if table.shape[0] < 2 or table.shape[1] < 2:
            records.append(
                {
                    "feature": name,
                    "cramers_v": 0.0,
                    "p_value": 1.0,
                    "top_lineage": "",
                    "top_lineage_share": 0.0,
                    "n_lineages_carrying": 0,
                    "lineage_marker": False,
                }
            )
            continue
        chi2, p, _, _ = chi2_contingency(table)
        n = int(table.to_numpy().sum())
        v = _cramers_v(chi2, n, table.shape)

        carriers = labels[column == 1]
        counts = carriers.value_counts()
        share = float(counts.iloc[0] / counts.sum()) if len(counts) else 0.0
        records.append(
            {
                "feature": name,
                "cramers_v": v,
                "p_value": float(p),
                "top_lineage": str(counts.index[0]) if len(counts) else "",
                "top_lineage_share": round(share, 4),
                "n_lineages_carrying": int(len(counts)),
                "lineage_marker": bool(v >= LINEAGE_THRESHOLD or share >= 0.9),
            }
        )
    return pd.DataFrame(records)


def lineage_resistance_profile(
    labels: pd.Series, lineages: pd.Series, *, min_isolates: int = 5
) -> pd.DataFrame:
    """Resistance prevalence per lineage, so hits can be read in context."""
    shared = labels.index.intersection(lineages.index)
    frame = pd.DataFrame(
        {"phenotype": labels.loc[shared].astype(int), "lineage": lineages.loc[shared].astype(str)}
    )
    grouped = frame.groupby("lineage")["phenotype"].agg(["count", "sum", "mean"])
    grouped = grouped[grouped["count"] >= min_isolates]
    grouped = grouped.rename(
        columns={"count": "n_isolates", "sum": "n_resistant", "mean": "resistance_rate"}
    )
    grouped["resistance_rate"] = grouped["resistance_rate"].round(4)
    return grouped.sort_values("n_isolates", ascending=False).reset_index()


# ------------------------------------------------------------------- report
def build_report(
    *,
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    drug: str,
    top: int = 25,
    importance_method: str = "auto",
    lineages: pd.Series | None = None,
    roary_csv: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """The full "which genes and why" report, as a JSON-friendly dict."""
    importance = rank_features(pipeline, X, y, method=importance_method)
    table = importance.table.head(top).copy()
    if table.empty:
        return {
            "drug": drug,
            "importance_method": importance.method,
            "features": [],
            "notes": importance.notes + ["This model exposes no feature importances."],
        }

    features = [str(f) for f in table["feature"]]
    gene_features = [f for f in features if f != "Year" and not str(f).startswith("cutoff")]

    # Prevalence of each feature among resistant and susceptible isolates.
    prevalence = {}
    for feature in features:
        if feature not in X.columns:
            continue
        column = X[feature]
        prevalence[feature] = {
            "prevalence_resistant": round(float(column[y == 1].mean()), 4),
            "prevalence_susceptible": round(float(column[y == 0].mean()), 4),
        }

    groups = linkage_groups(X[gene_features]) if len(gene_features) > 1 else {}

    lineage_table = pd.DataFrame()
    lineage_profile = pd.DataFrame()
    notes = list(importance.notes)
    if lineages is not None and gene_features:
        try:
            lineage_table = lineage_association(X[gene_features], lineages)
            lineage_profile = lineage_resistance_profile(y, lineages)
        except Exception as exc:
            notes.append(f"Lineage association could not be computed: {exc}")

    lineage_lookup = (
        {row["feature"]: row for _, row in lineage_table.iterrows()} if not lineage_table.empty else {}
    )

    records = []
    for rank, row in enumerate(table.itertuples(index=False), start=1):
        feature = str(row.feature)
        annotation = annotate_gene(feature, roary_csv) if feature in gene_features else None
        record: dict[str, Any] = {
            "rank": rank,
            "feature": feature,
            "importance": float(row.importance),
        }
        if hasattr(row, "mean_shap"):
            record["mean_shap"] = float(row.mean_shap)
            record["direction"] = str(row.direction)
        if hasattr(row, "importance_std"):
            record["importance_std"] = float(row.importance_std)
        record.update(prevalence.get(feature, {}))
        record["linkage_group"] = int(groups.get(feature, 0))
        if annotation is not None:
            record.update(annotation.to_dict())
        info = lineage_lookup.get(feature)
        if info is not None:
            record.update(
                {
                    "lineage_cramers_v": float(info["cramers_v"]),
                    "lineage_p_value": float(info["p_value"]),
                    "top_lineage": info["top_lineage"],
                    "top_lineage_share": float(info["top_lineage_share"]),
                    "n_lineages_carrying": int(info["n_lineages_carrying"]),
                    "lineage_marker": bool(info["lineage_marker"]),
                }
            )
        records.append(record)

    n_canonical = sum(1 for r in records if r.get("canonical_resistance_gene"))
    n_lineage = sum(1 for r in records if r.get("lineage_marker"))
    n_groups = len({r["linkage_group"] for r in records if r["linkage_group"]})

    return {
        "drug": drug,
        "importance_method": importance.method,
        "n_features_considered": int(X.shape[1]),
        "features": records,
        "linkage": {
            "threshold": LINKAGE_THRESHOLD,
            "n_groups_in_top": n_groups,
            "groups": _group_members(groups),
        },
        "lineage_resistance": lineage_profile.to_dict(orient="records")
        if not lineage_profile.empty
        else [],
        "summary": {
            "top_features": len(records),
            "canonical_resistance_genes": n_canonical,
            "lineage_markers": n_lineage,
            "linkage_groups": n_groups,
        },
        "notes": notes,
    }


def _group_members(groups: dict[str, int]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for feature, number in groups.items():
        if number:
            out.setdefault(str(number), []).append(feature)
    return out
