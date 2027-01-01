"""Growth under sub-inhibitory antimicrobial concentrations.

PanPred's original question is binary: resistant or susceptible at a clinical
breakpoint. This module adds the question asked by Benkwitz-Bedford, Shawa,
Jamrozy, ... and Moradigaravand, *mSystems* 6(4): e00346-21 -- *how well does
this isolate grow when the drug is present below the inhibitory concentration?*
That answer is a number rather than a label, so it is a regression, and it is
measured two ways: growth yield (how much biomass) and doubling time (how fast).

The work behind it lived in two repositories of its own,
``DaneshMoradigaravand/AMR_Prediction`` (an R/Shiny front end over ``gbm``) and
``DaneshMoradigaravand/TransPred_ML`` (the analysis code and input tables).
Both are now merged into PanPred; see ``docs/GROWTH.md``.

Three things are worth knowing before reading the numbers:

* The measurements are normalised residuals, not raw optical densities. Their
  absolute size means little; their *order* is the signal, which is why
  Spearman's rho is the headline metric.
* A *lower* doubling time means faster growth, so for that assay a high
  prediction is a worse-performing isolate. :func:`describe_assay` says so in
  the output rather than leaving the user to work it out.
* The concentrations are specific to the drug. "High" for ciprofloxacin is
  0.008 ug/ml and for kanamycin 16 ug/ml; both are below the concentration that
  stops growth, which is the whole point of the experiment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from panpred.errors import InputError

#: The two growth measurements, keyed by the name PanPred uses on the command
#: line. ``column`` is the spelling inside the published outcome table.
ASSAYS: dict[str, dict[str, str]] = {
    "yield": {
        "column": "GrowthYield",
        "label": "Growth yield",
        "units": "normalised residual",
        "direction": "higher is more growth",
    },
    "doubling": {
        "column": "DoublingTime",
        "label": "Doubling time",
        "units": "normalised residual",
        "direction": "higher is slower growth",
    },
}

ASSAY_ALIASES = {
    **{key: key for key in ASSAYS},
    "growthyield": "yield",
    "growth_yield": "yield",
    "growth": "yield",
    "biomass": "yield",
    "doublingtime": "doubling",
    "doubling_time": "doubling",
    "generation": "doubling",
    "generation_time": "doubling",
    "generationtime": "doubling",
    "rate": "doubling",
}

#: The six antimicrobials assayed, with the three sub-inhibitory concentrations
#: used for each, in ug/ml, lowest first. These are the concentrations in the
#: published table; they are not interchangeable between drugs.
CONCENTRATIONS: dict[str, tuple[str, str, str]] = {
    "CAM": ("0.5", "1", "2"),
    "CIP": ("0.002", "0.004", "0.008"),
    "CTX": ("0.5", "1", "2"),
    "KAN": ("4", "8", "16"),
    "TET": ("0.3", "0.6", "1.25"),
    "TRIM": ("0.125", "0.25", "0.5"),
}

#: Full names, so output does not assume the reader knows the abbreviations.
GROWTH_DRUG_NAMES: dict[str, str] = {
    "CAM": "Chloramphenicol",
    "CIP": "Ciprofloxacin",
    "CTX": "Cefotaxime",
    "KAN": "Kanamycin",
    "TET": "Tetracycline",
    "TRIM": "Trimethoprim",
    "NONE": "No antimicrobial (control)",
}

GROWTH_DRUG_CLASSES: dict[str, str] = {
    "CAM": "Phenicol",
    "CIP": "Fluoroquinolone",
    "CTX": "Third-generation cephalosporin",
    "KAN": "Aminoglycoside",
    "TET": "Tetracycline",
    "TRIM": "Folate pathway antagonist",
    "NONE": "",
}

LEVELS = ("low", "medium", "high")

#: The drug-free control, spelled as the published table spells it (the
#: misspelling is in the source data and is matched, not corrected, on input).
CONTROL_COLUMN = "NoAntimicrbial"
CONTROL_KEY = "NONE"

_ID_COLUMNS = ("Sample_Identification", "name", "sample", "Sample", "Lane", "isolate")


def resolve_assay(name: str) -> str:
    """Look an assay up by any of its accepted names."""
    key = ASSAY_ALIASES.get(str(name).strip().lower().replace("-", "_"))
    if key is None:
        raise InputError(
            f"Unknown assay {name!r}. Choose 'yield' (growth yield) or "
            "'doubling' (doubling time)."
        )
    return key


def describe_assay(assay: str) -> str:
    """One line describing an assay and which direction is good."""
    spec = ASSAYS[resolve_assay(assay)]
    return f"{spec['label']} ({spec['direction']})"


def resolve_drug(name: str) -> str:
    """Normalise an antimicrobial code, accepting the control by several names."""
    text = str(name).strip().upper().replace("-", "").replace("_", "")
    if text in ("NONE", "CONTROL", "NOANTIMICROBIAL", "NOANTIMICRBIAL", "NODRUG"):
        return CONTROL_KEY
    aliases = {
        "CHLORAMPHENICOL": "CAM",
        "CHL": "CAM",
        "CIPROFLOXACIN": "CIP",
        "CEFOTAXIME": "CTX",
        "KANAMYCIN": "KAN",
        "TETRACYCLINE": "TET",
        "TRIMETHOPRIM": "TRIM",
        "TMP": "TRIM",
    }
    text = aliases.get(text, text)
    if text not in CONCENTRATIONS and text != CONTROL_KEY:
        raise InputError(
            f"No growth measurements for {name!r}. The assayed antimicrobials are "
            f"{', '.join(sorted(CONCENTRATIONS))}, or 'none' for the drug-free control."
        )
    return text


def resolve_level(level: str | int | None, drug: str) -> str:
    """Normalise a concentration to ``low``/``medium``/``high``.

    A number is accepted too, and matched against the concentrations actually
    used for that drug, so ``--concentration 0.008`` works as well as
    ``--concentration high``.
    """
    if drug == CONTROL_KEY:
        return ""
    if level is None:
        raise InputError(
            f"Choose a concentration for {drug}: low, medium or high "
            f"({', '.join(CONCENTRATIONS[drug])} ug/ml)."
        )
    text = str(level).strip().lower()
    if text in LEVELS:
        return text
    # Deliberately no 1/2/3 aliases for the three levels: "2" is a real
    # concentration for cefotaxime and chloramphenicol, so a bare number is read
    # as ug/ml below and never as an ordinal. Otherwise
    # "--concentration 2" would mean 2 ug/ml for one drug and the middle
    # concentration for another.
    aliases = {"l": "low", "m": "medium", "mid": "medium", "h": "high"}
    if text in aliases:
        return aliases[text]
    for name, value in zip(LEVELS, CONCENTRATIONS[drug]):
        if text == value or _float_or_none(text) == _float_or_none(value):
            return name
    raise InputError(
        f"Unknown concentration {level!r} for {drug}. Use low, medium or high, or "
        f"one of {', '.join(CONCENTRATIONS[drug])} ug/ml."
    )


def _float_or_none(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def concentration_of(drug: str, level: str) -> str:
    """The concentration in ug/ml for a drug and a level."""
    if drug == CONTROL_KEY or not level:
        return ""
    return CONCENTRATIONS[drug][LEVELS.index(level)]


def condition_key(assay: str, drug: str, level: str) -> str:
    """The short name PanPred uses for one assay/drug/concentration, e.g.
    ``yield:CTX:high``. Used for column names and model file names."""
    assay = resolve_assay(assay)
    drug = resolve_drug(drug)
    if drug == CONTROL_KEY:
        return f"{assay}:{CONTROL_KEY}"
    return f"{assay}:{drug}:{resolve_level(level, drug)}"


def outcome_column(assay: str, drug: str, level: str) -> str:
    """The column in the published outcome table for one condition."""
    assay = resolve_assay(assay)
    drug = resolve_drug(drug)
    stem = ASSAYS[assay]["column"]
    if drug == CONTROL_KEY:
        return f"Median_{stem}_{CONTROL_COLUMN}"
    return f"Median_{stem}_{drug}_{concentration_of(drug, resolve_level(level, drug))}"


def every_condition(*, include_control: bool = True) -> list[tuple[str, str, str]]:
    """Every (assay, drug, level) the published data covers, in a stable order."""
    out: list[tuple[str, str, str]] = []
    for assay in ASSAYS:
        for drug in sorted(CONCENTRATIONS):
            for level in LEVELS:
                out.append((assay, drug, level))
        if include_control:
            out.append((assay, CONTROL_KEY, ""))
    return out


# --------------------------------------------------------------------- input


def _index_by_sample(frame: pd.DataFrame, what: str) -> pd.DataFrame:
    """Move whichever column holds the sample identifier into the index."""
    for candidate in _ID_COLUMNS:
        if candidate in frame.columns:
            frame = frame.set_index(candidate)
            frame.index = frame.index.astype(str).str.strip()
            frame.index.name = "sample"
            return frame
    if frame.index.name or not isinstance(frame.index, pd.RangeIndex):
        frame.index = frame.index.astype(str).str.strip()
        frame.index.name = "sample"
        return frame
    raise InputError(
        f"The {what} table has no sample identifier column. Expected one of: "
        f"{', '.join(_ID_COLUMNS)}."
    )


def read_outcomes(path: str) -> pd.DataFrame:
    """Read the published growth measurements.

    Accepts the supplementary table as published (``SupplementalTableS1.csv``),
    which is Latin-1 encoded and carries provider and accession columns
    alongside the measurements. Returns one column per condition, named with
    :func:`condition_key`.
    """
    frame = _read_table(path, what="growth measurement")
    frame = _index_by_sample(frame, "growth measurement")
    measured = [c for c in frame.columns if str(c).startswith("Median_")]
    if not measured:
        raise InputError(
            f"{path} has no 'Median_...' measurement columns, so it does not look "
            "like a growth outcome table. The published one is SupplementalTableS1.csv."
        )
    renamed: dict[str, str] = {}
    for column in measured:
        key = _key_from_outcome_column(str(column))
        if key:
            renamed[str(column)] = key
    out = frame[list(renamed)].rename(columns=renamed).apply(
        pd.to_numeric, errors="coerce"
    )
    return out.loc[:, ~out.columns.duplicated()]


def _key_from_outcome_column(column: str) -> str | None:
    match = re.fullmatch(r"Median_(DoublingTime|GrowthYield)_(.+)", column)
    if not match:
        return None
    assay = "doubling" if match.group(1) == "DoublingTime" else "yield"
    rest = match.group(2)
    if rest == CONTROL_COLUMN:
        return f"{assay}:{CONTROL_KEY}"
    drug, _, concentration = rest.rpartition("_")
    drug = drug.upper()
    if drug not in CONCENTRATIONS:
        return None
    try:
        level = LEVELS[[float(c) for c in CONCENTRATIONS[drug]].index(float(concentration))]
    except ValueError:
        return None
    return f"{assay}:{drug}:{level}"


def read_resistome(path: str) -> pd.DataFrame:
    """Read an ARIBA resistance-gene presence table.

    This is the predictor set the growth models ship with: one row per isolate,
    one column per resistance gene, 1 where ARIBA called the gene present. The
    published file names its columns ``<gene>.match``; that suffix is stripped so
    the gene names read the same way they do everywhere else in PanPred.
    """
    frame = _read_table(path, what="resistome")
    frame = _index_by_sample(frame, "resistome")
    frame = frame.rename(columns=lambda c: re.sub(r"\.(match|assembled|ctgs)$", "", str(c)))
    frame = frame.loc[:, ~frame.columns.duplicated()]
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    unreadable = [c for c in numeric.columns if numeric[c].isna().all()]
    numeric = numeric.drop(columns=unreadable)
    if numeric.empty:
        raise InputError(
            f"{path} has no numeric gene columns. A resistome table holds one "
            "column per gene, with 1 for present and 0 for absent."
        )
    return (numeric.fillna(0) > 0).astype(np.int8)


def _read_table(path: str, *, what: str) -> pd.DataFrame:
    """Read a CSV or TSV, tolerating the encodings these files arrive in."""
    separator = "\t" if str(path).lower().endswith((".tsv", ".tab", ".txt")) else ","
    last: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, sep=separator, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:  # published tables are Latin-1
            last = exc
        except FileNotFoundError as exc:
            raise InputError(f"No {what} file at {path}.") from exc
        except Exception as exc:  # pragma: no cover - malformed file
            raise InputError(f"{path} could not be read as a {what} table: {exc}") from exc
    raise InputError(f"{path} could not be decoded as text: {last}")


@dataclass
class GrowthMatrix:
    """A predictor matrix and one growth measurement, on the same isolates."""

    X: pd.DataFrame
    y: pd.Series
    assay: str
    drug: str
    level: str
    dropped: dict[str, int]

    @property
    def condition(self) -> str:
        return condition_key(self.assay, self.drug, self.level)


def build_growth_matrix(
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    assay: str,
    drug: str,
    level: str | None = None,
    min_prevalence: int = 5,
) -> GrowthMatrix:
    """Join predictors to one measurement, keeping isolates that have both.

    ``min_prevalence`` drops genes seen in fewer than that many of the retained
    isolates. A gene present in one genome cannot support an estimate, and
    leaving it in only widens the model's feature space.
    """
    assay = resolve_assay(assay)
    drug = resolve_drug(drug)
    level = resolve_level(level, drug) if drug != CONTROL_KEY else ""
    key = condition_key(assay, drug, level)
    if key not in outcomes.columns:
        raise InputError(
            f"The growth table has no measurement for {key}. It has: "
            f"{', '.join(sorted(outcomes.columns)[:8])}..."
        )

    target = pd.to_numeric(outcomes[key], errors="coerce").dropna()
    # An identifier that appears twice in the predictor table cannot be matched
    # to one measurement: in the published resistome table 23 identifiers repeat
    # and none of the repeats agree on their gene calls, so there is no
    # defensible way to pick one. Those isolates are dropped and counted.
    ambiguous = sorted(set(features.index[features.index.duplicated()]))
    features = features[~features.index.duplicated(keep=False)]
    target = target[~target.index.duplicated(keep="first")]
    shared = [s for s in features.index if s in set(target.index)]
    if not shared:
        raise InputError(
            "No isolate appears in both the predictor table and the growth table. "
            f"Predictors name samples like {list(features.index[:2])} and the growth "
            f"table like {list(target.index[:2])}."
        )
    X = features.loc[shared].apply(pd.to_numeric, errors="coerce").fillna(0)
    y = target.loc[shared].astype(float)

    dropped = {
        "no_measurement": int(len(features.index) - len(shared)),
        "no_predictors": int(len(target.index) - len(shared)),
        "ambiguous_samples": len(ambiguous),
    }
    if min_prevalence and min_prevalence > 0:
        keep = X.columns[(X > 0).sum(axis=0) >= int(min_prevalence)]
        dropped["rare_features"] = int(X.shape[1] - len(keep))
        X = X[keep]
    if X.shape[1] == 0:
        raise InputError(
            f"No gene is present in at least {min_prevalence} of the "
            f"{len(shared)} isolates, so there is nothing to train on. Lower "
            "--min-prevalence."
        )
    return GrowthMatrix(X=X, y=y, assay=assay, drug=drug, level=level, dropped=dropped)
