"""PanPred: prediction of antibiotic resistance in *Escherichia coli* from pan-genome data.

See :mod:`panpred.cli` for the command line interface and :mod:`panpred.server`
for the graphical interface.
"""

from panpred._version import __version__

__all__ = ["__version__", "DRUGS", "DRUG_NAMES"]

#: Antibiotic codes used in the metadata file, in column order.
DRUGS = (
    "CTZ",
    "CTX",
    "AMP",
    "AMX",
    "AMC",
    "TZP",
    "CXM",
    "CET",
    "GEN",
    "TBM",
    "TMP",
    "CIP",
)

#: Human readable names for each antibiotic code.
DRUG_NAMES = {
    "CTZ": "Ceftazidime",
    "CTX": "Cefotaxime",
    "AMP": "Ampicillin",
    "AMX": "Amoxicillin",
    "AMC": "Co-amoxiclav (amoxicillin/clavulanate)",
    "TZP": "Piperacillin/tazobactam",
    "CXM": "Cefuroxime",
    "CET": "Cephalothin",
    "GEN": "Gentamicin",
    "TBM": "Tobramycin",
    "TMP": "Trimethoprim",
    "CIP": "Ciprofloxacin",
}

#: Broad class of each antibiotic, as used in the paper.
DRUG_CLASSES = {
    "CTZ": "Cephalosporin",
    "CTX": "Cephalosporin",
    "CXM": "Cephalosporin",
    "CET": "Cephalosporin",
    "AMP": "Penicillin",
    "AMX": "Penicillin",
    "AMC": "Penicillin + inhibitor",
    "TZP": "Penicillin + inhibitor",
    "GEN": "Aminoglycoside",
    "TBM": "Aminoglycoside",
    "TMP": "Antifolate",
    "CIP": "Fluoroquinolone",
}
