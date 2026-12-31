"""Putting names to the gene clusters a model relies on.

Roary cluster identifiers are either a gene symbol (``marA``) or an anonymous
``group_1150``, neither of which tells a reader whether the model has latched
onto a known resistance determinant or onto something new. Three sources are
combined here:

1. **The AMR catalogue** shipped in ``panpred/resources/amr_catalogue.tsv``,
   built from the CARD/ARGannot and ResFinder screens of the same 1936 isolates
   that are distributed with this repository. A hit means the cluster name
   matches a gene that was actually detected as a resistance determinant in this
   collection, and the catalogue records which antibiotic class it confers.
2. **Gene family patterns** for the canonical acquired-resistance families
   (``bla``, ``tet``, ``sul``, ``dfr``, ``aac``/``aph``/``ant``, ``qnr``,
   ``mph``, ``erm``, ``cat``, ``mcr``, ``oqx``, ``floR``, ``catB`` ...) and the
   chromosomal loci whose variants drive resistance in *E. coli*
   (``gyrA``, ``parC``, ``marR``, ``acrAB``, ``tolC``, ``ompF`` ...). These catch
   alleles the screens missed.
3. **Roary's own annotation column**, when the user points PanPred at a
   ``gene_presence_absence.csv``.
"""

from __future__ import annotations

import csv
import functools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RESOURCE_DIR = Path(__file__).resolve().parent / "resources"
CATALOGUE_PATH = RESOURCE_DIR / "amr_catalogue.tsv"

#: family pattern -> (label, mechanism, antibiotics affected)
GENE_FAMILIES: list[tuple[str, str, str, str]] = [
    (r"^bla|_bla$|_Bla$|TEM|SHV|CTX-?M|OXA|CMY|AmpC|KPC|NDM|VIM|IMP",
     "beta-lactamase", "enzymatic hydrolysis", "penicillins, cephalosporins"),
    (r"^tet[A-Z]?|_Tet$", "tetracycline efflux/protection", "efflux or ribosomal protection", "tetracyclines"),
    (r"^sul\d?|Sul[IV]+", "dihydropteroate synthase", "target bypass", "sulphonamides"),
    (r"^dfr|^Dfr", "dihydrofolate reductase", "target bypass", "trimethoprim"),
    (r"^aac\(|^aph\(|^ant\(|^aad|^str[AB]|AGly", "aminoglycoside-modifying enzyme",
     "enzymatic modification", "aminoglycosides"),
    (r"^qnr|^qep|^oqx", "quinolone resistance (plasmid)", "target protection or efflux", "fluoroquinolones"),
    (r"^gyr[AB]$|^par[CE]$", "DNA gyrase / topoisomerase IV",
     "target-site mutation (chromosomal)", "fluoroquinolones"),
    (r"^mph|^erm|^msr", "macrolide resistance", "enzymatic modification or efflux", "macrolides"),
    (r"^cat[A-Z]?\d?$|^floR$|^cml", "phenicol resistance", "acetylation or efflux", "chloramphenicol, florfenicol"),
    (r"^mcr-?\d", "phosphoethanolamine transferase", "lipid A modification", "colistin"),
    (r"^acr[AB]|^tolC$|^mdt|^emrAB", "RND efflux pump", "multidrug efflux", "multiple classes"),
    (r"^mar[RAB]?$|^soxS$|^rob$", "global efflux regulator", "regulatory, upregulates efflux", "multiple classes"),
    (r"^omp[CF]$|^ompR$|^envZ$", "outer membrane porin", "reduced permeability", "beta-lactams, quinolones"),
    (r"^ampC$|^ampG$|^ampD", "AmpC regulation", "chromosomal beta-lactamase regulation", "cephalosporins"),
    (r"^fos[AB]", "fosfomycin resistance", "enzymatic inactivation", "fosfomycin"),
    (r"^van[A-Z]", "vancomycin resistance", "target modification", "glycopeptides"),
    (r"^int[I1-3]|^tnp|^IS\d|^Tn\d|transposase|integrase",
     "mobile element", "mobilises resistance cassettes", "linked determinants"),
]


@dataclass
class GeneAnnotation:
    """What is known about one gene cluster."""

    gene: str
    canonical: bool = False
    family: str = ""
    mechanism: str = ""
    confers_resistance_to: str = ""
    databases: str = ""
    catalogue_prevalence: int = 0
    product: str = ""
    sources: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "gene": self.gene,
            "canonical_resistance_gene": self.canonical,
            "family": self.family,
            "mechanism": self.mechanism,
            "confers_resistance_to": self.confers_resistance_to,
            "databases": self.databases,
            "catalogue_prevalence": self.catalogue_prevalence,
            "product": self.product,
            "annotation_sources": ",".join(self.sources),
        }


@functools.lru_cache(maxsize=1)
def load_catalogue() -> dict[str, dict]:
    """Load the bundled AMR catalogue, keyed by normalised gene name."""
    if not CATALOGUE_PATH.is_file():  # pragma: no cover - resource always shipped
        return {}
    catalogue: dict[str, dict] = {}
    with CATALOGUE_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            gene = row["gene"].strip()
            entry = {
                "gene": gene,
                "databases": row.get("databases", ""),
                "drugs": row.get("drugs", ""),
                "n_isolates": int(row.get("n_isolates") or 0),
            }
            catalogue[_normalise(gene)] = entry
    return catalogue


def _normalise(name: str) -> str:
    """Collapse the spelling differences between Roary, CARD and ResFinder."""
    text = str(name).strip().lower()
    text = re.sub(r"_(bla|agly|sul|tet|flq|phe|mls|tmt|ntmdt)$", "", text)
    text = re.sub(r"_(ecoli|e\.coli)$", "", text)
    text = re.sub(r"[^a-z0-9]+", "", text)
    text = re.sub(r"\d+$", "", text)
    return text


def _match_family(gene: str) -> tuple[str, str, str] | None:
    for pattern, label, mechanism, drugs in GENE_FAMILIES:
        if re.search(pattern, gene, flags=re.IGNORECASE):
            return label, mechanism, drugs
    return None


@functools.lru_cache(maxsize=4)
def _roary_products(path: str) -> dict[str, str]:
    """Gene -> Annotation, from a Roary ``gene_presence_absence.csv``."""
    frame = pd.read_csv(path, usecols=["Gene", "Annotation"], low_memory=False)
    return {
        str(g): str(a)
        for g, a in zip(frame["Gene"], frame["Annotation"])
        if isinstance(a, str) and a.strip()
    }


def annotate_gene(gene: str, roary_csv: str | os.PathLike[str] | None = None) -> GeneAnnotation:
    """Annotate a single gene cluster name."""
    result = GeneAnnotation(gene=str(gene))
    catalogue = load_catalogue()
    entry = catalogue.get(_normalise(gene))
    if entry:
        result.canonical = True
        result.databases = entry["databases"]
        result.confers_resistance_to = entry["drugs"]
        result.catalogue_prevalence = entry["n_isolates"]
        result.sources.append("AMR catalogue")

    family = _match_family(str(gene))
    if family:
        label, mechanism, drugs = family
        result.family = label
        result.mechanism = mechanism
        if not result.confers_resistance_to:
            result.confers_resistance_to = drugs
        if "mobile element" not in label:
            result.canonical = True
        result.sources.append("gene family pattern")

    if roary_csv:
        products = _roary_products(str(roary_csv))
        product = products.get(str(gene))
        if product:
            result.product = product
            result.sources.append("Roary annotation")
            if not result.family and re.search(
                r"resistance|beta-lactam|efflux|transferase|hydrolase",
                product,
                flags=re.IGNORECASE,
            ):
                result.family = "annotated as resistance-related"
                result.sources.append("annotation keyword")

    if not result.sources:
        result.sources.append("unannotated")
        if str(gene).startswith("group_"):
            result.product = "hypothetical / uncharacterised cluster"
    return result


def annotate_genes(
    genes: list[str], roary_csv: str | os.PathLike[str] | None = None
) -> pd.DataFrame:
    """Annotate many gene clusters, returning one row each."""
    records = [annotate_gene(g, roary_csv).to_dict() for g in genes]
    return pd.DataFrame(records)


def catalogue_size() -> int:
    return len(load_catalogue())
