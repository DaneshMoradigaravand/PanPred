"""Shared fixtures: a small synthetic collection that behaves like the real one.

The real dataset is 1,936 isolates by 17,198 gene clusters and takes minutes to
load, which is no basis for a test suite. These fixtures build a miniature
version with the same structure and a resistance phenotype that genuinely
depends on two "resistance genes", so a model that learns nothing fails the
tests.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

N_ISOLATES = 120
N_GENES = 60
RESISTANCE_GENES = ("blaTEM", "dfrA")


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(20181201)


@pytest.fixture(scope="session")
def collection(rng) -> dict:
    """A synthetic collection: metadata, gene table and population structure."""
    isolates = [f"iso_{i:04d}" for i in range(N_ISOLATES)]
    genes = [f"group_{i}" for i in range(N_GENES - 4)] + [
        "blaTEM",
        "dfrA",
        "gyrA",
        "yeiU",
    ]

    matrix = rng.integers(0, 2, size=(N_ISOLATES, N_GENES))
    frame = pd.DataFrame(matrix, index=isolates, columns=genes, dtype=np.int8)

    # Two lineages, with the resistance genes concentrated in one of them so the
    # lineage-association test has something real to find.
    lineage = np.array(["A"] * (N_ISOLATES // 2) + ["B"] * (N_ISOLATES - N_ISOLATES // 2))
    rng.shuffle(lineage)
    for gene in RESISTANCE_GENES:
        carried = (lineage == "A") & (rng.random(N_ISOLATES) < 0.8)
        frame[gene] = carried.astype(np.int8)
    # A cluster perfectly linked to blaTEM, as a plasmid-borne gene would be.
    frame["group_0"] = frame["blaTEM"]

    resistant = (frame["blaTEM"] | frame["dfrA"]).to_numpy().astype(bool)
    # 5% label noise, because a perfectly separable problem is not a test.
    flip = rng.random(N_ISOLATES) < 0.05
    resistant = np.where(flip, ~resistant, resistant)

    metadata = pd.DataFrame(
        {
            "Year": rng.integers(2000, 2016, size=N_ISOLATES),
            "CIP": np.where(resistant, "R", "S"),
            "AMP": np.where(rng.random(N_ISOLATES) < 0.4, "R", "S"),
        },
        index=isolates,
    )
    metadata.index.name = "Isolate"

    structure = pd.DataFrame(
        {
            "cutoff_2": lineage,
            "cutoff_5": [f"{lin}{i % 3}" for i, lin in enumerate(lineage)],
            "cutoff_10": [f"{lin}{i % 7}" for i, lin in enumerate(lineage)],
        },
        index=isolates,
    )
    structure.index.name = "Isolate"

    return {"metadata": metadata, "genes": frame, "structure": structure, "isolates": isolates}


@pytest.fixture()
def collection_files(collection, tmp_path) -> dict:
    """The same collection, written out as files."""
    paths = {}
    for name in ("metadata", "genes", "structure"):
        path = tmp_path / f"{name}.csv"
        collection[name].to_csv(path)
        paths[name] = path
    return paths


def _sequence(seed: int, length: int) -> str:
    random.seed(seed)
    return "".join(random.choice("ACGT") for _ in range(length))


@pytest.fixture(scope="session")
def gene_sequences() -> dict[str, str]:
    """One representative sequence per gene cluster in the synthetic collection.

    Seeds come from the gene's position in the list, not from ``hash()``:
    string hashing is randomised per process, so two genes could be handed the
    same seed and therefore the same sequence, which made the gene-calling test
    fail on whichever run happened to collide.
    """
    genes = [f"group_{i}" for i in range(N_GENES - 4)] + ["blaTEM", "dfrA", "gyrA", "yeiU"]
    sequences = {gene: _sequence(index, 900) for index, gene in enumerate(genes)}
    assert len(set(sequences.values())) == len(genes), "gene sequences must be distinct"
    return sequences


@pytest.fixture()
def panel_file(gene_sequences, tmp_path):
    """A reference panel FASTA, as Roary's pan_genome_reference.fa would be."""
    path = tmp_path / "pan_genome_reference.fa"
    with path.open("w") as handle:
        for index, (name, sequence) in enumerate(gene_sequences.items()):
            handle.write(f">SAMPLE_{index:05d} {name}\n")
            for i in range(0, len(sequence), 70):
                handle.write(sequence[i : i + 70] + "\n")
    return path


@pytest.fixture()
def assembly_file(gene_sequences, tmp_path):
    """An assembly carrying blaTEM and some background clusters, not dfrA."""
    carried = ["blaTEM", "group_0", "group_1", "group_2", "gyrA", "yeiU"]
    path = tmp_path / "isolate.fasta"
    filler = _sequence(99, 300_000)
    with path.open("w") as handle:
        handle.write(">contig_1\n")
        joined = "".join(gene_sequences[g] for g in carried) + filler
        for i in range(0, len(joined), 70):
            handle.write(joined[i : i + 70] + "\n")
    return path
