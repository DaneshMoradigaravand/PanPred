"""Building a reference panel from Roary's per-cluster sequences.

The panel is what turns an assembly into gene calls. Roary writes it directly
as pan_genome_reference.fa, but published data often carries the
pan_genome_sequences directory instead -- one aligned FASTA per cluster -- so
PanPred has to be able to make one from the other.
"""

from __future__ import annotations

import json
import random
import zipfile

import pytest

from panpred.cli import main
from panpred.errors import InputError
from panpred.genecalling import parse_fasta
from panpred.panel import build, cluster_name

CLUSTERS = ["group_1", "group_2", "blaTEM", "gyrA"]


@pytest.fixture()
def roary_sequences(tmp_path):
    """A pan_genome_sequences directory, aligned, as Roary writes it."""
    rng = random.Random(11)
    folder = tmp_path / "pan_genome_sequences"
    folder.mkdir()
    sequences = {}
    for index, name in enumerate(CLUSTERS):
        seq = "".join(rng.choice("ACGT") for _ in range(400))
        sequences[name] = seq
        aligned = seq[:120] + "------" + seq[120:]
        (folder / f"{name}.fa.aln").write_text(
            f">SAMPLE_{index:05d} {name}\n{aligned}\n>SAMPLE_{index + 50:05d} {name}\n{seq}\n"
        )
    # A cluster whose file holds no sequence at all.
    (folder / "broken.fa.aln").write_text(">header_only\n")
    return folder, sequences


def test_cluster_names_come_from_file_names():
    assert cluster_name("group_123.fa.aln") == "group_123"
    assert cluster_name("blaTEM.fa") == "blaTEM"
    assert cluster_name("nested/path/yjgH.fasta") == "yjgH"


def test_builds_a_panel_from_a_directory(roary_sequences, tmp_path):
    folder, sequences = roary_sequences
    result = build(folder, tmp_path / "panel.fa")

    assert result.clusters == len(CLUSTERS)
    assert result.skipped_empty == 1, "the empty cluster should be reported, not written"
    records = {r.name: r.sequence for r in parse_fasta(result.path)}
    assert set(records) == set(CLUSTERS)
    for name, sequence in sequences.items():
        assert "-" not in records[name], "alignment gaps must be removed"
        assert records[name] == sequence


def test_builds_the_same_panel_from_a_zip(roary_sequences, tmp_path):
    """Published data comes as a zip, which is what people will actually have."""
    folder, _ = roary_sequences
    archive = tmp_path / "pan_genome_sequences.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in sorted(folder.iterdir()):
            zf.write(path, f"pan_genome_sequences/{path.name}")

    from_dir = build(folder, tmp_path / "a.fa")
    from_zip = build(archive, tmp_path / "b.fa")
    assert from_zip.clusters == from_dir.clusters
    assert (tmp_path / "a.fa").read_text() == (tmp_path / "b.fa").read_text()


def test_keeps_only_the_clusters_a_model_uses(roary_sequences, tmp_path):
    folder, _ = roary_sequences
    result = build(folder, tmp_path / "panel.fa", keep={"blaTEM", "gyrA"})
    assert result.names == ["blaTEM", "gyrA"]


def test_a_source_with_nothing_in_it_is_refused(tmp_path):
    empty = tmp_path / "nothing"
    empty.mkdir()
    with pytest.raises(InputError, match="No cluster sequences"):
        build(empty, tmp_path / "panel.fa")


def test_a_file_that_is_not_a_panel_source_is_refused(tmp_path):
    stray = tmp_path / "notes.txt"
    stray.write_text("hello")
    with pytest.raises(InputError, match="neither a directory"):
        build(stray, tmp_path / "panel.fa")


def test_panel_command_reports_coverage_against_a_model(roary_sequences, tmp_path, capsys):
    """The number that matters: how much of the model's feature space is covered."""
    folder, _ = roary_sequences
    target = tmp_path / "panel.fa"
    code = main(["panel", str(folder), "-o", str(target), "--all-clusters", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["clusters"] == len(CLUSTERS)
    assert payload["skipped_empty"] == 1
    assert target.is_file()


def test_a_panel_built_this_way_calls_genes_in_an_assembly(roary_sequences, tmp_path):
    """End to end: the point of the panel is that an assembly can be read with it."""
    from panpred.genecalling import ReferencePanel, call_presence_absence

    folder, sequences = roary_sequences
    result = build(folder, tmp_path / "panel.fa")
    panel = ReferencePanel.from_fasta(result.path, k=21)

    carried = ["blaTEM", "group_1"]
    contig = "".join(sequences[name] for name in carried)
    assembly = tmp_path / "isolate.fa"
    assembly.write_text(f">contig_1\n{contig}\n")

    calls, _ = call_presence_absence([assembly], panel, threshold=0.8)
    row = calls.loc["isolate.fa"]
    present = {name for name, value in row.items() if value == 1}
    assert present == set(carried), f"called {sorted(present)}, expected {sorted(carried)}"
