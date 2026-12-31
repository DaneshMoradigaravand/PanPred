"""Gene calling from FASTA, and the quality control checks."""

from __future__ import annotations

import gzip

import pytest

from panpred import qc
from panpred.errors import InputError
from panpred.genecalling import (
    ReferencePanel,
    assembly_summary,
    call_presence_absence,
    looks_like_fasta,
    parse_fasta,
)


# ------------------------------------------------------------------ fasta
def test_parse_fasta_reads_records(assembly_file):
    records = parse_fasta(assembly_file)
    assert len(records) == 1
    assert records[0].name == "contig_1"
    assert set(records[0].sequence) <= set("ACGT")


def test_parse_fasta_reads_gzip(assembly_file, tmp_path):
    gz = tmp_path / "isolate.fasta.gz"
    gz.write_bytes(gzip.compress(assembly_file.read_bytes()))
    assert len(parse_fasta(gz)) == 1


def test_non_fasta_input_is_rejected(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("this is not a FASTA file\n")
    with pytest.raises(InputError, match="does not look like FASTA"):
        parse_fasta(path)


def test_looks_like_fasta():
    assert looks_like_fasta("GCA_000005845.fna.gz")
    assert looks_like_fasta("assembly.FASTA")
    assert not looks_like_fasta("table.csv")


# ------------------------------------------------------------ gene calling
def test_panel_calls_the_genes_that_are_there(panel_file, assembly_file):
    panel = ReferencePanel.from_fasta(panel_file)
    calls, fractions = panel.call(parse_fasta(assembly_file))

    # The assembly was built from exactly these clusters.
    present = {"blaTEM", "group_0", "group_1", "group_2", "gyrA", "yeiU"}
    assert set(calls[calls == 1].index) == present
    assert fractions["blaTEM"] == pytest.approx(1.0)
    assert fractions["dfrA"] < 0.1


def test_panel_finds_genes_on_the_reverse_strand(panel_file, gene_sequences, tmp_path):
    """A gene is called whichever strand the contig happens to be in."""
    complement = str.maketrans("ACGT", "TGCA")
    reversed_gene = gene_sequences["dfrA"].translate(complement)[::-1]
    path = tmp_path / "rc.fasta"
    path.write_text(">contig_rc\n" + reversed_gene + "\n")

    panel = ReferencePanel.from_fasta(panel_file)
    calls, _ = panel.call(parse_fasta(path))
    assert calls["dfrA"] == 1


def test_panel_can_be_restricted_to_a_models_genes(panel_file):
    panel = ReferencePanel.from_fasta(panel_file, keep={"blaTEM", "dfrA"})
    assert set(panel.names) == {"blaTEM", "dfrA"}


def test_panel_rejects_a_panel_matching_nothing(panel_file):
    with pytest.raises(InputError, match="no usable sequences"):
        ReferencePanel.from_fasta(panel_file, keep={"nothing_matches_this"})


def test_call_presence_absence_over_several_files(panel_file, assembly_file):
    panel = ReferencePanel.from_fasta(panel_file)
    calls, fractions = call_presence_absence(
        [assembly_file, assembly_file], panel, sample_names=["a", "b"]
    )
    assert list(calls.index) == ["a", "b"]
    assert calls.loc["a", "blaTEM"] == 1
    assert (calls.loc["a"] == calls.loc["b"]).all()


def test_threshold_controls_sensitivity(panel_file, assembly_file):
    panel = ReferencePanel.from_fasta(panel_file)
    strict, _ = panel.call(parse_fasta(assembly_file), threshold=1.0)
    loose, _ = panel.call(parse_fasta(assembly_file), threshold=0.05)
    assert loose.sum() >= strict.sum()


# ---------------------------------------------------------------------- qc
def _ecoli_like(tmp_path, *, length=5_000_000, gc=0.505, contigs=50, ns=0):
    """Write a synthetic assembly with a chosen size, GC content and contig count."""
    import random

    random.seed(7)
    per_contig = length // contigs
    bases = []
    for _ in range(per_contig):
        bases.append("G" if random.random() < gc else "A")
    block = "".join(bases)
    path = tmp_path / "synthetic.fasta"
    with path.open("w") as handle:
        for i in range(contigs):
            sequence = block
            if ns and i == 0:
                keep = max(0, len(sequence) - ns)
                sequence = sequence[:keep] + "N" * min(ns, len(sequence))
            handle.write(f">contig_{i}\n{sequence}\n")
    return path


def test_qc_passes_a_normal_assembly(tmp_path):
    report = qc.check_assembly(parse_fasta(_ecoli_like(tmp_path)))
    assert report.status is qc.Status.PASS
    assert report.passed
    assert report.statistics["contigs"] == 50


def test_qc_fails_a_wrong_sized_genome(tmp_path):
    report = qc.check_assembly(parse_fasta(_ecoli_like(tmp_path, length=1_000_000)))
    assert report.status is qc.Status.FAIL
    assert any(c.name == "genome size" and c.status is qc.Status.FAIL for c in report.checks)


def test_qc_fails_an_assembly_with_the_wrong_gc(tmp_path):
    report = qc.check_assembly(parse_fasta(_ecoli_like(tmp_path, gc=0.65)))
    assert report.status is qc.Status.FAIL
    gc_check = next(c for c in report.checks if c.name == "GC content")
    assert gc_check.status is qc.Status.FAIL
    assert "different" in gc_check.message


def test_qc_warns_on_a_fragmented_assembly(tmp_path):
    report = qc.check_assembly(parse_fasta(_ecoli_like(tmp_path, contigs=900)))
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["contig count"] is qc.Status.WARN
    assert report.passed  # a warning does not block


def test_qc_fails_on_ambiguous_bases(tmp_path):
    path = _ecoli_like(tmp_path, contigs=4, ns=90_000)
    report = qc.check_assembly(parse_fasta(path))
    ambiguous = next(c for c in report.checks if c.name == "ambiguous bases")
    assert ambiguous.status in (qc.Status.WARN, qc.Status.FAIL)


def test_qc_rejects_protein_fasta(tmp_path):
    path = tmp_path / "proteins.faa"
    path.write_text(">prot_1\n" + "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQ" * 50 + "\n")
    report = qc.check_assembly(parse_fasta(path))
    assert report.status is qc.Status.FAIL
    assert report.checks[0].name == "sequence alphabet"


def test_qc_on_gene_calls_detects_an_unrelated_panel():
    import pandas as pd

    calls = pd.Series([0] * 200, index=[f"g{i}" for i in range(200)])
    report = qc.check_gene_calls(calls)
    assert report.status is qc.Status.FAIL
    assert "reference panel" in report.checks[0].message


def test_assembly_summary_computes_n50():
    from panpred.genecalling import SequenceRecord

    records = [
        SequenceRecord("a", "", "A" * 100),
        SequenceRecord("b", "", "C" * 60),
        SequenceRecord("c", "", "G" * 40),
    ]
    stats = assembly_summary(records)
    assert stats["total_length"] == 200
    assert stats["n50"] == 100
    assert stats["contigs"] == 3
    assert stats["gc_content"] == pytest.approx(0.5)
