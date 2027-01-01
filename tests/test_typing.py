"""Tests for strain typing: species, MLST, phylo-group and gene profiles.

These build the sequence they need rather than shipping a genome, so the
expected answer is known exactly: a contig assembled from real MLST alleles has
one true sequence type, and a contig built around a real primer pair at the
published spacing has one true amplicon. The databases themselves are the ones
that ship, so a test failing here means PanPred would give a wrong answer, not
that a fixture drifted.

The three complete genomes the thresholds were calibrated on -- K-12 MG1655,
BW25113 and O157:H7 Sakai, against Salmonella and Staphylococcus -- are not in
the repository because they are 15 MB; what they established is recorded in
panpred/typingdb/manifest.json.
"""

from __future__ import annotations

import json
import random

import pytest

from panpred.errors import InputError
from panpred.genecalling import (
    DEFAULT_IDENTITY,
    ReferencePanel,
    SequenceRecord,
    _revcomp,
    default_panel_path,
    iter_fasta,
)
from panpred.straintyping import (
    CONTROL_MARKERS,
    MLST_LOCI,
    PRIMER_SIZES,
    QUADRUPLEX,
    GeneDatabase,
    _clermont_tree,
    _gene_database,
    _is_locus_tag,
    _mlst_alleles,
    _mlst_profiles,
    _parse_abricate_header,
    clermont_primers,
    describe_phylogroup,
    identify_species,
    insilico_pcr,
    manifest,
    mlst,
    type_assembly,
    typingdb_dir,
)

FILLER = "ACGTTGCAAGCTTCGAATCCGGATCAGGTCATGACCTAGCTTAGGCATCC"


def filler(length: int, seed: int = 0) -> str:
    """Padding with no accidental primer sites, deterministic across runs."""
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(length))


def contig(sequence: str, name: str = "contig1") -> list[SequenceRecord]:
    return [SequenceRecord(name=name, description="", sequence=sequence)]


def amplicon(marker: str, *, size: int | None = None, seed: int = 1) -> str:
    """A stretch of DNA that would give ``marker`` its published product."""
    forward, reverse = clermont_primers()[marker]
    want = PRIMER_SIZES[marker] if size is None else size
    middle = want - len(forward) - len(reverse)
    assert middle > 0, f"{marker} is shorter than its own primers"
    return forward + filler(middle, seed) + _revcomp(reverse)


# --- the packed databases --------------------------------------------------


def test_every_database_travels_with_the_package():
    base = typingdb_dir()
    assert (base / "clermont_primers.fasta").is_file()
    assert (base / "card.fa.gz").is_file()
    assert (base / "virulence.fa.gz").is_file()
    for locus in MLST_LOCI:
        assert (base / "mlst" / f"{locus}.tfa.gz").is_file(), locus
    assert (base / "mlst" / "profiles.tsv.gz").is_file()


def test_the_manifest_records_where_each_database_came_from():
    recorded = manifest()
    assert set(recorded["databases"]) == {"mlst", "clermont", "card", "virulence"}
    for entry in recorded["databases"].values():
        assert entry["source"]
    # The calibration genomes are named so the thresholds can be re-derived.
    assert "Escherichia coli O157:H7 Sakai" in recorded["checked_against"]


def test_the_primer_set_is_complete():
    pairs = clermont_primers()
    for marker in PRIMER_SIZES:
        assert marker in pairs, f"{marker} has no primer pair"
        forward, reverse = pairs[marker]
        assert set(forward) <= set("ACGT") and set(reverse) <= set("ACGT")


def test_every_locus_has_alleles_and_the_profiles_agree():
    alleles = _mlst_alleles()
    assert set(alleles) == set(MLST_LOCI)
    for locus, entries in alleles.items():
        assert len(entries) > 100, f"{locus} has suspiciously few alleles"
    profiles = _mlst_profiles()
    assert len(profiles) > 1_000
    # The canonical K-12 profile is ST10 and must be in the shipped table.
    assert profiles[(10, 11, 4, 8, 8, 8, 2)][0] == 10


# --- in-silico PCR ---------------------------------------------------------


def test_a_primer_pair_at_the_published_spacing_amplifies():
    products = insilico_pcr(contig(filler(300, 7) + amplicon("chuA") + filler(300, 8)))
    assert [p.marker for p in products] == ["chuA"]
    assert products[0].size == PRIMER_SIZES["chuA"]


def test_the_same_pair_at_the_wrong_spacing_does_not():
    wrong = PRIMER_SIZES["chuA"] * 2
    assert not insilico_pcr(contig(filler(200, 7) + amplicon("chuA", size=wrong)))


def test_a_reverse_complemented_contig_amplifies_the_same():
    sequence = filler(200, 7) + amplicon("yjaA") + filler(200, 8)
    forward = insilico_pcr(contig(sequence))
    backward = insilico_pcr(contig(_revcomp(sequence)))
    assert [p.marker for p in forward] == [p.marker for p in backward] == ["yjaA"]


def test_a_product_spanning_two_contigs_is_not_amplified():
    forward, reverse = clermont_primers()["arpA"]
    records = [
        SequenceRecord("c1", "", filler(200, 1) + forward),
        SequenceRecord("c2", "", _revcomp(reverse) + filler(200, 2)),
    ]
    assert not insilico_pcr(records)


def test_a_mismatch_at_the_three_prime_end_stops_amplification():
    forward, reverse = clermont_primers()["chuA"]
    broken = forward[:-1] + ("A" if forward[-1] != "A" else "C")
    middle = PRIMER_SIZES["chuA"] - len(forward) - len(reverse)
    sequence = filler(150, 3) + broken + filler(middle, 4) + _revcomp(reverse)
    assert not insilico_pcr(contig(sequence))


def test_a_mismatch_away_from_the_three_prime_end_is_tolerated():
    forward, reverse = clermont_primers()["chuA"]
    softened = ("A" if forward[0] != "A" else "C") + forward[1:]
    middle = PRIMER_SIZES["chuA"] - len(forward) - len(reverse)
    sequence = filler(150, 3) + softened + filler(middle, 4) + _revcomp(reverse)
    assert [p.marker for p in insilico_pcr(contig(sequence))] == ["chuA"]


# --- the Clermont decision tree -------------------------------------------


@pytest.mark.parametrize(
    "markers,expected",
    [
        ({"arpA", "trpA"}, "A"),
        ({"arpA", "TspE4.C2", "trpA"}, "B1"),
        ({"chuA", "yjaA", "trpA"}, "B2"),
        ({"chuA", "yjaA", "TspE4.C2", "trpA"}, "B2"),
        ({"chuA", "trpA"}, "F"),
        ({"arpA", "chuA", "trpA"}, "D"),
        ({"arpA", "chuA", "ArpAgpE", "trpA"}, "E"),
        ({"arpA", "yjaA", "trpAgpC", "trpA"}, "C"),
        ({"chuAalbertii"}, "albertii"),
        ({"citPferg"}, "fergusonii"),
        (set(), "Non Escherichia"),
        ({"trpA"}, "Unknown"),
    ],
)
def test_the_published_profiles_give_the_published_groups(markers, expected):
    assert _clermont_tree(markers) == expected


def test_group_g_can_actually_be_called():
    """ClermonTyping 1.4.0 adds ybgD to its tree but not to its marker list.

    Their own code therefore never reaches group G. PanPred carries ybgD, which
    is the single deliberate difference from their implementation.
    """
    assert _clermont_tree({"chuA", "ybgD", "trpA"}) == "G"
    assert _clermont_tree({"chuA", "TspE4.C2", "ybgD", "trpA"}) == "G"
    assert _clermont_tree({"chuA", "TspE4.C2", "trpA"}) == "B2"


def test_losing_the_control_amplicon_means_not_escherichia():
    assert _clermont_tree({"TspE4.C2"}) == "B1"
    assert _clermont_tree(set()) == "Non Escherichia"
    for marker in CONTROL_MARKERS:
        assert _clermont_tree({marker}) == "Unknown"


def test_every_group_the_tree_can_return_is_described():
    for group in ("A", "B1", "B2", "C", "D", "E", "F", "G", "albertii", "fergusonii"):
        assert describe_phylogroup(group)
        assert "not E. coli" not in describe_phylogroup(group) or group in {"albertii", "fergusonii"}


# --- MLST ------------------------------------------------------------------


def genome_for(profile: dict[str, int]) -> list[SequenceRecord]:
    """A contig carrying one named allele of each locus, spaced apart."""
    alleles = _mlst_alleles()
    pieces = []
    for index, locus in enumerate(MLST_LOCI):
        wanted = profile[locus]
        sequence = next(s for number, s in alleles[locus] if number == wanted)
        pieces.append(filler(400, index) + sequence)
    return contig("".join(pieces) + filler(400, 99))


K12 = {"adk": 10, "fumC": 11, "gyrB": 4, "icd": 8, "mdh": 8, "purA": 8, "recA": 2}


def test_a_genome_built_from_known_alleles_gets_its_sequence_type():
    result = mlst(genome_for(K12))
    assert result.sequence_type == 10
    assert result.label == "ST10"
    assert result.profile == "10-11-4-8-8-8-2"
    assert result.typed_loci == len(MLST_LOCI)
    assert result.clonal_complex


def test_the_same_genome_types_the_same_reverse_complemented():
    records = genome_for(K12)
    flipped = contig(_revcomp(records[0].sequence))
    assert mlst(flipped).sequence_type == 10


def test_a_locus_that_matches_no_known_allele_is_called_novel_not_guessed():
    records = genome_for(K12)
    sequence = records[0].sequence
    alleles = _mlst_alleles()
    adk = next(s for number, s in alleles["adk"] if number == 10)
    # Break the allele in several places: near enough to recognise, not to match.
    broken = list(adk)
    for position in range(20, len(adk), 37):
        broken[position] = "A" if broken[position] != "A" else "T"
    damaged = sequence.replace(adk, "".join(broken))
    result = mlst(contig(damaged))
    assert result.sequence_type is None
    assert result.label == "novel"
    call = next(c for c in result.loci if c.locus == "adk")
    assert not call.exact
    assert call.allele is not None, "the nearest allele should still be reported"
    assert call.label.startswith("~")
    assert "novel or missing at adk" in result.note


def test_a_genome_with_no_loci_at_all_is_untypable():
    result = mlst(contig(filler(6000, 5)))
    assert result.label == "untypable"
    assert result.typed_loci == 0
    assert all(call.allele is None for call in result.loci)


# --- gene screening --------------------------------------------------------


def test_abricate_headers_are_read_into_gene_accession_and_category():
    entry = _parse_abricate_header(
        "card~~~AAC(2')-IIa~~~ARO:3004628~~~aminoglycoside AAC(2')-IIa is a protein."
    )
    assert entry.gene == "AAC(2')-IIa"
    assert entry.accession == "ARO:3004628"
    assert entry.category == "aminoglycoside"
    assert "protein" in entry.description


def test_a_header_with_no_category_keeps_its_description():
    entry = _parse_abricate_header("ecoli_vf~~~AAA23990~~~gi:146408~~~ heat-stable enterotoxin")
    assert entry.gene == "AAA23990"
    assert "enterotoxin" in entry.description


@pytest.mark.parametrize(
    "name,is_tag",
    [("ECs0229", True), ("ECH74115_5061", True), ("b2854", True),
     ("stx1A", False), ("eae", False), ("espA", False), ("cnf1", False)],
)
def test_locus_tags_are_told_apart_from_gene_names(name, is_tag):
    assert _is_locus_tag(name) is is_tag


def test_a_gene_planted_in_a_contig_is_found_at_full_identity():
    database = _gene_database("card")
    entry, kmers = database.entries[0], database.kmers[0]
    source = next(
        record.sequence
        for record in iter_fasta(typingdb_dir() / "card.fa.gz")
        if record.name.split("~~~")[1] == entry.gene
    )
    hits = database.screen(contig(filler(500, 2) + source.upper() + filler(500, 3)))
    found = {hit.gene: hit for hit in hits}
    assert entry.gene in found
    assert found[entry.gene].identity == pytest.approx(1.0, abs=1e-6)
    assert kmers.size > 0


def test_a_diverged_copy_falls_below_the_identity_threshold():
    database = _gene_database("card")
    source = next(iter_fasta(typingdb_dir() / "card.fa.gz")).sequence.upper()
    mutated = list(source)
    for position in range(0, len(mutated), 6):  # roughly 83% identity
        mutated[position] = "A" if mutated[position] != "A" else "C"
    hits = database.screen(contig(filler(300, 2) + "".join(mutated) + filler(300, 3)))
    assert not hits


def test_nothing_is_found_in_sequence_that_carries_nothing():
    assert not _gene_database("card").screen(contig(filler(20_000, 11)))
    assert not _gene_database("virulence").screen(contig(filler(20_000, 12)))


def test_an_impossible_identity_is_refused():
    with pytest.raises(InputError):
        _gene_database("card").screen(contig(filler(500, 1)), identity=0.0)


def test_an_unknown_database_is_refused():
    with pytest.raises(InputError):
        _gene_database("not-a-database")


def test_a_database_with_no_usable_sequences_is_refused(tmp_path):
    empty = tmp_path / "empty.fa"
    empty.write_text(">x\nACGT\n")  # shorter than k, so no k-mers
    with pytest.raises(InputError):
        GeneDatabase.load("x", empty)


# --- species ---------------------------------------------------------------


def test_the_control_amplicon_and_the_mlst_loci_together_say_e_coli():
    records = genome_for(K12)
    sequence = records[0].sequence + amplicon("trpA", seed=31) + filler(300, 32)
    result = identify_species(contig(sequence))
    assert result.is_ecoli
    assert result.confident
    assert any("MLST" in line for line in result.evidence)


def test_sequence_with_neither_is_not_escherichia():
    result = identify_species(contig(filler(30_000, 77)))
    assert not result.is_ecoli
    assert result.confident
    assert result.species == "not Escherichia coli"


def test_the_albertii_marker_overrides_everything_else():
    records = genome_for(K12)
    sequence = records[0].sequence + amplicon("chuAalbertii", seed=41) + amplicon("trpA", seed=42)
    result = identify_species(contig(sequence))
    assert result.species == "Escherichia albertii"
    assert not result.is_ecoli


def test_the_fergusonii_marker_does_the_same():
    sequence = amplicon("citPferg", seed=43) + filler(300, 44) + amplicon("trpA", seed=45)
    assert identify_species(contig(sequence)).species == "Escherichia fergusonii"


def test_partial_evidence_is_reported_as_uncertain_rather_than_guessed():
    sequence = amplicon("trpA", seed=51) + filler(5_000, 52)
    result = identify_species(contig(sequence))
    assert result.species == "Escherichia, species uncertain"
    assert not result.confident
    assert not result.is_ecoli


# --- everything at once ----------------------------------------------------


def test_type_assembly_answers_every_question_in_one_pass():
    records = genome_for(K12)
    sequence = records[0].sequence + amplicon("arpA", seed=61) + amplicon("trpA", seed=62)
    result = type_assembly(contig(sequence), sample="built")
    assert result.sample == "built"
    assert result.species.is_ecoli
    assert result.mlst.sequence_type == 10
    assert result.phylogroup.group == "A"
    assert result.phylogroup.profile == "+---"
    assert len(result.phylogroup.profile) == len(QUADRUPLEX)
    assert result.statistics["total_length"] == len(sequence)
    assert "ST10" in result.headline()


def test_skipping_the_gene_screens_leaves_the_rest_intact():
    records = genome_for(K12)
    result = type_assembly(records, genes=False)
    assert result.mlst.sequence_type == 10
    assert result.resistance == [] and result.virulence == []


def test_the_result_serialises_to_json():
    result = type_assembly(genome_for(K12), genes=False)
    text = json.dumps(result.to_dict())
    assert "ST10" in text
    assert "phylogroup" in text


# --- the shipped panel -----------------------------------------------------


def test_the_reference_panel_travels_with_the_package():
    path = default_panel_path()
    assert path is not None and path.is_file()


def test_the_panel_covers_the_models_that_ship_with_it():
    from panpred.bundle import ModelBundle, pretrained_dir

    panel = {record.name for record in iter_fasta(default_panel_path())}
    assert len(panel) > 19_000
    for path in sorted(pretrained_dir().glob("*.panpred")):
        bundle = ModelBundle.load(path)
        columns = set(bundle.space.gene_columns)
        covered = len(columns & panel) / len(columns)
        floor = 0.99 if bundle.task == "classification" else 1.0
        assert covered >= floor, f"{path.name} only {covered:.1%} covered"


def test_a_cluster_is_called_on_identity_not_raw_containment():
    """The fix that stopped divergent genomes losing genes they plainly carry.

    At k=31 a 0.8 containment cut demands about 99.3% identity, which is far
    stricter than the 95% Roary clusters at. A copy at roughly 98% identity is
    the same gene and has to be called.
    """
    source = next(iter_fasta(default_panel_path()))
    sequence = source.sequence.upper()
    mutated = list(sequence)
    for position in range(25, len(mutated), 50):  # about 98% identity
        mutated[position] = "A" if mutated[position] != "A" else "C"
    panel = ReferencePanel.from_fasta(default_panel_path(), keep={source.name})
    records = contig(filler(300, 1) + "".join(mutated) + filler(300, 2))

    calls, fractions = panel.call(records, identity=DEFAULT_IDENTITY)
    assert calls.loc[source.name] == 1
    assert fractions.loc[source.name] < 0.8, "this is exactly the case 0.8 containment lost"
    strict, _ = panel.call(records, threshold=0.8)
    assert strict.loc[source.name] == 0
