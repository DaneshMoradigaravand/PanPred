# Typing an assembly

A resistance prediction only means something once you know what the genome is.
PanPred's models are trained on *Escherichia coli*, and nothing inside a gradient
boosted tree notices when it is handed a *Salmonella*: it returns a confident
probability either way. From 1.3 PanPred answers four questions about the
assembly itself before any model is asked about it.

```
panpred type isolate.fasta
```

Everything it needs ships inside the package — about 1.7 MB of compressed
reference data. There is no download step, no BLAST, and no compiled dependency.

- [What it reports](#what-it-reports)
- [Species](#species)
- [Sequence type](#sequence-type)
- [Phylo-group](#phylo-group)
- [Resistance and virulence genes](#resistance-and-virulence-genes)
- [Why identity and not containment](#why-identity-and-not-containment)
- [In the interface](#in-the-interface)
- [Checked against](#checked-against)
- [Where the databases came from](#where-the-databases-came-from)

## What it reports

```
genome1.fna
  ok   species              Escherichia coli
         + the Escherichia control amplicon is present (trpA, trpBA)
         + all seven E. coli MLST loci match known alleles exactly
         + GC content 50.8% is in the E. coli range
         + genome size 4.64 Mb is in the E. coli range
       sequence type        ST10 (ST10 Cplx)
       profile              10-11-4-8-8-8-2  [adk, fumC, gyrB, icd, mdh, purA, recA]
       phylo-group          A  (commensal; common in human gut flora and in the
                               laboratory K-12 lineage)
       quadruplex           +-+-  [arpA, chuA, yjaA, TspE4.C2]
       resistance genes     51 found
       virulence genes      147 found
```

`--json` prints every gene rather than the first fifteen, and is the form to
parse. `--no-genes` skips the two gene screens, which are the slow part: species,
sequence type and phylo-group come back in about three seconds, the gene screens
add five more.

Typing also runs inside `panpred predict --fasta ... --typing`, so a single
command gives the strain and the prediction together.

## Species

This is the check that stops a meaningless prediction, and it is the one that
size and GC cannot do on their own. A *Salmonella enterica* assembly is 4.8 Mb at
52% GC and passes both bands comfortably.

Three independent lines of evidence are combined, because no single one settles
it:

| Evidence | What it establishes |
| --- | --- |
| The *trpA* / *trpBA* amplicons | The Clermont method's own internal control. Present across *Escherichia*, absent outside it. |
| *chuA*-albertii and *citP*-fergusonii | Pick out the two close relatives that would otherwise pass as *E. coli*. |
| The seven MLST housekeeping loci | Defined on *E. coli*, so typing them at all is strong positive evidence. |

Size and GC support a verdict but never reach one.

The result is one of *Escherichia coli*, *Escherichia albertii*, *Escherichia
fergusonii*, "Escherichia, species uncertain", or "not Escherichia coli". A
confident "not *E. coli*" makes QC **fail**, so `panpred predict` refuses the
assembly unless you pass `--force`. An uncertain verdict is a **warning**: the
prediction goes ahead and the warning travels with it.

*Shigella* types inside this scheme and will be called *E. coli*. That is
correct rather than a flaw — *Shigella* sits inside *E. coli* phylogenetically.

## Sequence type

The PubMLST *E. coli* Achtman seven-locus scheme: *adk*, *fumC*, *gyrB*, *icd*,
*mdh*, *purA*, *recA*.

Alleles are matched **exactly**, which is how the scheme is defined. A locus
either is a known allele or it is novel, and calling the nearest one instead
would invent a sequence type nobody else would reproduce. k-mer containment is
used only to narrow thousands of alleles down to the handful worth comparing in
full.

When a locus matches nothing, PanPred says so and reports the nearest known
allele with a `~` in front of it, so the profile still carries information:

```
       sequence type        novel
       profile              ~10-11-4-8-8-8-2
         note: novel or missing at adk
```

`untypable` means no locus was found at all, which usually means the assembly is
not *E. coli*.

## Phylo-group

The Clermont phylo-group, by in-silico PCR with the published primer set. This is
the lineage label most of the *E. coli* literature is organised around, which is
what makes it the useful one: it puts an isolate where a paper would put it.

The quadruplex profile is printed alongside — the presence or absence of *arpA*,
*chuA*, *yjaA* and *TspE4.C2*, in that order — so the assignment can be checked
by hand against the published table.

Groups A, B1, B2, C, D, E, F and G are reported, along with *E. albertii*,
*E. fergusonii*, the cryptic clades I to V, and "Non Escherichia".

The decision tree is ported from ClermonTyping 1.4.0 with **one deliberate
difference**. Their code adds *ybgD* to the tree, which is how group G is
separated from B2 and F, but leaves *ybgD* out of the marker list the tree reads,
so their own implementation can never return G. PanPred carries it.

The PCR is a real in-silico PCR rather than a sequence search: a primer binds
only when its 3' end matches exactly, up to two mismatches are tolerated
elsewhere, and a product is counted only when the two primers face each other on
the same contig at the published spacing, within 10%. Each contig is tried as
written and reverse complemented, because an assembler emits contigs either way
round and a PCR does not care.

## Resistance and virulence genes

CARD for acquired resistance genes, the VFDB *E. coli* set for virulence genes.
Both are called by k-mer containment against the shipped sequences, with only the
best-matching allele of each gene reported — otherwise one *bla*CTX-M would be
announced a dozen times.

**This is a different question from the one the models answer.** A model predicts
the phenotype from the whole accessory genome, and can call an isolate resistant
with no recognised gene present at all. This list says which recognised genes are
there. Read together they explain each other, and where they disagree that
disagreement is the interesting part.

Many CARD hits on any *E. coli* are intrinsic rather than acquired — the *acrAB*
and *emr* efflux systems, the chromosomal AmpC, *marA*. Both K-12 and O157:H7
carry 51 of them. The genes worth looking at are the ones that are not on every
genome.

## Why identity and not containment

A gene is called present at **0.95 estimated nucleotide identity**, not at a raw
k-mer containment threshold, and the difference matters more than it sounds.

One substitution destroys *k* consecutive k-mers. At k=31 a 0.80 containment cut
therefore demands about 99.3% identity — far stricter than intended, and far
stricter than the 95% identity Roary itself clusters at. Measured on complete
genomes it inverted the biology:

| | K-12 MG1655 | O157:H7 Sakai |
| --- | --- | --- |
| Genome size | 4.64 Mb | 5.50 Mb |
| Clusters called, 0.80 containment | 1,203 | **722** |
| Clusters called, 0.95 identity | 2,886 | **3,500** |

The larger, accessory-richer genome should call more genes, and under the old
threshold it called fewer. The same fault hid CARD genes: *acrB*, *tolC* and
*ampC* were found in K-12 and lost in Sakai, where they sit at 98–99% identity
and are plainly present.

Identity is estimated from containment as `containment ** (1/k)`, the standard
mash and sourmash relation. At 0.95 the two *E. coli* agree on 51 CARD genes
each, while a *Salmonella* gives 8 and a *Staphylococcus* 4; named-cluster recall
flattens off just above 0.95, so the threshold sits past the knee rather than
reaching into noise.

Pass `--threshold` to cut on raw containment instead, as versions before 1.3 did.

## In the interface

Upload an assembly and the results open with a **Strain** panel above the
predictions: the species verdict, the sequence type and its clonal complex, the
phylo-group with a line on what it usually means, and the two gene profiles as
chips. Hover a chip for the gene's description and its identity.

The panel appears only for assembly input. A presence/absence table has no
sequence to type.

## Checked against

Thresholds were set on genomes with published answers, not on PanPred's own
output:

| Genome | Species | ST | Phylo-group | Notes |
| --- | --- | --- | --- | --- |
| *E. coli* K-12 MG1655 | *E. coli* | ST10 | A | 51 CARD, 147 virulence |
| *E. coli* BW25113 | *E. coli* | ST10 | A | K-12 derivative, matches it |
| *E. coli* O157:H7 Sakai | *E. coli* | ST11 | E | *stx1A*, *stx1B*, *stx2A*, *stx2B*, *eae*, *tir*, *espA* |
| *Salmonella enterica* | **not *E. coli*** | — | Non Escherichia | 4.8 Mb at 52% GC: passes size and GC |
| *Staphylococcus epidermidis* | **not *E. coli*** | — | Non Escherichia | |

## Where the databases came from

`panpred/typingdb/manifest.json` records the source, version and reference for
each one, and `tools/build_typing_db.py` rebuilds the whole set from those
sources.

| Database | Source | Reference |
| --- | --- | --- |
| MLST, Achtman scheme | PubMLST, via `tseemann/mlst` | Wirth *et al.*, Mol Microbiol 60(5):1136–1151, 2006 |
| Clermont primers | `A-BN/ClermonTyping` | Clermont *et al.*, Environ Microbiol Rep 5(1):58–65, 2013; Beghain *et al.*, Microb Genom 4(7):e000192, 2018 |
| CARD | via `tseemann/abricate` | Alcock *et al.*, Nucleic Acids Res 51(D1):D690–D699, 2023 |
| Virulence, *E. coli* set | VFDB, via `tseemann/abricate` | Chen *et al.*, Nucleic Acids Res 44(D1):D694–D697, 2016 |
