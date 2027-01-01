<div align="center">

<img src="panpred/resources/icon.svg" width="112" alt="">

# PanPred

**Antibiotic resistance and sub-inhibitory growth in *Escherichia coli*, predicted from pan-genome data**

[![tests](https://github.com/DaneshMoradigaravand/PanPred/actions/workflows/ci.yml/badge.svg)](https://github.com/DaneshMoradigaravand/PanPred/actions/workflows/ci.yml)
[![macOS installer](https://github.com/DaneshMoradigaravand/PanPred/actions/workflows/release-macos.yml/badge.svg)](https://github.com/DaneshMoradigaravand/PanPred/actions/workflows/release-macos.yml)
[![paper](https://img.shields.io/badge/PLoS%20Comput%20Biol-10.1371%2Fjournal.pcbi.1006258-blue)](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006258)

Drop in a genome assembly and get two answers with an honest estimate of how much
to trust each: whether the isolate is resistant, and how well it grows when the
drug is there below the concentration that stops it — in an app, at the command
line, or from Python.

</div>

<p align="center">
  <img src="docs/images/workflow.png" alt="The PanPred workflow: training on a labelled collection produces a model bundle; an assembly passes quality control, gene calling and prediction; results are explained with SHAP, annotation, linkage groups and lineage association." width="100%">
</p>

---

## Table of contents

1. [Citation](#citation)
2. [What this is](#what-this-is)
3. [Projects merged into PanPred](#projects-merged-into-panpred)
4. [Install](#install)
5. [Use it](#use-it)
6. [What you get back](#what-you-get-back)
7. [Which genes drove the call](#which-genes-drove-the-call)
8. [Quality control](#quality-control)
9. [Manual](#manual)
10. [Data and supplementary files](#data-and-supplementary-files)
11. [Development](#development)
12. [What changed](#what-changed)
13. [Contact](#contact)

---

## Citation

This package was developed by the Moradigaravand lab as part of:

> **Prediction of antibiotic resistance in *Escherichia coli* from large-scale pan-genome data**
> D Moradigaravand, M Palm, A Farewell, V Mustonen, J Warringer, L Parts
> *PLoS Computational Biology* 14(12): e1006258 (2018).
> <https://doi.org/10.1371/journal.pcbi.1006258>

The growth models come from a second paper, and should be cited separately if you
use them:

> **Machine Learning Prediction of Resistance to Subinhibitory Antimicrobial Concentrations from *Escherichia coli* Genomes**
> S Benkwitz-Bedford, M Palm, TY Demirtas, V Mustonen, A Farewell, J Warringer, L Parts, D Moradigaravand
> *mSystems* 6(4): e00346-21 (2021).
> <https://doi.org/10.1128/mSystems.00346-21>

---

## What this is

Antibiotic resistance is usually detected by looking for determinants someone
has already characterised. The paper behind this package asked whether the
phenotype can be predicted from the genome *without* that prior knowledge, using
machine learning over the accessory genome of 1,936 *E. coli* strains. It can:
gradient boosted decision trees reached a mean accuracy of 0.91 across 11
compounds, and population structure alone reached 0.90.

PanPred is that method, packaged so it can be used on a genome of your own:

- **Comes trained.** 11 models ship with it, one per antibiotic, built on the
  collection from the paper. Install it and predict; there is nothing to train
  and nothing to download. [What they score →](panpred/pretrained/README.md)
- **Predicts 12 antibiotics** across cephalosporins, penicillins,
  aminoglycosides, trimethoprim and ciprofloxacin.
- **Takes an assembly FASTA.** Gene clusters are called by exact k-mer
  containment against a pan-genome reference — no BLAST, no annotation step, no
  compiled dependency. A Roary presence/absence table works too.
- **Says how sure it is.** Calibrated probabilities, a 95% interval from the
  ensemble, and an explicit *inconclusive* verdict rather than a coin-flip call
  dressed up as an answer.
- **Checks what you give it.** Genome size, GC content, contiguity, ambiguous
  bases and gene call rate are checked against what an *E. coli* assembly should
  look like, and a wrong-species assembly is refused rather than answered.
- **Explains itself.** SHAP values, annotation against the CARD and ResFinder
  screens of this collection, linkage grouping of co-inherited clusters, and a
  test of whether each hit is a resistance gene or just a lineage marker.
- **Ships as an app.** A macOS `.dmg`, a pip package, and a Docker image.

---

## Projects merged into PanPred

PanPred now holds the work that used to live in two other repositories of this
lab. Both are superseded; their code, their input formats and their models are
part of this package.

| Merged project | What it did | Where it is now |
| --- | --- | --- |
| [AMR_Prediction](https://github.com/DaneshMoradigaravand/AMR_Prediction) | An R/Shiny application over `gbm` that trained a gradient boosted regressor to predict growth under sub-inhibitory antimicrobial concentrations, deployed on shinyapps.io and Docker Hub | `panpred train --task growth`, `panpred predict`, and the growth section of the interface |
| [TransPred_ML](https://github.com/DaneshMoradigaravand/TransPred_ML) | The analysis code and the resistome, pan-genome and SNP input tables behind that paper | `panpred/growth.py`, and the 33 growth models PanPred ships |

So PanPred answers two questions about one genome:

- **Resistance** — susceptible or resistant at a clinical breakpoint, for 11
  antibiotics, from Moradigaravand et al. 2018.
- **Growth under sub-inhibitory concentrations** — how well the isolate grows
  when the drug is present *below* the concentration that stops it, for six
  antimicrobials at three concentrations each, measured as growth yield and
  doubling time, from Benkwitz-Bedford et al. 2021.

Both read the same gene presence/absence input, save to the same `.panpred`
format, and are applied by the same `panpred predict`, so nothing about the
resistance side changed when the growth models arrived. Which question gets
answered is a property of the model, not of the command.

```bash
panpred predict --fasta isolate.fa --panel pan_genome_reference.fa   # both
panpred predict --features genes.csv --task growth                   # growth only
panpred predict --features genes.csv --task phenotype                # resistance only
```

The growth models reproduce the published pan-genome results. Averaged over the
38 conditions, comparing like with like — the paper's per-fold mean at its best
grid point, against PanPred's held-out third that model selection never saw:

| | overall | growth yield | doubling time |
| --- | --- | --- | --- |
| Paper, resistome input | 0.434 | 0.522 | 0.346 |
| Paper, pan-genome input | 0.450 | 0.540 | 0.361 |
| Paper, SNP input | 0.375 | 0.425 | 0.324 |
| **PanPred (pan-genome)** | **0.453** | **0.549** | **0.362** |

Spearman's ρ, which is the metric that paper reports, because the measurements
are normalised residuals whose order carries the signal and whose absolute size
does not. The higher figures in that paper's abstract (0.63 and 0.59) come from
models given SNPs, accessory genes and known AMR genes together; the SNP matrix
is in neither repository, so PanPred cannot reproduce those and does not claim
them.

Full detail, including the five conditions too weak to ship, is in
**[docs/GROWTH.md](docs/GROWTH.md)**.

---

## Install

### macOS application

Download the `.dmg` from the [releases page](https://github.com/DaneshMoradigaravand/PanPred/releases),
clear the quarantine flag macOS puts on anything downloaded, then open it and
drag PanPred to Applications. No Python required.

```bash
xattr -cr ~/Downloads/PanPred-1.2.0.dmg
```

> Without that step an unsigned build is blocked by Gatekeeper, usually with
> *"PanPred is damaged and can't be opened"* — it is not damaged, only
> unsigned. If you have already installed it, the same flag can be cleared on
> the app instead: `xattr -dr com.apple.quarantine /Applications/PanPred.app`.

### pip

```bash
pip install 'panpred[gui]'      # library, CLI and graphical interface
pip install 'panpred[all]'      # plus SHAP, the Keras backend and a native window
```

### Docker

```bash
docker build -t panpred .
docker run --rm -v "$PWD:/data" panpred predict \
    --fasta /data/isolate.fasta --panel /data/pan_genome_reference.fa \
    --model-dir /data/models
```

---

## Use it

### The app

```bash
panpred gui
```

<p align="center">
  <img src="docs/images/gui.png" alt="The PanPred interface: a sidebar with numbered steps for input, antibiotics, input checks and options, beside the workflow figure." width="100%">
</p>

Four ways in: drop assembly FASTA files, paste sequences straight in, upload a
Roary presence/absence table, or load the **bundled example** of five isolates
from the paper. Tick the antibiotics, press **Predict resistance**.

<p align="center">
  <img src="docs/images/gui_results.png" alt="Results: one card per genome and antibiotic, each with the call, the calibrated probability, its 95% interval and a confidence band." width="100%">
</p>

One card per genome and antibiotic: the call, the probability with its interval,
the confidence band, and the feature coverage behind it. An amber **?** means
the evidence does not support a call — which is a result, not a failure. Below
them are the full table, the genes each genome carries that drove the call, the
quality control report, and CSV / JSON downloads.

Everything runs locally: the service listens on `127.0.0.1`, uploads go to a
private temporary directory and are deleted when the request finishes, and the
page loads nothing from the internet.

**[Interface manual →](docs/GUI.md)**

### The command line

```bash
# train a model once, on the collection shipped with this repository
panpred train \
    --metadata test_data/Metadata.csv \
    --genes    test_data/AccessoryGene.csv \
    --drug CIP --input-model G --model gb \
    --output models/

# predict for a genome of your own
panpred predict \
    --fasta my_isolate.fasta \
    --panel pan_genome_reference.fa \
    --model-dir models/ \
    --output predictions.csv

# or, if you have already run Roary
panpred predict --features gene_presence_absence.Rtab --model-dir models/
```

`panpred --help` lists every command; `panpred info` describes your
installation and the models it can find.

### Python

```python
from panpred import workflow
from panpred.bundle import ModelBundle

bundle = ModelBundle.load("models/CIP_gb_G.panpred")
result = workflow.predict(
    bundles=[bundle],
    fasta=["my_isolate.fasta"],
    panel="pan_genome_reference.fa",
)
print(result.table)
```

---

## What you get back

```
          sample antibiotic prediction  probability_resistant  probability_low  probability_high   confidence  feature_coverage
my_isolate.fasta        CIP          R                 0.8731           0.8012            0.9233         high            0.9851
my_isolate.fasta        GEN          S                 0.0712           0.0401            0.1223         high            0.9851
my_isolate.fasta        TMP          S                 0.5240           0.4015            0.6402 inconclusive            0.9851
```

Three separate things can make a call untrustworthy, and PanPred keeps them
apart because the remedies differ:

| | What it means | What to do |
|---|---|---|
| **ambiguity** | the probability sits near 0.5 | nothing — the model genuinely cannot tell |
| **ensemble spread** | the ensemble members disagree | widen the interval you quote |
| **feature coverage** | the sample supplied little of what the model needs | check the reference panel and the assembly |

The `report_call` column is `False` whenever PanPred thinks a call should not be
reported at all. Filter on it.

---

## Which genes drove the call

```bash
panpred explain --model-file models/CIP_gb_G.panpred \
    --metadata test_data/Metadata.csv --genes test_data/AccessoryGene.csv \
    --structure test_data/PopulationStructure.csv --top 20
```

```
Importance method: SHAP (mean |value| over 200 isolates)
  20 features shown, 7 are canonical resistance genes, 4 look like lineage markers, 3 linkage groups.

rank  gene                    import.     R/S prev.  lnk  flags
   1  group_1150               0.0412     0.81/0.07    1  ->resistance
   2  qnrS                     0.0387     0.44/0.01    1  AMR, ->resistance, quinolone resistance (plasmid)
   3  blaTEM                   0.0295     0.69/0.21    1  AMR, ->resistance, beta-lactamase
   5  yeiU                     0.0121     0.12/0.48    0  lineage:14, ->susceptibility

Linkage groups (presence/absence correlated above 0.8):
  group 1: group_1150, qnrS, blaTEM, sul2, aadA, strA, strB
```

Read that as one plasmid-like block carrying several canonical determinants —
not seven independent findings — plus a lineage marker the model is using as a
proxy for a resistant clade. That distinction is the whole point of the
`linkage_group` and `lineage_marker` columns.

Canonical genes are matched against a catalogue built from the CARD/ARGannot and
ResFinder screens of this very collection, which are in
[`CARD_resistance`](CARD_resistance) and
[`ResFinder_resistance`](ResFinder_resistance), plus gene-family patterns for
`bla`, `tet`, `sul`, `dfr`, aminoglycoside-modifying enzymes, `qnr`,
`gyrA`/`parC`, efflux pumps, porins and mobile elements.

---

## Quality control

```bash
panpred qc my_isolate.fasta
```

| Check | Warn | Fail |
|---|---|---|
| sequence alphabet | < 90% ACGT | < 50% ACGT |
| genome size | outside 4.2–5.9 Mb | outside 3.7–7.0 Mb |
| GC content | outside 48.3–52.5% | outside 46.0–54.5% |
| contig count | > 500 | > 2,000 |
| N50 | < 20 kb | < 5 kb |
| ambiguous bases | > 0.1% | > 2% |
| gene call rate | < 5% or > 98% present | < 1% present |
| feature coverage | < 70% | < 30% |

Failures are refused rather than answered; `--qc strict`, `--qc off` and
`--force` change that. Every PanPred model is an *Escherichia coli* model: hand
one an assembly from some other species and it still returns a confident
probability, with nothing in the number to say the input was wrong. That is why
these checks run before the model does.

---

## Manual

- **[docs/MANUAL.md](docs/MANUAL.md)** — every command and option, worked
  examples with real output, the input file formats, how to read the
  uncertainty, and how to build the installer yourself.
- **[docs/GUI.md](docs/GUI.md)** — the graphical interface, step by step.
- **[examples/](examples)** — five isolates from the paper, ready to run.

---

## Data and supplementary files

| Path | Contents |
|---|---|
| [`test_data/`](test_data) | the 1,936-genome collection from the paper: metadata, accessory genes, population structure, curated inputs |
| [`examples/`](examples) | five of those isolates, with their measured phenotypes, as a ready-to-run example |
| [`Rcode/`](Rcode) | R code for the population structure matrix |
| [`CARD_resistance`](CARD_resistance) | CARD / ARGannot screen of the collection |
| [`ResFinder_resistance`](ResFinder_resistance) | ResFinder screen of the collection |
| `GB_tuning.csv`, `RF_tuning.csv`, `LG_tuning.csv`, `NN_tuning.csv` | hyperparameter tuning results for each model |
| [`panpred/resources/amr_catalogue.tsv`](panpred/resources/amr_catalogue.tsv) | canonical resistance genes derived from the two screens above |

External, from the paper:

- [Pan-genome sequences](https://data.mendeley.com/datasets/t2pzcb37y8/1)
- [Assemblies for the newly sequenced genomes](https://data.mendeley.com/datasets/fhmbdc496y/1)

---

## Development

```bash
git clone https://github.com/DaneshMoradigaravand/PanPred.git
cd PanPred
pip install -e '.[dev]'
pytest
ruff check panpred tests tools
```

Build the macOS installer:

```bash
./packaging/build_macos_dmg.sh
```

Re-render the icon and figures after editing their SVG sources:

```bash
python tools/render_assets.py
```

---

## What changed

### 1.2

- **Two other projects merged in.**
  [AMR_Prediction](https://github.com/DaneshMoradigaravand/AMR_Prediction) and
  [TransPred_ML](https://github.com/DaneshMoradigaravand/TransPred_ML) are now
  part of PanPred and superseded by it. See
  [Projects merged into PanPred](#projects-merged-into-panpred).
- **33 growth models**, predicting how well an isolate grows under a
  sub-inhibitory concentration: six antimicrobials at three concentrations each,
  for growth yield and doubling time. They ship with the package, so nothing has
  to be trained.
- **Regression throughout.** `gbr`, `rfr`, `lasso` and `ridge`; Spearman's ρ as
  the headline metric; a 90% prediction interval that is a different width for
  every isolate, from two quantile regressors trained beside each model; and a
  percentile saying where a genome falls among the isolates the model was
  trained on.
- **One command for both questions.** Growth models read the same gene
  presence/absence table, save to the same `.panpred` bundle and are applied by
  the same `panpred predict`, which works out which question a model answers.
  `--task growth` narrows it, `--task phenotype` keeps the old behaviour.
- **The interface** lists the two kinds of model as separate groups and renders
  growth results on their own cards and in their own table.
- A second bundled example, five isolates held out of the growth training.
- **Fixes**: the quality-control warnings named *Klebsiella* before the organism
  PanPred actually predicts, which read as a claim rather than an example;
  a growth card printed `2 MG/ML` for 2 µg/ml because the heading is uppercased
  and that mangles the micro sign; `--concentration 2` was ambiguous between
  2 µg/ml and the middle concentration, and a bare number is now always µg/ml;
  a percentile could come back as 101.

### 1.1

- **11 pretrained resistance models**, one per antibiotic, found automatically
  by the app, the CLI and the API, so a fresh install predicts straight away.
- `panpred panel`, which builds a `pan_genome_reference.fa` from Roary's
  `pan_genome_sequences`, restricted by default to the clusters the models use.
- Listing models no longer unpickles them: a JSON summary is written beside each
  bundle, taking `/api/status` from 34 seconds to about a millisecond.

### 1.0

PanPred 0.1 could train a model and print a score; it could not predict for a
genome you had not labelled, and it no longer ran on a current Python. 1.0:

- **Models are saved.** `train` writes a `.panpred` bundle; `predict` applies it.
- **Assemblies are accepted.** k-mer gene calling, so no Roary run per genome.
- **A graphical interface** and a macOS `.dmg`.
- **Uncertainty, QC and explanation**, as above.
- **Correctness fixes**: scaling moved inside the pipeline (0.1 scaled the whole
  matrix before splitting, leaking test data into training and inflating its
  reported accuracy); stratified splits; `y.as_matrix()` and
  `model.predict_classes()` removed, both of which had been deleted from pandas
  and Keras years ago; the `dedup` command made reachable again.
- **Tests and CI** on Linux and macOS, Python 3.10 and 3.12.

Old commands still work: `python3 PanPred.py predict_GB ...` forwards to the new
CLI and says what it now means.

---

## Contact

**Danesh Moradigaravand**
Infectious Disease Epidemiology, Biomedical Sciences (BioMed) Division
King Abdullah University of Science and Technology (KAUST)
Building 2 (Ibn Al Haytham), Level 4, Office 4335, Thuwal 23955, Saudi Arabia

Lab website: <https://ide.kaust.edu.sa/> · Twitter: [@DaneshMoradi](https://twitter.com/DaneshMoradi)
Office: +966 12 808 0746

Questions and bug reports are welcome in the
[issue tracker](https://github.com/DaneshMoradigaravand/PanPred/issues).

---

<div align="center">
<sub>
PanPred predicts a resistance phenotype statistically, from accessory gene content.
It is a research tool, not a diagnostic: confirm every call by susceptibility testing.
</sub>
</div>
