# PanPred manual

Predicting antibiotic resistance in *Escherichia coli* from pan-genome data.

This manual covers every command, every option, and the decisions you have to
make along the way. If you only want to predict resistance for a genome you
already have, read [Quick start](#quick-start) and stop there.

1. [Quick start](#quick-start)
2. [Installation](#installation)
3. [The graphical interface](#the-graphical-interface)
4. [Concepts](#concepts)
5. [Command reference](#command-reference)
   - [`panpred preprocess`](#panpred-preprocess)
   - [`panpred train`](#panpred-train)
   - [`panpred predict`](#panpred-predict)
   - [`panpred explain`](#panpred-explain)
   - [`panpred qc`](#panpred-qc)
   - [`panpred info`](#panpred-info)
   - [`panpred gui`](#panpred-gui)
6. [Worked examples](#worked-examples)
7. [Reading the output](#reading-the-output)
8. [Quality control](#quality-control)
9. [Uncertainty](#uncertainty)
10. [Interpreting which genes matter](#interpreting-which-genes-matter)
11. [Input file formats](#input-file-formats)
12. [Python API](#python-api)
13. [Troubleshooting](#troubleshooting)
14. [Upgrading from PanPred 0.1](#upgrading-from-panpred-01)

---

## Quick start

```bash
pip install 'panpred[gui]'

# 1. train a model for ciprofloxacin on the data shipped with this repository
panpred train \
    --metadata test_data/Metadata.csv \
    --genes    test_data/AccessoryGene.csv \
    --drug CIP --input-model G --model gb \
    --output models/

# 2. predict for a new assembly
panpred predict \
    --fasta my_isolate.fasta \
    --panel pan_genome_reference.fa \
    --model-dir models/

# 3. or do all of it by pointing and clicking
panpred gui
```

Step 2 needs a *reference panel*: one representative nucleotide sequence per
gene cluster, which is Roary's `pan_genome_reference.fa` for the pan-genome the
model was trained on. See [Gene calling](#gene-calling-from-an-assembly) for why,
and for the alternative if you do not have one.

---

## Installation

### macOS application (no Python needed)

Download `PanPred-<version>.dmg` from the
[releases page](https://github.com/DaneshMoradigaravand/PanPred/releases), clear
the quarantine flag macOS puts on it, then open it and drag PanPred to
Applications:

```bash
xattr -cr ~/Downloads/PanPred-1.2.0.dmg
open ~/Downloads/PanPred-1.2.0.dmg
```

This build is unsigned, so without that first command Gatekeeper refuses it,
usually reporting that the app is damaged. It is not damaged. If the app is
already in Applications, clear the flag there instead:

```bash
xattr -dr com.apple.quarantine /Applications/PanPred.app
```

The application contains the graphical interface and everything it needs. To use
the command line as well, install the Python package too.

### pip

```bash
pip install 'panpred[gui]'          # library, CLI and graphical interface
pip install 'panpred[desktop]'      # the above, in a native window
pip install 'panpred[explain]'      # adds SHAP explanations
pip install 'panpred[deep]'         # adds the Keras backend for --model dl
pip install 'panpred[all]'          # everything
```

From a clone:

```bash
git clone https://github.com/DaneshMoradigaravand/PanPred.git
cd PanPred
pip install -e '.[dev]'
pytest
```

### Docker

```bash
docker build -t panpred .
docker run --rm -v "$PWD:/data" panpred predict \
    --fasta /data/isolate.fasta --panel /data/pan_genome_reference.fa \
    --model-dir /data/models
```

For the interface, publish the port and bind to all interfaces:

```bash
docker run --rm -p 8711:8711 -v "$PWD:/data" panpred gui \
    --host 0.0.0.0 --no-browser --model-dir /data/models
```

### Building the macOS installer yourself

```bash
./packaging/build_macos_dmg.sh
```

To ship models inside the app, put them in `packaging/payload/` first:

```bash
mkdir -p packaging/payload/models
cp models/*.panpred packaging/payload/models/
cp pan_genome_reference.fa packaging/payload/
./packaging/build_macos_dmg.sh
```

To sign and notarise:

```bash
export PANPRED_CODESIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)"
export PANPRED_NOTARY_PROFILE=panpred     # xcrun notarytool store-credentials
./packaging/build_macos_dmg.sh
```

The same build runs in GitHub Actions on every published release
(`.github/workflows/release-macos.yml`), so tagging a release produces a `.dmg`
without a Mac of your own.

---

## The models that come with PanPred

44 models ship with the package: 11 resistance models, one per antibiotic, and
33 growth models covering six antimicrobials at three sub-inhibitory
concentrations each, for two growth measurements. A reference panel of 19,587
gene cluster sequences ships beside them. They are all found automatically, so a
fresh install predicts straight away, from a Roary table or from a bare
assembly:

```bash
panpred predict --features gene_presence_absence.Rtab --output calls.csv
panpred predict --fasta my_isolate.fasta --output calls.csv
```

They were trained on the collection from the paper -- 1,936 isolates, 17,198
accessory gene clusters, predictor set `G` -- by training gradient boosting, a
random forest, L2 logistic regression and a dense network on the same stratified
70/30 split for each antibiotic and keeping the best by held-out ROC AUC.
Gradient boosting won every time.

| Antibiotic | Accuracy | Balanced | ROC AUC | Recall on resistant |
| --- | ---: | ---: | ---: | ---: |
| GEN | 0.969 | 0.914 | 0.958 | 0.835 |
| TMP | 0.917 | 0.913 | 0.946 | 0.888 |
| CTX | 0.952 | 0.899 | 0.958 | 0.809 |
| CET | 0.901 | 0.886 | 0.925 | 0.806 |
| CIP | 0.935 | 0.875 | 0.963 | 0.767 |
| CTZ | 0.948 | 0.870 | 0.968 | 0.762 |
| TBM | 0.905 | 0.870 | 0.932 | 0.784 |
| AMX | 0.866 | 0.863 | 0.916 | 0.879 |
| CXM | 0.909 | 0.852 | 0.905 | 0.731 |
| AMP | 0.870 | 0.794 | 0.906 | 0.947 |
| AMC | 0.772 | 0.708 | 0.812 | 0.545 |

Read balanced accuracy rather than accuracy where a phenotype is rare: 0.94
accuracy means nothing when 94% of isolates are susceptible.

**TZP has no model.** It never predicted resistance on held-out data, so
shipping it would have meant an application that answers *susceptible* to every
isolate and sounds confident doing it. `panpred train --drug TZP` will
still build one if you want to experiment.

These models come from one national collection of bloodstream isolates, so a
prediction on a recent isolate from elsewhere is a hypothesis rather than a
result. The interval and confidence band on every prediction are there to be
read. Details in [panpred/pretrained/README.md](../panpred/pretrained/README.md).

**Your own models take precedence.** PanPred looks in `./models`, then your
per-user data directory, then the packaged set; `--model-dir` and
`PANPRED_MODEL_DIR` override everything.

---

### The growth models

The other 33 answer the question merged in from
[AMR_Prediction](https://github.com/DaneshMoradigaravand/AMR_Prediction) and
[TransPred_ML](https://github.com/DaneshMoradigaravand/TransPred_ML): how well
an isolate grows when the drug is present *below* the concentration that stops
it. That is a number rather than a label, so they are regressions, and
Spearman's ρ is the metric, because the measurements are normalised residuals
whose order carries the signal.

```bash
panpred predict --features gene_presence_absence.Rtab --task growth
```

They were trained on the 2021 collection -- 1,407 isolates, the 7,720 named
genes of its pan-genome -- by training gradient boosted regression trees and a
lasso on the same 70/30 split for each condition and keeping the better by
held-out Spearman.

| Condition | ρ | | Condition | ρ |
| --- | ---: | --- | --- | ---: |
| yield, CTX high | 0.710 | | yield, CAM high | 0.562 |
| yield, CTX medium | 0.702 | | yield, KAN high | 0.555 |
| yield, CTX low | 0.684 | | doubling, CTX low | 0.433 |
| doubling, TET high | 0.672 | | yield, TET low | 0.486 |
| yield, TRIM low | 0.647 | | doubling, TET low | 0.457 |
| yield, TRIM high | 0.632 | | yield, CIP medium | 0.441 |
| yield, TET high | 0.605 | | yield, KAN low | 0.443 |
| yield, CIP high | 0.602 | | doubling, NONE | 0.429 |
| yield, TET medium | 0.596 | | doubling, TRIM medium | 0.409 |
| doubling, CTX high | 0.592 | | yield, CAM medium | 0.405 |
| yield, TRIM medium | 0.588 | | yield, NONE | 0.405 |
| doubling, KAN high | 0.571 | | doubling, CAM high | 0.401 |
| yield, KAN medium | 0.565 | | and nine more from 0.30 to 0.38 | |

Five conditions are **not** shipped, all of them doubling time at a low or
medium concentration, because held-out Spearman below 0.3 gives a ranking too
close to arbitrary to put in front of a user:
`doubling:CIP:low` (0.254), `doubling:CIP:high` (0.223),
`doubling:CAM:medium` (0.171), `doubling:KAN:low` (0.143) and
`doubling:CAM:low` (0.106). The paper's own numbers are lowest there too. They
are listed with full metrics in `panpred/pretrained/growth_models.json`.

Random forests were compared as a third candidate and won 20 of the 38
conditions, but by 0.011 Spearman on average at 6.3 MB per model against
0.39 MB: shipping them would have made the set 133 MB rather than 13 MB. Use
`--model rfr` if you are training your own and do not care about size.

**[docs/GROWTH.md](GROWTH.md)** covers the experiment, how to read a growth
prediction, and how the numbers compare with the published ones.

## The graphical interface

```bash
panpred gui
```

A window opens (or a browser tab, if `pywebview` is not installed) at
`http://127.0.0.1:8711/`. Nothing leaves your machine: the interface is served
by a local process, uploads go to a private temporary directory, and that
directory is deleted when the request finishes.

The sidebar has four steps — **Input**, **Antibiotics**, **Input checks** and
**Options** — and two buttons, *Predict resistance* and *Check input only*.
Input can be uploaded assemblies, pasted FASTA, a gene presence/absence table
you already have, or the bundled example of five isolates from the paper.

Results appear as one card per genome and antibiotic: the call, the calibrated
probability with its interval, the confidence band, and the feature coverage.
Below them are the full table, a per-genome list of the influential genes that
genome carries, the complete QC report, and buttons to download the predictions
as CSV or the whole report as JSON.

**Every step and option is documented in [the interface manual](GUI.md).**

Where the app looks for models, in order:

1. `--model-dir` on the command line;
2. `$PANPRED_MODEL_DIR`;
3. `./models/` if it exists;
4. `~/Library/Application Support/PanPred/models` on macOS,
   `~/.local/share/panpred/models` on Linux,
   `%LOCALAPPDATA%\PanPred\models` on Windows.

The macOS application also looks inside itself, so a `.dmg` built with models in
`packaging/payload/models/` works with nothing to configure.

---

## Concepts

### Predictor sets

The paper evaluates six combinations of three kinds of information, and PanPred
calls them *input models*:

| Code  | Uses                                                   |
|-------|--------------------------------------------------------|
| `G`   | accessory gene presence/absence                        |
| `GY`  | accessory genes + year of isolation                    |
| `GS`  | accessory genes + population structure                 |
| `GYS` | accessory genes + year + population structure          |
| `S`   | population structure alone                             |
| `SY`  | population structure + year                            |

`G` is the one to use for prediction on new genomes: it is the only set that
needs nothing but the genome itself. `S` and `SY` are interesting scientifically
— the paper gets a mean accuracy of 0.90 from population structure alone — but
to apply them to a new isolate you must first place it in the same clustering,
which PanPred does not do for you.

### Algorithms

| Key  | Model                                 | Notes                                            |
|------|---------------------------------------|--------------------------------------------------|
| `gb` | gradient boosted decision trees       | best in the paper (mean accuracy 0.91). Default. |
| `rf` | random forest                         | fast, reports out-of-bag accuracy                |
| `lr` | L2 logistic regression                | interpretable per-gene coefficients              |
| `dl` | dense neural network                  | Keras when installed, scikit-learn otherwise     |

### Model bundles

Training writes a `.panpred` bundle: the fitted pipeline, the exact order of the
features it expects, which antibiotic it predicts, the calibration method, and
the metrics it achieved. Prediction loads a bundle; nothing is retrained. This
is the main thing PanPred 0.1 could not do.

### Gene calling from an assembly

A model trained on Roary clusters can only be applied to a genome that has been
described in the same vocabulary. The thorough route is Prokka + Roary on your
genome together with the reference collection. PanPred offers a cheaper route
for one genome at a time: given a **reference panel** — one representative
sequence per cluster, which is what Roary's `pan_genome_reference.fa` is — a
cluster is called present when the assembly matches that representative at
`--identity` (default 0.95) or better, measured from exact k-mer containment
(default `k=31`) on either strand.

PanPred ships a panel, built from the `pan_genome_sequences` archive published
with the study and restricted to the clusters its own models use. So
`panpred predict --fasta isolate.fasta` works on its own, with no panel to find
and no pipeline to run. Pass `--panel` to override it, which is what you want
when predicting with a model you trained on your own Roary run: cluster names
from two separate Roary runs do not mean the same thing.

**On the threshold.** Up to 1.2 a cluster was called when 0.8 of its k-mers were
present. That reads like a lenient cut and is not one: a single substitution
destroys *k* consecutive k-mers, so at k=31 it demands about 99.3% nucleotide
identity — far stricter than the 95% identity Roary clusters at. The effect was
backwards. K-12 MG1655 (4.64 Mb) called 1,203 clusters and the larger, more
accessory-rich O157:H7 Sakai (5.50 Mb) called only 722. Cutting on identity,
estimated as `containment ** (1/k)`, gives 2,886 and 3,500 — the right way
round. `--threshold` still cuts on raw containment if you want the old
behaviour.

This is exact k-mer containment, so it needs no BLAST and no compiled
dependency. It will not resolve paralogues or alleles; if you need that, run
Roary and pass the result with `--features`.

---

## Command reference

Every command accepts `--json` for machine-readable output and `--quiet` to
suppress progress messages.

### `panpred preprocess`

Turn Roary output into the tables models train on.

```
panpred preprocess {create,encode,dedup} [options]
```

| Option | Meaning |
|---|---|
| `-m, --metadata` | isolate metadata CSV |
| `-g, --genes` | gene presence/absence table |
| `-s, --structure` | population structure table |
| `-r, --rtab` | Roary `gene_presence_absence.Rtab` (for `dedup`) |
| `-a, --gene-presence-absence` | Roary `gene_presence_absence.csv` (for `dedup`) |
| `-d, --drug` | antibiotic code, e.g. `CIP`, or a column number |
| `-i, --input-model` | predictor set: `G`, `GY`, `GS`, `GYS`, `S`, `SY` |
| `-o, --output` | output file |

- **`create`** joins metadata, genes and structure into one table whose first
  column is the phenotype.
- **`encode`** turns a population structure table's labels into integers.
- **`dedup`** reduces a Roary Rtab: drops clusters Roary gave a non-unique gene
  name, then collapses clusters whose presence/absence pattern is identical
  across every isolate.

### `panpred train`

```
panpred train --metadata M --genes G --drug CIP [options]
```

| Option | Default | Meaning |
|---|---|---|
| `-m, --metadata` | | isolate metadata CSV |
| `-g, --genes` | | gene presence/absence table |
| `-s, --structure` | | population structure table |
| `-c, --curated` | | a table from `preprocess create`, instead of the three above |
| `-d, --drug` | `CIP` | antibiotic to predict |
| `-i, --input-model` | `G` | predictor set |
| `--model` | `gb` | `lr`, `rf`, `gb` or `dl` |
| `-r, --test-size` | `0.3` | held-out fraction |
| `--cross-validate K` | off | also report K-fold cross-validated accuracy |
| `--calibrate` | `sigmoid` | `sigmoid`, `isotonic` or `none` |
| `-o, --output` | | bundle path, or a directory to name it in |
| `--note` | | free text stored in the bundle |
| `--explain` | off | also report the most predictive genes |
| `--importance` | `auto` | `auto`, `shap`, `permutation`, `builtin` |
| `--top` | `25` | how many features to report |
| `--annotation` | | Roary `gene_presence_absence.csv`, for gene products |

Model-specific: `-p/--penalty` (lr), `--n-estimators`, `--max-features` (rf, gb),
`--learning-rate` (gb), `--first-layer`, `--inter-layer`, `--layers`,
`--dropout` (dl).

With `--task growth` the command trains a growth model instead, and these apply:

| Option | Default | Meaning |
|---|---|---|
| `--task` | `phenotype` | `phenotype` (resistant/susceptible) or `growth` |
| `--outcomes` | | table of growth measurements (`SupplementalTableS1.csv`) |
| `--assay` | `yield` | `yield` (growth yield) or `doubling` (doubling time) |
| `--concentration` | | `low`, `medium`, `high`, or the value in µg/ml |
| `--resistome` | | ARIBA resistance-gene table, in place of `--genes` |
| `--min-prevalence` | `5` | drop genes present in fewer isolates than this |
| `--keep-unnamed-clusters` | off | keep `group_NNNNN` clusters (see below) |
| `--alpha` | | penalty, for `lasso` and `ridge` |

`--model` then takes `gbr`, `rfr`, `lasso` or `ridge`, and `-d/--drug` takes one
of `CAM`, `CIP`, `CTX`, `KAN`, `TET`, `TRIM` or `none` for the drug-free
control. A bare number given to `--concentration` is always read as µg/ml and
never as an ordinal, because `2` is a real concentration for cefotaxime and
chloramphenicol.

```bash
panpred train --task growth \
  --outcomes SupplementalTableS1.csv --genes gene_presence_absence.Rtab \
  --assay yield --drug CTX --concentration high --output models/
```

**Why `group_NNNNN` clusters are dropped.** Roary numbers the clusters it cannot
identify per run, so `group_53525` in one collection's pan-genome is not
`group_53525` in another. A model that depends on them cannot be applied to
anyone else's assembly even though the column names appear to match, which
produces numbers rather than an error. Dropping them costs 0.003 Spearman on the
published data and is the default for that reason.

### `panpred predict`

```
panpred predict --fasta A.fasta [B.fasta ...]
panpred predict --fasta A.fasta --typing
panpred predict --features presence_absence.csv --model-file models/CIP_gb_G.panpred
panpred predict --features presence_absence.csv --task growth --drug CTX
```

With no filters every model found is used, so one command answers both
questions. The output keeps them in separate blocks, because a resistance model
answers with a label and a growth model with a number.

| Option | Default | Meaning |
|---|---|---|
| `-f, --fasta` | | assembly FASTA file(s), optionally gzipped |
| `--panel` | PanPred's own | reference panel of cluster sequences |
| `--features` | | a ready-made presence/absence table instead |
| `-s, --structure` | | population structure, if the model uses it |
| `--year` | | year of isolation, if the model uses it |
| `--model-file` | | one or more bundles |
| `--model-dir` | PanPred's model dir | a directory of bundles |
| `-d, --drug` | all | restrict to these antibiotics, comma separated |
| `--task` | `all` | `all`, `phenotype` or `growth` |
| `--assay` | all | growth models only: `yield` or `doubling` |
| `--concentration` | all | growth models only: `low`, `medium` or `high` |
| `-k, --kmer` | `31` | k-mer length for gene calling |
| `--identity` | `0.95` | nucleotide identity needed to call a cluster present |
| `-t, --threshold` | | cut on raw k-mer containment instead, as before 1.3 |
| `--qc` | `normal` | `normal`, `strict` or `off` |
| `--force` | off | predict even for samples that fail QC |
| `--explain` | off | list influential genes found in each genome |
| `--typing` | off | also type each assembly: species, ST, phylo-group, genes |
| `-o, --output` | | write predictions to this CSV |

### `panpred explain`

```
panpred explain --model-file models/CIP_gb_G.panpred \
    --metadata test_data/Metadata.csv \
    --genes    test_data/AccessoryGene.csv \
    --structure test_data/PopulationStructure.csv \
    --top 30 --output cip_report.json
```

The training data has to be supplied again: a bundle stores the model, not the
70 MB of features behind it.

| Option | Default | Meaning |
|---|---|---|
| `--model-file` | required | bundle to explain |
| `-m/-g/-s/-c` | | the inputs the model was trained on |
| `--top` | `25` | features to report |
| `--importance` | `auto` | `auto`, `shap`, `permutation`, `builtin` |
| `--lineage-cutoff` | chosen automatically | structure column treated as the lineage |
| `--annotation` | | Roary `gene_presence_absence.csv` |
| `-o, --output` | | write the full report as JSON |

### `panpred panel`

Builds the reference panel that predicting from an assembly needs, out of
Roary's per-cluster sequences.

```bash
panpred panel pan_genome_sequences.zip -o pan_genome_reference.fa
panpred panel path/to/pan_genome_sequences/          # a directory works too
```

| Option | Meaning |
|---|---|
| `source` | `pan_genome_sequences` directory, or a `.zip` of one |
| `-o, --output` | panel to write (default `pan_genome_reference.fa`) |
| `--model-file` | restrict to these models' clusters |
| `--model-dir` | restrict to the clusters of the models in this directory |
| `--all-clusters` | keep every cluster, not only the ones the models use |

One representative per cluster -- the first sequence in its file -- with
alignment gaps removed. By default the panel is restricted to the clusters the
models actually predict from, because the published sequences include the core
genome, which no model uses; the command reports how much of the models'
feature space the panel covers, and warns if it is under half, which usually
means the sequences and the models come from different pan-genomes.

### `panpred type`

```
panpred type isolate.fasta [more.fasta ...]
panpred type isolate.fasta --json
panpred type isolate.fasta --no-genes
```

Species, MLST sequence type, Clermont phylo-group, and CARD and virulence gene
profiles, all from the assembly. Every database needed ships inside PanPred, so
this needs no download and no BLAST. Exits non-zero if any assembly is not
*E. coli*, which makes it usable as a gate in a pipeline.

| Option | Default | Meaning |
|---|---|---|
| `--identity` | `0.95` | nucleotide identity at which a gene is called present |
| `--no-genes` | off | skip the CARD and virulence screens, the slow part |
| `--max-genes` | `15` | how many genes of each kind to print; `--json` prints all |

Roughly three seconds per genome for species, ST and phylo-group, eight with the
gene screens. See **[TYPING.md](TYPING.md)** for what each answer rests on.

### `panpred qc`

```
panpred qc isolate_*.fasta
```

Runs the assembly checks and prints them. Exit status 1 if any assembly fails.

### `panpred info`

```
panpred info                        # this installation
panpred info --model-dir models/    # and every model in a directory
```

### `panpred gui`

```
panpred gui [--host 127.0.0.1] [--port 8711] [--model-dir DIR] [--panel FILE]
            [--no-browser] [--no-native]
```

---

## Worked examples

The commands below use the files in `test_data/`, which are the 1,936 *E. coli*
genomes from the paper.

### 1. Look around first

```bash
panpred info
```

```
PanPred 1.2.0 (Python 3.12.1)
AMR catalogue: 96 canonical resistance genes
SHAP explanations: available
Model directory: /usr/lib/python3.12/site-packages/panpred/pretrained
GEN  Gentamicin       gb  G  accuracy 0.969  balanced 0.914
TMP  Trimethoprim     gb  G  accuracy 0.917  balanced 0.913
CTX  Cefotaxime       gb  G  accuracy 0.950  balanced 0.898
...
```

Those are the models that come with PanPred. Nothing has to be trained before
the first prediction.

### 2. Train a ciprofloxacin model

```bash
panpred train \
    --metadata test_data/Metadata.csv \
    --genes    test_data/AccessoryGene.csv \
    --drug CIP --input-model G --model gb \
    --cross-validate 5 \
    --output models/
```

```
Training on 1936 isolates (448 resistant, 1488 susceptible) and 17198 features.

gb model for CIP (Ciprofloxacin), predictors: G
  accuracy            0.912
  balanced accuracy   0.871
  ROC AUC             0.951
  calibration error   0.028 (0 is perfect)
  confusion matrix    TN=432 FP=14 FN=37 TP=98
  susceptible  precision 0.921  recall 0.969  f1 0.944  n=446
  resistant    precision 0.875  recall 0.726  f1 0.794  n=135
  5-fold CV accuracy  0.907 +/- 0.014

Saved model to models/CIP_gb_G.panpred
```

(Your numbers will differ slightly; the split is seeded but library versions
move.)

### 3. Train every antibiotic at once

```bash
for drug in CTZ CTX AMP AMC TZP CXM CET GEN TBM TMP CIP; do
    panpred train \
        --metadata test_data/Metadata.csv \
        --genes    test_data/AccessoryGene.csv \
        --drug "$drug" --input-model G --model gb \
        --output models/ --quiet
done
panpred info --model-dir models/
```

### 4. Check an assembly before trusting anything

```bash
panpred qc my_isolate.fasta
```

```
my_isolate.fasta  [WARN]
  contigs          312
  total_length     5043117
  longest_contig   241889
  n50              64203
  gc_content       0.5061
  ok   sequence alphabet    0.9998
  ok   genome size          5,043,117 bp
  ok   GC content           50.6%
  ok   contig count         312 contigs
  ok   N50                  64,203 bp
  WARN ambiguous bases      0.14% of bases are ambiguous.
  ok   contig names         unique
```

### 5. Predict from the assembly

```bash
panpred predict \
    --fasta my_isolate.fasta \
    --panel pan_genome_reference.fa \
    --model-dir models/ \
    --explain \
    --output predictions.csv
```

```
Reference panel: 16 942 of 17 198 gene clusters used by the model(s) had a representative sequence.
my_isolate.fasta: QC warn - ambiguous bases [warn] 0.14% of bases are ambiguous.
Called gene presence/absence with k=31 and a containment threshold of 0.8.

          sample antibiotic prediction  probability_resistant  probability_low  probability_high confidence  feature_coverage
my_isolate.fasta        CIP          R                 0.8731           0.8012            0.9233       high            0.9851
my_isolate.fasta        AMP          R                 0.9402           0.9011            0.9688       high            0.9851
my_isolate.fasta        GEN          S                 0.0712           0.0401            0.1223       high            0.9851
my_isolate.fasta        TMP          S                 0.5240           0.4015            0.6402  inconclusive          0.9851

Influential genes found in each genome:
  my_isolate.fasta:
    blaTEM [canonical AMR] - beta-lactamase TEM
    sul2 [canonical AMR]
    aadA [canonical AMR]
    group_1150 - hypothetical / uncharacterised cluster
```

### 6. Predict from a Roary table you already have

No panel and no gene calling:

```bash
panpred predict \
    --features my_cohort_gene_presence_absence.Rtab \
    --model-dir models/ \
    --output cohort_predictions.csv
```

### 7. Ask what the model is actually using

```bash
panpred explain \
    --model-file models/CIP_gb_G.panpred \
    --metadata  test_data/Metadata.csv \
    --genes     test_data/AccessoryGene.csv \
    --structure test_data/PopulationStructure.csv \
    --annotation gene_presence_absence.csv \
    --top 20 --output cip_explanation.json
```

```
Predictive features for CIP (Ciprofloxacin)
Importance method: SHAP (mean |value| over 200 isolates)
  20 features shown, 7 are canonical resistance genes, 4 look like lineage markers, 3 linkage groups.

rank  gene                    import.     R/S prev.  lnk  flags
--------------------------------------------------------------------------
   1  group_1150               0.0412     0.81/0.07    1  ->resistance
   2  qnrS                     0.0387     0.44/0.01    1  AMR, ->resistance, quinolone resistance (plasmid)
   3  blaTEM                   0.0295     0.69/0.21    1  AMR, ->resistance, beta-lactamase
   4  sul2                     0.0188     0.57/0.18    1  AMR, ->resistance, dihydropteroate synthase
   5  yeiU                     0.0121     0.12/0.48    0  lineage:14, ->susceptibility
   ...

Linkage groups (presence/absence correlated above 0.8):
  group 1: group_1150, qnrS, blaTEM, sul2, aadA, strA, strB
  group 2: group_883, group_884

Resistance rate by lineage (largest first):
  lineage 7          n=241   resistant 12%
  lineage 14         n=198   resistant 71%
  ...
```

Read that as: the top hits are not seven independent discoveries but one
plasmid-like block (linkage group 1) carrying several canonical determinants,
plus one lineage marker that the model is using as a proxy for a resistant
clade.

### 8. Everything through the interface

```bash
panpred gui --model-dir models/ --panel pan_genome_reference.fa
```

---

## Reading the output

Each prediction row carries:

| Column | Meaning |
|---|---|
| `sample` | the file or row the prediction is for |
| `antibiotic`, `antibiotic_name` | what was predicted |
| `prediction` | `R` or `S` |
| `probability_resistant` | the calibrated probability |
| `probability_low`, `probability_high` | 95% interval across the ensemble |
| `ensemble_spread` | standard deviation across ensemble members |
| `ambiguity` | `1 - 2*abs(p - 0.5)`; 1 means a coin flip |
| `confidence` | `high`, `moderate`, `low`, `inconclusive`, or `unreliable (low feature coverage)` |
| `report_call` | `False` when PanPred thinks the call should not be reported |
| `feature_coverage` | fraction of the model's features the sample supplied |
| `uncertainty_source` | where the interval came from |
| `model`, `input_model`, `calibration` | which model produced the row |

**`report_call` is the column to filter on.** `False` means either the
probability is too close to 0.5 to distinguish, or the sample supplied too little
of what the model needs.

---

## Quality control

PanPred checks what you give it before predicting, because a model will answer
confidently for a contaminated or wrong-species assembly and nothing in the
answer will say so.

| Check | Warn | Fail |
|---|---|---|
| sequence alphabet | < 90% ACGT | < 50% ACGT (protein FASTA, corrupt file) |
| genome size | outside 4.2–5.9 Mb | outside 3.7–7.0 Mb |
| GC content | outside 48.3–52.5% | outside 46.0–54.5% |
| contig count | > 500 | > 2,000 |
| N50 | < 20 kb | < 5 kb |
| ambiguous bases | > 0.1% | > 2% |
| duplicate contig names | any | — |
| gene call rate | < 5% or > 98% present | < 1% present |
| feature coverage | < 70% | < 30% |

The thresholds are for *E. coli* short-read assemblies. `--qc strict` treats
warnings as failures; `--qc off` skips the checks; `--force` predicts anyway and
keeps the warnings attached to the result.

A GC content far from 50.6% almost always means the assembly is not *E. coli*,
and the gene clusters the model knows will not apply to it.

---

## Uncertainty

Three distinct things can make a call untrustworthy, and PanPred reports them
separately because the remedies differ.

**Ambiguity.** The probability sits near 0.5. The model saw data like this and
still cannot separate the classes. Nothing about your input is wrong.

**Ensemble spread.** The members of the ensemble disagree. The 95% interval
comes from the per-fold classifiers of the calibrated model, the trees of a
random forest, or the late stages of a boosted model, whichever the model
exposes; `uncertainty_source` says which.

**Feature coverage.** The sample supplied little of what the model was trained
on — usually because the reference panel covered few of its clusters. The
probability may be confident and still meaningless.

Probabilities are calibrated during training (`--calibrate sigmoid` by default)
because the raw scores of boosted trees are over-confident, and PanPred shows
these numbers to users rather than only a hard call. `calibration_error` in the
training metrics is the mean gap between predicted probability and observed
frequency: below about 0.05 the numbers can be read as likelihoods, above about
0.1 they should be read only as a ranking.

---

## Interpreting which genes matter

`panpred explain` answers three separate questions.

**Which features matter?** SHAP values when `shap` is installed, because for
tree ensembles they are exact, additive and *signed* — they say whether a gene
pushed towards resistance, which impurity importance cannot. Otherwise
permutation importance against balanced accuracy, with candidates pre-screened by
the model's built-in importance (permuting 17,000 columns is not affordable).

**What are they?** Each cluster is matched against a catalogue of 96 canonical
determinants built from the CARD/ARGannot and ResFinder screens of this very
collection (`panpred/resources/amr_catalogue.tsv`), and against gene-family
patterns covering `bla`, `tet`, `sul`, `dfr`, aminoglycoside-modifying enzymes,
`qnr`, `gyrA`/`parC`, efflux pumps, porins and mobile elements. Hits are flagged
`canonical_resistance_gene` and carry the drug class they confer. With
`--annotation` the Roary product description is added too.

**Do they travel together?** Accessory genes on the same plasmid or integron are
inherited as a block, so a model spreads credit across all of them and a naive
top-20 reads as twenty independent findings when it is really two. Clusters
whose presence/absence correlates above 0.8 are put in a numbered
`linkage_group`.

**Gene or lineage?** Each cluster is tested against the population structure
with Cramér's V under Bergsma's bias correction — without it, uncorrected V
rises with the number of lineages and every gene comes out "lineage-associated".
The report gives the lineage carrying most of a cluster's occurrences and that
lineage's share.

The structure matrix holds a whole hierarchy of clustering cutoffs, from two
groups to one per isolate, and the choice changes the answer. Unless you pass
`--lineage-cutoff`, PanPred picks the cutoff that yields about 40 lineages of
five or more isolates, with no single lineage holding more than half the
collection and at least 80% of isolates in a lineage big enough to reason
about — roughly sequence-type level. A cluster concentrated in one lineage is
flagged `lineage_marker`: it may be predictive only because that clade happens
to be resistant. The report also gives the resistance rate per lineage so you can
judge.

---

## Input file formats

### Metadata (`Metadata.csv`)

```
Isolate,Year,CTZ,CTX,AMP,AMX,AMC,TZP,CXM,CET,GEN,TBM,TMP,CIP
11657_5#10,2010,S,S,S,,S,S,S,S,S,S,S,S
11657_5#11,2010,S,S,R,,R,S,S,S,S,S,R,R
```

First column: isolate identifier. `Year`: isolation year. One column per
antibiotic, `R`, `S` or blank for untested. Blanks are dropped for that
antibiotic only.

| Code | Antibiotic | Class |
|---|---|---|
| CTZ | Ceftazidime | cephalosporin |
| CTX | Cefotaxime | cephalosporin |
| CXM | Cefuroxime | cephalosporin |
| CET | Cephalothin | cephalosporin |
| AMP | Ampicillin | penicillin |
| AMX | Amoxicillin | penicillin |
| AMC | Co-amoxiclav | penicillin + inhibitor |
| TZP | Piperacillin/tazobactam | penicillin + inhibitor |
| GEN | Gentamicin | aminoglycoside |
| TBM | Tobramycin | aminoglycoside |
| TMP | Trimethoprim | antifolate |
| CIP | Ciprofloxacin | fluoroquinolone |

### Gene presence/absence

Either layout is accepted and detected automatically:

- *isolates × genes*, 0/1 — what `preprocess dedup` writes;
- *genes × isolates* — Roary's `gene_presence_absence.Rtab`;
- Roary's `gene_presence_absence.csv`, whose 13 annotation columns are dropped
  and whose cells are read as present/absent.

### Population structure

Isolates × clustering cutoffs (`cutoff_2`, `cutoff_3`, …). Labels may be any
text; they are integer-encoded per column on load.

### Reference panel

A nucleotide FASTA with one representative per gene cluster. Roary's
`pan_genome_reference.fa` is exactly this; its headers look like
`>SAMPLE_00123 cluster_name` and both parts are considered when matching cluster
names.

If what you have is Roary's `pan_genome_sequences` instead -- one aligned FASTA
per cluster, which is how the data for this study was published -- build the
panel from it:

```bash
panpred panel pan_genome_sequences.zip -o pan_genome_reference.fa
```

See [`panpred panel`](#panpred-panel).

### External data from the paper

- [Pan-genome sequences](https://data.mendeley.com/datasets/t2pzcb37y8/1) --
  `pan_genome_sequences.zip` is the input to `panpred panel`. Mendeley serves
  this through a browser check, so download it in a browser rather than with
  `curl` or `wget`.
- [Assemblies for the newly sequenced genomes](https://data.mendeley.com/datasets/fhmbdc496y/1)

---

## Python API

```python
from panpred import workflow
from panpred.bundle import ModelBundle

outcome = workflow.train_model(
    metadata="test_data/Metadata.csv",
    genes="test_data/AccessoryGene.csv",
    drug="CIP",
    input_model="G",
    model="gb",
    output="models/",
)
print(outcome.metrics["accuracy"])

bundle = ModelBundle.load("models/CIP_gb_G.panpred")
result = workflow.predict(
    bundles=[bundle],
    fasta=["my_isolate.fasta"],
    panel="pan_genome_reference.fa",
)
print(result.table)
```

Useful modules: `panpred.data` (readers), `panpred.features` (design matrix and
alignment), `panpred.models` (algorithms), `panpred.genecalling` (FASTA and
k-mer containment), `panpred.qc` (quality control), `panpred.explain`
(importance, linkage, lineage), `panpred.annotate` (the AMR catalogue),
`panpred.uncertainty` (calibration and intervals).

---

## Troubleshooting

**"Predicting from an assembly needs a reference panel."** Supply
`--panel pan_genome_reference.fa`, or predict from a presence/absence table with
`--features`.

**"None of its sequence names matched the gene columns this model was trained
on."** The panel is from a different pan-genome than the model. Cluster names
must agree.

**Gene call rate near zero.** Usually the wrong panel, or `-k` too large for a
fragmented assembly. Try `-k 21` and `--threshold 0.6`, and check the QC report.

**"This model uses year of isolation, so --year is required."** Models trained
with `GY`/`GYS`/`SY` need `--year`. For routine prediction train with `G`.

**Low feature coverage warnings.** The panel covered few of the model's
clusters. Check that the panel is the one the model was trained against.

**Training is slow.** `gb` on 17,198 features takes minutes. Use `--model rf`
while experimenting, or reduce `--n-estimators`.

**SHAP is not used even though it is installed.** SHAP's tree explainer does not
support every pipeline. The report always names the method it actually used;
`--importance permutation` forces the alternative.

**macOS says the app is damaged.** It is unsigned, not damaged. Clear the
quarantine flag on the disk image before opening it, `xattr -cr
~/Downloads/PanPred-1.2.0.dmg`, or on the installed app, `xattr -dr
com.apple.quarantine /Applications/PanPred.app`.

**The app starts and quits, or the window never appears.** It could not start
its own service. The reason is in `~/Library/Logs/PanPred/panpred.log` on macOS,
`%LOCALAPPDATA%\PanPred\panpred.log` on Windows and
`~/.local/state/panpred/panpred.log` on Linux; `PANPRED_LOG_FILE` moves it.
`PANPRED_HEADLESS=1` starts the service without a window or browser, which is
useful for checking that part on its own.

---

## Upgrading from PanPred 0.1

The old `python3 PanPred.py predict_GB ...` still runs: `PanPred.py` forwards to
the new CLI and prints what the command now means.

What changed, and why:

| 0.1 | 1.0 | Why |
|---|---|---|
| `predict_GB` trains and discards the model | `train` saves a `.panpred` bundle, `predict` applies it | 0.1 could not predict for a new genome at all |
| `-d` is a column number | `--drug CIP`; numbers still work | names do not break when a column is added |
| whole matrix scaled before the split | scaling inside the pipeline | 0.1 leaked test data into training and inflated its scores |
| `y.as_matrix()` | removed | deleted from pandas 1.0; 0.1 crashes on any modern install |
| `model.predict_classes()` | removed | deleted from Keras 2.6 |
| `dedup` unreachable (`options.Accgene` typo) | works | — |
| random split | stratified split | several antibiotics are strongly imbalanced |
| hard call only | calibrated probability, interval, confidence band | a bare S/R hides how marginal a call was |
| no QC | QC gate on every input | — |
| no explanation | SHAP, annotation, linkage, lineage | — |
| binary `PanPred.bin` in the repository | pip install, Docker image, macOS `.dmg` | the committed binary was built for an old Python and no longer ran |

The old `report_LR`/`report_RF`/`report_GB`/`report_DL` files are no longer
written; the same numbers, and more, come from `--json`.
