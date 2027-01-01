# PanPred: the graphical interface

Everything PanPred does, without typing a command. This manual covers the
interface only; for the command line, the file formats and the method, see the
[full manual](MANUAL.md).

1. [Starting it](#starting-it)
2. [The page at a glance](#the-page-at-a-glance)
3. [Step 1 — Input](#step-1--input)
4. [Step 2 — Antibiotics](#step-2--antibiotics)
5. [Step 3 — Input checks](#step-3--input-checks)
6. [Step 4 — Options](#step-4--options)
7. [Reading the results](#reading-the-results)
8. [Downloads](#downloads)
9. [Where it keeps things](#where-it-keeps-things)
10. [Privacy](#privacy)
11. [Troubleshooting](#troubleshooting)

---

## Starting it

**macOS application.** Download `PanPred-<version>.dmg` from the
[releases page](https://github.com/DaneshMoradigaravand/PanPred/releases), clear
the quarantine flag, then open it, drag PanPred to Applications and launch it.
Python and the libraries are inside the bundle.

```bash
xattr -cr ~/Downloads/PanPred-1.2.0.dmg
```

macOS marks everything downloaded from a browser, and because this build is
unsigned it refuses to open it — usually with *"PanPred is damaged and can't be
opened"*. Clearing the flag on the disk image before opening it is the simplest
way through. If you have already dragged the app across, clear it on the app
instead:

```bash
xattr -dr com.apple.quarantine /Applications/PanPred.app
```

Right-clicking the app and choosing **Open** also works on some versions of
macOS, but not on all of them, which is why the command is given first.

**From Python.**

```bash
pip install 'panpred[gui]'
panpred gui
```

or, for a native window instead of a browser tab:

```bash
pip install 'panpred[desktop]'
panpred-gui
```

**In Docker.**

```bash
docker run --rm -p 8711:8711 -v "$PWD:/data" panpred gui \
    --host 0.0.0.0 --no-browser --model-dir /data/models
```

Options to `panpred gui`:

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | bind address. Only change it to reach the app from another machine |
| `--port` | `8711` | port; if it is busy PanPred picks a free one and tells you |
| `--model-dir` | see [below](#where-it-keeps-things) | directory of `.panpred` models to offer |
| `--panel` | none | reference panel to use for assemblies, so you do not have to upload one |
| `--no-browser` | off | start the service without opening anything |
| `--no-native` | off | use the system browser even if a native window is available |

---

## The page at a glance

![The PanPred interface](images/gui.png)

The sidebar on the left is the whole input: four numbered steps and two
buttons. The pane on the right shows the workflow, then the results once you
have pressed **Predict resistance**. Nothing happens until you press a button —
changing an option never re-runs a prediction behind your back.

---

## Step 1 — Input

Four ways to give PanPred something to predict on. Pick one; the panel below
the radio buttons changes with your choice.

**Upload assemblies.** Drop one or more FASTA files on the box, or click it to
choose them. `.fasta`, `.fa`, `.fas`, `.fna`, `.ffn` are accepted, gzipped or
not, up to 200 MB each. Several genomes in one run is fine; each is predicted
separately. Files you have added are listed underneath with their size and a
**remove** link.

To predict from an assembly, PanPred has to recognise the gene clusters in it,
which needs a **reference panel** — see [step 4](#step-4--options).

**Paste sequences.** For a single genome you have on the clipboard. The text
must be FASTA: a `>` header line, then sequence. It is treated exactly like an
uploaded file and is never written anywhere but a temporary directory.

**Gene presence/absence table.** If you have run Roary yourself, skip the gene
calling entirely: upload `gene_presence_absence.Rtab`, its `.csv`, or any
isolates × genes 0/1 table. No reference panel is needed and the prediction is
immediate. Both table orientations are detected automatically.

**Bundled example.** Five isolates from the collection in the paper, as a gene
presence/absence table. Use it to see what the output looks like before
committing your own data. Their measured phenotypes are in
`examples/example_known_phenotypes.csv`, so you can compare — bearing in mind
these isolates were in the training collection, so the agreement you see is not
an accuracy estimate.

---

## Step 2 — What to predict

One tick box per trained model PanPred found, in two groups.

**Resistance — susceptible or resistant** lists one model per antibiotic,
showing the algorithm, the predictor set and the held-out accuracy recorded when
it was trained. These are ticked by default, so a genome dropped in without a
second thought answers the question PanPred has always answered. PanPred ships
with 11 of them, trained on the collection from the 2018 paper. What each scores,
and why piperacillin/tazobactam has no model, is in
[the models' own page](../panpred/pretrained/README.md).

**Growth under sub-inhibitory concentrations** lists the 33 growth models, each
naming the measurement, the antimicrobial and the concentration it covers, with
Spearman's ρ beside it. These answer how well the isolate grows when the drug is
present *below* the concentration that stops it, and they came into PanPred with
the AMR_Prediction and TransPred_ML projects; [docs/GROWTH.md](GROWTH.md)
explains them. They are **not** ticked by default, because 33 conditions at once
is a lot to read through — use **select all** on that group's header.

Each group's header has its own **select all** / **select none**.

A model you train takes precedence over the ones that came with PanPred: the
app looks in `./models`, then in your per-user data directory, and only then at
the packaged set. To train your own:

```bash
panpred train --metadata test_data/Metadata.csv --genes test_data/AccessoryGene.csv \
    --drug CIP --input-model G --model gb --output models/
```

then restart the app, or start it with `--model-dir` pointing at that folder.

---

## Step 3 — Input checks

**Check the input before predicting** (on by default) runs the quality control
described in the [manual](MANUAL.md#quality-control): sequence alphabet, genome
size, GC content, contig count, N50, ambiguous bases, duplicate contig names and
gene call rate, against what an *E. coli* assembly should look like.

- A **warning** does not stop anything; it travels with the result.
- A **failure** means the sample is skipped, and the results say which and why.

**Treat warnings as failures** raises the bar: anything short of a clean pass is
skipped.

**Predict anyway for samples that fail** overrides both. Use it when you know
why a sample is unusual — a deliberately partial assembly, say — and not to
silence a result you did not like.

The checks exist because PanPred's models are *Escherichia coli* models. Give
one a genome from another species and it still returns a confident probability,
with nothing in that probability to tell you the input was wrong.

---

## Step 4 — Options

**Reference panel (FASTA).** One representative nucleotide sequence per gene
cluster — Roary's `pan_genome_reference.fa` for the pan-genome the model was
trained on. Needed only for assembly or pasted input. The line underneath says
whether a panel is already configured (via `--panel` or `$PANPRED_PANEL`), in
which case you can leave this empty.

The models that ship with PanPred were trained on the pan-genome of the
collection in the paper, whose sequences are published as
[pan_genome_sequences.zip](https://data.mendeley.com/datasets/t2pzcb37y8/1).
Download that in a browser — the site runs a browser check, so `curl` gets a
403 — and turn it into a panel once:

```bash
panpred panel ~/Downloads/pan_genome_sequences.zip -o ~/pan_genome_reference.fa
```

Then point the app at it, here or with `panpred gui --panel ~/pan_genome_reference.fa`.
Without a panel the app still works: gene presence/absence tables and the
bundled example need no panel at all.

**k-mer length** (default 31). How long the exact matches have to be. Lower it
to about 21 for a fragmented or divergent assembly; raise it for more
specificity.

**Containment threshold** (default 0.80). The fraction of a cluster's k-mers
that must be found before it is called present. Lower it if the gene call rate
comes back implausibly low.

**Year of isolation.** Only needed by models trained with the `GY`, `GYS` or
`SY` predictor sets. Models trained with `G` — the ones to use for new genomes —
ignore it.

**Report influential genes per genome** (on by default) adds, under the results,
the genes each genome carries that the model leans on most, annotated and with
canonical resistance determinants flagged.

---

## Reading the strain panel

When you upload an assembly, the results open with a **Strain** panel above the
predictions. It says what the genome is before any model is asked about it.

The banner across the top is the species verdict. Green means *E. coli* and the
models apply. Red means they do not — an assembly that is confidently some other
species is refused by the input checks rather than answered, because every model
PanPred ships is an *E. coli* model and none of them would say so in the number
they returned.

Below it:

- **Sequence type** — the PubMLST Achtman ST and its clonal complex, with the
  seven-allele profile underneath. `novel` means every locus was found but the
  combination is not registered, or one locus matched no known allele; a `~` in
  the profile marks the nearest allele rather than a match.
- **Phylo-group** — the Clermont group, with a line on what that group usually
  means. This is the label most of the *E. coli* literature is organised around.
- **Resistance genes (CARD)** and **Virulence genes (VFDB)** — the genes the
  assembly carries, as chips. Hover one for its description and the identity it
  matched at. Named genes come before anonymous locus tags, so the recognisable
  ones are the ones you see first.

The gene lists answer a different question from the predictions above them. A
model works from the whole accessory genome and can call an isolate resistant
with no recognised gene present; the list says which recognised genes are there.
Where they disagree, that is worth looking at rather than worth resolving.

Many CARD hits are intrinsic to *E. coli* rather than acquired — the *acrAB* and
*emr* efflux systems, the chromosomal AmpC, *marA*. Both K-12 and O157:H7 carry
51 of them. The interesting genes are the ones not on every genome.

The panel appears only for assembly input; a presence/absence table has no
sequence to type.

## Reading the results

![Results in the PanPred interface](images/gui_results.png)

**The tiles** at the top summarise the input check: how many samples, how many
usable, how many carried warnings, how many were unusable.

**One card per genome and antibiotic.** The large letter is the call:

| Card | Meaning |
|---|---|
| red **R** | predicted resistant |
| green **S** | predicted susceptible |
| amber **?** | no call — either the probability is too close to 0.5 to distinguish, or the genome supplied too little of what the model needs |

Underneath each call:

- **the bar** — the pale fill is the probability of resistance, the solid band
  is the 95% interval across the model's ensemble. A wide band means the members
  of the ensemble disagree with each other about *this* genome.
- **confidence** — `high`, `moderate`, `low`, `inconclusive`, or
  `unreliable (low feature coverage)`.
- **feature coverage** — how much of what the model was trained on this sample
  actually supplied. Below 50% the call is marked unreliable whatever the
  probability says.

An amber card is a real answer: it means the evidence does not support a call,
which is more useful than a coin flip presented as a result.

**The table** below the cards has every column, including `ensemble_spread`,
`ambiguity`, `report_call` and which model produced each row. `report_call` is
the column to filter on if you are processing the CSV.

**Influential genes**, if you left that option on, lists per genome the
model's most-relied-on clusters that this genome carries, with their family and
mechanism, and an **AMR** tag on canonical resistance determinants.

**Quality control** at the bottom expands to the full per-sample report: the
assembly statistics and every check with its verdict.

---

---

## Reading a growth result

A growth card leads with a **percentile** rather than an S or an R: where this
isolate falls among the 1,407 the model was trained on. The number underneath it
is the prediction on the scale of the published measurements, which are
normalised residuals, with its 90% interval in brackets. The line below says
which direction is good — for growth yield higher is more growth, for doubling
time higher is *slower* growth.

The interval is a different width for every isolate, because it comes from two
quantile regressors trained beside the model rather than from one width applied
to everybody. A wide interval means the model is unsure about this particular
genome.

Growth predictions also get their own table under the cards, separate from the
resistance table, because the two kinds of answer do not belong in one column.

---

## Downloads

**Download CSV** gives the predictions table exactly as `panpred predict -o`
would write it.

**Download full report (JSON)** gives everything on the page: predictions,
feature coverage per model, assembly statistics, the complete quality control
report, the per-genome gene lists and the notes. This is the one to keep
alongside a result you intend to cite.

---

## Where it keeps things

PanPred looks for models in the first of these that exists:

1. `--model-dir` on the command line;
2. `$PANPRED_MODEL_DIR`;
3. `./models/` in the directory you started it from;
4. the per-user data directory —
   `~/Library/Application Support/PanPred/models` on macOS,
   `~/.local/share/panpred/models` on Linux,
   `%LOCALAPPDATA%\PanPred\models` on Windows.

The macOS application also looks inside its own bundle, so a `.dmg` built with
models in `packaging/payload/models/` works with nothing to configure.

To add a model to the app, train it and copy the `.panpred` file into the
per-user directory above, then restart the app.

---

## Privacy

The interface is a local web application. It listens on `127.0.0.1` — your own
machine, not the network — unless you deliberately pass `--host 0.0.0.0`.
Uploaded and pasted sequences are written to a private temporary directory,
used, and deleted when the request finishes. Nothing is sent anywhere, and the
page loads no fonts, scripts or trackers from the internet. The application
works with the network disconnected.

---

## Troubleshooting

**"No trained models found."** PanPred ships with models, so this means the
install is incomplete — a source checkout without `panpred/pretrained`, for
instance. Reinstall, or point the app at a directory of your own with
`--model-dir`. See [step 2](#step-2--antibiotics).

**"Predicting from an assembly needs a reference panel."** Upload one in step 4,
or switch step 1 to a gene presence/absence table. To build the panel for the
models that ship with PanPred, see [step 4](#step-4--options).

**Every gene call comes back absent.** The panel does not match the model's
pan-genome, or `k` is too long for a fragmented assembly. Try `k = 21` and a
threshold of 0.6, and read the quality control section.

**The page does not open.** The service may still have started; look for the
`http://127.0.0.1:8711/` line in the terminal and open it yourself, or run
`panpred gui --no-native` to force the system browser.

**The port is in use.** PanPred picks a free port and prints it. To choose one,
pass `--port`.

**It is slow on a large assembly.** Gene calling is roughly a minute per genome
against a full pan-genome panel. The progress line in the sidebar says what it
is doing. For hundreds of genomes, use the command line.

**macOS says the app is damaged.** It is unsigned, not damaged. Clear the
quarantine flag as shown at the top of this page — on the `.dmg` before opening
it, or on the installed app.

**The icon bounces once and nothing happens.** The application could not start
its own service. It says so in a dialog, and writes the reason to its log:

| | |
| --- | --- |
| macOS | `~/Library/Logs/PanPred/panpred.log` |
| Windows | `%LOCALAPPDATA%\PanPred\panpred.log` |
| Linux | `~/.local/state/panpred/panpred.log` |

`PANPRED_LOG_FILE` puts it somewhere else. The last few lines name the port and
the error; send them along if you report the problem. The same log is written
when the app starts normally, so it is also the place to look for which models
it loaded.

**Running it without a window.** `PANPRED_HEADLESS=1` starts the service and
leaves it running without opening a window or a browser, which is how the
installer is tested and how you would run the app on a machine you reach over
SSH. `PANPRED_PORT` pins the port.
