# Growth under sub-inhibitory concentrations

PanPred answers two questions about a genome. The first is the one it has always
answered: *is this isolate resistant or susceptible?* The second was added by
merging in the work behind
[Benkwitz-Bedford et al., *mSystems* 6(4): e00346-21 (2021)](https://doi.org/10.1128/mSystems.00346-21):
*how well does this isolate grow when the drug is present below the
concentration that stops it?*

That second question matters because most of the antimicrobial an organism meets
is not at a clinical breakpoint. Sub-inhibitory concentrations occur in treated
patients between doses, in the gut during therapy, and throughout the
environment, and they select for resistance without ever stopping growth. An
isolate that grows well at 2 µg/ml cefotaxime is doing something that a
resistant/susceptible call does not describe.

## What was merged

Two repositories of Danesh Moradigaravand's held that work, and both are now
part of PanPred:

| Repository | What it was | Where it went |
| --- | --- | --- |
| [AMR_Prediction](https://github.com/DaneshMoradigaravand/AMR_Prediction) | An R/Shiny application over `gbm`, deployed on shinyapps.io and Docker Hub, that trained a gradient boosted regressor on resistome features and plotted its performance | `panpred train --task growth`, `panpred predict`, and the growth section of PanPred's own interface |
| [TransPred_ML](https://github.com/DaneshMoradigaravand/TransPred_ML) | The analysis notebook, the three input matrices (resistome, pan-genome, SNP) and the cross-validation result tables for the paper | `panpred/growth.py` (the readers and the condition definitions) and the 33 growth models PanPred ships |

Nothing about the resistance side of PanPred changed when they were merged in.
The two kinds of model read the same input, save to the same `.panpred` format,
and are applied by the same `panpred predict` command; which question is being
answered is a property of the model, not of the command.

## The experiment behind the models

1,407 *Escherichia coli* isolates were grown in a plate reader against six
antimicrobials, each at three concentrations below the one that stops growth,
plus a drug-free control. Two things were measured for every isolate in every
well:

- **growth yield** — how much biomass was produced. Higher is more growth.
- **doubling time** — how fast it grew. *Higher is slower growth*, so for this
  measurement a high prediction is the worse-performing isolate.

Both are reported as normalised residuals rather than raw optical densities, so
their absolute size means little and their *order* is the signal. That is why
Spearman's ρ, which measures how well a model ranks isolates, is the headline
metric here and not R².

| Antimicrobial | Class | Concentrations (µg/ml) |
| --- | --- | --- |
| CAM | Phenicol | 0.5 · 1 · 2 |
| CIP | Fluoroquinolone | 0.002 · 0.004 · 0.008 |
| CTX | Third-generation cephalosporin | 0.5 · 1 · 2 |
| KAN | Aminoglycoside | 4 · 8 · 16 |
| TET | Tetracycline | 0.3 · 0.6 · 1.25 |
| TRIM | Folate pathway antagonist | 0.125 · 0.25 · 0.5 |

`low`, `medium` and `high` name those three concentrations in order. They are
not comparable between drugs: "high" is 0.008 µg/ml for ciprofloxacin and
16 µg/ml for kanamycin.

## Using the shipped models

The growth models are installed with PanPred, so nothing has to be trained:

```bash
# everything PanPred knows about one genome: resistance and growth
panpred predict --fasta isolate.fa --panel pan_genome_reference.fa

# just the growth side
panpred predict --features genes.csv --task growth

# one measurement, one concentration
panpred predict --features genes.csv --task growth --assay yield --concentration high

# one antimicrobial, both measurements, all three concentrations
panpred predict --features genes.csv --task growth --drug CTX
```

`panpred info` lists the resistance models and the growth models separately,
with Spearman's ρ beside each growth model.

### What comes back

```
Growth under sub-inhibitory concentrations
     sample antibiotic concentration  assay_label  prediction  prediction_low  prediction_high  percentile confidence
 isolate.fa        CTX             2 Growth yield      1.2834         -0.7469           3.8279        38.0   moderate
```

- **prediction** — on the scale of the published measurements. Read it with the
  `direction` field: for growth yield higher is more growth, for doubling time
  higher is slower growth.
- **prediction_low / prediction_high** — a 90% interval, and a different width
  for every isolate. It comes from two quantile regressors trained beside the
  model, at the 5th and 95th percentiles, so it is wide where the model is
  unsure about *this* genome. Each model records how often that interval
  actually held on held-out data, which is typically 83–88% rather than the
  nominal 90%; `panpred info --json` reports it.
- **percentile** — where the isolate falls among the 1,407 the model was trained
  on. A normalised residual of 1.28 means nothing by itself; "grows better than
  38% of the collection at this concentration" means something, and this is the
  column to read first.
- **confidence** — `high`, `moderate`, `low`, or
  `unreliable (low feature coverage)`. It combines how wide the interval is,
  judged against the spread of the measurements themselves, with how much of the
  model's gene set the input actually described.

## Training your own

```bash
panpred train --task growth \
  --outcomes SupplementalTableS1.csv \
  --genes gene_presence_absence.Rtab \
  --assay yield --drug CTX --concentration high \
  --model gbr --cross-validate 5 \
  --output models/
```

`--genes` takes the same Roary table `panpred train` takes for resistance.
`--resistome` takes an ARIBA resistance-gene table instead, which is the other
predictor set the paper compared; it is smaller and faster and scored about 0.04
Spearman lower on the conditions tested here.

Algorithms: `gbr` (gradient boosted regression trees, the default and the
paper's choice), `rfr` (random forest), `lasso` and `ridge`.

### Why the unnamed clusters are dropped

Roary names the clusters it cannot identify `group_1`, `group_2` and so on, and
those numbers belong to the run that produced them. `group_53525` in this
collection's pan-genome is not `group_53525` in anyone else's. A model that
depends on them therefore cannot be applied to another collection at all, even
though the column names appear to match — which is the worst kind of failure,
because it produces numbers rather than an error.

`panpred train --task growth` drops them by default and keeps the named genes.
On the published data that costs 0.003 Spearman on average, measured across six
conditions, and it is what makes the shipped models usable on a genome that was
assembled and annotated somewhere else. `--keep-unnamed-clusters` turns the
behaviour off for a model you only intend to apply to its own collection.

## How the shipped models were chosen

Each of the 38 conditions was tuned over a grid of boosting hyperparameters
(`max_depth` 2/3/5 × `n_estimators` 200/500 × `learning_rate` 0.05/0.1),
selected by 3-fold cross-validation on the training half alone, and then scored
once on a held-out third that the tuning never saw. The held-out score is what
each bundle records and what `panpred info` reports.

Random forests were compared too. They won 20 of the 38 conditions, but by 0.011
Spearman on average while being 16 times larger on disk: shipping them would
have made the model set 133 MB instead of 13 MB. They remain available as
`--model rfr` for anyone training their own.

Five conditions are **not** shipped, because held-out Spearman below 0.3 gives a
ranking too close to arbitrary to put in front of a user. They are listed with
their scores in `panpred/pretrained/growth_models.json`, and they are all
doubling time at low concentrations, where the paper's own numbers are lowest
too.

## Reading the numbers honestly

- A growth prediction is a **ranking**, not a measurement. It will tell you which
  of two isolates grows better at a concentration far more reliably than it will
  tell you how much either grows.
- The models were trained on one collection of 1,407 isolates from one set of
  plate-reader experiments. Growth is sensitive to medium, temperature and
  inoculum in ways resistance calls are not, so absolute values will not
  transfer to another laboratory's assay even where the ranking does.
- The same quality control runs before a growth prediction as before a
  resistance prediction, and for the same reason: every PanPred model is an
  *E. coli* model, and handed another species it will still return a number.
- Doubling time at low concentrations is weakly predictable from the genome,
  here and in the paper. Where a model is shipped at ρ around 0.3, treat it as
  a weak signal and say so in anything you publish from it.

## Citation

If you use the growth models, cite the paper they come from:

> Benkwitz-Bedford S, Palm M, Demirtas TY, Mustonen V, Farewell A, Warringer J,
> Parts L, Moradigaravand D. Machine Learning Prediction of Resistance to
> Subinhibitory Antimicrobial Concentrations from *Escherichia coli* Genomes.
> *mSystems* 6(4): e00346-21 (2021). doi:10.1128/mSystems.00346-21

and PanPred's own paper for the resistance models:

> Moradigaravand D, Palm M, Farewell A, Mustonen V, Warringer J, Parts L.
> Prediction of antibiotic resistance in *Escherichia coli* from large-scale
> pan-genome data. *PLoS Computational Biology* 14(12): e1006258 (2018).
> doi:10.1371/journal.pcbi.1006258
