# The models that come with PanPred

Forty-four models and the reference panel they are predicted through, so that a
prediction needs neither training nor a pipeline. They are loaded automatically:
the application finds them inside its own bundle, and a pip install finds them
in the package.

- **11 resistance models**, one per antibiotic, answering the 2018 question:
  susceptible or resistant at a clinical breakpoint. Described below.
- **33 growth models**, answering the question merged in from AMR_Prediction and
  TransPred_ML: how well an isolate grows under a sub-inhibitory concentration.
  Their metrics, and the five conditions left out, are in
  [`growth_models.json`](growth_models.json); the story is in
  [docs/GROWTH.md](../../docs/GROWTH.md).
- **`pan_genome_reference.fa.gz`**, the reference panel: one representative
  sequence for each of 19,587 gene clusters, built with `panpred panel` from the
  `pan_genome_sequences` archive published with the 2018 study and restricted to
  the clusters these models use. It is what turns a raw assembly into the
  presence/absence vector a model expects, so `panpred predict --fasta` needs
  nothing else. It covers 99.9% of the resistance models' clusters and all of
  the growth models'.

  The growth models were retrained for 1.3 on the genes this panel can call. The
  two studies are separate Roary runs and cluster names do not carry between
  them, so a quarter of the growth features could never be called from an
  assembly and would have read as absent on every genome. Restricting the models
  to the callable genes cost nothing measurable -- mean Spearman 0.498 against
  0.497 over the 33 conditions, better in 18 of them -- and it means an assembly
  now gets full feature coverage rather than a silent hole.

## How the resistance models were made

Trained on the collection from the paper -- 1,936 *Escherichia coli* isolates
and 17,198 accessory gene clusters, predictor set `G` (gene presence/absence
alone, so nothing beyond an assembly is needed). For each antibiotic,
gradient boosting, a random forest, L2 logistic regression and a dense network
were each trained on the same stratified 70/30 split and the best kept by
held-out ROC AUC. Gradient boosting won every time.

Probabilities are calibrated, and every number below is from the held-out 30%,
never from data the model saw.

## What they score

| Antibiotic | | Isolates | Accuracy | Balanced | ROC AUC | Recall on resistant | Calibration error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GEN | Gentamicin | 1935 | 0.969 | 0.914 | 0.958 | 0.835 | 0.032 |
| TMP | Trimethoprim | 841 | 0.917 | 0.913 | 0.946 | 0.888 | 0.035 |
| CTX | Cefotaxime | 1859 | 0.952 | 0.899 | 0.958 | 0.809 | 0.022 |
| CET | Cephalothin | 841 | 0.901 | 0.886 | 0.925 | 0.806 | 0.055 |
| CIP | Ciprofloxacin | 1935 | 0.935 | 0.875 | 0.963 | 0.767 | 0.026 |
| CTZ | Ceftazidime | 1935 | 0.948 | 0.870 | 0.968 | 0.762 | 0.037 |
| TBM | Tobramycin | 841 | 0.905 | 0.870 | 0.932 | 0.784 | 0.033 |
| AMX | Amoxicillin | 1094 | 0.866 | 0.863 | 0.916 | 0.879 | 0.052 |
| CXM | Cefuroxime | 1935 | 0.909 | 0.852 | 0.905 | 0.731 | 0.041 |
| AMP | Ampicillin | 841 | 0.870 | 0.794 | 0.906 | 0.947 | 0.069 |
| AMC | Co-amoxiclav (amoxicillin/clavulanate) | 1680 | 0.772 | 0.708 | 0.812 | 0.545 | 0.052 |

Balanced accuracy is the one to read when a phenotype is rare: plain accuracy
of 0.94 means nothing if 94% of isolates are susceptible. Recall on resistant
isolates says how many true resistants the model actually catches.

## What is missing, and why

**TZP (Piperacillin/tazobactam)** is not shipped. Never predicted resistance on held-out data (0 of 30 resistant isolates), so the model carries no usable signal at its operating point. Its ROC AUC of 0.711 says the ranking holds a little information, but a
model that answers *susceptible* to every isolate would be worse than useless
in an application that reports a call. Train one yourself if you want to
experiment:

```bash
panpred train --metadata Metadata.csv --genes AccessoryGene.csv --drug TZP \
    --input-model G --model gb --output models/
```

## Which scikit-learn they need

A model is a pickled scikit-learn pipeline, and those do not move between
scikit-learn versions -- not even between minor ones. Measured, not assumed:

| Built with | 1.7 reads it | 1.9 reads it | 1.10 reads it |
| --- | --- | --- | --- |
| 1.7 | yes | no | no (`No module named '_loss'`) |
| 1.10 | no (`__cinit__() takes exactly 3 positional arguments`) | no | yes |

These were built with **scikit-learn 1.7**, the newest line that still supports
Python 3.9 through 3.13, so `pyproject.toml` asks for `>=1.7,<1.8`. Pinning a
single line is the price of shipping trained models at all; the alternative was
requiring scikit-learn 1.10, which needs Python 3.12 and would have shut out
anyone on an older interpreter.

If you need a newer scikit-learn, train your own -- `panpred train` writes
models for whatever version you have -- and they will be found ahead of these.

## Using your own instead

A model you train takes precedence: PanPred looks in `./models`, then in your
per-user data directory, and only then at these. `--model-dir` overrides all
of it, and so does `PANPRED_MODEL_DIR`.

## Limits worth knowing

These were trained on a single national collection of bloodstream isolates
from the United Kingdom, sampled between 2001 and 2012. Resistance mechanisms
travel, and gene content shifts between populations and over time, so treat a
prediction on a recent isolate from elsewhere as a hypothesis, not a result.
The interval and the confidence band on every prediction are there to be read.
Nothing here is a diagnostic device.

