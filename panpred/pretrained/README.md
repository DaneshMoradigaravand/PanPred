# The models that come with PanPred

One model per antibiotic, so that a prediction needs no training. They are
loaded automatically: the application finds them inside its own bundle, and
a pip install finds them in the package.

## How they were made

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
| AMC | Co-amoxiclav (amoxicillin/clavulanate) | 1680 | 0.774 | 0.710 | 0.812 | 0.545 | 0.053 |
| AMP | Ampicillin | 841 | 0.870 | 0.794 | 0.906 | 0.947 | 0.069 |
| AMX | Amoxicillin | 1094 | 0.866 | 0.863 | 0.914 | 0.879 | 0.048 |
| CET | Cephalothin | 841 | 0.901 | 0.886 | 0.926 | 0.806 | 0.051 |
| CIP | Ciprofloxacin | 1935 | 0.935 | 0.875 | 0.963 | 0.767 | 0.024 |
| CTX | Cefotaxime | 1859 | 0.950 | 0.898 | 0.958 | 0.809 | 0.022 |
| CTZ | Ceftazidime | 1935 | 0.948 | 0.870 | 0.969 | 0.762 | 0.033 |
| CXM | Cefuroxime | 1935 | 0.909 | 0.852 | 0.906 | 0.731 | 0.041 |
| GEN | Gentamicin | 1935 | 0.969 | 0.914 | 0.958 | 0.835 | 0.032 |
| TBM | Tobramycin | 841 | 0.901 | 0.867 | 0.933 | 0.784 | 0.032 |
| TMP | Trimethoprim | 841 | 0.917 | 0.913 | 0.946 | 0.888 | 0.036 |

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

