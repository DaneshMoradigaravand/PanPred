# Bundled examples

Two small datasets, so PanPred can be run without finding data of your own. The
graphical interface loads them from its **Bundled example** input option; on the
command line, point `--features` at one of the gene tables below.

## Resistance

```bash
panpred predict --features examples/example_gene_presence_absence.csv --task phenotype
```

| File | Contents |
|---|---|
| `example_gene_presence_absence.csv` | 5 isolates × 17,198 accessory gene clusters, 0/1 |
| `example_known_phenotypes.csv` | the laboratory S/R result for those same isolates |

Compare PanPred's output against `example_known_phenotypes.csv`: 49 of the 50
calls match. These isolates were part of the training collection, so that is a
demonstration of the mechanics rather than an estimate of accuracy — for that,
read the held-out metrics a model reports when it is trained.

## Growth under sub-inhibitory concentrations

```bash
panpred predict --features examples/example_growth_genes.csv --task growth
```

| File | Contents |
|---|---|
| `example_growth_genes.csv` | 5 isolates × 7,720 named genes, 0/1 |
| `example_growth_measurements.csv` | the measured growth yield and doubling time for those isolates, in all 38 conditions |

These five were **held out** of training, so comparing the predictions against
`example_growth_measurements.csv` is a fair check. They were picked to span the
range of measured growth rather than to flatter the models: their growth yield at
2 µg/ml cefotaxime runs from −3.29 to 9.05.

Across all 33 shipped conditions, 165 predictions in total, the 90% interval
contained the measured value 126 times (76%), and the predicted ranking matched
the measured ranking in 26 of the 33 conditions. With five isolates per condition
that figure is noisy; the per-condition Spearman values each model records from
its own held-out third are the ones to quote.

Note that the two gene tables are not interchangeable. They come from two
different Roary runs on two different collections, so a model trained on one sees
only part of its feature set in the other: the growth models find 45% of their
genes in `example_gene_presence_absence.csv`, and report reduced confidence
accordingly. That is the behaviour to expect from any table assembled elsewhere,
and the reason feature coverage is reported with every prediction.

## Assemblies

To try the assembly route you need a reference panel of gene cluster sequences;
`panpred panel` builds one from Roary's `pan_genome_sequences`. See
[the manual](../docs/MANUAL.md#gene-calling-from-an-assembly).
