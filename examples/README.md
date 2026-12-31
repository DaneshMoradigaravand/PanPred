# Bundled example

Five isolates from the collection in the paper, ready to run through PanPred
without finding data of your own. The graphical interface loads them from its
**Bundled example** input option; on the command line:

```bash
panpred predict \
    --features examples/example_gene_presence_absence.csv \
    --model-dir models/
```

| File | Contents |
|---|---|
| `example_gene_presence_absence.csv` | 5 isolates x 17,198 accessory gene clusters, 0/1 |
| `example_known_phenotypes.csv` | the laboratory S/R result for those same isolates |

Compare PanPred's output against `example_known_phenotypes.csv` to see how the
predictions line up with what was measured. Note that these isolates were part
of the training collection, so this is a demonstration of the mechanics, not an
estimate of accuracy — for that, read the held-out metrics a model reports when
it is trained.

To try the assembly route instead you need a reference panel; see
[the manual](../docs/MANUAL.md#gene-calling-from-an-assembly).
