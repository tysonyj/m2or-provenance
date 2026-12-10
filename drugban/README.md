# Decomposing a published deep DTI model

`drugban_gpu.py` trains DrugBAN (Bai et al., *Nat. Mach. Intell.* **5**,
126–136, 2023) on the BindingDB and BioSNAP random splits it is distributed
with, and writes per-pair test predictions. `decompose_drugban.py` then applies
this repository's own `within_receptor.decompose` and
`public_dti_decomp.screening` to those predictions, unchanged.

`PRESPECIFICATION.md` records three predictions written and hashed
(`FROZEN.txt`) **before the first model was trained**. Outcomes are appended
below its OUTCOMES line; the text above that line is unchanged, so the digest
can be checked by truncating the file there. The digest was computed by us: it
fixes the document's content, not the date it was written.

## Why the model is not imported wholesale

DrugBAN's drug encoder imports DGL, which publishes no wheel for the Python
versions available on either machine used here. The graph layer is therefore
reimplemented in plain PyTorch — literally, including the duplicated self-loops
DrugBAN's dataloader creates and the `gnn_norm='none'` sum aggregation — while
the bilinear attention network, protein CNN, MLP decoder, loss, optimiser and
every hyperparameter are imported from the authors' own repository (commit
`9923f8c`) unchanged.

Whether that reproduces DrugBAN is an empirical question with a threshold fixed
in advance: section 2.1 of the prespecification accepts the build as DrugBAN
only if its mean BindingDB pooled AUROC lands within 0.02 of the published
0.960, and requires it to be reported as *a DrugBAN-style bilinear attention
model, not DrugBAN*, otherwise. No hyperparameter is tuned to meet it.

## Running it

```
git clone --depth 1 https://github.com/peizhenbai/DrugBAN.git
DRUGBAN_DIR=$PWD/DrugBAN python drugban_gpu.py --data bindingdb --seed 42 \
    --epochs 100 --workers 6 --out runs
python decompose_drugban.py --runs runs --out drugban_decomposition.csv
```

Training checkpoints every epoch and resumes from the checkpoint, so an
interrupted run continues rather than restarting. Measured cost: 1.3 min/epoch (one run on the GPU)
for BindingDB on an RTX 5060 Ti, against 73 min/epoch on two CPU cores — the
CPU route was measured, not assumed, and abandoned on that measurement.

## Seeds

All five prespecified seeds (42-46) were run on both benchmarks. Seeds 42-44
ran with at most two jobs sharing the GPU, 45-46 with four; four concurrent
runs were slower per run than one, so the wall-clock figures in
PRESPECIFICATION.md describe the scheduling and not the model. The three-seed
interim is reported alongside the five in the supplement, because one
prespecified outcome (P3 on BioSNAP) has a different verdict under each and the
record shows both.
