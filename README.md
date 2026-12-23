# M2OR-Provenance

A three-task benchmark for olfactory receptor activity prediction, with fixed
folds, an enforced leakage audit and per-fold uncertainty.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24297844.svg)](https://doi.org/10.5281/zenodo.24297844)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

| Task | Split | Question |
|---|---|---|
| T1 new molecule | scaffold-disjoint, 5 repeated splits | Will this receptor respond to a chemotype not in training? |
| T2 new source | publication-disjoint | Will this laboratory's screen report a positive? |
| T3 replication | publication-disjoint, test restricted to pairs already called positive by a training source | Will an independent laboratory reproduce a reported positive? |

Olfactory receptor ligand prediction is usually evaluated by splitting a curated
database once and reporting one AUC. That number is being asked to answer three
different questions at once, and they do not give the same answer: no model
ranking survives across the three tasks, the width of the uncertainty on a
number differs more than five-fold between them, and a baseline that uses **no
chemical information at all** is not consistently beaten on two of the three.

Three rules are implemented in the harness rather than left to the user:

- **labels are rebuilt inside each fold** from training sources only, so a
  consensus label never carries information from the held-out source;
- **a four-way leakage audit** (pairs, molecules, scaffolds, sources) runs on
  every fold and is written out as a table;
- **the fold is the reporting unit**, each with a percentile bootstrap
  interval. Folds are never pooled into a single figure.

## What is in this repository

```
run_benchmark.py      the harness: folds -> leakage audit -> evaluate -> report
verify.py             independent re-implementation of the headline label statistics
dose_stats.py         label composition and dose dependence
controls.py           study-design split and Dawid-Skene relabelling controls
within_receptor.py    splits each pooled AUC into within- and between-receptor parts
pair_weight.py        the weight w per fold, from the fold tables alone (no fitting)
composition_stress.py resamples test-set composition with predictions held fixed
screening_utility.py  per-receptor precision@k, enrichment and hits per assay budget
model_selection.py    selection-rule comparison on the released per-fold results
nested_selection.py   the same check with the outer fold excluded from every fit
score_offset.py       per-receptor score offsets: screen fixed, pooled AUROC moved
ablation_receptor_specificity.py  refits the booster without the receptor indicator
pretrained_arm.py     the same analysis on a pretrained language model's embedding
concentration_control.py  does conditioning on the screening concentration help?
public_dti_decomp.py  the same measurement on three published DTI benchmarks
public_dti_seed_sweep.py   refits every stochastic reference model at seeds 0-4
public_dti_families.py     four further model families, fixed settings, untuned
public_dti_inversions.py   which model pairs invert, over all seed combinations
public_dti_rule.py         the sign test on nine predictors, and Figure 7
public_dti_bootstrap.py    cluster bootstrap over test targets, scores held fixed
public_dti_bootstrap_analysis.py  what that bootstrap resolves and what it does not
paper_figures.py      regenerates the supplement's benchmark figures (S5-S9)
nc_figures.py         draws Figures 1-7 and two supplementary figures, from released tables
nonmolecular.py       the same measurement on two public benchmarks from other fields
agreement_trend.py    has cross-source agreement improved over two decades?
M2OR_20230428.csv     the M2OR release analysed (42 MB, redistributed unmodified)
ikey_smiles.csv       InChIKey -> SMILES, resolved from PubChem
results/              all per-fold results and result tables from our run
figures/              the figures as published
third_party/          the licence of the redistributed database
external_validation/  the same harness rebuilt on ChEMBL, with its frozen
                      specification, code and per-fold results
```

## Reference models

Four models run on every fold, all library defaults with no tuning: random
forest, L2 logistic regression and histogram gradient boosting on Morgan
fingerprints (radius 2, 1024 bits) with a receptor indicator, plus a **receptor
prior** that uses no chemistry and predicts each receptor's positive rate in the
training fold.

The prior is a diagnostic, not a recommended model. A result that does not clear
it has not been shown to use chemical structure. Running it costs nothing, and
we would ask anyone reporting on these data to report it.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+. No GPU is used; everything is scikit-learn on CPU. `statsmodels`
is needed only for the odds-ratio models in `dose_stats.py` and `matplotlib`
only for `paper_figures.py` and `nc_figures.py`; `transformers` and
`torch` only for `pretrained_arm.py`.

## Run, in order

Run the stages in this order. Each writes into `bench_out/` and the later
stages read what the earlier ones wrote.

### 1. Folds (about 2 minutes)

```bash
python run_benchmark.py --stage folds
```

Builds `bench_out/records.csv` (one row per pair-source observation) and
`folds_T1.csv`, `folds_T2.csv`, `folds_T3.csv`. Fold membership is written as
record ids **before any model is fitted**, so the splits can be inspected or
replaced without running anything else.

Expected: `records 37462  sha256 54c430b262c20361`, and
T1 25 folds / 187,310 rows, T2 17 folds / 33,053, T3 5 folds / 315.
**If the record count or hash differs, stop** - the input data is not the
release the manuscript analysed.

### 2. Leakage audit (seconds)

```bash
python run_benchmark.py --stage audit
```

Writes `bench_out/leakage.csv`. Expected maxima per task:

| task | pairs | molecules | scaffolds | sources |
|---|---|---|---|---|
| T1 | 0 | 0 | 0 | 28 |
| T2 | 1495 | 195 | 30 | 0 |
| T3 | 111 | 97 | 15 | 0 |

T1 shares no pair, molecule or scaffold; T2 and T3 share no source. The shared
pairs on T2 and T3 are intended - the question there is whether a new
laboratory's calls can be predicted, including for pairs measured elsewhere.

### 3. Evaluate (the long one)

One task at a time is easiest to monitor and restart:

```bash
python run_benchmark.py --stage evaluate --tasks T3   # ~10 min, 5 folds
python run_benchmark.py --stage evaluate --tasks T2   # ~45 min, 17 folds
python run_benchmark.py --stage evaluate --tasks T1   # ~90 min, 25 folds
```

**Note:** each invocation overwrites `bench_out/results.csv` with only the
tasks named in that run. To keep all three, either run them in one call

```bash
python run_benchmark.py --stage evaluate --tasks T3,T2,T1
```

or copy `results.csv` aside after each task and concatenate at the end.

Four reference models run on every fold: random forest, L2 logistic regression
and histogram gradient boosting on Morgan fingerprints (radius 2, 1024 bits)
with a receptor indicator, plus a **receptor prior** that uses no chemistry and
predicts each receptor's positive rate in the training fold. All are library
defaults with no tuning. Labels for T1 are pair consensus rebuilt inside each
fold from training sources only; `labels_<task>.csv` records this per fold.

### 4. Report

```bash
python run_benchmark.py --stage report
```

Prints and writes `bench_out/report.txt`: Table 1, and per task the pairwise
differences between the receptor prior and each learner, the median per-fold
bootstrap interval width pooled over all four reference models, the median
per-fold ratio of PR-AUC to prevalence for each model, and the AUC range.

Both summaries are medians over folds, because the fold is the reporting unit.
Expected: interval width 0.056 / 0.183 / 0.300 on T1 / T2 / T3, and for
gradient boosting a PR lift of 3.38 / 2.16 / 1.16. Earlier versions of this
script printed a ratio of means for gradient boosting alone (3.71 / 1.69 /
1.18); those numbers are not what the manuscript reports and should not be
compared against it.

### 5. Independent check of the label statistics (about 1 minute)

```bash
python verify.py
```

Re-implements the three headline label statistics without reference to the
analysis code, using only the standard library for parsing. Expected:
44,477 records, 35,440 pairs, 1,854 replicated, 2,230 comparisons,
discordance 0.2278, Cohen's kappa 0.2232.

### 6. Label composition and dose dependence (about 3 minutes)

```bash
pip install statsmodels        # only needed for the odds-ratio models
python dose_stats.py
```

Prints every count quoted in the manuscript's "Why provenance has to be kept"
section and in the supplement's label-composition and concentration sections:
the analysis set, how the screening-concentration fields resolve, the
model-free call-change counts, the three nested within-group odds ratios, and
the audited label set. Expected highlights: 42,493 records with a positive
screening concentration; 1,629 pair x source x assay groups tested at more than
one concentration, of which 152 (9.3%) change call and 114 of those in dose
order; odds ratios 3.89, 12.34 and 73.1 per log10 uM; 1,854 replicated pairs
splitting into 1,334 unanimously negative, 54 unanimously positive and 466
contested.

### 7. Within- and between-receptor decomposition (about 45 minutes)

```bash
python within_receptor.py --bench bench_out --out bench_out
```

Re-fits the same four models on the same folds and splits each fold's pooled
AUC exactly into the part carried by positive-negative pairs that share a
receptor and the part carried by pairs from different receptors. Writes
`within_receptor.csv` (one row per fold and model) and
`within_receptor_summary.json`. Asserts the decomposition identity and the
pooled AUC against `roc_auc_score` on every one of the 188 fold-model
combinations, so it fails rather than prints if the splits have drifted.
Expected highlights: the share of pairs sharing a receptor is 0.0033 on T1,
0.181 on T2 and 0.404 on T3; the receptor prior's within-receptor AUC is 0.500
throughout, by construction; gradient boosting's is 0.668, 0.623 and 0.655.

### 8. Figures

```bash
python paper_figures.py --results bench_out/results.csv \
    --leakage bench_out/leakage.csv --bench bench_out \
    --aux <dir with the released result tables> --out figs
```

Writes the supplement's benchmark figures S5-S9 and the table-of-contents
graphic, and prints
every quantity it draws so the figures can be checked against the text without
opening them. The seven main-text figures come from `nc_figures.py` instead:

```bash
python nc_figures.py --res results --out figs
```

It writes `nc1`-`nc3`, `nc5`-`nc8` and the two supplementary panels; the file
names are the ones `main5.tex` includes, and the run prints which manuscript
figure each one is. Figures 1, 2, 4 and 6 place a drawn schematic in their first
panel, read from `scheme_panels/`; every plotted value still comes from the
released tables. `--bench` points at the harness output and supplies `records.csv`
and the fold tables, which Figure 1a needs to draw how each task cuts the data;
it defaults to `bench_out`. `--aux` is only needed for the receptor-certification
figure.

### 9. Controls on the new-source result (about 20 minutes)

```bash
python controls.py --out bench_out
```

Writes `controls_design.csv` and `controls_latent.csv`, the two tables panels c
and e of the controls figure are drawn from. Expected: broad screens mean AUC
0.671 over 11 sources against 0.615 over 6 targeted studies (Mann-Whitney
p = 0.59), and training on Dawid-Skene posteriors instead of the observed calls
moves mean AUC from 0.652 to 0.581 over 17 folds, better on 4 of them
(Wilcoxon p = 0.040).

## Expected results

| Task | RandomForest | Logistic | HistGB | ReceptorPrior |
|---|---|---|---|---|
| T1 new molecule (25 folds) | 0.664 | 0.742 | 0.739 | 0.751 |
| T2 new source (17 folds) | 0.553 | 0.630 | 0.652 | 0.654 |
| T3 replication (5 folds) | 0.517 | 0.489 | 0.591 | 0.423 |

These are the values in `results/results.csv`, which is what a fresh run should
match. The same table was reproduced on a second machine, from this package
alone, agreeing within the tolerance below (logistic regression moved in the
third decimal; the other three models did not move at all). Over
all 188 fold-model values, random forest, gradient boosting and the receptor
prior came out identical to five decimals; only logistic regression moved, by at
most 0.0042 on one fold, which shifts a task mean by at most 0.0016 (its lbfgs
solve is the one step sensitive to BLAS and thread count). No fold differed by
more than 0.01, and the model ordering was unchanged in all three tasks.

So treat a difference above about 0.005 in a task mean, a difference above 0.01
in any fold, or any change in model ordering as something to investigate rather
than accept -- and expect the three non-logistic models to match exactly.

Reading the table: on T1 and T2 the learners show no consistent gain over the
chemistry-free receptor prior; on T3 all three exceed it. The prior is a
diagnostic, not a recommended model - a result that does not clear it has not
been shown to use chemical structure.

## Varying the eligibility thresholds

The fold-eligibility thresholds are conventions, and the three flags that set
them are what the supplement's sensitivity table varies:

```bash
python run_benchmark.py --stage folds    --out bench_loose \
    --min-test 20 --min-pos 3 --min-source-records 20
python run_benchmark.py --stage evaluate --tasks T2 --out bench_loose \
    --min-test 20 --min-pos 3 --min-source-records 20
```

At that looser setting T2 admits 21 sources instead of 17.

## Replacing the splits

`folds_*.csv` are plain `record_id, fold` tables keyed to `records.csv`. To
evaluate a different splitting rule, write your own fold table with the same
columns and rerun stages 2 to 4; the audit and the per-fold reporting apply
unchanged.

## Our run, for comparison

`results/` holds everything our own run produced, so the tables above can be
checked without rerunning anything: `results.csv` (every fold, model and
interval), `report.txt`, the two control tables, and the result tables behind
the supplementary figures. `figures/` holds the figures as published.

Table 1 has been reproduced end to end on a second machine from this repository
alone. Of the 188 fold-model values, random forest, gradient boosting and the
receptor prior matched to five decimal places; only logistic regression moved,
by at most 0.0042 on one fold and 0.0016 in a task mean, and no model ordering
changed.

## Citing

Please cite both the paper and this record. `CITATION.cff` carries the metadata
in machine-readable form, and GitHub renders a "Cite this repository" button
from it.

The database itself is a separate work and should be cited too:

> Lalis, M.; Hladis, M.; Abi Khalil, S.; Briand, L.; Fiorucci, S.; Topin, J.
> M2OR: a database of olfactory receptor-odorant pairs for understanding the
> molecular mechanisms of olfaction. *Nucleic Acids Research* **2024**, 52 (D1),
> D1370-D1379. https://doi.org/10.1093/nar/gkad886

## The same measurement on published benchmarks

`public_dti_decomp.py` applies the decomposition to three drug-target
interaction benchmarks assembled by other groups -- BindingDB, BioSNAP and
Human -- in the splits distributed with
[DrugBAN](https://github.com/peizhenbai/DrugBAN), which its published in-domain
experiments consume. Clone that repository and point the script at its
`datasets` directory:

```
python public_dti_decomp.py --root /path/to/DrugBAN/datasets --out results --no-learner
```

`--no-learner` runs the half that needs no fitting and finishes in seconds: the
weight `w`, computed from the released test labels alone, and the target-only
prior, computed from the training labels alone. That is enough to audit any
benchmark of this shape for the effect the paper describes. Dropping the flag
additionally fits a Morgan-fingerprint gradient booster so the table carries one
chemistry-aware model; it is a measurement of those benchmarks, not a
reimplementation of any published method. Every pooled value is asserted against
`roc_auc_score` before it is printed. Output: `results/public_dti_decomposition.csv`.

## Nine predictors, and which pairs a pooled AUROC orders backwards

Differencing the identity over two models shows that a pooled AUROC and a
within-target one order a pair oppositely exactly when
`dWithin * (w*dWithin + (1-w)*dBetween) < 0`, which at `w < 0.002` is the sign
test `sign(dBetween) != sign(dWithin)`. That much is algebra. What is not is
whether the ordering reaches a *screen*, so the test is fixed as a prediction
about screening inversions and then run on nine predictors:

```
python public_dti_seed_sweep.py --root /path/to/DrugBAN/datasets   # seeds 0-4
python public_dti_families.py   --root /path/to/DrugBAN/datasets   # 4 families
python public_dti_inversions.py --root /path/to/DrugBAN/datasets   # pair matrix
python public_dti_rule.py       --root /path/to/DrugBAN/datasets   # test + Fig 7
```

`public_dti_families.py` adds naive Bayes, a linear SVM, extra trees and a
multilayer perceptron at fixed settings, untuned, so no family is selected on
the outcome. `public_dti_inversions.py` compares every cross-seed combination
of the two models in a pair rather than pairing seeds in order.
`public_dti_rule.py` writes `results/public_dti_nine.csv`,
`results/public_dti_rule.csv` and `figures/figS10.png`, the paper's Figure 7.
A pair counts as inverting when at least one of the three screening measures
reverses its pooled ordering. The `has_new` column of
`results/public_dti_rule.csv` marks pairs involving one of the four families
added after the test was fixed: the test agrees on 20 of the 20 pairs among the
original five predictors and on 48 of the 52 involving a new family, so the
agreement is not an artefact of testing it on the models it was derived from.

The sign test is not implied by a small `w` alone. The exact condition is
`dW*(w*dW + (1-w)*dB) < 0`, which holds when the two terms disagree in sign
*and* `w < |dB|/(|dW|+|dB|)`. Over the 23 opposite-sign pairs here the smallest
such critical weight is 0.0276, fifteen times the larger observed `w`, which is
why the sign test and the exact condition agree on all 72 pairs. The per-pair
values are in `results/public_dti_critical_weight.csv`.

Two sources of variation are kept apart. The sweeps above vary the training
draw on one fixed test set; `public_dti_bootstrap.py` varies the test set
instead, resampling the eligible screens with replacement over 1000 replicates
with every model's fitted scores held fixed, so a target drawn twice counts as
two screens:

```
python public_dti_bootstrap.py --root /path/to/DrugBAN/datasets --replicates 1000
python public_dti_bootstrap_analysis.py
```

Fitted scores are cached beside the output, so re-running the replicate loop
does not refit anything. Three properties of this resampling are worth stating
because they decide what the intervals mean. All test targets are resampled
(1441 on BindingDB, 1822 on BioSNAP), not the 173 and 53 that pass the
screening eligibility rule, so each replicate is a test set of the same
construction as the original and the estimand matches the main text. A target
drawn twice is entered as two screens with distinct identifiers, which is the
usual cluster bootstrap convention and means comparisons between the two copies
count as between-target. And one fit per model is used, so the intervals
quantify target-sampling variability conditional on one fitted instance rather
than uncertainty in the five-seed means the paper reports; both point estimates
are printed side by side in `results/public_dti_bootstrap_exceptions.csv`. `public_dti_bootstrap_analysis.py` reports how often
each inversion reproduces under target resampling and, for the four pairs the
sign test misses, whether the screening difference is resolved away from zero.
Six of the seven inverting cells inside those four pairs are not; the one that
is, gradient boosting against the MLP on EF@5%, is a screening measure that
genuinely does not follow within-target discrimination. Outputs:
`results/public_dti_bootstrap.csv`, `..._pairs.csv`, `..._exceptions.csv`.

## Is the inversion a label-quality artefact?

M2OR is the one panel where the top-rank inversion appears and the one with the
least reliable labels, so noise rather than test-set composition could produce
it. Two tests bound that question from either side; neither refits a model.

`results/M2OR_label_reliability_restriction.csv` restricts the M2OR screens by
the receptor certification grade in `results/M2OR_receptor_reliability.csv`.
Dropping the five receptors the audit rules ineligible leaves the inversion
intact; on the 33 it certifies the booster leads the pooled column instead.
Those 33 are also the best measured (`results/M2OR_certified_vs_rest.csv`), so
label quality and data density cannot be separated across that split.

```
python label_noise_injection.py --draws 200
```

asks it the other way round: take ChEMBL kinase T1, where the orderings agree,
and corrupt its **test** labels at M2OR's measured asymmetry (false negative
0.339, false positive 0.090). The predictions are the released ones, so each
target's ranking and its top-k set never change and only the labels move — a
rank inversion is a property of the evaluation, not of the fit. At the measured
rate the inversion appears in none of 1000 draws; the prior's deficit narrows
from -0.104 to -0.062 because noise destroys within-target signal the learners
have and the prior has none to lose, but the ordering flips only at 2.5 times
that rate, where 55 per cent of labels disagree and every model has fallen
below chance. Output: `results/chembl_label_noise_sweep.csv`.

## A published deep model on the same splits

`drugban/` trains DrugBAN itself on the splits it is distributed with, five
seeds on each of BindingDB and BioSNAP, and decomposes the result. The
published implementation requires DGL; `drugban/drugban_gpu.py` reimplements
the training loop without it, and `drugban/README.md` states what that changes
and what it does not. The reproduction lands at 0.9619 pooled AUROC on
BindingDB against the published 0.960, and 0.9059 on BioSNAP against 0.903.

```
python3 drugban/decompose_drugban.py --runs results/drugban --out results/drugban/drugban_decomposition.csv
```

reproduces `results/drugban/drugban_decomposition.csv` from the released
per-seed predictions alone, without a GPU and without retraining anything. The
three predictions fixed before those runs are in
`drugban/PRESPECIFICATION.md`, with their digest and its rule in
`drugban/FROZEN.txt`.

## Exact versions

`requirements.txt` gives the minimum versions the code needs.
`ENVIRONMENT.txt` records the versions that actually produced the released
numbers, separately for the analysis environment and for the GPU on which
DrugBAN was trained.

## External panels

`external_validation/` rebuilds this harness, unmodified, on a ten-kinase
ChEMBL panel, under a specification frozen before any ChEMBL record was
collected. Two of its four pre-specified outcomes transfer and two do not; the
ranking result does not, and the paper confines that claim to M2OR accordingly.
See `external_validation/README.md` and section 12 of the Supplementary
Information.

`results/gpcr/` holds the third panel: the 60 highest-activity human
non-olfactory Class A GPCR targets in ChEMBL. Its specification
(`PRESPECIFICATION.md`, with its SHA-256 digest in `FROZEN.txt`) was written and
hashed **before any GPCR record was queried**, and states the selection rule,
the collection filters, a stopping rule and three numeric predictions. The
outcomes were appended to that file afterwards; the text stating the predictions
is unchanged and the digest covers it, so a reader can verify that the
predictions were not rewritten once the answers were known. `FROZEN.txt` says
exactly how much of the file the digest covers, because the outcome was
appended below it and the digest of the whole file therefore differs;
`verify_prespecifications.py` at the repository root applies that rule and the
DrugBAN one in a single command. What the digest
cannot establish is *when* the document was written: it fixes content, not time,
and we did not deposit it with a timestamping service before running the panel.
All three predictions held. `select_gpcr.py`, `collect.py` and
`gpcr_benchmark.py` reproduce the panel and the run; section 2.13 of the
Supplementary Information reports it in full.

## Licence

Apache License 2.0 for the code in this repository; see `LICENSE`. Third-party
data keeps its own licence, which is not Apache 2.0 in every case: the ChEMBL
records collected under `external_validation/` and `results/gpcr/` are used
under **CC BY-SA 3.0**, the licence ChEMBL is distributed under, and the
benchmarks beyond molecular screening carry the licences listed at the end of
this file.

`M2OR_20230428.csv` is third-party content, redistributed **unmodified** from
[chemosim-lab/M2OR](https://github.com/chemosim-lab/M2OR) under the same
licence. Every transformation applied to it happens at run time in the scripts
here and is visible in their source. See `NOTICE` for attribution and
`third_party/M2OR-LICENSE-Apache-2.0` for the licence text.

We redistribute the file rather than download it so that the exact bytes the
paper analysed stay available: the checkpoint in step 1 above is only meaningful
against a fixed input.

### Label-noise attenuation check

`results/chembl_noise_theory_check.csv` compares the observed pooled AUROC
under class-conditional test-label corruption with the attenuation the
corruption-immunity property predicts:

    AUC_noisy - 1/2 = c (AUC_clean - 1/2),
    c = pi (1 - pi) (1 - alpha - beta) / (q (1 - q)),
    q = pi (1 - alpha) + (1 - pi) beta

with alpha = 0.339s, beta = 0.090s at multiplier s, and clean prevalence
pi = 0.5160 on the ChEMBL kinase T1 panel. The critical multiplier is
s = 1/(0.339 + 0.090) = 2.331, where alpha + beta = 1 and every model collapses
to chance; above it c is negative and the ordering reverses. Theory and
simulation agree to below 1e-4 on the model-to-model difference at every
multiplier below the critical point. Columns: `mult`, `ab` (alpha+beta), `c`,
`prior_pred`, `prior_obs`, `best_pred`, `best_obs`, `gap_pred`, `gap_obs`.

### Reference verification

`results/refs_verified.csv` is the registry check behind the manuscript's
bibliography: one row per entry, with the DOI, whether it resolves, and
Crossref's own title, first author, year, journal, volume and pages beside the
values the bibliography prints, plus the retraction and correction flags. Of 56
entries, 51 carry a DOI and all 51 resolve at Crossref with a matching first
author and year; none is retracted and none carries a correction or an
expression of concern. The five without a DOI are a JMLR paper, the RDKit
release, a NeurIPS 2019 paper, an arXiv preprint and a PMLR paper, none of
which has one; each was checked against its proceedings or archive page. Four
entries print a fuller page range than Crossref's record, which carries only
the first page for those JSTOR deposits.

### Benchmarks beyond molecular screening

The paper asks its question on three public benchmarks outside molecular
screening, none redistributed here (each script downloads and checks its data):

- **OC20-Dense** (`catalysis.py`, `catalysis_pretrained.py`,
  `catalysis_relaxed.py`; GPU scripts under `gpu/`) — a group is an
  adsorbate--surface system, 65,073 configurations in 973 systems, `w = 0.0010`.
  With systems held out, logistic regression leads an adsorbate prior by 0.091
  pooled but 0.023 within a system (the pooled metric amplifies the gap 3.9-fold).
  With systems seen, a system prior (0.800 pooled, 0.500 within) leads all 24
  published OC20 checkpoints that ran on the pooled metric and recovers fewer
  successes per ten DFT calls than 23, every inversion resolved. On a
  prespecified sample of 80 systems, ML relaxation with GemNet-OC and
  EquiformerV2 raises the within-system AUROC by 0.326 and 0.357 and the pooled
  AUROC by 0.050 and 0.053; the within-minus-pooled difference excludes zero
  for both.
- **Matbench Discovery** (`materials.py`) — a group is a chemical system,
  256,963 structures in 75,480 systems, `w = 0.000026`; over 67 published models
  the pooled and within-system orderings agree (Kendall's tau 0.94), and a
  Materials Project prior ranks last.
- **UCI heart disease** (`nonmolecular.py`) — four collecting sites,
  `w = 0.237`; the orderings agree.
- **NASA C-MAPSS and UCI SECOM** (`nonmol_search.py`) — the two further
  candidates of the written analysis plan; one negligible inversion and none.

The analysis plan and its three amendments are
`PRESPECIFICATION_nonmolecular*.md`; `CHANGELOG.md` records what was run when.
`si_nonmolecular.py` writes the Supplementary Information tables from the
released results. MovieLens 100K was the out-of-chemistry example through v38;
it is no longer in the manuscript, but `nonmolecular.py` still runs it and its
tables stay in `results/` (see `CHANGELOG.md`). MovieLens 100K is distributed by
GroupLens Research (Harper & Konstan 2015, `10.1145/2827872`) and is not
redistributed here. The Heart Disease data set is UCI Machine Learning
Repository entry 45 (`10.24432/C52P4X`), contributed by Janosi, Steinbrunn,
Pfisterer and Detrano, under the Creative Commons Attribution 4.0 International
licence. OC20-Dense is CC BY 4.0 (FAIR Chemistry); the Matbench Discovery data
and predictions come from their figshare records; C-MAPSS is mirrored on Zenodo
(record 23424958); SECOM is UCI `10.24432/C54305`.
