# Changelog

This file records corrections made while preparing M2OR-Provenance and the
manuscript it accompanies. The Supplementary Information describes the methods
and results of the current version; the revision history lives here, so that a
reader checking a reproduction against an earlier preprint, or wondering why a
number differs from one they remember, can see what changed and what it changed.

Two of these corrections altered a conclusion rather than a number. Those two
are also stated as present facts in the Supplementary Information, in the
section where the affected method is specified, because a reader of the methods
needs to know them without coming here: the direction of the concentration
control, and the handling of potency units.

Every figure below is recomputed by `audit_main5.py`, which asserts the
corrected arithmetic alongside the arithmetic it replaced, so that a correction
cannot silently revert.

## Corrections that changed a conclusion

### Concentration control reported in the opposite direction

An earlier version of the manuscript reported the held-out-source concentration
control as improving calibration in 7 of 9 sources, from an expected
calibration error of 0.110 to 0.098, without improving discrimination. No
script producing those figures exists in this package or in our records, and
the figure the sentence cited has no such panel. The control was reimplemented
as `concentration_control.py` and reports what it returns: conditioning on
screening concentration improves neither discrimination nor calibration on
held-out sources, in both a linear and a quadratic form in log concentration.
The conclusion the main text draws is unchanged in substance — conditioning on
concentration is not a fix for held-out-source transfer — but the calibration
half of the earlier claim was wrong and is withdrawn.

### Potency unit handling

An earlier version reported 294 records, 248 pairs, 29 replicated pairs, a
median difference of 0.38 log units and 7.9 per cent exceeding one log unit,
and concluded that potencies "agree reasonably well". That analysis silently
kept only the records whose unit is `uM`, discarding the 663 `Log(M)` records
and five source publications with them — 69 per cent of the available
potencies. The conclusion did not survive the correction and has been
withdrawn. The unit handling is in the released `paper_figures.py`.

## Corrections to reported values

### The enrichment ceiling

Two places derived the upper bound on enrichment as the reciprocal of a
benchmark-wide positive rate: 2.00 for BioSNAP and 1.22 for the GPCR panel.
Both are the wrong object. The reported figure is the mean of per-screen
enrichments, and each screen is bounded by its own prevalence,
`EF_max,r <= 1/p_r`; the eligible screens are also not a random sample of the
records, since a screen must carry at least ten records and both classes.
Recomputing the mean of the per-screen bounds gives **1.17 for BioSNAP, 5.05
for BindingDB and 1.24 for the GPCR panel**, against 2.00 and 1.22 under the
withdrawn derivation (BindingDB was never quoted that way).

### Single-fit versus five-seed comparators

An earlier version reported the two tree ensembles from a single fit while
reporting DrugBAN over five seeds. On enrichment at 5 per cent that mattered:
the booster's single draw on BindingDB was 2.913 against a five-seed mean of
2.491 ± 0.277, so the figure quoted in the abstract and Results sat 1.5
standard deviations above the model's own mean. Two statements were wrong
because of it and are withdrawn.

- The compression on BindingDB from the prior to the booster is **2.5-fold in
  enrichment and 0.305 in the within-target term**, not 2.9-fold and 0.312.
- BioSNAP enrichment was reported as the one column DrugBAN does not lead,
  1.137 ± 0.025 against the booster's 1.144. That 1.144 was a single fit set
  beside a five-seed mean; the booster's five-seed mean is 1.095 ± 0.030, so
  **DrugBAN leads that column as well** and the exception is withdrawn.

Every stochastic model in the released results is now five seeds, reported as
mean ± s.d.

### Fold count on the primary task

An earlier version reported 21 folds for one table and attributed the missing
four to the eligibility criterion. All 25 qualify; the four were simply not
computed in that run. The released figures come from a complete run of the
harness.

### Design matrix description

An earlier version described the primary design matrix as 2048 fingerprint bits
and a one-hot over the 200 most frequent receptors with an "other" level,
37,462 by 2249. Those three numbers described a configuration the released code
does not implement and under which no reported number was produced:
`run_benchmark.py` sets `FP_BITS = 1024` and one-hots every receptor identifier
it finds.

### Discordance interval

An earlier version reported a clustered interval of 18.9–26.9 per cent for the
cross-source discordance rate, and 0.075–0.312 for kappa, from 400 replicates.
That computation was not part of the released package and could not be audited.
The figures now reported — **18.3–27.0 per cent and 0.051–0.328** — come from
the clustered bootstrap in `verify.py`, which resamples the 288 receptors
carrying at least one cross-source comparison and is deterministic given its
seed.

### Temporal trend in agreement

An early version extracted publication years from the free-text reference field
by regular expression. That resolved only 18 of the contributing sources, and
on the resulting biased subsample produced an odds ratio of 0.06 per decade —
an implausibly large improvement in reproducibility over time. Resolving all 30
sources through the Crossref API removed the effect entirely: the odds ratio
per decade is **1.23 (95 per cent CI 0.76–1.98, p = 0.40)** under the primary
dating, and no dating of a comparison reaches significance. The resolved years
are released as `M2OR_source_years.csv` and `agreement_trend.py` refits the
model.

### Molecule and structure counts

An earlier version quoted the structure count, 127,867, as the molecule count
for the GPCR panel. The two differ by two structures, which changes nothing in
the analysis, but they are distinct quantities.

### Stitched percentages

Three percentages describing the concentration subset have different
denominators and were presented in an earlier version as though they were a
sequence of survival rates through one filter.

### Statistical statements

- An earlier version compared the receptor prior against the per-fold maximum
  over the three learners. Taking a maximum inflates the comparator, so that
  comparison is biased against the prior and was removed; all comparisons are
  between pre-specified model pairs on identical folds.
- An earlier version declared only one of the two analysis units for paired
  comparisons. Which test is used follows the unit, and both are now stated.
- An earlier version stated that the choice between a t test and an exact
  Wilcoxon test changes the verdict on exactly one comparison. That was true
  when written and false once the nested-selection comparisons were added, and
  is withdrawn: the exact Wilcoxon floor of 2/2^5 = 0.0625 on five units means
  **every** repeat-level comparison that clears a conventional threshold does
  so under the t test.
- An earlier version described the molecule-collapse score as a maximum and the
  label as a consensus. The code has always taken the mean and the majority.
- The Jaccard-type positive agreement (0.221) and the directed positive recall
  (0.362) were conflated in an earlier version. They are distinct quantities
  and are now reported separately.
- The Methods of an earlier version described a filtering step on the
  distributed DrugBAN splits. The code carries it as a safeguard; it never
  fired on those files, and nothing was dropped.
- An earlier version justified stopping at three seeds on the grounds that the
  between-seed spread was smaller than the third decimal place. It is not:
  0.0021 on BindingDB's pooled AUROC and 0.0030 on BioSNAP's. All five
  prespecified seeds were completed.

## Arguments withdrawn

### Attainable-ceiling bound

An earlier version derived, from the measured discordance and the latent-class
error rates, the AUC that a model ranking pairs perfectly with respect to the
true labels would obtain when scored against noisy labels, and proposed it as
an upper bound on reported performance. That derivation is wrong as a bound:
the quantity being predicted is the observed label, whose Bayes-optimal
predictor is not the true-label ranker, so a model that learns the labelling
process can legitimately exceed it — and several held-out-source folds do. The
argument has been removed. The class-conditional asymmetry estimated by the
same latent-class model (false-negative rate 0.339 against false-positive rate
0.090), which parameterises the noise injection, does not depend on it and is
retained.

### Cross-target generalisation of the transfer failure

An earlier version framed the held-out-source transfer failure as a general
property of curated activity databases, on the strength of comparable
cross-source kappa values in PubChem BioAssay. Running the evaluation itself on
seven PubChem targets did not support that: source-held-out AUC is within 0.13
of the random-split value and exceeds it for AR, NR1I2 and, marginally, others,
while scaffold splitting is consistently the harder scheme there — the opposite
of the M2OR pattern. PubChem's source field identifies the depositor rather
than the performing laboratory, so several of its "sources" are platforms
within one programme. The general claim was withdrawn and the transfer result
is confined to M2OR. ChEMBL, which carries a document identifier on every
record, was afterwards used to rebuild all three tasks under a frozen
specification.

### Why the ChEMBL and M2OR results diverge

An earlier version attributed the difference to the weight `w` alone — a factor
of 28 on T1. That attribution was too narrow. Refitting the three learners on
the ChEMBL T1 folds shows that they also lead the *between*-target term there
(0.906, 0.896 and 0.862 against the prior's 0.826), which they do not on M2OR,
where the prior leads it at 0.752 against 0.743, 0.739 and 0.664. Both the
weight and the between-target term differ. The weight remains the part that is
predictable before any model is fitted; the between-target comparison is not.

### Harder splits as "the remedy"

An earlier version ran two consequences of target-disjoint splitting together
and called the harder splits the remedy. They are separate: a target-disjoint
split removes one particular way of scoring well without chemistry, but it does
not make a pooled AUROC a measure of within-target utility; and a
target-disjoint split is not always the right evaluation, since a reader
screening against a target with known ligands has the target seen and the
chemistry unseen.

### A target-encoded feature in the MovieLens analysis, and the result withdrawn

The first version of `nonmolecular.py` compared item popularity with a gradient
booster whose features included per-user and per-item label means computed with
`train.groupby(...).y.mean()` over the training rows. Each training row's own
label therefore contributed to its own feature value. That self-inclusion
inflated the booster's fitted performance: recomputed with leave-one-out
encoding its pooled AUROC falls from 0.766 to 0.685, its within-user term from
0.732 to 0.659 and its top five from 3.849 to 3.557.

The result that version reported — that the pooled metric separates two models
whose users receive the same lists — was therefore an artefact of the encoding
and has been withdrawn. It is not repaired, restated more weakly, or kept with
a caveat.

The comparison now uses a rank-20 truncated-SVD matrix factorisation, which
involves no target encoding at all: it decomposes the training labels, with
cells carrying no training rating filled by that user's training rate, so no
test label and no row's own label can enter its own score. The three models
now give pooled 0.680 / 0.710 / 0.734 and within-user 0.500 / 0.732 / 0.683,
and the finding is a genuine opposite ordering rather than a separation —
the factorisation leads on the pooled metric by +0.024 and trails on the
within-user term by −0.049. A rank sweep from 5 to 100 is reported with it,
because the rank is a free parameter and the gap between the two terms widens
with it.

## Scope changes

### MovieLens removed from the manuscript; engineering and materials benchmarks added (v39)

MovieLens 100K was the manuscript's out-of-chemistry example through v38. It is
removed from the v39 manuscript, Supplementary Information and cover letter,
because a recommender sits far from the screening decision the paper is about,
and because public benchmarks with that decision structure exist in materials
and catalysis, where a candidate set is screened inside one chemical or
adsorbate--surface system. The decision was taken on that ground, before the
replacement analyses were run. The MovieLens analysis is not withdrawn: its
code (`nonmolecular.py`), results and this file's record of the corrected
target-encoding error stay in the repository and its history, and nothing
recorded above is deleted.

What replaces it, and in what order it was done:

1. Matbench Discovery (grouped by chemical system and by arity) and OC20-Dense
   with systems held out of training were run first, without a written plan.
   Neither produced a rank inversion.
2. A written plan for a search for inversions outside molecular screening
   (`PRESPECIFICATION_nonmolecular.md`) fixed three candidates, the rule for
   each analysis and the criterion for calling an inversion. It was written and
   hashed before its analyses, but its first public commit (9449484) came with
   Amendment 1, after candidate 1 had been run. It is an analysis plan with a
   public timestamp, not a registered protocol.
3. Amendment 1 changed candidate 1 from pooled-fold to per-fold evaluation, for
   the reason it records. Amendment 2 recorded candidates 2 and 3 and fixed the
   rule for published OC20 checkpoints (every OC20 S2EF checkpoint in the
   fairchem-core 1.10 registry). Amendment 3 (committed as 8addc25 before any
   relaxed energy was looked at) added the ML-relaxation check.
4. Of 37 checkpoints, 24 were scored. Eight could not be loaded because their
   model code is no longer in fairchem-core 1.10 (CGCNN x4, DimeNet x2,
   SpinConv x2); five ran out of the 16 GB GPU at batch size one (SCN-t4-b2-2M,
   SCN-All+MD, eSCN-L6-M3-Lay20-All+MD, EquiformerV2-83M-2M,
   EquiformerV2-153M-All+MD).

### Materials Project prior for Matbench Discovery

`materials.py` first scored the chemical-system prior by the stable rate on the
other folds of WBM itself. Pooled across folds, that prior took several values
inside one system and was anticorrelated with the label there (within-system
AUROC 0.229 where 0.500 holds by construction), the same mechanism Amendment 1
records for OC20. The prior is now the share of Materials Project entries on
the convex hull in the structure's chemical system, with an elemental fallback,
and uses no WBM label. The earlier version produced no reported number.

### Anomaly flags for ML relaxations

The first run of `gpu/anomaly_oc20dense.py` built ASE neighbour lists with
`skin=0.0`. Covalent cutoffs then leave stretched but intact bonds (a C--H bond
at 1.09 A against a 1.07 A cutoff) unconnected, and 2,295 of 5,527 relaxations
were flagged as dissociated. With ASE's default skin of 0.3 A, 37 are. The first
run was discarded before any result from it was reported as a finding; its
numbers appear only in the session record. The anomaly analysis is secondary,
and the primary relaxation result does not use it.

### OC20 group-disjoint ratio and its name

An interim summary called the OC20 group-disjoint result a compression of 4.6.
4.6 was the mean of bootstrap ratios, not the ratio of the two point estimates,
which is 3.9; and since the pooled gap there is larger than the within-system
gap, the pooled metric amplifies it rather than compressing it. The manuscript
reports the point ratio and calls it amplification.

## v42 (2026-12-16)

Wording and audit corrections before submission; no new data, no retrained
model, no further GPU computation.

- The SchNet-S2EF-OC20-200k checkpoint is described as *nearly* group-constant
  rather than group-constant: its energy takes one value for 969 of the 973
  systems, not for all of them, and its failure to invert is reported as
  consistent with carrying almost no within-system information rather than as
  caused by it. The paragraph moved from the audit subsection to the
  published-checkpoint subsection, where its table is.
- The 0.1 eV success label is stated to come from the DFT reference relaxations
  released with OC20-Dense, which are input here and are not recomputed, so the
  energy-perturbation check cannot move it; those twenty draws are described as
  an empirical sensitivity check.
- The paired bootstrap is justified by its construction (both members evaluated
  on the same resampling indices) rather than by the claim that a paired
  interval is narrower in general; the narrower intervals are reported as a
  property of these comparisons.
- Table S19 (Success@k) now states that it ranks all of a system's
  configurations together rather than one fold at a time, and that the three
  classical-learner rows are rankings of out-of-fold scores from five different
  fits, reported for context rather than as a like-for-like comparison with the
  relaxed checkpoints.
- A rerun of `nonmol_search.py` reproduces every released value except the two
  C-MAPSS logistic-regression rows, which move by up to 6.3e-05 in AUROC and
  2.8e-04 in successes per ten. That fit is ill-conditioned on these correlated
  sensor channels: it takes 895 L-BFGS iterations, and permuting the rows of
  the same data moves its coefficients by 1.6, so the solver's summation order
  is enough to move its last digits. The drift is below the precision printed
  in Table S18, changes no printed figure and no verdict, and no reported
  C-MAPSS inversion involves that predictor. Recorded in
  `results/audit_rerun_drift.csv`; the determinism check in
  `audit_randomness.py` now recognises this one case by name and fails on any
  other drift. The earlier claim that all three reruns reproduce their tables
  value for value is corrected accordingly.
- `w` is now reported separately for all 973 OC20-Dense systems (0.0010) and
  for the 80-system relaxation subset (0.0124).
- The SI states that Precision@5 also reorders under the two aggregations (the
  random forest and logistic regression swap below an unchanged leader), not
  only the two enrichment columns.
- The T3 receptor-prior fold-averaging residual (0.0441) is distinguished from
  the +0.044 pooled lead on the certified subset, which shares its digits.

## v43 (2026-12-16)

Plain-language pass over the manuscript, at the author's request. No number,
claim, citation or figure changed; the audits and the cross-check pass
unchanged.

- The abstract and the introduction were rewritten in plainer English:
  nominalisations unpacked into verbs ("predictive discrimination can diverge
  from screening utility" becomes "ranking well overall is not screening
  well"), "within- and between-group discrimination" spelled out as what each
  comparison actually is, "executable public checkpoints" as "public
  checkpoints we could run", "strong rank concordance despite negligible
  within-group weight" as "rank almost alike despite almost no within-group
  weight".
- The same pass was applied through the Results and the Discussion.
- Plain wording costs words, so to stay inside the 5,000-word main text two
  passages whose full derivations are already in the SI were reduced to
  pointers: the exact-Wilcoxon floor and the primary/secondary reporting
  convention for the nested check (now in SI Section on repeat-level
  reporting, with the two $t$ values added there), and the algebra of
  $w \approx 1/K$ (now in the SI subsection on when that approximation holds,
  with the two concentration directions added there). The label-noise theory
  sentence in the Discussion was likewise shortened to its claim, the theory
  itself being in the SI already.
- Main text 4,995 words, abstract 150.

## v44 (2026-12-16)

Reviewer pass on v43: scientific-accuracy corrections and selective reversal of
colloquial wording. Scope frozen; no new data, no model run, no figure change.

Scientific accuracy

- Introduction: "two groups of similar size leave most of the weight inside"
  was wrong. Two groups that split the actives and the inactives evenly give
  $w = 1/2$ exactly, not most of the weight. The sentence now reads that many
  sparse groups drive $w$ towards zero whereas few groups retain substantially
  more weight within, one half exactly in that case.
- Introduction: "$w$ follows from how many records each target is expected to
  have" was inaccurate, since equal group sizes still give different $w$ when
  the actives and inactives are spread differently. It now reads that $w$ is
  determined by how actives and inactives are distributed across groups and can
  be anticipated from a benchmark's expected label composition.
- Introduction: "a fault in the split, which splitting differently fixes" was
  too strong; it now reads that each can be mitigated by split design, and that
  this paper is about a property of the metric that persists under a
  leakage-controlled split.
- OC20-Dense success criterion: "within 0.1 eV of the system minimum" implied a
  known global minimum. Main text, Methods and the SI table caption now say
  "within 0.1 eV of the lowest reference DFT-relaxed energy available for that
  system", with a clause stating that this is the best the released data record
  and not a proven global minimum.
- Methods now separates reference DFT convergence (which selected the 65,073
  configurations and the 5,527 relaxed here) from ML-relaxation convergence
  (the 349 and 317 that had not converged at 300 steps and kept their last
  energy without being dropped).
- Main Table 1's T3 fold-averaging residual was printed as 0.043; the maximum
  over the four T3 rows is 0.044086, on the receptor-prior row. The main text
  now reads 0.044 and names that row, and the SI states that its 0.0441 is the
  figure Table 1 reports as 0.044.
- SECOM is now named explicitly as giving no resolved inversion, beside
  C-MAPSS's one negligible resolved inversion.
- The SI audit paragraph's "Every interval in this paper is an individual one"
  is now "The primary intervals in this paper are individual ones", matching
  the main text.
- The OC20 composition weight is stated as $w = 0.0010$ in both the
  group-disjoint and the group-shared setting, with 0.0124 for the 80-system
  relaxation subset.

Wording

- Colloquial phrasings introduced in v43 were replaced where they read as a
  science column rather than a paper: blows up to amplifies; knows no chemistry
  to has no molecular inputs; throw away to omit; within-target job to
  within-target task; the screening side is firm to the screening differences
  are statistically resolved; we redid it to we repeated the analysis; once the
  split is honest to under a leakage-controlled evaluation; which target is
  easier to hit to differences in target-specific activity prevalence; the
  pooled average leans on to the comparison the pooled metric represents; the
  closest thing here to a target panel to an analogue of a multi-target
  screening panel; None of this is chemical to These effects are not specific to
  molecular prediction.
- Abstract: the opening claim is no longer absolute ("global discrimination can
  diverge from screening utility" in place of "ranking well overall is not
  screening well"), the decomposition is stated in the general within-/
  between-group terms rather than target-specific ones, "compress, amplify or
  reverse" is restored, and Matbench is introduced with "By contrast" rather
  than as a reverse phenomenon. 135 words.
- The Discussion's opening paragraph now states the recommendation, the range of
  behaviours (concordant, compressed, amplified, reversed) and the catalysis
  case, rather than listing them as a single sentence of examples.
- The plainer sentence structure of v43 is kept everywhere else; the manuscript
  was not mechanically rewritten back into the v41 register.

Main text 4,999 words, abstract 135.

## v45 (2026-12-16)

Figure 1 gains a schematic; no number, result or analysis changed.

- Panels a and b are new and are a schematic: a grouped test set with the two
  kinds of positive--negative pair a pooled AUROC counts, then the identity and
  the pair-count weight that divides it. They are drawn as vector art
  (`scheme.svg`, generated by `make_scheme.py`, rendered to `scheme.png`) and
  placed in the figure as an image, so Figure 1 stays one file.
- Every number the schematic prints is computed in `make_scheme.py` from the
  three groups a reader can count: (2,3), (1,4), (3,2) give
  sum_g P_g N_g = 16, P*N = 54 and w = 0.30. The panel says so, and says that
  the measured weights are in c and d.
- The former panels a, b and c are unchanged and are now c, d and e. The two
  references to them in the main text were renumbered.
- Two stale cross-references were corrected: the main text pointed to Figure 1b
  for the fold-by-fold check of the identity, which moved to the Supplementary
  Information in v43. Both now point to Supplementary Figure S1.
- Figure 1 is saved at exactly the text width (7.09 in) rather than with a
  tight crop, because the schematic is drawn to that width and a crop would
  make LaTeX rescale the data panels' type.

## v46 (2026-12-19)

Eight figures become seven, at the author's direction. No new analysis: every
panel is a replot of a released table.

- Figure 1 loses its fifth panel. It plotted pooled AUROC against actives per
  ten assays on M2OR T1 --- the same two axes as the screening figure's first
  panel --- so the paper showed one scatter twice. Figure 1 now has four
  panels, and nothing in the text referred to the deleted one.
- Figure 6's weight panel goes the same way. It bar-charted w for six of the
  nine panels, with the six values written into the figure code by hand, while
  Figure 1d plots all nine computed from the tables. The public-benchmark
  figure keeps its three measure panels and gains the compression panel below.
- The screening figure and the model-selection figure merge. They were two
  halves of one argument --- the pooled metric picks a different model, and
  that choice costs actives --- so they are now one figure of five panels
  ending on the nested-validation result, which is the paper's only
  prospective number.
- The new compression panel draws the BindingDB gap between the target-only
  prior and DrugBAN in the pooled column and in the within-target one. That
  6.6-fold difference was previously only a sentence.
- The closing figure now opens with the ChEMBL kinase panel, moved out of the
  screening figure, so the paper ends on the conditions under which the two
  orderings agree rather than on a second inversion.
- Figure 2 keeps its three task panels; the prior's between-target term across
  tasks, the receptor-indicator ablation and the two aggregations move to a new
  Supplementary figure, with the four references to them re-pointed.
- The main text said the BindingDB pooled gap was 0.062. It is 0.0614894, which
  prints as 0.061; the ratio to the within-target gap is unchanged at 6.6. The
  audit now recomputes all three from public_dti_summary.csv.
- Every figure is written twice from one draw: the 400 dpi PNG the manuscript
  includes and a vector PDF beside it.
- Seven figures, 27 panels, 2 tables. Main text 4,999 words.

