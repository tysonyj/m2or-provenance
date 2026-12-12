# Amendment 2 to the non-molecular prespecification

Original: `PRESPECIFICATION_nonmolecular.md`, SHA-256 `b26834db…caa7e`.
Amendment 1: SHA-256 `a5b485fd…698d`. Both are left unchanged.

## What was known when this was written

* Candidate 1 (OC20-Dense, group-seen): run; result recorded in Amendment 1.
* Candidate 2 (NASA C-MAPSS) and candidate 3 (UCI SECOM): run. Their results are
  recorded below, as they came out, before anything in this amendment is run.
* No prediction from any pretrained catalysis model had been computed.

## Results of candidates 2 and 3, as obtained

Per-fold evaluation (Amendment 1), budget 10, cluster bootstrap over groups.

* **C-MAPSS, group-disjoint** ($w = 0.00705$). No inversion. Gradient boosting
  over random forest on pooled AUROC by $+0.0005$, behind on positives per ten by
  $-0.007$ ($-0.031$ to $+0.015$): a near-tie under the rule.
* **C-MAPSS, group-seen** ($w = 0.00141$). A **top-rank inversion that is resolved
  under the rule**: gradient boosting leads pooled AUROC by $+0.0005$ ($+0.0003$
  to $+0.0008$) and recovers $0.011$ fewer positives per ten ($-0.017$ to
  $-0.005$) than random forest. Both intervals exclude zero. The rule has no
  magnitude threshold and none is added here; the magnitudes are reported with
  it, and they are four orders smaller than the decisions they would change.
* **SECOM, group-disjoint** ($w = 0.072$). No inversion.
* **SECOM, group-seen** ($w = 0.014$). No resolved inversion. With about 18
  wafers per production day split over five folds, the screening measure rests on
  about two eligible screens per fold and is reported as essentially unmeasured.
* The prespecification's decision column for C-MAPSS ("which engines to inspect
  now") does not match its own group and candidate columns; the analysis
  followed the latter.

## Change 2: published catalysis models added to candidate 1

**Rule, fixed before any prediction is computed.** Every checkpoint in
fairchem-core 1.10.0's own model registry whose name contains both `S2EF` and
`OC20` and not `OC22`, with no exclusion on performance, size or age. Each scores
every converged OC20-Dense placement by its predicted energy on the **initial,
unrelaxed** placement, lower scoring as more likely to reach the system's
minimum. A checkpoint that fails to load or run on the available hardware is
listed as failed with its error, not dropped silently.

**What this is and is not.** This adds predictors to a candidate whose result is
already known; the resolved inversion of Amendment 1 was found with the three
prespecified learners alone and is not conditional on these. Single-point
energies on initial placements are not AdsorbML's own protocol, which relaxes
each placement first; if relaxations are run later they are a further, separate
analysis and are reported as such. The candidate list is not extended.

**Evaluation.** Identical to candidate 1 under Amendment 1: group-seen folds,
per-fold decomposition and screening at budget 10, the system prior as the
chemistry-free reference, inversions resolved only by cluster bootstrap over
systems.
