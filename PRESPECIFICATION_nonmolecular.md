# Prespecification: the search for a rank inversion outside chemistry

Written and hashed **before** any of the analyses it describes was run. The
hash of this file is recorded in the repository and in the supplement, and the
results of every candidate listed here are reported whether or not they support
the paper's claim.

## Why this document exists

The paper reports a top-rank inversion on M2OR and pairwise inversions on two
published drug--target benchmarks. All of those are molecular. A reader is
entitled to ask whether the inversion is a property of the metric, as we claim,
or of chemistry. Searching public benchmarks until one inverts and reporting
only that one would answer nothing, so the candidate list, the rule for
building each analysis, and the criterion for calling an inversion are fixed
here in advance.

At the time of writing, three non-molecular analyses had already been run and
their outcome is known to us: Matbench Discovery grouped by chemical system, the
same benchmark grouped by arity, and OC20-Dense grouped by adsorbate+surface
system. None of the three produced a rank inversion. Those three are therefore
**not** part of the prespecified search; they are reported as already-collected
results, and this document fixes what is done next. A fourth non-molecular
analysis, the UCI heart-disease data, was published in an earlier draft and also
shows no inversion.

## The decision structure every candidate must have

A candidate benchmark is admissible only if all four hold, judged before its
results are seen:

1. the data are public, reachable, and carry a licence that permits research
   use and redistribution of derived results;
2. records fall into groups that are not an artefact of our own construction;
3. the positive rate differs across groups;
4. a real decision is taken **inside** one group -- the candidates of one group
   are ranked and a budget is spent on the top of that ranking.

A benchmark failing any of these is recorded here as excluded, with the reason,
and is not analysed.

## How each admissible candidate is analysed

Fixed in advance, identical for every candidate:

* **Predictors.** The three learners the paper fits elsewhere, at the same
  settings and untuned: logistic regression on standardised features, a random
  forest of 300 trees, and a histogram gradient booster, all at seed 0. Plus
  the **group prior**, which scores every candidate of a group at that group's
  positive rate in the training part and so uses nothing about the individual
  record. No hyperparameter search at any stage.
* **Features.** Whatever the benchmark releases as per-record covariates. No
  feature built from the group identifier, and no target encoding of any kind:
  a feature computed from training labels, including each record's own, is what
  invalidated an earlier version of this paper's MovieLens analysis.
* **Splits.** Five folds. Two split rules are run for every candidate, because
  which one applies is a property of the task and not of our preference:
  - **group-disjoint**: whole groups are held out. The prior must then fall
    back to a coarser level, and no information about a test group's own rate is
    available.
  - **group-seen**: records are split at random, so a group appears in both
    parts and its training rate is available. This is the split the paper's own
    M2OR T1 uses, which is scaffold-disjoint but receptor-seen, and it is the
    common practice the paper criticises.
* **Measures.** Pooled, within-group and between-group AUROC with the weight
  $w$, from the same decomposition function used throughout, which asserts on
  every call that a group-constant score gives a within-group AUROC of exactly
  0.500 and that the identity closes to floating-point precision. Plus the
  screening measure: positives recovered in the top $k = \min(B, n_g)$ of each
  group with at least ten candidates and both classes, at budgets $B$ of 5, 10
  and 20, averaged over 20 random tie-break draws.
* **Uncertainty.** A cluster bootstrap over groups, 1000 resamples, for every
  difference reported.

## What counts as a rank inversion

Fixed in advance, and stated so that it cannot be relaxed afterwards:

* a **top-rank inversion** occurs when the predictor with the highest pooled
  AUROC is not the one that recovers the most positives at budget 10;
* a **pairwise inversion** occurs when two predictors are ordered one way by
  pooled AUROC and the other way by positives recovered at budget 10;
* an inversion is called **resolved** only if the cluster bootstrap interval on
  both differences excludes zero. An inversion whose pooled gap is within the
  bootstrap interval of zero is reported as a near-tie and not as an inversion;
* the direction is not chosen afterwards. Both inversion types are counted in
  both split rules, and every count is reported.

## The candidate list

Fixed now. No candidate is added after a result is seen, and none is dropped
once admitted.

| # | Benchmark | Group | Candidate | Positive | Decision |
|---|-----------|-------|-----------|----------|----------|
| 1 | OC20-Dense, group-seen split | adsorbate+surface system | adsorbate placement | within 0.1 eV of the system's DFT minimum | which placements to relax next, having relaxed some |
| 2 | NASA C-MAPSS FD001--FD004 | engine unit | flight-cycle snapshot | remaining useful life at most 30 cycles | which engines to inspect now |
| 3 | UCI SECOM | production day | wafer test record | failed inspection | which wafers to re-test on a day's output |

Candidate 1 is the same OC20-Dense data as the already-run analysis, under the
other split rule. It is included because the real AdsorbML workflow is
sequential: a worker who has relaxed some placements of a system chooses the
next ones, so the system's own rate is available, exactly as a receptor's is in
M2OR T1. Reporting it alongside the group-disjoint run is the point.

### Excluded, with reasons fixed here

* **WM-811K wafer maps.** Structurally the best fit of anything considered:
  production lots, lot-level defect rates that differ widely, and a per-lot
  inspection budget. Excluded because its canonical distribution requires
  registration and every copy we can reach is a third-party re-upload carrying
  no licence statement. A paper about the provenance of benchmark labels will
  not rest a claim on a file of unknown provenance.
* **MVTec AD.** Needs a vision model, which the compute available here cannot
  train, and its per-category AUROC averaging is already standard practice in
  that field, so the pooled figure we criticise is not the one its users report.
* **Open Catalyst OC22.** The released metadata we would need is behind a
  request that returned HTTP 403.

## What is reported either way

A table of every candidate above with its $w$, its pooled, within-group and
between-group AUROC per predictor, its screening results, and the inversion
counts under both split rules, including the candidates that show nothing. If
no candidate inverts, the paper says that the inversion was sought outside
chemistry under this prespecification and not found, and the claim stays
bounded to the molecular panels.
