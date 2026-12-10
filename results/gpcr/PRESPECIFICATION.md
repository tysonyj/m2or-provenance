# Prespecification — third target family (non-olfactory Class A GPCRs)

Written before any GPCR activity record was collected, counted or inspected. At
the time of writing, the only ChEMBL data touched in this project is the kinase
panel of the second arm, and no query of any kind has been issued for GPCR
targets.

The purpose of this arm is a quantitative test of one claim, not a third
demonstration of the same point. The claim is that the weight a pooled AUROC
places on within-target discrimination, $w$, is fixed by the composition of the
test sets and is therefore predictable from the panel before any model is
trained. Everything below is fixed so that the prediction can fail.

## 1. Why this family

Olfactory receptors are Class A G protein-coupled receptors. A non-olfactory
Class A GPCR panel is therefore the nearest biological neighbour to M2OR while
being drawn from a different literature with a different density of measurement.
It is also expected to sit between the two existing benchmarks in target count,
which is what makes the prediction in §4 sharp rather than directional.

## 2. Target selection rule

Mechanical, with no step that depends on any benchmark result.

1. Collect the ChEMBL protein classification subtree rooted at the class whose
   `pref_name` is `Family A G protein-coupled receptor`, by the same traversal
   `select_kinases.py` uses for the kinase root.
2. Candidate targets: `target_type = SINGLE PROTEIN`, `organism = Homo sapiens`,
   whose component carries a classification in that subtree.
3. Exclude any target whose `pref_name` matches `olfactory` or `Olfactory`
   case-insensitively, so this arm cannot overlap M2OR's biology.
4. Rank the remaining targets by the number of activity records passing the
   collection filters of §3 and take the top **N = 60**.

N is chosen for the prediction in §4 and for compute, not from any inspection of
the data. It is fixed here and will not be changed.

## 3. Collection filters

Identical to the kinase arm, so the three benchmarks differ in their panels and
not in their processing:

- `standard_type` in {IC50, Ki, Kd, EC50}; `standard_units = nM`;
  `standard_relation = '='`; `standard_value > 0`.
- pChEMBL = 9.0 − log10(nM); active if pChEMBL ≥ 6.0 (1 µM), as in the kinase arm.
- One record per (target, molecule, document). `document_chembl_id` is the
  provenance unit, as there.
- Molecules keep their canonical SMILES; records whose SMILES RDKit cannot parse
  are dropped and the count reported.
- Training cap 150,000 records, applied by uniform random subsample with seed 0
  if exceeded, as in the kinase arm.

## 4. The pre-registered prediction

For a panel of $K$ targets of comparable size and prevalence, the share of
positive–negative pairs that share a target is approximately $1/K$. The two
benchmarks already run are consistent with this: 672 receptor identifiers give
$w = 0.0033$ on the new-molecule task and ten kinases give $w = 0.094$, against
$1/672 = 0.0015$ and $1/10 = 0.10$.

**Prediction P1.** With $N = 60$ targets, the new-molecule task will have
$w \in [0.008, 0.035]$ — $1/60 = 0.017$ within a factor of about two.

P1 fails if $w$ falls outside that interval. A failure is reported as a failure
and tells us the approximation is governed by the size and prevalence
distribution of the panel more than by its count, which is a result about the
diagnostic and not a reason to drop it.

**Prediction P2.** The target-only prior will not lead the pooled AUROC on the
new-molecule task, because $w$ at 0.017 is five times M2OR's and because a
60-target panel of well-studied receptors should let the learners win the
between-target term as the kinases did. If the prior does lead it, that is
evidence against our account of when the prior looks competitive.

**Prediction P3.** The ordering of models by pooled AUROC and by per-receptor
screening utility will agree on this panel, as they did on the kinases, rather
than inverting as they do on M2OR.

## 5. Outcomes recorded regardless of direction

O1 $w$ for each of the three tasks, computed from the fold tables with no model.
O2 the decomposition of all four reference models on the new-molecule task.
O3 the median per-fold 95% interval width per task.
O4 cross-document label disagreement and Cohen's κ.
O5 per-target screening: precision@5, EF at 1/5/10%, actives per ten assays,
   and whether the pooled and screening orderings agree.

## 6. Stopping rule

This arm runs once. If P1 fails, the arm is reported and no further panel is
selected to look for one where it holds. No target is added, removed or
reweighted after the first collection. If collection yields fewer than 20
eligible targets or fewer than 10,000 records, the arm is reported as
underpowered and the panel is not re-cut.

Compute cap: the decomposition and screening of the new-molecule task for all
four models, and $w$ for all three tasks. The remaining tasks' learner
decomposition is optional and its absence is not a failure.

## 7. Integrity

No result of this arm may be used to revise the M2OR or kinase analyses, whose
numbers are already released. If this arm contradicts the M2OR findings, both
stand in the manuscript with the contradiction stated.

---

## Recorded outcome (appended after the arm ran; the text above is unchanged)

Panel selected by the rule of §2 on 2026-12-09: 369 candidate human
non-olfactory Class A GPCR single-protein targets, 264 with activities under the
§3 filters, top 60 taken. Collection returned 382,820 raw records; 275,665
entered the benchmark after the §3 cascade and the eligibility rule, covering 60
targets, 127,867 molecules, 192,823 target-molecule pairs and 6,616 documents,
at a positive rate of 0.82. The training cap of §3 binds on this panel and was
applied to the training set with seed 0.

**P1: confirmed.** The new-molecule task gives $w = 0.0244$, inside the
pre-registered interval $[0.008, 0.035]$, with a per-fold range of
0.0228 to 0.0260. With the two benchmarks already run this makes three panels
spanning two orders of magnitude in target count: 672 receptor identifiers give
0.0033 against $1/K = 0.0015$, 60 GPCRs give 0.0244 against 0.0167, and ten
kinases give 0.0941 against 0.100. The approximation holds; the two
many-target panels sit above $1/K$ and the ten-target panel slightly below it,
which is what unequal target sizes predict and which we did not pre-register.

P2, P3 and outcomes O2 to O5 are recorded in the supplement as the arm
completes.

**P2: confirmed.** The target-only prior does not lead the pooled AUROC on the
new-molecule task; it is last of the four at 0.618, against 0.830 for random
forest, 0.798 for boosting and 0.721 for logistic regression. On M2OR's
corresponding task the prior led at 0.751. The learners win both terms of the
decomposition here: random forest reaches 0.815 within targets and 0.831 between
them, against the prior's 0.500 by construction and 0.621.

**P3: confirmed.** The ordering by pooled AUROC and the ordering by per-target
screening utility are identical on this panel — random forest, boosting,
logistic regression, prior — on precision@5, on enrichment at 5 and 10 per cent
and on actives recovered per ten assays. Every learner beats the prior on the
budget measure in all 25 folds (random forest +1.69 actives per ten assays,
$p < 10^{-4}$), and the prior's enrichment is 1.00, which is chance and is what
its construction forces.

O3: the median per-fold 95% interval width on the new-molecule task is 0.0099
over all four models, narrower than either earlier benchmark, as 55,000 test
records per fold should give. O2 and O5 are the tables above. O4 was not
computed for this panel; the compute cap of §6 covers the new-molecule task, and
its absence is recorded rather than written out of the plan.

**Not pre-registered, and reported because it bounds P3.** The panel's positive
rate is 0.82. Precision@5 therefore starts at 0.82 by chance and enrichment has
little room above it, which compresses every enrichment figure into 1.00 to 1.22.
The differences between models are real and hold in all 25 folds, but this panel
is a weak test of enrichment magnitude and a fair test only of ordering. We did
not foresee this when fixing P3 and do not re-interpret the prediction to suit
it: P3 as written concerned the ordering, and the ordering is what we report.

A leakage audit was run for the scored task and is released. On every T1 fold no
pair, molecule or scaffold is shared between training and test; sources are
shared by construction, as the task intends.
