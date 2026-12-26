# Amendment 1 to the non-molecular prespecification

Original document: `PRESPECIFICATION_nonmolecular.md`,
SHA-256 `b26834db4f3c8961f358584cb4a6e4d0fc0c5b62e57294c7f3bbf6f3b22caa7e`.
The original is left unchanged. This amendment is written and hashed after the
events it records, and says exactly what was known when.

## What was known when this was written

* Candidate 1 (OC20-Dense, group-seen split) had been run, and its result was
  known: see below.
* Candidates 2 (NASA C-MAPSS) and 3 (UCI SECOM) had **not** been run. Their
  data had been checked for reachability only.

## Change 1: evaluate per fold, then average over folds

**The flaw.** The original says the group prior "scores every candidate of a
group at that group's positive rate in the training part", and it pooled the
five test folds before evaluating. Under the group-seen split a group appears
in every fold, and each fold's training rate for it is computed from a
different subset, so after pooling the prior took up to five values inside one
group. Those values are anticorrelated with the label: a positive record is
absent from its own fold's training part, which lowers the rate it is scored
by. On candidate 1 this gave the prior a within-group AUROC of 0.3618 where
0.500 holds by construction, and an apparent inversion (prior over logistic
regression by +0.107 pooled, behind by 0.94 positives per ten) that was an
artefact of the construction and not a finding. The same mechanism had already
appeared on Matbench Discovery (a within-system AUROC of 0.229).

**The change.** Every measure is computed on each test fold separately, where
the prior takes exactly one value per group, and then averaged over the five
folds. This is the design the paper already uses for M2OR, whose Table 1
reports fold means. The decomposition function asserts on every call that the
prior's within-group AUROC is exactly 0.500, so a recurrence fails loudly.

**Why this is not a free choice.** The change follows from the original's own
requirement that the prior use "nothing about the individual record"; a prior
that varies inside a group with the record's label violates it. It applies
identically to all three candidates and to both split rules. The cluster
bootstrap resamples groups and evaluates each resample per fold.

## The result of candidate 1 under Change 1

Fold means, five folds, 490 screens per fold, $w = 0.00101$:

| predictor | pooled | within | between | positives per 10 |
|---|---|---|---|---|
| random forest | 0.8929 | 0.8221 | 0.8929 | 3.724 |
| gradient boosting | 0.8253 | 0.6978 | 0.8254 | 3.304 |
| system prior | 0.8000 | 0.5000 | 0.8003 | 2.615 |
| logistic regression | 0.6933 | 0.5240 | 0.6935 | 2.719 |

No top-rank inversion. One pairwise inversion, system prior over logistic
regression: pooled $+0.1063$ (95 per cent cluster-bootstrap interval $+0.0938$
to $+0.1201$), positives per ten $-0.102$ ($-0.155$ to $-0.047$), 1000
resamples over 973 systems, the same sign in all five folds on both measures.
Both intervals exclude zero, so under the original's criterion this inversion
is **resolved**.

This result is recorded here before candidates 2 and 3 are run, so that it
cannot be revised in the light of theirs.

## Change 2 (in prospect): published catalysis models

At the time of writing the authors' GPU workstation may become available. If
it does, pretrained OC20 models distributed by the Open Catalyst Project will be
run on the OC20-Dense placements and added as predictors to candidate 1. This
is an addition of predictors after the candidate's result is known, and it will
be reported as such: the inversion above was found with the three prespecified
learners alone, and is not conditional on what the added models show. The
candidate list is **not** extended by this change.
