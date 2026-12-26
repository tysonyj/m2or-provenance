# Amendment 3 — does the OC20-Dense result hold after ML relaxation?

Recorded 2026-12-12, before any relaxed energy was looked at. The only relaxation
run before this text was a four-placement, three-step CPU smoke test of the code
(GemNet-OC-S2EF-OC20-All+MD; its four energies fell, as a relaxation's should, and
were compared with nothing else). It is not part of the analysis.

## Why

Amendment 2 scored the published OC20 checkpoints by single-point energies on the
initial, unrelaxed OC20-Dense placements. AdsorbML, the protocol OC20-Dense was
built for, ranks placements by ML energies after an ML relaxation. Single-point
scores leave the published models' within-system AUROC at 0.50–0.58, and every
prior-versus-checkpoint inversion recorded under Amendment 2 may depend on that.
This amendment asks whether the inversion survives relaxation, and reports the
answer whichever way it goes.

## Sample (fixed by rule)

- The 973 OC20-Dense systems, sorted by system_id, permuted by
  `numpy.random.default_rng(20261212).permutation`; the first N are used, with
  every converged placement of each (`relax_oc20dense.py`).
- N = 150. Timing rule: a timing run relaxes the first 64 placements of this order
  with each checkpoint, and only its seconds per placement are read. If 150 systems
  would take a checkpoint more than 30 hours, N becomes the largest multiple of 10
  whose projected time fits, using the same prefix of the same permutation for both
  checkpoints (the smaller N of the two). The timing run's placements are kept and
  count toward the run.

## Checkpoints

Two, chosen for compute, not by result:
- GemNet-OC-S2EF-OC20-All+MD (the GemNet-OC family that AdsorbML evaluated; its
  single-point results under Amendment 2 were seen before this choice);
- EquiformerV2-31M-S2EF-OC20-All+MD (the smallest All+MD EquiformerV2 in the
  fairchem-core 1.10 registry; no result of it has been seen).

## Relaxation

fairchem-core 1.10 batched LBFGS (`ml_relax`), at most 300 steps or until the
largest force on a free atom is ≤ 0.02 eV/Å (the AdsorbML settings), optimiser
settings maxstep 0.04 Å, memory 50, damping 1.0, alpha 70 (fairchem's OC20
relaxation defaults); fixed atoms stay fixed. One change to the library: the
abstract-method set of `OptimizableBatch` is cleared, because the installed ASE
declares methods that fairchem's own LBFGS never calls. A placement not converged
at 300 steps keeps its last energy; the count is reported.

## Analysis

- Score: minus the relaxed ML energy. Label: unchanged (within 0.1 eV of the
  system's DFT minimum).
- Folds, per-fold evaluation, system prior, screening (B = 10, eligible screens),
  20 tie-break draws, and the cluster bootstrap over systems (1000) exactly as in
  `catalysis_pretrained.py`, restricted to the sampled systems.
- On the same sampled placements, the same two checkpoints' single-point scores
  (Amendment 2) and the three learners, for a paired comparison.

Reported, whatever they show:
1. Each checkpoint's pooled AUROC, within AUROC and positives per ten, relaxed and
   single-point, with the relaxed-minus-single-point differences and their 95%
   cluster-bootstrap intervals.
2. For System prior versus each relaxed checkpoint, one of: **inversion resolved**
   (the prior leads on pooled AUROC and trails on positives per ten, both intervals
   excluding zero — the rule of the prespecification), **no inversion** (one
   predictor leads on both), or **unresolved** (opposite signs, an interval
   including zero).

Secondary, reported beside the primary result: AdsorbML's anomaly checks
(dissociation, desorption, surface change, as described in the AdsorbML paper),
implemented from the saved final positions; flagged placements get the lowest
score of their system.

## Commitment

If the prior-versus-checkpoint inversion is not resolved after relaxation for
either checkpoint, the manuscript describes the OC20-Dense inversion as a property
of single-point screening of unrelaxed placements only, and the OC20-Dense
validation rests on compression (the group-disjoint result).
