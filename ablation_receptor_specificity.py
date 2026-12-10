"""Fingerprint-only and receptor-only ablations of the gradient booster.

Within-receptor AUC above chance shows that molecular structure is being used,
but not that the use is receptor-specific: a model can order molecules inside
every receptor correctly just by learning which molecules tend to be active
against ORs in general. Dropping the receptor indicator from the design matrix
settles which it is. If the fingerprint-only model matches the full model's
within-receptor AUC, the signal is molecule-level propensity; if the full model
is higher, the gap is receptor-specific recognition.
"""
import json, os, sys
import numpy as np, pandas as pd
import run_benchmark as rb
from within_receptor import decompose
from sklearn.ensemble import HistGradientBoostingClassifier

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument('--bench', required=True)
_ap.add_argument('--out', required=True)
_a = _ap.parse_args()
BENCH, OUT = _a.bench, _a.out
os.makedirs(OUT, exist_ok=True)

R = pd.read_csv(os.path.join(BENCH, 'records.csv'))
X = rb.featurise(R)
NFP = rb.FP_BITS
y = R.y.values
pos_of = {r: i for i, r in enumerate(R.record_id)}
# Only the fingerprint-only arm is refitted. The full model's own
# within-receptor values are already in within_receptor.csv, and the
# receptor-only arm is the receptor prior with a tree on top, whose
# within-receptor AUC is 0.500 by construction for the same reason.
VARIANTS = {'FingerprintOnly': slice(0, NFP)}

rows = []
for task in ('T1', 'T3'):
    folds = pd.read_csv(os.path.join(BENCH, 'folds_%s.csv' % task))
    for fold, g in folds.groupby('fold'):
        te = np.array([pos_of[r] for r in g.record_id])
        tr = rb.train_index(R, folds, task, fold, te)
        if (len(te) < rb.MIN_TEST or len(np.unique(y[te])) < 2
                or y[te].sum() < rb.MIN_POS):
            continue
        if task == 'T1':
            cons = pd.Series(y[tr], index=R.key.values[tr]).groupby(level=0).mean()
            ytr = (pd.Series(R.key.values[tr]).map(cons).values > 0.5).astype(int)
        else:
            ytr = y[tr]
        for name, cols in VARIANTS.items():
            m = HistGradientBoostingClassifier(max_iter=150, random_state=0)
            m.fit(X[tr, cols], ytr)
            p = m.predict_proba(X[te, cols])[:, 1]
            rows.append(dict(task=task, fold=fold, model=name,
                             **decompose(y[te], p, R.rec.values[te])))
        print('  %-3s %-28s done' % (task, str(fold)[:28]), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'ablation.csv'), index=False)

D = pd.DataFrame(rows)
s = {t: {m: {k: round(float(D[(D.task == t) & (D.model == m)][k].mean()), 4)
             for k in ('auc_pooled', 'auc_within', 'auc_between', 'auc_within_macro')}
         for m in VARIANTS} for t in ('T1', 'T3')}
json.dump(s, open(os.path.join(OUT, 'ablation_summary.json'), 'w'), indent=2)
print(json.dumps(s, indent=2))
