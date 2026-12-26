#!/usr/bin/env python3
"""ML relaxation of OC20-Dense placements for a prespecified random sample of
adsorbate+surface systems (Amendment 3), then the relaxed ML energy as the score.

Settings follow AdsorbML (Lan et al., npj Comput. Mater. 2023): at most 300 LBFGS
steps or until the largest force on a free atom is <= 0.02 eV/A, with fairchem's
OC20 relaxation optimiser settings (maxstep 0.04, memory 50, damping 1.0, alpha 70).
Fixed atoms stay fixed (the LMDB's `fixed` mask).

Sample: systems sorted, permuted by numpy default_rng(20261212); the first N are
used (N=150 unless the timing rule of Amendment 3 shortens the prefix).

Output per checkpoint, appended batch by batch so a stopped job resumes:
  relax/<model>.csv   sid, system_id, config_id, energy_relaxed, fmax_final,
                      converged, n_iter_batch
  relax/<model>_pos/<first sid>.npz   final positions, atomic numbers, tags,
                      fixed, cell, natoms (for the anomaly checks done afterwards)
"""
import argparse, os, pickle, sys, time, glob
import numpy as np, pandas as pd, torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.expanduser("~/oc20_dense"))
ap.add_argument("--out", default="/mnt/c/Users/tyson/Downloads/charmm-gui/oc20_dense/relax")
ap.add_argument("--model", required=True)
ap.add_argument("--nsys", type=int, default=150)
ap.add_argument("--limit", type=int, default=0, help="placements, for timing/smoke")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--fmax", type=float, default=0.02)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--tag", default="")
a = ap.parse_args()
if not a.cpu:
    torch.cuda.set_per_process_memory_fraction(0.92)
os.makedirs(a.out, exist_ok=True)

from fairchem.core.common.relaxation.ase_utils import OCPCalculator
from fairchem.core.common.relaxation.ml_relaxation import ml_relax
from fairchem.core.common.data_parallel import OCPCollater
from fairchem.core.datasets import LmdbDataset
from fairchem.core.models.model_registry import model_name_to_local_file
from fairchem.core.common.relaxation.optimizable import OptimizableBatch
# the installed ASE declares new abstract methods on Optimizable (get_x, set_x, ...)
# that fairchem 1.10's own batched LBFGS never calls; without this the class
# cannot be instantiated.  Nothing else in the optimiser changes.
OptimizableBatch.__abstractmethods__ = frozenset()

mapping = pickle.load(open(f"{a.data}/oc20dense_mapping.pkl", "rb"))
targets = pickle.load(open(f"{a.data}/oc20dense_targets.pkl", "rb"))
want = {(s, c) for s, lst in targets.items() for c, _ in lst}
lmdb = sorted(glob.glob(f"{a.data}/data/**/*.lmdb", recursive=True))
src = os.path.dirname(lmdb[0]) if len(lmdb) > 1 else lmdb[0]
ds = LmdbDataset({"src": src})

systems = sorted(targets.keys())
perm = np.random.default_rng(20261212).permutation(len(systems))
chosen = [systems[i] for i in perm[:a.nsys]]
rank = {s: r for r, s in enumerate(chosen)}
print(f"systems total {len(systems)}, sampled {len(chosen)}; first five {chosen[:5]}", flush=True)

rows = []
for i in range(len(ds)):
    d = ds[i]
    sid = int(d.sid) if not isinstance(d.sid, str) else d.sid
    m = mapping.get(sid) or mapping.get(str(sid))
    if m is None or m["system_id"] not in rank:
        continue
    if (m["system_id"], m["config_id"]) in want:
        rows.append((rank[m["system_id"]], i, sid, m["system_id"], m["config_id"]))
rows.sort()  # system order of the permutation, then LMDB order
nexp = sum(len(targets[s]) for s in chosen)
print(f"placements in sample: {len(rows)} (expected {nexp})", flush=True)
assert len(rows) == nexp
if a.limit:
    rows = rows[:a.limit]

name = a.model
outf = f"{a.out}/{name}{a.tag}.csv"
posdir = f"{a.out}/{name}{a.tag}_pos"; os.makedirs(posdir, exist_ok=True)
done = set()
if os.path.exists(outf):
    done = set(pd.read_csv(outf)["sid"].astype(str))
    print(f"resuming: {len(done)} placements already relaxed", flush=True)
todo = [r for r in rows if str(r[2]) not in done]

ckdir = os.path.expanduser("~/oc20_dense/ckpt")
ck = model_name_to_local_file(name, local_cache=ckdir)
calc = OCPCalculator(checkpoint_path=ck, cpu=a.cpu, seed=0)
tr = calc.trainer
tr.is_debug = False  # predict(per_image=False) returns float32 tensors; no files written
coll = OCPCollater(otf_graph=True)
relax_opt = {"maxstep": 0.04, "memory": 50, "damping": 1.0, "alpha": 70.0}

t0 = time.time(); nplace = 0
for b0 in range(0, len(todo), a.batch):
    chunk = todo[b0:b0 + a.batch]
    datas = []
    for _, i, sid, s, c in chunk:
        d = ds[i]
        d.sid = str(sid)
        datas.append(d)
    batch = coll(datas)
    tb = time.time()
    rb = ml_relax(batch=batch, model=tr, steps=a.steps, fmax=a.fmax,
                  relax_opt=dict(relax_opt), save_full_traj=False)
    # map back by sid (OOM splitting can reorder)
    sids = [str(x) for x in rb.sid]
    nat = rb.natoms.cpu().numpy()
    off = np.concatenate([[0], np.cumsum(nat)])
    E = rb.energy.detach().float().cpu().view(-1).numpy()
    F = rb.forces.detach().float().cpu().numpy()
    fixed = rb.fixed.cpu().numpy().astype(bool)
    pos = rb.pos.detach().float().cpu().numpy()
    fm = np.array([np.linalg.norm(F[off[k]:off[k+1]][~fixed[off[k]:off[k+1]]], axis=1).max()
                   for k in range(len(nat))])
    meta = {str(r[2]): r for r in chunk}
    out = pd.DataFrame({"sid": sids,
                        "system_id": [meta[s][3] for s in sids],
                        "config_id": [meta[s][4] for s in sids],
                        "energy_relaxed": E, "fmax_final": fm,
                        "converged": fm <= a.fmax,
                        "seconds_batch": time.time() - tb})
    assert np.isfinite(E).all()
    np.savez_compressed(f"{posdir}/{sids[0]}.npz", sid=np.array(sids), natoms=nat, pos=pos,
                        atomic_numbers=rb.atomic_numbers.cpu().numpy().astype(np.int16),
                        tags=rb.tags.cpu().numpy().astype(np.int8), fixed=fixed,
                        cell=rb.cell.cpu().numpy())
    out.to_csv(outf, mode="a", header=not os.path.exists(outf), index=False)
    nplace += len(chunk)
    el = time.time() - t0
    print(f"  {name}: {len(done)+nplace}/{len(rows)}  {el:.0f}s  "
          f"{el/nplace:.2f}s/placement  conv {int(out.converged.sum())}/{len(out)}", flush=True)
    del rb, batch
    if not a.cpu:
        torch.cuda.empty_cache()
print(f"{name}: finished {len(done)+nplace} placements in {time.time()-t0:.0f}s", flush=True)
