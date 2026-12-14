#!/usr/bin/env python3
"""Amendment 3, secondary: AdsorbML-style anomaly checks on ML-relaxed placements.

dissociation: the adsorbate's connectivity (covalent radii, ASE natural cutoffs, x1.0)
  differs between the initial placement and the relaxed structure.
desorption: in the relaxed structure no adsorbate atom is connected to any slab atom
  with a 1.5x cushion.
surface change: a slab bond present at x1.0 in one structure (initial placement or
  relaxed) is absent at x1.5 in the other.  AdsorbML compares against a separately
  relaxed clean slab, which is not available here; the initial slab of the same
  placement stands in for it (stated in the amendment's report).
Output: relax/anomalies.csv  model, sid, system_id, config_id, dissociated, desorbed,
  surface_changed, anomaly
"""
import glob, os, pickle, sys
import numpy as np, pandas as pd
from ase import Atoms
from ase.neighborlist import NeighborList, natural_cutoffs
from fairchem.core.datasets import LmdbDataset

D = os.path.expanduser("~/oc20_dense")
R = "/mnt/c/Users/tyson/Downloads/charmm-gui/oc20_dense/relax"
MODELS = ["GemNet-OC-S2EF-OC20-All+MD", "EquiformerV2-31M-S2EF-OC20-All+MD"]

def conn(atoms, mult):
    nl = NeighborList(natural_cutoffs(atoms, mult=mult), self_interaction=False, bothways=True)  # ASE default skin 0.3, as in fairchem flag_anomaly
    nl.update(atoms)
    return nl.get_connectivity_matrix(sparse=False).astype(bool)

final = {}
for m in MODELS:
    for f in glob.glob(f"{R}/{m}_pos/*.npz"):
        z = np.load(f)
        off = np.concatenate([[0], np.cumsum(z["natoms"])])
        for k, sid in enumerate(z["sid"]):
            s = slice(off[k], off[k+1])
            final[(m, str(sid))] = (z["pos"][s], z["atomic_numbers"][s], z["tags"][s],
                                    z["cell"][k].reshape(3, 3))
need = {sid for _, sid in final}
print("relaxed structures:", len(final), "placements:", len(need), flush=True)
mapping = pickle.load(open(f"{D}/oc20dense_mapping.pkl", "rb"))
lmdb = sorted(glob.glob(f"{D}/data/**/*.lmdb", recursive=True))
ds = LmdbDataset({"src": os.path.dirname(lmdb[0]) if len(lmdb) > 1 else lmdb[0]})
init = {}
for i in range(len(ds)):
    d = ds[i]; sid = str(int(d.sid) if not isinstance(d.sid, str) else d.sid)
    if sid in need:
        init[sid] = (d.pos.numpy(), d.atomic_numbers.numpy().astype(int), d.tags.numpy(),
                     d.cell.numpy().reshape(3, 3))
assert len(init) == len(need), (len(init), len(need))

rows = []
for (m, sid), (pf, zf, tf, cf) in final.items():
    pi, zi, ti, ci = init[sid]
    assert (zi == zf).all() and (ti == tf).all()
    ai = Atoms(numbers=zi, positions=pi, cell=ci, pbc=True)
    af = Atoms(numbers=zf, positions=pf, cell=cf, pbc=True)
    ads, slab = np.where(ti == 2)[0], np.where(ti != 2)[0]
    Ci1, Cf1, Cf15 = conn(ai, 1.0), conn(af, 1.0), conn(af, 1.5)
    Ci15 = conn(ai, 1.5)
    diss = bool((Ci1[np.ix_(ads, ads)] != Cf1[np.ix_(ads, ads)]).any())
    deso = bool(not Cf15[np.ix_(ads, slab)].any())
    A, Aw = Ci1[np.ix_(slab, slab)], Ci15[np.ix_(slab, slab)]
    B, Bw = Cf1[np.ix_(slab, slab)], Cf15[np.ix_(slab, slab)]
    surf = bool((A & ~Bw).any() or (B & ~Aw).any())
    mp = mapping.get(int(sid)) or mapping.get(sid)
    rows.append(dict(model=m, sid=sid, system_id=mp["system_id"], config_id=mp["config_id"],
                     dissociated=diss, desorbed=deso, surface_changed=surf,
                     anomaly=int(diss or deso or surf)))
df = pd.DataFrame(rows); df.to_csv(f"{R}/anomalies.csv", index=False)
print(df.groupby("model")[["dissociated", "desorbed", "surface_changed", "anomaly"]].sum(), flush=True)
