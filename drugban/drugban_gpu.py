#!/usr/bin/env python3
"""DrugBAN on a machine with no GPU and no DGL, for the purpose of decomposing
its predictions.

DrugBAN (Bai et al., Nat. Mach. Intell. 5, 126-136, 2023) is released with a
drug encoder built on DGL and dgllife. DGL publishes no wheel for the Python
version available here, so the graph layer is reimplemented in plain PyTorch and
everything else -- the bilinear attention network, the protein CNN, the MLP
decoder, the loss, the optimiser and every hyperparameter -- is imported from
the authors' own repository unchanged.

The reimplementation is deliberately literal rather than idiomatic, because the
point is numerical equivalence, not elegance:

  * atom features replicate dgllife's CanonicalAtomFeaturizer field by field
    (43 element one-hot, 11 degree, 7 implicit valence, formal charge, radical
    electrons, 5 hybridisation, aromatic flag, 5 total-H one-hot = 74), with the
    75th column the virtual-node bit DrugBAN's dataloader appends;
  * each molecule is padded to 290 nodes with virtual nodes exactly as that
    dataloader does;
  * the adjacency is the bidirectional bond graph. DrugBAN's dataloader builds
    it with smiles_to_bigraph(add_self_loop=True) and then calls add_self_loop()
    again on the padded graph, so a real atom carries two self-loops and a
    virtual node one. With dgllife's default gnn_norm='none' the aggregation is
    a plain sum, so that duplication is not cosmetic: it doubles an atom's own
    contribution. It is reproduced here rather than tidied away;
  * each layer is relu(A @ (XW) + b) + relu(XW_res + b_res), then BatchNorm1d,
    matching dgllife's GCNLayer with residual=True, batchnorm=True, dropout=0.

Whether this reproduces DrugBAN is an empirical question with a threshold fixed
before the first run: see PRESPECIFICATION.md section 2.1.

    python drugban_cpu.py --data bindingdb --seed 42 --out runs

Writes runs/<data>_seed<seed>_test_predictions.csv with one row per test pair.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")

DRUGBAN = os.environ.get("DRUGBAN_DIR", "/home/claude/dti/DrugBAN")
sys.path.insert(0, DRUGBAN)


def _stub_dgllife():
    """Let the authors' models.py import unchanged on a machine without DGL.

    models.py opens with `from dgllife.model.gnn import GCN`. That import pulls
    in DGL, which has no wheel for this Python. The class it imports is used
    only by DrugBAN's MolecularGCN, which this file replaces, so a placeholder
    standing in for the name is enough to let the module load. Everything we
    then take from it -- ProteinCNN, MLPDecoder, BANLayer -- is the authors'
    code, unmodified and unpatched. If anything ever instantiates the
    placeholder it raises rather than silently returning something wrong.
    """
    import types
    if "dgllife" in sys.modules:
        return

    class _AbsentGCN:
        def __init__(self, *a, **k):
            raise RuntimeError(
                "dgllife's GCN is unavailable here; DrugBANDense uses its own "
                "MolecularGCN and must never construct this class")

    pkg = types.ModuleType("dgllife")
    model = types.ModuleType("dgllife.model")
    gnn = types.ModuleType("dgllife.model.gnn")
    gnn.GCN = _AbsentGCN
    model.gnn = gnn
    pkg.model = model
    sys.modules.update({"dgllife": pkg, "dgllife.model": model,
                        "dgllife.model.gnn": gnn})


_stub_dgllife()

MAX_NODES = 290
MAX_PROT = 1200
NODE_FEATS = 75

ELEMENTS = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca',
            'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn',
            'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au',
            'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb']
HYBRIDISATIONS = [Chem.rdchem.HybridizationType.SP,
                  Chem.rdchem.HybridizationType.SP2,
                  Chem.rdchem.HybridizationType.SP3,
                  Chem.rdchem.HybridizationType.SP3D,
                  Chem.rdchem.HybridizationType.SP3D2]
CHARPROTSET = {
    "A": 1, "C": 2, "B": 3, "E": 4, "D": 5, "G": 6, "F": 7, "I": 8, "H": 9,
    "K": 10, "M": 11, "L": 12, "O": 13, "N": 14, "Q": 15, "P": 16, "S": 17,
    "R": 18, "U": 19, "T": 20, "W": 21, "V": 22, "Y": 23, "X": 24, "Z": 25}


def one_hot(value, allowed):
    return [value == a for a in allowed]


def atom_features(atom):
    """dgllife's CanonicalAtomFeaturizer, field for field."""
    return (one_hot(atom.GetSymbol(), ELEMENTS)
            + one_hot(atom.GetDegree(), list(range(11)))
            + one_hot(atom.GetImplicitValence(), list(range(7)))
            + [atom.GetFormalCharge()]
            + [atom.GetNumRadicalElectrons()]
            + one_hot(atom.GetHybridization(), HYBRIDISATIONS)
            + [atom.GetIsAromatic()]
            + one_hot(atom.GetTotalNumHs(), list(range(5))))


def featurise_molecule(smiles):
    """Padded node features and adjacency, as DrugBAN's dataloader builds them.

    Returns None when RDKit cannot parse the string, so the caller can report
    how many records that cost rather than silently dropping them.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > MAX_NODES:
        return None
    n = mol.GetNumAtoms()
    # Only the real atoms' features and the bond list are cached: a dense
    # 290x290 adjacency per molecule would be 336 kB, which is 8 GB over
    # BindingDB's twenty thousand molecules. The padded tensors are built per
    # batch instead, which costs 21 MB at a time.
    X = np.zeros((n, 74), dtype=np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        X[i] = np.asarray(atom_features(atom), dtype=np.float32)
    e = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()]
                  for b in mol.GetBonds()], dtype=np.int16).reshape(-1, 2)
    return X, e


def encode_protein(seq):
    out = np.zeros(MAX_PROT, dtype=np.int64)
    for i, letter in enumerate(str(seq)[:MAX_PROT]):
        out[i] = CHARPROTSET.get(letter.upper(), 0)
    return out


class DTIData(Dataset):
    def __init__(self, df, mol_cache, prot_cache):
        self.df = df.reset_index(drop=True)
        self.mol_cache, self.prot_cache = mol_cache, prot_cache

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        feats, edges = self.mol_cache[row.SMILES]
        return feats, edges, self.prot_cache[row.Protein], float(row.Y)


def collate(batch):
    """Build the padded node features and adjacency DrugBAN's dataloader builds.

    Real atoms carry two self-loops and virtual nodes one, for the reason given
    in this module's docstring; with sum aggregation that difference is real.
    """
    b = len(batch)
    X = np.zeros((b, MAX_NODES, NODE_FEATS), dtype=np.float32)
    A = np.zeros((b, MAX_NODES, MAX_NODES), dtype=np.float32)
    P = np.zeros((b, MAX_PROT), dtype=np.int64)
    y = np.zeros(b, dtype=np.float32)
    for i, (feats, edges, prot, label) in enumerate(batch):
        n = feats.shape[0]
        X[i, :n, :74] = feats
        X[i, n:, 74] = 1.0
        if len(edges):
            A[i, edges[:, 0], edges[:, 1]] = 1.0
            A[i, edges[:, 1], edges[:, 0]] = 1.0
        A[i, np.arange(MAX_NODES), np.arange(MAX_NODES)] = 1.0
        A[i, np.arange(n), np.arange(n)] = 2.0
        P[i] = prot
        y[i] = label
    return (torch.from_numpy(X), torch.from_numpy(A),
            torch.from_numpy(P), torch.from_numpy(y))


class DenseGCNLayer(nn.Module):
    """dgllife GCNLayer with gnn_norm='none', residual, batchnorm, no dropout."""

    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.conv = nn.Linear(in_feats, out_feats)     # GraphConv weight + bias
        self.res = nn.Linear(in_feats, out_feats)
        self.bn = nn.BatchNorm1d(out_feats)

    def forward(self, X, A):
        # GraphConv with norm='none' sums the transformed features of the
        # in-neighbours, then adds the bias and applies the activation.
        h = torch.bmm(A, self.conv(X))
        h = F.relu(h)
        h = h + F.relu(self.res(X))
        b, n, f = h.shape
        return self.bn(h.reshape(b * n, f)).reshape(b, n, f)


class MolecularGCN(nn.Module):
    def __init__(self, in_feats=NODE_FEATS, dim_embedding=128,
                 hidden_feats=(128, 128, 128)):
        super().__init__()
        self.init_transform = nn.Linear(in_feats, dim_embedding, bias=False)
        with torch.no_grad():
            self.init_transform.weight[:, -1].fill_(0)
        layers, d = [], dim_embedding
        for h in hidden_feats:
            layers.append(DenseGCNLayer(d, h))
            d = h
        self.layers = nn.ModuleList(layers)

    def forward(self, X, A):
        h = self.init_transform(X)
        for layer in self.layers:
            h = layer(h, A)
        return h


class DrugBANDense(nn.Module):
    """DrugBAN with the graph encoder above; every other part is the original."""

    def __init__(self, cfg):
        super().__init__()
        from models import ProteinCNN, MLPDecoder
        from ban import BANLayer
        from torch.nn.utils.weight_norm import weight_norm
        self.drug_extractor = MolecularGCN(
            cfg["DRUG"]["NODE_IN_FEATS"], cfg["DRUG"]["NODE_IN_EMBEDDING"],
            tuple(cfg["DRUG"]["HIDDEN_LAYERS"]))
        self.protein_extractor = ProteinCNN(
            cfg["PROTEIN"]["EMBEDDING_DIM"], cfg["PROTEIN"]["NUM_FILTERS"],
            cfg["PROTEIN"]["KERNEL_SIZE"], cfg["PROTEIN"]["PADDING"])
        self.bcn = weight_norm(
            BANLayer(v_dim=cfg["DRUG"]["HIDDEN_LAYERS"][-1],
                     q_dim=cfg["PROTEIN"]["NUM_FILTERS"][-1],
                     h_dim=cfg["DECODER"]["IN_DIM"],
                     h_out=cfg["BCN"]["HEADS"]), name="h_mat", dim=None)
        self.mlp_classifier = MLPDecoder(
            cfg["DECODER"]["IN_DIM"], cfg["DECODER"]["HIDDEN_DIM"],
            cfg["DECODER"]["OUT_DIM"], binary=cfg["DECODER"]["BINARY"])

    def forward(self, X, A, prot):
        v_d = self.drug_extractor(X, A)
        v_p = self.protein_extractor(prot)
        f, _ = self.bcn(v_d, v_p)
        return self.mlp_classifier(f)


def build_caches(frames):
    mols, prots, bad = {}, {}, []
    for s in pd.unique(pd.concat([f.SMILES for f in frames])):
        got = featurise_molecule(s)
        if got is None:
            bad.append(s)
        else:
            mols[s] = got
    for p in pd.unique(pd.concat([f.Protein for f in frames])):
        prots[p] = encode_protein(p)
    return mols, prots, bad


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    ys, ps = [], []
    for X, A, prot, y in loader:
        X, A, prot = (t.to(dev, non_blocking=True) for t in (X, A, prot))
        logit = model(X, A, prot)
        ps.append(torch.sigmoid(logit).squeeze(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--budget-min", type=float, default=480.0,
                    help="stop training after this many minutes and report")
    ap.add_argument("--root", default=os.path.join(DRUGBAN, "datasets"))
    ap.add_argument("--out", default="runs")
    ap.add_argument("--threads", type=int, default=0,
                    help="0 leaves the torch default")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    from configs import get_cfg_defaults

    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if a.device == "auto" else a.device))
    torch.manual_seed(a.seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    np.random.seed(a.seed)
    print("device %s%s" % (dev, " (" + torch.cuda.get_device_name(0) + ")"
                           if dev.type == "cuda" else ""), flush=True)

    cfg_node = get_cfg_defaults()
    cfg_node.merge_from_file(os.path.join(DRUGBAN, "configs/DrugBAN.yaml"))
    cfg = yaml_to_dict(cfg_node)

    base = os.path.join(a.root, a.data, a.split)
    tr = pd.read_csv(os.path.join(base, "train.csv"))
    va = pd.read_csv(os.path.join(base, "val.csv"))
    te = pd.read_csv(os.path.join(base, "test.csv"))
    mols, prots, bad = build_caches([tr, va, te])
    for name, f in (("train", tr), ("val", va), ("test", te)):
        before = len(f)
        f.drop(f.index[~f.SMILES.isin(mols)], inplace=True)
        if len(f) != before:
            print("  %s: dropped %d of %d unparseable" % (name, before - len(f), before))
    print("unparseable molecules: %d" % len(bad), flush=True)

    mk = lambda f, sh: DataLoader(DTIData(f, mols, prots), batch_size=64,
                                  shuffle=sh, num_workers=a.workers,
                                  drop_last=sh, collate_fn=collate,
                                  pin_memory=(dev.type == "cuda"),
                                  persistent_workers=bool(a.workers))
    dl_tr, dl_va, dl_te = mk(tr, True), mk(va, False), mk(te, False)

    model = DrugBANDense(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["SOLVER"]["LR"])
    lossf = nn.BCELoss()
    n_par = sum(p.numel() for p in model.parameters())
    print("parameters %d | train %d val %d test %d"
          % (n_par, len(tr), len(va), len(te)), flush=True)

    os.makedirs(a.out, exist_ok=True)
    tag = "%s_%s_seed%d" % (a.data, a.split, a.seed)
    best_va, best_state, best_ep, hist = -1.0, None, -1, []
    start_ep = 1
    # This environment stops long-running jobs, so training checkpoints after
    # every epoch and resumes from where it stopped. The checkpoint carries the
    # optimiser state and the best-so-far weights, so a resumed run is the same
    # run, not a restart with a fresh optimiser.
    ckpt_path = os.path.join(a.out, tag + "_checkpoint.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        best_va, best_state, best_ep = ck["best_va"], ck["best_state"], ck["best_ep"]
        hist, start_ep = ck["hist"], ck["epoch"] + 1
        torch.set_rng_state(ck["rng"])
        print("resumed from epoch %d (best val %.4f at epoch %d)"
              % (ck["epoch"], best_va, best_ep), flush=True)
    t0 = time.time() - (hist[-1]["minutes"] * 60.0 if hist else 0.0)
    for ep in range(start_ep, a.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for X, A, prot, y in dl_tr:
            X, A, prot, y = (t.to(dev, non_blocking=True) for t in (X, A, prot, y))
            opt.zero_grad()
            p = torch.sigmoid(model(X, A, prot)).squeeze(1)
            loss = lossf(p, y)
            loss.backward()
            opt.step()
            tot += float(loss); nb += 1
        yv, pv = evaluate(model, dl_va, dev)
        auc_va = roc_auc_score(yv, pv)
        mins = (time.time() - t0) / 60.0
        hist.append(dict(epoch=ep, train_loss=tot / max(nb, 1),
                         val_auroc=float(auc_va), minutes=mins))
        print("  epoch %3d  loss %.4f  val AUROC %.4f  (%.1f min)"
              % (ep, tot / max(nb, 1), auc_va, mins), flush=True)
        if auc_va > best_va:
            best_va, best_ep = auc_va, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                        best_va=best_va, best_state=best_state, best_ep=best_ep,
                        hist=hist, epoch=ep, rng=torch.get_rng_state()),
                   ckpt_path)
        if mins >= a.budget_min:
            print("  budget of %.0f min reached at epoch %d" % (a.budget_min, ep))
            break

    # The reported checkpoint is the one selected on the validation set; the
    # test file is scored exactly once, after selection.
    model.load_state_dict(best_state)
    yt, pt = evaluate(model, dl_te, dev)
    out = te[["SMILES", "Protein", "Y"]].copy()
    out["y_score"] = pt
    out["seed"] = a.seed
    out["dataset"] = a.data
    out["split"] = a.split
    path = os.path.join(a.out, tag + "_test_predictions.csv")
    out.to_csv(path, index=False)
    pd.DataFrame(hist).to_csv(os.path.join(a.out, tag + "_history.csv"), index=False)
    summary = dict(dataset=a.data, split=a.split, seed=a.seed, device=str(dev),
                   epochs_run=len(hist), best_epoch=best_ep,
                   val_auroc=float(best_va), test_auroc=float(roc_auc_score(yt, pt)),
                   minutes=(time.time() - t0) / 60.0, parameters=n_par,
                   n_test=len(out))
    with open(os.path.join(a.out, tag + "_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


def yaml_to_dict(cfg):
    import yacs.config
    return {k: (yaml_to_dict(v) if isinstance(v, yacs.config.CfgNode) else v)
            for k, v in cfg.items()}


if __name__ == "__main__":
    main()
