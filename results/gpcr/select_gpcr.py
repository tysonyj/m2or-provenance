"""Select the gpcr target panel for the breadth arm, by a frozen rule.

Rule, fixed before any activity was counted:
  human SINGLE PROTEIN targets whose component carries a protein
  classification in the subtree rooted at ChEMBL protein_class_id 6 ("Family A G protein-coupled receptor"),
  ranked by the number of activity records that pass the collection filters of
  PRESPECIFICATION.md section 3 (standard_type in IC50/Ki/Kd/EC50, nM units,
  relation '='), and the top N taken.

Nothing about the ranking or the cut depends on any benchmark result: no
benchmark has been run on gpcr data at the time this is written.

    python3 select_gpcrs.py --n 50 --out gpcr_panel.csv
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://www.ebi.ac.uk/chembl/api/data"
UA = {"User-Agent": "m2or-provenance/1.1 (mailto:tysonyj@snu.ac.kr)"}
GPCR_ROOT = None  # resolved by pref_name, see gpcr_root()


def get(path, tries=8, **q):
    url = BASE + path + "?" + urllib.parse.urlencode(q)
    wait = 2.0
    for i in range(tries):
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(url, headers=UA), timeout=60) as fh:
                return json.load(fh)
        except Exception as e:
            if i == tries - 1:
                raise
            time.sleep(min(wait, 60))
            wait *= 1.7
    raise RuntimeError("unreachable")


def gpcr_root(cs):
    """The classification node named in the frozen rule, found by name."""
    for c in cs:
        if (c.get("pref_name") or "").strip().lower() == \
                "family a g protein-coupled receptor":
            return c["protein_class_id"]
    raise SystemExit("the frozen rule's root class was not found by name")


def gpcr_class_ids(cache="gpcr_classes.json"):
    if os.path.isfile(cache):
        return set(json.load(open(cache)))
    cs = get("/protein_classification.json", limit=1000)["protein_classifications"]
    kids = {}
    for c in cs:
        kids.setdefault(c.get("parent_id"), []).append(c["protein_class_id"])
    root = gpcr_root(cs)
    print("  root class resolved to protein_class_id %s" % root)
    out, stack = set(), [root]
    while stack:
        n = stack.pop()
        if n in out:
            continue
        out.add(n)
        stack.extend(kids.get(n, []))
    json.dump(sorted(out), open(cache, "w"))
    print("  subtree: %d classification nodes" % len(out))
    return out


def gpcr_targets(classes, cache="gpcr_targets.json",
                   state="gpcr_scan_state.json"):
    if os.path.isfile(cache):
        return json.load(open(cache))
    # The scan walks every human target component, so it is checkpointed: a run
    # that is cut short resumes at the offset it reached.
    if os.path.isfile(state):
        st = json.load(open(state))
        found, offset = st["found"], st["offset"]
        print("    resuming at offset %d with %d targets" % (offset, len(found)))
    else:
        found, offset = {}, 0
    while True:
        r = get("/target_component.json", organism="Homo sapiens",
                limit=200, offset=offset)
        comps = r["target_components"]
        if not comps:
            break
        for c in comps:
            ids = {p.get("protein_classification_id")
                   for p in (c.get("protein_classifications") or [])}
            if not (ids & classes):
                continue
            for t in (c.get("targets") or []):
                tt = (t.get("target_type") or "")
                if tt and tt.upper() != "SINGLE PROTEIN":
                    continue  # frozen rule step 2
                nm = (t.get("pref_name") or "")
                if "olfactory" in nm.lower():
                    continue  # frozen rule step 3
                if t.get("target_chembl_id"):
                    found[t["target_chembl_id"]] = c.get("accession")
        offset += len(comps)
        json.dump({"found": found, "offset": offset}, open(state, "w"))
        print("    scanned %d human components, %d gpcr targets so far"
              % (offset, len(found)), flush=True)
        if r["page_meta"].get("next") is None:
            break
        time.sleep(0.2)
    json.dump(found, open(cache, "w"))
    return found


def activity_count(tid):
    r = get("/activity.json", target_chembl_id=tid,
            standard_type__in="IC50,Ki,Kd,EC50", standard_units="nM",
            standard_relation="=", limit=1)
    return r["page_meta"]["total_count"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="gpcr_panel.csv")
    ap.add_argument("--counts", default="gpcr_counts.json")
    a = ap.parse_args()

    print("1. gpcr classification subtree")
    classes = gpcr_class_ids()
    print("2. human gpcr targets")
    tg = gpcr_targets(classes)
    print("   %d candidate targets" % len(tg))

    print("3. activity counts under the frozen filters")
    counts = json.load(open(a.counts)) if os.path.isfile(a.counts) else {}
    todo = [t for t in tg if t not in counts]
    for i, t in enumerate(todo):
        try:
            counts[t] = activity_count(t)
        except Exception as e:
            print("    %s failed: %s" % (t, e))
            counts[t] = -1
        if (i + 1) % 25 == 0:
            json.dump(counts, open(a.counts, "w"))
            print("    %d/%d counted" % (i + 1, len(todo)), flush=True)
        time.sleep(0.12)
    json.dump(counts, open(a.counts, "w"))

    import pandas as pd
    df = pd.DataFrame({"target_chembl_id": list(counts),
                       "accession": [tg.get(t) for t in counts],
                       "activities": [counts[t] for t in counts]})
    df = df[df.activities > 0].sort_values("activities", ascending=False)
    panel = df.head(a.n).reset_index(drop=True)
    panel.to_csv(a.out, index=False)
    print("\n%d targets with activities; panel = top %d -> %s"
          % (len(df), len(panel), a.out))
    print(panel.head(15).to_string(index=False))
    print("...\n  panel activity total %d, min %d, max %d"
          % (panel.activities.sum(), panel.activities.min(), panel.activities.max()))


if __name__ == "__main__":
    main()
