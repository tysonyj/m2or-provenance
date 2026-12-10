#!/usr/bin/env python3
"""Check both prior-prediction documents against their recorded digests.

Each document is released with its outcomes appended below the text that was
hashed, so the digest of the whole file is not the digest to check. The rule
differs between the two because the two documents mark the boundary
differently, and each FROZEN.txt states its own rule; this script applies both
and is the single command a reader can run.

    python3 verify_prespecifications.py          # from the repository root

Exit status is 0 only if both digests reproduce.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (document, how much of it the digest covers, the recorded digest)
CASES = [
    ("drugban/PRESPECIFICATION.md",
     "marker",
     "## OUTCOMES (appended after the runs; nothing above this line edited)\n",
     "974f1ac18ba817056cdb5a773b486560c3544d2941d3bb00f42d4282675db4a1"),
    ("results/gpcr/PRESPECIFICATION.md",
     "bytes", 5244,
     "65aa4fe6f45c3ca1a94413854e0316a145ec3c30a773c97740bada64fbcd39a0"),
]


def main():
    bad = 0
    for path, kind, how, want in CASES:
        full = os.path.join(HERE, path)
        if not os.path.exists(full):
            print("MISSING  %s" % path)
            bad += 1
            continue
        raw = open(full, "rb").read()
        if kind == "marker":
            i = raw.find(how.encode())
            if i < 0:
                print("NO MARKER %s" % path)
                bad += 1
                continue
            head = raw[:i + len(how.encode())]
            covers = "up to and including the OUTCOMES heading (%d bytes)" % len(head)
        else:
            head = raw[:how]
            covers = "the first %d bytes" % how
        got = hashlib.sha256(head).hexdigest()
        ok = got == want
        bad += not ok
        print("%-8s %s" % ("ok" if ok else "MISMATCH", path))
        print("         digest covers %s" % covers)
        print("         recorded %s" % want)
        print("         computed %s" % got)
        print("         whole released file %s"
              % hashlib.sha256(raw).hexdigest())
    print("\n%s" % ("BOTH DIGESTS REPRODUCE" if not bad
                    else "FAILED on %d document(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
