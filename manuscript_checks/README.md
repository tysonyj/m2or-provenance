# Manuscript checks

Two scripts that hold the manuscript to the released tables.

- `audit_main5.py` recomputes each headline number from `../results/*.csv` and
  asserts that `main5.tex` prints it, checks the wording fixed in v42 to v45,
  and reports the main text's length under three counting conventions.
- `crosscheck.py` compares every quantity that appears in both `main5.tex` and
  `si4.tex` (with the generated `si_nonmolecular_tables.tex`), and fails if
  wording that earlier rounds removed has come back.

Run them from the directory holding the `.tex` files:

    python3 audit_main5.py
    python3 crosscheck.py

`audit_main5.py` reads the tables from `../results` by default; set
`M2OR_RESULTS` to point elsewhere.

They live here because the earlier copies were working files outside the
repository and were lost when the machine was replaced, which cost a rebuild
and left the word count unverifiable against its own history: the convention
the lost counter used could not be recovered, so this one states its
conventions and prints all three.
