"""Figure 1's schematic block (panels a to d), drawn as SVG.

The four panels follow the designs supplied for this figure: a grouped test
set that a screen works inside, the identity and the weight it turns on, what
composition does to that weight, and the three ways the two orderings can
stand to each other.  They are drawn as vector art rather than placed as
images so that the type is set at the figure's own sizes: the supplied
artwork carries text about 1.6 per cent of its width, which at two panels to
a 7.09 in page would print near 4 pt.

Every number panel b prints is computed from TOY below, so a reader who
counts the squares rebuilds it:  sum_g P_g N_g = 2*3 + 1*4 + 3*2 = 16,
P*N = 6*9 = 54, w = 16/54 = 0.296.  Nothing here is measured.
"""
TOY = [(2, 3), (1, 4), (3, 2)]
NUM = sum(p * n for p, n in TOY)
DEN = sum(p for p, _ in TOY) * sum(n for _, n in TOY)
W = NUM / DEN

# the house palette, with the supplied artwork's light fills for the squares
DBLUE, LBLUE, RED = "#1f4e79", "#6fa8dc", "#cc4125"
BLUETXT, GREY, RING = "#2f6ea8", "#6f6f6f", "#b6bcc2"
SQN, SQP = "#a8c8e8", "#f2b188"            # negative, positive
GFILL, GEDGE, GDARK = "#e3f0da", "#4ea72e", "#548235"
BFILL, CELLG = "#b9d4ee", "#e6e6e6"
PINK, MINT = "#f7c9c9", "#c7e5c7"
INK = "#1a1a1a"
FONT = "DejaVu Sans, Verdana, sans-serif"

PW, PH = 510.5, 250.0                       # points; 510.5 pt = 7.09 in
CW, GUT = 248.0, 14.5                       # cell width, gutter
RH, RGAP = 118.0, 14.0                      # cell height, row gap
CX = (0.0, CW + GUT)                        # left and right cell origins
CY = (0.0, RH + RGAP)                       # top and bottom cell origins

o = []
A = o.append
A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{PW}pt" height="{PH}pt" '
  f'viewBox="0 0 {PW} {PH}">')
A(f'<rect width="{PW}" height="{PH}" fill="#ffffff"/>')
A(f'<g font-family="{FONT}">')


def txt(x, y, s, size=7.0, fill=INK, anchor="start", style="normal",
        weight="normal"):
    A(f'<text xml:space="preserve" x="{x:.2f}" y="{y:.2f}" '
      f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
      f'font-style="{style}" font-weight="{weight}">{s}</text>')


def rrect(x, y, w, h, r=3.0, fill="#ffffff", stroke=RING, sw=0.8):
    A(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
      f'rx="{r}" ry="{r}" fill="{fill}" stroke="{stroke}" '
      f'stroke-width="{sw}"/>')


def grid(x, y, cols, rows, pos, cell, gap=1.0, neg=SQN, posc=SQP):
    """A block of candidate squares; pos holds the indices drawn as positive."""
    s = cell + gap
    for i in range(cols * rows):
        cx, cy = x + (i % cols) * s, y + (i // cols) * s
        A(f'<rect x="{cx:.2f}" y="{cy:.2f}" width="{cell}" height="{cell}" '
          f'fill="{posc if i in pos else neg}"/>')
    return cols * s - gap, rows * s - gap


def arrow(x1, y, x2, colour=GDARK, sw=1.6, head=4.0):
    A(f'<line x1="{x1:.2f}" y1="{y:.2f}" x2="{x2 - head:.2f}" y2="{y:.2f}" '
      f'stroke="{colour}" stroke-width="{sw}" stroke-linecap="round"/>')
    A(f'<path d="M {x2:.2f} {y:.2f} L {x2 - head:.2f} {y - head * 0.62:.2f} '
      f'L {x2 - head:.2f} {y + head * 0.62:.2f} Z" fill="{colour}"/>')


def letter(x, y, c):
    txt(x, y, c, 10, "#000000", weight="bold")


# ------------------------------------------------------------------ panel a
# A grouped test set.  A screen is run inside one target at a time, which is
# the comparison the within-group term is made of.
x0, y0 = CX[0], CY[0]
letter(x0 + 2.3, y0 + 11.5, "a")

BOXW, BOXH = 62.0, 42.0
TARGETS = [("Target 1", {3, 4, 9, 12, 16}),
           ("Target 2", {4, 6, 13, 17}),
           ("Target 3", {5, 7, 18, 19}),
           ("Target 4", {9, 12, 15, 18})]
for k, (name, pos) in enumerate(TARGETS):
    bx = x0 + 8.0 + (k % 2) * (BOXW + 6.0)
    by = y0 + 16.0 + (k // 2) * (BOXH + 4.0)
    first = k == 0
    rrect(bx, by, BOXW, BOXH, 3.5,
          GFILL if first else "#ffffff", GEDGE if first else RING,
          1.4 if first else 0.8)
    txt(bx + BOXW / 2, by + 9.5, name, 6.8, INK, anchor="middle",
        weight="bold" if first else "normal")
    gw, gh = 5 * 6.0 - 1.0, 4 * 6.0 - 1.0
    grid(bx + (BOXW - gw) / 2, by + 13.5, 5, 4, pos, 5.0)

arrow(x0 + 140.0, y0 + 58.0, x0 + 156.0)
rrect(x0 + 159.0, y0 + 36.0, 84.0, 45.0, 4.0, GFILL, GEDGE, 1.0)
for i, line in enumerate(("a screen ranks", "candidates inside",
                          "one target")):
    txt(x0 + 201.0, y0 + 51.0 + i * 11.0, line, 7.2, INK, anchor="middle",
        weight="bold" if i == 0 else "normal")

A(f'<rect x="{x0 + 10.0}" y="{y0 + 108.0}" width="6" height="6" '
  f'fill="{SQN}"/>')
txt(x0 + 19.0, y0 + 113.4, "negative (inactive)", 7.0)
A(f'<rect x="{x0 + 108.0}" y="{y0 + 108.0}" width="6" height="6" '
  f'fill="{SQP}"/>')
txt(x0 + 117.0, y0 + 113.4, "positive (active)", 7.0)

# ------------------------------------------------------------------ panel b
# Every positive-negative pair is either inside a target or across two, and
# the pooled AUROC is the two groups' AUROCs weighted by how many pairs each
# holds.
x0, y0 = CX[1], CY[0]
letter(x0 + 2.3, y0 + 11.5, "b")

MC, MG = 4.6, 0.55                      # matrix cell, gap
MS = 8 * (MC + MG) - MG
ROWW = 34.0 + 13.0 + MS + 13.0 + MS
RX = x0 + (CW - ROWW) / 2
MY = y0 + 26.0

for i in range(3):                      # the test set, as a stack of groups
    rrect(RX + i * 3.2, MY + 6.0 + i * 3.2, 28.0, 22.0, 2.0, "#ffffff", RING)
grid(RX + 7.6, MY + 10.0 + 6.4, 4, 2, {2, 5}, 4.0)
arrow(RX + 36.0, MY + MS / 2, RX + 45.0, GREY, 1.2, 3.4)

WX = RX + 47.0
BXm = WX + MS + 13.0
for mx, kind in ((WX, "within"), (BXm, "between")):
    for r in range(8):
        for c in range(8):
            same = (r // 2) == (c // 2)
            if kind == "within":
                fill = GDARK if same else CELLG
            else:
                fill = "#ffffff" if same else BFILL
            A(f'<rect x="{mx + c * (MC + MG):.2f}" '
              f'y="{MY + r * (MC + MG):.2f}" width="{MC}" height="{MC}" '
              f'fill="{fill}" stroke="#ffffff" stroke-width="0.25"/>')
txt(WX + MS / 2, MY - 5.0,
    'A<tspan font-size="5.4" dy="1.6">within</tspan>', 7.6, GDARK,
    anchor="middle")
txt(BXm + MS / 2, MY - 5.0,
    'A<tspan font-size="5.4" dy="1.6">between</tspan>', 7.6, BLUETXT,
    anchor="middle")
txt((WX + MS + BXm) / 2, MY + MS / 2 + 3.0, "+", 10.0, INK, anchor="middle")

MID = x0 + CW / 2
txt(MID, MY + MS + 18.0,
    'AUC<tspan font-size="5.6" dy="1.7">pooled</tspan>'
    '<tspan dy="-1.7">&#160;=&#160;</tspan>'
    '<tspan font-style="italic">w</tspan>'
    '<tspan>&#160;A</tspan>'
    '<tspan font-size="5.6" dy="1.7">within</tspan>'
    '<tspan dy="-1.7">&#160;+&#160;(1&#160;&#8722;&#160;</tspan>'
    '<tspan font-style="italic">w</tspan>'
    '<tspan>)&#160;A</tspan>'
    '<tspan font-size="5.6" dy="1.7">between</tspan>',
    9.0, anchor="middle")

FY = MY + MS + 40.0                     # the fraction bars sit on this line


def frac(xc, num, den, half, size=7.4):
    A(f'<line x1="{xc - half:.2f}" y1="{FY}" x2="{xc + half:.2f}" y2="{FY}" '
      f'stroke="{INK}" stroke-width="0.7"/>')
    txt(xc, FY - 3.3, num, size, anchor="middle")
    txt(xc, FY + 8.8, den, size, anchor="middle")


txt(MID - 96.0, FY + 2.8, '<tspan font-style="italic">w</tspan>&#160;&#160;=', 9.0)
frac(MID - 52.0, '&#8721;<tspan font-size="5.2" dy="2.2">g</tspan>'
                 '<tspan font-size="7.4" font-style="italic" dy="-2.2">P</tspan>'
                 '<tspan font-size="5.2" dy="1.5">g</tspan>'
                 '<tspan font-size="7.4" font-style="italic" dy="-1.5">N</tspan>'
                 '<tspan font-size="5.2" dy="1.5">g</tspan>',
     '<tspan font-style="italic">P N</tspan>', 22)
txt(MID - 20.0, FY + 2.8, "=", 9.0, anchor="middle")
frac(MID - 1.0, str(NUM), str(DEN), 10)
txt(MID + 18.0, FY + 2.8, f"=&#160;{W:.2f}", 9.0)
txt(MID + 60.0, FY + 2.8, "(a schematic)", 6.8, GREY)

# ------------------------------------------------------------------ panel c
# The weight is a property of the test set.  Many thin groups put almost
# every pair across groups; fewer, fuller groups keep more of them inside.
x0, y0 = CX[0], CY[1]
letter(x0 + 2.3, y0 + 11.5, "c")

txt(x0 + 44.0, y0 + 24.0, "many groups, sparse", 7.2, INK, anchor="middle")
for i in range(4):                      # a deep stack of thin groups
    rrect(x0 + 16.0 + i * 3.4, y0 + 30.0 + i * 3.4, 56.0, 38.0, 2.5)
grid(x0 + 16.0 + 3 * 3.4 + 6.0, y0 + 30.0 + 3 * 3.4 + 6.0, 5, 4, {4, 11, 15},
     5.0)
rrect(x0 + 24.0, y0 + 90.0, 42.0, 15.0, 7.5, BFILL, "#ffffff", 0)
txt(x0 + 45.0, y0 + 100.3, 'low <tspan font-style="italic">w</tspan>', 7.4,
    BLUETXT, anchor="middle", weight="bold")

txt(x0 + 124.0, y0 + 44.0, "composition", 7.2, INK, anchor="middle")
txt(x0 + 124.0, y0 + 54.0,
    'changes <tspan font-style="italic">w</tspan>', 7.2, INK,
    anchor="middle")
arrow(x0 + 96.0, y0 + 64.0, x0 + 152.0)

txt(x0 + 202.0, y0 + 24.0, "fewer groups, dense", 7.2, INK, anchor="middle")
for i, gx in enumerate((x0 + 158.0, x0 + 206.0)):
    rrect(gx, y0 + 30.0, 42.0, 38.0, 2.5)
    grid(gx + 6.0, y0 + 36.0, 5, 4,
         {1, 4, 7, 12, 16, 18} if i == 0 else {0, 3, 6, 9, 13, 17}, 5.0)
rrect(x0 + 181.0, y0 + 90.0, 42.0, 15.0, 7.5, GFILL, "#ffffff", 0)
txt(x0 + 202.0, y0 + 100.3, 'larger <tspan font-style="italic">w</tspan>',
    7.4, GDARK, anchor="middle", weight="bold")

# ------------------------------------------------------------------ panel d
# What the weighting does to a comparison of two models: the two orderings
# can agree, agree by a compressed margin, or disagree.
x0, y0 = CX[1], CY[1]
letter(x0 + 2.3, y0 + 11.5, "d")

LX = x0 + 8.0                           # the model labels
G1 = x0 + 66.0                          # first baseline
G2 = x0 + 160.0                         # second baseline
BARW = 76.0
AY, BY = y0 + 44.0, y0 + 66.0
BARH = 11.0

txt(G1 + BARW / 2, y0 + 26.0, "pooled AUROC", 7.2, INK, anchor="middle")
txt(G2 + BARW / 2, y0 + 26.0, "screening utility", 7.2, INK, anchor="middle")

for yy, name, fill, f1, f2 in ((AY, "Model A", PINK, 0.80, 0.42),
                               (BY, "Model B", MINT, 0.54, 0.96)):
    rrect(LX, yy - 1.0, 46.0, BARH + 2.0, 5.0, fill, "#ffffff", 0)
    txt(LX + 23.0, yy + BARH / 2 + 3.0, name, 7.2, INK, anchor="middle",
        weight="bold")
    for bx, f in ((G1, f1), (G2, f2)):
        A(f'<line x1="{bx:.2f}" y1="{yy - 4.0:.2f}" x2="{bx:.2f}" '
          f'y2="{yy + BARH + 4.0:.2f}" stroke="{INK}" stroke-width="1.0"/>')
        A(f'<rect x="{bx:.2f}" y="{yy:.2f}" width="{BARW * f:.2f}" '
          f'height="{BARH}" fill="{fill}"/>')

AMID = (G1 + BARW + G2) / 2
A(f'<line x1="{AMID - 7.0:.2f}" y1="{y0 + 58.0}" x2="{AMID + 7.0:.2f}" '
  f'y2="{y0 + 58.0}" stroke="{INK}" stroke-width="1.1"/>')
for sgn in (-1, 1):
    tipx = AMID + sgn * 7.0
    A(f'<path d="M {tipx:.2f} {y0 + 58.0} '
      f'L {tipx - sgn * 3.6:.2f} {y0 + 55.6} '
      f'L {tipx - sgn * 3.6:.2f} {y0 + 60.4} Z" fill="{INK}"/>')

rrect(x0 + 44.0, y0 + 90.0, 160.0, 16.0, 4.0, GFILL, GEDGE, 1.0)
txt(x0 + 124.0, y0 + 101.0,
    "concordant&#160;&#183;&#160;compressed&#160;&#183;&#160;inverted", 7.4,
    INK, anchor="middle", weight="bold")

A('</g></svg>')
open("scheme.svg", "w").write("\n".join(o))
print("scheme.svg written; w = %d/%d = %.4f" % (NUM, DEN, W))
