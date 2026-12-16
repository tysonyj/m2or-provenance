"""Figure 1's schematic strip (panels a and b), drawn as SVG.

Every number the strip prints is computed from TOY below, so a reader who
counts the circles rebuilds it:  sum_g P_g N_g = 2*3 + 1*4 + 3*2 = 16,
P*N = 6*9 = 54, w = 16/54 = 0.296.  Nothing here is measured.
"""
TOY = [(2, 3), (1, 4), (3, 2)]
NUM = sum(p * n for p, n in TOY)
DEN = sum(p for p, _ in TOY) * sum(n for _, n in TOY)
W = NUM / DEN

DBLUE, LBLUE, RED = "#1f4e79", "#6fa8dc", "#cc4125"
BLUETXT, GREY, RING = "#2f6ea8", "#6f6f6f", "#9aa3ab"
FONT = "DejaVu Sans, Verdana, sans-serif"

PW, PH = 510.5, 136.0            # points; 510.5 pt = 7.09 in, the text width
# Panel a's letter is set on the same vertical line as panel c's below it, so
# that the schematic and the data row share one left edge (place_letters in
# nc_figures.py puts c at 33.3 pt).
AX = 31.0                        # panel a is shifted right by this much
ROWS = (34.0, 68.0, 102.0)       # the three group rows
X0, DX, R = 33.0 + AX, 22.0, 4.0  # first circle, spacing, radius
PROD_X = 152.0 + AX              # the P_g N_g column
BX0, BX1, BY, BH = 236.0, 497.0, 86.0, 15.0   # the weight bar

o = []
A = o.append
A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{PW}pt" height="{PH}pt" '
  f'viewBox="0 0 {PW} {PH}">')
A(f'<rect width="{PW}" height="{PH}" fill="#ffffff"/>')
A(f'<g font-family="{FONT}">')

def txt(x, y, s, size=7.0, fill="#1a1a1a", anchor="start", style="normal",
        weight="normal"):
    A(f'<text xml:space="preserve" x="{x:.2f}" y="{y:.2f}" '
      f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
      f'font-style="{style}" font-weight="{weight}">{s}</text>')

def circle(x, y, filled):
    if filled:
        A(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{R}" fill="{DBLUE}"/>')
    else:
        A(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{R}" fill="#ffffff" '
          f'stroke="{RING}" stroke-width="1.1"/>')

def arc(p, q, colour, lift):
    """A quadratic arc between two circle centres, clearing both by the radius."""
    (x1, y1), (x2, y2) = p, q
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 + lift
    import math
    # start and end on the circles' edges, not their centres
    def edge(xa, ya):
        dx, dy = cx - xa, cy - ya
        n = math.hypot(dx, dy)
        return xa + dx / n * (R + 1.6), ya + dy / n * (R + 1.6)
    sx, sy = edge(x1, y1)
    ex, ey = edge(x2, y2)
    A(f'<path d="M {sx:.2f} {sy:.2f} Q {cx:.2f} {cy:.2f} {ex:.2f} {ey:.2f}" '
      f'fill="none" stroke="{colour}" stroke-width="1.6" '
      f'stroke-linecap="round"/>')

# ---------------------------------------------------------------- panel a
txt(2.3 + AX, 11.5, "a", 10, "#000000", weight="bold")
pos = {}
for g, ((P, N), y) in enumerate(zip(TOY, ROWS)):
    txt(16 + AX, y + 2.7, f'<tspan font-style="italic">g</tspan>'
                     f'<tspan font-size="5.4" dy="1.6">{g + 1}</tspan>', 8.4)
    for i in range(P + N):
        x = X0 + i * DX
        circle(x, y, i < P)
        pos[(g, i)] = (x, y)
    txt(PROD_X, y + 2.6, f"{P} &#215; {N}", 7.4, GREY)
txt(PROD_X, 17.5, '<tspan font-style="italic">P</tspan>'
                  '<tspan font-size="5.2" dy="1.5">g</tspan>'
                  '<tspan font-style="italic" dy="-1.5">N</tspan>'
                  '<tspan font-size="5.2" dy="1.5">g</tspan>', 7.2, GREY)

# one pair of each kind, both drawn in the open space between rows
arc(pos[(0, 0)], pos[(0, 3)], RED, -15.0)      # within g1
arc(pos[(1, 0)], pos[(2, 3)], LBLUE, 7.0)      # between g2 and g3
txt(33 + AX, 12.0, "within-group pair", 7.0, RED)
txt(126 + AX, 88.0, "between-group pair", 7.0, BLUETXT)

# key
circle(33 + AX, 126.0, True)
txt(41 + AX, 128.6, "positive", 7.0)
circle(92 + AX, 126.0, False)
txt(100 + AX, 128.6, "negative", 7.0)

# ---------------------------------------------------------------- panel b
txt(232, 11.5, "b", 10, "#000000", weight="bold")
MID = (BX0 + BX1) / 2
txt(MID, 29.0, 'AUC<tspan font-size="5.6" dy="1.7">pooled</tspan>'
               '<tspan dy="-1.7">&#160;=&#160;</tspan>'
               '<tspan font-style="italic">w</tspan>'
               '<tspan>&#160;AUC</tspan>'
               '<tspan font-size="5.6" dy="1.7">within</tspan>'
               '<tspan dy="-1.7">&#160;+&#160;(1&#160;&#8722;&#160;</tspan>'
               '<tspan font-style="italic">w</tspan>'
               '<tspan>)&#160;AUC</tspan>'
               '<tspan font-size="5.6" dy="1.7">between</tspan>',
    9.3, anchor="middle")

# w = (sum P_g N_g) / (P N) = 16 / 54 = 0.30, set as stacked fractions
FY = 60.0                      # the fraction bars sit on this line
def frac(xc, num, den, half, nsize=7.6, dsize=7.6):
    A(f'<line x1="{xc - half:.2f}" y1="{FY}" x2="{xc + half:.2f}" y2="{FY}" '
      f'stroke="#1a1a1a" stroke-width="0.7"/>')
    txt(xc, FY - 3.4, num, nsize, anchor="middle")
    txt(xc, FY + 9.0, den, dsize, anchor="middle")

txt(MID - 101, FY + 2.8, '<tspan font-style="italic">w</tspan>&#160;&#160;=', 9.0)
frac(MID - 56, '&#8721;<tspan font-size="5.2" dy="2.2">g</tspan>'
                '<tspan font-size="7.6" font-style="italic" dy="-2.2">P</tspan>'
                '<tspan font-size="5.2" dy="1.5">g</tspan>'
                '<tspan font-size="7.6" font-style="italic" dy="-1.5">N</tspan>'
                '<tspan font-size="5.2" dy="1.5">g</tspan>',
     '<tspan font-style="italic">P N</tspan>', 22)
txt(MID - 23, FY + 2.8, "=", 9.0, anchor="middle")
frac(MID - 3, str(NUM), str(DEN), 10)
txt(MID + 16, FY + 2.8, f"=&#160;{W:.2f}", 9.0)

# the weight bar
A(f'<rect x="{BX0}" y="{BY}" width="{BX1 - BX0}" height="{BH}" fill="{LBLUE}" '
  f'fill-opacity="0.45"/>')
A(f'<rect x="{BX0}" y="{BY}" width="{(BX1 - BX0) * W:.2f}" height="{BH}" '
  f'fill="{RED}"/>')
txt(BX0 + (BX1 - BX0) * W / 2, BY + BH / 2 + 2.6,
    '<tspan font-style="italic">w</tspan>', 7.6, "#ffffff", anchor="middle")
txt(BX0 + (BX1 - BX0) * (W + 1) / 2, BY + BH / 2 + 2.6,
    '1 &#8722; <tspan font-style="italic">w</tspan>', 7.6, "#1a1a1a",
    anchor="middle")
txt(BX0, BY + BH + 10.0, "within-group pairs", 7.0, RED)
txt(BX1, BY + BH + 10.0, "between-group pairs", 7.0, BLUETXT, anchor="end")
txt(MID, BY + BH + 24.0,
    f"A schematic; the measured weights are in&#160;c and&#160;d.", 6.8, GREY,
    anchor="middle")

A('</g></svg>')
open("scheme.svg", "w").write("\n".join(o))
print("scheme.svg written; w = %d/%d = %.4f" % (NUM, DEN, W))
