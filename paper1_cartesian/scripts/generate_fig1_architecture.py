"""Generate Fig 1: Architecture diagram for Paper 1 as SVG + PNG."""

import math
import os
from pathlib import Path

ROOT = Path(os.environ.get("PAPER1_ROOT", Path(__file__).resolve().parent.parent))
OUT = ROOT / "results" / "paper1_figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2B5EA7"
GREY = "#E0E0E0"
DGREY = "#888888"
RED = "#D94F30"
BLACK = "#000000"
WHITE = "#FFFFFF"
LBLUE = "#CFDFF2"
LRED = "#F5E0DB"
FONT = "serif"

els = []


def mdef(id_, col, sz=7):
    return (f'<marker id="{id_}" markerWidth="{sz}" markerHeight="{sz}" '
            f'refX="{sz-1}" refY="{sz/2}" orient="auto" markerUnits="strokeWidth">'
            f'<path d="M0,0.5 L0,{sz-0.5} L{sz-0.5},{sz/2} Z" fill="{col}"/></marker>')


def t(x, y, s, sz=9, c=BLACK, a="middle", w="normal", st="normal"):
    els.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{sz}" '
               f'fill="{c}" text-anchor="{a}" font-weight="{w}" font-style="{st}">{s}</text>')


def ln(x1, y1, x2, y2, c=BLACK, w=1.2, d="", m=""):
    dd = f' stroke-dasharray="{d}"' if d else ""
    mm = f' marker-end="url(#{m})"' if m else ""
    els.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
               f'stroke="{c}" stroke-width="{w}"{dd}{mm}/>')


def rc(x, y, w, h, f=WHITE, s=BLACK, sw=1, rx=0):
    rr = f' rx="{rx}" ry="{rx}"' if rx else ""
    els.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
               f'fill="{f}" stroke="{s}" stroke-width="{sw}"{rr}/>')


def pa(d, f="none", s=BLACK, sw=1.2, da="", m=""):
    dd = f' stroke-dasharray="{da}"' if da else ""
    mm = f' marker-end="url(#{m})"' if m else ""
    els.append(f'<path d="{d}" fill="{f}" stroke="{s}" stroke-width="{sw}"{dd}{mm}/>')


def pg(pts, f="none", s=BLACK, sw=0.8):
    p = " ".join(f"{x},{y}" for x, y in pts)
    els.append(f'<polygon points="{p}" fill="{f}" stroke="{s}" stroke-width="{sw}"/>')


def mat(x, y, sz, f=WHITE, s=BLACK, sw=1, n=3):
    rc(x, y, sz, sz, f=f, s=s, sw=sw)
    for i in range(1, n):
        ln(x, y+i*sz/n, x+sz, y+i*sz/n, c=s, w=0.35)
        ln(x+i*sz/n, y, x+i*sz/n, y+sz, c=s, w=0.35)


def iso(x, y, w, h, dx, dy, fl=GREY, s=BLACK, sw=0.7):
    pg([(x, y+h), (x, y), (x+dx, y+dy), (x+dx, y+dy+h)], f=fl, s=s, sw=sw)


def vol3d(cx, cy, bw, bh, bd):
    fx, fy = cx-bw/2, cy-bh/2
    dx, dy = bd*0.5, -bd*0.35
    pg([(fx+bw, fy), (fx+bw+dx, fy+dy), (fx+bw+dx, fy+bh+dy), (fx+bw, fy+bh)],
       f="#B8C8DC", s=BLACK, sw=1)
    pg([(fx, fy), (fx+dx, fy+dy), (fx+bw+dx, fy+dy), (fx+bw, fy)],
       f=LBLUE, s=BLACK, sw=1)
    rc(fx, fy, bw, bh, f=GREY, s=BLACK, sw=1)


# ═════════════════════════════════════════════════════════════════════════════
W_TOT, H_TOT = 1240, 550
markers = [mdef("ab", BLACK), mdef("au", BLUE), mdef("ar", RED), mdef("ag", DGREY)]

# ─────────────────────────────────────────────────────────────────────────────
# PANEL (a)
# ─────────────────────────────────────────────────────────────────────────────
AX = 15

t(AX+18, 30, "(a)", sz=14, w="bold")
t(AX+110, 30, "Forward model", sz=11, st="italic")

# Input
ln(AX+35, 230, AX+90, 212, w=1.6, m="ab")
t(AX+60, 195, "E₀ at θᵢ", sz=9.5)
t(AX+60, 264, "tilted plane wave", sz=7, c=DGREY)

# Volume slices
NS = 5; SH = 140; SW_ = 9; SG = 38; SX0 = AX+110; SY0 = 140; DX = 15; DY = -9
t(SX0+NS*SG/2+DX/2, SY0-25, "Volume V", sz=11, w="bold")

for i in range(NS):
    sx = SX0 + i*SG
    iso(sx, SY0, SW_, SH, DX, DY)
    t(sx+DX/2+SW_/2, SY0+SH+18, "Δn·Δz", sz=6, c=DGREY)
    if i < NS-1:
        mx = sx + SW_ + (SG-SW_)/2 + DX/2
        my = SY0 + SH/2 - 5
        ln(mx-3, my-5, mx+5, my-12, c=DGREY, w=0.5)
        ln(mx-3, my-5, mx+5, my+2, c=DGREY, w=0.5)
        t(mx+1, my+14, "ASM", sz=5.5, c=DGREY)

t(SX0+NS*SG/2, SY0+SH+36, "Nz slices", sz=7.5, c=DGREY, st="italic")

# Output
ve = SX0 + (NS-1)*SG + SW_ + DX + 8
my_ = SY0 + SH/2
GX = ve+25; GY = SY0+30; GS = 55; NG = 5
ln(ve, my_, GX-4, my_, w=1.3, m="ab")

for gi in range(NG):
    for gj in range(NG):
        cs = GS/NG
        v = abs(math.sin((gi+.3)*1.5)*math.cos((gj+.7)*1.3))
        gv = int(255-v*200)
        rc(GX+gi*cs, GY+gj*cs, cs, cs, f=f"rgb({gv},{gv},{gv})", s=BLACK, sw=0.25)

t(GX+GS/2, GY-10, "|E(x,y)|²", sz=9.5)

MX = GX+GS+38; MY = GY+8; MS = 40
ln(GX+GS+6, GY+GS/2, MX-4, GY+GS/2, w=1.3, m="ab")
mat(MX, MY, MS, n=4)
t(MX+MS/2, MY-10, "Wᵢ read", sz=9.5)

# Brace
BY = SY0+SH+56; BX0 = AX+35; BX1 = MX+MS
ln(BX0, BY, BX1, BY, c=DGREY, w=0.7)
ln(BX0, BY-4, BX0, BY+4, c=DGREY, w=0.7)
ln(BX1, BY-4, BX1, BY+4, c=DGREY, w=0.7)
t((BX0+BX1)/2, BY+17, "fBPM(V, θᵢ)", sz=9, c=DGREY, st="italic")

# ─────────────────────────────────────────────────────────────────────────────
# DIVIDER
# ─────────────────────────────────────────────────────────────────────────────
DIV = 530
ln(DIV, 48, DIV, H_TOT-15, c="#C0C0C0", w=0.7, d="6,4")

# ─────────────────────────────────────────────────────────────────────────────
# PANEL (b) — Reorganised layout:
#   Volume at bottom-left, read matrices in a column above-right,
#   intended matrices to the right of reads, loss node, gradient loop back.
# ─────────────────────────────────────────────────────────────────────────────
PB = 555

t(PB+5, 30, "(b)", sz=14, w="bold")
t(PB+42, 30, "Continual update loop", sz=11, st="italic", a="start")

# Volume block (bottom-left area of panel B)
VCX, VCY = PB+105, 355
VBW, VBH, VBD = 95, 65, 28
vol3d(VCX, VCY, VBW, VBH, VBD)
t(VCX, VCY+5, "V", sz=14, w="bold")

# Read + Intended matrices — 4 rows, right side of panel
n = 4
labs = ["W₁", "W₂", "W₃", "W₄"]
cs = [RED, BLUE, RED, RED]
fs = [LRED, LBLUE, LRED, LRED]
angs = ["−7.5°", "−2.5°", "+2.5°", "+7.5°"]
mks = ["ar", "au", "ar", "ar"]

ROW_X = PB + 230  # x of read column
ROW_Y0 = 65       # first row y
ROW_SP = 73        # row spacing
RS_ = 30           # matrix size
INT_X = PB + 370   # x of intended column
IS_ = 28

# Column headers
t(ROW_X + RS_/2, ROW_Y0 - 18, "read", sz=8, c=DGREY, st="italic")
t(INT_X + IS_/2, ROW_Y0 - 18, "intended", sz=8, c=DGREY, st="italic")

for i in range(n):
    ry = ROW_Y0 + i * ROW_SP
    co = cs[i]
    mk = mks[i]
    lw = 1.6 if i == 1 else 0.9
    fi = fs[i]

    # Arrow from volume to read matrix
    vx = VCX + VBD*0.25 + VBW/2  # right edge of volume top
    vy = VCY - VBH/2 - 3
    rx_c = ROW_X + RS_/2
    ry_b = ry + RS_ + 3

    # Curve from volume top-right up to the read matrix
    pa(f"M {vx},{vy} C {vx+20},{vy-40} {rx_c-30},{ry_b+30} {rx_c},{ry_b}",
       s=co, sw=lw, m=mk)

    # Angle label on the arrow curve
    alx = (vx + rx_c) / 2 - 15
    aly = (vy + ry_b) / 2
    t(alx, aly, angs[i], sz=6.5, c=co)

    # Read matrix
    mat(ROW_X, ry, RS_, f=fi, s=co, sw=lw, n=3)
    t(ROW_X - 6, ry + RS_/2 + 4, f"{labs[i]}", sz=8, c=co, a="end", w="bold" if i == 1 else "normal")

    # Intended matrix
    mat(INT_X, ry + (RS_-IS_)/2, IS_, f=fi, s=co, sw=lw, n=3)
    t(INT_X + IS_ + 6, ry + RS_/2 + 4, f"{labs[i]}*", sz=8, c=co, a="start",
      w="bold" if i == 1 else "normal")

    # Horizontal comparison arrow (dashed)
    ax1 = ROW_X + RS_ + 5
    ax2 = INT_X - 5
    ay = ry + RS_/2
    ln(ax1, ay, ax2, ay, c=co, w=lw, d="4,3")

    # Loss label
    lmx = (ax1 + ax2) / 2
    if i == 1:
        t(lmx, ay - 7, "‖·‖²", sz=7.5, c=BLUE, w="bold")
        t(lmx, ay + 11, "update", sz=6.5, c=BLUE, st="italic")
    elif i == 0:
        # Group preservation label once above first row
        pass

# Single "preserve" label for the red arrows
plab_x = (ROW_X + RS_ + INT_X) / 2
t(plab_x, ROW_Y0 + 0*ROW_SP + RS_/2 - 7, "β‖·‖²", sz=7, c=RED)
t(plab_x, ROW_Y0 + 0*ROW_SP + RS_/2 + 10, "preserve", sz=6.5, c=RED, st="italic")

# ── Loss node (below the intended column) ──
LX = INT_X - 15
LY_ = ROW_Y0 + 3*ROW_SP + RS_ + 25
LW_, LH_ = 70, 28
rc(LX, LY_, LW_, LH_, f="#F5F5F5", s=BLACK, sw=1.2, rx=5)
t(LX+LW_/2, LY_+LH_/2+4, "Lupdate", sz=9.5, w="bold")

# Bracket on right side of intended column → loss node
brace_x = INT_X + IS_ + 18
brace_top = ROW_Y0 + RS_/2
brace_bot = ROW_Y0 + 3*ROW_SP + RS_/2
pa(f"M {brace_x},{brace_top} L {brace_x},{brace_bot}",
   s=DGREY, sw=0.7)
ln(brace_x-4, brace_top, brace_x, brace_top, c=DGREY, w=0.7)
ln(brace_x-4, brace_bot, brace_x, brace_bot, c=DGREY, w=0.7)
# Arrow from bracket to loss
brace_mid_y = (brace_top + brace_bot) / 2
pa(f"M {brace_x},{brace_mid_y} C {brace_x+25},{brace_mid_y} "
   f"{LX+LW_/2+20},{LY_-15} {LX+LW_/2},{LY_-2}",
   s=BLACK, sw=1.0, m="ab")

# ── Gradient: loss → volume (curved path below and left) ──
pa(f"M {LX},{LY_+LH_/2} "
   f"C {LX-80},{LY_+LH_/2+30} {VCX-10},{VCY+VBH/2+40} {VCX},{VCY+VBH/2+5}",
   s=BLUE, sw=1.8, m="au")

t(VCX-10, VCY+VBH/2+50, "∇V L → Adam", sz=9.5, c=BLUE, st="italic")

# ── Round trigger (bottom-left) ──
TX, TY = PB+5, LY_ + 10
TW_, TH_ = 130, 42
rc(TX, TY, TW_, TH_, f=WHITE, s=BLUE, sw=1.2, rx=5)
t(TX+TW_/2, TY+16, "Round r:", sz=8, w="bold")
t(TX+TW_/2, TY+33, "update k entries in W₂*", sz=7.5, c=BLUE)

# Arrow from trigger to W2 intended
w2_int_y = ROW_Y0 + 1*ROW_SP + (RS_-IS_)/2 + IS_
pa(f"M {TX+TW_},{TY+TH_/2-8} "
   f"C {INT_X-15},{TY-5} {INT_X+IS_/2-20},{w2_int_y+30} {INT_X+IS_/2},{w2_int_y+4}",
   s=BLUE, sw=1.0, da="5,3", m="au")

# ── Legend ──
LGY = H_TOT - 20
rc(PB+80, LGY-7, 13, 13, f=LBLUE, s=BLUE, sw=1.2)
t(PB+100, LGY+5, "= active (update target)", sz=7, c=DGREY, a="start")
rc(PB+280, LGY-7, 13, 13, f=LRED, s=RED, sw=1.0)
t(PB+300, LGY+5, "= passive (preservation)", sz=7, c=DGREY, a="start")


# ═════════════════════════════════════════════════════════════════════════════
defs = "\n    ".join(markers)
body = "\n  ".join(els)
svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W_TOT} {H_TOT}" width="{W_TOT}" height="{H_TOT}">
  <defs>
    {defs}
  </defs>
  <rect width="{W_TOT}" height="{H_TOT}" fill="{WHITE}"/>
  {body}
</svg>"""

p = OUT / "fig1_architecture.svg"
p.write_text(svg)
print(f"Saved {p}")

try:
    import cairosvg
    png = OUT / "fig1_architecture.png"
    cairosvg.svg2png(url=str(p), write_to=str(png), dpi=300)
    print(f"Saved {png}")
except Exception as e:
    print(f"PNG failed: {e}")
