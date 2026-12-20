#!/usr/bin/env python3
"""Regenerate Figure 1 with vector ink, embedded TrueType text and no bitmap assets.

Run python experiments/draw_overview.py on macOS.
Uses Matplotlib, NumPy, Chalkboard SE when available, and the fontTools
dependency (to select the regular/bold faces of an Apple .ttc collection).
Use --root /path/to/a/copy for an isolated build. All lengths are points.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import re

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import RendererPdf
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.path import Path as Ink
from matplotlib.patches import PathPatch
from matplotlib.transforms import Bbox
from fontTools.ttLib import TTCollection

DARK, BLUE, RED = "#182838", "#185895", "#A32B4B"
TEAL, GOLD, PLUM = "#076A60", "#885015", "#762641"
LIGHT = "#A9BBCA"
W, H = 1512, 820
NAME = "fig_whiteboard_sketchnote"


def chalk_faces(folder):
    """Select by PostScript face name, not TTC face 0 (Light on this Mac)."""
    try:
        path = Path(findfont("Chalkboard SE", fallback_to_default=False))
    except ValueError:
        return [findfont(FontProperties(family="DejaVu Sans", weight=w))
                for w in ("normal", "bold")]
    if path.suffix.lower() != ".ttc":
        return [findfont(FontProperties(family="Chalkboard SE", weight=w),
                         fallback_to_default=False) for w in ("normal", "bold")]
    collection = TTCollection(str(path), recalcTimestamp=False)
    faces = []
    for style in ("Regular", "Bold"):
        face = next(f for f in collection.fonts
                    if f["name"].getDebugName(6) == "ChalkboardSE-" + style)
        dst = folder / (style + ".ttf")
        for tag in ("feat", "morx"):  # Mac layout tables unused by the PDF backend
            if tag in face:
                del face[tag]
        face.save(str(dst))
        faces.append(str(dst))
    collection.close()
    return faces


class Board:
    def __init__(self, fonts):
        self.fig = Figure(figsize=(W / 72, H / 72), dpi=72, facecolor="#FFFFFF")
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()
        self.fonts = fonts
        self.rng = np.random.default_rng(7419)
        self.labels, self.edges, self.boxes = [], [], []
        self.pdf = RendererPdf(None, 72, H, W)
        self.agg = self.fig.canvas.get_renderer()

    def label(self, x, y, s, size=23, color=DARK, bold=False, width=None, angle=0):
        font = FontProperties(fname=self.fonts[int(bold)], size=size)
        t = self.ax.text(x, y, s, ha="center", va="center", color=color,
                         fontproperties=font, rotation=angle, zorder=6)
        if width:
            for _ in range(3):
                span = max(t.get_window_extent(r).width for r in (self.agg, self.pdf))
                if span <= width + .05:
                    break
                t.set_fontsize(t.get_fontsize() * width / span * .996)
        self.labels.append(t)

    def path(self, p, color, lw=2, dash=None, fill="none", z=3):
        art = PathPatch(p, linewidth=lw, edgecolor=color, facecolor=fill,
                        capstyle="round", joinstyle="round", zorder=z,
                        linestyle=(0, dash) if dash else "solid", clip_on=False)
        self.ax.add_patch(art)
        if lw:
            self.edges.append((p, lw))
        return art

    def line(self, pts, color=DARK, lw=2, dash=None):
        self.path(Ink(pts), color, lw, dash)

    def stroke(self, start, end, color=DARK, lw=2, wobble=1.6, double=True):
        a, b = np.asarray(start, float), np.asarray(end, float)
        n = np.array([a[1]-b[1], b[0]-a[0]]) / np.linalg.norm(b-a)
        for i in range(1 + int(double)):
            eps = self.rng.uniform(-1, 1, 4) * wobble
            pts = [a, .68*a+.32*b, .29*a+.71*b, b] + np.outer(eps*[.24, 1, 1, .24], n)
            self.path(Ink(pts, [1, 4, 4, 4]), color, lw*(.53 if i else 1))

    def tip(self, end, direction, color=DARK, lw=2.2, length=14):
        v = np.asarray(direction, float)
        v /= np.linalg.norm(v)
        n = np.array([-v[1], v[0]])
        for sign in (1, -1):
            self.stroke(end, end - length*(v + sign*.46*n), color, lw, 1.15)

    def arrow(self, a, b, color=DARK, lw=2.2, length=14):
        self.stroke(a, b, color, lw, 1.1)
        self.tip(b, np.subtract(b, a), color, lw, length)

    def card(self, x, y, w, h, color, bg, r=16):
        self.boxes.append(Bbox.from_bounds(x, y, w, h))
        for i in (0, 1):
            corners = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], float)
            corners += self.rng.uniform(-1, 1, (4, 2)) * (1.6 if i else .65)
            pts, codes = [corners[0]+[r, 0]], [1]
            for j, v in enumerate(np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])):
                n = np.array([-v[1], v[0]])
                c = corners[(j+1) % 4]
                a, b = pts[-1], c-r*v
                j1, j2 = self.rng.uniform(-1, 1, 2) * (3.4 if w > 100 else 1.1)
                pts.extend([a*.7+b*.3+n*j1, a*.29+b*.71+n*j2, b, c, c+r*n])
                codes.extend([4, 4, 4, 3, 3])
            pts.append(pts[0])
            codes.append(79)
            self.path(Ink(pts, codes), color, 1.25 if i else 2.45,
                      fill="none" if i else bg, z=1+i*.1)

    def bar(self, x, base, w, h):
        """Diagonal hatching clipped analytically to the exact bar rectangle."""
        a, b = x-w/2, base-h
        self.path(Ink([(a,base), (a,b), (a+w,b), (a+w,base), (a,base)]),
                  RED, min(1.9, h/3), fill="#FFE1E8")
        for u in np.arange(3., w+h, 7.5):
            lo, hi = max(0., u-w), min(h, u)
            self.stroke((a+u-lo, base-lo), (a+u-hi, base-hi),
                        RED, 1.25, .34, False)

    def check(self):
        # Both PDF and Agg metrics, unioned in display points. A label may be
        # INSIDE a card. Neither contour nor any plotted path may touch it.
        self.fig.canvas.draw()
        errors, boxes = [], []
        for t in self.labels:
            bb = Bbox.union([t.get_window_extent(r) for r in (self.pdf, self.agg)])
            boxes.append((t.get_text(), bb))
        for (s, a), (t, b) in combinations(boxes, 2):
            if a.padded(1.5).overlaps(b.padded(1.5)):
                errors.append(f"text / text: {s} <> {t}")
        for a, b in combinations(self.boxes, 2):
            if a.padded(3).overlaps(b.padded(3)):
                errors.append(f"cards: {a} <> {b}")
        ink = []
        for path, lw in self.edges:
            p = self.ax.transData.transform_path(path)
            extent = p.get_extents().padded(lw/2)
            ink.append(extent)
            for s, bb in boxes:
                if extent.overlaps(bb.padded(2)) and p.intersects_bbox(
                        bb.padded(1.8 + lw/2), filled=False):
                    errors.append(f"text / stroke: {s} near {path.vertices[0]}")
        if errors:
            raise RuntimeError("\n".join(sorted(set(errors))))
        crop = Bbox.union(ink + [b for _, b in boxes]).padded(8)
        print(f"{len(boxes)} labels, {len(self.boxes)} cards and {len(ink)} strokes"
              f" checked. Smallest label: {min(t.get_fontsize() for t in self.labels):.1f} pt"
              f" ({432/crop.width*min(t.get_fontsize() for t in self.labels):.2f} pt at 6 in).")
        return crop.transformed(self.fig.dpi_scale_trans.inverted())


def geometry(b):
    t = b.label
    t(247, 28, "1. Why Symmetric Steps Decay", 28, PLUM, True, 461)
    x, y, r = 82, 349, 226
    b.arrow((x-15, y), (464, y), DARK, 1.9)
    b.arrow((x, y+12), (x, 72), DARK, 1.9)
    phi = np.linspace(0, np.pi/2, 128)
    b.line(np.c_[x+r*np.cos(phi), y-r*np.sin(phi)], "#738298", 1.85, (3.1, 3.6))
    b.arrow((x,y), (x+r,y), DARK, 4.4, 17)
    b.stroke((x+r,y-7), (x+r,y+8), DARK, 2)
    # The dashed locus is the unit circle. The bowed arrow links its endpoints.
    for k in (0., 3.):
        v = [(x+r, y-5), (x+r+5+k, y-166), (x+164, y-r-4-k), (x+4, y-r)]
        b.path(Ink(v, [1,4,4,4]), BLUE, 4.3 if not k else 1.8)
    b.tip((x+4, y-r), (-1, .016), BLUE, 4.1, 19)
    b.arrow((x,y), (x+r/2,y-r/2), RED, 4, 17)
    t(31, 229, r"New address B  $(\hat{k}_t)$", 22.5, angle=90)
    t(255, 389, r"Old address A  $(\hat{k}_{t-1})$", 23)
    t(157, 93, r"$(0,1)^\top$", 25, BLUE)
    t(399, 320, r"$S_0=(1,0)^\top$", 23, DARK, width=137)
    t(362, 95, "Quarter-turn rotation", 22, BLUE, True, 231)
    t(375, 133, r"$R_t\in\mathrm{SO}(d_k)$", 25, BLUE)
    t(390, 171, "100% of the value", 20.5, BLUE, width=178)
    t(150, 178, r"$45^\circ$", 23, RED, True, 108)
    t(156, 213, r"$(1/2,1/2)^\top$", 23.5, RED, width=119)
    t(228, 286, "PSD projection", 21.5, RED, True, 126)
    t(216, 321, r"$\leq 1/4$ at B (energy)", 19.5, RED, width=163)
    b.card(12, 427, 468, 377, PLUM, "#FFF6F7")
    t(246, 463, "Multi-Hop Decay & Oriented Swap Wall", 23, PLUM, True, 437)
    t(291, 519, "Local PSD steps lose", 23, PLUM)
    t(291, 556, r"$\geq 75\%$ of target energy per hop", 22, RED, True, 305)
    for i, (xp, s) in enumerate(zip([76,187,296,413],
            (r"Hop 0: $1$", r"Hop 1: $1/4$", r"Hop 2: $1/16$", r"Hop $h$: $4^{-h}$"))):
        b.bar(xp, 656, 55, 142 * 4.**(-i))
        t(xp, 680, s, 20, DARK, width=102)
    t(356, 630, r"$\cdots$", 25, PLUM)
    b.stroke((33,656), (460,656), PLUM, 1.9, .6)
    b.stroke((38,713), (453,713), "#D7A9B6", 1.5)
    t(246, 740, r"Oriented swap  $(X,Y)\mapsto(-Y,X)$", 22, PLUM, True)
    t(246, 777, r"Reflection $(\beta_t=2)$: NMSE $\geq 1$    CDA: $0$", 22, DARK, width=434)


def method(b):
    t = b.label
    t(750, 28, "2. Cayley Delta Attention (CDA)", 28, GOLD, True, 464)
    b.card(517, 73, 466, 328, GOLD, "#FFFAED")
    t(750, 109, r"Damped Two-Key Plane  $(\tau=2^{-3.5})$", 24, GOLD, True, 438)
    x0, y0, dx, dy, tau = 545, 340, 960., 8.2, 2**(-3.5)
    b.arrow((x0,y0), (x0,151), DARK, 1.8, 12)
    b.arrow((x0,y0), (743,y0), DARK, 1.8, 12)
    for damp, col, dash in [(False,RED,(2.2,2.7)), (True,BLUE,None)]:
        d = np.linspace(0 if damp else dy/(y0-155), .192, 180)
        norm = 1/np.sqrt(d*d + (tau*tau if damp else 0.))
        b.line(np.c_[x0+dx*d, y0-dy*norm], col, 3.1 if damp else 2.65, dash)
    cap = y0-dy/tau
    b.line([(x0,cap),(735,cap)], "#7796AD", 1.6, (3,3))
    t(670, 174, r"$1/\delta_\perp\to\infty$", 24, RED)
    t(677, 224, r"$1/\tau\approx 11.31$", 22, BLUE)
    t(610, 318, r"$1/\sqrt{\tau^2+\delta_\perp^2}$", 20, BLUE)
    t(641, 369, r"$\delta_\perp=\|p_t\|_2$", 24)
    t(858, 165, r"$p_t=\hat{k}_{t-1}-\rho_t\hat{k}_t$", 24.5, width=211)
    t(858, 224, r"$u_t=\dfrac{p_t}{\sqrt{\tau^2+\|p_t\|_2^2}}$", 25.5, BLUE, width=218)
    t(858, 289, "Single-key Jacobian", 21.5, BLUE, True, 214)
    t(858, 322, r"$\leq 1/\tau\approx 11.31$", 23.5, BLUE)
    t(858, 368, "BF16, 0 extra K maps", 20.5, GOLD, width=218)
    b.arrow((750,412), (750,448), BLUE, 2.9, 13)
    b.card(517, 459, 466, 345, BLUE, "#F1F7FE")
    t(750, 494, r"Three-Scalar Midpoint Step  $(\gamma_t,\beta_t,m_t)$", 23, BLUE, True, 433)
    t(750, 550, r"$(I+G_t)S_t=(I-G_t)\gamma_t S_{t-1}+2r_t\hat{k}_t v_t^\top$", 25, width=434)
    t(750, 596, r"$G_t=r_t\hat{k}_t\hat{k}_t^\top + m_t(\hat{k}_t u_t^\top-u_t\hat{k}_t^\top)$", 25, width=427)
    t(750, 636, r"$r_t=\beta_t/(2-\beta_t)$", 22, BLUE)
    b.stroke((542,666), (959,666), "#98B1CA", 1.6)
    t(750, 698, "Exact Rotation-Delta Factorization", 23, BLUE, True, 430)
    t(750, 742, r"$Q_t=R_t(I-b_t n_{-,t}n_{-,t}^\top),\quad R_t\in\mathrm{SO}(d_k)$", 25, width=438)
    t(750, 778, r"Tilted delta step   $\longrightarrow$   state rotation", 21, BLUE)


def scan(b):
    t = b.label
    t(1259, 28, r"3. Shared $(C{+}1)$-Key Chunk Scan", 28, TEAL, True, 480)
    for x, i, col, bg in [(1068,0,DARK,"#FFFFFF"), (1174,1,GOLD,"#FFF2D4"),
                          (1280,2,TEAL,"#E7F8F4"), (1452,"C",DARK,"#FFFFFF")]:
        b.card(x-39, 74, 78, 60, col, bg, 10)
        t(x, 103, rf"$\hat{{k}}_{i}$", 30, col)
    t(1366, 103, r"$\cdots$", 33)
    # Keep each leader outside the other bracket. The two ends at key 1
    # are deliberately offset so both touches remain visible in print.
    for left, right, y, col in [(1068,1165,155,GOLD), (1184,1280,207,TEAL)]:
        b.stroke((left,142), (left,y), col, 2.2)
        b.stroke((left,y), (right,y), col, 2.2)
        b.arrow((right,y), (right,142), col, 2.2, 9)
    t(1096, 183, "Step 1", 21.5, GOLD, True)
    t(1096, 221, r"$(\hat{k}_0,\hat{k}_1)$", 25, GOLD)
    t(1377, 178, r"Step 2 reuses $\hat{k}_1$", 21, TEAL, True, 195)
    t(1352, 228, r"$(\hat{k}_1,\hat{k}_2)$", 25, TEAL)
    t(1260, 285, r"Shared basis  $\widetilde{K}_c\in\mathbb{R}^{(C+1)\times d_k}$", 24.5, width=460)
    b.card(1020, 326, 480, 132, BLUE, "#F1F7FE")
    t(1260, 355, "Pass A  (Parallel Intra-Chunk)", 23.5, BLUE, True, 453)
    t(1260, 397, r"Gram $\widetilde{K}_c\widetilde{K}_c^\top$  +  $C\times C$ Schur solve", 23, width=451)
    t(1260, 432, r"$8\times$ fewer triangular-inversion FLOPs", 21, BLUE, width=452)
    b.arrow((1260,466), (1260,493), DARK, 2.5, 11)
    b.card(1020, 502, 480, 111, TEAL, "#EEFAF7")
    t(1260, 532, "Pass B  (Sequential State Scan)", 23.5, TEAL, True)
    t(1260, 577, r"$S_{[c+1]}=e^{\psi_{c,C}}S_{[c]}+\widetilde{K}_c^\top(Z_{0,c}-H_c\widetilde{K}_c S_{[c]})$",
      24.3, width=456)
    b.arrow((1260,622), (1260,649), DARK, 2.5, 11)
    b.card(1020, 658, 480, 146, DARK, "#FCFCFF")
    t(1260, 685, "Pass C (Parallel Readout) & Fused Decode", 22.5, DARK, True, 452)
    t(1260, 728, r"WY:  $O_c=\Lambda_c Q_c S_{[c]}+J_cY_c$", 24, width=450)
    t(1260, 774, r"Decode: +1 key/head  (+0.78% at $d_v=128$)", 20.5, TEAL, width=450)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = ap.parse_args().root.resolve()
    with TemporaryDirectory(prefix="cda-ink-") as tmp, mpl.rc_context({
            "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
            "text.usetex": False, "mathtext.fontset": "stix", "text.hinting": "none",
            "path.simplify": False, "savefig.transparent": False,
            "savefig.facecolor": "#FFFFFF", "pdf.compression": 6}):
        board = Board(chalk_faces(Path(tmp)))
        for x in (498, 1001):
            board.stroke((x, 14), (x, 802), LIGHT, 1.5, 3.4, False)
        geometry(board)
        method(board)
        scan(board)
        crop = board.check()
        pdf, png = BytesIO(), BytesIO()
        board.fig.savefig(pdf, format="pdf", bbox_inches=crop,
                          metadata={"Title": "Cayley Delta Attention", "Author": "Xiaoyu Li",
                                    "CreationDate": None, "ModDate": None})
        data = pdf.getvalue()
        if re.search(rb"/Subtype\s*/(?:Image|Type3)\b", data) or b"/FontFile2" not in data:
            raise RuntimeError("Unexpected raster, Type 3 font or missing embedded TrueType font")
        board.fig.savefig(png, format="png", dpi=144, bbox_inches=crop)
        for folder in ("arxiv_paper", "paper"):
            dst = root / folder / "figures"
            dst.mkdir(parents=True, exist_ok=True)
            (dst / (NAME+".pdf")).write_bytes(data)
            (dst / (NAME+".png")).write_bytes(png.getvalue())
            print(dst / (NAME+".pdf"))


if __name__ == "__main__":
    main()

