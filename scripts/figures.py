"""The landscape figure of the letter, written to figures/fig_landscape.tex.

Every Z6-locked three-generation class X = 6Y + 6W with |W_i| <= 2 (258
classes) is placed at its minimal monopole by two numbers:

  N        the number of chiral modes the monopole binds (in-movers, equal to
           out-movers), the central charge of the two-dimensional theory at
           the core (results/mover_count.tsv);
  N - z    the modes left unpaired, z being the largest number of disjoint
           pairs of an in-mover and an out-mover with opposite charges.

The dashed diagonal is z = 0. A boundary with Delta <= 2 has
g^2 >= 2^ceil((N - z)/4); the right-hand axis gives this floor. Each class is
marked by whether a boundary with Delta <= 2 exists
(results/stage5_marginal_w2.tsv): yes, no, or undecided for the six classes
whose search was not completed. The area of a marker grows with the number of
classes at that point. The observed hypercharge 6Y is the star; the other
classes with N - z = 12, the families F_v and G_v of the theorem, are labelled.

The figure is written as a tikzpicture, figures/fig_landscape.tex, and
compiled with pdflatex through the standalone wrapper
figures/preview_fig_landscape.tex into figures/fig_landscape.pdf, the file the
letter includes. The script prints the points along N - z = 12 and
the counts per marker.

    python3 scripts/figures.py
"""

import ast
import csv
import shutil
import subprocess
import sys
from collections import Counter
from math import ceil, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mover_count import n_and_z
from stage5_three_gen import SIXY3, relabel_class

OUT = ROOT / "figures"
PREAMBLE = r"""\documentclass[border=1pt]{standalone}
\usepackage{amsmath,amssymb}
\usepackage{tikz,pgfplots}
\pgfplotsset{compat=1.17}
\begin{document}
\input{fig_landscape}
\end{document}
"""
TICKS = [12, 20, 28, 36, 44]
# black and white; every line at least 0.5pt and all lettering at least 9pt,
# so capitals and numerals are 2 mm high at the PRL column width of 8.6 cm
STYLE = {"yes": r"draw=black, fill=black", "no": r"draw=black!60, fill=black!12",
         "open": r"draw=black, fill=white"}
AXIS_W, AXIS_H = "5.75cm", "5.0cm"
LEGEND = {"yes": r"boundary with \(\Delta\leq2\)", "no": r"no boundary with \(\Delta\leq2\)",
          "open": r"not completed"}


def delta_status():
    """Per class: 'yes' if some minimal sector has a boundary with Delta <= 2,
    'open' if a sector was not settled, else 'no'."""
    status = {}
    with open(ROOT / "results" / "stage5_marginal_w2.tsv") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            c = relabel_class(ast.literal_eval(row["x"]))
            st = {"found": "yes", "none": "no"}.get(row["status"], "open")
            prev = status.get(c, "no")
            status[c] = "yes" if "yes" in (prev, st) else "open" if "open" in (prev, st) else "no"
    return status


def points():
    """{class: (N, N - z, status, x)} at the minimal monopole."""
    status = delta_status()
    out = {}
    with open(ROOT / "results" / "mover_count.tsv") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            x = ast.literal_eval(row["x"])
            N, nz = min((n, n - z) for n, z in n_and_z(x))
            out[relabel_class(x)] = (N, nz, status.get(relabel_class(x), "open"), x)
    return out


def family_name(x):
    """F_v or G_v (supplement): G_v has x_Q = (1, 1, -5); in either, removing
    one doublet of charge -9 (F) or 9 (G) leaves the pair +-v."""
    xq = sorted(x[5 * g] for g in range(3))
    xl = [x[5 * g + 3] for g in range(3)]
    fam = "G" if xq == [-5, 1, 1] else "F"
    xl.remove(9 if fam == "G" else -9)
    assert xl[0] == -xl[1]
    return f"{fam}_{{{abs(xl[0])}}}"


def landscape(pts):
    key6y = relabel_class(SIXY3)
    counts = Counter((N, nz, st) for c, (N, nz, st, _) in pts.items() if c != key6y)
    lines = [
        r"\begin{tikzpicture}[line width=0.5pt, font=\small]",
        rf"\begin{{axis}}[name=main, scale only axis, width={AXIS_W}, height={AXIS_H}, xmin=6, xmax=46, ymin=6, ymax=46,",
        r"  axis line style={line width=0.5pt}, every tick/.style={black, line width=0.5pt},",
        r"  xlabel={modes bound at the core, \(N\)}, ylabel={unpaired modes, \(N-z\)},",
        r"  xtick={" + ",".join(map(str, TICKS)) + r"}, ytick={" + ",".join(map(str, TICKS)) + r"},",
        r"  tick label style={font=\small}, label style={font=\small},",
        r"  legend style={draw=none, fill=none, font=\small, at={(0.0,1.0)}, anchor=north west,",
        r"    inner sep=1pt, row sep=-1pt},",
        r"  legend cell align=left]",
        r"\addplot[black!60, dashed, line width=0.5pt, domain=6:46, forget plot] {x};",
        r"\node[black!70, font=\small, rotate=41, anchor=south, inner sep=4pt] at (axis cs:39.5,39.5) {\(z=0\)};",
    ]
    for st in ("no", "yes", "open"):
        items = [(N, nz, n) for (N, nz, s), n in sorted(counts.items()) if s == st]
        for k, n in enumerate(sorted({m for _, _, m in items})):
            coords = " ".join(f"({N},{nz})" for N, nz, m in items if m == n)
            extra = "" if k == 0 else ", forget plot"
            lines.append(rf"\addplot[only marks, mark=*, {STYLE[st]}, line width=0.5pt, mark size={1.3 + 0.6 * sqrt(n):.2f}pt{extra}]"
                         rf" coordinates {{{coords}}};")
            if k == 0:
                lines.append(rf"\addlegendentry{{{LEGEND[st]}}}")
    N0, nz0, _, _ = pts[key6y]
    lines += [
        rf"\addplot[only marks, mark=star, mark size=3pt, line width=1.2pt, black] coordinates {{({N0},{nz0})}};",
        r"\addlegendentry{observed, \(6Y\)}",
        rf"\node[font=\small, anchor=south east] at (axis cs:{N0 - 0.3},{nz0 + 0.4}) {{\(6Y\)}};",
    ]
    # the other classes with N - z = 12, named F_v or G_v, labelled per point
    tied = {}
    for c, (N, nz, _, x) in pts.items():
        if nz == nz0 and c != key6y:
            tied.setdefault(N, []).append(family_name(x))
    for k, N in enumerate(sorted(tied)):
        names = ", ".join(sorted(tied[N]))
        end = (N + 5, nz0 - 3.4) if k == 0 else (N + 5, nz0 - 0.2)
        lines.append(rf"\draw[black!70, line width=0.5pt] (axis cs:{N},{nz0}) -- (axis cs:{end[0]},{end[1]})"
                     rf" node[right, font=\small, inner sep=1pt] {{\({names}\)}};")
    lines += [
        r"\end{axis}",
        # right axis: the g^2 floor at Delta <= 2
        rf"\begin{{axis}}[at={{(main.south west)}}, anchor=south west, scale only axis, width={AXIS_W}, height={AXIS_H},",
        r"  axis line style={line width=0.5pt}, every tick/.style={black, line width=0.5pt},",
        r"  xmin=6, xmax=46, ymin=6, ymax=46, axis x line=none, axis y line*=right,",
        r"  ytick={" + ",".join(map(str, TICKS)) + r"},",
        r"  yticklabels={" + ",".join(rf"\({2 ** ceil(t / 4)}\)" for t in TICKS) + r"},",
        r"  ylabel={smallest \(g^2\) allowed at \(\Delta\leq2\)},",
        r"  tick label style={font=\small}, label style={font=\small}]",
        r"\addplot[draw=none, forget plot] coordinates {(6,6)};",
        r"\end{axis}",
        r"\end{tikzpicture}",
    ]
    return "\n".join(lines) + "\n"


def main():
    pts = points()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fig_landscape.tex").write_text(landscape(pts))
    (OUT / "preview_fig_landscape.tex").write_text(PREAMBLE)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "preview_fig_landscape.tex"],
                   cwd=OUT, check=True, stdout=subprocess.DEVNULL)
    shutil.copy(OUT / "preview_fig_landscape.pdf", OUT / "fig_landscape.pdf")
    print(f"wrote {OUT / 'fig_landscape.tex'} and fig_landscape.pdf: {len(pts)} classes")
    print("per marker:", dict(Counter(st for _, _, st, _ in pts.values())))
    print("classes with N - z = 12:")
    for c, (N, nz, st, x) in sorted(pts.items(), key=lambda kv: kv[1][:2]):
        if nz == 12:
            print(f"  N = {N}, Delta <= 2: {st}, x = {x}")
    print("classes with a boundary of Delta <= 2:")
    for c, (N, nz, st, x) in sorted(pts.items(), key=lambda kv: kv[1][:2]):
        if st == "yes":
            print(f"  (N, N - z) = ({N}, {nz})")
    print("undecided:", sorted((N, nz) for N, nz, st, _ in pts.values() if st == "open"))


if __name__ == "__main__":
    main()
