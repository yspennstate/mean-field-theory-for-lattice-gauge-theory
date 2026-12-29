"""Write the figures into ../fig/ and print the numbers quoted in the text."""
import os
from math import log, pi, sqrt, cos

import numpy as np

from bounds import ln_z, mean_field, anderson, hartree
from check import log_z, q_value

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig")
STYLES = ["thick", "thick,dashed", "thick,dotted", "thick,dash dot", "gray,thick", "gray,thick,dashed"]
NAMES = {"z2": r"$\mathbb Z_2$", "z3": r"$\mathbb Z_3$", "u1": r"$U(1)$", "su2": r"$SU(2)$",
         "su3": r"$SU(3)$", "un": r"$U(\infty)$"}


def write(name, body, caption):
    text = "\n".join([r"\begin{figure}[ht]", r"\centering", r"\begin{tikzpicture}[font=\footnotesize]"] + body +
                     [r"\end{tikzpicture}", r"\caption{%s}\label{fig:%s}" % (caption, name), r"\end{figure}", ""])
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write(text)


def plot(name, caption, series, xlabel, ylabel, marks=(), width=7.6, height=4.8, yr=None, xr=None):
    """series: list of (label, xs, ys); marks: list of (label, xs, ys) drawn as dots."""
    every = series + list(marks)
    x0, x1 = xr or (min(min(s[1]) for s in every), max(max(s[1]) for s in every))
    y0, y1 = yr or (min(min(s[2]) for s in every), max(max(s[2]) for s in every))
    if y1 - y0 < 1e-9:
        y1 = y0 + 1
    sx, sy = width / (x1 - x0), height / (y1 - y0)
    xy = lambda x, y: "(%.3f,%.3f)" % ((x - x0) * sx, (y - y0) * sy)

    def ticks(a, b):
        step = 10 ** np.floor(np.log10((b - a) / 3))
        for mult in (1, 2, 5, 10):
            if (b - a) / (step * mult) <= 6:
                step *= mult
                break
        return np.arange(np.ceil(a / step - 1e-9), np.floor(b / step + 1e-9) + 1) * step + 0.0

    body = [r"\draw[gray] (0,0) rectangle (%s,%s);" % (width, height)]
    for t in ticks(x0, x1):
        body.append(r"\draw (%.3f,0) -- ++(0,-0.08) node[below] {%g};" % ((t - x0) * sx, round(t, 6)))
    for t in ticks(y0, y1):
        body.append(r"\draw (0,%.3f) -- ++(-0.08,0) node[left] {%g};" % ((t - y0) * sy, round(t, 6)))
    body.append(r"\node at (%.2f,-0.75) {%s};" % (width / 2, xlabel))
    body.append(r"\node[rotate=90] at (-1.15,%.2f) {%s};" % (height / 2, ylabel))
    body.append(r"\begin{scope}\clip (0,0) rectangle (%s,%s);" % (width, height))
    for k, (_, xs, ys) in enumerate(series):
        body.append(r"\draw[%s] " % STYLES[k % len(STYLES)] + " -- ".join(xy(x, y) for x, y in zip(xs, ys)) + ";")
    for k, (_, xs, ys) in enumerate(marks):
        shape = [r"\fill %s circle (1.7pt);", r"\draw %s circle (2.2pt);", r"\fill %s ++(-1.6pt,-1.6pt) rectangle ++(3.2pt,3.2pt);"][k % 3]
        body += [shape % xy(x, y) for x, y in zip(xs, ys)]
    body.append(r"\end{scope}")
    row = 0
    for k, (label, _, _) in enumerate(series):
        if label:
            y = height - 0.25 - 0.4 * row
            body.append(r"\draw[%s] (%.2f,%.2f) -- ++(0.55,0) node[right] {%s};" % (STYLES[k % len(STYLES)], width + 0.25, y, label))
            row += 1
    for k, (label, _, _) in enumerate(marks):
        if label:
            y = height - 0.25 - 0.4 * row
            shape = [r"\fill (%.2f,%.2f) circle (1.7pt)", r"\draw (%.2f,%.2f) circle (2.2pt)", r"\fill (%.2f,%.2f) ++(-1.6pt,-1.6pt) rectangle ++(3.2pt,3.2pt)"][k % 3]
            body.append(shape % (width + 0.55, y) + r";")
            body.append(r"\node[right] at (%.2f,%.2f) {%s};" % (width + 0.8, y, label))
            row += 1
    write(name, body, caption)


# ---------------------------------------------------------------- lattice pictures
def project(p, s=2.2):
    x, y, z = p
    return "(%.3f,%.3f)" % (s * (x + 0.45 * y), s * (z + 0.32 * y))


def cube_edges(n=2, style="gray"):
    out = []
    pts = range(n)
    for x in pts:
        for y in pts:
            for z in pts:
                p = (x, y, z)
                for k in range(3):
                    if p[k] + 1 < n:
                        q = list(p)
                        q[k] += 1
                        out.append(r"\draw[%s] %s -- %s;" % (style, project(p), project(tuple(q))))
    return out


def faces(i, j, n=3, fill="black!25"):
    k = 3 - i - j
    out = []
    for h in range(n):
        for a in range(n - 1):
            for b in range(n - 1):
                corners = []
                for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = [0, 0, 0]
                    p[i], p[j], p[k] = a + da, b + db, h
                    corners.append(project(tuple(p)))
                out.append(r"\filldraw[fill=%s,fill opacity=0.55,draw=black] %s -- cycle;" % (fill, " -- ".join(corners)))
    return out


def pictures():
    write("lattice", cube_edges(3, "black") + [r"\fill %s circle (1.3pt);" % project((x, y, z))
          for x in range(3) for y in range(3) for z in range(3)],
          r"A box of side $3$ in $d=3$. A group element sits on every link and a weight $e^{\beta\phi(U_p)}$ on every "
          r"plaquette $p$.")
    for (i, j), tag, name in (((0, 1), "plane12", "1,2"), ((0, 2), "plane13", "1,3"), ((1, 2), "plane23", "2,3")):
        write(tag, cube_edges(3, "gray!60") + faces(i, j),
              r"The plaquettes in the directions $%s$. They form three two-dimensional lattices which share no link, "
              r"and they use no link of the third direction." % name)
    body = []
    for dx, dy in ((2.2, 0), (-2.2, 0), (1.15, 0.85), (-1.15, -0.85)):
        body.append(r"\filldraw[fill=black!20,fill opacity=0.6,draw=black] (0,0) -- (%.2f,%.2f) -- (%.2f,%.2f) -- (0,2) -- cycle;"
                    % (dx, dy, dx, dy + 2))
    body.append(r"\draw[very thick] (0,0) -- node[right] {$l$} (0,2);")
    write("star", body,
          r"The plaquettes through one link $l$, here the four of them in $d=3$. Apart from $l$ no link belongs to two "
          r"of them. So the other links of different plaquettes are different variables, $6(d-1)$ in all.")
    body = []
    for k, label in enumerate((r"$y_1$", r"$y_2$", r"$y_3$", r"$y_4$")):
        x, y = 2.2 * cos(pi / 2 * k + pi / 4), 2.2 * np.sin(pi / 2 * k + pi / 4)
        body.append(r"\node[circle,draw,thick] (v%d) at (%.3f,%.3f) {%s};" % (k, x, y, label))
    for a in range(4):
        for b in range(a + 1, 4):
            body.append(r"\draw[thick] (v%d) -- node[pos=0.33,fill=white,inner sep=1pt] {$F_{%d%d}$} (v%d);" % (a, a + 1, b + 1, b))
    write("factors", body,
          r"The shape of the integrand for $d=4$: the variable $y_k$ collects all links in direction $k$, and each "
          r"factor $F_{ij}$ depends on two of them. Every variable lies in $d-1$ factors, which is the exponent in the "
          r"inequality.")
    body = []
    for d in range(2, 8):
        x = 1.55 * (d - 2)
        body.append(r"\node[draw,thick,minimum width=1.1cm,minimum height=0.8cm] (b%d) at (%.2f,0) {$q_%d$};" % (d, x, d))
    body.append(r"\node[draw,thick,minimum height=0.8cm] (inf) at (10.8,0) {$\mathrm{MF}(c)$};")
    for d in range(2, 7):
        body.append(r"\node at (%.2f,0) {$\ge$};" % (1.55 * (d - 2) + 0.775))
    body.append(r"\node at (9.15,0) {$\ge\dots\ge$};")
    body.append(r"\node[below] at (0,-0.55) {$\ln z(c)$, solvable};")
    write("chain", body,
          r"Theorem~\ref{thm:mono}: at fixed $c=(d-1)\beta$ the normalised free energy $q_d(c)$ goes down with the "
          r"dimension, from the two-dimensional theory to its limit, which Theorem~\ref{thm:mfx} identifies with mean field theory.")


# ---------------------------------------------------------------- curves
def curves():
    cs = np.linspace(0, 8, 161)
    groups = ["z2", "z3", "u1", "su2", "su3"]
    plot("onep", r"The one-plaquette free energy $\ln z(c)$ for five groups, with $\phi=\mathrm{Re}\,\mathrm{tr}/\dim$. "
         r"By Theorem~\ref{thm:mono} each curve bounds the lattice theory of its group in every dimension.",
         [(NAMES[g], cs, [ln_z(g, c)[0] for c in cs]) for g in groups], "$c$", r"$\ln z(c)$")
    for g in ["z2", "z3", "u1", "su2", "su3", "un"]:
        wide = np.linspace(0, {"su2": 16, "su3": 45}.get(g, 8), 161)
        top = [ln_z(g, c)[0] for c in wide]
        low = [mean_field(g, c)[0] for c in wide]
        extra = r" Here $N\to\infty$, the values are divided by $N^2$ and the upper curve is that of Gross, Witten and Wadia." if g == "un" else ""
        plot("sand_" + g, r"The window for %s: $q_d(c)$ lies between the two curves for every $d\ge2$, and it equals "
             r"the upper one for $d=2$.%s" % (NAMES[g], extra),
             [(r"$\ln z(c)$", wide, top), ("mean field", wide, low)], "$c$", r"$q_d(c)$")
    plot("gap", r"The width of the window, $\ln z(c)$ minus the mean field value, for six groups. For the finite groups it is largest near the "
         r"mean field transition. At large $c$ it grows like $\frac12\dim G\,\ln c$ for a Lie group and tends to $\ln|G|$ "
         r"for a finite one.",
         [(NAMES[g], cs, [ln_z(g, c)[0] - mean_field(g, c)[0] for c in cs]) for g in ["z2", "z3", "u1", "su2", "su3", "un"]],
         "$c$", "width")
    ms = np.linspace(0, 0.995, 200)

    def rate_z2(m):
        return 0.5 * ((1 + m) * log(1 + m) + (1 - m) * log(1 - m)) if m > 0 else 0.0
    plot("profile", r"The mean field function $cm^4-2I(m)$ for $\mathbb Z_2$. A second maximum appears and overtakes "
         r"the one at $m=0$ near $c=1.38$: the first order transition of mean field theory.",
         [("$c=%g$" % c, ms, [c * m ** 4 - 2 * rate_z2(m) for m in ms]) for c in (0.6, 1.0, 1.38, 1.7, 2.0)],
         "$m$", r"$cm^4-2I(m)$", yr=(-1.0, 1.0))
    plot("order", r"The maximiser $m$ of the mean field problem. It jumps from $0$ at a value of $c$ which depends on "
         r"the group.",
         [(NAMES[g], cs, [mean_field(g, c)[1] for c in cs]) for g in ["z2", "z3", "u1", "su2", "su3", "un"]],
         "$c$", "$m$")
    cs2 = np.linspace(0.02, 8, 120)
    plot("older", r"Three upper bounds for $q_d(c)$ of $U(1)$, valid in every dimension: the trivial bound $c$, the bound "
         r"$\frac12\ln z(2c)$ from H\"older's inequality plaquette by plaquette, and the bound $\ln z(c)$ of "
         r"Theorem~\ref{thm:mono}.",
         [("trivial", cs2, list(cs2)), ("by plaquettes", cs2, [ln_z("u1", 2 * c)[0] / 2 for c in cs2]),
          ("by planes", cs2, [ln_z("u1", c)[0] for c in cs2])], "$c$", "upper bound")
    fine = np.linspace(0.05, 6, 120)
    probe = np.linspace(0.05, 40, 1600)
    for g, tag in (("z2", "plaq_z2"), ("su2", "plaq_su2")):
        vals = np.array([ln_z(g, c)[0] for c in probe])
        bound = [min(1.0, float(np.min(vals[probe > c + 1e-9] / (probe[probe > c + 1e-9] - c)))) for c in fine]
        plot(tag, r"Corollary~\ref{cor:plaq} for %s: an upper bound on the mean plaquette $\langle\phi(U_p)\rangle$ as a "
             r"function of $c=(d-1)\beta$, valid in every dimension and every volume, and the exact value for $d=2$."
             % NAMES[g],
             [("bound", fine, bound), ("$d=2$", fine, [ln_z(g, c)[1] for c in fine])], "$c$", "mean plaquette",
             yr=(0, 1.02))


# ---------------------------------------------------------------- exact small boxes
def boxes():
    cs = np.linspace(0, 6, 61)
    for q, shapes, tag in ((2, [(2, 2, 2), (2, 2, 2, 2)], "box_z2"), (3, [(2, 2, 2)], "box_z3")):
        g = "z%d" % q
        series = [("$d=2$", cs, [ln_z(g, c)[0] for c in cs])]
        for s in shapes:
            series.append(("$d=%d$" % len(s), cs, [q_value(s, c, q) for c in cs]))
        series.append(("mean field", cs, [mean_field(g, c)[0] for c in cs]))
        plot(tag, r"Exact values of $q_d(c)$ for %s on boxes of side $2$, by summation over all link variables. The "
             r"curves are ordered as Theorem~\ref{thm:mono} says. A box of side $2$ has more links per plaquette than "
             r"the infinite lattice, so it may lie below the mean field curve of the infinite lattice." % NAMES[g],
             series, "$c$", "$q_d(c)$")
    cs3 = np.linspace(0, 6, 25)
    plot("box_side", r"Theorem~\ref{thm:mono} holds box by box. Here $\mathbb Z_2$ on boxes of side $3$: the "
         r"two-dimensional box, whose value is $\ln z(c)$ for every side, and the cube.",
         [("$d=2$", cs3, [q_value((3, 3), c, 2) for c in cs3]), ("$d=3$", cs3, [q_value((3, 3, 3), c, 2) for c in cs3])],
         "$c$", "$q_d(c)$")
    ds = list(range(2, 13))
    plot("defect", r"Weak coupling, Proposition~\ref{prop:weak} for $\mathbb Z_2$. The limit of $c-q_{d,L}(c)$ as "
         r"$c\to\infty$ and then $L\to\infty$ is $(2-2/d)\ln2$. It rises from $\ln2$ at $d=2$ towards $2\ln2$, which is "
         r"what mean field theory gives, as Theorem~\ref{thm:mono} requires. The circle is $c-\ln z(c)$ at $c=30$.",
         [("$(2-2/d)\\ln2$", ds, [(2 - 2 / d) * log(2) for d in ds]), ("mean field", ds, [2 * log(2)] * len(ds))],
         "$d$", r"$\lim\,(c-q_d(c))$", marks=[("$d=2$, exact", [2], [30 - ln_z("z2", 30)[0]])], yr=(0.5, 1.5))


# ---------------------------------------------------------------- Hamiltonian
def hamiltonian():
    cs = np.linspace(0, 8, 81)
    for g, tag in (("u1", "ham_u1"), ("z2", "ham_z2")):
        low = [anderson(g, 1.0, c) for c in cs]
        high = [hartree(g, 1.0, c) for c in cs]
        plot(tag, r"Theorem~\ref{thm:ham} for %s with $h=1$: the ground energy per link $e_d(c/(d-1))$ lies between "
             r"these curves for every $d\ge2$ (the upper curve is Theorem~\ref{thm:hammf}, periodic box of even side), "
             r"and it does not decrease with $d$." % NAMES[g],
             [("product state", cs, high), ("one plaquette", cs, low)], "$c$", "energy per link")
    plot("ham_width", r"The difference of the two bounds of Theorems~\ref{thm:ham} and~\ref{thm:hammf}, for $h=1$.",
         [(NAMES[g], cs, [hartree(g, 1.0, c) - anderson(g, 1.0, c) for c in cs]) for g in ("z2", "u1")],
         "$c$", "width")
    # exact cube against the one-plaquette bound, Z_2
    cs2 = np.linspace(0, 6, 25)
    cube = [cube_energy(1.0, c / 2) * 2 / 6 for c in cs2]
    plaq = [c + 4 - sqrt(c * c + 16) for c in cs2]                  # one plaquette with open boundary, h = 1
    plot("ham_cube", r"Theorem~\ref{thm:ham}(a) on boxes, for $\mathbb Z_2$ with $h=1$: the quantity "
         r"$(d-1)E_{d,2}(1,c/(d-1))/P_d$ for the cube, by the Lanczos method on its $2^{12}$ states, and for a single "
         r"plaquette, where it equals $c+4-\sqrt{c^2+16}$.",
         [("cube, $d=3$", cs2, cube), ("plaquette, $d=2$", cs2, plaq)], "$c$", "energy")
    print("cube minus plaquette, smallest:", min(a - b for a, b in zip(cube, plaq)))


def cube_energy(h, beta):
    """Ground energy of the Z_2 theory on the cube: h sum (1 - X_l) + beta sum (1 - B_p), by Lanczos."""
    from check import box
    nl, plaqs = box((2, 2, 2))
    n = 1 << nl
    states = np.arange(n)
    bits = [(states >> l) & 1 for l in range(nl)]
    diag = np.zeros(n)
    for p in plaqs:
        parity = sum(bits[l] for l, _ in p) % 2
        diag += beta * (2 * parity)
    diag += h * nl

    def apply(v):
        out = diag * v
        for l in range(nl):
            out -= h * v[states ^ (1 << l)]
        return out

    v = np.ones(n) / sqrt(n)
    previous = np.zeros(n)
    alphas, betas, b = [], [], 0.0
    for _ in range(60):
        w = apply(v) - b * previous
        a = float(v @ w)
        w -= a * v
        b = float(np.linalg.norm(w))
        alphas.append(a)
        if b < 1e-12:
            break
        betas.append(b)
        previous, v = v, w / b
    t = np.diag(alphas) + np.diag(betas[:len(alphas) - 1], 1) + np.diag(betas[:len(alphas) - 1], -1)
    return float(np.linalg.eigvalsh(t)[0])


def numbers():
    for g in ["z2", "z3", "u1", "su2", "su3", "un"]:
        lo, hi = 0.0, 60.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if mean_field(g, mid)[0] > 1e-9 else (mid, hi)
        value, m = mean_field(g, hi + 1e-3)
        print("%s c*=%.4f m=%.3f lnz(c*)=%.4f" % (g, hi, m, ln_z(g, hi)[0]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    pictures()
    curves()
    boxes()
    hamiltonian()
    numbers()
    print(len(os.listdir(OUT)), "figures")
