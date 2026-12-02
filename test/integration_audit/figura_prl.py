#!/usr/bin/env python3
"""Figure per un articolo a due colonne (20 nov 2026): larghezza di UNA colonna (PRL, 8.6 cm = 3.375 in), font a grandezza
finale.  Stile della Fig. 2 dell'articolo (figura_fase_sct.py, variante B: SCT in primo piano).

Fig. 1  fig1_diagramma_fase.{pdf,png}
  (a) diagramma di fase T = 0: linea critica SCT (Matsubara sct_poli, storie poliKL, delta 1e-6, NW 280; quadro del cluster del
      20 nov, tutte FERMA, tolta la 0.96 NON CONV e le tre piu' alte) con MSCT, NSCT, mean-field, weak-coupling dell'articolo.
      Pallini = stati del pannello (b), stesso colore; cerchio vuoto = cambio d'instabilita' FFLO -> pBCS.
      Inset: Q*/Q_FF lungo la linea critica.
  (b) -(2 pi/m) Re Gamma^-1(Q, 0) = 4 pi [max Pi - Pi(Q, 0) + delta] degli stati critici contro Q/k0_F, asse y symlog (lineare
      fra 0 e 1e-3).  m = 1/2 nelle unita' del codice: lo stesso fattore converte uno spostamento di Gamma^-1 in uno di g.
Fig. 2  fig2_pseudogap.{pdf,png}   sweep a coupling fisso g = 0.0952 (= g_c(0.40) a NW 1120), stati normali a d*(P)
  (a, b) A_sigma(k, nu) a P 0.50 (frequenze reali, run P0p50_dfixg, l'unica convergente), retta tratteggiata = dispersione libera.
  (c, d) N_sigma(nu) in frequenze reali (allargamento 0.002) per P_DOS e per lo stato critico p_c = 0.40 (nero, P0p40_L6tM it17,
         non fermo: g +0.113 che sale ancora), stesso asse y nelle due specie; quattro riquadri quadrati identici.

Dati (copie durevoli) in out/figure_prl_20261120/dati: pi_statico_critici.npz, dos/P0p*_dfixg.npz (N(nu) da plot_dos.dos,
kref 64), spettri_P0p50.npz (cache, rifatta dalle cube se manca).
Uso (da X_FFLO_SLIM): python3 test/integration_audit/figura_prl.py
Env: FIG_DATI (dati dell'articolo), PRL_OUT (cartella d'uscita)."""
import glob
import os
import re
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap, Normalize
from scipy.interpolate import PchipInterpolator

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 8.0, "axes.labelsize": 8.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5, "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.8,
    "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 1.3, "lines.solid_capstyle": "round", "lines.dash_capstyle": "round", "lines.dotted_pattern": [0.5, 2.5],
    "legend.frameon": False, "legend.borderaxespad": 0.3,
})
COL = 3.375                  # larghezza di una colonna (pollici)
COLOR_SCT = "#E4572E"
COLOR_PSCT = "#18B75F"
COLOR_NSCT = "#B03BE6"
COLOR_THEORY = "#111111"
GRIGIO = "#6b6b6b"

DATI_ART = Path(os.environ.get("FIG_DATI", Path.home() / "Desktop/self-c/FIGUREFIRSTPAPER/data"))
OUT = Path(os.environ.get("PRL_OUT", "out/figure_prl_20261120"))
DATI = OUT / "dati"
OUT.mkdir(parents=True, exist_ok=True)

# linea critica SCT: P -> (g ciclo, Q*/Q_FF).  Quadro sct_poli del cluster incollato dall'utente il 20 nov (tutte FERMA; la 0.96,
# NON CONV, e' esclusa, e cosi' le tre piu' alte, vedi sotto).  NW 280: il livello assoluto di g e' spostato di ~ +0.0075
# (0.40: 0.0877 -> 0.0952 a NW 1120), invisibile qui.
SCT = {0.05: (-3.29203, 1.0103), 0.07: (-2.88515, 1.0151), 0.10: (-2.42593, 1.0195), 0.15: (-1.84600, 1.0331),
       0.20: (-1.37265, 1.0453), 0.25: (-0.93535, 1.0541), 0.30: (-0.55562, 1.0555), 0.35: (-0.19683, 1.0458),
       0.40: (0.08772, 1.0358), 0.45: (0.30899, 1.0249), 0.50: (0.47304, 1.0146), 0.55: (0.59899, 0.0066),
       0.60: (0.72117, 0.0016), 0.65: (0.85747, 0.0014), 0.70: (0.99817, 0.0013), 0.75: (1.15573, 0.0012),
       0.80: (1.32004, 0.0011), 0.85: (1.48929, 0.0010), 0.90: (1.70291, 0.0009), 0.93: (1.85429, 0.0009),
       0.95: (1.94821, 0.0009)}
# tolte (20 nov, utente): 0.97 (2.09763), 0.98 (2.12321), 0.99 (2.25904): dg/dp 7.5 / 2.6 / 13.6 contro ~4.7-5 fra 0.90 e 0.95,
# minoritario fuori Luttinger (n_dn/n_L 1.28 / 1.68 / 3.02).
# cambio FFLO -> pBCS: Pi(0) - Pi(Q*_FFLO) = -5.9e-5 a 0.50, ~ +0.3e-5 a 0.55 (Q = 0 vince di poco, g FFLO 0.6015 contro 0.599)
P_SCAMBIO = 0.545
DELTA = 1e-6                 # distanza degli stati critici
P_PROFILI = ["0.10", "0.20", "0.30", "0.40", "0.50", "0.60", "0.75", "0.90"]
P_MAPPA = 0.50
P_DOS = (0.45, 0.50, 0.60, 0.75)                 # Fig. 2 (c, d): stesse P nelle due specie (utente, 20 nov); 0.70 -> 0.75 (23 nov: la 0.70 converge a g 0.022, non a 0.095)

CMAP_P = ListedColormap(mpl.colormaps["plasma"](np.linspace(0.02, 0.82, 256)))   # p -> colore (Fig. 1)
NORM_P = Normalize(0.10, 0.90)


def _assi(fig, W, H, x, y, w, h):
    """assi in pollici (origine in basso a sinistra)"""
    return fig.add_axes([x / W, y / H, w / W, h / H])


def _axes_style(ax):
    ax.set_facecolor("white")
    ax.minorticks_on()
    ax.grid(False)
    ax.tick_params(direction="in", top=True, right=True, which="major", length=3.5, width=0.8, pad=2)
    ax.tick_params(direction="in", top=True, right=True, which="minor", length=1.8, width=0.6)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
        sp.set_color("black")


def _panel(ax, s, x=0.04, y=0.96, color="black", **kw):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, fontweight="bold", color=color, **kw)


def _label_along(ax, x, y, x0, text, color, offset=6.0, along=0.0, half_width=0.15, fontsize=6.0, alpha=1.0):
    """testo parallelo alla curva (x, y) all'ascissa x0, spostato di offset punti in perpendicolare (positivo: sopra una curva che
    sale); da chiamare a limiti e posizione degli assi fissati"""
    xs = np.array([x0 - half_width, x0, x0 + half_width])
    pts = ax.transData.transform(np.column_stack([xs, np.interp(xs, x, y)]))
    dx, dy = pts[2] - pts[0]
    n = np.hypot(dx, dy)
    ax.annotate(text, xy=(x0, np.interp(x0, x, y)), xytext=((along * dx - offset * dy) / n, (along * dy + offset * dx) / n),
                textcoords="offset points", rotation=np.degrees(np.arctan2(dy, dx)), rotation_mode="anchor",
                ha="center", va="center", color=color, fontsize=fontsize, fontweight="bold", alpha=alpha)


def _load_2col(path):
    arr = np.atleast_2d(np.loadtxt(path, comments="#"))
    o = np.argsort(arr[:, 0])
    return arr[o, 0], arr[o, 1]


def _load_multi(path, xcol, ycol):
    arr = np.atleast_2d(np.genfromtxt(path, comments="#", invalid_raise=False))
    x, y = arr[:, xcol], arr[:, ycol]
    m = np.isfinite(x) & np.isfinite(y)
    o = np.argsort(x[m])
    return x[m][o], y[m][o]


def _salva(fig, nome):
    for ext in (".pdf", ".png"):
        fig.savefig(OUT / f"{nome}{ext}", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"{OUT}/{nome}.pdf (.png)")


# ----------------------------------------------------------------------------------------------------------------------------
# Fig. 1: diagramma di fase
# ----------------------------------------------------------------------------------------------------------------------------
def figura_1():
    psc_x, psc_y = _load_multi(DATI_ART / "phase_diagram_NSCTMFS.txt", 2, 3)
    nsc1_x, nsc1_y = _load_multi(DATI_ART / "phase_diagram_nsc_new_run.txt", 2, 3)
    nsc2_x, nsc2_y = _load_multi(DATI_ART / "phase_diag_nsc_branch2.txt", 2, 3)
    wc_x, wc_y = _load_2col(DATI_ART / "phase_diagram_2d_weak_coupling.txt")
    e0 = np.linspace(1e-5, 1, 8000)                    # mean-field: p_c = eps0 sqrt(2/eps0 - 1), g = ln(eps0/2)/2
    mf_x, mf_y = 0.5 * np.log(e0 / 2.0), e0 * np.sqrt(2.0 / e0 - 1.0)

    P = np.array(sorted(SCT))
    g = np.array([SCT[p][0] for p in P])
    qs = np.array([SCT[p][1] for p in P])
    spl = PchipInterpolator(P, g)
    pp = np.linspace(P[0], P[-1], 800)
    sct_x, sct_y = spl(pp), pp
    colp = {p: CMAP_P(NORM_P(float(p))) for p in P_PROFILI}

    # due pannelli uno sopra l'altro, bordi allineati; Q*/Q_FF come inset di (a); legenda delle teorie sopra la figura
    W, H = COL, 3.99                                       # piu' bassa: il diagramma di fase era troppo grande (utente, 20 nov)
    fig = plt.figure(figsize=(W, H))
    xl, wa = 0.42, 2.88
    axA = _assi(fig, W, H, xl, 1.84, wa, 1.85)
    axC = _assi(fig, W, H, xl, 0.34, wa, 1.10)

    # (a)
    al, sc = 0.55, 0.62
    a = axA
    a.plot(sct_x, sct_y, "-", lw=2.2, color=COLOR_SCT, zorder=6, label="SCT")
    a.plot(psc_x, psc_y, "-", lw=3.0 * sc, color=COLOR_PSCT, alpha=al, zorder=4, label="MSCT")
    a.plot(nsc1_x, nsc1_y, "--", lw=2.4 * sc, color=COLOR_NSCT, alpha=al, label="NSCT")
    a.plot(nsc2_x, nsc2_y, "--", lw=2.4 * sc, color=COLOR_NSCT, alpha=al)
    a.plot(mf_x, mf_y, ":", lw=2.0 * sc, color=COLOR_THEORY, alpha=0.95 * al, zorder=5, label="mean-field")
    a.plot(wc_x, wc_y, "-.", lw=2.2 * sc, color=COLOR_THEORY, alpha=al, label="weak-coupling")
    for p in P_PROFILI:
        a.plot([SCT[float(p)][0]], [float(p)], "o", ms=3.6, mfc=colp[p], mec="white", mew=0.6, zorder=8)
    a.plot([float(spl(P_SCAMBIO))], [P_SCAMBIO], "o", ms=4.4, mfc="white", mec=COLOR_SCT, mew=1.2, zorder=9)
    a.set_xlim(-3.45, 2.05)                              # stretto sui punti SCT (0.05: g -3.29, 0.95: g 1.95)
    a.set_ylim(0.0, 0.97)
    a.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1.0))
    a.set_xlabel(r"$\ln\!\left(1/k^0_{\mathrm{F}} a_{\mathrm{2D}}\right)$", labelpad=1)
    a.set_ylabel(r"$p$", labelpad=1)
    _axes_style(a)
    h_, l_ = a.get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=((xl + wa / 2) / W, 1.0), ncol=3, fontsize=6.3, handlelength=2.0,
               columnspacing=1.0, handletextpad=0.4, labelspacing=0.25, frameon=False)
    _panel(a, "(a)", x=0.905, y=0.085)
    _label_along(a, psc_x, psc_y, -1.60, "N-FFLO", COLOR_PSCT, offset=6.5, alpha=0.9)
    _label_along(a, nsc2_x, nsc2_y, 1.00, "N-pBCS", COLOR_NSCT, offset=6, alpha=0.8)
    a.text(-1.72, 0.035, "N-FFLO", color=COLOR_NSCT, fontsize=5.6, fontweight="bold", ha="center", va="center", alpha=0.75)
    _label_along(a, sct_x, sct_y, -0.95, "N-FFLO", COLOR_SCT, offset=-6.5)
    _label_along(a, sct_x, sct_y, 1.32, "N-pBCS", COLOR_SCT, offset=-6.5)

    # inset di (a): Q*/Q_FF lungo la linea critica
    b = a.inset_axes([0.115, 0.56, 0.272, 0.415])        # fino al bordo della MSCT, senza coprirla
    ffl = qs > 0.5
    b.axvspan(P_SCAMBIO, 1.0, color="#f1eeee", lw=0, zorder=0)
    b.axhline(1.0, color=GRIGIO, ls="--", lw=0.7, zorder=1)
    b.plot(P[ffl], qs[ffl], "-", color=COLOR_SCT, lw=0.9, zorder=3)
    b.plot(P[ffl], qs[ffl], "o", ms=2.6, mfc=COLOR_SCT, mec="white", mew=0.35, zorder=4)
    b.plot([P_SCAMBIO], [1.0], "o", ms=3.0, mfc="white", mec=COLOR_SCT, mew=0.9, zorder=5)
    b.text(0.775, 1.04, "pBCS", ha="center", va="center", fontsize=6.0, color="#444444", rotation=90)
    b.set_xlim(0.0, 1.0)
    b.set_ylim(0.994, 1.09)                              # spazio sopra la cupola per la scritta Q*/Q_FF
    b.set_xticks([0, 0.5, 1])
    b.set_xticklabels(["0", "0.5", ""])                 # "1" toccherebbe la MSCT
    b.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.02))
    b.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    b.set_xlabel(r"$p$", fontsize=7.0, labelpad=0.5)
    b.text(0.05, 0.95, r"$Q^*/Q_{\mathrm{FF}}$", transform=b.transAxes, ha="left", va="top", fontsize=7.0)   # al posto del ylabel
    _axes_style(b)
    b.tick_params(which="major", labelsize=6.0, length=2.4, width=0.6, pad=1)
    b.tick_params(which="minor", length=1.2, width=0.5)
    for s_ in b.spines.values():
        s_.set_linewidth(0.6)

    # (b) -(2 pi/m) Re Gamma^-1(Q, 0) degli stati critici, symlog: lineare fra 0 e LINT, logaritmica sopra
    c = axC
    LINT = 1e-3
    z = np.load(DATI / "pi_statico_critici.npz")
    for p in P_PROFILI:
        xs, p0 = z["xs_" + p], z["p0_" + p]
        q = xs * (np.sqrt(1 + float(p)) - np.sqrt(1 - float(p)))       # Q/k0_F = (Q/Q_FF) Q_FF, Q_FF = kF_up - kF_dn
        y = 4 * np.pi * (1e-5 * (p0.max() - p0) + DELTA)
        m = q <= 1.35
        ls = "-" if float(p) < P_SCAMBIO else (0, (3.5, 1.4))
        c.plot(q[m], y[m], linestyle=ls, color=colp[p], lw=1.0)
    c.set_yscale("symlog", linthresh=LINT, linscale=1.4)
    c.axhline(0, color=GRIGIO, ls=":", lw=0.6, zorder=0)
    c.axhline(LINT, color="#dddddd", lw=0.5, zorder=0)                 # passaggio lineare -> log
    c.set_xlim(0, 1.3)
    c.set_ylim(-4.5e-4, 8.0)
    c.set_xlabel(r"$Q/k^0_{\mathrm{F}}$", labelpad=1)
    c.set_ylabel(r"$-(2\pi/m)\,\mathrm{Re}\,\Gamma^{-1}(Q,0)$", fontsize=7.2, labelpad=1)
    _axes_style(c)
    c.yaxis.set_major_locator(mpl.ticker.FixedLocator([0, 1e-3, 1e-2, 1e-1, 1]))
    c.yaxis.set_major_formatter(mpl.ticker.FixedFormatter(["0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"]))
    c.yaxis.set_minor_locator(mpl.ticker.FixedLocator([2.5e-4, 5e-4, 7.5e-4] + [k * 10.0 ** e for e in (-3, -2, -1, 0)
                                                                                   for k in range(2, 10)]))
    c.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    # etichette dirette: FFLO sotto il minimo (Q*), pBCS sotto la cuspide a Q_FF
    for p in P_PROFILI:
        xs, p0 = z["xs_" + p], z["p0_" + p]
        qff = np.sqrt(1 + float(p)) - np.sqrt(1 - float(p))
        if float(p) < P_SCAMBIO:
            xq, yq = xs[np.argmax(p0)] * qff, 0.0
        else:
            vic = (xs > 0.9) & (xs < 1.1)
            j = np.argmax(np.where(vic, p0, -np.inf))          # cuspide a Q_FF: massimo locale di Pi
            xq, yq = xs[j] * qff, 4 * np.pi * (1e-5 * (p0.max() - p0[j]) + DELTA)
        c.annotate(f"{float(p):.2f}", xy=(xq, yq), xytext=(0, -1.5), textcoords="offset points", color=colp[p],
                   fontsize=5.6, ha="center", va="top")
    c.text(0.985, 0.04, "dashed: pBCS", transform=c.transAxes, ha="right", va="bottom", fontsize=5.6, color="#555555")
    _panel(c, "(b)")
    _salva(fig, "fig1_diagramma_fase")


# ----------------------------------------------------------------------------------------------------------------------------
# Fig. 2: pseudogap a coupling fisso
# ----------------------------------------------------------------------------------------------------------------------------
def _akw(path, kk, nu, gamma):
    c = np.load(path, allow_pickle=True)
    k, wr, re_, im_ = c["k"], c["w"], c["ReS"], c["ImS"]
    mu = float(c["mu_dn"] if "spindown" in os.path.basename(path) else c["mu_up"])
    s0 = float(c["sigma0"])
    keep = k <= kk.max() + 0.3
    k, wr, re_, im_ = k[keep], wr[keep], re_[keep], im_[keep]
    reW = np.array([np.interp(nu, wr[i], re_[i]) for i in range(k.size)])
    imW = np.array([np.interp(nu, wr[i], im_[i]) for i in range(k.size)])
    reK = np.array([np.interp(kk, k, reW[:, j]) for j in range(nu.size)]).T
    imK = np.array([np.interp(kk, k, imW[:, j]) for j in range(nu.size)]).T
    gg = np.abs(imK) + gamma
    return (1 / np.pi) * gg / ((nu[None, :] - (kk[:, None] ** 2 - mu) - (reK - s0)) ** 2 + gg ** 2), mu


NU_MAPPA = np.linspace(-0.3, 0.3, 721)
FINESTRA_K = {"up": (0.80, 1.20), "dn": (0.0, 2.0)}


def spettri():
    f = DATI / "spettri_P0p50.npz"
    if f.exists():
        return dict(np.load(f))
    run = f"out/cluster/P{P_MAPPA:.2f}".replace(".", "p") + "_dfixg"
    up = sorted(glob.glob(f"{run}/iter*/next_cubes/A_komega_spinup_iter*.npz"))[-1]
    o = dict(nu=NU_MAPPA, cubo=up, it=int(re.search(r"iter(\d+)", up).group(1)))
    for spec, spin, kf in (("up", "spinup", np.sqrt(1 + P_MAPPA)), ("dn", "spindown", np.sqrt(1 - P_MAPPA))):
        kk = kf * np.linspace(*FINESTRA_K[spec], 801)
        A, mu = _akw(up.replace("spinup", spin), kk, NU_MAPPA, 0.002)
        o[f"x_{spec}"], o[f"A_{spec}"], o[f"mu_{spec}"], o[f"kf_{spec}"] = kk / kf, A, mu, kf
    np.savez(f, **o)
    return o


def figura_2():
    sp = spettri()
    cs = sorted((dict(np.load(f, allow_pickle=True)) for f in glob.glob(str(DATI / "dos" / "P0p*_dfixg.npz"))),
                key=lambda c: float(c["P"]))
    cs = [c for c in cs if any(abs(float(c["P"]) - p) < 1e-9 for p in P_DOS)]
    # stato critico p_c = 0.40 (g_c(0.40) = coupling dello sweep): in freq. reali P0p40_L6tM it17 (ricetta buona, pin al massimo)
    cs = [dict(np.load(DATI / "dos" / "P0p40_L6tM_critico.npz", allow_pickle=True), critico=True)] + cs
    # colori freddi per le P: le mappe usano magma (toni caldi), plasma si confondeva con la loro scala (utente, 20 nov);
    # nero = stato critico
    PALETTE_DOS = ["#111111", "#1d4f91", "#1a8a8e", "#3fae5a", "#9ccc3c"]
    col = {float(c["P"]): PALETTE_DOS[i] for i, c in enumerate(cs)}

    # quattro riquadri quadrati identici (utente, 20 nov), legenda delle P sotto
    xl, gap = 0.40, 0.10
    wp = (COL - xl - gap - 0.03) / 2
    y_dos, h_dos = 0.45, wp
    y_map, h_map = y_dos + wp + 0.30, wp
    W, H = COL, y_map + wp + 0.04
    fig = plt.figure(figsize=(W, H))
    am = {"up": _assi(fig, W, H, xl, y_map, wp, h_map), "dn": _assi(fig, W, H, xl + wp + gap, y_map, wp, h_map)}
    ad = {"up": _assi(fig, W, H, xl, y_dos, wp, h_dos), "dn": _assi(fig, W, H, xl + wp + gap, y_dos, wp, h_dos)}
    norm = LogNorm(vmin=0.1, vmax=100)
    cmap = mpl.colormaps["magma_r"]
    for (lm, ld), (spec, freccia) in zip((("a", "c"), ("b", "d")), (("up", r"\uparrow"), ("dn", r"\downarrow"))):
        # mappa A(k, nu): k in orizzontale, nu in verticale
        a = am[spec]
        x, A = sp[f"x_{spec}"], sp[f"A_{spec}"]
        qm = a.pcolormesh(x, sp["nu"], np.clip(A.T, norm.vmin, None), norm=norm, cmap=cmap, shading="auto", rasterized=True)
        kf = float(sp[f"kf_{spec}"])
        xx = np.linspace(x.min(), x.max(), 400)
        a.plot(xx, (xx * kf) ** 2 - float(sp[f"mu_{spec}"]), color="#2a7fd4", lw=0.8, ls=(0, (3, 1.6)))
        a.set_xlim(x.min(), x.max())
        a.set_ylim(sp["nu"].min(), sp["nu"].max())
        a.set_xticks([0.9, 1.0, 1.1] if spec == "up" else [0, 0.5, 1.0, 1.5])
        a.set_xlabel(r"$k/k_{\mathrm{F}%s}$" % freccia, labelpad=1)
        _axes_style(a)
        a.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        if spec == "up":
            a.set_ylabel(r"$\nu/E_{\mathrm{F}}$", labelpad=1)
            cax = a.inset_axes([0.07, 0.80, 0.48, 0.035])
            cbar = fig.colorbar(qm, cax=cax, orientation="horizontal")
            cbar.set_ticks([0.1, 1, 10, 100])
            cbar.set_ticklabels(["0.1", "1", "10", "100"])
            cbar.ax.tick_params(labelsize=5.2, length=1.5, width=0.5, pad=1, which="major")
            cbar.ax.tick_params(length=0, which="minor")
            cbar.outline.set_linewidth(0.5)
            cbar.set_label(r"$A\;(E_{\mathrm{F}}^{-1})$", fontsize=5.6, labelpad=1)
        else:
            plt.setp(a.get_yticklabels(), visible=False)
        _panel(a, f"({lm})")
        a.text(0.96, 0.04, r"$A_{%s}(k,\nu)$" % freccia + "\n" + rf"$p={P_MAPPA:.2f}$", transform=a.transAxes, ha="right",
               va="bottom", fontsize=6.2, linespacing=1.15)

        # N(nu): nu in orizzontale, stesso asse y nelle due specie
        d = ad[spec]
        for c in cs:
            P = float(c["P"])
            spesso = abs(P - P_MAPPA) < 1e-9
            critico = bool(c.get("critico", False))
            d.plot(c["nu"], c[f"N_{spec}"], color=col[P], lw=1.4 if spesso else 0.9, zorder=3 if spesso else 2,
                   label=rf"$p_c={P:.2f}$" if critico else rf"$p={P:.2f}$")
        d.axvline(0, color=GRIGIO, lw=0.5, ls=":")
        d.axhline(0.5, color=GRIGIO, lw=0.5, ls=":")
        d.set_xlim(-0.3, 0.3)
        d.set_ylim(0, 0.6)
        d.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        d.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
        d.set_xlabel(r"$\nu/E_{\mathrm{F}}$", labelpad=1)
        _axes_style(d)
        if spec == "up":
            d.set_ylabel(r"$N_\sigma(\nu)$", labelpad=1)
        else:
            plt.setp(d.get_yticklabels(), visible=False)
        _panel(d, f"({ld})")
        d.text(0.96, 0.05, r"$N_{%s}$" % freccia, transform=d.transAxes, ha="right", va="bottom", fontsize=8)
    h_, l_ = ad["dn"].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=((xl + wp + gap / 2) / W, 0.0), ncol=len(l_), fontsize=6.2,
               handlelength=1.3, columnspacing=0.75, handletextpad=0.3, frameon=False)
    _salva(fig, "fig2_pseudogap")


if __name__ == "__main__":
    figura_1()
    figura_2()
