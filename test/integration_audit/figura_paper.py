#!/usr/bin/env python3
"""Figure dell'articolo (29 nov 2026; copia aggiornata di figura_prl.py del 20 nov, che resta com'era).
Cambi: Fig. 2 dalle run in frequenze reali CORRETTE (pkA: bolla che segue i picchi + bolla snella, STOP_TOL 3e-4, tutte
convergenti) invece delle dfixg; P_DOS 0.45/0.50/0.60/0.70 (la 0.70 ora converge); Fig. 3 nuova = confronto fra i due codici
(Matsubara e frequenze reali) sulle due serie a coupling fisso.  Dati in out/figure_paper_20261129/dati (prepara_dati_paper.py,
dos_cache_rf.py).
30 nov (utente): Fig. 1 = solo diagramma di fase (3.375 x 3.0 in, niente inset); il pannello (b) Gamma^-1 e l'inset Q*/Q_FF
vanno in fig_gamma_qstar.{pdf,png}, stessa misura: (a) -(2 pi/m) Re Gamma^-1(Q, 0) degli stati critici, (b) Q*/Q_FF lungo la linea.

Testo originale:
Figure per un articolo a due colonne (20 nov 2026): larghezza di UNA colonna (PRL, 8.6 cm = 3.375 in), font a grandezza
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
H_FIG = 3.0                  # 30 nov (utente): Fig. 1 = solo diagramma di fase + figura a due pannelli Gamma^-1 / Q*, stessa misura
COLOR_SCT = "#E4572E"
COLOR_PSCT = "#18B75F"
COLOR_NSCT = "#B03BE6"
COLOR_THEORY = "#111111"
GRIGIO = "#6b6b6b"

DATI_ART = Path(os.environ.get("FIG_DATI", Path.home() / "Desktop/self-c/FIGUREFIRSTPAPER/data"))
OUT = Path(os.environ.get("PRL_OUT", "out/figure_paper_20261129"))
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
P_MAPPA2 = 0.22                                  # Fig. 2, blocco ln(1/kF a2D) = -1.5 (29 nov): mappe a 0.22
P_DOS2 = (0.20, 0.22, 0.25, 0.30)                 # stesse quattro posizioni di colore del blocco 0.095
P_DOS = (0.45, 0.50, 0.60, 0.70)                 # Fig. 2 (c, d): stesse P nelle due specie (utente, 20 nov); 29 nov: torna la 0.70 (pkA converge a g 0.0998)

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
    spl = PchipInterpolator(P, g)
    pp = np.linspace(P[0], P[-1], 800)
    sct_x, sct_y = spl(pp), pp
    colp = {p: CMAP_P(NORM_P(float(p))) for p in P_PROFILI}

    # 30 nov (utente): il diagramma di fase da solo, legenda delle teorie sopra; Gamma^-1 e Q*/Q_FF (prima pannello (b) e inset,
    # 3.99 in in tutto) stanno in figura_gamma_qstar, stessa misura complessiva
    W, H = COL, H_FIG
    fig = plt.figure(figsize=(W, H))
    xl, wa = 0.42, 2.88
    axA = _assi(fig, W, H, xl, 0.36, wa, H - 0.36 - 0.30)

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
    _label_along(a, psc_x, psc_y, -1.60, "N-FFLO", COLOR_PSCT, offset=6.5, alpha=0.9)
    _label_along(a, nsc2_x, nsc2_y, 1.00, "N-pBCS", COLOR_NSCT, offset=6, alpha=0.8)
    a.text(-1.72, 0.035, "N-FFLO", color=COLOR_NSCT, fontsize=5.6, fontweight="bold", ha="center", va="center", alpha=0.75)
    _label_along(a, sct_x, sct_y, -0.95, "N-FFLO", COLOR_SCT, offset=-6.5)
    _label_along(a, sct_x, sct_y, 1.32, "N-pBCS", COLOR_SCT, offset=-6.5)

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


NU_MAPPA = np.linspace(-0.5, 0.5, 801)                    # 29 nov (utente): +-0.5
NU_DOS, NU_INSET = 1.5, 0.1                                # N(nu): pannello |nu| <= 1.5, inset sullo pseudogap |nu| <= 0.1
FINESTRA_K = {"up": (0.80, 1.20), "dn": (0.0, 2.0)}       # blocco 0.095 (stato critico 0.40)
FINESTRA_K2 = {"up": (0.80, 1.20), "dn": (0.6, 1.4)}      # blocco -1.5 (stato critico 0.20): bande strette (29 nov)


def spettri(P=None, suf="pkA", fin=None):
    """mappe A_sigma(k, nu) dall'ultima cuba della run P0p<P>_<suf> (cache in dati/, rifatta se la finestra in k cambia)"""
    P = P_MAPPA if P is None else P
    fin = FINESTRA_K if fin is None else fin
    tag = f"P{P:.2f}".replace(".", "p") + f"_{suf}"
    f = DATI / f"spettri_{tag}.npz"
    if f.exists():
        o = dict(np.load(f))
        if all(np.isclose(o[f"x_{s}"][0], fin[s][0]) and np.isclose(o[f"x_{s}"][-1], fin[s][1]) for s in ("up", "dn")) \
                and np.isclose(o["nu"][-1], NU_MAPPA[-1]):
            return o
    up = sorted(glob.glob(f"out/cluster/{tag}/iter*/next_cubes/A_komega_spinup_iter*.npz"))[-1]
    o = dict(nu=NU_MAPPA, cubo=up, it=int(re.search(r"iter(\d+)", up).group(1)))
    for spec, spin, kf in (("up", "spinup", np.sqrt(1 + P)), ("dn", "spindown", np.sqrt(1 - P))):
        kk = kf * np.linspace(*fin[spec], 801)
        A, mu = _akw(up.replace("spinup", spin), kk, NU_MAPPA, 0.002)
        o[f"x_{spec}"], o[f"A_{spec}"], o[f"mu_{spec}"], o[f"kf_{spec}"] = kk / kf, A, mu, kf
    np.savez(f, **o)
    return o


def _liscia_rami(y, n=11):
    """solo per il disegno: Savitzky-Golay (n punti, grado 2) su ogni tratto continuo (i NaN separano i tratti); i dati nel txt restano
    quelli grezzi.  Toglie le piccole oscillazioni (~0.01 in nu) del ramo debole dove la gobba e' piatta."""
    from scipy.signal import savgol_filter
    y = np.array(y, float)
    ok = np.isfinite(y)
    out = y.copy()
    i = 0
    while i < y.size:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < y.size and ok[j]:
            j += 1
        if j - i >= n:
            out[i:j] = savgol_filter(y[i:j], n, 2)
        i = j
    return out


def _rami(di, spec, deg=2, nmin=8):
    """ramo principale = picco piu' alto fra nu > 0 e nu < 0 seguito per continuita' (pulito); ramo debole = a ogni k il massimo
    vero (prominenza >= 10%) dal lato opposto al principale, preso su TUTTI i k dove esiste (anche dove sale a gradini, che sono
    strutture di Sigma delle cube: con PCHIP in k e nu e' identico), poi fit polinomiale di grado deg vincolato a (kF, 0), separato
    per k < kF e k > kF, disegnato dall'ultimo k con un picco fino a kF.  -> x, principale, [(x_tratto, fit_tratto), ...], coeff."""
    x = di[f"x_{spec}"]
    pp, nn = di[f"pos_{spec}"], di[f"neg_{spec}"]
    ap = np.where(np.isfinite(pp), di[f"Apos_{spec}"], -np.inf)
    an = np.where(np.isfinite(nn), di[f"Aneg_{spec}"], -np.inf)
    prin = np.where(ap >= an, pp, nn)
    lato_prin = np.sign(prin)
    pt, nt = di.get(f"pos_tutti_{spec}", pp), di.get(f"neg_tutti_{spec}", nn)
    deb = np.where(lato_prin > 0, nt, np.where(lato_prin < 0, pt, np.nan))
    tratti, coef = [], []
    for lato in (x < 1, x > 1):
        m = lato & np.isfinite(deb)
        if m.sum() < nmin:
            continue
        t = x[m] - 1.0
        V = np.stack([t ** (j + 1) for j in range(deg)], axis=1)              # niente termine costante: passa per (kF, 0)
        c = np.linalg.lstsq(V, deb[m], rcond=None)[0]
        # il fit passa per (kF, 0): lo si disegna fino a kF, cosi' i due rami si incontrano nel punto di incrocio
        xx = np.linspace(min(x[m].min(), 1.0), max(x[m].max(), 1.0), 200)
        pol = lambda q: sum(c[j] * (q - 1.0) ** (j + 1) for j in range(deg))
        tratti.append((xx, pol(xx), False))
        # 30 nov (utente: "perche' troncato"): oltre l'ultimo k con un secondo massimo il fit si prolunga fino al bordo della finestra,
        # segnato come ESTRAPOLATO (li' A ha un solo massimo)
        if x[m].min() < 1.0 and x[0] < x[m].min():
            xe = np.linspace(x[0], x[m].min(), 100)
            tratti.append((xe, pol(xe), True))
        if x[m].max() > 1.0 and x[-1] > x[m].max():
            xe = np.linspace(x[m].max(), x[-1], 100)
            tratti.append((xe, pol(xe), True))
        coef.append(c)
    return x, prin, tratti, coef


AVVIO = 0.06         # il ramo deve partire entro |k/kF - 1| <= 0.06


def _picchi_lati(A, nu):
    """per nu > 0 e per nu < 0: (posizione, altezza, prominenza) del massimo locale piu' alto di A(nu) (scipy find_peaks, che non
    conta i bordi); NaN se da quel lato non c'e' un massimo locale"""
    from scipy.signal import find_peaks
    out = []
    for lato in (nu > 0, nu < 0):
        idx = np.flatnonzero(lato)
        a = A[idx]
        p, pr = find_peaks(a, prominence=0)
        if p.size == 0:
            out += [np.nan, np.nan, np.nan]
            continue
        j = int(np.argmax(a[p]))
        out += [float(nu[idx][p[j]]), float(a[p[j]]), float(pr["prominences"][j])]
    return out


def _traccia(x, A, nu, lato, prom=0.1):
    """picco di A(k, nu) sul lato nu > 0 (lato +1) o nu < 0 (-1) seguito per continuita' partendo da kF verso fuori nei due versi:
    a ogni k il massimo locale (prominenza >= prom * altezza) piu' vicino al precedente; il ramo si interrompe al primo k dove
    non c'e' un massimo entro max(0.02, 0.25 |nu_prec|) (il ramo debole salterebbe fra strutture di Sigma).  -> nu, A, prominenza"""
    from scipy.signal import find_peaks
    idx = np.flatnonzero(nu > 0 if lato > 0 else nu < 0)
    out = np.full((3, x.size), np.nan)
    i0 = int(np.argmin(np.abs(x - 1.0)))
    soglia = float(np.clip(20 * (x[1] - x[0]), 0.005, 0.03))          # salto massimo ammesso fra due k vicini, in proporzione al passo
    for i_in, passo in ((i0 if x[i0] < 1 else i0 - 1, -1), (i0 if x[i0] > 1 else i0 + 1, 1)):
        prec, prima, partito = 0.0, None, False
        for i in range(i_in, -1 if passo < 0 else x.size, passo):
            y = A[i][idx]
            p, pr = find_peaks(y, prominence=0)
            ok = pr["prominences"] >= prom * y[p]
            p, prv = p[ok], pr["prominences"][ok]
            c = nu[idx][p]
            if not partito:
                # vicino a kF il picco del lato opposto puo' essere solo una spalla della coda del picco principale: il ramo parte al
                # primo k (entro |k/kF - 1| <= AVVIO) con un massimo vero vicino a nu = 0 (|nu| <= 0.05)
                if abs(x[i] - 1.0) > AVVIO:
                    break
                vic = np.abs(c) <= 0.05
                if not vic.any():
                    continue
                j = int(np.flatnonzero(vic)[np.argmin(np.abs(c[vic]))])
                partito = True
            else:
                if p.size == 0:
                    break
                pend = 0.0 if prima is None else prec - prima                  # previsione lineare dai due punti precedenti
                prev = prec + pend
                j = int(np.argmin(np.abs(c - prev)))
                if abs(c[j] - prev) > max(soglia, 0.3 * abs(prec), 2.0 * abs(pend)):
                    break
            prima, prec = prec, c[j]
            out[:, i] = (prec, y[p[j]], prv[j])
    return out


# 30 nov (coautori): posizione dei due picchi di A(k, nu), a nu > 0 e nu < 0, al variare di k (salta k = kF esatto), da riportare
# sulle mappe insieme alla dispersione libera.  Stessa A delle mappe (allargamento 0.002), griglia in nu piu' fitta vicino a 0.
# 30 nov sera: ricerca dei picchi su |nu| <= 3 (lontano da kF il secondo picco sta oltre la finestra delle mappe, es. +1.03 a 0.7 kF_dn)
NU_PICCHI = np.unique(np.concatenate((np.linspace(-3.0, 3.0, 60001), -np.geomspace(1e-7, 1e-2, 600), np.geomspace(1e-7, 1e-2, 600))))


PROM_MIN = 0.1          # nella figura: picco disegnato se la prominenza e' almeno il 10% della sua altezza (nel txt ci sono tutti)


def dispersioni(P, suf, fin, chiave=""):
    """picchi di A_sigma(k, nu) a nu > 0 e nu < 0 per k nella finestra delle mappe (cache in dati/, anche in .txt)"""
    tag = f"P{P:.2f}".replace(".", "p") + f"_{suf}"
    f = DATI / f"dispersioni{chiave}_{tag}.npz"
    if f.exists():
        o = dict(np.load(f))
        if "tutti" in o and all(np.isclose(o[f"x_{s}"][0], fin[s][0]) and np.isclose(o[f"x_{s}"][-1], fin[s][1]) for s in ("up", "dn")):
            return o
    up = sorted(glob.glob(f"out/cluster/{tag}/iter*/next_cubes/A_komega_spinup_iter*.npz"))[-1]
    o = dict(cubo=up, tracciati=1, tutti=1)
    for spec, spin, kf in (("up", "spinup", np.sqrt(1 + P)), ("dn", "spindown", np.sqrt(1 - P))):
        x = np.linspace(*fin[spec], 401)
        x = x[np.abs(x - 1.0) > 1e-9]                                # k = kF esatto: caso particolare, saltato
        A, mu = _akw(up.replace("spinup", spin), kf * x, NU_PICCHI, 0.002)
        o[f"x_{spec}"], o[f"kf_{spec}"], o[f"mu_{spec}"] = x, kf, mu
        o[f"pos_{spec}"], o[f"Apos_{spec}"], o[f"prpos_{spec}"] = _traccia(x, A, NU_PICCHI, +1)
        o[f"neg_{spec}"], o[f"Aneg_{spec}"], o[f"prneg_{spec}"] = _traccia(x, A, NU_PICCHI, -1)
        tutti = np.array([_picchi_lati(A[i], NU_PICCHI) for i in range(x.size)])          # massimo piu' alto per lato, a ogni k
        ok_p = tutti[:, 2] >= 0.1 * tutti[:, 1]
        ok_n = tutti[:, 5] >= 0.1 * tutti[:, 4]
        o[f"pos_tutti_{spec}"] = np.where(ok_p, tutti[:, 0], np.nan)
        o[f"neg_tutti_{spec}"] = np.where(ok_n, tutti[:, 3], np.nan)
    np.savez(f, **o)
    with open(DATI / f"dispersioni{chiave}_{tag}.txt", "w") as fo:
        fo.write(f"# picchi di A_sigma(k, nu) a nu > 0 (pos) e nu < 0 (neg), stato {tag} ({os.path.basename(up)}), allargamento 0.002,\n"
                 "# |nu| <= 0.5; NaN = nessun massimo locale da quel lato; k = kF esatto saltato.  Unita': E_F = 1, k/kF_sigma.\n"
                 "# A_pos, A_neg = altezza del picco; pr_pos, pr_neg = prominenza (quanto il picco sporge sul fondo, scipy find_peaks).\n"
                 "# Ogni ramo e' seguito per continuita' da kF verso fuori (massimo locale con prominenza >= 10% dell'altezza, il piu' vicino\n"
                 "# al precedente); si interrompe (NaN) dove il picco salta di piu' di max(0.02, 0.25 |nu|) fra due k vicini.\n")
        for spec in ("up", "dn"):
            fo.write(f"# spin {spec}: kF = {o[f'kf_{spec}']:.6f}, mu = {o[f'mu_{spec}']:.6f}\n"
                     "#   k/kF      nu_pos       A_pos      pr_pos      nu_neg       A_neg      pr_neg    xi_libera\n")
            for i, x in enumerate(o[f"x_{spec}"]):
                fo.write(f"{spec} {x:.5f}  {o[f'pos_{spec}'][i]:+.6f} {o[f'Apos_{spec}'][i]:10.4e} {o[f'prpos_{spec}'][i]:10.4e}  "
                         f"{o[f'neg_{spec}'][i]:+.6f} {o[f'Aneg_{spec}'][i]:10.4e} {o[f'prneg_{spec}'][i]:10.4e}  "
                         f"{(x * o[f'kf_{spec}']) ** 2 - o[f'mu_{spec}']:+.6f}\n")
    return o


ZOOM2 = {"up": (0.95, 1.05), "dn": (0.95, 1.05)}      # 30 nov: riquadro di zoom sulle mappe del blocco -1.5 (secondo picco solo vicino a kF)
ZOOM1 = {"up": (0.95, 1.05), "dn": (0.90, 1.10)}      # 30 nov: riquadro di zoom anche nel blocco 0.095 (incrocio dei due rami in kF)
ZNU = 0.06


def spettri_zoom(P, suf, fin, znu=ZNU):
    """mappa A_sigma(k, nu) su una finestra stretta attorno a (kF, 0) per il riquadro di zoom (cache in dati/)"""
    tag = f"P{P:.2f}".replace(".", "p") + f"_{suf}"
    f = DATI / f"spettri_zoom_{tag}.npz"
    if f.exists():
        o = dict(np.load(f))
        if np.isclose(o["nu"][-1], znu) and all(np.isclose(o[f"x_{s}"][0], fin[s][0]) and np.isclose(o[f"x_{s}"][-1], fin[s][1]) for s in ("up", "dn")):
            return o
    up = sorted(glob.glob(f"out/cluster/{tag}/iter*/next_cubes/A_komega_spinup_iter*.npz"))[-1]
    o = dict(nu=np.linspace(-znu, znu, 601), cubo=up)
    for spec, spin, kf in (("up", "spinup", np.sqrt(1 + P)), ("dn", "spindown", np.sqrt(1 - P))):
        x = np.linspace(*fin[spec], 401)
        A, mu = _akw(up.replace("spinup", spin), kf * x, o["nu"], 0.002)
        o[f"x_{spec}"], o[f"A_{spec}"], o[f"mu_{spec}"], o[f"kf_{spec}"] = x, A, mu, kf
    np.savez(f, **o)
    return o


def _dos(suf, Ps):
    cs = sorted((dict(np.load(f, allow_pickle=True)) for f in glob.glob(str(DATI / "dos" / f"P0p*_{suf}.npz"))),
                key=lambda c: float(c["P"]))
    return [c for c in cs if any(abs(float(c["P"]) - p) < 1e-9 for p in Ps)]


def figura_2():
    """29 nov (utente): due blocchi uguali, uno per coupling (mappe A_sigma(k, nu) + N_sigma(nu)), stessi colori nelle due righe
    di N(nu): l'indice della P nel blocco sceglie il colore, la P delle mappe e' la seconda (riga spessa) in entrambi."""
    norm = LogNorm(vmin=0.1, vmax=10)            # 29 nov (utente): 0.1-10, il 99% di A sta sotto 2-9 (satura solo a kF)
    cmap = mpl.colormaps["magma_r"]
    # stato critico p_c = 0.40 (g_c(0.40) = coupling dello sweep): in freq. reali P0p40_L6tM it17 (ricetta buona, pin al massimo)
    crit = dict(np.load(DATI / "dos" / "P0p40_L6tM_critico.npz", allow_pickle=True), critico=True, nero=True)
    # 29 nov (utente): le mappe sono quelle dello STATO CRITICO; a -1.5 non c'e' uno stato critico rf a quel coupling: si usa
    # P0p20_L6tM (critico a p 0.20, g -1.41; Pc(-1.5) ~0.187), come P0p40_L6tM (g +0.113) sta per 0.095
    # 30 nov (utente): niente L6tM (g_c -1.41, coupling diverso): mappe e curva nera = P0p20_gm150 (g -1.50, normale a d 1.9e-4)
    cs2 = _dos("gm150", (0.20, 0.22, 0.25, 0.30, 0.35))
    cs2[0] = dict(cs2[0], nero=True)
    BLOCCHI = [dict(sp=spettri(0.40, "L6tM", FINESTRA_K), di=dispersioni(0.40, "L6tM", FINESTRA_K), zw=ZOOM1,
                    zpos={"up": ([0.21, 0.60, 0.36, 0.37], "basso"), "dn": ([0.62, 0.04, 0.35, 0.38], "alto")},
                    zoom=spettri_zoom(0.40, "L6tM", ZOOM1), dzoom=dispersioni(0.40, "L6tM", ZOOM1, chiave="_zoom"), cs=[crit] + _dos("pkA", P_DOS), yl=(0, 0.6), ins={"up": [0.54, 0.06, 0.42, 0.40], "dn": [0.54, 0.55, 0.42, 0.40]}, xt={"up": [0.9, 1.0, 1.1], "dn": [0, 0.5, 1.0, 1.5]}, tit=r"$\ln(1/k^0_{\mathrm{F}}a_{\mathrm{2D}})=0.095$"),
               dict(sp=spettri(0.20, "gm150", FINESTRA_K2), di=dispersioni(0.20, "gm150", FINESTRA_K2), cs=cs2,
                    # 30 nov: niente riquadro a -1.5: il ramo debole ora copre quasi tutta la finestra e il riquadro lo nascondeva
                    yl=(0, 0.6), ins={"up": [0.54, 0.06, 0.42, 0.38], "dn": [0.54, 0.06, 0.42, 0.36]}, xt={"up": [0.9, 1.0, 1.1], "dn": [0.8, 1.0, 1.2]}, tit=r"$\ln(1/k^0_{\mathrm{F}}a_{\mathrm{2D}})=-1.5$")]
    BLOCCHI = BLOCCHI[::-1]                              # 29 nov (utente): prima il coupling piu' piccolo (-1.5), poi 0.095
    # colori freddi per le P (le mappe usano magma): nero = stato critico; stessi colori, nello stesso ordine, nei due blocchi
    PALETTE_DOS = ["#1d4f91", "#1a8a8e", "#3fae5a", "#9ccc3c"]

    # 29 nov (utente): figura larga (due colonne), le 4 mappe in una riga e le 4 N(nu) sotto; a sinistra 0.095, a destra -1.5
    W = 7.0
    xl, gap, gap2 = 0.42, 0.10, 0.30
    wp = (W - xl - 0.03 - 2 * gap - gap2) / 4
    y_d = 0.66
    y_m = y_d + wp + 0.34
    H = y_m + wp + 0.24
    fig = plt.figure(figsize=(W, H))
    lett_m, lett_d = iter("abcd"), iter("efgh")
    for bi, b in enumerate(BLOCCHI):
        sp, cs = b["sp"], b["cs"]
        cm = [c for c in cs if c.get("nero", False)][0]                     # stato delle mappe (curva nera)
        Pm, lab_m = float(cm["P"]), ("p_c" if cm.get("critico", False) else "p")
        it_n = iter(PALETTE_DOS)
        colc = ["#111111" if c.get("nero", False) else next(it_n) for c in cs]   # colore per posizione, nero = stato delle mappe
        x0 = xl + bi * (2 * wp + gap + gap2)
        am = {"up": _assi(fig, W, H, x0, y_m, wp, wp), "dn": _assi(fig, W, H, x0 + wp + gap, y_m, wp, wp)}
        ad = {"up": _assi(fig, W, H, x0, y_d, wp, wp), "dn": _assi(fig, W, H, x0 + wp + gap, y_d, wp, wp)}
        lm = {s_: next(lett_m) for s_ in ("up", "dn")}
        ld = {s_: next(lett_d) for s_ in ("up", "dn")}
        primo = {"up": bi == 0, "dn": False}             # etichette dell'asse y solo sul primo pannello di ogni riga
        fig.text((x0 + wp + gap / 2) / W, (y_m + wp + 0.06) / H, b["tit"], ha="center", va="bottom", fontsize=8.0)
        for spec, freccia in (("up", r"\uparrow"), ("dn", r"\downarrow")):
            a = am[spec]
            x, A = sp[f"x_{spec}"], sp[f"A_{spec}"]
            qm = a.pcolormesh(x, sp["nu"], np.clip(A.T, norm.vmin, None), norm=norm, cmap=cmap, shading="auto", rasterized=True)
            kf = float(sp[f"kf_{spec}"])
            xx = np.linspace(x.min(), x.max(), 400)
            a.plot(xx, (xx * kf) ** 2 - float(sp[f"mu_{spec}"]), color="#2a7fd4", lw=0.8, ls=(0, (3, 1.6)))
            # 30 nov (coautori): le due dispersioni dei picchi di A (nu > 0 e nu < 0), k = kF esatto saltato
            di = b["di"]
            # 30 nov (utente): ramo principale misurato (pieno); ramo debole come fit liscio vincolato a (kF, 0) (tratteggio fine)
            xr, prin, tratti, _ = _rami(di, spec)
            a.plot(xr, _liscia_rami(prin), "-", color="#19c3a3", lw=0.9, zorder=4)
            for xx, yy, est in tratti:
                a.plot(xx, yy, color="#19c3a3", lw=0.8 if est else 0.9, ls=(0, (2.2, 1.6)) if est else "-", zorder=4)
            a.set_xlim(x.min(), x.max())
            a.set_ylim(sp["nu"].min(), sp["nu"].max())
            a.set_xlabel(r"$k/k_{\mathrm{F}%s}$" % freccia, labelpad=1)
            _axes_style(a)
            a.set_xticks(b["xt"][spec])
            a.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
            if primo[spec]:
                a.set_ylabel(r"$\omega/E_{\mathrm{F}}$", labelpad=1)
            if primo[spec]:                                  # colorbar nel primo pannello
                cax = a.inset_axes([0.22, 0.87, 0.45, 0.035])          # 30 nov: piu' in alto a destra, sopra il ramo debole
                cbar = fig.colorbar(qm, cax=cax, orientation="horizontal")
                cbar.set_ticks([0.1, 1, 10])
                cbar.set_ticklabels(["0.1", "1", "10"])
                cbar.ax.tick_params(labelsize=5.2, length=1.5, width=0.5, pad=1, which="major")
                cbar.ax.tick_params(length=0, which="minor")
                cbar.outline.set_linewidth(0.5)
                cbar.set_label(r"$A\;(E_{\mathrm{F}}^{-1})$", fontsize=5.6, labelpad=1)
            else:
                plt.setp(a.get_yticklabels(), visible=False)
            FONDO = dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.75)   # testo sopra le linee estrapolate
            _panel(a, f"({lm[spec]})", bbox=FONDO, zorder=6)
            if "zoom" in b:
                # 30 nov: riquadro di zoom attorno a (kF, 0), dove vive il secondo picco a -1.5; etichetta spostata in alto a sinistra
                z, dz = b["zoom"], b["dzoom"]
                rq, dove = b["zpos"][spec]
                ins = a.inset_axes(rq)
                ins.pcolormesh(z[f"x_{spec}"], z["nu"], np.clip(z[f"A_{spec}"].T, norm.vmin, None), norm=norm, cmap=cmap, shading="auto",
                               rasterized=True)
                zw = b["zw"]
                xz = np.linspace(*zw[spec], 200)
                ins.plot(xz, (xz * kf) ** 2 - float(z[f"mu_{spec}"]), color="#2a7fd4", lw=0.6, ls=(0, (3, 1.6)))
                xr, prin, tratti, _ = _rami(dz, spec)
                ins.plot(xr, _liscia_rami(prin, n=31), "-", color="#19c3a3", lw=0.8, zorder=4)
                for xx, yy, est in tratti:
                    ins.plot(xx, yy, color="#19c3a3", lw=0.7 if est else 0.8, ls=(0, (2.2, 1.6)) if est else "-", zorder=4)
                ins.set_xlim(*zw[spec])
                ins.set_ylim(-ZNU, ZNU)
                ins.set_xticks([zw[spec][0], 1.0, zw[spec][1]])
                ins.set_yticks([-0.05, 0, 0.05])
                ins.tick_params(which="both", direction="in", labelsize=4.6, length=1.6, width=0.4, pad=1, top=True, right=True)
                ins.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ins.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:g}"))
                for s_ in ins.spines.values():
                    s_.set_linewidth(0.5)
                a.indicate_inset_zoom(ins, edgecolor=GRIGIO, lw=0.5, alpha=0.9)
                if dove == "alto":
                    a.text(0.04, 0.66 if primo[spec] else 0.86, r"$A_{%s}(k,\omega)$" % freccia + "\n" + rf"${lab_m}={Pm:.2f}$",
                           transform=a.transAxes, ha="left", va="top", fontsize=6.2, linespacing=1.15, bbox=FONDO, zorder=6)
                else:
                    a.text(0.96, 0.04, r"$A_{%s}(k,\omega)$" % freccia + "\n" + rf"${lab_m}={Pm:.2f}$", transform=a.transAxes, ha="right",
                           va="bottom", fontsize=6.2, linespacing=1.15, bbox=FONDO, zorder=6)
            else:
                a.text(0.96, 0.04, r"$A_{%s}(k,\omega)$" % freccia + "\n" + rf"${lab_m}={Pm:.2f}$", transform=a.transAxes, ha="right",
                       va="bottom", fontsize=6.2, linespacing=1.15, bbox=FONDO, zorder=6)
            d = ad[spec]
            for c, cc in zip(cs, colc):
                P = float(c["P"])
                critico = bool(c.get("critico", False))
                spesso = bool(c.get("nero", False))
                d.plot(c["nu"], c[f"N_{spec}"], color=cc, lw=1.4 if spesso else 0.9, zorder=3 if spesso else 2,
                       label=rf"$p_c={P:.2f}$" if critico else rf"$p={P:.2f}$")
            d.axvline(0, color=GRIGIO, lw=0.5, ls=":")
            d.axhline(0.5, color=GRIGIO, lw=0.5, ls=":")
            d.set_xlim(-NU_DOS, NU_DOS)                       # 29 nov (utente): range largo + inset sullo pseudogap
            d.set_ylim(*b["yl"])
            d.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1.0))
            d.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1 if b["yl"][1] - b["yl"][0] > 0.4 else 0.05))
            d.set_xlabel(r"$\omega/E_{\mathrm{F}}$", labelpad=1)
            _axes_style(d)
            if primo[spec]:
                d.set_ylabel(r"$N_\sigma(\omega)$", labelpad=1)
            else:
                plt.setp(d.get_yticklabels(), visible=False)
            _panel(d, f"({ld[spec]})")
            d.text(0.19, 0.955, r"$N_{%s}$" % freccia, transform=d.transAxes, ha="left", va="top", fontsize=8)
            ins = d.inset_axes(b["ins"][spec])
            m = np.abs(cs[0]["nu"]) <= NU_INSET
            for c, cc in zip(cs, colc):
                cr = bool(c.get("nero", False))
                ins.plot(c["nu"][m], c[f"N_{spec}"][m], color=cc, lw=1.0 if cr else 0.7, zorder=3 if cr else 2)
            lo = min(float(np.min(c[f"N_{spec}"][m])) for c in cs)
            hi = max(float(np.max(c[f"N_{spec}"][m])) for c in cs)
            ins.set_xlim(-NU_INSET, NU_INSET)
            ins.set_ylim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
            ins.axvline(0, color=GRIGIO, lw=0.4, ls=":")
            _axes_style(ins)
            ins.xaxis.set_major_locator(mpl.ticker.FixedLocator([-NU_INSET, 0, NU_INSET]))
            ins.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:g}"))
            ins.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, prune="both"))   # niente etichette sugli spigoli
            ins.tick_params(which="major", labelsize=4.8, length=1.8, width=0.5, pad=1)
            ins.tick_params(which="minor", length=0.9, width=0.4)
            for s_ in ins.spines.values():
                s_.set_linewidth(0.5)
            xl_ = ins.get_xticklabels()                       # -0.1 e 0.1 dentro la larghezza dell'inset
            xl_[0].set_ha("left")
            xl_[-1].set_ha("right")
        h_, l_ = ad["dn"].get_legend_handles_labels()
        fig.legend(h_, l_, loc="upper center", bbox_to_anchor=((x0 + wp + gap / 2) / W, (y_d - 0.30) / H), ncol=len(l_),
                   fontsize=6.4, handlelength=1.3, columnspacing=0.75, handletextpad=0.3, frameon=False)
    _salva(fig, "fig2_pseudogap")


# ----------------------------------------------------------------------------------------------------------------------------
# Fig. 3: i due codici sulle due serie a coupling fisso (29 nov)
# ----------------------------------------------------------------------------------------------------------------------------
def figura_3():
    z = np.load(DATI / "confronto_serie.npz")
    C = {n: i for i, n in enumerate(z["colonne"])}
    SER = (("gm150", r"$\ln(1/k^0_{\mathrm{F}}a_{\mathrm{2D}})=-1.5$", "#1d4f91"),
           ("pkA", r"$\ln(1/k^0_{\mathrm{F}}a_{\mathrm{2D}})=0.095$", COLOR_SCT))
    W, H = COL, 4.25                                     # 29 nov: senza il pannello di Z (utente)
    fig = plt.figure(figsize=(W, H))
    xl, wa, gap = 0.50, 2.80, 0.10
    aN = _assi(fig, W, H, xl, 2.69, wa, 1.12)
    aG = _assi(fig, W, H, xl, 1.93, wa, 0.70)
    wr = (wa - gap) / 2
    aS = {"up": _assi(fig, W, H, xl, 0.36, wr, 1.20), "dn": _assi(fig, W, H, xl + wr + gap, 0.36, wr, 1.20)}
    # (d, e) smorzamento a kF, Matsubara / frequenze reali, contro w; fino a w = 30 (oltre la Sigma rf finisce a |w| 400-500)
    wg = z["wgam"]
    mw = wg <= 30
    for spec, ax in aS.items():
        for suf, lab, col in SER:
            gm = z[f"gam_{spec}_{suf}"]
            for i in range(gm.shape[0]):
                ax.semilogx(wg[mw], gm[i, mw], "-", color=col, lw=0.7, alpha=0.85)
            P = z[suf][:, C["P"]]
            if suf == "pkA":                     # etichetta diretta della curva piu' lontana da 1
                i = int(np.argmin(gm[:, mw][:, -8:].mean(axis=1)))
                ax.annotate(f"{P[i]:.2f}", xy=(wg[mw][-6], gm[i, mw][-6]), xytext=(0, -3), textcoords="offset points",
                            fontsize=5.6, color=col, ha="center", va="top")
        ax.axhline(1, color=GRIGIO, lw=0.5, ls=":")
        ax.set_xlim(1e-5, 30)
        ax.set_ylim(0.82, 1.075)
        ax.xaxis.set_major_locator(mpl.ticker.FixedLocator([1e-4, 1e-2, 1.0]))
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel(r"$\omega/E_{\mathrm{F}}$", labelpad=1)
        _axes_style(ax)
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.text(0.95, 0.95, r"$\Gamma^{\mathrm{M}}_{%s}/\Gamma^{\mathrm{rf}}_{%s}$" % ((r"\uparrow",) * 2 if spec == "up" else (r"\downarrow",) * 2),
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    aS["up"].set_ylabel(r"damping ratio at $k_{\mathrm{F}}$", labelpad=1, fontsize=7.2)
    plt.setp(aS["dn"].get_yticklabels(), visible=False)
    _panel(aS["up"], "(c)")
    _panel(aS["dn"], "(d)")
    for suf, lab, col in SER:
        a = z[suf]
        P = a[:, C["P"]]
        for spec, mk in (("up", "o"), ("dn", "s")):
            for ax, qM, qP in ((aN, "N0M_", "N0P_"),):
                ax.plot(P, a[:, C[qM + spec]], "-", color=col, lw=0.8, zorder=2)
                ax.plot(P, a[:, C[qM + spec]], mk, ms=3.6, mfc=col, mec=col, mew=0.6, zorder=3)
                ax.plot(P, a[:, C[qP + spec]], mk, ms=6.2, mfc="none", mec=col, mew=0.8, zorder=4)
        aG.plot(P, a[:, C["g_rf_esatto"]] - a[:, C["g_M"]], "D", ms=3.4, mfc=col, mec=col, zorder=3, label=lab)
        aG.plot(P, a[:, C["g_rf_esatto"]] - a[:, C["g_M"]], "-", color=col, lw=0.7, zorder=2)
    for ax in (aN, aG):
        ax.set_xlim(0.15, 0.95)
        _axes_style(ax)
    for ax in (aN,):
        plt.setp(ax.get_xticklabels(), visible=False)
    aN.set_ylim(0.1, 0.52)
    aN.axhline(0.5, color=GRIGIO, lw=0.5, ls=":")
    aN.set_ylabel(r"$N_\sigma(0)$", labelpad=1)
    aG.axhline(0, color=GRIGIO, lw=0.5, ls=":")
    aG.set_ylim(-0.008, 0.024)
    aG.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.01))
    aG.set_ylabel(r"$\Delta g$", labelpad=1)
    aG.set_xlabel(r"$p$", labelpad=0)
    # legenda: serie (colore), specie (forma), codice (pieno/vuoto)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=0.8, marker="o", ms=3.6, label=l) for _, l, c in SER]
    h += [Line2D([], [], ls="", marker="o", ms=4, mfc=GRIGIO, mec=GRIGIO, label=r"$\uparrow$"),
          Line2D([], [], ls="", marker="s", ms=4, mfc=GRIGIO, mec=GRIGIO, label=r"$\downarrow$"),
          Line2D([], [], ls="", marker="o", ms=3.6, mfc="black", mec="black", label="Matsubara"),
          Line2D([], [], ls="", marker="o", ms=6.2, mfc="none", mec="black", mew=0.8, label="real frequency")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=((xl + wa / 2) / W, 1.0), ncol=3, fontsize=6.0, handlelength=1.6,
               columnspacing=0.9, handletextpad=0.35, labelspacing=0.25, frameon=False)
    _panel(aN, "(a)")
    _panel(aG, "(b)", y=0.92)
    aG.text(0.985, 0.88, r"$g_{\mathrm{rf}}-g_{\mathrm{M}}$ at the same $d^*$", transform=aG.transAxes, ha="right", va="top",
            fontsize=5.8, color="#444444")
    _salva(fig, "fig3_due_codici")


# ----------------------------------------------------------------------------------------------------------------------------
# Figura a due pannelli (30 nov, utente: "due fig, phase diag e un'altra con due pannelli"), stessa misura della Fig. 1
#   (a) -(2 pi/m) Re Gamma^-1(Q, 0) degli stati critici (era il pannello (b) della Fig. 1)
#   (b) Q*/Q_FF lungo la linea critica SCT (era l'inset della Fig. 1)
# ----------------------------------------------------------------------------------------------------------------------------
def _allinea_ylabel(fig, assi, pad_pt=2.0):
    """ylabel di assi con stessa x e larghezza alla stessa distanza dal bordo, fuori dalle etichette dei tick piu' larghe"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    x0 = min(t.get_window_extent(r).x0 for a in assi for t in a.get_yticklabels() if t.get_text() and t.get_visible())
    for a in assi:
        bb = a.get_window_extent(r)
        a.yaxis.set_label_coords((x0 - pad_pt * fig.dpi / 72.0 - bb.x0) / bb.width, 0.5)


def figura_gamma_qstar():
    P = np.array(sorted(SCT))
    qs = np.array([SCT[p][1] for p in P])
    colp = {p: CMAP_P(NORM_P(float(p))) for p in P_PROFILI}
    W, H = COL, H_FIG
    fig = plt.figure(figsize=(W, H))
    xl, wa = 0.42, 2.88
    c = _assi(fig, W, H, xl, 1.62, wa, H - 1.62 - 0.06)
    b = _assi(fig, W, H, xl, 0.34, wa, 0.90)

    # (a) symlog: lineare fra 0 e LINT, logaritmica sopra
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
    c.set_ylabel(r"$-(2\pi/m)\,\mathrm{Re}\,\Gamma^{-1}(Q,0)$", fontsize=7.2)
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
    _panel(c, "(a)")

    # (b) Q*/Q_FF lungo la linea critica: ramo FFLO; oltre il cerchio vuoto (cambio FFLO -> pBCS) il minimo e' a Q = 0
    ffl = qs > 0.5
    b.axvspan(P_SCAMBIO, 1.0, color="#f1eeee", lw=0, zorder=0)
    b.axhline(1.0, color=GRIGIO, ls="--", lw=0.8, zorder=1)
    b.plot(P[ffl], qs[ffl], "-", color=COLOR_SCT, lw=1.2, zorder=3)
    b.plot(P[ffl], qs[ffl], "o", ms=3.6, mfc=COLOR_SCT, mec="white", mew=0.5, zorder=4)
    b.plot([P_SCAMBIO], [1.0], "o", ms=4.4, mfc="white", mec=COLOR_SCT, mew=1.2, zorder=5)
    b.text(0.5 * (P_SCAMBIO + 1.0), 1.034, "pBCS", ha="center", va="center", fontsize=7.0, color="#444444")
    b.set_xlim(0.0, 1.0)
    b.set_ylim(0.994, 1.068)
    b.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    b.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.02))
    b.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    b.set_xlabel(r"$p$", labelpad=1)
    b.set_ylabel(r"$Q^*/Q_{\mathrm{FF}}$")
    _axes_style(b)
    _panel(b, "(b)")
    _allinea_ylabel(fig, (c, b))
    _salva(fig, "fig_gamma_qstar")


if __name__ == "__main__":
    figura_1()
    figura_2()
    figura_gamma_qstar()
    # figura_3(): tolta dall'articolo (utente, 29 nov), resta qui solo come codice
