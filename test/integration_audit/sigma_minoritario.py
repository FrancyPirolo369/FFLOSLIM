#!/usr/bin/env python3
"""-Im Sigma del minoritario a kF e sua derivata logaritmica, sugli stati della linea critica (13 nov 2026).
  matsubara: ciclo sct_poli (storie poliKL), asse immaginario, solo i nodi in w dove Sigma e' calcolata;
  reali:     pipeline in frequenze reali, ultima cuba di ogni run finale, Sigma ritardata a w > 0 (righe in k interpolate a kF).
Sull'asse reale un liquido di Fermi ha -Im Sigma^R ~ w^2 (in 2D con un ln), su quello immaginario ~ w: i riferimenti sono diversi.
Una potenza |w|^a con a < 1 ha lo stesso esponente sui due assi.
Uso (radice di SLIM): python3 test/integration_audit/sigma_minoritario.py [matsubara|reali]   (senza argomento: tutte e due)
Uscite: out/matsubara_buono/linea_critica_20261113/sigma_minoritario[_reali].{png,pdf}"""
import glob
import os
import sys

for k_, v_ in (("KR", "32"), ("NKT", "44"), ("WT_MAX", "2000"), ("NWT", "70"), ("QMAX", "60"), ("NQH", "20")):
    os.environ.setdefault(k_, v_)
sys.path[:0] = ["test", "test/integration_audit"]
_arg = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/matsubara_buono/linea_critica_20261113"
WMAX = 5e-2                                          # fine del plateau a 1/2 sul ramo FFLO
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 11.5, "axes.labelsize": 13.0, "xtick.labelsize": 11.0, "ytick.labelsize": 11.0,
    "legend.fontsize": 9.5, "axes.linewidth": 1.1, "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "legend.frameon": False})
CMAP = mpl.colormaps["viridis"]
colore = lambda P: CMAP(0.05 + 0.85 * (P - 0.10) / (0.97 - 0.10))       # stesso colore per la stessa P nelle due figure
MATS = [0.10, 0.20, 0.30, 0.40, 0.65, 0.75, 0.85, 0.90, 0.95, 0.97]
PIPE = {0.10: "P0p10_d1e6x", 0.20: "P0p20_d1e6x", 0.30: "P0p30_d1e6x", 0.40: "P0p40_d1e6x", 0.50: "P0p50_v30L", 0.65: "P0p65_v30L",
        0.70: "P0p70_v30L", 0.75: "P0p75_v30L", 0.80: "P0p80_v30L", 0.85: "P0p85_cvugtO", 0.90: "P0p90_hp10drgtO",
        0.95: "P0p95_hp10drsgt", 0.97: "P0p97_m67ysgtLO"}


def stile(ax):
    ax.minorticks_on()
    ax.tick_params(direction="in", top=True, right=True, which="major", length=6, width=1.1)
    ax.tick_params(direction="in", top=True, right=True, which="minor", length=3, width=0.9)
    for s in ax.spines.values():
        s.set_linewidth(1.1)


def figura(curve, ylab, rif, ylim_e, nome):
    """curve: [(P, w, y)] con y = -Im Sigma > 0 sui nodi w; pendenza da differenze centrate su due passi"""
    fig, axs = plt.subplots(2, 1, figsize=(4.6, 6.6), sharex=True, gridspec_kw=dict(hspace=0.06))
    ymin, ymax = np.inf, 0.0
    for P, w, y in curve:
        m = (w <= WMAX * 1.6) & (y > 0)
        w, y = w[m], y[m]
        axs[0].loglog(w, y, color=colore(P), lw=1.8, label=f"{P:.2f}")
        ymin, ymax = min(ymin, y.min()), max(ymax, y[w <= WMAX].max())
        e = (np.log(y[2:]) - np.log(y[:-2])) / (np.log(w[2:]) - np.log(w[:-2]))
        axs[1].semilogx(w[1:-1], e, color=colore(P), lw=1.8)
    a, b = axs
    a.set(ylabel=ylab, xlim=(curve[0][1].min() if curve[0][1].min() > 0 else 1e-7, WMAX), ylim=(0.6 * ymin, 2.0 * ymax))
    for v, t in rif:
        b.axhline(v, color="0.6", lw=0.9, ls="--", zorder=0)
        b.text(a.get_xlim()[0] * 1.6, v + 0.03, t, color="0.45", fontsize=9.5)
    b.set(xlabel=r"$\omega / E_F$", ylabel=r"$d\ln(-\mathrm{Im}\,\Sigma_{\downarrow}) / d\ln\omega$", ylim=ylim_e)
    stile(a)
    stile(b)
    a.legend(title=r"$p$", loc="upper left", ncol=2, fontsize=8.6, title_fontsize=9.5, handlelength=1.6, columnspacing=1.0)
    fig.subplots_adjust(left=0.2, right=0.96, top=0.98, bottom=0.08)
    f = f"{OUT}/{nome}.png"
    fig.savefig(f, dpi=200)
    fig.savefig(f[:-4] + ".pdf")
    plt.close(fig)
    print(f)


def matsubara():
    import sct_poli as sp
    import sct_radiale as sr
    curve = []
    for P in MATS:
        z = np.load(f"out/report_20261103/mini_sct/M{P:.2f}poliKL.npz")
        kd = np.sqrt(1 - P)
        st = sp.Stato(sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd), kd)
        curve.append((P, sp.WT, -st.Dl(sp.WT).imag))
    figura(curve, r"$-\mathrm{Im}\,\Sigma_{\downarrow}(k_{F\downarrow}, i\omega)$", [(1.0, "1"), (0.5, "1/2")], (0.3, 1.12), "sigma_minoritario")


def reali():
    from static_gamma import load_cube
    curve = []
    # da 1e-4: sotto, le cube (eta 1e-5, primo nodo 1e-6) danno pendenze che saltano di +-1 da un punto all'altro (13 nov)
    wr = np.geomspace(1e-4, 0.1, 25)                   # 8 punti per decade: le cube hanno ~750 nodi irregolari, si ricampiona in log
    for P, run in sorted(PIPE.items()):
        f = sorted(glob.glob(f"out/cluster/{run}/iter*/next_cubes/A_komega_spindown*.npz"))
        if not f:
            print(f"P {P:.2f}: nessuna cuba di {run}")
            continue
        cb = load_cube(f[-1])
        kd = np.sqrt(cb["mu_dn"])
        i = int(np.clip(np.searchsorted(cb["k"], kd) - 1, 0, cb["k"].size - 2))
        t = (kd - cb["k"][i]) / (cb["k"][i + 1] - cb["k"][i])
        y = np.zeros_like(wr)
        for j, c in ((i, 1 - t), (i + 1, t)):           # le due righe che stanno attorno a kF, interpolate in k
            w, im = cb["w"][j], cb["ImS"][j]
            p = w > 0
            y += c * np.exp(np.interp(np.log(wr), np.log(w[p]), np.log(np.maximum(-im[p], 1e-300))))
        curve.append((P, wr, y))
    figura(curve, r"$-\mathrm{Im}\,\Sigma^{R}_{\downarrow}(k_{F\downarrow}, \omega)$", [(2.0, "2"), (1.0, "1"), (0.5, "1/2")], (0.3, 2.3),
           "sigma_minoritario_reali")


def reali_iw():
    """la Sigma della pipeline portata sull'asse immaginario con la trasformata spettrale esatta delle righe (static_gamma.sigma_iw_rows):
    stesso asse e stessi riferimenti della figura di Matsubara, confronto diretto"""
    from static_gamma import load_cube, sigma_iw_rows
    curve = []
    wi = np.geomspace(1e-7, 0.1, 49)
    for P, run in sorted(PIPE.items()):
        f = sorted(glob.glob(f"out/cluster/{run}/iter*/next_cubes/A_komega_spindown*.npz"))
        if not f:
            continue
        cb = load_cube(f[-1])
        kd = np.sqrt(cb["mu_dn"])
        i = int(np.clip(np.searchsorted(cb["k"], kd) - 1, 0, cb["k"].size - 2))
        t = (kd - cb["k"][i]) / (cb["k"][i + 1] - cb["k"][i])
        S = sigma_iw_rows(cb["w"][i:i + 2], cb["ImS"][i:i + 2], wi)
        curve.append((P, wi, -((1 - t) * S[0] + t * S[1]).imag))
    figura(curve, r"$-\mathrm{Im}\,\Sigma_{\downarrow}(k_{F\downarrow}, i\omega)$", [(1.0, "1"), (0.5, "1/2")], (0.3, 1.12),
           "sigma_minoritario_reali_iw")


def _fit(w, y, a, b):
    m = (w >= a) & (w <= b)
    p = np.polyfit(np.log(w[m]), np.log(y[m]), 1)
    return p[0], np.exp(p[1])


def _finestra(w, y, dec=1.5, da=1e-4, fino=5e-2):
    """finestra di dec decadi, fra da e fino, dove la pendenza locale varia meno: il plateau"""
    e = np.gradient(np.log(y), np.log(w))
    best = None
    for a in np.geomspace(da, fino / 10 ** dec, 30):
        m = (w >= a) & (w <= a * 10 ** dec)
        if m.sum() >= 5 and (best is None or np.std(e[m]) < best[0]):
            best = (np.std(e[m]), a)
    return best[1], best[1] * 10 ** dec


def fit_ffl():
    """ramo FFLO: -Im Sigma_dn(kF, iw) = A w^alfa nel plateau (1.5 decadi dove la pendenza e' piu' costante, sopra 1e-4),
    Matsubara contro pipeline portata sull'asse immaginario; pannello in basso: alfa(P)"""
    import sct_poli as sp
    import sct_radiale as sr
    from static_gamma import load_cube, sigma_iw_rows
    wi = np.geomspace(1e-7, 0.1, 97)
    dati = {"Matsubara": {}, "frequenze reali": {}}
    for P in (0.10, 0.20, 0.30, 0.40):
        z = np.load(f"out/report_20261103/mini_sct/M{P:.2f}poliKL.npz")
        kd = np.sqrt(1 - P)
        st = sp.Stato(sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd), kd)
        dati["Matsubara"][P] = (sp.WT, -st.Dl(sp.WT).imag)
    for P in (0.10, 0.20, 0.30, 0.40, 0.50):
        cb = load_cube(sorted(glob.glob(f"out/cluster/{PIPE[P]}/iter*/next_cubes/A_komega_spindown*.npz"))[-1])
        kd = np.sqrt(cb["mu_dn"])
        i = int(np.clip(np.searchsorted(cb["k"], kd) - 1, 0, cb["k"].size - 2))
        t = (kd - cb["k"][i]) / (cb["k"][i + 1] - cb["k"][i])
        S = sigma_iw_rows(cb["w"][i:i + 2], cb["ImS"][i:i + 2], wi)
        dati["frequenze reali"][P] = (wi, -((1 - t) * S[0] + t * S[1]).imag)
    fig = plt.figure(figsize=(8.6, 6.9))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1), hspace=0.32, wspace=0.08, left=0.1, right=0.97, top=0.96, bottom=0.09)
    alfa = {}
    for j, (nome, d) in enumerate(dati.items()):
        ax = fig.add_subplot(gs[0, j])
        alfa[nome] = {}
        for P, (w, y) in d.items():
            m = (w >= 1e-6) & (w <= WMAX)
            ax.loglog(w[m], y[m], color=colore(P), lw=1.8, label=f"{P:.2f}")
            a_, b_ = _finestra(w, y)
            al, A = _fit(w, y, a_, b_)
            alfa[nome][P] = al
            xx = np.geomspace(a_, b_, 20)
            ax.loglog(xx, 1.35 * A * xx ** al, color="k", lw=1.0, ls="--")
            xm = np.sqrt(a_ * b_)
            ax.text(xm, 2.6 * A * xm ** al, f"{al:.2f}", fontsize=8.5, ha="center", va="bottom")
        ax.set(xlim=(1e-6, WMAX), ylim=(1e-6, 3.0), xlabel=r"$\omega / E_F$", title=nome)
        if j == 0:
            ax.set_ylabel(r"$-\mathrm{Im}\,\Sigma_{\downarrow}(k_{F\downarrow}, i\omega)$")
            ax.legend(title=r"$p$", loc="upper left", fontsize=8.6, title_fontsize=9.5, handlelength=1.6)
        else:
            ax.set_yticklabels([])
        stile(ax)
    ax = fig.add_subplot(gs[1, :])
    for v, t in ((0.5, "1/2"), (2 / 3, "2/3")):
        ax.axhline(v, color="0.6", lw=0.9, ls="--", zorder=0)
        ax.text(0.08, v + 0.008, t, color="0.45", fontsize=9.5)
    for nome, mk, mf in (("Matsubara", "o", "k"), ("frequenze reali", "s", "white")):
        P_ = np.array(sorted(alfa[nome]))
        ax.plot(P_, [alfa[nome][p] for p in P_], marker=mk, ms=7, mfc=mf, mec="k", color="k", lw=1.2, label=nome)
    ax.set(xlabel=r"$p$", ylabel=r"esponente $\alpha$", xlim=(0.07, 0.53), ylim=(0.4, 0.78))
    ax.legend(loc="upper right", fontsize=9.5, bbox_to_anchor=(1.0, 0.98))
    stile(ax)
    f = f"{OUT}/sigma_minoritario_fit.png"
    fig.savefig(f, dpi=200)
    fig.savefig(f[:-4] + ".pdf")
    plt.close(fig)
    for nome in alfa:
        print(nome, " ".join(f"{p:.2f}: {a:.3f}" for p, a in sorted(alfa[nome].items())))
    print(f)


if __name__ == "__main__":
    scelta = _arg or ["matsubara", "reali"]
    if "matsubara" in scelta:
        matsubara()
    if "reali" in scelta:
        reali()
    if "reali_iw" in scelta or not _arg:
        reali_iw()
    if "fit" in scelta or not _arg:
        fit_ffl()
