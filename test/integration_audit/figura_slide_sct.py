#!/usr/bin/env python3
"""Figure per le due slide SCT della presentazione (20 nov 2026), una per pannello, alla grandezza finale sulla slide (pannello
largo 5.3 cm): stessi dati e colori di figura_prl.py, impaginazione per pannelli a tre colonne della presentazione.
  slide_fase.pdf     diagramma di fase SCT con MSCT, NSCT, mean-field, weak-coupling
  slide_gamma.pdf    -(2 pi/m) Re Gamma^-1(Q, 0) degli stati critici (symlog) + Q*/Q_FF lungo la linea
  slide_akw.pdf      A_up e A_dn(k, nu) a p = 0.50 (frequenze reali), una sopra l'altra
  slide_dos.pdf      N_up e N_dn(nu) per p_c = 0.40 e lo sweep a coupling fisso
Uso (da X_FFLO_SLIM): python3 test/integration_audit/figura_slide_sct.py  -> out/figure_prl_20261120/slide/"""
import glob
import sys

sys.path.insert(0, "test/integration_audit")
import numpy as np                                                  # noqa: E402
import matplotlib as mpl                                            # noqa: E402
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.colors import LogNorm                               # noqa: E402
from scipy.interpolate import PchipInterpolator                     # noqa: E402

import figura_prl as F                                              # noqa: E402

mpl.rcParams.update({"font.size": 6.4, "axes.labelsize": 6.8, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
                     "legend.fontsize": 5.6, "axes.linewidth": 0.7, "lines.linewidth": 1.1})
OUT = F.OUT / "slide"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1.97, 2.05                                                   # pollici: pannello 5.3 cm meno i margini


def stile(ax):
    ax.minorticks_on()
    ax.tick_params(direction="in", top=True, right=True, which="major", length=2.6, width=0.6, pad=1.5)
    ax.tick_params(direction="in", top=True, right=True, which="minor", length=1.3, width=0.5)
    for s in ax.spines.values():
        s.set_linewidth(0.7)


def salva(fig, nome):
    fig.savefig(OUT / f"{nome}.pdf", facecolor="white")
    fig.savefig(OUT / f"{nome}.png", dpi=400, facecolor="white")
    plt.close(fig)
    print(OUT / f"{nome}.pdf")


def fase(W=1.75, H=1.86, nome="slide_fase", ax=(0.30, 0.27, 1.38, 1.30), leg_fs=5.0, lab_fs=4.5):
    psc_x, psc_y = F._load_multi(F.DATI_ART / "phase_diagram_NSCTMFS.txt", 2, 3)
    nsc1_x, nsc1_y = F._load_multi(F.DATI_ART / "phase_diagram_nsc_new_run.txt", 2, 3)
    nsc2_x, nsc2_y = F._load_multi(F.DATI_ART / "phase_diag_nsc_branch2.txt", 2, 3)
    wc_x, wc_y = F._load_2col(F.DATI_ART / "phase_diagram_2d_weak_coupling.txt")
    e0 = np.linspace(1e-5, 1, 8000)
    mf_x, mf_y = 0.5 * np.log(e0 / 2.0), e0 * np.sqrt(2.0 / e0 - 1.0)
    P = np.array(sorted(F.SCT))
    spl = PchipInterpolator(P, np.array([F.SCT[p][0] for p in P]))
    pp = np.linspace(P[0], P[-1], 800)
    sx, sy = spl(pp), pp
    fig = plt.figure(figsize=(W, H))
    a = F._assi(fig, W, H, *ax)
    al = 0.55
    a.plot(sx, sy, "-", lw=1.9, color=F.COLOR_SCT, zorder=6, label="SCT")
    a.plot(psc_x, psc_y, "-", lw=1.6, color=F.COLOR_PSCT, alpha=al, zorder=4, label="MSCT")
    a.plot(nsc1_x, nsc1_y, "--", lw=1.3, color=F.COLOR_NSCT, alpha=al, label="NSCT")
    a.plot(nsc2_x, nsc2_y, "--", lw=1.3, color=F.COLOR_NSCT, alpha=al)
    a.plot(mf_x, mf_y, ":", lw=1.1, color=F.COLOR_THEORY, alpha=0.95 * al, zorder=5, label="mean-field")
    a.plot(wc_x, wc_y, "-.", lw=1.2, color=F.COLOR_THEORY, alpha=al, label="weak-coupling")
    a.plot([float(spl(F.P_SCAMBIO))], [F.P_SCAMBIO], "o", ms=3.4, mfc="white", mec=F.COLOR_SCT, mew=1.0, zorder=9)
    a.set_xlim(-3.45, 2.05)
    a.set_ylim(0.0, 0.97)
    a.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1.0))
    a.set_xlabel(r"$\ln\!\left(1/k^0_{\mathrm{F}} a_{\mathrm{2D}}\right)$", labelpad=1)
    a.set_ylabel(r"$p$", labelpad=1)
    stile(a)
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=((ax[0] + ax[2] / 2) / W, 1.0), ncol=3, fontsize=leg_fs, handlelength=1.5,
               columnspacing=0.6, handletextpad=0.3, labelspacing=0.2, frameon=False)
    F._label_along(a, psc_x, psc_y, -1.60, "N-FFLO", F.COLOR_PSCT, offset=4.6, fontsize=lab_fs, alpha=0.9)
    F._label_along(a, nsc2_x, nsc2_y, 1.00, "N-pBCS", F.COLOR_NSCT, offset=4.6, fontsize=lab_fs, alpha=0.8)
    F._label_along(a, sx, sy, -0.95, "N-FFLO", F.COLOR_SCT, offset=-4.6, fontsize=lab_fs)
    F._label_along(a, sx, sy, 1.30, "N-pBCS", F.COLOR_SCT, offset=-4.6, fontsize=lab_fs)
    salva(fig, nome)


def gamma(W=1.75, H=1.86, nome="slide_gamma", c_ax=(0.38, 0.90, 1.08, 0.84), cb_ax=(1.50, 0.90, 0.045, 0.84),
          b_ax=(0.38, 0.22, 1.08, 0.44)):
    P = np.array(sorted(F.SCT))
    qs = np.array([F.SCT[p][1] for p in P])
    colp = {p: F.CMAP_P(F.NORM_P(float(p))) for p in F.P_PROFILI}
    z = np.load(F.DATI / "pi_statico_critici.npz")
    fig = plt.figure(figsize=(W, H))
    c = F._assi(fig, W, H, *c_ax)
    cax = F._assi(fig, W, H, *cb_ax)
    b = F._assi(fig, W, H, *b_ax)
    LINT = 1e-3
    for p in F.P_PROFILI:
        xs, p0 = z["xs_" + p], z["p0_" + p]
        q = xs * (np.sqrt(1 + float(p)) - np.sqrt(1 - float(p)))
        y = 4 * np.pi * (1e-5 * (p0.max() - p0) + F.DELTA)
        m = q <= 1.35
        c.plot(q[m], y[m], linestyle="-" if float(p) < F.P_SCAMBIO else (0, (3.0, 1.2)), color=colp[p], lw=0.9)
    c.set_yscale("symlog", linthresh=LINT, linscale=1.4)
    c.axhline(0, color=F.GRIGIO, ls=":", lw=0.5, zorder=0)
    c.axhline(LINT, color="#dddddd", lw=0.4, zorder=0)
    c.set_xlim(0, 1.3)
    c.set_ylim(-4.5e-4, 8.0)
    c.set_xlabel(r"$Q/k^0_{\mathrm{F}}$", labelpad=0.5)
    c.set_ylabel(r"$-\frac{2\pi}{m}\mathrm{Re}\,\Gamma^{-1}(Q,0)$", labelpad=1)
    stile(c)
    c.yaxis.set_major_locator(mpl.ticker.FixedLocator([0, 1e-3, 1e-2, 1e-1, 1]))
    c.yaxis.set_major_formatter(mpl.ticker.FixedFormatter(["0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1$"]))
    c.yaxis.set_minor_locator(mpl.ticker.FixedLocator([2.5e-4, 5e-4, 7.5e-4] + [k * 10.0 ** e for e in (-3, -2, -1, 0)
                                                                                   for k in range(2, 10)]))
    c.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.4))
    c.text(0.97, 0.05, "dashed: pBCS", transform=c.transAxes, ha="right", va="bottom", fontsize=4.9, color="#555555")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=F.NORM_P, cmap=F.CMAP_P), cax=cax)
    cb.set_ticks([0.1, 0.5, 0.9])
    cb.ax.tick_params(labelsize=5.2, length=1.6, width=0.5, pad=1, which="major")
    cb.ax.tick_params(length=0, which="minor")
    cb.outline.set_linewidth(0.5)
    cb.ax.set_title(r"$p$", fontsize=6.2, pad=1.5)
    # Q*/Q_FF lungo la linea critica
    ffl = qs > 0.5
    b.axvspan(F.P_SCAMBIO, 1.0, color="#f1eeee", lw=0, zorder=0)
    b.axhline(1.0, color=F.GRIGIO, ls="--", lw=0.6, zorder=1)
    b.plot(P[ffl], qs[ffl], "-", color=F.COLOR_SCT, lw=0.9, zorder=3)
    b.plot(P[ffl], qs[ffl], "o", ms=2.0, mfc=F.COLOR_SCT, mec="white", mew=0.3, zorder=4)
    b.plot([F.P_SCAMBIO], [1.0], "o", ms=2.8, mfc="white", mec=F.COLOR_SCT, mew=0.8, zorder=5)
    b.text(0.775, 1.033, "pBCS", ha="center", va="center", fontsize=5.4, color="#444444")
    b.set_xlim(0.0, 1.0)
    b.set_ylim(0.994, 1.066)
    b.yaxis.set_major_locator(mpl.ticker.FixedLocator([1.00, 1.03, 1.06]))
    b.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
    b.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    b.set_xlabel(r"$p$", labelpad=0.5)
    b.set_ylabel(r"$Q^*/Q_{\mathrm{FF}}$", labelpad=1)
    stile(b)
    salva(fig, nome)


def akw():
    sp = F.spettri()
    fig = plt.figure(figsize=(W, H))
    norm = LogNorm(vmin=0.1, vmax=100)
    cmap = mpl.colormaps["magma_r"]
    for i, (spec, freccia) in enumerate((("up", r"\uparrow"), ("dn", r"\downarrow"))):
        a = F._assi(fig, W, H, 0.36, 1.12 - 0.88 * i, 1.55, 0.66)
        x, A = sp[f"x_{spec}"], sp[f"A_{spec}"]
        qm = a.pcolormesh(x, sp["nu"], np.clip(A.T, norm.vmin, None), norm=norm, cmap=cmap, shading="auto", rasterized=True)
        kf = float(sp[f"kf_{spec}"])
        xx = np.linspace(x.min(), x.max(), 400)
        a.plot(xx, (xx * kf) ** 2 - float(sp[f"mu_{spec}"]), color="#2a7fd4", lw=0.7, ls=(0, (3, 1.6)))
        a.set_xlim(x.min(), x.max())
        a.set_ylim(sp["nu"].min(), sp["nu"].max())
        a.set_xticks([0.9, 1.0, 1.1] if spec == "up" else [0, 0.5, 1.0, 1.5])
        a.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        a.set_xlabel(r"$k/k_{\mathrm{F}%s}$" % freccia, labelpad=0.5)
        a.set_ylabel(r"$\omega/E_{\mathrm{F}}$", labelpad=0.5)
        stile(a)
        a.text(0.96, 0.06, r"$A_{%s}$" % freccia, transform=a.transAxes, ha="right", va="bottom", fontsize=7.0)
    cax = fig.add_axes([0.36 / W, 1.86 / H, 0.95 / W, 0.035 / H])
    cb = fig.colorbar(qm, cax=cax, orientation="horizontal")
    cb.ax.xaxis.set_ticks_position("top")
    cb.set_ticks([0.1, 1, 10, 100])
    cb.set_ticklabels(["0.1", "1", "10", "100"])
    cb.ax.tick_params(labelsize=5.0, length=1.4, width=0.5, pad=0.8, which="major")
    cb.ax.tick_params(length=0, which="minor")
    cb.outline.set_linewidth(0.5)
    fig.text(1.38 / W, 1.88 / H, r"$A\;(E_{\mathrm{F}}^{-1})$, $p=0.50$", fontsize=5.6, ha="left", va="center")
    salva(fig, "slide_akw")


def dos():
    cs = sorted((dict(np.load(f, allow_pickle=True)) for f in glob.glob(str(F.DATI / "dos" / "P0p*_dfixg.npz"))),
                key=lambda c: float(c["P"]))
    cs = [c for c in cs if any(abs(float(c["P"]) - p) < 1e-9 for p in F.P_DOS)]
    cs = [dict(np.load(F.DATI / "dos" / "P0p40_L6tM_critico.npz", allow_pickle=True), critico=True)] + cs
    pal = ["#111111", "#1d4f91", "#1a8a8e", "#3fae5a", "#9ccc3c"]
    fig = plt.figure(figsize=(W, H))
    for i, (spec, freccia) in enumerate((("up", r"\uparrow"), ("dn", r"\downarrow"))):
        d = F._assi(fig, W, H, 0.36, 1.03 - 0.79 * i, 1.55, 0.68)
        for j, c in enumerate(cs):
            P = float(c["P"])
            d.plot(c["nu"], c[f"N_{spec}"], color=pal[j], lw=1.25 if abs(P - F.P_MAPPA) < 1e-9 else 0.8,
                   label=(rf"$p_c={P:.2f}$" if c.get("critico", False) else rf"$p={P:.2f}$"))
        d.axvline(0, color=F.GRIGIO, lw=0.4, ls=":")
        d.axhline(0.5, color=F.GRIGIO, lw=0.4, ls=":")
        d.set_xlim(-0.3, 0.3)
        d.set_ylim(0, 0.56)
        d.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        d.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
        d.set_ylabel(r"$N_{%s}(\omega)$" % freccia, labelpad=1)
        if i == 1:
            d.set_xlabel(r"$\omega/E_{\mathrm{F}}$", labelpad=0.5)
        else:
            plt.setp(d.get_xticklabels(), visible=False)
        stile(d)
        if i == 0:
            h, l = d.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=((0.36 + 0.775) / W, 1.0), ncol=3, fontsize=5.4, handlelength=1.4,
               columnspacing=0.7, handletextpad=0.3, labelspacing=0.15, frameon=False)
    salva(fig, "slide_dos")


def zeta(W=1.97, H=2.05):
    """Z_up, Z_dn (Matsubara, omega 1e-6 su k_F) della famiglia a coupling fisso g_c(0.40), contro p - p_c in log-log, con le
    pendenze di riferimento 1/2 (MSCT) e 1"""
    righe = [r.split() for r in open(F.DATI / "gfisso_0p0952.txt") if r.strip()[:2] == "0."]
    P = np.array([float(r[0]) for r in righe])
    zu = np.array([float(r[6]) for r in righe])
    zd = np.array([float(r[7]) for r in righe])
    pc = 0.40
    m = P > pc + 1e-9
    x = P[m] - pc
    fig = plt.figure(figsize=(W, H))
    a = F._assi(fig, W, H, 0.40, 0.28, 1.47, 1.66)
    a.loglog(x, zu[m], "o-", color="#B4532F", ms=2.8, lw=0.9, mec="white", mew=0.3, label=r"$Z_\uparrow$", zorder=4)
    a.loglog(x, zd[m], "o-", color="#1D4B57", ms=2.8, lw=0.9, mec="white", mew=0.3, label=r"$Z_\downarrow$", zorder=4)
    xr = np.array([0.025, 0.16])
    y0 = 0.0017
    a.loglog(xr, y0 * (xr / xr[0]) ** 0.5, ls="--", color=F.GRIGIO, lw=0.8)
    a.loglog(xr, y0 * (xr / xr[0]) ** 1.0, ls=":", color=F.GRIGIO, lw=0.9)
    a.text(0.175, y0 * (0.16 / 0.025) ** 0.5, r"$1/2$ (MSCT)", fontsize=5.4, color="#555555", va="center", ha="left")
    a.text(0.175, y0 * (0.16 / 0.025), r"$1$", fontsize=5.4, color="#555555", va="center", ha="left")
    a.set_xlim(0.015, 0.75)
    a.set_ylim(1.0e-3, 1.0)
    a.set_xlabel(r"$p-p_c$", labelpad=0.5)
    a.set_ylabel(r"$Z_\sigma$", labelpad=1)
    stile(a)
    a.legend(loc="upper left", fontsize=5.8, handlelength=1.6, borderaxespad=0.4, labelspacing=0.2)
    salva(fig, "slide_zeta")


# --- slide 05 a tre pannelli (Gamma critico | diagramma di fase | Z), 4.8 x 3.85 cm ciascuna -------------------------------
WS, HS = 1.89, 1.52


def fase3():
    fase(W=WS, H=HS, nome="slide_fase3", ax=(0.30, 0.25, 1.52, 1.00), leg_fs=4.7, lab_fs=4.2)


def gamma3():
    gamma(W=WS, H=HS, nome="slide_gamma3", c_ax=(0.40, 0.74, 1.06, 0.68), cb_ax=(1.50, 0.74, 0.045, 0.68),
          b_ax=(0.40, 0.22, 1.06, 0.26))


def zeta_lin(W=WS, H=HS):
    """Z_up, Z_dn (Matsubara) della famiglia a coupling fisso g_c(0.40) contro p, scala lineare, con (p - p_c)^(1/2) di riferimento"""
    righe = [r.split() for r in open(F.DATI / "gfisso_0p0952.txt") if r.strip()[:2] == "0."]
    P = np.array([float(r[0]) for r in righe])
    zu = np.array([float(r[6]) for r in righe])
    zd = np.array([float(r[7]) for r in righe])
    pc = 0.40
    fig = plt.figure(figsize=(W, H))
    a = F._assi(fig, W, H, 0.34, 0.25, 1.48, 1.17)
    pp = np.linspace(pc, 0.92, 300)
    a.plot(pp, zu[-1] / np.sqrt(P[-1] - pc) * np.sqrt(pp - pc), ls="--", color=F.GRIGIO, lw=0.8,
           label=r"$\propto(p-p_c)^{1/2}$", zorder=2)
    a.plot(P, zu, "o-", color="#B4532F", ms=2.6, lw=0.9, mec="white", mew=0.3, label=r"$Z_\uparrow$", zorder=4)
    a.plot(P, zd, "o-", color="#1D4B57", ms=2.6, lw=0.9, mec="white", mew=0.3, label=r"$Z_\downarrow$", zorder=4)
    a.axvline(pc, color=F.GRIGIO, ls=":", lw=0.6, zorder=1)
    a.text(pc + 0.008, 0.33, r"$p_c$", fontsize=5.6, color="#555555", ha="left", va="center")
    a.set_xlim(0.38, 0.92)
    a.set_ylim(0.0, 0.75)
    a.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    a.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.2))
    a.set_xlabel(r"$p$", labelpad=0.5)
    a.set_ylabel(r"$Z_\sigma$", labelpad=1)
    stile(a)
    a.legend(loc="upper left", fontsize=5.4, handlelength=1.6, borderaxespad=0.3, labelspacing=0.15,
             bbox_to_anchor=(0.06, 1.0))
    salva(fig, "slide_zlin")


def sigma3(W=WS, H=HS):
    """-Im Sigma_dn(k_F, i omega) degli stati critici Matsubara (ramo FFLO, p 0.10-0.40) con i fit omega^alfa
    (dati: sigma_critica_dati.py) e la pendenza 2/3 della MSCT come riferimento"""
    z = np.load(F.DATI / "sigma_critica.npz")
    fig = plt.figure(figsize=(W, H))
    a = F._assi(fig, W, H, 0.40, 0.25, 1.42, 1.17)
    for p in ("0.10", "0.20", "0.30", "0.40"):
        w, y = z["w_" + p], z["y_" + p]
        al, A, w0, w1 = z["fit_" + p]
        m = (w >= 1e-5) & (w <= 5e-2)
        col = F.CMAP_P(F.NORM_P(float(p)))
        a.loglog(w[m], y[m], color=col, lw=1.1, label=f"{float(p):.2f}")
        xx = np.geomspace(w0, w1, 20)
        a.loglog(xx, 1.9 * A * xx ** al, color="#1C1F23", lw=0.6, ls=(0, (2.5, 1.5)))
        xm = w1
        a.text(xm * 1.15, 1.9 * A * xm ** al, f"{al:.2f}", fontsize=5.0, ha="left", va="center", color="#1C1F23")
    xr = np.array([1.2e-3, 4e-2])
    y0 = 4.5e-5
    a.loglog(xr, y0 * (xr / xr[0]) ** (2 / 3), color=F.GRIGIO, lw=0.9, ls=":")
    a.text(np.sqrt(xr[0] * xr[1]), 1.9 * y0 * (np.sqrt(xr[1] / xr[0])) ** (2 / 3), r"slope $2/3$ (MSCT)", fontsize=5.0,
           color="#555555", ha="center", va="bottom", rotation=24, rotation_mode="anchor")
    a.set_xlim(1e-5, 8e-2)
    a.set_ylim(3e-5, 2.0)
    a.set_xlabel(r"$\omega/E_F$", labelpad=0.5)
    a.set_ylabel(r"$-\mathrm{Im}\,\Sigma_\downarrow(k_{F\downarrow},i\omega)$", labelpad=1)
    stile(a)
    a.legend(title=r"$p=p_c$", loc="upper left", fontsize=5.0, title_fontsize=5.4, handlelength=1.4, labelspacing=0.1,
             borderaxespad=0.3)
    salva(fig, "slide_sigma3")


def sigma_msct(W=WS, H=HS, finestra=(3e-4, 3e-3)):
    """come la figura MSCT della presentazione (fig_sigma_scaling_top): -Im Sigma_dn(k_F, i omega) dello stato critico
    (p_c = 0.40) e di uno normale (p - p_c = 0.20) allo stesso coupling g_c(0.40) = 0.0952, Matsubara (dati:
    sigma_msctstile_dati.py); omega da 1e-4.  Fit omega^alfa per le DUE curve nella stessa finestra (ombreggiata; utente 23 nov):
    3e-4..3e-3 da' 0.55 / 0.96; 1e-4..1e-3 0.59 / 0.98; 1e-3..1e-2 0.52 / 0.91 (critico / normale)."""
    z = np.load(F.DATI / "sigma_msctstile.npz")
    fig = plt.figure(figsize=(W, H))
    a = F._assi(fig, W, H, 0.42, 0.25, 1.40, 1.19)
    a.axvspan(*finestra, color="#e6e6e6", lw=0, zorder=0, label="fit window")
    wc, yc = z["w_crit"], z["y_crit"]
    wn, yn = z["w_norm"], z["y_norm"]
    m = (wc >= 5e-5) & (wc <= 1.0)
    a.loglog(wc[m], yc[m], "-", color=F.COLOR_SCT, lw=1.6, label=r"$p_c=0.40$", zorder=3)
    m = (wn >= 5e-5) & (wn <= 1.0)
    a.loglog(wn[m], yn[m], linestyle=(0, (5, 1.6, 1.2, 1.6)), color=F.COLOR_SCT, lw=1.5, label=r"$p-p_c=0.20$", zorder=3)
    # fit
    xx = np.geomspace(*finestra, 20)
    for w_, y_, ls in ((wc, yc, (0, (4, 1.5))), (wn, yn, (0, (1, 1.4)))):
        m_ = (w_ >= finestra[0] * 0.999) & (w_ <= finestra[1] * 1.001)
        al, lnA = np.polyfit(np.log(w_[m_]), np.log(y_[m_]), 1)
        a.loglog(xx, np.exp(lnA) * xx ** al, color="#1C1F23", lw=1.1, ls=ls, label=rf"$\propto\omega^{{{al:.2f}}}$", zorder=4)
        print(f"alfa {al:.3f} in {finestra[0]:g}..{finestra[1]:g}")
    a.set_xlim(1e-4, 1.0)
    a.set_xlabel(r"$\omega/E_\mathrm{F}$", labelpad=0.5)
    a.set_ylabel(r"$-\mathrm{Im}\,\Sigma_\downarrow(k_{F\downarrow},i\omega)/E_\mathrm{F}$", labelpad=1)
    stile(a)
    a.xaxis.set_major_locator(mpl.ticker.LogLocator(numticks=6))
    a.xaxis.set_minor_locator(mpl.ticker.LogLocator(subs="auto", numticks=20))
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.text(0.05, 0.94, r"$\ln\!\left(\frac{1}{k_\mathrm{F}a_{2\mathrm{D}}}\right)=0.10$", transform=a.transAxes, fontsize=5.4,
           ha="left", va="top")
    leg = a.legend(loc="lower right", fontsize=4.9, frameon=True, fancybox=False, edgecolor="#333333", framealpha=1.0,
                   handlelength=2.2, labelspacing=0.15, borderpad=0.35, borderaxespad=0.35)
    leg.get_frame().set_linewidth(0.5)
    salva(fig, "slide_sigma_msct")


def sigma_reale(W=WS, H=HS, finestra=(1e-3, 1e-2), nome="slide_sigma_reale"):
    """come sigma_msct ma sull'asse REALE, dalle cube in frequenze reali (dati: sigma_reale_dati.py): critico P0p40_L6tM
    (it17, g ancora in salita) e normale P0p60_dfixg (p - p_c = 0.20, non convergente), fit nella stessa finestra.
    Pendenze locali: critico 0.93/0.59/0.50 a 1e-4/1e-3/1e-2, normale 1.60/1.71/1.37 (23 nov)."""
    z = np.load(F.DATI / "sigma_reale.npz")
    w = z["w"]
    fig = plt.figure(figsize=(W, H))
    a = F._assi(fig, W, H, 0.42, 0.25, 1.40, 1.19)
    a.axvspan(*finestra, color="#e6e6e6", lw=0, zorder=0, label="fit window")
    a.loglog(w, z["y_crit"], "-", color=F.COLOR_SCT, lw=1.6, label=r"$p_c=0.40$", zorder=3)
    a.loglog(w, z["y_p060"], linestyle=(0, (5, 1.6, 1.2, 1.6)), color=F.COLOR_SCT, lw=1.5, label=r"$p-p_c=0.20$", zorder=3)
    xx = np.geomspace(*finestra, 20)
    m_ = (w >= finestra[0] * 0.999) & (w <= finestra[1] * 1.001)
    for y_, ls in ((z["y_crit"], (0, (4, 1.5))), (z["y_p060"], (0, (1, 1.4)))):
        al, lnA = np.polyfit(np.log(w[m_]), np.log(y_[m_]), 1)
        a.loglog(xx, np.exp(lnA) * xx ** al, color="#1C1F23", lw=1.1, ls=ls, label=rf"$\propto\omega^{{{al:.2f}}}$", zorder=4)
        print(f"alfa {al:.3f} in {finestra[0]:g}..{finestra[1]:g}")
    a.set_xlim(1e-4, 1.0)
    a.set_xlabel(r"$\omega/E_\mathrm{F}$", labelpad=0.5)
    a.set_ylabel(r"$-\mathrm{Im}\,\Sigma^R_\downarrow(k_{F\downarrow},\omega)/E_\mathrm{F}$", labelpad=1)
    stile(a)
    a.xaxis.set_major_locator(mpl.ticker.LogLocator(numticks=6))
    a.xaxis.set_minor_locator(mpl.ticker.LogLocator(subs="auto", numticks=20))
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.text(0.05, 0.94, r"$\ln\!\left(\frac{1}{k_\mathrm{F}a_{2\mathrm{D}}}\right)\simeq0.1$", transform=a.transAxes,
           fontsize=5.4, ha="left", va="top")
    leg = a.legend(loc="lower right", fontsize=4.9, frameon=True, fancybox=False, edgecolor="#333333", framealpha=1.0,
                   handlelength=2.2, labelspacing=0.15, borderpad=0.35, borderaxespad=0.35)
    leg.get_frame().set_linewidth(0.5)
    salva(fig, nome)


if __name__ == "__main__":
    fase()
    gamma()
    akw()
    dos()
    zeta()
    fase3()
    gamma3()
    zeta_lin()
    sigma3()
    sigma_msct()
