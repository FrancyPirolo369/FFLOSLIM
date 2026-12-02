#!/usr/bin/env python3
"""Pacchetto per la mail (30 ott): diagramma di fase + una scheda per alcuni P lungo la linea, ognuna con il suo .txt.
  diagramma_fase.png / punti_linea_critica.txt : tutti i punti (valori g_c da POINTS, aggiornare a mano dagli status)
  scheda_P*.png / .txt : (a) inverso della suscettivita' di coppia statica ReGamma^-1(Q,0) con il controllo Matsubara -> canale, (b) 2m|ImGamma(Q,Omega)| come la Fig. 7 dell'articolo,
                         (c) mappa A_dn(k, w), (d) Sigma_dn(kF_dn, w) (ReSigma assoluta, sigma0 segnato), (e) n(k), (f) numeri
Ogni scheda usa l'ultima iterazione completa del run trovata in out/cluster (scritta nel file di dati).  --exact calcola la Thouless esatta che manca (~70 s a punto, test/static_gamma.py sotto tetto di memoria).
Uso (radice di SLIM): python3 test/integration_audit/mail_package.py [--exact]"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

sys.path.insert(0, "test")
import plot_phase_diagram as ppd  # noqa: E402

OUT = "out/report_20261030/mail"
EXACT_DIRS = ("out/report_20261028/exact", "out/report_20261027/exact")
SYS = 0.007          # scarto tabella - Thouless esatta sui punti della ricetta attuale
# incertezza del punto fisso: errori di passo noti (forma del disco, motore di Sigma ~1%) amplificati dall'anello 1/(1-J),
# J misurato dalle traiettorie di sigma0 (2 nov): ~0 a 0.85, ~0.7 a 0.95-0.98
ERR_FP = {0.85: 0.010, 0.95: 0.020, 0.98: 0.050}

# Tutti i punti del diagramma: P, g_c, err, stato, canale, P_eff, ricetta, fonte.  Stato: convergente, in salita (limite
# inferiore), ricetta precedente.  P >= 0.85 dagli status di Leonardo del 30 ott sera; P <= 0.80 run del 21-22 ott.
POINTS = [
    (0.10, -2.4687, np.nan, "ricetta precedente", "FFLO", 0.1001, "21-22 ott, Lambda 6", "P0p10_d1e6x it8"),
    (0.20, -1.3945, np.nan, "ricetta precedente", "FFLO", 0.2004, "21-22 ott, Lambda 6", "P0p20_d1e6x it8"),
    (0.30, -0.5945, np.nan, "ricetta precedente", "FFLO", 0.3025, "21-22 ott, Lambda 6", "P0p30_d1e6x it8"),
    (0.40, -0.0291, np.nan, "ricetta precedente", "FFLO", np.nan, "21-22 ott, Lambda 6", "P0p40_d1e6x"),
    (0.50, 0.4466, 0.0050, "convergente", "FFLO", 0.5009, "2 nov, Lambda 13", "P0p50_v30L it9-16 (oscilla +-0.005)"),
    (0.60, 0.6854, 0.0065, "convergente", "degenere", 0.6027, "2 nov, Lambda 13", "P0p60_v30L it9-16 (Q critico salta fra 0 e Q_FF)"),
    (0.65, 0.8388, 0.0022, "convergente", "pBCS", 0.6504, "2 nov, Lambda 13", "P0p65_v30L it5-8"),
    (0.70, 0.9832, np.nan, "in salita", "pBCS", 0.6981, "2 nov, Lambda 13", "P0p70_v30L it8 (+0.002/it)"),
    (0.75, 1.1447, 0.0011, "convergente", "pBCS", 0.7459, "2 nov, Lambda 13", "P0p75_v30L it5-8"),
    (0.80, 1.3677, 0.0016, "convergente", "pBCS", 0.8002, "2 nov, Lambda 13", "P0p80_v30L it5-8"),
    (0.85, 1.5310, 0.0025, "convergente", "pBCS", 0.8498, "2 nov, Lambda 13", "P0p85_cvugtO it4-10 (21 in tutto)"),
    (0.90, 1.6867, np.nan, "in salita", "pBCS", 0.8986, "2 nov, Lambda 13", "P0p90_hp10drgtO it16 (31 in tutto), +0.003/it e in calo"),
    (0.95, 1.9362, 0.0020, "convergente", "pBCS", 0.9488, "30 ott, Lambda 13", "P0p95_hp10drsgtL it11-15 (23-27 in tutto)"),
    (0.97, 1.9637, np.nan, "in salita", "pBCS", 0.9690, "30 ott, Lambda 13", "P0p97_m67ysgtL it15 (27 in tutto)"),
    (0.98, 1.9972, 0.0085, "convergente", "pBCS", 0.9792, "2 nov, Lambda 13", "dal basso P0p98_m68ysgtL it10-14 = 2.006, dall'alto P0p98_a99L fino a 1.989 (it7, poi salto)"),
    (0.99, 2.0399, np.nan, "in salita", "pBCS", 0.9879, "30 ott, Lambda 13", "P0p99_r98w it23 (it24-25 instabili: pin a 0.87 Q_FF e n_dn +80%, esclusi)"),
]
# margine esatto ReG^-1(0,0) - ReG^-1(Q_FF,0) [1e-5] degli stati della ricetta precedente (out/static_gamma)
MARGIN_OLD = {0.10: -3489.6, 0.20: -2404.9, 0.50: -3.9, 0.60: +0.5, 0.65: +6.1, 0.70: +4.9, 0.75: +2.5, 0.80: +16.5}
# schede: P -> run in ordine di preferenza (la prima con un'iterazione completa in out/cluster)
SHEETS = [(0.10, ["P0p10_d1e6x"]), (0.20, ["P0p20_d1e6x"]), (0.30, ["P0p30_d1e6x"]), (0.85, ["P0p85_cvugtO", "P0p85_cvugt"]), (0.90, ["P0p90_hp10drgtO"]),
          (0.97, ["P0p97_m67ysgtL", "P0p97_m67ysgt"])]
EXACT_OLD = ("out/static_gamma/line", "out/static_gamma/d6m", "out/static_gamma")
CCH = {"pBCS": "#0072B2", "FFLO": "#D55E00", "degenere": "#CC79A7"}
MCH = {"pBCS": "o", "FFLO": "s", "degenere": "D"}


def it_dir(run, it, *p):
    return os.path.join("out/cluster", run, f"iter{it:03d}", *p)


def last_complete(runs):
    need = ("pairbuild/pair/pair_gamma_table.npz", "density/proxy_pair_pinned.npz")
    for run in runs:
        its = sorted(int(x[-3:]) for x in glob.glob(os.path.join("out/cluster", run, "iter[0-9][0-9][0-9]")))
        its = [i for i in its if all(os.path.exists(it_dir(run, i, f)) for f in need)
               and glob.glob(it_dir(run, i, "next_cubes", "A_komega_spindown_iter*.npz"))]
        if its:
            return run, its[-1]
    return None, None


def exact_inf(path):
    """Thouless esatta estrapolata Lambda -> inf dalle tre Lambda piu' grandi (legge di potenza)."""
    e = np.load(path)
    L = np.asarray(e["lams"], float)
    qe = np.asarray(e["q"] if "q" in e.files else e["Q"]).ravel()
    F = e["gamma0_inv"][:, None] + e["S_num"] - e["S_free"]
    i1, i2, i3 = np.argsort(L)[-3:]
    a, b, c = L[i1], L[i2], L[i3]
    r = (F[0, i1] - F[0, i2]) / (F[0, i2] - F[0, i3])
    try:
        pw = brentq(lambda s: (a ** -s - b ** -s) / (b ** -s - c ** -s) - r, 0.2, 4.0)
    except ValueError:
        return qe, F[:, i3]
    return qe, F[:, i3] - (F[:, i2] - F[:, i3]) / (b ** -pw - c ** -pw) * c ** -pw


def exact_for(run, it, compute):
    for f in [os.path.join(b, f"exact_{run}_it{it - 1}.npz") for b in EXACT_DIRS] + \
             [os.path.join(b, f"{run}_it{it - 1}.npz") for b in EXACT_OLD]:
        if os.path.exists(f):
            return exact_inf(f)
    src = it_dir(run, it - 1, "next_cubes")
    if not compute or not glob.glob(os.path.join(src, "A_komega_spindown_iter*.npz")):
        return None, None
    f = os.path.join(EXACT_DIRS[0], f"exact_{run}_it{it - 1}.npz")
    os.makedirs(EXACT_DIRS[0], exist_ok=True)
    subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=7G", "-p", "MemorySwapMax=0", sys.executable,
                    "test/static_gamma.py", "run", src, "--qfracs", "0:0.1:0.25:0.5:0.75:1", "--lams", "12:16:20:24",
                    "--save", f], stdout=open(f.replace(".npz", ".log"), "w"), stderr=subprocess.STDOUT, check=False)
    return exact_inf(f) if os.path.exists(f) else (None, None)


def load_state(P, runs, compute):
    run, it = last_complete(runs)
    if run is None:
        return None
    t = np.load(it_dir(run, it, "pairbuild/pair/pair_gamma_table.npz"), allow_pickle=True)
    p = np.load(it_dir(run, it, "density/proxy_pair_pinned.npz"))
    cd = np.load(glob.glob(it_dir(run, it, "next_cubes", "A_komega_spindown_iter*.npz"))[0], allow_pickle=True)
    mu_up, mu_dn = float(t["mu_up"]), float(t["mu_dn"])
    q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
    re, im = np.asarray(t["ReInvGamma"]), np.asarray(t["ImInvGamma"])
    i0 = int(np.argmin(np.abs(w)))
    qs = float(p["pair_q_selected"])
    qe, inf = exact_for(run, it, compute)
    return dict(P=P, run=run, it=it, mu_up=mu_up, mu_dn=mu_dn, qff=np.sqrt(mu_up) - np.sqrt(mu_dn), q=q, w=w, re=re, im=im,
                i0=i0, qs=qs, s=float(np.interp(qs, q, re[:, i0])), qe=qe, inf=inf, s0=float(cd["sigma0"]),
                qa=np.asarray(p["q"]), wa=np.asarray(p["omega"]), A=np.asarray(p["A_pair"]), cd=cd)


def sheet(P, runs, compute):
    """Scheda di un punto: inverso della suscettivita' statica (canale), mappa di 2m|ImGamma| (Fig. 7 dell'articolo), mappa A_dn(k,w), Sigma_dn a kF_dn, n(k), numeri; dati in scheda_P*.txt."""
    S = load_state(P, runs, compute)
    if S is None:
        return None
    run, it, cd = S["run"], S["it"], S["cd"]
    cu = np.load(glob.glob(it_dir(run, it, "next_cubes", "A_komega_spinup_iter*.npz"))[0], allow_pickle=True)
    occ = {}
    for c_, sp in ((cu, "up"), (cd, "dn")):
        kc = np.asarray(c_["k"])
        occ[sp] = (kc, np.array([np.trapezoid(np.where(ww < 0, aa, 0.0), ww) for ww, aa in zip(c_["w"], c_["A"])]))
    nu, nd = (float(np.trapezoid(kc * nk, kc)) for kc, nk in (occ["up"], occ["dn"]))    # n_s = int k n(k) dk (libero: mu/2)
    dres = it_dir(run, it, "density/density_results.npz")
    if os.path.exists(dres):                     # densita' della pipeline (polo QP trattato meglio dell'integrale sulla cuba)
        z = np.load(dres, allow_pickle=True)
        nu, nd = float(z["alpha_0.4_density_up"]), float(z["alpha_0.4_density_down"])
    contact = float(cd["pair_contact"]) if "pair_contact" in cd.files else np.nan
    g = -4 * np.pi * S["s"] - np.log(2) / 2
    qff, mu_up, mu_dn = S["qff"], S["mu_up"], S["mu_dn"]
    q, re0 = S["q"], S["re"][:, S["i0"]]
    if S["qe"] is not None:
        ch = "pBCS (Q = 0)" if np.argmax(S["inf"]) == 0 else "FFLO (Q = Q_FF)"
    else:
        ch = "pBCS (Q = 0)" if re0[int(np.argmin(np.abs(q)))] > np.interp(qff, q, re0) else "FFLO (Q = Q_FF)"
    fig, ax = plt.subplots(2, 3, figsize=(23, 12.5), layout="constrained")
    peff = (nu - nd) / (nu + nd)
    fh = open(os.path.join(OUT, f"scheda_P{P:.2f}.txt"), "w")
    fh.write(f"# P = {P:.2f}: {run} it{it}.  P_eff {peff:.4f}, g_c {g:.4f}, canale {ch}, Sigma_dn(kF_dn,0) {S['s0']:.3f}, contact {contact:.4f}\n")
    # (a) inverso della suscettivita' di coppia statica
    m = q <= 1.25 * qff
    y = 1e5 * (re0[m] - np.interp(0, q, re0))
    ax[0, 0].plot(q[m] / qff, y, "-", color="#0072B2", label="frequenze reali")
    ax[0, 0].plot(S["qs"] / qff, 1e5 * (S["s"] - np.interp(0, q, re0)), "o", color="#0072B2", ms=10, label=f"massimo, Q = {S['qs'] / qff:.3f} Q_FF")
    fh.write("\n# [a] inverso della suscettivita' di coppia statica: Q/Q_FF  ReGamma^-1(Q,0)-ReGamma^-1(0,0) [1e-5]  (T frequenze reali, E controllo Matsubara)\n")
    fh.writelines(f"T {a:.5f} {b:+.4f}\n" for a, b in zip(q[m] / qff, y))
    ge = marg = np.nan
    if S["qe"] is not None:
        ye = 1e5 * (S["inf"] - S["inf"][0])
        ax[0, 0].plot(S["qe"] / qff, ye, "s", color="0.2", ms=9, mfc="white", mew=1.8, label="controllo in frequenze di Matsubara")
        fh.writelines(f"E {a:.5f} {b:+.4f}\n" for a, b in zip(S["qe"] / qff, ye))
        ge = -4 * np.pi * S["inf"].max() - np.log(2) / 2
        marg = 1e5 * (S["inf"][0] - S["inf"][int(np.argmin(np.abs(S["qe"] - qff)))])
    ax[0, 0].axvline(1.0, color="0.6", lw=1, ls=":")
    ax[0, 0].set(xlabel="Q / Q_FF", ylabel=r"Re$\Gamma^{-1}$(Q,0) − Re$\Gamma^{-1}$(0,0)  [10$^{-5}$]", title=r"(a) inverso della suscettività di coppia statica")
    # (b) come la Fig. 7 dell'articolo: 2m |ImGamma(Q, Omega)| (Gamma al punto critico, quella usata da Sigma), scala lineare,
    #     Q in unita' di k_F^0 = 1 e Omega in unita' di E_F^0 = 1 (eps = k^2, 2m = 1); A_pair = -ImGamma/pi
    qa, wa, A = S["qa"], S["wa"], S["A"]
    deep = abs(S["s0"]) >= 10
    # P bassa: finestra della Fig. 7 (|Omega| <= 2 E_F, scala 0-50); P alta: la struttura sta su |sigma0_dn| (continuo vestito)
    #       P alta: molecola + buca e soglia vestita, senza la zona del taper del residuo; Omega in symlog
    qmax_b = 3.0
    wlo_b, whi_b = (-3.0, 0.9 * abs(S["s0"])) if deep else (-2.0, 2.0)   # P alta: sotto la soglia vestita (|sigma0|+4) e il taper
    mw = (wa >= wlo_b) & (wa <= whi_b)
    qf = np.linspace(0, qmax_b, 361)                           # righe Q della tabella interpolate (la griglia in Q e' rada)
    im_g = np.pi * np.abs(np.array([np.interp(qf, qa, A[:, j]) for j in np.flatnonzero(mw)]))
    if deep:   # la scala lineare 0-50 satura tutto il continuo molecola + buca (100-1000): scala a potenza 0.35 fino al 99 percentile
        from matplotlib.colors import PowerNorm
        norm_b = PowerNorm(gamma=0.35, vmin=0.0, vmax=float(np.percentile(im_g, 99)))
        imp = ax[0, 1].pcolormesh(qf, wa[mw], im_g, cmap="turbo", shading="nearest", norm=norm_b, rasterized=True)
        ax[0, 1].set_yscale("symlog", linthresh=5.0)
    else:
        imp = ax[0, 1].pcolormesh(qf, wa[mw], im_g, cmap="turbo", shading="nearest", vmin=0, vmax=50.0, rasterized=True)
    fig.colorbar(imp, ax=ax[0, 1], label=r"2m |Im$\Gamma$(Q,Ω)|" + ("  (scala a potenza 0.35)" if deep else ""), extend="max")
    if not deep:       # soglie dei continui con le superfici di Fermi k_F = sqrt(mu) (Fig. 7 / appendice B dell'articolo)
        qg = np.linspace(0, 3.0, 400)
        kfu, kfd = np.sqrt(mu_up), np.sqrt(mu_dn)
        for yv, ls, lab in ((qg ** 2 / 2 - (mu_up + mu_dn), "-", r"$\bar\Omega_{th}$"),
                            ((qg - kfu) ** 2 - kfd ** 2, ":", r"$\bar\Omega^-_\uparrow$"), ((qg + kfu) ** 2 - kfd ** 2, "--", r"$\bar\Omega^+_\uparrow$"),
                            ((qg - kfd) ** 2 - kfu ** 2, "-.", r"$\bar\Omega^-_\downarrow$"), ((qg + kfd) ** 2 - kfu ** 2, (0, (3, 1, 1, 1, 1, 1)), r"$\bar\Omega^+_\downarrow$")):
            ax[0, 1].plot(qg, yv, linestyle=ls, color="w", lw=1.3, label=lab)
        ax[0, 1].legend(frameon=True, framealpha=0.3, facecolor="0.2", labelcolor="w", fontsize=10, loc="lower right")
    ax[0, 1].plot(S["qs"], 0.0, "*", color="w", ms=16, mec="k", mew=0.8)
    ax[0, 1].set(xlim=(0, qmax_b), ylim=(wlo_b, whi_b), xlabel=r"Q / k$_F^0$", ylabel=r"Ω / E$_F^0$",
                 title=r"(b) peso spettrale di coppia 2m |Im$\Gamma$(Q,Ω)|")
    ax[0, 1].grid(False)
    qc = np.linspace(0, qmax_b, 121)
    wc2 = np.linspace(wlo_b, whi_b, 241)
    fh.write(f"\n# [b] ImGamma(Q,Omega) con segno (= -pi A_pair, al punto critico): prima riga = Omega/E_F ({wc2.size} valori), poi per ogni Q: Q/k_F  valori (riga Q piu' vicina)\n")
    fh.write("Omega " + " ".join(f"{x:.4f}" for x in wc2) + "\n")
    for x in qc:
        jq = int(np.argmin(np.abs(qa - x)))
        fh.write(f"{qa[jq]:.5f} " + " ".join(f"{v:.5e}" for v in -np.pi * np.interp(wc2, wa, A[jq])) + "\n")
    # (c) A_dn(k, w) a bassa energia; a P alta il polarone repulsivo (ramo a ~ |sigma0_dn| + xi_k) in un pannello sopra
    k = np.asarray(cd["k"])
    kmax_c = 4.0 if deep else 2.2 * np.sqrt(mu_up)
    mk = k <= kmax_c
    spec = ax[0, 2].get_subplotspec()
    ax[0, 2].remove()
    if deep:
        gsc = spec.subgridspec(2, 1, height_ratios=[1.0, 1.2])
        ax_hi = fig.add_subplot(gsc[0])
        ax_lo = fig.add_subplot(gsc[1], sharex=ax_hi)
        wins = [(ax_hi, (abs(S["s0"]) - 15.0, abs(S["s0"]) + kmax_c ** 2 + 25.0), "polarone repulsivo"), (ax_lo, (-3.0, 10.0), "bassa energia")]
    else:
        ax_lo = fig.add_subplot(spec)
        wins = [(ax_lo, (-3.0, 6.0), "bassa energia")]
    for axc, (wlo, whi), lab in wins:
        wg = np.linspace(wlo, whi, 500)
        Ad = np.array([np.interp(wg, cd["w"][j], cd["A"][j]) for j in np.flatnonzero(mk)])
        im_ = axc.pcolormesh(k[mk], wg, np.log10(np.clip(Ad, 1e-4, None)).T, cmap="magma", shading="nearest", vmin=-3, vmax=2, rasterized=True)
        for x, lb in ((np.sqrt(mu_dn), "k_F↓"), (np.sqrt(mu_up), "k_F↑")):
            axc.axvline(x, color="w", lw=0.8, ls="--")
            if axc is wins[0][0]:
                axc.text(x, whi, lb, color="w", fontsize=11, va="top", ha="right", rotation=90)
        axc.set(ylabel="ω", ylim=(wlo, whi))
        axc.text(0.98 * kmax_c, wlo + 0.04 * (whi - wlo), lab, color="w", fontsize=11, ha="right", va="bottom")
        axc.grid(False)
        kk = k[mk][:: max(1, int(np.ceil(mk.sum() / 120)))]
        wc = np.linspace(wlo, whi, 200)
        fh.write(f"\n# [c] A_dn(k,w), {lab}: prima riga = w ({wc.size} valori), poi per ogni k: k  A_dn(k, w...)\n")
        fh.write("w " + " ".join(f"{x:.4f}" for x in wc) + "\n")
        for kv in kk:
            j = int(np.argmin(np.abs(k - kv)))
            fh.write(f"{k[j]:.5f} " + " ".join(f"{v:.4e}" for v in np.interp(wc, cd["w"][j], cd["A"][j])) + "\n")
    if deep:
        plt.setp(ax_hi.get_xticklabels(), visible=False)
    ax_lo.set(xlabel="k", xlim=(0, kmax_c))
    wins[0][0].set_title("(c) funzione spettrale del minoritario")
    fig.colorbar(im_, ax=[w_[0] for w_ in wins], label=r"log$_{10}$ A$_\downarrow$(k,ω)")
    # (d) Sigma_dn a kF_dn: ReSigma assoluta (-> 0 per |w| -> inf), sigma0 = ReSigma(kF_dn, 0) segnato
    # solo la finestra in cui Sigma e' davvero calcolata (config del run; default di density -216/+144 se manca o 0)
    j = int(np.argmin(np.abs(k - np.sqrt(mu_dn))))
    cfgp = os.path.join("out/cluster", run, "config.json")
    cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    wmin = float(cfg.get("w_update_min") or -216.0)
    wmax = float(cfg.get("w_update_max") or 144.0)
    wr_all = np.asarray(cd["w"][j])
    mwin = (wr_all >= wmin) & (wr_all <= wmax)
    wr, ims_w, res_w = wr_all[mwin], np.asarray(cd["ImS"][j])[mwin], np.asarray(cd["ReS"][j])[mwin]
    ax[1, 0].axhline(0, color="0.6", lw=0.8)
    ax[1, 0].plot(wr, ims_w, "-", color="#0072B2", label=r"Im$\Sigma_\downarrow$")
    ax[1, 0].plot(wr, res_w, "-", color="#E69F00", label=r"Re$\Sigma_\downarrow$")
    ax[1, 0].plot(0.0, S["s0"], "o", color="#E69F00", ms=9, label=rf"σ0 = Re$\Sigma$(k$_{{F\downarrow}}$,0) = {S['s0']:.2f}")
    ax[1, 0].set_xscale("symlog", linthresh=1.0)
    ax[1, 0].set(xlabel="ω", ylabel=r"$\Sigma_\downarrow$(k$_{F\downarrow}$, ω)", xlim=(wmin, wmax),
                 title=r"(d) self-energy del minoritario a k$_{F\downarrow}$")
    fh.write(f"\n# [d] Sigma_dn a k = {k[j]:.5f} (Sigma_dn(kF_dn,0) = {S['s0']:.5f}), finestra calcolata w in [{wmin:.0f}, {wmax:.0f}]: w  ImSigma  ReSigma\n")
    fh.writelines(f"{a:.6e} {b:.6e} {c:.6e}\n" for a, b, c in zip(wr, ims_w, res_w))
    # (e) n(k): scala lineare, riquadro log-log per la coda C/k^4
    fh.write("\n# [e] occupazioni: spin  k  n(k)\n")
    ins = ax[1, 1].inset_axes([0.52, 0.42, 0.45, 0.5])
    for sp, lab, col in (("up", "n↑", "#E69F00"), ("dn", "n↓", "#0072B2")):
        kc, nk = occ[sp]
        ax[1, 1].plot(kc, nk, "-", color=col, label=lab)
        ins.loglog(kc, np.clip(nk, 1e-9, None), "-", color=col, lw=1.4)
        fh.writelines(f"{sp} {a:.6e} {b:.6e}\n" for a, b in zip(kc, nk))
    for x, lab in ((np.sqrt(mu_dn), "k_F↓"), (np.sqrt(mu_up), "k_F↑")):
        ax[1, 1].axvline(x, color="0.6", lw=0.8, ls="--")
        ax[1, 1].text(x, 1.04, lab, fontsize=11, color="0.4", ha="center", va="bottom")
        ins.axvline(x, color="0.6", lw=0.6, ls="--")
    ax[1, 1].set(xlabel="k", ylabel="n(k)", xlim=(0, 2.2 * np.sqrt(mu_up)), ylim=(-0.02, 1.08), title="(e) occupazioni")
    ins.set(ylim=(1e-8, 1.5), title="log-log: coda C/k$^4$")
    ins.tick_params(labelsize=9)
    ins.title.set_fontsize(10)
    ins.grid(alpha=0.3, lw=0.4)
    for a in (ax[0, 0], ax[1, 0], ax[1, 1]):
        a.grid(alpha=0.3, lw=0.5)
        a.legend(frameon=False, fontsize=12, loc="center left" if a is ax[1, 1] else "best")
    # (f) numeri
    ax[1, 2].axis("off")
    txt = (f"P nominale        {P:.2f}\nP_eff misurata    {peff:.4f}\niterazione        {run} it{it}\n\n"
           f"g_c               {g:.4f}\ng_c (Matsubara)   {ge:.4f}\n"
           f"E_B = 2 e^(2g)    {2 * np.exp(2 * g):.2f}\n\ncanale            {ch}\n"
           f"ReΓ⁻¹(0,0) − ReΓ⁻¹(Q_FF,0)  {marg:+.1f}e-5\nQ critico         {S['qs'] / qff:.3f} Q_FF\n\n"
           f"Σ↓(k_F↓, 0)       {S['s0']:.3f}\ncontact           {contact:.4f}\n"
           f"mu_up, mu_dn      {mu_up:.3f}, {mu_dn:.3f}\nQ_FF              {qff:.4f}")
    ax[1, 2].text(0.02, 0.98, txt, va="top", family="monospace", fontsize=13)
    fh.close()
    fig.suptitle(f"P = {P:.2f}   (P_eff {peff:.3f})     g_c = {g:.4f}     canale {ch}", fontsize=18)
    out = os.path.join(OUT, f"scheda_P{P:.2f}.png")
    fig.savefig(out, dpi=85)
    plt.close(fig)
    return out


def main():
    compute = "--exact" in sys.argv
    os.makedirs(OUT, exist_ok=True)
    for f in glob.glob(os.path.join(OUT, "scheda_P*")):
        os.remove(f)
    plt.rcParams.update({"font.size": 13, "lines.linewidth": 2.0})

    # --- diagramma + punti
    fig, a = plt.subplots(figsize=(9.5, 7.5), layout="constrained")
    eps0 = np.geomspace(1e-4, 1.0, 600)
    a.plot(0.5 * np.log(eps0 / 2.0), eps0 * np.sqrt(2.0 / eps0 - 1.0), "-", color="0.55", lw=1.0, label="campo medio")
    data = np.loadtxt(os.path.join(ppd.HERE, "test", "data", "nsct_critical_line.txt"))
    data = data[np.argsort(data[:, 2])]
    for i, br in enumerate(np.split(data, np.flatnonzero(np.diff(data[:, 2]) > 0.5) + 1)):
        a.plot(br[:, 2], br[:, 3], "-.", color="0.55", lw=1.0, label="NSCT" if i == 0 else None)
    a.plot([r[1] for r in POINTS], [r[0] for r in POINTS], "-", color="0.6", lw=1.0, zorder=1)
    for P, g, e, st, ch, *_ in POINTS:
        c, mk = CCH[ch], MCH[ch]
        if st == "in salita":
            a.plot(g, P, mk, color=c, ms=10, mfc="white", mew=2.2, zorder=5)
            a.annotate("", xy=(g + 0.18, P), xytext=(g + 0.04, P), arrowprops=dict(arrowstyle="->", color=c, lw=1.4))
        elif st == "convergente":
            a.errorbar(g, P, xerr=np.sqrt(e ** 2 + SYS ** 2 + ERR_FP.get(P, 0.0) ** 2), fmt=mk, color=c, ms=10, mew=2, capsize=4, zorder=5)
        else:
            a.plot(g, P, mk, color=c, ms=9, zorder=5)
    a.set(xlim=(-2.9, 2.6), ylim=(0, 1.02), xlabel=r"$g_c$   ($E_B = 2\,e^{2g} E_F$)", ylabel="P")
    a.grid(alpha=0.25)
    for ch, txt in (("FFLO", "FFLO (Q = Q_FF)"), ("degenere", "Q = 0 e Q_FF degeneri"), ("pBCS", "pBCS (Q = 0)")):
        a.plot([], [], MCH[ch], color=CCH[ch], ms=9, label=txt)
    a.plot([], [], "o", color="0.3", ms=9, mfc="white", mew=2, label="vuoto: ancora in salita (limite inferiore)")
    a.legend(fontsize=11, loc="upper left", frameon=False)
    a.set_title("Linea critica SCT in 2D")
    fig.savefig(os.path.join(OUT, "diagramma_fase.png"), dpi=110)
    plt.close(fig)
    with open(os.path.join(OUT, "punti_linea_critica.txt"), "w") as fh:
        fh.write("# Linea critica SCT in 2D, 30 ottobre 2026\n"
                 "# g_c = ln(1/k_F a_2D), E_B = 2 e^{2 g_c} E_F.  err: statistico (dispersione delle ultime iterazioni) e sistematico (scarto dal controllo in Matsubara)\n"
                 "# stato 'in salita': g cresce ancora a ogni iterazione, il valore e' un limite inferiore\n"
                 "# err_pf: incertezza del punto fisso ad alta P (errori di passo amplificati dall'anello); barra = somma in quadratura\n"
                 "# canale dal controllo in Matsubara: pBCS = massimo di ReGamma^-1(Q,0) a Q = 0, FFLO = a Q = Q_FF\n"
                 "# P_eff = (n_up - n_dn)/(n_up + n_dn) misurata (mu fissati)\n#\n")
        fh.write(f"{'P':>5} {'P_eff':>7} {'g_c':>8} {'err_stat':>8} {'err_sist':>8} {'err_pf':>7} {'stato':>18} {'canale':>9}  ricetta / run\n")
        for P, g, e, st, ch, pe, rec, src in POINTS:
            fh.write(f"{P:5.2f} {('%.4f' % pe) if pe == pe else '-':>7} {g:8.4f} {('%.4f' % e) if e == e else '-':>8} "
                     f"{('%.3f' % SYS) if 'Lambda 13' in rec else '-':>8} {('%.3f' % ERR_FP[P]) if P in ERR_FP else '-':>7} {st:>18} {ch:>9}  {rec} / {src}\n")

    for P, runs in SHEETS:
        out = sheet(P, runs, compute)
        print(out if out else f"P {P:.2f}: nessuna iterazione completa in locale ({', '.join(runs)})")
    for f in sorted(glob.glob(os.path.join(OUT, "*"))):
        print(f)


if __name__ == "__main__":
    main()
