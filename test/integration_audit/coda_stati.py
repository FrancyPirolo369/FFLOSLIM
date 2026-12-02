#!/usr/bin/env python3
"""Coda di Tan e densita' sugli stati salvati del ciclo sct_poli (11 nov 2026).
Per ogni stato M<P><SUF>.npz: n_s(k) dallo stimatore diretto (sct_poli.densita), R_s(k) = n_s(k) (k^2 + a0/2)^2 con
a0 = D0_up + D0_dn - (kF_up^2 + kF_dn^2) (forma della T-matrice a k grande, -> C/k^4), densita' con la coda attaccata a vari k_c
(sct_poli.coda_tan), smorzamento -Im D(kF, iw).  Stampa la tabella e salva una figura (una colonna per stato).
Uso (da X_FFLO_SLIM):  python3 test/integration_audit/coda_stati.py M0.75poliKL M0.85poliKL ...   [env KR NKT WT_MAX NWT come il run]
Uscita: out/report_20261110/coda_<primo>_<ultimo>.png e .txt"""
import os, re, sys
for k_, v_ in (("KR", "32"), ("NKT", "44"), ("WT_MAX", "2000"), ("NWT", "70")):
    os.environ.setdefault(k_, v_)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sct_radiale as sr, sct_poli as sp

R = os.environ.get("CODA_R", "out/report_20261103/mini_sct")
OUT = os.environ.get("CODA_OUT", "out/report_20261110")
KCS = [4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]
SU, SD, TXT, MUTO, SUP = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"     # palette di riferimento (dataviz), slot 1-2

tags = sys.argv[1:] or [f"M{p}poliKL" for p in ("0.75", "0.85", "0.90", "0.95", "0.97")]
righe, dati = [], []
for tag in tags:
    f = f"{R}/{tag}.npz"
    if not os.path.exists(f):
        print(f"{tag}: manca {f}")
        continue
    P = float(tag[1:5])
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    z = np.load(f)
    it = int(z["k"]) if "k" in z else -1
    g = float("nan")
    if os.path.exists(f"{R}/{tag}.log"):
        v = re.findall(r"g ciclo ([-+][\d.]+)", open(f"{R}/{tag}.log", errors="ignore").read())
        g = float(v[-1]) if v else g
    tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
    td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
    su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
    du_, dd_ = sp.densita(su, kmax=tu["k"][-1]), sp.densita(sd, kmax=td["k"][-1])
    a0 = lambda k, su=su, sd=sd, ku=ku, kd=kd: su.d0(np.clip(k, su.kt[0], su.kt[-1])) + sd.d0(np.clip(k, sd.kt[0], sd.kt[-1])) - (ku ** 2 + kd ** 2)   # legati a QUESTO stato (la figura si fa dopo il ciclo)
    tan = {kc: sp.coda_tan(su, sd, du_, dd_, kc=kc) for kc in KCS}
    w = np.geomspace(sp.WT[0], sp.WT[-1], 300)
    Wu, Wd = -su.D(w, np.array([ku]))[:, 0].imag, -sd.D(w, np.array([kd]))[:, 0].imag
    dati.append(dict(tag=tag, P=P, it=it, du=du_, dd=dd_, a0=a0, w=w, Wu=Wu, Wd=Wd))
    # Tan: C_up = C_dn esatto.  R_up ha un plateau pulito; R_dn sale oltre (residuo numerico del pezzo ~ n_up Gamma(k) di Sigma_dn,
    # che per analiticita' non da' n(k) ma numericamente si', pesato da n_up): C dal plateau di R_up, coda del minoritario da k_x
    # dove R_dn raggiunge C.
    (_, k1, n1), (_, k2, n2) = du_, dd_
    kmx = min(10.0, 0.9 * min(tu["k"][-1], td["k"][-1]))
    s = (k1 >= 3) & (k1 <= kmx)
    C = float(np.median(n1[s] * (k1[s] ** 2 + a0(k1[s]) / 2) ** 2))
    jx = np.flatnonzero((k2 > 2) & (n2 * (k2 ** 2 + a0(k2) / 2) ** 2 >= C))
    kx = float(k2[jx[0]]) if jx.size else 6.0
    m_ = k2 < kx
    dentro = np.trapezoid(np.append(k2[m_] * n2[m_], kx * np.interp(kx, k2, n2)), np.append(k2[m_], kx)) / (2 * np.pi)
    ndc = (dentro + C / (4 * np.pi * (kx * kx + float(a0(kx)) / 2))) / (kd ** 2 / (4 * np.pi))
    righe.append(f"{tag:12s} it {it:3d}  g {g:+.5f}  n/lib entro kF+KR up {du_[0]:.4f} dn {dd_[0]:.4f}   a0(8) {float(a0(8.0)):7.2f}"
                 f"   | Tan con C_up {C:.3f}: dn {ndc:.4f} (coda da k_x {kx:.2f})")
    righe.append("      k_c:         " + "  ".join(f"{t[0]:6.2f}" for t in tan.values()))
    righe.append("      n/lib up:    " + "  ".join(f"{t[1]['up'][0]:6.4f}" for t in tan.values()))
    righe.append("      n/lib dn:    " + "  ".join(f"{t[1]['dn'][0]:6.4f}" for t in tan.values()))
    righe.append("      C up:        " + "  ".join(f"{t[1]['up'][1]:6.3f}" for t in tan.values()))
    righe.append("      C dn:        " + "  ".join(f"{t[1]['dn'][1]:6.3f}" for t in tan.values()))
if not dati:
    sys.exit("nessuno stato trovato")
testo = "\n".join(righe)
print(testo)

# figura: righe = R(k), n(k) k^4, -Im D(kF, iw); colonne = stati
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTO, "axes.labelcolor": TXT, "xtick.color": MUTO, "ytick.color": MUTO,
                     "axes.facecolor": SUP, "figure.facecolor": SUP, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})
nc = len(dati)
fig, ax = plt.subplots(3, nc, figsize=(3.3 * nc, 8.4), squeeze=False)
for j, d in enumerate(dati):
    for nome, (dens, col) in (("up (maggioritario)", (d["du"], SU)), ("dn (minoritario)", (d["dd"], SD))):
        _, k, nk = dens
        s = (k > 1.5) & (k <= k.max())
        Rk = nk[s] * (k[s] ** 2 + d["a0"](k[s]) / 2) ** 2
        ax[0, j].plot(k[s], Rk, color=col, lw=1.6, label=nome)
        ax[1, j].plot(k[s], nk[s] * k[s] ** 4, color=col, lw=1.6, label=nome)
    for nome, W, col in (("up", d["Wu"], SU), ("dn", d["Wd"], SD)):
        ax[2, j].loglog(d["w"], np.maximum(W, 1e-12), color=col, lw=1.6, label=nome)
    ax[0, j].axvspan(4.5, 7.5, color="#d9d8d3", alpha=0.6, lw=0)
    for r in (0, 1):
        ax[r, j].set_xscale("log")
        ax[r, j].set_xlim(1.5, 33)
        ax[r, j].set_xticks([2, 4, 6, 8, 12, 16, 24, 32])
        ax[r, j].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax[r, j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[2, j].set_ylim(1e-8, None)
    ax[0, j].set_title(f"P = {d['P']:.2f}  (it {d['it']})", color=TXT, fontsize=10)
    ax[0, j].set_xlabel("k / kF")
    ax[1, j].set_xlabel("k / kF")
    ax[2, j].set_xlabel("ω / E_F")
    if j == 0:
        ax[0, j].set_ylabel("R(k) = n(k) (k² + a0/2)²")
        ax[1, j].set_ylabel("n(k) k⁴")
        ax[2, j].set_ylabel("−Im D(kF, iω)")
        ax[0, j].legend(frameon=False, fontsize=8, loc="upper left")
for a in list(ax[0]) + list(ax[1]):                      # valori negativi visibili (sono un difetto, non vanno nascosti)
    lo, hi = a.get_ylim()
    a.set_ylim(max(min(lo, 0.0), -3.0), min(hi, 12))
fig.suptitle("Coda di Tan: R(k) piatto => n(k) = C/(k² + a0/2)²;  grigio = finestra di attacco (k_c = 6)", color=TXT, fontsize=10)
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
base = f"{OUT}/coda_{dati[0]['tag']}_{dati[-1]['tag']}"
fig.savefig(base + ".png", dpi=130)
open(base + ".txt", "w").write(testo + "\n")
print(f"figura {base}.png, tabella {base}.txt")
