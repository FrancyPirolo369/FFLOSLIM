#!/usr/bin/env python3
"""Il run "buono" del ciclo Matsubara sct_poli (11 nov 2026): P <= 0.65 storie poliL (Sigma in ln Omega, convergite),
P >= 0.75 storie poliKL (piu' resto pieno della bolla, griglia KR 32).  Linea critica entro +-0.05 dalla pipeline fino a P = 0.95.
Copia stati e log in out/matsubara_buono/ (istantanea), scrive il manifesto (storia, iterazioni, g, impostazioni, densita') e le figure
delle funzioni: profilo statico della coppia, smorzamento a kF, D statica, n(k) e coda di Tan R(k) = n(k)(k^2 + a0/2)^2.
Uso (da X_FFLO_SLIM): python3 test/integration_audit/isola_buono.py"""
import os, re, shutil, sys
for k_, v_ in (("KR", "32"), ("NKT", "44"), ("WT_MAX", "2000"), ("NWT", "70"), ("OMP_NUM_THREADS", "1")):
    os.environ.setdefault(k_, v_)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sct_radiale as sr, sct_poli as sp

R = "out/report_20261103/mini_sct"
OUT = "out/matsubara_buono"
SCELTA = {0.10: "poliL", 0.20: "poliL", 0.40: "poliL", 0.65: "poliL",
          0.75: "poliKL", 0.85: "poliKL", 0.90: "poliKL", 0.95: "poliKL", 0.97: "poliKL"}
PIPE = {0.10: -2.448, 0.20: -1.412, 0.40: 0.113, 0.65: 0.840, 0.75: 1.148, 0.85: 1.528, 0.90: 1.694, 0.95: 1.936, 0.97: 1.990}
os.makedirs(OUT, exist_ok=True)

stati, righe = {}, []
righe.append("# Run 'buono' Matsubara sct_poli: istantanea di " + os.popen("date '+%d %b %Y %H:%M'").read().strip())
righe.append("# P    storia     it  fermo   g ciclo    g pipe   diff    Q*/Q_FF   D(smorz)  lambda0 up/dn   n/lib KR up/dn   n/lib Tan(k_c 6) up/dn   impostazioni")
for P, suf in SCELTA.items():
    tag = f"M{P:.2f}{suf}"
    f, fl = f"{R}/{tag}.npz", f"{R}/{tag}.log"
    if not os.path.exists(f):
        righe.append(f"  {P:.2f}  {tag}: manca lo stato")
        continue
    shutil.copy2(f, OUT)
    if os.path.exists(fl):
        shutil.copy2(fl, OUT)
    z = np.load(f)
    tx = open(fl, errors="ignore").read() if os.path.exists(fl) else ""
    it = re.findall(r"\] cupola .*", tx)
    ult = it[-1] if it else ""
    g = float(re.search(r"g ciclo ([-+][\d.]+)", ult).group(1)) if ult else float("nan")
    lam = re.search(r"lambda0 ([-+][\d.]+) ([-+][\d.]+)", ult)
    dd = re.search(r"D ([\d.]+) -> ([\d.]+)", ult)
    nkr = re.search(r"n/lib \(k <= kF\+KR\) up ([\d.]+) dn ([\d.]+)", ult)
    ntan = re.search(r"Tan k_c [\d.]+: n/lib up ([\d.]+) dn ([\d.]+)", ult)
    imp = re.findall(r"== job \d+ giro \d+ da \S+ \((.*?)\)", tx)
    fermo = "convergenza:" in tx[-1500:]
    righe.append(f"  {P:.2f}  {tag:11s} {len(it):3d}  {'si' if fermo else 'no':5s} {g:+9.5f}  {PIPE[P]:+7.3f} {g - PIPE[P]:+7.3f}   "
                 f"{float(z['xtop']):7.4f}   {float(dd.group(2)) if dd else float('nan'):7.4f}   "
                 f"{lam.group(1) if lam else '?'} {lam.group(2) if lam else '?'}   "
                 f"{nkr.group(1) if nkr else '?'} {nkr.group(2) if nkr else '?'}        "
                 f"{ntan.group(1) if ntan else '-'} {ntan.group(2) if ntan else '-'}       {imp[-1] if imp else ''}")
    stati[P] = (tag, z)
open(f"{OUT}/MANIFESTO.txt", "w").write("\n".join(righe) + "\n")
print("\n".join(righe))

# --- figure delle funzioni (P in scala sequenziale: un solo tono, chiaro -> scuro)
TXT, MUTO, SUP, GRIGLIA = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTO, "axes.labelcolor": TXT, "xtick.color": MUTO, "ytick.color": MUTO,
                     "axes.facecolor": SUP, "figure.facecolor": SUP, "axes.grid": True, "grid.color": GRIGLIA, "grid.linewidth": 0.6})
Ps = sorted(stati)
col = {P: plt.cm.Blues(0.35 + 0.6 * i / max(1, len(Ps) - 1)) for i, P in enumerate(Ps)}
fig, ax = plt.subplots(4, 2, figsize=(11, 15))
for P in Ps:
    tag, z = stati[P]
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    c = col[P]
    lab = f"P {P:.2f}"
    # (0,0) profilo statico della coppia: 1e5 [Pi(Q,0) - Pi(Q_FF,0)] contro Q/Q_FF
    ax[0, 0].plot(z["xs"], z["p0"], color=c, lw=1.4, label=lab)
    # (0,1) stesso profilo, zoom Q < 1.5 Q_FF
    m_ = z["xs"] < 1.5
    ax[0, 1].plot(z["xs"][m_], z["p0"][m_], color=c, lw=1.4)
    wt = z["wt"]
    for j, (kk, dmat, kf) in enumerate(((z["ku"], z["du"], ku), (z["kd"], z["dd"], kd))):
        i0 = int(np.argmin(np.abs(kk - kf)))
        ax[1, j].loglog(wt, np.maximum(-dmat[:, i0].imag, 1e-12), color=c, lw=1.4, label=lab)
        d0 = (z["d0u"] if j == 0 else z["d0d"]).real
        s = kk <= kf + 8.0
        ax[2, j].plot(kk[s] / kf, d0[s], color=c, lw=1.4, label=lab)
    # n(k) dallo stato (stimatore diretto), fino a kF + 8
    tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
    td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
    su_, sd_ = sp.Stato(tu, ku), sp.Stato(td, kd)
    a0 = lambda k: su_.d0(np.clip(k, su_.kt[0], su_.kt[-1])) + sd_.d0(np.clip(k, sd_.kt[0], sd_.kt[-1])) - 2.0
    for j, st in enumerate((su_, sd_)):
        _, k, nk = sp.densita(st, kmax=st.kf + 8.0)
        ax[3, j].semilogy(k, np.maximum(nk, 1e-8), color=c, lw=1.4, label=lab)
nomi = ("maggioritario (up)", "minoritario (dn)")
ax[0, 0].set(xlabel="Q / Q_FF", ylabel="1e5 [Π(Q,0) − Π(Q_FF,0)]", title="Profilo statico della coppia (cupola, pin)")
ax[0, 1].set(xlabel="Q / Q_FF", title="zoom Q < 1.5 Q_FF")
ax[0, 0].legend(frameon=False, fontsize=8, ncol=2)
for j in range(2):
    ax[1, j].set(xlabel="ω / E_F", ylabel="−Im D(kF, iω)", title=f"Smorzamento a kF, {nomi[j]}")
    ax[2, j].set(xlabel="k / kF", ylabel="Re D(k, 0)", title=f"D statica, {nomi[j]}")
    ax[3, j].set(xlabel="k", ylabel="n(k)", title=f"Occupazione, {nomi[j]} (fino a kF + 8)")
    ax[1, j].set_ylim(1e-8, None)
ax[3, 1].legend(frameon=False, fontsize=8, ncol=2)
fig.suptitle("Run 'buono' Matsubara (sct_poli: poliL P ≤ 0.65, poliKL P ≥ 0.75)", color=TXT, fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/funzioni.png", dpi=120)
print(f"figura {OUT}/funzioni.png, manifesto {OUT}/MANIFESTO.txt")
