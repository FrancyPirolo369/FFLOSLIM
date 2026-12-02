#!/usr/bin/env python3
"""Sweep in P a coupling fisso sullo stesso grafico (20 nov 2026): N(nu) in frequenze reali delle run dfixg (d = d* di Matsubara)
per tutte le P, con N(0) esatto di Matsubara alla stessa d come pallini dello stesso colore.
  righe: minoritario, maggioritario;  colonne: N(nu) su |nu| < 1.5, zoom su |nu| < 0.25, N(0) contro P (le due pipeline).
Due passi, per non tenere in memoria piu' cube insieme (5 run in un processo superano 8 GB):
  python3 test/integration_audit/sweep_dos_rf.py calcola CACHE.npz P RUN_DIR STATO_MATSUBARA.npz     (una run per processo)
  python3 test/integration_audit/sweep_dos_rf.py figura OUT.png CACHE1.npz CACHE2.npz ...
Env: GAMMA (0.002, allargamento della DOS dalle cube)."""
import glob
import math
import os
import re
import sys

for k_, v_ in dict(KR="32", NKT="44", QMAX="60", NQH="20", WT_MAX="2000", NWT="70").items():
    os.environ.setdefault(k_, v_)
sys.path.insert(0, "test/integration_audit")
sys.path.insert(0, "test")
import numpy as np                                                  # noqa: E402

GAMMA = float(os.environ.get("GAMMA", "0.002"))
KREF = int(os.environ.get("KREF", "8"))      # sotto-punti in k per intervallo nell'interpolazione di Sigma (piu' alto = meno ondine)
NU = np.arange(-2.0, 2.0 + 1e-9, 0.002)

if sys.argv[1] == "calcola":
    import sct_radiale as sr                                        # noqa: E402
    import sct_poli as sp                                           # noqa: E402
    from plot_dos import dos as dos_rf                              # noqa: E402
    cache, P, run, fm = sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]
    out = dict(P=P, nu=NU, kref=KREF, run=os.path.basename(run.rstrip("/")), stato=os.path.basename(fm)[:-4])
    log = open(f"{run}/loop.log", errors="replace").read()
    out["conv"] = "CONVERGENZA:" in log or os.path.exists(f"{run}/CONVERGED")
    z = np.load(fm)
    for spin, spec in (("down", "dn"), ("up", "up")):
        f = sorted(glob.glob(f"{run}/iter*/next_cubes/A_komega_spin{spin}_iter*.npz"))[-1]
        out["it"] = int(re.search(r"iter(\d+)", f).group(1))
        N, mu_rf, _ = dos_rf(f, NU, GAMMA, KREF, 8.0)
        kf = math.sqrt(1 + P) if spec == "up" else math.sqrt(1 - P)
        t = sr.riporta(z["wt"], z["ku" if spec == "up" else "kd"], z["du" if spec == "up" else "dd"], z["d0u" if spec == "up" else "d0d"], kf)
        out[f"N_{spec}"] = N
        out[f"N0rf_{spec}"] = float(np.interp(0.0, NU, N))
        out[f"N0m_{spec}"] = 0.5 / (1 + sp.Stato(t, kf).lam0)
    np.savez(cache, **out)
    print(f"P {P}: it {out['it']} {'CONVERGED' if out['conv'] else 'in corsa'}  N0 dn rf {out['N0rf_dn']:.3f} M {out['N0m_dn']:.3f}  "
          f"up rf {out['N0rf_up']:.3f} M {out['N0m_up']:.3f}")
    sys.exit(0)

import matplotlib as mpl                                            # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10.5, "axes.labelsize": 11, "legend.fontsize": 8.5, "legend.frameon": False, "lines.linewidth": 1.5,
    "axes.spines.top": False, "axes.spines.right": False,
})
INK, MUTED = "#1f1f1f", "#8a8a8a"
SOLO = os.environ.get("SOLO_RF", "0") == "1"          # 1: solo frequenze reali, niente Matsubara
PUNTI_M = os.environ.get("PUNTI_M", "0") == "1"      # con SOLO_RF: puntini piccolissimi di Matsubara (N(0) esatto alla stessa d)
ALLARGA = float(os.environ.get("ALLARGA", "0"))      # allargamento lorentziano IN PIU' (a posteriori) sulle curve N(nu); N(0) a destra resta senza


def allarga(nu, N, gam):
    """convoluzione con una lorentziana di semilarghezza gam (griglia uniforme, bordi prolungati col valore estremo)"""
    if gam <= 0:
        return N
    h = nu[1] - nu[0]
    m = int(np.ceil(60 * gam / h))
    x = h * np.arange(-m, m + 1)
    ker = (gam / np.pi) / (x * x + gam * gam)
    ker /= ker.sum()
    Np = np.concatenate([np.full(m, N[0]), N, np.full(m, N[-1])])
    return np.convolve(Np, ker, mode="same")[m:-m]
OUT = sys.argv[2]
cs = sorted((dict(np.load(f, allow_pickle=True)) for f in sys.argv[3:]), key=lambda c: float(c["P"]))
Ps = np.array([float(c["P"]) for c in cs])
cm = mpl.colormaps["Purples"]
col = {float(c["P"]): cm(0.4 + 0.55 * (float(c["P"]) - Ps.min()) / max(Ps.max() - Ps.min(), 1e-9)) for c in cs}

# famiglia Matsubara completa (registri della radice) per il pannello N(0) contro P, se c'e' la tabella di dos_famiglia
fam = None
tab = os.environ.get("FAM", "out/dfisso/funzioni/pg_gfisso_0p0952.txt")   # 29 nov: FAM="" per un'altra serie (es. g = -1.5)
if tab and os.path.exists(tab) and (not SOLO or PUNTI_M):
    righe = [r.split() for r in open(tab) if re.match(r"\s+0\.\d", r)]
    fam = np.array([[float(r[0]), float(r[3]), float(r[7])] for r in righe])      # P, N_dn(0), N_up(0)

fig, ax = plt.subplots(2, 3, figsize=(16, 9), layout="constrained", width_ratios=[1.35, 1, 0.9])
for i, (spec, nome) in enumerate((("dn", "minoritario"), ("up", "maggioritario"))):
    for j, lim in enumerate((1.5, 0.25)):
        a = ax[i, j]
        for c in cs:
            P = float(c["P"])
            stato = "convergente" if c["conv"] else f"it {int(c['it'])}, in corsa"
            ps = f"{P:.2f}" if round(P, 2) == P else f"{P:.3f}"
            a.plot(c["nu"], allarga(c["nu"], c[f"N_{spec}"], ALLARGA), color=col[P], lw=1.5 if j == 0 else 1.8, label=f"P {ps}  ({stato})" if j == 0 else None)
            if not SOLO:
                a.plot([0], [float(c[f"N0m_{spec}"])], "o", ms=7, mfc=col[P], mec="white", mew=1.2, zorder=5)
            elif PUNTI_M:
                a.plot([0], [float(c[f"N0m_{spec}"])], "o", ms=2.6, color=INK, zorder=6)
        a.axvline(0, color=MUTED, lw=0.7, ls=":")
        a.axhline(0.5, color=MUTED, lw=0.7, ls=":")
        a.set_xlim(-lim, lim)
        top = max(float(np.max(c[f"N_{spec}"][np.abs(c["nu"]) <= lim])) for c in cs)   # 29 nov: asse y dai dati (a coupling debole N ~ 0.5)
        a.set_ylim(0, max(0.62 if spec == "up" else 0.42, 1.06 * top))
        a.set_xlabel(r"$\nu$  (unita' di $E_F$)")
        a.set_ylabel(r"$N_{%s}(\nu)$  (libera = 0.5)" % ("\\downarrow" if spec == "dn" else "\\uparrow"))
        a.set_title(f"{nome}: N(ν) in frequenze reali" + ("" if j == 0 else ", zoom a E_F") +
                    ("\npallini = N(0) esatto di Matsubara alla stessa d" if j == 0 and not SOLO else
                     "\npuntini neri = N(0) esatto di Matsubara alla stessa d" if j == 0 and PUNTI_M else ""), loc="left", fontsize=10)
        if j == 0:
            # 29 nov: legenda dove non ci sono curve (in alto a sinistra se a nu < -0.5 le curve stanno sotto meta' asse)
            sx = max(float(np.max(c[f"N_{spec}"][(c["nu"] >= -lim) & (c["nu"] < -0.5)])) for c in cs)
            a.legend(loc="upper left" if sx < 0.45 * a.get_ylim()[1] else "lower right", ncol=1)
    a = ax[i, 2]
    if fam is not None and SOLO:
        dentro = (fam[:, 0] >= Ps.min() - 1e-9) & (fam[:, 0] <= Ps.max() + 1e-9)
        a.plot(fam[dentro, 0], fam[dentro, 1 if spec == "dn" else 2], "o", ms=2.6, color=INK, zorder=6,
               label="Matsubara, N(0) esatto alla stessa d")
    elif fam is not None:
        a.plot(fam[:, 0], fam[:, 1 if spec == "dn" else 2], color=INK, lw=1.3, marker="o", ms=4, label="Matsubara, famiglia verificata")
    elif not SOLO:                                   # 29 nov: senza tabella della famiglia, N(0) esatto dei candidati Matsubara delle cache
        a.plot(Ps, [float(c[f"N0m_{spec}"]) for c in cs], color=INK, lw=1.3, marker="o", ms=4, label="Matsubara, N(0) esatto alla stessa d")
    if SOLO:
        a.plot(Ps, [float(c[f"N0rf_{spec}"]) for c in cs], color=MUTED, lw=1.0, zorder=1)
    for c in cs:
        P = float(c["P"])
        a.plot([P], [float(c[f"N0rf_{spec}"])], "D", ms=8, mec=col[P], mfc=col[P] if c["conv"] else "white", mew=1.6, zorder=5)
    a.plot([], [], "D", ms=8, mec=INK, mfc=INK, label="freq. reali, convergente")
    a.plot([], [], "D", ms=8, mec=INK, mfc="white", label="freq. reali, ancora in corsa")
    a.axhline(0.5, color=MUTED, lw=0.7, ls=":")
    a.set_ylim(0, 0.52)
    a.set_xlabel("P")
    a.set_ylabel(r"$N(0)$")
    a.set_title(f"{nome}: N(0) contro P" + ("" if SOLO else " nelle due pipeline"), loc="left", fontsize=10)
    a.legend(loc="lower right")
fig.suptitle(os.environ.get("TITOLO") or (f"Sweep in P in frequenze reali: stati normali a distanza fissata d*(P) dalla criticita' (coupling ~0.095), N(ν) con allargamento lorentziano Γ = {GAMMA + ALLARGA:g}" + (f" ({GAMMA:g} nel calcolo + {ALLARGA:g} a posteriori)" if ALLARGA > 0 else "")
             if SOLO else f"Sweep in P a coupling fisso g = 0.0952: stati normali alla distanza d* di Matsubara, N(ν) in frequenze reali (Γ {GAMMA:g})"),
             x=0.01, ha="left", fontsize=12)
fig.savefig(OUT, dpi=150)
fig.savefig(OUT[:-4] + ".pdf")
print("scritto", OUT)
