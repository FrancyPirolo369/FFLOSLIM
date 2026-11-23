#!/usr/bin/env python3
"""Prova (16 nov 2026, freq_reali): quanto cambia ImSigma(kF, w) a w piccola se la riga statica della coppia e' resa liscia
(fflo/riga_statica.py) invece di fissare il pin sulla riga piu' alta?
ImSigma a forza bruta (formule di test/integration_audit/sigma_eps_ir/brute_sigma.py dell'originale: A_pair lineare fra le
righe Q come nel motore, angolo fittissimo), partner = cuba dell'iterazione prima.  Due coppie:
  prod    A_pair di produzione (iterNNN/density/proxy_pair_pinned.npz)
  grezza  rifatta qui dalla tabella con la stessa regola di produzione (controllo: deve dare lo stesso di prod)
  liscia  riga statica lisciata, pin sul massimo continuo, grappolo di righe Q attorno al nuovo massimo (come farebbe
          l'iterazione dopo: ReGamma^-1 e ImGamma^-1 interpolate lineari in Q, riga statica = curva liscia)
Uso (da freq_reali): python3 test/prove/prova_sigma_riga.py RUN IT SPIN VARIANTE W1:W2:.. [WORKERS]     (RUN in ../out/cluster)"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.density import load_seed, pair_pole_deposit
from fflo.pair_shifted import load_pair_table, apply_shift_to_pair_table
from fflo import riga_statica

RAD = "../out/cluster"
DELTA = 1e-6
_C = {}


def setup(run, it, spin, k):
    partner = "up" if spin == "down" else "down"
    c = load_seed(Path(glob.glob(f"{RAD}/{run}/iter{it - 1:03d}/next_cubes/A_komega_spin{partner}_iter*.npz")[0]))
    _C.update(kc=np.asarray(c["k"]), wc=np.asarray(c["w"]), res=np.asarray(c["res"]), ims=np.asarray(c["ims"]),
              s0=float(c["sigma0"]), mu=float(c["mu_up"] if partner == "up" else c["mu_dn"]), eta=float(c["eta"]),
              k=float(k), cache={})


def rows_at(e):
    e = float(e)
    if e not in _C["cache"]:
        re = np.array([np.interp(e, w, r) for w, r in zip(_C["wc"], _C["res"])]) - _C["s0"]
        g = np.abs(np.array([np.interp(e, w, s) for w, s in zip(_C["wc"], _C["ims"])])) + _C["eta"]
        _C["cache"][e] = (re, g)
    return _C["cache"][e]


def f_pole(p, e):
    re, g = rows_at(e)
    return e - (p * p - _C["mu"]) - np.interp(p, _C["kc"], re), np.interp(p, _C["kc"], g)


def theta_grid(q, e, n_base=3000):
    k = _C["k"]
    th = np.concatenate((np.linspace(0, np.pi, n_base), np.geomspace(1e-10, 0.05, 300), np.pi - np.geomspace(1e-10, 0.05, 300)))
    th = np.unique(np.clip(th, 0, np.pi))
    p = np.sqrt(np.maximum(q * q + k * k - 2 * q * k * np.cos(th), 0.0))
    F, g = f_pole(p, e)
    extra = []
    for i in np.flatnonzero(np.sign(F[:-1]) * np.sign(F[1:]) < 0):
        t = F[i] / (F[i] - F[i + 1])
        tc = th[i] + t * (th[i + 1] - th[i])
        dF = abs((F[i + 1] - F[i]) / max(th[i + 1] - th[i], 1e-300))
        gt = max(0.5 * (g[i] + g[i + 1]) / max(dF, 1e-300), 1e-14)
        span = 4 * (np.pi / n_base) + 50 * gt
        u = np.linspace(-np.arctan(span / gt), np.arctan(span / gt), 801)
        extra.append(tc + gt * np.tan(u))
    if extra:
        th = np.unique(np.clip(np.concatenate([th] + extra), 0, np.pi))
    return th


def t_of(q, e):
    k = _C["k"]
    th = theta_grid(q, e)
    p = np.sqrt(np.maximum(q * q + k * k - 2 * q * k * np.cos(th), 0.0))
    F, g = f_pole(p, e)
    return 2.0 * np.trapezoid(g / np.pi / (F * F + g * g), th)


def job(args):
    q, eps = args
    return [t_of(q, e) for e in eps]


def coppia(run, it, variante, qff, kf_dn):
    d = f"{RAD}/{run}/iter{it:03d}"
    if variante == "prod":
        pr = np.load(f"{d}/density/proxy_pair_pinned.npz")
        return np.asarray(pr["q"]), np.asarray(pr["omega"]), np.asarray(pr["A_pair"]), float(pr["pair_q_selected"]), float(pr["pair_shift"])
    t = load_pair_table(f"{d}/pairbuild/pair/pair_gamma_table.npz")
    q, w = np.asarray(t["q"], float), np.asarray(t["omega"], float)
    iw = int(np.argmin(np.abs(w)))
    if variante == "grezza":
        m = (q > 1e-9) & (q <= 2 * qff)
        j = int(np.flatnonzero(m)[np.argmax(t["ReInvGamma"][m, iw])])
        qs, base = float(q[j]), None
    else:
        t, o = riga_statica.applica(t, qff, q_max_cerca=2 * qff, kf_dn=kf_dn)
        qs, base = o["q_star"], o["r_star"]
        print(f"   riga liscia: {o['modo']}, Q* = {qs / qff:.5f} qff, righe abbassate {o['righe_abbassate']}, finestre "
              + "; ".join(f"[{f['finestra'][0] / qff:.3f}, {f['finestra'][1] / qff:.3f}] rms {1e6 * f['rms']:.1f}e-6" for f in o["finestre"]), flush=True)
        if o["modo"] == "anello":
            # grappolo attorno al nuovo massimo: righe nuove = interpolazione lineare in Q, riga statica rimessa sulla parabola
            # locale per i tre nodi piu' vicini (cosi' la curvatura al massimo e' quella della curva liscia)
            dcl = np.geomspace(3e-5, 0.006, 14)
            qn = np.unique(np.concatenate([q, [qs], qs - dcl, qs + dcl]))
            re, im = np.asarray(t["ReInvGamma"]), np.asarray(t["ImInvGamma"])
            j1 = np.clip(np.searchsorted(q, qn), 1, q.size - 1)
            fr = ((qn - q[j1 - 1]) / (q[j1] - q[j1 - 1]))[:, None]
            re_n = (1 - fr) * re[j1 - 1] + fr * re[j1]
            im_n = (1 - fr) * im[j1 - 1] + fr * im[j1]
            f = [f for f in o["finestre"] if f["modo"] == "anello"][0]
            mm = (q >= f["finestra"][0]) & (q <= f["finestra"][1])
            c = np.polyfit(q[mm] - qs, re[mm, iw], 3)
            nuovo = ~np.isin(qn, q) & (qn >= f["finestra"][0]) & (qn <= f["finestra"][1])
            re_n[nuovo] += (np.polyval(c, qn[nuovo] - qs) - re_n[nuovo, iw])[:, None]
            t = dict(t)
            t["q"], t["ReInvGamma"], t["ImInvGamma"] = qn, re_n, im_n
            base = max(base, float(np.max(re_n[(qn > 1e-9) & (qn <= 2 * qff), iw])))
    sh = apply_shift_to_pair_table(t, qs, subcritical_delta=DELTA, eta_floor_mode="exact_zero", base_shift_override=base)
    sh, n, wp = pair_pole_deposit(sh)
    return np.asarray(sh["q"]), np.asarray(sh["omega"]), np.asarray(sh["A_pair"]), qs, float(sh["pair_shift"])


def main():
    run, it, spin, variante, ws = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    P = float("0." + run.split("_")[0][3:])
    qff = (1 + P) ** 0.5 - (1 - P) ** 0.5
    k = (1 + P) ** 0.5 if spin == "up" else (1 - P) ** 0.5
    if os.environ.get("K_OFF"):
        k += float(os.environ["K_OFF"])
    targets = [float(x) for x in ws.split(":")]
    qr, wr, ar, qs, shift = coppia(run, it, variante, qff, (1 - P) ** 0.5)
    near = np.array([np.trapezoid(np.abs(a[np.abs(wr) < 0.05]), wr[np.abs(wr) < 0.05]) for a in ar])
    qmax = float(qr[np.flatnonzero(near > 1e-9 * near.max())[-1]])
    wmax = max(abs(x) for x in targets)
    eps = np.unique(np.concatenate((-np.geomspace(1e-8, 1.15 * wmax, 60), [0.0], np.geomspace(1e-8, 1.15 * wmax, 60))))
    qn, qw, apq = [], [], []
    for j in range(qr.size - 1):
        lo, hi = qr[j], qr[j + 1]
        if lo >= qmax:
            break
        n = 16 if hi <= 1.5 else 6
        x, wg = np.polynomial.legendre.leggauss(n)
        qq = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        fr = (qq - lo) / (hi - lo)
        qn.append(qq); qw.append(0.5 * (hi - lo) * wg)
        apq.append((1 - fr)[:, None] * ar[j][None, :] + fr[:, None] * ar[j + 1][None, :])
    qn, qw, apq = np.concatenate(qn), np.concatenate(qw), np.concatenate(apq)
    print(f"{run} it{it} Sigma_{spin}(k = {k:.4f}) coppia {variante}: Q* = {qs / qff:.5f} qff, shift {shift:+.7f}, Q fino a {qmax:.2f} ({qn.size} nodi)", flush=True)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(run, it, spin, k)) as ex:
        T = np.array(list(ex.map(job, [(q, eps) for q in qn], chunksize=8)))
    tot = []
    for wt in targets:
        lo, hi = (0.0, wt) if wt > 0 else (wt, 0.0)
        sg = 1.0 if wt > 0 else -1.0
        seg = np.unique(np.concatenate(([lo, hi], wr[(wr > lo) & (wr < hi)], np.linspace(lo, hi, 201))))
        ap_seg = np.array([np.interp(seg, wr, a) for a in apq])
        t_seg = np.array([np.interp(seg - wt, eps, t) for t in T])
        per_q = -(1 / (4 * np.pi)) * qn * np.trapezoid(ap_seg * t_seg, seg, axis=1) * sg
        tot.append(float(np.sum(per_q * qw)))
        print(f"   w = {wt:+.1e}: ImSigma {tot[-1]:+.6e}", flush=True)
    os.makedirs("out/prove", exist_ok=True)
    np.savez(f"out/prove/sigma_{run}_{spin}_{variante}.npz", w=np.array(targets), im=np.array(tot), qstar=qs, shift=shift)


if __name__ == "__main__":
    main()
