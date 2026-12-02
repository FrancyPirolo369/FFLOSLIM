#!/usr/bin/env python3
"""ImPi(Q, Omega) a T = 0 con quadrature che SEGUONO i picchi, versione vettorizzata di eb_proto (23 nov 2026).

Stessa formula e normalizzazione di eb_proto.impi (nessuna sottrazione, si integra il prodotto completo A_up A_dn):
    ImPi = (1/4pi) int deps K(eps) int_0^{Lambda^2} dx A_up(x, eps) int_0^pi dtheta A_dn(u(theta), Omega - eps),
    u(theta) = m - r cos(theta),  m = x + Q^2,  r = 2 sqrt(x) Q   (u = |Q - p|^2).
Differenze da eb_proto, solo di velocita':
  - integrale angolare: UNA griglia in u per ogni eps, adattata ai picchi del partner (mappa tan + graduazione geometrica
    verso la griglia di base), uguale per tutti i nodi x.  A_dn e' lineare a tratti in u e il peso 1/sqrt((u-lo)(hi-u))
    si integra ESATTAMENTE su ogni cella: int w du = d(theta), int u w du = m d(theta) - r d(sin theta).  La tangenza
    (picco del partner sul bordo del cerchio, Q = Q_FF) e' trattata esattamente.  Tutti i nodi x insieme: prodotto
    matrice (n_x, n_u) per vettore;
  - picchi in x (A_up) e in u (A_dn) e firme geometriche per i punti singolari in eps: scansioni vettorizzate su tutte
    le eps insieme.
Uso (radice di SLIM):
  python3 test/energy_bubble/eb_vett.py valida CUBA_UP.npz RIFERIMENTO.npz [--workers 6] [--lam 8]
     confronto con i punti adattivi di eb_proto salvati da test/integration_audit/impi_qff_rf018.py (chiavi q, omega, adattiva)
  python3 test/energy_bubble/eb_vett.py libero [--P 0.7]      fermioni liberi contro la formula all'arcoseno"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eb_proto as E                                                # noqa: E402


# ---------------------------------------------------------------------------- picchi, vettorizzati su molte frequenze
def picchi_molti(f, ws, x_lo, x_hi, n_scan=2400, n_sec=3):
    """Per ogni w di ws: lista di (centro, larghezza) dei picchi di A(x, w) in x in [x_lo, x_hi] (come E.Field.peaks)."""
    ws = np.atleast_1d(np.asarray(ws, float))
    if x_hi <= x_lo:
        return [[] for _ in ws]
    xs = np.linspace(x_lo, x_hi, n_scan)
    d, _ = f.denom(xs[None, :], ws[:, None])
    iw, ix = np.nonzero(np.sign(d[:, :-1]) * np.sign(d[:, 1:]) < 0)
    out = [[] for _ in ws]
    if iw.size == 0:
        return out
    x0, x1, d0, d1 = xs[ix], xs[ix + 1], d[iw, ix], d[iw, ix + 1]
    w = ws[iw]
    for _ in range(n_sec):                                   # secanti con bracketing, tutte le radici insieme
        xm = x0 - d0 * (x1 - x0) / (d1 - d0)
        dm, _ = f.denom(xm, w)
        stesso = np.sign(dm) == np.sign(d0)
        x0, d0 = np.where(stesso, xm, x0), np.where(stesso, dm, d0)
        x1, d1 = np.where(stesso, x1, xm), np.where(stesso, d1, dm)
    xm = x0 - d0 * (x1 - x0) / (d1 - d0)
    h = np.maximum(1e-7, 1e-4 * np.maximum(1.0, np.abs(xm)))
    dp, _ = f.denom(xm + h, w)
    dmn, _ = f.denom(xm - h, w)
    _, g = f.denom(xm, w)
    larg = g / np.maximum(np.abs(dp - dmn) / (2 * h), 1e-12)
    for a, c, gg in zip(iw, xm, larg):
        out[a].append((float(c), float(gg)))
    return out


def firme(Q, om, es, up, dn, xmax, n_scan=800):
    """Firma geometrica (come E.feasible) per ogni eps di es."""
    pu = picchi_molti(up, es, 0.0, xmax, n_scan)
    pd = picchi_molti(dn, om - np.asarray(es), 0.0, (math.sqrt(xmax) + Q) ** 2, n_scan)
    out = []
    for a, b in zip(pu, pd):
        sig = []
        for xu, _ in a:
            ku = math.sqrt(max(xu, 0.0))
            for xd, _ in b:
                sig.append((ku - Q) ** 2 < xd < (ku + Q) ** 2)
                sig.append(xd > xu)
        out.append((len(a), len(b), tuple(sig)))
    return out


def eps_rotture(Q, om, up, dn, xmax, n_scan=300, n_bis=12):
    a, b = sorted((0.0, om))
    es = np.linspace(a, b, n_scan + 1)[1:-1]
    sg = firme(Q, om, es, up, dn, xmax)
    out = []
    for j in np.flatnonzero([sg[i] != sg[i + 1] for i in range(len(es) - 1)]):
        lo, hi, slo = es[j], es[j + 1], sg[j]
        for _ in range(n_bis):
            mm = 0.5 * (lo + hi)
            if firme(Q, om, [mm], up, dn, xmax)[0] == slo:
                lo = mm
            else:
                hi = mm
        out.append(0.5 * (lo + hi))
    return out


# ---------------------------------------------------------------------------- griglia in u del partner
def vertici_u(picchi, umax, kmax_base, dk_base=0.005, n_pk=41, t_in=2.0, ratio=1.06):
    """Vertici in u in [0, umax]: base uniforme in k (passo dk_base), piu' per ogni picco (c, g): n_pk vertici uniformi in
    s su c + g tan(s) per |u - c| <= t_in g, poi vertici c -+ d con d graduato geometricamente (x ratio) fino a 3 passi della
    base.  (23 nov: uniformi in s fino a 40 g davano celle grandi quanto la distanza dal centro nelle code: +2.9% sui liberi)"""
    kb = np.arange(0.0, math.sqrt(umax) + dk_base, dk_base)
    v = [np.minimum(kb * kb, umax), [0.0, umax]]
    for c, g in picchi:
        if g <= 0 or not (-t_in * g < c < umax + t_in * g):
            continue
        s1 = math.atan(t_in)
        v.append(c + g * np.tan(np.linspace(-s1, s1, n_pk)))
        base = 2.0 * math.sqrt(max(c, dk_base)) * dk_base        # passo della base in u attorno a c
        d = t_in * g * ratio ** np.arange(0, max(1, int(math.ceil(math.log(max(3 * base / (t_in * g), 1.0 + 1e-12))
                                                                       / math.log(ratio))) + 1))
        v.append(c - d)
        v.append(c + d)
    u = np.unique(np.clip(np.concatenate(v), 0.0, umax))
    return u[np.concatenate(([True], np.diff(u) > 1e-15))]


# ---------------------------------------------------------------------------- la bolla
def media_angolare(xu, ku, Q, ub, ab):
    """int_0^pi dtheta A_dn(u(theta)) per ogni x, con A_dn lineare a tratti sui vertici ub e il peso 1/sqrt((u-lo)(hi-u))
    integrato esattamente su ogni cella.  Solo le celle che toccano [lo(x), hi(x)] = [(k-Q)^2, (k+Q)^2]: righe di
    lunghezza variabile appiattite (fuori dall'intervallo theta e' costante, 0 o pi, e la cella non contribuisce)."""
    lo, hi = (ku - Q) ** 2, (ku + Q) ** 2
    nu_ = ub.size
    i0 = np.clip(np.searchsorted(ub, lo, side="right") - 1, 0, nu_ - 1)
    i1 = np.clip(np.searchsorted(ub, hi, side="left"), 0, nu_ - 1)
    cnt = np.maximum(i1 - i0 + 1, 1)
    righe = np.repeat(np.arange(xu.size), cnt)
    col = np.repeat(i0, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    m = (xu + Q * Q)[righe]
    r = (2.0 * ku * Q)[righe]
    t = np.clip((m - ub[col]) / r, -1.0, 1.0)
    th = np.arccos(t)
    sn = np.sqrt(np.maximum(0.0, 1.0 - t * t))
    stessa = righe[1:] == righe[:-1]
    c = col[:-1]
    m0 = np.where(stessa, th[1:] - th[:-1], 0.0)
    m1 = m[:-1] * m0 - r[:-1] * np.where(stessa, sn[1:] - sn[:-1], 0.0)
    s = np.append(np.diff(ab) / np.diff(ub), 0.0)
    contr = m0 * ab[c] + (m1 - ub[c] * m0) * s[c]
    return np.bincount(righe[:-1], weights=contr, minlength=xu.size)


def impi_v(Q, om, up, dn, lam=E.LAMBDA, n_eps=4, n_pk=16, n_reg=6, n_pk_u=41, dk_base=0.02, bordi=True, h_max=4.0,
           soglia_x=1e-14):
    if om == 0.0:
        return 0.0
    Q = max(float(Q), 1e-6)
    K = -1.0 if om > 0 else +1.0
    xmax = lam * lam
    umax = (math.sqrt(xmax) + Q) ** 2
    brk = eps_rotture(Q, om, up, dn, xmax)
    ens, ews = E.eps_rule(om, n_eps, brk)
    pk_up = picchi_molti(up, ens, 0.0, xmax)
    pk_dn = picchi_molti(dn, om - ens, 0.0, umax)
    total = 0.0
    for e, we, pu, pd in zip(ens, ews, pk_up, pk_dn):
        nu = om - e
        extra = []
        if bordi:                                    # dove il bordo del cerchio (k -+ Q)^2 incontra un picco del partner
            for c, g in pd:
                for kk in (math.sqrt(max(c, 0.0)) + Q, math.sqrt(max(c, 0.0)) - Q):
                    if kk > 0:
                        extra.append((kk * kk, max(g, 1e-12)))
        xu, wu = E.adapt_rule(0.0, xmax, list(pu) + extra, breaks=(up.mu,), n_pk=n_pk, n_reg=n_reg, h_max=h_max)
        a_up = up.A(xu, e)
        keep = a_up * wu > soglia_x * max(1e-300, float(np.max(np.abs(a_up * wu))))
        xu, wu, a_up = xu[keep], wu[keep], a_up[keep]
        ku = np.sqrt(np.maximum(xu, 0.0))
        ub = vertici_u(pd, umax, math.sqrt(umax), dk_base=dk_base, n_pk=n_pk_u)
        ab = dn.A(ub, nu)
        total += we * K * float(np.sum(wu * a_up * media_angolare(xu, ku, Q, ub, ab)))
    return total / (4.0 * np.pi)


# ---------------------------------------------------------------------------- driver
_F = {}


def _punto(task):
    qv, w, kw = task
    t0 = time.time()
    v = impi_v(qv, w, _F["up"], _F["dn"], **kw)
    return v, time.time() - t0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modo", choices=("valida", "libero"))
    ap.add_argument("cuba", nargs="?")
    ap.add_argument("rif", nargs="?")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--n-pk-u", type=int, default=41)
    ap.add_argument("--dk-base", type=float, default=0.02)
    ap.add_argument("--h-max", type=float, default=4.0)
    ap.add_argument("--fine", action="store_true", help="n_pk 24, n_reg 9, n_eps 8 come il riferimento fine")
    ap.add_argument("--no-bordi", action="store_true")
    ap.add_argument("--P", type=float, default=0.7)
    a = ap.parse_args(argv)
    kw = dict(lam=a.lam, n_pk_u=a.n_pk_u, dk_base=a.dk_base, bordi=not a.no_bordi, h_max=a.h_max)
    kw.update(dict(n_pk=24, n_reg=9, n_eps=8) if a.fine else dict(n_pk=16, n_reg=6, n_eps=4))
    if a.modo == "libero":
        mu_u, mu_d = 1 + a.P, 1 - a.P
        _F["up"], _F["dn"] = E.Field.free(mu_u, 1e-5), E.Field.free(mu_d, 1e-5)
        qff = math.sqrt(mu_u) - math.sqrt(mu_d)
        print("liberi: Q/qff Omega  vettorizzata  esatta(arcoseno)  rapporto")
        for fq in (0.5, 1.0, 1.01, 1.2):
            for w in (-0.1, -0.01, 0.001, 0.01, 0.1, 1.0):
                v = impi_v(fq * qff, w, _F["up"], _F["dn"], **kw)
                ex = E.impi_exact_free(fq * qff, w, mu_u, mu_d)
                print(f"  {fq:5.2f} {w:+7.3f}  {v:+.5e}  {ex:+.5e}  {v / ex if ex else float('nan'):.4f}")
        return 0
    up = a.cuba
    _F["up"], _F["dn"] = E.Field.from_cube(up, "up"), E.Field.from_cube(up.replace("spinup", "spindown"), "down")
    b = np.load(a.rif)
    tasks = [(float(qv), float(w), kw) for qv in b["q"] for w in b["omega"]]
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = pool.map(_punto, tasks, chunksize=1)
    val = np.array([v for v, _ in res]).reshape(len(b["q"]), len(b["omega"]))
    tp = np.array([t for _, t in res])
    qff = float(b["qff"])
    rap = val / b["adattiva"]
    print(f"vettorizzata / eb_proto ({os.path.basename(a.rif)}), {'fine' if a.fine else 'standard'}, n_pk_u {a.n_pk_u}, "
          f"dk_base {a.dk_base}, bordi {not a.no_bordi}")
    print("Q/qff    " + " ".join(f"{w:>+8.4f}" for w in b["omega"]))
    for i, qv in enumerate(b["q"]):
        print(f"{qv / qff:.5f} " + " ".join(f"{x:8.4f}" for x in rap[i]))
    big = np.abs(b["adattiva"]) > 1e-6
    print(f"scarto |rapporto - 1| dove |ImPi| > 1e-6: mediana {np.median(np.abs(rap[big] - 1)):.2e}, max {np.max(np.abs(rap[big] - 1)):.2e}")
    print(f"tempo per punto: mediana {np.median(tp):.2f} s, max {tp.max():.2f} s; totale {time.time() - t0:.0f} s con {a.workers} worker")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
