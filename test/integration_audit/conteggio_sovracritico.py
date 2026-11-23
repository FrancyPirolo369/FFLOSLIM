#!/usr/bin/env python3
"""Eccesso di densita' contro area sovracritica in Q (4 nov 2026).
Ipotesi: ogni stato Q con ReGamma_s^-1(Q, 0) > 0 conta come una coppia occupata, quindi a kF fissato
    n_s - kF_s^2/2 = N_B = int_{ReGamma_s^-1(Q,0) > 0} Q dQ      (unita' del codice: n_s = kF_s^2/2 senza interazione)
uguale per i due spin.  Usa solo file esistenti: tabella dell'iterazione + pair_shift + densita' grezza (alpha_1).
ReGamma_s^-1(Q, 0) = ReInvGamma(Q, 0) - pair_raw_thouless_shift; zeri fra righe per interpolazione lineare.
Uso (radice di SLIM): python3 test/integration_audit/conteggio_sovracritico.py GLOB_RUN [GLOB_RUN ...]
Stampa: P, run, it, pin/Q_FF, N_B, eccesso up, eccesso dn, resto up, resto dn, intervalli sovracritici in Q/Q_FF."""
import glob
import os
import re
import sys

import numpy as np


def area_positiva(q, r):
    """int Q dQ dove r(Q) > 0, r lineare fra le righe; restituisce anche gli intervalli."""
    tot, seg, start = 0.0, [], None
    for i in range(q.size - 1):
        a, b, ra, rb = q[i], q[i + 1], r[i], r[i + 1]
        if ra > 0 and rb > 0:
            lo, hi = a, b
        elif ra > 0 >= rb:
            lo, hi = a, a + (b - a) * ra / (ra - rb)
        elif rb > 0 >= ra:
            lo, hi = a + (b - a) * (-ra) / (rb - ra), b
        else:
            continue
        tot += 0.5 * (hi * hi - lo * lo)
        if start is not None and abs(lo - start[1]) < 1e-12:
            start[1] = hi
        else:
            if start is not None:
                seg.append(tuple(start))
            start = [lo, hi]
    if start is not None:
        seg.append(tuple(start))
    return tot, seg


def una(run, itd):
    t = os.path.join(itd, "pairbuild", "pair", "pair_gamma_table.npz")
    s = os.path.join(itd, "density", "density_summary.txt")
    if not (os.path.exists(t) and os.path.exists(s)):
        return None
    txt = open(s).read()
    m = re.search(r"^alpha_1 (\S+) \S+ \S+ (\S+) ", txt, re.M)
    sh = re.search(r"^pair_raw_thouless_shift (\S+)", txt, re.M)
    qs = re.search(r"^pair_q_selected (\S+)", txt, re.M)
    mu_u = re.search(r"^mu_input_up (\S+)", txt, re.M)
    mu_d = re.search(r"^mu_input_down (\S+)", txt, re.M)
    if not all((m, sh, qs, mu_u, mu_d)):
        return None
    nu, nd, shift, qsel, mu, md = float(m.group(1)), float(m.group(2)), float(sh.group(1)), float(qs.group(1)), float(mu_u.group(1)), float(mu_d.group(1))
    with np.load(t, allow_pickle=True) as x:
        q, w = np.asarray(x["q"]), np.asarray(x["omega"])
        iw = int(np.argmin(np.abs(w)))
        r = np.asarray(x["ReInvGamma"])[:, iw] - shift
    ord_ = np.argsort(q)
    q, r = q[ord_], r[ord_]
    nb, seg = area_positiva(q, r)
    qff = np.sqrt(mu) - np.sqrt(md)
    return dict(P=(mu - md) / (mu + md), it=int(os.path.basename(itd)[4:]), pin=qsel / qff, nb=nb, eu=nu - mu / 2, ed=nd - md / 2,
                seg=" ".join(f"[{a / qff:.3f},{b / qff:.3f}]" for a, b in seg[:4]), rmax=float(r.max()) * 1e5)


print(f"{'run':24s} {'it':>3s} {'pin/QFF':>8s} {'R_max e-5':>9s} {'N_B':>8s} {'ecc up':>8s} {'ecc dn':>8s} {'resto up':>9s} {'resto dn':>9s}  zone sovracritiche Q/QFF")
for pat in sys.argv[1:]:
    for run in sorted(glob.glob(pat)):
        for itd in sorted(glob.glob(os.path.join(run, "iter[0-9][0-9][0-9]"))):
            try:
                d = una(run, itd)
            except Exception as e:
                print(f"{os.path.basename(run):24s} {os.path.basename(itd)} errore {e}", flush=True)
                continue
            if d is None:
                continue
            print(f"{os.path.basename(run):24s} {d['it']:3d} {d['pin']:8.4f} {d['rmax']:9.2f} {d['nb']:8.5f} {d['eu']:+8.5f} {d['ed']:+8.5f} {d['eu'] - d['nb']:+9.5f} {d['ed'] - d['nb']:+9.5f}  {d['seg']}", flush=True)
