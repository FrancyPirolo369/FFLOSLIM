#!/usr/bin/env python3
"""Controllo delle equazioni di sct_radiale con calcoli indipendenti.
  t1 radiale contro quadratura; t3 Pi con k contro forza bruta; t4 Sigma contro forza bruta con Gamma giocattolo;
  t5 coefficiente MSCT contro Eq. 52; t6 FILE P teorema di Luttinger."""
import os, sys
sys_argv = sys.argv[:]
sys.argv = ["x"]
import numpy as np
from scipy.integrate import quad
import sct_radiale as s
import mini_sct as m
from modello_cupola import radiale
WT, NKT = s.WT, s.NKT
cmd = sys_argv[1]


def t1():
    print("t1: radiale contro quadratura")
    for a, b, Q, c, mu, md in ((.01, .01, .2, 1., 1.2, .8), (.01, -.02, .21, .9, 1.15, .82), (-.01, -.03, .3, -.4, 1.2, .8), (-.02, .05, .2, .99, 1.0, .7), (.001, .001, .205, 1., 1.2, .8)):
        f = lambda k: k / ((k * k - mu - 1j * a) * (k * k - 2 * k * Q * c + Q * Q - md + 1j * b))
        pts = sorted({np.sqrt(mu), max(Q * c + np.sqrt(max(Q * Q * c * c - Q * Q + md, 0)), 0.01)})
        re = quad(lambda k: f(k).real, 0, 3, points=pts, limit=4000)[0] + quad(lambda k: f(k).real, 3, np.inf, limit=800)[0]
        im = quad(lambda k: f(k).imag, 0, 3, points=pts, limit=4000)[0] + quad(lambda k: f(k).imag, 3, np.inf, limit=800)[0]
        r = complex(radiale(np.array(a), np.array(b), Q, np.array(c), np.array(mu), np.array(md)))
        print(f"  a {a:+.3f} b {b:+.3f}: chiusa {r:.7f}  quad {complex(re, im):.7f}  |diff| {abs(r - complex(re, im)):.1e}")


def tavola(kf, sg):
    k = s.griglia_k(kf)
    h = 1 / (1 + ((k - kf) / 0.1) ** 2)
    W = 1e-3 + sg * 0.1 * WT ** (2 / 3) / (1 + WT ** (2 / 3))
    R = 0.05 * WT / (1 + WT)
    d0 = 0.3 * (k - kf)
    return dict(k=k, d0=d0 + 0j, d=d0[None, :] + (R - 1j * W)[:, None] * h[None, :])


def t3():
    P = 0.2
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    tu, td = tavola(ku, 1.0), tavola(kd, 1.3)
    s._G.update(mu=mu, md=md, tu=tu, td=td)
    lu = (WT, -tu["d"][:, NKT].imag, tu["d"][:, NKT].real)
    ld = (WT, -td["d"][:, NKT].imag, td["d"][:, NKT].real)
    zero = (WT, 0 * WT + 1e-300, 0 * WT)
    print("t3: Pi(Q, iO) con Sigma(k, iw), codice contro forza bruta (sottrazione del libero, griglie uniformi)")
    for x, O in ((1.0, 0.0), (1.03, 0.0), (1.06, 0.0), (1.03, 0.01), (0.97, 0.01)):
        Q = x * qff
        cod = m.pi_riga((Q, O, lu, ld, mu, md)) + s._dpi((Q, O))
        wn = np.geomspace(1e-5, 200.0, 180)
        ws = [-wn[::-1], wn] if O == 0 else [-wn[::-1], np.linspace(1e-5, O - 1e-5, 60), O + wn]
        th = np.unique(np.concatenate((np.linspace(0, np.pi, 500), np.geomspace(1e-4, np.pi, 400))))
        ka = np.unique(np.concatenate((np.linspace(1e-3, 3, 5000), np.geomspace(3, 200, 300))))
        tot = 0j
        for w in ws:
            nu = O - w
            d1 = s.tab_w(tu, np.abs(w)); d1 = np.where(w[:, None] < 0, np.conj(d1), d1)
            d2 = s.tab_w(td, np.abs(nu)); d2 = np.where(nu[:, None] < 0, np.conj(d2), d2)
            D1 = s.itp(tu["k"], d1, ka)
            a1 = 1j * w[:, None] - (ka * ka - mu)[None, :]
            f = np.empty((w.size, th.size), dtype=complex)
            for it, t in enumerate(th):
                p = np.sqrt(ka * ka - 2 * ka * Q * np.cos(t) + Q * Q)
                a2 = 1j * nu[:, None] - (p * p - md)[None, :]
                D2 = s.itp(td["k"], d2, p)
                f[:, it] = np.trapezoid(ka[None, :] * (1 / ((a1 - D1) * (a2 - D2)) - 1 / (a1 * a2)), ka, axis=1)
            tot += np.trapezoid(np.trapezoid(f, th, axis=1), w)
        br = tot / (4 * np.pi ** 3) + m.pi_riga((Q, O, zero, zero, mu, md))
        print(f"  Q/Q_FF {x:.2f} O {O:.2f}: codice {cod:.6f}  bruta {br:.6f}  diff {abs(cod - br) * 1e5:.1f}e-5", flush=True)


_B = {}


def _riga_th(t):
    Q, O, w, nu, ka0, d1all, d2, tu, td, mu, md = _B["a"]
    c, sn = np.cos(t), np.sin(t)
    lst = [ka0]
    g = np.geomspace(1e-5, 0.5, 160)
    lst += [np.sqrt(mu) - g, np.sqrt(mu) + g]
    disc = md - (Q * sn) ** 2
    if disc > 0:
        for r in (Q * c + np.sqrt(disc), Q * c - np.sqrt(disc)):
            if r > 1e-3:
                lst += [r - g, r + g, [r]]
    ka = np.unique(np.concatenate(lst))
    ka = ka[ka > 1e-4]
    p = np.sqrt(ka * ka - 2 * ka * Q * c + Q * Q)
    a1 = 1j * w[:, None] - (ka * ka - mu)[None, :]
    a2 = 1j * nu[:, None] - (p * p - md)[None, :]
    D1 = s.itp(tu["k"], d1all, ka)
    D2 = s.itp(td["k"], d2, p)
    return np.trapezoid(ka[None, :] * (1 / ((a1 - D1) * (a2 - D2)) - 1 / (a1 * a2)), ka, axis=1)


def t3b():
    """Forza bruta con nodi k fitti attorno ai due cerchi, ad ogni angolo; stato di prova come t3."""
    P = 0.2
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    tu, td = tavola(ku, 1.0), tavola(kd, 1.3)
    s._G.update(mu=mu, md=md, tu=tu, td=td)
    lu = (WT, -tu["d"][:, NKT].imag, tu["d"][:, NKT].real)
    ld = (WT, -td["d"][:, NKT].imag, td["d"][:, NKT].real)
    zero = (WT, 0 * WT + 1e-300, 0 * WT)
    fare = sys_argv[2] == "bruta"
    print(f"t3b griglie codice NW {m.NW} NTH {m.NTH} NWD {s.NWD} NTHK {s.NTHK} NKC {s.NKC}")
    ris = {}
    for x in (1.0, 1.03, 1.06):
        Q = x * qff
        loc = m.pi_riga((Q, 0.0, lu, ld, mu, md)).real
        dp = s._dpi((Q, 0.0)).real
        cod = loc + dp
        br = float("nan")
        if fare:
            wn = np.geomspace(1e-6, 200.0, 260)
            th = np.unique(np.concatenate((np.linspace(0, np.pi, 350), np.geomspace(1e-5, np.pi, 250))))
            if x > 1:
                h = np.arccos(np.clip((mu + Q * Q - md) / (2 * ku * Q), -1, 1))
                gg = np.geomspace(1e-5, 0.5, 120)
                th = np.unique(np.concatenate((th, np.abs(h - gg), h + gg, [h])))
                th = th[th <= np.pi]
            ka0 = np.concatenate((np.linspace(1e-3, 3, 1500), np.geomspace(3, 200, 200)))
            tot = 0j
            for w in (-wn[::-1], wn):
                nu = 0.0 - w
                d1 = s.tab_w(tu, np.abs(w)); d1 = np.where(w[:, None] < 0, np.conj(d1), d1)
                d2 = s.tab_w(td, np.abs(nu)); d2 = np.where(nu[:, None] < 0, np.conj(d2), d2)
                _B["a"] = (Q, 0.0, w, nu, ka0, d1, d2, tu, td, mu, md)
                from concurrent.futures import ProcessPoolExecutor
                import multiprocessing as mp
                with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4")), mp_context=mp.get_context("fork")) as ex:
                    f = np.array(list(ex.map(_riga_th, th, chunksize=8))).T
                tot += np.trapezoid(np.trapezoid(f, th, axis=1), w)
            br = (tot / (4 * np.pi ** 3)).real + m.pi_riga((Q, 0.0, zero, zero, mu, md)).real
        ris[x] = (cod, br, loc, dp)
        print(f"  Q/Q_FF {x:.2f}: codice {cod:.6f} (locale {loc:.6f} + k {dp:+.6f})  bruta {br:.6f}  diff {1e5 * (cod - br):+.1f}e-5", flush=True)
    print(f"  Pi(1.03)-Pi(1): codice {1e5 * (ris[1.03][0] - ris[1.0][0]):+.1f}e-5  bruta {1e5 * (ris[1.03][1] - ris[1.0][1]):+.1f}e-5 | Pi(1.06)-Pi(1): codice {1e5 * (ris[1.06][0] - ris[1.0][0]):+.1f}e-5  bruta {1e5 * (ris[1.06][1] - ris[1.0][1]):+.1f}e-5")


def t4():
    P = 0.2
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    q = m.righe_q(mu, md)
    qm = m.maglia_q(mu, md, q)
    Q0 = 1.03 * qff
    g = lambda Q, O: -(0.02 + (Q - Q0) ** 2 + 0.1 * np.abs(O)) + 0.2j * O / (1 + np.abs(O))
    ginv = np.array([g(qm, O) for O in m.OMG]).T
    eta = 0.01
    t = s.locale(s.griglia_k(kd), eta * np.ones(WT.size), 0 * WT)
    dnu = s.tab_w(t, s.NUQ)
    s._G.update(qm=qm, ginv=ginv, lx=np.log(np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))))
    print("t4: Sigma_up(kF, iw) con Gamma giocattolo, codice contro forza bruta; W deve essere positiva")
    cod = s._sk((ku, md, t["k"], dnu))
    Qb = np.unique(np.concatenate((np.linspace(1e-3, q[-1], 6000), Q0 + np.geomspace(1e-4, 0.3, 200), Q0 - np.geomspace(1e-4, 0.15, 200))))
    Qb = Qb[Qb > 0]

    def A(nu):
        nt = nu + np.sign(nu) * eta
        z = 1j * nt - (Qb * Qb + ku * ku - md)
        th = np.linspace(0, np.pi, 801)
        return np.trapezoid(1 / (z[None, :] + 2 * Qb[None, :] * ku * np.cos(th)[:, None]), th, axis=0) / np.pi

    def sig(w):
        e = np.geomspace(1e-5, 60.0, 90)
        v = lambda O: np.trapezoid(Qb / (2 * np.pi) * A(O - w) / g(Qb, O), Qb)
        pan = [-e[::-1], w + e]
        if w > 0:
            pan.append(np.linspace(1e-6, w - 1e-6, 40))
        return sum(np.trapezoid(np.array([v(o) for o in ns]), ns) for ns in pan) / (2 * np.pi)

    s0 = sig(0.0)
    print(f"  Sigma(kF,0): codice {cod[0]:.5f} bruta {s0:.5f}")
    for wx in (1e-3, 1e-2, 1e-1, 1.0):
        j = int(np.argmin(np.abs(WT - wx)))
        b = sig(float(WT[j])) - s0
        c = cod[j + 1] - cod[0]
        print(f"  w {WT[j]:.2e}: D codice {c:.6f}  bruta {b:.6f}  rapporto W {c.imag / b.imag:.3f}  segno W {'ok' if b.imag < 0 else 'SBAGLIATO'}", flush=True)


def t5():
    P = 0.2
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    zu, zd = s.locale(s.griglia_k(ku), 0 * WT + 1e-300, 0 * WT), s.locale(s.griglia_k(kd), 0 * WT + 1e-300, 0 * WT)
    ou, od, info = s.passo(zu, zd, P, "qff", senza_k=True)
    g = m.gamma_msct(P)
    v = [f"{WT[j]:.0e}: {-ou['d'][j, NKT].imag / WT[j] ** (2 / 3):.4f}/{-od['d'][j, NKT].imag / WT[j] ** (2 / 3):.4f}" for j in range(WT.size) if 1e-6 < WT[j] < 3e-2][::3]
    print(f"t5 NOMG {m.OMG.size - 1} NU {s.NU} delta {m.DELTA:.0e}: W_up/W_dn / w^(2/3), Eq. 52 = {g:.4f} | " + " | ".join(v), flush=True)
    for j in range(WT.size):
        if 1e-6 < WT[j] < 3e-2:
            x = WT[j] ** (2 / 3)
            ru, wu, rd, wd = ou["d"][j, NKT].real / x, -ou["d"][j, NKT].imag / x, od["d"][j, NKT].real / x, -od["d"][j, NKT].imag / x
            # continuazione di C (-i z)^(2/3): Im Sigma(w>0) = -(sqrt3/2) R - W/2, Im Sigma(w<0) = (sqrt3/2) R - W/2
            print(f"   w {WT[j]:.1e}: up R {ru:+.4f} W {wu:.4f} -> Im reale w>0 {-(3 ** .5 / 2) * ru - wu / 2:+.4f} w<0 {(3 ** .5 / 2) * ru - wu / 2:+.4f} | dn R {rd:+.4f} W {wd:.4f} -> {-(3 ** .5 / 2) * rd - wd / 2:+.4f} {(3 ** .5 / 2) * rd - wd / 2:+.4f}", flush=True)


def t6():
    f, P = sys_argv[2], float(sys_argv[3])
    z = np.load(f)
    print(f"t6: Luttinger su {os.path.basename(f)}: dn = int d2k/(2pi)^2 int dw/2pi (G - G0), G0 con la stessa kF, deve fare 0")
    for nome, kk, dd, mu in (("up", z["ku"], z["du"], 1 + P), ("dn", z["kd"], z["dd"], 1 - P)):
        kf = np.sqrt(mu)
        t = dict(k=kk, d=dd, d0=z["d0u"] if nome == "up" else z["d0d"])
        wn = np.unique(np.concatenate((np.geomspace(1e-10, 1e4, 900), [])))
        dw = s.tab_w(t, wn)
        kg = np.unique(np.concatenate((kf + np.geomspace(1e-7, 3, 1500), kf - np.geomspace(1e-7, kf * 0.999, 1500), [kf])))
        D = s.itp(kk, dw, kg)
        xi = kg * kg - mu
        G = 1 / (1j * wn[:, None] - xi[None, :] - D)
        G0 = 1 / (1j * wn[:, None] - xi[None, :])
        nk = np.trapezoid((G - G0).real, wn, axis=0) / np.pi      # n(k) - theta(-xi)
        dn = np.trapezoid(kg * nk, kg) / (2 * np.pi)
        n0 = kf * kf / (4 * np.pi)
        i = int(np.argmin(np.abs(kg - kf)))
        print(f"  {nome}: n Luttinger {n0:.5f}, dn {dn:+.2e} = {100 * dn / n0:+.3f}% ; salto n(kF-)-n(kF+) stimato {nk[i - 40] - nk[i + 40] + 1:.3f}")


def t6b():
    """Luttinger-Ward: I = int dw/2pi int d2k/(2pi)^2 G(k,iw) dSigma/d(iw) = 0.  A k grande il primo ordine in 1/xi si annulla, quindi le code contano poco."""
    f, P = sys_argv[2], float(sys_argv[3])
    z = np.load(f)
    print(f"t6b: Luttinger-Ward su {os.path.basename(f)}: I deve essere 0, in unita' di n")
    tot = {}
    for nome, kk, dd, d0, mu in (("up", z["ku"], z["du"], z["d0u"], 1 + P), ("dn", z["kd"], z["dd"], z["d0d"], 1 - P)):
        kf = np.sqrt(mu)
        t = dict(k=kk, d=dd, d0=d0)
        lw = np.linspace(np.log(1e-9), np.log(WT[-1] * 1.0001), 1400)
        wn = np.exp(lw)
        dw = s.tab_w(t, wn)
        kg = np.unique(np.concatenate((kf + np.geomspace(1e-7, kk[-1] - kf, 1500), kf - np.geomspace(1e-7, kf - kk[0], 1500), [kf])))
        D = s.itp(kk, dw, kg)
        dD = np.gradient(D, lw, axis=0) / wn[:, None]             # dD/dw
        xi = kg * kg - mu
        G = 1 / (1j * wn[:, None] - xi[None, :] - D)
        integ = (G * (-1j) * dD).real
        perk = np.trapezoid(integ * wn[:, None], lw, axis=0) / np.pi
        I = np.trapezoid(kg * perk, kg) / (2 * np.pi)
        ass = np.trapezoid(np.abs(integ).max(axis=0) * 0 + np.abs(np.trapezoid(integ * wn[:, None], lw, axis=0)) * kg, kg) / (2 * np.pi) / np.pi
        n0 = kf * kf / (4 * np.pi)
        tot[nome] = I
        print(f"  {nome}: n {n0:.5f}  I {I:+.3e} = {100 * I / n0:+.3f}% di n ; somma dei valori assoluti {ass:.3e} = {100 * ass / n0:.2f}% di n")


def t7():
    """D(k, 0) ad alto k contro i tagli in Omega e in Q, dallo stato salvato."""
    f, P = sys_argv[2], float(sys_argv[3])
    z = np.load(f)
    tu, td = dict(k=z["ku"], d=z["du"], d0=z["d0u"]), dict(k=z["kd"], d=z["dd"], d0=z["d0d"])
    ou, od, info = s.passo(tu, td, P, "max", senza_k=True)
    print(f"SIG_EMAX {os.environ.get('SIG_EMAX')} OMG_MAX {os.environ.get('OMG_MAX')} QMAX {os.environ.get('QMAX')}: cupola {info['cupola']:.1f} a {info['xtop']:.4f}")
    for nome, o in (("up", ou), ("dn", od)):
        dk = o["k"] - o["k"][NKT]
        v = [f"{x:+.1f}: {np.interp(x, dk, o['d0'].real):+.3f}" for x in (-0.5, 0.1, 0.5, 1.0, 2.0, 3.0)]
        j = int(np.argmin(np.abs(WT - 1e-2)))
        print(f"  {nome} D(k,0) a k-kF = " + "  ".join(v) + f" | W(kF, 1e-2) {-o['d'][j, NKT].imag:.4e}", flush=True)


def t8():
    """Un passo dallo stato salvato: cupola, massimo e W in uscita contro le righe in Q attorno al massimo."""
    f, P = sys_argv[2], float(sys_argv[3])
    z = np.load(f)
    tu, td = dict(k=z["ku"], d=z["du"], d0=z["d0u"]), dict(k=z["kd"], d=z["dd"], d0=z["d0d"])
    q = m.righe_q(1 + P, 1 - P)
    ou, od, info = s.passo(tu, td, P, "max", senza_k=True)
    sel = [int(np.argmin(np.abs(WT - x))) for x in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)]
    print(f"QPIN {os.environ.get('QPIN')} delta {m.DELTA:.0e} righe {q.size}: cupola {info['cupola']:.2f} a {info['xtop']:.5f}; W_up uscita " + " ".join(f"{WT[j]:.0e}:{-ou['d'][j, NKT].imag:.3e}" for j in sel) + f" | taglio {ou['taglio']:.3f}", flush=True)


def t9():
    """Scomposizione: Pi(Q, 0) sullo stato salvato, spegnendo un ingrediente alla volta.  Massimo e cupola per ciascuna variante."""
    f, P = sys_argv[2], float(sys_argv[3])
    z = np.load(f)
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    base = {"up": dict(k=z["ku"], d=z["du"], d0=z["d0u"]), "dn": dict(k=z["kd"], d=z["dd"], d0=z["d0d"])}
    xs = np.array([0.98, 0.99, 0.995, 0.998, 1.0, 1.0002, 1.0005, 1.001, 1.002, 1.003, 1.005, 1.0075, 1.01, 1.015, 1.02, 1.025, 1.03, 1.035, 1.04, 1.045, 1.05, 1.055, 1.06, 1.07, 1.08, 1.10])
    netta = 0.01 * WT            # linee nette: alfa = 1, peso piccolo

    def var(t, nome):
        d, d0, Nk = t["d"], t["d0"].real, t["k"].size
        kf = d[:, NKT]
        Wf, Rf = -kf.imag, kf.real
        piatto = lambda x: np.repeat(x[:, None], Nk, axis=1)
        if nome == "tutto": return d
        if nome == "W a kF, senza R, senza k": return piatto(-1j * Wf)
        if nome == "W + R a kF, senza k": return piatto(Rf - 1j * Wf)
        if nome == "solo R a kF, linee nette": return piatto(Rf - 1j * netta)
        if nome == "solo Sigma(k,0), linee nette": return d0[None, :] - 1j * netta[:, None]
        if nome == "W(k,w), senza parte reale": return 1j * d.imag
        if nome == "tutto senza R(w)": return d - Rf[:, None]
        if nome == "tutto senza Sigma(k,0)": return d - d0[None, :]
        if nome == "tutto, W lineare sotto w=1e-3":
            j = int(np.argmin(np.abs(WT - 1e-3)))
            out = d.copy()
            for i in range(WT.size):
                if WT[i] < WT[j]:
                    out[i] = d[i].real + 1j * d[j].imag * WT[i] / WT[j]
            return out
        if nome == "tutto, W lineare sotto w=1e-2":
            j = int(np.argmin(np.abs(WT - 1e-2)))
            out = d.copy()
            for i in range(WT.size):
                if WT[i] < WT[j]:
                    out[i] = d[i].real + 1j * d[j].imag * WT[i] / WT[j]
            return out
        raise ValueError(nome)

    print(f"t9: {os.path.basename(f)}, P {P}; griglie NW {m.NW} NTH {m.NTH} NWD {s.NWD} NTHK {s.NTHK}")
    print(f"  {'variante':32s} cupola(1e-5) Q*/Q_FF   Pi(1.03)-Pi(1)  Pi(1.0005)-Pi(1)  Pi(0.995)-Pi(1)")
    for nome in ("tutto", "W + R a kF, senza k", "W a kF, senza R, senza k", "W(k,w), senza parte reale", "tutto senza R(w)", "tutto senza Sigma(k,0)",
                 "solo R a kF, linee nette", "solo Sigma(k,0), linee nette", "tutto, W lineare sotto w=1e-3", "tutto, W lineare sotto w=1e-2"):
        tu, td = dict(k=base["up"]["k"], d0=base["up"]["d0"], d=var(base["up"], nome)), dict(k=base["dn"]["k"], d0=base["dn"]["d0"], d=var(base["dn"], nome))
        s._G.update(mu=mu, md=md, tu=tu, td=td)
        lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
        ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
        Q = xs * qff
        with s.pool() as ex:
            loc = np.array(list(ex.map(s._pi, [(q, 0.0, lu, ld, mu, md) for q in Q], chunksize=1)), dtype=complex).real
            dp = np.array(list(ex.map(s._dpi, [(float(q), 0.0) for q in Q], chunksize=1)), dtype=complex).real
        y = 1e5 * (loc + dp)
        y0 = y[list(xs).index(1.0)]
        i = int(np.argmax(y))
        g = lambda x: y[list(xs).index(x)] - y0
        print(f"  {nome:32s} {y[i] - y0:10.1f}  {xs[i]:8.4f} {g(1.03):13.1f} {g(1.0005):14.1f} {g(0.995):16.1f}", flush=True)


def t10():
    """Sensibilita' al prefattore: W -> f W ovunque nella bolla, sullo stato salvato."""
    f, P = sys_argv[2], float(sys_argv[3])
    z = np.load(f)
    mu, md = 1 + P, 1 - P
    qff = np.sqrt(mu) - np.sqrt(md)
    xs = np.array([0.99, 0.995, 1.0, 1.0002, 1.0005, 1.001, 1.002, 1.003, 1.005, 1.0075, 1.01, 1.015, 1.02, 1.025, 1.03, 1.035, 1.04, 1.045, 1.05, 1.055, 1.06, 1.07, 1.08, 1.10, 1.13, 1.16])
    print(f"t10: {os.path.basename(f)}, P {P}: W -> f W nella bolla (stato fisso)")
    for fa in (0.01, 0.1, 0.5, 0.85, 1.0, 1.15, 2.0, 5.0, 20.0, 100.0):
        tu = dict(k=z["ku"], d0=z["d0u"], d=z["du"].real + 1j * fa * z["du"].imag)
        td = dict(k=z["kd"], d0=z["d0d"], d=z["dd"].real + 1j * fa * z["dd"].imag)
        s._G.update(mu=mu, md=md, tu=tu, td=td)
        lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
        ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
        Q = xs * qff
        with s.pool() as ex:
            loc = np.array(list(ex.map(s._pi, [(q, 0.0, lu, ld, mu, md) for q in Q], chunksize=1)), dtype=complex).real
            dp = np.array(list(ex.map(s._dpi, [(float(q), 0.0) for q in Q], chunksize=1)), dtype=complex).real
        y = 1e5 * (loc + dp)
        y = y - y[list(xs).index(1.0)]
        i = int(np.argmax(y))
        print(f"  f = {fa:7.2f}: cupola {y[i]:8.1f} a {xs[i]:.4f}", flush=True)


def t11():
    """Sigma(kF, iw) con partner libero e Gamma del vuoto a coda logaritmica: esiste la forma esatta.  Chiudendo il contorno in Omega,
    dove Gamma e' analitica, Sigma(k, iw) = int_(|p| < kF_p) d2p/(2 pi)^2 Gamma(|k + p|, E = iw + xi_p).  Controlla la coda in w di _sk."""
    P, A = float(sys_argv[2]), float(sys_argv[3])
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    q = m.righe_q(mu, md)
    qm = m.maglia_q(mu, md, q)
    ginv_f = lambda Q, E: np.log(A / (Q * Q / 2 + A - E)) / (8 * np.pi) - m.DELTA
    ginv = np.array([ginv_f(qm, 1j * O) for O in m.OMG]).T
    t = s.locale(s.griglia_k(kd), 1e-7 * np.ones(WT.size), 0 * WT)
    dnu = s.tab_w(t, s.NUQ)
    s._G.update(mu=mu, md=md, qm=qm, ginv=ginv, lx=np.log(np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))))
    cod = s._sk((ku, md, t["k"], dnu))
    xg, wg = np.polynomial.legendre.leggauss(300)
    p = 0.5 * kd * (xg + 1)
    wp = 0.5 * kd * wg
    tg, wt = np.polynomial.legendre.leggauss(300)
    th = 0.5 * np.pi * (tg + 1)
    wth = 0.5 * np.pi * wt
    pp, tt = np.meshgrid(p, th, indexing="ij")
    Q = np.sqrt(ku * ku + pp * pp + 2 * ku * pp * np.cos(tt))
    peso = 2 * wp[:, None] * wth[None, :] * pp / (2 * np.pi) ** 2   # 2 = theta in (0, pi) contato due volte
    es = lambda w: np.sum(peso / ginv_f(Q, 1j * w + pp * pp - md))
    e0 = es(0.0)
    print(f"t11: P {P}, A {A}, QMAX {q[-1]:.1f}, SIG_EMAX {os.environ.get('SIG_EMAX')}, NUQMAX {os.environ.get('NUQMAX')}, n partner*16 = {md / (4 * np.pi) * 16:.3f}")
    print(f"     Sigma(kF, 0): codice {cod[0].real:+.4f}{cod[0].imag:+.2e}j  esatta {e0.real:+.4f}{e0.imag:+.2e}j")
    print("        w |   W codice   W esatta   rapporto |   R codice   R esatta")
    for j, w in enumerate(WT):
        if w > 1e-3:
            d = cod[j + 1] - cod[0]
            x = es(float(w)) - e0
            print(f"  {w:8.3g} | {-d.imag:10.4f} {-x.imag:10.4f} {d.imag / x.imag:9.3f} | {d.real:10.4f} {x.real:10.4f}", flush=True)


{"t11": t11, "t1": t1, "t3": t3, "t3b": t3b, "t4": t4, "t6b": t6b, "t7": t7, "t8": t8, "t9": t9, "t10": t10, "t5": t5, "t6": t6}[cmd]()
