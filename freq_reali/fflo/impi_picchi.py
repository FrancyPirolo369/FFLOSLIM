"""ImPi(Q, Omega) a T = 0 con quadrature che SEGUONO i picchi di quasiparticella (23 nov 2026, freq_reali).

Perche': la bolla di produzione integra A_up A_dn su nodi FISSI in (p, angolo, eps).  A |Omega| piccole contano solo gli stati
entro Omega dalle due superfici di Fermi, dove a ogni eps il picco di A sta a k*(eps) != kF con larghezza Z |ImSigma(eps)|.
Vicino alla criticita' lo smorzamento critico allarga i picchi e la griglia va bene (0.50 dfixg, d 1e-4: tabella/esatta 1.01 a
|Omega| 1e-2); lontano dalla criticita' lo stato e' un liquido di Fermi a bassa energia, i picchi sono 6x piu' stretti e la
griglia sovrastima ImPi (0.70 dfixg, d 2e-3: ~2x a 1e-3, 1.1-1.2 a 1e-2, 1.04 a 0.1, entro 1-2% a 0.3, entro 0.3% da 1).
La KK di quell'eccesso e' la gobba di +0.8e-3 di ReGamma^-1(Q_FF, 0) contro l'esatto statico (test/static_gamma.py) e sposta
g di -0.013 a un passo; nel ciclo fa scivolare lo stato verso g piu' basso (diagnosi 20-23 nov, nota di memoria
project_mappe_diverse_20261120).

Metodo (nessuna sottrazione, si integra il prodotto completo A_up A_dn, stessa normalizzazione di fflo/impi_table):
    ImPi = (1/4pi) int deps K(eps) int_0^{Lambda^2} dx A_up(x, eps) int_0^pi dtheta A_dn(u(theta), Omega - eps),
    u(theta) = x + Q^2 - 2 sqrt(x) Q cos(theta),  K = -1 su (0, Omega), +1 su (Omega, 0).
  - A(x, w) = (1/pi) g / ((w - xi - (ReSigma - sigma0))^2 + g^2), g = |ImSigma| + eta, Sigma bilineare dalla cuba (righe k per
    w_base), come la ricostruzione interna di impi_table;
  - eps: pannelli di Gauss-Legendre graduati verso 0, Omega e i punti dove cambia la geometria (un picco del partner entra o
    esce dal cerchio: singolarita' 1/sqrt);
  - x: a ogni eps, mappa x = c + gamma tan(s) attorno a ogni picco di A_up (centro e larghezza dalle radici di
    w - xi - ReSigma + sigma0) e attorno ai punti dove il bordo del cerchio incontra un picco del partner, GL altrove;
  - angolo: una griglia in u per eps (tan attorno a ogni picco del partner, poi graduazione geometrica 1.06), A_dn lineare a
    tratti in u e il peso 1/sqrt((u - lo)(hi - u)) integrato ESATTAMENTE su ogni cella (d theta, d sin theta): la tangenza a
    Q_FF e' esatta.  Per ogni x solo le celle in [(k - Q)^2, (k + Q)^2].
Validazione: fermioni liberi contro la formula all'arcoseno entro 0.1%; 0.70 dfixg cuba 17 contro il prototipo adattivo fine
(test/energy_bubble/eb_proto.py, convergente entro 0.5%) entro 0.23% su 12 punti; ~1 s per punto su un core.
Prototipi: test/energy_bubble/eb_proto.py (lento), test/energy_bubble/eb_vett.py (questo, versione di test)."""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

OM_ZERO = 1e-12          # |Omega| sotto cui ImPi = 0 (dispari in Omega): niente quadratura su pannelli piu' corti del filtro 1e-14

_GL: dict = {}


def gl(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


class Campo:
    """Sigma di una cuba e funzione spettrale (come eb_proto.Field)."""

    def __init__(self, mu, eta, k=None, wb=None, re=None, im=None, sigma0=0.0, mass=1.0):
        self.mu, self.eta, self.mass, self.sigma0 = float(mu), float(eta), float(mass), float(sigma0)
        self.k, self.wb, self.re, self.im = k, wb, re, im

    @classmethod
    def da_cuba(cls, path, spin):
        z = np.load(path, allow_pickle=True)
        k = np.asarray(z["k"], float)
        w = np.asarray(z["w"], float)
        wb = np.asarray(z["w_base"], float)
        re_rows, im_rows = np.asarray(z["ReS"], float), np.asarray(z["ImS"], float)
        re = np.empty((k.size, wb.size))
        im = np.empty_like(re)
        for i in range(k.size):
            wi = w[i] if w.ndim == 2 else w
            re[i] = np.interp(wb, wi, re_rows[i])
            im[i] = np.interp(wb, wi, im_rows[i])
        mu = float(z["mu_up"]) if spin == "up" else float(z["mu_dn"] if "mu_dn" in z.files else z["mu_down"])
        mass = float(z["mass"]) if "mass" in z.files else 1.0
        return cls(mu, float(z["eta"]), k, wb, re, im, float(z["sigma0"]), mass)

    def sigma(self, kq, wq):
        kq, wq = np.broadcast_arrays(np.asarray(kq, float), np.asarray(wq, float))
        if self.k is None:
            return np.zeros(kq.shape), np.zeros(kq.shape)
        k, wb = self.k, self.wb
        ik = np.clip(np.searchsorted(k, kq) - 1, 0, k.size - 2)
        tk = np.clip((kq - k[ik]) / (k[ik + 1] - k[ik]), 0.0, 1.0)
        iw = np.clip(np.searchsorted(wb, wq) - 1, 0, wb.size - 2)
        tw = np.clip((wq - wb[iw]) / (wb[iw + 1] - wb[iw]), 0.0, 1.0)
        out = []
        for f in (self.re, self.im):
            out.append((1 - tk) * (1 - tw) * f[ik, iw] + tk * (1 - tw) * f[ik + 1, iw]
                       + (1 - tk) * tw * f[ik, iw + 1] + tk * tw * f[ik + 1, iw + 1])
        return out[0], out[1]

    def denom(self, x, w):
        k = np.sqrt(np.maximum(x, 0.0))
        re, im = self.sigma(k, w)
        return w - (x / self.mass - self.mu) - (re - self.sigma0), np.abs(np.minimum(im, 0.0)) + self.eta

    def A(self, x, w):
        d, g = self.denom(x, w)
        return g / np.pi / (d * d + g * g)


# ---------------------------------------------------------------------------- regole 1D (da eb_proto)
def adapt_rule(L, R, peaks, breaks=(), n_pk=16, n_reg=6, h_max=0.5, span=40.0):
    """Nodi e pesi su [L, R]: mappa x = c + gamma tan(s) attorno a ogni picco (c, gamma), GL altrove."""
    if R <= L:
        return np.zeros(0), np.zeros(0)
    iv = []
    for c, g in sorted(peaks):
        if g <= 0 or not (L - span * g < c < R + span * g):
            continue
        lo, hi = max(L, c - span * g), min(R, c + span * g)
        if hi > lo:
            iv.append([lo, hi, c, g])
    for i in range(len(iv) - 1):
        if iv[i][1] > iv[i + 1][0]:
            m = 0.5 * (iv[i][2] + iv[i + 1][2])
            iv[i][1] = max(iv[i][0], min(iv[i][1], m))
            iv[i + 1][0] = min(iv[i + 1][1], max(iv[i + 1][0], m))
    nodes, weights = [], []
    xg, wg = gl(n_pk)
    for lo, hi, c, g in iv:
        for a, b in ((lo, min(c, hi)), (max(c, lo), hi)):
            if b - a <= 0:
                continue
            sa, sb = math.atan((a - c) / g), math.atan((b - c) / g)
            s = 0.5 * (sb - sa) * xg + 0.5 * (sb + sa)
            nodes.append(c + g * np.tan(s))
            weights.append(0.5 * (sb - sa) * wg * g / np.cos(s) ** 2)
    free, cur, h_cur = [], L, None
    for lo, hi, _, g in sorted(iv):
        if hi <= lo:
            continue
        if lo > cur:
            free.append((cur, lo, h_cur, span * g))
        cur, h_cur = max(cur, hi), span * g
    if cur < R:
        free.append((cur, R, h_cur, None))
    xr, wr = gl(n_reg)
    for a, b, ha, hb in free:
        pts = {a, b} | {x for x in breaks if a < x < b}
        for start, h0, sgn in ((a, ha, +1), (b, hb, -1)):
            if h0 is None:
                continue
            d = h0
            while d < (b - a):
                pts.add(start + sgn * d)
                d *= 2.5
        pts = sorted(pts)
        for u, v in zip(pts[:-1], pts[1:]):
            n = max(1, int(math.ceil((v - u) / h_max)))
            e = np.linspace(u, v, n + 1)
            for uu, vv in zip(e[:-1], e[1:]):
                nodes.append(0.5 * (vv - uu) * xr + 0.5 * (vv + uu))
                weights.append(0.5 * (vv - uu) * wr)
    return np.concatenate(nodes), np.concatenate(weights)


def graded_panels(a, b, brk, h0=1e-5, ratio=2.5):
    pts = {a, b}
    for c in list(brk) + [a, b]:
        if not (a <= c <= b):
            continue
        pts.add(c)
        d = h0
        while d < (b - a):
            for x in (c - d, c + d):
                if a < x < b:
                    pts.add(x)
            d *= ratio
    pts = np.array(sorted(pts))
    return pts[np.concatenate(([True], np.diff(pts) > 1e-14))]


def eps_rule(om, n=4, brk=()):
    a, b = sorted((0.0, om))
    pts = graded_panels(a, b, brk)
    xg, wg = gl(n)
    nodes = np.concatenate([0.5 * (v - u) * xg + 0.5 * (v + u) for u, v in zip(pts[:-1], pts[1:])])
    weights = np.concatenate([0.5 * (v - u) * wg for u, v in zip(pts[:-1], pts[1:])])
    return nodes, weights


# ---------------------------------------------------------------------------- picchi, vettorizzati su molte frequenze
def picchi_molti(f, ws, x_lo, x_hi, n_scan=2400, n_sec=3):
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
    for _ in range(n_sec):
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


# ---------------------------------------------------------------------------- angolo
def vertici_u(picchi, umax, dk_base=0.02, n_pk=41, t_in=2.0, ratio=1.06):
    kb = np.arange(0.0, math.sqrt(umax) + dk_base, dk_base)
    v = [np.minimum(kb * kb, umax), [0.0, umax]]
    for c, g in picchi:
        if g <= 0 or not (-t_in * g < c < umax + t_in * g):
            continue
        s1 = math.atan(t_in)
        v.append(c + g * np.tan(np.linspace(-s1, s1, n_pk)))
        base = 2.0 * math.sqrt(max(c, dk_base)) * dk_base
        nst = max(1, int(math.ceil(math.log(max(3 * base / (t_in * g), 1.0 + 1e-12)) / math.log(ratio))) + 1)
        d = t_in * g * ratio ** np.arange(0, nst)
        v.append(c - d)
        v.append(c + d)
    u = np.unique(np.clip(np.concatenate(v), 0.0, umax))
    return u[np.concatenate(([True], np.diff(u) > 1e-15))]


def media_angolare(xu, ku, Q, ub, ab):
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


def impi(Q, om, up, dn, lam=13.0, n_eps=3, n_pk=16, n_reg=6, n_pk_u=41, dk_base=0.02, bordi=True, h_max=4.0,
         soglia_x=1e-10):
    """ImPi(Q, Omega) nella normalizzazione di impi_table (vuoto -1/8)."""
    if abs(om) < OM_ZERO:                  # 26 nov: zeri "sporchi" della griglia (4.4e-16 nella 0.50) davano un pannello vuoto in eps
        return 0.0
    Q = max(float(Q), 1e-6)
    K = -1.0 if om > 0 else +1.0
    xmax = lam * lam
    umax = (math.sqrt(xmax) + Q) ** 2
    brk = eps_rotture(Q, om, up, dn, xmax)
    ens, ews = eps_rule(om, n_eps, brk)
    pk_up = picchi_molti(up, ens, 0.0, xmax)
    pk_dn = picchi_molti(dn, om - ens, 0.0, umax)
    total = 0.0
    for e, we, pu, pd in zip(ens, ews, pk_up, pk_dn):
        nu = om - e
        extra = []
        if bordi:
            for c, g in pd:
                for kk in (math.sqrt(max(c, 0.0)) + Q, math.sqrt(max(c, 0.0)) - Q):
                    if kk > 0:
                        extra.append((kk * kk, max(g, 1e-12)))
        xu, wu = adapt_rule(0.0, xmax, list(pu) + extra, breaks=(up.mu,), n_pk=n_pk, n_reg=n_reg, h_max=h_max)
        a_up = up.A(xu, e)
        keep = a_up * wu > soglia_x * max(1e-300, float(np.max(np.abs(a_up * wu))))
        xu, wu, a_up = xu[keep], wu[keep], a_up[keep]
        ku = np.sqrt(np.maximum(xu, 0.0))
        ub = vertici_u(pd, umax, dk_base=dk_base, n_pk=n_pk_u)
        ab = dn.A(ub, nu)
        total += we * K * float(np.sum(wu * a_up * media_angolare(xu, ku, Q, ub, ab)))
    return total / (4.0 * np.pi)


# ---------------------------------------------------------------------------- correzione della tabella
_C: dict = {}


def _init(up_path, dn_path, lam):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    _C["up"], _C["dn"], _C["lam"] = Campo.da_cuba(str(up_path), "up"), Campo.da_cuba(str(dn_path), "down"), float(lam)


def _blocco(task):
    i, qv, oms = task
    return i, np.array([impi(qv, float(w), _C["up"], _C["dn"], lam=_C["lam"]) for w in oms])


def nodi_scelti(omega, cols, n_segno):
    """Sottoinsieme dei nodi cols (indici in omega): per ogni segno ~n_segno nodi geometrici in |Omega| (piu' gli estremi).
    n_segno <= 0: tutti."""
    if n_segno <= 0:
        return cols
    scelti = []
    for sgn in (+1, -1):
        c = cols[np.sign(omega[cols]) == sgn]
        if c.size == 0:
            continue
        a = np.abs(omega[c])
        o = np.argsort(a)
        c, a = c[o], a[o]
        if c.size <= n_segno + 2:
            scelti.append(c)
            continue
        tgt = np.log(np.geomspace(a[0], a[-1], n_segno))
        la = np.log(a)
        scelti.append(c[np.unique(np.concatenate(([0, c.size - 1], np.searchsorted(la, tgt).clip(0, c.size - 1))))])
    return np.unique(np.concatenate(scelti))


def corregge_tabella(result, up_path, dn_path, lam, omega_max, workers, q_min=None, q_max=None, chunk=24, log=print,
                     n_segno=None):
    """Sostituisce result["ImPi"] (e ImPiFull, ImPiGridResidual se ci sono) con impi() sulle righe q_min <= Q <= q_max a
    0 < |Omega| <= omega_max.  Default: q_min = 0.8 Q_FF, q_max = kF_up + kF_dn + 0.3 (fuori ImPi a Omega piccole e' ~0).
    n_segno (env IMPI_PICCHI_NODI, default 100): impi() solo su ~n_segno nodi geometrici in |Omega| per segno e per riga,
    gli altri nodi dalla PCHIP in ln|Omega| (23 nov, sulla 0.70 cuba 17: 80-120 nodi su ~322 per segno cambiano
    ReGamma^-1(Q, 0) di <= 0.2e-6; 0 = tutti i nodi).
    Salva l'originale in ImPiGridOrig e la maschera in ImPiPicchiMask."""
    from scipy.interpolate import PchipInterpolator
    if n_segno is None:
        n_segno = int(os.environ.get("IMPI_PICCHI_NODI", "100"))
    q = np.asarray(result["q"], float)
    omega = np.asarray(result["omega"], float)
    up0, dn0 = Campo.da_cuba(str(up_path), "up"), Campo.da_cuba(str(dn_path), "down")
    ku, kd = math.sqrt(up0.mu * up0.mass), math.sqrt(dn0.mu * dn0.mass)
    q_min = 0.8 * (ku - kd) if q_min is None else float(q_min)
    q_max = ku + kd + 0.3 if q_max is None else float(q_max)
    righe = np.flatnonzero((q >= q_min) & (q <= q_max))
    cols = np.flatnonzero((np.abs(omega) <= omega_max) & (np.abs(omega) >= OM_ZERO))   # i nodi a |Omega| < OM_ZERO restano della griglia
    calc = nodi_scelti(omega, cols, n_segno)
    tasks = []
    for i in righe:
        for a in range(0, calc.size, chunk):
            tasks.append((int(i), float(q[i]), omega[calc[a:a + chunk]]))
    t0 = time.time()
    nuovo = np.asarray(result["ImPi"], float).copy()
    log(f"[impi-picchi] {righe.size} righe Q in [{q_min:.4f}, {q_max:.4f}] x {calc.size} Omega calcolate (di {cols.size} in "
        f"|Omega| <= {omega_max:g}, le altre interpolate) = {righe.size * calc.size} punti, {workers} worker")
    pos = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(up_path), str(dn_path), lam)) as pool:
        for (i, vals), (_, _, oms) in zip(pool.map(_blocco, tasks, chunksize=1), tasks):
            a = pos.get(i, 0)
            nuovo[i, calc[a:a + oms.size]] = vals
            pos[i] = a + oms.size
    if calc.size < cols.size:                                    # PCHIP in ln|Omega|, segno per segno
        for i in righe:
            for sgn in (+1, -1):
                cs = calc[np.sign(omega[calc]) == sgn]
                ct = cols[np.sign(omega[cols]) == sgn]
                if cs.size < 2 or ct.size == 0:
                    continue
                o = np.argsort(np.abs(omega[cs]))
                cs = cs[o]
                f = PchipInterpolator(np.log(np.abs(omega[cs])), nuovo[i, cs], extrapolate=True)
                altri = np.setdiff1d(ct, cs)
                nuovo[i, altri] = f(np.log(np.abs(omega[altri])))
    vecchio = np.asarray(result["ImPi"], float)
    mask = np.zeros(vecchio.shape, bool)
    mask[np.ix_(righe, cols)] = True
    sel = mask & (np.abs(nuovo) > 1e-6)
    rap = vecchio[sel] / nuovo[sel] if np.any(sel) else np.array([1.0])
    log(f"[impi-picchi] fatto in {time.time() - t0:.0f} s; griglia/nuova dove |ImPi| > 1e-6: mediana {np.median(rap):.4f}, "
        f"5-95% {np.percentile(rap, 5):.4f}..{np.percentile(rap, 95):.4f}")
    result["ImPiGridOrig"] = vecchio
    result["ImPiPicchiMask"] = mask
    result["ImPi"] = nuovo
    if "ImPiFull" in result:
        result["ImPiFull"] = nuovo
    if "ImPiGridResidual" in result:
        gr = np.asarray(result["ImPiGridResidual"], float).copy()
        gr[mask] = nuovo[mask] - np.asarray(result.get("ImPiQPQP", np.zeros_like(nuovo)), float)[mask]
        result["ImPiGridResidual"] = gr
    result["impi_picchi_omega_max"] = np.array(float(omega_max))
    return result
