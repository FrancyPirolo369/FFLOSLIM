"""Riga statica della coppia resa liscia attorno al suo massimo (16 nov 2026, copia di lavoro freq_reali).

Il ciclo fissa la criticita' sul massimo di ReGamma^-1(Q, 0) sulle righe Q della tabella, a distanza delta = 1e-6.  Ma la
riga statica esce dalla KK di ImPi(Q, Omega) calcolata riga per riga, e fra righe vicine ha un rumore di 1e-5 .. 6e-5:
  - a P bassa gradini di ~2e-5 (dente di sega dell'integrale angolare della bolla, vedi adn_phi.IMPI_PHI_PK_GL);
  - ad alta P le righe a Q -> 0 stanno 1e-5 .. 6e-5 sopra l'altopiano e l'altopiano stesso balla di 3e-6 .. 2e-5.
Il pin cade sulla riga piu' alta, cioe' su un errore numerico, e tutto il resto dell'anello (o dell'altopiano) resta a
distanza ~1e-5 dalla criticita' invece di delta: il ciclo lavora a un delta efficace 10-50 volte piu' grande.

Qui: nella finestra attorno al massimo la riga statica e' sostituita da una curva liscia (minimi quadrati pesati col passo
in Q, robusti ai punti fuori), e ogni riga della finestra e' spostata di una COSTANTE in Omega pari a (curva - valore).
L'errore della riga statica viene da Omega lontane (0.01-0.1 a P bassa, 0.3-30 e la coda UV ad alta P): vicino a Omega = 0
e' una costante.  Il pin si mette sul massimo continuo della curva.  Fuori dalla finestra la tabella non cambia; ai bordi
lo spostamento sfuma a zero.  Tutto in frequenze reali, nessun dato esterno.

Due forme, scelte da dove sta il massimo grezzo:
  anello    (Q > soglia qff): parabola (cubica se ci sono abbastanza righe) sulle righe entro `prof` dal massimo;
  altopiano (Q <= soglia qff): a + b Q^2, pari in Q, sulle righe q_min <= Q <= q_alto; le
            righe sotto q_min = 0.01 qff (e Q = 0) non entrano nel fit e prendono il valore della curva: li' l'arco angolare
            2Q e' piu' stretto delle righe sottili del partner e la bolla sbaglia di 1e-5 in su o in giu'.
            q_alto = min(soglia qff, kF_dn / 2), accorciato a dove la riga statica scende di piu' di 1.5e-5 dal suo livello:
            oltre non e' piu' una parabola in Q.
Se le righe attorno al massimo sono troppo poche (< 8 nell'anello, < 4 nell'altopiano) o la curva esce dai dati, la
tabella NON viene toccata e il pin resta quello grezzo (modo "grezzo", stampato nel log).
"""
from __future__ import annotations

import numpy as np


def _pesi_q(q):
    w = np.empty_like(q)
    w[1:-1] = 0.5 * (q[2:] - q[:-2])
    w[0], w[-1] = q[1] - q[0], q[-1] - q[-2]
    return w


def _fit_robusto(x, y, w, grado, giri=8):
    """minimi quadrati pesati con pesi di Tukey sugli scarti (scala = MAD pesata): gradini e righe fuori pesano poco"""
    ww = w.copy()
    c = np.polyfit(x, y, grado, w=np.sqrt(ww))
    for _ in range(giri):
        r = y - np.polyval(c, x)
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-300
        u = np.clip(r / (4.685 * s), -1, 1)
        nuovo = w * (1 - u * u) ** 2
        if np.count_nonzero(nuovo > 0) <= grado + 2:
            break
        ww = nuovo
        c = np.polyfit(x, y, grado, w=np.sqrt(ww))
    return c


def _sfuma(t, bordo):
    r = np.clip((1 - t) / bordo, 0, 1)
    return r * r * (3 - 2 * r)


def _una_finestra(q, r0, qff, kf_dn, cerca, *, prof, soglia, q_min, bordo, min_righe=8, prof_alt=1.5e-5):
    """Una finestra attorno al massimo grezzo di r0 sulle righe `cerca`.  Se le righe sono troppo poche per una curva
    affidabile, o la curva esce dai dati, NON tocca niente: corr = 0 e pin grezzo (modo "grezzo")."""
    jg = int(np.flatnonzero(cerca)[np.argmax(r0[cerca])])
    corr = np.zeros_like(q)
    pesi = _pesi_q(q)
    grezzo = dict(corr=corr, q_star=float(q[jg]), r_star=float(r0[jg]), modo="grezzo", rms=0.0, riga_grezza=jg,
                  finestra=(float(q[jg]), float(q[jg])))
    if q[jg] > soglia * qff:
        modo = "anello"
        qc, top = float(q[jg]), float(r0[jg])
        for _ in range(4):                                   # finestra = righe contigue entro prof dal massimo (grezzo, poi liscio)
            j = int(np.argmin(np.abs(q - qc)))
            a = b = j
            while a > 1 and r0[a - 1] >= top - prof:
                a -= 1
            while b < q.size - 1 and r0[b + 1] >= top - prof:
                b += 1
            if b - a + 1 < min_righe:
                return grezzo
            m = np.zeros(q.size, bool)
            m[a:b + 1] = True
            q0, h = float(q[j]), float(max(q[b] - q[j], q[j] - q[a], 1e-12))
            x = (q[m] - q0) / h
            c = _fit_robusto(x, r0[m], pesi[m], 3 if m.sum() >= 14 else 2)
            xs = np.linspace(x[0], x[-1], 40001)
            ys = np.polyval(c, xs)
            i = int(np.argmax(ys))
            qc_n, top_n = q0 + h * xs[i], float(ys[i])
            fermo = abs(qc_n - qc) < 1e-7 and abs(top_n - top) < 1e-10
            qc, top = float(qc_n), top_n
            if fermo:
                break
        fit = np.polyval(c, x)
        rms = float(np.sqrt(np.mean((fit - r0[m]) ** 2)))
        # la curva deve avere il massimo DENTRO la finestra e non piu' alto dei dati di piu' di 3 rms
        if i in (0, xs.size - 1) or top > float(np.max(r0[m])) + 3.0 * rms + 1e-12:
            return grezzo
        q_star, r_star = qc, top
        t = np.clip((r_star - fit) / prof, 0, 1)
        corr[m] = (fit - r0[m]) * _sfuma(t, bordo)
    else:
        modo = "altopiano"
        hi = min(soglia * qff, 0.5 * kf_dn) if kf_dn > 0 else soglia * qff
        base = (q >= q_min * qff) & (q <= hi)
        if base.sum() < 4:
            return grezzo
        # finestra del fit: dalle righe q_min in su finche' la riga statica resta entro prof_alt dal suo livello alto
        # (mediana delle 3 righe piu' alte): oltre non e' piu' a + b Q^2 (es. 0.98: -25e-6 gia' a 0.05 qff)
        alto = float(np.median(np.sort(r0[base])[-3:]))
        ib = np.flatnonzero(base)
        n_ok = 0
        for jj in ib:
            if r0[jj] < alto - prof_alt:
                break
            n_ok += 1
        if n_ok < 4:
            return grezzo
        mf = np.zeros(q.size, bool)
        mf[ib[:n_ok]] = True
        hi = float(q[ib[n_ok - 1]])
        x2 = (q[mf] / hi) ** 2
        c = _fit_robusto(x2, r0[mf], pesi[mf], 1)            # a + b Q^2
        if c[0] > 0:                                         # sale con Q: niente parabola col massimo a 0, livello = valore a meta'
            c = np.array([0.0, float(np.polyval(c, 0.5))])
        m = q <= hi
        xx = (q[m] / hi) ** 2
        fit = np.polyval(c, xx)
        rms = float(np.sqrt(np.mean((np.polyval(c, x2) - r0[mf]) ** 2)))
        q_star, r_star = 0.0, float(c[-1])
        if r_star > float(np.max(r0[mf])) + 3.0 * rms + 1e-12:
            return grezzo
        corr[m] = (fit - r0[m]) * _sfuma(np.sqrt(xx), bordo)
    return dict(corr=corr, q_star=float(q_star), r_star=float(r_star), modo=modo, rms=rms, riga_grezza=jg,
                finestra=(float(q[corr != 0][0]), float(q[corr != 0][-1])) if np.any(corr != 0) else (float(q[jg]), float(q[jg])))


def liscia(q, r0, qff, *, q_max_cerca, kf_dn=0.0, prof=6.0e-5, soglia=0.25, q_min=0.01, bordo=0.3, max_finestre=3):
    """q: righe; r0: ReGamma^-1(Q, 0) sulle righe.  Massimo cercato in 0 < Q <= q_max_cerca.  Ritorna dict:
       corr (spostamento costante per riga), q_star e r_star (massimo continuo della riga liscia), finestre (lista di dict).
    Se dopo la prima finestra una riga FUORI supera ancora il livello del pin (altro canale in gara, o riga rotta), si
    liscia anche attorno a quella; il pin va sul piu' alto dei massimi lisci."""
    q = np.asarray(q, float)
    r = np.array(r0, float)
    cerca = (q > 1e-9) & (q <= q_max_cerca)
    corr = np.zeros_like(q)
    fin = []
    for _ in range(max_finestre):
        o = _una_finestra(q, r, qff, kf_dn, cerca, prof=prof, soglia=soglia, q_min=q_min, bordo=bordo)
        corr += o["corr"]
        r = r + o["corr"]
        fin.append({k: v for k, v in o.items() if k != "corr"})
        top = max(f["r_star"] for f in fin)
        fuori = cerca & (r > top)
        for f in fin:                                        # le righe dentro le finestre gia' lisciate stanno sulla curva
            fuori &= ~((q >= f["finestra"][0]) & (q <= f["finestra"][1]))
        if not np.any(fuori):
            break
        cerca = fuori
    best = max(fin, key=lambda f: f["r_star"])
    # righe rimaste sopra il livello del pin (rumore fuori dalle finestre, o lo sfumo ai bordi): abbassate al livello.
    # Senza, sarebbero sopracritiche (ReGamma^-1 > 0 a Omega = 0: polo di coppia a energia negativa).  Vale anche per Q = 0.
    tutte = q <= q_max_cerca
    sopra = tutte & (r > best["r_star"])
    corr[sopra] += best["r_star"] - r[sopra]
    return dict(corr=corr, q_star=best["q_star"], r_star=best["r_star"], modo=best["modo"], finestre=fin,
                righe_abbassate=int(np.count_nonzero(sopra)))


def applica(tabella, qff, *, q_max_cerca, kf_dn=0.0, **kw):
    """tabella: dict di load_pair_table.  Ritorna (tabella con ReInvGamma lisciata, info di liscia)."""
    q = np.asarray(tabella["q"], float)
    w = np.asarray(tabella["omega"], float)
    iw = int(np.argmin(np.abs(w)))
    re = np.asarray(tabella["ReInvGamma"], float)
    o = liscia(q, re[:, iw], qff, q_max_cerca=q_max_cerca, kf_dn=kf_dn, **kw)
    out = dict(tabella)
    out["ReInvGamma"] = re + o["corr"][:, None]
    return out, o
