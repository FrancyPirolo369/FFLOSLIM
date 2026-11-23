"""Cube di partenza piu' grandi per il supporto in k (2026-10-19): k_max e finestra omega estesi.

Per aggiornare Sigma fino a k_update = 20 con supporto pieno servono q_table_max >= k_update + pintmax (32) e quindi
k_max della cuba >= q_table_max + Lambda + 0.1 ~ 38-40; per l'invariante delle cube omega_max ~ k_max^2 (il polo QP
a k_max deve stare nella finestra).  Qui, una volta all'inizio della run (dentro il job: niente python sul login):
  - k: nodi nuovi oltre il k_max attuale, passo che continua la crescita geometrica della coda, fino a k_max;
  - omega: nodi nuovi oltre +-w_max attuale con lo stesso criterio, fino a +-w_max nuovo, in w_base e in ogni riga
    (ReSigma costante, ImSigma nulla: come la pipeline fuori dalla finestra di aggiornamento);
  - righe nuove: l'ultima riga traslata in omega di -(k^2 - k_old^2)/m, cosi' la riga del modello di contatto segue
    la dispersione -(k^2 - mu_int).  Il primo passo di density sovrascrive Sigma (fresca fino a k_update, modello
    oltre) e rifa' le griglie omega per riga attorno ai poli.
A ricostruita con Dyson.  Stessa griglia k per i due spin (costruzione deterministica dalla stessa coda).
Idempotente: se k_max e w_max ci sono gia' restituisce il percorso originale.
"""
import os

import numpy as np


def _grow(x0, step0, ratio, x_end):
    """nodi da x0 a x_end con passo che cresce di ratio (>= 1: la coda non si stringe mai)"""
    out, x, d = [], float(x0), float(step0)
    ratio = max(float(ratio), 1.0)
    while True:
        d *= ratio
        x += d
        if x >= x_end - 0.25 * d:
            out.append(float(x_end))
            return np.array(out)
        out.append(x)


def ensure(path, out_dir, k_max, w_max):
    z = np.load(path, allow_pickle=True)
    c = {key: z[key] for key in z.files}
    k = np.asarray(c["k"], float)
    wb = np.asarray(c["w_base"], float)
    if k[-1] >= k_max - 1e-9 and wb[-1] >= w_max - 1e-9 and -wb[0] >= w_max - 1e-9:
        return path
    rk = (k[-1] - k[-2]) / (k[-2] - k[-3])
    rw = (wb[-1] - wb[-2]) / (wb[-2] - wb[-3])
    k_new = _grow(k[-1], k[-1] - k[-2], rk, k_max) if k[-1] < k_max - 1e-9 else np.empty(0)
    w_pos = _grow(wb[-1], wb[-1] - wb[-2], rw, w_max) if wb[-1] < w_max - 1e-9 else np.empty(0)
    w_neg = -_grow(-wb[0], wb[1] - wb[0], (wb[1] - wb[0]) / (wb[2] - wb[1]), w_max) if -wb[0] < w_max - 1e-9 else np.empty(0)
    wb_new = np.unique(np.concatenate([wb, w_pos, w_neg]))
    add = np.concatenate([w_pos, w_neg])
    W, R, I = np.asarray(c["w"], float), np.asarray(c["ReS"], float), np.asarray(c["ImS"], float)
    nw = W.shape[1] + add.size
    rows_w, rows_r, rows_i = [], [], []
    for i in range(k.size):
        o = np.argsort(W[i])
        w0, r0, i0 = W[i][o], R[i][o], I[i][o]
        wn = np.sort(np.concatenate([w0, add]))
        rows_w.append(wn)
        rows_r.append(np.interp(wn, w0, r0))                      # costante oltre i bordi
        rows_i.append(np.interp(wn, w0, i0, left=0.0, right=0.0))
    o = np.argsort(W[-1])
    wl, rl, il = W[-1][o], R[-1][o], I[-1][o]
    mass = float(c["mass"])
    for kn in k_new:
        shift = -(kn ** 2 - k[-1] ** 2) / mass
        wn = wb_new if wb_new.size == nw else np.sort(np.concatenate([wl, add]))
        rows_w.append(wn)
        rows_r.append(np.interp(wn - shift, wl, rl))
        rows_i.append(np.interp(wn - shift, wl, il, left=0.0, right=0.0))
    k_all = np.concatenate([k, k_new])
    Wn, Rn, In_ = np.array(rows_w), np.array(rows_r), np.minimum(np.array(rows_i), 0.0)
    spin = str(np.asarray(c["spin"]).reshape(-1)[0]) if "spin" in c else ("up" if "spinup" in path else "down")
    mu = float(np.asarray(c["mu_up"] if spin == "up" else c.get("mu_dn", c.get("mu_down"))).reshape(-1)[0])
    xi = (k_all ** 2 / mass - mu)[:, None]
    g = 1.0 / (Wn - xi - (Rn - float(c["sigma0"])) - 1j * In_ + 1j * float(c["eta"]))
    c.update(k=k_all, w=Wn, w_base=wb_new, ReS=Rn, ImS=In_, A=-g.imag / np.pi)
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, os.path.basename(path))
    np.savez(dst, **c)
    return dst
