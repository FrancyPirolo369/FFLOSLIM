#!/usr/bin/env python3
"""Miscela di Anderson per il ciclo di sct_radiale (10 nov 2026).
Con la miscela lineare x <- x + a (F(x) - x) un modo lento della mappa, autovalore ~0.94 come ad alta P, si riduce solo del ~3% a
iterazione: servivano 80-100 iterazioni.  Anderson usa le ultime m coppie (x, F(x) - x) per stimare la direzione verso il punto fisso.
Residui pesati 1 / (|F(x)| + eps): nel vettore stanno insieme W_up ~ 1e-2 e R_dn ~ 50, senza pesi conterebbe solo R_dn.
Se il residuo pesato cresce piu' di RIAVVIO volte rispetto al migliore, la storia si azzera (passo lineare semplice).
Uso: a = Anderson(m, alfa); x_nuovo = a.passo(x, fx)   (vettori reali)
Prova: python3 test/integration_audit/anderson.py"""
import numpy as np


class Anderson:
    def __init__(self, m, alfa, eps=1e-3, riavvio=3.0):
        self.m, self.alfa, self.eps, self.riavvio = m, alfa, eps, riavvio
        self.xs, self.rs = [], []
        self.migliore = np.inf
        self.ultimo = ""

    def passo(self, x, fx):
        x, fx = np.asarray(x, float), np.asarray(fx, float)
        r = fx - x
        w = 1.0 / (np.abs(fx) + self.eps)
        nr = float(np.linalg.norm(r * w))
        if nr > self.riavvio * self.migliore:
            self.xs, self.rs = [], []
            self.ultimo = "riavvio"
        else:
            self.ultimo = ""
        self.migliore = min(self.migliore, nr)
        self.xs.append(x)
        self.rs.append(r)
        self.xs, self.rs = self.xs[-(self.m + 1):], self.rs[-(self.m + 1):]
        nuovo = x + self.alfa * r
        if len(self.xs) > 1:
            dx = np.array([b - a for a, b in zip(self.xs[:-1], self.xs[1:])]).T
            dr = np.array([b - a for a, b in zip(self.rs[:-1], self.rs[1:])]).T
            g = np.linalg.lstsq(dr * w[:, None], r * w, rcond=1e-10)[0]
            nuovo = nuovo - (dx + self.alfa * dr) @ g
            self.ultimo += f" profondita' {len(self.xs) - 1}, |gamma| {np.abs(g).max():.2f}"
        self.ultimo = f"residuo pesato {nr:.3e}" + self.ultimo
        return nuovo


if __name__ == "__main__":
    # Prova: mappa con un modo lento (0.94), uno oscillante (-0.6) e una piccola non linearita', scale molto diverse fra le componenti
    rng = np.random.default_rng(0)
    n = 400
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.concatenate(([0.94, 0.9, -0.6], rng.uniform(-0.3, 0.5, n - 3)))
    scala = np.geomspace(1e-2, 50, n)
    xstar = scala * rng.standard_normal(n)

    def F(x):
        y = (x - xstar) / scala
        y = Q @ (lam * (Q.T @ y)) + 0.02 * np.tanh(y) ** 2
        return xstar + scala * y

    for nome, m in (("lineare alfa 0.5", 0), ("Anderson m 5", 5)):
        x = np.zeros(n)
        a = Anderson(m, 0.5)
        for it in range(1, 201):
            fx = F(x)
            res = np.linalg.norm((fx - x) / scala) / np.sqrt(n)
            if res < 1e-6:
                break
            x = x + 0.5 * (fx - x) if m == 0 else a.passo(x, fx)
        print(f"{nome}: {it} iterazioni per residuo relativo < 1e-6 (ultimo {res:.1e})")
