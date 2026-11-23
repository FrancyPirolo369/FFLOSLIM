#!/usr/bin/env python3
"""Prova di rottura del circolo (3 nov 2026): copia una tabella di coppia abbassando ReGamma^-1(Q, Omega), a ogni Omega,
sulle righe Q_FF < Q <= QMAX * Q_FF di quanto serve perche' ReGamma^-1(Q, 0) stia MARGIN sotto il valore a Q_FF.  Col
pin a Q_FF l'anello oltre Q_FF non e' piu' sopracritico; tutto il resto della tabella e' identico.  Uno spostamento reale
costante per riga lascia Gamma^-1 analitica.
Uso: python3 test/integration_audit/ring_cap.py TABELLA_IN TABELLA_OUT [QMAX=1.3] [MARGIN=2e-6]"""
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
qmax = float(sys.argv[3]) if len(sys.argv) > 3 else 1.3
margin = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-6
t = dict(np.load(src, allow_pickle=True))
q, w = np.asarray(t["q"]), np.asarray(t["omega"])
qff = float(np.sqrt(t["mu_up"]) - np.sqrt(t["mu_dn"]))
iw, iff = int(np.argmin(np.abs(w))), int(np.argmin(np.abs(q - qff)))
re = np.array(t["ReInvGamma"], dtype=float)
lim = re[iff, iw] - margin
ring = (q > q[iff] + 1e-12) & (q <= qmax * qff)
c = np.where(ring, np.maximum(re[:, iw] - lim, 0.0), 0.0)
re -= c[:, None]
t["ReInvGamma"] = re
np.savez(dst, **t)
print(f"Q_FF {qff:.5f} (riga {q[iff]:.5f}); righe abbassate {int((c > 0).sum())}, da Q/Q_FF {q[c > 0].min() / qff:.4f} a "
      f"{q[c > 0].max() / qff:.4f}; abbassamento massimo {1e6 * c.max():.1f}e-6 a Q/Q_FF {q[int(np.argmax(c))] / qff:.4f}")
