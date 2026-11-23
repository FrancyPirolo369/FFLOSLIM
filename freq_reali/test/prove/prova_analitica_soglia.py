#!/usr/bin/env python3
"""Prova (17 nov 2026, freq_reali): la parte analitica A0 x A0 della bolla calcolata solo sui nodi |Omega| >= soglia da' gli
stessi valori di quella calcolata su tutti i nodi (ogni Omega e' indipendente)?  E quanto tempo si risparmia.
Uso (da freq_reali): python3 test/prove/prova_analitica_soglia.py CUBA_UP CUBA_DN TABELLA_PAIR [SOGLIA]"""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.qp_cube import qp_model_from_cube
from fflo.impi_cv import _canonical_qp_fields, _cv_init, _cv_work, _kf

up, dn, tab = sys.argv[1:4]
soglia = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
omega = np.asarray(np.load(tab)["omega"], float)
mu, md = qp_model_from_cube(up), qp_model_from_cube(dn)
ku, eu, zu, gu, mu_up = _canonical_qp_fields(up, mu)
kd, ed, zd, gd, mu_dn = _canonical_qp_fields(dn, md)
feats = [_kf(ku, eu, mu_up), _kf(kd, ed, mu_dn)]
opts = dict(angle_mode="phipanel", n_phi_panel=12, phi_panel_chunk_size=8, phi_feature_half_width=0.08, phi_feature_n_local=12,
            nk=96, nphi=64, n_kquad=48, kquad_chunk_size=8, kmax=6.0, gamma_floor=1e-5)
m = np.abs(omega) >= soglia
qff = np.sqrt(mu_up) - np.sqrt(mu_dn) if mu_up > 0 else 0.3
for Q in (float(qff), 2.0):
    _cv_init(omega, ku, eu, zu, gu, kd, ed, zd, gd, feats, opts)
    t0 = time.time(); tutto = _cv_work(Q); t1 = time.time()
    _cv_init(omega[m], ku, eu, zu, gu, kd, ed, zd, gd, feats, opts)
    sopra = _cv_work(Q); t2 = time.time()
    d = np.max(np.abs(tutto[m] - sopra)) / max(np.max(np.abs(tutto[m])), 1e-300)
    print(f"Q = {Q:.4f}: nodi {omega.size} -> {int(m.sum())};  tempo {t1 - t0:.1f} s -> {t2 - t1:.1f} s;  scarto relativo massimo {d:.1e}", flush=True)
