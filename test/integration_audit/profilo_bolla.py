#!/usr/bin/env python3
"""Riassunto dei profili cProfile delle righe della bolla di griglia (IMPI_PROFILE_DIR, fflo/impi_table.py) (23 nov 2026).
Per ogni riga: tempo totale e le funzioni con piu' tempo proprio (tottime) e cumulato.
Uso: python3 test/integration_audit/profilo_bolla.py DIR_PROF [N]"""
import glob
import os
import pstats
import sys

d = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 14
for f in sorted(glob.glob(os.path.join(d, "row*.prof"))):
    st = pstats.Stats(f)
    tot = st.total_tt
    print(f"\n===== {os.path.basename(f)}: {tot:.0f} s")
    righe = []
    for (fn, ln, nome), (cc, nc, tt, ct, _) in st.stats.items():
        righe.append((tt, ct, nc, f"{os.path.basename(fn)}:{ln}({nome})"))
    print("  tempo proprio (tottime):")
    for tt, ct, nc, nome in sorted(righe, reverse=True)[:n]:
        print(f"    {tt:8.1f} s {100 * tt / tot:5.1f}%   cum {ct:8.1f}   chiamate {nc:9d}   {nome}")
    print("  cumulato (funzioni di fflo):")
    for tt, ct, nc, nome in sorted(((ct, tt, nc, nm) for tt, ct, nc, nm in righe if any(m in nm for m in
                                    ("impi_table", "adn_phi", "lattice", "feature", "spectral"))), reverse=True)[:n]:
        print(f"    {tt:8.1f} s {100 * tt / tot:5.1f}%   proprio {ct:8.1f}   chiamate {nc:9d}   {nome}")
