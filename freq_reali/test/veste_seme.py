#!/usr/bin/env python3
"""Riveste alle righe alte i semi A_komega_spin*_reseed.npz di una cartella, sul posto (18 nov 2026, freq_reali).
test/reseed_regrid.py lascia nude le righe k >= 8 (2 nov: bolla oltre -1/8 alla prima iterazione, BUBBLE-BOUND); qui
test/dress_seed.dress come per i semi della spazzata del 2 nov.
Uso (dalla radice di freq_reali): python3 test/veste_seme.py CARTELLA"""
import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "test"))
sys.path.insert(0, os.getcwd())
import dress_seed  # noqa: E402

d = sys.argv[1]
t = d + "_vestito"
os.makedirs(t, exist_ok=True)
for f in sorted(glob.glob(os.path.join(d, "A_komega_spin*_reseed.npz"))):
    dress_seed.dress(f, t)
for f in glob.glob(os.path.join(t, "*.npz")):
    shutil.move(f, os.path.join(d, os.path.basename(f)))
os.rmdir(t)
print("seme vestito in", d)
