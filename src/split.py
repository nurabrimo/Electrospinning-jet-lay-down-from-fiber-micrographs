"""Held-out split and per-condition parameter sets.
Parameters that do not enter the simulator for a condition are removed: the control has no plate drive
(drops S, g, phase, plate axis); only f_ratio = 1 keeps the relative phase."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import jetsim
from augment import load_sims, augment
from summary import CONDS

DROP = {"control": ["logS", "logg", "dl_a", "dl_b", "phi_a", "phi_b"], "r1": [],
        "r10": ["dl_a", "dl_b"], "r100": ["dl_a", "dl_b"], "r1000": ["dl_a", "dl_b"]}
N_TEST = 400


def param_index(cond):
    return [i for i, n in enumerate(jetsim.NAMES) if n not in DROP[cond]]


def split(simdir, cond):
    th, x, c = load_sims(simdir)
    k = c == CONDS.index(cond)
    th, x = th[k][:, param_index(cond)], x[k][:, :-5]          # one-hot is constant within a condition
    perm = np.random.default_rng(123).permutation(len(th))
    return th[perm[N_TEST:]], x[perm[N_TEST:]], th[perm[:N_TEST]], x[perm[:N_TEST]]
