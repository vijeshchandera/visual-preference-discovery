"""Choose the hybrid's two main settings on simulated people who are NOT the ones in simulate.py's table."""
import itertools
import numpy as np
from engine.space import load
from experiments.simulate import SCHEDULES, people, run_one

catalog = load()
folk = people(catalog, 8, np.random.default_rng(99))
space = catalog.spaces["both"]
print(f"{'width':>6}{'shrink':>7}{'join':>6} | precision@10/20/40 | both tastes@40 | auc@40")
for width, shrink in itertools.product([0.10, 0.15, 0.22, 0.30], [0.6, 1.5, 3.0]):
    rows = [r | {"two": "two" in p["kind"]} for i, p in enumerate(folk)
            for r in run_one(space, "modes", p, SCHEDULES["guided"], i, width=width, shrink=shrink)]
    pr = [np.mean([r["precision"] for r in rows if r["step"] == s]) for s in (10, 20, 40)]
    both = np.mean([r["tastes_found"] for r in rows if r["step"] == 40 and r["two"]])
    auc = np.nanmean([r["auc"] for r in rows if r["step"] == 40])
    print(f"{width:6.2f}{shrink:7.1f}       | {pr[0]:.2f} {pr[1]:.2f} {pr[2]:.2f}     | {both:.2f}           | {auc:.2f}")
