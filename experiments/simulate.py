"""Does it learn a taste, and how fast? Simulated people with a hidden taste answer what each engine shows them.

Three kinds of person, none defined in the space the engines work in:
  one     likes pieces that look like one piece chosen at random (in a raw model space, not the reduced one)
  two     likes pieces that look like either of two unlike pieces: the "contradictory designer"
  facts   likes a kind of thing from a period ("seating from 1700 to 1800"), or two such: never looked at by an engine

Every person overlooks 15% of what they would like and says yes to 2% of what they would not. After 5, 10, 20, 30 and 40 interactions each engine is asked for 20
recommendations among pieces it has not shown, and those are checked against the hidden taste.

  python -m experiments.simulate            the full table (a few minutes)
  python -m experiments.simulate --quick    fewer people
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from engine.engines import ENGINES
from engine.session import SHOWN, worth
from engine.space import DATA, load, pca, unit

CHECKPOINTS = [5, 10, 20, 30, 40]
MISS, FALSE_YES = 0.15, 0.02


def people(catalog, n_each: int, rng) -> list[dict]:
    raw = {"clip": unit(catalog.clip - catalog.clip.mean(0))}
    dino = np.load(DATA / "emb_dino.npy")
    raw["dino"] = unit(dino - dino.mean(0))
    n = len(catalog.pieces)
    out = []

    def near(space: str, anchor: int, share: float) -> tuple[np.ndarray, np.ndarray]:
        sim = raw[space] @ raw[space][anchor]
        return sim >= np.quantile(sim, 1 - share), sim

    for t in range(n_each):
        space = "clip" if t % 2 == 0 else "dino"
        a = int(rng.integers(n))
        liked, sim = near(space, a, 0.06)
        out.append({"kind": "one", "truth": space, "liked": liked, "utility": sim, "parts": [liked]})

        a = int(rng.integers(n))
        far = np.flatnonzero(raw[space] @ raw[space][a] < 0.0)
        b = int(rng.choice(far)) if len(far) else int(rng.integers(n))
        la, sa = near(space, a, 0.04)
        lb, sb = near(space, b, 0.04)
        out.append({"kind": "two", "truth": space, "liked": la | lb, "utility": np.maximum(sa, sb),
                    "parts": [la, lb & ~la]})

    kinds = np.array([p["kind"] for p in catalog.pieces])
    years = np.array([p["year"] if p["year"] is not None else -99999 for p in catalog.pieces])
    cells = []
    for kind in sorted(set(kinds)):
        for lo, hi in [(-3000, 1500), (1500, 1700), (1700, 1800), (1800, 1880), (1880, 2100)]:
            m = (kinds == kind) & (years >= lo) & (years < hi)
            if 25 <= m.sum() <= 0.12 * n:
                cells.append(m)
    for t in range(n_each):
        pick = rng.choice(len(cells), size=2, replace=False)
        parts = [cells[pick[0]]] if t % 2 == 0 else [cells[pick[0]], cells[pick[1]] & ~cells[pick[0]]]
        liked = np.any(parts, axis=0)
        out.append({"kind": "facts-one" if t % 2 == 0 else "facts-two", "truth": "facts", "liked": liked,
                    "utility": liked + 0.01 * rng.standard_normal(n), "parts": parts})
    return out


def react(person, mode: str, shown: list[int], rng) -> list[int]:
    liked, u = person["liked"], person["utility"]

    def says_yes(i):
        # People overlook things they would like more often than they pick things they dislike.
        return rng.random() > MISS if liked[i] else rng.random() < FALSE_YES

    if mode == "swipe":
        return shown if says_yes(shown[0]) else []
    if mode == "pair":
        yes = [i for i in shown if says_yes(i)]
        if not yes:
            return []
        return [max(yes, key=lambda i: u[i])]
    return [i for i in shown if says_yes(i)]


def auc(score: np.ndarray, truth: np.ndarray) -> float:
    pos, neg = score[truth], score[~truth]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run_one(space, engine_name: str, person, schedule: list[str], seed: int, **settings) -> list[dict]:
    rng = np.random.default_rng(seed)
    e = ENGINES[engine_name](space, seed, **settings)
    rows, pick_ms = [], []
    for step, mode in enumerate(schedule, 1):
        t0 = time.perf_counter()
        shown = e.pick(SHOWN[mode])
        pick_ms.append((time.perf_counter() - t0) * 1000)
        e.show(shown)
        for i, v in worth(mode, shown, react(person, mode, shown, rng)).items():
            e.observe(i, v)
        if step in CHECKPOINTS:
            t0 = time.perf_counter()
            top = e.recommend(20)
            rec_ms = (time.perf_counter() - t0) * 1000
            unseen = np.ones(space.n, dtype=bool)
            unseen[list(e.seen)] = False
            sims = space.x[top] @ space.x[top].T
            rows.append({
                "step": step,
                "precision": float(person["liked"][top].mean()),
                "auc": auc(e.scores()[unseen], person["liked"][unseen]),
                # of the person's separate tastes, how many appear at least twice in the 20
                "tastes_found": float(np.mean([part[top].sum() >= 2 for part in person["parts"]])),
                "diversity": float(1 - (sims.sum() - len(top)) / (len(top) * (len(top) - 1))),
                "pick_ms": float(np.mean(pick_ms)), "rec_ms": rec_ms,
            })
    return rows


SCHEDULES = {
    "swipe": ["swipe"] * 40,
    "pair": ["pair"] * 40,
    "grid": ["grid"] * 40,
    # the guided flow of the demo: a few grids to look widely, pairs to narrow, then swipes
    "guided": ["grid"] * 4 + ["pair"] * 10 + ["swipe"] * 26,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    catalog = load()
    rng = np.random.default_rng(7)      # experiments/tune.py uses other people (seed 99) to choose settings
    folk = people(catalog, 6 if a.quick else 16, rng)
    base = float(np.mean([p["liked"].mean() for p in folk]))
    print(f"{len(folk)} simulated people; a random piece is liked {base:.1%} of the time\n")
    results = []
    t0 = time.time()
    for space_name in (["both"] if a.quick else ["clip", "dino", "both"]):
        for sched_name in (["guided"] if a.quick else list(SCHEDULES)):
            if space_name != "both" and sched_name != "guided":
                continue                                    # the models are compared on the guided flow only
            for engine_name in ENGINES:
                for p_i, person in enumerate(folk):
                    for row in run_one(catalog.spaces[space_name], engine_name, person, SCHEDULES[sched_name], p_i):
                        results.append({"space": space_name, "schedule": sched_name, "engine": engine_name,
                                        "person": person["kind"], "truth": person["truth"], **row})
        print(f"  {space_name} done, {time.time() - t0:.0f}s", flush=True)

    def table(title, rows, by, metric="precision"):
        print(f"\n{title}  ({metric})")
        keys = sorted({tuple(r[b] for b in by) for r in rows})
        print(f"{'':28}" + "".join(f"{s:>8}" for s in CHECKPOINTS))
        for key in keys:
            line = []
            for s in CHECKPOINTS:
                v = [r[metric] for r in rows if tuple(r[b] for b in by) == key and r["step"] == s]
                line.append(np.nanmean(v))
            print(f"{' / '.join(key):28}" + "".join(f"{v:8.2f}" for v in line))

    guided_both = [r for r in results if r["space"] == "both" and r["schedule"] == "guided"]
    table("Engines, guided flow, both models", guided_both, ["engine"])
    table("Engines, guided flow, both models", guided_both, ["engine"], "auc")
    table("Engines by kind of person", guided_both, ["person", "engine"])
    table("Both tastes found (two-taste people)", [r for r in guided_both if "two" in r["person"]], ["engine"],
          "tastes_found")
    table("Variety among the 20", guided_both, ["engine"], "diversity")
    if not a.quick:
        table("Image model (hybrid engine, guided flow)",
              [r for r in results if r["engine"] == "modes" and r["schedule"] == "guided"], ["space", "truth"])
        table("Kind of interaction (hybrid engine, both models)",
              [r for r in results if r["engine"] == "modes" and r["space"] == "both"], ["schedule"])
    print("\nMilliseconds: choosing what to show / making 20 recommendations")
    for name in ENGINES:
        rows = [r for r in guided_both if r["engine"] == name and r["step"] == 40]
        print(f"  {name:10} {np.mean([r['pick_ms'] for r in rows]):6.1f} / {np.mean([r['rec_ms'] for r in rows]):6.1f}")
    out = Path(__file__).parent / ("results_quick.json" if a.quick else "results.json")
    out.write_text(json.dumps({"baseline": base, "rows": results}))
    print(f"\nSaved {out.name}")


if __name__ == "__main__":
    main()
