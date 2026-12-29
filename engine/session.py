"""One person's visit: every reaction goes to all three engines, so they can be compared on the same evidence.
The engine named as `driver` chooses what is shown. This file also holds what a reaction is worth, shared by the
API and by the simulated people in the experiments.
"""
from __future__ import annotations

import time

import numpy as np

from .engines import ENGINES, Engine, Modes
from .space import Catalog

# What each kind of answer is worth. A piece passed over in a grid is a weak no: it was seen beside eight others.
LIKE, DISLIKE = 1.0, -1.0
PAIR_WIN, PAIR_LOSE, PAIR_NEITHER = 1.0, -0.4, -0.8
GRID_CHOSEN, GRID_PASSED = 1.0, -0.3
SHOWN = {"swipe": 1, "pair": 2, "grid": 9}
SETTLED_TOP, SETTLED_BACK = 20, 5


def worth(mode: str, shown: list[int], chosen: list[int]) -> dict[int, float]:
    if mode == "swipe":
        return {shown[0]: LIKE if chosen else DISLIKE}
    if mode == "pair":
        if not chosen:
            return {i: PAIR_NEITHER for i in shown}
        return {i: PAIR_WIN if i in chosen else PAIR_LOSE for i in shown}
    return {i: GRID_CHOSEN if i in chosen else GRID_PASSED for i in shown}


class Session:
    def __init__(self, catalog: Catalog, space: str = "both", driver: str = "modes", seed: int | None = None):
        self.catalog, self.space, self.driver = catalog, space, driver
        seed = int(time.time() * 1000) % 2**31 if seed is None else seed
        self.engines: dict[str, Engine] = {n: cls(catalog.spaces[space], seed) for n, cls in ENGINES.items()}
        self.history: list[dict] = []
        self.tops: list[set[int]] = []     # what the hybrid would have recommended after each answer
        self.created = time.time()

    # -- showing and answering ----------------------------------------------------------------------------------
    def next(self, mode: str) -> list[int]:
        ids = self.engines[self.driver].pick(SHOWN[mode])
        for e in self.engines.values():
            e.show(ids)
        return ids

    def answer(self, mode: str, shown: list[int], chosen: list[int], ms: int | None = None) -> dict[int, float]:
        values = worth(mode, shown, chosen)
        for e in self.engines.values():
            for i, v in values.items():
                e.observe(i, v)
        self.history.append({"t": time.time(), "mode": mode, "shown": shown, "chosen": chosen, "ms": ms})
        self.tops.append(set(self.hybrid.recommend(SETTLED_TOP)))
        return values

    def skip(self, shown: list[int]):
        self.history.append({"t": time.time(), "mode": "skip", "shown": shown, "chosen": []})

    def forget(self, i: int):
        for e in self.engines.values():
            e.forget(i)

    def set(self, i: int, v: float):
        for e in self.engines.values():
            e.observe(i, v)

    # -- reading the taste back ---------------------------------------------------------------------------------
    @property
    def hybrid(self) -> Modes:
        return self.engines["modes"]  # type: ignore[return-value]

    def words_for(self, members: list[int], most: int = 5) -> list[dict]:
        """The words nearest a group of liked pieces, against the catalogue as a whole: what sets this taste apart,
        not what all furniture has in common."""
        c = self.catalog
        mean = c.clip.mean(0)
        direction = c.clip[members].mean(0) - mean
        direction /= np.linalg.norm(direction) + 1e-9
        words = c.word_vecs - c.word_vecs.mean(0)
        words /= np.linalg.norm(words, axis=1, keepdims=True)
        sim = words @ direction
        order = np.argsort(-sim)[:most]
        return [{"word": c.words[j]["word"], "group": c.words[j]["group"], "strength": round(float(sim[j]), 3)}
                for j in order if sim[j] > 0]

    def profile(self) -> dict:
        e = self.hybrid
        space = self.catalog.spaces[self.space]
        tastes = []
        for g in e.modes():
            near = np.argsort(-(space.x @ g["centre"]))[:60]
            near = [int(i) for i in near if int(i) not in e.signals][:6]
            tastes.append({"share": round(g["share"], 3), "liked": g["members"], "alike": near,
                           "words": self.words_for(g["members"])})
        grouped = {i for t in tastes for i in t["liked"]}
        alone = [i for i, v in e.signals.items() if v > 0 and i not in grouped]
        a, b = e.cluster_belief()
        likes = sum(1 for v in e.signals.values() if v > 0)
        return {
            "interactions": len([h for h in self.history if h["mode"] != "skip"]),
            "judged": len(e.signals), "likes": likes, "dislikes": len(e.signals) - likes,
            "tastes": tastes, "alone": alone,
            "clusters": [{"mean": round(float(x / (x + y)), 3), "evidence": round(float(x + y - 2), 2)}
                         for x, y in zip(a, b)],
            "confidence": self.confidence(),
        }

    def confidence(self) -> float:
        """How settled the taste is, 0 to 1: how much of what it would recommend now it would also have recommended
        five answers ago. Near 0 while every answer still changes the picks; near 1 once they have stopped moving.
        A piece that was recommended and then judged is not counted as a change."""
        if len(self.tops) <= SETTLED_BACK:
            return 0.0
        now, then = self.tops[-1], self.tops[-1 - SETTLED_BACK] - set(self.hybrid.signals)
        if not then:
            return 0.0
        return round(len(now & then) / len(then), 3)
