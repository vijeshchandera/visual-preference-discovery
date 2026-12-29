"""Three ways of learning a taste from reactions to pictures. All read the same signals and answer the same questions:

    observe(i, v)      a reaction to piece i, v from -1 (no) to +1 (yes)
    scores()           how much the person is expected to like every piece
    pick(n)            which pieces to show next, to learn the most
    recommend(n)       the best pieces found so far, without repeating one look

  Rocchio   one taste vector, moved towards what was liked and away from what was not. The baseline.
  LinTS     a Bayesian linear model of taste with Thompson sampling: it keeps how unsure it is about every direction
            and shows what a plausible version of the taste would like most.
  Modes     the hybrid. A bandit over visual clusters decides where in the catalogue to look; a kernel model scores
            each piece by the likes and dislikes near it, so a person with two unlike tastes keeps both.
"""
from __future__ import annotations

import numpy as np

from .space import Space, unit


class Engine:
    name = "base"

    def __init__(self, space: Space, seed: int = 0):
        self.s = space
        self.rng = np.random.default_rng(seed)
        self.signals: dict[int, float] = {}   # piece -> reaction, the newest wins
        self.seen: set[int] = set()           # shown at all, reacted to or not

    # -- what the person did ------------------------------------------------------------------------------------
    def observe(self, i: int, v: float):
        self.seen.add(i)
        if v != 0:
            self.signals[i] = float(v)
        self._changed()

    def forget(self, i: int):
        self.signals.pop(i, None)
        self._changed()

    def show(self, ids):
        self.seen.update(ids)

    def _changed(self):
        pass

    def _split(self):
        ids = np.fromiter(self.signals.keys(), dtype=int, count=len(self.signals))
        vals = np.fromiter(self.signals.values(), dtype=np.float32, count=len(self.signals))
        return ids, vals

    # -- what it thinks -----------------------------------------------------------------------------------------
    def scores(self) -> np.ndarray:
        raise NotImplementedError

    def pick(self, n: int) -> list[int]:
        raise NotImplementedError

    def _unseen(self) -> np.ndarray:
        mask = np.ones(self.s.n, dtype=bool)
        if self.seen:
            mask[list(self.seen)] = False
        return mask

    def recommend(self, n: int, diversity: float = 0.3, allowed: np.ndarray | None = None) -> list[int]:
        """The best-scored pieces not yet reacted to, chosen one at a time with a penalty for looking like one already
        chosen (maximal marginal relevance). diversity 0 is the plain top n."""
        score = self.scores().astype(np.float64)
        ok = np.ones(self.s.n, dtype=bool)
        if self.signals:
            ok[list(self.signals)] = False
        if allowed is not None:
            ok &= allowed
        pool = np.flatnonzero(ok)
        if not len(pool):
            return []
        pool = pool[np.argsort(-score[pool])[: max(n * 8, 80)]]
        lo, hi = score[pool].min(), score[pool].max()
        rel = (score[pool] - lo) / (hi - lo + 1e-9)
        chosen: list[int] = []
        closest = np.zeros(len(pool))
        for _ in range(min(n, len(pool))):
            value = (1 - diversity) * rel - diversity * closest
            value[[int(np.flatnonzero(pool == c)[0]) for c in chosen]] = -np.inf
            j = int(np.argmax(value))
            chosen.append(int(pool[j]))
            closest = np.maximum(closest, self.s.x[pool] @ self.s.x[pool[j]])
        return chosen

    def _spread(self, n: int) -> list[int]:
        """Before anything is known: one piece near the middle of each of n different clusters."""
        order = self.rng.permutation(self.s.k)
        out = []
        unseen = self._unseen()
        for j in order:
            members = np.flatnonzero((self.s.clusters == j) & unseen)
            if len(members):
                near = members[np.argsort(-(self.s.x[members] @ self.s.centres[j]))[:5]]
                out.append(int(self.rng.choice(near)))
            if len(out) == n:
                break
        return out


class Rocchio(Engine):
    name = "rocchio"

    def __init__(self, space, seed=0, beta: float = 0.5, epsilon: float = 0.25):
        super().__init__(space, seed)
        self.beta, self.epsilon = beta, epsilon

    def scores(self):
        ids, vals = self._split()
        pos, neg = ids[vals > 0], ids[vals < 0]
        q = np.zeros(self.s.x.shape[1], dtype=np.float32)
        if len(pos):
            q += (self.s.x[pos] * vals[vals > 0, None]).sum(0) / vals[vals > 0].sum()
        if len(neg):
            q -= self.beta * (self.s.x[neg] * -vals[vals < 0, None]).sum(0) / -vals[vals < 0].sum()
        return self.s.x @ q

    def pick(self, n):
        if not any(v > 0 for v in self.signals.values()):
            return self._spread(n)
        unseen = np.flatnonzero(self._unseen())
        if not len(unseen):
            return []
        top = unseen[np.argsort(-self.scores()[unseen])[: 6 * n]]
        out: list[int] = []
        while len(out) < min(n, len(unseen)):
            c = int(self.rng.choice(unseen) if self.rng.random() < self.epsilon else self.rng.choice(top))
            if c not in out:
                out.append(c)
        return out


class LinTS(Engine):
    name = "lints"

    def __init__(self, space, seed=0, prior: float = 4.0, noise: float = 0.5):
        super().__init__(space, seed)
        self.prior, self.noise = prior, noise
        self._changed()

    def _changed(self):
        d = self.s.x.shape[1]
        ids, vals = self._split()
        x = self.s.x[ids].astype(np.float64)
        a = self.prior * np.eye(d) + x.T @ x / self.noise ** 2
        self.cov = np.linalg.inv(a)
        self.mu = self.cov @ (x.T @ vals / self.noise ** 2)

    def scores(self):
        return self.s.x @ self.mu.astype(np.float32)

    def pick(self, n):
        if not self.signals:
            return self._spread(n)
        unseen = np.flatnonzero(self._unseen())
        out: list[int] = []
        chol = np.linalg.cholesky(self.cov + 1e-9 * np.eye(len(self.mu)))
        for _ in range(min(n, len(unseen))):
            # One plausible taste for each picture shown: what would that person like most?
            w = self.mu + chol @ self.rng.standard_normal(len(self.mu))
            order = unseen[np.argsort(-(self.s.x[unseen] @ w))]
            out.append(int(next(i for i in order if i not in out)))
        return out


class Modes(Engine):
    name = "modes"

    def __init__(self, space, seed=0, width: float = 0.22, shrink: float = 1.5, warmup: int = 12,
                 explore: float = 0.35, curious: float = 0.3):
        super().__init__(space, seed)
        self.width, self.shrink, self.warmup, self.explore, self.curious = width, shrink, warmup, explore, curious
        self._cache = None

    def _changed(self):
        self._cache = None

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """How alike two sets of pieces are, from 1 (the same) falling to nothing: a narrow bell on the cosine."""
        return np.exp((a @ b.T - 1) / self.width)

    def _fit(self):
        if self._cache is None:
            ids, vals = self._split()
            if len(ids):
                k = self._kernel(self.s.x, self.s.x[ids])          # (n, m)
                signed, weight = k @ vals, k @ np.abs(vals)
            else:
                signed = weight = np.zeros(self.s.n, dtype=np.float32)
            self._cache = (signed, weight)
        return self._cache

    def scores(self):
        """Likes near a piece minus dislikes near it, over all the evidence near it plus a constant: a piece far from
        anything reacted to stays near zero instead of inheriting the nearest opinion at full strength."""
        signed, weight = self._fit()
        return signed / (weight + self.shrink)

    def evidence(self) -> np.ndarray:
        return self._fit()[1]

    def cluster_belief(self) -> tuple[np.ndarray, np.ndarray]:
        """For each visual cluster, a Beta belief that the person likes what is in it. A reaction counts fully in its
        own cluster and partly in the clusters whose centre looks like the piece."""
        a, b = np.ones(self.s.k), np.ones(self.s.k)
        ids, vals = self._split()
        if len(ids):
            near = self._kernel(self.s.x[ids], self.s.centres)       # (m, k)
            near = near / np.maximum(near.max(1, keepdims=True), 1e-9)
            a += (near * np.maximum(vals, 0)[:, None]).sum(0)
            b += (near * np.maximum(-vals, 0)[:, None]).sum(0)
        return a, b

    def pick(self, n):
        unseen = self._unseen()
        if not self.seen:
            return self._spread(n)
        a, b = self.cluster_belief()
        score, evidence = self.scores(), self.evidence()
        out: list[int] = []
        used: set[int] = set()
        # Clusters nothing has been shown from come first: nobody can like what they were never shown.
        shown = np.bincount(self.s.clusters[list(self.seen)], minlength=self.s.k) if self.seen else np.zeros(self.s.k)
        fresh = [int(j) for j in self.rng.permutation(np.flatnonzero(shown == 0))]
        for _ in range(n):
            theta = self.rng.beta(a, b)                                # Thompson: one plausible liking per cluster
            theta[list(used)] = -1
            if fresh:
                theta[fresh.pop()] = 2
            elif (len(out) == 1 and n == 2) or (n == 1 and self.rng.random() < self.curious):
                # One of every pair, and some of the single pictures, come from where the least is known, so a
                # second taste is still found after the first has been.
                known = a + b + self.rng.random(self.s.k) * 0.5
                known[list(used)] = np.inf
                theta[int(np.argmin(known))] = 2
            for j in np.argsort(-theta):
                members = np.flatnonzero((self.s.clusters == j) & unseen)
                members = members[~np.isin(members, out)]
                if len(members):
                    break
            else:
                break
            used.add(int(j))                                           # every picture from a different cluster
            # Inside the cluster: early on, the piece least like anything already judged; later, lean on the score.
            lean = min(1.0, len(self.signals) / (3 * self.warmup))
            value = lean * score[members] + (1 - lean) * self.explore / np.sqrt(1 + evidence[members])
            value = value + 0.05 * self.rng.standard_normal(len(members))
            out.append(int(members[np.argmax(value)]))
        return out

    def modes(self, join: float = 0.45, most: int = 5) -> list[dict]:
        """The likes gathered into separate tastes: each like joins the taste whose centre it most resembles, or
        starts a new one. Read back for the profile page and used to share the recommendations out."""
        ids, vals = self._split()
        likes = [(int(i), float(v)) for i, v in zip(ids, vals) if v > 0]
        groups: list[dict] = []
        for i, v in sorted(likes, key=lambda t: -t[1]):
            x = self.s.x[i]
            best, sim = None, join
            for g in groups:
                c = float(x @ g["centre"])
                if c > sim:
                    best, sim = g, c
            if best is None:
                groups.append({"members": [i], "weights": [v], "centre": x.copy()})
            else:
                best["members"].append(i)
                best["weights"].append(v)
                best["centre"] = unit(np.average(self.s.x[best["members"]], axis=0, weights=best["weights"]))
        groups.sort(key=lambda g: -sum(g["weights"]))
        total = sum(sum(g["weights"]) for g in groups) or 1.0
        for g in groups:
            g["share"] = sum(g["weights"]) / total              # of all the likes, the lone ones included
        if len(groups) > 1 and len(groups[0]["members"]) > 1:
            # A single like on its own is not yet a taste when others have gathered: it may be a slip of the hand.
            groups = [g for g in groups if len(g["members"]) > 1]
        return groups[:most]

    def recommend(self, n, diversity=0.3, allowed=None):
        """Shared out between the tastes in proportion to their weight, so the smaller taste is not crowded out."""
        groups = self.modes()
        if len(groups) < 2:
            return super().recommend(n, diversity, allowed)
        nearest = np.argmax(self.s.x @ np.array([g["centre"] for g in groups]).T, axis=1)
        shares = np.array([g["share"] for g in groups])
        quota = np.maximum(1, np.round(shares / shares.sum() * n)).astype(int)
        lists = []
        for m, q in enumerate(quota):
            ok = nearest == m
            if allowed is not None:
                ok &= allowed
            lists.append(super().recommend(int(q) + 2, diversity, ok))
        out: list[int] = []
        for r in range(max(len(l) for l in lists)):                    # deal them out in turn, biggest taste first
            for m, l in enumerate(lists):
                if r < len(l) and r < quota[m] + 2 and l[r] not in out:
                    out.append(l[r])
        return out[:n]


ENGINES = {"rocchio": Rocchio, "lints": LinTS, "modes": Modes}
