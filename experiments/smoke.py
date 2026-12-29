"""A quick check on CLIP alone: two-taste people, no wrong answers. Prints precision and whether both tastes show up."""
import sys
import numpy as np
from engine.space import build_space, unit, DATA
from engine.engines import ENGINES, Modes
from engine.session import worth, SHOWN

def run(kw=None, people=16, share=0.96):
    clip = np.load(DATA / "emb_clip.npy"); sp = build_space("clip", clip, 64, 36)
    raw = unit(clip - clip.mean(0)); rng = np.random.default_rng(1)
    sched = ["grid"] * 4 + ["pair"] * 10 + ["swipe"] * 26
    tot = {n: [] for n in ENGINES}
    for trial in range(people):
        a = int(rng.integers(len(raw))); far = np.flatnonzero(raw @ raw[a] < 0); b = int(rng.choice(far))
        sa, sb = raw @ raw[a], raw @ raw[b]
        la = sa >= np.quantile(sa, share); lb = sb >= np.quantile(sb, share); liked = la | lb; u = np.maximum(sa, sb)
        for name, cls in ENGINES.items():
            e = cls(sp, trial, **(kw or {})) if cls is Modes else cls(sp, trial); out = []
            for step, mode in enumerate(sched, 1):
                shown = e.pick(SHOWN[mode]); e.show(shown)
                yes = [i for i in shown if liked[i]]
                chosen = yes if mode != "pair" else ([max(yes, key=lambda i: u[i])] if yes else [])
                for i, v in worth(mode, shown, chosen).items(): e.observe(i, v)
                if step in (10, 20, 40):
                    top = e.recommend(20)
                    out += [float(liked[top].mean()), float(la[top].sum() >= 2 and lb[top].sum() >= 2)]
            tot[name].append(out)
    for n, v in tot.items():
        print(f"{n:8} precision@10/20/40 {np.round(np.mean(v, 0)[[0, 2, 4]], 2)}  both tastes {np.round(np.mean(v, 0)[[1, 3, 5]], 2)}")

if __name__ == "__main__":
    run()
