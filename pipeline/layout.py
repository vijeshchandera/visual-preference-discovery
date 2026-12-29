"""A flat map of the catalogue for the profile page: t-SNE of the combined space, so pieces that look alike sit
together. Only for looking at; no engine reads it. Writes data/map_xy.npy.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.space import DATA, load  # noqa: E402

(DATA / "map_xy.npy").unlink(missing_ok=True)
x = load().spaces["both"].x
xy = TSNE(n_components=2, metric="cosine", init="pca", perplexity=35, random_state=0).fit_transform(x)
np.save(DATA / "map_xy.npy", xy.astype(np.float32))
print("map", xy.shape)
