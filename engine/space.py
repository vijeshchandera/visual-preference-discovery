"""The catalogue as vectors: what every engine reads, built once from the saved embeddings.

A "space" is one way of representing the pieces: CLIP alone, DINOv2 alone, or the two side by side. Each is centred
(the average piece is subtracted, or every museum photograph looks like every other), reduced by PCA and scaled back
to unit length, so a dot product is a cosine.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def pca(x: np.ndarray, dims: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The projected rows, and the mean and components that made them (kept so words can be projected too)."""
    mean = x.mean(0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    comps = vt[:dims]
    return (x - mean) @ comps.T, mean, comps


def kmeans(x: np.ndarray, k: int, seed: int = 0, rounds: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means with k-means++ starts. Returns each row's cluster and the unit-length centres."""
    rng = np.random.default_rng(seed)
    centres = [x[rng.integers(len(x))]]
    for _ in range(k - 1):
        far = 1 - np.max(x @ np.array(centres).T, axis=1)
        centres.append(x[rng.choice(len(x), p=np.maximum(far, 0) ** 2 / np.sum(np.maximum(far, 0) ** 2))])
    c = np.array(centres)
    for _ in range(rounds):
        labels = np.argmax(x @ c.T, axis=1)
        for j in range(k):
            members = x[labels == j]
            if len(members):
                c[j] = members.mean(0)
        c = unit(c)
    return np.argmax(x @ c.T, axis=1), c


@dataclass
class Space:
    name: str
    x: np.ndarray            # (n, d) unit rows
    clusters: np.ndarray     # (n,) which visual cluster each piece is in
    centres: np.ndarray      # (k, d)

    @property
    def n(self) -> int:
        return len(self.x)

    @property
    def k(self) -> int:
        return len(self.centres)


@dataclass
class Catalog:
    pieces: list[dict]
    spaces: dict[str, Space]
    words: list[dict]            # {"group", "word"}
    word_vecs: np.ndarray        # (w, 512) CLIP text, unit
    clip: np.ndarray             # (n, 512) raw CLIP image, unit (for reading words off a taste)
    xy: np.ndarray               # (n, 2) a flat map of the catalogue, for the profile page

    def index(self) -> dict[str, int]:
        return {p["id"]: i for i, p in enumerate(self.pieces)}


def build_space(name: str, raw: np.ndarray, dims: int, k: int) -> Space:
    x, _, _ = pca(raw, dims)
    x = unit(x.astype(np.float32))
    clusters, centres = kmeans(x, k)
    return Space(name, x, clusters, centres.astype(np.float32))


def load(dims: int = 64, k: int = 36) -> Catalog:
    pieces = json.loads((DATA / "catalog.json").read_text())
    clip = np.load(DATA / "emb_clip.npy")
    dino = np.load(DATA / "emb_dino.npy")
    # Side by side: each model centred and reduced on its own first, so neither drowns the other.
    c = unit(pca(clip, dims)[0])
    d = unit(pca(dino, dims)[0])
    both = np.concatenate([c, d], axis=1) / np.sqrt(2)
    spaces = {
        "clip": build_space("clip", clip, dims, k),
        "dino": build_space("dino", dino, dims, k),
        "both": build_space("both", both, dims, k),
    }
    words = json.loads((DATA / "words.json").read_text())
    word_vecs = np.array([w["vec"] for w in words], dtype=np.float32)
    xy_path = DATA / "map_xy.npy"
    xy = np.load(xy_path) if xy_path.exists() else pca(spaces["both"].x, 2)[0]
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    return Catalog(pieces, spaces, [{"group": w["group"], "word": w["word"]} for w in words], word_vecs,
                   clip.astype(np.float32), xy.astype(np.float32))
