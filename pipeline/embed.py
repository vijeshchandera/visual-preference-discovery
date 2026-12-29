"""Embed every catalogue image once, offline, with two models, and embed the words used to describe a taste.

  CLIP ViT-B/16   image and text in one space: what a piece is and how it would be described
  DINOv2 ViT-B/14 image only, self-supervised: shape, surface and silhouette, with no words involved

Both run through onnxruntime on a CPU. Nothing is embedded when a person is using the demo.
Writes data/emb_clip.npy, data/emb_dino.npy (float32, unit length, rows in catalogue order) and data/words.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Words a designer might use, in opposed or neighbouring groups. They never drive what is shown: they are only read
# back off a learned taste so a person can inspect it.
WORDS = {
    "form": ["curved, flowing lines", "straight, rectilinear lines", "slender and delicate", "heavy and massive",
             "sculptural", "symmetrical", "geometric", "organic shapes"],
    "surface": ["richly ornamented", "plain and unadorned", "carved decoration", "painted decoration",
                "inlaid decoration", "gilded", "glossy lacquered", "matte and raw", "upholstered"],
    "material": ["dark wood", "pale wood", "metal", "brass or bronze", "glass", "ceramic", "stone or marble",
                 "woven cane or rattan", "leather", "textile"],
    "mood": ["minimal", "opulent", "rustic", "refined", "playful", "austere", "warm", "cool"],
    "colour": ["black", "white", "red", "blue and white", "green", "gold", "natural brown", "colourful"],
}


def session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def pixels(path: Path, mean, std, size: int = 224) -> np.ndarray:
    """Resize the short side to `size`, crop the centre, normalise. Museum photographs are of one centred object,
    so a centre crop loses little; a pale background is kept as it is."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    a = np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.float32) / 255.0
    return ((a - np.array(mean, np.float32)) / np.array(std, np.float32)).transpose(2, 0, 1)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def embed_images(sess, paths, mean, std, pick, batch: int = 16) -> np.ndarray:
    name = sess.get_inputs()[0].name
    out, t0 = [], time.time()
    for i in range(0, len(paths), batch):
        x = np.stack([pixels(p, mean, std) for p in paths[i:i + batch]])
        out.append(pick(sess.run(None, {name: x})))
        if (i // batch) % 10 == 0:
            done = i + batch
            print(f"  {min(done, len(paths))}/{len(paths)}  {(time.time() - t0) / max(done, 1):.2f}s an image", flush=True)
    return unit(np.concatenate(out).astype(np.float32))


def keep_and_add(name: str, catalog: list[dict], embed) -> None:
    """Embed only the pieces that were not embedded on an earlier run, and save all rows in catalogue order."""
    out, ids_path = DATA / f"emb_{name}.npy", DATA / f"emb_{name}.ids.json"
    old: dict[str, np.ndarray] = {}
    if out.exists() and ids_path.exists():
        old = dict(zip(json.loads(ids_path.read_text()), np.load(out)))
    new = [p for p in catalog if p["id"] not in old]
    print(f"  {len(catalog) - len(new)} kept, {len(new)} to embed", flush=True)
    if new:
        vecs = embed([DATA / "images" / f"{p['id']}.jpg" for p in new])
        old.update({p["id"]: v for p, v in zip(new, vecs)})
    np.save(out, np.stack([old[p["id"]] for p in catalog]).astype(np.float32))
    ids_path.write_text(json.dumps([p["id"] for p in catalog]))


def by_name(sess, wanted: str):
    names = [o.name for o in sess.get_outputs()]
    idx = names.index(wanted)
    return lambda outs: outs[idx]


def main():
    catalog = json.loads((DATA / "catalog.json").read_text())
    only = sys.argv[1] if len(sys.argv) > 1 else "all"

    if only in ("all", "clip"):
        print("CLIP images")
        s = session(MODELS / "clip_vision.onnx")
        keep_and_add("clip", catalog, lambda ps: embed_images(s, ps, CLIP_MEAN, CLIP_STD, by_name(s, "image_embeds")))

        print("CLIP words")
        tok = Tokenizer.from_file(str(MODELS / "clip_tokenizer.json")).compile()
        s = session(MODELS / "clip_text.onnx")
        flat = [(group, w) for group, ws in WORDS.items() for w in ws]
        ids = np.zeros((len(flat), 77), dtype=np.int64)
        mask = np.zeros_like(ids)
        for r, (_, w) in enumerate(flat):
            t = list(tok.encode(f"a photo of furniture that is {w}", padding=None).ids)[:77]
            ids[r, :len(t)] = t
            ids[r, len(t):] = 49407  # CLIP pads with its end-of-text token
            mask[r, :len(t)] = 1
        feeds = {i.name: (ids if "input_ids" in i.name else mask) for i in s.get_inputs()}
        vecs = unit(by_name(s, "text_embeds")(s.run(None, feeds)).astype(np.float32))
        (DATA / "words.json").write_text(json.dumps(
            [{"group": g, "word": w, "vec": [round(float(v), 5) for v in vec]} for (g, w), vec in zip(flat, vecs)]))

    if only in ("all", "dino"):
        print("DINOv2 images")
        s = session(MODELS / "dinov2.onnx")
        # The model returns one vector per patch and one for the whole picture (the first): that one is kept.
        keep_and_add("dino", catalog, lambda ps: embed_images(s, ps, IMNET_MEAN, IMNET_STD, lambda outs: outs[0][:, 0, :]))


if __name__ == "__main__":
    main()
