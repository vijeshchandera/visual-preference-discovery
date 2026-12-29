"""Put the three sources together into data/catalog.json, keeping only pieces whose picture is on disk and opens,
and write a small copy of every picture to data/thumbs for the web page.

The Met's records are read from data/met_cache (filled by fetch_catalog.py, which may still be running: whatever has
arrived is used).
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_catalog as fc  # noqa: E402

THUMBS = fc.DATA / "thumbs"

# Museum records are loose about what a thing is: "table" finds table knives and "screen" finds painted panels.
# Anything whose title names one of these is left out.
NOT_FURNITURE = re.compile(
    r"\b(knife|knives|forks?|spoons?|flatware|cutlery|tablecloth|table ?carpet|tablet|napkin|carpet|tapestry|book|"
    r"manuscript|letter|plaque|medal|relief|tiles?|fragment|panels?|textile|rug|wallpaper|sidewall|border|hanging|"
    r"button|purse|fan|sword|dagger|helmet|armor|pistol|watch|necklace|brooch|pendant|bracelet|earring|buckle|toy|"
    r"doll|scissors|thimble|figure|model|cartoon|design|drawing|print|painting|portrait|jacket|dress|coat(?! of arms)|robe|gown|"
    r"bedcover|bedspread|coverlet|quilt|valance|curtain|bed hangings?|inventory|album|sheet|bill|document|"
    r"certificate|receipt|catalogue|catalog|advertisement|label)\b", re.I)


def furniture(p: dict) -> bool:
    if NOT_FURNITURE.search(p["title"]):
        return False
    return p["kind"] != "screen" or "screen" in p["title"].lower()


def thumb(piece: dict) -> bool:
    src, dst = fc.IMAGES / f"{piece['id']}.jpg", THUMBS / f"{piece['id']}.jpg"
    try:
        if not dst.exists():
            im = Image.open(src).convert("RGB")
            im.thumbnail((560, 560))
            im.save(dst, "JPEG", quality=82)
        return True
    except Exception:
        return False


def main():
    THUMBS.mkdir(parents=True, exist_ok=True)
    cma_path = fc.DATA / "cma_pieces.json"
    if not cma_path.exists():
        cma_path.write_text(json.dumps(fc.cma_objects(), ensure_ascii=False))
    pieces = json.loads(cma_path.read_text())
    si = fc.DATA / "si_pieces.json"
    if si.exists():
        pieces += json.loads(si.read_text())
    met = [fc.met_object((int(p.stem), "")) for p in sorted(fc.CACHE.glob("*.json"))]
    pieces += [p for p in met if p]
    pieces = [p for p in pieces if furniture(p)]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(fc.download, pieces))
    pieces = [p for p, ok in zip(pieces, got) if ok]
    with ThreadPoolExecutor(6) as pool:
        ok = list(pool.map(thumb, pieces))
    seen, kept = set(), []
    for p, good in zip(pieces, ok):
        if good and p["id"] not in seen:
            seen.add(p["id"])
            kept.append(p)
    (fc.DATA / "catalog.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
    by_kind: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for p in kept:
        by_kind[p["kind"]] = by_kind.get(p["kind"], 0) + 1
        by_source[p["source"]] = by_source.get(p["source"], 0) + 1
    print(f"{len(kept)} pieces", by_kind, by_source)


if __name__ == "__main__":
    main()
