"""Build the demo catalogue from two museum open-access programmes (both CC0 for the records used here).

  The Metropolitan Museum of Art   https://metmuseum.github.io/
  The Cleveland Museum of Art      https://openaccess-api.clevelandart.org/

Writes data/catalog.json and data/images/<id>.jpg. Safe to run again: images already on disk are kept.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES = DATA / "images"
CACHE = DATA / "met_cache"
UA = {"User-Agent": "taste-demo/0.1 (furniture preference demo)"}

MET = "https://collectionapi.metmuseum.org/public/collection"
CMA = "https://openaccess-api.clevelandart.org/api/artworks/"

# What to ask the Met for, and how many of each at most. The words are also how a piece gets its "kind".
MET_TERMS = {
    "chair": 320, "armchair": 200, "table": 300, "cabinet": 200, "sofa": 120, "settee": 80, "desk": 150,
    "stool": 120, "bench": 80, "chest": 160, "commode": 100, "bed": 60, "mirror": 150, "lamp": 200,
    "candlestick": 100, "chandelier": 60, "vase": 300, "screen": 80, "clock": 120, "bookcase": 50,
    "sideboard": 60, "cupboard": 80,
}
# Cleveland: its own type names, and how many of each.
CMA_TYPES = {"Furniture and woodwork": 474, "Glass": 300, "Ceramic": 450, "Metalwork": 250, "Lacquer": 120}

KINDS = [  # first match wins; looked for in the object's name and title
    ("seating", r"chair|armchair|sofa|settee|stool|bench|fauteuil|berg[eè]re|daybed|couch|seat"),
    ("table", r"table|desk|console|stand\b|bureau|secretary|writing"),
    ("storage", r"cabinet|chest|commode|cupboard|sideboard|bookcase|wardrobe|armoire|coffer|box|casket|dresser|drawer"),
    ("lighting", r"lamp|candlestick|candelabr|chandelier|sconce|lantern|torch[eè]re"),
    ("mirror", r"mirror|looking glass"),
    ("clock", r"clock"),
    ("screen", r"screen|panel"),
    ("bed", r"\bbed|cradle"),
    ("vessel", r"vase|jar|bowl|ewer|urn|bottle|pitcher|jug|vessel|cup|dish|plate|pot\b|teapot|tureen|goblet"),
]
SKIP = re.compile(r"design for|drawing|print|photograph|fragment|sherd|textile|miniature|model of|dollhouse|"
                  r"trade card|advertis|catalogue|sample|coin|seal\b", re.I)


def get(url: str, tries: int = 4):
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read()
        except Exception as e:  # the museums throttle now and then: wait and ask again
            if n == tries - 1:
                print("  gave up:", url[:90], type(e).__name__, file=sys.stderr)
                return None
            time.sleep(1.5 * (n + 1))


def kind_of(*texts: str) -> str | None:
    text = " ".join(t for t in texts if t).lower()
    for kind, pattern in KINDS:
        if re.search(pattern, text):
            return kind
    return None


def year_of(begin, end, text: str) -> int | None:
    for v in (begin, end):
        if isinstance(v, int) and v != 0:
            return v
    m = re.search(r"(1[0-9]{3}|20[0-2][0-9])", text or "")
    return int(m.group(1)) if m else None


def met_ids() -> dict[int, str]:
    ids: dict[int, str] = {}
    for term, most in MET_TERMS.items():
        got, offset = 0, 0
        while got < most:
            q = urllib.parse.urlencode({"q": term, "hasImages": "true", "isPublicDomain": "true",
                                        "offset": offset, "limit": 100})
            raw = get(f"{MET}/v1.1/search?{q}")
            page = (json.loads(raw).get("objectIDs") or []) if raw else []
            if not page:
                break
            for i in page:
                if i not in ids and got < most:
                    ids[i] = term
                    got += 1
            offset += len(page)
        print(f"  met {term}: {got}")
    return ids


def met_object(item: tuple[int, str]) -> dict | None:
    oid, term = item
    cached = CACHE / f"{oid}.json"          # a record read once is kept, so a second run only asks for what is missing
    if cached.exists():
        o = json.loads(cached.read_text())
    else:
        time.sleep(0.2)
        raw = get(f"{MET}/v1/objects/{oid}")
        if not raw:
            return None
        o = json.loads(raw)
        cached.write_text(json.dumps(o))
    image = o.get("primaryImageSmall")
    if not image or not o.get("isPublicDomain"):
        return None
    name, title = o.get("objectName") or "", o.get("title") or ""
    if SKIP.search(name) or SKIP.search(title) or SKIP.search(o.get("classification") or ""):
        return None
    kind = kind_of(name, title)
    if not kind:
        return None
    return {
        "id": f"met-{oid}", "source": "The Metropolitan Museum of Art", "url": o.get("objectURL"),
        "title": title or name, "kind": kind, "maker": o.get("artistDisplayName") or None,
        "date": o.get("objectDate") or None,
        "year": year_of(o.get("objectBeginDate"), o.get("objectEndDate"), o.get("objectDate")),
        "place": o.get("culture") or o.get("country") or None, "materials": o.get("medium") or None,
        "image_url": image,
    }


def cma_objects() -> list[dict]:
    out = []
    for kind_name, most in CMA_TYPES.items():
        skip = 0
        while skip < most:
            q = urllib.parse.urlencode({"cc0": 1, "has_image": 1, "type": kind_name, "skip": skip,
                                        "limit": min(100, most - skip)})
            raw = get(f"{CMA}?{q}")
            page = json.loads(raw)["data"] if raw else []
            if not page:
                break
            for o in page:
                web = (o.get("images") or {}).get("web") or {}
                title = o.get("title") or ""
                if not web.get("url") or SKIP.search(title):
                    continue
                kind = kind_of(title)
                if not kind:
                    continue
                makers = [c.get("description", "").split(" (")[0] for c in o.get("creators") or []]
                out.append({
                    "id": f"cma-{o['id']}", "source": "The Cleveland Museum of Art", "url": o.get("url"),
                    "title": title, "kind": kind, "maker": ", ".join(m for m in makers if m) or None,
                    "date": o.get("creation_date") or None,
                    "year": year_of(o.get("creation_date_earliest"), o.get("creation_date_latest"),
                                    o.get("creation_date")),
                    "place": ", ".join(o.get("culture") or []) or None, "materials": o.get("technique") or None,
                    "image_url": web["url"],
                })
            skip += len(page)
        print(f"  cma {kind_name}: {sum(1 for x in out)} so far")
    return out


def download(piece: dict) -> bool:
    path = IMAGES / f"{piece['id']}.jpg"
    if path.exists() and path.stat().st_size > 2000:
        return True
    raw = get(piece["image_url"].replace(" ", "%20"))
    if not raw or len(raw) < 2000:
        return False
    path.write_bytes(raw)
    return True


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Cleveland")
    pieces = cma_objects()
    print("The Met: finding")
    ids = met_ids()
    print(f"The Met: reading {len(ids)} records")
    with ThreadPoolExecutor(3) as pool:
        pieces += [p for p in pool.map(met_object, ids.items()) if p]
    seen, unique = set(), []
    for p in pieces:
        if p["id"] not in seen:
            seen.add(p["id"])
            unique.append(p)
    print(f"Downloading {len(unique)} images")
    with ThreadPoolExecutor(4) as pool:
        ok = list(pool.map(download, unique))
    kept = [p for p, good in zip(unique, ok) if good]
    (DATA / "catalog.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
    counts: dict[str, int] = {}
    for p in kept:
        counts[p["kind"]] = counts.get(p["kind"], 0) + 1
    print(f"Kept {len(kept)} pieces:", counts)


if __name__ == "__main__":
    main()
