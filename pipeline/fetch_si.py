"""Furniture and design objects from Cooper Hewitt, Smithsonian Design Museum, through Smithsonian Open Access
(CC0 media only). The whole museum's records are published as 256 files; they are read once and filtered here.

  https://www.si.edu/openaccess   https://registry.opendata.aws/smithsonian-open-access/

Writes data/si_pieces.json and data/images/si-<id>.jpg.
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_catalog import DATA, IMAGES, SKIP, get, kind_of, year_of  # noqa: E402

BASE = "https://smithsonian-open-access.s3-us-west-2.amazonaws.com/metadata/edan/chndm"
# A record is kept when one of its types is here, and none of its types says it is a picture of a thing.
WANTED = re.compile(r"furniture|lighting|decorative arts|ceramics|glass|metalwork|product design|containers", re.I)
FLAT = re.compile(r"drawing|print|textile|wall covering|wallcovering|poster|book|photograph|embroider|lace|"
                  r"trimming|sampler|tile|jewel|costume|button|matchsafe|birdcage|sketch|album|graphic", re.I)


def texts(freetext: dict, key: str) -> list[str]:
    return [x.get("content", "") for x in freetext.get(key) or []]


def read(n: int) -> list[dict]:
    raw = get(f"{BASE}/{n:02x}.txt")
    out = []
    for line in (raw or b"").splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        c = o.get("content") or {}
        d, idx, ft = c.get("descriptiveNonRepeating") or {}, c.get("indexedStructured") or {}, c.get("freetext") or {}
        types = idx.get("object_type") or []
        joined = " ".join(types)
        if not WANTED.search(joined) or FLAT.search(joined):
            continue
        media = [m for m in (d.get("online_media") or {}).get("media") or []
                 if (m.get("usage") or {}).get("access") == "CC0" and m.get("type") == "Images" and m.get("idsId")]
        title = (d.get("title") or {}).get("content") or ""
        if not media or SKIP.search(title):
            continue
        kind = kind_of(title, " ".join(texts(ft, "objectType")))
        if not kind:
            continue
        date = (texts(ft, "date") or [None])[0]
        decade = next((int(x[:4]) for x in idx.get("date") or [] if x[:4].isdigit()), None)
        makers = [re.sub(r"^[^:]*:\s*", "", x) for x in texts(ft, "name")][:2]
        out.append({
            "id": "si-" + re.sub(r"[^A-Za-z0-9]+", "-", media[0]["idsId"]), "source": "Cooper Hewitt, Smithsonian Design Museum",
            "url": d.get("record_link"), "title": title, "kind": kind, "maker": ", ".join(makers) or None,
            "date": date, "year": year_of(decade, None, date or ""),
            "place": ", ".join(idx.get("place") or [])[:80] or None,
            "materials": (texts(ft, "physicalDescription") or [None])[0],
            "image_url": f"https://ids.si.edu/ids/deliveryService?id={media[0]['idsId']}&max=640",
        })
    return out


def download(piece: dict) -> bool:
    path = IMAGES / f"{piece['id']}.jpg"
    if path.exists() and path.stat().st_size > 2000:
        return True
    raw = get(piece["image_url"])
    if not raw or len(raw) < 2000 or raw[:2] != b"\xff\xd8":
        return False
    path.write_bytes(raw)
    return True


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        pieces = [p for part in pool.map(read, range(256)) for p in part]
    counts: dict[str, int] = {}
    for p in pieces:
        counts[p["kind"]] = counts.get(p["kind"], 0) + 1
    print(f"Found {len(pieces)}:", counts, flush=True)
    # Vessels far outnumber everything else in a design museum: keep them from swamping the furniture.
    keep, vessels = [], 0
    for p in pieces:
        if p["kind"] == "vessel":
            vessels += 1
            if vessels > 500:
                continue
        keep.append(p)
    with ThreadPoolExecutor(6) as pool:
        ok = list(pool.map(download, keep))
    kept = [p for p, good in zip(keep, ok) if good]
    (DATA / "si_pieces.json").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
    print(f"Kept {len(kept)} with images")


if __name__ == "__main__":
    main()
