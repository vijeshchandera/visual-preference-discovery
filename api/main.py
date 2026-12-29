"""The demo's API. Everything a visit needs is in memory; every answer is also appended to data/events.jsonl so the
way people use it can be studied afterwards.

  uvicorn api.main:app --port 8000
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engine.engines import ENGINES
from engine.session import SHOWN, Session
from engine.space import DATA, load

app = FastAPI(title="Taste discovery demo")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CATALOG = load()
INDEX = CATALOG.index()
SESSIONS: dict[str, Session] = {}
EVENTS = DATA / "events.jsonl"
MOST_SESSIONS = 500

thumbs = DATA / "thumbs"
app.mount("/images", StaticFiles(directory=str(thumbs if thumbs.exists() else DATA / "images")), name="images")


def log(kind: str, sid: str, **more):
    with EVENTS.open("a") as f:
        f.write(json.dumps({"t": round(time.time(), 3), "kind": kind, "session": sid, **more}) + "\n")


def piece(i: int, **more) -> dict:
    p = CATALOG.pieces[i]
    return {"id": p["id"], "title": p["title"], "kind": p["kind"], "maker": p["maker"], "date": p["date"],
            "place": p["place"], "materials": p["materials"], "source": p["source"], "url": p["url"],
            "image": f"/images/{p['id']}.jpg", **more}


def session(sid: str) -> Session:
    s = SESSIONS.get(sid)
    if not s:
        raise HTTPException(404, "This visit has ended. Start again.")
    return s


def idx(ids: list[str]) -> list[int]:
    try:
        return [INDEX[i] for i in ids]
    except KeyError:
        raise HTTPException(400, "Unknown piece.")


class Start(BaseModel):
    driver: str = "modes"
    space: str = "both"


class Answer(BaseModel):
    mode: str
    shown: list[str]
    chosen: list[str] = []
    skipped: bool = False
    ms: int | None = None


class Change(BaseModel):
    piece: str
    value: float | None = None     # None takes the reaction back


@app.get("/api/about")
def about():
    kinds: dict[str, int] = {}
    for p in CATALOG.pieces:
        kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    return {"pieces": len(CATALOG.pieces), "kinds": kinds, "engines": list(ENGINES),
            "spaces": list(CATALOG.spaces), "clusters": CATALOG.spaces["both"].k}


@app.post("/api/sessions")
def start(body: Start):
    if body.driver not in ENGINES or body.space not in CATALOG.spaces:
        raise HTTPException(400, "Unknown engine or image model.")
    if len(SESSIONS) >= MOST_SESSIONS:                       # the oldest visit makes room
        SESSIONS.pop(min(SESSIONS, key=lambda k: SESSIONS[k].created))
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = Session(CATALOG, body.space, body.driver)
    log("start", sid, driver=body.driver, space=body.space)
    return {"session": sid}


@app.get("/api/sessions/{sid}/next")
def next_(sid: str, mode: str = "swipe"):
    if mode not in SHOWN:
        raise HTTPException(400, "Unknown kind of question.")
    s = session(sid)
    t0 = time.perf_counter()
    ids = s.next(mode)
    return {"mode": mode, "pieces": [piece(i) for i in ids], "ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/api/sessions/{sid}/answers")
def answer(sid: str, body: Answer):
    s = session(sid)
    shown, chosen = idx(body.shown), idx(body.chosen)
    if body.mode not in SHOWN or any(c not in shown for c in chosen):
        raise HTTPException(400, "That answer does not match what was shown.")
    if body.skipped:
        s.skip(shown)
    else:
        s.answer(body.mode, shown, chosen, body.ms)
    log("skip" if body.skipped else "answer", sid, mode=body.mode, shown=body.shown, chosen=body.chosen, ms=body.ms)
    return summary(s)


@app.post("/api/sessions/{sid}/changes")
def change(sid: str, body: Change):
    """From the profile page: take a reaction back, or turn a like into a dislike."""
    s = session(sid)
    (i,) = idx([body.piece])
    if body.value is None:
        s.forget(i)
    else:
        s.set(i, max(-1.0, min(1.0, body.value)))
    log("change", sid, piece=body.piece, value=body.value)
    return summary(s)


def summary(s: Session) -> dict:
    e = s.hybrid
    likes = sum(1 for v in e.signals.values() if v > 0)
    return {"interactions": len([h for h in s.history if h["mode"] != "skip"]), "likes": likes,
            "dislikes": len(e.signals) - likes, "tastes": len(e.modes()), "confidence": s.confidence()}


@app.get("/api/sessions/{sid}/profile")
def profile(sid: str):
    s = session(sid)
    p = s.profile()
    e = s.hybrid
    score = e.scores()
    for t in p["tastes"]:
        t["liked"] = [piece(i) for i in t["liked"]]
        t["alike"] = [piece(i) for i in t["alike"]]
    p["alone"] = [piece(i) for i in p["alone"]]
    space = CATALOG.spaces[s.space]
    # The map: every piece as a dot, with what the hybrid expects of it and what was said about it.
    p["map"] = [[round(float(x), 4), round(float(y), 4), round(float(sc), 3), e.signals.get(i, 0), int(c)]
                for i, ((x, y), sc, c) in enumerate(zip(CATALOG.xy, score, space.clusters))]
    p["judged_pieces"] = [piece(i, value=v) for i, v in sorted(e.signals.items(), key=lambda t: -t[1])]
    return p


@app.get("/api/sessions/{sid}/recommendations")
def recommendations(sid: str, engine: str = "modes", n: int = 24, kind: str | None = None, diversity: float = 0.3):
    s = session(sid)
    if engine not in ENGINES:
        raise HTTPException(400, "Unknown engine.")
    allowed = None
    if kind:
        allowed = np.array([p["kind"] == kind for p in CATALOG.pieces])
    e = s.engines[engine]
    t0 = time.perf_counter()
    ids = e.recommend(max(1, min(n, 60)), max(0.0, min(diversity, 0.9)), allowed) if e.signals else []
    ms = round((time.perf_counter() - t0) * 1000, 1)
    score = e.scores()
    return {"engine": engine, "ms": ms, "pieces": [piece(i, score=round(float(score[i]), 3)) for i in ids]}
