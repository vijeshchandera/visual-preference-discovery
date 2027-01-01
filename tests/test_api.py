"""The real API on the real catalogue: one whole visit, and the answers it must refuse."""
import pytest
from fastapi.testclient import TestClient

from api import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "EVENTS", tmp_path / "events.jsonl")      # never write to the real log
    monkeypatch.setattr(main, "SESSIONS", {})
    return TestClient(main.app)


def test_a_whole_visit(client):
    sid = client.post("/api/sessions", json={}).json()["session"]
    base = f"/api/sessions/{sid}"
    for mode, size in [("grid", 9), ("pair", 2), ("swipe", 1)]:
        shown = [p["id"] for p in client.get(f"{base}/next", params={"mode": mode}).json()["pieces"]]
        assert len(shown) == size
        done = client.post(f"{base}/answers", json={"mode": mode, "shown": shown, "chosen": shown[:1]})
        assert done.status_code == 200
    assert done.json()["interactions"] == 3
    assert done.json()["likes"] == 3

    for engine in ("rocchio", "lints", "modes"):
        picks = client.get(f"{base}/recommendations", params={"engine": engine, "n": 12}).json()["pieces"]
        assert len({p["id"] for p in picks}) == 12
    image = client.get(picks[0]["image"])
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"

    profile = client.get(f"{base}/profile").json()
    assert len(profile["map"]) == client.get("/api/about").json()["pieces"]

    undone = client.post(f"{base}/changes", json={"piece": shown[0], "value": None})
    assert undone.json()["likes"] == 2


def test_refuses_what_it_was_not_asked(client):
    sid = client.post("/api/sessions", json={}).json()["session"]
    base = f"/api/sessions/{sid}"
    a, b = (p["id"] for p in client.get(f"{base}/next", params={"mode": "pair"}).json()["pieces"])
    assert client.post(f"{base}/answers", json={"mode": "swipe", "shown": [a], "chosen": [b]}).status_code == 400
    assert client.post(f"{base}/answers", json={"mode": "swipe", "shown": ["nope"]}).status_code == 400
    assert client.get(f"{base}/next", params={"mode": "other"}).status_code == 400
    assert client.post("/api/sessions", json={"driver": "other"}).status_code == 400
    assert client.get("/api/sessions/unknown/profile").status_code == 404
