import numpy as np
import pytest

from engine.engines import ENGINES, Modes, Rocchio


def looks(space, ids):
    return [int(space.clusters[i]) for i in ids]


@pytest.mark.parametrize("name", ENGINES)
def test_learns_a_single_taste(space, name):
    e = ENGINES[name](space, seed=1)
    for i in (0, 1, 2):
        e.observe(i, 1)
    for i in (30, 60, 90):
        e.observe(i, -1)
    assert looks(space, e.recommend(10, diversity=0)) == [0] * 10


@pytest.mark.parametrize("name", ENGINES)
def test_never_recommends_a_judged_piece(space, name):
    e = ENGINES[name](space, seed=1)
    judged = {0: 1, 1: 1, 2: -1, 40: 1}
    for i, v in judged.items():
        e.observe(i, v)
    picks = e.recommend(20)
    assert len(set(picks)) == 20
    assert not set(picks) & set(judged)


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("n", [1, 2, 9])
def test_pick_shows_distinct_unseen_pieces(space, name, n):
    e = ENGINES[name](space, seed=1)
    e.observe(0, 1)
    e.show(range(1, 25))
    picks = e.pick(n)
    assert len(set(picks)) == len(picks) > 0
    assert not set(picks) & e.seen


@pytest.mark.parametrize("name", ENGINES)
def test_taking_a_reaction_back_undoes_it(space, name):
    e = ENGINES[name](space, seed=1)
    e.observe(0, 1)
    before = e.scores().copy()
    e.observe(65, 1)
    assert not np.allclose(e.scores(), before)
    e.forget(65)
    assert np.allclose(e.scores(), before)


@pytest.mark.parametrize("name", ENGINES)
def test_recommendations_respect_the_filter(space, name):
    e = ENGINES[name](space, seed=1)
    e.observe(0, 1)
    allowed = space.clusters == 3
    assert set(looks(space, e.recommend(5, allowed=allowed))) == {3}


def test_hybrid_keeps_the_smaller_of_two_tastes(space):
    """The reason the hybrid is the default: three likes of one look must not crowd out two of another."""
    e = Modes(space, seed=1)
    for i in (0, 1, 2, 60, 61):
        e.observe(i, 1)
    assert [len(g["members"]) for g in e.modes()] == [3, 2]
    found = looks(space, e.recommend(10))
    assert set(found) == {0, 2}
    assert found.count(2) >= 3


def test_one_vector_loses_the_smaller_taste(space):
    """The limit the README describes: with one vector, the look liked three times crowds out the look liked once."""
    e = Rocchio(space, seed=1)
    for i in (0, 1, 2, 60):
        e.observe(i, 1)
    assert set(looks(space, e.recommend(10, diversity=0))) == {0}


def test_a_lone_like_is_not_yet_a_taste(space):
    e = Modes(space, seed=1)
    for i in (0, 1, 60):
        e.observe(i, 1)
    assert [g["members"] for g in e.modes()] == [[0, 1]]


def test_hybrid_shows_every_look_before_repeating(space):
    e = Modes(space, seed=1)
    shown = []
    for _ in range(3):
        ids = e.pick(2)
        e.show(ids)
        shown += ids
    assert sorted(looks(space, shown)) == [0, 1, 2, 3, 4, 5]
