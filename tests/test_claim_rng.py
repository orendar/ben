"""The claim check draws from request-local generators, so concurrent requests cannot move it."""

import random

import numpy as np
import pytest

gevent = pytest.importorskip("gevent")

import claim  # noqa: E402


@pytest.fixture(autouse=True)
def no_generators_left_behind():
    yield
    claim.seed_request(None)


def draws():
    py, npr = claim._py_random(), claim._np_random()
    cards = list(range(26))
    a = py.sample(claim._Combinations(list(range(12)), 5), 20)
    gevent.sleep(0)  # yield, as a DD solve does
    b = cards[:]
    npr.shuffle(b)
    gevent.sleep(0)
    return a, b, py.sample(cards, 7)


def request(seed):
    # What gameapi.seed_from_query does
    random.seed(seed)
    np.random.seed(seed)
    claim.seed_request(seed)
    return draws()


def test_request_local_draws_equal_the_global_seeded_ones():
    random.seed(1234)
    np.random.seed(1234)
    expected = draws()
    claim.seed_request(1234)
    assert draws() == expected


def test_no_seed_falls_back_to_the_process_generators():
    claim.seed_request(5)
    claim.seed_request(None)
    assert claim._py_random() is random and claim._np_random() is np.random


def test_interleaved_requests_draw_as_if_alone():
    alone = {seed: gevent.spawn(request, seed).get() for seed in (7, 99)}
    together = [gevent.spawn(request, seed) for seed in (7, 99)]
    gevent.joinall(together)
    assert [g.value for g in together] == [alone[7], alone[99]]
