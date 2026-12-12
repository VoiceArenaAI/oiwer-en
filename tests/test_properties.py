"""Properties every lattice scorer must have: the aligner (Lattice objects) and the list search."""

import random

from oiwer_en import Lattice, Slot, search
from oiwer_en.align import score
from oiwer_en.lattice import plain_lattice

V = ["a", "b", "c", "d", "e", "f"]


def lev(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)]


def rnd(rng, lo=0, hi=9):
    return [rng.choice(V) for _ in range(rng.randint(lo, hi))]


def test_single_form_equals_levenshtein():
    rng = random.Random(1)
    for _ in range(600):
        r, h = rnd(rng, 1), rnd(rng)
        res = score(h, plain_lattice(r))
        assert res.errors == lev(r, h), (r, h)
        assert res.n == len(r)
        e, n, ins, dels, subs = search.score(h, [[t] for t in r])
        assert (e, n) == (lev(r, h), len(r)) and ins + dels + subs == e


def _random_lattice(rng):
    slots = []
    for _ in range(rng.randint(1, 6)):
        forms = [tuple(rnd(rng, 1, 3))]
        for _ in range(rng.randint(0, 3)):
            forms.append(tuple(rnd(rng, 0, 3)))
        slots.append(Slot(forms, len(forms[0])))
    return slots


def _as_list(slots):
    return [[" ".join(f) for f in s.forms] for s in slots]


def test_form_order_does_not_change_score():
    rng = random.Random(2)
    for _ in range(300):
        slots = _random_lattice(rng)
        h = rnd(rng)
        a = score(h, Lattice(slots)).errors
        shuffled = [Slot([s.forms[0], *rng.sample(s.forms[1:], len(s.forms) - 1)], s.req) for s in slots]
        assert score(h, Lattice(shuffled)).errors == a
        assert search.score(h, _as_list(shuffled))[0] == search.score(h, _as_list(slots))[0]


def test_adding_a_form_never_adds_errors():
    rng = random.Random(3)
    for _ in range(300):
        slots = _random_lattice(rng)
        h = rnd(rng)
        a = score(h, Lattice(slots)).errors
        b = search.score(h, _as_list(slots))[0]
        k = rng.randrange(len(slots))
        more = [Slot(list(s.forms), s.req) for s in slots]
        more[k].forms.append(tuple(rnd(rng, 0, 3)))
        assert score(h, Lattice(more)).errors <= a
        assert search.score(h, _as_list(more))[0] <= b


def test_unit_weight_aligner_equals_search():
    rng = random.Random(5)
    for _ in range(300):
        slots = _random_lattice(rng)
        h = rnd(rng)
        lat = Lattice(slots, unit_weights=True)
        assert score(h, lat).errors == search.score(h, _as_list(slots))[0]


def test_alignment_cost_equals_score_and_is_deterministic():
    rng = random.Random(4)
    for _ in range(300):
        slots = _random_lattice(rng)
        h = rnd(rng)
        r1 = score(h, Lattice(slots))
        r2 = score(h, Lattice(slots))
        assert sum(o.cost for o in r1.ops) == r1.errors
        assert [(o.op, o.hyp, o.ref) for o in r1.ops] == [(o.op, o.hyp, o.ref) for o in r2.ops]
        assert [o.hyp for o in r1.ops if o.hyp != " "] == h


def test_short_form_carries_full_weight_in_the_aligner():
    lat = Lattice([Slot([("a", "hundred"), ("100",)], 2)])
    assert score([], lat).errors == 2
    assert score(["100"], lat).errors == 0
