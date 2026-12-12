import random

from oiwer_en import CharScore, build_lattice, corpus_cer, oicer
from oiwer_en.cer import aligned_reference, char_distance

LATTICE = [["so"], ["we're", "we are"], ["leaving"], ["at"], ["two thirty", "2:30"]]


def _levenshtein(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def test_accepted_forms_cost_no_characters():
    assert oicer("So we're leaving at 2:30", LATTICE) == CharScore(0, len("so we're leaving at 2:30"))
    assert oicer("So we are leaving at two thirty", LATTICE).oicer == 0.0


def test_characters_are_counted_against_the_aligned_path():
    # aligned reference "so we are leaving at 2:30"; one character differs (2 -> 3)
    s = oicer("So we are leaving at 3:30", LATTICE)
    assert (s.errors, s.chars) == (1, len("so we are leaving at 2:30"))


def test_reference_string_and_built_lattice_agree():
    ref, hyp = "We are meeting their team on Monday.", "We're meeting there team in Monday"
    assert oicer(hyp, ref) == oicer(hyp, build_lattice(ref))
    path, text = "we are meeting their team on monday", "we're meeting there team in monday"
    assert oicer(hyp, ref).errors == _levenshtein(path, text)


def test_lattice_is_left_unchanged():
    lat = build_lattice("We are meeting their team.")
    oicer("We're meeting the team", lat)
    assert lat.unit_weights is False


def test_aligned_reference_is_the_path_words():
    lat = build_lattice("Two cats sat.", accepted=[(0, 1, ("2",))])
    assert aligned_reference(["2", "cats", "sat"], lat) == "2 cats sat"


def test_corpus_cer_pools_characters():
    c = corpus_cer([CharScore(1, 10), CharScore(0, 30)])
    assert (c.errors, c.chars, c.oicer) == (1, 40, 2.5)
    assert CharScore(0, 0).oicer == 0.0


def test_char_distance_is_levenshtein():
    rng = random.Random(7)
    for _ in range(300):
        a = "".join(rng.choice("ab c") for _ in range(rng.randint(0, 12)))
        b = "".join(rng.choice("ab c") for _ in range(rng.randint(0, 12)))
        assert char_distance(a, b) == _levenshtein(a, b)
