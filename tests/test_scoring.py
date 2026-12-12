"""Scoring: normaliser, base lattice, judge forms, list search, regions."""

from oiwer_en import build_lattice, from_list, normalize, plain_wer, regions, score, to_list
from oiwer_en import search as S
from oiwer_en.align import score as align


def err(hyp, ref, accepted=None, profile="en-US"):
    return score(hyp, build_lattice(ref, profile, accepted=accepted)).errors


# ---------------------------------------------------------------- the worked example of the README
REF = "Um, so- so we're leaving at two thirty, all right?"
EXAMPLE = [
    ["um so- so", "so- so", "so"],
    ["we're", "we are"],
    ["leaving"],
    ["at"],
    ["two thirty", "2:30"],
    ["all right", "alright"],
]


def test_worked_example():
    assert normalize(REF) == ["um", "so-", "so", "we're", "leaving", "at", "two", "thirty", "all", "right"]
    s = score("So we are leaving at 2:30, alright?", EXAMPLE)
    assert (s.errors, s.n) == (0, 7) and s.oiwer == 0.0
    s = score("So we're leaving at 3:30, alright?", EXAMPLE)
    assert (s.errors, s.n, s.subs) == (1, 6, 1)
    s = score("So we're leaving at 2:30 tonight, alright?", EXAMPLE)
    assert (s.errors, s.n, s.ins) == (1, 6, 1)
    assert score("So- so we're leaving at two thirty, all right?", EXAMPLE).n == 9
    assert plain_wer("So we are leaving at 2:30, alright?", REF).errors == 8


def test_hand_written_list_is_normalised():
    assert from_list([["Two Thirty", "2:30"], ["ok."]]) == [["two thirty", "2:30"], ["ok"]]
    assert score("TWO THIRTY, ok", [["Two thirty"], ["ok."]]).errors == 0
    assert score("two thirty ok", [["Two thirty"], ["ok."]], normalize_lattice=False).errors == 2


# ---------------------------------------------------------------- base lattice: no rules
def test_no_rules_every_difference_is_an_error_until_judged():
    assert err("I think", "um I think") == 1  # fillers too: the judge decides
    assert err("2024", "twenty twenty four") == 3
    assert err("my favorite color", "my favourite colour") == 2
    assert err("क्या यार", "kya yaar", profile="en-IN") == 2
    assert err("um I think", "I think") == 1


def test_normaliser_only_formats():
    assert err("okay so what happened", "Okay. So, what happened?") == 0
    assert err("hello there", "<|speaker:0|> [00:01] hello (laughs) there") == 0
    assert err("it's a well-known fact", "it’s a well–known fact") == 0
    assert normalize("Uh-huh, uh-uh") == ["uh-huh", "uh-uh"]  # kept as written, never split into "uh"
    assert normalize("b-both") == ["b-", "both"]  # stutter inside a hyphenated word
    assert normalize("I dont know, cant say") == ["i", "don't", "know", "can't", "say"]
    assert normalize("its well") == ["its", "well"]  # real words: not restored
    assert normalize("₹ 1,00,000 and 10 %") == ["₹100000", "and", "10%"]
    assert normalize("क्या हुआ") == ["क्या", "हुआ"]


def test_base_lattice_is_the_reference_words():
    lat = build_lattice("um I I think so")
    assert lat.n_canonical == 5
    assert to_list(lat) == [["um"], ["i"], ["i"], ["think"], ["so"]]


def test_judge_forms_apply_only_where_accepted():
    assert err("I think", "um I think", accepted=[(0, 1, ())]) == 0  # judge accepted dropping "um"
    assert err("2024", "twenty twenty four", accepted=[(0, 3, ("2024",))]) == 0
    assert err("I think", "um I think", accepted=[(1, 2, ("eye",))]) == 1  # a form elsewhere changes nothing


def test_n_is_the_reference_words_on_the_chosen_path():
    lat = build_lattice("in twenty twenty four", accepted=[(1, 4, ("2024",))])
    assert to_list(lat) == [["in"], ["twenty twenty four", "2024"]]
    s = score("in 2024", lat)
    assert (s.errors, s.n) == (0, 2)
    s = score("in 20", lat)  # every word of every form costs 1
    assert (s.errors, s.n, s.subs) == (1, 2, 1)
    s = score("in twenty twenty four", lat)
    assert (s.errors, s.n) == (0, 4)


def test_empty_form_joins_a_neighbour_slot():
    lat = build_lattice("um I think", accepted=[(0, 1, ())])
    assert to_list(lat) == [["um i", "i"], ["think"]]
    assert score("I think", lat).n == 2 and score("um I think", lat).n == 3


def test_dash_is_not_punctuation():
    assert err("grandpa- granddads", "grandpa granddads") == 1  # a difference: the judge decides
    assert err("so- that was it", "so that was it") == 1
    assert err("i wa- wanted", "i wa- wanted") == 0  # same text, dash included
    (c,) = regions("my grandpa granddads", "my grandpa- granddads")
    assert c.hyp == ("grandpa-",) and c.ref == ("grandpa",)  # the judge sees the dash


def test_plain_wer():
    s = plain_wer("I am gonna be there", "I'm going to be there.")
    assert (s.errors, s.n) == (3, 5)


# ---------------------------------------------------------------- regions
def test_repeat_runs_judged_together():
    assert [(c.ref, c.hyp) for c in regions("so i i went home", "so went home")] == [(("i", "i"), ())]
    assert [(c.ref, c.hyp) for c in regions("so i i went home", "so i went home")] == [(("i", "i"), ("i",))]
    # accepting "i" for "i i" never frees the word itself
    assert err("so went home", "so i i went home", accepted=[(1, 3, ("i",))]) == 1


def test_extra_word_between_regions_belongs_to_one():
    cs = regions("you know ran out ran out fast", "you know we ran out we ran out fast")
    assert sum(c.hyp.count("we") for c in cs) == 2  # each "we" in exactly one region


def test_regions_covered_by_a_shared_lattice():
    ref = "all right let me see you you there"
    (c,) = regions(ref, "alright let me see you you there", build_lattice(ref))
    assert c.covered is False  # nothing accepted yet: judge it
    shared = build_lattice(ref, accepted=[(0, 2, ("alright",))])  # another model's ACCEPT
    (c,) = regions(ref, "alright let me see you you there", shared)
    assert c.covered is True  # same words: no judge call
    (d,) = regions(ref, "allright let me see you you there", shared)
    assert d.covered is False  # different words: judged
    (e,) = regions(ref, "all right- let me see you you there", build_lattice(ref, accepted=[(1, 2, ("right",))]))
    assert e.covered is False  # the dash counts


# ---------------------------------------------------------------- the list search
def test_search_hindi_self_test():
    for hyp, L, want in [
        ("हाँ हाँ टीम", [["हाँ", "हाँ हाँ"], ["टीम"]], 0),
        ("हाँ टीम", [["हाँ हाँ", "हाँ"], ["टीम"]], 0),
        ("मैंने अ अ उत्तीर्ण", [["मैंने", "मैंने अ", "मैंने अ अ"], ["उत्तीर्ण"]], 0),
        ("वो कर कर के", [["वो"], ["कर", "कर कर"], ["के"]], 0),
        ("मैं घर गया", [["मैं"], ["घर"], ["गया"]], 0),
        ("हम्म मैं घर गया", [["मैं"], ["घर"], ["गया"]], 1),
        ("वो करकर के आया", [["वो"], ["कर"], ["कर"], ["के"], ["आया"]], 2),
    ]:
        assert S.score(hyp.split(), L)[0] == want, hyp
    assert S.score(["right", "good"], [["right um um", "right"], ["good"]])[:2] == (0, 2)  # N = words on the path
    assert S.score(["i-", "went"], [["i"], ["went"]])[0] == 1  # exact, dash included
    assert S.score(["the", "cat", "sat"], [["the"], ["cat"]])[:2] == (1, 2)  # one insertion
    assert S.score([], [["a b"], ["c"]]) == (3, 3, 0, 3, 0)


def test_lattice_list_writes_every_path():  # overlapping judge forms combine
    ref = "those american i i i would lo i am really good"
    lat = build_lattice(ref, accepted=[(0, 1, ("mm-hmm", "those")), (2, 5, ("i", "i")), (7, 9, ("i'm",))])
    assert score("mm-hmm those american i i would lo i'm really good", lat).errors == 0


def test_aligner_with_unit_weights_matches_search():
    lat = build_lattice("so i am here", accepted=[(1, 3, ("i'm",))])
    hyp = normalize("so here")  # "I am" left out; "I'm" accepted
    assert align(hyp, lat).errors == 2  # aligner default: a short form weighs its words
    lat.unit_weights = True
    assert align(hyp, lat).errors == S.score(hyp, to_list(lat))[0] == 1
