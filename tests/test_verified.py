"""The verified lattice with a fake LLM (no API call): base lattice from every model output, word by word, majority
vote, the add step for a new model, and the store."""

import json
import re

import pytest

from oiwer_en import SharedLattice, corpus_score, score, to_list
from oiwer_en.verified import (
    AnswerCache,
    add_model_verified,
    build_base,
    estimate,
    parse_forms,
    prompt_templates,
    word_pieces,
)

REFS = {
    "c1": "I am going to be there at nine o'clock, may be later.",
    "c2": "So we went to the we went to the shop.",
    "c3": "We met within the week.",
}
MODELS = {
    "m1": {
        "c1": "I'm gonna be there at 9 o'clock maybe later",
        "c2": "so we went to the shop",
        "c3": "we met with in the week",
    },
    "m2": {
        "c1": "I am going to be their at nine o'clock may be later",
        "c2": "so we went to the we went to the shot",
        "c3": "we met within a week",
    },
}
# (reference span, candidate) -> accept. Anything not listed is rejected.
GOOD = {
    ("i am", "i'm"),
    ("going to", "gonna"),
    ("nine", "9"),
    ("may be", "maybe"),
    ("within", "with in"),
    ("there", "their"),
    ("we went to the", ""),  # a dropped repeat copy
}
SPLIT = {("there", "their")}  # one vote of three rejects: still accepted by majority


class FakeLLM:
    name = "fake/low"

    def __init__(self, base=None, add=None):
        self.base = base or {}
        self.add = add or {}
        self.calls = {"base": 0, "add": 0, "verify": 0}
        self.prompts = []

    def complete(self, prompt, temperature=0.0):
        self.prompts.append(prompt)
        if prompt.startswith("Task: list the other correct"):
            self.calls["base"] += 1
            return json.dumps(self._find(prompt, self.base)), {"input": 1, "output": 1, "cost": 0.001}
        if prompt.startswith("Task: a new speech-recognition"):
            self.calls["add"] += 1
            return json.dumps(self._find(prompt, self.add)), {"input": 1, "output": 1, "cost": 0.001}
        self.calls["verify"] += 1
        out = []
        for m in re.finditer(r"(\d+)\. REFERENCE: .*?>> (.*?) <<.*?\n   WITH CANDIDATE: .*?>> (.*?) <<", prompt):
            i, r, c = m.group(1), m.group(2), m.group(3).replace("(nothing)", "").strip()
            ok = (r, c) in GOOD
            if (r, c) in SPLIT and self.calls["verify"] % 3 == 0:
                ok = False
            out.append({"id": int(i), "verdict": "ACCEPT" if ok else "REJECT", "reason": "test"})
        return json.dumps(out), {"input": 1, "output": 1, "cost": 0.001}

    @staticmethod
    def _find(prompt, table):
        for ref, ans in table.items():
            if f"0: {ref.split()[0].lower()}" in prompt and ref.split()[1].lower() in prompt:
                return ans
        return []


def _clips(models):
    return [(c, REFS[c], {m: MODELS[m][c] for m in models}) for c in REFS]


def _corpus(shared, model):
    return corpus_score(score(MODELS[model][c], shared.lattice(c, REFS[c])) for c in REFS)


def test_word_pieces_split_a_phrase_but_keep_units():
    ref = ["i", "am", "going", "to", "be", "there"]
    # one phrase form over the whole span -> word pieces; going to / gonna stays one unit only if needed later
    assert word_pieces(ref, 0, 6, ["i'm", "gonna", "be", "their"]) == [
        (0, 2, ("i'm",)),
        (2, 3, ("gonna",)),
        (3, 4, ()),
        (5, 6, ("their",)),
    ]
    ref = ["we", "met", "within", "the", "week"]
    assert word_pieces(ref, 2, 3, ["with", "in"]) == [(2, 3, ("with", "in"))]
    # a dropped repeated phrase is one piece, not one per word
    ref = ["so", "we", "went", "to", "the", "we", "went", "to", "the", "shop"]
    assert word_pieces(ref, 4, 9, ["the"]) == [(5, 9, ())]
    # an added word with no reference word under it joins the word before it
    assert word_pieces(["we", "went", "home"], 1, 1, ["uh"]) == [(0, 1, ("we", "uh"))]


def test_base_lattice_from_all_outputs_and_majority_vote(tmp_path):
    shared = SharedLattice("en-US")
    llm = FakeLLM()
    rep = build_base(shared, _clips(["m1", "m2"]), llm, votes=3, cache=AnswerCache(tmp_path / "answers.jsonl"))
    assert llm.calls["base"] == 3  # one base-step request per clip
    assert shared.models == ["m1", "m2"] and shared.method == "verified"
    # m1: i'm, gonna (after round 2: "going to" -> "gonna"), 9, maybe, with in, dropped repeat: all accepted
    assert _corpus(shared, "m1").errors == 0
    # m2: their accepted by majority (2 of 3); shot and "a" for "the" are real errors
    assert _corpus(shared, "m2").errors == 2
    assert rep.joined >= 1 and rep.rejected >= 2
    # every candidate's votes are stored; a rejected one is never sent again
    assert all(v["votes"] == 3 for v in shared.checked.values())
    lst = to_list(shared.lattice("c3", REFS["c3"]))
    assert ["within", "with in"] in lst  # spacing is not an error, the list is word by word


def test_order_of_models_does_not_matter(tmp_path):
    a, b = SharedLattice("en-US"), SharedLattice("en-US")
    build_base(a, _clips(["m1", "m2"]), FakeLLM(), votes=3)
    build_base(b, _clips(["m2", "m1"]), FakeLLM(), votes=3)
    for c in REFS:
        assert to_list(a.lattice(c, REFS[c])) == to_list(b.lattice(c, REFS[c]))


def test_add_model_with_add_step_and_verification(tmp_path):
    shared = SharedLattice("en-US")
    build_base(shared, _clips(["m2"]), FakeLLM(), votes=3)
    llm = FakeLLM(add={"I am": [{"start": 0, "end": 1, "forms": ["I'm"]}]})
    rep = add_model_verified(shared, "m1", [(c, REFS[c], MODELS["m1"][c]) for c in REFS], llm, votes=3)
    assert shared.models == ["m2", "m1"]
    assert llm.calls["add"] == rep.clips == 3
    assert rep.proposed >= 1
    assert _corpus(shared, "m1").errors == 0
    # a model already covered by the lattice costs nothing
    llm2 = FakeLLM()
    rep2 = add_model_verified(shared, "m1-copy", [(c, REFS[c], MODELS["m1"][c]) for c in REFS], llm2, votes=3)
    assert rep2.clips == 0 and sum(llm2.calls.values()) == 0


def test_store_round_trip_and_methods_do_not_mix(tmp_path):
    shared = SharedLattice("en-US")
    build_base(shared, _clips(["m1"]), FakeLLM(), votes=3)
    p = tmp_path / "s.jsonl"
    shared.save(p)
    back = SharedLattice.load(p)
    assert back.method == "verified" and back.checked == shared.checked and back.judge == shared.judge
    for c in REFS:
        assert to_list(back.lattice(c, REFS[c])) == to_list(shared.lattice(c, REFS[c]))
    from oiwer_en import add_model

    with pytest.raises(ValueError, match="verified"):
        add_model(back, "m2", [(c, REFS[c], MODELS["m2"][c]) for c in REFS], judge=None)
    with pytest.raises(ValueError, match="built with"):
        add_model_verified(back, "m2", [], FakeLLM(), votes=5)


def test_resume_sends_nothing_twice(tmp_path):
    cache = tmp_path / "answers.jsonl"
    build_base(SharedLattice("en-US"), _clips(["m1", "m2"]), FakeLLM(), votes=3, cache=AnswerCache(cache))
    llm = FakeLLM()
    build_base(SharedLattice("en-US"), _clips(["m1", "m2"]), llm, votes=3, cache=AnswerCache(cache))
    assert sum(llm.calls.values()) == 0


def test_estimate_and_prompts():
    e = estimate(SharedLattice("en-US"), _clips(["m1", "m2"]), votes=3)
    assert e["requests_propose"] == 3 and e["requests_verify_at_least"] >= 9
    t = prompt_templates("en-US")
    assert "Spacing is never an error" in t["verify"] and "may be/maybe, every day" not in t["verify"]
    assert set(t) == {"base", "add", "verify"}


def test_parse_forms_checks_structure_only():
    ref = ["at", "nine", "o'clock"]
    text = '[{"start": 1, "end": 1, "forms": ["9", "nine"]}, {"start": 5, "end": 6, "forms": ["x"]}, {"bad": 1}]'
    assert parse_forms(text, ref) == [(1, 2, ("9",))]


def test_each_vote_is_its_own_request():
    refs = {"x": "We met within the week."}
    llm = FakeLLM()
    build_base(SharedLattice("en-US"), [("x", refs["x"], {"m": "we met with in the week"})], llm, votes=3)
    assert llm.calls["verify"] == 3  # one candidate: three identical prompts, still three requests


def test_default_is_one_verification_call_per_form():
    seen = []

    class OneCall(FakeLLM):
        def complete(self, prompt, temperature=0.0):
            if "Items:" in prompt:
                seen.append((len(re.findall(r"^\d+\. REFERENCE:", prompt, re.M)), temperature))
            return super().complete(prompt, temperature)

    shared = SharedLattice("en-US")
    rep = build_base(shared, [("x", "We met within the week.", {"m": "we met with in the week"})], OneCall())
    assert seen == [(1, 0.0)]  # one candidate, one call, temperature 0
    assert rep.accepted == 1 and shared.judge.endswith("/x1")
    assert score("we met with in the week", shared.lattice("x", "We met within the week.")).errors == 0
