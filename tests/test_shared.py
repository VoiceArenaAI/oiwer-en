"""The shared lattice and adding models with a fake judge (no API call)."""

import json

import pytest

from oiwer_en import GeminiJudge, SharedLattice, VoteCache, add_model, corpus_score, plan_model, score
from oiwer_en.normalize import normalize

CLIPS = {
    "c1": "Um, I am gonna be there at nine o'clock, all right?",
    "c2": "We had one grandma uhhh we had two.",
    "c3": "So I I went home.",
}
MODELS = {
    "m1": {
        "c1": "I'm gonna be there at 9 o'clock alright",
        "c2": "we had one grand uh we had 2",
        "c3": "so I went home",
    },
    "m2": {
        "c1": "I'm gonna be there at 9 o'clock all right",
        "c2": "we had one grandma we had 2",
        "c3": "so I went home",
    },
}
# what a careful judge would say: the region's reference words -> accepted model words, or a corrected text
ACCEPT = {
    ("um", "i", "am"): ["i'm"],
    ("nine", "o'clock"): ["9 o'clock"],
    ("all", "right"): ["alright"],
    ("two",): ["2"],
    ("i", "i"): ["i"],
    ("uhhh",): [""],
}


def _verdict(prompt: str) -> str:
    ref = prompt.split("REFERENCE: ")[1].split(">> ")[1].split(" <<")[0]
    hyp = prompt.split("MODEL:     ")[1].split(">> ")[1].split(" <<")[0]
    ok = (hyp if hyp != "(nothing)" else "") in ACCEPT.get(tuple(ref.split()), [])
    corrected = "grandma uh" if ref == "grandma uhhh" and hyp == "grand uh" else hyp
    return json.dumps(
        {
            "verdict": "ACCEPT" if ok else "REJECT",
            "category": "other",
            "scope": "context",
            "reference_suspect": False,
            "corrected": corrected,
            "reason": "test",
        }
    )


class FakeJudge(GeminiJudge):
    def __init__(self, **kw):
        super().__init__(client=object(), workers=2, **kw)
        self.sent = []

    def one(self, prompt):
        self.sent.append(prompt)
        from oiwer_en.judge import _parse

        return _parse(_verdict(prompt))


def clips(model):
    return [(c, CLIPS[c], MODELS[model][c]) for c in CLIPS]


def test_add_models_in_order_and_rescore(tmp_path):
    shared = SharedLattice("en-US")
    j = FakeJudge()
    r1 = add_model(shared, "m1", clips("m1"), j)
    assert r1.judged > 0 and r1.covered == 0 and r1.requests == r1.judged  # 1 call per region
    assert shared.judge == "gemini-3.6-flash/low/j20-en-US/x1/t0" and shared.models == ["m1"]
    before = {m: corpus_score(score(h, shared.lattice(c, r)) for c, r, h in clips(m)) for m in ("m1",)}
    j2 = FakeJudge()
    r2 = add_model(shared, "m2", clips("m2"), j2)
    assert r2.covered >= 2  # "i'm", "9 o'clock", "2", "i" were accepted for m1
    sent_regions = {p.split("MODEL:     ")[1].split("\n")[0] for p in j2.sent}
    assert not any(">> i'm <<" in s or ">> 9 o'clock <<" in s for s in sent_regions)
    after = corpus_score(score(h, shared.lattice(c, r)) for c, r, h in clips("m1"))
    assert after.errors <= before["m1"].errors  # the lattice only grows
    s = score(MODELS["m1"]["c2"], shared.lattice("c2", CLIPS["c2"]))
    assert s.errors == 1  # corrected form: only "grand" is charged

    p = tmp_path / "shared.jsonl"
    shared.save(p)
    again = SharedLattice.load(p)
    assert again.models == ["m1", "m2"] and again.judge == shared.judge and again.n_forms == shared.n_forms
    for c, r in CLIPS.items():
        assert again.lattice(c, r).spans == shared.lattice(c, r).spans


def test_add_model_guards():
    shared = SharedLattice("en-US")
    add_model(shared, "m1", clips("m1"), FakeJudge())
    with pytest.raises(ValueError):
        add_model(shared, "m1", clips("m1"), FakeJudge())  # already added
    with pytest.raises(ValueError):
        add_model(shared, "m2", clips("m2"), FakeJudge(votes=3))  # another judge setting
    with pytest.raises(ValueError):
        SharedLattice("en-GB")


def test_failed_votes_add_nothing_and_cache_resumes(tmp_path):
    class Flaky(FakeJudge):
        fail = True

        def one(self, prompt):
            if self.fail:
                self.sent.append(prompt)
                return {"verdict": "ERROR", "reason": "down"}
            return super().one(prompt)

    shared = SharedLattice("en-US")
    cache = VoteCache(tmp_path / "votes.jsonl")
    j = Flaky()
    with pytest.raises(RuntimeError):
        add_model(shared, "m1", clips("m1"), j, cache, retry_rounds=1)
    assert shared.n_forms == 0 and shared.models == []
    j.fail = False
    add_model(shared, "m1", clips("m1"), j, VoteCache(tmp_path / "votes.jsonl"))
    n = len(j.sent)
    shared2 = SharedLattice("en-US")
    add_model(shared2, "m1", clips("m1"), j, VoteCache(tmp_path / "votes.jsonl"))
    assert len(j.sent) == n  # every vote came from the cache
    assert shared2.n_forms == shared.n_forms


def test_plan_counts_without_judging():
    shared = SharedLattice("en-US")
    cov, reused, todo = plan_model(shared, clips("m1"))
    assert cov == [] and reused == [] and len(todo) >= 4
    assert all(normalize(h) is not None for _, _, h, _ in todo)


def test_rejected_regions_are_reused_not_judged_again(tmp_path):
    shared = SharedLattice("en-US")
    add_model(shared, "m1", clips("m1"), FakeJudge())
    assert shared.rejected  # "grand uh" for "grandma uhhh" was rejected
    j = FakeJudge()
    r = add_model(shared, "m3", clips("m1"), j)  # the same words as m1 everywhere
    assert r.judged == 0 and j.sent == [] and r.reused == len(shared.rejected) and r.reused + r.covered == r.regions
    s = score(MODELS["m1"]["c2"], shared.lattice("c2", CLIPS["c2"]))
    assert s.errors == 1  # the reused REJECT keeps its corrected form: only "grand"
    p = tmp_path / "s.jsonl"
    shared.save(p)
    again = SharedLattice.load(p)
    assert again.rejected == shared.rejected
    j2 = FakeJudge()
    assert add_model(again, "m4", clips("m1"), j2).judged == 0 and j2.sent == []
    j3 = FakeJudge()
    assert add_model(SharedLattice.load(p), "m5", clips("m1"), j3, reuse_rejected=False).judged > 0


def test_loads_lattices_saved_under_the_old_package_name(tmp_path):
    p = tmp_path / "old.jsonl"
    header = {
        "type": "header",
        "format": "voi-oiwer-en/shared-lattice/2",
        "profile": "en-IN",
        "judge": "j",
        "models": ["m"],
    }
    form = {"type": "form", "clip": "c1", "tok": [0, 1], "form": ["uh"], "cls": "accepted", "source": "m"}
    p.write_text("\n".join(json.dumps(x) for x in (header, form)) + "\n")
    s = SharedLattice.load(p)
    assert (s.profile, s.models, s.accepted("c1")) == ("en-IN", ["m"], [(0, 1, ("uh",))])
    s.save(p)
    assert json.loads(p.read_text().splitlines()[0])["format"] == "oiwer-en/shared-lattice/3"
