"""Judge: prompt text, verdict parsing and voting, corrected forms. No API call (a fake client)."""

import hashlib

import pytest

from oiwer_en import GeminiJudge, build_lattice, outcome, prompt_template, regions, score
from oiwer_en.judge import PROMPT_VERSION, _parse, combine, corrected_form, vote_from_response

# The prompts are the rules: any change to their text must be deliberate (new prompt version, new judge name).
PROMPT_SHA256 = {
    "en-US": "cd8783557f0d1c4a03e59b3e84503966e9567008b4106edb87821a2e0da0fe71",
    "en-IN": "1f3783c3fbcda07ebc384f6f625c77c0bbd67130e1d616934e7f61a85939fe5d",
}


@pytest.mark.parametrize("profile", ["en-US", "en-IN"])
def test_prompt_text_is_pinned(profile):
    assert hashlib.sha256(prompt_template(profile).encode()).hexdigest() == PROMPT_SHA256[profile]


def test_profiles_differ_only_where_intended():
    us, ind = prompt_template("en-US"), prompt_template("en-IN")
    assert "US English" in us and "Indian English" in ind
    assert "lakh" in ind and "lakh" not in us
    assert 'A single "a" is the word' in us


def test_judge_names():
    assert PROMPT_VERSION == "j20"
    assert GeminiJudge(profile="en-US", client=object()).name == "gemini-3.6-flash/low/j20-en-US/x1/t0"
    assert GeminiJudge(profile="en-IN", client=object()).name == "gemini-3.6-flash/low/j20.in4-en-IN/x1/t0"
    assert (
        GeminiJudge(profile="en-US", client=object(), votes=2, temperature=None).name
        == "gemini-3.6-flash/low/j20-en-US/x2"
    )
    with pytest.raises(ValueError):
        GeminiJudge(profile="en-GB", client=object())


def test_prompt_shows_the_region_and_context():
    ref, hyp = "we went to the store on monday", "we went to a store on monday"
    (c,) = regions(ref, hyp)
    p = GeminiJudge(client=object()).prompt(c, ref, hyp)
    assert "REFERENCE: we went to >> the << store on monday" in p
    assert "MODEL:     we went to >> a << store on monday" in p
    assert f"Full reference: {ref}" in p


def test_parse_and_votes():
    v = _parse(
        'noise {"verdict": "accept", "category": "number", "scope": "always", "reference_suspect": false, '
        '"corrected": "2", "reason": "digits"}'
    )
    assert v["verdict"] == "ACCEPT" and v["scope"] == "always"
    with pytest.raises(ValueError):
        _parse('{"verdict": "MAYBE"}')
    rej = {**v, "verdict": "REJECT", "corrected": ""}
    assert combine([v, rej])["verdict"] == "REJECT" and combine([v, v])["verdict"] == "ACCEPT"
    assert combine([v, v])["votes"] == ["ACCEPT", "ACCEPT"]
    assert combine([v, {"verdict": "ERROR", "reason": "x"}])["verdict"] == "ERROR"  # a failed vote is never scored


def test_batch_vote_parsing():
    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": '{"verdict": "ACCEPT", "category": "number", "scope": "always", '
                            '"reference_suspect": false, "corrected": "2", "reason": "digits"}'
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 1936, "candidatesTokenCount": 53, "thoughtsTokenCount": 144},
    }
    v = vote_from_response(resp)
    assert v["verdict"] == "ACCEPT" and v["usage"] == {
        "calls": 1,
        "input": 1936,
        "output": 197,
        "thinking": 144,
        "cached": 0,
    }
    assert vote_from_response({"candidates": []})["verdict"] == "ERROR"


class _FakeModels:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def generate_content(self, model, contents, config):
        from types import SimpleNamespace

        self.calls += 1
        return SimpleNamespace(
            text=self.answers.pop(0),
            usage_metadata=SimpleNamespace(
                prompt_token_count=10, candidates_token_count=5, thoughts_token_count=1, cached_content_token_count=0
            ),
        )


def test_one_and_many_with_a_fake_client(monkeypatch):
    from types import SimpleNamespace

    import oiwer_en.judge as J

    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    acc = (
        '{"verdict": "ACCEPT", "category": "number", "scope": "always", "reference_suspect": false, '
        '"corrected": "2", "reason": "r"}'
    )
    rej = acc.replace("ACCEPT", "REJECT")
    fake = SimpleNamespace(models=_FakeModels([acc, rej]))
    j = GeminiJudge(client=fake, workers=1, votes=2)
    (v,) = j.many(["p"])
    assert v["verdict"] == "REJECT" and v["split"] and fake.models.calls == 2
    bad = SimpleNamespace(models=_FakeModels(["not json"] * 2))
    j = GeminiJudge(client=bad, retries=2, workers=1)
    assert j.one("p")["verdict"] == "ERROR" and bad.models.calls == 2


# ---------------------------------------------------------------- corrected forms and outcomes
def test_corrected_form_charges_only_real_errors():
    ref, hyp = "we had one grandma uhhh we had two", "we had one grand uh we had two"
    (c,) = regions(ref, hyp)
    assert c.errors == 2
    rej = {"verdict": "REJECT", "corrected": "grandma uh"}
    form = corrected_form(c, [rej, rej])
    assert form == ("grandma", "uh")
    assert score(hyp, build_lattice(ref, accepted=[(c.tok_start, c.tok_end, form, "corrected")])).errors == 1
    assert corrected_form(c, [rej, {**rej, "corrected": "grandma"}]) is None  # stricter vote charges both: whole region
    assert corrected_form(c, [rej, {**rej, "corrected": "grandma uh uh"}]) == ("grandma", "uh")  # stricter of two valid
    assert (
        corrected_form(c, [{**rej, "corrected": "granddad uh"}] * 2) is None
    )  # change into a non-reference word: ignored
    assert corrected_form(c, [{**rej, "corrected": "grandma uhhh"}] * 2) is None  # no fewer errors


def test_corrected_text_only_changes_into_reference_words():
    ref = "you helped you helped you helped engineer that"
    hyp = "so you- you help- you helped- you helped engineer that"
    (c,) = regions(ref, hyp)
    rej = {"verdict": "REJECT", "corrected": "you- you helped- you helped- you helped"}  # judge also rewrote "help-"
    form = corrected_form(c, [rej, rej])
    assert form == ("you-", "you", "help-", "you", "helped-", "you", "helped")  # only "so" removed


def test_outcome():
    ref, hyp = "we had one grandma uhhh we had two", "we had one grand uh we had 2"
    by = {" ".join(c.ref): c for c in regions(ref, hyp)}
    acc = {"verdict": "ACCEPT", "votes": ["ACCEPT", "ACCEPT"], "vote_details": []}
    rej = {
        "verdict": "REJECT",
        "votes": ["REJECT", "REJECT"],
        "vote_details": [{"verdict": "REJECT", "corrected": "grandma uh"}] * 2,
    }
    two = by["two"]
    assert outcome(two, acc)[:2] == ((two.tok_start, two.tok_end, ("2",)), 0)
    f, charged, _ = outcome(by["grandma uhhh"], rej)
    assert charged == 1 and f[3] == "corrected"
    assert outcome(two, {**acc, "reference_suspect": True})[:2] == (
        (two.tok_start, two.tok_end, ("2",)),
        0,
    )  # ACCEPT counts
    assert outcome(by["grandma uhhh"], {**rej, "reference_suspect": True})[:2] == (
        None,
        2,
    )  # flagged REJECT: as it stands
    assert outcome(two, {"verdict": "ERROR"})[0] is None
    lat = build_lattice(ref, accepted=[f, outcome(two, acc)[0]])
    assert score(hyp, lat).errors == 1


def test_prompt_split_for_the_context_cache():
    from types import SimpleNamespace

    from oiwer_en.judge import build_prompt, split_prompt

    for profile in ("en-US", "en-IN"):
        p = prompt_template(profile)
        a, b = split_prompt(p)
        assert a + b == p and b.startswith("Full reference: ") and "{" not in a.split("Answer with JSON")[0][-50:]
        c = SimpleNamespace(
            left=["x"], ref=["y"], right=["z"], hyp=["w"], hyp_left=["x"], hyp_right=["z"], hyp_shown="", ref_shown=""
        )
        a2, _ = split_prompt(build_prompt(profile, c, "x y z", "x w z"))
        assert a2 == a  # the cached part is the same for every region
    j = GeminiJudge(client=object())
    assert j.cache is False  # no google-genai client: the whole prompt is sent
    r = j.request_json("abc")
    assert r["generationConfig"]["temperature"] == 0.0 and r["contents"][0]["parts"][0]["text"] == "abc"
