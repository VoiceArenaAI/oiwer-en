"""LLM judge for lattice inclusion. A form other than the reference words enters the lattice only through a verdict
of this judge: ACCEPT (the model words join the lattice) or REJECT with a "corrected" text (only the region's real
errors are charged).

Default judge: gemini-3.6-flash, thinking level "low", 1 call per region at temperature 0, the fixed rules part of the
prompt held in a Gemini context cache.
Prompt version j20 (en-US) and j20.in4 (en-IN). The API key comes from the `api_key` argument or the GEMINI_API_KEY /
GOOGLE_API_KEY environment variable. Needs `pip install "oiwer-en[judge]"` (google-genai); the scorer never calls
an LLM.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

PROMPT_VERSION = "j20"
MODEL = "gemini-3.6-flash"
THINKING = "low"
VOTES = 1  # one call per region
TEMPERATURE = 0.0  # as repeatable as the model allows
CACHE_MARK = "\nFull reference: "  # the prompt before this line (the rules) is the same in every request of a profile

# Profile-only prompt text: the rules in PROFILE_TEXT[p]["extra_a/b/c"] (end of parts A, B, C) change only that
# profile's prompt; PROFILE_VERSION[p] is added to that profile's judge name.
PROFILE_VERSION = {"en-US": "", "en-IN": ".in4"}

PROFILE_TEXT = {
    "en-US": {
        "variety": "US English",
        "script": "- a name or loanword in any standard Latin-script spelling. A word in a non-Latin script (e.g. Devanagari, Bengali) is REJECT.",
        "extra_a": "",
        "extra_b": "",
        "extra_c": "",
        "a_rule": 'A single "a" is the word\n  "a", never a hesitation',
    },
    "en-IN": {
        "variety": "Indian English (speakers often mix in Hindi and other Indian-language words)",
        "script": (
            "- a Hindi or other Indian-language word written in its own script or in any usual romanised spelling, and any\n"
            "  usual romanised spelling of the same Indian name, place, festival or dish (e.g. yaar/yar/यार, accha/acha).\n"
            "  An ENGLISH word written in a non-Latin script is REJECT."
        ),
        "extra_a": (
            "\n- Indian numbers and amounts: lakh/lac and crore in words or digits (e.g. 1,00,000 or 100000 = one lakh,"
            "\n  2,00,00,000 = two crore), rupees written as ₹, Rs, Rs. or INR, and digits said with double or triple"
            '\n  (e.g. 55 = "double five", 777 = "triple seven");'
            "\n- ya and yah are usual spellings of yeah (ya can also be you: decide from the sentence);"
            "\n- a misspelling of an English word (letters left out, doubled or swapped, e.g. definately, recieve, writting)"
            "\n  is not a spelling variant even though it sounds the same: REJECT. The usual romanised spellings of"
            "\n  Indian-language words and names above are not misspellings;"
        ),
        "extra_b": (
            "\n- The copies of a repeated word or phrase may be written in different accepted forms of the same words (part A),"
            '\n  e.g. "I\'m I am going" or "don\'t do not" are two copies; leaving one copy out is part B repetition.'
            '\n- In "corrected", put back only what this part requires: one copy of a repeated word or phrase, and no'
            "\n  hesitation sounds, laughter or cut-off pieces."
        ),
        "extra_c": (
            '\n- a reference "an" is always the word an (the a/aa/ah rule of part B is only for those three spellings): a model'
            '\n  "a" for it is a different word form, whatever the next word is.'
        ),
        "a_rule": (
            'In these Indian English references the sound "a", "aa" or "ah" is written\n'
            '  both for a hesitation and for the article "a": decide from the sentence. Where an article fits (before\n'
            '  the noun or adjective of a noun phrase, e.g. "ah person", "a funny incident"), it is the article and the\n'
            '  model\'s "a" or "an" there is the same word (a or an, whichever the next word takes); where no article\n'
            '  fits (e.g. before a verb, a pronoun, a question word, another article or a plural noun: "have to a speak",\n'
            '  "just like a how do you feel"), it is a hesitation sound. The same holds for an "a" the model writes: where\n'
            '  no article fits (e.g. "we have a good opportunities"), it is a hesitation sound'
        ),
    },
}

PROMPT = """You decide whether a speech-recognition output can be counted as correct for ONE region of a transcript of {variety}.
The REFERENCE is a careful human transcript of the audio and is taken as what was said. Both texts were only
lowercased, stripped of punctuation and markup, and split into words; no word was changed or removed. Every difference
is shown to you: you decide each one.

The one rule: ACCEPT only if the MODEL words in the region are the same spoken words as the REFERENCE words, written in
another accepted form, or differ only in non-word sounds and disfluencies as defined in part B. Everything else is
REJECT. The kinds below are general; the examples after "e.g." only illustrate them and are not a complete list. Apply
the same reasoning to every word, not only to the words named here.

A. Same spoken words, different written form - ACCEPT:
- a spelling variant of the same word: US/UK, a standard alternative spelling, an accepted informal spelling
  (e.g. colour/color, okay/ok, yeah/yea, u/you, gud/good). A spelling that is itself a different dictionary word is
  judged as that word (see words that sound the same, below), and a single letter is not a spelling of a longer word
  other than such informal forms (e.g. o is not oh); oh, ohh, ooh and oooh are spellings of the one word "oh" (a word:
  leaving it out is still a missing word);
- a number, date, time, amount, percentage or unit in digits/symbols or in words, when it reads aloud as exactly the
  reference words (e.g. twenty twenty four/2024, ten percent/10%, three thirty/3:30). Digits may also be read one by
  one, and a leading zero left unsaid, when that is how the speaker says them (e.g. 32 = "three two" in a code or a
  decimal, 911 = "nine one one", .32 or 0.32 = "point three two"); a whole hour may be written with :00 when it is a
  time of day (e.g. 5:00 = "five"); $ may be read as bucks (e.g. $20 = "twenty bucks"). A form that drops, adds or
  swaps a spoken word is REJECT (e.g. "9" for "nine o'clock", "0.32" for "three two" adds "point", "5:00" for "five"
  when it is not a time);
- a symbol read aloud as the reference word (e.g. & = and, % = percent);
- a compound joined, split or hyphenated, when both are standard and the meaning is the same (e.g. all right/alright);
- a contraction written out or contracted (e.g. it's = it is, I'm = I am, I'd = I would), also written without its
  apostrophe unless that makes a different word that sounds different (e.g. dont = don't is fine; well is not we'll,
  ill is not I'll); its/it's and were/we're sound the same (see words that sound the same, below);
- a casual spoken shortening and the full words it stands for, or two shortenings of the same words
  (e.g. gonna/going to, wanna/want to, gotta/got to, kinda/kind of, sorta/sort of, lotta/lot of, outta/out of,
  'cause/cuz/cos/because, 'em/them, lemme/let me, gimme/give me, dunno/don't know, y'all/you all,
  I'mma/I'm going to/I'm gonna, tryna/trying to, 'til/until, 'bout/about, c'mon/come on, ya/you, I'd/I would).
  It must stand for exactly the reference words (e.g. gotta is not "have to");
- words that sound the same in speech: forms of one word that sound the same (e.g. horseman/horsemen and other
  -man/-men, customers/customer's/customers', use to/used to, suppose to/supposed to, anyway/anyways, toward/towards),
  different words with the same sound (e.g. there/their/they're, to/too/two, no/know, your/you're, here/hear,
  right/write, for/four, one/won, by/buy, its/it's, whose/who's), and words that blur together in fast speech
  (e.g. were/we're, an/and, of/have as in "could of", than/then). Any other different word is REJECT even if it sounds
  a little alike (e.g. a/the, in/on, it/is);
- a standard written abbreviation read aloud as the reference word (e.g. Dr. = doctor);
- the letters of an acronym or spelled word joined or apart (e.g. BBC = B B C);
{script}{extra_a}

B. Non-word sounds and disfluencies - ACCEPT whether written or not, on either side:
- hesitation sounds in any spelling or length (e.g. uh, um, er, ah, hmm, mm, aa, aaa, uhhh). {a_rule};
- laughter written as a word (e.g. haha, hehe, heh);
- "yes" backchannel sounds (e.g. mm-hmm, uh-huh, mhm). "No" backchannel sounds (e.g. uh-uh, nuh-uh, mm-mm) are words
  meaning no: missing, added, or swapped for a "yes" sound is REJECT;
- a cut-off fragment of a word (e.g. "wa-" before "wanted", "b-" in "b-both") and a cut-off or trailing-off mark on a
  word the reference has (e.g. "so-" = "so", "you-" = "you"). A cut-off that has only part of a word the reference has
  in full is REJECT (e.g. "requi-" for "require"); a full word where the reference has only a fragment is REJECT
  (e.g. "but" for "b-"). Only a piece of a word is a fragment: a whole real word the reference lacks is an added word
  (REJECT), with or without a dash, even when the speaker stops and restarts (e.g. "you I- you" or "you I you" for
  "you you": "I" is added; "to the m- to the" for "to the to the" is fine);
- repetition and restarts: when a word or phrase is said more than once in a row (fast or overlapping speech,
  or a restart, with or without a cut-off piece between the copies), 1 to 3 copies on either side are correct,
  whether the reference or the model has more; at least one copy must be there, in any accepted form. A copy may
  be just outside the region (e.g. "yeah they're they're about" for "yeah they're about"; "and I'll th- I'll think"
  for "and I'll think"). More than 3 copies is a loop: the copies after the third are errors;
- at most 3 such sounds or fragments in a row may be added by the model; more is a looping output: REJECT, and
  only the ones after the third are errors (keep the first three in "corrected").
"huh" as a hesitation is part B; "huh?" asking a question (see the full reference) is a word.{extra_b}

C. Always REJECT:
- any word different, added or missing, however small (e.g. a, the, so, to, is, like, you know). Words used as
  exclamations or answers are words, not sounds (e.g. oh, yeah, yes, okay, right, sure, no);
- the word form differs: tense, singular/plural, possessive, article, pronoun (e.g. help/helped, a/an), unless the
  two forms sound the same (part A);
- two different words with a similar meaning or use, including different answer words (e.g. yes/yeah/yep/okay);
- joining or splitting that changes the meaning (e.g. may be/maybe, every day/everyday);
- an English word written in a non-Latin script; a translation into another language;
- a different word that only looks similar or sounds a little similar (e.g. a/the, in/on, cold/called), other than the
  words that sound the same in part A.{extra_c}

Reference typos. If a reference word is NOT a real word and the intended word is CERTAIN - it differs from one real
word by one or two letters, or by a missing space - judge against that intended word and set "reference_suspect":
true. If you would have to guess the intended word, judge against the reference as written: REJECT, and set
"reference_suspect": true. If the reference has a REAL word that you think is wrong (e.g. form for from), you cannot
know what was said: judge against the reference as written (REJECT a different word) and set "reference_suspect": true.
A model word that sounds the same as the reference word as written is still ACCEPT (part A, e.g. it's for a reference
"its", llamas for "lamas").
Scope: "always" if the two written forms are interchangeable in ANY sentence (pure spelling/format equivalence, or a
non-word sound); "context" if it is only acceptable in this sentence.

Full reference: {full_ref}
Full model output: {full_hyp}

Region (between >> and <<, with the words around it on both lines):
REFERENCE: {left} >> {ref} << {right}
MODEL:     {hleft} >> {hyp} << {hright}

A region can hold several differences. The verdict is for the whole region: ACCEPT only if EVERY difference is
allowed. Then, in "corrected", separate them: start from the MODEL line and change as little as possible. Copy every
model word exactly as written (cut-off marks, digits, spellings, sounds, repeat copies) unless it is a real error; change
only the real errors back to the reference words (a wrong word -> the reference word, an extra word -> removed, a
missing word -> put back). Never write the reference line instead. On ACCEPT, "corrected" is the MODEL region words unchanged. Example (illustration only):
REFERENCE >> grandma uhhh <<, MODEL >> grand uh << : REJECT, corrected "grandma uh" (grand is a real error, uh for uhhh
is allowed).

Judge ONLY the region. Every word between >> and << on the MODEL line must correspond to the reference region; a model
word inside the region that has no counterpart inside the reference region is an extra word (REJECT) unless part B
allows it (a repeated copy of a word just outside the region is repetition, part B).

Answer with JSON only:
{{"verdict": "ACCEPT" or "REJECT",
 "category": one of "spelling","number","symbol","compound","contraction","abbreviation","acronym","script","hesitation","laughter","backchannel","cutoff","repetition","different_word","missing_word","extra_word","word_form","reduction","other",
 "scope": "always" or "context",
 "reference_suspect": true or false,
 "corrected": "the MODEL region words with only the real errors changed back to the reference",
 "reason": "one short sentence"}}"""


def api_key_from_env() -> str:
    """the Gemini API key from GEMINI_API_KEY, else GOOGLE_API_KEY"""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.environ.get(name):
            return os.environ[name]
    raise RuntimeError("no Gemini API key: pass api_key=... or set GEMINI_API_KEY (or GOOGLE_API_KEY)")


def _parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON in judge answer")
    d = json.loads(m.group(0))
    v = str(d.get("verdict", "")).upper()
    if v not in ("ACCEPT", "REJECT"):
        raise ValueError(f"bad verdict {v!r}")
    return {
        "verdict": v,
        "category": str(d.get("category", "other")),
        "scope": "always" if d.get("scope") == "always" else "context",
        "reference_suspect": bool(d.get("reference_suspect", False)),
        "corrected": str(d.get("corrected") or "")[:500],
        "reason": str(d.get("reason", ""))[:300],
    }


class GeminiJudge:
    """The judge. `name` identifies model, thinking level, prompt version, profile, votes and temperature, e.g.
    "gemini-3.6-flash/low/j20-en-US/x1/t0": a shared lattice must be built with one judge name only.

    Default: 1 call per region at temperature 0. The fixed rules part of the prompt (everything before "Full
    reference:") is put in a Gemini context cache once and reused by every request (cache=True), so only the region
    part is sent and billed at the full input price; the model sees exactly the same text.

    client: an existing google-genai Client (or any object with .models.generate_content); by default one is made
    from api_key / the environment."""

    def __init__(
        self,
        model: str = MODEL,
        workers: int = 16,
        retries: int = 6,
        timeout_s: int = 120,
        votes: int = VOTES,
        thinking: str = THINKING,
        profile: str = "en-US",
        api_key: str | None = None,
        client=None,
        temperature: float | None = TEMPERATURE,
        cache: bool = True,
    ):
        if profile not in PROFILE_TEXT:
            raise ValueError(f"profile must be one of {tuple(PROFILE_TEXT)}, not {profile!r}")
        self.profile = profile
        self.model = model
        self.workers = workers
        self.retries = retries
        self.votes = votes
        self.thinking = thinking
        self.temperature = temperature
        self.name = f"{model}/{thinking}/{PROMPT_VERSION}{PROFILE_VERSION[profile]}-{profile}/x{votes}" + (
            f"/t{temperature:g}" if temperature is not None else ""
        )
        self._client = client
        self._config = None
        self._types = None
        self._cfg = {}
        self._caches: dict[str, str] = {}
        self._cache_lock = threading.Lock()
        if client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as e:
                raise ImportError('the judge needs google-genai: pip install "oiwer-en[judge]"') from e
            self._client = genai.Client(
                api_key=api_key or api_key_from_env(),
                http_options=types.HttpOptions(timeout=timeout_s * 1000, api_version="v1beta"),
            )  # v1beta: context caches
            self._types = types
            self._cfg = dict(
                thinking_config=types.ThinkingConfig(thinking_level=thinking), response_mime_type="application/json"
            )
            if temperature is not None:
                self._cfg["temperature"] = temperature
            self._config = types.GenerateContentConfig(**self._cfg)
        self.cache = bool(cache and self._types is not None and hasattr(self._client, "caches"))

    def prompt(self, case, full_ref: str, full_hyp: str) -> str:
        """the prompt for one region (a regions.Case) of a clip with this full reference and model output"""
        return build_prompt(self.profile, case, full_ref, full_hyp)

    def one(self, prompt: str) -> dict:
        """one vote (retried on errors); {"verdict": "ERROR", ...} if every try failed"""
        err = None
        prefix, rest = split_prompt(prompt) if self.cache else ("", prompt)
        for k in range(self.retries):
            try:
                if prefix:
                    name = self._cache_name(prefix, 6 * 3600, fresh=err is not None and "cach" in str(err).lower())
                    r = self._client.models.generate_content(
                        model=self.model,
                        contents=rest,
                        config=self._types.GenerateContentConfig(**self._cfg, cached_content=name),
                    )
                else:
                    r = self._client.models.generate_content(model=self.model, contents=prompt, config=self._config)
                out = _parse(r.text)
                m = r.usage_metadata
                th = getattr(m, "thoughts_token_count", 0) or 0
                out["usage"] = {
                    "calls": 1,
                    "cached": getattr(m, "cached_content_token_count", 0) or 0,
                    "input": getattr(m, "prompt_token_count", 0) or 0,
                    "output": (getattr(m, "candidates_token_count", 0) or 0) + th,
                    "thinking": th,
                }
                return out
            except Exception as e:
                err = e
                time.sleep(min(2**k, 20))
        return {
            "verdict": "ERROR",
            "category": "error",
            "scope": "context",
            "reference_suspect": False,
            "reason": repr(err)[:300],
        }

    def many(self, prompts: list[str]) -> list[dict]:
        """each case is judged `votes` times independently; ACCEPT only if every vote is ACCEPT. The first REJECT (or
        ACCEPT) gives the details."""
        with ThreadPoolExecutor(self.workers) as ex:
            raw = list(ex.map(self.one, [p for p in prompts for _ in range(self.votes)]))
        return [combine(raw[i * self.votes : (i + 1) * self.votes]) for i in range(len(prompts))]

    def _cache_name(self, prefix: str, ttl_s: int, fresh: bool = False) -> str:
        """the context cache holding the fixed prompt part (made once; again if it expired)"""
        with self._cache_lock:
            if fresh or prefix not in self._caches:
                t = self._types
                c = self._client.caches.create(
                    model=self.model,
                    config=t.CreateCachedContentConfig(
                        contents=[t.Content(role="user", parts=[t.Part(text=prefix)])],
                        ttl=f"{ttl_s}s",
                        display_name=f"oiwer-en-{self.profile}-{PROMPT_VERSION}{PROFILE_VERSION[self.profile]}",
                    ),
                )
                self._caches[prefix] = c.name
            return self._caches[prefix]

    def request_json(self, prompt: str) -> dict:
        """the same request as one(), as a line of a Gemini batch input file"""
        gen = {"responseMimeType": "application/json", "thinkingConfig": {"thinkingLevel": self.thinking}}
        if self.temperature is not None:
            gen["temperature"] = self.temperature
        if self.cache:
            prefix, rest = split_prompt(prompt)
            if prefix:
                return {
                    "contents": [{"role": "user", "parts": [{"text": rest}]}],
                    "generationConfig": gen,
                    "cachedContent": self._cache_name(prefix, 48 * 3600),
                }
        return {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}


def split_prompt(prompt: str) -> tuple[str, str]:
    """(fixed rules part, region part) of a prompt; joined they are the prompt, character for character"""
    i = prompt.find(CACHE_MARK)
    return (prompt[: i + 1], prompt[i + 1 :]) if i > 0 else ("", prompt)


def build_prompt(profile: str, case, full_ref: str, full_hyp: str) -> str:
    """the judge prompt for one region of a clip (profile "en-US" or "en-IN")"""
    j = " ".join
    pt = dict(PROFILE_TEXT[profile])
    return PROMPT.format(
        **pt,
        full_ref=full_ref.strip(),
        full_hyp=full_hyp.strip(),
        left=j(case.left),
        ref=(getattr(case, "ref_shown", "") or j(case.ref)) or "(nothing)",
        right=j(case.right),
        hyp=(case.hyp_shown or j(case.hyp)) or "(nothing)",
        hleft=j(case.hyp_left),
        hright=j(case.hyp_right),
    )


def prompt_template(profile: str = "en-US") -> str:
    """the full prompt of a profile with {placeholders} where a region's text goes"""
    from types import SimpleNamespace

    c = SimpleNamespace(
        left=["{left}"],
        ref=["{reference region}"],
        right=["{right}"],
        hyp=["{model region}"],
        hyp_left=["{left}"],
        hyp_right=["{right}"],
        hyp_shown="",
        ref_shown="",
    )
    return build_prompt(profile, c, "{full reference}", "{full model output}")


def vote_from_response(resp: dict) -> dict:
    """one vote from a batch result line's GenerateContentResponse (JSON), as one() returns it; ERROR if unusable"""
    try:
        text = "".join(p.get("text", "") for p in resp["candidates"][0]["content"]["parts"] if not p.get("thought"))
        out = _parse(text)
        m = resp.get("usageMetadata") or {}
        th = m.get("thoughtsTokenCount", 0) or 0
        out["usage"] = {
            "calls": 1,
            "input": m.get("promptTokenCount", 0) or 0,
            "output": (m.get("candidatesTokenCount", 0) or 0) + th,
            "thinking": th,
            "cached": m.get("cachedContentTokenCount", 0) or 0,
        }
        return out
    except Exception as e:
        return {
            "verdict": "ERROR",
            "category": "error",
            "scope": "context",
            "reference_suspect": False,
            "reason": repr(e)[:300],
        }


def combine(vs: list[dict]) -> dict:
    """the votes of one case -> its verdict: ACCEPT only if every vote is ACCEPT; ERROR if any vote failed"""
    if any(v["verdict"] == "ERROR" for v in vs):
        return next(v for v in vs if v["verdict"] == "ERROR")
    acc = all(v["verdict"] == "ACCEPT" for v in vs)
    main = vs[0] if acc else next(v for v in vs if v["verdict"] == "REJECT")
    use = {}
    for v in vs:
        for k, x in (v.get("usage") or {}).items():
            use[k] = use.get(k, 0) + x
    return {
        **main,
        "usage": use,
        "verdict": "ACCEPT" if acc else "REJECT",
        "scope": "always" if acc and all(v["scope"] == "always" for v in vs) else main["scope"],
        "reference_suspect": any(v["reference_suspect"] for v in vs),
        "votes": [v["verdict"] for v in vs],
        "split": len({v["verdict"] for v in vs}) > 1,
        "vote_details": [{k: v.get(k) for k in ("verdict", "category", "corrected", "reason")} for v in vs],
    }


def corrected_form(case, votes: list[dict]) -> tuple | None:
    """the clip-only form from a REJECT verdict's "corrected" text, so only the region's real errors are charged.
    The corrected text may only change model words INTO reference words (fix a substitution, drop an extra word, put
    back a missing word); any other change is ignored and the model's word kept. If the REJECT votes differ, the one
    that charges more errors is used. None if it charges no fewer errors than the region as it stands (the whole region
    stays charged)."""
    rej = [v for v in votes if v.get("verdict") == "REJECT"]
    outs = [f for f in (_project(case, str(v.get("corrected") or "")) for v in rej) if f]
    if not outs:
        return None
    form = max(outs, key=lambda f: (_dist(case.hyp, f), f))  # votes differ: the one that charges more (conservative)
    if form == tuple(case.hyp) or _dist(case.hyp, form) >= case.errors:
        return None
    return form


def _key(t: str) -> str:  # words compared exactly, dash included
    return t


def _project(case, text: str) -> tuple:
    """a kept word keeps the model's spelling (compared exactly, dash included)"""
    from .normalize import normalize

    ref_words = {_key(t) for t in case.ref} | {_key(t) for t in case.canon}
    h, c = list(case.hyp), normalize(text)
    n, m = len(h), len(c)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (_key(h[i - 1]) != _key(c[j - 1])))
    out, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (_key(h[i - 1]) != _key(c[j - 1])):
            same = _key(h[i - 1]) == _key(c[j - 1])
            out.append(h[i - 1] if same or c[j - 1] not in ref_words else c[j - 1])  # keep / fix into a reference word
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            i -= 1  # model word dropped (extra word)
        else:
            if c[j - 1] in ref_words:
                out.append(c[j - 1])  # missing reference word put back
            j -= 1
    return tuple(reversed(out))


def _dist(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (_key(a[i - 1]) != _key(b[j - 1])))
    return d[len(b)]


def outcome(case, v: dict):
    """what one verdict does: (form for the lattice or None, errors charged, corrected form or None).
    ACCEPT -> the model words, charged 0 (also when the judge flags the reference as a possible typo). REJECT with a
    usable corrected text -> the corrected form, charged only the real errors. A REJECT region flagged as a reference
    typo is charged as it stands and adds nothing."""
    sus = bool(v.get("reference_suspect"))
    cf = corrected_form(case, v.get("vote_details") or []) if v.get("verdict") == "REJECT" else None
    if v.get("verdict") == "ACCEPT":
        return (case.tok_start, case.tok_end, tuple(case.hyp)), 0, None
    if cf and not sus:
        return (case.tok_start, case.tok_end, cf, "corrected"), _dist(case.hyp, cf), cf
    return None, case.errors, cf
