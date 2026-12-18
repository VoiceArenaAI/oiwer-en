"""The verified lattice: code and the LLM only PROPOSE forms; a form joins a clip's lattice only after the verifier
accepts it in its sentence: one Gemini call per form (with votes > 1, a majority of independent calls). Same order as
the Hindi OI-WER lattice.

Building the base lattice (build_base), per clip:
  1. base step: the LLM sees the reference and every model's output (names hidden) and lists the other written forms of
     reference words (BASE_PROMPT);
  2. every difference of every model's output from the reference, cut word by word (word_pieces);
  3. every candidate from 1 and 2 is verified in its sentence (VERIFY_PROMPT), one call: ACCEPT or REJECT;
  4. where a piece was rejected, the pieces that touch it are verified again as one form (going to -> gonna);
  5. only accepted forms enter the lattice; every candidate's verdict is kept, so it is never sent twice.
Every model is scored on the same lattice, and the order of the models does not matter.

Adding a model later (add_model_verified), per clip where its output is not already a path through the lattice:
  1. add step: the LLM sees the reference, the current lattice and the new output, and lists forms (ADD_PROMPT);
  2. the new output's regions not covered by the lattice, cut word by word;
  3. to 5. as above. Earlier models are rescored on the grown lattice (the lattice only grows: no score goes up).

Spacing is never an error: the same letters written joined, spaced or hyphenated are the same words (the verifier
decides, code only proposes). A word that may be left out, such as a repeated phrase, is one form, not one per word.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import random
import re
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .judge import PROFILE_TEXT
from .judge import PROMPT as _JUDGE_PROMPT
from .lattice import lattice_list
from .normalize import normalize
from .regions import covered, find_regions

METHOD = "verified"
PROMPT_VERSION = "v1"
VOTES = 1  # one verification call per form; more votes = majority of independent calls
ITEMS_PER_REQUEST = 25
CONTEXT = 6  # reference words shown on each side of a candidate

# ---------------------------------------------------------------------------------------------- prompts


def _rules(profile: str) -> str:
    """parts A, B and C of the judge rules, with spacing never an error"""
    p = _JUDGE_PROMPT
    r = p[p.index("A. Same spoken words") : p.index("Reference typos.")].format(**PROFILE_TEXT[profile])
    swaps = [
        (
            "- a compound joined, split or hyphenated, when both are standard and the meaning is the same "
            "(e.g. all right/alright);",
            "- the same letters written joined, split or hyphenated (e.g. with in/within). Spacing is never an error, "
            "also when the two ways of\n  writing are separate dictionary entries (e.g. may be/maybe). Only spaces "
            "and hyphens may differ: a changed, added or missing letter\n  is judged as a different word. Digits keep "
            "their reading (e.g. 1 5 is not 15 unless it was said that way);",
        ),
        ("- joining or splitting that changes the meaning (e.g. may be/maybe, every day/everyday);\n", ""),
    ]
    for a, b in swaps:
        if r.count(a) != 1:
            raise AssertionError(f"rules text changed, cannot apply: {a[:40]!r}")
        r = r.replace(a, b)
    return r.rstrip() + "\n"


_FORMS_TASK = """For a reference word, or a short span of neighbouring words, list a form ONLY if it is the same spoken words written another way:
- another accepted spelling, including US and UK spelling and common informal spelling;
- numbers, dates, times, amounts and units in digits, symbols or words, when they read aloud as the same words;
- a contraction or casual spoken shortening and the full words it stands for;
- the same letters written joined, spaced or hyphenated. Spacing is never an error, also when the joined and the spaced form are
  separate dictionary entries. This is about spaces and hyphens only: every letter must stay the same;
- an abbreviation, acronym or spelled word with or without spaces, dots or capitals;
- another usual Latin spelling of the same name, place, food or local-language word;
- a hesitation sound, laughter, cut-off piece or repeated copy of a word, written or left out.

Never list a different word, even if it sounds close, looks close, means the same, or many systems wrote it. Never list a different
tense, number, article or pronoun, a translation, or a correction of the speaker's grammar or pronunciation. Use the whole sentence to
decide which word is meant. Keep each form as short as possible: one reference word where you can, more only when the words belong
together (e.g. going to / gonna). When unsure, leave it out. Most words need nothing.

Answer with JSON only: a list of {{"start": first index, "end": last index, "forms": ["...", ...]}}, or [] if nothing applies."""

BASE_PROMPT = (
    """Task: list the other correct WRITTEN forms of a human English transcript, for scoring speech recognition.

The reference is what was said. Several speech-recognition systems transcribed the same audio. Use their outputs only as hints of how
the same spoken words can be written. They can all be wrong together, so agreement between systems is not evidence.

Speech: {variety}
Reference words (index: word):
{ref}
System outputs (hints only, names hidden):
{hyps}

"""
    + _FORMS_TASK
)

ADD_PROMPT = (
    """Task: a new speech-recognition system transcribed audio that already has an answer key. List the forms of the new output that
are the same spoken words as the reference, written another way, and are not in the answer key yet.

The reference is what was said. The new output is only a hint of how the same spoken words can be written; it can be wrong.

Speech: {variety}
Reference words (index: word):
{ref}
Answer key so far (one slot per line, the accepted written forms of that part of the reference):
{key}
New system output:
{hyp}

"""
    + _FORMS_TASK
)

VERIFY_PROMPT = """You check candidate forms for the answer key (lattice) of a speech-recognition test, for a transcript of {variety}.
The REFERENCE is a careful human transcript and is taken as what was said. Each item gives a span of the reference (between >> and <<) and a
CANDIDATE form that would also count as correct in this sentence. Judge every item on its own.
ACCEPT only if the candidate is the same spoken words as the reference span written in another accepted form (part A), or differs only in
non-word sounds and disfluencies (part B). Everything else is REJECT (part C). If a candidate has several differences, all must be allowed.
Read the WITH CANDIDATE line as a whole. The words around the span stay as they are, so when the candidate repeats a word or phrase that
stands right next to the span, the line simply has that word or phrase twice: that is a repeat or restart (part B) and is allowed up to 3
copies, with or without a hesitation sound or cut-off piece between the copies. In the same way a piece of a word right before that word
is a cut-off, with or without a dash.
The examples only illustrate the kinds. How many systems wrote a candidate is not evidence. When unsure, REJECT.

{rules}
Full reference: {full_ref}
Items:
{items}

Answer with JSON only, one object per item, in any order: [{{"id": <item id>, "verdict": "ACCEPT" or "REJECT", "reason": "a few words"}}]"""


def _variety(profile: str, accent: str | None) -> str:
    return accent or PROFILE_TEXT[profile]["variety"]


def _indexed(words: list[str]) -> str:
    return "\n".join(f"{i}: {w}" for i, w in enumerate(words))


def base_prompt(reference: str, hypotheses: Iterable[str], profile: str = "en-US", accent: str | None = None) -> str:
    """the base-step prompt of one clip: its reference and every model output (deduplicated, shuffled per clip)"""
    hs = list({" ".join(normalize(h)): " ".join(h.split())[:700] for h in hypotheses if h and h.strip()}.values())
    random.Random(reference).shuffle(hs)
    return BASE_PROMPT.format(
        variety=_variety(profile, accent),
        ref=_indexed(normalize(reference)),
        hyps="\n".join("- " + h for h in hs) or "(none)",
    )


def add_prompt(reference: str, lattice, hypothesis: str, profile: str = "en-US", accent: str | None = None) -> str:
    """the add-step prompt of one clip for a new model: reference, current lattice (list form) and the new output"""
    key = "\n".join(" | ".join(f or "(nothing)" for f in slot) for slot in lattice_list(lattice))
    return ADD_PROMPT.format(
        variety=_variety(profile, accent),
        ref=_indexed(normalize(reference)),
        key=key or "(empty)",
        hyp=" ".join(hypothesis.split())[:2000] or "(nothing)",
    )


def verify_prompt(reference: str, items: list[tuple], profile: str = "en-US", accent: str | None = None) -> str:
    """items: [(id, start, end, form words)]: offsets in the normalised reference words"""
    r, j, lines = normalize(reference), " ".join, []
    for i, a, b, form in items:
        left, right = j(r[max(0, a - CONTEXT) : a]), j(r[b : b + CONTEXT])
        lines.append(
            f"{i}. REFERENCE: {left} >> {j(r[a:b]) or '(nothing)'} << {right}\n"
            f"   WITH CANDIDATE: {left} >> {j(form) or '(nothing)'} << {right}"
        )
    return VERIFY_PROMPT.format(
        variety=_variety(profile, accent), rules=_rules(profile), full_ref=reference.strip(), items="\n".join(lines)
    )


def prompt_templates(profile: str = "en-US") -> dict[str, str]:
    """the three prompts with {placeholders} where a clip's text goes"""
    return {
        "base": BASE_PROMPT.format(variety=_variety(profile, None), ref="{reference words}", hyps="{model outputs}"),
        "add": ADD_PROMPT.format(
            variety=_variety(profile, None), ref="{reference words}", key="{answer key}", hyp="{new model output}"
        ),
        "verify": VERIFY_PROMPT.format(
            variety=_variety(profile, None), rules=_rules(profile), full_ref="{full reference}", items="{items}"
        ),
    }


# ---------------------------------------------------------------------------------------------- word by word

FILL = {
    "uh",
    "um",
    "ah",
    "eh",
    "er",
    "hmm",
    "hm",
    "mm",
    "mhm",
    "mmm",
    "oh",
    "erm",
    "uhh",
    "umm",
    "huh",
    "mm-hmm",
    "mm-hm",
    "uh-huh",
    "tsk",
    "mmmh",
    "uh-",
    "um-",
    "ah-",
    "eh-",
}  # sounds: an added or missing sound is its own piece
_AUX = {"is", "are", "am", "was", "will", "would", "have", "has", "had", "not", "us", "shall"}


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _unit(a: str, x: str, y: str) -> bool:
    """one word a written as the two words x y that belong together: maybe / may be, it's / it is, don't / do not"""
    if x in FILL or y in FILL or a in FILL:
        return False

    def k(w):
        return re.sub("[-']", "", w)

    if k(a) == k(x) + k(y):
        return True
    if "'" in a and y in _AUX:
        if a.split("'")[0] == x:
            return True
        if a.endswith("n't") and y == "not" and (a[:-3] == x or (a in ("can't", "won't", "shan't") and x in a[:2])):
            return True
    q = _ratio(a, x + y)
    return q >= 0.8 and q > max(_ratio(a, x), _ratio(a, y))


def _align(r: list[str], h: list[str]) -> list[tuple]:
    """minimum-cost alignment -> [(kind, i1, i2, j1, j2)]. kind "=" same word, "~" one word for a similar word, "u" a
    word pair that belongs together (maybe / may be), "x" anything else"""
    n, m = len(r), len(h)

    def cost(a, b):
        if a == b:
            return 0.0
        if (a in FILL) == (b in FILL) and (a in FILL or _ratio(a, b) >= 0.5):
            return 1.0
        return 1.6

    D = [[1e9] * (m + 1) for _ in range(n + 1)]
    B: dict = {}
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            opts = []
            if i and j:
                c = cost(r[i - 1], h[j - 1])
                opts.append((D[i - 1][j - 1] + c, "=" if c == 0 else "~" if c == 1 else "x", i - 1, j - 1))
            if i and j > 1 and _unit(r[i - 1], h[j - 2], h[j - 1]):
                opts.append((D[i - 1][j - 2] + 0.9, "u", i - 1, j - 2))
            if i > 1 and j and _unit(h[j - 1], r[i - 2], r[i - 1]):
                opts.append((D[i - 2][j - 1] + 0.9, "u", i - 2, j - 1))
            if j:
                opts.append((D[i][j - 1] + 1, "x", i, j - 1))
            if i:
                opts.append((D[i - 1][j] + 1, "x", i - 1, j))
            if opts:
                best = min(opts, key=lambda o: o[0])
                D[i][j] = best[0]
                B[i, j] = best[1:]
    path, i, j = [], n, m
    while i or j:
        k, a, b = B[i, j]
        path.append((k, a, i, b, j))
        i, j = a, b
    return path[::-1]


def word_pieces(ref: list[str], start: int, end: int, form) -> list[tuple]:
    """one form over ref[start:end] -> word-level pieces [(a, b, words)], offsets in ref, not overlapping. A word for a
    similar word, a word pair that belongs together (maybe / may be) and an added or missing sound are each their own
    piece; other neighbouring changes (a dropped repeated phrase, going to -> gonna) stay together. An added word is
    joined to the unchanged word before it, else to the unchanged word after it. If every piece is accepted, the
    whole form is a path through the lattice."""
    h, seg = list(form), list(ref[start:end])
    ops = _align(seg, h)
    eq = {(i1, j1) for k, i1, _, j1, _ in ops if k == "="}
    P: list[list[int]] = []  # [i1, i2, j1, j2] in seg / h
    cur = None
    for k, i1, i2, j1, j2 in ops:
        sound = (i1 == i2 and h[j1] in FILL) or (j1 == j2 and seg[i1] in FILL)
        if k == "=" or k in "~u" or sound:
            if cur:
                P.append(cur)
                cur = None
            if k != "=":
                P.append([i1, i2, j1, j2])
        else:
            cur = [i1, i2, j1, j2] if cur is None else [cur[0], i2, cur[2], j2]
    if cur:
        P.append(cur)
    M: list[list[int]] = []  # added words at the same gap: one piece
    for q in P:
        if M and q[0] == q[1] == M[-1][0] == M[-1][1] and q[2] == M[-1][3]:
            M[-1][3] = q[3]
        else:
            M.append(q)
    M = [_whole_copy(ref, start, h, q, eq) for q in M]
    ends = {q[1] for q in M if q[0] != q[1]}
    starts = {q[0] for q in M if q[0] != q[1]}
    for q in M:
        g = q[0]
        if q[0] != q[1]:
            continue
        if g > 0 and g not in ends and q[2] > 0 and h[q[2] - 1] == seg[g - 1]:  # joined to the word before it
            q[0], q[2] = g - 1, q[2] - 1
        elif g < len(seg) and g not in starts and q[3] < len(h) and h[q[3]] == seg[g]:  # else to the word after it
            q[1], q[3] = g + 1, q[3] + 1
    out: list[list[int]] = []  # pieces that overlap, or an added word next to a changed word: one piece
    for q in sorted(M, key=lambda q: (q[0], q[2])):
        o = out[-1] if out else None
        if o and (q[0] < o[1] or q[2] < o[3] or q[0] == q[1] == o[1] or o[0] == o[1] == q[0]):
            out[-1] = [min(o[0], q[0]), max(o[1], q[1]), min(o[2], q[2]), max(o[3], q[3])]
        else:
            out.append(q)
    res = []
    for i1, i2, j1, j2 in out:
        w = tuple(h[j1:j2])
        if i1 == i2:  # an added word with no reference word in the form: joined to a word outside it
            if start + i1 > 0:
                i1, w = i1 - 1, (ref[start + i1 - 1], *w)
            elif start + i2 < len(ref):
                i2, w = i2 + 1, (*w, ref[start + i2])
            else:
                continue
        res.append((start + i1, start + i2, w))
    return res


def _whole_copy(ref: list[str], start: int, h: list[str], q: list[int], eq: set) -> list[int]:
    """a dropped or added repeat copy is placed on a whole copy ("we went", not "went we"): it may slide
    over unchanged words that equal the words it passes; the place right after an identical copy is chosen"""
    seg, hx = ref[start:], list(ref[:start]) + h  # hx: the model words with the reference words before the form
    i1, i2, j1, j2 = q
    dele, ins = i1 != i2 and j1 == j2, i1 == i2 and j1 != j2
    if not (dele or ins):
        return q
    places = [q]
    x = list(q)
    while x[0] > 0 and x[2] > 0 and (x[0] - 1, x[2] - 1) in eq:  # slide left
        if (dele and seg[x[0] - 1] != seg[x[1] - 1]) or (ins and h[x[2] - 1] != h[x[3] - 1]):
            break
        x = [x[0] - 1, x[1] - 1, x[2] - 1, x[3] - 1]
        places.append(x)
    x = list(q)
    while x[3] < len(h) and (x[1], x[3]) in eq:  # slide right
        if (dele and seg[x[0]] != seg[x[1]]) or (ins and h[x[2]] != h[x[3]]):
            break
        x = [x[0] + 1, x[1] + 1, x[2] + 1, x[3] + 1]
        places.append(x)
    for x in sorted(places, reverse=True):
        unit = seg[x[0] : x[1]] if dele else h[x[2] : x[3]]
        L, at = len(unit), start + (x[0] if dele else x[2])
        before = ref[at - L : at] if dele else hx[at - L : at]
        if at >= L and list(before) == list(unit):
            return x
    return q


def _groups(pieces: list[tuple]) -> list[list[tuple]]:
    """pieces that touch (one ends where the next starts) form a group"""
    out: list[list[tuple]] = []
    for p in sorted(pieces):
        if out and out[-1][-1][1] == p[0]:
            out[-1].append(p)
        else:
            out.append([p])
    return out


def _runs(group: list[tuple], bad: list[bool]) -> list[list[tuple]]:
    """maximal runs of two or more touching pieces that are all rejected"""
    out, cur = [], []
    for p, x in zip(group, bad, strict=True):
        if x:
            cur.append(p)
        else:
            out.append(cur)
            cur = []
    out.append(cur)
    return [r for r in out if len(r) > 1]


def _join(group: list[tuple]) -> tuple:
    return (group[0][0], group[-1][1], tuple(w for p in group for w in p[2]))


# ---------------------------------------------------------------------------------------------- answers


def _json(text: str):
    t = re.sub(r"^```(json)?|```$", "", (text or "").strip()).strip()
    return json.loads(t)


def parse_forms(text: str, ref: list[str]) -> list[tuple]:
    """a base- or add-step answer -> [(start, end, form words)]: structure checks only (indices inside the reference,
    form differs from the reference words); nothing is accepted here"""
    v = _json(text)
    if isinstance(v, dict):
        v = v.get("items") or v.get("forms") or []
    out = []
    for x in v if isinstance(v, list) else []:
        try:
            a, b = int(x["start"]), int(x["end"]) + 1
            forms = list(x["forms"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 0 <= a < b <= len(ref):
            continue
        for f in forms:
            w = tuple(normalize(str(f)))
            if w != tuple(ref[a:b]):
                out.append((a, b, w))
    return out


def parse_verdicts(text: str) -> dict:
    """a verification answer -> {item id: True (ACCEPT) / False (REJECT)}"""
    v = _json(text)
    if isinstance(v, dict):
        v = v.get("items") or [{"id": k, "verdict": x} for k, x in v.items()]
    out = {}
    for x in v:
        verdict = str(x.get("verdict", "")).upper()
        if verdict in ("ACCEPT", "REJECT", "A", "R"):
            out[str(x.get("id"))] = verdict in ("ACCEPT", "A")
    return out


# ---------------------------------------------------------------------------------------------- LLM calls


class AnswerCache:
    """every LLM answer appended to a JSONL file as it arrives, so a stopped run re-sends only what is missing"""

    def __init__(self, path=None):
        from pathlib import Path

        self.path = Path(path) if path else None
        self.data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.data[d["key"]] = d["answer"]

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, answer: dict) -> None:
        with self._lock:
            self.data[key] = answer
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")


def _key(llm_name: str, prompt: str, temperature: float, vote: int) -> str:
    raw = json.dumps([llm_name, prompt, temperature, vote], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


@dataclass
class Spend:
    requests: int = 0
    cached: int = 0
    input: int = 0
    output: int = 0
    cost: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, usage: dict) -> None:
        with self._lock:
            self.requests += 1
            self.input += usage.get("input", 0) or 0
            self.output += usage.get("output", 0) or 0
            self.cost += usage.get("cost", 0.0) or 0.0


def _ask(llm, prompt: str, temperature: float, cache: AnswerCache, spend: Spend, check, vote: int = 0) -> dict:
    """one request, answered from the cache when possible; `check(text)` must not raise, else it is asked again.
    `vote` keeps independent votes apart when their prompts are the same (one candidate: nothing to shuffle)."""
    key = _key(llm.name, prompt, temperature, vote)
    hit = cache.get(key)
    if hit is not None:
        spend.cached += 1
        return hit
    err = None
    for _ in range(3):
        try:
            text, usage = llm.complete(prompt, temperature)
            spend.add(usage)
            ans = {"text": text, "parsed": check(text)}
            cache.put(key, ans)
            return ans
        except (ValueError, TypeError, KeyError, AttributeError) as e:  # unusable answer: ask again
            err = e
    raise RuntimeError(f"no usable answer after 3 tries: {err!r}"[:300])


def _run(jobs: list, workers: int) -> list:
    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(lambda f: f(), jobs))


# ---------------------------------------------------------------------------------------------- verification


def verify(
    llm,
    todo: dict,
    refs: dict,
    profile: str = "en-US",
    accents: dict | None = None,
    votes: int = VOTES,
    cache: AnswerCache | None = None,
    spend: Spend | None = None,
    workers: int = 8,
    temperature: float | None = None,
) -> dict:
    """todo: {clip: [(start, end, form words)]}, refs: {clip: reference}. Every candidate is put to `votes` independent
    requests (items shuffled per vote, at most ITEMS_PER_REQUEST each). -> {(clip, start, end, form): accept votes}
    temperature: default 0 for one call, 1 when several votes must be independent."""
    if temperature is None:
        temperature = 0.0 if votes == 1 else 1.0
    cache = cache or AnswerCache()
    spend = spend or Spend()
    accents = accents or {}
    jobs, slots = [], []
    for clip, cands in todo.items():
        ks = sorted(set(cands))
        for v in range(votes):
            idx = list(range(len(ks)))
            random.Random(f"{clip}|{v}").shuffle(idx)
            for q in range(0, len(idx), ITEMS_PER_REQUEST):
                part = idx[q : q + ITEMS_PER_REQUEST]
                p = verify_prompt(refs[clip], [(i, *ks[i]) for i in part], profile, accents.get(clip))
                ids = {str(i) for i in part}

                def check(text, ids=ids):
                    got = parse_verdicts(text)
                    if not ids <= set(got):
                        raise ValueError(f"answer misses {len(ids - set(got))} items")
                    return {i: got[i] for i in ids}

                jobs.append(lambda p=p, check=check, v=v: _ask(llm, p, temperature, cache, spend, check, v))
                slots.append((clip, ks, part))
    answers = _run(jobs, workers)
    out: dict = {}
    for (clip, ks, part), ans in zip(slots, answers, strict=True):
        for i in part:
            k = (clip, *ks[i])
            out[k] = out.get(k, 0) + bool(ans["parsed"][str(i)])
    return out


# ---------------------------------------------------------------------------------------------- building


@dataclass
class VerifyReport:
    clips: int = 0
    proposed: int = 0  # candidates from the base / add step
    from_outputs: int = 0  # candidates from the model outputs' differences
    checked: int = 0  # candidates sent to verification (round 1 + 2)
    reused: int = 0  # candidates verified before for this clip, not sent again
    accepted: int = 0
    rejected: int = 0
    joined: int = 0  # round 2: touching pieces verified again as one form
    new_forms: int = 0
    spend: Spend = field(default_factory=Spend)


def _ok(n_accept: int, votes: int) -> bool:
    return 2 * n_accept > votes


def _pending(shared, clip: str, ref: str, cands) -> list[tuple]:
    """candidates not yet a path through the clip's lattice and never checked for this clip"""
    lat = shared.lattice(clip, ref)
    cands = {(a, b, tuple(f)) for a, b, f in cands}
    return sorted(c for c in cands if (clip, *c) not in shared.checked and not covered(lat, c[0], c[1], c[2]))


def _apply(shared, res: dict, votes: int, source: str, rep: VerifyReport) -> None:
    shared.record(res, votes, source)
    for k, n in res.items():
        if _ok(n, votes):
            rep.accepted += 1
            rep.new_forms += shared.add_form(k[0], (k[1], k[2], k[3]), source)
        else:
            rep.rejected += 1


def _verify_and_add(shared, llm, groups_by_clip, refs, rep, votes, cache, workers, accents, source) -> None:
    """groups_by_clip: {clip: [[pieces of one source form]]}. Round 1 verifies every piece; round 2 verifies, as one
    form, the touching pieces of a source form that are not all in the lattice after round 1. Accepted forms join
    the lattice."""
    pieces = {c: {p for g in gs for p in g} for c, gs in groups_by_clip.items()}
    rep.reused += sum(1 for c, ps in pieces.items() for p in ps if (c, *p) in shared.checked)
    todo = {c: v for c, v in ((c, _pending(shared, c, refs[c], ps)) for c, ps in pieces.items()) if v}
    rep.checked += sum(map(len, todo.values()))
    _apply(
        shared, verify(llm, todo, refs, shared.profile, accents, votes, cache, rep.spend, workers), votes, source, rep
    )
    second: dict = {}
    for c, gs in groups_by_clip.items():
        lat = shared.lattice(c, refs[c])
        for g in gs:
            for grp in _groups(g):
                if len(grp) < 2:
                    continue
                bad = [not covered(lat, *p) for p in grp]
                for run in _runs(grp, bad):  # touching rejected pieces: one form (going to -> gonna)
                    second.setdefault(c, set()).add(_join(run))
                if any(bad) and not _runs(grp, bad):  # one rejected piece among accepted ones: the whole group
                    second.setdefault(c, set()).add(_join(grp))
    second = {c: v for c, v in ((c, _pending(shared, c, refs[c], ps)) for c, ps in second.items()) if v}
    rep.joined += sum(map(len, second.values()))
    rep.checked += sum(map(len, second.values()))
    _apply(
        shared, verify(llm, second, refs, shared.profile, accents, votes, cache, rep.spend, workers), votes, source, rep
    )


def _diff_pieces(ref_text: str, hyp: str, profile: str) -> list[list[tuple]]:
    """every difference region of one model output against the reference, each cut into word pieces"""
    ref = normalize(ref_text)
    _, _, cases = find_regions(ref_text, hyp, profile)
    return [word_pieces(ref, c.tok_start, c.tok_end, c.hyp) for c in cases]


def build_base(
    shared,
    clips: Iterable[tuple],
    llm,
    votes: int = VOTES,
    cache: AnswerCache | None = None,
    workers: int = 8,
    accents: dict | None = None,
) -> VerifyReport:
    """clips: (clip_id, reference, {model: output}). Builds (or extends) the verified lattice from the reference and
    every model output; the models are added to the store in the given order (the order does not change the result)."""
    if shared.method not in (None, METHOD):
        raise ValueError(f"the store was built with the {shared.method!r} method: start a new store")
    clips = [(str(c), r or "", {m: h or "" for m, h in hs.items()}) for c, r, hs in clips]
    models = list(dict.fromkeys(m for _, _, hs in clips for m in hs))
    already = [m for m in models if m in shared.models]
    if already:
        raise ValueError(f"already in the store: {already}")
    _check_llm(shared, llm, votes)
    cache = cache or AnswerCache()
    rep = VerifyReport(clips=len(clips))
    refs = {c: r for c, r, _ in clips}
    jobs = []
    for c, r, hs in clips:
        p = base_prompt(r, hs.values(), shared.profile, (accents or {}).get(c))
        ref = normalize(r)
        jobs.append(lambda p=p, ref=ref: _ask(llm, p, 0.0, cache, rep.spend, lambda t, ref=ref: parse_forms(t, ref)))
    proposals = _run(jobs, workers)
    groups: dict = {}
    for (c, r, hs), ans in zip(clips, proposals, strict=True):
        ref = normalize(r)
        g = [word_pieces(ref, a, b, f) for a, b, f in map(tuple, ans["parsed"])]
        rep.proposed += sum(map(len, g))
        d = [p for h in hs.values() for p in _diff_pieces(r, h, shared.profile)]
        rep.from_outputs += sum(map(len, d))
        groups[c] = g + d
    _verify_and_add(shared, llm, groups, refs, rep, votes, cache, workers, accents, "base")
    shared.models.extend(models)
    return rep


def add_model_verified(
    shared,
    model: str,
    clips: Iterable[tuple],
    llm,
    votes: int = VOTES,
    cache: AnswerCache | None = None,
    workers: int = 8,
    accents: dict | None = None,
) -> VerifyReport:
    """clips: (clip_id, reference, output) of the new model. Only clips where the output is not already a path through
    the lattice are sent (add step + verification)."""
    if shared.method not in (None, METHOD):
        raise ValueError(f"the store was built with the {shared.method!r} method: use add_model")
    if model in shared.models:
        raise ValueError(f"{model!r} is already in the store")
    _check_llm(shared, llm, votes)
    cache = cache or AnswerCache()
    clips = [(str(c), r or "", h or "") for c, r, h in clips]
    rep = VerifyReport()
    refs = {c: r for c, r, _ in clips}
    need = []
    for c, r, h in clips:
        lat = shared.lattice(c, r)
        if any(not covered(lat, k.tok_start, k.tok_end, k.hyp) for k in find_regions(r, h, shared.profile)[2]):
            need.append((c, r, h, lat))
    rep.clips = len(need)
    jobs = []
    for c, r, h, lat in need:
        p = add_prompt(r, lat, h, shared.profile, (accents or {}).get(c))
        ref = normalize(r)
        jobs.append(lambda p=p, ref=ref: _ask(llm, p, 0.0, cache, rep.spend, lambda t, ref=ref: parse_forms(t, ref)))
    proposals = _run(jobs, workers)
    groups: dict = {}
    for (c, r, h, _), ans in zip(need, proposals, strict=True):
        ref = normalize(r)
        g = [word_pieces(ref, a, b, f) for a, b, f in map(tuple, ans["parsed"])]
        rep.proposed += sum(map(len, g))
        d = _diff_pieces(r, h, shared.profile)
        rep.from_outputs += sum(map(len, d))
        groups[c] = g + d
    _verify_and_add(shared, llm, groups, refs, rep, votes, cache, workers, accents, model)
    shared.models.append(model)
    return rep


def _check_llm(shared, llm, votes: int) -> None:
    name = f"{METHOD}/{PROMPT_VERSION}/{llm.name}/x{votes}"
    if shared.judge and shared.judge != name:
        raise ValueError(f"the store was built with {shared.judge}, not {name}: start a new store")
    shared.judge = name
    shared.method = METHOD


def estimate(shared, clips: Iterable[tuple], new_model: bool = False, votes: int = VOTES) -> dict:
    """requests before any call. clips: as build_base takes them, or (clip_id, reference, output) with new_model=True.
    Verification requests count only the candidates from the model outputs (the base / add step adds a few more)."""
    n_prop, per_clip = 0, {}
    for c, r, h in ((str(c), r or "", h) for c, r, h in clips):
        hs = [h or ""] if new_model else [x or "" for x in h.values()]
        lat = shared.lattice(c, r)
        if new_model and all(
            covered(lat, k.tok_start, k.tok_end, k.hyp) for k in find_regions(r, hs[0], shared.profile)[2]
        ):
            continue
        n_prop += 1
        pieces = {p for x in hs for g in _diff_pieces(r, x, shared.profile) for p in g}
        per_clip[c] = len(_pending(shared, c, r, pieces))
    verify_req = sum(-(-n // ITEMS_PER_REQUEST) * votes for n in per_clip.values() if n)
    return {
        "clips_sent": n_prop,
        "candidates_from_outputs": sum(per_clip.values()),
        "requests_propose": n_prop,
        "requests_verify_at_least": verify_req,
    }
