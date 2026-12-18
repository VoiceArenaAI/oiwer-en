"""The shared lattice: one lattice per clip for every model, grown by the judge.

Adding a model, per clip:
  1. its differences from the reference = regions (regions.find_regions);
  2. a region whose model words are already a path through the shared lattice (accepted earlier for another model) is
     not judged: it costs 0;
  3. a region whose model words at that place were already REJECTED for an earlier model is not judged again: the
     earlier verdict is reused (same charge, same corrected form), it costs 0;
  4. every other region goes to the judge (default: 1 call at temperature 0; with `votes` > 1, ACCEPT only if every
     vote accepts);
  5. ACCEPT -> the model's words for the region join the shared lattice; REJECT with a usable corrected text -> the
     corrected form joins (only the region's real errors are charged); a REJECT flagged as a reference typo adds
     nothing;
  6. every model is then rescored on the updated lattice with the list search (search.py; N = reference words on the
     chosen path). The lattice only grows, so no model's errors can go up.

The order of models matters: what a model is judged on depends on the models added before it.

This is the "judge" method. The "verified" method (verified.py: base lattice from every model output, each form
verified by majority vote) uses the same store and the same scoring.

Store format (JSONL): a header line {"type": "header", "format": ..., "profile", "judge", "method", "models"}, one line
per form {"type": "form", "clip", "tok": [start, end], "form": [words], "cls": "accepted" | "corrected", "source"},
one line per rejected region {"type": "rejected", "clip", "tok", "hyp": [words], "verdict": {...}, "source"} and, for
the verified method, one line per verified candidate {"type": "checked", "clip", "tok", "form", "accept", "votes",
"source"}. tok are offsets in the normalised reference words of the clip.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .builder import BuildOptions, build
from .judge import combine, outcome
from .lattice import Lattice
from .regions import covered, find_regions

FORMAT = "oiwer-en/shared-lattice/3"
READS = (
    FORMAT,
    "oiwer-en/shared-lattice/2",
    "oiwer-en/shared-lattice/1",
    "voi-oiwer-en/shared-lattice/1",
    "voi-oiwer-en/shared-lattice/2",
)  # older names


class SharedLattice:
    def __init__(self, profile: str = "en-US", judge: str | None = None):
        if profile not in ("en-US", "en-IN"):
            raise ValueError(f"profile must be en-US or en-IN, not {profile!r}")
        self.profile = profile
        self.judge = judge  # judge name the lattice was built with (set by the first add_model)
        self.method: str | None = None  # "judge" (add_model) or "verified" (verified.build_base / add_model_verified)
        self.checked: dict[tuple, dict] = {}  # verified method: (clip, start, end, form) -> {"accept", "votes", ...}
        self.models: list[str] = []  # models added, in order
        self.forms: dict[str, list[dict]] = {}  # clip id -> forms, in the order they were added
        self.rejected: dict[tuple, dict] = {}  # (clip, tok_start, tok_end, model words) -> the REJECT verdict, reused
        self._have: set[tuple] = set()

    # ------------------------------------------------------------------ forms
    @staticmethod
    def _fkey(clip, form) -> tuple:
        return (clip, form[0], form[1], tuple(form[2]), form[3] if len(form) > 3 else "")

    def accepted(self, clip) -> list[tuple]:
        """the clip's forms as build(..., accepted=...) takes them"""
        return [
            tuple([f["tok"][0], f["tok"][1], tuple(f["form"])] + (["corrected"] if f["cls"] == "corrected" else []))
            for f in self.forms.get(str(clip), [])
        ]

    def add_form(self, clip, form: tuple, source: str = "") -> bool:
        """form: (tok_start, tok_end, words) or (tok_start, tok_end, words, "corrected"). False if already there."""
        clip = str(clip)
        k = self._fkey(clip, form)
        if k in self._have:
            return False
        self._have.add(k)
        self.forms.setdefault(clip, []).append(
            dict(
                tok=[form[0], form[1]], form=list(form[2]), cls=form[3] if len(form) > 3 else "accepted", source=source
            )
        )
        return True

    def add_verdict(self, clip, case, verdict: dict, source: str = "") -> bool:
        """apply one combined verdict (judge.combine) for a region; True if a new form joined the lattice"""
        form, _, _ = outcome(case, verdict)
        return self.add_form(clip, form, source) if form else False

    def add_rejected(self, clip, case, verdict: dict, source: str = "") -> None:
        """remember a REJECT verdict so the same model words at the same place are not judged again"""
        k = (str(clip), case.tok_start, case.tok_end, tuple(case.hyp))
        if verdict.get("verdict") == "REJECT" and k not in self.rejected:
            self.rejected[k] = dict(
                {
                    x: verdict.get(x)
                    for x in ("verdict", "category", "scope", "reference_suspect", "reason", "votes", "vote_details")
                },
                source=source,
            )

    def record(self, results: dict, votes: int, source: str = "") -> None:
        """verified method: remember each candidate's votes {(clip, start, end, form): accept votes}"""
        for (clip, a, b, form), n in results.items():
            self.checked[(str(clip), a, b, tuple(form))] = {"accept": int(n), "votes": int(votes), "source": source}

    def lattice(self, clip, reference: str) -> Lattice:
        """the clip's shared lattice: the reference words plus every form added for it"""
        return build(reference, BuildOptions(profile=self.profile), accepted=self.accepted(clip))

    @property
    def n_forms(self) -> int:
        return sum(len(v) for v in self.forms.values())

    # ------------------------------------------------------------------ io
    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "type": "header",
                        "format": FORMAT,
                        "profile": self.profile,
                        "judge": self.judge,
                        "method": self.method,
                        "models": self.models,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for clip, fs in self.forms.items():
                for x in fs:
                    f.write(json.dumps({"type": "form", "clip": clip, **x}, ensure_ascii=False) + "\n")
            for (clip, a, b, hyp), v in self.rejected.items():
                f.write(
                    json.dumps(
                        {
                            "type": "rejected",
                            "clip": clip,
                            "tok": [a, b],
                            "hyp": list(hyp),
                            "verdict": {k: x for k, x in v.items() if k != "source"},
                            "source": v.get("source", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            for (clip, a, b, form), v in self.checked.items():
                f.write(
                    json.dumps(
                        {"type": "checked", "clip": clip, "tok": [a, b], "form": list(form), **v}, ensure_ascii=False
                    )
                    + "\n"
                )
        tmp.replace(p)

    @classmethod
    def load(cls, path) -> SharedLattice:
        lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
        if not lines or lines[0].get("type") != "header" or lines[0].get("format") not in READS:
            raise ValueError(f"{path} is not a {FORMAT} file")
        h = lines[0]
        s = cls(h["profile"], h.get("judge"))
        s.models = list(h.get("models") or [])
        s.method = h.get("method") or ("judge" if s.models else None)
        for x in lines[1:]:
            if x.get("type") == "checked":
                s.checked[(x["clip"], x["tok"][0], x["tok"][1], tuple(x["form"]))] = {
                    k: x.get(k) for k in ("accept", "votes", "source")
                }
                continue
            if x.get("type") == "rejected":
                s.rejected[(x["clip"], x["tok"][0], x["tok"][1], tuple(x["hyp"]))] = dict(
                    x["verdict"], source=x.get("source", "")
                )
                continue
            f = (x["tok"][0], x["tok"][1], tuple(x["form"])) + (("corrected",) if x["cls"] == "corrected" else ())
            s.add_form(x["clip"], f, x.get("source", ""))
        return s


# ---------------------------------------------------------------------------------------------- votes
class VoteCache:
    """every vote appended to a JSONL file as it arrives, so a stopped run re-sends only what is missing.
    ERROR votes are not reused."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.votes: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            for x in self.path.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    d = json.loads(x)
                    self.votes[d["key"]] = d["vote"]

    def get(self, key: str):
        v = self.votes.get(key)
        return None if v is None or v.get("verdict") == "ERROR" else v

    def put(self, key: str, vote: dict) -> None:
        with self._lock:
            self.votes[key] = vote
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "vote": vote}, ensure_ascii=False) + "\n")


def vote_key(judge_name: str, prompt: str, k: int) -> str:
    return hashlib.sha256(json.dumps([judge_name, prompt, k], ensure_ascii=False).encode()).hexdigest()[:24]


def judge_prompts(judge, prompts: list[str], cache: VoteCache | None = None, retry_rounds: int = 3) -> list[dict]:
    """`judge.votes` independent votes per prompt (judge.one), combined (ACCEPT only if every vote accepts).
    Raises RuntimeError if any vote is still an ERROR after the retry rounds (nothing may be scored then)."""
    cache = cache or VoteCache()
    keys = [[vote_key(judge.name, p, k) for k in range(judge.votes)] for p in prompts]
    flat = [(key, p) for p, ks in zip(prompts, keys, strict=True) for key in ks]
    for _ in range(retry_rounds + 1):
        todo = [(key, p) for key, p in flat if cache.get(key) is None]
        if not todo:
            break

        def run(item):
            key, p = item
            cache.put(key, judge.one(p))

        with ThreadPoolExecutor(max(1, getattr(judge, "workers", 8))) as ex:
            list(ex.map(run, todo))
    left = [key for key, _ in flat if cache.get(key) is None]
    if left:
        raise RuntimeError(
            f"{len(left)} judge votes failed after {retry_rounds} retry rounds; nothing was added. "
            "Run again to retry (votes already received are kept in the vote cache)."
        )
    return [combine([cache.get(k) for k in ks]) for ks in keys]


# ---------------------------------------------------------------------------------------------- adding a model
@dataclass
class AddReport:
    model: str
    regions: int = 0
    covered: int = 0
    reused: int = 0
    judged: int = 0
    requests: int = 0
    new_forms: int = 0
    verdicts: list[dict] = field(default_factory=list)


def plan_model(shared: SharedLattice, clips: Iterable[tuple], reuse_rejected: bool = True) -> tuple[list, list, list]:
    """clips: (clip_id, reference, hypothesis). -> (regions covered by the lattice, regions already rejected for an
    earlier model, regions to judge), each [(clip_id, ref, hyp, case)]"""
    cov, reused, todo = [], [], []
    for clip, ref, hyp in clips:
        ref = ref if isinstance(ref, str) else ""
        hyp = hyp if isinstance(hyp, str) else ""
        _, _, cases = find_regions(ref, hyp, shared.profile)
        lat_s = shared.lattice(clip, ref)
        for c in cases:
            c.covered = covered(lat_s, c.tok_start, c.tok_end, c.hyp)
            if c.covered:
                cov.append((str(clip), ref, hyp, c))
            elif reuse_rejected and (str(clip), c.tok_start, c.tok_end, tuple(c.hyp)) in shared.rejected:
                reused.append((str(clip), ref, hyp, c))
            else:
                todo.append((str(clip), ref, hyp, c))
    return cov, reused, todo


def add_model(
    shared: SharedLattice,
    model: str,
    clips: Iterable[tuple],
    judge,
    cache: VoteCache | None = None,
    retry_rounds: int = 3,
    reuse_rejected: bool = True,
) -> AddReport:
    """Judge a new model's regions that the shared lattice does not cover yet and add the verdicts' forms.
    clips: (clip_id, reference, hypothesis) for this model. judge: GeminiJudge (or an object with .name, .votes,
    .prompt(case, ref, hyp) and .one(prompt))."""
    if model in shared.models:
        raise ValueError(f"{model!r} is already in the shared lattice")
    if shared.method not in (None, "judge"):
        raise ValueError(f"the store was built with the {shared.method!r} method: use add_model_verified")
    if shared.judge and shared.judge != judge.name:
        raise ValueError(f"judge {judge.name} differs from the shared lattice's ({shared.judge}): start a new lattice")
    if getattr(judge, "profile", shared.profile) != shared.profile:
        raise ValueError(f"judge profile {judge.profile} differs from the shared lattice's ({shared.profile})")
    cov, reused, todo = plan_model(shared, list(clips), reuse_rejected)  # checked against the lattice BEFORE adding
    prompts = [judge.prompt(c, ref, hyp) for _, ref, hyp, c in todo]
    verdicts = judge_prompts(judge, prompts, cache, retry_rounds) if prompts else []
    rep = AddReport(
        model,
        regions=len(cov) + len(reused) + len(todo),
        covered=len(cov),
        reused=len(reused),
        judged=len(todo),
        requests=len(todo) * judge.votes,
    )
    items = list(zip(todo, verdicts, strict=True)) + [
        (r, shared.rejected[(r[0], r[3].tok_start, r[3].tok_end, tuple(r[3].hyp))]) for r in reused
    ]
    for (clip, _, _, c), v in items:
        form, charged, cf = outcome(c, v)
        if form and shared.add_form(clip, form, model):
            rep.new_forms += 1
        shared.add_rejected(clip, c, v, model)
        rep.verdicts.append(
            dict(
                clip=clip,
                tok=[c.tok_start, c.tok_end],
                ref=list(c.ref),
                hyp=list(c.hyp),
                errors_before=c.errors,
                charged=charged,
                corrected_form=list(cf) if cf else None,
                **{k: v.get(k) for k in ("verdict", "category", "scope", "reference_suspect", "reason", "votes")},
            )
        )
    for clip, _, _, c in cov:
        rep.verdicts.append(
            dict(
                clip=clip,
                tok=[c.tok_start, c.tok_end],
                ref=list(c.ref),
                hyp=list(c.hyp),
                errors_before=c.errors,
                charged=0,
                corrected_form=None,
                verdict="COVERED",
            )
        )
    shared.judge = judge.name
    shared.method = "judge"
    shared.models.append(model)
    return rep
