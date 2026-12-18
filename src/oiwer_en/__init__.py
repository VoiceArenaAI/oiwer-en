"""oiwer_en: English OI-WER (Orthographically Informed Word Error Rate) with an LLM-judged shared lattice.

    from oiwer_en import oicer, score
    lattice = [["so"], ["we're", "we are"], ["leaving"], ["at"], ["two thirty", "2:30"]]
    s = score("So we are leaving at 2:30", lattice)
    s.errors, s.n, s.oiwer            # 0, 6, 0.0
    oicer("So we are leaving at 2:30", lattice).oicer   # 0.0, the character error rate on the same lattice

The reference is a lattice: one slot per reference word, and every other accepted written form of the same spoken
words is a form over exactly the slots it covers. Extra forms enter only after an LLM verdict and are shared by every
model scored on the clip: by default (verified.py) the base lattice is built from the reference and every model's
output, and each form is verified by majority vote; the 0.1 method judges each model's differences in turn
(judge.py, shared.py). The score is the minimum-error path through the lattice; N = the reference words on that path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from . import search as _search
from .align import score as _align
from .builder import BuildOptions, add_judge_forms, build
from .cer import CharScore, char_score
from .judge import MODEL as JUDGE_MODEL
from .judge import PROMPT_VERSION, GeminiJudge, build_prompt, combine, corrected_form, outcome, prompt_template
from .lattice import Lattice, Slot, Span, in_lattice, lattice_list, plain_lattice
from .normalize import normalize
from .regions import Case, covered, find_regions
from .shared import AddReport, SharedLattice, VoteCache, add_model, judge_prompts, plan_model
from .verified import AnswerCache, VerifyReport, add_model_verified, build_base, word_pieces

__version__ = "0.1.0"

__all__ = [
    "JUDGE_MODEL",
    "PROMPT_VERSION",
    "AddReport",
    "AnswerCache",
    "BuildOptions",
    "Case",
    "CharScore",
    "GeminiJudge",
    "Lattice",
    "Score",
    "SharedLattice",
    "Slot",
    "Span",
    "VerifyReport",
    "VoteCache",
    "__version__",
    "add_judge_forms",
    "add_model",
    "add_model_verified",
    "build_base",
    "build_lattice",
    "build_prompt",
    "combine",
    "corpus_cer",
    "corpus_score",
    "corrected_form",
    "covered",
    "from_json",
    "from_list",
    "in_lattice",
    "judge_prompts",
    "normalize",
    "oicer",
    "outcome",
    "plain_wer",
    "plan_model",
    "prompt_template",
    "regions",
    "score",
    "to_json",
    "to_list",
    "word_pieces",
]


@dataclass(frozen=True)
class Score:
    errors: int  # insertions + deletions + substitutions on the best path
    n: int  # reference words on the best path
    ins: int
    dels: int
    subs: int

    @property
    def oiwer(self) -> float:
        """errors / N in percent (0.0 when N is 0)"""
        return 100.0 * self.errors / self.n if self.n else 0.0


def build_lattice(reference: str, profile: str = "en-US", accepted=None) -> Lattice:
    """the lattice of a reference: one slot per normalised reference word, plus judge forms
    accepted = [(tok_start, tok_end, words)] or [(tok_start, tok_end, words, "corrected")] (offsets in reference words).
    The profile ("en-US" / "en-IN") selects the judge prompt; the base lattice is the same for both."""
    return build(reference, BuildOptions(profile=profile), accepted=accepted)


def regions(reference: str, hypothesis: str, lattice: Lattice | None = None, profile: str = "en-US") -> list[Case]:
    """the regions where the model text differs from the reference words (one judge call each). With a (shared)
    lattice, each region's .covered says whether its model words are already a path through that lattice."""
    _, _, cases = find_regions(reference, hypothesis, profile)
    if lattice is not None:
        for c in cases:
            c.covered = covered(lattice, c.tok_start, c.tok_end, c.hyp)
    return cases


def to_list(lattice: Lattice) -> list[list[str]]:
    """the lattice as a list of slots, each a list of accepted strings (the Hindi OI-WER / voi_oiwer format)"""
    return lattice_list(lattice)


def from_list(reference_lists: list[list[str]], normalize_forms: bool = True) -> list[list[str]]:
    """a hand-written list lattice made ready for scoring: each form normalised as the model text is"""
    if not normalize_forms:
        return [list(s) for s in reference_lists]
    return [[" ".join(normalize(f)) for f in slot] for slot in reference_lists]


def to_json(lattice) -> str:
    return json.dumps(to_list(lattice) if isinstance(lattice, Lattice) else lattice, ensure_ascii=False)


def from_json(s: str, normalize_forms: bool = True) -> list[list[str]]:
    return from_list(json.loads(s), normalize_forms)


def score(hypothesis: str, lattice, normalize_lattice: bool = True) -> Score:
    """OI-WER of one model text.
    lattice: a Lattice (build_lattice / SharedLattice.lattice), a list lattice [[form, ...], ...] (one list of accepted
    strings per slot, "" = the slot may be skipped), or a reference string (its base lattice).
    A list lattice's forms are normalised first unless normalize_lattice=False."""
    if isinstance(lattice, str):
        lattice = build(lattice)
    lst = (
        lattice_list(lattice)
        if isinstance(lattice, Lattice)
        else (from_list(lattice) if normalize_lattice else lattice)
    )
    e, n, ins, dels, subs = _search.score(normalize(hypothesis), lst)
    return Score(e, n, ins, dels, subs)


def plain_wer(hypothesis: str, reference: str) -> Score:
    """plain WER with the same normaliser (one single-form slot per reference word), for comparison"""
    r = _align(normalize(hypothesis), plain_lattice(normalize(reference)))
    return Score(r.errors, r.n, r.ins, r.dels, r.subs)


def corpus_score(scores) -> Score:
    """corpus OI-WER = sum of errors / sum of N"""
    t = [0, 0, 0, 0, 0]
    for s in scores:
        for i, x in enumerate((s.errors, s.n, s.ins, s.dels, s.subs)):
            t[i] += x
    return Score(*t)


def oicer(hypothesis: str, lattice, normalize_lattice: bool = True) -> CharScore:
    """OI-CER of one model text: character edits between the aligned reference (the reference words on the path the
    model text is aligned to, joined by spaces) and the normalised model text, over the aligned reference characters.
    lattice: as for score()."""
    if isinstance(lattice, str):
        lattice = build(lattice)
    elif not isinstance(lattice, Lattice):
        lattice = Lattice.from_lists(from_list(lattice) if normalize_lattice else lattice)
    return char_score(normalize(hypothesis), lattice)


def corpus_cer(scores) -> CharScore:
    """corpus OI-CER = sum of character edits / sum of aligned reference characters"""
    e = c = 0
    for s in scores:
        e, c = e + s.errors, c + s.chars
    return CharScore(e, c)
