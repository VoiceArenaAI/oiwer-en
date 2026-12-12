"""Reference text -> lattice.

The base lattice is the normalised reference words, one required slot per word: no word table and no rule makes a
different form correct. Every other accepted form comes from a judge verdict (judge.py) and is added as a span edge
over exactly the reference slots of its region (add_judge_forms).
"""

from __future__ import annotations

from dataclasses import dataclass

from .lattice import Lattice, Slot, Span
from .normalize import normalize_full

VERSION_LLM = "en-oiwer-llm-0.2.0"
PROFILES = ("en-US", "en-IN")


@dataclass
class BuildOptions:
    profile: str = "en-US"  # "en-US" | "en-IN": selects the judge prompt; the base lattice is the same


def build(reference: str, options: BuildOptions | None = None, accepted=None) -> Lattice:
    """accepted: [(tok_start, tok_end, form)] or [(tok_start, tok_end, form, "corrected")]: judge forms for this clip.
    tok_start / tok_end are offsets in the normalised reference words."""
    opt = options or BuildOptions()
    if opt.profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, not {opt.profile!r}")
    toks = normalize_full(reference or "")[0]
    lat = Lattice([Slot([(t,)], 1, "word") for t in toks], [], ref_text=reference or "", version=VERSION_LLM)
    if accepted:
        add_judge_forms(lat, accepted)
    return lat


def add_judge_forms(lat: Lattice, accepted) -> int:
    """Add judge forms as span edges over whole slots. Returns how many could not be placed (a region not on slot
    boundaries)."""
    offs = [0]
    for s in lat.slots:
        offs.append(offs[-1] + len(s.forms[0]))
    start_at = {o: k for k, o in enumerate(offs[:-1])}
    end_at = {o: k for k, o in enumerate(offs) if k > 0}
    items = list(accepted)
    missed = 0
    for item in items:
        ts, te, form = item[:3]
        cls = "corrected" if len(item) > 3 and item[3] == "corrected" else "judge"  # REJECT with a corrected text
        if ts not in start_at or te not in end_at or te <= ts:
            missed += 1
            continue
        a, b = start_at[ts], end_at[te]
        form = tuple(form)
        sp = next((x for x in lat.spans if x.start == a and x.end == b and x.cls == cls), None)
        if sp is None:
            lat.spans.append(Span(a, b, [form], cls, ["LLM judge"]))
        elif form not in sp.forms:
            sp.forms.append(form)
    lat._compiled = None
    return missed
