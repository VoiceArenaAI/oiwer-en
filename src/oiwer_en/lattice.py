"""Lattice data structure.

A lattice is a graph. Nodes are the gaps between slots (0..K). Each slot k is a set of edge paths from node k to node
k+1, one path per accepted form (a form is a tuple of tokens; the empty tuple () means the slot may be skipped).
A span is an extra edge from node a to node b > a+1 that covers several slots with one joined form (alright for
all right, it's for it is). Slots are never merged, so the reference words never change.

    n_canonical = sum(slot.req)      the number of reference words

Scoring uses the list form of the lattice (`lattice_list`): one list of accepted strings per slot, the format of the
Hindi OI-WER / voi_oiwer lattices.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

Form = tuple  # tuple[str, ...]


@dataclass
class Slot:
    forms: list[Form]  # forms[0] = canonical (the reference words)
    req: int  # reference words in this slot (0 = optional slot)
    cls: str = "word"
    prov: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"forms": [list(f) for f in self.forms], "req": self.req, "cls": self.cls, "prov": self.prov}


@dataclass
class Span:
    start: int  # first slot covered
    end: int  # one past the last slot covered
    forms: list[Form]
    cls: str = "span"  # "judge" (accepted model words) | "corrected" (a rejected region, corrected)
    prov: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "from": self.start,
            "to": self.end,
            "forms": [list(f) for f in self.forms],
            "cls": self.cls,
            "prov": self.prov,
        }


@dataclass
class Lattice:
    slots: list[Slot]
    spans: list[Span] = field(default_factory=list)
    ref_text: str = ""
    version: str = ""
    unit_weights: bool = False  # aligner only: every word of every form costs 1, as in the list search (search.py)
    _compiled: object = field(default=None, repr=False, compare=False)

    @property
    def n_canonical(self) -> int:
        return sum(s.req for s in self.slots)

    def canonical_tokens(self) -> list[str]:
        return [t for s in self.slots for t in s.forms[0]]

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {
            "ref_text": self.ref_text,
            "n_canonical": self.n_canonical,
            "version": self.version,
            "slots": [s.to_dict() for s in self.slots],
            "spans": [s.to_dict() for s in self.spans],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> Lattice:
        slots = [
            Slot([tuple(f) for f in s["forms"]], int(s["req"]), s.get("cls", "word"), list(s.get("prov", [])))
            for s in d["slots"]
        ]
        spans = [
            Span(
                int(s["from"]),
                int(s["to"]),
                [tuple(f) for f in s["forms"]],
                s.get("cls", "span"),
                list(s.get("prov", [])),
            )
            for s in d.get("spans", [])
        ]
        lat = cls(slots, spans, d.get("ref_text", ""), d.get("version", ""))
        if "n_canonical" in d and int(d["n_canonical"]) != lat.n_canonical:
            raise ValueError("n_canonical does not match the slots")
        return lat

    @classmethod
    def from_json(cls, s: str) -> Lattice:
        return cls.from_dict(json.loads(s))

    @classmethod
    def from_lists(cls, reference_lists: list[list[str]]) -> Lattice:
        """voi_oiwer-style input: one list of accepted strings per slot ('' = may be empty). Each slot counts as
        len(first form) required words, as in voi_oiwer."""
        slots = []
        for forms in reference_lists:
            fs = [tuple(f.split()) for f in forms]
            req = len(fs[0]) if fs else 0
            slots.append(Slot(fs, req))
        return cls(slots)

    # ------------------------------------------------------------------ export
    def to_sclite(self) -> str:
        """NIST sclite / GLM-style alternation: { a / b / @ } where @ = empty. Spans are written as an
        alternation over the covered region."""
        out, k = [], 0
        starts = {}
        for sp in self.spans:
            starts.setdefault(sp.start, []).append(sp)
        while k < len(self.slots):
            sps = starts.get(k)
            if sps:
                end = max(sp.end for sp in sps)
                inner = " ".join(_alt(s) for s in self.slots[k:end])
                alts = [inner] + [" ".join(f) or "@" for sp in sps for f in sp.forms]
                out.append("{ " + " / ".join(alts) + " }")
                k = end
                continue
            out.append(_alt(self.slots[k]))
            k += 1
        return " ".join(out)


def _alt(s: Slot) -> str:
    if len(s.forms) == 1 and s.forms[0]:
        return " ".join(s.forms[0])
    return "{ " + " / ".join(" ".join(f) or "@" for f in s.forms) + " }"


def plain_lattice(tokens: list[str]) -> Lattice:
    """one required single-form slot per token: OI-WER on this lattice = plain WER on the same normalisation"""
    return Lattice([Slot([(t,)], 1) for t in tokens])


# ---- the lattice as a list of slots, each a list of accepted forms (the Hindi OI-WER / voi_oiwer lattice format).
# This is what the search (search.py) scores.
def _key(t):  # words are compared exactly, dash included
    return t


def lattice_list(lat):
    """the lattice as a list of slots, each a list of accepted forms (as the Hindi OI-WER lattice): one slot per
    reference word; the words a judge form covers become one slot (reference words joined + the accepted forms); a
    slot whose form may be empty is joined to the slot before it (or after it, at the start), as Hindi writes
    "ई हाँ" / "हाँ" for an optional sound"""
    canon = [" ".join(sl.forms[0]) for sl in lat.slots]
    groups = []  # [start, end] slot ranges covered by judge forms, merged
    for sp in sorted(lat.spans, key=lambda x: (x.start, x.end)):
        if groups and sp.start < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], sp.end)
        else:
            groups.append([sp.start, sp.end])
    out, k, gi = [], 0, 0
    while k < len(lat.slots):
        if gi < len(groups) and groups[gi][0] == k:
            a, b = groups[gi]
            # EVERY path from slot a to slot b becomes a form of the merged slot, so overlapping judge forms combine
            # (e.g. "mm-hmm those" + "i i")
            paths: dict[int, list[str]] = {a: [""]}
            for k2 in range(a, b):
                for ph in paths.get(k2, []):
                    for f in lat.slots[k2].forms:
                        paths.setdefault(k2 + 1, []).append(" ".join(w for w in (ph, " ".join(f)) if w))
                    for sp in lat.spans:
                        if sp.start == k2 and sp.end <= b:
                            for f in sp.forms:
                                paths.setdefault(sp.end, []).append(" ".join(w for w in (ph, " ".join(f)) if w))
                paths[k2 + 1] = list(dict.fromkeys(paths.get(k2 + 1, [])))
                assert len(paths[k2 + 1]) <= 100000, "too many paths in one merged slot"
            out.append(list(dict.fromkeys([" ".join(canon[a:b])] + paths[b])))
            k, gi = b, gi + 1
        else:
            out.append(list(dict.fromkeys(" ".join(f) for f in lat.slots[k].forms)))
            k += 1
    i = 0  # no empty forms: join an optional slot to a neighbour
    while i < len(out):
        if "" in out[i] and len(out) > 1:
            j = i - 1 if i > 0 else i + 1
            x, y = (out[j], out[i]) if j < i else (out[i], out[j])
            out[min(i, j)] = list(dict.fromkeys(" ".join(w for w in (u, v) if w) for u in x for v in y))
            del out[max(i, j)]
            i = max(min(i, j), 0)
        else:
            i += 1
    return out


def in_lattice(tokens, lst):
    """True if the token list is exactly one path through the list lattice"""
    ok = {0}
    for slot in lst:
        nxt = set()
        for p in ok:
            for f in slot:
                w = f.split()
                if [_key(t) for t in tokens[p : p + len(w)]] == [_key(t) for t in w]:  # exact, dash included
                    nxt.add(p + len(w))
        ok = nxt
    return len(tokens) in ok
