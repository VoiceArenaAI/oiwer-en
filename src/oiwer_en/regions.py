"""Regions: the parts of a clip where the model output differs from every path in the lattice (one judge call each).

A case covers whole reference slots (so an accepted form can become a span edge over exactly those slots) and the
model tokens aligned to them. Pure insertions are anchored to the previous reference slot (or the next one at the
start), so an accepted insertion becomes 'previous word + inserted words'.

`ref` holds the reference words on the best path through the region; `canon` keeps the reference words of the slots.

Positions are offsets in the canonical reference tokens (slot.forms[0] concatenated), which do not depend on which
forms the lattice has, so a verdict stays valid when other forms are added.
"""

from __future__ import annotations

from dataclasses import dataclass

from .align import Result
from .lattice import Lattice


@dataclass
class Case:
    tok_start: int
    tok_end: int
    ref: tuple  # reference words on the best path through the region
    canon: tuple  # canonical reference words of the region's slots
    hyp: tuple
    left: tuple
    right: tuple
    errors: int
    hyp_left: tuple = ()
    hyp_right: tuple = ()
    hyp_shown: str = ""  # model words as written: hyphenated words keep their hyphen ("co-workers")
    ref_shown: str = ""  # reference words for the judge: every copy of a repeat group, extra copies in [ ]
    covered: bool | None = None  # set by oiwer_en.regions(): already a path through the given (shared) lattice


def slot_offsets(lat: Lattice) -> list[int]:
    offs = [0]
    for s in lat.slots:
        offs.append(offs[-1] + len(s.forms[0]))
    return offs


def _repeat_runs(lat: Lattice) -> list[tuple[int, int]]:
    """maximal runs of >= 2 adjacent identical copies of a 1-4 slot unit, as (first slot, last slot)"""
    w = [tuple(s.forms[0]) for s in lat.slots]
    K, out = len(w), []
    for p in (1, 2, 3, 4):
        i = 0
        while i + 2 * p <= K:
            unit = w[i : i + p]
            if not all(unit) or (p > 1 and len(set(unit)) == 1):
                i += 1
                continue
            r = 1
            while w[i + r * p : i + (r + 1) * p] == unit:
                r += 1
            if r >= 2:
                out.append((i, i + r * p - 1))
                i += r * p - p + 1
            else:
                i += 1
    return out


def _slot_range(op, lat: Lattice):
    if op.meta is None:
        return None
    k, f, _ = op.meta
    if f < 0:
        sp = lat.spans[-f - 1]
        return sp.start, sp.end - 1
    return k, k


def extract_cases(res: Result, lat: Lattice, context: int = 6, hyp_joins: list[bool] | None = None) -> list[Case]:
    """hyp_joins (from normalize_with_joins on the model text): token j and j+1 were one hyphenated word."""
    ops = res.ops
    hpos, j = [], 0  # hypothesis token index of each op (None for deletions)
    for o in ops:
        if o.op in "csif":
            hpos.append(j)
            j += 1
        else:
            hpos.append(None)
    rng = [_slot_range(o, lat) for o in ops]
    err = [i for i, o in enumerate(ops) if o.op in "sdi"]
    if not err:
        return []
    # 1. raw runs of error ops (free tokens may sit between them)
    runs, cur = [], [err[0]]
    for i in err[1:]:
        if all(ops[k].op == "f" for k in range(cur[-1] + 1, i)):
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    # 2. slot range per run
    regions = []
    for run in runs:
        rs = [rng[i] for i in run if rng[i] is not None]
        if not rs:  # only insertions: anchor to a neighbouring slot
            prev = next((rng[k] for k in range(run[0] - 1, -1, -1) if rng[k] is not None), None)
            nxt = next((rng[k] for k in range(run[-1] + 1, len(ops)) if rng[k] is not None), None)
            anchor = prev or nxt
            if anchor is None:  # empty lattice: nothing to attach to
                continue
            rs = [anchor]
        regions.append([min(a for a, _ in rs), max(b for _, b in rs)])
    # 3. merge overlapping / touching-through-insertions regions
    regions.sort()
    merged = []
    for a, b in regions:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    # 4. a region that touches a repeat run in the reference ("i i", "it was it was", "no no no no") is widened to
    #    the whole run, so all copies are judged together (judged one copy at a time, each copy could be accepted as
    #    a repeat and the word would vanish). Then merge again.
    runs = _repeat_runs(lat)
    for reg in merged:
        changed = True
        while changed:
            changed = False
            for s0, s1 in runs:
                if s0 <= reg[1] and s1 >= reg[0] and (s0 < reg[0] or s1 > reg[1]):
                    reg[0], reg[1] = min(reg[0], s0), max(reg[1], s1)
                    changed = True
    merged.sort()
    m2 = []
    for a, b in merged:
        if m2 and a <= m2[-1][1]:
            m2[-1][1] = max(m2[-1][1], b)
        else:
            m2.append([a, b])
    merged = m2
    offs = slot_offsets(lat)
    canon = lat.canonical_tokens()
    cases = []
    taken = -1
    for a, b in merged:
        idx = [i for i, r in enumerate(rng) if r is not None and r[0] <= b and r[1] >= a]
        lo, hi = min(idx), max(idx)
        # take insertions that touch the region on either side; one already taken by the region before stays there
        # (an extra word between two regions is judged and charged in one of them only)
        while lo > 0 and ops[lo - 1].op in "if" and lo - 1 > taken:
            lo -= 1
        while hi + 1 < len(ops) and ops[hi + 1].op in "if":
            hi += 1
        taken = hi
        hyp = tuple(o.hyp for o in ops[lo : hi + 1] if o.op in "csi")
        shown = ""
        prev_hp = -2
        for k in range(lo, hi + 1):
            if ops[k].op in "csi":
                hp = hpos[k]
                joined = bool(shown) and hyp_joins is not None and hp > 0 and hyp_joins[hp - 1] and prev_hp == hp - 1
                shown += (("" if shown.endswith("-") else "-") if joined else (" " if shown else "")) + ops[k].hyp
                prev_hp = hp
        path = tuple(o.ref for o in ops[lo : hi + 1] if o.op in "csd")
        # a repeat group is shown with ALL its reference copies, the optional ones in [ ], so the judge knows the
        # speaker said it more than once (only lattices with "repeat" slots have them)
        rs, done = [], set()
        for o in ops[lo : hi + 1]:
            if o.op not in "csd":
                continue
            k = o.meta[0] if o.meta is not None and o.meta[1] >= 0 else None
            if k is not None and lat.slots[k].cls in ("repeat", "repeat_phrase"):
                if k not in done:
                    done.add(k)
                    s = lat.slots[k]
                    unit, copies = s.forms[-1], len(s.forms[0]) // max(len(s.forms[-1]), 1)
                    rs.append(" ".join(unit) + "".join(f" [{' '.join(unit)}]" for _ in range(copies - 1)))
                continue
            rs.append(o.ref)
        ref_shown = " ".join(rs)
        errors = sum(o.cost for o in ops[lo : hi + 1] if o.op in "sdi")
        if errors == 0:
            continue
        ts, te = offs[a], offs[b + 1]
        hl = tuple(o.hyp for o in ops[:lo] if o.op in "csif")[-context:]
        hr = tuple(o.hyp for o in ops[hi + 1 :] if o.op in "csif")[:context]
        cases.append(
            Case(
                ts,
                te,
                path,
                tuple(canon[ts:te]),
                hyp,
                tuple(canon[max(0, ts - context) : ts]),
                tuple(canon[te : te + context]),
                errors,
                hl,
                hr,
                shown,
                ref_shown,
            )
        )
    return cases


def find_regions(reference: str, hypothesis: str, profile: str = "en-US") -> tuple:
    """the base lattice (reference words only), its alignment with the model text, and the difference regions"""
    from .align import score
    from .builder import BuildOptions, build
    from .normalize import normalize, normalize_with_joins

    lat0 = build(reference, BuildOptions(profile=profile))
    r0 = score(normalize(hypothesis), lat0)
    return lat0, r0, extract_cases(r0, lat0, hyp_joins=normalize_with_joins(hypothesis)[1])


def covered(lat: Lattice, a: int, b: int, hyp) -> bool:
    """True if the model words of a region are exactly one path through the (shared) lattice from slot a to slot b,
    using its slots and the judge forms that lie inside a..b. Words compared exactly, dash included. A judge form that
    crosses a or b does not count (the region is then judged). For the base lattice slot index = token offset (one word
    a slot)."""
    hyp = tuple(hyp)
    reach: dict[int, set[int]] = {a: {0}}
    for k in range(a, b):
        for p in reach.get(k, ()):
            for f in lat.slots[k].forms:
                if hyp[p : p + len(f)] == tuple(f):
                    reach.setdefault(k + 1, set()).add(p + len(f))
            for sp in lat.spans:
                if sp.start == k and sp.end <= b:
                    for f in sp.forms:
                        if hyp[p : p + len(f)] == tuple(f):
                            reach.setdefault(sp.end, set()).add(p + len(f))
    return len(hyp) in reach.get(b, set())
