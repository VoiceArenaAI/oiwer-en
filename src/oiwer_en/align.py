"""Aligner: minimum-error path through a Lattice object, with the alignment (one Op per word).

It is used to find the regions where a model differs from the reference (regions.py) and for plain WER. The OI-WER
score itself comes from the list search (search.py).

Dynamic programme over (node, j) where node = gap between slots and j = number of hypothesis tokens used.
    cost vector per node, length m+1 (m = hypothesis tokens)
    token step   new[j] = min(old[j] + w            (delete reference token, weight w),
                              old[j-1] + (0 if t == h_j else w))   (match / substitute)
    close        new[j] = min(new[j], new[j-1] + 1)                (insert hypothesis token)
    node         min over every incoming form and span

Weights. A form's token weights add up to max(len(form), slot req), so dropping or getting wrong a short form
("$112") costs what the full reference words ("a hundred and twelve dollars") would. The extra weight goes on the
first token with a digit, else the first token. Normal words have weight 1, so plain lattices give plain WER.
With Lattice.unit_weights every word weighs 1 (the count of the list search).

Ties. Costs are kept as errors * SCALE + (number of non-canonical forms and spans used), so among paths with the same
number of errors the one closest to the reference words wins; then canonical form first, other forms, spans;
match > sub > del > ins. The alignment is deterministic and the error count never depends on ties.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lattice import Lattice

SCALE = 1 << 16
_INF = 1 << 50


def match_key(t: str) -> str:
    """words are compared exactly, dash included ("so-" vs "so" is a difference the judge decides)"""
    return t


def insertion_costs(hyp: list[str]) -> np.ndarray:
    """ins[j] for j = 1..m (ins[0] unused = 0): every inserted word costs 1"""
    ins = np.full(len(hyp) + 1, SCALE, dtype=np.int64)
    ins[0] = 0
    return ins


def form_weights(form: tuple, req: int, cls: str = "") -> tuple[int, ...]:
    """a form shorter than the words it covers carries their full weight ("2024" for "twenty twenty four" weighs 3).
    Not a judge's corrected form (cls "corrected"): it already left out only the words the judge allowed to drop, so
    each of its words weighs 1 ("mill" for "mill uh" costs 1 when missing, not 2)."""
    n = len(form)
    if n == 0:
        return ()
    w = [1] * n
    if req > n and cls != "corrected":
        k = next((i for i, t in enumerate(form) if any(ch.isdigit() for ch in t)), 0)
        w[k] += req - n
    return tuple(w)


@dataclass
class Edge:
    src: int
    dst: int
    form: tuple
    weights: tuple
    kind: str  # 'slot' | 'span'
    index: int  # slot index or span index
    form_index: int
    cls: str
    pen: int = 0  # 1 for a non-canonical form or a span (tie-break only)


def compile_edges(lat: Lattice) -> list[list[Edge]]:
    """incoming edges per node, in tie-break priority order"""
    if lat._compiled is not None and getattr(lat, "_compiled_uw", False) == lat.unit_weights:
        return lat._compiled
    K = len(lat.slots)
    inc: list[list[Edge]] = [[] for _ in range(K + 1)]
    for k, s in enumerate(lat.slots):
        for fi, f in enumerate(s.forms):
            pen = int(len(f) > 0) if s.req == 0 else int(fi > 0)  # optional slot: skipping it is the default
            w = (1,) * len(f) if lat.unit_weights else form_weights(tuple(f), s.req)
            inc[k + 1].append(Edge(k, k + 1, tuple(f), w, "slot", k, fi, s.cls, pen))
    for si, sp in enumerate(lat.spans):
        req = sum(s.req for s in lat.slots[sp.start : sp.end])
        for fi, f in enumerate(sp.forms):
            w = (1,) * len(f) if lat.unit_weights else form_weights(tuple(f), req, sp.cls)
            inc[sp.end].append(Edge(sp.start, sp.end, tuple(f), w, "span", si, fi, sp.cls, 1))
    lat._compiled = inc
    lat._compiled_uw = lat.unit_weights  # a change of unit_weights recompiles
    return inc


@dataclass
class Op:
    op: str  # c (correct) | s (substitution) | d (deletion) | i (insertion)
    hyp: str  # ' ' for deletions
    ref: str  # ' ' for insertions
    cost: int
    meta: tuple | None  # (slot, form, word) for slots; (start_slot, -(span+1), word) for spans; None for insertions
    cls: str = ""


@dataclass
class Result:
    score: float  # percent
    errors: int
    n: int
    ins: int
    dels: int
    subs: int
    free: int  # always 0 (kept for the Result layout)
    ops: list[Op] = field(default_factory=list)

    @property
    def counts(self) -> tuple[int, int, int]:
        return self.ins, self.dels, self.subs


def _close(vec: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P + np.minimum.accumulate(vec - P)


def score(hyp: list[str], lat: Lattice, align: bool = True) -> Result:
    """hyp: normalised hypothesis tokens. Returns errors, N = sum of slot req, and (optionally) the alignment."""
    m = len(hyp)
    inc = compile_edges(lat)
    K = len(lat.slots)
    ins = insertion_costs(hyp)
    P = np.cumsum(ins)
    vocab: dict[str, int] = {}
    key = match_key
    hid = np.array([vocab.setdefault(key(t), len(vocab)) for t in hyp], dtype=np.int64)

    C: list[np.ndarray | None] = [None] * (K + 1)
    pre0 = np.full(m + 1, _INF, dtype=np.int64)
    pre0[0] = 0
    C[0] = _close(pre0, P)
    pre: list[np.ndarray | None] = [None] * (K + 1)
    pre[0] = pre0
    choice: list[np.ndarray | None] = [None] * (K + 1)
    trace: dict[int, list] = {}  # id(edge) -> [(S_i, V_i), ...]
    edge_by_node: list[list[Edge]] = inc

    for v in range(1, K + 1):
        best = None
        arg = None
        for ei, e in enumerate(inc[v]):
            vec = C[e.src] + e.pen if e.pen else C[e.src]
            steps = []
            for t, w in zip(e.form, e.weights, strict=True):
                w = w * SCALE
                tid = vocab.get(key(t), -1)
                sub = np.where(hid == tid, 0, w)
                S = vec + w
                if m:
                    S[1:] = np.minimum(S[1:], vec[:-1] + sub)
                vec = _close(S, P)
                if align:
                    steps.append((S, vec))
            if align:
                trace[(v, ei)] = steps
            if best is None:
                best = vec.copy()
                arg = np.zeros(m + 1, dtype=np.int64)
            else:
                better = vec < best
                if better.any():
                    best = np.where(better, vec, best)
                    arg = np.where(better, ei, arg)
        if best is None:  # no incoming edge (cannot happen for a valid lattice)
            raise ValueError(f"node {v} has no incoming edge")
        pre[v] = best
        C[v] = _close(best, P)
        choice[v] = arg

    errors = int(C[K][m]) // SCALE
    n = lat.n_canonical
    res = Result(score=(100.0 * errors / n) if n else 0.0, errors=errors, n=n, ins=0, dels=0, subs=0, free=0)
    if not align:
        return res

    ops: list[Op] = []
    v, j = K, m
    while v > 0 or j > 0:
        if v == 0 or C[v][j] != pre[v][j]:
            c = int(ins[j]) // SCALE
            ops.append(Op("f" if c == 0 else "i", hyp[j - 1], " ", c, None, "free" if c == 0 else ""))
            j -= 1
            continue
        ei = int(choice[v][j])
        e = edge_by_node[v][ei]
        steps = trace[(v, ei)]
        i = len(e.form)
        while i > 0:
            S, V = steps[i - 1]
            Vp = steps[i - 2][1] if i >= 2 else C[e.src] + e.pen
            meta = (
                (e.index, e.form_index, i - 1)
                if e.kind == "slot"
                else (lat.spans[e.index].start, -(e.index + 1), i - 1)
            )
            if V[j] != S[j]:
                c = int(ins[j]) // SCALE
                ops.append(Op("f" if c == 0 else "i", hyp[j - 1], " ", c, None, "free" if c == 0 else ""))
                j -= 1
                continue
            t, w = e.form[i - 1], e.weights[i - 1]
            if j > 0:
                same = key(hyp[j - 1]) == key(t)
                if S[j] == Vp[j - 1] + (0 if same else w * SCALE):
                    ops.append(Op("c" if same else "s", hyp[j - 1], t, 0 if same else w, meta, e.cls))
                    i -= 1
                    j -= 1
                    continue
            ops.append(Op("d", " ", t, w, meta, e.cls))
            i -= 1
        v = e.src
    ops.reverse()
    for o in ops:
        if o.op == "i":
            res.ins += o.cost
        elif o.op == "d":
            res.dels += o.cost
        elif o.op == "s":
            res.subs += o.cost
        elif o.op == "f":
            res.free += 1
    res.ops = ops
    if res.ins + res.dels + res.subs != errors:  # internal consistency check
        raise AssertionError("alignment cost does not match DP cost")
    return res


def errors_only(hyp: list[str], lat: Lattice) -> tuple[int, int]:
    r = score(hyp, lat, align=False)
    return r.errors, r.n
