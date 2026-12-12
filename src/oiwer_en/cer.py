"""OI-CER: character error rate against the lattice, as on the Voice Arena boards (Hindi v6, US English).

The model text is aligned to the lattice; the reference words on the chosen path are joined by spaces (the aligned
reference). OI-CER = character edit distance between the aligned reference and the normalised model text, divided by
the characters of the aligned reference (spaces included).
"""

from __future__ import annotations

from dataclasses import dataclass

from .align import score as _align
from .lattice import Lattice

try:  # optional speed-up, same result
    from rapidfuzz.distance import Levenshtein as _Lev

    def char_distance(a: str, b: str) -> int:
        return _Lev.distance(a, b)

except ImportError:  # pragma: no cover - exercised when rapidfuzz is absent

    def char_distance(a: str, b: str) -> int:
        """Levenshtein distance between two strings (insert, delete, substitute = 1)"""
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


@dataclass(frozen=True)
class CharScore:
    errors: int  # character edits
    chars: int  # characters of the aligned reference

    @property
    def oicer(self) -> float:
        """errors / chars in percent (0.0 when chars is 0)"""
        return 100.0 * self.errors / self.chars if self.chars else 0.0


def aligned_reference(hyp: list[str], lat: Lattice) -> str:
    """the reference words on the path the model text is aligned to (every word weighs 1, as the OI-WER search)"""
    keep = lat.unit_weights
    lat.unit_weights = True
    try:
        r = _align(hyp, lat, align=True)
    finally:
        lat.unit_weights = keep
    return " ".join(o.ref for o in r.ops if o.op in "csd")


def char_score(hyp: list[str], lat: Lattice) -> CharScore:
    ref = aligned_reference(hyp, lat)
    return CharScore(char_distance(ref, " ".join(hyp)), len(ref))
