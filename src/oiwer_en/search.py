"""The lattice search: the minimum-error path through a list lattice, as in the Hindi OI-WER scorer.

  - the lattice is a list of slots, each a list of forms (strings of words; "" = the slot may be skipped);
  - each slot's forms are a word trie and the model text is aligned to the best path through the whole lattice: every
    form of every slot is tried (no form is picked before aligning);
  - insertion, deletion and substitution cost 1 each;
  - ties (same errors) go to the path with MORE reference words;
  - N = the reference words on the chosen path (so it can differ between models).

Words are compared exactly, dash included. The tokens must already be normalised (oiwer_en.normalize).

score(hyp_tokens, lattice_list) -> (errors, ref_words, ins, dels, subs)
"""

from __future__ import annotations

import numpy as np

K = 1000  # cost = K * errors - ref_words  (ref_words < K)
INF = np.int64(1) << 50


def score(hyp: list[str], lattice: list[list[str]]):
    h = list(hyp)
    n = len(h)
    idx = np.arange(n + 1)
    insc = np.full(n, K, dtype=np.int64)
    P = np.concatenate([[0], np.cumsum(insc)])
    Pn = P // K
    hv = np.array(h, dtype=object)

    def close(st):  # insertions after reaching the node
        c, ci, cd, cs = st
        v = c - P
        m = np.minimum.accumulate(v)
        arg = np.maximum.accumulate(np.where(v == m, idx, 0))
        return m + P, ci[arg] + Pn - Pn[arg], cd[arg], cs[arg]

    def step(st, t):  # consume reference word t: deletion (stay) or match / substitution (advance)
        c, ci, cd, cs = st
        dele = c + (K - 1)
        eq = np.zeros(n + 1, dtype=bool)
        eq[1:] = hv == t
        adv = np.full(n + 1, INF)
        adv[1:] = c[:-1] + np.where(eq[1:], -1, K - 1)
        u = dele <= adv
        sh = lambda a: np.concatenate([[0], a[:-1]])  # noqa: E731
        return close(
            (
                np.where(u, dele, adv),
                np.where(u, ci, sh(ci)),
                np.where(u, cd + 1, sh(cd)),
                np.where(u, cs, sh(cs) + (~eq).astype(np.int64)),
            )
        )

    def better(a, b):
        if a is None:
            return b
        w = b[0] < a[0]
        return tuple(np.where(w, y, x) for x, y in zip(a, b, strict=True))

    z = np.zeros(n + 1, dtype=np.int64)
    c0 = np.full(n + 1, INF)
    c0[0] = 0
    cur = close((c0, z, z, z))
    for slot in lattice:
        trie: dict = {}
        for f in slot:
            node = trie
            for t in f.split():
                node = node.setdefault(t, {})
            node[None] = True
        end = None
        stack = [(trie, cur)]
        while stack:
            node, st = stack.pop()
            if None in node:
                end = better(end, st)
            for t, ch in node.items():
                if t is not None:
                    stack.append((ch, step(st, t)))
        cur = end if end is not None else cur
    cost = int(cur[0][n])
    e = -(-cost // K)
    r = K * e - cost
    return e, r, int(cur[1][n]), int(cur[2][n]), int(cur[3][n])
