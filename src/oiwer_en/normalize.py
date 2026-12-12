"""Text normaliser for English OI-WER.

Applied identically to references and hypotheses. It only removes things that are never speech (markup, timestamps,
speaker labels, non-speech tags, emoji), unifies characters that look the same (apostrophes, dashes, spaces,
fullwidth punctuation), lowercases, and splits text into tokens. It never rewrites words: numbers, contractions,
spellings and compounds are handled by lattice forms (judge verdicts), not here.

Every script is kept intact (no removal of combining marks): हाँ stays हाँ and never collides with है.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "NEG_BACKCHANNEL",
    "NONSPEECH_WORDS",
    "POS_BACKCHANNEL",
    "normalize",
    "normalize_full",
    "normalize_with_joins",
]

# ----------------------------------------------------------------------------------------------- character tables
_MAP: dict[int, str | None] = {}
for _c in "               　\t\r\n\f\v  ":
    _MAP[ord(_c)] = " "
for _c in "​‌‍⁠﻿︎️­":  # zero-width, BOM, variation selectors, soft hyphen
    _MAP[ord(_c)] = None
for _c in "’‘‛ʼʻ´`′":  # apostrophe look-alikes
    _MAP[ord(_c)] = "'"
for _c in "‐‑‒–−﹣－":  # hyphens, en dash, minus
    _MAP[ord(_c)] = "-"
for _c in "—―…⋯“”„‟«»‹›⁇⁈⁉":  # em dash, ellipsis, quotes
    _MAP[ord(_c)] = " "
_MAP[ord("。")] = "."
_MAP[ord("、")] = ","
for _cp in range(0xFF01, 0xFF5F):  # fullwidth ASCII -> ASCII
    if _cp not in _MAP:
        _MAP[_cp] = unicodedata.normalize("NFKC", chr(_cp))

_KEEP_PUNCT = set("'-.,:/%$£€₹&@+#°")

# ----------------------------------------------------------------------------------------------- markup
_SPECIAL_TOKEN = re.compile(r"<\|[^|<>]{0,80}\|>")  # <|speaker:0|>, <|endoftext|>
_HTML_TAG = re.compile(r"</?[A-Za-z][^<>]{0,40}>")  # <unk>, <b>, </s>
_TS = r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?"
_TIMESTAMP = re.compile(rf"[\[\(]\s*{_TS}\s*(?:(?:-->|-|to)\s*{_TS}\s*)?[\]\)]|\b{_TS}\s*-->\s*{_TS}")
_SPEAKER = re.compile(
    r"(?im)^\s*(?:speaker|spk)[\s_]*(?:\d{1,2}|[a-z])\s*:|(?:^|(?<=\s))(?:speaker|spk)[\s_]*\d{1,2}\s*:"
)

# words that make a bracketed / starred tag a non-speech annotation; other bracketed text is kept as speech
NONSPEECH_WORDS = frozenset(
    [
        "laugh",
        "laughs",
        "laughing",
        "laughter",
        "laughed",
        "chuckle",
        "chuckles",
        "chuckling",
        "giggle",
        "giggles",
        "giggling",
        "cough",
        "coughs",
        "coughing",
        "breath",
        "breaths",
        "breathing",
        "breathes",
        "inhale",
        "inhales",
        "inhaling",
        "exhale",
        "exhales",
        "exhaling",
        "sigh",
        "sighs",
        "sighing",
        "sniff",
        "sniffs",
        "sniffing",
        "sniffle",
        "sniffles",
        "sneeze",
        "sneezes",
        "yawn",
        "yawns",
        "gasp",
        "gasps",
        "groan",
        "groans",
        "noise",
        "noises",
        "music",
        "musical",
        "applause",
        "silence",
        "pause",
        "pauses",
        "paused",
        "crosstalk",
        "inaudible",
        "unintelligible",
        "indistinct",
        "static",
        "beep",
        "beeps",
        "click",
        "clicks",
        "clicking",
        "lipsmack",
        "smack",
        "throat",
        "clears",
        "clearing",
        "background",
        "overlapping",
        "overlap",
        "unclear",
        "mumbles",
        "mumbling",
        "mumble",
        "whispers",
        "whispering",
        "whisper",
        "crying",
        "cries",
        "sobbing",
        "hum",
        "hums",
        "humming",
        "hiccup",
        "burp",
        "blank_audio",
        "blank",
        "foreign",
        "nonspeech",
        "gibberish",
        "ringing",
        "typing",
        "cheering",
        "cheers",
        "clapping",
        "claps",
        "sfx",
        "bgm",
    ]
)
_TAG = re.compile(r"[\[\(\{\*]\s*([^\[\]\(\)\{\}\*\n]{1,48}?)\s*[\]\)\}\*]")
_EMPTY_BRACKETS = re.compile(r"[\[\(\{]\s*[\]\)\}]")


def _is_nonspeech(inner: str) -> bool:
    words = re.findall(r"[a-z_]+", inner.lower())
    if not words or len(words) > 5:
        return False
    if inner.strip().lower() in ("blank_audio", "no speech", "music"):
        return True
    return any(w in NONSPEECH_WORDS for w in words) and sum(
        w in NONSPEECH_WORDS or w in _TAG_FILLER for w in words
    ) == len(words)


_TAG_FILLER = frozenset(
    [
        "a",
        "an",
        "the",
        "his",
        "her",
        "their",
        "my",
        "softly",
        "loudly",
        "nervously",
        "quietly",
        "lightly",
        "briefly",
        "heavily",
        "deeply",
        "both",
        "all",
        "in",
        "out",
        "of",
        "and",
        "with",
        "plays",
        "playing",
        "playing",
        "upbeat",
        "soft",
        "loud",
        "continues",
        "starts",
        "stops",
        "sharply",
    ]
)

# ----------------------------------------------------------------------------------------------- backchannels
# Yes-backchannels ('mm-hmm', 'uh-huh', ...) and no-backchannels ('uh-uh', 'nuh-uh', ...) are each kept as ONE token,
# as written. They are recognised BEFORE hyphens are split, so 'uh-uh' (no) can never become two 'uh' hesitations.
POS_BACKCHANNEL = frozenset(
    [
        "mm-hmm",
        "mm-hm",
        "mmhmm",
        "mmhm",
        "mhm",
        "mhmm",
        "mmhmmm",
        "m-hm",
        "m-hmm",
        "mm-mhm",
        "mmm-hmm",
        "mmm-hm",
        "hmm-hmm",
        "hm-hmm",
        "uh-huh",
        "uhhuh",
        "uh-hu",
        "um-hum",
        "um-hm",
        "umhum",
        "umhm",
        "mm-huh",
        "mmhuh",
        "uh-hm",
        "ah-ha",
        "ah-hah",
        "mm-mhmm",
    ]
)
NEG_BACKCHANNEL = frozenset(
    [
        "uh-uh",
        "uh-uhh",
        "uhuh-uh",
        "huh-uh",
        "huh-uhh",
        "nuh-uh",
        "nuh-uhh",
        "unh-unh",
        "uhn-uhn",
        "uhn-uh",
        "mm-mm",
        "mmm-mm",
        "mm-mmm",
        "mmm-mmm",
        "m-m",
    ]
)

# ----------------------------------------------------------------------------------------------- token rules
_NUMLIKE = re.compile(r"[-+]?[$£€₹]?(?:\d+(?:[.:/]\d+)*|\.\d+)(?:%|°|st|nd|rd|th|s|k|am|pm)?|'\d\ds")
_LEAD_APOS_KEEP = frozenset(
    ["'cause", "'cos", "'coz", "'em", "'til", "'kay", "'bout", "'round", "'n", "'n'", "'tis", "'twas", "'sup"]
)
_SPLIT = re.compile(r"([&@+#%°])|[.,:/$£€₹]+")


def _split_token(t: str) -> list[tuple[str, bool]]:
    """one whitespace token -> [(token, joined_to_next_by_hyphen)]"""
    t = t.strip(",:/")
    if t.startswith(".") and not re.match(r"\.\d", t):
        t = t.lstrip(".")
    t = t.rstrip(".,:/")
    if not t:
        return []
    if _NUMLIKE.fullmatch(t):
        return [(t, False)]
    key = t.strip("'-")
    if key in POS_BACKCHANNEL or key in NEG_BACKCHANNEL:  # one token, kept as written ("uh-uh" never becomes "uh" "uh")
        return [(key, False)]
    out: list[tuple[str, bool]] = []
    for piece in _SPLIT.split(t):
        if not piece:
            continue
        if piece in "&@+#%°":
            out.append((piece, False))
            continue
        if _NUMLIKE.fullmatch(piece):
            out.append((piece, False))
            continue
        cut = piece.endswith("-") and any(ch.isalpha() for ch in piece) and "-" not in piece[:-1].strip("-")
        if cut:  # cut-off fragment 'wa-' keeps its marker
            p = _apos(piece[:-1].strip("-"))
            if p:
                out.append((p + "-", False))
            continue
        if piece.startswith("-") and re.match(r"-\d", piece):  # negative number
            out.append((piece, False))
            continue
        parts = [p for p in piece.split("-") if p]
        cut = _stutter_parts(parts)
        for k, p in enumerate(parts):
            p = _apos(p)
            if p:
                out.append((p + "-", True) if cut[k] else (p, k < len(parts) - 1))
    return out


# Stutters: in a hyphenated word, a part that is the start of the next part is a cut-off stutter:
# "b-both" -> "b-" "both", "b-b-both" -> "b-" "b-" "both", "pre-preparation" -> "pre-" "preparation". No exception list:
# the cut-off stays marked as joined to its word, so the lattice also accepts the joined spelling ("bboth", "reread").
def _stutter_parts(parts: list[str]) -> list[bool]:
    cut = [False] * len(parts)
    for k in range(len(parts) - 2, -1, -1):
        a, b = parts[k], parts[k + 1]
        if not (a.isalpha() and b.isalpha()):
            continue
        if (len(a) < len(b) and b.startswith(a)) or (a == b and cut[k + 1]):
            cut[k] = True
    return cut


def _apos(p: str) -> str:
    if p.startswith("'") and p not in _LEAD_APOS_KEEP:
        p = p.lstrip("'")
    if p.endswith("'") and not (p.endswith("in'") and len(p) > 4) and p not in _LEAD_APOS_KEEP:
        p = p.rstrip("'")
    return p if any(ch.isalnum() for ch in p) else ""


def _clean_chars(s: str) -> str:
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in "LMN" or ch.isspace() or ch in _KEEP_PUNCT:
            out.append(ch)
        elif ch in "?!;":  # phrase boundary, kept as a comma
            out.append(", ")
        else:
            out.append(" ")
    return "".join(out)


_TENS_W = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_UNIT_W = "one|two|three|four|five|six|seven|eight|nine"
_SPLIT_NUM = re.compile(rf"\b({_TENS_W})-\s+({_UNIT_W})\b")


# A standard English contraction written without its apostrophe gets it back, on both texts, unless the form without
# it is itself a common English word (its, were, well, ill, id, wed, hell, shell, shed, lets: those stay as written and
# the judge decides). cant / wont are rare dictionary words and are restored too. Only the apostrophe is added; no word
# is changed.
_CONTRACTIONS = [
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "haven't",
    "hasn't",
    "hadn't",
    "won't",
    "can't",
    "couldn't",
    "wouldn't",
    "shouldn't",
    "mustn't",
    "needn't",
    "mightn't",
    "ain't",
    "i'm",
    "i've",
    "you're",
    "you've",
    "you'll",
    "you'd",
    "we've",
    "they're",
    "they've",
    "they'll",
    "they'd",
    "he's",
    "he'd",
    "she's",
    "it'll",
    "that's",
    "that'll",
    "what's",
    "who's",
    "who'd",
    "where's",
    "there's",
    "here's",
    "how's",
    "could've",
    "would've",
    "should've",
    "might've",
    "must've",
    "y'all",
]
_NOT_RESTORED = frozenset(["its", "were", "well", "ill", "id", "wed", "hell", "shell", "shed", "lets"])
APOS_RESTORE = {c.replace("'", ""): c for c in _CONTRACTIONS if c.replace("'", "") not in _NOT_RESTORED}


def normalize_full(text: str) -> tuple[list[str], list[bool], list[bool]]:
    """-> (tokens, joined, boundary): joined[i] = tokens i, i+1 were one hyphenated word ('e-mail');
    boundary[i] = punctuation (, . ? ! ;) followed token i (used to keep number lists apart: 'a twenty, seventeen')."""
    if not text:
        return [], [], []
    s = unicodedata.normalize("NFC", str(text)).translate(_MAP)
    s = _SPECIAL_TOKEN.sub(" ", s)
    s = _HTML_TAG.sub(" ", s)
    s = _TIMESTAMP.sub(" ", s)
    s = _SPEAKER.sub(" ", s)
    for _ in range(2):  # nested / repeated tags
        s = _TAG.sub(lambda m: " " if _is_nonspeech(m.group(1)) else " " + m.group(1) + " ", s)
    s = _EMPTY_BRACKETS.sub(" ", s)
    s = s.lower()
    s = _clean_chars(s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)  # 1,000 / 1,00,000
    s = re.sub(r"(?<=\d)\s+%", "%", s)
    s = re.sub(r"([$£€₹])\s+(?=\d)", r"\1", s)
    s = _SPLIT_NUM.sub(r"\1-\2", s)  # 'twenty- five' is 'twenty-five', not a cut-off
    toks: list[str] = []
    joins: list[bool] = []
    bounds: list[bool] = []
    for raw in s.split():
        parts = _split_token(raw)
        if not parts:
            if bounds and re.fullmatch(r"[.,:]+", raw):
                bounds[-1] = True
            continue
        for tok, j in parts:
            toks.append(APOS_RESTORE.get(tok, tok))
            joins.append(j)
            bounds.append(False)
        if re.search(r"[.,:]$", raw) and not _NUMLIKE.fullmatch(raw):
            bounds[-1] = True
    if joins:
        joins[-1] = False
    return toks, joins, bounds


def normalize_with_joins(text: str) -> tuple[list[str], list[bool]]:
    """-> (tokens, joined) where joined[i] is True when tokens i and i+1 were one hyphenated word ('e-mail')."""
    t, j, _ = normalize_full(text)
    return t, j


def normalize(text: str) -> list[str]:
    """text -> list of normalised tokens"""
    return normalize_with_joins(text)[0]
