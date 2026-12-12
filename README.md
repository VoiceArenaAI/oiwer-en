# oiwer-en

**OI-WER** (Orthographically Informed Word Error Rate) for English speech recognition, for **US English** and
**Indian English**.

Plain WER counts `2:30` for `two thirty`, `alright` for `all right` or a dropped `um` as errors. OI-WER does not. An
LLM judge decides whether each difference is the same spoken words in another written form. Every accepted form is
added to an answer key (a **lattice**) that all models are scored against.

It is the English counterpart of [`voi_oiwer`](https://github.com/JoshTalks/voi_oiwer) (Hindi and other Indian
languages) and uses the same lattice format and search.

- [Install](#install)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Scoring without an API key](#scoring-without-an-api-key)
- [Python API](#python-api)
- [Rules](#rules)
- [Good to know](#good-to-know)
- [Development](#development)

## Install

```bash
pip install "oiwer-en[judge] @ git+https://github.com/VoiceArenaAI/oiwer-en.git"   # with the LLM judge
pip install "oiwer-en @ git+https://github.com/VoiceArenaAI/oiwer-en.git"           # scorer only, no API calls
```

Python 3.10 or newer. The judge uses the Gemini API (`google-genai`).

## Quick start

**1. Prepare a CSV** with a `reference` column and one column per model. An id column is optional.

| id | reference | model-a | model-b |
|---|---|---|---|
| c1 | Um, so- so we're leaving at two thirty, all right? | So we are leaving at 2:30, alright? | So we're leaving at 3:30, alright? |
| c2 | ... | ... | ... |

**2. Run:**

```bash
export GEMINI_API_KEY=...
oiwer-en evaluate --csv data.csv --id-column id --profile en-US --estimate   # count judge requests first, no cost
oiwer-en evaluate --csv data.csv --id-column id --profile en-US --out scores.csv
```

The command prints one row per model (OI-WER, errors, N and plain WER) and writes the same table to `scores.csv`.
Use `--profile en-IN` for Indian English.

The lattice is saved next to the CSV (`data.lattice.jsonl`), with the judge's votes beside it. If a run stops, run
the same command again and it continues where it left off. Models are added in column order; pass
`--models "model-a,model-b"` to set the order.

## How it works

For each model, clip by clip:

1. **Normalise** both texts: lowercase, punctuation and markup removed. No word is changed or dropped.
2. **Find the differences** (regions) between the model text and the reference.
3. **Already in the lattice?** If a form accepted for an earlier model covers the region: no judge call, no error.
4. **Already rejected?** If an earlier model wrote the same words at the same place and they were rejected, that
   verdict is reused: no judge call, the same charge.
5. **Otherwise ask the judge** once (gemini-3.6-flash, thinking `low`, temperature 0).
   - Accepted: the model's words join the clip's lattice.
   - Rejected: only the real errors are charged. The judge's corrected text keeps any allowed parts.
6. **Score every model** on the final lattice: the path with the fewest errors.

**OI-WER = errors ÷ N × 100**, where N is the number of reference words on the chosen path.

**Cost.** Each region costs at most one call, and only new regions are sent. The rules part of the prompt (about
2,900 tokens, the same in every request) is kept in a Gemini context cache, so each call sends only the region part.
`--estimate` counts the calls before anything is sent. `--no-cache`, `--no-reuse`, `--votes 2` and
`--temperature none` switch back to the older, more expensive settings.

## Scoring without an API key

A lattice is a list of slots, and each slot lists the accepted forms. Say this is the lattice after judging the
reference `Um, so- so we're leaving at two thirty, all right?`:

```python
from oiwer_en import plain_wer, score

lattice = [["um so- so", "so- so", "so"],   # the hesitation and the restart may be left out
           ["we're", "we are"],
           ["leaving"], ["at"],
           ["two thirty", "2:30"],
           ["all right", "alright"]]

score("So we are leaving at 2:30, alright?", lattice)          # errors 0, N 7 -> 0.0
score("So we're leaving at 3:30, alright?", lattice)           # errors 1, N 6 -> 16.67  (3:30 is a wrong time)
score("So we're leaving at 2:30 tonight, alright?", lattice)   # errors 1, N 6 -> 16.67  ("tonight" was added)

plain_wer("So we are leaving at 2:30, alright?",
          "Um, so- so we're leaving at two thirty, all right?")  # errors 8: what plain WER would charge
```

From the command line:

```bash
oiwer-en score --lattice lattice.json --hypothesis "So we're leaving at 3:30, alright?"
oiwer-en normalize "I dont know, it's 2:30"
oiwer-en prompt --profile en-IN        # print the judge prompt (the full rules)
```

## Python API

```python
from oiwer_en import GeminiJudge, SharedLattice, VoteCache, add_model, corpus_score, score

shared = SharedLattice(profile="en-IN")
judge = GeminiJudge(profile="en-IN")                     # key: api_key=... or GEMINI_API_KEY
clips = [("c1", reference_text, model_text), ...]        # (clip id, reference, model output)

add_model(shared, "model-a", clips, judge, VoteCache("votes.jsonl"))
shared.save("lattice.jsonl")

total = corpus_score(score(hyp, shared.lattice(cid, ref)) for cid, ref, hyp in clips)
print(total.oiwer)
```

| name | what it does |
|---|---|
| `score(hypothesis, lattice)` | errors, N, ins / del / sub and `.oiwer`; the lattice can be a list, a `Lattice` or a reference string |
| `plain_wer(hypothesis, reference)` | plain WER with the same normaliser |
| `normalize(text)` | the normalised tokens |
| `build_lattice`, `regions` | the base lattice from a reference; the differences the judge is asked about |
| `GeminiJudge`, `prompt_template` | the judge and its prompt |
| `SharedLattice`, `add_model`, `VoteCache`, `corpus_score` | the shared lattice, adding a model, the vote cache, corpus totals |
| `to_list`, `from_list`, `to_json`, `from_json` | the list-of-slots lattice format |

Command line: `oiwer-en {evaluate, add-model, rescore, score, normalize, prompt}`; `oiwer-en <command> --help` lists
the options.

## Rules

The judge prompt is the full set of rules. [docs/RULES.md](docs/RULES.md) lists what is normalised, accepted and
rejected, with examples. Both profiles share the normaliser, lattice and search. `en-IN` adds:

- Hindi and other Indian-language words in any script or usual spelling;
- lakh / crore and rupee amounts;
- ya = yeah;
- the reference sound "a" / "aa" / "ah", read as a hesitation or an article depending on the sentence;
- restart copies written in different forms;
- misspelled English words are errors, not spelling variants.

| profile | prompt version | judge name |
|---|---|---|
| `en-US` | `j20` | `gemini-3.6-flash/low/j20-en-US/x1/t0` |
| `en-IN` | `j20.in4` | `gemini-3.6-flash/low/j20.in4-en-IN/x1/t0` |

The judge's name is stored in the lattice, and a lattice built with one judge refuses verdicts from another.

## Good to know

- **Order matters.** A model is judged only on what earlier models did not already cover. Fix the order with
  `--models` for runs you want to compare.
- **N can differ between models.** A model that writes `2:30` is counted on one word there, not two.
- **The judge is an LLM.** Temperature 0 makes its answers as repeatable as the model allows, not perfectly so. Keep
  the vote cache to reproduce a run.
- **A repeat split across two regions** can be over-charged, because each region is judged on its own.
- **Reference quality matters.** Check your references first: a rejected region the judge flags as a possible
  reference typo is charged as it stands.

## Development

```bash
git clone https://github.com/VoiceArenaAI/oiwer-en.git && cd oiwer-en
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

Layout: `src/oiwer_en/` (`normalize`, `builder` and `lattice` for the answer key, `align` and `search` for scoring,
`regions` and `judge` for the LLM judge, `shared` for the shared lattice, `cli`), `tests/`, `docs/RULES.md`.
Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Acknowledgements and license

The lattice format and search follow the OI-WER scorer of the Voice of India benchmark
([voi_oiwer](https://github.com/JoshTalks/voi_oiwer), [arXiv:2604.19151](https://arxiv.org/abs/2604.19151)), which
builds on [arXiv:2603.00941](https://arxiv.org/abs/2603.00941). Released under the [MIT license](LICENSE).
