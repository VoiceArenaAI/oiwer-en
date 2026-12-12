# oiwer-en

**OI-WER** (Orthographically Informed Word Error Rate) for English speech recognition, for **US English** and
**Indian English**.

Plain WER counts `we're` for `we are`, `color` for `colour` or `200` for `two hundred` as errors, although the
speaker said exactly those words. OI-WER does not. An LLM judge decides, once per difference, whether the model
wrote the same spoken words in another form. Each accepted form joins an answer key for the clip (the **lattice**),
and every model is scored against it.

It is the English counterpart of [`voi_oiwer`](https://github.com/JoshTalks/voi_oiwer) (Hindi and other Indian
languages) and uses the same lattice format and search.

## Install

```bash
pip install "oiwer-en[judge] @ git+https://github.com/VoiceArenaAI/oiwer-en.git"   # with the LLM judge
pip install "oiwer-en @ git+https://github.com/VoiceArenaAI/oiwer-en.git"           # scorer only, no API calls
```

Python 3.10 or newer. The judge uses the Gemini API (`google-genai`) and reads the key from `GEMINI_API_KEY`.

## Quick start

Put the references and the model outputs in a CSV: a `reference` column, one column per model, and an optional id
column.

```csv
id,reference,model-a,model-b,model-c
c1,We are meeting their team at the colour lab on Monday to review two hundred reports.,We're meeting their team at the color lab on Monday to review 200 reports.,We are meeting there team at the colour lab in Monday to review 200 report.,We're meeting the team at the color lab on Monday to review two hundred reports.
```

```bash
export GEMINI_API_KEY=...
oiwer-en evaluate --csv data.csv --id-column id --profile en-US --estimate   # count the judge requests, no cost
oiwer-en evaluate --csv data.csv --id-column id --profile en-US --out scores.csv
```

```text
[1/3] model-a: 3 regions, 0 already in the lattice, 0 already rejected (reused), 3 judged (3 requests), 3 new forms
[2/3] model-b: 3 regions, 0 already in the lattice, 0 already rejected (reused), 3 judged (3 requests), 2 new forms
[3/3] model-c: 3 regions, 2 already in the lattice, 0 already rejected (reused), 1 judged (1 requests), 0 new forms
shared lattice: data.lattice.jsonl (judge gemini-3.6-flash/low/j20-en-US/x1/t0)
model     OI-WER   errors        N  plain WER
model-a    0.000        0       14     31.250
model-b   13.333        2       15     31.250
model-c    6.667        1       15     25.000
```

Use `--profile en-IN` for Indian English. The lattice is saved next to the CSV (`data.lattice.jsonl`) with the
judge's votes beside it; if a run stops, the same command continues where it left off. Models are added in column
order, or in the order given with `--models "model-a,model-b"`.

## Example: how the lattice is built

The run above, step by step.

**1. The base lattice** is the normalised reference: one slot per word, each with one accepted form.

```json
[["we"], ["are"], ["meeting"], ["their"], ["team"], ["at"], ["the"], ["colour"], ["lab"], ["on"],
 ["monday"], ["to"], ["review"], ["two"], ["hundred"], ["reports"]]
```

**2. Each model's differences go to the judge**, one region at a time. A region that an earlier model's accepted
form already covers is not sent again (model-c's `we're` and `color`).

| model | reference → model | judge | effect |
|---|---|---|---|
| model-a | `we are` → `we're` | ACCEPT (contraction) | `we're` joins the lattice |
| model-a | `colour` → `color` | ACCEPT (spelling) | `color` joins the lattice |
| model-a | `two hundred` → `200` | ACCEPT (number) | `200` joins the lattice |
| model-b | `their` → `there` | ACCEPT (same sound) | `there` joins the lattice |
| model-b | `on` → `in` | REJECT (different word) | 1 error |
| model-b | `two hundred reports` → `200 report` | REJECT, corrected to `200 reports` | 1 error: only `report` is wrong, `200` is fine |
| model-c | `their` → `the` | REJECT (different word) | 1 error |
| model-c | `we are` → `we're`, `colour` → `color` | already in the lattice | no judge call |

**3. The final lattice** holds every accepted form, shared by all models:

```mermaid
flowchart LR
    s1["we are<br/>we're"] --> s2["meeting"] --> s3["their<br/>there"] --> s4["team"] --> s5["at"] --> s6["the"]
    s6 --> s7["colour<br/>color"] --> s8["lab"] --> s9["on"] --> s10["monday"] --> s11["to"] --> s12["review"]
    s12 --> s13["two hundred reports<br/>200 reports"]
    classDef judged fill:#e8f1fb,stroke:#3b78c3
    class s1,s3,s7,s13 judged
```

The same lattice as JSON (a list of slots, each a list of accepted forms):

```json
[["we are", "we're"], ["meeting"], ["their", "there"], ["team"], ["at"], ["the"], ["colour", "color"],
 ["lab"], ["on"], ["monday"], ["to"], ["review"], ["two hundred reports", "200 reports"]]
```

It is saved as JSONL: a header line with the profile, the judge and the models in order, then one line per form
(`tok` = the reference words it covers) and one line per rejected region, which later models reuse.

```json
{"type": "header", "format": "oiwer-en/shared-lattice/2", "profile": "en-US", "judge": "gemini-3.6-flash/low/j20-en-US/x1/t0", "models": ["model-a", "model-b", "model-c"]}
{"type": "form", "clip": "c1", "tok": [0, 2], "form": ["we're"], "cls": "accepted", "source": "model-a"}
{"type": "form", "clip": "c1", "tok": [7, 8], "form": ["color"], "cls": "accepted", "source": "model-a"}
{"type": "form", "clip": "c1", "tok": [13, 15], "form": ["200"], "cls": "accepted", "source": "model-a"}
{"type": "form", "clip": "c1", "tok": [3, 4], "form": ["there"], "cls": "accepted", "source": "model-b"}
{"type": "form", "clip": "c1", "tok": [13, 16], "form": ["200", "reports"], "cls": "corrected", "source": "model-b"}
```

**4. Every model is scored** on the final lattice: the path with the fewest errors (insertion, deletion and
substitution count 1 each). **OI-WER = errors ÷ N × 100**, where N is the number of words on that path, so it can
differ between models (`we're` and `200` are one word each).

| model | output | plain WER | OI-WER | errors |
|---|---|---:|---:|---|
| model-a | We're meeting their team at the color lab on Monday to review 200 reports. | 31.25 | **0.00** | none |
| model-b | We are meeting there team at the colour lab in Monday to review 200 report. | 31.25 | **13.33** | `in`, `report` |
| model-c | We're meeting the team at the color lab on Monday to review two hundred reports. | 25.00 | **6.67** | `the` |

## Scoring with a lattice

No API key is needed to score against a lattice you already have.

```python
from oiwer_en import score

lattice = [["we are", "we're"], ["meeting"], ["their", "there"], ["team"], ["at"], ["the"],
           ["colour", "color"], ["lab"], ["on"], ["monday"], ["to"], ["review"],
           ["two hundred reports", "200 reports"]]

s = score("We are meeting there team at the colour lab in Monday to review 200 report.", lattice)
s.errors, s.n, round(s.oiwer, 2)        # (2, 15, 13.33)
```

```bash
oiwer-en score --lattice lattice.json --hypothesis "We're meeting the team at the color lab on Monday to review 200 reports."
oiwer-en normalize "We're meeting at 2:30, aren't we?"
oiwer-en prompt --profile en-IN          # print the judge prompt: the full rules
```

## Python API

```python
from oiwer_en import GeminiJudge, SharedLattice, VoteCache, add_model, corpus_score, score

shared = SharedLattice(profile="en-US")
judge = GeminiJudge(profile="en-US")                       # key: api_key=... or GEMINI_API_KEY
clips = [("c1", reference_text, model_text), ...]          # (clip id, reference, model output)

add_model(shared, "model-a", clips, judge, VoteCache("votes.jsonl"))
shared.save("data.lattice.jsonl")

total = corpus_score(score(hyp, shared.lattice(cid, ref)) for cid, ref, hyp in clips)
print(total.oiwer)
```

| name | what it does |
|---|---|
| `score(hypothesis, lattice)` | errors, N, ins / del / sub and `.oiwer`; the lattice can be a list, a `Lattice` or a reference string |
| `plain_wer(hypothesis, reference)` | plain WER with the same normaliser |
| `normalize(text)` | the normalised words |
| `build_lattice`, `regions` | the base lattice of a reference; the regions the judge is asked about |
| `GeminiJudge`, `prompt_template` | the judge and its prompt |
| `SharedLattice`, `add_model`, `VoteCache`, `corpus_score` | the shared lattice, adding a model, the vote cache, corpus totals |
| `to_list`, `from_list`, `to_json`, `from_json` | the list-of-slots JSON format |

Command line: `oiwer-en {evaluate, add-model, rescore, score, normalize, prompt}`; `oiwer-en <command> --help` lists
the options.

## Rules

The judge prompt is the full set of rules; [docs/RULES.md](docs/RULES.md) lists them with examples. In short:

- **Accepted:** the same spoken words in another written form: spelling variants, numbers and symbols, contractions,
  compounds, casual shortenings (`gonna`), and words that sound the same (`their` / `there`, `to` / `two`,
  `its` / `it's`). Hesitations, laughter, cut-offs and up to 3 repeat copies may be written or left out.
- **Errors:** any word different, added or missing, a different word form (tense, plural, article), and words that
  only sound a little alike (`in` / `on`, `cold` / `called`).
- **Indian English** (`en-IN`) adds: Hindi and other Indian-language words in any script or usual spelling; lakh /
  crore and rupee amounts; `ya` = `yeah`; a reference `a` / `aa` / `ah` read as a hesitation or an article from the
  sentence; misspelled English words are errors, even when they sound the same.

| profile | prompt | judge name (stored in the lattice) |
|---|---|---|
| `en-US` | `j20` | `gemini-3.6-flash/low/j20-en-US/x1/t0` |
| `en-IN` | `j20.in4` | `gemini-3.6-flash/low/j20.in4-en-IN/x1/t0` |

A lattice built with one judge refuses verdicts from another.

## Notes

- **Order matters.** A model is judged only on what earlier models did not already cover; keep the order fixed for
  runs you want to compare.
- **Cost.** At most one judge call per region, only for regions not yet covered or rejected; the rules part of the
  prompt is held in a Gemini context cache. `--estimate` counts the calls first.
- **The judge is an LLM.** Temperature 0 makes it as repeatable as the model allows; keep the vote cache to reproduce
  a run.
- **Check the references first.** A rejected region the judge flags as a possible reference typo is charged as it
  stands.

## License

MIT, see [LICENSE](LICENSE). The lattice format and search follow the OI-WER scorer of the Voice of India benchmark
([voi_oiwer](https://github.com/JoshTalks/voi_oiwer), [arXiv:2604.19151](https://arxiv.org/abs/2604.19151)), which
builds on [arXiv:2603.00941](https://arxiv.org/abs/2603.00941). Changes: [CHANGELOG.md](CHANGELOG.md).
