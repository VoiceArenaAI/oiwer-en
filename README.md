<h1 align="center">oiwer-en</h1>

<p align="center">
  <b>OI-WER and OI-CER for English speech recognition</b>
</p>

<p align="center">
  <img src="docs/assets/examples.svg" alt="OI-WER on two real clips: each column is a lattice slot with its valid written forms" width="900">
</p>

<p align="center"><sub>
Two clips from the Voice Arena public test sets. Each column is a slot of the lattice; green marks the form the model
matched, grey shows the reference's own spelling, +n counts further accepted forms.
</sub></p>

## What it does

- **Same spoken words, other written form**: not an error (`we're` / `we are`, `colour` / `color`, `200` / `two hundred`)
- **Different, missing or extra word**: an error
- **An LLM judge** decides each difference once; accepted forms join the clip's lattice
- **Every model is scored on the same lattice**
- **Two numbers**: OI-WER (words) and OI-CER (characters, on the same alignment)

## Install

```bash
pip install "oiwer-en[judge]"
```

Python 3.10+. Scoring only, without the judge: `pip install oiwer-en`.

## Quick start

**1.** Make a CSV: a `reference` column and one column per model.

**2.** Run:

```bash
export GEMINI_API_KEY=...
oiwer-en evaluate --csv data.csv --profile en-US
```

**3.** Read the scores:

| model | OI-WER | OI-CER | plain WER |
|---|---:|---:|---:|
| model-a | **0.00** | **0.00** | 31.25 |
| model-c | **6.67** | **2.47** | 25.00 |
| model-b | **13.33** | **2.67** | 31.25 |

> [!TIP]
> - Add `--estimate` to count the judge calls first, at no cost.
> - Use `--profile en-IN` for Indian English.
> - Stopped? Run the same command again: it resumes.

## The lattice

<p align="center">
  <img src="docs/assets/lattice.svg" alt="The lattice of one clip after three models" width="900">
</p>

- **Starts** as the reference words
- **ACCEPT**: the model's form is added, and is correct for every later model
- **REJECT**: only the real error is charged, and the verdict is reused
- **Already seen**: no new judge call

## Passing a lattice

`score()` and `oicer()` take the lattice in three ways:

| input | what it is | use it for |
|---|---|---|
| **reference string** | one slot per reference word, no other forms | plain WER with the same normaliser |
| **`Lattice` object** | reference words + every form the judge accepted, from the store | the real scores (`evaluate`, `rescore` use this) |
| **JSON list of slots** | `[["we are", "we're"], ["meeting"], ...]`, the `voi_oiwer` format | scoring by hand against a saved lattice |

```python
from oiwer_en import SharedLattice, oicer, score, to_json

ref = "We are meeting their team at the colour lab on Monday to review two hundred reports."
text = "We are meeting there team at the colour lab in Monday to review 200 report."

score(text, ref).oiwer                              # 31.25  reference string: plain WER

lat = SharedLattice.load("data.lattice.jsonl").lattice("0", ref)    # store written by evaluate; "0" = first row
score(text, lat).oiwer, oicer(text, lat).oicer      # 13.33, 2.67

to_json(lat)                                        # the same lattice as a JSON list:
# [["we are", "we're"], ["meeting"], ["their", "there"], ["team"], ["at"], ["the"],
#  ["colour", "color"], ["lab"], ["on"], ["monday"], ["to"], ["review"],
#  ["two hundred reports", "200 reports"]]
```

Row ids are the row numbers (`"0"`, `"1"`, ...), or the values of `--id-column`.
From the command line: `oiwer-en score --lattice lattice.json --hypothesis "..."`.

> [!NOTE]
> A JSON list keeps the forms but not which one is the reference's own. OI-WER is the same either way; OI-CER can
> differ slightly when two paths tie on word errors. Use the store (`evaluate`, `rescore`) for published numbers.

## Metrics

| metric | counts | over |
|---|---|---|
| **OI-WER** | word edits on the best path through the lattice | reference words on that path |
| **OI-CER** | character edits between that path and the model text | characters on that path |
| plain WER | word edits against the reference as written | reference words |

Text is normalised first (case, punctuation). Corpus scores pool edits over all clips.

## Rules

| Not an error | Error |
|---|---|
| Spelling: `colour` → `color` | Different word: `on` → `in` |
| Number: `two hundred` → `200` | Word form: `reports` → `report` |
| Contraction: `we are` → `we're` | Missing or extra word |
| Same sound: `their` → `there` | Only a similar sound: `cold` → `called` |
| Shortening: `going to` → `gonna` | Similar meaning: `yes` → `yeah` |
| Hesitations, cut-offs, up to 3 repeats | A loop of more than 3 repeats |

**Indian English (`en-IN`) also:**

- Accepted: Hindi and other Indian words, in any script or usual spelling
- Accepted: lakh, crore and rupee amounts
- Error: misspelled English words, even when they sound the same

Full rules with examples: [docs/RULES.md](docs/RULES.md)

## Judge

| profile | prompt | judge |
|---|---|---|
| `en-US` | [`j20`](docs/prompts/j20-en-US.txt) | gemini-3.6-flash · thinking low · 1 call · temperature 0 |
| `en-IN` | [`j20.in4`](docs/prompts/j20.in4-en-IN.txt) | gemini-3.6-flash · thinking low · 1 call · temperature 0 |

The prompt files are the full text sent to the judge; `{...}` is filled in for each region.
Print one with `oiwer-en prompt --profile en-IN`.

> [!NOTE]
> - **Order matters:** later models reuse earlier verdicts. Keep the order fixed when comparing runs.
> - **Check your references first:** a wrong reference makes a correct model look wrong.

## License

MIT. The lattice format and search follow [voi_oiwer](https://github.com/JoshTalks/voi_oiwer)
([arXiv:2604.19151](https://arxiv.org/abs/2604.19151)).
