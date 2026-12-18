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
- **Code and an LLM only propose** forms; a form joins the clip's lattice only after an LLM **verifies** it
  in its sentence (one Gemini call)
- **The base lattice comes from every model at once**, so the order of the models does not matter
- **Word by word**: each option covers one word, or the few words that belong together (`going to` / `gonna`)
- **Spacing is never an error**: `within` / `with in`, `maybe` / `may be`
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
export OPENROUTER_API_KEY=...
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
> - `--backend gemini` uses the Gemini API (`GEMINI_API_KEY`) instead of OpenRouter.
> - `--accent "Nigerian English"` (or `--accent-column`) tells the LLM which variety of English it hears.

## Building the lattice

| step | what happens | command |
|---|---|---|
| **1. base step** | the LLM sees the reference and every model's output (names hidden) and lists other written forms of reference words | `build-base` (or `evaluate` on a new store) |
| **2. differences** | every difference of every output from the reference is cut word by word into candidates | |
| **3. verification** | each candidate is shown in its sentence; **one Gemini call: ACCEPT or REJECT** | |
| **4. joining** | where a piece was rejected, the pieces that touch it are verified again as one form (`going to` / `gonna`) | |
| **5. scoring** | only accepted forms are in the lattice; every model is scored on it | `rescore` |
| **new model** | **add step**: the LLM sees the reference, the current lattice and the new output; its uncovered differences too; then steps 3 to 5 | `add-model` |

- A candidate's votes are kept in the store, so it is never sent twice
- A new model whose output is already a path through the lattice costs nothing
- The lattice only grows: adding a model never raises another model's errors

```bash
oiwer-en build-base --csv data.csv --store shared.jsonl --estimate     # requests first, no cost
oiwer-en build-base --csv data.csv --store shared.jsonl
oiwer-en add-model  --csv data.csv --store shared.jsonl --model new-asr
oiwer-en prompt --stage base | add | verify                            # the prompts
```

The 0.1 method (each model's differences judged in turn, one vote) is still there: `--method judge`.

## The lattice

<p align="center">
  <img src="docs/assets/lattice.svg" alt="The lattice of one clip after three models" width="900">
</p>

- **Starts** as the reference words
- **ACCEPT**: the form is added, and is correct for every model
- **REJECT**: the form stays out; each wrong word is charged on its own
- **Already seen**: no new LLM call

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

## Metrics

| metric | counts | over |
|---|---|---|
| **OI-WER** | word edits on the best path through the lattice | reference words on that path |
| **OI-CER** | character edits between that path and the model text | characters on that path |
| plain WER | word edits against the reference as written | reference words |

Text is normalised first (case, punctuation). Corpus scores pool edits over all clips.

## Rules

The rules were defined by an LLM and verified by human reviewers on many real transcripts.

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

## LLM

| method | step | prompt | model |
|---|---|---|---|
| `verified` (default) | base | [`v1-base`](docs/prompts/v1-base-en-US.txt) | Gemini 3.8 Flash · thinking low · temperature 0 |
| | add | [`v1-add`](docs/prompts/v1-add-en-US.txt) | Gemini 3.8 Flash · thinking low · temperature 0 |
| | verify | [`v1-verify`](docs/prompts/v1-verify-en-US.txt) | Gemini 3.8 Flash · thinking low · 1 call · temperature 0 (`--votes 3`: majority) |
| `judge` | `en-US` | [`j20`](docs/prompts/j20-en-US.txt) | gemini-3.6-flash · thinking low · 1 call · temperature 0 |
| | `en-IN` | [`j20.in4`](docs/prompts/j20.in4-en-IN.txt) | gemini-3.6-flash · thinking low · 1 call · temperature 0 |

The prompt files are the full text sent to the LLM; `{...}` is filled in for each clip.
Print one with `oiwer-en prompt --stage verify` (or `--profile en-IN` for the judge prompt).

> [!NOTE]
> - **One store, one method:** a store keeps the method, model and vote count it was built with.
> - **Check your references first:** a wrong reference makes a correct model look wrong.

## License

MIT. The lattice format and search follow [voi_oiwer](https://github.com/JoshTalks/voi_oiwer)
([arXiv:2604.19151](https://arxiv.org/abs/2604.19151)).
