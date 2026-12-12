<h1 align="center">oiwer-en</h1>

<p align="center">
  <b>OI-WER for English speech recognition</b><br>
  US English · Indian English
</p>

<p align="center">
  <img src="docs/assets/hero.svg" alt="Plain WER vs OI-WER on the same model output" width="820">
</p>

## What it does

- ✅ **Same spoken words, other written form** → not an error
- ❌ **Different, missing or extra word** → error
- 🤖 **An LLM judge** decides each difference, once
- 🧩 **Accepted forms join a lattice**, and every model is scored on it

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

| model | OI-WER | plain WER |
|---|---:|---:|
| model-a | **0.00** | 31.25 |
| model-c | **6.67** | 25.00 |
| model-b | **13.33** | 31.25 |

> [!TIP]
> - Add `--estimate` to count the judge calls first, at no cost.
> - Use `--profile en-IN` for Indian English.
> - Stopped? Run the same command again: it resumes.

## The lattice

<p align="center">
  <img src="docs/assets/lattice.svg" alt="The lattice of one clip after three models" width="900">
</p>

- ⬜ **Starts** as the reference words
- 🟩 **ACCEPT** → the model's form is added, and is correct for every later model
- 🟥 **REJECT** → only the real error is charged, and the verdict is reused
- 🔁 **Already seen?** No new judge call

<details>
<summary><b>The same lattice as JSON</b></summary>

```json
[["we are", "we're"], ["meeting"], ["their", "there"], ["team"], ["at"], ["the"],
 ["colour", "color"], ["lab"], ["on"], ["monday"], ["to"], ["review"],
 ["two hundred reports", "200 reports"]]
```

Score any text against it, with no API key:

```python
import json
from oiwer_en import score

lattice = json.load(open("lattice.json"))
s = score("We are meeting there team at the colour lab in Monday to review 200 report.", lattice)
print(s.errors, s.n, round(s.oiwer, 2))   # 2 15 13.33
```

</details>

## Rules

| ✅ Not an error | ❌ Error |
|---|---|
| Spelling: `colour` → `color` | Different word: `on` → `in` |
| Number: `two hundred` → `200` | Word form: `reports` → `report` |
| Contraction: `we are` → `we're` | Missing or extra word |
| Same sound: `their` → `there` | Only a similar sound: `cold` → `called` |
| Shortening: `going to` → `gonna` | Similar meaning: `yes` → `yeah` |
| Hesitations, cut-offs, up to 3 repeats | A loop of more than 3 repeats |

🇮🇳 **Indian English (`en-IN`) also:**

- ✅ Hindi and other Indian words, in any script or usual spelling
- ✅ lakh, crore and rupee amounts
- ❌ Misspelled English words, even when they sound the same

📖 Full rules with examples: [docs/RULES.md](docs/RULES.md)

## Judge

| profile | prompt | judge |
|---|---|---|
| `en-US` | `j20` | gemini-3.6-flash · thinking low · 1 call · temperature 0 |
| `en-IN` | `j20.in4` | gemini-3.6-flash · thinking low · 1 call · temperature 0 |

> [!NOTE]
> - **Order matters:** later models reuse earlier verdicts. Keep the order fixed when comparing runs.
> - **Check your references first:** a wrong reference makes a correct model look wrong.

## License

MIT. The lattice format and search follow [voi_oiwer](https://github.com/JoshTalks/voi_oiwer)
([arXiv:2604.19151](https://arxiv.org/abs/2604.19151)).
