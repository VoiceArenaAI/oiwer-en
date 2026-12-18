# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Verified lattice (`verified.py`), the default method: the base lattice is built from the reference and every model's
  output (base step), each candidate form is verified in its sentence by one Gemini call and enters the lattice only
  if accepted (`--votes N`: majority of N calls); a later model goes through an add step (reference + current lattice + its output) and the same
  verification. Prompts `v1-base`, `v1-add`, `v1-verify` in `docs/prompts/`.
- Word-by-word candidates (`word_pieces`): a differing phrase is cut into one piece per word; words that belong together
  (`maybe` / `may be`, `it's` / `it is`) stay one piece, a dropped or added repeat copy is one piece on a whole copy,
  and touching pieces around a rejected piece are verified again as one form (`going to` / `gonna`).
- Spacing is never an error: the same letters written joined, spaced or hyphenated are the same words (verify prompt).
- LLM clients (`llm.py`): OpenRouter (default, `OPENROUTER_API_KEY`) and the Gemini API; default model Gemini 3.8
  Flash, thinking low. Every answer is cached as it arrives, so a stopped run resumes.
- Command line: `build-base`; `--method verified|judge`, `--backend`, `--llm-model`, `--accent`, `--accent-column`;
  `prompt --stage base|add|verify`.

### Changed

- `evaluate` and `add-model` use the verified method on a new store (`--method judge` for the 0.1 method). An existing
  store keeps its method.
- Store format `oiwer-en/shared-lattice/3`: the header records the method; verified candidates are stored with their
  votes. Stores of format 2 are still read.

## [0.1.0] - 2026-12-12

### Added

- Normaliser for English ASR output and references: markup, non-speech tags, look-alike characters, hyphens,
  cut-offs and apostrophe-less contractions handled; every script kept.
- Base lattice from the reference words; judge forms added as spans over the reference slots.
- List-of-slots lattice format (as `voi_oiwer`) and the OI-WER lattice search: unit costs, ties to more reference
  words, N = reference words on the chosen path.
- Difference regions and the LLM judge (`GeminiJudge`: gemini-3.6-flash, thinking low, 1 call per region at
  temperature 0; prompts `j20` for en-US and `j20.in4` for en-IN); a rejected region is charged only for its real
  errors, through the judge's corrected text.
- The fixed rules part of the prompt is held in a Gemini context cache (`cache=True`, API version `v1beta`).
- `SharedLattice` (JSONL store), `add_model` with a resumable vote cache; a rejected region is reused for later models
  that write the same words at the same place (`reuse_rejected=True`).
- OI-CER (`oicer`, `corpus_cer`): character edits between the aligned reference path and the model text, over the
  path's characters, as on the Voice Arena boards; an `oicer` column in the command line output.
- `plain_wer` and `corpus_score`.
- Release workflow: a published GitHub release (tag `vX.Y.Z`) is tested, built and uploaded to PyPI (trusted publishing).
- Command line `oiwer-en`: `evaluate` (every model column of a CSV: judge, lattice, scores; resumable), `add-model`,
  `rescore`, `score`, `normalize`, `prompt`.

[Unreleased]: https://github.com/VoiceArenaAI/oiwer-en/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/VoiceArenaAI/oiwer-en/releases/tag/v0.1.0
