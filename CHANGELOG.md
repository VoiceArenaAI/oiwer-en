# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
