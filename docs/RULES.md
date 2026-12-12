# English OI-WER rules: what is normalised, accepted and rejected

The one rule: **the same spoken words in another accepted written form are correct; different words are errors;
non-word sounds and disfluencies may be written or left out.**

Only the normaliser (section 1) is code. Every other decision (sections 2 and 3) is made by the LLM judge, region by
region, from the prompt; the prompt is the full statement of the rules (print it with `oiwer-en prompt --profile
en-US` or `--profile en-IN`). An accepted form is then added to the clip's shared lattice and counts for every model.

Examples read **reference → model output**. **[IN]** = Indian English only (profile `en-IN`); everything else applies
to both profiles.

## 1. Normalised (both texts, before comparing)

| rule | example |
|---|---|
| Lowercase | `Hello Sir` → `hello sir` |
| Punctuation removed (`?`, `!`, `;` and `, . :` mark a phrase boundary only) | `I am fine.` → `i am fine` |
| Markup removed: `<\|...\|>` tokens, HTML-like tags, timestamps, speaker labels | `<\|speaker:0\|> yes` → `yes`; `[00:01:02] Speaker 1: hello` → `hello` |
| Non-speech tags removed (bracketed or starred, from a closed list of sound words); other bracketed words are kept as speech | `(laughs) okay` → `okay`; `[music]` → (nothing) |
| Look-alike characters unified: apostrophes, dashes, quotes, spaces, full-width letters; zero-width characters dropped | `I’m` → `i'm` |
| Words split at hyphens and at `. , : / $ £ € ₹` (inside words) | `co-exist` → `co exist`; `U.S.A` → `u s a` |
| A stutter inside a hyphenated word is kept as a cut-off | `b-both` → `b- both`; `pre-preparation` → `pre- preparation` |
| A cut-off word keeps its dash | `wa- wanted` → `wa- wanted` |
| Yes / no backchannels kept as one token each | `uh-huh` → `uh-huh`; `uh-uh` → `uh-uh` (never two `uh`) |
| A standard contraction written without its apostrophe gets it back, unless that leaves another common word (its, were, well, ill, id, wed, hell, shell, shed, lets) | `cant` → `can't`; `dont` → `don't`; `its` stays `its` |
| Commas inside numbers removed; a currency sign joined to its number; `%` joined | `1,00,000` → `100000`; `₹ 500` → `₹500`; `10 %` → `10%` |
| Every script kept as written (NFC only) | `क्या हुआ` → `क्या हुआ` |

No word is changed, added or removed. Every difference left after this goes to the judge.

## 2. Accepted (not an error), decided by the judge

**Same spoken words, another written form**

| rule | examples |
|---|---|
| Spelling variants: US / UK, standard alternatives, accepted informal spellings; oh / ohh / ooh / oooh are one word | colour → color · okay → ok · u → you · gud → good · ooh → oh |
| Numbers, dates, times, amounts, percentages and units in digits or words, when they read aloud as exactly the reference words; digits read one by one; a whole hour as `:00` for a time of day; `$` read as bucks | twenty twenty four → 2024 · ten percent → 10% · three thirty → 3:30 · nine one one → 911 · five (a time) → 5:00 · twenty bucks → $20 |
| [IN] Indian numbers and amounts: lakh / lac and crore in words or digits, rupees as ₹ / Rs / Rs. / INR, double / triple digits | one lakh → 1,00,000 · two crore → 2,00,00,000 · double five → 55 · triple seven → 777 |
| Symbols read aloud | and → & · percent → % |
| Compounds joined, split or hyphenated when both are standard and the meaning is the same | all right → alright |
| Contractions written out or contracted, also without the apostrophe when that is not another word | it is → it's · I am → I'm · don't → dont |
| Casual spoken shortenings and their full words | going to → gonna · want to → wanna · kind of → kinda · because → 'cause / cuz · them → 'em · let me → lemme · until → 'til |
| Words that sound the same: forms of one word, homophones, words that blur in fast speech | horsemen → horseman · there → their / they're · to → too / two · its → it's · were → we're · and → an · have → of ("could of") · then → than |
| Standard written abbreviations; acronym letters joined or apart | doctor → Dr. · B B C → BBC |
| en-US: a name or loanword in any standard Latin-script spelling | |
| [IN] A Hindi or other Indian-language word in its own script or any usual romanised spelling; any usual romanised spelling of the same Indian name, place, festival or dish | yaar → yar / यार · accha → acha |
| [IN] ya and yah are spellings of yeah (ya may also be "you": decided from the sentence) | yeah → ya |

**Non-word sounds and disfluencies (fine written or not, on either side)**

| rule | examples |
|---|---|
| Hesitation sounds, any spelling or length | uh · um · er · ah · hmm · mm · aa · uhhh |
| en-US: a single "a" is always the word "a", never a hesitation | |
| [IN] A reference "a" / "aa" / "ah" is a hesitation where no article fits, and the article (a or an, whichever the next word takes) where one fits; a model's "a" where no article fits is a hesitation too | have to a speak → have to speak · ah person → a person |
| Laughter written as a word | haha · hehe · heh |
| "Yes" backchannels | mm-hmm · uh-huh · mhm |
| A cut-off fragment of a word, and a cut-off mark on a word the reference has | wa- wanted → wanted · so → so- |
| Repetition and restarts: 1 to 3 copies on either side; a copy may sit just outside the region | they're about → they're they're about · I'll think → I'll th- I'll think |
| [IN] The copies of a repeat may be written in different accepted forms of the same words | I'm I am going → I am going · don't do not → do not |
| [IN] A rejected region is charged only for its real errors: one copy of a repeat must be there, hesitation sounds, laughter and cut-off pieces are never charged | and a a coconut → and the coconut: 1 error |
| "huh" as a hesitation ("huh?" asking a question is a word) | |
| Up to 3 added sounds or fragments in a row | |

**Reference typos**: a reference word that is not a real word, when the intended word is certain (one or two
letters off, or a missing space), is judged as the intended word. A model word that sounds the same as the reference
word as written is accepted.

## 3. Rejected (each wrong, missing or added word is an error)

| rule | examples |
|---|---|
| Any word different, added or missing, however small; exclamations and answers are words | a, the, so, to, is, like, you know · oh, yeah, yes, okay, right, sure, no |
| A different word form: tense, singular / plural, possessive, article, pronoun (unless the two forms sound the same) | help → helped · a → an (en-US) |
| [IN] A reference "an" is always the word an (the a / aa / ah rule is only for those spellings) | an interview → a interview |
| [IN] A misspelled English word (letters left out, doubled or swapped) is not a spelling variant, even if it sounds the same; usual romanised spellings of Indian words and names are not misspellings | definitely → definately · receive → recieve |
| Different words with a similar meaning, including different answer words | yes → yeah · yeah → yep · okay → yes |
| Joining or splitting that changes the meaning | may be → maybe · every day → everyday |
| An English word written in a non-Latin script; a translation into another language | |
| en-US: any word in a non-Latin script | |
| Words that only look or sound a little alike | a → the · in → on · cold → called · o → oh |
| A number form that drops, adds or swaps a spoken word | nine o'clock → 9 · three two → 0.32 · five (a count) → 5:00 |
| A shortening that stands for other words | have to → gotta |
| A cut-off that has only part of a reference word; a full word for a reference fragment | require → requi- · b- → but |
| A whole word added before a restart, with or without a dash | you you → you I you · you you → you I- you |
| A "no" backchannel missing, added, or swapped for a "yes" sound | uh-uh → mm-hmm |
| Loops: more than 3 copies, or more than 3 added sounds in a row (the ones after the third are errors) | |
| A reference word that may be a typo, when the intended word is not certain, or a real word that looks wrong: judged as written | |

## 4. How a verdict is used

- The judge answers each region once (thinking level low, temperature 0). A region already rejected for an earlier
  model (same words at the same place) is not judged again: that verdict is reused.
- ACCEPT: the model's words for the region become a form of the clip's shared lattice.
- REJECT with a "corrected" text: the judge's correction may only turn model words back into reference words; that
  corrected form joins the lattice, so only the region's real errors are charged (e.g. reference `grandma uhhh`, model
  `grand uh`: corrected `grandma uh`, 1 error).
- A REJECT the judge flags as a possible reference typo adds nothing; the region is charged as it stands.
