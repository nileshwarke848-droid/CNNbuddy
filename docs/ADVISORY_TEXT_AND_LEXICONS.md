# Should CNNbuddy learn language? (Sanskrit, English, Spanish)

**Asked on 2026-12-04.** The question, in the owner's words: add the layers that
LLMs use, plus lexicons for Sanskrit, English and Spanish only for now — and have
scripted bots reason about the idea and say whether to add it.

**The answer: not as described. A smaller version is worth building later. And
three language bugs needed fixing whatever the decision — all three were fixed
on 2026-12-08 (measurements below are kept as the pre-fix record).**

---

## The short version

| | |
|---|---|
| "Layers used by LLMs" (embedding + sequence blocks) | **Don't add.** The app is not allowed to claim an LLM; the block is affordable in parameters but not in data, verification or licence |
| Bundled lexicons for three languages | **Don't add.** Offline promise + MIT licence + size, and Sanskrit needs a morphological analyser, not a word list |
| Sorting text into topics the user labelled | **Add later, smaller** — this is already stage 4 of the paid path, and it is the honest version of the same idea |
| Three language bugs found while checking | **Fixed 2026-12-08** (kept on the record below) |

---

## Why not "LLM layers"

**1. The app has already ruled out the claim.** The honest list says: *"Not on the
roadmap, ever: 'an AI of any size'"* (`docs/WHATS_MISSING.md`). A model this app
can build is not an LLM, and nothing in the UI, docs or website may imply
otherwise. What could be built is
a small text sorter; calling its blocks "LLM layers" would be the first dishonest
sentence this repo has shipped.

**2. The arithmetic argument was retired on 2026-12-04, and the record stays
here.** This page first objected that a word vocabulary would eat **51.2%** of the
five-million-parameter cap. The owner then raised the ceiling to **10 billion
parameters** and replaced the fixed cap with a memory check, so that objection no
longer applies. Measured on the machine this was written on (3.8 GB of memory):

| Vocabulary | Size | Parameters | Weights | While training | Fits here? |
|---|---|---|---|---|---|
| A real English word vocabulary | 40,000 × 64 | 2,560,000 | 9.8 MB | 39.1 MB | yes |
| A small word vocabulary | 10,000 × 64 | 640,000 | 2.4 MB | 9.8 MB | yes |
| One character vocabulary for all three scripts | 200 × 32 | 6,400 | 25 KB | 100 KB | yes |
| Devanagari letters and marks only | 120 × 32 | 3,840 | 15 KB | 60 KB | yes |

Size is no longer the reason to say no. What replaces it:

- **Data, not parameters.** An embedding trained from scratch on a few thousand
  sentences on a CPU learns weak word meanings. A 40,000-word vocabulary needs
  millions of sentences to be worth its lookup table, and this app ships none and
  downloads none.
- **Verification.** Nothing sequence-shaped can be executed in this sandbox (no
  PyTorch), and the fourteen newest blocks still have not run on a real machine.
- **Licence and offline.** See reason 3.
- **Sanskrit morphology.** See reason 3.

The character-level row is still the honest size for what CNNbuddy can teach — not
because the cap forces it, but because the data does.

**3. Lexicons cannot be bundled honestly.** The app promises to run offline
(nothing is fetched at run time) and the repo is MIT (`README.md:153`), so anything
shipped inside it must permit redistribution, and pre-trained word vectors are
hundreds of megabytes — which also breaks "runs on an ordinary laptop".

And Sanskrit is not a word-list problem at all. It is heavily inflectional (one
root yields many surface forms) and it uses sandhi, where neighbouring words merge
into each other, so splitting on spaces is wrong in a way it is not for English or
Spanish. A Sanskrit lexicon that actually works is a morphological analyser — a
research project, not a data file. *This is a reasoned argument, not a measured
one, and it is the panel's weakest link: if you know of a small, freely licensed
Sanskrit analyser, this conclusion should be re-run.*

**4. It is a second new modality on top of an unverified one.** Measured: 19 files
switch on a block type; CI compares the Python and TypeScript shape simulators on
13 cases, and both track only (channels, spatial) plus a "is it flat yet" flag — a
sequence adds a **time** axis that both must learn. PyTorch is not installed in
this development sandbox, so `nn.Embedding` and `nn.LSTM` cannot be executed here
at all, only their arithmetic. And the fourteen newest blocks, spreadsheet
training, spreadsheet labelling, picture prediction, Grad-CAM and ONNX export have
still never run on a real machine (`docs/WHATS_MISSING.md:49`). Two unverified
modalities are harder to trust than one.

---

## The smaller version worth building

This is the same idea with the impossible parts removed, and it is already on the
agreed plan as **stage 4: "Text sorting — label support messages, reviews, or
tickets by topic"** (`docs/PRODUCT_VISION.md:122`).

- **One character-level vocabulary** covering Devanagari letters and marks, Latin
  letters with accents, and digits — a couple of hundred symbols, no
  out-of-vocabulary word to explain, and all three languages handled the same way.
- **The answer stays a category or a number**, exactly like spreadsheet models, so
  one mental model covers both and the existing planner, caps and refusal
  sentences are reused instead of duplicated.
- **Name it for the job** ("Sort my text"), never for the architecture.
- **Say plainly what it cannot do:** no translation, no grammar checking, no
  meaning, no long documents. A pattern in your data is correlation, not cause —
  the same sentence spreadsheet models already carry.

What that honestly buys a user: sort a few thousand short messages, reviews or
sentences into topics they labelled themselves, on an ordinary laptop, offline.
That is a real classroom and small-business job, and it is sellable. "LLM layers"
is not.

There is an even smaller first step, if you want one: count characters (or
character pairs) into a fixed-width vector and feed the existing dense path. That
needs **no new shape concept at all** — no time axis, no simulator rewrite — and it
would work the day it is built.

---

## Three bugs this idea exposed — fix these whatever you decide

All three were measured in this repository, and **all three were fixed on
2026-12-08** as part of Wave 0 (docs/MASTER_PLAN.md). The measurements below
describe the state *before* the fix and stay as the record; each fix is now
pinned by tests so it cannot quietly come back.

**1. The app's only tokeniser chops Devanagari into fragments.**
`backend/app/knowledge_pack.py:38` uses `[\w]+`, and `\w` does not include Unicode
combining marks — so every Devanagari word breaks at each vowel sign:

| Sentence | Real words | Tokens today | Tokens with the fix |
|---|---|---|---|
| `the cat sat on the mat` | 6 | 6 | 6 |
| `El gato se sentó en la alfombra` | 7 | 7 | 7 |
| `धर्मो रक्षति रक्षितः` | 3 | **7** (`धर`, `म`, `रक`, `षत`, `रक`…) | **3** |
| `संस्कृतम् अध्येतुम् इच्छामि` | 3 | **11** | **3** |

That is Knowledge Pack search returning noise for any Sanskrit document. The
one-line fix is verified in this sandbox: `[\w\u0300-\u036F\u0900-\u097F]+` — same
English and Spanish results, digits still tokenise, Devanagari whole (it also
fixes Greek and Japanese as a side effect).

**Fixed 2026-12-08:** line 33 ships exactly that pattern; the pre-fix fragment
counts stay measured in the advisor panel, and
`test_tokens_keep_devanagari_words_whole` pins the behaviour.

**2. Names have to be ASCII.** `safe_name` (`backend/app/tables.py:69`) refuses
`संस्कृत शब्द` outright — *"That spreadsheet name has no usable letters or numbers
in it"* — and quietly mangles `Español` into `Espa_ol`. ONNX export refuses any
non-ASCII custom dataset name (`backend/app/export.py:15`). Meanwhile the number
parser reads Devanagari digits happily (`१२` → `12.0`) and the currency set
already includes `₹`. The app accepts Sanskrit numerals and rejects Sanskrit
names. Windows filenames allow Devanagari, so this is over-strict, not a safety
requirement.

**Fixed 2026-12-08:** one shared `slugify()` (`backend/app/tables.py:79`)
keeps letters, digits and combining marks of any script, NFC-normalised; it
feeds `safe_name`, dataset folder names and the ONNX custom-name check, and
`test_safe_name_keeps_every_scripts_letters` plus
`test_onnx_accepts_unicode_custom_dataset_names` pin it.

**3. The stopword list is 41 English words and nothing else**
(`backend/app/knowledge_pack.py:39`). An English sentence loses 3 of its 6 tokens;
a Spanish sentence loses none; a Sanskrit sentence loses none. Knowledge Pack
ranking is therefore silently English-biased. Fix: add per-language lists (small,
and their source recorded), or drop stopword filtering and say so.

**Fixed 2026-12-08:** the list now holds English (41), Spanish (33) and
Hindi/Sanskrit (30) hand-picked function words with their source recorded in
the file; `test_stopwords_include_spanish_and_hindi_function_words` pins it.

---

## What must be true before starting

The panel produced 19 conditions; these are the ones that gate the work:

1. Clear `docs/MANUAL_TEST_CHECKLIST.md` on a real machine first — that is the
   gate, not a nicety, and it is owner hardware time.
2. Fix the three bugs above before any text model ships.
3. Character level first; no new shape dimension until the current fourteen blocks
   have had a real PyTorch run.
4. Any new block type lands with simulator cases in **both** languages and a
   parity entry in the same commit.
5. Reuse the spreadsheet planner's caps and refusal sentences; do not invent a
   second set.
6. Never use LLM, transformer, GPT or "understands language" for this feature.
7. Publish the vocabulary size and its memory cost next to the model summary.
8. No bundled lexicon until its licence is checked and recorded in the repo.
9. Ship Guide cards and FAQ entries in **both** content files in the same commit.
10. Keep the stage order: this stays stage 4 unless 2c and 3 are done.

---

## How this answer was produced — and what it is not

`scripts/advisors.py` runs a panel of six scripted advisors — The Teacher
(beginner value), The Engineer (cost and blast radius), The Verifier (what can be
proven), The Honest Seller (claims, licences, size), The Linguist (language
reality) and The Owner (paid path and stage order). Each gets one fixed question,
returns a verdict from a fixed list, and must give reasons.

**It is not an AI.** There is no model, no network call and no inference. Every
line it prints is labelled:

- **measured** — a number it computed from this repository just now (the parameter
  ceiling, the memory rule, the category limit, how many files switch on block type, parity cases, test
  count, whether PyTorch is present, how the tokeniser treats each language, what
  `safe_name` does to each name, the embedding arithmetic);
- **cited** — a fact with a file and line you can open;
- **reasoned** — an argument, which may be wrong, labelled so you can see it.

A citation carries the exact words the cited line must still contain, so the panel
cannot quietly rot the way prose does. Code citations name a line and that line
must still hold those words; document citations name only the words, and the panel
finds today's line for them, so editing a doc cannot break a claim — but deleting
the words does. `python3 scripts/advisors.py --check-citations` fails on any
drift, and `backend/tests/test_advisors.py` (29 tests) runs that check in CI,
re-measures the test count against the files on disk, pins the Devanagari finding,
and fails if LSTM/GRU/Transformer ever stop being placeholders without the panel
being updated.

It caught real drift while this page was being written: adding a new item to
`WHATS_MISSING.md` moved two lines, and the panel refused to run until the
citations were fixed. That is the intended behaviour, not a nuisance.

```
python3 scripts/advisors.py --list                     # what the panel knows
python3 scripts/advisors.py --idea text-and-lexicons   # this decision, in full
python3 scripts/advisors.py --idea graph-engine        # the graph rewrite, same panel
python3 scripts/advisors.py --check-citations          # verify every claim
python3 scripts/advisors.py --json                     # machine-readable
```

A second idea (the graph engine from `ROADMAP_2_AUDIT.md`) is wired in so the
panel is a reusable tool rather than a one-off essay dressed up as reasoning.

### Captured result (2026-12-04)

| Advisor | Verdict | Position |
|---|---|---|
| The Teacher | ADD LATER | The job is real and recognisable; the framing is not. Call it "sort my text" |
| The Engineer | ADD SMALLER | Sequences do not need the graph engine, but they do need a third shape idea — unless you go character level |
| The Verifier | DON'T ADD | Not yet: the last batch of blocks has never run, and a new modality multiplies the unverified surface |
| The Honest Seller | ADD SMALLER | "LLM layers" is a claim this app is not allowed to make; a character-level text sorter is |
| The Linguist | ADD SMALLER | Fix three real language bugs first — two already break Sanskrit and Spanish today |
| The Owner | ADD LATER | It is already stage 4 of the paid path; stages 2c and 3 come first |

**Votes:** ADD SMALLER 3 · ADD LATER 2 · DON'T ADD 1 — nobody voted ADD NOW.

**As described** (LLM-style language layers plus three bundled lexicons): **NOT
APPROVED.** **Smaller version** (a character-level "sort my text" model, one
vocabulary for all three scripts, a category or a number answer, reusing the
spreadsheet planner, after the three bugs are fixed): **APPROVED WITH
CONDITIONS.**

---

*Related: `ROADMAP_2_AUDIT.md` (the whole 2.0 wishlist, audited) ·*
`WHATS_MISSING.md` (what has never been claimed) · `PRODUCT_VISION.md` (the paid*
*path and its gates) · `MANUAL_TEST_CHECKLIST.md` (what only a real machine can*
*prove).*
